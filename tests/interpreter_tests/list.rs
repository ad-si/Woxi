use super::*;

mod list_threading {
  use super::*;

  #[test]
  fn list_plus_scalar() {
    assert_eq!(interpret("{1, 2, 3} + 10").unwrap(), "{11, 12, 13}");
  }

  #[test]
  fn scalar_plus_list() {
    assert_eq!(interpret("10 + {1, 2, 3}").unwrap(), "{11, 12, 13}");
  }

  #[test]
  fn list_plus_list() {
    assert_eq!(
      interpret("{1, 2, 3} + {10, 20, 30}").unwrap(),
      "{11, 22, 33}"
    );
  }

  #[test]
  fn list_times_scalar() {
    assert_eq!(interpret("{1, 2, 3} * 2").unwrap(), "{2, 4, 6}");
  }

  #[test]
  fn list_power_scalar() {
    assert_eq!(interpret("{1, 2, 3}^2").unwrap(), "{1, 4, 9}");
  }

  #[test]
  fn rational_list_plus_scalar() {
    // Rational numbers in lists must be fully evaluated when threaded
    assert_eq!(interpret("{1/2, 1/3} + 1").unwrap(), "{3/2, 4/3}");
  }

  #[test]
  fn integer_list_arithmetic_overflowing_machine_integers() {
    assert_eq!(
      interpret("{2^126, 1} + {2^126, 2}").unwrap(),
      "{170141183460469231731687303715884105728, 3}"
    );
    assert_eq!(
      interpret("{2^100, 3} * {2^30, -5}").unwrap(),
      "{1361129467683753853853498429727072845824, -15}"
    );
    assert_eq!(
      interpret("{-2^126, 0} + {-2^126, 0}").unwrap(),
      "{-170141183460469231731687303715884105728, 0}"
    );
  }

  #[test]
  fn nested_integer_list_arithmetic() {
    assert_eq!(
      interpret("{{1, 2}, {3, 4}} + {10, 20}").unwrap(),
      "{{11, 12}, {23, 24}}"
    );
    assert_eq!(
      interpret("{{1, 2}, {3, 4}} * {{2, 3}, {4, 5}}").unwrap(),
      "{{2, 6}, {12, 20}}"
    );
  }

  #[test]
  fn rational_list_plus_rational_list() {
    assert_eq!(interpret("{1/2} + {1/3}").unwrap(), "{5/6}");
  }

  #[test]
  fn rational_list_times_scalar() {
    assert_eq!(interpret("{1/2, 1/3} * 2").unwrap(), "{1, 2/3}");
  }

  #[test]
  fn rational_list_minus_scalar() {
    assert_eq!(interpret("{1/2, 1/3} - 1").unwrap(), "{-1/2, -2/3}");
  }

  #[test]
  fn unequal_length_lists_plus_unevaluated() {
    // Lists of unequal length emit Thread::tdlen warning and return
    // the expression unevaluated (matches wolframscript).
    assert_eq!(
      interpret("{1, 2} + {4, 5, 6}").unwrap(),
      "{1, 2} + {4, 5, 6}"
    );
  }

  #[test]
  fn unequal_length_lists_times_unevaluated() {
    assert_eq!(interpret("{1, 2} * {4, 5, 6}").unwrap(), "{1, 2}*{4, 5, 6}");
  }

  // The Plus[...] function-call form (e.g. via Plus @@ matrix) must behave
  // like the infix form: emit Thread::tdlen and stay unevaluated, rather than
  // leaking an internal evaluation error.
  #[test]
  fn unequal_length_plus_function_call_form() {
    clear_state();
    assert_eq!(
      interpret("Plus[{1, 2}, {3, 4, 5}]").unwrap(),
      "{1, 2} + {3, 4, 5}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Thread::tdlen: Objects of unequal length in {1, 2} + {3, 4, 5} cannot be combined."
      )),
      "expected Thread::tdlen, got {msgs:?}"
    );
  }

  #[test]
  fn unequal_length_plus_apply_form() {
    assert_eq!(
      interpret("Plus @@ {{1, 2}, {3, 4, 5}}").unwrap(),
      "{1, 2} + {3, 4, 5}"
    );
  }

  #[test]
  fn equal_length_plus_function_call_form() {
    clear_state();
    assert_eq!(interpret("Plus[{1, 2}, {3, 4}]").unwrap(), "{4, 6}");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("tdlen")),
      "unexpected tdlen message: {msgs:?}"
    );
  }

  // Regression (nightly fuzz): three ragged lists overflowed the stack. The
  // pairwise fold left `{a} + {b, c}` unevaluated, which flattened back into
  // the three-term sum and folded into itself again.
  #[test]
  fn unequal_length_three_lists_plus() {
    clear_state();
    assert_eq!(
      interpret("Plus[{a}, {b, c}, {d, e, f}]").unwrap(),
      "{a} + {b, c} + {d, e, f}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert_eq!(
      msgs,
      vec![
        "Thread::tdlen: Objects of unequal length in {a} + {b, c} + {d, e, f} cannot be combined."
      ]
    );
    // The infix chain still combines pairwise and reports `{a} + {b, c}`
    // first (see conformance_gaps.md), but the result is the same.
    assert_eq!(
      interpret("{a} + {b, c} + {d, e, f}").unwrap(),
      "{a} + {b, c} + {d, e, f}"
    );
  }

  #[test]
  fn unequal_length_three_lists_times() {
    assert_eq!(
      interpret("{a} {b, c} {d, e, f}").unwrap(),
      "{a}*{b, c}*{d, e, f}"
    );
    assert_eq!(
      interpret("Times[{a}, {b, c}, {d, e, f}]").unwrap(),
      "{a}*{b, c}*{d, e, f}"
    );
  }

  #[test]
  fn unequal_length_lists_negated_sum() {
    assert_eq!(
      interpret("-({a} + {b, c} + {d, e, f})").unwrap(),
      "{-a} + {-b, -c} + {-d, -e, -f}"
    );
  }

  // The non-list term is not broadcast into the lists before the length
  // check, and the unevaluated sum is canonically ordered.
  #[test]
  fn unequal_length_lists_with_scalar_term() {
    assert_eq!(interpret("{a} + {b, c} + d").unwrap(), "d + {a} + {b, c}");
    assert_eq!(
      interpret("Plus[d, {b, c}, {a}]").unwrap(),
      "d + {a} + {b, c}"
    );
    assert_eq!(interpret("{b, c} + {a}").unwrap(), "{a} + {b, c}");
  }

  #[test]
  fn unequal_length_nested_lists_plus() {
    assert_eq!(
      interpret("{{a}} + {{b, c}} + {{d, e, f}}").unwrap(),
      "{{a} + {b, c} + {d, e, f}}"
    );
  }

  #[test]
  fn equal_length_lists_with_scalar_terms() {
    assert_eq!(interpret("{1, 2} + {3, 4} + 5").unwrap(), "{9, 11}");
    assert_eq!(interpret("Times[{1, 2}, x, {3, 4}]").unwrap(), "{3*x, 8*x}");
  }
}

mod table_with_list_iterator {
  use super::*;

  #[test]
  fn table_iterate_over_list() {
    // Table[expr, {x, {a, b, c}}] iterates x over the list elements
    assert_eq!(
      interpret("Table[x^2, {x, {1, 2, 3}}]").unwrap(),
      "{1, 4, 9}"
    );
  }

  #[test]
  fn table_iterate_over_nested_list() {
    // Iterate over list of pairs
    assert_eq!(
      interpret("Table[First[pair], {pair, {{1, 2}, {3, 4}, {5, 6}}}]")
        .unwrap(),
      "{1, 3, 5}"
    );
  }

  #[test]
  fn table_iterate_over_strings() {
    assert_eq!(
      interpret("Table[StringLength[s], {s, {\"a\", \"bb\", \"ccc\"}}]")
        .unwrap(),
      "{1, 2, 3}"
    );
  }
}

mod table_do_raw_iterator {
  use super::*;

  // A compound expression is a valid iterator variable, as in Wolfram.
  #[test]
  fn compound_iterator_variables() {
    assert_eq!(interpret("Table[f[1]^2, {f[1], 3}]").unwrap(), "{1, 4, 9}");
    assert_eq!(
      interpret(
        "Table[Subscript[x, 1] + Subscript[x, 2], {Subscript[x, 1], 2}, \
         {Subscript[x, 2], Subscript[x, 1]}]"
      )
      .unwrap(),
      "{{2}, {3, 4}}"
    );
    assert_eq!(
      interpret("Sum[Subscript[x, 1], {Subscript[x, 1], 4}]").unwrap(),
      "10"
    );
    assert_eq!(
      interpret("Product[Subscript[x, 1], {Subscript[x, 1], 4}]").unwrap(),
      "24"
    );
    assert_eq!(
      interpret_with_stdout("Do[Print[Subscript[y, 1]], {Subscript[y, 1], 2}]")
        .unwrap()
        .stdout,
      "1\n2\n"
    );
  }

  // A non-symbol iterator (a raw object where the iterator variable belongs)
  // emits <func>::itraw and stays unevaluated, rather than raising an error.
  #[test]
  fn table_raw_iterator_emits_itraw() {
    for (input, call, raw) in [
      ("Table[i, {3, 1, 5}]", "Table[i, {3, 1, 5}]", "3"),
      ("Table[i, {3, 5}]", "Table[i, {3, 5}]", "3"),
      ("Table[i, {2.5, 5}]", "Table[i, {2.5, 5}]", "2.5"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call, "for {input}");
      let expected = format!(
        "Table::itraw: Raw object {raw} cannot be used as an iterator."
      );
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?} for {input}, got {msgs:?}"
      );
    }
  }

  #[test]
  fn do_raw_iterator_emits_itraw() {
    clear_state();
    assert_eq!(
      interpret("Do[Print[i], {3, 1, 5}]").unwrap(),
      "Do[Print[i], {3, 1, 5}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("Do::itraw: Raw object 3 cannot be used as an iterator.")),
      "expected Do::itraw, got {msgs:?}"
    );
  }

  #[test]
  fn do_multi_raw_iterator_emits_itraw() {
    clear_state();
    assert_eq!(
      interpret("Do[Print[i + j], {3, 1, 2}, {j, 1, 2}]").unwrap(),
      "Do[Print[i + j], {3, 1, 2}, {j, 1, 2}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("Do::itraw: Raw object 3 cannot be used as an iterator.")),
      "expected Do::itraw, got {msgs:?}"
    );
  }

  // A valid symbol iterator is unaffected.
  #[test]
  fn valid_iterator_unaffected() {
    assert_eq!(interpret("Table[i, {i, 1, 5}]").unwrap(), "{1, 2, 3, 4, 5}");
    assert_eq!(interpret("Table[i, {5}]").unwrap(), "{i, i, i, i, i}");
  }
}

mod table_do_bare_count {
  use super::*;

  // A bare (non-list) iterator spec need not be a literal integer: a symbol
  // or an arbitrary expression that evaluates to a non-negative integer is
  // also a valid repeat count (regression test: these used to raise
  // "invalid iterator specification" because only literal Expr::Integer was
  // recognized).
  #[test]
  fn table_bare_symbol_count() {
    clear_state();
    assert_eq!(interpret("n = 3; Table[x, n]").unwrap(), "{x, x, x}");
  }

  #[test]
  fn table_bare_expression_count() {
    clear_state();
    assert_eq!(
      interpret("iStart = 5; Table[x, 8 - iStart]").unwrap(),
      "{x, x, x}"
    );
  }

  #[test]
  fn do_bare_symbol_count() {
    clear_state();
    let r = woxi::interpret_with_stdout("n = 3; Do[Print[1], n]").unwrap();
    assert_eq!(r.stdout, "1\n1\n1\n");
  }

  #[test]
  fn do_bare_expression_count() {
    clear_state();
    let r = woxi::interpret_with_stdout("iStart = 5; Do[Print[1], 8 - iStart]")
      .unwrap();
    assert_eq!(r.stdout, "1\n1\n1\n");
  }

  // No iterator at all is the degenerate case of the multi-iterator form:
  // the body is evaluated once (Table returns it, Do discards it) with no
  // message, exactly as in wolframscript.
  #[test]
  fn table_without_iterator_evaluates_its_body() {
    clear_state();
    let r = woxi::interpret_with_stdout("Table[1 + 1]").unwrap();
    assert_eq!(r.result, "2");
    assert_eq!(r.warnings, [] as [std::string::String; 0]);
  }

  #[test]
  fn do_without_iterator_runs_its_body_once() {
    clear_state();
    let r = woxi::interpret_with_stdout("Do[Print[7]]").unwrap();
    assert_eq!(r.stdout, "7\n");
    assert_eq!(r.warnings, [] as [std::string::String; 0]);
  }

  #[test]
  fn table_and_do_with_no_arguments_report_one_or_more() {
    clear_state();
    let r = woxi::interpret_with_stdout("Table[]").unwrap();
    assert_eq!(r.result, "Table[]");
    assert!(r.warnings[0].contains(
      "Table::argm: Table called with 0 arguments; \
       1 or more arguments are expected."
    ));
    clear_state();
    let r = woxi::interpret_with_stdout("Do[]").unwrap();
    assert_eq!(r.result, "Do[]");
    assert!(r.warnings[0].contains(
      "Do::argm: Do called with 0 arguments; \
       1 or more arguments are expected."
    ));
  }
}

mod table_symbolic_bounds {
  use super::*;

  // Bounds are evaluated once: the validity check used to evaluate them a
  // second time (a side effect ran twice, an expensive bound cost double).
  #[test]
  fn bounds_evaluate_once() {
    assert_eq!(interpret("n = 0; Table[k, {k, n++; 3}]; n").unwrap(), "1");
    assert_eq!(
      interpret("n = 0; Table[k, {k, (n++; {a, b})}]; n").unwrap(),
      "1"
    );
    // The message quotes the iterator with its bounds evaluated, as Wolfram
    // does.
    assert_eq!(
      interpret("a = \"x\"; ToString[Table[1, {i, a, 3}], InputForm]").unwrap(),
      "Table[1, {i, \"x\", 3}]"
    );
    assert_eq!(
      woxi::get_captured_messages_raw(),
      ["Table::iterb: Iterator {i, x, 3} does not have appropriate bounds."]
    );
  }

  // A non-numeric iterator bound leaves Table unevaluated (::iterb) instead of
  // raising an evaluation error.
  #[test]
  fn symbolic_bound_stays_unevaluated() {
    assert_eq!(interpret("Table[i, {i, x}]").unwrap(), "Table[i, {i, x}]");
    assert_eq!(
      interpret("Table[i, {i, 1, x}]").unwrap(),
      "Table[i, {i, 1, x}]"
    );
    assert_eq!(
      interpret("Table[i^2, {i, a, b}]").unwrap(),
      "Table[i^2, {i, a, b}]"
    );
    assert_eq!(
      interpret("Table[i, {i, 1, 10, x}]").unwrap(),
      "Table[i, {i, 1, 10, x}]"
    );
    // A bare (nonlist) iterator stays unevaluated too.
    assert_eq!(interpret("Table[i, i]").unwrap(), "Table[i, i]");
  }

  // The outermost iterator of an unevaluated Table comes back evaluated, the
  // inner ones as written; a complex or infinite bound is reported twice.
  #[test]
  fn invalid_iterator_return_form_and_message_count() {
    let r = woxi::interpret_with_stdout("Table[x, {Ceiling[1/0]}]").unwrap();
    assert_eq!(r.result, "Table[x, {ComplexInfinity}]");
    assert_eq!(
      r.warnings
        .iter()
        .filter(|w| w.contains("Table::iterb"))
        .count(),
      2
    );
    assert_eq!(
      interpret("Table[x, {i, 1, a + 1 - 1}, {j, {1, 2}}]").unwrap(),
      "Table[x, {i, 1, a}, {j, {1, 2}}]"
    );
    assert_eq!(
      interpret("Table[x, {{1, 2}}, {i, 1, a + 1 - 1}]").unwrap(),
      "Table[x, {{1, 2}}, {i, 1, a + 1 - 1}]"
    );
    assert_eq!(
      interpret("Table[x, {2 + 1}, {i, 1, a + 1 - 1}]").unwrap(),
      "Table[x, {3}, {i, 1, a + 1 - 1}]"
    );
    for spec in ["{Infinity}", "{i, 1, Infinity}", "{i, I}", "{2.5 I}"] {
      let r =
        woxi::interpret_with_stdout(&format!("Table[x, {spec}]")).unwrap();
      assert_eq!(
        r.warnings
          .iter()
          .filter(|w| w.contains("Table::iterb"))
          .count(),
        2,
        "{spec}: {:?}",
        r.warnings
      );
    }
    let r = woxi::interpret_with_stdout("Table[x, {a}]").unwrap();
    assert_eq!(
      r.warnings
        .iter()
        .filter(|w| w.contains("Table::iterb"))
        .count(),
      1
    );
  }

  // `Do` runs a real repeat count Floor[n] times and an infinite one until
  // Break[].
  #[test]
  fn do_real_and_infinite_repeat_counts() {
    assert_eq!(interpret("n = 0; Do[n++, {2.7}]; n").unwrap(), "2");
    assert_eq!(interpret("n = 0; Do[n++, {5/2}, {2}]; n").unwrap(), "4");
    assert_eq!(
      interpret("n = 0; Do[n++; If[n > 4, Break[]], {Infinity}]; n").unwrap(),
      "5"
    );
  }

  // A zero step never terminates, so Table/Do reject it with iterb and stay
  // unevaluated rather than raising an evaluation error (or looping).
  #[test]
  fn zero_step_stays_unevaluated() {
    let r = woxi::interpret_with_stdout("Table[i, {i, 1, 3, 0}]").unwrap();
    assert_eq!(r.result, "Table[i, {i, 1, 3, 0}]");
    assert!(
      r.warnings.iter().any(|w| w.contains("Table::iterb")),
      "expected iterb message, got {:?}",
      r.warnings
    );
    let d = woxi::interpret_with_stdout("Do[Print[i], {i, 1, 3, 0}]").unwrap();
    assert_eq!(d.result, "Do[Print[i], {i, 1, 3, 0}]");
    assert!(
      d.warnings.iter().any(|w| w.contains("Do::iterb")),
      "expected iterb message, got {:?}",
      d.warnings
    );
  }

  // In a multi-iterator Table, an inner iterator with symbolic bounds leaves
  // the whole call unevaluated.
  #[test]
  fn symbolic_inner_iterator_stays_unevaluated() {
    assert_eq!(
      interpret("Table[i, {i, 3}, {j, y}]").unwrap(),
      "Table[i, {i, 3}, {j, y}]"
    );
    assert_eq!(
      interpret("Do[Print[i], {i, x}]").unwrap(),
      "Do[Print[i], {i, x}]"
    );
  }

  // A dependent iterator whose bound is an earlier iterator variable still
  // evaluates.
  #[test]
  fn dependent_iterator_evaluates() {
    assert_eq!(
      interpret("Table[j, {i, 1, 3}, {j, i}]").unwrap(),
      "{{1}, {1, 2}, {1, 2, 3}}"
    );
    assert_eq!(
      interpret("Table[i j, {i, 2}, {j, i, 3}]").unwrap(),
      "{{1, 2, 3}, {4, 6}}"
    );
  }

  // A symbolic range with a definite non-negative integer count evaluates.
  #[test]
  fn definite_symbolic_count_evaluates() {
    assert_eq!(
      interpret("Table[x, {x, a, a + 5 n, n}]").unwrap(),
      "{a, a + n, a + 2*n, a + 3*n, a + 4*n, a + 5*n}"
    );
  }

  // A real count/bound is truncated toward zero, matching wolframscript.
  #[test]
  fn real_count_truncates() {
    assert_eq!(interpret("Table[q, {5.5}]").unwrap(), "{q, q, q, q, q}");
    assert_eq!(interpret("Table[i, {i, 5.5}]").unwrap(), "{1, 2, 3, 4, 5}");
  }
}

mod table_with_step {
  use super::*;

  #[test]
  fn table_positive_step() {
    assert_eq!(
      interpret("Table[i, {i, 1, 10, 2}]").unwrap(),
      "{1, 3, 5, 7, 9}"
    );
  }

  #[test]
  fn table_negative_step() {
    assert_eq!(
      interpret("Table[i, {i, 10, 1, -2}]").unwrap(),
      "{10, 8, 6, 4, 2}"
    );
  }

  #[test]
  fn table_step_of_three() {
    assert_eq!(interpret("Table[i, {i, 0, 9, 3}]").unwrap(), "{0, 3, 6, 9}");
  }

  #[test]
  fn table_pi_bounds_half_pi_step() {
    // Table[i, {i, Pi, 2 Pi, Pi/2}] — three elements at Pi, 3 Pi/2, 2 Pi.
    assert_eq!(
      interpret("Table[i, {i, Pi, 2 Pi, Pi / 2}]").unwrap(),
      "{Pi, (3*Pi)/2, 2*Pi}"
    );
  }

  #[test]
  fn table_symbolic_pi_step() {
    assert_eq!(
      interpret("Table[θ, {θ, 0, 2 Pi - Pi/4, Pi/4}]").unwrap(),
      "{0, Pi/4, Pi/2, (3*Pi)/4, Pi, (5*Pi)/4, (3*Pi)/2, (7*Pi)/4}"
    );
  }

  #[test]
  fn table_fully_symbolic_bounds_and_step() {
    // Regression: Table[x, {x, a, a + 5 n, n}] used to error because the
    // iterator bounds weren't numeric. (max - min) / step = 5, so we
    // iterate 6 times producing a, a+n, a+2n, …, a+5n.
    assert_eq!(
      interpret("Table[x, {x, a, a + 5 n, n}]").unwrap(),
      "{a, a + n, a + 2*n, a + 3*n, a + 4*n, a + 5*n}"
    );
  }

  #[test]
  fn table_symbolic_bounds_with_real_count() {
    // A symbolic range whose count (max - min)/step is any real number runs
    // Floor[count] + 1 times, and not at all when the count is negative.
    assert_eq!(
      interpret("Table[t, {t, Pi + s, 3.4557519189487724 + s, Pi/50}]")
        .unwrap(),
      "{Pi + s, (51*Pi)/50 + s, (26*Pi)/25 + s, (53*Pi)/50 + s, (27*Pi)/25 + s, (11*Pi)/10 + s}"
    );
    assert_eq!(
      interpret(
        "{Table[t, {t, a, a + 2.5}], Table[t, {t, a, a - 2.5, -1}], Table[t, {t, a + 1, a}]}"
      )
      .unwrap(),
      "{{a, 1 + a, 2 + a}, {a, -1 + a, -2 + a}, {}}"
    );
  }
}

mod union_sorting {
  use super::*;

  #[test]
  fn union_merges_machine_reals_one_ulp_apart() {
    // Like SameQ, Union counts machine reals one ulp apart as one element;
    // each is compared with the last one kept, so three neighboring floats
    // leave the first and the third.
    assert_eq!(
      interpret("Union[{1.0000000000000002, 1., 2.}]").unwrap(),
      "{1., 2.}"
    );
    assert_eq!(
      interpret("Union[{1.0000000000000004, 1.0000000000000002, 1.}]").unwrap(),
      "{1., 1.0000000000000004}"
    );
    assert_eq!(
      interpret("Union[{{1., x}}, {{1.0000000000000002, x}}]").unwrap(),
      "{{1., x}}"
    );
  }

  #[test]
  fn union_of_norms_keys_every_norm() {
    // Norms of vectors with one squared length differ in the last bits;
    // definitions made over their Union still answer for each of them.
    assert_eq!(
      interpret(
        "m = Flatten[Table[Norm[{u, v}], {u, -100., 100.}, {v, -100., 100.}]]; \
         Scan[(g[#] = 1) &, Union[m]]; \
         Count[g /@ m, 1] == Length[m]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn definitions_for_neighboring_reals_stand_side_by_side() {
    assert_eq!(
      interpret(
        "g[1.] = 1; g[1.0000000000000002] = 2; \
         {Length[DownValues[g]], g[1.], g[1.0000000000000002], \
          g[1.0000000000000004], g[0.9999999999999999]}"
      )
      .unwrap(),
      "{2, 1, 2, 2, 1}"
    );
    assert_eq!(
      interpret(
        "k[1.] = 1; Quiet[k[1.0000000000000002] =.]; Length[DownValues[k]]"
      )
      .unwrap(),
      "1"
    );
  }

  /// Sums of nested radicals that the canonical order does not yet rank
  /// transitively used to abort Union and Sort with a "comparison function
  /// does not correctly implement a total order" panic.
  #[test]
  fn union_and_sort_of_nested_radical_sums_do_not_panic() {
    let setup = "y = Sqrt[(5 - Sqrt[5])/2]; z = Sqrt[(5 + Sqrt[5])/2]; \
      t = {Sqrt[2/5], Sqrt[2/5] y, Sqrt[2/5] z, y/Sqrt[10], z/Sqrt[10]}; \
      t = Join[t, -t]; s = Flatten[Outer[Plus, t, t]];";
    assert_eq!(
      interpret(&format!("{setup} {{Length[Union[s]], Length[Sort[s]]}}"))
        .unwrap(),
      "{51, 100}"
    );
  }

  #[test]
  fn union_sorts_elements() {
    assert_eq!(interpret("Union[{3, 1, 2}]").unwrap(), "{1, 2, 3}");
  }

  #[test]
  fn union_removes_duplicates_and_sorts() {
    assert_eq!(interpret("Union[{3, 1, 2, 1, 3}]").unwrap(), "{1, 2, 3}");
  }

  #[test]
  fn union_same_test_two_lists_parity() {
    assert_eq!(
      interpret(
        "Union[{1, 2, 3}, {2, 3, 4}, SameTest -> (Mod[#1 - #2, 2] == 0 &)]"
      )
      .unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn union_same_test_single_list_parity() {
    assert_eq!(
      interpret("Union[{3, 1, 2, 4}, SameTest -> (Mod[#1 - #2, 2] == 0 &)]")
        .unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn union_same_test_picks_smallest_representative() {
    assert_eq!(
      interpret("Union[{3, 5, 2, 4}, SameTest -> (Mod[#1 - #2, 2] == 0 &)]")
        .unwrap(),
      "{2, 3}"
    );
  }

  // The candidate goes on the *left* of the SameTest. With `Greater`,
  // every element after the smallest gets absorbed (Greater[k, 1] is
  // True for k > 1), collapsing the result to the singleton smallest.
  #[test]
  fn union_same_test_greater_collapses_to_smallest() {
    assert_eq!(
      interpret("Union[{1, 2, 3, 4}, SameTest -> Greater]").unwrap(),
      "{1}"
    );
  }

  // `Less` is the dual: `Less[k, 1]` is False for every k ≥ 1, so no
  // element is absorbed and the sorted concatenation survives — the
  // mathics doctest case from test_cases.rs case 2518.
  #[test]
  fn union_same_test_less_keeps_all_elements_sorted() {
    assert_eq!(
      interpret("Union[{1, 2, 3}, {2, 3, 4}, SameTest -> Less]").unwrap(),
      "{1, 2, 2, 3, 3, 4}"
    );
  }

  // SameTest applied to a structural test — key off the last element of
  // each pair. The first occurrence wins, so `{a, 1}` keeps its slot
  // while `{c, 1}` (same last-component) is absorbed.
  #[test]
  fn union_same_test_structural_keeps_first_representative() {
    assert_eq!(
      interpret(
        "Union[{{a, 1}, {b, 2}}, {{c, 1}, {d, 3}}, \
         SameTest -> (SameQ[Last[#1], Last[#2]] &)]"
      )
      .unwrap(),
      "{{a, 1}, {b, 2}, {d, 3}}"
    );
  }
}

mod set_operations_on_associations {
  use super::*;

  // Union merges by key (last value wins for a shared key), preserving
  // first-seen key order, and returns an association.
  #[test]
  fn union_merges_by_key() {
    assert_eq!(
      interpret("Union[<|a -> 1, b -> 2|>, <|c -> 3|>]").unwrap(),
      "<|a -> 1, b -> 2, c -> 3|>"
    );
    assert_eq!(
      interpret("Union[<|a -> 1, b -> 2|>, <|a -> 9, c -> 3|>]").unwrap(),
      "<|a -> 9, b -> 2, c -> 3|>"
    );
    // Key order follows first appearance, not sorting.
    assert_eq!(
      interpret("Union[<|b -> 2, a -> 1|>, <|c -> 3|>]").unwrap(),
      "<|b -> 2, a -> 1, c -> 3|>"
    );
  }

  // Intersection keeps key->value pairs common to every association.
  #[test]
  fn intersection_by_pairs() {
    assert_eq!(
      interpret(
        "Intersection[<|a -> 1, b -> 2, c -> 3|>, <|b -> 9, c -> 9, d -> 9|>]"
      )
      .unwrap(),
      "<||>"
    );
    assert_eq!(
      interpret("Intersection[<|a -> 1, b -> 2, c -> 3|>, <|a -> 1, b -> 9|>]")
        .unwrap(),
      "<|a -> 1|>"
    );
  }

  // Complement removes the first association's pairs that appear in any other.
  #[test]
  fn complement_by_pairs() {
    assert_eq!(
      interpret("Complement[<|a -> 1, b -> 2, c -> 3|>, <|b -> 9|>]").unwrap(),
      "<|a -> 1, b -> 2, c -> 3|>"
    );
    assert_eq!(
      interpret("Complement[<|a -> 1, b -> 2|>, <|b -> 2|>]").unwrap(),
      "<|a -> 1|>"
    );
  }
}

mod subsequences {
  use super::*;

  #[test]
  fn subsequences_all() {
    assert_eq!(
      interpret("Subsequences[{a, b, c}]").unwrap(),
      "{{}, {a}, {b}, {c}, {a, b}, {b, c}, {a, b, c}}"
    );
  }

  #[test]
  fn subsequences_fixed_length() {
    assert_eq!(
      interpret("Subsequences[{a, b, c}, {2}]").unwrap(),
      "{{a, b}, {b, c}}"
    );
  }

  #[test]
  fn subsequences_length_range() {
    assert_eq!(
      interpret("Subsequences[{a, b, c, d}, {2, 3}]").unwrap(),
      "{{a, b}, {b, c}, {c, d}, {a, b, c}, {b, c, d}}"
    );
  }

  #[test]
  fn subsequences_empty() {
    assert_eq!(interpret("Subsequences[{}]").unwrap(), "{{}}");
  }

  #[test]
  fn subsequences_zero_length() {
    assert_eq!(interpret("Subsequences[{a, b}, {0, 0}]").unwrap(), "{{}}");
  }

  // Subsequences[list, n] gives every contiguous subsequence of length 0..n,
  // not only those of length exactly n.
  #[test]
  fn subsequences_max_length_integer() {
    assert_eq!(
      interpret("Subsequences[{1, 2, 3}, 2]").unwrap(),
      "{{}, {1}, {2}, {3}, {1, 2}, {2, 3}}"
    );
    assert_eq!(
      interpret("Subsequences[{1, 2, 3, 4}, 2]").unwrap(),
      "{{}, {1}, {2}, {3}, {4}, {1, 2}, {2, 3}, {3, 4}}"
    );
  }

  #[test]
  fn subsequences_integer_bounds() {
    assert_eq!(interpret("Subsequences[{1, 2, 3, 4}, 0]").unwrap(), "{{}}");
    assert_eq!(
      interpret("Subsequences[{1, 2, 3, 4}, 1]").unwrap(),
      "{{}, {1}, {2}, {3}, {4}}"
    );
    // n exceeding the length is clamped to the full set.
    assert_eq!(
      interpret("Subsequences[{1, 2, 3}, 5]").unwrap(),
      "{{}, {1}, {2}, {3}, {1, 2}, {2, 3}, {1, 2, 3}}"
    );
  }
}

mod tuples {
  use super::*;

  // Tuples built every prefix level and cloned each tuple from the previous
  // one, and `x = …` kept the value twice: Tuples[{-1, 0, 1}, 12] took
  // 2.6 GB (CompetingCellularAutomata). One copy of the 59049 10-tuples
  // below is about 60 MB.
  #[test]
  fn assigned_tuples_are_held_once() {
    assert_eq!(
      interpret(
        "m0 = MemoryInUse[]; t = Tuples[{-1, 0, 1}, 10]; \
         {Length[t], t[[1]], t[[-1]], MemoryInUse[] - m0 < 10^8}"
      )
      .unwrap(),
      "{59049, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1}, \
       {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, True}"
    );
  }

  #[test]
  fn pairs() {
    assert_eq!(
      interpret("Tuples[{a, b}, 2]").unwrap(),
      "{{a, a}, {a, b}, {b, a}, {b, b}}"
    );
  }

  #[test]
  fn triples() {
    assert_eq!(
      interpret("Tuples[{0, 1}, 3]").unwrap(),
      "{{0, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, 1, 1}, {1, 0, 0}, {1, 0, 1}, {1, 1, 0}, {1, 1, 1}}"
    );
  }

  #[test]
  fn singles() {
    assert_eq!(
      interpret("Tuples[{a, b, c}, 1]").unwrap(),
      "{{a}, {b}, {c}}"
    );
  }

  #[test]
  fn empty_tuple() {
    assert_eq!(interpret("Tuples[{a, b}, 0]").unwrap(), "{{}}");
  }
}

mod tuples_extended {
  use super::*;

  #[test]
  fn list_of_lists() {
    assert_eq!(
      interpret("Tuples[{{a, b}, {1, 2, 3}}]").unwrap(),
      "{{a, 1}, {a, 2}, {a, 3}, {b, 1}, {b, 2}, {b, 3}}"
    );
  }

  #[test]
  fn function_head() {
    assert_eq!(
      interpret("Tuples[f[a, b, c], 2]").unwrap(),
      "{f[a, a], f[a, b], f[a, c], f[b, a], f[b, b], f[b, c], f[c, a], f[c, b], f[c, c]}"
    );
  }

  #[test]
  fn list_of_function_heads() {
    assert_eq!(
      interpret("Tuples[{f[a, b], g[c, d]}]").unwrap(),
      "{{a, c}, {a, d}, {b, c}, {b, d}}"
    );
  }
}

mod map_thread_extended {
  use super::*;

  #[test]
  fn with_level() {
    assert_eq!(
      interpret("MapThread[f, {{{a, b}, {c, d}}, {{e, f}, {g, h}}}, 2]")
        .unwrap(),
      "{{f[a, e], f[b, f]}, {f[c, g], f[d, h]}}"
    );
  }
}

mod inner_extended {
  use super::*;

  #[test]
  fn inner_default_combiner() {
    assert_eq!(
      interpret("Inner[f, {a, b, c}, {x, y, z}]").unwrap(),
      "f[a, x] + f[b, y] + f[c, z]"
    );
  }

  #[test]
  fn inner_times_plus() {
    assert_eq!(
      interpret("Inner[Times, {a, b, c}, {x, y, z}, Plus]").unwrap(),
      "a*x + b*y + c*z"
    );
  }

  #[test]
  fn matrix_and_or() {
    assert_eq!(
      interpret("Inner[And, {{False, False}, {False, True}}, {{True, False}, {True, True}}, Or]")
        .unwrap(),
      "{{False, False}, {True, True}}"
    );
  }

  #[test]
  fn nested_lists() {
    assert_eq!(
      interpret("Inner[f, {{{a, b}}, {{c, d}}}, {{1}, {2}}, g]").unwrap(),
      "{{{g[f[a, 1], f[b, 2]]}}, {{g[f[c, 1], f[d, 2]]}}}"
    );
  }
}

mod outer_extended {
  use super::*;

  #[test]
  fn matrix_times() {
    assert_eq!(
      interpret("Outer[Times, {{a, b}, {c, d}}, {{1, 2}, {3, 4}}]").unwrap(),
      "{{{{a, 2*a}, {3*a, 4*a}}, {{b, 2*b}, {3*b, 4*b}}}, {{{c, 2*c}, {3*c, 4*c}}, {{d, 2*d}, {3*d, 4*d}}}}"
    );
  }

  #[test]
  fn three_lists() {
    assert_eq!(
      interpret("Outer[f, {a, b}, {x, y, z}, {1, 2}]").unwrap(),
      "{{{f[a, x, 1], f[a, x, 2]}, {f[a, y, 1], f[a, y, 2]}, {f[a, z, 1], f[a, z, 2]}}, {{f[b, x, 1], f[b, x, 2]}, {f[b, y, 1], f[b, y, 2]}, {f[b, z, 1], f[b, z, 2]}}}"
    );
  }

  #[test]
  fn non_list_head() {
    // Outer should thread through non-List heads, preserving them.
    assert_eq!(
      interpret("Outer[g, f[a, b], f[c, d]]").unwrap(),
      "f[f[g[a, c], g[a, d]], f[g[b, c], g[b, d]]]"
    );
  }

  #[test]
  fn non_list_head_asymmetric() {
    assert_eq!(
      interpret("Outer[g, f[a, b, c], f[d, e]]").unwrap(),
      "f[f[g[a, d], g[a, e]], f[g[b, d], g[b, e]], f[g[c, d], g[c, e]]]"
    );
  }

  #[test]
  fn non_list_head_single_element() {
    assert_eq!(
      interpret("Outer[g, f[a], f[c, d]]").unwrap(),
      "f[f[g[a, c], g[a, d]]]"
    );
  }

  #[test]
  fn mixed_heads_return_unevaluated() {
    // Different heads should return an error or unevaluated form.
    // Mathematica gives Outer::heads error and returns unevaluated.
    assert_eq!(
      interpret("Outer[g, f[a, b], {c, d}]").unwrap(),
      "Outer[g, f[a, b], {c, d}]"
    );
  }

  #[test]
  fn level_spec_single() {
    // Outer[f, nested, flat, 1] — descend 1 level into the nested list,
    // treating sublists as atomic elements.
    assert_eq!(
      interpret("Outer[f, {{a, b}, {c, d}}, {x, y}, 1]").unwrap(),
      "{{f[{a, b}, x], f[{a, b}, y]}, {f[{c, d}, x], f[{c, d}, y]}}"
    );
  }

  // When the LAST argument to `Outer` is a SparseArray, wolframscript
  // wraps the leaves as SparseArray[…] with the function applied to the
  // accumulated outer values plus each sparse value/default. The earlier
  // arguments densify normally.
  #[test]
  fn sparse_array_pair() {
    assert_eq!(
      interpret(
        "Outer[f, SparseArray[{{1, 2} -> a, {2, 1} -> b}], \
         SparseArray[{{1, 2} -> c, {2, 1} -> d}]]"
      )
      .unwrap(),
      "{{SparseArray[Automatic, {2, 2}, f[0, 0], \
       {1, {{0, 1, 2}, {{2}, {1}}}, {f[0, c], f[0, d]}}], \
       SparseArray[Automatic, {2, 2}, f[a, 0], \
       {1, {{0, 1, 2}, {{2}, {1}}}, {f[a, c], f[a, d]}}]}, \
       {SparseArray[Automatic, {2, 2}, f[b, 0], \
       {1, {{0, 1, 2}, {{2}, {1}}}, {f[b, c], f[b, d]}}], \
       SparseArray[Automatic, {2, 2}, f[0, 0], \
       {1, {{0, 1, 2}, {{2}, {1}}}, {f[0, c], f[0, d]}}]}}"
    );
  }

  // Band[{i, j}] -> v inside a SparseArray rule list expands to the
  // diagonal of values starting at (i, j), stepping by (1, 1), until
  // either dimension hits the bound.
  #[test]
  fn sparse_array_band_main_diagonal() {
    assert_eq!(
      interpret("Normal[SparseArray[{Band[{1, 1}] -> 1}, {3, 3}]]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{Band[{1, 1}] -> x}, {3, 3}]]").unwrap(),
      "{{x, 0, 0}, {0, x, 0}, {0, 0, x}}"
    );
  }

  // Pattern rules and Band rules can share one rule list.
  #[test]
  fn sparse_array_pattern_and_band_rules_mixed() {
    assert_eq!(
      interpret(
        "Normal[SparseArray[{{i_, i_} -> i, Band[{1, 2}] -> r, \
         Band[{2, 1}] -> r}, {4, 4}]]"
      )
      .unwrap(),
      "{{1, r, 0, 0}, {r, 2, r, 0}, {0, r, 3, r}, {0, 0, r, 4}}"
    );
  }

  // The `Solve` that finds a condition's positions runs quietly and leaves
  // nothing behind: its `Solve::ifun` reached `$MessageList` and a front
  // end's message list (an internal `Quiet` without a restore).
  #[test]
  fn sparse_array_condition_rule_leaves_no_messages() {
    clear_state();
    let r = woxi::interpret_with_stdout(
      "s = SparseArray[{{i_, j_} /; Abs[i - j] == 1 -> 1}, {3, 3}]; \
       {Normal[s], $MessageList}",
    )
    .unwrap();
    assert_eq!(r.result, "{{{0, 1, 0}, {1, 0, 1}, {0, 1, 0}}, {}}");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }

  // MatrixForm of a SparseArray is drawn as the dense matrix.
  #[test]
  fn matrix_form_of_sparse_array_draws_dense_matrix() {
    let svg = interpret(
      "ExportString[MatrixForm[SparseArray[{{1, 1} -> a, {2, 2} -> b}, \
       {2, 2}]], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("SparseArray"), "{svg}");
    assert!(
      svg.contains(">a</text>") && svg.contains(">b</text>"),
      "{svg}"
    );
    let tf = interpret(
      "ExportString[TraditionalForm[MatrixForm[SparseArray[{{1, 1} -> a, \
       {2, 2} -> b}, {2, 2}]]], \"SVG\"]",
    )
    .unwrap();
    assert!(!tf.contains("SparseArray"), "{tf}");
  }

  // The list cells of a deeper MatrixForm array are typeset as nested
  // parenthesized column vectors (or matrices), not spelled with braces —
  // also when the MatrixForm sits inside another expression.
  #[test]
  fn traditional_matrix_form_nests_list_cells_as_column_vectors() {
    let boxes =
      interpret("ToString[TraditionalForm[f[MatrixForm[{{{a, b}, {c, d}}}]]]]")
        .unwrap();
    assert!(boxes.contains("GridBox[{{a}, {b}}"), "{boxes}");
    assert!(boxes.contains("GridBox[{{c}, {d}}"), "{boxes}");
    assert!(!boxes.contains("RowBox[{{"), "{boxes}");
    // A matrix cell stays a nested matrix.
    let nested = interpret(
      "ToString[TraditionalForm[MatrixForm[{{{{a, b}, {c, d}}, x}}]]]",
    )
    .unwrap();
    assert!(nested.contains("GridBox[{{a, b}, {c, d}}"), "{nested}");
    // A flat list is a column vector.
    let vector =
      interpret("ToString[TraditionalForm[MatrixForm[{a, b, c}]]]").unwrap();
    assert!(vector.contains("GridBox[{{a}, {b}, {c}}"), "{vector}");
    // The drawn 3D cells carry their own parentheses inside the outer pair.
    let svg = interpret(
      "ExportString[TraditionalForm[f[MatrixForm[{{{a, b}, {c, d}}}]]], \
       \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains(">{</text>"), "{svg}");
  }

  // A styled TraditionalForm matrix inside a Column (the shape a
  // `Style[Row[{Column[{label, TraditionalForm[MatrixForm[m]]}]}], 12]`
  // layout pushes its style down into) is still drawn as a bracketed grid,
  // not flattened into one line of text.
  #[test]
  fn styled_traditional_matrix_form_in_column_keeps_grid() {
    for code in [
      "ExportString[Column[{Style[TraditionalForm[MatrixForm[{{a, b}, \
       {c, d}}]], 12]}], \"SVG\"]",
      "ExportString[Style[Row[{\" \", Column[{\"o\", \
       TraditionalForm[MatrixForm[{{a, b}, {c, d}}]]}]}], 12], \"SVG\"]",
    ] {
      let svg = interpret(code).unwrap();
      assert!(svg.contains("<path"), "{code}: {svg}");
      assert!(svg.contains(">a</text>"), "{code}: {svg}");
      assert!(!svg.contains("MatrixForm"), "{code}: {svg}");
    }
  }

  // First/Last/Part on a 1-D SparseArray return the scalar entry (or the
  // default value) at that position, like a dense vector.
  #[test]
  fn sparse_array_element_access() {
    assert_eq!(interpret("First[SparseArray[{2 -> 9}, 3]]").unwrap(), "0");
    assert_eq!(
      interpret("First[SparseArray[{1 -> 5, 2 -> 6}, 3]]").unwrap(),
      "5"
    );
    assert_eq!(interpret("Last[SparseArray[{1 -> 9}, 3]]").unwrap(), "0");
    assert_eq!(interpret("SparseArray[{2 -> 9}, 3][[2]]").unwrap(), "9");
    assert_eq!(interpret("SparseArray[{2 -> 9}, 3][[1]]").unwrap(), "0");
    assert_eq!(interpret("SparseArray[{i_} :> i^2, 5][[3]]").unwrap(), "9");
  }

  // A bare Band rule (not wrapped in a rule list) is also accepted.
  #[test]
  fn sparse_array_bare_band_rule() {
    assert_eq!(
      interpret("Normal[SparseArray[Band[{1, 1}] -> 1, {3, 3}]]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[Band[{2, 1}] -> 9, {3, 3}]]").unwrap(),
      "{{0, 0, 0}, {9, 0, 0}, {0, 9, 0}}"
    );
  }

  // A Band starting below the main diagonal fills the subdiagonal until
  // it hits either edge. Multiple Band rules combine.
  #[test]
  fn sparse_array_band_subdiagonal() {
    assert_eq!(
      interpret(
        "Normal[SparseArray[{Band[{1, 1}] -> x, Band[{2, 1}] -> y}, {5, 5}]]"
      )
      .unwrap(),
      "{{x, 0, 0, 0, 0}, {y, x, 0, 0, 0}, {0, y, x, 0, 0}, \
       {0, 0, y, x, 0}, {0, 0, 0, y, x}}"
    );
  }

  // Band[{i, j}, {iMax, jMax}] limits the diagonal to the given endpoint.
  #[test]
  fn sparse_array_band_with_endpoint() {
    assert_eq!(
      interpret("Normal[SparseArray[{Band[{1, 1}, {3, 3}] -> x}, {5, 5}]]")
        .unwrap(),
      "{{x, 0, 0, 0, 0}, {0, x, 0, 0, 0}, {0, 0, x, 0, 0}, \
       {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}}"
    );
  }

  // Combining a Band rule with an explicit position rule: the FIRST
  // rule in the list wins for shared positions (here Band stays).
  #[test]
  fn sparse_array_band_with_explicit_rule() {
    assert_eq!(
      interpret(
        "Normal[SparseArray[{Band[{1, 1}] -> x, {5, 5} -> 9}, {5, 5}]]"
      )
      .unwrap(),
      "{{x, 0, 0, 0, 0}, {0, x, 0, 0, 0}, {0, 0, x, 0, 0}, \
       {0, 0, 0, x, 0}, {0, 0, 0, 0, x}}"
    );
    // When the explicit rule comes first, it overrides the Band at (5,5).
    assert_eq!(
      interpret(
        "Normal[SparseArray[{{5, 5} -> 9, Band[{1, 1}] -> x}, {5, 5}]]"
      )
      .unwrap(),
      "{{x, 0, 0, 0, 0}, {0, x, 0, 0, 0}, {0, 0, x, 0, 0}, \
       {0, 0, 0, x, 0}, {0, 0, 0, 0, 9}}"
    );
  }

  // `Band[{i, j}] -> v` with `v` a *list* assigns one value per band
  // position, in order — not the whole list at every position. Regression:
  // `expand_band_rules` used to clone the entire replacement for each
  // expanded position instead of indexing into it.
  #[test]
  fn sparse_array_band_list_value() {
    assert_eq!(
      interpret("Normal[SparseArray[{Band[{1, 2}] -> {10, 20, 30}}, {4, 4}]]")
        .unwrap(),
      "{{0, 10, 0, 0}, {0, 0, 20, 0}, {0, 0, 0, 30}, {0, 0, 0, 0}}"
    );
  }

  // `SparseArray[rules]` with no explicit dimensions still infers them from
  // a bare `Band[start] -> list` rule (the band's extent follows from its
  // start position and the list's length). Regression: dimension inference
  // only looked at explicit `{i, j} -> v` positions, leaving any
  // Band-only rule list unevaluated.
  #[test]
  fn sparse_array_band_infers_dims_from_value_length() {
    assert_eq!(
      interpret(
        "Normal[SparseArray[{Band[{1, 2}] -> {1, 1, 1}, \
         Band[{1, 1}] -> {2, 2, 2, 2}, Band[{2, 1}] -> {1, 1, 1}}]]"
      )
      .unwrap(),
      "{{2, 1, 0, 0}, {1, 2, 1, 0}, {0, 1, 2, 1}, {0, 0, 1, 2}}"
    );
    // LinearSolve on the inferred-dims SparseArray matches the dense case —
    // this is the exact tridiagonal-system shape a Crank-Nicolson step
    // (e.g. a Demonstration solving the time-dependent Schrödinger
    // equation) builds every iteration via `SparseArray[{Band[...] -> ...}]`
    // with no explicit dimensions.
    assert_eq!(
      interpret(
        "LinearSolve[SparseArray[{Band[{1, 2}] -> {1, 1, 1}, \
         Band[{1, 1}] -> {2, 2, 2, 2}, Band[{2, 1}] -> {1, 1, 1}}], \
         {1, 2, 3, 4}]"
      )
      .unwrap(),
      interpret(
        "LinearSolve[{{2, 1, 0, 0}, {1, 2, 1, 0}, {0, 1, 2, 1}, \
         {0, 0, 1, 2}}, {1, 2, 3, 4}]"
      )
      .unwrap()
    );
  }

  // A 1-D pattern rule `{i_} :> expr` fills each position with the value of
  // `expr` evaluated at the position index.
  #[test]
  fn sparse_array_pattern_rule_1d() {
    assert_eq!(
      interpret("Normal[SparseArray[{i_} :> i, 5]]").unwrap(),
      "{1, 2, 3, 4, 5}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{i_} :> i^2, 4]]").unwrap(),
      "{1, 4, 9, 16}"
    );
  }

  // A 2-D pattern rule binds both index variables. Repeated variables
  // (`{i_, i_}`) only match the diagonal.
  #[test]
  fn sparse_array_pattern_rule_2d() {
    assert_eq!(
      interpret("Normal[SparseArray[{i_, j_} :> i + j, {2, 3}]]").unwrap(),
      "{{2, 3, 4}, {3, 4, 5}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{i_, i_} :> 1, {3, 3}]]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
  }

  // A LIST of rules may mix explicit positions, pattern rules, and
  // Alternatives-of-position rules; for each position the FIRST matching
  // rule (in list order) wins — so `{2, 2} -> 5` beats the later diagonal
  // pattern. Regression test for resistor_mesh.wls, whose graph Laplacian
  // is built exactly this way.
  #[test]
  fn sparse_array_mixed_rule_list() {
    assert_eq!(
      interpret(
        "Normal[SparseArray[{{2, 2} -> 5, {i_, i_} :> 10 i, \
         {1, 2} | {3, 1} -> -1}, {3, 3}]]"
      )
      .unwrap(),
      "{{10, -1, 0}, {0, 5, 0}, {-1, 0, 30}}"
    );
    // The canonical CSR form must also match wolframscript.
    assert_eq!(
      interpret(
        "SparseArray[{{2, 2} -> 5, {i_, i_} :> 10 i, \
         {1, 2} | {3, 1} -> -1}, {3, 3}]"
      )
      .unwrap(),
      "SparseArray[Automatic, {3, 3}, 0, {1, {{0, 2, 3, 5}, \
       {{1}, {2}, {2}, {1}, {3}}}, {10, -1, 5, -1, 30}}]"
    );
  }

  // A `/; cond` condition on the pattern restricts which positions are
  // filled; the rest take the (default 0) background value.
  #[test]
  fn sparse_array_pattern_rule_condition() {
    assert_eq!(
      interpret("Normal[SparseArray[{i_} /; i > 2 :> i, 5]]").unwrap(),
      "{0, 0, 3, 4, 5}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{i_, j_} /; i <= j :> 1, {3, 3}]]")
        .unwrap(),
      "{{1, 1, 1}, {0, 1, 1}, {0, 0, 1}}"
    );
  }

  #[test]
  fn sparse_array_with_list() {
    // wolframscript collapses Outer[Times, …SparseArray…] into a single
    // SparseArray (default 0) since Times[…, 0] = 0 always defaults.
    assert_eq!(
      interpret(
        "Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], {c, d}]"
      )
      .unwrap(),
      "SparseArray[Automatic, {2, 2, 2}, 0, {1, {{0, 2, 4}, \
       {{2, 1}, {2, 2}, {1, 1}, {1, 2}}}, {a*c, a*d, b*c, b*d}}]"
    );
  }

  #[test]
  fn level_spec_per_list() {
    // Per-list level specs: descend 1 level in first, 1 level in second.
    assert_eq!(
      interpret("Outer[f, {a, b}, {x, y}, 1, 1]").unwrap(),
      "{{f[a, x], f[a, y]}, {f[b, x], f[b, y]}}"
    );
  }

  #[test]
  fn level_spec_asymmetric() {
    // Descend 1 level in first list, 2 levels in second.
    assert_eq!(
      interpret("Outer[f, {a, b}, {{x, y}, {z, w}}, 1, 2]").unwrap(),
      "{{{f[a, x], f[a, y]}, {f[a, z], f[a, w]}}, {{f[b, x], f[b, y]}, {f[b, z], f[b, w]}}}"
    );
  }

  #[test]
  fn level_spec_shallow_second() {
    // Descend 1 level in each, treating inner lists as atomic.
    assert_eq!(
      interpret("Outer[f, {a, b}, {{x, y}, {z, w}}, 1, 1]").unwrap(),
      "{{f[a, {x, y}], f[a, {z, w}]}, {f[b, {x, y}], f[b, {z, w}]}}"
    );
  }

  #[test]
  fn level_spec_both_nested() {
    assert_eq!(
      interpret("Outer[f, {{a, b}, {c, d}}, {{x, y}, {z, w}}, 1, 1]").unwrap(),
      "{{f[{a, b}, {x, y}], f[{a, b}, {z, w}]}, {f[{c, d}, {x, y}], f[{c, d}, {z, w}]}}"
    );
  }

  #[test]
  fn level_spec_times() {
    assert_eq!(
      interpret("Outer[Times, {{a, b}, {c, d}}, {x, y}, 1]").unwrap(),
      "{{{a*x, b*x}, {a*y, b*y}}, {{c*x, d*x}, {c*y, d*y}}}"
    );
  }

  #[test]
  fn level_spec_ragged() {
    assert_eq!(
      interpret("Outer[f, {{1, 2}, {3}}, {{a, b}, {c}}, 1]").unwrap(),
      "{{f[{1, 2}, {a, b}], f[{1, 2}, {c}]}, {f[{3}, {a, b}], f[{3}, {c}]}}"
    );
  }
}

mod map_indexed {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("MapIndexed[f, {a, b, c}]").unwrap(),
      "{f[a, {1}], f[b, {2}], f[c, {3}]}"
    );
  }

  #[test]
  fn association() {
    // On an association, f is applied to each value with index {Key[key]}.
    assert_eq!(
      interpret("MapIndexed[f, <|\"x\" -> 10, \"y\" -> 20|>]").unwrap(),
      "<|x -> f[10, {Key[x]}], y -> f[20, {Key[y]}]|>"
    );
  }

  // MapIndexed threads over any head, keeping it.
  #[test]
  fn non_list_head() {
    assert_eq!(
      interpret("MapIndexed[f, g[x, y]]").unwrap(),
      "g[f[x, {1}], f[y, {2}]]"
    );
    assert_eq!(
      interpret("MapIndexed[#2 &, h[a, b, c]]").unwrap(),
      "h[{1}, {2}, {3}]"
    );
  }

  #[test]
  fn association_mixed_keys() {
    assert_eq!(
      interpret("MapIndexed[f, <|\"a\" -> 1, a -> 2, 1 -> 1|>]").unwrap(),
      "<|a -> f[1, {Key[a]}], a -> f[2, {Key[a]}], 1 -> f[1, {Key[1]}]|>"
    );
  }

  #[test]
  fn level_spec_2() {
    assert_eq!(
      interpret("MapIndexed[f, {{a, b}, {c, d}}, {2}]").unwrap(),
      "{{f[a, {1, 1}], f[b, {1, 2}]}, {f[c, {2, 1}], f[d, {2, 2}]}}"
    );
  }

  #[test]
  fn level_spec_1() {
    assert_eq!(
      interpret("MapIndexed[f, {{a, b}, {c, d}}, {1}]").unwrap(),
      "{f[{a, b}, {1}], f[{c, d}, {2}]}"
    );
  }

  #[test]
  fn heads_true_basic() {
    assert_eq!(
      interpret("MapIndexed[f, {a, b, c}, Heads->True]").unwrap(),
      "f[List, {0}][f[a, {1}], f[b, {2}], f[c, {3}]]"
    );
  }

  #[test]
  fn heads_true_nested_level_one() {
    assert_eq!(
      interpret("MapIndexed[f, {a, {b, c}}, Heads->True]").unwrap(),
      "f[List, {0}][f[a, {1}], f[{b, c}, {2}]]"
    );
  }

  #[test]
  fn heads_true_with_level_spec() {
    assert_eq!(
      interpret("MapIndexed[f, {a, b}, {1}, Heads -> True]").unwrap(),
      "f[List, {0}][f[a, {1}], f[b, {2}]]"
    );
  }

  // `{-1}` selects every atomic leaf, threading the position index. The
  // mathics doctest in test_cases.rs case 3356 walks a deep nested
  // listified expression — pin the simpler shape here so a regression
  // surfaces directly rather than blowing up in the chained statement.
  #[test]
  fn level_spec_neg_one_visits_atoms_only() {
    assert_eq!(
      interpret("MapIndexed[#2 &, {a, {b, {c}}}, {-1}]").unwrap(),
      "{{1}, {{2, 1}, {{2, 2, 1}}}}"
    );
  }

  // With Heads -> True at level {-1}, the head of every compound node is
  // also rewritten — the head's position is the parent's position with
  // `0` appended.
  #[test]
  fn level_spec_neg_one_with_heads_rewrites_head() {
    assert_eq!(
      interpret("MapIndexed[#2 &, {a, {b}}, {-1}, Heads -> True]").unwrap(),
      "{0}[{1}, {2, 0}[{2, 1}]]"
    );
  }

  // Round-trip identity: extracting each leaf at its `MapIndexed`-found
  // position reconstructs the original expression. This matches case
  // 3358's chained-statement doctest end-to-end.
  #[test]
  fn level_spec_neg_one_round_trip_via_extract() {
    assert_eq!(
      interpret(
        "expr = a + b * f[g] * c ^ e; \
         listified = Apply[List, expr, {0, Infinity}]; \
         MapIndexed[Extract[expr, #2] &, listified, {-1}, Heads -> True]"
      )
      .unwrap(),
      "a + b*c^e*f[g]"
    );
  }
}

mod tensor_symmetry {
  use super::*;

  #[test]
  fn antisymmetric_3x3() {
    // M[i,j] = -M[j,i]; diagonal zero.
    assert_eq!(
      interpret("TensorSymmetry[{{0, 5, 6}, {-5, 0, 3}, {-6, -3, 0}}]")
        .unwrap(),
      "Antisymmetric[{1, 2}]"
    );
  }

  #[test]
  fn antisymmetric_2x2() {
    assert_eq!(
      interpret("TensorSymmetry[{{0, 5}, {-5, 0}}]").unwrap(),
      "Antisymmetric[{1, 2}]"
    );
  }

  #[test]
  fn symmetric_3x3() {
    assert_eq!(
      interpret("TensorSymmetry[{{1, 2, 3}, {2, 4, 5}, {3, 5, 6}}]").unwrap(),
      "Symmetric[{1, 2}]"
    );
  }

  #[test]
  fn symmetric_2x2() {
    assert_eq!(
      interpret("TensorSymmetry[{{1, 2}, {2, 4}}]").unwrap(),
      "Symmetric[{1, 2}]"
    );
  }

  #[test]
  fn identity_matrix_is_symmetric() {
    assert_eq!(
      interpret("TensorSymmetry[IdentityMatrix[3]]").unwrap(),
      "Symmetric[{1, 2}]"
    );
  }

  #[test]
  fn all_zero_matrix() {
    assert_eq!(
      interpret("TensorSymmetry[{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}]").unwrap(),
      "ZeroSymmetric[{}]"
    );
  }

  #[test]
  fn generic_matrix() {
    // Neither symmetric nor antisymmetric.
    assert_eq!(
      interpret("TensorSymmetry[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn tensors_without_symmetry() {
    // A vector, a number and a non-square matrix have no slots to exchange.
    assert_eq!(interpret("TensorSymmetry[{1, 2, 3}]").unwrap(), "{}");
    assert_eq!(interpret("TensorSymmetry[5]").unwrap(), "{}");
    assert_eq!(
      interpret("TensorSymmetry[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "{}"
    );
    // A symbol may stand for any tensor.
    assert_eq!(interpret("TensorSymmetry[x]").unwrap(), "TensorSymmetry[x]");
  }
}

mod tensor_product {
  use super::*;

  #[test]
  fn two_vectors() {
    assert_eq!(
      interpret("TensorProduct[{a, b}, {c, d}]").unwrap(),
      "{{a*c, a*d}, {b*c, b*d}}"
    );
  }

  #[test]
  fn three_vectors() {
    assert_eq!(
      interpret("TensorProduct[{a, b}, {c, d}, {e, f}]").unwrap(),
      "{{{a*c*e, a*c*f}, {a*d*e, a*d*f}}, {{b*c*e, b*c*f}, {b*d*e, b*d*f}}}"
    );
  }

  #[test]
  fn numeric() {
    assert_eq!(
      interpret("TensorProduct[{1, 2}, {3, 4}]").unwrap(),
      "{{3, 4}, {6, 8}}"
    );
  }

  #[test]
  fn operator_short_form() {
    // The \[TensorProduct] operator (U+F3DA) parses as TensorProduct.
    assert_eq!(
      interpret("{a, b} \\[TensorProduct] {c, d}").unwrap(),
      "{{a*c, a*d}, {b*c, b*d}}"
    );
  }

  #[test]
  fn operator_audit_case() {
    // Audit case: three-fold TensorProduct via the operator.
    assert_eq!(
      interpret(
        "{2, 3} \\[TensorProduct] {{a, b}, {c, d}} \\[TensorProduct] {x, y}"
      )
      .unwrap(),
      "{{{{2*a*x, 2*a*y}, {2*b*x, 2*b*y}}, {{2*c*x, 2*c*y}, {2*d*x, 2*d*y}}}, {{{3*a*x, 3*a*y}, {3*b*x, 3*b*y}}, {{3*c*x, 3*c*y}, {3*d*x, 3*d*y}}}}"
    );
  }

  // Two symbolic atoms can't be contracted, so the product stays a symbolic
  // TensorProduct, rendered with the U+F3DA operator (matching wolframscript).
  #[test]
  fn symbolic_atoms_stay_symbolic() {
    assert_eq!(interpret("TensorProduct[a, b]").unwrap(), "a \u{F3DA} b");
    assert_eq!(
      interpret("TensorProduct[a, b, c]").unwrap(),
      "a \u{F3DA} b \u{F3DA} c"
    );
  }

  // Scalars (rank-0 NumericQ quantities) factor out and multiply via Times.
  #[test]
  fn scalars_distribute_via_times() {
    assert_eq!(interpret("TensorProduct[2, 3]").unwrap(), "6");
    assert_eq!(interpret("TensorProduct[2, 3, a]").unwrap(), "6*a");
    // Scalar position is irrelevant; it always factors out.
    assert_eq!(
      interpret("TensorProduct[a, 2, b]").unwrap(),
      "2*a \u{F3DA} b"
    );
    assert_eq!(
      interpret("TensorProduct[Pi, {a, b}]").unwrap(),
      "{a*Pi, b*Pi}"
    );
  }

  // A symbolic atom mixed with arrays keeps the symbolic factor; consecutive
  // arrays still contract via Outer.
  #[test]
  fn mixed_symbol_and_arrays() {
    assert_eq!(
      interpret("TensorProduct[a, {1, 2}]").unwrap(),
      "a \u{F3DA} {1, 2}"
    );
    assert_eq!(
      interpret("TensorProduct[{1, 2}, {a, b}, c]").unwrap(),
      "{{a, b}, {2*a, 2*b}} \u{F3DA} c"
    );
    // A scalar between two arrays factors out, making them adjacent so they
    // contract via Outer.
    assert_eq!(
      interpret("TensorProduct[{1, 2}, 2, {3, 4}]").unwrap(),
      "{{6, 8}, {12, 16}}"
    );
  }

  // A single argument returns itself.
  #[test]
  fn single_argument() {
    assert_eq!(interpret("TensorProduct[a]").unwrap(), "a");
    assert_eq!(interpret("TensorProduct[{1, 2}]").unwrap(), "{1, 2}");
  }

  // InputForm and FullForm keep the U+F3DA operator form (matching
  // wolframscript), not the head form `TensorProduct[...]`. Operands that
  // bind looser than the product are parenthesized.
  #[test]
  fn input_form_keeps_operator() {
    assert_eq!(
      interpret("ToString[TensorProduct[a, b], InputForm]").unwrap(),
      "a \u{F3DA} b"
    );
    assert_eq!(
      interpret("ToString[TensorProduct[a, b, c], InputForm]").unwrap(),
      "a \u{F3DA} b \u{F3DA} c"
    );
    assert_eq!(
      interpret("FullForm[TensorProduct[a, b]]").unwrap(),
      "FullForm[a \u{F3DA} b]"
    );
    // Plus operand is parenthesized in both OutputForm and InputForm.
    assert_eq!(
      interpret("TensorProduct[a + b, c]").unwrap(),
      "(a + b) \u{F3DA} c"
    );
    assert_eq!(
      interpret("ToString[TensorProduct[a + b, c], InputForm]").unwrap(),
      "(a + b) \u{F3DA} c"
    );
  }
}

mod position_largest_smallest {
  use super::*;

  // 1-based positions of all occurrences of the max / min element.
  #[test]
  fn basic() {
    assert_eq!(
      interpret("PositionLargest[{3, 1, 4, 1, 5}]").unwrap(),
      "{5}"
    );
    assert_eq!(
      interpret("PositionSmallest[{3, 1, 4, 1, 5}]").unwrap(),
      "{2, 4}"
    );
  }

  #[test]
  fn ties() {
    // Every occurrence of the extremum is reported, in ascending order.
    assert_eq!(
      interpret("PositionLargest[{1, 3, 2, 3}]").unwrap(),
      "{2, 4}"
    );
    assert_eq!(
      interpret("PositionLargest[{1.5, 2.5, 2.5}]").unwrap(),
      "{2, 3}"
    );
  }

  // A second argument asks for the n extreme *values*, each as its own
  // sublist of positions.
  #[test]
  fn n_extreme_values() {
    assert_eq!(
      interpret("PositionLargest[{1, 5, 3, 5, 2}, 2]").unwrap(),
      "{{4, 2}, {3}}"
    );
    assert_eq!(
      interpret("PositionLargest[{1, 5, 3, 5, 2}, 3]").unwrap(),
      "{{4, 2}, {3}, {5}}"
    );
    assert_eq!(
      interpret("PositionLargest[{4, 1, 3, 2}, 2]").unwrap(),
      "{{1}, {3}}"
    );
    assert_eq!(
      interpret("PositionSmallest[{1, 5, 3, 5, 2}, 2]").unwrap(),
      "{{1}, {5}}"
    );
    assert_eq!(
      interpret("PositionSmallest[{4, 1, 3, 2}, 3]").unwrap(),
      "{{2}, {4}, {3}}"
    );
    assert_eq!(
      interpret("PositionSmallest[{1, 1, 2, 2}, 2]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
    // Asking for more values than there are distinct ones gives them all.
    assert_eq!(
      interpret("PositionLargest[{4, 1, 3, 2}, 10]").unwrap(),
      "{{1}, {3}, {4}, {2}}"
    );
    assert_eq!(interpret("PositionLargest[{3}, 2]").unwrap(), "{{1}}");
    // Zero values is an empty result, not an error.
    assert_eq!(
      interpret("PositionLargest[{1, 5, 3, 5, 2}, 0]").unwrap(),
      "{}"
    );
    // Automatic is the one-argument form: a flat list of positions.
    assert_eq!(
      interpret("PositionLargest[{1, 5, 3, 5, 2}, Automatic]").unwrap(),
      "{2, 4}"
    );
    assert_eq!(
      interpret("PositionSmallest[{1, 5, 3, 5, 2}, Automatic]").unwrap(),
      "{1}"
    );
  }

  // Within a sublist wolframscript reports PositionLargest's positions
  // descending — it builds the ascending grouping and reverses the whole
  // structure — except when a single value is asked for, which takes the
  // one-argument path and stays ascending. PositionSmallest never reverses.
  #[test]
  fn n_extreme_values_position_order() {
    assert_eq!(
      interpret("PositionLargest[{2, 2, 2}, 1]").unwrap(),
      "{{1, 2, 3}}"
    );
    assert_eq!(
      interpret("PositionLargest[{2, 2, 2}, 2]").unwrap(),
      "{{3, 2, 1}}"
    );
    assert_eq!(
      interpret("PositionLargest[{5, 1, 5, 1, 5}, 1]").unwrap(),
      "{{1, 3, 5}}"
    );
    assert_eq!(
      interpret("PositionLargest[{5, 1, 5, 1, 5}, 2]").unwrap(),
      "{{5, 3, 1}, {4, 2}}"
    );
    assert_eq!(
      interpret("PositionSmallest[{1, 1, 2, 2}, 1]").unwrap(),
      "{{1, 2}}"
    );
  }

  #[test]
  fn negative_count_is_rejected() {
    let r = woxi::interpret_with_stdout("PositionLargest[{1, 5, 3, 5, 2}, -1]")
      .unwrap();
    assert_eq!(r.result, "PositionLargest[{1, 5, 3, 5, 2}, -1]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("PositionLargest::intpma")),
      "expected intpma, got {:?}",
      r.warnings
    );
  }
}

mod find_peaks {
  use super::*;

  #[test]
  fn local_maxima_with_positions() {
    // Each peak is {position, value}. Boundary elements that exceed their one
    // real neighbor count (the boundary acts as -Infinity).
    assert_eq!(
      interpret("FindPeaks[{1, 3, 2, 5, 1, 4}]").unwrap(),
      "{{2, 3}, {4, 5}, {6, 4}}"
    );
    assert_eq!(
      interpret("FindPeaks[{0, 5, 0, 3, 0, 8, 0}]").unwrap(),
      "{{2, 5}, {4, 3}, {6, 8}}"
    );
    // Monotonic data: only the last (or first) element peaks.
    assert_eq!(interpret("FindPeaks[{1, 2, 3}]").unwrap(), "{{3, 3}}");
    assert_eq!(interpret("FindPeaks[{5, 3, 1}]").unwrap(), "{{1, 5}}");
    // Every isolated local maximum, including the boundary ones.
    assert_eq!(
      interpret("FindPeaks[{2, 1, 2, 1, 2}]").unwrap(),
      "{{1, 2}, {3, 2}, {5, 2}}"
    );
  }

  #[test]
  fn plateaus_report_center_position() {
    // A flat plateau peak is reported at the mean of its positions, so a
    // two-wide plateau yields a half-integer center.
    assert_eq!(interpret("FindPeaks[{1, 3, 3, 1}]").unwrap(), "{{5/2, 3}}");
    assert_eq!(interpret("FindPeaks[{1, 3, 3, 3, 1}]").unwrap(), "{{3, 3}}");
    assert_eq!(
      interpret("FindPeaks[{1, 2, 3, 3, 3, 2, 5}]").unwrap(),
      "{{4, 3}, {7, 5}}"
    );
  }

  // A plateau that runs into a list boundary is reported at that boundary
  // index rather than at the plateau's center, and only counts at all when it
  // is at most two elements long.
  #[test]
  fn boundary_plateaus_report_the_boundary_index() {
    assert_eq!(interpret("FindPeaks[{3, 3, 1}]").unwrap(), "{{1, 3}}");
    assert_eq!(interpret("FindPeaks[{1, 3, 3}]").unwrap(), "{{3, 3}}");
    assert_eq!(interpret("FindPeaks[{5, 5, 1, 1}]").unwrap(), "{{1, 5}}");
    assert_eq!(interpret("FindPeaks[{2, 2, 9, 9}]").unwrap(), "{{4, 9}}");
    assert_eq!(
      interpret("FindPeaks[{6, 6, 1, 1, 6, 6}]").unwrap(),
      "{{1, 6}, {6, 6}}"
    );
    // Three or more wide at a boundary is not a peak.
    assert_eq!(interpret("FindPeaks[{3, 3, 3, 1}]").unwrap(), "{}");
    assert_eq!(interpret("FindPeaks[{1, 3, 3, 3}]").unwrap(), "{}");
    assert_eq!(interpret("FindPeaks[{9, 9, 9, 2, 2}]").unwrap(), "{}");
    assert_eq!(
      interpret("FindPeaks[{6, 6, 6, 1, 1, 6}]").unwrap(),
      "{{6, 6}}"
    );
    // An interior plateau still reports its center, however wide.
    assert_eq!(
      interpret("FindPeaks[{1, 1, 5, 5, 1, 1}]").unwrap(),
      "{{7/2, 5}}"
    );
    assert_eq!(
      interpret("FindPeaks[{0, 0, 3, 3, 0, 0, 3, 3, 3, 0}]").unwrap(),
      "{{7/2, 3}, {8, 3}}"
    );
  }

  // The third argument keeps only peaks whose sharpness reaches it:
  // (leftDrop + rightDrop)/width for an interior run, and 2*drop/width^2 for
  // one at a boundary.
  #[test]
  fn sharpness_filters_peaks() {
    let v = "{1, 3, 5, 6, 6, 4, 3, 2, 4, 7, 3, 2, 4, 2, 2, 1}";
    // The plateau at 9/2 has sharpness ((6-5) + (6-4))/2 = 3/2.
    assert_eq!(
      interpret(&format!("FindPeaks[{v}, 0, 1]")).unwrap(),
      "{{9/2, 6}, {10, 7}, {13, 4}}"
    );
    assert_eq!(
      interpret(&format!("FindPeaks[{v}, 0, 2]")).unwrap(),
      "{{10, 7}, {13, 4}}"
    );
    // The peak at 13 has sharpness (4-2) + (4-2) = 4.
    assert_eq!(
      interpret(&format!("FindPeaks[{v}, 0, 4.5]")).unwrap(),
      "{{10, 7}}"
    );
    // The peak at 10 has sharpness (7-4) + (7-3) = 7.
    assert_eq!(interpret(&format!("FindPeaks[{v}, 0, 8]")).unwrap(), "{}");
    // A wider interior plateau divides by its width.
    assert_eq!(
      interpret("FindPeaks[{0, 5, 5, 5, 0}, 0, 10/3]").unwrap(),
      "{{3, 5}}"
    );
    assert_eq!(
      interpret("FindPeaks[{0, 5, 5, 5, 0}, 0, 3.34]").unwrap(),
      "{}"
    );
    // Asymmetric drops add up.
    assert_eq!(
      interpret("FindPeaks[{0, 5, 5, 3}, 0, 3.5]").unwrap(),
      "{{5/2, 5}}"
    );
    assert_eq!(interpret("FindPeaks[{0, 5, 5, 3}, 0, 3.6]").unwrap(), "{}");
    // A boundary peak counts its single drop twice, then divides by the
    // squared width: 2*1 for {3,2,1} and (3-1)/2 for {3,3,1}.
    assert_eq!(interpret("FindPeaks[{3, 2, 1}, 0, 2]").unwrap(), "{{1, 3}}");
    assert_eq!(interpret("FindPeaks[{3, 2, 1}, 0, 2.1]").unwrap(), "{}");
    assert_eq!(interpret("FindPeaks[{3, 3, 1}, 0, 1]").unwrap(), "{{1, 3}}");
    assert_eq!(interpret("FindPeaks[{3, 3, 1}, 0, 1.1]").unwrap(), "{}");
    assert_eq!(
      interpret("FindPeaks[{5, 5, 1, 1}, 0, 2]").unwrap(),
      "{{1, 5}}"
    );
    assert_eq!(interpret("FindPeaks[{5, 5, 1, 1}, 0, 2.1]").unwrap(), "{}");
  }

  // The fourth argument keeps only peaks whose value reaches it.
  #[test]
  fn threshold_filters_peaks() {
    let v = "{1, 3, 5, 6, 6, 4, 3, 2, 4, 7, 3, 2, 4, 2, 2, 1}";
    assert_eq!(
      interpret(&format!("FindPeaks[{v}, 0, 0, 4]")).unwrap(),
      "{{9/2, 6}, {10, 7}, {13, 4}}"
    );
    assert_eq!(
      interpret(&format!("FindPeaks[{v}, 0, 0, 4.1]")).unwrap(),
      "{{9/2, 6}, {10, 7}}"
    );
    assert_eq!(
      interpret(&format!("FindPeaks[{v}, 0, 0, 6]")).unwrap(),
      "{{9/2, 6}, {10, 7}}"
    );
    assert_eq!(
      interpret(&format!("FindPeaks[{v}, 0, 0, 7.1]")).unwrap(),
      "{}"
    );
    // A negative threshold is allowed.
    assert_eq!(
      interpret("FindPeaks[{-3, -1, -5}, 0, 0, -2]").unwrap(),
      "{{2, -1}}"
    );
    // Sharpness and threshold combine, and either may name its scale.
    assert_eq!(
      interpret(&format!("FindPeaks[{v}, 0, 2, 5]")).unwrap(),
      "{{10, 7}}"
    );
    assert_eq!(
      interpret(&format!("FindPeaks[{v}, 0, {{2, 0}}, {{5, 0}}]")).unwrap(),
      "{{10, 7}}"
    );
  }

  // Each optional parameter is validated with the message wolframscript emits.
  #[test]
  fn invalid_parameters_emit_messages() {
    use woxi::interpret_with_stdout;
    let r = interpret_with_stdout("FindPeaks[{1, 2, 3, 2, 1}, -1]").unwrap();
    assert_eq!(r.result, "FindPeaks[{1, 2, 3, 2, 1}, -1]");
    assert!(
      r.warnings.iter().any(|w| w
        == "FindPeaks::scale: The scale -1 at position 2 should be a \
            non-negative real number."),
      "expected scale message, got {:?}",
      r.warnings
    );
    let r =
      interpret_with_stdout("FindPeaks[{1, 2, 3, 2, 1}, 0, {2}]").unwrap();
    assert_eq!(r.result, "FindPeaks[{1, 2, 3, 2, 1}, 0, {2}]");
    assert!(
      r.warnings.iter().any(|w| w
        == "FindPeaks::shrpn: The sharpness parameter {2} at position 3 \
            should be a non-negative real number or a list of a non-negative \
            real number and a scale."),
      "expected shrpn message, got {:?}",
      r.warnings
    );
    let r =
      interpret_with_stdout("FindPeaks[{1, 2, 3, 2, 1}, 0, 0, foo]").unwrap();
    assert_eq!(r.result, "FindPeaks[{1, 2, 3, 2, 1}, 0, 0, foo]");
    assert!(
      r.warnings.iter().any(|w| w
        == "FindPeaks::thrsh: The threshold parameter foo at position 4 \
            should be a real number or a list of a real number and a \
            non-negative scale."),
      "expected thrsh message, got {:?}",
      r.warnings
    );
  }

  #[test]
  fn degenerate_and_real_inputs() {
    // No interior boundary → no peaks.
    assert_eq!(interpret("FindPeaks[{}]").unwrap(), "{}");
    assert_eq!(interpret("FindPeaks[{5}]").unwrap(), "{}");
    assert_eq!(interpret("FindPeaks[{3, 3, 3}]").unwrap(), "{}");
    // Real values preserve their machine-precision form.
    assert_eq!(
      interpret("FindPeaks[{1.5, 3.2, 2.1}]").unwrap(),
      "{{2, 3.2}}"
    );
  }

  #[test]
  fn non_numeric_list_emits_message() {
    use woxi::interpret_with_stdout;
    // A list with non-real elements emits FindPeaks::arg and stays
    // unevaluated, matching wolframscript.
    let r = interpret_with_stdout("FindPeaks[{1, a, 2}]").unwrap();
    assert_eq!(r.result, "FindPeaks[{1, a, 2}]");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "FindPeaks::arg: The argument {1, a, 2} at position 1 is not a consistent list of real values."
      )),
      "expected FindPeaks::arg message, got {:?}",
      r.warnings
    );
  }
}

mod canonical_order_constants {
  use super::*;

  // Wolfram canonical order sorts only NUMBER LITERALS by value; symbolic
  // constants sort alphabetically among symbols and numeric composites
  // sort structurally after them (found by the differential fuzzer:
  // Sort[{Pi, 7}] came back {Pi, 7} from a numeric comparison).
  #[test]
  fn symbolic_constants_sort_after_numbers() {
    for (input, expected) in [
      (
        "Sort[{Pi, 7, E, 1/2, 3.5, x, I, Infinity, GoldenRatio, -5}]",
        "{-5, I, 1/2, 3.5, 7, E, GoldenRatio, Pi, x, Infinity}",
      ),
      ("Sort[{E, 3}]", "{3, E}"),
      ("Sort[{Pi, 3}]", "{3, Pi}"),
      ("Sort[{Degree, 100}]", "{100, Degree}"),
      ("Sort[{2*Pi, 7}]", "{7, 2*Pi}"),
      ("Sort[{Sqrt[2], 7}]", "{7, Sqrt[2]}"),
      ("Sort[{Pi, E}]", "{E, Pi}"),
      ("Sort[{Pi, x}]", "{Pi, x}"),
      ("Union[{Pi}, {7}]", "{7, Pi}"),
      ("Union[{-13, Pi, Divide[19, 2]}, {7}]", "{-13, 7, 19/2, Pi}"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // Directed infinities order as composites (after symbols), and complex
  // literals order by real part then imaginary part among the numbers.
  #[test]
  fn infinities_and_complex_literals() {
    for (input, expected) in [
      ("Sort[{-Infinity, 5}]", "{5, -Infinity}"),
      ("Sort[{Infinity, -Infinity, 0}]", "{0, -Infinity, Infinity}"),
      ("Sort[{I, -I, 1, 1 + I}]", "{-I, I, 1, 1 + I}"),
      ("Sort[{2 + I, 1, x}]", "{1, 2 + I, x}"),
      // Type tie-breaks among equal values are unchanged
      ("Sort[{1., 1}]", "{1, 1.}"),
      ("Sort[{3/2, 1.5}]", "{1.5, 3/2}"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // Max/Min keep comparing symbolic constants numerically.
  #[test]
  fn max_min_stay_numeric() {
    assert_eq!(interpret("Max[Pi, 3]").unwrap(), "Pi");
    assert_eq!(interpret("Min[E, 3]").unwrap(), "E");
  }
}

#[test]
fn order_normalizes_rule_and_comparison_heads() {
  for code in [
    "Order[Rule[\"\", 0], \"wbz\"]",
    "Order[a -> b, z]",
    "Order[a :> b, z]",
    "Order[a == b, z]",
  ] {
    assert_eq!(interpret(code).unwrap(), "-1", "{code}");
  }
}

#[test]
fn association_canonical_ordering() {
  for (code, expected) in [
    ("Order[<|\"a\" -> -9, \"b\" -> 8|>, \"wbzlCz\"]", "1"),
    ("Order[\"wbzlCz\", <|\"a\" -> -9|>]", "-1"),
    ("Order[<|\"a\" -> 2|>, <|\"a\" -> 1, \"b\" -> 3|>]", "-1"),
    ("Order[<|\"a\" -> 1|>, <|\"a\" -> 1, \"b\" -> 0|>]", "1"),
    (
      "Order[<|\"a\" -> 9, \"b\" -> 0|>, <|\"a\" -> 1, \"c\" -> 0|>]",
      "-1",
    ),
    (
      "Order[<|\"a\" -> 1, \"b\" -> 2|>, <|\"b\" -> 2, \"a\" -> 1|>]",
      "1",
    ),
    ("Order[<|1 -> 1|>, <|\"a\" -> 1|>]", "1"),
    ("Order[<|\"a\" -> 0|>, <|\"z\" :> 9|>]", "-1"),
    ("Order[<|\"a\" :> 1|>, <|\"a\" :> 1|>]", "0"),
    ("Order[<||>, <||>]", "0"),
    (
      "Sort[{z, \"a\", <||>, <|\"z\" -> 4|>, <|\"a\" -> 1|>, 1, Sqrt[2], Pi, {}, f[x]}]",
      "{1, Sqrt[2], <||>, <|a -> 1|>, <|z -> 4|>, a, Pi, z, f[x], {}}",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

mod ordering {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("Ordering[{3, 1, 2}]").unwrap(), "{2, 3, 1}");
  }

  // Ordering of an association ranks its values, returning positional indices.
  #[test]
  fn association() {
    assert_eq!(
      interpret("Ordering[<|\"a\" -> 3, \"b\" -> 1, \"c\" -> 2|>]").unwrap(),
      "{2, 3, 1}"
    );
    assert_eq!(
      interpret("Ordering[<|\"a\" -> 3, \"b\" -> 1, \"c\" -> 2|>, 2]").unwrap(),
      "{2, 3}"
    );
    assert_eq!(
      interpret("Ordering[<|\"a\" -> 3, \"b\" -> 1, \"c\" -> 2|>, -1]")
        .unwrap(),
      "{1}"
    );
  }

  #[test]
  fn with_limit() {
    assert_eq!(interpret("Ordering[{3, 1, 2}, 2]").unwrap(), "{2, 3}");
  }

  // Asking for more positions than exist is a Take failure, reported against
  // the ordering itself rather than the original list. Woxi used to silently
  // hand back the full ordering.
  //   wolframscript -code 'Ordering[{3, 1, 2}, 5]'
  #[test]
  fn limit_beyond_the_end_is_reported() {
    clear_state();
    let r = interpret_with_stdout("Ordering[{3, 1, 2}, 5]").unwrap();
    assert_eq!(r.result, "Ordering[{3, 1, 2}, 5]");
    assert!(
      r.warnings[0].contains(
        "Take::take: Cannot take positions 1 through 5 in {2, 3, 1}."
      ),
      "unexpected message: {}",
      r.warnings[0]
    );
    // Negative counts report the span they tried to take from the end.
    clear_state();
    let r = interpret_with_stdout("Ordering[{3, 1, 2}, -5]").unwrap();
    assert_eq!(r.result, "Ordering[{3, 1, 2}, -5]");
    assert!(
      r.warnings[0].contains(
        "Take::take: Cannot take positions -5 through -1 in {2, 3, 1}."
      ),
      "unexpected message: {}",
      r.warnings[0]
    );
    // An empty list has no positions at all.
    clear_state();
    let r = interpret_with_stdout("Ordering[{}, 1]").unwrap();
    assert_eq!(r.result, "Ordering[{}, 1]");
    assert!(r.warnings[0].contains("Cannot take positions 1 through 1 in {}."));
    // A comparator does not change the check.
    clear_state();
    assert_eq!(
      interpret("Ordering[{3, 1, 2}, 5, Greater]").unwrap(),
      "Ordering[{3, 1, 2}, 5, Greater]"
    );
    // OrderingBy validates its third argument the same way.
    clear_state();
    assert_eq!(
      interpret("OrderingBy[{3, 1, 2}, Identity, 5]").unwrap(),
      "OrderingBy[{3, 1, 2}, Identity, 5]"
    );
  }

  // Counts that exactly cover the list are still fine, in both directions.
  #[test]
  fn limit_at_the_boundary_is_allowed() {
    clear_state();
    assert_eq!(interpret("Ordering[{3, 1, 2}, 3]").unwrap(), "{2, 3, 1}");
    assert_eq!(interpret("Ordering[{3, 1, 2}, -3]").unwrap(), "{2, 3, 1}");
    assert_eq!(interpret("Ordering[{3, 1, 2}, 0]").unwrap(), "{}");
    assert_eq!(interpret("Ordering[{3, 1, 2}, All]").unwrap(), "{2, 3, 1}");
    assert_eq!(
      interpret("OrderingBy[{3, 1, 2}, Identity, 2]").unwrap(),
      "{2, 3}"
    );
  }

  #[test]
  fn already_sorted() {
    assert_eq!(interpret("Ordering[{1, 2, 3}]").unwrap(), "{1, 2, 3}");
  }

  #[test]
  fn reverse_sorted() {
    assert_eq!(interpret("Ordering[{3, 2, 1}]").unwrap(), "{3, 2, 1}");
  }

  #[test]
  fn single_element() {
    assert_eq!(interpret("Ordering[{5}]").unwrap(), "{1}");
  }

  #[test]
  fn strings() {
    assert_eq!(interpret("Ordering[{c, a, b}]").unwrap(), "{2, 3, 1}");
  }

  #[test]
  fn ordering_by() {
    // Positions that order the list by f applied to each element.
    assert_eq!(
      interpret("OrderingBy[{3, 1, 2}, # &]").unwrap(),
      "{2, 3, 1}"
    );
    assert_eq!(
      interpret("OrderingBy[{3, 1, 2}, -# &]").unwrap(),
      "{1, 3, 2}"
    );
    assert_eq!(
      interpret("OrderingBy[{{3, 1}, {1, 2}, {2, 5}}, Last]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("OrderingBy[{-3, 1, -2}, Abs]").unwrap(),
      "{2, 3, 1}"
    );
    // n limits the count: positive keeps the first n, negative the last |n|.
    assert_eq!(
      interpret("OrderingBy[{3, 1, 2}, # &, 2]").unwrap(),
      "{2, 3}"
    );
    assert_eq!(interpret("OrderingBy[{3, 1, 2}, # &, -1]").unwrap(), "{1}");
  }

  #[test]
  fn ordering_by_association() {
    // Over an association, OrderingBy orders by the values and returns
    // positional indices (not keys).
    // wolframscript: OrderingBy[<|"a"->{5,2},"b"->{3,8},"c"->{1,0}|>, First]
    //   -> {3, 2, 1}
    assert_eq!(
      interpret(
        "OrderingBy[Association[\"a\" -> {5, 2}, \"b\" -> {3, 8}, \
         \"c\" -> {1, 0}], First]"
      )
      .unwrap(),
      "{3, 2, 1}"
    );
  }

  #[test]
  fn ordering_by_operator_form() {
    // OrderingBy[f] is the operator form: OrderingBy[f][list] == OrderingBy[list, f]
    assert_eq!(
      interpret("OrderingBy[StringLength][{\"list\", \"of\", \"strings\"}]")
        .unwrap(),
      "{2, 1, 3}"
    );
    // The bare operator stays unevaluated.
    assert_eq!(
      interpret("OrderingBy[StringLength]").unwrap(),
      "OrderingBy[StringLength]"
    );
  }

  #[test]
  fn ordering_by_custom_comparator() {
    // The 4-argument form OrderingBy[list, f, n, p] orders the f-values with
    // the comparator p (like SortBy[list, f, p]).
    // wolframscript: OrderingBy[{3, 1, 2}, Identity, All, Greater] -> {1, 3, 2}
    assert_eq!(
      interpret("OrderingBy[{3, 1, 2}, Identity, All, Greater]").unwrap(),
      "{1, 3, 2}"
    );
    // n still truncates after the comparator sort.
    assert_eq!(
      interpret("OrderingBy[{5, 2, 8, 1}, Identity, 2, Greater]").unwrap(),
      "{3, 1}"
    );
  }

  #[test]
  fn all_with_greater() {
    assert_eq!(
      interpret("Ordering[{3, 1, 2, 4, 5}, All, Greater]").unwrap(),
      "{5, 4, 1, 3, 2}"
    );
  }

  #[test]
  fn limit_with_greater() {
    assert_eq!(
      interpret("Ordering[{3, 1, 2, 4, 5}, 2, Greater]").unwrap(),
      "{5, 4}"
    );
  }

  #[test]
  fn all_default_ordering() {
    assert_eq!(
      interpret("Ordering[{3, 1, 2, 4, 5}, All]").unwrap(),
      "{2, 3, 1, 4, 5}"
    );
  }

  #[test]
  fn limit_with_pure_function() {
    assert_eq!(
      interpret("Ordering[{3, 1, 2, 4, 5}, 2, (#1 > #2)&]").unwrap(),
      "{5, 4}"
    );
  }

  // With a comparator that does not resolve to a Boolean on the data (Less on
  // non-numeric symbols, where `c < a` stays symbolic), the elements are
  // incomparable, so the original order is kept — {1, 2, 3}, not the canonical
  // {2, 3, 1}.
  #[test]
  fn symbolic_data_with_comparator_keeps_order() {
    assert_eq!(
      interpret("Ordering[{c, a, b}, All, Less]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("Ordering[{c, a, b}, All, Greater]").unwrap(),
      "{1, 2, 3}"
    );
    // Numeric data with Less/Greater still orders by value.
    assert_eq!(
      interpret("Ordering[{3, 1, 2}, All, Less]").unwrap(),
      "{2, 3, 1}"
    );
  }
}

mod delete {
  use super::*;

  #[test]
  fn delete_positive() {
    assert_eq!(interpret("Delete[{a, b, c, d}, 2]").unwrap(), "{a, c, d}");
  }

  #[test]
  fn delete_negative() {
    assert_eq!(interpret("Delete[{a, b, c, d}, -1]").unwrap(), "{a, b, c}");
  }

  #[test]
  fn delete_out_of_range_returns_unevaluated() {
    // Matches wolframscript: out-of-range position emits Delete::partw and
    // returns the expression unevaluated rather than silently no-oping.
    assert_eq!(
      interpret("Delete[{a, b, c, d}, 5]").unwrap(),
      "Delete[{a, b, c, d}, 5]"
    );
    assert_eq!(
      interpret("Delete[{a, b, c, d}, -5]").unwrap(),
      "Delete[{a, b, c, d}, -5]"
    );
  }

  #[test]
  fn delete_multiple() {
    assert_eq!(
      interpret("Delete[{a, b, c, d, e}, {{1}, {3}}]").unwrap(),
      "{b, d, e}"
    );
  }

  #[test]
  fn delete_association() {
    // Key[k], a bare key, and an integer position delete an entry.
    assert_eq!(
      interpret(r#"Delete[<|"a" -> 1, "b" -> 2|>, Key["a"]]"#).unwrap(),
      "<|b -> 2|>"
    );
    assert_eq!(
      interpret(r#"Delete[<|"a" -> 1, "b" -> 2|>, "a"]"#).unwrap(),
      "<|b -> 2|>"
    );
    assert_eq!(
      interpret(r#"Delete[<|"a" -> 1, "b" -> 2, "c" -> 3|>, 2]"#).unwrap(),
      "<|a -> 1, c -> 3|>"
    );
    // Multiple positions delete several entries.
    assert_eq!(
      interpret(
        r#"Delete[<|"a" -> 1, "b" -> 2, "c" -> 3|>, {{Key["a"]}, {Key["c"]}}]"#
      )
      .unwrap(),
      "<|b -> 2|>"
    );
    // An absent key leaves the association unchanged.
    assert_eq!(
      interpret(r#"Delete[<|"a" -> 1, "b" -> 2|>, Key["z"]]"#).unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }
}

mod insert {
  use super::*;

  #[test]
  fn insert_with_no_positions_and_empty_path() {
    // `{}` lists no positions, so nothing is inserted; `{{}}` names the
    // empty path, where nothing can be inserted (Insert::ins).
    assert_eq!(
      interpret("Insert[{3, 3, 3}, \" \", {}]").unwrap(),
      "{3, 3, 3}"
    );
    assert_eq!(
      interpret("Insert[{a, b}, x, {{}}]").unwrap(),
      "Insert[{a, b}, x, {{}}]"
    );
  }

  #[test]
  fn insert_positive() {
    assert_eq!(
      interpret("Insert[{a, b, c, d}, x, 2]").unwrap(),
      "{a, x, b, c, d}"
    );
  }

  #[test]
  fn insert_negative() {
    assert_eq!(
      interpret("Insert[{a, b, c}, x, -2]").unwrap(),
      "{a, b, x, c}"
    );
    assert_eq!(
      interpret("Insert[{a, b, c}, x, -1]").unwrap(),
      "{a, b, c, x}"
    );
  }

  #[test]
  fn insert_single_position_in_list() {
    // Insert[list, x, {n}] — position as a length-1 list
    assert_eq!(
      interpret("Insert[{a, b, c}, x, {2}]").unwrap(),
      "{a, x, b, c}"
    );
  }

  #[test]
  fn insert_multiple_positions() {
    // Regression: Insert[list, x, {{p1}, {p2}, ...}] used to error with
    // "position must be an integer". Positions refer to the original list.
    assert_eq!(
      interpret("Insert[{a, b, c, d, e}, x, {{2}, {4}}]").unwrap(),
      "{a, x, b, c, x, d, e}"
    );
    assert_eq!(
      interpret("Insert[{a, b, c, d, e}, x, {{1}, {3}, {5}}]").unwrap(),
      "{x, a, b, x, c, d, x, e}"
    );
  }

  #[test]
  fn insert_into_arbitrary_head() {
    // Insert threads through any non-list head, preserving it.
    assert_eq!(
      interpret("Insert[f[a, b, c, d], x, 2]").unwrap(),
      "f[a, x, b, c, d]"
    );
  }

  #[test]
  fn insert_into_arbitrary_head_negative_position() {
    assert_eq!(
      interpret("Insert[g[a, b, c], x, -1]").unwrap(),
      "g[a, b, c, x]"
    );
  }

  #[test]
  fn insert_into_arbitrary_head_multiple_positions() {
    assert_eq!(
      interpret("Insert[g[a, b, c, d], x, {{1}, {3}}]").unwrap(),
      "g[x, a, b, x, c, d]"
    );
  }

  // Insert addresses operator expressions by their FullForm parts: x^2 =
  // Power[x, 2], so inserting y at position 1 yields Power[y, x, 2] = y^x^2.
  #[test]
  fn insert_into_power() {
    assert_eq!(interpret("Insert[x^2, y, 1]").unwrap(), "y^x^2");
    assert_eq!(interpret("Insert[x^2, y, 2]").unwrap(), "x^y^2");
    assert_eq!(interpret("Insert[x^2, y, -1]").unwrap(), "x^2^y");
    assert_eq!(interpret("Insert[x^2, y, {{1}, {3}}]").unwrap(), "y^x^2^y");
  }

  #[test]
  fn insert_association() {
    // Insert a key -> value pair at an integer position.
    assert_eq!(
      interpret(r#"Insert[<|"a" -> 1, "b" -> 2|>, "c" -> 9, 2]"#).unwrap(),
      "<|a -> 1, c -> 9, b -> 2|>"
    );
    // Front and end positions.
    assert_eq!(
      interpret(r#"Insert[<|"a" -> 1, "b" -> 2|>, "c" -> 9, 1]"#).unwrap(),
      "<|c -> 9, a -> 1, b -> 2|>"
    );
    assert_eq!(
      interpret(r#"Insert[<|"a" -> 1, "b" -> 2|>, "c" -> 9, -1]"#).unwrap(),
      "<|a -> 1, b -> 2, c -> 9|>"
    );
    // Insert before a key with Key[...].
    assert_eq!(
      interpret(r#"Insert[<|"a" -> 1, "b" -> 2|>, "c" -> 9, Key["b"]]"#)
        .unwrap(),
      "<|a -> 1, c -> 9, b -> 2|>"
    );
    // A non-rule element leaves the association unchanged.
    assert_eq!(
      interpret(r#"Insert[<|"a" -> 1, "b" -> 2|>, 9, 1]"#).unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }
}

mod dimensions {
  use super::*;

  #[test]
  fn dimensions_2d() {
    assert_eq!(
      interpret("Dimensions[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "{2, 3}"
    );
  }

  #[test]
  fn dimensions_1d() {
    assert_eq!(interpret("Dimensions[{1, 2, 3}]").unwrap(), "{3}");
  }

  #[test]
  fn dimensions_3d() {
    assert_eq!(
      interpret("Dimensions[{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}]").unwrap(),
      "{2, 2, 2}"
    );
  }

  #[test]
  fn dimensions_ragged() {
    assert_eq!(interpret("Dimensions[{{1, 2}, {3}}]").unwrap(), "{2}");
  }

  #[test]
  fn tensor_dimensions_2d() {
    assert_eq!(
      interpret("TensorDimensions[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "{2, 3}"
    );
  }

  #[test]
  fn tensor_dimensions_scalar() {
    assert_eq!(interpret("TensorDimensions[5]").unwrap(), "{}");
  }

  #[test]
  fn tensor_dimensions_3d() {
    assert_eq!(
      interpret("TensorDimensions[{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}]")
        .unwrap(),
      "{2, 2, 2}"
    );
  }
}

mod nothing {
  use super::*;

  #[test]
  fn filters_from_list() {
    assert_eq!(interpret("{1, Nothing, 3}").unwrap(), "{1, 3}");
  }

  #[test]
  fn multiple_nothing() {
    assert_eq!(
      interpret("{Nothing, 1, Nothing, 2, Nothing}").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn all_nothing() {
    assert_eq!(interpret("{Nothing, Nothing}").unwrap(), "{}");
  }

  #[test]
  fn nothing_standalone() {
    assert_eq!(interpret("Nothing").unwrap(), "Nothing");
  }

  #[test]
  fn nothing_filtered_in_map() {
    assert_eq!(
      interpret("Map[If[OddQ[#], #, Nothing] &, {1, 2, 3, 4, 5}]").unwrap(),
      "{1, 3, 5}"
    );
  }

  #[test]
  fn nothing_filtered_in_table() {
    assert_eq!(
      interpret("Table[If[OddQ[k], k, Nothing], {k, 1, 5}]").unwrap(),
      "{1, 3, 5}"
    );
  }

  #[test]
  fn nothing_filtered_in_array() {
    assert_eq!(
      interpret("Array[If[OddQ[#], #, Nothing] &, 5]").unwrap(),
      "{1, 3, 5}"
    );
  }

  #[test]
  fn nothing_filtered_in_map_indexed() {
    assert_eq!(
      interpret(
        "MapIndexed[If[OddQ[First[#2]], #1, Nothing] &, {a, b, c, d, e}]"
      )
      .unwrap(),
      "{a, c, e}"
    );
  }

  #[test]
  fn nothing_filtered_in_map_thread() {
    assert_eq!(
      interpret(
        "MapThread[If[#1 > #2, Nothing, #2] &, {{1, 5, 3}, {4, 2, 6}}]"
      )
      .unwrap(),
      "{4, 6}"
    );
  }
}

/// `Table`/`Array` build their result via a `List[…]` that auto-simplifies
/// like any other function call: a per-iteration `Sequence[…]` *value*
/// splices its arguments in rather than appearing as a literal element, and
/// `Nothing` still vanishes as it does everywhere else. `##&[]` (a pure
/// function with no slot arguments) is the common idiom for the empty
/// splice — `Table[If[cond, x, ##&[]], {i, …}]` conditionally omits an
/// entry the same way `Nothing` does.
///
/// A *literal* `Sequence[…]` written in the source is a different story:
/// it splices into the arguments of whatever call encloses it long before
/// the body ever produces a value — see `literal_sequence_splices_first`.
mod sequence_splice {
  use super::*;

  #[test]
  fn empty_literal_sequence_drops_ifs_else_branch() {
    // The literal `Sequence[]` splices into `If`'s own argument list, so
    // the body is `If[i != 2, i]` — a two-argument `If`, which yields
    // `Null` (not an omitted entry) when the test fails.
    assert_eq!(
      interpret("Table[If[i != 2, i, Sequence[]], {i, 1, 5}]").unwrap(),
      "{1, Null, 3, 4, 5}"
    );
  }

  #[test]
  fn empty_slot_function_omits_table_entry() {
    // `##&[]` only *evaluates* to an empty sequence, so `If` still sees
    // three arguments and the empty splice reaches the result list.
    assert_eq!(
      interpret("Table[If[i != 2, i, ##&[]], {i, 1, 5}]").unwrap(),
      "{1, 3, 4, 5}"
    );
  }

  #[test]
  fn multi_element_literal_sequence_becomes_extra_if_arguments() {
    // `If[i == 0, Sequence[i, i], i]` is `If[i == 0, i, i, i]`: the true
    // branch is `i`, the false branch is `i`, and the fourth argument
    // (used when the test is neither True nor False) is `i` as well.
    assert_eq!(
      interpret("Table[If[i == 0, Sequence[i, i], i], {i, -1, 1}]").unwrap(),
      "{-1, 0, 1}"
    );
  }

  #[test]
  fn multi_element_sequence_value_splices_into_table() {
    assert_eq!(
      interpret("Table[If[i == 0, ##&[i, i], i], {i, -1, 1}]").unwrap(),
      "{-1, 0, 0, 1}"
    );
  }

  #[test]
  fn all_empty_sequences_give_empty_table() {
    assert_eq!(interpret("Table[##&[], {3}]").unwrap(), "{}");
  }

  #[test]
  fn empty_slot_function_omits_array_entry() {
    assert_eq!(
      interpret("Array[If[# != 2, #, ##&[]] &, 5]").unwrap(),
      "{1, 3, 4, 5}"
    );
  }

  #[test]
  fn empty_sequence_omits_multidimensional_table_entry() {
    assert_eq!(
      interpret("Table[If[j != 2, i + j, ##&[]], {i, 0, 3, 3}, {j, 1, 3}]")
        .unwrap(),
      "{{1, 3}, {4, 6}}"
    );
  }

  #[test]
  fn empty_slot_function_omits_array_entry_for_list_dims_form() {
    // `Array[f, {n}]` (dims given as a list) routes through the
    // multi-dimensional builder rather than the bare-integer `Array[f, n]`
    // one; both must drop an empty splice the same way.
    assert_eq!(
      interpret("Array[If[# != 2, #, ##&[]] &, {5}]").unwrap(),
      "{1, 3, 4, 5}"
    );
  }

  #[test]
  fn empty_slot_function_omits_entry_in_two_dimensional_array() {
    assert_eq!(
      interpret("Array[If[#2 != 2, #1 + #2, ##&[]] &, {2, 3}]").unwrap(),
      "{{2, 4}, {3, 5}}"
    );
  }

  #[test]
  fn nothing_inside_spliced_sequence_is_removed_in_list() {
    // `Nothing` reached through a `Sequence` splice is removed exactly like
    // a bare `Nothing`, since splicing happens before Wolfram's `Nothing`
    // removal — not just a `Nothing` that is itself a direct list element.
    assert_eq!(interpret("{Sequence[1, Nothing, 2]}").unwrap(), "{1, 2}");
  }

  #[test]
  fn nothing_inside_spliced_sequence_value_is_removed_in_table() {
    assert_eq!(
      interpret("Table[If[i == 1, ##&[1, Nothing, 2]], {i, 1, 1}]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn nothing_inside_spliced_splice_is_removed() {
    assert_eq!(
      interpret("{1, Splice[{2, Nothing, 3}], 4}").unwrap(),
      "{1, 2, 3, 4}"
    );
  }
}

/// A literal `Sequence[…]` splices into the argument list of the call that
/// encloses it as the expression is built, before any argument is
/// evaluated. That happens through holds too — `Hold[Sequence[1, 2]]` is
/// `Hold[1, 2]` — because it is part of forming the expression rather than
/// of evaluating it. Only heads carrying `SequenceHold` (or the stronger
/// `HoldAllComplete`) opt out.
mod literal_sequence_splices_first {
  use super::*;

  #[test]
  fn splices_through_hold() {
    assert_eq!(
      interpret("Hold[a, Sequence[b, c], d]").unwrap(),
      "Hold[a, b, c, d]"
    );
  }

  #[test]
  fn splices_into_held_if_branches() {
    // `If[True, Sequence[1, 2], 3]` is `If[True, 1, 2, 3]`, whose true
    // branch is `1`; the false branch of the same call is `2`.
    assert_eq!(interpret("If[True, Sequence[1, 2], 3]").unwrap(), "1");
    assert_eq!(interpret("If[False, Sequence[1, 2], 3]").unwrap(), "2");
  }

  #[test]
  fn splices_into_tables_own_arguments() {
    // `Table[Sequence[7, 8, 9], {2}]` is `Table[7, 8, 9, {2}]` — a 7
    // repeated over three iterators of lengths 8, 9 and 2.
    assert_eq!(
      interpret("Dimensions[Table[Sequence[7, 8, 9], {2}]]").unwrap(),
      "{8, 9, 2}"
    );
    // …and an empty one leaves `Table[{2}]`, a body with no iterator.
    assert_eq!(interpret("Table[Sequence[], {2}]").unwrap(), "{2}");
  }

  #[test]
  fn sequence_hold_heads_keep_the_sequence() {
    // Rule and RuleDelayed (like Set and SetDelayed) carry SequenceHold;
    // HoldComplete and Unevaluated carry HoldAllComplete, which implies it.
    assert_eq!(
      interpret("{Rule[a, Sequence[1, 2]]}").unwrap(),
      "{a -> Sequence[1, 2]}"
    );
    assert_eq!(
      interpret("HoldComplete[Sequence[1, 2]]").unwrap(),
      "HoldComplete[Sequence[1, 2]]"
    );
    assert_eq!(
      interpret("Unevaluated[Sequence[1, 2]]").unwrap(),
      "Unevaluated[Sequence[1, 2]]"
    );
  }

  #[test]
  fn splices_into_an_iterator_specification() {
    assert_eq!(
      interpret("Table[i, Sequence[{i, 3}]]").unwrap(),
      "{1, 2, 3}"
    );
  }
}

mod list_function {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("List[1, 2, 3]").unwrap(), "{1, 2, 3}");
  }

  #[test]
  fn empty() {
    assert_eq!(interpret("List[]").unwrap(), "{}");
  }

  #[test]
  fn nested() {
    assert_eq!(interpret("List[List[1, 2], 3]").unwrap(), "{{1, 2}, 3}");
  }
}

mod minimal_by {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("MinimalBy[{-3, 1, 2, -1}, Abs]").unwrap(),
      "{1, -1}"
    );
  }

  #[test]
  fn single_min() {
    assert_eq!(
      interpret("MinimalBy[{5, 3, 7, 1, 4}, Identity]").unwrap(),
      "{1}"
    );
  }

  #[test]
  fn with_anonymous_function() {
    assert_eq!(
      interpret("MinimalBy[{10, 21, 32, 43}, Mod[#, 10] &]").unwrap(),
      "{10}"
    );
  }

  #[test]
  fn take_n() {
    assert_eq!(
      interpret("MinimalBy[{-3, 1, 2, -5, 4}, Abs, 3]").unwrap(),
      "{1, 2, -3}"
    );
  }

  #[test]
  fn take_one() {
    assert_eq!(
      interpret("MinimalBy[{5, 3, 1, 4, 2}, Identity, 1]").unwrap(),
      "{1}"
    );
  }

  #[test]
  fn take_n_exceeds_length() {
    // When n > length, return all elements sorted by criterion.
    assert_eq!(
      interpret("MinimalBy[{5, 3, 1}, Identity, 10]").unwrap(),
      "{1, 3, 5}"
    );
  }

  // The optional count must be a non-negative integer (WL emits
  // MinimalBy::arg3 for `All` / negatives and stays unevaluated).
  #[test]
  fn rejects_all_third_arg() {
    assert_eq!(
      interpret("MinimalBy[{5, 3, 8, 3}, Identity, All]").unwrap(),
      "MinimalBy[{5, 3, 8, 3}, Identity, All]"
    );
  }

  #[test]
  fn rejects_negative_third_arg() {
    assert_eq!(
      interpret("MinimalBy[{5, 3, 8}, Identity, -2]").unwrap(),
      "MinimalBy[{5, 3, 8}, Identity, -2]"
    );
  }
}

mod maximal_by {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("MaximalBy[{-3, 1, 2, -1}, Abs]").unwrap(), "{-3}");
  }

  #[test]
  fn string_length() {
    assert_eq!(
      interpret(r#"MaximalBy[{"abc", "x", "ab"}, StringLength]"#).unwrap(),
      "{abc}"
    );
  }

  #[test]
  fn single_max() {
    assert_eq!(
      interpret("MaximalBy[{5, 3, 7, 1, 4}, Identity]").unwrap(),
      "{7}"
    );
  }

  #[test]
  fn take_n() {
    assert_eq!(
      interpret("MaximalBy[{-3, 1, 2, -5, 4}, Abs, 3]").unwrap(),
      "{-5, 4, -3}"
    );
  }

  #[test]
  fn take_one() {
    assert_eq!(
      interpret("MaximalBy[{5, 3, 7, 1, 4}, Identity, 1]").unwrap(),
      "{7}"
    );
  }

  #[test]
  fn take_n_string_length() {
    assert_eq!(
      interpret(r#"MaximalBy[{"abc", "a", "ab"}, StringLength, 2]"#).unwrap(),
      "{abc, ab}"
    );
  }

  #[test]
  fn take_n_exceeds_length() {
    // When n > length, return all elements sorted by criterion.
    assert_eq!(
      interpret("MaximalBy[{-3, 1, 2, -5, 4}, Abs, 10]").unwrap(),
      "{-5, 4, -3, 2, 1}"
    );
  }

  // The optional count must be a non-negative integer; `All` and negative
  // integers stay unevaluated (WL emits MaximalBy::arg3).
  #[test]
  fn rejects_all_third_arg() {
    assert_eq!(
      interpret("MaximalBy[{5, 3, 8, 3}, Identity, All]").unwrap(),
      "MaximalBy[{5, 3, 8, 3}, Identity, All]"
    );
  }

  #[test]
  fn rejects_negative_third_arg() {
    assert_eq!(
      interpret("MaximalBy[{5, 3, 8}, Identity, -1]").unwrap(),
      "MaximalBy[{5, 3, 8}, Identity, -1]"
    );
  }

  #[test]
  fn zero_third_arg_is_empty() {
    assert_eq!(
      interpret("MaximalBy[{5, 3, 8}, Identity, 0]").unwrap(),
      "{}"
    );
  }
}

mod map_all {
  use super::*;

  // Below a held head (Function, Hold) Map builds f[part] unevaluated
  // (ElementaryModelForNuclearFissionReactor gathers with
  // `Map[First, (#1 == #2 &), {2}]`).
  #[test]
  fn map_inside_held_expressions() {
    assert_eq!(
      interpret(
        "{Map[First, (#1 == #2 &), {2}], \
         Gather[{{a, 1}, {b, 2}, {a, 3}}, Map[First, (#1 == #2 &), {2}]], \
         Map[f, Hold[1 + 1, 2], 2]}"
      )
      .unwrap(),
      "{First[#1] == First[#2] & , {{{a, 1}, {a, 3}}, {{b, 2}}}, \
       Hold[f[f[1] + f[1]], f[2]]}"
    );
  }

  #[test]
  fn basic_expression() {
    assert_eq!(
      interpret("MapAll[f, a + b c]").unwrap(),
      "f[f[a] + f[f[b]*f[c]]]"
    );
  }

  #[test]
  fn list() {
    assert_eq!(
      interpret("MapAll[f, {1, 2, 3}]").unwrap(),
      "f[{f[1], f[2], f[3]}]"
    );
  }

  #[test]
  fn atom() {
    assert_eq!(interpret("MapAll[f, x]").unwrap(), "f[x]");
  }

  #[test]
  fn nested() {
    assert_eq!(interpret("MapAll[f, g[h[x]]]").unwrap(), "f[g[f[h[f[x]]]]]");
  }

  #[test]
  fn integer() {
    assert_eq!(interpret("MapAll[f, 42]").unwrap(), "f[42]");
  }

  #[test]
  fn pure_function() {
    // Applies #+1 to each atom first, then to the list itself
    assert_eq!(
      interpret("MapAll[# + 1 &, {1, 2, 3}]").unwrap(),
      "{3, 4, 5}"
    );
  }
}

mod map_at {
  use super::*;

  // Many positions, as `Position` returns them, are put back in one pass
  // rather than by rebuilding the whole expression once per position.
  #[test]
  fn at_many_positions_from_position() {
    assert_eq!(
      interpret(
        "g = Table[{{i, 0}, {0, i}}, {i, 3}]; \
         MapAt[f, g, Position[g, {_?NumericQ, _?NumericQ}]]"
      )
      .unwrap(),
      "{{f[{1, 0}], f[{0, 1}]}, {f[{2, 0}], f[{0, 2}]}, {f[{3, 0}], f[{0, 3}]}}"
    );
  }

  #[test]
  fn at_many_positions_is_fast() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "g = Table[{{i, 1.}, {2., i}}, {i, 2000}]; \
         m = MapAt[# + 1 &, g, Position[g, {_?NumericQ, _?NumericQ}]]; \
         {Length[m], m[[2000]]}"
      )
      .unwrap(),
      "{2000, {{2001, 2.}, {3., 2001}}}"
    );
    assert!(
      start.elapsed().as_secs() < 20,
      "MapAt took {:?}",
      start.elapsed()
    );
  }

  // A repeated position applies the function again, a deeper position is
  // transformed before the part around it, and negative indices count from
  // the end.
  #[test]
  fn at_repeated_nested_and_negative_positions() {
    assert_eq!(
      interpret("MapAt[f, {{a, b}, {c, d}}, {{1, 1}, {1, 1}, {2, -1}}]")
        .unwrap(),
      "{{f[f[a]], b}, {c, f[d]}}"
    );
    assert_eq!(
      interpret("MapAt[f, {{a, b}, {c, d}}, {{1}, {1, 2}, {-1, 1}}]").unwrap(),
      "{f[{a, f[b]}], {f[c], d}}"
    );
  }

  // The function runs once per position, deepest first and otherwise in
  // the order the positions are listed.
  #[test]
  fn at_many_positions_calls_in_listed_order() {
    assert_eq!(
      interpret(
        "r = {}; MapAt[(AppendTo[r, #]; #) &, {{a, b}, {c, d}}, \
         {{2, 1}, {1}, {1, 2}, {2, 1}}]; r"
      )
      .unwrap(),
      "{b, {a, b}, c, c}"
    );
  }

  // A rendered graphic is mapped through its symbolic form, the one Part
  // reads (MapAt::partw on -Graphics3D- in the ColorCube puzzles).
  #[test]
  fn into_a_rendered_graphic() {
    assert_eq!(
      interpret(
        "g = Graphics3D[{Red, Sphere[{0, 0, 0}], Cuboid[{0, 0, 0}]}]; \
         m = MapAt[f, g, {{1, 2}, {1, 3}}]; {Head[m], m[[1]]}"
      )
      .unwrap(),
      "{Graphics3D, {RGBColor[1, 0, 0], f[Sphere[{0, 0, 0}]], f[Cuboid[{0, 0, 0}]]}}"
    );
  }

  #[test]
  fn single_position() {
    assert_eq!(
      interpret("MapAt[f, {a, b, c, d}, 2]").unwrap(),
      "{a, f[b], c, d}"
    );
  }

  #[test]
  fn negative_position() {
    assert_eq!(
      interpret("MapAt[f, {a, b, c, d}, -1]").unwrap(),
      "{a, b, c, f[d]}"
    );
  }

  #[test]
  fn multiple_positions() {
    // Wolfram uses {{1}, {3}} for multiple positions
    assert_eq!(
      interpret("MapAt[f, {a, b, c, d}, {{1}, {3}}]").unwrap(),
      "{f[a], b, f[c], d}"
    );
  }

  #[test]
  fn first_and_last() {
    assert_eq!(
      interpret("MapAt[f, {a, b, c}, {{1}, {-1}}]").unwrap(),
      "{f[a], b, f[c]}"
    );
  }

  #[test]
  fn with_anonymous_function() {
    assert_eq!(
      interpret("MapAt[# + 1 &, {10, 20, 30}, 2]").unwrap(),
      "{10, 21, 30}"
    );
  }

  #[test]
  fn span_basic() {
    // MapAt[f, list, start;;end] applies f to elements at positions start..end.
    assert_eq!(
      interpret("MapAt[f, {a, b, c, d, e}, 1;;3]").unwrap(),
      "{f[a], f[b], f[c], d, e}"
    );
  }

  #[test]
  fn span_with_negative_end() {
    assert_eq!(
      interpret("MapAt[f, {a, b, c, d, e}, 2;;-1]").unwrap(),
      "{a, f[b], f[c], f[d], f[e]}"
    );
  }

  #[test]
  fn span_with_step() {
    assert_eq!(
      interpret("MapAt[f, {a, b, c, d, e}, 1;;-1;;2]").unwrap(),
      "{f[a], b, f[c], d, f[e]}"
    );
  }

  #[test]
  fn span_all() {
    // ;; is 1;;All, i.e. all elements.
    assert_eq!(
      interpret("MapAt[f, {a, b, c, d, e}, ;;]").unwrap(),
      "{f[a], f[b], f[c], f[d], f[e]}"
    );
  }

  #[test]
  fn span_from_position_to_end() {
    assert_eq!(
      interpret("MapAt[f, {a, b, c, d, e}, 3;;]").unwrap(),
      "{a, b, f[c], f[d], f[e]}"
    );
  }

  // Every level of a position specification may be All or a Span, selecting
  // a whole row/column rather than one element.
  #[test]
  fn map_at_all_and_span_inside_a_position() {
    let m = "{{a, b, c}, {d, e, f}, {g, h, i}}";
    assert_eq!(
      interpret(&format!("MapAt[F, {m}, {{All, All}}]")).unwrap(),
      "{{F[a], F[b], F[c]}, {F[d], F[e], F[f]}, {F[g], F[h], F[i]}}"
    );
    assert_eq!(
      interpret(&format!("MapAt[F, {m}, {{All}}]")).unwrap(),
      "{F[{a, b, c}], F[{d, e, f}], F[{g, h, i}]}"
    );
    assert_eq!(
      interpret(&format!("MapAt[F, {m}, {{2, All}}]")).unwrap(),
      "{{a, b, c}, {F[d], F[e], F[f]}, {g, h, i}}"
    );
    assert_eq!(
      interpret(&format!("MapAt[F, {m}, {{All, -1}}]")).unwrap(),
      "{{a, b, F[c]}, {d, e, F[f]}, {g, h, F[i]}}"
    );
    assert_eq!(
      interpret(&format!("MapAt[F, {m}, {{Span[1, 2], Span[2, 3]}}]")).unwrap(),
      "{{a, F[b], F[c]}, {d, F[e], F[f]}, {g, h, i}}"
    );
    assert_eq!(
      interpret(&format!("MapAt[F, {m}, {{Span[1, 3, 2], 1}}]")).unwrap(),
      "{{F[a], b, c}, {d, e, f}, {F[g], h, i}}"
    );
    assert_eq!(
      interpret(&format!("MapAt[F, {m}, {{Span[-2, -1], 1}}]")).unwrap(),
      "{{a, b, c}, {F[d], e, f}, {F[g], h, i}}"
    );
    // …including inside a list of positions.
    assert_eq!(
      interpret(&format!("MapAt[F, {m}, {{{{All, 1}}, {{3, 3}}}}]")).unwrap(),
      "{{F[a], b, c}, {F[d], e, f}, {F[g], h, F[i]}}"
    );
    assert_eq!(
      interpret("MapAt[F, {a, b, c, d, e}, {Span[1, -1, 2]}]").unwrap(),
      "{F[a], b, F[c], d, F[e]}"
    );
    // A ragged row that the expansion runs past reports the position as
    // written, not one of the positions it expanded to.
    assert_eq!(
      interpret("MapAt[F, {{a, b, c}, {d, e}}, {All, 2}]").unwrap(),
      "{{a, F[b], c}, {d, F[e]}}"
    );
    assert_eq!(
      interpret("MapAt[F, {{a, b, c}, {d, e}}, {All, 3}]").unwrap(),
      "MapAt[F, {{a, b, c}, {d, e}}, {All, 3}]"
    );
  }

  // An empty position list selects nothing; an empty position selects the
  // whole expression.
  #[test]
  fn map_at_empty_position_specs() {
    assert_eq!(interpret("MapAt[F, {a, b, c}, {}]").unwrap(), "{a, b, c}");
    assert_eq!(
      interpret("MapAt[F, {a, b, c}, {{}}]").unwrap(),
      "F[{a, b, c}]"
    );
  }

  // Nested positions compose the same way whichever order they are listed
  // in: the inner application happens first, so the outer one wraps it.
  #[test]
  fn map_at_nested_positions_are_order_independent() {
    assert_eq!(
      interpret("MapAt[F, {{a, b}, {c, d}}, {{1}, {1, 1}}]").unwrap(),
      "{F[{F[a], b}], {c, d}}"
    );
    assert_eq!(
      interpret("MapAt[F, {{a, b}, {c, d}}, {{1, 1}, {1}}]").unwrap(),
      "{F[{F[a], b}], {c, d}}"
    );
    assert_eq!(
      interpret("MapAt[F, {{a, b}, {c, d}}, {{All}, {1, 1}}]").unwrap(),
      "{F[{F[a], b}], F[{c, d}]}"
    );
  }

  // On an association a level index addresses the values in order, and a
  // level may also be All or a key.
  #[test]
  fn map_at_deep_positions_on_an_association() {
    let a = "<|\"x\" -> {1, 2}, \"y\" -> {3, 4}|>";
    assert_eq!(
      interpret(&format!("MapAt[F, {a}, {{All}}]")).unwrap(),
      "<|x -> F[{1, 2}], y -> F[{3, 4}]|>"
    );
    assert_eq!(
      interpret(&format!("MapAt[F, {a}, {{All, 1}}]")).unwrap(),
      "<|x -> {F[1], 2}, y -> {F[3], 4}|>"
    );
    assert_eq!(
      interpret(&format!("MapAt[F, {a}, {{2, 1}}]")).unwrap(),
      "<|x -> {1, 2}, y -> {F[3], 4}|>"
    );
    assert_eq!(
      interpret(&format!("MapAt[F, {a}, {{Key[\"x\"], 2}}]")).unwrap(),
      "<|x -> {1, F[2]}, y -> {3, 4}|>"
    );
  }

  // ReplaceAt is built on the same position machinery.
  #[test]
  fn replace_at_all_and_span_inside_a_position() {
    assert_eq!(
      interpret("ReplaceAt[{{1, 2}, {3, 4}}, n_Integer :> n*10, {All, 1}]")
        .unwrap(),
      "{{10, 2}, {30, 4}}"
    );
    assert_eq!(
      interpret("ReplaceAt[{a, b, c, d}, x_ :> X, {Span[2, 3]}]").unwrap(),
      "{a, X, X, d}"
    );
  }

  #[test]
  fn empty_span_beyond_length() {
    // A start one past the end, or an end one before the start, is a valid
    // empty span (matching wolfram) — not a Part::take error. These are what
    // let stack-shrinking loops like `s = s[[;; -2]]` terminate.
    assert_eq!(interpret("{a}[[2 ;;]]").unwrap(), "{}");
    assert_eq!(interpret("{a, b, c}[[4 ;;]]").unwrap(), "{}");
    assert_eq!(interpret("{x}[[;; -2]]").unwrap(), "{}");
    assert_eq!(interpret("{a, b, c}[[;; -2]]").unwrap(), "{a, b}");
  }

  #[test]
  fn top_level_span_bare() {
    // Regression: bare `;;` used to fail parsing at the statement level.
    // wolframscript's REPL preserves the `FullForm` wrapper for Span,
    // printing `FullForm[Span[1, All]]`. The bare head form is reachable
    // via `ToString[FullForm[...]]`.
    assert_eq!(
      interpret(";; // FullForm").unwrap(),
      "FullForm[Span[1, All]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[1 ;; All]]").unwrap(),
      "Span[1, All]"
    );
  }

  #[test]
  fn top_level_span_with_step() {
    assert_eq!(
      interpret("1;;4;;2 // FullForm").unwrap(),
      "FullForm[Span[1, 4, 2]]"
    );
  }

  #[test]
  fn top_level_span_negative_end() {
    assert_eq!(
      interpret("2;;-2 // FullForm").unwrap(),
      "FullForm[Span[2, -2]]"
    );
  }

  #[test]
  fn top_level_span_from_start() {
    assert_eq!(
      interpret(";;3 // FullForm").unwrap(),
      "FullForm[Span[1, 3]]"
    );
  }

  #[test]
  fn map_at_association_positive_index() {
    assert_eq!(
      interpret(r#"MapAt[f, <|"a" -> 1, "b" -> 2, "c" -> 3, "d" -> 4|>, 2]"#)
        .unwrap(),
      "<|a -> 1, b -> f[2], c -> 3, d -> 4|>"
    );
  }

  #[test]
  fn map_at_association_negative_index() {
    assert_eq!(
      interpret(r#"MapAt[f, <|"a" -> 1, "b" -> 2, "c" -> 3, "d" -> 4|>, -2]"#)
        .unwrap(),
      "<|a -> 1, b -> 2, c -> f[3], d -> 4|>"
    );
  }

  #[test]
  fn map_at_association_index_out_of_range_stays_symbolic() {
    assert_eq!(
      interpret(r#"MapAt[f, <|"a" -> 1, "b" -> 2|>, 3]"#).unwrap(),
      "MapAt[f, <|a -> 1, b -> 2|>, 3]"
    );
  }

  #[test]
  fn map_at_association_key() {
    // Key[k], a bare key, and the {Key[k]} wrapper all target that key's value.
    assert_eq!(
      interpret(r#"MapAt[f, <|"a" -> 1, "b" -> 2|>, Key["a"]]"#).unwrap(),
      "<|a -> f[1], b -> 2|>"
    );
    assert_eq!(
      interpret(r#"MapAt[f, <|"a" -> 1, "b" -> 2|>, "b"]"#).unwrap(),
      "<|a -> 1, b -> f[2]|>"
    );
    assert_eq!(
      interpret(r#"MapAt[f, <|"a" -> 1, "b" -> 2|>, {Key["a"]}]"#).unwrap(),
      "<|a -> f[1], b -> 2|>"
    );
    // Symbol keys via Key[sym].
    assert_eq!(
      interpret(r#"MapAt[f, <|a -> 1, b -> 2|>, Key[b]]"#).unwrap(),
      "<|a -> 1, b -> f[2]|>"
    );
  }
}

mod sort_by {
  use super::*;

  // An expression with a compound head (`h[a][1]`, `Derivative[1][f]`)
  // orders after every other kind.
  #[test]
  fn compound_heads_sort_last() {
    assert_eq!(
      interpret(
        "{Sort[{h[a][1], a[1], b[1], z[1]}], Sort[{a[b][c], b[c], a[c]}], \
         Sort[{h[a], h[a][1], h[1]}], Sort[{Derivative[1][f], f, g[0]}], \
         Sort[{h[a][1], x + y, x^2, {1}, \"s\", Sin[x]}], \
         Sort[{Derivative[1][f][0], f[0], g[0], Derivative[2][f][0]/2}]}"
      )
      .unwrap(),
      "{{a[1], b[1], z[1], h[a][1]}, {a[c], b[c], a[b][c]}, {h[1], h[a], h[a][1]}, \
       {f, g[0], Derivative[1][f]}, {s, x^2, x + y, {1}, Sin[x], h[a][1]}, \
       {f[0], g[0], Derivative[1][f][0], Derivative[2][f][0]/2}}"
    );
  }

  #[test]
  fn sort_identical_compound_expressions_tie() {
    assert_eq!(
      interpret("Sort[{f[b, 2], f[a, 1], f[b, 2], f[a, 1]}]").unwrap(),
      "{f[a, 1], f[a, 1], f[b, 2], f[b, 2]}"
    );
    assert_eq!(
      interpret("Order[f[g[x], {1, 2}], f[g[x], {1, 2}]]").unwrap(),
      "0"
    );
  }

  #[test]
  fn sort_by_abs() {
    assert_eq!(
      interpret("SortBy[{-3, 1, -2, 4}, Abs]").unwrap(),
      "{1, -2, -3, 4}"
    );
  }

  #[test]
  fn sort_by_length() {
    assert_eq!(
      interpret(r#"SortBy[{{1, 2, 3}, {1}, {1, 2}}, Length]"#).unwrap(),
      "{{1}, {1, 2}, {1, 2, 3}}"
    );
  }

  #[test]
  fn sort_by_anonymous_function() {
    assert_eq!(
      interpret("SortBy[{5, 1, 3, 2, 4}, (0 - #) &]").unwrap(),
      "{5, 4, 3, 2, 1}"
    );
  }

  // A list of functions sorts lexicographically by each criterion in turn.
  #[test]
  fn sort_by_multiple_criteria() {
    assert_eq!(
      interpret("SortBy[{1, 2, 3, 4}, {Mod[#, 2] &, # &}]").unwrap(),
      "{2, 4, 1, 3}"
    );
    assert_eq!(
      interpret("SortBy[{1, 2, 3, 4, 5, 6}, {Mod[#, 3] &, -# &}]").unwrap(),
      "{6, 3, 4, 1, 5, 2}"
    );
    // A single-element list is still treated as a criteria list.
    assert_eq!(
      interpret("SortBy[Range[6], {EvenQ}]").unwrap(),
      "{1, 3, 5, 2, 4, 6}"
    );
  }

  // SortBy[list, f, p] orders the keys f produces with the comparison
  // function p instead of canonically.
  #[test]
  fn sort_by_with_ordering_function() {
    assert_eq!(
      interpret("SortBy[{{1, 2}, {3, 1}, {2, 5}}, Last, Greater]").unwrap(),
      "{{2, 5}, {1, 2}, {3, 1}}"
    );
    assert_eq!(
      interpret("SortBy[{1, 2, 3, 4}, Identity, Greater]").unwrap(),
      "{4, 3, 2, 1}"
    );
    assert_eq!(
      interpret("SortBy[{5, 1, 3}, Identity, Less]").unwrap(),
      "{1, 3, 5}"
    );
    // A pure function works as well as an operator symbol.
    assert_eq!(
      interpret("SortBy[{3, 1, 2}, Identity, (#2 < #1 &)]").unwrap(),
      "{3, 2, 1}"
    );
    // Associations sort their entries by the value keys; other heads keep
    // their head.
    assert_eq!(
      interpret(
        r#"SortBy[<|"a" -> 3, "b" -> 1, "c" -> 2|>, Identity, Greater]"#
      )
      .unwrap(),
      "<|a -> 3, c -> 2, b -> 1|>"
    );
    assert_eq!(
      interpret("SortBy[f[3, 1, 2], Identity, Greater]").unwrap(),
      "f[3, 2, 1]"
    );
    // A comparison that never yields True leaves the order alone.
    assert_eq!(
      interpret("SortBy[{1, 2, 3}, Identity, x]").unwrap(),
      "{1, 2, 3}"
    );
    // An atom is still rejected.
    assert_eq!(
      interpret("SortBy[5, Identity, Greater]").unwrap(),
      "SortBy[5, Identity, Greater]"
    );
  }

  #[test]
  fn sort_by_string_length_tiebreaker() {
    assert_eq!(
      interpret(
        r#"SortBy[{"Four", "score", "seven", "years", "forth"}, StringLength]"#
      )
      .unwrap(),
      "{Four, forth, score, seven, years}"
    );
  }

  #[test]
  fn sort_by_string_length_three_char() {
    assert_eq!(
      interpret(r#"SortBy[{"and", "ago", "our"}, StringLength]"#).unwrap(),
      "{ago, and, our}"
    );
  }

  #[test]
  fn sort_by_non_list_head() {
    assert_eq!(
      interpret("SortBy[f[{3, 1}, {1}, {2, 2, 2}], Length]").unwrap(),
      "f[{1}, {3, 1}, {2, 2, 2}]"
    );
  }
}

mod catenate_messages {
  use super::*;

  #[test]
  fn non_list_argument_stays_unevaluated() {
    // A non-list argument must not error; it stays unevaluated with no message.
    clear_state();
    assert_eq!(interpret("Catenate[5]").unwrap(), "Catenate[5]");
    assert_eq!(interpret("Catenate[x]").unwrap(), "Catenate[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("Catenate")),
      "unexpected message: {msgs:?}"
    );
  }

  #[test]
  fn invalid_element_emits_invrp() {
    clear_state();
    assert_eq!(interpret("Catenate[{1, 2}]").unwrap(), "Catenate[{1, 2}]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Catenate::invrp: The argument 1 is not a valid Association or a list."
      )),
      "expected invrp for first invalid element, got {msgs:?}"
    );
  }

  #[test]
  fn invrp_reports_first_invalid_element() {
    clear_state();
    assert_eq!(
      interpret("Catenate[{{1}, 2}]").unwrap(),
      "Catenate[{{1}, 2}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Catenate::invrp: The argument 2 is not a valid Association or a list."
      )),
      "expected invrp naming the second element, got {msgs:?}"
    );
  }
}

mod sort_atomic_normal {
  use super::*;

  fn assert_normal(input: &str, expected_result: &str, msg_fragment: &str) {
    clear_state();
    assert_eq!(interpret(input).unwrap(), expected_result);
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(msg_fragment)),
      "expected normal message containing {msg_fragment:?}, got {msgs:?}"
    );
  }

  #[test]
  fn sort_integer_emits_normal() {
    assert_normal(
      "Sort[5]",
      "Sort[5]",
      "Sort::normal: Nonatomic expression expected at position 1 in Sort[5].",
    );
  }

  #[test]
  fn sort_symbol_emits_normal() {
    assert_normal(
      "Sort[x]",
      "Sort[x]",
      "Sort::normal: Nonatomic expression expected at position 1 in Sort[x].",
    );
  }

  #[test]
  fn sort_string_emits_normal() {
    assert_normal(
      r#"Sort["abc"]"#,
      "Sort[abc]",
      "Sort::normal: Nonatomic expression expected at position 1 in Sort[abc].",
    );
  }

  #[test]
  fn sort_two_arg_atom_emits_normal() {
    assert_normal(
      "Sort[5, Greater]",
      "Sort[5, Greater]",
      "Sort::normal: Nonatomic expression expected at position 1 in Sort[5, Greater].",
    );
  }

  #[test]
  fn sort_by_atom_emits_normal() {
    assert_normal(
      "SortBy[5, f]",
      "SortBy[5, f]",
      "SortBy::normal: Nonatomic expression expected at position 1 in SortBy[5, f].",
    );
  }

  #[test]
  fn nonatomic_inputs_do_not_emit() {
    // Lists and function calls are valid: no message, normal sorting.
    clear_state();
    assert_eq!(interpret("Sort[{3, 1, 2}]").unwrap(), "{1, 2, 3}");
    assert_eq!(interpret("Sort[f[3, 1, 2]]").unwrap(), "f[1, 2, 3]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("::normal")),
      "unexpected normal message: {msgs:?}"
    );
  }

  // Rational and Complex are atoms (AtomQ[5/3] = True) despite their
  // FunctionCall storage: list functions must emit ::normal and stay
  // unevaluated instead of operating on the internal arguments
  // (all wolframscript-verified).
  #[test]
  fn rational_and_complex_are_atomic() {
    for (input, result, tag) in [
      ("Sort[5/3]", "Sort[5/3]", "Sort::normal"),
      ("Reverse[3/4]", "Reverse[3/4]", "Reverse::normal"),
      ("First[5/3]", "First[5/3]", "First::normal"),
      ("Last[5/3]", "Last[5/3]", "Last::normal"),
      ("Rest[5/3]", "Rest[5/3]", "Rest::normal"),
      ("Most[5/3]", "Most[5/3]", "Most::normal"),
      ("Ordering[5/3]", "Ordering[5/3]", "Ordering::normal"),
      ("Flatten[5/3]", "Flatten[5/3]", "Flatten::normal"),
      (
        "Permutations[5/3]",
        "Permutations[5/3]",
        "Permutations::normal",
      ),
      ("Subsets[5/3]", "Subsets[5/3]", "Subsets::normal"),
      ("Accumulate[5/3]", "Accumulate[5/3]", "Accumulate::normal"),
      ("Sort[1 + 2 I]", "Sort[1 + 2*I]", "Sort::normal"),
      ("Reverse[1 + 2 I]", "Reverse[1 + 2*I]", "Reverse::normal"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), result, "result of {input}");
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(tag)),
        "expected {tag} for {input}, got {msgs:?}"
      );
    }
    // A default still short-circuits the message.
    clear_state();
    assert_eq!(interpret("First[5/3, d]").unwrap(), "d");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("::normal")),
      "unexpected normal message: {msgs:?}"
    );
  }
}

mod sort_canonical {
  use super::*;

  // Functions, rules and operator nodes compare structurally.
  #[test]
  fn same_q_of_functions_rules_and_operator_nodes() {
    assert_eq!(
      interpret(
        "{SameQ[Function[{x}, x + 1], Function[{x}, x + 1]], \
          SameQ[Function[{x}, x + 1], Function[{x}, x + 2]], \
          SameQ[a -> 1, a -> 1.], Hold[f /@ x] === Hold[f /@ x], \
          Hold[a; b] === Hold[a; c]}"
      )
      .unwrap(),
      "{True, False, False, True, False}"
    );
  }

  // Expressions with compound heads order by head, then by arguments.
  #[test]
  fn compound_heads_by_head_then_arguments() {
    assert_eq!(
      interpret(
        "{Sort[{h[f[a]][a], h[g][x]}], Sort[{h[f][b], h[g][a]}], \
          Sort[{h[z][a], h[f][a, b]}], Sort[{h[f][a], h[f][a, b], h[f][b]}], \
          Sort[{Derivative[1][f[a]][g[a]], Derivative[1][g][a]}]}"
      )
      .unwrap(),
      "{{h[g][x], h[f[a]][a]}, {h[f][b], h[g][a]}, {h[f][a, b], h[z][a]}, \
       {h[f][a], h[f][b], h[f][a, b]}, \
       {Derivative[1][g][a], Derivative[1][f[a]][g[a]]}}"
    );
  }

  // A sum whose greatest term is linear orders against a monomial by
  // variable, then by coefficient (wolframscript-verified).
  #[test]
  fn linear_sum_against_monomial() {
    for (input, expected) in [
      ("Sort[{x, -5 + 2x}]", "{x, -5 + 2*x}"),
      ("Sort[{x, -1 + x}]", "{-1 + x, x}"),
      ("Sort[{x, 1 + x/2}]", "{1 + x/2, x}"),
      ("Sort[{x^3, -1 + 2x}]", "{x^3, -1 + 2*x}"),
      ("Sort[{a, -1 + 2x}]", "{a, -1 + 2*x}"),
      ("Sort[{z, -1 + 2x}]", "{-1 + 2*x, z}"),
      ("Sort[{x, -1 + 2x + y}]", "{x, -1 + 2*x + y}"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // Two sums compare termwise from their greatest term; the early/late
  // class only places a sum among non-sums. Verified against wolframscript.
  #[test]
  fn sums_compare_termwise() {
    assert_eq!(
      interpret("Sort[{x - y z^3, 1 + x y z}]").unwrap(),
      "{1 + x*y*z, x - y*z^3}"
    );
    assert_eq!(
      interpret("Sort[{-3 + x, 8 - (x - 3)^2}]").unwrap(),
      "{8 - (-3 + x)^2, -3 + x}"
    );
    assert_eq!(
      interpret(
        "Sort[{1 - x, 1 + x, 1 - x^2, 1 + x^2, -1 + x, x - x^2, 1/x + 1, \
         Sqrt[x] + 1, 2 + x, 1 + 2 x, x + x^2}]"
      )
      .unwrap(),
      "{1 + x^(-1), 1 + Sqrt[x], 1 - x, -1 + x, 1 + x, 2 + x, 1 + 2*x, \
       1 - x^2, x - x^2, 1 + x^2, x + x^2}"
    );
  }

  // Compatible Quantities sort by their physical value, not structurally.
  #[test]
  fn sort_quantities_by_value() {
    assert_eq!(
      interpret(
        r#"Sort[{Quantity[3, "Meters"], Quantity[100, "Centimeters"], Quantity[2, "Meters"]}]"#
      )
      .unwrap(),
      "{Quantity[100, Centimeters], Quantity[2, Meters], Quantity[3, Meters]}"
    );
    assert_eq!(
      interpret(
        r#"Sort[{Quantity[90, "Minutes"], Quantity[1, "Hours"], Quantity[30, "Minutes"]}]"#
      )
      .unwrap(),
      "{Quantity[30, Minutes], Quantity[1, Hours], Quantity[90, Minutes]}"
    );
    assert_eq!(
      interpret(
        r#"Ordering[{Quantity[3, "Meters"], Quantity[100, "Centimeters"], Quantity[2, "Meters"]}]"#
      )
      .unwrap(),
      "{2, 3, 1}"
    );
  }

  #[test]
  fn sort_strings_case_insensitive() {
    assert_eq!(
      interpret(r#"Sort[{"Four", "score", "seven", "years", "forth"}]"#)
        .unwrap(),
      "{forth, Four, score, seven, years}"
    );
  }

  #[test]
  fn sort_strings_lowercase_before_uppercase() {
    assert_eq!(
      interpret(r#"Sort[{"abc", "ABC", "Abc", "aBc"}]"#).unwrap(),
      "{abc, aBc, Abc, ABC}"
    );
  }

  #[test]
  fn sort_numbers() {
    assert_eq!(
      interpret("Sort[{3, 1, 4, 1, 5, 9}]").unwrap(),
      "{1, 1, 3, 4, 5, 9}"
    );
  }

  #[test]
  fn sort_mixed_with_complex() {
    assert_eq!(
      interpret("Sort[{4, 1.0, a, 3+I}]").unwrap(),
      "{1., 3 + I, 4, a}"
    );
  }

  #[test]
  fn sort_function_call_and_byte_array() {
    // ByteArray sorts before an unrelated FunctionCall in canonical order.
    assert_eq!(
      interpret("Sort[{F[2], ByteArray[{2}]}]").unwrap(),
      "{ByteArray[<1>], F[2]}"
    );
  }

  #[test]
  fn sort_complex_same_real_part() {
    assert_eq!(
      interpret("Sort[{3+I, 3, 3-I}]").unwrap(),
      "{3, 3 - I, 3 + I}"
    );
  }

  #[test]
  fn sort_pure_imaginary() {
    assert_eq!(interpret("Sort[{I, -I, 1, -1}]").unwrap(), "{-1, -I, I, 1}");
  }

  #[test]
  fn sort_non_list_head() {
    // Sort should work on any expression head, not just List
    assert_eq!(interpret("Sort[f[c, a, b]]").unwrap(), "f[a, b, c]");
    assert_eq!(interpret("Sort[f[3, 1, 2]]").unwrap(), "f[1, 2, 3]");
    assert_eq!(interpret("Sort[g[c, a, b, d]]").unwrap(), "g[a, b, c, d]");
  }

  #[test]
  fn sort_non_list_head_with_comparator() {
    assert_eq!(
      interpret("Sort[f[1, 3, 2], Greater]").unwrap(),
      "f[3, 2, 1]"
    );
    assert_eq!(interpret("Sort[f[3, 1, 2], Less]").unwrap(), "f[1, 2, 3]");
  }

  #[test]
  fn sort_association_with_comparator() {
    // Sort[assoc, p] orders entries by their values using p.
    assert_eq!(
      interpret("Sort[<|\"a\" -> 3, \"b\" -> 1, \"c\" -> 2|>, Greater]")
        .unwrap(),
      "<|a -> 3, c -> 2, b -> 1|>"
    );
    assert_eq!(
      interpret("Sort[<|\"a\" -> 3, \"b\" -> 1, \"c\" -> 2|>, Less]").unwrap(),
      "<|b -> 1, c -> 2, a -> 3|>"
    );
  }

  #[test]
  fn sort_with_pure_function_greater() {
    assert_eq!(
      interpret("Sort[{5, 2, 8, 1, 9}, #1 > #2 &]").unwrap(),
      "{9, 8, 5, 2, 1}"
    );
  }

  #[test]
  fn sort_with_pure_function_less() {
    assert_eq!(
      interpret("Sort[{5, 2, 8, 1, 9}, #1 < #2 &]").unwrap(),
      "{1, 2, 5, 8, 9}"
    );
  }

  #[test]
  fn sort_with_pure_function_on_nested_list() {
    // Sort pairs by their second element ascending.
    assert_eq!(
      interpret("Sort[{{1, 2}, {3, 1}, {2, 5}}, #1[[2]] < #2[[2]] &]").unwrap(),
      "{{3, 1}, {1, 2}, {2, 5}}"
    );
  }

  #[test]
  fn sort_with_named_function() {
    assert_eq!(
      interpret("Sort[{5, 2, 8, 1, 9}, Function[{a, b}, a > b]]").unwrap(),
      "{9, 8, 5, 2, 1}"
    );
  }

  #[test]
  fn sort_with_pure_function_preserves_head() {
    // Custom comparator on a non-List head should also work.
    assert_eq!(
      interpret("Sort[f[3, 1, 2], #1 > #2 &]").unwrap(),
      "f[3, 2, 1]"
    );
  }

  #[test]
  fn sort_nested_lists_element_wise() {
    // Nested lists should be compared element-wise, not as strings
    assert_eq!(
      interpret("Sort[{{10, 1}, {2, 5}}]").unwrap(),
      "{{2, 5}, {10, 1}}"
    );
    assert_eq!(
      interpret("Sort[{{2, 1}, {1, 3}, {1, 2}}]").unwrap(),
      "{{1, 2}, {1, 3}, {2, 1}}"
    );
  }

  #[test]
  fn sort_nested_lists_by_length() {
    // Shorter lists come before longer lists when prefixes match
    assert_eq!(
      interpret("Sort[{{1, 2, 3}, {1}, {1, 2}}]").unwrap(),
      "{{1}, {1, 2}, {1, 2, 3}}"
    );
  }

  // Canonical Sort orders lists by LENGTH first, then element by element — so a
  // length-1 list precedes any length-2 list even when its first element is
  // larger. (LexicographicSort keeps the element-first order.)
  #[test]
  fn sort_shorter_list_before_longer_even_with_larger_head() {
    assert_eq!(
      interpret("Sort[{{3}, {1, 2}, {2}}]").unwrap(),
      "{{2}, {3}, {1, 2}}"
    );
    assert_eq!(
      interpret("Sort[{{1, 2, 3}, {5}, {2, 1}}]").unwrap(),
      "{{5}, {2, 1}, {1, 2, 3}}"
    );
    // A LexicographicSort of the same list keeps the element-first order.
    assert_eq!(
      interpret("LexicographicSort[{{3}, {1, 2}, {2}}]").unwrap(),
      "{{1, 2}, {2}, {3}}"
    );
  }

  #[test]
  fn sort_lists_after_atoms() {
    // Numbers sort before lists
    assert_eq!(
      interpret("Sort[{3, {1, 2}, 1, {0}}]").unwrap(),
      "{1, 3, {0}, {1, 2}}"
    );
  }

  // Same-head function calls also order by argument count first, so f[3] and
  // f[2] (one argument) precede f[1, 2] (two arguments).
  #[test]
  fn sort_function_calls_by_arg_count() {
    assert_eq!(
      interpret("Sort[{f[3], f[1, 2], f[2]}]").unwrap(),
      "{f[2], f[3], f[1, 2]}"
    );
    assert_eq!(
      interpret("Sort[{g[2, 3], g[1], g[5]}]").unwrap(),
      "{g[1], g[5], g[2, 3]}"
    );
    // Order agrees with Sort.
    assert_eq!(interpret("Order[f[3], f[1, 2]]").unwrap(), "1");
  }

  #[test]
  fn sort_function_calls_element_wise() {
    // Function calls compared by name, then args
    assert_eq!(
      interpret("Sort[{f[2], f[1], g[1]}]").unwrap(),
      "{f[1], f[2], g[1]}"
    );
  }

  #[test]
  fn sort_function_calls_before_lists() {
    // Function calls sort before lists
    assert_eq!(
      interpret("Sort[{f[2], {1}, g[1]}]").unwrap(),
      "{f[2], g[1], {1}}"
    );
  }

  #[test]
  fn sort_with_infinity() {
    // Wolfram canonical ordering: finite numbers first, then -Infinity, then Infinity
    assert_eq!(
      interpret("Sort[{5, Infinity, -Infinity, 0}]").unwrap(),
      "{0, 5, -Infinity, Infinity}"
    );
  }

  #[test]
  fn sort_with_negative_infinity() {
    assert_eq!(
      interpret("Sort[{3, -Infinity, 1, Infinity, -1, 0}]").unwrap(),
      "{-1, 0, 1, 3, -Infinity, Infinity}"
    );
  }

  #[test]
  fn ordered_q_with_infinity() {
    // In Wolfram canonical ordering, -Infinity sorts after finite numbers
    assert_eq!(
      interpret("OrderedQ[{-Infinity, 0, Infinity}]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("OrderedQ[{Infinity, 0, -Infinity}]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("OrderedQ[{0, 5, -Infinity, Infinity}]").unwrap(),
      "True"
    );
  }
}

mod lexicographic_sort {
  use super::*;

  // LexicographicSort orders elements element-wise lexicographically. Unlike
  // canonical Sort (which places shorter expressions first), it compares
  // entries position by position, treating a shorter list as a prefix.
  #[test]
  fn strings() {
    assert_eq!(
      interpret(r#"LexicographicSort[{"cat", "car", "care", "apple"}]"#)
        .unwrap(),
      "{apple, car, care, cat}"
    );
  }

  #[test]
  fn string_case_ordering() {
    assert_eq!(
      interpret(r#"LexicographicSort[{"a", "B", "c", "A"}]"#).unwrap(),
      "{a, A, B, c}"
    );
  }

  #[test]
  fn nested_lists_unequal_length() {
    // {2} (length 1) sorts by its first element, between {1, 2} and {3, 1}
    // — not pulled to the front the way canonical Sort would.
    assert_eq!(
      interpret("LexicographicSort[{{3, 1}, {1, 2}, {1, 1}, {2}}]").unwrap(),
      "{{1, 1}, {1, 2}, {2}, {3, 1}}"
    );
  }

  #[test]
  fn prefix_lists() {
    assert_eq!(
      interpret(r#"LexicographicSort[{"abc", "ab", "abcd"}]"#).unwrap(),
      "{ab, abc, abcd}"
    );
  }

  #[test]
  fn numbers() {
    assert_eq!(
      interpret("LexicographicSort[{10, 9, 100, 2}]").unwrap(),
      "{2, 9, 10, 100}"
    );
  }

  #[test]
  fn empty_and_single() {
    assert_eq!(interpret("LexicographicSort[{}]").unwrap(), "{}");
    assert_eq!(interpret("LexicographicSort[{5}]").unwrap(), "{5}");
  }

  #[test]
  fn atomic_arg_stays_unevaluated() {
    // A non-list atom yields ::normal and the unevaluated expression.
    assert_eq!(
      interpret("LexicographicSort[5]").unwrap(),
      "LexicographicSort[5]"
    );
  }
}

mod complement {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("Complement[{1, 2, 3, 4}, {2, 4}]").unwrap(),
      "{1, 3}"
    );
  }

  // SameTest replaces the membership (and dedup) comparison; previously
  // the parsed option was silently discarded.
  #[test]
  fn same_test_option() {
    for (input, expected) in [
      (
        "Complement[{1, 2, 3, 4}, {2.1}, SameTest -> (Abs[#1 - #2] < 0.5 &)]",
        "{1, 3, 4}",
      ),
      // Several excluded lists
      (
        "Complement[{1, 2, 3, 4, 5}, {2}, {4.2}, SameTest -> (Abs[#1 - #2] < 0.5 &)]",
        "{1, 3, 5}",
      ),
      // The kept elements are sorted and then deduplicated by the test
      // (keeping the canonically first of each equivalence class)
      (
        "Complement[{3, 1, 1.1}, {5}, SameTest -> (Abs[#1 - #2] < 0.5 &)]",
        "{1, 3}",
      ),
      (
        "Complement[{1.1, 3, 1}, {5}, SameTest -> (Abs[#1 - #2] < 0.5 &)]",
        "{1, 3}",
      ),
      (
        "Complement[{6, 4, 2}, {2.2}, SameTest -> (Abs[#1 - #2] < 0.5 &)]",
        "{4, 6}",
      ),
      (
        "Complement[{a, b, c, d}, {b}, SameTest -> (#1 === #2 &)]",
        "{a, c, d}",
      ),
      // A general head is preserved
      (
        "Complement[f[4, 2, 6], f[2.2], SameTest -> (Abs[#1 - #2] < 0.5 &)]",
        "f[4, 6]",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn no_overlap() {
    assert_eq!(
      interpret("Complement[{1, 2, 3}, {4, 5}]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn complete_overlap() {
    assert_eq!(interpret("Complement[{1, 2}, {1, 2}]").unwrap(), "{}");
  }

  #[test]
  fn multiple_exclusion_lists() {
    assert_eq!(
      interpret("Complement[{1, 2, 3, 4, 5}, {2}, {4}]").unwrap(),
      "{1, 3, 5}"
    );
  }
}

mod partition {
  use super::*;

  // Blocks of a matrix may overhang, wrapping cyclically or padding.
  #[test]
  fn multi_dimensional_overhang() {
    assert_eq!(
      interpret("Partition[{{1, 2}, {3, 4}}, {2, 2}, 1, -1]").unwrap(),
      "{{{{4, 3}, {2, 1}}, {{3, 4}, {1, 2}}}, {{{2, 1}, {4, 3}}, {{1, 2}, {3, 4}}}}"
    );
    assert_eq!(
      interpret("Partition[{{1}}, {2, 2}, 1, -1]").unwrap(),
      "{{{{1, 1}, {1, 1}}}}"
    );
    assert_eq!(
      interpret("Partition[{{1, 2, 3}, {4, 5, 6}}, {2, 2}, 1, {1, 1}, x]")
        .unwrap(),
      "{{{{1, 2}, {4, 5}}, {{2, 3}, {5, 6}}, {{3, x}, {6, x}}}, \
       {{{4, 5}, {x, x}}, {{5, 6}, {x, x}}, {{6, x}, {x, x}}}}"
    );
  }

  // A one-dimensional offset may be written as the one-element list {d}.
  #[test]
  fn offset_as_one_element_list() {
    assert_eq!(
      interpret("Partition[{1, 2, 3, 4}, 2, {1}]").unwrap(),
      "{{1, 2}, {2, 3}, {3, 4}}"
    );
    assert_eq!(interpret("Partition[{}, 2, {1}]").unwrap(), "{}");
  }

  #[test]
  fn basic() {
    assert_eq!(
      interpret("Partition[{1, 2, 3, 4, 5, 6}, 2]").unwrap(),
      "{{1, 2}, {3, 4}, {5, 6}}"
    );
  }

  // Degenerate block size 0 with an explicit positive offset d yields
  // Floor[Length/d] + 1 empty blocks (the 2-argument form still errors).
  #[test]
  fn zero_block_size_with_offset() {
    assert_eq!(
      interpret("Partition[{1, 2, 3}, 0, 1]").unwrap(),
      "{{}, {}, {}, {}}"
    );
    assert_eq!(interpret("Partition[{1, 2, 3}, 0, 2]").unwrap(), "{{}, {}}");
    assert_eq!(interpret("Partition[{}, 0, 1]").unwrap(), "{{}}");
  }

  #[test]
  fn with_offset() {
    assert_eq!(
      interpret("Partition[{1, 2, 3, 4, 5}, 3, 1]").unwrap(),
      "{{1, 2, 3}, {2, 3, 4}, {3, 4, 5}}"
    );
  }

  #[test]
  fn overhang_short_sublists() {
    assert_eq!(
      interpret("Partition[{1, 2, 3, 4, 5, 6, 7}, 3, 3, {1, 1}, {}]").unwrap(),
      "{{1, 2, 3}, {4, 5, 6}, {7}}"
    );
  }

  #[test]
  fn overhang_with_padding() {
    assert_eq!(
      interpret("Partition[{1, 2, 3, 4, 5}, 2, 2, {1, 1}, x]").unwrap(),
      "{{1, 2}, {3, 4}, {5, x}}"
    );
  }

  #[test]
  fn overhang_no_remainder() {
    assert_eq!(
      interpret("Partition[{1, 2, 3, 4}, 2, 2, {1, 1}, {}]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }

  #[test]
  fn drops_incomplete_without_overhang() {
    assert_eq!(
      interpret("Partition[{1, 2, 3, 4, 5}, 3]").unwrap(),
      "{{1, 2, 3}}"
    );
  }

  #[test]
  fn upto_audit_case() {
    // Audit case: UpTo[n] partitions into chunks of up to n with the last
    // chunk possibly shorter.
    assert_eq!(
      interpret("Partition[{a, b, c, d, e, f}, UpTo[4]]").unwrap(),
      "{{a, b, c, d}, {e, f}}"
    );
  }

  #[test]
  fn upto_smaller_chunks() {
    assert_eq!(
      interpret("Partition[{1, 2, 3, 4, 5}, UpTo[2]]").unwrap(),
      "{{1, 2}, {3, 4}, {5}}"
    );
  }

  #[test]
  fn upto_exact_multiple() {
    assert_eq!(
      interpret("Partition[{1, 2, 3, 4}, UpTo[2]]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }

  #[test]
  fn upto_chunk_larger_than_list() {
    assert_eq!(
      interpret("Partition[{1, 2, 3}, UpTo[10]]").unwrap(),
      "{{1, 2, 3}}"
    );
  }

  #[test]
  fn cyclic_11_basic() {
    // {1, 1} alignment: cyclic wrapping
    assert_eq!(
      interpret("Partition[{a, b, c, d, e}, 2, 1, {1, 1}]").unwrap(),
      "{{a, b}, {b, c}, {c, d}, {d, e}, {e, a}}"
    );
  }

  #[test]
  fn cyclic_11_short() {
    assert_eq!(
      interpret("Partition[{a, b, c}, 2, 1, {1, 1}]").unwrap(),
      "{{a, b}, {b, c}, {c, a}}"
    );
  }

  #[test]
  fn cyclic_11_with_stride() {
    assert_eq!(
      interpret("Partition[{a, b, c, d}, 3, 2, {1, 1}]").unwrap(),
      "{{a, b, c}, {c, d, a}}"
    );
  }

  #[test]
  fn cyclic_11_large_window() {
    assert_eq!(
      interpret("Partition[{a, b, c, d, e, f}, 4, 2, {1, 1}]").unwrap(),
      "{{a, b, c, d}, {c, d, e, f}, {e, f, a, b}}"
    );
  }

  #[test]
  fn cyclic_neg11_basic() {
    // {-1, -1}: wraps backwards
    assert_eq!(
      interpret("Partition[{a, b, c, d}, 2, 1, {-1, -1}]").unwrap(),
      "{{d, a}, {a, b}, {b, c}, {c, d}}"
    );
  }

  #[test]
  fn cyclic_neg11_with_stride() {
    assert_eq!(
      interpret("Partition[{a, b, c, d, e}, 3, 2, {-1, -1}]").unwrap(),
      "{{d, e, a}, {a, b, c}, {c, d, e}}"
    );
  }

  #[test]
  fn align_1_neg1_default() {
    // {1, -1} is the default, same as no overhang
    assert_eq!(
      interpret("Partition[{a, b, c, d}, 3, 1, {1, -1}]").unwrap(),
      "{{a, b, c}, {b, c, d}}"
    );
  }
}

mod symmetric_difference {
  use super::*;

  #[test]
  fn basic_two_lists() {
    assert_eq!(
      interpret("SymmetricDifference[{1, 2, 3}, {2, 3, 4}]").unwrap(),
      "{1, 4}"
    );
  }

  #[test]
  fn three_lists() {
    assert_eq!(
      interpret("SymmetricDifference[{1, 2, 3}, {2, 3, 4}, {3, 4, 5}]")
        .unwrap(),
      "{1, 3, 5}"
    );
  }

  #[test]
  fn with_duplicates() {
    assert_eq!(
      interpret("SymmetricDifference[{1, 2, 2, 3}, {2, 3, 4}]").unwrap(),
      "{1, 4}"
    );
  }

  #[test]
  fn identical_lists() {
    assert_eq!(
      interpret("SymmetricDifference[{1, 2, 3}, {1, 2, 3}]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn disjoint_lists() {
    assert_eq!(
      interpret("SymmetricDifference[{1, 2}, {3, 4}]").unwrap(),
      "{1, 2, 3, 4}"
    );
  }
}

mod delete_elements {
  use super::*;

  #[test]
  fn removes_all_instances() {
    assert_eq!(
      interpret("DeleteElements[{1, 2, 3, 4, 2, 1}, {1, 2}]").unwrap(),
      "{3, 4}"
    );
    assert_eq!(
      interpret("DeleteElements[{a, b, c, a, b}, {a}]").unwrap(),
      "{b, c, b}"
    );
  }

  #[test]
  fn missing_element_is_noop() {
    assert_eq!(
      interpret("DeleteElements[{1, 2, 3}, {5}]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("DeleteElements[{1, 2, 3}, {}]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn samesq_matching_distinguishes_real_and_integer() {
    // 1. is not SameQ to 1, so it is kept.
    assert_eq!(
      interpret("DeleteElements[{1.0, 2, 3}, {1}]").unwrap(),
      "{1., 2, 3}"
    );
  }

  #[test]
  fn preserves_head() {
    assert_eq!(
      interpret("DeleteElements[f[a, b, a, c], {a}]").unwrap(),
      "f[b, c]"
    );
  }

  #[test]
  fn single_multiplicity() {
    assert_eq!(
      interpret("DeleteElements[{5, 5, 5, 1}, 2 -> {5}]").unwrap(),
      "{5, 1}"
    );
    assert_eq!(
      interpret("DeleteElements[{1, 1, 1, 2, 2, 3}, 2 -> {1, 2}]").unwrap(),
      "{1, 3}"
    );
  }

  #[test]
  fn paired_multiplicities() {
    assert_eq!(
      interpret("DeleteElements[{1, 1, 1, 2, 2, 3}, {2, 1} -> {1, 2}]")
        .unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("DeleteElements[{a, b, c, a, b}, 1 -> {a, b}]").unwrap(),
      "{c, a, b}"
    );
  }

  #[test]
  fn infinity_multiplicity() {
    assert_eq!(
      interpret("DeleteElements[{5, 5, 5, 1}, Infinity -> {5}]").unwrap(),
      "{1}"
    );
  }

  #[test]
  fn non_list_spec_stays_unevaluated() {
    assert_eq!(
      interpret("DeleteElements[{1, 2, 3}, 5]").unwrap(),
      "DeleteElements[{1, 2, 3}, Infinity -> 5]"
    );
  }

  #[test]
  fn non_positive_multiplicity_stays_unevaluated() {
    assert_eq!(
      interpret("DeleteElements[{1, 2, 2, 3}, 0 -> {2}]").unwrap(),
      "DeleteElements[{1, 2, 2, 3}, 0 -> {2}]"
    );
  }
}

mod unique_elements {
  use super::*;

  #[test]
  fn two_lists() {
    // Elements unique to each list; multiplicity is not preserved and the
    // first-appearance order within each list is kept.
    assert_eq!(
      interpret("UniqueElements[{{1, 2, 2, b, b, a}, {4, 3, 2, 1}}]").unwrap(),
      "{{b, a}, {4, 3}}"
    );
  }

  #[test]
  fn simple_split() {
    assert_eq!(
      interpret("UniqueElements[{{1, 2, 3, 4, 5}, {3, 4, 5, 6, 7}}]").unwrap(),
      "{{1, 2}, {6, 7}}"
    );
  }

  #[test]
  fn three_lists_with_empty_result() {
    assert_eq!(
      interpret("UniqueElements[{{1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}}]")
        .unwrap(),
      "{{1}, {}, {6}}"
    );
  }

  #[test]
  fn duplicates_removed_within_output() {
    assert_eq!(
      interpret("UniqueElements[{{1, 1, 2, 3}, {3, 4, 4, 5}}]").unwrap(),
      "{{1, 2}, {4, 5}}"
    );
  }

  #[test]
  fn identical_lists_give_empty() {
    assert_eq!(
      interpret("UniqueElements[{{1, 2, 3}, {1, 2, 3}}]").unwrap(),
      "{{}, {}}"
    );
  }

  #[test]
  fn preserves_inner_head() {
    assert_eq!(
      interpret("UniqueElements[{f[1, 2, 3], f[2, 3, 4]}]").unwrap(),
      "{f[1], f[4]}"
    );
  }

  #[test]
  fn custom_test_makes_elements_equivalent() {
    // Two elements count as equivalent when they are congruent mod 3.
    // In {1, 2}: 1 (mod 1) matches 4 (mod 1) in the other list, so only 2
    // (mod 2) is unique. In {4, 6}: 4 (mod 1) matches 1, so only 6 (mod 0)
    // is unique.
    assert_eq!(
      interpret("UniqueElements[{{1, 2}, {4, 6}}, Mod[#1, 3] == Mod[#2, 3] &]")
        .unwrap(),
      "{{2}, {6}}"
    );
  }

  #[test]
  fn non_list_argument_stays_unevaluated() {
    assert_eq!(interpret("UniqueElements[5]").unwrap(), "UniqueElements[5]");
  }
}

mod count {
  use super::*;

  #[test]
  fn count_integer() {
    assert_eq!(interpret("Count[{1, 2, 3, 2, 1}, 2]").unwrap(), "2");
  }

  #[test]
  fn count_zero_matches() {
    assert_eq!(interpret("Count[{1, 2, 3}, 4]").unwrap(), "0");
  }

  #[test]
  fn count_symbol() {
    assert_eq!(interpret("Count[{a, b, a, c, a}, a]").unwrap(), "3");
  }

  #[test]
  fn count_with_head_pattern() {
    assert_eq!(interpret("Count[{1, a, 2, b, 3}, _Integer]").unwrap(), "3");
  }

  #[test]
  fn count_with_symbol_pattern() {
    assert_eq!(interpret("Count[{1, a, 2, b, 3}, _Symbol]").unwrap(), "2");
  }

  #[test]
  fn count_with_blank() {
    assert_eq!(interpret("Count[{1, 2, 3}, _]").unwrap(), "3");
  }
}

mod counts {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("Counts[{a, b, a, c, b, a}]").unwrap(),
      "<|a -> 3, b -> 2, c -> 1|>"
    );
  }

  #[test]
  fn integers() {
    assert_eq!(
      interpret("Counts[{1, 2, 1, 3, 2, 1}]").unwrap(),
      "<|1 -> 3, 2 -> 2, 3 -> 1|>"
    );
  }

  #[test]
  fn single_element() {
    assert_eq!(interpret("Counts[{x}]").unwrap(), "<|x -> 1|>");
  }

  #[test]
  fn all_same() {
    assert_eq!(interpret("Counts[{a, a, a}]").unwrap(), "<|a -> 3|>");
  }

  // On an association, Counts tallies the values.
  #[test]
  fn association_counts_values() {
    assert_eq!(
      interpret("Counts[<|a -> 1, b -> 1, c -> 2|>]").unwrap(),
      "<|1 -> 2, 2 -> 1|>"
    );
    assert_eq!(
      interpret("Counts[<|a -> 1, b -> 2, c -> 1, d -> 3, e -> 1|>]").unwrap(),
      "<|1 -> 3, 2 -> 1, 3 -> 1|>"
    );
  }
}

mod clip {
  use super::*;

  #[test]
  fn clip_above() {
    assert_eq!(interpret("Clip[15, {0, 10}]").unwrap(), "10");
  }

  #[test]
  fn clip_below() {
    assert_eq!(interpret("Clip[-5, {0, 10}]").unwrap(), "0");
  }

  #[test]
  fn clip_within() {
    assert_eq!(interpret("Clip[5, {0, 10}]").unwrap(), "5");
  }

  #[test]
  fn clip_default() {
    // Clip[x
    assert_eq!(interpret("Clip[1.5]").unwrap(), "1");
    assert_eq!(interpret("Clip[-0.5]").unwrap(), "-0.5");
    assert_eq!(interpret("Clip[0.5]").unwrap(), "0.5");
    assert_eq!(interpret("Clip[5]").unwrap(), "1");
    assert_eq!(interpret("Clip[-5]").unwrap(), "-1");
  }

  #[test]
  fn clip_boundaries() {
    assert_eq!(interpret("Clip[0, {0, 10}]").unwrap(), "0");
    assert_eq!(interpret("Clip[10, {0, 10}]").unwrap(), "10");
  }

  #[test]
  fn clip_list_default() {
    assert_eq!(interpret("Clip[{-2, 0.5, 3}]").unwrap(), "{-1, 0.5, 1}");
  }

  #[test]
  fn clip_list_with_range() {
    assert_eq!(
      interpret("Clip[{-2, 0.5, 3}, {0, 1}]").unwrap(),
      "{0, 0.5, 1}"
    );
  }

  #[test]
  fn clip_list_with_replacements() {
    assert_eq!(
      interpret("Clip[{-2, 0.5, 3}, {0, 1}, {a, b}]").unwrap(),
      "{a, 0.5, b}"
    );
  }

  #[test]
  fn clip_preserves_exact_rational() {
    // A rational within range stays exact (not floatified to 0.5).
    assert_eq!(interpret("Clip[1/2]").unwrap(), "1/2");
    assert_eq!(interpret("Clip[3/2]").unwrap(), "1");
  }

  #[test]
  fn clip_symbolic_constants() {
    // Symbolic real numerics clamp to the exact bound.
    assert_eq!(interpret("Clip[Pi]").unwrap(), "1");
    assert_eq!(interpret("Clip[E]").unwrap(), "1");
    assert_eq!(interpret("Clip[-Pi]").unwrap(), "-1");
    assert_eq!(interpret("Clip[Sqrt[2]]").unwrap(), "1");
  }

  #[test]
  fn clip_symbolic_within_range_kept_exact() {
    // Within the explicit range, the exact expression is returned unchanged.
    assert_eq!(interpret("Clip[Pi, {0, 10}]").unwrap(), "Pi");
    assert_eq!(interpret("Clip[Sqrt[2]/2]").unwrap(), "1/Sqrt[2]");
  }

  #[test]
  fn clip_symbolic_with_replacements() {
    assert_eq!(interpret("Clip[2 Pi, {0, 5}, {a, b}]").unwrap(), "b");
    assert_eq!(interpret("Clip[Pi, {0, 2}]").unwrap(), "2");
  }

  #[test]
  fn clip_nonnumeric_stays_unevaluated() {
    assert_eq!(interpret("Clip[x]").unwrap(), "Clip[x]");
  }

  #[test]
  fn clip_infinity_clamps_to_bounds() {
    // Infinity clamps to the upper bound, -Infinity to the lower bound.
    assert_eq!(interpret("Clip[Infinity]").unwrap(), "1");
    assert_eq!(interpret("Clip[-Infinity]").unwrap(), "-1");
    assert_eq!(interpret("Clip[Infinity, {0, 10}]").unwrap(), "10");
    assert_eq!(interpret("Clip[-Infinity, {-5, 5}]").unwrap(), "-5");
    // With out-of-range replacements, the above/below value is used.
    assert_eq!(
      interpret("Clip[Infinity, {-5, 5}, {-100, 100}]").unwrap(),
      "100"
    );
    assert_eq!(interpret("Clip[Infinity, {2, 8}, {a, b}]").unwrap(), "b");
  }

  #[test]
  fn clip_infinity_as_a_bound_evaluates() {
    // Regression: the bounds themselves accept `±Infinity` for a one-sided
    // range, the same way the clipped value does above. Previously only
    // `try_eval_to_f64` (which rejects Infinity) was used on the bounds,
    // so any `Clip[x, {.., Infinity}]` or `Clip[x, {-Infinity, ..}]` stayed
    // unevaluated no matter what `x` was.
    assert_eq!(interpret("Clip[5, {0, Infinity}]").unwrap(), "5");
    assert_eq!(interpret("Clip[-5, {0, Infinity}]").unwrap(), "0");
    assert_eq!(interpret("Clip[-5, {-Infinity, 0}]").unwrap(), "-5");
    assert_eq!(interpret("Clip[5, {-Infinity, 0}]").unwrap(), "0");
    assert_eq!(
      interpret("Clip[{-5, 1, 3.5}, {0, Infinity}]").unwrap(),
      "{0, 1, 3.5}"
    );
  }

  #[test]
  fn clip_indeterminate_returns_indeterminate() {
    assert_eq!(interpret("Clip[Indeterminate]").unwrap(), "Indeterminate");
  }

  #[test]
  fn clip_complex_infinity_stays_unevaluated() {
    // Clip::nord — ComplexInfinity has no ordering.
    assert_eq!(
      interpret("Clip[ComplexInfinity]").unwrap(),
      "Clip[ComplexInfinity]"
    );
  }

  #[test]
  fn clip_complex_number_stays_unevaluated() {
    // Clip::ncompl — a genuine complex number cannot be clipped.
    assert_eq!(interpret("Clip[I]").unwrap(), "Clip[I]");
    assert_eq!(interpret("Clip[2 + 3 I]").unwrap(), "Clip[2 + 3*I]");
  }
}

mod random_choice {
  use super::*;

  #[test]
  fn single_choice() {
    let result = interpret("RandomChoice[{a, b, c}]").unwrap();
    assert!(result == "a" || result == "b" || result == "c");
  }

  #[test]
  fn multiple_choices() {
    assert_eq!(
      interpret("Length[RandomChoice[{1, 2, 3}, 10]]").unwrap(),
      "10"
    );
  }

  #[test]
  fn single_element_list() {
    assert_eq!(interpret("RandomChoice[{x}]").unwrap(), "x");
    assert_eq!(interpret("RandomChoice[{x}, 3]").unwrap(), "{x, x, x}");
  }

  // A zero dimension yields an empty result (not an error).
  #[test]
  fn zero_dimension_gives_empty() {
    assert_eq!(interpret("RandomChoice[{1, 2, 3}, 0]").unwrap(), "{}");
    assert_eq!(interpret("RandomChoice[{1, 2, 3}, {0}]").unwrap(), "{}");
  }

  // An empty choice list emits lrwl and stays unevaluated (not a hard error).
  #[test]
  fn empty_list_emits_lrwl() {
    for input in ["RandomChoice[{}]", "RandomChoice[{}, 3]"] {
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, input, "result mismatch for {input}");
      assert!(
        r.warnings.iter().any(|w| w.contains("RandomChoice::lrwl")),
        "expected lrwl for {input}, got {:?}",
        r.warnings
      );
    }
  }

  // A malformed `weights -> choices` rule emits wolframscript's message and
  // stays unevaluated instead of raising a hard error.
  #[test]
  fn malformed_weight_rules_emit_messages() {
    for (input, tag) in [
      ("RandomChoice[{} -> {}]", "lrwl"),
      ("RandomChoice[{1, 2} -> x]", "lrwl"),
      ("RandomChoice[x -> {a}]", "wghtv"),
      ("RandomChoice[{x, 1} -> {a, b}]", "wghtv"),
      ("RandomChoice[{-1, 2} -> {a, b}]", "wghtv"),
      ("RandomChoice[{0, 0} -> {a, b}]", "wghtv"),
      ("RandomChoice[{1, I} -> {a, b}]", "wghtv"),
      ("RandomChoice[{} -> {a}]", "wghtvl"),
      ("RandomChoice[{1, 2} -> {a, b, c}, 3]", "wghtvl"),
    ] {
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, input, "result mismatch for {input}");
      let expected = format!("RandomChoice::{tag}:");
      assert!(
        r.warnings.iter().any(|w| w.contains(&expected)),
        "expected {tag} for {input}, got {:?}",
        r.warnings
      );
    }
    // A zero weight is fine as long as the total is positive.
    assert_eq!(
      interpret("RandomChoice[{0, 1} -> {a, b}, 3]").unwrap(),
      "{b, b, b}"
    );
  }

  // A negative or non-integer dimension emits ::array and stays unevaluated,
  // rather than raising a hard evaluation error.
  #[test]
  fn invalid_dimension_emits_array_message() {
    for input in [
      "RandomChoice[{1, 2, 3}, -1]",
      "RandomChoice[{1, 2, 3}, {-1}]",
      "RandomInteger[{1, 6}, -1]",
      "RandomInteger[{1, 6}, {-1}]",
      "RandomReal[1, -1]",
      "RandomComplex[1, -1]",
    ] {
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, input, "result mismatch for {input}");
      assert!(
        r.warnings.iter().any(|w| w.contains("::array")),
        "expected ::array for {input}, got {:?}",
        r.warnings
      );
    }
  }
}

mod random_sample {
  use super::*;

  // `UpTo[n]` samples as many elements as there are, up to n.
  #[test]
  fn up_to_count() {
    assert_eq!(
      interpret(
        "{Sort[RandomSample[{a, b, c}, UpTo[30]]], Length[RandomSample[Range[50], UpTo[30]]], RandomSample[{}, UpTo[3]]}"
      )
      .unwrap(),
      "{{a, b, c}, 30, {}}"
    );
  }

  #[test]
  fn association_is_shuffled_with_pairs_intact() {
    assert_eq!(
      interpret("Sort[Normal[RandomSample[<|1 -> a, 2 -> b, 3 -> c|>]]]")
        .unwrap(),
      "{1 -> a, 2 -> b, 3 -> c}"
    );
    assert_eq!(
      interpret("Head[RandomSample[<|1 -> a, 2 -> b, 3 -> c|>]]").unwrap(),
      "Association"
    );
  }

  #[test]
  fn association_with_count() {
    assert_eq!(
      interpret("Length[RandomSample[<|1 -> a, 2 -> b, 3 -> c|>, 2]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("SubsetQ[{a, b, c}, Values[RandomSample[<|1 -> a, 2 -> b, 3 -> c|>, 2]]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn sample_count() {
    assert_eq!(
      interpret("Length[RandomSample[{1, 2, 3, 4, 5}, 3]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn full_permutation() {
    assert_eq!(interpret("Length[RandomSample[{a, b, c}]]").unwrap(), "3");
  }

  #[test]
  fn sample_one() {
    let result = interpret("RandomSample[{a, b, c}, 1]").unwrap();
    assert!(result == "{a}" || result == "{b}" || result == "{c}");
  }

  #[test]
  fn no_duplicates() {
    // RandomSample should return distinct elements
    assert_eq!(
      interpret("Length[DeleteDuplicates[RandomSample[{1, 2, 3, 4, 5}, 5]]]")
        .unwrap(),
      "5"
    );
  }

  // Asking for more elements than the set holds is reported and the call left
  // alone; it used to raise a hard error, which aborts the whole evaluation.
  #[test]
  fn sample_longer_than_the_set_reports_smplen() {
    use woxi::interpret_with_stdout;
    let r = interpret_with_stdout("RandomSample[{1, 2}, 5]").unwrap();
    assert_eq!(r.result, "RandomSample[{1, 2}, 5]");
    assert!(
      r.warnings.iter().any(|w| w
        == "RandomSample::smplen: RandomSample cannot generate a sample of \
            length 5, which is greater than the length of the sample set \
            {1, 2}. If you want a choice of possibly repeated elements from \
            the set, use RandomChoice."),
      "expected smplen message, got {:?}",
      r.warnings
    );
    let r = interpret_with_stdout("RandomSample[{}, 1]").unwrap();
    assert_eq!(r.result, "RandomSample[{}, 1]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("RandomSample::smplen")),
      "expected smplen message, got {:?}",
      r.warnings
    );
    // Sampling the whole set, or none of it, is fine.
    assert_eq!(
      interpret("Sort[RandomSample[{1, 2, 3}, 3]]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(interpret("RandomSample[{1, 2, 3}, 0]").unwrap(), "{}");
  }
}

mod part_extraction {
  use super::*;

  #[test]
  fn nested_list_part_via_variable() {
    // Test that Part extraction works correctly for nested lists stored in variables
    assert_eq!(interpret("x = {{a, b}, {c, d}}; x[[1]]").unwrap(), "{a, b}");
    assert_eq!(interpret("x = {{a, b}, {c, d}}; x[[2]]").unwrap(), "{c, d}");
  }

  #[test]
  fn deeply_nested_list_part() {
    assert_eq!(
      interpret("x = {{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}; x[[1]]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }

  #[test]
  fn part_all_flat_list() {
    // Part[list, All] returns the list as-is
    assert_eq!(interpret("{a, b, c}[[All]]").unwrap(), "{a, b, c}");
  }

  #[test]
  fn part_all_column_extraction() {
    // Part[matrix, All, i] extracts column i
    assert_eq!(
      interpret("{{1, 2}, {3, 4}, {5, 6}}[[All, 1]]").unwrap(),
      "{1, 3, 5}"
    );
    assert_eq!(
      interpret("{{1, 2}, {3, 4}, {5, 6}}[[All, 2]]").unwrap(),
      "{2, 4, 6}"
    );
  }

  #[test]
  fn part_row_and_column_index() {
    // M = {{a, b, c}, {d, e, f}}; M[[1, 2]] extracts row 1, column 2 → b
    assert_eq!(
      interpret("M = {{a, b, c}, {d, e, f}}; M[[1, 2]]").unwrap(),
      "b"
    );
  }

  #[test]
  fn part_single_index_on_named_list() {
    // A = {a, b, c, d}; A[[3]] extracts the third element.
    assert_eq!(interpret("A = {a, b, c, d}; A[[3]]").unwrap(), "c");
  }

  #[test]
  fn part_full_span_then_column() {
    // B[[;;, 2]] with a 3x3 matrix extracts column 2.
    assert_eq!(
      interpret("B = {{a, b, c}, {d, e, f}, {g, h, i}}; B[[;;, 2]]").unwrap(),
      "{b, e, h}"
    );
  }

  #[test]
  fn part_span_then_span() {
    // B[[1;;2, 1;;2]] extracts the top-left 2x2 sub-matrix.
    assert_eq!(
      interpret("B = {{a, b, c}, {d, e, f}, {g, h, i}}; B[[1;;2, 1;;2]]")
        .unwrap(),
      "{{a, b}, {d, e}}"
    );
  }

  #[test]
  fn part_list_rows_and_negative_span_cols() {
    // Rows 1 and 3, columns -2 through -1 (last two) of a 3×3 matrix.
    assert_eq!(
      interpret("B = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}; B[[{1, 3}, -2;;-1]]")
        .unwrap(),
      "{{2, 3}, {8, 9}}"
    );
  }

  #[test]
  fn part_row_then_all() {
    // Part[matrix, i, All] returns the whole row
    assert_eq!(
      interpret("{{1, 2, 3}, {4, 5, 6}}[[1, All]]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn part_all_all_identity() {
    // Part[matrix, All, All] returns the matrix as-is
    assert_eq!(
      interpret("{{a, b, c}, {d, e, f}}[[All, All]]").unwrap(),
      "{{a, b, c}, {d, e, f}}"
    );
  }

  #[test]
  fn part_all_3d_array() {
    // Part[3d, All, All, 1] extracts first element at deepest level
    assert_eq!(
      interpret("{{{a, b}, {c, d}}, {{e, f}, {g, h}}}[[All, All, 1]]").unwrap(),
      "{{a, c}, {e, g}}"
    );
  }

  #[test]
  fn part_all_on_function_call() {
    assert_eq!(interpret("f[a, b, c][[All]]").unwrap(), "f[a, b, c]");
  }

  #[test]
  fn part_matrix_assignment_updates_cell() {
    // A[[1, 2]] = 5 updates the matrix in place.
    assert_eq!(
      interpret("A = {{1, 2}, {3, 4}}; A[[1, 2]] = 5; A").unwrap(),
      "{{1, 5}, {3, 4}}"
    );
  }

  #[test]
  fn part_function_call_assignment_updates_element() {
    // Part[x, i] = v is the same operation as x[[i]] = v — Part[...] is
    // just the function-call spelling of the [[...]] bracket syntax.
    // Wolfram notebooks' saved-definitions boxes commonly spell it this
    // way, so both forms must reach the same Part-assignment code path.
    assert_eq!(
      interpret("x = {1, 2, 3}; Part[x, 2] = 99; x").unwrap(),
      "{1, 99, 3}"
    );
  }

  #[test]
  fn part_function_call_assignment_updates_matrix_cell() {
    assert_eq!(
      interpret("A = {{1, 2}, {3, 4}}; Part[A, 1, 2] = 5; A").unwrap(),
      "{{1, 5}, {3, 4}}"
    );
  }

  #[test]
  fn part_assignment_on_undefined_symbol_returns_rhs() {
    // Matches Mathematica: Part assignment on a symbol with no immediate
    // value emits a 'Set::noval' warning and returns the RHS unchanged.
    clear_state();
    assert_eq!(interpret("freshPartUndefA[[1, 2]] = 5").unwrap(), "5");
  }

  #[test]
  fn part_assignment_on_undefined_symbol_list_rhs() {
    clear_state();
    assert_eq!(
      interpret("freshPartUndefB[[;;, 2]] = {6, 7}").unwrap(),
      "{6, 7}"
    );
  }

  #[test]
  fn part_list_of_indices_assignment_distributes() {
    // a[[{i, j}]] = {x, y} assigns element-wise when lengths match.
    assert_eq!(
      interpret("a = {1, 2, 3, 4, 5}; a[[{1, 3}]] = {99, 88}; a").unwrap(),
      "{99, 2, 88, 4, 5}"
    );
  }

  #[test]
  fn part_list_of_indices_assignment_broadcasts_scalar() {
    // a[[{i, j}]] = scalar broadcasts the scalar to every selected position.
    assert_eq!(
      interpret("a = {1, 2, 3, 4, 5}; a[[{1, 3}]] = 0; a").unwrap(),
      "{0, 2, 0, 4, 5}"
    );
  }

  #[test]
  fn part_list_of_indices_assignment_broadcasts_mismatched_list() {
    // RHS list with different length is broadcast as a whole to each position.
    assert_eq!(
      interpret("a = {1, 2, 3, 4, 5}; a[[{1, 3, 5}]] = {99, 88}; a").unwrap(),
      "{{99, 88}, 2, {99, 88}, 4, {99, 88}}"
    );
  }

  #[test]
  fn part_list_of_indices_assignment_with_inner_column() {
    // Nested case: a[[{i, j}, k]] = {x, y} sets column k of selected rows.
    assert_eq!(
      interpret(
        "a = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}; a[[{1, 3}, 2]] = {99, 88}; a"
      )
      .unwrap(),
      "{{1, 99, 3}, {4, 5, 6}, {7, 88, 9}}"
    );
  }

  #[test]
  fn part_list_of_indices_assignment_swap_in_module() {
    // Regression: Module-local list with `a[[{i, j}]] = a[[{j, i}]]` swap.
    assert_eq!(
      interpret(
        "swap[lst_, i_, j_] := Module[{a = lst}, a[[{i, j}]] = a[[{j, i}]]; a]; swap[{1, 2, 3, 4, 5}, 1, 3]"
      )
      .unwrap(),
      "{3, 2, 1, 4, 5}"
    );
  }

  #[test]
  fn part_all_with_variable() {
    assert_eq!(
      interpret("x = {{1, 2}, {3, 4}}; x[[All, 1]]").unwrap(),
      "{1, 3}"
    );
  }

  #[test]
  fn all_evaluates_to_itself() {
    assert_eq!(interpret("All").unwrap(), "All");
  }

  #[test]
  fn part_list_of_rows_then_column() {
    // Regression: Part[matrix, {i1, i2}, j] should extract column j
    // from rows i1 and i2, not apply `j` to the result of selecting rows.
    assert_eq!(
      interpret("{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}[[{1, 3}, 2]]").unwrap(),
      "{2, 8}"
    );
    assert_eq!(
      interpret("{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}[[{1, 3}, 1]]").unwrap(),
      "{1, 7}"
    );
  }

  #[test]
  fn part_list_of_rows_then_list_of_columns() {
    // Regression: Part[matrix, {i1, i2}, {j1, j2}] should give a sub-matrix
    assert_eq!(
      interpret("{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}[[{1, 3}, {1, 2}]]").unwrap(),
      "{{1, 2}, {7, 8}}"
    );
  }

  #[test]
  fn part_list_of_rows_only() {
    // Single List index still works
    assert_eq!(
      interpret("{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}[[{1, 3}]]").unwrap(),
      "{{1, 2, 3}, {7, 8, 9}}"
    );
  }
}

mod length_function {
  use super::*;

  #[test]
  fn length_with_variable() {
    // Test that Length works with lists stored in variables
    assert_eq!(interpret("x = {1, 2, 3}; Length[x]").unwrap(), "3");
    assert_eq!(interpret("x = {}; Length[x]").unwrap(), "0");
  }

  #[test]
  fn length_with_nested_list_variable() {
    assert_eq!(
      interpret("x = {{a, b}, {c, d}, {e, f}}; Length[x]").unwrap(),
      "3"
    );
  }

  #[test]
  fn length_of_atoms() {
    // Atoms have Length 0
    assert_eq!(interpret("Length[42]").unwrap(), "0");
    assert_eq!(interpret("Length[3.14]").unwrap(), "0");
    assert_eq!(interpret(r#"Length["hello"]"#).unwrap(), "0");
    assert_eq!(interpret("Length[x]").unwrap(), "0");
    assert_eq!(interpret("Length[True]").unwrap(), "0");
  }

  #[test]
  fn length_of_function_call() {
    // Length counts top-level arguments of any head
    assert_eq!(interpret("Length[f[a, b, c]]").unwrap(), "3");
    assert_eq!(interpret("Length[f[]]").unwrap(), "0");
    assert_eq!(interpret("Length[g[x]]").unwrap(), "1");
    assert_eq!(interpret("Length[Plus[a, b, c]]").unwrap(), "3");
  }

  #[test]
  fn length_of_symbolic_expressions() {
    // Symbolic arithmetic expressions
    assert_eq!(interpret("Length[a + b]").unwrap(), "2");
    assert_eq!(interpret("Length[a + b + c]").unwrap(), "3");
    assert_eq!(interpret("Length[a * b * c]").unwrap(), "3");
    assert_eq!(interpret("Length[a^b]").unwrap(), "2");
  }

  // A rule has the two parts its FullForm shows. A package that reads its own
  // rules apart (`rule[[1, 1, 2, 1]]`, as Rubi does) depends on it.
  #[test]
  fn length_of_rules_and_other_operator_forms() {
    assert_eq!(interpret("Length[a -> b]").unwrap(), "2");
    assert_eq!(interpret("Length[a :> b]").unwrap(), "2");
    assert_eq!(
      interpret("Length[HoldPattern[q[x_]] :> (x^2 /; x > 0)]").unwrap(),
      "2"
    );
    assert_eq!(interpret("Length[a && b]").unwrap(), "2");
    assert_eq!(interpret("Length[!a]").unwrap(), "1");
    assert_eq!(interpret("Length[a ;; b]").unwrap(), "2");
    assert_eq!(interpret("Length[Infinity]").unwrap(), "1");
    assert_eq!(interpret("Length[ComplexInfinity]").unwrap(), "0");
  }

  // A number stays an atom however it is spelled: `2 + 3 I` is `Complex[2, 3]`
  // and `1/2` is `Rational[1, 2]`, and neither has parts to count.
  #[test]
  fn length_of_exact_numbers_is_zero() {
    assert_eq!(interpret("Length[2 + 3 I]").unwrap(), "0");
    assert_eq!(interpret("Length[Complex[2, 3]]").unwrap(), "0");
    assert_eq!(interpret("Length[1/2]").unwrap(), "0");
  }

  // Length of a SparseArray is its first dimension, like a dense array —
  // not the number of parts in its canonical four-argument form.
  #[test]
  fn length_of_sparse_array() {
    assert_eq!(interpret("Length[SparseArray[{1 -> 1}, 5]]").unwrap(), "5");
    assert_eq!(
      interpret("Length[SparseArray[{{1, 1} -> 1}, {2, 3}]]").unwrap(),
      "2"
    );
    assert_eq!(interpret("Length[SparseArray[{i_} :> i, 7]]").unwrap(), "7");
  }
}

mod part_paren_extended {
  use super::*;

  #[test]
  fn paren_part_basic() {
    // (expr)[[index]] should work for parenthesized expressions
    assert_eq!(interpret("({a, b, c})[[2]]").unwrap(), "b");
  }

  #[test]
  fn paren_part_with_set() {
    // (var = expr)[[index]] should evaluate the Set and then extract Part
    assert_eq!(interpret("(x = {10, 20, 30})[[2]]").unwrap(), "20");
  }

  #[test]
  fn paren_part_function_result() {
    // (FunctionCall)[[index]] where function returns a list
    assert_eq!(interpret("(MonomialFactor[u, x])[[1]]").unwrap(), "u");
  }

  #[test]
  fn paren_part_unsameq() {
    // (expr)[[1]] =!= 0 should work
    assert_eq!(
      interpret("(MonomialFactor[u, x])[[1]] =!= 0").unwrap(),
      "True"
    );
  }

  #[test]
  fn paren_part_nested_index() {
    // (expr)[[1]][[2]] should apply Part twice
    assert_eq!(interpret("({{a, b}, {c, d}})[[1]][[2]]").unwrap(), "b");
  }
}

mod part_binary_op {
  use super::*;

  #[test]
  fn part_of_power() {
    // Power[base, exp][[1]] = base, [[2]] = exp
    assert_eq!(interpret("(a^b)[[1]]").unwrap(), "a");
    assert_eq!(interpret("(a^b)[[2]]").unwrap(), "b");
    assert_eq!(interpret("(a^b)[[0]]").unwrap(), "Power");
  }

  #[test]
  fn part_of_reciprocal() {
    // 1/(2*x - 3) = Power[-3 + 2*x, -1]
    assert_eq!(interpret("(1/(2*x - 3))[[1]]").unwrap(), "-3 + 2*x");
    assert_eq!(interpret("(1/(2*x - 3))[[2]]").unwrap(), "-1");
  }

  #[test]
  fn part_of_plus() {
    assert_eq!(interpret("(a + b)[[1]]").unwrap(), "a");
    assert_eq!(interpret("(a + b)[[2]]").unwrap(), "b");
    assert_eq!(interpret("(a + b)[[0]]").unwrap(), "Plus");
  }

  #[test]
  fn part_of_plus_three_terms_head() {
    // Part 0 of a Plus expression returns the head symbol Plus.
    assert_eq!(interpret("(a + b + c)[[0]]").unwrap(), "Plus");
  }

  #[test]
  fn part_of_plus_three_terms_second() {
    // Part 2 of `a + b + c` (sorted canonically by Plus) is `b`.
    assert_eq!(interpret("(a + b + c)[[2]]").unwrap(), "b");
  }

  #[test]
  fn part_of_times() {
    assert_eq!(interpret("(a*b)[[1]]").unwrap(), "a");
    assert_eq!(interpret("(a*b)[[2]]").unwrap(), "b");
    assert_eq!(interpret("(a*b)[[0]]").unwrap(), "Times");
  }

  #[test]
  fn part_negative_index() {
    // Negative index: [[−1]] is last part
    assert_eq!(interpret("(a^b)[[-1]]").unwrap(), "b");
    assert_eq!(interpret("(a^b)[[-2]]").unwrap(), "a");
  }

  #[test]
  fn part_unicode_double_struck_brackets() {
    // 〚 (U+301A) and 〛 (U+301B) are the Wolfram double-struck
    // part-bracket glyphs and should behave identically to [[ ]].
    assert_eq!(
      interpret("myList = {10,20,30,40,50}; myList〚3〛").unwrap(),
      "30"
    );
    assert_eq!(interpret("{{1,2,3},{4,5,6}}〚2, 3〛").unwrap(), "6");
    assert_eq!(interpret("{1,2,3,4,5}〚2;;4〛").unwrap(), "{2, 3, 4}");
  }
}

mod part_out_of_bounds {
  use super::*;

  #[test]
  fn part_returns_unevaluated_on_out_of_bounds() {
    // {1, 2, 3}[[5]] should return unevaluated Part expression
    let result = interpret("{1, 2, 3}[[5]]").unwrap();
    assert_eq!(result, "{1, 2, 3}[[5]]");
  }

  #[test]
  fn part_negative_index_out_of_bounds() {
    let result = interpret("{1, 2}[[-5]]").unwrap();
    assert_eq!(result, "{1, 2}[[-5]]");
  }
}

mod part_noninteger_spec {
  use super::*;
  use woxi::interpret_with_stdout;

  #[test]
  fn non_integer_real_errors() {
    // A non-integer Real cannot index — it must NOT silently truncate to 1.
    let r = interpret_with_stdout("Part[{1, 2, 3}, 1.5]").unwrap();
    assert_eq!(r.result, "{1, 2, 3}[[1.5]]");
    assert!(r.warnings[0].contains(
      "Part::pkspec1: The expression 1.5 cannot be used as a part specification."
    ));
  }

  #[test]
  fn integer_valued_real_works() {
    // An integer-valued Real (2.0) is accepted, like wolframscript.
    assert_eq!(interpret("Part[{10, 20, 30}, 2.0]").unwrap(), "20");
    assert_eq!(interpret("{a, b, c}[[-1.0]]").unwrap(), "c");
  }

  #[test]
  fn rational_spec_errors() {
    let r = interpret_with_stdout("{a, b, c}[[3/2]]").unwrap();
    assert_eq!(r.result, "{a, b, c}[[3/2]]");
    // The rational is typeset in 2D, as wolframscript does.
    assert_eq!(
      r.warnings[0],
      format!(
        "{0}3\nPart::pkspec1: The expression - cannot be used as a part \
         specification.\n{0}2",
        " ".repeat(30)
      )
    );
  }
}

mod part_all_unevaluated {
  use super::*;
  use woxi::interpret_with_stdout;

  fn input_form(code: &str) -> String {
    interpret(&format!("ToString[{code}, InputForm]")).unwrap()
  }

  #[test]
  fn all_of_an_atom_is_its_bare_head() {
    // `All` takes every part of an atom — none — and the remaining indices
    // have nothing to be mapped over, so the result is the bare head.
    assert_eq!(input_form("g[[All, 1]]"), "Symbol[]");
    assert_eq!(input_form("h[[All]]"), "Symbol[]");
    assert_eq!(input_form("5[[All, 1]]"), "Integer[]");
    assert_eq!(input_form("1.5[[All, 2]]"), "Real[]");
    assert_eq!(input_form("\"s\"[[All]]"), "String[]");
    assert_eq!(input_form("{1, 2}[[All, All]]"), "{Integer[], Integer[]}");
    assert_eq!(input_form("{a, {1}}[[All, All]]"), "{Symbol[], {1}}");
  }

  #[test]
  fn deferred_all_reads_the_later_value() {
    // Regression: the unevaluated Part used to drop `All`, storing
    // `f[[2, 2]]`, which is `{5, 6}` once `f` has a value.
    let r = interpret_with_stdout(
      "x = f[[All, 2, 2]]; f = {{1, {2, 3}}, {4, {5, 6}}}; ToString[x, InputForm]",
    )
    .unwrap();
    assert_eq!(r.result, "Symbol[]");
  }

  #[test]
  fn failing_mapped_index_keeps_whole_spec() {
    let r =
      interpret_with_stdout("ToString[{a, b}[[All, 1]], InputForm]").unwrap();
    assert_eq!(r.result, "{a, b}[[All,1]]");
    assert_eq!(
      r.warnings,
      vec![
        "Part::partd: Part specification {a, b}[[All,1]] is longer than depth of object."
      ]
    );
    assert_eq!(input_form("{{1, 2}, b}[[All, 1]]"), "{{1, 2}, b}[[All,1]]");
    assert_eq!(
      input_form("{a, {1}}[[All, 1, All]]"),
      "{a, {1}}[[All,1,All]]"
    );
    assert_eq!(
      input_form("(a -> {1, 2})[[All, 1]]"),
      "(a -> {1, 2})[[All,1]]"
    );
    let r =
      interpret_with_stdout("ToString[{{1, 2}, b}[[2 ;; 2, 1]], InputForm]")
        .unwrap();
    assert_eq!(r.result, "{{1, 2}, b}[[2 ;; 2,1]]");
    assert_eq!(
      r.warnings,
      vec![
        "Part::partd: Part specification {{1, 2}, b}[[2 ;; 2,1]] is longer than depth of object."
      ]
    );
    assert_eq!(input_form("{{1, 2}, b}[[{2}, 1]]"), "{{1, 2}, b}[[{2},1]]");
  }

  #[test]
  fn out_of_range_mapped_index_reports_partw_only() {
    let r =
      interpret_with_stdout("ToString[{{1, 2}, {3}}[[All, 2]], InputForm]")
        .unwrap();
    assert_eq!(r.result, "{{1, 2}, {3}}[[All,2]]");
    assert_eq!(
      r.warnings,
      vec!["Part::partw: Part 2 of {3} does not exist."]
    );
  }

  #[test]
  fn span_of_an_atom_is_part_take() {
    let r =
      interpret_with_stdout("ToString[h[[2 ;; 3, All]], InputForm]").unwrap();
    assert_eq!(r.result, "h[[2 ;; 3,All]]");
    assert_eq!(
      r.warnings,
      vec!["Part::take: Cannot take positions 2 through 3 in h."]
    );
    let r = interpret_with_stdout("ToString[h[[2 ;; 3]], InputForm]").unwrap();
    assert_eq!(r.result, "h[[2 ;; 3]]");
    assert_eq!(
      r.warnings,
      vec!["Part::take: Cannot take positions 2 through 3 in h."]
    );
    let r = interpret_with_stdout("ToString[5[[1 ;; 2]], InputForm]").unwrap();
    assert_eq!(r.result, "5[[1 ;; 2]]");
    assert_eq!(
      r.warnings,
      vec!["Part::take: Cannot take positions 1 through 2 in 5."]
    );
  }

  #[test]
  fn all_maps_over_any_compound() {
    assert_eq!(
      input_form("<|a -> {1, 2}, b -> {3, 4}|>[[All, 1]]"),
      "<|a -> 1, b -> 3|>"
    );
    assert_eq!(input_form("(x^2 + y^3)[[All, 1]]"), "x + y");
    assert_eq!(input_form("Hold[{1, 2}, {3, 4}][[All, 1]]"), "Hold[1, 3]");
    assert_eq!(
      input_form("y = k[[{1, 2}, 1]]; k = {{1, 2}, {3, 4}}; y"),
      "{1, 3}"
    );
  }

  #[test]
  fn piece_lifted_out_of_a_hold_is_evaluated() {
    assert_eq!(interpret("{Hold[1 + 1]}[[1, 1]]").unwrap(), "2");
    assert_eq!(interpret("{Hold[1 + 1]}[[All, 1]]").unwrap(), "{2}");
    assert_eq!(
      interpret("{Hold[1 + 1], Hold[2 + 2]}[[{1, 2}, 1]]").unwrap(),
      "{2, 4}"
    );
    assert_eq!(
      interpret("Hold[f[1 + 1]][[All, 1]]").unwrap(),
      "Hold[1 + 1]"
    );
  }
}

mod part_symbolic_spec {
  use super::*;
  use woxi::interpret_with_stdout;

  // A spec that can never address a part fails with Part::pkspec1 and the
  // Part stays unevaluated, whatever the object is.
  fn rejected(input: &str, echoed: &str, spec: &str) {
    let r = interpret_with_stdout(input).unwrap();
    assert_eq!(r.result, echoed);
    assert_eq!(
      r.warnings,
      vec![format!(
        "Part::pkspec1: The expression {spec} cannot be used as a part specification."
      )]
    );
  }

  #[test]
  fn symbols_and_expressions() {
    rejected("{1, 2, 3}[[x]]", "{1, 2, 3}[[x]]", "x");
    rejected("{1, 2, 3}[[1 + x]]", "{1, 2, 3}[[1 + x]]", "1 + x");
    rejected("Part[f[a, b], g[x]]", "f[a, b][[g[x]]]", "g[x]");
    rejected("{1, 2, 3}[[None]]", "{1, 2, 3}[[None]]", "None");
    rejected("{1, 2, 3}[[I]]", "{1, 2, 3}[[I]]", "I");
    rejected("<|a -> 1|>[[x]]", "<|a -> 1|>[[x]]", "x");
  }

  #[test]
  fn invalid_position_lists_fail_whole() {
    // Not a partially resolved {1, {1, 2, 3}[[x]]}.
    rejected("{1, 2, 3}[[{1, x}]]", "{1, 2, 3}[[{1, x}]]", "{1, x}");
    rejected("{1, 2, 3}[[{1, 2.5}]]", "{1, 2, 3}[[{1, 2.5}]]", "{1, 2.5}");
    rejected("{1, 2, 3}[[{{1, 2}}]]", "{1, 2, 3}[[{{1, 2}}]]", "{{1, 2}}");
    rejected("<|a -> 1|>[[{x}]]", "<|a -> 1|>[[{x}]]", "{x}");
  }

  #[test]
  fn checked_before_depth_at_any_level() {
    // The spec is rejected before the depth is looked at: no Part::partd.
    rejected("x[[1 + y]]", "x[[1 + y]]", "1 + y");
    rejected("5[[y]]", "5[[y]]", "y");
    rejected("{{1, 2}, {3, 4}}[[1, x]]", "{{1, 2}, {3, 4}}[[1,x]]", "x");
    rejected("{{1}}[[{1}, x]]", "{{1}}[[{1},x]]", "x");
    rejected("{1, 2}[[All, x]]", "{1, 2}[[All,x]]", "x");
  }

  #[test]
  fn sequence_indices_splice() {
    // A Sequence is not an invalid spec: Part splices it into its indices.
    assert_eq!(
      interpret(
        "m = {{1, 2}, {3, 4}}; \
         {m[[Sequence @@ {1, 2}]], m[[Sequence[]]], m[[2, Sequence[1]]]}"
      )
      .unwrap(),
      "{2, {{1, 2}, {3, 4}}, 3}"
    );
    // Regression: part assignments did not splice it and reported Set::noval.
    assert_eq!(
      interpret("m = {{1, 2}, {3, 4}}; m[[Sequence @@ {1, 2}]] *= -1; m")
        .unwrap(),
      "{{1, -2}, {3, 4}}"
    );
    assert_eq!(
      interpret("m = {{1, 2}, {3, 4}}; m[[Sequence @@ {2, 1}]] = 7; m")
        .unwrap(),
      "{{1, 2}, {7, 4}}"
    );
  }

  #[test]
  fn held_base_does_not_recurse() {
    // Regression: the unevaluated Part was re-evaluated because its base
    // holds its arguments, recursing until $RecursionLimit.
    rejected("Hold[a][[x]]", "Hold[a][[x]]", "x");
  }

  #[test]
  fn string_positions_on_a_list() {
    let r = interpret_with_stdout("{1, 2, 3}[[{\"a\"}]]").unwrap();
    assert_eq!(r.result, "{1, 2, 3}[[{a}]]");
    assert_eq!(
      r.warnings,
      vec!["Part::pspec1: Part specification {a} is not applicable."]
    );
    // Keys still address an association below a positional index.
    assert_eq!(
      interpret("{<|\"a\" -> 1|>}[[1, {\"a\"}]]").unwrap(),
      "<|a -> 1|>"
    );
  }
}

mod part_upto {
  use super::*;
  use woxi::interpret_with_stdout;

  // `UpTo[n]` is a *Take* specification, not a part specification.
  // wolframscript rejects every `expr[[UpTo[n]]]` with `Part::pkspec1` and
  // leaves the Part unevaluated, however well-formed the wrapper is.
  fn rejected(input: &str, echoed: &str, spec: &str) {
    let r = interpret_with_stdout(input).unwrap();
    assert_eq!(r.result, echoed);
    assert!(
      r.warnings.iter().any(|w| w.contains(&format!(
        "Part::pkspec1: The expression {spec} cannot be used as a part specification."
      ))),
      "warnings={:?}",
      r.warnings
    );
  }

  #[test]
  fn list_within_bound() {
    rejected(
      "{1, 2, 3, 4, 5}[[UpTo[3]]]",
      "{1, 2, 3, 4, 5}[[UpTo[3]]]",
      "UpTo[3]",
    );
  }

  #[test]
  fn list_past_length() {
    rejected(
      "{1, 2, 3, 4, 5}[[UpTo[10]]]",
      "{1, 2, 3, 4, 5}[[UpTo[10]]]",
      "UpTo[10]",
    );
  }

  #[test]
  fn zero_count() {
    rejected("{1, 2, 3}[[UpTo[0]]]", "{1, 2, 3}[[UpTo[0]]]", "UpTo[0]");
  }

  #[test]
  fn function_call() {
    rejected("f[a, b, c][[UpTo[2]]]", "f[a, b, c][[UpTo[2]]]", "UpTo[2]");
  }

  #[test]
  fn association() {
    rejected(
      r#"<|"a" -> 1, "b" -> 2, "c" -> 3|>[[UpTo[2]]]"#,
      "<|a -> 1, b -> 2, c -> 3|>[[UpTo[2]]]",
      "UpTo[2]",
    );
  }

  // As a Span endpoint, however, `UpTo[n]` is accepted and stands for
  // `Min[n, length]` (RepeatedMediantsLeadToIterativeBrackets)
  #[test]
  fn span_endpoint() {
    assert_eq!(
      interpret(
        "l = {a, b, c, d}; {l[[2 ;; UpTo[9]]], l[[1 ;; UpTo[3]]], l[[;; UpTo[2]]], {}[[1 ;; UpTo[3]]]}"
      )
      .unwrap(),
      "{{b, c, d}, {a, b, c}, {a, b}, {}}"
    );
    assert_eq!(
      interpret(
        "l = {a, b, c, d}; {l[[1 ;; UpTo[9] ;; 2]], l[[UpTo[2] ;; 3]], l[[-1 ;; UpTo[2] ;; -1]]}"
      )
      .unwrap(),
      "{{a, c}, {b, c}, {d, c, b}}"
    );
    assert_eq!(
      interpret(
        "{{{1, 2, 3}, {4, 5, 6}}[[1 ;; UpTo[5], 2 ;; UpTo[7]]], f[a, b, c][[2 ;; UpTo[5]]], <|1 -> a, 2 -> b|>[[1 ;; UpTo[4]]]}"
      )
      .unwrap(),
      "{{{2, 3}, {5, 6}}, f[b, c], <|1 -> a, 2 -> b|>}"
    );
  }

  // An open span end is reported as -1, as wolframscript writes it.
  #[test]
  fn open_span_end_in_message() {
    for input in ["{1, 2, 3}[[5 ;;]]", "{1, 2, 3}[[5 ;; All ;; 2]]"] {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(
        r.warnings,
        vec!["Part::take: Cannot take positions 5 through -1 in {1, 2, 3}."],
        "{input}"
      );
    }
  }

  #[test]
  fn span_endpoint_past_the_start() {
    let r = interpret_with_stdout("{a, b, c, d}[[3 ;; UpTo[1]]]").unwrap();
    assert_eq!(r.result, "{a, b, c, d}[[Span[3, UpTo[1]]]]");
    assert_eq!(
      r.warnings,
      vec!["Part::take: Cannot take positions 3 through 1 in {a, b, c, d}."]
    );
  }

  #[test]
  fn rule() {
    rejected("(a -> b)[[UpTo[1]]]", "(a -> b)[[UpTo[1]]]", "UpTo[1]");
  }

  #[test]
  fn infinity() {
    rejected(
      "{1, 2, 3}[[UpTo[Infinity]]]",
      "{1, 2, 3}[[UpTo[Infinity]]]",
      "UpTo[Infinity]",
    );
  }

  #[test]
  fn in_a_multi_index_spec() {
    rejected(
      "{{1, 2}, {3, 4}, {5, 6}}[[UpTo[2], 1]]",
      "{{1, 2}, {3, 4}, {5, 6}}[[UpTo[2],1]]",
      "UpTo[2]",
    );
  }

  #[test]
  fn negative_count() {
    rejected("{1, 2, 3}[[UpTo[-1]]]", "{1, 2, 3}[[UpTo[-1]]]", "UpTo[-1]");
  }

  // Take still accepts it — that is where the wrapper belongs.
  #[test]
  fn take_still_accepts_upto() {
    assert_eq!(interpret("Take[{1, 2, 3}, UpTo[2]]").unwrap(), "{1, 2}");
    assert_eq!(interpret("Take[{1, 2, 3}, UpTo[9]]").unwrap(), "{1, 2, 3}");
  }
}

mod take_out_of_bounds {
  use super::*;

  #[test]
  fn take_returns_unevaluated_on_out_of_bounds() {
    // Take[{1, 2, 3}, 5] should return unevaluated
    let result = interpret("Take[{1, 2, 3}, 5]").unwrap();
    assert_eq!(result, "Take[{1, 2, 3}, 5]");
  }

  #[test]
  fn take_negative_out_of_bounds() {
    let result = interpret("Take[{1, 2}, -5]").unwrap();
    assert_eq!(result, "Take[{1, 2}, -5]");
  }
}

mod take_multi_dim {
  use super::*;

  #[test]
  fn take_all() {
    assert_eq!(
      interpret("Take[{1, 2, 3, 4, 5}, All]").unwrap(),
      "{1, 2, 3, 4, 5}"
    );
  }

  #[test]
  fn take_all_column() {
    assert_eq!(
      interpret("Take[{{1, 3}, {5, 7}}, All, {1}]").unwrap(),
      "{{1}, {5}}"
    );
  }

  #[test]
  fn take_multi_dim_range() {
    assert_eq!(
      interpret("Take[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, 2, {1, 2}]").unwrap(),
      "{{1, 2}, {4, 5}}"
    );
  }

  #[test]
  fn take_first_n_rows_and_cols() {
    // With A = {{a,b,c},{d,e,f}}, Take[A, 2, 2] returns the first 2 rows
    // and first 2 columns.
    assert_eq!(
      interpret("Take[{{a, b, c}, {d, e, f}}, 2, 2]").unwrap(),
      "{{a, b}, {d, e}}"
    );
  }

  #[test]
  fn take_all_rows_single_column() {
    // `{2}` as the second argument selects exactly column 2 (wrapped in a
    // 1-element sublist), matching wolframscript.
    assert_eq!(
      interpret("Take[{{a, b, c}, {d, e, f}}, All, {2}]").unwrap(),
      "{{b}, {e}}"
    );
  }

  // The empty sequence spec `{}` is the empty range: Take takes nothing, Drop
  // drops nothing. Verified against wolframscript.
  #[test]
  fn empty_spec_take_and_drop() {
    assert_eq!(interpret("Take[{1, 2, 3, 4, 5}, {}]").unwrap(), "{}");
    assert_eq!(
      interpret("Drop[{1, 2, 3, 4, 5}, {}]").unwrap(),
      "{1, 2, 3, 4, 5}"
    );
    // Per dimension: Drop only the first column, keep every row.
    assert_eq!(
      interpret("Drop[{{1, 2, 3}, {4, 5, 6}}, {}, {1}]").unwrap(),
      "{{2, 3}, {5, 6}}"
    );
    // Drop only the first row, keep every column.
    assert_eq!(
      interpret("Drop[{{1, 2, 3}, {4, 5, 6}}, {1}, {}]").unwrap(),
      "{{4, 5, 6}}"
    );
  }

  #[test]
  fn take_up_to_within_length() {
    assert_eq!(
      interpret("Take[{1, 2, 3, 4, 5}, UpTo[3]]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn take_up_to_exceeds_length() {
    assert_eq!(interpret("Take[{1, 2, 3}, UpTo[10]]").unwrap(), "{1, 2, 3}");
  }

  #[test]
  fn take_up_to_exact_length() {
    assert_eq!(interpret("Take[{1, 2, 3}, UpTo[3]]").unwrap(), "{1, 2, 3}");
  }

  #[test]
  fn take_non_list_head() {
    assert_eq!(
      interpret("Take[f[a, b, c, d, e], 3]").unwrap(),
      "f[a, b, c]"
    );
  }

  #[test]
  fn take_non_list_head_negative() {
    assert_eq!(interpret("Take[f[a, b, c, d, e], -2]").unwrap(), "f[d, e]");
  }

  #[test]
  fn take_non_list_head_range() {
    assert_eq!(
      interpret("Take[f[a, b, c, d, e], {2, 4}]").unwrap(),
      "f[b, c, d]"
    );
  }

  #[test]
  fn drop_non_list_head() {
    assert_eq!(
      interpret("Drop[f[a, b, c, d, e], 2]").unwrap(),
      "f[c, d, e]"
    );
  }

  #[test]
  fn drop_non_list_head_negative() {
    assert_eq!(
      interpret("Drop[f[a, b, c, d, e], -2]").unwrap(),
      "f[a, b, c]"
    );
  }

  #[test]
  fn drop_up_to_more_than_length() {
    // Drop[list, UpTo[n]] drops at most n; capped at list length.
    assert_eq!(interpret("Drop[{a, b, c, d}, UpTo[6]]").unwrap(), "{}");
  }

  #[test]
  fn drop_up_to_partial() {
    assert_eq!(interpret("Drop[{a, b, c, d}, UpTo[2]]").unwrap(), "{c, d}");
  }

  #[test]
  fn drop_up_to_zero() {
    assert_eq!(
      interpret("Drop[{a, b, c, d}, UpTo[0]]").unwrap(),
      "{a, b, c, d}"
    );
  }
}

// Take / Drop with a Span (i;;j;;k) spec, equivalent to the {i, j, k} list
// form.
mod take_drop_span {
  use super::*;

  // An empty span may sit one past either end: `Take[list, {n + 1, -1}]`
  // on a list of n elements is `{}`, which is how a quicksort partition
  // asks for "everything after the last pivot". Regression: those raised
  // `Take::take` and stalled the "Quicksort versus Selection Sort"
  // Demonstration.
  #[test]
  fn take_empty_span_at_the_ends() {
    assert_eq!(interpret("Take[{1, 2, 3}, {4, -1}]").unwrap(), "{}");
    assert_eq!(interpret("Take[{1, 2, 3}, {1, 0}]").unwrap(), "{}");
    assert_eq!(interpret("Take[{1, 2, 3}, {4, 3}]").unwrap(), "{}");
    assert_eq!(interpret("Take[{1, 2, 3}, {2, 1}]").unwrap(), "{}");
    assert_eq!(interpret("Take[{1, 2, 3}, {1, -4}]").unwrap(), "{}");
    // A span further out, or reversed by more than one, is still an error.
    assert_eq!(
      interpret("Take[{1, 2, 3}, {5, -1}]").unwrap(),
      "Take[{1, 2, 3}, {5, -1}]"
    );
    assert_eq!(
      interpret("Take[{1, 2, 3}, {4, 0}]").unwrap(),
      "Take[{1, 2, 3}, {4, 0}]"
    );
    assert_eq!(
      interpret("Take[{1, 2, 3}, {-1, -3}]").unwrap(),
      "Take[{1, 2, 3}, {-1, -3}]"
    );
    // Ordinary spans are unchanged.
    assert_eq!(interpret("Take[{1, 2, 3}, {2, -1}]").unwrap(), "{2, 3}");
    assert_eq!(interpret("Take[{1, 2, 3}, {2, -2}]").unwrap(), "{2}");
  }

  // `Drop` mirrors it: an empty span drops nothing. Only a *negative*
  // endpoint counts from the end, so `{1, 0}` is the empty range.
  #[test]
  fn drop_empty_span_at_the_ends() {
    assert_eq!(interpret("Drop[{1, 2, 3}, {1, 0}]").unwrap(), "{1, 2, 3}");
    assert_eq!(interpret("Drop[{1, 2, 3}, {4, -1}]").unwrap(), "{1, 2, 3}");
    assert_eq!(interpret("Drop[{1, 2, 3}, {2, 1}]").unwrap(), "{1, 2, 3}");
    assert_eq!(
      interpret("Drop[{1, 2, 3}, {5, -1}]").unwrap(),
      "Drop[{1, 2, 3}, {5, -1}]"
    );
    assert_eq!(interpret("Drop[{1, 2, 3}, {2, -2}]").unwrap(), "{1, 3}");
    assert_eq!(interpret("Drop[{1, 2, 3}, {-3, -1}]").unwrap(), "{}");
  }

  #[test]
  fn take_span() {
    assert_eq!(
      interpret("Take[{1, 2, 3, 4, 5}, ;;3]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("Take[{1, 2, 3, 4, 5}, 2;;4]").unwrap(),
      "{2, 3, 4}"
    );
    assert_eq!(
      interpret("Take[{1, 2, 3, 4, 5}, 2;;]").unwrap(),
      "{2, 3, 4, 5}"
    );
    assert_eq!(
      interpret("Take[{1, 2, 3, 4, 5}, ;;-2]").unwrap(),
      "{1, 2, 3, 4}"
    );
  }

  #[test]
  fn take_span_with_step() {
    assert_eq!(
      interpret("Take[{1, 2, 3, 4, 5}, 1;;-1;;2]").unwrap(),
      "{1, 3, 5}"
    );
  }

  #[test]
  fn drop_span() {
    assert_eq!(
      interpret("Drop[{1, 2, 3, 4, 5}, ;;2]").unwrap(),
      "{3, 4, 5}"
    );
    assert_eq!(
      interpret("Drop[{1, 2, 3, 4, 5}, 2;;3]").unwrap(),
      "{1, 4, 5}"
    );
    assert_eq!(interpret("Drop[{1, 2, 3, 4, 5}, ;;-2]").unwrap(), "{5}");
  }

  // A non-Span invalid spec still errors and stays unevaluated.
  #[test]
  fn invalid_spec_unevaluated() {
    assert_eq!(
      interpret("Take[{1, 2, 3, 4, 5}, x]").unwrap(),
      "Take[{1, 2, 3, 4, 5}, x]"
    );
  }
}

mod constant_array {
  use super::*;

  #[test]
  fn simple_integer() {
    assert_eq!(interpret("ConstantArray[0, 3]").unwrap(), "{0, 0, 0}");
  }

  #[test]
  fn symbol() {
    assert_eq!(interpret("ConstantArray[x, 4]").unwrap(), "{x, x, x, x}");
  }

  #[test]
  fn nested_dimensions() {
    assert_eq!(
      interpret("ConstantArray[0, {2, 3}]").unwrap(),
      "{{0, 0, 0}, {0, 0, 0}}"
    );
  }

  #[test]
  fn zero_length() {
    assert_eq!(interpret("ConstantArray[1, 0]").unwrap(), "{}");
  }

  // An invalid dimension (negative, non-integer, or symbolic) leaves the call
  // unevaluated rather than raising an evaluation error.
  #[test]
  fn invalid_dimension_stays_unevaluated() {
    assert_eq!(
      interpret("ConstantArray[0, -1]").unwrap(),
      "ConstantArray[0, -1]"
    );
    assert_eq!(
      interpret("ConstantArray[0, 3.5]").unwrap(),
      "ConstantArray[0, 3.5]"
    );
    // A negative entry inside a dimension list is an invalid dimension.
    assert_eq!(
      interpret("ConstantArray[0, {-1, 2}]").unwrap(),
      "ConstantArray[0, {-1, 2}]"
    );
    // A concrete invalid dimension alongside a symbolic one still errors out.
    assert_eq!(
      interpret("ConstantArray[0, {x, -1}]").unwrap(),
      "ConstantArray[0, {x, -1}]"
    );
    assert_eq!(
      interpret("ConstantArray[0, {x, 3.5}]").unwrap(),
      "ConstantArray[0, {x, 3.5}]"
    );
  }

  // A concrete invalid dimension also emits the ilsmn message (not just an
  // unevaluated result), matching wolframscript.
  #[test]
  fn invalid_dimension_emits_ilsmn() {
    for input in [
      "ConstantArray[x, -1]",
      "ConstantArray[x, {2, -1}]",
      "ConstantArray[x, 2.5]",
    ] {
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, input, "result mismatch for {input}");
      assert!(
        r.warnings
          .iter()
          .any(|w| w.contains("ConstantArray::ilsmn")),
        "expected ilsmn message for {input}, got {:?}",
        r.warnings
      );
    }
  }

  // A symbolic dimension yields a SymbolicZerosArray/SymbolicOnesArray
  // placeholder, matching wolframscript.
  #[test]
  fn symbolic_dimension_yields_symbolic_array() {
    assert_eq!(
      interpret("ConstantArray[0, {x, 2}]").unwrap(),
      "SymbolicZerosArray[{x, 2}]"
    );
    // A scalar symbolic dimension is wrapped into a single-element list.
    assert_eq!(
      interpret("ConstantArray[0, x]").unwrap(),
      "SymbolicZerosArray[{x}]"
    );
    assert_eq!(
      interpret("ConstantArray[0, {x, y}]").unwrap(),
      "SymbolicZerosArray[{x, y}]"
    );
    // Element 1 gives a bare SymbolicOnesArray.
    assert_eq!(
      interpret("ConstantArray[1, {x, 2}]").unwrap(),
      "SymbolicOnesArray[{x, 2}]"
    );
    // Any other element multiplies SymbolicOnesArray.
    assert_eq!(
      interpret("ConstantArray[5, {x, 2}]").unwrap(),
      "5*SymbolicOnesArray[{x, 2}]"
    );
    assert_eq!(
      interpret("ConstantArray[a, {x, 2}]").unwrap(),
      "a*SymbolicOnesArray[{x, 2}]"
    );
  }

  // An empty dimension list yields the bare element.
  #[test]
  fn empty_dimension_list() {
    assert_eq!(interpret("ConstantArray[0, {}]").unwrap(), "0");
  }
}

mod unitize {
  use super::*;

  #[test]
  fn unitize_list() {
    assert_eq!(
      interpret("Unitize[{0, 1, -3, 0, 5}]").unwrap(),
      "{0, 1, 1, 0, 1}"
    );
  }

  #[test]
  fn unitize_zero() {
    assert_eq!(interpret("Unitize[0]").unwrap(), "0");
  }

  #[test]
  fn unitize_nonzero() {
    assert_eq!(interpret("Unitize[42]").unwrap(), "1");
  }

  #[test]
  fn unitize_within_tolerance_is_zero() {
    assert_eq!(interpret("Unitize[0.0001, 0.001]").unwrap(), "0");
  }

  #[test]
  fn unitize_outside_tolerance_is_one() {
    assert_eq!(interpret("Unitize[0.01, 0.001]").unwrap(), "1");
  }

  #[test]
  fn unitize_negative_within_tolerance() {
    assert_eq!(interpret("Unitize[-0.005, 0.01]").unwrap(), "0");
  }

  #[test]
  fn unitize_list_with_tolerance() {
    assert_eq!(
      interpret("Unitize[{-0.001, 0.005, 0.02}, 0.01]").unwrap(),
      "{0, 0, 1}"
    );
  }

  #[test]
  fn unitize_rational_tolerance() {
    // 1/100 < 1/10, so should be 0
    assert_eq!(interpret("Unitize[1/100, 1/10]").unwrap(), "0");
  }

  #[test]
  fn unitize_nonzero_constants() {
    // Numeric mathematical constants are all positive, hence non-zero.
    assert_eq!(interpret("Unitize[Pi]").unwrap(), "1");
    assert_eq!(interpret("Unitize[E]").unwrap(), "1");
    assert_eq!(interpret("Unitize[EulerGamma]").unwrap(), "1");
    assert_eq!(interpret("Unitize[GoldenRatio]").unwrap(), "1");
  }

  #[test]
  fn unitize_nonzero_algebraic() {
    // Algebraic / closed-form expressions that evaluate to a non-zero
    // real should also collapse to 1.
    assert_eq!(interpret("Unitize[Sqrt[2]]").unwrap(), "1");
    assert_eq!(interpret("Unitize[2 Pi]").unwrap(), "1");
    assert_eq!(interpret("Unitize[3/4]").unwrap(), "1");
    assert_eq!(interpret("Unitize[Log[2]]").unwrap(), "1");
  }

  #[test]
  fn unitize_symbolic_unchanged() {
    // Free symbols remain unevaluated.
    assert_eq!(interpret("Unitize[x]").unwrap(), "Unitize[x]");
  }
}

mod ramp {
  use super::*;

  #[test]
  fn ramp_list() {
    assert_eq!(
      interpret("Ramp[{-2, -1, 0, 1, 2}]").unwrap(),
      "{0, 0, 0, 1, 2}"
    );
  }

  #[test]
  fn ramp_negative() {
    assert_eq!(interpret("Ramp[-5]").unwrap(), "0");
  }

  #[test]
  fn ramp_positive() {
    assert_eq!(interpret("Ramp[3]").unwrap(), "3");
  }

  #[test]
  fn ramp_negative_real_returns_real_zero() {
    assert_eq!(interpret("Ramp[-0.1]").unwrap(), "0.");
  }

  #[test]
  fn ramp_positive_real() {
    assert_eq!(interpret("Ramp[3.2]").unwrap(), "3.2");
  }

  #[test]
  fn ramp_map_with_reals() {
    assert_eq!(
      interpret("Map[Ramp, {-5, 3.2, -0.1, 7}]").unwrap(),
      "{0, 3.2, 0., 7}"
    );
  }

  #[test]
  fn ramp_exact_rational() {
    // Rationals stay exact (were left unevaluated before).
    assert_eq!(interpret("Ramp[1/2]").unwrap(), "1/2");
    assert_eq!(interpret("Ramp[3/2]").unwrap(), "3/2");
    assert_eq!(interpret("Ramp[-1/2]").unwrap(), "0");
  }

  #[test]
  fn ramp_symbolic_constants() {
    // Real-valued symbolic numerics: kept when >= 0, else 0.
    assert_eq!(interpret("Ramp[Pi]").unwrap(), "Pi");
    assert_eq!(interpret("Ramp[-Pi]").unwrap(), "0");
    assert_eq!(interpret("Ramp[Sqrt[5]]").unwrap(), "Sqrt[5]");
  }

  #[test]
  fn ramp_symbolic_expression_sign() {
    // Sqrt[2] - 2 < 0 and E - 3 < 0, so both clamp to 0.
    assert_eq!(interpret("Ramp[Sqrt[2] - 2]").unwrap(), "0");
    assert_eq!(interpret("Ramp[E - 3]").unwrap(), "0");
  }

  #[test]
  fn ramp_nonnumeric_stays_unevaluated() {
    assert_eq!(interpret("Ramp[x]").unwrap(), "Ramp[x]");
  }

  #[test]
  fn ramp_mixed_list_kept_exact() {
    assert_eq!(interpret("Ramp[{Pi, -Pi, 1/2}]").unwrap(), "{Pi, 0, 1/2}");
  }
}

mod kronecker_delta {
  use super::*;

  #[test]
  fn equal() {
    assert_eq!(interpret("KroneckerDelta[1, 1]").unwrap(), "1");
  }

  #[test]
  fn unequal() {
    assert_eq!(interpret("KroneckerDelta[1, 2]").unwrap(), "0");
  }

  #[test]
  fn three_equal() {
    assert_eq!(interpret("KroneckerDelta[3, 3, 3]").unwrap(), "1");
  }

  #[test]
  fn three_unequal() {
    assert_eq!(interpret("KroneckerDelta[1, 2, 1]").unwrap(), "0");
  }

  #[test]
  fn no_args() {
    assert_eq!(interpret("KroneckerDelta[]").unwrap(), "1");
  }

  #[test]
  fn single_zero() {
    assert_eq!(interpret("KroneckerDelta[0]").unwrap(), "1");
  }

  #[test]
  fn single_nonzero() {
    assert_eq!(interpret("KroneckerDelta[3]").unwrap(), "0");
  }

  #[test]
  fn symbolic_single() {
    assert_eq!(interpret("KroneckerDelta[x]").unwrap(), "KroneckerDelta[x]");
  }

  #[test]
  fn symbolic_pair() {
    assert_eq!(
      interpret("KroneckerDelta[i, j]").unwrap(),
      "KroneckerDelta[i, j]"
    );
  }

  #[test]
  fn table_identity_matrix() {
    assert_eq!(
      interpret("Table[KroneckerDelta[i, j], {i, 3}, {j, 3}]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
  }
}

mod unit_step {
  use super::*;

  #[test]
  fn positive() {
    assert_eq!(interpret("UnitStep[1]").unwrap(), "1");
  }

  #[test]
  fn zero() {
    assert_eq!(interpret("UnitStep[0]").unwrap(), "1");
  }

  #[test]
  fn negative() {
    assert_eq!(interpret("UnitStep[-1]").unwrap(), "0");
  }

  #[test]
  fn list() {
    assert_eq!(interpret("UnitStep[{-1, 0, 1}]").unwrap(), "{0, 1, 1}");
  }

  #[test]
  fn multi_arg_all_positive() {
    assert_eq!(interpret("UnitStep[1, 2, 3]").unwrap(), "1");
  }

  #[test]
  fn multi_arg_with_negative() {
    assert_eq!(interpret("UnitStep[1, 2, -1]").unwrap(), "0");
  }

  #[test]
  fn multi_arg_all_zero() {
    assert_eq!(interpret("UnitStep[0, 0, 0]").unwrap(), "1");
  }

  #[test]
  fn list_mixed() {
    assert_eq!(
      interpret("UnitStep[{-3, -1, 0, 1, 3}]").unwrap(),
      "{0, 0, 1, 1, 1}"
    );
  }

  #[test]
  fn constant_positive() {
    assert_eq!(interpret("UnitStep[Pi]").unwrap(), "1");
    assert_eq!(interpret("UnitStep[E]").unwrap(), "1");
    assert_eq!(interpret("UnitStep[Infinity]").unwrap(), "1");
  }

  #[test]
  fn constant_negative() {
    assert_eq!(interpret("UnitStep[-Pi]").unwrap(), "0");
    assert_eq!(interpret("UnitStep[-E]").unwrap(), "0");
    assert_eq!(interpret("UnitStep[-Infinity]").unwrap(), "0");
  }

  #[test]
  fn rational_and_symbolic_expr() {
    // Rationals and real-valued symbolic expressions classify by sign.
    assert_eq!(interpret("UnitStep[1/2]").unwrap(), "1");
    assert_eq!(interpret("UnitStep[-1/2]").unwrap(), "0");
    assert_eq!(interpret("UnitStep[Sqrt[2] - 2]").unwrap(), "0");
  }

  #[test]
  fn multi_arg_drops_nonnegative_and_sorts() {
    // Arguments known to be >= 0 are dropped; symbolic ones are deduped/sorted.
    assert_eq!(interpret("UnitStep[1/2, x]").unwrap(), "UnitStep[x]");
    assert_eq!(interpret("UnitStep[b, a]").unwrap(), "UnitStep[a, b]");
    assert_eq!(interpret("UnitStep[x, y, 3]").unwrap(), "UnitStep[x, y]");
    assert_eq!(interpret("UnitStep[x, x]").unwrap(), "UnitStep[x]");
    assert_eq!(interpret("UnitStep[1/2, -1/2]").unwrap(), "0");
  }
}

mod heaviside_theta {
  use super::*;

  #[test]
  fn positive() {
    assert_eq!(interpret("HeavisideTheta[1]").unwrap(), "1");
    assert_eq!(interpret("HeavisideTheta[5]").unwrap(), "1");
  }

  #[test]
  fn negative() {
    assert_eq!(interpret("HeavisideTheta[-1]").unwrap(), "0");
    assert_eq!(interpret("HeavisideTheta[-5]").unwrap(), "0");
  }

  #[test]
  fn at_zero_stays_symbolic() {
    assert_eq!(interpret("HeavisideTheta[0]").unwrap(), "HeavisideTheta[0]");
  }

  #[test]
  fn multi_arg_all_positive() {
    assert_eq!(interpret("HeavisideTheta[1, 2]").unwrap(), "1");
  }

  #[test]
  fn multi_arg_with_negative() {
    assert_eq!(interpret("HeavisideTheta[1, -1]").unwrap(), "0");
  }

  #[test]
  fn multi_arg_with_zero() {
    assert_eq!(
      interpret("HeavisideTheta[1, 0]").unwrap(),
      "HeavisideTheta[0, 1]"
    );
  }

  #[test]
  fn symbolic() {
    assert_eq!(interpret("HeavisideTheta[x]").unwrap(), "HeavisideTheta[x]");
  }

  #[test]
  fn constant_positive() {
    assert_eq!(interpret("HeavisideTheta[Pi]").unwrap(), "1");
  }

  #[test]
  fn rational_and_symbolic_expr() {
    // Rationals: 1 for > 0, 0 for < 0.
    assert_eq!(interpret("HeavisideTheta[1/2]").unwrap(), "1");
    assert_eq!(interpret("HeavisideTheta[-1/2]").unwrap(), "0");
    // Real-valued symbolic expressions classify by sign.
    assert_eq!(interpret("HeavisideTheta[Sqrt[2] - 2]").unwrap(), "0");
    assert_eq!(interpret("HeavisideTheta[E - 3]").unwrap(), "0");
  }

  // HeavisideTheta is Listable: it threads element-wise over a list, leaving
  // the (undefined) value at 0 symbolic.
  #[test]
  fn threads_over_list() {
    assert_eq!(
      interpret("HeavisideTheta[{-1, 0, 1}]").unwrap(),
      "{0, HeavisideTheta[0], 1}"
    );
    assert_eq!(
      interpret("HeavisideTheta[{-1, 2, 3}]").unwrap(),
      "{0, 1, 1}"
    );
  }
}

mod step_impulse_threading {
  use super::*;

  // DiracDelta is Listable; the other unit/step functions thread the same way.
  #[test]
  fn dirac_delta() {
    assert_eq!(
      interpret("DiracDelta[{-1, 0, 2}]").unwrap(),
      "{0, DiracDelta[0], 0}"
    );
  }

  #[test]
  fn unit_box_and_pi() {
    assert_eq!(interpret("UnitBox[{0.3, 2}]").unwrap(), "{1, 0}");
    assert_eq!(interpret("HeavisidePi[{0.2, 2}]").unwrap(), "{1, 0}");
  }

  #[test]
  fn unit_triangle_and_lambda() {
    assert_eq!(interpret("UnitTriangle[{0.3, 2}]").unwrap(), "{0.7, 0}");
    assert_eq!(interpret("HeavisideLambda[{0.3, 2}]").unwrap(), "{0.7, 0}");
  }

  // DiscreteDelta is not Listable in wolframscript, so it stays unevaluated.
  #[test]
  fn discrete_delta_does_not_thread() {
    assert_eq!(
      interpret("DiscreteDelta[{0, 1}]").unwrap(),
      "DiscreteDelta[{0, 1}]"
    );
  }
}

mod dirac_delta {
  use super::*;

  #[test]
  fn nonzero_is_zero() {
    assert_eq!(interpret("DiracDelta[1]").unwrap(), "0");
    assert_eq!(interpret("DiracDelta[-1]").unwrap(), "0");
    assert_eq!(interpret("DiracDelta[5]").unwrap(), "0");
  }

  #[test]
  fn at_zero_stays_symbolic() {
    assert_eq!(interpret("DiracDelta[0]").unwrap(), "DiracDelta[0]");
  }

  #[test]
  fn symbolic() {
    assert_eq!(interpret("DiracDelta[x]").unwrap(), "DiracDelta[x]");
  }

  #[test]
  fn constant_is_zero() {
    assert_eq!(interpret("DiracDelta[Pi]").unwrap(), "0");
  }

  // Scaling law DiracDelta[c g] = DiracDelta[g] / Abs[c] for a nonzero real
  // constant factor c. Regression: the constant factor used to stay inside.
  #[test]
  fn integer_scale() {
    assert_eq!(interpret("DiracDelta[2 x]").unwrap(), "DiracDelta[x]/2");
    assert_eq!(interpret("DiracDelta[-3 x]").unwrap(), "DiracDelta[x]/3");
  }

  #[test]
  fn rational_scale() {
    assert_eq!(interpret("DiracDelta[x/2]").unwrap(), "2*DiracDelta[x]");
  }

  #[test]
  fn constant_coefficient_scale() {
    assert_eq!(interpret("DiracDelta[Pi x]").unwrap(), "DiracDelta[x]/Pi");
    assert_eq!(
      interpret("DiracDelta[2 Pi x]").unwrap(),
      "DiracDelta[x]/(2*Pi)"
    );
  }

  // Sign is normalized (Abs[-1] = 1), so DiracDelta[-x] = DiracDelta[x].
  #[test]
  fn sign_normalized() {
    assert_eq!(interpret("DiracDelta[-x]").unwrap(), "DiracDelta[x]");
  }

  // A sum's numeric content is factored out first: 2 x - 4 = 2 (x - 2).
  #[test]
  fn sum_content_scale() {
    assert_eq!(
      interpret("DiracDelta[2 x - 4]").unwrap(),
      "DiracDelta[-2 + x]/2"
    );
  }

  // A coprime sum has content 1 and is left unchanged.
  #[test]
  fn coprime_sum_unchanged() {
    assert_eq!(
      interpret("DiracDelta[2 x + 1]").unwrap(),
      "DiracDelta[1 + 2*x]"
    );
  }

  // A symbolic coefficient is not a constant, so no scaling occurs.
  #[test]
  fn symbolic_coefficient_unchanged() {
    assert_eq!(interpret("DiracDelta[a x]").unwrap(), "DiracDelta[a*x]");
  }

  // Multivariate monomial: only the numeric factor is pulled out.
  #[test]
  fn multivariate_monomial() {
    assert_eq!(interpret("DiracDelta[2 x y]").unwrap(), "DiracDelta[x*y]/2");
  }
}

mod nest_while_list {
  use super::*;

  #[test]
  fn basic_increment() {
    assert_eq!(
      interpret("NestWhileList[# + 1 &, 0, # < 5 &]").unwrap(),
      "{0, 1, 2, 3, 4, 5}"
    );
  }

  #[test]
  fn halving() {
    assert_eq!(
      interpret("NestWhileList[# / 2 &, 64, EvenQ]").unwrap(),
      "{64, 32, 16, 8, 4, 2, 1}"
    );
  }

  // A symbolic, never-satisfied test (UnsameQ) with an explicit iteration cap
  // builds a deeply nested history. Regression: comparing the steps used to
  // crash the process with a stack overflow (and was pathologically slow from
  // re-evaluating already-evaluated deep arguments inside UnsameQ).
  #[test]
  fn symbolic_capped_deep_history() {
    assert_eq!(
      interpret("Length[NestWhileList[f, x, UnsameQ, 2, 300]]").unwrap(),
      "301"
    );
  }

  #[test]
  fn collatz_sequence() {
    assert_eq!(
      interpret("NestWhileList[If[EvenQ[#], #/2, 3 # + 1] &, 27, # > 1 &]")
        .unwrap(),
      "{27, 82, 41, 124, 62, 31, 94, 47, 142, 71, 214, 107, 322, 161, 484, 242, 121, 364, 182, 91, 274, 137, 412, 206, 103, 310, 155, 466, 233, 700, 350, 175, 526, 263, 790, 395, 1186, 593, 1780, 890, 445, 1336, 668, 334, 167, 502, 251, 754, 377, 1132, 566, 283, 850, 425, 1276, 638, 319, 958, 479, 1438, 719, 2158, 1079, 3238, 1619, 4858, 2429, 7288, 3644, 1822, 911, 2734, 1367, 4102, 2051, 6154, 3077, 9232, 4616, 2308, 1154, 577, 1732, 866, 433, 1300, 650, 325, 976, 488, 244, 122, 61, 184, 92, 46, 23, 70, 35, 106, 53, 160, 80, 40, 20, 10, 5, 16, 8, 4, 2, 1}"
    );
  }

  #[test]
  fn collatz_short() {
    assert_eq!(
      interpret("NestWhileList[If[EvenQ[#], #/2, 3 # + 1] &, 6, # > 1 &]")
        .unwrap(),
      "{6, 3, 10, 5, 16, 8, 4, 2, 1}"
    );
  }

  #[test]
  fn with_max_iterations_cap() {
    // NestWhile[f, x, test, m, max] — max caps the number of iterations.
    assert_eq!(
      interpret("NestWhile[#/2 &, 1024, # > 1 &, 1, 5]").unwrap(),
      "32"
    );
  }

  #[test]
  fn list_form_with_max_iterations_cap() {
    assert_eq!(
      interpret("NestWhileList[#/2 &, 1024, # > 1 &, 1, 5]").unwrap(),
      "{1024, 512, 256, 128, 64, 32}"
    );
  }

  #[test]
  fn four_arg_form_with_default_m() {
    // NestWhile[f, x, test, 1] behaves like the 3-arg form.
    assert_eq!(interpret("NestWhile[#/2 &, 16, # > 1 &, 1]").unwrap(), "1");
  }

  #[test]
  fn six_arg_extra_iterations_after_test_fails() {
    // NestWhile[f, x, test, m, max, n] with n > 0 applies f an additional
    // n times after the test stops being True.
    // 1 -> 2 -> 3 -> 4 -> 5 (test fails), then +2 more: 6, 7
    assert_eq!(
      interpret("NestWhile[# + 1 &, 1, # < 5 &, 1, Infinity, 2]").unwrap(),
      "7"
    );
  }

  #[test]
  fn six_arg_negative_n_returns_earlier_value() {
    // NestWhile[..., n] with n < 0 returns the result n iterations *before*
    // the test stopped being True.
    // 1024 -> 512 -> ... -> 2 -> 1 (test fails); n = -1 -> 2.
    assert_eq!(
      interpret(
        "NestWhile[#/2 &, 1024, IntegerQ[#] && # > 1 &, 1, Infinity, -1]"
      )
      .unwrap(),
      "2"
    );
  }

  #[test]
  fn six_arg_zero_n_is_identity() {
    // n = 0 is the same as the 5-arg form.
    assert_eq!(
      interpret("NestWhile[# + 1 &, 1, # < 5 &, 1, Infinity, 0]").unwrap(),
      "5"
    );
  }

  #[test]
  fn list_form_six_arg_extra_iterations() {
    // NestWhileList with n > 0 extends the list by n extra iterations
    // beyond the value at which the test failed.
    assert_eq!(
      interpret("NestWhileList[# + 1 &, 1, # < 5 &, 1, Infinity, 2]").unwrap(),
      "{1, 2, 3, 4, 5, 6, 7}"
    );
  }

  #[test]
  fn list_form_six_arg_negative_n_truncates() {
    // NestWhileList with n < 0 drops the trailing |n| values.
    assert_eq!(
      interpret(
        "NestWhileList[#/2 &, 1024, IntegerQ[#] && # > 1 &, 1, Infinity, -1]"
      )
      .unwrap(),
      "{1024, 512, 256, 128, 64, 32, 16, 8, 4, 2}"
    );
  }
}

mod reap_sow {
  use super::*;

  #[test]
  fn reap_sow_basic() {
    assert_eq!(
      interpret("Reap[Sow[1]; Sow[2]; 42]").unwrap(),
      "{42, {{1, 2}}}"
    );
  }

  #[test]
  fn reap_without_sow() {
    assert_eq!(interpret("Reap[42]").unwrap(), "{42, {}}");
  }

  #[test]
  fn sow_returns_value() {
    assert_eq!(interpret("Sow[7]").unwrap(), "7");
  }

  #[test]
  fn sow_with_tag() {
    assert_eq!(
      interpret(r#"Reap[Sow[1, "a"]; Sow[2, "b"]; Sow[3, "a"]]"#).unwrap(),
      "{3, {{1, 3}, {2}}}"
    );
  }

  #[test]
  fn reap_with_single_tag_pattern() {
    assert_eq!(
      interpret(r#"Reap[Sow[1, "a"]; Sow[2, "b"]; Sow[3, "a"], "a"]"#).unwrap(),
      "{3, {{1, 3}}}"
    );
  }

  #[test]
  fn reap_with_tag_list() {
    assert_eq!(
      interpret(r#"Reap[Sow[1, "a"]; Sow[2, "b"]; Sow[3, "a"], {"a", "b"}]"#)
        .unwrap(),
      "{3, {{{1, 3}}, {{2}}}}"
    );
  }

  #[test]
  fn reap_tagged_with_do_loop() {
    assert_eq!(
        interpret(r#"Reap[Do[If[EvenQ[i], Sow[i, "even"], Sow[i, "odd"]], {i, 6}], {"even", "odd"}]"#).unwrap(),
        "{Null, {{{2, 4, 6}}, {{1, 3, 5}}}}"
      );
  }

  #[test]
  fn reap_mixed_tagged_untagged() {
    assert_eq!(
      interpret(r#"Reap[Sow[1]; Sow[2, "a"]; Sow[3]]"#).unwrap(),
      "{3, {{1, 3}, {2}}}"
    );
  }

  #[test]
  fn reap_with_none_tag() {
    assert_eq!(
      interpret("Reap[Sow[1]; Sow[2]; Sow[3], None]").unwrap(),
      "{3, {{1, 2, 3}}}"
    );
  }

  #[test]
  fn reap_tag_list_with_no_matches() {
    assert_eq!(
      interpret(r#"Reap[Sow[1, "a"], {"b"}]"#).unwrap(),
      "{1, {{}}}"
    );
  }

  // Sow[val, {tag1, tag2, ...}] sows val once per tag.
  #[test]
  fn sow_with_tag_list_emits_one_entry_per_tag() {
    assert_eq!(
      interpret("Reap[Sow[1, {a, b, a}]]").unwrap(),
      "{1, {{1, 1}, {1}}}"
    );
  }

  // Reap[expr, patt, f] applies f[tag, {vals}] to each unique matched tag.
  #[test]
  fn reap_three_arg_applies_wrapper_function() {
    assert_eq!(
      interpret("Reap[Sow[Null, {a, a, b, d, c, a}], _, # &][[2]]").unwrap(),
      "{a, b, d, c}"
    );
  }

  #[test]
  fn reap_three_arg_with_pattern_list() {
    assert_eq!(
      interpret(
        "Reap[Sow[2, {x, x, x}]; Sow[3, x]; Sow[4, y]; Sow[4, 1], \
         {_Symbol, _Integer, x}, f]"
      )
      .unwrap(),
      "{4, {{f[x, {2, 2, 2, 3}], f[y, {4}]}, {f[1, {4}]}, \
       {f[x, {2, 2, 2, 3}]}}}"
    );
  }

  // Sows whose tag does not match the inner Reap's pattern must bubble up
  // to the enclosing Reap scope. Here `Sow[b, 1]` has Integer tag `1`
  // which does not match `_Symbol`, so it propagates and is collected by
  // the outer `Reap[..., _, f]` as `f[1, {b}]`.
  #[test]
  fn nested_reap_propagates_unmatched_sows() {
    assert_eq!(
      interpret(
        "Reap[Reap[Sow[a, x]; Sow[b, 1], _Symbol, Print[\"Inner: \", #1]&];, _, f]"
      )
      .unwrap(),
      "{Null, {f[1, {b}]}}"
    );
  }
}

mod ordered_q {
  use super::*;

  #[test]
  fn ordered_sorted() {
    assert_eq!(interpret("OrderedQ[{1, 2, 3}]").unwrap(), "True");
  }

  #[test]
  fn ordered_unsorted() {
    assert_eq!(interpret("OrderedQ[{3, 1, 2}]").unwrap(), "False");
  }

  #[test]
  fn ordered_equal() {
    assert_eq!(interpret("OrderedQ[{1, 1, 2}]").unwrap(), "True");
  }

  #[test]
  fn ordered_strings() {
    assert_eq!(
      interpret("OrderedQ[{\"a\", \"b\", \"c\"}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn ordered_empty() {
    assert_eq!(interpret("OrderedQ[{}]").unwrap(), "True");
  }

  // OrderedQ[list, p] tests each consecutive pair with p; it is True unless
  // some p[e_i, e_{i+1}] evaluates to False (a symbolic result counts as
  // ordered).
  #[test]
  fn ordered_with_comparator() {
    assert_eq!(interpret("OrderedQ[{3, 2, 1}, Greater]").unwrap(), "True");
    assert_eq!(interpret("OrderedQ[{1, 2, 3}, Greater]").unwrap(), "False");
    assert_eq!(interpret("OrderedQ[{1, 2, 3}, Less]").unwrap(), "True");
    assert_eq!(interpret("OrderedQ[{1, 1, 2}, LessEqual]").unwrap(), "True");
    assert_eq!(interpret("OrderedQ[{2, 2}, Less]").unwrap(), "False");
    // A symbolic comparison result is treated as ordered.
    assert_eq!(interpret("OrderedQ[{a, b}, Greater]").unwrap(), "True");
    // Only consecutive pairs are checked.
    assert_eq!(
      interpret("OrderedQ[{1, 2, 3}, (#2 - #1 == 1 &)]").unwrap(),
      "True"
    );
    // Single-element and empty lists are vacuously ordered.
    assert_eq!(interpret("OrderedQ[{5}, Greater]").unwrap(), "True");
    assert_eq!(interpret("OrderedQ[{}, Greater]").unwrap(), "True");
  }
}

mod random_real {
  use super::*;

  #[test]
  fn non_real_endpoints_are_reported() {
    clear_state();
    assert_eq!(
      interpret("RandomReal[{0, x}]").unwrap(),
      "RandomReal[{0, x}]"
    );
    assert!(woxi::get_captured_warnings().iter().any(|w| w
      == "RandomReal::unifr: The endpoints specified by {0, x} for the \
          endpoints of the uniform distribution range are not real valued."));
    assert_eq!(
      interpret("RandomReal[{x, 1}, 3]").unwrap(),
      "RandomReal[{x, 1}, 3]"
    );
  }

  #[test]
  fn no_args() {
    let result: f64 = interpret("RandomReal[]").unwrap().parse().unwrap();
    assert!((0.0..1.0).contains(&result));
  }

  /// `RandomReal` takes options after its range and dimensions —
  /// `WorkingPrecision` above all — where `RandomInteger` does not
  /// (wolframscript reports `RandomInteger::argb` for a third argument).
  #[test]
  fn options_after_the_dimensions() {
    assert_eq!(
      interpret("Length[RandomReal[{0, 1}, 4, WorkingPrecision -> 20]]")
        .unwrap(),
      "4"
    );
    assert_eq!(
      interpret(
        "Dimensions[RandomReal[{0, 1}, {2, 3}, \
         WorkingPrecision -> MachinePrecision]]"
      )
      .unwrap(),
      "{2, 3}"
    );
    assert_eq!(
      interpret("Head[RandomReal[1, WorkingPrecision -> MachinePrecision]]")
        .unwrap(),
      "Real"
    );
  }

  /// Any numeric bound, not only a literal: a distribution written by hand
  /// draws its angle from `RandomReal[2 Pi, n]`.
  #[test]
  fn a_symbolic_numeric_bound() {
    assert_eq!(interpret("Head[RandomReal[2 Pi]]").unwrap(), "Real");
    assert_eq!(interpret("Length[RandomReal[2 Pi, 3]]").unwrap(), "3");
    assert_eq!(interpret("Length[RandomReal[{0, Pi}, 3]]").unwrap(), "3");
    assert_eq!(interpret("Head[RandomReal[Sqrt[2]]]").unwrap(), "Real");
    assert_eq!(
      interpret("AllTrue[RandomReal[2 Pi, 50], 0 <= # <= 2 Pi &]").unwrap(),
      "True"
    );
  }

  /// A distribution of the caller's own: Wolfram draws from anything that
  /// defines `Random`DistributionVector[dist, n, precision]`, which is how
  /// a Demonstration adds a distribution without touching the built-in
  /// list. `RandomReal[dist]` is one draw, so a distribution over points
  /// gives a point.
  #[test]
  fn a_distribution_defined_by_the_caller() {
    let setup = "Disk2D /: Random`DistributionVector[Disk2D[(r_)?Positive], \
       n_Integer, (p_)?Positive] := \
       r Sqrt[RandomReal[1, n, WorkingPrecision -> p]] \
       Transpose[({Cos[#1], Sin[#1]} &)[\
         RandomReal[2 Pi, n, WorkingPrecision -> p]]]; ";
    assert_eq!(
      interpret(&format!("{setup} Dimensions[RandomReal[Disk2D[1], 5]]"))
        .unwrap(),
      "{5, 2}"
    );
    assert_eq!(
      interpret(&format!("{setup} Length[RandomReal[Disk2D[1]]]")).unwrap(),
      "2",
      "a single draw is one point, not a list of one"
    );
    assert_eq!(
      interpret(&format!(
        "{setup} AllTrue[RandomReal[Disk2D[1], 30], Norm[#] <= 1 &]"
      ))
      .unwrap(),
      "True"
    );
    // A one-dimensional one gives plain numbers.
    let scalar = "Shifted /: Random`DistributionVector[Shifted[a_, b_], \
       n_Integer, p_?Positive] := RandomReal[{a, b}, n] + 100; ";
    assert_eq!(
      interpret(&format!(
        "{scalar} AllTrue[RandomReal[Shifted[0, 1], 20], 100 <= # <= 101 &]"
      ))
      .unwrap(),
      "True"
    );
  }

  // Regression: `RandomReal[UniformDistribution[{a, b}], n]` used to fail
  // with "invalid range". A distribution argument samples from it, the
  // way `RandomVariate` (and `RandomInteger` for the discrete ones) does.
  #[test]
  fn distribution_sampling() {
    assert_eq!(
      interpret("Length[RandomReal[UniformDistribution[{-2, 3}], 50]]")
        .unwrap(),
      "50"
    );
    assert_eq!(
      interpret(
        "AllTrue[RandomReal[UniformDistribution[{-2, 3}], 200], \
         -2 <= # <= 3 &]"
      )
      .unwrap(),
      "True"
    );
    // A single draw is one real, not a list.
    assert_eq!(
      interpret("Head[RandomReal[UniformDistribution[{-2, 3}]]]").unwrap(),
      "Real"
    );
    // Any distribution `RandomVariate` knows, including array dimensions.
    assert_eq!(
      interpret("Dimensions[RandomReal[NormalDistribution[0, 1], {2, 3}]]")
        .unwrap(),
      "{2, 3}"
    );
  }

  #[test]
  fn with_max() {
    let result: f64 = interpret("RandomReal[5]").unwrap().parse().unwrap();
    assert!((0.0..5.0).contains(&result));
  }

  #[test]
  fn with_range() {
    let result: f64 = interpret("RandomReal[{2, 5}]").unwrap().parse().unwrap();
    assert!((2.0..5.0).contains(&result));
  }

  #[test]
  fn list_with_max() {
    assert_eq!(interpret("Length[RandomReal[1, 10]]").unwrap(), "10");
  }

  #[test]
  fn list_with_range() {
    assert_eq!(interpret("Length[RandomReal[{0, 1}, 50]]").unwrap(), "50");
  }

  #[test]
  fn list_values_in_range() {
    // All values should be between 3 and 7
    assert_eq!(
      interpret("AllTrue[RandomReal[{3, 7}, 100], (# >= 3 && # < 7) &]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn list_form_single_dim() {
    // RandomReal[max, {n}] should work like RandomReal[max, n]
    assert_eq!(interpret("Length[RandomReal[1, {10}]]").unwrap(), "10");
    assert_eq!(interpret("Length[RandomReal[{0, 1}, {50}]]").unwrap(), "50");
  }

  #[test]
  fn list_form_multi_dim() {
    // RandomReal[max, {n, m}] should produce an n x m matrix
    assert_eq!(
      interpret("Dimensions[RandomReal[1, {3, 4}]]").unwrap(),
      "{3, 4}"
    );
  }

  #[test]
  fn mean_of_random_reals() {
    // Mean of RandomReal[1, 1000] should be a real number
    let result: f64 = interpret("Mean[RandomReal[1, 1000]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!(result > 0.0 && result < 1.0);
  }
}

mod legacy_random {
  use super::*;

  #[test]
  fn no_args_is_real() {
    let s = interpret("Random[]").unwrap();
    let v: f64 = s.parse().unwrap();
    assert!((0.0..1.0).contains(&v));
  }

  #[test]
  fn integer_with_range() {
    // Random[Integer, {1, 100}] → integer in [1, 100]
    let s = interpret("Random[Integer, {1, 100}]").unwrap();
    let v: i128 = s.parse().unwrap();
    assert!((1..=100).contains(&v));
  }

  #[test]
  fn real_with_max() {
    let s = interpret("Random[Real, 10]").unwrap();
    let v: f64 = s.parse().unwrap();
    assert!((0.0..10.0).contains(&v));
  }

  #[test]
  fn complex_head() {
    assert_eq!(interpret("Head[Random[Complex]]").unwrap(), "Complex");
  }

  #[test]
  fn distribution_is_a_variate() {
    // Random[dist] is the legacy form of RandomVariate[dist].
    assert_eq!(
      interpret("Head[Random[NormalDistribution[2, 1/2]]]").unwrap(),
      "Real"
    );
    assert_eq!(
      interpret("IntegerQ[Random[PoissonDistribution[3]]]").unwrap(),
      "True"
    );
    let s = interpret("Random[UniformDistribution[{5, 6}]]").unwrap();
    let v: f64 = s.parse().unwrap();
    assert!((5.0..6.0).contains(&v));
  }

  #[test]
  fn distribution_matches_random_variate() {
    assert_eq!(
      interpret(
        "SeedRandom[7]; a = Random[ExponentialDistribution[2]]; \
         SeedRandom[7]; a == RandomVariate[ExponentialDistribution[2]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn distribution_with_symbolic_parameter_stays() {
    assert_eq!(
      interpret("Random[NormalDistribution[a, 1]]").unwrap(),
      "Random[NormalDistribution[a, 1]]"
    );
  }

  #[test]
  fn distribution_variates_feed_voronoi_diagram() {
    // Points drawn with Random[dist] are numeric, so the legacy
    // ComputationalGeometry functions accept them.
    assert_eq!(
      interpret(
        "Get[\"ComputationalGeometry`\"]; SeedRandom[3]; \
         pts = Table[{Random[NormalDistribution[0, 1]], \
         Random[NormalDistribution[1, 1/2]]}, {8}]; \
         Length[Last[ComputationalGeometry`VoronoiDiagram[pts]]]"
      )
      .unwrap(),
      "8"
    );
  }
}

mod random_complex {
  use super::*;

  #[test]
  fn no_args_is_complex() {
    // RandomComplex[] should be a complex number a + b*I with a, b in [0, 1)
    let s = interpret("RandomComplex[]").unwrap();
    assert!(s.contains('I'));
  }

  #[test]
  fn head_is_complex() {
    assert_eq!(interpret("Head[RandomComplex[]]").unwrap(), "Complex");
  }

  #[test]
  fn list_length() {
    assert_eq!(interpret("Length[RandomComplex[1+I, 5]]").unwrap(), "5");
  }

  #[test]
  fn matrix_dimensions() {
    assert_eq!(
      interpret("Dimensions[RandomComplex[{1+I, 2+2I}, {2, 2}]]").unwrap(),
      "{2, 2}"
    );
  }

  #[test]
  fn real_range_is_respected() {
    // With an all-real range RandomComplex[{0, 3}, 5] imaginary parts should be 0
    assert_eq!(
      interpret("AllTrue[RandomComplex[{0, 3}, 20], Im[#] == 0 &]").unwrap(),
      "True"
    );
  }

  // A reversed corner range {2 + 2 I, 0} is ordered per component rather than
  // panicking on an empty sampling range.
  #[test]
  fn reversed_corner_range_is_ordered() {
    assert_eq!(
      interpret(
        "AllTrue[RandomComplex[{2 + 2 I, 0}, 50], \
         0 <= Re[#] <= 2 && 0 <= Im[#] <= 2 &]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod random_date {
  use super::*;

  #[test]
  fn no_args_is_date_object() {
    // RandomDate[] returns a DateObject with structure
    //   DateObject[{y, m, d, h, mi, s}, "Instant", "Gregorian", offset].
    assert_eq!(interpret("Head[RandomDate[]]").unwrap(), "DateObject");
  }

  #[test]
  fn no_args_in_current_year() {
    // The chosen year is the system's current year — the first entry of the
    // DateObject's date list equals `Now`'s year.
    assert_eq!(
      interpret("RandomDate[][[1, 1]] == Now[[1, 1]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn n_arg_returns_list_of_n() {
    assert_eq!(interpret("Length[RandomDate[5]]").unwrap(), "5");
  }

  #[test]
  fn n_arg_all_date_objects() {
    assert_eq!(
      interpret("AllTrue[RandomDate[10], Head[#] == DateObject &]").unwrap(),
      "True"
    );
  }

  #[test]
  fn n_zero_returns_empty_list() {
    assert_eq!(interpret("RandomDate[0]").unwrap(), "{}");
  }
}

mod random_time {
  use super::*;

  #[test]
  fn no_args_is_time_object() {
    // RandomTime[] returns a TimeObject with structure
    //   TimeObject[{h, m, s}, Instant].
    assert_eq!(interpret("Head[RandomTime[]]").unwrap(), "TimeObject");
  }

  #[test]
  fn no_args_has_instant_granularity() {
    assert_eq!(interpret("RandomTime[][[2]]").unwrap(), "Instant");
  }

  #[test]
  fn no_args_components_in_valid_ranges() {
    // Hours in [0, 24), minutes in [0, 60), seconds in [0, 60).
    assert_eq!(
      interpret(
        "AllTrue[Table[RandomTime[][[1]], 20], \
         0 <= #[[1]] < 24 && 0 <= #[[2]] < 60 && 0 <= #[[3]] < 60 &]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn n_arg_returns_list_of_n() {
    assert_eq!(interpret("Length[RandomTime[5]]").unwrap(), "5");
  }

  #[test]
  fn n_arg_all_time_objects() {
    assert_eq!(
      interpret("AllTrue[RandomTime[10], Head[#] == TimeObject &]").unwrap(),
      "True"
    );
  }

  #[test]
  fn n_zero_returns_empty_list() {
    assert_eq!(interpret("RandomTime[0]").unwrap(), "{}");
  }

  #[test]
  fn quantity_span_stays_near_now() {
    // RandomTime[Quantity[q, unit]] gives an instant within q of the current
    // time. Compare against Now's time of day with a wrap-tolerant check.
    assert_eq!(
      interpret(
        "now = Now[[1, 4]]*3600 + Now[[1, 5]]*60 + Now[[1, 6]]; \
         t = RandomTime[Quantity[3, \"Hours\"]][[1]]; \
         secs = t[[1]]*3600 + t[[2]]*60 + t[[3]]; \
         diff = Mod[secs - now, 86400]; 0 <= diff <= 3*3600 + 5"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn negative_quantity_span_is_before_now() {
    assert_eq!(
      interpret(
        "now = Now[[1, 4]]*3600 + Now[[1, 5]]*60 + Now[[1, 6]]; \
         t = RandomTime[Quantity[-2, \"Minutes\"]][[1]]; \
         secs = t[[1]]*3600 + t[[2]]*60 + t[[3]]; \
         diff = Mod[now - secs, 86400]; 0 <= diff <= 2*60 + 5"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn time_object_range_covers_end_span() {
    // The range covers the end TimeObject's full granularity span, so hours
    // run over [6, 16) here (like wolframscript).
    assert_eq!(
      interpret(
        "AllTrue[Table[RandomTime[{TimeObject[{6}, \"Hour\"], \
         TimeObject[{15}, \"Hour\"]}][[1, 1]], 50], 6 <= # <= 15 &]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn reversed_time_object_range_covers_gap() {
    // Reversed bounds sample the times between the two spans: {23h, 1h}
    // gives instants in [2:00, 23:00) (like wolframscript).
    assert_eq!(
      interpret(
        "AllTrue[Table[RandomTime[{TimeObject[{23}, \"Hour\"], \
         TimeObject[{1}, \"Hour\"]}][[1, 1]], 50], 2 <= # <= 22 &]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn single_time_object_samples_its_span() {
    assert_eq!(
      interpret("RandomTime[TimeObject[{3}, \"Hour\"]][[1, 1]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn minute_granularity_time_object_samples_its_minute() {
    assert_eq!(
      interpret("RandomTime[TimeObject[{6, 30}]][[1, 1 ;; 2]]").unwrap(),
      "{6, 30}"
    );
  }

  #[test]
  fn spec_with_count_returns_list() {
    assert_eq!(
      interpret(
        "AllTrue[RandomTime[TimeObject[{3}, \"Hour\"], 5], \
         Head[#] == TimeObject && #[[1, 1]] == 3 &]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Length[RandomTime[TimeObject[{3}, \"Hour\"], 5]]").unwrap(),
      "5"
    );
  }

  #[test]
  fn quantity_spec_with_count_returns_list() {
    assert_eq!(
      interpret("Length[RandomTime[Quantity[3, \"Hours\"], 2]]").unwrap(),
      "2"
    );
  }

  #[test]
  fn unsupported_spec_stays_unevaluated() {
    assert_eq!(interpret("RandomTime[\"foo\"]").unwrap(), "RandomTime[foo]");
  }
}

mod random_color {
  use super::*;

  #[test]
  fn no_args_is_rgb_color() {
    // RandomColor[] should return RGBColor[r, g, b] with r, g, b in [0, 1).
    assert_eq!(interpret("Head[RandomColor[]]").unwrap(), "RGBColor");
  }

  #[test]
  fn no_args_three_channels_in_unit_range() {
    // Each of the three RGB channels must lie in [0, 1).
    assert_eq!(
      interpret("AllTrue[Apply[List, RandomColor[]], (0 <= # < 1) &]").unwrap(),
      "True"
    );
  }

  #[test]
  fn n_arg_returns_list_of_n() {
    assert_eq!(interpret("Length[RandomColor[3]]").unwrap(), "3");
  }

  #[test]
  fn n_arg_all_rgb_colors() {
    // Each element must be an RGBColor with three channels in [0, 1).
    assert_eq!(
      interpret(
        "AllTrue[RandomColor[10], (Head[#] == RGBColor && \
         AllTrue[Apply[List, #], (0 <= # < 1) &]) &]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn n_zero_returns_unevaluated() {
    // Wolfram reads 0 as a color-model specification (not a count), which
    // fails with RandomColor::bdmdl and leaves the call unevaluated.
    assert_eq!(interpret("RandomColor[0]").unwrap(), "RandomColor[0]");
  }
}

mod random_integer {
  use super::*;

  #[test]
  fn no_args() {
    let result: i128 = interpret("RandomInteger[]").unwrap().parse().unwrap();
    assert!(result == 0 || result == 1);
  }

  #[test]
  fn with_max() {
    let result: i128 = interpret("RandomInteger[10]").unwrap().parse().unwrap();
    assert!((0..=10).contains(&result));
  }

  #[test]
  fn list_form() {
    assert_eq!(interpret("Length[RandomInteger[10, 5]]").unwrap(), "5");
  }

  #[test]
  fn list_form_single_dim() {
    // RandomInteger[max, {n}] should work like RandomInteger[max, n]
    assert_eq!(interpret("Length[RandomInteger[10, {5}]]").unwrap(), "5");
  }

  #[test]
  fn list_form_multi_dim() {
    // RandomInteger[max, {n, m}] should produce an n x m matrix
    assert_eq!(
      interpret("Dimensions[RandomInteger[10, {3, 4}]]").unwrap(),
      "{3, 4}"
    );
  }

  #[test]
  fn zero_length() {
    // wolframscript: `RandomInteger[150, 0]` -> `{}`. Required for
    // RosettaCode `sorting_algorithms_selection_sort.wls`, which calls
    // `RandomInteger[150, RandomInteger[1000]]` — the inner draw can
    // legitimately return 0.
    assert_eq!(interpret("RandomInteger[150, 0]").unwrap(), "{}");
  }

  #[test]
  fn zero_outer_dim() {
    assert_eq!(interpret("RandomInteger[150, {0, 3}]").unwrap(), "{}");
  }

  #[test]
  fn zero_inner_dim() {
    // wolframscript: `RandomInteger[150, {3, 0}]` -> `{{}, {}, {}}`
    assert_eq!(
      interpret("RandomInteger[150, {3, 0}]").unwrap(),
      "{{}, {}, {}}"
    );
  }

  #[test]
  fn distribution_single() {
    // RandomInteger[dist] samples one integer from the distribution
    // (identical to RandomVariate for discrete distributions).
    let v: i128 = interpret("RandomInteger[PoissonDistribution[10]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!(v >= 0, "Poisson sample must be non-negative");
  }

  #[test]
  fn distribution_count() {
    // Regression: `RandomInteger[PoissonDistribution[10], 1000]` used to
    // error with "invalid range"; it must sample 1000 integers instead.
    assert_eq!(
      interpret("Length[RandomInteger[PoissonDistribution[10], 1000]]")
        .unwrap(),
      "1000"
    );
    assert_eq!(
      interpret(
        "AllTrue[RandomInteger[PoissonDistribution[5], 200], IntegerQ[#] && # >= 0 &]"
      )
      .unwrap(),
      "True"
    );
  }

  // A reversed range {max, min} is ordered before sampling, rather than
  // raising an error (RandomInteger[{5, 2}] draws from [2, 5]).
  #[test]
  fn reversed_range_is_ordered() {
    assert_eq!(
      interpret("AllTrue[RandomInteger[{5, 2}, 100], 2 <= # <= 5 &]").unwrap(),
      "True"
    );
  }

  // RandomInteger[n] draws from 0 through n, which for a negative n is the
  // range n through 0 — not an error, as it used to be.
  #[test]
  fn negative_max_draws_downwards() {
    assert_eq!(
      interpret("AllTrue[Table[RandomInteger[-5], {100}], -5 <= # <= 0 &]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AllTrue[Table[RandomInteger[-1], {50}], -1 <= # <= 0 &]")
        .unwrap(),
      "True"
    );
    assert_eq!(interpret("RandomInteger[0]").unwrap(), "0");
  }

  // `RandomInteger[{imax}]` omits `imin`, which defaults to 0 — same as the
  // bare `RandomInteger[imax]` form. Regression for the Wolfram
  // Demonstrations `RandomInteger[{1}, {rows, cols}]` idiom, which used to
  // raise "invalid range" instead of drawing a 0/1 array.
  #[test]
  fn single_element_range() {
    assert_eq!(
      interpret("AllTrue[Table[RandomInteger[{5}], {100}], 0 <= # <= 5 &]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn single_element_range_with_dims() {
    assert_eq!(
      interpret("Dimensions[RandomInteger[{1}, {20, 10}]]").unwrap(),
      "{20, 10}"
    );
    assert_eq!(
      interpret(
        "AllTrue[Flatten[RandomInteger[{1}, {20, 10}]], # == 0 || # == 1 &]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod distributions {
  use super::*;

  #[test]
  fn uniform_distribution_inert() {
    assert_eq!(
      interpret("UniformDistribution[{0, 1}]").unwrap(),
      "UniformDistribution[{0, 1}]"
    );
  }

  #[test]
  fn normal_distribution_default() {
    assert_eq!(
      interpret("NormalDistribution[]").unwrap(),
      "NormalDistribution[0, 1]"
    );
  }

  #[test]
  fn normal_distribution_with_params() {
    assert_eq!(
      interpret("NormalDistribution[5, 2]").unwrap(),
      "NormalDistribution[5, 2]"
    );
  }

  #[test]
  fn gamma_distribution_inert() {
    assert_eq!(
      interpret("GammaDistribution[2, 3]").unwrap(),
      "GammaDistribution[2, 3]"
    );
  }

  #[test]
  fn gamma_distribution_pdf() {
    let result = interpret("PDF[GammaDistribution[2, 3], x]").unwrap();
    // Should contain x and be a Piecewise
    assert!(
      result.contains("Piecewise") && result.contains("x > 0"),
      "Expected Piecewise PDF: {result}"
    );
  }

  #[test]
  fn gamma_distribution_pdf_at_value() {
    assert_eq!(
      interpret("PDF[GammaDistribution[1, 1], 1]").unwrap(),
      "E^(-1)"
    );
  }

  #[test]
  fn gamma_distribution_expectation() {
    // E[x] for Gamma[2,3] = alpha*beta = 6
    assert_eq!(
      interpret("Expectation[x, Distributed[x, GammaDistribution[2, 3]]]")
        .unwrap(),
      "6"
    );
  }

  #[test]
  fn gamma_distribution_expectation_symbolic() {
    assert_eq!(
      interpret("Expectation[x, Distributed[x, GammaDistribution[a, b]]]")
        .unwrap(),
      "a*b"
    );
  }
}

mod random_variate {
  use super::*;

  #[test]
  fn inverse_transform_samples_quantile_distributions() {
    // Distributions without a dedicated sampler draw via Quantile[dist, u].
    assert_eq!(
      interpret(
        "Map[(s = RandomVariate[#, 200]; {Length[s], VectorQ[s, NumericQ]}) &, \
         {ExponentialDistribution[1.], StudentTDistribution[3], \
          BetaDistribution[2, 3], NegativeBinomialDistribution[3, 0.5]}]"
      )
      .unwrap(),
      "{{200, True}, {200, True}, {200, True}, {200, True}}"
    );
    assert_eq!(
      interpret(
        "{Min[#] >= 0, Max[#] <= 1} &[RandomVariate[BetaDistribution[2, 3], 500]]"
      )
      .unwrap(),
      "{True, True}"
    );
    assert_eq!(
      interpret(
        "Union[RandomVariate[DiscreteUniformDistribution[{1, 3}], 300]]"
      )
      .unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("Dimensions[RandomReal[ExponentialDistribution[2], {3, 4}]]")
        .unwrap(),
      "{3, 4}"
    );
  }

  #[test]
  fn categorical_distribution() {
    assert_eq!(
      interpret(
        "Union[RandomVariate[CategoricalDistribution[{a, b}, {0.3, 0.7}], 200]]"
      )
      .unwrap(),
      "{a, b}"
    );
    assert_eq!(
      interpret(
        "MemberQ[{x, y}, RandomVariate[CategoricalDistribution[{x, y}]]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn unknown_distribution_stays_unevaluated() {
    assert_eq!(
      interpret("RandomVariate[FooDistribution[1], 2]").unwrap(),
      "RandomVariate[FooDistribution[1], 2]"
    );
  }

  #[test]
  fn uniform_single() {
    let result: f64 = interpret("RandomVariate[UniformDistribution[{0, 1}]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((0.0..1.0).contains(&result));
  }

  #[test]
  fn uniform_list() {
    assert_eq!(
      interpret("Length[RandomVariate[UniformDistribution[{0, 1}], 100]]")
        .unwrap(),
      "100"
    );
  }

  // A zero count yields an empty list for any distribution.
  #[test]
  fn zero_count_is_empty() {
    assert_eq!(
      interpret("RandomVariate[NormalDistribution[], 0]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("RandomVariate[BinomialDistribution[10, 1/2], 0]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("RandomVariate[PoissonDistribution[3], 0]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn uniform_values_in_range() {
    assert_eq!(
      interpret(
        "AllTrue[RandomVariate[UniformDistribution[{3, 7}], 100], (# >= 3 && # < 7) &]"
      )
      .unwrap(),
      "True"
    );
  }

  // Regression: a degenerate range used to panic the interpreter with
  // "cannot sample empty range". Its single possible value is returned.
  #[test]
  fn uniform_degenerate_range_is_the_single_value() {
    assert_eq!(
      interpret("RandomVariate[UniformDistribution[{1, 1}]]").unwrap(),
      "1."
    );
    assert_eq!(
      interpret("RandomVariate[UniformDistribution[{1, 1}], 3]").unwrap(),
      "{1., 1., 1.}"
    );
    assert_eq!(
      interpret("RandomVariate[UniformDistribution[{0, 0}], 2]").unwrap(),
      "{0., 0.}"
    );
    assert_eq!(
      interpret("RandomVariate[UniformDistribution[{1, 1}], {2, 2}]").unwrap(),
      "{{1., 1.}, {1., 1.}}"
    );
  }

  // Bounds the wrong way round name the same interval, and used to panic.
  #[test]
  fn uniform_inverted_range_is_sampled_the_same_way() {
    assert_eq!(
      interpret(
        "AllTrue[RandomVariate[UniformDistribution[{7, 3}], 100], \
         (# >= 3 && # < 7) &]"
      )
      .unwrap(),
      "True"
    );
  }

  // A dimension list produces a nested array of that shape; a zero dimension
  // yields the corresponding empty structure.
  #[test]
  fn dimension_list_array() {
    assert_eq!(
      interpret("Dimensions[RandomVariate[NormalDistribution[0, 1], {2, 3}]]")
        .unwrap(),
      "{2, 3}"
    );
    assert_eq!(
      interpret(
        "Dimensions[RandomVariate[NormalDistribution[0, 1], {2, 2, 2}]]"
      )
      .unwrap(),
      "{2, 2, 2}"
    );
    assert_eq!(
      interpret("RandomVariate[NormalDistribution[0, 1], {0}]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("RandomVariate[NormalDistribution[0, 1], {2, 0}]").unwrap(),
      "{{}, {}}"
    );
  }

  // A negative or non-integer dimension emits ::array and stays unevaluated.
  #[test]
  fn invalid_dimension_emits_array() {
    for input in [
      "RandomVariate[NormalDistribution[0, 1], -1]",
      "RandomVariate[NormalDistribution[0, 1], {-1}]",
    ] {
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, input, "result mismatch for {input}");
      assert!(
        r.warnings
          .iter()
          .any(|w| w.contains("RandomVariate::array")),
        "expected array message for {input}, got {:?}",
        r.warnings
      );
    }
  }

  // RandomPrime rejects a non-positive dimension with posdim.
  #[test]
  fn random_prime_invalid_dimension_emits_posdim() {
    for input in [
      "RandomPrime[100, -1]",
      "RandomPrime[100, 0]",
      "RandomPrime[100, {0}]",
    ] {
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, input, "result mismatch for {input}");
      assert!(
        r.warnings.iter().any(|w| w.contains("RandomPrime::posdim")),
        "expected posdim for {input}, got {:?}",
        r.warnings
      );
    }
  }

  #[test]
  fn normal_single() {
    let result: f64 = interpret("RandomVariate[NormalDistribution[]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!(result.is_finite());
  }

  #[test]
  fn normal_list() {
    assert_eq!(
      interpret("Length[RandomVariate[NormalDistribution[0, 1], 50]]").unwrap(),
      "50"
    );
  }

  #[test]
  fn normal_with_params() {
    // Mean of 1000 samples from N(100, 1) should be near 100
    let result: f64 =
      interpret("Mean[RandomVariate[NormalDistribution[100, 1], 1000]]")
        .unwrap()
        .parse()
        .unwrap();
    assert!(result > 95.0 && result < 105.0);
  }

  #[test]
  fn combined_mean_stddev() {
    // The original failing expression
    let result = interpret(
      "data = RandomVariate[UniformDistribution[{0, 1}], 1000]; {Mean[data], StandardDeviation[data]}"
    ).unwrap();
    assert!(result.starts_with('{'));
    assert!(result.ends_with('}'));
  }

  #[test]
  fn poisson_single_is_non_negative_integer() {
    let result = interpret("RandomVariate[PoissonDistribution[3]]").unwrap();
    let val: i64 = result.parse().unwrap();
    assert!(val >= 0, "Poisson sample must be non-negative, got {val}");
  }

  #[test]
  fn poisson_list_length() {
    assert_eq!(
      interpret("Length[RandomVariate[PoissonDistribution[3], 10]]").unwrap(),
      "10"
    );
  }

  #[test]
  fn poisson_list_all_non_negative_integers() {
    // All elements must be non-negative integers.
    assert_eq!(
      interpret(
        "AllTrue[RandomVariate[PoissonDistribution[3], 50], (IntegerQ[#] && # >= 0) &]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn poisson_mean_near_lambda() {
    // Mean of many Poisson(5) samples should be near 5.
    let result: f64 =
      interpret("Mean[N[RandomVariate[PoissonDistribution[5], 2000]]]")
        .unwrap()
        .parse()
        .unwrap();
    assert!(result > 4.0 && result < 6.0, "got {result}");
  }

  #[test]
  fn binomial_single_in_range() {
    // BinomialDistribution[n, p] samples an integer in [0, n].
    let val: i64 = interpret("RandomVariate[BinomialDistribution[50, 0.3]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!(
      (0..=50).contains(&val),
      "binomial sample out of range: {val}"
    );
  }

  #[test]
  fn binomial_deterministic_endpoints() {
    // p = 0 always gives 0 successes; p = 1 always gives n.
    assert_eq!(
      interpret("RandomVariate[BinomialDistribution[10, 0]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("RandomVariate[BinomialDistribution[10, 1]]").unwrap(),
      "10"
    );
  }

  #[test]
  fn binomial_list_all_in_range() {
    assert_eq!(
      interpret(
        "AllTrue[RandomVariate[BinomialDistribution[50, 0.3], 100], \
         (IntegerQ[#] && 0 <= # <= 50) &]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn binomial_mean_near_np() {
    // Mean of many Binomial(50, 0.3) samples should be near n·p = 15.
    let result: f64 =
      interpret("Mean[N[RandomVariate[BinomialDistribution[50, 0.3], 3000]]]")
        .unwrap()
        .parse()
        .unwrap();
    assert!(result > 13.0 && result < 17.0, "got {result}");
  }

  #[test]
  fn bernoulli_single_is_zero_or_one() {
    // BernoulliDistribution[p] samples 0 or 1, never left unevaluated.
    assert_eq!(
      interpret(
        "AllTrue[Table[RandomVariate[BernoulliDistribution[0.5]], {50}], \
         (# == 0 || # == 1) &]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn bernoulli_deterministic_endpoints() {
    // p = 0 always gives 0; p = 1 always gives 1.
    assert_eq!(
      interpret("RandomVariate[BernoulliDistribution[0]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("RandomVariate[BernoulliDistribution[1]]").unwrap(),
      "1"
    );
  }

  #[test]
  fn bernoulli_list_all_zero_or_one() {
    assert_eq!(
      interpret(
        "AllTrue[RandomVariate[BernoulliDistribution[0.5], 100], \
         (# == 0 || # == 1) &]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn bernoulli_mean_near_p() {
    // Mean of many Bernoulli(0.3) samples should be near p = 0.3.
    let result: f64 =
      interpret("Mean[N[RandomVariate[BernoulliDistribution[0.3], 3000]]]")
        .unwrap()
        .parse()
        .unwrap();
    assert!(result > 0.2 && result < 0.4, "got {result}");
  }

  #[test]
  fn bernoulli_random_integer_matches_random_variate() {
    // RandomInteger[dist] delegates to RandomVariate exactly like
    // RandomInteger[BinomialDistribution[...]] does.
    assert_eq!(
      interpret(
        "AllTrue[Table[RandomInteger[BernoulliDistribution[0.5]], {50}], \
         (# == 0 || # == 1) &]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn binormal_single() {
    // BinormalDistribution[rho] is 2-D standard normal with correlation rho.
    let result = interpret("RandomVariate[BinormalDistribution[1/2]]").unwrap();
    assert!(result.starts_with('{'));
    assert!(result.ends_with('}'));
    let inside = &result[1..result.len() - 1];
    let vals: Vec<f64> = inside
      .split(',')
      .map(|s| s.trim().parse().unwrap())
      .collect();
    assert_eq!(vals.len(), 2);
    assert!(vals[0].is_finite() && vals[1].is_finite());
  }

  #[test]
  fn binormal_list() {
    // n=5 → 5 lists of length 2.
    let result =
      interpret("RandomVariate[BinormalDistribution[1/2], 5]").unwrap();
    assert!(result.starts_with("{{"));
    assert_eq!(
      interpret("Length[RandomVariate[BinormalDistribution[1/2], 5]]").unwrap(),
      "5"
    );
    // Each pair has length 2.
    assert_eq!(
      interpret(
        "AllTrue[RandomVariate[BinormalDistribution[1/2], 5], Length[#] == 2 &]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn multinormal_single() {
    // MultinormalDistribution[mu, sigma] with a general (non-diagonal) 2x2
    // covariance matrix samples a 2-vector.
    let result = interpret(
      "RandomVariate[MultinormalDistribution[{0, 0}, {{1, 0.5}, {0.5, 1}}]]",
    )
    .unwrap();
    assert!(result.starts_with('{'));
    assert!(result.ends_with('}'));
    let inside = &result[1..result.len() - 1];
    let vals: Vec<f64> = inside
      .split(',')
      .map(|s| s.trim().parse().unwrap())
      .collect();
    assert_eq!(vals.len(), 2);
    assert!(vals[0].is_finite() && vals[1].is_finite());
  }

  #[test]
  fn multinormal_list() {
    // n=5 → 5 vectors, each of length 2 (matching the mean vector's length).
    assert_eq!(
      interpret(
        "Length[RandomVariate[\
           MultinormalDistribution[{0, 0}, {{1, 0.5}, {0.5, 1}}], 5]]"
      )
      .unwrap(),
      "5"
    );
    assert_eq!(
      interpret(
        "AllTrue[\
           RandomVariate[MultinormalDistribution[{0, 0}, {{1, 0.5}, {0.5, 1}}], 5],\
           Length[#] == 2 &\
         ]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn multinormal_list_form_count_matches_bare_integer() {
    // `RandomVariate[dist, {n}]` must draw n whole vectors, exactly like
    // `RandomVariate[dist, n]` — not flatten the vectors' reals and reshape
    // them into an n-element list, which used to scramble the samples.
    assert_eq!(
      interpret(
        "Dimensions[RandomVariate[\
           MultinormalDistribution[{0, 0}, {{1, 0.5}, {0.5, 1}}], {5}]]"
      )
      .unwrap(),
      "{5, 2}"
    );
  }

  #[test]
  fn multinormal_list_form_count_with_extra_dimensions() {
    // `{n1, n2}` nests n1*n2 vector draws two levels deep, appending the
    // vector's own length as the innermost dimension.
    assert_eq!(
      interpret(
        "Dimensions[RandomVariate[\
           MultinormalDistribution[{0, 0, 0}, IdentityMatrix[3]], {2, 3}]]"
      )
      .unwrap(),
      "{2, 3, 3}"
    );
  }

  #[test]
  fn binormal_list_form_count_matches_bare_integer() {
    assert_eq!(
      interpret("Dimensions[RandomVariate[BinormalDistribution[1/2], {4}]]")
        .unwrap(),
      "{4, 2}"
    );
  }

  #[test]
  fn multivariate_poisson_list_form_count_matches_bare_integer() {
    assert_eq!(
      interpret(
        "Dimensions[RandomVariate[\
           MultivariatePoissonDistribution[1, {2, 3}], {5}]]"
      )
      .unwrap(),
      "{5, 2}"
    );
  }

  #[test]
  fn multinormal_higher_dimension() {
    // A 3-D mean/covariance samples a 3-vector, not just the common 2-D case.
    assert_eq!(
      interpret(
        "Length[RandomVariate[\
           MultinormalDistribution[\
             {1, 2, 3}, {{2, 0, 0}, {0, 3, 0}, {0, 0, 4}}]]]"
      )
      .unwrap(),
      "3"
    );
  }

  #[test]
  fn multinormal_matches_mean_and_covariance() {
    // A large sample's empirical mean/covariance should approach the
    // distribution's parameters — this is what would catch a sampler that
    // draws independent normals and ignores the off-diagonal correlation
    // instead of applying it via the covariance matrix's Cholesky factor.
    let src = "SeedRandom[1234]; \
      data = RandomVariate[\
        MultinormalDistribution[{5, -2}, {{4, 2}, {2, 9}}], 40000]; \
      {Round[Mean[data], 0.1], Round[Covariance[data], 0.2]}";
    assert_eq!(interpret(src).unwrap(), "{{5., -2.}, {{4., 2.}, {2., 9.}}}");
  }

  #[test]
  fn multinormal_rejects_non_positive_definite_covariance() {
    // Same rejection CDF already applies to a non-positive-definite
    // covariance: the distribution doesn't exist, so RandomVariate must not
    // silently draw from some other, well-defined matrix instead.
    let sigma = "{{1, 2}, {2, 1}}";
    let src =
      format!("RandomVariate[MultinormalDistribution[{{0, 0}}, {sigma}]]");
    let r = woxi::interpret_with_stdout(&src).unwrap();
    assert_eq!(
      r.result,
      format!("RandomVariate[MultinormalDistribution[{{0, 0}}, {sigma}]]")
    );
    assert!(r.warnings[0].contains(&format!(
      "MultinormalDistribution::posdefprm: The value {sigma} at position 2 \
       in MultinormalDistribution[{{0, 0}}, {sigma}] is expected to be a \
       symmetric positive definite matrix."
    )));
  }

  #[test]
  fn multivariate_poisson_single() {
    // MultivariatePoissonDistribution[1, {2, 3}] → 2-D non-negative integers.
    let result =
      interpret("RandomVariate[MultivariatePoissonDistribution[1, {2, 3}]]")
        .unwrap();
    assert!(result.starts_with('{'));
    assert!(result.ends_with('}'));
  }

  #[test]
  fn multivariate_poisson_list() {
    assert_eq!(
      interpret(
        "Length[RandomVariate[MultivariatePoissonDistribution[1, {2, 3}], 5]]"
      )
      .unwrap(),
      "5"
    );
    // Each element has length matching the marginals list.
    assert_eq!(
      interpret(
        "AllTrue[\
           RandomVariate[MultivariatePoissonDistribution[1, {2, 3}], 20],\
           (Length[#] == 2 && AllTrue[#, (IntegerQ[#] && # >= 0) &]) &\
         ]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod seed_random {
  use super::*;

  #[test]
  fn deterministic_integer() {
    woxi::clear_state();
    let _ = interpret("SeedRandom[42]");
    let a = interpret("RandomInteger[100]").unwrap();
    let _ = interpret("SeedRandom[42]");
    let b = interpret("RandomInteger[100]").unwrap();
    assert_eq!(a, b);
  }

  #[test]
  fn deterministic_real() {
    woxi::clear_state();
    let _ = interpret("SeedRandom[42]");
    let a = interpret("RandomReal[]").unwrap();
    let _ = interpret("SeedRandom[42]");
    let b = interpret("RandomReal[]").unwrap();
    assert_eq!(a, b);
  }

  #[test]
  fn deterministic_sequence() {
    woxi::clear_state();
    let _ = interpret("SeedRandom[123]");
    let a1 = interpret("RandomInteger[1000]").unwrap();
    let a2 = interpret("RandomInteger[1000]").unwrap();
    let a3 = interpret("RandomReal[]").unwrap();

    let _ = interpret("SeedRandom[123]");
    let b1 = interpret("RandomInteger[1000]").unwrap();
    let b2 = interpret("RandomInteger[1000]").unwrap();
    let b3 = interpret("RandomReal[]").unwrap();

    assert_eq!(a1, b1);
    assert_eq!(a2, b2);
    assert_eq!(a3, b3);
  }

  #[test]
  fn different_seeds_differ() {
    woxi::clear_state();
    let _ = interpret("SeedRandom[1]");
    let a = interpret("RandomInteger[{1, 1000000}]").unwrap();
    let _ = interpret("SeedRandom[2]");
    let b = interpret("RandomInteger[{1, 1000000}]").unwrap();
    assert_ne!(a, b);
  }

  #[test]
  fn returns_null() {
    woxi::clear_state();
    assert_eq!(interpret("SeedRandom[42]").unwrap(), "\0");
  }

  #[test]
  fn string_seed_returns_null() {
    woxi::clear_state();
    assert_eq!(interpret("SeedRandom[\"CKM\"]").unwrap(), "\0");
  }

  #[test]
  fn string_seed_is_reproducible() {
    // The same string seed must produce the same sequence on every call.
    woxi::clear_state();
    let _ = interpret("SeedRandom[\"CKM\"]");
    let a = interpret("RandomInteger[1000000]").unwrap();
    let _ = interpret("SeedRandom[\"CKM\"]");
    let b = interpret("RandomInteger[1000000]").unwrap();
    assert_eq!(a, b);
  }

  #[test]
  fn distinct_string_seeds_differ() {
    woxi::clear_state();
    let _ = interpret("SeedRandom[\"CKM\"]");
    let a = interpret("RandomInteger[1000000]").unwrap();
    let _ = interpret("SeedRandom[\"Other\"]");
    let b = interpret("RandomInteger[1000000]").unwrap();
    assert_ne!(a, b);
  }

  #[test]
  fn unseed_resets() {
    woxi::clear_state();
    // After SeedRandom[], results should no longer be deterministic
    // (in practice we just check it doesn't error)
    assert_eq!(interpret("SeedRandom[]").unwrap(), "\0");
    // Should still produce valid results
    let result: f64 = interpret("RandomReal[]").unwrap().parse().unwrap();
    assert!((0.0..1.0).contains(&result));
  }

  #[test]
  fn deterministic_choice() {
    woxi::clear_state();
    let _ = interpret("SeedRandom[42]");
    let a = interpret("RandomChoice[{a, b, c, d, e}]").unwrap();
    let _ = interpret("SeedRandom[42]");
    let b = interpret("RandomChoice[{a, b, c, d, e}]").unwrap();
    assert_eq!(a, b);
  }

  #[test]
  fn deterministic_sample() {
    woxi::clear_state();
    let _ = interpret("SeedRandom[42]");
    let a = interpret("RandomSample[{1, 2, 3, 4, 5}]").unwrap();
    let _ = interpret("SeedRandom[42]");
    let b = interpret("RandomSample[{1, 2, 3, 4, 5}]").unwrap();
    assert_eq!(a, b);
  }

  #[test]
  fn deterministic_integer_list() {
    woxi::clear_state();
    let _ = interpret("SeedRandom[42]");
    let a = interpret("RandomInteger[100, 10]").unwrap();
    let _ = interpret("SeedRandom[42]");
    let b = interpret("RandomInteger[100, 10]").unwrap();
    assert_eq!(a, b);
  }

  #[test]
  fn deterministic_variate() {
    woxi::clear_state();
    let _ = interpret("SeedRandom[42]");
    let a = interpret("RandomVariate[UniformDistribution[{0, 1}]]").unwrap();
    let _ = interpret("SeedRandom[42]");
    let b = interpret("RandomVariate[UniformDistribution[{0, 1}]]").unwrap();
    assert_eq!(a, b);
  }
}

mod block_random {
  use super::*;

  #[test]
  fn localizes_seed_random() {
    // A `SeedRandom` inside `BlockRandom` must not affect the outer random
    // sequence: the draw right after `BlockRandom` returns should match the
    // draw that would have come next had `BlockRandom` never run.
    woxi::clear_state();
    let _ = interpret("SeedRandom[42]");
    let a = interpret("RandomInteger[1000]").unwrap();
    let b = interpret("RandomInteger[1000]").unwrap();

    woxi::clear_state();
    let _ = interpret("SeedRandom[42]");
    let a2 = interpret("RandomInteger[1000]").unwrap();
    assert_eq!(a, a2);
    let _ = interpret("BlockRandom[SeedRandom[1]; RandomInteger[1000]]");
    let b2 = interpret("RandomInteger[1000]").unwrap();
    assert_eq!(b, b2);
  }

  #[test]
  fn deterministic_inside() {
    woxi::clear_state();
    let a =
      interpret("BlockRandom[SeedRandom[7]; RandomInteger[1000]]").unwrap();
    let b =
      interpret("BlockRandom[SeedRandom[7]; RandomInteger[1000]]").unwrap();
    assert_eq!(a, b);
  }

  #[test]
  fn returns_body_value() {
    woxi::clear_state();
    assert_eq!(interpret("BlockRandom[1 + 1]").unwrap(), "2");
  }

  // A non-rule beyond position 1 is not an option: wolframscript emits
  // BlockRandom::nonopt and leaves the whole call unevaluated.
  #[test]
  fn non_option_second_argument_stays_unevaluated() {
    woxi::clear_state();
    assert_eq!(
      interpret("BlockRandom[RandomInteger[1000], Method]").unwrap(),
      "BlockRandom[RandomInteger[1000], Method]"
    );
  }

  // A rule that is not RandomSeeding is an unknown option (::optx).
  #[test]
  fn unknown_option_stays_unevaluated() {
    woxi::clear_state();
    assert_eq!(
      interpret("BlockRandom[RandomInteger[1000], Method -> \"MT\"]").unwrap(),
      "BlockRandom[RandomInteger[1000], Method -> MT]"
    );
  }

  // RandomSeeding -> seed makes the block reproducible without disturbing the
  // ambient sequence; integer and string seeds both work.
  #[test]
  fn random_seeding_option_is_reproducible() {
    woxi::clear_state();
    let a = interpret("BlockRandom[RandomInteger[10^6], RandomSeeding -> 42]")
      .unwrap();
    let b = interpret("BlockRandom[RandomInteger[10^6], RandomSeeding -> 42]")
      .unwrap();
    assert_eq!(a, b);
    let c =
      interpret("BlockRandom[RandomInteger[10^6], RandomSeeding -> \"abc\"]")
        .unwrap();
    let d =
      interpret("BlockRandom[RandomInteger[10^6], RandomSeeding -> \"abc\"]")
        .unwrap();
    assert_eq!(c, d);
  }

  // Inherited (the default) draws from the ambient state, so the block sees
  // exactly the value the next bare draw would have produced.
  #[test]
  fn random_seeding_inherited_matches_ambient_draw() {
    woxi::clear_state();
    let _ = interpret("SeedRandom[7]");
    let inherited =
      interpret("BlockRandom[RandomInteger[10^6], RandomSeeding -> Inherited]")
        .unwrap();
    let bare = interpret("RandomInteger[10^6]").unwrap();
    assert_eq!(inherited, bare);
  }

  // An unusable seed falls back to the default seeding after a ::seeding
  // message rather than failing.
  #[test]
  fn invalid_random_seeding_falls_back_to_inherited() {
    woxi::clear_state();
    let _ = interpret("SeedRandom[7]");
    let seeded =
      interpret("BlockRandom[RandomInteger[10^6], RandomSeeding -> foo]")
        .unwrap();
    let bare = interpret("RandomInteger[10^6]").unwrap();
    assert_eq!(seeded, bare);
  }

  #[test]
  fn attributes_hold_first() {
    woxi::clear_state();
    assert_eq!(
      interpret("Attributes[BlockRandom]").unwrap(),
      "{HoldFirst, Protected}"
    );
  }
}

mod select {
  use super::*;

  #[test]
  fn basic_predicate() {
    assert_eq!(
      interpret("Select[{1, 2, 3, 4, 5}, OddQ]").unwrap(),
      "{1, 3, 5}"
    );
  }

  #[test]
  fn function_call_head_is_preserved() {
    // A non-list head is preserved over its arguments.
    assert_eq!(
      interpret("Select[f[1, 2, 3, 4], EvenQ]").unwrap(),
      "f[2, 4]"
    );
  }

  #[test]
  fn rebuilt_head_is_evaluated() {
    // Filtering a Plus down to one numeric term yields Plus[2], which must
    // evaluate to 2 rather than display as Plus[2].
    assert_eq!(interpret("Select[a + b + 2, NumberQ]").unwrap(), "2");
    assert_eq!(interpret("Select[a + b + 2 + 3, NumberQ]").unwrap(), "5");
    assert_eq!(interpret("Select[a*b*2*3, NumberQ]").unwrap(), "6");
  }

  #[test]
  fn atomic_argument_emits_normal() {
    for (input, call) in [
      ("Select[5, EvenQ]", "Select[5, EvenQ]"),
      ("Select[x, EvenQ]", "Select[x, EvenQ]"),
      (r#"Select["str", EvenQ]"#, "Select[str, EvenQ]"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call);
      let msgs = woxi::get_captured_messages_raw();
      let expected = format!(
        "Select::normal: Nonatomic expression expected at position 1 in {call}."
      );
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?}, got {msgs:?}"
      );
    }
  }

  #[test]
  fn count_limit() {
    assert_eq!(
      interpret("Select[{1, 2, 4, 6}, EvenQ, 2]").unwrap(),
      "{2, 4}"
    );
    assert_eq!(interpret("Select[{1, 2, 4}, EvenQ, 0]").unwrap(), "{}");
    assert_eq!(interpret("Select[f[1, 2, 4], EvenQ, 0]").unwrap(), "f[]");
    assert_eq!(
      interpret("Select[<|a -> 2, b -> 4|>, EvenQ, 0]").unwrap(),
      "<||>"
    );
    assert_eq!(
      interpret("Select[{1, 2, 4}, EvenQ, Infinity]").unwrap(),
      "{2, 4}"
    );
    assert_eq!(
      interpret("Select[{1, 2, 4}, EvenQ, 10^30]").unwrap(),
      "{2, 4}"
    );
  }

  // A count that is not a non-negative integer or Infinity leaves the call
  // unevaluated with ::innf instead of being ignored (nightly fuzz finding:
  // a mutated `Select[list, crit, f]` returned `Permutations[]`).
  #[test]
  fn invalid_count_emits_innf() {
    for (input, call) in [
      ("Select[{1, 2, 3}, x, EvenQ]", "Select[{1, 2, 3}, x, EvenQ]"),
      (
        "Select[g[1, 2, 3], EvenQ, x]",
        "Select[g[1, 2, 3], EvenQ, x]",
      ),
      (
        "Select[{1, 2, 3}, EvenQ, -1]",
        "Select[{1, 2, 3}, EvenQ, -1]",
      ),
      (
        "Select[{1, 2, 3}, EvenQ, 2.]",
        "Select[{1, 2, 3}, EvenQ, 2.]",
      ),
      (
        "Select[{1, 2, 3}, EvenQ, -Infinity]",
        "Select[{1, 2, 3}, EvenQ, -Infinity]",
      ),
      (
        "Select[<|a -> 1, b -> 2|>, EvenQ, x]",
        "Select[<|a -> 1, b -> 2|>, EvenQ, x]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call);
      let msgs = woxi::get_captured_messages_raw();
      let expected = format!(
        "Select::innf: Non-negative integer or Infinity expected at position 3 in {call}."
      );
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?}, got {msgs:?}"
      );
    }
  }

  // An atomic first argument takes precedence: only ::normal is reported.
  #[test]
  fn atomic_argument_with_invalid_count_emits_only_normal() {
    clear_state();
    assert_eq!(
      interpret("Select[5, EvenQ, x]").unwrap(),
      "Select[5, EvenQ, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Select::normal: Nonatomic expression expected at position 1 in Select[5, EvenQ, x]."
      )),
      "expected Select::normal, got {msgs:?}"
    );
    assert!(
      !msgs.iter().any(|m| m.contains("::innf")),
      "unexpected ::innf in {msgs:?}"
    );
  }

  // Message arguments render in 2D OutputForm: a rational spans three
  // lines with the message text on the baseline, exactly as wolframscript
  // prints it (differential-fuzzer regression, seeds 7793970072796924757
  // and 969150221792443187).
  #[test]
  fn normal_message_renders_rationals_2d() {
    clear_state();
    assert_eq!(
      interpret("Select[(EvenQ), {Divide[-15, 9], Pi}]").unwrap(),
      "Select[EvenQ, {-5/3, Pi}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    let pad = " ".repeat(80);
    let expected = format!(
      "{pad}5\n\
       Select::normal: Nonatomic expression expected at position 1 in \
       Select[EvenQ, {{-(-), Pi}}].\n\
       {pad}3"
    );
    assert!(
      msgs.contains(&expected),
      "expected {expected:?}, got {msgs:?}"
    );
  }

  #[test]
  fn nonatomic_inputs_do_not_emit_normal() {
    clear_state();
    assert_eq!(interpret("Select[{1, 2, 3}, OddQ]").unwrap(), "{1, 3}");
    assert_eq!(interpret("Select[f[1, 2], EvenQ]").unwrap(), "f[2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("::normal")),
      "unexpected normal message: {msgs:?}"
    );
  }

  #[test]
  fn even_q() {
    assert_eq!(
      interpret("Select[{1, 2, 3, 4, 5}, EvenQ]").unwrap(),
      "{2, 4}"
    );
  }

  #[test]
  fn anonymous_function() {
    assert_eq!(
      interpret("Select[{1, 4, 2, 3}, # > 1 &]").unwrap(),
      "{4, 2, 3}"
    );
  }

  #[test]
  fn with_limit() {
    assert_eq!(
      interpret("Select[{1, 2, 3, 4, 5}, OddQ, 2]").unwrap(),
      "{1, 3}"
    );
  }

  #[test]
  fn with_limit_exceeding() {
    assert_eq!(
      interpret("Select[{1, 2, 3, 4, 5}, EvenQ, 10]").unwrap(),
      "{2, 4}"
    );
  }

  #[test]
  fn with_limit_one() {
    assert_eq!(
      interpret("Select[{1, 2, 3, 4, 5}, # > 3 &, 1]").unwrap(),
      "{4}"
    );
  }

  #[test]
  fn empty_list() {
    assert_eq!(interpret("Select[{}, EvenQ]").unwrap(), "{}");
  }

  #[test]
  fn no_matches() {
    assert_eq!(interpret("Select[{1, 3, 5}, EvenQ]").unwrap(), "{}");
  }

  #[test]
  fn operator_form() {
    assert_eq!(interpret("Select[EvenQ][{1, 2, 3, 4}]").unwrap(), "{2, 4}");
  }

  #[test]
  fn with_prime_q() {
    assert_eq!(
      interpret("Select[Range[20], PrimeQ]").unwrap(),
      "{2, 3, 5, 7, 11, 13, 17, 19}"
    );
  }

  #[test]
  fn string_select() {
    assert_eq!(
      interpret(
        "Select[{\"apple\", \"avocado\", \"banana\"}, StringStartsQ[\"a\"]]"
      )
      .unwrap(),
      "{apple, avocado}"
    );
  }

  #[test]
  fn negative_numbers() {
    assert_eq!(
      interpret("Select[{-3, -1, 0, 2, 5}, # > 0 &]").unwrap(),
      "{2, 5}"
    );
  }

  #[test]
  fn pure_function_head_no_survivors_emits_function_argb() {
    // Select works on any expression: a pure function has head Function
    // with one part (the raw body). When no part passes the criterion the
    // rebuilt Function[] re-evaluates and emits Function::argb, matching
    // wolframscript (e.g. swapped-argument Select[pred, list]).
    for input in [
      "Select[(# > 0 &), {82, -40, 20, Pi}]",
      "Select[(# > 0 &), {}]",
      "Select[(# > 0 &), NumberQ]",
      "Select[Function[{x}, x + 1], IntegerQ]",
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), "Function[]");
      let msgs = woxi::get_captured_messages_raw();
      let expected = "Function::argb: Function called with 0 arguments; \
                      between 1 and 3 arguments are expected.";
      assert!(
        msgs.iter().any(|m| m.contains(expected)),
        "expected {expected:?}, got {msgs:?}"
      );
    }
  }

  #[test]
  fn pure_function_head_keeps_matching_parts() {
    // Surviving parts rebuild Function[...] with the head preserved.
    clear_state();
    // Only the body (1) is an integer: Function[1], displayed `1 & `.
    assert_eq!(
      interpret("Select[Function[x, 1], IntegerQ]").unwrap(),
      "1 & "
    );
    // Both parts of Function[x, x] are atoms, so the function survives whole.
    assert_eq!(
      interpret("Select[Function[x, x], AtomQ]").unwrap(),
      "Function[x, x]"
    );
    // A bracketed parameter list is a single List part.
    assert_eq!(
      interpret("Select[Function[{x, y}, x + y], ListQ]").unwrap(),
      "{x, y} & "
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("Function::argb")),
      "unexpected argb message: {msgs:?}"
    );
  }
}

mod discard {
  use super::*;

  // Discard is the complement of Select: keep elements where crit is not True.
  #[test]
  fn basic_predicate() {
    assert_eq!(
      interpret("Discard[{1, 2, 4, 7, 6, 2}, EvenQ]").unwrap(),
      "{1, 7}"
    );
    assert_eq!(
      interpret("Discard[{1, 2, 3, 4, 5}, # > 3 &]").unwrap(),
      "{1, 2, 3}"
    );
  }

  // The three-argument form discards only the first n matching elements.
  #[test]
  fn first_n_form() {
    assert_eq!(
      interpret("Discard[{1, 2, 4, 7, 6, 2}, OddQ, 1]").unwrap(),
      "{2, 4, 7, 6, 2}"
    );
    assert_eq!(
      interpret("Discard[{1, 2, 4}, EvenQ, 0]").unwrap(),
      "{1, 2, 4}"
    );
  }

  #[test]
  fn invalid_count_emits_innf() {
    for (input, call) in [
      (
        "Discard[{1, 2, 3}, EvenQ, x]",
        "Discard[{1, 2, 3}, EvenQ, x]",
      ),
      (
        "Discard[{1, 2, 3}, EvenQ, -1]",
        "Discard[{1, 2, 3}, EvenQ, -1]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call);
      let msgs = woxi::get_captured_messages_raw();
      let expected = format!(
        "Discard::innf: Non-negative integer or Infinity expected at position 3 in {call}."
      );
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?}, got {msgs:?}"
      );
    }
  }

  #[test]
  fn association() {
    assert_eq!(
      interpret("Discard[<|a -> 1, b -> 2, c -> 3|>, EvenQ]").unwrap(),
      "<|a -> 1, c -> 3|>"
    );
  }

  // Operator form: Discard[crit][data].
  #[test]
  fn operator_form() {
    assert_eq!(
      interpret("Discard[EvenQ][{1, 2, 4, 7, 6, 2}]").unwrap(),
      "{1, 7}"
    );
  }

  #[test]
  fn operator_stays_inert() {
    assert_eq!(interpret("Discard[EvenQ]").unwrap(), "Discard[EvenQ]");
  }

  #[test]
  fn empty_list() {
    assert_eq!(interpret("Discard[{}, EvenQ]").unwrap(), "{}");
  }
}

mod subset_q {
  use super::*;

  #[test]
  fn empty_sets() {
    assert_eq!(interpret("SubsetQ[{}, {}]").unwrap(), "True");
  }

  #[test]
  fn subset_true() {
    assert_eq!(interpret("SubsetQ[{1, 2, 3}, {1, 2}]").unwrap(), "True");
  }

  #[test]
  fn subset_false() {
    assert_eq!(interpret("SubsetQ[{1, 2}, {1, 2, 3}]").unwrap(), "False");
  }

  #[test]
  fn symbolic() {
    assert_eq!(interpret("SubsetQ[{a, b, c}, {a, c}]").unwrap(), "True");
  }

  // On associations SubsetQ compares the VALUES as sets; either side may be a
  // list or an association.
  #[test]
  fn associations_by_value() {
    assert_eq!(
      interpret("SubsetQ[<|a -> 1, b -> 2|>, <|a -> 1|>]").unwrap(),
      "True"
    );
    // The value, not the key, is what matters.
    assert_eq!(
      interpret("SubsetQ[<|a -> 1, b -> 2|>, <|c -> 1|>]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("SubsetQ[<|a -> 1, b -> 2|>, <|a -> 9|>]").unwrap(),
      "False"
    );
  }

  #[test]
  fn associations_mixed_with_lists() {
    assert_eq!(
      interpret("SubsetQ[<|a -> 1, b -> 2|>, {1}]").unwrap(),
      "True"
    );
    assert_eq!(interpret("SubsetQ[{1, 2, 3}, <|a -> 2|>]").unwrap(), "True");
    assert_eq!(interpret("SubsetQ[<|a -> 1|>, {}]").unwrap(), "True");
  }

  // SubsetQ[super, sub, SameTest -> f]: every sub element y must satisfy
  // f[x, y] for some super element x.
  #[test]
  fn subset_same_test() {
    assert_eq!(
      interpret("SubsetQ[{1, 2, 3, 4}, {2, 4}, SameTest -> Equal]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("SubsetQ[{1, 2, 3}, {2, 5}, SameTest -> Equal]").unwrap(),
      "False"
    );
    // Approximate-equality test.
    assert_eq!(
      interpret(
        "SubsetQ[{1, 2, 3}, {1.0, 2.0}, SameTest -> (Abs[#1 - #2] < 0.001 &)]"
      )
      .unwrap(),
      "True"
    );
    // The test is applied as f[super, sub]; Greater is asymmetric.
    assert_eq!(
      interpret("SubsetQ[{5}, {3}, SameTest -> Greater]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("SubsetQ[{3}, {5}, SameTest -> Greater]").unwrap(),
      "False"
    );
    // Option may also be given as a singleton list.
    assert_eq!(
      interpret("SubsetQ[{1, 2, 3}, {2, 3}, {SameTest -> Equal}]").unwrap(),
      "True"
    );
  }
}

mod option_q {
  use super::*;

  #[test]
  fn rule() {
    assert_eq!(interpret("OptionQ[a -> True]").unwrap(), "True");
  }

  #[test]
  fn rule_delayed() {
    assert_eq!(interpret("OptionQ[a :> True]").unwrap(), "True");
  }

  #[test]
  fn list_of_rules() {
    assert_eq!(interpret("OptionQ[{a -> 1, b -> 2}]").unwrap(), "True");
  }

  #[test]
  fn not_option() {
    assert_eq!(interpret("OptionQ[3]").unwrap(), "False");
  }
}

mod fold_list {
  use super::*;

  #[test]
  fn two_arg_times() {
    assert_eq!(
      interpret("FoldList[Times, {1, 2, 3}]").unwrap(),
      "{1, 2, 6}"
    );
  }

  #[test]
  fn two_arg_plus() {
    assert_eq!(
      interpret("FoldList[Plus, {1, 2, 3, 4}]").unwrap(),
      "{1, 3, 6, 10}"
    );
  }

  #[test]
  fn two_arg_fold() {
    assert_eq!(interpret("Fold[Plus, {1, 2, 3, 4}]").unwrap(), "10");
  }

  #[test]
  fn fold_empty_list_unevaluated() {
    // Fold[f, {}] is unevaluated in Wolfram Language
    assert_eq!(interpret("Fold[Plus, {}]").unwrap(), "Fold[Plus, {}]");
  }

  #[test]
  fn fold_non_list_head() {
    // Fold should thread through any non-list head.
    assert_eq!(
      interpret("Fold[f, x, g[a, b, c]]").unwrap(),
      "f[f[f[x, a], b], c]"
    );
  }

  #[test]
  fn fold_two_arg_non_list_head() {
    assert_eq!(
      interpret("Fold[f, g[a, b, c, d]]").unwrap(),
      "f[f[f[a, b], c], d]"
    );
  }

  #[test]
  fn fold_list_non_list_head() {
    // FoldList wraps the result in the original head.
    assert_eq!(
      interpret("FoldList[f, x, g[a, b, c]]").unwrap(),
      "g[x, f[x, a], f[f[x, a], b], f[f[f[x, a], b], c]]"
    );
  }

  #[test]
  fn fold_list_two_arg_non_list_head() {
    assert_eq!(
      interpret("FoldList[f, g[a, b, c, d]]").unwrap(),
      "g[a, f[a, b], f[f[a, b], c], f[f[f[a, b], c], d]]"
    );
  }

  #[test]
  fn fold_list_numeric_non_list() {
    assert_eq!(
      interpret("FoldList[Plus, 0, g[1, 2, 3]]").unwrap(),
      "g[0, 1, 3, 6]"
    );
  }

  #[test]
  fn fold_operator_form() {
    // Fold[f][list] == Fold[f, list]: the operator appends the list.
    assert_eq!(interpret("Fold[f][{1, 2, 3}]").unwrap(), "f[f[1, 2], 3]");
    assert_eq!(
      interpret("Fold[f][{a, b, c, d}]").unwrap(),
      "f[f[f[a, b], c], d]"
    );
    assert_eq!(interpret("Fold[Plus][{1, 2, 3, 4}]").unwrap(), "10");
    // Single element returns it unchanged; empty list echoes the 2-arg form.
    assert_eq!(interpret("Fold[f][{x}]").unwrap(), "x");
    assert_eq!(interpret("Fold[f][{}]").unwrap(), "Fold[f, {}]");
  }

  #[test]
  fn fold_list_operator_form() {
    assert_eq!(
      interpret("FoldList[f][{1, 2, 3}]").unwrap(),
      "{1, f[1, 2], f[f[1, 2], 3]}"
    );
    assert_eq!(
      interpret("FoldList[Plus][{1, 2, 3, 4}]").unwrap(),
      "{1, 3, 6, 10}"
    );
  }

  #[test]
  fn fold_bare_operator_stays_unevaluated() {
    assert_eq!(interpret("Fold[f]").unwrap(), "Fold[f]");
    assert_eq!(interpret("FoldList[f]").unwrap(), "FoldList[f]");
  }

  #[test]
  fn fold_operator_maps_over_lists() {
    assert_eq!(
      interpret("Map[Fold[Plus], {{1, 2}, {3, 4, 5}}]").unwrap(),
      "{3, 12}"
    );
  }
}

mod sequence_fold {
  use super::*;

  #[test]
  fn fold_list_two_history_plus() {
    assert_eq!(
      interpret("SequenceFoldList[Plus, {0, 1}, {1, 2, 3, 4}]").unwrap(),
      "{0, 1, 2, 5, 10, 19}"
    );
  }

  #[test]
  fn fold_returns_last_element() {
    assert_eq!(
      interpret("SequenceFold[Plus, {0, 1}, {1, 2, 3, 4}]").unwrap(),
      "19"
    );
  }

  #[test]
  fn fold_list_symbolic_function() {
    assert_eq!(
      interpret("SequenceFoldList[f, {x1, x2}, {a, b}]").unwrap(),
      "{x1, x2, f[x1, x2, a], f[x2, f[x1, x2, a], b]}"
    );
  }

  #[test]
  fn single_history_element() {
    // n = 1 reduces to an ordinary FoldList.
    assert_eq!(
      interpret("SequenceFoldList[f, {x1}, {a, b}]").unwrap(),
      "{x1, f[x1, a], f[f[x1, a], b]}"
    );
  }

  #[test]
  fn three_history_elements() {
    assert_eq!(
      interpret("SequenceFoldList[Plus, {1, 2, 3}, {10, 20}]").unwrap(),
      "{1, 2, 3, 16, 41}"
    );
  }

  #[test]
  fn k_argument_widens_window() {
    // k = 4 with n = 2 feeds f a sliding window of two a-values per step.
    assert_eq!(
      interpret("SequenceFoldList[f, {x1, x2}, {a, b, c, d}, 4]").unwrap(),
      "{x1, x2, f[x1, x2, a, b], f[x2, f[x1, x2, a, b], b, c], \
       f[f[x1, x2, a, b], f[x2, f[x1, x2, a, b], b, c], c, d]}"
    );
  }

  #[test]
  fn k_argument_fold_value() {
    assert_eq!(
      interpret("SequenceFold[Plus, {0, 1}, {1, 1, 1, 1}, 3]").unwrap(),
      "12"
    );
  }

  #[test]
  fn pure_function_with_three_slots() {
    assert_eq!(
      interpret("SequenceFoldList[#1 + #2 + #3 &, {0, 1}, {1, 2, 3}]").unwrap(),
      "{0, 1, 2, 5, 10}"
    );
  }

  // A non-list 2nd or 3rd argument emits ::invl (under the calling function's
  // own name) and stays unevaluated, matching wolframscript.
  #[test]
  fn non_list_argument_stays_unevaluated() {
    assert_eq!(
      interpret("SequenceFold[f, x, {1, 2, 3}]").unwrap(),
      "SequenceFold[f, x, {1, 2, 3}]"
    );
    assert_eq!(
      interpret("SequenceFold[f, {x, y}, 5]").unwrap(),
      "SequenceFold[f, {x, y}, 5]"
    );
    assert_eq!(
      interpret("SequenceFoldList[f, x, {1, 2, 3}]").unwrap(),
      "SequenceFoldList[f, x, {1, 2, 3}]"
    );
  }
}

mod split_with_test {
  use super::*;

  #[test]
  fn less() {
    assert_eq!(
      interpret("Split[{1, 5, 6, 3, 6, 1, 6, 3, 4, 5, 4}, Less]").unwrap(),
      "{{1, 5, 6}, {3, 6}, {1, 6}, {3, 4, 5}, {4}}"
    );
  }
}

mod first_position {
  use super::*;

  // HoldRest holds only the default: the pattern, predicate and level are
  // evaluated, and the default only when it is returned.
  #[test]
  fn only_the_default_is_held() {
    assert_eq!(
      interpret("n = 3; FirstPosition[{1, 2, 3}, n]").unwrap(),
      "{3}"
    );
    assert_eq!(interpret("n = 3; FirstCase[{1, 2, 3}, n]").unwrap(), "3");
    assert_eq!(
      interpret(
        "n = 2; FirstPosition[{{1, 2}, {3, 4}}, n + 1, Missing[], {n}]"
      )
      .unwrap(),
      "{2, 1}"
    );
    let r = interpret_with_stdout(
      "{FirstPosition[{1, 2, 3}, 7, Print[\"d\"]; 0], \
       FirstCase[{1, 2, 3}, 7, Print[\"y\"]; 0], \
       SelectFirst[{1, 2}, # > 5 &, Print[\"z\"]; 1], \
       FirstCase[{1, 2, 3}, 2, Print[\"never\"]; 0]}",
    )
    .unwrap();
    assert_eq!(r.result, "{0, 0, 1, 2}");
    assert_eq!(r.stdout, "d\ny\nz\n");
  }

  #[test]
  fn simple() {
    assert_eq!(interpret("FirstPosition[{a, b, c, d}, c]").unwrap(), "{3}");
  }

  #[test]
  fn nested() {
    assert_eq!(
      interpret("FirstPosition[{{a, a, b}, {b, a, a}, {a, b, a}}, b]").unwrap(),
      "{1, 3}"
    );
  }

  #[test]
  fn not_found() {
    assert_eq!(
      interpret("FirstPosition[{a, b, c}, z]").unwrap(),
      "Missing[NotFound]"
    );
  }

  // Regression: the old matcher only recursed into `Expr::List`, so it
  // couldn't find `x^2` inside `1 + x^2` (a `Plus` expression). Recurse
  // into FunctionCall args and BinaryOp operands as well.
  #[test]
  fn inside_plus_expression() {
    assert_eq!(
      interpret("FirstPosition[{1 + x^2, 5, x^4, a + (1 + x^2)^2}, x^2]")
        .unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn inside_function_call() {
    // Looks inside `f[..., y, ...]` to locate `y` at position {1, 2}.
    assert_eq!(
      interpret("FirstPosition[{f[x, y, z], g[a]}, y]").unwrap(),
      "{1, 2}"
    );
  }

  // An association element's position is reported by its key, {Key[k]}.
  #[test]
  fn association_value() {
    assert_eq!(
      interpret("FirstPosition[<|a -> 1, b -> 2, c -> 2|>, 2]").unwrap(),
      "{Key[b]}"
    );
  }

  #[test]
  fn association_pattern() {
    assert_eq!(
      interpret("FirstPosition[<|a -> 1, b -> 2|>, _?EvenQ]").unwrap(),
      "{Key[b]}"
    );
  }

  #[test]
  fn association_no_match_default() {
    assert_eq!(
      interpret(r#"FirstPosition[<|a -> 1, b -> 3|>, _?EvenQ, "none"]"#)
        .unwrap(),
      "none"
    );
  }

  // Keys and integer indices mix in nested positions.
  #[test]
  fn association_nested_paths() {
    assert_eq!(
      interpret("FirstPosition[{<|a -> 1, b -> 2|>}, 2]").unwrap(),
      "{1, Key[b]}"
    );
    assert_eq!(
      interpret("FirstPosition[<|a -> {1, 2}, b -> 3|>, 2]").unwrap(),
      "{Key[a], 2}"
    );
  }
}

mod ranked {
  use super::*;

  #[test]
  fn ranked_max() {
    assert_eq!(
      interpret("RankedMax[{482, 17, 181, -12}, 2]").unwrap(),
      "181"
    );
  }

  #[test]
  fn ranked_min() {
    assert_eq!(
      interpret("RankedMin[{482, 17, 181, -12}, 2]").unwrap(),
      "17"
    );
  }

  #[test]
  fn ranked_min_negative_index() {
    // RankedMin[list, -n] gives the n-th largest element.
    assert_eq!(
      interpret("RankedMin[{3, 1, 4, 1, 5, 9, 2}, -2]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("RankedMin[{3, 1, 4, 1, 5, 9, 2}, -1]").unwrap(),
      "9"
    );
  }

  #[test]
  fn ranked_max_negative_index() {
    // RankedMax[list, -n] gives the n-th smallest element.
    assert_eq!(
      interpret("RankedMax[{3, 1, 4, 1, 5, 9, 2}, -1]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("RankedMax[{3, 1, 4, 1, 5, 9, 2}, -3]").unwrap(),
      "2"
    );
  }

  // RankedMax/RankedMin of an association rank its values.
  #[test]
  fn ranked_max_min_association() {
    assert_eq!(
      interpret("RankedMax[<|\"a\" -> 1, \"b\" -> 5, \"c\" -> 3|>, 1]")
        .unwrap(),
      "5"
    );
    assert_eq!(
      interpret("RankedMax[<|\"a\" -> 1, \"b\" -> 5, \"c\" -> 3|>, 2]")
        .unwrap(),
      "3"
    );
    assert_eq!(
      interpret("RankedMin[<|\"a\" -> 1, \"b\" -> 5, \"c\" -> 3|>, 1]")
        .unwrap(),
      "1"
    );
    assert_eq!(
      interpret("RankedMin[<|\"a\" -> 1, \"b\" -> 5, \"c\" -> 3|>, 2]")
        .unwrap(),
      "3"
    );
  }
}

mod quantile {
  use super::*;

  #[test]
  fn single() {
    assert_eq!(
      interpret("Quantile[{1, 2, 3, 4, 5, 6, 7}, 1/4]").unwrap(),
      "2"
    );
  }

  #[test]
  fn multiple() {
    assert_eq!(
      interpret("Quantile[{1, 2, 3, 4, 5, 6, 7}, {1/4, 3/4}]").unwrap(),
      "{2, 6}"
    );
  }
}

mod range {
  use super::*;

  // A bound or step that is no number leaves Range unevaluated with
  // Range::range — it used to stop the evaluation outright ("argument
  // must be numeric"; Demonstration 1DAnd2DSingularWavefronts).
  #[test]
  fn non_numeric_spec_reports_range() {
    clear_state();
    for (code, out) in [
      ("Range[0, 1, f[x]]", "Range[0, 1, f[x]]"),
      ("Range[a, b, c]", "Range[a, b, c]"),
      ("Range[1, b]", "Range[1, b]"),
    ] {
      let r = woxi::interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, out);
      assert_eq!(
        r.warnings,
        vec![format!(
          "Range::range: Range specification in {out} does not have appropriate bounds."
        )]
      );
    }
    assert_eq!(
      interpret("Range[x, x + 3]").unwrap(),
      "{x, 1 + x, 2 + x, 3 + x}"
    );
  }

  #[test]
  fn range_single() {
    assert_eq!(interpret("Range[5]").unwrap(), "{1, 2, 3, 4, 5}");
  }

  #[test]
  fn range_min_max() {
    assert_eq!(interpret("Range[3, 7]").unwrap(), "{3, 4, 5, 6, 7}");
  }

  #[test]
  fn range_with_step() {
    assert_eq!(interpret("Range[1, 10, 2]").unwrap(), "{1, 3, 5, 7, 9}");
  }

  #[test]
  fn range_negative_step() {
    assert_eq!(interpret("Range[5, 1, -1]").unwrap(), "{5, 4, 3, 2, 1}");
  }

  #[test]
  fn range_rational_step() {
    assert_eq!(
      interpret("Range[0, 2, 1/3]").unwrap(),
      "{0, 1/3, 2/3, 1, 4/3, 5/3, 2}"
    );
  }

  #[test]
  fn range_rational_step_half() {
    assert_eq!(
      interpret("Range[0, 2, 1/2]").unwrap(),
      "{0, 1/2, 1, 3/2, 2}"
    );
  }

  #[test]
  fn range_integer_steps_not_dividing_the_span() {
    assert_eq!(interpret("Range[10, 1, -3]").unwrap(), "{10, 7, 4, 1}");
    assert_eq!(interpret("Range[-7, 0, 2]").unwrap(), "{-7, -5, -3, -1}");
    assert_eq!(interpret("Range[1, 10, 4]").unwrap(), "{1, 5, 9}");
    assert_eq!(interpret("Range[-1, -10, -4]").unwrap(), "{-1, -5, -9}");
  }

  #[test]
  fn range_integer_step_away_from_max_is_empty() {
    assert_eq!(interpret("Range[0, -5]").unwrap(), "{}");
    assert_eq!(interpret("Range[1, 10, -1]").unwrap(), "{}");
    assert_eq!(interpret("Range[10, 1, 2]").unwrap(), "{}");
  }

  #[test]
  fn range_integer_zero_step() {
    assert_eq!(interpret("Range[2, 2, 0]").unwrap(), "{2}");
  }

  #[test]
  fn range_integer_past_machine_bounds() {
    assert_eq!(
      interpret("Range[-9000000000000000000, 9000000000000000000]").unwrap(),
      "Range[-9000000000000000000, 9000000000000000000]"
    );
  }

  #[test]
  fn range_from_zero() {
    assert_eq!(interpret("Range[0]").unwrap(), "{}");
  }

  #[test]
  fn range_negative_to_positive() {
    assert_eq!(interpret("Range[-2, 2]").unwrap(), "{-2, -1, 0, 1, 2}");
  }

  #[test]
  fn range_too_many_args() {
    clear_state();
    let result = interpret_with_stdout("Range[2, 12, 3, 1]").unwrap();
    assert_eq!(result.result, "Range[2, 12, 3, 1]");
    assert_eq!(result.warnings.len(), 1);
    assert!(result.warnings[0].contains(
      "Range::argb: Range called with 4 arguments; between 1 and 3 arguments are expected."
    ));
  }

  #[test]
  fn range_no_args() {
    clear_state();
    let result = interpret_with_stdout("Range[]").unwrap();
    assert_eq!(result.result, "Range[]");
    assert_eq!(result.warnings.len(), 1);
    assert!(result.warnings[0].contains(
      "Range::argb: Range called with 0 arguments; between 1 and 3 arguments are expected."
    ));
  }

  #[test]
  fn range_symbolic_endpoints_shift() {
    assert_eq!(
      interpret("Range[a, a + 5]").unwrap(),
      "{a, 1 + a, 2 + a, 3 + a, 4 + a, 5 + a}"
    );
  }

  #[test]
  fn range_symbolic_endpoints_with_coefficient() {
    assert_eq!(
      interpret("Range[2 a, 2 a + 3]").unwrap(),
      "{2*a, 1 + 2*a, 2 + 2*a, 3 + 2*a}"
    );
  }

  #[test]
  fn range_symbolic_endpoints_with_step() {
    assert_eq!(
      interpret("Range[a, a + 5, 2]").unwrap(),
      "{a, 2 + a, 4 + a}"
    );
  }

  #[test]
  fn range_symbolic_empty() {
    assert_eq!(interpret("Range[a, a - 1]").unwrap(), "{}");
  }

  #[test]
  fn range_fully_symbolic_unevaluated() {
    assert_eq!(interpret("Range[a, b]").unwrap(), "Range[a, b]");
  }
}

mod intersection_sorting {
  use super::*;

  #[test]
  fn intersection_sorts_result() {
    assert_eq!(interpret("Intersection[{c, b, a}]").unwrap(), "{a, b, c}");
  }

  #[test]
  fn intersection_sorts_numeric() {
    assert_eq!(
      interpret("Intersection[{1000, 100, 10, 1}, {1, 5, 10, 15}]").unwrap(),
      "{1, 10}"
    );
  }
}

mod contains_only {
  use super::*;

  #[test]
  fn contains_only_true() {
    assert_eq!(
      interpret("ContainsOnly[{1, 2, 3}, {1, 2, 3, 4}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn contains_only_false() {
    assert_eq!(
      interpret("ContainsOnly[{1, 2, 3}, {1, 2}]").unwrap(),
      "False"
    );
  }

  // With SameTest -> Equal, numeric equality replaces structural identity,
  // so 1.0 is "contained" in a set holding 1.
  #[test]
  fn contains_only_with_same_test_equal() {
    assert_eq!(
      interpret("ContainsOnly[{a, 1.0}, {1, a, b}, {SameTest -> Equal}]")
        .unwrap(),
      "True"
    );
  }

  // Without SameTest, 1.0 and 1 aren't structurally equal, so the call is
  // False.
  #[test]
  fn contains_only_without_same_test() {
    assert_eq!(
      interpret("ContainsOnly[{a, 1.0}, {1, a, b}]").unwrap(),
      "False"
    );
  }
}

mod take_while {
  use super::*;

  #[test]
  fn take_while_list() {
    assert_eq!(
      interpret("TakeWhile[{1, 2, 3, 4, 1}, # < 3 &]").unwrap(),
      "{1, 2}"
    );
  }

  // On an association, the predicate tests the values and the leading run of
  // key->value pairs is kept.
  #[test]
  fn take_while_association() {
    assert_eq!(
      interpret("TakeWhile[<|a -> 1, b -> 2, c -> 5|>, # < 3 &]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }

  #[test]
  fn take_while_association_all() {
    assert_eq!(
      interpret("TakeWhile[<|a -> 1, b -> 2, c -> 5|>, # < 10 &]").unwrap(),
      "<|a -> 1, b -> 2, c -> 5|>"
    );
  }

  #[test]
  fn take_while_association_none() {
    assert_eq!(
      interpret("TakeWhile[<|a -> 5, b -> 2|>, # < 3 &]").unwrap(),
      "<||>"
    );
  }

  // TakeWhile works on any head, preserving it; the rebuilt expression is
  // evaluated (an unknown head stays symbolic).
  #[test]
  fn function_call_head_is_preserved() {
    assert_eq!(
      interpret("TakeWhile[f[2, 4, 1, 6], EvenQ]").unwrap(),
      "f[2, 4]"
    );
    assert_eq!(
      interpret("TakeWhile[g[2, 4, 6], EvenQ]").unwrap(),
      "g[2, 4, 6]"
    );
  }

  #[test]
  fn atomic_argument_emits_normal() {
    for (input, call) in [
      ("TakeWhile[5, EvenQ]", "TakeWhile[5, EvenQ]"),
      ("TakeWhile[x, EvenQ]", "TakeWhile[x, EvenQ]"),
      (r#"TakeWhile["str", EvenQ]"#, "TakeWhile[str, EvenQ]"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call);
      let msgs = woxi::get_captured_messages_raw();
      let expected = format!(
        "TakeWhile::normal: Nonatomic expression expected at position 1 in {call}."
      );
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?}, got {msgs:?}"
      );
    }
  }

  #[test]
  fn nonatomic_inputs_do_not_emit_normal() {
    clear_state();
    assert_eq!(interpret("TakeWhile[{2, 4, 1}, EvenQ]").unwrap(), "{2, 4}");
    assert_eq!(interpret("TakeWhile[f[2, 1], EvenQ]").unwrap(), "f[2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("::normal")),
      "unexpected normal message: {msgs:?}"
    );
  }
}

mod length_while {
  use super::*;

  #[test]
  fn length_while_basic() {
    assert_eq!(
      interpret("LengthWhile[{1, 2, 3, 4, 5}, # < 3 &]").unwrap(),
      "2"
    );
  }

  #[test]
  fn length_while_none() {
    assert_eq!(interpret("LengthWhile[{1, 2, 3}, # > 5 &]").unwrap(), "0");
  }

  #[test]
  fn length_while_all() {
    assert_eq!(interpret("LengthWhile[{1, 2, 3}, # < 5 &]").unwrap(), "3");
  }

  // LengthWhile counts the leading run of an association's values.
  #[test]
  fn length_while_association() {
    assert_eq!(
      interpret("LengthWhile[<|a -> 1, b -> 2, c -> 5|>, # < 3 &]").unwrap(),
      "2"
    );
  }
}

mod take_largest_by {
  use super::*;

  #[test]
  fn take_largest_by_abs() {
    assert_eq!(
      interpret("TakeLargestBy[{-1, -2, -3, 4, 5}, Abs, 2]").unwrap(),
      "{5, 4}"
    );
  }

  // On an association, f ranks the values and the result keeps the matching
  // key->value pairs, ordered largest-first.
  #[test]
  fn take_largest_by_association() {
    assert_eq!(
      interpret("TakeLargestBy[<|a -> 3, b -> 1, c -> 2|>, # &, 2]").unwrap(),
      "<|a -> 3, c -> 2|>"
    );
  }

  #[test]
  fn take_largest_by_association_with_function() {
    assert_eq!(
      interpret(
        "TakeLargestBy[<|\"x\" -> 5, \"y\" -> 2, \"z\" -> 8|>, Abs, 2]"
      )
      .unwrap(),
      "<|z -> 8, x -> 5|>"
    );
  }

  // Operator form: TakeLargestBy[f, n][list].
  #[test]
  fn operator_form() {
    assert_eq!(
      interpret("TakeLargestBy[Abs, 2][{-3, 1, -8, 4}]").unwrap(),
      "{-8, 4}"
    );
  }

  #[test]
  fn operator_stays_inert() {
    assert_eq!(
      interpret("TakeLargestBy[Abs, 2]").unwrap(),
      "TakeLargestBy[Abs, 2]"
    );
  }
}

mod take_smallest_by {
  use super::*;

  #[test]
  fn take_smallest_by_abs() {
    assert_eq!(
      interpret("TakeSmallestBy[{-1, -2, -3, 4, 5}, Abs, 2]").unwrap(),
      "{-1, -2}"
    );
  }

  // Operator form: TakeSmallestBy[f, n][list].
  #[test]
  fn operator_form() {
    assert_eq!(
      interpret("TakeSmallestBy[Abs, 2][{-3, 1, -8, 4}]").unwrap(),
      "{1, -3}"
    );
  }

  #[test]
  fn take_smallest_by_association() {
    assert_eq!(
      interpret("TakeSmallestBy[<|a -> 3, b -> 1, c -> 2|>, # &, 2]").unwrap(),
      "<|b -> 1, c -> 2|>"
    );
  }

  #[test]
  fn take_smallest_by_association_with_function() {
    assert_eq!(
      interpret("TakeSmallestBy[<|a -> -3, b -> 1, c -> 2|>, Abs, 1]").unwrap(),
      "<|b -> 1|>"
    );
  }
}

mod pick {
  use super::*;

  #[test]
  fn pick_basic() {
    assert_eq!(
      interpret("Pick[{a, b, c}, {False, True, False}]").unwrap(),
      "{b}"
    );
  }

  #[test]
  fn pick_nested() {
    assert_eq!(
      interpret("Pick[f[g[1, 2], h[3, 4]], {{True, False}, {False, True}}]")
        .unwrap(),
      "f[g[1], h[4]]"
    );
  }

  #[test]
  fn pick_with_pattern() {
    assert_eq!(
      interpret("Pick[{a, b, c, d, e}, {1, 2, 3.5, 4, 5.5}, _Integer]")
        .unwrap(),
      "{a, b, d}"
    );
  }

  // On an association, the selector list is parallel to the values; the
  // matching key->value pairs are kept as a sub-association.
  #[test]
  fn pick_association_boolean() {
    assert_eq!(
      interpret("Pick[<|a -> 1, b -> 2, c -> 3|>, {True, False, True}]")
        .unwrap(),
      "<|a -> 1, c -> 3|>"
    );
  }

  #[test]
  fn pick_association_none() {
    assert_eq!(
      interpret("Pick[<|a -> 1, b -> 2|>, {False, False}]").unwrap(),
      "<||>"
    );
  }

  // The pattern form keeps entries whose selector matches.
  #[test]
  fn pick_association_with_pattern() {
    assert_eq!(
      interpret("Pick[<|a -> 1, b -> 2, c -> 3|>, {1, 0, 1}, 1]").unwrap(),
      "<|a -> 1, c -> 3|>"
    );
  }

  // Pick operates on any head, not only Lists; the result keeps the first
  // argument's head and the selector's own head is irrelevant.
  #[test]
  fn pick_non_list_head() {
    assert_eq!(
      interpret("Pick[f[1, 2, 3], f[True, False, True]]").unwrap(),
      "f[1, 3]"
    );
    assert_eq!(
      interpret("Pick[g[a, b, c, d], g[1, 0, 1, 0], 1]").unwrap(),
      "g[a, c]"
    );
  }

  #[test]
  fn pick_mismatched_heads() {
    // Only structure/length matter — the selector head need not match.
    assert_eq!(
      interpret("Pick[f[1, 2, 3], {True, False, True}]").unwrap(),
      "f[1, 3]"
    );
    assert_eq!(
      interpret("Pick[{1, 2, 3}, f[True, False, True]]").unwrap(),
      "{1, 3}"
    );
    assert_eq!(
      interpret("Pick[f[1, 2, 3], g[True, False, True]]").unwrap(),
      "f[1, 3]"
    );
  }

  #[test]
  fn pick_non_list_head_nested() {
    assert_eq!(
      interpret("Pick[f[a, {b, c}, d], f[1, {1, 0}, 0], 1]").unwrap(),
      "f[a, {b}]"
    );
  }
}

mod rest_nonlist {
  use super::*;

  #[test]
  fn rest_plus() {
    assert_eq!(interpret("Rest[a + b + c]").unwrap(), "b + c");
  }

  #[test]
  fn rest_error_atomic() {
    // wolframscript emits Rest::normal and returns the call unevaluated
    // (verified 2026-06-12); the old hard-error behavior diverged.
    assert_eq!(interpret("Rest[x]").unwrap(), "Rest[x]");
  }

  #[test]
  fn rest_error_empty() {
    assert_eq!(interpret("Rest[{}]").unwrap(), "Rest[{}]");
  }

  #[test]
  fn rest_single_element_evaluates() {
    // Rest[Times[a, b]] should return b (not Times[b])
    assert_eq!(interpret("Rest[Times[a, b]]").unwrap(), "b");
  }

  #[test]
  fn rest_binary_op_power() {
    // Issue #79: Rest should work on BinaryOp expressions (Power)
    assert_eq!(interpret("Rest[a^b]").unwrap(), "b");
  }

  #[test]
  fn first_binary_op_power() {
    // Issue #79: First should work on BinaryOp expressions
    assert_eq!(interpret("First[a^b]").unwrap(), "a");
  }

  #[test]
  fn last_binary_op_power() {
    assert_eq!(interpret("Last[a^b]").unwrap(), "b");
  }

  // A curried call `f[a][b, c]` is an ordinary compound expression whose
  // head is `f[a]`.
  #[test]
  fn element_access_on_curried_calls() {
    assert_eq!(
      interpret(
        "{First[f[a][b, c]], Last[f[a][b, c]], Rest[f[a][b, c]], \
          Most[f[a][b, c]], First[f[a][], 0]}"
      )
      .unwrap(),
      "{b, c, f[a][c], f[a][b], 0}"
    );
  }

  #[test]
  fn first_rule() {
    // First on a Rule returns the LHS (head is Rule, first arg is LHS).
    assert_eq!(interpret("First[x -> a]").unwrap(), "x");
  }

  #[test]
  fn last_rule() {
    assert_eq!(interpret("Last[x -> a]").unwrap(), "a");
  }

  #[test]
  fn first_rule_delayed() {
    assert_eq!(interpret("First[x :> a]").unwrap(), "x");
  }

  #[test]
  fn first_comparison() {
    // Discovered via a random Wolfram Demonstration whose Manipulate body
    // called First[deq] on a differential equation deq (an Equal
    // expression) to pull out its left-hand side. Equal[a, b] is a normal
    // 2-arg expression like any other, so First should return `a`.
    assert_eq!(interpret("First[x + y == 3]").unwrap(), "x + y");
  }

  #[test]
  fn last_comparison() {
    assert_eq!(interpret("Last[x + y == 3]").unwrap(), "3");
  }

  #[test]
  fn rest_comparison() {
    // Rest[Equal[x, y]] is Equal[y], and a single-argument Equal
    // auto-evaluates to True.
    assert_eq!(interpret("Rest[x == y]").unwrap(), "True");
  }

  #[test]
  fn most_comparison() {
    // Same auto-evaluation as `rest_comparison`, from the other end.
    assert_eq!(interpret("Most[x == y]").unwrap(), "True");
  }

  #[test]
  fn first_mixed_inequality_chain() {
    // A mixed chain `a < b <= c` is Inequality[a, Less, b, LessEqual, c],
    // so its first element is still the leading operand.
    assert_eq!(interpret("First[a < b <= c]").unwrap(), "a");
  }
}

mod level {
  use super::*;

  #[test]
  fn level_atoms() {
    assert_eq!(
      interpret("Level[a + b ^ 3 * f[2 x ^ 2], {-1}]").unwrap(),
      "{a, b, 3, 2, x, 2}"
    );
  }

  #[test]
  fn level_positive() {
    assert_eq!(
      interpret("Level[{{{{a}}}}, 3]").unwrap(),
      "{{a}, {{a}}, {{{a}}}}"
    );
  }

  #[test]
  fn level_negative() {
    assert_eq!(interpret("Level[{{{{a}}}}, -4]").unwrap(), "{{{{a}}}}");
  }

  #[test]
  fn level_negative_empty() {
    assert_eq!(interpret("Level[{{{{a}}}}, -5]").unwrap(), "{}");
  }

  #[test]
  fn level_range_with_zero() {
    assert_eq!(
      interpret("Level[h0[h1[h2[h3[a]]]], {0, -1}]").unwrap(),
      "{a, h3[a], h2[h3[a]], h1[h2[h3[a]]], h0[h1[h2[h3[a]]]]}"
    );
  }

  #[test]
  fn level_heads_list() {
    assert_eq!(
      interpret("Level[{{{{a}}}}, 3, Heads -> True]").unwrap(),
      "{List, List, List, {a}, {{a}}, {{{a}}}}"
    );
  }

  #[test]
  fn level_heads_expr() {
    assert_eq!(
      interpret("Level[x^2 + y^3, 3, Heads -> True]").unwrap(),
      "{Plus, Power, x, 2, x^2, Power, y, 3, y^3}"
    );
  }

  #[test]
  fn level_curried_heads() {
    assert_eq!(
      interpret("Level[f[g[h]][x], {-1}, Heads -> True]").unwrap(),
      "{f, g, h, x}"
    );
  }

  #[test]
  fn level_curried_heads_range() {
    assert_eq!(
      interpret("Level[f[g[h]][x], {-2, -1}, Heads -> True]").unwrap(),
      "{f, g, h, g[h], x, f[g[h]][x]}"
    );
  }
}

mod median_extended {
  use super::*;

  #[test]
  fn median_matrix() {
    assert_eq!(
      interpret("Median[{{100, 1, 10, 50}, {-1, 1, -2, 2}}]").unwrap(),
      "{99/2, 1, 4, 26}"
    );
  }
}

mod linear_recurrence {
  use super::*;

  // Fewer initial values than kernel entries, an empty kernel, or kernel
  // entries that do not fit the initial values: LinearRecurrence::invd and
  // the call unevaluated (this used to panic on a subtraction overflow).
  #[test]
  fn incompatible_dimensions_emit_invd() {
    for (code, k, i) in [
      ("LinearRecurrence[{1, 1}, {1}, {2, 3}]", "{1, 1}", "{1}"),
      ("LinearRecurrence[{1, 1}, {}, 3]", "{1, 1}", "{}"),
      ("LinearRecurrence[{1, 1}, {1}, 1]", "{1, 1}", "{1}"),
      ("LinearRecurrence[{}, {1}, 3]", "{}", "{1}"),
      ("LinearRecurrence[{{1, 2}}, {3}, 3]", "{{1, 2}}", "{3}"),
      (
        "LinearRecurrence[{{1, 2}, {3, 4}}, {1}, {2, 3}]",
        "{{1, 2}, {3, 4}}",
        "{1}",
      ),
      (
        "LinearRecurrence[{{{1, 1}, {1, 0}}}, {{1, 0, 0}}, 4]",
        "{{{1, 1}, {1, 0}}}",
        "{{1, 0, 0}}",
      ),
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, code, "{code}");
      assert_eq!(
        result.warnings,
        vec![format!(
          "LinearRecurrence::invd: The arguments {k} and {i} in {code} have incompatible dimensions."
        )],
        "{code}"
      );
    }
  }

  // More initial values than kernel entries are all kept.
  #[test]
  fn extra_initial_values() {
    assert_eq!(
      interpret("LinearRecurrence[{1, 1}, {1, 2, 3}, 5]").unwrap(),
      "{1, 2, 3, 5, 8}"
    );
    assert_eq!(
      interpret("LinearRecurrence[{2, 3}, {1, 1, 1}, {2, 4}]").unwrap(),
      "{1, 1, 5}"
    );
  }

  // Matrix kernel entries act on vector or matrix values by Dot.
  #[test]
  fn matrix_kernel() {
    assert_eq!(
      interpret("LinearRecurrence[{{{1, 1}, {1, 0}}}, {{1, 0}}, 4]").unwrap(),
      "{{1, 0}, {1, 1}, {2, 1}, {3, 2}}"
    );
    assert_eq!(
      interpret(
        "LinearRecurrence[{{{1, 1}, {1, 0}}, {{0, 1}, {1, 0}}}, {{1, 0}, {0, 1}}, 4]"
      )
      .unwrap(),
      "{{1, 0}, {0, 1}, {1, 1}, {3, 1}}"
    );
    assert_eq!(
      interpret("LinearRecurrence[{{{1, 1}, {1, 0}}}, {{{1, 0}, {0, 1}}}, 3]")
        .unwrap(),
      "{{{1, 0}, {0, 1}}, {{1, 1}, {1, 0}}, {{2, 1}, {1, 1}}}"
    );
    // A scalar kernel scales vector values.
    assert_eq!(
      interpret("LinearRecurrence[{1, x}, {{1, 0}, {0, 1}}, 4]").unwrap(),
      "{{1, 0}, {0, 1}, {x, 1}, {x, 1 + x}}"
    );
  }

  #[test]
  fn fibonacci_sequence() {
    assert_eq!(
      interpret("LinearRecurrence[{1, 1}, {1, 1}, 10]").unwrap(),
      "{1, 1, 2, 3, 5, 8, 13, 21, 34, 55}"
    );
  }

  #[test]
  fn range_slice() {
    assert_eq!(
      interpret("LinearRecurrence[{1, 1}, {1, 1}, {3, 5}]").unwrap(),
      "{2, 3, 5}"
    );
  }

  #[test]
  fn single_element() {
    assert_eq!(
      interpret("LinearRecurrence[{1, 1}, {1, 1}, {6}]").unwrap(),
      "{8}"
    );
  }

  #[test]
  fn tribonacci() {
    assert_eq!(
      interpret("LinearRecurrence[{1, 1, 1}, {1, 1, 1}, 8]").unwrap(),
      "{1, 1, 1, 3, 5, 9, 17, 31}"
    );
  }
}

mod range_real {
  use super::*;

  #[test]
  fn range_real_start() {
    assert_eq!(interpret("Range[1.0, 2.3]").unwrap(), "{1., 2.}");
  }

  #[test]
  fn range_real_step() {
    assert_eq!(interpret("Range[1.0, 2.3, .5]").unwrap(), "{1., 1.5, 2.}");
  }

  // wolframscript counts a ratio (max - min)/step one rounding step under
  // an integer as that integer, rounds min + k*step once, and ends on max
  // itself when the last element passes it.
  #[test]
  fn range_machine_count_and_last_element() {
    assert_eq!(
      interpret(
        "r = Range[-0.8, 3.8, 0.01]; \
         InputForm[{Length[r], r[[231]], Last[r], Last[Range[3.8, -0.8, -0.01]]}]"
      )
      .unwrap(),
      "InputForm[{461, 1.5, 3.8, -0.8}]"
    );
    assert_eq!(
      interpret(
        "InputForm[{Range[0.3, 0.1, -0.1], Range[-1, 0, 0.1][[-2 ;;]], \
         Length[Range[0, 9999999999/10000000000, 0.1]], \
         Length[Range[0, 0.9999999999999996, 0.1]]}]"
      )
      .unwrap(),
      "InputForm[{{0.3, 0.19999999999999998, 0.1}, {-0.09999999999999995, 0.}, \
       10, 10}]"
    );
  }

  // Elements are computed as min + k*step, not by repeated addition, so an
  // inexact step does not compound rounding error. (wolframscript parity)
  #[test]
  fn range_float_step_no_accumulated_error() {
    assert_eq!(
      interpret("Range[1, 2, 0.3]").unwrap(),
      "{1., 1.3, 1.6, 1.9}"
    );
    // The last element is exactly 11., not 10.999999999999996.
    assert_eq!(
      interpret("Range[10, 11, 0.1]").unwrap(),
      "{10., 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7, 10.8, 10.9, 11.}"
    );
    // k*step reproduces wolframscript's per-element rounding exactly.
    assert_eq!(
      interpret("Range[0, 1, 0.1]").unwrap(),
      "{0., 0.1, 0.2, 0.30000000000000004, 0.4, 0.5, 0.6000000000000001, \
       0.7000000000000001, 0.8, 0.9, 1.}"
    );
  }

  #[test]
  fn range_symbolic_pi() {
    assert_eq!(
      interpret("Range[0, 2 Pi, Pi/4]").unwrap(),
      "{0, Pi/4, Pi/2, (3*Pi)/4, Pi, (5*Pi)/4, (3*Pi)/2, (7*Pi)/4, 2*Pi}"
    );
  }

  #[test]
  fn range_symbolic_pi_sixth() {
    assert_eq!(
      interpret("Range[0, Pi, Pi/6]").unwrap(),
      "{0, Pi/6, Pi/3, Pi/2, (2*Pi)/3, (5*Pi)/6, Pi}"
    );
  }

  #[test]
  fn range_symbolic_sqrt() {
    assert_eq!(
      interpret("Range[Sqrt[2], 5 Sqrt[2], Sqrt[2]]").unwrap(),
      "{Sqrt[2], 2*Sqrt[2], 3*Sqrt[2], 4*Sqrt[2], 5*Sqrt[2]}"
    );
  }

  // Numeric contagion: Range[start, stop, di] is computed as start + k*di.
  // When `di` (or `start` itself) is an inexact machine real, every
  // element becomes inexact — including k=0, since `start + 0*di` still
  // numericizes `start` via arithmetic with an inexact operand. Regression
  // test: the first element used to stay exact/symbolic while the rest
  // became machine reals.
  #[test]
  fn range_symbolic_start_inexact_step_first_element_numericized() {
    assert_eq!(
      interpret("Range[Pi/4, 2 Pi - Pi/4, (2 Pi/4)//N]").unwrap(),
      "{0.7853981633974483, 2.356194490192345, 3.9269908169872414, \
       5.497787143782138}"
    );
  }

  #[test]
  fn range_integer_start_inexact_step_numericized() {
    assert_eq!(
      interpret("Range[1, 5, 1.0]").unwrap(),
      "{1., 2., 3., 4., 5.}"
    );
  }

  // Regression test: an exact Rational start (not just Integer/symbolic)
  // with an inexact step used to leave the first element as the untouched
  // Rational `1/2` instead of numericizing it to `0.5` — this exercises
  // the plain f64 fallback path (both min and step have a numeric value,
  // so `has_symbolic` is false) rather than the symbolic-endpoint path.
  #[test]
  fn range_rational_start_inexact_step_numericized() {
    assert_eq!(
      interpret("Range[1/2, 5, 0.5]").unwrap(),
      "{0.5, 1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5, 5.}"
    );
  }

  #[test]
  fn range_zero_start_inexact_step_numericized() {
    assert_eq!(
      interpret("Range[0, 2 Pi, Pi/3.]").unwrap(),
      "{0., 1.0471975511965976, 2.0943951023931953, 3.141592653589793, \
       4.1887902047863905, 5.235987755982988, 6.283185307179586}"
    );
  }

  #[test]
  fn range_symbolic_pi_start_inexact_step_numericized() {
    assert_eq!(
      interpret("Range[Pi, 2 Pi, 0.5]").unwrap(),
      "{3.141592653589793, 3.641592653589793, 4.141592653589793, \
       4.641592653589793, 5.141592653589793, 5.641592653589793, \
       6.141592653589793}"
    );
  }

  // `max`/`stop` never affects exactness, only where the range terminates:
  // an exact start with an exact step stays exact even when stop is Real.
  #[test]
  fn range_exact_start_step_inexact_stop_stays_exact() {
    assert_eq!(
      interpret("Range[Pi/4, 5.0, 1]").unwrap(),
      "{Pi/4, 1 + Pi/4, 2 + Pi/4, 3 + Pi/4, 4 + Pi/4}"
    );
  }

  // An unbound symbol has no numeric value, so N[] leaves it unchanged —
  // numericizing the first element is a no-op here.
  #[test]
  fn range_unbound_symbol_start_inexact_step() {
    assert_eq!(
      interpret("Range[a, a + 5, 1.]").unwrap(),
      "{a, 1. + a, 2. + a, 3. + a, 4. + a, 5. + a}"
    );
  }

  // Start already past stop with an exact step: still empty, not affected
  // by the contagion fix (regression guard for the ratio-based counting
  // path staying correct).
  #[test]
  fn range_real_start_past_stop_empty() {
    assert_eq!(interpret("Range[3.5, Pi, 1]").unwrap(), "{}");
  }

  // Off-by-one regression (found via the "Maurer Rose Chords" Wolfram
  // Demonstration, which sweeps angles with exactly this idiom):
  // `Range[Pi/n, 2 Pi - Pi/n, 2 Pi/n]` is mathematically exactly `n`
  // evenly-spaced points, but computing `(max - min) / step` through
  // `Pi`-based machine reals used to land a hair under the exact integer
  // step count for several `n` — e.g. `Length[Range[Pi/360, 2 Pi -
  // Pi/360, 2 Pi/360]]` silently returned 359, dropping the sweep's last
  // point. Checked across a spread of `n`, not just the one that first
  // exposed it, since only some values were affected (8, 16, 300 and 360
  // under-counted by one; the others already happened to round the right
  // way).
  #[test]
  fn range_pi_sweep_count_matches_n_for_every_n() {
    for n in [
      3, 6, 7, 8, 12, 16, 20, 60, 120, 180, 200, 300, 359, 360, 361,
    ] {
      let code = format!("Length[Range[Pi/{n}, 2 Pi - Pi/{n}, 2 Pi/{n}]]");
      assert_eq!(
        interpret(&code).unwrap(),
        n.to_string(),
        "Range[Pi/{n}, 2 Pi - Pi/{n}, 2 Pi/{n}] must have exactly {n} points"
      );
    }
  }

  // Same rounding tolerance, exercised through the separate
  // fully-symbolic-endpoint path (an unbound `a` leaves `min`/`max`
  // without a numeric value, so only the `(max - min) / step` ratio gets
  // evaluated to determine the count).
  #[test]
  fn range_pi_sweep_count_matches_n_with_symbolic_endpoint() {
    assert_eq!(
      interpret("Length[Range[a, a + 2 Pi - 2 Pi/360, 2 Pi/360]]").unwrap(),
      "360"
    );
  }
}

mod delete_duplicates_with_test {
  use super::*;

  #[test]
  fn delete_duplicates_parity_test() {
    assert_eq!(
      interpret("DeleteDuplicates[{1, 2, 3, 4, 5}, Mod[#1 - #2, 2] == 0 &]")
        .unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn delete_duplicates_test_keeps_first_seen() {
    assert_eq!(
      interpret("DeleteDuplicates[{3, 1, 2, 3, 4, 5}, Mod[#1 - #2, 2] == 0 &]")
        .unwrap(),
      "{3, 2}"
    );
  }

  #[test]
  fn delete_duplicates_test_equal_is_passthrough() {
    assert_eq!(
      interpret("DeleteDuplicates[{1, 2, 3, 4, 5, 6, 7}, #1 == #2 &]").unwrap(),
      "{1, 2, 3, 4, 5, 6, 7}"
    );
  }

  // On an association, deduplicate by value keeping the first key per value.
  #[test]
  fn delete_duplicates_association() {
    assert_eq!(
      interpret("DeleteDuplicates[<|a -> 1, b -> 1, c -> 2, d -> 2, e -> 1|>]")
        .unwrap(),
      "<|a -> 1, c -> 2|>"
    );
  }

  #[test]
  fn delete_duplicates_association_all_distinct() {
    assert_eq!(
      interpret("DeleteDuplicates[<|a -> 1, b -> 2, c -> 3|>]").unwrap(),
      "<|a -> 1, b -> 2, c -> 3|>"
    );
  }

  #[test]
  fn delete_duplicates_association_with_test() {
    assert_eq!(
      interpret(
        "DeleteDuplicates[<|a -> 2, b -> 4, c -> 3|>, EvenQ[#1 - #2] &]"
      )
      .unwrap(),
      "<|a -> 2, c -> 3|>"
    );
  }
}

mod delete_duplicates_heads_and_atoms {
  use super::*;

  // DeleteDuplicates works on any head, preserving it, then evaluating the
  // rebuilt expression (Plus reduces; an unknown head stays symbolic).
  #[test]
  fn function_call_head_is_preserved() {
    assert_eq!(
      interpret("DeleteDuplicates[f[1, 2, 2, 3]]").unwrap(),
      "f[1, 2, 3]"
    );
    assert_eq!(
      interpret("DeleteDuplicates[g[1, 1, 2, 3, 3]]").unwrap(),
      "g[1, 2, 3]"
    );
  }

  #[test]
  fn plus_head_is_evaluated() {
    assert_eq!(
      interpret("DeleteDuplicates[a + b + b + c]").unwrap(),
      "a + 2*b + c"
    );
  }

  #[test]
  fn function_call_head_with_test() {
    assert_eq!(
      interpret("DeleteDuplicates[f[3, 1, 3], Greater]").unwrap(),
      "f[3, 3]"
    );
  }

  #[test]
  fn atomic_argument_emits_normal() {
    for (input, call) in [
      ("DeleteDuplicates[5]", "DeleteDuplicates[5]"),
      ("DeleteDuplicates[x]", "DeleteDuplicates[x]"),
      (r#"DeleteDuplicates["str"]"#, "DeleteDuplicates[str]"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call);
      let msgs = woxi::get_captured_messages_raw();
      let expected = format!(
        "DeleteDuplicates::normal: Nonatomic expression expected at position 1 in {call}."
      );
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?}, got {msgs:?}"
      );
    }
  }

  #[test]
  fn nonatomic_inputs_do_not_emit_normal() {
    clear_state();
    assert_eq!(
      interpret("DeleteDuplicates[{1, 2, 2, 3}]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(interpret("DeleteDuplicates[f[1, 1]]").unwrap(), "f[1]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("::normal")),
      "unexpected normal message: {msgs:?}"
    );
  }
}

mod delete_deep {
  use super::*;

  #[test]
  fn delete_multi_part_index() {
    assert_eq!(
      interpret("Delete[{{a, b}, {c, d}}, {2, 1}]").unwrap(),
      "{{a, b}, {d}}"
    );
  }

  #[test]
  fn delete_multiple_positions() {
    assert_eq!(
      interpret("Delete[{a, b, c, d}, {{1}, {3}}]").unwrap(),
      "{b, d}"
    );
  }

  #[test]
  fn delete_deep_position_into_atom_errors() {
    // {1, 2} descends into element `a`, which has no parts. wolframscript
    // emits Delete::partw and returns the expression unevaluated.
    // Regression for mathics list/eol.py:346.
    assert_eq!(
      interpret("Delete[{a, b, c, d}, {1, 2}]").unwrap(),
      "Delete[{a, b, c, d}, {1, 2}]"
    );
  }

  // Regression: `{3, 0}` deletes the head of the 3rd element. Removing a
  // head leaves a Sequence that the outer FunctionCall flattens, so
  // `Delete[f[a, b, u + v, c], {3, 0}]` → `f[a, b, u, v, c]`, matching
  // wolframscript.
  #[test]
  fn delete_nested_head_splices_into_parent() {
    assert_eq!(
      interpret("Delete[f[a, b, u + v, c], {3, 0}]").unwrap(),
      "f[a, b, u, v, c]"
    );
  }

  #[test]
  fn delete_head_at_top_level_returns_sequence() {
    // Top-level head deletion of f[a,b,c] produces a Sequence that
    // renders as its spliced args — same as wolframscript's display.
    assert_eq!(interpret("Delete[f[a, b, c], 0]").unwrap(), "abc");
  }

  // Delete addresses operator expressions by their FullForm parts and
  // re-evaluates the result: x^2 = Power[x, 2], so deleting part 1 leaves
  // Power[2] = 2 and deleting part 2 leaves Power[x] = x.
  #[test]
  fn delete_power_parts() {
    assert_eq!(interpret("Delete[x^2, 1]").unwrap(), "2");
    assert_eq!(interpret("Delete[x^2, 2]").unwrap(), "x");
    assert_eq!(interpret("Delete[x^2, {2}]").unwrap(), "x");
    // Deleting both parts leaves Power[] = 1.
    assert_eq!(interpret("Delete[x^2, {{1}, {2}}]").unwrap(), "1");
  }

  // The result of a deletion is re-evaluated: a - b = Plus[a, Times[-1, b]],
  // and deleting part 2 leaves Plus[a] = a (previously left as Plus[a]).
  #[test]
  fn delete_reevaluates_result() {
    assert_eq!(interpret("Delete[a - b, 2]").unwrap(), "a");
    assert_eq!(interpret("Delete[a + b, 1]").unwrap(), "b");
  }
}

mod extract_multi {
  use super::*;

  #[test]
  fn extract_multiple_positions() {
    assert_eq!(
      interpret("Extract[{{a, b}, {c, d}}, {{1}, {2, 2}}]").unwrap(),
      "{{a, b}, d}"
    );
  }

  #[test]
  fn extract_with_head_multi() {
    // Extract[expr, positions, h] wraps each result with h
    assert_eq!(
      interpret("Extract[{a, {b, c}, d}, {{2, 1}, {3}}, f]").unwrap(),
      "{f[b], f[d]}"
    );
  }

  #[test]
  fn extract_with_head_single_position() {
    assert_eq!(interpret("Extract[{a, b, c}, {2}, f]").unwrap(), "f[b]");
  }

  #[test]
  fn extract_with_head_nested() {
    assert_eq!(
      interpret("Extract[{{a, b}, {c, d}}, {1, 2}, g]").unwrap(),
      "g[b]"
    );
  }

  #[test]
  fn extract_with_head_multiple_flat() {
    assert_eq!(
      interpret("Extract[{a, b, c, d}, {{1}, {3}}, f]").unwrap(),
      "{f[a], f[c]}"
    );
  }

  #[test]
  fn extract_with_head_preserves_order() {
    assert_eq!(
      interpret("Extract[{10, 20, 30, 40}, {{1}, {4}, {2}}, f]").unwrap(),
      "{f[10], f[40], f[20]}"
    );
  }
}

mod matrix_constructors {
  use super::*;

  #[test]
  fn diamond_matrix_2() {
    assert_eq!(
      interpret("DiamondMatrix[2]").unwrap(),
      "{{0, 0, 1, 0, 0}, {0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}, {0, 0, 1, 0, 0}}"
    );
  }

  #[test]
  fn disk_matrix_2() {
    assert_eq!(
      interpret("DiskMatrix[2]").unwrap(),
      "{{0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}}"
    );
  }
}

mod part_list_index {
  use super::*;

  #[test]
  fn part_with_list_index() {
    assert_eq!(interpret("{a, b, c, d}[[{1, 3, 3}]]").unwrap(), "{a, c, c}");
  }

  #[test]
  fn part_with_list_index_function_call() {
    assert_eq!(
      interpret("Part[{a, b, c, d}, {1, 3, 3}]").unwrap(),
      "{a, c, c}"
    );
  }

  #[test]
  fn list_index_out_of_range_fails_atomically() {
    use woxi::interpret_with_stdout;
    // A single out-of-range position fails the whole spec with one
    // Part::partw naming the full index list — not a partial result.
    let r = interpret_with_stdout("{a, b, c}[[{1, 5}]]").unwrap();
    assert_eq!(r.result, "{a, b, c}[[{1, 5}]]");
    assert!(
      r.warnings[0]
        .contains("Part::partw: Part {1, 5} of {a, b, c} does not exist.")
    );
    // Order of the failing index does not matter.
    let r2 = interpret_with_stdout("{a, b, c}[[{5, 1}]]").unwrap();
    assert_eq!(r2.result, "{a, b, c}[[{5, 1}]]");
  }

  #[test]
  fn part_messages_quote_the_expression_in_output_form() {
    use woxi::interpret_with_stdout;
    // Strings without quotes, products with spaces, fractions in 2D.
    for (input, message) in [
      (
        r#"f[a + b, "x"][[3]]"#,
        "Part::partw: Part 3 of f[a + b, x] does not exist.",
      ),
      (
        "{a*b, -x}[[4]]",
        "Part::partw: Part 4 of {a b, -x} does not exist.",
      ),
      (
        r#"{"a", "b"}[[2 ;; 5]]"#,
        "Part::take: Cannot take positions 2 through 5 in {a, b}.",
      ),
      (
        r#"{1/2, "s"}[[5]]"#,
        "                        1\n\
         Part::partw: Part 5 of {-, s} does not exist.\n\
         \x20                       2",
      ),
    ] {
      let r = interpret_with_stdout(input).unwrap();
      assert!(
        r.warnings.iter().any(|w| w.contains(message)),
        "{input}: {:?}",
        r.warnings
      );
    }
  }

  #[test]
  fn list_index_preserves_head() {
    // expr[[{positions}]] keeps the head of expr, not List.
    assert_eq!(interpret("f[a, b, c][[{1, 3}]]").unwrap(), "f[a, c]");
    assert_eq!(
      interpret("g[a, b, c, d][[{2, 4, 1}]]").unwrap(),
      "g[b, d, a]"
    );
    assert_eq!(interpret("(x -> y)[[{1, 2}]]").unwrap(), "x -> y");
    assert_eq!(interpret("(a + b + c)[[{1, 3}]]").unwrap(), "a + c");
    // A List stays a List.
    assert_eq!(interpret("{a, b, c}[[{1, 3}]]").unwrap(), "{a, c}");
  }
}

mod part_multi_index {
  use super::*;

  #[test]
  fn part_two_indices() {
    assert_eq!(interpret("Part[{a, {b, c}, d}, 2, 1]").unwrap(), "b");
  }

  #[test]
  fn part_two_indices_bracket_syntax() {
    assert_eq!(interpret("lst = {a, {b, c}, d}; lst[[2, 1]]").unwrap(), "b");
  }

  #[test]
  fn part_three_indices() {
    assert_eq!(
      interpret("Part[{{{a, b}, {c, d}}, {{e, f}, {g, h}}}, 1, 2, 1]").unwrap(),
      "c"
    );
  }

  #[test]
  fn part_multi_index_nested_matrix() {
    assert_eq!(
      interpret("Part[{{1, 2}, {3, 4}, {5, 6}}, 2, 2]").unwrap(),
      "4"
    );
  }

  #[test]
  fn part_multi_index_negative() {
    assert_eq!(interpret("Part[{{a, b}, {c, d}}, -1, -1]").unwrap(), "d");
  }

  #[test]
  fn part_multi_index_head() {
    assert_eq!(interpret("Part[{f[a, b], g[c, d]}, 2, 0]").unwrap(), "g");
  }

  #[test]
  fn part_rule_first() {
    // Part 1 of a Rule gives the pattern (left-hand side)
    assert_eq!(interpret("Part[a -> b, 1]").unwrap(), "a");
  }

  #[test]
  fn part_rule_second() {
    // Part 2 of a Rule gives the replacement (right-hand side)
    assert_eq!(interpret("Part[a -> b, 2]").unwrap(), "b");
  }

  #[test]
  fn part_list_head() {
    // Part 0 of a List gives the head "List"
    assert_eq!(interpret("Part[{a, b, c}, 0]").unwrap(), "List");
    assert_eq!(interpret("{a, b, c}[[0]]").unwrap(), "List");
  }

  #[test]
  fn part_rule_head() {
    // Part 0 of a Rule gives the head "Rule"
    assert_eq!(interpret("Part[a -> b, 0]").unwrap(), "Rule");
  }

  #[test]
  fn part_rule_negative_index() {
    // Part -1 of a Rule gives the last element (replacement)
    assert_eq!(interpret("Part[a -> b, -1]").unwrap(), "b");
  }

  #[test]
  fn part_rule_delayed_second() {
    // Part 2 of a RuleDelayed gives the replacement
    assert_eq!(interpret("Part[a :> b, 2]").unwrap(), "b");
  }

  #[test]
  fn part_rule_delayed_head() {
    assert_eq!(interpret("Part[a :> b, 0]").unwrap(), "RuleDelayed");
  }

  // Regression: `sym := call[...]` (SetDelayed) stores the call
  // unevaluated — a plain reference to `sym` re-evaluates it, and
  // `sym[[i]]`/`sym[[i, j]]` must match rather than reading the stored,
  // still-unevaluated call as the object to index (misreading its argument
  // count as the object's part depth).
  #[test]
  fn part_of_delayed_symbol_holding_a_call() {
    assert_eq!(
      interpret(
        "bar[x_] := {{x, x + 1}, {x + 2, x + 3}}; foo := bar[10]; foo[[2]]"
      )
      .unwrap(),
      "{12, 13}"
    );
    assert_eq!(
      interpret(
        "bar[x_] := {{x, x + 1}, {x + 2, x + 3}}; foo := bar[10]; foo[[2, 2]]"
      )
      .unwrap(),
      "13"
    );
  }

  #[test]
  fn part_atom_head() {
    // Part[atom, 0] returns the Head of the atom (fixes #88)
    assert_eq!(interpret("Part[False, 0]").unwrap(), "Symbol");
    assert_eq!(interpret("Part[True, 0]").unwrap(), "Symbol");
    assert_eq!(interpret("Part[x, 0]").unwrap(), "Symbol");
    assert_eq!(interpret("Part[42, 0]").unwrap(), "Integer");
    assert_eq!(interpret("Part[3.14, 0]").unwrap(), "Real");
    assert_eq!(interpret("(True && False)[[0]]").unwrap(), "Symbol");
    assert_eq!(interpret("False[[0]]").unwrap(), "Symbol");
  }

  #[test]
  fn part_string_is_atom() {
    // Strings are atoms in Wolfram Language — Part[string, n] for n ≠ 0
    // returns unevaluated (matching wolframscript behavior)
    assert_eq!(interpret(r#"Part["Alice", 0]"#).unwrap(), "String");
    // wolframscript displays the unevaluated Part with the string base
    // unquoted (OutputForm): Alice[[2]], not "Alice"[[2]]
    assert_eq!(interpret(r#"Part["Alice", 2]"#).unwrap(), "Alice[[2]]");
    // Multi-index Part that hits a string at intermediate depth:
    // Part spec is deeper than the object, so the entire Part stays unevaluated
    assert_eq!(
      interpret(r#"x = {{"Alice", 95}, {"Bob", 82}}; x[[1, 1, 2]]"#).unwrap(),
      "{{Alice, 95}, {Bob, 82}}[[1,1,2]]"
    );
  }

  #[test]
  fn part_multi_index_on_nested_list() {
    // Multi-index Part on a 3-level deep structure
    assert_eq!(
      interpret(
        "x = {{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}; {x[[1, 1, 2]], x[[1, 2, 2]]}"
      )
      .unwrap(),
      "{2, 4}"
    );
  }

  /// A chain of integer positions into a stored table reads the one cell it
  /// names, without copying the table: `m[[i]][[j]]` and `m[[i, j]]` behave
  /// alike, negative positions count from the end, and a position outside
  /// the table still leaves the expression unevaluated with its message.
  #[test]
  fn part_integer_chain_reads_one_cell() {
    assert_eq!(
      interpret(
        "m = {{1, 2, 3}, {4, 5, 6}}; \
         {m[[1]][[2]], m[[2, 3]], m[[-1]][[-1]], m[[-2]][[1]], m[[0]]}"
      )
      .unwrap(),
      "{2, 6, 6, 1, List}"
    );
    // Reading leaves the table itself untouched.
    assert_eq!(
      interpret("m = {{1, 2}, {3, 4}}; m[[1]][[2]]; m").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
    // Reading one cell of a wide table is not proportional to its width:
    // it used to copy the whole table on every read.
    assert_eq!(
      interpret(
        "big = Table[i*1000 + j, {i, 1, 3}, {j, 1, 2000}]; \
         Total[Table[big[[2]][[j]], {j, 1, 2000}]]"
      )
      .unwrap(),
      "6001000"
    );
  }

  #[test]
  fn part_all_from_list_of_rules() {
    // Extracting second element from each rule in a list
    assert_eq!(
      interpret("x = {a -> 1, b -> 2, c -> 3}; x[[All, 2]]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn part_all_first_from_list_of_rules() {
    // Extracting first element (pattern) from each rule in a list
    assert_eq!(
      interpret("x = {a -> 1, b -> 2, c -> 3}; x[[All, 1]]").unwrap(),
      "{a, b, c}"
    );
  }
}

mod part_span {
  use super::*;

  #[test]
  fn part_span_basic_bracket_syntax() {
    assert_eq!(interpret("{a, b, c, d, e}[[2;;4]]").unwrap(), "{b, c, d}");
  }

  #[test]
  fn part_span_implicit_end() {
    assert_eq!(
      interpret("Part[{a, b, c, d, e}, 2;;]").unwrap(),
      "{b, c, d, e}"
    );
  }

  #[test]
  fn part_span_implicit_start_and_end() {
    assert_eq!(
      interpret("Part[{a, b, c, d, e}, ;;]").unwrap(),
      "{a, b, c, d, e}"
    );
  }

  #[test]
  fn part_span_negative_end() {
    assert_eq!(
      interpret("Part[{a, b, c, d, e}, ;;-2]").unwrap(),
      "{a, b, c, d}"
    );
  }

  #[test]
  fn part_span_negative_step() {
    assert_eq!(
      interpret("Part[{a, b, c, d, e}, 5;;2;;-1]").unwrap(),
      "{e, d, c, b}"
    );
  }

  #[test]
  fn part_span_on_function_call_preserves_head() {
    assert_eq!(interpret("Part[f[a, b, c, d], 2;;3]").unwrap(), "f[b, c]");
  }

  #[test]
  fn part_span_nested_with_all() {
    assert_eq!(
      interpret("Part[{{a, b, c}, {d, e, f}}, All, 2;;3]").unwrap(),
      "{{b, c}, {e, f}}"
    );
  }

  // Span prints in head form in OutputForm — wolframscript 15's OutputForm
  // (bare echo, Print) shows Span[5, 2], never the ;; operator. Verified:
  // Print[5 ;; 2] gives Span[5, 2], Hold[l[[5 ;; 2]]] gives
  // Hold[l[[Span[5, 2]]]].
  #[test]
  fn span_prints_in_head_form() {
    assert_eq!(interpret("5 ;; 2").unwrap(), "Span[5, 2]");
    assert_eq!(interpret("1 ;; 10 ;; 2").unwrap(), "Span[1, 10, 2]");
    assert_eq!(interpret(";;").unwrap(), "Span[1, All]");
    assert_eq!(
      interpret("Hold[l[[5 ;; 2]]]").unwrap(),
      "Hold[l[[Span[5, 2]]]]"
    );
  }

  // Span prints with the ;; operator in InputForm — wolframscript 15's
  // ToString[5 ;; 2, InputForm] gives "5 ;; 2", the Part echo gives
  // {...}[[5 ;; 2]], but a FullForm wrapper keeps the head form.
  #[test]
  fn span_prints_operator_in_input_form() {
    assert_eq!(
      interpret("ToString[(5 ;; 2), InputForm]").unwrap(),
      "5 ;; 2"
    );
    assert_eq!(
      interpret("ToString[(1 ;; 10 ;; 2), InputForm]").unwrap(),
      "1 ;; 10 ;; 2"
    );
    assert_eq!(interpret("ToString[(;;), InputForm]").unwrap(), "1 ;; All");
    assert_eq!(
      interpret("ToString[(Hold[l[[5 ;; 2]]]), InputForm]").unwrap(),
      "Hold[l[[5 ;; 2]]]"
    );
    // Nested Span argument is parenthesized on re-render.
    assert_eq!(
      interpret("ToString[Span[1, Span[2, 3]], InputForm]").unwrap(),
      "1 ;; (2 ;; 3)"
    );
  }

  // A Part base that prints with a top-level operator keeps its parens so
  // the printed form re-parses to the same tree: `(a /. b :> c)[[1]]` must
  // not print as `a /. b :> c[[1]]` (which re-parses as Part of `c`).
  #[test]
  fn part_base_operator_expression_keeps_parens() {
    assert_eq!(
      interpret("ToString[Hold[(a /. b :> c)[[1]]], InputForm]").unwrap(),
      "Hold[(a /. b :> c)[[1]]]"
    );
    assert_eq!(
      interpret("ToString[Hold[(a + b)[[1]]], InputForm]").unwrap(),
      "Hold[(a + b)[[1]]]"
    );
    assert_eq!(
      interpret("ToString[Hold[(f /@ l)[[1]]], InputForm]").unwrap(),
      "Hold[(f /@ l)[[1]]]"
    );
    // The evaluation itself picks the replaced expression's part.
    assert_eq!(interpret("({9, 8} /. 8 -> 5)[[1]]").unwrap(), "9");
    // Self-delimiting bases stay unparenthesized.
    assert_eq!(
      interpret("ToString[Hold[f[x][[1]]], InputForm]").unwrap(),
      "Hold[f[x][[1]]]"
    );
  }

  // The unevaluated echo shows the Span in head form — wolframscript 15
  // prints {a, b, c, d, e}[[Span[5, 2]]] and never uses the ;; operator
  // in output (verified directly; the previous ;; expectation encoded a
  // Woxi-only display).
  #[test]
  fn part_span_invalid_range_stays_unevaluated() {
    assert_eq!(
      interpret("Part[{a, b, c, d, e}, 5;;2]").unwrap(),
      "{a, b, c, d, e}[[Span[5, 2]]]"
    );
  }

  #[test]
  fn part_span_invalid_range_with_step_stays_unevaluated() {
    assert_eq!(
      interpret("Part[{a, b, c, d, e}, 5;;2;;1]").unwrap(),
      "{a, b, c, d, e}[[Span[5, 2, 1]]]"
    );
  }

  #[test]
  fn part_span_implicit_start_end_with_step() {
    // Regression: ";; ;; 2" (implicit start and end with step) used to fail
    // because whitespace skipping caused `!(";"|"=")` lookahead to falsely
    // reject the first `;;`.
    assert_eq!(
      interpret("Range[10][[;; ;; 2]]").unwrap(),
      "{1, 3, 5, 7, 9}"
    );
  }

  #[test]
  fn part_span_implicit_start_end_with_step_no_spaces() {
    // Regression: ";;;;2" used to fail for the same reason.
    assert_eq!(interpret("Range[10][[;;;;2]]").unwrap(), "{1, 3, 5, 7, 9}");
  }

  #[test]
  fn part_span_start_implicit_end_with_step() {
    // Regression: "1 ;; ;; 2" (explicit start, implicit end, step) used to fail.
    assert_eq!(
      interpret("Range[10][[1 ;; ;; 2]]").unwrap(),
      "{1, 3, 5, 7, 9}"
    );
  }

  // ── Adjacent-reverse empty span  —  wolframscript semantics ────────
  #[test]
  fn part_adjacent_reverse_span_returns_empty_list() {
    // `{a, b, c, d, e}[[-1;;-2]]` normalizes to `5;;4` — end == start - 1 —
    // which wolframscript treats as an empty result.
    assert_eq!(interpret("{a, b, c, d, e}[[-1;;-2]]").unwrap(), "{}");
    assert_eq!(interpret("{a, b, c, d, e}[[4;;3]]").unwrap(), "{}");
  }

  #[test]
  fn part_adjacent_reverse_span_folds_empty_plus_to_zero() {
    // `Plus[a, b, c, d][[-1;;-2]]` returns `Plus[]`, which folds to `0`.
    assert_eq!(interpret("(a+b+c+d)[[-1;;-2]]").unwrap(), "0");
  }

  #[test]
  fn part_adjacent_reverse_span_folds_empty_times_to_one() {
    assert_eq!(interpret("(a*b*c)[[-1;;-2]]").unwrap(), "1");
  }
}

mod join_level_spec {
  use super::*;

  #[test]
  fn level_1_is_default() {
    assert_eq!(
      interpret("Join[{a, b}, {c, d}, 1]").unwrap(),
      "{a, b, c, d}"
    );
  }

  #[test]
  fn level_2_basic() {
    assert_eq!(
      interpret("Join[{{a, b}, {c, d}}, {{e, f}, {g, h}}, 2]").unwrap(),
      "{{a, b, e, f}, {c, d, g, h}}"
    );
  }

  #[test]
  fn level_2_ragged() {
    assert_eq!(
      interpret("Join[{{1, 2}, {3}}, {{4, 5}, {6, 7}}, 2]").unwrap(),
      "{{1, 2, 4, 5}, {3, 6, 7}}"
    );
  }

  #[test]
  fn level_2_unequal_outer_lengths() {
    // When second list has fewer rows, only available rows are joined
    assert_eq!(
      interpret("Join[{{1, 2}, {3, 4}}, {{5, 6}}, 2]").unwrap(),
      "{{1, 2, 5, 6}, {3, 4}}"
    );
  }

  #[test]
  fn level_2_asymmetric_inner() {
    assert_eq!(
      interpret("Join[{{a, b}, {c, d}}, {{e}, {f}}, 2]").unwrap(),
      "{{a, b, e}, {c, d, f}}"
    );
  }

  #[test]
  fn level_3() {
    assert_eq!(
      interpret("Join[{{{a}}, {{b}}}, {{{c}}, {{d}}}, 3]").unwrap(),
      "{{{a, c}}, {{b, d}}}"
    );
  }

  #[test]
  fn level_1_numeric() {
    assert_eq!(
      interpret("Join[{1, 2, 3}, {4, 5, 6}, 1]").unwrap(),
      "{1, 2, 3, 4, 5, 6}"
    );
  }

  // A level-n join needs every argument nested deep enough. If the first
  // argument is too shallow (its parts become atomic before the level), the
  // call stays unevaluated (wolframscript emits Join::normal1).
  #[test]
  fn shallow_first_argument_unevaluated() {
    assert_eq!(
      interpret("Join[{1}, {2}, {3}, 2]").unwrap(),
      "Join[{1}, {2}, {3}, 2]"
    );
    assert_eq!(interpret("Join[{1}, {2}, 3]").unwrap(), "Join[{1}, {2}, 3]");
  }

  // An atomic first argument joins nothing: unevaluated, and silently.
  #[test]
  fn atomic_first_argument_unevaluated_without_message() {
    let r = interpret_with_stdout("{Join[3, 6, 7], Join[3, {1}, 2]}").unwrap();
    assert_eq!(r.result, "{Join[3, 6, 7], Join[3, {1}, 2]}");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }

  // If a later argument's parts are not Lists (wolframscript emits
  // Join::headsd), the call also stays unevaluated.
  #[test]
  fn mismatched_later_argument_unevaluated() {
    assert_eq!(
      interpret("Join[{{1, 2}}, {3}, 2]").unwrap(),
      "Join[{{1, 2}}, {3}, 2]"
    );
  }
}

mod join_non_list {
  use super::*;

  #[test]
  fn join_plus_heads() {
    assert_eq!(
      interpret("Join[a + b, c + d, e + f]").unwrap(),
      "a + b + c + d + e + f"
    );
  }

  /// A rule is an ordinary expression as far as Join is concerned, so
  /// joining one returns it unchanged. Demonstrations wrap a polygon's
  /// hole specification this way: `Polygon[Join[outer -> hole]]`.
  #[test]
  fn join_single_rule_is_the_rule() {
    assert_eq!(interpret("Join[a -> b]").unwrap(), "a -> b");
    assert_eq!(
      interpret("Join[{{0, 0}, {1, 0}} -> {{2, 2}}]").unwrap(),
      "{{0, 0}, {1, 0}} -> {{2, 2}}"
    );
    assert_eq!(interpret("Join[a :> b]").unwrap(), "a :> b");
  }

  #[test]
  fn join_mismatched_heads_stays_unevaluated() {
    // Different heads (Plus vs Times) can't be joined — wolframscript emits
    // Join::heads and returns the original call unchanged.
    assert_eq!(interpret("Join[a + b, c * d]").unwrap(), "Join[a + b, c*d]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Join::heads: Heads Plus and Times at positions 1 and 2 are expected to be the same."
      )),
      "expected Join::heads message, got {msgs:?}"
    );
  }

  #[test]
  fn join_heads_position_reported() {
    // Mismatched head at the third argument should be reported as
    // "positions 1 and 3", matching wolframscript.
    assert_eq!(
      interpret("Join[a + b, c + d, e * f]").unwrap(),
      "Join[a + b, c + d, e*f]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Join::heads: Heads Plus and Times at positions 1 and 3 are expected to be the same."
      )),
      "expected position 3 in Join::heads message, got {msgs:?}"
    );
  }

  #[test]
  fn join_list_vs_plus_emits_heads() {
    // Joining a Plus with a List must report the symbolic heads.
    assert_eq!(
      interpret("Join[a + b, {1, 2}]").unwrap(),
      "Join[a + b, {1, 2}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Join::heads: Heads Plus and List at positions 1 and 2 are expected to be the same."
      )),
      "expected Plus/List heads message, got {msgs:?}"
    );
  }

  #[test]
  fn most_non_list_head() {
    assert_eq!(interpret("Most[a + b + c]").unwrap(), "a + b");
  }

  #[test]
  fn riffle_cycling_separator() {
    assert_eq!(
      interpret("Riffle[{a, b, c, d, e, f}, {x, y, z}]").unwrap(),
      "{a, x, b, y, c, z, d, x, e, y, f}"
    );
  }

  #[test]
  fn riffle_same_length_lists() {
    assert_eq!(
      interpret("Riffle[{a, b, c}, {x, y, z}]").unwrap(),
      "{a, x, b, y, c, z}"
    );
  }

  #[test]
  fn riffle_every_n_simple() {
    assert_eq!(
      interpret("Riffle[{a, b, c, d, e, f, g}, x, 3]").unwrap(),
      "{a, b, x, c, d, x, e, f, x, g}"
    );
  }

  #[test]
  fn riffle_every_n_no_trailing_after_exhaustion() {
    // Length 6 with n=3: insert only where list still has elements
    assert_eq!(
      interpret("Riffle[{a, b, c, d, e, f}, x, 3]").unwrap(),
      "{a, b, x, c, d, x, e, f}"
    );
  }

  #[test]
  fn riffle_every_n_short_list() {
    assert_eq!(
      interpret("Riffle[{a, b, c, d}, x, 3]").unwrap(),
      "{a, b, x, c, d}"
    );
  }

  #[test]
  fn riffle_every_n_with_list_separator_cycles() {
    assert_eq!(
      interpret("Riffle[{a, b, c, d, e, f, g, h}, {x, y}, 3]").unwrap(),
      "{a, b, x, c, d, y, e, f, x, g, h}"
    );
  }

  #[test]
  fn riffle_triple_spec_negative_end() {
    // {a, -1, s} - b=-1 allows one trailing insert at end of output
    assert_eq!(
      interpret("Riffle[{a, b, c, d, e, f, g, h}, x, {3, -1, 3}]").unwrap(),
      "{a, b, x, c, d, x, e, f, x, g, h, x}"
    );
  }

  #[test]
  fn riffle_triple_spec_negative_end_short() {
    assert_eq!(
      interpret("Riffle[{a, b, c, d}, x, {3, -1, 3}]").unwrap(),
      "{a, b, x, c, d, x}"
    );
  }

  #[test]
  fn riffle_triple_spec_positive_end() {
    assert_eq!(
      interpret("Riffle[{a, b, c, d, e, f, g}, x, {3, 8, 3}]").unwrap(),
      "{a, b, x, c, d, x, e, f, g}"
    );
  }

  #[test]
  fn riffle_triple_spec_every_other() {
    assert_eq!(
      interpret("Riffle[{a, b, c, d, e, f}, x, {2, -1, 2}]").unwrap(),
      "{a, x, b, x, c, x, d, x, e, x, f, x}"
    );
  }

  #[test]
  fn thread_with_head() {
    assert_eq!(
      interpret("Thread[f[a + b + c], Plus]").unwrap(),
      "f[a] + f[b] + f[c]"
    );
  }

  #[test]
  fn thread_list_head_transposes() {
    // Thread over an expression whose head is List transposes:
    // Thread[{{a, b}, {c, d}}] -> {{a, c}, {b, d}}. The Demonstrations
    // color-wheel notebook relies on Thread[List[{colors}, {polygons}]]
    // pairing each color directive with its primitive.
    assert_eq!(
      interpret("Thread[{{1, 2}, {3, 4}}]").unwrap(),
      "{{1, 3}, {2, 4}}"
    );
    assert_eq!(
      interpret("Thread[List[{a, b}, {c, d}]]").unwrap(),
      "{{a, c}, {b, d}}"
    );
  }

  #[test]
  fn thread_list_head_repeats_non_list() {
    // Non-list elements are repeated across the threaded results.
    assert_eq!(
      interpret("Thread[{{1, 2}, x}]").unwrap(),
      "{{1, x}, {2, x}}"
    );
  }

  #[test]
  fn thread_list_head_without_sublists_unchanged() {
    assert_eq!(interpret("Thread[{a, b}]").unwrap(), "{a, b}");
  }

  #[test]
  fn thread_list_head_unequal_lengths_returns_unchanged() {
    // Wolfram emits Thread::tdlen and returns the expression unchanged.
    assert_eq!(
      interpret("Thread[{{1, 2}, {3, 4, 5}}]").unwrap(),
      "{{1, 2}, {3, 4, 5}}"
    );
  }

  #[test]
  fn thread_list_head_with_explicit_thread_head() {
    // Thread[{f[1, 2], f[3, 4]}, f] -> f[{1, 3}, {2, 4}]: elements with
    // the given head thread, and the result is wrapped in that head.
    assert_eq!(
      interpret("Thread[{f[1, 2], f[3, 4]}, f]").unwrap(),
      "f[{1, 3}, {2, 4}]"
    );
  }

  #[test]
  fn thread_comparison_geq() {
    // Thread[{a, b, c} >= 0] should produce {a >= 0, b >= 0, c >= 0}
    assert_eq!(
      interpret("Thread[{a, b, c} >= 0]").unwrap(),
      "{a >= 0, b >= 0, c >= 0}"
    );
  }

  #[test]
  fn thread_comparison_leq() {
    assert_eq!(
      interpret("Thread[{a, b} <= 5]").unwrap(),
      "{a <= 5, b <= 5}"
    );
  }

  #[test]
  fn thread_comparison_array_vars() {
    // Thread with Array-style variables
    assert_eq!(
      interpret("vars = Array[n, 3]; Thread[vars >= 0]").unwrap(),
      "{n[1] >= 0, n[2] >= 0, n[3] >= 0}"
    );
  }

  #[test]
  fn thread_rule() {
    // Thread[{a,b} -> {c,d}] should produce {a -> c, b -> d}
    assert_eq!(
      interpret("Thread[{a, b} -> {c, d}]").unwrap(),
      "{a -> c, b -> d}"
    );
  }

  #[test]
  fn thread_rule_delayed() {
    assert_eq!(
      interpret("Thread[{a, b} :> {c, d}]").unwrap(),
      "{a :> c, b :> d}"
    );
  }

  #[test]
  fn thread_rule_lhs_only() {
    // Thread[{a,b} -> c] should produce {a -> c, b -> c}
    assert_eq!(
      interpret("Thread[{a, b} -> c]").unwrap(),
      "{a -> c, b -> c}"
    );
  }

  #[test]
  fn thread_rule_rhs_only() {
    // Thread[a -> {c,d}] should produce {a -> c, a -> d}
    assert_eq!(
      interpret("Thread[a -> {c, d}]").unwrap(),
      "{a -> c, a -> d}"
    );
  }

  #[test]
  fn map_at_deep_position() {
    assert_eq!(
      interpret("MapAt[0&, {{1, 1}, {1, 1}}, {2, 1}]").unwrap(),
      "{{1, 1}, {0, 1}}"
    );
  }

  #[test]
  fn map_at_multiple_deep_positions() {
    assert_eq!(
      interpret("MapAt[f, {a, {b, c}}, {{2, 1}}]").unwrap(),
      "{a, {f[b], c}}"
    );
  }

  #[test]
  fn rotate_left_multi_dim() {
    assert_eq!(
      interpret("RotateLeft[{{a, b, c}, {d, e, f}, {g, h, i}}, {1, 2}]")
        .unwrap(),
      "{{f, d, e}, {i, g, h}, {c, a, b}}"
    );
  }

  #[test]
  fn rotate_right_multi_dim() {
    assert_eq!(
      interpret("RotateRight[{{a, b, c}, {d, e, f}, {g, h, i}}, {1, 2}]")
        .unwrap(),
      "{{h, i, g}, {b, c, a}, {e, f, d}}"
    );
  }

  #[test]
  fn levi_civita_tensor_list() {
    assert_eq!(
      interpret("LeviCivitaTensor[3, List]").unwrap(),
      "{{{0, 0, 0}, {0, 0, 1}, {0, -1, 0}}, {{0, 0, -1}, {0, 0, 0}, {1, 0, 0}}, {{0, 1, 0}, {-1, 0, 0}, {0, 0, 0}}}"
    );
  }

  #[test]
  fn levi_civita_tensor_sparse_2() {
    assert_eq!(
      interpret("LeviCivitaTensor[2]").unwrap(),
      "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 2}, {{2}, {1}}}, {1, -1}}]"
    );
  }

  #[test]
  fn levi_civita_tensor_sparse_3() {
    assert_eq!(
      interpret("LeviCivitaTensor[3]").unwrap(),
      "SparseArray[Automatic, {3, 3, 3}, 0, {1, {{0, 2, 4, 6}, {{2, 3}, {3, 2}, {1, 3}, {3, 1}, {1, 2}, {2, 1}}}, {1, -1, -1, 1, 1, -1}}]"
    );
  }

  #[test]
  fn levi_civita_tensor_normalize_matches_list() {
    assert_eq!(
      interpret("Normal[LeviCivitaTensor[3]]").unwrap(),
      interpret("LeviCivitaTensor[3, List]").unwrap()
    );
  }

  // Normal unwraps NumericArray / ByteArray to their underlying list.
  #[test]
  fn normal_of_numeric_array_unwraps_payload() {
    assert_eq!(
      interpret("Normal[NumericArray[{{1, 2}, {3, 4}}]]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }

  #[test]
  fn normal_of_byte_array_unwraps_payload() {
    assert_eq!(interpret("Normal[ByteArray[{4, 2}]]").unwrap(), "{4, 2}");
  }

  // `Order` on ByteArrays compares the decoded byte payload, not the
  // wrapping `ByteArray["<base64>"]` string. wolframscript:
  //   Order[ByteArray[{1, 99}], ByteArray[{2, 0}]] = 1
  // because the first byte 1 < 2, even though "AWM=" > "AgA=" lexically.
  #[test]
  fn order_byte_array_first_byte_smaller() {
    assert_eq!(
      interpret("Order[ByteArray[{1, 99}], ByteArray[{2, 0}]]").unwrap(),
      "1"
    );
  }

  #[test]
  fn order_byte_array_first_byte_larger() {
    assert_eq!(
      interpret("Order[ByteArray[{2, 0}], ByteArray[{1, 99}]]").unwrap(),
      "-1"
    );
  }

  #[test]
  fn order_byte_array_equal() {
    assert_eq!(
      interpret("Order[ByteArray[{1, 99}], ByteArray[{1, 99}]]").unwrap(),
      "0"
    );
  }

  #[test]
  fn order_byte_array_prefix_sorts_first() {
    // [1, 2] is a prefix of [1, 2, 3] so it sorts first → Order = 1.
    assert_eq!(
      interpret("Order[ByteArray[{1, 2}], ByteArray[{1, 2, 3}]]").unwrap(),
      "1"
    );
  }

  #[test]
  fn count_at_level() {
    assert_eq!(
      interpret("Count[{{a, a}, {a, a, a}, a}, a, {2}]").unwrap(),
      "5"
    );
  }

  #[test]
  fn apply_at_level_0() {
    assert_eq!(interpret("Apply[f, {a, b, c}, {0}]").unwrap(), "f[a, b, c]");
  }

  #[test]
  fn apply_at_level_1() {
    assert_eq!(
      interpret("Apply[f, {{1, 2}, {3, 4}}, {1}]").unwrap(),
      "{f[1, 2], f[3, 4]}"
    );
  }

  #[test]
  fn apply_at_level_1_mixed() {
    assert_eq!(
      interpret("Apply[f, {a + b, g[c, d, e * f], 3}, {1}]").unwrap(),
      "{f[a, b], f[c, d, e*f], 3}"
    );
  }

  #[test]
  fn apply_integer_level_is_one_to_n() {
    // Apply[f, expr, n] is equivalent to Apply[f, expr, {1, n}].
    assert_eq!(
      interpret("Apply[Plus, {{1, 2}, {3, 4}}, 1]").unwrap(),
      "{3, 7}"
    );
    // n == 0 → empty level range → no replacement.
    assert_eq!(
      interpret("Apply[f, {{a, b}, {c, d}}, 0]").unwrap(),
      "{{a, b}, {c, d}}"
    );
    assert_eq!(
      interpret("Apply[f, {{a, b}, {c, d}}, 2]").unwrap(),
      "{f[a, b], f[c, d]}"
    );
  }

  #[test]
  fn apply_infinity_level() {
    assert_eq!(
      interpret("Apply[Plus, {{1, 2, 3}, {4, 5, 6}}, Infinity]").unwrap(),
      "{6, 15}"
    );
  }

  #[test]
  fn reverse_level_1() {
    assert_eq!(
      interpret("Reverse[{{1, 2}, {3, 4}}, 1]").unwrap(),
      "{{3, 4}, {1, 2}}"
    );
  }

  #[test]
  fn reverse_level_2() {
    assert_eq!(
      interpret("Reverse[{{1, 2}, {3, 4}}, 2]").unwrap(),
      "{{2, 1}, {4, 3}}"
    );
  }

  #[test]
  fn reverse_level_1_2() {
    assert_eq!(
      interpret("Reverse[{{1, 2}, {3, 4}}, {1, 2}]").unwrap(),
      "{{4, 3}, {2, 1}}"
    );
  }

  // Reverse[expr, n] operates on any head, not only Lists.
  #[test]
  fn reverse_level_non_list_head() {
    assert_eq!(interpret("Reverse[f[a, b, c], 1]").unwrap(), "f[c, b, a]");
    assert_eq!(
      interpret("Reverse[g[{1, 2}, {3, 4}], 2]").unwrap(),
      "g[{2, 1}, {4, 3}]"
    );
  }

  #[test]
  fn reverse_level_association() {
    assert_eq!(
      interpret("Reverse[<|a -> 1, b -> 2|>, 1]").unwrap(),
      "<|b -> 2, a -> 1|>"
    );
  }

  // An atomic first argument is invalid: emit the `normal` message and leave
  // Reverse[atom, n] unevaluated (matching the 1-argument form).
  #[test]
  fn reverse_level_atom_unevaluated() {
    assert_eq!(interpret("Reverse[\"hi\", 1]").unwrap(), "Reverse[hi, 1]");
    assert_eq!(interpret("Reverse[5, 1]").unwrap(), "Reverse[5, 1]");
  }

  #[test]
  fn pad_left_non_list_head() {
    assert_eq!(
      interpret("PadLeft[x[a, b, c], 5]").unwrap(),
      "x[0, 0, a, b, c]"
    );
  }

  #[test]
  fn pad_right_non_list_head() {
    assert_eq!(
      interpret("PadRight[x[a, b, c], 5]").unwrap(),
      "x[a, b, c, 0, 0]"
    );
  }

  #[test]
  fn pad_right_cyclic_alignment() {
    // Cyclic padding aligns with position 0, not after the list end
    assert_eq!(
      interpret("PadRight[{1, 2, 3}, 7, {a, b}]").unwrap(),
      "{1, 2, 3, b, a, b, a}"
    );
    assert_eq!(
      interpret("PadRight[{1, 2}, 6, {a, b, c}]").unwrap(),
      "{1, 2, c, a, b, c}"
    );
  }

  #[test]
  fn pad_left_cyclic_alignment() {
    assert_eq!(
      interpret("PadLeft[{1, 2, 3}, 7, {a, b}]").unwrap(),
      "{b, a, b, a, 1, 2, 3}"
    );
  }

  // Named padding schemes extend the list itself. Verified against
  // wolframscript.
  #[test]
  fn pad_periodic_scheme() {
    assert_eq!(
      interpret(r#"PadLeft[{1, 2, 3}, 6, "Periodic"]"#).unwrap(),
      "{1, 2, 3, 1, 2, 3}"
    );
    assert_eq!(
      interpret(r#"PadRight[{1, 2, 3}, 7, "Periodic"]"#).unwrap(),
      "{1, 2, 3, 1, 2, 3, 1}"
    );
  }

  // "Cyclic" is an alias for "Periodic".
  #[test]
  fn pad_cyclic_scheme() {
    assert_eq!(
      interpret(r#"PadRight[{1, 2, 3}, 7, "Cyclic"]"#).unwrap(),
      "{1, 2, 3, 1, 2, 3, 1}"
    );
    assert_eq!(
      interpret(r#"ArrayPad[{1, 2, 3}, 2, "Cyclic"]"#).unwrap(),
      "{2, 3, 1, 2, 3, 1, 2}"
    );
  }

  #[test]
  fn pad_reflected_scheme() {
    assert_eq!(
      interpret(r#"PadLeft[{1, 2, 3}, 7, "Reflected"]"#).unwrap(),
      "{1, 2, 3, 2, 1, 2, 3}"
    );
    assert_eq!(
      interpret(r#"PadRight[{1, 2, 3}, 7, "Reflected"]"#).unwrap(),
      "{1, 2, 3, 2, 1, 2, 3}"
    );
  }

  #[test]
  fn array_pad_periodic_and_reflected() {
    assert_eq!(
      interpret(r#"ArrayPad[{1, 2, 3}, 2, "Periodic"]"#).unwrap(),
      "{2, 3, 1, 2, 3, 1, 2}"
    );
    assert_eq!(
      interpret(r#"ArrayPad[{1, 2, 3}, 2, "Reflected"]"#).unwrap(),
      "{3, 2, 1, 2, 3, 2, 1}"
    );
    // Asymmetric margins {left, right}.
    assert_eq!(
      interpret(r#"ArrayPad[{1, 2, 3}, {1, 2}, "Periodic"]"#).unwrap(),
      "{3, 1, 2, 3, 1, 2}"
    );
  }

  #[test]
  fn flatten_with_head() {
    assert_eq!(
      interpret("Flatten[f[a, f[b, f[c, d]], e], Infinity, f]").unwrap(),
      "f[a, b, c, d, e]"
    );
  }

  #[test]
  fn flatten_non_list_head() {
    // Flatten[f[f[a, b], f[c, d]]] flattens subexpressions with the same head
    assert_eq!(
      interpret("Flatten[f[f[a, b], f[c, d]]]").unwrap(),
      "f[a, b, c, d]"
    );
    // Nested same head
    assert_eq!(
      interpret("Flatten[f[f[a, f[b, c]], d]]").unwrap(),
      "f[a, b, c, d]"
    );
    // Only flattens matching heads
    assert_eq!(
      interpret("Flatten[f[g[a, b], f[c, d]]]").unwrap(),
      "f[g[a, b], c, d]"
    );
  }

  #[test]
  fn flatten_non_list_head_with_level() {
    // Flatten[f[f[a, b], f[c, d]], 1] flattens one level
    assert_eq!(
      interpret("Flatten[f[f[a, b], f[c, d]], 1]").unwrap(),
      "f[a, b, c, d]"
    );
    // Flatten[f[f[a, f[b, c]], d], 1] flattens only one level
    assert_eq!(
      interpret("Flatten[f[f[a, f[b, c]], d], 1]").unwrap(),
      "f[a, f[b, c], d]"
    );
  }

  #[test]
  fn permutations_up_to_length() {
    assert_eq!(
      interpret("Permutations[{1, 2, 3}, 2]").unwrap(),
      "{{}, {1}, {2}, {3}, {1, 2}, {1, 3}, {2, 1}, {2, 3}, {3, 1}, {3, 2}}"
    );
  }

  #[test]
  fn permutations_length_range() {
    // Permutations[list, {kmin, kmax}] gives permutations of lengths
    // kmin through kmax inclusive.
    assert_eq!(
      interpret("Permutations[{1, 2, 3}, {1, 2}]").unwrap(),
      "{{1}, {2}, {3}, {1, 2}, {1, 3}, {2, 1}, {2, 3}, {3, 1}, {3, 2}}"
    );
    assert_eq!(
      interpret("Permutations[{1, 2, 3}, {2, 3}]").unwrap(),
      "{{1, 2}, {1, 3}, {2, 1}, {2, 3}, {3, 1}, {3, 2}, \
       {1, 2, 3}, {1, 3, 2}, {2, 1, 3}, {2, 3, 1}, {3, 1, 2}, {3, 2, 1}}"
    );
    assert_eq!(
      interpret("Permutations[{1, 2, 3}, {0, 1}]").unwrap(),
      "{{}, {1}, {2}, {3}}"
    );
  }

  #[test]
  fn combinatorica_ordered_pairs_and_graph_options() {
    // Vertex k sits at angle 2 Pi k/n, chopped to exact zeros; a directed
    // graph carries EdgeDirection -> True and an asymmetric matrix. With the
    // package on $ContextPath the graph prints (and reads back) as `Graph`.
    assert_eq!(
      interpret(
        "Quiet[Get[\"Combinatorica`\"]]; g = FromOrderedPairs[{{1, 2}, {2, 4}}]; \
         {InputForm[g], ToAdjacencyMatrix[g], \
          ToAdjacencyMatrix[ToExpression[ToString[g, InputForm]]]}"
      )
      .unwrap(),
      "{InputForm[Graph[{{{1, 2}}, {{2, 4}}}, {{{0, 1.}}, {{-1., 0}}, {{0, -1.}}, \
       {{1., 0}}}, EdgeDirection -> True]], {{0, 1, 0, 0}, {0, 0, 0, 1}, \
       {0, 0, 0, 0}, {0, 0, 0, 0}}, {{0, 1, 0, 0}, {0, 0, 0, 1}, {0, 0, 0, 0}, \
       {0, 0, 0, 0}}}"
    );
    assert_eq!(
      interpret(
        "Quiet[Get[\"Combinatorica`\"]]; \
         InputForm[SetGraphOptions[FromOrderedPairs[{{1, 2}, {2, 3}, {3, 1}}], \
           {1, 2, VertexColor -> Black}] /. x_Real :> N[Round[x, 10^-12]]]"
      )
      .unwrap(),
      // Rounded: the last digit of `cos` differs between libm builds.
      "InputForm[Graph[{{{1, 2}}, {{2, 3}}, {{3, 1}}}, \
       {{{-0.5, 0.866025403784}, VertexColor -> GrayLevel[0]}, \
       {{-0.5, -0.866025403784}, VertexColor -> GrayLevel[0]}, \
       {{1., 0}}}, EdgeDirection -> True]]"
    );
  }

  #[test]
  fn combinatorica_graph_traversal() {
    // A graph from unordered pairs: two components, a path 1-3-6 hanging off
    // the triangle 1-2-3.
    assert_eq!(
      interpret(
        "g = Combinatorica`FromUnorderedPairs[{{1,2},{2,3},{3,1},{4,5},{3,6}}]; \
         {Combinatorica`V[g], Combinatorica`ToAdjacencyLists[g], \
          Combinatorica`ConnectedComponents[g], \
          Combinatorica`BreadthFirstTraversal[g, 1], \
          Combinatorica`ShortestPath[g, 1, 6], \
          Combinatorica`ShortestPath[g, 1, 5]}"
      )
      .unwrap(),
      "{6, {{2, 3}, {1, 3}, {1, 2, 6}, {5}, {4}, {3}}, {{1, 2, 3, 6}, {4, 5}}, {1, 2, 3, 6}, {1, 3, 6}, {}}"
    );
  }

  #[test]
  fn combinatorica_graph_matches_graph_head_pattern() {
    // With the package loaded a graph answers to the bare `Graph` head, in
    // `MatchQ` and in the typed argument of a definition.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         g = Combinatorica`FromUnorderedPairs[{{1,2},{2,3}}]; \
         first[h_Graph, l_] := l[[1]]; \
         {MatchQ[g, _Graph], MatchQ[g, _Integer], first[g, {4, 5}]}"
      )
      .unwrap(),
      "{True, False, 4}"
    );
  }

  #[test]
  fn combinatorica_isomorphism_and_degrees() {
    assert_eq!(
      interpret(
        "p = Combinatorica`FromUnorderedPairs[{{1,2},{2,3},{3,4}}]; \
         q = Combinatorica`FromUnorderedPairs[{{1,3},{3,2},{2,4}}]; \
         s = Combinatorica`FromUnorderedPairs[{{1,2},{1,3},{1,4}}]; \
         {Combinatorica`IsomorphicQ[p, q], Combinatorica`IsomorphicQ[p, s], \
          Combinatorica`DegreeSequence[s], Combinatorica`ToUnorderedPairs[q]}"
      )
      .unwrap(),
      "{True, False, {3, 1, 1, 1}, {{1, 3}, {2, 3}, {2, 4}}}"
    );
  }

  #[test]
  fn combinatorica_spring_embedding_keeps_edges_and_fits_unit_square() {
    assert_eq!(
      interpret(
        "g = Combinatorica`SpringEmbedding[\
           Combinatorica`FromUnorderedPairs[{{1,2},{2,3},{3,4},{4,1}}]]; \
         c = Flatten[g[[2]]]; \
         {Combinatorica`Edges[g], Min[c], Max[c], \
          Combinatorica`IsomorphicQ[g, Combinatorica`FromUnorderedPairs[\
            {{1,2},{2,3},{3,4},{4,1}}]]}"
      )
      .unwrap(),
      "{{{1, 2}, {2, 3}, {3, 4}, {1, 4}}, 0., 1., True}"
    );
  }

  #[test]
  fn combinatorica_neighborhood() {
    assert_eq!(
      interpret(
        "g = Combinatorica`FromUnorderedPairs[{{1,2},{2,3},{3,4},{4,5},{6,7}}]; \
         {Combinatorica`Neighborhood[g, 3, 0], \
          Combinatorica`Neighborhood[g, 3, 1], \
          Combinatorica`Neighborhood[g, 1, 3], \
          Combinatorica`Neighborhood[g, 6, 5]}"
      )
      .unwrap(),
      "{{3}, {2, 3, 4}, {1, 2, 3, 4}, {6, 7}}"
    );
  }

  #[test]
  fn combinatorica_permutation_groups() {
    assert_eq!(
      interpret("Combinatorica`SymmetricGroup[3]").unwrap(),
      "{{1, 2, 3}, {1, 3, 2}, {2, 1, 3}, {2, 3, 1}, {3, 1, 2}, {3, 2, 1}}"
    );
    assert_eq!(
      interpret("Combinatorica`AlternatingGroup[3]").unwrap(),
      "{{1, 2, 3}, {2, 3, 1}, {3, 1, 2}}"
    );
    assert_eq!(
      interpret("Combinatorica`CyclicGroup[4]").unwrap(),
      "{{1, 2, 3, 4}, {2, 3, 4, 1}, {3, 4, 1, 2}, {4, 1, 2, 3}}"
    );
    assert_eq!(
      interpret("Length /@ {Combinatorica`DihedralGroup[3], Combinatorica`DihedralGroup[5], Combinatorica`AlternatingGroup[5]}")
        .unwrap(),
      "{6, 10, 60}"
    );
    assert_eq!(
      interpret("Needs[\"Combinatorica`\"]; Length[AlternatingGroup[4]]")
        .unwrap(),
      "12"
    );
  }

  #[test]
  fn combinatorica_graph_functions_by_bare_name_once_loaded() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; g = FromUnorderedPairs[{{1,2},{2,3}}]; \
         {V[g], ConnectedComponents[g], ShortestPath[g, 1, 3]}"
      )
      .unwrap(),
      "{3, {{1, 2, 3}}, {1, 2, 3}}"
    );
  }

  /// `Combinatorica\`Cofactor[m, {i, j}]` is (-1)^(i + j) times the minor
  /// of `m` without row i and column j; a non-matrix stays unevaluated.
  #[test]
  fn combinatorica_cofactor_is_the_signed_minor() {
    assert_eq!(
      interpret(
        "Combinatorica`Cofactor[{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}}, {1, 2}]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; {Cofactor[{{a, b}, {c, d}}, {1, 2}], \
         Cofactor[SparseArray[{{a, b}, {c, d}}], {2, 2}], Cofactor[x, {1, 1}]}"
      )
      .unwrap(),
      "{-c, a, Cofactor[x, {1, 1}]}"
    );
  }

  #[test]
  fn combinatorica_unrank_permutation_matches_lexicographic_order() {
    // Combinatorica`UnrankPermutation[r, l] gives the permutation of `l`
    // of rank r in lexicographic order, counting from 0, so the ranks 0
    // through Length[l]! - 1 line up with `Permutations`.
    assert_eq!(
      interpret(
        "Table[Combinatorica`UnrankPermutation[r, {1, 2, 3}], {r, 0, 5}]"
      )
      .unwrap(),
      interpret("Permutations[{1, 2, 3}]").unwrap()
    );
  }

  // Orbits under a permutation group acting by Permute (the images of the
  // first element left, the rest in Complement's order), their
  // representatives, cycles of a permutation, random subsets.
  #[test]
  fn combinatorica_orbits_cycles_and_random_subsets() {
    assert_eq!(
      interpret(
        "x = {{1, 1, 1}, {1, 1, 0}, {1, 0, 1}, {1, 0, 0}, {0, 1, 1}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}}; \
         {Combinatorica`OrbitRepresentatives[{{1, 2, 3}, {3, 2, 1}}, x], \
          Combinatorica`Orbits[{{1, 2, 3}, {3, 2, 1}}, x]}"
      )
      .unwrap(),
      "{{{1, 1, 1}, {0, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, 1, 1}, {1, 0, 1}}, \
       {{{1, 1, 1}, {1, 1, 1}}, {{0, 0, 0}, {0, 0, 0}}, {{0, 0, 1}, {1, 0, 0}}, \
       {{0, 1, 0}, {0, 1, 0}}, {{0, 1, 1}, {1, 1, 0}}, {{1, 0, 1}, {1, 0, 1}}}}"
    );
    assert_eq!(
      interpret(
        "{Combinatorica`ToCycles[{2, 3, 1, 5, 4, 6}], \
          Combinatorica`ToCycles[Combinatorica`UnrankPermutation[500, {1, 2, 3, 4, 5, 6, 7, 8, 9}]], \
          SubsetQ[{a, b, c, d}, Combinatorica`RandomSubset[{a, b, c, d}]]}"
      )
      .unwrap(),
      "{{{2, 3, 1}, {5, 4}, {6}}, {{1}, {2}, {3}, {8, 5, 4}, {9, 7, 6}}, True}"
    );
  }

  // Weak components, each in vertex-list order, ordered by first vertex.
  #[test]
  fn graph_utilities_weak_components() {
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; {GraphUtilities`WeakComponents[{1 -> 2, 3 -> 4, 4 -> 5, 6 -> 6, 2 -> 1}], \
          GraphUtilities`WeakComponents[Graph[{1 -> 2, 3 -> 4, 5 -> 3, 7 -> 6}]], \
          GraphUtilities`WeakComponents[Combinatorica`FromUnorderedPairs[{{1, 2}, {3, 4}, {4, 5}}]]}"
      )
      .unwrap(),
      "{{{1, 2}, {3, 4, 5}, {6}}, {{1, 2}, {3, 4, 5}, {7, 6}}, {{1, 2}, {3, 4, 5}}}"
    );
  }

  // GraphPlot lays out a Combinatorica graph like the built-in graph with
  // the same vertices (isolated ones included) and edges.
  #[test]
  fn graph_plot_of_combinatorica_graph() {
    assert_eq!(
      interpret(
        "g = Combinatorica`EmptyGraph[5]; \
         h = Combinatorica`AddEdges[g, {{1, 2}, {2, 3}}]; \
         {ExportString[GraphPlot[h, ImageSize -> 200], \"SVG\"] === \
            ExportString[GraphPlot[Graph[{1, 2, 3, 4, 5}, {1 <-> 2, 2 <-> 3}], \
              ImageSize -> 200], \"SVG\"], \
          StringFreeQ[ExportString[GraphPlot[h], \"SVG\"], \"Combinatorica\"]}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  // With the package loaded, the bare names reach the package's functions.
  #[test]
  fn combinatorica_bare_names_after_needs() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; {ToCycles[{2, 1, 3}], \
         OrbitRepresentatives[{{1, 2}, {2, 1}}, {{1, 2}, {2, 1}, {1, 1}}], \
         UnrankPermutation[1, {a, b, c}], Length[RandomSubset[{a}]] <= 1}"
      )
      .unwrap(),
      "{{{2, 1}, {3}}, {{1, 2}, {1, 1}}, {a, c, b}, True}"
    );
  }

  #[test]
  fn combinatorica_random_permutation_is_a_list_permutation() {
    // Unlike the built-in (which returns a Cycles object), the package's
    // RandomPermutation gives a plain list.
    assert_eq!(
      interpret("Sort[Combinatorica`RandomPermutation[6]]").unwrap(),
      "{1, 2, 3, 4, 5, 6}"
    );
    assert_eq!(
      interpret("Sort[Combinatorica`RandomPermutation[{a, b, c}]]").unwrap(),
      "{a, b, c}"
    );
    assert_eq!(
      interpret("Head[Combinatorica`RandomPermutation[5]]").unwrap(),
      "List"
    );
  }

  #[test]
  fn combinatorica_random_permutation_of_a_list_after_needs() {
    // With the package loaded, the bare name shuffles a list too (a
    // sudoku generator builds its rows this way); it must not stay
    // unevaluated.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         Sort[RandomPermutation[{a, b, c, d}]]"
      )
      .unwrap(),
      "{a, b, c, d}"
    );
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         Table[Sort[RandomPermutation[Range[3]]], {2}]"
      )
      .unwrap(),
      "{{1, 2, 3}, {1, 2, 3}}"
    );
  }

  #[test]
  fn combinatorica_random_k_subset_keeps_order_and_size() {
    assert_eq!(
      interpret(
        "s = Combinatorica`RandomKSubset[Range[10], 4]; {Length[s], s === Sort[s], Length[Union[s]], SubsetQ[Range[10], s]}"
      )
      .unwrap(),
      "{4, True, 4, True}"
    );
    // An integer n stands for Range[n].
    assert_eq!(
      interpret("SubsetQ[Range[9], Combinatorica`RandomKSubset[9, 3]]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Combinatorica`RandomKSubset[{a, b}, 2]").unwrap(),
      "{a, b}"
    );
    assert_eq!(
      interpret("Combinatorica`RandomKSubset[{a, b}, 3]").unwrap(),
      "Combinatorica`RandomKSubset[{a, b}, 3]"
    );
  }

  #[test]
  fn combinatorica_backtrack_one_and_all() {
    // All solutions of a pruned search, in search order.
    assert_eq!(
      interpret(
        "Combinatorica`Backtrack[{{1, 2, 3}, {1, 2, 3}}, True &, Total[#] == 4 &, All]"
      )
      .unwrap(),
      "{{1, 3}, {2, 2}, {3, 1}}"
    );
    // partialQ prunes: no two equal neighbors.
    assert_eq!(
      interpret(
        "Combinatorica`Backtrack[{{1, 2}, {1, 2}, {1, 2}}, Length[#] < 2 || Last[#] =!= #[[-2]] &, True &, All]"
      )
      .unwrap(),
      "{{1, 2, 1}, {2, 1, 2}}"
    );
    // The default flag returns the first solution, or {} if none.
    assert_eq!(
      interpret(
        "Combinatorica`Backtrack[{{1, 2, 3}, {1, 2, 3}}, True &, Total[#] == 5 &]"
      )
      .unwrap(),
      "{2, 3}"
    );
    assert_eq!(
      interpret(
        "Combinatorica`Backtrack[{{1, 2, 3}, {1, 2, 3}}, True &, Total[#] == 9 &, Combinatorica`One]"
      )
      .unwrap(),
      "{}"
    );
  }

  #[test]
  fn combinatorica_unrank_permutation_boundaries() {
    // Ranks count from 0 and wrap modulo Length[l]!.
    assert_eq!(
      interpret(
        "{Combinatorica`UnrankPermutation[0, {1, 2, 3}], \
          Combinatorica`UnrankPermutation[5, {1, 2, 3}], \
          Combinatorica`UnrankPermutation[6, {1, 2, 3}], \
          Combinatorica`UnrankPermutation[-1, {1, 2, 3}], \
          Combinatorica`UnrankPermutation[1, {a, b, c}], \
          Combinatorica`UnrankPermutation[500, Range[9]]}"
      )
      .unwrap(),
      "{{1, 2, 3}, {3, 2, 1}, {1, 2, 3}, {3, 2, 1}, {a, c, b}, \
       {1, 2, 3, 8, 4, 9, 6, 5, 7}}"
    );
  }

  #[test]
  fn combinatorica_unrank_permutation_integer_second_arg() {
    // UnrankPermutation[r, n] for an integer n is UnrankPermutation[r, Range[n]].
    assert_eq!(
      interpret("Combinatorica`UnrankPermutation[1, 4]").unwrap(),
      "{1, 2, 4, 3}"
    );
    assert_eq!(
      interpret("Combinatorica`UnrankPermutation[24, 4]").unwrap(),
      "{1, 2, 3, 4}"
    );
  }

  #[test]
  fn combinatorica_unrank_permutation_is_a_bijection() {
    // Every rank from 1 to n! must produce a distinct permutation.
    assert_eq!(
      interpret(
        "Length[Union[Table[Combinatorica`UnrankPermutation[r, {1, 2, 3, 4, \
         5}], {r, 1, 120}]]]"
      )
      .unwrap(),
      "120"
    );
  }

  #[test]
  fn combinatorica_unrank_permutation_handles_large_factorial_rank() {
    // The rank can exceed machine-integer range (30! does); n! - 1 is the
    // reverse, and ranks wrap modulo n!.
    assert_eq!(
      interpret(
        "{Combinatorica`UnrankPermutation[12! - 1, Range[12]], \
          Combinatorica`UnrankPermutation[12! + 1, Range[12]], \
          Combinatorica`UnrankPermutation[30!, Range[30]] == Range[30]}"
      )
      .unwrap(),
      "{{12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1}, \
       {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11}, True}"
    );
  }

  #[test]
  fn combinatorica_partitions_matches_integer_partitions() {
    // Combinatorica`Partitions[n] is the legacy package's name for the
    // same reverse-lexicographic partition enumeration IntegerPartitions[n]
    // already implements, so it must delegate rather than reimplement it.
    for n in 0..=6 {
      assert_eq!(
        interpret(&format!("Combinatorica`Partitions[{n}]")).unwrap(),
        interpret(&format!("IntegerPartitions[{n}]")).unwrap()
      );
    }
  }

  #[test]
  fn combinatorica_partitions_values() {
    assert_eq!(interpret("Combinatorica`Partitions[0]").unwrap(), "{{}}");
    assert_eq!(interpret("Combinatorica`Partitions[1]").unwrap(), "{{1}}");
    assert_eq!(
      interpret("Combinatorica`Partitions[4]").unwrap(),
      "{{4}, {3, 1}, {2, 2}, {2, 1, 1}, {1, 1, 1, 1}}"
    );
  }

  #[test]
  fn combinatorica_partitions_indexing_matches_length() {
    // Regression test: this is the exact usage pattern from the
    // "Fundamental Theorem of Finite Abelian Groups" Demonstration, which
    // indexes every element up to Length[Combinatorica`Partitions[n]].
    // Before Combinatorica`Partitions was implemented it stayed symbolic,
    // so Length returned 1 (the argument count of the unevaluated call)
    // and Part 1 of it returned the bare integer n instead of a partition,
    // silently corrupting the downstream computation.
    assert_eq!(
      interpret("Length[Combinatorica`Partitions[4]]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret(
        "Table[Combinatorica`Partitions[4][[i]], {i, Length[Combinatorica`Partitions[4]]}]"
      )
      .unwrap(),
      "{{4}, {3, 1}, {2, 2}, {2, 1, 1}, {1, 1, 1, 1}}"
    );
  }

  #[test]
  fn combinatorica_permutations_integer_matches_range() {
    // Combinatorica`Permutations[n], unlike the built-in Permutations, also
    // accepts a bare non-negative integer meaning Range[n].
    for n in 0..=5 {
      assert_eq!(
        interpret(&format!("Combinatorica`Permutations[{n}]")).unwrap(),
        interpret(&format!("Permutations[Range[{n}]]")).unwrap()
      );
    }
  }

  #[test]
  fn combinatorica_permutations_list_matches_builtin() {
    // A list argument enumerates in the same (lexicographic) order as the
    // built-in Permutations.
    assert_eq!(
      interpret("Combinatorica`Permutations[{a, b, c}]").unwrap(),
      interpret("Permutations[{a, b, c}]").unwrap()
    );
  }

  #[test]
  fn combinatorica_permutations_invalid_argument_stays_symbolic() {
    assert_eq!(
      interpret("Combinatorica`Permutations[-1]").unwrap(),
      "Combinatorica`Permutations[-1]"
    );
    assert_eq!(
      interpret("Combinatorica`Permutations[x]").unwrap(),
      "Combinatorica`Permutations[x]"
    );
  }

  #[test]
  fn combinatorica_next_permutation() {
    // Lexicographic successor in canonical order; the last one wraps.
    assert_eq!(
      interpret(
        "{Combinatorica`NextPermutation[{1, 2, 3}], Combinatorica`NextPermutation[{1, 3, 2}], \
         Combinatorica`NextPermutation[{3, 2, 1}], Combinatorica`NextPermutation[{2, 1, 1}], \
         Combinatorica`NextPermutation[{b, a, c}], Combinatorica`NextPermutation[{}]}"
      )
      .unwrap(),
      "{{1, 3, 2}, {2, 1, 3}, {1, 2, 3}, {1, 1, 2}, {b, c, a}, {}}"
    );
  }

  #[test]
  fn combinatorica_derangements_count_matches_subfactorial() {
    // A derangement is a permutation with no fixed point; Subfactorial[n]
    // (already implemented) counts exactly how many there are, so the two
    // must agree for every n.
    for n in 0..=6 {
      assert_eq!(
        interpret(&format!("Length[Combinatorica`Derangements[{n}]]")).unwrap(),
        interpret(&format!("Subfactorial[{n}]")).unwrap()
      );
    }
  }

  #[test]
  fn combinatorica_derangements_have_no_fixed_points() {
    assert_eq!(
      interpret(
        "AllTrue[Combinatorica`Derangements[5], \
         Function[p, AllTrue[Range[5], p[[#]] != # &]]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn combinatorica_derangements_values() {
    assert_eq!(
      interpret("Combinatorica`Derangements[2]").unwrap(),
      "{{2, 1}}"
    );
    assert_eq!(
      interpret("Combinatorica`Derangements[3]").unwrap(),
      "{{2, 3, 1}, {3, 1, 2}}"
    );
  }

  #[test]
  fn combinatorica_derangements_of_a_list() {
    // A list argument derangements against the list's own original order,
    // not against Range — an element just needs to move off its own slot.
    assert_eq!(
      interpret("Combinatorica`Derangements[{a, b, c}]").unwrap(),
      interpret("Combinatorica`Derangements[3]")
        .unwrap()
        .replace('1', "a")
        .replace('2', "b")
        .replace('3', "c")
    );
  }

  #[test]
  fn combinatorica_stable_marriage() {
    // Both men prefer woman 1, who prefers man 2.
    assert_eq!(
      interpret(
        "Combinatorica`StableMarriage[{{1, 2}, {1, 2}}, {{2, 1}, {2, 1}}]"
      )
      .unwrap(),
      "{2, 1}"
    );
    // Man-optimal: every man gets his first choice when they are distinct.
    assert_eq!(
      interpret(
        "Quiet[Get[\"Combinatorica`\"]]; \
         StableMarriage[{{2, 1, 3}, {3, 1, 2}, {1, 2, 3}}, \
         {{1, 2, 3}, {1, 2, 3}, {1, 2, 3}}]"
      )
      .unwrap(),
      "{2, 3, 1}"
    );
    // No blocking pair for a 4x4 instance.
    assert_eq!(
      interpret(
        "Module[{m = {{1, 2, 3, 4}, {1, 3, 2, 4}, {2, 1, 4, 3}, {4, 3, 2, 1}}, \
         f = {{2, 3, 1, 4}, {4, 1, 3, 2}, {1, 2, 3, 4}, {3, 4, 2, 1}}, s}, \
         s = Combinatorica`StableMarriage[m, f]; \
         Sort[s] === Range[4] && \
         NoneTrue[Tuples[Range[4], 2], Function[{p}, With[{i = p[[1]], w = p[[2]]}, \
         s[[i]] =!= w && \
         Position[m[[i]], w][[1, 1]] < Position[m[[i]], s[[i]]][[1, 1]] && \
         Position[f[[w]], i][[1, 1]] < Position[f[[w]], First[Flatten[Position[s, w]]]][[1, 1]]]]]]"
      )
      .unwrap(),
      "True"
    );
    // Non-preference input stays symbolic.
    assert_eq!(
      interpret(
        "Combinatorica`StableMarriage[{{1, 1}, {1, 2}}, {{1, 2}, {1, 2}}]"
      )
      .unwrap(),
      "StableMarriage[{{1, 1}, {1, 2}}, {{1, 2}, {1, 2}}]"
    );
  }

  #[test]
  fn get_combinatorica_exposes_derangements_and_integer_permutations_unqualified()
   {
    // Regression test: this is the pattern used by the "Permutations,
    // Derangements, and Other Forbidden Position Problems Using
    // Non-Attacking Rooks" Demonstration, which calls the bare names
    // `Derangements[n]` and `Permutations[n]` after `Get["Combinatorica`"]`
    // rather than the fully qualified forms. Before `Get`/`Needs` put
    // `Combinatorica`` on `$ContextPath`, `Derangements[n]` stayed
    // unevaluated, so `Length[Derangements[n]]` silently returned 1 (the
    // call's own argument count) instead of erroring loudly, and indexing
    // into it returned the bare integer n instead of a permutation.
    assert_eq!(
      interpret("Quiet[Get[\"Combinatorica`\"]]; Length[Derangements[5]]")
        .unwrap(),
      "44"
    );
    assert_eq!(
      interpret("Quiet[Get[\"Combinatorica`\"]]; Permutations[3]").unwrap(),
      interpret("Permutations[Range[3]]").unwrap()
    );
    // A list argument to the now-unqualified `Permutations` still goes
    // through the ordinary built-in rather than erroring.
    assert_eq!(
      interpret("Quiet[Get[\"Combinatorica`\"]]; Permutations[{x, y}]")
        .unwrap(),
      interpret("Permutations[{x, y}]").unwrap()
    );
  }

  #[test]
  fn needs_combinatorica_exposes_derangements_unqualified() {
    assert_eq!(
      interpret("Needs[\"Combinatorica`\"]; Length[Derangements[4]]").unwrap(),
      "9"
    );
  }

  #[test]
  fn permutations_with_duplicates() {
    // Permutations of a multiset should return only distinct permutations.
    // Wolfram: Permutations[{1, 1, 2}] -> {{1, 1, 2}, {1, 2, 1}, {2, 1, 1}}
    assert_eq!(
      interpret("Permutations[{1, 1, 2}]").unwrap(),
      "{{1, 1, 2}, {1, 2, 1}, {2, 1, 1}}"
    );
  }

  #[test]
  fn permutations_with_two_pairs_of_duplicates() {
    // Wolfram: Permutations[{a, a, b, b}] ->
    //   {{a, a, b, b}, {a, b, a, b}, {a, b, b, a},
    //    {b, a, a, b}, {b, a, b, a}, {b, b, a, a}}
    assert_eq!(
      interpret("Permutations[{a, a, b, b}]").unwrap(),
      "{{a, a, b, b}, {a, b, a, b}, {a, b, b, a}, \
       {b, a, a, b}, {b, a, b, a}, {b, b, a, a}}"
    );
  }

  #[test]
  fn permutations_k_with_duplicates() {
    // Permutations[{1, 1, 2}, {2}] should also dedupe.
    // Wolfram: -> {{1, 1}, {1, 2}, {2, 1}}
    assert_eq!(
      interpret("Permutations[{1, 1, 2}, {2}]").unwrap(),
      "{{1, 1}, {1, 2}, {2, 1}}"
    );
  }

  #[test]
  fn permutations_up_to_length_with_duplicates() {
    // Permutations[{1, 1, 2}, 2] -> distinct perms of length 0, 1, 2.
    // Wolfram: -> {{}, {1}, {2}, {1, 1}, {1, 2}, {2, 1}}
    assert_eq!(
      interpret("Permutations[{1, 1, 2}, 2]").unwrap(),
      "{{}, {1}, {2}, {1, 1}, {1, 2}, {2, 1}}"
    );
  }

  #[test]
  fn flatten_dim_spec_transpose() {
    assert_eq!(
      interpret("Flatten[{{a, b}, {c, d}}, {{2}, {1}}]").unwrap(),
      "{{a, c}, {b, d}}"
    );
  }

  #[test]
  fn flatten_dim_spec_merge() {
    assert_eq!(
      interpret("Flatten[{{a, b}, {c, d}}, {{1, 2}}]").unwrap(),
      "{a, b, c, d}"
    );
  }

  #[test]
  fn flatten_flat_level_list_merges_levels() {
    // A flat {1, 2} is equivalent to {{1, 2}} — merges levels 1 and 2.
    assert_eq!(
      interpret("Flatten[{{1, 2}, {3, 4}}, {1, 2}]").unwrap(),
      "{1, 2, 3, 4}"
    );
  }

  #[test]
  fn flatten_dim_spec_ragged_transpose() {
    assert_eq!(
      interpret("Flatten[{{1, 2, 3}, {4}, {6, 7}, {8, 9, 10}}, {{2}, {1}}]")
        .unwrap(),
      "{{1, 4, 6, 8}, {2, 7, 9}, {3, 10}}"
    );
  }

  #[test]
  fn pad_left_ragged_array() {
    assert_eq!(
      interpret("PadLeft[{{}, {1, 2}, {1, 2, 3}}]").unwrap(),
      "{{0, 0, 0}, {0, 1, 2}, {1, 2, 3}}"
    );
  }

  #[test]
  fn pad_right_ragged_array() {
    assert_eq!(
      interpret("PadRight[{{}, {1, 2}, {1, 2, 3}}]").unwrap(),
      "{{0, 0, 0}, {1, 2, 0}, {1, 2, 3}}"
    );
  }

  #[test]
  fn pad_left_multidim() {
    assert_eq!(
      interpret("PadLeft[{{1, 2}, {3, 4}}, {3, 3}]").unwrap(),
      "{{0, 0, 0}, {0, 1, 2}, {0, 3, 4}}"
    );
    assert_eq!(
      interpret("PadLeft[{{1, 2}, {3, 4}}, {3, 3}, x]").unwrap(),
      "{{x, x, x}, {x, 1, 2}, {x, 3, 4}}"
    );
    assert_eq!(
      interpret("PadLeft[{1, 2, 3}, {5}]").unwrap(),
      "{0, 0, 1, 2, 3}"
    );
    assert_eq!(
      interpret("PadLeft[{{{1}}}, {2, 2, 2}, 0]").unwrap(),
      "{{{0, 0}, {0, 0}}, {{0, 0}, {0, 1}}}"
    );
  }

  // 4-arg PadLeft with per-dimension margin `m`. Source is positioned so
  // its last element ends at index `n - 1 - m` in each dimension; entries
  // that fall outside `[0, n)` are dropped and gaps are filled with the
  // pad shape. Regression for the mathics list/rearrange.py PadLeft
  // doctest and verified against wolframscript.
  #[test]
  fn pad_left_multidim_scalar_margin() {
    assert_eq!(
      interpret("PadLeft[{{1, 2, 3}}, {5, 2}, x, 1]").unwrap(),
      "{{x, x}, {x, x}, {x, x}, {3, x}, {x, x}}"
    );
  }

  #[test]
  fn pad_right_multidim() {
    assert_eq!(
      interpret("PadRight[{{1, 2}, {3, 4}}, {3, 3}]").unwrap(),
      "{{1, 2, 0}, {3, 4, 0}, {0, 0, 0}}"
    );
    assert_eq!(
      interpret("PadRight[{{1, 2}, {3, 4}}, {4, 4}, 9]").unwrap(),
      "{{1, 2, 9, 9}, {3, 4, 9, 9}, {9, 9, 9, 9}, {9, 9, 9, 9}}"
    );
  }

  // 4-arg PadRight with a per-dimension margin `m`: the source is placed
  // at offset `m` in each dimension, with gaps filled by the pad shape.
  // Verified against wolframscript. Regression for the mathics
  // list/rearrange.py PadRight doctest.
  #[test]
  fn pad_right_multidim_scalar_margin() {
    assert_eq!(
      interpret("PadRight[{{1, 2, 3}}, {5, 2}, x, 1]").unwrap(),
      "{{x, x}, {x, 1}, {x, x}, {x, x}, {x, x}}"
    );
  }

  #[test]
  fn pad_right_multidim_list_margin() {
    assert_eq!(
      interpret("PadRight[{{1, 2, 3}}, {5, 2}, x, {1, 0}]").unwrap(),
      "{{x, x}, {1, 2}, {x, x}, {x, x}, {x, x}}"
    );
  }

  #[test]
  fn string_position_with_limit() {
    assert_eq!(
      interpret("StringPosition[\"123ABCxyABCzzzABCABC\", \"ABC\", 2]")
        .unwrap(),
      "{{4, 6}, {9, 11}}"
    );
  }

  #[test]
  fn array_multi_dim() {
    assert_eq!(
      interpret("Array[f, {2, 3}]").unwrap(),
      "{{f[1, 1], f[1, 2], f[1, 3]}, {f[2, 1], f[2, 2], f[2, 3]}}"
    );
  }

  #[test]
  fn array_multi_dim_offset() {
    assert_eq!(
      interpret("Array[f, {2, 3}, 3]").unwrap(),
      "{{f[3, 3], f[3, 4], f[3, 5]}, {f[4, 3], f[4, 4], f[4, 5]}}"
    );
  }

  #[test]
  fn array_multi_dim_per_dim_offset() {
    assert_eq!(
      interpret("Array[f, {2, 3}, {4, 6}]").unwrap(),
      "{{f[4, 6], f[4, 7], f[4, 8]}, {f[5, 6], f[5, 7], f[5, 8]}}"
    );
  }

  #[test]
  fn array_origin_count_differs_from_dimensions() {
    // Found by fuzzing: more origins than dimensions indexed past the
    // dimension list and panicked; fewer silently dropped dimensions.
    assert_eq!(
      interpret("Array[f, {1}, {1, 2, 3}]").unwrap(),
      "Array[f, {1}, {1, 2, 3}]"
    );
    assert_eq!(
      interpret("Array[f, {2, 2}, {1}]").unwrap(),
      "Array[f, {2, 2}, {1}]"
    );
  }

  #[test]
  fn array_multi_dim_with_head() {
    assert_eq!(
      interpret("Array[f, {2, 3}, 1, Plus]").unwrap(),
      "f[1, 1] + f[1, 2] + f[1, 3] + f[2, 1] + f[2, 2] + f[2, 3]"
    );
  }

  #[test]
  fn array_multi_dim_with_list_head() {
    assert_eq!(
      interpret("Array[Plus, {2, 3}, 1, List]").unwrap(),
      "{{2, 3, 4}, {3, 4, 5}}"
    );
  }

  #[test]
  fn array_multi_dim_with_custom_head() {
    assert_eq!(
      interpret("Array[f, {2, 3}, 1, g]").unwrap(),
      "g[g[f[1, 1], f[1, 2], f[1, 3]], g[f[2, 1], f[2, 2], f[2, 3]]]"
    );
  }

  #[test]
  fn array_multi_dim_plus_head_sums_to_total() {
    assert_eq!(interpret("Array[Plus, {2, 3}, 1, Plus]").unwrap(), "21");
  }

  #[test]
  fn array_plus_multi_dim() {
    assert_eq!(
      interpret("Array[Plus, {3, 2}]").unwrap(),
      "{{2, 3}, {3, 4}, {4, 5}}"
    );
  }

  #[test]
  fn array_with_range() {
    // Regression: Array[f, n, {a, b}] should spread n indices evenly
    // from a to b. Previously this was misinterpreted as per-dim origins.
    assert_eq!(
      interpret("Array[f, 5, {2, 10}]").unwrap(),
      "{f[2], f[4], f[6], f[8], f[10]}"
    );
  }

  #[test]
  fn array_with_range_single_value() {
    // Edge case: Array[f, 1, {a, b}] uses the midpoint (a + b)/2,
    // matching wolframscript: Array[f, 1, {5, 10}] → {f[15/2]}.
    assert_eq!(interpret("Array[f, 1, {5, 10}]").unwrap(), "{f[15/2]}");
  }

  #[test]
  fn array_with_range_rational_step() {
    // Array[f, n, {a, b}] with non-integer step must produce exact
    // rationals, not Reals. Previously gave {f[1.], f[1.5], f[2.]}.
    assert_eq!(
      interpret("Array[f, 3, {1, 2}]").unwrap(),
      "{f[1], f[3/2], f[2]}"
    );
  }

  #[test]
  fn array_with_range_fifths() {
    assert_eq!(
      interpret("Array[f, 5, {0, 1}]").unwrap(),
      "{f[0], f[1/4], f[1/2], f[3/4], f[1]}"
    );
  }

  #[test]
  fn array_with_range_real_endpoints_stays_real() {
    // When endpoints are Real, the indices should also be Real.
    assert_eq!(
      interpret("Array[f, 3, {1.5, 2.5}]").unwrap(),
      "{f[1.5], f[2.], f[2.5]}"
    );
  }

  #[test]
  fn to_character_code_list() {
    assert_eq!(
      interpret("ToCharacterCode[{\"ab\", \"c\"}]").unwrap(),
      "{{97, 98}, {99}}"
    );
  }

  #[test]
  fn from_character_code_nested() {
    assert_eq!(
      interpret("FromCharacterCode[{{97, 98, 99}, {100, 101, 102}}]").unwrap(),
      "{abc, def}"
    );
  }

  #[test]
  fn accumulate_symbolic() {
    assert_eq!(
      interpret("Accumulate[{a, b, c}]").unwrap(),
      "{a, a + b, a + b + c}"
    );
  }

  #[test]
  fn accumulate_promotes_reals_per_partial_sum() {
    // Regression (diff-fuzz): a Real must only promote the partial sums it
    // actually enters. Prefixes summing only integers stay exact integers,
    // so 4 and -46 remain integers while later sums become reals.
    assert_eq!(
      interpret("Accumulate[{4, -50, 20.0, 12.6}]").unwrap(),
      "{4, -46, -26., -13.4}"
    );
    assert_eq!(interpret("Accumulate[{0, 12.6}]").unwrap(), "{0, 12.6}");
    assert_eq!(
      interpret("Accumulate[{2, 3, 4.0, 5, 6.0}]").unwrap(),
      "{2, 5, 9., 14., 20.}"
    );
    // Exact rationals stay exact rather than collapsing to floats.
    assert_eq!(
      interpret("Accumulate[{1/2, 1/3, 1/6}]").unwrap(),
      "{1/2, 5/6, 1}"
    );
  }

  #[test]
  fn accumulate_preserves_arbitrary_head() {
    // Accumulate threads through any head (not just List), preserving it.
    assert_eq!(
      interpret("Accumulate[g[1, 2, 3, 4]]").unwrap(),
      "g[1, 3, 6, 10]"
    );
  }

  #[test]
  fn accumulate_preserves_arbitrary_head_symbolic() {
    assert_eq!(
      interpret("Accumulate[f[a, b, c, d]]").unwrap(),
      "f[a, a + b, a + b + c, a + b + c + d]"
    );
  }

  #[test]
  fn accumulate_through_hold_head() {
    // Even held expressions thread through.
    assert_eq!(
      interpret("Accumulate[Hold[1, 2, 3]]").unwrap(),
      "Hold[1, 3, 6]"
    );
  }

  #[test]
  fn accumulate_through_times_head() {
    // Times head: cumulative sums recombined under Times.
    assert_eq!(
      interpret("Accumulate[Times[a, b, c]]").unwrap(),
      "a*(a + b)*(a + b + c)"
    );
  }

  #[test]
  fn differences_higher_order() {
    assert_eq!(
      interpret("Differences[{1, 4, 9, 16, 25}, 2]").unwrap(),
      "{2, 2, 2}"
    );
  }

  #[test]
  fn differences_with_level_list_single() {
    // `{n}` spec equals the scalar n form.
    assert_eq!(
      interpret("Differences[{1, 4, 9, 16, 25, 36}, {2}]").unwrap(),
      "{2, 2, 2, 2}"
    );
  }

  #[test]
  fn differences_with_level_list_matrix_row_only() {
    // {0, 1}: no differences on rows, 1st difference along columns.
    assert_eq!(
      interpret("Differences[{{1, 2, 3, 4}, {5, 7, 9, 11}}, {0, 1}]").unwrap(),
      "{{1, 1, 1}, {2, 2, 2}}"
    );
  }

  #[test]
  fn differences_with_level_list_matrix_both() {
    // {1, 1}: 1st difference along rows then along columns.
    assert_eq!(
      interpret("Differences[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, {1, 1}]")
        .unwrap(),
      "{{0, 0}, {0, 0}}"
    );
  }

  #[test]
  fn differences_with_step() {
    // Differences[list, n, s]: n-th differences with step s.
    // Step 2, order 1: {list[3]-list[1], list[4]-list[2]}.
    assert_eq!(
      interpret("Differences[{1, 3, 6, 10}, 1, 2]").unwrap(),
      "{5, 7}"
    );
    // Step 3, order 1.
    assert_eq!(
      interpret("Differences[{10, 20, 30, 40}, 1, 3]").unwrap(),
      "{30}"
    );
    // Order 2 with step 2.
    assert_eq!(
      interpret("Differences[{1, 2, 3, 4, 5, 6}, 2, 2]").unwrap(),
      "{0, 0}"
    );
    // Step longer than the list yields an empty result.
    assert_eq!(interpret("Differences[{1, 2}, 1, 2]").unwrap(), "{}");
    // Explicit step 1 matches ordinary differences.
    assert_eq!(
      interpret("Differences[{1, 3, 6, 10}, 1, 1]").unwrap(),
      "{2, 3, 4}"
    );
  }

  #[test]
  fn differences_non_list_atom_emits_listrp() {
    // Concrete non-list arguments (numbers, strings, associations, NumericQ
    // atoms, booleans) cannot be differenced: stay unevaluated (with the
    // Differences::listrp message). (wolframscript parity)
    assert_eq!(interpret("Differences[5]").unwrap(), "Differences[5]");
    assert_eq!(interpret("Differences[2.5]").unwrap(), "Differences[2.5]");
    assert_eq!(interpret("Differences[Pi]").unwrap(), "Differences[Pi]");
    assert_eq!(interpret("Differences[True]").unwrap(), "Differences[True]");
    assert_eq!(
      interpret("Differences[Sin[2]]").unwrap(),
      "Differences[Sin[2]]"
    );
    assert_eq!(
      interpret("Differences[<|a -> 1, b -> 3|>]").unwrap(),
      "Differences[<|a -> 1, b -> 3|>]"
    );
    // The two-argument form reports the whole call.
    assert_eq!(interpret("Differences[5, 2]").unwrap(), "Differences[5, 2]");
  }

  #[test]
  fn differences_bare_symbol_and_unknown_head_stay_quiet() {
    // A symbol or unknown function head may still become a list, so no
    // listrp is emitted — the call just stays unevaluated.
    assert_eq!(interpret("Differences[x]").unwrap(), "Differences[x]");
    assert_eq!(
      interpret("Differences[foo[1]]").unwrap(),
      "Differences[foo[1]]"
    );
  }

  #[test]
  fn differences_spec_deeper_than_array_emits_depth() {
    // A multi-level spec deeper than the array depth emits Differences::depth
    // and stays unevaluated instead of recursing into scalar elements.
    assert_eq!(
      interpret("Differences[{1, 2, 3}, {1, 1}]").unwrap(),
      "Differences[{1, 2, 3}, {1, 1}]"
    );
    // A spec within the array depth still computes.
    assert_eq!(
      interpret("Differences[{{1, 2, 3}, {4, 8, 15}}, {1, 1}]").unwrap(),
      "{{3, 6}}"
    );
  }

  #[test]
  fn clip_three_args() {
    assert_eq!(interpret("Clip[0.5, {0, 1}, {-1, 1}]").unwrap(), "0.5");
    assert_eq!(interpret("Clip[-0.5, {0, 1}, {-1, 1}]").unwrap(), "-1");
    assert_eq!(interpret("Clip[1.5, {0, 1}, {-1, 1}]").unwrap(), "1");
  }

  #[test]
  fn delete_non_list_head() {
    assert_eq!(interpret("Delete[f[a, b, c, d], 3]").unwrap(), "f[a, b, d]");
  }

  #[test]
  fn delete_position_zero() {
    // Delete[{a, b, c}, 0] removes the head List, returning Sequence[a, b, c]
    // which at top level displays as concatenated elements (matches Wolfram)
    assert_eq!(interpret("Delete[{a, b, c}, 0]").unwrap(), "abc");
  }

  #[test]
  fn map_level_spec() {
    assert_eq!(
      interpret("Map[f, {{a, b}, {c, d, e}}, {2}]").unwrap(),
      "{{f[a], f[b]}, {f[c], f[d], f[e]}}"
    );
  }

  #[test]
  fn map_level_spec_keeps_deeper_parts() {
    assert_eq!(
      interpret("Map[f, {{g[h[a], k[b^2]], c}, x^2}, {2}]").unwrap(),
      "{{f[g[h[a], k[b^2]]], f[c]}, f[x]^f[2]}"
    );
    assert_eq!(
      interpret("Map[f, {{g[h[a]], b}, c}, 2]").unwrap(),
      "{f[{f[g[h[a]]], f[b]}], f[c]}"
    );
    assert_eq!(
      interpret("Map[f, {g[h[a]]}, {1, 2}, Heads -> True]").unwrap(),
      "f[List][f[f[g][f[h[a]]]]]"
    );
  }

  /// Regression: a level-limited Map used to rebuild every part below the
  /// deepest mapped level, so mapping at level 2 over large parts (such as
  /// the `InterpolatingFunction`s from `NDSolve`, or long lists) walked
  /// their whole payload and made e.g. `ParametricPlot[Evaluate[Map[#[t] &,
  /// trajectories, {2}]], …]` take minutes.
  #[test]
  fn map_level_spec_skips_parts_below_max_level() {
    assert_eq!(
      interpret(
        "big = {{Range[10^6], g[Range[10^6]]}}; \
         {First[Timing[Do[Map[f, big, {2}], {20}]]] < 1, \
          Map[Length, big, {2}]}"
      )
      .unwrap(),
      "{True, {{1000000, 1}}}"
    );
  }

  #[test]
  fn map_heads_true() {
    assert_eq!(
      interpret("Map[f, a + b + c, Heads->True]").unwrap(),
      "f[Plus][f[a], f[b], f[c]]"
    );
  }

  // Map over a rank-1 SparseArray applies f to stored values and default,
  // keeping the sparse structure.
  #[test]
  fn map_sparse_array_vector() {
    assert_eq!(
      interpret("Normal[Map[#^2 &, SparseArray[{1 -> 2, 2 -> 3}, 3]]]")
        .unwrap(),
      "{4, 9, 0}"
    );
    assert_eq!(
      interpret("Normal[Map[f, SparseArray[{1 -> 2, 2 -> 3}, 3]]]").unwrap(),
      "{f[2], f[3], f[0]}"
    );
  }

  // Map over a higher-rank SparseArray maps over its rows.
  #[test]
  fn map_sparse_array_matrix() {
    assert_eq!(
      interpret(
        "Normal[Map[f, SparseArray[{{1, 1} -> 2, {2, 2} -> 3}, {2, 2}]]]"
      )
      .unwrap(),
      "{f[{2, 0}], f[{0, 3}]}"
    );
    assert_eq!(
      interpret("Map[Total, SparseArray[{{1, 1} -> 2, {2, 2} -> 3}, {2, 2}]]")
        .unwrap(),
      "{2, 3}"
    );
  }

  #[test]
  fn map_level_range() {
    assert_eq!(
      interpret("Map[f, {{a, b}, {c, d, e}}, 2]").unwrap(),
      "{f[{f[a], f[b]}], f[{f[c], f[d], f[e]}]}"
    );
  }

  #[test]
  fn map_negative_level_spec() {
    // {-1} maps f to atoms (leaves)
    assert_eq!(
      interpret("Map[f, {1, {2, {3}}}, {-1}]").unwrap(),
      "{f[1], {f[2], {f[3]}}}"
    );
    // {-1} on a flat list
    assert_eq!(
      interpret("Map[f, {1, 2, 3}, {-1}]").unwrap(),
      "{f[1], f[2], f[3]}"
    );
    // {-2, -1} maps to atoms and expressions containing only atoms
    assert_eq!(
      interpret("Map[f, {1, {2, {3}}}, {-2, -1}]").unwrap(),
      "{f[1], {f[2], f[{f[3]}]}}"
    );
  }

  #[test]
  fn map_mixed_level_range() {
    // {0, -1} means all levels
    assert_eq!(
      interpret("Map[f, {1, {2, {3}}}, {0, -1}]").unwrap(),
      "f[{f[1], f[{f[2], f[{f[3]}]}]}]"
    );
  }

  #[test]
  fn map_infinity_level() {
    // Infinity means levels 1 through Infinity (all subexpressions)
    assert_eq!(
      interpret("Map[f, {1, {2, {3}}}, Infinity]").unwrap(),
      "{f[1], f[{f[2], f[{f[3]}]}]}"
    );
    // {0, Infinity} includes level 0 (the whole expression)
    assert_eq!(
      interpret("Map[f, {1, {2, {3}}}, {0, Infinity}]").unwrap(),
      "f[{f[1], f[{f[2], f[{f[3]}]}]}]"
    );
  }

  #[test]
  fn map_operator_form() {
    assert_eq!(
      interpret("Map[f][{1, 2, 3}]").unwrap(),
      "{f[1], f[2], f[3]}"
    );
  }

  #[test]
  fn sort_by_operator_form() {
    assert_eq!(
      interpret("SortBy[Last][{{3, 1}, {1, 2}}]").unwrap(),
      "{{3, 1}, {1, 2}}"
    );
  }

  #[test]
  fn maximal_by_operator_form() {
    assert_eq!(
      interpret("MaximalBy[Last][{{3, 1}, {1, 2}, {2, 5}}]").unwrap(),
      "{{2, 5}}"
    );
  }

  #[test]
  fn minimal_by_operator_form() {
    assert_eq!(
      interpret("MinimalBy[Last][{{3, 1}, {1, 2}, {2, 5}}]").unwrap(),
      "{{3, 1}}"
    );
  }

  #[test]
  fn minimal_maximal_by_association() {
    // On an association, rank by f applied to each value; result is an
    // association of the selected key -> value pairs.
    assert_eq!(
      interpret("MinimalBy[<|\"a\" -> 3, \"b\" -> 1|>, # &]").unwrap(),
      "<|b -> 1|>"
    );
    // Ties keep every extreme entry in original order.
    assert_eq!(
      interpret("MaximalBy[<|\"a\" -> 3, \"b\" -> 1, \"c\" -> 3|>, # &]")
        .unwrap(),
      "<|a -> 3, c -> 3|>"
    );
    // The n-form keeps the n best, sorted by the criterion (stable).
    assert_eq!(
      interpret("MinimalBy[<|\"a\" -> 2, \"b\" -> 3, \"c\" -> 1|>, # &, 2]")
        .unwrap(),
      "<|c -> 1, a -> 2|>"
    );
    assert_eq!(
      interpret("MaximalBy[<|\"a\" -> 2, \"b\" -> 3, \"c\" -> 1|>, # &, 2]")
        .unwrap(),
      "<|b -> 3, a -> 2|>"
    );
  }

  #[test]
  fn group_by_operator_form() {
    assert_eq!(
      interpret("GroupBy[Sign][{1, -1, 2, -2, 3}]").unwrap(),
      "<|1 -> {1, 2, 3}, -1 -> {-1, -2}|>"
    );
  }

  // GroupBy needs a list or association; any other first argument emits
  // ::list1 and stays unevaluated, preserving all arguments.
  #[test]
  fn group_by_non_list_emits_list1() {
    for (input, call) in [
      ("GroupBy[5, EvenQ]", "GroupBy[5, EvenQ]"),
      ("GroupBy[x, EvenQ]", "GroupBy[x, EvenQ]"),
      ("GroupBy[f[1, 2, 3], EvenQ]", "GroupBy[f[1, 2, 3], EvenQ]"),
      // The reducer argument is preserved in the unevaluated form.
      ("GroupBy[5, EvenQ, Total]", "GroupBy[5, EvenQ, Total]"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call);
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains("GroupBy::list1:")
          && m.contains(
            "is not a valid list of Associations or rules or lists of rules."
          )),
        "expected GroupBy::list1 for {input}, got {msgs:?}"
      );
    }
  }

  #[test]
  fn group_by_valid_inputs_emit_nothing() {
    clear_state();
    assert_eq!(
      interpret("GroupBy[{1, 2, 3, 4}, EvenQ]").unwrap(),
      "<|False -> {1, 3}, True -> {2, 4}|>"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("GroupBy::list1")),
      "unexpected list1 message: {msgs:?}"
    );
  }

  #[test]
  fn group_by_with_reducer() {
    assert_eq!(
      interpret("GroupBy[{1, 2, 3, 4, 5, 6}, EvenQ, Total]").unwrap(),
      "<|False -> 9, True -> 12|>"
    );
  }

  #[test]
  fn group_by_with_length_reducer() {
    assert_eq!(
      interpret("GroupBy[{1, 2, 3, 4, 5, 6}, EvenQ, Length]").unwrap(),
      "<|False -> 3, True -> 3|>"
    );
  }

  #[test]
  fn group_by_key_value_rule() {
    // GroupBy[list, f -> g] groups by f and stores g[element].
    assert_eq!(
      interpret("GroupBy[{1, 2, 3, 4}, EvenQ -> (#^2 &)]").unwrap(),
      "<|False -> {1, 9}, True -> {4, 16}|>"
    );
    assert_eq!(
      interpret("GroupBy[{1, 2, 3, 4, 5, 6}, Mod[#, 3] & -> (# * 10 &)]")
        .unwrap(),
      "<|1 -> {10, 40}, 2 -> {20, 50}, 0 -> {30, 60}|>"
    );
  }

  #[test]
  fn group_by_key_value_rule_with_reducer() {
    // GroupBy[list, f -> g, reducer] reduces the transformed groups.
    assert_eq!(
      interpret("GroupBy[Range[10], EvenQ -> (#^2 &), Total]").unwrap(),
      "<|False -> 165, True -> 220|>"
    );
  }

  // On an association, GroupBy groups the values, keeping each group as a
  // sub-association that preserves the original keys.
  #[test]
  fn group_by_association() {
    assert_eq!(
      interpret("GroupBy[<|a -> 1, b -> 2, c -> 3, d -> 4|>, EvenQ]").unwrap(),
      "<|False -> <|a -> 1, c -> 3|>, True -> <|b -> 2, d -> 4|>|>"
    );
  }

  // A reducer is applied to each group's sub-association.
  #[test]
  fn group_by_association_with_reducer() {
    assert_eq!(
      interpret("GroupBy[<|a -> 1, b -> 2, c -> 4|>, EvenQ, Total]").unwrap(),
      "<|False -> 1, True -> 6|>"
    );
    assert_eq!(
      interpret("GroupBy[<|a -> 1, b -> 2, c -> 3|>, OddQ, Length]").unwrap(),
      "<|True -> 2, False -> 1|>"
    );
  }

  // The f -> g form transforms each stored value before grouping.
  #[test]
  fn group_by_association_key_value_rule() {
    assert_eq!(
      interpret("GroupBy[<|a -> 1, b -> 2|>, OddQ -> (# + 10 &)]").unwrap(),
      "<|True -> <|a -> 11|>, False -> <|b -> 12|>|>"
    );
  }

  #[test]
  fn group_by_list_of_classifiers_nested() {
    // GroupBy[list, {f1, f2}] groups by f1, then sub-groups by f2.
    assert_eq!(
      interpret("GroupBy[{1, 2, 3, 4}, {OddQ, # > 2 &}]").unwrap(),
      "<|True -> <|False -> {1}, True -> {3}|>, \
       False -> <|False -> {2}, True -> {4}|>|>"
    );
    assert_eq!(
      interpret("GroupBy[{1, 2, 3, 4, 5, 6}, {OddQ, # > 3 &}]").unwrap(),
      "<|True -> <|False -> {1, 3}, True -> {5}|>, \
       False -> <|False -> {2}, True -> {4, 6}|>|>"
    );
  }

  #[test]
  fn group_by_single_classifier_list_is_flat() {
    // A one-element list classifier behaves like the bare function.
    assert_eq!(
      interpret("GroupBy[Range[6], {EvenQ}]").unwrap(),
      "<|False -> {1, 3, 5}, True -> {2, 4, 6}|>"
    );
  }

  // With a {f1, …, fk} classifier the reducer runs on the innermost groups,
  // not on the top-level association.
  #[test]
  fn group_by_nested_classifiers_reduce_the_innermost_groups() {
    assert_eq!(
      interpret(
        "GroupBy[{{1, a, x}, {1, b, y}, {2, a, z}, {1, a, w}}, \
         {First, #[[2]] &}, Length]"
      )
      .unwrap(),
      "<|1 -> <|a -> 2, b -> 1|>, 2 -> <|a -> 1|>|>"
    );
    assert_eq!(
      interpret(
        "GroupBy[{{1, a, x}, {1, b, y}, {2, a, z}, {1, a, w}}, \
         {First, #[[2]] &, Last}, Length]"
      )
      .unwrap(),
      "<|1 -> <|a -> <|x -> 1, w -> 1|>, b -> <|y -> 1|>|>, \
       2 -> <|a -> <|z -> 1|>|>|>"
    );
    // A one-element classifier list still reduces at the top.
    assert_eq!(
      interpret(
        "GroupBy[{{1, a, x}, {1, b, y}, {2, a, z}, {1, a, w}}, {First}, \
         Length]"
      )
      .unwrap(),
      "<|1 -> 3, 2 -> 1|>"
    );
    assert_eq!(
      interpret("GroupBy[{1, 2, 3, 4}, {EvenQ}, Total]").unwrap(),
      "<|False -> 4, True -> 6|>"
    );
  }

  // The nested classifier form works on associations too: the classifiers see
  // the values and the innermost group keeps the original keys.
  #[test]
  fn group_by_nested_classifiers_on_an_association() {
    assert_eq!(
      interpret(
        "GroupBy[<|p -> {1, x}, q -> {2, y}, r -> {1, z}|>, {First, Last}]"
      )
      .unwrap(),
      "<|1 -> <|x -> <|p -> {1, x}|>, z -> <|r -> {1, z}|>|>, \
       2 -> <|y -> <|q -> {2, y}|>|>|>"
    );
    // One level agrees with the bare-function form.
    assert_eq!(
      interpret("GroupBy[<|p -> {1, x}, q -> {2, y}, r -> {1, z}|>, {First}]")
        .unwrap(),
      interpret("GroupBy[<|p -> {1, x}, q -> {2, y}, r -> {1, z}|>, First]")
        .unwrap()
    );
    assert_eq!(
      interpret(
        "GroupBy[<|p -> {1, x}, q -> {2, y}, r -> {1, z}|>, {First, Last}, \
         Keys]"
      )
      .unwrap(),
      "<|1 -> <|x -> {p}, z -> {r}|>, 2 -> <|y -> {q}|>|>"
    );
  }

  // An empty classifier list does not group at all, so the reducer sees the
  // whole collection.
  #[test]
  fn group_by_empty_classifier_list() {
    assert_eq!(
      interpret("GroupBy[{{1, a}, {1, b}, {2, c}}, {}]").unwrap(),
      "{{1, a}, {1, b}, {2, c}}"
    );
    assert_eq!(
      interpret("GroupBy[{{1, a}, {1, b}, {2, c}}, {}, Length]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("GroupBy[<|p -> 1, q -> 2, r -> 3|>, {}, Length]").unwrap(),
      "3"
    );
  }

  #[test]
  fn counts_by_operator_form() {
    assert_eq!(
      interpret("CountsBy[Sign][{1, -1, 2, -2, 3}]").unwrap(),
      "<|1 -> 3, -1 -> 2|>"
    );
  }

  #[test]
  fn cases_operator_form() {
    assert_eq!(
      interpret("Cases[_Integer][{1, \"a\", 2, \"b\"}]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn cases_repeated_pattern_variable() {
    // Regression: Cases used to ignore bindings so all pairs matched.
    assert_eq!(
      interpret("Cases[{{1, 2}, {2, 1}, {1, 1}, {3, 3}}, {a_, a_}]").unwrap(),
      "{{1, 1}, {3, 3}}"
    );
  }

  #[test]
  fn member_q_operator_form() {
    assert_eq!(interpret("MemberQ[2][{1, 2, 3}]").unwrap(), "True");
  }

  // A `Heads -> True` option puts an expression's head among the parts being
  // searched. The head sits one level below the expression it heads, so `f`
  // in `{f[a]}` is at level 2 — the level of its position `{1, 0}`.
  #[test]
  fn member_q_heads_option_finds_a_head() {
    assert_eq!(
      interpret("MemberQ[{f[a]}, f, {2}, Heads -> True]").unwrap(),
      "True"
    );
  }

  #[test]
  fn member_q_heads_option_respects_the_level() {
    assert_eq!(
      interpret("MemberQ[{f[a]}, f, {3}, Heads -> True]").unwrap(),
      "False"
    );
  }

  // Without the option heads are not searched — that is the default.
  #[test]
  fn member_q_without_heads_option_ignores_heads() {
    assert_eq!(interpret("MemberQ[{f[a]}, f, {2}]").unwrap(), "False");
    assert_eq!(
      interpret("MemberQ[{f[a]}, f, {2}, Heads -> False]").unwrap(),
      "False"
    );
  }

  // The shape Rubi's `FormatLhs` uses to spot a `FunctionOfQ` among a rule's
  // conditions.
  #[test]
  fn member_q_heads_option_over_nested_conditions() {
    assert_eq!(
      interpret(
        "MemberQ[Defer[And[FreeQ[u, x], FunctionOfQ[u, v, x]]], \
         FunctionOfQ, {3}, Heads -> True]"
      )
      .unwrap(),
      "True"
    );
  }

  // A fourth argument that is no option is a malformed option
  // (wolframscript-verified).
  #[test]
  fn member_q_reports_too_many_arguments() {
    clear_state();
    interpret("MemberQ[{1, 2}, 1, 2, 3]").unwrap();
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "MemberQ::nonopt: Options expected (instead of 3) beyond position 3 \
         in MemberQ[{1, 2}, 1, 2, 3]. An option must be a rule or a list of \
         rules."
      )),
      "expected a nonopt message: {msgs:?}"
    );
  }

  #[test]
  fn free_q_operator_form() {
    assert_eq!(interpret("FreeQ[_Integer][{1, 2, x}]").unwrap(), "False");
  }

  #[test]
  fn replace_part_deep() {
    assert_eq!(
      interpret("ReplacePart[{{a, b}, {c, d}}, {2, 1} -> t]").unwrap(),
      "{{a, b}, {t, d}}"
    );
  }

  #[test]
  fn replace_part_head() {
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, 0 -> Times]").unwrap(),
      "a*b*c"
    );
  }

  #[test]
  fn replace_part_multiple_rules() {
    assert_eq!(
      interpret("ReplacePart[{{a, b}, {c, d}}, {{2, 1} -> t, {1, 1} -> t}]")
        .unwrap(),
      "{{t, b}, {t, d}}"
    );
  }

  #[test]
  fn replace_part_multiple_positions() {
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, {{1}, {2}} -> t]").unwrap(),
      "{t, t, c}"
    );
  }

  #[test]
  fn replace_part_rule_delayed() {
    assert_eq!(
      interpret("n = 0; ReplacePart[{a, b, c, d}, {{1}, {3}} :> n++]").unwrap(),
      "{0, b, 1, d}"
    );
  }

  // ReplacePart addresses operator expressions by their FullForm parts, so a
  // power x^2 = Power[x, 2] has part 1 = x and part 2 = 2.
  #[test]
  fn replace_part_power() {
    assert_eq!(interpret("ReplacePart[x^2, 1 -> y]").unwrap(), "y^2");
    assert_eq!(interpret("ReplacePart[x^2, 2 -> 3]").unwrap(), "x^3");
    // Nested: the base of Sin[x]^2 is Sin[x]; part {1, 1} is its argument.
    assert_eq!(
      interpret("ReplacePart[Sin[x]^2, {1, 1} -> y]").unwrap(),
      "Sin[y]^2"
    );
  }

  // A rule is `Rule[lhs, rhs]`, so ReplacePart reaches into it by position the
  // same way it reaches into any other expression. Rubi's `FixIntRules[]`
  // rewrites its whole rule base this way; before this worked, ReplacePart
  // silently returned held rules unchanged.
  #[test]
  fn replace_part_into_rule() {
    assert_eq!(interpret("ReplacePart[a -> b, 2 -> c]").unwrap(), "a -> c");
    assert_eq!(
      interpret("ReplacePart[a :> b, {1 -> p, 2 -> q}]").unwrap(),
      "p :> q"
    );
    assert_eq!(
      interpret("ReplacePart[a -> b, 0 -> RuleDelayed]").unwrap(),
      "a :> b"
    );
    // A deep path through a delayed rule into a Condition's held right side.
    assert_eq!(
      interpret(
        "ReplacePart[HoldPattern[f[x_]] :> Condition[a + b, test], \
         {{2, 1, 1} -> xx, {2, 1, 2} -> yy}]"
      )
      .unwrap(),
      "HoldPattern[f[x_]] :> xx + yy /; test"
    );
  }

  // `x_Symbol` is `Pattern[x, Blank[Symbol]]`, so part 1 is the name.
  #[test]
  fn replace_part_into_pattern() {
    assert_eq!(
      interpret("ReplacePart[x_Symbol, 1 -> y]").unwrap(),
      "y_Symbol"
    );
  }

  // FullForm shows Infinity as DirectedInfinity[1], but wolframscript still
  // leaves it alone here.
  #[test]
  fn replace_part_infinity_unchanged() {
    assert_eq!(
      interpret("ReplacePart[Infinity, 1 -> 2]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn replace_part_out_of_range_returns_original() {
    // Out-of-range positions are silently ignored, matching wolframscript.
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, 4 -> t]").unwrap(),
      "{a, b, c}"
    );
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, -10 -> t]").unwrap(),
      "{a, b, c}"
    );
  }

  #[test]
  fn replace_part_association() {
    // Key[k], a bare key, and an integer position all replace a value.
    assert_eq!(
      interpret(r#"ReplacePart[<|"a" -> 1, "b" -> 2|>, Key["a"] -> 9]"#)
        .unwrap(),
      "<|a -> 9, b -> 2|>"
    );
    assert_eq!(
      interpret(r#"ReplacePart[<|"a" -> 1, "b" -> 2|>, "a" -> 9]"#).unwrap(),
      "<|a -> 9, b -> 2|>"
    );
    assert_eq!(
      interpret(r#"ReplacePart[<|"a" -> 1, "b" -> 2|>, 1 -> 9]"#).unwrap(),
      "<|a -> 9, b -> 2|>"
    );
    // Multiple rules at once.
    assert_eq!(
      interpret(
        r#"ReplacePart[<|"a" -> 1, "b" -> 2, "c" -> 3|>, {1 -> x, 3 -> z}]"#
      )
      .unwrap(),
      "<|a -> x, b -> 2, c -> z|>"
    );
  }

  // ReplacePart[expr, new, pos] is the same replacement written the other way
  // round, for a single position or a list of them.
  #[test]
  fn replace_part_positional_form() {
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, x, 2]").unwrap(),
      "{a, x, c}"
    );
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, x, -1]").unwrap(),
      "{a, b, x}"
    );
    // Position 0 replaces the head.
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, x, 0]").unwrap(),
      "x[a, b, c]"
    );
    assert_eq!(
      interpret("ReplacePart[g[a, b, c], x, 2]").unwrap(),
      "g[a, x, c]"
    );
    assert_eq!(
      interpret("ReplacePart[{{a, b}, {c, d}}, x, {1, 2}]").unwrap(),
      "{{a, x}, {c, d}}"
    );
    assert_eq!(
      interpret("ReplacePart[{a, b, c, d}, x, {{1}, {3}}]").unwrap(),
      "{x, b, x, d}"
    );
    // Operator expressions are addressed by their FullForm parts.
    assert_eq!(
      interpret("ReplacePart[a + b + c^n, y, {3, 2}]").unwrap(),
      "a + b + c^y"
    );
    // An empty position names no part, so nothing changes.
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, x, {}]").unwrap(),
      "{a, b, c}"
    );
  }

  // The positional form only takes machine integers, and unlike the rule form
  // it complains about a part that does not exist instead of doing nothing.
  #[test]
  fn replace_part_positional_form_is_strict() {
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, x, 5]").unwrap(),
      "ReplacePart[{a, b, c}, x, 5]"
    );
    // The rule form stays silent on the same position.
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, 5 -> x]").unwrap(),
      "{a, b, c}"
    );
    assert_eq!(
      interpret("ReplacePart[{{a, b}, {c, d}}, xx, {i_, i_}]").unwrap(),
      "ReplacePart[{{a, b}, {c, d}}, xx, {i_, i_}]"
    );
    // …though the rule form does accept a pattern position.
    assert_eq!(
      interpret("ReplacePart[{{a, b}, {c, d}}, {i_, i_} -> xx]").unwrap(),
      "{{xx, b}, {c, xx}}"
    );
    assert_eq!(
      interpret(r#"ReplacePart[<|"a" -> 1, "b" -> 2|>, x, Key["a"]]"#).unwrap(),
      "ReplacePart[<|a -> 1, b -> 2|>, x, Key[a]]"
    );
    assert_eq!(
      interpret(r#"ReplacePart[<|"a" -> 1, "b" -> 2|>, x, 1]"#).unwrap(),
      "ReplacePart[<|a -> 1, b -> 2|>, x, 1]"
    );
  }

  #[test]
  fn map_on_power_expression() {
    // Map[f, x^2] applies f to each part of Power[x, 2]
    assert_eq!(interpret("Map[f, x^2]").unwrap(), "f[x]^f[2]");
  }

  #[test]
  fn map_on_function_call() {
    // Map[f, g[a, b, c]] applies f to each argument of g
    assert_eq!(
      interpret("Map[f, g[a, b, c]]").unwrap(),
      "g[f[a], f[b], f[c]]"
    );
  }

  #[test]
  fn map_on_plus_expression() {
    // Map[f, x + y] applies f to each summand
    assert_eq!(interpret("Map[f, x + y]").unwrap(), "f[x] + f[y]");
  }

  #[test]
  fn map_on_atom_unevaluated() {
    // Map on an atom should return the atom unchanged
    assert_eq!(interpret("Map[f, x]").unwrap(), "x");
  }

  #[test]
  fn map_recursive_user_function() {
    // Regression test for issue #68: Map with user-defined recursive function
    assert_eq!(
      interpret(
        "TrigSimplify[expr_] := expr /; AtomQ[expr]\n\
         TrigSimplify[expr_] := expr /; Head[expr] === If\n\
         TrigSimplify[expr_] := Map[TrigSimplify, expr]\n\
         TrigSimplify[x^2]"
      )
      .unwrap(),
      "x^2"
    );
  }

  #[test]
  fn map_at_operator_form() {
    assert_eq!(
      interpret("MapAt[f, -1][{a, b, c}]").unwrap(),
      "{a, b, f[c]}"
    );
  }

  #[test]
  fn normalize_complex() {
    assert_eq!(interpret("Normalize[1 + I]").unwrap(), "(1 + I)/Sqrt[2]");
  }

  // A vector with complex (non-Integer/Real) entries evaluates its
  // Abs-of-squares norm instead of leaving Sqrt[Abs[1]^2 + Abs[I]^2].
  #[test]
  fn normalize_vector_complex_entries() {
    assert_eq!(
      interpret("Normalize[{1, I}]").unwrap(),
      "{1/Sqrt[2], I/Sqrt[2]}"
    );
    assert_eq!(interpret("Normalize[{3, 4 I}]").unwrap(), "{3/5, (4*I)/5}");
    assert_eq!(
      interpret("Normalize[{1 + I, 1 - I}]").unwrap(),
      "{1/2 + I/2, 1/2 - I/2}"
    );
    // A fully symbolic vector keeps the Abs form.
    assert_eq!(
      interpret("Normalize[{a, b}]").unwrap(),
      "{a/Sqrt[Abs[a]^2 + Abs[b]^2], b/Sqrt[Abs[a]^2 + Abs[b]^2]}"
    );
  }

  #[test]
  fn normalize_with_norm_function() {
    assert_eq!(interpret("Normalize[{3, 4}, Norm]").unwrap(), "{3/5, 4/5}");
  }

  #[test]
  fn normalize_with_custom_norm() {
    assert_eq!(
      interpret("Normalize[{1, 2, 3}, (Max[Abs[#]] &)]").unwrap(),
      "{1/3, 2/3, 1}"
    );
  }

  #[test]
  fn keys_list_of_rules() {
    assert_eq!(interpret("Keys[{a -> x, b -> y}]").unwrap(), "{a, b}");
  }

  #[test]
  fn keys_list_of_rules_order() {
    assert_eq!(
      interpret("Keys[{c -> z, b -> y, a -> x}]").unwrap(),
      "{c, b, a}"
    );
  }

  #[test]
  fn values_list_of_rules() {
    assert_eq!(interpret("Values[{a -> x, b -> y}]").unwrap(), "{x, y}");
  }

  #[test]
  fn values_list_of_rules_order() {
    assert_eq!(
      interpret("Values[{c -> z, b -> y, a -> x}]").unwrap(),
      "{z, y, x}"
    );
  }

  #[test]
  fn first_empty_list() {
    assert_eq!(interpret("First[{}]").unwrap(), "First[{}]");
  }

  #[test]
  fn last_empty_list() {
    assert_eq!(interpret("Last[{}]").unwrap(), "Last[{}]");
  }

  #[test]
  fn rest_empty_list() {
    assert_eq!(interpret("Rest[{}]").unwrap(), "Rest[{}]");
  }

  #[test]
  fn pad_left_cyclic_with_offset() {
    assert_eq!(
      interpret("PadLeft[{1, 2, 3}, 10, {a, b, c}, 2]").unwrap(),
      "{b, c, a, b, c, 1, 2, 3, a, b}"
    );
  }

  #[test]
  fn pad_right_cyclic_with_offset() {
    assert_eq!(
      interpret("PadRight[{1, 2, 3}, 10, {a, b, c}, 2]").unwrap(),
      "{b, c, 1, 2, 3, a, b, c, a, b}"
    );
  }

  #[test]
  fn pad_left_cyclic_no_offset() {
    assert_eq!(
      interpret("PadLeft[{1, 2, 3}, 9, {a, b, c}]").unwrap(),
      "{a, b, c, a, b, c, 1, 2, 3}"
    );
  }

  #[test]
  fn pad_right_cyclic_no_offset() {
    assert_eq!(
      interpret("PadRight[{1, 2, 3}, 9, {a, b, c}]").unwrap(),
      "{1, 2, 3, a, b, c, a, b, c}"
    );
  }

  #[test]
  fn pad_left_negative_offset_drops_tail() {
    assert_eq!(
      interpret("PadLeft[{a, b, c}, 7, 0, -1]").unwrap(),
      "{0, 0, 0, 0, 0, a, b}"
    );
  }

  #[test]
  fn pad_left_negative_offset_drops_more_tail() {
    assert_eq!(
      interpret("PadLeft[{a, b, c}, 7, x, -2]").unwrap(),
      "{x, x, x, x, x, x, a}"
    );
  }

  #[test]
  fn pad_left_positive_offset_drops_head() {
    assert_eq!(
      interpret("PadLeft[{a, b, c}, 7, x, 5]").unwrap(),
      "{b, c, x, x, x, x, x}"
    );
  }

  #[test]
  fn pad_right_negative_offset_drops_head() {
    assert_eq!(
      interpret("PadRight[{a, b, c}, 7, x, -1]").unwrap(),
      "{b, c, x, x, x, x, x}"
    );
  }

  #[test]
  fn pad_right_positive_offset_drops_tail() {
    assert_eq!(
      interpret("PadRight[{a, b, c}, 7, x, 5]").unwrap(),
      "{x, x, x, x, x, a, b}"
    );
  }

  #[test]
  fn pad_right_cyclic_offset_non_divisible_cycle_len() {
    // cycle_len=2 does not divide len=3, so wrong-anchor cycling would
    // produce the wrong result here.
    assert_eq!(
      interpret("PadRight[{a, b, c}, 6, {x, y}, 1]").unwrap(),
      "{y, a, b, c, y, x}"
    );
  }

  #[test]
  fn pad_right_cyclic_offset_len3_cycle2() {
    assert_eq!(
      interpret("PadRight[{a, b, c}, 7, {x, y}, 2]").unwrap(),
      "{x, y, a, b, c, y, x}"
    );
  }
}

mod array_filter {
  use super::*;

  // ArrayFilter[f, list, r] applies f to every radius-r block, replicating
  // edge elements so each block has 2r+1 entries.
  #[test]
  fn one_dimensional() {
    assert_eq!(
      interpret("ArrayFilter[Mean, {1, 2, 3, 4, 5}, 1]").unwrap(),
      "{4/3, 2, 3, 4, 14/3}"
    );
    assert_eq!(
      interpret("ArrayFilter[Total, {1, 2, 3, 4, 5}, 1]").unwrap(),
      "{4, 6, 9, 12, 14}"
    );
    assert_eq!(
      interpret("ArrayFilter[Max, {1, 5, 2, 8, 3}, 1]").unwrap(),
      "{5, 5, 8, 8, 8}"
    );
  }

  // The whole block (a List) is passed to a symbolic head; edges replicate.
  #[test]
  fn passes_whole_block() {
    assert_eq!(
      interpret("ArrayFilter[f, {1, 2, 3}, 1]").unwrap(),
      "{f[{1, 1, 2}], f[{1, 2, 3}], f[{2, 3, 3}]}"
    );
  }

  // Radius 0 leaves a singleton block per element.
  #[test]
  fn radius_zero() {
    assert_eq!(
      interpret("ArrayFilter[Mean, {1, 2, 3}, 0]").unwrap(),
      "{1, 2, 3}"
    );
  }

  // A radius larger than the array still works via edge replication.
  #[test]
  fn radius_beyond_bounds() {
    assert_eq!(
      interpret("ArrayFilter[Total, {1, 2, 3}, 5]").unwrap(),
      "{20, 22, 24}"
    );
  }

  // 2D arrays use a square block; f receives the sub-matrix.
  #[test]
  fn two_dimensional() {
    assert_eq!(
      interpret("ArrayFilter[Total, {{1, 2}, {3, 4}}, 1]").unwrap(),
      "{{{5, 5, 8}, {5, 8, 8}}, {{7, 7, 10}, {7, 10, 10}}}"
    );
  }

  // A list gives the radius of each dimension.
  #[test]
  fn list_radius() {
    assert_eq!(
      interpret("ArrayFilter[Mean, {1, 2, 3, 4}, {1}]").unwrap(),
      "{4/3, 2, 3, 11/3}"
    );
  }
}

mod max_min_detect {
  use super::*;

  // MaxDetect/MinDetect mark the regional extrema of a numeric list.
  #[test]
  fn basic_peaks_and_valleys() {
    assert_eq!(
      interpret("MaxDetect[{1, 3, 2, 5, 4}]").unwrap(),
      "{0, 1, 0, 1, 0}"
    );
    assert_eq!(
      interpret("MinDetect[{1, 3, 2, 5, 4}]").unwrap(),
      "{1, 0, 1, 0, 1}"
    );
  }

  #[test]
  fn plateaus() {
    // A flat peak marks the whole run.
    assert_eq!(
      interpret("MaxDetect[{1, 3, 3, 2}]").unwrap(),
      "{0, 1, 1, 0}"
    );
    // A boundary plateau still counts.
    assert_eq!(
      interpret("MaxDetect[{3, 3, 1, 2}]").unwrap(),
      "{1, 1, 0, 1}"
    );
    assert_eq!(
      interpret("MinDetect[{3, 1, 1, 3}]").unwrap(),
      "{0, 1, 1, 0}"
    );
  }

  #[test]
  fn monotonic_and_uniform() {
    // Only the high endpoint of an increasing run is a maximum.
    assert_eq!(interpret("MaxDetect[{1, 2, 3}]").unwrap(), "{0, 0, 1}");
    assert_eq!(
      interpret("MaxDetect[{5, 4, 3, 2}]").unwrap(),
      "{1, 0, 0, 0}"
    );
    // An all-equal list is one regional maximum.
    assert_eq!(interpret("MaxDetect[{5, 5, 5}]").unwrap(), "{1, 1, 1}");
    // Both endpoints of a valley are maxima.
    assert_eq!(interpret("MaxDetect[{3, 1, 3}]").unwrap(), "{1, 0, 1}");
  }

  #[test]
  fn single_and_reals() {
    assert_eq!(interpret("MaxDetect[{7}]").unwrap(), "{1}");
    assert_eq!(
      interpret("MaxDetect[{1.0, 2.5, 1.5}]").unwrap(),
      "{0, 1, 0}"
    );
  }

  #[test]
  fn empty_stays_unevaluated() {
    assert_eq!(interpret("MaxDetect[{}]").unwrap(), "MaxDetect[{}]");
  }

  // A rectangular numeric matrix uses 2-D 8-connected regional-extrema
  // detection (flat zones grouped diagonally).
  #[test]
  fn matrix_eight_connected() {
    // Diagonal neighbors join a flat zone, so {2, 2} is one region.
    assert_eq!(interpret("MaxDetect[{{1, 2, 1}}]").unwrap(), "{{0, 1, 0}}");
    assert_eq!(
      interpret("MaxDetect[{{1, 2, 1}, {2, 3, 2}, {1, 2, 1}}]").unwrap(),
      "{{0, 0, 0}, {0, 1, 0}, {0, 0, 0}}"
    );
    // Two 2's are one 8-connected zone; it touches the higher 3, so neither
    // is a maximum — only the 3 is.
    assert_eq!(
      interpret("MaxDetect[{{2, 0, 0}, {0, 2, 3}}]").unwrap(),
      "{{0, 0, 0}, {0, 0, 1}}"
    );
    assert_eq!(interpret("MinDetect[{{2, 1, 2}}]").unwrap(), "{{0, 1, 0}}");
    // A uniform matrix is a single regional maximum.
    assert_eq!(
      interpret("MaxDetect[{{5, 5}, {5, 5}}]").unwrap(),
      "{{1, 1}, {1, 1}}"
    );
  }
}

mod parallel_array {
  use super::*;

  // ParallelArray is the serial Array in Woxi (evaluated sequentially).
  #[test]
  fn pure_function() {
    assert_eq!(
      interpret("ParallelArray[#^2 &, 4]").unwrap(),
      "{1, 4, 9, 16}"
    );
  }

  #[test]
  fn symbolic_head() {
    assert_eq!(
      interpret("ParallelArray[f, 3]").unwrap(),
      "{f[1], f[2], f[3]}"
    );
  }

  #[test]
  fn with_origin() {
    assert_eq!(
      interpret("ParallelArray[f, 3, 0]").unwrap(),
      "{f[0], f[1], f[2]}"
    );
  }

  #[test]
  fn multi_dimensional() {
    assert_eq!(
      interpret("ParallelArray[Times, {2, 3}]").unwrap(),
      "{{1, 2, 3}, {2, 4, 6}}"
    );
  }

  #[test]
  fn multi_dim_with_origins() {
    assert_eq!(
      interpret("ParallelArray[f, {2, 2}, {1, 0}]").unwrap(),
      "{{f[1, 0], f[1, 1]}, {f[2, 0], f[2, 1]}}"
    );
  }
}

mod parallel_select {
  use super::*;

  // ParallelSelect is the serial Select in Woxi (evaluated sequentially).
  #[test]
  fn predicate_symbol() {
    assert_eq!(
      interpret("ParallelSelect[{1, 2, 3, 4}, EvenQ]").unwrap(),
      "{2, 4}"
    );
  }

  #[test]
  fn pure_function() {
    assert_eq!(
      interpret("ParallelSelect[Range[10], # > 7 &]").unwrap(),
      "{8, 9, 10}"
    );
  }

  #[test]
  fn with_max_count() {
    assert_eq!(
      interpret("ParallelSelect[Range[10], # > 3 &, 2]").unwrap(),
      "{4, 5}"
    );
  }

  #[test]
  fn keeps_non_list_head() {
    assert_eq!(
      interpret("ParallelSelect[f[1, 2, 3, 4], EvenQ]").unwrap(),
      "f[2, 4]"
    );
  }

  #[test]
  fn filters_association() {
    assert_eq!(
      interpret("ParallelSelect[<|\"a\" -> 1, \"b\" -> 2|>, EvenQ]").unwrap(),
      "<|b -> 2|>"
    );
  }

  #[test]
  fn no_match_gives_empty_list() {
    assert_eq!(interpret("ParallelSelect[{1, 3, 5}, EvenQ]").unwrap(), "{}");
  }

  #[test]
  fn too_many_arguments_stays_unevaluated() {
    let r = woxi::interpret_with_stdout("ParallelSelect[1, 2, 3, 4]").unwrap();
    assert_eq!(r.result, "ParallelSelect[1, 2, 3, 4]");
    // A surplus argument to a function with options is a malformed option.
    assert_eq!(
      r.warnings,
      vec![
        "ParallelSelect::nonopt: Options expected (instead of 4) beyond \
         position 3 in ParallelSelect[1, 2, 3, 4]. An option must be a rule \
         or a list of rules."
      ]
    );
  }

  #[test]
  fn attributes_match_wolframscript() {
    assert_eq!(
      interpret("Attributes[ParallelSelect]").unwrap(),
      "{Protected, ReadProtected}"
    );
  }
}

mod parallel_cases {
  use super::*;

  // ParallelCases is the serial Cases in Woxi (evaluated sequentially).
  #[test]
  fn pattern_match() {
    assert_eq!(
      interpret("ParallelCases[{1, a, 2, b, 3}, _Integer]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn level_specification() {
    assert_eq!(
      interpret("ParallelCases[{{1, 2}, {3, 4}}, _Integer, {2}]").unwrap(),
      "{1, 2, 3, 4}"
    );
  }

  #[test]
  fn all_level_specification() {
    assert_eq!(
      interpret("ParallelCases[{{1, 2}, {3, 4}}, _Integer, All]").unwrap(),
      "{1, 2, 3, 4}"
    );
  }

  #[test]
  fn with_max_count() {
    assert_eq!(
      interpret("ParallelCases[{1, 2, 3, 4, 5}, _Integer, {1}, 2]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn delayed_rule_transforms_matches() {
    assert_eq!(
      interpret("ParallelCases[{1, 2, 3}, x_ :> x^2]").unwrap(),
      "{1, 4, 9}"
    );
  }

  #[test]
  fn condition_pattern() {
    assert_eq!(
      interpret("ParallelCases[{1, 2, 3, 4}, x_ /; x > 2]").unwrap(),
      "{3, 4}"
    );
  }

  // A call the serial `Cases` cannot make sense of has nothing to
  // parallelize, so it is handed to `Cases` — which leaves it alone — after
  // the warning wolframscript prints.
  #[test]
  fn single_argument_falls_back_to_the_serial_head() {
    let result = interpret_with_stdout("ParallelCases[{1, 2}]").unwrap();
    assert_eq!(result.result, "Cases[{1, 2}]");
    assert_eq!(
      result.stdout,
      "\nParallelCases::nopar1: Cases[{1, 2}] cannot be parallelized; \
       proceeding with sequential evaluation.\n"
    );
    let sel = interpret_with_stdout("ParallelSelect[{1, 2}]").unwrap();
    assert_eq!(sel.result, "Select[{1, 2}]");
  }

  // Capping the number of matches is the one `Select` argument form that has
  // no parallel implementation: it warns and evaluates sequentially, so the
  // answer still comes back.
  #[test]
  fn a_match_count_cannot_be_parallelized() {
    let result =
      interpret_with_stdout("ParallelSelect[{1, 2, 3, 4, 5}, # > 3 &, 2]")
        .unwrap();
    assert_eq!(result.result, "{4, 5}");
    assert_eq!(
      result.stdout,
      "\nParallelSelect::nopar1: Select[{1, 2, 3, 4, 5}, #1 > 3 & , 2] \
       cannot be parallelized; proceeding with sequential evaluation.\n"
    );
    // Without the count there is nothing to warn about.
    let plain =
      interpret_with_stdout("ParallelSelect[{1, 2, 3, 4}, EvenQ]").unwrap();
    assert_eq!(plain.result, "{2, 4}");
    assert_eq!(plain.stdout, "");
  }

  #[test]
  fn attributes_match_wolframscript() {
    assert_eq!(
      interpret("Attributes[ParallelCases]").unwrap(),
      "{Protected, ReadProtected}"
    );
  }
}

mod angle_path {
  use super::*;

  #[test]
  fn empty() {
    assert_eq!(interpret("AnglePath[{}]").unwrap(), "{{0, 0}}");
  }

  #[test]
  fn numeric_angles() {
    let result = interpret("AnglePath[{0.5, -0.3, 0.1}]").unwrap();
    assert!(result.starts_with("{{0., 0.}, {0.877582"));
  }

  #[test]
  fn symbolic_integer_angles() {
    assert_eq!(
      interpret("AnglePath[{1, 1}]").unwrap(),
      "{{0, 0}, {Cos[1], Sin[1]}, {Cos[1] + Cos[2], Sin[1] + Sin[2]}}"
    );
  }

  #[test]
  fn symbolic_variable_angles() {
    // Pure symbolic variables must yield Cos/Sin expressions, matching
    // wolframscript byte-for-byte.
    assert_eq!(
      interpret("AnglePath[{a, b}]").unwrap(),
      "{{0, 0}, {Cos[a], Sin[a]}, {Cos[a] + Cos[a + b], Sin[a] + Sin[a + b]}}"
    );
  }

  #[test]
  fn two_argument_form() {
    // AnglePath[{{x0, y0}, θ0}, steps] starts at {x0,y0} facing θ0.
    assert_eq!(
      interpret(
        "AnglePath[{{1, 1}, 90 Degree}, {{1, 90 Degree}, {2, 90 Degree}, {1, 90 Degree}, {2, 90 Degree}}]"
      )
      .unwrap(),
      "{{1, 1}, {0, 1}, {0, -1}, {1, -1}, {1, 1}}"
    );
  }

  #[test]
  fn long_numeric_path_is_machine_precision() {
    // A numeric path of 100 or more steps (e.g. a turtle-graphics curve
    // built from {1, 0} steps and ±Pi/2 turns) is computed in machine
    // numbers, as in wolframscript, even from exact steps.
    assert_eq!(
      interpret(
        "Last[AnglePath[Flatten[Table[{{1, 0}, {0, Pi/2}, {1, 0}, {0, -Pi/2}}, {5000}], 1]]]"
      )
      .unwrap(),
      "{5000., 5000.}"
    );
    assert_eq!(
      interpret("Last[AnglePath[Pi/2 Table[(-1)^n, {n, 0, 5000}]]]").unwrap(),
      "{2500., 2501.}"
    );
    assert_eq!(
      interpret("AnglePath[Pi/2 Table[(-1)^k, {k, 1, 100}]][[;; 2]]").unwrap(),
      "{{0., 0.}, {6.123233995736766*^-17, -1.}}"
    );
    assert_eq!(
      interpret("AnglePath[{1, 1}, Pi/2 Table[(-1)^k, {k, 1, 100}]][[;; 2]]")
        .unwrap(),
      "{{1., 1.}, {1., 0.}}"
    );
    // With 99 steps it stays exact.
    assert_eq!(
      interpret("Last[AnglePath[Pi/2 Table[(-1)^k, {k, 1, 99}]]]").unwrap(),
      "{49, -50}"
    );
  }

  #[test]
  fn long_symbolic_path_stays_exact() {
    // A long symbolic path keeps exact coordinates and is accumulated in
    // linear time, not by re-summing every earlier step.
    assert_eq!(
      interpret("AnglePath[Table[a, {300}]][[3]]").unwrap(),
      "{Cos[a] + Cos[2*a], Sin[a] + Sin[2*a]}"
    );
  }

  #[test]
  fn exact_step_angle_pairs() {
    assert_eq!(
      interpret("AnglePath[{{1, 0}, {0, Pi/2}, {1, 0}, {2, Pi/3}}]").unwrap(),
      "{{0, 0}, {1, 0}, {1, 0}, {1, 1}, {1 - Sqrt[3], 2}}"
    );
  }

  #[test]
  fn step_angle_pairs() {
    let result =
      interpret("AnglePath[{{1, 0.5}, {2, -0.3}, {0.5, 0.1}}]").unwrap();
    assert!(result.starts_with("{{0., 0.}, {0.877582"));
  }

  #[test]
  fn length_is_n_plus_1() {
    assert_eq!(
      interpret("Length[AnglePath[{1.0, 2.0, 3.0}]]").unwrap(),
      "4"
    );
  }

  #[test]
  fn with_random_real() {
    // The primary use case: AnglePath with RandomReal
    assert_eq!(
      interpret("Length[AnglePath[RandomReal[{-1, 1}, {100}]]]").unwrap(),
      "101"
    );
  }
}

mod array_flatten {
  use super::*;

  #[test]
  fn two_by_two_blocks() {
    assert_eq!(
      interpret(
        "ArrayFlatten[{{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}, {{{9, 10}, {11, 12}}, {{13, 14}, {15, 16}}}}]"
      )
      .unwrap(),
      "{{1, 2, 5, 6}, {3, 4, 7, 8}, {9, 10, 13, 14}, {11, 12, 15, 16}}"
    );
  }

  #[test]
  fn identity_with_zeros() {
    assert_eq!(
      interpret(
        "ArrayFlatten[{{IdentityMatrix[2], {{0},{0}}}, {{{0, 0}}, {{1}}}}]"
      )
      .unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn scalar_blocks() {
    assert_eq!(
      interpret("ArrayFlatten[{{a, b}, {c, d}}]").unwrap(),
      "{{a, b}, {c, d}}"
    );
  }

  #[test]
  fn scalar_zero_expanded_to_block() {
    assert_eq!(
      interpret("ArrayFlatten[{{{{1, 0}, {0, 1}}, 0}, {0, {{2, 0}, {0, 2}}}}]")
        .unwrap(),
      "{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 2, 0}, {0, 0, 0, 2}}"
    );
  }

  #[test]
  fn block_diagonal_with_scalar_zeros() {
    assert_eq!(
      interpret(
        "ArrayFlatten[{{IdentityMatrix[2], 0}, {0, IdentityMatrix[3]}}]"
      )
      .unwrap(),
      "{{1, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 1, 0}, {0, 0, 0, 0, 1}}"
    );
  }

  // ArrayFlatten[a, r] glues a depth-2r block array; r = 1 concatenates the
  // top-level blocks along their first axis.
  #[test]
  fn rank_one_concatenates_blocks() {
    assert_eq!(
      interpret("ArrayFlatten[{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}, 1]")
        .unwrap(),
      "{{1, 2}, {3, 4}, {5, 6}, {7, 8}}"
    );
    assert_eq!(
      interpret("ArrayFlatten[{{{{1, 2}}, {{3, 4}}}}, 1]").unwrap(),
      "{{{1, 2}}, {{3, 4}}}"
    );
    assert_eq!(
      interpret("ArrayFlatten[{IdentityMatrix[2], 2 IdentityMatrix[2]}, 1]")
        .unwrap(),
      "{{1, 0}, {0, 1}, {2, 0}, {0, 2}}"
    );
  }

  // Explicit r = 2 is the default, including scalar-zero block padding.
  #[test]
  fn rank_two_matches_default() {
    assert_eq!(
      interpret("ArrayFlatten[{{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}}, 2]")
        .unwrap(),
      "{{1, 2, 5, 6}, {3, 4, 7, 8}}"
    );
    assert_eq!(
      interpret(
        "ArrayFlatten[{{IdentityMatrix[2], 0}, {0, IdentityMatrix[2]}}, 2]"
      )
      .unwrap(),
      "{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}"
    );
  }
}

mod pdf {
  use super::*;

  #[test]
  fn normal_standard() {
    assert_eq!(
      interpret("PDF[NormalDistribution[0, 1], x]").unwrap(),
      "1/(E^(x^2/2)*Sqrt[2*Pi])"
    );
  }

  #[test]
  fn normal_symbolic() {
    assert_eq!(
      interpret("PDF[NormalDistribution[mu, sigma], x]").unwrap(),
      "1/(E^((-mu + x)^2/(2*sigma^2))*Sqrt[2*Pi]*sigma)"
    );
  }

  #[test]
  fn normal_numeric_point() {
    assert_eq!(
      interpret("PDF[NormalDistribution[0, 1], 0]").unwrap(),
      "1/Sqrt[2*Pi]"
    );
  }

  #[test]
  fn normal_at_one() {
    assert_eq!(
      interpret("PDF[NormalDistribution[0, 1], 1]").unwrap(),
      "1/Sqrt[2*E*Pi]"
    );
  }

  #[test]
  fn normal_default_args() {
    assert_eq!(
      interpret("PDF[NormalDistribution[], x]").unwrap(),
      "1/(E^(x^2/2)*Sqrt[2*Pi])"
    );
  }

  #[test]
  fn uniform_standard() {
    assert_eq!(
      interpret("PDF[UniformDistribution[{0, 1}], x]").unwrap(),
      "Piecewise[{{1, 0 <= x <= 1}}, 0]"
    );
  }

  #[test]
  fn uniform_symbolic() {
    assert_eq!(
      interpret("PDF[UniformDistribution[{a, b}], x]").unwrap(),
      "Piecewise[{{(-a + b)^(-1), a <= x <= b}}, 0]"
    );
  }

  #[test]
  fn uniform_default() {
    assert_eq!(
      interpret("PDF[UniformDistribution[], x]").unwrap(),
      "Piecewise[{{1, 0 <= x <= 1}}, 0]"
    );
  }

  #[test]
  fn exponential_symbolic() {
    assert_eq!(
      interpret("PDF[ExponentialDistribution[lambda], x]").unwrap(),
      "Piecewise[{{lambda/E^(lambda*x), x >= 0}}, 0]"
    );
  }

  #[test]
  fn exponential_numeric() {
    assert_eq!(
      interpret("PDF[ExponentialDistribution[2], x]").unwrap(),
      "Piecewise[{{2/E^(2*x), x >= 0}}, 0]"
    );
  }

  #[test]
  fn poisson_symbolic() {
    assert_eq!(
      interpret("PDF[PoissonDistribution[mu], k]").unwrap(),
      "Piecewise[{{mu^k/(E^mu*k!), k >= 0}}, 0]"
    );
  }

  #[test]
  fn bernoulli_symbolic() {
    assert_eq!(
      interpret("PDF[BernoulliDistribution[p], k]").unwrap(),
      "Piecewise[{{1 - p, k == 0}, {p, k == 1}}, 0]"
    );
  }

  #[test]
  fn unknown_distribution_unevaluated() {
    assert_eq!(
      interpret("PDF[SomeDistribution[1, 2], x]").unwrap(),
      "PDF[SomeDistribution[1, 2], x]"
    );
  }

  #[test]
  fn distribution_symbols_are_inert() {
    assert_eq!(
      interpret("ExponentialDistribution[3]").unwrap(),
      "ExponentialDistribution[3]"
    );
    assert_eq!(
      interpret("PoissonDistribution[5]").unwrap(),
      "PoissonDistribution[5]"
    );
    assert_eq!(
      interpret("BernoulliDistribution[0.5]").unwrap(),
      "BernoulliDistribution[0.5]"
    );
  }

  #[test]
  fn uniform_distribution_default() {
    assert_eq!(
      interpret("UniformDistribution[]").unwrap(),
      "UniformDistribution[{0, 1}]"
    );
  }
}

mod nearest {
  use super::*;

  #[test]
  fn basic_tie() {
    assert_eq!(interpret("Nearest[{1, 3, 5, 7, 9}, 4]").unwrap(), "{3, 5}");
  }

  // Exact irrational coordinates are measured by their value, and exact
  // ties among them all count.
  #[test]
  fn exact_irrational_points() {
    assert_eq!(
      interpret("Nearest[CirclePoints[4], {0, 5}]").unwrap(),
      "{{1/Sqrt[2], 1/Sqrt[2]}, {-(1/Sqrt[2]), 1/Sqrt[2]}}"
    );
    assert_eq!(
      interpret("Nearest[{{Sqrt[2], 0}, {3, 0}}, {0, 0}]").unwrap(),
      "{{Sqrt[2], 0}}"
    );
    assert_eq!(
      interpret("Nearest[{{Pi, E}, {3, 0}}, {3, 3}]").unwrap(),
      "{{Pi, E}}"
    );
  }

  // Only exact ties count: machine distances a bit apart pick the closer.
  #[test]
  fn machine_near_ties_are_not_ties() {
    assert_eq!(
      interpret(
        "{Nearest[{0.1, 0.3}, 0.2], Nearest[{0.1 -> a, 0.3 -> b}, 0.2], Nearest[{1., 3.}, 2.], Nearest[{0.2, 0.4}, 0.3]}"
      )
      .unwrap(),
      "{{0.3}, {b}, {1., 3.}, {0.2}}"
    );
  }

  // A nested target list threads level by level.
  #[test]
  fn nested_targets_thread() {
    assert_eq!(
      interpret(
        "f = Nearest[{0.1 -> 0.5, 0.3 -> 0.2, 0.7 -> 0.9}]; {f[{{0.25}}], FoldList[f[#1] &, 0.25, {1, 1, 1}]}"
      )
      .unwrap(),
      "{{{{0.2}}}, {0.25, {0.2}, {{0.2}}, {{{0.2}}}}}"
    );
  }

  #[test]
  fn basic_tie_2() {
    assert_eq!(interpret("Nearest[{1, 3, 5, 7, 9}, 6]").unwrap(), "{5, 7}");
  }

  #[test]
  fn with_count() {
    assert_eq!(
      interpret("Nearest[{1, 3, 5, 7, 9}, 6, 3]").unwrap(),
      "{5, 7, 3}"
    );
  }

  #[test]
  fn single_nearest() {
    assert_eq!(
      interpret("Nearest[{1.0, 2.5, 4.3, 7.1}, 3.0]").unwrap(),
      "{2.5}"
    );
  }

  #[test]
  fn exact_match() {
    assert_eq!(interpret("Nearest[{1, 3, 5, 7, 9}, 5]").unwrap(), "{5}");
  }

  #[test]
  fn with_all_and_radius() {
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 5, 8, 13, 21}, 10, {All, 5}]").unwrap(),
      "{8, 13, 5}"
    );
  }

  #[test]
  fn with_count_and_radius() {
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 5, 8, 13, 21}, 10, {3, 5}]").unwrap(),
      "{8, 13, 5}"
    );
  }

  #[test]
  fn with_radius_too_small() {
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 5, 8, 13, 21}, 10, {1, 1}]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn with_all_and_large_radius() {
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 5, 8, 13, 21}, 10, {All, 10}]").unwrap(),
      "{8, 13, 5, 3, 2, 1}"
    );
  }

  #[test]
  fn with_zero_radius() {
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 5, 8, 13, 21}, 10, {All, 0}]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn operator_form_single_point() {
    // Nearest[data] is a NearestFunction; applying it forwards to the direct
    // form Nearest[data, x].
    assert_eq!(interpret("Nearest[{1, 3, 7, 10}][6]").unwrap(), "{7}");
    assert_eq!(interpret("Nearest[{1, 3, 5, 7, 9}][4]").unwrap(), "{3, 5}");
  }

  #[test]
  fn operator_form_with_count() {
    // Nearest[data][x, n] == Nearest[data, x, n].
    assert_eq!(interpret("Nearest[{1, 3, 7, 10}][6, 2]").unwrap(), "{7, 3}");
  }

  #[test]
  fn operator_form_threads_over_query_list() {
    // A list of query points yields one result list per point.
    assert_eq!(
      interpret("Nearest[{1, 3, 7, 10}][{6, 9}]").unwrap(),
      "{{7}, {10}}"
    );
    assert_eq!(
      interpret("Nearest[{1, 3, 7, 10}][{6, 9}, 2]").unwrap(),
      "{{7, 3}, {10, 7}}"
    );
  }

  #[test]
  fn operator_form_maps_over_points() {
    assert_eq!(
      interpret("Map[Nearest[{1, 3, 7, 10}], {2, 8}]").unwrap(),
      "{{1, 3}, {7}}"
    );
  }

  // DistanceFunction -> f measures with f[element, target] instead of the
  // built-in metric. Any option at all used to leave the call unevaluated.
  #[test]
  fn distance_function_chooses_the_metric() {
    // A pure function, agreeing with the default metric on scalars.
    assert_eq!(
      interpret(
        "Nearest[{1, 2, 3, 10}, 4, DistanceFunction -> (Abs[#1 - #2] &)]"
      )
      .unwrap(),
      "{3}"
    );
    // A named metric on vectors. Under Manhattan and Euclidean alike {0, 0} is
    // the nearer of the two.
    assert_eq!(
      interpret(
        "Nearest[{{0, 0}, {3, 4}}, {0, 1}, DistanceFunction -> ManhattanDistance]"
      )
      .unwrap(),
      "{{0, 0}}"
    );
    assert_eq!(
      interpret(
        "Nearest[{{0, 0}, {3, 4}}, {0, 1}, \
         DistanceFunction -> ChessboardDistance]"
      )
      .unwrap(),
      "{{0, 0}}"
    );
    // A metric that reverses the answer: squared distance still ranks the same,
    // so use one that does not — the negated distance picks the *farthest*.
    assert_eq!(
      interpret(
        "Nearest[{1, 2, 3, 10}, 4, DistanceFunction -> (-Abs[#1 - #2] &)]"
      )
      .unwrap(),
      "{10}"
    );
    // EditDistance over strings.
    assert_eq!(
      interpret(
        "Nearest[{\"cat\", \"cot\", \"dog\"}, \"cit\", \
         DistanceFunction -> EditDistance]"
      )
      .unwrap(),
      "{cat, cot}"
    );
  }

  // The metric applies through every other form: a count, All, a radius, the
  // label and multi-target forms.
  #[test]
  fn distance_function_applies_to_every_form() {
    let metric = "DistanceFunction -> (Abs[#1 - #2] &)";
    assert_eq!(
      interpret(&format!("Nearest[{{1, 2, 3, 10}}, 4, 2, {metric}]")).unwrap(),
      "{3, 2}"
    );
    assert_eq!(
      interpret(&format!("Nearest[{{1, 2, 3, 10}}, 4, All, {metric}]"))
        .unwrap(),
      "{3, 2, 1, 10}"
    );
    assert_eq!(
      interpret(&format!("Nearest[{{1, 2, 3, 10}}, 4, {{2, 2}}, {metric}]"))
        .unwrap(),
      "{3, 2}"
    );
    assert_eq!(
      interpret(&format!(
        "Nearest[{{1, 2, 3, 10}} -> {{a, b, c, d}}, 4, {metric}]"
      ))
      .unwrap(),
      "{c}"
    );
    assert_eq!(
      interpret(&format!("Nearest[{{1, 2, 3, 10}}, {{4, 9}}, {metric}]"))
        .unwrap(),
      "{{3}, {10}}"
    );
  }

  // A list of query points threads by its shape, not by whether the metric
  // accepts the whole list: ChessboardDistance used to report `::bldim` for
  // it, and ManhattanDistance measured it as one matrix and answered a single
  // point.
  #[test]
  fn distance_function_threads_over_query_points() {
    clear_state();
    let r = woxi::interpret_with_stdout(
      "Nearest[{{0, 0}, {2, 1}, {5, 3}} -> \"Index\", \
       {{0, 0}, {2, 1}, {5, 3}}, 2, DistanceFunction -> ChessboardDistance]",
    )
    .unwrap();
    assert_eq!(r.result, "{{1, 2}, {2, 1}, {3, 2}}");
    assert_eq!(r.warnings, [] as [std::string::String; 0]);
    assert_eq!(
      interpret(
        "Nearest[{{0, 0}, {1, 0}, {0, 2}, {3, 3}}, {{0, 0}, {3, 2}}, \
         DistanceFunction -> ManhattanDistance]"
      )
      .unwrap(),
      "{{{0, 0}}, {{3, 3}}}"
    );
    // The NearestFunction form, as used for a k-nearest-neighbor search over
    // the data itself.
    clear_state();
    let r = woxi::interpret_with_stdout(
      "nf = Nearest[{{0., 0.}, {1., 0.}, {3., 2.}} -> {\"Index\", \"Distance\"}, \
       DistanceFunction -> ChessboardDistance]; \
       nf[{{0., 0.}, {3., 2.}}, 2]",
    )
    .unwrap();
    assert_eq!(r.result, "{{{1, 0.}, {2, 1.}}, {{3, 0.}, {2, 2.}}}");
    assert_eq!(r.warnings, [] as [std::string::String; 0]);
  }

  // Any other option is accepted and changes nothing.
  #[test]
  fn other_options_are_accepted() {
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 10}, 4, Method -> Automatic]").unwrap(),
      "{3}"
    );
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 10}, 4, DistanceFunction -> Automatic]")
        .unwrap(),
      "{3}"
    );
    // Gathered into a list, and alongside a count.
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 10}, 4, 2, {Method -> Automatic}]").unwrap(),
      "{3, 2}"
    );
  }
}

mod nearest_to {
  use super::*;

  #[test]
  fn operator_form_finds_nearest() {
    // NearestTo[x][data] == Nearest[data, x].
    assert_eq!(interpret("NearestTo[3.2][{1, 2, 3, 4, 5}]").unwrap(), "{3}");
    assert_eq!(interpret("NearestTo[3][{1, 5, 8}]").unwrap(), "{1, 5}");
    // Ties return both nearest elements.
    assert_eq!(interpret("NearestTo[2.5][{1, 2, 3, 4}]").unwrap(), "{2, 3}");
  }

  #[test]
  fn operator_form_with_count() {
    // NearestTo[x, n][data] == Nearest[data, x, n].
    assert_eq!(
      interpret("NearestTo[3.2, 2][{1, 2, 3, 4, 5}]").unwrap(),
      "{3, 4}"
    );
  }

  #[test]
  fn bare_operator_stays_symbolic() {
    assert_eq!(interpret("NearestTo[3.2]").unwrap(), "NearestTo[3.2]");
    assert_eq!(interpret("NearestTo[3.2, 2]").unwrap(), "NearestTo[3.2, 2]");
  }

  #[test]
  fn works_as_a_mapping_function() {
    assert_eq!(
      interpret("Map[NearestTo[3.5], {{1, 2, 3}, {10, 20}}]").unwrap(),
      "{{3}, {10}}"
    );
    assert_eq!(
      interpret("NearestTo[3.5] /@ {{1, 2, 3}, {10, 20}}").unwrap(),
      "{{3}, {10}}"
    );
  }
}

mod array_pad {
  use super::*;

  #[test]
  fn basic_pad() {
    assert_eq!(
      interpret("ArrayPad[{1, 2, 3}, 2]").unwrap(),
      "{0, 0, 1, 2, 3, 0, 0}"
    );
  }

  #[test]
  fn pad_with_value() {
    assert_eq!(
      interpret("ArrayPad[{1, 2, 3}, 2, x]").unwrap(),
      "{x, x, 1, 2, 3, x, x}"
    );
  }

  #[test]
  fn asymmetric_pad() {
    assert_eq!(
      interpret("ArrayPad[{1, 2, 3}, {1, 2}]").unwrap(),
      "{0, 1, 2, 3, 0, 0}"
    );
  }

  #[test]
  fn negative_pad_trims() {
    assert_eq!(
      interpret("ArrayPad[{1, 2, 3, 4, 5}, -1]").unwrap(),
      "{2, 3, 4}"
    );
  }

  #[test]
  fn two_dimensional() {
    assert_eq!(
      interpret("ArrayPad[{{1, 2}, {3, 4}}, 1]").unwrap(),
      "{{0, 0, 0, 0}, {0, 1, 2, 0}, {0, 3, 4, 0}, {0, 0, 0, 0}}"
    );
  }

  #[test]
  fn pad_zero() {
    assert_eq!(interpret("ArrayPad[{1, 2, 3}, 0]").unwrap(), "{1, 2, 3}");
  }

  #[test]
  fn asymmetric_with_value() {
    assert_eq!(
      interpret("ArrayPad[{1, 2}, {1, 3}, x]").unwrap(),
      "{x, 1, 2, x, x, x}"
    );
  }

  #[test]
  fn per_dimension_short_spec() {
    // {{m1}, {m2}} — equal padding per dim. 1 row each side, 5 cols each side.
    assert_eq!(
      interpret("ArrayPad[{{1, 2}, {3, 4}}, {{1}, {5}}]").unwrap(),
      "{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, \
       {0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0}, \
       {0, 0, 0, 0, 0, 3, 4, 0, 0, 0, 0, 0}, \
       {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}"
    );
  }

  #[test]
  fn per_dimension_asymmetric_spec() {
    // {{m1, n1}, {m2, n2}} — asymmetric padding per dim.
    assert_eq!(
      interpret("ArrayPad[{{1, 2}, {3, 4}}, {{1, 2}, {3, 4}}]").unwrap(),
      "{{0, 0, 0, 0, 0, 0, 0, 0, 0}, \
       {0, 0, 0, 1, 2, 0, 0, 0, 0}, \
       {0, 0, 0, 3, 4, 0, 0, 0, 0}, \
       {0, 0, 0, 0, 0, 0, 0, 0, 0}, \
       {0, 0, 0, 0, 0, 0, 0, 0, 0}}"
    );
  }

  #[test]
  fn per_dimension_1d_array() {
    // {{1, 2}} — asymmetric padding on a 1-D array's only dim.
    assert_eq!(
      interpret("ArrayPad[{1, 2, 3}, {{1, 2}}]").unwrap(),
      "{0, 1, 2, 3, 0, 0}"
    );
  }

  #[test]
  fn per_dimension_with_pad_value() {
    assert_eq!(
      interpret("ArrayPad[{{1, 2}}, {{1}, {2}}, x]").unwrap(),
      "{{x, x, x, x, x, x}, {x, x, 1, 2, x, x}, {x, x, x, x, x, x}}"
    );
  }
}

mod array_reshape {
  use super::*;

  #[test]
  fn basic_2d() {
    assert_eq!(
      interpret("ArrayReshape[{1, 2, 3, 4, 5, 6}, {2, 3}]").unwrap(),
      "{{1, 2, 3}, {4, 5, 6}}"
    );
  }

  #[test]
  fn pad_with_zeros() {
    assert_eq!(
      interpret("ArrayReshape[{1, 2, 3}, {2, 3}]").unwrap(),
      "{{1, 2, 3}, {0, 0, 0}}"
    );
  }

  #[test]
  fn truncate() {
    assert_eq!(
      interpret("ArrayReshape[{1, 2, 3, 4, 5, 6, 7}, {2, 3}]").unwrap(),
      "{{1, 2, 3}, {4, 5, 6}}"
    );
  }

  #[test]
  fn three_dimensional() {
    assert_eq!(
      interpret("ArrayReshape[Range[12], {2, 2, 3}]").unwrap(),
      "{{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}}"
    );
  }

  #[test]
  fn flat_to_1d() {
    assert_eq!(
      interpret("ArrayReshape[{1, 2, 3, 4}, {4}]").unwrap(),
      "{1, 2, 3, 4}"
    );
  }

  #[test]
  fn pad_with_scalar() {
    assert_eq!(
      interpret("ArrayReshape[Range[5], {2, 3}, x]").unwrap(),
      "{{1, 2, 3}, {4, 5, x}}"
    );
  }

  #[test]
  fn pad_with_explicit_zero() {
    assert_eq!(
      interpret("ArrayReshape[Range[5], {2, 3}, 0]").unwrap(),
      "{{1, 2, 3}, {4, 5, 0}}"
    );
  }

  #[test]
  fn pad_cycles_through_list() {
    // Padding `{a, b}` cycles — only one trailing slot here, so `a`.
    assert_eq!(
      interpret("ArrayReshape[Range[5], {2, 3}, {a, b}]").unwrap(),
      "{{1, 2, 3}, {4, 5, a}}"
    );
  }

  #[test]
  fn pad_cycles_through_multi_element_list() {
    assert_eq!(
      interpret("ArrayReshape[Range[2], {2, 3}, {a, b, c, d}]").unwrap(),
      "{{1, 2, a}, {b, c, d}}"
    );
  }

  #[test]
  fn pad_fills_entire_array_when_input_empty() {
    assert_eq!(
      interpret("ArrayReshape[{}, {2, 2}, {a, b, c, d}]").unwrap(),
      "{{a, b}, {c, d}}"
    );
  }

  #[test]
  fn zero_single_dimension_gives_empty_list() {
    assert_eq!(interpret("ArrayReshape[{}, {0}]").unwrap(), "{}");
    assert_eq!(interpret("ArrayReshape[{5}, {0}]").unwrap(), "{}");
  }

  #[test]
  fn zero_trailing_dimension_gives_empty_rows() {
    assert_eq!(interpret("ArrayReshape[{}, {2, 0}]").unwrap(), "{{}, {}}");
    assert_eq!(
      interpret("ArrayReshape[{1, 2, 3, 4}, {2, 0}]").unwrap(),
      "{{}, {}}"
    );
  }

  #[test]
  fn zero_leading_dimension_gives_empty_list() {
    assert_eq!(interpret("ArrayReshape[Range[6], {0, 3}]").unwrap(), "{}");
  }

  #[test]
  fn zero_middle_dimension_gives_empty_rows() {
    assert_eq!(
      interpret("ArrayReshape[{1, 2, 3}, {2, 0, 4}]").unwrap(),
      "{{}, {}}"
    );
  }

  // A SparseArray input is reshaped by its dense elements and the result stays
  // a SparseArray (matching wolframscript), not the internal representation.
  #[test]
  fn sparse_array_input_reshapes_dense_values() {
    assert_eq!(
      interpret("Normal[ArrayReshape[SparseArray[{1 -> 1}, 4], {2, 2}]]")
        .unwrap(),
      "{{1, 0}, {0, 0}}"
    );
    assert_eq!(
      interpret(
        "Normal[ArrayReshape[SparseArray[{1 -> 1, 4 -> 9}, 4], {2, 2}]]"
      )
      .unwrap(),
      "{{1, 0}, {0, 9}}"
    );
  }

  #[test]
  fn sparse_array_input_stays_sparse() {
    assert_eq!(
      interpret("Head[ArrayReshape[SparseArray[{1 -> 1}, 4], {2, 2}]]")
        .unwrap(),
      "SparseArray"
    );
  }
}

// Shape-preserving list operations on a SparseArray operate on its dense
// elements and return a SparseArray. All expected values verified against
// wolframscript.
mod sparse_array_list_ops {
  use super::*;

  // The canonical `SparseArray[Automatic, dims, background, {1, {rowptr,
  // cols}, values}]` form evaluates to itself without complaint, so a
  // structural operation whose result is rebuilt in that form (Reverse)
  // reports no `SparseArray::list` message.
  #[test]
  fn canonical_form_and_reverse_emit_no_message() {
    let r = woxi::interpret_with_stdout(
      "SparseArray[Automatic, {3}, 0, {1, {{0, 1}, {{3}}}, {2}}]",
    )
    .unwrap();
    assert_eq!(r.warnings, [] as [String; 0]);
    assert_eq!(
      r.result,
      "SparseArray[Automatic, {3}, 0, {1, {{0, 1}, {{3}}}, {2}}]"
    );
    let r = woxi::interpret_with_stdout(
      "Normal[Reverse[SparseArray[{{1, 1} -> 5, {2, 3} -> 7}, {2, 3}]]]",
    )
    .unwrap();
    assert_eq!(r.warnings, [] as [String; 0]);
    assert_eq!(r.result, "{{0, 0, 7}, {5, 0, 0}}");
    let r = woxi::interpret_with_stdout(
      "Normal[Reverse[SparseArray[{1 -> 2}, {3}], 1]]",
    )
    .unwrap();
    assert_eq!(r.warnings, [] as [String; 0]);
    assert_eq!(r.result, "{0, 0, 2}");
  }

  // A Listable function of a lone SparseArray maps over its stored values
  // and its background, keeping the pattern.
  // Lists of SparseArray blocks flatten like dense arrays.
  #[test]
  fn flatten_and_array_flatten_of_sparse_blocks() {
    assert_eq!(
      interpret(
        "s = SparseArray[{{1, 2} -> 1, {2, 1} -> 2}, {2, 2}]; \
         Flatten[{{s, s}, {s, s}}, {{1, 3}, {2, 4}}]"
      )
      .unwrap(),
      "{{0, 1, 0, 1}, {2, 0, 2, 0}, {0, 1, 0, 1}, {2, 0, 2, 0}}"
    );
    assert_eq!(
      interpret(
        "s = SparseArray[{{1, 2} -> 1, {2, 1} -> 2}, {2, 2}]; \
         ArrayFlatten[{{s, s}, {s, s}}]"
      )
      .unwrap(),
      "SparseArray[Automatic, {4, 4}, 0, {1, {{0, 2, 4, 6, 8}, \
       {{2}, {4}, {1}, {3}, {2}, {4}, {1}, {3}}}, {1, 1, 2, 2, 1, 1, 2, 2}}]"
    );
  }

  #[test]
  fn join_sparse_arrays_at_a_level() {
    assert_eq!(
      interpret("a = SparseArray[{{1, 2} -> 1}, {2, 2}]; Join[a, a, 2]")
        .unwrap(),
      "SparseArray[Automatic, {2, 4}, 0, {1, {{0, 2, 2}, {{2}, {4}}}, {1, 1}}]"
    );
  }

  // A Band takes a vector only as far as it reaches, a matrix as one block
  // at the band's start, and a list of matrices as a block diagonal.
  #[test]
  fn band_with_vectors_and_blocks() {
    assert_eq!(
      interpret("Normal[SparseArray[Band[{1, 1}] -> {a, b}, {3, 3}]]").unwrap(),
      "{{a, 0, 0}, {0, b, 0}, {0, 0, 0}}"
    );
    assert_eq!(
      interpret(
        "Normal[SparseArray[{Band[{1, 1}] -> {{1, 2}, {3, 4}}}, {3, 3}]]"
      )
      .unwrap(),
      "{{1, 2, 0}, {3, 4, 0}, {0, 0, 0}}"
    );
    assert_eq!(
      interpret(
        "Normal[SparseArray[{Band[{1, 1}] -> {{{1, 1}, {1, 1}}, {{2, 2}, {2, 2}}}}, {4, 4}]]"
      )
      .unwrap(),
      "{{1, 1, 0, 0}, {1, 1, 0, 0}, {0, 0, 2, 2}, {0, 0, 2, 2}}"
    );
    assert_eq!(
      interpret("ArrayFlatten[SparseArray[{{1, 1, 1, 1} -> 1}, {2, 2, 1, 1}]]")
        .unwrap(),
      "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 1}, {{1}}}, {1}}]"
    );
  }

  // Part indexes the array a SparseArray stands for, All included, and an
  // array part is a SparseArray again.
  #[test]
  fn part_of_sparse_array() {
    assert_eq!(
      interpret(
        "s = SparseArray[{{1, 2} -> 1, {2, 1} -> 2}, {3, 3}]; \
         {s[[All, 2]], s[[1 ;; 2]], s[[2, 1]]}"
      )
      .unwrap(),
      "{SparseArray[Automatic, {3}, 0, {1, {{0, 1}, {{1}}}, {1}}], \
       SparseArray[Automatic, {2, 3}, 0, {1, {{0, 1, 2}, {{2}, {1}}}, {1, 2}}], 2}"
    );
  }

  #[test]
  fn listable_function_of_sparse_array() {
    assert_eq!(
      interpret("Conjugate[SparseArray[{{1, 2} -> 1.5 + I}, {2, 2}]]").unwrap(),
      "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 1}, {{2}}}, {1.5 - 1.*I}}]"
    );
    assert_eq!(
      interpret(
        "s = SparseArray[{{1, 2} -> 1. + I}, {2, 2}]; \
         Normal[DiagonalMatrix[{-1., -1.}] + s + Transpose[Conjugate[s]]]"
      )
      .unwrap(),
      "{{-1. + 0.*I, 1. + 1.*I}, {1. - 1.*I, -1. + 0.*I}}"
    );
  }

  // A sum of sparse arrays of machine numbers is packed: the stored values
  // and the background share the widest number type.
  #[test]
  fn sparse_sum_packs_machine_numbers() {
    assert_eq!(
      interpret(
        "s = SparseArray[{{1, 2} -> 1. + I}, {2, 2}]; s + Transpose[Conjugate[s]]"
      )
      .unwrap(),
      "SparseArray[Automatic, {2, 2}, 0. + 0.*I, {1, {{0, 1, 2}, {{2}, {1}}}, \
       {1. + 1.*I, 1. - 1.*I}}]"
    );
    assert_eq!(
      interpret(
        "SparseArray[{{1, 2} -> 1.}, {2, 2}] + SparseArray[{{1, 1} -> 3}, {2, 2}]"
      )
      .unwrap(),
      "SparseArray[Automatic, {2, 2}, 0., {1, {{0, 2, 2}, {{1}, {2}}}, {3., 1.}}]"
    );
    assert_eq!(
      interpret(
        "SparseArray[{{1, 2} -> 1}, {2, 2}] + SparseArray[{{1, 1} -> 3}, {2, 2}]"
      )
      .unwrap(),
      "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 2}, {{1}, {2}}}, {3, 1}}]"
    );
    // A dense list with one sparse array is not packed.
    assert_eq!(
      interpret(
        "Normal[DiagonalMatrix[{-1., -1.}] + SparseArray[{{1, 2} -> 1. + I}, {2, 2}]]"
      )
      .unwrap(),
      "{{-1., 1. + 1.*I}, {0., -1.}}"
    );
  }

  // `{} -> v` names no positions (IntegerTorusMapsAppliedToLetterforms).
  #[test]
  fn empty_position_list() {
    assert_eq!(
      interpret("Normal[SparseArray[{} -> 1, {2, 3}]]").unwrap(),
      "{{0, 0, 0}, {0, 0, 0}}"
    );
  }

  // A single dimension n for rank-r positions means {n, n, …}.
  #[test]
  fn scalar_dimension_for_matrix_positions() {
    assert_eq!(
      interpret("Normal[SparseArray[{{1, 2} -> 1, {3, 1} -> 2}, 3]]").unwrap(),
      "{{0, 1, 0}, {0, 0, 0}, {2, 0, 0}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{i_, i_} -> 1, 2]]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
    assert_eq!(
      interpret("Dimensions[SparseArray[{{1, 1, 1} -> 1}, 4]]").unwrap(),
      "{4, 4, 4}"
    );
  }

  // Take works on the stored rules, so a huge array is never densified.
  #[test]
  fn take_stays_sparse() {
    let a = "SparseArray[{{1, 2} -> 1, {5, 5} -> 3, {2, 3} -> 7}, {6, 6}]";
    for spec in ["2, 3", "{2, 6, 3}, -2", "-3", "All, {3}", "UpTo[9], {2, 5}"] {
      assert_eq!(
        interpret(&format!(
          "Normal[Take[{a}, {spec}]] == Take[Normal[{a}], {spec}]"
        ))
        .unwrap(),
        "True",
        "Take[a, {spec}]"
      );
    }
    assert_eq!(
      interpret(&format!("Head[Take[{a}, 2, 3]]")).unwrap(),
      "SparseArray"
    );
    assert_eq!(
      interpret(
        "Normal[Take[SparseArray[{{1, 1} -> 1, {10^6, 10^6} -> 2}, \
         {10^6, 10^6}], 2, 2]]"
      )
      .unwrap(),
      "{{1, 0}, {0, 0}}"
    );
  }

  #[test]
  fn take_beyond_a_sparse_array() {
    assert_eq!(
      interpret("Take[SparseArray[{1, 0, 2}], 5]").unwrap(),
      "Take[SparseArray[Automatic, {3}, 0, {1, {{0, 2}, {{1}, {3}}}, {1, 2}}], 5]"
    );
  }

  // `{pos1, pos2, …} -> v` gives every position v; with explicit
  // dimensions the position-list forms used to stay unevaluated.
  #[test]
  fn position_list_rules() {
    assert_eq!(
      interpret("Normal[SparseArray[{{1, 2}, {3, 4}} -> 1]]").unwrap(),
      "{{0, 1, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 1}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{{1, 2}, {3, 4}} -> {5, 6}, {4, 5}]]")
        .unwrap(),
      "{{0, 5, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 6, 0}, {0, 0, 0, 0, 0}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{{1, 2}, {3, 4}} -> 1, {4, 5}, x]]")
        .unwrap(),
      "{{x, 1, x, x, x}, {x, x, x, x, x}, {x, x, x, 1, x}, {x, x, x, x, x}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{1, 3} -> 7]]").unwrap(),
      "{{0, 0, 7}}"
    );
  }

  // A SparseArray whose positions are not integers does not densify; list
  // operations on it used to recurse until the stack overflowed.
  #[test]
  fn invalid_positions_stay_symbolic() {
    assert_eq!(
      interpret(
        "Append[SparseArray[{{1, 1} -> 0, {1 + a, 2} -> 5}, {4, 3}, 0], x]"
      )
      .unwrap(),
      "SparseArray[{{1, 1} -> 0, {1 + a, 2} -> 5}, {4, 3}, 0, x]"
    );
  }

  #[test]
  fn too_many_arguments() {
    assert_eq!(
      interpret("SparseArray[{{1, 1} -> 0}, {4, 3}, 0, x, y]").unwrap(),
      "SparseArray[{{1, 1} -> 0}, {4, 3}, 0, x, y]"
    );
    assert_eq!(
      woxi::get_captured_messages_raw(),
      [
        "SparseArray::argb: SparseArray called with 5 arguments; between 1 and 4 arguments are expected."
      ]
    );
  }

  // Part with a full multi-index into a higher-rank SparseArray yields the
  // scalar entry (densifying under the hood). Previously the SparseArray was
  // treated as an ordinary expression and Part wrongly indexed its stored
  // {Automatic, dims, default, data} arguments. Verified against wolframscript.
  #[test]
  fn multidimensional_part_scalar() {
    // Levi-Civita symbol values.
    assert_eq!(interpret("LeviCivitaTensor[3][[1, 2, 3]]").unwrap(), "1");
    assert_eq!(interpret("LeviCivitaTensor[3][[2, 1, 3]]").unwrap(), "-1");
    assert_eq!(interpret("LeviCivitaTensor[3][[1, 1, 1]]").unwrap(), "0");
    // A stored entry and a default (zero) entry of a 2-D SparseArray.
    assert_eq!(
      interpret("SparseArray[{{1, 1} -> 5, {2, 2} -> 7}, {2, 2}][[1, 1]]")
        .unwrap(),
      "5"
    );
    assert_eq!(
      interpret("SparseArray[{{1, 1} -> 5}, {2, 2}][[2, 2]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("SparseArray[{{1, 2} -> 9, {3, 1} -> 4}, {3, 3}][[3, 1]]")
        .unwrap(),
      "4"
    );
    // Sparse identity matrix element access.
    assert_eq!(
      interpret("IdentityMatrix[3, SparseArray][[2, 2]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("IdentityMatrix[3, SparseArray][[1, 2]]").unwrap(),
      "0"
    );
  }

  // A single integer index into a 1-D SparseArray still returns the scalar.
  #[test]
  fn one_dimensional_part_scalar() {
    assert_eq!(
      interpret("SparseArray[{1 -> 5, 3 -> 9}, 4][[3]]").unwrap(),
      "9"
    );
    assert_eq!(interpret("SparseArray[{1 -> 5}, 4][[2]]").unwrap(), "0");
  }

  #[test]
  fn take_drop() {
    assert_eq!(
      interpret("Normal[Take[SparseArray[{1 -> 1, 3 -> 3}, 5], 3]]").unwrap(),
      "{1, 0, 3}"
    );
    assert_eq!(
      interpret("Normal[Drop[SparseArray[{1 -> 1, 3 -> 3}, 5], 1]]").unwrap(),
      "{0, 3, 0, 0}"
    );
    assert_eq!(
      interpret("Normal[Take[SparseArray[{1 -> 1, 3 -> 3}, 5], {2, 4}]]")
        .unwrap(),
      "{0, 3, 0}"
    );
  }

  #[test]
  fn reverse() {
    assert_eq!(
      interpret("Normal[Reverse[SparseArray[{1 -> 1, 3 -> 3}, 5]]]").unwrap(),
      "{0, 0, 3, 0, 1}"
    );
  }

  #[test]
  fn most_rest() {
    assert_eq!(
      interpret("Normal[Most[SparseArray[{1 -> 1, 3 -> 3}, 3]]]").unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret("Normal[Rest[SparseArray[{1 -> 1, 3 -> 3}, 3]]]").unwrap(),
      "{0, 3}"
    );
  }

  #[test]
  fn rotate() {
    assert_eq!(
      interpret("Normal[RotateLeft[SparseArray[{1 -> 1}, 3], 1]]").unwrap(),
      "{0, 0, 1}"
    );
    assert_eq!(
      interpret("Normal[RotateRight[SparseArray[{1 -> 1}, 3], 1]]").unwrap(),
      "{0, 1, 0}"
    );
  }

  #[test]
  fn flatten() {
    assert_eq!(
      interpret("Normal[Flatten[SparseArray[{{1, 1} -> 1}, {2, 2}]]]").unwrap(),
      "{1, 0, 0, 0}"
    );
  }

  #[test]
  fn append_prepend() {
    assert_eq!(
      interpret("Normal[Append[SparseArray[{1 -> 1}, 2], 5]]").unwrap(),
      "{1, 0, 5}"
    );
    assert_eq!(
      interpret("Normal[Prepend[SparseArray[{1 -> 1}, 2], 5]]").unwrap(),
      "{5, 1, 0}"
    );
  }

  #[test]
  fn insert_delete() {
    assert_eq!(
      interpret("Normal[Insert[SparseArray[{1 -> 1}, 2], 9, 2]]").unwrap(),
      "{1, 9, 0}"
    );
    assert_eq!(
      interpret("Normal[Delete[SparseArray[{1 -> 1, 3 -> 3}, 3], 2]]").unwrap(),
      "{1, 3}"
    );
  }

  #[test]
  fn partition() {
    assert_eq!(
      interpret("Normal[Partition[SparseArray[{1 -> 1, 4 -> 4}, 4], 2]]")
        .unwrap(),
      "{{1, 0}, {0, 4}}"
    );
  }

  #[test]
  fn pad_left_right() {
    assert_eq!(
      interpret("Normal[PadLeft[SparseArray[{1 -> 1, 3 -> 3}, 4], 6]]")
        .unwrap(),
      "{0, 0, 1, 0, 3, 0}"
    );
    assert_eq!(
      interpret("Normal[PadRight[SparseArray[{1 -> 1, 3 -> 3}, 4], 6, 9]]")
        .unwrap(),
      "{1, 0, 3, 0, 9, 9}"
    );
  }

  #[test]
  fn array_pad() {
    assert_eq!(
      interpret("Normal[ArrayPad[SparseArray[{1 -> 1, 3 -> 3}, 4], 1]]")
        .unwrap(),
      "{0, 1, 0, 3, 0, 0}"
    );
    assert_eq!(
      interpret("Normal[ArrayPad[SparseArray[{1 -> 1, 3 -> 3}, 4], 1, 5]]")
        .unwrap(),
      "{5, 1, 0, 3, 0, 5}"
    );
  }

  #[test]
  fn diagonal() {
    assert_eq!(
      interpret("Normal[Diagonal[SparseArray[{{1, 2}, {3, 4}}]]]").unwrap(),
      "{1, 4}"
    );
    // The offset k selects a super/sub-diagonal.
    assert_eq!(
      interpret(
        "Normal[Diagonal[SparseArray[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}], 1]]"
      )
      .unwrap(),
      "{2, 6}"
    );
    assert_eq!(
      interpret("Head[Diagonal[SparseArray[{{1, 2}, {3, 4}}]]]").unwrap(),
      "SparseArray"
    );
  }

  // ArrayDepth / TensorRank of a SparseArray is its number of dimensions.
  #[test]
  fn array_depth_and_tensor_rank() {
    assert_eq!(
      interpret("ArrayDepth[SparseArray[{{1, 0}, {0, 2}}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("ArrayDepth[SparseArray[{1 -> 1, 3 -> 3}, 5]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("TensorRank[SparseArray[{{1, 0}, {0, 2}}]]").unwrap(),
      "2"
    );
  }

  // Join of all-SparseArray arguments stays sparse; a mixed join is a List.
  #[test]
  fn join() {
    assert_eq!(
      interpret(
        "Normal[Join[SparseArray[{1 -> 1}, 2], SparseArray[{1 -> 3}, 2]]]"
      )
      .unwrap(),
      "{1, 0, 3, 0}"
    );
    assert_eq!(
      interpret(
        "Head[Join[SparseArray[{1 -> 1}, 2], SparseArray[{1 -> 3}, 2]]]"
      )
      .unwrap(),
      "SparseArray"
    );
    // Mixed with a dense list densifies and returns a List.
    assert_eq!(
      interpret("Normal[Join[SparseArray[{1 -> 1}, 2], {5, 6}]]").unwrap(),
      "{1, 0, 5, 6}"
    );
    assert_eq!(
      interpret("Head[Join[SparseArray[{1 -> 1}, 2], {5, 6}]]").unwrap(),
      "List"
    );
  }

  // Riffle densifies a SparseArray argument and returns a plain List.
  #[test]
  fn riffle() {
    assert_eq!(
      interpret("Riffle[SparseArray[{1 -> 1, 3 -> 3}, 4], 0]").unwrap(),
      "{1, 0, 0, 0, 3, 0, 0}"
    );
    assert_eq!(
      interpret("Head[Riffle[SparseArray[{1 -> 1, 3 -> 3}, 4], 0]]").unwrap(),
      "List"
    );
  }

  #[test]
  fn result_stays_sparse() {
    assert_eq!(
      interpret("Head[Take[SparseArray[{1 -> 1, 3 -> 3}, 5], 3]]").unwrap(),
      "SparseArray"
    );
    assert_eq!(
      interpret("Head[Reverse[SparseArray[{1 -> 1}, 3]]]").unwrap(),
      "SparseArray"
    );
    assert_eq!(
      interpret("Head[Append[SparseArray[{1 -> 1}, 2], 5]]").unwrap(),
      "SparseArray"
    );
    assert_eq!(
      interpret("Head[Delete[SparseArray[{1 -> 1, 3 -> 3}, 3], 2]]").unwrap(),
      "SparseArray"
    );
  }

  // Appending a row to a sparse vector gives a ragged list, never a
  // vector holding an opaque SparseArray; stitching quadrants of a sparse
  // array together row by row therefore yields the full array.
  #[test]
  fn append_sparse_row_to_sparse_vector() {
    assert_eq!(
      interpret(
        "s = SparseArray[{{1, 1} -> 1, {2, 2} -> 2, {3, 3} -> 3, {4, 4} -> 4}, {4, 4}]; \
         q = s[[1 ;; 2, 1 ;; 2]]; r = s[[3 ;; 4, 3 ;; 4]]; \
         MapIndexed[Flatten[Append[q[[First[#2]]], #]] &, r]"
      )
      .unwrap(),
      "{{1, 0, 3, 0}, {0, 2, 0, 4}}"
    );
    assert_eq!(
      interpret(
        "s = SparseArray[{1 -> 1}, 2]; Normal[Append[s, SparseArray[{2 -> 7}, 3]]]"
      )
      .unwrap(),
      "{1, 0, {0, 7, 0}}"
    );
    assert_eq!(
      interpret(
        "s = SparseArray[{1 -> 1}, 2]; Head[Append[s, SparseArray[{2 -> 7}, 3]]]"
      )
      .unwrap(),
      "List"
    );
  }

  // A symbol holding an array of `re + 0.*I` numbers (`z Conjugate[z]`) is
  // read back unchanged.
  #[test]
  fn machine_complex_with_zero_imaginary_part_array_lookup() {
    assert_eq!(
      interpret(
        "f = Fourier[{{1., 2., 4.}, {3., 5., 1.}, {2., 0., 7.}}]; p = f Conjugate[f]; \
         {p === f Conjugate[f], Union[Head /@ Flatten[p]], Length[p]}"
      )
      .unwrap(),
      "{True, {Complex}, 3}"
    );
  }
}

mod position_index {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("PositionIndex[{a, b, c, a, b, a}]").unwrap(),
      "<|a -> {1, 4, 6}, b -> {2, 5}, c -> {3}|>"
    );
  }

  #[test]
  fn all_unique() {
    assert_eq!(
      interpret("PositionIndex[{x, y, z}]").unwrap(),
      "<|x -> {1}, y -> {2}, z -> {3}|>"
    );
  }

  #[test]
  fn all_same() {
    assert_eq!(
      interpret("PositionIndex[{1, 1, 1}]").unwrap(),
      "<|1 -> {1, 2, 3}|>"
    );
  }

  #[test]
  fn empty() {
    assert_eq!(interpret("PositionIndex[{}]").unwrap(), "<||>");
  }

  #[test]
  fn association_maps_values_to_keys() {
    // PositionIndex[assoc] indexes the values by the keys they occur at.
    assert_eq!(
      interpret(
        "PositionIndex[<|1 -> a, 2 -> b, 3 -> c, 4 -> d, 5 -> c, 6 -> a|>]"
      )
      .unwrap(),
      "<|a -> {1, 6}, b -> {2}, c -> {3, 5}, d -> {4}|>"
    );
    assert_eq!(
      interpret("PositionIndex[<|a -> 1, b -> 2, c -> 1|>]").unwrap(),
      "<|1 -> {a, c}, 2 -> {b}|>"
    );
  }

  #[test]
  fn association_result_keys_follow_first_appearance() {
    // Result keys are ordered by first appearance of the value, not sorted,
    // and the key lists keep the association's own order.
    assert_eq!(
      interpret("PositionIndex[<|3 -> x, 1 -> y, 2 -> x|>]").unwrap(),
      "<|x -> {3, 2}, y -> {1}|>"
    );
  }

  #[test]
  fn association_with_non_atomic_values() {
    assert_eq!(
      interpret(
        "ToString[PositionIndex[<|\"a\" -> {1, 2}, \"b\" -> {1, 2}, \"c\" -> 3|>], InputForm]"
      )
      .unwrap(),
      "<|{1, 2} -> {\"a\", \"b\"}, 3 -> {\"c\"}|>"
    );
  }

  #[test]
  fn empty_association() {
    assert_eq!(interpret("PositionIndex[<||>]").unwrap(), "<||>");
  }

  #[test]
  fn non_list_emits_invrp() {
    for (input, shown, expected) in [
      ("PositionIndex[5]", "5", "PositionIndex[5]"),
      (
        "PositionIndex[f[a, b, a]]",
        "f[a, b, a]",
        "PositionIndex[f[a, b, a]]",
      ),
      ("PositionIndex[\"abca\"]", "abca", "PositionIndex[abca]"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected);
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(&format!(
          "PositionIndex::invrp: The argument {shown} is not a valid Association or a list."
        ))),
        "expected invrp message for {input}, got {msgs:?}"
      );
    }
  }
}

mod list_deconvolve {
  use super::*;

  // Port of wolframscript's spectral methods; outputs rounded to 10^-8
  // because the transforms' last bits differ.
  fn rounded(code: &str) -> String {
    interpret(&format!("Round[10^8 ({code})]")).unwrap()
  }

  #[test]
  fn damped_least_squares_symmetric_kernel() {
    // A symmetric kernel goes through the discrete cosine transform; the
    // default regularization parameter is chosen by GCV.
    assert_eq!(
      rounded(
        "ListDeconvolve[{1/4., 1/2., 1/4.}, {0., 1., 3., 2., 5., 4., 1., 0., 2., 1.}]"
      ),
      "{13301104, 103362477, 228694933, 341086579, 396887802, 331422733, \
       184799128, 94365353, 94085506, 111994384}"
    );
    assert_eq!(
      rounded(
        "ListDeconvolve[{1/4., 1/2., 1/4.}, {0., 1., 3., 2., 5., 4., 1., 0., 2., 1.}, \
         Method -> {\"DampedLS\", 10.}]"
      ),
      "{189303690, 192326778, 196715838, 200134081, 200532232, 196874145, \
       190137372, 182845154, 177122382, 174008327}"
    );
  }

  #[test]
  fn asymmetric_kernel_uses_the_dft() {
    assert_eq!(
      rounded(
        "ListDeconvolve[{1, 2, 5}, {1, 2, 3, 4, 1, 2}, Method -> {\"DampedLS\", 0.3}]"
      ),
      "{13566821, 31227441, 69492784, 6807908, 32594065, 8810981}"
    );
    assert_eq!(
      rounded("ListDeconvolve[{1, 2, 5}, {1, 2, 3, 4, 1, 2}]"),
      "{22360832, 32700084, 38109843, 30268879, 21905712, 17154649}"
    );
    assert_eq!(
      rounded(
        "ListDeconvolve[{1, 2, 5}, {1, 2, 3, 4, 1, 2}, Method -> \"Tikhonov\"]"
      ),
      "{14432999, 26178294, 49817362, 12639955, 23971358, 8024522}"
    );
    // An even-length kernel gets a trailing zero.
    assert_eq!(
      rounded(
        "ListDeconvolve[{1, 2}, {1, 2, 3}, Method -> {\"DampedLS\", 0.3}]"
      ),
      "{40419948, 40419948, 119160105}"
    );
  }

  #[test]
  fn wiener_and_tsvd() {
    assert_eq!(
      rounded(
        "ListDeconvolve[{1, 2, 1}, {1, 2, 3, 7, 1, 2, 9}, Method -> \"Wiener\"]"
      ),
      "{-803056217, 750062349, -540612914, 666894255, -115686588, -332898816, \
       999907549}"
    );
    assert_eq!(
      interpret(
        "ListDeconvolve[{1, 2, 5}, {1, 2, 3, 4, 1, 2}, Method -> \"TSVD\"]"
      )
      .unwrap(),
      "{0., 0., 0., 0., 0., 0.}"
    );
  }

  #[test]
  fn matrices() {
    assert_eq!(
      rounded(
        "ListDeconvolve[{{1, 2}, {3, 1}}, {{1, 2, 3}, {4, 1, 2}, {0, 1, 1}}]"
      ),
      "{{23717852, 23109468, 23499919}, {24817063, 24603373, 24431066}, \
       {23774722, 23054931, 23277319}}"
    );
    assert_eq!(
      rounded(
        "ListDeconvolve[{{1, 2, 1}, {2, 4, 2}, {1, 2, 1}}, \
         {{1, 2, 3, 1}, {4, 1, 2, 2}, {0, 1, 1, 5}, {1, 1, 1, 1}}]"
      ),
      "{{11392848, 11975457, 12804094, 13218655}, \
       {10094917, 10770461, 12193617, 13441831}, \
       {7531905, 8601737, 10770461, 12808318}, \
       {5596626, 6894168, 9262056, 11392848}}"
    );
  }

  #[test]
  fn messages() {
    let r =
      interpret_with_stdout("ListDeconvolve[{1, 2, 3, 4}, {1, 2, 3}]").unwrap();
    assert_eq!(r.result, "ListDeconvolve[{1, 2, 3, 4}, {1, 2, 3}]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("ListDeconvolve::kldims"))
    );
    let r = interpret_with_stdout(
      "ListDeconvolve[{1, 2, 1}, {1, 2, 3}, Method -> {\"DampedLS\", -1}]",
    )
    .unwrap();
    assert!(r.warnings.iter().any(|w| w.contains(
      "ListDeconvolve::param: The value of regularization parameter -1 should be a non-negative real number or Automatic."
    )));
    let r =
      interpret_with_stdout("ListDeconvolve[{a, 2, 1}, {1, 2, 3}]").unwrap();
    assert!(r.warnings.iter().any(|w| w.contains(
      "ListDeconvolve::arginv: Expecting a nonempty real numeric array instead of {a, 2, 1}."
    )));
    let r =
      interpret_with_stdout("ListDeconvolve[{1, 2, 1}, {1, 2, 3}, 3]").unwrap();
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("ListDeconvolve::nonopt"))
    );
  }

  // Richardson–Lucy keeps the estimate nonnegative and, given enough
  // iterations, recovers spikes blurred by a symmetric kernel.
  #[test]
  fn richardson_lucy_recovers_spikes() {
    assert_eq!(
      interpret(
        "Round[ListDeconvolve[{1/4, 1/2, 1/4}, ListConvolve[{1/4, 1/2, 1/4}, \
         {0, 0, 1, 3, 1, 0, 0, 2, 0, 0}, 2], Method -> \"RichardsonLucy\", \
         MaxIterations -> 200], 0.1]"
      )
      .unwrap(),
      "{0., 0., 1., 3., 1., 0., 0., 2., 0., 0.}"
    );
  }

  // Every iterative method, plain and preconditioned, gets closer to the
  // original than the blurred data (a symmetric kernel goes through the
  // DCT, a lopsided one through the DFT).
  #[test]
  fn iterative_methods_reduce_the_error() {
    for (kernel, padding) in [
      ("{1, 2, 1}/4", "Automatic"),
      ("{0, 3, 1}/4", "\"Periodic\""),
    ] {
      let code = format!(
        "x0 = {{0, 0, 1, 3, 1, 0, 0, 2, 0, 0}}; \
         b = ListConvolve[{kernel}, x0, 2]; \
         Union[Flatten[Table[Norm[ListDeconvolve[{kernel}, b, \
         Method -> {{m, \"Preconditioned\" -> p}}, MaxIterations -> 20, \
         Padding -> {padding}] - x0] < Norm[b - x0], \
         {{m, {{\"SteepestDescent\", \"RichardsonLucy\", \"Hybrid\"}}}}, \
         {{p, {{False, True}}}}]]]"
      );
      assert_eq!(interpret(&code).unwrap(), "{True}", "{kernel}");
    }
    assert_eq!(
      interpret(
        "x0 = {0, 0, 1, 3, 1, 0, 0, 2, 0, 0}; \
         b = ListConvolve[{1, 2, 1}/4, x0, 2]; \
         Norm[ListDeconvolve[{1, 2, 1}/4, b, Method -> {\"TotalVariation\", \
         \"Regularization\" -> 0.001}, MaxIterations -> 20] - x0] < \
         Norm[b - x0]"
      )
      .unwrap(),
      "True"
    );
  }

  // Without regularization the total variation iteration is a plain
  // least-squares solve, which inverts an invertible kernel.
  #[test]
  fn total_variation_without_regularization_inverts() {
    assert_eq!(
      interpret(
        "Round[ListDeconvolve[{1, 2, 1}/4, ListConvolve[{1, 2, 1}/4, \
         {0, 0, 1, 3, 1, 0, 0, 2, 0, 0}, 2], Method -> {\"TotalVariation\", \
         \"Regularization\" -> 0}, MaxIterations -> 1], 10.^-6]"
      )
      .unwrap(),
      "{0., 0., 1., 3., 1., 0., 0., 2., 0., 0.}"
    );
  }
}

mod list_convolve {
  use super::*;

  // A kernel longer than the list does not fit anywhere: nlen and an empty
  // result. An empty kernel fits n + 1 times, each time summing nothing.
  #[test]
  fn kernel_longer_than_list_or_empty() {
    clear_state();
    let r = interpret_with_stdout(
      "ListConvolve[{2, 5, 3, 0, 4, 5}, {0, 1, 3, -2, -1}]",
    )
    .unwrap();
    assert_eq!(r.result, "{}");
    assert_eq!(
      r.warnings,
      vec![
        "ListConvolve::nlen: The end conditions cannot be satisfied. \
         A zero-length list will be returned."
          .to_string()
      ]
    );
    let r =
      interpret_with_stdout("ListCorrelate[{{1, 2, 3}}, {{1, 2}}]").unwrap();
    assert_eq!(r.result, "{{}}");
    assert_eq!(r.warnings.len(), 1);
    assert_eq!(
      interpret(
        "{ListConvolve[{}, {5, 7, 10}], ListConvolve[{}, {}], \
          ListCorrelate[{}, {1., 2}], ListCorrelate[{{}}, {{1, 2}}], \
          ListConvolve[{{}}, {{}}]}"
      )
      .unwrap(),
      "{{0, 0, 0, 0}, {0}, {0, 0, 0}, {{0, 0, 0}}, {{0}}}"
    );
  }

  // A normalized SparseArray kernel (MotionBlur) stayed unevaluated.
  #[test]
  fn sparse_array_kernel() {
    assert_eq!(
      interpret(
        "k = SparseArray[{{2, i_} -> 1.}, {3, 3}, 0.]; \
         ListConvolve[k/Total[k, 2], IdentityMatrix[4]]"
      )
      .unwrap(),
      "{{0.3333333333333333, 0.3333333333333333}, \
       {0.3333333333333333, 0.3333333333333333}}"
    );
    assert_eq!(
      interpret(
        "ListCorrelate[SparseArray[{1 -> 1, 3 -> 2}], {1, 2, 3, 4, 5}]"
      )
      .unwrap(),
      "{7, 10, 13}"
    );
  }

  // A NumericArray kernel or list is correlated as its list, also with
  // the generalized inner and outer functions.
  #[test]
  fn numeric_array_arguments() {
    assert_eq!(
      interpret(
        "m = NumericArray[{{1, 5, 2}, {7, 3, 4}, {0, 9, 6}}, \"UnsignedInteger8\"]; \
         {ListCorrelate[Table[0, {3}, {3}], m, {2, 2}, 0, Plus, Max], \
         ListCorrelate[{{1, 1}, {1, 1}}, m], \
         ListConvolve[NumericArray[{1, 2}, \"Integer8\"], {1, 2, 3}]}"
      )
      .unwrap(),
      "{{{7, 7, 5}, {9, 9, 9}, {9, 9, 9}}, {{16, 14}, {19, 22}}, {4, 7}}"
    );
  }

  // A list of numbers holding a machine number is packed: all of its
  // entries are machine numbers, so every output is one too.
  #[test]
  fn machine_entries_pack_the_list() {
    assert_eq!(
      interpret("ListConvolve[{1, 2}, {0., 0, 1}]").unwrap(),
      "{0., 1.}"
    );
    assert_eq!(
      interpret("ListConvolve[{1., 2}, {0, 0, 1}]").unwrap(),
      "{0., 1.}"
    );
    // A symbolic entry keeps the list unpacked.
    assert_eq!(
      interpret("ListConvolve[{1, 2}, {x, 0., 1}]").unwrap(),
      "{0. + 2*x, 1.}"
    );
    assert_eq!(
      interpret("ListCorrelate[{0, 0.5}, {1, 2, 3}]").unwrap(),
      "{1., 1.5}"
    );
    assert_eq!(
      interpret("ListConvolve[{{1, 0.5}, {0, 0}}, {{1, 2, 3}, {4, 5, 6}}]")
        .unwrap(),
      "{{7., 8.5}}"
    );
    assert_eq!(
      interpret(
        "TimeConstrained[Dimensions[ListConvolve[ConstantArray[1./225, \
         {15, 15}], RandomInteger[255, {200, 200}]]], 5]"
      )
      .unwrap(),
      "{186, 186}"
    );
  }

  #[test]
  fn two_dimensional_padding_array() {
    // A padding array tiles outwards from the data edges.
    assert_eq!(
      interpret(
        "ListConvolve[{{1, 2}, {3, 4}}, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, 1, {{10, 20}, {30, 40}}]"
      )
      .unwrap(),
      "{{291, 244, 257}, {167, 23, 33}, {219, 53, 63}}"
    );
  }

  #[test]
  fn two_dimensional_scalar_padding() {
    assert_eq!(
      interpret(
        "ListConvolve[{{1, 2}, {3, 4}}, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, 1, 0]"
      )
      .unwrap(),
      "{{1, 4, 7}, {7, 23, 33}, {19, 53, 63}}"
    );
  }

  #[test]
  fn two_dimensional_real_padding_array() {
    assert_eq!(
      interpret(
        "ListConvolve[{{1., 2}, {3, 4}}, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, 1, {{10, 20}, {30, 40}}]"
      )
      .unwrap(),
      "{{291., 244., 257.}, {167., 23., 33.}, {219., 53., 63.}}"
    );
  }

  #[test]
  fn symbolic() {
    assert_eq!(
      interpret("ListConvolve[{1, 1, 1}, {a, b, c, d, e}]").unwrap(),
      "{a + b + c, b + c + d, c + d + e}"
    );
  }

  #[test]
  fn difference() {
    assert_eq!(
      interpret("ListConvolve[{1, -1}, {1, 2, 4, 8, 16}]").unwrap(),
      "{1, 2, 4, 8}"
    );
  }

  #[test]
  fn weighted_average() {
    assert_eq!(
      interpret("ListConvolve[{1, 2, 1}, {1, 0, 0, 1, 0}]").unwrap(),
      "{1, 1, 2}"
    );
  }

  #[test]
  fn single_element_kernel() {
    assert_eq!(
      interpret("ListConvolve[{3}, {1, 2, 3}]").unwrap(),
      "{3, 6, 9}"
    );
  }

  #[test]
  fn kernel_equals_list() {
    assert_eq!(interpret("ListConvolve[{1, 2}, {3, 4}]").unwrap(), "{10}");
  }

  // Two-dimensional (valid, no-overhang) convolution: the kernel is reversed in
  // both dimensions. Verified against wolframscript.
  #[test]
  fn two_dimensional_convolve() {
    assert_eq!(
      interpret(
        "ListConvolve[{{1, 1}, {1, 1}}, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]"
      )
      .unwrap(),
      "{{12, 16}, {24, 28}}"
    );
    // A non-symmetric kernel exposes the double reversal.
    assert_eq!(
      interpret(
        "ListConvolve[{{1, 2}, {3, 4}}, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]"
      )
      .unwrap(),
      "{{23, 33}, {53, 63}}"
    );
    assert_eq!(
      interpret("ListConvolve[{{a, b}, {c, d}}, {{1, 2}, {3, 4}}]").unwrap(),
      "{{4*a + 3*b + 2*c + d}}"
    );
  }

  // Machine-number data takes a direct numeric path (the symbolic one is
  // far too slow for a kernel of a thousand entries); exact data must not.
  #[test]
  fn one_dimensional_correlate_numeric_and_exact() {
    assert_eq!(
      interpret("ListCorrelate[{-1, 0, 1}, {1.5, 2, 4, 8.25}]").unwrap(),
      "{2.5, 6.25}"
    );
    assert_eq!(
      interpret("ListCorrelate[{-1, 0, 1}, {1, 2, 4, 8}]").unwrap(),
      "{3, 6}"
    );
    assert_eq!(
      interpret(
        "Length[ListCorrelate[Append[PadRight[{-1}, 1000], 1], \
         Range[4000] + 0.5]]"
      )
      .unwrap(),
      "3000"
    );
  }

  // Two-dimensional cross-correlation applies the kernel without reversal.
  #[test]
  fn two_dimensional_correlate() {
    assert_eq!(
      interpret(
        "ListCorrelate[{{1, 0}, {0, 1}}, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]"
      )
      .unwrap(),
      "{{6, 8}, {12, 14}}"
    );
    assert_eq!(
      interpret(
        "ListCorrelate[{{1, 2}, {3, 4}}, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]"
      )
      .unwrap(),
      "{{37, 47}, {67, 77}}"
    );
  }

  // ListConvolve[ker, list, {kL, kR}] aligns kernel element kL with the
  // first list element and kR with the last, wrapping cyclically. {1, 1}
  // gives a full cyclic convolution of length n.
  #[test]
  fn cyclic_overhang_one_one() {
    assert_eq!(
      interpret("ListConvolve[{1, 2}, {3, 4, 5}, {1, 1}]").unwrap(),
      "{13, 10, 13}"
    );
  }

  // An integer overhang k is shorthand for {k, k}.
  #[test]
  fn integer_overhang_shorthand() {
    assert_eq!(
      interpret("ListConvolve[{1, 2}, {3, 4, 5}, 1]").unwrap(),
      "{13, 10, 13}"
    );
    assert_eq!(
      interpret("ListConvolve[{1, 2}, {3, 4, 5}, -1]").unwrap(),
      "{10, 13, 13}"
    );
  }

  // {-1, 1} reproduces the default ("valid") 2-argument result.
  #[test]
  fn overhang_minus_one_one_matches_default() {
    assert_eq!(
      interpret("ListConvolve[{1, 1, 1}, {1, 2, 3, 4, 5}, {-1, 1}]").unwrap(),
      "{6, 9, 12}"
    );
  }

  // {1, -1} gives the extended (full) cyclic convolution of length n+m-1.
  #[test]
  fn overhang_one_minus_one_full() {
    assert_eq!(
      interpret("ListConvolve[{x, y}, {a, b, c, d}, {1, -1}]").unwrap(),
      "{a*x + d*y, b*x + a*y, c*x + b*y, d*x + c*y, a*x + d*y}"
    );
  }

  // A 4th argument supplies a scalar padding used instead of cyclic wrap.
  #[test]
  fn scalar_padding() {
    assert_eq!(
      interpret("ListConvolve[{1, 1}, {1, 2, 3, 4}, {1, 1}, 0]").unwrap(),
      "{1, 3, 5, 7}"
    );
  }

  // A 5th and 6th argument replace Times and Plus. With List for both, the
  // terms come out in data order — convolution walks the kernel backwards.
  #[test]
  fn generalized_operations() {
    assert_eq!(
      interpret("ListConvolve[{x, y}, {a, b, c}, 1, p, Times, Plus]").unwrap(),
      "{a*x + p*y, b*x + a*y, c*x + b*y}"
    );
    assert_eq!(
      interpret("ListConvolve[{x, y}, {a, b, c}, 1, p, List, List]").unwrap(),
      "{{{y, p}, {x, a}}, {{y, a}, {x, b}}, {{y, b}, {x, c}}}"
    );
  }
}

mod list_correlate {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("ListCorrelate[{1, -1}, {1, 2, 4, 8, 16}]").unwrap(),
      "{-1, -2, -4, -8}"
    );
  }

  #[test]
  fn symmetric_kernel() {
    assert_eq!(
      interpret("ListCorrelate[{1, 1, 1}, {a, b, c, d, e}]").unwrap(),
      "{a + b + c, b + c + d, c + d + e}"
    );
  }

  #[test]
  fn numeric() {
    assert_eq!(
      interpret("ListCorrelate[{1, 2, 1}, {1, 0, 0, 1, 0}]").unwrap(),
      "{1, 1, 2}"
    );
  }

  // ListCorrelate[ker, list, {kL, kR}] aligns kernel element kL with the
  // first list element and kR with the last, wrapping cyclically (no kernel
  // reversal, unlike ListConvolve). {1, 1} gives a length-n cyclic result.
  #[test]
  fn cyclic_overhang_one_one() {
    assert_eq!(
      interpret("ListCorrelate[{1, 2}, {3, 4, 5}, {1, 1}]").unwrap(),
      "{11, 14, 11}"
    );
  }

  // An integer overhang k is shorthand for {k, k}.
  #[test]
  fn integer_overhang_shorthand() {
    assert_eq!(
      interpret("ListCorrelate[{1, 2}, {3, 4, 5}, 1]").unwrap(),
      "{11, 14, 11}"
    );
    assert_eq!(
      interpret("ListCorrelate[{1, 2}, {3, 4, 5}, -1]").unwrap(),
      "{11, 11, 14}"
    );
  }

  // {1, -1} reproduces the default ("valid") 2-argument result.
  #[test]
  fn overhang_one_minus_one_matches_default() {
    assert_eq!(
      interpret("ListCorrelate[{x, y}, {a, b, c, d}, {1, -1}]").unwrap(),
      "{a*x + b*y, b*x + c*y, c*x + d*y}"
    );
  }

  // {-1, 1} gives the extended (full) cyclic correlation of length n+m-1.
  #[test]
  fn overhang_minus_one_one_full() {
    assert_eq!(
      interpret("ListCorrelate[{1, 1, 1}, {1, 2, 3, 4, 5}, {-1, 1}]").unwrap(),
      "{10, 8, 6, 9, 12, 10, 8}"
    );
  }

  // A 4th argument supplies a scalar padding used instead of cyclic wrap.
  #[test]
  fn scalar_padding() {
    assert_eq!(
      interpret("ListCorrelate[{1, 1}, {1, 2, 3, 4}, {1, 1}, 0]").unwrap(),
      "{3, 5, 7, 4}"
    );
  }

  // Machine-number overhang correlations and convolutions are summed
  // directly: a sample autocovariance `ListCorrelate[y, y, {1, 1}, 0]` of
  // a few thousand reals used to build millions of symbolic products.
  #[test]
  fn machine_number_overhang_fast_path() {
    assert_eq!(
      interpret("ListCorrelate[{1., 2., 3.}, {1., 2., 3.}, {1, 1}, 0]")
        .unwrap(),
      "{14., 8., 3.}"
    );
    assert_eq!(
      interpret("ListCorrelate[{1., 2.}, {3., 4., 5.}, {1, 1}]").unwrap(),
      "{11., 14., 11.}"
    );
    assert_eq!(
      interpret("ListConvolve[{1., 2.}, {3., 4., 5.}, {1, 1}]").unwrap(),
      "{13., 10., 13.}"
    );
    assert_eq!(
      interpret("ListConvolve[{1., 2.}, {3., 4., 5.}, {1, 1}, 0]").unwrap(),
      "{3., 10., 13.}"
    );
    assert_eq!(
      interpret(
        "y = N[Range[3000]]; r = ListCorrelate[y, y, {1, 1}, 0]; \
         {Length[r], First[r], Last[r]}"
      )
      .unwrap(),
      "{3000, 9.0045005*^9, 3000.}"
    );
  }

  // A padding *list* extends the data cyclically: the element at index i
  // outside the data is padding[[(i - 1) mod L + 1]], so which element the
  // first overhanging position takes depends on how many there are.
  #[test]
  fn cyclic_padding_list() {
    assert_eq!(
      interpret("ListCorrelate[{x, y}, {a, b, c, d}, {1, 1}, {p, q}]").unwrap(),
      "{a*x + b*y, b*x + c*y, c*x + d*y, d*x + p*y}"
    );
    assert_eq!(
      interpret("ListCorrelate[{x, y}, {a, b, c, d}, {1, 1}, {p, q, r}]")
        .unwrap(),
      "{a*x + b*y, b*x + c*y, c*x + d*y, d*x + q*y}"
    );
    assert_eq!(
      interpret("ListCorrelate[{x, y, z}, {a, b, c, d}, {1, 1}, {p, q}]")
        .unwrap(),
      "{a*x + b*y + c*z, b*x + c*y + d*z, c*x + d*y + p*z, d*x + p*y + q*z}"
    );
    // Padding on the left as well, from an overhang that starts inside the
    // kernel.
    assert_eq!(
      interpret("ListCorrelate[{x, y, z}, {a, b, c}, {2, 1}, {p, q}]").unwrap(),
      "{q*x + a*y + b*z, a*x + b*y + c*z, b*x + c*y + q*z, c*x + q*y + p*z}"
    );
    assert_eq!(
      interpret("ListCorrelate[{x, y, z, w}, {a, b, c}, {3, 1}, {p, q, r}]")
        .unwrap(),
      "{b*w + q*x + r*y + a*z, c*w + r*x + a*y + b*z, \
       p*w + a*x + b*y + c*z, q*w + b*x + c*y + p*z, \
       r*w + c*x + p*y + q*z}"
    );
  }

  // A 5th and 6th argument replace Times and Plus, giving each output
  // element as h[g[k1, d1], g[k2, d2], ...].
  #[test]
  fn generalized_operations() {
    assert_eq!(
      interpret("ListCorrelate[{x, y}, {a, b, c}, 1, p, Times, Plus]").unwrap(),
      "{a*x + b*y, b*x + c*y, c*x + p*y}"
    );
    assert_eq!(
      interpret("ListCorrelate[{x, y}, {a, b, c}, 1, p, f, g]").unwrap(),
      "{g[f[x, a], f[y, b]], g[f[x, b], f[y, c]], g[f[x, c], f[y, p]]}"
    );
    assert_eq!(
      interpret("ListCorrelate[{x, y}, {a, b, c}, 1, p, List, List]").unwrap(),
      "{{{x, a}, {y, b}}, {{x, b}, {y, c}}, {{x, c}, {y, p}}}"
    );
    assert_eq!(
      interpret("ListCorrelate[{1, 1}, {1, 2, 3, 4}, {1, -1}, 0, Times, Max]")
        .unwrap(),
      "{2, 3, 4}"
    );
  }

  // A multi-dimensional kernel used to be treated as a list of scalars,
  // producing nonsense like `{1, 1}*{a, b, c} + {1, 1}*{d, e, f}`; it then
  // stayed unevaluated. It now cyclically correlates rank-for-rank, with one
  // offset per dimension (`1` here broadcasts to `{1, 1}`) — matching
  // wolframscript's `{{a + b + d + e, b + c + e + f, a + c + d + f},
  // {d + e + g + h, e + f + h + i, d + f + g + i}, {a + b + g + h,
  // b + c + h + i, a + c + g + i}}`.
  #[test]
  fn multidimensional_overhang_correlates_rank_for_rank() {
    assert_eq!(
      interpret(
        "ListCorrelate[{{1, 1}, {1, 1}}, {{a, b, c}, {d, e, f}, {g, h, i}}, 1]"
      )
      .unwrap(),
      "{{a + b + d + e, b + c + e + f, a + c + d + f}, \
       {d + e + g + h, e + f + h + i, d + f + g + i}, \
       {a + b + g + h, b + c + h + i, a + c + g + i}}"
    );
  }

  // The periodic-boundary finite-difference idiom: a 2×2 kernel with a
  // per-dimension offset list (not the scalar-broadcast form above), each
  // entry aligning a different kernel row/column with the array's edge.
  // Symmetric offsets (`{2, 2}`, kernel dimension 2) keep the output the
  // same shape as the input, and out-of-range neighbors wrap cyclically —
  // exactly the periodic boundary the stencil is meant to model.
  #[test]
  fn multidimensional_overhang_per_dimension_offsets() {
    assert_eq!(
      interpret("ListCorrelate[{{0, 1}, {0, -1}}, {{1, 2}, {3, 4}}, {2, 2}]")
        .unwrap(),
      "{{2, 2}, {-2, -2}}"
    );
    assert_eq!(
      interpret("ListCorrelate[{{1, 0}, {-1, 0}}, {{1, 2}, {3, 4}}, {1, 1}]")
        .unwrap(),
      "{{-2, -2}, {2, 2}}"
    );
  }

  // `ListConvolve` reverses the kernel in every dimension (unlike
  // `ListCorrelate`), so the same per-dimension offset spec walks the data
  // the other way. A unit-impulse kernel aligned at its offset reproduces
  // the data exactly, which is a useful sanity check on the alignment math.
  #[test]
  fn multidimensional_convolve_overhang() {
    assert_eq!(
      interpret("ListConvolve[{{1, 0}, {0, 0}}, {{1, 2}, {3, 4}}, {1, 1}]")
        .unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }

  // A rank mismatch between kernel and data still has no evaluation rule,
  // and leaves the call unevaluated rather than guessing.
  #[test]
  fn multidimensional_overhang_rank_mismatch_stays_unevaluated() {
    let input = "ListCorrelate[{{1, 1}, {1, 1}}, {a, b, c}, 1]";
    assert_eq!(interpret(input).unwrap(), input);
  }
}

mod probability {
  use super::*;

  #[test]
  fn uniform_greater_than() {
    // P(x > 1/2) for Uniform[0,1] = 1/2
    assert_eq!(
      interpret("Probability[x > 1/2, Distributed[x, UniformDistribution[]]]")
        .unwrap(),
      "1/2"
    );
  }

  #[test]
  fn uniform_less_than() {
    // P(x < 1/4) for Uniform[0,1] = 1/4
    assert_eq!(
      interpret("Probability[x < 1/4, Distributed[x, UniformDistribution[]]]")
        .unwrap(),
      "1/4"
    );
  }

  #[test]
  fn uniform_range() {
    // P(1/4 < x < 3/4) for Uniform[0,1] = 1/2
    assert_eq!(
      interpret(
        "Probability[1/4 < x < 3/4, Distributed[x, UniformDistribution[]]]"
      )
      .unwrap(),
      "1/2"
    );
  }

  #[test]
  fn bernoulli_equals_one() {
    // P(x == 1) for Bernoulli[1/3] = 1/3
    assert_eq!(
      interpret(
        "Probability[x == 1, Distributed[x, BernoulliDistribution[1/3]]]"
      )
      .unwrap(),
      "1/3"
    );
  }

  #[test]
  fn bernoulli_equals_zero() {
    // P(x == 0) for Bernoulli[1/4] = 3/4
    assert_eq!(
      interpret(
        "Probability[x == 0, Distributed[x, BernoulliDistribution[1/4]]]"
      )
      .unwrap(),
      "3/4"
    );
  }

  #[test]
  fn poisson_equals() {
    // P(x == 3) for Poisson[5] = 125/(6*E^5)
    assert_eq!(
      interpret("Probability[x == 3, Distributed[x, PoissonDistribution[5]]]")
        .unwrap(),
      "125/(6*E^5)"
    );
  }

  #[test]
  fn exponential_less_than() {
    // P(x < 2) for Exp[1] = 1 - E^(-2)
    assert_eq!(
      interpret(
        "Probability[x < 2, Distributed[x, ExponentialDistribution[1]]]"
      )
      .unwrap(),
      "(-1 + E^2)/E^2"
    );
  }

  #[test]
  fn normal_less_than() {
    // P(x < 0) for N[0,1] = 1/2 (by symmetry, CDF(0) = 1/2)
    assert_eq!(
      interpret("Probability[x < 0, Distributed[x, NormalDistribution[0, 1]]]")
        .unwrap(),
      "1/2"
    );
  }

  #[test]
  fn unevaluated_wrong_args() {
    // Wrong number of args returns unevaluated
    assert_eq!(
      interpret("Probability[x > 0]").unwrap(),
      "Probability[x > 0]"
    );
  }

  #[test]
  fn distributed_infix_operator_named_char() {
    // x \[Distributed] dist should parse as Distributed[x, dist]
    assert_eq!(
      interpret(
        "Probability[x == 3, x \\[Distributed] DiscreteUniformDistribution[{1, 6}]]"
      )
      .unwrap(),
      "1/6"
    );
  }

  #[test]
  fn distributed_infix_operator_unicode() {
    // The Unicode private-use char \uF3D2 should also work
    assert_eq!(
      interpret(
        "Probability[x == 3, x \u{F3D2} DiscreteUniformDistribution[{1, 6}]]"
      )
      .unwrap(),
      "1/6"
    );
  }

  #[test]
  fn distributed_infix_matches_function_form() {
    // Both forms must give identical results
    let named = interpret(
      "Probability[x == 3, x \\[Distributed] DiscreteUniformDistribution[{1, 6}]]",
    )
    .unwrap();
    let function_form = interpret(
      "Probability[x == 3, Distributed[x, DiscreteUniformDistribution[{1, 6}]]]",
    )
    .unwrap();
    assert_eq!(named, function_form);
  }

  #[test]
  fn joint_two_dice_sum_twelve() {
    // Classic two-dice probability. Only (6, 6) sums to 12 → 1/36.
    assert_eq!(
      interpret(
        "Probability[x + y == 12, \
         x \\[Distributed] DiscreteUniformDistribution[{1, 6}] \
         && y \\[Distributed] DiscreteUniformDistribution[{1, 6}]]"
      )
      .unwrap(),
      "1/36"
    );
  }

  #[test]
  fn joint_two_dice_sum_seven() {
    // Six outcomes sum to 7: (1,6), (2,5), (3,4), (4,3), (5,2), (6,1)
    // → 6/36 = 1/6.
    assert_eq!(
      interpret(
        "Probability[x + y == 7, \
         x \\[Distributed] DiscreteUniformDistribution[{1, 6}] \
         && y \\[Distributed] DiscreteUniformDistribution[{1, 6}]]"
      )
      .unwrap(),
      "1/6"
    );
  }

  #[test]
  fn joint_two_dice_inequality() {
    // P(x + y <= 4): (1,1),(1,2),(1,3),(2,1),(2,2),(3,1) → 6/36 = 1/6.
    assert_eq!(
      interpret(
        "Probability[x + y <= 4, \
         x \\[Distributed] DiscreteUniformDistribution[{1, 6}] \
         && y \\[Distributed] DiscreteUniformDistribution[{1, 6}]]"
      )
      .unwrap(),
      "1/6"
    );
  }
}

mod expectation {
  use super::*;

  #[test]
  fn normal_mean() {
    assert_eq!(
      interpret("Expectation[x, Distributed[x, NormalDistribution[3, 1]]]")
        .unwrap(),
      "3"
    );
  }

  #[test]
  fn uniform_mean() {
    assert_eq!(
      interpret("Expectation[x, Distributed[x, UniformDistribution[{0, 1}]]]")
        .unwrap(),
      "1/2"
    );
  }

  #[test]
  fn exponential_mean() {
    assert_eq!(
      interpret("Expectation[x, Distributed[x, ExponentialDistribution[3]]]")
        .unwrap(),
      "1/3"
    );
  }

  #[test]
  fn poisson_mean() {
    assert_eq!(
      interpret("Expectation[x, Distributed[x, PoissonDistribution[5]]]")
        .unwrap(),
      "5"
    );
  }

  #[test]
  fn bernoulli_mean() {
    assert_eq!(
      interpret("Expectation[x, Distributed[x, BernoulliDistribution[1/3]]]")
        .unwrap(),
      "1/3"
    );
  }

  #[test]
  fn normal_x_squared() {
    // E[x^2] for N[0,1] = Var + Mean^2 = 1 + 0 = 1
    assert_eq!(
      interpret("Expectation[x^2, Distributed[x, NormalDistribution[0, 1]]]")
        .unwrap(),
      "1"
    );
  }

  #[test]
  fn linear_expression() {
    // E[2x + 1] for Uniform[0,1] = 2*(1/2) + 1 = 2
    assert_eq!(
      interpret(
        "Expectation[2 x + 1, Distributed[x, UniformDistribution[{0, 1}]]]"
      )
      .unwrap(),
      "2"
    );
  }

  #[test]
  fn unevaluated_wrong_args() {
    assert_eq!(interpret("Expectation[x]").unwrap(), "Expectation[x]");
  }

  #[test]
  fn binormal_additively_separable() {
    // Audit case: `Expectation[x^2 + 3 E^y, Distributed[{x, y},
    // BinormalDistribution[1/3]]] == 1 + 3 Sqrt[E]`.
    // The two terms only touch one variable each, so the bivariate
    // expectation collapses to the sum of two univariate
    // expectations against standard normal marginals.
    assert_eq!(
      interpret(
        "Expectation[x^2 + 3*E^y, Distributed[{x, y}, BinormalDistribution[1/3]]]"
      )
      .unwrap(),
      "1 + 3*Sqrt[E]"
    );
  }

  #[test]
  fn binormal_marginal_variance() {
    // E[x^2] under standard BinormalDistribution: 1 (Var + Mean²).
    assert_eq!(
      interpret(
        "Expectation[x^2, Distributed[{x, y}, BinormalDistribution[1/3]]]"
      )
      .unwrap(),
      "1"
    );
  }

  #[test]
  fn binormal_separable_constant_term() {
    // Adding a pure constant: E[c + f(x)] = c + E[f(x)].
    assert_eq!(
      interpret(
        "Expectation[5 + y, Distributed[{x, y}, BinormalDistribution[1/3]]]"
      )
      .unwrap(),
      "5"
    );
  }

  #[test]
  fn binormal_cross_term_unevaluated() {
    // x*y carries correlation. Leave it symbolic for now rather than
    // silently returning a wrong answer.
    assert_eq!(
      interpret(
        "Expectation[x*y, Distributed[{x, y}, BinormalDistribution[1/3]]]"
      )
      .unwrap(),
      "Expectation[x*y, Distributed[{x, y}, BinormalDistribution[1/3]]]"
    );
  }
}

mod groupings {
  use super::*;

  #[test]
  fn single_element() {
    assert_eq!(interpret("Groupings[1, 2]").unwrap(), "{1}");
  }

  #[test]
  fn two_elements_binary() {
    assert_eq!(interpret("Groupings[2, 2]").unwrap(), "{{1, 2}}");
  }

  #[test]
  fn three_elements_binary() {
    assert_eq!(
      interpret("Groupings[{a, b, c}, 2]").unwrap(),
      "{{{a, b}, c}, {a, {b, c}}}"
    );
  }

  #[test]
  fn four_elements_binary() {
    assert_eq!(
      interpret("Groupings[{a, b, c, d}, 2]").unwrap(),
      "{{{{a, b}, c}, d}, {a, {{b, c}, d}}, {{a, {b, c}}, d}, {a, {b, {c, d}}}, {{a, b}, {c, d}}}"
    );
  }

  #[test]
  fn integer_form() {
    assert_eq!(
      interpret("Groupings[3, 2]").unwrap(),
      "{{{1, 2}, 3}, {1, {2, 3}}}"
    );
  }

  #[test]
  fn ternary_exact() {
    assert_eq!(interpret("Groupings[{a, b, c}, 3]").unwrap(), "{{a, b, c}}");
  }

  #[test]
  fn ternary_five_elements() {
    assert_eq!(
      interpret("Groupings[{a, b, c, d, e}, 3]").unwrap(),
      "{{{a, b, c}, d, e}, {a, {b, c, d}, e}, {a, b, {c, d, e}}}"
    );
  }

  #[test]
  fn ternary_impossible() {
    // 4 elements can't form a ternary tree
    assert_eq!(interpret("Groupings[{a, b, c, d}, 3]").unwrap(), "{}");
  }

  // ─── Named operator form: Groupings[list, f -> k] ─────────────────

  #[test]
  fn named_op_binary_three() {
    assert_eq!(
      interpret("Groupings[{a, b, c}, f -> 2]").unwrap(),
      "{f[f[a, b], c], f[a, f[b, c]]}"
    );
  }

  #[test]
  fn named_op_binary_four() {
    assert_eq!(
      interpret("Groupings[{a, b, c, d}, f -> 2]").unwrap(),
      "{f[f[f[a, b], c], d], f[a, f[f[b, c], d]], f[f[a, f[b, c]], d], f[a, f[b, f[c, d]]], f[f[a, b], f[c, d]]}"
    );
  }

  #[test]
  fn named_op_ternary_five() {
    assert_eq!(
      interpret("Groupings[{a, b, c, d, e}, f -> 3]").unwrap(),
      "{f[f[a, b, c], d, e], f[a, f[b, c, d], e], f[a, b, f[c, d, e]]}"
    );
  }

  #[test]
  fn named_op_integer_form() {
    assert_eq!(
      interpret("Groupings[3, f -> 2]").unwrap(),
      "{f[f[1, 2], 3], f[1, f[2, 3]]}"
    );
  }

  // Singleton list form `{f -> k}` behaves like `f -> k`.
  #[test]
  fn named_op_singleton_list() {
    assert_eq!(
      interpret("Groupings[{a, b, c}, {f -> 2}]").unwrap(),
      "{f[f[a, b], c], f[a, f[b, c]]}"
    );
  }

  // ─── Multi-operator form ──────────────────────────────────────────

  #[test]
  fn multi_op_two_ops_three_elements() {
    // n = 3 fits g (arity 3) as a single application; f (arity 2) gives
    // the two binary trees.
    assert_eq!(
      interpret("Groupings[{a, b, c}, {f -> 2, g -> 3}]").unwrap(),
      "{g[a, b, c], f[f[a, b], c], f[a, f[b, c]]}"
    );
  }

  #[test]
  fn multi_op_audit_case() {
    // Audit case: Groupings[{a, b, c, d}, {foo -> 3, bar -> 2}].
    assert_eq!(
      interpret("Groupings[{a, b, c, d}, {foo -> 3, bar -> 2}]").unwrap(),
      "{foo[bar[a, b], c, d], foo[a, bar[b, c], d], foo[a, b, bar[c, d]], bar[foo[a, b, c], d], bar[a, foo[b, c, d]], bar[bar[bar[a, b], c], d], bar[a, bar[bar[b, c], d]], bar[bar[a, bar[b, c]], d], bar[a, bar[b, bar[c, d]]], bar[bar[a, b], bar[c, d]]}"
    );
  }
}

mod peak_detect {
  use super::*;

  #[test]
  fn basic_peaks() {
    assert_eq!(
      interpret("PeakDetect[{1, 3, 2, 5, 1, 4, 2}]").unwrap(),
      "{0, 1, 0, 1, 0, 1, 0}"
    );
  }

  #[test]
  fn single_element() {
    assert_eq!(interpret("PeakDetect[{1}]").unwrap(), "{0}");
  }

  #[test]
  fn all_equal() {
    assert_eq!(interpret("PeakDetect[{2, 2, 2}]").unwrap(), "{0, 0, 0}");
  }

  #[test]
  fn plateau_peak() {
    assert_eq!(
      interpret("PeakDetect[{1, 3, 3, 2}]").unwrap(),
      "{0, 1, 1, 0}"
    );
  }

  #[test]
  fn monotonic_increasing() {
    assert_eq!(
      interpret("PeakDetect[{1, 2, 3, 4, 5}]").unwrap(),
      "{0, 0, 0, 0, 1}"
    );
  }

  #[test]
  fn monotonic_decreasing() {
    assert_eq!(interpret("PeakDetect[{3, 2, 1}]").unwrap(), "{1, 0, 0}");
  }

  #[test]
  fn endpoints_as_peaks() {
    assert_eq!(
      interpret("PeakDetect[{5, 3, 1, 3, 5}]").unwrap(),
      "{1, 0, 0, 0, 1}"
    );
  }

  #[test]
  fn sharpness_1() {
    assert_eq!(
      interpret("PeakDetect[{1, 3, 2, 5, 1, 4, 2}, 1]").unwrap(),
      "{0, 0, 0, 1, 0, 1, 0}"
    );
  }

  #[test]
  fn sharpness_2() {
    assert_eq!(
      interpret("PeakDetect[{1, 3, 2, 5, 1, 4, 2}, 2]").unwrap(),
      "{0, 0, 0, 1, 0, 0, 0}"
    );
  }

  #[test]
  fn docs_example() {
    assert_eq!(
      interpret(
        "PeakDetect[{2, 1, 3, 5, 6, 6, 4, 3, 2, 4, 7, 3, 2, 4, 2, 2, 1}]"
      )
      .unwrap(),
      "{1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0}"
    );
  }
}

mod through {
  use super::*;

  #[test]
  fn through_evaluates_the_threaded_head() {
    // The threaded `And[f[x], g[x]]` must evaluate rather than stay inert.
    assert_eq!(interpret("Through[And[EvenQ, OddQ][2]]").unwrap(), "False");
    assert_eq!(interpret("Through[Plus[Sin, Cos][0]]").unwrap(), "1");
  }

  #[test]
  fn through_keeps_held_heads_lazy() {
    // `And` is HoldAll, so the second function must not run once the first
    // has returned False (Part[m, 0, 1] would otherwise raise Part::partd).
    clear_state();
    assert_eq!(
      interpret(
        "m = {{1, 1}, {1, 1}}; \
         ok = And[First /* Curry[Between][{1, 2}], \
           Apply[Curry[Part, {1, 2, 3}][m]] /* EqualTo[1]] /* Through; \
         {ok[{0, 1}], ok[{1, 1}]}"
      )
      .unwrap(),
      "{False, True}"
    );
  }

  #[test]
  fn through_rule_head() {
    assert_eq!(
      interpret("Through[(Identity -> Sin)[0]]").unwrap(),
      "0 -> 0"
    );
    assert_eq!(interpret("Through[(a :> b)[x]]").unwrap(), "a[x] :> b[x]");
  }

  #[test]
  fn through_list_of_functions() {
    assert_eq!(
      interpret("Through[{Sin, Cos, Tan}[Pi/4]]").unwrap(),
      "{1/Sqrt[2], 1/Sqrt[2], 1}"
    );
  }

  #[test]
  fn through_min_max() {
    assert_eq!(interpret("Through[{Min, Max}[3, 1, 2]]").unwrap(), "{1, 3}");
  }

  #[test]
  fn through_single_function() {
    assert_eq!(interpret("Through[{f}[x, y]]").unwrap(), "{f[x, y]}");
  }

  #[test]
  fn through_variable_bound_list() {
    // `Through[h[args]]` must resolve `h` through the environment when it
    // is a plain identifier bound to a list, not just when the list is
    // written literally as the head.
    assert_eq!(
      interpret("lst = {Sin, Cos, Tan}; Through[lst[Pi/4]]").unwrap(),
      "{1/Sqrt[2], 1/Sqrt[2], 1}"
    );
    assert_eq!(
      interpret("lst = {f, g, h}; Through[lst[x]]").unwrap(),
      "{f[x], g[x], h[x]}"
    );
  }

  #[test]
  fn through_compound_function_values() {
    // Each element of the threaded list can itself be a compound
    // expression (not a bare symbol) that must be genuinely applied to
    // the argument, not stringified into a bogus function name — as
    // happens e.g. threading a list of `TransformationFunction`s built
    // from `RotationTransform`/`TranslationTransform` (the "Search for
    // Soma Cube Solutions" Demonstration's rotation-group idiom).
    assert_eq!(
      interpret(
        "rots = {RotationTransform[Pi/2, {1, 0, 0}], TranslationTransform[{0, 0, 0}]}; Through[rots[{1, 2, 3}]]"
      )
      .unwrap(),
      "{{1, -3, 2}, {1, 2, 3}}"
    );
  }
}

mod replace_level_spec {
  use woxi::interpret;

  #[test]
  fn replace_with_infinity_level() {
    assert_eq!(
      interpret("Replace[{1, {2, {3}}}, x_Integer :> x^2, Infinity]").unwrap(),
      "{1, {4, {9}}}"
    );
  }

  #[test]
  fn replace_with_zero_to_infinity() {
    assert_eq!(
      interpret("Replace[{1, {2, {3}}}, x_Integer :> x^2, {0, Infinity}]")
        .unwrap(),
      "{1, {4, {9}}}"
    );
  }

  #[test]
  fn replace_with_exact_level() {
    assert_eq!(
      interpret("Replace[{1, {2, {3}}}, x_Integer :> x^2, {2}]").unwrap(),
      "{1, {4, {3}}}"
    );
  }

  #[test]
  fn replace_with_level_range() {
    assert_eq!(
      interpret("Replace[{1, {2, {3}}}, x_Integer :> x^2, {1, 3}]").unwrap(),
      "{1, {4, {9}}}"
    );
  }

  // A bare integer levelspec `n` means levels {1, n}, not {0, n}: level 0
  // (the whole expression) is excluded, so the rule is applied once per
  // element rather than once per element and again to the whole result.
  #[test]
  fn replace_with_integer_level_one() {
    assert_eq!(
      interpret("Replace[{1, 2, 3}, x_ -> x^2, 1]").unwrap(),
      "{1, 4, 9}"
    );
  }

  #[test]
  fn replace_with_integer_level_shallowest_match() {
    // At levels {1, 2} the sublists already match at level 1, so each is
    // replaced with 0 and level 2 is never the deciding level.
    assert_eq!(
      interpret("Replace[{{1, 2}, {3, 4}}, x_ -> 0, 1]").unwrap(),
      "{0, 0}"
    );
    assert_eq!(
      interpret("Replace[{{1, 2}, {3, 4}}, x_ -> 0, 2]").unwrap(),
      "{0, 0}"
    );
  }

  #[test]
  fn replace_with_integer_level_in_head_chain() {
    assert_eq!(
      interpret("Replace[f[g[h[0]]], x_ -> q, 2]").unwrap(),
      "f[q]"
    );
  }

  #[test]
  fn replace_with_integer_level_zero_is_empty() {
    // Levels {1, 0} is an empty range, so nothing is replaced.
    assert_eq!(
      interpret("Replace[{1, 2, 3}, x_ -> x^2, 0]").unwrap(),
      "{1, 2, 3}"
    );
  }
}

mod cases_count_level_spec {
  use woxi::interpret;

  #[test]
  fn cases_infinity_level() {
    assert_eq!(
      interpret("Cases[{1, {2, 3}, {4, {5}}}, _Integer, Infinity]").unwrap(),
      "{1, 2, 3, 4, 5}"
    );
  }

  // Negative level bounds count from the leaves, at every depth of a deeply
  // nested expression; Position walks it the same way.
  #[test]
  fn negative_levels_on_nested_lists() {
    assert_eq!(
      interpret("Cases[{1, {2, {3, {4}}}}, _, {2, -2}]").unwrap(),
      "{{4}, {3, {4}}}"
    );
    assert_eq!(
      interpret("Position[{1, {2, {3, {4}}}}, _, {-2}]").unwrap(),
      "{{2, 2, 2}}"
    );
    assert_eq!(
      interpret("Cases[{-Infinity, f[2]}, _Integer, Infinity]").unwrap(),
      "{-1, 2}"
    );
  }

  // Cases[expr, pattern, Heads -> True] includes the head symbol in the
  // candidate pool.
  #[test]
  fn cases_heads_option_default_level() {
    assert_eq!(
      interpret(r"Cases[{b, 6, \[Pi]}, _Symbol, Heads -> True]").unwrap(),
      "{List, b, Pi}"
    );
  }

  // Without the option, Heads defaults to False and the head is excluded.
  #[test]
  fn cases_heads_default_excludes_head() {
    assert_eq!(
      interpret(r"Cases[{b, 6, \[Pi]}, _Symbol]").unwrap(),
      "{b, Pi}"
    );
  }

  #[test]
  fn cases_exact_level() {
    assert_eq!(
      interpret("Cases[{1, {2, 3}, {4, {5}}}, _Integer, {2}]").unwrap(),
      "{2, 3, 4}"
    );
  }

  #[test]
  fn count_infinity_level() {
    assert_eq!(
      interpret("Count[{1, {2, 3}, {4, {5}}}, _Integer, Infinity]").unwrap(),
      "5"
    );
  }

  #[test]
  fn delete_cases_infinity_level() {
    assert_eq!(
      interpret("DeleteCases[{1, {2, 3}, {4, {5}}}, _Integer, Infinity]")
        .unwrap(),
      "{{}, {{}}}"
    );
  }

  #[test]
  fn delete_cases_matches_rule_literally() {
    // DeleteCases has no `pattern -> rhs` form; a rule is matched as-is.
    assert_eq!(
      interpret("DeleteCases[{a -> 1, b -> 2}, a -> 1]").unwrap(),
      "{b -> 2}"
    );
    assert_eq!(
      interpret("DeleteCases[{0 -> -1, 1 -> 0, 2 -> 1}, 2/2 -> 0]").unwrap(),
      "{0 -> -1, 2 -> 1}"
    );
    assert_eq!(
      interpret("DeleteCases[{a -> 1, b -> 2}, _ -> 1]").unwrap(),
      "{b -> 2}"
    );
  }

  #[test]
  fn delete_cases_exact_level() {
    assert_eq!(
      interpret("DeleteCases[{1, {2, 3}, {4, {5}}}, _Integer, {2}]").unwrap(),
      "{1, {}, {{5}}}"
    );
  }

  #[test]
  fn cases_with_max_count() {
    // Cases[expr, pat, levelspec, n] returns at most n matches in scan order.
    assert_eq!(
      interpret("Cases[{1, {2, 3}, {4, {5, 6}}}, _Integer, Infinity, 3]")
        .unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn cases_with_max_count_flat() {
    assert_eq!(interpret("Cases[{a, b, c, a, b}, a, 1, 1]").unwrap(), "{a}");
    assert_eq!(
      interpret("Cases[{a, b, c, a, b}, a, Infinity, 5]").unwrap(),
      "{a, a}"
    );
  }

  #[test]
  fn cases_with_max_count_zero() {
    // n = 0 should always yield {}.
    assert_eq!(
      interpret("Cases[{1, 2, 3, 4, 5}, _Integer, 1, 0]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn cases_with_infinite_max_count() {
    // n = Infinity behaves the same as the 3-arg form.
    assert_eq!(
      interpret("Cases[{1, 2, 3, 4, 5}, _Integer, Infinity, Infinity]")
        .unwrap(),
      "{1, 2, 3, 4, 5}"
    );
  }

  #[test]
  fn cases_with_rule_and_levelspec() {
    // The 3-arg form should still apply Rule/RuleDelayed replacements
    // to matched elements (a regression check for the pattern :> rhs path).
    assert_eq!(
      interpret("Cases[{1, 2, 3, 4}, x_Integer :> x^2, 1]").unwrap(),
      "{1, 4, 9, 16}"
    );
  }

  #[test]
  fn cases_with_rule_and_max_count() {
    // 4-arg form combined with a Rule pattern.
    assert_eq!(
      interpret("Cases[{1, 2, 3, 4, 5}, x_Integer :> x^2, 1, 3]").unwrap(),
      "{1, 4, 9}"
    );
  }
}

mod tally_with_test {
  use super::*;

  #[test]
  fn tally_with_integer_tolerance() {
    // Groups elements equivalent (within 2) to the first representative
    // they encounter. 10 absorbs 11; 20 absorbs 21 and 22.
    assert_eq!(
      interpret(
        "Tally[{10, 11, 20, 21, 22}, Function[{a, b}, Abs[a - b] < 3]]"
      )
      .unwrap(),
      "{{10, 2}, {20, 3}}"
    );
  }

  #[test]
  fn tally_with_mod_equivalence() {
    assert_eq!(
      interpret(
        "Tally[{1, 2, 3, 4, 5, 6}, Function[{a, b}, Mod[a, 3] == Mod[b, 3]]]"
      )
      .unwrap(),
      "{{1, 2}, {2, 2}, {3, 2}}"
    );
  }

  #[test]
  fn tally_with_sort_equivalence() {
    assert_eq!(
      interpret(
        "Tally[{{1, 2}, {2, 1}, {3, 4}, {4, 3}}, \
         Function[{a, b}, Sort[a] == Sort[b]]]"
      )
      .unwrap(),
      "{{{1, 2}, 2}, {{3, 4}, 2}}"
    );
  }

  #[test]
  fn tally_with_test_empty_list() {
    assert_eq!(interpret("Tally[{}, Equal]").unwrap(), "{}");
  }

  #[test]
  fn tally_with_named_test() {
    assert_eq!(
      interpret("Tally[{1, 2, 3, 4, 5, 6}, EvenQ[#1 - #2] &]").unwrap(),
      "{{1, 3}, {2, 3}}"
    );
  }

  #[test]
  fn tally_with_bare_symbol_test() {
    // Everything passes Equal check only if literally equal, so this
    // reduces to the plain Tally behavior.
    assert_eq!(
      interpret("Tally[{a, b, a, c, b, a}, Equal]").unwrap(),
      "{{a, 3}, {b, 2}, {c, 1}}"
    );
  }

  // A SameTest that does not evaluate to True/False draws Tally::smtst and the
  // pairs are treated as distinct, matching wolframscript.
  #[test]
  fn tally_non_boolean_test_emits_smtst() {
    let r =
      woxi::interpret_with_stdout("Tally[{1, 1, 2, 3}, {{1}, {3}}]").unwrap();
    assert_eq!(r.result, "{{1, 1}, {1, 1}, {2, 1}, {3, 1}}");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "Tally::smtst: Application of the SameTest function yielded \
         {{1}, {3}}[1, 1], which evaluates to {{1}, {3}}[1, 1]."
      )),
      "{:?}",
      r.warnings
    );
  }
}

mod take_largest {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("TakeLargest[{3, 1, 4, 1, 5, 9, 2, 6}, 3]").unwrap(),
      "{9, 6, 5}"
    );
  }

  #[test]
  fn reals() {
    assert_eq!(
      interpret("TakeLargest[{3.5, 1.2, 4.7}, 2]").unwrap(),
      "{4.7, 3.5}"
    );
  }

  #[test]
  fn rationals() {
    assert_eq!(
      interpret("TakeLargest[{1/3, 1/2, 1/4, 1/5}, 2]").unwrap(),
      "{1/2, 1/3}"
    );
  }

  #[test]
  fn negative_numbers() {
    assert_eq!(
      interpret("TakeLargest[{-3, -1, -4, -1, -5}, 3]").unwrap(),
      "{-1, -1, -3}"
    );
  }

  #[test]
  fn n_exceeds_length() {
    // When n > length, return unevaluated.
    assert_eq!(
      interpret("TakeLargest[{5, 2, 8}, 5]").unwrap(),
      "TakeLargest[{5, 2, 8}, 5]"
    );
  }

  #[test]
  fn take_zero() {
    assert_eq!(interpret("TakeLargest[{3, 1, 4}, 0]").unwrap(), "{}");
  }

  // Operator form: TakeLargest[n][list].
  #[test]
  fn operator_form() {
    assert_eq!(interpret("TakeLargest[2][{5, 1, 8, 3}]").unwrap(), "{8, 5}");
  }

  #[test]
  fn operator_stays_inert() {
    assert_eq!(interpret("TakeLargest[2]").unwrap(), "TakeLargest[2]");
  }

  #[test]
  fn empty_list_zero() {
    assert_eq!(interpret("TakeLargest[{}, 0]").unwrap(), "{}");
  }

  #[test]
  fn missing_values_excluded() {
    // Default behavior (mirrors Wolfram's ExcludedForms -> {_Missing}):
    // Missing[...] entries are skipped, so the result is drawn only from
    // the numeric portion of the list.
    assert_eq!(
      interpret("TakeLargest[{-8, 150, Missing[abc]}, 2]").unwrap(),
      "{150, -8}"
    );
  }

  #[test]
  fn excluded_forms_empty_includes_missing() {
    // ExcludedForms -> {} keeps every element; canonical descending
    // order places Missing[...] above numbers.
    assert_eq!(
      interpret("TakeLargest[{-8, 150, Missing[abc]}, 2, ExcludedForms -> {}]")
        .unwrap(),
      "{Missing[abc], 150}"
    );
  }

  #[test]
  fn excluded_forms_multiple_missing() {
    assert_eq!(
      interpret(
        "TakeLargest[{-8, 150, Missing[abc], Missing[foo]}, 3, \
         ExcludedForms -> {}]"
      )
      .unwrap(),
      "{Missing[foo], Missing[abc], 150}"
    );
  }

  #[test]
  fn excluded_forms_explicit_missing_pattern() {
    assert_eq!(
      interpret(
        "TakeLargest[{-8, 150, Missing[abc]}, 2, \
         ExcludedForms -> {_Missing}]"
      )
      .unwrap(),
      "{150, -8}"
    );
  }

  // An invalid count spec (not a non-negative integer, Infinity, or UpTo)
  // emits TakeLargest::innfup and returns the call unevaluated, matching
  // wolframscript.
  #[test]
  fn invalid_spec_emits_innfup() {
    for spec in ["{2}", "-1", "2.5"] {
      let src = format!("TakeLargest[{{5, 2, 8, 1, 9}}, {spec}]");
      let r = woxi::interpret_with_stdout(&src).unwrap();
      assert_eq!(r.result, format!("TakeLargest[{{5, 2, 8, 1, 9}}, {spec}]"));
      assert!(
        r.warnings.iter().any(|w| w.contains("TakeLargest::innfup")),
        "spec {spec}: expected innfup, got {:?}",
        r.warnings
      );
    }
  }

  // Requesting more elements than the list holds — a plain integer over the
  // length, or Infinity — emits TakeLargest::insuff.
  #[test]
  fn too_many_emits_insuff() {
    let r = woxi::interpret_with_stdout("TakeLargest[{5, 2, 8}, 5]").unwrap();
    assert_eq!(r.result, "TakeLargest[{5, 2, 8}, 5]");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "TakeLargest::insuff: Cannot take 5 element(s) from a list of length 3."
      )),
      "{:?}",
      r.warnings
    );
    let inf =
      woxi::interpret_with_stdout("TakeLargest[{5, 2, 8}, Infinity]").unwrap();
    assert!(
      inf.warnings.iter().any(|w| w.contains(
        "TakeLargest::insuff: Cannot take Infinity element(s) from a list of length 3."
      )),
      "{:?}",
      inf.warnings
    );
  }

  // UpTo[k] clamps to the available length rather than erroring.
  #[test]
  fn upto_clamps_to_length() {
    assert_eq!(
      interpret("TakeLargest[{5, 2, 8, 1, 9}, UpTo[10]]").unwrap(),
      "{9, 8, 5, 2, 1}"
    );
  }
}

mod take_smallest {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("TakeSmallest[{3, 1, 4, 1, 5, 9, 2, 6}, 3]").unwrap(),
      "{1, 1, 2}"
    );
  }

  // Operator form: TakeSmallest[n][list].
  #[test]
  fn operator_form() {
    assert_eq!(
      interpret("TakeSmallest[2][{5, 1, 8, 3}]").unwrap(),
      "{1, 3}"
    );
  }

  #[test]
  fn reals() {
    assert_eq!(
      interpret("TakeSmallest[{3.5, 1.2, 4.7}, 2]").unwrap(),
      "{1.2, 3.5}"
    );
  }

  #[test]
  fn rationals() {
    assert_eq!(
      interpret("TakeSmallest[{1/3, 1/2, 1/4, 1/5}, 2]").unwrap(),
      "{1/5, 1/4}"
    );
  }

  #[test]
  fn negative_numbers() {
    assert_eq!(
      interpret("TakeSmallest[{-3, -1, -4, -1, -5}, 3]").unwrap(),
      "{-5, -4, -3}"
    );
  }

  #[test]
  fn n_exceeds_length() {
    assert_eq!(
      interpret("TakeSmallest[{5, 2, 8}, 5]").unwrap(),
      "TakeSmallest[{5, 2, 8}, 5]"
    );
  }

  #[test]
  fn take_zero() {
    assert_eq!(interpret("TakeSmallest[{3, 1, 4}, 0]").unwrap(), "{}");
  }
}

mod ratios_tests {
  use super::*;

  #[test]
  fn ratios_basic() {
    assert_eq!(interpret("Ratios[{1, 2, 4, 8}]").unwrap(), "{2, 2, 2}");
  }

  #[test]
  fn ratios_symbolic() {
    assert_eq!(
      interpret("Ratios[{a, b, c, d}]").unwrap(),
      "{b/a, c/b, d/c}"
    );
  }

  #[test]
  fn ratios_empty() {
    assert_eq!(interpret("Ratios[{}]").unwrap(), "{}");
  }

  /// A zero denominator must report the `Divide` messages wolframscript's
  /// `Ratios` emits, not the `Power::infy` + `Infinity::indet` pair the
  /// `a * b^-1` route produces. Found by the differential fuzzer on
  /// `Ratios[{0, 0}]`.
  #[test]
  fn ratios_zero_denominator_reports_divide_messages() {
    for (code, value, message) in [
      ("Ratios[{0, 0}]", "{Indeterminate}", "Divide::indet"),
      ("Ratios[{0, 1}]", "{ComplexInfinity}", "Divide::infy"),
      ("Ratios[{1, 0, 1}]", "{0, ComplexInfinity}", "Divide::infy"),
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, value, "value for {code}");
      // The message text is laid out as a 2D fraction, so the tag is not
      // at the start of the line.
      assert!(
        result.warnings.iter().any(|m| m.contains(message)),
        "expected {message} for {code}, got {:?}",
        result.warnings
      );
    }
  }

  #[test]
  fn ratios_single_element() {
    assert_eq!(interpret("Ratios[{5}]").unwrap(), "{}");
  }

  #[test]
  fn ratios_iterated_second_arg() {
    // Ratios[list, n] applies Ratios n times.
    assert_eq!(interpret("Ratios[{1, 2, 4, 8}, 2]").unwrap(), "{1, 1}");
  }

  #[test]
  fn ratios_iterated_three() {
    assert_eq!(interpret("Ratios[{1, 2, 4, 8, 16}, 3]").unwrap(), "{1, 1}");
  }

  #[test]
  fn ratios_iterated_symbolic() {
    assert_eq!(
      interpret("Ratios[{a, b, c, d, e}, 2]").unwrap(),
      "{(a*c)/b^2, (b*d)/c^2, (c*e)/d^2}"
    );
  }

  #[test]
  fn ratios_iterated_zero() {
    // Ratios[list, 0] returns the original list.
    assert_eq!(interpret("Ratios[{1, 2, 3}, 0]").unwrap(), "{1, 2, 3}");
  }

  #[test]
  fn ratios_non_list_head() {
    // Ratios only works on List; other heads return unevaluated.
    assert_eq!(
      interpret("Ratios[f[a, b, c]]").unwrap(),
      "Ratios[f[a, b, c]]"
    );
  }

  #[test]
  fn ratios_with_step() {
    // Ratios[list, n, s] takes ratios between elements s apart.
    assert_eq!(interpret("Ratios[{1, 2, 4, 8}, 1, 2]").unwrap(), "{4, 4}");
    assert_eq!(
      interpret("Ratios[{1, 3, 9, 27, 81}, 1, 2]").unwrap(),
      "{9, 9, 9}"
    );
    // n applications with the step; a step of 1 is the ordinary form.
    assert_eq!(
      interpret("Ratios[{1, 2, 4, 8, 16, 32}, 2, 2]").unwrap(),
      "{1, 1}"
    );
    // A step wider than the list yields an empty result.
    assert_eq!(interpret("Ratios[{1, 2}, 1, 3]").unwrap(), "{}");
  }

  #[test]
  fn ratios_non_list_atom_emits_listrp() {
    // Concrete non-list arguments (numbers, NumericQ atoms, strings,
    // associations, booleans) stay unevaluated with Ratios::listrp.
    assert_eq!(interpret("Ratios[5]").unwrap(), "Ratios[5]");
    assert_eq!(interpret("Ratios[Pi]").unwrap(), "Ratios[Pi]");
    assert_eq!(interpret("Ratios[Sin[2]]").unwrap(), "Ratios[Sin[2]]");
    assert_eq!(
      interpret("Ratios[<|a -> 2, b -> 4|>]").unwrap(),
      "Ratios[<|a -> 2, b -> 4|>]"
    );
    assert_eq!(interpret("Ratios[5, 2]").unwrap(), "Ratios[5, 2]");
    // A bare symbol may still become a list, so it stays quiet.
    assert_eq!(interpret("Ratios[x]").unwrap(), "Ratios[x]");
  }
}

mod splice {
  use super::*;

  #[test]
  fn splice_in_list() {
    assert_eq!(interpret("{1, Splice[{2, 3}], 4}").unwrap(), "{1, 2, 3, 4}");
  }

  #[test]
  fn splice_not_in_other_heads() {
    // Splice without head arg only works inside List, not other heads.
    assert_eq!(
      interpret("f[1, Splice[{2, 3}], 4]").unwrap(),
      "f[1, Splice[{2, 3}], 4]"
    );
  }

  #[test]
  fn splice_unevaluated_at_top_level() {
    assert_eq!(interpret("Splice[{a, b, c}]").unwrap(), "Splice[{a, b, c}]");
  }

  #[test]
  fn splice_with_matching_head() {
    // Splice[list, head] splices into functions with that head.
    assert_eq!(interpret("f[Splice[{1, 2}, f]]").unwrap(), "f[1, 2]");
  }

  #[test]
  fn splice_with_non_matching_head() {
    // Splice[list, head] does NOT splice when the enclosing head differs.
    assert_eq!(
      interpret("f[Splice[{1, 2}, List]]").unwrap(),
      "f[Splice[{1, 2}, List]]"
    );
  }

  #[test]
  fn splice_with_head_not_in_list() {
    // Splice[list, f] does NOT splice inside List.
    assert_eq!(
      interpret("{Splice[{1, 2}, f]}").unwrap(),
      "{Splice[{1, 2}, f]}"
    );
  }

  #[test]
  fn splice_empty_list() {
    assert_eq!(interpret("{1, Splice[{}], 2}").unwrap(), "{1, 2}");
  }

  #[test]
  fn splice_multiple() {
    assert_eq!(
      interpret("{Splice[{a}], Splice[{b, c}]}").unwrap(),
      "{a, b, c}"
    );
  }

  #[test]
  fn splice_with_explicit_list_head() {
    // Splice[list, List] should also work inside List.
    assert_eq!(
      interpret("{1, Splice[{2, 3}, List], 4}").unwrap(),
      "{1, 2, 3, 4}"
    );
  }

  #[test]
  fn splice_two_arg_unevaluated_at_top_level() {
    assert_eq!(
      interpret("Splice[{1, 2}, List]").unwrap(),
      "Splice[{1, 2}, List]"
    );
  }
}

mod matrix_q_with_test {
  use super::*;

  #[test]
  fn number_q() {
    assert_eq!(
      interpret("MatrixQ[{{1, 3}, {4.0, 3/2}}, NumberQ]").unwrap(),
      "True"
    );
  }

  #[test]
  fn positive() {
    assert_eq!(
      interpret("MatrixQ[{{1, 2}, {3, 4 + 5}}, Positive]").unwrap(),
      "True"
    );
  }

  #[test]
  fn positive_with_complex() {
    assert_eq!(
      interpret("MatrixQ[{{1, 2 I}, {3, 4 + 5}}, Positive]").unwrap(),
      "False"
    );
  }

  #[test]
  fn one_arg_still_works() {
    assert_eq!(interpret("MatrixQ[{{1, 2}, {3, 4}}]").unwrap(), "True");
    assert_eq!(interpret("MatrixQ[{{1, 2}, {3}}]").unwrap(), "False");
  }
}

mod table_infinity_step {
  use super::*;

  #[test]
  fn infinity_step_gives_start_only() {
    assert_eq!(interpret("Table[i, {i, 1, 9, Infinity}]").unwrap(), "{1}");
  }
}

// `OptionValue["m"]` (string key) and `OptionValue[m]` (symbol key)
// should both resolve against the same `Options[f]` rule list — they
// share the same underlying name "m". Wolfram folds them together;
// previously Woxi only matched symbol keys.
mod option_value_string_key {
  use super::*;

  // `OptionsPattern[name -> default]` with one rule (no list) supplies
  // that default (Demonstration PredictiveScoresAndUltimateTestPassage).
  #[test]
  fn single_rule_options_pattern_default() {
    assert_eq!(
      interpret(
        r#"g[x_, opts : OptionsPattern["inputRange" -> {120, 180}]] := OptionValue["inputRange"]; {g[1], g[1, "inputRange" -> {1, 2}]}"#
      )
      .unwrap(),
      "{{120, 180}, {1, 2}}"
    );
    assert_eq!(
      interpret(
        "h[OptionsPattern[b -> 3]] := OptionValue[b]; {h[], h[b -> 4]}"
      )
      .unwrap(),
      "{3, 4}"
    );
  }

  #[test]
  fn string_key_resolves_in_options_pattern() {
    clear_state();
    assert_eq!(
      interpret(
        r#"f[x_, OptionsPattern[f]] := x ^ OptionValue["m"]; Options[f] = {"m" -> 7}; f[x]"#
      )
      .unwrap(),
      "x^7"
    );
  }

  #[test]
  fn symbol_lookup_against_string_default() {
    clear_state();
    assert_eq!(
      interpret(
        r#"f[x_, OptionsPattern[f]] := x ^ OptionValue[m]; Options[f] = {"m" -> 7}; f[x]"#
      )
      .unwrap(),
      "x^7"
    );
  }

  #[test]
  fn string_lookup_against_symbol_default() {
    clear_state();
    assert_eq!(
      interpret(
        r#"f[x_, OptionsPattern[f]] := x ^ OptionValue["m"]; Options[f] = {m -> 7}; f[x]"#
      )
      .unwrap(),
      "x^7"
    );
  }
}

mod cases {
  use super::super::case_helpers::assert_case;

  #[test]
  fn list_literal() {
    assert_case(r#"{{1, 3}, {5, 7}}[[All, 1]]"#, r#"{1, 5}"#);
  }
  #[test]
  fn take_1() {
    assert_case(
      r#"{{1, 3}, {5, 7}}[[All, 1]]; Take[{{1, 3}, {5, 7}}, All, {1}]"#,
      r#"{{1}, {5}}"#,
    );
  }
  // Values carried between NestList/Nest steps are shared (cheap to copy
  // and re-evaluate); results must not change, including when a step reads
  // a large previous value several times or a symbol changes in between.
  #[test]
  fn nest_list_shared_steps() {
    assert_case(
      r#"Last[NestList[{#[[1]] + 1, Append[#[[2]], Length[#[[2]]]], Total[#[[2]]]} &, {0, Range[20], 0}, 3]]"#,
      r#"{3, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 20, 21, 22}, 251}"#,
    );
    assert_case(
      r#"k = 0; Nest[(k++; Append[#, a + k]) &, Table[a, {20}], 2][[-3 ;;]]"#,
      r#"{a, 1 + a, 2 + a}"#,
    );
  }
  #[test]
  fn nest_list_1() {
    assert_case(
      r#"NestList[#^2 + 1 &, 1, 7]"#,
      r#"{1, 2, 5, 26, 677, 458330, 210066388901, 44127887745906175987802}"#,
    );
  }
  #[test]
  fn table_1() {
    assert_case(
      r#"Sum[k, {k, 1, 10}]; Sum[k, {k, 1, n}]; Sum[1 / 2 ^ i, {i, 1, k}]; Sum[1 / 2 ^ i, {i, 1, Infinity}]; Sum[1 / ((-1)^k (2k + 1)), {k, 0, Infinity}]; Table[ Sum[i * j, {i, 0, n}, {j, 0, n}], {n, 0, 4} ]"#,
      r#"{0, 1, 9, 36, 100}"#,
    );
  }
  #[test]
  fn sum_1() {
    assert_case(
      r#"Sum[k, {k, 1, 10}]; Sum[k, {k, 1, n}]; Sum[1 / 2 ^ i, {i, 1, k}]; Sum[1 / 2 ^ i, {i, 1, Infinity}]; Sum[1 / ((-1)^k (2k + 1)), {k, 0, Infinity}]; Table[ Sum[i * j, {i, 0, n}, {j, 0, n}], {n, 0, 4} ]; Sum[1 / k ^ 2, {k, 1, n}]"#,
      r#"HarmonicNumber[n, 2]"#,
    );
  }
  #[test]
  fn sum_2() {
    assert_case(
      r#"Sum[k, {k, 1, 10}]; Sum[k, {k, 1, n}]; Sum[1 / 2 ^ i, {i, 1, k}]; Sum[1 / 2 ^ i, {i, 1, Infinity}]; Sum[1 / ((-1)^k (2k + 1)), {k, 0, Infinity}]; Table[ Sum[i * j, {i, 0, n}, {j, 0, n}], {n, 0, 4} ]; Sum[1 / k ^ 2, {k, 1, n}]; Sum[k, {k, n, 2 n}]"#,
      r#"(3*n*(1 + n))/2"#,
    );
  }
  #[test]
  fn sum_3() {
    assert_case(
      r#"Sum[k, {k, 1, 10}]; Sum[k, {k, 1, n}]; Sum[1 / 2 ^ i, {i, 1, k}]; Sum[1 / 2 ^ i, {i, 1, Infinity}]; Sum[1 / ((-1)^k (2k + 1)), {k, 0, Infinity}]; Table[ Sum[i * j, {i, 0, n}, {j, 0, n}], {n, 0, 4} ]; Sum[1 / k ^ 2, {k, 1, n}]; Sum[k, {k, n, 2 n}]; Sum[k, {k, I, I + 1}]"#,
      r#"1 + 2*I"#,
    );
  }
  #[test]
  fn sum_4() {
    assert_case(
      r#"Sum[k, {k, 1, 10}]; Sum[k, {k, 1, n}]; Sum[1 / 2 ^ i, {i, 1, k}]; Sum[1 / 2 ^ i, {i, 1, Infinity}]; Sum[1 / ((-1)^k (2k + 1)), {k, 0, Infinity}]; Table[ Sum[i * j, {i, 0, n}, {j, 0, n}], {n, 0, 4} ]; Sum[1 / k ^ 2, {k, 1, n}]; Sum[k, {k, n, 2 n}]; Sum[k, {k, I, I + 1}]; Sum[k, {k, Range[5]}]"#,
      r#"15"#,
    );
  }
  #[test]
  fn sum_5() {
    assert_case(
      r#"Sum[k, {k, 1, 10}]; Sum[k, {k, 1, n}]; Sum[1 / 2 ^ i, {i, 1, k}]; Sum[1 / 2 ^ i, {i, 1, Infinity}]; Sum[1 / ((-1)^k (2k + 1)), {k, 0, Infinity}]; Table[ Sum[i * j, {i, 0, n}, {j, 0, n}], {n, 0, 4} ]; Sum[1 / k ^ 2, {k, 1, n}]; Sum[k, {k, n, 2 n}]; Sum[k, {k, I, I + 1}]; Sum[k, {k, Range[5]}]; Sum[f[i], {i, 1, 7}]"#,
      r#"f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7]"#,
    );
  }
  #[test]
  fn sum_6() {
    assert_case(
      r#"Sum[k, {k, 1, 10}]; Sum[k, {k, 1, n}]; Sum[1 / 2 ^ i, {i, 1, k}]; Sum[1 / 2 ^ i, {i, 1, Infinity}]; Sum[1 / ((-1)^k (2k + 1)), {k, 0, Infinity}]; Table[ Sum[i * j, {i, 0, n}, {j, 0, n}], {n, 0, 4} ]; Sum[1 / k ^ 2, {k, 1, n}]; Sum[k, {k, n, 2 n}]; Sum[k, {k, I, I + 1}]; Sum[k, {k, Range[5]}]; Sum[f[i], {i, 1, 7}]; Sum[x ^ 2, {x, 1, y}] - y * (y + 1) * (2 * y + 1) / 6"#,
      r#"0"#,
    );
  }
  #[test]
  fn sum_7() {
    assert_case(
      r#"Sum[k, {k, 1, 10}]; Sum[k, {k, 1, n}]; Sum[1 / 2 ^ i, {i, 1, k}]; Sum[1 / 2 ^ i, {i, 1, Infinity}]; Sum[1 / ((-1)^k (2k + 1)), {k, 0, Infinity}]; Table[ Sum[i * j, {i, 0, n}, {j, 0, n}], {n, 0, 4} ]; Sum[1 / k ^ 2, {k, 1, n}]; Sum[k, {k, n, 2 n}]; Sum[k, {k, I, I + 1}]; Sum[k, {k, Range[5]}]; Sum[f[i], {i, 1, 7}]; Sum[x ^ 2, {x, 1, y}] - y * (y + 1) * (2 * y + 1) / 6; Sum[i, {i, 1, 2.5}]"#,
      r#"3"#,
    );
  }
  #[test]
  fn sum_8() {
    assert_case(
      r#"Sum[k, {k, 1, 10}]; Sum[k, {k, 1, n}]; Sum[1 / 2 ^ i, {i, 1, k}]; Sum[1 / 2 ^ i, {i, 1, Infinity}]; Sum[1 / ((-1)^k (2k + 1)), {k, 0, Infinity}]; Table[ Sum[i * j, {i, 0, n}, {j, 0, n}], {n, 0, 4} ]; Sum[1 / k ^ 2, {k, 1, n}]; Sum[k, {k, n, 2 n}]; Sum[k, {k, I, I + 1}]; Sum[k, {k, Range[5]}]; Sum[f[i], {i, 1, 7}]; Sum[x ^ 2, {x, 1, y}] - y * (y + 1) * (2 * y + 1) / 6; Sum[i, {i, 1, 2.5}]; Sum[i, {i, 1.1, 2.5}]"#,
      r#"3.2"#,
    );
  }
  #[test]
  fn sum_9() {
    assert_case(
      r#"Sum[k, {k, 1, 10}]; Sum[k, {k, 1, n}]; Sum[1 / 2 ^ i, {i, 1, k}]; Sum[1 / 2 ^ i, {i, 1, Infinity}]; Sum[1 / ((-1)^k (2k + 1)), {k, 0, Infinity}]; Table[ Sum[i * j, {i, 0, n}, {j, 0, n}], {n, 0, 4} ]; Sum[1 / k ^ 2, {k, 1, n}]; Sum[k, {k, n, 2 n}]; Sum[k, {k, I, I + 1}]; Sum[k, {k, Range[5]}]; Sum[f[i], {i, 1, 7}]; Sum[x ^ 2, {x, 1, y}] - y * (y + 1) * (2 * y + 1) / 6; Sum[i, {i, 1, 2.5}]; Sum[i, {i, 1.1, 2.5}]; Sum[k, {k, I, I + 1.5}]"#,
      r#"1 + 2*I"#,
    );
  }
  // Running-product fast path for Sum[Factorial[var], {var, min, max(, step)}].
  // Iterates large factorial sums in O(n) bignum multiplications instead of
  // O(n^2) — covers the left-factorials RosettaCode script.
  #[test]
  fn sum_factorial_small() {
    assert_case(r#"Sum[k!, {k, 0, 5}]"#, r#"154"#);
  }
  #[test]
  fn sum_factorial_nonzero_min() {
    assert_case(r#"Sum[k!, {k, 3, 6}]"#, r#"870"#);
  }
  #[test]
  fn sum_factorial_with_step() {
    assert_case(r#"Sum[k!, {k, 0, 10, 2}]"#, r#"3669867"#);
  }
  #[test]
  fn sum_factorial_large() {
    assert_case(r#"Length[IntegerDigits[Sum[k!, {k, 0, 1000}]]]"#, r#"2568"#);
  }
  #[test]
  fn reverse_sort_1() {
    assert_case(r#"ReverseSort[{c, b, d, a}]"#, r#"{d, c, b, a}"#);
  }
  #[test]
  fn reverse_sort_2() {
    assert_case(
      r#"ReverseSort[{c, b, d, a}]; ReverseSort[{1, 2, 0, 3}, Less]"#,
      r#"{3, 2, 1, 0}"#,
    );
  }
  #[test]
  fn reverse_sort_3() {
    assert_case(
      r#"ReverseSort[{c, b, d, a}]; ReverseSort[{1, 2, 0, 3}, Less]; ReverseSort[{1, 2, 0, 3}, Greater]"#,
      r#"{0, 1, 2, 3}"#,
    );
  }
  #[test]
  fn sort_1() {
    assert_case(r#"Sort[{4, 1.0, a, 3+I}]"#, r#"{1., 3 + I, 4, a}"#);
  }
  #[test]
  fn list_log_plot_1() {
    assert_case(
      r#"ListLogPlot[Table[Fibonacci[n], {n, 10}]]"#,
      r#"Graphics[{{}, Annotation[{{Annotation[{Directive[PointSize[0.012833333333333334], RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[2]], Point[{{1., 0.}, {2., 0.}, {3., 0.6931471805599453}, {4., 1.0986122886681098}, {5., 1.6094379124341003}, {6., 2.0794415416798357}, {7., 2.5649493574615367}, {8., 3.044522437723423}, {9., 3.5263605246161616}, {10., 4.007333185232471}}]}, "Charting`Private`Tag#1"]}}, <|"HighlightElements" -> <|"Label" -> {"XYLabel"}, "Ball" -> {"IndicatedBall"}|>, "LayoutOptions" -> <|"PanelPlotLayout" -> <||>, "PlotRange" -> {{0., 10.}, {-0.31359656347995973, 4.007333185232471}}, "Frame" -> {{False, False}, {False, False}}, "AxesOrigin" -> {0., -0.31359656347995973}, "ImageSize" -> {360, 360/GoldenRatio}, "Axes" -> {True, True}, "LabelStyle" -> {}, "AspectRatio" -> GoldenRatio^(-1), "DefaultStyle" -> {Directive[PointSize[0.012833333333333334], RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[2]]}, "HighlightLabelingFunctions" -> <|"CoordinatesToolOptions" -> ({(Identity[#1] & )[#1[[1]]], (Exp[#1] & )[#1[[2]]]} & ), "ScalingFunctions" -> {{Identity, Identity}, {Log, Exp}}|>, "Primitives" -> {}, "GCFlag" -> False|>, "Meta" -> <|"DefaultHighlight" -> {"Dynamic", None}, "Index" -> {}, "Function" -> ListLogPlot, "GroupHighlight" -> False|>|>, "DynamicHighlight"], {{}, {}}}, {DisplayFunction -> Identity, GridLines -> {None, None}, DisplayFunction -> Identity, PlotInteractivity :> $PlotInteractivity, DefaultBaseStyle -> {"PlotGraphics", "Graphics"}, DisplayFunction -> Identity, PlotInteractivity :> $PlotInteractivity, DefaultBaseStyle -> {"PlotGraphics", "Graphics"}, DisplayFunction -> Identity, DisplayFunction -> Identity, PlotInteractivity :> $PlotInteractivity, DefaultBaseStyle -> {"PlotGraphics", "Graphics"}, AspectRatio -> GoldenRatio^(-1), Axes -> {True, True}, AxesLabel -> {None, None}, AxesOrigin -> {0., -0.31359656347995973}, DisplayFunction :> Identity, Frame -> {{False, False}, {False, False}}, FrameLabel -> {{None, None}, {None, None}}, FrameTicks -> {{Charting`ScaledTicks[{Log, Exp}, {Log, Exp}, "Nice", WorkingPrecision -> 15.954589770191003, RotateLabel -> 0], Charting`ScaledFrameTicks[{Log, Exp}]}, {Automatic, Automatic}}, GridLines -> {None, None}, GridLinesStyle -> Directive[GrayLevel[0.5, 0.4]], Method -> {"AxisPadding" -> Scaled[0.02], "DefaultBoundaryStyle" -> Automatic, "DefaultGraphicsInteraction" -> {"Version" -> 1.2, "TrackMousePosition" -> {True, False}, "Effects" -> {"Highlight" -> {"ratio" -> 2}, "HighlightPoint" -> {"ratio" -> 2}, "Droplines" -> {"freeformCursorMode" -> True, "placement" -> {"x" -> "All", "y" -> "None"}}}}, "DefaultMeshStyle" -> AbsolutePointSize[6], "DefaultPlotStyle" -> {Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[2]], Directive[RGBColor[0.95, 0.627, 0.1425], AbsoluteThickness[2]], Directive[RGBColor[0.455, 0.7, 0.21], AbsoluteThickness[2]], Directive[RGBColor[0.922526, 0.385626, 0.209179], AbsoluteThickness[2]], Directive[RGBColor[0.578, 0.51, 0.85], AbsoluteThickness[2]], Directive[RGBColor[0.772079, 0.431554, 0.102387], AbsoluteThickness[2]], Directive[RGBColor[0.4, 0.64, 1.], AbsoluteThickness[2]], Directive[RGBColor[1., 0.75, 0.], AbsoluteThickness[2]], Directive[RGBColor[0.8, 0.4, 0.76], AbsoluteThickness[2]], Directive[RGBColor[0.637, 0.65, 0.], AbsoluteThickness[2]], Directive[RGBColor[0.915, 0.3325, 0.2125], AbsoluteThickness[2]], Directive[RGBColor[0.40082222609352647, 0.5220066643438841, 0.85], AbsoluteThickness[2]], Directive[RGBColor[0.9728288904374106, 0.621644452187053, 0.07336199581899142], AbsoluteThickness[2]], Directive[RGBColor[0.736782672705901, 0.358, 0.5030266573755369], AbsoluteThickness[2]], Directive[RGBColor[0.28026441037696703, 0.715, 0.4292089322474965], AbsoluteThickness[2]]}, "DomainPadding" -> Scaled[0.02], "PointSizeFunction" -> "SmallPointSize", "RangePadding" -> Scaled[0.05], "OptimizePlotMarkers" -> True, "IncludeHighlighting" -> Automatic, "HighlightStyle" -> Automatic, "OptimizePlotMarkers" -> True, "IncludeHighlighting" -> "CurrentPoint", "HighlightStyle" -> Automatic, "OptimizePlotMarkers" -> True, "CoordinatesToolOptions" -> {"DisplayFunction" -> ({(Identity[#1] & )[#1[[1]]], (Exp[#1] & )[#1[[2]]]} & ), "CopiedValueFunction" -> ({(Identity[#1] & )[#1[[1]]], (Exp[#1] & )[#1[[2]]]} & )}}, PlotInteractivity :> <|"SystemLimits" -> 3000, "UserLimits" -> 10000, "UserInteractivity" -> True|>, PlotRange -> {{0., 10.}, {-0.31359656347995973, 4.007333185232471}}, PlotRangeClipping -> True, PlotRangePadding -> {{Scaled[0.02], Scaled[0.02]}, {Scaled[0.02], Scaled[0.05]}}, Ticks -> {Automatic, Charting`ScaledTicks[{Log, Exp}, {Log, Exp}, "Nice", WorkingPrecision -> 15.954589770191003, RotateLabel -> 0]}, PlotInteractivity :> $PlotInteractivity}]"#,
    );
  }
  #[test]
  fn list_log_plot_2() {
    assert_case(
      r#"ListLogPlot[Table[Fibonacci[n], {n, 10}]]; ListLogPlot[Table[n!, {n, 10}], Joined -> True]"#,
      r#"Graphics[{{}, Annotation[{{{}, {}, Annotation[{Hue[0.67, 0.6, 0.6], Directive[PointSize[0.012833333333333334], RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[2]], Line[{{1., 0.}, {2., 0.6931471805599453}, {3., 1.791759469228055}, {4., 3.1780538303479458}, {5., 4.787491742782046}, {6., 6.579251212010101}, {7., 8.525161361065415}, {8., 10.60460290274525}, {9., 12.801827480081469}, {10., 15.104412573075516}}]}, "Charting`Private`Tag#1"]}}, <|"HighlightElements" -> <|"Label" -> {"XYLabel"}, "Ball" -> {"IndicatedBall"}|>, "LayoutOptions" -> <|"PanelPlotLayout" -> <||>, "PlotRange" -> {{0., 10.}, {-1.1820060018356562, 15.104412573075516}}, "Frame" -> {{False, False}, {False, False}}, "AxesOrigin" -> {0., -1.1820060018356562}, "ImageSize" -> {360, 360/GoldenRatio}, "Axes" -> {True, True}, "LabelStyle" -> {}, "AspectRatio" -> GoldenRatio^(-1), "DefaultStyle" -> {Directive[PointSize[0.012833333333333334], RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[2]]}, "HighlightLabelingFunctions" -> <|"CoordinatesToolOptions" -> ({(Identity[#1] & )[#1[[1]]], (Exp[#1] & )[#1[[2]]]} & ), "ScalingFunctions" -> {{Identity, Identity}, {Log, Exp}}|>, "Primitives" -> {}, "GCFlag" -> False|>, "Meta" -> <|"DefaultHighlight" -> {"Dynamic", None}, "Index" -> {}, "Function" -> ListLogPlot, "GroupHighlight" -> False|>|>, "DynamicHighlight"], {{}, {}}}, {DisplayFunction -> Identity, GridLines -> {None, None}, DisplayFunction -> Identity, PlotInteractivity :> $PlotInteractivity, DefaultBaseStyle -> {"PlotGraphics", "Graphics"}, DisplayFunction -> Identity, PlotInteractivity :> $PlotInteractivity, DefaultBaseStyle -> {"PlotGraphics", "Graphics"}, DisplayFunction -> Identity, DisplayFunction -> Identity, PlotInteractivity :> $PlotInteractivity, DefaultBaseStyle -> {"PlotGraphics", "Graphics"}, AspectRatio -> GoldenRatio^(-1), Axes -> {True, True}, AxesLabel -> {None, None}, AxesOrigin -> {0., -1.1820060018356562}, DisplayFunction :> Identity, Frame -> {{False, False}, {False, False}}, FrameLabel -> {{None, None}, {None, None}}, FrameTicks -> {{Charting`ScaledTicks[{Log, Exp}, {Log, Exp}, "Nice", WorkingPrecision -> 15.954589770191003, RotateLabel -> 0], Charting`ScaledFrameTicks[{Log, Exp}]}, {Automatic, Automatic}}, GridLines -> {None, None}, GridLinesStyle -> Directive[GrayLevel[0.5, 0.4]], Method -> {"AxisPadding" -> Scaled[0.02], "DefaultBoundaryStyle" -> Automatic, "DefaultGraphicsInteraction" -> {"Version" -> 1.2, "TrackMousePosition" -> {True, False}, "Effects" -> {"Highlight" -> {"ratio" -> 2}, "HighlightPoint" -> {"ratio" -> 2}, "Droplines" -> {"freeformCursorMode" -> True, "placement" -> {"x" -> "All", "y" -> "None"}}}}, "DefaultMeshStyle" -> AbsolutePointSize[6], "DefaultPlotStyle" -> {Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[2]], Directive[RGBColor[0.95, 0.627, 0.1425], AbsoluteThickness[2]], Directive[RGBColor[0.455, 0.7, 0.21], AbsoluteThickness[2]], Directive[RGBColor[0.922526, 0.385626, 0.209179], AbsoluteThickness[2]], Directive[RGBColor[0.578, 0.51, 0.85], AbsoluteThickness[2]], Directive[RGBColor[0.772079, 0.431554, 0.102387], AbsoluteThickness[2]], Directive[RGBColor[0.4, 0.64, 1.], AbsoluteThickness[2]], Directive[RGBColor[1., 0.75, 0.], AbsoluteThickness[2]], Directive[RGBColor[0.8, 0.4, 0.76], AbsoluteThickness[2]], Directive[RGBColor[0.637, 0.65, 0.], AbsoluteThickness[2]], Directive[RGBColor[0.915, 0.3325, 0.2125], AbsoluteThickness[2]], Directive[RGBColor[0.40082222609352647, 0.5220066643438841, 0.85], AbsoluteThickness[2]], Directive[RGBColor[0.9728288904374106, 0.621644452187053, 0.07336199581899142], AbsoluteThickness[2]], Directive[RGBColor[0.736782672705901, 0.358, 0.5030266573755369], AbsoluteThickness[2]], Directive[RGBColor[0.28026441037696703, 0.715, 0.4292089322474965], AbsoluteThickness[2]]}, "DomainPadding" -> Scaled[0.02], "PointSizeFunction" -> "SmallPointSize", "RangePadding" -> Scaled[0.05], "OptimizePlotMarkers" -> True, "IncludeHighlighting" -> Automatic, "HighlightStyle" -> Automatic, "OptimizePlotMarkers" -> True, "IncludeHighlighting" -> "CurrentSet", "HighlightStyle" -> Automatic, "OptimizePlotMarkers" -> True, "CoordinatesToolOptions" -> {"DisplayFunction" -> ({(Identity[#1] & )[#1[[1]]], (Exp[#1] & )[#1[[2]]]} & ), "CopiedValueFunction" -> ({(Identity[#1] & )[#1[[1]]], (Exp[#1] & )[#1[[2]]]} & )}}, PlotInteractivity :> <|"SystemLimits" -> 3000, "UserLimits" -> 10000, "UserInteractivity" -> True|>, PlotRange -> {{0., 10.}, {-1.1820060018356562, 15.104412573075516}}, PlotRangeClipping -> True, PlotRangePadding -> {{Scaled[0.02], Scaled[0.02]}, {Scaled[0.02], Scaled[0.05]}}, Ticks -> {Automatic, Charting`ScaledTicks[{Log, Exp}, {Log, Exp}, "Nice", WorkingPrecision -> 15.954589770191003, RotateLabel -> 0]}, PlotInteractivity :> $PlotInteractivity}]"#,
    );
  }
  #[test]
  fn number_line_plot_1() {
    assert_case(
      r#"NumberLinePlot[Prime[Range[10]]]"#,
      r#"Graphics[{{RGBColor[0.24720000000000017, 0.24, 0.6], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{2, 1}]}}, {RGBColor[0.6, 0.24, 0.4428931686004542], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{3, 1}]}}, {RGBColor[0.6, 0.5470136627990908, 0.24], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{5, 1}]}}, {RGBColor[0.24, 0.6, 0.33692049419863584], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{7, 1}]}}, {RGBColor[0.24, 0.35317267440181815, 0.6], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{11, 1}]}}, {RGBColor[0.6, 0.24, 0.5632658430022722], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{13, 1}]}}, {RGBColor[0.6, 0.4266409883972719, 0.24], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{17, 1}]}}, {RGBColor[0.2634521802031821, 0.6, 0.24], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{19, 1}]}}, {RGBColor[0.24, 0.47354534880363613, 0.6], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{23, 1}]}}, {RGBColor[0.5163614825959097, 0.24, 0.6], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{29, 1}]}}}, AxesLabel -> {None}, Ticks -> {Automatic, Automatic}, FrameTicks -> {{Automatic, Automatic}, {Automatic, Automatic}}, PlotRange -> {{2., 29.}, {0, 1}}, PlotRangePadding -> {{Scaled[0.1], Scaled[0.1]}, {0, 1}}, AspectRatio -> 1/(10*GoldenRatio), AxesOrigin -> {Automatic, Automatic}, Axes -> {True, False}, ImagePadding -> All, {}]"#,
    );
  }
  #[test]
  fn number_line_plot_2() {
    assert_case(
      r#"NumberLinePlot[Prime[Range[10]]]; NumberLinePlot[Table[x^2, {x, 10}]]"#,
      r#"Graphics[{{RGBColor[0.24720000000000017, 0.24, 0.6], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{1, 1}]}}, {RGBColor[0.6, 0.24, 0.4428931686004542], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{4, 1}]}}, {RGBColor[0.6, 0.5470136627990908, 0.24], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{9, 1}]}}, {RGBColor[0.24, 0.6, 0.33692049419863584], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{16, 1}]}}, {RGBColor[0.24, 0.35317267440181815, 0.6], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{25, 1}]}}, {RGBColor[0.6, 0.24, 0.5632658430022722], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{36, 1}]}}, {RGBColor[0.6, 0.4266409883972719, 0.24], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{49, 1}]}}, {RGBColor[0.2634521802031821, 0.6, 0.24], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{64, 1}]}}, {RGBColor[0.24, 0.47354534880363613, 0.6], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{81, 1}]}}, {RGBColor[0.5163614825959097, 0.24, 0.6], PointSize[Medium], Directive[RGBColor[0.24, 0.6, 0.8], AbsoluteThickness[1.6]], {Point[{100, 1}]}}}, AxesLabel -> {None}, Ticks -> {Automatic, Automatic}, FrameTicks -> {{Automatic, Automatic}, {Automatic, Automatic}}, PlotRange -> {{1., 100.}, {0, 1}}, PlotRangePadding -> {{Scaled[0.1], Scaled[0.1]}, {0, 1}}, AspectRatio -> 1/(10*GoldenRatio), AxesOrigin -> {Automatic, Automatic}, Axes -> {True, False}, ImagePadding -> All, {}]"#,
    );
  }
  #[test]
  fn precision() {
    assert_case(
      r#"AnglePath[{90 Degree, 90 Degree, 90 Degree, 90 Degree}]; AnglePath[{{1, 1}, 90 Degree}, {{1, 90 Degree}, {2, 90 Degree}, {1, 90 Degree}, {2, 90 Degree}}]; AnglePath[{a, b}]; Precision[Part[AnglePath[{N[1/3, 100], N[2/3, 100]}], 2, 1]]"#,
      r#"100.9377270205895"#,
    );
  }
  #[test]
  fn from_continued_fraction() {
    assert_case(
      r#"FromContinuedFraction[{3, 7, 15, 1, 292, 1, 1, 1, 2, 1}]; FromContinuedFraction[Range[5]]"#,
      r#"225 / 157"#,
    );
  }
  #[test]
  fn table_2() {
    assert_case(
      r#"Table[JacobiSymbol[n, m], {n, 0, 10}, {m, 1, n, 2}]"#,
      r#"{{}, {1}, {1}, {1, 0}, {1, 1}, {1, -1, 0}, {1, 0, 1}, {1, 1, -1, 0}, {1, -1, -1, 1}, {1, 0, 1, 1, 0}, {1, 1, 0, -1, 1}}"#,
    );
  }
  #[test]
  fn table_3() {
    assert_case(
      r#"Table[KroneckerSymbol[n, m], {n, 5}, {m, 5}]"#,
      r#"{{1, 1, 1, 1, 1}, {1, 0, -1, 0, -1}, {1, -1, 0, 1, -1}, {1, 0, 1, 0, 1}, {1, -1, -1, 1, 0}}"#,
    );
  }
  #[test]
  fn table_4() {
    assert_case(
      r#"Table[PartitionsP[k], {k, -2, 12}]"#,
      r#"{0, 0, 1, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42, 56, 77}"#,
    );
  }
  #[test]
  fn table_5() {
    assert_case(
      r#"Table[SquaresR[2, n], {n, 10}]"#,
      r#"{4, 4, 0, 4, 8, 0, 0, 4, 4, 8}"#,
    );
  }
  #[test]
  fn table_6() {
    assert_case(
      r#"Table[SquaresR[2, n], {n, 10}]; Table[Sum[SquaresR[2, k], {k, 0, n^2}], {n, 5}]"#,
      r#"{5, 13, 29, 49, 81}"#,
    );
  }
  #[test]
  fn table_7() {
    assert_case(
      r#"Table[SquaresR[2, n], {n, 10}]; Table[Sum[SquaresR[2, k], {k, 0, n^2}], {n, 5}]; Table[SquaresR[4, n], {n, 10}]"#,
      r#"{8, 24, 32, 24, 48, 96, 64, 24, 104, 144}"#,
    );
  }
  #[test]
  fn table_8() {
    assert_case(
      r#"Table[SquaresR[2, n], {n, 10}]; Table[Sum[SquaresR[2, k], {k, 0, n^2}], {n, 5}]; Table[SquaresR[4, n], {n, 10}]; Table[SquaresR[6, n], {n, 10}]"#,
      r#"{12, 60, 160, 252, 312, 544, 960, 1020, 876, 1560}"#,
    );
  }
  #[test]
  fn table_9() {
    assert_case(
      r#"Table[SquaresR[2, n], {n, 10}]; Table[Sum[SquaresR[2, k], {k, 0, n^2}], {n, 5}]; Table[SquaresR[4, n], {n, 10}]; Table[SquaresR[6, n], {n, 10}]; Table[SquaresR[8, n], {n, 10}]"#,
      r#"{16, 112, 448, 1136, 2016, 3136, 5504, 9328, 12112, 14112}"#,
    );
  }
  #[test]
  fn member_q_1() {
    assert_case(r#"$PrintForms; MemberQ[$PrintForms, MyForm]"#, r#"False"#);
  }
  #[test]
  fn table_form() {
    assert_case(
      r#"TableForm[Array[a, {3,2}],TableDepth->1]"#,
      r#"TableForm[{{a[1, 1], a[1, 2]}, {a[2, 1], a[2, 2]}, {a[3, 1], a[3, 2]}}, TableDepth -> 1]"#,
    );
  }
  #[test]
  fn array_1() {
    assert_case(
      r#"Array[a,{4,3}]//MatrixForm"#,
      r#"MatrixForm[{{a[1, 1], a[1, 2], a[1, 3]}, {a[2, 1], a[2, 2], a[2, 3]}, {a[3, 1], a[3, 2], a[3, 3]}, {a[4, 1], a[4, 2], a[4, 3]}}]"#,
    );
  }
  // Complex numbers are as far apart as their difference is long.
  #[test]
  fn nearest_complex_numbers() {
    assert_case(
      r#"{Nearest[{1. + 0.*I, 0.9 + 0.*I, -0.3 + 0.7*I}, 1], Nearest[{1 + I, 2, 3 I}, 2.5 I]}"#,
      r#"{{1. + 0.*I}, {3*I}}"#,
    );
  }
  #[test]
  fn nearest_1() {
    assert_case(r#"Nearest[{5, 2.5, 10, 11, 15, 8.5, 14}, 12]"#, r#"{11}"#);
  }
  #[test]
  fn nearest_2() {
    assert_case(
      r#"Nearest[{5, 2.5, 10, 11, 15, 8.5, 14}, 12]; Nearest[{5, 2.5, 10, 11, 15, 8.5, 14}, 12, {All, 5}]"#,
      r#"{11, 10, 14, 15, 8.5}"#,
    );
  }
  #[test]
  fn nearest_3() {
    assert_case(
      r#"Nearest[{5, 2.5, 10, 11, 15, 8.5, 14}, 12]; Nearest[{5, 2.5, 10, 11, 15, 8.5, 14}, 12, {All, 5}]; Nearest[{Blue -> "blue", White -> "white", Red -> "red", Green -> "green"}, {Orange, Gray}]; Nearest[{{0, 1}, {1, 2}, {2, 3}} -> {a, b, c}, {1.1, 2}]"#,
      r#"{b}"#,
    );
  }
  #[test]
  fn list_q_1() {
    assert_case(r#"ListQ[{1, 2, 3}]"#, r#"True"#);
  }
  #[test]
  fn list_q_2() {
    assert_case(r#"ListQ[{1, 2, 3}]; ListQ[{{1, 2}, {3, 4}}]"#, r#"True"#);
  }
  #[test]
  fn list_q_3() {
    assert_case(
      r#"ListQ[{1, 2, 3}]; ListQ[{{1, 2}, {3, 4}}]; ListQ[x]"#,
      r#"False"#,
    );
  }
  #[test]
  fn ordered_q_1() {
    assert_case(r#"OrderedQ[{a, b}]"#, r#"True"#);
  }
  #[test]
  fn ordered_q_2() {
    assert_case(r#"OrderedQ[{a, b}]; OrderedQ[{b, a}]"#, r#"False"#);
  }
  #[test]
  fn any_true_1() {
    assert_case(r#"AnyTrue[{1, 3, 5}, EvenQ]"#, r#"False"#);
  }
  #[test]
  fn any_true_2() {
    assert_case(
      r#"AnyTrue[{1, 3, 5}, EvenQ]; AnyTrue[{1, 4, 5}, EvenQ]"#,
      r#"True"#,
    );
  }
  #[test]
  fn all_true_1() {
    assert_case(r#"AllTrue[{2, 4, 6}, EvenQ]"#, r#"True"#);
  }
  #[test]
  fn all_true_2() {
    assert_case(
      r#"AllTrue[{2, 4, 6}, EvenQ]; AllTrue[{2, 4, 7}, EvenQ]"#,
      r#"False"#,
    );
  }
  #[test]
  fn none_true_1() {
    assert_case(r#"NoneTrue[{1, 3, 5}, EvenQ]"#, r#"True"#);
  }
  #[test]
  fn none_true_2() {
    assert_case(
      r#"NoneTrue[{1, 3, 5}, EvenQ]; NoneTrue[{1, 4, 5}, EvenQ]"#,
      r#"False"#,
    );
  }
  #[test]
  fn array_q_1() {
    assert_case(r#"ArrayQ[a]"#, r#"False"#);
  }
  #[test]
  fn array_q_2() {
    assert_case(r#"ArrayQ[a]; ArrayQ[{a}]"#, r#"True"#);
  }
  #[test]
  fn array_q_3() {
    assert_case(
      r#"ArrayQ[a]; ArrayQ[{a}]; ArrayQ[{{{a}},{{b,c}}}]"#,
      r#"False"#,
    );
  }
  #[test]
  fn array_q_4() {
    assert_case(
      r#"ArrayQ[a]; ArrayQ[{a}]; ArrayQ[{{{a}},{{b,c}}}]; ArrayQ[{{a, b}, {c, d}}, 2, SymbolQ]"#,
      r#"False"#,
    );
  }
  #[test]
  fn level_q_1() {
    assert_case(r#"LevelQ[2]"#, r#"LevelQ[2]"#);
  }
  #[test]
  fn level_q_2() {
    assert_case(r#"LevelQ[2]; LevelQ[{2, 4}]"#, r#"LevelQ[{2, 4}]"#);
  }
  #[test]
  fn level_q_3() {
    assert_case(
      r#"LevelQ[2]; LevelQ[{2, 4}]; LevelQ[Infinity]"#,
      r#"LevelQ[Infinity]"#,
    );
  }
  #[test]
  fn level_q_4() {
    assert_case(
      r#"LevelQ[2]; LevelQ[{2, 4}]; LevelQ[Infinity]; LevelQ[a + b]"#,
      r#"LevelQ[a + b]"#,
    );
  }
  #[test]
  fn member_q_2() {
    assert_case(r#"MemberQ[{a, b, c}, b]"#, r#"True"#);
  }
  #[test]
  fn member_q_3() {
    assert_case(
      r#"MemberQ[{a, b, c}, b]; MemberQ[{a, b, c}, d]"#,
      r#"False"#,
    );
  }
  #[test]
  fn member_q_4() {
    assert_case(
      r#"MemberQ[{a, b, c}, b]; MemberQ[{a, b, c}, d]; MemberQ[{"a", b, f[x]}, _?NumericQ]"#,
      r#"False"#,
    );
  }
  #[test]
  fn member_q_5() {
    assert_case(
      r#"MemberQ[{a, b, c}, b]; MemberQ[{a, b, c}, d]; MemberQ[{"a", b, f[x]}, _?NumericQ]; MemberQ[_List][{{}}]"#,
      r#"True"#,
    );
  }
  // Head-constrained patterns must match operator nodes by their Wolfram
  // canonical head (Power, Times, Plus, …), not Symbol.
  #[test]
  fn member_q_power_head_pattern() {
    assert_case(r#"MemberQ[{x^2, y}, _Power]"#, r#"True"#);
  }
  #[test]
  fn member_q_operator_head_patterns() {
    assert_case(r#"MemberQ[{a - b, c}, _Plus]"#, r#"True"#);
    assert_case(r#"MemberQ[{a/b, c}, _Times]"#, r#"True"#);
    assert_case(r#"MemberQ[{-x, y}, _Times]"#, r#"True"#);
    assert_case(r#"MemberQ[{a == b, c}, _Equal]"#, r#"True"#);
  }
  #[test]
  fn member_q_power_head_pattern_level() {
    assert_case(r#"MemberQ[{x^2, y^3}, _Power, {1}]"#, r#"True"#);
  }
  // A string element has to be compared in the same form as the target:
  // the fast path compared the raw source text of the element (`"y"`)
  // against the evaluated target (`y`), so this was False.
  #[test]
  fn member_q_string_element() {
    assert_case(r#"MemberQ[{"x", "y"}, "y"]"#, r#"True"#);
    assert_case(r#"MemberQ[{"x", "y"}, "z"]"#, r#"False"#);
  }
  // `Except[c]` and `p?test` constrain a match without spelling a blank,
  // so the fast path has to recognize them as patterns rather than as
  // literal elements to compare against.
  #[test]
  fn member_q_except_and_pattern_test() {
    assert_case(r#"MemberQ[{1, 2, 3}, Except[2]]"#, r#"True"#);
    assert_case(r#"MemberQ[{2}, Except[2]]"#, r#"False"#);
    assert_case(r#"MemberQ[{1, 2, 3}, Except[2]?OddQ]"#, r#"True"#);
    assert_case(r#"MemberQ[{2, 4}, Except[2]?OddQ]"#, r#"False"#);
  }
  #[test]
  fn subset_q_1() {
    assert_case(r#"SubsetQ[{1, 2, 3}, {3, 1}]"#, r#"True"#);
  }
  #[test]
  fn subset_q_2() {
    assert_case(r#"SubsetQ[{1, 2, 3}, {3, 1}]; SubsetQ[{}, {}]"#, r#"True"#);
  }
  #[test]
  fn subset_q_3() {
    assert_case(
      r#"SubsetQ[{1, 2, 3}, {3, 1}]; SubsetQ[{}, {}]; SubsetQ[{1, 2, 3}, {}]"#,
      r#"True"#,
    );
  }
  #[test]
  fn subset_q_4() {
    assert_case(
      r#"SubsetQ[{1, 2, 3}, {3, 1}]; SubsetQ[{}, {}]; SubsetQ[{1, 2, 3}, {}]; SubsetQ[{1, 2, 3}, {1, 2, 3}]"#,
      r#"True"#,
    );
  }
  #[test]
  fn select_1() {
    assert_case(
      r#"PrimeQ[2]; PrimeQ[-3]; PrimeQ[137]; PrimeQ[2 ^ 127 - 1]; Select[Range[100], PrimeQ]"#,
      r#"{2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97}"#,
    );
  }
  #[test]
  fn prime_q() {
    assert_case(
      r#"PrimeQ[2]; PrimeQ[-3]; PrimeQ[137]; PrimeQ[2 ^ 127 - 1]; Select[Range[100], PrimeQ]; PrimeQ[Range[20]]"#,
      r#"{False, True, True, False, True, False, True, False, False, False, True, False, True, False, False, False, True, False, True, False}"#,
    );
  }
  #[test]
  fn table_10() {
    assert_case(
      r#"Table[PauliMatrix[i], {i, 1, 3}]"#,
      r#"{{{0, 1}, {1, 0}}, {{0, -I}, {I, 0}}, {{1, 0}, {0, -1}}}"#,
    );
  }
  #[test]
  fn pauli_matrix() {
    assert_case(
      r#"Table[PauliMatrix[i], {i, 1, 3}]; PauliMatrix[1] . PauliMatrix[2] == I PauliMatrix[3]"#,
      r#"True"#,
    );
  }
  #[test]
  fn character_encodings() {
    assert_case(
      r#"$CharacterEncodings[[;;9]]"#,
      r#"{"AdobeStandard", "ASCII", "CP936", "CP949", "CP950", "EUC-JP", "EUC", "IBM-850", "ISO8859-10"}"#,
    );
  }
  #[test]
  fn accumulate() {
    assert_case(r#"Accumulate[{1, 2, 3}]"#, r#"{1, 3, 6}"#);
  }
  #[test]
  fn depth_1() {
    assert_case(r#"Depth[x]"#, r#"1"#);
  }
  #[test]
  fn depth_2() {
    assert_case(r#"Depth[x]; Depth[x + y]"#, r#"2"#);
  }
  #[test]
  fn depth_3() {
    assert_case(r#"Depth[x]; Depth[x + y]; Depth[{{{{x}}}}]"#, r#"5"#);
  }
  #[test]
  fn depth_4() {
    assert_case(
      r#"Depth[x]; Depth[x + y]; Depth[{{{{x}}}}]; Depth[1 + 2 I]"#,
      r#"1"#,
    );
  }
  #[test]
  fn depth_5() {
    assert_case(
      r#"Depth[x]; Depth[x + y]; Depth[{{{{x}}}}]; Depth[1 + 2 I]; Depth[f[a, b][c]]"#,
      r#"2"#,
    );
  }
  #[test]
  fn contains_only_1() {
    assert_case(r#"ContainsOnly[{b, a, a}, {a, b, c}]"#, r#"True"#);
  }
  #[test]
  fn contains_only_2() {
    assert_case(
      r#"ContainsOnly[{b, a, a}, {a, b, c}]; ContainsOnly[{b, a, d}, {a, b, c}]"#,
      r#"False"#,
    );
  }
  #[test]
  fn contains_only_3() {
    assert_case(
      r#"ContainsOnly[{b, a, a}, {a, b, c}]; ContainsOnly[{b, a, d}, {a, b, c}]; ContainsOnly[{}, {a, b, c}]"#,
      r#"True"#,
    );
  }
  #[test]
  fn contains_only_4() {
    assert_case(
      r#"ContainsOnly[{b, a, a}, {a, b, c}]; ContainsOnly[{b, a, d}, {a, b, c}]; ContainsOnly[{}, {a, b, c}]; ContainsOnly[{a, 1.0}, {1, a, b}, {SameTest -> Equal}]"#,
      r#"True"#,
    );
  }
  #[test]
  fn catenate() {
    assert_case(r#"Catenate[{{1, 2, 3}, {4, 5}}]"#, r#"{1, 2, 3, 4, 5}"#);
  }
  #[test]
  fn catenate_associations() {
    assert_case(r#"Catenate[{<|a -> 1|>, <|b -> 2|>}]"#, r#"{1, 2}"#);
  }
  #[test]
  fn complement_1() {
    assert_case(r#"Complement[{a, b, c}, {a, c}]"#, r#"{b}"#);
  }
  #[test]
  fn complement_2() {
    assert_case(
      r#"Complement[{a, b, c}, {a, c}]; Complement[{a, b, c}, {a, c}, {b}]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn complement_3() {
    assert_case(
      r#"Complement[{a, b, c}, {a, c}]; Complement[{a, b, c}, {a, c}, {b}]; Complement[f[z, y, x, w], f[x], f[x, z]]"#,
      r#"f[w, y]"#,
    );
  }
  #[test]
  fn complement_4() {
    assert_case(
      r#"Complement[{a, b, c}, {a, c}]; Complement[{a, b, c}, {a, c}, {b}]; Complement[f[z, y, x, w], f[x], f[x, z]]; Complement[{c, b, a}]"#,
      r#"{a, b, c}"#,
    );
  }
  #[test]
  fn delete_duplicates_1() {
    assert_case(
      r#"DeleteDuplicates[{1, 7, 8, 4, 3, 4, 1, 9, 9, 2, 1}]"#,
      r#"{1, 7, 8, 4, 3, 9, 2}"#,
    );
  }
  #[test]
  fn delete_duplicates_2() {
    assert_case(
      r#"DeleteDuplicates[{1, 7, 8, 4, 3, 4, 1, 9, 9, 2, 1}]; DeleteDuplicates[{3,2,1,2,3,4}, Less]"#,
      r#"{3, 2, 1}"#,
    );
  }
  #[test]
  fn gather_1() {
    assert_case(
      r#"Gather[{1, 7, 3, 7, 2, 3, 9}]"#,
      r#"{{1}, {7, 7}, {3, 3}, {2}, {9}}"#,
    );
  }
  #[test]
  fn gather_2() {
    assert_case(
      r#"Gather[{1, 7, 3, 7, 2, 3, 9}]; Gather[{1/3, 2/6, 1/9}]"#,
      r#"{{1 / 3, 1 / 3}, {1 / 9}}"#,
    );
  }
  #[test]
  fn gather_with_test() {
    // Gather[list, test]: group via a custom equivalence test, comparing each
    // element against the representative (first element) of each group.
    assert_case(
      r#"Gather[{1, 2, 3}, Abs[#1 - #2] < 2 &]"#,
      r#"{{1, 2}, {3}}"#,
    );
    assert_case(
      r#"Gather[{1, 2, 6, 7, 8, 3}, Abs[#1 - #2] < 2 &]"#,
      r#"{{1, 2}, {6, 7}, {8}, {3}}"#,
    );
    // Equality test reproduces the plain Gather grouping.
    assert_case(
      r#"Gather[{1, 1, 2, 3, 2}, #1 == #2 &]"#,
      r#"{{1, 1}, {2, 2}, {3}}"#,
    );
    assert_case(r#"Gather[{}, #1 == #2 &]"#, r#"{}"#);
  }
  #[test]
  fn flatten_1() {
    assert_case(
      r#"Flatten[{{a, b}, {c, {d}, e}, {f, {g, h}}}]"#,
      r#"{a, b, c, d, e, f, g, h}"#,
    );
  }
  #[test]
  fn flatten_2() {
    assert_case(
      r#"Flatten[{{a, b}, {c, {d}, e}, {f, {g, h}}}]; Flatten[{{a, b}, {c, {e}, e}, {f, {g, h}}}, 1]"#,
      r#"{a, b, c, {e}, e, f, {g, h}}"#,
    );
  }
  #[test]
  fn flatten_3() {
    assert_case(
      r#"Flatten[{{a, b}, {c, {d}, e}, {f, {g, h}}}]; Flatten[{{a, b}, {c, {e}, e}, {f, {g, h}}}, 1]; Flatten[f[a, f[b, f[c, d]], e], Infinity, f]"#,
      r#"f[a, b, c, d, e]"#,
    );
  }
  #[test]
  fn flatten_4() {
    assert_case(
      r#"Flatten[{{a, b}, {c, {d}, e}, {f, {g, h}}}]; Flatten[{{a, b}, {c, {e}, e}, {f, {g, h}}}, 1]; Flatten[f[a, f[b, f[c, d]], e], Infinity, f]; Flatten[{{a, b}, {c, d}}, {{2}, {1}}]"#,
      r#"{{a, c}, {b, d}}"#,
    );
  }
  #[test]
  fn flatten_5() {
    assert_case(
      r#"Flatten[{{a, b}, {c, {d}, e}, {f, {g, h}}}]; Flatten[{{a, b}, {c, {e}, e}, {f, {g, h}}}, 1]; Flatten[f[a, f[b, f[c, d]], e], Infinity, f]; Flatten[{{a, b}, {c, d}}, {{2}, {1}}]; Flatten[{{a, b}, {c, d}}, {{1, 2}}]"#,
      r#"{a, b, c, d}"#,
    );
  }
  #[test]
  fn flatten_6() {
    assert_case(
      r#"Flatten[{{a, b}, {c, {d}, e}, {f, {g, h}}}]; Flatten[{{a, b}, {c, {e}, e}, {f, {g, h}}}, 1]; Flatten[f[a, f[b, f[c, d]], e], Infinity, f]; Flatten[{{a, b}, {c, d}}, {{2}, {1}}]; Flatten[{{a, b}, {c, d}}, {{1, 2}}]; Flatten[{{1, 2, 3}, {4}, {6, 7}, {8, 9, 10}}, {{2}, {1}}]"#,
      r#"{{1, 4, 6, 8}, {2, 7, 9}, {3, 10}}"#,
    );
  }
  #[test]
  fn gather_by_1() {
    assert_case(
      r#"GatherBy[{{1, 3}, {2, 2}, {1, 1}}, Total]"#,
      r#"{{{1, 3}, {2, 2}}, {{1, 1}}}"#,
    );
  }
  #[test]
  fn gather_by_2() {
    assert_case(
      r#"GatherBy[{{1, 3}, {2, 2}, {1, 1}}, Total]; GatherBy[{"xy", "abc", "ab"}, StringLength]"#,
      r#"{{"xy", "ab"}, {"abc"}}"#,
    );
  }
  #[test]
  fn gather_by_3() {
    assert_case(
      r#"GatherBy[{{1, 3}, {2, 2}, {1, 1}}, Total]; GatherBy[{"xy", "abc", "ab"}, StringLength]; GatherBy[{{2, 0}, {1, 5}, {1, 0}}, Last]"#,
      r#"{{{2, 0}, {1, 0}}, {{1, 5}}}"#,
    );
  }
  #[test]
  fn gather_by_4() {
    assert_case(
      r#"GatherBy[{{1, 3}, {2, 2}, {1, 1}}, Total]; GatherBy[{"xy", "abc", "ab"}, StringLength]; GatherBy[{{2, 0}, {1, 5}, {1, 0}}, Last]; GatherBy[{{1, 2}, {2, 1}, {3, 5}, {5, 1}, {2, 2, 2}}, {Total, Length}]"#,
      r#"{{{{1, 2}, {2, 1}}}, {{{3, 5}}}, {{{5, 1}}, {{2, 2, 2}}}}"#,
    );
  }
  #[test]
  fn join_1() {
    assert_case(r#"Join[{a, b}, {c, d, e}]"#, r#"{a, b, c, d, e}"#);
  }
  #[test]
  fn join_2() {
    assert_case(
      r#"Join[{a, b}, {c, d, e}]; Join[{{a, b}, {c, d}}, {{1, 2}, {3, 4}}]"#,
      r#"{{a, b}, {c, d}, {1, 2}, {3, 4}}"#,
    );
  }
  #[test]
  fn join_3() {
    assert_case(
      r#"Join[{a, b}, {c, d, e}]; Join[{{a, b}, {c, d}}, {{1, 2}, {3, 4}}]; Join[a + b, c + d, e + f]"#,
      r#"a + b + c + d + e + f"#,
    );
  }
  // Join[expr, n] — a single expression with a trailing positive-integer level
  // returns the expression unchanged (joining one thing).
  #[test]
  fn join_single_list_with_level() {
    assert_case(r#"Join[{1, 2}, 3]"#, r#"{1, 2}"#);
    assert_case(r#"Join[{1, 2}, 1]"#, r#"{1, 2}"#);
    assert_case(r#"Join[{{1}, {2}}, 2]"#, r#"{{1}, {2}}"#);
    assert_case(r#"Join[f[1, 2], 2]"#, r#"f[1, 2]"#);
  }
  #[test]
  fn join_single_atom_or_bad_level_stays_unevaluated() {
    // Atomic first argument, or a non-positive level, leaves Join unevaluated.
    assert_case(r#"Join[5, 2]"#, r#"Join[5, 2]"#);
    assert_case(r#"Join[a, 2]"#, r#"Join[a, 2]"#);
    assert_case(r#"Join[{1, 2}, 0]"#, r#"Join[{1, 2}, 0]"#);
    assert_case(r#"Join[{1, 2}, -1]"#, r#"Join[{1, 2}, -1]"#);
  }
  #[test]
  fn pad_left_1() {
    assert_case(r#"PadLeft[{1, 2, 3}, 5]"#, r#"{0, 0, 1, 2, 3}"#);
  }
  #[test]
  fn pad_left_2() {
    assert_case(
      r#"PadLeft[{1, 2, 3}, 5]; PadLeft[x[a, b, c], 5]"#,
      r#"x[0, 0, a, b, c]"#,
    );
  }
  #[test]
  fn pad_left_3() {
    assert_case(
      r#"PadLeft[{1, 2, 3}, 5]; PadLeft[x[a, b, c], 5]; PadLeft[{1, 2, 3}, 2]"#,
      r#"{2, 3}"#,
    );
  }
  #[test]
  fn pad_left_4() {
    assert_case(
      r#"PadLeft[{1, 2, 3}, 5]; PadLeft[x[a, b, c], 5]; PadLeft[{1, 2, 3}, 2]; PadLeft[{{}, {1, 2}, {1, 2, 3}}]"#,
      r#"{{0, 0, 0}, {0, 1, 2}, {1, 2, 3}}"#,
    );
  }
  #[test]
  fn pad_left_5() {
    assert_case(
      r#"PadLeft[{1, 2, 3}, 5]; PadLeft[x[a, b, c], 5]; PadLeft[{1, 2, 3}, 2]; PadLeft[{{}, {1, 2}, {1, 2, 3}}]; PadLeft[{1, 2, 3}, 10, {a, b, c}, 2]"#,
      r#"{b, c, a, b, c, 1, 2, 3, a, b}"#,
    );
  }
  #[test]
  fn pad_left_6() {
    assert_case(
      r#"PadLeft[{1, 2, 3}, 5]; PadLeft[x[a, b, c], 5]; PadLeft[{1, 2, 3}, 2]; PadLeft[{{}, {1, 2}, {1, 2, 3}}]; PadLeft[{1, 2, 3}, 10, {a, b, c}, 2]; PadLeft[{{1, 2, 3}}, {5, 2}, x, 1]"#,
      r#"{{x, x}, {x, x}, {x, x}, {3, x}, {x, x}}"#,
    );
  }
  #[test]
  fn pad_right_1() {
    assert_case(r#"PadRight[{1, 2, 3}, 5]"#, r#"{1, 2, 3, 0, 0}"#);
  }
  #[test]
  fn pad_right_2() {
    assert_case(
      r#"PadRight[{1, 2, 3}, 5]; PadRight[x[a, b, c], 5]"#,
      r#"x[a, b, c, 0, 0]"#,
    );
  }
  #[test]
  fn pad_right_3() {
    assert_case(
      r#"PadRight[{1, 2, 3}, 5]; PadRight[x[a, b, c], 5]; PadRight[{1, 2, 3}, 2]"#,
      r#"{1, 2}"#,
    );
  }
  #[test]
  fn pad_right_4() {
    assert_case(
      r#"PadRight[{1, 2, 3}, 5]; PadRight[x[a, b, c], 5]; PadRight[{1, 2, 3}, 2]; PadRight[{{}, {1, 2}, {1, 2, 3}}]"#,
      r#"{{0, 0, 0}, {1, 2, 0}, {1, 2, 3}}"#,
    );
  }
  #[test]
  fn pad_right_5() {
    assert_case(
      r#"PadRight[{1, 2, 3}, 5]; PadRight[x[a, b, c], 5]; PadRight[{1, 2, 3}, 2]; PadRight[{{}, {1, 2}, {1, 2, 3}}]; PadRight[{1, 2, 3}, 10, {a, b, c}, 2]"#,
      r#"{b, c, 1, 2, 3, a, b, c, a, b}"#,
    );
  }
  #[test]
  fn pad_right_6() {
    assert_case(
      r#"PadRight[{1, 2, 3}, 5]; PadRight[x[a, b, c], 5]; PadRight[{1, 2, 3}, 2]; PadRight[{{}, {1, 2}, {1, 2, 3}}]; PadRight[{1, 2, 3}, 10, {a, b, c}, 2]; PadRight[{{1, 2, 3}}, {5, 2}, x, 1]"#,
      r#"{{x, x}, {x, 1}, {x, x}, {x, x}, {x, x}}"#,
    );
  }
  #[test]
  fn partition_1() {
    assert_case(
      r#"Partition[{a, b, c, d, e, f}, 2]"#,
      r#"{{a, b}, {c, d}, {e, f}}"#,
    );
  }
  #[test]
  fn partition_2() {
    assert_case(
      r#"Partition[{a, b, c, d, e, f}, 2]; Partition[{a, b, c, d, e, f}, 3, 1]"#,
      r#"{{a, b, c}, {b, c, d}, {c, d, e}, {d, e, f}}"#,
    );
  }
  #[test]
  fn reverse_1() {
    assert_case(r#"Reverse[{1, 2, 3}]"#, r#"{3, 2, 1}"#);
  }
  #[test]
  fn reverse_2() {
    assert_case(
      r#"Reverse[{1, 2, 3}]; Reverse[x[a, b, c]]"#,
      r#"x[c, b, a]"#,
    );
  }
  #[test]
  fn reverse_3() {
    assert_case(
      r#"Reverse[{1, 2, 3}]; Reverse[x[a, b, c]]; Reverse[{{1, 2}, {3, 4}}, 1]"#,
      r#"{{3, 4}, {1, 2}}"#,
    );
  }
  #[test]
  fn reverse_4() {
    assert_case(
      r#"Reverse[{1, 2, 3}]; Reverse[x[a, b, c]]; Reverse[{{1, 2}, {3, 4}}, 1]; Reverse[{{1, 2}, {3, 4}}, 2]"#,
      r#"{{2, 1}, {4, 3}}"#,
    );
  }
  #[test]
  fn reverse_5() {
    assert_case(
      r#"Reverse[{1, 2, 3}]; Reverse[x[a, b, c]]; Reverse[{{1, 2}, {3, 4}}, 1]; Reverse[{{1, 2}, {3, 4}}, 2]; Reverse[{{1, 2}, {3, 4}}, {1, 2}]"#,
      r#"{{4, 3}, {2, 1}}"#,
    );
  }
  #[test]
  fn riffle_1() {
    assert_case(r#"Riffle[{a, b, c}, x]"#, r#"{a, x, b, x, c}"#);
  }
  #[test]
  fn riffle_2() {
    assert_case(
      r#"Riffle[{a, b, c}, x]; Riffle[{a, b, c}, {x, y, z}]"#,
      r#"{a, x, b, y, c, z}"#,
    );
  }
  #[test]
  fn riffle_3() {
    assert_case(
      r#"Riffle[{a, b, c}, x]; Riffle[{a, b, c}, {x, y, z}]; Riffle[{a, b, c, d, e, f}, {x, y, z}]"#,
      r#"{a, x, b, y, c, z, d, x, e, y, f}"#,
    );
  }
  #[test]
  fn rotate_left_1() {
    assert_case(r#"RotateLeft[{1, 2, 3}]"#, r#"{2, 3, 1}"#);
  }
  #[test]
  fn rotate_left_2() {
    assert_case(
      r#"RotateLeft[{1, 2, 3}]; RotateLeft[Range[10], 3]"#,
      r#"{4, 5, 6, 7, 8, 9, 10, 1, 2, 3}"#,
    );
  }
  #[test]
  fn rotate_left_3() {
    assert_case(
      r#"RotateLeft[{1, 2, 3}]; RotateLeft[Range[10], 3]; RotateLeft[x[a, b, c], 2]"#,
      r#"x[c, a, b]"#,
    );
  }
  #[test]
  fn rotate_left_4() {
    assert_case(
      r#"RotateLeft[{1, 2, 3}]; RotateLeft[Range[10], 3]; RotateLeft[x[a, b, c], 2]; RotateLeft[{{a, b, c}, {d, e, f}, {g, h, i}}, {1, 2}]"#,
      r#"{{f, d, e}, {i, g, h}, {c, a, b}}"#,
    );
  }
  #[test]
  fn rotate_right_1() {
    assert_case(r#"RotateRight[{1, 2, 3}]"#, r#"{3, 1, 2}"#);
  }
  #[test]
  fn rotate_right_2() {
    assert_case(
      r#"RotateRight[{1, 2, 3}]; RotateRight[Range[10], 3]"#,
      r#"{8, 9, 10, 1, 2, 3, 4, 5, 6, 7}"#,
    );
  }
  #[test]
  fn rotate_right_3() {
    assert_case(
      r#"RotateRight[{1, 2, 3}]; RotateRight[Range[10], 3]; RotateRight[x[a, b, c], 2]"#,
      r#"x[b, c, a]"#,
    );
  }
  #[test]
  fn rotate_right_4() {
    assert_case(
      r#"RotateRight[{1, 2, 3}]; RotateRight[Range[10], 3]; RotateRight[x[a, b, c], 2]; RotateRight[{{a, b, c}, {d, e, f}, {g, h, i}}, {1, 2}]"#,
      r#"{{h, i, g}, {b, c, a}, {e, f, d}}"#,
    );
  }
  #[test]
  fn split_1() {
    assert_case(
      r#"Split[{x, x, x, y, x, y, y, z}]"#,
      r#"{{x, x, x}, {y}, {x}, {y, y}, {z}}"#,
    );
  }
  #[test]
  fn split_2() {
    assert_case(
      r#"Split[{x, x, x, y, x, y, y, z}]; Split[{1, 5, 6, 3, 6, 1, 6, 3, 4, 5, 4}, Less]"#,
      r#"{{1, 5, 6}, {3, 6}, {1, 6}, {3, 4, 5}, {4}}"#,
    );
  }
  #[test]
  fn split_3() {
    assert_case(
      r#"Split[{x, x, x, y, x, y, y, z}]; Split[{1, 5, 6, 3, 6, 1, 6, 3, 4, 5, 4}, Less]; Split[{1, 5, 6, 3, 6, 1, 6, 3, 4, 5, 4}, Greater]"#,
      r#"{{1}, {5}, {6, 3}, {6, 1}, {6, 3}, {4}, {5, 4}}"#,
    );
  }
  #[test]
  fn split_4() {
    assert_case(
      r#"Split[{x, x, x, y, x, y, y, z}]; Split[{1, 5, 6, 3, 6, 1, 6, 3, 4, 5, 4}, Less]; Split[{1, 5, 6, 3, 6, 1, 6, 3, 4, 5, 4}, Greater]; Split[{x -> a, x -> y, 2 -> a, z -> c, z -> a}, First[#1] === First[#2] &]"#,
      r#"{{x -> a, x -> y}, {2 -> a}, {z -> c, z -> a}}"#,
    );
  }
  #[test]
  fn split_by_1() {
    assert_case(
      r#"SplitBy[Range[1, 3, 1/3], Round]"#,
      r#"{{1, 4 / 3}, {5 / 3, 2, 7 / 3}, {8 / 3, 3}}"#,
    );
  }
  #[test]
  fn split_by_2() {
    assert_case(
      r#"SplitBy[Range[1, 3, 1/3], Round]; SplitBy[{1, 2, 1, 1.2}, {Round, Identity}]"#,
      r#"{{{1}}, {{2}}, {{1}, {1.2}}}"#,
    );
  }
  #[test]
  fn union_1() {
    assert_case(r#"Union[{a, b, c}, {c, d, e}]"#, r#"{a, b, c, d, e}"#);
  }
  #[test]
  fn union_2() {
    assert_case(
      r#"Union[{a, b, c}, {c, d, e}]; Union[{a -> b}, {c -> d}]"#,
      r#"{a -> b, c -> d}"#,
    );
  }
  #[test]
  fn union_3() {
    assert_case(
      r#"Union[{a, b, c}, {c, d, e}]; Union[{a -> b}, {c -> d}]; Union[{c, b, a}]"#,
      r#"{a, b, c}"#,
    );
  }
  #[test]
  fn union_4() {
    assert_case(
      r#"Union[{a, b, c}, {c, d, e}]; Union[{a -> b}, {c -> d}]; Union[{c, b, a}]; Union[{5, 1, 3, 7, 1, 8, 3}]"#,
      r#"{1, 3, 5, 7, 8}"#,
    );
  }
  #[test]
  fn union_5() {
    assert_case(
      r#"Union[{a, b, c}, {c, d, e}]; Union[{a -> b}, {c -> d}]; Union[{c, b, a}]; Union[{5, 1, 3, 7, 1, 8, 3}]; Union[{{a, 1}, {b, 2}}, {{c, 1}, {d, 3}}, SameTest->(SameQ[Last[#1],Last[#2]]&)]"#,
      r#"{{a, 1}, {b, 2}, {d, 3}}"#,
    );
  }
  #[test]
  fn union_6() {
    assert_case(
      r#"Union[{a, b, c}, {c, d, e}]; Union[{a -> b}, {c -> d}]; Union[{c, b, a}]; Union[{5, 1, 3, 7, 1, 8, 3}]; Union[{{a, 1}, {b, 2}}, {{c, 1}, {d, 3}}, SameTest->(SameQ[Last[#1],Last[#2]]&)]; Union[{1, 2, 3}, {2, 3, 4}, SameTest->Less]"#,
      r#"{1, 2, 2, 3, 3, 4}"#,
    );
  }
  #[test]
  fn intersection_1() {
    assert_case(
      r#"Intersection[{1000, 100, 10, 1}, {1, 5, 10, 15}]"#,
      r#"{1, 10}"#,
    );
  }
  #[test]
  fn intersection_2() {
    assert_case(
      r#"Intersection[{1000, 100, 10, 1}, {1, 5, 10, 15}]; Intersection[{{a, b}, {x, y}}, {{x, x}, {x, y}, {x, z}}]"#,
      r#"{{x, y}}"#,
    );
  }
  #[test]
  fn intersection_3() {
    assert_case(
      r#"Intersection[{1000, 100, 10, 1}, {1, 5, 10, 15}]; Intersection[{{a, b}, {x, y}}, {{x, x}, {x, y}, {x, z}}]; Intersection[{c, b, a}]"#,
      r#"{a, b, c}"#,
    );
  }
  #[test]
  fn intersection_4() {
    assert_case(
      r#"Intersection[{1000, 100, 10, 1}, {1, 5, 10, 15}]; Intersection[{{a, b}, {x, y}}, {{x, x}, {x, y}, {x, z}}]; Intersection[{c, b, a}]; Intersection[{1, 2, 3}, {2, 3, 4}, SameTest->Less]"#,
      r#"{3}"#,
    );
  }
  #[test]
  fn array_2() {
    assert_case(r#"Array[f, 4]"#, r#"{f[1], f[2], f[3], f[4]}"#);
  }
  #[test]
  fn array_3() {
    assert_case(
      r#"Array[f, 4]; Array[f, {2, 3}]"#,
      r#"{{f[1, 1], f[1, 2], f[1, 3]}, {f[2, 1], f[2, 2], f[2, 3]}}"#,
    );
  }
  #[test]
  fn array_4() {
    assert_case(
      r#"Array[f, 4]; Array[f, {2, 3}]; Array[f, {2, 3}, 3]"#,
      r#"{{f[3, 3], f[3, 4], f[3, 5]}, {f[4, 3], f[4, 4], f[4, 5]}}"#,
    );
  }
  #[test]
  fn array_5() {
    assert_case(
      r#"Array[f, 4]; Array[f, {2, 3}]; Array[f, {2, 3}, 3]; Array[f, {2, 3}, {4, 6}]"#,
      r#"{{f[4, 6], f[4, 7], f[4, 8]}, {f[5, 6], f[5, 7], f[5, 8]}}"#,
    );
  }
  #[test]
  fn array_6() {
    assert_case(
      r#"Array[f, 4]; Array[f, {2, 3}]; Array[f, {2, 3}, 3]; Array[f, {2, 3}, {4, 6}]; Array[f, {2, 3}, 1, Plus]"#,
      r#"f[1, 1] + f[1, 2] + f[1, 3] + f[2, 1] + f[2, 2] + f[2, 3]"#,
    );
  }
  #[test]
  fn constant_array_1() {
    assert_case(r#"ConstantArray[a, 3]"#, r#"{a, a, a}"#);
  }
  #[test]
  fn constant_array_2() {
    assert_case(
      r#"ConstantArray[a, 3]; ConstantArray[a, {2, 3}]"#,
      r#"{{a, a, a}, {a, a, a}}"#,
    );
  }
  #[test]
  fn range_1() {
    assert_case(r#"Range[5]"#, r#"{1, 2, 3, 4, 5}"#);
  }
  #[test]
  fn range_2() {
    assert_case(r#"Range[5]; Range[-3, 2]"#, r#"{-3, -2, -1, 0, 1, 2}"#);
  }
  #[test]
  fn range_3() {
    assert_case(r#"Range[5]; Range[-3, 2]; Range[5, 1, -2]"#, r#"{5, 3, 1}"#);
  }
  #[test]
  fn range_4() {
    assert_case(
      r#"Range[5]; Range[-3, 2]; Range[5, 1, -2]; Range[1.0, 2.3]"#,
      r#"{1., 2.}"#,
    );
  }
  #[test]
  fn range_5() {
    assert_case(
      r#"Range[5]; Range[-3, 2]; Range[5, 1, -2]; Range[1.0, 2.3]; Range[0, 2, 1/3]"#,
      r#"{0, 1 / 3, 2 / 3, 1, 4 / 3, 5 / 3, 2}"#,
    );
  }
  #[test]
  fn range_6() {
    assert_case(
      r#"Range[5]; Range[-3, 2]; Range[5, 1, -2]; Range[1.0, 2.3]; Range[0, 2, 1/3]; Range[1.0, 2.3, .5]"#,
      r#"{1., 1.5, 2.}"#,
    );
  }
  #[test]
  fn permutations_1() {
    assert_case(
      r#"Permutations[{y, 1, x}]"#,
      r#"{{y, 1, x}, {y, x, 1}, {1, y, x}, {1, x, y}, {x, y, 1}, {x, 1, y}}"#,
    );
  }
  #[test]
  fn permutations_2() {
    assert_case(
      r#"Permutations[{y, 1, x}]; Permutations[{a, b, b}]"#,
      r#"{{a, b, b}, {b, a, b}, {b, b, a}}"#,
    );
  }
  #[test]
  fn permutations_3() {
    assert_case(
      r#"Permutations[{y, 1, x}]; Permutations[{a, b, b}]; Permutations[{1, 2, 3}, 2]"#,
      r#"{{}, {1}, {2}, {3}, {1, 2}, {1, 3}, {2, 1}, {2, 3}, {3, 1}, {3, 2}}"#,
    );
  }
  #[test]
  fn permutations_4() {
    assert_case(
      r#"Permutations[{y, 1, x}]; Permutations[{a, b, b}]; Permutations[{1, 2, 3}, 2]; Permutations[{1, 2, 3}, {2}]"#,
      r#"{{1, 2}, {1, 3}, {2, 1}, {2, 3}, {3, 1}, {3, 2}}"#,
    );
  }
  #[test]
  fn table_11() {
    assert_case(r#"Table[x, 3]"#, r#"{x, x, x}"#);
  }
  #[test]
  fn table_12() {
    assert_case(
      r#"Table[x, 3]; n = 0; Table[n = n + 1, {5}]"#,
      r#"{1, 2, 3, 4, 5}"#,
    );
  }
  #[test]
  fn tuples_1() {
    assert_case(
      r#"Tuples[{a, b, c}, 2]"#,
      r#"{{a, a}, {a, b}, {a, c}, {b, a}, {b, b}, {b, c}, {c, a}, {c, b}, {c, c}}"#,
    );
  }
  #[test]
  fn tuples_2() {
    assert_case(r#"Tuples[{a, b, c}, 2]; Tuples[{}, 2]"#, r#"{}"#);
  }
  #[test]
  fn tuples_3() {
    assert_case(
      r#"Tuples[{a, b, c}, 2]; Tuples[{}, 2]; Tuples[{a, b, c}, 0]"#,
      r#"{{}}"#,
    );
  }
  #[test]
  fn tuples_4() {
    assert_case(
      r#"Tuples[{a, b, c}, 2]; Tuples[{}, 2]; Tuples[{a, b, c}, 0]; Tuples[{{a, b}, {1, 2, 3}}]"#,
      r#"{{a, 1}, {a, 2}, {a, 3}, {b, 1}, {b, 2}, {b, 3}}"#,
    );
  }
  #[test]
  fn tuples_5() {
    assert_case(
      r#"Tuples[{a, b, c}, 2]; Tuples[{}, 2]; Tuples[{a, b, c}, 0]; Tuples[{{a, b}, {1, 2, 3}}]; Tuples[f[a, b, c], 2]"#,
      r#"{f[a, a], f[a, b], f[a, c], f[b, a], f[b, b], f[b, c], f[c, a], f[c, b], f[c, c]}"#,
    );
  }
  #[test]
  fn tuples_6() {
    assert_case(
      r#"Tuples[{a, b, c}, 2]; Tuples[{}, 2]; Tuples[{a, b, c}, 0]; Tuples[{{a, b}, {1, 2, 3}}]; Tuples[f[a, b, c], 2]; Tuples[{f[a, b], g[c, d]}]"#,
      r#"{{a, c}, {a, d}, {b, c}, {b, d}}"#,
    );
  }
  #[test]
  fn append_1() {
    assert_case(r#"Append[{1, 2, 3}, 4]"#, r#"{1, 2, 3, 4}"#);
  }
  #[test]
  fn append_2() {
    assert_case(
      r#"Append[{1, 2, 3}, 4]; Append[f[a, b], c]"#,
      r#"f[a, b, c]"#,
    );
  }
  #[test]
  fn append_3() {
    assert_case(
      r#"Append[{1, 2, 3}, 4]; Append[f[a, b], c]; Append[{a, b}, {c, d}]"#,
      r#"{a, b, {c, d}}"#,
    );
  }
  #[test]
  fn delete_1() {
    assert_case(r#"Delete[{a, b, c, d}, 3]"#, r#"{a, b, d}"#);
  }
  #[test]
  fn delete_2() {
    assert_case(
      r#"Delete[{a, b, c, d}, 3]; Delete[{a, b, c, d}, -2]"#,
      r#"{a, b, d}"#,
    );
  }
  #[test]
  fn delete_3() {
    assert_case(
      r#"Delete[{a, b, c, d}, 3]; Delete[{a, b, c, d}, -2]; Delete[{a, b, c, d}, {{1}, {3}}]"#,
      r#"{b, d}"#,
    );
  }
  #[test]
  fn delete_4() {
    assert_case(
      r#"Delete[{a, b, c, d}, 3]; Delete[{a, b, c, d}, -2]; Delete[{a, b, c, d}, {{1}, {3}}]; Delete[{{a, b}, {c, d}}, {2, 1}]"#,
      r#"{{a, b}, {d}}"#,
    );
  }
  #[test]
  fn delete_5() {
    assert_case(
      r#"Delete[{a, b, c, d}, 3]; Delete[{a, b, c, d}, -2]; Delete[{a, b, c, d}, {{1}, {3}}]; Delete[{{a, b}, {c, d}}, {2, 1}]; Delete[{a, b, c}, 0]; Delete[f[a, b, c, d], 3]"#,
      r#"f[a, b, d]"#,
    );
  }
  #[test]
  fn delete_6() {
    assert_case(
      r#"Delete[{a, b, c, d}, 3]; Delete[{a, b, c, d}, -2]; Delete[{a, b, c, d}, {{1}, {3}}]; Delete[{{a, b}, {c, d}}, {2, 1}]; Delete[{a, b, c}, 0]; Delete[f[a, b, c, d], 3]; Delete[f[a, b, u + v, c], {3, 0}]"#,
      r#"f[a, b, u, v, c]"#,
    );
  }
  #[test]
  fn delete_7() {
    assert_case(
      r#"Delete[{a, b, c, d}, 3]; Delete[{a, b, c, d}, -2]; Delete[{a, b, c, d}, {{1}, {3}}]; Delete[{{a, b}, {c, d}}, {2, 1}]; Delete[{a, b, c}, 0]; Delete[f[a, b, c, d], 3]; Delete[f[a, b, u + v, c], {3, 0}]; Delete[{a, b, c}, 0]; Delete[{a, b, c, d}]"#,
      r#"Delete[{a, b, c, d}]"#,
    );
  }
  #[test]
  fn drop_1() {
    assert_case(r#"Drop[{a, b, c, d}, 3]"#, r#"{d}"#);
  }
  #[test]
  fn drop_2() {
    assert_case(
      r#"Drop[{a, b, c, d}, 3]; Drop[{a, b, c, d}, -2]"#,
      r#"{a, b}"#,
    );
  }
  #[test]
  fn drop_3() {
    assert_case(
      r#"Drop[{a, b, c, d}, 3]; Drop[{a, b, c, d}, -2]; Drop[{a, b, c, d, e}, {2, -2}]"#,
      r#"{a, e}"#,
    );
  }
  #[test]
  fn set_1() {
    assert_case(
      r#"Drop[{a, b, c, d}, 3]; Drop[{a, b, c, d}, -2]; Drop[{a, b, c, d, e}, {2, -2}]; A = Table[i*10 + j, {i, 4}, {j, 4}]"#,
      r#"{{11, 12, 13, 14}, {21, 22, 23, 24}, {31, 32, 33, 34}, {41, 42, 43, 44}}"#,
    );
  }
  #[test]
  fn drop_4() {
    assert_case(
      r#"Drop[{a, b, c, d}, 3]; Drop[{a, b, c, d}, -2]; Drop[{a, b, c, d, e}, {2, -2}]; A = Table[i*10 + j, {i, 4}, {j, 4}]; Drop[A, {2, 3}, {2, 3}]"#,
      r#"{{11, 14}, {41, 44}}"#,
    );
  }
  #[test]
  fn drop_5() {
    assert_case(
      r#"Drop[{a, b, c, d}, 3]; Drop[{a, b, c, d}, -2]; Drop[{a, b, c, d, e}, {2, -2}]; A = Table[i*10 + j, {i, 4}, {j, 4}]; Drop[A, {2, 3}, {2, 3}]; Drop[{a, b, c, d}, 0]"#,
      r#"{a, b, c, d}"#,
    );
  }
  #[test]
  fn drop_6() {
    assert_case(
      r#"Drop[{a, b, c, d}, 3]; Drop[{a, b, c, d}, -2]; Drop[{a, b, c, d, e}, {2, -2}]; A = Table[i*10 + j, {i, 4}, {j, 4}]; Drop[A, {2, 3}, {2, 3}]; Drop[{a, b, c, d}, 0]; Drop[{}, 0]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn first_1() {
    assert_case(r#"First[{a, b, c}]"#, r#"a"#);
  }
  #[test]
  fn first_2() {
    assert_case(r#"First[{a, b, c}]; First[a + b + c]"#, r#"a"#);
  }
  #[test]
  fn insert_1() {
    assert_case(r#"Insert[{a,b,c,d,e}, x, 3]"#, r#"{a, b, x, c, d, e}"#);
  }
  #[test]
  fn insert_2() {
    assert_case(
      r#"Insert[{a,b,c,d,e}, x, 3]; Insert[{a,b,c,d,e}, x, -2]"#,
      r#"{a, b, c, d, x, e}"#,
    );
  }
  #[test]
  fn last_1() {
    assert_case(r#"Last[{a, b, c}]"#, r#"c"#);
  }
  #[test]
  fn last_2() {
    assert_case(r#"Last[{a, b, c}]; Last[a + b + c]"#, r#"c"#);
  }
  #[test]
  fn length_1() {
    assert_case(r#"Length[{1, 2, 3}]"#, r#"3"#);
  }
  #[test]
  fn length_2() {
    assert_case(r#"Length[{1, 2, 3}]; Length[Exp[x]]"#, r#"2"#);
  }
  #[test]
  fn most_1() {
    assert_case(r#"Most[{a, b, c}]"#, r#"{a, b}"#);
  }
  #[test]
  fn most_2() {
    assert_case(r#"Most[{a, b, c}]; Most[a + b + c]"#, r#"a + b"#);
  }
  #[test]
  fn pick_1() {
    assert_case(r#"Pick[{a, b, c}, {False, True, False}]"#, r#"{b}"#);
  }
  #[test]
  fn pick_2() {
    assert_case(
      r#"Pick[{a, b, c}, {False, True, False}]; Pick[f[g[1, 2], h[3, 4]], {{True, False}, {False, True}}]"#,
      r#"f[g[1], h[4]]"#,
    );
  }
  #[test]
  fn pick_3() {
    assert_case(
      r#"Pick[{a, b, c}, {False, True, False}]; Pick[f[g[1, 2], h[3, 4]], {{True, False}, {False, True}}]; Pick[{a, b, c, d, e}, {1, 2, 3.5, 4, 5.5}, _Integer]"#,
      r#"{a, b, d}"#,
    );
  }
  #[test]
  fn prepend_1() {
    assert_case(r#"Prepend[{2, 3, 4}, 1]"#, r#"{1, 2, 3, 4}"#);
  }
  #[test]
  fn prepend_2() {
    assert_case(
      r#"Prepend[{2, 3, 4}, 1]; Prepend[f[b, c], a]"#,
      r#"f[a, b, c]"#,
    );
  }
  #[test]
  fn prepend_3() {
    assert_case(
      r#"Prepend[{2, 3, 4}, 1]; Prepend[f[b, c], a]; Prepend[{c, d}, {a, b}]"#,
      r#"{{a, b}, c, d}"#,
    );
  }
  #[test]
  fn replace_part_1() {
    assert_case(r#"ReplacePart[{a, b, c}, 1 -> t]"#, r#"{t, b, c}"#);
  }
  #[test]
  fn replace_part_2() {
    assert_case(
      r#"ReplacePart[{a, b, c}, 1 -> t]; ReplacePart[{{a, b}, {c, d}}, {2, 1} -> t]"#,
      r#"{{a, b}, {t, d}}"#,
    );
  }
  #[test]
  fn replace_part_3() {
    assert_case(
      r#"ReplacePart[{a, b, c}, 1 -> t]; ReplacePart[{{a, b}, {c, d}}, {2, 1} -> t]; ReplacePart[{{a, b}, {c, d}}, {{2, 1} -> t, {1, 1} -> t}]"#,
      r#"{{t, b}, {t, d}}"#,
    );
  }
  #[test]
  fn replace_part_4() {
    assert_case(
      r#"ReplacePart[{a, b, c}, 1 -> t]; ReplacePart[{{a, b}, {c, d}}, {2, 1} -> t]; ReplacePart[{{a, b}, {c, d}}, {{2, 1} -> t, {1, 1} -> t}]; ReplacePart[{a, b, c}, {{1}, {2}} -> t]"#,
      r#"{t, t, c}"#,
    );
  }
  #[test]
  fn replace_part_5() {
    assert_case(
      r#"ReplacePart[{a, b, c}, 1 -> t]; ReplacePart[{{a, b}, {c, d}}, {2, 1} -> t]; ReplacePart[{{a, b}, {c, d}}, {{2, 1} -> t, {1, 1} -> t}]; ReplacePart[{a, b, c}, {{1}, {2}} -> t]; n = 1; ReplacePart[{a, b, c, d}, {{1}, {3}} :> n++]"#,
      r#"{1, b, 2, d}"#,
    );
  }
  #[test]
  fn replace_part_6() {
    assert_case(
      r#"ReplacePart[{a, b, c}, 1 -> t]; ReplacePart[{{a, b}, {c, d}}, {2, 1} -> t]; ReplacePart[{{a, b}, {c, d}}, {{2, 1} -> t, {1, 1} -> t}]; ReplacePart[{a, b, c}, {{1}, {2}} -> t]; n = 1; ReplacePart[{a, b, c, d}, {{1}, {3}} :> n++]; ReplacePart[{a, b, c}, 4 -> t]"#,
      r#"{a, b, c}"#,
    );
  }
  #[test]
  fn replace_part_7() {
    assert_case(
      r#"ReplacePart[{a, b, c}, 1 -> t]; ReplacePart[{{a, b}, {c, d}}, {2, 1} -> t]; ReplacePart[{{a, b}, {c, d}}, {{2, 1} -> t, {1, 1} -> t}]; ReplacePart[{a, b, c}, {{1}, {2}} -> t]; n = 1; ReplacePart[{a, b, c, d}, {{1}, {3}} :> n++]; ReplacePart[{a, b, c}, 4 -> t]; ReplacePart[{a, b, c}, 0 -> Times]"#,
      r#"a*b*c"#,
    );
  }
  #[test]
  fn replace_part_8() {
    assert_case(
      r#"ReplacePart[{a, b, c}, 1 -> t]; ReplacePart[{{a, b}, {c, d}}, {2, 1} -> t]; ReplacePart[{{a, b}, {c, d}}, {{2, 1} -> t, {1, 1} -> t}]; ReplacePart[{a, b, c}, {{1}, {2}} -> t]; n = 1; ReplacePart[{a, b, c, d}, {{1}, {3}} :> n++]; ReplacePart[{a, b, c}, 4 -> t]; ReplacePart[{a, b, c}, 0 -> Times]; ReplacePart[{a, b, c}, -1 -> t]"#,
      r#"{a, b, t}"#,
    );
  }
  #[test]
  fn rest_1() {
    assert_case(r#"Rest[{a, b, c}]"#, r#"{b, c}"#);
  }
  #[test]
  fn rest_2() {
    assert_case(r#"Rest[{a, b, c}]; Rest[a + b + c]"#, r#"b + c"#);
  }
  #[test]
  fn select_2() {
    assert_case(r#"Select[Range[10], EvenQ]"#, r#"{2, 4, 6, 8, 10}"#);
  }
  #[test]
  fn select_3() {
    assert_case(
      r#"Select[Range[10], EvenQ]; Select[{-3, 0, 10, 3, a}, #>0&]"#,
      r#"{10, 3}"#,
    );
  }
  #[test]
  fn select_4() {
    assert_case(
      r#"Select[Range[10], EvenQ]; Select[{-3, 0, 10, 3, a}, #>0&]; Select[{-3, 0, 10, 3, a}, #>0&, 1]"#,
      r#"{10}"#,
    );
  }
  #[test]
  fn select_5() {
    assert_case(
      r#"Select[Range[10], EvenQ]; Select[{-3, 0, 10, 3, a}, #>0&]; Select[{-3, 0, 10, 3, a}, #>0&, 1]; Select[f[a, 2, 3], NumberQ]"#,
      r#"f[2, 3]"#,
    );
  }
  #[test]
  fn take_2() {
    assert_case(r#"Take[{a, b, c, d}, 3]"#, r#"{a, b, c}"#);
  }
  #[test]
  fn take_3() {
    assert_case(
      r#"Take[{a, b, c, d}, 3]; Take[{a, b, c, d}, -2]"#,
      r#"{c, d}"#,
    );
  }
  #[test]
  fn take_4() {
    assert_case(
      r#"Take[{a, b, c, d}, 3]; Take[{a, b, c, d}, -2]; Take[{a, b, c, d, e}, {2, -2}]"#,
      r#"{b, c, d}"#,
    );
  }
  #[test]
  fn take_5() {
    assert_case(
      r#"Take[{a, b, c, d}, 3]; Take[{a, b, c, d}, -2]; Take[{a, b, c, d, e}, {2, -2}]; A = {{a, b, c}, {d, e, f}}; Take[A, 2, 2]"#,
      r#"{{a, b}, {d, e}}"#,
    );
  }
  #[test]
  fn take_6() {
    assert_case(
      r#"Take[{a, b, c, d}, 3]; Take[{a, b, c, d}, -2]; Take[{a, b, c, d, e}, {2, -2}]; A = {{a, b, c}, {d, e, f}}; Take[A, 2, 2]; Take[A, All, {2}]"#,
      r#"{{b}, {e}}"#,
    );
  }
  #[test]
  fn take_7() {
    assert_case(
      r#"Take[{a, b, c, d}, 3]; Take[{a, b, c, d}, -2]; Take[{a, b, c, d, e}, {2, -2}]; A = {{a, b, c}, {d, e, f}}; Take[A, 2, 2]; Take[A, All, {2}]; Take[{a, b, c, d}, 0]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn table_13() {
    assert_case(
      r#"Pochhammer[1, 3]; Pochhammer[1, 3] == Pochhammer[2, 2]; Table[Pochhammer[0, n], {n, 0, -4, -1}]"#,
      r#"{1, -1, 1 / 2, -1 / 6, 1 / 24}"#,
    );
  }
  #[test]
  fn pochhammer_1() {
    assert_case(
      r#"Pochhammer[1, 3]; Pochhammer[1, 3] == Pochhammer[2, 2]; Table[Pochhammer[0, n], {n, 0, -4, -1}]; Pochhammer[1, 3.001]"#,
      r#"6.007542293946958"#,
    );
  }
  #[test]
  fn pochhammer_2() {
    assert_case(
      r#"Pochhammer[1, 3]; Pochhammer[1, 3] == Pochhammer[2, 2]; Table[Pochhammer[0, n], {n, 0, -4, -1}]; Pochhammer[1, 3.001]; Pochhammer[1, 3.001] == Pochhammer[2, 2.001]"#,
      r#"True"#,
    );
  }
  #[test]
  fn pochhammer_3() {
    assert_case(
      r#"Pochhammer[1, 3]; Pochhammer[1, 3] == Pochhammer[2, 2]; Table[Pochhammer[0, n], {n, 0, -4, -1}]; Pochhammer[1, 3.001]; Pochhammer[1, 3.001] == Pochhammer[2, 2.001]; Pochhammer[1.001, 3] == 1.001 2.001 3.001"#,
      r#"True"#,
    );
  }
  #[test]
  fn table_14() {
    assert_case(
      r#"Table[CatalanNumber[n], {n, 1, 5}]"#,
      r#"{1, 2, 5, 14, 42}"#,
    );
  }
  #[test]
  fn table_15() {
    assert_case(r#"Table[EulerE[k], {k, 1, 9, 2}]"#, r#"{0, 0, 0, 0, 0}"#);
  }
  #[test]
  fn table_16() {
    assert_case(
      r#"Table[EulerE[k], {k, 1, 9, 2}]; Table[EulerE[k], {k, 0, 8, 2}]"#,
      r#"{1, -1, 5, -61, 1385}"#,
    );
  }
  #[test]
  fn euler_e() {
    assert_case(
      r#"Table[EulerE[k], {k, 1, 9, 2}]; Table[EulerE[k], {k, 0, 8, 2}]; EulerE[5, z]"#,
      r#"-1/2 + (5*z^2)/2 - (5*z^4)/2 + z^5"#,
    );
  }
  #[test]
  fn table_17() {
    assert_case(r#"Table[LucasL[n], {n, 1, 5}]"#, r#"{1, 3, 4, 7, 11}"#);
  }
  #[test]
  fn table_18() {
    assert_case(
      r#"Table[PolygonalNumber[n], {n, 10}]"#,
      r#"{1, 3, 6, 10, 15, 21, 28, 36, 45, 55}"#,
    );
  }
  #[test]
  fn table_19() {
    assert_case(
      r#"Table[PolygonalNumber[n], {n, 10}]; Table[PolygonalNumber[n-1] + PolygonalNumber[n], {n, 10}]"#,
      r#"{1, 4, 9, 16, 25, 36, 49, 64, 81, 100}"#,
    );
  }
  #[test]
  fn table_20() {
    assert_case(
      r#"Table[PolygonalNumber[n], {n, 10}]; Table[PolygonalNumber[n-1] + PolygonalNumber[n], {n, 10}]; Table[PolygonalNumber[r, 10], {r, 3, 8}]"#,
      r#"{55, 100, 145, 190, 235, 280}"#,
    );
  }
  #[test]
  fn subsets_1() {
    assert_case(
      r#"Subsets[{a, b, c}]"#,
      r#"{{}, {a}, {b}, {c}, {a, b}, {a, c}, {b, c}, {a, b, c}}"#,
    );
  }
  #[test]
  fn subsets_2() {
    assert_case(
      r#"Subsets[{a, b, c}]; Subsets[{a, b, c, d}, 2]"#,
      r#"{{}, {a}, {b}, {c}, {d}, {a, b}, {a, c}, {a, d}, {b, c}, {b, d}, {c, d}}"#,
    );
  }
  #[test]
  fn subsets_3() {
    assert_case(
      r#"Subsets[{a, b, c}]; Subsets[{a, b, c, d}, 2]; Subsets[{a, b, c, d}, {2}]"#,
      r#"{{a, b}, {a, c}, {a, d}, {b, c}, {b, d}, {c, d}}"#,
    );
  }
  #[test]
  fn subsets_4() {
    assert_case(
      r#"Subsets[{a, b, c}]; Subsets[{a, b, c, d}, 2]; Subsets[{a, b, c, d}, {2}]; Subsets[{a, b, c, d, e}, {3}, 5]"#,
      r#"{{a, b, c}, {a, b, d}, {a, b, e}, {a, c, d}, {a, c, e}}"#,
    );
  }
  #[test]
  fn subsets_5() {
    assert_case(
      r#"Subsets[{a, b, c}]; Subsets[{a, b, c, d}, 2]; Subsets[{a, b, c, d}, {2}]; Subsets[{a, b, c, d, e}, {3}, 5]; Subsets[{a, b, c, d}, {0, 4, 2}]"#,
      r#"{{}, {a, b}, {a, c}, {a, d}, {b, c}, {b, d}, {c, d}, {a, b, c, d}}"#,
    );
  }
  #[test]
  fn subsets_6() {
    assert_case(
      r#"Subsets[{a, b, c}]; Subsets[{a, b, c, d}, 2]; Subsets[{a, b, c, d}, {2}]; Subsets[{a, b, c, d, e}, {3}, 5]; Subsets[{a, b, c, d}, {0, 4, 2}]; Subsets[Range[5], All, {25}]"#,
      r#"{{2, 4, 5}}"#,
    );
  }
  #[test]
  fn subsets_7() {
    assert_case(
      r#"Subsets[{a, b, c}]; Subsets[{a, b, c, d}, 2]; Subsets[{a, b, c, d}, {2}]; Subsets[{a, b, c, d, e}, {3}, 5]; Subsets[{a, b, c, d}, {0, 4, 2}]; Subsets[Range[5], All, {25}]; Subsets[{a, b, c, d}, All, {15, 1, -2}]"#,
      r#"{{b, c, d}, {a, b, d}, {c, d}, {b, c}, {a, c}, {d}, {b}, {}}"#,
    );
  }
  #[test]
  fn table_21() {
    assert_case(
      r#"BernoulliB[42]; Table[BernoulliB[k], {k, 0, 5}]"#,
      r#"{1, -1/2, 1/6, 0, -1/30, 0}"#,
    );
  }
  #[test]
  fn table_22() {
    assert_case(
      r#"BernoulliB[42]; Table[BernoulliB[k], {k, 0, 5}]; Table[BernoulliB[k, z], {k, 0, 3}]"#,
      r#"{1, -1/2 + z, 1/6 - z + z^2, z/2 - (3*z^2)/2 + z^3}"#,
    );
  }
  #[test]
  fn table_23() {
    assert_case(
      r#"Table[HarmonicNumber[n], {n, 8}]"#,
      r#"{1, 3 / 2, 11 / 6, 25 / 12, 137 / 60, 49 / 20, 363 / 140, 761 / 280}"#,
    );
  }
  #[test]
  fn harmonic_number() {
    assert_case(
      r#"Table[HarmonicNumber[n], {n, 8}]; HarmonicNumber[3.8]"#,
      r#"2.0380634056306492"#,
    );
  }
  #[test]
  fn table_24() {
    assert_case(
      r#"Table[CompositeQ[n], {n, 0, 10}]"#,
      r#"{False, False, False, False, True, False, True, False, True, True, True}"#,
    );
  }
  #[test]
  fn fixed_point_1() {
    assert_case(r#"FixedPoint[Cos, 1.0]"#, r#"0.7390851332151607"#);
  }
  #[test]
  fn fixed_point_2() {
    assert_case(r#"FixedPoint[Cos, 1.0]; FixedPoint[#+1 &, 1, 20]"#, r#"21"#);
  }
  #[test]
  fn fixed_point_list() {
    assert_case(
      r#"FixedPointList[Cos, 1.0, 4]"#,
      r#"{1., 0.5403023058681398, 0.8575532158463933, 0.6542897904977792, 0.7934803587425655}"#,
    );
  }
  // The SameTest option replaces the default SameQ convergence test; it
  // receives {previous, next} and stops (including next) when True.
  #[test]
  fn fixed_point_same_test() {
    assert_case(
      r#"FixedPoint[1 + Floor[#/2] &, 1000, SameTest -> (Abs[#1 - #2] < 3 &)]"#,
      r#"3"#,
    );
    assert_case(
      r#"FixedPointList[1 + Floor[#/2] &, 1000, SameTest -> (Abs[#1 - #2] < 3 &)]"#,
      r#"{1000, 501, 251, 126, 64, 33, 17, 9, 5, 3}"#,
    );
    // An explicit iteration bound combines with SameTest (the bound wins
    // here after 4 steps)
    assert_case(
      r#"FixedPoint[1 + Floor[#/2] &, 1000, 4, SameTest -> (Abs[#1 - #2] < 3 &)]"#,
      r#"64"#,
    );
    assert_case(
      r#"FixedPointList[1 + Floor[#/2] &, 1000, 4, SameTest -> (Abs[#1 - #2] < 3 &)]"#,
      r#"{1000, 501, 251, 126, 64}"#,
    );
    // The test may use only the newer value
    assert_case(
      r#"FixedPoint[Floor[#/2] &, 20, SameTest -> (#2 < 2 &)]"#,
      r#"1"#,
    );
  }
  #[test]
  fn newton() {
    assert_case(
      r#"FixedPointList[Cos, 1.0, 4]; newton[n_] := FixedPointList[.5(# + n/#) &, 1.]; newton[9]"#,
      r#"{1., 5., 3.4, 3.023529411764706, 3.00009155413138, 3.000000001396984, 3., 3.}"#,
    );
  }
  #[test]
  fn set_2() {
    assert_case(
      r#"FixedPointList[Cos, 1.0, 4]; newton[n_] := FixedPointList[.5(# + n/#) &, 1.]; newton[9]; collatz[1] := 1; collatz[x_ ? EvenQ] := x / 2; collatz[x_] := 3 x + 1; list = FixedPointList[collatz, 14]"#,
      r#"{14, 7, 22, 11, 34, 17, 52, 26, 13, 40, 20, 10, 5, 16, 8, 4, 2, 1, 1}"#,
    );
  }
  // A non-integer iteration bound (e.g. All) is rejected with intnm and stays
  // unevaluated, rather than running to the internal iteration cap.
  #[test]
  fn fixed_point_list_invalid_bound() {
    let r =
      woxi::interpret_with_stdout("FixedPointList[#/2 &, 8, All]").unwrap();
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("FixedPointList::intnm")),
      "expected intnm message, got {:?}",
      r.warnings
    );
    assert!(
      r.result.starts_with("FixedPointList["),
      "expected unevaluated call, got {}",
      r.result
    );
    // A negative bound is likewise rejected.
    let neg =
      woxi::interpret_with_stdout("FixedPointList[#/2 &, 8, -1]").unwrap();
    assert!(
      neg
        .warnings
        .iter()
        .any(|w| w.contains("FixedPointList::intnm")),
      "expected intnm message for negative bound, got {:?}",
      neg.warnings
    );
  }
  #[test]
  fn fold_1() {
    assert_case(r#"Fold[Plus, 5, {1, 1, 1}]"#, r#"8"#);
  }
  #[test]
  fn fold_2() {
    assert_case(
      r#"Fold[Plus, 5, {1, 1, 1}]; Fold[f, 5, {1, 2, 3}]"#,
      r#"f[f[f[5, 1], 2], 3]"#,
    );
  }
  #[test]
  fn fold_list_1() {
    assert_case(
      r#"FoldList[f, x, {1, 2, 3}]"#,
      r#"{x, f[x, 1], f[f[x, 1], 2], f[f[f[x, 1], 2], 3]}"#,
    );
  }
  #[test]
  fn fold_list_2() {
    assert_case(
      r#"FoldList[f, x, {1, 2, 3}]; FoldList[Times, {1, 2, 3}]"#,
      r#"{1, 2, 6}"#,
    );
  }
  #[test]
  fn nest_1() {
    assert_case(r#"Nest[f, x, 3]"#, r#"f[f[f[x]]]"#);
  }
  #[test]
  fn nest_2() {
    assert_case(
      r#"Nest[f, x, 3]; Nest[(1+#) ^ 2 &, x, 2]"#,
      r#"(1 + (1 + x) ^ 2) ^ 2"#,
    );
  }
  #[test]
  fn nest_list_2() {
    assert_case(r#"NestList[f, x, 3]"#, r#"{x, f[x], f[f[x]], f[f[f[x]]]}"#);
  }
  #[test]
  fn nest_list_3() {
    assert_case(
      r#"NestList[f, x, 3]; NestList[2 # &, 1, 8]"#,
      r#"{1, 2, 4, 8, 16, 32, 64, 128, 256}"#,
    );
  }
  #[test]
  fn nest_while_1() {
    assert_case(r#"NestWhile[#/2&, 10000, IntegerQ]"#, r#"625 / 2"#);
  }
  // NestWhile[f, expr, test, m] supplies the m most recent results to `test`,
  // so f must be applied at least m-1 times to fill the window before the
  // first test (verified against wolframscript).
  #[test]
  fn nest_while_m_fills_window_before_testing() {
    assert_case(r#"NestWhile[f, x, test, 2]"#, r#"f[x]"#);
    assert_case(r#"NestWhile[f, x, test, 3]"#, r#"f[f[x]]"#);
    assert_case(r#"NestWhile[f, x, test, 1]"#, r#"x"#);
  }
  #[test]
  fn nest_while_two_arg_test() {
    // The 2-arg test sees consecutive results; stops when their sum reaches 10.
    assert_case(r#"NestWhile[#1 + 1 &, 1, #1 + #2 < 10 &, 2]"#, r#"6"#);
  }
  #[test]
  fn nest_while_list_m_window() {
    assert_case(r#"NestWhileList[f, x, test, 2]"#, r#"{x, f[x]}"#);
    assert_case(r#"NestWhileList[f, x, test, 3]"#, r#"{x, f[x], f[f[x]]}"#);
  }
  // The iteration limit of NestWhile, NestWhileList, FixedPoint and
  // FixedPointList defaults to Infinity: long runs must not stop early at
  // an internal cap (regression: they stopped after 10000 steps).
  #[test]
  fn nest_while_has_no_default_iteration_cap() {
    assert_case(r#"NestWhile[# + 1 &, 0, # < 25000 &]"#, r#"25000"#);
    assert_case(
      r#"NestWhile[# + 1 &, 0, # < 25000 &, 1, Infinity]"#,
      r#"25000"#,
    );
    assert_case(
      r#"Length[NestWhileList[# + 1 &, 0, # < 25000 &]]"#,
      r#"25001"#,
    );
    assert_case(
      r#"Module[{k = 0}, Length[NestWhileList[# &, 0, (k++ < 30000) &]]]"#,
      r#"30001"#,
    );
    assert_case(r#"NestWhile[# + 1 &, 0, # < 25000 &, 1, 7]"#, r#"7"#);
  }
  #[test]
  fn fixed_point_has_no_default_iteration_cap() {
    assert_case(r#"FixedPoint[Min[# + 1, 25000] &, 0]"#, r#"25000"#);
    assert_case(
      r#"Length[FixedPointList[Min[# + 1, 25000] &, 0]]"#,
      r#"25002"#,
    );
    assert_case(
      r#"Length[FixedPointList[Min[# + 1, 25000] &, 0, Infinity]]"#,
      r#"25002"#,
    );
    assert_case(r#"FixedPointList[Min[# + 1, 3] &, 0, 2]"#, r#"{0, 1, 2}"#);
  }
  #[test]
  fn scan() {
    assert_case(r#"Scan[Print, {1, 2, 3}]"#, r#"Null"#);
  }
  // Scan[f, expr, levelspec] visits parts in Level[expr, levelspec] order.
  #[test]
  fn scan_levelspec_level2() {
    assert_case(
      r#"Reap[Scan[Sow, {1, {2, 3}, 4}, 2]][[2, 1]]"#,
      r#"{1, 2, 3, {2, 3}, 4}"#,
    );
  }
  #[test]
  fn scan_levelspec_only_level2() {
    assert_case(
      r#"Reap[Scan[Sow, {1, {2, 3}, 4}, {2}]][[2, 1]]"#,
      r#"{2, 3}"#,
    );
  }
  #[test]
  fn scan_levelspec_with_zero() {
    assert_case(
      r#"Reap[Scan[Sow, {a, {b, c}}, {0, Infinity}]][[2, 1]]"#,
      r#"{a, b, c, {b, c}, {a, {b, c}}}"#,
    );
  }
  // Return inside the scanned function still short-circuits.
  #[test]
  fn scan_levelspec_return() {
    assert_case(r#"Scan[If[# > 2, Return[#]] &, {1, 2, 3, 4}, {1}]"#, r#"3"#);
  }
  #[test]
  fn member_q_6() {
    assert_case(r#"MemberQ[$Packages, "System`"]"#, r#"True"#);
  }
  #[test]
  fn any_true_3() {
    assert_case(r#"AnyTrue[{}, EvenQ]"#, r#"False"#);
  }
  #[test]
  fn all_true_3() {
    assert_case(r#"AnyTrue[{}, EvenQ]; AllTrue[{}, EvenQ]"#, r#"True"#);
  }
  #[test]
  fn equivalent_1() {
    assert_case(
      r#"AnyTrue[{}, EvenQ]; AllTrue[{}, EvenQ]; Equivalent[]"#,
      r#"True"#,
    );
  }
  #[test]
  fn equivalent_2() {
    assert_case(
      r#"AnyTrue[{}, EvenQ]; AllTrue[{}, EvenQ]; Equivalent[]; Equivalent[a]"#,
      r#"True"#,
    );
  }
  #[test]
  fn none_true_3() {
    assert_case(
      r#"AnyTrue[{}, EvenQ]; AllTrue[{}, EvenQ]; Equivalent[]; Equivalent[a]; NoneTrue[{}, EvenQ]"#,
      r#"True"#,
    );
  }
  #[test]
  fn xor_1() {
    assert_case(
      r#"AnyTrue[{}, EvenQ]; AllTrue[{}, EvenQ]; Equivalent[]; Equivalent[a]; NoneTrue[{}, EvenQ]; Xor[]"#,
      r#"False"#,
    );
  }
  #[test]
  fn xor_2() {
    assert_case(
      r#"AnyTrue[{}, EvenQ]; AllTrue[{}, EvenQ]; Equivalent[]; Equivalent[a]; NoneTrue[{}, EvenQ]; Xor[]; Xor[a]"#,
      r#"a"#,
    );
  }
  #[test]
  fn xor_3() {
    assert_case(
      r#"AnyTrue[{}, EvenQ]; AllTrue[{}, EvenQ]; Equivalent[]; Equivalent[a]; NoneTrue[{}, EvenQ]; Xor[]; Xor[a]; Xor[False]"#,
      r#"False"#,
    );
  }
  #[test]
  fn xor_4() {
    assert_case(
      r#"AnyTrue[{}, EvenQ]; AllTrue[{}, EvenQ]; Equivalent[]; Equivalent[a]; NoneTrue[{}, EvenQ]; Xor[]; Xor[a]; Xor[False]; Xor[True]"#,
      r#"True"#,
    );
  }
  #[test]
  fn xor_5() {
    assert_case(
      r#"AnyTrue[{}, EvenQ]; AllTrue[{}, EvenQ]; Equivalent[]; Equivalent[a]; NoneTrue[{}, EvenQ]; Xor[]; Xor[a]; Xor[False]; Xor[True]; Xor[a, b]"#,
      r#"Xor[a, b]"#,
    );
  }
  #[test]
  fn subset_q_5() {
    assert_case(r#"SubsetQ[{1, 2, 3}, {0, 1}]"#, r#"False"#);
  }
  #[test]
  fn subset_q_6() {
    assert_case(
      r#"SubsetQ[{1, 2, 3}, {0, 1}]; SubsetQ[{1, 2, 3}, {1, 2, 3, 4}]"#,
      r#"False"#,
    );
  }
  #[test]
  fn nest_while_2() {
    assert_case(r#"NestWhile[#/2&, 10000, IntegerQ]"#, r#"625/2"#);
  }
  #[test]
  fn sort_2() {
    assert_case(r#"Sort[{x_, y_}, PatternsOrderedQ]"#, r#"{x_, y_}"#);
  }
  #[test]
  fn length_3() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]"#,
      r#"96"#,
    );
  }
  #[test]
  fn length_4() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]"#,
      r#"672"#,
    );
  }
  #[test]
  fn fractional_part_1() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]"#,
      r#"FractionalPart[b]"#,
    );
  }
  #[test]
  fn fractional_part_2() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]; FractionalPart[{-2.4, -2.5, -3.0}]"#,
      r#"{-0.3999999999999999, -0.5, 0.}"#,
    );
  }
  #[test]
  fn fractional_part_3() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]; FractionalPart[{-2.4, -2.5, -3.0}]; FractionalPart[14/32]"#,
      r#"7 / 16"#,
    );
  }
  #[test]
  fn fractional_part_4() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]; FractionalPart[{-2.4, -2.5, -3.0}]; FractionalPart[14/32]; FractionalPart[4/(1 + 3 I)]"#,
      r#"2 / 5 - I / 5"#,
    );
  }
  #[test]
  fn fractional_part_5() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]; FractionalPart[{-2.4, -2.5, -3.0}]; FractionalPart[14/32]; FractionalPart[4/(1 + 3 I)]; FractionalPart[Pi^20]"#,
      r#"-8769956796 + Pi ^ 20"#,
    );
  }
  #[test]
  fn mantissa_exponent_1() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]; FractionalPart[{-2.4, -2.5, -3.0}]; FractionalPart[14/32]; FractionalPart[4/(1 + 3 I)]; FractionalPart[Pi^20]; MantissaExponent[E, Pi]"#,
      r#"{E / Pi, 1}"#,
    );
  }
  #[test]
  fn mantissa_exponent_2() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]; FractionalPart[{-2.4, -2.5, -3.0}]; FractionalPart[14/32]; FractionalPart[4/(1 + 3 I)]; FractionalPart[Pi^20]; MantissaExponent[E, Pi]; MantissaExponent[Pi, Pi]"#,
      r#"{Pi^(-1), 2}"#,
    );
  }
  #[test]
  fn mantissa_exponent_3() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]; FractionalPart[{-2.4, -2.5, -3.0}]; FractionalPart[14/32]; FractionalPart[4/(1 + 3 I)]; FractionalPart[Pi^20]; MantissaExponent[E, Pi]; MantissaExponent[Pi, Pi]; MantissaExponent[5/2 + 3, Pi]"#,
      r#"{11/(2*Pi^2), 2}"#,
    );
  }
  #[test]
  fn mantissa_exponent_4() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]; FractionalPart[{-2.4, -2.5, -3.0}]; FractionalPart[14/32]; FractionalPart[4/(1 + 3 I)]; FractionalPart[Pi^20]; MantissaExponent[E, Pi]; MantissaExponent[Pi, Pi]; MantissaExponent[5/2 + 3, Pi]; MantissaExponent[b]"#,
      r#"MantissaExponent[b]"#,
    );
  }
  #[test]
  fn mantissa_exponent_5() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]; FractionalPart[{-2.4, -2.5, -3.0}]; FractionalPart[14/32]; FractionalPart[4/(1 + 3 I)]; FractionalPart[Pi^20]; MantissaExponent[E, Pi]; MantissaExponent[Pi, Pi]; MantissaExponent[5/2 + 3, Pi]; MantissaExponent[b]; MantissaExponent[17, E]"#,
      r#"{17 / E ^ 3, 3}"#,
    );
  }
  #[test]
  fn mantissa_exponent_6() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]; FractionalPart[{-2.4, -2.5, -3.0}]; FractionalPart[14/32]; FractionalPart[4/(1 + 3 I)]; FractionalPart[Pi^20]; MantissaExponent[E, Pi]; MantissaExponent[Pi, Pi]; MantissaExponent[5/2 + 3, Pi]; MantissaExponent[b]; MantissaExponent[17, E]; MantissaExponent[17., E]"#,
      r#"{0.8463801622536871, 3}"#,
    );
  }
  #[test]
  fn mantissa_exponent_7() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]; Length[Divisors[1000*369]]; Length[Divisors[305*176*369*100]]; FractionalPart[b]; FractionalPart[{-2.4, -2.5, -3.0}]; FractionalPart[14/32]; FractionalPart[4/(1 + 3 I)]; FractionalPart[Pi^20]; MantissaExponent[E, Pi]; MantissaExponent[Pi, Pi]; MantissaExponent[5/2 + 3, Pi]; MantissaExponent[b]; MantissaExponent[17, E]; MantissaExponent[17., E]; MantissaExponent[Exp[Pi], 2]"#,
      r#"{E ^ Pi / 32, 5}"#,
    );
  }
  #[test]
  fn table_25() {
    assert_case(r#"Table[x, {x,0,1/3}]"#, r#"{0}"#);
  }
  #[test]
  fn table_26() {
    assert_case(
      r#"Table[x, {x,0,1/3}]; Table[x, {x, -0.2, 3.9}]"#,
      r#"{-0.2, 0.8, 1.8, 2.8, 3.8}"#,
    );
  }
  #[test]
  fn table_27() {
    assert_case(r#"Table[x, {x,0,1/3}]"#, r#"{0}"#);
  }
  #[test]
  fn table_28() {
    assert_case(
      r#"Table[x, {x,0,1/3}]; Table[x, {x, -0.2, 3.9}]"#,
      r#"{-0.2, 0.8, 1.8, 2.8, 3.8}"#,
    );
  }
  #[test]
  fn delete_8() {
    // `Delete[{}, 0]` removes the `List` head of an empty list, leaving
    // `Sequence[]`. At top level wolframscript prints nothing for an
    // empty sequence — the mathics expectation `InputForm` was a bug.
    assert_case(r#"Delete[{}, 0]"#, "");
  }
  #[test]
  fn subsets_8() {
    assert_case(r#"Binomial[-10, -3.5]; Subsets[{}]"#, r#"{{}}"#);
  }
  #[test]
  fn fixed_point_3() {
    assert_case(r#"FixedPoint[f, x, 0]"#, r#"x"#);
  }
}

mod commonest {
  use super::*;

  #[test]
  fn list_argument() {
    assert_eq!(interpret("Commonest[{1, 1, 2}]").unwrap(), "{1}");
    assert_eq!(
      interpret("Commonest[{1, 1, 2, 2, 3}, 2]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(interpret("Commonest[{}]").unwrap(), "{}");
  }

  // Commonest only accepts a list; anything else (number, symbol, function
  // call, association, string) emits Commonest::arg1 and stays unevaluated.
  #[test]
  fn non_list_argument_emits_arg1() {
    for (input, call) in [
      ("Commonest[5]", "Commonest[5]"),
      ("Commonest[x]", "Commonest[x]"),
      ("Commonest[f[1, 1, 2]]", "Commonest[f[1, 1, 2]]"),
      (r#"Commonest["str"]"#, "Commonest[str]"),
      (
        "Commonest[<|a -> 1, b -> 1|>]",
        "Commonest[<|a -> 1, b -> 1|>]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call);
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(
          "Commonest::arg1: The first argument is expected to be a list."
        )),
        "expected Commonest::arg1 for {input}, got {msgs:?}"
      );
    }
  }

  #[test]
  fn list_argument_emits_nothing() {
    clear_state();
    assert_eq!(interpret("Commonest[{1, 1, 2}]").unwrap(), "{1}");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("Commonest::arg1")),
      "unexpected arg1 message: {msgs:?}"
    );
  }
}

mod commonest_filter {
  use super::*;

  #[test]
  fn neighborhood_filtering() {
    assert_eq!(
      interpret("CommonestFilter[{1, 2, 2, 3, 3, 3, 2, 1}, 1]").unwrap(),
      "{1, 2, 2, 3, 3, 3, 2, 1}"
    );
    assert_eq!(
      interpret("CommonestFilter[{1, 1, 2, 3, 2}, 2]").unwrap(),
      "{1, 1, 2, 2, 2}"
    );
    assert_eq!(
      interpret("CommonestFilter[{4, 4, 1, 2, 2, 2, 1, 4, 4, 1}, 2]").unwrap(),
      "{4, 4, 4, 2, 2, 2, 2, 4, 4, 4}"
    );
  }

  #[test]
  fn tie_breaking() {
    // Ties keep the center value when it is among the maxima...
    assert_eq!(
      interpret("CommonestFilter[{a, b, b, c}, 1]").unwrap(),
      "{a, b, b, c}"
    );
    // ...otherwise the first-occurring maximum in window order wins
    // (not the smallest: 3 beats 1 here)
    assert_eq!(
      interpret("CommonestFilter[{3, 3, 2, 1, 1}, 2]").unwrap(),
      "{3, 3, 3, 1, 1}"
    );
    assert_eq!(
      interpret("CommonestFilter[{1, 1, 4, 3, 3}, 2]").unwrap(),
      "{1, 1, 1, 3, 3}"
    );
  }

  #[test]
  fn radius_edge_cases() {
    // Zero or negative radius is the identity; oversized radii clamp
    assert_eq!(
      interpret("CommonestFilter[{1, 2, 3}, 0]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(interpret("CommonestFilter[{1, 2}, -1]").unwrap(), "{1, 2}");
    assert_eq!(
      interpret("CommonestFilter[{1, 2, 2}, 5]").unwrap(),
      "{2, 2, 2}"
    );
  }

  #[test]
  fn matrices_use_square_windows() {
    assert_eq!(
      interpret("CommonestFilter[{{1, 2}, {2, 2}}, 1]").unwrap(),
      "{{2, 2}, {2, 2}}"
    );
    assert_eq!(
      interpret("CommonestFilter[{{1, 2, 3}, {2, 2, 3}, {1, 3, 3}}, 1]")
        .unwrap(),
      "{{2, 2, 3}, {2, 3, 3}, {2, 3, 3}}"
    );
  }

  #[test]
  fn invalid_arguments() {
    // CommonestFilter::arg1 / CommonestFilter::bdrad messages
    assert_eq!(
      interpret("CommonestFilter[x, 1]").unwrap(),
      "CommonestFilter[x, 1]"
    );
    assert_eq!(
      interpret("CommonestFilter[{1, 2}, x]").unwrap(),
      "CommonestFilter[{1, 2}, x]"
    );
  }
}

mod partition_padding_and_messages {
  use super::*;

  #[test]
  fn padded_overhang_extends_to_alignment() {
    // Regression: rows kept appearing until the last element reaches its
    // aligned position; Woxi previously stopped one row short
    assert_eq!(
      interpret("Partition[{a, b, c, d}, 3, 1, {1, 1}, x]").unwrap(),
      "{{a, b, c}, {b, c, d}, {c, d, x}, {d, x, x}}"
    );
    assert_eq!(
      interpret("Partition[{a, b, c, d}, 3, 1, {1, 1}, {x, y}]").unwrap(),
      "{{a, b, c}, {b, c, d}, {c, d, x}, {d, x, y}}"
    );
  }

  #[test]
  fn cyclic_padding_is_indexed_by_global_position() {
    // The padding list is indexed by the global list position mod its
    // length, on both sides
    assert_eq!(
      interpret("Partition[{a, b, c, d}, 3, 1, {1, 1}, {x, y, z}]").unwrap(),
      "{{a, b, c}, {b, c, d}, {c, d, y}, {d, y, z}}"
    );
    assert_eq!(
      interpret("Partition[{a, b, c, d}, 3, 1, {-1, 1}, {x, y}]").unwrap(),
      "{{x, y, a}, {y, a, b}, {a, b, c}, {b, c, d}, {c, d, x}, {d, x, y}}"
    );
    assert_eq!(
      interpret("Partition[{a, b, c, d}, 3, 1, {-1, 1}, z]").unwrap(),
      "{{z, z, a}, {z, a, b}, {a, b, c}, {b, c, d}, {c, d, z}, {d, z, z}}"
    );
  }

  #[test]
  fn empty_padding_clips() {
    assert_eq!(
      interpret("Partition[{a, b, c, d}, 3, 1, {-1, 1}, {}]").unwrap(),
      "{{a}, {a, b}, {a, b, c}, {b, c, d}, {c, d}, {d}}"
    );
  }

  #[test]
  fn depth_spec_on_flat_list_emits_pdep() {
    assert_eq!(
      interpret("Partition[{a, b, c, d, e, f}, {2, 3}]").unwrap(),
      "Partition[{a, b, c, d, e, f}, {2, 3}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Partition::pdep: Depth 2 requested in object with dimensions {6}."
      )),
      "expected pdep message, got {msgs:?}"
    );
    // Sufficient depth still works
    assert_eq!(
      interpret("Partition[Partition[Range[16], 4], {2, 2}]").unwrap(),
      "{{{{1, 2}, {5, 6}}, {{3, 4}, {7, 8}}}, {{{9, 10}, {13, 14}}, {{11, 12}, {15, 16}}}}"
    );
  }

  #[test]
  fn non_list_emits_npart() {
    assert_eq!(interpret("Partition[x, 2]").unwrap(), "Partition[x, 2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("Partition::npart: The expression x cannot be partitioned.")),
      "expected npart message, got {msgs:?}"
    );
    // Full argument lists survive the unevaluated reconstruction
    assert_eq!(
      interpret("Partition[x, 2, 1, {1, 1}, q]").unwrap(),
      "Partition[x, 2, 1, {1, 1}, q]"
    );
  }
}

mod take_drop_specs_and_messages {
  use super::*;

  #[test]
  fn none_and_all_specs() {
    assert_eq!(interpret("Take[{a, b, c}, None]").unwrap(), "{}");
    assert_eq!(interpret("Drop[{a, b, c}, None]").unwrap(), "{a, b, c}");
    assert_eq!(interpret("Drop[{a, b, c}, All]").unwrap(), "{}");
    assert_eq!(interpret("Take[{a, b, c}, All]").unwrap(), "{a, b, c}");
  }

  #[test]
  fn overdrop_errors_instead_of_clamping() {
    // Regression: Drop[{a,b,c}, 5] silently returned {} before
    assert_eq!(
      interpret("Drop[{a, b, c}, 5]").unwrap(),
      "Drop[{a, b, c}, 5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Drop::drop: Cannot drop positions 1 through 5 in {a, b, c}."
      )),
      "expected drop message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Drop[{a, b, c}, -5]").unwrap(),
      "Drop[{a, b, c}, -5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Drop::drop: Cannot drop positions -5 through -1 in {a, b, c}."
      )),
      "expected drop message, got {msgs:?}"
    );
  }

  #[test]
  fn reversed_ranges() {
    // The adjacent reversed range is an empty take / a no-op drop ...
    assert_eq!(interpret("Take[{a, b, c, d}, {3, 2}]").unwrap(), "{}");
    assert_eq!(
      interpret("Drop[{a, b, c, d}, {3, 2}]").unwrap(),
      "{a, b, c, d}"
    );
    // ... but anything further reversed errors (previously silent
    // wrong values)
    assert_eq!(
      interpret("Take[{a, b, c, d}, {3, 1}]").unwrap(),
      "Take[{a, b, c, d}, {3, 1}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Take::take: Cannot take positions 3 through 1 in {a, b, c, d}."
      )),
      "expected take message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Drop[{a, b, c, d}, {3, 1}]").unwrap(),
      "Drop[{a, b, c, d}, {3, 1}]"
    );
  }

  #[test]
  fn out_of_range_single_positions() {
    assert_eq!(
      interpret("Take[{a, b, c}, {0}]").unwrap(),
      "Take[{a, b, c}, {0}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Take::take: Cannot take positions 0 through 0 in {a, b, c}."
      )),
      "expected take message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Drop[{a, b, c}, {0}]").unwrap(),
      "Drop[{a, b, c}, {0}]"
    );
    assert_eq!(
      interpret("Drop[{a, b, c, d}, {2, 9}]").unwrap(),
      "Drop[{a, b, c, d}, {2, 9}]"
    );
  }

  #[test]
  fn non_list_arguments_message() {
    assert_eq!(interpret("Take[x, 2]").unwrap(), "Take[x, 2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(
        |m| m.contains("Take::take: Cannot take positions 1 through 2 in x.")
      ),
      "expected take message, got {msgs:?}"
    );
    assert_eq!(interpret("Drop[x, 2]").unwrap(), "Drop[x, 2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(
        |m| m.contains("Drop::drop: Cannot drop positions 1 through 2 in x.")
      ),
      "expected drop message, got {msgs:?}"
    );
  }
}

mod insert_positions_and_messages {
  use super::*;

  #[test]
  fn nested_positions() {
    // Regression: nested position paths previously threw hard errors
    assert_eq!(
      interpret("Insert[{{a, b}, {c, d}}, x, {2, 1}]").unwrap(),
      "{{a, b}, {x, c, d}}"
    );
    assert_eq!(
      interpret("Insert[{{a, b}, {c, d}}, x, {2, -1}]").unwrap(),
      "{{a, b}, {c, d, x}}"
    );
    assert_eq!(
      interpret("Insert[{{a, b}, {c, d}}, x, {{1, 1}, {2, 2}}]").unwrap(),
      "{{x, a, b}, {c, x, d}}"
    );
  }

  #[test]
  fn out_of_range_emits_ins() {
    // Regression: previously hard errors; note wolframscript's ins text
    // has no trailing period and wraps scalar positions in a list
    assert_eq!(
      interpret("Insert[{a, b, c}, x, 5]").unwrap(),
      "Insert[{a, b, c}, x, 5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("Insert::ins: Cannot insert at position {5} in {a, b, c}")),
      "expected ins message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Insert[{a, b, c}, x, 0]").unwrap(),
      "Insert[{a, b, c}, x, 0]"
    );
    assert_eq!(
      interpret("Insert[{a, b, c}, x, {2, 1}]").unwrap(),
      "Insert[{a, b, c}, x, {2, 1}]"
    );
    // Multi-position failures name only the failing path
    assert_eq!(
      interpret("Insert[{a, b}, x, {{1}, {5}}]").unwrap(),
      "Insert[{a, b}, x, {{1}, {5}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m
          .contains("Insert::ins: Cannot insert at position {5} in {a, b}")),
      "expected ins message, got {msgs:?}"
    );
    // Non-expression targets too
    assert_eq!(interpret("Insert[y, x, 1]").unwrap(), "Insert[y, x, 1]");
  }

  #[test]
  fn invalid_position_spec_emits_psl() {
    assert_eq!(
      interpret("Insert[{a, b}, x, y]").unwrap(),
      "Insert[{a, b}, x, y]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Insert::psl: Position specification y in Insert[{a, b}, x, y] is not a machine-sized integer or a list of machine-sized integers."
      )),
      "expected psl message, got {msgs:?}"
    );
  }

  #[test]
  fn operator_form() {
    assert_eq!(
      interpret("Insert[x, 2][{a, b, c}]").unwrap(),
      "{a, x, b, c}"
    );
    assert_eq!(
      interpret("Map[Insert[x, 2], {{a, b}, {c, d}}]").unwrap(),
      "{{a, x, b}, {c, x, d}}"
    );
  }
}

mod delete_positions_and_messages {
  use super::*;

  #[test]
  fn duplicate_and_equivalent_positions_collapse() {
    // Regression: {{2}, {2}} deleted two elements; positions dedupe
    // after normalization, so {{2}, {-2}} also deletes once
    assert_eq!(
      interpret("Delete[{a, b, c}, {{2}, {2}}]").unwrap(),
      "{a, c}"
    );
    assert_eq!(
      interpret("Delete[{a, b, c}, {{2}, {-2}}]").unwrap(),
      "{a, c}"
    );
    assert_eq!(
      interpret("Delete[{a, b, c, d}, {{-1}, {1}, {2}}]").unwrap(),
      "{c}"
    );
  }

  #[test]
  fn mixed_depth_paths_apply_deepest_first() {
    // Regression: applying {1} before {1, 2} corrupted the result
    assert_eq!(
      interpret("Delete[{{a, b}, {c, d}}, {{1, 2}, {1}}]").unwrap(),
      "{{c, d}}"
    );
    assert_eq!(
      interpret("Delete[{{a, b}, {c, d}}, {{1, 1}, {2, 2}}]").unwrap(),
      "{{b}, {c}}"
    );
  }

  #[test]
  fn operator_form() {
    assert_eq!(interpret("Delete[2][{a, b, c}]").unwrap(), "{a, c}");
    assert_eq!(
      interpret("Map[Delete[1], {{a, b}, {c, d}}]").unwrap(),
      "{{b}, {d}}"
    );
  }

  #[test]
  fn partw_message_forms() {
    // Out-of-range final index: full path and the original expression
    assert_eq!(
      interpret("Delete[{{a, b}}, {1, 5}]").unwrap(),
      "Delete[{{a, b}}, {1, 5}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("Delete::partw: Part {1, 5} of {{a, b}} does not exist.")),
      "expected partw message, got {msgs:?}"
    );
    // Descent into an atom: the inner subject, scalar position
    assert_eq!(
      interpret("Delete[{a, b, c, d}, {2, 1}]").unwrap(),
      "Delete[{a, b, c, d}, {2, 1}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.contains("Delete::partw: Part 1 of b does not exist.")),
      "expected partw message, got {msgs:?}"
    );
    // Atomic subject
    assert_eq!(interpret("Delete[y, 1]").unwrap(), "Delete[y, 1]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.contains("Delete::partw: Part 1 of y does not exist.")),
      "expected partw message, got {msgs:?}"
    );
  }

  #[test]
  fn pkspec_for_invalid_specs() {
    assert_eq!(
      interpret("Delete[{a, b, c}, y]").unwrap(),
      "Delete[{a, b, c}, y]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Delete::pkspec: The expression y cannot be used as a part specification. Use Key[y] instead."
      )),
      "expected pkspec message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Delete[{a, b, c}, 2.5]").unwrap(),
      "Delete[{a, b, c}, 2.5]"
    );
  }
}

mod replace_part_rules_and_patterns {
  use super::*;

  #[test]
  fn many_literal_positions_stay_fast() {
    // Every element used to be compared with every rule: replacing
    // 40000 entries of a 400 x 400 matrix took minutes.
    assert_eq!(
      interpret(
        "pos = Tuples[Range[200], 2]; \
         m = ReplacePart[ConstantArray[0, {400, 400}], Thread[pos -> 1]]; \
         {Total[m, 2], m[[200, 200]], m[[201, 200]], m[[200, 201]]}"
      )
      .unwrap(),
      "{40000, 1, 0, 0}"
    );
  }

  #[test]
  fn index_and_pattern_rules_keep_rule_order() {
    // Rules found through an index and through a pattern still apply in
    // the order they were given.
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, {_?EvenQ -> x, 2 -> y, 3 -> z}]")
        .unwrap(),
      "{a, x, z}"
    );
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, {2 -> y, _?EvenQ -> x}]").unwrap(),
      "{a, y, c}"
    );
    assert_eq!(
      interpret(
        "ReplacePart[{{a, b}, {c, d}}, {{-1, _} -> x, {2, 1} -> y, {1, -1} -> z}]"
      )
      .unwrap(),
      "{{a, z}, {x, x}}"
    );
  }

  #[test]
  fn first_matching_rule_wins() {
    // Regression: the last duplicate rule used to win
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, {2 -> x, 2 -> y}]").unwrap(),
      "{a, x, c}"
    );
  }

  #[test]
  fn pattern_positions() {
    // A named pattern binds the part index
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, i_ :> 2 i]").unwrap(),
      "{2, 4, 6}"
    );
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, i_ -> i]").unwrap(),
      "{1, 2, 3}"
    );
    // Wildcards in paths match every index at that level
    assert_eq!(
      interpret("ReplacePart[{{a, b}, {c, d}}, {_, 1} -> x]").unwrap(),
      "{{x, b}, {x, d}}"
    );
    // Repeated pattern variables bind consistently (the diagonal)
    assert_eq!(
      interpret("ReplacePart[{{a, b}, {c, d}}, {i_, i_} :> 9]").unwrap(),
      "{{9, b}, {c, 9}}"
    );
    // Conditions on the index
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, {i_ /; i > 1 :> 0}]").unwrap(),
      "{a, 0, 0}"
    );
  }

  #[test]
  fn head_replacement() {
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, 0 -> x]").unwrap(),
      "x[a, b, c]"
    );
    assert_eq!(
      interpret("ReplacePart[f[a, b], 0 -> g]").unwrap(),
      "g[a, b]"
    );
    for (code, expected) in [
      ("ReplacePart[{-5, -4}, -3 -> 5]", "5[-5, -4]"),
      ("ReplacePart[{a, b}, 0 -> 5]", "5[a, b]"),
      ("ReplacePart[{}, -1 -> f]", "f[]"),
      ("ReplacePart[f[a, b, c], -4 -> g]", "g[a, b, c]"),
      ("ReplacePart[{{a, b}, c}, {1, -3} -> f]", "{f[a, b], c}"),
      ("ReplacePart[{a, b}, -4 -> f]", "{a, b}"),
      ("ReplacePart[{a, b}, -3 -> 5, Heads -> False]", "5[a, b]"),
      ("ReplacePart[{a, b}, {0 -> 5, -3 -> g}]", "5[a, b]"),
      ("ReplacePart[{a, b}, -3 -> f[x]]", "f[x][a, b]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn operator_form_and_subjects() {
    assert_eq!(
      interpret("ReplacePart[2 -> x][{a, b, c}]").unwrap(),
      "{a, x, c}"
    );
    assert_eq!(
      interpret("Map[ReplacePart[1 -> q], {{a, b}, {c, d}}]").unwrap(),
      "{{q, b}, {q, d}}"
    );
    // Atomic subjects come back unchanged, silently
    assert_eq!(interpret("ReplacePart[y, 1 -> x]").unwrap(), "y");
  }

  #[test]
  fn invalid_rule_spec_emits_reps() {
    assert_eq!(
      interpret("ReplacePart[{a, b, c}, x]").unwrap(),
      "ReplacePart[{a, b, c}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "ReplacePart::reps: x is neither a list of replacement rules nor a valid dispatch table and so cannot be used for replacing."
      )),
      "expected reps message, got {msgs:?}"
    );
  }
}

mod map_at_specs_and_messages {
  use super::*;

  #[test]
  fn out_of_range_emits_partw() {
    // Regression: out-of-range positions used to silently return the list
    assert_eq!(
      interpret("MapAt[f, {a, b, c}, 5]").unwrap(),
      "MapAt[f, {a, b, c}, 5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(
        |m| m.contains("MapAt::partw: Part {5} of {a, b, c} does not exist.")
      ),
      "expected partw message, got {msgs:?}"
    );
  }

  #[test]
  fn deep_out_of_range_emits_full_path_partw() {
    assert_eq!(
      interpret("MapAt[f, {{a, b}}, {1, 5}]").unwrap(),
      "MapAt[f, {{a, b}}, {1, 5}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m
          .contains("MapAt::partw: Part {1, 5} of {{a, b}} does not exist.")),
      "expected partw message, got {msgs:?}"
    );
  }

  #[test]
  fn atom_descent_emits_full_path_partw() {
    // Descending into an atom reports the full path, not the inner subject
    assert_eq!(
      interpret("MapAt[f, {a, b, c, d}, {2, 1}]").unwrap(),
      "MapAt[f, {a, b, c, d}, {2, 1}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("MapAt::partw: Part {2, 1} of {a, b, c, d} does not exist.")),
      "expected partw message, got {msgs:?}"
    );
  }

  #[test]
  fn atomic_subject_emits_partw_with_braces() {
    assert_eq!(interpret("MapAt[f, y, 1]").unwrap(), "MapAt[f, y, 1]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.contains("MapAt::partw: Part {1} of y does not exist.")),
      "expected partw message, got {msgs:?}"
    );
  }

  #[test]
  fn non_position_spec_emits_psl() {
    assert_eq!(
      interpret("MapAt[f, {a, b, c}, x]").unwrap(),
      "MapAt[f, {a, b, c}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "MapAt::psl: Position specification x in MapAt[f, {a, b, c}, x] is not a machine-sized integer or a list of machine-sized integers."
      )),
      "expected psl message, got {msgs:?}"
    );
  }

  #[test]
  fn function_call_subjects() {
    // Regression: non-List heads used to be unsupported
    assert_eq!(interpret("MapAt[f, h[a, b], 1]").unwrap(), "h[f[a], b]");
    assert_eq!(interpret("MapAt[f, h[a, b], 0]").unwrap(), "f[h][a, b]");
  }

  #[test]
  fn position_zero_wraps_head() {
    assert_eq!(
      interpret("MapAt[f, {a, b, c}, 0]").unwrap(),
      "f[List][a, b, c]"
    );
  }

  #[test]
  fn all_spec_maps_every_element() {
    assert_eq!(
      interpret("MapAt[f, {a, b, c}, All]").unwrap(),
      "{f[a], f[b], f[c]}"
    );
  }

  #[test]
  fn span_spec() {
    assert_eq!(
      interpret("MapAt[f, {a, b, c}, 2 ;; 3]").unwrap(),
      "{a, f[b], f[c]}"
    );
  }

  #[test]
  fn repeated_position_applies_twice() {
    assert_eq!(
      interpret("MapAt[f, {a, b, c}, {{2}, {2}}]").unwrap(),
      "{a, f[f[b]], c}"
    );
  }

  #[test]
  fn operator_form_inserts_expr_in_middle() {
    // Regression: MapAt[f, pos][expr] used to emit a spurious argrx
    assert_eq!(interpret("MapAt[f, 2][{a, b, c}]").unwrap(), "{a, f[b], c}");
    assert_eq!(
      interpret("Map[MapAt[f, 1], {{a, b}, {c, d}}]").unwrap(),
      "{{f[a], b}, {f[c], d}}"
    );
  }
}

mod pad_left_right_specs_and_messages {
  use super::*;

  // `Automatic` in the length list is the ragged maximum at that level.
  #[test]
  fn automatic_level_in_length_list() {
    assert_eq!(
      interpret("PadRight[{{1, 2}, {3}}, {Automatic, 3}]").unwrap(),
      "{{1, 2, 0}, {3, 0, 0}}"
    );
    assert_eq!(
      interpret("PadLeft[{{1, 2}, {3}}, {Automatic, 3}, x]").unwrap(),
      "{{x, 1, 2}, {x, x, 3}}"
    );
    assert_eq!(
      interpret("PadRight[{{1, 2}, {3, 4, 5, 6}}, {3, Automatic}]").unwrap(),
      "{{1, 2, 0, 0}, {3, 4, 5, 6}, {0, 0, 0, 0}}"
    );
  }

  #[test]
  fn negative_length_pads_opposite_side() {
    // Regression: negative n used to return {}
    assert_eq!(
      interpret("PadLeft[{a, b, c}, -5]").unwrap(),
      "{a, b, c, 0, 0}"
    );
    assert_eq!(
      interpret("PadLeft[{a, b, c}, -5, x]").unwrap(),
      "{a, b, c, x, x}"
    );
    assert_eq!(
      interpret("PadRight[{a, b, c}, -5, x]").unwrap(),
      "{x, x, a, b, c}"
    );
    // Negative truncation keeps the opposite end
    assert_eq!(interpret("PadLeft[{a, b, c}, -2]").unwrap(), "{a, b}");
    assert_eq!(interpret("PadRight[{a, b, c}, -2]").unwrap(), "{b, c}");
    // Cyclic padding follows the flipped side's alignment
    assert_eq!(
      interpret("PadLeft[{a, b, c}, -7, {x, y}]").unwrap(),
      "{a, b, c, y, x, y, x}"
    );
    // Negative entries flip per level inside a list spec
    assert_eq!(
      interpret("PadLeft[{{a}, {b, c}}, {2, -1}]").unwrap(),
      "{{a}, {b}}"
    );
  }

  #[test]
  fn one_argument_form() {
    // Regression: a flat list used to map PadLeft over its elements
    assert_eq!(interpret("PadLeft[{a, b, c}]").unwrap(), "{a, b, c}");
    assert_eq!(interpret("PadRight[{a, b, c}]").unwrap(), "{a, b, c}");
    // Ragged fill happens at every level, not just the innermost
    assert_eq!(
      interpret("PadLeft[{{{a}, {b, c}}, {{d, e}}}]").unwrap(),
      "{{{0, a}, {b, c}}, {{0, 0}, {d, e}}}"
    );
    assert_eq!(
      interpret("PadRight[{{{a}, {b, c}}, {{d, e}}}]").unwrap(),
      "{{{a, 0}, {b, c}}, {{d, e}, {0, 0}}}"
    );
    // Mixed list/atom levels stop the fill
    assert_eq!(interpret("PadLeft[{{a, b}, c}]").unwrap(), "{{a, b}, c}");
    // Non-List heads stay unevaluated silently
    assert_eq!(interpret("PadLeft[f[a, b]]").unwrap(), "PadLeft[f[a, b]]");
  }

  // `Automatic` as the length spec pads to the minimal enclosing rectangular
  // shape (the ragged-max at every level), using the optional padding value.
  #[test]
  fn automatic_length_spec() {
    assert_eq!(
      interpret("PadRight[{{1}, {2, 3}}, Automatic]").unwrap(),
      "{{1, 0}, {2, 3}}"
    );
    assert_eq!(
      interpret("PadLeft[{{1}, {2, 3}}, Automatic]").unwrap(),
      "{{0, 1}, {2, 3}}"
    );
    assert_eq!(
      interpret("PadRight[{{1, 2, 3}, {4}, {5, 6}}, Automatic]").unwrap(),
      "{{1, 2, 3}, {4, 0, 0}, {5, 6, 0}}"
    );
    // Optional padding value.
    assert_eq!(
      interpret("PadRight[{{1}, {2, 3}}, Automatic, x]").unwrap(),
      "{{1, x}, {2, 3}}"
    );
    // Already-rectangular and flat inputs are unchanged.
    assert_eq!(
      interpret("PadRight[{{1, 2}, {3, 4}}, Automatic]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
    assert_eq!(
      interpret("PadRight[{1, 2, 3}, Automatic]").unwrap(),
      "{1, 2, 3}"
    );
    // Deeper nesting fills recursively.
    assert_eq!(
      interpret("PadRight[{{{1}, {2, 3}}, {{4, 5, 6}}}, Automatic]").unwrap(),
      "{{{1, 0, 0}, {2, 3, 0}}, {{4, 5, 6}, {0, 0, 0}}}"
    );
  }

  #[test]
  fn multidim_cyclic_padding_aligns_per_row() {
    // Regression: a cyclic padding list used to be inserted verbatim
    assert_eq!(
      interpret("PadLeft[{{a, b}, {c}}, {2, 3}, {x, y}]").unwrap(),
      "{{y, a, b}, {y, x, c}}"
    );
    assert_eq!(
      interpret("PadRight[{{a}}, {2, 2}, {x, y}]").unwrap(),
      "{{a, y}, {x, y}}"
    );
    assert_eq!(
      interpret("PadLeft[{{a, b}, {c}}, {3, 3}, {x, y, z}]").unwrap(),
      "{{x, y, z}, {x, a, b}, {x, y, c}}"
    );
    // Margins shift the cyclic alignment too
    assert_eq!(
      interpret("PadLeft[{{a, b}, {c}}, {2, 4}, {x, y}, {0, 1}]").unwrap(),
      "{{y, a, b, x}, {y, x, c, x}}"
    );
    // A scalar margin broadcasts to every level
    assert_eq!(
      interpret("PadLeft[{{a, b}, {c}}, {2, 3}, {x, y}, 1]").unwrap(),
      "{{x, c, x}, {x, y, x}}"
    );
  }

  #[test]
  fn empty_padding_list_returns_input_unchanged() {
    // Regression: {} used to be treated as a literal pad element
    assert_eq!(interpret("PadLeft[{a, b, c}, 6, {}]").unwrap(), "{a, b, c}");
    // Even when the spec would truncate
    assert_eq!(interpret("PadLeft[{a, b, c}, 2, {}]").unwrap(), "{a, b, c}");
    assert_eq!(
      interpret("PadLeft[{{a, b}, {c}}, {2, 3}, {}]").unwrap(),
      "{{a, b}, {c}}"
    );
  }

  #[test]
  fn margin_list_spec_one_dim() {
    assert_eq!(
      interpret("PadLeft[{a, b, c}, 5, x, {1}]").unwrap(),
      "{x, a, b, c, x}"
    );
  }

  #[test]
  fn atomic_subject_emits_normal() {
    assert_eq!(interpret("PadLeft[y, 3]").unwrap(), "PadLeft[y, 3]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "PadLeft::normal: Nonatomic expression expected at position 1 in PadLeft[y, 3]."
      )),
      "expected normal message, got {msgs:?}"
    );
  }

  #[test]
  fn non_integer_length_emits_ilsm() {
    assert_eq!(
      interpret("PadLeft[{a, b, c}, x]").unwrap(),
      "PadLeft[{a, b, c}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "PadLeft::ilsm: List of machine-sized integers expected at position 2 in PadLeft[{a, b, c}, x]."
      )),
      "expected ilsm message, got {msgs:?}"
    );
    // Reals and mixed lists are not machine integers either
    assert_eq!(interpret("PadLeft[{a}, 3.5]").unwrap(), "PadLeft[{a}, 3.5]");
    assert_eq!(
      interpret("PadLeft[{a, b, c}, {2, x}]").unwrap(),
      "PadLeft[{a, b, c}, {2, x}]"
    );
  }

  #[test]
  fn non_integer_margin_emits_ilsm_position_4() {
    assert_eq!(
      interpret("PadLeft[{a, b, c}, 5, y, x]").unwrap(),
      "PadLeft[{a, b, c}, 5, y, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "PadLeft::ilsm: List of machine-sized integers expected at position 4 in PadLeft[{a, b, c}, 5, y, x]."
      )),
      "expected ilsm message, got {msgs:?}"
    );
  }

  #[test]
  fn too_deep_spec_emits_level() {
    assert_eq!(
      interpret("PadLeft[{a, b, c}, {2, 2}]").unwrap(),
      "PadLeft[{a, b, c}, {2, 2}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "PadLeft::level: The padding specification {2, 2} involves 2 levels; the list {a, b, c} has only 1 level."
      )),
      "expected level message, got {msgs:?}"
    );
    // A level with a non-list element caps the depth
    assert_eq!(
      interpret("PadLeft[{{a, b}, c}, {2, 2}]").unwrap(),
      "PadLeft[{{a, b}, c}, {2, 2}]"
    );
    // wolframscript keeps "level" singular regardless of the count
    assert_eq!(
      interpret("PadLeft[{{a, b}, {c}}, {2, 2, 2}]").unwrap(),
      "PadLeft[{{a, b}, {c}}, {2, 2, 2}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("has only 2 level.")),
      "expected singular level message, got {msgs:?}"
    );
  }
}

mod riffle_specs_and_messages {
  use super::*;

  #[test]
  fn empty_list_separator_is_literal() {
    // Regression: {} used to be ignored instead of riffled in
    assert_eq!(interpret("Riffle[{a, b}, {}]").unwrap(), "{a, {}, b}");
    assert_eq!(interpret("Riffle[{a, b}, {}, 3]").unwrap(), "{a, b, {}}");
  }

  #[test]
  fn scalar_n_trailing_separator() {
    // Regression: the trailing separator cases used to drop the separator
    assert_eq!(interpret("Riffle[{a, b}, x, 3]").unwrap(), "{a, b, x}");
    assert_eq!(
      interpret("Riffle[{a, b, c}, x, 4]").unwrap(),
      "{a, b, c, x}"
    );
    assert_eq!(
      interpret("Riffle[{a, b, c, d}, x, 5]").unwrap(),
      "{a, b, c, d, x}"
    );
    // ... but a longer list places interior separators only
    assert_eq!(
      interpret("Riffle[{a, b, c, d, e}, x, 5]").unwrap(),
      "{a, b, c, d, x, e}"
    );
    // Single-element and empty lists pass through silently
    assert_eq!(interpret("Riffle[{a}, x, 2]").unwrap(), "{a}");
    assert_eq!(interpret("Riffle[{}, x, 3]").unwrap(), "{}");
  }

  #[test]
  fn scalar_n_unsatisfiable_emits_inclen() {
    // n = 1 leaves no room for elements
    assert_eq!(
      interpret("Riffle[{a, b, c, d}, x, 1]").unwrap(),
      "Riffle[{a, b, c, d}, x, 1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Riffle::inclen: The start and end positions and the spacing between riffled elements given in 1 cannot be satisfied for the input list of length 4."
      )),
      "expected inclen message, got {msgs:?}"
    );
    // A list shorter than n - 1 cannot reach position n
    assert_eq!(
      interpret("Riffle[{a, b}, x, 4]").unwrap(),
      "Riffle[{a, b}, x, 4]"
    );
  }

  #[test]
  fn triple_spec_negative_anchors() {
    // Regression: negative imin/imax used to raise a hard error
    assert_eq!(
      interpret("Riffle[{a, b, c, d}, x, {-3, -1, 1}]").unwrap(),
      "{a, b, c, d, x, x, x}"
    );
    assert_eq!(
      interpret("Riffle[{a, b, c, d}, x, {-1, -1, 1}]").unwrap(),
      "{a, b, c, d, x}"
    );
    // Negative step walks the range downward
    assert_eq!(
      interpret("Riffle[{a, b, c}, x, {4, 1, -2}]").unwrap(),
      "{a, x, b, x, c}"
    );
    // An end-anchored range tracks the final output position
    assert_eq!(
      interpret("Riffle[{a, b, c, d}, x, {1, -1, 2}]").unwrap(),
      "{x, a, x, b, x, c, x, d, x}"
    );
    // Degenerate end-anchored range on an empty list stays empty
    assert_eq!(interpret("Riffle[{}, x, {1, -1, 1}]").unwrap(), "{}");
  }

  #[test]
  fn triple_spec_unsatisfiable_emits_inclen() {
    // Regression: unreachable positions silently returned the input
    assert_eq!(
      interpret("Riffle[{a, b, c}, x, {5, 10, 2}]").unwrap(),
      "Riffle[{a, b, c}, x, {5, 10, 2}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Riffle::inclen: The start and end positions and the spacing between riffled elements given in {5, 10, 2} cannot be satisfied for the input list of length 3."
      )),
      "expected inclen message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Riffle[{a, b, c}, x, {1, 7, 3}]").unwrap(),
      "Riffle[{a, b, c}, x, {1, 7, 3}]"
    );
  }

  #[test]
  fn invalid_spec_emits_rspec() {
    // Regression: nonpositive scalars used to raise a hard error
    assert_eq!(
      interpret("Riffle[{a, b, c, d}, x, -2]").unwrap(),
      "Riffle[{a, b, c, d}, x, -2]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Riffle::rspec: The third argument -2 should be a positive integer or a list with three integers."
      )),
      "expected rspec message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Riffle[{a, b, c, d}, x, {3}]").unwrap(),
      "Riffle[{a, b, c, d}, x, {3}]"
    );
    assert_eq!(
      interpret("Riffle[{a, b, c}, x, 1.5]").unwrap(),
      "Riffle[{a, b, c}, x, 1.5]"
    );
  }

  #[test]
  fn zero_positions_and_spacing_messages() {
    assert_eq!(
      interpret("Riffle[{a, b, c}, x, {0, 4, 2}]").unwrap(),
      "Riffle[{a, b, c}, x, {0, 4, 2}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Riffle::sepos: The start and end positions in {0, 4, 2} should be nonzero machine-sized integers."
      )),
      "expected sepos message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Riffle[{a, b, c}, x, {2, 4, 0}]").unwrap(),
      "Riffle[{a, b, c}, x, {2, 4, 0}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Riffle::npos: The spacing between riffled elements given in {2, 4, 0} should be a positive machine-sized integer."
      )),
      "expected npos message, got {msgs:?}"
    );
  }

  #[test]
  fn non_list_subject_emits_listrp() {
    // Regression: atoms and general heads returned unevaluated silently
    assert_eq!(interpret("Riffle[y, x]").unwrap(), "Riffle[y, x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Riffle::listrp: List, SparseArray object or structured array expected at position 1 in Riffle[y, x]."
      )),
      "expected listrp message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Riffle[f[a, b], x]").unwrap(),
      "Riffle[f[a, b], x]"
    );
  }

  #[test]
  fn equal_length_separator_list_interleaves_fully() {
    assert_eq!(
      interpret("Riffle[{a, b, c}, {x, y, z}]").unwrap(),
      "{a, x, b, y, c, z}"
    );
  }
}

mod rotate_specs_and_messages {
  use super::*;

  #[test]
  fn atomic_subject_emits_normal() {
    // Regression: atoms returned unevaluated silently, and RotateRight
    // leaked its RotateLeft[expr, -n] rewrite into the output
    assert_eq!(interpret("RotateLeft[x, 2]").unwrap(), "RotateLeft[x, 2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "RotateLeft::normal: Nonatomic expression expected at position 1 in RotateLeft[x, 2]."
      )),
      "expected normal message, got {msgs:?}"
    );
    assert_eq!(interpret("RotateRight[y, 1]").unwrap(), "RotateRight[y, 1]");
    // The one-argument form keeps its original shape too
    assert_eq!(interpret("RotateLeft[x]").unwrap(), "RotateLeft[x]");
  }

  #[test]
  fn invalid_spec_emits_rspec_displayed_as_list() {
    assert_eq!(
      interpret("RotateLeft[{a, b, c}, x]").unwrap(),
      "RotateLeft[{a, b, c}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    // A scalar spec is displayed wrapped in braces
    assert!(
      msgs.iter().any(|m| m.contains(
        "RotateLeft::rspec: Rotation specification {x} should be a machine-sized integer or list of machine-sized integers."
      )),
      "expected rspec message, got {msgs:?}"
    );
    assert_eq!(
      interpret("RotateLeft[{a, b, c}, 1.5]").unwrap(),
      "RotateLeft[{a, b, c}, 1.5]"
    );
    assert_eq!(
      interpret("RotateLeft[{a, b, c}, {{1}}]").unwrap(),
      "RotateLeft[{a, b, c}, {{1}}]"
    );
    assert_eq!(
      interpret("RotateRight[{a, b, c}, {1, x}]").unwrap(),
      "RotateRight[{a, b, c}, {1, x}]"
    );
  }

  #[test]
  fn deep_spec_on_atoms_emits_rotate_with_stop() {
    // Regression: atoms below a deep spec became unevaluated
    // RotateLeft[atom, n] junk instead of passing through
    assert_eq!(
      interpret("RotateLeft[{a, b, c}, {1, 2}]").unwrap(),
      "{b, c, a}"
    );
    let msgs = woxi::get_captured_messages_raw();
    let rotate_count = msgs
      .iter()
      .filter(|m| {
        m.contains("RotateLeft::rotate: Cannot rotate atomic expression")
      })
      .count();
    // At most three ::rotate messages, then one General::stop
    assert_eq!(rotate_count, 3, "expected 3 rotate messages, got {msgs:?}");
    assert!(
      msgs.iter().any(|m| m.contains(
        "General::stop: Further output of RotateLeft::rotate will be suppressed during this calculation."
      )),
      "expected stop message, got {msgs:?}"
    );
    // Five atoms still emit only three messages
    assert_eq!(
      interpret("RotateLeft[{a, b, c, d, e}, {1, 1}]").unwrap(),
      "{b, c, d, e, a}"
    );
    let msgs = woxi::get_captured_messages_raw();
    let rotate_count = msgs
      .iter()
      .filter(|m| m.contains("RotateLeft::rotate:"))
      .count();
    assert_eq!(rotate_count, 3, "expected 3 rotate messages, got {msgs:?}");
    // A single atom emits one message and no stop
    assert_eq!(
      interpret("RotateLeft[{{a, b}, c}, {1, 1}]").unwrap(),
      "{c, {b, a}}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("RotateLeft::rotate: Cannot rotate atomic expression c.")),
      "expected rotate message for c, got {msgs:?}"
    );
    assert!(
      !msgs.iter().any(|m| m.contains("General::stop")),
      "expected no stop message, got {msgs:?}"
    );
  }

  #[test]
  fn curried_and_association_subjects() {
    // Regression: both used to return unevaluated
    assert_eq!(
      interpret("RotateLeft[h[a, b][c, d], 1]").unwrap(),
      "h[a, b][d, c]"
    );
    assert_eq!(
      interpret("RotateLeft[<|a -> 1, b -> 2|>]").unwrap(),
      "<|b -> 2, a -> 1|>"
    );
    assert_eq!(
      interpret("RotateRight[<|a -> 1, b -> 2, c -> 3|>]").unwrap(),
      "<|c -> 3, a -> 1, b -> 2|>"
    );
    // Deeper shifts rotate association values
    assert_eq!(
      interpret("RotateLeft[<|a -> {1, 2}, b -> {3, 4}|>, {1, 1}]").unwrap(),
      "<|b -> {4, 3}, a -> {2, 1}|>"
    );
  }
}

mod flatten_specs_and_messages {
  use super::*;

  #[test]
  fn zero_level_in_spec_does_not_panic() {
    // Regression: {{0}, {1}} panicked with a usize subtract overflow
    assert_eq!(
      interpret("Flatten[{{a, b}, {c, d}}, {{0}, {1}}]").unwrap(),
      "Flatten[{{a, b}, {c, d}}, {{0}, {1}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Flatten::flpi: Levels to be flattened together in {{0}, {1}} should be lists of positive integers."
      )),
      "expected flpi message, got {msgs:?}"
    );
  }

  #[test]
  fn atomic_subject_emits_normal() {
    // Regression: Flatten[x] silently returned x
    assert_eq!(interpret("Flatten[x]").unwrap(), "Flatten[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Flatten::normal: Nonatomic expression expected at position 1 in Flatten[x]."
      )),
      "expected normal message, got {msgs:?}"
    );
    // Associations are atomic for Flatten
    assert_eq!(
      interpret("Flatten[<|a -> {1, 2}|>]").unwrap(),
      "Flatten[<|a -> {1, 2}|>]"
    );
  }

  #[test]
  fn invalid_level_emits_flev() {
    // Regression: negative and symbolic levels silently returned the input
    assert_eq!(
      interpret("Flatten[{a, b}, -1]").unwrap(),
      "Flatten[{a, b}, -1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Flatten::flev: The level argument -1 in position 2 of Flatten[{a, b}, -1] should be a non-negative integer or Infinity giving the levels to flatten through or a list of lists of levels to flatten together."
      )),
      "expected flev message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Flatten[{a, b}, x]").unwrap(),
      "Flatten[{a, b}, x]"
    );
    assert_eq!(
      interpret("Flatten[{a, b}, 1.5]").unwrap(),
      "Flatten[{a, b}, 1.5]"
    );
  }

  #[test]
  fn spec_exceeding_depth_emits_fldep() {
    // Regression: out-of-depth specs silently returned the input
    assert_eq!(
      interpret("Flatten[{{a, b}, {c, d}}, {{1}, {2}, {3}}]").unwrap(),
      "Flatten[{{a, b}, {c, d}}, {{1}, {2}, {3}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Flatten::fldep: Level 3 specified in {{1}, {2}, {3}} exceeds the levels, 2, which can be flattened together in {{a, b}, {c, d}}."
      )),
      "expected fldep message, got {msgs:?}"
    );
    // The flattenable depth respects the head argument
    assert_eq!(
      interpret("Flatten[{{a, b}, {c, d}}, {{2}, {1}}, f]").unwrap(),
      "Flatten[{{a, b}, {c, d}}, {{2}, {1}}, f]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("exceeds the levels, 0,")),
      "expected fldep with depth 0, got {msgs:?}"
    );
    // Ragged branches cap the depth (and must not be dropped)
    assert_eq!(
      interpret("Flatten[{{a, b}, c}, {{2}, {1}}]").unwrap(),
      "Flatten[{{a, b}, c}, {{2}, {1}}]"
    );
  }

  #[test]
  fn repeated_level_emits_flrep() {
    // Regression: {{1, 1}} silently produced duplicated output
    assert_eq!(
      interpret("Flatten[{{a, b}, {c, d}}, {{1, 1}}]").unwrap(),
      "Flatten[{{a, b}, {c, d}}, {{1, 1}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Flatten::flrep: Level 1 specified in {{1, 1}} should not be repeated."
      )),
      "expected flrep message, got {msgs:?}"
    );
    // Bare-integer specs are displayed in wrapped form
    assert_eq!(
      interpret("Flatten[{{a, b}, {c, d}}, {1, 1}]").unwrap(),
      "Flatten[{{a, b}, {c, d}}, {1, 1}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.contains("Level 1 specified in {{1, 1}}")),
      "expected wrapped spec display, got {msgs:?}"
    );
  }

  #[test]
  fn ragged_permutation_preserves_atoms() {
    // Regression: {{a, b}, c} with spec {{1}} dropped the atom c
    assert_eq!(
      interpret("Flatten[{{a, b}, c}, {{1}}]").unwrap(),
      "{{a, b}, c}"
    );
    assert_eq!(
      interpret("Flatten[{{{a}}, {b}}, {{2}, {1}}]").unwrap(),
      "{{{a}, b}}"
    );
  }

  #[test]
  fn general_heads_transpose() {
    // Regression: permutation specs on non-List heads returned the input
    assert_eq!(
      interpret("Flatten[f[f[a, b], f[c, d]], {{2}, {1}}]").unwrap(),
      "f[f[a, c], f[b, d]]"
    );
    assert_eq!(
      interpret("Flatten[f[f[a], f[b, c]], {{1, 2}}]").unwrap(),
      "f[a, b, c]"
    );
  }

  #[test]
  fn empty_and_bare_integer_specs() {
    // Regression: Flatten[list, {}] stayed unevaluated
    assert_eq!(
      interpret("Flatten[{{a, b}, {c, d}}, {}]").unwrap(),
      "{{a, b}, {c, d}}"
    );
    // A bare-integer list is a single merge group: {2, 1} == {{2, 1}}
    assert_eq!(
      interpret("Flatten[{{a, b}, {c, d}}, {2, 1}]").unwrap(),
      "{a, c, b, d}"
    );
    // A non-symbol head flattens nothing, silently
    assert_eq!(
      interpret("Flatten[{{a, b}, {c, d}}, Infinity, 3]").unwrap(),
      "{{a, b}, {c, d}}"
    );
  }
}

mod position_specs_and_messages {
  use super::*;

  #[test]
  fn heads_and_root_included_by_default() {
    // Regression: Position[f[a, b], _] returned only {{1}, {2}};
    // Heads -> True is the default and the root {} is included
    assert_eq!(
      interpret("Position[f[a, b], _]").unwrap(),
      "{{0}, {1}, {2}, {}}"
    );
    assert_eq!(
      interpret("Position[{{a}}, _]").unwrap(),
      "{{0}, {1, 0}, {1, 1}, {1}, {}}"
    );
    assert_eq!(
      interpret("Position[f[a, b], _, Heads -> False]").unwrap(),
      "{{1}, {2}, {}}"
    );
    // Heads of nested subexpressions match symbol patterns
    assert_eq!(
      interpret("Position[f[a, f[b]], f, Heads -> True]").unwrap(),
      "{{0}, {2, 0}}"
    );
    // Curried heads are reachable through position 0 of position 0
    assert_eq!(
      interpret("Position[h[a, b][c, h[d]], h, Heads -> True]").unwrap(),
      "{{0, 0}, {2, 0}}"
    );
  }

  #[test]
  fn deep_default_level_finds_all_matches() {
    // Regression: the depth-4 match inside a + (1 + x^2)^2 was missed
    assert_eq!(
      interpret("Position[{1 + x^2, 5, x^4, a + (1 + x^2)^2}, x^_]").unwrap(),
      "{{1, 2}, {3}, {4, 2, 1, 2}}"
    );
  }

  #[test]
  fn head_constrained_pattern_uses_real_operator_head() {
    // Regression: Position used a matcher that treated operator nodes
    // (Power, Times, …) as having head Symbol, so `_Symbol` wrongly matched
    // the `x^2`/`y^2` subexpressions and `_Power` matched nothing.
    assert_eq!(
      interpret("Position[x^2 + y^2, _Symbol, Infinity]").unwrap(),
      "{{0}, {1, 0}, {1, 1}, {2, 0}, {2, 1}}"
    );
    assert_eq!(
      interpret("Position[x^2 + y^2, _Power, Infinity]").unwrap(),
      "{{1}, {2}}"
    );
    assert_eq!(
      interpret("Position[f[x^2], _Symbol, Infinity]").unwrap(),
      "{{0}, {1, 0}, {1, 1}}"
    );
    assert_eq!(
      interpret("Position[{x^2, y}, _Symbol, Infinity]").unwrap(),
      "{{0}, {1, 0}, {1, 1}, {2}}"
    );
  }

  #[test]
  fn atomic_subjects() {
    // Regression: Position[x, x] stayed unevaluated
    assert_eq!(interpret("Position[x, x]").unwrap(), "{{}}");
    assert_eq!(interpret("Position[x, y]").unwrap(), "{}");
  }

  #[test]
  fn negative_and_zero_levels() {
    // Regression: negative level specs returned {}
    assert_eq!(
      interpret("Position[{a, b, c}, _, -1]").unwrap(),
      "{{0}, {1}, {2}, {3}}"
    );
    assert_eq!(
      interpret("Position[{{a}, b}, _, {-1}]").unwrap(),
      "{{0}, {1, 0}, {1, 1}, {2}}"
    );
    assert_eq!(interpret("Position[{{a}, b}, _, {-2}]").unwrap(), "{{1}}");
    assert_eq!(interpret("Position[{a, b}, _, {0}]").unwrap(), "{{}}");
    assert_eq!(interpret("Position[{a, b, a}, a, 0]").unwrap(), "{}");
  }

  #[test]
  fn association_positions_use_keys() {
    // Regression: associations stayed unevaluated
    assert_eq!(
      interpret(
        "Position[<|\"a\" -> 1, \"b\" -> 2, \"c\" -> 3, \"d\" -> 4|>, _Integer?PrimeQ]"
      )
      .unwrap(),
      "{{Key[b]}, {Key[c]}}"
    );
    assert_eq!(
      interpret("Position[<|a -> {1, 2}|>, 2]").unwrap(),
      "{{Key[a], 2}}"
    );
    assert_eq!(
      interpret("Position[<|a -> 1, b -> 2|>, _, Heads -> True]").unwrap(),
      "{{0}, {Key[a]}, {Key[b]}, {}}"
    );
  }

  #[test]
  fn max_count_follows_traversal_order() {
    assert_eq!(
      interpret("Position[f[a, b], _, {0, Infinity}, 2]").unwrap(),
      "{{0}, {1}}"
    );
    assert_eq!(interpret("Position[{a, b, a}, a, {1}, 0]").unwrap(), "{}");
    assert_eq!(
      interpret("Position[{a, b, a}, a, {1}, 2, Heads -> False]").unwrap(),
      "{{1}, {3}}"
    );
  }

  #[test]
  fn invalid_level_emits_level_message() {
    // Regression: invalid specs raised a hard evaluation error
    assert_eq!(
      interpret("Position[{a, b, a}, a, x]").unwrap(),
      "Position[{a, b, a}, a, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Position::level: Level specification x is not of the form n, {n} or {m, n}."
      )),
      "expected level message, got {msgs:?}"
    );
  }

  #[test]
  fn invalid_count_emits_innf() {
    assert_eq!(
      interpret("Position[{a, b, a}, a, {1}, -1]").unwrap(),
      "Position[{a, b, a}, a, {1}, -1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Position::innf: Non-negative integer or Infinity expected at position 4 in Position[{a, b, a}, a, {1}, -1]."
      )),
      "expected innf message, got {msgs:?}"
    );
  }
}

mod cases_specs_and_messages {
  use super::*;

  #[test]
  fn negative_levels() {
    // Regression: negative level specs returned {}
    assert_eq!(
      interpret("Cases[{1, {2, {3}}}, _Integer, {-1}]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("Cases[{1, {2, {3}}}, _Integer, {-2, -1}]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn canonical_emission_order() {
    // Regression: the root was emitted before its children
    assert_eq!(
      interpret("Cases[{1, 2, 3}, _, {0, Infinity}]").unwrap(),
      "{1, 2, 3, {1, 2, 3}}"
    );
    assert_eq!(
      interpret("Cases[{a, {b}}, _, {0, Infinity}]").unwrap(),
      "{a, b, {b}, {a, {b}}}"
    );
  }

  #[test]
  fn atomic_subjects_give_empty_list() {
    // Regression: atoms stayed unevaluated
    assert_eq!(interpret("Cases[x, x]").unwrap(), "{}");
    assert_eq!(interpret("Cases[x, _]").unwrap(), "{}");
  }

  #[test]
  fn associations_search_values() {
    // Regression: associations stayed unevaluated
    assert_eq!(
      interpret("Cases[<|a -> 1, b -> 2, c -> x|>, _Integer]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("Cases[<|a -> {1, 2}|>, _Integer, {2}]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn heads_option_after_level_spec() {
    // Regression: a Heads option in the 4th slot raised a hard error
    assert_eq!(
      interpret("Cases[f[a, b], _Symbol, {1}, Heads -> True]").unwrap(),
      "{f, a, b}"
    );
    assert_eq!(
      interpret("Cases[f[a, b], _, {0, Infinity}, Heads -> True]").unwrap(),
      "{f, a, b, f[a, b]}"
    );
    // Curried heads appear at level 1
    assert_eq!(
      interpret("Cases[f[a][b], _, {1}, Heads -> True]").unwrap(),
      "{f[a], b}"
    );
  }

  #[test]
  fn invalid_specs_emit_messages() {
    // Regression: invalid level/count raised hard errors
    assert_eq!(
      interpret("Cases[{1, 2, 3}, _, x]").unwrap(),
      "Cases[{1, 2, 3}, _, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Cases::level: Level specification x is not of the form n, {n} or {m, n}."
      )),
      "expected level message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Cases[{1, 2, 3}, _, {1}, -1]").unwrap(),
      "Cases[{1, 2, 3}, _, {1}, -1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Cases::innf: Non-negative integer or Infinity expected at position 4 in Cases[{1, 2, 3}, _, {1}, -1]."
      )),
      "expected innf message, got {msgs:?}"
    );
  }

  #[test]
  fn rule_expressions_match_structurally() {
    // Regression: Rule subjects never matched Rule patterns
    assert_eq!(
      interpret("Cases[{a -> b, c -> d}, HoldPattern[_ -> _]]").unwrap(),
      "{a -> b, c -> d}"
    );
    assert_eq!(
      interpret("Cases[{a -> 1, b -> 2}, HoldPattern[k_ -> v_] :> v]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(interpret("MatchQ[a -> b, _Rule]").unwrap(), "True");
    assert_eq!(
      interpret("MatchQ[a :> b, HoldPattern[_ :> _]]").unwrap(),
      "True"
    );
  }
}

mod count_delete_cases_specs_and_messages {
  use super::*;

  #[test]
  fn count_root_heads_and_atoms() {
    // Regression: the root was not counted at level 0
    assert_eq!(
      interpret("Count[{a, b, c}, _, {0, Infinity}]").unwrap(),
      "4"
    );
    // Regression: a Heads option used to trip the argument-count check
    assert_eq!(
      interpret("Count[f[a, b], _Symbol, {1}, Heads -> True]").unwrap(),
      "3"
    );
    assert_eq!(interpret("Count[x, x]").unwrap(), "0");
    // General heads at level 0
    assert_eq!(interpret("Count[f[a, b], _, {0}]").unwrap(), "1");
  }

  #[test]
  fn count_associations_and_messages() {
    assert_eq!(
      interpret("Count[<|x -> f[1], y -> 2|>, _Integer, Infinity]").unwrap(),
      "2"
    );
    // Regression: invalid level raised a hard error
    assert_eq!(
      interpret("Count[{1, 2, 3}, _, x]").unwrap(),
      "Count[{1, 2, 3}, _, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Count::level: Level specification x is not of the form n, {n} or {m, n}."
      )),
      "expected level message, got {msgs:?}"
    );
    // A non-option fourth argument emits nonopt
    assert_eq!(
      interpret("Count[{1}, _, {1}, 5]").unwrap(),
      "Count[{1}, _, {1}, 5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Count::nonopt: Options expected (instead of 5) beyond position 3 in Count[{1}, _, {1}, 5]. An option must be a rule or a list of rules."
      )),
      "expected nonopt message, got {msgs:?}"
    );
  }

  #[test]
  fn delete_cases_deep_levels() {
    // Regression: deletions below level 1 were lost when the rebuilt
    // child kept the same length
    assert_eq!(
      interpret("DeleteCases[{1, {2, {3}}}, _Integer, {2}]").unwrap(),
      "{1, {{3}}}"
    );
    assert_eq!(
      interpret("DeleteCases[{{1, a}, {2, b}}, _Integer, 2]").unwrap(),
      "{{a}, {b}}"
    );
    assert_eq!(
      interpret("DeleteCases[{{1, a}, 2}, _Integer, {-1}]").unwrap(),
      "{{a}}"
    );
    assert_eq!(
      interpret("DeleteCases[f[g[1], 2], _Integer, Infinity]").unwrap(),
      "f[g[]]"
    );
  }

  #[test]
  fn delete_cases_subjects() {
    // Regression: general heads and associations stayed unevaluated
    assert_eq!(
      interpret("DeleteCases[f[1, a, 2], _Integer]").unwrap(),
      "f[a]"
    );
    assert_eq!(
      interpret("DeleteCases[<|a -> 1, b -> x|>, _Integer]").unwrap(),
      "<|b -> x|>"
    );
    assert_eq!(
      interpret("DeleteCases[<|a -> 1, b -> 2|>, _Integer, {1}, 1]").unwrap(),
      "<|b -> 2|>"
    );
    // Deleting the root at level 0 yields Sequence[] (displays empty)
    assert_eq!(interpret("DeleteCases[{1, a, 2}, _, {0}]").unwrap(), "");
  }

  #[test]
  fn delete_cases_messages() {
    // Regression: invalid level/count raised hard errors or were ignored
    assert_eq!(
      interpret("DeleteCases[{1, 2, 3}, _, y]").unwrap(),
      "DeleteCases[{1, 2, 3}, _, y]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "DeleteCases::level: Level specification y is not of the form n, {n} or {m, n}."
      )),
      "expected level message, got {msgs:?}"
    );
    assert_eq!(
      interpret("DeleteCases[{1, 2, 3}, _, {1}, -1]").unwrap(),
      "DeleteCases[{1, 2, 3}, _, {1}, -1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "DeleteCases::innf: Non-negative integer or Infinity expected at position 4 in DeleteCases[{1, 2, 3}, _, {1}, -1]."
      )),
      "expected innf message, got {msgs:?}"
    );
  }

  #[test]
  fn delete_cases_count_limits_deletions() {
    assert_eq!(
      interpret("DeleteCases[{1, a, 2, b, 3}, _Integer, Infinity, 2]").unwrap(),
      "{a, b, 3}"
    );
  }
}

mod level_specs_and_messages {
  use super::*;

  #[test]
  fn third_argument_wraps_and_evaluates() {
    // Regression: the wrap head was silently ignored
    assert_eq!(
      interpret("Level[f[a, b], {0, 1}, g]").unwrap(),
      "g[a, b, f[a, b]]"
    );
    assert_eq!(interpret("Level[{a, b}, {1}, Plus]").unwrap(), "a + b");
    assert_eq!(
      interpret("Level[{{1, 2}, {3, 4}}, {2}, Times]").unwrap(),
      "24"
    );
    // Non-symbol heads form curried calls
    assert_eq!(interpret("Level[{a, b}, {1}, 3]").unwrap(), "3[a, b]");
    assert_eq!(interpret("Level[{a, b}, {1}, g[h]]").unwrap(), "g[h][a, b]");
  }

  #[test]
  fn four_argument_form_with_heads() {
    // Regression: the wrap head plus a Heads option emitted ::argt
    assert_eq!(
      interpret("Level[f[a, b], {1}, g, Heads -> True]").unwrap(),
      "g[f, a, b]"
    );
  }

  #[test]
  fn associations_traverse_values() {
    // Regression: associations gave {}
    assert_eq!(
      interpret("Level[<|x -> 1, y -> {2}|>, {1}]").unwrap(),
      "{1, {2}}"
    );
    assert_eq!(
      interpret("Level[<|x -> 1, y -> {2}|>, Infinity]").unwrap(),
      "{1, 2, {2}}"
    );
  }

  #[test]
  fn invalid_spec_emits_level_message() {
    // Regression: invalid specs raised hard errors
    assert_eq!(interpret("Level[{a, b}, x]").unwrap(), "Level[{a, b}, x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Level::level: Level specification x is not of the form n, {n} or {m, n}."
      )),
      "expected level message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Level[{a, b}, {1, 2, 3}]").unwrap(),
      "Level[{a, b}, {1, 2, 3}]"
    );
    assert_eq!(
      interpret("Level[{a, b}, 1.5]").unwrap(),
      "Level[{a, b}, 1.5]"
    );
  }
}

mod extract_specs_and_messages {
  use super::*;

  // A plot extracts from its symbolic Graphics form, as Part does.
  #[test]
  fn extract_from_graphics() {
    assert_eq!(
      interpret("Head[Extract[Plot[x, {x, 0, 1}], 1]]").unwrap(),
      "List"
    );
    assert_eq!(
      interpret("Extract[Graphics[{Point[{0, 0}]}], {1, 1}]").unwrap(),
      "Point[{0, 0}]"
    );
  }

  #[test]
  fn key_and_string_paths() {
    // Regression: Key paths returned unevaluated Part expressions
    assert_eq!(
      interpret("Extract[<|x -> 1, y -> 2|>, {Key[y]}]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Extract[<|x -> {1, 2}|>, {Key[x], 2}]").unwrap(),
      "2"
    );
    assert_eq!(interpret("Extract[<|\"k\" -> 5|>, {\"k\"}]").unwrap(), "5");
    // Integer components index association values
    assert_eq!(interpret("Extract[<|x -> 1, y -> 2|>, {2}]").unwrap(), "2");
  }

  #[test]
  fn missing_key_emits_keyw_and_returns_missing() {
    assert_eq!(
      interpret("Extract[<|x -> 1|>, {Key[z]}]").unwrap(),
      "Missing[KeyAbsent, Key[z]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(
        |m| m.contains("Extract::keyw: Key z does not exist in <|x -> 1|>.")
      ),
      "expected keyw message, got {msgs:?}"
    );
  }

  #[test]
  fn heads_and_atoms() {
    // Regression: position 0 returned unevaluated Part expressions
    assert_eq!(interpret("Extract[x, {0}]").unwrap(), "Symbol");
    assert_eq!(interpret("Extract[5, {0}]").unwrap(), "Integer");
    assert_eq!(interpret("Extract[f[a][b], {0}]").unwrap(), "f[a]");
    assert_eq!(interpret("Extract[f[a][b], {0, 1}]").unwrap(), "a");
    assert_eq!(interpret("Extract[f[a], {0}, Hold]").unwrap(), "Hold[f]");
  }

  #[test]
  fn empty_spec_and_operator_form() {
    // Regression: {} returned the whole expression instead of no parts
    assert_eq!(interpret("Extract[{a, b, c}, {}]").unwrap(), "{}");
    assert_eq!(
      interpret("Extract[{a, b, c}, {{}}]").unwrap(),
      "{{a, b, c}}"
    );
    // Regression: the operator form emitted ::argtu
    assert_eq!(interpret("Extract[{2}][{a, b, c}]").unwrap(), "b");
  }

  #[test]
  fn operator_nodes_decompose() {
    // Regression: paths through Plus/Power nodes failed with ::partd
    assert_eq!(
      interpret("Extract[f[g[1, 2], h[x^2]], {{1, 2}, {2, 1, 1}}]").unwrap(),
      "{2, x}"
    );
    assert_eq!(interpret("Extract[a + b + c, {2}]").unwrap(), "b");
    assert_eq!(interpret("Extract[x^2, {2}]").unwrap(), "2");
  }

  #[test]
  fn wrap_head_evaluates() {
    assert_eq!(interpret("Extract[{{1, 2}}, {{1}}, Total]").unwrap(), "{3}");
  }

  #[test]
  fn bad_paths_emit_messages() {
    // Regression: out-of-range raised a hard error
    assert_eq!(
      interpret("Extract[{a, b, c}, {5}]").unwrap(),
      "Extract[{a, b, c}, {5}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(
        |m| m.contains("Extract::partw: Part 5 of {a, b, c} does not exist.")
      ),
      "expected partw message, got {msgs:?}"
    );
    // partw always reports the first path component
    assert_eq!(
      interpret("Extract[{{a, b}, {c}}, {2, 7}]").unwrap(),
      "Extract[{{a, b}, {c}}, {2, 7}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("Extract::partw: Part 2 of {{a, b}, {c}} does not exist.")),
      "expected partw with first component, got {msgs:?}"
    );
    // Descending below the depth emits partd with the inner path
    assert_eq!(
      interpret("Extract[{a, b}, {{1, 1}}]").unwrap(),
      "Extract[{a, b}, {{1, 1}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Extract::partd: Part specification {1, 1} is longer than depth of object."
      )),
      "expected partd message, got {msgs:?}"
    );
    // Non-position specs emit psl1
    assert_eq!(
      interpret("Extract[{a, b, c}, {x}]").unwrap(),
      "Extract[{a, b, c}, {x}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Extract::psl1: Position specification {x} in Extract[{a, b, c}, {x}] is not applicable."
      )),
      "expected psl1 message, got {msgs:?}"
    );
  }
}

mod flatten_at_specs_and_messages {
  use super::*;

  #[test]
  fn atom_at_position_emits_flatp() {
    // Regression: flattening an atom silently returned the input
    assert_eq!(
      interpret("FlattenAt[{a, {b, c}}, 1]").unwrap(),
      "FlattenAt[{a, {b, c}}, 1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FlattenAt::flatp: Expression a at position {1} of {a, {b, c}} has no parts and cannot be flattened."
      )),
      "expected flatp message, got {msgs:?}"
    );
    // Position 0 reports the head expression
    assert_eq!(
      interpret("FlattenAt[{a, {b, c}}, 0]").unwrap(),
      "FlattenAt[{a, {b, c}}, 0]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FlattenAt::flatp: Expression List at position {0} of {a, {b, c}} has no parts and cannot be flattened."
      )),
      "expected flatp message for head, got {msgs:?}"
    );
  }

  #[test]
  fn out_of_range_emits_partw() {
    // Regression: out-of-range positions silently returned the input
    assert_eq!(
      interpret("FlattenAt[{a, {b}}, 5]").unwrap(),
      "FlattenAt[{a, {b}}, 5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("FlattenAt::partw: Part {5} of {a, {b}} does not exist.")),
      "expected partw message, got {msgs:?}"
    );
    // Deep paths report the full path
    assert_eq!(
      interpret("FlattenAt[{a, {b}}, {2, 5}]").unwrap(),
      "FlattenAt[{a, {b}}, {2, 5}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("FlattenAt::partw: Part {2, 5} of {a, {b}} does not exist.")),
      "expected deep partw message, got {msgs:?}"
    );
    // Atomic subjects and associations are not indexable
    assert_eq!(interpret("FlattenAt[x, 1]").unwrap(), "FlattenAt[x, 1]");
    assert_eq!(
      interpret("FlattenAt[<|x -> {1, 2}|>, 1]").unwrap(),
      "FlattenAt[<|x -> {1, 2}|>, 1]"
    );
  }

  #[test]
  fn multi_position_validation_aborts_on_first_failure() {
    // Regression: valid positions were applied despite invalid siblings
    assert_eq!(
      interpret("FlattenAt[{a, {b}}, {{1}, {2}}]").unwrap(),
      "FlattenAt[{a, {b}}, {{1}, {2}}]"
    );
    assert_eq!(
      interpret("FlattenAt[{a, {b}}, {{2}, {5}}]").unwrap(),
      "FlattenAt[{a, {b}}, {{2}, {5}}]"
    );
  }

  #[test]
  fn non_position_spec_emits_psl() {
    assert_eq!(
      interpret("FlattenAt[{a, b}, x]").unwrap(),
      "FlattenAt[{a, b}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    // The psl message shows the subject, not the full call
    assert!(
      msgs.iter().any(|m| m.contains(
        "FlattenAt::psl: Position specification x in {a, b} is not a machine-sized integer or a list of machine-sized integers."
      )),
      "expected psl message, got {msgs:?}"
    );
    assert_eq!(
      interpret("FlattenAt[{a, b}, 2.5]").unwrap(),
      "FlattenAt[{a, b}, 2.5]"
    );
  }

  #[test]
  fn curried_and_operator_subjects() {
    // Regression: CurriedCall subjects stayed unevaluated
    assert_eq!(
      interpret("FlattenAt[h[a][{b, c}, d], 1]").unwrap(),
      "h[a][b, c, d]"
    );
    // Operator nodes splice their decomposed children
    assert_eq!(interpret("FlattenAt[{a + b, c}, 1]").unwrap(), "{a, b, c}");
  }
}

mod subsets_specs_and_messages {
  use super::*;

  #[test]
  fn infinity_and_range_specs() {
    // Regression: Infinity stayed unevaluated
    assert_eq!(
      interpret("Subsets[{a, b, c}, Infinity]").unwrap(),
      "{{}, {a}, {b}, {c}, {a, b}, {a, c}, {b, c}, {a, b, c}}"
    );
    assert_eq!(
      interpret("Subsets[{a, b, c}, {1, Infinity}]").unwrap(),
      "{{a}, {b}, {c}, {a, b}, {a, c}, {b, c}, {a, b, c}}"
    );
    // Negative step walks the sizes downward
    assert_eq!(
      interpret("Subsets[{a, b, c}, {2, 0, -1}]").unwrap(),
      "{{a, b}, {a, c}, {b, c}, {a}, {b}, {c}, {}}"
    );
  }

  #[test]
  fn general_heads_keep_their_head() {
    // Regression: non-List heads stayed unevaluated
    assert_eq!(
      interpret("Subsets[f[a, b, c], {2}]").unwrap(),
      "{f[a, b], f[a, c], f[b, c]}"
    );
    assert_eq!(
      interpret("Subsets[f[a, b, c], 1]").unwrap(),
      "{f[], f[a], f[b], f[c]}"
    );
  }

  #[test]
  fn take_argument_follows_take_semantics() {
    // Regression: a negative take count returned {}
    assert_eq!(
      interpret("Subsets[{a, b, c}, {2}, -1]").unwrap(),
      "{{b, c}}"
    );
    assert_eq!(interpret("Subsets[{a, b, c}, {2}, None]").unwrap(), "{}");
    // Clipped sequences warn but still return the available part
    assert_eq!(
      interpret("Subsets[{a, b, c}, {2}, 10]").unwrap(),
      "{{a, b}, {a, c}, {b, c}}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Subsets::take: Warning: not all elements were found when attempting to take the sequence {1, 10, 1} from Subsets[{a, b, c}, {2}], which has length 3."
      )),
      "expected take warning, got {msgs:?}"
    );
    assert_eq!(interpret("Subsets[{a, b, c}, {2}, {10}]").unwrap(), "{}");
  }

  #[test]
  fn invalid_specs_emit_messages() {
    // Regression: -1 returned {{}} silently
    assert_eq!(
      interpret("Subsets[{a, b, c}, -1]").unwrap(),
      "Subsets[{a, b, c}, -1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Subsets::nninfseq: Position 2 of Subsets[{a, b, c}, -1] must be All, Infinity, nmax, {nmin}, {nmin, nmax} or {nmin, nmax, dn}, where nmin is a non-negative integer, nmax is a non-negative integer or Infinity, and dn is a nonzero integer."
      )),
      "expected nninfseq message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Subsets[{a, b, c}, {2}, x]").unwrap(),
      "Subsets[{a, b, c}, {2}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Subsets::seq: Position 3 of Subsets[{a, b, c}, {2}, x] must be All, None, m, {m}, {m, n} or {m, n, s}, where m and n are integers and s is a nonzero integer."
      )),
      "expected seq message, got {msgs:?}"
    );
    assert_eq!(interpret("Subsets[x, 2]").unwrap(), "Subsets[x, 2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Subsets::normal: Nonatomic expression expected at position 1 in Subsets[x, 2]."
      )),
      "expected normal message, got {msgs:?}"
    );
  }
}

mod permutations_specs_and_messages {
  use super::*;

  #[test]
  fn invalid_specs_emit_nninfseq() {
    // Regression: -1 and symbols silently returned all permutations
    assert_eq!(
      interpret("Permutations[{a, b, c}, -1]").unwrap(),
      "Permutations[{a, b, c}, -1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Permutations::nninfseq: Position 2 of Permutations[{a, b, c}, -1] must be All, Infinity, nmax, {nmin}, {nmin, nmax} or {nmin, nmax, dn}, where nmin is a non-negative integer, nmax is a non-negative integer or Infinity, and dn is a nonzero integer."
      )),
      "expected nninfseq message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Permutations[{a, b, c}, x]").unwrap(),
      "Permutations[{a, b, c}, x]"
    );
  }

  #[test]
  fn atomic_subjects_emit_normal() {
    assert_eq!(interpret("Permutations[x]").unwrap(), "Permutations[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Permutations::normal: Nonatomic expression expected at position 1 in Permutations[x]."
      )),
      "expected normal message, got {msgs:?}"
    );
    assert_eq!(interpret("Permutations[3]").unwrap(), "Permutations[3]");
  }

  #[test]
  fn general_heads_keep_their_head() {
    // Regression: non-List heads stayed unevaluated
    assert_eq!(
      interpret("Permutations[f[a, b, c], {2}]").unwrap(),
      "{f[a, b], f[a, c], f[b, a], f[b, c], f[c, a], f[c, b]}"
    );
  }

  #[test]
  fn step_and_infinity_specs() {
    // Regression: step specs returned all permutations
    assert_eq!(
      interpret("Permutations[{a, b, c}, {0, 3, 2}]").unwrap(),
      "{{}, {a, b}, {a, c}, {b, a}, {b, c}, {c, a}, {c, b}}"
    );
    assert_eq!(
      interpret("Permutations[{a, b, c}, {3, 0, -2}]").unwrap(),
      "{{a, b, c}, {a, c, b}, {b, a, c}, {b, c, a}, {c, a, b}, {c, b, a}, {a}, {b}, {c}}"
    );
    assert_eq!(
      interpret("Permutations[{a, b, c}, {1, Infinity}]").unwrap(),
      "{{a}, {b}, {c}, {a, b}, {a, c}, {b, a}, {b, c}, {c, a}, {c, b}, {a, b, c}, {a, c, b}, {b, a, c}, {b, c, a}, {c, a, b}, {c, b, a}}"
    );
  }

  fn refused(input: &str, message: &str) {
    assert_eq!(interpret(input).unwrap(), input);
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m == message),
      "expected {message:?}, got {msgs:?}"
    );
  }

  #[test]
  fn twenty_one_distinct_elements_emit_fac() {
    // Regression (nightly fuzz OOM): Permutations[Range[504]] tried to
    // enumerate all 504! permutations.
    refused(
      "Permutations[{a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u}]",
      "Permutations::fac: In Permutations[{a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u}] there are at least 21 distinct elements in the input list, and the requested permutation lengths include one that is at least 21. The result cannot be computed because it has length at least 21 factorial, which is not a machine integer.",
    );
  }

  #[test]
  fn non_machine_length_emits_len_with_the_exact_count() {
    // 25!/5!, below the ::fac threshold since every length is 20.
    refused(
      "Permutations[{a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v, w, x, y}, {20}]",
      "Permutations::len: Permutations[{a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v, w, x, y}, {20}] cannot be computed because its length is 129260083694424883200000, which is not a machine integer.",
    );
    // Repeated elements count distinct permutations only, summed over the
    // requested lengths: 20 distinct elements, one of them three times.
    refused(
      "Permutations[{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 1, 1}, {20, 21}]",
      "Permutations::len: Permutations[{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 1, 1}, {20, 21}] cannot be computed because its length is 282216632948490240000, which is not a machine integer.",
    );
  }

  #[test]
  fn oversized_machine_length_emits_toobig() {
    refused(
      "Permutations[{a, b, c, d, e, f, g, h, i, j, k}]",
      "Permutations::toobig: Insufficient memory available to evaluate Permutations[{a, b, c, d, e, f, g, h, i, j, k}].",
    );
  }

  #[test]
  fn multiset_lengths_count_distinct_permutations() {
    assert_eq!(
      interpret("Length[Permutations[{a, a, b, c}, {0, 3}]]").unwrap(),
      "23"
    );
    assert_eq!(
      interpret("Length[Permutations[{a, a, a, b, b}]]").unwrap(),
      "10"
    );
  }
}

mod tuples_specs_and_messages {
  use super::*;

  #[test]
  fn array_shape_specs() {
    // Regression: Tuples[list, {n1, n2, ...}] stayed unevaluated
    assert_eq!(
      interpret("Tuples[{a, b}, {2, 2}]").unwrap(),
      "{{{a, a}, {a, a}}, {{a, a}, {a, b}}, {{a, a}, {b, a}}, {{a, a}, {b, b}}, {{a, b}, {a, a}}, {{a, b}, {a, b}}, {{a, b}, {b, a}}, {{a, b}, {b, b}}, {{b, a}, {a, a}}, {{b, a}, {a, b}}, {{b, a}, {b, a}}, {{b, a}, {b, b}}, {{b, b}, {a, a}}, {{b, b}, {a, b}}, {{b, b}, {b, a}}, {{b, b}, {b, b}}}"
    );
    // The subject's head is applied at every level of the array
    assert_eq!(
      interpret("Tuples[g[a, b], {2, 2}]").unwrap(),
      "{g[g[a, a], g[a, a]], g[g[a, a], g[a, b]], g[g[a, a], g[b, a]], g[g[a, a], g[b, b]], g[g[a, b], g[a, a]], g[g[a, b], g[a, b]], g[g[a, b], g[b, a]], g[g[a, b], g[b, b]], g[g[b, a], g[a, a]], g[g[b, a], g[a, b]], g[g[b, a], g[b, a]], g[g[b, a], g[b, b]], g[g[b, b], g[a, a]], g[g[b, b], g[a, b]], g[g[b, b], g[b, a]], g[g[b, b], g[b, b]]}"
    );
    assert_eq!(interpret("Tuples[{a, b}, {2, 0}]").unwrap(), "{{{}, {}}}");
    assert_eq!(interpret("Tuples[{a, b}, {0}]").unwrap(), "{{}}");
    // An empty shape yields the bare elements
    assert_eq!(interpret("Tuples[{a, b}, {}]").unwrap(), "{a, b}");
    assert_eq!(interpret("Tuples[g[a, b], {}]").unwrap(), "{a, b}");
  }

  #[test]
  fn invalid_specs_emit_ilsmn() {
    // Regression: invalid specs silently returned unevaluated without a message
    assert_eq!(
      interpret("Tuples[{a, b}, -1]").unwrap(),
      "Tuples[{a, b}, -1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Tuples::ilsmn: Single or list of non-negative machine-sized integers expected at position 2 of Tuples[{a, b}, -1]."
      )),
      "expected ilsmn message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Tuples[{a, b}, 2.0]").unwrap(),
      "Tuples[{a, b}, 2.]"
    );
    assert_eq!(interpret("Tuples[{a, b}, x]").unwrap(), "Tuples[{a, b}, x]");
    assert_eq!(
      interpret("Tuples[{a, b}, {2, -1}]").unwrap(),
      "Tuples[{a, b}, {2, -1}]"
    );
  }

  #[test]
  fn atomic_subjects_emit_normal() {
    assert_eq!(interpret("Tuples[x]").unwrap(), "Tuples[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Tuples::normal: Nonatomic expression expected at position 1 in Tuples[x]."
      )),
      "expected normal message, got {msgs:?}"
    );
    assert_eq!(interpret("Tuples[x, 2]").unwrap(), "Tuples[x, 2]");
    // Atomic elements in the one-argument form report their {1, i} position
    assert_eq!(interpret("Tuples[{a, b}]").unwrap(), "Tuples[{a, b}]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Tuples::normal: Nonatomic expression expected at position {1, 1} in Tuples[{a, b}]."
      )),
      "expected positional normal message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Tuples[{{a, b}, c}]").unwrap(),
      "Tuples[{{a, b}, c}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Tuples::normal: Nonatomic expression expected at position {1, 2} in Tuples[{{a, b}, c}]."
      )),
      "expected positional normal message, got {msgs:?}"
    );
  }

  #[test]
  fn outer_head_determines_tuple_head() {
    // Regression: non-List outer heads stayed unevaluated
    assert_eq!(
      interpret("Tuples[h[g[a, b], g[c]]]").unwrap(),
      "{h[a, c], h[b, c]}"
    );
  }
}

mod partition_specs_and_messages {
  use super::*;

  #[test]
  fn general_heads_are_partitioned() {
    // Regression: non-List heads wrongly emitted Partition::npart
    assert_eq!(
      interpret("Partition[f[a, b, c, d], 2]").unwrap(),
      "f[f[a, b], f[c, d]]"
    );
    assert_eq!(
      interpret("Partition[f[a, b, c, d, e], 2, 1]").unwrap(),
      "f[f[a, b], f[b, c], f[c, d], f[d, e]]"
    );
    assert_eq!(
      interpret("Partition[f[a, b, c], UpTo[2]]").unwrap(),
      "f[f[a, b], f[c]]"
    );
    assert_eq!(
      interpret("Partition[f[a, b, c, d, e], 3, 1, {1, 1}]").unwrap(),
      "f[f[a, b, c], f[b, c, d], f[c, d, e], f[d, e, a], f[e, a, b]]"
    );
    assert_eq!(
      interpret("Partition[f[a, b, c, d, e], 3, 1, {1, 1}, x]").unwrap(),
      "f[f[a, b, c], f[b, c, d], f[c, d, e], f[d, e, x], f[e, x, x]]"
    );
  }

  #[test]
  fn invalid_sizes_emit_ilsmp() {
    // Regression: Partition[{a, b, c}, 0] raised a hard evaluation error
    assert_eq!(
      interpret("Partition[{a, b, c}, 0]").unwrap(),
      "Partition[{a, b, c}, 0]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Partition::ilsmp: Single or list of positive machine-sized integers expected at position 2 of Partition[{a, b, c}, 0]."
      )),
      "expected ilsmp message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Partition[{a, b, c}, -1]").unwrap(),
      "Partition[{a, b, c}, -1]"
    );
    assert_eq!(
      interpret("Partition[{a, b, c}, x]").unwrap(),
      "Partition[{a, b, c}, x]"
    );
    assert_eq!(
      interpret("Partition[{a, b, c, d}, {2, 0}]").unwrap(),
      "Partition[{a, b, c, d}, {2, 0}]"
    );
  }

  #[test]
  fn invalid_offsets_emit_ilsmp_at_position_3() {
    // Regression: Partition[{a, b, c}, 2, 0] raised a hard evaluation error
    assert_eq!(
      interpret("Partition[{a, b, c}, 2, 0]").unwrap(),
      "Partition[{a, b, c}, 2, 0]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Partition::ilsmp: Single or list of positive machine-sized integers expected at position 3 of Partition[{a, b, c}, 2, 0]."
      )),
      "expected ilsmp message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Partition[{a, b, c}, 2, x]").unwrap(),
      "Partition[{a, b, c}, 2, x]"
    );
    assert_eq!(
      interpret("Partition[{{a, b}, {c, d}}, {2, 2}, 0]").unwrap(),
      "Partition[{{a, b}, {c, d}}, {2, 2}, 0]"
    );
  }

  #[test]
  fn atoms_emit_npart_before_size_checks() {
    assert_eq!(interpret("Partition[x, 0]").unwrap(), "Partition[x, 0]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("Partition::npart: The expression x cannot be partitioned.")),
      "expected npart message, got {msgs:?}"
    );
  }

  #[test]
  fn invalid_upto_messages_show_the_inner_value() {
    assert_eq!(
      interpret("Partition[{a, b, c}, UpTo[0]]").unwrap(),
      "Partition[{a, b, c}, UpTo[0]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Partition::ilsmp: Single or list of positive machine-sized integers expected at position 2 of Partition[{a, b, c}, 0]."
      )),
      "expected ilsmp message with unwrapped UpTo, got {msgs:?}"
    );
  }
}

mod take_drop_upto_specs_and_messages {
  use super::*;

  #[test]
  fn upto_range_endpoints_clamp_to_length() {
    // Regression: UpTo inside {m, n} / {m, n, s} specs stayed unevaluated
    assert_eq!(
      interpret("Take[{a, b, c, d}, {2, UpTo[9]}]").unwrap(),
      "{b, c, d}"
    );
    assert_eq!(
      interpret("Take[{a, b, c, d, e, f}, {2, UpTo[9], 2}]").unwrap(),
      "{b, d, f}"
    );
    assert_eq!(interpret("Take[{a, b, c}, {UpTo[5], 3}]").unwrap(), "{c}");
    assert_eq!(
      interpret("Drop[{a, b, c, d}, {2, UpTo[9]}]").unwrap(),
      "{a}"
    );
    assert_eq!(
      interpret("Drop[{a, b, c, d, e, f}, {2, UpTo[9], 2}]").unwrap(),
      "{a, c, e}"
    );
    assert_eq!(
      interpret("Take[{{a, b, c}, {d, e, f}}, 2, UpTo[2]]").unwrap(),
      "{{a, b}, {d, e}}"
    );
  }

  #[test]
  fn upto_infinity_is_a_valid_count() {
    assert_eq!(
      interpret("Take[{a, b, c}, UpTo[Infinity]]").unwrap(),
      "{a, b, c}"
    );
    assert_eq!(interpret("Drop[{a, b, c}, UpTo[Infinity]]").unwrap(), "{}");
  }

  #[test]
  fn invalid_specs_emit_seqs() {
    // Regression: invalid specs silently returned unevaluated
    assert_eq!(
      interpret("Take[{a, b, c}, x]").unwrap(),
      "Take[{a, b, c}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Take::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in Take[{a, b, c}, x]."
      )),
      "expected seqs message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Drop[{a, b, c}, x]").unwrap(),
      "Drop[{a, b, c}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Drop::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in Drop[{a, b, c}, x]."
      )),
      "expected seqs message, got {msgs:?}"
    );
    // Zero step, reals, and a single-element UpTo list are invalid
    assert_eq!(
      interpret("Take[{a, b, c}, {1, 3, 0}]").unwrap(),
      "Take[{a, b, c}, {1, 3, 0}]"
    );
    assert_eq!(
      interpret("Drop[{a, b, c}, {1, 3, 0}]").unwrap(),
      "Drop[{a, b, c}, {1, 3, 0}]"
    );
    assert_eq!(
      interpret("Take[{a, b, c}, 2.5]").unwrap(),
      "Take[{a, b, c}, 2.5]"
    );
    assert_eq!(
      interpret("Take[{a, b, c}, {UpTo[2]}]").unwrap(),
      "Take[{a, b, c}, {UpTo[2]}]"
    );
  }

  #[test]
  fn invalid_specs_in_later_arguments_name_their_position() {
    assert_eq!(
      interpret("Take[{{a, b, c}, {d, e, f}}, 2, x]").unwrap(),
      "Take[{{a, b, c}, {d, e, f}}, 2, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Take::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 3 in Take[{{a, b, c}, {d, e, f}}, 2, x]."
      )),
      "expected position-3 seqs message, got {msgs:?}"
    );
  }

  #[test]
  fn upto_validates_its_argument() {
    // Regression: UpTo[-1] and UpTo[1.5] silently stayed symbolic
    assert_eq!(interpret("UpTo[-1]").unwrap(), "UpTo[-1]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "UpTo::innf: Non-negative integer or Infinity expected at position 1 in UpTo[-1]."
      )),
      "expected innf message, got {msgs:?}"
    );
    assert_eq!(interpret("UpTo[1.5]").unwrap(), "UpTo[1.5]");
    // A symbolic argument is not validated
    assert_eq!(interpret("UpTo[x]").unwrap(), "UpTo[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      !msgs.iter().any(|m| m.contains("UpTo::innf")),
      "UpTo[x] must not emit innf, got {msgs:?}"
    );
    // Inside Take, the UpTo argument message precedes Take::seqs
    assert_eq!(
      interpret("Take[{a, b, c}, UpTo[-1]]").unwrap(),
      "Take[{a, b, c}, UpTo[-1]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("UpTo::innf"))
        && msgs.iter().any(|m| m.contains(
          "Take::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in Take[{a, b, c}, UpTo[-1]]."
        )),
      "expected innf followed by seqs, got {msgs:?}"
    );
  }
}

mod first_last_rest_most_messages {
  use super::*;

  #[test]
  fn empty_subjects_emit_tagged_messages() {
    // Regression: messages lacked the Tag::name prefix, and Most[{}]
    // raised a hard error
    assert_eq!(interpret("First[{}]").unwrap(), "First[{}]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("First::nofirst: {} has zero length and no first element.")),
      "expected nofirst message, got {msgs:?}"
    );
    assert_eq!(interpret("Last[{}]").unwrap(), "Last[{}]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m
          .contains("Last::nolast: {} has zero length and no last element.")),
      "expected nolast message, got {msgs:?}"
    );
    assert_eq!(interpret("Rest[{}]").unwrap(), "Rest[{}]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Rest::norest: Cannot take Rest of expression {} with length zero."
      )),
      "expected norest message, got {msgs:?}"
    );
    assert_eq!(interpret("Most[{}]").unwrap(), "Most[{}]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Most::nomost: Cannot take Most of expression {} with length zero."
      )),
      "expected nomost message, got {msgs:?}"
    );
    // General heads and empty associations use the same messages
    assert_eq!(interpret("First[f[]]").unwrap(), "First[f[]]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("First::nofirst: f[] has zero length and no first element.")),
      "expected nofirst message for f[], got {msgs:?}"
    );
    assert_eq!(interpret("First[<||>]").unwrap(), "First[<||>]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "First::nofirst: <||> has zero length and no first element."
      )),
      "expected nofirst message for <||>, got {msgs:?}"
    );
  }

  #[test]
  fn atomic_subjects_emit_normal() {
    // Regression: atoms returned silently (First/Last/Most) or raised a
    // hard error (Rest)
    for f in ["First", "Last", "Rest", "Most"] {
      let input = format!("{f}[x]");
      assert_eq!(interpret(&input).unwrap(), input);
      let msgs = woxi::get_captured_messages_raw();
      let expected = format!(
        "{f}::normal: Nonatomic expression expected at position 1 in {f}[x]."
      );
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?}, got {msgs:?}"
      );
    }
    // Strings are atoms and display unquoted in the message
    assert_eq!(interpret("First[\"abc\"]").unwrap(), "First[abc]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "First::normal: Nonatomic expression expected at position 1 in First[abc]."
      )),
      "expected normal message for string, got {msgs:?}"
    );
  }

  #[test]
  fn defaults_suppress_messages() {
    assert_eq!(interpret("First[x, d]").unwrap(), "d");
    assert_eq!(interpret("Last[x, d]").unwrap(), "d");
    assert_eq!(interpret("First[{}, d]").unwrap(), "d");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.is_empty(),
      "default form must not emit messages, got {msgs:?}"
    );
  }

  #[test]
  fn rest_and_most_work_on_associations() {
    // Regression: Rest raised a hard error, Most returned unevaluated
    assert_eq!(interpret("Rest[<|a -> 1, b -> 2|>]").unwrap(), "<|b -> 2|>");
    assert_eq!(interpret("Most[<|a -> 1, b -> 2|>]").unwrap(), "<|a -> 1|>");
  }
}

mod canonical_order_and_set_operations {
  use super::*;

  #[test]
  fn equal_numerics_tie_break_by_type() {
    // Regression: Sort/Order treated numerically equal Integer/Real/
    // Rational atoms as fully equal
    assert_eq!(interpret("Sort[{1.0, 1}]").unwrap(), "{1, 1.}");
    assert_eq!(interpret("Sort[{3/2, 1.5}]").unwrap(), "{1.5, 3/2}");
    assert_eq!(
      interpret("Sort[{1., 1, 3/2, 1.5, 0}]").unwrap(),
      "{0, 1, 1., 1.5, 3/2}"
    );
    assert_eq!(interpret("Order[1., 1]").unwrap(), "-1");
    assert_eq!(interpret("Order[1.5, 3/2]").unwrap(), "1");
    assert_eq!(interpret("Union[{1.0, 1}]").unwrap(), "{1, 1.}");
    assert_eq!(
      interpret("Union[{1.0, 1}, SameTest -> Equal]").unwrap(),
      "{1}"
    );
  }

  #[test]
  fn string_collation_matches_wolfram() {
    // Regression: plain Sort used codepoint order for Nordic letters and
    // let a case difference outrank the whole-string comparison
    assert_eq!(interpret("Sort[{\"ä\", \"å\"}]").unwrap(), "{å, ä}");
    assert_eq!(
      interpret("Sort[{\"MathML\", \"MAT\"}]").unwrap(),
      "{MAT, MathML}"
    );
    assert_eq!(
      interpret("Sort[{\"ab\", \"aB\", \"Ab\", \"AB\"}]").unwrap(),
      "{ab, aB, Ab, AB}"
    );
  }

  #[test]
  fn set_operations_validate_subjects() {
    // Regression: atoms produced {} or wrong values instead of messages
    assert_eq!(interpret("Union[x, {a}]").unwrap(), "Union[x, {a}]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Union::normal: Nonatomic expression expected at position 1 in Union[x, {a}]."
      )),
      "expected normal message, got {msgs:?}"
    );
    assert_eq!(interpret("Union[{a}, x]").unwrap(), "Union[{a}, x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.contains("position 2 in Union[{a}, x]")),
      "expected position-2 normal message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Intersection[x, {a}]").unwrap(),
      "Intersection[x, {a}]"
    );
    assert_eq!(
      interpret("Complement[x, {a}]").unwrap(),
      "Complement[x, {a}]"
    );
  }

  #[test]
  fn set_operations_validate_heads() {
    assert_eq!(interpret("Union[{a}, f[b]]").unwrap(), "Union[{a}, f[b]]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Union::heads: Heads f and List at positions 2 and 1 are expected to be the same."
      )),
      "expected heads message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Complement[f[a, b], g[b]]").unwrap(),
      "Complement[f[a, b], g[b]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Complement::heads: Heads g and f at positions 2 and 1 are expected to be the same."
      )),
      "expected heads message, got {msgs:?}"
    );
  }

  #[test]
  fn set_operations_keep_general_heads() {
    // Regression: non-List heads returned {} or dropped elements
    assert_eq!(interpret("Union[f[b, a], f[c]]").unwrap(), "f[a, b, c]");
    assert_eq!(interpret("Intersection[f[b, a], f[a]]").unwrap(), "f[a]");
    assert_eq!(
      interpret("Complement[f[b, a, c], f[a]]").unwrap(),
      "f[b, c]"
    );
  }

  #[test]
  fn complement_sorts_numerically() {
    // Regression: Complement sorted by string representation, putting
    // 10 before 2
    assert_eq!(
      interpret("Complement[{10, 9, 2}, {}]").unwrap(),
      "{2, 9, 10}"
    );
  }

  #[test]
  fn reverse_and_ordering_emit_normal_for_atoms() {
    assert_eq!(interpret("Reverse[x]").unwrap(), "Reverse[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Reverse::normal: Nonatomic expression expected at position 1 in Reverse[x]."
      )),
      "expected normal message, got {msgs:?}"
    );
    assert_eq!(interpret("Ordering[x]").unwrap(), "Ordering[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Ordering::normal: Nonatomic expression expected at position 1 in Ordering[x]."
      )),
      "expected normal message, got {msgs:?}"
    );
    // Ordering works on general heads
    assert_eq!(interpret("Ordering[f[c, a, b]]").unwrap(), "{2, 3, 1}");
  }
}

mod gather_split_tally_messages {
  use super::*;

  #[test]
  fn gather_family_emits_list_for_non_lists() {
    // Regression: Gather/GatherBy raised hard errors, Tally was silent
    assert_eq!(interpret("Gather[x]").unwrap(), "Gather[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("Gather::list: List expected at position 1 in Gather[x].")),
      "expected list message, got {msgs:?}"
    );
    // Unlike Split, Gather and Tally reject general heads too
    assert_eq!(
      interpret("Gather[f[a, a, b]]").unwrap(),
      "Gather[f[a, a, b]]"
    );
    assert_eq!(interpret("Tally[x]").unwrap(), "Tally[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m
          .contains("Tally::listrp: List, SparseArray object or structured array expected at position 1 in Tally[x].")),
      "expected list message, got {msgs:?}"
    );
    assert_eq!(interpret("Tally[f[a, b, a]]").unwrap(), "Tally[f[a, b, a]]");
    assert_eq!(interpret("GatherBy[x, g]").unwrap(), "GatherBy[x, g]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "GatherBy::list: List expected at position 1 in GatherBy[x, g]."
      )),
      "expected list message, got {msgs:?}"
    );
  }

  #[test]
  fn split_works_on_general_heads() {
    // Regression: non-List heads raised a hard error
    assert_eq!(interpret("Split[f[a, a, b]]").unwrap(), "f[f[a, a], f[b]]");
    assert_eq!(
      interpret("Split[f[a, a, b], SameQ]").unwrap(),
      "f[f[a, a], f[b]]"
    );
  }

  #[test]
  fn split_emits_normal_for_atoms() {
    assert_eq!(interpret("Split[x]").unwrap(), "Split[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Split::normal: Nonatomic expression expected at position 1 in Split[x]."
      )),
      "expected normal message, got {msgs:?}"
    );
    assert_eq!(interpret("Split[x, SameQ]").unwrap(), "Split[x, SameQ]");
    // SplitBy delegates to Split, so the message shows the desugared test
    assert_eq!(interpret("SplitBy[x, g]").unwrap(), "SplitBy[x, g]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Split::normal: Nonatomic expression expected at position 1 in Split[x, g[#1] === g[#2] & ]."
      )),
      "expected desugared normal message, got {msgs:?}"
    );
  }

  #[test]
  fn accumulate_emits_normal_for_atoms() {
    assert_eq!(interpret("Accumulate[x]").unwrap(), "Accumulate[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Accumulate::normal: Nonatomic expression expected at position 1 in Accumulate[x]."
      )),
      "expected normal message, got {msgs:?}"
    );
    // Differences stays silent on atoms in wolframscript
    assert_eq!(interpret("Differences[x]").unwrap(), "Differences[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.is_empty(),
      "Differences[x] must stay silent, got {msgs:?}"
    );
  }
}

mod nest_array_range_messages {
  use super::*;

  #[test]
  fn nest_family_emits_intnm() {
    // Regression: Nest/NestList raised hard errors for negative counts
    // and were silent for non-integer counts
    assert_eq!(interpret("Nest[f, x, -1]").unwrap(), "Nest[f, x, -1]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Nest::intnm: Non-negative machine-sized integer expected at position 3 in Nest[f, x, -1]."
      )),
      "expected intnm message, got {msgs:?}"
    );
    assert_eq!(
      interpret("NestList[f, x, -1]").unwrap(),
      "NestList[f, x, -1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "NestList::intnm: Non-negative machine-sized integer expected at position 3 in NestList[f, x, -1]."
      )),
      "expected intnm message, got {msgs:?}"
    );
    assert_eq!(interpret("Nest[f, x, 2.5]").unwrap(), "Nest[f, x, 2.5]");
    // Nest rejects Infinity, unlike FixedPoint
    assert_eq!(
      interpret("Nest[f, x, Infinity]").unwrap(),
      "Nest[f, x, Infinity]"
    );
  }

  #[test]
  fn fixed_point_emits_intnm_but_accepts_infinity() {
    // Regression: FixedPoint[f, x, -1] silently returned x
    assert_eq!(
      interpret("FixedPoint[f, x, -1]").unwrap(),
      "FixedPoint[f, x, -1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FixedPoint::intnm: Non-negative machine-sized integer expected at position 3 in FixedPoint[f, x, -1]."
      )),
      "expected intnm message, got {msgs:?}"
    );
    assert_eq!(
      interpret("FixedPoint[Function[x, Floor[x/2]], 100, Infinity]").unwrap(),
      "0"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.is_empty(),
      "FixedPoint with Infinity must stay silent, got {msgs:?}"
    );
  }

  #[test]
  fn range_zero_step_emits_range_message() {
    // Regression: zero steps raised hard errors
    assert_eq!(interpret("Range[1, 5, 0]").unwrap(), "Range[1, 5, 0]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Range::range: Range specification in Range[1, 5, 0] does not have appropriate bounds."
      )),
      "expected range message, got {msgs:?}"
    );
    assert_eq!(
      interpret("Range[1.0, 5.0, 0.0]").unwrap(),
      "Range[1., 5., 0.]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Range::range: Range specification in Range[1., 5., 0.] does not have appropriate bounds."
      )),
      "expected range message for reals, got {msgs:?}"
    );
  }

  #[test]
  fn array_invalid_specs_emit_ilsmn() {
    // Regression: Array[f, -1] returned {} and Array[f, {2, -1}]
    // returned {{}, {}}
    for bad in [
      "Array[f, -1]",
      "Array[f, 2.5]",
      "Array[f, m]",
      "Array[f, {2, -1}]",
    ] {
      assert_eq!(interpret(bad).unwrap(), bad);
    }
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Array::ilsmn: Single or list of non-negative machine-sized integers expected at position 2 of Array[f, {2, -1}]."
      )),
      "expected ilsmn message, got {msgs:?}"
    );
    // Valid forms still work
    assert_eq!(interpret("Array[f, 0]").unwrap(), "{}");
    assert_eq!(interpret("Array[f, 3, 0]").unwrap(), "{f[0], f[1], f[2]}");
  }
}

mod quantifier_semantics {
  use super::*;

  #[test]
  fn symbolic_predicates_stay_symbolic() {
    // Regression: AllTrue[{a, b}, f] wrongly returned False (and
    // AnyTrue False / NoneTrue True) instead of the symbolic combination
    assert_eq!(interpret("AllTrue[{a, b}, f]").unwrap(), "f[a] && f[b]");
    assert_eq!(interpret("AnyTrue[{a, b}, f]").unwrap(), "f[a] || f[b]");
    assert_eq!(interpret("NoneTrue[{a, b}, f]").unwrap(), "Nor[f[a], f[b]]");
  }

  #[test]
  fn atoms_yield_vacuous_results() {
    // Regression: atoms returned unevaluated; wolframscript treats them
    // as having no level-1 elements
    assert_eq!(interpret("AllTrue[x, EvenQ]").unwrap(), "True");
    assert_eq!(interpret("AnyTrue[x, EvenQ]").unwrap(), "False");
    assert_eq!(interpret("NoneTrue[x, EvenQ]").unwrap(), "True");
  }

  #[test]
  fn general_heads_are_traversed() {
    // Regression: non-List heads returned unevaluated
    assert_eq!(interpret("AllTrue[f[2, 4], EvenQ]").unwrap(), "True");
    assert_eq!(interpret("AnyTrue[f[1, 2], EvenQ]").unwrap(), "True");
    assert_eq!(interpret("NoneTrue[f[1, 3], EvenQ]").unwrap(), "True");
  }

  #[test]
  fn level_argument_selects_exact_level() {
    // Regression: the three-argument form was rejected with ::argrx
    assert_eq!(
      interpret("AllTrue[{{2, 4}, {6, 8}}, EvenQ, 2]").unwrap(),
      "True"
    );
    assert_eq!(interpret("AllTrue[{2, {4}}, EvenQ, 2]").unwrap(), "True");
    assert_eq!(
      interpret("AnyTrue[{{1, 2}, {3, 4}}, EvenQ, 2]").unwrap(),
      "True"
    );
    // Level 1 over sublists keeps the symbolic And of listable results
    assert_eq!(
      interpret("AllTrue[{{2, 4}, {6, 8}}, EvenQ, 1]").unwrap(),
      "{True, True} && {True, True}"
    );
  }

  #[test]
  fn invalid_levels_emit_intnm() {
    assert_eq!(
      interpret("AllTrue[{1, 2}, EvenQ, x]").unwrap(),
      "AllTrue[{1, 2}, EvenQ, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "AllTrue::intnm: Non-negative machine-sized integer expected at position 3 in AllTrue[{1, 2}, EvenQ, x]."
      )),
      "expected intnm message, got {msgs:?}"
    );
    assert_eq!(
      interpret("AllTrue[{1, 2}, EvenQ, {2}]").unwrap(),
      "AllTrue[{1, 2}, EvenQ, {2}]"
    );
    // Plain boolean results still work
    assert_eq!(interpret("AllTrue[{2, 4, 6}, EvenQ]").unwrap(), "True");
    assert_eq!(interpret("AllTrue[{2, 3}, EvenQ]").unwrap(), "False");
    assert_eq!(interpret("AnyTrue[{1, 2, 3}, EvenQ]").unwrap(), "True");
    assert_eq!(interpret("NoneTrue[{1, 3}, EvenQ]").unwrap(), "True");
  }

  #[test]
  fn operator_form_applies_predicate() {
    // AllTrue[test][list] == AllTrue[list, test] (and likewise for the other
    // two quantifiers).
    assert_eq!(interpret("AllTrue[EvenQ][{2, 4, 6}]").unwrap(), "True");
    assert_eq!(interpret("AllTrue[#>0&][{1, 2, -3}]").unwrap(), "False");
    assert_eq!(interpret("AnyTrue[OddQ][{2, 4, 6}]").unwrap(), "False");
    assert_eq!(interpret("AnyTrue[EvenQ][{1, 2, 3}]").unwrap(), "True");
    assert_eq!(interpret("NoneTrue[OddQ][{2, 4}]").unwrap(), "True");
    assert_eq!(interpret("NoneTrue[EvenQ][{1, 3, 5}]").unwrap(), "True");
  }

  #[test]
  fn operator_form_vacuous_on_empty() {
    assert_eq!(interpret("AllTrue[Positive][{}]").unwrap(), "True");
    assert_eq!(interpret("AnyTrue[Positive][{}]").unwrap(), "False");
    assert_eq!(interpret("NoneTrue[Positive][{}]").unwrap(), "True");
  }

  #[test]
  fn operator_form_maps_over_lists() {
    assert_eq!(
      interpret("Map[AllTrue[EvenQ], {{2, 4}, {2, 3}}]").unwrap(),
      "{True, False}"
    );
  }

  #[test]
  fn bare_operator_stays_unevaluated() {
    assert_eq!(interpret("AllTrue[EvenQ]").unwrap(), "AllTrue[EvenQ]");
    assert_eq!(interpret("AnyTrue[OddQ]").unwrap(), "AnyTrue[OddQ]");
    assert_eq!(interpret("NoneTrue[EvenQ]").unwrap(), "NoneTrue[EvenQ]");
  }
}

mod numerical_order {
  use super::*;

  // NumericalOrder gives 1 / -1 / 0 by numeric value.
  #[test]
  fn numeric_comparison() {
    assert_eq!(interpret("NumericalOrder[2, 5]").unwrap(), "1");
    assert_eq!(interpret("NumericalOrder[5, 2]").unwrap(), "-1");
    assert_eq!(interpret("NumericalOrder[3, 3]").unwrap(), "0");
    assert_eq!(interpret("NumericalOrder[-1, 1]").unwrap(), "1");
    assert_eq!(interpret("NumericalOrder[1/2, 0.6]").unwrap(), "1");
    assert_eq!(interpret("NumericalOrder[Pi, 3]").unwrap(), "-1");
  }

  // Numerically-equal operands of different form give 0 (unlike Order).
  #[test]
  fn numerically_equal_distinct_form() {
    assert_eq!(interpret("NumericalOrder[2.5, 5/2]").unwrap(), "0");
    assert_eq!(interpret("NumericalOrder[3, 3.0]").unwrap(), "0");
    // Order, in contrast, distinguishes them.
    assert_eq!(interpret("Order[2.5, 5/2]").unwrap(), "1");
  }

  // Non-numeric operands fall back to canonical ordering.
  #[test]
  fn canonical_fallback() {
    assert_eq!(interpret("NumericalOrder[\"a\", \"b\"]").unwrap(), "1");
    assert_eq!(
      interpret("NumericalOrder[\"banana\", \"apple\"]").unwrap(),
      "-1"
    );
    assert_eq!(interpret("NumericalOrder[a, b]").unwrap(), "1");
  }
}

mod lexicographic_order {
  use super::*;

  // LexicographicOrder is the Order of the first non-coinciding element pair,
  // 0 when the lists are identical, and shorter-list-first on a prefix tie.
  #[test]
  fn basic_element_wise() {
    assert_eq!(
      interpret("LexicographicOrder[{1, 2, 3}, {1, 3, 2}]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("LexicographicOrder[{2, 1}, {1, 9}]").unwrap(),
      "-1"
    );
    assert_eq!(
      interpret("LexicographicOrder[{1, 2}, {1, 2}]").unwrap(),
      "0"
    );
  }

  // Unlike canonical Order (which compares length first), LexicographicOrder
  // compares element-wise first.
  #[test]
  fn element_wise_beats_length() {
    assert_eq!(
      interpret("LexicographicOrder[{1, 2, 3}, {1, 4}]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("LexicographicOrder[{2, 1}, {1, 1, 1}]").unwrap(),
      "-1"
    );
    // Order, in contrast, puts the shorter list first regardless of contents.
    assert_eq!(interpret("Order[{1, 2, 3}, {1, 4}]").unwrap(), "-1");
  }

  #[test]
  fn prefix_and_scalar_cases() {
    // A prefix compares as less than the longer list.
    assert_eq!(
      interpret("LexicographicOrder[{1, 2}, {1, 2, 3}]").unwrap(),
      "1"
    );
    assert_eq!(interpret("LexicographicOrder[{1}, {}]").unwrap(), "-1");
    // Non-list arguments compare as single elements.
    assert_eq!(
      interpret("LexicographicOrder[\"abc\", \"abd\"]").unwrap(),
      "1"
    );
  }

  #[test]
  fn custom_ordering_function() {
    assert_eq!(
      interpret("LexicographicOrder[{1, 5}, {1, 3}, Order]").unwrap(),
      "-1"
    );
    // Reversing the ordering function flips the result.
    assert_eq!(
      interpret("LexicographicOrder[{1, 5}, {1, 3}, -Order[#1, #2] &]")
        .unwrap(),
      "1"
    );
    assert_eq!(
      interpret("LexicographicOrder[{1, 2, 3}, {1, 2, 3}, Order]").unwrap(),
      "0"
    );
  }
}

mod coordinate_bounding_box_array_tests {
  use woxi::interpret;

  #[test]
  fn basic_grids() {
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{{0, 0}, {2, 4}}]").unwrap(),
      "{{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}}, {{1, 0}, {1, 1}, {1, 2}, {1, 3}, {1, 4}}, {{2, 0}, {2, 1}, {2, 2}, {2, 3}, {2, 4}}}"
    );
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{{0, 0}, {2, 4}}, 2]").unwrap(),
      "{{{0, 0}, {0, 2}, {0, 4}}, {{2, 0}, {2, 2}, {2, 4}}}"
    );
    // A step that doesn't divide the range stops below the maximum.
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{{0, 0}, {3, 3}}, 2]").unwrap(),
      "{{{0, 0}, {0, 2}}, {{2, 0}, {2, 2}}}"
    );
    // Per-dimension steps and 1D boxes.
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{{0, 0}, {4, 2}}, {2, 1}]")
        .unwrap(),
      "{{{0, 0}, {0, 1}, {0, 2}}, {{2, 0}, {2, 1}, {2, 2}}, {{4, 0}, {4, 1}, {4, 2}}}"
    );
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{{0}, {2}}]").unwrap(),
      "{{0}, {1}, {2}}"
    );
  }

  // Into[n] divides each range into n equal parts, staying exact for exact
  // bounds and real for real bounds.
  #[test]
  fn into_divisions() {
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{{0, 0}, {1, 1}}, Into[2]]")
        .unwrap(),
      "{{{0, 0}, {0, 1/2}, {0, 1}}, {{1/2, 0}, {1/2, 1/2}, {1/2, 1}}, {{1, 0}, {1, 1/2}, {1, 1}}}"
    );
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{{0, 0}, {1, 2}}, {Into[2], 1}]")
        .unwrap(),
      "{{{0, 0}, {0, 1}, {0, 2}}, {{1/2, 0}, {1/2, 1}, {1/2, 2}}, {{1, 0}, {1, 1}, {1, 2}}}"
    );
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{{0., 0.}, {1., 1.}}, Into[2]]")
        .unwrap(),
      "{{{0., 0.}, {0., 0.5}, {0., 1.}}, {{0.5, 0.}, {0.5, 0.5}, {0.5, 1.}}, {{1., 0.}, {1., 0.5}, {1., 1.}}}"
    );
  }

  // The third argument shifts each dimension by (offset mod step), relative
  // to the lower bound.
  #[test]
  fn offsets() {
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{{0, 0}, {4, 4}}, 2, 1]").unwrap(),
      "{{{1, 1}, {1, 3}}, {{3, 1}, {3, 3}}}"
    );
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{{0, 0}, {4, 4}}, 2, {1, 0}]")
        .unwrap(),
      "{{{1, 0}, {1, 2}, {1, 4}}, {{3, 0}, {3, 2}, {3, 4}}}"
    );
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{{0, 0}, {4, 4}}, 2, 1/2]")
        .unwrap(),
      "{{{1/2, 1/2}, {1/2, 5/2}}, {{5/2, 1/2}, {5/2, 5/2}}}"
    );
  }

  #[test]
  fn invalid_inputs() {
    // A non-corner-pair first argument emits ::bbox and echoes.
    assert_eq!(
      interpret("CoordinateBoundingBoxArray[{0, 2}]").unwrap(),
      "CoordinateBoundingBoxArray[{0, 2}]"
    );
    // Invalid step specs stay silently unevaluated.
    assert_eq!(
      interpret(r#"CoordinateBoundingBoxArray[{{0, 0}, {2, 2}}, "x"]"#)
        .unwrap(),
      r#"CoordinateBoundingBoxArray[{{0, 0}, {2, 2}}, x]"#
    );
  }
}

// Regression tests for the CoordinateBoundsArray upgrade to the shared
// engine (rational/real steps, Into[n], and grid offsets).
mod coordinate_bounds_array_spec_tests {
  use woxi::interpret;

  #[test]
  fn fractional_steps_and_into() {
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 1}}, Into[2]]").unwrap(),
      "{{0}, {1/2}, {1}}"
    );
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 1}}, 0.25]").unwrap(),
      "{{0.}, {0.25}, {0.5}, {0.75}, {1.}}"
    );
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 2}, {0, 4}}, {2, 4}]").unwrap(),
      "{{{0, 0}, {0, 4}}, {{2, 0}, {2, 4}}}"
    );
  }

  // Offsets shift by (offset mod step): a whole-step offset is a no-op,
  // negative offsets wrap, and the grid is clipped at the plain maximum.
  #[test]
  fn offsets_mod_step() {
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 4}}, 2, 1]").unwrap(),
      "{{1}, {3}}"
    );
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 4}}, 1, 1]").unwrap(),
      "{{0}, {1}, {2}, {3}, {4}}"
    );
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 4}}, 1, 1/2]").unwrap(),
      "{{1/2}, {3/2}, {5/2}, {7/2}}"
    );
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 4}}, 2, 2]").unwrap(),
      "{{0}, {2}, {4}}"
    );
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 4}}, 2, -1]").unwrap(),
      "{{1}, {3}}"
    );
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 4}}, 3, 1]").unwrap(),
      "{{1}, {4}}"
    );
    assert_eq!(
      interpret("CoordinateBoundsArray[{{1, 5}}, 2, 1]").unwrap(),
      "{{2}, {4}}"
    );
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 4}}, 4, 1]").unwrap(),
      "{{1}}"
    );
  }

  // Bad bounds emit ::bound, bad offsets ::offs; a negative step gives an
  // empty grid and a bad step spec stays silently unevaluated.
  #[test]
  fn error_forms() {
    assert_eq!(
      interpret("CoordinateBoundsArray[{0, 2}]").unwrap(),
      "CoordinateBoundsArray[{0, 2}]"
    );
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 4}}, 2, Automatic]").unwrap(),
      "CoordinateBoundsArray[{{0, 4}}, 2, Automatic]"
    );
    assert_eq!(
      interpret(r#"CoordinateBoundsArray[{{0, 2}}, "x"]"#).unwrap(),
      "CoordinateBoundsArray[{{0, 2}}, x]"
    );
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 2}}, -1]").unwrap(),
      "{}"
    );
  }
}

mod angle_path_3d_tests {
  use woxi::interpret;

  // The orientation frame accumulates left-multiplied RollPitchYaw
  // rotations of the negated angles; each step moves along the frame's
  // first row.
  #[test]
  fn exact_paths() {
    assert_eq!(
      interpret("AnglePath3D[{{Pi/2, 0, 0}, {0, Pi/2, 0}}]").unwrap(),
      "{{0, 0, 0}, {0, 1, 0}, {0, 1, -1}}"
    );
    assert_eq!(
      interpret("AnglePath3D[{{Pi/2, 0, 0}, {0, Pi/2, 0}, {0, 0, Pi/2}}]")
        .unwrap(),
      "{{0, 0, 0}, {0, 1, 0}, {0, 1, -1}, {0, 1, -2}}"
    );
    // Exact angles give exact radical coordinates.
    assert_eq!(
      interpret("AnglePath3D[{{Pi/6, Pi/4, Pi/3}}]").unwrap(),
      "{{0, 0, 0}, {Sqrt[3/2]/2, 1/(2*Sqrt[2]), -(1/Sqrt[2])}}"
    );
    assert_eq!(interpret("AnglePath3D[{}]").unwrap(), "{{0, 0, 0}}");
  }

  // {dist, {α, β, γ}} pairs scale the step.
  #[test]
  fn distance_pairs() {
    assert_eq!(
      interpret("AnglePath3D[{{2, {Pi/2, 0, 0}}, {3, {0, Pi/2, 0}}}]").unwrap(),
      "{{0, 0, 0}, {0, 2, 0}, {0, 2, -3}}"
    );
  }

  // Two-angle {α, β} steps assume the third Euler angle γ = 0.
  #[test]
  fn two_angle_steps() {
    assert_eq!(
      interpret("AnglePath3D[{{Pi/2, 0}}]").unwrap(),
      "{{0, 0, 0}, {0, 1, 0}}"
    );
    assert_eq!(
      interpret("AnglePath3D[{{0, Pi/2}}]").unwrap(),
      "{{0, 0, 0}, {0, 0, -1}}"
    );
    assert_eq!(
      interpret("AnglePath3D[{{Pi/2, 0}, {Pi/2, 0}}]").unwrap(),
      "{{0, 0, 0}, {0, 1, 0}, {-1, 1, 0}}"
    );
    // A {dist, {α, β}} step also drops to γ = 0.
    assert_eq!(
      interpret("AnglePath3D[{{1, {Pi/2, 0}}}]").unwrap(),
      "{{0, 0, 0}, {0, 1, 0}}"
    );
  }

  // Real step data gives a real origin and machine coordinates matching
  // wolframscript to the last digit.
  #[test]
  fn real_paths() {
    assert_eq!(
      interpret("AnglePath3D[{{0.5, 0.3, 0.1}}]").unwrap(),
      "{{0., 0., 0.}, {0.8383866435942036, 0.45801271084729195, -0.29552020666133955}}"
    );
    assert_eq!(
      interpret("AnglePath3D[{{0.5, 0.3, 0.1}, {0.2, 0.1, 0.4}}]").unwrap(),
      "{{0., 0., 0.}, {0.8383866435942036, 0.45801271084729195, -0.29552020666133955}, {1.5362365645138127, 1.0747330739889946, -0.6597474455642828}}"
    );
  }

  #[test]
  fn invalid_steps() {
    assert_eq!(interpret("AnglePath3D[x]").unwrap(), "AnglePath3D[x]");
  }
}

// PermutationReplace[expr, {p1, p2, …}] threads over a list of permutations,
// applying each to `expr` and returning the list of results. Verified against
// wolframscript.
mod permutation_replace_list_of_perms {
  use super::*;

  #[test]
  fn point_through_several_permutations() {
    // Point 5 is fixed by both permutations.
    assert_eq!(
      interpret("PermutationReplace[5, {Cycles[{{1, 2}}], Cycles[{{2, 3}}]}]")
        .unwrap(),
      "{5, 5}"
    );
    // Point 1 maps to 2 under both permutations.
    assert_eq!(
      interpret(
        "PermutationReplace[1, {Cycles[{{1, 2}}], Cycles[{{1, 2, 3}}]}]"
      )
      .unwrap(),
      "{2, 2}"
    );
  }

  #[test]
  fn list_through_several_permutations() {
    // Each permutation is applied to the whole list {1, 2}.
    assert_eq!(
      interpret(
        "PermutationReplace[{1, 2}, {Cycles[{{1, 2}}], Cycles[{{1, 2, 3}}]}]"
      )
      .unwrap(),
      "{{2, 1}, {2, 3}}"
    );
  }

  #[test]
  fn single_permutation_forms_unchanged() {
    // A single Cycles and an integer permutation-list still act as one
    // permutation, not a list of permutations.
    assert_eq!(
      interpret("PermutationReplace[1, Cycles[{{1, 2, 3}}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("PermutationReplace[{1, 2, 3}, {2, 3, 1}]").unwrap(),
      "{2, 3, 1}"
    );
  }
}

mod subset_map {
  use super::*;

  #[test]
  fn flat_integer_positions() {
    // A flat list of integers names separate level-1 positions; f is applied
    // to the collected sublist and the result written back in order.
    assert_eq!(
      interpret("SubsetMap[Reverse, {x1, x2, x3, x4, x5, x6}, {2, 4}]")
        .unwrap(),
      "{x1, x4, x3, x2, x5, x6}"
    );
    assert_eq!(
      interpret("SubsetMap[Reverse, {10, 20, 30, 40}, {2, 4}]").unwrap(),
      "{10, 40, 30, 20}"
    );
  }

  #[test]
  fn rotate_three_positions() {
    assert_eq!(
      interpret("SubsetMap[RotateLeft, {x1, x2, x3, x4, x5, x6}, {2, 4, 5}]")
        .unwrap(),
      "{x1, x4, x3, x5, x2, x6}"
    );
  }

  #[test]
  fn span_positions() {
    assert_eq!(
      interpret("SubsetMap[Accumulate, {1, 2, 3, 4, 5, 6}, 2 ;; 5]").unwrap(),
      "{1, 2, 5, 9, 14, 6}"
    );
  }

  #[test]
  fn single_element_position_lists() {
    // {{2}, {4}} names level-1 positions 2 and 4.
    assert_eq!(
      interpret("SubsetMap[Reverse, {{1, 2, 3}, {4, 5, 6}}, {1, 2}]").unwrap(),
      "{{4, 5, 6}, {1, 2, 3}}"
    );
    assert_eq!(
      interpret(
        "SubsetMap[Reverse, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, {{1}, {3}}]"
      )
      .unwrap(),
      "{{7, 8, 9}, {4, 5, 6}, {1, 2, 3}}"
    );
  }

  #[test]
  fn deep_diagonal_positions() {
    // {{1,1},{2,2},{3,3}} are deep positions into a matrix; reversing the
    // diagonal swaps the corner elements.
    assert_eq!(
      interpret(
        "SubsetMap[Reverse, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, {{1, 1}, {2, 2}, {3, 3}}]"
      )
      .unwrap(),
      "{{9, 2, 3}, {4, 5, 6}, {7, 8, 1}}"
    );
  }

  #[test]
  fn part_style_column_spec() {
    // {All, 2} is a Part-style spec selecting the whole second column.
    assert_eq!(
      interpret(
        "SubsetMap[Accumulate, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, {All, 2}]"
      )
      .unwrap(),
      "{{1, 2, 3}, {4, 7, 6}, {7, 15, 9}}"
    );
  }

  #[test]
  fn operator_form() {
    // SubsetMap[f, positions] is the operator form applied to an expression.
    assert_eq!(
      interpret("SubsetMap[Reverse, {{1, 1}, {2, 2}}][{{1, 2, 3}, {4, 5, 6}}]")
        .unwrap(),
      "{{5, 2, 3}, {4, 1, 6}}"
    );
  }

  #[test]
  fn length_mismatch_stays_unevaluated() {
    // When f does not return a list of the extracted length, SubsetMap emits
    // ::newls and returns unevaluated (matches wolframscript).
    assert_eq!(
      interpret("SubsetMap[f, {10, 20, 30, 40}, {{2}, {4}}]").unwrap(),
      "SubsetMap[f, {10, 20, 30, 40}, {{2}, {4}}]"
    );
    assert_eq!(
      interpret(
        "SubsetMap[Total, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, {All, 1}]"
      )
      .unwrap(),
      "SubsetMap[Total, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, {All, 1}]"
    );
  }
}

// Union[] is the identity for the union and is legitimately {}, but an
// intersection or a difference has no such starting point: wolframscript
// reports the call and leaves it unevaluated. Woxi returned {} for all three.
mod set_operations_with_no_arguments {
  use super::*;

  //   wolframscript -code 'Intersection[]'
  #[test]
  fn intersection_and_complement_require_an_argument() {
    clear_state();
    let r = interpret_with_stdout("Intersection[]").unwrap();
    assert_eq!(r.result, "Intersection[]");
    assert!(r.warnings[0].contains(
      "Intersection::argm: Intersection called with 0 arguments; \
       1 or more arguments are expected."
    ));
    clear_state();
    let r = interpret_with_stdout("Complement[]").unwrap();
    assert_eq!(r.result, "Complement[]");
    assert!(r.warnings[0].contains(
      "Complement::argm: Complement called with 0 arguments; \
       1 or more arguments are expected."
    ));
  }

  //   wolframscript -code 'Union[]'
  #[test]
  fn union_with_no_arguments_is_empty() {
    clear_state();
    assert_eq!(interpret("Union[]").unwrap(), "{}");
  }

  // One or more arguments are unaffected.
  #[test]
  fn ordinary_calls_still_work() {
    clear_state();
    assert_eq!(interpret("Intersection[{1}]").unwrap(), "{1}");
    assert_eq!(interpret("Intersection[{1, 2}, {}]").unwrap(), "{}");
    assert_eq!(
      interpret("Intersection[{1, 2}, {2}, {2, 5}]").unwrap(),
      "{2}"
    );
    assert_eq!(interpret("Complement[{1, 2}]").unwrap(), "{1, 2}");
    assert_eq!(interpret("Complement[{}, {1}]").unwrap(), "{}");
    assert_eq!(interpret("Complement[{1, 2, 3}, {2}]").unwrap(), "{1, 3}");
  }
}

// Take[expr] and Drop[expr] have no sequence specification: they take and drop
// nothing, giving the expression back. In particular they are not operator
// forms — `Drop[1][list]` is the inert `1[list]`, not `Drop[list, 1]`.
mod take_drop_single_argument {
  use super::*;

  #[test]
  fn one_argument_is_the_identity() {
    clear_state();
    assert_eq!(interpret("Take[{a, b, c}]").unwrap(), "{a, b, c}");
    assert_eq!(interpret("Drop[{a, b, c}]").unwrap(), "{a, b, c}");
    assert_eq!(interpret("Take[zz]").unwrap(), "zz");
    assert_eq!(interpret("Drop[zz]").unwrap(), "zz");
    // Regression: these used to report Take::argmu / Drop::argtu.
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "got {msgs:?}");
  }

  #[test]
  fn there_is_no_operator_form() {
    clear_state();
    assert_eq!(interpret("Take[2][{a, b, c}]").unwrap(), "2[{a, b, c}]");
    assert_eq!(interpret("Drop[1][{a, b, c}]").unwrap(), "1[{a, b, c}]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "got {msgs:?}");
  }

  #[test]
  fn ordinary_calls_still_work() {
    assert_eq!(interpret("Take[{a, b, c}, 2]").unwrap(), "{a, b}");
    assert_eq!(interpret("Drop[{a, b, c}, 1]").unwrap(), "{b, c}");
    assert_eq!(interpret("Take[{a, b, c}, -1]").unwrap(), "{c}");
    assert_eq!(interpret("Drop[{{1, 2}, {3, 4}}, 1, 1]").unwrap(), "{{4}}");
  }
}

// Outer ranges over any number of nonatomic arguments, all of which must share
// a head.
mod outer_arity_and_heads {
  use super::*;

  #[test]
  fn fewer_than_two_lists() {
    // No list to range over: f is applied to nothing.
    assert_eq!(interpret("Outer[f]").unwrap(), "f[]");
    assert_eq!(interpret("Outer[Plus]").unwrap(), "0");
    // A single list makes Outer a Map.
    assert_eq!(interpret("Outer[f, {1, 2}]").unwrap(), "{f[1], f[2]}");
    assert_eq!(interpret("Outer[f, g[1, 2]]").unwrap(), "g[f[1], f[2]]");
  }

  #[test]
  fn atomic_arguments_report_normal() {
    clear_state();
    assert_eq!(interpret("Outer[f, 2]").unwrap(), "Outer[f, 2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Outer::normal: Nonatomic expression expected at position 2 in \
         Outer[f, 2]."
      )),
      "got {msgs:?}"
    );
    clear_state();
    assert_eq!(interpret("Outer[f, \"ab\"]").unwrap(), "Outer[f, ab]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("Outer::normal")),
      "got {msgs:?}"
    );
  }

  #[test]
  fn mismatched_heads_report_heads() {
    clear_state();
    assert_eq!(
      interpret("Outer[f, {1, 2}, h[3, 4]]").unwrap(),
      "Outer[f, {1, 2}, h[3, 4]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Outer::heads: Heads h and List at positions 3 and 2 are expected \
         to be the same."
      )),
      "got {msgs:?}"
    );
    // The head of the first argument is the reference one.
    clear_state();
    assert_eq!(
      interpret("Outer[f, g[1], {2}, h[3]]").unwrap(),
      "Outer[f, g[1], {2}, h[3]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Outer::heads: Heads List and g at positions 3 and 2 are expected \
         to be the same."
      )),
      "got {msgs:?}"
    );
    // Matching non-List heads are fine.
    assert_eq!(
      interpret("Outer[Times, g[1, 2], g[3, 4]]").unwrap(),
      "g[g[3, 4], g[6, 8]]"
    );
    // Trailing integers are level specifications, not arguments to range over.
    assert_eq!(interpret("Outer[f, {1}, 2]").unwrap(), "{f[1]}");
  }
}

// Partition's sixth argument is the head to wrap every output block in.
mod partition_block_head {
  use super::*;

  #[test]
  fn head_replaces_list() {
    assert_eq!(
      interpret("Partition[{1, 2, 3}, 2, 1, {1, 1}, x, y]").unwrap(),
      "{y[1, 2], y[2, 3], y[3, x]}"
    );
    assert_eq!(
      interpret("Partition[{1, 2, 3, 4}, 2, 2, 1, {}, f]").unwrap(),
      "{f[1, 2], f[3, 4]}"
    );
    // Without the head the blocks are lists, as before.
    assert_eq!(
      interpret("Partition[{1, 2, 3}, 2, 1, {1, 1}, x]").unwrap(),
      "{{1, 2}, {2, 3}, {3, x}}"
    );
  }
}

// `Sort[list, p]` and `Ordering[list, n, p]` follow wolframscript's merge
// order: a pair stays as it is unless `p[a, b]` is a definite False, which
// swaps it. A plain stable sort cannot express that.
mod sort_with_ordering_function {
  use super::*;

  #[test]
  fn a_definite_false_swaps_the_pair() {
    // Regression: these used to keep the input order of the tied elements.
    assert_eq!(
      interpret("Sort[{-1, 0, 1}, Abs[#1] < Abs[#2] &]").unwrap(),
      "{0, 1, -1}"
    );
    assert_eq!(
      interpret("Sort[Range[5], Mod[#1, 2] > Mod[#2, 2] &]").unwrap(),
      "{5, 3, 1, 4, 2}"
    );
    assert_eq!(
      interpret("Sort[Range[6], Mod[#1, 3] < Mod[#2, 3] &]").unwrap(),
      "{6, 3, 4, 1, 5, 2}"
    );
    assert_eq!(interpret("Sort[{1, 2}, #1 === #2 &]").unwrap(), "{2, 1}");
    assert_eq!(
      interpret("Sort[{2, 1, 4, 3}, EvenQ[#1] &]").unwrap(),
      "{2, 4, 3, 1}"
    );
    assert_eq!(
      interpret("Sort[{1, 2, 3, 4}, False &]").unwrap(),
      "{4, 3, 2, 1}"
    );
  }

  #[test]
  fn a_true_comparison_keeps_the_pair() {
    assert_eq!(
      interpret("Sort[{1, 2, 3, 4}, True &]").unwrap(),
      "{1, 2, 3, 4}"
    );
    assert_eq!(interpret("Sort[{a, b, c}, True &]").unwrap(), "{a, b, c}");
    // `<=` holds for tied keys, so their order is kept.
    assert_eq!(
      interpret(
        "Sort[{{1, \"a\"}, {2, \"x\"}, {1, \"b\"}}, \
                 #1[[1]] <= #2[[1]] &]"
      )
      .unwrap(),
      "{{1, a}, {1, b}, {2, x}}"
    );
    assert_eq!(
      interpret(
        "Sort[{\"b\", \"a\", \"c\"}, \
                 StringLength[#1] <= StringLength[#2] &]"
      )
      .unwrap(),
      "{b, a, c}"
    );
  }

  // A symbolic (non-Boolean) comparison leaves the order alone.
  #[test]
  fn a_symbolic_comparison_keeps_the_order() {
    assert_eq!(interpret("Sort[{c, a, b}, Less]").unwrap(), "{c, a, b}");
    assert_eq!(interpret("Sort[{c, a, b}, Greater]").unwrap(), "{c, a, b}");
    assert_eq!(interpret("Sort[{3, c, 1}, Less]").unwrap(), "{3, c, 1}");
    assert_eq!(interpret("Sort[{c, a}, LessEqual]").unwrap(), "{c, a}");
    // …but a definite False still swaps.
    assert_eq!(
      interpret("Sort[{c, a, b}, #1 === #2 &]").unwrap(),
      "{b, a, c}"
    );
  }

  #[test]
  fn ordinary_comparators_are_unaffected() {
    assert_eq!(interpret("Sort[{3, 1, 2}, Less]").unwrap(), "{1, 2, 3}");
    assert_eq!(interpret("Sort[{3, 1, 2}, Greater]").unwrap(), "{3, 2, 1}");
    assert_eq!(
      interpret("Sort[{3, 1, 2}, #1 <= #2 &]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("Sort[{5, 3, 9, 3}, #1 > #2 &]").unwrap(),
      "{9, 5, 3, 3}"
    );
    // The default (canonical) Sort and SortBy are stable as before.
    assert_eq!(interpret("Sort[{3, 1, 2}]").unwrap(), "{1, 2, 3}");
    assert_eq!(
      interpret("SortBy[{{1, \"b\"}, {2, \"z\"}, {1, \"a\"}}, First]").unwrap(),
      "{{1, a}, {1, b}, {2, z}}"
    );
  }

  #[test]
  fn ordering_uses_the_same_order() {
    assert_eq!(
      interpret("Ordering[Range[4], All, True &]").unwrap(),
      "{1, 2, 3, 4}"
    );
    assert_eq!(
      interpret("Ordering[Range[4], All, False &]").unwrap(),
      "{4, 3, 2, 1}"
    );
    assert_eq!(
      interpret("Ordering[{3, 1, 2}, All, #1 > #2 &]").unwrap(),
      "{1, 3, 2}"
    );
    assert_eq!(
      interpret("Ordering[{c, a, b}, All, Less]").unwrap(),
      "{1, 2, 3}"
    );
  }

  // Sorting an association by a comparison function orders its values.
  #[test]
  fn associations_use_the_same_order() {
    assert_eq!(
      interpret("Sort[<|a -> 1, b -> 2|>, False &]").unwrap(),
      "<|b -> 2, a -> 1|>"
    );
    assert_eq!(
      interpret("Sort[<|a -> 2, b -> 1|>, Less]").unwrap(),
      "<|b -> 1, a -> 2|>"
    );
  }
}

mod canonical_order_symbolic_coefficients {
  use super::*;

  // A leading factor that is not a number behaves like a coefficient:
  // products compare from their last factor backwards, so (a + b) x sorts
  // where x does, not where a sum does.
  #[test]
  fn products_compare_from_the_last_factor() {
    assert_eq!(
      interpret("Sort[{x^2, (a + b)*x}]").unwrap(),
      "{(a + b)*x, x^2}"
    );
    assert_eq!(
      interpret("Sort[{x^3, (a + b)*x^2}]").unwrap(),
      "{(a + b)*x^2, x^3}"
    );
    assert_eq!(
      interpret("Sort[{x*y, (a + b)*x}]").unwrap(),
      "{(a + b)*x, x*y}"
    );
    assert_eq!(
      interpret("Sort[{x^2, (a + b)^2*x}]").unwrap(),
      "{(a + b)^2*x, x^2}"
    );
  }

  // A tie on the last factor falls to the factors before it, and the term
  // with fewer factors leads.
  #[test]
  fn a_tie_falls_to_the_earlier_factors() {
    assert_eq!(
      interpret("Sort[{x^2, (a + b)*x^2}]").unwrap(),
      "{x^2, (a + b)*x^2}"
    );
    assert_eq!(
      interpret("Sort[{x^2, (a + b)*Sin[x]}]").unwrap(),
      "{x^2, (a + b)*Sin[x]}"
    );
    assert_eq!(
      interpret("Sort[{x^2, a*x, c*y, (a + b)*x}]").unwrap(),
      "{a*x, (a + b)*x, x^2, c*y}"
    );
    assert_eq!(
      interpret("Sort[{2*x, (a + b)*x}]").unwrap(),
      "{2*x, (a + b)*x}"
    );
  }

  // Order reports the same ordering as Sort.
  #[test]
  fn order_agrees_with_sort() {
    assert_eq!(interpret("Order[(a + b)*x, a*x]").unwrap(), "-1");
    assert_eq!(interpret("Order[(a + b)*x, x^2]").unwrap(), "1");
    assert_eq!(interpret("Order[(a + b)*x, x]").unwrap(), "-1");
    assert_eq!(interpret("Order[(a + b)*x, x*y]").unwrap(), "1");
    assert_eq!(interpret("Order[(a + b)*x^2, x^3]").unwrap(), "1");
  }
}

mod sparse_array_properties_and_predicates {
  use super::*;

  // The stored entries, in order, and where they sit.
  #[test]
  fn explicit_values_and_positions() {
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5, 3 -> 7}, 4]["NonzeroValues"]"#)
        .unwrap(),
      "{5, 7}"
    );
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5, 3 -> 7}, 4]["ExplicitValues"]"#)
        .unwrap(),
      "{5, 7}"
    );
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5, 3 -> 7}, 4]["NonzeroPositions"]"#)
        .unwrap(),
      "{{1}, {3}}"
    );
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5, 3 -> 7}, 4]["ExplicitLength"]"#)
        .unwrap(),
      "2"
    );
    assert_eq!(
      interpret(r#"SparseArray[{{0, 1}, {2, 0}}]["NonzeroPositions"]"#)
        .unwrap(),
      "{{1, 2}, {2, 1}}"
    );
  }

  // Density counts the stored entries against the whole array, and the
  // background is whatever the unstored elements are.
  #[test]
  fn density_and_background() {
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5, 3 -> 7}, 4]["Density"]"#).unwrap(),
      "0.5"
    );
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5}, 3, 9]["Density"]"#).unwrap(),
      "0.3333333333333333"
    );
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5}, 3, 9]["Background"]"#).unwrap(),
      "9"
    );
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5}, 3, 9]["ImplicitValue"]"#).unwrap(),
      "9"
    );
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5, 3 -> 7}, 4]["Dimensions"]"#).unwrap(),
      "{4}"
    );
  }

  // The compressed-row structure, and the adjacency lists it stands for:
  // one flat list for a vector, one list per row for a matrix.
  #[test]
  fn compressed_row_structure() {
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5, 3 -> 7}, 4]["RowPointers"]"#).unwrap(),
      "{0, 2}"
    );
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5, 3 -> 7}, 4]["ColumnIndices"]"#)
        .unwrap(),
      "{{1}, {3}}"
    );
    assert_eq!(
      interpret(r#"SparseArray[{1 -> 5, 3 -> 7}, 4]["AdjacencyLists"]"#)
        .unwrap(),
      "{1, 3}"
    );
    assert_eq!(
      interpret(r#"SparseArray[{{0, 1}, {2, 0}}]["RowPointers"]"#).unwrap(),
      "{0, 1, 2}"
    );
    assert_eq!(
      interpret(r#"SparseArray[{{0, 1}, {2, 0}}]["AdjacencyLists"]"#).unwrap(),
      "{{2}, {1}}"
    );
  }

  // The pattern array carries a blank wherever a value is stored.
  #[test]
  fn pattern_array() {
    assert_eq!(
      interpret(r#"Normal[SparseArray[{1 -> 5, 3 -> 7}, 4]["PatternArray"]]"#)
        .unwrap(),
      "{_, 0, _, 0}"
    );
  }

  #[test]
  fn an_unknown_property_is_refused() {
    let r = woxi::interpret_with_stdout(r#"SparseArray[{1 -> 5}, 3]["Foo"]"#)
      .unwrap();
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "SparseArray::nomthd: There is no method Foo for SparseArray objects."
      )),
      "expected nomthd, got {:?}",
      r.warnings
    );
  }

  #[test]
  fn sparse_array_q() {
    assert_eq!(
      interpret("SparseArrayQ[SparseArray[{1 -> 5}, 3]]").unwrap(),
      "True"
    );
    assert_eq!(interpret("SparseArrayQ[{1, 2, 3}]").unwrap(), "False");
  }

  // A SparseArray counts as the array it stands for.
  #[test]
  fn array_predicates_see_through_a_sparse_array() {
    assert_eq!(
      interpret("ArrayQ[SparseArray[{1 -> 5}, 3]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("ArrayQ[SparseArray[{1 -> 5}, 3], 2]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("ArrayQ[SparseArray[{1 -> 5}, 3], 1, IntegerQ]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("VectorQ[SparseArray[{1 -> 5}, 3]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("VectorQ[SparseArray[{1 -> 5}, 3], IntegerQ]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatrixQ[SparseArray[{{1, 2}, {3, 4}}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("VectorQ[SparseArray[{{1, 2}, {3, 4}}]]").unwrap(),
      "False"
    );
  }
}

mod shared_list_rendering_cache {
  use super::*;

  // A table stored as a literal-argument value reads element by element in
  // O(1) each (it used to be checked whole on every read), and a stored
  // value with symbols is still evaluated.
  #[test]
  fn memoized_table_reads() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "t[1] = Table[{i, 2. i}, {i, 20000}]; s = 0.; Do[s += t[1][[k, 2]], {k, 20000}]; s"
      )
      .unwrap(),
      "4.0002*^8"
    );
    assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
    assert_eq!(interpret("f[1] = {g, 2}; g = 5; f[1]").unwrap(), "{5, 2}");
  }

  // A symbol's large list keeps its printed text between renderings; a part
  // assignment must drop that text so the new element shows.
  #[test]
  fn part_assignment_refreshes_the_text() {
    assert_eq!(
      interpret(
        "x = N[Range[20]]; a = ToString[x, InputForm]; x[[1]] = 99; {StringTake[a, 4], StringTake[ToString[x, InputForm], 4], StringTake[ToString[x], 4]}"
      )
      .unwrap(),
      "{{1.,, {99,, {99,}"
    );
  }

  // A held table of machine complex numbers prints them as wolframscript
  // does, the first time and from the kept text alike, and its entries
  // read back as the same numbers.
  #[test]
  fn complex_table_text() {
    let expected = "{1. + 2.5*I, 1., 3. + 2.5*I, 0. + 1.5*I, 5. + 2.5*I, 3., 7. + 2.5*I, 0. + 1.5*I, 9. + 2.5*I, 5., 11. + 2.5*I, 0. + 1.5*I, 13. + 2.5*I, 7., 15. + 2.5*I, 0. + 1.5*I, 17. + 2.5*I, 9., 19. + 2.5*I, 0. + 1.5*I}";
    assert_eq!(
      interpret(
        "x = Table[If[OddQ[i], i + 2.5 I, If[Mod[i, 4] == 0, 1.5 I, i/2.]], {i, 20}]; ToString[x, InputForm]"
      )
      .unwrap(),
      expected
    );
    assert_eq!(interpret("ToString[x, InputForm]").unwrap(), expected);
    // The plain result goes through the kept text.
    assert_eq!(interpret("x").unwrap(), expected);
    assert_eq!(interpret("x").unwrap(), expected);
    assert_eq!(
      interpret("StringTake[ToString[x], 12]").unwrap(),
      "{1. + 2.5 I,"
    );
    assert_eq!(
      interpret("{x[[1]], x[[4]], Re[x[[3]]], Im[x[[3]]], x[[1]] - x[[3]]}")
        .unwrap(),
      "{1. + 2.5*I, 0. + 1.5*I, 3., 2.5, -2. + 0.*I}"
    );
  }
}

mod tree_leaves_cases_scan_and_atomicity {
  use super::*;

  // Only a well-formed tree is an atom; `Tree[x, 1, 2]` is an ordinary
  // expression whose parts Position reaches, and it stays unevaluated with
  // Tree::nonopt.
  #[test]
  fn malformed_tree_is_an_ordinary_expression() {
    assert_eq!(
      interpret(
        "{AtomQ[Tree[1, None]], AtomQ[Tree[x, {1, 2}]], AtomQ[Tree[x, None, ImageSize -> 10]], AtomQ[Tree[x, 1]], AtomQ[Tree[x]]}"
      )
      .unwrap(),
      "{True, True, True, False, False}"
    );
    clear_state();
    assert_eq!(
      interpret(
        r#"Position[Tree["a", Tree["b", "", "", {1, 1}], "", {2, 2}], _Tree, {0, Infinity}]"#
      )
      .unwrap(),
      "{{2}, {}}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Tree::nonopt: Options expected (instead of {1, 1}) beyond position 2 in Tree[b, , , {1, 1}]."
      )),
      "expected Tree::nonopt, got {msgs:?}"
    );
  }

  // The leaf subtrees, left to right; a tree with no children is its own
  // only leaf.
  #[test]
  fn tree_leaves() {
    assert_eq!(
      interpret("TreeLeaves[Tree[1, {Tree[2, None], Tree[3, None]}]]").unwrap(),
      "{Tree[2, None], Tree[3, None]}"
    );
    assert_eq!(
      interpret(
        "TreeLeaves[Tree[1, {Tree[2, {Tree[4, None]}], Tree[3, None]}]]"
      )
      .unwrap(),
      "{Tree[4, None], Tree[3, None]}"
    );
    assert_eq!(
      interpret("TreeLeaves[Tree[1, None]]").unwrap(),
      "{Tree[1, None]}"
    );
    assert_eq!(
      interpret("TreeLeaves[ExpressionTree[f[a, g[b]]]]").unwrap(),
      "{Tree[a, None], Tree[b, None]}"
    );
  }

  // The subtrees whose data matches, children before their parent.
  #[test]
  fn tree_cases() {
    assert_eq!(
      interpret("TreeCases[Tree[1, {Tree[2, None], Tree[3, None]}], _Integer]")
        .unwrap(),
      "{Tree[2, None], Tree[3, None], Tree[1, {Tree[2, None], Tree[3, None]}]}"
    );
    assert_eq!(
      interpret(
        "TreeCases[Tree[1, {Tree[2, {Tree[4, None]}], Tree[3, None]}], _?EvenQ]"
      )
      .unwrap(),
      "{Tree[4, None], Tree[2, {Tree[4, None]}]}"
    );
    assert_eq!(
      interpret("TreeCases[Tree[1, {Tree[2, None]}], _String]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn tree_cases_with_a_level_specification() {
    assert_eq!(
      interpret(
        "TreeCases[Tree[1, {Tree[2, {Tree[4, None]}]}], _Integer, {2}]"
      )
      .unwrap(),
      "{Tree[4, None]}"
    );
  }

  // TreeScan visits the nodes bottom-up and answers Null.
  #[test]
  fn tree_scan_runs_bottom_up() {
    assert_eq!(
      interpret(
        "Reap[TreeScan[Sow, Tree[1, {Tree[2, {Tree[4, None]}], Tree[3, None]}]]]"
      )
      .unwrap(),
      "{Null, {{4, 2, 3, 1}}}"
    );
  }

  // A Tree object is an atom: it has no parts, no depth beyond itself and
  // counts as a single leaf.
  #[test]
  fn a_tree_is_an_atom() {
    assert_eq!(
      interpret(
        "{AtomQ[Tree[1, None]], Depth[Tree[1, {Tree[2, None]}]], Length[Tree[1, None]], LeafCount[Tree[1, {Tree[2, None]}]], Dimensions[Tree[1, None]]}"
      )
      .unwrap(),
      "{True, 1, 0, 1, {}}"
    );
    assert_eq!(
      interpret(
        "{LeafCount[{Tree[1, None], 2}], FreeQ[Tree[1, None], 1], Position[Tree[1, None], 1], Level[Tree[1, {Tree[2, None]}], 1]}"
      )
      .unwrap(),
      "{3, True, {}, {}}"
    );
  }

  // Being an atom, it is left alone by Map and Apply.
  #[test]
  fn map_and_apply_leave_a_tree_alone() {
    assert_eq!(
      interpret("Map[f, Tree[1, {Tree[2, None]}]]").unwrap(),
      "Tree[1, {Tree[2, None]}]"
    );
    assert_eq!(
      interpret("Apply[f, Tree[1, {Tree[2, None]}]]").unwrap(),
      "Tree[1, {Tree[2, None]}]"
    );
  }

  #[test]
  fn a_part_specification_is_too_deep_for_a_tree() {
    let r =
      woxi::interpret_with_stdout("Tree[1, {Tree[2, None]}][[1]]").unwrap();
    assert_eq!(r.result, "Tree[1, {Tree[2, None]}][[1]]");
    assert!(
      r.warnings.iter().any(|w| w.contains("Part::partd")),
      "expected partd, got {:?}",
      r.warnings
    );
  }

  // The packed array objects count as single leaves too, and hold nothing
  // FreeQ can find.
  #[test]
  fn packed_objects_are_single_leaves() {
    assert_eq!(
      interpret(
        "{LeafCount[SparseArray[{1 -> 5}, 3]], FreeQ[SparseArray[{1 -> 5}, 3], 5], LeafCount[ByteArray[{1, 2}]]}"
      )
      .unwrap(),
      "{1, True, 1}"
    );
  }
}

#[test]
fn level_reports_an_atomic_object_at_its_own_level() {
  clear_state();
  // A packed array or a tree has no levels inside it, but the object itself
  // sits at level 0 from the top and at level -1 from the bottom.
  assert_eq!(interpret("Level[SparseArray[{1, 2}], {1}]").unwrap(), "{}");
  assert_eq!(interpret("Level[SparseArray[{1, 2}], -1]").unwrap(), "{}");
  assert_eq!(
    interpret("Level[Tree[1, {}], {-1}]").unwrap(),
    "{Tree[1, {}]}"
  );
  assert_eq!(
    interpret("Length[Level[SparseArray[{1, 2}], {-1}]]").unwrap(),
    "1"
  );
  assert_eq!(
    interpret("Head[First[Level[SparseArray[{1, 2}], {0}]]]").unwrap(),
    "SparseArray"
  );
}

/// `FirstPosition` reports the first position `Position` finds, heads
/// included: the head of an expression sits at position `{0}`.
mod first_position_heads {
  use super::*;

  #[test]
  fn a_head_is_the_first_position() {
    clear_state();
    for (code, expected) in [
      // The List head matches _Symbol before the element a does.
      ("FirstPosition[{1, a, 2}, _Symbol]", "{0}"),
      ("FirstPosition[f[1, a], _Symbol]", "{0}"),
      ("FirstPosition[a + b, _Symbol]", "{0}"),
      ("FirstPosition[{{1}, {a}}, _Symbol]", "{0}"),
      // A level specification does not hide the head.
      (
        "FirstPosition[{1, 2, 3}, _, Missing[\"NotFound\"], {1}]",
        "{0}",
      ),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{code}, InputForm]")).unwrap(),
        expected,
        "{code}"
      );
    }
  }

  #[test]
  fn it_still_finds_the_ordinary_positions() {
    clear_state();
    for (code, expected) in [
      ("FirstPosition[{1, 2, 3}, 2]", "{2}"),
      ("FirstPosition[{1, 2}, _Integer]", "{1}"),
      ("FirstPosition[{{1, 2}, {3, 4}}, 3]", "{2, 1}"),
      ("FirstPosition[{1, {2, {3}}}, 3]", "{2, 2, 1}"),
      ("FirstPosition[f[1, g[2]], _Integer]", "{1}"),
      // The whole expression is position {}.
      ("FirstPosition[{1, a}, _List]", "{}"),
      ("FirstPosition[\"abc\", _String]", "{}"),
      // An association element is located by its key.
      (
        "FirstPosition[<|\"a\" -> 1, \"b\" -> 2|>, 2]",
        "{Key[\"b\"]}",
      ),
      // Nothing found gives the default.
      ("FirstPosition[{1, 2, 3}, 5]", "Missing[\"NotFound\"]"),
      ("FirstPosition[{1, 2, 3}, 5, none]", "none"),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{code}, InputForm]")).unwrap(),
        expected,
        "{code}"
      );
    }
  }
}

mod nearest_rejects_unusable_data {
  use super::*;

  #[test]
  fn empty_data_is_unusable_not_empty_result() {
    clear_state();
    // Woxi used to answer `{}`, as though nothing happened to be near.
    // An empty point set is unusable and is reported instead.
    assert_eq!(interpret("Nearest[{}, 1]").unwrap(), "Nearest[{}, 1]");
    assert_eq!(interpret("Nearest[{}, 1, 2]").unwrap(), "Nearest[{}, 1, 2]");
    assert_eq!(
      interpret("Nearest[{}, {1, 2}]").unwrap(),
      "Nearest[{}, {1, 2}]"
    );
    // The labeled rule form too.
    assert_eq!(
      interpret("Nearest[{} -> {}, 1]").unwrap(),
      "Nearest[{} -> {}, 1]"
    );
  }

  #[test]
  fn data_that_is_not_a_point_list_is_reported() {
    clear_state();
    assert_eq!(interpret("Nearest[5, 1]").unwrap(), "Nearest[5, 1]");
  }

  #[test]
  fn usable_data_is_unaffected() {
    clear_state();
    assert_eq!(interpret("Nearest[{1, 2, 3}, 2.2]").unwrap(), "{2}");
    assert_eq!(interpret("Nearest[{1, 2, 3}, 2.2, 2]").unwrap(), "{2, 3}");
    assert_eq!(interpret("Nearest[{5}, 1]").unwrap(), "{5}");
    assert_eq!(
      interpret("Nearest[{1, 2, 3}, {1.1, 2.9}]").unwrap(),
      "{{1}, {3}}"
    );
    assert_eq!(
      interpret(r#"Nearest[{1, 2, 3} -> "Index", 2.2]"#).unwrap(),
      "{2}"
    );
  }
}

/// `m[[a]][[b]]` and `m[[a, b]]` are different expressions. One bracket group
/// naming two specs picks with the second *inside* what the first picked —
/// `m[[All, 2]]` is the second element of every row. Two groups apply one
/// after the other: `m[[All]][[2]]` is the second row. Both parsed to the
/// same thing before, so every chained part took the first meaning, and a
/// list of row indices followed by another group read parts of the rows.
mod part_bracket_groups {
  use woxi::interpret;

  const M: &str = "m = {{1, 2}, {3, 4}, {5, 6}}; ";

  #[test]
  fn a_list_of_positions_then_another_group() {
    assert_eq!(
      interpret(&format!("{M}m[[{{1, 3}}]][[2]]")).unwrap(),
      "{5, 6}"
    );
    assert_eq!(
      interpret(&format!("{M}m[[{{1, 3}}, 2]]")).unwrap(),
      "{2, 6}"
    );
    assert_eq!(
      interpret(&format!("{M}m[[{{1, 3}}]][[{{1, 2}}]]")).unwrap(),
      "{{1, 2}, {5, 6}}"
    );
  }

  #[test]
  fn all_then_another_group() {
    assert_eq!(interpret(&format!("{M}m[[All]][[2]]")).unwrap(), "{3, 4}");
    assert_eq!(interpret(&format!("{M}m[[All, 2]]")).unwrap(), "{2, 4, 6}");
  }

  #[test]
  fn a_span_then_another_group() {
    assert_eq!(
      interpret(&format!("{M}m[[1 ;; 2]][[2]]")).unwrap(),
      "{3, 4}"
    );
    assert_eq!(interpret(&format!("{M}m[[1 ;; 2, 2]]")).unwrap(), "{2, 4}");
  }

  /// For single positions the two readings agree, and both still assign.
  #[test]
  fn single_positions_read_the_same_either_way() {
    assert_eq!(interpret(&format!("{M}m[[2]][[1]]")).unwrap(), "3");
    assert_eq!(interpret(&format!("{M}m[[2, 1]]")).unwrap(), "3");
    assert_eq!(
      interpret("x = {{1, 2}, {3, 4}}; x[[1]][[2]] = 9; x").unwrap(),
      "{{1, 9}, {3, 4}}"
    );
    assert_eq!(
      interpret("x = {{1, 2}, {3, 4}}; x[[1, 2]] = 9; x").unwrap(),
      "{{1, 9}, {3, 4}}"
    );
    assert_eq!(
      interpret("x = {{1, 2}, {3, 4}}; x[[2]][[1]] += 5; x").unwrap(),
      "{{1, 2}, {8, 4}}"
    );
  }

  /// The shape a Demonstration hit: a star-polygon ordering picks the
  /// vertices, and each is then read out of the reordered list.
  #[test]
  fn a_reordered_list_read_element_by_element() {
    assert_eq!(
      interpret(
        "v = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}}; \
         Table[v[[{1, 3, 2, 4}]][[i]], {i, 1, 4}]"
      )
      .unwrap(),
      "{{0, 1}, {0, -1}, {1, 0}, {-1, 0}}"
    );
  }
}

/// `` Developer`ToPackedArray `` — packing only ever happens for arrays whose
/// leaves already share one machine type, so it never changes how they print.
/// The type argument is what has a visible effect.
mod to_packed_array {
  use super::*;

  #[test]
  fn integer_array_keeps_integers() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, 2, 3}]").unwrap(),
      "{1, 2, 3}"
    );
  }

  /// Mixing integers and reals makes the array unpackable, so nothing is
  /// converted — the integers stay integers.
  #[test]
  fn mixed_array_is_left_alone() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, 2.5}]").unwrap(),
      "{1, 2.5}"
    );
  }

  #[test]
  fn nested_mixed_array_is_left_alone() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{{1, 2}, {3, 4.}}]").unwrap(),
      "{{1, 2}, {3, 4.}}"
    );
  }

  #[test]
  fn ragged_list_is_left_alone() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, {2, 3}}]").unwrap(),
      "{1, {2, 3}}"
    );
  }

  #[test]
  fn non_machine_numbers_are_left_alone() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1/2, 1}]").unwrap(),
      "{1/2, 1}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, x}]").unwrap(),
      "{1, x}"
    );
  }

  #[test]
  fn scalar_is_left_alone() {
    assert_eq!(interpret("Developer`ToPackedArray[5]").unwrap(), "5");
  }

  #[test]
  fn explicit_real_type_promotes_integers() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, 2}, Real]").unwrap(),
      "{1., 2.}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, 2.5}, Real]").unwrap(),
      "{1., 2.5}"
    );
  }

  /// The real type argument numericizes every exact leaf, rationals and
  /// symbolic constants included.
  #[test]
  fn explicit_real_type_numericizes_exact_leaves() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1/2, 3/2}, Real]").unwrap(),
      "{0.5, 1.5}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, Pi}, Real]").unwrap(),
      "{1., 3.141592653589793}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{2^70, 2^71}, Real]").unwrap(),
      "{1.1805916207174113*^21, 2.3611832414348226*^21}"
    );
  }

  /// Anything that has no machine real value keeps the array unpacked.
  #[test]
  fn explicit_real_type_leaves_non_reals_alone() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, Infinity}, Real]").unwrap(),
      "{1, Infinity}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{x, 1}, Real]").unwrap(),
      "{x, 1}"
    );
    // A non-vanishing imaginary part is not a real number.
    assert_eq!(
      interpret("Developer`ToPackedArray[{1. + I, 2.}, Real]").unwrap(),
      "{1. + 1.*I, 2.}"
    );
  }

  #[test]
  fn explicit_integer_type_does_not_demote_fractional_reals() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1.5, 2}, Integer]").unwrap(),
      "{1.5, 2}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, 1/2}, Integer]").unwrap(),
      "{1, 1/2}"
    );
  }

  /// Reals whose value is a whole number do become integers.
  #[test]
  fn explicit_integer_type_demotes_integral_reals() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1., 2.}, Integer]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{-2.0, 3}, Integer]").unwrap(),
      "{-2, 3}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{1. + 0. I}, Integer]").unwrap(),
      "{1}"
    );
  }

  /// A packed integer array holds machine integers, so bignums stay put.
  #[test]
  fn explicit_integer_type_rejects_non_machine_integers() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, 2^64}, Integer]").unwrap(),
      "{1, 18446744073709551616}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{2^70, 2^71}, Integer]").unwrap(),
      "{1180591620717411303424, 2361183241434822606848}"
    );
  }

  /// The complex type argument keeps both machine parts, so a vanishing
  /// imaginary part stays visible.
  #[test]
  fn explicit_complex_type_widens_every_leaf() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, 2}, Complex]").unwrap(),
      "{1. + 0.*I, 2. + 0.*I}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, 1/2}, Complex]").unwrap(),
      "{1. + 0.*I, 0.5 + 0.*I}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{1 + I, 2}, Complex]").unwrap(),
      "{1. + 1.*I, 2. + 0.*I}"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{{1, 2}, {3, 4}}, Complex]").unwrap(),
      "{{1. + 0.*I, 2. + 0.*I}, {3. + 0.*I, 4. + 0.*I}}"
    );
  }

  /// Automatic is the same as leaving the type out.
  #[test]
  fn automatic_type_behaves_like_no_type() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, 2.5}, Automatic]").unwrap(),
      "{1, 2.5}"
    );
  }

  #[test]
  fn unknown_type_stays_unevaluated() {
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, 2}, Rational]").unwrap(),
      "Developer`ToPackedArray[{1, 2}, Rational]"
    );
    assert_eq!(
      interpret("Developer`ToPackedArray[{1, 2}, \"Integer\"]").unwrap(),
      "Developer`ToPackedArray[{1, 2}, Integer]"
    );
  }

  #[test]
  fn no_arguments_emits_argt() {
    let r = interpret_with_stdout("Developer`ToPackedArray[]").unwrap();
    assert_eq!(r.result, "Developer`ToPackedArray[]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("Developer`ToPackedArray::argt")),
      "expected argt message, got {:?}",
      r.warnings
    );
  }

  /// ToPackedArray takes no options, so a third argument is either a
  /// non-option (nonopt) or an unknown option (optx).
  #[test]
  fn extra_arguments_emit_option_messages() {
    let r = interpret_with_stdout("Developer`ToPackedArray[{1, 2}, Real, 3]")
      .unwrap();
    assert_eq!(r.result, "Developer`ToPackedArray[{1, 2}, Real, 3]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("Developer`ToPackedArray::nonopt")),
      "expected nonopt message, got {:?}",
      r.warnings
    );

    let r =
      interpret_with_stdout("Developer`ToPackedArray[{1, 2}, a -> b]").unwrap();
    assert_eq!(r.result, "Developer`ToPackedArray[{1, 2}, a -> b]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("Developer`ToPackedArray::optx: Unknown option a")),
      "expected optx message, got {:?}",
      r.warnings
    );
  }

  #[test]
  fn packed_array_stays_a_list_for_downstream_functions() {
    assert_eq!(
      interpret("Length[Developer`ToPackedArray[N[{{1, 0}, {0, 1}}]]]")
        .unwrap(),
      "2"
    );
  }
}

/// `Sum` and `Product` are `HoldAll`, so Wolfram substitutes the *outermost*
/// iterator's value into the still-held inner sum before evaluating it.
/// Evaluating the innermost iterator first, with the outer variable left
/// symbolic, lets a catch-all definition (`f[0, _, _] = 0`) win over the
/// specific one (`f[0, 0, 0] = 1`) and silently returns a wrong total —
/// Project Euler 191 computes 1819130064 instead of 1918080160 that way.
mod multi_iterator_outermost_first {
  use super::super::case_helpers::assert_case;

  #[test]
  fn outer_variable_is_substituted_before_the_inner_sum_runs() {
    assert_case(
      r#"u[x_, y_] := x*10 + y; Sum[u[l, a], {l, 0, 0}, {a, 0, 2}]"#,
      r#"3"#,
    );
  }

  #[test]
  fn specific_definition_wins_over_catch_all() {
    assert_case(
      concat!(
        "f[0, 0, 0] = 1; f[0, _, _] = 0; ",
        "f[d_, l_, 0] := Sum[f[d - 1, l, a], {a, 0, 2}]; ",
        "f[d_, l_, a_] := f[d - 1, l, a - 1]; ",
        "Sum[f[1, l, a], {l, 0, 0}, {a, 0, 2}]"
      ),
      r#"2"#,
    );
  }

  #[test]
  fn project_euler_191_prize_strings() {
    assert_case(
      concat!(
        "maxAbsent = 2; maxLate = 1; ",
        "NumPrizeStrings[0, 0, 0] = 1; NumPrizeStrings[0, _, _] = 0; ",
        "NumPrizeStrings[d_, l_, 0] := NumPrizeStrings[d, l, 0] = ",
        "  Sum[NumPrizeStrings[d - 1, l, a], {a, 0, maxAbsent}] + ",
        "  If[l > 0, Sum[NumPrizeStrings[d - 1, l - 1, a], {a, 0, maxAbsent}], 0]; ",
        "NumPrizeStrings[d_, l_, a_] := NumPrizeStrings[d, l, a] = ",
        "  NumPrizeStrings[d - 1, l, a - 1]; ",
        "Table[Sum[NumPrizeStrings[n, l, a], {l, 0, maxLate}, {a, 0, maxAbsent}], {n, 1, 8}]"
      ),
      r#"{3, 8, 19, 43, 94, 200, 418, 861}"#,
    );
    assert_case(
      concat!(
        "maxAbsent = 2; maxLate = 1; ",
        "NumPrizeStrings[0, 0, 0] = 1; NumPrizeStrings[0, _, _] = 0; ",
        "NumPrizeStrings[d_, l_, 0] := NumPrizeStrings[d, l, 0] = ",
        "  Sum[NumPrizeStrings[d - 1, l, a], {a, 0, maxAbsent}] + ",
        "  If[l > 0, Sum[NumPrizeStrings[d - 1, l - 1, a], {a, 0, maxAbsent}], 0]; ",
        "NumPrizeStrings[d_, l_, a_] := NumPrizeStrings[d, l, a] = ",
        "  NumPrizeStrings[d - 1, l, a - 1]; ",
        "Sum[NumPrizeStrings[30, l, a], {l, 0, maxLate}, {a, 0, maxAbsent}]"
      ),
      r#"1918080160"#,
    );
  }

  #[test]
  fn product_substitutes_the_outer_iterator_too() {
    assert_case(
      r#"g[1, 1] = 5; g[_, _] = 2; Product[g[i, j], {i, 1, 2}, {j, 1, 2}]"#,
      r#"40"#,
    );
  }

  #[test]
  fn symbolic_and_dependent_bounds_still_work() {
    assert_case(r#"Sum[i*j, {i, 1, 3}, {j, 1, i}]"#, r#"25"#);
    assert_case(r#"Sum[i*j, {i, 1, 2}, {j, 1, 3}]"#, r#"18"#);
    assert_case(r#"Sum[i*j, {i, 1, n}, {j, 1, 2}]"#, r#"(3*n*(1 + n))/2"#);
  }
}

/// Wolfram bounds `Range` only by available memory, so a list of a few million
/// integers is ordinary ("Total[Select[Range[1999999], PrimeQ]]" is Project
/// Euler 10). Woxi used to refuse anything past a million with
/// `Range: result too large`.
mod large_range {
  use super::*;

  #[test]
  fn builds_lists_past_a_million() {
    assert_eq!(interpret("Length[Range[1999999]]").unwrap(), "1999999");
    assert_eq!(interpret("Last[Range[2, 1500000, 2]]").unwrap(), "1500000");
  }
}

/// Part 0 of an atom is its head, also at the end of a longer part
/// specification: `{k}[[1, 0]]` is `Symbol`, not a `Part::partd` complaint.
mod part_zero_of_an_atom_inside_a_spec {
  use super::*;

  #[test]
  fn the_head_of_a_nested_atom_is_reachable() {
    clear_state();
    let result = interpret_with_stdout("{k}[[1, 0]]").unwrap();
    assert_eq!(result.result, "Symbol");
    assert_eq!(result.stdout, "");
    assert_eq!(interpret("Defer[{k}][[1, 1, 0]]").unwrap(), "Symbol");
    assert_eq!(interpret("{{1.5}}[[1, 1, 0]]").unwrap(), "Real");
    assert_eq!(interpret("{\"s\"}[[1, 0]]").unwrap(), "String");
  }
}

/// A rational and a complex number are atoms — `AtomQ[1/2]` is True — even
/// though they are stored as `Rational[n, d]` and a Plus-Times tree. Every
/// positional function has to treat them the way it treats `5`, or a loop
/// like `a[[i]] = expr` keeps rewriting a number into an ever-bigger
/// expression: that is what made the fuzzer's Bernoulli script (below) run
/// for minutes instead of a fraction of a second.
mod atomic_numbers_have_no_parts {
  use super::*;

  #[test]
  fn part_of_a_rational_is_too_deep() {
    for spec in ["1", "2", "3", "-1"] {
      let result = interpret_with_stdout(&format!("(1/2)[[{spec}]]")).unwrap();
      assert_eq!(result.result, format!("(1/2)[[{spec}]]"));
      assert!(
        result.warnings.iter().any(|w| w.contains(&format!(
          "Part::partd: Part specification (-)[[{spec}]] is longer than depth of object."
        ))),
        "expected partd for [[{spec}]], got {:?}",
        result.warnings
      );
    }
  }

  #[test]
  fn part_of_a_complex_is_too_deep() {
    let result = interpret_with_stdout("(3 + 4 I)[[1]]").unwrap();
    assert_eq!(result.result, "(3 + 4*I)[[1]]");
    assert!(
      result.warnings.iter().any(|w| w.contains("Part::partd")),
      "expected partd, got {:?}",
      result.warnings
    );
    assert!(
      interpret_with_stdout("(3.5 + 2.5 I)[[2]]")
        .unwrap()
        .warnings
        .iter()
        .any(|w| w.contains("Part::partd"))
    );
  }

  /// Part 0 is still the head, and it is the number's own head — not the
  /// `Times`/`Plus` the value happens to be built from.
  #[test]
  fn part_zero_is_the_number_s_head() {
    assert_eq!(interpret("(1/2)[[0]]").unwrap(), "Rational");
    assert_eq!(interpret("Part[3 + 4 I, 0]").unwrap(), "Complex");
    assert_eq!(interpret("{1/2}[[1, 0]]").unwrap(), "Rational");
  }

  /// Reaching past one inside a longer specification is too deep as well.
  #[test]
  fn a_nested_rational_ends_the_path() {
    let result = interpret_with_stdout("{1/2}[[1, 1]]").unwrap();
    assert_eq!(result.result, "{1/2}[[1,1]]");
    assert!(
      result.warnings.iter().any(|w| w.contains("Part::partd")),
      "expected partd, got {:?}",
      result.warnings
    );
  }

  #[test]
  fn the_positional_functions_leave_them_alone() {
    clear_state();
    assert_eq!(interpret("ReplacePart[1/2, 1 -> 9]").unwrap(), "1/2");
    assert_eq!(
      interpret("ReplacePart[3 + 4 I, 1 -> 9]").unwrap(),
      "3 + 4*I"
    );
    // A rational renders in 2D in the message, as in wolframscript: the
    // message line holds the fraction bar.
    for (input, message) in [
      (
        "Delete[1/2, 1]",
        "Delete::partw: Part 1 of - does not exist.",
      ),
      (
        "Take[1/2, 1]",
        "Take::take: Cannot take positions 1 through 1 in -.",
      ),
      (
        "Drop[1/2, 1]",
        "Drop::drop: Cannot drop positions 1 through 1 in -.",
      ),
      (
        "Insert[1/2, 9, 1]",
        "Insert::ins: Cannot insert at position {1} in -",
      ),
      (
        "Extract[1/2, 1]",
        "Extract::partd: Part specification {1} is longer than depth of object.",
      ),
      (
        "MapAt[f, 1/2, 1]",
        "MapAt::partw: Part {1} of - does not exist.",
      ),
      (
        "Delete[3 + 4 I, 1]",
        "Delete::partw: Part 1 of 3 + 4 I does not exist.",
      ),
    ] {
      let result = interpret_with_stdout(input).unwrap();
      assert!(
        result.warnings.iter().any(|w| w.contains(message)),
        "expected {message:?} for {input}, got {:?}",
        result.warnings
      );
    }
  }
}

/// What a Part assignment reports when it cannot be carried out. Reaching
/// past an atom is `Set::partd` and names the left-hand side; a position the
/// expression does not have is `Set::partw` and names the expression; only a
/// symbol without a value is `Set::noval`. In every case the value stays as
/// it was.
mod part_assignment_failures {
  use super::*;

  // A plot's parts can be assigned, as the ErrorBarPlots package does with
  // `p[[1]] = p[[1]] /. …` (MonteCarloModelOfChargeRecombinationInFeldspars).
  #[test]
  fn assigning_into_a_rendered_graphic() {
    assert_eq!(
      interpret(
        "p = ListPlot[{{1, 2}, {2, 3}}]; \
         p[[1]] = p[[1]] /. Point[x_] :> {Red, Point[x]}; \
         {Head[p], Cases[p, {RGBColor[1, 0, 0], _Point}, Infinity]}"
      )
      .unwrap(),
      "{Graphics, {{RGBColor[1, 0, 0], Point[{{1., 2.}, {2., 3.}}]}}}"
    );
  }

  // An operator form has parts like any call: a rule's right side, a sum's
  // terms, an equation's sides.
  #[test]
  fn assigning_into_operator_forms() {
    assert_eq!(
      interpret("tt = {a -> 1, b -> 2}; tt[[2, 2]] = 0; tt").unwrap(),
      "{a -> 1, b -> 0}"
    );
    assert_eq!(interpret("r = x -> y; r[[1]] = z; r").unwrap(), "z -> y");
    assert_eq!(interpret("e = a + b; e[[2]] = c; e").unwrap(), "a + c");
    assert_eq!(interpret("q = a == b; q[[1]] = 5; q").unwrap(), "5 == b");
  }

  // A value rather than a variable at the base of a part assignment —
  // `#` filled in by a pure function (Demonstration
  // PolarVersusAxialVectors) — gets Set::setps and yields the new value;
  // it used to stop the evaluation.
  #[test]
  fn value_at_the_base() {
    clear_state();
    let r = woxi::interpret_with_stdout(
      "({#[[1]] -= 20, #[[2]], #[[3]] += 10} &)[{1, 2, 3}]",
    )
    .unwrap();
    assert_eq!(r.result, "{-19, 2, 13}");
    assert_eq!(
      r.warnings,
      vec![
        "Set::setps: {1, 2, 3} in the part assignment is not a symbol.",
        "Set::setps: {1, 2, 3} in the part assignment is not a symbol."
      ]
    );
    assert_eq!(interpret("Quiet[{1, 2, 3}[[1]] = 5]").unwrap(), "5");
  }

  fn failing(code: &str) -> (String, Vec<String>) {
    let result = interpret_with_stdout(code).unwrap();
    (result.result, result.warnings)
  }

  #[test]
  fn reaching_past_an_atom_is_partd() {
    for (code, value) in [
      ("a = 1/2; a[[1]] = 9; a", "1/2"),
      ("a = 1/2; a[[3]] = 9; a", "1/2"),
      ("a = 3 + 4 I; a[[1]] = 9; a", "3 + 4*I"),
      ("a = 2.5; a[[1]] = 9; a", "2.5"),
      ("a = 7; a[[1]] = 9; a", "7"),
      ("a = \"str\"; a[[1]] = 9; a", "str"),
    ] {
      clear_state();
      let (result, warnings) = failing(code);
      assert_eq!(result, value, "{code}");
      assert!(
        warnings.iter().any(|w| w.contains(
          "Set::partd: Part specification a[[1]] is longer than depth of object."
        ) || w.contains(
          "Set::partd: Part specification a[[3]] is longer than depth of object."
        )),
        "expected partd for {code}, got {warnings:?}"
      );
    }
  }

  /// The reported specification carries every index, spelled the way
  /// wolframscript spells it — without spaces.
  #[test]
  fn the_whole_specification_is_named() {
    for code in ["a = 1/2; a[[1,2]] = 9", "a = {1,2}; a[[1,2]] = 9"] {
      clear_state();
      let (_, warnings) = failing(code);
      assert!(
        warnings.iter().any(|w| w.contains(
          "Set::partd: Part specification a[[1,2]] is longer than depth of object."
        )),
        "expected the full spec for {code}, got {warnings:?}"
      );
    }
  }

  #[test]
  fn a_position_that_is_not_there_is_partw() {
    for (code, value, message) in [
      (
        "a = f[0,1]; a[[3]] = 9; a",
        "f[0, 1]",
        "Set::partw: Part 3 of f[0, 1] does not exist.",
      ),
      (
        "a = {1,2}; a[[5]] = 9; a",
        "{1, 2}",
        "Set::partw: Part 5 of {1, 2} does not exist.",
      ),
    ] {
      clear_state();
      let (result, warnings) = failing(code);
      assert_eq!(result, value, "{code}");
      assert!(
        warnings.iter().any(|w| w.contains(message)),
        "expected {message:?} for {code}, got {warnings:?}"
      );
    }
  }

  #[test]
  fn a_symbol_without_a_value_is_still_noval() {
    clear_state();
    let (result, warnings) = failing("freshPartNoval[[1]] = 9; freshPartNoval");
    assert_eq!(result, "freshPartNoval");
    assert!(
      warnings.iter().any(|w| w.contains(
        "Set::noval: Symbol freshPartNoval in part assignment does not have an immediate value."
      )),
      "expected noval, got {warnings:?}"
    );
  }

  /// Part 0 is the head: assigning to it re-heads the expression, and a list
  /// is just `List[…]`, so it can be re-headed and headed back.
  #[test]
  fn assigning_part_zero_replaces_the_head() {
    clear_state();
    assert_eq!(interpret("a = {1,2}; a[[0]] = g; a").unwrap(), "g[1, 2]");
    assert_eq!(interpret("a = f[1,2]; a[[0]] = List; a").unwrap(), "{1, 2}");
    assert_eq!(interpret("a = f[1,2]; a[[0]] = 5; a").unwrap(), "5[1, 2]");
  }

  /// Regression: a compound head assigned to part 0 was stored as a symbol
  /// named after its printed form, so reading it back gave a `Symbol`.
  #[test]
  fn a_compound_head_assigned_to_part_zero_stays_an_expression() {
    for (code, expected) in [
      (
        "a = {1, 2}; a[[0]] = p[q]; {a, a[[0]], Head[a[[0]]], a[[0]] === p[q]}",
        "{p[q][1, 2], p[q], p, True}",
      ),
      ("a = {1, 2}; a[[0]] = \"s\"; Head[a[[0]]]", "String"),
      ("a = {1, 2}; a[[0]] = 3; Head[a[[0]]]", "Integer"),
      ("a = {1, 2}; a[[0]] = #1 + #2 &; a", "3"),
      (
        "a = {{1, 2}, {3}}; a[[All, 0]] = p[q]; {a, Head[a[[2, 0]]]}",
        "{{p[q][1, 2], p[q][3]}, p}",
      ),
      // The other parts can still be assigned, and the head replaced again.
      ("a = {1, 2}; a[[0]] = p[q]; a[[1]] = 7; a", "p[q][7, 2]"),
      ("a = {1, 2}; a[[0]] = p[q]; a[[0]] = List; a", "{1, 2}"),
      // A graphic kept there is still a graphic.
      (
        "a = {1, 2}; a[[0]] = Graphics[Disk[]]; a[[1]] = 7; \
         {Head[a[[0]]], a[[0]] === Graphics[Disk[]], a[[1]]}",
        "{Graphics, True, 7}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  /// `a[[0, i]]` assigns into a compound head.
  #[test]
  fn assigning_into_a_compound_head() {
    for (code, expected) in [
      ("a = p[q][1, 2]; a[[0, 1]] = z; a", "p[z][1, 2]"),
      ("a = p[q][1, 2]; a[[0, 0]] = z; a", "z[q][1, 2]"),
      ("a = p[q][r][1, 2]; a[[0, 0, 1]] = z; a", "p[z][r][1, 2]"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  /// A negative position counts from the end of a call, just as it does for
  /// a list.
  #[test]
  fn a_negative_position_counts_from_the_end() {
    clear_state();
    assert_eq!(interpret("a = f[1,2]; a[[-1]] = 9; a").unwrap(), "f[1, 9]");
    assert_eq!(
      interpret("a = f[1,2,3]; a[[-2]] = 9; a").unwrap(),
      "f[1, 9, 3]"
    );
  }

  /// Descending below a head is too deep.
  #[test]
  fn part_zero_cannot_be_descended_into() {
    clear_state();
    let (_, warnings) = failing("a = f[1,2]; a[[0,1]] = 9");
    assert!(
      warnings.iter().any(|w| w.contains(
        "Set::partd: Part specification a[[0,1]] is longer than depth of object."
      )),
      "expected partd, got {warnings:?}"
    );
  }

  /// A part assignment stores the expression it rebuilt without evaluating
  /// it — reading the symbol is what evaluates it — so `Times[1, f[x]]`
  /// reads back as `f[x]`, and a part of it is a part of `f[x]`.
  #[test]
  fn the_rebuilt_expression_is_evaluated_when_read() {
    clear_state();
    assert_eq!(interpret("a = sC f[x]; a[[1]] = 1; Head[a]").unwrap(), "f");
    assert_eq!(interpret("a = sC f[x]; a[[1]] = 1; a[[0]]").unwrap(), "f");
    assert_eq!(
      interpret("ClearAll[g]; a = g[1,2]; g[x_,y_] := x+y; a[[1]] = 5; a")
        .unwrap(),
      "7"
    );
    // Once the value is a rational, its parts are out of reach again.
    clear_state();
    let result = interpret_with_stdout(
      "a = sC nt[0,4]; a[[1]] = 1/1; a[[2]] = 1/2; a[[1]]",
    )
    .unwrap();
    assert_eq!(result.result, "(1/2)[[1]]");
    assert!(
      result.warnings.iter().any(|w| w.contains("Part::partd")),
      "expected partd, got {:?}",
      result.warnings
    );
  }

  /// The same holds for a value left unevaluated deeper down: a list is
  /// handed to Part as it stands, so what comes *out* of it is evaluated.
  #[test]
  fn a_rebuilt_value_inside_a_list_is_evaluated_when_read() {
    clear_state();
    assert_eq!(
      interpret("a = {sC f[x]}; a[[1,1]] = 1; a[[1]]").unwrap(),
      "f[x]"
    );
    assert_eq!(
      interpret("a = {sC f[x]}; a[[1,1]] = 1; Head[a[[1]]]").unwrap(),
      "f"
    );
    assert_eq!(
      interpret("a = {sC f[x]}; a[[1,1]] = 1; a[[1,0]]").unwrap(),
      "f"
    );
    assert_eq!(
      interpret("a = {{sC f[x]}}; a[[1,1,1]] = 1; a[[1,1,0]]").unwrap(),
      "f"
    );
  }

  /// The fuzzer's Bernoulli script: every `a[[j]]` on the now-atomic `a`
  /// stays unevaluated, so the loop terminates instead of doubling the size
  /// of `a`'s value on each of its 200-odd iterations.
  #[test]
  fn a_loop_assigning_into_an_atom_terminates() {
    clear_state();
    let result = interpret_with_stdout(
      r#"
      bernoulli[n_] := Module[{a = sC ntaontArray[0, n + 2]},
        Do[
          a[[m]] = 1/m;
          If[m == 1 && a[[1]] != 0, Print[{m - 1, a[[1]]}]];
          Do[
           a[[j - 1]] = (j - 1)*(a[[j - 1]] - a[[j]]);
           If[j == 2 && a[[1]] != 0, Print[{m - 1, a[[1]]}]];
           , {j, m, 2, -1}];
          , {m, 1, n + 1}];
        ];
      bernoulli[6]
      "#,
    )
    .unwrap();
    let printed: Vec<&str> = result
      .stdout
      .lines()
      .filter(|line| line.starts_with('{'))
      .collect();
    assert_eq!(
      printed,
      ["{1, 1/2}", "{2, 2}", "{3, 2}", "{4, 2}", "{5, 2}", "{6, 2}"]
    );
  }
}

mod table_whole_valued_real_bounds {
  use super::*;

  // `3.` is a Real, so iterating over it yields Reals (`3.`, `4.`, …) even
  // though the value is whole.
  #[test]
  fn iterator_over_whole_valued_reals_stays_real() {
    for (input, expected) in [
      ("Table[i, {i, 3., 5., 1.}]", "{3., 4., 5.}"),
      ("Table[i, {i, 1., 3}]", "{1., 2., 3.}"),
      ("Table[i, {i, 1, 3., 1.}]", "{1., 2., 3.}"),
      ("Table[i, {i, 1, 5, 2}]", "{1, 3, 5}"),
      (
        "Do[s[j, i] = j + i, {j, 0., 1., 0.5}, {i, 3., 4., 1.}]; s[0.5, 4.]",
        "4.5",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}

mod table_real_step_accumulated_rounding {
  use super::*;

  // Repeatedly adding 0.05 to 0.25 overshoots 0.95 by a few ulps; the last
  // iterator value must still be included.
  #[test]
  fn table_real_step_keeps_last_value() {
    for (input, expected) in [
      ("Length[Table[a, {a, 0.25, 0.95, 0.05}]]", "15"),
      ("Length[Table[a, {a, 0.1, 0.7, 0.1}]]", "7"),
      ("Length[Table[a, {a, 0.95, 0.25, -0.05}]]", "15"),
      ("Length[Table[a, {a, 0, 1, 0.3}]]", "4"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}

/// `` Developer`FromPackedArray `` — Woxi has no packed arrays, so it returns
/// its argument, which also makes it usable as an option value.
mod from_packed_array {
  use super::*;

  #[test]
  fn returns_the_array() {
    assert_eq!(
      interpret("Developer`FromPackedArray[{1, 2.5, 3}]").unwrap(),
      "{1, 2.5, 3}"
    );
  }

  #[test]
  fn nested_array() {
    assert_eq!(
      interpret("Developer`FromPackedArray[{{1, 2}, {3, 4}}]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }

  #[test]
  fn usable_as_fourier_parameters() {
    assert_eq!(
      interpret(
        "InverseFourier[{1., 2.}, FourierParameters -> Developer`FromPackedArray[{-1, 1}]] == InverseFourier[{1., 2.}, FourierParameters -> {-1, 1}]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod table_machine_real_step {
  use super::*;

  /// The iterator value is `min + k*step`, not a running sum, so a machine
  /// real step accumulates no rounding: the last value lands exactly on the
  /// bound (it used to drift to `20.000000000000014`, which pushed
  /// `InterpolatingFunction` samples outside their domain).
  #[test]
  fn last_value_hits_bound_exactly() {
    clear_state();
    assert_eq!(interpret("Last[Table[t, {t, 0, 20, 0.1}]]").unwrap(), "20.");
    assert_eq!(
      interpret("Table[t, {t, 0, 1, 0.1}] == Range[0, 1, 0.1]").unwrap(),
      "True"
    );
  }

  #[test]
  fn exact_and_negative_steps_unchanged() {
    clear_state();
    assert_eq!(
      interpret("Table[t, {t, 1/2, 2, 1/4}]").unwrap(),
      "{1/2, 3/4, 1, 5/4, 3/2, 7/4, 2}"
    );
    assert_eq!(
      interpret("Table[t, {t, Pi, 3 Pi, Pi/2}]").unwrap(),
      "{Pi, (3*Pi)/2, 2*Pi, (5*Pi)/2, 3*Pi}"
    );
    assert_eq!(
      interpret("Table[t, {t, 1., 0., -0.25}]").unwrap(),
      "{1., 0.75, 0.5, 0.25, 0.}"
    );
  }
}

mod transpose_sparse_array {
  use super::*;

  #[test]
  fn transposes_like_its_dense_form() {
    clear_state();
    assert_eq!(
      interpret("Normal[Transpose[SparseArray[{{1, 2} -> 5, {3, 3} -> 1}]]]")
        .unwrap(),
      "{{0, 0, 0}, {5, 0, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn non_square_dimensions_swap() {
    clear_state();
    assert_eq!(
      interpret(
        "Dimensions[Transpose[SparseArray[{{1, 4} -> 1, {2, 2} -> 3}]]]"
      )
      .unwrap(),
      "{4, 2}"
    );
  }

  #[test]
  fn transposed_sparse_array_is_plottable() {
    clear_state();
    assert_eq!(
      interpret("Head[ArrayPlot[Transpose[SparseArray[{{1, 2} -> 5}]]]]")
        .unwrap(),
      "Graphics"
    );
  }
}

// A symbol's large lists are stored shared after the first lookup, so a read
// copies a pointer instead of the array. These pin the copy-on-write and
// re-evaluation semantics that sharing must keep.
mod shared_own_value_lists {
  use super::*;

  #[test]
  fn part_assignment_to_a_copy_leaves_the_original() {
    assert_eq!(
      interpret(
        "T = Range[20]; U = T; Length[U]; U[[1]] = 0; {T[[1]], U[[1]], Total[T]}"
      )
      .unwrap(),
      "{1, 0, 210}"
    );
  }

  #[test]
  fn nested_part_assignment_to_a_copy_leaves_the_original() {
    assert_eq!(
      interpret(
        "m = Table[i + j, {i, 20}, {j, 20}]; n = m; n[[2, 3]] = -1; {m[[2, 3]], n[[2, 3]]}"
      )
      .unwrap(),
      "{5, -1}"
    );
  }

  #[test]
  fn symbol_assigned_into_shared_list_is_reevaluated() {
    assert_eq!(
      interpret("T = Range[20]; Length[T]; T[[5]] = x; x = 3; T[[5]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn symbolic_list_picks_up_later_values() {
    assert_eq!(
      interpret("z = Table[y, {20}]; Length[z]; y = 2; Total[z]").unwrap(),
      "40"
    );
  }

  #[test]
  fn append_to_shared_list() {
    assert_eq!(
      interpret(
        "T = Range[20]; Length[T]; AppendTo[T, 21]; {Length[T], Last[T]}"
      )
      .unwrap(),
      "{21, 21}"
    );
  }

  // Every kept AppendTo result was a full copy of the list (the
  // `AppendTo[l, #] & /@ big` idiom: 4.8 GB in RauzyFractalsAsSteppedSurfaces).
  // The versions now share their storage.
  #[test]
  fn kept_append_to_results_share_storage() {
    assert_eq!(
      interpret(
        "um = {}; m0 = MemoryInUse[]; r = Table[AppendTo[um, i], {i, 5000}]; \
         {Length[r], Length[r[[2500]]], r[[2500, -1]], Total[um], \
          MemoryInUse[] - m0 < 2*10^8}"
      )
      .unwrap(),
      "{5000, 2500, 2500, 12502500, True}"
    );
  }

  #[test]
  fn append_to_shared_list_returns_the_grown_list() {
    assert_eq!(
      interpret("T = Range[20]; Length[T]; Length[AppendTo[T, 21]]").unwrap(),
      "21"
    );
    assert_eq!(
      interpret(
        "T = Range[20]; Length[T]; PrependTo[T, 0]; {T[[1]], Length[T]}"
      )
      .unwrap(),
      "{0, 21}"
    );
  }

  #[test]
  fn self_append_assignment_grows_a_list_in_a_loop() {
    assert_eq!(
      interpret(
        "xs = {{1., 2.}}; i = 0; \
         While[i < 2000, xs = Append[xs, {i, 2. i}]; i++]; \
         {Length[xs], Last[xs], xs[[1]]}"
      )
      .unwrap(),
      "{2001, {1999, 3998.}, {1., 2.}}"
    );
    assert_eq!(
      interpret("xs = {3}; xs = Prepend[xs, 1]; xs = Append[xs, xs]; xs")
        .unwrap(),
      "{1, 3, {1, 3}}"
    );
    // The assignment's value is the grown list.
    assert_eq!(
      interpret("xs = {1, 2}; Length[xs = Append[xs, 3]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn self_append_assignment_leaves_other_targets_alone() {
    // Not a list yet: `Append` reports its own error and `ys` is left holding
    // `Append[ys, 1]`, which re-reads `ys` without end on the next lookup.
    assert_eq!(
      interpret("ys = Append[ys, 1]; Head[ys]").unwrap(),
      "TerminatedEvaluation[RecursionLimit]"
    );
  }

  #[test]
  fn appending_another_symbol_is_an_ordinary_assignment() {
    assert_eq!(
      interpret("a = {1}; b = {2}; a = Append[b, 3]; {a, b}").unwrap(),
      "{{2, 3}, {2}}"
    );
  }

  #[test]
  fn part_assigned_list_is_read_back_by_part() {
    assert_eq!(
      interpret(
        "xs = Table[{i, 2 i}, {i, 1, 1500}]; xs[[1500, 2]] = 7.; \
         s = 0; Do[s += xs[[i, 1]], {i, 1500}]; {s, xs[[1500]]}"
      )
      .unwrap(),
      "{1125750, {1500, 7.}}"
    );
  }

  #[test]
  fn rational_and_complex_elements_stay_numbers() {
    assert_eq!(
      interpret("a = Table[i/2, {i, 20}]; Length[a]; {a[[3]], Head[a[[3]]]}")
        .unwrap(),
      "{3/2, Rational}"
    );
    assert_eq!(
      interpret("c = Table[i + I, {i, 20}]; Length[c]; c[[2]]").unwrap(),
      "2 + I"
    );
  }
}

mod part_of_pure_functions {
  use super::*;

  #[test]
  fn parts_of_a_function_are_its_body_and_parameters() {
    assert_eq!(interpret("(#1 + 1 &)[[1]]").unwrap(), "1 + #1");
    assert_eq!(interpret("(x + 1 &)[[0]]").unwrap(), "Function");
    assert_eq!(interpret("Function[{a}, a + 1][[1]]").unwrap(), "{a}");
    assert_eq!(interpret("Function[{a}, a + 1][[2]]").unwrap(), "1 + a");
    // The SphereIntersection idiom from the VanDerWaalsSurface Demonstration.
    assert_eq!(
      interpret("t = -50. + #1 &; Evaluate[t[[1]] < 0] &").unwrap(),
      "-50. + #1 < 0 & "
    );
  }

  #[test]
  fn missing_part_of_a_held_expression_does_not_loop() {
    assert_eq!(interpret("(#1 &)[[2]]").unwrap(), "(#1 & )[[2]]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.contains("Part::partw: Part 2 of #1 &  does not exist.")),
      "{msgs:?}"
    );
    assert_eq!(interpret("Hold[a][[5]]").unwrap(), "Hold[a][[5]]");
    assert_eq!(interpret("Hold[1 + 1][[1]]").unwrap(), "2");
  }
}

mod sparse_array_banded_patterns {
  use super::*;

  #[test]
  fn tridiagonal_pattern_rules() {
    assert_eq!(
      interpret(
        "Normal[SparseArray[{{i_, i_} -> 2, {i_, j_} /; Abs[i - j] == 1 -> -1}, {4, 4}]]"
      )
      .unwrap(),
      "{{2, -1, 0, 0}, {-1, 2, -1, 0}, {0, -1, 2, -1}, {0, 0, -1, 2}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{{i_, j_} /; j == i + 2 -> 1}, {3, 4}]]")
        .unwrap(),
      "{{0, 0, 1, 0}, {0, 0, 0, 1}, {0, 0, 0, 0}}"
    );
  }

  #[test]
  fn large_banded_matrix_times_vector() {
    // EstimatingACenteredOrnsteinUhlenbeckProcess builds a 2048 x 2048
    // tridiagonal SparseArray from pattern rules and multiplies it.
    assert_eq!(
      interpret(
        "n = 2048; s = SparseArray[{{i_, i_} -> 2, {i_, j_} /; Abs[i - j] == 1 -> -1}, {n, n}]; {Total[s . Range[n]], s[[1000, 1001]], s[[1000, 1002]]}"
      )
      .unwrap(),
      "{2049, -1, 0}"
    );
  }

  #[test]
  fn long_form_patterns_from_a_reloaded_definition() {
    // A SaveDefinitions Manipulate reloads `{i_, j_} /; …` as
    // `Condition[{Pattern[i, Blank[]], Pattern[j, Blank[]]}, …]`
    // (RaggedAutomatonDisk)
    assert_eq!(
      interpret(
        "Normal[SparseArray[{Condition[{Pattern[i, Blank[]], Pattern[j, Blank[]]}, i + j < 4] -> 1}, {3, 3}]]"
      )
      .unwrap(),
      "{{1, 1, 0}, {1, 0, 0}, {0, 0, 0}}"
    );
  }

  #[test]
  fn condition_reading_data_matches_every_position() {
    // A condition on the data rather than index arithmetic cannot be solved
    // for the matching positions: every position has to be tested (the
    // ElectronicStructureOf1DAnd2DQuasiperiodicSystems Hamiltonian)
    assert_eq!(
      interpret(
        "w = {L, S, L}; Normal[SparseArray[{{i_, j_} /; w[[i]] == S -> 7}, {3, 3}]]"
      )
      .unwrap(),
      "{{0, 0, 0}, {7, 7, 7}, {0, 0, 0}}"
    );
    assert_eq!(
      interpret(
        "w = {L, S, L}; Normal[SparseArray[{{i_, j_} /; And[(i - j) == 1, w[[j]] == L] -> 1, {i_, j_} /; And[(i - j) == -1, w[[i]] == S] -> t}, {3, 3}]]"
      )
      .unwrap(),
      "{{0, 0, 0}, {1, 0, t}, {0, 0, 0}}"
    );
  }
}

mod part_assignment_real_positions {
  use super::*;

  // wolframscript accepts integral machine reals as positions in a part
  // assignment; a fractional one is rejected and leaves the value alone.
  #[test]
  fn integral_reals_are_positions() {
    assert_eq!(
      interpret("w = {{0, 0}, {0, 0}}; w[[2., 1.]] = 1; w").unwrap(),
      "{{0, 0}, {1, 0}}"
    );
    assert_eq!(
      interpret("v = {1, 2, 3}; v[[2.]] = 5; v").unwrap(),
      "{1, 5, 3}"
    );
  }

  #[test]
  fn fractional_real_is_rejected() {
    assert_eq!(
      interpret("u = {1, 2}; {Quiet[u[[2.5]] = 9], u}").unwrap(),
      "{9, {1, 2}}"
    );
  }
}

mod list_valued_bare_iterator {
  use super::*;

  // `{v}` with v a list repeats once per element (wolframscript).
  #[test]
  fn table_and_do_repeat_per_element() {
    assert_eq!(
      interpret("v = {a, b}; {Table[k, {v}], Table[i, {i, 2}, {v}]}").unwrap(),
      "{{k, k}, {{1, 1}, {2, 2}}}"
    );
    assert_eq!(
      interpret("v = {a, b, c}; n = 0; Do[n++, {v}]; n").unwrap(),
      "3"
    );
  }

  #[test]
  fn symbolic_bound_still_rejected() {
    assert_eq!(interpret("Quiet[Do[1, {y}]]").unwrap(), "Do[1, {y}]");
  }
}

mod machine_real_iterators {
  use super::*;

  // min + k*step is one fused multiply-add: {c, 0.1, 3.1, 0.1} reaches
  // 1.8 and 1.3 exactly, in Table, Do and Range alike.
  #[test]
  fn fused_multiply_add_values() {
    assert_eq!(
      interpret(
        "InputForm[{Table[c, {c, 0.1, 3.1, 0.1}][[{6, 13, 18, 25}]], \
         Range[0.1, 3.1, 0.1][[{6, 13, 18, 25}]], \
         Reap[Do[Sow[c], {c, 0.1, 3.1, 0.1}]][[2, 1, {6, 13, 18, 25}]], \
         Table[c, {c, 0.1, 1, 1/10}][[{6, 7, 8}]]}]"
      )
      .unwrap(),
      "InputForm[{{0.6000000000000001, 1.3, 1.8, 2.5}, {0.6000000000000001, 1.3, 1.8, 2.5}, \
       {0.6000000000000001, 1.3, 1.8, 2.5}, {0.6000000000000001, 0.7000000000000001, 0.8}}]"
    );
  }

  // A fused min + k*step that cancels to within its rounding error is zero
  // at the end of the range: the product 100*0.01 is a hair over 1, yet
  // {x, -1, 0, 0.01} ends at 0. (so Sqrt[-x] stays real), in Table, Do, Sum
  // and Range alike. A zero crossing inside the range keeps its residue.
  #[test]
  fn values_cancelling_to_zero_are_zero() {
    assert_eq!(
      interpret(
        "InputForm[{Last[Table[x, {x, -1, 0, 0.01}]], \
         Last[Reap[Do[Sow[x], {x, -1, 0, 0.01}]][[2, 1]]], \
         Last[Table[x, {x, -1.2, 0, 0.01}]], \
         Last[Table[x, {x, 1, 0, -0.01}]], \
         Table[x, {x, -1, 1, 0.1}][[10 ;; 12]], \
         Range[-1, 1, 0.1][[10 ;; 12]], \
         Table[x, {x, -10, 10, 0.2}][[51]], \
         Sum[Boole[x == 0 && x === 0.], {x, -1, 0, 0.01}]}]"
      )
      .unwrap(),
      "InputForm[{0., 0., 0., 0., {-0.09999999999999995, 5.551115123125783*^-17, 0.10000000000000006}, {-0.09999999999999995, 5.551115123125783*^-17, 0.10000000000000006}, 5.551115123125783*^-16, 1}]"
    );
    assert_eq!(
      interpret(
        "Select[Table[{x, Sqrt[-2 x]}, {x, -1, 0, 0.01}], \
         !FreeQ[#, Complex] &]"
      )
      .unwrap(),
      "{}"
    );
  }

  // Definitions for machine-real arguments match SameQ arguments, which may
  // differ in their last bits; a later one replaces an earlier one.
  #[test]
  fn real_argument_definitions_match_same_q() {
    assert_eq!(
      interpret(
        "Do[memoReal[c] = c, {c, 0.1, 3.1, 0.1}]; {memoReal[1.8], memoReal[0.3], memoReal[2.9]}"
      )
      .unwrap(),
      "{1.8, 0.30000000000000004, 2.9000000000000004}"
    );
    assert_eq!(
      interpret(
        "memoReal2[0.3] = 1; memoReal2[0.30000000000000004] = 2; {memoReal2[0.3], DownValues[memoReal2]}"
      )
      .unwrap(),
      "{2, {HoldPattern[memoReal2[0.30000000000000004]] :> 2}}"
    );
  }

  // Iterator values are min + k*step: machine reals as soon as min or step
  // is one (values from wolframscript).
  #[test]
  fn table_do_sum_product() {
    assert_eq!(
      interpret(
        "InputForm[{Table[i, {i, 3., 5., 1.}], Table[i, {i, 0., 2}], \
         Table[i, {i, 1, 2, 1.}], Table[i, {i, 1, 2.}], Table[i, {i, 2.}], \
         Sum[i, {i, 1, 3, 1.}], Product[i, {i, 1., 3}], Product[x + i, {i, 1., 2}]}]"
      )
      .unwrap(),
      "InputForm[{{3., 4., 5.}, {0., 1., 2.}, {1., 2.}, {1, 2}, {1, 2}, 6., 6., \
       (1. + x)*(2. + x)}]"
    );
    assert_eq!(
      interpret("s = {}; Do[AppendTo[s, i], {i, 1., 2}]; InputForm[s]")
        .unwrap(),
      "InputForm[{1., 2.}]"
    );
  }

  #[test]
  fn machine_zero_exponent() {
    assert_eq!(
      interpret("InputForm[{x^0., (a + b)^0., 1^0., 1^2.5, {1, 2}^0.}]")
        .unwrap(),
      "InputForm[{1., 1., 1., 1., {1., 1.}}]"
    );
    assert_eq!(
      interpret("Quiet[{Infinity^0., 0^0.}]").unwrap(),
      "{Indeterminate, Indeterminate}"
    );
  }
}

mod map_over_held_heads {
  use super::*;

  // Map builds f[child] before evaluating, so a head that holds its
  // arguments keeps them unevaluated (wolframscript).
  #[test]
  fn held_children_stay_unevaluated() {
    assert_eq!(
      interpret(
        "{Reverse /@ Hold[m], Map[Print, Hold[1, 2]], Map[# + 1 &, Hold[x]], \
         Reverse /@ Transpose /@ Dynamic[mm], Map[f, g[1 + 1]]}"
      )
      .unwrap(),
      "{Hold[Reverse[m]], Hold[Print[1], Print[2]], Hold[(#1 + 1 & )[x]], \
       Dynamic[Reverse[Transpose[mm]]], g[f[2]]}"
    );
  }
}

mod small_gaps_from_notebooks {
  use super::*;

  // Values from wolframscript.
  #[test]
  fn permutation_cycles_with_head() {
    assert_eq!(
      interpret(
        "{PermutationCycles[{2, 1, 3, 5, 4}, Identity], \
         PermutationCycles[{1, 2, 3}, f]}"
      )
      .unwrap(),
      "{{{1, 2}, {3}, {4, 5}}, f[{{1}, {2}, {3}}]}"
    );
  }

  #[test]
  fn exponent_is_listable() {
    assert_eq!(
      interpret("{Exponent[x^2 y + y^5, {x, y}], Exponent[{x^2, x^3}, x]}")
        .unwrap(),
      "{{2, 5}, {2, 3}}"
    );
  }

  #[test]
  fn find_root_secant_with_bounds_and_nested_residual() {
    assert_eq!(
      interpret(
        "Chop[{x /. FindRoot[x^2 - 2, {x, 1, 2, 0, 3}], \
         x /. FindRoot[{{x^2}} == 4, {x, 1}]} - {Sqrt[2], 2}, 10^-10]"
      )
      .unwrap(),
      "{0, 0}"
    );
    assert_eq!(
      interpret("Quiet[FindRoot[Exp[x] - 5, {x, 1, 2, 0, 1}]]").unwrap(),
      "FindRoot[Exp[x] - 5, {x, 1, 2, 0, 1}]"
    );
  }

  #[test]
  fn legacy_real_image_type() {
    assert_eq!(
      interpret("ImageType[Image[{{0.1, 0.5}, {0.2, 1.}}, \"Real\"]]").unwrap(),
      "Real64"
    );
  }

  #[test]
  fn color_convert_spaces_lists_and_messages() {
    assert_eq!(
      interpret(
        "InputForm[{ColorConvert[{Red, Blue}, \"Grayscale\"], \
         ColorConvert[RGBColor[0.2, 0.4, 0.6], \"GrayLevel\"], \
         ImageColorSpace[ColorConvert[Image[{{{0.1, 0.2, 0.3}}}], \"RGBColor\"]]}]"
      )
      .unwrap(),
      "InputForm[{{GrayLevel[0.299], GrayLevel[0.114]}, \
       GrayLevel[0.36300000000000004], RGB}]"
    );
    assert_eq!(
      interpret(
        "Chop[List @@ ColorConvert[RGBColor[1, 0, 0], \"XYZColor\"] - \
         {0.43602191242669813, 0.22247517260243593, 0.013928134067434789}, 10^-12]"
      )
      .unwrap(),
      "{0, 0, 0}"
    );
    assert_eq!(
      interpret("Quiet[ColorConvert[Image[{{0.5}}], \"Foo\"]] // Head")
        .unwrap(),
      "ColorConvert"
    );
  }
}

mod replace_part_position_patterns {
  use super::*;

  #[test]
  fn a_condition_on_the_whole_position_list() {
    assert_eq!(
      interpret("ReplacePart[{{1, 2}, {3, 4}}, {i_, j_} /; i == j :> i]")
        .unwrap(),
      "{{1, 2}, {3, 2}}"
    );
    assert_eq!(
      interpret("ReplacePart[{{1, 2}, {3, 4}}, {i_} /; i > 1 -> x]").unwrap(),
      "{{1, 2}, x}"
    );
    assert_eq!(
      interpret(
        "ReplacePart[{{1, 2}, {3, 4}}, {i__} /; Length[{i}] == 2 && First[{i}] == 2 -> x]"
      )
      .unwrap(),
      "{{1, 2}, {x, x}}"
    );
  }

  #[test]
  fn anonymous_blanks_are_independent() {
    assert_eq!(
      interpret("ReplacePart[{{1, 2}, {3, 4}}, {_, _} -> x]").unwrap(),
      "{{x, x}, {x, x}}"
    );
    assert_eq!(
      interpret("ReplacePart[{a, b, c, d}, _?EvenQ -> x]").unwrap(),
      "{a, x, c, x}"
    );
  }

  // Only the subtrees a position can reach are rebuilt; these mix index
  // and pattern components so pruning must still find every position.
  #[test]
  fn deep_positions_beside_untouched_rows() {
    assert_eq!(
      interpret(
        "ReplacePart[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, {{_?OddQ, 2} -> x, {2, -1} -> y}]"
      )
      .unwrap(),
      "{{1, x, 3}, {4, 5, y}, {7, x, 9}}"
    );
    assert_eq!(
      interpret(
        "ReplacePart[{{a, {b, c}}, {d, {e, f}}}, {{2, 2, 1} -> x, {1, 2} -> y}]"
      )
      .unwrap(),
      "{{a, y}, {d, {x, f}}}"
    );
    // The first rule naming a position wins, however it is spelled.
    assert_eq!(
      interpret("ReplacePart[{{1, 2}, {3, 4}}, {{-1, 1} -> x, {2, 1} -> y}]")
        .unwrap(),
      "{{1, 2}, {x, 4}}"
    );
    assert_eq!(
      interpret("ReplacePart[{{1, 2}, {3, 4}}, {{3, 1} -> x}]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
    assert_eq!(
      interpret("ReplacePart[{f[1, 2], g[3]}, {2, 0} -> h]").unwrap(),
      "{f[1, 2], h[3]}"
    );
    assert_eq!(
      interpret("ReplacePart[Table[0, {3}, {3}], 1, {2, 3}]").unwrap(),
      "{{0, 0, 0}, {0, 0, 1}, {0, 0, 0}}"
    );
  }

  #[test]
  fn a_sparse_array_is_replaced_as_its_array() {
    assert_eq!(
      interpret(
        "Normal[ReplacePart[SparseArray[{}, {3, 3}], {r_, c_} /; r + c < 4 -> 5]]"
      )
      .unwrap(),
      "{{5, 5, 0}, {5, 0, 0}, {0, 0, 0}}"
    );
    assert_eq!(
      interpret("Head[ReplacePart[SparseArray[{}, {2, 2}], {1, 1} -> 5]]")
        .unwrap(),
      "SparseArray"
    );
  }
}

mod combinatorica_josephus {
  use super::*;

  // Combinatorica's InversePermutation is the built-in one (JosephusProblem
  // calls it with the context written out).
  #[test]
  fn qualified_inverse_permutation() {
    assert_eq!(
      interpret("Combinatorica`InversePermutation[{3, 1, 5, 2, 4}]").unwrap(),
      "{2, 4, 1, 5, 3}"
    );
  }

  #[test]
  fn elimination_rounds() {
    assert_eq!(
      interpret(
        "{Combinatorica`Josephus[5, 2], Combinatorica`Josephus[3, 5], \
         Combinatorica`Josephus[7, 3], Combinatorica`Josephus[0, 2]}"
      )
      .unwrap(),
      "{{3, 1, 5, 2, 4}, {3, 1, 2}, {6, 3, 1, 7, 5, 2, 4}, {}}"
    );
  }

  #[test]
  fn the_bare_name_once_the_package_is_loaded() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; InversePermutation[Josephus[5, 2]]"
      )
      .unwrap(),
      "{2, 4, 1, 5, 3}"
    );
  }
}

mod set_delayed_part {
  use super::*;

  #[test]
  fn stores_the_right_hand_side_unevaluated() {
    assert_eq!(
      interpret("oc = Table[{}, {4}]; oc[[1]] := x; x = 5; oc").unwrap(),
      "{5, {}, {}, {}}"
    );
    assert_eq!(
      interpret("Module[{oc = {1, 2}}, oc[[1]] := y; y = 3; oc]").unwrap(),
      "{3, 2}"
    );
  }

  #[test]
  fn failures_are_set_delayed_messages_and_failed() {
    let r = interpret_with_stdout("z = 3; z[[1]] := 4").unwrap();
    assert_eq!(r.result, "$Failed");
    assert_eq!(
      r.warnings,
      vec![
        "SetDelayed::partd: Part specification z[[1]] is longer than depth of object."
      ]
    );
    let r = interpret_with_stdout("q = {1, 2}; q[[5]] := 3").unwrap();
    assert_eq!(r.result, "$Failed");
    assert_eq!(
      r.warnings,
      vec!["SetDelayed::partw: Part 5 of {1, 2} does not exist."]
    );
  }
}

mod find_clusters_vectors {
  use super::*;

  #[test]
  fn groups_points_geometrically() {
    let d = "{{1, 2}, {1.1, 2}, {5, 5}, {5.2, 5.1}, {9, 1}, {9.1, 1.2}}";
    assert_eq!(
      interpret(&format!("Sort[Sort /@ FindClusters[{d}]]")).unwrap(),
      "{{{1, 2}, {1.1, 2}}, {{5, 5}, {5.2, 5.1}}, {{9, 1}, {9.1, 1.2}}}"
    );
    assert_eq!(
      interpret(&format!("Sort[Sort /@ FindClusters[{d}, 2]]")).unwrap(),
      "{{{9, 1}, {9.1, 1.2}}, {{1, 2}, {1.1, 2}, {5, 5}, {5.2, 5.1}}}"
    );
  }

  #[test]
  fn options_are_not_counted_as_arguments() {
    let d = "{{1, 2}, {1.1, 2}, {5, 5}, {5.2, 5.1}, {9, 1}, {9.1, 1.2}}";
    let r = interpret_with_stdout(&format!(
      "Length[FindClusters[{d}, 2, Method -> \"Optimize\", DistanceFunction -> EuclideanDistance]]"
    ))
    .unwrap();
    assert_eq!(r.result, "2");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }
}

mod combinatorica_random_graph {
  use super::*;

  // GraphUtilities` reads a Combinatorica graph: distances (Infinity
  // between components) and a shortest path (CoveringMaze).
  #[test]
  fn graph_utilities_on_a_combinatorica_graph() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; Needs[\"GraphUtilities`\"]; \
         g = FromUnorderedPairs[{{1, 2}, {2, 3}, {4, 5}}]; \
         {GraphDistanceMatrix[g][[1]], GraphPath[g, 1, 3]}"
      )
      .unwrap(),
      "{{0, 1, 2, Infinity, Infinity}, {1, 2, 3}}"
    );
  }

  #[test]
  fn combinatorica_empty_graph_and_add_edges() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         g = AddEdges[EmptyGraph[5], {{1, 3}, {5, 3}}]; \
         {V[EmptyGraph[5]], M[EmptyGraph[5]], Edges[g], V[g], \
          Edges[AddEdges[g, {2, 4}]], \
          Edges[AddEdges[EmptyGraph[3, True], {{3, 1}}]]}"
      )
      .unwrap(),
      "{5, 0, {{1, 3}, {3, 5}}, 5, {{1, 3}, {3, 5}, {2, 4}}, {{3, 1}}}"
    );
  }

  #[test]
  fn combinatorica_delete_edges_and_all_pairs_shortest_path() {
    // FromUnorderedPairs keeps duplicate pairs in their given order.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         g = FromUnorderedPairs[{{3, 1}, {1, 2}, {1, 2}, {2, 3}, {4, 5}}]; \
         {Edges[g], Edges[DeleteEdges[g, {2, 1}]], \
          Edges[DeleteEdges[g, {{1, 2}, {5, 4}}]], \
          Edges[DeleteEdges[g, {1, 2}, All]], V[DeleteEdges[g, {1, 2}]]}"
      )
      .unwrap(),
      "{{{1, 3}, {1, 2}, {1, 2}, {2, 3}, {4, 5}}, \
       {{1, 3}, {1, 2}, {2, 3}, {4, 5}}, {{1, 3}, {1, 2}, {2, 3}}, \
       {{1, 3}, {2, 3}, {4, 5}}, 5}"
    );
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         {AllPairsShortestPath[FromUnorderedPairs[{{1, 2}, {2, 3}, {4, 5}}]], \
          AllPairsShortestPath[FromOrderedPairs[{{1, 2}, {2, 3}}]], \
          Edges[DeleteEdges[FromOrderedPairs[{{1, 2}, {2, 3}}], {2, 1}]]}"
      )
      .unwrap(),
      "{{{0, 1, 2, Infinity, Infinity}, {1, 0, 1, Infinity, Infinity}, \
       {2, 1, 0, Infinity, Infinity}, {Infinity, Infinity, Infinity, 0, 1}, \
       {Infinity, Infinity, Infinity, 1, 0}}, \
       {{0, 1, 2}, {Infinity, 0, 1}, {Infinity, Infinity, 0}}, \
       {{1, 2}, {2, 3}}}"
    );
    // Weighted: machine-real lengths, integral ones back as integers.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         g = SetGraphOptions[FromUnorderedPairs[{{1, 2}, {2, 3}, {1, 3}}], \
           {{{1, 3}, EdgeWeight -> 5}, {{2, 1}, EdgeWeight -> 3/2}}]; \
         {g[[1]], AllPairsShortestPath[g]}"
      )
      .unwrap(),
      "{{{{1, 2}, EdgeWeight -> 3/2}, {{2, 3}}, {{1, 3}, EdgeWeight -> 5}}, \
       {{0, 1.5, 2.5}, {1.5, 0, 1}, {2.5, 1, 0}}}"
    );
  }

  #[test]
  fn combinatorica_set_graph_options_spec_lists() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         g = FromUnorderedPairs[{{1, 2}, {1, 2}, {2, 3}}]; \
         h = SetGraphOptions[g, {{1, 2}, EdgeWeight -> 4, EdgeColor -> Red}]; \
         {SetGraphOptions[g, {{2, 1}, EdgeColor -> Red}, One][[1]], \
          SetGraphOptions[h, {{1, 2}, EdgeColor -> Blue, EdgeLabel -> 1}][[1, 1]], \
          SetGraphOptions[g, {{{3, 2}, EdgeWeight -> 2}, {2, VertexColor -> Red}}, \
            EdgeStyle -> Thick][[{1, 3}]], \
          SetGraphOptions[g, {2, VertexColor -> Red}][[2, 2, 2]]}"
      )
      .unwrap(),
      "{{{{1, 2}, EdgeColor -> RGBColor[1, 0, 0]}, {{1, 2}}, {{2, 3}}}, \
       {{1, 2}, EdgeWeight -> 4, EdgeColor -> RGBColor[0, 0, 1], EdgeLabel -> 1}, \
       Graph[{{{1, 2}}, {{1, 2}}, {{2, 3}, EdgeWeight -> 2}}, EdgeStyle -> Thickness[Large]], \
       VertexColor -> RGBColor[1, 0, 0]}"
    );
  }

  #[test]
  fn combinatorica_from_cycles_and_permutation_with_cycle() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         {FromCycles[{{3, 1, 2}, {5, 4}}], FromCycles[{{a, b}, {c}}], \
          PermutationWithCycle[8, {3, 6}], PermutationWithCycle[5, {2, 4, 5}], \
          PermutationWithCycle[4, {}], ToCycles[FromCycles[{{1, 4, 2}, {3}}]]}"
      )
      .unwrap(),
      "{{2, 3, 1, 5, 4}, {b, a, c}, {1, 2, 6, 4, 5, 3, 7, 8}, {1, 4, 3, 5, 2}, \
       {1, 2, 3, 4}, {{4, 2, 1}, {3}}}"
    );
  }

  #[test]
  fn combinatorica_boolean_algebra() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         Table[{M[BooleanAlgebra[n]], V[BooleanAlgebra[n]]}, {n, 1, 5}]"
      )
      .unwrap(),
      "{{1, 2}, {4, 4}, {12, 8}, {32, 16}, {80, 32}}"
    );
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         ConnectedQ[BooleanAlgebra[4]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn combinatorica_graph_constructors() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; g = GridGraph[2, 3]; \
         {InputForm[g], InputForm[InduceSubgraph[g, {5, 1, 2}]], \
          InputForm[GridGraph[3, 1]], \
          InputForm[{CompleteGraph[0], CompleteGraph[1]}]}"
      )
      .unwrap(),
      "{InputForm[Graph[{{{1, 2}}, {{3, 4}}, {{5, 6}}, {{1, 3}}, {{2, 4}}, {{3, 5}}, {{4, 6}}}, \
       {{{1., 1.}}, {{2., 1.}}, {{1., 2.}}, {{2., 2.}}, {{1., 3.}}, {{2., 3.}}}]], \
       InputForm[Graph[{{{1, 2}}}, {{{1., 1.}}, {{2., 1.}}, {{1., 3.}}}]], \
       InputForm[Graph[{{{1, 2}}, {{2, 3}}}, {{{1., 0.}}, {{2., 0.}}, {{3., 0.}}}]], \
       InputForm[{Graph[{}, {}], Graph[{}, {{{0, 0}}}]}]}"
    );
    // The circle's vertex coordinates are machine cosines and sines, whose
    // last bit differs between platforms' libm, so they are compared to a
    // tolerance.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; g = CompleteGraph[3]; \
         {g[[1]], Max[Abs[Flatten[g[[2]]] - \
           Flatten[{{{-1/2, Sqrt[3]/2}}, {{-1/2, -Sqrt[3]/2}}, {{1, 0}}}]]] < 10^-14}"
      )
      .unwrap(),
      "{{{{1, 2}}, {{1, 3}}, {{2, 3}}}, True}"
    );
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         {ConnectedQ[GridGraph[2, 3]], ConnectedQ[InduceSubgraph[GridGraph[2, 3], {1, 6}]], \
          ConnectedQ[FromOrderedPairs[{{1, 2}, {3, 2}}]], \
          ConnectedQ[FromOrderedPairs[{{1, 2}, {3, 2}}], Strong], \
          ConnectedQ[FromOrderedPairs[{{1, 2}, {2, 1}}], Strong]}"
      )
      .unwrap(),
      "{True, False, True, False, True}"
    );
  }

  // One graph per isomorphism class, in Combinatorica's order: its first
  // edge bit vector, then the least remaining one.
  #[test]
  fn combinatorica_list_graphs() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         {Edges /@ ListGraphs[4, 2], Length /@ Table[ListGraphs[5, i], {i, 0, 10}], \
          Edges /@ ListGraphs[4, 3], Length[ListGraphs[4]]}"
      )
      .unwrap(),
      "{{{{1, 2}, {1, 3}}, {{1, 4}, {2, 3}}}, {1, 1, 2, 4, 6, 6, 6, 4, 2, 1, 1}, \
       {{{1, 2}, {1, 3}, {1, 4}}, {{2, 3}, {2, 4}, {3, 4}}, {{1, 4}, {2, 3}, {3, 4}}}, 11}"
    );
  }

  #[test]
  fn combinatorica_labeled_tree_and_radial_embedding() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; t = CodeToLabeledTree[{3, 3, 1}]; \
         {Edges[t], InputForm[Vertices[RadialEmbedding[t, 1]]], \
          InputForm[Vertices[RadialEmbedding[CodeToLabeledTree[{2, 2, 2, 5, 5}], 2]]]}"
      )
      .unwrap(),
      "{{{2, 3}, {3, 4}, {1, 3}, {1, 5}}, InputForm[{{0, 0}, {0.7071067811865475, \
       1.7071067811865475}, {0., 1.}, {-0.7071067811865475, 1.7071067811865475}, \
       {0., -1.}}], InputForm[{{0.7071067811865475, 0.7071067811865475}, {0, 0}, \
       {-0.7071067811865475, 0.7071067811865475}, {-0.7071067811865475, \
       -0.7071067811865475}, {0.7071067811865475, -0.7071067811865475}, \
       {1.0897902135516373, -1.6309863136978342}, {1.6309863136978342, \
       -1.0897902135516373}}]}"
    );
  }

  #[test]
  fn combinatorica_random_tree_is_a_radially_embedded_tree() {
    // Every size gives a connected graph on n vertices with n - 1 edges,
    // laid out radially around vertex 1 at the origin.
    assert_eq!(
      interpret(
        "Table[t = Combinatorica`RandomTree[n]; \
          {Combinatorica`V[t], Combinatorica`M[t], Combinatorica`ConnectedQ[t], \
           First[Combinatorica`Vertices[t]]}, {n, 1, 12}] == \
         Table[{n, n - 1, True, {0, 0}}, {n, 1, 12}]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("InputForm[Combinatorica`RandomTree[1]]").unwrap(),
      "InputForm[Combinatorica`Graph[{}, {{{0, 0}}}]]"
    );
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         {Edges[Combinatorica`RandomTree[2]], \
          Combinatorica`RandomTree[0], Combinatorica`RandomTree[x]}"
      )
      .unwrap(),
      "{{{1, 2}}, RandomTree[0], RandomTree[x]}"
    );
  }

  // Woxi Studio prints a Manipulate body and reads it back: the package's
  // `RandomTree`, printed by its short name, must not turn into System's.
  #[test]
  fn combinatorica_random_tree_survives_a_printed_round_trip() {
    assert_eq!(
      interpret(
        "Quiet[Get[\"Combinatorica`\"]]; Combinatorica`RandomTree; \
         s = ToString[Hold[Combinatorica`RandomTree[6]], InputForm]; \
         {s, Combinatorica`V[ReleaseHold[ToExpression[s]]]}"
      )
      .unwrap(),
      "{Hold[RandomTree[6]], 6}"
    );
  }

  #[test]
  fn exact_random_graph_has_exactly_e_distinct_edges() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; g = ExactRandomGraph[10, 10]; \
         {V[g], M[g], Length[Union[Sort /@ Edges[g]]], \
          M[ExactRandomGraph[5, 10]], M[ExactRandomGraph[5, 0]]}"
      )
      .unwrap(),
      "{10, 10, 10, 10, 0}"
    );
  }

  #[test]
  fn random_graph_and_its_matrices() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; g = RandomGraph[10, 0.4]; \
         {V[g], Dimensions[ToAdjacencyMatrix[g]], M[g] == Length[Edges[g]], \
          Total[Flatten[ToAdjacencyMatrix[g]]] == 2 M[g], \
          M[RandomGraph[6, 1]], M[RandomGraph[6, 0]]}"
      )
      .unwrap(),
      "{10, {10, 10}, True, True, 15, 0}"
    );
    assert_eq!(
      interpret("Combinatorica`KSubsets[Range[4], 2]").unwrap(),
      "{{1, 2}, {1, 3}, {1, 4}, {2, 3}, {2, 4}, {3, 4}}"
    );
    assert_eq!(
      interpret("Combinatorica`KSetPartitions[4, 2]").unwrap(),
      "{{{1, 2, 3}, {4}}, {{1, 2, 4}, {3}}, {{1, 2}, {3, 4}}, {{1, 3, 4}, {2}}, {{1, 3}, {2, 4}}, {{1, 4}, {2, 3}}, {{1}, {2, 3, 4}}}"
    );
    assert_eq!(
      interpret("Combinatorica`KSetPartitions[{a, b, c}, 2]").unwrap(),
      "{{{a, b}, {c}}, {{a, c}, {b}}, {{a}, {b, c}}}"
    );
    assert_eq!(
      interpret("Table[Length[Combinatorica`KSetPartitions[5, k]], {k, 0, 6}]")
        .unwrap(),
      "{0, 1, 15, 25, 10, 1, 0}"
    );
  }
}

mod combinatorica_show_graph {
  use super::*;

  #[test]
  fn show_graph_draws_edges_vertices_and_labels() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; g = FromUnorderedPairs[{{1,2},{2,3}}]; \
         {Head[ShowGraph[g]], Head[ShowLabeledGraph[g]], \
          Count[ShowGraph[g][[1]], _Line, Infinity], \
          Count[ShowGraph[g][[1]], _Disk, Infinity], \
          Count[ShowGraph[g][[1]], _Text, Infinity], \
          Count[ShowLabeledGraph[g][[1]], _Text, Infinity]}"
      )
      .unwrap(),
      "{Graphics, Graphics, 2, 3, 0, 3}"
    );
  }

  #[test]
  fn graph_with_options_and_colors_renders() {
    assert_eq!(
      interpret(
        "g = Combinatorica`Graph[{{{1,2}, Combinatorica`EdgeColor -> Red}}, \
         {{{0,0}, Combinatorica`VertexColor -> Blue}, {{1,1}}}, \
         Combinatorica`VertexStyle -> Disk[1/20]]; \
         {Combinatorica`V[g], \
          Head[Combinatorica`ShowLabeledGraph[g, ImageSize -> {200, 100}]], \
          MemberQ[Combinatorica`ShowGraph[g][[1]], {Red, _Line}, Infinity]}"
      )
      .unwrap(),
      "{2, Graphics, True}"
    );
  }

  #[test]
  fn cycle_is_the_closed_path_on_the_circular_embedding() {
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; g = Cycle[5]; \
         {Edges[g], Length[Vertices[g]], Vertices[g][[5]]}"
      )
      .unwrap(),
      "{{{1, 2}, {2, 3}, {3, 4}, {4, 5}, {1, 5}}, 5, {1., 0}}"
    );
    assert_eq!(
      interpret(
        "Combinatorica`Edges[Combinatorica`Cycle[3, Combinatorica`Directed]]"
      )
      .unwrap(),
      "{{1, 2}, {2, 3}, {3, 1}}"
    );
    // Too small for a cycle: left unevaluated.
    assert_eq!(interpret("Combinatorica`Cycle[2]").unwrap(), "Cycle[2]");
  }

  #[test]
  fn show_graph_fits_the_unit_square_and_cycles_a_vertex_color_list() {
    // The vertices are drawn in the unit square (Combinatorica's
    // NormalizeVertices), so other graphics placed there line up, and a
    // list of colors is handed out to the vertices in order, cyclically.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         Cases[ShowGraph[Cycle[4], VertexColor -> {Red, Blue, Green}], \
           {c_, Disk[p_, _]} :> {c, p}, Infinity]"
      )
      .unwrap(),
      "{{RGBColor[1, 0, 0], {0.5, 1.}}, {RGBColor[0, 0, 1], {0., 0.5}}, \
{RGBColor[0, 1, 0], {0.5, 0.}}, {RGBColor[1, 0, 0], {1., 0.5}}}"
    );
    // A single color paints every vertex; `Disk[s]` is the disk's diameter
    // as a fraction of the drawing's width (1.1 here, the unit square
    // padded by 0.05 on each side).
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         Union[Cases[ShowGraph[Cycle[6], VertexColor -> Blue, \
           VertexStyle -> Disk[0.1]], {c_, Disk[_, r_]} :> {c, r}, \
           Infinity]] /. r_Real :> Round[r, 0.0001]"
      )
      .unwrap(),
      "{{RGBColor[0, 0, 1], 0.055}}"
    );
  }

  #[test]
  fn show_graph_box_vertices_and_named_sizes() {
    // `VertexStyle -> Box[s]` draws every vertex as a square of side `s`
    // centered on it, `Large` being 0.07; a named `Disk` size is a
    // fraction of the drawing's width like a numeric one.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         {Cases[ShowGraph[Cycle[4], VertexStyle -> Box[Large]], \
            Rectangle[a_, b_] :> b - a, Infinity], \
          Count[ShowGraph[Cycle[4], VertexStyle -> Box[0.1]], _Disk, \
            Infinity], \
          Union[Cases[ShowGraph[Cycle[4], VertexStyle -> Disk[Large]], \
            Disk[_, r_] :> r, Infinity]]} /. r_Real :> Round[r, 0.0001]"
      )
      .unwrap(),
      "{{{0.07, 0.07}, {0.07, 0.07}, {0.07, 0.07}, {0.07, 0.07}}, 0, \
{0.0385}}"
    );
    // `Disk[Normal]` is the default vertex size.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         ShowGraph[Cycle[5], VertexStyle -> Disk[Normal]] === ShowGraph[Cycle[5]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn graph_from_an_empty_pair_list_has_one_vertex() {
    // Combinatorica builds an empty pair list into a single isolated
    // vertex, so it is isomorphic to the one-vertex graph.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         {FromUnorderedPairs[{}], V[FromOrderedPairs[{}]], \
          IsomorphicQ[FromUnorderedPairs[{}], First[ListGraphs[1, 0]]]}"
      )
      .unwrap(),
      "{Graph[{}, {{{1., 0}}}], 1, True}"
    );
  }

  #[test]
  fn show_graph_graph_wide_edge_color() {
    // A graph-wide `EdgeColor` paints every edge, but an edge's own color
    // wins; the graph-wide `VertexColor` still colors the Box vertices.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         g = Combinatorica`Graph[{{{1, 2}, EdgeColor -> Blue}, {{2, 3}}}, \
           {{{0, 0}}, {{1, 0}}, {{1, 1}}}]; \
         s = ShowGraph[g, EdgeColor -> Red, VertexColor -> Green, \
           VertexStyle -> Box[Small]]; \
         {Cases[s, {c_, _Line} :> c, Infinity], \
          Union[Cases[s, {c_, _Rectangle} :> c, Infinity]]}"
      )
      .unwrap(),
      "{{RGBColor[0, 0, 1], RGBColor[1, 0, 0]}, {RGBColor[0, 1, 0]}}"
    );
  }

  #[test]
  fn show_graph_sizes_follow_the_drawing_width() {
    // The tall Hasse diagram of the subsets of a 2-set is drawn 0.5 wide:
    // each axis of the normalized drawing is padded by 0.05, edges get the
    // default thickness of half a percent of the width, and a `Disk[0.05]`
    // vertex is a twentieth of the width across.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         g = ShowGraph[BooleanAlgebra[2], VertexStyle -> Disk[0.05]]; \
         {First[First[g]], Union[Cases[g, Disk[_, r_] :> r, Infinity]], \
          PlotRange /. Rest[List @@ g]} /. r_Real :> Round[r, 0.0001]"
      )
      .unwrap(),
      "{Thickness[0.005], {0.0125}, {{-0.05, 0.45}, {0.15, 1.05}}}"
    );
    // An explicit edge style replaces the default thickness.
    assert_eq!(
      interpret(
        "Needs[\"Combinatorica`\"]; \
         First[First[ShowGraph[Cycle[3], EdgeStyle -> Thick]]]"
      )
      .unwrap(),
      "Thickness[Large]"
    );
  }
}

mod part_without_index {
  use super::*;

  #[test]
  fn empty_part_brackets_return_the_expression() {
    assert_eq!(interpret("x[[]]").unwrap(), "x");
    assert_eq!(interpret("{1, 2, 3}[[]]").unwrap(), "{1, 2, 3}");
    assert_eq!(interpret("f[a][[]]").unwrap(), "f[a]");
  }

  #[test]
  fn part_with_one_argument_returns_the_expression() {
    assert_eq!(interpret("Part[{1, 2}]").unwrap(), "{1, 2}");
    assert_eq!(interpret("Part[g[x, y]]").unwrap(), "g[x, y]");
  }

  #[test]
  fn empty_part_brackets_chain_with_further_indices() {
    assert_eq!(interpret("{{1, 2}, {3, 4}}[[]][[2, 1]]").unwrap(), "3");
    assert_eq!(interpret("Part[{{1, 2}, {3, 4}}][[1]]").unwrap(), "{1, 2}");
  }

  #[test]
  fn held_part_prints_with_empty_brackets() {
    assert_eq!(interpret("Hold[Part[x]]").unwrap(), "Hold[x[[]]]");
  }
}

mod sort_machine_numbers {
  use super::*;

  // All-real and all-integer lists sort by value on a fast path; equal
  // values keep their order.
  #[test]
  fn reals_and_integers() {
    assert_eq!(
      interpret(
        "{Sort[{3., -0., 0., 1.5, -2.}], Sort[{3, 1, 2, -5}], \
         OrderedQ[Sort[RandomReal[1, 1000]]]}"
      )
      .unwrap(),
      "{{-2., 0., 0., 1.5, 3.}, {-5, 1, 2, 3}, True}"
    );
  }
}

// DeleteCases rebuilt kept compound elements as plain calls, so its rules
// came back as Rule[x, 1] calls that ReplaceAll did not apply
// (the PaperFolding demonstrations).
mod delete_cases_keeps_forms {
  use super::*;

  #[test]
  fn kept_rules_still_replace() {
    assert_eq!(interpret("x /. DeleteCases[{x -> 1}, 5]").unwrap(), "1");
    assert_eq!(
      interpret("Replace[x, DeleteCases[{x -> 1, y -> 2}, y -> 2]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret(
        "{1 + t, t} /. Flatten[DeleteCases[{{{t -> 1}}, {}, {{t -> 2}}}, {}], 1]"
      )
      .unwrap(),
      "{{2, 1}, {3, 2}}"
    );
  }

  #[test]
  fn deletes_inside_level_two() {
    assert_eq!(
      interpret("DeleteCases[{a + b + 1, c}, 1, 2]").unwrap(),
      "{a + b, c}"
    );
  }
}

mod part_of_held_pieces {
  use super::*;

  #[test]
  fn held_part_expression_is_evaluated_once_lifted_out() {
    clear_state();
    assert_eq!(interpret("x = {1, 2}; Hold[x[[2]]][[1]]").unwrap(), "2");
    assert_eq!(interpret("x = {1, 2}; Dynamic[x[[2]]][[1]]").unwrap(), "2");
  }

  #[test]
  fn multi_index_reaches_part_held_inside_a_wrapper() {
    clear_state();
    assert_eq!(
      interpret(
        "nl = {{\"a\", \"b\"}, {\"c\", \"d\"}}; \
         pm = Table[With[{j = j}, PopupMenu[Dynamic[nl[[j, j]]], {\"x\"}]], {j, 2}]; \
         {pm[[1, 1, 1]], pm[[2, 1, 1]]}"
      )
      .unwrap(),
      "{a, d}"
    );
  }

  #[test]
  fn failed_multi_index_part_stays_unevaluated() {
    clear_state();
    assert_eq!(
      interpret("{{1, 2}}[[1, 1, 1]]").unwrap(),
      "{{1, 2}}[[1,1,1]]"
    );
  }
}

// A NumericArray stands for its array: structural list functions and Part
// give a NumericArray of the same type, summaries give plain values, as in
// Wolfram. Regression: Length gave 2 and na[[2]] the type tag, and Take
// failed (HistogramThresholdByMaxContourContrast).
mod numeric_array_list_operations {
  use super::*;

  #[test]
  fn structural_functions_and_part() {
    clear_state();
    assert_eq!(
      interpret(
        "na = NumericArray[Range[10], \"Integer32\"]; \
         m = NumericArray[{{1, 2, 3}, {4, 5, 6}}, \"Integer32\"]; \
         {Normal[Take[na, 3]], Normal[Drop[na, 3]], Head[Reverse[na]], \
         Total[na], Max[na], Length[na], na[[2]], Normal[na[[2 ;; 4]]], \
         m[[1, 2]], Head[m[[1]]], Normal[m[[All, 2]]], \
         Normal[Transpose[m]], Total[m], Length[Normal[Join[na, na]]], \
         Take[m, 1]}"
      )
      .unwrap(),
      "{{1, 2, 3}, {4, 5, 6, 7, 8, 9, 10}, NumericArray, 55, 10, 10, 2, \
       {2, 3, 4}, 2, NumericArray, {2, 5}, {{1, 4}, {2, 5}, {3, 6}}, \
       {5, 7, 9}, 20, NumericArray[<1,3>, Integer32]}"
    );
  }
}

mod random_prime_big_bounds {
  use super::*;

  #[test]
  fn bounds_past_machine_integers() {
    assert_eq!(
      interpret(
        "r = RandomPrime[{10^49, 10^50}, 2]; \
         {Length[r], And @@ PrimeQ[r], And @@ (10^49 <= # <= 10^50 & /@ r)}"
      )
      .unwrap(),
      "{2, True, True}"
    );
    assert_eq!(
      interpret(
        "p = RandomPrime[10^45]; \
         {PrimeQ[p], p < 10^45, Dimensions[RandomPrime[{10^40, 10^41}, {2, 3}]]}"
      )
      .unwrap(),
      "{True, True, {2, 3}}"
    );
  }
}

mod ordering_sequence_spec {
  use super::*;

  #[test]
  fn sequence_specs_take_from_the_ordering() {
    assert_eq!(
      interpret(
        "{Ordering[{5, 1, 4, 2, 3}, {2, 4}], Ordering[{5, 1, 4, 2, 3}, {-3, -1}], \
         Ordering[{5, 1, 4, 2, 3}, {2, 4, 2}], Ordering[{1., 2., 3.}, {2, 2}]}"
      )
      .unwrap(),
      "{{4, 5, 3}, {5, 3, 1}, {4, 3}, {2}}"
    );
    assert_eq!(
      interpret("Quiet[Ordering[{5, 1, 4, 2, 3}, {4, 2}]]").unwrap(),
      "Ordering[{5, 1, 4, 2, 3}, {4, 2}]"
    );
  }
}

mod stored_nearest_function {
  use super::*;

  // A NearestFunction object as wolframscript stores it in a notebook
  // records its construction in a trailing Hold[Nearest[…]].
  #[test]
  fn applies_the_recorded_nearest() {
    assert_eq!(
      interpret(
        "f = NearestFunction[1, {3, 1}, 1, {1, 2, 3}, Automatic, \
         Hold[Nearest[{1, 2, 3} -> {a, b, c}]]]; {f[2.2], f[2.6, 2]}"
      )
      .unwrap(),
      "{{b}, {c, b}}"
    );
  }
}

// The canonical comparator is a total order even for machine NaN (which a
// failed numeric search can leave behind): sorting such a list must not
// panic with "comparison does not implement a total order".
#[test]
fn canonical_order_is_total_with_nan() {
  use woxi::syntax::Expr;
  let pair =
    |a: f64, b: f64| Expr::List(vec![Expr::Real(a), Expr::Real(b)].into());
  let mut items: Vec<Expr> = (0..60)
    .map(|i| {
      if i % 7 == 3 {
        pair(f64::NAN, f64::NAN)
      } else {
        pair(4.0 + (i * 37 % 23) as f64 / 10.0, 0.5 + (i % 5) as f64)
      }
    })
    .collect();
  items.sort_by(woxi::functions::list_helpers_ast::sorting::canonical_cmp);
  assert_eq!(items.len(), 60);
}

mod array_pad_named_schemes {
  use super::*;

  #[test]
  fn fixed_and_reversed_and_multidimensional() {
    // "Fixed" and "Reversed" padded with the strings themselves, and the
    // schemes only took flat lists.
    assert_eq!(
      interpret(
        "{ArrayPad[{0., 0.5, 1.}, 3, \"Fixed\"], ArrayPad[{1, 2, 3}, 1, \"Reversed\"], \
         ArrayPad[{{1, 2}, {3, 4}}, 1, \"Fixed\"], \
         ArrayPad[{{1, 2}, {3, 4}}, {{1, 0}, {0, 2}}, \"Periodic\"], \
         ArrayPad[{1, 2, 3}, 5, \"Reflected\"]}"
      )
      .unwrap(),
      "{{0., 0., 0., 0., 0.5, 1., 1., 1., 1.}, {1, 1, 2, 3, 3}, \
       {{1, 1, 2, 2}, {1, 1, 2, 2}, {3, 3, 4, 4}, {3, 3, 4, 4}}, \
       {{3, 4, 3, 4}, {1, 2, 1, 2}, {3, 4, 3, 4}}, \
       {2, 1, 2, 3, 2, 1, 2, 3, 2, 1, 2, 3, 2}}"
    );
  }
}

mod map_results_splice_like_a_list {
  use super::*;

  #[test]
  fn sequence_and_unevaluated_results() {
    // The mapped results stayed as `Sequence[1, 1]` and `Unevaluated[…]`
    // elements; evaluating the list splices and unwraps them.
    assert_eq!(
      interpret(
        "g[x_] := Sequence[x, x]; \
         {Map[g, {1, 2}], \
          Map[If[# == 1, Unevaluated[Sequence[]], #] &, {1, 2}], \
          Map[If[# == 1, Unevaluated[1 + 1], #] &, {1, 2}], \
          Map[If[# == 0, Unevaluated[Sequence[]], #] &, {{1, 0}, {0, 2}}, {2}], \
          MapIndexed[If[#1 === 0, Unevaluated[Sequence[]], {#1, #2}] &, {1, 0, 2}], \
          MapIndexed[If[#1 === 0, Unevaluated[Sequence[]], {#1, #2}] &, {{1, 0}, {0, 2}}, {2}]}"
      )
      .unwrap(),
      "{{1, 1, 2, 2}, {2}, {2, 2}, {{1}, {2}}, {{1, {1}}, {2, {3}}}, \
       {{{1, {1, 1}}}, {{2, {2, 2}}}}}"
    );
  }

  #[test]
  fn an_unevaluated_body_keeps_its_wrapper() {
    assert_eq!(
      interpret("Length[Map[Unevaluated[Sequence[]] &, {1, 2}]]").unwrap(),
      "2"
    );
  }
}

/// Linear feedback shift registers (PatternsFromDeBruijnSequences); every
/// sequence wolframscript-verified.
mod shift_register_sequence {
  use super::*;

  #[test]
  fn characteristic_polynomials() {
    assert_eq!(
      interpret("ShiftRegisterSequence[1 + x + x^4, Modulus -> 2]").unwrap(),
      "{0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1}"
    );
    assert_eq!(
      interpret("ShiftRegisterSequence[2 + x + x^2, Modulus -> 3]").unwrap(),
      "{0, 1, 2, 2, 0, 2, 1, 1}"
    );
    assert_eq!(
      interpret("ShiftRegisterSequence[1 + x + x^4, 20]").unwrap(),
      "{0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0}"
    );
  }

  // The default polynomial of a degree is the binary primitive one with
  // the fewest terms and the first exponents.
  #[test]
  fn default_polynomials() {
    assert_eq!(
      interpret("ShiftRegisterSequence /@ {2, 3}").unwrap(),
      "{{0, 1, 1}, {0, 0, 1, 0, 1, 1, 1}}"
    );
    assert_eq!(
      interpret(
        "{ShiftRegisterSequence[5] === ShiftRegisterSequence[1 + x^2 + x^5], \
         ShiftRegisterSequence[8] === ShiftRegisterSequence[1 + x + x^2 + x^7 + x^8], \
         ShiftRegisterSequence[16] === ShiftRegisterSequence[1 + x + x^3 + x^12 + x^16]}"
      )
      .unwrap(),
      "{True, True, True}"
    );
  }
}

mod drop_step_ranges {
  use super::*;

  // A stepped Drop range that does not fit the list is reported and left
  // unevaluated; it used to abort the whole evaluation with a hard error.
  #[test]
  fn an_out_of_range_step_spec_is_reported() {
    clear_state();
    let result = interpret_with_stdout("Drop[{c}, {5, -1, -1}]").unwrap();
    assert_eq!(result.result, "Drop[{c}, {5, -1, -1}]");
    assert_eq!(
      result.warnings,
      vec![
        "Drop::drop: Cannot drop positions 5 through -1 in {c}.".to_string()
      ]
    );
  }

  // Drop reads {m, n, s} exactly as Take does.
  #[test]
  fn drop_validates_ranges_like_take() {
    clear_state();
    assert_eq!(
      interpret(
        "Quiet[{Drop[{a, b, c}, {5, 2, 1}], Drop[{a, b, c}, {4, 3, 1}], \
          Drop[{a, b, c}, {2, 0, -1}], Drop[{a, b, c}, {0, 2, 1}], \
          Drop[{a, b, c, d}, {1, -1, 2}], Drop[{a, b, c, d}, {-1, 1, -2}]}]"
      )
      .unwrap(),
      "{Drop[{a, b, c}, {5, 2, 1}], {a, b, c}, Drop[{a, b, c}, {2, 0, -1}], \
       Drop[{a, b, c}, {0, 2, 1}], {b, d}, {a, c}}"
    );
  }

  // A start of 0 sits one past the last element for a positive step, where
  // only an empty span may begin; `{k}` is the span `{k, k}`. `{5, 4}` on
  // three elements is out of range, not empty.
  #[test]
  fn zero_start_and_single_position_specs() {
    clear_state();
    assert_eq!(
      interpret(
        "Quiet[{Drop[{}, {0}], Drop[{}, {0, 0, 10}], Take[{}, {0}], \
          Drop[{a}, {0}], Take[{a}, {0, -1}], Take[{a}, {0, 1}], \
          Drop[{a, b, c}, {0, -1}], Drop[{a, b, c}, {5, 4}], \
          Take[{a, b}, {0, 1, -1}]}]"
      )
      .unwrap(),
      "{{}, {}, {}, Drop[{a}, {0}], {}, {}, {a, b, c}, \
       Drop[{a, b, c}, {5, 4}], Take[{a, b}, {0, 1, -1}]}"
    );
    assert_eq!(
      interpret(
        "Quiet[{StringTake[\"\", {0}], StringDrop[\"\", {0}], \
          StringTake[\"ab\", {0}]}]"
      )
      .unwrap(),
      "{, , StringTake[ab, {0}]}"
    );
  }
}

mod list_edge_specs {
  use super::*;

  // A range whose end sits right before its start (in the step's
  // direction) is empty whatever the step; anything else reversed is not.
  #[test]
  fn adjacent_reversed_ranges_are_empty() {
    clear_state();
    assert_eq!(
      interpret(
        "Quiet[{Take[Range[6], {4, 3, 2}], Take[Range[6], {5, 6, -2}], \
          Take[Range[6], {4, 2, 2}], Take[Range[6], {4, 6, -2}]}]"
      )
      .unwrap(),
      "{{}, {}, Take[{1, 2, 3, 4, 5, 6}, {4, 2, 2}], \
       Take[{1, 2, 3, 4, 5, 6}, {4, 6, -2}]}"
    );
  }

  // TakeDrop reports a spec that does not fit as its own ::iseq.
  #[test]
  fn take_drop_reports_its_own_spec() {
    clear_state();
    let result = interpret_with_stdout("TakeDrop[{c, x}, 10]").unwrap();
    assert_eq!(result.result, "TakeDrop[{c, x}, 10]");
    assert_eq!(
      result.warnings,
      vec![
        "TakeDrop::iseq: Invalid sequence specification 10 for an expression \
         of length 2."
          .to_string()
      ]
    );
  }

  // A refused Take or Drop keeps a span as it was written.
  #[test]
  fn a_refused_span_spec_is_kept() {
    clear_state();
    assert_eq!(
      interpret(
        "Quiet[ToString[{Take[{{0}}, 1;;-3], Drop[{a}, 1;;5]}, InputForm]]"
      )
      .unwrap(),
      "{Take[{{0}}, 1 ;; -3], Drop[{a}, 1 ;; 5]}"
    );
  }

  // Subtract is Listable: lists of different lengths leave it unevaluated.
  #[test]
  fn subtract_threads_over_lists() {
    clear_state();
    assert_eq!(
      interpret(
        "Quiet[{Subtract[{1, 2}, {a, b, c}], Subtract[{1, {2, 3}}, {a, {b}}], \
        Subtract[3, {a, b}]}]"
      )
      .unwrap(),
      "{{1, 2} - {a, b, c}, {1 - a, {2, 3} - {b}}, {3 - a, 3 - b}}"
    );
  }

  // MinimalBy and MaximalBy rank non-numeric keys in canonical order.
  #[test]
  fn extremal_by_uses_canonical_order() {
    clear_state();
    assert_eq!(
      interpret(
        "{MinimalBy[{f[1], f[1], a, 2, 0}, Head], MaximalBy[{f[1], a, 2}, Head], \
          MinimalBy[{\"b\", \"a\", \"C\"}, Identity]}"
      )
      .unwrap(),
      "{{f[1], f[1]}, {a}, {a}}"
    );
  }

  // Ragged lists: ArrayPad pads them as vectors, Accumulate and
  // MovingAverage refuse them.
  #[test]
  fn ragged_lists() {
    clear_state();
    let result = interpret_with_stdout(
      "{ArrayPad[{{1, 2}, {3}}, 1, x], Accumulate[{{1, 2}, {3}}], \
        MovingAverage[{{1, 2}, {3}}, 2]}",
    )
    .unwrap();
    assert_eq!(
      result.result,
      "{{x, {1, 2}, {3}, x}, Accumulate[{{1, 2}, {3}}], \
       MovingAverage[{{1, 2}, {3}}, 2]}"
    );
    assert_eq!(
      result.warnings,
      vec![
        "Accumulate::tdlen: Objects of unequal length in {{1, 2}, {3}} cannot \
         be added."
          .to_string(),
        "MovingAverage::vecmat: Argument {{1, 2}, {3}} at position 1 is \
         neither a nonempty vector nor a nonempty matrix."
          .to_string()
      ]
    );
  }
}

// A rule whose position cannot lie inside the dimensions is reported with
// SparseArray::posd and the call stays unevaluated — it is not an array, so
// matrix functions leave it alone too. Found by the crash fuzzer, where an
// out-of-range SparseArray fed a LinearSolve that then blew up.
mod sparse_array_misplaced_rules {
  use super::*;

  #[test]
  fn out_of_range_rule_reports_posd() {
    let r = woxi::interpret_with_stdout("SparseArray[{{3, 1} -> 1}, {2, 2}]")
      .unwrap();
    assert_eq!(r.result, "SparseArray[{{3, 1} -> 1}, {2, 2}]");
    assert_eq!(
      r.warnings,
      vec![
        "SparseArray::posd: The left-hand side of {3, 1} -> 1 in {{3, 1} -> 1} \
         is not a position or a pattern that will match the position of an \
         element in an array with dimensions {2, 2}."
      ]
    );
    // Wrong rank, zero index, out-of-range index next to a pattern.
    for code in [
      "SparseArray[{{1} -> 1}, {2, 2}]",
      "SparseArray[{{0, 1} -> 1}, {2, 2}]",
      "SparseArray[{{3, _} -> 1}, {2, 2}]",
    ] {
      let r = woxi::interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, code, "{code}");
      assert_eq!(r.warnings.len(), 1, "{code}");
    }
    // A scalar dimension is spelled out to the position's rank.
    let r =
      woxi::interpret_with_stdout("SparseArray[{{5, 1} -> 1}, 4]").unwrap();
    assert!(r.warnings[0].ends_with("with dimensions {4, 4}."));
  }

  #[test]
  fn valid_positions_still_build() {
    assert_eq!(
      interpret("Normal[SparseArray[{-1 -> 1}, {2}]]").unwrap(),
      "{0, 1}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{{i_, i_} -> 1}, {2, 2}]]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
    assert_eq!(
      interpret("Dimensions[SparseArray[{{1, 1, 1} -> 1}, 4]]").unwrap(),
      "{4, 4, 4}"
    );
  }

  /// `{pos1, pos2, ...} -> v` sets every listed position, so each position
  /// is checked against the dimensions on its own. Regression: a list of
  /// three matrix positions was read as one rank-3 position and rejected
  /// with SparseArray::posd for a rank-2 array.
  #[test]
  fn position_lists_are_checked_per_position() {
    for (code, expected) in [
      (
        "Normal[SparseArray[{{1, 1}, {1, 2}, {1, 3}} -> 1, {1, 5}]]",
        "{{1, 1, 1, 0, 0}}",
      ),
      (
        "Normal[SparseArray[{{1, 1}, {2, 2}, {3, 3}} -> x, {3, 3}]]",
        "{{x, 0, 0}, {0, x, 0}, {0, 0, x}}",
      ),
      (
        "Normal[SparseArray[{{1, 2}, {1, 3}, {1, 5}} -> {a, b, c}, {1, 5}]]",
        "{{0, a, b, 0, c}}",
      ),
      (
        "Normal[SparseArray[{{1}, {2}, {4}} -> 7, 5]]",
        "{7, 7, 0, 7, 0}",
      ),
      (
        "Normal[SparseArray[{{1, 1}, {2, 1}, {2, 2}} -> 1, 2]]",
        "{{1, 0}, {1, 1}}",
      ),
    ] {
      let r = woxi::interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, expected, "{code}");
      assert!(r.warnings.is_empty(), "{code}: {:?}", r.warnings);
    }
    // One listed position out of range still reports posd.
    let r = woxi::interpret_with_stdout(
      "SparseArray[{{1, 1}, {1, 2}, {1, 7}} -> 1, {1, 5}]",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "SparseArray[{{1, 1}, {1, 2}, {1, 7}} -> 1, {1, 5}]"
    );
    assert_eq!(r.warnings.len(), 1, "{:?}", r.warnings);
  }

  #[test]
  fn matrix_functions_leave_it_unevaluated() {
    let r = woxi::interpret_with_stdout(
      "LinearSolve[SparseArray[{{3, 1} -> 1}, {2, 2}], {1, 2}]",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "LinearSolve[SparseArray[{{3, 1} -> 1}, {2, 2}], {1, 2}]"
    );
    assert_eq!(r.warnings.len(), 1, "{:?}", r.warnings);
  }
}

// LinearSolve rejects a coefficient argument that is not a nonempty
// rectangular matrix with LinearSolve::matrix.
mod linear_solve_matrix_message {
  #[test]
  fn non_matrix_argument() {
    for code in [
      "LinearSolve[{1, 2}, {1, 2}]",
      "LinearSolve[{{1, 2}, {3}}, {1, 2}]",
      "LinearSolve[{}, {}]",
    ] {
      let r = woxi::interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, code, "{code}");
      assert_eq!(r.warnings.len(), 1, "{code}");
      assert!(r.warnings[0].starts_with("LinearSolve::matrix: Argument "));
    }
    // A symbolic argument stays unevaluated silently.
    let r = woxi::interpret_with_stdout("LinearSolve[f, {1, 2}]").unwrap();
    assert_eq!(r.warnings, Vec::<String>::new());
  }
}

// A failed SparseArray construction (`SparseArray[{0 -> 1}, 2]`) is an inert
// expression, not an array: densifying it gives it back unchanged, so the
// densify-and-retry paths used to recurse until the stack overflowed (found
// by the interpret fuzzer). All wolframscript-verified.
mod failed_sparse_array_is_not_an_array {
  use super::*;

  const BAD: &str = "SparseArray[{0 -> 1}, 2]";

  fn run(code: &str) -> woxi::InterpretResult {
    clear_state();
    interpret_with_stdout(&code.replace("BAD", BAD)).unwrap()
  }

  #[test]
  fn join_reports_mismatched_heads() {
    let r = run("Join[BAD, SparseArray[{1 -> 3}, 2]]");
    assert_eq!(
      r.result,
      "Join[SparseArray[{0 -> 1}, 2], SparseArray[Automatic, {2}, 0, {1, {{0, 1}, {{1}}}, {3}}]]"
    );
    assert!(r.warnings.iter().any(|w| w.contains(
      "Join::heads: Heads SparseArray and SparseArray at positions 1 and 2 are expected to be the same."
    )));
    let r = run("Normal[Join[BAD, SparseArray[{1 -> 3}, 2]]]");
    assert_eq!(r.result, "Join[SparseArray[{0 -> 1}, 2], {3, 0}]");
    assert!(r.warnings.iter().any(|w| w.contains(
      "Join::heads: Heads SparseArray and List at positions 1 and 2 are expected to be the same."
    )));
    assert_eq!(run("Join[BAD]").result, BAD);
  }

  #[test]
  fn normal_flatten_and_array_flatten_leave_it_alone() {
    assert_eq!(run("Normal[f[BAD]]").result, "f[SparseArray[{0 -> 1}, 2]]");
    assert_eq!(run("Flatten[{{BAD}}]").result, "{SparseArray[{0 -> 1}, 2]}");
    let r = run("ArrayFlatten[BAD]");
    assert_eq!(r.result, "ArrayFlatten[SparseArray[{0 -> 1}, 2]]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.starts_with("ArrayFlatten::depth"))
    );
    assert_eq!(
      run("BAD + {1, 2}").result,
      "{1 + SparseArray[{0 -> 1}, 2], 2 + SparseArray[{0 -> 1}, 2]}"
    );
  }

  #[test]
  fn riffle_and_array_reshape_expect_an_array() {
    let r = run("Riffle[BAD, x]");
    assert_eq!(r.result, "Riffle[SparseArray[{0 -> 1}, 2], x]");
    assert!(r.warnings.iter().any(|w| w.contains(
      "Riffle::listrp: List, SparseArray object or structured array expected at position 1 in Riffle[SparseArray[{0 -> 1}, 2], x]."
    )));
    let r = run("ArrayReshape[BAD, {2}]");
    assert_eq!(r.result, "ArrayReshape[SparseArray[{0 -> 1}, 2], {2}]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.starts_with("ArrayReshape::listrp"))
    );
  }
}

// ArrayReshape validates its arguments like wolframscript: a non-array first
// argument is ArrayReshape::listrp, bad dimensions ArrayReshape::ilsmn; a
// single integer is a one-dimensional shape and {} reshapes to a scalar.
mod array_reshape_argument_validation {
  use super::*;

  #[test]
  fn shapes() {
    for (code, expected) in [
      ("ArrayReshape[{1, 2, 3, 4}, 2]", "{1, 2}"),
      ("ArrayReshape[{1, 2}, {}]", "1"),
      ("ArrayReshape[{}, {}]", "0"),
      ("ArrayReshape[{}, {2}]", "{0, 0}"),
      ("ArrayReshape[{1, 2}, 3, x]", "{1, 2, x}"),
      ("ArrayReshape[{{1, 2}, {3}}, {3}]", "{1, 2, 3}"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn messages() {
    clear_state();
    let r = interpret_with_stdout("ArrayReshape[x, {2}]").unwrap();
    assert_eq!(r.result, "ArrayReshape[x, {2}]");
    assert_eq!(
      r.warnings,
      vec![
        "ArrayReshape::listrp: List, SparseArray object or structured array expected at position 1 in ArrayReshape[x, {2}]."
      ]
    );
    clear_state();
    let r = interpret_with_stdout("ArrayReshape[{1, 2}, {2.}]").unwrap();
    assert_eq!(r.result, "ArrayReshape[{1, 2}, {2.}]");
    assert_eq!(
      r.warnings,
      vec![
        "ArrayReshape::ilsmn: Single or list of non-negative machine-sized integers expected at position {2.} of ArrayReshape[{1, 2}, {2.}]."
      ]
    );
  }
}

// A matrix routine that stays unevaluated on a SparseArray keeps the sparse
// argument instead of echoing its densified form: a 3600x3600 system with a
// symbolic right-hand side used to print 13 million zeros and run out of
// memory (found by the interpret fuzzer). wolframscript-verified.
#[test]
fn unevaluated_linear_solve_keeps_its_sparse_matrix() {
  assert_eq!(
    interpret("LinearSolve[SparseArray[{{1, 1} -> 2., {2, 2} -> 3.}], x]")
      .unwrap(),
    "LinearSolve[SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 2}, {{1}, {2}}}, {2., 3.}}], x]"
  );
  assert_eq!(
    interpret("LinearSolve[SparseArray[{{1, 1} -> 2., {2, 2} -> 3.}], {1, 2}]")
      .unwrap(),
    "{0.5, 0.6666666666666666}"
  );
}

// Dot of a SparseArray with a non-array stays unevaluated as written (it used
// to densify first, which for a 3600x3600 matrix took gigabytes — found by
// the interpret fuzzer); the product of two SparseArrays is a SparseArray.
// wolframscript-verified.
#[test]
fn sparse_array_dot_products() {
  let a = "SparseArray[{{1, 1} -> 2, {2, 2} -> 3}]";
  let shown =
    "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 2}, {{1}, {2}}}, {2, 3}}]";
  for (code, expected) in [
    (format!("{a} . q"), format!("{shown} . q")),
    (format!("q . {a}"), format!("q . {shown}")),
    (format!("{a} . 5"), format!("{shown} . 5")),
    (
      format!("{a} . {a}"),
      "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 2}, {{1}, {2}}}, {4, 9}}]".to_string(),
    ),
    (
      format!("{a} . SparseArray[{{1 -> 1}}, 2]"),
      "SparseArray[Automatic, {2}, 0, {1, {{0, 1}, {{1}}}, {2}}]".to_string(),
    ),
    (format!("{a} . {{{{1, 0}}, {{0, 1}}}}"), "{{2, 0}, {0, 3}}".to_string()),
    (
      "SparseArray[{{1, 1} -> 2.}, {2, 2}] . SparseArray[{{1, 1} -> 1}, {2, 2}]".to_string(),
      "SparseArray[Automatic, {2, 2}, 0., {1, {{0, 1, 1}, {{1}}}, {2.}}]".to_string(),
    ),
  ] {
    assert_eq!(interpret(&code).unwrap(), expected, "{code}");
  }
}

// A structural operation that leaves a single part under a head such as
// `Plus` or `Times` gives that part (`Plus[a]` is `a`), while a holding
// head keeps its parts unevaluated.
#[test]
fn rebuilt_non_list_heads_are_evaluated() {
  for (code, expected) in [
    ("Take[a + b, 1]", "a"),
    ("Drop[a + b, 1]", "b"),
    ("Take[2 x, 1]", "2"),
    ("Take[a b c, 2]", "a*b"),
    ("DeleteCases[a + b, b]", "a"),
    ("DeleteCases[a b, b]", "a"),
    ("DeleteCases[a + b, a | b]", "0"),
    ("DeleteCases[a b, a | b]", "1"),
    ("DeleteCases[0. + m x, z_Real /; z == 0]", "m*x"),
    ("DeleteCases[(a + b + c)^2, b, {2}]", "(a + c)^2"),
    ("Pick[a + b, {True, False}]", "a"),
    ("Pick[f[1, 2, 3], {True, False, True}]", "f[1, 3]"),
    ("Take[f[a, b], 1]", "f[a]"),
    ("Take[Hold[1 + 1, b], 1]", "Hold[1 + 1]"),
    ("DeleteCases[Hold[1 + 1, b], b]", "Hold[1 + 1]"),
    ("Take[{1, 2, 3}, 2]", "{1, 2}"),
    // Rational and complex numbers are atoms without parts.
    ("DeleteCases[1/2, 1]", "1/2"),
    ("DeleteCases[1 + 2 I, 1]", "1 + 2*I"),
    (
      "DeleteCases[{1/2, 1, 1 + 2 I}, 1, Infinity]",
      "{1/2, 1 + 2*I}",
    ),
    ("DeleteCases[(1 + 2 I) + z, 1]", "(1 + 2*I) + z"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

mod numeric_array_refusals {
  use super::*;
  use woxi::interpret_with_stdout;

  // Map does not traverse a NumericArray: Map::bnadis, call unevaluated.
  #[test]
  fn map_refuses_a_numeric_array() {
    for (code, expected) in [
      (
        "Map[f, NumericArray[{{1, 2}, {3, 4}}, \"UnsignedInteger8\"], {2}]",
        "Map[f, NumericArray[<2,2>, UnsignedInteger8], {2}]",
      ),
      ("Head[f /@ NumericArray[{1, 2, 3}, \"Integer16\"]]", "Map"),
    ] {
      let r = interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, expected, "{code}");
      assert!(
        r.warnings.iter().any(|w| w
          == "Map::bnadis: The function Map does not currently support \
              traversal of NumericArray objects. Consider using Normal to \
              convert NumericArray objects to normal expressions before \
              calling Map."),
        "{code}: {:?}",
        r.warnings
      );
    }
    assert_eq!(
      interpret("f /@ Normal[NumericArray[{1, 2, 3}, \"Integer16\"]]").unwrap(),
      "{f[1], f[2], f[3]}"
    );
  }

  // A list is not threaded against a NumericArray.
  #[test]
  fn a_list_is_not_threaded_against_a_numeric_array() {
    for (code, expected) in [
      (
        "{0, 256, 1} + NumericArray[{{1, 2}, {3, 4}}, \"UnsignedInteger8\"]",
        "{0, 256, 1} + NumericArray[<2,2>, UnsignedInteger8]",
      ),
      (
        "{0., 2.5} + NumericArray[{7, 8, 9}, \"Integer32\"]",
        "{0., 2.5} + NumericArray[<3>, Integer32]",
      ),
      (
        "NumericArray[{7, 8, 9}, \"Integer32\"] {2, 3}",
        "{2, 3}*NumericArray[<3>, Integer32]",
      ),
      (
        "SetAttributes[g, Listable]; g[{1, 2}, NumericArray[{7, 8}, \"Integer32\"]]",
        "g[{1, 2}, NumericArray[<2>, Integer32]]",
      ),
    ] {
      let r = interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, expected, "{code}");
      assert!(r.warnings.is_empty(), "{code}: {:?}", r.warnings);
    }
  }
}

mod rebuilt_heads_are_evaluated {
  use super::*;
  use woxi::interpret_with_stdout;

  // Rotating or accumulating the arguments of a general head gives an
  // expression that is evaluated like any other.
  #[test]
  fn rotate_and_accumulate() {
    for (code, expected) in [
      ("Accumulate[a - b]", "2*a - b"),
      ("Accumulate[f[a, b, c]]", "f[a, a + b, a + b + c]"),
      (
        "h[u_List, v_] := hit; {RotateLeft[h[x, {0, 3}]], RotateRight[h[x, {0, 3}]], RotateRight[h[x, {0, 3}], 3]}",
        "{hit, hit, hit}",
      ),
      ("RotateLeft[Hold[1 + 1, 2]]", "Hold[2, 1 + 1]"),
      ("RotateLeft[f[1, 2, 3], 2]", "f[3, 1, 2]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // A rotated BinCounts call is evaluated again, so its new arguments are
  // checked.
  #[test]
  fn rotated_call_reports_its_own_messages() {
    let r =
      interpret_with_stdout("RotateLeft[BinCounts[x, {0, 4, 1}]]").unwrap();
    assert_eq!(r.result, "BinCounts[{0, 4, 1}, x]");
    assert!(
      r.warnings.iter().any(|w| w
        == "BinCounts::bins: The bin specification x is invalid for the \
            given data."),
      "{:?}",
      r.warnings
    );
  }

  // Rational and Complex numbers are atoms.
  #[test]
  fn rotating_an_atom() {
    for code in ["RotateLeft[1/2]", "RotateRight[3 + 4 I]"] {
      let r = interpret_with_stdout(code).unwrap();
      assert!(
        r.warnings.iter().any(|w| w.contains("::normal: Nonatomic")),
        "{code}: {:?}",
        r.warnings
      );
    }
  }
}

mod power_range_semantics {
  use super::*;

  fn input_form(code: &str) -> String {
    interpret(&format!("ToString[{code}, InputForm]")).unwrap()
  }

  // wolframscript-verified.
  #[test]
  fn terms() {
    for (code, expected) in [
      ("PowerRange[1.5]", "{1}"),
      ("PowerRange[1, 0.5, 1/2]", "{1, 1/2}"),
      (
        "PowerRange[-2., -1000, 3]",
        "{-2., -6., -18.000000000000004, -54.00000000000001, -162.00000000000009, -486.0000000000004}",
      ),
      (
        "PowerRange[2., 1000, -3]",
        "{2., -6., 18., -54., 162., -486.}",
      ),
      (
        "PowerRange[1000., 1, 1/10]",
        "{999.9999999999998, 100.00000000000004, 10.000000000000002, 1.0000000000000004}",
      ),
      (
        "PowerRange[3, 1000, 2.]",
        "{3.0000000000000004, 6., 12., 24.000000000000004, 47.999999999999986, 95.99999999999999, 192., 384., 768.0000000000001}",
      ),
      (
        "PowerRange[1, 100, 1 + I]",
        "{1, 1 + I, 2*I, -2 + 2*I, -4, -4 - 4*I, -8*I, 8 - 8*I, 16, 16 + 16*I, 32*I, -32 + 32*I, -64, -64 - 64*I}",
      ),
      (
        "PowerRange[1, 100, -2.]",
        "{1, -2., 4., -8., 16., -32., 64.}",
      ),
      ("PowerRange[1, 10, Pi]", "{1, Pi, Pi^2}"),
      (
        "PowerRange[1, 2^70, 2^10]",
        "{1, 1024, 1048576, 1073741824, 1099511627776, 1125899906842624, 1152921504606846976, 1180591620717411303424}",
      ),
      ("PowerRange[2, 100, 0.5]", "{}"),
      ("PowerRange[a, a^4, a]", "{a, a^2, a^3, a^4}"),
    ] {
      assert_eq!(input_form(code), expected, "{code}");
    }
  }

  #[test]
  fn messages() {
    let range = |call: &str| {
      format!(
        "PowerRange::range: Range specification in {call} does not have appropriate bounds."
      )
    };
    for (code, message) in [
      ("PowerRange[I]", range("PowerRange[I]")),
      ("PowerRange[x]", range("PowerRange[x]")),
      ("PowerRange[-3]", range("PowerRange[-3]")),
      ("PowerRange[2, 100, x]", range("PowerRange[2, 100, x]")),
      (
        "PowerRange[{1, 2, 3}, 0, 1 + I]",
        range("PowerRange[{1, 2, 3}, 0, 1 + I]"),
      ),
      (
        "PowerRange[1, 100, -1]",
        "PowerRange::factor: Factor cannot be -1.".to_string(),
      ),
      (
        "PowerRange[1, 100, 1.]",
        "PowerRange::factor: Factor cannot be 1..".to_string(),
      ),
      (
        "PowerRange[1, 100, I]",
        "PowerRange::factor: Factor cannot be I.".to_string(),
      ),
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, code, "{code}");
      assert_eq!(result.warnings, vec![message], "{code}");
    }
  }
}

mod thread_non_threadable {
  use super::*;

  // wolframscript-verified: an atom or a non-symbol head leaves the
  // expression as it is.
  #[test]
  fn returns_expression() {
    assert_eq!(interpret("Thread[Pi, 10^30, 1 + I]").unwrap(), "Pi");
    assert_eq!(interpret("Thread[x, f, 2]").unwrap(), "x");
    assert_eq!(interpret("Thread[f[{1, 2}], 2]").unwrap(), "f[{1, 2}]");
  }
}

mod argument_checks_2026_12 {
  use super::*;

  // wolframscript-verified.
  #[test]
  fn first_case_level() {
    let r = interpret_with_stdout("FirstCase[{1, 2}, _, 0, a4]").unwrap();
    assert_eq!(r.result, "FirstCase[{1, 2}, _, 0, a4]");
    assert_eq!(
      r.warnings,
      vec![
        "FirstCase::level: Level specification a4 is not of the form n, {n} or {m, n}."
      ]
    );
    let r = interpret_with_stdout("FirstPosition[{{1}, 2}, 1, 0, {}]").unwrap();
    assert_eq!(r.result, "FirstPosition[{{1}, 2}, 1, 0, {}]");
    assert_eq!(r.warnings.len(), 1);
  }

  #[test]
  fn replace_part_new_positions() {
    let r =
      interpret_with_stdout("ReplacePart[{1, 2}, x, {1}, {1.5}]").unwrap();
    assert_eq!(r.result, "ReplacePart[{1, 2}, x, {1}, {1.5}]");
    assert_eq!(
      r.warnings,
      vec![
        "ReplacePart::psl: Position specification {1.5} in ReplacePart[{1, 2}, x, {1}, {1.5}] is not a machine-sized integer or a list of machine-sized integers."
      ]
    );
  }

  #[test]
  fn to_string_format_types() {
    for form in ["Foo", "FullForm", "TreeForm", "NumberForm", "5"] {
      let code = format!("ToString[x, {form}]");
      let r = interpret_with_stdout(&code).unwrap();
      assert_eq!(r.result, code);
      assert_eq!(
        r.warnings,
        vec![format!(
          "ToString::fmtval: {form} is not a valid format type."
        )]
      );
    }
    let r = interpret_with_stdout("ToString[x, Foo, PageWidth -> 10]").unwrap();
    assert_eq!(r.result, "ToString[x, Foo, PageWidth -> 10]");
    assert_eq!(interpret("ToString[x, PageWidth -> 10]").unwrap(), "x");
    assert_eq!(interpret("ToString[x^2, TeXForm]").unwrap(), "x^2");
  }

  #[test]
  fn factor_integer_exact() {
    for (code, arg) in [
      ("FactorInteger[x]", "x"),
      ("FactorInteger[1.5]", "1.5"),
      ("FactorInteger[Pi]", "Pi"),
      ("FactorInteger[1.5, 2]", "1.5"),
    ] {
      let r = interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, code);
      assert_eq!(
        r.warnings,
        vec![format!(
          "FactorInteger::exact: Argument {arg} in {code} is not an exact number."
        )]
      );
    }
    assert_eq!(
      interpret("FactorInteger[3/2]").unwrap(),
      "{{2, -1}, {3, 1}}"
    );
    assert_eq!(interpret("FactorInteger[2 + I]").unwrap(), "{{2 + I, 1}}");
  }
}

mod subject_kind_messages {
  use super::*;

  // Transliterate is Listable once loaded, so a list threads.
  #[test]
  fn transliterate_threads_over_a_list() {
    let r = interpret_with_stdout("Transliterate[{1}, \"Greek\"]").unwrap();
    assert_eq!(r.result, "{Transliterate[1, Greek]}");
    assert_eq!(
      r.warnings,
      vec!["Transliterate::nas: The argument 1 is not a string.".to_string()]
    );
  }

  fn check(code: &str, message: &str) {
    let r = interpret_with_stdout(code).unwrap();
    assert_eq!(r.result, code.replace('"', ""), "{code}");
    assert_eq!(r.warnings, vec![message.to_string()], "{code}");
  }

  // wolframscript-verified.
  #[test]
  fn wrong_subject_kinds() {
    check(
      "FindRepeat[f[1, 1]]",
      "FindRepeat::arg1: The first argument f[1, 1] to FindRepeat is expected to be a list, an association or a string.",
    );
    check(
      "SubsetCases[f[1, 2], {_}]",
      "SubsetCases::list: List expected at position 1 in SubsetCases[f[1, 2], {_}].",
    );
    check(
      "SubsetCount[a1, {_}]",
      "SubsetCount::list: List expected at position 1 in SubsetCount[a1, {_}].",
    );
    check(
      "TakeLargest[5, 2]",
      "TakeLargest::invrp: The argument 5 is not a valid Association or a list.",
    );
    check(
      "IntegerName[{1, x}]",
      "IntegerName::int: Integer expected at position 1 in IntegerName[{1, x}].",
    );
    check(
      "RemoveDiacritics[{\"a\", 1}]",
      "RemoveDiacritics::arg1: String or list of strings expected in position 1.",
    );
    check(
      "AlphabeticSort[{\"b\", 1}]",
      "AlphabeticSort::arg1: The first argument is expected to be a list of strings.",
    );
    check(
      "DictionaryWordQ[{\"a\"}]",
      "DictionaryWordQ::sstr: Argument {a} is not a string.",
    );
    check(
      "WordFrequency[5, \"a\"]",
      "WordFrequency::arg1: The first argument is expected to be a string or list of strings.",
    );
    check(
      "DivideSides[5, 2]",
      "DivideSides::eqin: 5 should be an equation or an inequality.",
    );
    check(
      "AddSides[{a, x == 1}, 2]",
      "AddSides::eqin: a should be an equation or an inequality.",
    );
    check(
      "ApplySides[f, 5]",
      "ApplySides::eqin: 5 should be an equation or an inequality.",
    );
    check(
      "RandomVariate[3.5]",
      "RandomVariate::unsdst: The first argument 3.5 is not a valid distribution.",
    );
    // The right kinds still work.
    assert_eq!(interpret("DivideSides[2 x > 1, 2]").unwrap(), "x > 1/2");
    assert_eq!(interpret("IntegerName[1.5]").unwrap(), "one point five");
    assert_eq!(interpret("Transliterate[5]").unwrap(), "Transliterate[5]");
    assert_eq!(interpret("FindRepeat[\"abab\"]").unwrap(), "ab");
  }

  #[test]
  fn dictionary_lookup_bad_count_is_silent() {
    let r = interpret_with_stdout("DictionaryLookup[a1, a2]").unwrap();
    assert_eq!(r.result, "DictionaryLookup[a1, a2]");
    assert_eq!(r.warnings, Vec::<String>::new());
    assert_eq!(
      interpret("DictionaryLookup[\"zebra\", All]").unwrap(),
      "DictionaryLookup[zebra, All]"
    );
    assert_eq!(
      interpret("DictionaryLookup[\"zeb\" ~~ __, 2]").unwrap(),
      "{zebra, zebras}"
    );
  }
}

#[test]
fn take_largest_by_operator_form_is_no_subject() {
  let r = interpret_with_stdout("TakeLargestBy[Abs, 2][{-8, 4, 1}]").unwrap();
  assert_eq!(r.result, "{-8, 4}");
  assert_eq!(r.warnings, Vec::<String>::new());
  let r = interpret_with_stdout("TakeSmallestBy[Abs, 1][{-8, 4, 1}]").unwrap();
  assert_eq!(r.result, "{1}");
  assert_eq!(r.warnings, Vec::<String>::new());
}

mod sort_sum_against_symbolic_power {
  use super::*;

  // A power with a symbolic exponent against a sum compares its base with
  // the sum: distinct symbols decide whatever the exponent.
  #[test]
  fn base_against_sum() {
    for (code, expected) in [
      ("Sort[{a + b, w^z}]", "{a + b, w^z}"),
      ("Sort[{a + b, w^(-z)}]", "{a + b, w^(-z)}"),
      ("Sort[{1 + b, w^z}]", "{1 + b, w^z}"),
      ("Sort[{a + b, E^-z}]", "{a + b, E^(-z)}"),
      ("Sort[{a + f, E^z}]", "{E^z, a + f}"),
      ("Sort[{1 - E^(-t), E^-t}]", "{E^(-t), 1 - E^(-t)}"),
      ("Sort[{1 - E^(-2 t), E^-t}]", "{E^(-t), 1 - E^(-2*t)}"),
      ("Sort[{1 - 2 w^t, w^t}]", "{w^t, 1 - 2*w^t}"),
      ("Sort[{1 - w^t, w^s}]", "{w^s, 1 - w^t}"),
      ("Sort[{1 - x, x}]", "{1 - x, x}"),
      ("Sort[{1 - Sqrt[x], Sqrt[x]}]", "{1 - Sqrt[x], Sqrt[x]}"),
      (
        "Sort[{(a + b) E^z, (c + d)/E^z}]",
        "{(c + d)/E^z, (a + b)*E^z}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod sort_powers_of_complex_numbers {
  use super::*;

  // A power of an exact complex number orders by its base as a number.
  #[test]
  fn by_base_as_number() {
    for (code, expected) in [
      ("Sort[{2^n, I^n}]", "{I^n, 2^n}"),
      ("Sort[{3^n, (1 + 2 I)^n}]", "{(1 + 2*I)^n, 3^n}"),
      ("Sort[{x, I^n}]", "{I^n, x}"),
      ("Sort[{I^n, (-I)^n}]", "{(-I)^n, I^n}"),
      (
        "Sort[{(-I)^n, (2 + I)^n, 2^n, (1/2)^n}]",
        "{(-I)^n, 2^(-n), 2^n, (2 + I)^n}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod canonical_order_of_strings {
  use super::*;

  // https://github.com/ad-si/Woxi/issues/3988
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        r#"ToCharacterCode[Sort[{"\[HeartSuit]", "\[SpadeSuit]", "\[ClubSuit]", "\[DiamondSuit]"}]]"#,
        "{{9827}, {9826}, {9825}, {9824}}",
      ),
      (
        "ToCharacterCode[Sort[FromCharacterCode /@ {9825, 9824, 9827, 9826}]]",
        "{{9827}, {9826}, {9825}, {9824}}",
      ),
      (
        "Order[FromCharacterCode[9825], FromCharacterCode[9824]]",
        "1",
      ),
      (
        r#"ToCharacterCode[Sort[{"6\[HeartSuit]", "6\[SpadeSuit]", "A\[HeartSuit]", "A\[SpadeSuit]"}]]"#,
        "{{54, 9825}, {54, 9824}, {65, 9825}, {65, 9824}}",
      ),
      (
        "ToCharacterCode[Sort[FromCharacterCode /@ {945, 946, 913, 914}]]",
        "{{945}, {913}, {946}, {914}}",
      ),
      (
        "ToCharacterCode[Sort[FromCharacterCode /@ {8364, 163, 36, 9733, 9734}]]",
        "{{9734}, {36}, {8364}, {9733}, {163}}",
      ),
      (
        r#"Order @@@ {{"\:2665", "a"}, {"\:2665b", "a"}, {"\:4e2d", "\:0431"}, {"\:0431", "\:0411"}, {"\:2661a", "b"}}"#,
        "{1, -1, -1, -1, -1}",
      ),
      (
        r#"Order @@@ {{"a-b", "ab"}, {"a-b", "aa"}, {"a_b", "a-b"}, {"-a", "b"}, {"a b", "ab"}, {"ab", "a c"}, {"a1", "a-1"}, {"ab-", "a-b"}}"#,
        "{1, -1, 1, 1, 1, 1, -1, -1}",
      ),
      (
        r#"Order @@@ {{"\[EAcute]b", "ea"}, {"eb", "\[EAcute]a"}, {"e", "\[CapitalEAcute]"}, {"a\[EAcute]a", "aeb"}, {"aB", "Ab"}, {"a\[EAcute]b", "aea"}}"#,
        "{-1, -1, 1, 1, 1, -1}",
      ),
      (
        "Sort[{$x, a, z, b$1, b, ba, b1}]",
        "{a, b, b1, ba, b$1, z, $x}",
      ),
      ("Sort[{a$b, aa, ac, a$}]", "{aa, ac, a$, a$b}"),
      ("Sort[{a`x, b, x, a}]", "{a, b, a`x, x}"),
      ("Order[$x, a]", "-1"),
      (
        r#"ToCharacterCode[Sort[{"\[Alpha]", "z", "\[Beta]", "\[CapitalAlpha]", "\[ScriptCapitalA]", "\[GothicA]", "\[Aleph]", "9", "\[Infinity]"}]]"#,
        "{{57}, {122}, {63344}, {63180}, {945}, {913}, {946}, {8501}, {8734}}",
      ),
      (
        r#"Sort[{"\[FormalY]", "\[FormalX]", "a"}] == {"\[FormalX]", "\[FormalY]", "a"}"#,
        "True",
      ),
      (
        r#"Union[{"\[SpadeSuit]", "\[HeartSuit]", "\[SpadeSuit]"}] == {"\[HeartSuit]", "\[SpadeSuit]"}"#,
        "True",
      ),
      (
        r#"Sort[{"\[ARing]", "\[ADoubleDot]", "z", "a", "b"}] == {"a", "\[ARing]", "\[ADoubleDot]", "b", "z"}"#,
        "True",
      ),
      (
        "Expand[($x + a + z)^2]",
        "a^2 + 2*a*z + z^2 + 2*a*$x + 2*z*$x + $x^2",
      ),
      (
        "Sort[{b`x, x, a`x, Global`y, w, a`y}]",
        "{w, a`x, b`x, x, a`y, y}",
      ),
      ("a`x + w + y + b`b", "b`b + w + a`x + y"),
      (
        r##"Sort[{"a$b", "aa", "ac", "a$", "B", "$", "1", "-", "#"}]"##,
        "{#, -, 1, aa, ac, a$, a$b, B, $}",
      ),
      (
        r#"Sort[{"MAT", "Ab", "aB", "file10", "file9", "file_1", "file-1"}]"#,
        "{aB, Ab, file_1, file-1, file10, file9, MAT}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod null_space_and_rank_of_machine_matrices {
  use super::*;

  // https://github.com/ad-si/Woxi/issues/3968
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "MatrixRank[{{0.1, 0.2, 0.3}, {0.4, 0.5, 0.6}, {0.7, 0.8, 0.9}}]",
        "2",
      ),
      (
        "RowReduce[{{1., 2., 3.}, {4., 5., 6.}, {7., 8., 9.}}]",
        "{{1, 0., -0.9999999999999998}, {0, 1, 2.}, {0, 0, 0}}",
      ),
      ("RowReduce[{{1., 2.}, {3., 4.}}]", "{{1, 0.}, {0, 1}}"),
      ("RowReduce[{{1, 2.}, {3, 4}}]", "{{1, 0.}, {0, 1}}"),
      (
        "RowReduce[{{1., 2., 3.}, {2., 4., 6.}}]",
        "{{1, 2., 3.}, {0, 0, 0}}",
      ),
      (
        "RowReduce[{{0., 2., 3.}, {0., 4., 7.}}]",
        "{{0, 1, 0.}, {0, 0, 1}}",
      ),
      ("NullSpace[{{1., 2.}, {3., 4.}}]", "{}"),
      ("NullSpace[{{0., 0.}, {0., 0.}}]", "{{1., 0.}, {0., 1.}}"),
      (
        "NullSpace[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}/10]",
        "{{1, -2, 1}}",
      ),
      (
        "NullSpace[{{0.1`20, 0.2`20}, {0.2`20, 0.4`20}}]",
        "{{-0.89442719099991587856366946749251049418`20., 0.44721359549995793928183473374625524709`20.}}",
      ),
      ("NullSpace[{{1., 1. + 10^-10}, {1., 1.}}]", "{}"),
      ("MatrixRank[{{1., 1. + 10^-10}, {1., 1.}}]", "2"),
      ("MatrixRank[{{1., 1. + 10^-14}, {1., 1.}}]", "1"),
      ("MatrixRank[{{1., 1. + 10^-15}, {1., 1.}}]", "1"),
      (
        "MatrixRank[{{1., 1. + 10^-10}, {1., 1.}}, Tolerance -> 10^-5]",
        "1",
      ),
      ("MatrixRank[{{1., 0.}, {0., 10^-20}}]", "1"),
      ("MatrixRank[{{1., 0.}, {0., 10^-14}}]", "1"),
      ("MatrixRank[{{1., 0.}, {0., 10^-13}}]", "2"),
      ("MatrixRank[{{0.1, 0.2}, {0.2, 0.4}, {0.3, 0.6}}]", "1"),
      ("MatrixRank[{{a, 1.}, {2 a, 2.}}]", "1"),
      ("RowReduce[{{1., 0.}, {0., 10^-20}}]", "{{1, 0.}, {0, 0}}"),
      (
        "RowReduce[{{1. + I, 2.}, {2. + 2. I, 4.}}]",
        "{{1, 1. - 1.*I}, {0, 0}}",
      ),
      (
        "RowReduce[{{0.1, 0.2}, {0.2, 0.4}, {0.3, 0.6}}]",
        "{{1, 2.}, {0, 0}, {0, 0}}",
      ),
      ("RowReduce[{{1., 0.}, {0., 10^-12}}]", "{{1, 0.}, {0, 1}}"),
      (
        "RowReduce[{{1., 2.}, {3., 4.}, {5., 6.}}]",
        "{{1, 0.}, {0, 1}, {0, 0}}",
      ),
      ("RowReduce[{{0., 0.}, {0., 0.}}]", "{{0, 0}, {0, 0}}"),
      (
        "RowReduce[{{1, 2, a}, {3., 4, 5}}]",
        "{{1, 0, 5. - 2.*a}, {0, 1, -2.5 + 1.5*a}}",
      ),
      (
        "RowReduce[{{0.1`20, 0.2`20}, {0.2`20, 0.4`20}}]",
        "{{1, 2.`20.}, {0, 0}}",
      ),
      ("MatrixRank[{{0.1`20, 0.2`20}, {0.2`20, 0.4`20}}]", "1"),
      ("MatrixRank[{{1. + I, 2.}, {2. + 2. I, 4.}}]", "1"),
      ("MatrixRank[{{1, 2}, {2, 4}}, Tolerance -> 10^-3]", "1"),
      (
        "NullSpace[{{1, 2}, {2, 4}}, Tolerance -> 10^-5]",
        "{{-2, 1}}",
      ),
      (
        "RowReduce[{{1., 0.}, {0., 10^-4}}, Tolerance -> 10^-3]",
        "{{1, 0.}, {0, 0}}",
      ),
      (
        "Chop[{{0.1, 0.2, 0.3}, {0.4, 0.5, 0.6}, {0.7, 0.8, 0.9}} . First[NullSpace[{{0.1, 0.2, 0.3}, {0.4, 0.5, 0.6}, {0.7, 0.8, 0.9}}]]]",
        "{0, 0, 0}",
      ),
      (
        "Length[NullSpace[{{1., 2., 3.}, {2., 4., 6.}, {3., 6., 9.}}]]",
        "2",
      ),
      (
        "Chop[# . Transpose[#] &[NullSpace[{{1., 2., 3.}, {2., 4., 6.}, {3., 6., 9.}}]] - IdentityMatrix[2]]",
        "{{0, 0}, {0, 0}}",
      ),
      ("RowReduce[{{1`20, 2}, {3, 4}}]", "{{1, 0}, {0, 1}}"),
      (
        "Chop[NullSpace[{{0.1`20, 0.2`20, 0.3`20}}] . {1, 2, 3}]",
        "{0, 0}",
      ),
      ("Length[NullSpace[{{0.1`20, 0.2`20, 0.3`20}}]]", "2"),
      (
        "Orthogonalize[{{1, 0.5`20}, {1, 2}}]",
        "{{0.89442719099991587856366946749251049418`20., 0.44721359549995793928183473374625524709`20.}, {-0.44721359549995793928183473374625524709`20., 0.89442719099991587856366946749251049418`20.}}",
      ),
      (
        "Round[NullSpace[{{0.1, 0.2, 0.3}, {0.4, 0.5, 0.6}, {0.7, 0.8, 0.9}}], 10^-8]",
        "{{40824829/100000000, -40824829/50000000, 40824829/100000000}}",
      ),
      (
        "Round[NullSpace[{{1., 2., 3.}}], 10^-8]",
        "{{-6681531/12500000, 4840887/6250000, -4227339/12500000}, {-80178373/100000000, -4227339/12500000, 12317983/25000000}}",
      ),
      (
        "Round[NullSpace[{{1., 1., 1., 1.}, {1., 2., 3., 4.}}], 10^-8]",
        "{{59017/2500000, -21967233/50000000, 80786893/100000000, -39213107/100000000}, {684017/1250000, -35601133/50000000, -21759547/100000000, 38240453/100000000}}",
      ),
      (
        "Round[NullSpace[{{1. + I, 2., 3.}}], 10^-8]",
        "{{-23733093/50000000 + (10168921*I)/50000000, 39831079/50000000 + (4173591*I)/100000000, -30506763/100000000 + (6260387*I)/100000000}, {-889991/1250000 + (30506763*I)/100000000, -30506763/100000000 + (6260387*I)/100000000, 3389991/6250000 + (9390581*I)/100000000}}",
      ),
      (
        "Round[NullSpace[{{1., 2., 2., 3., -4.}, {-1., -1., 4., 0., -3.}, {2., -1., 2., -2., -4.}}], 10^-8]",
        "{{-1201/400000, -77754443/100000000, -1125977/3125000, 5824077/12500000, -11011727/50000000}, {65147323/100000000, -5222517/25000000, 47720213/100000000, 5112701/20000000, 12218633/25000000}}",
      ),
      (
        "Round[RowReduce[{{0.1, 0.2, 0.3}, {0.4, 0.5, 0.6}, {0.7, 0.8, 0.9}}], 10^-8]",
        "{{1, 0, -1}, {0, 1, 2}, {0, 0, 0}}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

/// A part that cannot be taken is the expression `Part[x, i, …]`: its own
/// parts, its place in a sum and its messages are those of that call.
mod failed_part_expressions {
  use super::*;

  fn check(code: &str, result: &str, messages: &[&str]) {
    clear_state();
    let r = interpret_with_stdout(code).unwrap();
    assert_eq!(r.result, result, "{code}");
    assert_eq!(r.warnings, messages, "{code}");
  }

  const PARTD_X1: &str =
    "Part::partd: Part specification x[[1]] is longer than depth of object.";

  #[test]
  fn part_of_a_failed_part() {
    check("Part[x[[1]], 2]", "1", &[PARTD_X1]);
    check("Part[x[[1]], 1]", "x", &[PARTD_X1]);
    check("x[[1]][[2]]", "1", &[PARTD_X1]);
    check(
      "x[[1]][[2]][[3]]",
      "1[[3]]",
      &[
        PARTD_X1,
        "Part::partd: Part specification 1[[3]] is longer than depth of \
         object.",
      ],
    );
    check(
      "h[x[[1,2]]] + h[Part[x[[1]], 2]]",
      "h[1] + h[x[[1,2]]]",
      &[
        "Part::partd: Part specification x[[1,2]] is longer than depth of \
         object.",
        PARTD_X1,
      ],
    );
  }

  #[test]
  fn arguments_of_the_part_call_evaluate_once() {
    check(
      "Part[Sqrt[1, 2], 1]",
      "1",
      &["Sqrt::argx: Sqrt called with 2 arguments; 1 argument is expected."],
    );
  }

  #[test]
  fn base_and_index_report_their_own_failures() {
    check(
      "{1,2}[[x[[1]]]]",
      "{1, 2}[[x[[1]]]]",
      &[
        PARTD_X1,
        "Part::pkspec1: The expression x[[1]] cannot be used as a part \
         specification.",
      ],
    );
    clear_state();
    let r = interpret_with_stdout("(Print[x[[1]]]; {1,2})[[1]]").unwrap();
    assert_eq!(r.result, "1");
    assert_eq!(r.stdout, "x[[1]]\n");
    assert_eq!(r.warnings, [PARTD_X1]);
  }

  #[test]
  fn sums_order_parts_as_part_calls() {
    check(
      "Quiet[x[[2]] + x[[10]] + x[[1, 1]] + x[[1]] + y[[3]]]",
      "x[[1]] + x[[2]] + x[[10]] + y[[3]] + x[[1,1]]",
      &[],
    );
    check(
      "Quiet[2 x[[2]] + x[[10]] + 3 x[[1]] + y]",
      "y + 3*x[[1]] + 2*x[[2]] + x[[10]]",
      &[],
    );
    check(
      "Quiet[x[[1]] + x[[1]] + 2 x[[2]]]",
      "2*x[[1]] + 2*x[[2]]",
      &[],
    );
    check(
      "f[{a, b}] + f[{a, b}] + f[a -> b] + 2 f[a -> b] + f[a :> b]",
      "2*f[{a, b}] + 3*f[a -> b] + f[a :> b]",
      &[],
    );
  }

  #[test]
  fn summing_failed_parts_of_a_large_object_is_fast() {
    // Found by cargo-fuzz: each failed `s[[i, j]]` printed the whole
    // SparseArray, when it was compared and when it was summed.
    clear_state();
    let start = std::time::Instant::now();
    let r = interpret_with_stdout(
      "s = SparseArray[Table[{i, Mod[7 i, 300] + 1} -> i, {i, 300}], \
       {300, 150}]; Head[Total[Table[s[[i, j]], {i, 60}, {j, 60}], 2]]",
    )
    .unwrap();
    assert_eq!(r.result, "Plus");
    assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
  }
}

/// Regressions from list-function differential fuzzing (2026-12-20).
mod list_fuzz_2026_12_20 {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn apply_at_a_level_keeps_atoms_and_reaches_infinities() {
    assert_eq!(
      eval("Apply[f, {-Infinity, 0., I, Null}, {1}]"),
      "{f[-1], 0., I, Null}"
    );
    assert_eq!(
      eval("Apply[f, {Infinity, ComplexInfinity}, {1}]"),
      "{f[1], f[]}"
    );
    assert_eq!(eval("Apply[f, {{-Infinity}}, {1}]"), "{f[-Infinity]}");
    assert_eq!(
      eval("Apply[f, {1.`20, 2 + I, x, a}, 2]"),
      "{1.`20., 2 + I, x, a}"
    );
    assert_eq!(eval("Apply[f, {1/2, g[1/2]}, -1]"), "{1/2, f[1/2]}");
    assert_eq!(
      eval("Apply[f, {1/2, g[1/2], -Infinity}, {-2}]"),
      "{1/2, f[1/2], f[-1]}"
    );
    assert_eq!(
      eval("Apply[f, {{1, 2}, 3 - I}, {0, Infinity}]"),
      "f[f[1, 2], 3 - I]"
    );
  }

  #[test]
  fn take_largest_by_counts_past_the_length() {
    assert_eq!(
      eval("TakeSmallestBy[{}, Abs, 2]"),
      "TakeSmallestBy[{}, Abs, 2]"
    );
    assert_eq!(
      eval("TakeLargestBy[{1, 2}, Abs, 3, Less]"),
      "TakeLargestBy[{1, 2}, Abs, 3, Less]"
    );
    assert_eq!(
      eval("TakeLargestBy[<|a -> 1|>, Abs, Infinity]"),
      "TakeLargestBy[<|a -> 1|>, Abs, Infinity]"
    );
    assert_eq!(eval("TakeLargestBy[{1, 2}, Abs, UpTo[5]]"), "{2, 1}");
    assert_eq!(eval("TakeSmallestBy[{3, 1, 2}, Abs, 2]"), "{1, 2}");
    assert_eq!(
      eval("TakeLargest[{1, 2}, 10^30]"),
      "TakeLargest[{1, 2}, 1000000000000000000000000000000]"
    );
    // MaximalBy and MinimalBy give what there is, with a warning.
    assert_eq!(eval("MaximalBy[{1, 2}, Abs, 3]"), "{2, 1}");
    assert_eq!(eval("MinimalBy[{1, 2}, Abs, 3, Greater]"), "{2, 1}");
  }

  #[test]
  fn clip_of_a_list_with_an_unclippable_element() {
    assert_eq!(eval("Clip[{x, 2}]"), "Clip[{x, 2}]");
    assert_eq!(
      eval("Clip[{{1, 2}, {x, 3}}, {0, 1}]"),
      "Clip[{{1, 2}, {x, 3}}, {0, 1}]"
    );
    assert_eq!(eval("Clip[{1, 2}, {a, b}]"), "Clip[{1, 2}, {a, b}]");
    assert_eq!(eval("Clip[{Pi, 2, -1/2}]"), "{1, 1, -1/2}");
    assert_eq!(eval("Clip[{{1, 2}, {-3, 3}}, {0, 2}]"), "{{1, 2}, {0, 2}}");
  }

  #[test]
  fn canonical_order_of_equal_real_parts() {
    assert_eq!(
      eval(
        "Sort[{1., I, 1, 0.5, 1/2 + I, 0.5 + 0.1 I, 2 I, 1. I, 1/2, 1/2 - I, 0.5 - 2. I, 3, -I, 0.5`20, 1/2 + 2 I, 1 + I, 1. + 1. I}]"
      ),
      "{-I, I, 2*I, 0. + 1.*I, 0.5, 0.5 + 0.1*I, 0.5 - 2.*I, 0.5`20., 1/2, 1/2 - I, 1/2 + I, 1/2 + 2*I, 1, 1 + I, 1., 1. + 1.*I, 3}"
    );
    assert_eq!(
      eval("Sort[{0., I, 0, 1, -I, 1. I, 2 I}]"),
      "{0, -I, I, 2*I, 0., 0. + 1.*I, 1}"
    );
    assert_eq!(eval("Sort[{2.`20, 2, 2 + I}]"), "{2, 2 + I, 2.`20.}");
    assert_eq!(
      eval("Union[{I, 10^20}, {2.5, I, y, \"ab\", -7, 0.}]"),
      "{-7, I, 0., 2.5, 100000000000000000000, ab, y}"
    );
  }

  #[test]
  fn empty_span_past_the_end_with_a_negative_step() {
    assert_eq!(eval("Take[Range[6], {-1, 7, -1}]"), "{}");
    assert_eq!(eval("Take[Range[6], {1, 2, -1}]"), "{}");
    assert_eq!(
      eval("Take[Range[6], {7, 8, -1}]"),
      "Take[{1, 2, 3, 4, 5, 6}, {7, 8, -1}]"
    );
    assert_eq!(
      eval("Take[Range[6], {0, 1, -1}]"),
      "Take[{1, 2, 3, 4, 5, 6}, {0, 1, -1}]"
    );
    assert_eq!(eval("Drop[Range[6], {6, 7, -1}]"), "{1, 2, 3, 4, 5, 6}");
    assert_eq!(eval("StringTake[\"abcabc\", {-1, 7, -1}]"), "");
    assert_eq!(eval("Take[Range[6], {7, 6}]"), "{}");
  }
}

/// `Clip[x, {-1, 1}]` drops the default bounds (regression: they stayed).
mod clip_default_bounds {
  use super::*;

  #[test]
  fn dropped() {
    clear_state();
    assert_eq!(interpret("Clip[x, {-1, 1}]").unwrap(), "Clip[x]");
    assert_eq!(
      interpret("Clip[{x, 0.}, {-1, 1}]").unwrap(),
      "Clip[{x, 0.}]"
    );
    assert_eq!(interpret("Clip[{0.5, -3}, {-1, 1}]").unwrap(), "{0.5, -1}");
    assert_eq!(
      interpret("Clip[x, {-1, 1}, {a, b}]").unwrap(),
      "Clip[x, {-1, 1}, {a, b}]"
    );
    assert_eq!(interpret("Clip[x, {-1., 1}]").unwrap(), "Clip[x, {-1., 1}]");
  }
}

mod infinity_parts {
  use super::*;

  // `Infinity` is `DirectedInfinity[1]`, `-Infinity` `DirectedInfinity[-1]`
  // and `ComplexInfinity` `DirectedInfinity[]` to everything that takes an
  // expression apart.
  #[test]
  fn part_and_list_functions_see_directed_infinity() {
    clear_state();
    assert_eq!(
      interpret(
        "{Infinity[[1]], {Infinity}[[1, 1]], {Infinity, -Infinity}[[All, 1]], \
          Last[-Infinity], First[Infinity], Rest[Infinity], Take[Infinity, 1], \
          Drop[Infinity, 1], Sort[Infinity], Reverse[Infinity]}"
      )
      .unwrap(),
      "{1, 1, {1, -1}, -1, 1, ComplexInfinity, Infinity, ComplexInfinity, \
       Infinity, Infinity}"
    );
  }

  #[test]
  fn nest_list_of_reverse_keeps_infinity() {
    clear_state();
    let result =
      interpret_with_stdout("NestList[Reverse, Infinity, 3]").unwrap();
    assert_eq!(result.result, "{Infinity, Infinity, Infinity, Infinity}");
    assert_eq!(result.warnings, Vec::<String>::new());
  }

  #[test]
  fn map_indexed_descends_into_infinity() {
    clear_state();
    assert_eq!(
      interpret("{MapIndexed[f, Infinity], MapIndexed[f, {Infinity}, All]}")
        .unwrap(),
      "{DirectedInfinity[f[1, {1}]], \
       f[{f[DirectedInfinity[f[1, {1, 1}]], {1}]}, {}]}"
    );
  }

  // A missing part of an infinity is a missing part, not a too-deep spec.
  #[test]
  fn missing_part_of_complex_infinity() {
    clear_state();
    let result = interpret_with_stdout("ComplexInfinity[[1]]").unwrap();
    assert_eq!(result.result, "ComplexInfinity[[1]]");
    assert_eq!(
      result.warnings,
      vec![
        "Part::partw: Part 1 of ComplexInfinity does not exist.".to_string()
      ]
    );
  }
}

mod part_spans_like_take {
  use super::*;

  // Part reads a span exactly as Take reads {m, n, s}: a start of 0 is one
  // past the end for a positive step, one before the start (reachable only
  // from a negative start) for a negative one.
  #[test]
  fn empty_spans() {
    clear_state();
    assert_eq!(
      interpret(
        "{{1, 2, 3}[[0 ;; -1]], {1, 2, 3}[[-4 ;; 1 ;; -1]], \
          {1, 2, 3}[[-4 ;; -3 ;; -1]], f[a, b][[0 ;; -1]], \
          Take[{a}, {-2, 1, -1}]}"
      )
      .unwrap(),
      "{{}, {}, {}, f[], {}}"
    );
  }

  #[test]
  fn zero_start_with_negative_step_is_no_span() {
    clear_state();
    let result = interpret_with_stdout("{1, 2, 3}[[0 ;; 1 ;; -1]]").unwrap();
    assert_eq!(result.result, "{1, 2, 3}[[Span[0, 1, -1]]]");
    assert_eq!(
      result.warnings,
      vec![
        "Part::take: Cannot take positions 0 through 1 in {1, 2, 3}."
          .to_string()
      ]
    );
  }

  // The message quotes the object in 2D OutputForm.
  #[test]
  fn partd_message_lays_out_in_2d() {
    clear_state();
    let result = interpret_with_stdout("{1/2}[[1, 1]]").unwrap();
    assert_eq!(
      result.warnings,
      vec![
        "                                 1\nPart::partd: Part specification {-}[[1,1]] is longer than depth of object.\n                                 2"
          .to_string()
      ]
    );
  }
}

mod max_min_ties_and_nord {
  use super::*;

  // Max and Min are Orderless: of equal explicit numbers Max gives the last
  // in canonical order, Min the first.
  #[test]
  fn ties_follow_the_canonical_order() {
    clear_state();
    assert_eq!(
      interpret(
        "{Max[0, 0.], Min[0., 0], Max[1/2, 0.5], Min[1/2, 0.5], \
          Max[1.`20, 1], Min[1.`20, 1], Max[2, 2., x], Min[2., 2, x], \
          Max[N[1 - 10^-20, 37], 1]}"
      )
      .unwrap(),
      "{0., 0, 1/2, 0.5, 1.`20., 1, Max[2., x], Min[2, x], 1}"
    );
  }

  fn messages(code: &str) -> (String, Vec<String>) {
    clear_state();
    let r = interpret_with_stdout(code).unwrap();
    (r.result, r.warnings)
  }

  // A complex number met after a real one (in canonical order for Max, in
  // reverse for Min) fails the comparison of the whole call.
  #[test]
  fn complex_after_a_real_names_the_whole_call() {
    assert_eq!(
      messages("Max[1, 2 + I, x]"),
      (
        "Max[1, 2 + I, x]".to_string(),
        vec![
          "Max::nord: Invalid comparison with Max[1, 2 + I, x] attempted."
            .to_string()
        ]
      )
    );
    assert_eq!(
      messages("Max[3, 2 + I]"),
      (
        "Max[2 + I, 3]".to_string(),
        vec!["Max::nord: Invalid comparison with 2 + I attempted.".to_string()]
      )
    );
    assert_eq!(
      messages("Min[1, 2, 3 + I]"),
      (
        "Min[1, 3 + I]".to_string(),
        vec![
          "Min::nord: Invalid comparison with 3 + I attempted.".to_string(),
          "Min::nord: Invalid comparison with 3 + I attempted.".to_string()
        ]
      )
    );
  }

  // Lists are compared within themselves first, innermost out.
  #[test]
  fn the_innermost_failing_list_is_named() {
    assert_eq!(
      messages("Max[{{1, I}, {2, 2 I}}, 1/2]").1,
      vec!["Max::nord: Invalid comparison with {1, I} attempted.".to_string()]
    );
    assert_eq!(
      messages("Max[{{I}}, 1/2]"),
      (
        "Max[1/2, {{I}}]".to_string(),
        vec!["Max::nord: Invalid comparison with {{I}} attempted.".to_string()]
      )
    );
    assert_eq!(
      messages("Max[{I}, 1/2]"),
      (
        "Max[I, 1/2]".to_string(),
        vec![
          "Max::nord: Invalid comparison with I attempted.".to_string(),
          "Max::nord: Invalid comparison with I attempted.".to_string()
        ]
      )
    );
  }
}

mod map_indexed_level_atoms {
  use super::*;

  // Rational and Complex numbers are atoms to a level specification.
  #[test]
  fn does_not_descend_into_numbers() {
    clear_state();
    assert_eq!(
      interpret("MapIndexed[f, {-3/4, 1 + I}, 2]").unwrap(),
      "{f[-3/4, {1}], f[1 + I, {2}]}"
    );
  }
}

mod join_level_messages {
  use super::*;

  // The expression is quoted in 2D OutputForm.
  #[test]
  fn normal1_lays_out_fractions() {
    clear_state();
    let r = interpret_with_stdout("Join[{x, -3/4}, {Pi}, 2]").unwrap();
    assert_eq!(
      r.warnings,
      vec![
        "                                3\nJoin::normal1: Expression {x, -(-)} at position 1 is expected to have nonatomic subexpression at level 2.\n                                4"
          .to_string()
      ]
    );
  }
}

mod structural_ops_on_own_head {
  use super::*;

  // A call rebuilt from a subject with the function's own head is evaluated
  // again: `Reverse[Reverse[1]]` reverses the atom `Reverse[1]` holds.
  #[test]
  fn rebuilt_call_is_reevaluated() {
    clear_state();
    assert_eq!(
      interpret(
        "Quiet[{Reverse[Reverse[1]], Take[Take[1, 1], 1], Drop[Drop[1, 1], 1]}]"
      )
      .unwrap(),
      "{Reverse[1], 1, 1}"
    );
    assert_eq!(
      interpret("Quiet[NestList[Reverse, 1, 3]]").unwrap(),
      "{1, Reverse[1], Reverse[1], Reverse[1]}"
    );
    assert_eq!(
      interpret("Quiet[Take[Take[1, 1], 5]]").unwrap(),
      "Take[Take[1, 1], 5]"
    );
  }
}

mod extremum_of_empty_lists {
  use super::*;

  // An empty list contributes the identity, which a number absorbs.
  #[test]
  fn identity_joins_the_arguments() {
    clear_state();
    assert_eq!(
      interpret("{Min[{}, x], Max[{}, x, y], Min[{{}}, x], Min[{}, x, 1], Min[{}, 3], Min[{{}, {}}]}").unwrap(),
      "{Min[x, Infinity], Max[x, y, -Infinity], Min[x, Infinity], Min[1, x], 3, Infinity}"
    );
  }

  #[test]
  fn with_a_complex_argument() {
    clear_state();
    let r = interpret_with_stdout("Max[{}, I]").unwrap();
    assert_eq!(r.result, "Max[I, -Infinity]");
    assert_eq!(r.warnings.len(), 2);
  }
}

mod extremum_lists_beside_complex_numbers {
  use super::*;

  // The real numbers of a list reduce to their extreme one before the
  // flattened call is evaluated again.
  #[test]
  fn list_reals_reduce_first() {
    clear_state();
    let r = interpret_with_stdout("Max[{1/2, 2.5}, I]").unwrap();
    assert_eq!(r.result, "Max[I, 2.5]");
    assert_eq!(
      r.warnings,
      vec!["Max::nord: Invalid comparison with I attempted."; 2]
    );
  }

  // Min reads the canonical order backwards and meets the complex number
  // after the list's real numbers: the whole call fails and stays.
  #[test]
  fn min_names_the_whole_call() {
    clear_state();
    let r = interpret_with_stdout("Min[{3}, I]").unwrap();
    assert_eq!(r.result, "Min[I, {3}]");
    assert_eq!(
      r.warnings,
      vec!["Min::nord: Invalid comparison with Min[I, {3}] attempted."]
    );
    clear_state();
    assert_eq!(
      interpret("Quiet[{Min[{1, 2}, x, I], Max[{-1, 2}, I]}]").unwrap(),
      "{Min[I, x, {1, 2}], Max[I, 2]}"
    );
  }
}

mod pad_level_count {
  use super::*;

  // An empty list is one level deep.
  #[test]
  fn empty_list_is_one_level() {
    clear_state();
    let r = interpret_with_stdout("PadRight[{}, {2, 3}, x]").unwrap();
    assert_eq!(r.result, "PadRight[{}, {2, 3}, x]");
    assert_eq!(
      r.warnings,
      vec![
        "PadRight::level: The padding specification {2, 3} involves 2 levels; the list {} has only 1 level."
      ]
    );
    clear_state();
    assert_eq!(
      interpret("Quiet[{PadRight[{{}}, {2, 3}], PadRight[{{{1}}, {}}, {2, 2, 2}], PadLeft[{{1, 2}, {}}, {2, 3}]}]").unwrap(),
      "{{{0, 0, 0}, {0, 0, 0}}, PadRight[{{{1}}, {}}, {2, 2, 2}], {{0, 1, 2}, {0, 0, 0}}}"
    );
  }

  // Message arguments are laid out in 2D OutputForm: a BigFloat shows its
  // digits, a fraction spans three lines; a Rational is an atom.
  #[test]
  fn messages_lay_out_arguments() {
    clear_state();
    let r = interpret_with_stdout("PadRight[{1.`20, 2}, {2, 3}]").unwrap();
    assert_eq!(
      r.warnings,
      vec![
        "PadRight::level: The padding specification {2, 3} involves 2 levels; the list {1.0000000000000000000, 2} has only 1 level."
      ]
    );
    clear_state();
    let r = interpret_with_stdout("PadLeft[1/2, 3]").unwrap();
    assert_eq!(r.result, "PadLeft[1/2, 3]");
    assert_eq!(
      r.warnings,
      vec![
        "                                                                        1\nPadLeft::normal: Nonatomic expression expected at position 1 in PadLeft[-, 3].\n                                                                        2"
      ]
    );
    clear_state();
    let r = interpret_with_stdout("Riffle[{1, 2}, x, (a -> b) ;; 3]").unwrap();
    assert_eq!(
      r.warnings,
      vec![
        "Riffle::rspec: The third argument (a -> b) ;; 3 should be a positive integer or a list with three integers."
      ]
    );
  }
}

mod span_output_form {
  use super::*;

  #[test]
  fn operands_bracket_by_precedence() {
    clear_state();
    assert_eq!(
      interpret("{ToString[(a -> b) ;; 3], ToString[(a + b) ;; c], ToString[Span[Span[1, 2], 3]], ToString[(1 == b) ;; 2], ToString[(1 && b) ;; 2]}").unwrap(),
      "{(a -> b) ;; 3, a + b ;; c, (1 ;; 2) ;; 3, (1 == b) ;; 2, (1 && b) ;; 2}"
    );
    assert_eq!(
      interpret("ToString[{1/2 ;; 3}]").unwrap(),
      " 1\n{- ;; 3}\n 2"
    );
  }
}

mod parts_and_ranges_of_held_expressions {
  use super::*;

  // A held chain of products or sums is one flat expression.
  #[test]
  fn parts_of_held_products() {
    clear_state();
    for (input, expected) in [
      (r#"Hold[a*b*c][[1, 2]]"#, r#"b"#),
      (r#"Hold[a - b - c][[1]]"#, r#"a - b - c"#),
      (r#"Hold[a/b][[1]]"#, r#"a/b"#),
      (r#"Hold[a + +b]"#, r#"Hold[a + b]"#),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{input}, InputForm]")).unwrap(),
        expected,
        "{input}"
      );
    }
  }

  // Only a range that ends at zero is snapped to it.
  #[test]
  fn range_crossing_zero_keeps_the_residue() {
    clear_state();
    for (input, expected) in [
      (r#"Range[-1, 1, 0.1][[11]]"#, r#"5.551115123125783*^-17"#),
      (r#"Last[Range[-1, 0, 0.01]]"#, r#"0."#),
      (
        r#"Table[x, {x, 1, -1, -0.1}][[11]]"#,
        r#"-5.551115123125783*^-17"#,
      ),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{input}, InputForm]")).unwrap(),
        expected,
        "{input}"
      );
    }
  }
}

mod multiple_harmonic_numbers_of_negative_weight {
  use super::*;

  // A negative weight multiplies by a power of the index.
  #[test]
  fn integer_weights_of_any_sign() {
    clear_state();
    for (input, expected) in [
      ("MultipleHarmonicNumber[5, {-2, 1}]", "1187/12"),
      ("MultipleHarmonicNumber[1, {-2, 1}]", "0"),
      ("MultipleHarmonicNumber[4, {-3, 2, 1}]", "401/12"),
      ("MultipleHarmonicNumber[3, {-1}]", "6"),
      ("MultipleHarmonicNumber[5, {2, 1}]", "59/96"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}
