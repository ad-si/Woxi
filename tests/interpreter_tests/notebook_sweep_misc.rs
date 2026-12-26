//! Regressions found while making Wolfram Demonstrations notebooks run:
//! semantic bugs that surfaced as generic Part/list/argument messages.
use super::*;

mod chart_dataset_wrappers {
  use super::*;

  // A Tooltip around the whole dataset only adds a hover label; the chart
  // is drawn from the data (MolecularPieCharts).
  #[test]
  fn pie_chart_of_tooltip_wrapped_dataset() {
    clear_state();
    assert_eq!(
      interpret(r#"Head[PieChart[Tooltip[{8, 10, 4, 2}, "tip"]]]"#).unwrap(),
      "Graphics"
    );
  }

  // QuantityForm is an inert display wrapper in script mode.
  #[test]
  fn quantity_form_stays_as_written() {
    clear_state();
    let out = interpret_with_stdout(
      r#"QuantityForm[Quantity[3, "Meters"], "Abbreviation"]"#,
    )
    .unwrap();
    assert_eq!(
      out.result,
      "QuantityForm[Quantity[3, Meters], Abbreviation]"
    );
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
  }
}

mod same_q_without_rendering {
  use super::*;

  // Parts compare structurally, and a number never equals an expression
  // holding a call: comparing `1` with `-InterpolatingFunction[…][t]` used
  // to render the whole table, per plot sample
  // (SeparationOfMethanolFromWaterByBatchRectification).
  #[test]
  fn parts_and_numbers_against_calls() {
    clear_state();
    assert_eq!(
      interpret(
        "{Hold[a[[1]]] === Hold[a[[1]]], Hold[a[[1]]] === Hold[a[[2]]], \
         1 === -f[x], 2 === E, 1 === 1., x === \"x\"}"
      )
      .unwrap(),
      "{True, False, False, False, False, False}"
    );
  }
}

mod internal_messages {
  use super::*;

  // The elimination in Solve/Reduce tries the branch where a denominator
  // vanishes and meets `1/0` there. That is the solver's own bookkeeping:
  // the message must not be generated at all, so `Check` does not fire, it
  // is not in `$MessageList`, and a front end (which shows the captured
  // messages) reports nothing.
  const SYSTEM: &str = "Solve[{8.314 == (22.4*p)/a + (22.4*p)/b, \
    0.0036639754618530535*a == (0.009871668311944718*p)^(2/7), \
    2269.12 == 44.8*p}, {a, b, p}]";

  #[test]
  fn solve_elimination_raises_no_messages() {
    clear_state();
    let result = interpret_with_stdout(SYSTEM).unwrap();
    assert!(
      result.result.starts_with("{{a -> 223.89"),
      "{}",
      result.result
    );
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
  }

  #[test]
  fn solve_elimination_does_not_trip_check() {
    clear_state();
    assert_eq!(
      interpret(&format!("Head[Check[{SYSTEM}, failed]]")).unwrap(),
      "List"
    );
    assert_eq!(interpret(&format!("{SYSTEM}; $MessageList")).unwrap(), "{}");
  }

  #[test]
  fn user_division_by_zero_still_reported() {
    clear_state();
    let result = interpret_with_stdout("1/0").unwrap();
    assert_eq!(result.result, "ComplexInfinity");
    assert!(result.warnings.iter().any(|w| w.contains("Power::infy")));
  }
}

mod element_alternatives {
  use super::*;

  #[test]
  fn list_becomes_flat_alternatives() {
    clear_state();
    assert_eq!(
      interpret("ToString[FullForm[Element[{a, 2, b, c}, Integers]]]").unwrap(),
      "Element[Alternatives[a, b, c], Integers]"
    );
    assert_eq!(
      interpret("Element[{a, 2, b}, Integers]").unwrap(),
      "Element[a | b, Integers]"
    );
    assert_eq!(
      interpret("Element[{a, 2.5, b}, Integers]").unwrap(),
      "False"
    );
  }

  // A long chain used to be a nested binary `a | (b | (c | …))` as deep as
  // the list was long, and re-evaluating the stored value hit
  // $RecursionLimit (an integer program over 1640 variables).
  #[test]
  fn long_variable_list_reevaluates() {
    clear_state();
    assert_eq!(
      interpret(
        "c = Thread[Array[z, 1640] \\[Element] Integers]; {Head[c], Length[c[[1]]]}"
      )
      .unwrap(),
      "{Element, 1640}"
    );
  }
}

mod count_rule_pattern {
  use super::*;

  // Count has no transformation-rule form (unlike Cases): a rule is a
  // pattern that matches rules.
  #[test]
  fn rule_is_a_pattern() {
    clear_state();
    assert_eq!(
      interpret(
        "{Count[{a -> 1, b -> 0}, _ -> 1], Count[{a :> 1, b -> 0}, _ :> 1], \
         Count[{f[a -> 1], b -> 1}, _ -> 1, Infinity]}"
      )
      .unwrap(),
      "{1, 1, 2}"
    );
    assert_eq!(
      interpret("Cases[{a -> 1, b -> 0}, _ -> 1]").unwrap(),
      "{1, 1}"
    );
  }
}

mod integer_programs {
  use super::*;

  // An inexact integer program is solved in machine precision (as in
  // Wolfram); the exact search over the rationals of decimal inputs took
  // minutes on a few hundred variables. The continuous variables of a mixed
  // problem still come out at the exact vertex.
  #[test]
  fn mixed_linear_programming_keeps_exact_vertex() {
    clear_state();
    assert_eq!(
      interpret(
        "LinearProgramming[{1., 2.5}, {{1, 2}, {3, 1}}, {3.5, 2}, {0, 0}, {Integers, Reals}]"
      )
      .unwrap(),
      "{3, 0.25}"
    );
    assert_eq!(
      interpret(
        "LinearProgramming[{1.5, 2}, {{1, 1}}, {{2.5, 1}}, {{0, 3}, {0, 3}}, {Integers, Reals}]"
      )
      .unwrap(),
      "{2, 0.5}"
    );
  }

  // The facility-location program of the "Facilities Location Problem"
  // Demonstration: 600 binary variables x[i, j], y[j].
  #[test]
  fn facility_location_over_indexed_variables() {
    clear_state();
    let result = interpret(
      "n = 24; pts = Table[{Cos[2. Pi i/n] (1 + i/10.), Sin[2. Pi i/n]}, {i, n}]; \
       var = Flatten@Join[Table[x[i, j], {i, n}, {j, n}], Table[y[j], {j, n}]]; \
       obj = Sum[EuclideanDistance[pts[[i]], pts[[j]]]*x[i, j], {i, n}, {j, n}]; \
       cons = Flatten@{Thread[0 <= var <= 1], Thread[var \\[Element] Integers], \
         Table[x[i, j] <= y[j], {i, n}, {j, n}], Sum[y[j], {j, n}] <= 3, \
         Table[Sum[x[i, j], {j, n}] == 1, {i, n}]}; \
       sol = NMinimize[{obj, cons}, var]; \
       {sol[[1]], Cases[sol[[2]], HoldPattern[y[j_] -> 1] :> j], Count[sol[[2]], _ -> 1]}",
    )
    .unwrap();
    assert_eq!(result, "{18.96359150724976, {4, 11, 22}, 27}");
  }
}

mod combinatorica_tableaux {
  use super::*;

  #[test]
  fn tableaux_of_a_shape_in_package_order() {
    clear_state();
    assert_eq!(
      interpret(
        "Quiet@Get[\"Combinatorica`\"]; \
         {Tableaux[{2, 2}], Tableaux[{3, 1}], Combinatorica`Tableaux[{1}]}"
      )
      .unwrap(),
      "{{{{1, 3}, {2, 4}}, {{1, 2}, {3, 4}}}, \
       {{{1, 3, 4}, {2}}, {{1, 2, 4}, {3}}, {{1, 2, 3}, {4}}}, {{{1}}}}"
    );
    assert_eq!(
      interpret("Take[Combinatorica`Tableaux[{3, 2, 1}], 3]").unwrap(),
      "{{{1, 4, 6}, {2, 5}, {3}}, {{1, 3, 6}, {2, 5}, {4}}, \
       {{1, 2, 6}, {3, 5}, {4}}}"
    );
  }

  #[test]
  fn tableaux_of_every_partition() {
    clear_state();
    assert_eq!(
      interpret("Combinatorica`Tableaux[3]").unwrap(),
      "{{{1, 2, 3}}, {{1, 3}, {2}}, {{1, 2}, {3}}, {{1}, {2}, {3}}}"
    );
  }

  #[test]
  fn number_of_tableaux_by_hook_lengths() {
    clear_state();
    assert_eq!(
      interpret(
        "{Combinatorica`NumberOfTableaux[{3, 2, 1}], \
         Combinatorica`NumberOfTableaux[{4, 3, 1}], \
         Combinatorica`NumberOfTableaux[5], \
         Length[Combinatorica`Tableaux[{4, 3, 1}]]}"
      )
      .unwrap(),
      "{16, 70, 26, 70}"
    );
  }

  #[test]
  fn non_shapes_stay_unevaluated() {
    clear_state();
    assert_eq!(
      interpret("Combinatorica`Tableaux[{2, 3}]").unwrap(),
      "Combinatorica`Tableaux[{2, 3}]"
    );
  }
}

mod upvalue_pattern_variables {
  use super::*;

  // A pattern variable inside a compound argument of an upvalue
  // (`R[tag_]`) is bound to that part of the actual argument, also in a
  // held position: it used to become `R[x][[1]]`, so `axis[tag] =.` reported
  // Unset::norep (the SU2 spinor map Demonstration's object deletion).
  #[test]
  fn held_positions_see_the_matched_part() {
    clear_state();
    assert_eq!(
      interpret(
        "R /: R[tag_].f[] := Hold[tag]; R /: g[R[t_]] := Hold[t]; \
         {R[x].f[], g[R[y]]}"
      )
      .unwrap(),
      "{Hold[x], Hold[y]}"
    );
  }

  #[test]
  fn unset_through_an_upvalue_method() {
    clear_state();
    let result = interpret_with_stdout(
      "Module[{axis, key}, axis[_] := {}; \
         R /: new[R[a_]] := (key = Unique[]; axis[key] = a; Return[R[key]]); \
         R /: R[tag_].delete[] := (axis[tag] =.;); \
         R /: R[tag_].get[] := axis[tag]]; \
       r = new[R[{1, 2, 3}]]; {r.get[], r.delete[]; r.get[]}",
    )
    .unwrap();
    assert_eq!(result.result, "{{1, 2, 3}, {}}");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
  }

  #[test]
  fn sequences_and_conditions() {
    clear_state();
    assert_eq!(
      interpret(
        "R /: h[R[a_, b__]] := {a, {b}}; R /: h2[R[a_, b___, c_]] := {a, {b}, c}; \
         tagG /: fH[tagG[x_]] := x + 1 /; x > 2; \
         S /: k[S[x_], S[x_]] := same; S /: k2[y_, S[x_]] := {x, y} /; x > y; \
         T /: m[T[x_]] /; x > 0 := pos; \
         {h[R[1, 2, 3]], h2[R[1, 2]], h[R[1]], fH[tagG[7]], fH[tagG[1]], \
          k[S[1], S[1]], k[S[1], S[2]], k2[1, S[2]], k2[3, S[2]], m[T[1]], m[T[-1]]}"
      )
      .unwrap(),
      "{{1, {2, 3}}, {1, {}, 2}, h[R[1]], 8, fH[tagG[1]], same, k[S[1], S[2]], \
       {2, 1}, k2[3, S[2]], pos, m[T[-1]]}"
    );
  }
}

mod unset_literal_values {
  use super::*;

  // `f[a] = 1` is kept apart from the pattern rules (the memoization
  // cache); `f[a] =.` has to find it there, with its arguments evaluated
  // as Set evaluates them.
  #[test]
  fn unset_removes_a_literal_value() {
    clear_state();
    assert_eq!(interpret("f[a] = 1; f[a] =.; f[a]").unwrap(), "f[a]");
    assert_eq!(
      interpret(
        "f[_] := 0; f[a] = 1; f[a] =.; k = Unique[]; g[k] = 1; g[k] =.; \
         {f[a], DownValues[f], DownValues[g]}"
      )
      .unwrap(),
      "{0, {HoldPattern[f[_]] :> 0}, {}}"
    );
  }

  #[test]
  fn unset_keeps_held_arguments_and_reports_missing() {
    clear_state();
    assert_eq!(
      interpret(
        "SetAttributes[h, HoldAll]; k = 1; h[k] = 5; h[k] =.; {h[k], DownValues[h]}"
      )
      .unwrap(),
      "{h[k], {}}"
    );
    let result = interpret_with_stdout("q[a] =.").unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(result.warnings.iter().any(|w| w.contains("Unset::norep")));
  }
}

mod upvalue_redefinition {
  use super::*;

  // A rule whose left-hand side differs only in pattern names replaces the
  // earlier one, as for down-values; the FullForm `Pattern[x, Blank[]]` a
  // SaveDefinitions dump writes is the same as `x_` (the SU2 spinor map
  // Demonstration replays its objects' methods that way).
  #[test]
  fn same_lhs_up_to_pattern_names_replaces() {
    clear_state();
    assert_eq!(
      interpret(
        "G /: G[t_].m[] := 1; G /: G[s_].m[] := 2; \
         U /: new[U[p_]] := 1; UpSetDelayed[new[U[Pattern[q$, Blank[]]]], 4]; \
         {UpValues[G], G[1].m[], Length[UpValues[U]], new[U[0]]}"
      )
      .unwrap(),
      "{{HoldPattern[G[s_] . m[]] :> 2}, 2, 1, 4}"
    );
  }

  #[test]
  fn shared_pattern_variables_still_distinguish_rules() {
    clear_state();
    assert_eq!(
      interpret(
        "S /: k[S[x_], S[x_]] := same; S /: k[S[x_], S[y_]] := diff; \
         {Length[UpValues[S]], k[S[1], S[1]], k[S[1], S[2]]}"
      )
      .unwrap(),
      "{2, same, diff}"
    );
  }
}

mod unique_fresh_names {
  use super::*;

  // Unique never hands out a symbol already in use: one with a value, or
  // one merely read in (the objects `$22`, `$23`, … a SaveDefinitions dump
  // restores).
  #[test]
  fn skips_symbols_in_use() {
    clear_state();
    let result = interpret(
      "$3 = 3; z = {$4, $2}; u = Table[Unique[], {4}]; \
       {Intersection[u, {$2, $3, $4}], Length[Union[u]]}",
    )
    .unwrap();
    assert_eq!(result, "{{}, 4}");
  }
}

mod upset_fullform_pattern_test {
  use super::*;

  // `r_h?test` written out as `PatternTest[Pattern[r, Blank[h]], test]` (a
  // SaveDefinitions dump of the potential-flow Demonstrations) still names
  // the tag `h`; it used to report UpSetDelayed::nosym.
  #[test]
  fn fullform_pattern_test_is_tagged_by_its_head() {
    clear_state();
    assert_eq!(
      interpret(
        "TwoDimQ[_] := True; \
         UpSetDelayed[ArcTan[PatternTest[Pattern[r, Blank[CV]], TwoDimQ]], at[r]]; \
         {ArcTan[CV[1, 2]], Length[UpValues[CV]]}"
      )
      .unwrap(),
      "{at[CV[1, 2]], 1}"
    );
  }
}

mod upvalue_sequence_slots {
  use super::*;

  // An upvalue's `v___h` / `a__` slot takes a run of arguments, also an
  // empty one: `Cross[u_CV, v___CV]` used to need exactly two arguments,
  // so the potential-flow Demonstrations' `Cross[ud]` stayed unevaluated.
  #[test]
  fn sequence_slots_take_runs_of_arguments() {
    clear_state();
    assert_eq!(
      interpret(
        "CV /: g[u_CV, v___CV] := gg[u, {v}]; CV /: h[a__, u_CV] := hh[{a}, u]; \
         {g[CV[1]], g[CV[1], CV[2], CV[3]], g[CV[1], 2], h[1, 2, CV[0]], h[CV[0]]}"
      )
      .unwrap(),
      "{gg[CV[1], {}], gg[CV[1], {CV[2], CV[3]}], g[CV[1], 2], hh[{1, 2}, CV[0]], h[CV[0]]}"
    );
  }
}

mod literal_rule_ordering {
  use super::*;

  // A rule with literal arguments is tried before a rule it is strictly
  // more specific than, also when that one has a literal argument too:
  // `f[0, 1]` before `f[l_, 1]`, `MPTPlot[{}, …, None, opts]` before
  // `MPTPlot[list_, …, None, opts]` (ModernPortfolioTheory).
  #[test]
  fn more_specific_literal_rule_goes_first() {
    clear_state();
    assert_eq!(
      interpret(
        "h1[l_, None] := gen; h1[{}, None] := empty; \
         h4[l_, 1] := gen; h4[0, 1] := zero; \
         f[l_, None, o___] := gen; f[{}, None, o___] := empty; \
         m[0, 1] := a; m[0, y_] := b; \
         {h1[{}, None], h1[{1}, None], h4[0, 1], h4[2, 1], f[{}, None], \
          f[{1}, None], m[0, 1], m[0, 2]}"
      )
      .unwrap(),
      "{empty, gen, zero, gen, empty, gen, a, b}"
    );
  }
}

mod function_interpolation_samples_held_expression {
  use super::*;

  // FunctionInterpolation samples its expression as written, with the
  // variable set to each number: a function defined only for numbers (as
  // the ballistics Demonstration's NDSolve-based F[Cd, …]) is interpolated
  // instead of evaluated once at the symbol.
  #[test]
  fn samples_numeric_only_function() {
    clear_state();
    assert_eq!(
      interpret(
        "k = 0; f[c_?NumericQ] := (k++; c^2); f[c_] := 0; \
         G = FunctionInterpolation[f[c], {c, 0, 1}]; \
         e = Sin[x]; H = FunctionInterpolation[e, {x, 0, 1}]; \
         x = 5; J = FunctionInterpolation[x^2, {x, 0, 2}]; \
         {G[0.5], k > 0, H[0.5], J[1.5], x}"
      )
      .unwrap(),
      "{0.25, True, 0.479425538604203, 2.25, 5}"
    );
  }
}

mod make_expression_boxes {
  use super::*;

  // A number standing in a box row is itself, and MakeExpression threads
  // over a list of boxes (SpreadsheetLikeSolution… reads its model's
  // variables back this way).
  #[test]
  fn numbers_in_boxes_and_lists_of_boxes() {
    clear_state();
    assert_eq!(
      interpret(
        "{ToExpression[RowBox[{\"g\", \"[\", 1, \"]\"}]], \
         MakeExpression[{RowBox[{\"g\", \"[\", 1, \"]\"}], RowBox[{\"g\", \"[\", 2, \"]\"}]}, StandardForm], \
         ToExpression[RowBox[{\"x\", \"+\", -2}]], MakeExpression[{}, StandardForm]}"
      )
      .unwrap(),
      "{g[1], {HoldComplete[g[1]], HoldComplete[g[2]]}, -2 + x, {}}"
    );
  }
}

mod solve_options_and_bad_domain {
  use super::*;

  // `WorkingPrecision -> p` numericizes the solution, and a third argument
  // that is no domain is a variable to eliminate (Solve::bdomv) — the
  // galactic-center ellipse Demonstration passes `Null` there.
  #[test]
  fn working_precision_and_null_domain() {
    clear_state();
    let result = interpret_with_stdout(
      "Solve[{a^2 == 2, b == 3}, {a, b}, Null, WorkingPrecision -> 20]",
    )
    .unwrap();
    assert_eq!(
      result.result,
      "{{a -> -1.41421356237309504880168872420969807857`20., b -> 3.`20.}, \
       {a -> 1.41421356237309504880168872420969807857`20., b -> 3.`20.}}"
    );
    assert!(result.warnings.iter().any(|w| w.contains("Solve::bdomv")));
    assert_eq!(
      interpret("Precision[a /. First[Solve[a^2 == 2, a, Reals, WorkingPrecision -> 30]]]")
        .unwrap(),
      "30."
    );
  }
}

mod filter_rules_patterns {
  use super::*;

  // FilterRules matches the left-hand sides with patterns (`Except[…]`,
  // `x[_]`), takes rules among the keys by their names, and treats an
  // option name as the same written as a string or a symbol.
  #[test]
  fn patterns_rules_and_string_names() {
    clear_state();
    assert_eq!(
      interpret(
        "{FilterRules[{a -> 1, b -> 2}, \"a\"], FilterRules[{a -> 1, b -> 2}, {a -> 5}], \
         FilterRules[{a -> 1, b :> 2, c -> 3}, Except[a]], \
         FilterRules[{x[1] -> 1, x[2] -> 2, y -> 3}, x[_]], FilterRules[{a -> 1}, {}], \
         FilterRules[{n -> {1}, Indexed[x, {2}] -> 3, c -> 4}, \
           Except[Alternatives[Indexed[x, {2}], Indexed[y, {2}]]]]}"
      )
      .unwrap(),
      "{{a -> 1}, {a -> 1}, {b :> 2, c -> 3}, {x[1] -> 1, x[2] -> 2}, {}, {n -> {1}, c -> 4}}"
    );
  }
}

mod turing_machine_head_displacement {
  use super::*;

  // An `{s, pos, x}` head spec starts the reported displacement at `x`
  // (FractalDimensionVersusTimeComplexityInTuringMachines); the whole
  // triple used to be taken for the state, so the machine never moved.
  #[test]
  fn three_element_head_spec() {
    clear_state();
    assert_eq!(
      interpret(
        "TuringMachine[{91290, 3, 2}, {{1, 2, 0}, {{1, 1, Null}, 0}}, 3]"
      )
      .unwrap(),
      "{{{1, 4, 0}, {0, 0, 1, 1, Null}}, {{1, 3, -1}, {0, 0, 1, 0, Null}}, \
       {{1, 2, -2}, {0, 0, 0, 0, Null}}, {{2, 1, -3}, {0, 0, 0, 0, Null}}}"
    );
    assert_eq!(
      interpret("TuringMachine[{91290, 3, 2}, {{1, 2, 5}, {1, 1, 0, 1}}, 2]")
        .unwrap(),
      "{{{1, 2, 5}, {1, 1, 0, 1}}, {{1, 1, 4}, {1, 0, 0, 1}}, {{1, 4, 3}, {0, 0, 0, 1}}}"
    );
  }
}

mod plot_compiled_sampling {
  use super::*;

  // A symbol holding the plotted expression is compiled as that
  // expression, and compiled again once it is reassigned.
  #[test]
  fn symbol_body_follows_its_value() {
    clear_state();
    assert_eq!(
      interpret(
        "S = x; a = Plot[S, {x, 0, 1}]; S = 2 x; b = Plot[S, {x, 0, 1}]; \
         {a === b, MinMax[Cases[b, Line[l_] :> l[[All, 2]], Infinity]]}"
      )
      .unwrap(),
      "{False, {4.081632653061224*^-8, 1.9999999591836735}}"
    );
  }

  // A replacement on such a symbol is applied to its value, with the plot
  // variable localized even when it has a global value.
  #[test]
  fn replacement_on_a_symbol_body() {
    clear_state();
    assert_eq!(
      interpret(
        "S = m^2; c = 5; p = Plot[S /. m -> 2 c, {c, 0, 1}]; \
         MinMax[Cases[p, Line[l_] :> l[[All, 2]], Infinity]]"
      )
      .unwrap(),
      "{1.6659725114535607*^-15, 3.9999998367346956}"
    );
  }

  // Reciprocal and inverse hyperbolic functions compile, so a contour
  // surface of them is sampled numerically.
  #[test]
  fn hyperbolic_functions_compile() {
    clear_state();
    assert_eq!(
      interpret(
        "Head[ContourPlot3D[Sech[x]^2 + Coth[y + 3] + ArcTanh[z/3], \
          {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Contours -> {1.5}]]"
      )
      .unwrap(),
      "Graphics3D"
    );
  }

  // A sample that machine arithmetic overflows on the way is evaluated with
  // Wolfram's promotion semantics (an overflow is kept, a machine underflow
  // is zero, a promoted number never underflows); one with a negative
  // number to a non-integer power is complex, and left out unless a zero
  // factor makes it 0. + 0. I.
  #[test]
  fn overflowing_and_complex_samples() {
    clear_state();
    assert_eq!(
      interpret(
        "{Round[MinMax[Cases[Plot[10.^x/10.^(x - 1), {x, 400, 410}], \
           Line[l_] :> l[[All, 2]], Infinity]], 10^-6], \
          MinMax[Cases[Plot[10.^x 10.^(1 - x), {x, 400, 410}], \
           Line[l_] :> l[[All, 2]], Infinity]], \
          Length[Cases[Plot[0. (-2.)^x, {x, 0.1, 0.9}], Line[_], Infinity]], \
          Length[Cases[Plot[(-2.)^x, {x, 0.1, 0.9}], Line[_], Infinity]]}"
      )
      .unwrap(),
      "{{10, 10}, {0., 0.}, 1, 0}"
    );
  }
}

mod numeric_base_power_products {
  use super::*;

  // Powers of numeric bases under one symbolic exponent multiply, an
  // opposite exponent divides, and powers of one machine-real base add
  // their exponents (wolframscript).
  #[test]
  fn numeric_bases_combine() {
    assert_eq!(
      interpret(
        "{2^x 3^x, 2.^x 3^x, (-2)^x 3^x, (-2)^x (-3)^x, Pi^x 2^x, I^x 2^x, \
          6^x/2^x, 2^x 3^x 5^(-x), 2^(-x) 3^(-x), E^x 2^x, \
          2^Sqrt[x] 3^Sqrt[x], 2.^x 2.^y 3.^y, 2.^x 2.^(-x), 0.5^x 2.^x, \
          1.^x, 10.^x 10.^(1 - x), 2.^x 4.^(x/2), 2^(2 x) 3^x}"
      )
      .unwrap(),
      "{6^x, 6.^x, (-6)^x, (-3)^x*(-2)^x, (2*Pi)^x, (2*I)^x, 3^x, \
       (6/5)^x, 6^(-x), (2*E)^x, 6^Sqrt[x], 2.^(x + y)*3.^y, 1., 1., 1., \
       10., 2.^x*4.^(x/2), 2^(2*x)*3^x}"
    );
  }
}

mod find_minimum_derivative_cache {
  use super::*;

  // The symbolic derivatives of an objective minimized again from another
  // start are reused, and a different objective takes its own.
  #[test]
  fn repeated_and_different_objectives() {
    clear_state();
    assert_eq!(
      interpret(
        "f = (x - 1)^2 + (y + 2)^4 + Cos[x y]; \
         {Round[10^6 {x, y} /. FindMinimum[f, {{x, 0}, {y, 0}}][[2]]], \
          Round[10^6 {x, y} /. FindMinimum[f, {{x, 2}, {y, -3}}][[2]]], \
          Round[10^6 {x, y} /. FindMinimum[(x - 3)^2 + (y - 1)^2, \
           {{x, 0}, {y, 0}}][[2]]]}"
      )
      .unwrap(),
      "{{1232150, -2391083}, {1232150, -2391083}, {3000000, 1000000}}"
    );
  }
}

mod optimize_inexact_constraints {
  use super::*;

  // A one-variable constraint that is no plain bound is honored, and a
  // reduced objective's unboundedness probed while trying the constraint
  // boundaries is no message of the call.
  #[test]
  fn nonlinear_one_variable_constraints() {
    clear_state();
    assert_eq!(
      interpret(
        "{First[NMaximize[{x^2, x^2 <= 4}, x]], \
          Round[10^4 First[NMaximize[{x, x^2 <= 4}, x]]], \
          Round[10^6 First[NMinimize[{x, 3 x^2 - 4 x - 2 <= 0}, x]]], \
          Round[10^6 First[NMaximize[{x^2 + y^2, \
            x + y == 1 && x^2 + 2 y^2 <= 4}, {x, y}]]]}"
      )
      .unwrap(),
      "{4., 20000, -387426, 3480506}"
    );
    assert_eq!(woxi::get_captured_messages_raw(), Vec::<String>::new());
  }

  // Machine reals that appear only in the constraints still make an
  // exact optimizer that gives up fall back to the numeric one, with the
  // Reals domain given or not.
  #[test]
  fn reals_only_in_constraints() {
    clear_state();
    assert_eq!(
      interpret(
        "c = 0.3 x + 0.5 y + 0.8 z == 0. && \
           0.9 x^2 + 0.3 x y + 0.4 y^2 + 0.2 y z + 0.15 z^2 == 1.; \
         {Round[10^6 First[Maximize[{x^2 + y^2 + z^2, c}, {x, y, z}, Reals]]], \
          Round[10^6 First[Minimize[{x^2 + y^2 + z^2, c}, {x, y, z}]]]}"
      )
      .unwrap(),
      "{4342108, 1235341}"
    );
  }
}

mod scoped_globals_localize_builtins {
  use super::*;

  // A Manipulate's control values are installed as scoped globals; a
  // control named like a protected built-in (`Tree`) is localized as Block
  // localizes it, so code running with it bound can assign it, and the
  // built-in is back afterwards.
  #[test]
  fn protected_name_is_assignable_while_bound() {
    clear_state();
    let result = woxi::with_scoped_globals(
      &[("Tree".to_string(), "{}".to_string())],
      || {
        woxi::interpret("Tree = Append[Tree, 1]; Tree = Append[Tree, 2]; Tree")
      },
    )
    .unwrap();
    assert_eq!(result, "{1, 2}");
    assert_eq!(
      interpret("MemberQ[Attributes[Tree], Protected]").unwrap(),
      "True"
    );
    assert_eq!(woxi::get_captured_messages_raw(), Vec::<String>::new());
  }
}

mod coordinate_transform_charts {
  use super::*;

  // CoordinateTransformData[] lists every transformation between charts of
  // one dimension (a target's parameters renamed where they clash with the
  // source's), and each entry maps its chart to Cartesian coordinates.
  #[test]
  fn listing_and_chart_mappings() {
    clear_state();
    assert_eq!(
      interpret(
        "all = CoordinateTransformData[]; \
         {Length[all], Counts[all[[All, 3]]], \
          ToString[all[[101]], InputForm, CharacterEncoding -> \"PrintableASCII\"]}"
      )
      .unwrap(),
      "{278, <|2 -> 40, 3 -> 229, 1 -> 5, 4 -> 4|>, \
       {{\"ConfocalParaboloidal\", {\\[FormalAlpha], \\[FormalBeta]}} -> \
       {\"Confocal\", {\\[FormalAlpha][1], \\[FormalBeta][1], \\[FormalGamma]}}, \
       \"Euclidean\", 3}}"
    );
    assert_eq!(
      interpret(
        "cs = Cases[CoordinateTransformData[], \
           {R_[_, \"Cartesian\"], _, n_} /; n == 3]; \
         ToString[CoordinateTransformData[cs[[1]], \"Mapping\"][{u, v, w}] /. \
           \\[FormalA] -> a, InputForm]"
      )
      .unwrap(),
      "{(a*Sinh[v])/(-Cos[u] + Cosh[v]), (a*Sin[u])/(-Cos[u] + Cosh[v]), w}"
    );
  }
}

mod worked_solutions_of_linear_odes {
  use super::*;

  fn check(cases: &[(&str, &str)]) {
    for (input, expected) in cases {
      clear_state();
      assert_eq!(interpret(input).unwrap(), *expected, "{input}");
    }
  }

  // The quotient `Simplify` returns is integrated like the one written out,
  // without the stray constant integration by parts leaves in the result.
  #[test]
  fn integrate_simplified_quotient_by_power() {
    check(&[
      ("Integrate[Simplify[(5 + 4 x)/x^2], x]", "-5/x + 4*Log[x]"),
      ("Integrate[(5 + 4 x)/x^2, x]", "-5/x + 4*Log[x]"),
      ("Integrate[Simplify[(5 - 4 x)/x^2], x]", "-5/x - 4*Log[x]"),
      (
        "Integrate[Simplify[(a + b x)/x^3], x] - Integrate[(a + b x)/x^3, x]",
        "0",
      ),
    ]);
  }

  // An unknown that depends on another one, `f[x]` or `c'[x]`, counts as a
  // variable of its own in the order `Simplify` gives an equation.
  #[test]
  fn simplify_orders_equations_for_unknown_functions() {
    check(&[
      ("Simplify[f[x] == 1 + x]", "1 + x == f[x]"),
      (
        "FullSimplify[c'[x] == 4 + x]",
        "4 + x == Derivative[1][c][x]",
      ),
      ("Simplify[f[y] == 1 + x]", "1 + x == f[y]"),
      ("Simplify[2 f[x] == 4 x]", "2*x == f[x]"),
      // Not a polynomial in its unknowns.
      ("Simplify[f[x] == (1 + x)/x^2]", "f[x] == (1 + x)/x^2"),
    ]);
  }

  // The constants of a general solution are typeset c₁, c₂, …
  #[test]
  fn generated_constants_are_typeset_with_a_subscript() {
    check(&[
      ("ToBoxes[C[1]]", "TemplateBox[{1}, C]"),
      (
        "ToBoxes[C[2], TraditionalForm]",
        "FormBox[TemplateBox[{2}, CTraditional], TraditionalForm]",
      ),
      ("ToString[C[1], TeXForm]", "c_1"),
      ("ToExpression[ToBoxes[C[1]]]", "C[1]"),
      ("ToExpression[ToBoxes[x + C[1] y]]", "x + y*C[1]"),
      (
        "ToExpression[ToBoxes[Superscript[a, b]]]",
        "Superscript[a, b]",
      ),
      ("ToExpression[ToBoxes[Transpose[m]]]", "Transpose[m]"),
      // `C` alone and other calls of it are no such constant.
      ("ToBoxes[C]", "C"),
    ]);
  }

  // The constant's term comes last in a two-term sum.
  #[test]
  fn generated_constant_term_follows_in_traditional_form() {
    clear_state();
    let boxes =
      interpret("ToBoxes[(6 + x)/3 + C[1]/x, TraditionalForm]").unwrap();
    let constant = boxes.find("CTraditional").unwrap();
    let polynomial = boxes.find("6").unwrap();
    assert!(polynomial < constant, "{boxes}");
  }

  #[test]
  fn generated_constant_is_drawn_as_a_subscripted_c() {
    for form in ["C[7]", "TraditionalForm[C[7]]"] {
      clear_state();
      let svg = interpret(&format!("ExportString[{form}, \"SVG\"]")).unwrap();
      assert!(!svg.contains("C["), "{svg}");
      assert!(svg.contains(">c<") && svg.contains(">7<"), "{svg}");
    }
  }

  // A column insets its items, so a text line may only be as wide as the
  // pane less the left margin of its cells.
  #[test]
  fn column_text_in_a_pane_breaks_before_the_pane_edge() {
    clear_state();
    let text = "item ".repeat(40);
    let svg = interpret(&format!(
      "ExportString[Pane[Column[{{Text[\"{}\"], Text[\"end\"]}}], \
       {{300, 200}}], \"SVG\"]",
      text.trim()
    ))
    .unwrap();
    let longest = svg
      .split('>')
      .filter_map(|piece| piece.split('<').next())
      .filter(|piece| piece.starts_with("item"))
      .map(|piece| piece.split(' ').count())
      .max()
      .unwrap();
    // Ten words take 299.5 points of 14-point text, more than the 294 the
    // margin leaves of the 300; nine take 269.2.
    assert_eq!(longest, 9, "{svg}");
  }
}
