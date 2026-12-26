use super::*;

// A large stored value that already evaluated to itself is returned as is on
// later reads, until a definition, attribute, option or context changes (see
// `src/epoch.rs`). These tests pin down both halves: reads are cheap, and
// every kind of change still shows through. The values hold at least 16
// elements, the size at which a stored value is shared and can be reused.
mod evaluation_reuse {
  use super::*;

  mod invalidation {
    use super::*;

    // The mark that a stored list evaluated to itself belongs to that list:
    // its elements reused as the arguments of another head (`MinMax` and
    // `Max @@` spreading them into `Min[…]`/`Max[…]`) must still evaluate.
    #[test]
    fn stored_list_elements_under_another_head_evaluate() {
      clear_state();
      assert_eq!(interpret("x = {3, 1, 2}; MinMax[x]").unwrap(), "{1, 3}");
      clear_state();
      assert_eq!(
        interpret("l = Range[20]; ({MinMax[#], Max @@ #} &)[l]").unwrap(),
        "{{1, 20}, 20}"
      );
      clear_state();
      assert_eq!(
        interpret("v = Range[5, 25]; Differences[MinMax[v]]").unwrap(),
        "{20}"
      );
    }

    #[test]
    fn new_down_value_reaches_a_stored_value() {
      clear_state();
      assert_eq!(
        interpret("r = Table[f[i], {i, 20}]; r; f[3] = 5; r[[3]]").unwrap(),
        "5"
      );
    }

    #[test]
    fn new_own_value_reaches_a_stored_value() {
      clear_state();
      assert_eq!(
        interpret("r = Table[y^i, {i, 20}]; r; y = 2; Total[r]").unwrap(),
        "2097150"
      );
    }

    // A nest grown in a loop is reused across the loop's assignments, but
    // not across one to a symbol it mentions.
    #[test]
    fn new_own_value_reaches_a_nested_accumulator() {
      clear_state();
      assert_eq!(
        interpret(
          "r = {}; Do[r = {r, x^i}, {i, 20}]; r; x = 2; Total[Flatten[r]]"
        )
        .unwrap(),
        "2097150"
      );
    }

    #[test]
    fn block_reaches_a_nested_accumulator() {
      clear_state();
      assert_eq!(
        interpret(
          "r = {}; Do[r = {r, x^i}, {i, 20}]; r; \
           {Block[{x = 2}, Total[Flatten[r]]], Last[r]}"
        )
        .unwrap(),
        "{2097150, x^20}"
      );
    }

    #[test]
    fn unset_reaches_a_stored_value() {
      clear_state();
      assert_eq!(
        interpret("r = Table[w^i, {i, 20}]; w = 2; r; w =.; r[[2]]").unwrap(),
        "w^2"
      );
    }

    #[test]
    fn clear_reaches_a_stored_value() {
      clear_state();
      assert_eq!(
        interpret(
          "r = Table[g[i], {i, 20}]; r; g[x_] := x^2; t = Total[r]; \
           Clear[g]; {t, r[[2]]}"
        )
        .unwrap(),
        "{2870, g[2]}"
      );
    }

    #[test]
    fn set_attributes_reaches_a_stored_value() {
      clear_state();
      assert_eq!(
        interpret(
          "r = Table[h[b, a], {20}]; r; SetAttributes[h, Orderless]; r[[1]]"
        )
        .unwrap(),
        "h[a, b]"
      );
    }

    #[test]
    fn clear_attributes_reaches_a_stored_value() {
      clear_state();
      assert_eq!(
        interpret(
          "SetAttributes[h, HoldAll]; r = Table[h[1 + 1], {20}]; r; \
           ClearAttributes[h, HoldAll]; r[[1]]"
        )
        .unwrap(),
        "h[2]"
      );
    }

    #[test]
    fn block_reaches_a_stored_value_and_is_undone() {
      clear_state();
      assert_eq!(
        interpret(
          "r = Table[q^i, {i, 20}]; r; {Block[{q = 2}, Total[r]], r[[3]]}"
        )
        .unwrap(),
        "{2097150, q^3}"
      );
    }

    #[test]
    fn block_of_a_defined_symbol_reaches_a_stored_value_and_is_undone() {
      clear_state();
      assert_eq!(
        interpret(
          "r = Table[v[i], {i, 20}]; r; v[i_] := i^2; \
           {Block[{v}, ToString[r[[3]]]], r[[3]]}"
        )
        .unwrap(),
        "{v[3], 9}"
      );
    }

    #[test]
    fn sum_index_with_a_value_is_localized_and_restored() {
      clear_state();
      assert_eq!(
        interpret("k = 7; c = 2; {Sum[c k, {k, 3}], k}").unwrap(),
        "{12, 7}"
      );
    }

    #[test]
    fn a_memoized_value_mentioning_its_function_is_read_anew() {
      clear_state();
      assert_eq!(
        interpret(
          "f[1] = Table[f[2] + i, {i, 20}]; f[1]; f[2] = 10; Total[f[1]]"
        )
        .unwrap(),
        "410"
      );
      clear_state();
      assert_eq!(
        interpret(
          "m[1] = Table[q^i, {i, 20}]; m[1]; q = 2; t = Total[m[1]]; q =.; \
           {t, m[1][[2]]}"
        )
        .unwrap(),
        "{2097150, q^2}"
      );
    }

    #[test]
    fn assignment_inside_a_loop_reaches_a_stored_value() {
      clear_state();
      assert_eq!(
        interpret("r = Table[q^i, {i, 20}]; Table[q = k; Total[r], {k, 3}]")
          .unwrap(),
        "{20, 2097150, 5230176600}"
      );
    }

    #[test]
    fn up_value_reaches_a_stored_value() {
      clear_state();
      assert_eq!(
        interpret(
          "r = Table[u[t[i]], {i, 20}]; r; t /: u[t[x_]] := x; Total[r]"
        )
        .unwrap(),
        "210"
      );
    }

    #[test]
    fn part_assignment_reaches_a_stored_value() {
      clear_state();
      assert_eq!(
        interpret(
          "r = Table[f[a, i], {i, 20}]; r; a = {1, 2}; r; a[[1]] = 7; r[[3]]"
        )
        .unwrap(),
        "f[{7, 2}, 3]"
      );
    }

    #[test]
    fn delayed_own_value_reaches_a_stored_value() {
      clear_state();
      assert_eq!(
        interpret("r = Table[f[b, i], {i, 20}]; r; b := 3; r[[2]]").unwrap(),
        "f[3, 2]"
      );
    }

    #[test]
    fn a_later_definition_reaches_an_appended_list() {
      clear_state();
      assert_eq!(
        interpret(
          "x = Table[g[i], {i, 20}]; x; AppendTo[x, g[21]]; x; \
           g[n_] := n; Total[x]"
        )
        .unwrap(),
        "231"
      );
    }

    #[test]
    fn a_later_own_value_reaches_an_appended_element() {
      clear_state();
      assert_eq!(
        interpret(
          "x = Table[UndirectedEdge[i, 1], {i, 20}]; x; x = Append[x, q]; \
           x; q = 5; Last[x]"
        )
        .unwrap(),
        "5"
      );
    }

    #[test]
    fn memoized_value_sees_later_definitions() {
      clear_state();
      assert_eq!(
        interpret(
          "res[1] = Table[k[i], {i, 20}]; res[1]; k[3] = 0; res[1][[3]]"
        )
        .unwrap(),
        "0"
      );
    }

    // A stored value counts as evaluated, messages and all: reading it
    // again does not repeat them, as in wolframscript (a call that stayed
    // unevaluated used to print its message on every read).
    #[test]
    fn a_stored_value_does_not_repeat_its_messages() {
      clear_state();
      assert_eq!(
        interpret(
          "r = Quiet[Table[{1, 2}[[5]], {20}]]; Quiet[r]; \
           Check[Length[r], \"msg\"]"
        )
        .unwrap(),
        "20"
      );
      assert_eq!(
        interpret("s = Quiet[Nearest[{}, {1, 2}]]; Check[s, \"msg\"]").unwrap(),
        "Nearest[{}, {1, 2}]"
      );
    }

    #[test]
    fn a_stored_unevaluated_call_sees_a_later_definition() {
      clear_state();
      assert_eq!(interpret("s = g[2]; g[x_] := x^2; s").unwrap(), "4");
    }
  }

  mod pure_functions {
    use super::*;

    // A pure function holds its body, so a stored list holding one is
    // still a fixed point, yet a later value of a symbol its body or a
    // sibling element mentions must still show through.
    #[test]
    fn a_later_own_value_reaches_a_list_holding_pure_functions() {
      clear_state();
      assert_eq!(
        interpret(
          "r = Table[{i, a, (# + a) &, Function[t, t a]}, {i, 20}]; r; \
           a = 2; {r[[3, 2]], r[[3, 3]][1], r[[3, 4]][5], r[[3, 3]]}"
        )
        .unwrap(),
        "{2, 3, 10, #1 + a & }"
      );
    }

    #[test]
    fn a_later_definition_reaches_a_list_holding_pure_functions() {
      clear_state();
      assert_eq!(
        interpret(
          "r = Table[{f[i], #^2 &}, {i, 20}]; r; f[3] = 7; \
           {r[[3, 1]], r[[4, 1]], r[[3, 2]][4]}"
        )
        .unwrap(),
        "{7, f[4], 16}"
      );
    }

    // Exact polyhedron coordinates hold `Root[poly &, k]` entries. Reading
    // them in a call made after a later definition evaluated the whole
    // list again on every read, as its pure functions kept it from ever
    // being recognized as evaluated (a 3D demonstration that perforates
    // the faces of 12 such polyhedra took 47 s per frame).
    #[test]
    fn reading_a_list_holding_pure_functions_is_cheap() {
      clear_state();
      interpret(
        "x = Table[{i, Root[#^5 - # - 1 &, 1], Function[t, t + i]}, {i, 20000}]; \
         g[p_] := Length[p];",
      )
      .unwrap();
      let start = std::time::Instant::now();
      assert_eq!(interpret("Do[g[x], {300}]; g[x]").unwrap(), "20000");
      let elapsed = start.elapsed();
      assert!(elapsed.as_secs() < 5, "300 reads took {elapsed:?}");
    }
  }

  // A root of a numeric sum with a rational factor that has no perfect
  // power to pull out stays merged (`Sqrt[(5 + Sqrt[5])/10]`). It was built
  // as a `Sqrt[…]` call rather than the canonical power, so evaluating it
  // again rebuilt it, and a stored list of such coordinates was never
  // recognized as evaluated.
  mod merged_radicals {
    use super::*;

    #[test]
    fn a_merged_radical_is_unchanged_by_evaluating_it_again() {
      clear_state();
      assert_eq!(
        interpret(
          "r = {Sqrt[(5 + Sqrt[5])/10], Sqrt[2/(5 + Sqrt[5])], \
           ((3 + Sqrt[17])/2)^(1/3), Sqrt[12 (1 + Sqrt[2])]}; \
           {r, FullForm[r[[1]]] === FullForm[Evaluate[r[[1]]]], \
           Head[r[[1]]], r[[1]]^2}"
        )
        .unwrap(),
        "{{Sqrt[(5 + Sqrt[5])/10], Sqrt[2/(5 + Sqrt[5])], \
         ((3 + Sqrt[17])/2)^(1/3), 2*Sqrt[3*(1 + Sqrt[2])]}, True, Power, \
         (5 + Sqrt[5])/10}"
      );
    }

    #[test]
    fn reading_a_list_of_merged_radicals_is_cheap() {
      clear_state();
      interpret(
        "x = Table[Sqrt[(i + Sqrt[5])/10], {i, 20000}]; g[p_] := Length[p];",
      )
      .unwrap();
      let start = std::time::Instant::now();
      assert_eq!(interpret("Do[g[x], {300}]; g[x]").unwrap(), "20000");
      let elapsed = start.elapsed();
      assert!(elapsed.as_secs() < 5, "300 reads took {elapsed:?}");
    }
  }

  mod speed {
    use super::*;

    #[test]
    fn reading_a_large_expanded_sum_repeatedly_is_cheap() {
      clear_state();
      interpret("r = Expand[(a + b + c + d)^12];").unwrap();
      let start = std::time::Instant::now();
      assert_eq!(interpret("Do[r, {1000}]; Length[r]").unwrap(), "455");
      let elapsed = start.elapsed();
      assert!(
        elapsed.as_secs() < 2,
        "1000 reads of a 455-term sum took {elapsed:?}"
      );
    }

    // A list of symbolic records (graph edges) that only protected symbols
    // occur in: reading it between the unrelated assignments of a loop must
    // not evaluate its 20000 records again each time.
    fn reads_between(assignments: &str) -> std::time::Duration {
      clear_state();
      interpret(
        "x = Table[UndirectedEdge[{\"H\", i}, {\"C\", 1}], {i, 20000}]; \
         a = {{1, 2}};",
      )
      .unwrap();
      let start = std::time::Instant::now();
      interpret(&format!("Do[{assignments}; Length[x], {{i, 300}}]")).unwrap();
      start.elapsed()
    }

    #[test]
    fn reading_a_list_between_part_assignments_is_cheap() {
      let elapsed = reads_between("a[[1, 1]] -= 1");
      assert!(elapsed.as_secs() < 5, "300 reads took {elapsed:?}");
      assert_eq!(interpret("a").unwrap(), "{{-299, 2}}");
    }

    // Localizing a symbol that has no definitions (the index of a `Sum`
    // whose summand mentions a variable, a `Block` variable) takes nothing
    // away and puts nothing back, so it must not look like a change to
    // every definition there is.
    #[test]
    fn reading_a_list_between_sums_is_cheap() {
      let elapsed = reads_between("Sum[k + i, {k, 3}]");
      assert!(elapsed.as_secs() < 5, "300 reads took {elapsed:?}");
    }

    #[test]
    fn reading_a_list_between_blocks_is_cheap() {
      let elapsed = reads_between("Block[{u = i}, u^2]");
      assert!(elapsed.as_secs() < 5, "300 reads took {elapsed:?}");
    }

    #[test]
    fn reading_a_list_between_delayed_assignments_is_cheap() {
      let elapsed = reads_between("b := i");
      assert!(elapsed.as_secs() < 5, "300 reads took {elapsed:?}");
    }

    #[test]
    fn reading_a_list_between_appends_is_cheap() {
      let elapsed = reads_between("x = Append[x, i]");
      assert!(elapsed.as_secs() < 5, "300 reads took {elapsed:?}");
      assert_eq!(interpret("{Length[x], Last[x]}").unwrap(), "{20300, 300}");
    }

    #[test]
    fn reading_a_list_between_append_tos_is_cheap() {
      let elapsed = reads_between("AppendTo[x, UndirectedEdge[i, 1]]");
      assert!(elapsed.as_secs() < 5, "300 reads took {elapsed:?}");
      assert_eq!(
        interpret("{Length[x], First[Last[x]]}").unwrap(),
        "{20300, 300}"
      );
    }

    // Accumulating by nesting, `r = {r, x}`: each step wraps the previous
    // value, so asking whether the new value mentions only protected
    // symbols must not walk the whole nest again (issue #3680, quadratic
    // since the question was added).
    #[test]
    fn growing_a_nested_list_in_a_loop_is_linear() {
      clear_state();
      let start = std::time::Instant::now();
      interpret("r = {}; Do[r = {r, i^2}, {i, 20000}]").unwrap();
      let elapsed = start.elapsed();
      assert!(elapsed.as_secs() < 2, "20000 steps took {elapsed:?}");
      assert_eq!(
        interpret("{Depth[r], Flatten[r] === Range[20000]^2}").unwrap(),
        "{20002, True}"
      );
    }

    // The same with a symbolic element: the value mentions `x`, which is
    // unprotected, yet assigning the loop variable `i` cannot change it,
    // so each step evaluates only the new level. Evaluating the whole nest
    // again on every step was quadratic and recursed once per level, past
    // `$RecursionLimit` at 1024 levels.
    #[test]
    fn growing_a_symbolic_nested_list_in_a_loop_is_linear() {
      clear_state();
      let start = std::time::Instant::now();
      interpret("r = {}; Do[r = {r, x^i}, {i, 20000}]").unwrap();
      let elapsed = start.elapsed();
      assert!(elapsed.as_secs() < 2, "20000 steps took {elapsed:?}");
      assert_eq!(
        interpret("{Depth[r], Last[r], Length[Flatten[r]]}").unwrap(),
        "{20002, x^20000, 20000}"
      );
    }

    // A call nested in itself by `Nest` is not evaluated all the way down
    // on each step either.
    #[test]
    fn nesting_a_call_past_the_recursion_limit() {
      clear_state();
      assert_eq!(
        interpret("Depth[Nest[g[#, y] &, 0, 3000]]").unwrap(),
        "3001"
      );
    }

    // The value of `f[lit] = …` is stored as evaluated, like a symbol's: its
    // first read must not rebuild every term either (issue #2142).
    #[test]
    fn the_first_read_of_a_large_memoized_value_is_cheap() {
      clear_state();
      interpret("res[1] = Expand[(a + b + c + d + e)^30];").unwrap();
      let start = std::time::Instant::now();
      assert_eq!(interpret("Length[res[1]]").unwrap(), "46376");
      let elapsed = start.elapsed();
      assert!(
        elapsed.as_millis() < 500,
        "reading a 46376-term sum took {elapsed:?}"
      );
    }

    #[test]
    fn reading_a_large_memoized_value_repeatedly_is_cheap() {
      clear_state();
      interpret("res[1] = Expand[(a + b + c + d)^12];").unwrap();
      let start = std::time::Instant::now();
      assert_eq!(
        interpret("Do[res[1], {1000}]; Length[res[1]]").unwrap(),
        "455"
      );
      let elapsed = start.elapsed();
      assert!(
        elapsed.as_secs() < 2,
        "1000 reads of a memoized 455-term sum took {elapsed:?}"
      );
    }

    #[test]
    fn reading_a_stored_ndsolve_result_is_cheap() {
      clear_state();
      // The tabulated points sit behind a rule and a curried call, so a
      // copy of the result used to copy every one of them.
      interpret(
        "s = NDSolve[{y'[t] == -y[t] + Sin[50 t], y[0] == 1}, y, {t, 0, 99}]; \
         s2 = s;",
      )
      .unwrap();
      let start = std::time::Instant::now();
      assert_eq!(
        interpret("Do[s2, {2000}]; (y[3.] /. s2) == (y[3.] /. s)").unwrap(),
        "True"
      );
      let elapsed = start.elapsed();
      assert!(
        elapsed.as_secs() < 2,
        "2000 reads of a stored NDSolve result took {elapsed:?}"
      );
    }

    #[test]
    fn replacing_one_entry_of_a_large_matrix_is_cheap() {
      clear_state();
      interpret("g = Table[0, {200}, {200}];").unwrap();
      let start = std::time::Instant::now();
      assert_eq!(
        interpret("Do[ReplacePart[g, 1, {5, 7}], {500}]; Total[ReplacePart[g, 1, {5, 7}], 2]")
          .unwrap(),
        "1"
      );
      let elapsed = start.elapsed();
      assert!(
        elapsed.as_secs() < 2,
        "500 single-entry ReplaceParts of a 200x200 matrix took {elapsed:?}"
      );
    }

    // Each step walks a matrix through nested With scopes, the way a
    // cellular-automaton step function threads its grid; the grid sits in
    // a small state list and was copied in full at every mention.
    #[test]
    fn threading_a_matrix_through_nested_with_is_cheap() {
      clear_state();
      interpret(
        "step[{g_List, {r_, c_}}] := With[{n = Length[g]}, \
           With[{v = g[[r, c]]}, \
             With[{d = If[v == 0, 1, -1]}, \
               {ReplacePart[g, 1 - v, {r, c}], {Mod[r + d, n] + 1, c}}]]];",
      )
      .unwrap();
      let start = std::time::Instant::now();
      assert_eq!(
        interpret(
          "Total[First[Nest[step, {Table[0, {150}, {150}], {1, 1}}, 400]], 2]"
        )
        .unwrap(),
        "74"
      );
      let elapsed = start.elapsed();
      assert!(
        elapsed.as_secs() < 4,
        "400 steps over a 150x150 matrix took {elapsed:?}"
      );
    }

    // `Prepend` builds a tree-backed list, which must stay O(1) to check for
    // symbols when renaming the locals of an inner With.
    #[test]
    fn a_prepended_matrix_through_nested_with_is_cheap() {
      clear_state();
      interpret(
        "m = Prepend[Table[0, {150}, {150}], Table[1, {150}]]; \
         f[h_List] := With[{a = 1}, With[{b = 2}, {Length[h], a, b}]];",
      )
      .unwrap();
      let start = std::time::Instant::now();
      assert_eq!(interpret("Do[f[m], {1000}]; f[m]").unwrap(), "{151, 1, 2}");
      let elapsed = start.elapsed();
      assert!(
        elapsed.as_secs() < 3,
        "1000 nested-With calls on a prepended matrix took {elapsed:?}"
      );
    }

    #[test]
    fn replacing_a_symbol_that_does_not_occur_is_cheap() {
      clear_state();
      interpret("r = Expand[(a + b + c + d)^12];").unwrap();
      let start = std::time::Instant::now();
      assert_eq!(
        interpret("Do[r /. q -> 1, {100}]; (r /. q -> 1) === r").unwrap(),
        "True"
      );
      let elapsed = start.elapsed();
      assert!(
        elapsed.as_secs() < 2,
        "100 replacements of an absent symbol took {elapsed:?}"
      );
    }
  }

  mod machine_real_symbol {
    use super::*;

    #[test]
    fn small_real_keeps_its_value() {
      clear_state();
      assert_eq!(
        interpret("w = 632.8*^-9; {w == 6.328*^-7, Head[w], w*2}").unwrap(),
        "{True, Real, 1.2656*^-6}"
      );
    }

    #[test]
    fn small_real_is_not_reparsed_on_each_read() {
      clear_state();
      interpret("w = 632.8*^-9; h = 2.49*^-3;").unwrap();
      let start = std::time::Instant::now();
      interpret("Do[h/w, {20000}]").unwrap();
      let elapsed = start.elapsed();
      assert!(
        elapsed.as_secs() < 2,
        "20000 reads of a small real took {elapsed:?}"
      );
    }
  }

  /// A plot body is compiled once and reused across its samples, with the
  /// values of its other symbols folded in. The same body plotted again
  /// under other values of those symbols — an enclosing `Table` iterator,
  /// a reassigned parameter — must see the new values, not the ones it was
  /// first compiled with.
  mod compiled_plot_bodies {
    use super::*;

    #[test]
    fn plot_in_a_table_sees_each_iterator_value() {
      clear_state();
      assert_eq!(
        interpret(
          "Table[MinMax[Cases[Plot[Floor[(z - 1)/2], {t, 0, 1}], \
           Line[p_] :> p[[All, 2]], Infinity]], {z, 5}]"
        )
        .unwrap(),
        "{{0., 0.}, {0., 0.}, {1., 1.}, {1., 1.}, {2., 2.}}"
      );
    }

    #[test]
    fn parametric_plot_in_a_table_sees_each_iterator_value() {
      clear_state();
      assert_eq!(
        interpret(
          "Table[MinMax[Cases[ParametricPlot[{t, n + Floor[n/2] + 0 t}, \
           {t, 0, 1}], Line[p_] :> p[[All, 2]], Infinity]], {n, 4}]"
        )
        .unwrap(),
        "{{1., 1.}, {3., 3.}, {4., 4.}, {6., 6.}}"
      );
    }

    #[test]
    fn plot_sees_a_reassigned_parameter() {
      clear_state();
      assert_eq!(
        interpret(
          "ys := MinMax[Cases[Plot[a, {x, 0, 1}], Line[p_] :> p[[All, 2]], \
           Infinity]]; a = 1; first = ys; a = 3; {first, ys}"
        )
        .unwrap(),
        "{{1., 1.}, {3., 3.}}"
      );
    }
  }

  // Wolfram evaluates a result again when a symbol it mentions got a value
  // while its elements were evaluated.
  mod reevaluation_after_assignment {
    use super::*;

    #[test]
    fn list_element_before_its_assignment() {
      clear_state();
      assert_eq!(interpret("Clear[x]; {x, x = 5}").unwrap(), "{5, 5}");
    }

    #[test]
    fn call_argument_before_its_assignment() {
      clear_state();
      assert_eq!(interpret("Clear[x]; f[x, x = 5]").unwrap(), "f[5, 5]");
    }

    #[test]
    fn module_local_read_before_it_is_set() {
      clear_state();
      assert_eq!(
        interpret("Module[{m}, {Det[m], m = {{1, 2}, {3, 4}}}]").unwrap(),
        "{-2, {{1, 2}, {3, 4}}}"
      );
    }

    #[test]
    fn nested_read_before_a_later_assignment() {
      clear_state();
      assert_eq!(
        interpret("Module[{s}, {g[{s}], h[s = 3]}]").unwrap(),
        "{g[{3}], h[3]}"
      );
    }

    #[test]
    fn held_parts_stay_held() {
      clear_state();
      assert_eq!(
        interpret("Clear[x]; {Hold[x], x = 3}").unwrap(),
        "{Hold[x], 3}"
      );
    }
  }

  /// A list literal is only echoed back when it is already written the way
  /// it prints; everything else is parsed and evaluated.
  mod list_literal_echo {
    use super::*;

    #[test]
    fn canonical_lists_print_as_written() {
      assert_eq!(
        interpret("{a, 1, {2, b}, {}}").unwrap(),
        "{a, 1, {2, b}, {}}"
      );
    }

    #[test]
    fn spacing_is_normalized() {
      assert_eq!(interpret("{1,2}").unwrap(), "{1, 2}");
      assert_eq!(interpret("{   }").unwrap(), "{}");
      assert_eq!(interpret("{ a ,b }").unwrap(), "{a, b}");
    }

    #[test]
    fn implicit_products_are_evaluated() {
      assert_eq!(interpret("{2 x}").unwrap(), "{2*x}");
      assert_eq!(interpret("{a b, c}").unwrap(), "{a*b, c}");
      assert_eq!(interpret("{1 2}").unwrap(), "{2}");
      assert_eq!(interpret("{0x}").unwrap(), "{0}");
    }

    #[test]
    fn leading_zeros_and_parentheses_are_dropped() {
      assert_eq!(interpret("{01, 2}").unwrap(), "{1, 2}");
      assert_eq!(interpret("{(x), 1}").unwrap(), "{x, 1}");
    }

    #[test]
    fn nested_symbols_with_values_are_looked_up() {
      clear_state();
      interpret("x = 1").unwrap();
      assert_eq!(interpret("{{x}, y}").unwrap(), "{{1}, y}");
      interpret("y := 5").unwrap();
      assert_eq!(interpret("{{x}, y}").unwrap(), "{{1}, 5}");
      clear_state();
    }
  }

  /// Interpret `code` from a clean state, asserting it took less than
  /// `secs` seconds (each case below was quadratic before).
  fn interpret_within(code: &str, secs: f64) -> String {
    clear_state();
    let start = std::time::Instant::now();
    let result = interpret(code).unwrap();
    let elapsed = start.elapsed().as_secs_f64();
    assert!(elapsed < secs, "{code} took {elapsed} s");
    result
  }

  // A fold hands each value back to its next step; the value is not
  // evaluated element by element again unless a definition changed.
  mod fold_accumulators {
    use super::*;

    #[test]
    fn growing_a_rule_list_is_linear() {
      assert_eq!(
        interpret_within(
          "Length[Fold[Flatten[{#1, {x[#2] -> #2}}] &, {}, Range[2000]]]",
          3.0
        ),
        "2000"
      );
      assert_eq!(
        interpret_within(
          "Length[Last[FoldList[Flatten[{#1, {x[#2] -> #2}}] &, {}, \
           Range[2000]]]]",
          6.0
        ),
        "2000"
      );
    }

    #[test]
    fn a_definition_made_by_a_step_reaches_the_accumulator() {
      clear_state();
      assert_eq!(
        interpret(
          "First[Fold[(If[#2 == 18, x[1] = 7]; Append[#1, x[#2]]) &, {}, \
           Range[20]]]"
        )
        .unwrap(),
        "7"
      );
      clear_state();
      assert_eq!(
        interpret(
          "Take[Last[FoldList[(If[#2 == 18, x[1] = 7]; Append[#1, x[#2]]) &, \
           {}, Range[20]]], 2]"
        )
        .unwrap(),
        "{7, x[2]}"
      );
    }
  }

  // A long list of rules whose left sides are literals (`x[i] -> value`)
  // is looked up by the literal instead of tried rule by rule.
  mod literal_rule_lists {
    use super::*;

    #[test]
    fn many_literal_rules_are_not_tried_one_by_one() {
      assert_eq!(
        interpret_within(
          "Total[Table[g[i], {i, 6000}]] /. Table[g[i] -> i, {i, 6000}]",
          3.0
        ),
        "18003000"
      );
    }

    #[test]
    fn the_first_applicable_rule_still_wins() {
      for (code, expected) in [
        (
          "{g[1], g[2]} /. Join[{g[1] -> 100}, Table[g[i] -> i, {i, 10}]]",
          "{100, 2}",
        ),
        (
          "{g[1], g[2]} /. Join[Table[g[i] -> i, {i, 10}], {g[1] -> 100}]",
          "{1, 2}",
        ),
        (
          "g[3] /. Join[{g[3] :> 0 /; False}, Table[g[i] -> i, {i, 10}]]",
          "3",
        ),
        (
          "{g[1], g[50]} /. Join[{g[x_] :> -x}, Table[g[i] -> i, {i, 10}]]",
          "{-1, -50}",
        ),
        (
          "{g[1], g[50]} /. Join[Table[g[i] -> i, {i, 10}], {g[x_] :> -x}]",
          "{1, -50}",
        ),
      ] {
        clear_state();
        assert_eq!(interpret(code).unwrap(), expected, "{code}");
      }
    }

    #[test]
    fn literals_match_only_themselves() {
      for (code, expected) in [
        ("{g[1.], g[1]} /. Table[g[i] -> i, {i, 10}]", "{g[1.], 1}"),
        (
          "{f[\"a\", h[1]], f[\"a\", h[2]], f[a, h[2]]} /. \
           Table[f[\"a\", h[i]] -> i, {i, 10}]",
          "{1, 2, f[a, h[2]]}",
        ),
        (
          "SetAttributes[o, Orderless]; {o[2, 1], o[1, 3]} /. \
           Table[o[i, 1] -> i, {i, 10}]",
          "{2, 3}",
        ),
      ] {
        clear_state();
        assert_eq!(interpret(code).unwrap(), expected, "{code}");
      }
    }
  }

  // Searching for a literal compares structure instead of running the
  // matcher (or rendering text) for every subexpression.
  mod literal_searches {
    use super::*;

    #[test]
    fn position_of_a_literal_among_many_calls() {
      assert_eq!(
        interpret_within(
          "Table[Position[Array[node, 3000], node[k]], {k, 2990, 3010, 5}]",
          3.0
        ),
        "{{{2990}}, {{2995}}, {{3000}}, {}, {}}"
      );
    }

    #[test]
    fn position_of_a_literal_matches_only_itself() {
      clear_state();
      assert_eq!(
        interpret("Position[{f[1], g[1], f[1][2], {f[1]}, f[1.]}, f[1]]")
          .unwrap(),
        "{{1}, {3, 0}, {4, 1}}"
      );
    }

    #[test]
    fn free_q_of_a_literal_among_many_calls() {
      assert_eq!(
        interpret_within(
          "l = Array[node, 3000]; \
           Table[FreeQ[l, node[k]], {k, 2990, 3010, 5}]",
          3.0
        ),
        "{False, False, False, True, True}"
      );
    }

    #[test]
    fn free_q_of_a_literal_matches_only_itself() {
      for (code, expected) in [
        ("FreeQ[{f[1.]}, f[1]]", "True"),
        ("FreeQ[{f[\"1\"]}, f[1]]", "True"),
        ("FreeQ[{g[f[1]]}, f[1]]", "False"),
        ("FreeQ[h[f[1][2]], f[1]]", "False"),
      ] {
        clear_state();
        assert_eq!(interpret(code).unwrap(), expected, "{code}");
      }
    }
  }
}
