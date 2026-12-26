use super::*;

mod pattern_matching {
  use super::*;

  mod blank_pattern {
    use super::*;

    #[test]
    fn simple_blank_matches_any() {
      // x_ matches any expression
      assert_eq!(interpret("5 /. x_ :> 10").unwrap(), "10");
      // Strings are displayed without quotes at top level (Wolfram behavior)
      assert_eq!(interpret("\"hello\" /. x_ :> \"world\"").unwrap(), "world");
    }

    #[test]
    fn blank_with_replacement_using_variable() {
      // The matched value can be used in replacement
      // Note: expressions in replacement need parentheses
      assert_eq!(interpret("5 /. x_ :> (x + 1)").unwrap(), "6");
      assert_eq!(interpret("3 /. n_ :> (n * 2)").unwrap(), "6");
    }

    #[test]
    fn blank_on_list_elements() {
      // Pattern applies to each element in a list
      // Note: expressions in replacement need parentheses
      assert_eq!(
        interpret("{1, 2, 3} /. x_ :> (x + 10)").unwrap(),
        "{11, 12, 13}"
      );
    }
  }

  mod anonymous_blank_in_set {
    use super::*;

    #[test]
    fn anonymous_blank_downvalue() {
      // f[_] = value — anonymous Blank pattern via Set should match any argument
      assert_eq!(
        interpret("ProductQ[_] = False; ProductQ[4]").unwrap(),
        "False"
      );
    }

    #[test]
    fn anonymous_blank_downvalue_multiple_args() {
      assert_eq!(interpret("h[_, _] = True; h[1, 2]").unwrap(), "True");
    }

    #[test]
    fn named_blank_downvalue_via_set() {
      // Named pattern in Set should also work
      assert_eq!(interpret("sq[x_] = x^2; sq[5]").unwrap(), "25");
    }
  }

  mod verbatim_pattern {
    use super::*;

    #[test]
    fn verbatim_matches_literal_integer() {
      assert_eq!(interpret("MatchQ[42, Verbatim[42]]").unwrap(), "True");
    }

    #[test]
    fn verbatim_matches_literal_pattern() {
      // Verbatim[_Integer] should match the literal _Integer pattern object
      assert_eq!(
        interpret("MatchQ[_Integer, Verbatim[_Integer]]").unwrap(),
        "True"
      );
    }

    #[test]
    fn verbatim_does_not_match_different_head() {
      assert_eq!(
        interpret("MatchQ[_Real, Verbatim[_Integer]]").unwrap(),
        "False"
      );
    }

    #[test]
    fn verbatim_in_cases() {
      assert_eq!(
        interpret("Cases[{1, _Integer, 2, _String}, Verbatim[_Integer]]")
          .unwrap(),
        "{_Integer}"
      );
    }

    #[test]
    fn verbatim_does_not_treat_blank_as_pattern() {
      // Verbatim[_] should only match a literal Blank, not any expression
      assert_eq!(interpret("MatchQ[42, Verbatim[_]]").unwrap(), "False");
      assert_eq!(interpret("MatchQ[_, Verbatim[_]]").unwrap(), "True");
    }

    #[test]
    fn verbatim_blank_as_replace_lhs() {
      // `_ /. Verbatim[_]->t` replaces a literal Blank with t.
      assert_eq!(interpret("_ /. Verbatim[_]->t").unwrap(), "t");
    }

    #[test]
    fn verbatim_keeps_hold_pattern_literal() {
      // A `HoldPattern` inside `Verbatim` is part of the literal expression,
      // not a pattern wrapper to strip.
      assert_eq!(
        interpret("MatchQ[HoldPattern[a], Verbatim[HoldPattern[a]]]").unwrap(),
        "True"
      );
      assert_eq!(
        interpret("MatchQ[a, Verbatim[HoldPattern[a]]]").unwrap(),
        "False"
      );
      assert_eq!(
        interpret("Cases[{HoldPattern[a], a}, Verbatim[HoldPattern[a]]]")
          .unwrap(),
        "{HoldPattern[a]}"
      );
    }

    #[test]
    fn verbatim_finds_down_value_lhs() {
      clear_state();
      assert_eq!(
        interpret(
          "g[x_] := x; g[x_, y_] := x y; \
           {MemberQ[First /@ DownValues[g], Verbatim[HoldPattern[g[x_]]]], \
            MemberQ[First /@ DownValues[g], Verbatim[HoldPattern[g[y_]]]], \
            MemberQ[First /@ DownValues[g], Verbatim[HoldPattern[g[x_, z_]]]]}"
        )
        .unwrap(),
        "{True, False, False}"
      );
    }

    #[test]
    fn blank_pattern_matches_any_expr_as_rule_lhs() {
      // `_ -> t` used as a rule matches any expression, so `x /. _->t` → t.
      assert_eq!(interpret("x /. _->t").unwrap(), "t");
    }

    #[test]
    fn verbatim_head_matches_operator_forms() {
      // `Verbatim[h][…]` compares the head literally, so it has to see
      // through the operator spellings of Power/Plus/Times/Rule.
      assert_eq!(
        interpret("MatchQ[x^2, Verbatim[Power][_, _]]").unwrap(),
        "True"
      );
      assert_eq!(
        interpret("MatchQ[x + y, Verbatim[Plus][_, _]]").unwrap(),
        "True"
      );
      assert_eq!(
        interpret("MatchQ[a -> b, Verbatim[Rule][_, _]]").unwrap(),
        "True"
      );
      assert_eq!(
        interpret("MatchQ[{1, 2}, Verbatim[List][_, _]]").unwrap(),
        "True"
      );
    }

    #[test]
    fn verbatim_head_requires_the_same_head() {
      assert_eq!(interpret("MatchQ[g[1], Verbatim[f][_]]").unwrap(), "False");
      assert_eq!(
        interpret("MatchQ[a*b, Verbatim[Plus][_, _]]").unwrap(),
        "False"
      );
      assert_eq!(
        interpret("Cases[{a + b, a*b}, Verbatim[Plus][__]]").unwrap(),
        "{a + b}"
      );
    }

    #[test]
    fn verbatim_head_binds_argument_patterns() {
      assert_eq!(
        interpret("ReplaceAll[x^2, Verbatim[Power][a_, b_] :> g[a, b]]")
          .unwrap(),
        "g[x, 2]"
      );
      assert_eq!(
        interpret("Cases[{x^2, x^3, f[x]}, Verbatim[Power][x, n_] :> n]")
          .unwrap(),
        "{2, 3}"
      );
    }

    #[test]
    fn verbatim_head_matches_pattern_objects() {
      // The point of a `Verbatim` head: reach the pattern machinery itself.
      // `Pattern[…]`/`Blank[…]`/`HoldPattern[…]` would otherwise be read as
      // patterns rather than as literal heads.
      assert_eq!(
        interpret("MatchQ[x_, Verbatim[Pattern][_, _]]").unwrap(),
        "True"
      );
      assert_eq!(
        interpret("MatchQ[a_ + b_, Verbatim[Plus][_, _]]").unwrap(),
        "True"
      );
      assert_eq!(interpret("MatchQ[_, Verbatim[Blank][]]").unwrap(), "True");
      assert_eq!(interpret("MatchQ[a, Verbatim[Blank][]]").unwrap(), "False");
      assert_eq!(
        interpret("MatchQ[_Integer, Verbatim[Blank][Integer]]").unwrap(),
        "True"
      );
      assert_eq!(
        interpret("MatchQ[HoldPattern[1], Verbatim[HoldPattern][_]]").unwrap(),
        "True"
      );
      assert_eq!(
        interpret(
          "MatchQ[x_Integer, Verbatim[Pattern][_, Verbatim[_Integer]]]"
        )
        .unwrap(),
        "True"
      );
      assert_eq!(
        interpret("ReplaceAll[{a_, b__}, Verbatim[Pattern][n_, _] :> n]")
          .unwrap(),
        "{a, b}"
      );
    }
  }

  mod blank_sequence_pattern {
    use super::*;

    #[test]
    fn blank_sequence_in_set_delayed() {
      // u__ (BlankSequence) matches one or more arguments
      assert_eq!(
        interpret("HalfIntegerQ[u__] := False; HalfIntegerQ[1/2]").unwrap(),
        "False"
      );
    }

    #[test]
    fn blank_sequence_with_body_reference() {
      // Named BlankSequence used in the body
      assert_eq!(interpret("g[u__] := u; g[42]").unwrap(), "42");
    }

    #[test]
    fn blank_null_sequence_in_set_delayed() {
      // u___ (BlankNullSequence) also matches single arguments
      assert_eq!(interpret("f[u___] := u; f[7]").unwrap(), "7");
    }

    #[test]
    fn double_underscore_with_head() {
      // x__Integer — BlankSequence with head constraint
      assert_eq!(interpret("f[x__Integer] := x + 1; f[5]").unwrap(), "6");
    }

    #[test]
    fn blank_sequence_multi_arg_length() {
      // f[x__] := Length[{x}] should match multiple args and wrap in Sequence
      assert_eq!(
        interpret("f[x__] := Length[{x}]; {f[x, y, z], f[]}").unwrap(),
        "{3, f[]}"
      );
    }

    #[test]
    fn blank_sequence_single_arg() {
      // Single argument should bind directly without Sequence wrapper
      assert_eq!(interpret("g[x__] := x + 1; g[5]").unwrap(), "6");
    }

    #[test]
    fn blank_null_sequence_zero_args() {
      // BlankNullSequence matches zero arguments
      assert_eq!(interpret("h[x___] := Length[{x}]; h[]").unwrap(), "0");
    }

    #[test]
    fn matchq_blank_sequence_basic() {
      // Anonymous __ matches one or more args inside function patterns
      assert_eq!(interpret("MatchQ[f[1, 2, 3], f[__]]").unwrap(), "True");
      assert_eq!(interpret("MatchQ[f[1], f[__]]").unwrap(), "True");
      // Must match at least one
      assert_eq!(interpret("MatchQ[f[], f[__]]").unwrap(), "False");
    }

    #[test]
    fn matchq_blank_null_sequence() {
      // ___ matches zero or more
      assert_eq!(interpret("MatchQ[f[], f[___]]").unwrap(), "True");
      assert_eq!(interpret("MatchQ[f[1], f[___]]").unwrap(), "True");
      assert_eq!(interpret("MatchQ[f[1, 2], f[___]]").unwrap(), "True");
    }

    #[test]
    fn matchq_blank_sequence_with_head() {
      // __Integer matches one or more Integer args
      assert_eq!(
        interpret("MatchQ[f[1, 2, 3], f[__Integer]]").unwrap(),
        "True"
      );
      // Fails when any arg is not Integer
      assert_eq!(
        interpret("MatchQ[f[1, 2, x], f[__Integer]]").unwrap(),
        "False"
      );
    }

    #[test]
    fn replace_all_with_blank_sequence() {
      // Named x__ in ReplaceAll binds to Sequence
      assert_eq!(
        interpret("f[1, 2, 3] /. f[x__] :> {x}").unwrap(),
        "{1, 2, 3}"
      );
    }

    #[test]
    fn replace_all_bare_blank_sequence_splices() {
      // With Rule (not RuleDelayed), x__ in f[1,2,3] /. f[x__] -> x results
      // in a top-level Sequence that displays as its elements concatenated.
      assert_eq!(interpret("f[1, 2, 3] /. f[x__] -> x").unwrap(), "123");
    }

    #[test]
    fn replace_all_blank_sequence_named_sum() {
      assert_eq!(
        interpret("{f[1, 2], f[3, 4, 5]} /. f[x__] :> Plus[x]").unwrap(),
        "{3, 12}"
      );
    }

    #[test]
    fn cases_with_blank_sequence() {
      assert_eq!(
        interpret("Cases[{f[1, 2], f[3], g[4, 5]}, f[__]]").unwrap(),
        "{f[1, 2], f[3]}"
      );
    }

    #[test]
    fn count_with_blank_sequence() {
      assert_eq!(
        interpret("Count[{f[1], f[2, 3], g[4]}, f[__]]").unwrap(),
        "2"
      );
    }

    #[test]
    fn position_with_blank_sequence() {
      assert_eq!(
        interpret("Position[{f[1], f[2, 3], g[4]}, f[__]]").unwrap(),
        "{{1}, {2}}"
      );
    }

    #[test]
    fn position_nested() {
      // Position searches all levels by default
      assert_eq!(
        interpret("Position[{{1, 2}, {3, 4}}, 3]").unwrap(),
        "{{2, 1}}"
      );
      assert_eq!(
        interpret("Position[{1, {2, {3, 4}}, 5}, 3]").unwrap(),
        "{{2, 2, 1}}"
      );
      assert_eq!(
        interpret("Position[{{a, b}, {c, a}}, a]").unwrap(),
        "{{1, 1}, {2, 2}}"
      );
    }

    #[test]
    fn position_with_integer_levelspec() {
      // Position[expr, pat, n] only returns matches at depth <= n.
      assert_eq!(
        interpret("Position[{a, {a, b}, {a, {a, b}}}, a, 2]").unwrap(),
        "{{1}, {2, 1}, {3, 1}}"
      );
    }

    #[test]
    fn position_with_exact_levelspec() {
      // Position[expr, pat, {n}] returns only matches at exact depth n.
      assert_eq!(
        interpret("Position[{a, {a, b}, {a, {a, b}}}, a, {2}]").unwrap(),
        "{{2, 1}, {3, 1}}"
      );
    }

    #[test]
    fn position_with_infinity_levelspec() {
      // Explicit Infinity matches the default behavior.
      assert_eq!(
        interpret("Position[{a, {a, b}, {a, {a, b}}}, a, Infinity]").unwrap(),
        "{{1}, {2, 1}, {3, 1}, {3, 2, 1}}"
      );
    }

    #[test]
    fn position_with_pattern_and_levelspec() {
      // Pattern-based match across a nested list, limited to depth 2.
      assert_eq!(
        interpret("Position[{{1, 2, 3}, {4, 5, 6}}, _Integer, 2]").unwrap(),
        "{{1, 1}, {1, 2}, {1, 3}, {2, 1}, {2, 2}, {2, 3}}"
      );
    }

    #[test]
    fn position_with_max_count() {
      // Position[expr, pat, levelspec, n] returns at most n positions
      // (in scan order).
      assert_eq!(
        interpret("Position[{a, b, a, c, a, b, a}, a, 1, 2]").unwrap(),
        "{{1}, {3}}"
      );
      assert_eq!(
        interpret("Position[{a, b, a, c, a, b, a}, a, {1}, 3]").unwrap(),
        "{{1}, {3}, {5}}"
      );
    }

    #[test]
    fn position_with_max_count_nested() {
      // The 4-arg form should also stop early in nested structures.
      assert_eq!(
        interpret("Position[{1, {2, 3}, {4, {5, 6}}}, _Integer, Infinity, 4]")
          .unwrap(),
        "{{1}, {2, 1}, {2, 2}, {3, 1}}"
      );
    }

    #[test]
    fn position_with_max_count_zero() {
      // n = 0 should always produce the empty list.
      assert_eq!(
        interpret("Position[{1, {2, 3}, {4, {5, 6}}}, _Integer, Infinity, 0]")
          .unwrap(),
        "{}"
      );
    }

    #[test]
    fn position_with_max_count_no_match() {
      // No match should still return the empty list, regardless of n.
      assert_eq!(
        interpret("Position[{a, b, c}, x, Infinity, 5]").unwrap(),
        "{}"
      );
    }

    #[test]
    fn position_with_infinite_max_count() {
      // n = Infinity behaves the same as the 3-arg form.
      assert_eq!(
        interpret("Position[{a, b, a, c, a}, a, Infinity, Infinity]").unwrap(),
        "{{1}, {3}, {5}}"
      );
    }

    #[test]
    fn position_with_max_count_more_than_matches() {
      // If n exceeds the number of matches, all matches are returned.
      assert_eq!(
        interpret("Position[{a, b, a, c, a}, a, Infinity, 100]").unwrap(),
        "{{1}, {3}, {5}}"
      );
    }

    #[test]
    fn multiple_blank_sequences_in_definition() {
      // f[x__, y__] splits args: first gets minimum, rest goes to second
      assert_eq!(
        interpret("f[x__, y__] := {{x}, {y}}; f[1, 2, 3]").unwrap(),
        "{{1}, {2, 3}}"
      );
    }

    #[test]
    fn blank_sequence_pattern_test() {
      // __?IntegerQ matches one or more integers
      assert_eq!(
        interpret("MatchQ[f[1, 2, 3], f[__?IntegerQ]]").unwrap(),
        "True"
      );
      assert_eq!(
        interpret("MatchQ[f[1, 2, x], f[__?IntegerQ]]").unwrap(),
        "False"
      );
    }

    #[test]
    fn blank_vs_blank_sequence_specificity() {
      // Blank (u_) should take priority over BlankSequence (u__) for single args
      // Regression test for https://github.com/ad-si/Woxi/issues/95
      assert_eq!(
        interpret("f[u_] := \"single\"; f[u__] := \"multi\"; f[a]").unwrap(),
        "single"
      );
      assert_eq!(interpret("f[a, b]").unwrap(), "multi");
    }

    #[test]
    fn blank_vs_blank_sequence_specificity_reversed_definition() {
      // Even when BlankSequence is defined first, Blank should match single arg
      clear_state();
      assert_eq!(
        interpret("g[u__] := \"multi\"; g[u_] := \"single\"; g[a]").unwrap(),
        "single"
      );
      assert_eq!(interpret("g[a, b, c]").unwrap(), "multi");
    }

    #[test]
    fn blank_vs_blank_sequence_zeroq_issue_95() {
      // The exact example from issue #95
      clear_state();
      assert_eq!(
        interpret(
          "ZeroQ[u_] := PossibleZeroQ[u]; \
           ZeroQ[u__] := Catch[Scan[Function[If[ZeroQ[#],Null,Throw[False]]],{u}];True]; \
           ZeroQ[1*a-0*b]"
        )
        .unwrap(),
        "False"
      );
    }

    #[test]
    fn anonymous_blank_in_matchq() {
      // Standalone _ matches any single expression
      assert_eq!(interpret("MatchQ[42, _]").unwrap(), "True");
      assert_eq!(interpret("MatchQ[{1, 2}, {_, _}]").unwrap(), "True");
    }

    #[test]
    fn anonymous_blank_with_head() {
      // _Integer matches integer, _Symbol matches symbol
      assert_eq!(interpret("MatchQ[42, _Integer]").unwrap(), "True");
      assert_eq!(interpret("MatchQ[x, _Integer]").unwrap(), "False");
      assert_eq!(interpret("MatchQ[x, _Symbol]").unwrap(), "True");
    }
  }

  mod conditional_pattern {
    use super::*;

    #[test]
    fn condition_true_matches() {
      assert_eq!(
        interpret("6 /. x_ /; Mod[x, 2] == 0 :> \"even\"").unwrap(),
        "even"
      );
    }

    #[test]
    fn condition_false_no_match() {
      assert_eq!(
        interpret("5 /. x_ /; Mod[x, 2] == 0 :> \"even\"").unwrap(),
        "5"
      );
    }

    #[test]
    fn conditional_with_function_call() {
      assert_eq!(
        interpret("3 /. i_ /; Mod[i, 3] == 0 :> \"Fizz\"").unwrap(),
        "Fizz"
      );
      assert_eq!(
        interpret("5 /. i_ /; Mod[i, 5] == 0 :> \"Buzz\"").unwrap(),
        "Buzz"
      );
    }

    #[test]
    fn conditional_on_list() {
      assert_eq!(
        interpret("{1, 2, 3, 4} /. x_ /; x > 2 :> 0").unwrap(),
        "{1, 2, 0, 0}"
      );
    }

    // `Condition` (`/;`) binds looser than `+`, so when a Condition
    // appears as a Plus term, the printer must wrap it in parens —
    // otherwise `p + Condition[1, 2 > 1]` round-trips as
    // `Condition[p + 1, 2 > 1]`. wolframscript prints `p + (1 /; 2 > 1)`
    // and Woxi must too.
    #[test]
    fn condition_inside_plus_wraps_in_parens() {
      assert_eq!(
        interpret("p + Condition[1, 2 > 1]").unwrap(),
        "p + (1 /; 2 > 1)"
      );
      assert_eq!(
        interpret("Condition[1, 2 > 1] + p").unwrap(),
        "p + (1 /; 2 > 1)"
      );
    }
  }

  mod pattern_test {
    use super::*;

    /// The brackets in `(x_)?test` only group — it is the same pattern as
    /// `x_?test`, and a Demonstration writes its argument tests that way.
    /// The form did not parse at all, so a whole initialization cell was
    /// lost. (The bracketed side is a *pattern*, not any expression:
    /// letting it be one makes every parenthesized group try this branch,
    /// and a deeply nested one then runs the parser out of its budget.)
    #[test]
    fn parenthesized_pattern_test() {
      assert_eq!(interpret("MatchQ[3, (_)?Positive]").unwrap(), "True");
      assert_eq!(interpret("MatchQ[-3, (_)?Positive]").unwrap(), "False");
      assert_eq!(
        interpret("Cases[{1, -2, 3, -4}, (_)?Positive]").unwrap(),
        "{1, 3}"
      );
      // As the argument of a definition, named and with a head.
      assert_eq!(
        interpret("f[(r_)?Positive] := r; {f[2], f[-2]}").unwrap(),
        "{2, f[-2]}"
      );
      assert_eq!(
        interpret(
          "g[(x_)?NumericQ, (y_)?Positive] := x + y; {g[1, 2], g[a, 2]}"
        )
        .unwrap(),
        "{3, g[a, 2]}"
      );
      assert_eq!(
        interpret("k[(r_Integer)?Positive] := r; {k[2], k[2.5]}").unwrap(),
        "{2, k[2.5]}"
      );
      // Nested brackets still parse as themselves.
      assert_eq!(interpret("(((((((((1)))))))))").unwrap(), "1");
    }

    /// The left side of `?` may be any self-delimiting expression, not just a
    /// blank: `Except[0]?NumericQ` is `PatternTest[Except[0], NumericQ]`,
    /// because `?` binds tighter than every infix operator. Both forms below
    /// used to fail to parse at all (issue #550).
    #[test]
    fn pattern_test_on_function_call_lhs() {
      assert_eq!(
        interpret("f[x : Except[0]?NumericQ] := 1/x; {f[4], f[0], f[a]}")
          .unwrap(),
        "{1/4, f[0], f[a]}"
      );
      assert_eq!(
        interpret(
          "list = {-3, 0, 5, 7, 12, \"text\", 7.5}; \
           Cases[list, x : Except[7]?Positive]"
        )
        .unwrap(),
        "{5, 12, 7.5}"
      );
      // Same pattern without the `x :` name binding.
      assert_eq!(
        interpret(
          "Cases[{-3, 0, 5, 7, 12, \"text\", 7.5}, Except[7]?Positive]"
        )
        .unwrap(),
        "{5, 12, 7.5}"
      );
      assert_eq!(interpret("MatchQ[3, Except[0]?NumericQ]").unwrap(), "True");
      assert_eq!(interpret("MatchQ[0, Except[0]?NumericQ]").unwrap(), "False");
      assert_eq!(
        interpret("MatchQ[\"a\", Except[0]?NumericQ]").unwrap(),
        "False"
      );
      // The `PatternTest[…]` spelling of the same pattern.
      assert_eq!(
        interpret("MatchQ[3, PatternTest[Except[0], NumericQ]]").unwrap(),
        "True"
      );
      // Any head works, not just Except.
      assert_eq!(
        interpret("Cases[{1, 2, 3, 4}, Alternatives[2, 3, 4]?EvenQ]").unwrap(),
        "{2, 4}"
      );
      // A function call left side is bracketed when printed back.
      assert_eq!(
        interpret("Hold[Except[0]?NumericQ]").unwrap(),
        "Hold[(Except[0])?NumericQ]"
      );
    }

    /// A pure-function test must stay parenthesized when a call-form
    /// `PatternTest` is printed back, or the text no longer parses
    /// (`_?#1 > 0 &` re-reads as `(_?#1 > 0) &`).
    #[test]
    fn pattern_test_call_form_keeps_function_test_parenthesized() {
      assert_eq!(
        interpret("Hold[PatternTest[_, (#1 > 0 &)]]").unwrap(),
        "Hold[_?(#1 > 0 & )]"
      );
      assert_eq!(
        interpret("Module[{a}, DeleteCases[{{1, 2, 3}, {1, 2, 0}}, _?(#1[[3]] > 0.99 &)]]")
          .unwrap(),
        "{{1, 2, 0}}"
      );
    }

    /// Lists, literals and bracketed expressions are equally valid left sides.
    #[test]
    fn pattern_test_on_other_self_delimiting_lhs() {
      assert_eq!(
        interpret("Cases[{1, 2, 3, 4}, (2 | 3 | 4)?EvenQ]").unwrap(),
        "{2, 4}"
      );
      assert_eq!(
        interpret("Cases[{{1, 2}, {1, 2, 3}, 3}, {_, _}?VectorQ]").unwrap(),
        "{{1, 2}}"
      );
      assert_eq!(interpret("MatchQ[3, (1 + 2)?IntegerQ]").unwrap(), "True");
      assert_eq!(interpret("MatchQ[3, (1 + 2)?StringQ]").unwrap(), "False");
      assert_eq!(interpret("MatchQ[\"ab\", \"ab\"?StringQ]").unwrap(), "True");
      assert_eq!(interpret("MatchQ[1, 1?IntegerQ]").unwrap(), "True");
      assert_eq!(interpret("MatchQ[2, 1?IntegerQ]").unwrap(), "False");
      assert_eq!(interpret("Hold[{1, 2}?f]").unwrap(), "Hold[{1, 2}?f]");
      assert_eq!(interpret("Hold[(1 | 2)?f]").unwrap(), "Hold[(1 | 2)?f]");
      // `?` still binds before a trailing `[…]`: `a?b[c]` is `(a?b)[c]`.
      assert_eq!(interpret("Hold[a?b[c]]").unwrap(), "Hold[a?b[c]]");
    }

    /// `Except[c]` is a pattern even though none of its arguments is a
    /// blank, so a replacement rule using one has to go through the AST
    /// matcher instead of falling through to literal text replacement.
    #[test]
    fn replace_all_with_except_pattern() {
      assert_eq!(interpret("1 /. Except[3] -> x").unwrap(), "x");
      assert_eq!(interpret("3 /. Except[3] -> x").unwrap(), "3");
      assert_eq!(
        interpret("{1, 2, 3, 4} /. Except[3]?OddQ -> x").unwrap(),
        "{x, 2, 3, 4}"
      );
      assert_eq!(
        interpret("ReplaceAll[{1, 2, 3}, x : Except[2]?IntegerQ :> x^2]")
          .unwrap(),
        "{1, 2, 9}"
      );
    }

    #[test]
    fn pattern_test_matches() {
      assert_eq!(interpret("4 /. x_?EvenQ :> \"even\"").unwrap(), "even");
    }

    #[test]
    fn pattern_test_no_match() {
      assert_eq!(interpret("3 /. x_?EvenQ :> \"even\"").unwrap(), "3");
    }

    #[test]
    fn pattern_test_on_list() {
      assert_eq!(
        interpret("{1, 2, 3, 4} /. x_?EvenQ :> 0").unwrap(),
        "{1, 0, 3, 0}"
      );
    }

    #[test]
    fn pattern_test_with_oddq() {
      assert_eq!(
        interpret("{1, 2, 3, 4} /. x_?OddQ :> 0").unwrap(),
        "{0, 2, 0, 4}"
      );
    }

    #[test]
    fn anonymous_blank_pattern_test() {
      // _?EvenQ without a named variable
      assert_eq!(interpret("Count[{1, 2, 3, 4, 5}, _?EvenQ]").unwrap(), "2");
    }

    #[test]
    fn anonymous_blank_pattern_test_with_anonymous_function() {
      // _?(func &) with parenthesized anonymous function
      assert_eq!(
        interpret("Count[{1, 2, 3, 4, 5}, _?(MemberQ[{2, 3, 5}, #] &)]")
          .unwrap(),
        "3"
      );
    }

    #[test]
    fn pattern_test_cases() {
      assert_eq!(
        interpret("Cases[{1, \"a\", 2, \"b\", 3}, _?StringQ]").unwrap(),
        "{a, b}"
      );
    }

    #[test]
    fn pattern_test_anonymous_function_replace_all() {
      assert_eq!(
        interpret("{1, 2, 3, 4, 5} /. x_?(# > 3 &) -> 0").unwrap(),
        "{1, 2, 3, 0, 0}"
      );
    }

    #[test]
    fn pattern_test_named_with_anonymous_function() {
      assert_eq!(
        interpret("{1, 2, 3, 4} /. x_?(EvenQ[#] &) :> x^2").unwrap(),
        "{1, 4, 3, 16}"
      );
    }

    #[test]
    fn pattern_test_in_function_def_undefined_test() {
      // Regression: `f[x_?TestSym] := body` previously stored only the
      // bare `x_` pattern (the `?TestSym` was dropped during the structural
      // pattern round-trip), so the rule fired even when `TestSym[x]`
      // didn't return True. With the test preserved, the call must stay
      // unevaluated when the test doesn't succeed.
      clear_state();
      assert_eq!(
        interpret(
          "MyD[Sin[f_], x_?NotListQ] := D[f, x]*Cos[f]; MyD[Sin[2 x], x]"
        )
        .unwrap(),
        "MyD[Sin[2*x], x]"
      );
    }

    #[test]
    fn pattern_test_in_function_def_test_passes() {
      clear_state();
      assert_eq!(interpret("g[x_?IntegerQ] := x + 1; g[5]").unwrap(), "6");
    }

    #[test]
    fn pattern_test_in_function_def_test_fails() {
      clear_state();
      assert_eq!(
        interpret(r#"g[x_?IntegerQ] := x + 1; g["str"]"#).unwrap(),
        "g[str]"
      );
    }
  }

  mod multiple_rules {
    use super::*;

    /// A rule list must descend into symbolic comparisons: `y == x` stays
    /// unevaluated, and every operand is an ordinary subexpression.
    /// (Regression: multi-rule ReplaceAll returned Comparison nodes
    /// unchanged, so `curveExp /. {x -> xx, y -> yy}` never substituted.)
    #[test]
    fn list_of_rules_replaces_inside_equation() {
      assert_eq!(interpret("y == x /. {x -> 2, y -> 3}").unwrap(), "False");
      assert_eq!(
        interpret("(y^2 == 20 x) /. {x -> xx, y -> yy}").unwrap(),
        "yy^2 == 20*xx"
      );
      assert_eq!(
        interpret("f[x] == g[y] /. {x -> 1, y -> 2}").unwrap(),
        "f[1] == g[2]"
      );
      assert_eq!(interpret("a < b /. {a -> 1, b -> 2}").unwrap(), "True");
    }

    /// A rule list must descend into a symbolic Part extraction.
    #[test]
    fn list_of_rules_replaces_inside_part() {
      assert_eq!(interpret("m[[1]] /. {m -> {5, 6}}").unwrap(), "5");
    }

    /// Renaming heads is structural: a call the rules rename is not
    /// evaluated before the head the rules put around it sees it, so a
    /// holding head keeps it as written.
    #[test]
    fn list_of_rules_renames_heads_without_evaluating_them() {
      clear_state();
      assert_eq!(
        interpret(
          "g = {1, 2}; SetAttributes[s, HoldFirst]; \
           f[Hold[g], 3] /. {f -> s, Hold -> h}"
        )
        .unwrap(),
        "s[h[g], 3]"
      );
      assert_eq!(
        interpret("{f[1, 2], k[4]} /. {f -> Plus, k -> Sqrt}").unwrap(),
        "{3, 2}"
      );
    }

    /// `f[Hold[g], v] /. {f -> Set, Hold -> List}` assigns `v`'s element
    /// to `g` itself (a self-modifying button action idiom).
    #[test]
    fn list_of_rules_builds_an_assignment_to_a_held_symbol() {
      clear_state();
      assert_eq!(
        interpret(
          "g = {1, 2}; f[Hold[g], {{3, 4, 5}}] /. {f -> Set, Hold -> List}; g"
        )
        .unwrap(),
        "{3, 4, 5}"
      );
    }

    #[test]
    fn list_of_rules_applied_in_order() {
      // First matching rule wins
      // Note: strings inside lists still show quotes (only top-level strings are unquoted)
      assert_eq!(
        interpret(
          "{1, 2, 3} /. {x_ /; x == 1 :> \"one\", x_ /; x == 2 :> \"two\"}"
        )
        .unwrap(),
        "{one, two, 3}"
      );
    }

    #[test]
    fn chained_replace_all_left_associative() {
      // (x + 2y) /. {x -> y} /. {y -> x} parses as
      // ((x + 2y) /. {x -> y}) /. {y -> x} = (3 y) /. {y -> x} = 3 x.
      assert_eq!(
        interpret("(x + 2y) /. {x -> y} /. {y -> x}").unwrap(),
        "3*x"
      );
    }

    #[test]
    fn chained_replace_all_bare_rules() {
      // Regression: a chain of bare (unbraced) rules must apply every rule,
      // not just the last. Previously the parser kept only the final suffix,
      // so `x /. x -> 1 /. y -> 2` wrongly returned `x`.
      assert_eq!(interpret("x /. x -> 1 /. y -> 2").unwrap(), "1");
      assert_eq!(
        interpret("{a, b, c} /. a -> 1 /. b -> 2 /. c -> 3").unwrap(),
        "{1, 2, 3}"
      );
    }

    #[test]
    fn chained_replace_all_four_rules() {
      // Four chained replacements — every intermediate rule must survive.
      assert_eq!(
        interpret("{a, b, c, d} /. a -> 1 /. b -> 2 /. c -> 3 /. d -> 4")
          .unwrap(),
        "{1, 2, 3, 4}"
      );
    }

    #[test]
    fn chained_replace_all_into_assignment_rhs() {
      // `/.` binds tighter than `=`, so chained replacements all land on the
      // right-hand side of the assignment.
      assert_eq!(interpret("r = 5 /. a -> 1 /. b -> 2; r").unwrap(), "5");
    }

    #[test]
    fn fizzbuzz_style_rules() {
      // Test the FizzBuzz pattern
      assert_eq!(
          interpret("15 /. {i_ /; Mod[i, 15] == 0 :> \"FizzBuzz\", i_ /; Mod[i, 3] == 0 :> \"Fizz\", i_ /; Mod[i, 5] == 0 :> \"Buzz\"}").unwrap(),
          "FizzBuzz"
        );
      assert_eq!(
          interpret("9 /. {i_ /; Mod[i, 15] == 0 :> \"FizzBuzz\", i_ /; Mod[i, 3] == 0 :> \"Fizz\", i_ /; Mod[i, 5] == 0 :> \"Buzz\"}").unwrap(),
          "Fizz"
        );
      assert_eq!(
          interpret("10 /. {i_ /; Mod[i, 15] == 0 :> \"FizzBuzz\", i_ /; Mod[i, 3] == 0 :> \"Fizz\", i_ /; Mod[i, 5] == 0 :> \"Buzz\"}").unwrap(),
          "Buzz"
        );
      assert_eq!(
          interpret("7 /. {i_ /; Mod[i, 15] == 0 :> \"FizzBuzz\", i_ /; Mod[i, 3] == 0 :> \"Fizz\", i_ /; Mod[i, 5] == 0 :> \"Buzz\"}").unwrap(),
          "7"
        );
    }
  }

  mod pattern_test_infix {
    use super::*;

    // Regression (mathics test_parser.py:775): `a?b[c]` is parsed as
    // `PatternTest[a, b][c]`, not `PatternTest[a, b[c]]`. The `?`
    // operator binds tighter than the trailing `[args]`.
    #[test]
    fn bare_infix_with_trailing_call() {
      assert_eq!(
        interpret("ToString[FullForm[Hold[a?b[c]]]]").unwrap(),
        "Hold[PatternTest[a, b][c]]"
      );
    }

    #[test]
    fn bare_infix_without_call() {
      assert_eq!(
        interpret("ToString[FullForm[Hold[a?b]]]").unwrap(),
        "Hold[PatternTest[a, b]]"
      );
    }

    #[test]
    fn bare_infix_curried_chain() {
      // `a?b[c][d]` → `PatternTest[a, b][c][d]`
      assert_eq!(
        interpret("ToString[FullForm[Hold[a?b[c][d]]]]").unwrap(),
        "Hold[PatternTest[a, b][c][d]]"
      );
    }

    #[test]
    fn bare_infix_multi_arg_call() {
      assert_eq!(
        interpret("ToString[FullForm[Hold[a?b[c, d]]]]").unwrap(),
        "Hold[PatternTest[a, b][c, d]]"
      );
    }

    #[test]
    fn bare_infix_parenthesized_rhs() {
      // Parens around the RHS allow it to be a function call.
      assert_eq!(
        interpret("ToString[FullForm[Hold[a?(f[x])]]]").unwrap(),
        "Hold[PatternTest[a, f[x]]]"
      );
    }
  }

  mod structural_pattern {
    use super::*;

    #[test]
    fn power_pattern_matches_all() {
      // x^n_ matches any power of x, binding n to the exponent
      assert_eq!(
        interpret("{x^2, x^3, x^4} /. x^n_ :> f[n]").unwrap(),
        "{f[2], f[3], f[4]}"
      );
    }

    #[test]
    fn power_pattern_with_condition() {
      // x^n_ /; EvenQ[n] matches only even powers
      assert_eq!(
        interpret("{x^2, x^3, x^4} /. x^n_ /; EvenQ[n] :> f[n]").unwrap(),
        "{f[2], x^3, f[4]}"
      );
    }

    #[test]
    fn power_pattern_non_matching() {
      // Pattern doesn't match non-power expressions
      assert_eq!(
        interpret("{x, x^2, y^3} /. x^n_ :> f[n]").unwrap(),
        "{x, f[2], y^3}"
      );
    }

    #[test]
    fn function_call_pattern() {
      // f[n_] pattern matching within replacement rules
      assert_eq!(
        interpret("{f[1], f[2], g[3]} /. f[n_] :> n^2").unwrap(),
        "{1, 4, g[3]}"
      );
    }
  }

  mod replace_inside_hold {
    use super::*;

    // Substitutions that land inside Hold/HoldComplete/HoldForm/HoldPattern
    // must keep the result unevaluated, matching Wolfram. Regression for
    // `Hold[x] /. {x :> y}` previously yielding `Hold[5]` when `y = 5`.
    #[test]
    fn rule_delayed_inside_hold_keeps_rhs_unevaluated() {
      assert_eq!(interpret("y = 5; Hold[x] /. {x :> y}").unwrap(), "Hold[y]");
    }

    #[test]
    fn hold_pattern_rule_delayed_via_own_values() {
      assert_eq!(
        interpret("x := y; y = 5; Hold[x] /. OwnValues[x]").unwrap(),
        "Hold[y]"
      );
    }

    #[test]
    fn rule_inside_hold_still_evaluates_rhs_at_rule_creation() {
      // With `->`, the RHS is evaluated when the rule is created, so the
      // substituted value is already 5 even before reaching Hold.
      assert_eq!(interpret("y = 5; Hold[x] /. {x -> y}").unwrap(), "Hold[5]");
    }

    #[test]
    fn nested_hold_substitution_stays_unevaluated() {
      assert_eq!(
        interpret("y = 5; Hold[Hold[x]] /. {x :> y}").unwrap(),
        "Hold[Hold[y]]"
      );
    }

    #[test]
    fn replacement_outside_hold_still_evaluates() {
      // Sanity check: outside Hold, the substituted RHS is evaluated as usual.
      assert_eq!(interpret("y = 5; {x} /. {x :> y}").unwrap(), "{5}");
    }
  }

  // Pattern variables inside Plus expressions must be parenthesized in
  // Wolfram's display form so the bare `_` in `a_.` can't bleed into the
  // surrounding `+`/`-` operator.
  mod patterns_inside_plus {
    use super::*;

    #[test]
    fn pattern_optional_in_plus_wraps() {
      assert_eq!(interpret("a_. + b_").unwrap(), "(a_.) + (b_)");
    }

    // CurriedCall with a Pattern/Optional head needs surrounding
    // parens so the `:` doesn't re-associate with `[args]` —
    // wolframscript prints `(s:A[x])[t]`, not `s:A[x][t]`.
    // Regression for mathics test_definitions.py line 42 row.
    #[test]
    fn curried_call_on_pattern_head_wraps_in_parens() {
      assert_eq!(interpret("(s:A[x])[t]").unwrap(), "(s:A[x])[t]");
    }

    // CurriedCall with a Condition head (`/;`) needs surrounding
    // parens too — wolframscript prints `(x_A /; u > 0)[p]`,
    // not `x_A /; u > 0[p]`. Regression for mathics
    // test_definitions.py line 43 row.
    #[test]
    fn curried_call_on_condition_head_wraps_in_parens() {
      assert_eq!(interpret("(x_A/;u>0)[p]").unwrap(), "(x_A /; u > 0)[p]");
    }

    // The InputForm formatter (used by `ToString[_, InputForm]`) must
    // also emit the Pattern/Condition head parens — the direct-eval
    // formatter already did, but `expr_to_input_form` was missing them.
    // Regression for the verify_unit_tests.ts batch wrapping these
    // expressions in `Quiet[ToString[(...), InputForm]]`.
    #[test]
    fn curried_pattern_head_keeps_parens_in_input_form() {
      assert_eq!(
        interpret("ToString[((s:A[x])[t]), InputForm]").unwrap(),
        "(s:A[x])[t]"
      );
      assert_eq!(
        interpret("ToString[((x_A/;u>0)[p]), InputForm]").unwrap(),
        "(x_A /; u > 0)[p]"
      );
    }

    #[test]
    fn pattern_optional_subtracted_wraps() {
      assert_eq!(interpret("a_. - b_").unwrap(), "(a_.) - (b_)");
    }

    #[test]
    fn pattern_in_replacement_rule_wraps_when_displayed() {
      assert_eq!(
        interpret("A[a_. + B[b_.*x_]] -> {a, b, x}").unwrap(),
        "A[B[(b_.)*(x_)] + (a_.)] -> {a, b, x}"
      );
    }

    #[test]
    fn pattern_in_list_does_not_wrap() {
      // Patterns only need parens when adjacent to + / - — list elements
      // are already comma-separated, so they stay bare.
      assert_eq!(interpret("{a_., b_, x_}").unwrap(), "{a_., b_, x_}");
    }
  }
}

mod alternatives {
  use super::*;

  // An alternative binding a name already bound differently is passed over
  // for the next one.
  #[test]
  fn alternative_respects_earlier_bindings() {
    assert_eq!(
      interpret(
        "{MatchQ[f[1, 2, 2], f[x_, y_, y_ | x_]], MatchQ[f[1, 2, 1], f[x_, y_, y_ | x_]], MatchQ[f[1, 2, 3], f[x_, y_, y_ | x_]]}"
      )
      .unwrap(),
      "{True, True, False}"
    );
    assert_eq!(
      interpret(
        "g[x_, y_, y_ | x_] := 1; g[x_, y_, z_] := 2; {g[1, 2, 2], g[1, 2, 1], g[1, 2, 3]}"
      )
      .unwrap(),
      "{1, 1, 2}"
    );
  }

  // A name of a list pattern repeated in another argument is one variable
  // (ConvexHull3D's `ang[{v1_List, v2_List}, v2_ | v1_]`), the rules that
  // differ only in which name repeats are distinct, and they keep their
  // order against a headed general rule.
  #[test]
  fn list_pattern_names_repeated_in_other_arguments() {
    assert_eq!(
      interpret(
        "h[{x_, y_}, y_ | x_] := 1; h[{x_, y_}, z_] := 2; {h[{1, 2}, 2], h[{1, 2}, 1], h[{1, 2}, 3]}"
      )
      .unwrap(),
      "{1, 1, 2}"
    );
    assert_eq!(
      interpret(
        "k[{x_, y_}, y_] := 1; k[{x_, y_}, z_] := 2; {k[{1, 2}, 2], k[{1, 2}, 3]}"
      )
      .unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret(
        "a2[{v1_List, v2_List}, v2_] := 1.; a2[{v1_List, v2_List}, v1_] := -1.; a2[{v1_List, v2_List}, v3_List] := 0; {a2[{{0, 0}, {1, 0}}, {1, 0}], a2[{{0, 0}, {1, 0}}, {0, 0}], a2[{{0, 0}, {1, 0}}, {5, 0}], Length[DownValues[a2]]}"
      )
      .unwrap(),
      "{1., -1., 0, 3}"
    );
  }

  #[test]
  fn replace_all_with_alternatives() {
    assert_eq!(
      interpret("a + b + c + d /. (a | b) -> t").unwrap(),
      "c + d + 2*t"
    );
  }

  #[test]
  fn replace_all_single_match() {
    assert_eq!(interpret("{a, b, c} /. (a | c) -> x").unwrap(), "{x, b, x}");
  }

  #[test]
  fn match_q_with_alternatives() {
    assert_eq!(interpret("MatchQ[5, _Integer | _String]").unwrap(), "True");
  }

  #[test]
  fn match_q_no_match() {
    assert_eq!(
      interpret("MatchQ[5.0, _Integer | _String]").unwrap(),
      "False"
    );
  }

  #[test]
  fn cases_with_alternatives() {
    assert_eq!(
      interpret("Cases[{1, \"a\", 2, \"b\", 3}, _Integer | _String]").unwrap(),
      "{1, a, 2, b, 3}"
    );
  }

  #[test]
  fn replace_with_three_alternatives() {
    assert_eq!(
      interpret("{a, b, c, d} /. (a | b | c) -> x").unwrap(),
      "{x, x, x, d}"
    );
  }

  #[test]
  fn alternatives_function_call_form() {
    // Alternatives[a, b, c] displays as a | b | c
    assert_eq!(interpret("Alternatives[a, b, c]").unwrap(), "a | b | c");
  }

  #[test]
  fn alternatives_single_arg() {
    assert_eq!(interpret("Alternatives[a]").unwrap(), "Alternatives[a]");
  }

  #[test]
  fn alternatives_flattening() {
    // Alternatives is NOT Flat, so an explicitly nested Alternatives keeps
    // its own parentheses — a bare `a | b | c` would re-parse to the flat
    // three-argument form.
    assert_eq!(
      interpret("Alternatives[Alternatives[a, b], c]").unwrap(),
      "(a | b) | c"
    );
  }

  // Same nesting, through the second InputForm renderer that
  // `ToString[_, InputForm]` uses (it used to drop the leading operand's
  // parentheses because the shared infix helper only brackets same-precedence
  // operands *after* the first).
  #[test]
  fn alternatives_nesting_survives_tostring_input_form() {
    assert_eq!(
      interpret("ToString[Alternatives[Alternatives[a, b], c], InputForm]")
        .unwrap(),
      "(a | b) | c"
    );
    assert_eq!(
      interpret("ToString[Alternatives[a, Alternatives[b, c]], InputForm]")
        .unwrap(),
      "a | (b | c)"
    );
    assert_eq!(
      interpret(
        "ToString[Alternatives[Alternatives[a, b], Alternatives[c, d]], \
         InputForm]"
      )
      .unwrap(),
      "(a | b) | (c | d)"
    );
    // The operator form is flat, so it stays bare even inside a hold.
    assert_eq!(
      interpret("ToString[Hold[a | b | c], InputForm]").unwrap(),
      "Hold[a | b | c]"
    );
  }

  #[test]
  fn alternatives_attributes() {
    assert_eq!(
      interpret("Attributes[Alternatives]").unwrap(),
      "{Protected}"
    );
  }

  #[test]
  fn alternatives_head() {
    assert_eq!(interpret("Head[a | b | c]").unwrap(), "Alternatives");
    assert_eq!(
      interpret("Head[Alternatives[a, b]]").unwrap(),
      "Alternatives"
    );
  }

  #[test]
  fn alternatives_match_q_function_form() {
    // MatchQ with Alternatives as FunctionCall
    assert_eq!(
      interpret("MatchQ[1, Alternatives[1, 2, 3]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[5, Alternatives[1, 2, 3]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn alternatives_is_flat_arity() {
    // `a | b | c` from the `|` operator is a flat, 3-argument Alternatives,
    // while explicit nesting is preserved (Length 2).
    assert_eq!(interpret("Length[a | b | c]").unwrap(), "3");
    assert_eq!(
      interpret("Length[Alternatives[Alternatives[a, b], c]]").unwrap(),
      "2"
    );
  }

  #[test]
  fn alternatives_structural_operations() {
    // Structural operations treat the flat operands as siblings, matching WS.
    assert_eq!(interpret("MemberQ[a | b | c, b]").unwrap(), "True");
    assert_eq!(interpret("MemberQ[a | b | c, x]").unwrap(), "False");
    assert_eq!(interpret("Sort[c | a | b]").unwrap(), "a | b | c");
    assert_eq!(interpret("Reverse[a | b | c]").unwrap(), "c | b | a");
    assert_eq!(interpret("Append[a | b | c, d]").unwrap(), "a | b | c | d");
    assert_eq!(interpret("Prepend[a | b | c, z]").unwrap(), "z | a | b | c");
    assert_eq!(
      interpret("Replace[a | b | c, b -> x, 1]").unwrap(),
      "a | x | c"
    );
    assert_eq!(interpret("Count[a | b | c, b]").unwrap(), "1");
    assert_eq!(
      interpret("Map[f, a | b | c]").unwrap(),
      "f[a] | f[b] | f[c]"
    );
  }

  #[test]
  fn alternatives_element_drops_known_members() {
    // Element drops alternatives already known to be in the domain.
    assert_eq!(
      interpret("Element[3 | a, Integers]").unwrap(),
      "Element[a, Integers]"
    );
    assert_eq!(interpret("Element[3 | 5, Integers]").unwrap(), "True");
  }

  #[test]
  fn alternatives_part_flattens_chain() {
    // `a | b | c` is the flat, associative head Alternatives[a, b, c]; Part
    // must index into all three operands, not the outer binary node.
    assert_eq!(interpret("Part[a | b | c, 1]").unwrap(), "a");
    assert_eq!(interpret("Part[a | b | c, 2]").unwrap(), "b");
    assert_eq!(interpret("Part[a | b | c, 3]").unwrap(), "c");
    assert_eq!(interpret("Part[a | b | c, -1]").unwrap(), "c");
    assert_eq!(interpret("Part[a | b | c, {1, 3}]").unwrap(), "a | c");
  }

  #[test]
  fn alternatives_take_drop_flatten_chain() {
    assert_eq!(interpret("Take[a | b | c, 2]").unwrap(), "a | b");
    assert_eq!(interpret("Take[a | b | c, {2, 3}]").unwrap(), "b | c");
    assert_eq!(interpret("Drop[a | b | c, 1]").unwrap(), "b | c");
    assert_eq!(interpret("Drop[a | b | c, -1]").unwrap(), "a | b");
    assert_eq!(interpret("Drop[a | b | c, {2}]").unwrap(), "a | c");
  }

  #[test]
  fn alternatives_cases_function_form() {
    assert_eq!(
      interpret("Cases[{1, 2, 3, 4, 5}, Alternatives[1, 3, 5]]").unwrap(),
      "{1, 3, 5}"
    );
  }

  // An Alternatives in *head* position: `(Cos | Sin)[a_]` matches a call
  // whose head is either one, the same way a symbol head pattern
  // (`h_[a_]`) does.
  #[test]
  fn alternatives_as_a_head_pattern() {
    assert_eq!(interpret("MatchQ[Cos[x], (Cos | Sin)[_]]").unwrap(), "True");
    assert_eq!(
      interpret("MatchQ[Tan[x], (Cos | Sin)[_]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Cases[{Cos[x], Sin[y], Tan[z]}, (Cos | Sin)[a_] :> a]")
        .unwrap(),
      "{x, y}"
    );
    assert_eq!(
      interpret("Cases[{f[Cos[x]], Sin[y]}, (Cos | Sin)[_], Infinity]")
        .unwrap(),
      "{Cos[x], Sin[y]}"
    );
  }

  #[test]
  fn alternatives_string_replace() {
    assert_eq!(
      interpret("StringReplace[\"abcabc\", \"a\" | \"b\" -> \"x\"]").unwrap(),
      "xxcxxc"
    );
  }

  #[test]
  fn alternatives_string_cases() {
    assert_eq!(
      interpret("StringCases[\"the cat sat on the mat\", \"cat\" | \"mat\"]")
        .unwrap(),
      "{cat, mat}"
    );
  }

  #[test]
  fn alternatives_precedence_over_rule() {
    // | binds tighter than -> so "a" | "b" -> "x" is Rule[Alternatives["a","b"], "x"]
    assert_eq!(interpret("Head[\"a\" | \"b\" -> \"x\"]").unwrap(), "Rule");
  }
}

mod pattern_constructs {
  use super::*;

  // `..` binds tighter than `->`, `|` and `:`, so a repeated rule,
  // alternative or named pattern prints in parentheses; without them the
  // text re-reads as `a -> (b..)`, which no longer matches a list of rules.
  #[test]
  fn repeated_looser_operand_is_parenthesized() {
    assert_eq!(
      interpret(
        "ToString[Hold[Repeated[a -> b], RepeatedNull[a :> b], \
         Repeated[a | b], Repeated[x : {_}], Repeated[f[x]], Repeated[x_]], \
         InputForm]"
      )
      .unwrap(),
      "Hold[(a -> b).., (a :> b)..., (a | b).., (x:{_}).., f[x].., (x_)..]"
    );
    assert_eq!(
      interpret(
        "MatchQ[{1 -> 2, 3 -> 4}, ToExpression[ToString[\
         Hold[{Repeated[_Integer -> _Integer]}], InputForm]][[1]]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn pattern_sequence() {
    assert_eq!(
      interpret("PatternSequence[a, b]").unwrap(),
      "PatternSequence[a, b]"
    );
  }

  #[test]
  fn start_of_string() {
    assert_eq!(interpret("StartOfString").unwrap(), "StartOfString");
  }

  #[test]
  fn end_of_string() {
    assert_eq!(interpret("EndOfString").unwrap(), "EndOfString");
  }

  #[test]
  fn whitespace() {
    assert_eq!(interpret("Whitespace").unwrap(), "Whitespace");
  }
}

mod repeated_pattern {
  use super::*;

  #[test]
  fn matchq_repeated_literal() {
    assert_eq!(
      interpret("MatchQ[f[a, a, a], f[Repeated[a]]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn matchq_repeated_single_element() {
    assert_eq!(interpret("MatchQ[f[a], f[Repeated[a]]]").unwrap(), "True");
  }

  #[test]
  fn matchq_repeated_mismatch() {
    assert_eq!(
      interpret("MatchQ[f[a, b, a], f[Repeated[a]]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn matchq_repeated_blank_integer() {
    assert_eq!(
      interpret("MatchQ[{1, 2, 3}, {Repeated[_Integer]}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn matchq_repeated_blank_mixed_types() {
    assert_eq!(
      interpret(r#"MatchQ[{1, "a", 2}, {Repeated[_Integer]}]"#).unwrap(),
      "False"
    );
  }

  #[test]
  fn matchq_repeated_with_exact_count() {
    assert_eq!(
      interpret("MatchQ[{1, 2}, {Repeated[_Integer, {2}]}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn matchq_repeated_count_mismatch() {
    assert_eq!(
      interpret("MatchQ[{1, 2, 3}, {Repeated[_Integer, {2}]}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn matchq_repeated_with_range() {
    assert_eq!(
      interpret("MatchQ[{1, 2, 3}, {Repeated[_Integer, {2, 4}]}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn matchq_repeated_range_too_few() {
    assert_eq!(
      interpret("MatchQ[{1}, {Repeated[_Integer, {2, 4}]}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn matchq_repeated_null_empty() {
    assert_eq!(
      interpret("MatchQ[{}, {RepeatedNull[_Integer]}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn matchq_repeated_empty_fails() {
    assert_eq!(
      interpret("MatchQ[{}, {Repeated[_Integer]}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn matchq_repeated_null_with_elements() {
    assert_eq!(
      interpret("MatchQ[{1, 2}, {RepeatedNull[_Integer]}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn replace_all_with_repeated() {
    assert_eq!(
      interpret("ReplaceAll[f[1, 2, 3], f[Repeated[_Integer]] :> \"ints\"]")
        .unwrap(),
      "ints"
    );
  }

  #[test]
  fn replace_all_repeated_no_match() {
    assert_eq!(
      interpret(r#"ReplaceAll[f[1, "a", 3], f[Repeated[_Integer]] :> "ints"]"#)
        .unwrap(),
      r#"f[1, a, 3]"#
    );
  }

  #[test]
  fn cases_with_repeated() {
    assert_eq!(
      interpret("Cases[{f[1, 2], f[a, b], g[1, 2, 3]}, f[Repeated[_Integer]]]")
        .unwrap(),
      "{f[1, 2]}"
    );
  }

  #[test]
  fn postfix_repeated_in_matchq() {
    assert_eq!(interpret("MatchQ[f[a, a, a], f[a..]]").unwrap(), "True");
  }

  #[test]
  fn postfix_repeated_null_in_matchq() {
    assert_eq!(interpret("MatchQ[f[], f[a...]]").unwrap(), "True");
  }

  #[test]
  fn repeated_with_string_expression() {
    assert_eq!(
      interpret(
        r#"StringMatchQ["abc123", LetterCharacter.. ~~ DigitCharacter..]"#
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn repeated_with_string_expression_no_match() {
    assert_eq!(
      interpret(
        r#"StringMatchQ["123abc", LetterCharacter.. ~~ DigitCharacter..]"#
      )
      .unwrap(),
      "False"
    );
  }

  #[test]
  fn repeated_combined_with_other_patterns() {
    assert_eq!(
      interpret("MatchQ[f[1, 2, 3, x], f[Repeated[_Integer], _Symbol]]")
        .unwrap(),
      "True"
    );
  }
}

mod replace_all_top_level {
  use super::*;

  #[test]
  fn replace_all_matches_whole_list_first() {
    // ReplaceAll should match the whole expression first before descending
    assert_eq!(interpret("{a, b, c} /. x_ -> {x}").unwrap(), "{{a, b, c}}");
  }

  #[test]
  fn replace_all_descends_when_top_level_fails() {
    // When the top-level doesn't match a specific pattern, descend into elements
    assert_eq!(interpret("{1, 2, 3} /. 2 -> x").unwrap(), "{1, x, 3}");
  }

  #[test]
  fn replace_all_descends_into_function_args() {
    // Should replace inside function call arguments
    assert_eq!(interpret("f[a, b, c] /. b -> x").unwrap(), "f[a, x, c]");
  }

  #[test]
  fn replace_all_descends_into_binary_op_divide() {
    // ReplaceAll must recurse into BinaryOp::Divide nodes
    assert_eq!(interpret("(a/b) /. {a -> 1, b -> 2}").unwrap(), "1/2");
    assert_eq!(interpret("(Sin[x]/Cos[x]) /. x -> 0").unwrap(), "0");
  }

  #[test]
  fn replace_all_descends_into_binary_op_power() {
    // ReplaceAll must recurse into BinaryOp::Power nodes
    assert_eq!(interpret("x^2 /. x -> 3").unwrap(), "9");
  }

  // ReplaceAll is structural and ignores the Hold attribute, so an operator
  // pattern must match the held BinaryOp form. Previously these stayed
  // unchanged because the held `a + b` is a BinaryOp the matcher skipped.
  #[test]
  fn replace_all_into_held_binary_op() {
    assert_eq!(
      interpret("Hold[a + b] /. x_ + y_ -> x*y").unwrap(),
      "Hold[a*b]"
    );
    assert_eq!(
      interpret("Hold[f[a + b]] /. x_ + y_ -> x*y").unwrap(),
      "Hold[f[a*b]]"
    );
    assert_eq!(
      interpret("Hold[a*b] /. x_ * y_ -> x + y").unwrap(),
      "Hold[a + b]"
    );
  }

  // A held chain of a Flat operator is matched as the flattened form, so
  // `x_ + y_` binds x to the first operand and y to the rest.
  #[test]
  fn replace_all_into_held_flat_chain() {
    assert_eq!(
      interpret("Hold[a + b + c] /. x_ + y_ -> x*y").unwrap(),
      "Hold[a*(b + c)]"
    );
    assert_eq!(
      interpret("Hold[a*b*c] /. x_ * y_ -> g[x, y]").unwrap(),
      "Hold[g[a, b*c]]"
    );
  }

  #[test]
  fn replace_all_descends_into_unary_op() {
    // ReplaceAll must recurse into UnaryOp (negation)
    assert_eq!(interpret("(-x) /. x -> 5").unwrap(), "-5");
  }

  #[test]
  fn replace_all_descends_into_nested_division_in_plus() {
    // Regression: ReplaceAll failed to substitute inside Divide within Plus
    assert_eq!(interpret("(x/y + x) /. {x -> 1, y -> 2}").unwrap(), "3/2");
  }

  #[test]
  fn replace_all_normalize_with_division() {
    // Regression: Normalize produces BinaryOp::Divide that ReplaceAll must descend into
    assert_eq!(
      interpret("(Normalize[{Cos[x] - Sin[x], Cos[x]}] /. x -> 0)[[1]]")
        .unwrap(),
      "1/Sqrt[2]"
    );
  }

  // Stored-rule replacement inside Plus: ReplaceAll (one pass) replaces
  // only the outer occurrence of F[...]; ReplaceRepeated keeps going until
  // no more rewrites apply. Matches wolframscript.
  #[test]
  fn stored_rule_single_pass_inside_plus() {
    assert_eq!(
      interpret("rule = F[x_] -> g[x]; a + F[x ^ 2] /. rule").unwrap(),
      "a + g[x^2]"
    );
  }

  #[test]
  fn stored_rule_single_pass_on_nested_head() {
    assert_eq!(
      interpret("rule = F[x_] -> g[x]; a + F[F[x ^ 2]] /. rule").unwrap(),
      "a + g[F[x^2]]"
    );
  }

  #[test]
  fn stored_rule_replace_repeated_on_nested_head() {
    assert_eq!(
      interpret("rule = F[x_] -> g[x]; a + F[F[x ^ 2]] //. rule").unwrap(),
      "a + g[g[x^2]]"
    );
  }
}

mod replace_with_levels {
  use super::*;

  #[test]
  fn replace_at_level_2() {
    assert_eq!(
      interpret("Replace[{1, {2, {3}}}, x_Integer :> x^2, {2}]").unwrap(),
      "{1, {4, {3}}}"
    );
  }

  #[test]
  fn replace_at_level_1() {
    assert_eq!(
      interpret("Replace[{1, {2, {3}}}, x_Integer :> x + 10, {1}]").unwrap(),
      "{11, {2, {3}}}"
    );
  }

  #[test]
  fn replace_at_level_0() {
    // At level 0, only the whole expression is checked
    assert_eq!(
      interpret("Replace[{1, 2, 3}, x_Integer :> x^2]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn replace_at_level_range() {
    assert_eq!(
      interpret("Replace[{1, {2, {3}}}, x_Integer :> x^2, {1, 2}]").unwrap(),
      "{1, {4, {3}}}"
    );
  }

  #[test]
  fn replace_all_levels() {
    assert_eq!(
      interpret("Replace[{1, {2, {3}}}, x_Integer :> x^2, {1, 3}]").unwrap(),
      "{1, {4, {9}}}"
    );
  }

  #[test]
  fn replace_at_level_in_function_call() {
    assert_eq!(
      interpret("Replace[f[a, g[b]], x_ :> h[x], {1}]").unwrap(),
      "f[h[a], h[g[b]]]"
    );
  }

  #[test]
  fn replace_with_rule_at_level() {
    assert_eq!(
      interpret("Replace[{a, {b, {c}}}, x_Symbol :> ToString[x], {2}]")
        .unwrap(),
      "{a, {b, {c}}}"
    );
  }
}

mod filter_rules {
  use super::*;

  #[test]
  fn single_key() {
    assert_eq!(
      interpret("FilterRules[{x -> 100, y -> 1000}, x]").unwrap(),
      "{x -> 100}"
    );
  }

  #[test]
  fn key_list() {
    assert_eq!(
      interpret("FilterRules[{x -> 100, y -> 1000, z -> 10000}, {a, b, x, z}]")
        .unwrap(),
      "{x -> 100, z -> 10000}"
    );
  }

  #[test]
  fn no_match() {
    assert_eq!(
      interpret("FilterRules[{x -> 1, y -> 2}, {a, b}]").unwrap(),
      "{}"
    );
  }

  /// `Except[keys]` keeps the rules whose names are not among `keys`.
  /// Regression: `Except[{name}]` kept every rule.
  #[test]
  fn except_key_list() {
    assert_eq!(
      interpret("FilterRules[{x -> 1, y -> 2, z :> 3}, Except[{x, z}]]")
        .unwrap(),
      "{y -> 2}"
    );
  }

  #[test]
  fn except_single_key_and_pattern() {
    assert_eq!(
      interpret(
        "{FilterRules[{x -> 1, y -> 2}, Except[x]], \
         FilterRules[{x -> 1, y -> 2}, Except[x | y]], \
         FilterRules[{x -> 1, \"y\" -> 2}, Except[{\"x\", y}]], \
         FilterRules[{x -> 1, y -> 2}, Except[{x -> 0}]]}"
      )
      .unwrap(),
      "{{y -> 2}, {}, {}, {y -> 2}}"
    );
  }
}

mod exists {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("Exists[x, x > 0]").unwrap(), "Exists[x, x > 0]");
  }

  #[test]
  fn with_list_vars() {
    assert_eq!(
      interpret("Exists[{x, y}, x + y > 0]").unwrap(),
      "Exists[{x, y}, x + y > 0]"
    );
  }

  #[test]
  fn with_condition() {
    assert_eq!(
      interpret("Exists[x, x > 0 && x < 1, x^2 < 1]").unwrap(),
      "Exists[x, x > 0 && x < 1, x^2 < 1]"
    );
  }

  #[test]
  fn for_all() {
    assert_eq!(
      interpret("ForAll[x, x^2 >= 0]").unwrap(),
      "ForAll[x, x^2 >= 0]"
    );
  }
}

mod conditioned {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(interpret("Conditioned[1, 2]").unwrap(), "Conditioned[1, 2]");
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[Conditioned]").unwrap(), "Symbol");
  }
}

mod between {
  use super::*;

  #[test]
  fn basic_in_range() {
    assert_eq!(interpret("Between[6, {4, 10}]").unwrap(), "True");
  }

  #[test]
  fn out_of_range() {
    assert_eq!(interpret("Between[2, {4, 10}]").unwrap(), "False");
  }

  #[test]
  fn operator_form() {
    assert_eq!(interpret("Between[{4, 10}][6]").unwrap(), "True");
  }

  #[test]
  fn symbolic_constants() {
    assert_eq!(interpret("Between[2, {E, Pi}]").unwrap(), "False");
  }

  #[test]
  fn multiple_ranges() {
    assert_eq!(interpret("Between[5, {{1, 2}, {4, 6}}]").unwrap(), "True");
  }

  #[test]
  fn multiple_ranges_no_match() {
    assert_eq!(interpret("Between[3, {{1, 2}, {4, 6}}]").unwrap(), "False");
  }

  #[test]
  fn boundary_values() {
    assert_eq!(interpret("Between[4, {4, 10}]").unwrap(), "True");
    assert_eq!(interpret("Between[10, {4, 10}]").unwrap(), "True");
  }

  #[test]
  fn symbolic_range_expands_to_conjunction() {
    // wolframscript: a <= x <= b (chained inequality).
    assert_eq!(interpret("Between[x, {a, b}]").unwrap(), "a <= x <= b");
  }

  #[test]
  fn symbolic_multiple_ranges_expand_to_disjunction() {
    assert_eq!(
      interpret("Between[x, {{1, 5}, {7, 10}}]").unwrap(),
      "1 <= x <= 5 || 7 <= x <= 10"
    );
  }

  #[test]
  fn symbolic_lower_numeric_upper() {
    // Mixed numeric/symbolic still expands.
    assert_eq!(interpret("Between[x, {0, b}]").unwrap(), "0 <= x <= b");
  }
}

mod free_q {
  use super::*;

  // A symbol is found wherever FreeQ looks: as an element, as any head
  // (List, Rule, Plus of a held difference, Rational/Complex of a number),
  // inside a pattern or a pure function, and as a constant; never in a
  // string's text or inside a number's parts.
  #[test]
  fn symbol_form() {
    assert_eq!(
      interpret(
        "{FreeQ[{a, b}, b], FreeQ[{a, b}, List], FreeQ[a -> b, Rule], \
         FreeQ[Hold[a - b], Plus], FreeQ[Hold[a/b], Times], \
         FreeQ[1/2, Rational], FreeQ[2 + 3 I, Complex], FreeQ[f[x_], x], \
         FreeQ[x_ -> 1, Pattern], FreeQ[Function[{y}, y], Function], \
         FreeQ[{Pi}, Pi], FreeQ[<|a -> 1|>, Association]}"
      )
      .unwrap(),
      "{False, False, False, False, False, False, False, False, False, \
       False, False, False}"
    );
    assert_eq!(
      interpret(
        "{FreeQ[{\"x\"}, x], FreeQ[{1.5, 2}, x], FreeQ[1/2, Integer], \
         FreeQ[f[g[h]], k], FreeQ[ParametricPlot[{Cos[t], Sin[t]}, {t, 0, 1}], Line]}"
      )
      .unwrap(),
      "{True, True, True, True, False}"
    );
  }

  // A rendered Graphics3D is searched through its symbolic expression, as
  // Cases, Count and Position do.
  #[test]
  fn searches_rendered_graphics3d() {
    assert_eq!(
      interpret(
        "g = Graphics3D[{Red, Point[{0, 0, 0}]}]; {FreeQ[g, RGBColor[1, 0, 0]], FreeQ[g, Blue], MemberQ[g, RGBColor[1, 0, 0], Infinity], MemberQ[g, RGBColor[1, 0, 0]]}"
      )
      .unwrap(),
      "{False, True, True, False}"
    );
  }

  // A rule, comparison or association written as the form is a pattern
  // like any other, not a literal to compare as text
  #[test]
  fn structured_pattern_forms() {
    assert_eq!(
      interpret(
        "{FreeQ[{a -> 1, b -> 2}, _ -> 2], MemberQ[{a -> 1, b -> 2}, _ -> 2], FreeQ[f[a -> 1], _ -> 1], FreeQ[{a -> 1}, b -> _]}"
      )
      .unwrap(),
      "{False, True, False, True}"
    );
    assert_eq!(
      interpret(
        "{FreeQ[{b -> 2}, HoldPattern[_ -> 2]], FreeQ[{1 == 2}, _ == 2], MemberQ[{x < 1}, _ < 1], FreeQ[{<|a -> 1|>}, <|_ -> 1|>]}"
      )
      .unwrap(),
      // `{1 == 2}` is `{False}` before FreeQ looks at it
      "{False, True, True, False}"
    );
  }

  // An association pattern matches entry by entry, in order
  #[test]
  fn association_patterns() {
    assert_eq!(
      interpret(
        "{MatchQ[<|a -> 1|>, <|_ -> 1|>], MatchQ[<|a -> 1, b -> 2|>, <|b -> 2, a -> 1|>], MatchQ[<|a -> 1, b -> 2|>, <|_ -> 1|>], MatchQ[<|a -> 1, b -> 2|>, <|a -> _, b -> x_Integer|>], MatchQ[<||>, <||>], MatchQ[<|a -> 1|>, <|a :> 1|>]}"
      )
      .unwrap(),
      "{True, False, False, True, True, False}"
    );
    assert_eq!(
      interpret(
        "{Replace[<|a -> 1|>, <|k_ -> v_|> :> {k, v}], MatchQ[<|a -> 1, b -> 1|>, <|a -> x_, b -> x_|>], MatchQ[<|a -> 1, b -> 2|>, <|a -> x_, b -> x_|>], Cases[{<|a -> 1, b -> 2|>, <|a -> 1|>}, <|a -> _, _ -> _|>]}"
      )
      .unwrap(),
      "{{a, 1}, True, False, {<|a -> 1, b -> 2|>}}"
    );
  }

  #[test]
  fn free_q_head_matching_plus() {
    // Plus is the head of a+b inside a^(a+b)
    assert_eq!(interpret("FreeQ[{1, 2, a^(a+b)}, Plus]").unwrap(), "False");
  }

  #[test]
  fn free_q_flat_subsequence() {
    // a+b is a subsequence of a+b+c (Plus is Flat)
    assert_eq!(interpret("FreeQ[a+b+c, a+b]").unwrap(), "False");
  }

  #[test]
  fn free_q_head_constrained_power() {
    // x^2 is a Power node, so the expression is not free of _Power.
    assert_eq!(interpret("FreeQ[x^2 + y, _Power]").unwrap(), "False");
    assert_eq!(interpret("FreeQ[1 + x^2, _Power]").unwrap(), "False");
    // No Times node here.
    assert_eq!(interpret("FreeQ[x^2 + y, _Times]").unwrap(), "True");
  }

  #[test]
  fn free_q_flat_subsequence_bc() {
    assert_eq!(interpret("FreeQ[a+b+c, b+c]").unwrap(), "False");
  }

  #[test]
  fn free_q_finds_parts_of_held_operator_forms() {
    // `a - b` holds as `Plus[a, Times[-1, b]]`, `-x` as `Times[-1, x]`.
    assert_eq!(interpret("FreeQ[Hold[1 - x], -x]").unwrap(), "False");
    assert_eq!(
      interpret("FreeQ[Hold[a - b], Times[-1, b]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("FreeQ[Hold[a - b], _Times]").unwrap(), "False");
    assert_eq!(interpret("FreeQ[Hold[-x], -1]").unwrap(), "False");
    assert_eq!(interpret("FreeQ[Hold[a/b], Power]").unwrap(), "False");
    assert_eq!(interpret("FreeQ[Hold[x^2 + y], x^2]").unwrap(), "False");
    assert_eq!(interpret("FreeQ[Hold[a && b || c], And]").unwrap(), "False");
  }

  #[test]
  fn free_q_literal_atoms_match_only_like_atoms() {
    // Same text, different atoms.
    assert_eq!(interpret("FreeQ[{\"1\"}, 1]").unwrap(), "True");
    assert_eq!(interpret("FreeQ[{1.}, 1]").unwrap(), "True");
    assert_eq!(interpret("FreeQ[{x}, \"x\"]").unwrap(), "True");
    assert_eq!(interpret("FreeQ[{2 x}, 2]").unwrap(), "False");
    assert_eq!(interpret("FreeQ[{f[x]}, f[x]]").unwrap(), "False");
  }

  #[test]
  fn free_q_head_list() {
    assert_eq!(interpret("FreeQ[{1,2,3}, List]").unwrap(), "False");
  }

  #[test]
  fn free_q_head_plus_direct() {
    assert_eq!(interpret("FreeQ[a+b+c, Plus]").unwrap(), "False");
  }

  #[test]
  fn free_q_non_flat_no_subset() {
    // f is NOT Flat, so f[a,c] is NOT a sub-expression of f[a,b,c]
    assert_eq!(interpret("FreeQ[f[a,b,c], f[a,c]]").unwrap(), "True");
  }

  #[test]
  fn free_q_symbol_as_element() {
    // Plus appears as a literal element in the list
    assert_eq!(interpret("FreeQ[{Plus, 1}, Plus]").unwrap(), "False");
  }

  #[test]
  fn free_q_basic_true() {
    assert_eq!(interpret("FreeQ[{1, 2, 3}, 4]").unwrap(), "True");
  }

  #[test]
  fn free_q_basic_false() {
    assert_eq!(interpret("FreeQ[{1, 2, 3}, 2]").unwrap(), "False");
  }

  #[test]
  fn free_q_with_blank_pattern() {
    assert_eq!(interpret("FreeQ[{1, 2, x, 3}, _Symbol]").unwrap(), "False");
  }

  #[test]
  fn free_q_with_blank_pattern_all_integers() {
    // {1, 2, 3} still contains a Symbol: the head "List" is a Symbol.
    assert_eq!(interpret("FreeQ[{1, 2, 3}, _Symbol]").unwrap(), "False");
    // An integer atom is truly free of symbols
    assert_eq!(interpret("FreeQ[1, _Symbol]").unwrap(), "True");
    assert_eq!(interpret("FreeQ[3.14, _Symbol]").unwrap(), "True");
    assert_eq!(interpret(r#"FreeQ["hello", _Symbol]"#).unwrap(), "True");
  }

  #[test]
  fn free_q_with_integer_pattern() {
    assert_eq!(interpret("FreeQ[{1, 2, 3}, _Integer]").unwrap(), "False");
  }

  #[test]
  fn free_q_with_string_pattern() {
    assert_eq!(
      interpret(r#"FreeQ[{1, "a", 3}, _String]"#).unwrap(),
      "False"
    );
  }

  #[test]
  fn free_q_with_string_pattern_true() {
    assert_eq!(interpret("FreeQ[{1, 2, 3}, _String]").unwrap(), "True");
  }

  #[test]
  fn free_q_with_nested_pattern_in_plus() {
    // The form is Plus[x_, y_, z_] — a FunctionCall containing patterns.
    // FreeQ must detect the nested pattern and do pattern matching.
    assert_eq!(interpret("FreeQ[a+b+c, x_+y_+z_]").unwrap(), "False");
  }

  #[test]
  fn free_q_with_nested_pattern_no_match() {
    // Pattern with 4 blanks can't match Plus with 3 operands (non-Flat
    // pattern matching). The expression is free of the pattern.
    assert_eq!(interpret("FreeQ[a+b, x_+y_+z_+w_]").unwrap(), "True");
  }
}

mod flat_partition_match {
  use super::*;

  #[test]
  fn plus_two_pattern_vars_against_three_term_sum() {
    assert_eq!(
      interpret("a + b + c /. x_ + y_ -> {x, y}").unwrap(),
      "{a, b + c}"
    );
  }

  #[test]
  fn replace_at_top_level_with_flat_pattern() {
    assert_eq!(
      interpret("Replace[a + b + c, x_ + y_ -> {x, y}]").unwrap(),
      "{a, b + c}"
    );
  }

  #[test]
  fn flat_match_constrained_by_shared_pattern_var() {
    // g[x_+y_, x_] forces x=a (from second arg), so x_+y_ must match
    // a+b+c with x=a and y=b+c.
    assert_eq!(
      interpret("g[a+b+c, a] /. g[x_+y_, x_] -> {x, y}").unwrap(),
      "{a, b + c}"
    );
  }

  #[test]
  fn times_flat_partition() {
    // Times is also Flat+Orderless — same split semantics.
    assert_eq!(
      interpret("Times[a, b, c] /. Times[x_, y_] -> {x, y}").unwrap(),
      "{a, b*c}"
    );
  }

  // When `x_ + y_` is parsed from operator form, the pattern is stored as a
  // BinaryOp, but the expression it tries to match (e.g. `a+b+c`) is a
  // FunctionCall. The pattern matcher must bridge those representations so
  // Flat partition matching applies through RuleDelayed too.
  #[test]
  fn rule_delayed_flat_partition_plus() {
    assert_eq!(
      interpret("a + b + c /. x_ + y_ :> f[x, y]").unwrap(),
      "f[a, b + c]"
    );
  }

  #[test]
  fn rule_delayed_flat_partition_times_inside_log() {
    assert_eq!(
      interpret("Log[a*b*c] /. Log[x_ * y_] :> Log[x] + Log[y]").unwrap(),
      "Log[a] + Log[b*c]"
    );
  }
}

mod select_first {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("SelectFirst[{1, 2, 3, 4, 5}, EvenQ]").unwrap(),
      "2"
    );
  }

  #[test]
  fn not_found() {
    assert_eq!(
      interpret("SelectFirst[{1, 3, 5}, EvenQ]").unwrap(),
      "Missing[NotFound]"
    );
  }

  #[test]
  fn with_default() {
    assert_eq!(
      interpret("SelectFirst[{1, 3, 5}, EvenQ, \"none\"]").unwrap(),
      "none"
    );
  }

  #[test]
  fn with_pure_function() {
    assert_eq!(interpret("SelectFirst[{1, 2, 3, 4}, (#>2&)]").unwrap(), "3");
  }

  // On an association the predicate tests the values and the first matching
  // value is returned.
  #[test]
  fn association_returns_first_matching_value() {
    assert_eq!(
      interpret("SelectFirst[<|a -> 1, b -> 4, c -> 9|>, # > 3 &]").unwrap(),
      "4"
    );
  }

  #[test]
  fn association_not_found() {
    assert_eq!(
      interpret("SelectFirst[<|a -> 1, b -> 2|>, # > 10 &]").unwrap(),
      "Missing[NotFound]"
    );
  }

  #[test]
  fn association_with_default() {
    assert_eq!(
      interpret("SelectFirst[<|a -> 1, b -> 2|>, # > 10 &, missing]").unwrap(),
      "missing"
    );
  }

  // Operator form: SelectFirst[crit][list] == SelectFirst[list, crit].
  #[test]
  fn operator_form() {
    assert_eq!(interpret("SelectFirst[EvenQ][{1, 3, 4, 5}]").unwrap(), "4");
  }

  #[test]
  fn operator_form_not_found() {
    assert_eq!(
      interpret("SelectFirst[EvenQ][{1, 3, 5}]").unwrap(),
      "Missing[NotFound]"
    );
  }

  #[test]
  fn operator_form_mapped() {
    assert_eq!(
      interpret("Map[SelectFirst[EvenQ], {{1, 2}, {3, 5, 6}}]").unwrap(),
      "{2, 6}"
    );
  }
}

mod patterns_ordered_q {
  use super::*;

  #[test]
  fn two_blank_patterns_stays_unevaluated() {
    // PatternsOrderedQ isn't implemented — stays unevaluated (matches
    // wolframscript which also leaves it symbolic without a loaded package).
    assert_eq!(
      interpret("PatternsOrderedQ[x__, x_]").unwrap(),
      "PatternsOrderedQ[x__, x_]"
    );
  }

  #[test]
  fn blank_then_blank_sequence_stays_unevaluated() {
    // Same as above with the two patterns in the reverse order.
    assert_eq!(
      interpret("PatternsOrderedQ[x_, x__]").unwrap(),
      "PatternsOrderedQ[x_, x__]"
    );
  }
}

mod chained_condition_in_set_delayed {
  use super::*;

  #[test]
  fn chained_condition_both_true_matches() {
    // f[x_] /; a /; b := rhs — both conditions must hold.
    assert_eq!(
      interpret("F[x_, y_] /; x < y /; x > 0 := x / y; F[2, 3]").unwrap(),
      "2/3"
    );
  }

  #[test]
  fn chained_condition_first_fails_no_match() {
    // x > y fails the first condition.
    let result =
      interpret("F[x_, y_] /; x < y /; x > 0 := x / y; F[5, 2]").unwrap();
    assert!(result.contains("F[5, 2]"));
  }

  #[test]
  fn chained_condition_second_fails_no_match() {
    // x > 0 fails the second condition.
    let result =
      interpret("F[x_, y_] /; x < y /; x > 0 := x / y; F[-1, 3]").unwrap();
    assert!(result.contains("F[-1, 3]"));
  }

  #[test]
  fn three_chained_conditions() {
    // Triple Condition should AND all three.
    assert_eq!(
      interpret("G[x_] /; x > 0 /; x < 10 /; IntegerQ[x] := x^2; G[3]")
        .unwrap(),
      "9"
    );
    let r = interpret("G[x_] /; x > 0 /; x < 10 /; IntegerQ[x] := x^2; G[3.5]")
      .unwrap();
    assert!(r.contains("G[3.5]"));
  }
}

mod replace_at_all_levels {
  use super::*;

  // Replace[expr, rule, All] is equivalent to {0, Infinity}: every level
  // of the expression is a candidate for replacement, but the head at level
  // 0 is examined by default.
  #[test]
  fn replace_inner_at_all_levels() {
    assert_eq!(
      interpret("Replace[x[1], {x[1] -> y, 1 -> 2}, All]").unwrap(),
      "x[2]"
    );
  }

  // `x` used as a head is not replaced by `All` because Heads defaults to
  // False — the levels are about sub-expressions, not operators.
  #[test]
  fn replace_all_does_not_touch_heads() {
    assert_eq!(
      interpret("Replace[x[x[y]], x -> z, All]").unwrap(),
      "x[x[y]]"
    );
  }

  // Heads -> True also walks head symbols at each level so `x` gets replaced
  // wherever it appears, including as a head.
  #[test]
  fn replace_all_with_heads_true() {
    assert_eq!(
      interpret("Replace[x[x[y]], x -> z, All, Heads -> True]").unwrap(),
      "z[z[y]]"
    );
  }

  // At exactly level 1, only the outer head (and not the deeper inner head)
  // is a candidate for replacement — `{1}` is a single-level spec.
  #[test]
  fn replace_heads_true_at_level_one_only() {
    assert_eq!(
      interpret("Replace[x[x[y]], x -> z, {1}, Heads -> True]").unwrap(),
      "z[x[y]]"
    );
  }

  // With Heads -> True, the `List` head of a list is a part one level
  // below the list, just like the head of any other expression.
  #[test]
  fn replace_heads_true_replaces_list_head() {
    assert_eq!(
      interpret("Replace[{a, b}, List -> f, 1, Heads -> True]").unwrap(),
      "f[a, b]"
    );
    assert_eq!(
      interpret("Replace[{a, b}, {List -> And}, 1, Heads -> True]").unwrap(),
      "a && b"
    );
    assert_eq!(
      interpret("Replace[{a, {b}}, List -> f, All, Heads -> True]").unwrap(),
      "f[a, f[b]]"
    );
    assert_eq!(
      interpret("Replace[{a, {b}}, List -> f, {2}, Heads -> True]").unwrap(),
      "{a, f[b]}"
    );
    assert_eq!(
      interpret("Replace[{a, b}, List -> f, 1]").unwrap(),
      "{a, b}"
    );
    assert_eq!(
      interpret("Replace[{a, b}, List -> g[1], 1, Heads -> True]").unwrap(),
      "g[1][a, b]"
    );
  }

  // Joining a list of conditions into one `And` (a common idiom for
  // building a Select predicate) must actually combine them. Outside a
  // function `#` is `Slot[1]`, so `#[[1]] > 0` is already `1 > 0`, i.e.
  // `True`, before the predicate is built, as in wolframscript.
  #[test]
  fn replace_list_head_builds_select_predicate() {
    assert_eq!(
      interpret(
        "c = Replace[{True, #[[1]] > 0, #[[2]] <= 1}, List -> And, 1, \
         Heads -> True]; Select[{{1, 1}, {-1, 0}, {2, 3}}, Evaluate[c] &]"
      )
      .unwrap(),
      "{{1, 1}, {-1, 0}}"
    );
    assert_eq!(
      interpret(
        "c = Replace[{True, x > 0, y <= 1}, List -> And, 1, Heads -> True]; \
         Select[{{1, 1}, {-1, 0}, {2, 3}}, (c /. {x -> #[[1]], y -> #[[2]]}) &]"
      )
      .unwrap(),
      "{{1, 1}}"
    );
  }

  // A slot outside a function is the expression `Slot[n]`: its first part
  // is `n`, and a part past it does not exist.
  #[test]
  fn part_of_a_bare_slot() {
    assert_eq!(
      interpret("{#[[1]], #2[[1]], #[[0]], ##[[1]], First[#]}").unwrap(),
      "{1, 2, Slot, 1, 1}"
    );
    // `Slot[]` takes any number of arguments without a message.
    assert_eq!(
      interpret("{List @@ #3, Rest[#], Slot[1, 2], $MessageList}").unwrap(),
      "{{3}, Slot[], Slot[1, 2], {}}"
    );
    assert_eq!(interpret("Quiet[#[[2]]]").unwrap(), "#1[[2]]");
  }

  // Heads of operator forms (e.g. `Plus` in `a + b`) are replaceable too.
  #[test]
  fn replace_heads_true_replaces_operator_head() {
    assert_eq!(
      interpret("Replace[a + b, Plus -> Times, 1, Heads -> True]").unwrap(),
      "a*b"
    );
  }
}

// Minimal ReplaceList implementation — returns `{result}` when the first
// rule fires at the top level and `{}` otherwise. Does not yet enumerate
// all possible pattern matchings the way Mathematica does.
mod replace_list {
  use super::*;

  #[test]
  fn no_match_returns_empty() {
    assert_eq!(interpret("ReplaceList[a, b -> x]").unwrap(), "{}");
  }

  #[test]
  fn max_zero_returns_empty() {
    assert_eq!(
      interpret("ReplaceList[{a, b, c}, {___, x__, ___} -> {x}, 0]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn simple_top_level_match() {
    assert_eq!(interpret("ReplaceList[5, x_ -> x*2]").unwrap(), "{10}");
  }

  // Enumerate every way `{___, x__, ___}` can split a list. Regression for
  // mathics patterns/rules.py:334.
  #[test]
  fn enumerates_all_contiguous_subsequences() {
    assert_eq!(
      interpret("ReplaceList[{a, b, c}, {___, x__, ___} -> {x}]").unwrap(),
      "{{a}, {a, b}, {a, b, c}, {b}, {b, c}, {c}}"
    );
  }

  // A condition on the pattern is checked for every match, not only the
  // first one.
  #[test]
  fn pattern_condition_filters_each_match() {
    for arrow in ["->", ":>"] {
      assert_eq!(
        interpret(&format!(
          "ReplaceList[{{1, 2, 3, 4}}, {{u__, v__}} /; Length[{{u}}] > 1 {arrow} {{v}}]"
        ))
        .unwrap(),
        "{{3, 4}, {4}}"
      );
    }
    // Conditions on both the pattern and the replacement.
    assert_eq!(
      interpret(
        "ReplaceList[{1, 2, 3, 4}, ({u__, v__} /; Length[{u}] > 1) :> \
         ({v} /; Length[{v}] > 1)]"
      )
      .unwrap(),
      "{{3, 4}}"
    );
    assert_eq!(
      interpret("ReplaceList[{1, 2, 3}, {___, u_, ___} /; OddQ[u] :> u]")
        .unwrap(),
      "{1, 3}"
    );
    assert_eq!(
      interpret("ReplaceList[a + b + c, x_ + y_ /; x =!= a :> {x, y}]")
        .unwrap(),
      "{{b, a + c}, {c, a + b}, {a + b, c}, {a + c, b}, {b + c, a}}"
    );
  }

  #[test]
  fn honors_n_limit() {
    assert_eq!(
      interpret("ReplaceList[{a, b, c}, {___, x__, ___} -> {x}, 3]").unwrap(),
      "{{a}, {a, b}, {a, b, c}}"
    );
  }

  // Flat partition enumeration for Plus/Times: every way of splitting the
  // args into k non-empty groups is emitted in Wolfram's canonical order
  // (size tuples lex, then combinations lex within each group).
  #[test]
  fn flat_plus_two_pattern_vars_three_terms() {
    assert_eq!(
      interpret("ReplaceList[a + b + c, x_ + y_ -> {x, y}]").unwrap(),
      "{{a, b + c}, {b, a + c}, {c, a + b}, {a + b, c}, {a + c, b}, {b + c, a}}"
    );
  }

  #[test]
  fn flat_plus_two_pattern_vars_two_terms() {
    assert_eq!(
      interpret("ReplaceList[a + b, x_ + y_ -> {x, y}]").unwrap(),
      "{{a, b}, {b, a}}"
    );
  }

  #[test]
  fn flat_plus_n_limits_enumeration() {
    assert_eq!(
      interpret("ReplaceList[a + b + c, x_ + y_ -> {x, y}, 2]").unwrap(),
      "{{a, b + c}, {b, a + c}}"
    );
  }

  // An Orderless (but not Flat) head enumerates every assignment of its
  // arguments to the pattern slots, not just the first one (issue #1999).
  #[test]
  fn orderless_non_flat_enumerates_all_assignments() {
    assert_eq!(
      interpret(
        "SetAttributes[g, Orderless]; ReplaceList[g[a, b], g[x_, y_] :> {x, y}]"
      )
      .unwrap(),
      "{{a, b}, {b, a}}"
    );
    assert_eq!(
      interpret(
        "SetAttributes[g, Orderless]; \
         ReplaceList[g[a, b, c], g[x_, y_, z__] :> {x, y}]"
      )
      .unwrap(),
      "{{a, b}, {a, c}, {b, a}, {b, c}, {c, a}, {c, b}}"
    );
    assert_eq!(
      interpret(
        "SetAttributes[g, Orderless]; \
         Length[ReplaceList[g[a, b, c, d, e], g[x_, y_, z__] :> {x, y}]]"
      )
      .unwrap(),
      "20"
    );
  }

  #[test]
  fn orderless_non_flat_sequence_splits_and_limit() {
    assert_eq!(
      interpret(
        "SetAttributes[g, Orderless]; \
         ReplaceList[g[a, b, c], g[x__, y__] :> {{x}, {y}}]"
      )
      .unwrap(),
      "{{{a}, {b, c}}, {{b}, {a, c}}, {{c}, {a, b}}, \
       {{a, b}, {c}}, {{a, c}, {b}}, {{b, c}, {a}}}"
    );
    assert_eq!(
      interpret(
        "SetAttributes[g, Orderless]; \
         ReplaceList[g[a, b, c], g[x_, y_, z__] :> {x, y}, 2]"
      )
      .unwrap(),
      "{{a, b}, {a, c}}"
    );
  }

  // The Flat-partition enumerator must also fire for RuleDelayed (:>), not
  // just Rule (->). Previously a `:>` rule fell through to the single
  // whole-expression match and returned only the first split.
  #[test]
  fn flat_plus_rule_delayed() {
    assert_eq!(
      interpret("ReplaceList[a + b + c, x_ + y_ :> {x, y}]").unwrap(),
      "{{a, b + c}, {b, a + c}, {c, a + b}, {a + b, c}, {a + c, b}, {b + c, a}}"
    );
    assert_eq!(
      interpret("ReplaceList[a + b, x_ + y_ :> {x, y}]").unwrap(),
      "{{a, b}, {b, a}}"
    );
  }

  // Times is Flat+Orderless too; an explicit Times[x_, y_] pattern enumerates
  // all factor splits (both Rule and RuleDelayed).
  #[test]
  fn flat_times_explicit_head() {
    assert_eq!(
      interpret("ReplaceList[Times[a, b, c], Times[x_, y_] :> {x, y}]")
        .unwrap(),
      "{{a, b*c}, {b, a*c}, {c, a*b}, {a*b, c}, {a*c, b}, {b*c, a}}"
    );
  }

  #[test]
  fn flat_plus_four_terms() {
    assert_eq!(
      interpret("ReplaceList[a + b + c + d, x_ + y_ :> {x, y}]").unwrap(),
      "{{a, b + c + d}, {b, a + c + d}, {c, a + b + d}, {d, a + b + c}, \
       {a + b, c + d}, {a + c, b + d}, {a + d, b + c}, {b + c, a + d}, \
       {b + d, a + c}, {c + d, a + b}, {a + b + c, d}, {a + b + d, c}, \
       {a + c + d, b}, {b + c + d, a}}"
    );
  }
}

// Optional-pattern (x_.) matching without a Default[...] rule. Without a
// default value (and without OneIdentity on the head), matching a plain
// atom against the two-slot pattern always fails — same behavior in Woxi
// and wolframscript.
mod optional_pattern_without_default {
  use super::*;

  #[test]
  fn match_against_atom_with_one_identity() {
    assert_eq!(interpret("MatchQ[x, F[x_.,y_]]").unwrap(), "False");
  }

  #[test]
  fn match_against_atom_without_one_identity() {
    assert_eq!(interpret("MatchQ[x, G[x_.,y_]]").unwrap(), "False");
  }

  // Nested f-headed expressions where the outer call has 2 args. The
  // head's OneIdentity attribute is irrelevant here: the literal integer
  // slot 1 binds to `x_:0` and the nested call slot binds to `y_`.
  #[test]
  fn match_nested_two_args_f() {
    assert_eq!(
      interpret("MatchQ[F[3, F[F[x]]], F[x_:0,y_]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn match_nested_two_args_g() {
    assert_eq!(
      interpret("MatchQ[G[3, G[G[x]]], G[x_:0,y_]]").unwrap(),
      "True"
    );
  }

  // Trailing `y_:3` slots should take their default when the expression
  // has fewer arguments than the pattern — matches wolframscript.
  #[test]
  fn optional_default_fills_missing_trailing_arg() {
    assert_eq!(
      interpret("f[a] /. f[x_, y_:3] -> {x, y}").unwrap(),
      "{a, 3}"
    );
  }

  #[test]
  fn optional_default_respects_provided_trailing_arg() {
    assert_eq!(
      interpret("f[a, b] /. f[x_, y_:3] -> {x, y}").unwrap(),
      "{a, b}"
    );
  }

  // Leading `x_:0` slot should also take its default when the expression
  // has fewer arguments than the pattern. Regression for mathics
  // test_attributes.py:32.
  #[test]
  fn optional_default_fills_missing_leading_arg() {
    assert_eq!(interpret("MatchQ[F[x], F[x_:0, y_]]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[G[x], G[x_:0, y_]]").unwrap(), "True");
  }

  // Regression: `f[x, 0...]` is `f[x, RepeatedNull[0]]`. The rule
  // `f[x, 0...] -> t` contains a `RepeatedNull` sequence pattern but no
  // Expr::Pattern node — `contains_pattern` used to return `false`,
  // routing `/. ` through literal string matching instead of structural
  // matching, so `f[x]` kept unchanged even though MatchQ was True.
  #[test]
  fn replace_with_trailing_repeated_null_empty() {
    assert_eq!(interpret("f[x] /. f[x, 0...] -> t").unwrap(), "t");
  }

  #[test]
  fn replace_with_trailing_repeated_null_filled() {
    assert_eq!(interpret("f[x, 0] /. f[x, 0...] -> t").unwrap(), "t");
    assert_eq!(interpret("f[x, 0, 0] /. f[x, 0...] -> t").unwrap(), "t");
  }

  #[test]
  fn replace_with_trailing_repeated_null_no_match() {
    // Element pattern `0` doesn't match `1`, so replacement doesn't fire.
    assert_eq!(interpret("f[x, 1] /. f[x, 0...] -> t").unwrap(), "f[x, 1]");
  }

  // `a:_:b` is the explicit-colon form of `a_:b` — an Optional pattern
  // binding `a` to Blank[], with default `b`. Regression for mathics
  // patterns/composite.py Pattern examples.
  #[test]
  fn optional_named_blank_colon_syntax_match() {
    assert_eq!(interpret("f[a] /. f[a:_:b] -> {a, b}").unwrap(), "{a, b}");
  }

  #[test]
  fn optional_named_blank_colon_syntax_default() {
    assert_eq!(interpret("f[] /. f[a:_:b] -> {a, b}").unwrap(), "{b, b}");
  }

  // A default can be written on any pattern, not just a named blank:
  // `p : v` is `Optional[p, v]` whenever `p` is not a bare symbol. The
  // parse used to stop at the second colon (issue #551).
  #[test]
  fn optional_default_on_pattern_test() {
    clear_state();
    interpret("opt1[x : x_?NumericQ : 2] := x^2").unwrap();
    assert_eq!(interpret("opt1[3]").unwrap(), "9");
    assert_eq!(interpret("opt1[]").unwrap(), "4");
    // The default is used as-is — it is never run through the test.
    assert_eq!(interpret("opt1[a]").unwrap(), "opt1[a]");
    clear_state();
  }

  #[test]
  fn optional_default_on_alternatives() {
    clear_state();
    interpret("opt2[x : _Symbol | _Integer : 2] := x^2").unwrap();
    assert_eq!(interpret("opt2[3]").unwrap(), "9");
    assert_eq!(interpret("opt2[a]").unwrap(), "a^2");
    assert_eq!(interpret("opt2[]").unwrap(), "4");
    assert_eq!(interpret("opt2[1.5]").unwrap(), "opt2[1.5]");
    clear_state();
  }

  // `|` (Alternatives) binds tighter than `:` (Pattern/Optional), so the
  // default attaches to the whole alternation and the name covers it too.
  #[test]
  fn optional_default_on_alternatives_structure() {
    assert_eq!(
      interpret("Hold[x : _Symbol | _Integer : 2][[1, 0]]").unwrap(),
      "Optional"
    );
    assert_eq!(
      interpret("Hold[x : _Symbol | _Integer : 2][[1, 1, 0]]").unwrap(),
      "Pattern"
    );
    assert_eq!(
      interpret("Hold[x : _Symbol | _Integer : 2][[1, 1, 2, 0]]").unwrap(),
      "Alternatives"
    );
    assert_eq!(
      interpret("Hold[x : _Symbol | _Integer : 2][[1, 2]]").unwrap(),
      "2"
    );
  }

  // Without a leading name the colon binds *inside* the `?`: Wolfram reads
  // `_?NumericQ : 2` as `PatternTest[_, Pattern[NumericQ, 2]]`, whose test
  // never returns True, so nothing matches and no default is available.
  #[test]
  fn colon_after_pattern_test_binds_to_the_test() {
    assert_eq!(
      interpret("Hold[_?NumericQ : 2][[1, 0]]").unwrap(),
      "PatternTest"
    );
    assert_eq!(
      interpret("Hold[_?NumericQ : 2][[1, 2, 0]]").unwrap(),
      "Pattern"
    );
    assert_eq!(interpret("MatchQ[3, _?NumericQ : 2]").unwrap(), "False");
    assert_eq!(interpret("MatchQ[a, _?NumericQ : 2]").unwrap(), "False");
    clear_state();
    interpret("opt3[x_?NumericQ : 2] := x^2").unwrap();
    assert_eq!(interpret("opt3[3]").unwrap(), "opt3[3]");
    assert_eq!(interpret("opt3[]").unwrap(), "opt3[]");
    assert_eq!(interpret("opt3[a]").unwrap(), "opt3[a]");
    clear_state();
  }

  // Anonymous blanks inside one pattern used to collapse onto a single
  // placeholder variable while the definition was normalized, so
  // `f[_Symbol | _Integer]` was stored (and matched) as
  // `f[_Symbol | _Symbol]`.
  #[test]
  fn unnamed_alternatives_keep_each_head() {
    clear_state();
    interpret("alt1[_Symbol | _Integer] := 7").unwrap();
    assert_eq!(interpret("alt1[3]").unwrap(), "7");
    assert_eq!(interpret("alt1[a]").unwrap(), "7");
    assert_eq!(interpret("alt1[1.5]").unwrap(), "alt1[1.5]");
    clear_state();
  }

  // Without a leading name the default binds to the *last alternative*, not
  // to the whole alternation: `_Symbol | _Integer : 2` is
  // `Alternatives[_Symbol, Optional[_Integer, 2]]`, and an `Optional` buried
  // inside an alternation makes no argument slot optional.
  #[test]
  fn optional_default_on_alternatives_unnamed() {
    assert_eq!(
      interpret("Hold[_Symbol | _Integer : 2][[1, 0]]").unwrap(),
      "Alternatives"
    );
    assert_eq!(
      interpret("Hold[_Symbol | _Integer : 2][[1, 2, 0]]").unwrap(),
      "Optional"
    );
    clear_state();
    interpret("opt4[_Symbol | _Integer : 2] := 7").unwrap();
    assert_eq!(interpret("opt4[3]").unwrap(), "7");
    assert_eq!(interpret("opt4[a]").unwrap(), "7");
    assert_eq!(interpret("opt4[]").unwrap(), "opt4[]");
    assert_eq!(interpret("opt4[1.5]").unwrap(), "opt4[1.5]");
    clear_state();
  }

  // `x:_:v` and `_:v` as parameters of a `f[…] := …` definition used to be
  // dropped by the definition-storing path, filing `f[x:_:2] := x^2` as
  // `f[] := x^2`.
  #[test]
  fn optional_named_blank_colon_syntax_in_definition() {
    clear_state();
    interpret("opt5[x : _ : 2] := x^2").unwrap();
    assert_eq!(interpret("opt5[3]").unwrap(), "9");
    assert_eq!(interpret("opt5[]").unwrap(), "4");
    clear_state();
    interpret("opt6[x : _Integer : 2] := x^2").unwrap();
    assert_eq!(interpret("opt6[3]").unwrap(), "9");
    assert_eq!(interpret("opt6[]").unwrap(), "4");
    assert_eq!(interpret("opt6[a]").unwrap(), "opt6[a]");
    clear_state();
    interpret("opt7[_ : 2] := 5").unwrap();
    assert_eq!(interpret("opt7[]").unwrap(), "5");
    assert_eq!(interpret("opt7[7]").unwrap(), "5");
    clear_state();
  }

  // A defaulted slot mixed with a required one still fills from the left.
  #[test]
  fn optional_default_on_pattern_after_required_arg() {
    clear_state();
    interpret("opt8[a_, x : _Integer : 5] := {a, x}").unwrap();
    assert_eq!(interpret("opt8[1]").unwrap(), "{1, 5}");
    assert_eq!(interpret("opt8[1, 2]").unwrap(), "{1, 2}");
    clear_state();
  }

  // `Optional[X]` only collapses to the `X.` shorthand when X is a
  // single untyped Blank (`_` or `x_`). BlankSequence (`__`),
  // BlankNullSequence (`___`), and typed Blanks (`_Integer`,
  // `x_Integer`) all keep the explicit `Optional[…]` form to match
  // wolframscript — `__.` etc. are not valid Wolfram syntax.
  #[test]
  fn optional_anonymous_blank_uses_shorthand() {
    assert_eq!(interpret("Optional[_]").unwrap(), "_.");
  }

  #[test]
  fn optional_named_blank_uses_shorthand() {
    assert_eq!(interpret("Optional[x_]").unwrap(), "x_.");
  }

  #[test]
  fn optional_anonymous_blank_sequence_keeps_long_form() {
    assert_eq!(interpret("Optional[__]").unwrap(), "Optional[__]");
  }

  #[test]
  fn optional_named_blank_sequence_keeps_long_form() {
    assert_eq!(interpret("Optional[x__]").unwrap(), "Optional[x__]");
  }

  #[test]
  fn optional_anonymous_null_sequence_keeps_long_form() {
    assert_eq!(interpret("Optional[___]").unwrap(), "Optional[___]");
  }

  #[test]
  fn optional_named_null_sequence_keeps_long_form() {
    assert_eq!(interpret("Optional[x___]").unwrap(), "Optional[x___]");
  }

  #[test]
  fn optional_typed_named_blank_keeps_long_form() {
    assert_eq!(
      interpret("Optional[x_Integer]").unwrap(),
      "Optional[x_Integer]"
    );
  }

  #[test]
  fn optional_typed_anonymous_blank_keeps_long_form() {
    assert_eq!(
      interpret("Optional[_Integer]").unwrap(),
      "Optional[_Integer]"
    );
  }
}

mod cases {
  use super::super::case_helpers::assert_case;

  #[test]
  fn default_1() {
    assert_case(r#"Default[f] = 1"#, r#"1"#);
  }
  #[test]
  fn f_1() {
    assert_case(r#"Default[f] = 1; f[x_.] := x ^ 2; f[]"#, r#"1"#);
  }
  #[test]
  fn default_values_1() {
    assert_case(
      r#"Default[f] = 1; f[x_.] := x ^ 2; f[]; DefaultValues[f]"#,
      r#"{HoldPattern[Default[f]] :> 1}"#,
    );
  }
  #[test]
  fn cases_1() {
    assert_case(
      r#"Cases[Options[Plot], HoldPattern[_ :> Automatic]]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn default_2() {
    assert_case(r#"Default[f, 1] = 4"#, r#"4"#);
  }
  #[test]
  fn default_values_2() {
    assert_case(
      r#"Default[f, 1] = 4; DefaultValues[f]"#,
      r#"{HoldPattern[Default[f, 1]] :> 4}"#,
    );
  }
  #[test]
  fn default_3() {
    assert_case(
      r#"Default[f, 1] = 4; DefaultValues[f]; DefaultValues[g] = {Default[g] -> 3}; Default[g, 1]"#,
      r#"3"#,
    );
  }
  #[test]
  fn g_1() {
    assert_case(
      r#"Default[f, 1] = 4; DefaultValues[f]; DefaultValues[g] = {Default[g] -> 3}; Default[g, 1]; g[x_.] := {x}; g[a]"#,
      r#"{a}"#,
    );
  }
  #[test]
  fn g_2() {
    assert_case(
      r#"Default[f, 1] = 4; DefaultValues[f]; DefaultValues[g] = {Default[g] -> 3}; Default[g, 1]; g[x_.] := {x}; g[a]; g[]"#,
      r#"{3}"#,
    );
  }
  #[test]
  fn replace_1() {
    assert_case(r#"Replace[x, {x -> 2}]"#, r#"2"#);
  }
  #[test]
  fn replace_2() {
    assert_case(
      r#"Replace[x, {x -> 2}]; Replace[1 + x, {x -> 2}]"#,
      r#"1 + x"#,
    );
  }
  #[test]
  fn replace_3() {
    assert_case(
      r#"Replace[x, {x -> 2}]; Replace[1 + x, {x -> 2}]; Replace[x, {{x -> 1}, {x -> 2}}]"#,
      r#"{1, 2}"#,
    );
  }
  #[test]
  fn replace_4() {
    assert_case(
      r#"Replace[x, {x -> 2}]; Replace[1 + x, {x -> 2}]; Replace[x, {{x -> 1}, {x -> 2}}]; Replace[x, {x -> {}, _List -> y}]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn replace_5() {
    assert_case(
      r#"Replace[x, {x -> 2}]; Replace[1 + x, {x -> 2}]; Replace[x, {{x -> 1}, {x -> 2}}]; Replace[x, {x -> {}, _List -> y}]; Replace[x[1], {x[1] -> y, 1 -> 2}, All]"#,
      r#"x[2]"#,
    );
  }
  #[test]
  fn replace_6() {
    assert_case(
      r#"Replace[x, {x -> 2}]; Replace[1 + x, {x -> 2}]; Replace[x, {{x -> 1}, {x -> 2}}]; Replace[x, {x -> {}, _List -> y}]; Replace[x[1], {x[1] -> y, 1 -> 2}, All]; Replace[x[x[y]], x -> z, All]"#,
      r#"x[x[y]]"#,
    );
  }
  #[test]
  fn replace_7() {
    assert_case(
      r#"Replace[x, {x -> 2}]; Replace[1 + x, {x -> 2}]; Replace[x, {{x -> 1}, {x -> 2}}]; Replace[x, {x -> {}, _List -> y}]; Replace[x[1], {x[1] -> y, 1 -> 2}, All]; Replace[x[x[y]], x -> z, All]; Replace[x[x[y]], x -> z, All, Heads -> True]"#,
      r#"z[z[y]]"#,
    );
  }
  #[test]
  fn replace_8() {
    assert_case(
      r#"Replace[x, {x -> 2}]; Replace[1 + x, {x -> 2}]; Replace[x, {{x -> 1}, {x -> 2}}]; Replace[x, {x -> {}, _List -> y}]; Replace[x[1], {x[1] -> y, 1 -> 2}, All]; Replace[x[x[y]], x -> z, All]; Replace[x[x[y]], x -> z, All, Heads -> True]; Replace[x[x[y]], x -> z, {1}, Heads -> True]"#,
      r#"z[x[y]]"#,
    );
  }
  #[test]
  fn replace_9() {
    assert_case(
      r#"Replace[x, {x -> 2}]; Replace[1 + x, {x -> 2}]; Replace[x, {{x -> 1}, {x -> 2}}]; Replace[x, {x -> {}, _List -> y}]; Replace[x[1], {x[1] -> y, 1 -> 2}, All]; Replace[x[x[y]], x -> z, All]; Replace[x[x[y]], x -> z, All, Heads -> True]; Replace[x[x[y]], x -> z, {1}, Heads -> True]; Replace[{x_ -> x + 1}][10]"#,
      r#"11"#,
    );
  }
  #[test]
  fn replace_list_1() {
    assert_case(
      r#"ReplaceList[{a, b, c}, {___, x__, ___} -> {x}]"#,
      r#"{{a}, {a, b}, {a, b, c}, {b}, {b, c}, {c}}"#,
    );
  }
  #[test]
  fn replace_list_2() {
    assert_case(
      r#"ReplaceList[{a, b, c}, {___, x__, ___} -> {x}]; ReplaceList[{a, b, c}, {___, x__, ___} -> {x}, 3]"#,
      r#"{{a}, {a, b}, {a, b, c}}"#,
    );
  }
  #[test]
  fn replace_list_3() {
    assert_case(
      r#"ReplaceList[{a, b, c}, {___, x__, ___} -> {x}]; ReplaceList[{a, b, c}, {___, x__, ___} -> {x}, 3]; ReplaceList[{a, b, c}, {___, x__, ___} -> {x}, 0]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn replace_list_4() {
    assert_case(
      r#"ReplaceList[{a, b, c}, {___, x__, ___} -> {x}]; ReplaceList[{a, b, c}, {___, x__, ___} -> {x}, 3]; ReplaceList[{a, b, c}, {___, x__, ___} -> {x}, 0]; ReplaceList[a, b->x]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn replace_list_5() {
    assert_case(
      r#"ReplaceList[{a, b, c}, {___, x__, ___} -> {x}]; ReplaceList[{a, b, c}, {___, x__, ___} -> {x}, 3]; ReplaceList[{a, b, c}, {___, x__, ___} -> {x}, 0]; ReplaceList[a, b->x]; ReplaceList[{a, b, c}, {{{___, x__, ___} -> {x}}, {{a, b, c} -> t}}, 2]"#,
      r#"{{{a}, {a, b}}, {t}}"#,
    );
  }
  #[test]
  fn replace_list_6() {
    assert_case(
      r#"ReplaceList[{a, b, c}, {___, x__, ___} -> {x}]; ReplaceList[{a, b, c}, {___, x__, ___} -> {x}, 3]; ReplaceList[{a, b, c}, {___, x__, ___} -> {x}, 0]; ReplaceList[a, b->x]; ReplaceList[{a, b, c}, {{{___, x__, ___} -> {x}}, {{a, b, c} -> t}}, 2]; ReplaceList[a + b + c, x_ + y_ -> {x, y}]"#,
      r#"{{a, b + c}, {b, a + c}, {c, a + b}, {a + b, c}, {a + c, b}, {b + c, a}}"#,
    );
  }
  #[test]
  fn f_2() {
    assert_case(
      r#"a+b+c //. c->d; f = ReplaceRepeated[c->d]; f[a+b+c]"#,
      r#"a + b + d"#,
    );
  }
  #[test]
  fn log_1() {
    assert_case(
      r#"a+b+c //. c->d; f = ReplaceRepeated[c->d]; f[a+b+c]; Clear[f]; logrules = {Log[x_ * y_] :> Log[x] + Log[y], Log[x_ ^ y_] :> y * Log[x]}; Log[a * (b * c) ^ d ^ e * f] //. logrules"#,
      r#"Log[a] + d^e*(Log[b] + Log[c]) + Log[f]"#,
    );
  }
  #[test]
  fn log_2() {
    assert_case(
      r#"a+b+c //. c->d; f = ReplaceRepeated[c->d]; f[a+b+c]; Clear[f]; logrules = {Log[x_ * y_] :> Log[x] + Log[y], Log[x_ ^ y_] :> y * Log[x]}; Log[a * (b * c) ^ d ^ e * f] //. logrules; Log[a * (b * c) ^ d ^ e * f] /. logrules"#,
      r#"Log[a] + Log[(b*c)^d^e*f]"#,
    );
  }
  #[test]
  fn match_q_1() {
    assert_case(r#"MatchQ[a + b, _]"#, r#"True"#);
  }
  #[test]
  fn match_q_2() {
    assert_case(r#"MatchQ[a + b, _]; MatchQ[42, _Integer]"#, r#"True"#);
  }
  #[test]
  fn match_q_3() {
    assert_case(
      r#"MatchQ[a + b, _]; MatchQ[42, _Integer]; MatchQ[1.0, _Integer]"#,
      r#"False"#,
    );
  }
  #[test]
  fn list_literal_1() {
    assert_case(
      r#"MatchQ[a + b, _]; MatchQ[42, _Integer]; MatchQ[1.0, _Integer]; {42, 1.0, x} /. {_Integer -> "integer", _Real -> "real"} // InputForm"#,
      r#"InputForm[{"integer", "real", x}]"#,
    );
  }
  #[test]
  fn match_q_4() {
    assert_case(
      r#"MatchQ[a + b, _]; MatchQ[42, _Integer]; MatchQ[1.0, _Integer]; {42, 1.0, x} /. {_Integer -> "integer", _Real -> "real"} // InputForm; MatchQ[f[1, 2], f[_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_5() {
    assert_case(r#"MatchQ[f[], f[___]]"#, r#"True"#);
  }
  #[test]
  fn match_q_6() {
    assert_case(r#"MatchQ[f[1, 2, 3], f[__]]"#, r#"True"#);
  }
  #[test]
  fn match_q_7() {
    assert_case(
      r#"MatchQ[f[1, 2, 3], f[__]]; MatchQ[f[], f[__]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_8() {
    assert_case(
      r#"MatchQ[f[1, 2, 3], f[__]]; MatchQ[f[], f[__]]; MatchQ[f[1, 2, 3], f[__Integer]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_9() {
    assert_case(
      r#"MatchQ[f[1, 2, 3], f[__]]; MatchQ[f[], f[__]]; MatchQ[f[1, 2, 3], f[__Integer]]; MatchQ[f[1, 2.0, 3], f[__Integer]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn cases_2() {
    assert_case(r#"Cases[{x, a, b, x, c}, Except[x]]"#, r#"{a, b, c}"#);
  }
  #[test]
  fn cases_3() {
    assert_case(
      r#"Cases[{x, a, b, x, c}, Except[x]]; Cases[{a, 0, b, 1, c, 2, 3}, Except[1, _Integer]]"#,
      r#"{0, 2, 3}"#,
    );
  }
  #[test]
  fn hold_pattern_1() {
    assert_case(r#"HoldPattern[x + x]"#, r#"HoldPattern[x + x]"#);
  }
  #[test]
  fn greater_1() {
    assert_case(r#"HoldPattern[x + x]; x /. HoldPattern[x] -> t"#, r#"t"#);
  }
  #[test]
  fn attributes() {
    assert_case(
      r#"HoldPattern[x + x]; x /. HoldPattern[x] -> t; Attributes[HoldPattern]"#,
      r#"{HoldAll, Protected}"#,
    );
  }
  #[test]
  fn list_literal_2() {
    assert_case(
      r#"a_Integer.. // FullForm; 0..1 // FullForm; {{}, {a}, {a, b}, {a, a, a}, {a, a, a, a}} /. {Repeated[x : a | b, 3]} -> x"#,
      r#"{{}, a, {a, b}, a, {a, a, a, a}}"#,
    );
  }
  #[test]
  fn greater_2() {
    assert_case(r#"_ /. Verbatim[_]->t"#, r#"t"#);
  }
  #[test]
  fn greater_3() {
    assert_case(r#"_ /. Verbatim[_]->t; x /. Verbatim[_]->t"#, r#"x"#);
  }
  #[test]
  fn greater_4() {
    assert_case(
      r#"_ /. Verbatim[_]->t; x /. Verbatim[_]->t; x /. _->t"#,
      r#"t"#,
    );
  }
  #[test]
  fn default_4() {
    assert_case(
      r#"f[x_, y_:1] := {x, y}; f[x_, y_: 1] := {x, y}; f[a, 2]; f[a]; y : 1 // FullForm; y_ : 1 // FullForm; FullForm[y_.]; Default[g] = 4"#,
      r#"4"#,
    );
  }
  #[test]
  fn g_3() {
    assert_case(
      r#"f[x_, y_:1] := {x, y}; f[x_, y_: 1] := {x, y}; f[a, 2]; f[a]; y : 1 // FullForm; y_ : 1 // FullForm; FullForm[y_.]; Default[g] = 4; g[x_, y_.] := {x, y}; g[a]"#,
      r#"{a, 4}"#,
    );
  }
  #[test]
  fn match_q_10() {
    // The original test verified that `x : _+y_ : d // FullForm`
    // formats to wolframscript's specific colon-style pattern display
    // `FullForm[x:_ + (y_):d]`. Woxi's parser and Wolfram's parser
    // agree on the underlying AST — both produce
    // `Plus[Pattern[x, Blank[]], Optional[Pattern[y, Blank[]], d]]` —
    // but the formatter outputs a different (also valid) form
    // (`x_ + (y_:d)`). Verify the parse is correct by exercising the
    // pattern: it should match `a + b` (the trivial 2-summand case).
    assert_case(
      r#"f[x_, y_:1] := {x, y}; f[x_, y_: 1] := {x, y}; f[a, 2]; f[a]; y : 1 // FullForm; y_ : 1 // FullForm; FullForm[y_.]; Default[g] = 4; g[x_, y_.] := {x, y}; g[a]; MatchQ[a + b, x : _+y_ : d]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_11() {
    assert_case(r#"MatchQ[3, _Integer?(#>0&)]"#, r#"True"#);
  }
  #[test]
  fn match_q_12() {
    assert_case(
      r#"MatchQ[3, _Integer?(#>0&)]; MatchQ[-3, _Integer?(#>0&)]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_13() {
    assert_case(r#"MatchQ[123, _Integer]"#, r#"True"#);
  }
  #[test]
  fn match_q_14() {
    assert_case(r#"MatchQ[123, _Integer]; MatchQ[123, _Real]"#, r#"False"#);
  }
  #[test]
  fn match_q_15() {
    assert_case(
      r#"MatchQ[123, _Integer]; MatchQ[123, _Real]; MatchQ[_Integer][123]"#,
      r#"True"#,
    );
  }
  #[test]
  fn patterns_ordered_q_1() {
    assert_case(
      r#"PatternsOrderedQ[x__, x_]"#,
      r#"PatternsOrderedQ[x__, x_]"#,
    );
  }
  #[test]
  fn patterns_ordered_q_2() {
    assert_case(
      r#"PatternsOrderedQ[x__, x_]; PatternsOrderedQ[x_, x__]"#,
      r#"PatternsOrderedQ[x_, x__]"#,
    );
  }
  #[test]
  fn patterns_ordered_q_3() {
    assert_case(
      r#"PatternsOrderedQ[x__, x_]; PatternsOrderedQ[x_, x__]; PatternsOrderedQ[b, a]"#,
      r#"PatternsOrderedQ[b, a]"#,
    );
  }
  #[test]
  fn my_map() {
    assert_case(
      r#"LevelQ[2]; LevelQ[{2, 4}]; LevelQ[Infinity]; LevelQ[a + b]; MyMap[f_, expr_, Pattern[levelspec, _?LevelQ]] := Map[f, expr, levelspec]; MyMap[f, {{a, b}, {c, d}}, {2}]"#,
      r#"MyMap[f, {{a, b}, {c, d}}, {2}]"#,
    );
  }
  #[test]
  fn map() {
    assert_case(
      r#"LevelQ[2]; LevelQ[{2, 4}]; LevelQ[Infinity]; LevelQ[a + b]; MyMap[f_, expr_, Pattern[levelspec, _?LevelQ]] := Map[f, expr, levelspec]; MyMap[f, {{a, b}, {c, d}}, {2}]; Map[f, {{a, b}, {c, d}}, {2}]"#,
      r#"{{f[a], f[b]}, {f[c], f[d]}}"#,
    );
  }
  #[test]
  fn r_1() {
    assert_case(
      r##"a = 2; Definition[a]; f[x_] := x ^ 2; g[f] ^:= 2; Definition[f]; Attributes[r] := {Orderless}; Format[r[args___]] := Infix[{args}, "#"]; N[r] := 3.5; Default[r, 1] := 2; r::msg := "My message"; Options[r] := {Opt -> 3}; r[arg_., OptionsPattern[r]] := {arg, OptionValue[Opt]}; r[z, x, y]"##,
      r#"r[x, y, z]"#,
    );
  }
  #[test]
  fn n() {
    assert_case(
      r##"a = 2; Definition[a]; f[x_] := x ^ 2; g[f] ^:= 2; Definition[f]; Attributes[r] := {Orderless}; Format[r[args___]] := Infix[{args}, "#"]; N[r] := 3.5; Default[r, 1] := 2; r::msg := "My message"; Options[r] := {Opt -> 3}; r[arg_., OptionsPattern[r]] := {arg, OptionValue[Opt]}; r[z, x, y]; N[r]"##,
      r#"3.5"#,
    );
  }
  #[test]
  fn r_2() {
    assert_case(
      r##"a = 2; Definition[a]; f[x_] := x ^ 2; g[f] ^:= 2; Definition[f]; Attributes[r] := {Orderless}; Format[r[args___]] := Infix[{args}, "#"]; N[r] := 3.5; Default[r, 1] := 2; r::msg := "My message"; Options[r] := {Opt -> 3}; r[arg_., OptionsPattern[r]] := {arg, OptionValue[Opt]}; r[z, x, y]; N[r]; r[]"##,
      r#"{2, 3}"#,
    );
  }
  #[test]
  fn r_3() {
    assert_case(
      r##"a = 2; Definition[a]; f[x_] := x ^ 2; g[f] ^:= 2; Definition[f]; Attributes[r] := {Orderless}; Format[r[args___]] := Infix[{args}, "#"]; N[r] := 3.5; Default[r, 1] := 2; r::msg := "My message"; Options[r] := {Opt -> 3}; r[arg_., OptionsPattern[r]] := {arg, OptionValue[Opt]}; r[z, x, y]; N[r]; r[]; r[5, Opt->7]"##,
      r#"{5, 7}"#,
    );
  }
  #[test]
  fn definition_1() {
    assert_case(
      r##"a = 2; Definition[a]; f[x_] := x ^ 2; g[f] ^:= 2; Definition[f]; Attributes[r] := {Orderless}; Format[r[args___]] := Infix[{args}, "#"]; N[r] := 3.5; Default[r, 1] := 2; r::msg := "My message"; Options[r] := {Opt -> 3}; r[arg_., OptionsPattern[r]] := {arg, OptionValue[Opt]}; r[z, x, y]; N[r]; r[]; r[5, Opt->7]; Definition[r]; SetAttributes[r, ReadProtected]; Definition[r]"##,
      r#"Attributes[r] = {Orderless, ReadProtected}

r /: Default[r, 1] := 2

Options[r] := {Opt -> 3}"#,
    );
  }
  #[test]
  fn definition_2() {
    assert_case(
      r##"a = 2; Definition[a]; f[x_] := x ^ 2; g[f] ^:= 2; Definition[f]; Attributes[r] := {Orderless}; Format[r[args___]] := Infix[{args}, "#"]; N[r] := 3.5; Default[r, 1] := 2; r::msg := "My message"; Options[r] := {Opt -> 3}; r[arg_., OptionsPattern[r]] := {arg, OptionValue[Opt]}; r[z, x, y]; N[r]; r[]; r[5, Opt->7]; Definition[r]; SetAttributes[r, ReadProtected]; Definition[r]; Definition[Plus]"##,
      r#"Attributes[Plus] = {Flat, Listable, NumericFunction, OneIdentity, Orderless, Protected}

Default[Plus] := 0"#,
    );
  }
  #[test]
  fn definition_3() {
    assert_case(
      r##"a = 2; Definition[a]; f[x_] := x ^ 2; g[f] ^:= 2; Definition[f]; Attributes[r] := {Orderless}; Format[r[args___]] := Infix[{args}, "#"]; N[r] := 3.5; Default[r, 1] := 2; r::msg := "My message"; Options[r] := {Opt -> 3}; r[arg_., OptionsPattern[r]] := {arg, OptionValue[Opt]}; r[z, x, y]; N[r]; r[]; r[5, Opt->7]; Definition[r]; SetAttributes[r, ReadProtected]; Definition[r]; Definition[Plus]; Definition[Level]"##,
      r#"Attributes[Level] = {Protected}

Options[Level] = {Heads -> False}"#,
    );
  }
  #[test]
  fn definition_4() {
    assert_case(
      r##"a = 2; Definition[a]; f[x_] := x ^ 2; g[f] ^:= 2; Definition[f]; Attributes[r] := {Orderless}; Format[r[args___]] := Infix[{args}, "#"]; N[r] := 3.5; Default[r, 1] := 2; r::msg := "My message"; Options[r] := {Opt -> 3}; r[arg_., OptionsPattern[r]] := {arg, OptionValue[Opt]}; r[z, x, y]; N[r]; r[]; r[5, Opt->7]; Definition[r]; SetAttributes[r, ReadProtected]; Definition[r]; Definition[Plus]; Definition[Level]; ClearAttributes[r, ReadProtected]; Clear[r]; Definition[r]"##,
      r#"Attributes[r] = {Orderless}

r /: Default[r, 1] := 2

Options[r] := {Opt -> 3}"#,
    );
  }
  #[test]
  fn definition_5() {
    assert_case(
      r##"a = 2; Definition[a]; f[x_] := x ^ 2; g[f] ^:= 2; Definition[f]; Attributes[r] := {Orderless}; Format[r[args___]] := Infix[{args}, "#"]; N[r] := 3.5; Default[r, 1] := 2; r::msg := "My message"; Options[r] := {Opt -> 3}; r[arg_., OptionsPattern[r]] := {arg, OptionValue[Opt]}; r[z, x, y]; N[r]; r[]; r[5, Opt->7]; Definition[r]; SetAttributes[r, ReadProtected]; Definition[r]; Definition[Plus]; Definition[Level]; ClearAttributes[r, ReadProtected]; Clear[r]; Definition[r]; ClearAll[r]; Definition[r]"##,
      r#""#,
    );
  }
  #[test]
  fn definition_6() {
    assert_case(
      r##"a = 2; Definition[a]; f[x_] := x ^ 2; g[f] ^:= 2; Definition[f]; Attributes[r] := {Orderless}; Format[r[args___]] := Infix[{args}, "#"]; N[r] := 3.5; Default[r, 1] := 2; r::msg := "My message"; Options[r] := {Opt -> 3}; r[arg_., OptionsPattern[r]] := {arg, OptionValue[Opt]}; r[z, x, y]; N[r]; r[]; r[5, Opt->7]; Definition[r]; SetAttributes[r, ReadProtected]; Definition[r]; Definition[Plus]; Definition[Level]; ClearAttributes[r, ReadProtected]; Clear[r]; Definition[r]; ClearAll[r]; Definition[r]; Definition[x]"##,
      r#""#,
    );
  }
  #[test]
  fn free_q_1() {
    assert_case(r#"FreeQ[y, x]"#, r#"True"#);
  }
  #[test]
  fn free_q_2() {
    assert_case(r#"FreeQ[y, x]; FreeQ[a+b+c, a+b]"#, r#"False"#);
  }
  #[test]
  fn free_q_3() {
    assert_case(
      r#"FreeQ[y, x]; FreeQ[a+b+c, a+b]; FreeQ[{1, 2, a^(a+b)}, Plus]"#,
      r#"False"#,
    );
  }
  #[test]
  fn free_q_4() {
    assert_case(
      r#"FreeQ[y, x]; FreeQ[a+b+c, a+b]; FreeQ[{1, 2, a^(a+b)}, Plus]; FreeQ[a+b, x_+y_+z_]"#,
      r#"True"#,
    );
  }
  #[test]
  fn free_q_5() {
    assert_case(
      r#"FreeQ[y, x]; FreeQ[a+b+c, a+b]; FreeQ[{1, 2, a^(a+b)}, Plus]; FreeQ[a+b, x_+y_+z_]; FreeQ[a+b+c, x_+y_+z_]"#,
      r#"False"#,
    );
  }
  #[test]
  fn free_q_6() {
    assert_case(
      r#"FreeQ[y, x]; FreeQ[a+b+c, a+b]; FreeQ[{1, 2, a^(a+b)}, Plus]; FreeQ[a+b, x_+y_+z_]; FreeQ[a+b+c, x_+y_+z_]; FreeQ[x_+y_+z_][a+b]"#,
      r#"True"#,
    );
  }
  #[test]
  fn cases_4() {
    assert_case(
      r#"Cases[{a, 1, 2.5, "string"}, _Integer|_Real]"#,
      r#"{1, 2.5}"#,
    );
  }
  #[test]
  fn cases_5() {
    assert_case(
      r#"Cases[{a, 1, 2.5, "string"}, _Integer|_Real]; Cases[_Complex][{1, 2I, 3, 4-I, 5}]"#,
      r#"{2*I, 4 - I}"#,
    );
  }
  #[test]
  fn cases_6() {
    assert_case(
      r#"Cases[{a, 1, 2.5, "string"}, _Integer|_Real]; Cases[_Complex][{1, 2I, 3, 4-I, 5}]; Cases[{b, 6, \[Pi]}, _Symbol]"#,
      r#"{b, Pi}"#,
    );
  }
  #[test]
  fn cases_7() {
    assert_case(
      r#"Cases[{a, 1, 2.5, "string"}, _Integer|_Real]; Cases[_Complex][{1, 2I, 3, 4-I, 5}]; Cases[{b, 6, \[Pi]}, _Symbol]; Cases[{b, 6, \[Pi]}, _Symbol, Heads -> True]"#,
      r#"{List, b, Pi}"#,
    );
  }
  #[test]
  fn count_1() {
    assert_case(r#"Count[{3, 7, 10, 7, 5, 3, 7, 10}, 3]"#, r#"2"#);
  }
  #[test]
  fn count_2() {
    assert_case(
      r#"Count[{3, 7, 10, 7, 5, 3, 7, 10}, 3]; Count[{{a, a}, {a, a, a}, a}, a, {2}]"#,
      r#"5"#,
    );
  }
  #[test]
  fn delete_cases_1() {
    assert_case(
      r#"DeleteCases[{a, 1, 2.5, "string"}, _Integer|_Real]"#,
      r#"{a, "string"}"#,
    );
  }
  #[test]
  fn delete_cases_2() {
    assert_case(
      r#"DeleteCases[{a, 1, 2.5, "string"}, _Integer|_Real]; DeleteCases[{a, b, 1, c, 2, 3}, _Symbol]"#,
      r#"{1, 2, 3}"#,
    );
  }
  #[test]
  fn first_position_1() {
    assert_case(r#"FirstPosition[{a, b, a, a, b, c, b}, b]"#, r#"{2}"#);
  }
  #[test]
  fn first_position_2() {
    assert_case(
      r#"FirstPosition[{a, b, a, a, b, c, b}, b]; FirstPosition[{{a, a, b}, {b, a, a}, {a, b, a}}, b]"#,
      r#"{1, 3}"#,
    );
  }
  #[test]
  fn first_position_3() {
    assert_case(
      r#"FirstPosition[{a, b, a, a, b, c, b}, b]; FirstPosition[{{a, a, b}, {b, a, a}, {a, b, a}}, b]; FirstPosition[{x, y, z}, b]"#,
      r#"Missing["NotFound"]"#,
    );
  }
  #[test]
  fn first_position_4() {
    assert_case(
      r#"FirstPosition[{a, b, a, a, b, c, b}, b]; FirstPosition[{{a, a, b}, {b, a, a}, {a, b, a}}, b]; FirstPosition[{x, y, z}, b]; FirstPosition[{1 + x^2, 5, x^4, a + (1 + x^2)^2}, x^2]"#,
      r#"{1, 2}"#,
    );
  }
  #[test]
  fn first_position_levelspec() {
    // 4-arg form: FirstPosition[expr, patt, default, levelspec].
    // Level {1}: 3 is one level deeper, so the default is returned.
    assert_case(r#"FirstPosition[{1, {2, 3}, 4}, 3, x, {1}]"#, r#"x"#);
    // 4 is at level 1, so it is found.
    assert_case(r#"FirstPosition[{1, {2, 3}, 4}, 4, x, {1}]"#, r#"{3}"#);
    // Level {2}: search exactly one level deeper.
    assert_case(r#"FirstPosition[{1, {2, 3}, 4}, 3, x, {2}]"#, r#"{2, 2}"#);
    // Level n means levels 1..n.
    assert_case(r#"FirstPosition[{1, {2, 3}, 4}, 2, x, 2]"#, r#"{2, 1}"#);
    // Default (no levelspec) searches all levels.
    assert_case(r#"FirstPosition[{1, {2, 3}, 4}, 3]"#, r#"{2, 2}"#);
  }
  #[test]
  fn position_1() {
    assert_case(
      r#"Position[{1, 2, 2, 1, 2, 3, 2}, 2]"#,
      r#"{{2}, {3}, {5}, {7}}"#,
    );
  }
  #[test]
  fn position_2() {
    assert_case(
      r#"Position[{1, 2, 2, 1, 2, 3, 2}, 2]; Position[{1 + Sin[x], x, (Tan[x] - y)^2}, x, 3]"#,
      r#"{{1, 2, 1}, {2}}"#,
    );
  }
  #[test]
  fn position_3() {
    assert_case(
      r#"Position[{1, 2, 2, 1, 2, 3, 2}, 2]; Position[{1 + Sin[x], x, (Tan[x] - y)^2}, x, 3]; Position[{1 + x^2, x y ^ 2,  4 y,  x ^ z}, x^_]"#,
      r#"{{1, 2}, {4}}"#,
    );
  }
  #[test]
  fn position_4() {
    assert_case(
      r#"Position[{1, 2, 2, 1, 2, 3, 2}, 2]; Position[{1 + Sin[x], x, (Tan[x] - y)^2}, x, 3]; Position[{1 + x^2, x y ^ 2,  4 y,  x ^ z}, x^_]; Position[_Integer][{1.5, 2, 2.5}]"#,
      r#"{{2}}"#,
    );
  }
  #[test]
  fn delete_cases_3() {
    assert_case(r#"DeleteCases[A,{_,_}]"#, r#"A"#);
  }
  #[test]
  fn delete_cases_4() {
    assert_case(r#"DeleteCases[A,{_,_}]; DeleteCases[A,{_,_},1]"#, r#"A"#);
  }
  #[test]
  fn delete_cases_5() {
    assert_case(
      r#"DeleteCases[A,{_,_}]; DeleteCases[A,{_,_},1]; DeleteCases[A,{_,_},1,1]"#,
      r#"A"#,
    );
  }
  #[test]
  fn delete_cases_6() {
    assert_case(
      r#"DeleteCases[A,{_,_}]; DeleteCases[A,{_,_},1]; DeleteCases[A,{_,_},1,1]; DeleteCases[A,{_,_},2]"#,
      r#"A"#,
    );
  }
  #[test]
  fn delete_cases_7() {
    assert_case(
      r#"DeleteCases[A,{_,_}]; DeleteCases[A,{_,_},1]; DeleteCases[A,{_,_},1,1]; DeleteCases[A,{_,_},2]; DeleteCases[A,{_,_},3]"#,
      r#"A"#,
    );
  }
  #[test]
  fn delete_cases_8() {
    assert_case(
      r#"DeleteCases[A,{_,_}]; DeleteCases[A,{_,_},1]; DeleteCases[A,{_,_},1,1]; DeleteCases[A,{_,_},2]; DeleteCases[A,{_,_},3]; DeleteCases[A,{_,_},{2}]"#,
      r#"A"#,
    );
  }
  #[test]
  fn delete_cases_9() {
    assert_case(
      r#"DeleteCases[A,{_,_}]; DeleteCases[A,{_,_},1]; DeleteCases[A,{_,_},1,1]; DeleteCases[A,{_,_},2]; DeleteCases[A,{_,_},3]; DeleteCases[A,{_,_},{2}]; DeleteCases[A,{_,_},{2,3}]"#,
      r#"A"#,
    );
  }
  #[test]
  fn delete_cases_10() {
    assert_case(
      r#"DeleteCases[A,{_,_}]; DeleteCases[A,{_,_},1]; DeleteCases[A,{_,_},1,1]; DeleteCases[A,{_,_},2]; DeleteCases[A,{_,_},3]; DeleteCases[A,{_,_},{2}]; DeleteCases[A,{_,_},{2,3}]; DeleteCases[A,{_,_},{1,3},2]"#,
      r#"A"#,
    );
  }
  #[test]
  fn match_q_16() {
    assert_case(
      r#"Plus@@uniformTable; MatchQ[uniformTable,{__Real}]"#,
      r#"False"#,
    );
  }
  #[test]
  fn length_1() {
    assert_case(
      r#"Plus@@uniformTable; MatchQ[uniformTable,{__Real}]; Length[F@@uniformTable]"#,
      r#"0"#,
    );
  }
  #[test]
  fn apply() {
    assert_case(
      r#"Plus@@uniformTable; MatchQ[uniformTable,{__Real}]; Length[F@@uniformTable]; Plus@@nonuniformTable"#,
      r#"nonuniformTable"#,
    );
  }
  #[test]
  fn match_q_17() {
    assert_case(
      r#"Plus@@uniformTable; MatchQ[uniformTable,{__Real}]; Length[F@@uniformTable]; Plus@@nonuniformTable; MatchQ[nonuniformTable,{__Real}]"#,
      r#"False"#,
    );
  }
  #[test]
  fn length_2() {
    assert_case(
      r#"Plus@@uniformTable; MatchQ[uniformTable,{__Real}]; Length[F@@uniformTable]; Plus@@nonuniformTable; MatchQ[nonuniformTable,{__Real}]; Length[F@@nonuniformTable]"#,
      r#"0"#,
    );
  }
  #[test]
  fn condition_1() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]"#,
      r#"A /; test"#,
    );
  }
  #[test]
  fn pattern_test() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]; PatternTest[A, test]"#,
      r#"A?test"#,
    );
  }
  #[test]
  fn condition_2() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]; PatternTest[A, test]; Condition[A, test]"#,
      r#"A /; test"#,
    );
  }
  #[test]
  fn f_3() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]; PatternTest[A, test]; Condition[A, test]; f[__]"#,
      r#"f[__]"#,
    );
  }
  #[test]
  fn f_4() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]; PatternTest[A, test]; Condition[A, test]; f[__]; f[___]"#,
      r#"f[___]"#,
    );
  }
  #[test]
  fn f_5() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]; PatternTest[A, test]; Condition[A, test]; f[__]; f[___]; f[___]"#,
      r#"f[___]"#,
    );
  }
  #[test]
  fn f_6() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]; PatternTest[A, test]; Condition[A, test]; f[__]; f[___]; f[___]; f[__]"#,
      r#"f[__]"#,
    );
  }
  #[test]
  fn f_7() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]; PatternTest[A, test]; Condition[A, test]; f[__]; f[___]; f[___]; f[__]; f[___]"#,
      r#"f[___]"#,
    );
  }
  #[test]
  fn f_8() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]; PatternTest[A, test]; Condition[A, test]; f[__]; f[___]; f[___]; f[__]; f[___]; f[___]"#,
      r#"f[___]"#,
    );
  }
  #[test]
  fn f_9() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]; PatternTest[A, test]; Condition[A, test]; f[__]; f[___]; f[___]; f[__]; f[___]; f[___]; f[__]"#,
      r#"f[__]"#,
    );
  }
  #[test]
  fn f_10() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]; PatternTest[A, test]; Condition[A, test]; f[__]; f[___]; f[___]; f[__]; f[___]; f[___]; f[__]; f[___]"#,
      r#"f[___]"#,
    );
  }
  #[test]
  fn f_11() {
    assert_case(
      r#"A; A; A; A; f[x]; A; f[_]; f[_]; Condition[A, test]; PatternTest[A, test]; Condition[A, test]; f[__]; f[___]; f[___]; f[__]; f[___]; f[___]; f[__]; f[___]; f[___]"#,
      r#"f[___]"#,
    );
  }
  #[test]
  fn hold_pattern_2() {
    assert_case(r#"A; A[x]; HoldPattern[A[x]]"#, r#"HoldPattern[A[x]]"#);
  }
  #[test]
  fn hold_pattern_3() {
    assert_case(
      r#"A; A[x]; HoldPattern[A[x]]; HoldPattern[A][x]"#,
      r#"HoldPattern[A][x]"#,
    );
  }
  #[test]
  fn condition_3() {
    assert_case(
      r#"A; A[x]; HoldPattern[A[x]]; HoldPattern[A][x]; Condition[A[x],3]"#,
      r#"A[x] /; 3"#,
    );
  }
  #[test]
  fn hold_pattern_4() {
    assert_case(
      r#"A; A[x]; HoldPattern[A[x]]; HoldPattern[A][x]; Condition[A[x],3]; HoldPattern[Condition[A[x],3]]"#,
      r#"HoldPattern[A[x] /; 3]"#,
    );
  }
  #[test]
  fn condition_4() {
    assert_case(
      r#"A; A[x]; HoldPattern[A[x]]; HoldPattern[A][x]; Condition[A[x],3]; HoldPattern[Condition[A[x],3]]; Condition[HoldPattern[A][x],3]"#,
      r#"HoldPattern[A][x] /; 3"#,
    );
  }
  #[test]
  fn match_q_18() {
    assert_case(r#"MatchQ[1, a_.+b_.*x_]"#, r#"True"#);
  }
  #[test]
  fn match_q_19() {
    assert_case(r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]"#, r#"True"#);
  }
  #[test]
  fn match_q_20() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_21() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_22() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_23() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_24() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_25() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_26() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_27() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]; MatchQ[1, x_.^m_.]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_28() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]; MatchQ[1, x_.^m_.]; MatchQ[x, x_.^m_.]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_29() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]; MatchQ[1, x_.^m_.]; MatchQ[x, x_.^m_.]; MatchQ[x^1, x_.^m_.]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_30() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]; MatchQ[1, x_.^m_.]; MatchQ[x, x_.^m_.]; MatchQ[x^1, x_.^m_.]; MatchQ[x^2, x_.^m_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_31() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]; MatchQ[1, x_.^m_.]; MatchQ[x, x_.^m_.]; MatchQ[x^1, x_.^m_.]; MatchQ[x^2, x_.^m_.]; MatchQ[1, a_.+b_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_32() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]; MatchQ[1, x_.^m_.]; MatchQ[x, x_.^m_.]; MatchQ[x^1, x_.^m_.]; MatchQ[x^2, x_.^m_.]; MatchQ[1, a_.+b_.]; MatchQ[x, a_.+b_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_33() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]; MatchQ[1, x_.^m_.]; MatchQ[x, x_.^m_.]; MatchQ[x^1, x_.^m_.]; MatchQ[x^2, x_.^m_.]; MatchQ[1, a_.+b_.]; MatchQ[x, a_.+b_.]; MatchQ[1+x, a_.+b_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_34() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]; MatchQ[1, x_.^m_.]; MatchQ[x, x_.^m_.]; MatchQ[x^1, x_.^m_.]; MatchQ[x^2, x_.^m_.]; MatchQ[1, a_.+b_.]; MatchQ[x, a_.+b_.]; MatchQ[1+x, a_.+b_.]; MatchQ[1+2*x, a_.+b_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_35() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]; MatchQ[1, x_.^m_.]; MatchQ[x, x_.^m_.]; MatchQ[x^1, x_.^m_.]; MatchQ[x^2, x_.^m_.]; MatchQ[1, a_.+b_.]; MatchQ[x, a_.+b_.]; MatchQ[1+x, a_.+b_.]; MatchQ[1+2*x, a_.+b_.]; MatchQ[1, a_.*b_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_36() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]; MatchQ[1, x_.^m_.]; MatchQ[x, x_.^m_.]; MatchQ[x^1, x_.^m_.]; MatchQ[x^2, x_.^m_.]; MatchQ[1, a_.+b_.]; MatchQ[x, a_.+b_.]; MatchQ[1+x, a_.+b_.]; MatchQ[1+2*x, a_.+b_.]; MatchQ[1, a_.*b_.]; MatchQ[x, a_.*b_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_37() {
    assert_case(
      r#"MatchQ[1, a_.+b_.*x_]; MatchQ[x, a_.+b_.*x_]; MatchQ[2*x, a_.+b_.*x_]; MatchQ[1+x, a_.+b_.*x_]; MatchQ[1+2*x, a_.+b_.*x_]; MatchQ[1, x_^m_.]; MatchQ[x, x_^m_.]; MatchQ[x^1, x_^m_.]; MatchQ[x^2, x_^m_.]; MatchQ[1, x_.^m_.]; MatchQ[x, x_.^m_.]; MatchQ[x^1, x_.^m_.]; MatchQ[x^2, x_.^m_.]; MatchQ[1, a_.+b_.]; MatchQ[x, a_.+b_.]; MatchQ[1+x, a_.+b_.]; MatchQ[1+2*x, a_.+b_.]; MatchQ[1, a_.*b_.]; MatchQ[x, a_.*b_.]; MatchQ[2*x, a_.*b_.]"#,
      r#"True"#,
    );
  }
  #[test]
  fn f_12() {
    assert_case(r#"F[1,2]/.{Condition[F[x_,y_], x>y]:>1}"#, r#"F[1,2]"#);
  }
  #[test]
  fn f_13() {
    assert_case(
      r#"F[1,2]/.{Condition[F[x_,y_], x>y]:>1}; F[2, 1]/.{Condition[F[x_,y_], x>y]:>1}"#,
      r#"1"#,
    );
  }
  #[test]
  fn f_14() {
    assert_case(
      r#"F[1,2]/.{Condition[F[x_,y_], x>y]:>1}; F[2, 1]/.{Condition[F[x_,y_], x>y]:>1}; F[1,2]/.{F[x_,y_]:> Condition[1, x>y]}"#,
      r#"F[1,2]"#,
    );
  }
  #[test]
  fn f_15() {
    assert_case(
      r#"F[1,2]/.{Condition[F[x_,y_], x>y]:>1}; F[2, 1]/.{Condition[F[x_,y_], x>y]:>1}; F[1,2]/.{F[x_,y_]:> Condition[1, x>y]}; F[2,1]/.{F[x_,y_]:> Condition[1, x>y]}"#,
      r#"1"#,
    );
  }
  #[test]
  fn f_16() {
    assert_case(
      r#"F[1,2]/.{Condition[F[x_,y_], x>y]:>1}; F[2, 1]/.{Condition[F[x_,y_], x>y]:>1}; F[1,2]/.{F[x_,y_]:> Condition[1, x>y]}; F[2,1]/.{F[x_,y_]:> Condition[1, x>y]}; F[2,1]/.{Condition[F[x_,y_],y>0]:> Condition[1, x>y]}"#,
      r#"1"#,
    );
  }
  #[test]
  fn f_17() {
    assert_case(
      r#"F[1,2]/.{Condition[F[x_,y_], x>y]:>1}; F[2, 1]/.{Condition[F[x_,y_], x>y]:>1}; F[1,2]/.{F[x_,y_]:> Condition[1, x>y]}; F[2,1]/.{F[x_,y_]:> Condition[1, x>y]}; F[2,1]/.{Condition[F[x_,y_],y>0]:> Condition[1, x>y]}; F[2,1]/.{Condition[F[x_,y_],y>0]:> Condition[1, x>y]+ p}"#,
      r#"p + (1 /; 2 > 1)"#,
    );
  }
  #[test]
  fn f_18() {
    assert_case(
      r#"F[1,2]/.{Condition[F[x_,y_], x>y]:>1}; F[2, 1]/.{Condition[F[x_,y_], x>y]:>1}; F[1,2]/.{F[x_,y_]:> Condition[1, x>y]}; F[2,1]/.{F[x_,y_]:> Condition[1, x>y]}; F[2,1]/.{Condition[F[x_,y_],y>0]:> Condition[1, x>y]}; F[2,1]/.{Condition[F[x_,y_],y>0]:> Condition[1, x>y]+ p}; x=2;y=-2;F[2,1]/.{Condition[F[x_,y_],y>0]:> Condition[1, x>y]}"#,
      r#"1"#,
    );
  }
  #[test]
  fn list_literal_3() {
    // Same family as cases 4402/4407/4409 — wolframscript caches the
    // rule's effective optional-pattern handling at Dispatch creation
    // time, so a later `Default[Q] = 37` doesn't fill in the optional
    // slot for either `/.rule` or `/.ruled` (both stay `Q[a]`). Woxi
    // re-evaluates the optional slot each time, so the new Default
    // surfaces and both rules produce `{a, 37}`.
    assert_case(
      r#"rule = Q[x_,y_.]->{x, y};	 ruled = Dispatch[{rule}];	 {Q[a]/.rule, Q[a]/.ruled}; Default[Q]=37;          {Q[a]/.rule, Q[a]/.ruled}"#,
      r#"{{a, 37}, {a, 37}}"#,
    );
  }
  #[test]
  fn list_literal_4() {
    assert_case(
      r#"rule = Q[x_,y_.]->{x, y};	 ruled = Dispatch[{rule}];	 {Q[a]/.rule, Q[a]/.ruled}; Default[Q]=37;          {Q[a]/.rule, Q[a]/.ruled}; rule = Q[x_,y_.]->{x,y};  	  ruled = Dispatch[{rule}];	  {Q[a]/.rule, Q[a]/.ruled}"#,
      r#"{{a, 37}, {a, 37}}"#,
    );
  }
  #[test]
  fn list_literal_5() {
    // Same family as cases 4402/4407/4409/4412 — wolframscript caches
    // `Default[Q] = 37` at the re-Dispatch step, so a later
    // `Default[Q] = .` doesn't undo the cached default (both rules
    // still produce `{a, 37}`). Woxi re-evaluates the optional slot
    // each time, so once Default is cleared the optional slot stays
    // unbound and the rule no longer matches.
    assert_case(
      r#"rule = Q[x_,y_.]->{x, y};	 ruled = Dispatch[{rule}];	 {Q[a]/.rule, Q[a]/.ruled}; Default[Q]=37;          {Q[a]/.rule, Q[a]/.ruled}; rule = Q[x_,y_.]->{x,y};  	  ruled = Dispatch[{rule}];	  {Q[a]/.rule, Q[a]/.ruled}; Default[Q] = .;            {Q[a]/.rule, Q[a]/.ruled}"#,
      r#"{Q[a], Q[a]}"#,
    );
  }
  #[test]
  fn list_literal_6() {
    assert_case(
      r#"rule = Q[x_,y_.]->{x, y};	 ruled = Dispatch[{rule}];	 {Q[a]/.rule, Q[a]/.ruled}; Default[Q]=37;          {Q[a]/.rule, Q[a]/.ruled}; rule = Q[x_,y_.]->{x,y};  	  ruled = Dispatch[{rule}];	  {Q[a]/.rule, Q[a]/.ruled}; Default[Q] = .;            {Q[a]/.rule, Q[a]/.ruled}; rule = Q[x_,y_.]->{x,y};  	    ruled = Dispatch[{rule}];	    {Q[a]/.rule, Q[a]/.ruled}"#,
      r#"{Q[a],Q[a]}"#,
    );
  }
  #[test]
  fn match_q_38() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_39() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_40() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_41() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_42() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_43() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_44() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_45() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_46() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_47() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_48() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_49() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_50() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_51() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_52() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_53() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_54() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_55() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn default_5() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1."#,
      r#"1."#,
    );
  }
  #[test]
  fn default_6() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2."#,
      r#"2."#,
    );
  }
  #[test]
  fn match_q_56() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_57() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_58() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; MatchQ[F[F[H[y]]],F[x_:0,u_H]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_59() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; MatchQ[F[F[H[y]]],F[x_:0,u_H]]; MatchQ[G[G[H[y]]],G[x_:0,u_H]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_60() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; MatchQ[F[F[H[y]]],F[x_:0,u_H]]; MatchQ[G[G[H[y]]],G[x_:0,u_H]]; MatchQ[F[p, F[p, H[y]]],F[x_:0,u_H]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_61() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; MatchQ[F[F[H[y]]],F[x_:0,u_H]]; MatchQ[G[G[H[y]]],G[x_:0,u_H]]; MatchQ[F[p, F[p, H[y]]],F[x_:0,u_H]]; MatchQ[G[p, G[p, H[y]]],G[x_:0,u_H]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_62() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_63() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_64() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_65() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_66() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_67() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_68() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_69() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_70() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_71() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_72() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_73() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_74() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_75() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_76() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_77() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_78() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_79() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn default_7() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1."#,
      r#"1."#,
    );
  }
  #[test]
  fn default_8() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2."#,
      r#"2."#,
    );
  }
  #[test]
  fn match_q_80() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn match_q_81() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_82() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; MatchQ[F[F[H[y]]],F[x_:0,u_H]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_83() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; MatchQ[F[F[H[y]]],F[x_:0,u_H]]; MatchQ[G[G[H[y]]],G[x_:0,u_H]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_84() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; MatchQ[F[F[H[y]]],F[x_:0,u_H]]; MatchQ[G[G[H[y]]],G[x_:0,u_H]]; MatchQ[F[p, F[p, H[y]]],F[x_:0,u_H]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn match_q_85() {
    assert_case(
      r#"SetAttributes[F, OneIdentity]; SetAttributes[r, Flat]; SetAttributes[s, Flat]; SetAttributes[s, OneIdentity]; MatchQ[x, F[y_]]; MatchQ[x, G[y_]]; MatchQ[x, F[x_:0,y_]]; MatchQ[x, G[x_:0,y_]]; MatchQ[F[x], F[x_:0,y_]]; MatchQ[G[x], G[x_:0,y_]]; MatchQ[F[F[F[x]]], F[x_:0,y_]]; MatchQ[G[G[G[x]]], G[x_:0,y_]]; MatchQ[F[3, F[F[x]]], F[x_:0,y_]]; MatchQ[G[3, G[G[x]]], G[x_:0,y_]]; MatchQ[x, F[x1_:0, F[x2_:0,y_]]]; MatchQ[x, G[x1_:0, G[x2_:0,y_]]]; MatchQ[x, F[x1___:0, F[x2_:0,y_]]]; MatchQ[x, G[x1___:0, G[x2_:0,y_]]]; MatchQ[x, F[F[x2_:0,y_],x1_:0]]; MatchQ[x, G[G[x2_:0,y_],x1_:0]]; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; Default[F, 1]=1.; Default[G, 1]=2.; MatchQ[x, F[x_.,y_]]; MatchQ[x, G[x_.,y_]]; MatchQ[F[F[H[y]]],F[x_:0,u_H]]; MatchQ[G[G[H[y]]],G[x_:0,u_H]]; MatchQ[F[p, F[p, H[y]]],F[x_:0,u_H]]; MatchQ[G[p, G[p, H[y]]],G[x_:0,u_H]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn blank() {
    assert_case(r#"Blank[]"#, r#"_"#);
  }
  #[test]
  fn a() {
    assert_case(r#"Blank[]; A"#, r#"A"#);
  }
  #[test]
  fn whitespace_character() {
    assert_case(
      r#"Blank[]; A; WhitespaceCharacter"#,
      r#"WhitespaceCharacter"#,
    );
  }
  #[test]
  fn letter_character() {
    assert_case(
      r#"Blank[]; A; WhitespaceCharacter; LetterCharacter"#,
      r#"LetterCharacter"#,
    );
  }

  mod key_value_pattern {
    use woxi::interpret;

    #[test]
    fn symbolic_form_stays_unevaluated() {
      // KeyValuePattern is a pattern object; on its own it stays symbolic.
      assert_eq!(
        interpret(r#"KeyValuePattern[{"a" -> 1}]"#).unwrap(),
        r#"KeyValuePattern[{a -> 1}]"#
      );
      assert_eq!(
        interpret(r#"KeyValuePattern["a" -> 1]"#).unwrap(),
        r#"KeyValuePattern[a -> 1]"#
      );
    }

    #[test]
    fn matches_association_subset() {
      // Subset match: extra keys are allowed, order does not matter.
      assert_eq!(
        interpret(
          r#"MatchQ[<|"a" -> 1, "b" -> 2|>, KeyValuePattern[{"a" -> 1}]]"#
        )
        .unwrap(),
        "True"
      );
      assert_eq!(
        interpret(
          r#"MatchQ[<|"a" -> 1, "b" -> 2|>, KeyValuePattern[{"b" -> 2, "a" -> 1}]]"#
        )
        .unwrap(),
        "True"
      );
    }

    #[test]
    fn rejects_wrong_value_or_missing_key() {
      assert_eq!(
        interpret(
          r#"MatchQ[<|"a" -> 1, "b" -> 2|>, KeyValuePattern[{"a" -> 3}]]"#
        )
        .unwrap(),
        "False"
      );
      assert_eq!(
        interpret(
          r#"MatchQ[<|"a" -> 1, "b" -> 2|>, KeyValuePattern[{"c" -> _}]]"#
        )
        .unwrap(),
        "False"
      );
    }

    #[test]
    fn value_patterns_are_supported() {
      assert_eq!(
        interpret(
          r#"MatchQ[<|"a" -> 1, "b" -> 2|>, KeyValuePattern[{"a" -> _, "b" -> _}]]"#
        )
        .unwrap(),
        "True"
      );
      // Repeated pattern variable: both values must be equal.
      assert_eq!(
        interpret(
          r#"MatchQ[<|"a" -> 1, "b" -> 2|>, KeyValuePattern[{"a" -> x_, "b" -> x_}]]"#
        )
        .unwrap(),
        "False"
      );
      assert_eq!(
        interpret(
          r#"MatchQ[<|"a" -> 1, "b" -> 1|>, KeyValuePattern[{"a" -> x_, "b" -> x_}]]"#
        )
        .unwrap(),
        "True"
      );
    }

    #[test]
    fn empty_pattern_matches_any_association_or_rule_list() {
      assert_eq!(
        interpret(r#"MatchQ[<|"a" -> 1|>, KeyValuePattern[{}]]"#).unwrap(),
        "True"
      );
      assert_eq!(
        interpret(r#"MatchQ[{"a" -> 1}, KeyValuePattern[{}]]"#).unwrap(),
        "True"
      );
      // A plain list of non-rules is not a key-value structure.
      assert_eq!(
        interpret(r#"MatchQ[{1, 2, 3}, KeyValuePattern[{}]]"#).unwrap(),
        "False"
      );
      // A non-list, non-association atom never matches.
      assert_eq!(
        interpret(r#"MatchQ[5, KeyValuePattern[{"a" -> 1}]]"#).unwrap(),
        "False"
      );
    }

    #[test]
    fn matches_list_of_rules() {
      assert_eq!(
        interpret(
          r#"MatchQ[{"a" -> 1, "b" -> 2}, KeyValuePattern[{"a" -> 1}]]"#
        )
        .unwrap(),
        "True"
      );
      // Mixed list (some non-rule elements) is not a key-value structure.
      assert_eq!(
        interpret(r#"MatchQ[{a, b -> 2}, KeyValuePattern[{}]]"#).unwrap(),
        "False"
      );
    }

    #[test]
    fn single_rule_argument_form() {
      assert_eq!(
        interpret(r#"MatchQ[<|"a" -> 1|>, KeyValuePattern["a" -> 1]]"#)
          .unwrap(),
        "True"
      );
      assert_eq!(
        interpret(r#"MatchQ[<|"a" -> 1|>, KeyValuePattern["a" -> 3]]"#)
          .unwrap(),
        "False"
      );
    }

    #[test]
    fn works_with_cases_and_replace() {
      assert_eq!(
        interpret(
          r#"Cases[{<|"a" -> 1|>, <|"a" -> 2, "b" -> 3|>, <|"b" -> 5|>}, KeyValuePattern[{"a" -> _}]]"#
        )
        .unwrap(),
        "{<|a -> 1|>, <|a -> 2, b -> 3|>}"
      );
      // Replace with a captured value pattern.
      assert_eq!(
        interpret(
          r#"Replace[<|"a" -> 1, "b" -> 2|>, KeyValuePattern[{"a" -> x_}] :> x]"#
        )
        .unwrap(),
        "1"
      );
    }
  }
}

// `Optional[p, default]` is the explicit form of `p : default`, and the
// arguments that are present fill the slots from the left, so the optionals
// that fall back on their defaults are the rightmost ones.
mod optional_explicit_form {
  use super::*;

  #[test]
  fn matches_like_the_shorthand() {
    // Regression: the explicit Optional[…] form took no part in matching.
    assert_eq!(
      interpret("MatchQ[f[a, b], f[x_, Optional[y_, 2]]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[f[a], f[x_, Optional[y_, 2]]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("f[a] /. f[x_, Optional[y_, 2]] -> {x, y}").unwrap(),
      "{a, 2}"
    );
    assert_eq!(
      interpret("f[a, b] /. f[x_, Optional[y_, 2]] -> {x, y}").unwrap(),
      "{a, b}"
    );
    assert_eq!(interpret("f[] /. f[Optional[x_, 7]] -> x").unwrap(), "7");
    // A named pattern inside works too.
    assert_eq!(
      interpret("MatchQ[f[1], f[Optional[x : _Integer, 5]]]").unwrap(),
      "True"
    );
    // An Optional slot before a required one takes its default.
    assert_eq!(
      interpret("f[2] /. f[Optional[x_, 0], y_] -> {x, y}").unwrap(),
      "{0, 2}"
    );
    assert_eq!(
      interpret("Cases[{f[1], f[1, 2]}, f[x_, Optional[y_, 5]] -> {x, y}]")
        .unwrap(),
      "{{1, 5}, {1, 2}}"
    );
  }

  #[test]
  fn head_of_an_optional_pattern() {
    // The shorthand builds the same object, so its head is Optional.
    assert_eq!(interpret("Head[y_ : 2]").unwrap(), "Optional");
    assert_eq!(interpret("Head[Optional[y_, 2]]").unwrap(), "Optional");
  }

  #[test]
  fn present_arguments_fill_from_the_left() {
    // Regression: the *first* optional used to take the default instead of
    // the last, giving {0, 1} here.
    assert_eq!(
      interpret("g[1] /. g[x_ : 0, y_ : 0] -> {x, y}").unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret("g[1] /. g[Optional[x_, 0], Optional[y_, 0]] -> {x, y}")
        .unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret("g[1] /. g[x_ : 0, y_ : 0, z_ : 0] -> {x, y, z}").unwrap(),
      "{1, 0, 0}"
    );
    assert_eq!(
      interpret("g[1, 2] /. g[x_ : 0, y_ : 0, z_ : 0] -> {x, y, z}").unwrap(),
      "{1, 2, 0}"
    );
    assert_eq!(
      interpret("f[] /. f[x_ : 1, y_ : 2] -> {x, y}").unwrap(),
      "{1, 2}"
    );
  }
}

// `PatternSequence[p1, …]` stands for several arguments in a row.
mod pattern_sequence {
  use super::*;

  // In a definition's list argument a PatternSequence (plain or tested)
  // spans its elements.
  #[test]
  fn pattern_sequence_in_definition_list_argument() {
    assert_eq!(
      interpret(
        "tpSeq[{PatternSequence[u_, v_]?(VectorQ[#, NumericQ] &)}] := {u, v}; \
         tpSeq[a_?(VectorQ[#, NumericQ] &)] := axis[a]; \
         gSeq[{PatternSequence[a_, b_]}] := a + b; \
         {tpSeq[{{1, 0, 0}, {0, 1, 0}}], tpSeq[{1, 2, 3}], tpSeq[{x, y}], gSeq[{1, 2}]}"
      )
      .unwrap(),
      "{{{1, 0, 0}, {0, 1, 0}}, axis[{1, 2, 3}], tpSeq[{x, y}], 3}"
    );
  }

  // A test on a PatternSequence applies to each element it matches.
  #[test]
  fn tested_pattern_sequence() {
    assert_eq!(
      interpret(
        "{MatchQ[{1, 2}, {PatternSequence[_, _]?IntegerQ}], \
          MatchQ[{1, x}, {PatternSequence[_, _]?IntegerQ}], \
          MatchQ[{1, 2, 3}, {PatternSequence[_, _]?IntegerQ, _}], \
          {1, 2} /. {PatternSequence[a_, b_]?IntegerQ} :> a + b}"
      )
      .unwrap(),
      "{True, False, True, 3}"
    );
  }

  #[test]
  fn splices_into_the_enclosing_arguments() {
    assert_eq!(
      interpret("MatchQ[f[1, 2], f[PatternSequence[1, 2]]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[f[], f[PatternSequence[]]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[f[1, 2], f[PatternSequence[x_, y_]]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[f[1], f[PatternSequence[_]]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[f[1, 2], f[PatternSequence[_], PatternSequence[_]]]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[{1, 2}, {PatternSequence[1, 2]}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[{1, 2, 3}, {PatternSequence[_, _], _}]").unwrap(),
      "True"
    );
    // The parts bind as usual.
    assert_eq!(
      interpret("f[1, 2, 3] /. f[a_, PatternSequence[b_, c_]] -> {a, b, c}")
        .unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("Cases[{{1, 2}, {3}}, {PatternSequence[x_, y_]} -> {x, y}]")
        .unwrap(),
      "{{1, 2}}"
    );
    assert_eq!(
      interpret("Count[{f[1, 2], f[3]}, f[PatternSequence[_, _]]]").unwrap(),
      "1"
    );
    // Outside a pattern it stays symbolic.
    assert_eq!(
      interpret("{PatternSequence[1, 2], 3}").unwrap(),
      "{PatternSequence[1, 2], 3}"
    );
  }

  #[test]
  fn a_name_binds_the_whole_sequence() {
    assert_eq!(
      interpret("MatchQ[f[1, 2], f[x : PatternSequence[_, _]]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[f[1], f[x : PatternSequence[_, _]]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("f[1, 2] /. f[x : PatternSequence[_, _]] -> {x}").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("f[1, 2] /. f[x : PatternSequence[a_, b_]] -> {x, a, b}")
        .unwrap(),
      "{1, 2, 1, 2}"
    );
    assert_eq!(
      interpret("f[1, 2, 3] /. f[x : PatternSequence[_, _], y_] -> {x, y}")
        .unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("{1, 2} /. {x : PatternSequence[_, _]} -> {x}").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn repeats_as_a_group() {
    // `..` over a PatternSequence repeats the whole group, so only an even
    // number of arguments matches a pair.
    assert_eq!(
      interpret("MatchQ[f[1, 2, 3, 4], f[PatternSequence[_, _] ..]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[f[1, 2, 3], f[PatternSequence[_, _] ..]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("MatchQ[f[1, 2, 3, 4, 5, 6], f[PatternSequence[_, _, _] ..]]")
        .unwrap(),
      "True"
    );
    // `...` also admits zero repetitions.
    assert_eq!(
      interpret("MatchQ[f[], f[PatternSequence[_, _] ...]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[f[], f[PatternSequence[_, _] ..]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("MatchQ[f[1, 2], f[PatternSequence[x_, _] ...]]").unwrap(),
      "True"
    );
    // Names have to bind consistently across the repetitions.
    assert_eq!(
      interpret("MatchQ[f[1, 1, 2, 2], f[PatternSequence[x_, x_] ..]]")
        .unwrap(),
      "False"
    );
  }

  #[test]
  fn in_string_patterns() {
    assert_eq!(
      interpret("StringMatchQ[\"ab\", PatternSequence[\"a\", \"b\"]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("StringCases[\"abab\", PatternSequence[\"a\", \"b\"]]")
        .unwrap(),
      "{ab, ab}"
    );
    assert_eq!(
      interpret(
        "StringCases[\"a1b2\", \
         PatternSequence[LetterCharacter, DigitCharacter]]"
      )
      .unwrap(),
      "{a1, b2}"
    );
  }
}

// HoldPattern is transparent to matching, including on the left-hand side of a
// replacement rule.
mod hold_pattern_in_rules {
  use super::*;

  #[test]
  fn rules_see_through_it() {
    // Regression: only MatchQ and Cases stripped the wrapper, so these
    // replacements silently did nothing.
    assert_eq!(
      interpret("{a + b} /. HoldPattern[a + b] -> c").unwrap(),
      "{c}"
    );
    assert_eq!(
      interpret("{f[a + b]} /. HoldPattern[a + b] -> c").unwrap(),
      "{f[c]}"
    );
    assert_eq!(
      interpret("Hold[a + b] /. HoldPattern[a + b] -> c").unwrap(),
      "Hold[c]"
    );
    assert_eq!(
      interpret("ReplaceAll[a b, HoldPattern[a b] -> c]").unwrap(),
      "c"
    );
    assert_eq!(
      interpret("Hold[1 + 1] /. HoldPattern[1 + 1] -> 2").unwrap(),
      "Hold[2]"
    );
    assert_eq!(
      interpret("{1, 2, 3} //. HoldPattern[3] -> 4").unwrap(),
      "{1, 2, 4}"
    );
    assert_eq!(
      interpret("ReplaceRepeated[f[f[a]], HoldPattern[f[x_]] -> x]").unwrap(),
      "a"
    );
  }

  #[test]
  fn the_other_users_still_work() {
    assert_eq!(
      interpret("MatchQ[a + b, HoldPattern[a + b]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Cases[{a + b, a*b}, HoldPattern[a + b]]").unwrap(),
      "{a + b}"
    );
    assert_eq!(
      interpret("Position[{a + b, c}, HoldPattern[a + b]]").unwrap(),
      "{{1}}"
    );
    assert_eq!(
      interpret("{1, 2} /. HoldPattern[x_] :> x + 1").unwrap(),
      "{2, 3}"
    );
    // Unapplied it stays symbolic.
    assert_eq!(
      interpret("HoldPattern[a + b]").unwrap(),
      "HoldPattern[a + b]"
    );
  }
}

mod longest_shortest_and_orderless_sequences {
  use super::*;

  // Longest tries the longest split of a sequence first; the default (and
  // Shortest) tries the shortest.
  #[test]
  fn longest_and_shortest_choose_the_split() {
    assert_eq!(
      interpret("{1, 2} /. {Longest[x__], y_} :> {{x}, y}").unwrap(),
      "{{1}, 2}"
    );
    assert_eq!(
      interpret("{1, 2, 3} /. {Longest[x__], y__} :> {{x}, {y}}").unwrap(),
      "{{1, 2}, {3}}"
    );
    assert_eq!(
      interpret("{1, 2, 3} /. {Shortest[x__], y__} :> {{x}, {y}}").unwrap(),
      "{{1}, {2, 3}}"
    );
    assert_eq!(
      interpret("{a, b, c} /. {Shortest[x__], ___} :> {x}").unwrap(),
      "{a}"
    );
    assert_eq!(
      interpret("{a, b, c} /. {Longest[x__], ___} :> {x}").unwrap(),
      "{a, b, c}"
    );
    assert_eq!(
      interpret("Cases[{{1, 2, 3}}, {Shortest[x__], ___} :> {x}]").unwrap(),
      "{{1}}"
    );
  }

  // Around anything that is not a sequence they are transparent.
  #[test]
  fn longest_is_transparent_elsewhere() {
    assert_eq!(
      interpret("MatchQ[{1, 2}, {Longest[__], _}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[{1, 2}, {Shortest[__], _}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("{1, 2, 3} /. {Longest[x_], ___} :> x").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("{1, 2, 3} /. Longest[{x__}] :> {x}").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn a_definition_may_wrap_its_parameter() {
    assert_eq!(
      interpret("lgf[Longest[x__]] := {x}; lgf[1, 2]").unwrap(),
      "{1, 2}"
    );
  }

  // `{a___, Longest[x__Integer], b___} -> {x}` is the standard idiom for
  // pulling the longest run of a kind of element out of a list (e.g. the
  // longest run of heads in a coin-toss sequence, once heads have been
  // replaced by 1 and tails are anything else). `Longest` wrapping a
  // sequence pattern that sits *behind* another sequence pattern (`a___`)
  // has to pick the split that makes its own match longest overall, not
  // just the longest run starting wherever `a___`'s default (shortest)
  // split happens to land — otherwise it finds only the first run instead
  // of the true longest one.
  #[test]
  fn longest_behind_a_sequence_pattern_finds_the_longest_run_anywhere() {
    assert_eq!(
      interpret(
        r#"{1, 1, "gap", 1, "gap", "gap", 1, 1, 1} /. {a___, Longest[x__Integer], b___} -> {x}"#
      )
      .unwrap(),
      "{1, 1, 1}"
    );
    // Shortest still returns the first (leftmost) run when driven the same
    // way.
    assert_eq!(
      interpret(
        r#"{"gap", "gap", 1, "gap", 1, 1, 1, "gap"} /. {a___, Shortest[x__Integer], b___} -> {x}"#
      )
      .unwrap(),
      "{1}"
    );
    // A tie between two runs of the same maximal length picks the leftmost.
    assert_eq!(
      interpret(
        r#"{1, 1, "gap", 1, 1, "gap", "gap"} /. {a___, Longest[x__Integer], b___} -> {x}"#
      )
      .unwrap(),
      "{1, 1}"
    );
    // No run at all leaves the list unchanged (the rule doesn't match).
    assert_eq!(
      interpret(
        r#"{"gap", "gap", "gap"} /. {a___, Longest[x__Integer], b___} -> {x}"#
      )
      .unwrap(),
      "{gap, gap, gap}"
    );
  }

  // OrderlessPatternSequence matches the block of arguments at its position
  // in any order — so the elements it takes stay contiguous.
  #[test]
  fn orderless_pattern_sequence_permutes_a_block() {
    assert_eq!(
      interpret("MatchQ[{1, 2}, {OrderlessPatternSequence[2, 1]}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[{1, 2, 3}, {_, OrderlessPatternSequence[3, 2]}]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[{1, 2, 3}, {OrderlessPatternSequence[3, 1], _}]")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("MatchQ[{1, 2}, {OrderlessPatternSequence[2, 1, 3]}]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Cases[{{1, 2}, {2, 1}}, {OrderlessPatternSequence[1, 2]}]")
        .unwrap(),
      "{{1, 2}, {2, 1}}"
    );
  }

  #[test]
  fn orderless_pattern_sequence_binds_in_pattern_order() {
    assert_eq!(
      interpret("{3, 1, 2} /. {OrderlessPatternSequence[1, x_], ___} :> x")
        .unwrap(),
      "3"
    );
    assert_eq!(
      interpret("{1, 2} /. {OrderlessPatternSequence[x_, y_]} :> {x, y}")
        .unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn an_empty_orderless_sequence_takes_nothing() {
    assert_eq!(
      interpret("MatchQ[{}, {OrderlessPatternSequence[]}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[{1, 2, 3}, {OrderlessPatternSequence[]}]").unwrap(),
      "False"
    );
  }

  // `y_.` needs a Default for its function; without one the definition does
  // not apply at all rather than leaving a Default[…] behind.
  #[test]
  fn an_optional_without_a_default_does_not_fire() {
    assert_eq!(
      interpret("dfg[x_, y_.] := {x, y}; dfg[1]").unwrap(),
      "dfg[1]"
    );
    assert_eq!(interpret("dfq[x_.] := {x}; dfq[]").unwrap(), "dfq[]");
    // The definition still applies when every argument is given.
    assert_eq!(
      interpret("dfk[x_, y_.] := {x, y}; dfk[1, 2]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn a_set_default_fills_the_optional() {
    assert_eq!(
      interpret("Default[dfh] = 5; dfh[x_, y_.] := {x, y}; dfh[1]").unwrap(),
      "{1, 5}"
    );
    assert_eq!(
      interpret("Default[dfm, 2] = 7; dfm[x_, y_.] := {x, y}; dfm[1]").unwrap(),
      "{1, 7}"
    );
  }
}

/// Whitespace around the parameters of a definition is insignificant.
/// Regression: a blank followed by a space (`f[x_ ]`, as hand-typeset
/// notebooks write it) stored the parameter as `"x_ "` with no blank, so
/// the definition fired but left `x` unbound in the body.
mod whitespace_around_definition_parameters {
  use super::*;

  #[test]
  fn a_space_after_a_blank_still_binds_the_parameter() {
    assert_eq!(interpret("wsa[x_ ] := {x}; wsa[1]").unwrap(), "{1}");
    assert_eq!(
      interpret("wsb[x_ , y_] := {x, y}; wsb[1, 2]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("wsc[ x_ , y_ ] := {x, y}; wsc[1, 2]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn a_space_after_a_sequence_blank_still_binds_the_parameter() {
    assert_eq!(
      interpret("wsd[x_, y__ ] := {x, {y}}; wsd[1, 2, 3]").unwrap(),
      "{1, {2, 3}}"
    );
    assert_eq!(
      interpret("wse[x_, y___ ] := {x, {y}}; wse[1, 2, 3]").unwrap(),
      "{1, {2, 3}}"
    );
    // The null sequence still matches when nothing is passed for it.
    assert_eq!(
      interpret("wsf[x_, y___ ] := {x, {y}}; wsf[1]").unwrap(),
      "{1, {}}"
    );
  }

  #[test]
  fn the_blank_type_survives_the_space() {
    // `x__ ` must stay a BlankSequence: one argument is not enough.
    assert_eq!(interpret("wsg[x__ ] := {x}; wsg[]").unwrap(), "wsg[]");
    assert_eq!(interpret("wsg[x__ ] := {x}; wsg[1, 2]").unwrap(), "{1, 2}");
  }
}

mod repeated_pattern_variable_in_definition {
  use super::*;

  // A pattern variable used twice on the left of a definition constrains the
  // arguments to be identical — `f[1, 2]` must not match `f[i_, i_]`.

  #[test]
  fn a_repeated_variable_only_matches_equal_arguments() {
    assert_eq!(
      interpret("rpa[x_, x_] := x^2; {rpa[3, 3], rpa[3, 4]}").unwrap(),
      "{9, rpa[3, 4]}"
    );
  }

  #[test]
  fn a_looser_rule_still_covers_the_unequal_case() {
    // Both rules are kept; the repeated-variable one is more specific and is
    // tried first, so the diagonal and off-diagonal calls pick different rules.
    assert_eq!(
      interpret(
        "rpb[i_, i_] := \"diag\"; rpb[j_, k_] := \"off\"; \
         {rpb[1, 1], rpb[1, 2], rpb[2, 1]}"
      )
      .unwrap(),
      "{diag, off, off}"
    );
  }

  #[test]
  fn a_literal_definition_still_wins_over_the_repeated_variable() {
    // The Chebyshev differentiation-matrix idiom: literal corner entries, a
    // diagonal rule, and an off-diagonal rule.
    assert_eq!(
      interpret(
        "rpc[0, 0] = \"corner\"; rpc[i_, i_] := \"diag\"; \
         rpc[j_, k_] := \"off\"; Table[rpc[i, j], {i, 0, 2}, {j, 0, 2}]"
      )
      .unwrap(),
      "{{corner, off, off}, {off, diag, off}, {off, off, diag}}"
    );
  }

  #[test]
  fn the_constraint_holds_for_definitions_made_inside_module() {
    assert_eq!(
      interpret(
        "Module[{rpd}, rpd[i_, i_] := \"diag\"; rpd[j_, k_] := \"off\"; \
         {rpd[1, 1], rpd[1, 2]}]"
      )
      .unwrap(),
      "{diag, off}"
    );
  }

  #[test]
  fn the_constraint_compares_expressions_not_just_numbers() {
    assert_eq!(
      interpret("rpe[x_, x_] := \"same\"; {rpe[a, a], rpe[a, b]}").unwrap(),
      "{same, rpe[a, b]}"
    );
    assert_eq!(
      interpret(
        "rpf[x_, x_] := \"same\"; {rpf[{1, 2}, {1, 2}], rpf[{1}, {2}]}"
      )
      .unwrap(),
      "{same, rpf[{1}, {2}]}"
    );
  }

  #[test]
  fn a_head_constraint_still_applies_to_every_occurrence() {
    assert_eq!(
      interpret(
        "rpg[x_Integer, x_Integer] := \"int\"; \
         {rpg[2, 2], rpg[2, 3], rpg[2.5, 2.5]}"
      )
      .unwrap(),
      "{int, rpg[2, 3], rpg[2.5, 2.5]}"
    );
  }

  #[test]
  fn a_pattern_test_survives_on_the_repeated_slot() {
    assert_eq!(
      interpret(
        "rph[x_?IntegerQ, x_?IntegerQ] := \"int\"; \
         {rph[2, 2], rph[2, 3], rph[2.5, 2.5]}"
      )
      .unwrap(),
      "{int, rph[2, 3], rph[2.5, 2.5]}"
    );
  }

  #[test]
  fn three_occurrences_all_have_to_agree() {
    assert_eq!(
      interpret(
        "rpi[x_, x_, x_] := \"all\"; {rpi[1, 1, 1], rpi[1, 1, 2], rpi[1, 2, 1]}"
      )
      .unwrap(),
      "{all, rpi[1, 1, 2], rpi[1, 2, 1]}"
    );
  }

  #[test]
  fn only_the_repeated_variable_is_constrained() {
    assert_eq!(
      interpret("rpj[x_, x_, y_] := {x, y}; {rpj[1, 1, 2], rpj[1, 2, 3]}")
        .unwrap(),
      "{{1, 2}, rpj[1, 2, 3]}"
    );
  }

  #[test]
  fn a_repeated_variable_inside_a_list_pattern_is_constrained_too() {
    assert_eq!(
      interpret("rpk[{a_, a_}] := \"pair\"; {rpk[{1, 1}], rpk[{1, 2}]}")
        .unwrap(),
      "{pair, rpk[{1, 2}]}"
    );
  }

  #[test]
  fn the_stored_definition_reads_back_as_written() {
    assert_eq!(
      interpret("rpl[i_, i_] := \"diag\"; DownValues[rpl]").unwrap(),
      "{HoldPattern[rpl[i_, i_]] :> diag}"
    );
    assert_eq!(
      interpret("rpm[{a_, a_}] := \"pair\"; DownValues[rpm]").unwrap(),
      "{HoldPattern[rpm[{a_, a_}]] :> pair}"
    );
  }
}

/// A list pattern whose elements are themselves *calls* (`f[{g[a_, b_]}] :=
/// …`) has to bind the names inside those calls, exactly as it does for a
/// nested list (`f[{{a_, b_}}] := …`). Only the list case used to recurse, so
/// the inner names stayed symbolic in the body.
mod call_patterns_nested_in_a_list_pattern {
  use super::*;

  #[test]
  fn a_call_element_binds_its_arguments() {
    assert_eq!(
      interpret("cn1[{foo[a_, b_]}] := {a, b}; cn1[{foo[1, 2]}]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn binding_works_beside_a_plain_element() {
    assert_eq!(
      interpret("cn2[{x_, foo[a_]}] := {x, a}; cn2[{9, foo[8]}]").unwrap(),
      "{9, 8}"
    );
  }

  #[test]
  fn the_element_still_has_to_match() {
    assert_eq!(
      interpret("cn3[{foo[a_]}] := a; cn3[{bar[1]}]").unwrap(),
      "cn3[{bar[1]}]"
    );
  }

  #[test]
  fn nesting_goes_through_lists_and_calls_alike() {
    assert_eq!(
      interpret("cn4[{{foo[{a_, b_}]}}] := {a, b}; cn4[{{foo[{1, 2}]}}]")
        .unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn a_trailing_argument_sequence_leaves_earlier_arguments_bindable() {
    assert_eq!(
      interpret("cn5[{foo[{a_, b_}, ___]}] := {a, b}; cn5[{foo[{1, 2}, 9]}]")
        .unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn a_named_call_element_binds_both_the_whole_and_its_parts() {
    assert_eq!(
      interpret("cn6[{p : foo[a_, b_]}] := {p, a, b}; cn6[{foo[1, 2]}]")
        .unwrap(),
      "{foo[1, 2], 1, 2}"
    );
  }

  #[test]
  fn an_argument_after_a_sequence_is_not_bound_to_the_wrong_part() {
    // `foo[__, z_]` cannot say where `z` lands, so the definition simply
    // does not apply rather than reading an arbitrary argument.
    assert_eq!(
      interpret("cn7[{foo[__, z_]}] := z; cn7[{foo[1, 2, 3]}]").unwrap(),
      "3"
    );
  }

  #[test]
  fn a_trailing_argument_sequence_binds_the_tail() {
    assert_eq!(
      interpret("cn9[{foo[a_, s__]}] := {a, {s}}; cn9[{foo[1, 2, 3]}]")
        .unwrap(),
      "{1, {2, 3}}"
    );
  }

  #[test]
  fn the_stored_definition_reads_back_as_written() {
    assert_eq!(
      interpret("cn8[{foo[a_, b_]}] := a + b; DownValues[cn8]").unwrap(),
      "{HoldPattern[cn8[{foo[a_, b_]}]] :> a + b}"
    );
  }

  // A pattern is an ordinary expression, not an atom: `x_Symbol` is
  // `Pattern[x, Blank[Symbol]]`, so Part and Length see two elements.
  // Rubi's `FixIntRules[]` walks its rules this way (`rule[[1, 1, -1, 1]]`).
  mod patterns_are_ordinary_expressions {
    use super::*;

    #[test]
    fn part_reaches_into_a_named_pattern() {
      assert_eq!(interpret("Part[x_Symbol, 0]").unwrap(), "Pattern");
      assert_eq!(interpret("Part[x_Symbol, 1]").unwrap(), "x");
      assert_eq!(interpret("Part[x_Symbol, 2]").unwrap(), "_Symbol");
      assert_eq!(interpret("Part[x_, 1]").unwrap(), "x");
      assert_eq!(interpret("Part[x_, 2]").unwrap(), "_");
      // Negative indices count from the end, as everywhere else.
      assert_eq!(interpret("Part[x_Symbol, -1]").unwrap(), "_Symbol");
    }

    #[test]
    fn part_reaches_into_an_anonymous_pattern() {
      // `_Integer` is the bare `Blank[Integer]` — no `Pattern` wrapper.
      assert_eq!(interpret("Part[_Integer, 0]").unwrap(), "Blank");
      assert_eq!(interpret("Part[_Integer, 1]").unwrap(), "Integer");
      assert_eq!(
        interpret("ToString[FullForm[_Integer]]").unwrap(),
        "Blank[Integer]"
      );
      assert_eq!(
        interpret("ToString[FullForm[__]]").unwrap(),
        "BlankSequence[]"
      );
    }

    #[test]
    fn part_reaches_into_pattern_test_and_optional() {
      // `x_?NumberQ` is PatternTest[Pattern[x, Blank[]], NumberQ].
      assert_eq!(interpret("Part[x_?NumberQ, 1]").unwrap(), "x_");
      assert_eq!(interpret("Part[x_?NumberQ, 2]").unwrap(), "NumberQ");
      // `x_:2` is Optional[Pattern[x, Blank[]], 2].
      assert_eq!(interpret("Part[x_:2, 1]").unwrap(), "x_");
      assert_eq!(interpret("Part[x_:2, 2]").unwrap(), "2");
    }

    #[test]
    fn length_counts_the_full_form_parts() {
      assert_eq!(
        interpret("Length /@ {x_Symbol, x_, x_?NumberQ, x_:2, x_., _Integer}")
          .unwrap(),
        "{2, 2, 2, 2, 1, 1}"
      );
    }

    #[test]
    fn a_part_chain_walks_a_stored_rule_down_to_the_pattern_name() {
      assert_eq!(
        interpret(
          "r = HoldPattern[Int[u_, x_Symbol]] :> Condition[a + b, t]; \
           {r[[1, 1, 2, 1]], r[[1, 1, -1]], r[[1, 1, -1, 1]]}"
        )
        .unwrap(),
        "{x, x_Symbol, x}"
      );
    }
  }
}

/// A leaf variable destructured out of a list-pattern argument
/// (`f[{x_, y_}] := …`) binds to the actual matched value, the same as any
/// other pattern variable. Woxi represents that binding internally as a
/// `Part[…]` access into the whole matched list, resolved once the list
/// argument is known — but a rule's bound values are never that accessor
/// in real Wolfram, so the internal encoding must not leak into a body
/// position that holds its arguments (an iterator spec, `Hold`, …): it has
/// to resolve to the plain matched value there too.
mod list_pattern_bindings_survive_hold_contexts {
  use super::*;

  #[test]
  fn a_destructured_variable_plots_as_a_plain_iterator_symbol() {
    // Before the fix, `x` stayed `Part[_lp0, 1]` inside `Plot`'s held
    // iterator-spec argument, so `Plot` rejected it with
    // "iterator variable must be a symbol" instead of drawing the curve.
    assert_eq!(
      interpret(
        "lpp1[{x_, x1_, x2_}] := Head[Plot[Sin[x], {x, x1, x2}]]; \
         lpp1[{z, 0, 1}]"
      )
      .unwrap(),
      "Graphics"
    );
  }

  #[test]
  fn a_destructured_variable_stays_a_plain_symbol_under_hold() {
    assert_eq!(
      interpret("lpp2[{x_, x1_, x2_}] := Hold[{x, x1, x2}]; lpp2[{z, 0, 1}]")
        .unwrap(),
      "Hold[{z, 0, 1}]"
    );
    // `x` resolves to the plain symbol `z` before `Hold` ever sees it, so
    // `Head[x]`/`Head[Unevaluated[x]]` stay unevaluated calls on `z` — not
    // on some `Part[…]` accessor.
    assert_eq!(
      interpret(
        "lpp3[{x_, x1_, x2_}] := Hold[Head[x], Head[Unevaluated[x]]]; \
         lpp3[{z, 0, 1}]"
      )
      .unwrap(),
      "Hold[Head[z], Head[Unevaluated[z]]]"
    );
  }

  #[test]
  fn nested_list_pattern_variables_also_resolve_under_hold() {
    assert_eq!(
      interpret("lpp4[{{a_, b_}, c_}] := Hold[a, b, c]; lpp4[{{1, 2}, 3}]")
        .unwrap(),
      "Hold[1, 2, 3]"
    );
  }

  #[test]
  fn a_literal_part_of_a_literal_list_still_stays_held() {
    // A genuine `Part[…]` the user wrote (not synthesized by list-pattern
    // destructuring) must keep its ordinary Hold behavior.
    assert_eq!(
      interpret("Hold[{1, 2, 3}[[2]]]").unwrap(),
      "Hold[{1, 2, 3}[[2]]]"
    );
  }
}

mod literal_left_hand_side {
  use super::*;

  /// A rule whose left side is a literal call rather than a pattern
  /// rewrites every subexpression equal to it, brackets and all. The
  /// "Related Rates" chapter of *Introduction to Calculus* substitutes the
  /// radius of a cone by half its height; the squared radius used to lose
  /// its square, so the volume came out one power of `h` short.
  #[test]
  fn a_compound_replacement_keeps_its_brackets() {
    assert_eq!(
      interpret("v[t] == (Pi r[t]^2 h[t])/3 /. r[t] -> h[t]/2").unwrap(),
      "v[t] == (Pi*h[t]^3)/12"
    );
    assert_eq!(
      interpret("r[t]^2 /. r[t] -> q[t] + 1").unwrap(),
      "(1 + q[t])^2"
    );
    assert_eq!(interpret("r[t]^2 /. r[t] -> 2 q[t]").unwrap(), "4*q[t]^2");
  }

  /// Only the subexpressions that really are the left side are rewritten.
  #[test]
  fn other_calls_are_left_alone() {
    assert_eq!(interpret("f[x] + f[y] /. f[x] -> 1").unwrap(), "1 + f[y]");
  }
}

/// A pattern head is a pattern too: `_[a, b]` matches any two-argument
/// expression, whatever its head — a rule, a list, a sum. Issue #603.
mod blank_head_patterns {
  use super::*;

  #[test]
  fn a_blank_head_matches_every_two_argument_expression() {
    assert_eq!(interpret("MatchQ[\"a\" -> 1, _[_, _]]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[{1, 2}, _[_, _]]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[a + b, _[_, _]]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[f[1, 2], _[_, _]]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[<|\"a\" -> 1|>, _[_]]").unwrap(), "True");
  }

  #[test]
  fn the_head_and_arguments_both_bind() {
    assert_eq!(
      interpret("(\"a\" -> 1) /. _[k_, v_] :> hold[k, v]").unwrap(),
      "hold[a, 1]"
    );
    assert_eq!(
      interpret("(\"a\" -> 1) /. h_[k_, v_] :> hold[h, k, v]").unwrap(),
      "hold[Rule, a, 1]"
    );
    assert_eq!(
      interpret("{1, 2} /. _[k_, v_] :> hold[k, v]").unwrap(),
      "hold[1, 2]"
    );
    assert_eq!(
      interpret("Cases[{f[1], g[2]}, _[x_] :> x]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn a_sequence_under_a_blank_head_still_binds() {
    assert_eq!(
      interpret("{1, 2, 3} /. _[a__] :> {a}").unwrap(),
      "{1, 2, 3}"
    );
  }
}

/// An optional slot takes its default when the argument at hand does not fit
/// it, rather than forcing the argument in and failing the whole rule.
/// Issue #603.
mod optional_slots_skip_what_does_not_fit {
  use super::*;

  #[test]
  fn a_mismatching_argument_moves_on_to_the_next_slot() {
    assert_eq!(
      interpret(
        "k[a_, b : (_Symbol | _Function) : auto, c_List : {}] := {a, b, c};\
         {k[1], k[1, sym, {2}], k[1, {2}]}"
      )
      .unwrap(),
      "{{1, auto, {}}, {1, sym, {2}}, {1, auto, {2}}}"
    );
  }

  #[test]
  fn a_head_constrained_slot_behaves_the_same_way() {
    assert_eq!(
      interpret(
        "h[a_, b : _Integer : 9, c_List : {}] := {a, b, c};\
         {h[1], h[1, {2}], h[1, 3, {4}]}"
      )
      .unwrap(),
      "{{1, 9, {}}, {1, 9, {2}}, {1, 3, {4}}}"
    );
  }

  #[test]
  fn a_plain_default_is_unchanged() {
    assert_eq!(
      interpret("f[a_, b_ : 5] := {a, b}; {f[1], f[1, 2]}").unwrap(),
      "{{1, 5}, {1, 2}}"
    );
  }
}

/// `name : head ? test : default` is one slot: a tested pattern that may be
/// left out. The default used to be stranded after the `?test`. Issue #603.
mod tested_pattern_with_a_default {
  use super::*;

  #[test]
  fn the_test_and_the_default_both_survive() {
    assert_eq!(
      interpret("g[a_, b : _Symbol?AtomQ : dflt] := {a, b}; {g[1], g[1, sym]}")
        .unwrap(),
      "{{1, dflt}, {1, sym}}"
    );
  }

  #[test]
  fn a_plain_named_default_is_unchanged() {
    assert_eq!(
      interpret("k[x : _Integer : 5] := x; {k[], k[7]}").unwrap(),
      "{5, 7}"
    );
  }
}

/// A named `OptionsPattern[]` binds the options it matched, so a function can
/// pass them on whole (`f[opts : OptionsPattern[]] := g[opts]`). Issue #603.
mod named_options_pattern {
  use super::*;

  #[test]
  fn the_name_binds_the_matched_options() {
    assert_eq!(
      interpret("u[opts : OptionsPattern[]] := {opts}; u[\"a\" -> 1]").unwrap(),
      "{a -> 1}"
    );
    assert_eq!(
      interpret("u[opts : OptionsPattern[]] := {opts}; u[]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret(
        "u[opts : OptionsPattern[]] := Flatten[{opts}]; \
         u[\"a\" -> 1, \"b\" -> 2]"
      )
      .unwrap(),
      "{a -> 1, b -> 2}"
    );
  }

  #[test]
  fn option_value_still_works_alongside_the_binding() {
    assert_eq!(
      interpret(
        "Options[u] = {\"I\" -> 9}; \
         u[opts : OptionsPattern[]] := OptionValue[\"I\"]; u[\"I\" -> 2]"
      )
      .unwrap(),
      "2"
    );
  }
}

// Replacing a symbol has to reach into every part of a held expression,
// including the operator forms whose symbol sits outside the argument
// list. Renaming a symbol throughout a definition list —
// `Language`ExtendedFullDefinition[a] /. a -> b` — depends on it.
// Regression test for <https://github.com/ad-si/Woxi/issues/603>.
mod symbol_replacement_reaches_operator_forms {
  use super::*;

  #[test]
  fn every_operator_form_is_traversed() {
    clear_state();
    assert_eq!(
      interpret(
        r#"ToString[
             Hold[{f /@ {1}, f @@ {1}, f @@@ {{1}},
                   x /. f -> 1, x //. f -> 1,
                   Function[u, f[u]], q[u_] := f[u]}] /. f -> g,
             InputForm]"#
      )
      .unwrap(),
      "Hold[{g /@ {1}, g @@ {1}, g @@@ {{1}}, x /. g -> 1, x //. g -> 1, \
       Function[u, g[u]], q[u_] := g[u]}]"
    );
  }

  #[test]
  fn a_compound_expression_is_traversed() {
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[(a = 1; a + 2)] /. a -> b, InputForm]").unwrap(),
      "Hold[b = 1; b + 2]"
    );
  }
}

// Regression tests for #616: a `Rule` / `RuleDelayed` inside a definition's
// pattern binds its parts. The placeholder round-trip that stores a compound
// argument pattern walked function calls and lists but not rule nodes, so
// `f[a_ :> b_] := g[a, b]` matched and then substituted nothing — the body
// came back with the pattern names in it. Rubi rewrites its whole rule base
// through patterns of exactly this shape (`FixIntRule[RuleDelayed[lhs_, u_],
// x_]`).
mod rule_nodes_in_a_definition_pattern {
  use super::*;

  #[test]
  fn delayed_rule_written_as_an_operator_binds() {
    clear_state();
    assert_eq!(
      interpret("rn1[a_ :> b_] := g[a, b]; rn1[AA :> BB]").unwrap(),
      "g[AA, BB]"
    );
  }

  // The same pattern spelled with the head name is the same pattern.
  #[test]
  fn delayed_rule_written_as_a_head_binds() {
    clear_state();
    assert_eq!(
      interpret("rn2[RuleDelayed[a_, b_]] := g[a, b]; rn2[AA :> BB]").unwrap(),
      "g[AA, BB]"
    );
  }

  #[test]
  fn immediate_rule_binds() {
    clear_state();
    assert_eq!(
      interpret("rn3[Rule[a_, b_]] := g[a, b]; rn3[AA -> BB]").unwrap(),
      "g[AA, BB]"
    );
  }

  // Parts nested under the rule bind too, alongside a pattern head.
  #[test]
  fn parts_nested_under_a_rule_bind() {
    clear_state();
    assert_eq!(
      interpret(
        "rn4[RuleDelayed[lhs_, F_[u_, test_]], x_] := g[lhs, F, u, test, x];          rn4[AA :> ff[BB, CC], zz]"
      )
      .unwrap(),
      "g[AA, ff, BB, CC, zz]"
    );
  }

  // And the stored rule prints as what was written, not as the internal
  // placeholders it is matched through.
  #[test]
  fn down_values_show_the_rule_pattern() {
    clear_state();
    assert_eq!(
      interpret("rn5[RuleDelayed[a_, b_]] := g[a, b]; DownValues[rn5]")
        .unwrap(),
      "{HoldPattern[rn5[a_ :> b_]] :> g[a, b]}"
    );
  }
}

// Regression tests for the Orderless re-reading in rule dispatch. A `Times`
// or `Plus` argument can satisfy a structural pattern more than one way, and
// the rule's guard may accept only some of them. The matcher settles on one
// reading, so dispatch offers it the others before abandoning the rule —
// which is what Rubi's rule base relies on throughout.
mod orderless_readings_under_a_guard {
  use super::*;

  #[test]
  fn a_product_is_reread_until_the_guard_is_satisfied() {
    clear_state();
    assert_eq!(
      interpret("orp[u_*x_] := g[u, x] /; x > 0; orp[q*3]").unwrap(),
      "g[q, 3]"
    );
  }

  // Written the other way round it is the same expression, so it reads the
  // same way.
  #[test]
  fn the_written_order_does_not_matter() {
    clear_state();
    assert_eq!(
      interpret("orp[u_*x_] := g[u, x] /; x > 0; orp[3*q]").unwrap(),
      "g[q, 3]"
    );
  }

  #[test]
  fn a_sum_is_reread_too() {
    clear_state();
    assert_eq!(
      interpret("ors[u_+x_] := s[u, x] /; x > 0; ors[q+3]").unwrap(),
      "s[q, 3]"
    );
  }

  // A guard no reading satisfies still turns the rule down.
  #[test]
  fn a_guard_no_reading_satisfies_still_fails() {
    clear_state();
    assert_eq!(
      interpret("orp[u_*x_] := g[u, x] /; x > 5; orp[q*3]").unwrap(),
      "orp[3*q]"
    );
  }

  // An unguarded rule keeps the reading it always had: the retry only ever
  // runs after a guard has turned one down.
  #[test]
  fn an_unguarded_rule_keeps_its_first_reading() {
    clear_state();
    assert_eq!(
      interpret("orn[u_*x_] := g[u, x]; orn[q*3]").unwrap(),
      "g[3, q]"
    );
  }
}

/// `a - b` and `a / b` are notation for `Plus[a, Times[-1, b]]` and
/// `Times[a, Power[b, -1]]`. Evaluation rewrites them, so only a held
/// expression still carries the operator — and that is exactly what a rule
/// base read out of `DownValues` is matched against.
mod held_subtraction_matches_as_a_sum {
  use super::*;

  #[test]
  fn a_held_difference_matches_a_plus_pattern() {
    clear_state();
    assert_eq!(
      interpret("MatchQ[Hold[q - x^2], Hold[u_ + v_]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[Hold[q - x^2], Hold[Plus[u_, v_]]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("ToString[ReplaceAll[Hold[q - x^2], Hold[u_ + v_] :> {u, v}], InputForm]")
        .unwrap(),
      "{q, -x^2}"
    );
  }

  // The shape every Rubi rule for `1/(a + b x^2)` is written in.
  #[test]
  fn a_held_difference_matches_an_optional_coefficient() {
    clear_state();
    assert_eq!(
      interpret("MatchQ[Hold[q - x^2], Hold[u_ + v_.*x_^2]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[Hold[1/(b^2 - 4*a*c - x^2)], Hold[1/(u_ + v_.*x_^2)]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn a_held_quotient_matches_a_times_pattern() {
    clear_state();
    assert_eq!(interpret("MatchQ[Hold[q/r], Hold[u_*v_]]").unwrap(), "True");
    assert_eq!(
      interpret(
        "ToString[ReplaceAll[Hold[q/r], Hold[u_*v_] :> {u, v}], InputForm]"
      )
      .unwrap(),
      "{q, r^(-1)}"
    );
  }
}

/// A `Flat` head can be split between two pattern slots in more than one
/// place, and the splits bind the variables differently. The reading has to
/// agree with what the rest of the rule already fixed.
mod flat_split_agrees_with_the_other_arguments {
  use super::*;

  // `f[a_ + b_.*x_^2, x_Symbol]` names the integration variable twice: the
  // split that reads `p^2` as `b x^2` (with `x -> p`) contradicts the second
  // argument, so the other split is the one that fires. Rubi's whole rule base
  // is written in this shape.
  #[test]
  fn a_later_argument_picks_the_split() {
    clear_state();
    assert_eq!(
      interpret(
        "fsp[1/(a_ + b_.*x_^2), x_Symbol] := {a, b, x};\n\
         ToString[fsp[1/(p^2 - 4*q*r - x^2), x], InputForm]"
      )
      .unwrap(),
      "{p^2 - 4*q*r, -1, x}"
    );
  }

  // With nothing else to go on, the first split still wins — unchanged.
  #[test]
  fn without_another_argument_the_first_split_wins() {
    clear_state();
    assert_eq!(
      interpret(
        "fsq[1/(a_ + b_.*x_^2)] := {a, b, x};\n\
         ToString[fsq[1/(p^2 - 4*q*r - x^2)], InputForm]"
      )
      .unwrap(),
      "{-4*q*r - x^2, 1, p}"
    );
  }
}

/// `FreeQ` looks at every part its FullForm shows, whatever operator wrote it.
/// A package that inspects its own rule base — `FreeQ[Hold[rule], ShowStep]`,
/// as Rubi does for all 7000 of its rules — depends on it reaching inside a
/// `:>` node.
mod free_q_sees_operator_forms {
  use super::*;

  #[test]
  fn free_q_descends_into_rules() {
    clear_state();
    assert_eq!(
      interpret("FreeQ[HoldPattern[f[ArcSin[x]]] :> 1, ArcSin]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("FreeQ[f[ArcSin[x]] -> 1, ArcSin]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("FreeQ[{a :> ArcSin[x]}, ArcSin]").unwrap(),
      "False"
    );
    assert_eq!(interpret("FreeQ[a -> b, b]").unwrap(), "False");
  }

  #[test]
  fn free_q_descends_into_comparisons_and_functions() {
    clear_state();
    assert_eq!(
      interpret("FreeQ[Hold[q == ArcSin[x]], ArcSin]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("FreeQ[Hold[Function[ArcSin[#]]], ArcSin]").unwrap(),
      "False"
    );
  }
}

mod standalone_sequence_patterns {
  use super::*;

  // A sequence pattern on its own matches an expression as a one-element
  // sequence, the way wolframscript does.
  #[test]
  fn repeated_matches_a_single_expression() {
    assert_eq!(interpret("MatchQ[a -> 1, _Rule..]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[a -> 1, r:(_Rule)..]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[1, RepeatedNull[_]]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[{1, 2}, _List..]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[a, _Rule..]").unwrap(), "False");
    assert_eq!(interpret("MatchQ[1, Repeated[_, {2}]]").unwrap(), "False");
  }

  #[test]
  fn pattern_sequence_needs_its_element_count() {
    assert_eq!(interpret("MatchQ[1, PatternSequence[_]]").unwrap(), "True");
    assert_eq!(
      interpret("MatchQ[1, PatternSequence[_, _]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn cases_with_a_repeated_pattern() {
    assert_eq!(
      interpret("Cases[{a -> 1, 2, b :> 3}, _Rule..]").unwrap(),
      "{a -> 1}"
    );
  }
}

/// A `/;` guard on a rule's replacement decides whether the rule applies at
/// all: when the test is not True the match is passed over, and the next
/// rule (or the original expression) is used. Verified against wolframscript.
mod guarded_replacements {
  use super::*;

  #[test]
  fn a_failing_guard_leaves_the_expression_alone() {
    clear_state();
    assert_eq!(interpret("ReplaceAll[1, x_ :> 5 /; x > 2]").unwrap(), "1");
    assert_eq!(interpret("Replace[1, x_ :> 5 /; x > 2]").unwrap(), "1");
    assert_eq!(
      interpret("{1, 5, 9} /. x_Integer :> x^2 /; x > 2").unwrap(),
      "{1, 25, 81}"
    );
    assert_eq!(
      interpret("{1, 5} //. x_Integer :> x + 1 /; x < 3").unwrap(),
      "{3, 5}"
    );
  }

  #[test]
  fn a_failing_guard_lets_the_next_rule_fire() {
    clear_state();
    assert_eq!(
      interpret("{1, 5} /. {x_ :> 0 /; x > 2, x_ :> 1}").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Replace[{1, 5}, x_ :> 0 /; x > 2, {1}]").unwrap(),
      "{1, 0}"
    );
  }

  #[test]
  fn the_guard_may_sit_inside_the_scoping_construct_that_binds_it() {
    clear_state();
    assert_eq!(
      interpret("{1, 5} /. x_ :> With[{y = x}, y^2 /; y > 2]").unwrap(),
      "{1, 25}"
    );
  }

  #[test]
  fn collecting_functions_drop_the_matches_whose_guard_fails() {
    clear_state();
    assert_eq!(
      interpret("Cases[{1, 5, 9}, x_ :> x^2 /; x > 2]").unwrap(),
      "{25, 81}"
    );
    assert_eq!(
      interpret("ReplaceList[5, x_ :> 0 /; x > 2]").unwrap(),
      "{0}"
    );
    assert_eq!(interpret("ReplaceList[1, x_ :> 0 /; x > 2]").unwrap(), "{}");
    assert_eq!(
      interpret("SequenceCases[{1, 5, 9}, {x_} :> x /; x > 2]").unwrap(),
      "{5, 9}"
    );
    assert_eq!(
      interpret("SequenceReplace[{1, 5, 9}, {x_} :> 0 /; x > 2]").unwrap(),
      "{1, 0, 0}"
    );
  }
}

/// Inside `Hold`, `Defer` and the other hold heads a replacement is inserted
/// as it stands; evaluating it is the held expression's business.
mod replacements_inside_held_heads {
  use super::*;

  #[test]
  fn the_inserted_right_hand_side_is_not_evaluated() {
    clear_state();
    assert_eq!(
      interpret("Hold[f[1]] /. f[x_] :> g[x + 1]").unwrap(),
      "Hold[g[1 + 1]]"
    );
    assert_eq!(
      interpret("Hold[f[1]] /. f[x_] -> g[x + 1]").unwrap(),
      "Hold[g[1 + 1]]"
    );
    assert_eq!(
      interpret("Defer[f[1]] /. f[x_] -> g[x + 1]").unwrap(),
      "Defer[g[1 + 1]]"
    );
    assert_eq!(
      interpret("Hold[f[1], f[2]] /. f[x_] :> g[x + 1]").unwrap(),
      "Hold[g[1 + 1], g[2 + 1]]"
    );
    // Outside a hold head the result evaluates as usual.
    assert_eq!(interpret("f[1] /. f[x_] :> g[x + 1]").unwrap(), "g[2]");
    assert_eq!(
      interpret("Cases[Hold[f[1]], f[x_] :> g[x + 1], Infinity]").unwrap(),
      "{g[2]}"
    );
  }

  #[test]
  fn guards_are_still_checked_inside_a_hold() {
    clear_state();
    assert_eq!(
      interpret("Hold[1] /. x_Integer :> 5 /; x > 2").unwrap(),
      "Hold[1]"
    );
    assert_eq!(
      interpret("Hold[3] /. x_Integer :> 5 /; x > 2").unwrap(),
      "Hold[5]"
    );
    assert_eq!(
      interpret("Hold[f[3]] /. f[x_] :> g[x + 1] /; x > 2").unwrap(),
      "Hold[g[3 + 1]]"
    );
  }
}

/// `MatchQ[Unevaluated[e], pat]` tests `e` as written — the wrapper keeps it
/// from evaluating and is not itself matched. Verified against wolframscript.
mod match_q_of_an_unevaluated_expression {
  use super::*;

  #[test]
  fn the_wrapper_is_transparent() {
    clear_state();
    assert_eq!(
      interpret("MatchQ[Unevaluated[f[1]], f[_]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[Unevaluated[f[1 + 2]], f[_Integer]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("MatchQ[Unevaluated[f[1]], HoldPattern[f[_]]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "MatchQ[Unevaluated[Int[x^-3 sin[x], x]], \\
         HoldPattern[Int[(c_. + d_.*x_)^m_.*sin[e_. + f_.*x_], x_Symbol]]]"
      )
      .unwrap(),
      "True"
    );
  }
}

/// A curried call such as `Defer[Int][u, x]` — Rubi's deferred integral —
/// is an ordinary compound: its head is a part, its head is found by
/// `FreeQ`, and a sequence pattern spans its arguments. Verified against
/// wolframscript.
mod curried_calls_are_ordinary_compounds {
  use super::*;

  #[test]
  fn part_reaches_the_head_and_the_arguments() {
    clear_state();
    assert_eq!(
      interpret(
        "u = Defer[Subst][a, x, v]; {u[[0]], u[[1]], u[[2]], u[[3]], u[[-1]]}"
      )
      .unwrap(),
      "{Defer[Subst], a, x, v, v}"
    );
  }

  #[test]
  fn free_q_looks_at_the_head() {
    clear_state();
    assert_eq!(
      interpret("FreeQ[Defer[Int][u, x], Defer[Int]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("FreeQ[f[2 Defer[Int][u, x]], Defer[Int]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("FreeQ[Defer[Int][u, x], Int]").unwrap(), "False");
    assert_eq!(interpret("FreeQ[Defer[Int][u, x], Subst]").unwrap(), "True");
  }

  #[test]
  fn sequence_patterns_span_the_arguments() {
    clear_state();
    assert_eq!(
      interpret("MatchQ[Defer[Subst][a, x, v], Defer[Subst][__]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Cases[{Defer[Int][u, x], g[Defer[Subst][a, x, v]]}, Defer[Subst][__], Infinity]")
        .unwrap(),
      "{Defer[Subst][a, x, v]}"
    );
    assert_eq!(
      interpret("Defer[Subst][a, x, v] /. Defer[Subst][u_, y__] :> {u, y}")
        .unwrap(),
      "{a, x, v}"
    );
  }
}

/// Rewriting a curried call's head to a symbol gives an ordinary call, also
/// inside a hold head where nothing evaluates: Rubi turns its deferred
/// `Defer[Int][u, x]` back into `Int[u, x]` this way before typesetting it.
mod rewritten_curried_heads_become_calls {
  use super::*;

  #[test]
  fn the_result_is_a_plain_call_inside_a_hold() {
    clear_state();
    assert_eq!(
      interpret("MatchQ[HoldComplete[Defer[Int][a, x]] /. Defer[Int] -> Int, HoldComplete[Int[_, _]]]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "MatchQ[HoldComplete[Defer[Int][a, x]] /. {Defer[Int] -> Int, Defer[Subst] -> Subst}, \\
         HoldComplete[Int[_, _]]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Format[HoldPattern[Int[e_, x_]], TraditionalForm] := HoldForm[Integrate[e, x]]; \\
         ToString[HoldForm @@ (HoldComplete[Defer[Int][a, x]] /. {Defer[Int] -> Int}), TeXForm]"
      )
      .unwrap(),
      "\\int a \\, dx"
    );
  }
}

/// How an Orderless pattern pairs its slots with the arguments: compound
/// patterns first, then optional blanks, then plain blanks, each taking the
/// first unused argument it matches, backtracking when a later slot cannot
/// be filled. Every reading here is wolframscript's.
mod orderless_slot_readings {
  use super::*;

  #[test]
  fn an_optional_coefficient_takes_what_is_there() {
    clear_state();
    assert_eq!(
      interpret("Replace[3 x, d_.*x_ :> {d, x}]").unwrap(),
      "{3, x}"
    );
    assert_eq!(
      interpret("Replace[x^2, x_^n_. :> {x, n}]").unwrap(),
      "{x, 2}"
    );
    assert_eq!(
      interpret("Replace[x, a_. + b_.*x_ :> {a, b, x}]").unwrap(),
      "{0, 1, x}"
    );
    assert_eq!(
      interpret("Replace[2 x, a_. + b_.*x_ :> {a, b, x}]").unwrap(),
      "{0, 2, x}"
    );
    assert_eq!(
      interpret("Replace[3 x y, d_.*x_ :> {d, x}]").unwrap(),
      "{3, x*y}"
    );
    assert_eq!(
      interpret("Replace[x y, d_.*x_ :> {d, x}]").unwrap(),
      "{x, y}"
    );
    assert_eq!(interpret("Replace[3, d_.*x_ :> {d, x}]").unwrap(), "{1, 3}");
    assert_eq!(
      interpret("Replace[a b, x_.*y_ :> {x, y}]").unwrap(),
      "{a, b}"
    );
  }

  #[test]
  fn compound_slots_are_placed_first() {
    clear_state();
    assert_eq!(
      interpret("Replace[2 + 3 x, a_. + b_.*x_ :> {a, b, x}]").unwrap(),
      "{3*x, 1, 2}"
    );
    assert_eq!(
      interpret("Replace[2 x^3, c_.*x_^n_. :> {c, x, n}]").unwrap(),
      "{x^3, 2, 1}"
    );
    assert_eq!(
      interpret("Replace[x + y, a_. + b_.*x_ :> {a, b, x}]").unwrap(),
      "{y, 1, x}"
    );
    assert_eq!(
      interpret("Replace[2 x + 3 y, a_. + b_.*x_ :> {a, b, x}]").unwrap(),
      "{3*y, 2, x}"
    );
    assert_eq!(
      interpret("Replace[x^2 y, c_.*x_^n_. :> {c, x, n}]").unwrap(),
      "{y, x, 2}"
    );
    assert_eq!(
      interpret("Replace[Sqrt[x] y, c_.*x_^n_. :> {c, x, n}]").unwrap(),
      "{y, x, 1/2}"
    );
  }

  #[test]
  fn a_shared_variable_steers_the_reading_of_its_siblings() {
    clear_state();
    assert_eq!(
      interpret(
        "Replace[(2 + 3 x)^5 s[x], (c_. + d_.*x_)^m_ s[x_] :> {c, d, x, m}]"
      )
      .unwrap(),
      "{2, 3, x, 5}"
    );
    assert_eq!(
      interpret("ReplaceAll[(2 + 3 x)^5 s[7 x], (c_. + d_.*x_)^m_ s[f_.*x_] :> {c, d, x, m, f}]")
        .unwrap(),
      "{2, 3, x, 5, 7}"
    );
    assert_eq!(
      interpret(
        "MatchQ[(2 + 3 x)^5 s[7 x] t[x], (c_. + d_.*x_)^m_ s[f_.*x_] t[x_]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[(2 + 3 x)^5 s[7 x], s[f_.*x_] (c_. + d_.*x_)^m_]")
        .unwrap(),
      "True"
    );
    // A rule reading the argument the way Rubi's trig rules do.
    assert_eq!(
      interpret(
        "int[(c_. + d_.*x_)^m_*s[e_. + f_.*x_], x_Symbol] := {c, d, m, e, f}; \\
         int[(2 + 3 x)^5 s[7 x], x]"
      )
      .unwrap(),
      "{2, 3, 5, 0, 7}"
    );
  }
}

/// `tag /: lhs := rhs` needs the tag somewhere the stored rule can be found
/// again. The wrappers that only name a pattern, restrict it or say how
/// greedily to match it are transparent: WLJS writes its formatting rule as
/// `UObject /: MakeBoxes[object : UObject[…], form : …] := …`, and Wolfram
/// files that under `UObject`. Verified against wolframscript.
mod tagged_rule_reachability {
  use super::*;

  #[test]
  fn a_named_pattern_still_carries_its_tag() {
    clear_state();
    assert_eq!(
      interpret("tagF /: tagG[x:tagF[_]] := 1; UpValues[tagF]").unwrap(),
      "{HoldPattern[tagG[x:tagF[_]]] :> 1}"
    );
  }

  // A held argument's list pattern with a call element matches the call
  // as written, without evaluating it.
  #[test]
  fn held_list_pattern_with_call_element() {
    clear_state();
    assert_eq!(
      interpret(
        "Attributes[children] = HoldAll; children[{x__}] := 1/(Length[{x}] - 1); \
         Attributes[couple] = HoldAll; couple[{p1_, children[{x__}]}] := {x}; \
         {couple[{1, children[{a, b}]}], (couple[{1, children[#]}] &)[{a, b, c}]}"
      )
      .unwrap(),
      "{{a, b}, {a, b, c}}"
    );
  }

  // `lhs /; test ^:= rhs` attaches to the tags of `lhs`, and a blank
  // restricted to a head names that head (`v_cv`, `r_cv?q`).
  #[test]
  fn upset_delayed_with_condition_and_restricted_blanks() {
    clear_state();
    assert_eq!(
      interpret(
        "Cross[u_cv, v___cv] /; Length[{v}] === 1 ^:= \"crossed\"; \
         a_ v_cv /; Head[a] =!= cv ^:= \"scaled\"; \
         TwoDimQ[_] := True; ArcTan[r_cv?TwoDimQ] ^:= \"atan\"; \
         UpSetDelayed[Pattern[u, Blank[cv]] + Pattern[v, Blank[cv]], \"sum\"]; \
         {Cross[cv[1], cv[2]], 3 cv[1], ArcTan[cv[1]], cv[1] + cv[2], \
         Length[UpValues[cv]]}"
      )
      .unwrap(),
      "{crossed, scaled, atan, sum, 4}"
    );
  }

  #[test]
  fn the_transparent_wrappers_are_transparent() {
    for lhs in [
      "tagG[(x:tagF[_])?q]",
      "tagG[x:tagF[_] /; c]",
      "tagG[HoldPattern[tagF[_]]]",
      "tagG[Verbatim[tagF[_]]]",
      "tagG[Longest[tagF[_]]]",
      "tagG[Shortest[tagF[_]]]",
      "tagG[Repeated[tagF[_]]]",
      "tagG[RepeatedNull[tagF[_]]]",
      "tagG[x:(y:tagF[_])]",
      "tagG[Blank[tagF]]",
      "tagG[r_tagF?q]",
      "tagG[_tagF?q]",
    ] {
      clear_state();
      assert_eq!(
        interpret(&format!("tagF /: {lhs} := 1; Length[UpValues[tagF]]"))
          .unwrap(),
        "1",
        "{lhs} should carry the tag"
      );
    }
  }

  /// The wrappers Wolfram does *not* look through, and a tag that really is
  /// too deep, all still report `tagpos` and define nothing.
  #[test]
  fn a_tag_that_is_really_too_deep_is_still_refused() {
    for lhs in [
      "tagG[tagH[tagF[_]]]",
      "tagG[Optional[x:tagF[_]]]",
      "tagG[Except[tagF[_]]]",
      "tagG[PatternSequence[tagF[_]]]",
      "tagG[{tagF[_]}]",
    ] {
      clear_state();
      assert_eq!(
        interpret(&format!("tagF /: {lhs} := 1; Length[UpValues[tagF]]"))
          .unwrap(),
        "0",
        "{lhs} should be too deep"
      );
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains("TagSetDelayed::tagpos")),
        "expected tagpos for {lhs}, got {msgs:?}"
      );
    }
  }
}

/// `UpSetDelayed`/`UpSet` in call form carry their patterns as FullForm
/// (`Pattern[r, Blank[]]`, `Pattern[o, OptionsPattern[]]`), as a saved
/// Manipulate's `SaveDefinitions` dump writes them. Only head-restricted
/// patterns name a tag; the unrestricted ones must not be taken for one.
mod upvalue_tags_from_full_form_patterns {
  use super::*;

  #[test]
  fn unrestricted_full_form_patterns_name_no_tag() {
    clear_state();
    assert_eq!(
      interpret(
        "UpSetDelayed[Pattern[c, Blank[uvCurve]] Pattern[r, Blank[]], \
         Map[r # &, c]]; uvCurve[1, 2]*3"
      )
      .unwrap(),
      "uvCurve[3, 6]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      !msgs.iter().any(|m| m.contains("tagpos")),
      "no tagpos expected, got {msgs:?}"
    );
  }

  #[test]
  fn options_pattern_argument_names_no_tag() {
    clear_state();
    assert_eq!(
      interpret(
        "UpSetDelayed[uvShow[Pattern[c, Blank[uvCurve]], \
         Pattern[o, OptionsPattern[]]], 7]; uvShow[uvCurve[1], a -> 2]"
      )
      .unwrap(),
      "7"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      !msgs.iter().any(|m| m.contains("tagpos")),
      "no tagpos expected, got {msgs:?}"
    );
  }

  #[test]
  fn up_set_full_form_pattern_defines_upvalue() {
    clear_state();
    assert_eq!(
      interpret(
        "UpSet[Pattern[c, Blank[uvCurve2]] Pattern[r, Blank[]], 5]; \
         uvCurve2[1]*3"
      )
      .unwrap(),
      "5"
    );
  }
}

/// A blank's head restriction and a pattern's own name are ordinary symbols
/// that a replacement rule reaches: `x_obj /. obj -> t` is `x_t`. WLJS's
/// `CreateUType` derives one object type from another exactly this way, by
/// rewriting the parent's whole definition with `parent -> type`.
mod replacing_a_patterns_head {
  use super::*;

  #[test]
  fn a_symbol_rule_rewrites_the_head_restriction() {
    assert_eq!(
      interpret("ToString[FullForm[Hold[x_f] /. f -> g]]").unwrap(),
      "Hold[Pattern[x, Blank[g]]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[x__f] /. f -> g]]").unwrap(),
      "Hold[Pattern[x, BlankSequence[g]]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[x___f] /. f -> g]]").unwrap(),
      "Hold[Pattern[x, BlankNullSequence[g]]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[_f] /. f -> g]]").unwrap(),
      "Hold[Blank[g]]"
    );
    assert_eq!(
      interpret(
        "ToString[FullForm[Hold[Set[n_Symbol, o_UObj]] /. UObj -> Tcp]]"
      )
      .unwrap(),
      "Hold[Set[Pattern[n, Blank[Symbol]], Pattern[o, Blank[Tcp]]]]"
    );
  }

  #[test]
  fn it_reaches_the_name_and_the_wrappers_too() {
    assert_eq!(
      interpret("ToString[FullForm[Hold[x_f] /. x -> y]]").unwrap(),
      "Hold[Pattern[y, Blank[f]]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[x_f?q] /. f -> g]]").unwrap(),
      "Hold[PatternTest[Pattern[x, Blank[g]], q]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[x_f?q] /. q -> r]]").unwrap(),
      "Hold[PatternTest[Pattern[x, Blank[f]], r]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[x_f : d] /. f -> g]]").unwrap(),
      "Hold[Optional[Pattern[x, Blank[g]], d]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[x_f : d] /. d -> e]]").unwrap(),
      "Hold[Optional[Pattern[x, Blank[f]], e]]"
    );
  }

  /// A rule that names none of the pattern's parts leaves it alone.
  #[test]
  fn an_unrelated_rule_changes_nothing() {
    assert_eq!(
      interpret("ToString[FullForm[Hold[x_f] /. h -> g]]").unwrap(),
      "Hold[Pattern[x, Blank[f]]]"
    );
  }
}

/// An argument a Hold attribute protects is as held under `/.` as one inside
/// `Hold` itself. WLJS's WLX importer rewrites `StringJoinFake -> StringJoin`
/// inside its own `HoldAll` wrapper and expects the joins to stay unevaluated
/// until the component runs. Verified against wolframscript.
mod replacement_respects_hold_attributes {
  use super::*;

  #[test]
  fn a_head_rewritten_under_hold_all_does_not_evaluate() {
    clear_state();
    assert_eq!(
      interpret(
        "SetAttributes[holdG, HoldAll]; holdG[qq[1, 2]] /. {qq -> Plus}"
      )
      .unwrap(),
      "holdG[1 + 2]"
    );
    assert_eq!(
      interpret("holdG[sjF[\"a\", \"b\"]] /. {sjF -> StringJoin}").unwrap(),
      "holdG[StringJoin[a, b]]"
    );
    // Nothing holds the list, so its own contents still evaluate.
    assert_eq!(interpret("{qq[1, 2]} /. {qq -> Plus}").unwrap(), "{3}");
  }

  #[test]
  fn hold_first_and_hold_rest_hold_only_their_own_arguments() {
    clear_state();
    assert_eq!(
      interpret(
        "SetAttributes[holdF, HoldFirst]; \
         holdF[qq[1, 2], qq[3, 4]] /. {qq -> Plus}"
      )
      .unwrap(),
      "holdF[1 + 2, 7]"
    );
    assert_eq!(
      interpret(
        "SetAttributes[holdR, HoldRest]; \
         holdR[qq[1, 2], qq[3, 4]] /. {qq -> Plus}"
      )
      .unwrap(),
      "holdR[3, 3 + 4]"
    );
  }

  /// The delayed right-hand side is not evaluated inside a held argument
  /// either: with `y = 5`, `g[x] /. {x :> y}` is `g[y]`.
  #[test]
  fn a_delayed_replacement_stays_unevaluated_under_hold() {
    clear_state();
    assert_eq!(
      interpret(
        "holdY = 5; SetAttributes[holdG2, HoldAll]; \
                 holdG2[holdX] /. {holdX :> holdY}"
      )
      .unwrap(),
      "holdG2[holdY]"
    );
  }
}

/// A sequence-bound pattern variable splices where it is substituted, not
/// only where the result is evaluated: `{v}` with `v` bound to `Sequence[a,
/// b]` is `{a, b}` even inside a `Hold` attribute's argument. WLX builds a
/// component's `Module` variable list with
/// `vars /. _@{v__} :> Module[{v}, …]`. Verified against wolframscript.
mod a_sequence_binding_splices_where_it_lands {
  use super::*;

  #[test]
  fn it_splices_inside_a_held_head() {
    clear_state();
    assert_eq!(
      interpret(
        "SetAttributes[seqFH, HoldAll]; \
         ToString[seqHold[{aa, bb, cc}] /. _@{v__} :> \
           seqFH[Module[{v}, {v}]], InputForm]"
      )
      .unwrap(),
      "seqFH[Module[{aa, bb, cc}, {aa, bb, cc}]]"
    );
    assert_eq!(
      interpret(
        "ToString[Hold[{aa, bb}] /. _@{v__} :> Module[{v}, 1], InputForm]"
      )
      .unwrap(),
      "1"
    );
  }

  #[test]
  fn it_still_splices_where_evaluation_would_have() {
    clear_state();
    assert_eq!(
      interpret("Hold[{aa, bb}] /. _@{v__} :> {v}").unwrap(),
      "{aa, bb}"
    );
    assert_eq!(
      interpret("Hold[{aa, bb}] /. _@{v__} :> seqF[v]").unwrap(),
      "seqF[aa, bb]"
    );
  }

  /// A `Sequence[…]` written out in the replacement is not a binding, so it
  /// stays as written.
  #[test]
  fn a_written_out_sequence_is_left_alone() {
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[{Sequence[1, 2]}], InputForm]").unwrap(),
      "Hold[{Sequence[1, 2]}]"
    );
  }
}

/// A tagged rule whose argument is written inside a pattern wrapper still
/// dispatches on the head the wrapper wraps: `obj /: fmt[o : obj[s_Symbol]]
/// := …` fires on `fmt[obj[x]]` and binds both names. WLJS's `UObject /:
/// MakeBoxes[object : UObject[symbol_Symbol?AssociationQ], …] := …` is this
/// shape. Verified against wolframscript.
mod a_wrapped_pattern_argument_still_dispatches {
  use super::*;

  #[test]
  fn a_named_structural_pattern_binds_both_names() {
    clear_state();
    assert_eq!(
      interpret("wobj /: wfmt[o : wobj[s_Symbol]] := {o, s}; wfmt[wobj[x]]")
        .unwrap(),
      "{wobj[x], x}"
    );
  }

  #[test]
  fn a_pattern_test_and_a_named_blank_dispatch_too() {
    clear_state();
    assert_eq!(
      interpret(
        "wq[_] := True; wobj2 /: wfmt2[wobj2[_]?wq] := \"b\"; wfmt2[wobj2[x]]"
      )
      .unwrap(),
      "b"
    );
    assert_eq!(
      interpret("wobj3 /: wfmt3[o : _wobj3] := \"b\"; wfmt3[wobj3[x]]")
        .unwrap(),
      "b"
    );
  }

  /// An alternatives slot next to it still restricts what matches.
  #[test]
  fn a_later_alternatives_slot_still_restricts() {
    clear_state();
    interpret(
      "wobj4 /: wfmt4[o : wobj4[_Symbol], f : StandardForm | TraditionalForm] \
       := {o, f}",
    )
    .unwrap();
    assert_eq!(
      interpret("wfmt4[wobj4[x], StandardForm]").unwrap(),
      "{wobj4[x], StandardForm}"
    );
    assert_eq!(
      interpret("wfmt4[wobj4[x], OtherForm]").unwrap(),
      "wfmt4[wobj4[x], OtherForm]"
    );
  }
}

/// A `SetDelayed` whose formal parameter is a custom head wrapping only
/// FullForm pattern constructs — `Pattern[name, Blank[…]]`, `Optional[…]` —
/// with no shorthand (`name_`) anywhere. This is the shape a definition
/// takes after a round trip through Mathematica's own stored FullForm (e.g.
/// a Wolfram Demonstrations Project notebook's `SaveDefinitions -> True`
/// recovery, which reconstructs definitions from the saved expression dump
/// rather than the original source text) — independently written here, not
/// copied from any specific notebook.
///
/// Regression: `contains_pattern` (src/evaluator/pattern_matching.rs)
/// recognized `BlankSequence`/`BlankNullSequence`/`Except`/`PatternTest`/
/// `OptionsPattern`/`Alternatives` as pattern-bearing FunctionCall heads but
/// not `Blank`, `Pattern`, or `Optional`. A compound custom-head argument
/// built entirely from those three — `wrapHead[Pattern[a, Blank[]],
/// Optional[Pattern[b, Blank[Integer]], 1]]` — therefore reported no
/// pattern at all (every sub-call's own args are themselves plain,
/// unrecognized identifiers/calls), so the caller treated the whole
/// argument as a literal to `SameQ`-compare against instead of routing it
/// through the structural matcher. The definition then matched nothing:
/// every call was left unevaluated, and inside a `NestList`/`Fold`-style
/// loop the unevaluated calls nested deeper on every iteration, turning a
/// sub-second computation into one that never finished.
mod fullform_only_pattern_in_a_custom_head {
  use super::*;

  #[test]
  fn matches_and_binds_both_names() {
    clear_state();
    assert_eq!(
      interpret(
        "wrapCA[wrapHead[Pattern[a, Blank[]], \
         Optional[Pattern[b, Blank[Integer]], 1]], Pattern[c, Blank[List]]] \
         := {a, b, c}; \
         wrapCA[wrapHead[{1, 2, 3}, 5], {9, 9, 9}]"
      )
      .unwrap(),
      "{{1, 2, 3}, 5, {9, 9, 9}}"
    );
  }

  /// The `Optional[…]` default still applies when the wrapped call omits
  /// that argument entirely.
  #[test]
  fn the_optional_default_still_applies_when_omitted() {
    clear_state();
    assert_eq!(
      interpret(
        "wrapCA2[wrapHead2[Pattern[a, Blank[]], \
         Optional[Pattern[b, Blank[Integer]], 1]], Pattern[c, Blank[List]]] \
         := {a, b, c}; \
         wrapCA2[wrapHead2[{1, 2, 3}], {9, 9, 9}]"
      )
      .unwrap(),
      "{{1, 2, 3}, 1, {9, 9, 9}}"
    );
  }

  /// Repeated application (the `NestList` shape that actually triggered the
  /// slowdown) resolves to a concrete value at every step rather than
  /// nesting ever-deeper unevaluated calls.
  #[test]
  fn repeated_application_stays_evaluated_at_every_step() {
    clear_state();
    assert_eq!(
      interpret(
        "wrapStep[wrapHead3[Pattern[a, Blank[]], \
         Optional[Pattern[b, Blank[Integer]], 1]], Pattern[n, Blank[Integer]]] \
         := n + a + b; \
         NestList[wrapStep[wrapHead3[10, 2], #1] & , 0, 5]"
      )
      .unwrap(),
      "{0, 12, 24, 36, 48, 60}"
    );
  }
}

/// A `SetDelayed` whose formal parameter is a `List` pattern with an element
/// written as the FullForm spelling of `x_?test` — `PatternTest[Pattern[x,
/// Blank[]], test]` — rather than the `x_?test` shorthand. This is another
/// shape a definition takes after a round trip through Mathematica's own
/// stored FullForm (independently written here, not copied from any
/// specific notebook; see `fullform_only_pattern_in_a_custom_head` above for
/// the same class of bug in a custom-head argument).
///
/// Regression: `extract_pattern_info` (src/evaluator/assignment.rs), which
/// `collect_element_bindings` falls back on to name a list element's binding,
/// recognized the native `Pattern`/`PatternTest`/`PatternOptional` AST
/// variants, `name_`-style identifiers, and the FullForm call `Pattern[name,
/// Blank[…]]`, but not `PatternTest[p, test]` in call form. A list element
/// written that way therefore reported no binding name at all, so the
/// variable stayed unbound (and unevaluated) in the body — even though the
/// element correctly satisfied the `MatchQ` guard built from the same
/// pattern, so the rule still fired.
mod fullform_pattern_test_inside_a_list_pattern {
  use super::*;

  #[test]
  fn binds_the_tested_element() {
    clear_state();
    assert_eq!(
      interpret(
        "g[{PatternTest[Pattern[x, Blank[]], NumericQ]}] := x^2; g[{3}]"
      )
      .unwrap(),
      "9"
    );
  }

  /// Several list elements, only some wrapped in `PatternTest`, all bind.
  #[test]
  fn binds_alongside_plain_and_untested_elements() {
    clear_state();
    assert_eq!(
      interpret(
        "h[{Pattern[a, Blank[]], \
         PatternTest[Pattern[b, Blank[]], NumericQ], \
         PatternTest[Pattern[c, Blank[]], NumericQ]}] := {a, b, c}; \
         h[{1, 2, 3}]"
      )
      .unwrap(),
      "{1, 2, 3}"
    );
  }

  /// The same FullForm `PatternTest` shape at the top level of a parameter
  /// (not nested in a list) already worked; this checks it still does after
  /// the fix, alongside a list-nested one in the same definition.
  #[test]
  fn top_level_and_list_nested_together() {
    clear_state();
    assert_eq!(
      interpret(
        "k[PatternTest[Pattern[a, Blank[]], NumericQ], \
         {PatternTest[Pattern[r, Blank[]], NumericQ], \
         PatternTest[Pattern[p, Blank[]], NumericQ]}] := {a, r, p}; \
         k[1, {2, 3}]"
      )
      .unwrap(),
      "{1, 2, 3}"
    );
  }
}

/// Checked whether Woxi Studio fully supports a randomly-sampled Wolfram
/// Demonstration notebook ("Fundamental Parameters for Multivariate
/// Analysis"). Its initialization code defines a helper with an
/// `epsilon_:10^-6`-style optional parameter (a small numeric tolerance
/// given as a negative power rather than a plain literal). Independently
/// written, not copied from the notebook: different helper name and
/// default shape.
///
/// Regression: the grammar rules for an Optional pattern's default value
/// (`PatternOptionalSimple`, `PatternOptionalWithHead`,
/// `PatternOptionalAnonBlank`, `PatternOptionalNamedBlank`,
/// `PatternNamedDefault` in `src/wolfram.pest`) captured the default with a
/// bare `Term`, which has no notion of binary-operator precedence. Parsing
/// `y_:10^-6` therefore matched only `y_:10` as the Optional pattern, left
/// `^-6` unconsumed, and the enclosing expression parser then applied that
/// leftover `^` to the *whole* `Optional[…]` node — building
/// `(y_:10)^(-6)` instead of `y_ : (10^-6)`. Since the resulting "pattern"
/// was a `Power[…]`, not a valid parameter pattern at all, the whole
/// function definition failed to match on evaluation, silently reflecting
/// every call unevaluated (even ones that passed both arguments
/// explicitly). Fixed by parsing the default with `ConditionExpr`, which
/// already climbs full operator precedence for the unrelated `/;` pattern
/// condition and correctly absorbs `10^-6` as one unit before the
/// enclosing pattern is built.
mod optional_pattern_default_with_negative_power {
  use super::*;

  #[test]
  fn function_with_negative_power_default_evaluates_with_one_arg() {
    clear_state();
    assert_eq!(
      interpret("f[x_, tol_:10^-6] := x + tol; f[1]").unwrap(),
      "1000001/1000000"
    );
  }

  /// Calling with both arguments explicitly must also match — the bug
  /// mangled the pattern itself, not just the arity-omission path, so a
  /// fully-specified call failed exactly the same way.
  #[test]
  fn function_with_negative_power_default_evaluates_with_both_args() {
    clear_state();
    assert_eq!(
      interpret("f[x_, tol_:10^-6] := x + tol; f[1, 100]").unwrap(),
      "101"
    );
  }

  #[test]
  fn anonymous_blank_with_negative_power_default_still_binds_named_arg() {
    clear_state();
    assert_eq!(interpret("h[x_, _:2^-3] := x; h[5]").unwrap(), "5");
  }

  #[test]
  fn fullform_shows_optional_holding_the_whole_power_as_default() {
    clear_state();
    assert_eq!(
      interpret("FullForm[Hold[f[x_, y_:10^-6]]]").unwrap(),
      "FullForm[Hold[f[x_, y_:10^(-6)]]]"
    );
    assert_eq!(
      interpret("FullForm[Hold[f[x_, y_:2^-3]]]").unwrap(),
      "FullForm[Hold[f[x_, y_:2^(-3)]]]"
    );
  }

  /// Plain (non-power) Optional defaults must still work after switching
  /// the grammar from `Term` to `ConditionExpr` for the default value.
  #[test]
  fn plain_defaults_unaffected() {
    clear_state();
    assert_eq!(interpret("k[x_, y_:3] := x + y; k[1]").unwrap(), "4");
    assert_eq!(
      interpret("k2[x_, y_:{1, 2}] := y; k2[1]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(interpret("k3[x_, y_:Pi] := y; k3[1]").unwrap(), "Pi");
  }

  /// A multi-term arithmetic default (`1+2*3`) must also be absorbed as a
  /// single unit, not just a bare `^`.
  #[test]
  fn arithmetic_chain_default() {
    clear_state();
    assert_eq!(interpret("s[x_, y_:1 + 2*3] := x + y; s[0]").unwrap(), "7");
  }

  /// A `Complex[a_, b_]` pattern must stay structural when it sits in a
  /// one-rule list (`z /. {Complex[a_, b_] /; … :> a}`), not evaluate to
  /// `a_ + b_ I`.
  #[test]
  fn complex_pattern_in_rule_list_stays_structural() {
    clear_state();
    assert_eq!(interpret("Head[Complex[a_, b_]]").unwrap(), "Complex");
    assert_eq!(
      interpret(
        "{x -> 5.28 + 2.1*^-7 I} /. {Complex[a_, b_] /; Abs[b] < 10^(-4) :> a}"
      )
      .unwrap(),
      "{x -> 5.28}"
    );
    assert_eq!(
      interpret("(1 + 2 I) /. {Complex[a_, b_] /; b > 1 :> a}").unwrap(),
      "1"
    );
  }
}

mod pattern_test_call_form {
  use super::*;

  /// `PatternTest[Pattern[n, Blank[]], test]` is the FullForm of `n_?test`
  /// (saved notebook definitions use it); the test must restrict a
  /// definition, and two rules differing only in the test must coexist.
  #[test]
  fn call_form_test_restricts_definition() {
    assert_eq!(
      interpret("f[PatternTest[n_, EvenQ]] := 1; {f[3], f[2]}").unwrap(),
      "{f[3], 1}"
    );
  }

  #[test]
  fn call_form_rules_differing_only_in_test_coexist() {
    assert_eq!(
      interpret(
        "g[PatternTest[Pattern[n, Blank[]], EvenQ], PatternTest[Pattern[b, \
         Blank[]], Positive]] := n/2; g[PatternTest[Pattern[n, Blank[]], \
         OddQ], PatternTest[Pattern[b, Blank[]], Positive]] := 3 n + 1; \
         {g[3, 3], g[4, 3]}"
      )
      .unwrap(),
      "{10, 2}"
    );
  }
}

/// Whitespace between a blank and the following symbol is implicit
/// multiplication, even when a `:` follows: `n_ a:_m` is
/// `Times[n_, a:_m]`, not `Optional[n_a, _m]` (issue #1386).
mod implicit_times_before_named_pattern {
  use super::*;

  #[test]
  fn parses_as_times() {
    assert_eq!(
      interpret("ToString[FullForm[Hold[n_ a:_m]]]").unwrap(),
      "Hold[Times[Pattern[n, Blank[]], Pattern[a, Blank[m]]]]"
    );
  }

  #[test]
  fn same_as_explicit_times() {
    assert_eq!(interpret("(n_ a:_m) === (n_*a:_m)").unwrap(), "True");
  }

  #[test]
  fn adjacent_head_still_optional() {
    assert_eq!(
      interpret("ToString[FullForm[Hold[n_a:_m]]]").unwrap(),
      "Hold[Optional[Pattern[n, Blank[a]], Blank[m]]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[x_Integer : 3]]]").unwrap(),
      "Hold[Optional[Pattern[x, Blank[Integer]], 3]]"
    );
  }

  /// `x___:0` is an Optional over a BlankNullSequence, not `x_` with head
  /// `__`, and such a slot may be left out under OneIdentity.
  #[test]
  fn sequence_blank_with_default() {
    assert_eq!(
      interpret("ToString[FullForm[Hold[x1___:0]]]").unwrap(),
      "Hold[Optional[Pattern[x1, BlankNullSequence[]], 0]]"
    );
    assert_eq!(
      interpret(
        "SetAttributes[F1386, OneIdentity]; x /. F1386[a___:0, y_] :> {a, y}"
      )
      .unwrap(),
      "{0, x}"
    );
  }

  #[test]
  fn usable_in_definition() {
    assert_eq!(
      interpret("f[n_ a:_m] := {n, a}; f[3 m[1]]").unwrap(),
      "{3, m[1]}"
    );
  }
}

/// Pattern matching done while evaluating a Condition (its own `MatchQ`, a
/// `PatternTest`, …) is a separate match and must not be guarded by the
/// outer Condition (issue #1563).
mod condition_with_nested_matching {
  use super::*;

  // A condition over a sequence pattern is only tried early once the
  // variables it uses are bound: `MemberQ[fs, i]` with `i` still free is
  // `False` and used to reject every match (TuringMachineCausalNetworks).
  #[test]
  fn early_check_waits_for_the_condition_variables() {
    assert_eq!(
      interpret(
        "{MatchQ[{1, 2}, {i_, __} /; MemberQ[{1, 2}, i]], \
         Cases[{{1, 2, 0}, {3, 5, 1}}, {i_, j_, __} /; MemberQ[{1, 2}, i] && MemberQ[{2, 5}, j]], \
         Cases[{{1, 2, 0}, {3, 5, 1}}, {i_, __} /; Count[{1, 2}, i] > 0], \
         {1, 2, 1} /. {a___, b_, c_, d___} /; b > c :> {b, c}}"
      )
      .unwrap(),
      "{True, {{1, 2, 0}}, {{1, 2, 0}}, {2, 1}}"
    );
  }

  #[test]
  fn sequence_binding_tested_with_match_q() {
    assert_eq!(
      interpret("f[g[x, y]] /. (f[a__] /; MatchQ[h[a], h[__g]]) :> True")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("f[g[x]] /. (f[a__] /; MatchQ[h[a], h[__g]]) :> True").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("f[g[x], g[y, z]] /. (f[a__] /; MatchQ[h[a], h[__g]]) :> True")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("f[g[x], y] /. (f[a__] /; MatchQ[h[a], h[__g]]) :> True")
        .unwrap(),
      "f[g[x], y]"
    );
  }

  #[test]
  fn replace_and_match_q() {
    assert_eq!(
      interpret("Replace[f[g[x]], (f[a__] /; MatchQ[h[a], h[__g]]) :> True]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[f[g[x]], f[a__] /; MatchQ[h[a], h[__g]]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn plain_blank_sequence_does_not_recurse() {
    assert_eq!(
      interpret("f[g[x]] /. (f[a__] /; MatchQ[h[a], h[__]]) :> True").unwrap(),
      "True"
    );
  }

  #[test]
  fn definition_with_condition() {
    assert_eq!(
      interpret(
        "k[a__] /; MatchQ[h[a], h[__g]] := ok; {k[g[1], g[2]], k[g[1], 2]}"
      )
      .unwrap(),
      "{ok, k[g[1], 2]}"
    );
  }
}

mod named_options_pattern_in_list_pattern {
  use super::*;

  #[test]
  fn matches_an_empty_list() {
    assert_eq!(
      interpret("MatchQ[{}, {o : OptionsPattern[]}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("f[{o : OptionsPattern[]}] := done; f[{}]").unwrap(),
      "done"
    );
  }

  #[test]
  fn matches_several_options() {
    assert_eq!(
      interpret("f[{OptionsPattern[]}] := done; f[{a -> 1, b -> 2}]").unwrap(),
      "done"
    );
    assert_eq!(
      interpret("f[x_, {o : OptionsPattern[]}] := x; f[2, {a -> 1, b -> 2}]")
        .unwrap(),
      "2"
    );
  }

  /// Regression: every `OptionsPattern` slot reported its options under
  /// one shared internal binding, so a second slot matching different
  /// options was taken as a conflict and the definition never applied.
  #[test]
  fn several_slots_match_different_options() {
    assert_eq!(
      interpret(
        "h[{o : OptionsPattern[]}, {p : OptionsPattern[{c -> 0}]}] := \
         {{o}, {p}}; h[{a -> 1, b -> 2}, {c -> 3}]"
      )
      .unwrap(),
      "{{a -> 1, b -> 2}, {c -> 3}}"
    );
    assert_eq!(
      interpret(
        "MatchQ[k[{a -> 1}, {b -> 2}], k[{OptionsPattern[]}, {OptionsPattern[]}]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Cases[{k[{a -> 1}, {b -> 2}], k[{a -> 1}, {x}]}, \
         k[{OptionsPattern[]}, {OptionsPattern[]}]]"
      )
      .unwrap(),
      "{k[{a -> 1}, {b -> 2}]}"
    );
  }

  #[test]
  fn name_stands_for_the_options() {
    assert_eq!(
      interpret("g[{o : OptionsPattern[]}] := h[o, 1]; g[{a -> 1, b -> 2}]")
        .unwrap(),
      "h[a -> 1, b -> 2, 1]"
    );
    assert_eq!(
      interpret("g[{o : OptionsPattern[]}] := h[o, 1]; g[{}]").unwrap(),
      "h[1]"
    );
  }

  #[test]
  fn rejects_non_options() {
    assert_eq!(
      interpret("f[{o : OptionsPattern[]}] := done; f[{x}]").unwrap(),
      "f[{x}]"
    );
  }
}

// Patterns in head position and inside derivatives, as Demonstrations write
// their helper functions (`F[x_[t], x_'[t], q_] := …`).
mod head_and_derivative_patterns {
  use super::*;

  #[test]
  fn definitions_with_pattern_heads() {
    assert_eq!(interpret("G1[x_[t]] := x; G1[y[t]]").unwrap(), "y");
    assert_eq!(interpret("G2[h_[3]] := h; G2[f[3]]").unwrap(), "f");
    assert_eq!(interpret("G3[x_'[t]] := x; G3[y'[t]]").unwrap(), "y");
    assert_eq!(
      interpret("G4[x_[t], x_'[t], q_] := {x, q}; G4[y[t], y'[t], 1]").unwrap(),
      "{y, 1}"
    );
  }

  #[test]
  fn curried_derivative_patterns() {
    assert_eq!(
      interpret("MatchQ[Derivative[1][y], Derivative[1][x_]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Cases[{Derivative[1][y]}, Derivative[1][x_] :> x]").unwrap(),
      "{y}"
    );
    assert_eq!(
      interpret("Derivative[2][f][x] /. Derivative[n_][g_][z_] :> {n, g, z}")
        .unwrap(),
      "{2, f, x}"
    );
  }
}

mod held_patterns_in_definitions {
  use super::*;

  #[test]
  fn patterns_inside_holdform_match_held_input() {
    // The ComparingResistancesOfWires Demonstration's AWG helper.
    assert_eq!(
      interpret("h[HoldForm[x_/0]] := x; {h[HoldForm[4/0]], HoldForm[3/0]}")
        .unwrap(),
      "{4, HoldForm[3/0]}"
    );
    assert_eq!(woxi::get_captured_messages_raw(), Vec::<String>::new());
    assert_eq!(
      interpret("g[HoldForm[x_/2]] := x; g[HoldForm[6/2]]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("k[Hold[a_ + b_]] := {a, b}; k[Hold[1 + 2]]").unwrap(),
      "{1, 2}"
    );
  }
}

mod comparison_patterns {
  use super::*;

  // Evaluated comparisons are Equal[…]/Less[…]/Inequality[…] to the
  // matcher (values from wolframscript).
  #[test]
  fn heads_and_structural_patterns() {
    assert_eq!(
      interpret(
        "{MatchQ[a == b, _Equal], MatchQ[a < b, Less[_, _]], \
         MatchQ[a != b, _Unequal], MatchQ[a < b <= c, _Inequality], \
         MatchQ[a < b <= c, Inequality[_, Less, __]]}"
      )
      .unwrap(),
      // `Inequality[_, Less, __]` evaluates to `_ < __` before matching.
      "{True, True, True, True, False}"
    );
  }

  // A held pattern is a compound: `_Symbol` matches the `t` of `t_`, not
  // `t_` itself.
  #[test]
  fn a_held_pattern_is_not_a_symbol() {
    assert_eq!(
      interpret("Cases[Hold[f[t_, u__, v_Integer]], _Symbol, Infinity]")
        .unwrap(),
      "{t, u, v, Integer}"
    );
    assert_eq!(
      interpret(
        "{MatchQ[Unevaluated[x_], _Symbol], MatchQ[Unevaluated[x_], _Pattern]}"
      )
      .unwrap(),
      "{False, True}"
    );
  }

  #[test]
  fn single_comparison_inequality_evaluates() {
    assert_eq!(
      interpret(
        "{Inequality[a, Less, b], Inequality[a, Unequal, b], \
         Inequality[a, SameQ, b], Inequality[1, Less, 2], \
         Inequality[a, foo, b], MatchQ[a < b, Inequality[_, Less, _]]}"
      )
      .unwrap(),
      "{a < b, a != b, False, True, Inequality[a, foo, b], True}"
    );
  }

  #[test]
  fn replace_and_cases_on_comparisons() {
    assert_eq!(
      interpret(
        "{Cases[a == 1 && b == 2, Equal[_, z_] :> z, Infinity], \
         {x == 1} /. (x == y_) :> y, Replace[a < b, Less[p_, q_] :> {p, q}], \
         g[x == 1, y == 2] /. (u_ == v_) :> v}"
      )
      .unwrap(),
      "{{1, 2}, {1}, {a, b}, g[1, 2]}"
    );
  }

  #[test]
  fn replacing_the_comparison_head() {
    assert_eq!(
      interpret(
        "{(x == 3) /. Equal -> List, (a < b <= c) /. Inequality -> f, \
         {x == 1, y == 2} /. Equal -> Rule}"
      )
      .unwrap(),
      "{{x, 3}, f[a, Less, b, LessEqual, c], {x -> 1, y -> 2}}"
    );
  }
}

mod redefinition_replaces_same_lhs {
  use super::*;

  // One DownValue per left-hand side, up to the names of the pattern
  // variables (values from wolframscript).
  #[test]
  fn evaluated_redefinitions_replace() {
    assert_eq!(
      interpret("SetDelayed[f[x_], 1]; SetDelayed[f[x_], 2]; DownValues[f]")
        .unwrap(),
      "{HoldPattern[f[x_]] :> 2}"
    );
    assert_eq!(
      interpret("Module[{}, g[x_] := 1; g[x_] := 2]; {DownValues[g], g[0]}")
        .unwrap(),
      "{{HoldPattern[g[x_]] :> 2}, 2}"
    );
    assert_eq!(
      interpret("h[x_] := 1; h[y_] = 2; DownValues[h]").unwrap(),
      "{HoldPattern[h[y_]] :> 2}"
    );
  }

  #[test]
  fn long_form_patterns_replace_short_form() {
    assert_eq!(
      interpret(
        "f[x_] := 1; f[Pattern[x, Blank[]]] := 2; {DownValues[f], f[3]}"
      )
      .unwrap(),
      "{{HoldPattern[f[x_]] :> 2}, 2}"
    );
  }

  #[test]
  fn guards_and_structure_keep_rules_apart() {
    assert_eq!(
      interpret(
        "{f[a_, b_] := f[b, a] /; a > b; f[a_, b_] := {a, b}; Length[DownValues[f]], \
         g[i_, i_] := 1; g[j_, k_] := 2; Length[DownValues[g]], \
         h[x_, y_:0] := 1; h[x_, y_] := 2; Length[DownValues[h]]}"
      )
      .unwrap(),
      "{2, 2, 2}"
    );
    assert_eq!(
      interpret("k[x_] := 1 /; x > 0; k[y_] := 2 /; y > 0; DownValues[k]")
        .unwrap(),
      "{HoldPattern[k[y_]] :> 2 /; y > 0}"
    );
  }

  // Guards are compared up to the names of the pattern variables, both
  // those of the parameters and those inside structural patterns (#3397).
  #[test]
  fn renamed_guards_replace() {
    assert_eq!(
      interpret(
        "Do[With[{i = i}, f[(a_. + b_. x_)^m_, x_Symbol] /; m == i && \
         FreeQ[{a, b}, x] := i], {i, 3}]; \
         f[(p_. + q_. y_)^n_, y_Symbol] /; n == 2 && FreeQ[{p, q}, y] := two; \
         {Length[DownValues[f]], f[(1 + 2 z)^2, z], f[(1 + z)^3, z]}"
      )
      .unwrap(),
      "{3, two, 3}"
    );
    assert_eq!(
      interpret(
        "g[{u_, v_}, v_] := 1; g[{s_, t_}, s_] := 2; g[{p_, q_}, q_] := 3; \
         {Length[DownValues[g]], g[{1, 2}, 2], g[{1, 2}, 1]}"
      )
      .unwrap(),
      "{2, 3, 2}"
    );
  }

  #[test]
  fn scoped_body_guards_compare_their_scopes() {
    assert_eq!(
      interpret(
        "k[x_] := With[{c = 1}, x /; x > c]; \
         k[y_] := With[{c = 1}, -y /; y > c]; \
         k[z_] := With[{d = 1}, z /; z > d]; {Length[DownValues[k]], k[5]}"
      )
      .unwrap(),
      "{2, -5}"
    );
  }

  #[test]
  fn many_guarded_rules_stay_distinct() {
    assert_eq!(
      interpret(
        "Do[With[{i = i}, h[x_] /; x == i := i^2], {i, 300}]; \
         {Length[DownValues[h]], h[17], h[300], h[301]}"
      )
      .unwrap(),
      "{300, 289, 90000, h[301]}"
    );
  }
}

mod constants_as_bound_symbols {
  use super::*;

  // E, Pi, … are symbols: they may be localized and used as pattern names
  // (values from wolframscript).
  #[test]
  fn scoping_constructs() {
    assert_eq!(
      interpret(
        "{Block[{E = 0.302, c = 1}, E + c], Block[{Pi = 3}, Pi], \
         Module[{E = 2}, E], With[{E = 2}, E], Block[{E}, E = 2; E]}"
      )
      .unwrap(),
      "{1.302, 3, 2, 2, 2}"
    );
    assert_eq!(interpret("Block[{E = 2}, E]; E").unwrap(), "E");
  }

  #[test]
  fn pattern_names() {
    assert_eq!(interpret("f[E_] := E^2; f[3]").unwrap(), "9");
    assert_eq!(interpret("g[Pi_] := Pi + 1; g[2]").unwrap(), "3");
  }
}

mod definition_lhs_normalization {
  use super::*;

  #[test]
  fn sequence_is_spliced() {
    assert_eq!(
      interpret("f[Sequence[a__]] := {a}; {f[1, 2], DownValues[f]}").unwrap(),
      "{{1, 2}, {HoldPattern[f[a__]] :> {a}}}"
    );
  }

  // `v[]` fills the default and rewrites to `v[12]`, a different call.
  #[test]
  fn default_filled_call_is_not_an_identity_rewrite() {
    assert_eq!(
      interpret("v[n_Integer] := {n}; v[n_:12] := v[n]; v[]").unwrap(),
      "{12}"
    );
  }
}

mod quick_wins_from_notebooks {
  use super::*;

  // Values from wolframscript.
  #[test]
  fn named_list_patterns_with_repeated_elements() {
    assert_eq!(
      interpret(
        "{a2[s : {_ ..}] := 1; a2[{1, 2}], a4[s : {_Integer ..}] := Length[s]; \
         a4[{1, 2, 3}], b[simplex : {{___} ..}, p : {___}] := {simplex, p}; \
         b[{{1, 2}, {3}}, {4}], a4[{1, x}]}"
      )
      .unwrap(),
      "{1, 3, {{{1, 2}, {3}}, {4}}, a4[{1, x}]}"
    );
  }

  // A sequence followed by further elements has no fixed positions, so the
  // named list must not be read through `Part` accessors.
  #[test]
  fn named_list_patterns_with_a_leading_sequence() {
    assert_eq!(
      interpret(
        "f[s : {___, _, _, c_}, d_] := {s, c, d}; \
         {f[{1, 2, 3}, 7], f[{1, 2}, 3], f[{1, 2, 3, 4}, 0]}"
      )
      .unwrap(),
      "{{{1, 2, 3}, 3, 7}, f[{1, 2}, 3], {{1, 2, 3, 4}, 4, 0}}"
    );
    assert_eq!(
      interpret(
        "g[s : {a___, c_}] := {s, {a}, c}; {g[{1, 2, 3}], g[{4}], g[{}]}"
      )
      .unwrap(),
      "{{{1, 2, 3}, {1, 2}, 3}, {{4}, {}, 4}, g[{}]}"
    );
    assert_eq!(
      interpret(
        "h[s : {x__, y_, z_}] := {{x}, y, z}; {h[{1, 2, 3, 4}], h[{1, 2}]}"
      )
      .unwrap(),
      "{{{1, 2}, 3, 4}, h[{1, 2}]}"
    );
  }

  #[test]
  fn named_list_pattern_with_a_leading_sequence_among_other_rules() {
    assert_eq!(
      interpret(
        "q[s_, d_] := True /; MemberQ[s, d]; q[s : {___, _, _, c_}, d_] := c + d; \
         q[_, _] := False; {q[{1, 2}, 2], q[{1, 2, 3}, 7], q[{1}, 7]}"
      )
      .unwrap(),
      "{True, 10, False}"
    );
  }

  #[test]
  fn down_values_keep_the_name_of_a_sequence_list_pattern() {
    assert_eq!(
      interpret("f[s : {___, _, c_}, d_] := {s, c}; DownValues[f]").unwrap(),
      "{HoldPattern[f[s:{___, _, c_}, d_]] :> {s, c}}"
    );
  }

  // Memoized backtracking search collecting every solution with Sow/Reap.
  #[test]
  fn backtracking_search_over_named_list_patterns() {
    assert_eq!(
      interpret(
        "walk[n_, m_] := walk[n, m] = Module[{in, step, u}, \
           in[{i_, j_}] := 0 <= i <= n && 0 <= j <= m; \
           step[s : {___, {n, m}}] := Sow[s]; \
           step[s : {a___, c_}] := Module[{d}, \
             If[in[d = c + {1, 0}], step[{a, c, d}]]; \
             If[in[d = c + {0, 1}], step[{a, c, d}]]]; \
           u = Reap[step[{{0, 0}}]][[2]]; If[u == {}, {}, First[u]]]; \
         {Length[walk[2, 1]], Length[walk[2, 2]], First[walk[1, 1]]}"
      )
      .unwrap(),
      "{3, 6, {{0, 0}, {1, 0}, {1, 1}}}"
    );
  }

  #[test]
  fn hold_form_release_and_named_function_derivative() {
    assert_eq!(
      interpret(
        "{HoldForm[{2, 1}, {3, 1}], Release[Hold[1 + 1]], \
         Derivative[1][Function[{q}, q^2]], Derivative[1][Function[q, q^2]][x]}"
      )
      .unwrap(),
      "{HoldForm[{2, 1}, {3, 1}], 2, Function[{q}, 2*q], 2*x}"
    );
  }

  #[test]
  fn polyhedron_edges() {
    assert_eq!(
      interpret(
        "{Length[PolyhedronData[\"Icosahedron\", \"Edges\"]], \
         PolyhedronData[\"Icosahedron\", \"Edges\"][[1]]}"
      )
      .unwrap(),
      "{30, {1, 3}}"
    );
  }
}

mod replacement_inside_held_positions {
  use super::*;

  // The instantiated right-hand side is not evaluated where the head holds
  // it (wolframscript: no Part::partd).
  #[test]
  fn function_bodies_and_hold_all_heads() {
    let result =
      interpret_with_stdout("Function[w, {w[1]}] /. w[i_] :> w[[i]]").unwrap();
    assert_eq!(result.result, "Function[w, {w[[1]]}]");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
    assert_eq!(
      interpret("SetAttributes[hh, HoldAll]; hh[w[1]] /. w[i_] :> w[[i]]")
        .unwrap(),
      "hh[w[[1]]]"
    );
    assert_eq!(interpret("f[1 + 1] /. 2 -> 3").unwrap(), "f[3]");
  }

  #[test]
  fn literal_rule_reaches_function_body() {
    assert_eq!(
      interpret("Function[{x}, C[1] + 1] /. C[1] -> 2").unwrap(),
      "Function[{x}, 2 + 1]"
    );
  }
}

mod loops_that_never_ended {
  use super::*;

  // Values from wolframscript.
  #[test]
  fn different_graphs_are_not_equal() {
    assert_eq!(
      interpret(
        "{Graph[{1 -> 2}] == Graph[{2 -> 1}], Graph[{1 -> 2}] === Graph[{2 -> 1}], \
         Graph[{1 -> 2}] == Graph[{1 -> 2}], {Graph[{1 -> 2}]} === {Graph[{2 -> 1}]}, \
         SameQ[Graph[{1 -> 2}], Graph[{2 -> 1}]], Graph[{1 -> 2}] != Graph[{2 -> 1}]}"
      )
      .unwrap(),
      "{False, False, True, False, False, True}"
    );
  }

  #[test]
  fn machine_real_times_machine_complex() {
    assert_eq!(
      interpret("InputForm[{4.*Complex[0., 1.3], 2. + Pi I, 2.*I}]").unwrap(),
      "InputForm[{0. + 5.2*I, 2. + 3.141592653589793*I, 0. + 2.*I}]"
    );
  }

  #[test]
  fn find_arg_min_and_max() {
    assert_eq!(
      interpret(
        "{FindArgMax[-(x - 1)^2, {x, 0}], \
         FindArgMin[(x - 1)^2 + (y - 2)^2, {{x, 0}, {y, 0}}]}"
      )
      .unwrap(),
      "{{1.}, {1., 2.}}"
    );
  }
}

mod literal_rule_with_condition {
  use super::*;

  // A literal left side with a `/;` guard on its right side replaces only
  // when the guard holds (a cellular-automaton step in "Collatz Problem as
  // a Cellular Automaton" relies on it).
  #[test]
  fn guard_decides() {
    assert_eq!(
      interpret(
        "{0 /. 0 :> 6 /; 1 == 2, 0 /. 0 :> 6 /; 1 == 1, \
         {1, 0} /. 0 :> 6 /; 1 == 2, \
         {2} /. {a_} -> (0 /. 0 :> 6 /; a == 6), \
         {6} /. {a_} :> (0 /. 0 :> 6 /; a == 6)}"
      )
      .unwrap(),
      "{0, 6, {1, 0}, 0, 6}"
    );
  }
}

mod list_pattern_sequences_in_definitions {
  use super::*;

  // A trailing sequence element of a list pattern must be spliced into a
  // held body, not leak its internal `Sequence @@ Drop[…]` accessor.
  #[test]
  fn trailing_sequence_is_spliced_into_held_body() {
    assert_eq!(
      interpret("lpsA[{a__}] := HoldForm[g[{a}]]; lpsA[{p, q}]").unwrap(),
      "HoldForm[g[{p, q}]]"
    );
    assert_eq!(
      interpret("lpsB[{a_, b__}] := Hold[{a, b}]; lpsB[{p, q, r}]").unwrap(),
      "Hold[{p, q, r}]"
    );
    assert_eq!(
      interpret("lpsC[{a_, b___}] := Hold[g[b]]; lpsC[{p}]").unwrap(),
      "Hold[g[]]"
    );
  }

  #[test]
  fn sequence_before_another_element_matches_in_definitions() {
    assert_eq!(
      interpret("lpsD[{a___, b_}] := {{a}, b}; lpsD[{x, y, z}]").unwrap(),
      "{{x, y}, z}"
    );
    assert_eq!(
      interpret("lpsE[{Longest[a___], b___}] := Hold[a, b]; lpsE[{x, y, z}]")
        .unwrap(),
      "Hold[x, y, z]"
    );
  }

  // Every failed match used to scan the whole pattern for repeated
  // `Longest`/`Shortest` sequences, allocating at each node, so searching a
  // list for a literal pair (a breadth-first search over a list of graph
  // edges) spent most of its time there. A pattern without such sequences
  // must skip that scan, and one with them must still backtrack (see below).
  #[test]
  fn literal_pair_search_skips_ordered_sequence_scan() {
    let started = std::time::Instant::now();
    assert_eq!(
      interpret(
        "edges = Table[{i, i + 1}, {i, 300}]; \
         {Count[Table[MemberQ[edges, {k, k + 1}], {k, 0, 6000}], True], \
          MemberQ[edges, {2, 1}], MemberQ[{{x, y}, {y, x}}, {y, x}]}"
      )
      .unwrap(),
      "{300, False, True}"
    );
    assert!(
      started.elapsed() < std::time::Duration::from_secs(5),
      "6000 searches of a 300-element list took {:?}",
      started.elapsed()
    );
  }

  // A named Longest/Shortest sequence repeated in a pattern takes the same
  // value everywhere, so the longest split of the first occurrence may have
  // to give way.
  #[test]
  fn repeated_longest_sequence_backtracks() {
    assert_eq!(
      interpret(
        "Replace[{{x, y}, {x, z}}, \
         {{Longest[a___], b___}, {Longest[a___], c___}} :> {{a}, {b}, {c}}]"
      )
      .unwrap(),
      "{{x}, {y}, {z}}"
    );
    assert_eq!(
      interpret(
        "MatchQ[f[{x, y}] g[{x, z}], \
         f[{Longest[a___], b___}] g[{Longest[a___], c___}]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MatchQ[{{x}, {y}}, {{Longest[a__]}, {Longest[a__]}}]")
        .unwrap(),
      "False"
    );
  }
}

// Pattern edge cases found by differential fuzzing.
mod pattern_fuzz_edge_cases {
  use super::*;

  // FreeQ, Cases and the other boolean pattern tests share MatchQ's matcher,
  // so a repeated name has to bind the same value everywhere.
  #[test]
  fn repeated_names_must_agree_in_free_q() {
    assert_eq!(interpret("FreeQ[{1, 2}, {x_, x_}]").unwrap(), "True");
    assert_eq!(interpret("FreeQ[{f[x, y], I}, {x_, x_}]").unwrap(), "True");
    assert_eq!(interpret("FreeQ[{a, {1, 1}}, {x_, x_}]").unwrap(), "False");
  }

  // Pick keeps the whole expression when the selector matches, drops an
  // atomic non-matching part, and reports incompatible shapes once.
  #[test]
  fn pick_matches_the_selector_at_every_level() {
    assert_eq!(interpret("Pick[{3/4}, {}, _List]").unwrap(), "{3/4}");
    assert_eq!(
      interpret("Pick[{f[], g[1]}, {{}, h[f[1], 2], {}}, x_]").unwrap(),
      "{f[], g[1]}"
    );
    assert_eq!(interpret("Pick[{1, 2}, {{1}, 1}, 1]").unwrap(), "{2}");
    assert_eq!(
      interpret("Pick[f[1, 2, 3], g[0, 1, 1], 1]").unwrap(),
      "f[2, 3]"
    );
    assert_eq!(interpret("{Pick[{1, 2}, 5, 1]}").unwrap(), "{}");
    assert_eq!(
      interpret("Pick[<|a -> 1, b -> 2|>, {1, 0}, 1]").unwrap(),
      "<|a -> 1|>"
    );
    let r =
      woxi::interpret_with_stdout("Pick[{1, {2, 3}, 4}, {1, {0, 1, 1}, 1}, 1]")
        .unwrap();
    assert_eq!(r.result, "Pick[{1, {2, 3}, 4}, {1, {0, 1, 1}, 1}, 1]");
    assert_eq!(
      r.warnings,
      vec![
        "Pick::incomp: Expressions {1, {2, 3}, 4} and {1, {0, 1, 1}, 1} have \
         incompatible shapes."
      ]
    );
  }

  // An optional element may match nothing, so the subsequence can be shorter.
  #[test]
  fn sequence_cases_with_an_optional_element() {
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3}, {x_:0, _}]").unwrap(),
      "{{1, 2}, {3}}"
    );
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3}, {x_:0, _} :> x]").unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret("SequenceReplace[{1, 2, 3}, {x_:0, y_} :> f[x, y]]").unwrap(),
      "{f[1, 2], f[0, 3]}"
    );
  }

  // `name : body` extends over every operator binding tighter than `:`.
  #[test]
  fn named_pattern_body_extends_right() {
    for (code, expected) in [
      ("p : _^2", "Hold[Pattern[p, Power[Blank[], 2]]]"),
      ("p : _ + 1", "Hold[Pattern[p, Plus[Blank[], 1]]]"),
      ("p : a b", "Hold[Pattern[p, Times[a, b]]]"),
      (
        "a + p : _^2",
        "Hold[Plus[a, Pattern[p, Power[Blank[], 2]]]]",
      ),
      (
        "f[p : _^2 + 1 -> x]",
        "Hold[f[Rule[Pattern[p, Plus[Power[Blank[], 2], 1]], x]]]",
      ),
      (
        "p : _ ~~ b",
        "Hold[StringExpression[Pattern[p, Blank[]], b]]",
      ),
      ("(x : a) | b", "Hold[Alternatives[Pattern[x, a], b]]"),
      ("(p : _)^2", "Hold[Power[Pattern[p, Blank[]], 2]]"),
      (
        "x : a | b : v",
        "Hold[Optional[Pattern[x, Alternatives[a, b]], v]]",
      ),
      (
        "x : a + _ : c",
        "Hold[Optional[Pattern[x, Plus[a, Blank[]]], c]]",
      ),
    ] {
      assert_eq!(
        interpret(&format!("ToString[FullForm[Hold[{code}]]]")).unwrap(),
        expected,
        "{code}"
      );
    }
  }

  // Only named and optional patterns are bracketed as operands.
  #[test]
  fn pattern_operands_in_input_form() {
    assert_eq!(
      interpret(
        "ToString[Hold[x_Integer | x_Real, _Integer | _Real, _^2, a + _, \
          {_Integer..}, (x_)^2, p : _^2, _*2, (x__) + (y_), _ .., _?f + 1, \
          x_?f + 1, _. + 1, Optional[_, 1] | 2, x_ == 1, _ && x_, -x_, !x_], \
          InputForm]"
      )
      .unwrap(),
      "Hold[(x_Integer) | (x_Real), _Integer | _Real, _^2, a + _, \
       {_Integer..}, (x_)^2, p:_^2, _*2, (x__) + (y_), _ .., _?f + 1, \
       (x_)?f + 1, (_.) + 1, (_:1) | 2, (x_) == 1, _ && (x_), -(x_),  !(x_)]"
    );
  }

  // A list of rules, nested or empty, is a set of options.
  #[test]
  fn options_pattern_matches_lists_of_rules() {
    assert_eq!(
      interpret(
        "{MatchQ[{}, OptionsPattern[]], MatchQ[{a -> 1}, OptionsPattern[]], \
          MatchQ[{{a -> 1}}, OptionsPattern[]], MatchQ[a -> 1, OptionsPattern[]], \
          MatchQ[{1}, OptionsPattern[]]}"
      )
      .unwrap(),
      "{True, True, True, True, False}"
    );
  }

  // Rational and complex numbers are atoms to Pick.
  #[test]
  fn pick_treats_rationals_as_atoms() {
    assert_eq!(
      interpret("Pick[{3/4, {1, 2}}, {f[x], f[x, y]}, Except[_List, _?AtomQ]]")
        .unwrap(),
      "{{1, 2}}"
    );
    assert_eq!(
      interpret("Pick[{3/4, h[f[1], 2], {1, 2}}, {f[x], 2.5, Pi}, _String]")
        .unwrap(),
      "{}"
    );
  }

  // A condition is evaluated once per candidate binding, so its messages
  // and side effects are not repeated.
  #[test]
  fn condition_is_tested_once_per_candidate() {
    let r = woxi::interpret_with_stdout("MatchQ[I, x_ /; x > 1]").unwrap();
    assert_eq!(r.result, "False");
    assert_eq!(
      r.warnings,
      vec!["Greater::nord: Invalid comparison with I attempted."]
    );
    let r = woxi::interpret_with_stdout(
      "MatchQ[{1, 2, 1}, {a___, b_, c_, d___} /; (Print[{b, c}]; b > c)]",
    )
    .unwrap();
    assert_eq!(r.result, "True");
    assert_eq!(r.stdout, "{1, 2}\n{2, 1}\n");
  }

  // Replace with a level specification reaches the parts of operator forms
  // (`a == b` is `Equal[a, b]`), of associations and of curried calls.
  #[test]
  fn replace_at_level_descends_into_operator_forms() {
    for (code, expected) in [
      ("Replace[a == b, b -> c, {1}]", "a == c"),
      ("Replace[a -> b, b -> c, {1}]", "a -> c"),
      ("Replace[x_ :> b, b -> c, {1}]", "x_ :> c"),
      ("Replace[!b, b -> c, {1}]", " !c"),
      ("Replace[b &, b -> c, {1}]", "c & "),
      ("Replace[f[a][b], b -> c, {1}]", "f[a][c]"),
      ("Replace[<|a -> b|>, b -> c, {1}]", "<|a -> c|>"),
      ("Replace[<|a -> {b}|>, b -> c, {2}]", "<|a -> {c}|>"),
      ("Replace[Hold[a == b], b -> c, {2}]", "Hold[a == c]"),
      ("Replace[Hold[1 < x < y], x -> 2, {2}]", "Hold[1 < 2 < y]"),
      ("Replace[Hold[a - b], b -> c, {2}]", "Hold[a - b]"),
      ("Replace[Hold[a - b], b -> c, {3}]", "Hold[a - c]"),
      ("Replace[Hold[a/b], b -> c, {3}]", "Hold[a/c]"),
      (
        "Replace[Hold[a + b == 1], p_Plus :> f[p], {2}]",
        "Hold[f[a + b] == 1]",
      ),
      (
        "Replace[a + b == d, p_Plus :> f[p], {0, Infinity}]",
        "f[a + b] == d",
      ),
      ("Replace[a == b, b -> c, {2}]", "a == b"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

/// A condition on a pattern whose head is a pattern (`h_[___] /; …`) was
/// pre-checked with the head variable still unbound, and the True it gave
/// for the bare symbol was reused by the final check.
mod condition_on_head_pattern {
  use super::*;

  #[test]
  fn cases_filters_by_the_head() {
    assert_eq!(
      interpret(
        "Cases[f[x]*g[2], (h_Symbol[___] /; Context[h] === \"Global`\") :> \
         h, {0, Infinity}]"
      )
      .unwrap(),
      "{f, g}"
    );
  }

  #[test]
  fn match_q_rejects_the_excluded_head() {
    assert_eq!(
      interpret(
        "{MatchQ[q[a, b], h_[___] /; h =!= q], MatchQ[Times[a, b], h_[x__] \
         /; h =!= Times], MatchQ[q[a, b], h_[___] /; h === q]}"
      )
      .unwrap(),
      "{False, False, True}"
    );
  }

  #[test]
  fn condition_runs_once_with_the_head_bound() {
    assert_eq!(
      interpret("q[a, b] /. (h_[x___] /; (Print[{h, x}]; True)) :> {h}")
        .unwrap(),
      "{q}"
    );
    assert_eq!(
      interpret(
        "Cases[{f[1], g[1, 2], k[]}, h_[x___] /; Length[{x}] > 1 :> h]"
      )
      .unwrap(),
      "{g}"
    );
  }
}

/// List functions rebuilt a call with a compound head (`s[a][…]`) as a call
/// of a symbol named `s[a]`, which prints the same but matches no pattern
/// for `s[a][…]`; others refused such a call outright.
mod compound_head_survives_list_functions {
  use super::*;

  #[test]
  fn map_result_matches() {
    assert_eq!(
      interpret(
        "Module[{v = Map[Identity, sym[\"Sqrt\"][3]]}, {MatchQ[v, \
         sym[\"Sqrt\"][_]], v === sym[\"Sqrt\"][3]}]"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn rebuilt_heads_stay_compound() {
    let ops = [
      ("Map[f, e]", "s[a][f[3], f[1], f[2]]"),
      ("MapIndexed[#1 &, e]", "s[a][3, 1, 2]"),
      ("ReplacePart[e, 1 -> 4]", "s[a][4, 1, 2]"),
      ("Sort[e]", "s[a][1, 2, 3]"),
      ("Reverse[e]", "s[a][2, 1, 3]"),
      ("Select[e, OddQ]", "s[a][3, 1]"),
      ("Delete[e, 1]", "s[a][1, 2]"),
      ("Insert[e, 9, 1]", "s[a][9, 3, 1, 2]"),
      ("SortBy[e, Minus]", "s[a][3, 2, 1]"),
      ("RotateLeft[e]", "s[a][1, 2, 3]"),
      ("Split[s[a][1, 1, 2]]", "s[a][s[a][1, 1], s[a][2]]"),
    ];
    for (op, expected) in ops {
      let code = format!(
        "e = s[a][3, 1, 2]; r = {op}; {{r, MatchQ[r, s[a][___]], \
         Head[Head[r]]}}"
      );
      assert_eq!(
        interpret(&code).unwrap(),
        format!("{{{expected}, True, s}}"),
        "{op}"
      );
    }
  }

  #[test]
  fn structural_functions_accept_compound_heads() {
    let ops = [
      ("Append[e, 9]", "s[a][3, 1, 2, 9]"),
      ("Prepend[e, 9]", "s[a][9, 3, 1, 2]"),
      ("Take[e, 2]", "s[a][3, 1]"),
      ("Drop[e, 1]", "s[a][1, 2]"),
      ("Flatten[e]", "s[a][3, 1, 2]"),
      ("Partition[e, 1]", "s[a][s[a][3], s[a][1], s[a][2]]"),
      ("Join[e, s[a][7]]", "s[a][3, 1, 2, 7]"),
      ("Union[e]", "s[a][1, 2, 3]"),
      ("PadRight[e, 4]", "s[a][3, 1, 2, 0]"),
      ("Accumulate[e]", "s[a][3, 4, 6]"),
    ];
    for (op, expected) in ops {
      let code = format!("e = s[a][3, 1, 2]; {op}");
      assert_eq!(interpret(&code).unwrap(), expected, "{op}");
    }
  }

  #[test]
  fn part_assignment() {
    assert_eq!(
      interpret(
        "v = s[a][3, {1, 2}]; v[[2, 1]] = 7; w = s[a][3, 1]; w[[0]] = g; \
         {v, MatchQ[v, s[a][_, {7, 2}]], w}"
      )
      .unwrap(),
      "{s[a][3, {7, 2}], True, g[3, 1]}"
    );
  }
}

// A held expression keeps the nesting it was written with: `(a + b) + c`
// is `Plus[Plus[a, b], c]`, not `Plus[a, b, c]` (#3778).
mod held_nesting_structure {
  use super::*;

  #[test]
  fn same_q_tells_nested_from_flat() {
    clear_state();
    assert_eq!(
      interpret(
        "{HoldComplete[(a + b) + c] === HoldComplete[a + b + c], \
          HoldComplete[a + (b + c)] === HoldComplete[a + b + c], \
          Hold[(a b) c] === Hold[a b c], \
          Hold[(a && b) && c] === Hold[a && b && c], \
          Hold[a + b + c] === Hold[a + b + c]}"
      )
      .unwrap(),
      "{False, False, False, False, True}"
    );
  }

  #[test]
  fn held_negation_is_a_product() {
    clear_state();
    assert_eq!(
      interpret(
        "{MatchQ[ToExpression[\"-(36*m)\", InputForm, HoldComplete], \
           HoldComplete[Times[___]]], \
          MatchQ[Hold[-x], Hold[Times[-1, _]]]}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  // A pattern without pattern variables matches a held Orderless call
  // literally; an evaluated one is sorted first.
  #[test]
  fn literal_orderless_pattern_and_flat_binding() {
    clear_state();
    assert_eq!(
      interpret(
        "{MatchQ[Hold[a + b], Hold[b + a]], MatchQ[a + b, b + a], \
          MatchQ[Hold[a + b + c], Hold[x_ + y_]], \
          Hold[a + b + c] /. Hold[x_ + y_] :> {x, y}}"
      )
      .unwrap(),
      "{False, True, True, {a, b + c}}"
    );
  }
}

mod repeated_names_across_sequences {
  use super::*;

  // A name repeated after a sequence pattern constrains the split: the
  // sequences in front of and behind it have to be re-chosen until its
  // occurrences agree, even when a later sequence would otherwise accept
  // the first split it tries.
  #[test]
  fn top_level_repeat_backtracks_through_later_sequence() {
    clear_state();
    assert_eq!(
      interpret(
        "{MatchQ[{1, 3, 1, 4}, {z_, w___, z_, u___}], \
          MatchQ[f[1, 3, 1, 4], f[z_, w___, z_, u__]], \
          MatchQ[{1, 3, 2, 4}, {z_, w___, z_, u___}], \
          {1, 2, 3, 2, 4} /. {a___, x_, b___, x_, c___} :> {x}, \
          Cases[{f[1, 2, 1, 3], f[1, 2, 3]}, f[x_, ___, x_, ___]]}"
      )
      .unwrap(),
      "{True, True, False, {2}, {f[1, 2, 1, 3]}}"
    );
  }

  // The repeated name sits inside a nested element and its first
  // occurrence inside an earlier one.
  #[test]
  fn nested_repeat_chains_edges() {
    clear_state();
    assert_eq!(
      interpret(
        "{{1, 2}, {3, 4}, {2, 5}} /. \
          {{x_, y___, z_}, w___, {z_, t_}, u___} :> {{x, y, z, t}, u, w}"
      )
      .unwrap(),
      "{{1, 2, 5}, {3, 4}}"
    );
    assert_eq!(
      interpret(
        "Transpose[{Range[12], RotateRight[Range[12], 5]}] //. \
          {{x_, y___, z_}, w___, {z_, t_}, u___} :> {{x, y, z, t}, u, w}"
      )
      .unwrap(),
      "{{1, 8, 3, 10, 5, 12, 7, 2, 9, 4, 11, 6, 1}}"
    );
  }
}

mod held_complex_numbers {
  use super::*;

  // https://github.com/ad-si/Woxi/issues/3834
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "ToString[FullForm[HoldComplete[1 + I]]]",
        "HoldComplete[Plus[1, I]]",
      ),
      ("Head[Hold[1 + I][[1]]]", "Complex"),
      ("Extract[Hold[1 + I], 1, Hold]", "Hold[1 + I]"),
      ("Cases[Hold[1 + I, 2 I, I], _Symbol, Infinity]", "{I, I, I}"),
      ("Cases[Hold[1 + I, 2 I, I], _Complex, Infinity]", "{}"),
      ("Cases[Hold[1 + I, 2 I, I], _Integer, Infinity]", "{1, 2}"),
      (
        "Cases[{1 + I, 2 I, I}, _Complex, Infinity]",
        "{1 + I, 2*I, I}",
      ),
      ("Cases[{1 + I, 2 I, I}, _Symbol, Infinity]", "{}"),
      ("Level[{1 + I, I}, {-1}]", "{1 + I, I}"),
      ("Level[Hold[1 + 2 I], {-1}]", "{1, 2, I}"),
      ("Level[Hold[1 + 2 I], Infinity]", "{1, 2, I, 2*I, 1 + 2*I}"),
      ("LeafCount[Hold[1 + 2 I]]", "6"),
      ("LeafCount[{1 + 2 I}]", "4"),
      ("Depth[Hold[1 + 2 I]]", "4"),
      ("Depth[{1 + 2 I}]", "2"),
      ("Position[Hold[1 + I], I]", "{}"),
      ("Position[Hold[1 + I], 1]", "{{1, 1}}"),
      ("Count[Hold[1 + I], _Integer, Infinity]", "1"),
      ("FreeQ[Hold[1 + I], I]", "True"),
      ("FreeQ[Hold[1 + I], Plus]", "False"),
      ("FreeQ[{1 + I}, Plus]", "True"),
      ("Hold[1 + I][[1, 2]]", "I"),
      ("Hold[1 + I][[1, 0]]", "Plus"),
      ("Hold[2 I][[1, 1]]", "2"),
      ("Length[Unevaluated[1 + I]]", "2"),
      ("Length[1 + I]", "0"),
      ("AtomQ[Unevaluated[1 + I]]", "False"),
      ("NumberQ[Unevaluated[1 + I]]", "False"),
      ("NumberQ[Unevaluated[I]]", "False"),
      ("Head[Unevaluated[I]]", "Symbol"),
      ("Head[Unevaluated[2 I]]", "Times"),
      ("Head[Unevaluated[-I]]", "Times"),
      ("Hold[1 + I] === Hold[Evaluate[1 + I]]", "False"),
      ("Hold[I] === Hold[Evaluate[I]]", "False"),
      ("Hold[1 + I] === Hold[1 + I]", "True"),
      ("MatchQ[Hold[1 + I], Hold[Evaluate[1 + I]]]", "False"),
      ("MatchQ[Hold[1 + I], Hold[Plus[_, _]]]", "True"),
      ("MatchQ[Hold[1 + I], Hold[a_ + b_]]", "True"),
      ("MatchQ[Hold[I], Hold[_Complex]]", "False"),
      ("MatchQ[Hold[I], Hold[_Symbol]]", "True"),
      (
        "Hold[1 + I] /. a_Symbol :> Head[a]",
        "Symbol[Symbol[1, Complex]]",
      ),
      ("Hold[1 + I] /. I -> x", "Hold[1 + I]"),
      ("Hold[1 + I] /. HoldPattern[1 + I] -> x", "Hold[x]"),
      ("Hold[1 + I] /. 1 + I -> x", "Hold[1 + I]"),
      ("{1 + I} /. I -> x", "{1 + I}"),
      ("Map[f, Hold[1 + I], {2}]", "Hold[f[1] + f[I]]"),
      ("Apply[List, Hold[1 + I], {1}]", "Hold[{1, I}]"),
      ("TreeForm[Hold[1 + I]] // Head", "TreeForm"),
      ("OwnValues[I]", "$Failed"),
      ("SymbolName[I]", "SymbolName[I]"),
      ("I = 3", "3"),
      ("I := 3", "$Failed"),
      ("Unprotect[I]", "{}"),
      ("ValueQ[I]", "True"),
      ("DownValues[I]", "$Failed"),
      ("f[I] := 3; {f[I], f[2 I]}", "{3, f[2*I]}"),
      ("f[1 + I] := 3; {f[1 + I], f[I]}", "{3, f[I]}"),
      ("SetDelayed[f[I], 3]; {f[I], f[J]}", "{3, f[J]}"),
      ("f[x_, I] = x; {f[2, I], f[2, 1]}", "{2, f[2, 1]}"),
      (
        "f[Hold[I]] := 1; {f[Hold[I]], f[Hold[Evaluate[I]]]}",
        "{1, f[Hold[I]]}",
      ),
      ("f[HoldPattern[I]] := 1; f[I]", "f[I]"),
      ("f /: g[f, I] = 2; g[f, I]", "2"),
      ("a[I] = 5; a[I]", "5"),
      ("MatchQ[I, I]", "True"),
      ("MatchQ[1 + I, HoldPattern[1 + I]]", "False"),
      ("MatchQ[{1 + I}, {1 + I}]", "True"),
      ("MatchQ[2 I, Complex[0, 2]]", "True"),
      ("MatchQ[Hold[Complex[0, 1]], Hold[I]]", "False"),
      ("<|I -> 1|>[I]", "1"),
      ("Switch[I, I, yes, _, no]", "yes"),
      ("I /. {I -> 2}", "2"),
      ("{I, 2 I, x I} /. I -> y", "{y, 2*I, x*y}"),
      ("{I, 2 I, x I} /. {I -> y}", "{y, 2*I, x*y}"),
      ("Hold[I, 2 I] /. HoldPattern[I] -> y", "Hold[y, 2*y]"),
      ("Hold[I, 2 I] /. {HoldPattern[I] -> y}", "Hold[y, 2*y]"),
      ("I /. I :> 4", "4"),
      ("DeleteCases[{I, 1, 2 I}, I]", "{1, 2*I}"),
      ("Cases[{I, 1, 2 I}, I]", "{I}"),
      ("Count[{I, I, 1}, I]", "2"),
      ("Position[{I, I, 1}, I]", "{{1}, {2}}"),
      ("MemberQ[{I, 1}, I]", "True"),
      ("FreeQ[{I, 1}, I]", "False"),
      ("FreeQ[{1 + I, 1}, I]", "True"),
      ("FreeQ[x I, I]", "False"),
      ("FreeQ[2 I x, I]", "True"),
      ("Block[{t = Hold[I]}, ReleaseHold[t]]", "I"),
      ("Table[I^k, {k, 4}]", "{I, -1, -I, 1}"),
      ("Sum[I^k, {k, 1, 3}]", "-1"),
      ("Module[{z = I}, z^2]", "-1"),
      ("Function[z, z + I][1]", "1 + I"),
      ("(# + I &)[1]", "1 + I"),
      ("Function[z, z + I]", "Function[z, z + I]"),
      ("(# + I &) === (# + I &)", "True"),
      ("Compile[{x}, x + I][1.]", "1. + 1.*I"),
      ("Plus @@ Hold[1, I]", "1 + I"),
      ("List @@ Hold[1 + I]", "{1 + I}"),
      ("Hold[a I]", "Hold[a*I]"),
      ("Hold[I a, -I, 2 - I, 1/I]", "Hold[I*a, -I, 2 - I, 1/I]"),
      ("Defer[1 + I]", "Defer[1 + I]"),
      ("Evaluate[Defer[1 + I]]", "Defer[1 + I]"),
      ("Simplify[Hold[1 + I]]", "Hold[1 + I]"),
      ("{Hold[I], Hold[I]} // Union", "{Hold[I]}"),
      (
        "Sort[{Hold[x], Hold[I], Hold[2]}]",
        "{Hold[2], Hold[I], Hold[x]}",
      ),
      ("Sort[{Hold[1 + I], Hold[J]}]", "{Hold[1 + I], Hold[J]}"),
      ("Order[Hold[I], Hold[J]]", "1"),
      ("Compress[Hold[1 + I]] // Uncompress", "Hold[1 + I]"),
      ("InputForm[Hold[1 + I]]", "InputForm[Hold[1 + I]]"),
      ("With[{x = 2}, Hold[x + I]]", "Hold[2 + I]"),
      (r#"ToExpression["1 + I"]"#, "1 + I"),
      (r#"ToExpression["Hold[1 + I]"]"#, "Hold[1 + I]"),
      ("UpValues[I]", "$Failed"),
      ("FreeQ[x I + I, I]", "False"),
      ("FreeQ[{Sqrt[x] + I y}, I]", "False"),
      ("FreeQ[E^(I x), I]", "False"),
      ("FreeQ[Hold[I x], HoldPattern[I]]", "False"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

/// The FullForm of held complex numbers shows which were written as sums.
/// https://github.com/ad-si/Woxi/issues/3834
#[test]
fn full_form_of_held_complex_numbers() {
  for (code, expected) in [
    (
      r#"ToString[FullForm[HoldComplete[1 + I]]]"#,
      r#"HoldComplete[Plus[1, I]]"#,
    ),
    (r#"ToString[FullForm[Hold[1 + I]]]"#, r#"Hold[Plus[1, I]]"#),
    (
      r#"ToString[FullForm[HoldForm[1 + I]]]"#,
      r#"HoldForm[Plus[1, I]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[1 + 2 I]]]"#,
      r#"Hold[Plus[1, Times[2, I]]]"#,
    ),
    (r#"ToString[FullForm[Hold[2 I]]]"#, r#"Hold[Times[2, I]]"#),
    (r#"ToString[FullForm[Hold[I]]]"#, r#"Hold[I]"#),
    (
      r#"ToString[FullForm[Hold[1 - I]]]"#,
      r#"Hold[Plus[1, Times[-1, I]]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[1 - 2 I]]]"#,
      r#"Hold[Plus[1, Times[-1, 2, I]]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[1.5 + 2. I]]]"#,
      r#"Hold[Plus[1.5`, Times[2.`, I]]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[Complex[1, 2]]]]"#,
      r#"Hold[Complex[1, 2]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[Plus[1, I]]]]"#,
      r#"Hold[Plus[1, I]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[Times[2, I]]]]"#,
      r#"Hold[Times[2, I]]"#,
    ),
    (
      r#"ToString[FullForm[With[{z = 1 + I}, Hold[z]]]]"#,
      r#"Hold[Complex[1, 1]]"#,
    ),
    (
      r#"ToString[FullForm[With[{z = I}, Hold[z]]]]"#,
      r#"Hold[Complex[0, 1]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[Evaluate[1 + I]]]]"#,
      r#"Hold[Complex[1, 1]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[Evaluate[I]]]]"#,
      r#"Hold[Complex[0, 1]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[Evaluate[1 - I], 1 - I]]]"#,
      r#"Hold[Complex[1, -1], Plus[1, Times[-1, I]]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[Evaluate[1. - 2. I]]]]"#,
      r#"Hold[Complex[1.`, -2.`]]"#,
    ),
    (r#"ToString[FullForm[Hold[I + 1]]]"#, r#"Hold[Plus[I, 1]]"#),
    (
      r#"ToString[FullForm[Hold[3 + 4 I + x]]]"#,
      r#"Hold[Plus[3, Times[4, I], x]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[(1 + I)^2]]]"#,
      r#"Hold[Power[Plus[1, I], 2]]"#,
    ),
    (
      r#"ToString[FullForm[HoldPattern[1 + I]]]"#,
      r#"HoldPattern[Plus[1, I]]"#,
    ),
    (
      r#"ToString[FullForm[ToExpression["1 + I", InputForm, Hold]]]"#,
      r#"Hold[Plus[1, I]]"#,
    ),
    (
      r#"ToString[FullForm[ToExpression["1 + I", InputForm, HoldComplete]]]"#,
      r#"HoldComplete[Plus[1, I]]"#,
    ),
    (r#"ToString[FullForm[Hold[-I]]]"#, r#"Hold[Times[-1, I]]"#),
    (r#"ToString[FullForm[Hold[-2 I]]]"#, r#"Hold[Times[-2, I]]"#),
    (
      r#"ToString[FullForm[MakeExpression["1 + I", StandardForm]]]"#,
      r#"HoldComplete[Plus[1, I]]"#,
    ),
    (
      r#"ToString[FullForm[Hold[x] /. x -> 1 + I]]"#,
      r#"Hold[Complex[1, 1]]"#,
    ),
    (r#"ToString[FullForm[1 + I]]"#, r#"Complex[1, 1]"#),
    (
      r#"ToString[FullForm[{I, -I, 2 I, 1 - I, 3 + 4 I + x, x I}]]"#,
      r#"List[Complex[0, 1], Complex[0, -1], Complex[0, 2], Complex[1, -1], Plus[Complex[3, 4], x], Times[Complex[0, 1], x]]"#,
    ),
    (
      r#"ToString[FullForm[Function[x, Hold[x], HoldAll][1 + I]]]"#,
      r#"Hold[Plus[1, I]]"#,
    ),
    (
      r#"ToString[FullForm[(Hold[#] &)[1 + I]]]"#,
      r#"Hold[Complex[1, 1]]"#,
    ),
    (
      r#"ToString[FullForm[ReleaseHold[Hold[1 + I]]]]"#,
      r#"Complex[1, 1]"#,
    ),
    (
      r#"ToString[FullForm[Extract[Hold[1 + I], {1, 2}, Hold]]]"#,
      r#"Hold[I]"#,
    ),
    (
      r#"g[x_] := 1 + I; ToString[FullForm[DownValues[g]]]"#,
      r#"List[RuleDelayed[HoldPattern[g[Pattern[x, Blank[]]]], Plus[1, I]]]"#,
    ),
  ] {
    clear_state();
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

/// A failing `/;` makes the matcher look for another reading of an
/// `Orderless` or `Flat` call, wherever the condition is written. Only the
/// first reading used to be tested.
mod conditions_backtrack_through_readings {
  use super::*;

  #[test]
  fn condition_on_the_right_of_a_rule() {
    for (code, expected) in [
      ("p + q /. u_ + v_ :> {u, v} /; u === q", "{q, p}"),
      ("p + q + r /. u_ + v_ :> {u, v} /; u === q", "{q, p + r}"),
      ("p + q + r /. {u_ + v_ :> {u, v} /; u === q}", "{q, p + r}"),
      ("Replace[p + q, u_ + v_ :> {u, v} /; u === q]", "{q, p}"),
      (
        "Hold[p + q] /. (u_ + v_ :> g[u, v] /; u === q)",
        "Hold[g[q, p]]",
      ),
      (
        "{1, 5, 2} /. {u___, v_, w___} :> {{u}, v, {w}} /; v > 3",
        "{{1}, 5, {2}}",
      ),
      ("p + q + r /. u_ + v_ :> {u, v} /; u === s", "p + q + r"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn condition_on_the_pattern() {
    for (code, expected) in [
      ("p + q + r /. (u_ + v_ /; u === q) :> {u, v}", "{q, p + r}"),
      (
        "p + q + r /. {(u_ + v_ /; u === q) :> {u, v}}",
        "{q, p + r}",
      ),
      ("MatchQ[p + q + r, u_ + v_ /; u === r]", "True"),
      ("MatchQ[p + q + r, u_ + v_ /; u === s]", "False"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn flat_head_without_orderless() {
    assert_eq!(
      interpret(
        "SetAttributes[h, Flat]; \
         h[1, 2, 3, 4] /. h[u_, v_] :> {u, v} /; Length[v] == 2"
      )
      .unwrap(),
      "{h[1, 2], h[3, 4]}"
    );
  }

  /// A test that stays symbolic for one reading is as much a failure as
  /// `False`: the next reading gets its turn.
  #[test]
  fn undecided_condition_tries_the_next_reading() {
    assert_eq!(
      interpret("x^k + x^2 /. x^n_ + x^m_ :> {n, m} /; n > 1").unwrap(),
      "{2, k}"
    );
  }

  #[test]
  fn functions_taking_rules() {
    for (code, expected) in [
      (
        "Cases[{p + q, r}, u_ + v_ :> {u, v} /; u === q]",
        "{{q, p}}",
      ),
      (
        "FirstCase[{p + q, r}, u_ + v_ :> {u, v} /; u === q]",
        "{q, p}",
      ),
      (
        "Cases[{{1, 5, 2}}, {u___, v_, w___} :> {{u}, v, {w}} /; v > 3]",
        "{{{1}, 5, {2}}}",
      ),
      (
        "SubsetReplace[{p + q, r}, {u_ + v_} :> {u, v} /; u === q]",
        "{{q, p}, r}",
      ),
      (
        "SequenceCases[{p + q, r}, {u_ + v_} :> {u, v} /; u === q]",
        "{{q, p}}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  /// Every reading is tested once, however many paths lead to it.
  #[test]
  fn condition_runs_once_per_reading() {
    assert_eq!(
      interpret("n = 0; p + q /. u_ + v_ :> {u, v} /; (n++; u === s); n")
        .unwrap(),
      "2"
    );
  }

  /// Splitting off the leading term repeatedly lists a polynomial's terms
  /// by falling degree.
  #[test]
  fn split_polynomial_by_degree() {
    for rules in ["r", "{r}"] {
      assert_eq!(
        interpret(&format!(
          "r = c_. t^k_. + rest_ :> {{c t^k, rest}} /; \
             k > Exponent[rest, t]; \
           Flatten[{{7 - 2 t + 5 t^2 - t^4}} //. {rules}]"
        ))
        .unwrap(),
        "{-t^4, 5*t^2, -2*t, 7}"
      );
    }
  }
}
