use super::*;

mod map_and_part_application {
  use super::*;

  #[test]
  fn map_named_function() {
    // Map of a named Function must apply it (bind the parameter), not append
    // the element as another argument. The closure `i^2 &` captures i.
    assert_eq!(
      interpret("Function[i, i^2 &] /@ Range[3]").unwrap(),
      "{1^2 & , 2^2 & , 3^2 & }"
    );
    assert_eq!(
      interpret("Function[x, x*2] /@ {10, 20}").unwrap(),
      "{20, 40}"
    );
  }

  #[test]
  fn apply_part_result() {
    // A Part result can be applied as a function: a[[i]][args].
    assert_eq!(
      interpret("fs = {1^2 &, 2^2 &, 3^2 &}; fs[[2]][]").unwrap(),
      "4"
    );
    assert_eq!(interpret("g = {f, h}; g[[1]][3]").unwrap(), "f[3]");
  }
}

mod anonymous_function_call {
  use super::*;

  #[test]
  fn identity_anonymous() {
    // #&[1] should return 1
    assert_eq!(interpret("#&[1]").unwrap(), "1");
  }

  #[test]
  fn power_anonymous() {
    // #^2&[{1, 2, 3}] should map squaring
    assert_eq!(interpret("#^2 &[{1, 2, 3}]").unwrap(), "{1, 4, 9}");
  }

  #[test]
  fn anonymous_with_addition() {
    assert_eq!(interpret("#+10&[5]").unwrap(), "15");
  }
}

mod function_name_substitution {
  use super::*;
  use crate::interpreter_tests::case_helpers::assert_case;

  #[test]
  fn builtin_symbol_with_a_value_evaluates_as_head() {
    // `Red`, `Thick`, `Dotted`, … have values, so as a head they evaluate
    // like any symbol with an OwnValue
    assert_case(
      "InputForm[{Red[1], Thick[2], Dashed[x], LightRed[], Black[1]}]",
      "InputForm[{RGBColor[1, 0, 0][1], Thickness[Large][2], Dashing[{Small, Small}][x], RGBColor[1, 0.85, 0.85][], GrayLevel[0][1]}]",
    );
    assert_case(
      "InputForm[Dotted[{1}, 2]]",
      "InputForm[Dashing[{0, Small}][{1}, 2]]",
    );
    // A rule written with one keeps matching data built with it (Huffman
    // Encoding of the Evolution of a Cellular Automaton Demonstration)
    assert_case(
      "Dotted[{a, b}, 1] /. Dotted[u_, v_, w___] :> {u, v}",
      "{{a, b}, 1}",
    );
  }

  #[test]
  fn pass_function_as_argument() {
    clear_state();
    assert_eq!(
      interpret_with_stdout("g[f_] := f[]; g[Print[\"Hello\"] &]")
        .unwrap()
        .stdout,
      "Hello\n"
    );
  }

  #[test]
  fn repeat_with_anonymous_function() {
    clear_state();
    assert_eq!(
      interpret_with_stdout(
        "repeat[f_, n_] := Do[f[], {n}]; repeat[Print[\"hi\"] &, 3]"
      )
      .unwrap()
      .stdout,
      "hi\nhi\nhi\n"
    );
  }
}

mod function_head {
  use super::*;

  // A string or number head stays that atom, not a symbol of that name.
  #[test]
  fn string_and_number_heads_keep_their_type() {
    assert_eq!(
      interpret(r#"{Head[Head["a"[1]]], Head[Head["f" @ x]]}"#).unwrap(),
      "{String, String}"
    );
    assert_eq!(
      interpret(r#"{Head[Head[1[x]]], Head[Head[2.5[x]]]}"#).unwrap(),
      "{Integer, Real}"
    );
    assert_eq!(interpret(r#"MatchQ["a"[1], _String[_]]"#).unwrap(), "True");
    assert_eq!(
      interpret(r#"StringLength["101"[a, b] /. s_[__] :> s]"#).unwrap(),
      "3"
    );
    assert_eq!(interpret(r#"ToString["a"[1]]"#).unwrap(), "a[1]");
  }

  #[test]
  fn function_one_arg_is_pure_function() {
    // Function[body] is equivalent to body &
    assert_eq!(interpret("Function[# + 1][5]").unwrap(), "6");
  }

  #[test]
  fn function_one_arg_with_multiple_slots() {
    assert_eq!(interpret("Function[#1 + #2][3, 4]").unwrap(), "7");
  }

  #[test]
  fn function_named_param_single() {
    assert_eq!(interpret("Function[x, x + 1][5]").unwrap(), "6");
  }

  #[test]
  fn function_named_param_power() {
    assert_eq!(interpret("Function[x, x^2][3]").unwrap(), "9");
  }

  #[test]
  fn function_named_param_multi() {
    assert_eq!(interpret("Function[{x, y}, x + y][3, 4]").unwrap(), "7");
  }

  #[test]
  fn function_named_param_multiply() {
    assert_eq!(interpret("Function[{x, y}, x*y][3, 4]").unwrap(), "12");
  }

  #[test]
  fn function_named_identity() {
    assert_eq!(interpret("Function[x, x][10]").unwrap(), "10");
  }

  // Regression test for https://github.com/ad-si/Woxi/issues/96
  // Pattern variable names must not leak across parameters in lambdas.
  #[test]
  fn function_named_param_no_variable_leak() {
    assert_eq!(
      interpret("Function[{u, a}, {u, a}][a + 1, 42]").unwrap(),
      "{1 + a, 42}"
    );
  }

  #[test]
  fn function_named_param_no_variable_leak_apply() {
    assert_eq!(
      interpret("Apply[Function[{u, a}, {u, a}], {a + 1, 42}]").unwrap(),
      "{1 + a, 42}"
    );
  }

  #[test]
  fn function_named_param_no_variable_leak_select() {
    // Select uses the two-arg utility path
    assert_eq!(
      interpret("Select[{1, 2, 3}, Function[a, a > 1]]").unwrap(),
      "{2, 3}"
    );
  }

  // With[] must also use simultaneous substitution.
  #[test]
  fn with_no_variable_leak() {
    assert_eq!(
      interpret("With[{u = a + 1, a = 42}, {u, a}]").unwrap(),
      "{1 + a, 42}"
    );
  }

  #[test]
  fn function_display_one_arg() {
    // Function[body] displays as body &
    assert_eq!(interpret("Function[# + 1]").unwrap(), "#1 + 1 & ");
  }

  #[test]
  fn function_display_named_single() {
    assert_eq!(
      interpret("Function[x, x + 1]").unwrap(),
      "Function[x, x + 1]"
    );
  }

  #[test]
  fn function_display_named_multi() {
    assert_eq!(
      interpret("Function[{x, y}, x + y]").unwrap(),
      "Function[{x, y}, x + y]"
    );
  }

  // A single-parameter `Function[{y}, body]` keeps its braces on display,
  // distinct from the no-braces form `Function[y, body]`. Matches Wolfram.
  #[test]
  fn function_single_param_preserves_braces() {
    assert_eq!(
      interpret("Function[{y}, f[y]]").unwrap(),
      "Function[{y}, f[y]]"
    );
    assert_eq!(interpret("Function[y, f[y]]").unwrap(), "Function[y, f[y]]");
  }

  // ReplaceAll into the body must preserve the original parameter form:
  // bracketed-in stays bracketed-out, bare stays bare.
  #[test]
  fn function_replace_all_preserves_param_form() {
    assert_eq!(
      interpret("Function[{y}, f[x, y]] /. x -> y").unwrap(),
      "Function[{y}, f[y, y]]"
    );
    assert_eq!(
      interpret("Function[y, f[x, y]] /. x -> y").unwrap(),
      "Function[y, f[y, y]]"
    );
  }

  // Function application does capture-avoiding substitution: when the
  // argument contains an identifier that clashes with an inner Function's
  // bound parameter, the inner parameter is alpha-renamed. Matches
  // Wolfram's convention of appending `$` to the name.
  #[test]
  fn function_application_alpha_renames_captured_params() {
    assert_eq!(
      interpret("Function[{x}, Function[{y}, f[x, y]]][y]").unwrap(),
      "Function[{y$}, f[y, y$]]"
    );
  }

  // A definition's right-hand side is a template: a `Function` parameter that
  // is itself a pattern variable is a slot the caller fills, not a binder. So
  // `Function[s, f]` really does bind the `s` inside the expression passed as
  // `f` — the idiom numerical-inversion code uses to turn `F(s)` into a
  // function of `s`. Previously the parameter was alpha-renamed to `s$` and
  // the body's `s` stayed free, so the function ignored its argument.
  #[test]
  fn definition_rhs_function_param_is_a_template_slot() {
    assert_eq!(
      interpret("qa[f_, s_] := Function[s, f]; qa[1/(1 + s^2), s]").unwrap(),
      "Function[s, (1 + s^2)^(-1)]"
    );
    assert_eq!(
      interpret("qb[f_, s_, v_] := Function[s, f][v]; qb[s^2, s, 3]").unwrap(),
      "9"
    );
    // The caller may name the parameter something else entirely.
    assert_eq!(
      interpret("qc[f_, s_] := Function[s, f]; qc[u^2, u][4]").unwrap(),
      "16"
    );
    // A delayed rule's right-hand side is the same kind of template.
    assert_eq!(
      interpret("qd[s^2, s] /. qd[f_, s_] :> Function[s, f][5]").unwrap(),
      "25"
    );
  }

  // Capture avoidance still applies to a parameter the caller did *not*
  // supply: an incoming value mentioning `y` must not be captured by a
  // literal `Function[y, …]` in the template.
  #[test]
  fn definition_rhs_alpha_renames_unsupplied_params() {
    assert_eq!(
      interpret("h[a_] := Function[y, a + y]; h[y]").unwrap(),
      "Function[y$, y + y$]"
    );
  }

  // Two-stage application with the same name in inner and outer scopes
  // — the inner param (bare) gets renamed on the first step so the second
  // step doesn't see capture. Result is `x^y`, not `y^y`.
  #[test]
  fn function_double_application_resolves_hygiene() {
    assert_eq!(
      interpret("Function[y, Function[x, y^x]][x][y]").unwrap(),
      "x^y"
    );
  }

  // Chained `& [...]` anonymous-function calls: `g[#] & [h[#]] & [5]`
  // parses as `((g[#] &)[h[#]] &)[5]`. The grammar previously allowed
  // only one anonymous-function suffix per Expression, so the outer
  // `& [5]` triggered a parse error. Matches wolframscript output
  // `g[h[5]]`.
  #[test]
  fn anonymous_function_chained_application() {
    assert_eq!(interpret("g[#] & [h[#]] & [5]").unwrap(), "g[h[5]]");
  }

  #[test]
  fn anonymous_function_chained_constant_ignores_inner_slot() {
    // `(f &)[x]` returns `f` regardless of the slot argument, and wrapping
    // that in another `& [y]` still returns `f`.
    assert_eq!(interpret("f & [x] & [y]").unwrap(), "f");
  }

  #[test]
  fn function_assigned_to_variable() {
    clear_state();
    assert_eq!(interpret("f = Function[x, x + 1]; f[10]").unwrap(), "11");
  }

  #[test]
  fn function_multi_param_assigned() {
    clear_state();
    assert_eq!(
      interpret("g = Function[{x, y}, x^2 + y^2]; g[3, 4]").unwrap(),
      "25"
    );
  }

  #[test]
  fn function_in_map() {
    assert_eq!(
      interpret("Map[Function[x, x^2], {1, 2, 3, 4}]").unwrap(),
      "{1, 4, 9, 16}"
    );
  }

  #[test]
  fn function_in_select() {
    assert_eq!(
      interpret("Select[{1, 2, 3, 4, 5}, Function[x, OddQ[x]]]").unwrap(),
      "{1, 3, 5}"
    );
  }

  #[test]
  fn function_in_apply() {
    assert_eq!(
      interpret("Apply[Function[{x, y}, x + y], {10, 20}]").unwrap(),
      "30"
    );
  }

  #[test]
  fn apply_descends_into_binary_op_at_infinity() {
    // Apply[List, expr, {0, Infinity}] must descend into binary ops like
    // Power that the parser leaves as Expr::BinaryOp. Matches wolframscript.
    assert_eq!(
      interpret("Apply[List, a + b * c ^ e * f[g], {0, Infinity}]").unwrap(),
      "{a, {b, {c, e}, {g}}}"
    );
  }

  #[test]
  fn apply_over_alternatives_operator_form() {
    // `a | b | c` is Alternatives[a, b, c] (a flat, associative head stored as
    // a nested BinaryOp); Apply must flatten it. Matches wolframscript.
    assert_eq!(interpret("List @@ (a | b)").unwrap(), "{a, b}");
    assert_eq!(interpret("List @@ (a | b | c)").unwrap(), "{a, b, c}");
    assert_eq!(interpret("Plus @@ (a | b | c)").unwrap(), "a + b + c");
  }

  #[test]
  fn apply_over_alternatives_function_form() {
    assert_eq!(interpret("Apply[List, a | b | c]").unwrap(), "{a, b, c}");
    assert_eq!(interpret("Apply[Times, a | b | c]").unwrap(), "a*b*c");
  }

  #[test]
  fn infix_apply_over_rule_matches_bracket_form() {
    // `f @@ list` (Expr::Apply) and `Apply[f, list]` (a plain function call)
    // are two different code paths that must agree on every head. A `Rule`/
    // `RuleDelayed` is its own Expr variant rather than a FunctionCall, so
    // the infix form was missing this case entirely and returned the Rule
    // unchanged instead of applying to its two parts.
    assert_eq!(interpret("List @@ (1 -> 2)").unwrap(), "{1, 2}");
    assert_eq!(interpret("Apply[List, 1 -> 2]").unwrap(), "{1, 2}");
    assert_eq!(interpret("List @@ (1 :> 2)").unwrap(), "{1, 2}");
    assert_eq!(
      interpret("List @@@ {1 -> 2, 2 -> 3}").unwrap(),
      "{{1, 2}, {2, 3}}"
    );
  }

  #[test]
  fn infix_apply_over_association_matches_bracket_form() {
    // Same underlying bug as the Rule case above: Association is its own
    // Expr variant, and Apply on it maps over the values (not the rules).
    assert_eq!(
      interpret("List @@ <|\"a\" -> 1, \"b\" -> 2|>").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("Apply[List, <|\"a\" -> 1, \"b\" -> 2|>]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn apply_negative_levelspec() {
    // Negative level -k selects subexpressions of Depth k (here -3 means
    // Depth 3 subexpressions). For {{{{{a}}}}} (Depth 6), {2, -3} = {2, 3}.
    assert_eq!(
      interpret("Apply[f, {{{{{a}}}}}, {2, -3}]").unwrap(),
      "{{f[f[{a}]]}}"
    );
  }

  #[test]
  fn function_holdall_body() {
    // Function should not evaluate the body prematurely
    assert_eq!(interpret("Function[x, OddQ[x]][3]").unwrap(), "True");
  }

  #[test]
  fn function_head_is_function() {
    assert_eq!(interpret("Head[Function[x, x + 1]]").unwrap(), "Function");
  }
}

mod paren_anonymous_function {
  use super::*;

  #[test]
  fn paren_anonymous_with_comparison() {
    // (# === "")& is an anonymous function testing for empty string
    // Uses postfix @ operator since direct call syntax is not supported
    assert_eq!(interpret("(# === \"\")& @ \"hello\"").unwrap(), "False");
    assert_eq!(interpret("(# === \"\")& @ \"\"").unwrap(), "True");
  }

  #[test]
  fn paren_anonymous_with_arithmetic() {
    assert_eq!(interpret("(# + 1)& @ 5").unwrap(), "6");
    assert_eq!(interpret("(# * 2 + 3)& @ 4").unwrap(), "11");
  }

  #[test]
  fn paren_anonymous_in_map() {
    assert_eq!(interpret("Map[(# + 1)&, {1, 2, 3}]").unwrap(), "{2, 3, 4}");
  }

  #[test]
  fn paren_anonymous_with_if() {
    assert_eq!(interpret("(If[# > 0, #, 0])& @ 5").unwrap(), "5");
    assert_eq!(interpret("(If[# > 0, #, 0])& @ -3").unwrap(), "0");
  }

  #[test]
  fn paren_anonymous_in_postfix() {
    // If[# === "", i, #]& @ "hello" should return "hello" (strings displayed without quotes)
    assert_eq!(
      interpret("(If[# === \"\", \"empty\", #])& @ \"hello\"").unwrap(),
      "hello"
    );
    assert_eq!(
      interpret("(If[# === \"\", \"empty\", #])& @ \"\"").unwrap(),
      "empty"
    );
  }

  #[test]
  fn paren_anonymous_with_compound_expression() {
    // (expr1; expr2)& should create an anonymous function with CompoundExpression body
    assert_eq!(
      interpret("Reap[Nest[(Sow[#]; 3*# + 1) &, 7, 5]]").unwrap(),
      "{1822, {{7, 22, 67, 202, 607}}}"
    );
  }

  #[test]
  fn paren_anonymous_direct_call() {
    // (expr)&[args] should call the anonymous function directly
    assert_eq!(interpret("(# + 1) &[5]").unwrap(), "6");
    assert_eq!(interpret("(# * 2 + 3) &[4]").unwrap(), "11");
    assert_eq!(interpret("(#1 + #2) &[3, 4]").unwrap(), "7");
  }

  #[test]
  fn function_anonymous_direct_call() {
    // If[...]&[args] should call the anonymous function directly
    assert_eq!(interpret("If[# > 0, #, 0] &[5]").unwrap(), "5");
    assert_eq!(interpret("If[# > 0, #, 0] &[-3]").unwrap(), "0");
  }

  #[test]
  fn list_anonymous_direct_call() {
    // {expr}&[args] should call the anonymous function directly
    assert_eq!(interpret("{#, #^2} &[3]").unwrap(), "{3, 9}");
    assert_eq!(interpret("{#1, #2, #1 + #2} &[2, 5]").unwrap(), "{2, 5, 7}");
  }

  #[test]
  fn paren_call_with_ampersand_inside() {
    // (expr &)[args] — anonymous function with & inside parens, called with bracket args
    assert_eq!(interpret("(# + 1 &)[5]").unwrap(), "6");
    assert_eq!(interpret("(#^2 &)[3]").unwrap(), "9");
    assert_eq!(interpret("(#1 + #2 &)[3, 4]").unwrap(), "7");
  }

  #[test]
  fn paren_call_derivative_anonymous() {
    // (D[#, x] &)[expr] — derivative as anonymous function with & inside parens
    assert_eq!(
      interpret("(D[#, x] &)[x^3 + Sin[x]]").unwrap(),
      "3*x^2 + Cos[x]"
    );
  }

  #[test]
  fn paren_call_if_anonymous() {
    // (If[...] &)[args] — If as anonymous function with & inside parens
    assert_eq!(interpret("(If[# > 0, #, -#] &)[5]").unwrap(), "5");
    assert_eq!(interpret("(If[# > 0, #, -#] &)[-5]").unwrap(), "5");
  }

  #[test]
  fn paren_call_chained() {
    // (expr)[a][b] — chained calls on parenthesized expression
    assert_eq!(interpret("(# &)[#^2 &][3]").unwrap(), "9");
  }
}

mod part_anonymous_function {
  use super::*;

  #[test]
  fn slot_part_simple() {
    // #[[n]]& extracts the nth element
    assert_eq!(interpret("#[[2]] &[{3, 4, 5}]").unwrap(), "4");
    assert_eq!(interpret("#[[1]] &[{10, 20, 30}]").unwrap(), "10");
    assert_eq!(interpret("#[[3]] &[{10, 20, 30}]").unwrap(), "30");
  }

  #[test]
  fn slot_part_in_list_anonymous() {
    // {#[[1]], #[[2]]}& is a list anonymous function with Part extracts
    assert_eq!(interpret("{#[[2]], #[[1]]} &[{3, 4}]").unwrap(), "{4, 3}");
  }

  #[test]
  fn slot_part_with_arithmetic() {
    // #[[1]] + #[[2]]& performs arithmetic on parts
    assert_eq!(interpret("#[[1]] + #[[2]] &[{3, 4}]").unwrap(), "7");
    assert_eq!(interpret("#[[1]] * #[[2]] &[{5, 6}]").unwrap(), "30");
  }

  #[test]
  fn slot_part_in_nest() {
    // Fibonacci via Nest with Part-based anonymous function
    assert_eq!(
      interpret("Nest[{#[[2]], #[[1]] + #[[2]]} &, {0, 1}, 10]").unwrap(),
      "{55, 89}"
    );
  }

  #[test]
  fn slot_part_in_map() {
    // Map with Part-based anonymous function
    assert_eq!(
      interpret("Map[#[[1]] &, {{1, 2}, {3, 4}, {5, 6}}]").unwrap(),
      "{1, 3, 5}"
    );
  }

  #[test]
  fn slot_part_without_anonymous_function() {
    // Part extraction on slots in evaluated contexts (no &)
    assert_eq!(interpret("{1, 2, 3}[[2]]").unwrap(), "2");
    assert_eq!(interpret("x = {10, 20, 30}; x[[3]]").unwrap(), "30");
  }
}

mod postfix_with_anonymous_function {
  use super::*;

  // The right side of `//` is any expression binding tighter than `//`;
  // `x // f /@ # &` used to be a parse error.
  #[test]
  fn right_side_is_a_whole_operator_expression() {
    for (code, full_form) in [
      ("x // f /@ # &", "Function[Map[f, Slot[1]]][x]"),
      ("x // f@#&", "Function[f[Slot[1]]][x]"),
      ("x // a + b", "Plus[a, b][x]"),
      ("x // f /. f -> g", "ReplaceAll[f, Rule[f, g]][x]"),
      ("x // f[#]& /@ y", "Map[Function[f[Slot[1]]], y][x]"),
      ("x // f & // g", "g[Function[f][x]]"),
      ("x // f = 3", "Set[f[x], 3]"),
      ("x // f === g", "SameQ[f, g][x]"),
    ] {
      assert_eq!(
        interpret(&format!("ToString[FullForm[Hold[{code}]]]")).unwrap(),
        format!("Hold[{full_form}]"),
        "{code}"
      );
    }
    assert_eq!(interpret("{1, 2} // (# + 1 &) /@ # &").unwrap(), "{2, 3}");
  }

  #[test]
  fn postfix_at_with_simple_anonymous() {
    assert_eq!(interpret("#^2& @ 3").unwrap(), "9");
    assert_eq!(interpret("#+1& @ 5").unwrap(), "6");
  }

  #[test]
  fn postfix_at_with_function_anonymous() {
    assert_eq!(interpret("Sqrt[#]& @ 16").unwrap(), "4");
  }

  #[test]
  fn postfix_at_with_string_result() {
    // Anonymous function that returns a string (strings displayed without quotes)
    assert_eq!(
      interpret("If[# > 0, \"positive\", \"non-positive\"]& @ 5").unwrap(),
      "positive"
    );
    assert_eq!(
      interpret("If[# > 0, \"positive\", \"non-positive\"]& @ -3").unwrap(),
      "non-positive"
    );
  }

  #[test]
  fn postfix_at_preserves_string_arg() {
    // When the argument is a string, it should be preserved
    assert_eq!(interpret("StringLength[#]& @ \"hello\"").unwrap(), "5");
  }
}

mod prefix_application_associativity {
  use super::*;

  #[test]
  fn right_associative_chaining() {
    // f @ g @ x should be f[g[x]] (right-associative)
    assert_eq!(
      interpret("Double[x_] := x * 2; Double @ Sin @ (Pi/2)").unwrap(),
      "2"
    );
  }

  #[test]
  fn single_prefix() {
    assert_eq!(interpret("Sqrt @ 16").unwrap(), "4");
  }
}

mod operator_precedence_at_map_apply {
  use super::*;

  #[test]
  fn apply_looser_than_map() {
    // @@ binds looser than /@ — f @@ g /@ h = Apply[f, Map[g, h]]
    assert_eq!(
      interpret("StringJoin @@ ToString /@ IntegerDigits[50, 2]").unwrap(),
      "110010"
    );
  }

  #[test]
  fn prefix_at_tighter_than_map() {
    // @ binds tighter than /@ — f @ g /@ h = Map[f[g], h]
    assert_eq!(
      interpret("FullForm[Hold[f @ g /@ h]]").unwrap(),
      "FullForm[Hold[f[g] /@ h]]"
    );
  }

  #[test]
  fn prefix_at_tighter_than_apply() {
    // @ binds tighter than @@ — f @ g @@ h = Apply[f[g], h]
    assert_eq!(
      interpret("FullForm[Hold[f @ g @@ h]]").unwrap(),
      "FullForm[Hold[f[g] @@ h]]"
    );
  }

  #[test]
  fn map_apply_operand_power_is_parenthesized() {
    // Apply/Map/MapApply bind tighter than Power, so a Power operand must keep
    // its parentheses or the printed form re-parses as `(f @@ a)^k`.
    assert_eq!(
      interpret("Hold[Plus @@ (a^k)]").unwrap(),
      "Hold[Plus @@ (a^k)]"
    );
    assert_eq!(interpret("Hold[f /@ (a^k)]").unwrap(), "Hold[f /@ (a^k)]");
    assert_eq!(interpret("Hold[f @@@ (a^k)]").unwrap(), "Hold[f @@@ (a^k)]");
    assert_eq!(interpret("Hold[(a^b) @@ x]").unwrap(), "Hold[(a^b) @@ x]");
    assert_eq!(
      interpret("Hold[(Plus @@ a)^k]").unwrap(),
      "Hold[Plus @@ a^k]"
    );
  }

  #[test]
  fn anon_func_map_continuation() {
    // f & /@ {1, 2} — & then /@ should work even for single-term body
    assert_eq!(
      interpret("FullForm[Hold[f & /@ g @ h]]").unwrap(),
      "FullForm[Hold[(f & ) /@ g[h]]]"
    );
  }

  #[test]
  fn anon_func_single_term_with_map() {
    // x & /@ {1, 2} — single identifier before & with Map continuation
    assert_eq!(interpret("42 & /@ {1, 2, 3}").unwrap(), "{42, 42, 42}");
  }

  #[test]
  fn anon_func_map_then_replace_all() {
    // f[#] & /@ list /. rules — Map's pure-function body, then /@, then
    // /. must all chain after the single &, matching the extremely common
    // Wolfram idiom `pureFunction & /@ list /. rules`.
    assert_eq!(
      interpret("f[#] & /@ {1, 2, 3} /. f[x_] -> x + 1").unwrap(),
      "{2, 3, 4}"
    );
  }

  #[test]
  fn anon_func_map_then_replace_all_full_form() {
    assert_eq!(
      interpret("FullForm[Hold[f & /@ g /. h -> k]]").unwrap(),
      "FullForm[Hold[(f & ) /@ g /. h -> k]]"
    );
  }

  #[test]
  fn anon_func_map_then_replace_repeated() {
    // & followed by /@ (Map) and then //. (ReplaceRepeated) — the same
    // interleaving as anon_func_map_then_replace_all, but with the
    // repeated-replacement variant.
    assert_eq!(
      interpret("f[#] & /@ {1, 2, 3} //. f[x_] -> x + 1").unwrap(),
      "{2, 3, 4}"
    );
  }
}

mod variable_as_function_head {
  use super::*;

  #[test]
  fn variable_holding_function_name() {
    clear_state();
    assert_eq!(
      interpret("t = Flatten; t @ {{1, 2}, {3, 4}}").unwrap(),
      "{1, 2, 3, 4}"
    );
  }

  #[test]
  fn variable_in_apply() {
    clear_state();
    assert_eq!(interpret("f = Plus; f @@ {1, 2, 3}").unwrap(), "6");
  }

  #[test]
  fn variable_in_map() {
    clear_state();
    assert_eq!(
      interpret("f = ToString; f /@ {1, 2, 3}").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn variable_in_function_call() {
    clear_state();
    assert_eq!(interpret("f = Length; f[{1, 2, 3}]").unwrap(), "3");
  }
}

mod expression_level_anonymous_function {
  use super::*;

  #[test]
  fn multi_operator_body() {
    // #^2 + 1 & — body has multiple operators, not just Slot op Term
    assert_eq!(interpret("Map[#^2 + 1 &, {3, 0}]").unwrap(), "{10, 1}");
    assert_eq!(interpret("Map[# * 2 - 3 &, {5, 10}]").unwrap(), "{7, 17}");
  }

  #[test]
  fn replace_all_body() {
    // # /. {rules} & — body contains ReplaceAll with conditional patterns
    assert_eq!(
      interpret(
        "Map[# /. {n_ /; EvenQ[n] :> n/2, n_ /; OddQ[n] :> 3 n + 1} &, {27, 6}]"
      )
      .unwrap(),
      "{82, 3}"
    );
  }

  #[test]
  fn replace_all_simple_rule() {
    // # /. rule & — body contains ReplaceAll with a single rule
    assert_eq!(
      interpret("Map[# /. x_ /; x > 3 :> 0 &, {1, 2, 5, 4, 3}]").unwrap(),
      "{1, 2, 0, 0, 3}"
    );
  }

  #[test]
  fn nestlist_collatz() {
    // Full Collatz sequence via NestList with ReplaceAll in anonymous function
    assert_eq!(
      interpret("NestList[# /. {n_ /; EvenQ[n] :> n/2, n_ /; OddQ[n] :> 3 n + 1} &, 27, 10]")
        .unwrap(),
      "{27, 82, 41, 124, 62, 31, 94, 47, 142, 71, 214}"
    );
  }

  #[test]
  fn replace_all_variable_rules() {
    // # /. r & — RHS of /. is a variable holding rules
    assert_eq!(
      interpret("r = {x -> 1, y -> 2}; {x, y, z} /. r").unwrap(),
      "{1, 2, z}"
    );
    // In anonymous function context
    assert_eq!(
      interpret("r = {x_ /; EvenQ[x] :> x/2}; Map[# /. r &, {4, 7}]").unwrap(),
      "{2, 7}"
    );
    // Nest with variable rules
    assert_eq!(
      interpret("r = {a -> b, b -> c}; Nest[# /. r &, a, 2]").unwrap(),
      "c"
    );
  }

  #[test]
  fn replace_repeated_variable_rules() {
    // # //. r — RHS of //. is a variable holding rules
    assert_eq!(interpret("r = {a -> b, b -> c}; a //. r").unwrap(), "c");
  }

  #[test]
  fn replace_repeated_with_pattern() {
    // ReplaceRepeated should handle pattern rules like f[y_] -> y
    assert_eq!(interpret("f[f[f[x]]] //. f[y_] -> y").unwrap(), "x");
    assert_eq!(
      interpret("ReplaceRepeated[f[f[f[x]]], f[y_] -> y]").unwrap(),
      "x"
    );
  }

  #[test]
  fn replace_repeated_evaluates_after_substitution() {
    // After substitution, the result should be re-evaluated
    assert_eq!(interpret("x^2 //. x -> 3").unwrap(), "9");
    assert_eq!(interpret("{1 + a, 2 + a} //. a -> 0").unwrap(), "{1, 2}");
  }

  #[test]
  fn replace_repeated_max_iterations_option() {
    use woxi::interpret_with_stdout;
    // ReplaceRepeated accepts a MaxIterations -> n option (a third argument):
    // it applies the rule at most n times and, when it stops because the
    // bound was hit while the result is still changing, emits the
    // ReplaceRepeated::rrlim message (matching wolframscript).
    let r = interpret_with_stdout(
      "ReplaceRepeated[x, x :> x + 1, MaxIterations -> 3]",
    )
    .unwrap();
    assert_eq!(r.result, "3 + x");
    assert!(
      r.warnings.iter().any(|w| w
        .contains("ReplaceRepeated::rrlim: Exiting after x scanned 3 times.")),
      "expected rrlim message, got {:?}",
      r.warnings
    );

    // MaxIterations -> 0 performs no rewriting but still reports the limit
    // (because one scan would change the result).
    let r0 = interpret_with_stdout(
      "ReplaceRepeated[x, x :> x + 1, MaxIterations -> 0]",
    )
    .unwrap();
    assert_eq!(r0.result, "x");
    assert!(r0.warnings.iter().any(|w| w.contains("scanned 0 times.")));

    // MaxIterations -> 1 performs exactly one scan.
    assert_eq!(
      interpret("ReplaceRepeated[x, x :> x + 1, MaxIterations -> 1]").unwrap(),
      "1 + x"
    );
  }

  #[test]
  fn replace_repeated_max_iterations_converges_quietly() {
    use woxi::interpret_with_stdout;
    // When the rewrite reaches a fixed point within the bound, there is no
    // rrlim message.
    let r = interpret_with_stdout(
      "ReplaceRepeated[f[f[f[x]]], f[y_] -> y, MaxIterations -> 10]",
    )
    .unwrap();
    assert_eq!(r.result, "x");
    assert!(
      !r.warnings.iter().any(|w| w.contains("rrlim")),
      "unexpected rrlim message: {:?}",
      r.warnings
    );
  }

  #[test]
  fn replace_repeated_default_limit_reports_rrlim() {
    use woxi::interpret_with_stdout;
    // A non-terminating rewrite hits the default MaxIterations of 65536 and
    // reports it, matching wolframscript's `x //. x :> x + 1`.
    let r = interpret_with_stdout("x //. x :> x + 1").unwrap();
    assert_eq!(r.result, "65536 + x");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("scanned 65536 times.")),
      "expected default-limit rrlim message, got {:?}",
      r.warnings
    );
  }

  #[test]
  fn postfix_application_body() {
    // body // func & — body contains postfix application
    assert_eq!(
      interpret("Map[# // Abs &, {-3, 2, -1}]").unwrap(),
      "{3, 2, 1}"
    );
  }

  #[test]
  fn existing_forms_still_work() {
    // Simple: Slot op Term (uses SimpleAnonymousFunction)
    assert_eq!(interpret("Map[# + 1 &, {5}]").unwrap(), "{6}");
    // Function call (uses FunctionAnonymousFunction)
    assert_eq!(interpret("Map[Sin[#] &, {0}]").unwrap(), "{0}");
    // Paren (uses ParenAnonymousFunction)
    assert_eq!(interpret("(# + 1) &[5]").unwrap(), "6");
    // List (uses ListAnonymousFunction)
    assert_eq!(interpret("{#, #^2} &[3]").unwrap(), "{3, 9}");
  }
}

mod parallel_map {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("ParallelMap[f, {1, 2, 3}]").unwrap(),
      "{f[1], f[2], f[3]}"
    );
  }

  #[test]
  fn with_function() {
    assert_eq!(
      interpret("ParallelMap[#^2 &, {1, 2, 3}]").unwrap(),
      "{1, 4, 9}"
    );
  }

  // ParallelMap[f, expr, levelspec] should behave like Map[f, expr,
  // levelspec] (we don't actually parallelize in Woxi). With levelspec
  // 2, f is applied at levels 1 AND 2, so the squared leaves get
  // squared again by the outer mapping into the list.
  #[test]
  fn with_level_spec_integer() {
    assert_eq!(
      interpret("ParallelMap[#^2 &, {{1, 2}, {3, 4}}, 2]").unwrap(),
      "{{1, 16}, {81, 256}}"
    );
  }

  // Levelspec {1, 2} applies f at level 1 and 2 — same as 2 here.
  #[test]
  fn with_level_spec_range() {
    assert_eq!(
      interpret("ParallelMap[#^2 &, {{1, 2}, {3, 4}}, {1, 2}]").unwrap(),
      "{{1, 16}, {81, 256}}"
    );
  }

  // Named function shows the nesting clearly.
  #[test]
  fn with_level_spec_named_function() {
    assert_eq!(
      interpret("ParallelMap[f, {{a, b}, {c, d}}, 2]").unwrap(),
      "{f[{f[a], f[b]}], f[{f[c], f[d]}]}"
    );
  }
}

mod map_apply_function {
  use super::*;

  #[test]
  fn map_apply_basic() {
    assert_eq!(
      interpret("MapApply[f, {{a, b}, {c, d}}]").unwrap(),
      "{f[a, b], f[c, d]}"
    );
  }

  #[test]
  fn map_apply_with_plus() {
    assert_eq!(
      interpret("MapApply[Plus, {{1, 2}, {3, 4}}]").unwrap(),
      "{3, 7}"
    );
  }

  #[test]
  fn map_apply_with_times() {
    assert_eq!(
      interpret("MapApply[Times, {{2, 3}, {4, 5}}]").unwrap(),
      "{6, 20}"
    );
  }

  #[test]
  fn map_apply_matches_operator_form() {
    // MapApply[f, list] should give the same result as f @@@ list
    assert_eq!(
      interpret("MapApply[f, {{a, b}, {c, d}}]").unwrap(),
      interpret("f @@@ {{a, b}, {c, d}}").unwrap()
    );
  }

  #[test]
  fn map_apply_with_user_function() {
    assert_eq!(
      interpret("g[x_, y_] := x + y; MapApply[g, {{1, 2}, {3, 4}}]").unwrap(),
      "{3, 7}"
    );
  }

  #[test]
  fn map_apply_empty_list() {
    assert_eq!(interpret("MapApply[f, {}]").unwrap(), "{}");
  }

  #[test]
  fn map_apply_single_element() {
    assert_eq!(
      interpret("MapApply[f, {{a, b, c}}]").unwrap(),
      "{f[a, b, c]}"
    );
  }

  #[test]
  fn map_apply_with_pure_function() {
    assert_eq!(
      interpret("MapApply[Function[{x, y}, x^y], {{2, 3}, {3, 2}}]").unwrap(),
      "{8, 9}"
    );
  }
}

mod block_map {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("BlockMap[g, {a, b, c, d, e, h}, 2]").unwrap(),
      "{g[{a, b}], g[{c, d}], g[{e, h}]}"
    );
  }

  #[test]
  fn with_total() {
    assert_eq!(
      interpret("BlockMap[Total, {1, 2, 3, 4, 5, 6}, 2]").unwrap(),
      "{3, 7, 11}"
    );
  }

  #[test]
  fn block_size_3() {
    assert_eq!(
      interpret("BlockMap[g, {a, b, c, d, e, h}, 3]").unwrap(),
      "{g[{a, b, c}], g[{d, e, h}]}"
    );
  }

  #[test]
  fn drops_remainder() {
    assert_eq!(
      interpret("BlockMap[g, {a, b, c, d, e}, 3]").unwrap(),
      "{g[{a, b, c}]}"
    );
  }

  #[test]
  fn with_offset_1() {
    assert_eq!(
      interpret("BlockMap[g, {a, b, c, d, e}, 3, 1]").unwrap(),
      "{g[{a, b, c}], g[{b, c, d}], g[{c, d, e}]}"
    );
  }

  #[test]
  fn with_offset_2() {
    assert_eq!(
      interpret("BlockMap[g, {a, b, c, d, e, h, i}, 3, 2]").unwrap(),
      "{g[{a, b, c}], g[{c, d, e}], g[{e, h, i}]}"
    );
  }

  // A single-element block specification {n} is equivalent to the integer n
  // (non-overlapping blocks), matching wolframscript.
  #[test]
  fn block_spec_single_element() {
    assert_eq!(
      interpret("BlockMap[f, Range[6], {2}]").unwrap(),
      "{f[{1, 2}], f[{3, 4}], f[{5, 6}]}"
    );
    assert_eq!(
      interpret("BlockMap[f, Range[6], {3}]").unwrap(),
      "{f[{1, 2, 3}], f[{4, 5, 6}]}"
    );
    // Leftover elements that don't fill a block are dropped.
    assert_eq!(
      interpret("BlockMap[f, Range[7], {2}]").unwrap(),
      "{f[{1, 2}], f[{3, 4}], f[{5, 6}]}"
    );
    assert_eq!(
      interpret("BlockMap[Total, Range[10], {2}]").unwrap(),
      "{3, 7, 11, 15, 19}"
    );
  }
}

mod operate {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("Operate[p, f[a, b]]").unwrap(), "p[f][a, b]");
  }

  #[test]
  fn level_1() {
    assert_eq!(interpret("Operate[p, f[a, b], 1]").unwrap(), "p[f][a, b]");
  }

  #[test]
  fn level_0() {
    assert_eq!(
      interpret("Operate[p, f[a][b][c], 0]").unwrap(),
      "p[f[a][b][c]]"
    );
  }

  #[test]
  fn atomic_argument_unchanged() {
    // Operate[p, f] — f is atomic, nothing to operate on; return f unchanged.
    assert_eq!(interpret("Operate[p, f]").unwrap(), "f");
  }

  #[test]
  fn depth_exceeds_nesting_returns_unchanged() {
    // f[a][b][c] has nesting depth 3; Operate at depth 4 returns it unchanged.
    assert_eq!(
      interpret("Operate[p, f[a][b][c], 4]").unwrap(),
      "f[a][b][c]"
    );
  }

  #[test]
  fn level_3_on_triple_curried() {
    // Operate[p, f[a][b][c], 3] wraps the innermost symbol `f`.
    assert_eq!(
      interpret("Operate[p, f[a][b][c], 3]").unwrap(),
      "p[f][a][b][c]"
    );
  }
}

mod dimension_mismatch_returns_unevaluated {
  use super::*;

  #[test]
  fn thread_unequal_lengths() {
    // Thread with unequal length lists should return unevaluated, not error
    assert_eq!(
      interpret("Thread[f[{a, b, c}, {1, 2}]]").unwrap(),
      "f[{a, b, c}, {1, 2}]"
    );
  }

  #[test]
  fn map_thread_unequal_lengths() {
    assert_eq!(
      interpret("MapThread[f, {{a, b}, {1, 2, 3}}]").unwrap(),
      "MapThread[f, {{a, b}, {1, 2, 3}}]"
    );
  }

  #[test]
  fn transpose_ragged() {
    assert_eq!(
      interpret("Transpose[{{1, 2}, {3}}]").unwrap(),
      "Transpose[{{1, 2}, {3}}]"
    );
  }

  #[test]
  fn association_thread_unequal() {
    assert_eq!(
      interpret("AssociationThread[{a, b, c}, {1, 2}]").unwrap(),
      "AssociationThread[{a, b, c}, {1, 2}]"
    );
  }

  #[test]
  fn inner_incompatible() {
    assert_eq!(
      interpret("Inner[f, {a, b}, {x, y, z}, g]").unwrap(),
      "Inner[f, {a, b}, {x, y, z}, g]"
    );
  }
}

mod named_function_arity_check {
  use super::*;

  // Sequence arguments are spliced before the parameters are filled, as
  // for any call.
  #[test]
  fn sequence_arguments_are_spliced() {
    assert_eq!(
      interpret(
        "f = Function[{t, a, b, c}, {t, a, b, c}]; \
         {f[0, Sequence @@ {1, 2, 3}], With[{p = {1, 2, 3}}, f[0, Sequence @@ p]], \
          Function[{a, b}, a + b][Sequence @@ {1, 2}], (#2 &)[Sequence @@ {1, 2}]}"
      )
      .unwrap(),
      "{{0, 1, 2, 3}, {0, 1, 2, 3}, 3, 2}"
    );
  }

  #[test]
  fn too_few_args_returns_unevaluated() {
    // Function[{x, y}, body] called with 1 argument should not partially bind
    assert_eq!(
      interpret("Function[{x, y}, x + y][{1, 2}]").unwrap(),
      "Function[{x, y}, x + y][{1, 2}]"
    );
  }

  #[test]
  fn exact_args_works() {
    assert_eq!(interpret("Function[{x, y}, x + y][1, 2]").unwrap(), "3");
  }

  #[test]
  fn single_param_single_arg_works() {
    assert_eq!(interpret("Function[{x}, x^2][3]").unwrap(), "9");
  }

  #[test]
  fn sequence_argument_splices_into_parameters() {
    assert_eq!(
      interpret("Function[{x, y}, {x, y}][Sequence @@ {1, 2}]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn literal_sequence_argument_splices_into_parameters() {
    assert_eq!(
      interpret("Function[{x, y}, x + y][Sequence[1, 2]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn sequence_argument_splices_into_slots() {
    assert_eq!(
      interpret("Function[{#1, #2}][Sequence @@ {1, 2}]").unwrap(),
      "{1, 2}"
    );
  }

  /// `Function[Null, body]` is the idiom Button/Manipulate action code
  /// (and the front end's own generated wrappers) use for a niladic
  /// function: `Null` in the parameter-spec position means "bind
  /// nothing", not "a parameter literally named Null". Regression: this
  /// used to be parsed as a one-name parameter list, so calling it with
  /// zero arguments (its normal calling convention, e.g. an Association
  /// of closures like `<|"do" -> Function[Null, x = x + 1]|>` invoked as
  /// `cmds["do"][]`) wrongly raised `Function::fpct` and returned
  /// unevaluated instead of running the body.
  #[test]
  fn function_null_is_a_niladic_function() {
    assert_eq!(
      interpret("x = 1; f = Function[Null, x = x + 1]; f[]; x").unwrap(),
      "2"
    );
    // Arguments without a slot are ignored.
    assert_eq!(interpret("Function[Null, 42][1, 2, 3]").unwrap(), "42");
  }

  /// `Function[Null, body, attrs]` fills the slots of `body` like `body &`.
  #[test]
  fn function_with_null_params_fills_slots() {
    for (input, expected) in [
      ("Function[Null, # + 1][2]", "3"),
      ("Function[Null, Hold[##]][1 + 1, 2, 3]", "Hold[2, 2, 3]"),
      (
        "Function[Null, Hold[##], HoldAll][1 + 1, 2, 3]",
        "Hold[1 + 1, 2, 3]",
      ),
      (
        "Function[Null, Hold[#2], HoldAll][1 + 1, 2 + 2]",
        "Hold[2 + 2]",
      ),
      (
        "Function[Null, Hold[#1, #2], HoldFirst][1 + 1, 2 + 2]",
        "Hold[1 + 1, 4]",
      ),
      (
        "Function[Null, Hold[#1, #2], HoldRest][1 + 1, 2 + 2]",
        "Hold[2, 2 + 2]",
      ),
      (
        "Function[Null, Hold[##2], {HoldAll}][1 + 1, 2 + 2, 3 + 3]",
        "Hold[2 + 2, 3 + 3]",
      ),
      ("Function[Null, Hold[##], HoldAll][]", "Hold[]"),
      (
        "Function[Null, Hold[##], Listable][{1, 2}, {3, 4}]",
        "{Hold[1, 3], Hold[2, 4]}",
      ),
      (
        "Function[Null, Hold[##], HoldAll][1 + 1, Sequence[2, 3]]",
        "Hold[1 + 1, 2, 3]",
      ),
      (
        "Function[Null, Hold[##], HoldAll] @@ Hold[1 + 1, 2 + 2]",
        "Hold[1 + 1, 2 + 2]",
      ),
      (
        "Function[Null, Hold[#], HoldAll] /@ {1 + 1, 2}",
        "{Hold[2], Hold[2]}",
      ),
      ("Function[Null, If[# < 1, 1, # #0[# - 1]]][4]", "24"),
      (
        "Function[Null, If[# < 1, 1, # #0[# - 1]], HoldFirst][4]",
        "24",
      ),
      ("Function[Null, #a][<|\"a\" -> 1|>]", "1"),
      ("Select[{1, 2, 3}, Function[Null, # > 1]]", "{2, 3}"),
      ("Fold[Function[Null, #1 + #2], 0, {1, 2, 3}]", "6"),
      (
        "Function[Null, Hold[#], HoldAll][Unevaluated[1 + 1]]",
        "Hold[1 + 1]",
      ),
      ("Array[Function[Null, #1 + #2], {2, 2}]", "{{2, 3}, {3, 4}}"),
      // `{}` is no parameters, and leaves the slots alone.
      ("Function[{}, # + 1][2]", "1 + #1"),
      ("Function[{}, Hold[##], HoldAll][1, 2]", "Hold[##1]"),
      ("Function[Null, #] === Function[{}, #]", "False"),
      ("Function[Null, #] === (# &)", "False"),
      ("{Function[Null, #][[1]]}", "{Null}"),
      ("Function[Null, # + 1]", "Function[Null, #1 + 1]"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  /// The slots of a nested `Function[body]` or `Function[Null, body]` are its
  /// own; those of one with parameters belong to the function around it.
  #[test]
  fn nested_slot_functions_keep_their_slots() {
    for (input, expected) in [
      ("(Function[# + 1][5] + #) &[1]", "7"),
      ("(Function[Null, # + 1][5] + #) &[1]", "7"),
      ("(Function[Null, # + 1, HoldAll][5] + #) &[1]", "7"),
      ("Function[Null, #^2 & /@ {##}, HoldAll][2, 3]", "{4, 9}"),
      (
        "Function[Null, Function[x, Hold[x, #], HoldAll][3 + 3], HoldAll]\
         [1 + 1]",
        "Hold[3 + 3, 1 + 1]",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  /// A Command-pattern factory returning an Association of `Function[Null,
  /// …]` handlers (a common Demonstrations undo/redo idiom: `HoldFirst` on
  /// the factory so the receiver is held by name, letting the returned
  /// closures mutate the caller's variable) must be callable through the
  /// association lookup, each niladic handler closing over the enclosing
  /// `Module`'s locals rather than binding "Null" as a variable.
  #[test]
  fn function_null_closure_in_association_is_callable() {
    assert_eq!(
      interpret(
        "SetAttributes[makeCmd, HoldFirst]; \
         makeCmd[receiver_] := Module[{old}, \
           <|\"do\" -> Function[Null, old = receiver; receiver = old + 10], \
             \"revert\" -> Function[Null, receiver = old]|>]; \
         r = 1; cmds = makeCmd[r]; cmds[\"do\"][]; r"
      )
      .unwrap(),
      "11"
    );
    assert_eq!(
      interpret(
        "SetAttributes[makeCmd2, HoldFirst]; \
         makeCmd2[receiver_] := Module[{old}, \
           <|\"do\" -> Function[Null, old = receiver; receiver = old + 10], \
             \"revert\" -> Function[Null, receiver = old]|>]; \
         r = 1; cmds = makeCmd2[r]; cmds[\"do\"][]; cmds[\"revert\"][]; r"
      )
      .unwrap(),
      "1"
    );
  }

  /// The Demonstrations `Initialization` idiom: a factory closes over
  /// several packed arrays that are handed to it in one list.
  #[test]
  fn factory_applied_to_packed_arrays_from_one_list() {
    assert_eq!(
      interpret(
        "parts = Developer`ToPackedArray /@ {{1, 2}, {3, 4.}}; \
         Function[{u, v}, u + v][Sequence @@ parts]"
      )
      .unwrap(),
      "{4, 6.}"
    );
  }
}

mod slot_zero_self_reference {
  use super::*;

  #[test]
  fn factorial_via_slot_zero() {
    // Classic recursive anonymous-function idiom.
    assert_eq!(interpret("If[#1<=1, 1, #1 #0[#1-1]]& [5]").unwrap(), "120");
  }

  #[test]
  fn factorial_via_slot_zero_larger() {
    assert_eq!(
      interpret("If[#1<=1, 1, #1 #0[#1-1]]& [10]").unwrap(),
      "3628800"
    );
  }

  #[test]
  fn unnumbered_slot_self_reference() {
    assert_eq!(interpret("If[# <= 1, 1, # #0[#-1]]& [4]").unwrap(), "24");
  }

  // #0 must self-reference through the prefix-application form `#0@arg`, not
  // only the bracket form `#0[arg]`. Regression: the slot-zero substitution
  // pass did not descend into Expr::PrefixApply, so `#0` was wrongly filled
  // with the first argument (e.g. `fact[5]` produced `5*5[4]`).
  #[test]
  fn factorial_via_slot_zero_prefix_apply() {
    assert_eq!(
      interpret("If[# <= 1, 1, # * #0@(# - 1)]& [5]").unwrap(),
      "120"
    );
  }

  // Mirrors the balanced-ternary `tobt` idiom: `#0@Quotient[...]` recursion.
  #[test]
  fn slot_zero_prefix_apply_with_quotient() {
    assert_eq!(
      interpret(r#"If[# == 0, "z", #0@Quotient[#, 3]]& [10]"#).unwrap(),
      "z"
    );
  }

  // #0 self-reference must also survive inside a ReplaceAll right-hand side.
  #[test]
  fn slot_zero_inside_replace_all() {
    assert_eq!(
      interpret("If[# <= 0, 0, (# + #0[# - 1]) /. x_ -> x]& [4]").unwrap(),
      "10"
    );
  }

  // #0 self-reference through the Apply form `#0 @@ {arg}` (Expr::Apply).
  #[test]
  fn factorial_via_slot_zero_apply() {
    assert_eq!(
      interpret("If[# <= 1, 1, # * #0 @@ {# - 1}]& [5]").unwrap(),
      "120"
    );
  }

  // #0 self-reference through the Map form `#0 /@ list` (Expr::MapApply):
  // recursively totals an arbitrarily nested list.
  #[test]
  fn slot_zero_via_map_over_nested_list() {
    assert_eq!(
      interpret("If[ListQ[#], Total[#0 /@ #], #]& [{1, {2, 3}, {{4}}}]")
        .unwrap(),
      "10"
    );
  }
}

mod sub_value_assignments {
  use super::*;

  #[test]
  fn set_delayed_sub_value_returns_null() {
    // f[1][x_] := x is a SubValue assignment; return Null so the CLI shows
    // no output (matches wolframscript's surface behavior).
    clear_state();
    assert_eq!(interpret("freshSubA[1][x_] := x").unwrap(), "\0");
  }

  #[test]
  fn set_delayed_deep_sub_value_returns_null() {
    clear_state();
    assert_eq!(interpret("freshSubB[a][b][c] := whatever").unwrap(), "\0");
  }
}

mod dynamic_head_apply {
  use super::*;

  // Regression: `If[cond, A, B] @ x` must evaluate the head before
  // applying it, so the result is `B[x]` (or `A[x]`), not the 4-arg form
  // `If[cond, A, B, x]` which would silently drop x. Same for `// f`.
  // Surfaced via primeTurn[80] in the Spiral of Prime Numbers notebook,
  // where `If[dot, AbsolutePointSize, AbsoluteThickness]@Large` lost
  // its argument and the blue line never rendered.

  #[test]
  fn prefix_apply_with_if_head() {
    assert_eq!(
      interpret(
        "FullForm[If[False, AbsolutePointSize, AbsoluteThickness]@Large]"
      )
      .unwrap(),
      "FullForm[AbsoluteThickness[Large]]"
    );
  }

  #[test]
  fn prefix_apply_with_if_head_true_branch() {
    assert_eq!(
      interpret("FullForm[If[True, Point, Line]@{{1, 2}, {3, 4}}]").unwrap(),
      "FullForm[Point[{{1, 2}, {3, 4}}]]"
    );
  }

  #[test]
  fn postfix_with_if_head() {
    assert_eq!(
      interpret("FullForm[{1, 2, 3} // If[False, Reverse, Length]]").unwrap(),
      "FullForm[3]"
    );
  }
}

mod cases {
  use super::super::case_helpers::assert_case;

  #[test]
  fn at_1() {
    assert_case(r#"a @ b"#, r#"a[b]"#);
  }
  #[test]
  fn at_2() {
    assert_case(r#"a @ b; a @ b @ c"#, r#"a[b[c]]"#);
  }
  #[test]
  fn f_1() {
    assert_case(
      r#"f[x, Sequence[a, b], y]; Attributes[Set]; a = Sequence[b, c]; a; list = {1, 2, 3}; f[Sequence @@ list]"#,
      r#"f[1, 2, 3]"#,
    );
  }
  #[test]
  fn hold_1() {
    assert_case(
      r#"f[x, Sequence[a, b], y]; Attributes[Set]; a = Sequence[b, c]; a; list = {1, 2, 3}; f[Sequence @@ list]; Hold[a, Sequence[b, c], d]"#,
      r#"Hold[a, b, c, d]"#,
    );
  }
  #[test]
  fn hold_2() {
    assert_case(
      r#"f[x, Sequence[a, b], y]; Attributes[Set]; a = Sequence[b, c]; a; list = {1, 2, 3}; f[Sequence @@ list]; Hold[a, Sequence[b, c], d]; Hold[{a, Sequence[b, c], d}]"#,
      r#"Hold[{a, Sequence[b, c], d}]"#,
    );
  }
  #[test]
  fn at_3() {
    assert_case(
      r#"\(x \^ 2\); \(x \_ 2\); \( a \+ b \% c\); \( a \& b \% c\); \( \@ 5 \)"#,
      r#"SqrtBox["5"]"#,
    );
  }
  #[test]
  fn anonymous_function_1() {
    assert_case(
      r#"\(x \^ 2\); \(x \_ 2\); \( a \+ b \% c\); \( a \& b \% c\); \( \@ 5 \); \(x \& y \)"#,
      r#"OverscriptBox["x", "y"]"#,
    );
  }
  #[test]
  fn plus_1() {
    assert_case(
      r#"\(x \^ 2\); \(x \_ 2\); \( a \+ b \% c\); \( a \& b \% c\); \( \@ 5 \); \(x \& y \); \(x \+ y \)"#,
      r#"UnderscriptBox["x", "y"]"#,
    );
  }
  #[test]
  fn power() {
    assert_case(
      r#"\(x \^ 2\); \(x \_ 2\); \( a \+ b \% c\); \( a \& b \% c\); \( \@ 5 \); \(x \& y \); \(x \+ y \); \( x \^ 2 \_ 4 \)"#,
      r#"SuperscriptBox["x", SubscriptBox["2", "4"]]"#,
    );
  }
  #[test]
  fn plus_2() {
    assert_case(
      r#"\(x \^ 2\); \(x \_ 2\); \( a \+ b \% c\); \( a \& b \% c\); \( \@ 5 \); \(x \& y \); \(x \+ y \); \( x \^ 2 \_ 4 \); (a + b)[x]"#,
      r#"(a + b)[x]"#,
    );
  }
  #[test]
  fn expr() {
    assert_case(
      r#"\(x \^ 2\); \(x \_ 2\); \( a \+ b \% c\); \( a \& b \% c\); \( \@ 5 \); \(x \& y \); \(x \+ y \); \( x \^ 2 \_ 4 \); (a + b)[x]; (a b)[x]"#,
      r#"(a*b)[x]"#,
    );
  }
  #[test]
  fn f_2() {
    assert_case(
      r#"a + b + c /. a + b -> t; a + 2 + b + c + x * y /. n_Integer + s__Symbol + rest_ -> {n, s, rest}; f[a, b, c, d] /. f[first_, rest___] -> {first, {rest}}; f[4] /. f[x_?(# > 0&)] -> x ^ 2"#,
      r#"16"#,
    );
  }
  #[test]
  fn greater_1() {
    assert_case(
      r#"a + b + c /. a + b -> t; a + 2 + b + c + x * y /. n_Integer + s__Symbol + rest_ -> {n, s, rest}; f[a, b, c, d] /. f[first_, rest___] -> {first, {rest}}; f[4] /. f[x_?(# > 0&)] -> x ^ 2; f[4] /. f[x_] /; x > 0 -> x ^ 2"#,
      r#"16"#,
    );
  }
  #[test]
  fn f_3() {
    assert_case(
      r#"a + b + c /. a + b -> t; a + 2 + b + c + x * y /. n_Integer + s__Symbol + rest_ -> {n, s, rest}; f[a, b, c, d] /. f[first_, rest___] -> {first, {rest}}; f[4] /. f[x_?(# > 0&)] -> x ^ 2; f[4] /. f[x_] /; x > 0 -> x ^ 2; f[a, b, c, d] /. f[start__, end__] -> {{start}, {end}}"#,
      r#"{{a}, {b, c, d}}"#,
    );
  }
  #[test]
  fn f_4() {
    assert_case(
      r#"a + b + c /. a + b -> t; a + 2 + b + c + x * y /. n_Integer + s__Symbol + rest_ -> {n, s, rest}; f[a, b, c, d] /. f[first_, rest___] -> {first, {rest}}; f[4] /. f[x_?(# > 0&)] -> x ^ 2; f[4] /. f[x_] /; x > 0 -> x ^ 2; f[a, b, c, d] /. f[start__, end__] -> {{start}, {end}}; f[a] /. f[x_, y_:3] -> {x, y}"#,
      r#"{a, 3}"#,
    );
  }
  #[test]
  fn equal_1() {
    assert_case(
      r#"IntegerLength[123456]; IntegerLength[10^10000]; IntegerLength[-10^1000]; IntegerLength[8, 2]; IntegerLength /@ (10 ^ Range[100]) == Range[2, 101]"#,
      r#"True"#,
    );
  }
  #[test]
  fn apply_1() {
    assert_case(
      r#"1 + 2; a + b + a; a + a + 3 * a; a + b + 4.5 + a + b + a + 2 + 1.5 b; Plus @@ {2, 4, 6}"#,
      r#"12"#,
    );
  }
  #[test]
  fn apply_2() {
    assert_case(
      r#"1 + 2; a + b + a; a + a + 3 * a; a + b + 4.5 + a + b + a + 2 + 1.5 b; Plus @@ {2, 4, 6}; Plus @@ Range[1000]"#,
      r#"500500"#,
    );
  }
  #[test]
  fn default_values_1() {
    assert_case(
      r#"1 + 2; a + b + a; a + a + 3 * a; a + b + 4.5 + a + b + a + 2 + 1.5 b; Plus @@ {2, 4, 6}; Plus @@ Range[1000]; DefaultValues[Plus]"#,
      r#"{HoldPattern[Default[Plus]] :> 0}"#,
    );
  }
  #[test]
  fn greater_2() {
    assert_case(
      r#"1 + 2; a + b + a; a + a + 3 * a; a + b + 4.5 + a + b + a + 2 + 1.5 b; Plus @@ {2, 4, 6}; Plus @@ Range[1000]; DefaultValues[Plus]; a /. n_. + x_ :> {n, x}"#,
      r#"{0, a}"#,
    );
  }
  #[test]
  fn apply_3() {
    assert_case(
      r#"10 * 2; 10 2; a * a; x ^ 10 * x ^ -2; {1, 2, 3} * 4; Times @@ {1, 2, 3, 4}"#,
      r#"24"#,
    );
  }
  #[test]
  fn integer_length() {
    assert_case(
      r#"10 * 2; 10 2; a * a; x ^ 10 * x ^ -2; {1, 2, 3} * 4; Times @@ {1, 2, 3, 4}; IntegerLength[Times@@Range[5000]]"#,
      r#"16326"#,
    );
  }
  #[test]
  fn default_values_2() {
    assert_case(
      r#"10 * 2; 10 2; a * a; x ^ 10 * x ^ -2; {1, 2, 3} * 4; Times @@ {1, 2, 3, 4}; IntegerLength[Times@@Range[5000]]; DefaultValues[Times]"#,
      r#"{HoldPattern[Default[Times]] :> 1}"#,
    );
  }
  #[test]
  fn greater_3() {
    assert_case(
      r#"10 * 2; 10 2; a * a; x ^ 10 * x ^ -2; {1, 2, 3} * 4; Times @@ {1, 2, 3, 4}; IntegerLength[Times@@Range[5000]]; DefaultValues[Times]; a /. n_. * x_ :> {n, x}"#,
      r#"{1, a}"#,
    );
  }
  #[test]
  fn operate_1() {
    assert_case(r#"Operate[p, f[a, b]]"#, r#"p[f][a, b]"#);
  }
  #[test]
  fn operate_2() {
    assert_case(
      r#"Operate[p, f[a, b]]; Operate[p, f[a, b], 1]"#,
      r#"p[f][a, b]"#,
    );
  }
  #[test]
  fn operate_3() {
    assert_case(
      r#"Operate[p, f[a, b]]; Operate[p, f[a, b], 1]; Operate[p, f[a][b][c], 0]"#,
      r#"p[f[a][b][c]]"#,
    );
  }
  // When the operator is a pure function (or other applicable head), p[head]
  // is actually applied: Operate[D[#,x]&, f[x]] = (D[f,x])[x] = 0[x].
  #[test]
  fn operate_pure_function() {
    assert_case(r#"Operate[D[#, x] &, f[x]]"#, r#"0[x]"#);
    assert_case(r#"Operate[Composition[g, #] &, f[x]]"#, r#"g[f[x]]"#);
  }
  #[test]
  fn through_1() {
    assert_case(r#"Through[f[g][x]]"#, r#"f[g[x]]"#);
  }
  #[test]
  fn through_2() {
    assert_case(
      r#"Through[f[g][x]]; Through[p[f, g][x]]"#,
      r#"p[f[x], g[x]]"#,
    );
  }
  #[test]
  fn apply_4() {
    assert_case(r#"f @@@ {{a, b}, {c, d}}"#, r#"{f[a, b], f[c, d]}"#);
  }
  #[test]
  fn minus() {
    assert_case(r#"InverseErf /@ {-1, 0, 1}"#, r#"{-Infinity, 0, Infinity}"#);
  }
  #[test]
  fn divide_1() {
    assert_case(r#"InverseErfc /@ {0, 1, 2}"#, r#"{Infinity, 0, -Infinity}"#);
  }
  #[test]
  fn f_5() {
    assert_case(r#"f := # ^ 2 &; f[3]"#, r#"9"#);
  }
  #[test]
  fn anonymous_function_2() {
    assert_case(r#"f := # ^ 2 &; f[3]; #^3& /@ {1, 2, 3}"#, r#"{1, 8, 27}"#);
  }
  #[test]
  fn anonymous_function_3() {
    assert_case(
      r#"f := # ^ 2 &; f[3]; #^3& /@ {1, 2, 3}; #1+#2&[4, 5]"#,
      r#"9"#,
    );
  }
  #[test]
  fn function_1() {
    assert_case(
      r#"f := # ^ 2 &; f[3]; #^3& /@ {1, 2, 3}; #1+#2&[4, 5]; Function[{x, y}, x * y][2, 3]"#,
      r#"6"#,
    );
  }
  #[test]
  fn function_2() {
    assert_case(
      r#"f := # ^ 2 &; f[3]; #^3& /@ {1, 2, 3}; #1+#2&[4, 5]; Function[{x, y}, x * y][2, 3]; Function[{x}, Function[{y}, f[x, y]]][y]"#,
      r#"Function[{y$}, f[y, y$]]"#,
    );
  }
  #[test]
  fn function_3() {
    assert_case(
      r#"f := # ^ 2 &; f[3]; #^3& /@ {1, 2, 3}; #1+#2&[4, 5]; Function[{x, y}, x * y][2, 3]; Function[{x}, Function[{y}, f[x, y]]][y]; Function[{y}, f[x, y]] /. x->y"#,
      r#"Function[{y}, f[y, y]]"#,
    );
  }
  #[test]
  fn function_4() {
    assert_case(
      r#"f := # ^ 2 &; f[3]; #^3& /@ {1, 2, 3}; #1+#2&[4, 5]; Function[{x, y}, x * y][2, 3]; Function[{x}, Function[{y}, f[x, y]]][y]; Function[{y}, f[x, y]] /. x->y; Function[y, Function[x, y^x]][x][y]"#,
      r#"x ^ y"#,
    );
  }
  #[test]
  fn function_5() {
    assert_case(
      r#"f := # ^ 2 &; f[3]; #^3& /@ {1, 2, 3}; #1+#2&[4, 5]; Function[{x, y}, x * y][2, 3]; Function[{x}, Function[{y}, f[x, y]]][y]; Function[{y}, f[x, y]] /. x->y; Function[y, Function[x, y^x]][x][y]; Function[x, Function[y, x^y]][x][y]"#,
      r#"x ^ y"#,
    );
  }
  #[test]
  fn g_1() {
    assert_case(
      r#"f := # ^ 2 &; f[3]; #^3& /@ {1, 2, 3}; #1+#2&[4, 5]; Function[{x, y}, x * y][2, 3]; Function[{x}, Function[{y}, f[x, y]]][y]; Function[{y}, f[x, y]] /. x->y; Function[y, Function[x, y^x]][x][y]; Function[x, Function[y, x^y]][x][y]; g[#] & [h[#]] & [5]"#,
      r#"g[h[5]]"#,
    );
  }
  #[test]
  fn h_1() {
    assert_case(
      r#"f := # ^ 2 &; f[3]; #^3& /@ {1, 2, 3}; #1+#2&[4, 5]; Function[{x, y}, x * y][2, 3]; Function[{x}, Function[{y}, f[x, y]]][y]; Function[{y}, f[x, y]] /. x->y; Function[y, Function[x, y^x]][x][y]; Function[x, Function[y, x^y]][x][y]; g[#] & [h[#]] & [5]; h := Function[{x}, Hold[1+x]]; h[1 + 1]"#,
      r#"Hold[1 + 2]"#,
    );
  }
  #[test]
  fn h_2() {
    assert_case(
      r#"f := # ^ 2 &; f[3]; #^3& /@ {1, 2, 3}; #1+#2&[4, 5]; Function[{x, y}, x * y][2, 3]; Function[{x}, Function[{y}, f[x, y]]][y]; Function[{y}, f[x, y]] /. x->y; Function[y, Function[x, y^x]][x][y]; Function[x, Function[y, x^y]][x][y]; g[#] & [h[#]] & [5]; h := Function[{x}, Hold[1+x]]; h[1 + 1]; h:= Function[{x}, Hold[1+x], HoldAll]; h[1+1]"#,
      r#"Hold[1 + (1 + 1)]"#,
    );
  }
  #[test]
  fn slot() {
    assert_case(r#"#"#, r#"#1"#);
  }
  #[test]
  fn anonymous_function_4() {
    assert_case(r#"#; {#1, #2, #3}&[1, 2, 3, 4, 5]"#, r#"{1, 2, 3}"#);
  }
  #[test]
  fn composition_1() {
    assert_case(r#"Composition[f, g][x]"#, r#"f[g[x]]"#);
  }
  #[test]
  fn composition_2() {
    assert_case(
      r#"Composition[f, g][x]; Composition[f, g, h][x, y, z]"#,
      r#"f[g[h[x, y, z]]]"#,
    );
  }
  #[test]
  fn composition_3() {
    assert_case(
      r#"Composition[f, g][x]; Composition[f, g, h][x, y, z]; Composition[]"#,
      r#"Identity"#,
    );
  }
  #[test]
  fn composition_4() {
    assert_case(
      r#"Composition[f, g][x]; Composition[f, g, h][x, y, z]; Composition[]; Composition[][x]"#,
      r#"x"#,
    );
  }
  #[test]
  fn attributes() {
    assert_case(
      r#"Composition[f, g][x]; Composition[f, g, h][x, y, z]; Composition[]; Composition[][x]; Attributes[Composition]"#,
      r#"{Flat, OneIdentity, Protected}"#,
    );
  }
  #[test]
  fn composition_5() {
    assert_case(
      r#"Composition[f, g][x]; Composition[f, g, h][x, y, z]; Composition[]; Composition[][x]; Attributes[Composition]; Composition[f, Composition[g, h]]"#,
      r#"f @* g @* h"#,
    );
  }
  #[test]
  fn identity() {
    assert_case(r#"Identity[x]"#, r#"x"#);
  }
  #[test]
  fn apply_5() {
    assert_case(r#"f @@ {1, 2, 3}"#, r#"f[1, 2, 3]"#);
  }
  #[test]
  fn apply_6() {
    assert_case(r#"f @@ {1, 2, 3}; Plus @@ {1, 2, 3}"#, r#"6"#);
  }
  #[test]
  fn plus_3() {
    assert_case(
      r#"f @@ {1, 2, 3}; Plus @@ {1, 2, 3}; f @@ (a + b + c)"#,
      r#"f[a, b, c]"#,
    );
  }
  #[test]
  fn apply_7() {
    assert_case(
      r#"f @@ {1, 2, 3}; Plus @@ {1, 2, 3}; f @@ (a + b + c); Apply[f][a + b + c]"#,
      r#"f[a, b, c]"#,
    );
  }
  #[test]
  fn apply_8() {
    assert_case(
      r#"f @@ {1, 2, 3}; Plus @@ {1, 2, 3}; f @@ (a + b + c); Apply[f][a + b + c]; Apply[f, {a + b, g[c, d, e * f], 3}, {1}]"#,
      r#"{f[a, b], f[c, d, e*f], 3}"#,
    );
  }
  #[test]
  fn apply_9() {
    assert_case(
      r#"f @@ {1, 2, 3}; Plus @@ {1, 2, 3}; f @@ (a + b + c); Apply[f][a + b + c]; Apply[f, {a + b, g[c, d, e * f], 3}, {1}]; Apply[f, {a, b, c}, {0}]"#,
      r#"f[a, b, c]"#,
    );
  }
  #[test]
  fn apply_10() {
    assert_case(
      r#"f @@ {1, 2, 3}; Plus @@ {1, 2, 3}; f @@ (a + b + c); Apply[f][a + b + c]; Apply[f, {a + b, g[c, d, e * f], 3}, {1}]; Apply[f, {a, b, c}, {0}]; Apply[f, {{{{{a}}}}}, {2, -3}]"#,
      r#"{{f[f[{a}]]}}"#,
    );
  }
  #[test]
  fn apply_11() {
    assert_case(
      r#"f @@ {1, 2, 3}; Plus @@ {1, 2, 3}; f @@ (a + b + c); Apply[f][a + b + c]; Apply[f, {a + b, g[c, d, e * f], 3}, {1}]; Apply[f, {a, b, c}, {0}]; Apply[f, {{{{{a}}}}}, {2, -3}]; Apply[List, a + b * c ^ e * f[g], {0, Infinity}]"#,
      r#"{a, {b, {c, e}, {g}}}"#,
    );
  }
  #[test]
  fn divide_2() {
    assert_case(r#"f /@ {1, 2, 3}"#, r#"{f[1], f[2], f[3]}"#);
  }
  #[test]
  fn anonymous_function_5() {
    assert_case(
      r#"f /@ {1, 2, 3}; #^2& /@ {1, 2, 3, 4}"#,
      r#"{1, 4, 9, 16}"#,
    );
  }
  #[test]
  fn map_1() {
    assert_case(
      r#"f /@ {1, 2, 3}; #^2& /@ {1, 2, 3, 4}; Map[f, {{a, b}, {c, d, e}}, {2}]"#,
      r#"{{f[a], f[b]}, {f[c], f[d], f[e]}}"#,
    );
  }
  #[test]
  fn map_2() {
    assert_case(
      r#"f /@ {1, 2, 3}; #^2& /@ {1, 2, 3, 4}; Map[f, {{a, b}, {c, d, e}}, {2}]; Map[f, <|"a" -> 1, "b" -> 2, "c" -> 3, "d" -> 4|>]"#,
      r#"<|"a" -> f[1], "b" -> f[2], "c" -> f[3], "d" -> f[4]|>"#,
    );
  }
  #[test]
  fn map_3() {
    assert_case(
      r#"f /@ {1, 2, 3}; #^2& /@ {1, 2, 3, 4}; Map[f, {{a, b}, {c, d, e}}, {2}]; Map[f, <|"a" -> 1, "b" -> 2, "c" -> 3, "d" -> 4|>]; Map[f, a + b + c, Heads->True]"#,
      r#"f[Plus][f[a], f[b], f[c]]"#,
    );
  }
  #[test]
  fn map_4() {
    assert_case(
      r#"f /@ {1, 2, 3}; #^2& /@ {1, 2, 3, 4}; Map[f, {{a, b}, {c, d, e}}, {2}]; Map[f, <|"a" -> 1, "b" -> 2, "c" -> 3, "d" -> 4|>]; Map[f, a + b + c, Heads->True]; Map[f][{a, b, c}]"#,
      r#"{f[a], f[b], f[c]}"#,
    );
  }
  #[test]
  fn map_at_1() {
    assert_case(r#"MapAt[f, {a, b, c}, 2]"#, r#"{a, f[b], c}"#);
  }
  // MapAt addresses operator expressions by their FullForm parts, so x^2 =
  // Power[x, 2] has part 1 = x and part 2 = 2.
  #[test]
  fn map_at_power() {
    assert_case(r#"MapAt[f, x^2, 1]"#, r#"f[x]^2"#);
    assert_case(r#"MapAt[f, x^2, 2]"#, r#"x^f[2]"#);
  }
  #[test]
  fn map_at_power_nested() {
    assert_case(r#"MapAt[f, Sin[x]^2, {1, 1}]"#, r#"Sin[f[x]]^2"#);
  }
  #[test]
  fn map_at_power_multi() {
    assert_case(r#"MapAt[f, x^2, {{1}, {2}}]"#, r#"f[x]^f[2]"#);
  }
  #[test]
  fn map_at_2() {
    assert_case(
      r#"MapAt[f, {a, b, c}, 2]; MapAt[0&, {{1, 1}, {1, 1}}, {2, 1}]"#,
      r#"{{1, 1}, {0, 1}}"#,
    );
  }
  #[test]
  fn map_at_3() {
    assert_case(
      r#"MapAt[f, {a, b, c}, 2]; MapAt[0&, {{1, 1}, {1, 1}}, {2, 1}]; MapAt[0&, {{0, 1}, {1, 0}}, 2]"#,
      r#"{{0, 1}, 0}"#,
    );
  }
  #[test]
  fn map_at_4() {
    assert_case(
      r#"MapAt[f, {a, b, c}, 2]; MapAt[0&, {{1, 1}, {1, 1}}, {2, 1}]; MapAt[0&, {{0, 1}, {1, 0}}, 2]; MapAt[0&, {{0, 1}, {1, 0}}, {{2}, {1}}]"#,
      r#"{0, 0}"#,
    );
  }
  #[test]
  fn map_at_5() {
    assert_case(
      r#"MapAt[f, {a, b, c}, 2]; MapAt[0&, {{1, 1}, {1, 1}}, {2, 1}]; MapAt[0&, {{0, 1}, {1, 0}}, 2]; MapAt[0&, {{0, 1}, {1, 0}}, {{2}, {1}}]; MapAt[f, {a, b, c}, -1]"#,
      r#"{a, b, f[c]}"#,
    );
  }
  #[test]
  fn map_at_6() {
    assert_case(
      r#"MapAt[f, {a, b, c}, 2]; MapAt[0&, {{1, 1}, {1, 1}}, {2, 1}]; MapAt[0&, {{0, 1}, {1, 0}}, 2]; MapAt[0&, {{0, 1}, {1, 0}}, {{2}, {1}}]; MapAt[f, {a, b, c}, -1]; MapAt[f, -1][{a, b, c}]"#,
      r#"{a, b, f[c]}"#,
    );
  }
  #[test]
  fn map_at_7() {
    assert_case(
      r#"MapAt[f, {a, b, c}, 2]; MapAt[0&, {{1, 1}, {1, 1}}, {2, 1}]; MapAt[0&, {{0, 1}, {1, 0}}, 2]; MapAt[0&, {{0, 1}, {1, 0}}, {{2}, {1}}]; MapAt[f, {a, b, c}, -1]; MapAt[f, -1][{a, b, c}]; MapAt[f, <|"a" -> 1, "b" -> 2, "c" -> 3, "d" -> 4|>, 2]"#,
      r#"<|"a" -> 1, "b" -> f[2], "c" -> 3, "d" -> 4|>"#,
    );
  }
  #[test]
  fn map_at_8() {
    assert_case(
      r#"MapAt[f, {a, b, c}, 2]; MapAt[0&, {{1, 1}, {1, 1}}, {2, 1}]; MapAt[0&, {{0, 1}, {1, 0}}, 2]; MapAt[0&, {{0, 1}, {1, 0}}, {{2}, {1}}]; MapAt[f, {a, b, c}, -1]; MapAt[f, -1][{a, b, c}]; MapAt[f, <|"a" -> 1, "b" -> 2, "c" -> 3, "d" -> 4|>, 2]; MapAt[f, <|"a" -> 1, "b" -> 2, "c" -> 3, "d" -> 4|>, -2]"#,
      r#"<|"a" -> 1, "b" -> 2, "c" -> f[3], "d" -> 4|>"#,
    );
  }
  // ReplaceAt[expr, rules, pos] applies `rules` to the parts of expr at the
  // given position(s), using the same position spec as Position/MapAt.
  #[test]
  fn replace_at_single_position() {
    assert_case(r#"ReplaceAt[{a, a, a, a}, a -> xx, 2]"#, r#"{a, xx, a, a}"#);
  }
  #[test]
  fn replace_at_multiple_positions() {
    assert_case(
      r#"ReplaceAt[{a, a, a, a}, a -> xx, {{1}, {4}}]"#,
      r#"{xx, a, a, xx}"#,
    );
  }
  #[test]
  fn replace_at_nested_position() {
    assert_case(
      r#"ReplaceAt[{{a, a}, {a, a}}, a -> xx, {2, 1}]"#,
      r#"{{a, a}, {xx, a}}"#,
    );
  }
  #[test]
  fn replace_at_operator_form() {
    assert_case(r#"ReplaceAt[a -> xx, 2][{a, a, a, a}]"#, r#"{a, xx, a, a}"#);
  }
  #[test]
  fn replace_at_delayed_rule() {
    assert_case(
      r#"ReplaceAt[{1, 2, 3, 4}, x_ :> 2x - 1, {{2}, {4}}]"#,
      r#"{1, 3, 3, 7}"#,
    );
  }
  #[test]
  fn replace_at_rule_list() {
    assert_case(
      r#"ReplaceAt[{a, b, c, d}, {a -> xx, _ -> yy}, {{1}, {2}, {4}}]"#,
      r#"{xx, yy, c, yy}"#,
    );
  }
  // Positions address non-list heads by their FullForm parts, exactly like
  // MapAt: Plus[x, y, z] has part 2 = y.
  #[test]
  fn replace_at_symbolic_sum() {
    assert_case(r#"ReplaceAt[x + y + z, a_ -> a^2, {2}]"#, r#"x + y^2 + z"#);
  }
  #[test]
  fn replace_at_function_head() {
    assert_case(r#"ReplaceAt[f[a, b, c], b -> x, 2]"#, r#"f[a, x, c]"#);
  }
  #[test]
  fn replace_at_negative_index() {
    assert_case(
      r#"ReplaceAt[{a, b, c, d}, x_ -> xx, -1]"#,
      r#"{a, b, c, xx}"#,
    );
  }
  // An unmatched rule leaves the targeted part unchanged (Replace semantics).
  #[test]
  fn replace_at_no_match() {
    assert_case(r#"ReplaceAt[{a, b, c}, q -> z, 2]"#, r#"{a, b, c}"#);
  }
  // An out-of-range position leaves the expression unevaluated under its own
  // head (not the MapAt delegate it is built on).
  #[test]
  fn replace_at_invalid_position() {
    assert_case(
      r#"ReplaceAt[{1, 2, 3}, x_ -> x^2, 5]"#,
      r#"ReplaceAt[{1, 2, 3}, x_ -> x^2, 5]"#,
    );
  }
  #[test]
  fn map_indexed_1() {
    assert_case(
      r#"MapIndexed[f, {a, b, c}]"#,
      r#"{f[a, {1}], f[b, {2}], f[c, {3}]}"#,
    );
  }
  #[test]
  fn map_indexed_2() {
    assert_case(
      r#"MapIndexed[f, {a, b, c}]; MapIndexed[f][{a, b, c}]"#,
      r#"{f[a, {1}], f[b, {2}], f[c, {3}]}"#,
    );
  }
  #[test]
  fn map_indexed_3() {
    assert_case(
      r#"MapIndexed[f, {a, b, c}]; MapIndexed[f][{a, b, c}]; MapIndexed[f, {a, b, c}, Heads->True]"#,
      r#"f[List, {0}][f[a, {1}], f[b, {2}], f[c, {3}]]"#,
    );
  }
  #[test]
  fn map_indexed_4() {
    assert_case(
      r#"MapIndexed[f, {a, b, c}]; MapIndexed[f][{a, b, c}]; MapIndexed[f, {a, b, c}, Heads->True]; MapIndexed[f, a + b + c * d, {0, 1}]"#,
      r#"f[f[a, {1}] + f[b, {2}] + f[c*d, {3}], {}]"#,
    );
  }
  #[test]
  fn map_indexed_5() {
    assert_case(
      r#"MapIndexed[f, {a, b, c}]; MapIndexed[f][{a, b, c}]; MapIndexed[f, {a, b, c}, Heads->True]; MapIndexed[f, a + b + c * d, {0, 1}]; expr = a + b * f[g] * c ^ e; listified = Apply[List, expr, {0, Infinity}]; MapIndexed[#2 &, listified, {-1}]"#,
      r#"{{1}, {{2, 1}, {{2, 2, 1}, {2, 2, 2}}, {{2, 3, 1}}}}"#,
    );
  }
  #[test]
  fn map_indexed_6() {
    assert_case(
      r#"MapIndexed[f, {a, b, c}]; MapIndexed[f][{a, b, c}]; MapIndexed[f, {a, b, c}, Heads->True]; MapIndexed[f, a + b + c * d, {0, 1}]; expr = a + b * f[g] * c ^ e; listified = Apply[List, expr, {0, Infinity}]; MapIndexed[#2 &, listified, {-1}]; MapIndexed[#2 &, listified, {-1}, Heads -> True]"#,
      r#"{0}[{1}, {2, 0}[{2, 1}, {2, 2, 0}[{2, 2, 1}, {2, 2, 2}], {2, 3, 0}[{2, 3, 1}]]]"#,
    );
  }
  #[test]
  fn map_indexed_7() {
    assert_case(
      r#"MapIndexed[f, {a, b, c}]; MapIndexed[f][{a, b, c}]; MapIndexed[f, {a, b, c}, Heads->True]; MapIndexed[f, a + b + c * d, {0, 1}]; expr = a + b * f[g] * c ^ e; listified = Apply[List, expr, {0, Infinity}]; MapIndexed[#2 &, listified, {-1}]; MapIndexed[#2 &, listified, {-1}, Heads -> True]; MapIndexed[Extract[expr, #2] &, listified, {-1}, Heads -> True]"#,
      r#"a + b*c^e*f[g]"#,
    );
  }
  #[test]
  fn map_thread_1() {
    assert_case(
      r#"MapThread[f, {{a, b, c}, {1, 2, 3}}]"#,
      r#"{f[a, 1], f[b, 2], f[c, 3]}"#,
    );
  }
  #[test]
  fn map_thread_2() {
    assert_case(
      r#"MapThread[f, {{a, b, c}, {1, 2, 3}}]; MapThread[f, {{{a, b}, {c, d}}, {{e, f}, {g, h}}}, 2]"#,
      r#"{{f[a, e], f[b, f]}, {f[c, g], f[d, h]}}"#,
    );
  }
  #[test]
  fn map_thread_3() {
    assert_case(
      r#"MapThread[f, {{a, b, c}, {1, 2, 3}}]; MapThread[f, {{{a, b}, {c, d}}, {{e, f}, {g, h}}}, 2]; MapThread[f][{{a, b, c}, {1, 2, 3}}]"#,
      r#"{f[a, 1], f[b, 2], f[c, 3]}"#,
    );
  }
  // Level 0 does no threading: f is applied directly to the top-level
  // arguments, MapThread[f, {a1, …, ak}, 0] = f[a1, …, ak].
  #[test]
  fn map_thread_level_0() {
    assert_case(
      r#"MapThread[f, {{1, 2}, {3, 4}}, 0]"#,
      r#"f[{1, 2}, {3, 4}]"#,
    );
    // Elements need not be lists at level 0.
    assert_case(r#"MapThread[f, {a, b, c}, 0]"#, r#"f[a, b, c]"#);
    // A listable function still applies to the whole sublists.
    assert_case(
      r#"MapThread[Plus, {{1, 2, 3}, {4, 5, 6}}, 0]"#,
      r#"{5, 7, 9}"#,
    );
  }
  #[test]
  fn thread_1() {
    assert_case(r#"Thread[f[{a, b, c}]]"#, r#"{f[a], f[b], f[c]}"#);
  }
  #[test]
  fn thread_2() {
    assert_case(
      r#"Thread[f[{a, b, c}]]; Thread[f[{a, b, c}, t]]"#,
      r#"{f[a, t], f[b, t], f[c, t]}"#,
    );
  }
  #[test]
  fn thread_3() {
    assert_case(
      r#"Thread[f[{a, b, c}]]; Thread[f[{a, b, c}, t]]; Thread[f[a + b + c], Plus]"#,
      r#"f[a] + f[b] + f[c]"#,
    );
  }
  // Thread[expr, h, n] threads only over the first n argument positions.
  #[test]
  fn thread_positions_integer() {
    assert_case(
      r#"Thread[g[{1, 2}, {3, 4}, {5, 6}], List, 2]"#,
      r#"{g[1, 3, {5, 6}], g[2, 4, {5, 6}]}"#,
    );
  }
  // Thread[expr, h, {m, n}] threads over positions m through n.
  #[test]
  fn thread_positions_range() {
    assert_case(
      r#"Thread[f[{a, b}, {c, d}, {e, g}], List, {2, 3}]"#,
      r#"{f[{a, b}, c, e], f[{a, b}, d, g]}"#,
    );
  }
  #[test]
  fn list_literal() {
    assert_case(
      r#"Thread[f[{a, b, c}]]; Thread[f[{a, b, c}, t]]; Thread[f[a + b + c], Plus]; {a, b, c} + {d, e, f} + g"#,
      r#"{a + d + g, b + e + g, c + f + g}"#,
    );
  }
  #[test]
  fn apply_12() {
    assert_case(r#"Plus@@uniformTable"#, r#"uniformTable"#);
  }
  #[test]
  fn divide_3() {
    assert_case(
      r#"N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]; Precision/@Table[N[Pi,p],{p, {5, 100, MachinePrecision, 20}}]"#,
      r#"{5., 100., MachinePrecision, 20.}"#,
    );
  }
  #[test]
  fn divide_4() {
    assert_case(
      r#"N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]; Precision/@Table[N[Pi,p],{p, {5, 100, MachinePrecision, 20}}]; Precision/@Table[N[Sin[1],p],{p, {5, 100, MachinePrecision, 20}}]"#,
      r#"{5., 100., MachinePrecision, 20.}"#,
    );
  }
  #[test]
  fn n_1() {
    assert_case(
      r#"N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]; Precision/@Table[N[Pi,p],{p, {5, 100, MachinePrecision, 20}}]; Precision/@Table[N[Sin[1],p],{p, {5, 100, MachinePrecision, 20}}]; N[Sqrt[2], 40]"#,
      r#"1.4142135623730950488016887242096980785696718753769480731767`40."#,
    );
  }
  #[test]
  fn n_2() {
    assert_case(
      r#"N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]; Precision/@Table[N[Pi,p],{p, {5, 100, MachinePrecision, 20}}]; Precision/@Table[N[Sin[1],p],{p, {5, 100, MachinePrecision, 20}}]; N[Sqrt[2], 40]; N[Sqrt[2], 4]"#,
      r#"1.4142135623730950488`4."#,
    );
  }
  #[test]
  fn n_3() {
    assert_case(
      r#"N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]; Precision/@Table[N[Pi,p],{p, {5, 100, MachinePrecision, 20}}]; Precision/@Table[N[Sin[1],p],{p, {5, 100, MachinePrecision, 20}}]; N[Sqrt[2], 40]; N[Sqrt[2], 4]; N[Pi, 40]"#,
      r#"3.1415926535897932384626433832795028841971693993751058209749`40."#,
    );
  }
  #[test]
  fn n_4() {
    assert_case(
      r#"N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]; Precision/@Table[N[Pi,p],{p, {5, 100, MachinePrecision, 20}}]; Precision/@Table[N[Sin[1],p],{p, {5, 100, MachinePrecision, 20}}]; N[Sqrt[2], 40]; N[Sqrt[2], 4]; N[Pi, 40]; N[Pi, 4]"#,
      r#"3.1415926535897932385`4."#,
    );
  }
  #[test]
  fn n_5() {
    assert_case(
      r#"N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]; Precision/@Table[N[Pi,p],{p, {5, 100, MachinePrecision, 20}}]; Precision/@Table[N[Sin[1],p],{p, {5, 100, MachinePrecision, 20}}]; N[Sqrt[2], 40]; N[Sqrt[2], 4]; N[Pi, 40]; N[Pi, 4]; N[Pi, 41]"#,
      r#"3.1415926535897932384626433832795028841971693993751058209749`41."#,
    );
  }
  #[test]
  fn n_6() {
    assert_case(
      r#"N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]//Precision; N[Sqrt[2], 40]//Precision; N[Sqrt[2], 41]; Precision/@Table[N[Pi,p],{p, {5, 100, MachinePrecision, 20}}]; Precision/@Table[N[Sin[1],p],{p, {5, 100, MachinePrecision, 20}}]; N[Sqrt[2], 40]; N[Sqrt[2], 4]; N[Pi, 40]; N[Pi, 4]; N[Pi, 41]; N[Sqrt[2], 41]"#,
      r#"1.4142135623730950488016887242096980785696718753769480731767`41."#,
    );
  }
  #[test]
  fn equal_2() {
    assert_case(
      r#"IntegerLength /@ (10 ^ Range[100] - 1) == Range[1, 100]"#,
      r#"True"#,
    );
  }
  #[test]
  fn map_5() {
    assert_case(
      r#"Map[F, Q[a->1, b:>Association[p->3,q->4]]]"#,
      r#"Q[F[a->1], F[b:>Association[p->3, q->4]]]"#,
    );
  }
  #[test]
  fn map_6() {
    assert_case(
      r#"Map[F, Q[a->1, b:>Association[p->3,q->4]]]; Map[F, Q[a->1, b:>Association[p->3,q->4]],{2}]"#,
      r#"Q[F[a]->F[1], F[b]:>F[Association[p->3, q->4]]]"#,
    );
  }
  #[test]
  fn map_7() {
    assert_case(
      r#"Map[F, Q[a->1, b:>Association[p->3,q->4]]]; Map[F, Q[a->1, b:>Association[p->3,q->4]],{2}]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {0}]"#,
      r#"F[<|a -> 1, b :> Association[p -> 3, q -> 4]|>]"#,
    );
  }
  #[test]
  fn map_8() {
    assert_case(
      r#"Map[F, Q[a->1, b:>Association[p->3,q->4]]]; Map[F, Q[a->1, b:>Association[p->3,q->4]],{2}]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {0}]; Map[F, Association[a->1, b:>2]]"#,
      r#"<|a -> F[1], b :> F[2]|>"#,
    );
  }
  #[test]
  fn map_9() {
    assert_case(
      r#"Map[F, Q[a->1, b:>Association[p->3,q->4]]]; Map[F, Q[a->1, b:>Association[p->3,q->4]],{2}]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {0}]; Map[F, Association[a->1, b:>2]]; Map[F, Association[a->1, b:>Association[p->3,q->4]]]"#,
      r#"<|a -> F[1], b :> F[Association[p -> 3, q -> 4]]|>"#,
    );
  }
  #[test]
  fn map_10() {
    assert_case(
      r#"Map[F, Q[a->1, b:>Association[p->3,q->4]]]; Map[F, Q[a->1, b:>Association[p->3,q->4]],{2}]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {0}]; Map[F, Association[a->1, b:>2]]; Map[F, Association[a->1, b:>Association[p->3,q->4]]]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {1}]"#,
      r#"<|a -> F[1], b :> F[Association[p -> 3, q -> 4]]|>"#,
    );
  }
  #[test]
  fn map_11() {
    assert_case(
      r#"Map[F, Q[a->1, b:>Association[p->3,q->4]]]; Map[F, Q[a->1, b:>Association[p->3,q->4]],{2}]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {0}]; Map[F, Association[a->1, b:>2]]; Map[F, Association[a->1, b:>Association[p->3,q->4]]]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {1}]; Map[F, Association[a->1,b:>2,q]]"#,
      r#"Association[F[a->1], F[b:>2], F[q]]"#,
    );
  }
  #[test]
  fn map_12() {
    assert_case(
      r#"Map[F, Q[a->1, b:>Association[p->3,q->4]]]; Map[F, Q[a->1, b:>Association[p->3,q->4]],{2}]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {0}]; Map[F, Association[a->1, b:>2]]; Map[F, Association[a->1, b:>Association[p->3,q->4]]]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {1}]; Map[F, Association[a->1,b:>2,q]]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {2}]"#,
      r#"<|a -> 1, b :> Association[F[p -> 3], F[q -> 4]]|>"#,
    );
  }
  #[test]
  fn map_13() {
    assert_case(
      r#"Map[F, Q[a->1, b:>Association[p->3,q->4]]]; Map[F, Q[a->1, b:>Association[p->3,q->4]],{2}]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {0}]; Map[F, Association[a->1, b:>2]]; Map[F, Association[a->1, b:>Association[p->3,q->4]]]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {1}]; Map[F, Association[a->1,b:>2,q]]; Map[F, Association[a->1, b:>Association[p->3,q->4]], {2}]; Map[F, Association[a->1, b:>Q[p->3, q->4]], {2}]"#,
      r#"<|a -> 1, b :> Q[F[p -> 3], F[q -> 4]]|>"#,
    );
  }
  #[test]
  fn g_2() {
    assert_case(
      r#"g[x_,y_] := x+y;g[Sequence@@Slot/@Range[2]]&[1,2]"#,
      r#"#1 + #2"#,
    );
  }
  #[test]
  fn evaluate() {
    assert_case(
      r#"g[x_,y_] := x+y;g[Sequence@@Slot/@Range[2]]&[1,2]; Evaluate[g[Sequence@@Slot/@Range[2]]]&[1,2]"#,
      r#"3"#,
    );
  }
  #[test]
  fn divide_5() {
    assert_case(
      r#"g[x_,y_] := x+y;g[Sequence@@Slot/@Range[2]]&[1,2]; Evaluate[g[Sequence@@Slot/@Range[2]]]&[1,2]; # // InputForm"#,
      r#"InputForm[#1]"#,
    );
  }
  #[test]
  fn divide_6() {
    assert_case(
      r#"g[x_,y_] := x+y;g[Sequence@@Slot/@Range[2]]&[1,2]; Evaluate[g[Sequence@@Slot/@Range[2]]]&[1,2]; # // InputForm; #0 // InputForm"#,
      r#"InputForm[#0]"#,
    );
  }
  #[test]
  fn divide_7() {
    assert_case(
      r#"g[x_,y_] := x+y;g[Sequence@@Slot/@Range[2]]&[1,2]; Evaluate[g[Sequence@@Slot/@Range[2]]]&[1,2]; # // InputForm; #0 // InputForm; ## // InputForm"#,
      r#"InputForm[##1]"#,
    );
  }
}

mod named_slots {
  use super::*;

  #[test]
  fn named_slot_fills_from_association() {
    assert_eq!(interpret(r#"(#name &)[<|"name" -> 7|>]"#).unwrap(), "7");
    assert_eq!(
      interpret(r#"(#a + #b &)[<|"a" -> 1, "b" -> 2|>]"#).unwrap(),
      "3"
    );
  }

  #[test]
  fn named_slot_alphanumeric_key() {
    assert_eq!(interpret(r#"(#abc1 &)[<|"abc1" -> 9|>]"#).unwrap(), "9");
  }

  #[test]
  fn named_slot_extra_arguments_ignored() {
    assert_eq!(interpret(r#"(#a &)[<|"a" -> 9|>, 99]"#).unwrap(), "9");
  }

  #[test]
  fn named_slot_in_operator_forms() {
    assert_eq!(
      interpret(r#"Select[#a > 1 &][{<|"a" -> 1|>, <|"a" -> 3|>}]"#).unwrap(),
      "{<|a -> 3|>}"
    );
    assert_eq!(
      interpret(r#"Map[#x &, {<|"x" -> 1|>, <|"x" -> 2|>}]"#).unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn named_slot_display_form() {
    // #a & round-trips; bare Slot["a"] also displays as #a
    assert_eq!(interpret("#a &").unwrap(), "#a & ");
    assert_eq!(interpret(r#"Slot["a"]"#).unwrap(), "#a");
    assert_eq!(interpret("#abc + #2 &").unwrap(), "#abc + #2 & ");
  }

  #[test]
  fn named_slot_via_stored_function() {
    assert_eq!(
      interpret(r#"f = #total &; f[<|"total" -> 42|>]"#).unwrap(),
      "42"
    );
  }

  #[test]
  fn named_slot_missing_key_emits_slota() {
    // The filled slots substitute; missing ones stay as #key
    assert_eq!(interpret(r#"(#a + #b &)[<|"a" -> 1|>]"#).unwrap(), "1 + #b");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Function::slota: Named slot b in #a + #b &  cannot be filled from <|a -> 1|>."
      )),
      "expected Function::slota message, got {msgs:?}"
    );
  }

  #[test]
  fn named_slot_non_association_emits_slot1() {
    assert_eq!(interpret("(#a &)[5]").unwrap(), "#a");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Function::slot1: (#a & )[5] is expected to have an Association as the first argument."
      )),
      "expected Function::slot1 message, got {msgs:?}"
    );
  }

  #[test]
  fn named_slot_no_arguments_emits_slot1() {
    assert_eq!(interpret("(#a &)[]").unwrap(), "#a");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Function::slot1: (#a & )[] is expected to have an Association as the first argument."
      )),
      "expected Function::slot1 message, got {msgs:?}"
    );
  }

  #[test]
  fn named_slot_in_map_with_missing_key() {
    assert_eq!(
      interpret(r#"Map[#a &, {<|"a" -> 1|>, <|"b" -> 2|>}]"#).unwrap(),
      "{1, #a}"
    );
  }
}

mod part_of_atoms {
  use super::*;

  // A symbolic piece of a stored list evaluates in the current
  // environment, as the whole value does: rules stored with `t` free read
  // back with `t`'s current value.
  #[test]
  fn stored_part_evaluates_in_current_environment() {
    assert_eq!(
      interpret(
        "r = {{f[t] -> g[t]}}; Table[{r[[1]], r[[1, 1]], f[t] /. r[[1]]}, \
         {t, {1}}]"
      )
      .unwrap(),
      "{{{f[1] -> g[1]}, f[1] -> g[1], g[1]}}"
    );
  }

  #[test]
  fn part_of_number_parses_and_warns() {
    // 5[["a"]] must parse (number base) and emit Part::pspec1
    assert_eq!(interpret(r#"5[["a"]]"#).unwrap(), r#"5[[a]]"#);
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m
          .contains("Part::pspec1: Part specification a is not applicable.")),
      "expected Part::pspec1 message, got {msgs:?}"
    );
  }

  #[test]
  fn string_part_spec_on_list_emits_pspec1() {
    assert_eq!(interpret(r#"{1, 2}[["a"]]"#).unwrap(), "{1, 2}[[a]]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m
          .contains("Part::pspec1: Part specification a is not applicable.")),
      "expected Part::pspec1 message, got {msgs:?}"
    );
  }

  #[test]
  fn string_part_spec_on_symbol_emits_pspec1() {
    // Multiple string indices: the message names the first one
    assert_eq!(interpret(r#"x[["a", "b"]]"#).unwrap(), "x[[a,b]]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m
          .contains("Part::pspec1: Part specification a is not applicable.")),
      "expected Part::pspec1 message, got {msgs:?}"
    );
  }

  #[test]
  fn part_deeper_than_object_emits_partd() {
    // Multi-index spec that hits an atom mid-way: partd with the
    // evaluated base displayed in OutputForm (strings unquoted)
    assert_eq!(
      interpret(r#"{{1, 2}, {3, 4}}[[1, 2, 3]]"#).unwrap(),
      "{{1, 2}, {3, 4}}[[1,2,3]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Part::partd: Part specification {{1, 2}, {3, 4}}[[1,2,3]] is longer than depth of object."
      )),
      "expected Part::partd message, got {msgs:?}"
    );
  }

  #[test]
  fn part_of_string_literal_parses() {
    // String bases parse: "Alice"[[2]] stays unevaluated with partd
    assert_eq!(interpret(r#""Alice"[[2]]"#).unwrap(), "Alice[[2]]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Part::partd: Part specification Alice[[2]] is longer than depth of object."
      )),
      "expected Part::partd message, got {msgs:?}"
    );
  }

  #[test]
  fn part_of_number_literal_parses() {
    assert_eq!(interpret("5[[1]]").unwrap(), "5[[1]]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Part::partd: Part specification 5[[1]] is longer than depth of object."
      )),
      "expected Part::partd message, got {msgs:?}"
    );
  }
}

mod curry {
  use super::*;

  // Bare `Curry[f]` builds a two-argument operator that applies its
  // arguments in REVERSED order: `Curry[f][a][b]` is `f[b, a]`.
  #[test]
  fn bare_curry_reverses_two_args() {
    assert_eq!(interpret("Curry[f][a][b]").unwrap(), "f[b, a]");
    // Both arguments supplied in a single application are still reversed.
    assert_eq!(interpret("Curry[f][a, b]").unwrap(), "f[b, a]");
  }

  #[test]
  fn bare_curry_partial_application_keeps_head() {
    // One argument is not enough; the operator keeps accumulating.
    assert_eq!(interpret("Curry[f][a]").unwrap(), "Curry[f][a]");
    assert_eq!(interpret("Head[Curry[f][a]]").unwrap(), "Curry[f]");
  }

  #[test]
  fn bare_curry_extra_args_apply_to_result() {
    // After collecting two args, further applications apply to the result.
    assert_eq!(interpret("Curry[f][a][b][c]").unwrap(), "f[b, a][c]");
  }

  #[test]
  fn bare_curry_on_builtins() {
    // Curry[Power][2][3] -> Power[3, 2] -> 9 (reversed).
    assert_eq!(interpret("Curry[Power][2][3]").unwrap(), "9");
    // Curry[Subtract][3][10] -> Subtract[10, 3] -> 7.
    assert_eq!(interpret("Curry[Subtract][3][10]").unwrap(), "7");
  }

  // `Curry[f, n]` collects `n` arguments in order across applications.
  #[test]
  fn curry_n_collects_in_order() {
    assert_eq!(interpret("Curry[f, 2][a][b]").unwrap(), "f[a, b]");
    assert_eq!(interpret("Curry[f, 3][a][b][c]").unwrap(), "f[a, b, c]");
    assert_eq!(
      interpret("Curry[f, 4][a][b][c][d]").unwrap(),
      "f[a, b, c, d]"
    );
    assert_eq!(interpret("Curry[Plus, 3][1][2][3]").unwrap(), "6");
  }

  #[test]
  fn curry_n_one_is_immediate() {
    assert_eq!(interpret("Curry[f, 1][a]").unwrap(), "f[a]");
    // With n satisfied, the next application applies to the result.
    assert_eq!(interpret("Curry[f, 1][a][b]").unwrap(), "f[a][b]");
  }

  #[test]
  fn curry_n_multiple_args_per_application() {
    // Reaching the count in one application finishes immediately.
    assert_eq!(interpret("Curry[f, 2][a, b][c]").unwrap(), "f[a, b][c]");
    assert_eq!(interpret("Curry[f, 3][a, b][c]").unwrap(), "f[a, b, c]");
    assert_eq!(interpret("Curry[f, 3][a][b, c]").unwrap(), "f[a, b, c]");
  }

  #[test]
  fn curry_n_overshoot_leftover_applies_to_result() {
    // Collecting more than n in one application leaves the surplus to apply
    // to the produced result.
    assert_eq!(
      interpret("Curry[f, 3][a, b][c, d]").unwrap(),
      "f[a, b, c][d]"
    );
    assert_eq!(
      interpret("Curry[f, 2][a][b][c][d]").unwrap(),
      "f[a, b][c][d]"
    );
  }

  // `Curry[f, {p1, …}]` arranges the collected args by an explicit
  // permutation: output position i receives the perm[i]-th supplied arg.
  #[test]
  fn curry_with_permutation_spec() {
    assert_eq!(interpret("Curry[f, {1, 2}][a][b]").unwrap(), "f[a, b]");
    assert_eq!(interpret("Curry[f, {2, 1}][a][b]").unwrap(), "f[b, a]");
    assert_eq!(
      interpret("Curry[f, {3, 1, 2}][a][b][c]").unwrap(),
      "f[c, a, b]"
    );
  }

  // A partially-applied curry operator used as a mapping function must fire
  // once its final argument arrives. Regression: it previously stayed
  // unevaluated (`{Curry[Power][2][1], …}`).
  #[test]
  fn partial_curry_as_map_function() {
    assert_eq!(
      interpret("Map[Curry[Power][2], {1, 2, 3}]").unwrap(),
      "{1, 4, 9}"
    );
    // A plain (non-curry) curried head still accumulates symbolically.
    assert_eq!(
      interpret("Map[g[a][b], {1, 2}]").unwrap(),
      "{g[a][b][1], g[a][b][2]}"
    );
  }
}

mod operator_applied {
  use super::*;

  // `OperatorApplied` is the public spelling of the same operator as `Curry`.
  // Bare `OperatorApplied[f]` reverses two arguments.
  #[test]
  fn bare_reverses_two_args() {
    assert_eq!(interpret("OperatorApplied[f][a][b]").unwrap(), "f[b, a]");
    assert_eq!(interpret("OperatorApplied[Power][2][3]").unwrap(), "9");
    assert_eq!(interpret("OperatorApplied[Subtract][2][10]").unwrap(), "8");
  }

  #[test]
  fn partial_application_keeps_head() {
    assert_eq!(
      interpret("OperatorApplied[f][a]").unwrap(),
      "OperatorApplied[f][a]"
    );
    assert_eq!(
      interpret("Head[OperatorApplied[f]]").unwrap(),
      "OperatorApplied"
    );
    // The bare operator object stays unevaluated.
    assert_eq!(
      interpret("OperatorApplied[f]").unwrap(),
      "OperatorApplied[f]"
    );
  }

  // `OperatorApplied[f, n]` collects n arguments in order.
  #[test]
  fn n_collects_in_order() {
    assert_eq!(interpret("OperatorApplied[f, 1][a]").unwrap(), "f[a]");
    assert_eq!(interpret("OperatorApplied[f, 2][a][b]").unwrap(), "f[a, b]");
    assert_eq!(
      interpret("OperatorApplied[f, 3][a][b][c]").unwrap(),
      "f[a, b, c]"
    );
  }

  // `OperatorApplied[f, {perm}]` arranges by an explicit permutation.
  #[test]
  fn permutation_spec() {
    assert_eq!(
      interpret("OperatorApplied[f, {2, 1}][a][b]").unwrap(),
      "f[b, a]"
    );
    assert_eq!(
      interpret("OperatorApplied[f, {1, 3, 2}][a][b][c]").unwrap(),
      "f[a, c, b]"
    );
  }

  #[test]
  fn as_map_function() {
    assert_eq!(
      interpret("Map[OperatorApplied[Power][2], {1, 2, 3}]").unwrap(),
      "{1, 4, 9}"
    );
  }
}

mod append_prepend_nest_firstcase_operator_forms {
  use super::*;

  #[test]
  fn append_prepend_operator_forms() {
    assert_eq!(interpret("Append[x][{1, 2}]").unwrap(), "{1, 2, x}");
    assert_eq!(interpret("Prepend[x][{1, 2}]").unwrap(), "{x, 1, 2}");
    assert_eq!(
      interpret("Map[Append[0], {{1}, {2}}]").unwrap(),
      "{{1, 0}, {2, 0}}"
    );
  }

  #[test]
  fn nest_operator_form() {
    assert_eq!(interpret("Nest[f, 3][x]").unwrap(), "f[f[f[x]]]");
  }

  // NestList[f, n][x] -> NestList[f, x, n].
  #[test]
  fn nest_list_operator_form() {
    assert_eq!(
      interpret("NestList[f, 2][x]").unwrap(),
      "{x, f[x], f[f[x]]}"
    );
    assert_eq!(interpret("NestList[f, 2]").unwrap(), "NestList[f, 2]");
  }

  // GatherBy[crit][list] -> GatherBy[list, crit] (order-preserving).
  #[test]
  fn gather_by_operator_form() {
    assert_eq!(
      interpret("GatherBy[EvenQ][{1, 2, 3, 4}]").unwrap(),
      "{{1, 3}, {2, 4}}"
    );
    assert_eq!(
      interpret("Map[GatherBy[EvenQ], {{1, 2, 3}, {4, 6}}]").unwrap(),
      "{{{1, 3}, {2}}, {{4, 6}}}"
    );
    assert_eq!(interpret("GatherBy[EvenQ]").unwrap(), "GatherBy[EvenQ]");
  }

  // SplitBy[crit][list] -> SplitBy[list, crit].
  #[test]
  fn split_by_operator_form() {
    assert_eq!(
      interpret("SplitBy[EvenQ][{1, 3, 2, 4}]").unwrap(),
      "{{1, 3}, {2, 4}}"
    );
    assert_eq!(interpret("SplitBy[EvenQ]").unwrap(), "SplitBy[EvenQ]");
  }

  // DeleteDuplicatesBy[crit][list] -> DeleteDuplicatesBy[list, crit].
  #[test]
  fn delete_duplicates_by_operator_form() {
    assert_eq!(
      interpret("DeleteDuplicatesBy[EvenQ][{1, 2, 3, 4}]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("DeleteDuplicatesBy[Mod[#, 3] &][{1, 4, 2, 7, 5}]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn first_case_operator_form() {
    assert_eq!(interpret("FirstCase[_?OddQ][{2, 4, 5, 6}]").unwrap(), "5");
  }

  #[test]
  fn unapplied_operator_forms_stay_unevaluated() {
    // The bare operator object is valid (no arg-count error) and stays put.
    assert_eq!(interpret("Append[x]").unwrap(), "Append[x]");
    assert_eq!(interpret("Prepend[x]").unwrap(), "Prepend[x]");
    assert_eq!(interpret("Nest[f, 3]").unwrap(), "Nest[f, 3]");
    assert_eq!(interpret("FirstCase[p]").unwrap(), "FirstCase[p]");
  }

  #[test]
  fn replace_operator_form() {
    use woxi::interpret_with_stdout;
    // Replace[rules][expr] applies the rules — without a spurious argbu error.
    let r = interpret_with_stdout("Replace[x_ :> x^2][5]").unwrap();
    assert_eq!(r.result, "25");
    assert_eq!(r.warnings, [] as [std::string::String; 0]);
    assert_eq!(interpret("Replace[{a -> 1, b -> 2}][a]").unwrap(), "1");
    assert_eq!(
      interpret("Map[Replace[x_ :> x^2], {1, 2, 3}]").unwrap(),
      "{1, 4, 9}"
    );
    // Bare operator object stays unevaluated.
    assert_eq!(interpret("Replace[r]").unwrap(), "Replace[r]");
  }
}

mod curry_applied {
  use super::*;

  // `CurryApplied[f, n]` collects n arguments in order, like Curry[f, n].
  #[test]
  fn collects_n_in_order() {
    assert_eq!(interpret("CurryApplied[f, 2][a][b]").unwrap(), "f[a, b]");
    assert_eq!(interpret("CurryApplied[Plus, 3][1][2][3]").unwrap(), "6");
    assert_eq!(interpret("CurryApplied[Power, 2][2][3]").unwrap(), "8");
  }

  #[test]
  fn count_one_is_immediate() {
    assert_eq!(interpret("CurryApplied[f, 1][a]").unwrap(), "f[a]");
  }

  // `CurryApplied[f, {perm}]` arranges by an explicit permutation.
  #[test]
  fn explicit_permutation() {
    assert_eq!(
      interpret("CurryApplied[f, {2, 1}][a][b]").unwrap(),
      "f[b, a]"
    );
  }

  // Unlike Curry/OperatorApplied, a bare CurryApplied[f] (no count) does not
  // curry — it stays inert.
  #[test]
  fn no_count_stays_inert() {
    assert_eq!(
      interpret("CurryApplied[g][a][b]").unwrap(),
      "CurryApplied[g][a][b]"
    );
  }

  #[test]
  fn bare_and_partial_forms_stay_symbolic() {
    assert_eq!(
      interpret("CurryApplied[f, 2]").unwrap(),
      "CurryApplied[f, 2]"
    );
    assert_eq!(
      interpret("CurryApplied[f, 2][a]").unwrap(),
      "CurryApplied[f, 2][a]"
    );
  }
}

mod reverse_applied {
  use super::*;

  // ReverseApplied[f][x1, …, xn] = f[xn, …, x1] (all arguments reversed).
  #[test]
  fn reverses_all_arguments() {
    assert_eq!(interpret("ReverseApplied[f][a, b]").unwrap(), "f[b, a]");
    assert_eq!(
      interpret("ReverseApplied[f][a, b, c]").unwrap(),
      "f[c, b, a]"
    );
    assert_eq!(interpret("ReverseApplied[f][a]").unwrap(), "f[a]");
    assert_eq!(interpret("ReverseApplied[f][]").unwrap(), "f[]");
  }

  #[test]
  fn applies_to_builtins() {
    assert_eq!(interpret("ReverseApplied[Subtract][2, 10]").unwrap(), "8");
    assert_eq!(interpret("ReverseApplied[Divide][2, 10]").unwrap(), "5");
    assert_eq!(interpret("ReverseApplied[Plus][1, 2, 3]").unwrap(), "6");
    assert_eq!(
      interpret("ReverseApplied[List][1, 2, 3, 4]").unwrap(),
      "{4, 3, 2, 1}"
    );
  }

  // ReverseApplied[f, n] reverses only the first n arguments.
  #[test]
  fn reverses_first_n_arguments() {
    assert_eq!(
      interpret("ReverseApplied[f, 2][a, b, c]").unwrap(),
      "f[b, a, c]"
    );
    assert_eq!(
      interpret("ReverseApplied[f, 3][a, b, c, d]").unwrap(),
      "f[c, b, a, d]"
    );
    assert_eq!(interpret("ReverseApplied[f, 1][a, b]").unwrap(), "f[a, b]");
  }

  // It fires on the first application and does not accumulate like Curry.
  #[test]
  fn does_not_accumulate() {
    assert_eq!(interpret("ReverseApplied[f][a][b]").unwrap(), "f[a][b]");
  }

  // The explicit Apply form also reverses.
  #[test]
  fn via_apply() {
    assert_eq!(
      interpret("Apply[ReverseApplied[Rule], {1, 2}]").unwrap(),
      "2 -> 1"
    );
  }

  #[test]
  fn unapplied_stays_symbolic() {
    assert_eq!(
      interpret("Head[ReverseApplied[f]]").unwrap(),
      "ReverseApplied"
    );
  }
}

mod apply_operator_composite_head {
  use super::*;

  // `@@` replaces the head with the whole left-hand expression, not just its
  // head symbol: `g[a] @@ {1, 2}` is `g[a][1, 2]`, not `g[1, 2]`.
  #[test]
  fn composite_function_call_head() {
    assert_eq!(interpret("g[a] @@ {1, 2}").unwrap(), "g[a][1, 2]");
    assert_eq!(interpret("h[x] @@ {1, 2}").unwrap(), "h[x][1, 2]");
  }

  #[test]
  fn operator_heads_reduce() {
    assert_eq!(
      interpret("Composition[f, g] @@ {1, 2}").unwrap(),
      "f[g[1, 2]]"
    );
    assert_eq!(
      interpret("OperatorApplied[Rule] @@ {1, 2}").unwrap(),
      "2 -> 1"
    );
  }

  // MapApply (@@@) threads the composite head over each sublist.
  #[test]
  fn map_apply_composite_head() {
    assert_eq!(
      interpret("ReverseApplied[Rule] @@@ {{1, 2}, {3, 4}}").unwrap(),
      "{2 -> 1, 4 -> 3}"
    );
    assert_eq!(
      interpret("Composition[f, g] @@@ {{1, 2}}").unwrap(),
      "{f[g[1, 2]]}"
    );
  }

  // An arithmetic head stays an inert curried call, correctly parenthesized.
  #[test]
  fn arithmetic_head_stays_inert() {
    assert_eq!(interpret("(f + g) @@ {1, 2}").unwrap(), "(f + g)[1, 2]");
  }

  // Plain symbol and head-variable cases still work.
  #[test]
  fn simple_heads_unaffected() {
    assert_eq!(interpret("f @@ {1, 2}").unwrap(), "f[1, 2]");
    assert_eq!(interpret("Plus @@ {1, 2, 3}").unwrap(), "6");
    assert_eq!(interpret("myf = Plus; myf @@ {1, 2, 3}").unwrap(), "6");
  }
}

/// Apply on a rendered graphic replaces the head of its symbolic form, as
/// Part reads it (it used to hand back the graphic itself).
mod apply_rendered_graphics {
  use super::*;

  #[test]
  fn apply_lists_the_parts_of_a_graphic() {
    assert_eq!(
      interpret(
        "g = Graphics3D[{Red, Sphere[{1, 2, 3}]}, ImageSize -> 300]; \
         {List @@ g, f @@ g}"
      )
      .unwrap(),
      "{{{RGBColor[1, 0, 0], Sphere[{1, 2, 3}]}, ImageSize -> 300}, \
f[{RGBColor[1, 0, 0], Sphere[{1, 2, 3}]}, ImageSize -> 300]}"
    );
    assert_eq!(
      interpret("List @@ Graphics[Point[{0, 0}], Axes -> True]").unwrap(),
      "{Point[{0, 0}], Axes -> True}"
    );
  }
}

mod apply_held_arguments {
  use super::*;

  // When the source head held its arguments (Hold, HoldForm, …), replacing it
  // with a non-holding head must evaluate those arguments, while replacing it
  // with another holding head must not — i.e. the new head's attributes govern.

  #[test]
  fn list_evaluates_held_arguments() {
    assert_eq!(
      interpret("Apply[List, Hold[1 + 1, 2 + 2]]").unwrap(),
      "{2, 4}"
    );
  }

  #[test]
  fn operator_form_evaluates_held_arguments() {
    assert_eq!(interpret("List @@ Hold[1 + 1]").unwrap(), "{2}");
    assert_eq!(interpret("Times @@ Hold[2 + 1, 3]").unwrap(), "9");
  }

  #[test]
  fn unknown_head_evaluates_held_arguments() {
    assert_eq!(interpret("Apply[f, Hold[1 + 1]]").unwrap(), "f[2]");
  }

  #[test]
  fn holdform_source_is_evaluated_under_list() {
    assert_eq!(interpret("Apply[List, HoldForm[1 + 1]]").unwrap(), "{2}");
  }

  #[test]
  fn holding_new_head_keeps_arguments_unevaluated() {
    // Hold has HoldAll, so the lifted (still unevaluated) argument stays put.
    assert_eq!(
      interpret("Apply[Hold, Hold[1 + 1]]").unwrap(),
      "Hold[1 + 1]"
    );
    assert_eq!(
      interpret("HoldForm @@ Hold[1 + 1]").unwrap(),
      "HoldForm[1 + 1]"
    );
  }

  #[test]
  fn list_source_already_evaluated_then_held() {
    // The source list evaluates 1 + 1 to 2 before Apply runs, so Hold[2].
    assert_eq!(interpret("Apply[Hold, {1 + 1}]").unwrap(), "Hold[2]");
  }
}

mod map_level_compound_head {
  use super::*;

  // Map with a level spec rebuilds the parts it descends through. A part
  // with a compound head such as `h[1][2]` must keep `h[1]` as its head
  // expression, so it still evaluates once `h` gets a definition.
  #[test]
  fn rebuilt_part_keeps_compound_head() {
    assert_eq!(
      interpret("Head[First[Map[f, {h[1][2]}, {2}]]]").unwrap(),
      "h[1]"
    );
    assert_eq!(
      interpret("Map[f, {h[1][2], g[x][y]}, {2}]").unwrap(),
      "{h[1][f[2]], g[x][f[y]]}"
    );
    assert_eq!(interpret("Map[f, h[1][2], {-1}]").unwrap(), "h[1][f[2]]");
  }

  #[test]
  fn rebuilt_part_evaluates_with_later_definition() {
    assert_eq!(
      interpret("r = Map[f, {{h[1][2]}}, {2}]; h[a_][b_] := a + b; r").unwrap(),
      "{{f[3]}}"
    );
  }

  // A Block result built by Map is evaluated again once the blocked
  // symbol's definitions are back.
  #[test]
  fn block_result_from_level_map_reevaluates() {
    assert_eq!(
      interpret(
        "h[a_][b_][c_] := a + b + c; \
         Block[{h, k}, k = h[1]; Map[Line, {{{k[2][3]}}}, {2}]]"
      )
      .unwrap(),
      "{{Line[{6}]}}"
    );
  }

  #[test]
  fn heads_mapped_as_expressions() {
    assert_eq!(
      interpret("Map[f, {h[1][2]}, {2}, Heads -> True]").unwrap(),
      "{f[h[1]][f[2]]}"
    );
  }
}

mod map_operator_composite_head {
  use super::*;

  // Map applies the whole composite head to each element as a curried call:
  // g[a] /@ {1, 2} → {g[a][1], g[a][2]}, not {g[a, 1], g[a, 2]}.
  #[test]
  fn map_composite_function_call_head() {
    assert_eq!(interpret("g[a] /@ {1, 2}").unwrap(), "{g[a][1], g[a][2]}");
    assert_eq!(
      interpret("Map[g[a], {1, 2}]").unwrap(),
      "{g[a][1], g[a][2]}"
    );
    assert_eq!(
      interpret("g[a, b] /@ {1, 2}").unwrap(),
      "{g[a, b][1], g[a, b][2]}"
    );
  }

  #[test]
  fn map_operator_heads_reduce() {
    assert_eq!(
      interpret("Composition[f, g] /@ {1, 2}").unwrap(),
      "{f[g[1]], f[g[2]]}"
    );
    assert_eq!(
      interpret("OperatorApplied[Power][2] /@ {1, 2, 3}").unwrap(),
      "{1, 4, 9}"
    );
    assert_eq!(
      interpret("ReverseApplied[f] /@ {{1, 2}, {3, 4}}").unwrap(),
      "{f[{1, 2}], f[{3, 4}]}"
    );
  }

  // `/@` evaluates its head like `Map[…]` does: a curried call returning a
  // function (a pattern variable bound to `Function[{h}, Function[…]]`
  // applied to an argument) maps that function, not the unevaluated call.
  #[test]
  fn map_operator_evaluates_curried_head() {
    assert_eq!(
      interpret("Function[{h}, Function[{n}, n^h]][2] /@ Range[3]").unwrap(),
      "{1, 4, 9}"
    );
    assert_eq!(
      interpret(
        "w[f_] := Table[f[j - 1] /@ Range[j - 1], {j, 3, 2, -1}]; \
         w[Function[{h}, Function[{n}, h n]]]"
      )
      .unwrap(),
      "{{2, 4}, {1}}"
    );
    assert_eq!(
      interpret("f /@ <|a -> 1, b :> 2|>").unwrap(),
      "<|a -> f[1], b :> f[2]|>"
    );
  }

  // `h@x` is `h[x]` for any head: a part of a list of functions is
  // extracted first, as in the bracket form.
  #[test]
  fn prefix_apply_part_head_evaluates() {
    assert_eq!(interpret("oper = {f, g}; oper[[1]]@x").unwrap(), "f[x]");
    assert_eq!(interpret("h = {(#^2 &)}; h[[1]]@3").unwrap(), "9");
    assert_eq!(
      interpret("ops = {(# &), Reverse}; ops[[2]]@{1, 2}").unwrap(),
      "{2, 1}"
    );
    assert_eq!(interpret("Hold[h[[1]]@x]").unwrap(), "Hold[h[[1]][x]]");
  }

  // Postfix (//) and prefix (@) with a composite head also curry.
  #[test]
  fn postfix_and_prefix_composite_head() {
    assert_eq!(interpret("x // g[a]").unwrap(), "g[a][x]");
    assert_eq!(interpret("g[a] @ x").unwrap(), "g[a][x]");
  }

  // Plain heads are unaffected.
  #[test]
  fn simple_head_unaffected() {
    assert_eq!(interpret("f /@ {1, 2}").unwrap(), "{f[1], f[2]}");
  }
}

mod arithmetic_head_application {
  use super::*;

  // A compound arithmetic head stays an inert, parenthesized curried call
  // across every application operator — not mis-associated as f + g[x].
  #[test]
  fn prefix_at() {
    assert_eq!(interpret("(f + g) @ x").unwrap(), "(f + g)[x]");
    assert_eq!(interpret("(a*b) @ x").unwrap(), "(a*b)[x]");
    assert_eq!(interpret("(f - g) @ x").unwrap(), "(f - g)[x]");
  }

  #[test]
  fn postfix_slashslash() {
    assert_eq!(interpret("x // (f + g)").unwrap(), "(f + g)[x]");
  }

  // A bare Slot-based pure function as the right operand of `//` — no
  // enclosing parens — must parse the same as the parenthesized form.
  #[test]
  fn postfix_slashslash_bare_slot_function() {
    assert_eq!(interpret("5 // #&").unwrap(), "5");
    assert_eq!(interpret("5 // #+1&").unwrap(), "6");
    assert_eq!(interpret("{1, 2} // #&").unwrap(), "{1, 2}");
    // Must match the already-supported parenthesized form exactly — if the
    // bare form were double-wrapped in an extra Function, {3, 4} would bind
    // to an unused outer slot and #1/#2 would stay unevaluated inside it.
    assert_eq!(
      interpret("{3, 4} // #1+#2&").unwrap(),
      interpret("{3, 4} // (#1+#2)&").unwrap()
    );
  }

  #[test]
  fn map_and_apply() {
    assert_eq!(
      interpret("(f + g) /@ {1, 2}").unwrap(),
      "{(f + g)[1], (f + g)[2]}"
    );
    assert_eq!(interpret("(f + g) @@ {1, 2}").unwrap(), "(f + g)[1, 2]");
  }

  #[test]
  fn full_form_is_curried() {
    assert_eq!(interpret("Head[(f + g) @ x]").unwrap(), "f + g");
  }
}

// Once[expr] evaluates expr and returns the result (no surviving wrapper).
mod once_wrapper {
  use super::*;

  #[test]
  fn unwraps_to_value() {
    assert_eq!(interpret("Once[1 + 1]").unwrap(), "2");
    assert_eq!(interpret("Head[Once[1 + 1]]").unwrap(), "Integer");
    assert_eq!(interpret("Once[Range[3]]").unwrap(), "{1, 2, 3}");
  }

  #[test]
  fn two_argument_form() {
    // Once[expr, loc] caches at a location; the returned value is the same.
    assert_eq!(interpret("Once[5 + 5, \"KernelSession\"]").unwrap(), "10");
  }
}

// NCache[expr, value] tags expr with a numeric approximation. It is inert
// in wolframscript: it keeps both halves and never unwraps.
mod ncache_wrapper {
  use super::*;

  #[test]
  fn stays_unevaluated() {
    assert_eq!(
      interpret("NCache[1/3, 0.3333333333333333]").unwrap(),
      "NCache[1/3, 0.3333333333333333]"
    );
    assert_eq!(
      interpret("NCache[Pi/4, 0.7853981633974483]").unwrap(),
      "NCache[Pi/4, 0.7853981633974483]"
    );
  }

  #[test]
  fn keeps_its_own_head() {
    assert_eq!(
      interpret("Head[NCache[1/3, 0.3333333333333333]]").unwrap(),
      "NCache"
    );
  }

  #[test]
  fn survives_inside_a_list() {
    assert_eq!(
      interpret("{0, NCache[2/45, 0.044444], 1}").unwrap(),
      "{0, NCache[2/45, 0.044444], 1}"
    );
  }

  // A Manipulate slider bound saved by the front end carries the wrapper;
  // the control parser reads the exact half through it.
  #[test]
  fn manipulate_reads_through_the_wrapper() {
    assert_eq!(
      interpret("Manipulate[u, {u, NCache[1/4, 0.25], 1}] // Head").unwrap(),
      "Manipulate"
    );
  }
}

// ApplyTo[x, f] / x //= f: applies f to the held variable's value,
// reassigns, and returns the new value. Verified against wolframscript.
mod apply_to {
  use super::*;

  #[test]
  fn applies_and_reassigns() {
    clear_state();
    assert_eq!(
      interpret("x = 5; ApplyTo[x, f]; InputForm[x]").unwrap(),
      "InputForm[f[5]]"
    );
    clear_state();
    assert_eq!(
      interpret("y = {1, 2, 3}; y //= Reverse; y").unwrap(),
      "{3, 2, 1}"
    );
    // Returns the new value; pure functions and operator forms apply.
    clear_state();
    assert_eq!(interpret("w = 2; w //= (# + 10 &)").unwrap(), "12");
    clear_state();
    assert_eq!(
      interpret("lst = {5, 6}; lst //= Map[g]; lst").unwrap(),
      "{g[5], g[6]}"
    );
    // Neighboring operators are unaffected.
    clear_state();
    assert_eq!(interpret("{a // f, 3/2}").unwrap(), "{f[a], 3/2}");
  }

  #[test]
  fn attributes_and_rvalue() {
    clear_state();
    assert_eq!(
      interpret("Attributes[ApplyTo]").unwrap(),
      "{HoldFirst, Protected}"
    );
    clear_state();
    let r = interpret_with_stdout("ApplyTo[z, g]").unwrap();
    assert_eq!(r.result, "ApplyTo[z, g]");
    assert!(r.warnings[0].contains(
      "ApplyTo::rvalue: z is not a variable with a value, so its value \
       cannot be changed."
    ));
  }
}

// `f /@ expr` and `f @@@ expr` used to handle only lists and associations,
// while the `Map[f, expr]` / `MapApply[f, expr]` spellings handled any head.
// Both spellings now share one implementation.
mod map_operator_forms {
  use super::*;

  //   wolframscript -code 'f /@ g[a, b]'
  #[test]
  fn map_operator_threads_over_any_head() {
    clear_state();
    assert_eq!(interpret("f /@ g[a, b]").unwrap(), "g[f[a], f[b]]");
    assert_eq!(interpret("Map[f, g[a, b]]").unwrap(), "g[f[a], f[b]]");
  }

  // The mapped function is evaluated first, so a part extraction or a
  // compound head resolves to the function it denotes.
  #[test]
  fn map_operator_evaluates_part_head() {
    clear_state();
    assert_eq!(
      interpret("g = {h[1], h[2]}; h[1][x_] := x + 1; g[[1]] /@ {1, 2}")
        .unwrap(),
      "{2, 3}"
    );
    assert_eq!(
      interpret("g = {h[1], h[2]}; h[1][x_] := x + 1; Map[g[[1]], {1, 2}]")
        .unwrap(),
      "{2, 3}"
    );
    assert_eq!(interpret("If[True, f, g] /@ {1}").unwrap(), "{f[1]}");
  }

  // Atoms have no parts, so mapping leaves them alone.
  //   wolframscript -code 'f /@ 5'
  #[test]
  fn map_over_atoms_is_the_identity() {
    clear_state();
    assert_eq!(interpret("f /@ g").unwrap(), "g");
    assert_eq!(interpret("f /@ 5").unwrap(), "5");
    assert_eq!(interpret("f /@ \"str\"").unwrap(), "str");
    assert_eq!(interpret("MapIndexed[f, g]").unwrap(), "g");
    assert_eq!(interpret("MapIndexed[f, 5]").unwrap(), "5");
  }

  // Nothing is dropped from lists but kept inside other heads, in both
  // spellings.
  //   wolframscript -code 'f /@ {a, Nothing, b}'
  #[test]
  fn map_nothing_handling_matches_function_form() {
    clear_state();
    assert_eq!(interpret("f /@ {a, Nothing, b}").unwrap(), "{f[a], f[b]}");
    assert_eq!(
      interpret("f /@ g[a, Nothing, b]").unwrap(),
      "g[f[a], f[Nothing], f[b]]"
    );
  }

  //   wolframscript -code 'f @@@ g[{a, b}, {c}]'
  #[test]
  fn map_apply_operator_threads_over_any_head() {
    clear_state();
    assert_eq!(
      interpret("f @@@ g[{a, b}, {c}]").unwrap(),
      "g[f[a, b], f[c]]"
    );
    // Elements that are atoms have no head to replace.
    assert_eq!(interpret("f @@@ g[a, b]").unwrap(), "g[a, b]");
    assert_eq!(interpret("f @@@ g").unwrap(), "g");
    assert_eq!(interpret("f @@@ 5").unwrap(), "5");
  }

  // MapThread reports a bad second argument rather than failing outright.
  //   wolframscript -code 'MapThread[f, {g}]'
  #[test]
  fn map_thread_reports_bad_arguments() {
    clear_state();
    let r = interpret_with_stdout("MapThread[f, {g}]").unwrap();
    assert_eq!(r.result, "MapThread[f, {g}]");
    assert!(r.warnings[0].contains(
      "MapThread::mptd: Object g at position {2, 1} in MapThread[f, {g}] \
       has only 0 of required 1 dimensions."
    ));
    clear_state();
    let r = interpret_with_stdout("MapThread[f, g]").unwrap();
    assert_eq!(r.result, "MapThread[f, g]");
    assert!(r.warnings[0].contains(
      "MapThread::list: List expected at position 2 in MapThread[f, g]."
    ));
    // Well-formed calls are unaffected.
    clear_state();
    assert_eq!(
      interpret("MapThread[f, {{a, b}, {c, d}}]").unwrap(),
      "{f[a, c], f[b, d]}"
    );
  }
}

// A composite head has to survive as a head, both structurally and when
// printed. `(u -> v)[x]` used to collapse into a symbol literally named
// "u -> v", which printed as `u -> v[x]` — a form that reads back as
// something else entirely.
mod composite_heads {
  use super::*;

  //   wolframscript -code 'ToString[(u -> v)[x], InputForm]'
  #[test]
  fn rule_and_pattern_heads_stay_composite() {
    clear_state();
    assert_eq!(interpret("Head[Head[(u -> v)[x]]]").unwrap(), "Rule");
    assert_eq!(
      interpret("ToString[(u -> v)[x], InputForm]").unwrap(),
      "(u -> v)[x]"
    );
    assert_eq!(
      interpret("ToString[(u :> v)[x], InputForm]").unwrap(),
      "(u :> v)[x]"
    );
    assert_eq!(
      interpret("ToString[Pattern[u, Blank[]][x], InputForm]").unwrap(),
      "(u_)[x]"
    );
    assert_eq!(
      interpret("ToString[Pattern[u, BlankSequence[]][x], InputForm]").unwrap(),
      "(u__)[x]"
    );
    // A bare blank is unambiguous and takes no parentheses.
    assert_eq!(
      interpret("ToString[Blank[][x], InputForm]").unwrap(),
      "_[x]"
    );
  }

  // Heads that print in operator form need parentheses so the trailing
  // bracket does not bind to their last operand on re-parse.
  //   wolframscript -code 'ToString[And[u, v][x], InputForm]'
  #[test]
  fn operator_form_heads_are_parenthesized() {
    clear_state();
    assert_eq!(
      interpret("ToString[And[u, v][x], InputForm]").unwrap(),
      "(u && v)[x]"
    );
    assert_eq!(
      interpret("ToString[Or[u, v][x], InputForm]").unwrap(),
      "(u || v)[x]"
    );
    assert_eq!(
      interpret("ToString[Alternatives[u, v][x], InputForm]").unwrap(),
      "(u | v)[x]"
    );
    assert_eq!(
      interpret("ToString[Span[u, v][x], InputForm]").unwrap(),
      "(u ;; v)[x]"
    );
    assert_eq!(
      interpret("ToString[Factorial[u][x], InputForm]").unwrap(),
      "(u!)[x]"
    );
    assert_eq!(
      interpret("ToString[Repeated[u][x], InputForm]").unwrap(),
      "(u..)[x]"
    );
    assert_eq!(
      interpret("ToString[Optional[u][x], InputForm]").unwrap(),
      "(Optional[u])[x]"
    );
  }

  // Heads that already print self-delimited stay bare.
  #[test]
  fn atomic_and_bracketed_heads_stay_bare() {
    clear_state();
    assert_eq!(
      interpret("ToString[f[u][x], InputForm]").unwrap(),
      "f[u][x]"
    );
    assert_eq!(
      interpret("ToString[List[u, v][x], InputForm]").unwrap(),
      "{u, v}[x]"
    );
    // Plus and Times were already parenthesized and stay that way.
    assert_eq!(
      interpret("ToString[Plus[u, v][x], InputForm]").unwrap(),
      "(u + v)[x]"
    );
  }
}

// An expression with no parts is still one level deeper than an atom: the
// empty maximum over its parts is the depth of an atom, not zero. Woxi
// reported Depth[{}] as 1, the same as Depth[a].
mod depth_of_empty_expressions {
  use super::*;

  //   wolframscript -code 'Depth[{}]'
  #[test]
  fn empty_containers_are_one_deeper_than_atoms() {
    clear_state();
    assert_eq!(interpret("Depth[a]").unwrap(), "1");
    assert_eq!(interpret("Depth[{}]").unwrap(), "2");
    assert_eq!(interpret("Depth[f[]]").unwrap(), "2");
    assert_eq!(interpret("Depth[<||>]").unwrap(), "2");
  }

  //   wolframscript -code 'Depth[{{}}]'
  #[test]
  fn empty_containers_nest() {
    clear_state();
    assert_eq!(interpret("Depth[{{}}]").unwrap(), "3");
    assert_eq!(interpret("Depth[{{}, {}}]").unwrap(), "3");
    assert_eq!(interpret("Depth[{{{}}}]").unwrap(), "4");
    assert_eq!(interpret("Depth[f[g[]]]").unwrap(), "3");
    assert_eq!(interpret("Depth[Hold[f[]]]").unwrap(), "3");
  }

  // Non-empty expressions are unaffected.
  #[test]
  fn populated_expressions_unchanged() {
    clear_state();
    assert_eq!(interpret("Depth[{a}]").unwrap(), "2");
    assert_eq!(interpret("Depth[{{a}}]").unwrap(), "3");
    assert_eq!(interpret("Depth[f[a, g[b]]]").unwrap(), "3");
    assert_eq!(interpret("Depth[<|1 -> a|>]").unwrap(), "2");
  }
}

// A replacement-rules argument that is not a rule, a list of rules, or a
// dispatch table is reported and the call left unevaluated. Replace never
// reported it at all, and the function-call spellings of ReplaceAll and
// ReplaceRepeated silently returned the expression unchanged.
mod invalid_replacement_rules {
  use super::*;

  //   wolframscript -code 'Replace[f[a], a, {1}]'
  #[test]
  fn replace_reports_non_rules() {
    clear_state();
    let r = interpret_with_stdout("Replace[f[a], a, {1}]").unwrap();
    assert_eq!(r.result, "Replace[f[a], a, {1}]");
    assert!(r.warnings[0].contains(
      "Replace::reps: {a} is neither a list of replacement rules nor a \
       valid dispatch table and so cannot be used for replacing."
    ));
    clear_state();
    let r = interpret_with_stdout("Replace[x, b]").unwrap();
    assert_eq!(r.result, "Replace[x, b]");
    assert!(r.warnings[0].contains("Replace::reps: {b} is neither"));
  }

  // The function-call spellings validate exactly like `/.` and `//.`.
  //   wolframscript -code 'ReplaceAll[x, 5]'
  #[test]
  fn function_forms_validate_like_the_operators() {
    clear_state();
    // The unevaluated call prints as the operator, as in wolframscript.
    let r = interpret_with_stdout("ReplaceAll[x, 5]").unwrap();
    assert_eq!(r.result, "x /. 5");
    assert!(r.warnings[0].contains("ReplaceAll::reps: {5} is neither"));
    clear_state();
    let r = interpret_with_stdout("ReplaceRepeated[x, 5]").unwrap();
    assert_eq!(r.result, "x //. 5");
    assert!(r.warnings[0].contains("ReplaceRepeated::reps: {5} is neither"));
  }

  // The offending argument is shown as a list of rules, so a bare rule is
  // wrapped in braces while one that is already a list is shown as is.
  //   wolframscript -code 'x /. {a -> b, c}'
  #[test]
  fn message_shows_the_rules_as_a_list() {
    clear_state();
    let r = interpret_with_stdout("x /. {a -> b, c}").unwrap();
    assert_eq!(r.result, "x /. {a -> b, c}");
    assert!(
      r.warnings[0].contains("ReplaceAll::reps: {a -> b, c} is neither"),
      "unexpected message: {}",
      r.warnings[0]
    );
  }

  // Well-formed rules are unaffected, including the empty list and the
  // nested list-of-lists form.
  #[test]
  fn valid_rules_still_replace() {
    clear_state();
    assert_eq!(interpret("Replace[x, {}]").unwrap(), "x");
    assert_eq!(interpret("x /. {}").unwrap(), "x");
    assert_eq!(interpret("Replace[x, a -> b]").unwrap(), "x");
    assert_eq!(interpret("Replace[a, a -> b]").unwrap(), "b");
    assert_eq!(interpret("Replace[x, {{a -> b}}]").unwrap(), "{x}");
    assert_eq!(interpret("x /. {{a -> b}}").unwrap(), "{x}");
    assert_eq!(interpret("ReplaceAll[a, a -> b]").unwrap(), "b");
    assert_eq!(interpret("ReplaceRepeated[a, a -> b]").unwrap(), "b");
  }
}

// The one-argument call of an operator-form function is the unapplied operator,
// not an arity error, and applying it puts the subject first.
mod subject_first_operator_forms {
  use super::*;

  #[test]
  fn unapplied_operators_are_silent() {
    clear_state();
    for call in [
      "ReplaceAll[a -> b]",
      "ReplaceRepeated[a -> b]",
      "StringReplace[\"a\" -> \"b\"]",
      "SequenceReplace[{1, 2} -> x]",
      "StringPosition[\"a\"]",
      "StringDelete[\"a\"]",
    ] {
      let echoed = interpret(call).unwrap();
      assert!(
        echoed.starts_with(call.split('[').next().unwrap()),
        "for {call}: got {echoed}"
      );
    }
    // Regression: these used to report ReplaceAll::argr, StringReplace::argbu,
    // StringPosition::argmu and friends.
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "got {msgs:?}");
  }

  #[test]
  fn applying_them_puts_the_subject_first() {
    clear_state();
    assert_eq!(interpret("ReplaceAll[a -> b][{a, c}]").unwrap(), "{b, c}");
    assert_eq!(
      interpret("ReplaceRepeated[a -> b][{a, c}]").unwrap(),
      "{b, c}"
    );
    assert_eq!(
      interpret("StringReplace[\"a\" -> \"b\"][{\"aa\"}]").unwrap(),
      "{bb}"
    );
    // Newly wired operator forms.
    assert_eq!(
      interpret("SequenceReplace[{1, 2} -> x][{1, 2, 3}]").unwrap(),
      "{x, 3}"
    );
    assert_eq!(
      interpret("StringPosition[\"a\"][{\"aba\"}]").unwrap(),
      "{{{1, 1}, {3, 3}}}"
    );
    assert_eq!(interpret("StringDelete[\"a\"][{\"aba\"}]").unwrap(), "{b}");
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "got {msgs:?}");
  }

  // Merge's operator form only fires on a list of associations or rules;
  // anything else reports Merge::list1 and stays a curried call instead of
  // being rewritten with the arguments swapped.
  #[test]
  fn merge_checks_its_subject() {
    assert_eq!(
      interpret("Merge[Total][{<|a -> 1|>, <|a -> 2, b -> 3|>}]").unwrap(),
      "<|a -> 3, b -> 3|>"
    );
    assert_eq!(
      interpret("Merge[Total][{a -> 1, a -> 2}]").unwrap(),
      "<|a -> 3|>"
    );
    clear_state();
    assert_eq!(
      interpret("Merge[{<|a -> 1|>}][Total]").unwrap(),
      "Merge[{<|a -> 1|>}][Total]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Merge::list1: The argument Total is not a valid list of \
         Associations or rules or lists of rules."
      )),
      "got {msgs:?}"
    );
    // A bare association is not a list of associations either.
    clear_state();
    assert_eq!(
      interpret("Merge[Total][<|a -> 1|>]").unwrap(),
      "Merge[Total][<|a -> 1|>]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("Merge::list1")),
      "got {msgs:?}"
    );
  }
}

mod apply_and_map_at_compound_heads {
  use super::*;

  // A compound head is a head: Apply replaces it, leaving the arguments of
  // the outermost call.
  #[test]
  fn apply_replaces_a_compound_head() {
    assert_eq!(interpret("Apply[f, g[x][y]]").unwrap(), "f[y]");
    assert_eq!(interpret("Apply[f, g[x][y][z]]").unwrap(), "f[z]");
    assert_eq!(interpret("Apply[f, g[x][y], {0}]").unwrap(), "f[y]");
    assert_eq!(interpret("Apply[f, g[x][y], {0, 1}]").unwrap(), "f[y]");
  }

  // Level 1 of g[x][y] is its argument y, an atom with no head to replace.
  #[test]
  fn apply_at_level_one_leaves_an_atom_alone() {
    assert_eq!(interpret("Apply[f, g[x][y], {1}]").unwrap(), "g[x][y]");
    assert_eq!(interpret("Apply[f, {g[x][y]}, {1}]").unwrap(), "{f[y]}");
  }

  // Rules and comparison chains have heads too, so a level specification
  // reaches them the same way the plain form does.
  #[test]
  fn apply_at_level_zero_reaches_rules_and_comparisons() {
    assert_eq!(interpret("Apply[f, a -> b, {0}]").unwrap(), "f[a, b]");
    assert_eq!(interpret("Apply[f, a == b, {0}]").unwrap(), "f[a, b]");
    assert_eq!(interpret("Apply[f, a -> b, {0, 1}]").unwrap(), "f[a, b]");
    // Level 1 alone is the two sides, which are atoms here.
    assert_eq!(interpret("Apply[f, a -> b, 1]").unwrap(), "a -> b");
  }

  // MapAt addresses the head as position 0, and a longer path descends into
  // a compound one.
  #[test]
  fn map_at_reaches_the_head() {
    assert_eq!(interpret("MapAt[f, g[x], {0}]").unwrap(), "f[g][x]");
    assert_eq!(interpret("MapAt[f, g[x][y], {0}]").unwrap(), "f[g[x]][y]");
    assert_eq!(interpret("MapAt[f, g[x][y], {1}]").unwrap(), "g[x][f[y]]");
    assert_eq!(
      interpret("MapAt[f, g[x][y], {0, 1}]").unwrap(),
      "g[f[x]][y]"
    );
  }

  #[test]
  fn map_at_reaches_both_sides_of_a_rule() {
    assert_eq!(interpret("MapAt[f, a -> b, {1}]").unwrap(), "f[a] -> b");
    assert_eq!(interpret("MapAt[f, a -> b, {2}]").unwrap(), "a -> f[b]");
    assert_eq!(interpret("MapAt[f, a :> b, {2}]").unwrap(), "a :> f[b]");
  }

  // The rebuilt expression comes back evaluated, so an operator-form head
  // prints as the operator and a sum is reordered canonically.
  #[test]
  fn map_at_returns_an_evaluated_expression() {
    assert_eq!(interpret("MapAt[f, a == b, {1}]").unwrap(), "f[a] == b");
    assert_eq!(interpret("MapAt[f, a + b, {1}]").unwrap(), "b + f[a]");
    assert_eq!(interpret("MapAt[f, a && b, {2}]").unwrap(), "a && f[b]");
  }
}

/// `Composition[f, g][x]` is the *expression* `f[g[x]]`, so it is built and
/// then evaluated as a whole: a holding `f` keeps `g[x]` unevaluated. WLX
/// interpolates with `ToExpression[…, InputForm, FakeHold @* ToString]` and
/// relies on the `ToString` surviving inside the `HoldAll` wrapper until the
/// wrapper is stripped. Verified against wolframscript.
mod composition_under_a_holding_head {
  use super::*;

  #[test]
  fn the_outer_head_holds_the_inner_call() {
    clear_state();
    assert_eq!(
      interpret("SetAttributes[compFH, HoldAll]; (compFH @* ToString)[1 + 2]")
        .unwrap(),
      "compFH[ToString[3]]"
    );
    // Without a hold attribute the inner call evaluates as usual.
    assert_eq!(interpret("(compG @* ToString)[1 + 2]").unwrap(), "compG[3]");
    // `ToString` of the outer call is the text of the call it wraps.
    assert_eq!(
      interpret("SetAttributes[compFH, HoldAll]; (ToString @* compFH)[1 + 2]")
        .unwrap(),
      "compFH[3]"
    );
  }

  /// `ToExpression[str, form, h]` takes any head, not only a symbol.
  #[test]
  fn to_expression_accepts_a_compound_wrapper_head() {
    clear_state();
    assert_eq!(
      interpret(
        "SetAttributes[compFH, HoldAll]; \
         ToExpression[\"1+2\", InputForm, compFH @* ToString]"
      )
      .unwrap(),
      "compFH[ToString[3]]"
    );
    // Stripping the wrapper leaves the `ToString` to run.
    assert_eq!(
      interpret(
        "ToExpression[\"1+2\", InputForm, compFH @* ToString] //. \
         {compFH[x_] :> x}"
      )
      .unwrap(),
      "3"
    );
  }
}

mod unevaluated_call_reuses_arguments {
  use super::*;

  // A call no rule applies to is rebuilt from its evaluated arguments by
  // moving them, not by deep-copying them. The copy, paid at every level,
  // made re-evaluating a nested result quadratic in its depth, so this Fold
  // was cubic overall (n = 500 took 2.6 s in a release build).
  #[test]
  fn deep_fold_result() {
    assert_eq!(
      interpret("Fold[h[{#1, #2}] &, 0, Range[3]]").unwrap(),
      "h[{h[{h[{0, 1}], 2}], 3}]"
    );
    assert_eq!(
      interpret("Depth[Fold[h[{#1, #2}] &, 0, Range[400]]]").unwrap(),
      "801"
    );
  }

  // The rules that do apply still see the call.
  #[test]
  fn rules_still_apply() {
    assert_eq!(interpret("g /: h[g, x_] := x; h[g, 5]").unwrap(), "5");
    assert_eq!(interpret("h[1, Sequence[2, 3]]").unwrap(), "h[1, 2, 3]");
    assert_eq!(
      interpret("f[x_] := x^2; {h[f[3]], h[]}").unwrap(),
      "{h[9], h[]}"
    );
  }
}

mod parenthesized_head_after_implicit_times {
  use super::*;

  #[test]
  fn paren_group_called_after_juxtaposed_factor() {
    assert_eq!(interpret("2 (b)[x]").unwrap(), "2*b[x]");
    assert_eq!(interpret("(a)(b)[x]").unwrap(), "a*b[x]");
  }

  #[test]
  fn pure_function_in_parens_after_factor() {
    assert_eq!(interpret("2 (#+1&)[3]").unwrap(), "8");
  }

  #[test]
  fn map_thread_interpolating_function() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 0}, {1, 1}, {2, 4}}]; MapThread[f, {{1, 1.5}}]"
      )
      .unwrap(),
      "{1, 2.25}"
    );
  }
  #[test]
  fn map_thread_ndsolve_solution_pde() {
    // The solution of a PDE is applied to (t, x) pairs, not extended by them.
    assert_eq!(
      interpret(
        "s = NDSolve[{D[u[t, x], t] == D[u[t, x], x, x], u[0, x] == Sin[Pi x], u[t, 0] == 0, u[t, 1] == 0}, u, {t, 0, 0.1}, {x, 0, 1}]; f = u /. First[s]; Max[Abs[MapThread[f, {{0, 0.1}, {0.5, 0.5}}] - {1, Exp[-Pi^2/10]}]] < 0.01"
      )
      .unwrap(),
      "True"
    );
  }
}

mod apply_sequence_at_level {
  use super::*;

  #[test]
  fn sequence_children_splice_into_parent_list() {
    assert_eq!(
      interpret("Apply[Sequence, {{a}, {b, c}}, {1}]").unwrap(),
      "{a, b, c}"
    );
    assert_eq!(
      interpret("Sort[Apply[Sequence, {{3}, {2, 1}}, {1}]]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("Length[Apply[Sequence, {{a}, {b, c}, {}}, {1}]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn sequence_children_splice_into_parent_call() {
    assert_eq!(
      interpret("Apply[Sequence, g[{a}, {b, c}], {1}]").unwrap(),
      "g[a, b, c]"
    );
  }
}

mod negative_levels_and_compound_heads {
  use super::*;

  /// A negative level selects subexpressions by their own Depth, wherever
  /// they sit, not relative to the depth of the whole expression.
  #[test]
  fn apply_negative_level_uses_each_subexpression_depth() {
    assert_eq!(
      interpret("Apply[f, {{1, 2}, {{3, 4}, {5, 6}}}, {-2}]").unwrap(),
      "{f[1, 2], {f[3, 4], f[5, 6]}}"
    );
    assert_eq!(
      interpret("Apply[f, {{1, 2}, {{3, 4}, {5, {6}}}}, {-2}]").unwrap(),
      "{f[1, 2], {f[3, 4], {5, f[6]}}}"
    );
    assert_eq!(
      interpret("Apply[f, {{1, 2}, {{3, 4}, {5, 6}}}, {-3}]").unwrap(),
      "{{1, 2}, f[{3, 4}, {5, 6}]}"
    );
  }

  #[test]
  fn apply_negative_level_ranges() {
    assert_eq!(
      interpret("Apply[f, {{1, 2}, {{3, 4}, {5, 6}}}, {-3, -2}]").unwrap(),
      "{f[1, 2], f[f[3, 4], f[5, 6]]}"
    );
    assert_eq!(
      interpret("Apply[f, {{1, 2}, {{3, 4}, {5, 6}}}, -2]").unwrap(),
      "{f[1, 2], f[f[3, 4], f[5, 6]]}"
    );
  }

  /// A compound head is applied to the threaded arguments, never extended
  /// by them.
  #[test]
  fn map_thread_with_compound_head() {
    assert_eq!(
      interpret("MapThread[g[h], {{1, 3}, {2, 4}}]").unwrap(),
      "{g[h][1, 2], g[h][3, 4]}"
    );
  }
}

// Setting[expr] evaluates to expr; an inline color control gives its color.
mod setting {
  use super::*;

  #[test]
  fn plain_value() {
    assert_eq!(interpret("Setting[1 + 1]").unwrap(), "2");
    assert_eq!(interpret("Setting[x]").unwrap(), "x");
  }

  #[test]
  fn color_slider_gives_its_color() {
    assert_eq!(
      interpret("Setting[ColorSlider[RGBColor[1, 0, 0]]]").unwrap(),
      "RGBColor[1, 0, 0]"
    );
    assert_eq!(
      interpret("c = Setting[ColorSetter[GrayLevel[0.5]]]; c").unwrap(),
      "GrayLevel[0.5]"
    );
  }

  // A box is not a control: Setting leaves it alone (wolframscript).
  #[test]
  fn boxes_are_left_alone() {
    assert_eq!(
      interpret(
        "Setting[ColorSetterBox[RGBColor[1, 0, 0], \"SwatchSpectrum\"]]"
      )
      .unwrap(),
      "ColorSetterBox[RGBColor[1, 0, 0], SwatchSpectrum]"
    );
  }

  // Nested Dynamic objects settle as well before the result is evaluated
  // (wolframscript: 11, 1 and Hold[a]).
  #[test]
  fn nested_dynamic_settles() {
    clear_state();
    assert_eq!(
      interpret(
        "a = 1; f[x_Integer] := x + 10; b = Dynamic[f[Dynamic[a]]]; \
         {Setting[b], Setting[Dynamic[Dynamic[a]]], Setting[Hold[Dynamic[a]]]}"
      )
      .unwrap(),
      "{11, 1, Hold[a]}"
    );
  }
}

// Regressions from the "Sudoku Game" Demonstration notebook.
mod sudoku_game_regressions {
  use super::*;

  // `n:_Integer|Infinity:1` is `Optional[Pattern[n, _Integer|Infinity], 1]`.
  #[test]
  fn named_alternatives_with_trailing_default() {
    clear_state();
    assert_eq!(
      interpret(
        "f[a_, n:_Integer|Infinity:1] := {a, n}; {f[1], f[1, 5], f[1, Infinity]}"
      )
      .unwrap(),
      "{{1, 1}, {1, 5}, {1, Infinity}}"
    );
  }

  #[test]
  fn negative_level_counts_empty_lists_at_depth_two() {
    clear_state();
    assert_eq!(interpret("Count[{{}, {1}, {}}, {}, {-2}]").unwrap(), "2");
    assert_eq!(interpret("Count[{{}, {1}, {}}, {}, {-1}]").unwrap(), "0");
  }

  #[test]
  fn replace_part_with_source_positions() {
    clear_state();
    assert_eq!(
      interpret(
        "ReplacePart[{a, b, c, d}, {{x, y}, {z}}, {{2}, {4}}, {{1}, {2}}]"
      )
      .unwrap(),
      "{a, {x, y}, c, {z}}"
    );
  }

  #[test]
  fn popup_menu_grid_cell_shows_chosen_item() {
    clear_state();
    let svg = interpret(
      "x = 3; ExportString[Grid[{{PopupMenu[Dynamic[x], {1, 3}, Appearance -> None]}}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains(">3</text>"), "{svg}");
    assert!(!svg.contains("PopupMenu"), "{svg}");
  }

  #[test]
  fn variable_holding_unicode_function_name_is_callable() {
    clear_state();
    assert_eq!(interpret("ρh[z_] := z^2; g = ρh; g[3]").unwrap(), "9");
    assert_eq!(
      interpret("fé[z_, w_] := z + w; Module[{ρ}, ρ = fé; ρ[5, 2]]").unwrap(),
      "7"
    );
  }
}

mod postfix_with_curried_call {
  use super::*;

  #[test]
  fn postfix_applies_a_curried_operator_form() {
    // `x // f[a][b]` is `f[a][b][x]`, not `f[a, b][x]`.
    clear_state();
    assert_eq!(interpret("5 // Curry[Plus][{3, 4}]").unwrap(), "{8, 9}");
    assert_eq!(interpret("3 // Curry[Rule][1]").unwrap(), "3 -> 1");
    assert_eq!(
      interpret("{1, 2} // Curry[Replace][{a_, b_} :> a]").unwrap(),
      "1"
    );
    assert_eq!(interpret("x // g[a][b]").unwrap(), "g[a][b][x]");
  }
}

mod literal_definition_value_is_evaluated {
  use super::*;

  #[test]
  fn sees_values_assigned_later() {
    assert_eq!(interpret("f[1] = g + 1; g = 5; f[1]").unwrap(), "6");
    assert_eq!(
      interpret(
        "y[1] = 1 - y[2] - y[3]; y[3] = xs/(2 - xs); \
         y[2] = (1 - xs)/(2 - xs); Together[y[1]]"
      )
      .unwrap(),
      "(-1 + xs)/(-2 + xs)"
    );
  }

  #[test]
  fn memoized_numbers_still_work() {
    assert_eq!(
      interpret("fib[0] = 0; fib[1] = 1; fib[n_] := fib[n] = fib[n - 1] + fib[n - 2]; fib[80]")
        .unwrap(),
      "23416728348467685"
    );
  }
}

mod large_list_arguments {
  use super::*;

  #[test]
  fn a_large_argument_is_shared_not_copied_into_the_caller() {
    // The argument is passed as a shared list; changing the copy inside the
    // function leaves the caller's list alone.
    assert_eq!(
      interpret(
        "l = Range[100]; f[x_] := Module[{y = x}, y[[1]] = 0; y]; \
         {f[l][[1]], l[[1]], Total[f[l]], Total[l]}"
      )
      .unwrap(),
      "{0, 1, 5049, 5050}"
    );
    assert_eq!(
      interpret("l = Range[100]; g[v_, i_] := v[[i]] + Length[v]; g[l, 7]")
        .unwrap(),
      "107"
    );
  }

  #[test]
  fn sub_value_rule_over_a_data_list() {
    assert_eq!(
      interpret(
        "lis = Range[50]; adj[l_][x_, y_] := Abs[l[[x]] - l[[y]]] == 1; \
         Length[Cases[Subsets[Range[50], {2}], {x_, y_} /; adj[lis][x, y]]]"
      )
      .unwrap(),
      "49"
    );
  }
}

// Functional-programming edge cases found by differential fuzzing.
mod functional_fuzz_edge_cases {
  use super::*;

  // A level specification for Reverse is a positive integer or a list of
  // them; every level listed is reversed.
  #[test]
  fn reverse_level_specifications() {
    assert_eq!(
      interpret(
        "{Reverse[{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}, {1, 3}], \
          Reverse[{1, 2}, {}], Reverse[{1, 2}, 3], Reverse[f[1, 2], 1]}"
      )
      .unwrap(),
      "{{{{6, 5}, {8, 7}}, {{2, 1}, {4, 3}}}, {1, 2}, {1, 2}, f[2, 1]}"
    );
    let r = woxi::interpret_with_stdout("Reverse[{1, 2, 3}, x]").unwrap();
    assert_eq!(r.result, "Reverse[{1, 2, 3}, x]");
    assert_eq!(
      r.warnings,
      vec![
        "Reverse::ilsmp: Single or list of positive machine-sized integers \
         expected at position 2 of Reverse[{1, 2, 3}, x]."
      ]
    );
    for code in [
      "Reverse[{1, 2}, 0]",
      "Reverse[{1, 2}, Infinity]",
      "Reverse[{1, 2}, 1.]",
    ] {
      assert_eq!(interpret(code).unwrap(), code, "{code}");
    }
  }

  // Operate[p, expr, 0] is the evaluated application p[expr].
  #[test]
  fn operate_at_level_zero_evaluates() {
    assert_eq!(
      interpret(
        "{Operate[Reverse, f[x, y], 0], Operate[First, {1, 2}, 0], \
          Operate[Sqrt, {1, 2}, 0], Operate[h[#] &, {1, 2}, 0]}"
      )
      .unwrap(),
      "{f[y, x], 1, {1, Sqrt[2]}, h[{1, 2}]}"
    );
  }

  // A numbered slot the arguments cannot fill stays, with Function::slotn.
  #[test]
  fn unfilled_slot_reports_slotn() {
    let r = woxi::interpret_with_stdout("(#1 + #2 &)[10]").unwrap();
    assert_eq!(r.result, "10 + #2");
    assert_eq!(
      r.warnings,
      vec![
        "Function::slotn: Slot number 2 in #1 + #2 &  cannot be filled from \
         (#1 + #2 & )[10]."
      ]
    );
    let r = woxi::interpret_with_stdout("(#3 + #1 &)[a, b]").unwrap();
    assert_eq!(r.result, "a + #3");
    assert_eq!(r.warnings.len(), 1);
    let r = woxi::interpret_with_stdout("(## + #2 &)[1]").unwrap();
    assert_eq!(r.result, "1 + #2");
    assert_eq!(r.warnings.len(), 1);
  }

  // Every unfillable slot occurrence gets its own message, in order —
  // repeats included — until General::stop cuts them off.
  #[test]
  fn every_unfilled_slot_reports_a_message() {
    let r = woxi::interpret_with_stdout("{#2, #1, #2} &[]").unwrap();
    assert_eq!(r.result, "{#2, #1, #2}");
    assert_eq!(
      r.warnings,
      vec![
        "Function::slotn: Slot number 2 in {#2, #1, #2} &  cannot be filled \
         from ({#2, #1, #2} & )[].",
        "Function::slotn: Slot number 1 in {#2, #1, #2} &  cannot be filled \
         from ({#2, #1, #2} & )[].",
        "Function::slotn: Slot number 2 in {#2, #1, #2} &  cannot be filled \
         from ({#2, #1, #2} & )[].",
        "General::stop: Further output of Function::slotn will be suppressed \
         during this calculation.",
      ]
    );
    let r = woxi::interpret_with_stdout("{#1, #2, #3, #4} &[]").unwrap();
    assert_eq!(r.warnings.len(), 4);
    assert!(
      r.warnings[3]
        .starts_with("General::stop: Further output of Function::slotn")
    );
  }

  // `##n` takes the arguments from the n-th on, so it needs at least n - 1
  // of them. With fewer it stays as written, with Function::slots.
  #[test]
  fn unfilled_slot_sequence_reports_slots() {
    assert_eq!(interpret("{##2} &[1]").unwrap(), "{}");
    assert_eq!(interpret("{##} &[]").unwrap(), "{}");
    assert_eq!(interpret("f[##3] &[1, 2, 3, 4]").unwrap(), "f[3, 4]");
    let r = woxi::interpret_with_stdout("{##3} &[1]").unwrap();
    assert_eq!(r.result, "{##3}");
    assert_eq!(
      r.warnings,
      vec![
        "Function::slots: SlotSequence[3] in {##3} &  cannot be filled from \
         ({##3} & )[1]."
      ]
    );
    let r = woxi::interpret_with_stdout("{#3, ##3, #2, ##4} &[]").unwrap();
    assert_eq!(r.result, "{#3, ##3, #2, ##4}");
    let heads: Vec<&str> = r
      .warnings
      .iter()
      .map(|w| w.split(':').next().unwrap())
      .collect();
    assert_eq!(heads, ["Function", "Function", "Function", "Function"]);
    assert!(r.warnings[1].starts_with("Function::slots: SlotSequence[3]"));
    assert!(r.warnings[3].starts_with("Function::slots: SlotSequence[4]"));
  }

  // Malformed level specifications are rejected by every traversal.
  #[test]
  fn malformed_level_specifications() {
    for (code, head) in [
      ("Map[f, {{1}}, x]", "Map"),
      ("Apply[f, {{1}}, x]", "Apply"),
      ("MapIndexed[f, {{1}}, x]", "MapIndexed"),
      ("Map[f, {{1}}, {1, 2, 3}]", "Map"),
      ("Scan[f, {{1}}, x]", "Scan"),
      ("Replace[{1}, 1 -> 2, x]", "Replace"),
    ] {
      let r = woxi::interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, code, "{code}");
      assert_eq!(r.warnings.len(), 1, "{code}: {:?}", r.warnings);
      assert!(
        r.warnings[0]
          .starts_with(&format!("{head}::level: Level specification ")),
        "{code}: {:?}",
        r.warnings
      );
    }
    let r = woxi::interpret_with_stdout("Total[-2, 3/4]").unwrap();
    assert_eq!(r.result, "Total[-2, 3/4]");
    assert_eq!(
      r.warnings,
      vec![
        "                                  3\n\
         Total::level: Level specification - is not of the form n, {n} or {m, n}.\n\
         \x20                                 4"
      ]
    );
    // Options in the level slot are not level specifications.
    assert_eq!(
      interpret(
        "{Replace[{1}, 1 -> 2, Heads -> True], Replace[f[1], f -> g, Heads -> True], \
          Replace[f[1], f -> g, {1}, Heads -> True]}"
      )
      .unwrap(),
      "{{1}, f[1], g[1]}"
    );
  }

  // SubsetMap takes its positions with Part, whose messages report what is
  // missing; the call then stays unevaluated.
  #[test]
  fn subset_map_out_of_range_positions() {
    let r =
      woxi::interpret_with_stdout("SubsetMap[Reverse, {}, 1 ;; 2]").unwrap();
    assert_eq!(r.result, "SubsetMap[Reverse, {}, Span[1, 2]]");
    assert_eq!(
      r.warnings,
      vec!["Part::take: Cannot take positions 1 through 2 in {}."]
    );
    let r =
      woxi::interpret_with_stdout("SubsetMap[Reverse, {y}, {1, 3}]").unwrap();
    assert_eq!(r.result, "SubsetMap[Reverse, {y}, {1, 3}]");
    assert_eq!(
      r.warnings,
      vec!["Part::partw: Part {1, 3} of {y} does not exist."]
    );
    assert_eq!(
      interpret("SubsetMap[Reverse, {a, b, c}, {1, 3}]").unwrap(),
      "{c, b, a}"
    );
  }

  // An object with fewer list levels than MapThread threads over is
  // reported with how many it has.
  #[test]
  fn map_thread_reports_missing_dimensions() {
    let r = woxi::interpret_with_stdout(
      "MapThread[Sqrt, {{{-3, 1}, {1, 1}}, {{3}, {-2}}}, 3]",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "MapThread[Sqrt, {{{-3, 1}, {1, 1}}, {{3}, {-2}}}, 3]"
    );
    assert_eq!(
      r.warnings,
      vec![
        "MapThread::mptd: Object {{-3, 1}, {1, 1}} at position {2, 1} in \
         MapThread[Sqrt, {{{-3, 1}, {1, 1}}, {{3}, {-2}}}, 3] has only 2 of \
         required 3 dimensions."
      ]
    );
  }

  // Thread::tdlen lays the expression out like other messages.
  #[test]
  fn tdlen_message_layout() {
    let r = woxi::interpret_with_stdout("{{}} + {\"s\", 0, 3/4}").unwrap();
    assert_eq!(
      r.warnings,
      vec![
        "                                                          3\n\
         Thread::tdlen: Objects of unequal length in {{}} + {s, 0, -} cannot be combined.\n\
         \x20                                                         4"
      ]
    );
  }

  // `{}` in the level slot is an empty option list (Level excepted).
  #[test]
  fn empty_option_list_in_the_level_slot() {
    assert_eq!(
      interpret(
        "{Map[f, {1}, {}], Total[{1, 2}, {}], Apply[f, {{1}}, {}], Cases[{1}, _, {}]}"
      )
      .unwrap(),
      "{{f[1]}, 3, f[{1}], {1}}"
    );
    let r = woxi::interpret_with_stdout("Level[{1}, {}]").unwrap();
    assert_eq!(r.result, "Level[{1}, {}]");
    assert_eq!(r.warnings.len(), 1);
  }

  // A list holding a non-real number among other elements fails Max on its
  // own and is reported whole; other lists dissolve into their elements.
  #[test]
  fn max_of_lists_with_non_real_numbers() {
    let r = woxi::interpret_with_stdout("Max[{I, 3}, {1}]").unwrap();
    assert_eq!(r.result, "Max[{1}, {I, 3}]");
    assert_eq!(
      r.warnings,
      vec!["Max::nord: Invalid comparison with {I, 3} attempted."]
    );
    assert_eq!(interpret("Quiet[Max[{f[x]}, I]]").unwrap(), "Max[I, f[x]]");
    assert_eq!(interpret("Quiet[Max[{I}, {2}]]").unwrap(), "Max[I, 2]");
  }

  // The contracted dimensions are the last of the first argument and the
  // first of the second.
  #[test]
  fn inner_incommensurate_dimensions() {
    let r = woxi::interpret_with_stdout(
      "Inner[Times, {{-1, 4, 1}, {-2, 1, 2}}, {{1, 3}, {-2, 0}}, Plus]",
    )
    .unwrap();
    assert_eq!(
      r.warnings,
      vec![
        "Inner::incom: Length 3 of dimension 2 in {{-1, 4, 1}, {-2, 1, 2}} is \
         incommensurate with length 2 of dimension 1 in {{1, 3}, {-2, 0}}."
      ]
    );
  }

  // Operate reaches a list's head, List.
  #[test]
  fn operate_on_a_list_head() {
    assert_eq!(
      interpret("{Operate[#^2 &, {1, 2}, 1], Operate[p, {1, 2}]}").unwrap(),
      "{(List^2)[1, 2], p[List][1, 2]}"
    );
  }
}

/// A pure function's body is written in InputForm like any other
/// sub-expression: the display wrappers it applies (`Style`, `Row`, …) stay
/// in the text, so the rendered function reads back as the same function.
mod pure_function_input_form {
  use super::*;

  /// `Style[…]` is only unwrapped by OutputForm; a function that applies it
  /// keeps it, or a round trip through InputForm would silently drop every
  /// style the function sets.
  #[test]
  fn keeps_style_in_the_body() {
    assert_eq!(
      interpret("ToString[Hold[Style[x, 16] &], InputForm]").unwrap(),
      "Hold[Style[x, 16] & ]"
    );
    assert_eq!(
      interpret("ToString[Hold[Text[Style[#, 16]] &], InputForm]").unwrap(),
      "Hold[Text[Style[#1, 16]] & ]"
    );
    assert_eq!(
      interpret("ToString[Hold[{Style[x, Red], Style[y, Bold]} &], InputForm]")
        .unwrap(),
      "Hold[{Style[x, Red], Style[y, Bold]} & ]"
    );
  }

  /// The other display wrappers OutputForm collapses — `Row` concatenates
  /// its items there — likewise survive the body of a pure function.
  #[test]
  fn keeps_layout_wrappers_in_the_body() {
    assert_eq!(
      interpret(r#"ToString[Hold[Row[{"a = ", #}] &], InputForm]"#).unwrap(),
      r#"Hold[Row[{"a = ", #1}] & ]"#
    );
    assert_eq!(
      interpret("ToString[Hold[Column[{#, #2}] &], InputForm]").unwrap(),
      "Hold[Column[{#1, #2}] & ]"
    );
  }

  /// A body binding looser than `&` is still parenthesized on this path, so
  /// the text re-parses as the same function rather than as a `;` sequence.
  #[test]
  fn parenthesizes_a_loose_body() {
    assert_eq!(
      interpret("ToString[Hold[(a = Style[x, 16]; #) &], InputForm]").unwrap(),
      "Hold[(a = Style[x, 16]; #1) & ]"
    );
    assert_eq!(
      interpret("ToString[Hold[(Style[#, 16] &) &], InputForm]").unwrap(),
      "Hold[(Style[#1, 16] & ) & ]"
    );
  }

  /// Rendering a function is a display, not an evaluation: the body is not
  /// computed, and applying the function still yields the styled result.
  #[test]
  fn renders_without_evaluating_the_body() {
    assert_eq!(
      interpret("ToString[Hold[1 + 1 &], InputForm]").unwrap(),
      "Hold[1 + 1 & ]"
    );
    assert_eq!(
      interpret("FullForm[(Style[#, 16] &)[x]]").unwrap(),
      "FullForm[Style[x, 16]]"
    );
  }
}

// An operator form takes exactly one subject. Zero or several subjects are
// an argx error that leaves the call unevaluated — `Map[f][1, 2]` used to
// flatten into `Map[f, 1, 2]` and return 1 (wolframscript-verified).
mod operator_form_subject_count {
  use super::*;

  #[test]
  fn zero_or_two_subjects_are_argx() {
    for (code, message) in [
      (
        "Map[f][]",
        "Map::argx: Map[f] called with 0 arguments; 1 argument is expected.",
      ),
      (
        "Map[f][1, 2]",
        "Map::argx: Map[f] called with 2 arguments; 1 argument is expected.",
      ),
      (
        "Apply[f][]",
        "Apply::argx: Apply[f] called with 0 arguments; 1 argument is expected.",
      ),
      (
        "Select[p][a, b]",
        "Select::argx: Select[p] called with 2 arguments; 1 argument is expected.",
      ),
      (
        "Cases[p][]",
        "Cases::argx: Cases[p] called with 0 arguments; 1 argument is expected.",
      ),
      (
        "KeyValueMap[f][]",
        "KeyValueMap::argx: KeyValueMap[f] called with 0 arguments; 1 argument is expected.",
      ),
    ] {
      clear_state();
      let r = interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, code, "{code}");
      assert_eq!(r.warnings, vec![message.to_string()], "{code}");
    }
  }

  #[test]
  fn one_subject_still_applies() {
    assert_eq!(interpret("Map[f][{1, 2}]").unwrap(), "{f[1], f[2]}");
    assert_eq!(interpret("Select[EvenQ][{1, 2, 4}]").unwrap(), "{2, 4}");
  }

  // `a'[]` applies a derivative to no arguments; it used to index past
  // the empty argument list and panic (found by the interpret fuzzer).
  #[test]
  fn derivative_applied_to_nothing() {
    assert_eq!(interpret("a'[]").unwrap(), "Derivative[1][a][]");
    assert_eq!(interpret("D[a'[], x]").unwrap(), "0");
  }
}

mod slots_in_shared_lists {
  use super::*;

  /// A long list in a function's body (shared once stored in a symbol)
  /// still has its slots filled at every call; one without slots is kept
  /// as it is.
  #[test]
  fn slots_inside_a_long_stored_list_are_filled() {
    assert_eq!(
      interpret(
        "body = Append[Range[20], Slot[1]]; g = Function[Evaluate[body]]; \
         {Last[g[x]], Last[g[y]], Length[g[z]]}"
      )
      .unwrap(),
      "{x, y, 21}"
    );
    assert_eq!(
      interpret(
        "data = f[Range[20], {a -> Range[30]}]; h = Function[{Evaluate[data], #}]; \
         {h[1] === {data, 1}, h[2][[2]]}"
      )
      .unwrap(),
      "{True, 2}"
    );
  }
}

mod pure_function_unevaluated_argument {
  use super::*;

  #[test]
  fn slot_binds_the_unwrapped_argument() {
    clear_state();
    assert_eq!(
      interpret("(Hold[#] &)[Unevaluated[1 + 1]]").unwrap(),
      "Hold[1 + 1]"
    );
    assert_eq!(
      interpret("Function[x, Hold[x]][Unevaluated[1 + 1]]").unwrap(),
      "Hold[1 + 1]"
    );
  }

  #[test]
  fn only_one_layer_comes_off() {
    clear_state();
    assert_eq!(
      interpret("Map[Hold[#] &, {Unevaluated[Unevaluated[1 + 1]]}]").unwrap(),
      "{Hold[Unevaluated[1 + 1]]}"
    );
    // The common idiom for printing held expressions without evaluating them
    assert_eq!(
      interpret(
        "Map[ToString[#, InputForm] &, \
         Apply[List, Map[Unevaluated, Map[Unevaluated, Hold[1 + 1, a == a]]]]]"
      )
      .unwrap(),
      "{1 + 1, a == a}"
    );
  }
}
