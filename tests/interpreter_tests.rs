// Each test file wraps its tests in a module named after the file, which
// keeps `cargo nextest run <name>` filters matching the file they live in.
//
// The modules in `tests/interpreter_tests/` are spread over several test
// binaries — this one (graphics, images, sound and styling, which own the
// insta snapshots named `interpreter_tests__…`) plus the
// `interpreter_tests_*.rs` siblings. Every edit to the woxi library forces
// each binary that links it to be recompiled, and rustc compiles one crate
// mostly on a single core: as one ~300k-line binary this was the largest
// serial step of every incremental `make test`. Split, cargo builds the
// parts in parallel. All binaries nest their modules under
// `mod interpreter_tests`, so test paths stay `interpreter_tests::<file>::…`.
// Add a new module file to whichever binary fits it best, keeping them
// roughly balanced in size.
#![allow(clippy::module_inception)]

use woxi::{
  clear_state, interpret, interpret_with_stdout, split_into_statements,
};

mod interpreter_tests {
  use super::*;

  #[test]
  fn test_split_single_expression() {
    assert_eq!(split_into_statements("1 + 2"), vec!["1 + 2"]);
  }

  #[test]
  fn test_split_multiple_lines() {
    assert_eq!(
      split_into_statements(
        "Graphics[Circle[]]\n1 + 3\nGraphics[Rectangle[]]\n5 * 8"
      ),
      vec![
        "Graphics[Circle[]]",
        "1 + 3",
        "Graphics[Rectangle[]]",
        "5 * 8"
      ]
    );
  }

  #[test]
  fn test_split_preserves_multiline_brackets() {
    assert_eq!(
      split_into_statements("Module[{a = 1},\n  a + 2\n]\n3 + 4"),
      vec!["Module[{a = 1},\n  a + 2\n]", "3 + 4"]
    );
  }

  #[test]
  fn test_split_preserves_set_delayed_continuation() {
    assert_eq!(
      split_into_statements("f[x_] :=\n  x^2\nf[3]"),
      vec!["f[x_] :=\n  x^2", "f[3]"]
    );
  }

  #[test]
  fn test_split_preserves_prefix_not_continuation() {
    // `lychrelQ[n_] := !\n  palindromeQ[n]` — the `!` at end of line is
    // a prefix Not awaiting its operand on the next line, not a postfix
    // Factorial. Detected by the prev_code_char being an operator (`=`).
    assert_eq!(
      split_into_statements("f[n_] := !\n  g[n]\nf[5]"),
      vec!["f[n_] := !\n  g[n]", "f[5]"]
    );
  }

  #[test]
  fn test_split_preserves_replace_all_continuation() {
    // A line ending in `/.` or `//.` leaves the replacement rules for the
    // next line, so the two lines are one statement.
    assert_eq!(
      split_into_statements("{{1, 2}, {3, 4}} /.\n{a_, b_} :> a\nf[3]"),
      vec!["{{1, 2}, {3, 4}} /.\n{a_, b_} :> a", "f[3]"]
    );
    assert_eq!(
      split_into_statements("x //.\n  x -> 1\ny"),
      vec!["x //.\n  x -> 1", "y"]
    );
  }

  #[test]
  fn test_split_preserves_greater_continuation() {
    // A trailing `>` (Greater, `<>`, `->`, `:>`, `>>`) continues the
    // expression, but the `|>` closing an association ends it.
    assert_eq!(
      split_into_statements("a >\n  b\nc <>\n  d\n<|1 -> 2|>\ne"),
      vec!["a >\n  b", "c <>\n  d", "<|1 -> 2|>", "e"]
    );
  }

  #[test]
  fn test_replace_all_continued_on_next_line() {
    clear_state();
    assert_eq!(
      interpret("{{1, 2}, {3, 4}} /.\n{a_, b_} :> a").unwrap(),
      "{1, 2}"
    );
    // Each statement of a cell evaluated the way a notebook evaluates it.
    let outputs: Vec<String> = split_into_statements(
      "{{5, 2, 3}, {6, 1, 4}} /.\n{a_Integer, b_, c_} :> (v[a] = b + c);\n{v[5], v[6]}",
    )
    .iter()
    .map(|stmt| interpret(stmt).unwrap())
    .collect();
    assert_eq!(outputs.last().unwrap(), "{5, 5}");
  }

  #[test]
  fn test_split_semicolon_lines() {
    assert_eq!(
      split_into_statements("a = 5;\nb = 10;\na + b"),
      vec!["a = 5;", "b = 10;", "a + b"]
    );
  }

  #[test]
  fn test_split_blank_lines() {
    assert_eq!(
      split_into_statements("1 + 2\n\n3 + 4"),
      vec!["1 + 2", "3 + 4"]
    );
  }

  #[test]
  fn test_split_trailing_comment_only() {
    // A trailing comment-only line should not produce a separate statement
    assert_eq!(
      split_into_statements("Sin[123]\n(* comment *)"),
      vec!["Sin[123]"]
    );
  }

  #[test]
  fn test_split_leading_comment_only() {
    // A leading comment-only line should be merged with the next code line
    assert_eq!(
      split_into_statements("(* comment *)\nSin[123]"),
      vec!["(* comment *)\nSin[123]"]
    );
  }

  #[test]
  fn test_split_comment_between_expressions() {
    // A comment between two expressions should not produce an extra statement
    assert_eq!(
      split_into_statements("1 + 1\n(* comment *)\n2 + 2"),
      vec!["1 + 1", "(* comment *)\n2 + 2"]
    );
  }

  #[test]
  fn test_split_multiple_comments_only() {
    // Multiple comment-only lines should not produce statements
    assert_eq!(split_into_statements("(* c1 *)\n(* c2 *)"), vec![""]);
  }

  #[test]
  fn test_split_preserves_multiline_association() {
    assert_eq!(
      split_into_statements(
        "a = <|\n  \"x\" -> 1,\n  \"y\" -> 2\n|>\nPrint[a]"
      ),
      vec!["a = <|\n  \"x\" -> 1,\n  \"y\" -> 2\n|>", "Print[a]"]
    );
  }

  #[test]
  fn test_split_preserves_nested_multiline_association() {
    assert_eq!(
      split_into_statements("a = <|\"x\" -> <|\n  \"n\" -> 42\n|>|>\nPrint[a]"),
      vec!["a = <|\"x\" -> <|\n  \"n\" -> 42\n|>|>", "Print[a]"]
    );
  }

  #[test]
  fn test_split_backslash_line_continuation() {
    assert_eq!(
      split_into_statements(
        "ImaginaryQ[u_] :=\\\n  Head[u]===Complex && Re[u]===0\nImaginaryQ[3 I]"
      ),
      vec![
        "ImaginaryQ[u_] :=  Head[u]===Complex && Re[u]===0",
        "ImaginaryQ[3 I]"
      ]
    );
  }

  #[test]
  fn test_split_backslash_continuation_multi() {
    assert_eq!(split_into_statements("1 +\\\n2 +\\\n3"), vec!["1 +2 +3"]);
  }

  #[test]
  fn test_split_backslash_line_continuation_crlf() {
    // Line continuation should work with CRLF line endings (issue #70)
    assert_eq!(
      split_into_statements(
        "ImaginaryQ[u_] :=\\\r\n  Head[u]===Complex && Re[u]===0\r\nImaginaryQ[3 I]"
      ),
      vec![
        "ImaginaryQ[u_] :=  Head[u]===Complex && Re[u]===0",
        "ImaginaryQ[3 I]"
      ]
    );
  }

  #[test]
  fn test_split_backslash_continuation_multi_crlf() {
    // Multiple line continuations with CRLF (issue #70)
    assert_eq!(
      split_into_statements("1 +\\\r\n2 +\\\r\n3"),
      vec!["1 +2 +3"]
    );
  }

  #[test]
  fn test_interpret_line_continuation_crlf() {
    // Full interpret path with CRLF line endings (issue #70)
    assert_eq!(interpret("f[x_] :=\\\r\n  x + 1\r\nf[5]").unwrap(), "6");
  }

  #[test]
  fn test_guarded_rule_ordering_partitionsp() {
    // Issue #118: a `/;`-guarded rule must be tried before an unguarded but
    // otherwise-more-specific rule (`f[n_Integer, _] /; n<0` before
    // `f[n_Integer, r_Integer]`). Without this, the recursion never hits the
    // n<0 base case and either overflows or stays symbolic.
    clear_state();
    let program = "Unprotect[PartitionsP]\n\
      PartitionsP[n_Integer, _] := 0 /; (n<0)\n\
      PartitionsP[0, 0] := 1\n\
      PartitionsP[_, 0] := 0\n\
      PartitionsP[_, r_Integer] := 0 /; (r<0)\n\
      PartitionsP[n_Integer, 1] := 1 /; (n>0)\n\
      PartitionsP[n_Integer, 2] := Floor[n/2] /; (n>0)\n\
      PartitionsP[n_Integer, r_Integer] := PartitionsP[n-r] /; (r >= n/2)\n\
      PartitionsP[n_Integer, r_Integer] := \
        PartitionsP[n, r] = PartitionsP[n-1, r-1] + PartitionsP[n-r, r]\n\
      Table[PartitionsP[10, r], {r, 0, 10}]";
    assert_eq!(
      interpret(program).unwrap(),
      "{0, 1, 5, 8, 9, 7, 5, 3, 2, 1, 1}"
    );
    clear_state();
  }

  #[test]
  fn test_guarded_rule_downvalue_order() {
    // The guarded rule keeps its definition-order position ahead of a later
    // unguarded, otherwise-more-specific rule (issue #118).
    clear_state();
    interpret("Unprotect[gg]").unwrap();
    interpret("gg[n_Integer, _] := aa /; (n < 0)").unwrap();
    interpret("gg[n_Integer, r_Integer] := bb").unwrap();
    assert_eq!(
      interpret("DownValues[gg]").unwrap(),
      "{HoldPattern[gg[n_Integer, _]] :> aa /; n < 0, \
       HoldPattern[gg[n_Integer, r_Integer]] :> bb}"
    );
    clear_state();
  }

  #[test]
  fn test_same_pattern_guarded_rule_not_overwritten() {
    // Issue #119: redefining an unconditional rule with the SAME base pattern
    // must NOT delete a previously-defined guarded rule. In Wolfram both are
    // distinct DownValues, the guard rule keeps its (earlier) position, so a
    // canonicalizing rule `f[a_,b_] := f[b,a] /; a>b` still fires before the
    // later general `f[a_,b_] := …`.
    clear_state();
    interpret("PP[n1_Integer, n2_Integer] := PP[n2, n1] /; (n1 > n2)").unwrap();
    interpret("PP[n1_Integer, n2_Integer] := gen[n1, n2]").unwrap();
    assert_eq!(
      interpret("DownValues[PP]").unwrap(),
      "{HoldPattern[PP[n1_Integer, n2_Integer]] :> PP[n2, n1] /; n1 > n2, \
       HoldPattern[PP[n1_Integer, n2_Integer]] :> gen[n1, n2]}"
    );
    // The canonicalizing rule fires first for a descending pair.
    assert_eq!(interpret("PP[2, 5]").unwrap(), "gen[2, 5]");
    assert_eq!(interpret("PP[5, 2]").unwrap(), "gen[2, 5]");
    clear_state();
  }

  #[test]
  fn test_bipartite_partitions_canonicalizing_rule() {
    // Issue #119: full bipartite-partition recursion relying on the
    // canonicalizing rule to avoid `PP[n, 0]` divide-by-zero (the
    // `PP[n1_Integer, 0]` base case is intentionally omitted). Matches
    // wolframscript's `{2, 4, 7}`.
    clear_state();
    let program = "PP[n1_Integer, n2_Integer] := PP[n2, n1] /; (n1 > n2)\n\
      PP[n1_Integer, _] := 0 /; (n1<0)\n\
      PP[0, n2_Integer] := PartitionsP[n2]\n\
      PP[n1_Integer, n2_Integer] := PP[n1, n2] = \
        Sum[k PP[n1 - r j, n2 - r k], {j, 0, n1}, {k, n2}, {r, n2/k}]/n2\n\
      { PP[1,1], PP[1,2], PP[1,3] }";
    assert_eq!(interpret(program).unwrap(), "{2, 4, 7}");
    clear_state();
  }

  #[test]
  fn test_guarded_rule_three_arg_incomparable_order() {
    // Issue #121: a `/;`-guarded rule and a structurally-more-specific
    // unguarded rule are INCOMPARABLE and must fire in definition order, even
    // when the unguarded rule has more head constraints. The guard rule was
    // entered first, so it must win for the overlapping `(-1, 3, 2)` case.
    clear_state();
    interpret("g3[a_Integer, _, _] := neg /; (a < 0)").unwrap();
    interpret("g3[a_Integer, b_Integer, c_Integer] := three").unwrap();
    assert_eq!(interpret("g3[-1, 3, 2]").unwrap(), "neg");
    assert_eq!(interpret("g3[1, 3, 2]").unwrap(), "three");
    // Reversed definition order: the unguarded rule is entered first and wins,
    // since the two rules are incomparable (entry order is preserved).
    clear_state();
    interpret("h3[a_Integer, b_Integer, c_Integer] := three").unwrap();
    interpret("h3[a_Integer, _, _] := neg /; (a < 0)").unwrap();
    assert_eq!(interpret("h3[-1, 3, 2]").unwrap(), "three");
    assert_eq!(interpret("h3[1, 3, 2]").unwrap(), "three");
    clear_state();
  }

  #[test]
  fn test_nested_pattern_more_specific_than_blank_either_order() {
    // A nested structural pattern (`f[g[x_]]`) is more specific than a bare
    // blank (`f[x_]`) and must fire first regardless of definition order. The
    // partial-order insertion falls back to the specificity score for
    // structural patterns, so this keeps working in both orders.
    clear_state();
    interpret("f7[g[x_]] := ng[x]").unwrap();
    interpret("f7[x_] := gen[x]").unwrap();
    assert_eq!(interpret("f7[g[5]]").unwrap(), "ng[5]");
    assert_eq!(interpret("f7[5]").unwrap(), "gen[5]");
    clear_state();
    // Reversed: the general rule is entered first, but the structural pattern
    // still wins for `f8[g[5]]`.
    interpret("f8[x_] := gen[x]").unwrap();
    interpret("f8[g[x_]] := ng[x]").unwrap();
    assert_eq!(interpret("f8[g[5]]").unwrap(), "ng[5]");
    assert_eq!(interpret("f8[5]").unwrap(), "gen[5]");
    clear_state();
  }

  #[test]
  fn test_exact_arity_more_specific_than_optional_arg() {
    // `f[x_]` (exact arity 1) is more specific than `f[x_, y_:0]` (which can
    // default `y`), so a single-arg call fires `f[x_]` regardless of definition
    // order; a two-arg call still falls to the optional rule. Matches WL.
    clear_state();
    interpret("f1[x_, y_:0] := opt[x, y]").unwrap();
    interpret("f1[x_] := one[x]").unwrap();
    assert_eq!(interpret("f1[5]").unwrap(), "one[5]");
    assert_eq!(interpret("f1[5, 6]").unwrap(), "opt[5, 6]");
    clear_state();
    // Reversed definition order yields the same dispatch.
    interpret("f2[x_] := one[x]").unwrap();
    interpret("f2[x_, y_:0] := opt[x, y]").unwrap();
    assert_eq!(interpret("f2[5]").unwrap(), "one[5]");
    assert_eq!(interpret("f2[5, 6]").unwrap(), "opt[5, 6]");
    clear_state();
  }

  #[test]
  fn test_optional_arg_overload_kept_distinct() {
    // `f[x_, y_]` and `f[x_, y_:0]` are distinct DownValues — defining the
    // optional-arg rule must NOT delete the exact-arity rule. For a two-arg call
    // the exact rule wins; for a one-arg call only the optional rule applies.
    clear_state();
    interpret("q1[x_, y_] := req2[x, y]").unwrap();
    interpret("q1[x_, y_:0] := opt[x, y]").unwrap();
    assert_eq!(interpret("q1[5]").unwrap(), "opt[5, 0]");
    assert_eq!(interpret("q1[5, 6]").unwrap(), "req2[5, 6]");
    clear_state();
    // Redefining the SAME optional-arg pattern still replaces it.
    interpret("q4[x_, y_:0] := a[x, y]").unwrap();
    interpret("q4[x_, y_:0] := b[x, y]").unwrap();
    assert_eq!(interpret("q4[3]").unwrap(), "b[3, 0]");
    assert_eq!(interpret("q4[3, 4]").unwrap(), "b[3, 4]");
    clear_state();
  }

  #[test]
  fn test_nested_pattern_inner_head_specificity() {
    // Among nested structural patterns, a tighter inner pattern wins: `g[x_Integer]`
    // is more specific than `g[x_]` and fires for an integer argument, while a
    // non-integer falls to the looser rule. Matches wolframscript.
    clear_state();
    interpret("f12[g[x_]] := a[x]").unwrap();
    interpret("f12[g[x_Integer]] := b[x]").unwrap();
    assert_eq!(interpret("f12[g[5]]").unwrap(), "b[5]");
    assert_eq!(interpret("f12[g[1.5]]").unwrap(), "a[1.5]");
    clear_state();
  }

  #[test]
  fn test_bipartite_partitions_three_arg_recursion() {
    // Issue #121: the three-index bipartite-partition recursion relies on the
    // `BiPartitionsP[n1_Integer, _, _] := 0 /; n1<0` guard firing before the
    // unguarded memoizing rule. A wrong order made `BiPartitionsP[-1, 3, 2]`
    // evaluate to 1, inflating the total. Matches wolframscript exactly.
    clear_state();
    let program = "Unprotect[PartitionsP]\n\
      PartitionsP[n_Integer, _] := 0 /; (n < 0)\n\
      PartitionsP[0, 0] := 1\n\
      PartitionsP[_, 0] := 0\n\
      PartitionsP[_, r_Integer] := 0 /; (r < 0)\n\
      PartitionsP[n_Integer, 1] := 1 /; (n > 0)\n\
      PartitionsP[n_Integer, 2] := Floor[n/2] /; (n > 0)\n\
      PartitionsP[n_Integer, r_Integer] := PartitionsP[n-r] /; (r >= n/2)\n\
      PartitionsP[n_Integer, r_Integer] := \
        PartitionsP[n, r] = PartitionsP[n-1, r-1] + PartitionsP[n-r, r]\n\
      BiPartitionsP[n1_Integer, n2_Integer, r_Integer] := \
        BiPartitionsP[n2, n1, r] /; (n1 > n2)\n\
      BiPartitionsP[n1_Integer, _, _] := 0 /; (n1 < 0)\n\
      BiPartitionsP[0, n2_Integer, r_Integer] := PartitionsP[n2, r]\n\
      BiPartitionsP[0, 0, 0] := 1\n\
      BiPartitionsP[_, _, 0] := 0\n\
      BiPartitionsP[0, 0, _] := 0\n\
      BiPartitionsP[_, _, 1] := 1\n\
      BiPartitionsP[n1_Integer, n2_Integer, r_Integer] := \
        0 /; ((r < 0) || (r > n1+n2))\n\
      BiPartitionsP[n1_Integer, n2_Integer, r_Integer] := \
        BiPartitionsP[n1, n2, r] = BiPartitionsP[n1-1, n2, r-1] + \
        BiPartitionsP[n1-r, n2, r] + \
        Sum[BiPartitionsP[n1-i, n2-j, i] PartitionsP[j, r-i], \
          {i, Min[r-1, n1]}, {j, r-i, Min[n2, n1+n2-2i]}]\n\
      { BiPartitionsP[-1, 3, 2], \
        Table[BiPartitionsP[2, 3, r], {r, 0, 5}], \
        Sum[BiPartitionsP[2, 3, r], {r, 0, 5}] }";
    assert_eq!(interpret(program).unwrap(), "{0, {0, 1, 5, 6, 3, 1}, 16}");
    clear_state();
  }

  #[test]
  fn test_list_pattern_literal_element() {
    // Issue #119: a literal element inside a list pattern must be matched
    // exactly — `f[{0, n2_}]` must NOT match `f[{1, 5}]`.
    clear_state();
    interpret("f[{0, n2_Integer}] := matched0[n2]").unwrap();
    interpret("f[{n1_Integer, n2_Integer}] := general[n1, n2]").unwrap();
    assert_eq!(interpret("f[{0, 5}]").unwrap(), "matched0[5]");
    assert_eq!(interpret("f[{1, 5}]").unwrap(), "general[1, 5]");
    assert_eq!(interpret("f[{3, 5}]").unwrap(), "general[3, 5]");
    clear_state();
  }

  #[test]
  fn test_bare_symbol_pattern_arg_matches_its_current_value() {
    // A bare symbol with no `_` in a pattern-argument slot is not a pattern
    // variable — WL requires an explicit `_` to introduce one — so it is
    // evaluated to its current value and matched literally, the same as a
    // numeric literal written directly. This is the idiom demonstrations
    // commonly use inside a `Module`: `n = 5; f[x_, n] := ...` only matches
    // when the second argument is `5`. Before the fix, the bare symbol
    // became an unconstrained second wildcard, indistinguishable in
    // specificity from a fully generic `f[x_, y_]` overload, so calls meant
    // for the literal-argument rule fell through to the generic one instead
    // (concretely, `Null` from an `If[cond, then]` with no `else` whose
    // `cond` referenced the never-bound outer symbol).
    clear_state();
    interpret("n = 5;").unwrap();
    interpret("f[x_, n] := matchedLiteral[x]").unwrap();
    interpret("f[x_, y_] := general[x, y]").unwrap();
    assert_eq!(interpret("f[1, 5]").unwrap(), "matchedLiteral[1]");
    assert_eq!(interpret("f[1, 6]").unwrap(), "general[1, 6]");
    clear_state();
  }

  #[test]
  fn test_bare_symbol_pattern_arg_both_positions() {
    // Same idiom with the literal-valued symbol in the first slot instead,
    // and a second overload using the symbol in the last slot — mirroring
    // the `d[j_, Np]` / `d[Np, j_]` pair from the Frank-Kamenetskii
    // Demonstration's collocation-matrix construction.
    clear_state();
    interpret("np = 3;").unwrap();
    interpret("d[np, j_] := fromNp[j]").unwrap();
    interpret("d[j_, np] := toNp[j]").unwrap();
    interpret("d[j_, k_] := generic[j, k]").unwrap();
    assert_eq!(interpret("d[3, 7]").unwrap(), "fromNp[7]");
    assert_eq!(interpret("d[7, 3]").unwrap(), "toNp[7]");
    assert_eq!(interpret("d[2, 7]").unwrap(), "generic[2, 7]");
    clear_state();
  }

  #[test]
  fn test_list_pattern_head_constraint() {
    // Issue #119: per-element head constraints inside a list pattern must be
    // enforced — `g[{n1_Integer, n2_Integer}]` must NOT match a non-integer
    // element.
    clear_state();
    interpret("g[{n1_Integer, n2_Integer}] := bothInt[n1, n2]").unwrap();
    assert_eq!(interpret("g[{1, 2}]").unwrap(), "bothInt[1, 2]");
    assert_eq!(interpret("g[{1, \"x\"}]").unwrap(), "g[{1, x}]");
    assert_eq!(interpret("g[{1.5, 2}]").unwrap(), "g[{1.5, 2}]");
    clear_state();
  }

  #[test]
  fn test_list_pattern_literal_more_specific_than_blank() {
    // Issue #119: a list rule with a literal element (`{1, x_}`) must take
    // priority over an all-blank list rule (`{n_, x_}`) regardless of which
    // is defined first — matching Wolfram's specificity ordering.
    clear_state();
    interpret("s[{n_, x_}] := other[n, x]").unwrap();
    interpret("s[{1, x_}] := one[x]").unwrap();
    assert_eq!(interpret("s[{1, 9}]").unwrap(), "one[9]");
    assert_eq!(interpret("s[{2, 9}]").unwrap(), "other[2, 9]");
    clear_state();
  }

  #[test]
  fn test_list_pattern_head_more_specific_than_blank() {
    // Issue #119: a head-constrained list element (`{n_Integer, x_}`) is more
    // specific than a bare blank element (`{n_, x_}`), independent of order.
    clear_state();
    interpret("g[{n_, x_}] := gen[n, x]").unwrap();
    interpret("g[{n_Integer, x_}] := hd[n, x]").unwrap();
    assert_eq!(interpret("g[{1, 9}]").unwrap(), "hd[1, 9]");
    assert_eq!(interpret("g[{1.5, 9}]").unwrap(), "gen[1.5, 9]");
    clear_state();
  }

  #[test]
  fn test_nested_list_pattern_binding() {
    // Issue #119 follow-up: nested list patterns bind their inner elements, so
    // `p[{{a_, b_}, c_}]` binds a, b, c — matching wolframscript.
    clear_state();
    interpret("p[{{a_, b_}, c_}] := f[a, b, c]").unwrap();
    assert_eq!(interpret("p[{{1, 2}, 3}]").unwrap(), "f[1, 2, 3]");
    // Wrong shape must not match.
    assert_eq!(interpret("p[{1, 2, 3}]").unwrap(), "p[{1, 2, 3}]");
    clear_state();
    interpret("q[{{a_, b_}, {c_, d_}}] := g[a, b, c, d]").unwrap();
    assert_eq!(interpret("q[{{1, 2}, {3, 4}}]").unwrap(), "g[1, 2, 3, 4]");
    clear_state();
  }

  #[test]
  fn test_list_pattern_binds_head_pattern() {
    // A head pattern inside a list argument (`{h_[n_], rest___}`) binds the
    // head variable as well as the arguments.
    clear_state();
    interpret("hp[{h_[n_]}] := {h, n}").unwrap();
    assert_eq!(interpret("hp[{over[2]}]").unwrap(), "{over, 2}");
    clear_state();
    interpret("hq[{h_[n_], rest___}] := {h, n, {rest}}").unwrap();
    assert_eq!(
      interpret("hq[{under[5], 7, 8}]").unwrap(),
      "{under, 5, {7, 8}}"
    );
    clear_state();
  }

  #[test]
  fn test_nested_list_pattern_binding_with_immediate_set() {
    // A pattern nested inside a list argument must bind under immediate
    // `Set` (`=`) exactly as it does under `SetDelayed` (`:=`) above —
    // `f[z_, {{b1_, t1_}, {b2_, t2_}}] = …` previously stored the whole list
    // argument as one unmatched synthetic parameter, so `b1`/`t1`/`b2`/`t2`
    // never got substituted and the call returned the RHS with those names
    // still bare (only `z` bound). Found while making Woxi Studio evaluate a
    // Wolfram Demonstration whose `totalTax` piecewise function is defined
    // this way.
    clear_state();
    interpret("f[z_, {{b1_, t1_}, {b2_, t2_}}] = b1*t1 + b2*t2 + z").unwrap();
    assert_eq!(interpret("f[10, {{1, 2}, {3, 4}}]").unwrap(), "24");
    clear_state();
    // Single-argument nested list pattern.
    interpret("g[{a_, b_}] = a + b").unwrap();
    assert_eq!(interpret("g[{5, 6}]").unwrap(), "11");
    clear_state();
  }

  #[test]
  fn test_list_pattern_downvalues_reconstruction() {
    // Issue #119 follow-up: DownValues/Definition reconstruct the surface
    // `{…}` list pattern (with element names, body, and `/;` guard) rather than
    // leaking the lowered `_lp0_List` / `Part[_lp0, i]` form.
    clear_state();
    interpret("g[{a_Integer, b_}] := h[a, b]").unwrap();
    assert_eq!(
      interpret("DownValues[g]").unwrap(),
      "{HoldPattern[g[{a_Integer, b_}]] :> h[a, b]}"
    );
    clear_state();
    interpret("ZZ[{n1_Integer, n2_Integer}] := ZZ[{n2, n1}] /; (n1 > n2)")
      .unwrap();
    interpret("ZZ[{n1_Integer, n2_Integer}] := gen[n1, n2]").unwrap();
    assert_eq!(
      interpret("DownValues[ZZ]").unwrap(),
      "{HoldPattern[ZZ[{n1_Integer, n2_Integer}]] :> ZZ[{n2, n1}] /; n1 > n2, \
       HoldPattern[ZZ[{n1_Integer, n2_Integer}]] :> gen[n1, n2]}"
    );
    clear_state();
    interpret("p[{{a_, b_}, c_}] := f[a, b, c]").unwrap();
    assert_eq!(
      interpret("DownValues[p]").unwrap(),
      "{HoldPattern[p[{{a_, b_}, c_}]] :> f[a, b, c]}"
    );
    clear_state();
  }

  #[test]
  fn test_list_pattern_guard_over_elements() {
    // Issue #119: a body-level `/;` guard that references destructured list
    // elements must be checked against the bound element values, so the
    // list-argument recursion produces the same result as the scalar form.
    clear_state();
    let program = "ZZ[{n1_Integer, n2_Integer}] := ZZ[{n2, n1}] /; (n1 > n2)\n\
      ZZ[{n1_Integer, _}] := 0 /; (n1<0)\n\
      ZZ[{0, n2_Integer}] := PartitionsP[n2]\n\
      ZZ[{n1_Integer, n2_Integer}] := ZZ[{n1, n2}] = \
        Sum[k ZZ[{n1 - r j, n2 - r k}], {j, 0, n1}, {k, n2}, {r, n2/k}]/n2\n\
      { ZZ[{1,1}], ZZ[{1,2}], ZZ[{1,3}], ZZ[{2,2}], ZZ[{2,3}] }";
    assert_eq!(interpret(program).unwrap(), "{2, 4, 7, 9, 16}");
    clear_state();
  }

  #[test]
  fn test_split_condition_continuation() {
    // /; (Condition) at end of line means the expression continues
    assert_eq!(
      split_into_statements("Foo[x_] :=\n  -x /;\nx > 1\nFoo[2]"),
      vec!["Foo[x_] :=\n  -x /;\nx > 1", "Foo[2]"]
    );
  }

  #[test]
  fn test_split_operator_continuation() {
    // Lines ending with operators should continue to the next line
    assert_eq!(split_into_statements("x = 1 +\n2"), vec!["x = 1 +\n2"]);
  }

  #[test]
  fn test_comment_only_input() {
    // A standalone comment should not cause an error
    clear_state();
    let result = interpret("(* comment *)");
    assert!(result.is_err());
    assert!(matches!(result, Err(woxi::InterpreterError::EmptyInput)));
  }

  #[test]
  fn test_percent_history_in_visual_mode() {
    // In visual mode (woxi-studio), `%` should resolve to the previous
    // `interpret_with_stdout` call's top-level result so cells like
    // `N[%]` work as expected. CLI mode keeps wolframscript's behavior
    // of returning `Out[0]` (no history), which is exercised elsewhere.
    clear_state();
    woxi::clear_last_output();
    let r1 = interpret_with_stdout("2 + 3").unwrap();
    assert_eq!(r1.result, "5");
    let r2 = interpret_with_stdout("N[%]").unwrap();
    assert_eq!(r2.result, "5.");
  }

  #[test]
  fn test_text_of_styled_traditional_form_draws_formula_in_visual_mode() {
    // Regression: `Text[Style[TraditionalForm[lhs == rhs], 16, Bold]]` (a
    // Manipulate body stating an identity) stayed plain text, so Woxi
    // Studio showed the raw `TraditionalForm[…]` source.
    clear_state();
    let r = interpret_with_stdout(
      "Text[Style[TraditionalForm[HoldForm[Integrate[Tan[x], x]] == \
       Integrate[Tan[x], x]], 16, Bold]]",
    )
    .unwrap();
    let svg = r.graphics.expect("the formula must be drawn");
    // The integral sign is drawn as a path.
    assert!(
      svg.contains("stroke-linecap=\"round\""),
      "integral sign missing: {svg}"
    );
    assert!(!svg.contains("TraditionalForm"), "{svg}");
    assert!(svg.contains("bold"), "Bold style missing: {svg}");
  }

  #[test]
  fn test_pane_of_text_traditional_form_keeps_pane_size_in_visual_mode() {
    // A `Pane[Text[TraditionalForm[…]], {w, h}, Alignment -> …]` draws the
    // formula inside the box the pane declares.
    clear_state();
    let r = interpret_with_stdout(
      "Pane[Text[Style[TraditionalForm[a^2 == Sqrt[b]], 14]], {320, 140}, \
       Alignment -> {Left, Center}]",
    )
    .unwrap();
    let svg = r.graphics.expect("the formula must be drawn");
    assert!(
      svg.starts_with("<svg width=\"320\" height=\"140\""),
      "{svg}"
    );
    assert!(!svg.contains("TraditionalForm"), "{svg}");
  }

  #[test]
  fn test_traditional_form_around_pane_of_text_keeps_pane_size() {
    // Regression: with the form written around the whole pane rather than
    // around the formula, the pane was shown as plain text and lost its box.
    clear_state();
    for code in [
      "TraditionalForm[Pane[Text[Style[HoldForm[1 + x^2] == Factor[1 - x^2], \
       18]], {500, 400}, Alignment -> {Left, Center}]]",
      "TraditionalForm[Pane[Text[a^2 == Sqrt[b]], {500, 400}]]",
    ] {
      let r = interpret_with_stdout(code).unwrap();
      let svg = r.graphics.expect("the formula must be drawn");
      assert!(
        svg.starts_with("<svg width=\"500\" height=\"400\""),
        "{code}: {svg}"
      );
      assert!(!svg.contains("TraditionalForm"), "{code}: {svg}");
      assert!(!svg.contains("HoldForm"), "{code}: {svg}");
    }
  }

  #[test]
  fn test_pane_image_margins_surround_the_pane_box() {
    // `ImageMargins` add blank room around a pane's own box.
    clear_state();
    for (code, size) in [
      (
        "Pane[Text[Style[TraditionalForm[x^2 == y], 18]], {500, 400}, \
         ImageMargins -> 20, Alignment -> {Left, Center}]",
        "width=\"540.0\" height=\"440.0\"",
      ),
      (
        "Pane[Text[Style[TraditionalForm[x^2 == y], 18]], {300, 200}, \
         ImageMargins -> {{10, 30}, {5, 15}}]",
        "width=\"340.0\" height=\"220.0\"",
      ),
    ] {
      let r = interpret_with_stdout(code).unwrap();
      let svg = r.graphics.expect("the pane must be drawn");
      assert!(svg.starts_with(&format!("<svg {size}")), "{code}: {svg}");
    }
    let svg = woxi::interpret(
      "ExportString[Pane[x + y, {200, 100}, ImageMargins -> 10], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.starts_with("<svg width=\"220.0\" height=\"120.0\""),
      "{svg}"
    );
  }

  #[test]
  fn test_traditional_form_of_dynamic_typesets_value_in_visual_mode() {
    // Regression: a `Dynamic` under a form wrapper stayed held, so Woxi
    // Studio showed the `Dynamic[…]` source instead of the typeset value.
    clear_state();
    // On its own the form is typeset by the host from the result text.
    for (live, fixed) in [
      (
        "TraditionalForm[Dynamic[p && !q]]",
        "TraditionalForm[p && !q]",
      ),
      (
        "Style[TraditionalForm[Dynamic[p && !q]], 16]",
        "Style[TraditionalForm[p && !q], 16]",
      ),
    ] {
      assert_eq!(
        interpret_with_stdout(live).unwrap().result,
        interpret_with_stdout(fixed).unwrap().result,
        "{live}"
      );
    }
    for code in [
      "Text[TraditionalForm[Dynamic[p && !q]]]",
      "Column[{Text[TraditionalForm[Dynamic[p && !q]]]}]",
      "Panel[Text[TraditionalForm[Dynamic[p && !q]]]]",
      "Row[{\"f = \", Panel[TraditionalForm[Dynamic[p && !q]]]}]",
    ] {
      let r = interpret_with_stdout(code).unwrap();
      let svg = r
        .graphics
        .unwrap_or_else(|| panic!("{code} must be drawn, got {}", r.result));
      assert!(!svg.contains("Dynamic"), "{code}: {svg}");
      assert!(svg.contains('∧') && svg.contains('¬'), "{code}: {svg}");
    }
  }

  #[test]
  fn test_traditional_form_of_dynamic_reads_current_value_in_visual_mode() {
    clear_state();
    interpret_with_stdout("k = 41").unwrap();
    let r =
      interpret_with_stdout("Text[TraditionalForm[Dynamic[k + 1]]]").unwrap();
    let svg = r.graphics.expect("the value must be drawn");
    assert!(svg.contains(">42<"), "{svg}");
  }

  #[test]
  fn test_traditional_form_of_dynamic_stays_symbolic_in_cli_mode() {
    clear_state();
    assert_eq!(
      interpret("TraditionalForm[Dynamic[1 + 1]]").unwrap(),
      "TraditionalForm[Dynamic[1 + 1]]"
    );
  }

  /// A `Panel` whose content holds a picture somewhere inside (a graphic,
  /// a plot, a `Dynamic@Show[…]` under an `EventHandler`, nested in a
  /// layout) is drawn as the panel's gray box around that content in
  /// visual mode, as a notebook shows it. A panel of plain text or a
  /// plain table stays text, and the CLI keeps the symbolic echo.
  #[test]
  fn test_panel_around_a_picture_is_drawn_in_visual_mode() {
    clear_state();
    for code in [
      "Panel[Graphics[Circle[]]]",
      "Panel[Column[{\"heading\", Graphics[Disk[]]}]]",
      "Panel[Plot[x, {x, 0, 1}], ImageSize -> 300]",
      "Panel[Column[{Style[\"t\", Bold], Grid[{{EventHandler[Dynamic@Show[\
       Graphics[Point[{{0, 0}}]], Frame -> True], \"MouseDown\" :> 1], \
       Spacer[5], Graphics[Circle[]]}}]}]]",
    ] {
      let r = interpret_with_stdout(code).unwrap();
      let svg = r
        .graphics
        .unwrap_or_else(|| panic!("{code} must be drawn, got {}", r.result));
      // The panel's light gray background box.
      assert!(svg.contains("rgb(245,245,245)"), "{code}: {svg}");
    }
    for code in [
      "Panel[Column[{\"a\", \"b\"}]]",
      "Panel[Grid[{{1, 2}, {3, 4}}]]",
    ] {
      let r = interpret_with_stdout(code).unwrap();
      assert!(r.graphics.is_none(), "{code} must stay text");
    }
    assert_eq!(
      interpret("Panel[Graphics[Circle[]]]").unwrap(),
      "Panel[-Graphics-]"
    );
  }

  /// The `x`/`y` of the first nested `<svg>` (the content) of a box.
  fn framed_content_origin(svg: &str) -> (f64, f64) {
    let inner = &svg[svg[1..].find("<svg").expect("nested content") + 1..];
    let attr = |key: &str| -> f64 {
      let start = inner.find(key).expect(key) + key.len();
      let end = start + inner[start..].find('"').unwrap();
      inner[start..end].parse().unwrap()
    };
    (attr(" x=\""), attr(" y=\""))
  }

  #[test]
  fn test_panel_alignment_places_content_in_image_size() {
    // Regression: `Alignment` was ignored, so the content of a box larger
    // than it always sat in the top-left corner.
    clear_state();
    let origin = |opts: &str| {
      let svg = interpret(&format!(
        "ExportString[Panel[\"abc\", ImageSize -> {{380, 100}}{opts}], \"SVG\"]"
      ))
      .unwrap();
      assert!(
        svg.starts_with("<svg width=\"380\" height=\"100\""),
        "{svg}"
      );
      framed_content_origin(&svg)
    };
    let (x0, y0) = origin("");
    let (xc, yc) = origin(", Alignment -> {Center, Center}");
    let (xr, yb) = origin(", Alignment -> {Right, Bottom}");
    let (xh, yh) = origin(", Alignment -> Center");
    let (xl, yt) = origin(", Alignment -> {Left, Top}");
    assert!(x0 < xc && xc < xr, "{x0} {xc} {xr}");
    assert!(y0 < yc && yc < yb, "{y0} {yc} {yb}");
    // Centered: equal room on both sides.
    assert!((xc - x0 - (xr - xc)).abs() < 0.2, "{x0} {xc} {xr}");
    assert!((yc - y0 - (yb - yc)).abs() < 0.2, "{y0} {yc} {yb}");
    // A single value aligns horizontally only.
    assert_eq!((xh, yh), (xc, y0));
    assert_eq!((xl, yt), (x0, y0));
  }

  #[test]
  fn test_framed_alignment_places_content_in_image_size() {
    clear_state();
    let svg = interpret(
      "ExportString[Framed[\"abc\", ImageSize -> {200, 80}, \
       Alignment -> {Right, Bottom}], \"SVG\"]",
    )
    .unwrap();
    let (x, y) = framed_content_origin(&svg);
    assert!(x > 100.0 && y > 40.0, "{x} {y}");
  }

  #[test]
  fn test_panel_base_style_sets_content_font_size() {
    // Regression: a `Panel`'s `BaseStyle` was dropped.
    clear_state();
    let svg = interpret(
      "ExportString[Panel[\"abc\", BaseStyle -> {FontSize -> 20}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("font-size=\"20"), "{svg}");
    let plain = interpret("ExportString[Panel[\"abc\"], \"SVG\"]").unwrap();
    assert!(!plain.contains("font-size=\"20"), "{plain}");
  }

  #[test]
  fn test_panel_base_style_reaches_dynamic_value_in_visual_mode() {
    clear_state();
    let draw = |opts: &str| {
      let r = interpret_with_stdout(&format!(
        "Panel[Text[TraditionalForm[Dynamic[p && q]]]{opts}]"
      ))
      .unwrap();
      r.graphics.expect("the panel must be drawn")
    };
    let width = |svg: &str| -> f64 {
      let start = svg.find("width=\"").unwrap() + 7;
      let end = start + svg[start..].find('"').unwrap();
      svg[start..end].parse().unwrap()
    };
    let plain = draw("");
    let large = draw(", BaseStyle -> {FontSize -> 28}");
    assert!(!large.contains("Dynamic"), "{large}");
    assert!(width(&large) > width(&plain), "{large}");
  }

  /// Regression: a `Pane`'s `BaseStyle` was dropped when the table it
  /// holds was drawn in a notebook, so its text color and background were
  /// lost.
  #[test]
  fn test_pane_base_style_colors_its_table_in_visual_mode() {
    for pane in [
      "Pane[Text[Grid[{{1, 2}, {3, 4}}]], ImageSize -> {200, 100}, \
       BaseStyle -> {Red, Background -> Yellow}]",
      "Text[Pane[Grid[{{1, 2}, {3, 4}}], ImageSize -> {200, 100}, \
       BaseStyle -> {Red, Background -> Yellow}]]",
      "Pane[Grid[{{1, 2}, {3, 4}}], {200, 100}, \
       BaseStyle -> {Red, Background -> Yellow}]",
    ] {
      clear_state();
      let svg = interpret_with_stdout(pane)
        .unwrap()
        .graphics
        .expect("the pane must be drawn");
      assert_eq!(svg.matches("fill=\"rgb(255,0,0)\"").count(), 4, "{svg}");
      assert!(!svg.contains("fill=\"black\""), "{svg}");
      // The background fills the whole pane, not just the table.
      assert!(
        svg.contains("width=\"200\" height=\"100\" fill=\"rgb(255,255,0)\""),
        "{svg}"
      );
    }
  }

  /// A `Background` in a sized `Pane`'s `BaseStyle` fills the whole pane
  /// box.
  #[test]
  fn test_pane_base_style_background_fills_the_pane() {
    clear_state();
    let svg = interpret(
      "ExportString[Pane[Grid[{{1, 2}}], ImageSize -> {120, 60}, \
       BaseStyle -> {Background -> Yellow}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains("width=\"120\" height=\"60\" fill=\"rgb(255,255,0)\""),
      "{svg}"
    );
    let plain = interpret(
      "ExportString[Pane[Grid[{{1, 2}}], ImageSize -> {120, 60}], \"SVG\"]",
    )
    .unwrap();
    assert!(!plain.contains("rgb(255,255,0)"), "{plain}");
  }

  #[test]
  fn test_percent_in_cli_mode_collapses_to_out_zero() {
    // `interpret` (CLI / wolframscript-equivalent path) must not consume
    // the visual-mode history. `%` collapses to `Out[0]` exactly as
    // wolframscript does inside a single `-code` invocation.
    clear_state();
    woxi::clear_last_output();
    let _ = interpret_with_stdout("123").unwrap(); // would populate history
    // Bare `interpret` ignores history:
    assert_eq!(interpret("%").unwrap(), "Out[0]");
  }

  #[test]
  fn test_interpret_with_stdout_exposes_result_expr() {
    // The structured result must be filled in even under plain
    // command-line semantics, where `%` history (and therefore
    // `get_last_output`) stays empty.
    clear_state();
    woxi::clear_last_output();
    let r = interpret_with_stdout("1/3 + 1/6").unwrap();
    assert_eq!(r.result, "1/2");
    let expr = r.expr.expect("structured result");
    assert_eq!(
      woxi::functions::predicate_ast::expr_to_full_form(&expr),
      "Rational[1, 2]"
    );
  }

  #[test]
  fn test_interpret_with_stdout_result_expr_not_stale() {
    // A failed evaluation must not report the previous call's tree.
    clear_state();
    let _ = interpret_with_stdout("2 + 3").unwrap();
    assert!(interpret_with_stdout("1 +").is_err());
    let r = interpret_with_stdout("x = 1;").unwrap();
    assert_eq!(r.result, "\0");
    assert!(
      r.expr.is_none()
        || woxi::functions::predicate_ast::expr_to_full_form(
          r.expr.as_ref().unwrap()
        ) != "5"
    );
    clear_state();
  }

  #[test]
  fn test_interpret_expr_with_stdout_evaluates_a_tree() {
    // Submitting an already-built expression must behave like the text
    // path: same formatted result, same captured stdout, same tree.
    use woxi::syntax::Expr;
    clear_state();
    let tree = Expr::FunctionCall {
      name: "Integrate".to_string(),
      args: vec![
        Expr::FunctionCall {
          name: "Power".to_string(),
          args: vec![Expr::Identifier("x".to_string()), Expr::Integer(2)]
            .into(),
        },
        Expr::Identifier("x".to_string()),
      ]
      .into(),
    };
    let r = woxi::interpret_expr_with_stdout(&tree).unwrap();
    assert_eq!(r.result, "x^3/3");
    assert_eq!(
      r.result,
      interpret_with_stdout("Integrate[x^2, x]").unwrap().result
    );
    assert!(r.expr.is_some());
  }

  #[test]
  fn test_interpret_expr_with_stdout_captures_print() {
    use woxi::syntax::Expr;
    clear_state();
    let tree = Expr::FunctionCall {
      name: "Print".to_string(),
      args: vec![Expr::String("hi".to_string())].into(),
    };
    let r = woxi::interpret_expr_with_stdout(&tree).unwrap();
    assert_eq!(r.stdout, "hi\n");
  }

  #[test]
  fn test_part_partw_mirrored_to_captured_stdout() {
    // wolframscript prints Part::partw to stdout in script mode, so the
    // library path (interpret_with_stdout — snapshot tests, playground,
    // Jupyter) must capture it too. Regression test for the
    // stem-and-leaf_plot.wls snapshot divergence.
    clear_state();
    let r = interpret_with_stdout("RealDigits[Quotient[x, 10]][[2]]").unwrap();
    assert_eq!(
      r.stdout,
      "\nPart::partw: Part 2 of RealDigits[Quotient[x, 10]] does not \
       exist.\n"
    );
  }

  #[test]
  fn test_accented_named_characters_decode() {
    // Wolfram named characters for accented Latin letters must decode to
    // their Unicode chars, so e.g. imported text ("Curaçao") compares
    // equal to source written with escapes ("Cura\[CCedilla]ao").
    clear_state();
    assert_eq!(interpret("\"Cura\\[CCedilla]ao\"").unwrap(), "Curaçao");
    assert_eq!(
      interpret("\"Cura\\[CCedilla]ao\" == \"Curaçao\"").unwrap(),
      "True"
    );
    // A lookup keyed by the escaped form must hit when queried with the
    // decoded (imported) form — the exact pattern the FIFA notebook uses.
    assert_eq!(
      interpret("Lookup[<|\"Cura\\[CCedilla]ao\" -> 0.152|>, \"Curaçao\"]")
        .unwrap(),
      "0.152"
    );
    // Spot-check a few more across the Latin-1 range.
    assert_eq!(interpret("\"\\[ODoubleDot]\"").unwrap(), "ö");
    assert_eq!(interpret("\"\\[NTilde]\"").unwrap(), "ñ");
    assert_eq!(interpret("\"\\[CapitalATilde]\\[Section]\"").unwrap(), "Ã§");
    assert_eq!(interpret("\"\\[SZ]\"").unwrap(), "ß");
  }

  #[test]
  fn test_held_assignment_operand_keeps_parentheses() {
    // An assignment or `;` sequence nested in arithmetic must keep its
    // parentheses when printed, or the text re-parses as an assignment to
    // the whole arithmetic expression (the Demonstrations idiom
    // `x - (h = y) Cos[t]` inside a Manipulate body).
    clear_state();
    assert_eq!(interpret("Hold[x - (h = 2)]").unwrap(), "Hold[x - (h = 2)]");
    assert_eq!(interpret("Hold[-(h = 3)]").unwrap(), "Hold[-(h = 3)]");
    assert_eq!(interpret("Hold[(h = 3)^2]").unwrap(), "Hold[(h = 3)^2]");
    assert_eq!(
      interpret("Hold[a - (h = b) c]").unwrap(),
      "Hold[a - (h = b)*c]"
    );
    assert_eq!(interpret("Hold[(a; b)^2]").unwrap(), "Hold[(a; b)^2]");
    assert_eq!(interpret("Hold[a*(h := b)]").unwrap(), "Hold[a*(h := b)]");
  }

  #[test]
  fn test_held_compound_assignment_operand_keeps_parentheses() {
    // `+=`, `-=`, `*=` and `/=` bind looser than arithmetic too: the quotient
    // `(s += x)/(t += y)` printed without them re-parses as
    // `s += x/t += y` (a Demonstration's RSI computation).
    clear_state();
    for (code, expected) in [
      (
        "Hold[c = (s += x/b)/(t += y)]",
        "Hold[c = (s += x/b)/(t += y)]",
      ),
      ("Hold[(s += 1) t]", "Hold[(s += 1)*t]"),
      ("Hold[(s -= 1)^2]", "Hold[(s -= 1)^2]"),
      ("Hold[a + (s *= 2)]", "Hold[a + (s *= 2)]"),
      ("Hold[2/(s /= 3)]", "Hold[2/(s /= 3)]"),
      ("Hold[-(s += 1)]", "Hold[-(s += 1)]"),
      ("Hold[(s += 1) && b]", "Hold[(s += 1) && b]"),
      ("Hold[(s += 1) /. a -> b]", "Hold[(s += 1) /. a -> b]"),
      ("Hold[s += a /. b]", "Hold[s += a /. b]"),
      ("Hold[f[s += 1]]", "Hold[f[s += 1]]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn test_arrow_named_characters_decode() {
    // The vertical/double arrow family must decode to Unicode (the
    // Demonstrations notebooks use \[DoubleDownArrow] as a "maps to"
    // glyph between a transform's name and its rendered graphic).
    clear_state();
    assert_eq!(interpret("\"\\[UpDownArrow]\"").unwrap(), "\u{2195}");
    assert_eq!(interpret("\"\\[DoubleUpArrow]\"").unwrap(), "\u{21D1}");
    assert_eq!(interpret("\"\\[DoubleDownArrow]\"").unwrap(), "\u{21D3}");
    assert_eq!(interpret("\"\\[DoubleUpDownArrow]\"").unwrap(), "\u{21D5}");
    assert_eq!(
      interpret("ToCharacterCode[\"\\[DoubleDownArrow]\"]").unwrap(),
      "{8659}"
    );
  }

  #[test]
  fn test_formal_symbol_named_characters_parse_as_identifiers() {
    // `\[FormalA]`..`\[FormalZ]` (and their Greek/capitalized variants) are
    // Wolfram's private-use-area "formal symbol" glyphs, used as generic
    // bound-variable names — e.g. a Demonstration's helper writes
    // `Prepend[#, {\[FormalX], \[FormalY]}]` where a plain pattern would
    // otherwise need a name. A notebook's box form stores these as the
    // bare `\u{F817}`/`\u{F818}` characters, not the `\[FormalX]` escape,
    // so both forms must lex as ordinary identifiers rather than failing
    // to parse.
    clear_state();
    assert_eq!(interpret("Head[\\[FormalX]]").unwrap(), "Symbol");
    // Formal symbols are `Protected` `System`` symbols, so assigning to one
    // fails with `Set::wrsym` and the symbol stays symbolic.
    assert_eq!(
      interpret("\\[FormalX] = 3; \\[FormalX] + 1").unwrap(),
      "1 + \u{F817}"
    );
    assert_eq!(
      interpret("{Attributes[\\[FormalX]], Context[\\[FormalScriptA]]}")
        .unwrap(),
      "{{Protected}, System`}"
    );
    // Scoping constructs still bind them.
    assert_eq!(
      interpret("Block[{\\[FormalX] = 2}, \\[FormalX]]").unwrap(),
      "2"
    );
    clear_state();
    // The exact shape the notebook uses: a pure function prepending a
    // generic-named pair ahead of `#`, with no pattern variable involved.
    // The escape text names the same symbol as the bare glyph (see
    // `test_formal_symbol_escaped_and_raw_glyph_spellings_are_the_same_symbol`),
    // so it prints back as the glyph, not the literal escape spelling.
    assert_eq!(
      interpret("Prepend[#, {\\[FormalX], \\[FormalY]}] & [{1, 2}]").unwrap(),
      "{{\u{F817}, \u{F818}}, 1, 2}"
    );
    clear_state();
    // The bare glyph form (as a notebook's BoxData actually stores it).
    assert_eq!(interpret("Head[\u{F817}]").unwrap(), "Symbol");
    assert_eq!(
      interpret("{\u{F817}, \u{F818}}").unwrap(),
      "{\u{F817}, \u{F818}}"
    );
    clear_state();
    // The extended "formal script" block a couple of the rarer variants
    // (e.g. `\[FormalScriptCapitalA]`) live in.
    assert_eq!(
      interpret("Head[\\[FormalScriptCapitalA]]").unwrap(),
      "Symbol"
    );
  }

  #[test]
  fn test_named_character_identifier_keeps_trailing_dollar_signs() {
    // Wolfram's FrontEnd names a Manipulate-tracked variable built from a
    // named character with a trailing `$$` (e.g. `\[Delta]$$`); the whole
    // thing must parse as one Symbol, not split into the bare named
    // character and a separate `$$` symbol joined by implicit
    // multiplication. This is exactly the shape a Demonstration's
    // `{{\[Delta]$$, 0.015}, 0.01, 0.025, 0.001}` Manipulate control spec
    // takes once its `$CellContext`` prefix is stripped when Woxi Studio
    // rebuilds a saved widget from a notebook with no Input-cell source.
    clear_state();
    assert_eq!(interpret("Head[\\[Delta]$$]").unwrap(), "Symbol");
    assert_eq!(interpret("\\[Delta]$$ = 3; \\[Delta]$$ + 1").unwrap(), "4");
    clear_state();
    // The same holds for a function-call head, not just a bare symbol.
    assert_eq!(
      interpret("\\[Theta]$$[x_] := x^2; \\[Theta]$$[5]").unwrap(),
      "25"
    );
  }

  #[test]
  fn test_formal_symbol_escaped_and_raw_glyph_spellings_are_the_same_symbol() {
    // `\[FormalX]` (the escape text) and the bare private-use glyph it
    // stands for (`\u{F817}`, as a notebook's BoxData actually stores it)
    // must name the *same* symbol, exactly like any other named character.
    // `is_symbol_letter` in src/syntax.rs (which decides whether the
    // escape text's `\[Name]` resolves to the Unicode glyph or falls back
    // to the literal name string) needs the same private-use ranges as the
    // `PrivateUseLetter` parser rule, or the two spellings silently name
    // different symbols.
    let formal_x = '\u{F817}'; // \[FormalX]
    clear_state();
    assert_eq!(
      interpret(&format!("{formal_x} === \\[FormalX]")).unwrap(),
      "True"
    );
    // The glyph also works as a pattern variable's name, not just a bare
    // reference (the `PatternName` grammar rule shares `PrivateUseLetter`).
    clear_state();
    assert_eq!(
      interpret(&format!(
        "f[{formal_x}_] := {{{formal_x}, {formal_x}}};\nf[1]"
      ))
      .unwrap(),
      "{1, 1}"
    );
  }

  #[test]
  fn test_manipulate_bare_sibling_bound_stays_symbolic_in_echo() {
    // A combinatorics-style Demonstration pattern (independently written,
    // not copied from any specific one): a control's bound is a bare
    // expression (no `Dynamic[…]` wrapper) counting some combination of
    // another control's value — `Length[Subsets[Range[n], {2}]]` bounding
    // `pick` by how many pairs `Range[n]` has. Manipulate's held-echo pass
    // speculatively evaluates each bound to fold constants (`2 Pi` ->
    // `6.28...`), but with `n` unbound that speculative evaluation doesn't
    // fail — `Subsets` on the unevaluated `Range[n]` silently returns `{}`,
    // so `Length` comes back `0` — and previously got baked into the
    // echoed `Manipulate[…]` as a wrong literal `0` instead of being left
    // symbolic for Woxi Studio's widget builder to resolve against `n`'s
    // live value (see `process_manipulate_var_spec` in
    // `src/functions/graphics.rs`). Like wolframscript, the echo wraps such
    // a bound in `Dynamic[…]`.
    clear_state();
    assert_eq!(
      interpret(
        r#"Manipulate[pick, {{n, 4, "count"}, 3, 8, 1}, {{pick, 1, "pick"}, 1, Length[Subsets[Range[n], {2}]], 1}]"#
      )
      .unwrap(),
      "Manipulate[pick, {{n, 4, count}, 3, 8, 1}, {{pick, 1, pick}, 1, \
       Dynamic[Length[Subsets[Range[n], {2}]]], 1}]"
    );
    // Choice lists and option values naming a sibling are wrapped the
    // same way; `Enabled` conditions are wrapped on their right-hand side.
    clear_state();
    assert_eq!(
      interpret("Manipulate[x, {n, 1, 5}, {x, {1, 2, n}}]").unwrap(),
      "Manipulate[x, {n, 1, 5}, {x, Dynamic[{1, 2, n}]}]"
    );
    assert_eq!(
      interpret("Manipulate[x, {n, 1, 5}, {x, 0, 1, Enabled -> n > 2}]")
        .unwrap(),
      "Manipulate[x, {n, 1, 5}, {x, 0, 1, Enabled -> Dynamic[n > 2]}]"
    );
    assert_eq!(
      interpret("Manipulate[x, {n, 1, 5}, {x, Dynamic[n], 10}]").unwrap(),
      "Manipulate[x, {n, 1, 5}, {x, Dynamic[n], 10}]"
    );
  }

  /// Regression: an `Evaluate[…]` choice list in a control spec was wrapped
  /// in `Dynamic[Evaluate[…]]`, so the control was never recognized and its
  /// variable became a hidden state value. Manipulate evaluates it, leaving
  /// a held `Dynamic[…]` live list that follows the sibling control.
  #[test]
  fn test_manipulate_evaluate_choice_list() {
    clear_state();
    interpret("choices[x_] := Table[v -> ToString[{x, v}], {v, 1, 3}]")
      .unwrap();
    assert_eq!(
      interpret(
        "Manipulate[k, {j, {1, 2}}, {{k, 1, \"\"}, \
         Evaluate[Dynamic[choices[j]]], ControlType -> SetterBar}]"
      )
      .unwrap(),
      "Manipulate[k, {j, {1, 2}}, {{k, 1, }, Dynamic[choices[j]], \
       ControlType -> SetterBar}]"
    );
    assert_eq!(
      interpret("Manipulate[x, {x, Evaluate[Range[3]]}]").unwrap(),
      "Manipulate[x, {x, {1, 2, 3}}]"
    );
    let expr = woxi::interpret_to_expr(
      "Manipulate[k, {j, {1, 2}}, {{k, 1, \"\"}, \
       Evaluate[Dynamic[choices[j]]], ControlType -> SetterBar}]",
    )
    .unwrap();
    let spec = woxi::functions::graphics::extract_manipulate_spec(&expr)
      .expect("a Manipulate spec");
    let names: Vec<&str> = spec
      .controls
      .iter()
      .map(woxi::functions::graphics::ManipulateControl::name)
      .collect();
    assert_eq!(names, vec!["j", "k"]);
    assert!(
      spec.state.iter().all(|(name, _)| name != "k"),
      "{:?}",
      spec.state
    );
    interpret("Clear[choices]").unwrap();
  }

  #[test]
  fn test_manipulate_panel_control_group_no_vsform_warning() {
    // A Demonstrations pattern (independently written, not copied from any
    // specific one): the author hand-builds the whole control area as one
    // bordered `Panel[Column[{…}]]` of `Button`/`Checkbox`/`PopupMenu`
    // instead of letting Manipulate auto-generate sliders. Like the other
    // layout containers (`Row`, `Column`, `Grid`, `Item`, `OpenerView`,
    // `Tooltip`), a `Panel[…]` argument must pass through without a
    // `Manipulate::vsform` message.
    clear_state();
    let code = r#"Manipulate[
      x,
      {x, 0, 1},
      Panel[Column[{
        Button["Reset", x = 0],
        Checkbox[Dynamic[flag]],
        PopupMenu[Dynamic[mode], {1 -> "A", 2 -> "B"}]
      }]]
    ]"#;
    let r = interpret_with_stdout(code).unwrap();
    assert!(
      !r.warnings.iter().any(|w| w.contains("Manipulate::vsform")),
      "unexpected Manipulate::vsform warning for a Panel control group: {:?}",
      r.warnings
    );
  }

  #[test]
  fn test_manipulate_pane_place_layout_no_vsform_warning() {
    // A saved Manipulate keeps a hand-built control layout as
    // `Pane[Column[{Manipulate`Place[1], …}], opts]`, each `Place[n]`
    // standing for the nth declared control. Like `Pane[Column[{Control…}]]`
    // it is a layout container, not a malformed variable specification, so
    // no `Manipulate::vsform` message may be emitted.
    clear_state();
    for place in ["Place", "Manipulate`Place"] {
      let code = format!(
        "Manipulate[x + y, {{{{x, 1, \"x\"}}, 0, 5}}, {{{{y, 2, \"y\"}}, 0, 5}}, \
         Pane[Column[{{{place}[1], {place}[2]}}], ImageSize -> {{240, 300}}]]"
      );
      let r = interpret_with_stdout(&code).unwrap();
      assert!(
        !r.warnings.iter().any(|w| w.contains("Manipulate::vsform")),
        "unexpected Manipulate::vsform warning for {place}: {:?}",
        r.warnings
      );
    }
  }

  #[test]
  fn test_manipulate_echo_normalizes_control_specs() {
    // A bare control type echoes as the `ControlType -> …` option it stands
    // for, and a spec giving nothing else gets that type's default values.
    clear_state();
    for (code, echo) in [
      (
        "Manipulate[x, {x, 0, 1, Slider}]",
        "Manipulate[x, {x, 0, 1, ControlType -> Slider}]",
      ),
      (
        "Manipulate[x, {x, Slider}]",
        "Manipulate[x, {x, 0, 1, ControlType -> Slider}]",
      ),
      (
        "Manipulate[p, {{p, {0, 0}}, Locator}]",
        "Manipulate[p, {{p, {0, 0}}, Automatic, ControlType -> Locator}]",
      ),
      (
        "Manipulate[x, {{x, 5}, None}]",
        "Manipulate[x, {{x, 5}, 0, ControlType -> None}]",
      ),
      (
        "Manipulate[x, {x, InputField}]",
        "Manipulate[x, {x, ControlType -> InputField}]",
      ),
      (
        "Manipulate[x, {{x, 1}, PopupMenu}]",
        "Manipulate[x, {{x, 1}, {True, False, Automatic}, \
         ControlType -> PopupMenu}]",
      ),
      (
        "Manipulate[x, {x, Checkbox}]",
        "Manipulate[x, {x, {True, False}, ControlType -> Checkbox}]",
      ),
      // `Automatic` is not a control type to spell out.
      (
        "Manipulate[x, {x, 0, 1, Automatic}]",
        "Manipulate[x, {x, 0, 1, Automatic}]",
      ),
      // The initial value is evaluated; the label is not.
      (
        "Manipulate[x, {{x, 1 + 1, \"a\"}, 0, 5}]",
        "Manipulate[x, {{x, 2, a}, 0, 5}]",
      ),
      (
        "Manipulate[x, {{x, Red}, ColorSlider}]",
        "Manipulate[x, {{x, RGBColor[1, 0, 0]}, Gray, \
         ControlType -> ColorSlider}]",
      ),
      // Only a range naming a sibling control is wrapped in Dynamic.
      ("Manipulate[x, {x, foo}]", "Manipulate[x, {x, foo}]"),
    ] {
      assert_eq!(interpret(code).unwrap(), echo, "{code}");
    }
  }

  #[test]
  fn test_control_is_held() {
    clear_state();
    assert_eq!(
      interpret("Control[{x, 0, 2 Pi}]").unwrap(),
      "Control[{x, 0, 2*Pi}]"
    );
    assert_eq!(
      interpret("Control[{x, 0, 1, Slider}]").unwrap(),
      "Control[{x, 0, 1, Slider}]"
    );
  }

  #[test]
  fn test_expression_then_comment() {
    // Expression followed by comment should evaluate the expression
    clear_state();
    assert_eq!(interpret("Sin[123]\n(* comment *)").unwrap(), "Sin[123]");
  }

  #[test]
  fn test_column_with_tableform_and_headings_full_example() {
    // Regression test for the playground rendering of a Column that mixes
    // text headings, a TableForm with column headings, and trailing text.
    clear_state();
    let r = interpret_with_stdout(
      "names = {\"2\\[Euro]\", \"1\\[Euro]\", \"50c\", \"20c\"};\n\
       weights = {8.50, 7.50, 7.80, 5.74};\n\
       best = {10, 2, 0, 0};\n\
       Column[{\n\
         \"=== Fewest Euro coins to make exactly 100 g ===\",\n\
         TableForm[\n\
           Select[Transpose[{names, best, best * weights}], #[[2]] > 0 &],\n\
           TableHeadings -> {None, {\"Coin\", \"Count\", \"Weight (g)\"}}\n\
         ],\n\
         \"Total coins\"\n\
       }]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    assert!(svg.matches("<svg").count() >= 2);
    assert!(!svg.contains("TableForm["));
    assert!(svg.contains("Fewest Euro coins"));
    assert!(svg.contains("Coin"));
  }

  /// `Legended[Row[{Labeled[g1, …], Labeled[g2, …]}], SwatchLegend[…]]` is
  /// one composed picture: both panels and the legend. It used to show only
  /// the last graphic drawn, dropping the other panel and the legend.
  #[test]
  fn test_legended_row_of_graphics_shows_every_panel_and_legend() {
    clear_state();
    let r = interpret_with_stdout(
      "Legended[Row[{\
         Labeled[Graphics[Circle[], ImageSize -> {100, 80}], \"left\"], \
         Labeled[Graphics[Rectangle[], ImageSize -> {120, 80}], \"right\"]}, \
         Spacer[10]], \
       SwatchLegend[{Red, Blue}, {\"alpha\", \"beta\"}]]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    let width: f64 = svg
      .strip_prefix("<svg width=\"")
      .and_then(|rest| rest.split('"').next())
      .and_then(|w| w.parse().ok())
      .expect("svg width");
    assert!(
      width > 220.0,
      "both panels should be drawn, got width {width}"
    );
    for text in ["left", "right", "alpha", "beta"] {
      assert!(svg.contains(text), "missing {text} in the picture");
    }
  }

  /// The picture a cell shows is the one its value *is*, not the last one
  /// drawn while getting there. A Manipulate body that builds several plots
  /// and then picks one — the standard Demonstrations "which view?" control
  /// — used to display whichever plot was assigned last.
  #[test]
  fn test_displayed_graphic_is_the_result_not_the_last_drawn() {
    clear_state();
    // `p1` is a plot 320 wide, `p2` one 480 wide; the body returns `p1`.
    let r = interpret_with_stdout(
      "Module[{p1, p2, which}, \
       which = 1; \
       p1 = Plot[Sin[x], {x, 0, 4}, ImageSize -> 320]; \
       p2 = Plot[Cos[x], {x, 0, 4}, ImageSize -> 480]; \
       Switch[which, 1, p1, 2, p2]]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    assert!(
      svg.starts_with("<svg width=\"320\""),
      "expected the picked plot (320 wide), got: {}",
      &svg[..svg.len().min(80)]
    );
    // …and picking the other branch shows the other plot.
    clear_state();
    let r = interpret_with_stdout(
      "Module[{p1, p2, which}, \
       which = 2; \
       p1 = Plot[Sin[x], {x, 0, 4}, ImageSize -> 320]; \
       p2 = Plot[Cos[x], {x, 0, 4}, ImageSize -> 480]; \
       Switch[which, 1, p1, 2, p2]]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    assert!(
      svg.starts_with("<svg width=\"480\""),
      "expected the picked plot (480 wide), got: {}",
      &svg[..svg.len().min(80)]
    );
  }

  /// `Legended[g, None]` is `g` without a legend, so a body that builds
  /// several plots and returns the picked one wrapped that way shows the
  /// picked plot, not the last one drawn.
  #[test]
  fn test_displayed_graphic_through_legended_none_is_the_wrapped_plot() {
    clear_state();
    let r = interpret_with_stdout(
      "Module[{p1, p2}, \
       p1 = Plot[Sin[x], {x, 0, 4}, ImageSize -> 320]; \
       p2 = Plot[Cos[x], {x, 0, 4}, ImageSize -> 480]; \
       Legended[p1, None]]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    assert!(
      svg.starts_with("<svg width=\"320\""),
      "expected the wrapped plot (320 wide), got: {}",
      &svg[..svg.len().min(80)]
    );
  }

  /// `TabView[{"first" -> pane1, "second" -> pane2}]` has no single branch
  /// the way `Switch` does — a real front end keeps every pane's expression
  /// live and just *displays* the first one until the user clicks another
  /// tab. Woxi still evaluates every pane eagerly, and a pane that draws a
  /// picture calls `capture_graphics` as a side effect, so the same
  /// last-drawn-wins bug applies: the second (last) pane used to win the
  /// capture buffer no matter which tab a notebook actually opens on.
  #[test]
  fn test_tabview_shows_first_tab_not_last_evaluated() {
    clear_state();
    let r = interpret_with_stdout(
      "TabView[{\"first\" -> Plot[Sin[x], {x, 0, 4}, ImageSize -> 320], \
       \"second\" -> Plot[Cos[x], {x, 0, 4}, ImageSize -> 480]}]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    assert!(
      svg.starts_with("<svg width=\"320\""),
      "expected the first tab's plot (320 wide), got: {}",
      &svg[..svg.len().min(80)]
    );
  }

  /// A tab whose pane is a `Graphics` assembled from `With`/`MapIndexed`
  /// pieces reaches the result as an unrendered `Graphics[…]` call; the
  /// tab's picture must still be drawn rather than left as source text.
  #[test]
  fn test_tabview_graphics_pane_assembled_from_pieces() {
    clear_state();
    let r = interpret_with_stdout(
      "n = 3; TabView[{\"visual\" -> Graphics[{Black, \
       MapIndexed[With[{i = First[#2]}, {If[!MemberQ[{}, i], \
       {Red, Disk[#1, 0.1]}]}] &, Table[{i, 0}, {i, n}]], \
       Text[Style[\"hi\", FontSize -> Scaled[0.1]], {1, 1}]}, \
       ImageSize -> Large], \"other\" -> 2}, Dynamic[tv]]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected the first tab's picture");
    assert!(svg.contains("<ellipse"), "the disks must be drawn: {svg}");
  }

  /// A `TabView` whose pane is plain data (a list of numbers, a string),
  /// laid out in a `Column` beside a picture, draws that pane rather than
  /// the symbolic `TabView[…]` call.
  #[test]
  fn test_tabview_text_pane_inside_picture_layout() {
    clear_state();
    let svg = interpret(
      "ExportString[Column[{TabView[{\"codes\" -> {7, 8}, \"word\" -> \"zq\"}], \
       ArrayPlot[{{1, 0}, {0, 1}}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("TabView"), "TabView source leaked into SVG");
    assert!(svg.contains(">7</text>"), "first tab's content is drawn");
    assert!(!svg.contains(">zq</text>"), "only the first tab is drawn");
  }

  /// `TabView[<|label1 -> pane1, …|>]` (tabs given as an Association) is
  /// the same view as the list-of-rules form and shows its first tab.
  #[test]
  fn test_tabview_association_shows_first_tab() {
    clear_state();
    let r = interpret_with_stdout(
      "TabView[<|\"first\" -> Plot[Sin[x], {x, 0, 4}, ImageSize -> 320], \
       \"second\" -> Plot[Cos[x], {x, 0, 4}, ImageSize -> 480]|>]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    assert!(svg.starts_with("<svg width=\"320\""));
  }

  /// A `TabView` tab holding a `LocatorPane` shows the picture it wraps.
  #[test]
  fn test_tabview_locator_pane_tab_is_drawn() {
    clear_state();
    let r = interpret_with_stdout(
      "TabView[<|\"a\" -> LocatorPane[{{0, 0}}, \
       Graphics[Circle[], ImageSize -> 300]], \"b\" -> 2|>, 1]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    assert!(svg.starts_with("<svg"));
  }

  /// A locator `Appearance` picture with a numeric `ImageSize` is that many
  /// pixels across, not as many data units as its own coordinates span.
  #[test]
  fn test_locator_pane_appearance_image_size_is_in_pixels() {
    clear_state();
    let r = interpret_with_stdout(
      "ExportString[LocatorPane[{{0, 0}}, \
       Graphics[{}, PlotRange -> {{-5, 5}, {-5, 5}}, ImageSize -> 360], \
       Appearance -> Graphics[Disk[], ImageSize -> 12]], \"SVG\"]",
    )
    .unwrap();
    let svg = r.result;
    let rx: f64 = svg
      .split("rx=\"")
      .nth(1)
      .and_then(|t| t.split('"').next())
      .and_then(|v| v.parse().ok())
      .unwrap_or_else(|| panic!("no ellipse marker in: {svg}"));
    assert!(rx > 3.0 && rx < 9.0, "marker radius {rx} px: {svg}");
  }

  /// A `LocatorPane` over `Show[plot, …]` keeps the `Epilog` of the first
  /// plot: the locator markers are appended to it instead of replacing it.
  #[test]
  fn test_locator_pane_over_show_keeps_first_plot_epilog() {
    clear_state();
    let r = interpret_with_stdout(
      "ExportString[LocatorPane[{0.2, 0.2}, \
       Show[Plot[0, {t, 0, 1}, Epilog -> {Text[\"readout\", {0.5, 0.5}]}], \
       Plot[x, {x, 0, 1}]]], \"SVG\"]",
    )
    .unwrap();
    assert!(r.result.contains("readout"), "Epilog text was dropped");
  }

  /// A `Transparent` entry of `PlotStyle` hides its curve, and a
  /// `Transparent`-styled epilog label is drawn with zero fill opacity —
  /// the placeholder idiom `If[flag, curve, Transparent]` relies on both.
  #[test]
  fn test_transparent_plot_style_and_epilog_text_are_invisible() {
    clear_state();
    let r = interpret_with_stdout(
      "ExportString[Plot[{x, 2 x}, {x, 0, 1}, \
       PlotStyle -> {Transparent, Blue}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(r.result.matches("<polyline").count(), 1);
    assert!(r.result.contains("#0000FF"));
    let r = interpret_with_stdout(
      "ExportString[Plot[x, {x, 0, 1}, Epilog -> \
       {Inset[Style[\"w\", Transparent, 12], {0.5, 0.5}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      r.result.contains("fill-opacity=\"0.000\">w<"),
      "Transparent epilog text must not draw opaque"
    );
  }

  /// `EdgeForm` inside a `Plot` `Epilog` outlines filled shapes, and
  /// `EdgeForm[]` removes the outline again.
  #[test]
  fn test_plot_epilog_edgeform_outlines_shapes() {
    clear_state();
    let r = interpret_with_stdout(
      "ExportString[Plot[x, {x, 0, 1}, Epilog -> {EdgeForm[Directive[Thin, \
       Dashed, Blue]], LightGray, Rectangle[{0, 0}, {1, 1}], \
       Disk[{0.5, 0.5}, 0.1]}], \"SVG\"]",
    )
    .unwrap();
    assert!(r.result.contains("stroke=\"rgb(0,0,255)\""));
    assert!(r.result.contains("stroke-dasharray"));
    let r = interpret_with_stdout(
      "ExportString[Plot[x, {x, 0, 1}, Epilog -> {EdgeForm[Blue], \
       EdgeForm[], Polygon[{{0, 0}, {1, 0}, {1, 1}}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(!r.result.contains("<polygon fill=\"rgb(0,0,0)\" stroke"));
  }

  /// A `TabView` tab that is a `Dynamic[Module[…, plot]]` (held, so it only
  /// *computes* a picture) shows that picture, not the symbolic call.
  #[test]
  fn test_tabview_dynamic_computed_plot_tab_is_drawn() {
    clear_state();
    let r = interpret_with_stdout(
      "TabView[<|\"a\" -> 1, \"b\" -> Dynamic[Module[{u = 2}, \
       ListLinePlot[{1, u, 3}, ImageSize -> 310]]]|>, 2]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    assert!(svg.starts_with("<svg width=\"310\""));
  }

  /// A `TabView` pane can also be given in the front end's own `{key,
  /// label -> content}` "Tabs" layout-tool form — a 2-element `List`
  /// pairing an explicit numeric key with a `label -> content` rule —
  /// rather than the hand-written `label -> content` form or the chained
  /// `key -> label -> content` form. This must still unwrap to its
  /// `content` rather than falling back to treating the raw `{key, label
  /// -> content}` list itself as "the pane", which would leave whichever
  /// pane was evaluated last in the capture buffer instead — the same bug
  /// `test_tabview_shows_first_tab_not_last_evaluated` covers for the
  /// plain form.
  #[test]
  fn test_tabview_list_key_form_shows_first_tab_not_last_evaluated() {
    clear_state();
    let r = interpret_with_stdout(
      "TabView[{{1, \"first\" -> Plot[Sin[x], {x, 0, 4}, ImageSize -> 320]}, \
       {2, \"second\" -> Plot[Cos[x], {x, 0, 4}, ImageSize -> 480]}}]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    assert!(
      svg.starts_with("<svg width=\"320\""),
      "expected the first tab's plot (320 wide), got: {}",
      &svg[..svg.len().min(80)]
    );
  }

  /// The same `{key, label -> content}` form, but with an explicit
  /// selector naming the *second* pane by its key rather than its
  /// position — `selected_tabview_pane` must match on the key inside the
  /// list, not only fall back to 1-based position (which would pick the
  /// wrong pane whenever a key and its position disagree).
  #[test]
  fn test_tabview_list_key_form_selector_matches_explicit_key() {
    clear_state();
    let r = interpret_with_stdout(
      "which = 2;\n\
       TabView[{{1, \"first\" -> Plot[Sin[x], {x, 0, 4}, ImageSize -> 320]}, \
       {2, \"second\" -> Plot[Cos[x], {x, 0, 4}, ImageSize -> 480]}}, \
       Dynamic[which]]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    assert!(
      svg.starts_with("<svg width=\"480\""),
      "expected the selected key-2 pane's plot (480 wide), got: {}",
      &svg[..svg.len().min(80)]
    );
  }

  /// The same holds across the statements of one cell: the value of the
  /// last statement is what gets displayed.
  #[test]
  fn test_displayed_graphic_is_the_last_statements_value() {
    clear_state();
    let r = interpret_with_stdout(
      "p1 = Plot[Sin[x], {x, 0, 4}, ImageSize -> 320];\n\
       p2 = Plot[Cos[x], {x, 0, 4}, ImageSize -> 480];\n\
       p1",
    )
    .unwrap();
    let svg = r.graphics.expect("expected graphics output");
    assert!(
      svg.starts_with("<svg width=\"320\""),
      "expected the referenced plot (320 wide), got: {}",
      &svg[..svg.len().min(80)]
    );
  }

  /// A Demonstration idiom draws flow-direction arrows along a curve with
  /// `Plot[…, PlotStyle -> {..., Arrowheads[…]}] /. Line -> Arrow`. The
  /// `ReplaceAll` forces the plot to re-render from its remembered
  /// primitives instead of reusing the picture `Plot` already drew, and
  /// that re-render used to lose the plot's own aspect ratio (`Plot`
  /// derives it from `ImageSize` directly rather than storing an
  /// `AspectRatio` option) and fit the generic `Graphics[...]` bounding box
  /// of the primitives instead — which an `Arrow`'s head geometry can throw
  /// wildly off. Independently written, not copied from any specific
  /// Demonstration.
  #[test]
  fn test_line_to_arrow_replacement_keeps_plot_aspect_ratio() {
    clear_state();
    let baseline = interpret(
      "ExportString[Plot[Sin[x], {x, 0, 10}, ImageSize -> 380], \"SVG\"]",
    )
    .unwrap();
    let baseline_height = svg_root_height(&baseline);

    let arrowed = interpret(
      "ExportString[Plot[{Sin[x], Cos[x]}, {x, 0, 10}, \
         PlotStyle -> {{Red, Arrowheads[ConstantArray[0.04, 5]]}, \
                        {Blue, Arrowheads[ConstantArray[0.04, 5]]}}, \
         ImageSize -> 380] /. Line -> Arrow, \"SVG\"]",
    )
    .unwrap();
    let arrowed_height = svg_root_height(&arrowed);

    // WL keeps the height exactly (227 for both), though Woxi draws the
    // replaced picture with the Graphics renderer.
    assert!(
      arrowed_height == baseline_height,
      "Line -> Arrow replacement changed the plot's height: {arrowed_height} \
       vs baseline {baseline_height}"
    );
  }

  /// `EdgeForm[…]` in `PlotStyle` stays a directive of the curve, so a
  /// curve turned into a filled shape with `/. Line -> Polygon` is outlined
  /// by it, in a `Directive`, a directive list or bare.
  #[test]
  fn test_plot_style_edge_form_outlines_polygon() {
    clear_state();
    for style in [
      "Directive[{EdgeForm[Black], LightOrange}]",
      "Directive[EdgeForm[Black], LightOrange]",
      "{EdgeForm[Black], LightOrange}",
      "EdgeForm[Black]",
    ] {
      let code = format!(
        "Cases[First[PolarPlot[1 + Cos[t]^2, {{t, 0, 2 Pi}}, \
         PlotStyle -> {style}] /. Line -> Polygon], _EdgeForm, Infinity]"
      );
      assert_eq!(interpret(&code).unwrap(), "{EdgeForm[GrayLevel[0]]}");
      let svg = interpret(&format!(
        "ExportString[Plot[x^2, {{x, -1, 1}}, PlotStyle -> {style}] \
         /. Line -> Polygon, \"SVG\"]"
      ))
      .unwrap();
      let polygon = svg.split("<polygon").nth(1).expect("expected a polygon");
      let polygon = &polygon[..polygon.find('>').unwrap()];
      assert!(
        polygon.contains("stroke=\"rgb(0,0,0)\""),
        "{style}: polygon not outlined: {polygon}"
      );
    }
  }

  /// Each curve keeps its own `EdgeForm`; one without resets an earlier
  /// curve's, so the edge does not carry over to it.
  #[test]
  fn test_plot_style_edge_form_per_curve() {
    clear_state();
    assert_eq!(
      interpret(
        "Cases[First[Plot[{x, 2 x}, {x, 0, 1}, \
         PlotStyle -> {EdgeForm[Blue], Red}] /. Line -> Polygon], \
         _EdgeForm, Infinity]"
      )
      .unwrap(),
      "{EdgeForm[RGBColor[0, 0, 1]], EdgeForm[]}"
    );
  }

  /// `PlotLabels` draws each label after its curve's right-hand end and
  /// widens the picture to make room; `None` leaves a curve unlabeled.
  #[test]
  fn test_plot_labels_drawn_after_curve_ends() {
    clear_state();
    let plain =
      interpret("ExportString[Plot[{x, x^2}, {x, 0, 2}], \"SVG\"]").unwrap();
    let labeled = interpret(
      "ExportString[Plot[{x, x^2}, {x, 0, 2}, \
         PlotLabels -> {\"alpha\", None}], \"SVG\"]",
    )
    .unwrap();
    assert!(labeled.contains(">alpha</text>"), "label missing");
    assert!(!plain.contains(">alpha</text>"));
    assert_eq!(labeled.matches(">alpha</text>").count(), 1);
  }

  /// A `PlotLabel` wider than the picture shrinks to fit instead of being
  /// clipped at both edges; a short one keeps the default title size.
  #[test]
  fn test_plot_label_wider_than_image_shrinks_to_fit() {
    clear_state();
    let title_font = |label: &str| -> f64 {
      let svg = interpret(&format!(
        "ExportString[Plot[x, {{x, 0, 1}}, ImageSize -> {{300, 150}}, \
           PlotLabel -> {label}], \"SVG\"]"
      ))
      .unwrap();
      let tag = svg
        .lines()
        .find(|l| {
          l.contains("text-anchor=\"middle\"")
            && l.contains(label_marker(label))
        })
        .expect("title text missing");
      let after = tag.split("font-size=\"").nth(1).unwrap();
      after.split('"').next().unwrap().parse().unwrap()
    };
    fn label_marker(label: &str) -> &str {
      if label.contains("Standard") {
        "Standard"
      } else {
        "Short"
      }
    }
    let long = title_font(
      "Row[{\"Skew Normal Density Function \", \" and \", \
         \"Standard Normal Density Function\"}]",
    );
    let short = title_font("\"Short\"");
    assert!(
      long < short,
      "long title {long} should be smaller than {short}"
    );
    assert!(long * 0.52 * 65.0 <= 5000.0, "title still wider than image");
  }

  /// A user function that applies a list-valued argument stays unevaluated
  /// while `x` is symbolic (the `If` can't decide), yet yields a list at
  /// every sample — one curve per element, like a literal `{f, g}`.
  #[test]
  fn test_plot_list_valued_user_function_draws_one_curve_per_element() {
    clear_state();
    let svg = interpret(
      "h[x_, a_] := If[x == 1., 0., a x]; \
       ExportString[Plot[h[x, {1, 2, 3}], {x, 0., 1.}], \"SVG\"]",
    )
    .unwrap();
    let literal =
      interpret("ExportString[Plot[{x, 2 x, 3 x}, {x, 0., 1.}], \"SVG\"]")
        .unwrap();
    assert_eq!(
      svg.matches("<polyline").count(),
      literal.matches("<polyline").count()
    );
    assert!(svg.matches("<polyline").count() >= 3);
  }

  /// Extract the outermost `<svg width="…" height="…"` pair as an `f64`.
  fn svg_root_height(svg: &str) -> f64 {
    let after = svg.split("height=\"").nth(1).expect("no height attribute");
    let digits: String = after.chars().take_while(|c| *c != '"').collect();
    digits.parse().expect("height is not a number")
  }

  /// A Demonstration idiom wraps a Manipulate body's live picture in
  /// `EventHandler[Style[Dynamic[graphic], opts], "MouseClicked" :> action]`
  /// so clicking the picture toggles some state. Woxi's visual hosts don't
  /// wire the click itself through to `MousePosition`, but the picture must
  /// still render — before this fix, an unrecognized `EventHandler[…]` head
  /// fell all the way through the display pipeline unresolved and the cell
  /// showed its raw source text instead of the graphic. Independently
  /// written, not copied from any specific Demonstration.
  #[test]
  fn test_event_handler_wrapped_dynamic_graphic_still_renders() {
    clear_state();
    let r = interpret_with_stdout(
      "EventHandler[\
         Style[Dynamic[Graphics[{Blue, Disk[]}]], \
           DynamicEvaluationTimeout -> 20], \
         \"MouseClicked\" :> Null\
       ]",
    )
    .unwrap();
    let svg = r.graphics.expect(
      "expected the wrapped graphic to render instead of the raw \
       EventHandler[...] source echo",
    );
    assert!(svg.contains("<svg"));
  }

  /// The same click-to-edit idiom, but with the `EventHandler`s nested as
  /// items of a `Column` inside a `Grid` cell (a puzzle board with a digit
  /// picker below it). Each nested handler must draw its content — the
  /// board graphic and the picker grid — not its source text.
  #[test]
  fn test_event_handler_items_in_column_in_grid_render() {
    clear_state();
    let r = interpret_with_stdout(
      "Grid[{{Column[{\
         EventHandler[Dynamic[Graphics[{Red, Rectangle[]}]], \
           \"MouseClicked\" :> Null], \
         EventHandler[Grid[{{1, 2, 3}}, Frame -> All], \
           \"MouseClicked\" :> Null]}]}}]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected a rendered layout");
    assert!(!svg.contains("EventHandler"), "raw source leaked: {svg}");
    assert!(!svg.contains("MouseClicked"), "raw source leaked: {svg}");
  }

  /// Script/CLI mode keeps EventHandler's canonical symbolic form, matching
  /// wolframscript run without a front end — only Woxi's visual hosts
  /// (Playground, Studio) release it to show the wrapped content.
  #[test]
  fn event_handler_stays_symbolic_in_script_mode() {
    clear_state();
    assert_eq!(
      interpret("EventHandler[Graphics[{Circle[]}], \"MouseClicked\" :> 1]")
        .unwrap(),
      "EventHandler[-Graphics-, MouseClicked :> 1]"
    );
  }

  #[test]
  fn test_export_graphic_does_not_render_inline() {
    // Exporting a graphic (e.g. BarChart) to a file writes the file and
    // returns the filename; it must NOT also surface the chart as inline
    // graphics in visual frontends (playground, woxi-studio). Evaluating the
    // second argument populates the capture buffer, so Export has to drop that
    // entry.
    clear_state();
    let path = temp_file("woxi_test_export_barchart.svg");
    let code = format!("Export[\"{path}\", BarChart[{{5, 8, 3, 9, 6, 4, 7}}]]");
    let r = interpret_with_stdout(&code).unwrap();
    assert_eq!(r.result, path);
    assert!(
      r.graphics.is_none(),
      "Export should not surface inline graphics, got:\n{:?}",
      r.graphics
    );
    // The file itself must still contain the rendered chart.
    let written = std::fs::read_to_string(&path).unwrap();
    assert!(written.contains("<svg"), "exported file should be an SVG");
    std::fs::remove_file(&path).ok();
  }

  #[test]
  fn test_piechart_chartstyle_and_chartlabels() {
    // Regression: PieChart must honor `ChartStyle` (per-slice fill colors,
    // keyed by data index) and `ChartLabels` (text drawn on each wedge).
    clear_state();
    let svg = interpret_with_stdout(
      "PieChart[{1, 2, 3, 4}, \
       ChartStyle -> {Pink, LightBlue, LightGreen, LightOrange}, \
       ChartLabels -> {\"one\", \"two\", \"three\", \"four\"}]",
    )
    .unwrap()
    .graphics
    .expect("PieChart should produce a graphics SVG");
    // ChartStyle colors, one per data index (Pink, LightBlue, LightGreen,
    // LightOrange). The default PLOT_COLORS palette must not appear.
    for rgb in [
      "rgb(255,128,128)", // Pink
      "rgb(222,240,255)", // LightBlue
      "rgb(224,255,224)", // LightGreen
      "rgb(255,230,204)", // LightOrange
    ] {
      assert!(
        svg.contains(rgb),
        "PieChart SVG missing ChartStyle color {rgb}:\n{svg}"
      );
    }
    // ChartLabels rendered as wedge text.
    for label in ["one", "two", "three", "four"] {
      assert!(
        svg.contains(&format!(">{label}</text>")),
        "PieChart SVG missing ChartLabels text `{label}`:\n{svg}"
      );
    }
  }

  #[test]
  fn test_piechart_input_order_and_black_border() {
    // Regression: PieChart draws slices in the order given by the value
    // array (no smallest-to-largest sorting) and every wedge has a black
    // border by default, matching wolframscript (EdgeForm GrayLevel[0]).
    clear_state();
    let svg = interpret_with_stdout("PieChart[{30, 20, 10}]")
      .unwrap()
      .graphics
      .expect("PieChart should produce a graphics SVG");
    // Borders must be black, never white.
    assert!(
      !svg.contains("stroke=\"white\""),
      "PieChart wedges must use a black border:\n{svg}"
    );
    assert!(
      svg.contains("stroke=\"black\""),
      "PieChart wedges must use a black border:\n{svg}"
    );
    // Slices appear in input order: the first `<title>` is 30, then 20, 10.
    let order: Vec<&str> = svg
      .match_indices("<title>")
      .map(|(i, _)| {
        let rest = &svg[i + "<title>".len()..];
        &rest[..rest.find("</title>").unwrap()]
      })
      .collect();
    assert_eq!(
      order,
      vec!["30", "20", "10"],
      "PieChart slices must follow the input value order:\n{svg}"
    );
  }

  #[test]
  fn test_show_barchart_keeps_chart_labels_and_frame_ticks() {
    // Regression: `Show` rebuilt a BarChart without its ChartLabels and
    // FrameTicks/Ticks options, drawing numeric ticks instead of labels.
    clear_state();
    let shown = |options: &str| {
      interpret_with_stdout(&format!(
        "Show[BarChart[{{1, 2}}, ChartLabels -> {{\"Aa\", \"Bb\"}}, \
         Frame -> True{options}], Graphics[Text[\"Cc\", {{0.5, 0.9}}]]]"
      ))
      .unwrap()
      .graphics
      .expect("Show should produce graphics")
    };
    let svg = shown("");
    for label in ["Aa", "Bb", "Cc"] {
      assert!(svg.contains(&format!(">{label}</text>")), "missing {label}");
    }
    // Only the value axis is numbered: its 1.5 appears once.
    assert_eq!(svg.matches(">1.5</text>").count(), 1, "{svg}");
    // The chart labels are the category axis' tick labels: without frame
    // ticks neither they nor numbers are drawn.
    let svg = shown(", Ticks -> None, FrameTicks -> None");
    assert!(svg.contains(">Cc</text>"), "missing Cc");
    for label in ["Aa", "Bb", "1.5"] {
      assert!(!svg.contains(&format!(">{label}</text>")), "{label} drawn");
    }
  }

  #[test]
  fn test_piechart_plotlabel_string() {
    // Regression: PieChart silently ignored PlotLabel (unlike Plot/BarChart).
    clear_state();
    let with_label =
      interpret_with_stdout("PieChart[{1, 2, 3}, PlotLabel -> \"Split\"]")
        .unwrap()
        .graphics
        .expect("PieChart should produce a graphics SVG");
    assert!(
      with_label.contains(">Split</text>"),
      "PieChart SVG missing PlotLabel text:\n{with_label}"
    );

    // The frame grows taller to fit the label, while an unlabeled chart
    // keeps its default square size.
    clear_state();
    let without_label = interpret_with_stdout("PieChart[{1, 2, 3}]")
      .unwrap()
      .graphics
      .expect("PieChart should produce a graphics SVG");
    let height_of = |svg: &str| -> u32 {
      let start = svg.find("height=\"").unwrap() + "height=\"".len();
      let rest = &svg[start..];
      rest[..rest.find('"').unwrap()].parse().unwrap()
    };
    assert!(
      height_of(&with_label) > height_of(&without_label),
      "PieChart with a PlotLabel must reserve extra headroom:\nlabeled: {with_label}\nunlabeled: {without_label}"
    );
  }

  #[test]
  fn test_piechart_plotlabel_grid_stacks_lines() {
    // Regression: a Grid/Column PlotLabel (as Demonstrations commonly build,
    // e.g. a two-row table of names and computed values) stacks its rows as
    // separate lines above the pie, matching Plot/BarChart.
    clear_state();
    let svg = interpret_with_stdout(
      "PieChart[{1, 2}, PlotLabel -> Grid[{{\"A\", \"B\"}, {1, 2}}]]",
    )
    .unwrap()
    .graphics
    .expect("PieChart should produce a graphics SVG");
    assert!(
      svg.contains(">A B<"),
      "PieChart SVG missing first PlotLabel line:\n{svg}"
    );
    assert!(
      svg.contains("<tspan") && svg.contains(">1 2</tspan>"),
      "PieChart SVG missing stacked second PlotLabel line:\n{svg}"
    );
  }

  #[test]
  fn test_listplot_plotlabel_row_with_newline_stacks_lines() {
    // Regression: a `PlotLabel` built as `Row[{…, "\n", …}]` (a Demonstration
    // title with an explicit line break, optionally under `Text[Style[…]]`)
    // collapsed onto one line, because an SVG `<text>` ignores a raw newline.
    // Each line is now its own tspan, growing upward like a Column title.
    for label in [
      "Row[{\"first \", Subscript[p, 1][x], \"\\n\", \"second\"}]",
      "Text[Style[TraditionalForm[Row[{\"first \", Subscript[p, 1][x], \"\\n\", \"second\"}]], 12]]",
    ] {
      clear_state();
      let svg = interpret_with_stdout(&format!(
        "ListPlot[{{1, 2, 3}}, Joined -> True, PlotLabel -> {label}]"
      ))
      .unwrap()
      .graphics
      .expect("ListPlot should produce a graphics SVG");
      assert!(
        svg.contains("<tspan x=") && svg.contains(">second</tspan>"),
        "second PlotLabel line must be its own tspan for {label}:\n{svg}"
      );
      assert!(
        !svg.contains("\nsecond"),
        "no raw newline may remain in the label for {label}:\n{svg}"
      );
    }
  }

  #[test]
  fn test_graphics_text_stringform_and_nested_text_labels() {
    // Regression: a `Text` primitive whose label is a styled `StringForm`
    // (with a `NumberForm` argument and inline box notation in the template)
    // or a nested `Text[Row[…]]` leaked its wrapper source into the picture.
    clear_state();
    let svg = interpret_with_stdout(
      "Graphics[{Text[Style[StringForm[\"\\!\\(\\*OverscriptBox[\\(C\\), \\(^\\)]\\) = ``/`` = ``\", 93, 100, NumberForm[N[93/100], {5, 3}]], FontSize -> 10], {0, 0}], Text[Style[Text[Row[{\"p\", \"-values\"}]], Red], {0, 1}]}]",
    )
    .unwrap()
    .graphics
    .expect("Graphics should produce an SVG");
    assert!(svg.contains(">C\u{302} = 93/100 = 0.930<"), "{svg}");
    assert!(svg.contains(">p-values<"), "{svg}");
    assert!(
      !svg.contains("StringForm") && !svg.contains("NumberForm"),
      "{svg}"
    );
    assert!(!svg.contains("Text["), "{svg}");
  }

  #[test]
  fn test_graphics_text_traditionalform_of_row_and_column_layouts() {
    // Regression: `Text[TraditionalForm[Column[{Row[…], …}]]]` drew the
    // layout's call source (`Column({…})`) instead of its typeset lines.
    clear_state();
    let svg = interpret_with_stdout(
      "Graphics[Text[Style[Text[TraditionalForm[Column[{Row[{\"\u{2203}\", y, \" such that \", y >= 0}], Row[{\"done\"}]}]]], 18]]]",
    )
    .unwrap()
    .graphics
    .expect("Graphics should produce an SVG");
    assert!(svg.contains("\u{2203}y such that y \u{2265} 0"), "{svg}");
    assert!(svg.contains(">done<"), "{svg}");
    assert!(!svg.contains("Column") && !svg.contains("Row"), "{svg}");
  }

  #[test]
  fn test_graphics_plotlabel_stringform_substitutes_placeholders() {
    // Regression: `PlotLabel -> StringForm["…", args]` (the "Paths inside a
    // Polygon" Demonstration's `PlotLabel -> StringForm["Path distance =
    // ``", …]` idiom) leaked the literal `StringForm[…]` wrapper into the
    // graphic instead of substituting its placeholders. `Print`/`ToString`
    // are unaffected — wolframscript itself only substitutes `StringForm`
    // when it is explicitly typeset (a front end, or `ToString`), and a
    // graphic's label is exactly that.
    clear_state();
    let svg = interpret_with_stdout(
      "Graphics[{Circle[]}, PlotLabel -> StringForm[\"d = ``\", 3.14]]",
    )
    .unwrap()
    .graphics
    .expect("Graphics should produce an SVG");
    assert!(
      svg.contains(">d = 3.14<"),
      "PlotLabel must substitute the StringForm placeholder:\n{svg}"
    );
    assert!(
      !svg.contains("StringForm["),
      "PlotLabel must not leak the literal StringForm wrapper:\n{svg}"
    );

    // A substituted argument still typesets through the label's own
    // renderer — a NumberForm argument rounds/pads, and a symbolic power
    // still becomes a superscript tspan — instead of dropping to FullForm
    // text.
    clear_state();
    let svg_numberform = interpret_with_stdout(
      "Graphics[{Circle[]}, PlotLabel -> \
       StringForm[\"Path distance = ``\", NumberForm[3.14159, {9, 3}]]]",
    )
    .unwrap()
    .graphics
    .expect("Graphics should produce an SVG");
    assert!(
      svg_numberform.contains(">Path distance = 3.142<"),
      "NumberForm argument must render its rounded form, not FullForm text:\n{svg_numberform}"
    );

    clear_state();
    let svg_power = interpret_with_stdout(
      "Graphics[{Circle[]}, PlotLabel -> StringForm[\"area = ``\", x^2]]",
    )
    .unwrap()
    .graphics
    .expect("Graphics should produce an SVG");
    assert!(
      svg_power.contains("area = x<tspan baseline-shift=\"super\""),
      "Power argument must typeset as a superscript:\n{svg_power}"
    );

    // The template's own literal text still gets XML-escaped.
    clear_state();
    let svg_escaped = interpret_with_stdout(
      "Graphics[{Circle[]}, PlotLabel -> StringForm[\"a < b: ``\", 5]]",
    )
    .unwrap()
    .graphics
    .expect("Graphics should produce an SVG");
    assert!(
      svg_escaped.contains("a &lt; b: 5"),
      "PlotLabel template text must stay XML-escaped:\n{svg_escaped}"
    );

    // `Print`/`ToString` are unrelated call sites and must keep their
    // existing (wolframscript-verified) behavior.
    clear_state();
    let printed = interpret_with_stdout("Print[StringForm[\"Value: ``\", 5]]")
      .unwrap()
      .stdout;
    assert_eq!(
      printed.trim(),
      "StringForm[Value: ``, 5]",
      "Print must keep showing the literal StringForm wrapper"
    );
    clear_state();
    assert_eq!(
      interpret("ToString[StringForm[\"Value: ``\", 5]]").unwrap(),
      "Value: 5"
    );
  }

  /// `ToString` formats a `StringForm` nested anywhere in the expression
  /// (a list element, a call argument), as OutputForm displays it, not
  /// only one at the top level.
  #[test]
  fn to_string_fills_nested_string_forms() {
    clear_state();
    assert_eq!(
      interpret(
        "ToString[{{1, 2, 3}, {4, 5, 6}} /. {x_, y_, z_Integer} :> \
         StringForm[\"(``, ``, ``)\", x, y, z]]"
      )
      .unwrap(),
      "{(1, 2, 3), (4, 5, 6)}"
    );
    assert_eq!(
      interpret("ToString[f[StringForm[\"a``\", 3], x]]").unwrap(),
      "f[a3, x]"
    );
    assert_eq!(
      interpret("ToString[{StringForm[\"<``>\", StringForm[\"``!\", b]]}]")
        .unwrap(),
      "{<b!>}"
    );
  }

  #[test]
  fn test_plot3d_framed_plotlabel_typesets_content() {
    // Regression: Plot3D[…, PlotLabel -> Style[Framed[TraditionalForm[expr]],
    // …]] (the pattern the "Complex Exponential and Logarithm Functions"
    // Demonstration's Manipulate uses) printed the literal `Framed[…]`
    // wrapper text instead of typesetting the boxed content. The label is
    // typeset as a picture, so the frame's border is drawn around it.
    clear_state();
    let svg = interpret_with_stdout(
      "Plot3D[x + y, {x, -1, 1}, {y, -1, 1}, \
       PlotLabel -> Style[Framed[TraditionalForm[Re[Exp[z]]]], Blue]]",
    )
    .unwrap()
    .graphics
    .expect("Plot3D should produce a graphics SVG");
    assert!(
      !svg.contains("Framed["),
      "Framed PlotLabel must not leak its literal head:\n{svg}"
    );
    assert!(
      svg.contains(">Re<") && svg.contains(">(<"),
      "Framed PlotLabel should still typeset its content:\n{svg}"
    );
    assert!(
      svg.contains("<rect x=\"0.5\" y=\"0.5\""),
      "Framed PlotLabel should draw its frame:\n{svg}"
    );
  }

  #[test]
  fn test_framed_image_embeds_pixels_in_grid() {
    // Regression: a Framed image inside a Grid (the way a Manipulate shows
    // an image before and after processing) drew the `-Image (w×h)-`
    // placeholder text instead of the picture.
    clear_state();
    let svg = interpret_with_stdout(
      "Grid[{{Framed[Image[{{{1, 0, 0}, {0, 1, 0}}}, ImageSize -> 100], \
       FrameMargins -> 2]}}]",
    )
    .unwrap()
    .graphics
    .expect("Grid should produce a graphics SVG");
    assert!(
      svg.contains("<image") && svg.contains("data:image/png;base64"),
      "Framed image must embed its pixels:\n{svg}"
    );
    assert!(
      !svg.contains("-Image ("),
      "Framed image must not print the placeholder:\n{svg}"
    );
  }

  #[test]
  fn test_image_size_with_automatic_side_keeps_aspect_ratio() {
    // Regression: `ImageSize -> {w, Automatic}` on an `Image` was ignored,
    // so an inset picture drew at its pixel size instead of the requested
    // width (with the height following the aspect ratio).
    clear_state();
    let svg = interpret_with_stdout(
      "Graphics[Inset[Image[{{{1, 0, 0}, {0, 1, 0}}, {{0, 0, 1}, {1, 1, 1}}, \
       {{0, 0, 0}, {1, 0, 1}}, {{1, 1, 0}, {0, 1, 1}}}, \
       ImageSize -> {40, Automatic}], {0, 0}]]",
    )
    .unwrap()
    .graphics
    .expect("Inset image should produce a graphics SVG");
    assert!(
      svg.contains("width=\"40.00\" height=\"80.00\""),
      "Image must be shown at 40 x 80:\n{svg}"
    );
    let svg = interpret_with_stdout(
      "Graphics[Inset[Image[{{{1, 0, 0}, {0, 1, 0}}, {{0, 0, 1}, {1, 1, 1}}, \
       {{0, 0, 0}, {1, 0, 1}}, {{1, 1, 0}, {0, 1, 1}}}, \
       ImageSize -> {Automatic, 20}], {0, 0}]]",
    )
    .unwrap()
    .graphics
    .expect("Inset image should produce a graphics SVG");
    assert!(
      svg.contains("width=\"10.00\" height=\"20.00\""),
      "Image must be shown at 10 x 20:\n{svg}"
    );
  }

  #[test]
  fn test_show_merged_plot3d_keeps_per_surface_plotstyle() {
    // Regression: a Manipulate body that stacks several flat `Plot3D`
    // surfaces with an explicit per-surface `PlotStyle` list inside a
    // `Show[{…}]` (the shape a "sheets stacked along an axis" Demonstration
    // uses, e.g. one built from the Riemann surface of the logarithm) lost
    // the requested colors: merging `Plot3D`'s symbolic structure into
    // `Show` recolored every surface with the automatic height-based
    // rainbow instead of honoring `PlotStyle`.
    clear_state();
    let svg = interpret_with_stdout(
      "Show[{Plot3D[{-1, 0, 1}, {x, -2, 2}, {y, -2, 2}, \
       PlotStyle -> {{LightBlue}, {Yellow}, {LightBlue}}], \
       Graphics3D[{Thick, White, Line[{{0, 0, -1}, {2, 0, -1}}]}]}]",
    )
    .unwrap()
    .graphics
    .expect("Show should produce a graphics SVG");
    assert!(
      // LightBlue under the default colored lights, as wolframscript's
      // rasterization reads the flat sheets.
      svg.contains("rgb(231,207,169)"),
      "the two LightBlue surfaces must keep their PlotStyle color:\n{svg}"
    );
    assert!(
      svg.contains("rgb(255,220,0)"),
      "the Yellow surface must keep its PlotStyle color:\n{svg}"
    );
  }

  #[test]
  fn test_directive_with_single_list_argument_applies_its_styles() {
    // Regression: `Directive[{a, b, …}]` (one List argument, as
    // `ContourStyle -> Directive[{Thickness[...], RGBColor[...]}]` writes
    // it) silently applied no style at all — only the flat spelling
    // `Directive[a, b, …]` worked. `apply_directive` fell through its
    // `Expr::List` argument to the `_ => false` arm instead of recursing
    // into the list's items.
    clear_state();
    let svg = interpret_with_stdout(
      "Graphics[{Directive[{Thickness[.02], RGBColor[.25, .43, .82]}], \
       Circle[{0, 0}, 1]}]",
    )
    .unwrap()
    .graphics
    .expect("Graphics should produce a graphics SVG");
    assert!(
      svg.contains("rgb(64,110,209)"),
      "Directive[{{…}}] must apply its RGBColor:\n{svg}"
    );
    assert!(
      !svg.contains("rgb(0,0,0)"),
      "Directive[{{…}}] must not leave the circle black:\n{svg}"
    );
  }

  #[test]
  fn test_contour_plot_bar_legend_and_contour_labels() {
    // `PlotLegends -> Automatic` sets a color bar beside the picture
    // and `ContourLabels -> True` writes each level on its contour line.
    clear_state();
    let plain = interpret_with_stdout("ContourPlot[x y, {x, 0, 3}, {y, 0, 3}]")
      .unwrap()
      .graphics
      .expect("ContourPlot should produce a graphics SVG");
    let svg = interpret_with_stdout(
      "ContourPlot[x y, {x, 0, 3}, {y, 0, 3}, PlotLegends -> Automatic, \
       ContourLabels -> True]",
    )
    .unwrap()
    .graphics
    .expect("ContourPlot should produce a graphics SVG");
    assert!(plain.starts_with("<svg width=\"360\""), "{plain}");
    assert!(
      svg.starts_with("<svg width=\"423\""),
      "legend widens: {svg}"
    );
    assert!(
      svg.matches("<text").count() > plain.matches("<text").count() + 8,
      "legend ticks and contour labels add text:\n{svg}"
    );
    assert!(
      svg.contains("paint-order=\"stroke\""),
      "contour labels: {svg}"
    );
  }

  #[test]
  fn test_contour_plot_automatic_contour_labels_draw_no_text() {
    // `ContourLabels -> Automatic` (the default) only shows the levels as
    // hover tooltips, so it draws exactly what the default plot draws;
    // `All` writes visible labels like `True`.
    clear_state();
    let svg_of = |opts: &str| {
      interpret_with_stdout(&format!(
        "ContourPlot[x^2 - y, {{x, -1, 1}}, {{y, -1, 1}}{opts}]"
      ))
      .unwrap()
      .graphics
      .expect("ContourPlot should produce a graphics SVG")
    };
    let plain = svg_of("");
    let automatic = svg_of(", ContourLabels -> Automatic");
    assert_eq!(
      automatic.matches("<text").count(),
      plain.matches("<text").count(),
      "{automatic}"
    );
    assert!(!automatic.contains("paint-order=\"stroke\""), "{automatic}");
    let all = svg_of(", ContourLabels -> All");
    assert!(all.contains("paint-order=\"stroke\""), "{all}");
  }

  #[test]
  fn test_show_keeps_contour_labels_of_contour_plot() {
    // The level labels of `ContourLabels -> True` are part of the plot, so
    // layering other graphics over it with `Show` must not lose them.
    clear_state();
    let svg = interpret_with_stdout(
      "Show[ContourPlot[x y, {x, 0, 3}, {y, 0, 3}, ContourLabels -> True], \
       Graphics[{Red, Rectangle[{0, 0}, {1, 1}]}]]",
    )
    .unwrap()
    .graphics
    .expect("Show should produce a graphics SVG");
    let plain = interpret_with_stdout(
      "Show[ContourPlot[x y, {x, 0, 3}, {y, 0, 3}], \
       Graphics[{Red, Rectangle[{0, 0}, {1, 1}]}]]",
    )
    .unwrap()
    .graphics
    .expect("Show should produce a graphics SVG");
    assert!(
      svg.matches("<text").count() > plain.matches("<text").count(),
      "contour labels must survive Show:\n{svg}"
    );
  }

  #[test]
  fn test_unshaded_contour_plot_keeps_sampled_domain_as_plot_range() {
    // Regression: a `ContourPlot` without shading has only its curves as
    // geometry, so its range (and that of a `Show` built on it) shrank to
    // the curves instead of the `{x, …}`/`{y, …}` region that was sampled.
    clear_state();
    assert_eq!(
      interpret(
        "PlotRange[ContourPlot[x^2 - y, {x, -1, 1}, {y, -3, 3}, \
         Contours -> {0}, ContourShading -> False]]"
      )
      .unwrap(),
      "{{-1., 1.}, {-3., 3.}}"
    );
    assert_eq!(
      interpret(
        "PlotRange[Show[ContourPlot[x - y^2, {x, -2, 5}, {y, -4, 4}, \
         Contours -> {0}, ContourShading -> False], \
         Graphics[Point[{0, 0}]]]]"
      )
      .unwrap(),
      "{{-2., 5.}, {-4., 4.}}"
    );
  }

  #[test]
  fn test_contour_plot_equation_keeps_sampled_domain_as_plot_range() {
    clear_state();
    assert_eq!(
      interpret("PlotRange[ContourPlot[x^2 == y, {x, -1, 1}, {y, -3, 3}]]")
        .unwrap(),
      "{{-1., 1.}, {-3., 3.}}"
    );
    assert_eq!(
      interpret(
        "PlotRange[Show[ContourPlot[x^2 == y, {x, -1, 1}, {y, -3, 3}], \
         Graphics[Point[{0, 0}]]]]"
      )
      .unwrap(),
      "{{-1., 1.}, {-3., 3.}}"
    );
  }

  #[test]
  fn test_plot_range_reads_graphics_option_list() {
    clear_state();
    assert_eq!(
      interpret(
        "PlotRange[Graphics[Point[{0, 0}], {PlotRange -> {{0, 1}, {0, 2}}}]]"
      )
      .unwrap(),
      "{{0., 1.}, {0., 2.}}"
    );
  }

  #[test]
  fn test_show_contour_plot_with_directive_list_contour_style() {
    // Regression: `Show[ContourPlot[…], Graphics[…]]` where the
    // ContourPlot's `ContourStyle` is a `Directive[{…}]` (single List
    // argument) lost its color once merged — the contour lines rendered
    // black instead of the requested color. `ContourPlot`'s symbolic
    // `structure` embeds the ContourStyle directive verbatim, so the same
    // `Directive[{…}]` parsing gap dropped it there too.
    clear_state();
    let svg = interpret_with_stdout(
      "Show[ContourPlot[x^2 + y^2, {x, -2, 2}, {y, -2, 2}, \
       ContourStyle -> Directive[{Thickness[.01], RGBColor[.25, .43, .82]}], \
       ContourShading -> None, Axes -> False, Frame -> False], \
       Graphics[{Black, Circle[{0, 0}, .2]}]]",
    )
    .unwrap()
    .graphics
    .expect("Show should produce a graphics SVG");
    assert!(
      svg.contains("rgb(64,110,209)"),
      "merged ContourPlot must keep its Directive[{{…}}] ContourStyle color:\n{svg}"
    );
  }

  #[test]
  fn test_show_contour_plot_keeps_per_level_contour_styles() {
    // Regression: the symbolic form of a ContourPlot listed every
    // `ContourStyle` entry before all the lines, so once merged by `Show`
    // every contour took the last entry's color instead of its own. Each
    // entry now leads the lines of the levels it styles (cycling).
    clear_state();
    assert_eq!(
      interpret(
        "Cases[ContourPlot[x, {x, 0, 1}, {y, 0, 1}, \
         Contours -> {0.25, 0.5, 0.75}, ContourShading -> None, \
         ContourStyle -> {Red, Blue}][[1]], \
         {c_RGBColor, l__Line} :> {c, Length[{l}]}, Infinity]"
      )
      .unwrap(),
      "{{RGBColor[1, 0, 0], 2}, {RGBColor[0, 0, 1], 1}}"
    );
    let svg = interpret_with_stdout(
      "Show[ContourPlot[x, {x, 0, 1}, {y, 0, 1}, Contours -> {0.25, 0.75}, \
       ContourShading -> None, ContourStyle -> {{Thick, Blue}, {Thick, Green}}], \
       Graphics[{Red, Point[{0.5, 0.5}]}]]",
    )
    .unwrap()
    .graphics
    .expect("Show should produce a graphics SVG");
    assert!(
      svg.contains("stroke=\"rgb(0,0,255)\""),
      "first contour must stay blue:\n{svg}"
    );
    assert!(
      svg.contains("stroke=\"rgb(0,255,0)\""),
      "second contour must stay green:\n{svg}"
    );
  }

  #[test]
  fn test_contour_plot_label_function() {
    // `ContourLabels -> f` labels each contour with `f[x, y, level]`.
    clear_state();
    assert_eq!(
      interpret(
        "Union[Cases[ContourPlot[x, {x, 0, 1}, {y, 0, 1}, Contours -> {0.5}, \
         ContourLabels -> (Text[2 #3, {#1, #2}] &)], \
         Text[t_, ___] :> t, Infinity]]"
      )
      .unwrap(),
      "{1.}"
    );
    // Both the plot itself and a `Show` of it draw the styled labels.
    for code in [
      "ContourPlot[x, {x, 0, 1}, {y, 0, 1}, Contours -> {0.5}, \
       ContourLabels -> (Style[Text[#3, {#1, #2}], Orange, 17] &)]",
      "Show[ContourPlot[x, {x, 0, 1}, {y, 0, 1}, Contours -> {0.5}, \
       ContourLabels -> (Style[Text[#3, {#1, #2}], Orange, 17] &)]]",
    ] {
      clear_state();
      let svg = interpret_with_stdout(code)
        .unwrap()
        .graphics
        .expect("ContourPlot should produce a graphics SVG");
      assert!(
        svg.contains("fill=\"rgb(255,128,0)\">0.5</text>"),
        "{code} must draw an orange label:\n{svg}"
      );
    }
  }

  #[test]
  fn test_contour_plot_equations_use_per_contour_styles() {
    // Regression: `ContourStyle -> {{Black, Thick}, {Red, Thick}}` on an
    // equation-form ContourPlot styled every curve alike (the last entry);
    // each entry must instead style its own equation's curve.
    clear_state();
    let svg = interpret_with_stdout(
      "ContourPlot[{x == y, x^2 + y^2 == 1}, {x, -1, 1}, {y, -1, 1}, \
       ContourStyle -> {{Black, Thick}, {Red, Thick}}]",
    )
    .unwrap()
    .graphics
    .expect("ContourPlot should produce a graphics SVG");
    assert!(
      svg.contains("stroke=\"rgb(0,0,0)\" stroke-width=\"20.0\""),
      "first equation must be black:\n{svg}"
    );
    assert!(
      svg.contains("stroke=\"rgb(255,0,0)\" stroke-width=\"20.0\""),
      "second equation must be red:\n{svg}"
    );
  }

  #[test]
  fn test_contour_plot_equations_use_per_contour_directives() {
    // Regression: `ContourStyle -> {Directive[…], Directive[…]}` on an
    // equation-form ContourPlot styled every curve alike (the default
    // gray); each Directive must style its own equation's curve, and a
    // `Dashed` inside it must draw a dashed line.
    clear_state();
    let svg = interpret_with_stdout(
      "ContourPlot[{x == y, x^2 + y^2 == 1}, {x, -1, 1}, {y, -1, 1}, \
       ContourStyle -> {Directive[Red, Thick, Dashed], \
       Directive[Blue, Thick]}]",
    )
    .unwrap()
    .graphics
    .expect("ContourPlot should produce a graphics SVG");
    assert!(
      svg.contains(
        "stroke=\"rgb(255,0,0)\" stroke-width=\"20.0\" stroke-dasharray="
      ),
      "first equation must be a dashed red line:\n{svg}"
    );
    assert!(
      svg.contains(
        "stroke=\"rgb(0,0,255)\" stroke-width=\"20.0\" stroke-linecap"
      ),
      "second equation must be a solid blue line:\n{svg}"
    );
  }

  #[test]
  fn test_column_with_nested_tableform_renders_as_graphics() {
    // In visual mode (playground / woxi-studio), a Column containing a
    // TableForm must pre-render the table as a sub-SVG instead of falling
    // back to the literal `TableForm[…]` text echo.
    clear_state();
    let r =
      interpret_with_stdout("Column[{\"hello\", TableForm[{{1, 2}, {3, 4}}]}]")
        .unwrap();
    let svg = r.graphics.expect("Column should produce a graphics SVG");
    // A nested <svg> child is the marker that the TableForm got embedded
    // as a sub-SVG (vs. being stringified as plain text).
    assert!(
      svg.matches("<svg").count() >= 2,
      "Column SVG should embed the TableForm as a nested <svg>:\n{svg}"
    );
    // The text item is still rendered as a <text> element.
    assert!(
      svg.contains(">hello<"),
      "Column SVG missing text item:\n{svg}"
    );
    // The fall-back stringified table should NOT appear.
    assert!(
      !svg.contains("TableForm["),
      "Column SVG should not contain raw TableForm[…] text:\n{svg}"
    );
  }

  #[test]
  fn test_tableform_of_non_list_passes_through_to_wrapped_content() {
    // `TableForm[expr]` for a non-list `expr` is a pass-through in Wolfram:
    // expr displays exactly as it would on its own. A Manipulate body that
    // keeps whichever "screen" is on display in one variable and always
    // renders it `TableForm[display, …]` relies on this — most screens
    // (a title card, a caption panel, …) are plain layout constructs, not
    // tabular data, and only look right if TableForm just shows them
    // untouched. Regression: `tableform_grid_args` returns `None` for
    // non-list data (as designed — there's no grid to build), but the
    // caller treated that the same as "nothing rendered" and fell back to
    // the raw, unevaluated `TableForm[Framed[…], …]` source text instead of
    // rendering the wrapped `Framed[…]` picture.
    clear_state();
    let r = interpret_with_stdout(
      "TableForm[Framed[Pane[Text[Style[\"hi\", 24]]]], TableAlignments -> Center]",
    )
    .unwrap();
    let svg = r
      .graphics
      .expect("TableForm of a non-list Framed picture should still render");
    assert!(
      svg.contains(">hi<"),
      "the wrapped Framed/Pane/Text content must render:\n{svg}"
    );
    assert!(
      !svg.contains("TableForm["),
      "must not fall back to the raw TableForm[…] source text:\n{svg}"
    );
    assert!(
      !svg.contains("Framed["),
      "must not fall back to the raw Framed[…] source text either:\n{svg}"
    );
  }

  #[test]
  fn test_bare_button_in_column_renders_as_plate_not_source_text() {
    // A bare `Button[label, action]` drawn as a `Column`/`Row`/`Grid`/
    // `TableForm` item (not wrapped in `Inset[…]`, which already drew it as
    // a plate) fell back to printing its literal, unevaluated
    // `Button[100, Set[x, 1]]`-style source text instead of a button. A
    // Demonstration's clickable grid built with `Table[Button[…], …]`
    // relies on each generated cell drawing as a real button plate.
    clear_state();
    let r =
      interpret_with_stdout("Column[{Button[100, x = 1], Button[200, x = 2]}]")
        .unwrap();
    let svg = r.graphics.expect("Column of Buttons should render");
    assert!(
      !svg.contains("Button["),
      "must not fall back to raw Button[…] source text:\n{svg}"
    );
    assert!(
      svg.contains(">100<") && svg.contains(">200<"),
      "each button's label must appear on its plate:\n{svg}"
    );
    // The plate itself: a rounded rectangle behind the label.
    assert!(
      svg.matches("<rect").count() >= 2,
      "each button must draw as a plate (a <rect>), one per button:\n{svg}"
    );
  }

  /// The SVG `ExportString` gives for `code`.
  fn exported_svg(code: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
  }

  /// Whether `svg` sets the source text of a `head[…]` call, either as one
  /// string or typeset as boxes (the head a text node of its own).
  fn shows_source(svg: &str, head: &str) -> bool {
    svg.contains(&format!("{head}[")) || svg.contains(&format!(">{head}<"))
  }

  #[test]
  fn test_styled_tooltip_button_renders_as_button() {
    // `Style[Tooltip[Button[…], tip], …]` (also what a `Column` with a
    // `BaseStyle` makes of a tooltipped button item) printed the source
    // text of the `Tooltip` call instead of the button.
    for code in [
      "Style[Tooltip[Button[\"go\", x = 1], \"tip\"], Bold]",
      "Column[{Tooltip[Button[\"go\", x = 1], \"tip\"]}, BaseStyle -> Red]",
      "Row[{Tooltip[Button[\"go\", x = 1], \"tip\"], \"b\"}, BaseStyle -> Red]",
    ] {
      let svg = exported_svg(code);
      assert!(
        !shows_source(&svg, "Tooltip") && !shows_source(&svg, "Button"),
        "{code} must not fall back to source text:\n{svg}"
      );
      assert!(svg.contains(">go<"), "{code} must draw its label:\n{svg}");
      assert!(!svg.contains(">tip<"), "{code} must hide its tip:\n{svg}");
    }
  }

  #[test]
  fn test_nested_styled_button_renders_as_button() {
    // Nested `Style`s around a `Button` (a layout's `BaseStyle` inside a
    // styled grid) printed the button's source text.
    for code in [
      "Style[Style[Button[\"go\", x = 1], Red], Bold]",
      "Style[Column[{Button[\"go\", x = 1]}, BaseStyle -> Red], Bold]",
      "Column[{Style[Style[Button[\"go\", x = 1], Red], Bold]}]",
    ] {
      let svg = exported_svg(code);
      assert!(
        !shows_source(&svg, "Button"),
        "{code} must not fall back to source text:\n{svg}"
      );
      assert!(svg.contains(">go<"), "{code} must draw its label:\n{svg}");
    }
    // The innermost directive wins, as with nested `Style`s on text.
    let svg = exported_svg("Style[Style[Button[\"go\", x = 1], Red], Blue]");
    assert!(svg.contains("rgb(255,0,0)"), "inner Red must win:\n{svg}");
  }

  #[test]
  fn test_tooltip_button_in_narrow_pane_is_not_reflowed_as_text() {
    // A tooltipped button wider than a `{w, h}` pane, its tip a `Row` of a
    // list, was broken into lines as the source text of the `Tooltip` call.
    let svg = exported_svg(
      "Pane[Column[{Tooltip[Button[\"a very long label here\", x = 1], \
       Row[{\"a\", \"b\"}, \" \"]]}, BaseStyle -> Red], {50, 100}]",
    );
    assert!(
      !shows_source(&svg, "Tooltip") && !shows_source(&svg, "Button"),
      "must not fall back to source text:\n{svg}"
    );
    assert!(svg.contains(">a very long label here<"), "label:\n{svg}");
  }

  #[test]
  fn test_tooltip_export_shows_only_its_content() {
    // A static export has no hover, so `Tooltip[content, tip]` shows its
    // content alone, not the source text of the call.
    for code in [
      "Tooltip[\"go\", \"tip\"]",
      "Tooltip[Button[\"go\", x = 1], \"tip\"]",
      "Row[{Tooltip[\"go\", \"tip\"], \"b\"}]",
    ] {
      let svg = exported_svg(code);
      assert!(!shows_source(&svg, "Tooltip"), "{code}:\n{svg}");
      assert!(svg.contains(">go<"), "{code} must draw its content:\n{svg}");
      assert!(!svg.contains(">tip<"), "{code} must hide its tip:\n{svg}");
    }
  }

  #[test]
  fn test_button_appearance_none_string_draws_no_plate() {
    // `Appearance -> "None"` drops the plate just like `Appearance -> None`.
    let plate = |appearance: &str| {
      exported_svg(&format!(
        "Button[\"go\", x = 1, Appearance -> {appearance}]"
      ))
      .matches("<rect")
      .count()
    };
    assert_eq!(plate("\"None\""), plate("None"));
    assert!(plate("\"None\"") < plate("Automatic"));
  }

  #[test]
  fn test_frameless_button_label_measured_in_text_face() {
    // A frameless button's label is drawn in the proportional text face, so
    // its box is measured in that face, not the wider monospace one.
    let svg = exported_svg(
      "Button[\"a much longer label\", x = 1, Appearance -> None]",
    );
    let width: f64 = svg
      .split("width=\"")
      .nth(1)
      .and_then(|w| w.split('"').next())
      .and_then(|w| w.parse().ok())
      .unwrap();
    let mono = exported_svg(
      "Style[\"a much longer label\", FontFamily -> \"Atkinson Hyperlegible Mono\"]",
    );
    let mono_width: f64 = mono
      .split("width=\"")
      .nth(1)
      .and_then(|w| w.split('"').next())
      .and_then(|w| w.parse().ok())
      .unwrap();
    assert!(
      width < mono_width,
      "{width} vs monospace {mono_width}:\n{svg}"
    );
  }

  #[test]
  fn test_framed_fixed_size_pane_places_content_top_left() {
    // A `{w, h}` pane inside a `Panel`/`Framed` places its content at the
    // top left by default, as a pane on its own does.
    for code in [
      "Panel[Pane[Column[{\"a\", \"b\"}], {100, 100}]]",
      "Framed[Pane[Column[{\"a\", \"b\"}], {100, 100}]]",
    ] {
      let svg = exported_svg(code);
      assert!(
        svg.contains("<svg x=\"0.0\" y=\"0.0\""),
        "{code} must place its content at the top left:\n{svg}"
      );
    }
    let svg = exported_svg(
      "Panel[Pane[Column[{\"a\", \"b\"}], {100, 100}, Alignment -> Center]]",
    );
    assert!(
      !svg.contains("<svg x=\"0.0\" y=\"0.0\""),
      "an explicit Alignment still centers:\n{svg}"
    );
  }

  #[test]
  fn test_bare_trigger_in_layout_renders_as_play_button() {
    // A `Trigger[Dynamic[v], {from, to}]` control drawn as a layout item
    // printed its raw source text instead of a play button.
    clear_state();
    let r = interpret_with_stdout(
      "Column[{Row[{\"a\", Trigger[Dynamic[t], {0, 4}]}], Trigger[Dynamic[u], {1, 0.25}]}]",
    )
    .unwrap();
    let svg = r.graphics.expect("Column with Triggers should render");
    assert!(
      !svg.contains("Trigger["),
      "must not fall back to raw Trigger[…] source text:\n{svg}"
    );
    assert!(
      svg.matches("▶").count() == 2,
      "each Trigger must draw as a play button:\n{svg}"
    );
  }

  #[test]
  fn test_tableform_decimal_alignment_lines_up_dots() {
    // `TableAlignments -> "."` must line up the numbers on their decimal
    // point. Each cell is start-anchored in the SVG, so the dot's x-position
    // is `x + (chars before the dot) * char_width` (char_width = 8.4). All
    // cells must share the same dot x.
    clear_state();
    let svg = interpret(
      "ExportString[TableForm[0.12345 * 10^Range[4], TableAlignments -> \".\"], \"SVG\"]",
    )
    .unwrap();

    let char_width = 8.4_f64;
    let mut dot_positions: Vec<f64> = Vec::new();
    for chunk in svg.split("<text ").skip(1) {
      // Parse the `x="…"` attribute.
      let x_val = chunk
        .split("x=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .and_then(|s| s.parse::<f64>().ok())
        .expect("text element must have an x attribute");
      // Parse the element's text content.
      let content = chunk
        .split('>')
        .nth(1)
        .and_then(|s| s.split('<').next())
        .expect("text element must have content");
      // Only numeric cells participate in decimal alignment.
      let int_chars = match content.find('.') {
        Some(pos) => content[..pos].chars().count(),
        None => content.chars().count(),
      };
      dot_positions.push(x_val + int_chars as f64 * char_width);
    }

    assert_eq!(dot_positions.len(), 4, "expected 4 rows:\n{svg}");
    let first = dot_positions[0];
    for dp in &dot_positions {
      assert!(
        (dp - first).abs() < 1e-6,
        "decimal points must line up; got {dot_positions:?}\n{svg}"
      );
    }
  }

  #[test]
  fn test_output_svg_pins_current_color_to_text_color() {
    // Regression (issue #1908): radicals, fraction bars and brackets are
    // stroked with `currentColor`. Outside a browser (Woxi Studio rasterizes
    // the SVG) nothing sets `color`, so `currentColor` became black and the
    // strokes vanished on a dark background. The root group must set `color`
    // to the same text color as its `fill`.
    clear_state();
    for dark in [false, true] {
      woxi::set_dark_mode(dark);
      let r = interpret_with_stdout("Sqrt[x]/2").unwrap();
      woxi::set_dark_mode(false);
      let svg = r.output_svg.expect("expected output SVG");
      assert!(svg.contains("currentColor"), "SVG: {svg}");
      let fill = svg
        .split("<g fill=\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .expect("root group fill");
      assert!(
        svg.contains(&format!("color=\"{fill}\"")),
        "root group must set color to {fill}:\n{svg}"
      );
    }
  }

  #[test]
  fn test_real_output_svg_has_no_precision_backtick() {
    // Regression: the playground/Studio SVG for results containing machine
    // Reals (e.g. `NMinimize[(x-1)^2, x]` → `{0., {x -> 1.}}`) must not show
    // the box-form precision marker backtick (`0.``/`1.``). The typeset
    // display suppresses it.
    clear_state();
    let r = interpret_with_stdout("NMinimize[(x - 1)^2, x]").unwrap();
    let svg = r
      .output_svg
      .expect("expected output SVG for real-valued result");
    assert!(
      !svg.contains('`'),
      "Real result SVG must not contain a precision-marker backtick:\n{svg}"
    );
    // The numeric values themselves are still present.
    assert!(svg.contains("0.") && svg.contains("1."), "SVG: {svg}");
  }

  #[test]
  fn test_plot_label_held_assignment_reads_as_written() {
    // Regression: `HoldForm[X = x]` inside a `PlotLabel` row printed as the
    // call `Set[X, x]` instead of the assignment as it was written.
    for plot in ["Plot[t, {t, 0, 1}", "Plot3D[t u, {t, 0, 1}, {u, 0, 1}"] {
      clear_state();
      let code = format!(
        "ExportString[{plot}, PlotLabel -> Row[{{\"given \", HoldForm[X = x], \" and \", HoldForm[Y += 1]}}]], \"SVG\"]"
      );
      let svg = interpret(&code).unwrap();
      // Single-letter symbols are set in italic tspans (TraditionalForm);
      // compare the visible text.
      let text = svg
        .replace("<tspan font-style=\"italic\">", "")
        .replace("</tspan>", "");
      assert!(text.contains("given X = x and Y += 1"), "{plot}: {svg}");
      assert!(!svg.contains("Set[X"), "{plot}: {svg}");
    }
  }

  #[test]
  fn test_traditional_form_integrate_differential_svg_uses_plain_d() {
    // Regression: `TraditionalForm[HoldForm[Integrate[…]]]` typesets the
    // closing differential as the literal box glyph `\[DifferentialD]`
    // (U+2146, "ⅆ"). That Mathematical Alphanumeric Symbols codepoint has no
    // glyph in most non-Mathematica fonts, so the Playground/Studio SVG
    // viewer's font-fallback substitute renders at a different width than
    // the plain-ASCII advance the layout computed, overlapping the following
    // variable (`ⅆx` reads as if it were "ddx"). The SVG must instead emit
    // plain "d" (italicized like any other math variable), which every font
    // has, so the two glyphs never overlap.
    clear_state();
    let svg = interpret_with_stdout(
      "TraditionalForm[HoldForm[Integrate[x^2, {x, -1, 1}]]]",
    )
    .unwrap()
    .output_svg
    .expect("expected output SVG for TraditionalForm[HoldForm[Integrate[…]]]");
    assert!(
      !svg.contains('\u{2146}'),
      "Integrate differential SVG must not contain the raw U+2146 glyph:\n{svg}"
    );
    assert!(
      svg.contains(">d<"),
      "Integrate differential SVG must render the differential as plain \"d\":\n{svg}"
    );
  }

  #[test]
  fn test_column_of_to_string_traditional_form_is_typeset() {
    // Regression: a `Column`/`Row` item built from
    // `ToString[f[n], TraditionalForm] <> " = "` carries a linear-syntax
    // `FormBox[RowBox[{"sin", "(", "n", ")"}], TraditionalForm]` escape.
    // The box parser split the braced `RowBox` list at its commas and drew
    // the box source (`RowBox[{"sin", (, n, ")"}]`) instead of `sin(n)`.
    clear_state();
    let svg = interpret(
      "ExportString[Column[{ToString[Sin[n], TraditionalForm] <> \" = \", \
       ToString[Cos[x], TraditionalForm]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !svg.contains("RowBox"),
      "box source leaked into SVG:\n{svg}"
    );
    assert!(svg.contains(">sin(n) = <"), "SVG: {svg}");
    assert!(svg.contains(">cos(x)<"), "SVG: {svg}");
  }

  #[test]
  fn test_traditional_form_integer_sequences() {
    // Integer sequences are a letter indexed by the term in TraditionalForm
    // (`Cₙ`, `Fₙ`, …), partition counts are `p(n)`/`q(n)`, and the
    // subfactorial is a prefix bang.
    clear_state();
    for (call, letter) in [
      ("CatalanNumber", "C"),
      ("Fibonacci", "F"),
      ("LucasL", "L"),
      ("HarmonicNumber", "H"),
      ("BernoulliB", "B"),
      ("EulerE", "E"),
      ("BellB", "B"),
    ] {
      let svg = interpret(&format!(
        "ExportString[Column[{{ToString[{call}[n], TraditionalForm]}}], \"SVG\"]"
      ))
      .unwrap();
      assert!(
        svg.contains(&format!(
          ">{letter}<tspan baseline-shift=\"sub\" font-size=\"70%\">n</tspan><"
        )),
        "{call}: {svg}"
      );
    }
    for (call, text) in [
      ("PartitionsP", "p(n)"),
      ("PartitionsQ", "q(n)"),
      ("Subfactorial", "!n"),
    ] {
      let svg = interpret(&format!(
        "ExportString[Column[{{ToString[{call}[n], TraditionalForm]}}], \"SVG\"]"
      ))
      .unwrap();
      assert!(svg.contains(&format!(">{text}<")), "{call}: {svg}");
    }
  }

  #[test]
  fn test_manipulate_style_text_differential_svg_uses_plain_d() {
    // Regression: a `Column[{Graphics[…], Style[Text[Row[{…}]], size]}]`
    // body — the shape Woxi Studio's Manipulate widgets render for a
    // Demonstration's "graphic beside its formula" layout (e.g. Wolfram
    // Demonstrations Project's "A Geometric Limit Problem") — renders its
    // `Style[Text[…]]` half through a different SVG writer
    // (`boxes_to_svg`/`expr_to_svg_markup`) than the one the previous test
    // covers (`layout_box`/`layout_to_svg`, used for a bare top-level
    // result). That second writer had its own, unfixed copy of the same
    // U+2146 DifferentialD bug: the raw glyph reached the SVG untouched,
    // where common font fallback renders it as an unrelated glyph (an "L"
    // shape) instead of "d". It must also come out as a plain "d",
    // drawn double-struck.
    clear_state();
    let r = interpret_with_stdout(
      "Column[{Graphics[{Circle[{0, 0}, 1]}], \
       Style[Text[Row[{TraditionalForm[ \
         HoldForm[Integrate[Sqrt[1 - x^2], {x, 0, 1}]]]}]], 18]}]",
    )
    .unwrap();
    let svg = r
      .graphics
      .expect("expected combined Column graphics output");
    assert!(
      !svg.contains('\u{2146}'),
      "Manipulate-style Column SVG must not contain the raw U+2146 glyph:\n{svg}"
    );
    assert!(
      svg.contains("<tspan font-style=\"normal\" font-weight=\"800\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"0.035em\">d</tspan>"),
      "Manipulate-style Column SVG must render the differential as an \
       double-struck plain \"d\":\n{svg}"
    );
  }

  #[test]
  fn test_manipulate_style_text_exponential_e_and_imaginary_i_svg() {
    // Same bug, other two Letterlike Symbols glyphs TraditionalForm
    // typesets from this renderer: `E^x` as `\[ExponentialE]^x` (ⅇ,
    // U+2147) and `I` as `\[ImaginaryI]` (ⅈ, U+2148). Both must come out
    // as plain ASCII letters, drawn double-struck, through the same SVG writer as
    // the DifferentialD case above.
    clear_state();
    let r = interpret_with_stdout(
      "Column[{Graphics[{Circle[{0, 0}, 1]}], \
       Style[Text[Row[{TraditionalForm[HoldForm[E^x]], \" \", \
         TraditionalForm[HoldForm[2 + 3 I]]}]], 18]}]",
    )
    .unwrap();
    let svg = r
      .graphics
      .expect("expected combined Column graphics output");
    assert!(
      !svg.contains('\u{2147}') && !svg.contains('\u{2148}'),
      "Manipulate-style Column SVG must not contain the raw U+2147/U+2148 \
       glyphs:\n{svg}"
    );
    assert!(
      svg.contains("<tspan font-style=\"normal\" font-weight=\"800\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"0.035em\">e</tspan>"),
      "Manipulate-style Column SVG must render Exp's base as an \
       double-struck plain \"e\":\n{svg}"
    );
    assert!(
      svg.contains("<tspan font-style=\"normal\" font-weight=\"800\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"0.035em\">i</tspan>"),
      "Manipulate-style Column SVG must render the imaginary unit as an \
       double-struck plain \"i\":\n{svg}"
    );
  }

  #[test]
  fn test_grid_cell_constants_draw_letterlike_glyphs_double_struck() {
    // Regression: a `Grid` text cell typesets its expression through
    // `expr_to_svg_markup`, which returned the glyph of a constant (`ⅈ` of
    // `1 + I`, `ⅇ` of `E^x`) raw. The embedded fonts lack those glyphs, so
    // the renderer drew the whole cell in a fallback face, larger than the
    // cells beside it. They must be drawn as the double-struck stand-in
    // letters, as in every other piece of typeset text.
    for (code, letter) in [
      ("Grid[{{Style[\"z\", Italic], \" = \", 1 + I}}]", 'i'),
      ("Grid[{{x + 2 I}}]", 'i'),
      ("Grid[{{E^x}}]", 'e'),
    ] {
      clear_state();
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      assert!(
        !svg.contains('\u{2147}') && !svg.contains('\u{2148}'),
        "{code}: the raw U+2147/U+2148 glyph must not be drawn:\n{svg}"
      );
      assert!(
        svg.contains(&format!(
          "<tspan font-style=\"normal\" font-weight=\"800\" fill=\"none\" \
           stroke=\"currentColor\" stroke-width=\"0.035em\">{letter}</tspan>"
        )),
        "{code}: the constant must be drawn as a double-struck \
         \"{letter}\":\n{svg}"
      );
    }
    // `π` is in the embedded fonts and stays as it is.
    clear_state();
    let svg = interpret("ExportString[Grid[{{Pi}}], \"SVG\"]").unwrap();
    assert!(svg.contains(">π</text>"), "{svg}");
  }

  #[test]
  fn test_manipulate_row_style_symbolic_divide_svg_renders_as_fraction() {
    // Regression (Wolfram Demonstrations Project "Diagrammatic
    // Representations of Scientific Formulas"): a `Manipulate`'s
    // `PlotLabel -> Column[{..., Style[Row[{..., v/r, ...}], size]}]` idiom
    // evaluates the division symbolically to `Times[v, Power[r, -1]]`
    // (`FullForm` of `v/r`). The `Row`/`Style` SVG writer
    // (`expr_to_svg_markup`, distinct from bare `Text[...]`'s writer) typeset
    // a negative `Power` exponent as a literal superscripted `-1` — "R^-1 V"
    // — instead of the fraction "V/R" every other engine and Woxi's own
    // `Text[...]` renderer show.
    clear_state();
    let r = interpret_with_stdout(
      "Graphics[{Circle[]}, PlotLabel -> Row[{Style[\"I\", Italic], \" = \", \
       Style[\"V\", Italic]/Style[\"R\", Italic]}]]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected Graphics SVG output");
    assert!(
      !svg.contains("super"),
      "PlotLabel SVG must not typeset the reciprocal as a superscripted \
       negative exponent:\n{svg}"
    );
    // The title is set in TraditionalForm, so `V` stacks over `R`.
    let v = svg.find(">V</text>").expect("numerator V");
    let bar = svg.find("<line x1=\"0\"").expect("fraction bar");
    let r = svg.find(">R</text>").expect("denominator R");
    assert!(
      v < bar && bar < r,
      "PlotLabel SVG must render the symbolic division as the stacked \
       fraction V over R:\n{svg}"
    );
  }

  #[test]
  fn test_plotlabel_style_wrapped_column_stacks_lines() {
    // Regression: `PlotLabel -> Style[Column[{…}], size]` printed the literal
    // `Column[{…}]` source on one line instead of stacking the items.
    clear_state();
    let r = interpret_with_stdout(
      "Graphics[{Circle[]}, PlotLabel -> Style[Column[{\"first\", \"second\"}], 12]]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected Graphics SVG output");
    assert!(
      !svg.contains("Column["),
      "PlotLabel must not print the Column wrapper:\n{svg}"
    );
    assert!(
      svg.contains("first")
        // 1.25 line heights of the 12 pt title apart.
        && svg.contains("dy=\"16.76\">")
        && svg.contains("second"),
      "PlotLabel must stack the Column items on separate lines:\n{svg}"
    );
  }

  #[test]
  fn test_plotlabel_grid_of_style_text_grid_stacks_lines() {
    // Regression: a title `Grid[{{title}, {Style[Text[Grid[…]], 11]}}]`
    // printed the inner `Grid[…]` source instead of typesetting it.
    clear_state();
    let r = interpret_with_stdout(
      "Graphics[{Circle[]}, PlotLabel -> Grid[{{\"title\"}, {Style[Text[Grid[{{\"a =\", 1, \"b =\", 2}}]], 11]}}]]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected Graphics SVG output");
    assert!(
      !svg.contains("Grid["),
      "PlotLabel must not print the Grid wrapper:\n{svg}"
    );
    assert!(
      svg.contains("title") && svg.contains("a = 1 b = 2"),
      "PlotLabel must typeset the inner grid on its own line:\n{svg}"
    );
  }

  #[test]
  fn test_manipulate_row_style_symbolic_reciprocal_product_svg() {
    // Same renderer, a product of two reciprocals (`Times[a, Power[b, -1],
    // Power[c, -1]]`, i.e. `a/(b c)`): every reciprocal factor must move
    // into a single combined denominator — `a` stacked over `b c`, not
    // `a/b c` or a superscripted negative exponent on each factor.
    clear_state();
    let r = interpret_with_stdout("Graphics[{Circle[]}, PlotLabel -> a/(b c)]")
      .unwrap();
    let svg = r.graphics.expect("expected Graphics SVG output");
    assert!(!svg.contains("super"), "{svg}");
    let a = svg.find(">a</text>").expect("numerator a");
    let bar = svg.find("<line x1=\"0\"").expect("fraction bar");
    let b = svg.find(">b</text>").expect("denominator b");
    let c = svg.find(">c</text>").expect("denominator c");
    assert!(
      a < bar && bar < b && b < c,
      "PlotLabel SVG must render a/(b c) as one stacked fraction:\n{svg}"
    );
  }

  #[test]
  fn test_scientific_real_output_svg_uses_superscript() {
    // Regression: a machine Real in scientific notation (`10.^10` → `1.*^10`)
    // must be typeset as `1. × 10^10` in the Playground/Studio SVG — a `×`
    // factor with the exponent as a smaller superscript — rather than the raw
    // InputForm `*^` operator.
    for code in ["10.^10", "1.5*^-8", "3.4*^10"] {
      clear_state();
      let svg = interpret_with_stdout(code)
        .unwrap()
        .output_svg
        .unwrap_or_else(|| panic!("expected output SVG for {code}"));
      assert!(
        !svg.contains("*^"),
        "scientific SVG for {code} must not contain the literal `*^`:\n{svg}"
      );
      assert!(
        svg.contains('\u{00d7}'),
        "scientific SVG for {code} must contain the × factor:\n{svg}"
      );
      // The exponent renders in the reduced superscript font size (14 * 0.7).
      assert!(
        svg.contains("font-size=\"9.8\""),
        "scientific SVG for {code} must have a superscript exponent:\n{svg}"
      );
    }
  }

  #[test]
  fn test_overscript_and_underscript_accents_typeset() {
    // Regression: `Overscript[expr, accent]` / `Underscript[expr, accent]`
    // and their `OverBar`/`UnderBar` shorthands (a Demonstration's estimator
    // notation — a hat or bar accent over a symbol, e.g. a sample mean) had
    // no box-form conversion, so the typeset SVG fell back to literal
    // `Overscript[x, "_"]`/`OverBar[x]` text instead of drawing an accent.
    clear_state();
    for code in [
      "ExportString[Overscript[x, \"^\"], \"SVG\"]",
      "ExportString[OverBar[x], \"SVG\"]",
      "ExportString[Underscript[x, \"^\"], \"SVG\"]",
      "ExportString[UnderBar[x], \"SVG\"]",
      "ExportString[TraditionalForm[Overscript[x, \"^\"]], \"SVG\"]",
      "ExportString[TraditionalForm[OverBar[x]], \"SVG\"]",
    ] {
      clear_state();
      let svg = interpret(code).unwrap();
      assert!(
        !svg.contains("Overscript")
          && !svg.contains("Underscript")
          && !svg.contains("OverBar")
          && !svg.contains("UnderBar"),
        "accent SVG for {code} must not leak the head as literal text:\n{svg}"
      );
    }
  }

  #[test]
  fn test_vector_accent_angle_bracket_and_nested_number_form_typeset() {
    // Regression: a vector-annotated readout — `OverVector[v]` labels,
    // `AngleBracket[a, b]` components and an `nf[n_] := NumberForm[n, {3, 2}]`
    // helper wrapped around an already formatted number — typeset in a
    // `TraditionalForm` column as raw `OverVector(v)`, `AngleBracket(5,6)` and
    // `NumberForm(5, {3, 2})` calls, and the column itself printed as source
    // when it sat in a `Text[Style[…]]` item of an outer `Column`.
    for code in [
      "ExportString[Graphics[{Text[OverVector[v], {0, 0}]}], \"SVG\"]",
      "ExportString[Graphics[{Text[Style[TraditionalForm[Row[{OverVector[v], \
       OverHat[w], AngleBracket[5, 6], NumberForm[NumberForm[5, 3], {3, 2}], \
       NumberForm[287/50, 3]}]], 14], {0, 0}]}], \"SVG\"]",
      "ExportString[Column[{Text@Style[TraditionalForm[Column[{Row[{a, b}], \
       Row[{OverVector[c], AngleBracket[d]}]}, Alignment -> Center]], 14], \
       Graphics[{Circle[]}]}, Alignment -> Center], \"SVG\"]",
    ] {
      clear_state();
      let svg = interpret(code).unwrap();
      for leak in [
        "OverVector",
        "OverHat",
        "AngleBracket",
        "NumberForm",
        "Column[",
      ] {
        assert!(
          !svg.contains(leak),
          "SVG for {code} must not leak `{leak}` as literal text:\n{svg}"
        );
      }
    }
  }

  #[test]
  fn test_overscript_accent_inside_grid_cell_typesets() {
    // Regression: a Grid cell holding `Overscript[…]`/`OverBar[…]` (the
    // shape of a Demonstration's summary-statistics table, e.g. a sample
    // mean or an estimator symbol) rendered as literal `Overscript[x, "_"]`
    // text — the grid-cell markup renderer had cases for Subscript/
    // Superscript but none for the accent heads.
    clear_state();
    let svg = interpret(
      "ExportString[Grid[{{OverBar[x], Overscript[y, \"^\"]}}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !svg.contains("OverBar") && !svg.contains("Overscript"),
      "grid-cell accent SVG must not leak the head as literal text:\n{svg}"
    );
    assert!(
      svg.contains("text-decoration=\"overline\""),
      "OverBar[x] in a grid cell must draw as a real overline:\n{svg}"
    );
  }

  #[test]
  fn test_grid_frame_and_unquoted_text_with_graphics_cell() {
    // Regression: a Grid row mixing a plain string cell with a Graphics
    // cell (a Demonstration's idiom for a labeled row of pictures, e.g.
    // `Grid[{Join[{"encryption"}, pictures]}, Frame -> All]`) took a
    // different, simpler renderer than a plain Grid of strings because
    // `lays_out_a_graphic` was true — the cell-by-cell composition path
    // used for `Grid`/`Column`/`Row` holding a picture ignored `Frame`
    // entirely and printed a string cell as quoted InputForm text instead
    // of the plain label a pure-text Grid already renders unquoted.
    clear_state();
    let svg = interpret(
      "ExportString[Grid[{{\"row1\", Graphics[Circle[], ImageSize -> 20], \
       Graphics[Disk[], ImageSize -> 20]}}, Frame -> All], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains(">row1<"),
      "a plain string cell next to a picture must stay unquoted, matching a text-only grid:\n{svg}"
    );
    assert!(
      !svg.contains("&quot;row1&quot;"),
      "a plain string cell next to a picture must not print as quoted InputForm text:\n{svg}"
    );
    assert!(
      svg.contains("<line"),
      "Frame -> All must still draw gridlines when a row holds a picture:\n{svg}"
    );
  }

  #[test]
  fn test_mouseover_graphics_in_grid_renders_picture() {
    // Regression: a Grid cell wrapped in `Mouseover[graphic, appearance]` —
    // the idiom a Demonstration uses to show a plot with a text tooltip on
    // hover (e.g. Wolfram Demonstrations' "Square Matrix Permutations") —
    // printed the literal `Mouseover[-Graphics-, appearance]` source instead
    // of drawing the wrapped graphic. A static export shows the base
    // appearance (there is no hover), so the picture is what `Mouseover`
    // wraps.
    clear_state();
    let svg = interpret(
      "ExportString[Grid[{{Mouseover[ArrayPlot[{{1, 2}, {3, 4}}], \"tip\"]}}], \
       \"SVG\"]",
    )
    .unwrap();
    assert!(
      !svg.contains("Mouseover"),
      "Mouseover must not leak into the rendered output as text:\n{svg}"
    );
    assert!(
      svg.contains("<rect"),
      "the wrapped ArrayPlot must be drawn as a picture:\n{svg}"
    );
  }

  #[test]
  fn test_mouseover_graphics_in_column_renders_picture() {
    // Same wrapper, but as a bare Column cell rather than a Grid cell —
    // exercises the `lays_out_a_graphic`/`expr_to_svg` path directly instead
    // of `grid_cell_graphic`'s fallback.
    clear_state();
    let svg = interpret(
      "ExportString[Column[{Mouseover[ArrayPlot[{{1, 2}, {3, 4}}], \"tip\"]}], \
       \"SVG\"]",
    )
    .unwrap();
    assert!(
      !svg.contains("Mouseover"),
      "Mouseover must not leak into the rendered output as text:\n{svg}"
    );
    assert!(
      svg.contains("<rect"),
      "the wrapped ArrayPlot must be drawn as a picture:\n{svg}"
    );
  }

  #[test]
  fn test_mouseover_graphics_bare_renders_picture() {
    // A bare top-level `Mouseover[graphic, appearance]` (not inside any
    // layout) must also draw the wrapped graphic rather than printing the
    // call as source.
    clear_state();
    let svg = interpret(
      "ExportString[Mouseover[ArrayPlot[{{1, 2}, {3, 4}}], \"tip\"], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !svg.contains("Mouseover"),
      "Mouseover must not leak into the rendered output as text:\n{svg}"
    );
    assert!(
      svg.contains("<rect"),
      "the wrapped ArrayPlot must be drawn as a picture:\n{svg}"
    );
  }

  #[test]
  fn test_column_item_styled_tableform_typesets() {
    // Regression: a `Column` item holding `Item[Style[TableForm[…],
    // size], opts…]` — the shape a Demonstration's Manipulate body uses to
    // show a computed table below a caption line — printed as the literal
    // `TableForm[{{…}}]` source instead of an actual grid. `lays_out_a_graphic`
    // (which decides whether a Column/Item is composed as a picture or
    // typeset as text) had no case for `TableForm`/`MatrixForm`, even
    // though `expr_to_svg` already knew how to render one.
    clear_state();
    let svg = interpret(
      "ExportString[Column[{\"Header\", Item[Style[TableForm[{{1, 2}, \
       {3, 4}}], 18], Alignment -> Center]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !svg.contains("TableForm"),
      "a Column item's TableForm must not leak the head as literal text:\n{svg}"
    );
    assert!(
      svg.contains(">1<")
        && svg.contains(">2<")
        && svg.contains(">3<")
        && svg.contains(">4<"),
      "the table's cells must render individually:\n{svg}"
    );
    assert!(
      svg.contains("font-size=\"18\""),
      "the Style[…, 18] wrapping the TableForm must still set its font size:\n{svg}"
    );
  }

  #[test]
  fn test_grid_background_explicit_cell_rules_take_priority() {
    // Regression: `Background -> {cols, rows, {{i, j} -> color, …}}` — the
    // three-argument form a Demonstration uses to highlight specific
    // cells of a table (e.g. a Punnett square marking which
    // genotype/phenotype combinations share a category) — was silently
    // ignored: only the two-argument `{cols, rows}` form was parsed, so a
    // table like this rendered with no cell coloring at all.
    clear_state();
    let svg = interpret(
      "ExportString[Grid[{{1, 2}, {3, 4}}, \
       Background -> {{Yellow, Yellow}, {Yellow, Yellow}, \
       {{1, 1} -> Red, {2, 2} -> Blue}}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains("<rect"),
      "an explicit per-cell Background rule must paint a rect:\n{svg}"
    );
    assert!(
      svg.contains("rgb(255,0,0)"),
      "cell {{1,1}} must use its explicit Red override, not the column/row default:\n{svg}"
    );
    assert!(
      svg.contains("rgb(0,0,255)"),
      "cell {{2,2}} must use its explicit Blue override, not the column/row default:\n{svg}"
    );
  }

  #[test]
  fn test_large_number_output_svg_groups_digits() {
    // The Wolfram notebook groups the integer part of large numbers into
    // 3-digit blocks (`10^10` → `10 000 000 000`). In the Playground/Studio SVG
    // each group renders as its own `<text>` atom, so the full ungrouped run
    // never appears and the leading/interior groups do.
    clear_state();
    let svg = interpret_with_stdout("10^10").unwrap().output_svg.unwrap();
    assert!(
      !svg.contains(">10000000000<"),
      "large integer digits must be grouped:\n{svg}"
    );
    assert!(
      svg.contains(">10<") && svg.contains(">000<"),
      "expected 3-digit groups:\n{svg}"
    );

    // Grouping starts at five integer digits: `10^3` (1000) stays ungrouped,
    // `10^4` (10000) becomes `10 000`.
    clear_state();
    let four = interpret_with_stdout("10^3").unwrap().output_svg.unwrap();
    assert!(
      four.contains(">1000<"),
      "4-digit number must not group:\n{four}"
    );
    clear_state();
    let five = interpret_with_stdout("10^4").unwrap().output_svg.unwrap();
    assert!(
      five.contains(">10<") && five.contains(">000<"),
      "5-digit number must group:\n{five}"
    );

    // A non-scientific real groups only its integer part (`10.^5` → `100 000.`).
    clear_state();
    let real = interpret_with_stdout("10.^5").unwrap().output_svg.unwrap();
    assert!(
      real.contains(">100<") && real.contains(">000.<"),
      "real integer part must group, fractional dot kept:\n{real}"
    );
  }

  #[test]
  fn test_bare_literal_output_svg_groups_digits() {
    // A bare number literal (which the interpreter serves from a fast path)
    // still gets a typeset, digit-grouped SVG in visual hosts, like a computed
    // result: `10000` → `10 000`, `100000.` → `100 000.`, and a list literal
    // `{10000, 20000}` groups each element.
    for (code, present, absent) in [
      ("10000", ">10<", ">10000<"),
      ("100000.", ">000.<", ">100000.<"),
      ("{10000, 20000}", ">000<", ">10000<"),
    ] {
      clear_state();
      let svg = interpret_with_stdout(code)
        .unwrap()
        .output_svg
        .unwrap_or_else(|| {
          panic!("bare literal {code} should have an output SVG")
        });
      assert!(
        svg.contains(present),
        "{code}: expected {present} in:\n{svg}"
      );
      assert!(
        !svg.contains(absent),
        "{code}: must not contain {absent}:\n{svg}"
      );
    }
    // Below the 5-digit threshold a bare literal stays ungrouped.
    clear_state();
    let small = interpret_with_stdout("1000").unwrap().output_svg.unwrap();
    assert!(
      small.contains(">1000<"),
      "1000 must stay ungrouped:\n{small}"
    );
  }

  #[test]
  fn test_image3d_volume_rendering_honors_image_size() {
    // A volume is drawn on a canvas of its ImageSize (360 points wide by
    // default), not at one pixel per voxel.
    clear_state();
    let sized = interpret_with_stdout(
      "Image3D[ConstantArray[0., {3, 3, 3}], ImageSize -> {120, 80}]",
    )
    .unwrap()
    .graphics
    .expect("a volume should render");
    assert!(sized.contains("width='120' height='80'"), "{sized}");
    clear_state();
    let default =
      interpret_with_stdout("Image3D[ConstantArray[0., {3, 3, 3}]]")
        .unwrap()
        .graphics
        .expect("a volume should render");
    assert!(default.contains("width='360'"), "{default}");
  }

  #[test]
  fn test_image3d_volume_rendering_shows_lit_voxels_in_color() {
    // An RGB volume, black except for a red block in its middle: the
    // perspective view is white outside the box, a gray haze where only
    // black voxels are crossed, and red where the block is seen.
    let data = woxi::syntax::Expr::FunctionCall {
      name: "Image3D".to_string(),
      args: vec![
        woxi::interpret_to_expr(
          "Table[If[Max[Abs[{i, j, k} - 5]] <= 1, {1., 0., 0.}, {0., 0., 0.}], \
           {i, 9}, {j, 9}, {k, 9}]",
        )
        .unwrap(),
        woxi::interpret_to_expr("ImageSize -> {100, 100}").unwrap(),
      ]
      .into(),
    };
    let (w, h, ch, px) =
      woxi::functions::image_ast::image3d_rendering(&data).unwrap();
    assert_eq!((w, h, ch), (100, 100, 3));
    let at = |x: usize, y: usize| {
      let i = (y * w as usize + x) * 3;
      (px[i], px[i + 1], px[i + 2])
    };
    // A corner of the canvas lies outside the box.
    assert_eq!(at(0, 0), (1.0, 1.0, 1.0));
    // The center looks through the red block.
    let (r, g, b) = at(50, 50);
    assert!(r > g + 0.2 && (g - b).abs() < 1e-9, "{:?}", (r, g, b));
    // Some pixel only crosses black voxels: a neutral gray.
    assert!(
      (0..100).any(|x| {
        let (r, g, b) = at(x, 50);
        r < 0.97 && (r - g).abs() < 1e-9 && (g - b).abs() < 1e-9
      }),
      "no hazy gray pixel"
    );
  }

  #[test]
  fn test_image3d_stack_renders_clipped_projection_in_visual_mode() {
    // Visual hosts draw a stacked Image3D; ClipRange cuts the upper slice
    // (image z from 1 to 2) away.
    clear_state();
    let setup =
      "a = Image[{{0, 0}, {0, 0}}]; b = Image[{{0.5, 0.5}, {0.5, 0.5}}]; ";
    let full =
      interpret_with_stdout(&format!("{setup}Image3D[{{a, b}}]")).unwrap();
    let clipped = interpret_with_stdout(&format!(
      "{setup}Image3D[{{a, b}}, ClipRange -> {{All, All, {{1, 2}}}}]"
    ))
    .unwrap();
    let full_svg = full.graphics.expect("stacked Image3D should render");
    let clipped_svg = clipped.graphics.expect("clipped stack should render");
    assert!(full_svg.contains("<image"));
    assert_ne!(full_svg, clipped_svg);
    assert_eq!(full.result, "-Image-");
  }

  /// The RGB raster an `Image3D` built from `data` and `opts` is drawn as.
  fn image3d_raster(data: &str, opts: &[&str]) -> (usize, usize, Vec<f64>) {
    let mut args = vec![woxi::interpret_to_expr(data).unwrap()];
    for opt in opts {
      args.push(woxi::interpret_to_expr(opt).unwrap());
    }
    let volume = woxi::syntax::Expr::FunctionCall {
      name: "Image3D".to_string(),
      args: args.into(),
    };
    let (w, h, ch, px) =
      woxi::functions::image_ast::image3d_rendering(&volume).unwrap();
    assert_eq!(ch, 3);
    (w as usize, h as usize, px)
  }

  /// The RGB color of pixel `(x, y)` of a raster from [`image3d_raster`].
  fn raster_at(
    raster: &(usize, usize, Vec<f64>),
    x: usize,
    y: usize,
  ) -> [f64; 3] {
    let i = (y * raster.0 + x) * 3;
    [raster.2[i], raster.2[i + 1], raster.2[i + 2]]
  }

  #[test]
  fn test_image3d_first_slice_is_the_top_layer() {
    // The first slice is red and the last one green: seen from above the
    // red layer is in front, seen from below the green one.
    clear_state();
    let data = "Table[Which[s == 1, {1., 0., 0.}, s == 3, {0., 1., 0.}, \
                True, {0., 0., 0.}], {s, 3}, {r, 5}, {c, 5}]";
    let above = image3d_raster(
      data,
      &["ViewPoint -> {0, 0, 10}", "ImageSize -> {50, 50}"],
    );
    let [r, g, _] = raster_at(&above, 25, 25);
    assert!(r > g + 0.3, "from above: {:?}", (r, g));
    let below = image3d_raster(
      data,
      &["ViewPoint -> {0, 0, -10}", "ImageSize -> {50, 50}"],
    );
    let [r, g, _] = raster_at(&below, 25, 25);
    assert!(g > r + 0.3, "from below: {:?}", (r, g));
  }

  #[test]
  fn test_image3d_first_row_is_at_the_largest_y() {
    // Looking down with y pointing up on screen, the red first row of
    // every slice is at the top of the picture.
    clear_state();
    let data = "Table[If[r == 1, {1., 0., 0.}, {0., 0., 0.}], {s, 2}, {r, 6}, \
                {c, 6}]";
    let raster = image3d_raster(
      data,
      &[
        "ViewPoint -> {0, 0, 10}",
        "ViewVertical -> {0, 1, 0}",
        "ImageSize -> {60, 60}",
      ],
    );
    let top = raster_at(&raster, 30, 6);
    let bottom = raster_at(&raster, 30, 54);
    assert!(top[0] > top[1] + 0.3, "top: {top:?}");
    assert!((bottom[0] - bottom[1]).abs() < 1e-9, "bottom: {bottom:?}");
  }

  #[test]
  fn test_image3d_clip_range_cuts_its_box_away() {
    // A ClipRange covering the whole volume leaves nothing to draw, one
    // covering only the upper slices leaves the bottom one.
    clear_state();
    let data = "ConstantArray[{1., 1., 0.}, {4, 4, 4}]";
    let size = "ImageSize -> {40, 40}";
    let gone = image3d_raster(data, &["ClipRange -> {All, All, {0, 4}}", size]);
    assert!(gone.2.iter().all(|&c| c == 1.0), "everything is cut away");
    let full = image3d_raster(data, &[size]);
    let kept = image3d_raster(data, &["ClipRange -> {All, All, {1, 4}}", size]);
    assert!(kept.2.iter().any(|&c| c < 1.0), "the bottom slice remains");
    assert_ne!(full.2, kept.2);
    // A range past the volume cuts nothing.
    let past = image3d_raster(data, &["ClipRange -> {All, All, {5, 8}}", size]);
    assert_eq!(full.2, past.2);
  }

  #[test]
  fn test_image3d_view_point_spherical_region_and_interpolation() {
    clear_state();
    let data = "Table[If[OddQ[s + r + c], {0., 0., 1.}, {0., 0., 0.}], \
                {s, 3}, {r, 3}, {c, 3}]";
    let default = image3d_raster(data, &["ImageSize -> 40"]);
    let turned = image3d_raster(
      data,
      &["ImageSize -> 40", "ViewPoint -> {-0.9, 1.7, 1.3}"],
    );
    assert_ne!(default.2, turned.2);
    // SphericalRegion fits the box's bounding sphere: a square canvas.
    let spherical = image3d_raster(data, &["SphericalRegion -> True"]);
    assert_eq!((spherical.0, spherical.1), (360, 360));
    // Interpolated values blend neighboring voxels.
    let smooth = image3d_raster(
      data,
      &[
        "ImageSize -> 40",
        "Method -> {\"InterpolateValues\" -> True}",
      ],
    );
    assert_ne!(default.2, smooth.2);
  }

  #[test]
  fn test_image3d_axes_are_drawn_over_the_volume() {
    clear_state();
    let plain = interpret_with_stdout(
      "Image3D[ConstantArray[0.5, {9, 17, 17}], ImageSize -> 100]",
    )
    .unwrap()
    .graphics
    .unwrap();
    assert!(!plain.contains("<line"));
    clear_state();
    let with_axes = interpret_with_stdout(
      "Image3D[ConstantArray[0.5, {9, 17, 17}], ImageSize -> 100, \
       Axes -> True, AxesLabel -> {\"x\", \"y\", \"time\"}]",
    )
    .unwrap()
    .graphics
    .unwrap();
    assert!(with_axes.contains("<line"), "{with_axes}");
    assert!(with_axes.contains(">time</text>"), "{with_axes}");
    // The slice axis spans 0..9 by 2, the others 0..17 by 5.
    assert!(with_axes.contains(">8</text>"), "{with_axes}");
    assert!(with_axes.contains(">15</text>"), "{with_axes}");
    assert!(!with_axes.contains(">20</text>"), "{with_axes}");
  }

  #[test]
  fn test_play_synthesizes_audio_in_visual_mode() {
    // In visual mode (playground / woxi-studio), Play[f, {t, …}] synthesizes a
    // playable WAV exposed via the `sound` channel instead of the -Sound- echo.
    clear_state();
    let r = interpret_with_stdout("Play[Sin[440*2*Pi*t], {t, 0, 1}]").unwrap();
    let audio = r.sound.expect("Play should produce synthesized audio");
    assert_eq!(audio.mime, "audio/wav");
    // Decoded bytes start with the RIFF/WAVE magic.
    let bytes = base64::engine::Engine::decode(
      &base64::engine::general_purpose::STANDARD,
      &audio.base64,
    )
    .expect("sound should be valid base64");
    assert_eq!(&bytes[0..4], b"RIFF", "WAV should start with RIFF magic");
    assert_eq!(&bytes[8..12], b"WAVE", "WAV should declare WAVE format");
    // 1 second at 8000 Hz, 16-bit mono => 44-byte header + 8000*2 data bytes.
    assert_eq!(bytes.len(), 44 + 8000 * 2);
  }

  #[test]
  fn test_sound_nested_in_a_layout_is_playable_in_visual_mode() {
    // A Play[…] drawn as an item of a layout (a Column, a Panel, a list, a
    // rule's value) still exposes its audio, so the visual hosts can play it
    // like the notebook's sound box.
    for code in [
      "Column[{Panel[440., \"frequency:\"], Play[Sin[2 Pi 440 x], {x, 0, 0.5}]}, Center]",
      "{1, Panel[Play[Sin[2 Pi 330 x], {x, 0, 0.5}]]}",
      "Row[{\"tone\" -> Play[Sin[2 Pi 220 x], {x, 0, 0.5}]}]",
    ] {
      clear_state();
      let r = interpret_with_stdout(code).unwrap();
      let audio = r.sound.unwrap_or_else(|| panic!("no audio for {code}"));
      assert!(!audio.embedded, "{code}");
      let bytes = base64::engine::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        &audio.base64,
      )
      .expect("sound should be valid base64");
      // 0.5 s at 8000 Hz, 16-bit mono.
      assert_eq!(bytes.len(), 44 + 4000 * 2, "{code}");
    }
    // The first of several nested sounds is the one exposed.
    clear_state();
    let r = interpret_with_stdout(
      "Column[{Play[Sin[x], {x, 0, 0.25}], Play[Sin[x], {x, 0, 1}]}]",
    )
    .unwrap();
    let bytes = base64::engine::Engine::decode(
      &base64::engine::general_purpose::STANDARD,
      &r.sound.expect("nested sound").base64,
    )
    .unwrap();
    assert_eq!(bytes.len(), 44 + 2000 * 2);
    // A layout without a sound captures no audio.
    clear_state();
    let r = interpret_with_stdout("Column[{1, Panel[2]}]").unwrap();
    assert!(r.sound.is_none());
  }

  #[test]
  fn test_sound_list_of_plays_synthesizes_audio_in_visual_mode() {
    // Sound[{Play[…], Play[…]}] concatenates its segments into one WAV.
    clear_state();
    let r = interpret_with_stdout(
      "Sound[{Play[Sin[1000*t], {t, 0, 0.2}], Play[Sin[500*t], {t, 0, 0.5}]}]",
    )
    .unwrap();
    let audio = r.sound.expect("Sound should produce synthesized audio");
    let bytes = base64::engine::Engine::decode(
      &base64::engine::general_purpose::STANDARD,
      &audio.base64,
    )
    .expect("sound should be valid base64");
    // 0.2s + 0.5s = 0.7s at 8000 Hz, 16-bit mono.
    assert_eq!(bytes.len(), 44 + (8000 * 7 / 10) * 2);
  }

  #[test]
  fn test_emit_sound_returns_null_and_captures_audio() {
    // EmitSound[sound] returns Null (no "not implemented" warning) and hands
    // the synthesized audio to visual hosts, e.g. a Manipulate button.
    clear_state();
    let r =
      interpret_with_stdout("EmitSound[Sound[SoundNote[0, 1, \"Flute\"]]]")
        .unwrap();
    assert_eq!(r.result, "\0");
    assert!(
      r.warnings.is_empty(),
      "unexpected warnings: {:?}",
      r.warnings
    );
    assert!(r.sound.is_some(), "EmitSound should capture playable audio");
  }

  #[test]
  fn test_successive_emit_sounds_play_one_after_another() {
    // Every EmitSound of one evaluation is queued, so mapping EmitSound over
    // a list of notes plays all of them in order instead of only the last.
    let bytes = sound_wav_bytes(
      "(EmitSound[Play[Sin[#*t], {t, 0, 0.25}]] &) /@ {1000, 1500, 2000};",
    );
    // 3 × 0.25s at 8000 Hz, 16-bit mono.
    assert_eq!(bytes.len(), 44 + 3 * 2000 * 2);
    // A later evaluation starts a fresh queue.
    let bytes = sound_wav_bytes("EmitSound[Play[Sin[t], {t, 0, 0.5}]]");
    assert_eq!(bytes.len(), 44 + 4000 * 2);
  }

  #[test]
  fn test_emit_sounds_with_different_sample_rates_keep_their_duration() {
    // A queued sound at another sample rate is resampled to the first one's.
    let bytes = sound_wav_bytes(
      "EmitSound[Play[Sin[1000 t], {t, 0, 0.5}]]; \
       EmitSound[Play[Sin[1000 t], {t, 0, 0.5}, SampleRate -> 16000]]",
    );
    assert_eq!(bytes.len(), 44 + (4000 + 4000) * 2);
  }

  #[test]
  fn test_sound_segments_with_different_sample_rates_keep_their_duration() {
    let bytes = sound_wav_bytes(
      "Sound[{Play[Sin[1000 t], {t, 0, 0.5}], \
       Play[Sin[1000 t], {t, 0, 0.25}, SampleRate -> 16000]}]",
    );
    assert_eq!(bytes.len(), 44 + (4000 + 2000) * 2);
  }

  /// The channel count and the interleaved 16-bit samples of a WAV.
  fn wav_channels_and_pcm(bytes: &[u8]) -> (u16, Vec<i16>) {
    let channels = u16::from_le_bytes([bytes[22], bytes[23]]);
    let pcm = bytes[44..]
      .as_chunks::<2>()
      .0
      .iter()
      .map(|b| i16::from_le_bytes(*b))
      .collect();
    (channels, pcm)
  }

  #[test]
  fn test_play_of_a_function_list_is_stereo() {
    // Play[{f, g}, …] plays f on the left channel and g on the right.
    let bytes =
      sound_wav_bytes("Play[{Sin[1000 t], Sin[1300 t + 1]}, {t, 0, 0.5}]");
    let (channels, pcm) = wav_channels_and_pcm(&bytes);
    assert_eq!(channels, 2);
    // 0.5 s at 8000 Hz, two 16-bit channels.
    assert_eq!(pcm.len(), 4000 * 2);
    // Block align and byte rate describe two channels.
    assert_eq!(u16::from_le_bytes([bytes[32], bytes[33]]), 4);
    assert_eq!(
      u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]),
      8000 * 4
    );
    for (i, frame) in pcm.as_chunks::<2>().0.iter().enumerate() {
      let t = (i + 1) as f64 / 8000.0;
      let left = (1000.0 * t).sin();
      let right = (1300.0 * t + 1.0).sin();
      assert!((f64::from(frame[0]) / 32767.0 - left).abs() < 1e-3);
      assert!((f64::from(frame[1]) / 32767.0 - right).abs() < 1e-3);
    }
    // Three functions give three channels.
    let bytes = sound_wav_bytes("Play[{Sin[t], Cos[t], t/2}, {t, 0, 0.25}]");
    let (channels, pcm) = wav_channels_and_pcm(&bytes);
    assert_eq!(channels, 3);
    assert_eq!(pcm.len(), 2000 * 3);
  }

  #[test]
  fn test_mono_segment_after_stereo_one_plays_on_both_channels() {
    let bytes = sound_wav_bytes(
      "Sound[{Play[{Sin[1000 t], Sin[1100 t]}, {t, 0, 0.5}], \
       Play[Sin[700 t], {t, 0, 0.25}]}]",
    );
    let (channels, pcm) = wav_channels_and_pcm(&bytes);
    assert_eq!(channels, 2);
    assert_eq!(pcm.len(), (4000 + 2000) * 2);
    let mono_part = &pcm[4000 * 2..];
    assert!(mono_part.as_chunks::<2>().0.iter().all(|f| f[0] == f[1]));
    assert!(mono_part.iter().any(|&s| s != 0));
  }

  #[test]
  fn test_queued_emit_sounds_widen_to_stereo() {
    // A stereo EmitSound after a mono one: the mono part plays on both sides.
    let bytes = sound_wav_bytes(
      "EmitSound[Play[Sin[1000 t], {t, 0, 0.25}]]; \
       EmitSound[Play[{Sin[1000 t], Sin[1200 t]}, {t, 0, 0.5}]]",
    );
    let (channels, pcm) = wav_channels_and_pcm(&bytes);
    assert_eq!(channels, 2);
    assert_eq!(pcm.len(), (2000 + 4000) * 2);
    assert!(
      pcm[..2000 * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .all(|f| f[0] == f[1])
    );
    assert!(
      pcm[2000 * 2..]
        .as_chunks::<2>()
        .0
        .iter()
        .any(|f| f[0] != f[1])
    );
  }

  /// Decode the `sound` channel of a visual-mode evaluation to WAV bytes.
  fn sound_wav_bytes(code: &str) -> Vec<u8> {
    clear_state();
    let r = interpret_with_stdout(code).unwrap();
    let audio = r.sound.expect("expected synthesized audio");
    base64::engine::Engine::decode(
      &base64::engine::general_purpose::STANDARD,
      &audio.base64,
    )
    .expect("sound should be valid base64")
  }

  /// The 16-bit samples of a mono WAV byte stream.
  fn wav_samples(bytes: &[u8]) -> Vec<i16> {
    let (pairs, _) = bytes[44..].as_chunks::<2>();
    pairs.iter().map(|b| i16::from_le_bytes(*b)).collect()
  }

  #[test]
  fn test_play_scales_an_amplitude_above_one_instead_of_clipping() {
    // A sum of sines peaking at 3 is scaled down so its peak just fits,
    // keeping its shape, rather than clipped flat at ±1.
    let loud = wav_samples(&sound_wav_bytes(
      "Play[2 Sin[400 2 Pi t] + Sin[1000 2 Pi t], {t, 0, 1}, SampleRate -> 8192]",
    ));
    let peak = loud.iter().map(|s| i32::from(*s).abs()).max().unwrap();
    assert!(peak > 32000, "the peak fills the range, got {peak}");
    let at_peak = loud
      .iter()
      .filter(|s| i32::from(**s).abs() >= 32700)
      .count();
    assert!(
      at_peak < 400,
      "a scaled wave only touches full level briefly, got {at_peak} samples"
    );
    // Scaling keeps the shape: a sine of amplitude 3 plays exactly like
    // one of amplitude 1.
    let triple =
      wav_samples(&sound_wav_bytes("Play[3 Sin[2 Pi 50 t], {t, 0, 0.1}]"));
    let single =
      wav_samples(&sound_wav_bytes("Play[Sin[2 Pi 50 t], {t, 0, 0.1}]"));
    for (a, b) in triple.iter().zip(&single) {
      assert!((i32::from(*a) - i32::from(*b)).abs() <= 2, "{a} vs {b}");
    }
  }

  #[test]
  fn test_play_within_range_is_not_rescaled() {
    // An amplitude that stays inside [-1, 1] plays at its own level.
    let half =
      wav_samples(&sound_wav_bytes("Play[Sin[2 Pi 50 t]/2, {t, 0, 0.1}]"));
    let peak = half.iter().map(|s| i32::from(*s).abs()).max().unwrap();
    assert!((16300..=16400).contains(&peak), "got {peak}");
  }

  #[test]
  fn test_sound_notes_play_in_sequence() {
    // Notes in a list (nested lists included) follow one another:
    // 0.25 s + 0.5 s + 0.25 s at 8000 Hz, 16-bit mono.
    let bytes = sound_wav_bytes(
      "Sound[{SoundNote[0, 0.25], {SoundNote[4, 0.5], SoundNote[7, 0.25]}}]",
    );
    assert_eq!(bytes.len(), 44 + 8000 * 2);
    // A pitch given as a list is a chord: it takes the duration of one note.
    let chord = sound_wav_bytes("Sound[SoundNote[{0, 4, 7}, 0.5]]");
    assert_eq!(chord.len(), 44 + 4000 * 2);
    assert!(
      chord[44..].iter().any(|b| *b != 0),
      "chord must not be silent"
    );
  }

  #[test]
  fn test_sound_note_names_and_explicit_spans() {
    // `"A4"` is 9 semitones above middle C, so both spellings sound alike.
    assert_eq!(
      sound_wav_bytes("Sound[SoundNote[\"A4\", 0.1]]"),
      sound_wav_bytes("Sound[SoundNote[9, 0.1]]")
    );
    // Notes with explicit `{start, end}` spans overlap rather than queue up.
    let bytes =
      sound_wav_bytes("Sound[{SoundNote[0, {0, 1}], SoundNote[4, {0, 1}]}]");
    assert_eq!(bytes.len(), 44 + 8000 * 2);
  }

  /// Root-mean-square level of the 16-bit samples in `wav[44..]` between
  /// the fractions `from` and `to` of the sound's length.
  fn wav_rms(wav: &[u8], from: f64, to: f64) -> f64 {
    let samples: Vec<f64> = wav[44..]
      .as_chunks::<2>()
      .0
      .iter()
      .map(|b| i16::from_le_bytes(*b) as f64)
      .collect();
    let lo = (samples.len() as f64 * from) as usize;
    let hi = (samples.len() as f64 * to) as usize;
    let part = &samples[lo..hi];
    (part.iter().map(|s| s * s).sum::<f64>() / part.len() as f64).sqrt()
  }

  #[test]
  fn test_sound_note_instrument_changes_the_timbre() {
    let piano = sound_wav_bytes("Sound[SoundNote[\"A3\", 0.5, \"Piano\"]]");
    // The piano is the default instrument, as is an unknown name.
    assert_eq!(piano, sound_wav_bytes("Sound[SoundNote[\"A3\", 0.5]]"));
    assert_eq!(
      piano,
      sound_wav_bytes("Sound[SoundNote[\"A3\", 0.5, \"NoSuchInstrument\"]]")
    );
    let others: Vec<Vec<u8>> = [
      "Violin",
      "Trumpet",
      "MusicBox",
      "RockOrgan",
      "Clarinet",
      "Flute",
    ]
    .iter()
    .map(|i| {
      sound_wav_bytes(&format!("Sound[SoundNote[\"A3\", 0.5, \"{i}\"]]"))
    })
    .collect();
    for (i, a) in others.iter().enumerate() {
      // Same pitch and length, different tone color.
      assert_eq!(a.len(), piano.len());
      assert_ne!(a, &piano, "instrument #{i} sounds like a piano");
      for b in &others[i + 1..] {
        assert_ne!(a, b, "two instrument families sound alike");
      }
    }
    // A bowed string holds its tone where a struck piano string fades.
    let violin = &others[0];
    assert!(wav_rms(violin, 0.75, 0.95) > 1.5 * wav_rms(&piano, 0.75, 0.95));
  }

  #[test]
  fn test_sound_note_instrument_appended_to_spans() {
    // The instrument may be attached afterwards, e.g. by a control's value.
    assert_eq!(
      sound_wav_bytes(
        "Sound[Append[#, \"Cello\"] & /@ {SoundNote[\"D2\", {0, 0.5}], \
         SoundNote[\"A2\", {0.5, 1}]}]"
      ),
      sound_wav_bytes(
        "Sound[{SoundNote[\"D2\", {0, 0.5}, \"Cello\"], \
         SoundNote[\"A2\", {0.5, 1}, \"Cello\"]}]"
      )
    );
  }

  /// A tab laid out as a `Grid` is drawn as the picture of the selected tab,
  /// not left as the symbolic `TabView[…]` text.
  #[test]
  fn test_tabview_grid_pane_is_drawn() {
    clear_state();
    let r = interpret_with_stdout(
      "which = 2;\n\
       TabView[{{1, \"first\" -> Grid[{{\"alpha\"}}]}, \
       {2, \"second\" -> Text@Grid[{{\"beta\"}}]}}, Dynamic[which]]",
    )
    .unwrap();
    let svg = r.graphics.expect("expected the selected pane's grid");
    assert!(svg.contains("beta") && !svg.contains("alpha"), "{svg}");
  }

  #[test]
  fn test_list_play_synthesizes_audio_in_visual_mode() {
    // In visual mode (playground / woxi-studio), ListPlay[{levels…}] is
    // normalized, encoded as a WAV, and exposed via the `sound` channel so the
    // hosts render a playable audio widget instead of the -Sound- echo.
    clear_state();
    let r = interpret_with_stdout("ListPlay[{0.1, 0.2, 0.3, -0.1}]").unwrap();
    let audio = r.sound.expect("ListPlay should produce synthesized audio");
    let bytes = base64::engine::Engine::decode(
      &base64::engine::general_purpose::STANDARD,
      &audio.base64,
    )
    .expect("sound should be valid base64");
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    // Default ListPlay sample rate is 8000 Hz.
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 8000);
    // Four normalized samples, 16-bit mono, byte-verified against wolframscript.
    assert_eq!(bytes.len(), 44 + 4 * 2);
    assert_eq!(&bytes[44..52], &[0, 0, 0, 64, 255, 127, 0, 128]);
  }

  #[test]
  fn test_audio_waveform_builds_playable_audio() {
    clear_state();
    assert_eq!(
      interpret(
        "Length[First[Audio`Waveform[Audio`Square, 440., 0.1, Overtones -> 5, SampleRate -> 65536]]]"
      )
      .unwrap(),
      "6554"
    );
    assert_eq!(
      interpret("Take[First[Audio`Waveform[Audio`Triangle, 1., 1., SampleRate -> 8]], 8]")
        .unwrap(),
      "{-1., -0.5, 0., 0.5, 1., 0.5, 0., -0.5}"
    );
    assert_eq!(
      interpret("Audio`Waveform[Audio`Foo, 1., 1.]").unwrap(),
      "Audio`Waveform[Audio`Foo, 1., 1.]"
    );
    let r = interpret_with_stdout("Audio`Waveform[Audio`Sinusoid, 440., 0.2]")
      .unwrap();
    let audio = r.sound.expect("waveform should produce playable audio");
    assert_eq!(audio.mime, "audio/wav");
  }

  #[test]
  fn test_list_play_target_waveform_in_visual_mode() {
    // The motivating example: a 50 Hz sine sampled at 2000 Hz over 1 second
    // (2001 samples) plays as a Sound in the visual hosts.
    clear_state();
    let r = interpret_with_stdout(
      "ListPlay[Table[Sin[2 Pi 50 t], {t, 0, 1, 1./2000}]]",
    )
    .unwrap();
    assert_eq!(r.result, "-Sound-");
    let audio = r.sound.expect("ListPlay should produce synthesized audio");
    let bytes = base64::engine::Engine::decode(
      &base64::engine::general_purpose::STANDARD,
      &audio.base64,
    )
    .expect("sound should be valid base64");
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 8000);
    // 2001 samples, 16-bit mono.
    assert_eq!(bytes.len(), 44 + 2001 * 2);
  }

  /// Decode the base64 WAV payload of a captured audio output.
  fn decode_wav_bytes(audio: &woxi::AudioOutput) -> Vec<u8> {
    assert_eq!(audio.mime, "audio/wav");
    base64::engine::Engine::decode(
      &base64::engine::general_purpose::STANDARD,
      &audio.base64,
    )
    .expect("sound should be valid base64")
  }

  #[test]
  fn test_audio_from_samples_renders_player_in_visual_mode() {
    // In visual mode (playground / woxi-studio), Audio[{samples…}] is encoded
    // as a WAV and exposed via the `sound` channel so the hosts render a
    // graphical audio player. The CLI keeps the symbolic Audio[…] form.
    clear_state();
    let r = interpret_with_stdout("Audio[{0, 0.5, -0.5, 1}]").unwrap();
    assert_eq!(r.result, "-Audio-");
    let audio = r.sound.expect("Audio should produce playable audio");
    assert_eq!(audio.label, None);
    let bytes = decode_wav_bytes(&audio);
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    // Default sample rate for sample-data Audio is 44100 Hz.
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 44100);
    // 4 samples, 16-bit mono.
    assert_eq!(bytes.len(), 44 + 4 * 2);
  }

  #[test]
  fn test_audio_sample_rate_option_sets_wav_rate() {
    clear_state();
    let r =
      interpret_with_stdout("Audio[{0, 1, 0}, SampleRate -> 8000]").unwrap();
    let audio = r.sound.expect("Audio should produce playable audio");
    let bytes = decode_wav_bytes(&audio);
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 8000);
  }

  #[test]
  fn test_audio_multichannel_samples_encode_interleaved_wav() {
    clear_state();
    let r = interpret_with_stdout("Audio[{{0, 1, 0}, {1, 0, 1}}]").unwrap();
    let audio = r.sound.expect("Audio should produce playable audio");
    let bytes = decode_wav_bytes(&audio);
    // Channel count lives in bytes 22..24 of the fmt chunk.
    assert_eq!(u16::from_le_bytes(bytes[22..24].try_into().unwrap()), 2);
    // 3 frames × 2 channels × 16-bit.
    assert_eq!(bytes.len(), 44 + 3 * 2 * 2);
  }

  #[test]
  fn test_audio_file_renders_player_in_visual_mode() {
    // Audio[File["path"]] embeds the file's bytes so visual hosts render a
    // graphical audio player that can actually play the file.
    clear_state();
    let wav = interpret_with_stdout("Audio[{0, 1, 0}]")
      .unwrap()
      .sound
      .unwrap();
    let bytes = decode_wav_bytes(&wav);
    let path = temp_file("woxi_test_audio_file.wav");
    std::fs::write(&path, &bytes).unwrap();

    clear_state();
    let r = interpret_with_stdout(&format!("Audio[File[\"{path}\"]]")).unwrap();
    assert_eq!(r.result, "-Audio-");
    let audio = r.sound.expect("file-backed Audio should produce audio");
    assert_eq!(audio.mime, "audio/wav");
    assert_eq!(audio.label.as_deref(), Some("woxi_test_audio_file.wav"));
    // The player carries the file's bytes verbatim.
    assert_eq!(decode_wav_bytes(&audio), bytes);
    std::fs::remove_file(&path).ok();
  }

  #[test]
  fn test_audio_file_path_string_renders_player_in_visual_mode() {
    // A bare string with an audio extension works like File["path"].
    clear_state();
    let wav = interpret_with_stdout("Audio[{0, 1, 0}]")
      .unwrap()
      .sound
      .unwrap();
    let bytes = decode_wav_bytes(&wav);
    let path = temp_file("woxi_test_audio_str.wav");
    std::fs::write(&path, &bytes).unwrap();

    clear_state();
    let r = interpret_with_stdout(&format!("Audio[\"{path}\"]")).unwrap();
    assert_eq!(r.result, "-Audio-");
    let audio = r.sound.expect("file-backed Audio should produce audio");
    assert_eq!(audio.label.as_deref(), Some("woxi_test_audio_str.wav"));
    assert_eq!(decode_wav_bytes(&audio), bytes);
    std::fs::remove_file(&path).ok();
  }

  #[test]
  fn test_export_image_to_svg_embeds_png() {
    // Exporting an Image to an .svg file must produce a valid SVG that wraps
    // the raster pixels as a base64-encoded PNG <image> element, rather than
    // erroring because the image crate has no SVG raster encoder.
    clear_state();
    let path = temp_file("woxi_test_export_image.svg");
    let _ = std::fs::remove_file(&path);
    let code = format!(
      "Export[\"{path}\", Image[ConstantArray[{{0, 1, 0.5}}, {{4, 4}}]]]"
    );
    // Export returns the filename it wrote to.
    assert_eq!(interpret(&code).unwrap(), path);

    let svg = std::fs::read_to_string(&path).unwrap();
    // Matches wolframscript, which opens the file with the XML declaration.
    assert!(
      svg.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<svg"),
      "not an SVG document: {}",
      &svg[..40.min(svg.len())]
    );
    assert!(
      svg.contains("width='4'") && svg.contains("height='4'"),
      "wrong dims"
    );
    assert!(
      svg.contains("data:image/png;base64,"),
      "raster not embedded as a base64 PNG"
    );
    std::fs::remove_file(&path).ok();
  }

  #[test]
  fn test_export_string_image_svg_embeds_png() {
    // ExportString[image, "SVG"] uses the same embedded-PNG rendering.
    clear_state();
    let svg = interpret(
      "ExportString[Image[ConstantArray[{0, 1, 0.5}, {2, 2}]], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<svg")
    );
    assert!(svg.contains("data:image/png;base64,"));
  }

  #[test]
  fn test_export_string_svg_embeds_used_fonts() {
    // A standalone exported SVG carries the fonts it uses so it renders the
    // same on systems where they aren't installed. Any text pulls in the
    // sans-serif face (Atkinson Hyperlegible Next) as an @font-face with the
    // font bytes inlined as a base64 data URL.
    clear_state();
    let svg =
      interpret("ExportString[Plot[Sin[x], {x, 0, 6}], \"SVG\"]").unwrap();
    assert!(svg.contains("@font-face"), "no @font-face block");
    assert!(
      svg.contains("font-family: \"Atkinson Hyperlegible Next\""),
      "sans-serif face not embedded"
    );
    assert!(
      svg.contains("src: url(\"data:font/ttf;base64,"),
      "font bytes not inlined as a data URL"
    );
    // The style block sits inside the SVG document, right after the root tag.
    assert!(svg.contains("<defs><style"), "no <style> block");
  }

  #[test]
  fn test_export_string_svg_embeds_monospace_only_when_used() {
    // The Mono face is embedded only for documents that actually use
    // monospace text (typeset expressions, datasets, …), not for every graphic.
    clear_state();
    let mono =
      interpret("ExportString[Dataset[<|\"a\" -> 1|>], \"SVG\"]").unwrap();
    assert!(
      mono.contains("font-family: \"Atkinson Hyperlegible Mono\""),
      "monospace face missing for a monospace-using export"
    );

    clear_state();
    let sans =
      interpret("ExportString[Plot[Sin[x], {x, 0, 6}], \"SVG\"]").unwrap();
    assert!(
      !sans.contains("Atkinson Hyperlegible Mono"),
      "Mono face embedded into a graphic that uses no monospace text"
    );

    // A text label that merely *reads* "monospace" must not pull in the Mono
    // face — only a `font-family` requesting one does. (The label itself is
    // drawn with the default sans-serif family.)
    clear_state();
    let label = interpret(
      "ExportString[Graphics[{Text[\"monospace\", {0, 0}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !label.contains("Atkinson Hyperlegible Mono"),
      "Mono face embedded because of text content, not a font-family"
    );
  }

  #[test]
  fn test_export_string_svg_without_text_embeds_no_fonts() {
    // A text-free graphic needs no fonts, so none are embedded.
    clear_state();
    let svg = interpret("ExportString[Graphics[{Disk[]}], \"SVG\"]").unwrap();
    assert!(
      !svg.contains("@font-face"),
      "fonts embedded into a text-free graphic"
    );
  }

  // The package writes the quantile ellipsoid with semi-axes Sqrt[q λ] along
  // the covariance's eigenvectors — or, for an exact diagonal covariance,
  // with just the semi-axes.
  #[test]
  fn test_ellipsoid_quantile_is_scaled_covariance_ellipsoid() {
    clear_state();
    assert_eq!(
      interpret(
        "Needs[\"MultivariateStatistics`\"]; \
         MultivariateStatistics`EllipsoidQuantile[\
         MultinormalDistribution[{1, 2}, {{4., 0.}, {0., 1.}}], 0.5]"
      )
      .unwrap(),
      "Ellipsoid[{1, 2}, {2.3548200450309493, 1.1774100225154747}, \
       {{-1., 0.}, {0., -1.}}]"
    );
    assert_eq!(
      interpret(
        "Needs[\"MultivariateStatistics`\"]; \
         MultivariateStatistics`EllipsoidQuantile[\
         MultinormalDistribution[{0, 0}, {{1, 0}, {0, 4}}], 1/2]"
      )
      .unwrap(),
      "Ellipsoid[{0, 0}, {Sqrt[2*InverseGammaRegularized[1, 0, 1/2]], \
       2*Sqrt[2*InverseGammaRegularized[1, 0, 1/2]]}]"
    );
    assert_eq!(
      interpret("InverseGammaRegularized[1, 0, 0.5] == Log[2.]").unwrap(),
      "True"
    );
  }

  #[test]
  fn test_graphics_draws_ellipsoid_with_directions() {
    // Regression: the `MultivariateStatistics`` ellipsoid (what
    // `EllipsoidQuantile` returns) was filled black, hiding everything
    // drawn under it; it is an outline in the first default plot color.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Ellipsoid[{0, 0}, {2, 1}, \
       {{1, 1}, {-1, 1}}]], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("<polygon"), "{svg}");
    assert!(svg.contains("<polyline"), "{svg}");
    assert!(svg.contains("fill=\"none\""), "{svg}");
    assert!(svg.contains("rgb(94,129,181)"), "{svg}");
    // An explicit color directive still applies.
    let red = interpret(
      "ExportString[Graphics[{Red, Ellipsoid[{0, 0}, {2, 1}, \
       {{1, 1}, {-1, 1}}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(red.contains("rgb(255,0,0)"), "{red}");
    assert!(!red.contains("rgb(94,129,181)"), "{red}");
  }

  #[test]
  fn test_graphics_package_ellipsoid_is_outline() {
    // Once `MultivariateStatistics`` is loaded its `Ellipsoid` shadows the
    // built-in, so an axis-aligned quantile ellipse is outlined too.
    clear_state();
    let svg = interpret(
      "Needs[\"MultivariateStatistics`\"]; ExportString[Graphics[\
       MultivariateStatistics`EllipsoidQuantile[\
       MultinormalDistribution[{0, 0}, {{1, 0}, {0, 1}}], 0.5]], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("<ellipse"), "{svg}");
    assert!(svg.contains("<polyline"), "{svg}");
    clear_state();
  }

  #[test]
  fn test_graphics_frame_label_needs_frame() {
    // Regression: `FrameLabel` captions were drawn although no frame was.
    clear_state();
    let bare = interpret(
      "ExportString[Graphics[Circle[], FrameLabel -> {\"abc\", \"def\"}], \
       \"SVG\"]",
    )
    .unwrap();
    assert!(!bare.contains(">abc<") && !bare.contains(">def<"), "{bare}");
    let framed = interpret(
      "ExportString[Graphics[Circle[], Frame -> True, \
       FrameLabel -> {\"abc\", \"def\"}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      framed.contains(">abc<") && framed.contains(">def<"),
      "{framed}"
    );
  }

  #[test]
  fn test_graphics_draws_ellipsoid_regions() {
    // Regression: 2D Ellipsoid primitives (e.g. the quantile ellipses of a
    // multinormal distribution) were silently dropped from Graphics.
    clear_state();
    let axes =
      interpret("ExportString[Graphics[Ellipsoid[{0, 0}, {2, 1}]], \"SVG\"]")
        .unwrap();
    assert!(axes.contains("<ellipse"), "{axes}");
    let cov = interpret(
      "ExportString[Graphics[Ellipsoid[{0, 0}, {{1.4, 0.4}, {0.4, 1.4}}]], \
       \"SVG\"]",
    )
    .unwrap();
    assert!(cov.contains("<polygon"), "{cov}");
  }

  #[test]
  fn test_density_plot_draws_mesh_lines() {
    // Regression: DensityPlot ignored `Mesh`/`MeshFunctions`, so no mesh
    // lines were drawn (ContourPlot already drew them). A lone function
    // stands for a one-element `MeshFunctions` list.
    clear_state();
    let plain = interpret(
      "ExportString[DensityPlot[x + y, {x, 0, 1}, {y, 0, 1}], \"SVG\"]",
    )
    .unwrap();
    let meshed = interpret(
      "ExportString[DensityPlot[x + y, {x, 0, 1}, {y, 0, 1}, Mesh -> 5, \
       MeshFunctions -> (#1 + #2 &)], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(
      meshed.matches("<polyline").count(),
      plain.matches("<polyline").count() + 5,
      "five diagonal mesh lines expected"
    );
    // One line per level, from the plot's symbolic form.
    assert_eq!(
      interpret(
        "Count[DensityPlot[x, {x, 0, 1}, {y, 0, 1}, Mesh -> 3, \
         MeshFunctions -> {#1 &}][[1]], _Line, Infinity]"
      )
      .unwrap(),
      "3"
    );
  }

  #[test]
  fn test_show_keeps_density_plot_domain_as_plot_range() {
    // Regression: `Show[DensityPlot[…], Graphics[Text[…]]]` stretched the
    // axes to cover labels placed beyond the plotted domain, and with
    // `ImageSize` + `ImagePadding` the plot was stretched to fill the
    // padded area instead of keeping its square `AspectRatio`.
    clear_state();
    let svg = interpret(
      "ExportString[Show[DensityPlot[x + y, {x, 0, 1}, {y, 0, 1}], \
       Graphics[Text[\"label\", {-0.1, 1.05}]], ImageSize -> {450, 450}, \
       ImagePadding -> {{80, 80}, {25, 35}}, PlotRangeClipping -> False], \
       \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains(">1.2<"), "axes must stop at 1: {svg}");
    assert!(
      svg.contains("translate(80.00,85.00)"),
      "square plot centered: {svg:.300}"
    );
  }

  #[test]
  fn test_vector_plot_epilog_draws_extra_primitives() {
    // Regression: VectorPlot silently dropped its Epilog option entirely,
    // so markers a Wolfram Demonstration draws over the field (e.g. the
    // source charges in an electric-field trajectory plot) went missing
    // from the render. Mirrors DensityPlot/ContourPlot, which already
    // draw Epilog via plot_epilog::render_epilog_svg.
    clear_state();
    let svg = interpret(
      "ExportString[VectorPlot[{y, -x}, {x, -2, 2}, {y, -2, 2}, \
       Epilog -> {Red, Disk[{0, 0}, 0.3]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains("<ellipse") || svg.contains("<path"),
      "Epilog Disk not drawn: {svg}"
    );
  }

  #[test]
  fn test_vector_density_plot_draws_density_and_arrows() {
    // Regression: VectorDensityPlot was reported as not implemented.
    clear_state();
    let svg = interpret(
      "ExportString[VectorDensityPlot[{y, -x}, {x, -2, 2}, {y, -2, 2}, \
       ColorFunction -> \"SunsetColors\"], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("<image"), "density background missing");
    assert!(svg.contains("<polygon"), "arrowheads missing");
    assert_eq!(
      interpret("Head[VectorDensityPlot[{y, -x}, {x, -1, 1}, {y, -1, 1}]]")
        .unwrap(),
      "Graphics"
    );
  }

  #[test]
  fn test_plot_epilog_rotate_wraps_content_in_svg_rotation() {
    // Regression: `Rotate[Text[…], θ]` inside a Plot's Epilog was dropped
    // entirely, so rotated labels (e.g. a vertical "therapeutic window"
    // caption along the right edge) vanished from the render.
    clear_state();
    let svg = interpret(
      "ExportString[Plot[x, {x, 0, 10}, Epilog -> \
       {Rotate[Text[\"hello\", {5, 5}], (3*Pi)/2]}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains(">hello</text>"), "rotated text missing: {svg}");
    assert!(
      svg.contains("rotate(-270.000 "),
      "rotation transform missing: {svg}"
    );
  }

  #[test]
  fn test_plot_prolog_draws_under_background_not_behind_it() {
    // Regression: `Plot`'s Prolog primitives were spliced in right after
    // the opening `<svg …>` tag, landing *before* the plot's own opaque
    // background rect (`root.fill(&bg_color)`, drawn by `plotters`) in
    // document order. Since later SVG elements paint over earlier ones,
    // that full-canvas rect ended up covering the Prolog entirely instead
    // of the Prolog sitting on the blank canvas but under the axes/curve —
    // e.g. a Demonstration's shaded Riemann-sum rectangles under a curve
    // vanished completely.
    clear_state();
    let svg = interpret(
      "ExportString[Plot[x, {x, 0, 1}, Prolog -> {Red, Line[{{0, 0}, {1, 1}}]}], \"SVG\"]",
    )
    .unwrap();
    let bg_pos = svg.find("<rect").expect("background rect not found");
    let prolog_pos = svg.find("rgb(255,0,0)").expect("prolog line not drawn");
    assert!(
      prolog_pos > bg_pos,
      "Prolog drawn before (and thus hidden under) the background rect: {svg}"
    );
  }

  #[test]
  fn test_plot_prolog_nested_box_without_marker() {
    // Regression: a box head nested inside an explicit `\*Head[...]` box
    // without its own `\*` marker — valid Wolfram linear syntax, since a
    // further box call stays in "box mode" once already inside one — was
    // left as literal box-source text instead of being parsed recursively.
    // A Wolfram Demonstration's axis label
    // `\!\(\*SuperscriptBox[\(x\), FractionBox[\(p\), \(q\)]]\)` rendered
    // its superscript as the raw text "FractionBox[p, q]" instead of the
    // fraction p/q.
    clear_state();
    let svg = interpret(
      "ExportString[Plot[x, {x, 0, 1}, Prolog -> {Text[\"\\!\\(\\*SuperscriptBox[\\(x\\), FractionBox[\\(p\\), \\(q\\)]]\\)\", {0.5, 0.5}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !svg.contains("FractionBox"),
      "raw box source leaked into SVG: {svg}"
    );
    // The exponent is the fraction itself, `p` stacked over `q`.
    let p_pos = svg.find(">p</text>").expect("numerator p");
    let bar_pos = svg[p_pos..].find("<line ").expect("fraction bar") + p_pos;
    assert!(
      svg[bar_pos..].contains(">q</text>"),
      "expected the nested fraction to stack p over q: {svg}"
    );
  }

  #[test]
  fn test_plot_overlay_text_row_stacks_fraction() {
    // Regression: a `Text` label in a plot's `Prolog`/`Epilog` whose `Row`
    // holds a quotient (`Row[{"y = 1 + ", 1/x}]`) printed the quotient as
    // the text `1/x`; `Graphics` — and Wolfram — stack the numerator over
    // the denominator with a fraction line between them.
    clear_state();
    for (option, label) in [
      ("Prolog", "Row[{\"y = 1 + \", 1/x}]"),
      ("Epilog", "Row[{\"y = 1 + \", 1/x}]"),
      (
        "Prolog",
        "Style[Row[{\"y = \", 1/Style[\"x\", Italic]}], Medium]",
      ),
      ("Epilog", "Row[{\"r = \", (a + b)/c, \" units\"}]"),
      ("Epilog", "x^2/y"),
    ] {
      let svg = interpret(&format!(
        "ExportString[Plot[x, {{x, 0, 1}}, {option} -> \
         {{Text[{label}, {{0.5, 0.5}}]}}], \"SVG\"]"
      ))
      .unwrap();
      // The label is embedded as its own picture, after the plot's.
      let (start, _) = svg
        .match_indices("<svg x=\"")
        .last()
        .unwrap_or_else(|| panic!("{option} {label}: no picture: {svg}"));
      let picture = &svg[start..];
      let picture = &picture[..picture.find("</svg>").unwrap()];
      assert!(
        picture.contains("<line"),
        "{option} {label}: expected a fraction line: {picture}"
      );
      assert!(
        !["1/x", "/c<", "/y<"]
          .iter()
          .any(|flat| picture.contains(flat)),
        "{option} {label}: fraction was flattened: {picture}"
      );
    }
  }

  #[test]
  fn test_plot_overlay_stacked_label_takes_style_color_and_offset() {
    // The stacked label's own `Style` color draws its text and its
    // fraction bar, and `Text[label, pos, {-1, 0}]` puts the label's left
    // edge on the anchor: the picture is padded on the left by its own
    // width, so its middle — where the label starts — is the middle of the
    // centered label.
    clear_state();
    let span_of = |offset: &str| {
      let svg = interpret(&format!(
        "ExportString[Plot[x, {{x, 0, 1}}, Epilog -> {{Text[Style[Row[{{\
         \"y = \", 1/x}}], Red], {{0.5, 0.5}}{offset}]}}], \"SVG\"]"
      ))
      .unwrap();
      let (start, _) = svg
        .match_indices("<svg x=\"")
        .last()
        .unwrap_or_else(|| panic!("no embedded label: {svg}"));
      let label = &svg[start..];
      assert!(
        label.contains("color=\"rgb(255,0,0)\""),
        "label not drawn in its Style color: {label}"
      );
      let attr = |name: &str| {
        let key = format!(" {name}=\"");
        let start = label.find(&key).expect("attribute") + key.len();
        label[start..]
          .split('"')
          .next()
          .and_then(|v| v.parse::<f64>().ok())
          .unwrap_or_else(|| panic!("no {name}: {label}"))
      };
      (attr("x"), attr("width"))
    };
    let (x, width) = span_of("");
    let (left_x, left_width) = span_of(", {-1, 0}");
    assert!(
      (left_width - 2.0 * width).abs() < 1.0,
      "{width} {left_width}"
    );
    let (center, left_edge) = (x + width / 2.0, left_x + left_width / 2.0);
    assert!(
      (center - left_edge).abs() < 1.0,
      "left-anchored label starts at {left_edge}, anchor at {center}"
    );
  }

  #[test]
  fn test_plot_overlay_plain_text_stays_one_line() {
    // A label without stacked material is still one `<text>` run.
    clear_state();
    let svg = interpret(
      "ExportString[Plot[x, {x, 0, 1}, Prolog -> {Text[Row[{\"y = \", \
       Style[\"x\", Italic]}], {0.5, 0.5}]}], \"SVG\"]",
    )
    .unwrap();
    let prolog = &svg[svg.find("prologClip").expect("prolog group")..];
    let prolog = &prolog[..prolog.find("</g>").unwrap()];
    assert!(prolog.contains("<text"), "{prolog}");
    assert!(!prolog.contains("<line"), "{prolog}");
  }

  #[test]
  fn test_row_item_with_inline_fraction_box_stacks_fraction() {
    // Regression: a `Row`/`Column` item holding linear-syntax
    // `\!\(\*FractionBox[…]\)` (a Demonstration's "percentage change =
    // amount of change / original amount" caption) was flattened to the
    // text `x/y` instead of a numerator stacked over a fraction line.
    clear_state();
    for code in [
      "ExportString[Row[{\"a = \\!\\(\\*FractionBox[\\(x\\), \\(y\\)]\\) b\"}], \"SVG\"]",
      "ExportString[Column[{\"a\", Style[\"q = \\!\\(\\*FractionBox[\\(x\\), \\(y\\)]\\)\", 20]}], \"SVG\"]",
    ] {
      let svg = interpret(code).unwrap();
      assert!(svg.contains("<line"), "expected a fraction line: {svg}");
      assert!(!svg.contains("x/y"), "fraction was flattened: {svg}");
    }
  }

  #[test]
  fn test_row_and_column_items_with_a_quotient_stack_the_fraction() {
    // Regression: a `Row`/`Column` item holding a symbolic quotient — or a
    // held continued fraction a `Fold` builds with `HoldForm` — was printed
    // as one line of `1/(a + 1/(b + …))` text instead of stacked fractions.
    clear_state();
    for code in [
      "ExportString[Row[{1/(1 + x), \" = y\"}], \"SVG\"]",
      "ExportString[Row[{2/3, \" of it\"}], \"SVG\"]",
      "ExportString[Column[{\"a\", (p + q)/r}], \"SVG\"]",
      "ExportString[Row[{Fold[HoldForm[1/(#2 + #1)] &, 0, {3, 2, 1}], \" = c\"}], \"SVG\"]",
    ] {
      let svg = interpret(code).unwrap();
      assert!(
        svg.contains("<line"),
        "expected a fraction line: {code}\n{svg}"
      );
      assert!(
        !svg.contains(">1/(") && !svg.contains(">2/3<"),
        "fraction was flattened: {code}\n{svg}"
      );
    }
    // Items without a quotient keep their plain text.
    let plain =
      interpret("ExportString[Row[{x^2, \" = y\"}], \"SVG\"]").unwrap();
    assert!(
      !plain.contains("<line"),
      "unexpected fraction line: {plain}"
    );
  }

  #[test]
  fn test_doubly_styled_row_with_a_formula_stacks_it() {
    // Regression: a styled `Row` holding a radical or a quotient, set
    // inside another `Style` (directly, or as an item of a styled `Row`),
    // was flattened into one line of text — the radical drawn as `√` with
    // a broken overline decoration, the quotient as `x/y`.
    clear_state();
    for code in [
      "ExportString[Style[Row[{\"x\", Style[Row[{\"b = \", Sqrt[u^2 - v^2]}], Red]}], Gray], \"SVG\"]",
      "ExportString[Style[Row[{\"x\", Style[Row[{\"b = \", u/v}], Red]}], 14], \"SVG\"]",
      "ExportString[Style[Style[Row[{\"b = \", Sqrt[u + v]}], Red], Gray], \"SVG\"]",
      "ExportString[Style[Style[Row[{\"b = \", u/v}], Red], Gray], \"SVG\"]",
      "ExportString[Text@Style[Column[{\"e\", Row[{Style[Row[{\"c = \", 1.}], Gray], \", \", Style[Row[{Style[\"b\", Italic, 16], \" = \", Sqrt[Style[\"a\", Italic, 16]^2 - Style[\"c\", Italic, 16]^2]}], Gray]}]}, Alignment -> Center], Gray, 14], \"SVG\"]",
    ] {
      let svg = interpret(code).unwrap();
      assert!(
        !svg.contains("text-decoration=\"overline\"") && !svg.contains(">u/v<"),
        "formula was flattened into text: {code}\n{svg}"
      );
      assert!(
        svg.contains("<path") || svg.contains("<line"),
        "expected a radical or fraction rule: {code}\n{svg}"
      );
    }
    // A doubly styled row of plain text stays one line of text.
    let svg = interpret(
      "ExportString[Style[Style[Row[{\"b\", \"c\"}], Red], Gray], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("<path") && !svg.contains("<line"), "{svg}");
  }

  #[test]
  fn test_styled_formula_rules_take_the_font_color() {
    // Regression: a colored `Style` around a fraction or radical colored
    // its glyphs but left the fraction bar and the radical sign black.
    clear_state();
    for code in [
      "ExportString[Row[{\"x\", Style[u/v, Red]}], \"SVG\"]",
      "ExportString[Style[Row[{\"x\", Sqrt[u + v]}], Red], \"SVG\"]",
    ] {
      let svg = interpret(code).unwrap();
      assert!(
        svg.contains("<g fill=\"rgb(255,0,0)\" color=\"rgb(255,0,0)\">"),
        "rules not set in the font color: {code}\n{svg}"
      );
    }
  }

  #[test]
  fn test_row_item_rule_relation_or_list_with_a_quotient_stacks_it() {
    // Regression: a `Row` item whose quotient sits inside a rule, a
    // relation or a list (`a -> x/y`, `Subscript[u, 0] -> -1/Sqrt[3]`) was
    // printed as one line of `a → x/y` text instead of a stacked fraction.
    clear_state();
    for code in [
      "ExportString[Row[{a -> x/y, \" b\"}], \"SVG\"]",
      "ExportString[Row[{a == 1/x, \" b\"}], \"SVG\"]",
      "ExportString[Row[{{x/y, 2}, \" b\"}], \"SVG\"]",
      "ExportString[Row[{Subscript[Style[\"U\", Italic], \"0\"] -> -1/Sqrt[3], Spacer[10], b}], \"SVG\"]",
    ] {
      let svg = interpret(code).unwrap();
      assert!(
        svg.contains("<line"),
        "expected a fraction line: {code}\n{svg}"
      );
      assert!(
        !svg.contains("/y<") && !svg.contains("/x<") && !svg.contains("/√"),
        "fraction was flattened: {code}\n{svg}"
      );
    }
    // Rules and lists without a quotient keep their plain text.
    for code in [
      "ExportString[Row[{a -> x, \" b\"}], \"SVG\"]",
      "ExportString[Row[{{1, 2}, \" b\"}], \"SVG\"]",
    ] {
      let svg = interpret(code).unwrap();
      assert!(!svg.contains("<line"), "unexpected fraction line: {svg}");
    }
  }

  #[test]
  fn test_text_grid_result_sets_fractions_one_script_level_down() {
    // Regression: a `Text@Grid[…]` result (a Manipulate body showing a
    // table of fractions) drew its fractions at the full text size; Wolfram
    // sets math inside text one script level down, at 3/4 of the size.
    clear_state();
    let r =
      interpret_with_stdout("Text[Grid[{{a, 1/9}, {b, 2/27}}, Frame -> All]]")
        .unwrap();
    let svg = r.graphics.expect("expected the table to be drawn");
    assert!(svg.contains("<line"), "{svg}");
    assert!(svg.contains("font-size=\"10.5\""), "{svg}");
    assert!(!svg.contains("font-size=\"14.0\""), "{svg}");
  }

  #[test]
  fn test_styled_row_quotient_stacks_the_fraction_at_its_size() {
    // Regression: `Style[Row[{a/b, " = ", 3}], 20]` pushes its style into
    // the row's items, and the resulting `Style[a/b, 20]` item was written
    // as the one-line `a/b` text instead of a stacked fraction.
    clear_state();
    for code in [
      "ExportString[Style[Row[{a/b, \" = \", 3}], 20], \"SVG\"]",
      "ExportString[Row[{Style[(p + q)/r, 20], \" = \", 3}], \"SVG\"]",
      "ExportString[Text[Style[Row[{Style[\"u\", Red]/Style[\"v\", Blue], \" = \", 3}], 20]], \"SVG\"]",
    ] {
      let svg = interpret(code).unwrap();
      assert!(
        svg.contains("<line"),
        "expected a fraction line: {code}\n{svg}"
      );
      // Inside `Text` the fraction sits one script level down (3/4 size).
      let size = if code.contains("Text[") {
        "15.0"
      } else {
        "20.0"
      };
      assert!(
        svg.contains(&format!("font-size=\"{size}\"")),
        "fraction must take the style's size: {code}\n{svg}"
      );
      assert!(
        !svg.contains("a/b<"),
        "fraction was flattened: {code}\n{svg}"
      );
    }
    let colored = interpret(
      "ExportString[Style[Row[{Style[\"u\", Red]/Style[\"v\", Blue]}], 20], \"SVG\"]",
    )
    .unwrap();
    assert!(
      colored.contains("rgb(255,0,0)") && colored.contains("rgb(0,0,255)"),
      "numerator and denominator keep their colors:\n{colored}"
    );
  }

  #[test]
  fn test_style_opacity_fades_row_text_and_fractions() {
    // Regression: `Style[…, Opacity[a]]` was ignored for text, so a
    // readout meant to be hidden with `Opacity[0]` stayed visible.
    clear_state();
    let svg = interpret(
      "ExportString[Row[{Style[\"xy\", Opacity[0.5]], \"z\"}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("opacity=\"0.5\""), "text must fade:\n{svg}");
    assert_eq!(
      svg.matches("opacity=").count(),
      1,
      "only the styled item fades:\n{svg}"
    );
    let hidden = interpret(
      "ExportString[Style[Row[{a/b, \" = \", 3}], 20, Opacity[0]], \"SVG\"]",
    )
    .unwrap();
    assert!(
      hidden.contains("<g opacity=\"0\">"),
      "the stacked fraction must fade:\n{hidden}"
    );
    assert_eq!(
      hidden.matches("opacity=\"0\"").count(),
      3,
      "every item of the row must fade:\n{hidden}"
    );
  }

  #[test]
  fn test_grid_cell_padded_form_of_grid_draws_the_grid() {
    // Regression: `Text[PaddedForm[Grid[…], spec]]` as a grid cell printed
    // the inner `Grid[…]` source instead of drawing the table with its
    // numbers formatted.
    clear_state();
    for head in ["PaddedForm", "NumberForm"] {
      let svg = interpret(&format!(
        "ExportString[Grid[{{{{Text[{head}[Grid[{{{{\"a\", Item[\"b\", Background -> LightGray]}}, {{\"c\", 0.5}}}}], {{4, 4}}]]}}}}], \"SVG\"]"
      ))
      .unwrap();
      assert!(!svg.contains("Grid["), "grid source printed: {svg}");
      assert!(!svg.contains("Item["), "item source printed: {svg}");
      assert!(svg.contains(">0.5000<"), "number not formatted: {svg}");
    }
  }

  #[test]
  fn test_grid_cell_number_form_of_styled_text_grid_draws_the_grid() {
    // Regression: `NumberForm[Text[Style[Grid[…], n]], digits]` (the head
    // `N`/`Chop` leave behind) printed the `Text[Grid[…]]` source, widening
    // the enclosing row, instead of drawing the table.
    clear_state();
    let svg = interpret(
      "ExportString[Grid[{{NumberForm[Text[Style[Grid[{{\"a\", 0.33333}}, Frame -> True], 11]], 3]}}], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("Grid["), "grid source printed: {svg}");
    assert!(!svg.contains("Text["), "text source printed: {svg}");
    assert!(svg.contains(">0.333<"), "number not formatted: {svg}");
  }

  #[test]
  fn test_plot_label_row_with_option_does_not_print_the_option() {
    // Regression: `Row[{…}, ImageMargins -> 1]` in a `PlotLabel` took the
    // option for a separator and wrote `ImageMargins -> 1` between items.
    clear_state();
    let svg = interpret(
      "ExportString[Plot[x, {x, 0, 1}, PlotLabel -> Style[Row[{\"a\", \" = \", 1, \" bar\"}, ImageMargins -> 1], 17]], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("ImageMargins"), "option leaked: {svg}");
    assert!(svg.contains("a = 1 bar"), "label lost its text: {svg}");
  }

  #[test]
  fn test_input_form_of_sequence_keeps_nested_row() {
    // Regression: InputForm of `Sequence[…]` used the OutputForm renderer,
    // which concatenates its items and flattened a nested `Row[{…}]` into
    // plain text (breaking a Manipulate body that assigns `opts = Sequence[…]`).
    clear_state();
    assert_eq!(
      interpret(
        "ToString[Hold[o = Sequence[a -> Row[{\"a\", 1}]]], InputForm]"
      )
      .unwrap(),
      "Hold[o = Sequence[a -> Row[{\"a\", 1}]]]"
    );
  }

  #[test]
  fn test_solve_quadratic_negative_leading_coefficient_ascending() {
    // Regression: machine-real and rational negative leading coefficients
    // listed the roots in descending order; Solve lists them ascending.
    clear_state();
    assert_eq!(
      interpret("Solve[-1.5*x^2 - 2*x + 3 == 0, x]").unwrap(),
      "{{x -> -2.23013858660781}, {x -> 0.8968052532744765}}"
    );
    // Machine roots come from the cancellation-free formula, q/a and c/q,
    // as in wolframscript.
    assert_eq!(
      interpret("Solve[x^2 - 2. == 0, x]").unwrap(),
      "{{x -> -1.4142135623730951}, {x -> 1.414213562373095}}"
    );
    assert_eq!(
      interpret("Solve[-3/2*x^2 - 2*x + 3 == 0, x]").unwrap(),
      "{{x -> (-2 - Sqrt[22])/3}, {x -> (-2 + Sqrt[22])/3}}"
    );
  }

  #[test]
  fn test_row_width_counts_non_ascii_characters_once() {
    // Regression: a string item's display width was its UTF-8 byte length,
    // so each `×`/`÷` counted as two characters and a Row/Grid holding
    // arithmetic captions came out wider than the same ASCII text.
    clear_state();
    let width = |code: &str| -> u32 {
      let svg = interpret(code).unwrap();
      let w = svg.split("width=\"").nth(1).unwrap();
      w.split('"').next().unwrap().parse().unwrap()
    };
    assert_eq!(
      width("ExportString[Row[{\"a × b ÷ c\"}], \"SVG\"]"),
      width("ExportString[Row[{\"a x b / c\"}], \"SVG\"]")
    );
  }

  #[test]
  fn test_graphics_text_lowers_subscript_without_unicode_form() {
    // Unicode has no subscript capital N, so `F_N` used to draw as a flat
    // "FN". The subscript is now lowered with a `<tspan>` instead; the
    // one-letter symbols of the box are italic, as with a digit script.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Text[\"\\!\\(\\*SubscriptBox[\\(F\\), \\(N\\)]\\) cos\", {0, 0}]], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains(
        "<tspan font-style=\"italic\">F</tspan><tspan \
font-style=\"italic\" baseline-shift=\"sub\" font-size=\"90%\">N</tspan> cos"
      ),
      "expected lowered N in SVG, got: {svg}"
    );
  }

  #[test]
  fn test_graphics_text_lowers_letter_subscripts_alike() {
    // A letter with a Unicode subscript glyph (`a` -> `ₐ`) used to be folded
    // into that glyph while one without (`b`) was lowered, so `l_a` drew in
    // a fallback font next to a lowered `l_b`. Every letter subscript is now
    // lowered the same way; digits keep their Unicode glyphs.
    for letter in ["a", "b", "x", "i"] {
      clear_state();
      let svg = interpret(&format!(
        "ExportString[Graphics[Text[\"\\!\\(\\*SubscriptBox[\\(l\\), \\({letter}\\)]\\)\", {{0, 0}}]], \"SVG\"]"
      ))
      .unwrap();
      assert!(
        svg.contains(&format!(
          "><tspan font-style=\"italic\">l</tspan><tspan \
font-style=\"italic\" baseline-shift=\"sub\" font-size=\"90%\">{letter}</tspan><"
        )),
        "{letter}: {svg}"
      );
    }
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Text[Subscript[x, i], {0, 0}]], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains(
        "<tspan font-style=\"italic\" baseline-shift=\"sub\" \
font-size=\"90%\">i</tspan>"
      ),
      "{svg}"
    );
    assert!(!svg.contains('ᵢ'), "{svg}");
  }

  #[test]
  fn test_graphics_text_renders_inline_box_notation() {
    // A notebook `Text[…]` label can carry its typeset content as inline
    // `\!\(\*…\)` box notation — the front end's linear-syntax form for a
    // sub/superscript, e.g. `Text["\!\(\*SubscriptBox[\(X\), \(3\)]\)",
    // pos]` for "X₃". Regression: this used to draw the private-use box
    // markers and box source literally instead of the Unicode glyph.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Text[\"\\!\\(\\*SubscriptBox[\\(X\\), \\(3\\)]\\)\", {0, 0}]], \"SVG\"]",
    )
    .unwrap();
    // The one-letter symbol of the box code is a math variable, set in
    // italics like the rest of a graphic's `TraditionalForm` text.
    assert!(
      svg.contains("<tspan font-style=\"italic\">X</tspan>₃<"),
      "expected X₃ in SVG, got: {svg}"
    );
    assert!(
      !svg.contains("SubscriptBox"),
      "raw box source leaked into SVG: {svg}"
    );

    clear_state();
    let svg_super = interpret(
      "ExportString[Graphics[Text[\"\\!\\(\\*SuperscriptBox[\\(x\\), \\(2\\)]\\)\", {0, 0}]], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg_super.contains("<tspan font-style=\"italic\">x</tspan>²<"),
      "expected x² in SVG, got: {svg_super}"
    );

    // The same escape nested inside a `Row` label (how a Demonstration
    // typically mixes plain text with a typeset sub-expression).
    clear_state();
    let svg_row = interpret(
      "ExportString[Graphics[Text[Row[{\"d\", \"\\!\\(\\*SubscriptBox[\\(X\\), \\(6\\)]\\)\"}], {0, 0}]], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg_row.contains(">d<tspan font-style=\"italic\">X</tspan>₆<"),
      "expected dX₆ in SVG, got: {svg_row}"
    );
  }

  #[test]
  fn test_graphics_text_superscript_without_unicode_glyph_is_raised() {
    // Regression: an exponent with no Unicode superscript glyph (`θ^*`,
    // a letter like `q`, or several words) was written out after a caret
    // ("θ^*") instead of being typeset as a raised, smaller script.
    let raised = "<tspan baseline-shift=\"super\" font-size=\"90%\">";
    for (code, base, script) in [
      (
        // A one-letter symbol in box code is italic.
        "Text[\"\\!\\(\\*SuperscriptBox[\\(θ\\), \\(*\\)]\\)\", {0, 0}]",
        "<tspan font-style=\"italic\">θ</tspan>",
        "*",
      ),
      ("Text[Superscript[\"θ\", \"*\"], {0, 0}]", "θ", "*"),
      (
        "Text[Superscript[e, \"j k L\"], {0, 0}]",
        "<tspan font-style=\"italic\">e</tspan>",
        "j k L",
      ),
    ] {
      clear_state();
      let svg =
        interpret(&format!("ExportString[Graphics[{{{code}}}], \"SVG\"]"))
          .unwrap();
      assert!(
        svg.contains(&format!(">{base}{raised}{script}</tspan></text>")),
        "expected a raised superscript for {code}: {svg}"
      );
      assert!(!svg.contains('^'), "caret leaked for {code}: {svg}");
    }
  }

  #[test]
  fn test_graphics_inset_box_draws_its_cell_and_row_box_text() {
    // Regression: `InsetBox[…]` (the box form of `Inset`, as a hand-drawn
    // diagram stores its labels) was dropped from the picture.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{Blue, \
         InsetBox[Cell[\"pump\", \"Text\", GeneratedCell -> False], {0.2, 0.3}, {-1, 0}], \
         InsetBox[RowBox[{\"Q\", Cell[\"\"]}], {0.6, 0.6}], \
         InsetBox[SubscriptBox[\"T\", \"in\"], {0.8, 0.2}]}, \
         PlotRange -> {{0, 1}, {0, 1}}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains(">pump<"), "Cell label missing: {svg}");
    assert!(!svg.contains(">Text<"), "Cell style drawn as text: {svg}");
    assert!(svg.contains(">Q<"), "RowBox label missing: {svg}");
    assert!(svg.contains("in"), "SubscriptBox label missing: {svg}");
    assert!(!svg.contains("InsetBox"), "box source leaked: {svg}");
  }

  #[test]
  fn test_graphics_text_inset_size_is_not_a_direction() {
    // Regression: the 4th argument of `Inset[text, pos, opos, size]` was
    // passed on as `Text`'s direction, turning the label by the size
    // vector; the label's direction is the first vector of the 5th
    // argument instead.
    clear_state();
    let sized = interpret(
      "ExportString[Graphics[{Inset[\"abc\", {0, 0}, Center, {3, 1}]}, \
         PlotRange -> 1], \"SVG\"]",
    )
    .unwrap();
    let plain = interpret(
      "ExportString[Graphics[{Inset[\"abc\", {0, 0}, Center]}, \
         PlotRange -> 1], \"SVG\"]",
    )
    .unwrap();
    assert!(!sized.contains("rotate("), "size turned the label: {sized}");
    assert_eq!(sized, plain);

    let turned = interpret(
      "ExportString[Graphics[{Inset[\"abc\", {0, 0}, Center, Automatic, \
         {{0, 1}, {-1, 0}}]}, PlotRange -> 1], \"SVG\"]",
    )
    .unwrap();
    let text_turned = interpret(
      "ExportString[Graphics[{Text[\"abc\", {0, 0}, {0, 0}, {0, 1}]}, \
         PlotRange -> 1], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(turned, text_turned);
  }

  #[test]
  fn test_graphics_inset_text_grid_and_column_labels() {
    // Regression: `Inset[Style[Grid[{{"…"}}, opts], size], pos]` (how a
    // Demonstration captions a diagram) drew the literal `Grid[{{…}}, …]`
    // source instead of the label text.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Inset[Style[Grid[{{\"alpha\", \"beta\"}, {\"gamma\"}}, Frame -> True, ItemSize -> {30, Automatic}], 11], {0, 0}]], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("Grid["), "Grid source leaked: {svg}");
    assert!(svg.contains("alpha"), "missing label text: {svg}");
    assert!(svg.contains("beta"), "missing label text: {svg}");
    assert!(svg.contains("gamma"), "missing label text: {svg}");

    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Text[Column[{\"one\", \"two\"}], {0, 0}]], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("Column["), "Column source leaked: {svg}");
    assert!(svg.contains("one") && svg.contains("two"));
  }

  #[test]
  fn test_graphics_inset_spanned_grid_measures_text_proportionally() {
    // Regression: an `Inset[Grid[…]]` with a merged heading
    // (`SpanFromLeft`) sized its columns at the fixed advance of output
    // text, although a graphic sets its insets in the proportional text
    // face, so a column of narrow glyphs was as wide as one of broad
    // glyphs and the cells sat far apart.
    // The same holds for a grid in a `Style` of its own (a colored
    // caption), whose directives and the graphic's face both apply.
    for grid in [
      "Grid[{{\"title\", SpanFromLeft}, {\"iiii\", \"WWWW\"}}]",
      "Style[Grid[{{\"title\", SpanFromLeft}, {\"iiii\", \"WWWW\"}}], Red]",
    ] {
      clear_state();
      let svg = interpret(&format!(
        "ExportString[Graphics[Inset[{grid}, {{0, 0}}]], \"SVG\"]"
      ))
      .unwrap();
      let center_x = |label: &str| -> f64 {
        let end = svg.find(&format!(">{label}</text>")).unwrap();
        let tag = &svg[svg[..end].rfind("<text").unwrap()..end];
        let start = tag.find(" x=\"").unwrap() + 4;
        let len = tag[start..].find('"').unwrap();
        tag[start..start + len].parse().unwrap()
      };
      let narrow = 2.0 * center_x("iiii");
      let broad = 2.0 * (center_x("WWWW") - narrow);
      assert!(
        broad > 1.5 * narrow,
        "{grid}: narrow column {narrow} vs broad column {broad}: {svg}"
      );
    }
  }

  #[test]
  fn test_inset_plot_honors_object_position() {
    // Regression: `Inset[plot, pos, opos, size]` centered the plot on `pos`
    // and ignored `opos`, the point of the plot's own data coordinates that
    // lands on `pos` — both inside `Graphics` and in a plot's `Epilog`.
    let unit =
      "u = ParametricPlot[{Cos[t], Sin[t]}, {t, 0, 2 Pi}, Axes -> None];";
    let render = |wrap: &str, opos: &str| {
      clear_state();
      interpret(&format!(
        "{unit} ExportString[{}, \"SVG\"]",
        wrap.replace("OPOS", opos)
      ))
      .unwrap()
    };
    let in_graphics =
      "Graphics[Inset[u, {0, 0}, OPOS, 1], PlotRange -> {{-3, 3}, {-2, 2}}]";
    let in_epilog = "ParametricPlot[{t, t}, {t, 0, 1}, Frame -> True, \
       PlotRange -> {{-3, 3}, {-2, 2}}, \
       Epilog -> Inset[u, {0, 0}, OPOS, 1]]";
    for wrap in [in_graphics, in_epilog] {
      let centered = render(wrap, "{0, 0}");
      let default = render(wrap, "Automatic");
      let right_edge = render(wrap, "{1, 0}");
      let left_edge = render(wrap, "{-1, 0}");
      assert_eq!(centered, default, "{wrap}");
      assert_ne!(centered, right_edge, "{wrap}");
      assert_ne!(right_edge, left_edge, "{wrap}");
    }
  }

  #[test]
  fn test_graphics_text_pane_wraps_to_width() {
    // Regression: `Text[Pane[str, width], pos]` (an Inset's label sized by
    // a slider) drew the literal `Pane[…]` source on one clipped line
    // instead of the text wrapped to the pane's width.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Text[Pane[\"alpha beta gamma delta epsilon zeta\", 60], {0, 0}]], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("Pane["), "Pane source leaked: {svg}");
    assert!(
      svg.contains(">alpha beta<"),
      "first line not wrapped: {svg}"
    );
    assert!(svg.contains(">gamma delta<"), "second line missing: {svg}");

    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Text[Pane[\"alpha beta\"], {0, 0}]], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains(">alpha beta<") && !svg.contains("Pane["));
  }

  #[test]
  fn test_graphics_text_pane_of_style_applies_its_directives() {
    // Regression: in `Text[Pane[Style[str, TextAlignment -> Left, size],
    // w], pos]` the `Style` inside the `Pane` was ignored: the label kept
    // the default font size, its lines stayed centered, and it wrapped
    // as if set in that default font.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{Text[Pane[Style[\"aaaa aaaa aaaa aaaa aaaa\", \
       TextAlignment -> Left, 20], 120], {0, 0}], Point[{{-1, -1}, {1, 1}}]}, \
       ImageSize -> 400], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("Pane["), "Pane source leaked: {svg}");
    assert!(svg.contains("font-size=\"20\""), "Style size lost: {svg}");
    assert!(
      svg.contains("text-anchor=\"start\""),
      "TextAlignment -> Left lost: {svg}"
    );
    // At 20 points an `a` is about 11 points wide, so two 4-letter words
    // (about 95 points) fit in the 120-point pane and a third does not.
    assert!(svg.contains(">aaaa aaaa<"), "not wrapped at 20pt: {svg}");
    assert!(!svg.contains("aaaa aaaa aaaa"), "wrapped too wide: {svg}");
    // The left-aligned lines hang from the pane's left edge, 60 points
    // left of the anchor at the center of the 400-point-wide picture.
    let x = svg
      .split("text-anchor=\"start\"")
      .next()
      .and_then(|head| head.rsplit("<text x=\"").next())
      .and_then(|t| t.split('"').next())
      .and_then(|n| n.parse::<f64>().ok())
      .expect("text x");
    assert!((x - 140.0).abs() < 2.0, "left edge at {x}: {svg}");
  }

  #[test]
  fn test_framed_pane_text_and_defer_in_grid_cell() {
    // Regression: a text `Framed[Pane[x, size]]` printed the literal
    // `Pane[…]` source, and a `Defer[expr]` grid cell kept its wrapper
    // instead of showing `expr` alone.
    clear_state();
    let svg = interpret(
      "ExportString[Grid[{{Framed[Pane[x, {Automatic, 40}]], Defer[1 + y]}}], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("Pane["), "Pane source leaked: {svg}");
    assert!(!svg.contains("Defer["), "Defer wrapper leaked: {svg}");
    assert!(svg.contains(">x<") && svg.contains("1 + y"));
  }

  #[test]
  fn test_graphics_scaled_inset_anchor_does_not_stretch_range() {
    // Regression: an `ImageScaled` inset anchor (a fraction such as 0.5)
    // was taken for a data point, so the range grew to include it and a
    // position-less `Text` at the origin landed in a corner.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{Text[\"hi\"], Inset[Graphics[Disk[], ImageSize -> 5], ImageScaled[{0.5, 0.5}]]}, ImageSize -> 144], \"SVG\"]",
    )
    .unwrap();
    assert!(
      // The middle of the 143 px drawing area (a bare picture keeps a
      // point on its right and bottom).
      svg.contains("<text x=\"71.50\" y=\"71.50\""),
      "label not centered: {svg}"
    );
  }

  #[test]
  fn test_graphics_inset_framed_swatch_legend() {
    // Regression: `Inset[Framed[Style[Column[{Grid[{{swatch, "label"}}]}], …]],
    // pos]` (a hand-built legend) drew the literal `Column[{Grid[{{Graphics[…`
    // source because `Style` hid the picture inside from the layout check.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{Line[{{0, 0}, {1, 1}}], Inset[Framed[Style[Column[{Grid[{{Graphics[{Red, Rectangle[{0, 0}, {1, 1}]}, ImageSize -> 6], Style[\"Demand\", 10]}}], Grid[{{Graphics[{Blue, Rectangle[{0, 0}, {1, 1}]}, ImageSize -> 6], Style[\"Cost\", 10]}}]}], \"TR\", ShowStringCharacters -> False], RoundingRadius -> 4], ImageScaled[{0.79, 0.79}]]}], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("Column["), "Column source leaked: {svg}");
    assert!(!svg.contains("Graphics["), "Graphics source leaked: {svg}");
    assert!(svg.contains("Demand") && svg.contains("Cost"));

    clear_state();
    let svg = interpret(
      "ExportString[Style[Column[{Graphics[Disk[]], \"x\"}], 10], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("Disk["), "Graphics source leaked: {svg}");
  }

  #[test]
  fn test_graphics_inset_panel_draws_plate() {
    // Regression: `Inset[Panel[…], pos]` (a readout table placed on a
    // diagram) printed the literal `Panel[Text[Grid[…]]]` source instead
    // of drawing the panel's plate with its content.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{Circle[], Inset[Panel[Text[Grid[{{\"speed\", 12}, {\"power\", 3.5}}, Alignment -> Left]]], {0, 0}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("Panel["), "Panel source leaked: {svg}");
    assert!(!svg.contains("Grid["), "Grid source leaked: {svg}");
    assert!(
      svg.contains("fill=\"rgb(245,245,245)\""),
      "no panel plate: {svg}"
    );
    assert!(svg.contains(">speed<") && svg.contains(">3.5<"), "{svg}");

    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{Inset[Panel[\"hi\"], Scaled[{0.2, 0.5}]], Point[{1, 1}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("Panel["), "Panel source leaked: {svg}");
  }

  #[test]
  fn test_panel_and_framed_image_size_width() {
    // `ImageSize -> w` sets the outer width of a `Panel`/`Framed` box; a
    // size narrower than the content leaves the box at its natural size.
    clear_state();
    let svg =
      interpret("ExportString[Panel[\"hi\", ImageSize -> 100], \"SVG\"]")
        .unwrap();
    assert!(svg.starts_with("<svg width=\"100\""), "{svg}");
    let svg = interpret(
      "ExportString[Framed[\"hi\", ImageSize -> {120, 50}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.starts_with("<svg width=\"120\" height=\"50\""), "{svg}");
    let natural =
      interpret("ExportString[Panel[\"some longer text\"], \"SVG\"]").unwrap();
    let narrow = interpret(
      "ExportString[Panel[\"some longer text\", ImageSize -> 10], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(
      natural.split('\n').next(),
      narrow.split('\n').next(),
      "narrow ImageSize shrank the panel"
    );
  }

  #[test]
  fn test_greater_less_slant_equal_operators() {
    // `\[GreaterSlantEqual]` (⩾, U+2A7E) and `\[LessSlantEqual]` (⩽,
    // U+2A7D) are glyph variants of GreaterEqual/LessEqual that a
    // Demonstration's box notation resolves to literal Unicode characters
    // once extracted from a notebook cell. Regression: the parser only
    // recognized the plain ≥/≤ (U+2265/U+2264) forms as comparison
    // operators, so `q⩾q1` failed to parse at all.
    clear_state();
    assert_eq!(interpret("3\u{2A7E}2").unwrap(), "True");
    assert_eq!(interpret("2\u{2A7E}3").unwrap(), "False");
    assert_eq!(interpret("2\u{2A7E}2").unwrap(), "True");
    clear_state();
    assert_eq!(interpret("2\u{2A7D}3").unwrap(), "True");
    assert_eq!(interpret("3\u{2A7D}2").unwrap(), "False");
    assert_eq!(interpret("2\u{2A7D}2").unwrap(), "True");
    // The chained/mixed form parses as a Comparison, same as `<=`/`>=`.
    clear_state();
    assert_eq!(interpret("1\u{2A7D}2\u{2A7D}3").unwrap(), "True");
    clear_state();
    assert_eq!(interpret("If[3\u{2A7E}2, \"yes\", \"no\"]").unwrap(), "yes");
  }

  #[test]
  fn test_inset_without_position_embeds_prerendered_object() {
    // `Inset[obj]` with no position sits at the origin, like
    // `Inset[obj, Automatic]`. An object embedded whole (an `Image` of any
    // channel count, a `Graphics3D`, a rendered plot) must still draw as a
    // picture. Regression: without a position they fell through to the
    // text path and printed `-Image-` / `-Graphics3D-` / `-Graphics-`.
    for (code, needle) in [
      ("Graphics[Inset[Image[RandomReal[1, {4, 4, 4}]]]]", "<image"),
      ("Graphics[Inset[Image[RandomReal[1, {4, 4, 3}]]]]", "<image"),
      (
        "Graphics[{Circle[], Inset[Image[RandomReal[1, {3, 5}]]]}]",
        "<image",
      ),
      ("Graphics[Inset[Graphics3D[Sphere[]]]]", "<svg"),
      ("Graphics[Inset[Plot[x, {x, 0, 1}]]]", "<svg"),
    ] {
      clear_state();
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      assert!(svg.contains(needle), "{code} did not embed: {svg}");
      for placeholder in ["-Image-", "-Graphics3D-", "-Graphics-"] {
        assert!(
          !svg.contains(placeholder),
          "{code} fell back to the {placeholder} text placeholder"
        );
      }
    }
  }

  #[test]
  fn test_inset_and_text_embed_rasterized_image() {
    // `Inset[img, pos]` and `Text[img, pos]` with `img` an already-rasterized
    // `Image[…]` (e.g. from `Rasterize[Graphics[…]]`) must draw the picture
    // itself, the way a Demonstration composites a small rendered icon into
    // a larger scene. Regression: both fell through to the plain-text path
    // and printed the object's `-Image-` short form as literal text instead.
    clear_state();
    let inset_svg = interpret(
      "h = Rasterize[Graphics[Disk[]]]; ExportString[Graphics[{Inset[h, {0, 0}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      inset_svg.contains("data:image/png;base64,"),
      "Inset of a rasterized image did not embed a PNG: {inset_svg}"
    );
    assert!(
      !inset_svg.contains("-Image-"),
      "Inset fell back to the -Image- text placeholder: {inset_svg}"
    );

    clear_state();
    let text_svg = interpret(
      "h = Rasterize[Graphics[Disk[]]]; ExportString[Graphics[{Text[h, {0, 0}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      text_svg.contains("data:image/png;base64,"),
      "Text of a rasterized image did not embed a PNG: {text_svg}"
    );
    assert!(
      !text_svg.contains("-Image-"),
      "Text fell back to the -Image- text placeholder: {text_svg}"
    );

    // A `Style[…]`-wrapped image (as a Demonstration writes to scale an
    // icon down with `Magnification`) still embeds instead of falling
    // through just because it is styled.
    clear_state();
    let styled_svg = interpret(
      "h = Rasterize[Graphics[Disk[]]]; ExportString[Graphics[{Inset[Style[h, Magnification -> .5], {0, 0}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      styled_svg.contains("data:image/png;base64,"),
      "Style-wrapped Inset did not embed a PNG: {styled_svg}"
    );

    // Plain text content is unaffected — still drawn as a label, not
    // mistaken for a picture.
    clear_state();
    let plain_svg =
      interpret("ExportString[Graphics[{Text[\"hello\", {0, 0}]}], \"SVG\"]")
        .unwrap();
    assert!(
      plain_svg.contains("hello"),
      "plain text label lost: {plain_svg}"
    );
    assert!(!plain_svg.contains("data:image/png;base64,"));
  }

  #[test]
  fn test_same_q_extreme_magnitude_reals_does_not_overflow() {
    // `SameQ`'s one-ULP tolerance on machine reals maps each double's bits
    // to a monotonic i64 key and compares the key distance. Two reals near
    // opposite ends of the double range (e.g. the largest positive and
    // largest negative finite doubles) produce keys near opposite ends of
    // the i64 range, whose difference overflows a plain i64 subtraction.
    // A Demonstration's `Manipulate` comparing a fit result against a
    // sentinel value hit this and crashed Woxi Studio outright.
    clear_state();
    assert_eq!(
      interpret("SameQ[1.7976931348623157*^308, -1.7976931348623157*^308]")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("1.7976931348623157*^308 === -1.7976931348623157*^308")
        .unwrap(),
      "False"
    );
    assert_eq!(interpret("SameQ[-0.0, 0.0]").unwrap(), "True");
  }

  #[test]
  fn test_bare_sum_and_product_glyphs_parse_as_symbols() {
    // `∑` (U+2211) and `∏` (U+220F) are Unicode "Math Symbol" characters,
    // not letters, so the identifier grammar didn't accept them as bare
    // symbol names — only their escaped forms (`\[Sum]`, `\[Product]`)
    // matched. A Demonstration that uses the literal glyph purely for
    // display (e.g. `Subscript[∑, i = 1]` inside a `HoldForm`, never
    // calling the real `Sum` function) hit this: one unrecognized
    // character deep inside several nested heads made the PEG parser
    // backtrack exponentially instead of failing fast, hitting the
    // call-limit guard meant for pathological unclosed brackets and
    // crashing Woxi Studio's attempt to instantiate the widget.
    clear_state();
    assert_eq!(interpret("Head[Hold[∑]]").unwrap(), "Hold");
    assert_eq!(interpret("Head[Hold[∏]]").unwrap(), "Hold");
    assert_eq!(
      interpret("Hold[Subscript[∑, i = 1]]").unwrap(),
      "Hold[Subscript[∑, i = 1]]"
    );
  }

  #[test]
  fn test_sum_and_product_unaffected_by_the_glyph_symbols() {
    // The real `Sum`/`Product` functions (ASCII names) are unaffected.
    clear_state();
    assert_eq!(interpret("Sum[i, {i, 1, 4}]").unwrap(), "10");
    assert_eq!(interpret("Product[i, {i, 1, 4}]").unwrap(), "24");
  }

  #[test]
  fn test_sum_of_kth_powers_beyond_the_hand_derived_degrees() {
    // `Sum[k^s, {k, 1, n}]` used to hand-derive one closed form per degree
    // (s = 2..5) and leave every higher power unevaluated — a Demonstration
    // sampled from the Wolfram Demonstrations Project ("Summation by
    // Parts") drives a slider up to degree 17, so a numeric answer was
    // needed for every degree in between too, not just the five that had
    // been transcribed by hand. Faulhaber's formula (Bernoulli numbers)
    // closes any degree; each result is checked against a brute-force sum
    // for several `n`, and s = 2..5 must still print exactly as before.
    clear_state();
    assert_eq!(
      interpret("Sum[k^2, {k, 1, n}]").unwrap(),
      "(n*(1 + n)*(1 + 2*n))/6"
    );
    assert_eq!(
      interpret("Sum[k^3, {k, 1, n}]").unwrap(),
      "(n^2*(1 + n)^2)/4"
    );
    assert_eq!(
      interpret("Sum[k^5, {k, 1, n}]").unwrap(),
      "(n^2*(1 + n)^2*(-1 + 2*n + 2*n^2))/12"
    );
    for s in [1, 6, 7, 9, 17] {
      let closed_form = interpret(&format!("Sum[k^{s}, {{k, 1, n}}]")).unwrap();
      assert!(
        !closed_form.contains("Sum["),
        "degree {s} stayed unevaluated: {closed_form}"
      );
      for n in [1, 2, 5, 12] {
        let via_formula: i64 =
          interpret(&format!("Sum[k^{s}, {{k, 1, n}}] /. n -> {n}"))
            .unwrap()
            .parse()
            .unwrap();
        let brute_force: i64 = interpret(&format!("Sum[k^{s}, {{k, 1, {n}}}]"))
          .unwrap()
          .parse()
          .unwrap();
        assert_eq!(
          via_formula, brute_force,
          "degree {s}, n = {n}: {closed_form}"
        );
      }
    }
  }

  #[test]
  fn test_sum_of_power_times_harmonic_number() {
    // The same "Summation by Parts" Demonstration's whole point is a
    // closed form for `Sum[k^s HarmonicNumber[k], {k, 1, n}]` — discrete
    // summation by parts (Abel summation), independently re-derived here
    // rather than read off the notebook. Checked against a brute-force sum
    // (with `HarmonicNumber` expanded numerically) for several `n`.
    // wolframscript/Woxi print a machine real past a certain magnitude in
    // `1.234*^6`-style scientific notation, which Rust's `f64` parser
    // rejects outright (it wants `1.234e6`).
    fn parse_wolfram_real(s: &str) -> f64 {
      s.replace("*^", "e").parse().unwrap()
    }

    clear_state();
    for s in [1, 2, 4, 8] {
      let closed_form =
        interpret(&format!("Sum[k^{s}*HarmonicNumber[k], {{k, 1, n}}]"))
          .unwrap();
      assert!(
        !closed_form.contains("Sum["),
        "degree {s} stayed unevaluated: {closed_form}"
      );
      for n in [1, 2, 5, 9] {
        let via_formula = parse_wolfram_real(
          &interpret(&format!(
            "N[Sum[k^{s}*HarmonicNumber[k], {{k, 1, n}}] /. n -> {n}]"
          ))
          .unwrap(),
        );
        let brute_force = parse_wolfram_real(
          &interpret(&format!(
            "N[Sum[k^{s}*HarmonicNumber[k], {{k, 1, {n}}}]]"
          ))
          .unwrap(),
        );
        assert!(
          (via_formula - brute_force).abs() < 1e-6 * brute_force.abs().max(1.0),
          "degree {s}, n = {n}: formula {via_formula} vs brute force \
           {brute_force} ({closed_form})"
        );
      }
    }
  }

  #[test]
  fn test_indefinite_sum_drops_a_nonfinite_boundary_term() {
    // `Sum[f[i], i]` (indefinite) closes as `f(0) + Sum[f[k], {k, 1, i-1}]`.
    // For a summand with a genuine pole at 0 (`1/k`, `PolyGamma[k]`) that
    // boundary term evaluates to `ComplexInfinity`/`Indeterminate` and used
    // to poison the whole result through `Plus`, even though the
    // antidifference itself is perfectly well defined there — wolframscript's
    // `Sum[1/i, i]` is `PolyGamma[0, i]`, exactly the telescoping part alone
    // (up to the additive constant an antidifference is free to pick; see
    // `harmonic_antidifference_as_polygamma`). A non-finite boundary term is
    // now dropped instead of added in. `Log[0]` evaluates to a plain
    // (unary-negated) `Infinity` rather than
    // `ComplexInfinity`/`Indeterminate` — a different spelling of
    // "non-finite" that must be caught too, or it still poisons the sum
    // through `Plus` the same way.
    clear_state();
    assert_eq!(interpret("Sum[1/k, k]").unwrap(), "PolyGamma[0, k]");
    for code in ["Sum[PolyGamma[k], k]", "Sum[k*PolyGamma[k], k]"] {
      let result = interpret(code).unwrap();
      assert!(
        !result.contains("Indeterminate") && !result.contains("$sum_indef"),
        "{code}: a pole at the boundary must not poison the whole sum, got {result}"
      );
    }
    assert_eq!(
      interpret("Sum[k*PolyGamma[1, k], k]").unwrap(),
      "k/2 + PolyGamma[0, k]/2 + ((-1 + k)*k*PolyGamma[1, k])/2"
    );
    assert!(
      !interpret("Sum[Log[i], i]").unwrap().contains("Infinity"),
      "a plain (non-ComplexInfinity) infinite boundary term must not poison \
       the whole sum either"
    );
    // A regular (non-singular) summand is unaffected: the boundary term is
    // still added in as before, and an unresolved antidifference (no Sum
    // pattern for `Tan`/a bare symbolic function) still must not leak the
    // dummy variable either.
    assert_eq!(interpret("Sum[1, i]").unwrap(), "i");
    assert_eq!(interpret("Sum[i, i]").unwrap(), "((-1 + i)*i)/2");
    for code in ["Sum[Tan[k], k]", "Sum[f[k], k]"] {
      assert_eq!(
        interpret(code).unwrap(),
        code,
        "{code}: an unclosed antidifference must stay unevaluated verbatim, \
         not leak the internal dummy variable or produce an ill-formed \
         iterator that shadows its own free variable"
      );
    }
  }

  /// `Sum[k^s PolyGamma[0, k], {k, 1, n}]` closes by summation by parts
  /// (ΔPolyGamma[0, k] = 1/k), which also closes the indefinite sum.
  #[test]
  fn test_sum_of_power_times_digamma() {
    clear_state();
    assert_eq!(
      interpret("Sum[k*PolyGamma[k], k]").unwrap(),
      "-1/4*(k*(1 + k)) + ((-1 + k)*k*PolyGamma[0, k])/2"
    );
    assert_eq!(
      interpret("Sum[PolyGamma[k], k]").unwrap(),
      "-k - PolyGamma[0, k] + k*PolyGamma[0, k]"
    );
    assert_eq!(
      interpret("Sum[k*PolyGamma[0, k], {k, 1, n}]").unwrap(),
      "-1/4*(n*(3 + n - 2*(1 + n)*PolyGamma[0, 1 + n]))"
    );
    // No message from probing the summand's pole at the boundary k = 0.
    let r = interpret_with_stdout("Sum[k^2*PolyGamma[k], k]").unwrap();
    assert!(
      r.stdout.is_empty() && r.warnings.is_empty(),
      "unexpected messages: {} {:?}",
      r.stdout,
      r.warnings
    );
    // The closed form agrees with the brute-force sum for many (s, n).
    for s in 0..=9 {
      for n in [1, 2, 5, 9] {
        let diff = interpret(&format!(
          "Simplify[FunctionExpand[(Sum[k^{s}*PolyGamma[k], {{k, 1, m}}] /. m -> {n}) \
           - Sum[k^{s}*PolyGamma[k], {{k, 1, {n}}}]]]"
        ))
        .unwrap();
        assert_eq!(diff, "0", "s = {s}, n = {n}");
        // An antidifference is fixed only up to a constant.
        let indefinite = interpret(&format!(
          "f = Sum[k^{s}*PolyGamma[k], k]; \
           Simplify[FunctionExpand[(f /. k -> {n} + 1) - (f /. k -> 1) \
           - Sum[k^{s}*PolyGamma[k], {{k, 1, {n}}}]]]"
        ))
        .unwrap();
        assert_eq!(indefinite, "0", "indefinite, s = {s}, n = {n}");
      }
    }
  }

  /// An antidifference is only fixed up to an additive constant, and
  /// wolframscript reports the one *without* the `Zeta[s]` offset that the
  /// harmonic-number form carries: `Sum[1/k^s, k]` comes back as a plain
  /// multiple of `PolyGamma[s - 1, k]` rather than `HarmonicNumber[k-1, s]`
  /// (which differs from it by `Zeta[s]`, or `EulerGamma` when `s == 1`).
  #[test]
  fn test_indefinite_reciprocal_power_sum_is_a_polygamma() {
    clear_state();
    for (order, expected) in [
      (1, "PolyGamma[0, k]"),
      (2, "-PolyGamma[1, k]"),
      (3, "PolyGamma[2, k]/2"),
      (4, "-1/6*PolyGamma[3, k]"),
      (5, "PolyGamma[4, k]/24"),
    ] {
      assert_eq!(
        interpret(&format!("Sum[1/k^{order}, k]")).unwrap(),
        expected,
        "order {order}"
      );
    }
    // A constant factor rides along on the rewritten term.
    assert_eq!(interpret("Sum[3/k, k]").unwrap(), "3*PolyGamma[0, k]");
    // The definite sum keeps the harmonic-number form — there the additive
    // constant is pinned by the lower limit, so the two spellings are not
    // interchangeable.
    assert_eq!(
      interpret("Sum[1/k, {k, 1, n}]").unwrap(),
      "HarmonicNumber[n]"
    );
    assert_eq!(
      interpret("Sum[1/k^2, {k, 1, n}]").unwrap(),
      "HarmonicNumber[n, 2]"
    );
  }

  #[test]
  fn test_distinct_images_are_not_same_q_or_equal() {
    // `expr_to_string` reports every `Image[…]` as the same `-Image-`
    // display placeholder. `SameQ`/`Equal` and the structural-equality
    // helper they share must compare actual pixel data instead of that
    // placeholder, or any two distinct images collapse into "the same
    // value" — e.g. a Demonstration that builds a `Graph` whose vertices
    // are image tiles (`GraphPlot[Thread[imgA -> imgB], …]`) would then
    // see every tile dedup into a single vertex.
    clear_state();
    assert_eq!(
      interpret("Image[{{1, 2}, {3, 4}}] === Image[{{5, 6}, {7, 8}}]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("SameQ[Image[{{1, 2}, {3, 4}}], Image[{{5, 6}, {7, 8}}]]")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Image[{{1, 2}, {3, 4}}] == Image[{{5, 6}, {7, 8}}]").unwrap(),
      "False"
    );
    // Two images with identical pixel data are still SameQ/Equal.
    assert_eq!(
      interpret("Image[{{1, 2}, {3, 4}}] === Image[{{1, 2}, {3, 4}}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Image[{{1, 2}, {3, 4}}] == Image[{{1, 2}, {3, 4}}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn test_graph_plot_dedups_image_vertices_by_content() {
    // `GraphPlot[Thread[imgA -> imgB], …]` — the pattern a Demonstration
    // uses to plot a nearest-neighbor graph over image tiles — must build
    // one graph vertex per distinct image, not collapse every image into
    // one vertex because they all stringify to `-Image-`.
    clear_state();
    let svg = interpret(
      "imgs = Table[Image[ConstantArray[N[i / 5], {2, 2, 3}]], {i, 1, 5}]; \
       edges = Flatten[Table[Thread[imgs[[i]] -> {imgs[[Mod[i, 5] + 1]]}], {i, 5}]]; \
       ExportString[GraphPlot[edges, VertexRenderingFunction -> (Inset[#2, #, Center, .5] &)], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(
      svg.matches("<image").count(),
      5,
      "expected one <image> per distinct vertex, got: {svg}"
    );
  }

  #[test]
  fn test_graph_plot_ignores_delayed_vertex_rendering_function() {
    // `VertexRenderingFunction :> f` (a delayed rule) is not read by
    // `GraphPlot`: the default vertices, the `VertexLabeling` labels and
    // the arrows are drawn exactly as without the setting.
    clear_state();
    let plain = interpret(
      "ExportString[GraphPlot[{a -> b, b -> c, c -> a, a -> d}, \
         DirectedEdges -> True, VertexLabeling -> True], \"SVG\"]",
    )
    .unwrap();
    let delayed = interpret(
      "ExportString[GraphPlot[{a -> b, b -> c, c -> a, a -> d}, \
         DirectedEdges -> True, VertexLabeling -> True, \
         VertexRenderingFunction :> ({Red, Disk[#, .1]} &)], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(plain, delayed);
    // An immediate rule still hands the drawing to the function.
    let immediate = interpret(
      "ExportString[GraphPlot[{a -> b, b -> c, c -> a, a -> d}, \
         DirectedEdges -> True, VertexLabeling -> True, \
         VertexRenderingFunction -> ({Red, Disk[#, .1]} &)], \"SVG\"]",
    )
    .unwrap();
    assert_ne!(plain, immediate);
  }

  #[test]
  fn test_complete_graph_with_doubled_edges_is_laid_out_on_a_circle() {
    // Every pair of vertices adjacent, with both directions listed: the
    // automatic layout is a regular polygon, the first vertex at
    // 90 + 360/n degrees and the others following clockwise.
    clear_state();
    for n in [3, 4, 7] {
      let out = interpret(&format!(
        "With[{{n = {n}}}, Max[Abs[Flatten[GraphEmbedding[Graph[Flatten[\
           Table[If[i == j, Nothing, i -> j], {{i, n}}, {{j, n}}]]]] - \
           Table[N[{{Cos[Pi/2 + 2 Pi (1 - k)/n], Sin[Pi/2 + 2 Pi (1 - k)/n]}}], \
             {{k, 0, n - 1}}]]]] < 10^-9]"
      ))
      .unwrap();
      assert_eq!(out, "True", "n = {n}");
    }
  }

  #[test]
  fn test_graph_plot_vertex_shape_function_and_all_labels() {
    // A function-valued `VertexShapeFunction` draws each vertex as
    // `f[pos, name, size]`, and `VertexLabels -> All` still labels them.
    clear_state();
    let svg = interpret(
      "ExportString[GraphPlot[{{0, 1, 1}, {1, 0, 1}, {1, 1, 0}}, \
       VertexLabels -> All, \
       VertexShapeFunction -> ({If[#2 == 1, Red, Green], Disk[#1, .08]} &)], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("fill=\"rgb(255,0,0)\"").count(), 1, "{svg}");
    assert_eq!(svg.matches("fill=\"rgb(0,255,0)\"").count(), 2, "{svg}");
    assert_eq!(svg.matches("<text").count(), 3, "{svg}");
  }

  #[test]
  fn test_treeplot_rejects_non_position_second_argument() {
    // `TreePlot[rules, pos, …]`'s second positional argument must be one of
    // Top/Bottom/Left/Right/Center, a vertex of the graph (the older
    // root-vertex calling convention), or a number. Anything else raises
    // `TreePlot::rp` and leaves the call unevaluated.
    clear_state();
    let result = interpret("TreePlot[{1 -> 2, 2 -> 3}, x]").unwrap();
    assert_eq!(result, "TreePlot[{1 -> 2, 2 -> 3}, x]");
    let messages = woxi::get_captured_messages_raw();
    assert!(
      messages.iter().any(|m| m
        == "TreePlot::rp: The second argument x of TreePlot must be one of Top, Bottom, Left, Right or Center."),
      "expected TreePlot::rp message, got: {messages:?}"
    );
    clear_state();
    assert_eq!(
      interpret("TreePlot[{a -> b}, f[a]]").unwrap(),
      "TreePlot[{a -> b}, f[a]]"
    );
  }

  #[test]
  fn test_treeplot_accepts_root_vertex_second_argument() {
    // The pre-Graph-object `TreePlot[rules, v]` form (still used by older
    // Demonstrations such as "Combinatorics of Love from A Midsummer
    // Night's Dream") names the root vertex in the position slot.
    for code in [
      "TreePlot[{1 -> 2, 2 -> 3}, 1]",
      "TreePlot[{1 -> 2, 2 -> 3}, 3]",
      "TreePlot[{a -> b}, a]",
      "TreePlot[{\"a\" -> \"b\"}, \"a\"]",
      "TreePlot[{1 -> 2, 2 -> 3}, 7]",
      "TreePlot[{1 -> 2, 2 -> 3}, Center]",
      "TreePlot[{1 -> 2, 2 -> 3}, Top, 3]",
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), "-Graphics-", "{code}");
      let messages = woxi::get_captured_messages_raw();
      assert!(
        messages.is_empty(),
        "{code}: unexpected messages: {messages:?}"
      );
    }
  }

  #[test]
  fn test_treeplot_root_vertex_hangs_the_tree_from_it() {
    // Rooted at the chain's far end, vertex 3 sits on top and 1 at the
    // bottom — the edges are followed against their direction too.
    let vertex_ys = |root: i32| -> Vec<f64> {
      clear_state();
      let svg = interpret(&format!(
        "ExportString[TreePlot[{{1 -> 2, 2 -> 3}}, {root}], \"SVG\"]"
      ))
      .unwrap();
      svg
        .split("<ellipse")
        .skip(1)
        .map(|e| {
          let cy = e.split("cy=\"").nth(1).unwrap();
          cy[..cy.find('"').unwrap()].parse().unwrap()
        })
        .collect()
    };
    // SVG y grows downwards: a smaller cy is higher up.
    let from_3 = vertex_ys(3);
    assert!(from_3[2] < from_3[1] && from_3[1] < from_3[0], "{from_3:?}");
    let from_1 = vertex_ys(1);
    assert!(from_1[0] < from_1[1] && from_1[1] < from_1[2], "{from_1:?}");
  }

  #[test]
  fn test_treeplot_left_and_right_turn_the_top_drawing() {
    // Hung from the left, the drawing is the `Top` one turned a quarter
    // turn counterclockwise: the first child ends up at the bottom. Hung
    // from the right (turned clockwise) it ends up on top.
    let vertex_ys = |pos: &str| -> Vec<f64> {
      clear_state();
      let svg = interpret(&format!(
        "ExportString[TreePlot[{{r -> a, r -> b, r -> c}}, {pos}], \"SVG\"]"
      ))
      .unwrap();
      svg
        .split("<ellipse")
        .skip(1)
        .map(|e| {
          let cy = e.split("cy=\"").nth(1).unwrap();
          cy[..cy.find('"').unwrap()].parse().unwrap()
        })
        .collect()
    };
    // Vertices in order r, a, b, c; SVG y grows downwards.
    let left = vertex_ys("Left");
    assert!(left[1] > left[2] && left[2] > left[3], "{left:?}");
    let right = vertex_ys("Right");
    assert!(right[1] < right[2] && right[2] < right[3], "{right:?}");
  }

  #[test]
  fn test_treeplot_vertex_rendering_insets_are_not_cut_off() {
    // Wide framed labels drawn by a `VertexRenderingFunction` stick out
    // past the layout; the picture pads for them instead of clipping them
    // at its edges, also under an explicit `AspectRatio`.
    clear_state();
    let svg = interpret(
      "ExportString[TreePlot[{1 -> 10, 1 -> 11, 10 -> 100, 10 -> 101}, Left, \
       VertexRenderingFunction -> (Inset[Framed[StringJoin[\"vertex label \", \
       ToString[#2]], Background -> White], #1] &), AspectRatio -> 1], \"SVG\"]",
    )
    .unwrap();
    let attr = |s: &str, key: &str| -> f64 {
      let v = s.split(&format!(" {key}=\"")).nth(1).unwrap();
      v[..v.find('"').unwrap()].parse().unwrap()
    };
    let width = attr(&svg, "width");
    let height = attr(&svg, "height");
    let insets: Vec<&str> = svg.split("<svg x=").skip(1).collect();
    assert_eq!(insets.len(), 5, "{svg}");
    for inset in insets {
      let tag = format!(" x={}", &inset[..inset.find('>').unwrap()]);
      let (x, y) = (attr(&tag, "x"), attr(&tag, "y"));
      let (w, h) = (attr(&tag, "width"), attr(&tag, "height"));
      assert!(x >= 0.0 && x + w <= width, "{tag} in width {width}");
      assert!(y >= 0.0 && y + h <= height, "{tag} in height {height}");
    }
  }

  #[test]
  fn test_treeplot_without_single_source_roots_at_graph_center() {
    // A recombining lattice has several sources, so `TreePlot` hangs it
    // from the graph center (taking the edges as undirected) and layers
    // the other vertices by their distance from it.
    let vertex_xs = |code: &str| -> Vec<f64> {
      clear_state();
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      svg
        .split("<ellipse")
        .skip(1)
        .map(|e| {
          let cx = e.split("cx=\"").nth(1).unwrap();
          cx[..cx.find('"').unwrap()].parse().unwrap()
        })
        .collect()
    };
    let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
    // Vertices in order 2, 1, 3, 4, 5, 6. Vertices 1 and 5 are both of
    // eccentricity 2 and total distance 8; the later one, 5, is the root.
    let xs = vertex_xs(
      "TreePlot[{2 -> 1, 3 -> 1, 4 -> 2, 5 -> 2, 5 -> 3, 6 -> 3}, Left, \
       DirectedEdges -> True]",
    );
    let (v2, v1, v3, v4, v5, v6) = (xs[0], xs[1], xs[2], xs[3], xs[4], xs[5]);
    assert!(v5 < v2 && close(v2, v3), "{xs:?}");
    assert!(v2 < v1 && close(v1, v4) && close(v1, v6), "{xs:?}");
    // Two sources meeting in one sink: the sink is the unique center.
    let xs = vertex_xs("TreePlot[{a -> b, c -> b}, Left]");
    assert!(xs[1] < xs[0] && close(xs[0], xs[2]), "{xs:?}");
    // A single source stays the root.
    let xs = vertex_xs("TreePlot[{a -> b, b -> c}, Left]");
    assert!(xs[0] < xs[1] && xs[1] < xs[2], "{xs:?}");
  }

  #[test]
  fn test_treeplot_accepts_valid_position_argument() {
    clear_state();
    assert_eq!(
      interpret("TreePlot[{1 -> 2, 2 -> 3}, Top]").unwrap(),
      "-Graphics-"
    );
    let messages = woxi::get_captured_messages_raw();
    assert!(messages.is_empty(), "unexpected messages: {messages:?}");
  }

  #[test]
  fn test_treeplot_without_position_argument_still_plots() {
    clear_state();
    assert_eq!(
      interpret("TreePlot[{1 -> 2, 2 -> 3}]").unwrap(),
      "-Graphics-"
    );
    let messages = woxi::get_captured_messages_raw();
    assert!(messages.is_empty(), "unexpected messages: {messages:?}");
  }

  #[test]
  fn test_text_offset_follows_rotated_direction() {
    // `Text[expr, coords, offset, direction]` measures `offset` along the
    // label's own (rotated) baseline, not along the fixed screen axes:
    // Wolfram's docs describe the offset as relative to that rotated
    // baseline, and demonstrations that fan labels out radially (e.g.
    // `Table[Text[…, {Cos[a], Sin[a]}], {a, 0, 2 Pi, …}]`) rely on this to
    // push each label outward along its own direction rather than by a
    // fixed amount in x. Regression: the offset used to be applied purely
    // along the unrotated x/y screen axes, so every label in such a table
    // landed at the exact same on-screen position regardless of direction.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{Text[\"Q\", {0, 0}, {-1, 0}, {1, 0}], Text[\"Q\", {0, 0}, {-1, 0}, {0, 1}]}, ImageSize -> {100, 100}, PlotRange -> {{-1, 1}, {-1, 1}}, ImagePadding -> None], \"SVG\"]",
    )
    .unwrap();
    // Offset -1 pins the label's start (its left end along the baseline)
    // at the anchor; the renderer turns it about that point, so it runs
    // away from the anchor along its own direction.
    // Direction {1, 0} (pointing right, unrotated baseline): the label
    // starts at the anchor and extends to its right.
    assert!(
      svg.contains(
        "<text x=\"50.00\" y=\"50.00\" fill=\"rgb(0,0,0)\" font-size=\"10\" font-weight=\"normal\" font-style=\"normal\" text-anchor=\"start\" dominant-baseline=\"central\" transform=\"rotate(-0.000 50.00 50.00)\""
      ),
      "unrotated offset in the wrong place: {svg}"
    );
    // Direction {0, 1} (baseline rotated 90 degrees to point up): the same
    // offset now puts the start at the anchor with the label extending
    // upward, along the rotated baseline, instead of to its right.
    assert!(
      svg.contains(
        "<text x=\"50.00\" y=\"50.00\" fill=\"rgb(0,0,0)\" font-size=\"10\" font-weight=\"normal\" font-style=\"normal\" text-anchor=\"start\" dominant-baseline=\"central\" transform=\"rotate(-90.000 50.00 50.00)\""
      ),
      "offset was not rotated along with direction: {svg}"
    );
  }

  #[test]
  fn test_plot_range_dynamic_wrapper_is_unwrapped() {
    // `PlotRange -> Dynamic[{{xmin, xmax}, {ymin, ymax}}]` is how a
    // `Manipulate` body built from a Demonstration's saved definition
    // spells an option value that depends on a control variable — outside
    // an interactive front end, `Dynamic[expr]` just means expr's current
    // value. Regression: `Dynamic[…]` options were left as an unrecognized
    // expression by the option parser (which only handles a bare
    // `{{...},{...}}` list), so the range silently fell back to Automatic
    // instead of the asymmetric range actually requested.
    clear_state();
    let plain = interpret(
      "ExportString[Graphics[{Red, Disk[{0, 0}, 10]}, PlotRange -> {{-5, 5}, {-2, 8}}, ImagePadding -> None], \"SVG\"]",
    )
    .unwrap();
    let dynamic = interpret(
      "ExportString[Graphics[{Red, Disk[{0, 0}, 10]}, PlotRange -> Dynamic[{{-5, 5}, {-2, 8}}], ImagePadding -> None], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(
      dynamic, plain,
      "Dynamic-wrapped PlotRange should render identically to the bare range"
    );
    // Sanity: the shared range is genuinely asymmetric (off-center), so this
    // is not vacuously true because both sides fell back to Automatic.
    assert!(
      plain.contains("cy=\"288.00\""),
      "expected the asymmetric range to shift the circle's center: {plain}"
    );
  }

  #[test]
  fn test_mouseover_text_label_shows_static_appearance() {
    // `Text[Mouseover[label, hover], pos]` — a Demonstration labels a
    // corner with a rounded value that swaps to a framed full-precision
    // value on hover. Regression: the label parser typeset the wrapper's
    // own textual form (`Mouseover[…]`) as literal text; a static picture
    // must show `label` only.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{Text[Mouseover[Style[NumberForm[90., {20, 1}], 18], Framed[\"hover\"]], {1, 1}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains(">90.0<"), "label lost: {svg}");
    assert!(
      !svg.contains("Mouseover") && !svg.contains("hover"),
      "Mouseover wrapper leaked as literal text: {svg}"
    );
  }

  #[test]
  fn test_invisible_text_label_paints_nothing() {
    // `Text[Invisible[Style["e", …]], pos]` — a Demonstration hides one
    // item's label (e.g. an edge whose name shouldn't show) by wrapping it
    // in `Invisible[…]` rather than special-casing it out of a shared
    // `Table[Text[label[[i]], …], {i, …}]` loop. Regression: `Invisible[…]`
    // was not recognized by the label parser shared across 2D and 3D
    // `Text[…]`/chart labels, so it fell through to the catch-all branch
    // and typeset the wrapper's own textual form, `Invisible[e]`, as a
    // literal on-screen label instead of painting nothing.
    clear_state();
    let svg2d = interpret(
      "ExportString[Graphics[{Text[\"A\", {0, 0}], Text[Invisible[Style[\"e\", 16]], {1, 1}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg2d.contains(">A<"), "visible label lost: {svg2d}");
    assert!(
      !svg2d.contains("Invisible"),
      "Invisible[…] label leaked as literal text: {svg2d}"
    );
    assert!(!svg2d.contains(">e<"), "hidden label was painted: {svg2d}");

    clear_state();
    let svg3d = interpret(
      "ExportString[Graphics3D[{Text[\"A\", {0, 0, 0}], Text[Invisible[Style[\"e\", 16]], {1, 1, 1}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg3d.contains(">A<"), "visible label lost: {svg3d}");
    assert!(
      !svg3d.contains("Invisible"),
      "Invisible[…] label leaked as literal text: {svg3d}"
    );
    assert!(!svg3d.contains(">e<"), "hidden label was painted: {svg3d}");
  }

  #[test]
  fn test_control_label_invisible_is_blank_space_not_source() {
    // A slider label `Row[{Style["a", Italic], Invisible[1/2]}]` shows the
    // `a` followed by blank room, never the wrapper's own source.
    clear_state();
    let runs = woxi::functions::graphics::manipulate_eval_label_code(
      "Row[{Style[\"a\", Italic], Invisible[1/2]}]",
    )
    .unwrap();
    let text = woxi::functions::graphics::manipulate_label_text(&runs);
    assert!(!text.contains("Invisible"), "wrapper leaked: {text:?}");
    assert!(text.starts_with('a'), "visible part lost: {text:?}");
    assert!(text.trim_end() == "a", "hidden part was painted: {text:?}");
  }

  #[test]
  fn test_control_caption_picture_renders_as_svg_icon() {
    // A caption `Framed@Graphics[{Disk[{0, 0}, 1, {0, t}]}, …]` is a
    // picture, not text: it yields an SVG icon and no text runs, and the
    // icon follows the variable it reads.
    clear_state();
    let caption = |t: &str| {
      interpret(&format!("t = {t}")).unwrap();
      woxi::functions::graphics::manipulate_eval_caption(
        "Framed[Graphics[{Red, Disk[{0, 0}, 1, {0, t}]}, PlotRange -> 1, ImageSize -> 30]]",
      )
      .unwrap()
    };
    let (runs, quarter) = caption("Pi/2");
    assert!(runs.is_empty(), "a picture caption has no text: {runs:?}");
    let quarter = quarter.expect("a picture caption renders to SVG");
    assert!(quarter.starts_with("<svg"), "not an SVG: {quarter}");
    assert!(!quarter.contains("Graphics["), "source leaked: {quarter}");
    let (_, half) = caption("Pi");
    assert_ne!(Some(quarter), half, "the icon must follow t");

    // A text caption stays text.
    let (runs, svg) =
      woxi::functions::graphics::manipulate_eval_caption("\"angle\"").unwrap();
    assert!(svg.is_none());
    assert_eq!(
      woxi::functions::graphics::manipulate_label_text(&runs),
      "angle"
    );
    interpret("Clear[t]").unwrap();
  }

  #[test]
  fn test_manipulate_locator_range_probe_is_quiet() {
    // A bare `Locator` looks for a `PlotRange` in the held body to bound
    // its pad. A range written with a local the body sets first is out of
    // scope there; probing it must not print `First::normal`/`Last::normal`
    // messages for the unset local.
    clear_state();
    let expr = woxi::interpret_to_expr(
      "Manipulate[Module[{s}, s = {1, {a -> 0}}; \
       ListPlot[pts, PlotRange -> {{(a /. Last[s]) - First[s], \
       (a /. Last[s]) + First[s]}, {-1, 1}}]], \
       {{pts, {{0, 0}, {0.5, 0.5}}}, Locator}]",
    )
    .unwrap();
    let before = woxi::get_captured_messages_raw().len();
    woxi::functions::graphics::extract_manipulate_spec(&expr)
      .expect("a Manipulate spec");
    let after = woxi::get_captured_messages_raw();
    assert!(
      after.len() == before,
      "unexpected messages: {:?}",
      &after[before..]
    );
  }

  /// Regression: a parenthesized base of an inline `SubscriptBox` (a
  /// chemical group, `M(OH)₂`) lost its parentheses in a label, since read
  /// back as source they only grouped the base.
  #[test]
  fn test_caption_keeps_parenthesized_subscript_base() {
    clear_state();
    let texts = |code: &str| -> Vec<String> {
      woxi::functions::graphics::manipulate_eval_caption(code)
        .unwrap()
        .0
        .iter()
        .map(|r| r.text.clone())
        .collect()
    };
    assert_eq!(
      texts("\"M\" <> ToString[Subscript[\"(OH)\", \"2\"], StandardForm]"),
      vec!["M", "(OH)", "\u{2082}"]
    );
    assert_eq!(
      texts("\"M\" <> ToString[Subscript[\"(SO4)\", \"3\"], StandardForm]"),
      vec!["M", "(SO4)", "\u{2083}"]
    );
    assert_eq!(
      texts("\"M\" <> ToString[Subscript[\"(OH)\", \"\"], StandardForm]"),
      vec!["M", "(OH)"]
    );
  }

  #[test]
  fn test_control_caption_words_with_picture_render_as_svg_icon() {
    // A caption pairing words with a picture (`Row[{"shift ", Graphics[…]}]`)
    // keeps its picture: it renders whole, words included, as an SVG icon.
    clear_state();
    let (runs, svg) = woxi::functions::graphics::manipulate_eval_caption(
      "Row[{\"shift \", Graphics[{Cyan, Disk[]}, ImageSize -> {22, 22}]}]",
    )
    .unwrap();
    assert!(runs.is_empty(), "drawn as an icon, not text: {runs:?}");
    let svg = svg.expect("a worded picture caption renders to SVG");
    assert!(svg.starts_with("<svg"), "not an SVG: {svg}");
    assert!(svg.contains("shift"), "the words were dropped: {svg}");
  }

  #[test]
  fn test_manipulate_annotation_row_with_picture_is_panel_display() {
    // A static annotation row whose picture comes from a symbol bound to a
    // `Graphics` is a display in its place among the controls, not a text
    // heading spelling out the symbol's name.
    clear_state();
    interpret("pic = Graphics[{Green, Disk[]}, ImageSize -> 20];").unwrap();
    let expr = woxi::interpret_to_expr(
      "Manipulate[a, {{a, 1}, 0, 2}, Row[{\"drag any \", pic}], {{b, 0}, 0, 1}]",
    )
    .unwrap();
    let spec = woxi::functions::graphics::extract_manipulate_spec(&expr)
      .expect("a Manipulate spec");
    assert_eq!(spec.panel_displays, vec![(0, 1)]);
    assert_eq!(spec.displays.len(), 1);
    assert!(spec.displays[0].contains("pic"), "{:?}", spec.displays);
    // Without a picture the row stays a heading.
    let expr = woxi::interpret_to_expr(
      "Manipulate[a, {{a, 1}, 0, 2}, Row[{\"drag any \", \"point\"}]]",
    )
    .unwrap();
    let spec = woxi::functions::graphics::extract_manipulate_spec(&expr)
      .expect("a Manipulate spec");
    assert_eq!(spec.panel_displays, Vec::<(usize, usize)>::new());
    assert_eq!(spec.displays, Vec::<String>::new());
    interpret("Clear[pic]").unwrap();
  }

  #[test]
  fn test_manipulate_annotation_with_stacked_scripts_is_typeset_display() {
    // A static annotation row whose inline box notation stacks scripts
    // under and over a base (a reaction arrow with its rate constants) is
    // a display in its place among the controls, typeset whole, not a
    // heading that sets the scripts on one line beside the arrow.
    clear_state();
    let expr = woxi::interpret_to_expr(
      r#"Manipulate[a, Text@Style[Row[{"A", " + e \!\(\*UnderoverscriptBox[\(\[LongLeftRightArrow]\), SubscriptBox[\(k\), \(b\)], SubscriptBox[\(k\), \(f\)]]\) B"}], Medium], {{a, 1}, 0, 2}]"#,
    )
    .unwrap();
    let spec = woxi::functions::graphics::extract_manipulate_spec(&expr)
      .expect("a Manipulate spec");
    assert_eq!(spec.panel_displays, vec![(0, 0)]);
    assert_eq!(spec.displays.len(), 1, "{:?}", spec.displays);
    match woxi::functions::graphics::build_manipulate_display(
      &spec.displays[0],
      &[],
    ) {
      woxi::functions::graphics::DisplayNode::Static {
        svg: Some(svg), ..
      } => {
        assert!(svg.contains("data-stack=\"over\""), "{svg}");
        assert!(svg.contains("data-stack=\"under\""), "{svg}");
        assert!(svg.contains("sans-serif"), "panel face: {svg}");
      }
      other => panic!("expected a typeset display, got {other:?}"),
    }
    // A plain text row stays a heading.
    let expr = woxi::interpret_to_expr(
      "Manipulate[a, Text@Style[Row[{\"A\", \" + e \", \"B\"}], Medium], {{a, 1}, 0, 2}]",
    )
    .unwrap();
    let spec = woxi::functions::graphics::extract_manipulate_spec(&expr)
      .expect("a Manipulate spec");
    assert_eq!(spec.displays, Vec::<String>::new());
  }

  #[test]
  fn test_manipulate_picture_captions_are_caption_code() {
    // Both a `Dynamic[…]` picture caption and a static `Graphics[…]` one
    // travel as caption code, since neither has text to store on the
    // control; a plain string caption does not.
    clear_state();
    let expr = woxi::interpret_to_expr(
      "Manipulate[a + b + c, {{a, 1, Dynamic[Framed@Graphics[{Disk[{0, 0}, 1, {0, a}]}, ImageSize -> 30]]}, 0.1, 3}, {{b, 0, Graphics[{Disk[]}, ImageSize -> 20]}, 0, 1}, {{c, 0, \"c\"}, 0, 1}]",
    )
    .unwrap();
    let spec = woxi::functions::graphics::extract_manipulate_spec(&expr)
      .expect("a Manipulate spec");
    let names: Vec<&str> = spec
      .dynamic_labels
      .iter()
      .map(|(n, _)| n.as_str())
      .collect();
    assert_eq!(names, ["a", "b"]);
    interpret("a = 1").unwrap();
    for (_, code) in &spec.dynamic_labels {
      let (runs, svg) =
        woxi::functions::graphics::manipulate_eval_caption(code).unwrap();
      assert!(runs.is_empty(), "a picture caption has no text: {runs:?}");
      assert!(svg.is_some_and(|s| s.starts_with("<svg")), "{code}");
    }
    interpret("Clear[a]").unwrap();
  }

  #[test]
  fn test_manipulate_captions_mentioning_controls_follow_their_values() {
    // A caption that mentions a control variable (`Style[n, Italic]`, or
    // another control's variable) shows that variable's current value, as
    // the FrontEnd does, so it travels as caption code re-evaluated on every
    // change. Regression: the label froze at the initial value. A string
    // caption and one mentioning only non-control symbols stay static.
    clear_state();
    let expr = woxi::interpret_to_expr(
      "Manipulate[{n, m, k, j}, {{n, 1, Style[n, Italic]}, 1, 10, 1}, {{m, 0, Row[{\"m for \", n}]}, 0, 1}, {{k, 0, \"k\"}, 0, 1}, {{j, 0, Style[q, Bold]}, 0, 1}]",
    )
    .unwrap();
    let spec = woxi::functions::graphics::extract_manipulate_spec(&expr)
      .expect("a Manipulate spec");
    let names: Vec<&str> = spec
      .dynamic_labels
      .iter()
      .map(|(n, _)| n.as_str())
      .collect();
    assert_eq!(names, ["n", "m"]);
    interpret("n = 5").unwrap();
    let text = |code: &str| {
      let (runs, svg) =
        woxi::functions::graphics::manipulate_eval_caption(code).unwrap();
      assert!(svg.is_none(), "a text caption: {code}");
      runs
    };
    let runs = text(&spec.dynamic_labels[0].1);
    assert_eq!(runs.len(), 1, "{runs:?}");
    assert_eq!(runs[0].text, "5");
    assert!(runs[0].italic);
    let runs = text(&spec.dynamic_labels[1].1);
    let joined: String = runs.iter().map(|r| r.text.as_str()).collect();
    assert_eq!(joined, "m for 5");
    interpret("Clear[n]").unwrap();
  }

  #[test]
  fn test_manipulate_numeric_fraction_captions_typeset_as_icons() {
    // A numeric arithmetic caption with a fraction or radical
    // (`{{r, False, 8/9}, {False, True}}`, `Pi/4`, `Sqrt[2]`) is typeset as
    // stacked math, so it travels as caption code and renders an icon with
    // no text runs. A flat numeric caption (`2 Pi`), a symbolic one (`a/b`)
    // and a string keep their text labels.
    clear_state();
    let expr = woxi::interpret_to_expr(
      "Manipulate[{r, s, t, u, v, w}, {{r, False, 8/9}, {False, True}}, {{s, 0, -Pi/4}, 0, 1}, {{t, 0, Sqrt[2]}, 0, 1}, {{u, 0, 2 Pi}, 0, 1}, {{v, 0, a/b}, 0, 1}, {{w, 0, \"1/2\"}, 0, 1}]",
    )
    .unwrap();
    let spec = woxi::functions::graphics::extract_manipulate_spec(&expr)
      .expect("a Manipulate spec");
    let mut icons = Vec::new();
    for (name, code) in &spec.dynamic_labels {
      let (runs, svg) =
        woxi::functions::graphics::manipulate_eval_caption(code).unwrap();
      if let Some(svg) = svg {
        assert!(runs.is_empty(), "an icon caption has no text: {runs:?}");
        assert!(svg.starts_with("<svg"), "not an SVG: {svg}");
        icons.push(name.as_str());
      }
    }
    assert_eq!(icons, ["r", "s", "t"]);
  }

  #[test]
  fn test_manipulate_stacked_script_captions_typeset_as_icons() {
    // A caption whose inline boxes set a mark over (or under) a base that
    // no combining accent draws — a long arrow over the two letters of a
    // vector, a word under a symbol — is stacked, so it travels as caption
    // code and renders an icon with no text runs. An accent with a
    // combining form over a single letter, and a plain string, stay text.
    clear_state();
    let expr = woxi::interpret_to_expr(
      "Manipulate[{p, q, r, s, t}, \
       {{p, False, \"draw \\!\\(\\*OverscriptBox[\\(PQ\\), \\(\\[LongRightArrow]\\)]\\)\"}, {True, False}}, \
       {{q, 0, \"\\!\\(\\*UnderscriptBox[\\(m\\), \\(low\\)]\\)\"}, 0, 1}, \
       {{r, 0, \"\\!\\(\\*OverscriptBox[\\(PQ\\), \\(^\\)]\\)\"}, 0, 1}, \
       {{s, 0, \"\\!\\(\\*OverscriptBox[\\(u\\), \\(^\\)]\\) hat\"}, 0, 1}, \
       {{t, 0, \"plain\"}, 0, 1}]",
    )
    .unwrap();
    let spec = woxi::functions::graphics::extract_manipulate_spec(&expr)
      .expect("a Manipulate spec");
    let mut icons = Vec::new();
    for (name, code) in &spec.dynamic_labels {
      let (runs, svg) =
        woxi::functions::graphics::manipulate_eval_caption(code).unwrap();
      let svg = svg.unwrap_or_else(|| panic!("no icon for {name}: {code}"));
      assert!(runs.is_empty(), "an icon caption has no text: {runs:?}");
      assert!(svg.starts_with("<svg"), "not an SVG: {svg}");
      icons.push(name.as_str());
    }
    assert_eq!(icons, ["p", "q", "r"]);
    // The arrow is drawn above the base, not after it on the same line.
    let (_, code) = &spec.dynamic_labels[0];
    let (_, svg) =
      woxi::functions::graphics::manipulate_eval_caption(code).unwrap();
    let svg = svg.unwrap();
    assert!(svg.contains("<path"), "the arrow is drawn: {svg}");
    assert!(svg.contains(">PQ<"), "the base is its own text: {svg}");
    assert!(!svg.contains("^("), "no spelled-out superscript: {svg}");
  }

  #[test]
  fn test_plot_label_matrix_form_typesets_entries_not_source() {
    // `MatrixForm[{{…}}]` in a `PlotLabel` is typeset as a matrix (a
    // picture above the drawing), not printed as the wrapper's source, and
    // an `Invisible` item keeps its room without painting anything.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{}, PlotLabel -> Row[{MatrixForm[{{a, b}, {c, d}}], Invisible[MatrixForm[{{1, 0}, {0, 1}}]]}]], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !svg.contains("MatrixForm") && !svg.contains("Invisible"),
      "wrapper leaked as literal text: {svg}"
    );
    for entry in ["a", "b", "c", "d"] {
      assert!(
        svg.contains(&format!(">{entry}</text>")),
        "matrix entry {entry} missing: {svg}"
      );
    }
    assert!(
      !svg.contains(">1</text>") && !svg.contains(">0</text>"),
      "invisible matrix was painted: {svg}"
    );
  }

  #[test]
  fn test_plot_label_column_holding_matrix_form_is_typeset() {
    // A `Column` stacking a `MatrixForm` among its lines keeps the matrix
    // a two-dimensional picture with each entry typeset (`Cos[x]` as
    // `cos(x)`), instead of collapsing it to a `(…; …)` line of text.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Circle[], PlotLabel -> \
       Column[{MatrixForm[{{a Cos[x]}, {-b}}], \"\"}]], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("MatrixForm"), "wrapper leaked: {svg}");
    assert!(!svg.contains("Cos["), "entry not typeset: {svg}");
    assert!(!svg.contains("; -b"), "matrix set on one line: {svg}");
    for entry in [">a</text>", ">b</text>", ">cos</text>"] {
      assert!(svg.contains(entry), "matrix entry {entry} missing: {svg}");
    }
  }

  #[test]
  fn test_plot_label_matrix_form_on_3d_graphic_is_typeset() {
    // A 3-D picture sets a matrix `PlotLabel` (bare or in a `Column`) as
    // the same two-dimensional picture a 2-D graphic draws above itself.
    for label in [
      "MatrixForm[{{a^2}, {b}}]",
      "Column[{MatrixForm[{{a^2}, {b}}], \"\"}]",
    ] {
      clear_state();
      let svg = interpret(&format!(
        "ExportString[Graphics3D[Sphere[], PlotLabel -> {label}], \"SVG\"]"
      ))
      .unwrap();
      assert!(!svg.contains("MatrixForm"), "wrapper leaked: {svg}");
      assert!(!svg.contains("; b"), "matrix set on one line: {svg}");
      for entry in [">a</text>", ">2</text>", ">b</text>"] {
        assert!(svg.contains(entry), "{label}: entry {entry} missing");
      }
    }
  }

  #[test]
  fn test_plot_label_traditional_form_matrix_product_is_typeset() {
    // `ToString[m . x, TraditionalForm]` in a `Row` label is the box text of
    // a matrix times a vector. It is drawn as a two-dimensional matrix, not
    // as tab-separated rows on two text lines.
    clear_state();
    let svg = interpret(
      "m = {{2, -1}, {3, 5}}; ExportString[Graphics[Line[{{0, 0}, {1, 1}}], \
       Axes -> True, PlotLabel -> Row[{\"v = \", \
       ToString[m . v, TraditionalForm]}]], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains('\t'), "grid flattened to tabbed text: {svg}");
    assert!(!svg.contains("GridBox"), "box source leaked: {svg}");
    assert!(svg.contains("v = "), "label prefix missing: {svg}");
    for entry in ["2", "1", "3", "5"] {
      assert!(
        svg.contains(&format!(">{entry}</text>")),
        "matrix entry {entry} missing: {svg}"
      );
    }
    // The label is a nested picture whose top sits inside the image.
    let nested = svg.find("<svg x=").expect("label picture missing");
    assert!(nested > svg.find("</defs>").unwrap());
  }

  #[test]
  fn test_plot_label_column_with_fraction_line_is_typeset() {
    // A `Column` title with a quotient on one of its lines is set as one
    // picture in which the quotient stacks, for `Plot` and `Graphics`.
    for head in ["Plot[x, {x, 0, 1}, ", "Graphics[{}, "] {
      clear_state();
      let svg = interpret(&format!(
        "ExportString[{head}PlotLabel -> Column[{{Row[{{Text[p == C/(2 r)], \
         \" and \", q}}], \"bottom\"}}]], \"SVG\"]"
      ))
      .unwrap();
      assert!(svg.contains("<svg x="), "{head}: no label picture: {svg}");
      assert!(!svg.contains(">C/"), "{head}: fraction flattened");
    }
  }

  #[test]
  fn test_label_markup_rational_coefficient_over_symbol() {
    // `C/(2 r)` is `Times[1/2, C, r^-1]`: the 2 joins `r` in the
    // denominator of one stacked fraction, never the ambiguous `C/2/r`.
    let texts = |expr: &str| -> Vec<String> {
      clear_state();
      let svg =
        interpret(&format!("ExportString[Column[{{{expr}, b}}], \"SVG\"]"))
          .unwrap();
      svg
        .split("<text")
        .skip(1)
        .filter_map(|t| {
          Some(t.split_once('>')?.1.split('<').next()?.to_string())
        })
        .filter(|t| !t.trim().is_empty())
        .collect()
    };
    assert_eq!(texts("C/(2 r)"), ["C", "2", "r", "b"]);
    assert_eq!(texts("3 C/(2 r)"), ["3", "C", "2", "r", "b"]);
    assert_eq!(texts("-C/(2 r)"), ["-", "C", "2", "r", "b"]);
    assert_eq!(texts("C/(2 r s)"), ["C", "2", "r", "s", "b"]);
  }

  #[test]
  fn test_plot_label_column_stays_text_lines() {
    // A title stacked as a `Column` is still set as lines of text.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{}, PlotLabel -> Column[{\"top\", \"bottom\"}]], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("top"), "{svg}");
    assert!(svg.contains(">bottom</tspan>"), "{svg}");
    assert!(!svg.contains("<svg x="), "column became a picture: {svg}");
  }

  #[test]
  fn test_plot_label_larger_heading_line_does_not_enlarge_the_others() {
    // A `Column` title with one larger line takes that line's extra room
    // only, not the larger size for every line, so a drawing squeezed by
    // its height keeps the rest of the picture.
    let drawing_top = |label: &str| -> f64 {
      clear_state();
      let svg = interpret(&format!(
        "ExportString[Graphics[Rectangle[], PlotLabel -> {label}, \
         PlotRange -> {{{{-4, 4}}, {{-4, 4}}}}, ImageSize -> {{550, 420}}], \
         \"SVG\"]"
      ))
      .unwrap();
      let start = svg.find("<g transform=\"translate(").unwrap() + 22;
      let end = start + svg[start..].find(')').unwrap();
      let (_, y) = svg[start..end].split_once(',').unwrap();
      y.parse().unwrap()
    };
    let plain = drawing_top("Column[{\"a\", \"b\", \"c\", \"d\"}]");
    let heading =
      drawing_top("Column[{Style[\"a\", 16], \"b\", \"c\", \"d\"}]");
    // One line grows from 12 to 16 points: Arial's line height is
    // 2288/2048 em, so the band grows by 4 * 2288/2048 points.
    let growth = 4.0 * 2288.0 / 2048.0;
    assert!(
      (heading - plain - growth).abs() < 0.05,
      "plain {plain}, heading {heading}"
    );
  }

  #[test]
  fn test_framed_boxes_as_frame_box_with_options() {
    clear_state();
    assert_eq!(
      interpret("ToBoxes[Framed[x]]").unwrap(),
      "FrameBox[x, StripOnInput -> False]"
    );
    assert_eq!(
      interpret("ToBoxes[Framed[x, Background -> Yellow]]").unwrap(),
      "FrameBox[x, Background -> RGBColor[1, 1, 0], StripOnInput -> False]"
    );
    assert_eq!(
      interpret("ToBoxes[Framed[x], TraditionalForm]").unwrap(),
      "FormBox[FrameBox[x, StripOnInput -> False], TraditionalForm]"
    );
  }

  #[test]
  fn traditional_boxes_of_infix_operator_heads() {
    clear_state();
    assert_eq!(
      interpret("ToBoxes[CenterDot[a, b], TraditionalForm]").unwrap(),
      "FormBox[RowBox[{a, \u{00B7}, b}], TraditionalForm]"
    );
    assert_eq!(
      interpret("ToBoxes[CenterDot[a + b, c], TraditionalForm]").unwrap(),
      "FormBox[RowBox[{RowBox[{(, RowBox[{a, +, b}], )}], \u{00B7}, c}], TraditionalForm]"
    );
    assert_eq!(
      interpret("ToBoxes[CircleTimes[a, b, c], TraditionalForm]").unwrap(),
      "FormBox[RowBox[{a, \u{2297}, b, \u{2297}, c}], TraditionalForm]"
    );
    for (head, glyph) in [
      ("CircleDot", "\u{2299}"),
      ("CirclePlus", "\u{2295}"),
      ("CircleMinus", "\u{2296}"),
      ("Wedge", "\u{22C0}"),
      ("Vee", "\u{22C1}"),
      ("SmallCircle", "\u{2218}"),
      ("Diamond", "\u{22C4}"),
      ("Star", "\u{22C6}"),
    ] {
      assert_eq!(
        interpret(&format!("ToBoxes[{head}[a, b], TraditionalForm]")).unwrap(),
        format!("FormBox[RowBox[{{a, {glyph}, b}}], TraditionalForm]")
      );
    }
  }

  #[test]
  fn test_traditional_form_total_differential_boxes() {
    // Regression: a one-argument `Dt[x]` was typeset as the call
    // `Dt[x]` instead of the total differential `ⅆx`.
    clear_state();
    assert_eq!(
      interpret("ToBoxes[Dt[x], TraditionalForm]").unwrap(),
      "FormBox[RowBox[{TagBox[\u{f74c}, Dt], x}], TraditionalForm]"
    );
    assert_eq!(
      interpret("ToBoxes[Dt[y]/Dt[x], TraditionalForm]").unwrap(),
      "FormBox[FractionBox[RowBox[{TagBox[\u{f74c}, Dt], y}], RowBox[{TagBox[\u{f74c}, Dt], x}]], TraditionalForm]"
    );
    // As the base of a power the differential is parenthesized.
    assert_eq!(
      interpret("ToBoxes[Dt[x]^2, TraditionalForm]").unwrap(),
      "FormBox[SuperscriptBox[RowBox[{(, RowBox[{TagBox[\u{f74c}, Dt], x}], )}], 2], TraditionalForm]"
    );
    // StandardForm keeps the call.
    assert_eq!(
      interpret("ToBoxes[Dt[x], StandardForm]").unwrap(),
      "RowBox[{Dt, [, x, ]}]"
    );
  }

  #[test]
  fn test_tooltip_boxes_as_tagged_tooltip_box() {
    clear_state();
    assert_eq!(
      interpret("ToBoxes[Tooltip[x, y]]").unwrap(),
      "TagBox[TooltipBox[x, y], Annotation[#1, y, Tooltip] & ]"
    );
    assert_eq!(
      interpret("ToBoxes[Tooltip[x, 7/4]]").unwrap(),
      "TagBox[TooltipBox[x, FractionBox[7, 4]], Annotation[#1, 7/4, Tooltip] & ]"
    );
  }

  #[test]
  fn test_typeset_tooltip_draws_only_its_content() {
    // Regression: a `Tooltip[n, value]` in a typeset result (e.g. a
    // Manipulate body listing `Framed[Tooltip[…]]` items) was drawn as the
    // literal `Tooltip[n, value]` source instead of just `n`.
    clear_state();
    let r = interpret_with_stdout(
      "Text[{Framed[Tooltip[2, 1]], Style[Tooltip[4, 7/4], Gray]}]",
    )
    .unwrap();
    let svg = r
      .output_svg
      .or(r.graphics)
      .expect("the result must be typeset");
    assert!(!svg.contains("Tooltip"), "{svg}");
    assert!(svg.contains(">2<"), "{svg}");
    assert!(svg.contains(">4<"), "{svg}");
    // The hover label is not drawn in place.
    assert!(!svg.contains(">7<"), "{svg}");
  }

  #[test]
  fn test_invisible_traditional_boxes_hide_contents() {
    clear_state();
    assert_eq!(
      interpret("ToBoxes[TraditionalForm[Invisible[x]]]").unwrap(),
      "TagBox[FormBox[StyleBox[x, ShowContents -> False, StripOnInput -> False], TraditionalForm], TraditionalForm, Editable -> True]"
    );
  }

  #[test]
  fn test_held_standard_boxes_are_tagged() {
    // Regression: StandardForm boxes of `HoldForm[…]` dropped the
    // `TagBox[…, HoldForm]` that marks them, at any depth.
    clear_state();
    assert_eq!(
      interpret("ToBoxes[HoldForm[a]]").unwrap(),
      "TagBox[a, HoldForm]"
    );
    assert_eq!(
      interpret("ToBoxes[HoldForm[1 + 2]]").unwrap(),
      "TagBox[RowBox[{1, +, 2}], HoldForm]"
    );
    assert_eq!(
      interpret("ToBoxes[f[HoldForm[x]]]").unwrap(),
      "RowBox[{f, [, TagBox[x, HoldForm], ]}]"
    );
    assert_eq!(
      interpret("ToBoxes[HoldForm[a + b]^2]").unwrap(),
      "SuperscriptBox[RowBox[{(, TagBox[RowBox[{a, +, b}], HoldForm], )}], 2]"
    );
  }

  #[test]
  fn test_power_base_with_its_own_script_is_parenthesized() {
    // Regression: a power base that sets with a superscript of its own or
    // a postfix operator lost its brackets in StandardForm boxes.
    clear_state();
    assert_eq!(
      interpret("ToBoxes[(a!)^2]").unwrap(),
      "SuperscriptBox[RowBox[{(, RowBox[{a, !}], )}], 2]"
    );
    assert_eq!(
      interpret("ToBoxes[HoldForm[(a!!)^2]]").unwrap(),
      "TagBox[SuperscriptBox[RowBox[{(, RowBox[{a, !!}], )}], 2], HoldForm]"
    );
    assert_eq!(
      interpret("ToBoxes[HoldForm[(a^b)^c]]").unwrap(),
      "TagBox[SuperscriptBox[RowBox[{(, SuperscriptBox[a, b], )}], c], HoldForm]"
    );
    // A call delimits itself.
    assert_eq!(
      interpret("ToBoxes[f[x]^2]").unwrap(),
      "SuperscriptBox[RowBox[{f, [, x, ]}], 2]"
    );
  }

  #[test]
  fn test_invisible_standard_boxes_hide_contents() {
    // Regression: only TraditionalForm boxed `Invisible[…]`; in StandardForm
    // (also as a factor of a held product) it was written out as the call
    // `Invisible[…]`, which a typeset row then showed as literal text.
    clear_state();
    assert_eq!(
      interpret("ToBoxes[Invisible[x]]").unwrap(),
      "StyleBox[x, ShowContents -> False, StripOnInput -> False]"
    );
    assert_eq!(
      interpret("ToBoxes[HoldForm[Evaluate[y Invisible[x]]]]").unwrap(),
      "TagBox[RowBox[{y,  , StyleBox[x, ShowContents -> False, StripOnInput -> False]}], HoldForm]"
    );
    let svg = interpret(
      "ExportString[Text[Style[Row[{HoldForm[Evaluate[y Invisible[\"\"]]], \" + \", z}], 18]], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !svg.contains("Invisible"),
      "Invisible[…] leaked as literal text: {svg}"
    );
  }

  #[test]
  fn test_styled_invisible_radical_grid_item_keeps_styled_footprint() {
    // Regression: a typeset item (`Sqrt`) hidden by `Invisible` inside a
    // `Style` dropped the style, so the invisible row was laid out at the
    // default 14 pt instead of the room the visible item takes.
    clear_state();
    let size = |code: &str| {
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      let head = &svg[..svg.find('>').unwrap()];
      head
        .split_whitespace()
        .filter(|a| a.starts_with("width=") || a.starts_with("height="))
        .collect::<Vec<_>>()
        .join(" ")
    };
    let visible = size("Grid[{{Style[3 + 5 Sqrt[5], 30]}}]");
    for code in [
      "Grid[{{Style[Invisible[3 + 5 Sqrt[5]], 30]}}]",
      "Grid[{{Invisible[Style[3 + 5 Sqrt[5], 30]]}}]",
    ] {
      assert_eq!(size(code), visible, "{code}");
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      assert!(svg.contains("opacity=\"0\""), "{code} not hidden: {svg}");
    }
    assert_eq!(
      size("Grid[{{Invisible[3 + 5 Sqrt[5]]}}]"),
      size("Grid[{{3 + 5 Sqrt[5]}}]")
    );
  }

  #[test]
  fn test_held_rational_power_base_is_parenthesized() {
    // Regression: a held `Rational` (`HoldForm[Evaluate[1/4]]`, unlike the
    // held quotient `HoldForm[1/4]`) lost its parentheses under an
    // exponent, so the fraction and its power read as two factors.
    clear_state();
    for form in ["HoldForm[Evaluate[1/4]]^2", "HoldForm[1/4]^2"] {
      assert_eq!(
        interpret(&format!("ToBoxes[{form}]")).unwrap(),
        "SuperscriptBox[RowBox[{(, TagBox[FractionBox[1, 4], HoldForm], )}], 2]"
      );
      assert_eq!(
        interpret(&format!("ToBoxes[{form}, TraditionalForm]")).unwrap(),
        "FormBox[SuperscriptBox[RowBox[{(, TagBox[FractionBox[1, 4], HoldForm], )}], 2], TraditionalForm]"
      );
    }
    assert_eq!(
      interpret("ToBoxes[HoldForm[Evaluate[-3]]^n, TraditionalForm]").unwrap(),
      "FormBox[SuperscriptBox[RowBox[{(, TagBox[RowBox[{-, 3}], HoldForm], )}], n], TraditionalForm]"
    );
    // A held symbol needs none.
    assert_eq!(
      interpret("ToBoxes[HoldForm[x]^2, TraditionalForm]").unwrap(),
      "FormBox[SuperscriptBox[TagBox[x, HoldForm], 2], TraditionalForm]"
    );
  }

  #[test]
  fn test_text_item_of_column_sets_fractions_at_script_size() {
    // Regression: a `Text[…]` shown on its own drew its fractions one
    // script level down (0.75 of the text size), but the same `Text` as an
    // item of a top-level `Column` drew them at full size, so a line of
    // fractions under a picture overflowed its pane.
    clear_state();
    let sizes = |code: &str| -> Vec<String> {
      let svg = interpret_with_stdout(code)
        .unwrap()
        .graphics
        .expect("drawn as a picture");
      svg
        .split("font-size=\"")
        .skip(1)
        .map(|rest| rest.split('"').next().unwrap().to_string())
        .collect()
    };
    let text = "Text[Style[Row[{3/4, \" = \", x}], 20]]";
    let alone = sizes(text);
    assert!(
      alone.iter().any(|s| s.parse::<f64>() == Ok(15.0)),
      "{alone:?}"
    );
    let in_column = sizes(&format!("Column[{{\"head\", {text}}}]"));
    assert!(
      in_column.iter().any(|s| s.parse::<f64>() == Ok(15.0)),
      "fraction digits must be at 0.75 of the text size: {in_column:?}"
    );
    let in_pane = sizes(&format!(
      "Pane[Column[{{\"head\", {text}}}], ImageSize -> {{300, 100}}]"
    ));
    assert!(
      in_pane.iter().any(|s| s.parse::<f64>() == Ok(15.0)),
      "fraction digits must be at 0.75 of the text size: {in_pane:?}"
    );
  }

  #[test]
  fn test_graphics3d_text_keeps_every_line_of_multiline_string() {
    // Regression: a `Text["a\nb", pos]` in Graphics3D painted only its
    // first line.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics3D[Text[\"top\\nbottom\", {0, 0, 0}]], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains(">top</tspan>"), "first line lost: {svg}");
    assert!(svg.contains(">bottom</tspan>"), "second line lost: {svg}");
  }

  #[test]
  fn test_invisible_in_row_plot_label_paints_nothing() {
    // `PlotLabel -> Row[{"text", Invisible[Framed[""]]}]` — a Demonstration
    // pads a label with an invisible item to hold its height steady.
    // Regression: the inline label typesetter had no `Invisible` case, so
    // the wrapper's own text (`Invisible[]`) was drawn after the label.
    clear_state();
    let svg = interpret(
      "ExportString[Plot[x, {x, 0, 1}, PlotLabel -> Row[{\"hello \", Invisible[\"gone\"]}]], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("hello "), "visible label lost: {svg}");
    assert!(
      !svg.contains("Invisible"),
      "Invisible[…] leaked as literal text: {svg}"
    );
    assert!(
      svg.contains("<tspan fill-opacity=\"0\">gone</tspan>"),
      "hidden content should keep its space but be transparent: {svg}"
    );
  }

  #[test]
  fn test_inset_labeled_graphic_embeds_picture() {
    // `Inset[Labeled[Graphics[…], caption], pos, opos, size]` — a
    // Demonstration's usual way to caption a small diagram composited into
    // a larger picture (e.g. a pie chart inset with a "distribution of
    // wealth" label). Regression: `Labeled[…]` was not one of the wrappers
    // `Inset` peels to find its picture, so the whole `Labeled[…]` call
    // printed as literal text (`Labeled[-Graphics-, distribution of
    // wealth]`) instead of drawing the nested circle.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{Inset[Labeled[Graphics[{Circle[]}], \
       Style[\"caption\", {Black, \"Text\"}]], ImageScaled[{0.6, 0.5}], \
       ImageScaled[{0, 0}], 0.5]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains("ellipse"),
      "Inset[Labeled[…]] did not draw the nested circle: {svg}"
    );
    assert!(
      !svg.contains("Labeled["),
      "Inset[Labeled[…]] fell back to printing the call as text: {svg}"
    );
  }

  #[test]
  fn test_inset_tooltip_graphic_embeds_picture() {
    // `Inset[Tooltip[g, tip], pos, opos]` draws `g` with `tip` shown on
    // hover. Regression: `Tooltip[…]` was not peeled off the inset object,
    // so the whole wrapper fell through to the text path and printed
    // `-Graphics-` instead of the picture.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Inset[Tooltip[Graphics[Disk[]], \"tip text\"], \
       ImageScaled[{1, 1}], {Right, Top}], PlotRange -> {{0, 1}, {0, 1}}], \
       \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains("ellipse"),
      "Inset[Tooltip[…]] did not draw the nested disk: {svg}"
    );
    assert!(
      !svg.contains("-Graphics-"),
      "Inset[Tooltip[…]] fell back to printing the object as text: {svg}"
    );
    assert!(
      !svg.contains(">tip text<"),
      "the tooltip text must not be drawn into the picture: {svg}"
    );
  }

  #[test]
  fn test_text_tooltip_displays_only_its_expression() {
    // A notebook shows `Tooltip[expr, tip, opts]` as `expr`, whatever it
    // is; the tip only appears on hover. Regression: a `Tooltip` around
    // text (rather than a picture) was drawn as its source text, options
    // and all.
    clear_state();
    for code in [
      "ExportString[Tooltip[\"Hx\", \"tip text\"], \"SVG\"]",
      "ExportString[Tooltip[Style[Row[{Superscript[\"\", 3], \"Hx\"}], \
       Blue], Text[Column[{\"tip text\"}]], Background -> False], \"SVG\"]",
      "ExportString[Tooltip[\"Hx\"], \"SVG\"]",
    ] {
      let svg = interpret(code).unwrap();
      assert!(svg.contains("Hx"), "{code}: {svg}");
      assert!(!svg.contains("Tooltip"), "{code}: {svg}");
      assert!(!svg.contains("tip text"), "{code}: {svg}");
      assert!(!svg.contains("Background"), "{code}: {svg}");
    }
  }

  #[test]
  fn test_grid_of_text_tooltips_is_not_reflowed_as_source_text() {
    // A grid of tooltipped labels is narrow enough for a content area, so
    // fitting it to that width must not touch it. Regression: each cell
    // was measured as the source text of its `Tooltip[…]` call, found too
    // wide and broken into lines of that source text.
    clear_state();
    let grid = woxi::interpret_to_expr(
      "Grid[Table[Tooltip[Style[\"Hx\", Blue], Text[Column[{Row[{\"n: \", \
       i, \"  \", \"Z: \", j}], Grid[{{\"electron emission\", \
       \"18.591 keV\", \"100%\"}}, Alignment -> Left]}]], Background -> \
       False], {i, 3}, {j, 3}], Spacings -> 0, ItemSize -> 3.25]",
    )
    .unwrap();
    assert!(
      woxi::functions::graphics::wrap_wide_text_to_width(&grid, 530.0)
        .is_none()
    );
  }

  #[test]
  fn test_inset_mouseover_graphic_embeds_picture() {
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Inset[Mouseover[Graphics[Disk[]], \
       Graphics[Circle[]]], {0.5, 0.5}], PlotRange -> {{0, 1}, {0, 1}}], \
       \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("ellipse"), "{svg}");
    assert!(!svg.contains("-Graphics-"), "{svg}");
  }

  #[test]
  fn test_graphics3d_epilog_inset_tooltip_chart() {
    // A `Graphics3D` whose `Epilog` insets a `Tooltip`-wrapped chart in a
    // corner: the chart must be drawn over the 3-D scene, not `-Graphics-`.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics3D[Cuboid[], Epilog -> Inset[Tooltip[\
       BarChart[{1, 2, 3}, BarOrigin -> Left, ImageSize -> 100], \"tip\"], \
       ImageScaled[{1, 1}], {Right, Top}]], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("-Graphics-"), "{svg}");
    assert!(
      svg.matches("<svg").count() >= 3,
      "chart not embedded: {svg}"
    );
  }

  #[test]
  fn test_graphics3d_epilog_spans_whole_picture() {
    // `Epilog` coordinates run from `{0, 0}` to `{1, 1}` across the whole
    // (non-square) picture. Regression: the overlay kept a square aspect
    // ratio, so it was centered and clipped to a square, cutting off
    // anything inset at the right edge of a wide picture.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics3D[Cuboid[], ImageSize -> {500, 250}, \
       Epilog -> Disk[{0.9, 0.5}, 0.05]], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !svg.contains("plotClip_499x249_"),
      "Epilog overlay clipped to a centered square: {svg}"
    );
    let i = svg.rfind("<ellipse cx=\"").unwrap() + 13;
    let cx: f64 = svg[i..i + svg[i..].find('"').unwrap()].parse().unwrap();
    assert!((cx - 450.0).abs() < 2.0, "cx = {cx}: {svg}");
  }

  #[test]
  fn test_tooltip_label_text_fills_string_form() {
    // A `StringForm` tooltip shows its filled-in template, not the
    // `StringForm[…]` call.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Tooltip[Disk[], \
       StringForm[\"value = ``\", 42]]], \"SVG\"]",
    )
    .unwrap();
    // The tip is stored hex-encoded: "value = 42".
    assert!(svg.contains("76616c7565203d203432"), "{svg}");
  }

  /// Hex-encoded labels of every `woxi-tip-` hover group in `svg`.
  fn tooltip_labels_in(svg: &str) -> Vec<String> {
    let mut labels: Vec<String> = svg
      .match_indices("woxi-tip-")
      .map(|(i, _)| {
        let hex: String = svg[i + 9..]
          .chars()
          .take_while(char::is_ascii_hexdigit)
          .collect();
        (0..hex.len())
          .step_by(2)
          .map(|k| u8::from_str_radix(&hex[k..k + 2], 16).unwrap() as char)
          .collect()
      })
      .collect();
    labels.sort();
    labels.dedup();
    labels
  }

  #[test]
  fn test_parametric_plot_tooltip_curves_get_hover_areas() {
    // Regression: `ParametricPlot` looked through `Tooltip` around its
    // curves and dropped the label, so hovering a curve in a live widget
    // showed nothing. Each labeled curve now gets hover areas carrying its
    // own label; an unlabeled curve gets none.
    clear_state();
    let svg = interpret(
      "ExportString[ParametricPlot[{Tooltip[{Cos[t], Sin[t]}, \"circle\"], \
       {t/7, t/7}}, {t, 0, 2 Pi}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(tooltip_labels_in(&svg), vec!["circle".to_string()]);
    // A tooltip around the whole list labels every curve.
    let svg = interpret(
      "ExportString[ParametricPlot[Tooltip[{{Cos[t], Sin[t]}, \
       {2 Cos[t], Sin[t]}}, \"both\"], {t, 0, 2 Pi}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(tooltip_labels_in(&svg), vec!["both".to_string()]);
    // Two labeled curves keep their own labels.
    let svg = interpret(
      "ExportString[ParametricPlot[{Tooltip[{Cos[t], Sin[t]}, \"inner\"], \
       Tooltip[{3 Cos[t], 2 Sin[t]}, Row[{\"outer \", 2}]]}, {t, 0, 2 Pi}], \
       \"SVG\"]",
    )
    .unwrap();
    assert_eq!(
      tooltip_labels_in(&svg),
      vec!["inner".to_string(), "outer 2".to_string()]
    );
  }

  #[test]
  fn test_show_keeps_curve_tooltips_of_plots() {
    // Regression: `Show` redraws a plot from its sampled curves and lost
    // their `Tooltip` labels, so a plot given extra `Epilog` shapes (as a
    // Manipulate does to draw its `Locator`s) had no hover areas.
    clear_state();
    let svg = interpret(
      "ExportString[Show[Plot[{Tooltip[x, \"rising\"], 1 - x}, {x, 0, 1}], \
       Epilog -> {Point[{0.5, 0.5}]}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(tooltip_labels_in(&svg), vec!["rising".to_string()]);
    let svg = interpret(
      "ExportString[Show[ParametricPlot[Tooltip[{Cos[t], Sin[t]}, \
       \"circle\"], {t, 0, 2 Pi}], Epilog -> {Point[{0, 0}]}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(tooltip_labels_in(&svg), vec!["circle".to_string()]);
  }

  #[test]
  fn test_plot_epilog_tooltip_shapes_get_hover_groups() {
    // Regression: a `Tooltip[shape, label]` in a plot's `Epilog` or
    // `Prolog` drew the shape but dropped the label, unlike in `Graphics`.
    clear_state();
    let svg = interpret(
      "ExportString[Plot[x, {x, 0, 1}, Prolog -> {Tooltip[Disk[{0.2, 0.8}, \
       0.05], \"before\"]}, Epilog -> {Transparent, PointSize[0.1], \
       Tooltip[Point[{0.5, 0.5}], Row[{\"p = \", 1/2}]]}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(
      tooltip_labels_in(&svg),
      vec!["before".to_string(), "p = 1/2".to_string()]
    );
  }

  #[test]
  fn test_curve_tooltips_survive_show() {
    // `Show` redraws the plots it is given. Regression: the redrawn curves
    // lost their `Tooltip` labels, whether merged with another plot or
    // layered with plain graphics.
    let count = |code: &str, tip: &str| {
      clear_state();
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      let hex = tip.bytes().fold(String::new(), |mut acc, b| {
        use std::fmt::Write;
        let _ = write!(acc, "{b:02x}");
        acc
      });
      svg.matches(&format!("woxi-tip-{hex}\"")).count()
    };
    let plot = "Plot[{Tooltip[x, \"line\"], x^2, Tooltip[x^3, \"cubic\"]}, \
                {x, 0, 1}]";
    for code in [
      format!("Show[{plot}, ImageSize -> 300]"),
      format!("Show[{plot}, Plot[1 - x, {{x, 0, 1}}]]"),
      format!("Show[Plot[1 - x, {{x, 0, 1}}], {plot}]"),
      format!("Show[{plot}, Graphics[Point[{{0, 0}}]]]"),
      format!("Show[Graphics[Point[{{0, 0}}]], {plot}]"),
    ] {
      assert!(count(&code, "line") > 0, "{code}");
      assert!(count(&code, "cubic") > 0, "{code}");
    }
    // Curves without a label get none.
    clear_state();
    let svg = interpret(
      "ExportString[Show[Plot[{x, x^2}, {x, 0, 1}], \
       Graphics[Point[{0, 0}]]], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("woxi-tip-"));
  }

  #[test]
  fn test_grid_tooltip_cells_are_marked_as_hover_regions() {
    // `Tooltip[label, tip]` cells of a `Grid` are grouped under a hover id
    // carrying the tip (hex-encoded), also when wrapped in `Item`; plain
    // cells and empty tips are not. Regression: grid cells dropped the tip.
    clear_state();
    let svg = interpret(
      "ExportString[Grid[{{Tooltip[Style[\"ab\", Red], \"first\"], \"cd\",        Item[Tooltip[\"ef\", \"third\"]], Tooltip[\"gh\", \"\"]}}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("woxi-tip-").count(), 2, "{svg}");
    // "first" and "third".
    assert!(svg.contains("woxi-tip-6669727374\""), "{svg}");
    assert!(svg.contains("woxi-tip-7468697264\""), "{svg}");
    // The group holds the label's own text.
    let start = svg.find("woxi-tip-6669727374").unwrap();
    let group = &svg[start..start + svg[start..].find("</g>").unwrap()];
    assert!(group.contains(">ab</text>"), "{group}");
    assert!(!group.contains(">cd</text>"), "{group}");
  }

  #[test]
  fn test_tooltip_label_shows_private_use_characters_visibly() {
    // A tooltip label is shown in an ordinary UI font, which has no glyph
    // for Wolfram's private-use characters. Regression: `\[Wolf]` (U+F720)
    // and `\[LightBulb]` (U+F723) were passed through raw and drawn as
    // empty boxes; they now become their visible stand-ins 🐺 and 💡,
    // whether bare symbols, styled, or inside strings and rows.
    clear_state();
    let tip_hex = |code: &str| -> Vec<String> {
      let svg =
        interpret(&format!("ExportString[Graphics[{code}], \"SVG\"]")).unwrap();
      svg
        .match_indices("woxi-tip-")
        .map(|(i, _)| {
          svg[i + 9..]
            .chars()
            .take_while(char::is_ascii_hexdigit)
            .collect()
        })
        .collect()
    };
    let hex = |s: &str| {
      s.bytes().fold(String::new(), |mut acc, b| {
        use std::fmt::Write;
        let _ = write!(acc, "{b:02x}");
        acc
      })
    };
    assert_eq!(
      tip_hex("Tooltip[Rectangle[], Style[\\[Wolf], 60]]"),
      vec![hex("\u{1F43A}")]
    );
    assert_eq!(
      tip_hex("Tooltip[Disk[], \"a\\[LightBulb]b\"]"),
      vec![hex("a\u{1F4A1}b")]
    );
    assert_eq!(
      tip_hex("Tooltip[Point[{0, 0}], Row[{\\[Wolf], \"x\"}]]"),
      vec![hex("\u{1F43A}x")]
    );
  }

  #[test]
  fn test_graphics3d_inset_text_draws_label() {
    // `Inset[obj, {x, y, z}]` in `Graphics3D` — the Demonstrations gallery's
    // usual way to place a label, almost always as
    // `Inset[Text[Style[…]], pos]`. Regression: `Graphics3D`'s primitive
    // collector only recognized a bare `Text[…, pos]` call, so `Inset[…]`
    // was silently dropped and no label was drawn at all.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics3D[{Arrow[{{0, 0, 0}, {1, 1, 1}}], \
       Inset[Text[Style[\"O\", 15]], {0, 0, 0}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains(">O<"),
      "Inset[Text[…]] label was not drawn in Graphics3D: {svg}"
    );

    // The label's wrapper content (here a plain string) still typesets the
    // same way when passed to Inset directly, without the Text[…] wrapper.
    clear_state();
    let svg2 = interpret(
      "ExportString[Graphics3D[{Inset[\"AB\", {0, 0, 0}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg2.contains(">AB<"),
      "Inset[…] with a bare string label was not drawn in Graphics3D: {svg2}"
    );
  }

  #[test]
  fn test_plot_aspect_ratio_sizes_frame_not_canvas() {
    // AspectRatio sets the height/width ratio of the plotting *area* (the data
    // frame), not the whole image. A short ratio must therefore NOT squash the
    // plot: the total image is the frame plus the label/tick margins, so its
    // height exceeds `width * ratio`. Regression for a bug where AspectRatio
    // sized the entire canvas, collapsing ticks/data into a thin band.
    let dims = |svg: &str| -> (f64, f64) {
      let grab = |attr: &str| -> f64 {
        let key = format!("{attr}=\"");
        let start = svg.find(&key).expect("attr present") + key.len();
        let end = svg[start..].find('"').unwrap() + start;
        svg[start..end].parse().unwrap()
      };
      (grab("width"), grab("height"))
    };

    // `Sin[x]^2` never dips below 0, so its x axis runs along the bottom of
    // the frame with the tick labels below it.
    clear_state();
    let short = interpret(
      "ExportString[Plot[Sin[x]^2, {x, 0, 4 Pi}, AspectRatio -> 1/3], \"SVG\"]",
    )
    .unwrap();
    let (w, h) = dims(&short);
    // Frame height alone would be w/3; the real image must be taller because
    // the x tick labels live outside the frame.
    assert!(
      h > w / 3.0 + 5.0,
      "AspectRatio 1/3 collapsed the frame: {w}x{h} (expected height > w/3 + margins)"
    );

    // A taller ratio yields a taller image, and the height grows linearly with
    // the ratio (frame = w' * ratio, margins constant) — never proportional to
    // the whole canvas.
    clear_state();
    let tall = interpret(
      "ExportString[Plot[Sin[x]^2, {x, 0, 4 Pi}, AspectRatio -> 2/3], \"SVG\"]",
    )
    .unwrap();
    let (_, h2) = dims(&tall);
    assert!(
      h2 > h,
      "doubling AspectRatio did not increase image height: {h} -> {h2}"
    );

    // ListPlot / ListLinePlot honor AspectRatio the same way (previously they
    // ignored it and stayed at the default height).
    for head in ["ListPlot", "ListLinePlot"] {
      clear_state();
      let with_ar = interpret(&format!(
        "ExportString[{head}[Table[Sin[t], {{t, 0, 10, 0.2}}], AspectRatio -> 1/3], \"SVG\"]"
      ))
      .unwrap();
      let (lw, lh) = dims(&with_ar);
      assert!(
        lh < lw && (lh - lw / 3.0).abs() < lw / 3.0,
        "{head} ignored AspectRatio 1/3: {lw}x{lh}"
      );
    }
  }

  #[test]
  fn test_plot_small_image_size_keeps_positive_plot_area() {
    // Regression: a small explicit `ImageSize` (an 80x80 panel in a
    // Manipulate's GraphicsGrid, a common real-world case in a Wolfram
    // Demonstration) used to leave the fixed-pixel frame/tick-label margins
    // summing to more than the whole canvas, collapsing the plot area to
    // zero width. Every data point then mapped to the same pixel, so the
    // curve drew as a single vertical line and the tick labels stacked on
    // top of each other instead of spreading down the frame.
    clear_state();
    let svg = interpret(
      "ExportString[Plot[Sin[x], {x, -Pi, Pi}, Frame -> True, ImageSize -> {80, 80}], \"SVG\"]",
    )
    .unwrap();
    let mut min_x = f64::MAX;
    let mut max_x = f64::MIN;
    for points in svg.split("points=\"").skip(1) {
      let Some(points) = points.split('"').next() else {
        continue;
      };
      for pair in points.split_whitespace() {
        if let Some(x) =
          pair.split(',').next().and_then(|s| s.parse::<f64>().ok())
        {
          min_x = min_x.min(x);
          max_x = max_x.max(x);
        }
      }
    }
    assert!(
      max_x - min_x > 100.0,
      "the plot collapsed to a single x position: {min_x}..{max_x}"
    );
  }

  #[test]
  fn test_framed_graphics_fits_data_shape_inside_image_size_box() {
    // Regression: a framed `Graphics` with an explicit `PlotRange` of
    // 30 x 20 and `ImageSize -> {400, 400}` widened the y range to make the
    // drawing square, so the frame showed y ticks (-5, 25) outside the
    // requested range. The drawing must instead keep the requested range and
    // stay centered in the box with the data's shape.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[Disk[{3, 3}, 1], PlotRange -> {{-10, 20}, {0, 20}}, Frame -> True, ImageSize -> {400, 400}], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains(">25</text>"), "y range was widened: {svg}");
  }

  #[test]
  fn test_graphics_grid_image_size_box_holds_elongated_cells() {
    // `g1 = Graphics[...]` with an elongated bounding box (a vertical stack
    // of shapes) keeps its own tall shape in a `GraphicsGrid`, as in
    // wolframscript; an `ImageSize -> {w, h}` is the size of the whole grid,
    // the cells centered in it — not a box the tall cells blow out.
    clear_state();
    let svg = interpret(
      "g1 = Graphics[{Yellow, Table[Disk[{0, n}, 0.4], {n, 0, 3, 1}]}]; \
       ExportString[GraphicsGrid[{{g1, g1}}, ImageSize -> {400, 200}], \"SVG\"]",
    )
    .unwrap();
    let grab = |attr: &str| -> f64 {
      let key = format!("{attr}=\"");
      let start = svg.find(&key).expect("attr present") + key.len();
      let end = svg[start..].find('"').unwrap() + start;
      svg[start..end].parse().unwrap()
    };
    let (w, h) = (grab("width"), grab("height"));
    assert_eq!((w, h), (400.0, 200.0), "{svg}");
  }

  #[test]
  fn test_graphics_grid_span_from_above_draws_nothing() {
    // Regression: `SpanFromAbove` in a `GraphicsGrid` cell (the same
    // spanning marker `Grid` accepts, used by a Demonstration to lay a
    // small plot beside a picture that spans two rows) fell through to the
    // text renderer and printed the literal word "SpanFromAbove" in that
    // cell instead of drawing nothing.
    clear_state();
    let svg = interpret(
      "p1 = Graphics[{Red, Disk[]}]; g1 = Graphics[{Blue, Rectangle[]}]; \
       p2 = Graphics[{Green, Disk[]}]; \
       ExportString[GraphicsGrid[{{p1, g1}, {p2, SpanFromAbove}}, ImageSize -> 400], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !svg.contains("SpanFromAbove"),
      "SpanFromAbove leaked into the rendered SVG as literal text: {svg}"
    );
  }

  /// The `(x, y, width, height)` of every nested cell `<svg>` of a layout
  /// (span placeholders and gaps draw no cell).
  fn graphics_grid_cell_boxes(svg: &str) -> Vec<(f64, f64, f64, f64)> {
    svg
      .split("<svg ")
      .skip(2)
      .map(|cell| {
        let grab = |attr: &str| -> f64 {
          let key = format!("{attr}=\"");
          let start = cell.find(&key).expect("attr present") + key.len();
          let end = cell[start..].find('"').unwrap() + start;
          cell[start..end].parse().unwrap()
        };
        (grab("x"), grab("y"), grab("width"), grab("height"))
      })
      .collect()
  }

  #[test]
  fn test_graphics_grid_span_from_above_spans_rows() {
    // Regression: a picture continued by `SpanFromAbove` covers the rows
    // below it, like in `Grid`. It used to size its own row alone, which
    // shrank every cell of the grid to make the tall picture fit one row.
    for cells in [
      "{{tall, p1}, {SpanFromAbove, p2}}",
      "{{p1, tall}, {p2, SpanFromAbove}}",
    ] {
      clear_state();
      let svg = interpret(&format!(
        "p1 = Graphics[{{Red, Disk[]}}]; p2 = Graphics[{{Green, Disk[]}}]; \
         tall = Graphics[{{Blue, Rectangle[{{0, 0}}, {{1, 2}}]}}]; \
         ExportString[GraphicsGrid[{cells}, ImageSize -> 400], \"SVG\"]"
      ))
      .unwrap();
      let boxes = graphics_grid_cell_boxes(&svg);
      assert_eq!(boxes.len(), 3, "{svg}");
      let tall = boxes.iter().find(|b| b.3 > b.2 * 1.5).expect("tall cell");
      let small: Vec<_> = boxes.iter().filter(|b| b.3 <= b.2 * 1.5).collect();
      assert_eq!(small.len(), 2, "{svg}");
      // The single-row cells keep their full share of the width.
      for b in &small {
        assert!((b.2 - 182.0).abs() <= 1.0, "cell shrunk: {svg}");
      }
      // The spanning cell reaches from the top of the first row to the
      // bottom of the second.
      let top = small.iter().map(|b| b.1).fold(f64::MAX, f64::min);
      let bottom = small.iter().map(|b| b.1 + b.3).fold(0.0, f64::max);
      assert!((tall.1 - top).abs() <= 1.0, "{svg}");
      assert!((tall.1 + tall.3 - bottom).abs() <= 1.0, "{svg}");
    }
  }

  #[test]
  fn test_graphics_grid_span_from_above_is_not_a_column_span() {
    // A `SpanFromAbove` to the right of a picture continues the cell above
    // it, so the picture on its left stays in its own column instead of
    // being centered across both.
    clear_state();
    let svg = interpret(
      "p = Graphics[{Red, Disk[]}]; \
       ExportString[GraphicsGrid[{{p, p}, {p, SpanFromAbove}}, ImageSize -> 400], \"SVG\"]",
    )
    .unwrap();
    let boxes = graphics_grid_cell_boxes(&svg);
    assert_eq!(boxes.len(), 3, "{svg}");
    assert_eq!(boxes[2].0, boxes[0].0, "{svg}");
  }

  #[test]
  fn test_graphics_grid_null_cell_is_a_gap() {
    // An empty (`Null`) cell is blank space of its own: the picture beside
    // it is not stretched or centered across it.
    clear_state();
    let svg = interpret(
      "p = Graphics[{Red, Disk[]}]; \
       ExportString[GraphicsGrid[{{p, Null}, {p, p}}, ImageSize -> 400], \"SVG\"]",
    )
    .unwrap();
    let boxes = graphics_grid_cell_boxes(&svg);
    assert_eq!(boxes.len(), 3, "{svg}");
    assert_eq!(boxes[0].0, boxes[1].0, "{svg}");
    assert_eq!(boxes[0].2, boxes[1].2, "{svg}");
  }

  #[test]
  fn test_graphics_grid_block_span_covers_rows_and_columns() {
    // `SpanFromLeft`/`SpanFromAbove`/`SpanFromBoth` together merge a
    // rectangular block of cells.
    clear_state();
    let svg = interpret(
      "p = Graphics[{Red, Disk[]}]; \
       ExportString[GraphicsGrid[{{p, SpanFromLeft}, {SpanFromAbove, SpanFromBoth}, {p, p}}, \
         ImageSize -> 400], \"SVG\"]",
    )
    .unwrap();
    let boxes = graphics_grid_cell_boxes(&svg);
    assert_eq!(boxes.len(), 3, "{svg}");
    let (big, below) = (boxes[0], boxes[1]);
    assert!(big.2 > 2.0 * below.2 && big.3 > 2.0 * below.3, "{svg}");
    assert!(below.1 >= big.1 + big.3, "{svg}");
  }

  /// The cells of a `GraphicsGrid` SVG: `(x, y, width, height, viewBox
  /// width)` of each nested picture.
  fn graphics_grid_cells_with_view(svg: &str) -> Vec<[f64; 5]> {
    svg
      .lines()
      .filter(|l| l.starts_with("<svg x=\""))
      .map(|cell| {
        let grab = |attr: &str| -> &str {
          let key = format!(" {attr}=\"");
          let start = cell.find(&key).expect("attr present") + key.len();
          let end = cell[start..].find('"').unwrap() + start;
          &cell[start..end]
        };
        let num = |attr: &str| grab(attr).parse::<f64>().unwrap();
        let view_w = grab("viewBox")
          .split_whitespace()
          .nth(2)
          .unwrap()
          .parse::<f64>()
          .unwrap();
        [num("x"), num("y"), num("width"), num("height"), view_w]
      })
      .collect()
  }

  const SPANNED_PLOT_GRID: &str = "ExportString[GraphicsGrid[{\
     {Plot[x, {x, 0, 1}, PlotLabel -> Style[\"top\", 16]], SpanFromLeft}, \
     {Plot[x, {x, 0, 1}, PlotLabel -> \"a\"], Plot[x^2, {x, 0, 1}, PlotLabel -> \"b\"]}}, \
     Frame -> True, Dividers -> {False, All}, ImageSize -> {550, 350}], \"SVG\"]";

  #[test]
  fn test_graphics_grid_column_span_fits_one_cell_height() {
    // A `GraphicsGrid`'s cells are all one size: a plot spanning two
    // columns is fitted into the height of one cell, at its own
    // proportions, instead of making its row about twice as tall as the
    // others.
    clear_state();
    let svg = interpret(SPANNED_PLOT_GRID).unwrap();
    let cells = graphics_grid_cells_with_view(&svg);
    assert_eq!(cells.len(), 3, "{svg}");
    let (top, left, right) = (cells[0], cells[1], cells[2]);
    assert!((top[3] - left[3]).abs() <= 1.0, "{svg}");
    assert!(top[2] < 1.5 * left[2], "{svg}");
    // The fitted plot is centered over the two columns.
    let mid = (left[0] + right[0] + right[2]) / 2.0;
    assert!((top[0] + top[2] / 2.0 - mid).abs() <= 2.0, "{svg}");
  }

  #[test]
  fn test_graphics_grid_cells_drawn_at_shown_size() {
    // A cell the layout shrinks to fit is drawn again at the size it is
    // shown at (plots are drawn at ten units per point), so its labels and
    // ticks keep their point sizes instead of shrinking with the picture.
    clear_state();
    let svg = interpret(SPANNED_PLOT_GRID).unwrap();
    for cell in graphics_grid_cells_with_view(&svg) {
      let scale = cell[2] * 10.0 / cell[4];
      assert!((scale - 1.0).abs() < 0.06, "{cell:?}\n{svg}");
    }
  }

  #[test]
  fn test_graphics_grid_finished_plots_ignore_their_own_image_size() {
    // Regression: a finished plot held in a variable kept the `ImageSize`
    // it was made with when a `GraphicsGrid` drew it again at the cell
    // width, so the sized plots stayed small beside a default-sized one.
    // Every cell is as wide as the others and drawn at the size shown.
    for size in ["{200, 100}", "2 {100, 50}", "150"] {
      clear_state();
      let svg = interpret(&format!(
        "g1 = Plot[x, {{x, -6, 6}}]; \
         g2 = Plot[1/x, {{x, 1/5, 5}}, ImageSize -> {size}]; \
         ExportString[GraphicsGrid[{{{{g1, g2}}, {{g2, g2}}}}], \"SVG\"]"
      ))
      .unwrap();
      let cells = graphics_grid_cells_with_view(&svg);
      assert_eq!(cells.len(), 4, "{size}: {svg}");
      for cell in &cells {
        assert!((cell[2] - cells[0][2]).abs() <= 1.0, "{size}: {svg}");
        let scale = cell[2] * 10.0 / cell[4];
        assert!((scale - 1.0).abs() < 0.06, "{size}: {cell:?}\n{svg}");
      }
    }
  }

  #[test]
  fn test_graphics_grid_inline_plot_computed_image_size() {
    // A plot holds its options, so `ImageSize -> 2 {100, 50}` reaches the
    // layout unevaluated; it sizes the cell exactly like `{200, 100}`.
    let grid = |size: &str| {
      clear_state();
      let svg = interpret(&format!(
        "ExportString[GraphicsGrid[{{{{Plot[x, {{x, 0, 1}}], \
         Plot[x, {{x, 0, 1}}, ImageSize -> {size}]}}}}], \"SVG\"]"
      ))
      .unwrap();
      graphics_grid_cells_with_view(&svg)
    };
    let literal = grid("{200, 100}");
    let computed = grid("2 {100, 50}");
    assert_eq!(literal.len(), 2);
    assert_eq!(literal, computed);
    assert!(
      (computed[0][2] - computed[1][2]).abs() <= 1.0,
      "{computed:?}"
    );
  }

  /// The black lines of a layout's frame and dividers, as
  /// `(x1, y1, x2, y2)`.
  fn layout_frame_lines(svg: &str) -> Vec<[f64; 4]> {
    svg
      .lines()
      .filter(|l| l.starts_with("<line ") && l.contains("rgb(0,0,0)"))
      .map(|l| {
        let grab = |attr: &str| -> f64 {
          let key = format!(" {attr}=\"");
          let start = l.find(&key).unwrap() + key.len();
          let end = l[start..].find('"').unwrap() + start;
          l[start..end].parse().unwrap()
        };
        [grab("x1"), grab("y1"), grab("x2"), grab("y2")]
      })
      .collect()
  }

  #[test]
  fn test_graphics_grid_frame_outlines_cells_with_row_dividers() {
    // `Frame -> True` outlines the cells, not the empty room an
    // `ImageSize -> {w, h}` leaves beside them, and `Dividers -> {False,
    // All}` rules a line between the rows.
    clear_state();
    let svg = interpret(SPANNED_PLOT_GRID).unwrap();
    let cells = graphics_grid_cells_with_view(&svg);
    let lines = layout_frame_lines(&svg);
    let left_edge = cells[1][0];
    let right_edge = cells[2][0] + cells[2][2];
    let verticals: Vec<_> = lines.iter().filter(|l| l[0] == l[2]).collect();
    assert_eq!(verticals.len(), 2, "{svg}");
    assert!((verticals[0][0] - left_edge).abs() <= 2.0, "{svg}");
    assert!((verticals[1][0] - right_edge).abs() <= 2.0, "{svg}");
    let between = cells[1][1];
    assert!(
      lines
        .iter()
        .any(|l| l[1] == l[3] && (l[1] - between).abs() <= 1.0),
      "{svg}"
    );
  }

  #[test]
  fn test_graphics_grid_column_dividers_skip_spanning_cell() {
    // A divider between two columns is broken where one cell spans both.
    clear_state();
    let svg = interpret(
      "d = Graphics[Disk[]]; \
       ExportString[GraphicsGrid[{{d, SpanFromLeft}, {d, d}}, \
         Dividers -> {All, None}, ImageSize -> 300], \"SVG\"]",
    )
    .unwrap();
    let cells = graphics_grid_cells_with_view(&svg);
    let lines = layout_frame_lines(&svg);
    let verticals: Vec<_> = lines.iter().filter(|l| l[0] == l[2]).collect();
    assert_eq!(verticals.len(), 3, "{svg}");
    let middle = verticals
      .iter()
      .find(|l| {
        l[0] > cells[1][0] + 1.0 && l[0] < cells[2][0] + cells[2][2] - 1.0
      })
      .expect("a divider between the columns");
    // It only runs down the second row, from the gap below the top cell.
    let top_bottom = cells[0][1] + cells[0][3];
    assert!(middle[1].min(middle[3]) >= top_bottom - 1.0, "{svg}");
    assert!(middle[1].min(middle[3]) <= cells[1][1] + 1.0, "{svg}");
    assert!(
      !lines.iter().any(|l| l[1] == l[3]),
      "no row dividers: {svg}"
    );
  }

  #[test]
  fn test_list_line_plot_accepts_whole_series_tooltip_wrapper() {
    // `ListLinePlot[Tooltip[data, label], ...]` wraps the *entire* data
    // series in a Tooltip (as opposed to `Tooltip` wrapping individual
    // points) so hovering the line shows `label`. This must plot exactly
    // like the bare series, not report `ListLinePlot::lpn` and stay
    // unevaluated: the data-argument validity check only unwrapped
    // `Tooltip` around single points, not around the whole list.
    clear_state();
    let bare = interpret_with_stdout("ListLinePlot[{1, 4, 9, 16}]").unwrap();
    clear_state();
    let wrapped = interpret_with_stdout(
      "ListLinePlot[Tooltip[{1, 4, 9, 16}, \"squares\"]]",
    )
    .unwrap();
    assert!(
      wrapped.warnings.is_empty(),
      "a whole-series Tooltip wrapper must not raise ListLinePlot::lpn: {:?}",
      wrapped.warnings
    );
    assert_eq!(
      wrapped.result, bare.result,
      "a Tooltip-wrapped series should render identically to the bare series"
    );
  }

  #[test]
  fn test_list_line_plot_accepts_tooltip_wrapped_time_series() {
    // Same whole-argument-wrapper bug as
    // `test_list_line_plot_accepts_whole_series_tooltip_wrapper`, but for the
    // non-List `TimeSeries` data source: the `ListLinePlot::lpn` guard must
    // strip the `Tooltip` before checking for temporal data too, not just
    // before the List/Association check.
    clear_state();
    let bare =
      interpret_with_stdout("ListLinePlot[TimeSeries[{{1, 2}, {2, 4}}]]")
        .unwrap();
    clear_state();
    let wrapped = interpret_with_stdout(
      "ListLinePlot[Tooltip[TimeSeries[{{1, 2}, {2, 4}}], \"series\"]]",
    )
    .unwrap();
    assert!(
      wrapped.warnings.is_empty(),
      "a Tooltip-wrapped TimeSeries must not raise ListLinePlot::lpn: {:?}",
      wrapped.warnings
    );
    assert_eq!(
      wrapped.result, bare.result,
      "a Tooltip-wrapped TimeSeries should render identically to the bare one"
    );
  }

  #[test]
  fn test_plot_color_function_colors_curve_by_coordinates() {
    // `ColorFunction` used to be dropped by Plot, so the whole curve came
    // out in the default series color.
    clear_state();
    let svg = interpret(
      "ExportString[Plot[x, {x, -1, 1}, \
         ColorFunction -> Function[{x, y}, If[y > 0, Red, Blue]], \
         ColorFunctionScaling -> False], \"SVG\"]",
    )
    .unwrap();
    // The curve is one polyline stroked with a gradient through the
    // colors at its vertices (Wolfram's `VertexColors`).
    assert!(svg.contains("stop-color=\"#FF0000\""), "{svg}");
    assert!(svg.contains("stop-color=\"#0000FF\""), "{svg}");
    assert!(svg.contains("stroke=\"url(#cfgrad"), "{svg}");
    assert!(!svg.contains("stroke=\"#5E81B5\""), "{svg}");

    // A one-parameter function sees the x coordinate rescaled to 0..1.
    clear_state();
    let scaled = interpret(
      "ExportString[Plot[x, {x, 0, 10}, \
         ColorFunction -> Function[t, If[t < 0.5, Red, Blue]]], \"SVG\"]",
    )
    .unwrap();
    assert!(scaled.contains("stop-color=\"#FF0000\""), "{scaled}");
    assert!(scaled.contains("stop-color=\"#0000FF\""), "{scaled}");
  }

  #[test]
  fn test_dense_color_function_line_shades_each_step_along_itself() {
    // A joined ListPlot whose steps are narrower than the stroke used to be
    // painted with one horizontal gradient, which colors a steep step by
    // its x position only: an oscillating series came out as vertical
    // stripes instead of shading from the low to the high color.
    clear_state();
    let svg = interpret(
      "ExportString[ListPlot[Table[Mod[k, 2], {k, 0, 399}], Joined -> True, \
         ColorFunction -> Function[{x, y}, If[y < 1/2, Red, Blue]]], \
         \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("cfgrad"), "{svg}");
    // One line per step, each with its own gradient running along it
    // from the color at its first vertex to the color at its second.
    assert_eq!(svg.matches("stroke=\"url(#cfseg").count(), 399);
    let first = svg.split("id=\"cfseg").nth(1).unwrap();
    let first = first.split("</linearGradient>").next().unwrap();
    assert!(
      first.contains("offset=\"0\" stop-color=\"#FF0000\"")
        && first.contains("offset=\"1\" stop-color=\"#0000FF\""),
      "{first}"
    );

    // Sparse steps keep the single horizontal gradient.
    clear_state();
    let sparse = interpret(
      "ExportString[ListPlot[{1, 3, 2, 5, 4}, Joined -> True, \
         ColorFunction -> Function[{x, y}, Hue[y]]], \"SVG\"]",
    )
    .unwrap();
    assert!(sparse.contains("stroke=\"url(#cfgrad"), "{sparse}");
    assert!(!sparse.contains("cfseg"), "{sparse}");
  }

  #[test]
  fn test_plot_label_string_with_newlines_stacks_lines() {
    clear_state();
    let svg = interpret(
      "ExportString[Plot[x, {x, 0, 1}, PlotLabel -> \"top\\nbottom\"], \
         \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains(">top<tspan"), "{svg}");
    assert!(svg.contains(">bottom</tspan>"), "{svg}");
  }

  #[test]
  fn test_plot_label_style_sets_frame_label_size_and_color() {
    // LabelStyle -> {size, color} must restyle the FrameLabel/AxesLabel/
    // PlotLabel text; it used to be accepted and silently dropped, so a
    // Demonstration asking for large, high-contrast labels rendered them at
    // the default small gray size instead.
    clear_state();
    let plain = interpret(
      "ExportString[Plot[Sin[x], {x, 0, 2 Pi}, \
         Frame -> True, FrameLabel -> {\"t\", \"y\"}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !plain.contains("fill=\"rgb(255,0,0)\""),
      "an unstyled frame label must not already be red"
    );

    clear_state();
    let styled = interpret(
      "ExportString[Plot[Sin[x], {x, 0, 2 Pi}, \
         Frame -> True, FrameLabel -> {\"t\", \"y\"}, LabelStyle -> {20, Red}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      styled.contains("font-size=\"200\""),
      "LabelStyle size 20 must scale to font-size 200 at the default 10x \
       render scale: {styled}"
    );
    assert!(
      styled.contains("fill=\"rgb(255,0,0)\""),
      "LabelStyle color Red must reach the frame label: {styled}"
    );

    // The same option reaches a Plot wrapped in Show, the way a
    // Demonstration typically applies it to a Which-selected sub-plot.
    clear_state();
    let via_show = interpret(
      "ExportString[Show[Plot[Sin[x], {x, 0, 2 Pi}, \
         Frame -> True, FrameLabel -> {\"t\", \"y\"}], LabelStyle -> {20, Red}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      via_show.contains("font-size=\"200\"")
        && via_show.contains("fill=\"rgb(255,0,0)\""),
      "LabelStyle applied via Show must still restyle the frame label: {via_show}"
    );
  }

  #[test]
  fn test_frame_label_needs_a_frame() {
    // `FrameLabel` captions the frame's edges, so a plot or picture
    // without a frame shows none of its labels (they used to be drawn
    // over the axes, colliding with the tick labels).
    for code in [
      "Plot[x, {x, 0, 1}, FrameLabel -> {\"aaa\", \"bbb\"}]",
      "ListPlot[{1, 2, 3}, Frame -> False, FrameLabel -> {\"aaa\", \"bbb\"}]",
      "Show[ListLinePlot[{1, 2, 3}], FrameLabel -> {\"aaa\", \"bbb\"}]",
      "Graphics[Line[{{0, 0}, {1, 1}}], FrameLabel -> {\"aaa\", \"bbb\"}]",
    ] {
      clear_state();
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      assert!(
        !svg.contains("aaa") && !svg.contains("bbb"),
        "unframed {code} must not draw its FrameLabel"
      );
    }
    for code in [
      "Plot[x, {x, 0, 1}, Frame -> True, FrameLabel -> {\"aaa\", \"bbb\"}]",
      "Graphics[Line[{{0, 0}, {1, 1}}], Frame -> True, \
       FrameLabel -> {\"aaa\", \"bbb\"}]",
    ] {
      clear_state();
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      assert!(
        svg.contains("aaa") && svg.contains("bbb"),
        "framed {code} must draw its FrameLabel"
      );
    }
  }

  #[test]
  fn test_frame_label_grid_renders_as_embedded_table() {
    // `FrameLabel -> Grid[…]` (a Demonstration frame-labeling a plot with a
    // summary table, as the Wolfram Demonstrations Project's authoring
    // template shows) used to vanish entirely: `expr_to_label` treats `Grid`
    // as a known builtin application and returns `None` for it, so the
    // label silently dropped instead of showing the table. It must now
    // embed the table as a picture below the frame.
    clear_state();
    let svg = interpret(
      "ExportString[Plot[Sin[x], {x, 0, 2 Pi}, Frame -> True, \
         FrameLabel -> Grid[{{\"a\", \"b\"}, {1, 2}}, Frame -> All]], \
         \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.matches("<svg").count() > 1,
      "a Grid FrameLabel must embed a nested <svg> table, not just the \
       outer plot: {svg}"
    );
    assert!(
      svg.contains(">a<") && svg.contains(">b<"),
      "the embedded table must carry the Grid's own cell text: {svg}"
    );

    // A bare (non-Grid) FrameLabel keeps rendering as plain text, unchanged.
    clear_state();
    let text_svg = interpret(
      "ExportString[Plot[Sin[x], {x, 0, 2 Pi}, Frame -> True, \
         FrameLabel -> \"t\"], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(
      text_svg.matches("<svg").count(),
      1,
      "a plain-text FrameLabel must not embed any nested <svg>: {text_svg}"
    );
    assert!(
      text_svg.contains(">t<"),
      "the plain-text FrameLabel must still render as text: {text_svg}"
    );
  }

  #[test]
  fn test_wide_frame_label_grid_fits_inside_the_image() {
    // A table wider than the frame was drawn at the frame's full width but
    // the room below the frame was reserved for it at 85% of the image's
    // width, so its last rows spilled past the bottom of the image.
    fn attr(tag: &str, name: &str) -> f64 {
      let start = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
      let len = tag[start..].find('"').unwrap();
      tag[start..start + len].parse().unwrap()
    }
    fn view_box_height(tag: &str) -> f64 {
      let start = tag.find("viewBox=\"").unwrap() + 9;
      let len = tag[start..].find('"').unwrap();
      tag[start..start + len]
        .split_whitespace()
        .nth(3)
        .unwrap()
        .parse()
        .unwrap()
    }
    let table = "Grid[Table[{n, Sin[n x]/(n Sqrt[x]), \
       D[Sin[n x]/(n Sqrt[x]), x], \"a rather long column header\", \
       \"another long column header\"}, {n, 4}], Frame -> All]";
    for (edge, labels) in [
      ("bottom", format!("{{{table}}}")),
      ("top", format!("{{{{None, None}}, {{None, {table}}}}}")),
    ] {
      clear_state();
      let svg = interpret(&format!(
        "ExportString[Plot[x, {{x, 0, 1}}, Frame -> True, \
           AspectRatio -> 1/Pi, ImageSize -> {{580, Automatic}}, \
           FrameLabel -> {labels}], \"SVG\"]"
      ))
      .unwrap();
      let tags: Vec<&str> = svg
        .match_indices("<svg")
        .map(|(i, _)| &svg[i..i + svg[i..].find('>').unwrap()])
        .collect();
      let image_h = view_box_height(tags[0]);
      let table_tag = tags
        .iter()
        .find(|t| t.contains(" x=\"") && attr(t, "width") > 1000.0)
        .unwrap_or_else(|| panic!("no embedded {edge} table: {svg}"));
      let (y, h) = (attr(table_tag, "y"), attr(table_tag, "height"));
      assert!(
        // One render unit (a tenth of a pixel) of slack for rounding.
        y >= -1.0 && y + h <= image_h + 1.0,
        "the {edge} table ({y}..{}) must lie within the image (0..{image_h})",
        y + h
      );
    }
  }

  #[test]
  fn test_frame_label_graphics_is_drawn_as_a_picture() {
    // A `FrameLabel` entry that is a `Graphics[…]` (arrows pointing along
    // the edge) was dropped; it is drawn as a picture beside its edge. One
    // wider than the frame is drawn again at the frame's width instead of
    // being scaled down, so its text keeps its size.
    fn nested_svg(svg: &str) -> (f64, f64) {
      let tag = svg.match_indices("<svg ").nth(1).map_or_else(
        || panic!("no nested <svg> label: {svg}"),
        |(at, _)| &svg[at..at + svg[at..].find('>').unwrap()],
      );
      let attr = |name: &str| {
        let from = tag.find(name).unwrap() + name.len();
        tag[from..].split('"').next().unwrap().to_string()
      };
      let width: f64 = attr(" width=\"").parse().unwrap();
      let view_w: f64 = attr(" viewBox=\"")
        .split(' ')
        .nth(2)
        .unwrap()
        .parse()
        .unwrap();
      (width, view_w)
    }
    for edge in ["{\"b\", {}}", "{{}, \"t\"}"] {
      for (size, expected) in [(500, 320.0), (50, 50.0)] {
        clear_state();
        let label = format!(
          "Graphics[{{Arrow[{{{{0, 0}}, {{100, 0}}}}], \
             Text[\"mid\", {{50, 0}}]}}, ImageSize -> {size}]"
        );
        let labels = edge.replace("{}", &label);
        let svg = interpret(&format!(
          "ExportString[Plot[x, {{x, -1, 1}}, Frame -> True, \
             FrameLabel -> {{{{\"a\", \"\"}}, {labels}}}, \
             ImagePadding -> {{{{40, 40}}, {{35, 35}}}}, ImageSize -> 400], \
             \"SVG\"]"
        ))
        .unwrap();
        let (width, view_w) = nested_svg(&svg);
        assert!(svg.contains(">mid<"), "label text missing: {svg}");
        assert!(
          (view_w - expected).abs() < 0.5,
          "an ImageSize -> {size} label on a 320 px edge is drawn \
           {expected} px wide, got {view_w}"
        );
        // Drawn at its own scale: one label pixel is one plot pixel.
        assert!(
          (width / view_w - 10.0).abs() < 0.05,
          "label scaled by {} instead of drawn at size",
          width / view_w / 10.0
        );
      }
    }
  }

  #[test]
  fn test_axes_label_builtin_head_application_is_drawn() {
    // An `AxesLabel` entry that applies a built-in function (`Re[Z]`,
    // `-Im[Z]`) vanished: `applied_label` only kept a built-in head when
    // one of its arguments was a script call.
    clear_state();
    let svg = interpret(
      "ExportString[ListPlot[{{1, 2}, {3, 4}}, \
         AxesLabel -> {Re[Z], -Im[Z]}], \"SVG\"]",
    )
    .unwrap();
    // A graphic's labels are set in TraditionalForm: round brackets and
    // an italic single-letter symbol.
    let z = "<tspan font-style=\"italic\">Z</tspan>";
    assert!(
      svg.contains(&format!(">Re({z})</text>")),
      "missing x label: {svg}"
    );
    assert!(
      svg.contains(&format!(">-Im({z})</text>")),
      "missing y label: {svg}"
    );
  }

  #[test]
  fn test_list_plot_drops_points_outside_plot_range() {
    // Dots above/below an explicit `PlotRange` were pinned to the frame
    // edge; Wolfram clips them, so only in-range dots are drawn.
    clear_state();
    let svg = interpret(
      "ExportString[ListPlot[{1, 5, 2, 9, 3}, \
         PlotRange -> {All, {0, 4}}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("<circle").count(), 3, "{svg}");
  }

  #[test]
  fn test_list_plot_clips_dots_on_plot_range_edge() {
    // A dot sitting exactly on an edge of an explicit `PlotRange` was drawn
    // whole, spilling over the axis; Wolfram clips it to the plot region,
    // so only the part inside the range is drawn.
    clear_state();
    let svg = interpret(
      "ExportString[ListPlot[{{1, 0}, {2, 0.5}, {3, 1}}, \
         PlotRange -> {{0, 4}, {0, 1}}], \"SVG\"]",
    )
    .unwrap();
    // Only the middle dot lies wholly inside the range.
    assert_eq!(svg.matches("<circle").count(), 1, "{svg}");
    let pieces: Vec<&str> = svg
      .match_indices("<polygon")
      .map(|(i, _)| &svg[i..i + svg[i..].find("/>").unwrap()])
      .filter(|p| p.contains("fill=\"#3D99CC\""))
      .collect();
    assert_eq!(pieces.len(), 2, "{svg}");
    // Each clipped dot keeps one half: its points span the dot's full
    // width but only half its height.
    for piece in pieces {
      let pts: Vec<(f64, f64)> = piece
        .split("points=\"")
        .nth(1)
        .unwrap()
        .split_whitespace()
        .filter_map(|xy| {
          let (x, y) = xy.trim_end_matches('"').split_once(',')?;
          Some((x.parse().ok()?, y.parse().ok()?))
        })
        .collect();
      let span = |f: fn(&(f64, f64)) -> f64| {
        let vs: Vec<f64> = pts.iter().map(f).collect();
        vs.iter().copied().fold(f64::MIN, f64::max)
          - vs.iter().copied().fold(f64::MAX, f64::min)
      };
      let (w, h) = (span(|p| p.0), span(|p| p.1));
      assert!((h / w - 0.5).abs() < 0.1, "not a half dot: {piece}");
    }
  }

  #[test]
  fn test_axes_label_letter_script_is_typeset() {
    // `Subscript[x, n]` has no Unicode subscript for a letter, so the label
    // flattened to a flat `xn`; it must draw `n` as a lowered `<tspan>`,
    // with base and script in `TraditionalForm` italics.
    clear_state();
    let svg = interpret(
      "ExportString[ListLinePlot[{1, 3, 2}, \
         AxesLabel -> {n, Subscript[x, n]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains(
        "<tspan font-style=\"italic\">x</tspan><tspan baseline-shift=\"sub\" \
         font-size=\"90%\"><tspan font-style=\"italic\">n</tspan></tspan></text>"
      ),
      "subscript letter not typeset: {svg}"
    );
    let svg = interpret(
      "ExportString[Plot[x, {x, 0, 1}, AxesLabel -> {None, Superscript[y, k]}], \
         \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains(
        "<tspan font-style=\"italic\">y</tspan><tspan baseline-shift=\"super\" \
         font-size=\"90%\"><tspan font-style=\"italic\">k</tspan></tspan></text>"
      ),
      "superscript letter not typeset: {svg}"
    );
  }

  #[test]
  fn test_frame_label_left_multiline_stacks_lines() {
    // A left `FrameLabel` containing a newline used to be drawn as one
    // rotated `<text>` with a raw line break, so the second line was lost.
    // Each line must be its own tspan.
    clear_state();
    let svg = interpret(
      "ExportString[ListPlot[{{1, 2}, {2, 3}, {3, 1}}, Frame -> True, \
         FrameLabel -> {\"x\", \"first\\nsecond\"}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains(">first</tspan>") && svg.contains(">second</tspan>"),
      "each line of a multi-line left FrameLabel must be its own tspan: {svg}"
    );
  }

  #[test]
  fn test_frame_label_power_renders_as_unicode_superscript() {
    // A `FrameLabel`/`AxesLabel` entry built from `base^exp` (a Demonstration
    // typesets `e^(iΩ)` as `Style["e", Italic]^Row[{Style["i", Italic],
    // "Ω"}]`) used to vanish entirely: `expr_to_label` had no arm for
    // `Expr::BinaryOp { op: Power, .. }`, so a bare Power entry returned
    // `None` outright, and a Power nested inside a `Row[…]` was silently
    // skipped by the row's `filter_map` while the rest of the row's text
    // stayed — e.g. `"H(", base^exp, ")"` rendered as `"H()"`.
    clear_state();

    // A bare Power FrameLabel entry.
    let svg = interpret(
      "ExportString[Plot[Sin[x], {x, 0, 2 Pi}, Frame -> True, \
         FrameLabel -> {\"t\", x^2}], \"SVG\"]",
    )
    .unwrap();
    // It is set in TraditionalForm: an italic x with a raised 2.
    assert!(
      svg.contains(
        "<tspan font-style=\"italic\">x</tspan>\
         <tspan baseline-shift=\"super\" font-size=\"90%\">2</tspan></text>"
      ),
      "a bare Power FrameLabel entry must render as a superscript, \
       not vanish: {svg}"
    );

    // A Power nested inside a Row alongside other text, the way a
    // Demonstration typesets a styled base raised to a styled exponent.
    clear_state();
    let svg2 = interpret(
      "ExportString[Plot[Sin[x], {x, 0, 2 Pi}, Frame -> True, \
         FrameLabel -> Row[{\"H(\", Style[\"e\", Italic]^Row[{\
         Style[\"i\", Italic], \"t\"}], \")\"}]], \"SVG\"]",
    )
    .unwrap();
    // The styled base and exponent keep their styles, the exponent raised.
    assert!(
      svg2.contains(
        "H(<tspan font-style=\"italic\">e</tspan><tspan \
         baseline-shift=\"super\" font-size=\"90%\"><tspan \
         font-style=\"italic\">i</tspan>t</tspan>)"
      ),
      "a Power nested in a Row must render alongside the row's other text, \
       not leave a gap: {svg2}"
    );
  }

  #[test]
  fn frame_labels_stay_whole_inside_a_tight_image_padding() {
    // The gap between a frame's tick labels and its `FrameLabel` closes when
    // `ImagePadding` leaves slightly too little room for it; an ample
    // padding keeps the gap.
    // Distance of the left and bottom label's baseline from the frame.
    let baselines = |left: f64, bottom: f64| {
      clear_state();
      let svg = interpret(&format!(
        "ExportString[Graphics[{{Line[{{{{0, 0}}, {{360, 100}}}}]}}, \
         Frame -> True, FrameLabel -> {{\"bottom\", \"left\"}}, \
         AspectRatio -> 1/2, ImageSize -> 300, \
         ImagePadding -> {{{{{left}, 5}}, {{{bottom}, 5}}}}], \"SVG\"]"
      ))
      .unwrap();
      let attr = |label: &str, name: &str| -> f64 {
        let end = format!(">{label}</text>");
        let line = svg.lines().find(|l| l.ends_with(&end)).unwrap();
        let (_, value) = line.split_once(&format!(" {name}=\"")).unwrap();
        value.split('"').next().unwrap().parse().unwrap()
      };
      let frame_height = (300.0 - left - 5.0) / 2.0;
      (-attr("left", "x"), attr("bottom", "y") - frame_height)
    };
    let (ample_left, ample_bottom) = baselines(80.0, 80.0);
    let (tight_left, tight_bottom) = baselines(34.0, 30.0);
    // At 10 pt the glyphs rise about 9 pt above the baseline and reach about
    // 2 pt below it.
    assert!(ample_left + 9.0 > 34.0 && ample_bottom + 2.0 > 30.0);
    assert!(tight_left + 9.0 <= 34.0, "{tight_left}");
    assert!(tight_bottom + 2.0 <= 30.0, "{tight_bottom}");
  }

  #[test]
  fn test_axes_label_shrinks_to_fit_image_padding() {
    // An x `AxesLabel` sits right of the axis; when `ImagePadding` leaves
    // less room than the label needs it must shrink instead of running
    // past the canvas edge, while a roomy padding keeps the 10 pt size (100 in the 10x-scaled SVG).
    clear_state();
    let tight = interpret(
      "ExportString[Plot[x, {x, 0, 1}, ImageSize -> 400, \
         ImagePadding -> {{40, 60}, {30, 20}}, \
         AxesLabel -> {\"a long axis label\", \"y\"}], \"SVG\"]",
    )
    .unwrap();
    let label_tag = tight
      .lines()
      .find(|l| l.contains(">a long axis label"))
      .expect("x label drawn");
    assert!(
      !label_tag.contains("font-size=\"100\""),
      "label wider than the right padding must shrink: {label_tag}"
    );

    clear_state();
    let roomy = interpret(
      "ExportString[Plot[x, {x, 0, 1}, ImageSize -> 400, \
         ImagePadding -> {{40, 200}, {30, 20}}, \
         AxesLabel -> {\"a long axis label\", \"y\"}], \"SVG\"]",
    )
    .unwrap();
    let label_tag = roomy
      .lines()
      .find(|l| l.contains(">a long axis label"))
      .expect("x label drawn");
    assert!(
      label_tag.contains("font-size=\"100\""),
      "label that fits keeps its size: {label_tag}"
    );
  }

  #[test]
  fn test_axes_label_newline_breaks_the_label_into_lines() {
    // A newline in an AxesLabel string starts a new line, as in Wolfram:
    // each line becomes its own `<tspan>` restarting at the label's x,
    // instead of a raw newline that SVG collapses into a space.
    clear_state();
    let svg = interpret(
      "ExportString[Plot[x^2, {x, 0, 3}, \
         AxesLabel -> {\"time\\n(s)\", \"first\\nsecond\\nthird\"}], \"SVG\"]",
    )
    .unwrap();
    let text_of = |needle: &str| {
      svg
        .lines()
        .find(|l| l.contains(needle))
        .unwrap_or_else(|| panic!("{needle} drawn: {svg}"))
        .to_string()
    };
    let y_tag = text_of(">first<");
    assert!(!y_tag.contains('\n'), "no raw newline: {y_tag}");
    assert_eq!(y_tag.matches("<tspan x=").count(), 3, "{y_tag}");
    assert!(y_tag.contains(">second</tspan>"), "{y_tag}");
    assert!(y_tag.contains(">third</tspan>"), "{y_tag}");
    let x_tag = text_of(">time<");
    assert_eq!(x_tag.matches("<tspan x=").count(), 2, "{x_tag}");
    assert!(x_tag.contains(">(s)</tspan>"), "{x_tag}");

    // Each following line sits one positive line pitch below the last.
    let pitches: Vec<f64> = y_tag
      .split("dy=\"")
      .skip(1)
      .map(|p| p.split('"').next().unwrap().parse::<f64>().unwrap())
      .collect();
    assert_eq!(pitches[0], 0.0, "{y_tag}");
    assert!(pitches[1] > 0.0 && pitches[1] == pitches[2], "{y_tag}");
  }

  #[test]
  fn test_axes_label_none_suppresses_that_axis_label() {
    // `AxesLabel -> {label, None}` (or `{None, label}`) must omit the axis
    // whose entry is the bare symbol `None`, not print the literal text
    // "None" — it used to leak through because `expr_to_label` returned
    // `Some("None".to_string())` for any identifier, including `None`.
    clear_state();
    let y_none = interpret(
      "ExportString[Plot[Sin[x], {x, 0, 2 Pi}, \
         AxesLabel -> {\"t\", None}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !y_none.contains(">None<"),
      "AxesLabel -> {{\"t\", None}} must not render the text None: {y_none}"
    );
    assert!(
      y_none.contains(">t<"),
      "AxesLabel -> {{\"t\", None}} must still render the x label: {y_none}"
    );

    clear_state();
    let x_none = interpret(
      "ExportString[Plot[Sin[x], {x, 0, 2 Pi}, \
         AxesLabel -> {None, \"y\"}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !x_none.contains(">None<"),
      "AxesLabel -> {{None, \"y\"}} must not render the text None: {x_none}"
    );
    assert!(
      x_none.contains(">y<"),
      "AxesLabel -> {{None, \"y\"}} must still render the y label: {x_none}"
    );

    // The same option reaches a Plot wrapped in Show, as in the widget's
    // `AxesLabel -> {Style["t", Italic], None}` from the source Demonstration.
    clear_state();
    let via_show = interpret(
      "ExportString[Show[Plot[Sin[x], {x, 0, 2 Pi}], \
         AxesLabel -> {Style[\"t\", Italic], None}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      !via_show.contains(">None<"),
      "AxesLabel -> {{.., None}} applied via Show must not render None: {via_show}"
    );
  }

  #[test]
  fn test_x_axis_touching_zero_leaves_room_for_tick_labels() {
    // A y range that only *touches* zero (`PlotRange -> {0, ...}`, common
    // for a histogram or a PDF plot) draws the x axis flush with the
    // bottom edge of the picture rather than through its middle. That axis
    // used to be classified as "interior" (spans zero) and given only a 6px
    // gutter — too little for its 14px tick-label text, which then drew
    // below the SVG's own height and was clipped off entirely by any
    // conforming renderer.
    clear_state();
    let svg = interpret(
      "ExportString[Graphics[{Blue, Rectangle[{0, 0}, {1, 3}]}, \
         Axes -> True, PlotRange -> {{-0.5, 2}, {0, 4}}, \
         ImageSize -> {300, 200}], \"SVG\"]",
    )
    .unwrap();
    let height: f64 = svg
      .split("height=\"")
      .nth(1)
      .and_then(|s| s.split('"').next())
      .and_then(|s| s.parse().ok())
      .expect("svg must declare a height");
    let mut found_x_tick = false;
    for line in svg.lines() {
      // The x tick labels: centered on their ticks.
      if !line.starts_with("<text") || !line.contains("text-anchor=\"middle\"")
      {
        continue;
      }
      let y: f64 = line
        .split("y=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .and_then(|s| s.parse().ok())
        .expect("tick text must declare y");
      found_x_tick = true;
      // `y` is the baseline; Arial's descent at 10 pt is 2.1 pt.
      assert!(
        y + 2.1 <= height,
        "x-axis tick label at y={y} (font-size 10) must fit within the \
         svg's own height={height}, not be clipped off the bottom: {svg}"
      );
    }
    assert!(
      found_x_tick,
      "Axes -> True must draw x-axis tick labels: {svg}"
    );
  }

  #[test]
  fn test_audio_missing_file_still_renders_player_chrome() {
    // A file-backed Audio whose file cannot be read (missing here; any local
    // path in the browser playground) still renders the player chrome: the
    // audio output is captured with an empty payload and the file's name.
    clear_state();
    let r =
      interpret_with_stdout("Audio[File[\"/nonexistent/jazz_no1.flac\"]]")
        .unwrap();
    assert_eq!(r.result, "-Audio-");
    let audio = r.sound.expect("file-backed Audio should produce audio");
    assert_eq!(audio.base64, "");
    assert_eq!(audio.mime, "audio/flac");
    assert_eq!(audio.label.as_deref(), Some("jazz_no1.flac"));
  }

  #[test]
  fn test_audio_symbolic_data_keeps_text_echo_in_visual_mode() {
    // Audio with non-numeric data cannot become a player and keeps its
    // symbolic echo even in visual mode.
    clear_state();
    let r = interpret_with_stdout("Audio[{a, b}]").unwrap();
    assert_eq!(r.result, "Audio[{a, b}]");
    assert!(r.sound.is_none());
  }

  #[test]
  fn test_comment_then_expression() {
    // Comment followed by expression should evaluate the expression
    clear_state();
    assert_eq!(interpret("(* comment *)\nSin[123]").unwrap(), "Sin[123]");
  }

  #[test]
  fn test_inline_comment() {
    // Inline comment should not affect the result
    clear_state();
    assert_eq!(interpret("5 + (* inline *) 3").unwrap(), "8");
  }

  #[test]
  fn test_comment_after_condition_operator() {
    // A comment after /; should not cause an infinite loop
    clear_state();
    assert_eq!(interpret("x /; (* foo *) True").unwrap(), "x /; True");
  }

  #[test]
  fn test_modifier_circumflex_as_power() {
    // Regression: the modifier-letter circumflex `ˆ` (U+02C6, emitted by the
    // macOS `^` dead key) must act as the Power operator, identical to `^`.
    clear_state();
    assert_eq!(interpret("2ˆ10").unwrap(), interpret("2^10").unwrap());
    assert_eq!(interpret("2ˆ10").unwrap(), "1024");
    clear_state();
    assert_eq!(interpret("xˆ2 /. x->3").unwrap(), "9");
    clear_state();
    assert_eq!(
      interpret("r=(1.+2. I)ˆI; {r, Abs[r], Im[r]}").unwrap(),
      "{0.2291401859804338 + 0.23817011512167555*I, \
       0.3304999675767306, 0.23817011512167555}"
    );
    // The circumflex must stay literal inside string content.
    clear_state();
    assert_eq!(interpret("\"aˆb\"").unwrap(), "aˆb");
  }

  #[test]
  fn test_set_delayed_compound_expression_rhs_keeps_parens_in_input_form() {
    // Regression: printing `lhs := (a; b; c)` back to InputForm must keep
    // the parentheses around the `;`-sequence body. CompoundExpression has
    // the lowest precedence of any operator, so dropping them would
    // re-parse as `(lhs := a); b; c` — silently losing every statement
    // after the first. Same for `=`, `^:=`, and `^=`.
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[f[x_] := (a = x; a + 1)], InputForm]").unwrap(),
      "Hold[f[x_] := (a = x; a + 1)]"
    );
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[f[x_] = (a = x; a + 1)], InputForm]").unwrap(),
      "Hold[f[x_] = (a = x; a + 1)]"
    );
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[f[x_] ^:= (a = x; a + 1)], InputForm]").unwrap(),
      "Hold[f[x_] ^:= (a = x; a + 1)]"
    );
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[f[x_] ^= (a = x; a + 1)], InputForm]").unwrap(),
      "Hold[f[x_] ^= (a = x; a + 1)]"
    );
  }

  #[test]
  fn test_negative_product_exponent_keeps_parens_in_input_form() {
    // Regression: `Power[base, -(k*rest)]` printed via a division (moving
    // the negative-exponent factor to the denominator) must parenthesize
    // the positive exponent it reconstructs. `denominator_form` strips a
    // `UnaryOp::Minus` exponent down to its `BinaryOp::Times` operand, and
    // the exponent-parenthesization check only recognized a `Times`
    // spelled as `Expr::FunctionCall` — a `BinaryOp::Times` exponent (the
    // shape juxtaposed factors like `-k ((-1+x))^(2)` parse to, e.g. from
    // a Wolfram Demonstrations notebook's reconstructed box source)
    // printed without parens, so `E^(k*(-1+x)^2)` came back as
    // `E^k*(-1+x)^2`: precedence silently pulls `(-1+x)^2` out of the
    // exponent, changing the value.
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[(x-1)(E)^(-k((-1+x))^(2))], InputForm]")
        .unwrap(),
      "Hold[(x - 1)/E^(k*(-1 + x)^2)]"
    );
  }

  #[test]
  fn test_definition_of_compound_expression_body_keeps_parens() {
    // Same regression, surfaced through Definition[] (which formats
    // DownValues by hand rather than through expr_to_input_form): a
    // Demonstrations-style multi-statement delayed body must print with
    // its grouping parentheses so Definition[f]'s own text remains valid
    // input.
    clear_state();
    interpret("f[x_] := (a = x; b = a + 1; b)").unwrap();
    assert_eq!(
      interpret("Definition[f]").unwrap(),
      "f[x_] := (a = x; b = a + 1; b)"
    );
  }

  #[test]
  fn test_definition_of_compound_expression_body_round_trips() {
    // The real-world failure mode: re-parsing a printed Definition must
    // reproduce the exact same function, not one that only runs its first
    // statement. This is the mechanism Woxi Studio's Manipulate rendering
    // relies on: a Demonstration's body is parsed to an AST and printed
    // back to source before evaluation, so any statement dropped here
    // silently breaks the Manipulate at render time.
    clear_state();
    interpret("f[x_] := (a = x; b = a + 1; b)").unwrap();
    let def_text = interpret("ToString[Definition[f], InputForm]").unwrap();
    clear_state();
    interpret(&def_text).unwrap();
    assert_eq!(interpret("f[5]").unwrap(), "6");
  }

  #[test]
  fn test_while_with_parenthesized_compound_body_survives_reprint() {
    // The exact shape that broke a real Wolfram Demonstration in Woxi
    // Studio: a recursive downvalue whose base case is set from inside a
    // `While` loop, with the whole delayed body parenthesized as a
    // `;`-sequence. Printing the parsed body back to source (as the
    // Manipulate renderer does) and re-running it must still terminate
    // with the right answer instead of raising
    // "While: test must evaluate to True or False" from a statement that
    // silently escaped the delayed definition.
    clear_state();
    interpret("step[n_] := step[n - 1] + 1;").unwrap();
    interpret(
      "run[start_] := (step[0] = start; \
         k = 1; \
         While[k <= 3, k++]; \
         step[3]);",
    )
    .unwrap();
    let printed = interpret("ToString[Definition[run], InputForm]").unwrap();
    assert!(
      printed.starts_with("run[start_] := ("),
      "lost the grouping parens: {printed}"
    );
    // Re-define `run` from nothing but its own printed definition (`step`'s
    // definition is untouched) and confirm it still runs as one delayed
    // multi-statement body instead of leaking its later statements out as
    // immediate top-level code.
    interpret(&printed).unwrap();
    assert_eq!(interpret("run[10]").unwrap(), "13");
  }

  #[test]
  fn test_replaceall_span_followed_by_set_is_one_assignment() {
    // From a Wolfram Demonstration ("Flash Distillation of a Benzene,
    // Toluene, p-Xylene Mixture") whose cell has a `;;` typo right after a
    // `/.`: `Tdew = Ta /. FindRoot[...];;\nK1 = ...`. `;;` binds tighter
    // than `/.`, which binds tighter than `=`, so wolframscript reads it as
    // `Set[ReplaceAll[Ta, Span[..., K1]], ...]` — one statement, not two.
    // It used to fail to parse at all: the operator loop has already ended
    // when the `/.` suffix is read, leaving nothing to take the `=`.
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[a = 1; Ta /. z1 ;; K1 = 1], InputForm]")
        .unwrap(),
      "Hold[a = 1; Ta /. z1 ;; K1 = 1]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[Ta /. z1 ;; K1 = 1]]]").unwrap(),
      "Hold[Set[ReplaceAll[Ta, Span[z1, K1]], 1]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[Ta /. x := 1]]]").unwrap(),
      "Hold[SetDelayed[ReplaceAll[Ta, x], 1]]"
    );
  }

  #[test]
  fn test_replaceall_span_followed_by_set_evaluates_as_protected_write() {
    // Evaluated, the assignment to a `ReplaceAll[...]` left-hand side fails
    // with `Set::write` and returns its right-hand side, so `y` becomes 42
    // and `z` is never assigned.
    clear_state();
    assert_eq!(
      interpret("(x = 1; y = {1, 2, 3} /. w ;; z = 42; {x, y, z})").unwrap(),
      "{1, 42, z}"
    );
    assert_eq!(interpret("z").unwrap(), "z");
  }

  #[test]
  fn test_suffixes_after_chained_assignments_bind_to_innermost_rhs() {
    // `/.`, `//` and a trailing `=` all bind tighter than `=`, so they
    // belong to the innermost right-hand side of an assignment chain.
    clear_state();
    assert_eq!(
      interpret("ToString[FullForm[Hold[x = y = a /. b]]]").unwrap(),
      "Hold[Set[x, Set[y, ReplaceAll[a, b]]]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[x = y = a // f]]]").unwrap(),
      "Hold[Set[x, Set[y, f[a]]]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[x = y = a /. b = 1]]]").unwrap(),
      "Hold[Set[x, Set[y, Set[ReplaceAll[a, b], 1]]]]"
    );
    // A parenthesized assignment is an ordinary operand: the suffix
    // applies to all of it.
    assert_eq!(
      interpret("ToString[FullForm[Hold[(a = 1) /. b]]]").unwrap(),
      "Hold[ReplaceAll[Set[a, 1], b]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[(r = m) // f]]]").unwrap(),
      "Hold[f[Set[r, m]]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[(f = 1) &]]]").unwrap(),
      "Hold[Function[Set[f, 1]]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[Hold[(x = a) /. b = 1]]]").unwrap(),
      "Hold[Set[ReplaceAll[Set[x, a], b], 1]]"
    );
  }

  #[test]
  fn test_set_on_a_raw_object_returns_the_rhs() {
    clear_state();
    assert_eq!(interpret("Set[1, 2]").unwrap(), "2");
    assert_eq!(interpret("ReplaceAll[a, b] = 3").unwrap(), "3");
  }

  #[test]
  fn test_replaceall_span_rule_side_prints_as_operator() {
    // The ordinary case a `/.` RHS Span is meant for: it reads as
    // `ReplaceAll[Ta, Span[z1, K1]]` and prints with `;;` in InputForm.
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[Ta /. z1 ;; K1], InputForm]").unwrap(),
      "Hold[Ta /. z1 ;; K1]"
    );
    // A `;;` with nothing after it defaults the right operand to `All`.
    assert_eq!(
      interpret("ToString[Hold[Ta /. z1 ;;], InputForm]").unwrap(),
      "Hold[Ta /. z1 ;; All]"
    );
    // Operands binding looser than `/.` keep their parentheses.
    assert_eq!(
      interpret("ToString[Hold[(a = 1) /. b /. (c /. d)], InputForm]").unwrap(),
      "Hold[(a = 1) /. b /. (c /. d)]"
    );
  }

  #[test]
  fn test_part_span_range_is_unaffected_by_condition_expr_guard() {
    // The main `Expression` operator chain's own `;;` (used by `[[...]]`
    // ranges, unrelated to `ConditionExpr`) must keep working exactly as
    // before.
    clear_state();
    assert_eq!(
      interpret("{10, 20, 30, 40, 50}[[2 ;; 4]]").unwrap(),
      "{20, 30, 40}"
    );
  }

  #[test]
  fn test_protect_takes_strings_and_lists_of_symbols() {
    // `Protect`/`Unprotect` address a symbol, a string naming one, a string
    // name pattern, or a list of any of those. Only the bare symbol worked,
    // so `Unprotect["Style"]` silently left the symbol Protected (#603).
    clear_state();
    assert_eq!(
      interpret("Unprotect[{Style, MetaInformation}]").unwrap(),
      "{Style, MetaInformation}"
    );
    assert_eq!(
      interpret("Style = 5; MetaInformation = 6; Style").unwrap(),
      "5"
    );

    clear_state();
    assert_eq!(interpret("Unprotect[\"Style\"]").unwrap(), "{Style}");
    assert_eq!(interpret("Style = 5; Style").unwrap(), "5");

    // A pattern selects every matching name, and `Protect` puts it back.
    clear_state();
    interpret("aa = 1; ab = 2; ba = 3").unwrap();
    assert_eq!(interpret("Protect[\"Global`a*\"]").unwrap(), "{aa, ab}");
    assert_eq!(interpret("Unprotect[\"Global`a*\"]").unwrap(), "{aa, ab}");
    clear_state();
    assert_eq!(interpret("Attributes[CellFrame]").unwrap(), "{Protected}");
    assert_eq!(
      interpret("Unprotect[\"System`CellFra*\"]; Attributes[CellFrame]")
        .unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("Protect[\"System`CellFra*\"]; Attributes[CellFrame]").unwrap(),
      "{Protected}"
    );
    // A pattern that matches nothing changes nothing.
    assert_eq!(interpret("Unprotect[\"NoSuchSymbol*\"]").unwrap(), "{}");
    clear_state();
  }

  #[test]
  fn test_while_stops_on_a_non_boolean_test() {
    // `While` runs its body only while the test is literally `True`; every
    // other result ends the loop quietly. Raising an error instead aborted
    // the whole `Get` of `wljs-snippets/src/Library.wl` (issue #603).
    clear_state();
    assert_eq!(interpret("i = 0; While[i, i = i + 1]; i").unwrap(), "0");
    assert_eq!(interpret("Clear[q]; While[q, 1]; done").unwrap(), "done");
    assert_eq!(interpret("k = 0; While[5, k = 1]; k").unwrap(), "0");
    assert_eq!(interpret("j = 0; While[\"yes\", j = 1]; j").unwrap(), "0");
  }

  #[test]
  fn test_file_name_join_collapses_separators_inside_components() {
    // A component may carry its own separators; the join must not leave a
    // run of them behind, or `StringTake[…, -3]` on the result diverges.
    // The separator is the host's unless one is named, so every case below
    // names `"Unix"` — otherwise the expectations only hold off Windows.
    clear_state();
    let unix = |components: &str| {
      interpret(&format!(
        "FileNameJoin[{components}, OperatingSystem -> \"Unix\"]"
      ))
      .unwrap()
    };
    assert_eq!(unix("{\"/a\", \"b/\", \"c.wlx\"}"), "/a/b/c.wlx");
    assert_eq!(unix("{\"a//b\", \"c\"}"), "a/b/c");
    assert_eq!(unix("{\"/a\", \"/b\"}"), "/a/b");
    assert_eq!(unix("{\"//a\", \"b\"}"), "/a/b");
    assert_eq!(unix("{\"/\"}"), "/");
    assert_eq!(unix("{\"/\", \"a\"}"), "/a");
    assert_eq!(unix("{\"/a/b/\"}"), "/a/b");
    assert_eq!(unix("{}"), "");
    assert_eq!(
      interpret(
        "FileNameJoin[{\"a/\", \"b\"}, OperatingSystem -> \"Windows\"]"
      )
      .unwrap(),
      "a\\b"
    );
    // A non-string component leaves the call unevaluated.
    assert_eq!(
      interpret("FileNameJoin[{\"/a\", 5}]").unwrap(),
      "FileNameJoin[{/a, 5}]"
    );
  }

  #[test]
  fn test_comment_after_condition_in_set_delayed() {
    // SetDelayed with Condition and inline comment should work
    clear_state();
    assert_eq!(
      interpret("f[x_] := x^2 /; (* positive *) True; f[3]").unwrap(),
      "9"
    );
  }

  #[test]
  fn test_condition_in_module_as_guard() {
    // Condition inside Module should act as a guard for the function definition.
    // If test is True, return the value. If not, the overload doesn't match.
    clear_state();
    interpret("Foo[u_,x_Symbol] := Module[{}, 3 /; u == 1]").unwrap();
    // x != 1, so Foo[x, x] should remain unevaluated
    assert_eq!(interpret("Foo[x, x]").unwrap(), "Foo[x, x]");
    // 1 == 1 is True, so Foo[1, x] should return 3
    assert_eq!(interpret("Foo[1, x]").unwrap(), "3");
  }

  #[test]
  fn test_condition_in_block_as_guard() {
    // Same behavior with Block instead of Module
    clear_state();
    interpret("Bar[n_] := Block[{}, n^2 /; n > 0]").unwrap();
    assert_eq!(interpret("Bar[3]").unwrap(), "9");
    assert_eq!(interpret("Bar[-1]").unwrap(), "Bar[-1]");
  }

  #[test]
  fn test_evaluate_escapes_hold_in_block_var_spec() {
    // `Evaluate[…]` escapes any surrounding Hold attribute, including the
    // held local-variable-specification argument of Block/Module/With.
    // `Block[Evaluate[{f, g}], …]` — a Wolfram Demonstrations idiom for
    // localizing whichever built-in a control variable currently holds —
    // must see the already-substituted list `{Sin, ArcSin}`, not the
    // literal, un-evaluated `Evaluate[{f, g}]` expression.
    clear_state();
    interpret("f = Sin; g = ArcSin;").unwrap();
    // Localizing Sin/ArcSin themselves strips their evaluation rules, so
    // the application inside stays literal — this is what lets a
    // Demonstration's caption show the un-simplified function call. The
    // coefficients keep `g[…]`'s argument from directly nesting inside
    // `f[…]`, which is the shape this idiom is actually used for.
    assert_eq!(
      interpret("Block[Evaluate[{f, g}], HoldForm @@ {f[3 g[2 x]]}]").unwrap(),
      "HoldForm[Sin[3*ArcSin[2*x]]]"
    );
    // Outside the Block, Sin/ArcSin evaluate normally again (no special
    // rule fires here, so the application just stays put either way — the
    // point is that no error or stray substitution leaks out of the Block).
    assert_eq!(
      interpret("Sin[3 ArcSin[2 x]]").unwrap(),
      "Sin[3*ArcSin[2*x]]"
    );
  }

  #[test]
  fn test_evaluate_escapes_hold_in_module_and_with_var_spec() {
    // Same Evaluate-escapes-Hold rule for Module and With: the spec list
    // is computed from other bindings before Module/With's own local-var
    // parsing runs, rather than being handed the literal `Evaluate[…]`
    // wrapper and rejected as "not a List".
    clear_state();
    // A variable holding the *name* of the symbol to localize (a bare
    // symbol spec, which only Module and Block allow).
    interpret("localName = counter;").unwrap();
    assert_eq!(
      interpret("Module[Evaluate[{localName}], counter = 10; counter]")
        .unwrap(),
      "10"
    );
    clear_state();
    // Same for `With`, seen through its validation: a variable holding a
    // `symbol -> value` *rule* is not a binding (`With` wants `pivot = 9`;
    // see `a_rule_is_not_a_local_assignment`), and the rejection quotes the
    // resolved specification `{pivot -> 9}` rather than the literal
    // `Evaluate[{binding}]` — which is exactly what shows that the
    // `Evaluate` was released before the local-var parsing ran.
    interpret("binding = pivot -> 9;").unwrap();
    assert_eq!(
      interpret("With[Evaluate[{binding}], pivot + 1]").unwrap(),
      "With[{pivot -> 9}, pivot + 1]"
    );
  }

  #[test]
  fn test_condition_in_module_with_expression() {
    // Condition guard with non-trivial expression in Module
    clear_state();
    interpret("Sqr[n_] := Module[{}, n^2 /; n > 0]").unwrap();
    assert_eq!(interpret("Sqr[3]").unwrap(), "9");
    assert_eq!(interpret("Sqr[-1]").unwrap(), "Sqr[-1]");
  }

  #[test]
  fn test_replace_repeated_with_conditional_rule_stored_in_variable() {
    // Bubble-sort-style rule with a Condition guard, stored in an OwnValue
    // and applied via //.. Regression for two bugs:
    //   1. Set was stringifying RuleDelayed, dropping the parens around
    //      `(p /; c)` and re-parsing as `Condition[p, RuleDelayed[c, body]]`.
    //   2. Pattern matching with `/;` didn't backtrack through sequence
    //      splits, so the first split `b=1, c=2` failed the condition and
    //      the rule never fired even though `b=2, c=1` satisfies `b > c`.
    clear_state();
    interpret("sort = ({a___, b_, c_, d___} /; b > c) :> {a, c, b, d}")
      .unwrap();
    assert_eq!(interpret("{1, 2, 1} //. sort").unwrap(), "{1, 1, 2}");
    assert_eq!(
      interpret("{3, 1, 2, 5, 4} //. sort").unwrap(),
      "{1, 2, 3, 4, 5}"
    );
  }

  #[test]
  fn test_replace_all_descends_into_rule_and_association() {
    // Regression: a blank pattern (x_Real, x_Integer, ...) must descend into
    // the pattern/replacement of a Rule subexpression and into Association
    // keys/values, matching wolframscript. Previously the AST pattern path
    // handled only List/FunctionCall/BinaryOp and fell through to a
    // string-based fallback that never reached inside a Rule.
    clear_state();
    // Into a bare Rule's replacement.
    assert_eq!(
      interpret("({0} -> {1.5, 2.5}) /. x_Real :> Round[x]").unwrap(),
      "{0} -> {2, 2}",
    );
    // Into a Rule nested in a list.
    assert_eq!(interpret("{a -> 1.5} /. x_Real :> 9").unwrap(), "{a -> 9}");
    assert_eq!(interpret("(a -> 5) /. x_Integer :> 9").unwrap(), "a -> 9");
    // Into an Association value.
    assert_eq!(
      interpret("<|k -> 1.5|> /. x_Real :> 9").unwrap(),
      "<|k -> 9|>",
    );
    // A symbol blank descends into the Rule parts (a, b) AND its `Rule` head,
    // matching wolframscript — rather than the buggy string fallback binding
    // the whole `a -> b` as a Symbol. See test_replace_all_rewrites_head_symbol.
    assert_eq!(
      interpret("(a -> b) /. x_Symbol :> foo[x]").unwrap(),
      "foo[Rule][foo[a], foo[b]]",
    );
  }

  #[test]
  fn test_replace_all_accepts_association_as_rules() {
    // Regression: an Association used directly as the rules argument of
    // ReplaceAll / ReplaceRepeated / Replace must behave as if it were the
    // list of its key -> value pairs, matching wolframscript. Woxi used to
    // reject it with ReplaceAll::reps ("neither a list of replacement rules
    // nor a valid dispatch table").
    clear_state();
    assert_eq!(
      interpret(r#"{"a", "b", "c"} /. <|"a" -> 1, "b" -> 2|>"#).unwrap(),
      "{1, 2, c}",
    );
    assert_eq!(
      interpret("{a, a, b} /. AssociationThread[{a, b}, {1, 2}]").unwrap(),
      "{1, 1, 2}",
    );
    // ReplaceRepeated delegates to the same rule-shape validation.
    assert_eq!(interpret("a //. <|a -> b, b -> c|>").unwrap(), "c",);
    // Replace (top-level only) accepts an Association too.
    assert_eq!(
      interpret(r#"Replace["a", <|"a" -> 1, "b" -> 2|>]"#).unwrap(),
      "1",
    );
    // An empty Association still counts as a valid (no-op) rule set rather
    // than triggering the reps error.
    assert_eq!(interpret("{a, b} /. <||>").unwrap(), "{a, b}");
  }

  // A literal left side replaces only what structurally equals it: negative
  // numbers are atomic, so their digits are not a match (the textual fallback
  // turned `-3 /. 3 -> 2` into `-2`).
  #[test]
  fn test_replace_all_literal_does_not_match_inside_negative_numbers() {
    assert_eq!(interpret("-3 /. 3 -> 2").unwrap(), "-3");
    assert_eq!(
      interpret("{4, -5, -5, -3} /. 3 -> 2").unwrap(),
      "{4, -5, -5, -3}"
    );
    assert_eq!(interpret("{-3, 3} /. 3 -> 2").unwrap(), "{-3, 2}");
    assert_eq!(interpret("-3.5 /. 3.5 -> 7").unwrap(), "-3.5");
    assert_eq!(interpret("-1/2 /. 1/2 -> 7").unwrap(), "-1/2");
    assert_eq!(interpret("Hold[-3] /. 3 -> 2").unwrap(), "Hold[-3]");
  }

  // `Derivative[1][y]` matches inside its application `y'[t]`, whichever way
  // it is stored.
  #[test]
  fn test_replace_all_literal_derivative_inside_its_application() {
    assert_eq!(interpret("y'[2] /. Derivative[1][y] -> f").unwrap(), "f[2]");
    assert_eq!(
      interpret("y''[t] + y'[t] /. Derivative[1][y] -> g").unwrap(),
      "g[t] + Derivative[2][y][t]"
    );
    assert_eq!(
      interpret("y'[2] /. Derivative[1][y] -> (#^2 &)").unwrap(),
      "4"
    );
  }

  #[test]
  fn test_replace_all_rewrites_head_symbol() {
    // ReplaceAll treats a compound's head as an ordinary subexpression, so a
    // symbol-blank rule rewrites the head too, producing `f[h][...]` (a
    // CurriedCall) exactly like wolframscript. Regression for woxi previously
    // leaving heads untouched under `x_Symbol :> ...`.
    clear_state();
    assert_eq!(
      interpret("h[a, b] /. x_Symbol :> f[x]").unwrap(),
      "f[h][f[a], f[b]]",
    );
    // List / Rule heads are subexpressions too.
    assert_eq!(
      interpret("{a, b} /. x_Symbol :> f[x]").unwrap(),
      "f[List][f[a], f[b]]",
    );
    assert_eq!(
      interpret("(a -> b) /. x_Symbol :> f[x]").unwrap(),
      "f[Rule][f[a], f[b]]",
    );
    // Non-symbol heads (integers) are left alone; the head still rewrites.
    assert_eq!(
      interpret("h[1, 2] /. x_Symbol :> f[x]").unwrap(),
      "f[h][1, 2]"
    );
    // Curried calls rewrite every layer's head. Previously `h[a][b]` matched
    // `x_Symbol` at the top level because get_expr_head returned "Symbol".
    assert_eq!(
      interpret("h[a][b] /. x_Symbol :> f[x]").unwrap(),
      "f[h][f[a]][f[b]]",
    );
    assert_eq!(interpret("h[a][b] /. x_h :> 99").unwrap(), "99[b]");
    // The multi-rule path (list of rules) behaves identically.
    assert_eq!(
      interpret("h[a, b] /. {x_Symbol :> f[x]}").unwrap(),
      "f[h][f[a], f[b]]",
    );
    // A literal head rule still rewrites only the matching head.
    assert_eq!(interpret("x[a] /. x -> 3").unwrap(), "3[a]");
  }

  #[test]
  fn test_curried_call_over_infix_operator_head_keeps_parens() {
    // A CurriedCall's head (`(head)[args]`) that is itself an infix
    // operator expression must print with parens, or the reconstructed
    // text re-parses with `[args]` attached to the wrong operand.
    // Regression: a Wolfram Demonstration's Manipulate body used
    // `(r /. sol[[1, 1]])["Domain"]`; Woxi Studio reconstructs a
    // Manipulate body's InputForm text from the held (unevaluated) AST to
    // re-evaluate it with slider bindings, and previously printed this as
    // `r /. sol[[1, 1]]["Domain"]`, which reparses as `r /. (sol[[1,
    // 1]]["Domain"])` instead — a different computation entirely.
    // `:>` holds its RHS unevaluated, so printing the constructed Rule
    // exercises the same InputForm printer without needing a widget.
    clear_state();
    assert_eq!(
      interpret("x :> (a /. b -> c)[d]").unwrap(),
      "x :> (a /. b -> c)[d]",
    );
    assert_eq!(
      interpret("x :> (a //. b -> c)[d]").unwrap(),
      "x :> (a //. b -> c)[d]",
    );
    assert_eq!(interpret("x :> (a /@ b)[d]").unwrap(), "x :> (a /@ b)[d]",);
    assert_eq!(interpret("x :> (a @@ b)[d]").unwrap(), "x :> (a @@ b)[d]",);
    assert_eq!(interpret("x :> (a @@@ b)[d]").unwrap(), "x :> (a @@@ b)[d]",);
    assert_eq!(interpret("x :> (a; b)[d]").unwrap(), "x :> (a; b)[d]",);
  }

  #[test]
  fn test_input_form_boxes_holdform_as_tagbox_not_literal_text() {
    // `HoldForm[expr]` draws exactly as `expr` does — real Wolfram's
    // `MakeBoxes[HoldForm[expr], _]` is `TagBox[MakeBoxes[expr, _],
    // HoldForm]`. `ToString[…, InputForm]` embeds a `TraditionalForm[…]`
    // sub-expression as a `\!\(\*…\)` box escape (see the comment on
    // `expr_to_input_form`'s `TraditionalForm` arm), and that escape's
    // boxes used to box a nested `HoldForm[f[t]]` as the literal text
    // `RowBox[{"HoldForm[", RowBox[{"f[", "t", "]"}], "]"}]` — the word
    // "HoldForm[" baked in as a string token — instead of a `TagBox`.
    // Regression: a Wolfram Demonstration's Manipulate body used
    // `PlotLabel -> Style[Framed[Row[{TraditionalForm[HoldForm[f[t]]],
    // …}]], …]`; Woxi Studio reconstructs a Manipulate body's InputForm
    // text from the held AST to re-evaluate it every frame, and reading
    // that literal text back left no function call for the traditional
    // typesetter to parenthesize, so the plot label showed `f[t]` instead
    // of `f(t)`. The escape carries TraditionalForm boxes, not
    // StandardForm ones: `f(t)`, with round brackets.
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[TraditionalForm[HoldForm[f[t]]]], InputForm]")
        .unwrap(),
      "Hold[\\!\\(\\*FormBox[TagBox[RowBox[{\"f\", \"(\", \"t\", \")\"}], HoldForm], TraditionalForm]\\)]",
    );
    // A multi-argument head round-trips the same way.
    assert_eq!(
      interpret(
        "ToString[Hold[TraditionalForm[HoldForm[g[x, y]]]], InputForm]"
      )
      .unwrap(),
      "Hold[\\!\\(\\*FormBox[TagBox[RowBox[{\"g\", \"(\", RowBox[{\"x\", \",\", \"y\"}], \")\"}], HoldForm], TraditionalForm]\\)]",
    );
  }

  #[test]
  fn test_input_form_traditional_form_escape_uses_traditional_boxes() {
    // A `TraditionalForm[…]` inside InputForm text used to be boxed with the
    // StandardForm typesetter (`Sin[`, `Pi`); it takes the same
    // TraditionalForm boxes as `ToString[…, TraditionalForm]`.
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[TraditionalForm[Sin[x] + Pi]], InputForm]")
        .unwrap(),
      "Hold[\\!\\(\\*FormBox[RowBox[{RowBox[{\"sin\", \"(\", \"x\", \")\"}], \"+\", \"π\"}], TraditionalForm]\\)]",
    );
    assert_eq!(
      interpret("ToString[Hold[TraditionalForm[g[x, y, z]]], InputForm]")
        .unwrap(),
      "Hold[\\!\\(\\*FormBox[RowBox[{\"g\", \"(\", RowBox[{\"x\", \",\", \"y\", \",\", \"z\"}], \")\"}], TraditionalForm]\\)]",
    );
  }

  #[test]
  fn test_to_string_of_held_form_wrapper_typesets_held_content() {
    // HoldForm prints as its bare content in OutputForm, so a held
    // TraditionalForm is typeset like the unheld one, and what it holds
    // stays unevaluated: the Limit is a `lim`, not its value.
    clear_state();
    assert_eq!(
      interpret(
        "ToString[HoldForm[TraditionalForm[Limit[(x - 1)/(x^2 - 1), x -> 1]]]]"
      )
      .unwrap(),
      "DisplayForm[FormBox[RowBox[{UnderscriptBox[lim, RowBox[{x, →, 1}]],  , FractionBox[RowBox[{x, -, 1}], RowBox[{SuperscriptBox[x, 2], -, 1}]]}], TraditionalForm]]",
    );
    assert_eq!(
      interpret("ToString[HoldForm[StandardForm[1 + 1]]]").unwrap(),
      "DisplayForm[RowBox[{1, +, 1}]]",
    );
    assert_eq!(
      interpret("ToString[HoldForm[TeXForm[1 + 1]]]").unwrap(),
      "1+1",
    );
    // Any other held expression still prints as its content.
    assert_eq!(interpret("ToString[HoldForm[1 + 1]]").unwrap(), "1 + 1");
  }

  #[test]
  fn test_traditional_form_groups_comma_sequences_in_own_row() {
    // WL nests a comma-separated sequence — call arguments, list elements,
    // subscript indices — in a RowBox of its own instead of laying it out
    // flat in the surrounding row.
    clear_state();
    assert_eq!(
      interpret("ToString[Int[Cos[x]/x^2, x], TraditionalForm]").unwrap(),
      "DisplayForm[FormBox[RowBox[{Int, (, RowBox[{FractionBox[RowBox[{cos, (, x, )}], SuperscriptBox[x, 2]], ,, x}], )}], TraditionalForm]]",
    );
    assert_eq!(
      interpret("ToString[{a, b, c}, TraditionalForm]").unwrap(),
      "DisplayForm[FormBox[RowBox[{{, RowBox[{a, ,, b, ,, c}], }}], TraditionalForm]]",
    );
    assert_eq!(
      interpret("ToString[g[], TraditionalForm]").unwrap(),
      "DisplayForm[FormBox[RowBox[{g, (, )}], TraditionalForm]]",
    );
    assert_eq!(
      interpret("ToString[Subscript[a, i, j], TraditionalForm]").unwrap(),
      "DisplayForm[FormBox[SubscriptBox[a, RowBox[{i, ,, j}]], TraditionalForm]]",
    );
    // `ToString[TraditionalForm[…]]` takes the same TraditionalForm boxes.
    assert_eq!(
      interpret("ToString[TraditionalForm[Sin[x]/2]]").unwrap(),
      "DisplayForm[FormBox[FractionBox[RowBox[{sin, (, x, )}], 2], TraditionalForm]]",
    );
  }

  #[test]
  fn test_replace_all_head_prefilter_keeps_every_match() {
    // ReplaceAll skips a rule list outright at nodes whose head no rule
    // names. The shapes it must still reach:
    clear_state();
    // A call whose head one rule out of many does name.
    assert_eq!(
      interpret("g[1, 2] /. {f[a_, b_] :> \"f\", g[a_, b_] :> \"g\"}").unwrap(),
      "g",
    );
    // Nested deep inside arguments no rule can match at their own level.
    assert_eq!(
      interpret("h[{1, {2, g[3, 4]}}, 5] /. {g[a_, b_] :> a + b}").unwrap(),
      "h[{1, {2, 7}}, 5]",
    );
    // A head the rules never name is left alone, arguments included.
    assert_eq!(
      interpret("zz[1, 2] /. {f[a_, b_] :> \"f\", g[a_, b_] :> \"g\"}")
        .unwrap(),
      "zz[1, 2]",
    );
    // `{…}`, `a -> b` and `a + b` stand in for `List[…]`, `Rule[…]` and
    // `Plus[…]` calls, so a rule naming those heads still reaches them.
    assert_eq!(interpret("{1, 2} /. List[a_, b_] :> a + b").unwrap(), "3");
    assert_eq!(interpret("(a -> b) /. Rule[p_, q_] :> q").unwrap(), "b");
    assert_eq!(
      interpret("1 + c /. Plus[a_, b_] :> \"hit\"").unwrap(),
      "hit"
    );
    // An optional argument lets a pattern match an expression that is no
    // call at all — `a` matches `Plus[x_, y_.]` as `Plus[a, 0]` — so such a
    // pattern's head rules nothing out.
    assert_eq!(interpret("a /. Plus[x_, y_.] :> \"hit\"").unwrap(), "hit");
    assert_eq!(interpret("5 /. Plus[x_, y_.] :> \"hit\"").unwrap(), "hit");
    // Rules that are not head-anchored at all keep matching everywhere.
    assert_eq!(
      interpret("h[1, {2}] /. x_Integer :> x + 10").unwrap(),
      "h[11, {12}]",
    );
    assert_eq!(
      interpret("h[a, b] /. {x_Symbol :> f[x]}").unwrap(),
      "f[h][f[a], f[b]]",
    );
  }

  #[test]
  fn test_table_localizes_its_iterator_like_block() {
    // Table gives its iterator a value for the duration of one iteration
    // (Block-style dynamic scoping); it does not textually replace the symbol
    // throughout the body. The two agree wherever the body is evaluated to
    // the end, and part ways in every held position — which is where a
    // `Table[lhs :> rhs, …]` rule list keeps the loop counter symbolic.
    clear_state();
    assert_eq!(
      interpret("Table[Hold[i^2], {i, 2}]").unwrap(),
      "{Hold[i^2], Hold[i^2]}"
    );
    assert_eq!(
      interpret("Table[tile[i, 0] :> i^2, {i, 2}]").unwrap(),
      "{tile[1, 0] :> i^2, tile[2, 0] :> i^2}"
    );
    // The immediate rule is the one that captures the value.
    assert_eq!(
      interpret("Table[tile[i, 0] -> i^2, {i, 2}]").unwrap(),
      "{tile[1, 0] -> 1, tile[2, 0] -> 4}"
    );
    assert_eq!(
      interpret("Table[Function[x, i + x], {i, 2}]").unwrap(),
      "{Function[x, i + x], Function[x, i + x]}"
    );
    assert_eq!(
      interpret("Table[HoldForm[i], {i, 2}]").unwrap(),
      "{HoldForm[i], HoldForm[i]}"
    );
    // A held position stays symbolic whatever the iterator ranges over:
    // a list of values, a min/max/step range, or a nested iterator.
    assert_eq!(
      interpret("Table[Hold[i], {i, {a, b}}]").unwrap(),
      "{Hold[i], Hold[i]}"
    );
    assert_eq!(
      interpret("Table[Hold[i], {i, 1, 5, 2}]").unwrap(),
      "{Hold[i], Hold[i], Hold[i]}"
    );
    assert_eq!(
      interpret("Table[Table[Hold[i + j], {j, 2}], {i, 2}]").unwrap(),
      "{{Hold[i + j], Hold[i + j]}, {Hold[i + j], Hold[i + j]}}"
    );
    // An inner binder still wins: With substitutes its own local, so the
    // iterator's value reaches the held expression through `k`.
    assert_eq!(
      interpret("Table[With[{k = i}, Hold[k]], {i, 2}]").unwrap(),
      "{Hold[1], Hold[2]}"
    );
    // Evaluated positions are unaffected — the ordinary use of Table.
    assert_eq!(interpret("Table[i^2, {i, 4}]").unwrap(), "{1, 4, 9, 16}");
    assert_eq!(
      interpret("Table[i + j, {i, 2}, {j, 2}]").unwrap(),
      "{{2, 3}, {3, 4}}"
    );
    // The iterator is local: an outer value survives the loop, and an
    // unbound symbol stays unbound.
    clear_state();
    interpret("i = 42;").unwrap();
    assert_eq!(interpret("Table[i, {i, 2}]").unwrap(), "{1, 2}");
    assert_eq!(interpret("i").unwrap(), "42");
    clear_state();
    assert_eq!(interpret("Table[i, {i, 2}]").unwrap(), "{1, 2}");
    assert_eq!(interpret("i").unwrap(), "i");
  }

  #[test]
  fn test_table_nested_iterator_bound_through_part() {
    // Regression: a later iterator's bound can depend on an earlier
    // iterator's variable through any syntactic wrapper, not just a bare
    // identifier (`Table[{i, j}, {i, 1, 3}, {j, 1, i}]` already worked).
    // `nl[[dn1]]` is a `Part` node, and the validity check that decides
    // whether a bound "resolves" (used to reject the whole Table with
    // `Table::iterb` and leave it unevaluated) failed to look inside `Part`,
    // `f@x`, `f/@list`, etc., so it saw only the untouched symbol `dn1` and
    // declared the bound unresolved — even though `dn1` is perfectly well
    // bound by the time that iterator runs. Found via a real Wolfram
    // Demonstration whose Manipulate draws `Table[Point[...], {dn1, ...},
    // {dn2, ...}, {x, 0, nl[[dn1]] - 1}, {y, 0, ml[[dn2]] - 1}]`.
    clear_state();
    interpret("nl = {2, 1, 4};").unwrap();
    assert_eq!(
      interpret("Table[x, {dn1, 1, Length[nl]}, {x, 0, nl[[dn1]] - 1}]")
        .unwrap(),
      "{{0, 1}, {0}, {0, 1, 2, 3}}"
    );
    // Same shape through `@` (PrefixApply) instead of a bare identifier.
    clear_state();
    interpret("nl = {2, 1, 4};").unwrap();
    assert_eq!(
      interpret(
        "Table[x, {dn1, 1, Length[nl]}, {x, 0, First@Take[nl, {dn1}] - 1}]"
      )
      .unwrap(),
      "{{0, 1}, {0}, {0, 1, 2, 3}}"
    );
    // Four-level nesting where two later iterators each depend on a
    // different earlier one, matching the Demonstration's shape.
    clear_state();
    interpret("nl = {2, 1}; ml = {1, 2};").unwrap();
    assert_eq!(
      interpret(
        "Table[{x, y}, {dn1, 1, Length[nl]}, {dn2, 1, Length[ml]}, \
         {x, 0, nl[[dn1]] - 1}, {y, 0, ml[[dn2]] - 1}]"
      )
      .unwrap(),
      "{{{{{0, 0}}, {{1, 0}}}, {{{0, 0}, {0, 1}}, {{1, 0}, {1, 1}}}}, \
       {{{{0, 0}}}, {{{0, 0}, {0, 1}}}}}"
    );
  }

  #[test]
  fn test_replace_all_scales_to_a_demonstrations_sized_rule_list() {
    // Wolfram Demonstrations build one rewrite rule per lattice site and
    // hand the whole list to `/.` — thousands of `f[x_Integer, y_Integer]
    // :> …` rules, applied to an expression with hundreds of nodes. Every
    // node used to be offered every rule, which put a single frame of such
    // a notebook minutes away; a node whose head no rule names now skips
    // the list. The rewrite itself must stay exact.
    clear_state();
    // `->` and not `:>`: Table localizes `i` the way Block does, so a delayed
    // rule would keep the literal `i^2` on its right-hand side (see
    // `test_table_localizes_its_iterator_like_block`).
    interpret("rules = Table[tile[i, 0] -> i^2, {i, 8000}];").unwrap();
    interpret("data = Join[Range[3000], {tile[7, 0]}];").unwrap();
    let start = std::time::Instant::now();
    assert_eq!(interpret("Last[data /. rules]").unwrap(), "49");
    let elapsed = start.elapsed();
    assert!(
      elapsed < std::time::Duration::from_secs(4),
      "8000 rules over 3001 nodes took {elapsed:?} — the rule list is being \
       re-scanned at nodes no rule can match"
    );
  }

  #[test]
  fn test_replace_all_on_unmatched_rendered_graphic_no_op() {
    // Regression: a chart that renders straight to SVG (PieChart, say) has
    // no symbolic primitive list, so indexing into it leaves an unevaluated
    // `Part[…]` wrapping the opaque graphic; `BarChart[…][[1]]` is the list
    // of its bars. Applying a rule
    // that matches nothing (no `Disk[…]` anywhere) fell through to the
    // string-based ReplaceAll fallback, which serializes the graphic to its
    // output-only `-Graphics-` placeholder and then failed to parse it back
    // — crashing instead of leaving the expression unchanged, exactly like
    // wolframscript does when a rule finds nothing to rewrite.
    clear_state();
    assert_eq!(
      interpret(
        "Head[BarChart[{0.3, 0.7}][[1]] /. Disk[c_, r_, a_] :> Disk[c, r*2, a]]"
      )
      .unwrap(),
      "List",
    );
  }

  #[test]
  fn test_match_q_with_condition_backtracks_through_sequence_splits() {
    // MatchQ must enumerate sequence splits when the LHS has a Condition,
    // returning True if any split satisfies the guard.
    clear_state();
    assert_eq!(
      interpret("MatchQ[{1, 2, 1}, {a___, b_, c_, d___} /; b > c]").unwrap(),
      "True",
    );
    assert_eq!(
      interpret("MatchQ[{1, 2, 3}, {a___, b_, c_, d___} /; b > c]").unwrap(),
      "False",
    );
  }

  #[test]
  fn test_condition_guard_calling_curried_function_does_not_recurse() {
    // A `/;` guard that calls a curried function (`f[p][x, y]`, i.e. two
    // chained applications) used to blow $RecursionLimit: evaluating the
    // guard's own nested pattern match for `f`'s curried DownValue was
    // still seeing the *outer* Condition's LHS-guard stack entry (pushed
    // for backtracking through sequence splits), so it kept re-applying
    // the outer guard to the inner match's unrelated bindings forever.
    // Found via a real Wolfram Demonstration notebook while testing Woxi
    // Studio's notebook support.
    clear_state();
    interpret("cond[p_][a_, b_] := a < b").unwrap();
    assert_eq!(
      interpret("Cases[{{1, 2}, {3, 1}, {2, 3}}, {x_, y_} /; cond[0][x, y]]")
        .unwrap(),
      "{{1, 2}, {2, 3}}",
    );
    assert_eq!(
      interpret(
        "Select[{{1, 2}, {3, 1}, {2, 3}}, MatchQ[#, {x_, y_} /; cond[0][x, y]] &]"
      )
      .unwrap(),
      "{{1, 2}, {2, 3}}",
    );
    clear_state();
    interpret("cond2[p_][a_, b_] := a < b").unwrap();
    assert_eq!(
      interpret("{{1, 2}, {3, 1}} /. {x_, y_} /; cond2[0][x, y] :> f[x, y]")
        .unwrap(),
      "{f[1, 2], {3, 1}}",
    );
    clear_state();
  }

  #[test]
  fn test_long_plus_times_chains_do_not_exceed_recursion_limit() {
    // `w1*w2*...*wN` (e.g. a word-list literal like
    // `besedeA = ability*abraham*...*zurich` from a real Wolfram
    // Demonstration notebook) parses as an O(N)-deep nested `BinaryOp`
    // chain. Evaluating it used to recurse once per term through
    // `evaluate_expr_to_expr` (descending into the nested left/right
    // operands), burning one `$RecursionLimit` slot per term and
    // terminating the whole evaluation past ~1024 terms with
    // `TerminatedEvaluation[RecursionLimit]` — even though `Times`/`Plus`
    // are `Flat` and Wolfram evaluates a chain of any length without
    // spending recursion budget on it. The same bug hit `Plus`/`Minus` and
    // `Times`/`Divide` chains alike. Found via a real Wolfram
    // Demonstration notebook while testing Woxi Studio's notebook support.
    clear_state();
    let n: i64 = 1500;

    let times_chain = vec!["2"; n as usize].join("*");
    assert_eq!(
      interpret(&times_chain).unwrap(),
      interpret(&format!("2^{n}")).unwrap(),
    );

    let plus_chain =
      (1..=n).map(|i| i.to_string()).collect::<Vec<_>>().join("+");
    assert_eq!(
      interpret(&plus_chain).unwrap(),
      (n * (n + 1) / 2).to_string()
    );

    // Alternating `+`/`-` of 1..n: simulate the same left-to-right fold in
    // Rust to get the expected value, rather than a hand-derived formula.
    let mut mixed = String::from("0");
    let mut expected: i64 = 0;
    for i in 1..=n {
      if i % 2 == 1 {
        mixed.push('+');
        expected += i;
      } else {
        mixed.push('-');
        expected -= i;
      }
      mixed.push_str(&i.to_string());
    }
    assert_eq!(interpret(&mixed).unwrap(), expected.to_string());

    // A long `Divide` chain: `2/2/2/.../2` (n terms) == `2^(2-n)`.
    let divide_chain = vec!["2"; n as usize].join("/");
    assert_eq!(
      interpret(&divide_chain).unwrap(),
      interpret(&format!("2^(2-{n})")).unwrap(),
    );

    clear_state();
  }

  #[test]
  fn condition_binds_tighter_than_rule() {
    // Wolfram gives Condition precedence 130 and Rule/RuleDelayed 120, so a
    // guard written left of the arrow belongs to the *pattern*:
    // `lhs /; test :> rhs` is RuleDelayed[Condition[lhs, test], rhs].
    // Woxi used to parse it the other way round, which made the whole
    // expression an invalid rule (ReplaceAll::reps).
    clear_state();
    assert_eq!(interpret("Head[x_ /; y :> z]").unwrap(), "RuleDelayed");
    assert_eq!(interpret("Head[x_ /; y -> z]").unwrap(), "Rule");
    assert_eq!(
      interpret("Head[Hold[x_ /; y :> z][[1, 1]]]").unwrap(),
      "Condition"
    );
    assert_eq!(
      interpret("{5, 20} /. x_Integer /; x < 10 :> aa").unwrap(),
      "{aa, 20}"
    );
    assert_eq!(
      interpret("{5, 20} /. x_Integer /; x < 10 -> aa").unwrap(),
      "{aa, 20}"
    );
  }

  #[test]
  fn condition_stays_looser_than_its_neighbors() {
    // The precedence move must not disturb the operators on either side:
    // a guard still absorbs a whole comparison / boolean test on its right,
    // and a definition's RHS still absorbs the guard.
    clear_state();
    assert_eq!(
      interpret("{1, 5} /. x_ /; x > 2 && x < 9 :> big").unwrap(),
      "{1, big}"
    );
    assert_eq!(
      interpret("f[x_] := 1 /; x > 0; {f[2], f[-2]}").unwrap(),
      "{1, f[-2]}"
    );
  }

  #[test]
  fn complex_pattern_matches_under_a_guard() {
    // `Complex[re_, im_]` is the structural pattern for a complex atom.
    // Woxi stores complex numbers as `a + b I`, so the subject has to be
    // canonicalized before matching — otherwise the guarded form
    // (used to strip round-off imaginary parts from numeric solves) fails
    // while the bare form succeeds.
    clear_state();
    assert_eq!(
      interpret("MatchQ[0.5 + 2. I, Complex[a_, b_] /; True]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "{0.5 + 3.8*^-8 I} /. Complex[a_, b_] /; Abs[b] < 10^(-4) :> a"
      )
      .unwrap(),
      "{0.5}"
    );
    assert_eq!(
      interpret("{2 + 3 I} /. Complex[a_, b_] :> {a, b}").unwrap(),
      "{{2, 3}}"
    );
    assert_eq!(
      interpret("Cases[{1, 2 + I, 3.}, Complex[a_, b_] /; b > 0 :> a]")
        .unwrap(),
      "{2}"
    );
    // A real number has no imaginary part and must not match.
    assert_eq!(interpret("MatchQ[2.5, Complex[a_, b_]]").unwrap(), "False");
    assert_eq!(interpret("MatchQ[3, Complex[a_, b_]]").unwrap(), "False");
  }

  #[test]
  fn returned_unevaluated_sequence_splices_into_the_caller() {
    // Wolfram keeps an `Unevaluated[…]` wrapper only when it is written
    // literally in an argument list; as soon as it comes *back out* of a
    // function the wrapper is stripped and its content evaluated. That makes
    // `If[test, Unevaluated[Sequence[…]], {}]` the idiomatic way to splice a
    // variable number of items into a list.
    clear_state();
    assert_eq!(
      interpret(
        "Module[{a, c}, c = True; If[c, a = 5]; \
         {0, If[c, Unevaluated[Sequence[1, a, a + 1]], {}], 9}]"
      )
      .unwrap(),
      "{0, 1, 5, 6, 9}"
    );
    assert_eq!(
      interpret("{0, If[True, Unevaluated[Sequence[]], {}], 9}").unwrap(),
      "{0, 9}"
    );
    // An empty Sequence nested in a held expression keeps its spelling in
    // InputForm, so the printed code re-parses (`{} -> Sequence[]` used to
    // print as `{} -> `).
    assert_eq!(
      interpret("ToString[Hold[{} -> Sequence[]], InputForm]").unwrap(),
      "Hold[{} -> Sequence[]]"
    );
    assert_eq!(
      interpret("ToString[Hold[f[a, Sequence[]]], InputForm]").unwrap(),
      "Hold[f[a, Sequence[]]]"
    );
    assert_eq!(
      interpret("g[x_] := Unevaluated[Sequence[1, x + 1]]; {0, g[5], 9}")
        .unwrap(),
      "{0, 1, 6, 9}"
    );
    assert_eq!(
      interpret("f[0, If[True, Unevaluated[Sequence[1, 2 + 3]]], 9]").unwrap(),
      "f[0, 1, 5, 9]"
    );
    assert_eq!(
      interpret("{0, Which[True, Unevaluated[Sequence[1, 2 + 3]]], 9}")
        .unwrap(),
      "{0, 1, 5, 9}"
    );
    assert_eq!(
      interpret("{0, Module[{q = 4}, Unevaluated[Sequence[1, q + 1]]], 9}")
        .unwrap(),
      "{0, 1, 5, 9}"
    );
    assert_eq!(
      interpret("h[x_] := Unevaluated[x + 1]; {0, h[5], 9}").unwrap(),
      "{0, 6, 9}"
    );
  }

  #[test]
  fn literal_unevaluated_argument_keeps_its_wrapper() {
    // The counterpart to the rule above: written literally, the wrapper
    // survives and the Sequence does *not* splice — Length stays 3.
    clear_state();
    assert_eq!(
      interpret("{0, Unevaluated[1 + 1], 9}").unwrap(),
      "{0, Unevaluated[1 + 1], 9}"
    );
    assert_eq!(
      interpret("{0, Unevaluated[Sequence[1, 2 + 3]], 9}").unwrap(),
      "{0, Unevaluated[Sequence[1, 2 + 3]], 9}"
    );
    assert_eq!(
      interpret("Length[{0, Unevaluated[Sequence[1, 2, 3]], 9}]").unwrap(),
      "3"
    );
    // InputForm shows the wrapper too — only a *direct* argument loses it,
    // and that happens in the evaluator, not the renderer.
    assert_eq!(
      interpret("ToString[{0, Unevaluated[1 + 1], 9}, InputForm]").unwrap(),
      "{0, Unevaluated[1 + 1], 9}"
    );
    assert_eq!(
      interpret("ToString[Unevaluated[1 + 1], InputForm]").unwrap(),
      "1 + 1"
    );
  }

  #[test]
  fn test_nested_comment() {
    clear_state();
    assert_eq!(
      interpret("1 + (* outer (* inner *) outer *) 2").unwrap(),
      "3"
    );
  }

  #[test]
  fn test_nested_comment_only() {
    clear_state();
    assert!(interpret("(* outer (* inner *) *)").is_err());
  }

  #[test]
  fn test_deeply_nested_comment() {
    clear_state();
    assert_eq!(
      interpret("10 + (* a (* b (* c *) b *) a *) 5").unwrap(),
      "15"
    );
  }

  #[test]
  fn test_nested_comment_multiline() {
    clear_state();
    assert_eq!(
      interpret("1 + (* outer\n(* inner *)\nouter *) 2").unwrap(),
      "3"
    );
  }

  #[test]
  fn test_split_nested_comment() {
    assert_eq!(
      split_into_statements("1 + 1\n(* outer (* inner *) *)\n2 + 2"),
      vec!["1 + 1", "(* outer (* inner *) *)\n2 + 2"]
    );
  }

  #[test]
  fn test_multi_statement_results() {
    // When a cell has multiple expressions, each should produce output
    clear_state();
    let statements = split_into_statements("a = 1 + 2\n2^a");
    assert_eq!(statements, vec!["a = 1 + 2", "2^a"]);

    let mut results = Vec::new();
    for stmt in &statements {
      if let Ok(result) = interpret_with_stdout(stmt)
        && result.result != "\0"
      {
        results.push(result.result);
      }
    }
    assert_eq!(results, vec!["3", "8"]);
  }

  #[test]
  fn test_unary_plus() {
    clear_state();
    assert_eq!(interpret("(+q)").unwrap(), "q");
    assert_eq!(interpret("+5").unwrap(), "5");
    assert_eq!(interpret("+x").unwrap(), "x");
    assert_eq!(interpret("1 + +2").unwrap(), "3");
    assert_eq!(interpret("+x^2").unwrap(), "x^2");
    assert_eq!(interpret("2^+3").unwrap(), "8");
  }

  #[test]
  fn test_unary_plus_parses_as_plus() {
    clear_state();
    // `+x` is `Plus[x]`: invisible once evaluated, but kept in held code.
    assert_eq!(interpret("Hold[+a] /. Plus -> f").unwrap(), "Hold[f[a]]");
    assert_eq!(
      interpret("Hold[a + +b] /. Plus -> f").unwrap(),
      "Hold[f[a, b]]"
    );
    assert_eq!(
      interpret("Hold[+a^2, +a*b, 2^+c, g@+d] /. Plus -> f").unwrap(),
      "Hold[f[a^2], f[a]*b, 2^f[c], g[f[d]]]"
    );
    // The idiom for an unevaluated sum in a chosen term order.
    assert_eq!(
      interpret("HoldForm[+##] & @@ {y^2, x y, 2 y}").unwrap(),
      "HoldForm[y^2 + x*y + 2*y]"
    );
    assert_eq!(
      interpret("ReleaseHold[HoldForm[+##] & @@ {x^3, 1, x}]").unwrap(),
      "1 + x + x^3"
    );
  }

  #[test]
  fn test_circle_minus() {
    clear_state();
    // CircleMinus is a symbolic operator displayed with the ⊖ glyph
    assert_eq!(interpret("CircleMinus[a, b]").unwrap(), "a \u{2296} b");
    assert_eq!(
      interpret("CircleMinus[a, b, c]").unwrap(),
      "a \u{2296} b \u{2296} c"
    );
    // Single argument stays in CircleMinus[...] form, matching wolframscript
    assert_eq!(interpret("CircleMinus[5]").unwrap(), "CircleMinus[5]");
  }

  #[test]
  fn test_insphere_simplex() {
    clear_state();
    // A 2-simplex is a triangle; Insphere[Simplex[...]] must match the
    // Triangle[...] wrapper form. 3-4-5 right triangle → incircle of radius 1
    // centered at {1, 1}; 6-8-10 right triangle → radius 2 centered at {2, 2}.
    assert_eq!(
      interpret("Insphere[Simplex[{{0, 0}, {4, 0}, {0, 3}}]]").unwrap(),
      "Sphere[{1, 1}, 1]"
    );
    assert_eq!(
      interpret("Insphere[Simplex[{{0, 0}, {6, 0}, {0, 8}}]]").unwrap(),
      "Sphere[{2, 2}, 2]"
    );
    // A 3-simplex is a tetrahedron; Simplex and Tetrahedron wrappers must
    // agree on the inscribed sphere for the same vertices.
    let verts = "{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}";
    assert_eq!(
      interpret(&format!("Insphere[Simplex[{verts}]]")).unwrap(),
      interpret(&format!("Insphere[Tetrahedron[{verts}]]")).unwrap()
    );
  }

  #[test]
  fn test_resource_function_bare_name_stays_symbolic() {
    clear_state();
    // ResourceFunction["Name"] fetches the named resource from the Wolfram
    // Function Repository over the network on first use (see
    // functions::resource_function_ast — its own hermetic unit tests cover
    // the pure identifier-rewriting and cell-extraction logic). Actually
    // fetching isn't something an offline unit test can assert a specific
    // result for, so this only checks the one part of the contract that is
    // deterministic regardless of network access: a bare resource name,
    // never wrapped in ResourceFunction, is not a kernel builtin and must
    // stay symbolic.
    assert_eq!(
      interpret("BarycentricCoordinates[{{0, 0}, {1, 0}, {0, 1}}, {0, 0}]")
        .unwrap(),
      "BarycentricCoordinates[{{0, 0}, {1, 0}, {0, 1}}, {0, 0}]"
    );
  }

  #[test]
  fn test_mixed_radix_quantity_stays_symbolic() {
    clear_state();
    // MixedRadixQuantity[digits, radixList] is an inert container: wolframscript
    // leaves it symbolic (arguments evaluate, the head stays) and emits no
    // message. It must NOT produce a "not yet implemented" warning.
    let r =
      interpret_with_stdout("MixedRadixQuantity[{1, 2, 3}, {60, 60}]").unwrap();
    assert_eq!(r.result, "MixedRadixQuantity[{1, 2, 3}, {60, 60}]");
    assert!(
      !r.warnings.iter().any(|w| w.contains("not yet implemented")),
      "unexpected warning: {:?}",
      r.warnings
    );
    // N threads into the arguments while the head is preserved.
    assert_eq!(
      interpret("N[MixedRadixQuantity[{1, 2, 3}, {60, 60}]]").unwrap(),
      "MixedRadixQuantity[{1., 2., 3.}, {60., 60.}]"
    );
    assert_eq!(
      interpret("Head[MixedRadixQuantity[{1, 2, 3}, {60, 60}]]").unwrap(),
      "MixedRadixQuantity"
    );
  }

  #[test]
  fn n_of_exact_zero_stays_exact() {
    clear_state();
    // N[0, p] on an exact zero stays the exact integer 0 (Head Integer,
    // Precision Infinity) — wolframscript never fabricates a
    // precision-tagged BigFloat zero. Non-zero exacts still pick up the tag.
    assert_eq!(interpret("N[0, 20]").unwrap(), "0");
    assert_eq!(interpret("N[0, 30]").unwrap(), "0");
    assert_eq!(interpret("Head[N[0, 20]]").unwrap(), "Integer");
    assert_eq!(interpret("Precision[N[0, 20]]").unwrap(), "Infinity");
    // Exact zeros arising from evaluation collapse too.
    assert_eq!(interpret("N[Sin[0], 20]").unwrap(), "0");
    assert_eq!(interpret("N[2 - 2, 25]").unwrap(), "0");
    assert_eq!(interpret("N[Cos[Pi/2], 40]").unwrap(), "0");
    // A machine Real 0. is left unchanged, and non-zero exacts keep the tag.
    assert_eq!(interpret("N[0., 20]").unwrap(), "0.");
    assert_eq!(interpret("N[2, 20]").unwrap(), "2.`20.");
    // Lists collapse the zero elements element-wise while others keep the tag.
    assert_eq!(
      interpret("N[{1, 0, 2}, 20]").unwrap(),
      "{1.`20., 0, 2.`20.}"
    );
    // RealDigits sees the exact 0, not a padded BigFloat zero.
    assert_eq!(interpret("RealDigits[N[0, 20]]").unwrap(), "{{0}, 1}");
  }

  #[test]
  fn arbitrary_precision_constant_through_variable() {
    // Regression: a variable bound to Pi/E/Degree must reach the
    // arbitrary-precision path the same way the literal constant does.
    // Assignment substitutes the constant in as `Identifier`, not the
    // `Constant` node a literal `Pi` token parses to, and `N[_, digits]`
    // and `RealDigits` only recognized the latter — so `c = Pi; N[c, 30]`
    // silently returned `c` unevaluated instead of computing digits.
    assert_eq!(
      interpret("c = Pi; N[c, 30]").unwrap(),
      interpret("N[Pi, 30]").unwrap()
    );
    assert_eq!(
      interpret("c = E; N[c, 30]").unwrap(),
      interpret("N[E, 30]").unwrap()
    );
    assert_eq!(
      interpret("c = Degree; N[c, 30]").unwrap(),
      interpret("N[Degree, 30]").unwrap()
    );
    assert_eq!(
      interpret("c = Pi; RealDigits[c, 10, 10]").unwrap(),
      "{{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}, 1}"
    );
    assert_eq!(
      interpret("c = E; RealDigits[c, 10, 10]").unwrap(),
      "{{2, 7, 1, 8, 2, 8, 1, 8, 2, 8}, 1}"
    );
    // GoldenRatio already worked through a variable; keep it covered
    // alongside Pi/E/Degree so a future regression here is caught too.
    assert_eq!(
      interpret("c = GoldenRatio; RealDigits[c, 10, 10]").unwrap(),
      "{{1, 6, 1, 8, 0, 3, 3, 9, 8, 8}, 1}"
    );
  }

  #[test]
  fn notation_wrappers_stay_symbolic_without_warning() {
    // Notation/display wrapper heads stay unevaluated as their canonical form
    // in wolframscript and must NOT emit a spurious "not yet implemented"
    // warning (like Subscript/Superscript/Framed already behave).
    let cases = [
      ("Overscript[x, 2]", "Overscript[x, 2]"),
      ("Underscript[x, 2]", "Underscript[x, 2]"),
      ("Underoverscript[x, 1, 2]", "Underoverscript[x, 1, 2]"),
      ("Underlined[\"x\"]", "Underlined[x]"),
      // Highlighted is intentionally omitted here: like Framed it renders to
      // an SVG box (`-Graphics-`) in visual mode rather than staying symbolic.
      ("Mouseover[a, b]", "Mouseover[a, b]"),
      ("Magnify[x, 2]", "Magnify[x, 2]"),
      ("Magnification[1]", "Magnification[1]"),
      ("Ket[0]", "Ket[0]"),
      ("Bra[0]", "Bra[0]"),
    ];
    for (input, expected) in cases {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, expected, "result mismatch for {input}");
      assert!(
        !r.warnings.iter().any(|w| w.contains("not yet implemented")),
        "unexpected 'not yet implemented' warning for {input}: {:?}",
        r.warnings
      );
    }
  }

  #[test]
  fn control_wrappers_stay_symbolic_without_warning() {
    // Interactive control / display / annotation wrapper heads stay
    // unevaluated as their canonical form in wolframscript's script mode and
    // must NOT emit a spurious "not yet implemented" warning.
    let cases = [
      ("Button[a, b]", "Button[a, b]"),
      ("ActionMenu[a, b]", "ActionMenu[a, b]"),
      ("Tooltip[a, b]", "Tooltip[a, b]"),
      ("Interpretation[a, b]", "Interpretation[a, b]"),
      ("Invisible[x]", "Invisible[x]"),
      ("Subsuperscript[x, 1, 2]", "Subsuperscript[x, 1, 2]"),
      // Deploy only makes its content non-selectable, so a front end shows
      // the content itself — as visual mode does here. The script-mode echo
      // `Deploy[x]` is covered by deploy_stays_symbolic_in_text_mode.
      ("Deploy[x]", "x"),
      // MouseAppearance only changes the pointer over its content, so a
      // front end shows the content itself, as visual mode does here. The
      // script-mode echo is covered by
      // pointer_wrappers_draw_their_content::stays_symbolic_in_a_script.
      ("MouseAppearance[a, b]", "a"),
      ("Editable[x]", "Editable[x]"),
      ("Selectable[x]", "Selectable[x]"),
      ("DynamicWrapper[a, b]", "DynamicWrapper[a, b]"),
      // Dynamic displays the current value of its content in visual mode
      // (interpret_with_stdout), like a notebook front end — for an
      // undefined symbol that value is the symbol itself. The script-mode
      // echo `Dynamic[x]` is covered by dynamic_stays_symbolic_in_text_mode.
      ("Dynamic[x]", "x"),
      // EventHandler displays its content in visual mode the same way —
      // the front end wires the event rules to live input, which a
      // notebook host still shows the content without. Script mode keeps
      // the symbolic echo, covered by
      // event_handler_stays_symbolic_in_script_mode below.
      ("EventHandler[a, b]", "a"),
      ("Setter[a, b]", "Setter[a, b]"),
      ("Slider[0.5]", "Slider[0.5]"),
      ("Toggler[a, b]", "Toggler[a, b]"),
      ("Manipulator[x]", "Manipulator[x]"),
      ("ColorSlider[x]", "ColorSlider[x]"),
      ("Opener[x]", "Opener[x]"),
      ("TabView[x]", "TabView[x]"),
      ("MenuView[x]", "MenuView[x]"),
      ("SlideView[x]", "SlideView[x]"),
      ("FlipView[x]", "FlipView[x]"),
      // Interactive manipulation heads from the InteractiveManipulation
      // guide. In script mode these stay unevaluated as their canonical form
      // (they only become interactive objects inside a notebook), so they
      // must not emit a spurious "not yet implemented" warning.
      ("Animate[x]", "Animate[x]"),
      ("Animator[0]", "Animator[0]"),
      ("ListAnimate[{1, 2, 3}]", "ListAnimate[{1, 2, 3}]"),
      // ControllerManipulate is a Manipulate with its controller options.
      (
        "ControllerManipulate[x, {x, 0, 1}]",
        "Manipulate[x, {x, 0, 1}, AppearanceElements -> None, \
         ControllerMethod -> Automatic, ControlType -> None, \
         Paneled -> False, SynchronousUpdating -> True]",
      ),
      ("Trigger[Dynamic[x]]", "Trigger[Dynamic[x]]"),
      ("SetterBar[1, {1, 2, 3}]", "SetterBar[1, {1, 2, 3}]"),
      ("CheckboxBar[{1}, {1, 2}]", "CheckboxBar[{1}, {1, 2}]"),
      ("TogglerBar[{1}, {1, 2}]", "TogglerBar[{1}, {1, 2}]"),
      ("RadioButton[1]", "RadioButton[1]"),
      ("ProgressIndicator[0.5]", "ProgressIndicator[0.5]"),
      // PaneSelector displays the pane its selector picks in visual mode;
      // the script-mode echo is covered by
      // pane_selector_display::stays_symbolic_in_text_output.
      ("PaneSelector[{1 -> a}, 1]", "a"),
      ("PopupView[{a, b}]", "PopupView[{a, b}]"),
      ("IntervalSlider[{2, 4}]", "IntervalSlider[{2, 4}]"),
      ("Slider2D[{0, 0}]", "Slider2D[{0, 0}]"),
      // Manipulate option symbols used on their own stay symbolic too.
      ("Bookmarks", "Bookmarks"),
      ("ContinuousAction", "ContinuousAction"),
      ("AppearanceElements", "AppearanceElements"),
    ];
    for (input, expected) in cases {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, expected, "result mismatch for {input}");
      assert!(
        !r.warnings.iter().any(|w| w.contains("not yet implemented")),
        "unexpected 'not yet implemented' warning for {input}: {:?}",
        r.warnings
      );
    }
  }

  #[test]
  fn control_active_returns_inactive_form_in_script_mode() {
    // ControlActive[activeform, normalform] displays as `activeform` only
    // while it sits inside a control that is being actively manipulated. In
    // script mode nothing is ever actively manipulated, so it evaluates to
    // its inactive form `normalform` (with the argument fully evaluated).
    let cases = [
      ("ControlActive[1, 2]", "2"),
      ("ControlActive[1 + 1, 2 + 2]", "4"),
      ("ControlActive[\"fast\", \"slow\"]", "slow"),
      // ControlActive[] with no arguments queries whether a control is being
      // actively manipulated; outside a notebook nothing is, so it is False.
      ("ControlActive[]", "False"),
      // Other non-two-argument forms have no active/normal split, so they stay
      // symbolic (and must not warn about being unimplemented).
      ("ControlActive[5]", "ControlActive[5]"),
    ];
    for (input, expected) in cases {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, expected, "result mismatch for {input}");
      assert!(
        !r.warnings.iter().any(|w| w.contains("not yet implemented")),
        "unexpected 'not yet implemented' warning for {input}: {:?}",
        r.warnings
      );
    }
  }

  #[test]
  fn control_active_resolves_when_a_saved_definition_makes_it_hold_all() {
    // A Demonstration saved with `SaveDefinitions -> True` restores
    // `Attributes[ControlActive] = {HoldAll, ReadProtected}`. The held
    // inactive form must still be evaluated — including Module locals in a
    // Table step — rather than left raw for the iterator check to reject.
    let r = interpret_with_stdout(
      "Attributes[ControlActive] = {HoldAll, ReadProtected}; \
       {ControlActive[1 + 1, 2 + 2], \
        Module[{L = 3, e}, e = L/3; \
         Length[Table[x, {x, -L - e, L + e, \
          ControlActive[4 (2 L + 2 e), (2 L + 2 e)/4]}]]]}",
    )
    .unwrap();
    assert_eq!(r.result, "{4, 5}");
    assert!(
      r.warnings.is_empty(),
      "unexpected warnings: {:?}",
      r.warnings
    );
  }

  #[test]
  fn polar_curves_stay_symbolic_in_script_mode() {
    // PolarCurve / FilledPolarCurve are lightweight graphics primitives that
    // the playground and Woxi Studio render as graphics. In the plain CLI
    // (script mode) they stay unevaluated as their canonical form — rather
    // than being lowered to a ParametricRegion the way wolframscript does —
    // so the visual hosts can draw them.
    let cases = [
      (
        "PolarCurve[1 + Cos[t], {t, 0, 2 Pi}]",
        "PolarCurve[1 + Cos[t], {t, 0, 2*Pi}]",
      ),
      (
        "FilledPolarCurve[PolarCurve[Sin[2 t], {t, 0, 2 Pi}]]",
        "FilledPolarCurve[PolarCurve[Sin[2*t], {t, 0, 2*Pi}]]",
      ),
      (
        "FilledPolarCurve[1 - Cos[t], t]",
        "FilledPolarCurve[1 - Cos[t], t]",
      ),
      // Wrapped in Graphics the head is Graphics (they render as a curve /
      // filled region in visual hosts).
      (
        "Head[Graphics[PolarCurve[1 + Cos[t], {t, 0, 2 Pi}]]]",
        "Graphics",
      ),
      (
        "Head[Graphics[FilledPolarCurve[PolarCurve[Sin[2 t], {t, 0, 2 Pi}]]]]",
        "Graphics",
      ),
      (
        "Head[Graphics[FilledPolarCurve[1 - Cos[t], t]]]",
        "Graphics",
      ),
    ];
    for (input, expected) in cases {
      assert_eq!(
        interpret(input).unwrap(),
        expected,
        "result mismatch for {input}"
      );
    }
  }

  #[test]
  fn held_graphics_argument_summarizes_as_graphics_placeholder() {
    // A Graphics[...] argument held inside a symbolic wrapper (LocatorPane,
    // ClickPane) still summarizes to the -Graphics- placeholder in OutputForm,
    // matching wolframscript — the full Graphics expression is only shown by
    // InputForm / FullForm. (A visual host renders the pane itself; this is
    // the script-mode text form.)
    let cases = [
      (
        "LocatorPane[Dynamic[p], Graphics[Point[p]]]",
        "LocatorPane[Dynamic[p], -Graphics-]",
      ),
      ("ClickPane[Graphics[{}], f]", "ClickPane[-Graphics-, f]"),
    ];
    for (input, expected) in cases {
      assert_eq!(
        interpret(input).unwrap(),
        expected,
        "result mismatch for {input}"
      );
    }
  }

  #[test]
  fn sequence_apply_splices_into_show_and_graphics_row() {
    // `Show`/`GraphicsRow` aren't `HoldAll` in Wolfram Language, so a
    // `Sequence @@ list` argument must reduce to `Sequence[…]` and splice
    // before dispatch, exactly as a literal `Sequence[…]` argument already
    // does. These held-for-rendering-purposes functions used to see the
    // whole `Sequence @@ list` as a single unevaluated `Apply` argument
    // instead, so a demonstration combining several precomputed panels via
    // `Show[Sequence @@ panels]` silently dropped every panel but the first.
    let cases = [
      (
        "Head[Show[Sequence @@ {Graphics[{}], Graphics[{}]}]]",
        "Graphics",
      ),
      (
        "Head[GraphicsRow[Sequence @@ {{Graphics[{}], Graphics[{}]}}]]",
        "Graphics",
      ),
      // A literal `Sequence[…]` argument keeps working alongside the
      // Apply-shorthand form.
      (
        "Head[Show[Sequence[Graphics[{}], Graphics[{}]]]]",
        "Graphics",
      ),
    ];
    for (input, expected) in cases {
      assert_eq!(
        interpret(input).unwrap(),
        expected,
        "result mismatch for {input}"
      );
    }
    // The spliced call must produce the same result as writing the same
    // arguments out directly.
    assert_eq!(
      interpret(
        "Show[Sequence @@ {Graphics[{Circle[]}], Graphics[{Circle[{1, 1}]}]}]"
      )
      .unwrap(),
      interpret("Show[Graphics[{Circle[]}], Graphics[{Circle[{1, 1}]}]]")
        .unwrap()
    );
  }

  #[test]
  fn drop_shadowing_canonicalizes_with_defaults() {
    // DropShadowing arguments are matched positionally in the order
    // offset (2-element numeric list), radius (number), color (color
    // directive or None), each slot optional, and the missing slots are
    // filled with the defaults {-3, -3}, 2 and
    // Opacity[1/3, ThemeColor[Foreground]] — matching wolframscript.
    let cases = [
      (
        "DropShadowing[]",
        "DropShadowing[{-3, -3}, 2, Opacity[1/3, ThemeColor[Foreground]]]",
      ),
      (
        "DropShadowing[{1, 2}]",
        "DropShadowing[{1, 2}, 2, Opacity[1/3, ThemeColor[Foreground]]]",
      ),
      (
        "DropShadowing[5]",
        "DropShadowing[{-3, -3}, 5, Opacity[1/3, ThemeColor[Foreground]]]",
      ),
      (
        "DropShadowing[2.5]",
        "DropShadowing[{-3, -3}, 2.5, Opacity[1/3, ThemeColor[Foreground]]]",
      ),
      (
        "DropShadowing[Red]",
        "DropShadowing[{-3, -3}, 2, RGBColor[1, 0, 0]]",
      ),
      (
        "DropShadowing[Opacity[0.5]]",
        "DropShadowing[{-3, -3}, 2, Opacity[0.5]]",
      ),
      ("DropShadowing[None]", "DropShadowing[{-3, -3}, 2, None]"),
      (
        "DropShadowing[{1, 2}, 5]",
        "DropShadowing[{1, 2}, 5, Opacity[1/3, ThemeColor[Foreground]]]",
      ),
      (
        "DropShadowing[{1, 2}, Red]",
        "DropShadowing[{1, 2}, 2, RGBColor[1, 0, 0]]",
      ),
      (
        "DropShadowing[5, Red]",
        "DropShadowing[{-3, -3}, 5, RGBColor[1, 0, 0]]",
      ),
      (
        "DropShadowing[{1, 2}, 5, Red]",
        "DropShadowing[{1, 2}, 5, RGBColor[1, 0, 0]]",
      ),
      // The canonical form is a fixed point of evaluation.
      (
        "DropShadowing[{-3, -3}, 2, Opacity[1/3, ThemeColor[Foreground]]]",
        "DropShadowing[{-3, -3}, 2, Opacity[1/3, ThemeColor[Foreground]]]",
      ),
    ];
    for (input, expected) in cases {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, expected, "result mismatch for {input}");
      assert!(
        !r.warnings.iter().any(|w| w.contains("not yet implemented")),
        "unexpected 'not yet implemented' warning for {input}: {:?}",
        r.warnings
      );
    }
  }

  #[test]
  fn drop_shadowing_invalid_specs_stay_unevaluated() {
    // Argument lists that don't fit the offset/radius/color pattern
    // (wrong types, wrong slot order, too many arguments) are left
    // unevaluated with evaluated arguments, and must NOT emit a spurious
    // "not yet implemented" warning (like Glow/EdgeForm/Opacity).
    let cases = [
      ("DropShadowing[True]", "DropShadowing[True]"),
      ("DropShadowing[False]", "DropShadowing[False]"),
      ("DropShadowing[x]", "DropShadowing[x]"),
      ("DropShadowing[{a, b}]", "DropShadowing[{a, b}]"),
      ("DropShadowing[{1, 2, 3}]", "DropShadowing[{1, 2, 3}]"),
      // Color before offset is out of order.
      (
        "DropShadowing[Red, {1, 2}]",
        "DropShadowing[RGBColor[1, 0, 0], {1, 2}]",
      ),
      (
        "DropShadowing[{1, 2}, 5, Red, 7]",
        "DropShadowing[{1, 2}, 5, RGBColor[1, 0, 0], 7]",
      ),
    ];
    for (input, expected) in cases {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, expected, "result mismatch for {input}");
      assert!(
        !r.warnings.iter().any(|w| w.contains("not yet implemented")),
        "unexpected 'not yet implemented' warning for {input}: {:?}",
        r.warnings
      );
    }
  }

  mod path_helpers;
  use path_helpers::*;

  mod case_helpers;

  mod audio;
  mod box_whisker_chart;
  mod bullet_gauge;
  mod cellular_automaton;
  mod column;
  mod container_layout;
  mod distribution_chart;
  mod graphics;
  mod graphics3d_primitives;
  mod graphics_primitives;
  mod image;
  mod infix;
  mod julia_set_plot;
  mod layout_display;
  mod lic_plot;
  mod music;
  mod non_machine_arguments;
  mod plot_layout;
  mod plot_styling;
  mod row;
  mod scaling_functions;
  mod special_value_arguments;
  mod styling;
  mod volume_plots;
}
