use super::*;

mod associate_to {
  use super::*;

  #[test]
  fn single_rule() {
    assert_eq!(
      interpret("a = <|x -> 1|>; AssociateTo[a, y -> 2]; a").unwrap(),
      "<|x -> 1, y -> 2|>"
    );
  }

  #[test]
  fn overwrites_existing_key() {
    assert_eq!(
      interpret("a = <|x -> 1|>; AssociateTo[a, x -> 5]; a").unwrap(),
      "<|x -> 5|>"
    );
  }

  #[test]
  fn list_of_rules() {
    // AssociateTo[a, {k1 -> v1, k2 -> v2}] adds all pairs (documented form).
    assert_eq!(
      interpret("a = <|x -> 1|>; AssociateTo[a, {y -> 2, z -> 3}]; a").unwrap(),
      "<|x -> 1, y -> 2, z -> 3|>"
    );
    // Existing keys in the list overwrite.
    assert_eq!(
      interpret("a = <|x -> 1, y -> 2|>; AssociateTo[a, {y -> 9, z -> 3}]; a")
        .unwrap(),
      "<|x -> 1, y -> 9, z -> 3|>"
    );
  }

  #[test]
  fn association_argument() {
    // AssociateTo[a, <|...|>] merges another association.
    assert_eq!(
      interpret("a = <|x -> 1|>; AssociateTo[a, <|y -> 2, z -> 3|>]; a")
        .unwrap(),
      "<|x -> 1, y -> 2, z -> 3|>"
    );
  }

  #[test]
  fn returns_updated_association() {
    // The return value is the updated association, not just a side effect.
    assert_eq!(
      interpret("a = <|x -> 1|>; AssociateTo[a, {y -> 2, z -> 3}]").unwrap(),
      "<|x -> 1, y -> 2, z -> 3|>"
    );
  }
}

mod association_ast {
  use super::*;

  #[test]
  fn keys_basic() {
    assert_eq!(
      interpret("Keys[<|\"a\" -> 1, \"b\" -> 2|>]").unwrap(),
      "{a, b}"
    );
  }

  #[test]
  fn values_basic() {
    assert_eq!(
      interpret("Values[<|\"a\" -> 1, \"b\" -> 2|>]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn keys_with_variable() {
    assert_eq!(
      interpret("h = <|\"x\" -> 10, \"y\" -> 20|>; Keys[h]").unwrap(),
      "{x, y}"
    );
  }

  #[test]
  fn values_with_variable() {
    assert_eq!(
      interpret("h = <|\"x\" -> 10, \"y\" -> 20|>; Values[h]").unwrap(),
      "{10, 20}"
    );
  }

  #[test]
  fn keys_with_head() {
    // Keys[expr, h] wraps each key with head h.
    assert_eq!(
      interpret("Keys[<|a -> 1, b -> 2|>, f]").unwrap(),
      "{f[a], f[b]}"
    );
    assert_eq!(
      interpret("Keys[{a -> 1, b -> 2}, f]").unwrap(),
      "{f[a], f[b]}"
    );
    assert_eq!(interpret("Keys[a -> 1, f]").unwrap(), "f[a]");
  }

  #[test]
  fn values_with_head() {
    // Values[expr, h] wraps each value with head h.
    assert_eq!(
      interpret("Values[<|a -> 1, b -> 2|>, f]").unwrap(),
      "{f[1], f[2]}"
    );
    assert_eq!(
      interpret("Values[{a -> 1, b -> 2}, f]").unwrap(),
      "{f[1], f[2]}"
    );
    // A list-valued value is wrapped whole, not threaded.
    assert_eq!(
      interpret("Values[<|a -> {1, 2}, b -> 3|>, f]").unwrap(),
      "{f[{1, 2}], f[3]}"
    );
  }

  #[test]
  fn values_with_head_hold_is_held() {
    // The head wraps before evaluation, so Hold keeps the value held.
    assert_eq!(
      interpret("Values[<|a -> 1, b -> 2|>, Hold]").unwrap(),
      "{Hold[1], Hold[2]}"
    );
  }

  #[test]
  fn keys_values_head_preserves_nesting() {
    // Nested lists of rules keep their structure; the head wraps leaves.
    assert_eq!(
      interpret("Values[{<|a -> 1|>, <|b -> 2|>}, f]").unwrap(),
      "{{f[1]}, {f[2]}}"
    );
    assert_eq!(
      interpret("Keys[{{a -> 1}, {b -> 2}}, f]").unwrap(),
      "{{f[a]}, {f[b]}}"
    );
  }

  #[test]
  fn key_exists_q_true() {
    assert_eq!(
      interpret("h = <|\"a\" -> 1|>; KeyExistsQ[h, \"a\"]").unwrap(),
      "True"
    );
  }

  #[test]
  fn key_exists_q_false() {
    assert_eq!(
      interpret("h = <|\"a\" -> 1|>; KeyExistsQ[h, \"b\"]").unwrap(),
      "False"
    );
  }

  // A string key ("a") and a symbol key (a) are distinct: key functions must
  // compare keys structurally, not by their quote-stripped text.
  #[test]
  fn string_key_distinct_from_symbol_key() {
    // KeyExistsQ
    assert_eq!(interpret("KeyExistsQ[<|a -> 1|>, \"a\"]").unwrap(), "False");
    assert_eq!(interpret("KeyExistsQ[<|\"a\" -> 1|>, a]").unwrap(), "False");
    // Lookup returns Missing for the mismatched key kind.
    assert_eq!(
      interpret("Lookup[<|a -> 1|>, \"a\"]").unwrap(),
      "Missing[KeyAbsent, a]"
    );
    assert_eq!(
      interpret("Lookup[{<|a -> 1|>, <|a -> 2|>}, \"a\"]").unwrap(),
      "{Missing[KeyAbsent, a], Missing[KeyAbsent, a]}"
    );
    // Matching key kinds still resolve.
    assert_eq!(interpret("Lookup[<|a -> 1|>, a]").unwrap(), "1");
    assert_eq!(interpret("Lookup[<|\"a\" -> 1|>, \"a\"]").unwrap(), "1");
    // KeyTake / KeyDrop respect the distinction.
    assert_eq!(
      interpret("KeyTake[<|a -> 1, b -> 2|>, {\"a\"}]").unwrap(),
      "<||>"
    );
    assert_eq!(
      interpret("KeyDrop[<|a -> 1, b -> 2|>, \"a\"]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
    assert_eq!(
      interpret("KeyDrop[<|a -> 1, b -> 2|>, a]").unwrap(),
      "<|b -> 2|>"
    );
  }

  #[test]
  fn key_drop_from() {
    assert_eq!(
      interpret("KeyDropFrom[<|\"a\" -> 1, \"b\" -> 2|>, \"a\"]").unwrap(),
      "<|b -> 2|>"
    );
  }

  #[test]
  fn part_extraction() {
    assert_eq!(
      interpret("h = <|\"Green\" -> 2, \"Red\" -> 1|>; h[[\"Green\"]]")
        .unwrap(),
      "2"
    );
  }

  #[test]
  fn map_over_association() {
    assert_eq!(
      interpret("Map[#^2&, <|\"a\" -> 2, \"b\" -> 3|>]").unwrap(),
      "<|a -> 4, b -> 9|>"
    );
  }

  #[test]
  fn nested_association_flattens_and_later_key_overrides() {
    assert_eq!(
      interpret("<|a -> x, b -> y, <|a -> z, d -> t|>|>").unwrap(),
      "<|a -> z, b -> y, d -> t|>"
    );
  }

  #[test]
  fn association_rule_to_nested_association_keeps_as_value() {
    assert_eq!(
      interpret(
        "Association[a -> x, b -> y, c -> Association[d -> t, Association[e -> u]]]"
      )
      .unwrap(),
      "<|a -> x, b -> y, c -> <|d -> t, e -> u|>|>"
    );
  }
}

mod association_part_assignment {
  use super::*;

  #[test]
  fn association_update_existing_key() {
    let result = interpret(
      r#"myHash = <|"A" -> 1, "B" -> 2|>; myHash[["A"]] = 5; myHash"#,
    )
    .unwrap();
    assert_eq!(result, "<|A -> 5, B -> 2|>");
  }

  #[test]
  fn association_add_new_key() {
    let result =
      interpret(r#"myHash = <|"A" -> 1|>; myHash[["B"]] = 2; myHash"#).unwrap();
    assert_eq!(result, "<|A -> 1, B -> 2|>");
  }

  #[test]
  fn association_assign_by_integer_position() {
    // a[[n]] = v selects the n-th value by position (not a new "n" key).
    let result =
      interpret(r#"a = <|"x" -> 1, "y" -> 2|>; a[[1]] = 9; a"#).unwrap();
    assert_eq!(result, "<|x -> 9, y -> 2|>");
  }

  #[test]
  fn association_assign_by_negative_position() {
    let result =
      interpret(r#"a = <|"x" -> 1, "y" -> 2|>; a[[-1]] = 9; a"#).unwrap();
    assert_eq!(result, "<|x -> 1, y -> 9|>");
  }

  #[test]
  fn association_assign_deep_key_path() {
    // Deep Part assignment descending through a nested association by key.
    let result =
      interpret(r#"a = <|"x" -> <|"n" -> 5|>|>; a[["x", "n"]] = 7; a"#)
        .unwrap();
    assert_eq!(result, "<|x -> <|n -> 7|>|>");
  }

  // `a[key] = value` on an association that a `Module` or `Block` localized
  // has to add the key, not install a DownValue on the local. The two stores
  // hold an association in different shapes and only one of them was
  // recognized, so `Module[{a = <||>}, a["k"] = 1; a]` was `<||>` — which is
  // what made WLJS Notebook's `parseMiniYAML` return an empty header.
  #[test]
  fn association_key_assignment_reaches_a_localized_association() {
    assert_eq!(
      interpret(r#"Module[{a = <||>}, a["k"] = 1; a]"#).unwrap(),
      "<|k -> 1|>"
    );
    assert_eq!(
      interpret(r#"Block[{a = <||>}, a["k"] = 1; a]"#).unwrap(),
      "<|k -> 1|>"
    );
    // The key may be a variable, and of any type.
    assert_eq!(
      interpret(r#"Module[{a = <||>, k = "k"}, a[k] = 1; a]"#).unwrap(),
      "<|k -> 1|>"
    );
    assert_eq!(
      interpret(r#"Module[{a = <||>, k = 5}, a[k] = 1; a]"#).unwrap(),
      "<|5 -> 1|>"
    );
    // An existing key is replaced rather than duplicated.
    assert_eq!(
      interpret(r#"Module[{a = <|"x" -> 0|>}, a["x"] = 1; a]"#).unwrap(),
      "<|x -> 1|>"
    );
    // The delayed form stores an entry that is evaluated on lookup.
    assert_eq!(
      interpret(r#"Module[{a = <||>}, a["k"] := 2 + 3; a["k"]]"#).unwrap(),
      "5"
    );
    // Through a function, and repeatedly, as `parseMiniYAML` does it.
    assert_eq!(
      interpret(
        r#"g[] := Module[{a = <||>, i = 1}, \
             While[i <= 3, a["k" <> ToString[i]] = i; i++]; a]; g[]"#
      )
      .unwrap(),
      "<|k1 -> 1, k2 -> 2, k3 -> 3|>"
    );
  }

  // Reading one key must not cost the size of the whole association.
  // `a[key]` used to copy the association three times over on the way to the
  // value, so a lookup next to a large entry took milliseconds: 1000 reads
  // beside a 200 000-element list took 34 seconds. WLJS Notebook reads a
  // cell's keys beside the cell's whole text, over and over.
  #[test]
  fn reading_one_key_does_not_copy_the_whole_association() {
    clear_state();
    interpret(r#"big = <|"k" -> 1, "rest" -> Range[200000]|>"#).unwrap();
    let start = std::time::Instant::now();
    assert_eq!(interpret(r#"Do[big["k"], {2000}]; big["k"]"#).unwrap(), "1");
    let elapsed = start.elapsed();
    assert!(
      elapsed.as_secs() < 2,
      "2000 lookups beside a 200000-element entry took {elapsed:?}"
    );
    // The same holds for a chained lookup and for a localized association.
    clear_state();
    interpret(r#"deep = <|"a" -> <|"b" -> 2, "rest" -> Range[200000]|>|>"#)
      .unwrap();
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(r#"Do[deep["a", "b"], {2000}]; deep["a", "b"]"#).unwrap(),
      "2"
    );
    assert!(
      start.elapsed().as_secs() < 2,
      "2000 chained lookups took {:?}",
      start.elapsed()
    );
    clear_state();
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        r#"Module[{a = <|"k" -> 1, "rest" -> Range[200000]|>}, \
             Do[a["k"], {2000}]; a["k"]]"#
      )
      .unwrap(),
      "1"
    );
    assert!(
      start.elapsed().as_secs() < 2,
      "2000 lookups on a local took {:?}",
      start.elapsed()
    );
  }

  #[test]
  fn association_assign_nested_in_list() {
    // Regression for the `deepcopy` Rosetta task: Part assignment that
    // descends a list, into an association value, then into a nested list.
    let result =
      interpret(r#"a = {<|"k" -> {10, 20}|>}; a[[1, 1, 2]] = 99; a"#).unwrap();
    assert_eq!(result, "{<|k -> {10, 99}|>}");
  }
}

mod association_literal_access {
  use super::*;

  #[test]
  fn literal_single_bracket_access() {
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2, "c" -> 3|>["a"]"#).unwrap(),
      "1"
    );
  }

  #[test]
  fn literal_single_bracket_access_middle_key() {
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2, "c" -> 3|>["b"]"#).unwrap(),
      "2"
    );
  }

  #[test]
  fn literal_single_bracket_missing_key() {
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2|>["d"]"#).unwrap(),
      "Missing[KeyAbsent, d]"
    );
  }

  #[test]
  fn literal_double_bracket_access() {
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2, "c" -> 3|>[["a"]]"#).unwrap(),
      "1"
    );
  }

  #[test]
  fn literal_nested_access() {
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> <|"x" -> 10|>|>["b"]["x"]"#).unwrap(),
      "10"
    );
  }

  #[test]
  fn literal_integer_key_access() {
    assert_eq!(
      interpret(r#"<|1 -> "one", 2 -> "two"|>[1]"#).unwrap(),
      "one"
    );
  }

  #[test]
  fn integer_position_access() {
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2, "c" -> 3|>[[2]]"#).unwrap(),
      "2"
    );
  }

  #[test]
  fn negative_position_access() {
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2, "c" -> 3|>[[-1]]"#).unwrap(),
      "3"
    );
  }
}

mod association_nested_access {
  use super::*;

  #[test]
  fn nested_access_two_levels() {
    let result = interpret(
      r#"assoc = <|"outer" -> <|"inner" -> 8|>|>; assoc["outer", "inner"]"#,
    )
    .unwrap();
    assert_eq!(result, "8");
  }

  #[test]
  fn single_key_access() {
    let result = interpret(r#"assoc = <|"a" -> 1|>; assoc["a"]"#).unwrap();
    assert_eq!(result, "1");
  }

  #[test]
  fn nested_multi_pair_value_lookup() {
    // Regression test: the stored-association item splitter treated the
    // `>` of every `->` as closing a nesting level, so any nested
    // association with more than one pair mis-parsed and the lookup
    // returned the raw tail string ("4, \"x\" -> 1.") instead of the value.
    let result = interpret(
      r#"data = <|"a" -> <|"n" -> 4, "x" -> 1.|>|>; h = data["a"]; h["n"]"#,
    )
    .unwrap();
    assert_eq!(result, "4");
  }

  #[test]
  fn nested_multi_pair_chained_lookup() {
    let result =
      interpret(r#"data = <|"a" -> <|"n" -> 4, "x" -> 1.|>|>; data["a"]["x"]"#)
        .unwrap();
    assert_eq!(result, "1.");
  }

  #[test]
  fn nested_value_with_list_lookup() {
    // Commas inside a list value must not split the nested association.
    let result = interpret(
      r#"data = <|"a" -> <|"list" -> {1, 2, 3}, "n" -> 7|>|>; data["a"]["n"]"#,
    )
    .unwrap();
    assert_eq!(result, "7");
  }

  #[test]
  fn nested_value_with_comma_in_string_lookup() {
    // Commas inside a quoted string value must not split items either.
    let result = interpret(
      r#"data = <|"a" -> <|"s" -> "x, y", "n" -> 2|>|>; data["a"]["n"]"#,
    )
    .unwrap();
    assert_eq!(result, "2");
  }

  #[test]
  fn nested_lookup_returns_full_association() {
    // The intermediate association itself must round-trip intact.
    let result =
      interpret(r#"data = <|"a" -> <|"n" -> 4, "x" -> 1.|>|>; data["a"]"#)
        .unwrap();
    assert_eq!(result, "<|n -> 4, x -> 1.|>");
  }
}

mod association_thread {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("AssociationThread[{a, b}, {1, 2}]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }
}

mod association_map {
  use super::*;

  #[test]
  fn reverse_on_association() {
    assert_eq!(
      interpret("AssociationMap[Reverse, <|a -> 1, b -> 2|>]").unwrap(),
      "<|1 -> a, 2 -> b|>"
    );
  }

  #[test]
  fn symbolic_function_on_association() {
    assert_eq!(
      interpret("AssociationMap[f, <|x -> 10, y -> 20|>]").unwrap(),
      "Association[f[x -> 10], f[y -> 20]]"
    );
  }

  #[test]
  fn invalid_rule_result_emits_invrlf_per_element() {
    // Applying a function over an association's rules that does not yield
    // valid rules emits AssociationMap::invrlf for each element.
    clear_state();
    let result =
      interpret_with_stdout("AssociationMap[f, <|a -> 1, b -> 2|>]").unwrap();
    assert_eq!(result.result, "Association[f[a -> 1], f[b -> 2]]");
    let invrlf: Vec<_> = result
      .warnings
      .iter()
      .filter(|w| w.contains("AssociationMap::invrlf"))
      .collect();
    assert_eq!(invrlf.len(), 2, "warnings: {:?}", result.warnings);
    assert!(result.warnings.iter().any(|w| w.contains(
      "Applying f to a -> 1 yields f[a -> 1], which is not a valid rule, list of rules or association."
    )));
    assert!(result.warnings.iter().any(|w| w.contains(
      "Applying f to b -> 2 yields f[b -> 2], which is not a valid rule, list of rules or association."
    )));
  }

  #[test]
  fn valid_rule_result_emits_no_warning() {
    // Reverse turns each rule into a valid rule, so no message is emitted.
    clear_state();
    let result =
      interpret_with_stdout("AssociationMap[Reverse, <|a -> 1, b -> 2|>]")
        .unwrap();
    assert_eq!(result.result, "<|1 -> a, 2 -> b|>");
    assert!(
      result.warnings.iter().all(|w| !w.contains("invrlf")),
      "unexpected warning: {:?}",
      result.warnings
    );
  }

  #[test]
  fn on_list() {
    assert_eq!(
      interpret("AssociationMap[StringLength, {\"cat\", \"horse\", \"ox\"}]")
        .unwrap(),
      "<|cat -> 3, horse -> 5, ox -> 2|>"
    );
  }

  // Operator form: AssociationMap[f][list].
  #[test]
  fn operator_form() {
    assert_eq!(
      interpret("AssociationMap[f][{1, 2, 3}]").unwrap(),
      "<|1 -> f[1], 2 -> f[2], 3 -> f[3]|>"
    );
  }

  #[test]
  fn operator_stays_inert() {
    assert_eq!(interpret("AssociationMap[f]").unwrap(), "AssociationMap[f]");
  }
}

mod merge {
  use super::*;

  #[test]
  fn merge_with_total() {
    assert_eq!(
      interpret("Merge[{<|a -> 1|>, <|a -> 2, b -> 3|>}, Total]").unwrap(),
      "<|a -> 3, b -> 3|>"
    );
  }

  #[test]
  fn merge_list_of_rules() {
    // wolframscript accepts a flat list of rules, grouping by key.
    assert_eq!(
      interpret("Merge[{a -> 1, a -> 2, b -> 3}, Total]").unwrap(),
      "<|a -> 3, b -> 3|>"
    );
  }

  #[test]
  fn merge_list_of_rule_lists() {
    assert_eq!(
      interpret("Merge[{{a -> 1, b -> 2}, {a -> 10}}, Total]").unwrap(),
      "<|a -> 11, b -> 2|>"
    );
  }

  #[test]
  fn merge_single_rule() {
    assert_eq!(interpret("Merge[{a -> 1}, Total]").unwrap(), "<|a -> 1|>");
  }

  // Operator form: Merge[f][assocs] == Merge[assocs, f].
  #[test]
  fn merge_operator_form() {
    assert_eq!(
      interpret("Merge[Identity][{<|a -> 1|>, <|a -> 2|>}]").unwrap(),
      "<|a -> {1, 2}|>"
    );
    assert_eq!(
      interpret("Merge[Total][{<|a -> 1, b -> 2|>, <|a -> 3|>}]").unwrap(),
      "<|a -> 4, b -> 2|>"
    );
  }

  #[test]
  fn merge_operator_stays_inert() {
    assert_eq!(interpret("Merge[Total]").unwrap(), "Merge[Total]");
  }
}

mod key_map {
  use super::*;

  #[test]
  fn key_map_basic() {
    assert_eq!(
      interpret("KeyMap[f, <|a -> 1, b -> 2|>]").unwrap(),
      "<|f[a] -> 1, f[b] -> 2|>"
    );
  }

  // Operator form: KeyMap[f][assoc].
  #[test]
  fn key_map_operator_form() {
    assert_eq!(
      interpret("KeyMap[f][<|a -> 1, b -> 2|>]").unwrap(),
      "<|f[a] -> 1, f[b] -> 2|>"
    );
  }

  #[test]
  fn key_map_operator_stays_inert() {
    assert_eq!(interpret("KeyMap[f]").unwrap(), "KeyMap[f]");
  }
}

mod key_select {
  use super::*;

  #[test]
  fn key_select_even() {
    assert_eq!(
      interpret("KeySelect[<|1 -> a, 2 -> b, 3 -> c|>, EvenQ]").unwrap(),
      "<|2 -> b|>"
    );
  }

  #[test]
  fn key_select_string_starts_q() {
    assert_eq!(
        interpret(
          "KeySelect[<|\"apple\" -> 1, \"ax\" -> 2, \"banana\" -> 3|>, StringStartsQ[\"a\"]]"
        )
        .unwrap(),
        "<|apple -> 1, ax -> 2|>"
      );
  }

  #[test]
  fn key_select_string_ends_q() {
    assert_eq!(
        interpret(
          "KeySelect[<|\"hello\" -> 1, \"world\" -> 2, \"foo\" -> 3|>, StringEndsQ[\"o\"]]"
        )
        .unwrap(),
        "<|hello -> 1, foo -> 3|>"
      );
  }

  #[test]
  fn key_select_anonymous_function() {
    assert_eq!(
      interpret("KeySelect[<|-3 -> x, 0 -> y, 5 -> z|>, # > 0 &]").unwrap(),
      "<|5 -> z|>"
    );
  }

  // Operator form: KeySelect[crit][assoc].
  #[test]
  fn key_select_operator_form() {
    assert_eq!(
      interpret("KeySelect[EvenQ][<|1 -> x, 2 -> y, 3 -> z|>]").unwrap(),
      "<|2 -> y|>"
    );
    assert_eq!(
      interpret("KeySelect[# =!= b &][<|a -> 1, b -> 2, c -> 3|>]").unwrap(),
      "<|a -> 1, c -> 3|>"
    );
  }

  #[test]
  fn key_select_operator_stays_inert() {
    assert_eq!(interpret("KeySelect[EvenQ]").unwrap(), "KeySelect[EvenQ]");
  }
}

mod key_take {
  use super::*;

  #[test]
  fn key_take_basic() {
    assert_eq!(
      interpret("KeyTake[<|a -> 1, b -> 2, c -> 3|>, {a, c}]").unwrap(),
      "<|a -> 1, c -> 3|>"
    );
  }

  // Operator form: KeyTake[keys][assoc].
  #[test]
  fn key_take_operator_form() {
    assert_eq!(
      interpret("KeyTake[{a, c}][<|a -> 1, b -> 2, c -> 3|>]").unwrap(),
      "<|a -> 1, c -> 3|>"
    );
  }

  #[test]
  fn key_take_operator_stays_inert() {
    assert_eq!(interpret("KeyTake[{a, c}]").unwrap(), "KeyTake[{a, c}]");
  }

  // Unlike Lookup and KeyDrop, KeyTake does not strip Key.
  #[test]
  fn key_take_keeps_key_wrapper() {
    assert_eq!(
      interpret("KeyTake[<|{1, 2} -> 5, 3 -> 4|>, {Key[{1, 2}]}]").unwrap(),
      "<||>"
    );
    assert_eq!(
      interpret("KeyTake[<|{1, 2} -> 5, 3 -> 4|>, Key[3]]").unwrap(),
      "<||>"
    );
  }

  #[test]
  fn key_take_rule_subjects() {
    assert_eq!(
      interpret("KeyTake[{1 -> 2, 3 -> 4}, {3}]").unwrap(),
      "<|3 -> 4|>"
    );
    assert_eq!(
      interpret("KeyTake[{1 -> 2, 1 -> 3, 2 -> 4}, 1]").unwrap(),
      "<|1 -> 3|>"
    );
    assert_eq!(
      interpret("KeyTake[{1 :> Print[x]}, 1]").unwrap(),
      "<|1 :> Print[x]|>"
    );
  }

  #[test]
  fn key_take_threads_over_lists() {
    assert_eq!(interpret("KeyTake[{}, 1]").unwrap(), "{}");
    assert_eq!(
      interpret("KeyTake[{<|1 -> 2|>, <|1 -> 3, 2 -> 4|>}, {1}]").unwrap(),
      "{<|1 -> 2|>, <|1 -> 3|>}"
    );
    assert_eq!(
      interpret("KeyTake[{{1 -> 2}, {3 -> 4}}, 1]").unwrap(),
      "{<|1 -> 2|>, <||>}"
    );
  }

  // KeyTake reports the whole list when an element is no table.
  #[test]
  fn key_take_invalid_element() {
    clear_state();
    let res = interpret_with_stdout("KeyTake[{<|1 -> 2|>, 5}, 1]").unwrap();
    assert_eq!(res.result, "KeyTake[{<|1 -> 2|>, 5}, 1]");
    assert_eq!(
      res.warnings,
      vec![
        "KeyTake::invru: The argument {<|1 -> 2|>, 5} is not a valid Association or a list of rules."
      ]
    );
  }
}

mod key_drop {
  use super::*;

  #[test]
  fn key_drop_basic() {
    assert_eq!(
      interpret("KeyDrop[<|a -> 1, b -> 2, c -> 3|>, {a}]").unwrap(),
      "<|b -> 2, c -> 3|>"
    );
  }

  // Operator form: KeyDrop[keys][assoc], including a bare single key.
  #[test]
  fn key_drop_operator_form() {
    assert_eq!(
      interpret("KeyDrop[{b}][<|a -> 1, b -> 2, c -> 3|>]").unwrap(),
      "<|a -> 1, c -> 3|>"
    );
    assert_eq!(
      interpret("KeyDrop[b][<|a -> 1, b -> 2, c -> 3|>]").unwrap(),
      "<|a -> 1, c -> 3|>"
    );
  }

  #[test]
  fn key_drop_operator_stays_inert() {
    assert_eq!(interpret("KeyDrop[b]").unwrap(), "KeyDrop[b]");
  }

  // KeyDrop strips one level of Key, like Lookup.
  #[test]
  fn key_drop_strips_key() {
    assert_eq!(
      interpret("KeyDrop[<|{1, 2} -> 5, 3 -> 4|>, Key[{1, 2}]]").unwrap(),
      "<|3 -> 4|>"
    );
    assert_eq!(
      interpret("KeyDrop[<|{1, 2} -> 5, 3 -> 4|>, {Key[{1, 2}]}]").unwrap(),
      "<|3 -> 4|>"
    );
    assert_eq!(
      interpret("KeyDrop[<|Key[1] -> 2|>, Key[Key[1]]]").unwrap(),
      "<||>"
    );
    assert_eq!(
      interpret("KeyDrop[<|Key[1] -> 2|>, Key[1]]").unwrap(),
      "<|Key[1] -> 2|>"
    );
  }

  #[test]
  fn key_drop_rule_subjects() {
    assert_eq!(interpret("KeyDrop[1 -> 2, 1]").unwrap(), "<||>");
    assert_eq!(
      interpret("KeyDrop[{1 :> 2, 3 -> 4}, 1]").unwrap(),
      "<|3 -> 4|>"
    );
    // A later rule for a key overrides an earlier one, as in Association.
    assert_eq!(
      interpret("KeyDrop[{1 -> 2, 1 -> 3, 2 -> 4}, 2]").unwrap(),
      "<|1 -> 3|>"
    );
  }

  #[test]
  fn key_drop_threads_over_lists() {
    assert_eq!(interpret("KeyDrop[{}, 1]").unwrap(), "{}");
    assert_eq!(
      interpret("KeyDrop[{<|1 -> 2|>, <|1 -> 3, 2 -> 4|>}, {1}]").unwrap(),
      "{<||>, <|2 -> 4|>}"
    );
    assert_eq!(
      interpret("KeyDrop[{<|1 -> 2|>, 3 -> 4}, 1]").unwrap(),
      "{<||>, <|3 -> 4|>}"
    );
    assert_eq!(interpret("KeyDrop[{{1 -> 2}}, 1]").unwrap(), "{<||>}");
  }

  // An element that is no table is reported by itself.
  #[test]
  fn key_drop_invalid_element() {
    clear_state();
    let res = interpret_with_stdout("KeyDrop[{<|1 -> 2|>, 5}, 1]").unwrap();
    assert_eq!(res.result, "KeyDrop[{<|1 -> 2|>, 5}, 1]");
    assert_eq!(
      res.warnings,
      vec![
        "KeyDrop::invru: The argument 5 is not a valid Association or a list of rules."
      ]
    );
  }
}

mod key_sort {
  use super::*;

  #[test]
  fn string_keys() {
    assert_eq!(
      interpret("KeySort[<|c -> 3, a -> 1, b -> 2|>]").unwrap(),
      "<|a -> 1, b -> 2, c -> 3|>"
    );
  }

  #[test]
  fn integer_keys() {
    assert_eq!(
      interpret("KeySort[<|3 -> c, 1 -> a, 2 -> b|>]").unwrap(),
      "<|1 -> a, 2 -> b, 3 -> c|>"
    );
  }

  #[test]
  fn already_sorted() {
    assert_eq!(
      interpret("KeySort[<|a -> 1, b -> 2|>]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }

  // KeySort[assoc, p] orders the keys with the comparison function p.
  #[test]
  fn with_ordering_function() {
    assert_eq!(
      interpret("KeySort[<|3 -> a, 1 -> b, 2 -> c|>, Greater]").unwrap(),
      "<|3 -> a, 2 -> c, 1 -> b|>"
    );
    assert_eq!(
      interpret("KeySort[<|3 -> a, 1 -> b, 2 -> c|>, Less]").unwrap(),
      "<|1 -> b, 2 -> c, 3 -> a|>"
    );
    assert_eq!(
      interpret("KeySort[<|3 -> a, 1 -> b, 2 -> c|>, (#2 < #1 &)]").unwrap(),
      "<|3 -> a, 2 -> c, 1 -> b|>"
    );
    assert_eq!(
      interpret(
        r#"KeySort[<|"bb" -> 1, "a" -> 2, "ccc" -> 3|>, StringLength[#1] > StringLength[#2] &]"#
      )
      .unwrap(),
      "<|ccc -> 3, bb -> 1, a -> 2|>"
    );
    // Greater does not order strings, so nothing moves.
    assert_eq!(
      interpret(r#"KeySort[<|"b" -> 1, "a" -> 2, "c" -> 3|>, Greater]"#)
        .unwrap(),
      "<|b -> 1, a -> 2, c -> 3|>"
    );
  }
}

mod key_value_map {
  use super::*;

  #[test]
  fn named_function() {
    assert_eq!(
      interpret("KeyValueMap[f, <|a -> 1, b -> 2|>]").unwrap(),
      "{f[a, 1], f[b, 2]}"
    );
  }

  #[test]
  fn list_function() {
    assert_eq!(
      interpret("KeyValueMap[List, <|a -> 1, b -> 2|>]").unwrap(),
      "{{a, 1}, {b, 2}}"
    );
  }

  #[test]
  fn anonymous_function() {
    assert_eq!(
      interpret("KeyValueMap[#2 &, <|x -> 10, y -> 20|>]").unwrap(),
      "{10, 20}"
    );
  }

  // Operator form: KeyValueMap[f][assoc].
  #[test]
  fn operator_form() {
    assert_eq!(
      interpret("KeyValueMap[f][<|a -> 1, b -> 2|>]").unwrap(),
      "{f[a, 1], f[b, 2]}"
    );
  }
}

mod reverse_rule {
  use super::*;

  #[test]
  fn reverse_rule() {
    assert_eq!(interpret("Reverse[a -> b]").unwrap(), "b -> a");
  }

  #[test]
  fn reverse_rule_numeric() {
    assert_eq!(interpret("Reverse[1 -> 2]").unwrap(), "2 -> 1");
  }

  // Regression for #1438: RuleDelayed and other operator forms are compound
  // expressions, not atoms, so Reverse permutes their arguments.
  #[test]
  fn reverse_rule_delayed() {
    assert_eq!(interpret("Reverse[x :> y]").unwrap(), "y :> x");
    assert_eq!(interpret("Reverse[x_ :> f[x]]").unwrap(), "f[x] :> x_");
    assert_eq!(interpret("Head[Reverse[x :> y]]").unwrap(), "RuleDelayed");
  }

  #[test]
  fn reverse_operator_forms() {
    assert_eq!(interpret("Reverse[a^b]").unwrap(), "b^a");
    assert_eq!(interpret("Reverse[a < b]").unwrap(), "b < a");
    assert_eq!(interpret("Reverse[f[a][b, c]]").unwrap(), "f[a][c, b]");
  }

  // The rebuilt expression is evaluated, so Orderless heads re-sort —
  // except where a Hold attribute keeps the reversed parts as they are.
  #[test]
  fn reverse_reevaluates_result() {
    assert_eq!(interpret("Reverse[a + b + c]").unwrap(), "a + b + c");
    assert_eq!(interpret("Reverse[a b]").unwrap(), "a*b");
    assert_eq!(interpret("Reverse[{a + b}, 2]").unwrap(), "{a + b}");
    assert_eq!(
      interpret("Reverse[Hold[a + b, c], 2]").unwrap(),
      "Hold[b + a, c]"
    );
  }

  #[test]
  fn reverse_rules_at_levels() {
    assert_eq!(interpret("Reverse[x :> y, 1]").unwrap(), "y :> x");
    assert_eq!(interpret("Reverse[x -> y, 1]").unwrap(), "y -> x");
    assert_eq!(interpret("Reverse[{x :> y}, 2]").unwrap(), "{y :> x}");
    assert_eq!(
      interpret("Reverse[{x :> y, a -> b}, {1, 2}]").unwrap(),
      "{b -> a, y :> x}"
    );
  }
}

mod reverse_association {
  use super::*;

  #[test]
  fn reverse_association() {
    assert_eq!(
      interpret("Reverse[<|a -> 1, b -> 2, c -> 3|>]").unwrap(),
      "<|c -> 3, b -> 2, a -> 1|>"
    );
  }

  #[test]
  fn reverse_empty_association() {
    assert_eq!(interpret("Reverse[<||>]").unwrap(), "<||>");
  }

  #[test]
  fn reverse_single_element_association() {
    assert_eq!(interpret("Reverse[<|a -> 1|>]").unwrap(), "<|a -> 1|>");
  }
}

mod sort_association {
  use super::*;

  #[test]
  fn sort_association_by_values() {
    assert_eq!(
      interpret("Sort[<|c -> 3, a -> 1, b -> 2|>]").unwrap(),
      "<|a -> 1, b -> 2, c -> 3|>"
    );
  }

  #[test]
  fn sort_empty_association() {
    assert_eq!(interpret("Sort[<||>]").unwrap(), "<||>");
  }

  #[test]
  fn sort_by_association() {
    assert_eq!(
      interpret("SortBy[<|c -> 3, a -> 1, b -> 2|>, Identity]").unwrap(),
      "<|a -> 1, b -> 2, c -> 3|>"
    );
  }

  #[test]
  fn sort_by_association_descending() {
    assert_eq!(
      interpret("SortBy[<|c -> 3, a -> 1, b -> 2|>, Minus]").unwrap(),
      "<|c -> 3, b -> 2, a -> 1|>"
    );
  }
}

mod value_q {
  use super::*;

  #[test]
  fn value_q_defined() {
    assert_eq!(interpret("x = 5; ValueQ[x]").unwrap(), "True");
  }

  #[test]
  fn value_q_undefined() {
    assert_eq!(interpret("ValueQ[undefined]").unwrap(), "False");
  }

  #[test]
  fn value_q_cleared() {
    assert_eq!(interpret("x = 5; ClearAll[x]; ValueQ[x]").unwrap(), "False");
  }

  #[test]
  fn value_q_downvalue_match() {
    assert_eq!(
      interpret("Foo[x_Integer] := Mod[x, 2]; ValueQ[Foo[8]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn value_q_downvalue_nonmatching_args() {
    // wolframscript returns True whenever the head has any DownValues,
    // regardless of whether the specific argument matches a pattern.
    assert_eq!(
      interpret("Foo[x_Integer] := Mod[x, 2]; ValueQ[Foo[{a, b}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn value_q_undefined_head() {
    assert_eq!(interpret("ValueQ[Foo[1]]").unwrap(), "False");
  }

  #[test]
  fn value_q_specific_downvalue() {
    assert_eq!(
      interpret("Foo[5] = \"five\"; ValueQ[Foo[5]]").unwrap(),
      "True"
    );
  }
}

mod clear {
  use super::*;

  #[test]
  fn clear_variable() {
    assert_eq!(interpret("x = 5; Clear[x]; x").unwrap(), "x");
  }

  #[test]
  fn clear_function_definition() {
    assert_eq!(interpret("f[x_] := x^2; Clear[f]; f[3]").unwrap(), "f[3]");
  }

  #[test]
  fn clear_multiple() {
    assert_eq!(
      interpret("a = 1; b = 2; Clear[a, b]; {a, b}").unwrap(),
      "{a, b}"
    );
  }

  #[test]
  fn clear_preserves_others() {
    assert_eq!(
      interpret("a = 1; b = 2; Clear[a]; {a, b}").unwrap(),
      "{a, 2}"
    );
  }

  #[test]
  fn clear_preserves_attributes() {
    assert_eq!(
      interpret("ClearAll[g]; SetAttributes[g, Flat]; Clear[g]; Attributes[g]")
        .unwrap(),
      "{Flat}"
    );
  }

  #[test]
  fn clear_returns_null() {
    assert_eq!(interpret("x = 5; Clear[x]").unwrap(), "\0");
  }
}

mod clear_all {
  use super::*;

  #[test]
  fn clear_variable() {
    assert_eq!(interpret("x = 5; ClearAll[x]; x").unwrap(), "x");
  }

  #[test]
  fn clear_multiple() {
    assert_eq!(
      interpret("a = 1; b = 2; ClearAll[a, b]; {a, b}").unwrap(),
      "{a, b}"
    );
  }

  #[test]
  fn clear_preserves_others() {
    assert_eq!(
      interpret("a = 1; b = 2; ClearAll[a]; {a, b}").unwrap(),
      "{a, 2}"
    );
  }
}

mod multiline_association {
  use super::*;

  #[test]
  fn basic_multiline() {
    clear_state();
    assert_eq!(
      interpret("a = <|\n \"x\" -> 1,\n \"y\" -> 2\n|>\na").unwrap(),
      "<|x -> 1, y -> 2|>"
    );
  }

  #[test]
  fn multiline_with_print() {
    clear_state();
    let res = interpret_with_stdout(
      "coinWeights = <|\n \"1c\" -> 230,\n \"2c\" -> 306\n|>;\nPrint[coinWeights]",
    )
    .unwrap();
    assert_eq!(res.stdout.trim(), "<|1c -> 230, 2c -> 306|>");
    assert_eq!(res.result, "\0");
  }

  #[test]
  fn multiline_part_extraction() {
    clear_state();
    assert_eq!(
      interpret(
        "a = <|\n \"x\" -> 10,\n \"y\" -> 20,\n \"z\" -> 30\n|>\na[[\"y\"]]"
      )
      .unwrap(),
      "20"
    );
  }

  #[test]
  fn multiline_keys_values() {
    clear_state();
    assert_eq!(
      interpret("a = <|\n \"a\" -> 1,\n \"b\" -> 2\n|>\nKeys[a]").unwrap(),
      "{a, b}"
    );
  }

  #[test]
  fn nested_multiline() {
    clear_state();
    assert_eq!(
      interpret(
        "a = <|\"x\" -> <|\n \"nested\" -> 42\n|>|>\na[[\"x\"]][[\"nested\"]]"
      )
      .unwrap(),
      "42"
    );
  }

  #[test]
  fn multiline_many_entries() {
    clear_state();
    assert_eq!(
      interpret(
        "d = <|\n \"a\" -> 1,\n \"b\" -> 2,\n \"c\" -> 3,\n \"d\" -> 4,\n \"e\" -> 5\n|>\nLength[Keys[d]]"
      )
      .unwrap(),
      "5"
    );
  }
}

mod key {
  use super::*;

  #[test]
  fn wrong_argument_count() {
    for (code, n) in [("Key[]", 0), ("Key[1, 2]", 2)] {
      clear_state();
      let res = interpret_with_stdout(code).unwrap();
      assert_eq!(res.result, code);
      assert_eq!(
        res.warnings,
        vec![format!(
          "Key::argx: Key called with {n} arguments; 1 argument is expected."
        )]
      );
    }
  }

  #[test]
  fn basic_string_key() {
    assert_eq!(
      interpret("Key[\"a\"][<|\"a\" -> 1, \"b\" -> 2|>]").unwrap(),
      "1"
    );
  }

  #[test]
  fn integer_key() {
    assert_eq!(
      interpret("Key[2][<|1 -> \"a\", 2 -> \"b\"|>]").unwrap(),
      "b"
    );
  }

  #[test]
  fn missing_key() {
    assert_eq!(
      interpret("Key[\"missing\"][<|\"a\" -> 1|>]").unwrap(),
      "Missing[KeyAbsent, missing]"
    );
  }

  #[test]
  fn symbol_key() {
    assert_eq!(interpret("Key[x][<|x -> 42, y -> 99|>]").unwrap(), "42");
  }

  #[test]
  fn unevaluated_without_arg() {
    assert_eq!(interpret("Key[\"a\"]").unwrap(), "Key[a]");
  }

  #[test]
  fn non_association_arg() {
    assert_eq!(
      interpret("Key[\"a\"][{1, 2, 3}]").unwrap(),
      "Key[a][{1, 2, 3}]"
    );
  }

  #[test]
  fn last_key_in_association() {
    assert_eq!(
      interpret("Key[\"c\"][<|\"a\" -> 1, \"b\" -> 2, \"c\" -> 3|>]").unwrap(),
      "3"
    );
  }

  #[test]
  fn with_variable() {
    assert_eq!(
      interpret("assoc = <|\"x\" -> 10, \"y\" -> 20|>; Key[\"y\"][assoc]")
        .unwrap(),
      "20"
    );
  }
}

mod key_union {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("KeyUnion[{<|a -> 1, b -> 2|>, <|b -> 3, c -> 4|>}]").unwrap(),
      "{<|a -> 1, b -> 2, c -> Missing[KeyAbsent, c]|>, <|a -> Missing[KeyAbsent, a], b -> 3, c -> 4|>}"
    );
  }

  #[test]
  fn disjoint_keys() {
    assert_eq!(
      interpret("KeyUnion[{<|a -> 1|>, <|b -> 2|>}]").unwrap(),
      "{<|a -> 1, b -> Missing[KeyAbsent, b]|>, <|a -> Missing[KeyAbsent, a], b -> 2|>}"
    );
  }

  #[test]
  fn identical_keys() {
    assert_eq!(
      interpret("KeyUnion[{<|a -> 1|>, <|a -> 2|>}]").unwrap(),
      "{<|a -> 1|>, <|a -> 2|>}"
    );
  }
}

mod key_intersection {
  use super::*;

  #[test]
  fn keeps_only_common_keys() {
    // Each association is restricted to the keys common to all, with its own
    // values.
    assert_eq!(
      interpret("KeyIntersection[{<|a -> 1, b -> 2|>, <|b -> 3, c -> 4|>}]")
        .unwrap(),
      "{<|b -> 2|>, <|b -> 3|>}"
    );
  }

  #[test]
  fn single_association_unchanged() {
    assert_eq!(
      interpret("KeyIntersection[{<|a -> 1, b -> 2|>}]").unwrap(),
      "{<|a -> 1, b -> 2|>}"
    );
  }

  #[test]
  fn no_common_keys_gives_empty_associations() {
    assert_eq!(
      interpret("KeyIntersection[{<|a -> 1|>, <|b -> 2|>}]").unwrap(),
      "{<||>, <||>}"
    );
  }

  #[test]
  fn common_keys_ordered_by_first_association() {
    // The key order follows the first association and is applied to all.
    assert_eq!(
      interpret("KeyIntersection[{<|b -> 1, a -> 2|>, <|a -> 3, b -> 4|>}]")
        .unwrap(),
      "{<|b -> 1, a -> 2|>, <|b -> 4, a -> 3|>}"
    );
  }

  #[test]
  fn non_list_argument_stays_unevaluated() {
    assert_eq!(
      interpret("KeyIntersection[5]").unwrap(),
      "KeyIntersection[5]"
    );
  }
}

mod key_complement {
  use super::*;

  #[test]
  fn first_keys_absent_from_the_rest() {
    assert_eq!(
      interpret(
        "KeyComplement[{<|a -> 1, b -> 2, c -> 5|>, <|b -> 3|>, <|c -> 4|>}]"
      )
      .unwrap(),
      "<|a -> 1|>"
    );
  }

  #[test]
  fn single_association_unchanged() {
    assert_eq!(
      interpret("KeyComplement[{<|a -> 1, b -> 2|>}]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }

  #[test]
  fn all_keys_removed_gives_empty_association() {
    assert_eq!(
      interpret("KeyComplement[{<|a -> 1|>, <|a -> 9|>}]").unwrap(),
      "<||>"
    );
  }

  #[test]
  fn non_list_argument_stays_unevaluated() {
    assert_eq!(interpret("KeyComplement[5]").unwrap(), "KeyComplement[5]");
  }
}

mod association_list_operations {
  use super::*;

  #[test]
  fn append_to_association() {
    assert_eq!(
      interpret("Append[<|a -> 1, b -> 2|>, c -> 3]").unwrap(),
      "<|a -> 1, b -> 2, c -> 3|>"
    );
  }

  #[test]
  fn append_to_empty_association() {
    assert_eq!(interpret("Append[<||>, a -> 1]").unwrap(), "<|a -> 1|>");
  }

  #[test]
  fn prepend_to_association() {
    assert_eq!(
      interpret("Prepend[<|a -> 1, b -> 2|>, c -> 3]").unwrap(),
      "<|c -> 3, a -> 1, b -> 2|>"
    );
  }

  #[test]
  fn append_duplicate_key() {
    // Appending with existing key removes old entry, adds new at end
    assert_eq!(
      interpret("Append[<|a -> 1, b -> 2|>, a -> 10]").unwrap(),
      "<|b -> 2, a -> 10|>"
    );
  }

  #[test]
  fn prepend_duplicate_key() {
    // Prepending with existing key removes old entry, adds new at front
    assert_eq!(
      interpret("Prepend[<|a -> 1, b -> 2|>, a -> 10]").unwrap(),
      "<|a -> 10, b -> 2|>"
    );
  }

  #[test]
  fn join_two_associations() {
    assert_eq!(
      interpret("Join[<|a -> 1|>, <|b -> 2|>]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }

  #[test]
  fn join_three_associations() {
    assert_eq!(
      interpret("Join[<|a -> 1|>, <|b -> 2|>, <|c -> 3|>]").unwrap(),
      "<|a -> 1, b -> 2, c -> 3|>"
    );
  }

  #[test]
  fn join_associations_duplicate_keys() {
    // Later values should override earlier ones for the same key
    assert_eq!(
      interpret("Join[<|a -> 1, b -> 2|>, <|b -> 3, c -> 4|>]").unwrap(),
      "<|a -> 1, b -> 3, c -> 4|>"
    );
    assert_eq!(
      interpret("Join[<|a -> 1, b -> 2|>, <|a -> 10|>]").unwrap(),
      "<|a -> 10, b -> 2|>"
    );
  }

  #[test]
  fn select_from_association() {
    assert_eq!(
      interpret("Select[<|a -> 1, b -> 2, c -> 3|>, (# > 1) &]").unwrap(),
      "<|b -> 2, c -> 3|>"
    );
  }

  #[test]
  fn select_none_from_association() {
    assert_eq!(
      interpret("Select[<|a -> 1, b -> 2|>, (# > 10) &]").unwrap(),
      "<||>"
    );
  }

  #[test]
  fn select_with_limit_from_association() {
    assert_eq!(
      interpret("Select[<|a -> 1, b -> 2, c -> 3|>, (# > 0) &, 2]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }

  #[test]
  fn association_constructor_from_list() {
    assert_eq!(
      interpret("Association[{a -> 1, b -> 2}]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }

  #[test]
  fn association_constructor_from_rules() {
    assert_eq!(
      interpret("Association[a -> 1, b -> 2]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }

  #[test]
  fn association_constructor_empty_list() {
    assert_eq!(interpret("Association[{}]").unwrap(), "<||>");
  }

  #[test]
  fn association_constructor_from_evaluated_argument() {
    // Association evaluates its argument to normalize it: a Table/Map that
    // produces a list of rules builds the association.
    assert_eq!(
      interpret("Association[Table[i -> i^2, {i, 3}]]").unwrap(),
      "<|1 -> 1, 2 -> 4, 3 -> 9|>"
    );
    assert_eq!(
      interpret("Association[Map[# -> #^2 &, {1, 2, 3}]]").unwrap(),
      "<|1 -> 1, 2 -> 4, 3 -> 9|>"
    );
  }

  #[test]
  fn association_constructor_keeps_held_form_when_not_rules() {
    // If the evaluated argument is not a valid association structure, the
    // original held form is preserved (HoldAllComplete).
    assert_eq!(
      interpret("Association[Range[3]]").unwrap(),
      "Association[Range[3]]"
    );
    assert_eq!(interpret("Association[x]").unwrap(), "Association[x]");
  }

  #[test]
  fn association_splices_nested_associations() {
    // Inner Association arguments have their pairs spliced into the outer one,
    // matching Wolfram: Association[a -> 1, Association[b -> 2]] -> <|a -> 1, b -> 2|>.
    assert_eq!(
      interpret("Association[a -> 1, Association[b -> 2, c -> 3], d -> 4]")
        .unwrap(),
      "<|a -> 1, b -> 2, c -> 3, d -> 4|>"
    );
  }

  #[test]
  fn association_with_nested_value_preserves_inner() {
    // A nested association as a rule's *value* is preserved as a value
    // (not spliced).
    assert_eq!(
      interpret(
        "Association[a -> x, b -> y, c -> Association[d -> t, Association[e -> u]]]"
      )
      .unwrap(),
      "<|a -> x, b -> y, c -> <|d -> t, e -> u|>|>"
    );
  }

  #[test]
  fn association_literal_accepts_rule_delayed() {
    // `:>` is valid inside <|...|>; AssociationQ recognizes it as an association.
    assert_eq!(
      interpret("AssociationQ[<|a -> 1, b :> 2|>]").unwrap(),
      "True"
    );
  }

  #[test]
  fn association_literal_non_rule_items_parse() {
    // <|a, b|> parses as Association[a, b] (bare-symbol args, not rules);
    // AssociationQ returns False because it isn't a well-formed association.
    assert_eq!(interpret("AssociationQ[<|a, b|>]").unwrap(), "False");
  }

  #[test]
  fn take_from_association() {
    assert_eq!(
      interpret("Take[<|a -> 1, b -> 2, c -> 3|>, 2]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }

  #[test]
  fn take_negative_from_association() {
    assert_eq!(
      interpret("Take[<|a -> 1, b -> 2, c -> 3|>, -1]").unwrap(),
      "<|c -> 3|>"
    );
  }

  #[test]
  fn first_of_association() {
    assert_eq!(interpret("First[<|a -> 1, b -> 2, c -> 3|>]").unwrap(), "1");
  }

  #[test]
  fn last_of_association() {
    assert_eq!(interpret("Last[<|a -> 1, b -> 2, c -> 3|>]").unwrap(), "3");
  }

  #[test]
  fn drop_from_association() {
    assert_eq!(
      interpret("Drop[<|a -> 1, b -> 2, c -> 3|>, 1]").unwrap(),
      "<|b -> 2, c -> 3|>"
    );
  }

  #[test]
  fn drop_negative_from_association() {
    assert_eq!(
      interpret("Drop[<|a -> 1, b -> 2, c -> 3|>, -1]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }
}

mod member_q_association {
  use super::*;

  #[test]
  fn member_q_value_present() {
    assert_eq!(interpret("MemberQ[<|a -> 1, b -> 2|>, 2]").unwrap(), "True");
  }

  #[test]
  fn member_q_key_not_checked() {
    assert_eq!(
      interpret("MemberQ[<|a -> 1, b -> 2|>, a]").unwrap(),
      "False"
    );
  }

  #[test]
  fn member_q_value_absent() {
    assert_eq!(
      interpret("MemberQ[<|a -> 1, b -> 2|>, 3]").unwrap(),
      "False"
    );
  }
}

mod count_association {
  use super::*;

  #[test]
  fn count_matching_values() {
    assert_eq!(
      interpret("Count[<|a -> 1, b -> 2, c -> 1|>, 1]").unwrap(),
      "2"
    );
  }

  #[test]
  fn count_no_matches() {
    assert_eq!(interpret("Count[<|a -> 1, b -> 2|>, 3]").unwrap(), "0");
  }
}

mod aggregate_association {
  use super::*;

  #[test]
  fn total_association() {
    assert_eq!(interpret("Total[<|a -> 1, b -> 2, c -> 3|>]").unwrap(), "6");
  }

  #[test]
  fn mean_association() {
    assert_eq!(interpret("Mean[<|a -> 1, b -> 2, c -> 3|>]").unwrap(), "2");
  }

  #[test]
  fn min_association() {
    assert_eq!(interpret("Min[<|a -> 1, b -> 2, c -> 3|>]").unwrap(), "1");
  }

  #[test]
  fn max_association() {
    assert_eq!(interpret("Max[<|a -> 1, b -> 2, c -> 3|>]").unwrap(), "3");
  }
}

mod catenate_association {
  use super::*;

  #[test]
  fn catenate_associations() {
    assert_eq!(
      interpret("Catenate[{<|a -> 1|>, <|b -> 2|>}]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn catenate_mixed_lists_and_associations() {
    assert_eq!(
      interpret("Catenate[{{1, 2}, <|a -> 3|>}]").unwrap(),
      "{1, 2, 3}"
    );
  }
}

mod apply_association {
  use super::*;

  #[test]
  fn apply_plus_to_association() {
    assert_eq!(
      interpret("Apply[Plus, <|a -> 1, b -> 2, c -> 3|>]").unwrap(),
      "6"
    );
  }

  #[test]
  fn apply_f_to_association() {
    assert_eq!(
      interpret("Apply[f, <|a -> 1, b -> 2|>]").unwrap(),
      "f[1, 2]"
    );
  }
}

mod association_thread_rule_form {
  use super::*;

  #[test]
  fn association_thread_rule_form() {
    assert_eq!(
      interpret("AssociationThread[{a, b, c} -> {1, 2, 3}]").unwrap(),
      "<|a -> 1, b -> 2, c -> 3|>"
    );
  }
}

mod lookup {
  use super::*;

  #[test]
  fn lookup_in_a_list_of_rules() {
    // Regression: a list of rules was threaded over rule by rule
    // (`Lookup::invrl` for each) instead of being searched as one table.
    assert_eq!(interpret("Lookup[{a -> 1, b -> 2}, b]").unwrap(), "2");
    assert_eq!(interpret("Lookup[{a -> {1, 2}}, a, {}]").unwrap(), "{1, 2}");
    assert_eq!(interpret("Lookup[{a -> 1, b :> 2 + 3}, b]").unwrap(), "5");
    assert_eq!(interpret("Lookup[{a -> 1}, c, 0]").unwrap(), "0");
    assert_eq!(
      interpret("Lookup[{a -> 1}, c]").unwrap(),
      "Missing[KeyAbsent, c]"
    );
    assert_eq!(
      interpret("Lookup[{a -> 1, b -> 2, c -> 3}, {c, a}]").unwrap(),
      "{3, 1}"
    );
    // Lists of rule lists still thread.
    assert_eq!(
      interpret("Lookup[{{a -> 1}, {a -> 2}}, a]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret(
        "Lookup[Options[Graphics[{}, Epilog -> {Red}], Epilog], Epilog]"
      )
      .unwrap(),
      "{RGBColor[1, 0, 0]}"
    );
  }

  #[test]
  fn lookup_threads_over_list_of_associations() {
    assert_eq!(
      interpret("Lookup[{<|a -> 1, b -> 2|>, <|a -> 3, c -> 4|>}, a]").unwrap(),
      "{1, 3}"
    );
  }

  #[test]
  fn lookup_threads_with_default() {
    assert_eq!(
      interpret(r#"Lookup[{<|a -> 1|>, <|b -> 2|>}, a, "miss"]"#).unwrap(),
      "{1, miss}"
    );
  }

  #[test]
  fn lookup_list_of_keys() {
    assert_eq!(
      interpret("Lookup[<|a -> 1, b -> 2, c -> 3|>, {a, b}]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn lookup_list_of_keys_with_missing() {
    assert_eq!(
      interpret("Lookup[<|a -> 1, b -> 2, c -> 3|>, {b, c, d}]").unwrap(),
      "{2, 3, Missing[KeyAbsent, d]}"
    );
  }

  #[test]
  fn lookup_list_of_keys_with_default() {
    assert_eq!(
      interpret(r#"Lookup[<|a -> 1, b -> 2, c -> 3|>, {a, d}, "missing"]"#)
        .unwrap(),
      "{1, missing}"
    );
  }

  #[test]
  fn lookup_single_key_still_works() {
    assert_eq!(interpret("Lookup[<|a -> 1, b -> 2|>, a]").unwrap(), "1");
  }

  #[test]
  fn lookup_single_key_missing() {
    assert_eq!(
      interpret("Lookup[<|a -> 1, b -> 2|>, c]").unwrap(),
      "Missing[KeyAbsent, c]"
    );
  }

  #[test]
  fn lookup_single_key_with_default() {
    assert_eq!(
      interpret(r#"Lookup[<|a -> 1, b -> 2|>, c, "default"]"#).unwrap(),
      "default"
    );
  }

  // Operator form: Lookup[key][assoc].
  #[test]
  fn lookup_operator_form() {
    assert_eq!(interpret("Lookup[a][<|a -> 1, b -> 2|>]").unwrap(), "1");
    assert_eq!(
      interpret("Lookup[c][<|a -> 1, b -> 2|>]").unwrap(),
      "Missing[KeyAbsent, c]"
    );
  }

  #[test]
  fn lookup_operator_form_key_list() {
    assert_eq!(
      interpret("Lookup[{a, c}][<|a -> 1, b -> 2|>]").unwrap(),
      "{1, Missing[KeyAbsent, c]}"
    );
  }

  #[test]
  fn lookup_operator_stays_inert() {
    assert_eq!(interpret("Lookup[a]").unwrap(), "Lookup[a]");
  }

  // Regression (#3545): Lookup strips one level of Key, the only way to
  // name a key that is itself a list.
  #[test]
  fn lookup_strips_key() {
    assert_eq!(
      interpret("Lookup[<|{1, 2} -> 5|>, Key[{1, 2}], 0]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("Lookup[<|{1, 2} -> 5|>, Key[{1, 2}]]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret(r#"Lookup[<|"k" -> 6|>, Key["k"], 0]"#).unwrap(),
      "6"
    );
    assert_eq!(interpret("Lookup[{1 -> 2}, Key[1]]").unwrap(), "2");
    assert_eq!(
      interpret("Lookup[{<|1 -> 2|>, <|1 -> 3|>}, Key[1]]").unwrap(),
      "{2, 3}"
    );
  }

  #[test]
  fn lookup_strips_key_inside_key_list() {
    assert_eq!(
      interpret("Lookup[<|{1, 2} -> 5, 3 -> 6|>, {Key[{1, 2}], 3}, 0]")
        .unwrap(),
      "{5, 6}"
    );
    assert_eq!(
      interpret("Lookup[<|1 -> 2|>, {Key[1], Key[{5}]}]").unwrap(),
      "{2, Missing[KeyAbsent, {5}]}"
    );
  }

  // The Missing names the stripped key.
  #[test]
  fn lookup_missing_key_names_stripped_key() {
    assert_eq!(
      interpret("Lookup[<|1 -> 2|>, Key[5]]").unwrap(),
      "Missing[KeyAbsent, 5]"
    );
  }

  // Only one level is stripped.
  #[test]
  fn lookup_strips_only_one_key_level() {
    assert_eq!(
      interpret("Lookup[<|Key[1] -> 7|>, Key[Key[1]], 0]").unwrap(),
      "7"
    );
    assert_eq!(
      interpret("Lookup[<|Key[1] -> 7|>, Key[1], 0]").unwrap(),
      "0"
    );
  }
}

mod stored_value_access {
  use super::*;

  // Regression: variables bound to associations used to store their values
  // as strings, so every `h[key]` access re-parsed the value with the full
  // parser. On a value this size that took ~10 s per access in debug builds
  // (io::root_mdst::mdst_th2d_histogram hit the 20 s test timeout). Values
  // are stored structurally now; this must stay effectively instant.
  #[test]
  fn large_association_value_lookup_is_structural() {
    assert_eq!(
      interpret(
        r#"h = <|"bins" -> Table[1., {300}, {100}]|>; {Length[h["bins"]], Total[h["bins"], 2]}"#
      )
      .unwrap(),
      "{300, 30000.}"
    );
  }

  // A stored value that evaluates to itself and mentions only protected
  // symbols is not evaluated again after an assignment to an unrelated
  // variable: reading a 100×100 table of radicals in a loop that assigns
  // took ~0.13 s per read in debug builds.
  #[test]
  fn protected_only_fixed_point_survives_assignments() {
    assert_eq!(
      interpret(
        "Z = Table[Sqrt[i] + Log[j], {i, 100}, {j, 100}]; Do[x = i; Z, {i, 300}]; {x, Z[[2, 3]]}"
      )
      .unwrap(),
      "{300, Sqrt[2] + Log[3]}"
    );
  }

  // ...but one mentioning an unprotected symbol sees its new value, and a
  // protected one changed after Unprotect is seen too.
  #[test]
  fn fixed_point_reuse_tracks_mentioned_symbols() {
    assert_eq!(
      interpret("W = Table[Sqrt[i] + k, {i, 300}]; W; k = 5; W[[1 ;; 2]]")
        .unwrap(),
      "{6, 5 + Sqrt[2]}"
    );
    assert_eq!(
      interpret(
        "Z = Table[g[i], {i, 300}]; Protect[g]; Z; Unprotect[g]; g = h; Protect[g]; Z[[1 ;; 2]]"
      )
      .unwrap(),
      "{h[1], h[2]}"
    );
  }
}

mod cases {
  use super::super::case_helpers::assert_case;

  #[test]
  fn association() {
    assert_case(
      r#"Head[<|a -> x, b -> y, c -> z|>]; <|a -> x, b -> y|>; Association[{a -> x^2, b -> y}]"#,
      r#"<|a -> x^2, b -> y|>"#,
    );
  }
  #[test]
  fn association_literal() {
    assert_case(
      r#"Head[<|a -> x, b -> y, c -> z|>]; <|a -> x, b -> y|>; Association[{a -> x^2, b -> y}]; <|a -> x, b -> y, <|a -> z, d -> t|>|>"#,
      r#"<|a -> z, b -> y, d -> t|>"#,
    );
  }
  #[test]
  fn association_q_1() {
    assert_case(r#"AssociationQ[<|a -> 1, b :> 2|>]"#, r#"True"#);
  }
  #[test]
  fn association_q_2() {
    assert_case(
      r#"AssociationQ[<|a -> 1, b :> 2|>]; AssociationQ[<|a, b|>]"#,
      r#"False"#,
    );
  }
  #[test]
  fn keys_1() {
    assert_case(r#"Keys[<|a -> x, b -> y|>]"#, r#"{a, b}"#);
  }
  #[test]
  fn keys_2() {
    assert_case(
      r#"Keys[<|a -> x, b -> y|>]; Keys[{a -> x, b -> y}]"#,
      r#"{a, b}"#,
    );
  }
  #[test]
  fn keys_3() {
    assert_case(
      r#"Keys[<|a -> x, b -> y|>]; Keys[{a -> x, b -> y}]; Keys[{<|a -> x, b -> y|>, {w -> z, {}}}]"#,
      r#"{{a, b}, {w, {}}}"#,
    );
  }
  #[test]
  fn keys_4() {
    assert_case(
      r#"Keys[<|a -> x, b -> y|>]; Keys[{a -> x, b -> y}]; Keys[{<|a -> x, b -> y|>, {w -> z, {}}}]; Keys[{c -> z, b -> y, a -> x}]"#,
      r#"{c, b, a}"#,
    );
  }
  #[test]
  fn values_1() {
    assert_case(r#"Values[<|a -> x, b -> y|>]"#, r#"{x, y}"#);
  }
  #[test]
  fn values_2() {
    assert_case(
      r#"Values[<|a -> x, b -> y|>]; Values[{a -> x, b -> y}]"#,
      r#"{x, y}"#,
    );
  }
  #[test]
  fn values_3() {
    assert_case(
      r#"Values[<|a -> x, b -> y|>]; Values[{a -> x, b -> y}]; Values[{<|a -> x, b -> y|>, {c -> z, {}}}]"#,
      r#"{{x, y}, {z, {}}}"#,
    );
  }
  #[test]
  fn values_4() {
    assert_case(
      r#"Values[<|a -> x, b -> y|>]; Values[{a -> x, b -> y}]; Values[{<|a -> x, b -> y|>, {c -> z, {}}}]; Values[{c -> z, b -> y, a -> x}]"#,
      r#"{z, y, x}"#,
    );
  }
}

mod query {
  use super::*;

  #[test]
  fn descending_operators() {
    // All maps the rest of the spec over elements
    assert_eq!(
      interpret(
        "Query[All, \"a\"][{<|\"a\" -> 1, \"b\" -> 2|>, <|\"a\" -> 3, \"b\" -> 4|>}]"
      )
      .unwrap(),
      "{1, 3}"
    );
    // Keys and parts descend
    assert_eq!(
      interpret("Query[\"a\"][<|\"a\" -> 1, \"b\" -> 2|>]").unwrap(),
      "1"
    );
    assert_eq!(interpret("Query[2][{10, 20, 30}]").unwrap(), "20");
    assert_eq!(
      interpret("Query[\"a\", 2][<|\"a\" -> {10, 20}|>]").unwrap(),
      "20"
    );
    assert_eq!(
      interpret(
        "Query[All, \"a\", 2][{<|\"a\" -> {1, 2}|>, <|\"a\" -> {3, 4}|>}]"
      )
      .unwrap(),
      "{2, 4}"
    );
    // List operators filter/sort/take at their level, then the rest
    // maps over survivors
    assert_eq!(
      interpret("Query[Select[#[\"a\"] > 1 &], \"a\"][{<|\"a\" -> 1|>, <|\"a\" -> 3|>, <|\"a\" -> 5|>}]").unwrap(),
      "{3, 5}"
    );
    assert_eq!(
      interpret(
        "Query[SortBy[#[\"a\"] &], \"a\"][{<|\"a\" -> 3|>, <|\"a\" -> 1|>}]"
      )
      .unwrap(),
      "{1, 3}"
    );
    assert_eq!(
      interpret("Query[TakeLargest[2]][{5, 8, 6, 7}]").unwrap(),
      "{8, 7}"
    );
  }

  #[test]
  fn ascending_operators() {
    // Functions apply on the way up, after deeper levels
    assert_eq!(
      interpret("Query[Total, \"a\"][{<|\"a\" -> 1|>, <|\"a\" -> 3|>}]")
        .unwrap(),
      "4"
    );
    assert_eq!(
      interpret("Query[Mean, \"a\"][{<|\"a\" -> 1|>, <|\"a\" -> 3|>}]")
        .unwrap(),
      "2"
    );
    assert_eq!(interpret("Query[Total][{1, 2, 3}]").unwrap(), "6");
    assert_eq!(
      interpret("Query[All, Total][{{1, 2}, {3, 4}}]").unwrap(),
      "{3, 7}"
    );
    assert_eq!(
      interpret("Query[All, All, f][{{1, 2}, {3, 4}}]").unwrap(),
      "{{f[1], f[2]}, {f[3], f[4]}}"
    );
  }

  // Query[All, op] over an association maps op over the values, keeping the
  // keys and the association structure.
  #[test]
  fn all_over_association_values() {
    assert_eq!(
      interpret("Query[All, Total][<|\"x\" -> {1, 2}, \"y\" -> {3, 4}|>]")
        .unwrap(),
      "<|x -> 3, y -> 7|>"
    );
    assert_eq!(
      interpret("Query[All, f][<|\"x\" -> 1, \"y\" -> 2|>]").unwrap(),
      "<|x -> f[1], y -> f[2]|>"
    );
    assert_eq!(
      interpret("Query[All, Mean][<|\"x\" -> {1, 2, 3}, \"y\" -> {4, 5, 6}|>]")
        .unwrap(),
      "<|x -> 2, y -> 5|>"
    );
    // A single descending operator still collapses the whole association.
    assert_eq!(
      interpret("Query[Total][<|\"a\" -> 1, \"b\" -> 2|>]").unwrap(),
      "3"
    );
  }

  #[test]
  fn identity_and_missing() {
    assert_eq!(interpret("Query[All][{1, 2, 3}]").unwrap(), "{1, 2, 3}");
    assert_eq!(
      interpret("Query[\"x\"][<|\"a\" -> 1|>]").unwrap(),
      "Missing[KeyAbsent, x]"
    );
  }

  // A list operator picks several parts at its level, keeping the container
  // type: a sub-association for association data, a list for list data.
  #[test]
  fn list_spec_over_an_association_keeps_the_keys() {
    assert_eq!(
      interpret(
        "Query[{\"a\", \"b\"}][<|\"a\" -> 1, \"b\" -> 2, \"c\" -> 3|>]"
      )
      .unwrap(),
      "<|a -> 1, b -> 2|>"
    );
    // The requested order wins over the association's own order.
    assert_eq!(
      interpret(
        "Query[{\"c\", \"a\"}][<|\"a\" -> 1, \"b\" -> 2, \"c\" -> 3|>]"
      )
      .unwrap(),
      "<|c -> 3, a -> 1|>"
    );
    // Integers name positions rather than keys, negatives count from the end.
    assert_eq!(
      interpret("Query[{1, 3}][<|\"a\" -> 1, \"b\" -> 2, \"c\" -> 3|>]")
        .unwrap(),
      "<|a -> 1, c -> 3|>"
    );
    assert_eq!(
      interpret("Query[{-1}][<|\"a\" -> 1, \"b\" -> 2|>]").unwrap(),
      "<|b -> 2|>"
    );
    // A repeated key does not repeat the entry.
    assert_eq!(
      interpret("Query[{\"a\", \"a\"}][<|\"a\" -> 1|>]").unwrap(),
      "<|a -> 1|>"
    );
    assert_eq!(interpret("Query[{}][<|\"a\" -> 1|>]").unwrap(), "<||>");
  }

  #[test]
  fn list_spec_over_a_list_picks_positions() {
    assert_eq!(interpret("Query[{2, 1}][{a, b, c}]").unwrap(), "{b, a}");
    assert_eq!(interpret("Query[{-1}][{a, b, c}]").unwrap(), "{c}");
    // Unlike keys, repeated positions do repeat.
    assert_eq!(interpret("Query[{1, 1}][{a, b}]").unwrap(), "{a, a}");
    assert_eq!(interpret("Query[{}][{a, b}]").unwrap(), "{}");
  }

  // Query is lenient where Part would report partw/pspec1.
  #[test]
  fn list_spec_leaves_missing_in_place() {
    assert_eq!(
      interpret("Query[{\"z\"}][<|\"a\" -> 1|>]").unwrap(),
      "<|z -> Missing[KeyAbsent, z]|>"
    );
    assert_eq!(
      interpret("Query[{5}][{a, b}]").unwrap(),
      "{Missing[PartAbsent, 5]}"
    );
    assert_eq!(
      interpret("Query[{\"a\"}][{1, 2, 3}]").unwrap(),
      "{Missing[PartInvalid, a]}"
    );
    // An out-of-range position on an association fails the whole query
    // instead, reporting the spec as a whole.
    assert_eq!(
      interpret("Query[{5}][<|\"a\" -> 1|>]").unwrap(),
      "Missing[PartAbsent, {5}]"
    );
  }

  // The Missing tags are strings, not symbols — visible only in InputForm,
  // which is what wolframscript prints.
  #[test]
  fn missing_tags_are_strings() {
    assert_eq!(
      interpret("ToString[Query[{\"z\"}][<|\"a\" -> 1|>], InputForm]").unwrap(),
      "<|\"z\" -> Missing[\"KeyAbsent\", \"z\"]|>"
    );
    assert_eq!(
      interpret("ToString[Query[{5}][{a, b}], InputForm]").unwrap(),
      "{Missing[\"PartAbsent\", 5]}"
    );
    assert_eq!(
      interpret("ToString[Query[{\"a\"}][{1, 2, 3}], InputForm]").unwrap(),
      "{Missing[\"PartInvalid\", \"a\"]}"
    );
    assert_eq!(
      interpret("ToString[Query[{5}][<|\"a\" -> 1|>], InputForm]").unwrap(),
      "Missing[\"PartAbsent\", {5}]"
    );
  }

  #[test]
  fn list_spec_queries_on_into_the_selected_parts() {
    assert_eq!(
      interpret(
        "Query[{1, 2}, \"a\"][{<|\"a\" -> 1|>, <|\"a\" -> 2|>, <|\"a\" -> 3|>}]"
      )
      .unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("Query[{\"a\"}, \"x\"][<|\"a\" -> <|\"x\" -> 9|>|>]").unwrap(),
      "<|a -> 9|>"
    );
  }
}

mod part_on_associations {
  use super::*;

  #[test]
  fn part_string_key_lookup() {
    assert_eq!(interpret(r#"<|"a" -> 1, "b" -> 2|>[["b"]]"#).unwrap(), "2");
  }

  #[test]
  fn part_string_key_absent_returns_missing() {
    // wolframscript returns Missing[KeyAbsent, key] silently (no message)
    assert_eq!(
      interpret(r#"<|"b" -> 1|>[["a"]]"#).unwrap(),
      "Missing[KeyAbsent, a]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "expected no messages, got {msgs:?}");
  }

  #[test]
  fn part_string_key_does_not_match_symbol_key() {
    assert_eq!(
      interpret(r#"<|a -> 1|>[["a"]]"#).unwrap(),
      "Missing[KeyAbsent, a]"
    );
  }

  #[test]
  fn part_symbol_index_emits_pkspec1() {
    // A bare symbol is not a valid association part spec — pkspec1 +
    // unevaluated (it does NOT match a symbol key; that needs Key[...])
    assert_eq!(interpret("<|x -> 1|>[[x]]").unwrap(), "<|x -> 1|>[[x]]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Part::pkspec1: The expression x cannot be used as a part specification."
      )),
      "expected Part::pkspec1 message, got {msgs:?}"
    );
  }

  #[test]
  fn part_key_wrapper_matches_any_key() {
    assert_eq!(interpret("<|x -> 1|>[[Key[x]]]").unwrap(), "1");
    assert_eq!(interpret(r#"<|"a" -> 1|>[[Key["a"]]]"#).unwrap(), "1");
  }

  #[test]
  fn part_key_wrapper_absent_returns_missing() {
    // The Missing token carries the whole Key[...] wrapper
    assert_eq!(
      interpret(r#"<|"b" -> 1|>[[Key["a"]]]"#).unwrap(),
      "Missing[KeyAbsent, Key[a]]"
    );
  }

  #[test]
  fn part_span_returns_sub_association() {
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2, "c" -> 3|>[[1 ;; 2]]"#).unwrap(),
      "<|a -> 1, b -> 2|>"
    );
    // Negative step reverses the entries
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2, "c" -> 3|>[[3 ;; 1 ;; -1]]"#).unwrap(),
      "<|c -> 3, b -> 2, a -> 1|>"
    );
  }

  #[test]
  fn part_list_index_returns_sub_association() {
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2, "c" -> 3|>[[{1, 3}]]"#).unwrap(),
      "<|a -> 1, c -> 3|>"
    );
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2, "c" -> 3|>[[{"a", "c"}]]"#).unwrap(),
      "<|a -> 1, c -> 3|>"
    );
  }

  #[test]
  fn part_list_index_absent_key_keeps_missing_entry() {
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2|>[[{"a", "zz"}]]"#).unwrap(),
      "<|a -> 1, zz -> Missing[KeyAbsent, zz]|>"
    );
  }

  #[test]
  fn part_positional_out_of_bounds_emits_partw() {
    assert_eq!(
      interpret(r#"<|"a" -> 1|>[[5]]"#).unwrap(),
      "<|a -> 1|>[[5]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(
        |m| m.contains("Part::partw: Part 5 of <|a -> 1|> does not exist.")
      ),
      "expected Part::partw message, got {msgs:?}"
    );
  }

  #[test]
  fn part_negative_index_counts_from_end() {
    assert_eq!(
      interpret(r#"<|"a" -> 1, "b" -> 2, "c" -> 3|>[[-1]]"#).unwrap(),
      "3"
    );
  }
}

mod invalid_subject_messages {
  use super::*;

  #[test]
  fn invrl_family_emits_message_and_returns_unevaluated() {
    // Regression: Keys/Values/Lookup/KeyTake/KeyDrop/KeySort raised
    // hard errors for invalid subjects
    for (input, func) in [
      ("Keys[x]", "Keys"),
      ("Values[x]", "Values"),
      ("KeySort[x]", "KeySort"),
    ] {
      assert_eq!(interpret(input).unwrap(), input);
      let msgs = woxi::get_captured_messages_raw();
      let expected = format!(
        "{func}::invrl: The argument x is not a valid Association or a list of rules."
      );
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?}, got {msgs:?}"
      );
    }
    assert_eq!(interpret("Lookup[x, a]").unwrap(), "Lookup[x, a]");
    assert_eq!(interpret("KeyTake[x, {a}]").unwrap(), "KeyTake[x, {a}]");
    assert_eq!(interpret("KeyDrop[x, {a}]").unwrap(), "KeyDrop[x, {a}]");
    // Non-List heads are invalid subjects too
    assert_eq!(
      interpret("Keys[f[a -> 1, b -> 2]]").unwrap(),
      "Keys[f[a -> 1, b -> 2]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Keys::invrl: The argument f[a -> 1, b -> 2] is not a valid Association or a list of rules."
      )),
      "expected invrl message for general head, got {msgs:?}"
    );
  }

  #[test]
  fn function_specific_tags() {
    // Each function has its own message tag and wording
    assert_eq!(interpret("KeyValueMap[f, x]").unwrap(), "KeyValueMap[f, x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "KeyValueMap::invak: The argument x is not a valid Association."
      )),
      "expected invak message, got {msgs:?}"
    );
    assert_eq!(interpret("KeyMap[f, x]").unwrap(), "KeyMap[f, x]");
    assert_eq!(interpret("KeySelect[x, f]").unwrap(), "KeySelect[x, f]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "KeySelect::invru: The argument x is not a valid Association or a list of rules."
      )),
      "expected invru message, got {msgs:?}"
    );
    assert_eq!(
      interpret("AssociationMap[f, x]").unwrap(),
      "AssociationMap[f, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "AssociationMap::invrp: The argument x is not a valid Association or a list."
      )),
      "expected invrp message, got {msgs:?}"
    );
    assert_eq!(interpret("Merge[x, Total]").unwrap(), "Merge[x, Total]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Merge::list1: The argument x is not a valid list of Associations or rules or lists of rules."
      )),
      "expected list1 message, got {msgs:?}"
    );
    assert_eq!(interpret("KeyUnion[x]").unwrap(), "KeyUnion[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "KeyUnion::invar: The argument x is not a valid list of Associations or rules."
      )),
      "expected invar message, got {msgs:?}"
    );
  }

  #[test]
  fn key_exists_q_answers_false_after_message() {
    // Regression: hard error; wolframscript answers False
    assert_eq!(interpret("KeyExistsQ[x, a]").unwrap(), "False");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "KeyExistsQ::invrl: The argument x is not a valid Association or a list of rules."
      )),
      "expected invrl message, got {msgs:?}"
    );
    // Lists of rules are valid subjects (regression: hard error)
    assert_eq!(
      interpret("KeyExistsQ[{a -> 1, b -> 2}, a]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("KeyExistsQ[{a -> 1, b -> 2}, c]").unwrap(),
      "False"
    );
  }

  #[test]
  fn key_drop_from_validates_its_variable() {
    // Undefined symbol → blnoval; non-symbol → rvalue
    assert_eq!(interpret("KeyDropFrom[u, a]").unwrap(), "KeyDropFrom[u, a]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "KeyDropFrom::blnoval: The symbol u at position 1 should have an immediate value defined."
      )),
      "expected blnoval message, got {msgs:?}"
    );
    assert_eq!(interpret("KeyDropFrom[5, a]").unwrap(), "KeyDropFrom[5, a]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "KeyDropFrom::rvalue: 5 is not a variable with a value, so its value cannot be changed."
      )),
      "expected rvalue message, got {msgs:?}"
    );
    // The mutating happy path still works
    assert_eq!(
      interpret("m = <|a -> 1, b -> 2|>; KeyDropFrom[m, a]; m").unwrap(),
      "<|b -> 2|>"
    );
  }
}

// Calling an association is a lookup, and a lookup composes: each result
// is itself callable, and the multi-argument form walks the same chain.
// Regression tests for <https://github.com/ad-si/Woxi/issues/603>.
mod association_lookup_chains {
  use super::*;

  #[test]
  fn a_lookup_result_is_callable_again() {
    clear_state();
    assert_eq!(
      interpret(r#"a = <|"x" -> <|"y" -> 3|>|>; a["x"]["y"]"#).unwrap(),
      "3"
    );
    assert_eq!(
      interpret(r#"a = <|"x" -> <|"y" -> 3|>|>; a["x", "y"]"#).unwrap(),
      "3"
    );
    assert_eq!(
      interpret(r#"a = <|"x" -> <|"y" -> <|"z" -> 8|>|>|>; a["x", "y"]["z"]"#)
        .unwrap(),
      "8"
    );
  }

  #[test]
  fn a_missing_key_reports_itself_along_the_chain() {
    clear_state();
    assert_eq!(
      interpret(r#"a = <|"x" -> <|"y" -> 3|>|>; a["x", "nope"]"#).unwrap(),
      "Missing[KeyAbsent, nope]"
    );
  }

  // Arguments are flattened before the lookup, so a `Sequence` standing in
  // for the key works exactly as the key itself would.
  #[test]
  fn a_sequence_argument_splices_into_the_lookup() {
    clear_state();
    assert_eq!(
      interpret(r#"a = <|"x" -> <|"y" -> 3|>|>; a[Sequence["x", "y"]]"#)
        .unwrap(),
      "3"
    );
  }

  // A symbol holding an association has no downvalues to define: the
  // bracket is a key assignment, so `s[k] := v` writes an entry. A pattern
  // written as the key is stored as the key itself and matches nothing,
  // which is why `s[5]` is a miss rather than the definition's 105.
  #[test]
  fn a_definition_on_an_association_writes_a_key() {
    clear_state();
    assert_eq!(
      interpret(r#"s = <|"a" -> 1|>; s[n_Integer] := n + 100; {s["a"], s[5]}"#)
        .unwrap(),
      "{1, Missing[KeyAbsent, 5]}"
    );
    clear_state();
    assert_eq!(
      interpret(
        r#"s = <|"a" -> 1|>; s[n_Integer] := n + 100; ToString[s, InputForm]"#
      )
      .unwrap(),
      "<|\"a\" -> 1, n_Integer :> n + 100|>"
    );
    clear_state();
    assert_eq!(
      interpret(r#"s = <|"a" -> 1|>; s[n_Integer] := n + 100; DownValues[s]"#)
        .unwrap(),
      "{}"
    );
  }

  // An entry written with `:=` keeps its right-hand side and evaluates it
  // at every lookup, so a counter in one counts every read.
  #[test]
  fn a_delayed_entry_is_evaluated_at_each_lookup() {
    clear_state();
    assert_eq!(
      interpret(
        r#"s = <|"a" -> 1|>; c = 0; s["k"] := (c++; 9);
           {s["k"], s["k"], c}"#
      )
      .unwrap(),
      "{9, 9, 2}"
    );
  }

  // Every way of reading a delayed entry gives the value, not the rule it
  // is stored as — only `Normal` shows the rule.
  #[test]
  fn every_reading_of_a_delayed_entry_agrees() {
    clear_state();
    assert_eq!(
      interpret(
        r#"a = <|"x" :> 1 + 1|>;
           {a["x"], Lookup[a, "x"], a[[Key["x"]]], a[["x"]], a[[1]],
            Values[a], Normal[a]}"#
      )
      .unwrap(),
      "{2, 2, 2, 2, 2, {2}, {x :> 1 + 1}}"
    );
  }
}

mod lookup_with_list_keys {
  use super::*;

  // A key that is itself a list is one key: `Lookup[assoc, {key1, key2}]`
  // looks each of them up once and does not thread into them.
  #[test]
  fn list_valued_keys_are_looked_up_whole() {
    assert_eq!(
      interpret("Lookup[<|{1, 2} -> x, 3 -> y|>, {{1, 2}, 3}]").unwrap(),
      "{x, y}"
    );
    assert_eq!(
      interpret("Lookup[<|{1, 2} -> x|>, {1, 2}]").unwrap(),
      "{Missing[KeyAbsent, 1], Missing[KeyAbsent, 2]}"
    );
    assert_eq!(
      interpret("Lookup[<|{1, 2} -> x|>, {{1, 2}, {3}}, 0]").unwrap(),
      "{x, 0}"
    );
  }
}

mod append_to_association {
  use super::*;

  #[test]
  fn append_and_prepend_accept_rule_lists_and_associations() {
    clear_state();
    assert_eq!(
      interpret("Append[<|a -> 1|>, {b -> 2, c -> 3}]").unwrap(),
      "<|a -> 1, b -> 2, c -> 3|>"
    );
    assert_eq!(
      interpret("Append[<|a -> 1, b -> 0|>, <|b -> 2|>]").unwrap(),
      "<|a -> 1, b -> 2|>"
    );
    assert_eq!(
      interpret("Prepend[<|a -> 1|>, {b -> 2, c -> 3}]").unwrap(),
      "<|b -> 2, c -> 3, a -> 1|>"
    );
    assert_eq!(
      interpret(
        "MapThread[Append, {{<||>, <|x -> 1|>}, {{a -> 1}, {c -> 3}}}]"
      )
      .unwrap(),
      "{<|a -> 1|>, <|x -> 1, c -> 3|>}"
    );
  }

  #[test]
  fn append_to_adds_an_entry() {
    clear_state();
    assert_eq!(
      interpret("ata = <|\"a\" -> 1|>; AppendTo[ata, \"b\" -> 2]; ata")
        .unwrap(),
      "<|a -> 1, b -> 2|>"
    );
    clear_state();
    assert_eq!(
      interpret("atb = <|\"a\" -> 1|>; PrependTo[atb, \"b\" -> 2]; atb")
        .unwrap(),
      "<|b -> 2, a -> 1|>"
    );
  }

  #[test]
  fn append_to_inside_a_scanned_pure_function() {
    clear_state();
    assert_eq!(
      interpret(
        "atc = <|\"a\" -> 1|>; \
         Scan[If[True, AppendTo[atc, #]]&, {\"b\" -> 2, \"c\" -> 3}]; atc"
      )
      .unwrap(),
      "<|a -> 1, b -> 2, c -> 3|>"
    );
  }
}

// An entry whose value is a pure function prints it parenthesized, as the
// rule it is, so the printed association reads back as itself. Regression:
// `<|s -> #1 == 2 & , …|>` re-read as `(s -> #1 == 2) &`, which broke a
// Manipulate's saved association (SlidingBlockPuzzles).
mod association_entry_printing {
  use super::*;

  #[test]
  fn function_values_and_rule_keys_round_trip() {
    clear_state();
    assert_eq!(
      interpret(
        "a = <|s -> (#1 == 2 &), t -> 3, (u -> v) -> 1, w :> 1 + 1|>; \
         {ToString[InputForm[a]], ToExpression[ToString[InputForm[a]]] === a}"
      )
      .unwrap(),
      "{<|s -> (#1 == 2 & ), t -> 3, (u -> v) -> 1, w :> 1 + 1|>, True}"
    );
    assert_eq!(
      interpret("<|s -> (#1 == 2 &)|>").unwrap(),
      "<|s -> (#1 == 2 & )|>"
    );
  }
}

mod extract_delayed_entries {
  use super::*;

  // A delayed entry is extracted unevaluated when a head holds it, and
  // evaluated otherwise.
  #[test]
  fn extract_takes_a_delayed_value_unevaluated() {
    clear_state();
    assert_eq!(
      interpret(
        "a = <|\"a\" :> 1 + 1, \"b\" -> 2|>; \
         ToString[{Extract[a, Key[\"a\"], Hold], Extract[a, {1}, Hold], \
           Extract[a, \"a\"], Extract[a, {{1}, {2}}, Hold], \
           Extract[{a}, {1, \"a\"}, Hold]}, InputForm]"
      )
      .unwrap(),
      "{Hold[1 + 1], Hold[1 + 1], 2, {Hold[1 + 1], Hold[2]}, Hold[1 + 1]}"
    );
  }

  #[test]
  fn extract_descends_into_a_delayed_value() {
    clear_state();
    assert_eq!(
      interpret(
        "a = <|\"a\" :> {1 + 1, 3}|>; \
         ToString[{Extract[a, {\"a\", 1}, Hold], Extract[a, {\"a\", 1}]}, \
         InputForm]"
      )
      .unwrap(),
      "{Hold[1 + 1], 2}"
    );
  }
}

mod association_fuzz_findings {
  use super::*;

  #[test]
  fn key_sort_uses_canonical_order() {
    clear_state();
    assert_eq!(
      interpret(
        "KeySort[<|\"b\" -> 3, x -> 4, 1 -> 0, \"a\" -> 0, \"B\" -> 5|>]"
      )
      .unwrap(),
      "<|1 -> 0, a -> 0, b -> 3, B -> 5, x -> 4|>"
    );
  }

  // Repeated keys keep the first position and the last value; KeyTake
  // takes a key asked for twice once, at its last position.
  #[test]
  fn repeated_keys_merge() {
    clear_state();
    assert_eq!(
      interpret(
        "{AssociationThread[{\"a\", x, x}, {1, 2, 3}], \
          KeyTake[<|a -> 1, b -> 2|>, {b, a, b}], \
          KeyTake[<|a -> 1, b -> 2, c -> 3|>, {c, a}]}"
      )
      .unwrap(),
      "{<|a -> 1, x -> 3|>, <|a -> 1, b -> 2|>, <|c -> 3, a -> 1|>}"
    );
  }

  #[test]
  fn max_flattens_list_values() {
    clear_state();
    assert_eq!(
      interpret("{Max[<|x -> {1, 2}|>], Min[<|a -> {3, 1}, b -> 2|>]}")
        .unwrap(),
      "{2, 1}"
    );
  }

  // AssociateTo updates a part of a variable, and reports any other
  // target that is not a symbol.
  #[test]
  fn associate_to_parts_and_bad_targets() {
    clear_state();
    assert_eq!(
      interpret("x = {<|a -> 1|>}; AssociateTo[x[[1]], b -> 2]; x").unwrap(),
      "{<|a -> 1, b -> 2|>}"
    );
    clear_state();
    let result = interpret_with_stdout(
      "{AssociateTo[f[y], a -> 1], AssociateTo[5, a -> 1], \
        AssociateTo[{1}, a -> 1], AssociateTo[undefinedQ, a -> 1]}",
    )
    .unwrap();
    assert_eq!(
      result.warnings,
      vec![
        "AssociateTo::invak: The argument f[y] is not a valid Association."
          .to_string(),
        "AssociateTo::rvalue: 5 is not a variable with a value, so its value \
         cannot be changed."
          .to_string(),
        "AssociateTo::wrsym: Symbol List is Protected.".to_string(),
        "AssociateTo::blnoval: The symbol undefinedQ at position 1 should have \
         an immediate value defined."
          .to_string()
      ]
    );
  }
}

mod nested_key_assignment {
  use super::*;

  #[test]
  fn chained_keys_set_a_nested_value() {
    assert_eq!(
      interpret("n = <|b -> <|1 -> {1}, 2 -> {2}|>|>; n[b][1] = {9}; n")
        .unwrap(),
      "<|b -> <|1 -> {9}, 2 -> {2}|>|>"
    );
  }

  #[test]
  fn chained_keys_return_the_value() {
    assert_eq!(
      interpret("n = <|b -> <|1 -> 0|>|>; n[b][1] = 7").unwrap(),
      "7"
    );
  }

  #[test]
  fn chained_keys_add_a_missing_last_key() {
    assert_eq!(
      interpret("n = <|b -> <|1 -> 0|>|>; n[b][2] = 3; n").unwrap(),
      "<|b -> <|1 -> 0, 2 -> 3|>|>"
    );
  }

  #[test]
  fn three_levels_of_string_keys() {
    assert_eq!(
      interpret(
        "n = <|\"x\" -> <|\"y\" -> <|\"z\" -> 0|>|>|>; \
         n[\"x\"][\"y\"][\"z\"] = 1; n[\"x\"][\"y\"][\"z\"]"
      )
      .unwrap(),
      "1"
    );
  }

  /// The assignment changes only the local copy inside a Module.
  #[test]
  fn on_a_module_local_copy() {
    assert_eq!(
      interpret(
        "g = <|a -> 1, b -> <|1 -> {1}|>|>; \
         f[x_] := Module[{n = x}, n[b][1] = {9}; n]; {f[g], g}"
      )
      .unwrap(),
      "{<|a -> 1, b -> <|1 -> {9}|>|>, <|a -> 1, b -> <|1 -> {1}|>|>}"
    );
  }

  /// A curried definition on a symbol that holds no Association stays a
  /// SubValue.
  #[test]
  fn sub_values_are_unaffected() {
    assert_eq!(
      interpret("f[1][2] = 3; {f[1][2], f[1][3]}").unwrap(),
      "{3, f[1][3]}"
    );
  }

  #[test]
  fn part_with_key_replaces_the_entry() {
    assert_eq!(
      interpret("n = <|b -> 1|>; n[[Key[b]]] = 2; n").unwrap(),
      "<|b -> 2|>"
    );
  }

  #[test]
  fn part_with_integer_key_is_not_a_position() {
    assert_eq!(
      interpret("n = <|5 -> a, 6 -> b|>; n[[Key[6]]] = c; n[[1]] = d; n")
        .unwrap(),
      "<|5 -> d, 6 -> c|>"
    );
  }

  #[test]
  fn part_with_nested_keys() {
    assert_eq!(
      interpret(
        "n = <|b -> <|1 -> {1}|>|>; n[[Key[b], Key[1]]] = {9}; \
         n[[Key[b], Key[2]]] = 7; n"
      )
      .unwrap(),
      "<|b -> <|1 -> {9}, 2 -> 7|>|>"
    );
  }
}

// Listable functions thread over association values; associations must
// share their keys in order, and unequal list lengths report
// Thread::tdlen. Found by the differential fuzzer.
mod listable_threads_over_associations {
  use super::*;

  #[test]
  fn arithmetic_and_listable_functions() {
    for (input, expected) in [
      (r#"<|"a" -> 1|> + 3"#, "<|a -> 4|>"),
      (r#"<|"a" -> 1, "b" -> 2|> * x"#, "<|a -> x, b -> 2*x|>"),
      (r#"<|"a" -> 1|> + <|"a" -> 2|>"#, "<|a -> 3|>"),
      (r#"2^<|"a" -> 3|>"#, "<|a -> 8|>"),
      (r#"Sin[<|"a" -> 0|>]"#, "<|a -> 0|>"),
      ("<||> + 1", "<||>"),
      (r#"<|"a" -> 1|> + {1, 2}"#, "{<|a -> 2|>, <|a -> 3|>}"),
      (r#"Plus[<|"a" -> 1|>, 2, 3]"#, "<|a -> 6|>"),
      (
        r#"SetAttributes[g, Listable]; g[<|"a" -> 1|>]"#,
        "<|a -> g[1]|>",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn incompatible_keys_and_unequal_lengths() {
    for code in [
      r#"<|"a" -> 1|> + <|"b" -> 2|>"#,
      r#"<|"a" -> 1, "b" -> 2|> + <|"b" -> 10, "a" -> 20|>"#,
    ] {
      let r = woxi::interpret_with_stdout(code).unwrap();
      assert_eq!(r.warnings.len(), 1, "{code}");
      assert!(r.warnings[0].starts_with("Association::incmp: "), "{code}");
    }
    let r = woxi::interpret_with_stdout(
      "SetAttributes[f, Listable]; f[{}, 0, {3, -2}]",
    )
    .unwrap();
    assert_eq!(r.result, "f[{}, 0, {3, -2}]");
    assert_eq!(
      r.warnings,
      vec![
        "Thread::tdlen: Objects of unequal length in f[{}, 0, {3, -2}] \
         cannot be combined."
      ]
    );
    let r = woxi::interpret_with_stdout("Power[{1, 2}, {1, 2, 3}]").unwrap();
    assert_eq!(r.result, "{1, 2}^{1, 2, 3}");
  }
}

// AssociationMap builds its result with the Association constructor, so a
// repeated key keeps its first position and its last value
// (wolframscript-verified; found by the differential fuzzer).
#[test]
fn association_map_merges_repeated_keys() {
  for (code, expected) in [
    ("AssociationMap[f, {0, 0, 2}]", "<|0 -> f[0], 2 -> f[2]|>"),
    ("AssociationMap[f, {a, b, a}]", "<|a -> f[a], b -> f[b]|>"),
    ("AssociationMap[Reverse, <|a -> 1, b -> 1|>]", "<|1 -> b|>"),
    (
      "AssociationMap[#^2 &, {1, 2, 3}]",
      "<|1 -> 1, 2 -> 4, 3 -> 9|>",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}
