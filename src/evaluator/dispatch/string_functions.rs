#[allow(unused_imports)]
use super::*;

pub fn dispatch_string_functions(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  match crate::functions::string_ast::resolve_character_tests(name, args) {
    Ok(None) => dispatch_resolved(name, args),
    // A call left as it is shows the pattern as written.
    Ok(Some(resolved)) => Some(dispatch_resolved(name, &resolved)?.map(
      |value| match &value {
        Expr::FunctionCall { name: head, .. } if head == name => {
          unevaluated(name, args)
        }
        _ => value,
      },
    )),
    Err(e) => Some(Err(e)),
  }
}

fn dispatch_resolved(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // String functions accept BioSequence objects in place of strings.
  if let Some(result) =
    crate::functions::biosequence::dispatch_biosequence_string(name, args)
  {
    return Some(result);
  }
  // The String* family refuses a first argument that is not a string (or a
  // list of strings, where it threads), rather than coercing it to its
  // printed form: `StringDelete[foo, "a"]` is not `"foo"`.
  // (StringRiffle checks its separators first, itself.)
  if name != "StringRiffle"
    && let Some(refused) =
      crate::functions::string_ast::guard_string_subject(name, args)
  {
    return Some(refused);
  }
  if let Some(refused) =
    crate::functions::string_ast::guard_sequence_pair(name, args)
  {
    return Some(refused);
  }
  if let Some(refused) =
    crate::functions::string_ast::guard_string_pattern(name, args)
  {
    return Some(refused);
  }
  match name {
    "StringLength" if args.len() == 1 => {
      return Some(crate::functions::string_ast::string_length_ast(args));
    }
    "StringTake" if args.len() == 2 => {
      return Some(crate::functions::string_ast::string_take_ast(args));
    }
    "StringDrop" if args.len() == 2 => {
      return Some(crate::functions::string_ast::string_drop_ast(args));
    }
    "Compress" if args.len() == 1 => {
      return Some(crate::functions::string_ast::compress_ast(args));
    }
    "Uncompress" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::uncompress_ast(args));
    }
    "CompressedData" => {
      return Some(crate::functions::string_ast::compressed_data_ast(args));
    }
    "StringJoin" => {
      return Some(crate::functions::string_ast::string_join_ast(args));
    }
    "TemplateApply" => {
      return Some(crate::functions::string_ast::template_apply_ast(args));
    }
    "StringTemplate" | "XMLTemplate" => {
      return Some(crate::functions::string_ast::string_template_ast(
        name, args,
      ));
    }
    "StringExtract" if args.len() >= 2 => {
      return Some(crate::functions::string_ast::string_extract_ast(args));
    }
    // Without patterns nothing is counted or split.
    "StringSplit" if matches!(args, [_, Expr::List(patterns), ..] if patterns.is_empty()) =>
    {
      return Some(Ok(args[0].clone()));
    }
    "StringCount" if matches!(args, [_, Expr::List(patterns), ..] if patterns.is_empty()) =>
    {
      return Some(Ok(Expr::List(vec![].into())));
    }
    "StringPosition" if matches!(args, [_, Expr::List(patterns), ..] if patterns.is_empty()) =>
    {
      if args.get(2).is_some_and(|n| !crate::syntax::is_rule_expr(n)) {
        return Some(Ok(Expr::List(vec![].into())));
      }
      crate::emit_message(
        "StringPosition::argctu: StringPosition called with 1 argument.",
      );
      return Some(Ok(unevaluated(name, args)));
    }
    "StringSplit" if !args.is_empty() => {
      return Some(crate::functions::string_ast::string_split_ast(args));
    }
    "StringStartsQ" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::string_ast::string_starts_q_ast(args));
    }
    "StringEndsQ" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::string_ast::string_ends_q_ast(args));
    }
    "StringContainsQ" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::string_ast::string_contains_q_ast(args));
    }
    "StringReplace" if (2..=4).contains(&args.len()) => {
      return Some(crate::functions::string_ast::string_replace_ast(args));
    }
    "ToUpperCase" if args.len() == 1 => {
      return Some(crate::functions::string_ast::to_upper_case_ast(args));
    }
    "ToLowerCase" if args.len() == 1 => {
      return Some(crate::functions::string_ast::to_lower_case_ast(args));
    }
    "Characters" if args.len() == 1 => {
      return Some(crate::functions::string_ast::characters_ast(args));
    }
    "StringRiffle" if !args.is_empty() => {
      return Some(crate::functions::string_ast::string_riffle_ast(args));
    }
    "StringPosition" if args.len() >= 2 => {
      // A non-string first argument was already refused above.
      return Some(crate::functions::string_ast::string_position_ast(args));
    }
    "StringMatchQ" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::string_ast::string_match_q_ast(args));
    }
    "StringReverse" if args.len() == 1 => {
      return Some(crate::functions::string_ast::string_reverse_ast(args));
    }
    "StringRepeat" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::string_ast::string_repeat_ast(args));
    }
    "StringTrim" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::string_ast::string_trim_ast(args));
    }
    "StringCases" if args.len() >= 2 => {
      return Some(crate::functions::string_ast::string_cases_ast(args));
    }
    "Snippet" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::snippet_ast(args));
    }
    "ToString" if !args.is_empty() => {
      return Some(crate::functions::string_ast::to_string_ast(args));
    }
    // TextString has its own number rules; everything it does not special-case
    // falls through to the ToString rendering.
    "TextString" if !args.is_empty() => {
      return Some(crate::functions::string_ast::text_string_ast(args));
    }
    // Display wrapper: stays unevaluated in script-mode echo (rendering
    // happens through ToString), without the not-yet-implemented warning.
    // Trailing arguments beyond the spec carry options such as
    // NumberPadding -> {"0", ""}.
    "PaddedForm" if args.len() >= 2 => {
      return Some(Ok(unevaluated("PaddedForm", args)));
    }
    "ToExpression" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::string_ast::to_expression_ast(args));
    }
    // `CodeParser`` reads source as source: the tokens and where they came
    // from, rather than the expression they evaluate to.
    "CodeParser`CodeTokenize"
    | "CodeParser`CodeConcreteParse"
    | "CodeParser`CodeParse"
      if !args.is_empty() =>
    {
      let Expr::String(source) = &args[0] else {
        return Some(Ok(unevaluated(name, args)));
      };
      let convention = source_convention(&args[1..]);
      return Some(Ok(match name {
        "CodeParser`CodeTokenize" => {
          crate::functions::code_parser::code_tokenize(source, convention)
        }
        "CodeParser`CodeConcreteParse" => {
          crate::functions::code_parser::code_concrete_parse(source, convention)
        }
        _ => crate::functions::code_parser::code_parse(source, convention),
      }));
    }
    // MakeExpression[input] parses to a held expression, equivalent to
    // ToExpression[input, InputForm, HoldComplete]: a string, or boxes read
    // as the source they typeset.
    "MakeExpression" if args.len() == 1 || args.len() == 2 => {
      if let Some(form) = args.get(1)
        && !matches!(form, Expr::Identifier(f)
          if f == "StandardForm" || f == "TraditionalForm")
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          "MakeExpression::boxfmt: {} in {} is not a box formatting type. A \
           box formatting type is any member of $BoxForms.",
          &[form, &unevaluated("MakeExpression", args)],
        ));
        return Some(Ok(unevaluated("MakeExpression", args)));
      }
      // A list of boxes gives the list of their held expressions.
      if let Expr::List(items) = &args[0] {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
          let mut item_args = args.to_vec();
          item_args[0] = item.clone();
          match crate::evaluator::evaluate_function_call_ast(
            "MakeExpression",
            &item_args,
          ) {
            Ok(e) => out.push(e),
            Err(e) => return Some(Err(e)),
          }
        }
        return Some(Ok(Expr::List(out.into())));
      }
      if matches!(&args[0], Expr::String(_))
        || matches!(&args[0], Expr::FunctionCall { name, .. } if name.ends_with("Box"))
      {
        // Boxes are read in StandardForm: only a string is InputForm.
        let form = if matches!(&args[0], Expr::String(_)) {
          "InputForm"
        } else {
          "StandardForm"
        };
        let te_args =
          vec![args[0].clone(), id_expr(form), id_expr("HoldComplete")];
        return Some(crate::functions::string_ast::to_expression_ast(&te_args));
      }
      // A number or symbol stands for itself; anything else is no box.
      return Some(Ok(match &args[0] {
        Expr::Identifier(_)
        | Expr::Constant(_)
        | Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..) => call1("HoldComplete", args[0].clone()),
        other => call1("ErrorBox", call1("ErrorBox", other.clone())),
      }));
    }
    "StringPadLeft" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::string_ast::string_pad_left_ast(args));
    }
    "StringPadRight" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::string_ast::string_pad_right_ast(args));
    }
    "InsertLinebreaks" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::insert_linebreaks_ast(args));
    }
    "EditDistance"
      if args.len() == 2
        || args.len() > 2
          && args[3..].iter().all(crate::syntax::is_rule_expr) =>
    {
      return Some(crate::functions::string_ast::edit_distance_ast(args));
    }
    "DamerauLevenshteinDistance"
      if args.len() == 2
        || args.len() > 2
          && args[3..].iter().all(crate::syntax::is_rule_expr) =>
    {
      return Some(
        crate::functions::string_ast::damerau_levenshtein_distance_ast(args),
      );
    }
    "NeedlemanWunschSimilarity" if args.len() >= 2 => {
      return Some(
        crate::functions::string_ast::needleman_wunsch_similarity_ast(args),
      );
    }
    "SmithWatermanSimilarity" if args.len() >= 2 => {
      return Some(
        crate::functions::string_ast::smith_waterman_similarity_ast(args),
      );
    }
    "SequenceAlignment" if args.len() >= 2 => {
      return Some(crate::functions::string_ast::sequence_alignment_ast(args));
    }
    "LongestCommonSubsequence" if args.len() == 2 => {
      return Some(
        crate::functions::string_ast::longest_common_subsequence_ast(args),
      );
    }
    "LongestCommonSequence" if args.len() == 2 => {
      return Some(crate::functions::string_ast::longest_common_sequence_ast(
        args,
      ));
    }
    "LongestCommonSequencePositions" if args.len() == 2 => {
      return Some(
        crate::functions::string_ast::longest_common_sequence_positions_ast(
          args,
        ),
      );
    }
    "LongestCommonSubsequencePositions" if args.len() == 2 => {
      return Some(
        crate::functions::string_ast::longest_common_subsequence_positions_ast(
          args,
        ),
      );
    }
    "StringCount" if args.len() >= 2 => {
      return Some(crate::functions::string_ast::string_count_ast(args));
    }
    "StringFreeQ" if args.len() == 1 => {
      // Operator form: StringFreeQ[pattern] is a curried predicate that will
      // be applied to a string via the outer call (see function_application.rs).
      return Some(Ok(unevaluated("StringFreeQ", args)));
    }
    "StringFreeQ" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::string_ast::string_free_q_ast(args));
    }
    "ToCharacterCode" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::to_character_code_ast(args));
    }
    "FromCharacterCode" if args.len() == 1 || args.len() == 2 => {
      // FromCharacterCode accepts an optional CharacterEncoding string as a
      // second argument. The codepoints themselves are already Unicode, so
      // the encoding is informational for ASCII-compatible encodings like
      // "ISO8859-1" and "UTF-8" — we simply pass through and let the core
      // routine build the string from codepoints.
      // Validate args[0] up front — wolframscript emits
      // FromCharacterCode::intnm and returns the unevaluated form for any
      // non-Integer / non-list-of-Integers input. Mirror that so script
      // sequences using `%` (which resolves to Out[0] when nothing has
      // been printed) stay alive instead of aborting with a hard error.
      // A list is checked code by code by the core routine.
      fn is_valid_codepoint_arg(e: &Expr) -> bool {
        matches!(e, Expr::Integer(_) | Expr::BigInteger(_) | Expr::List(_))
      }
      if !is_valid_codepoint_arg(&args[0]) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "FromCharacterCode::intnm: Non-negative machine-sized integer expected at position 1 in ",
          &unevaluated("FromCharacterCode", args),
          ".",
        ));
        return Some(Ok(unevaluated("FromCharacterCode", args)));
      }
      if let Some(e) = args.get(1) {
        crate::functions::string_ast::check_character_encoding(e);
      }
      // With an encoding, codes below 256 are bytes in it (UTF-8 bytes,
      // say, or MacintoshRoman ones) and larger codes are characters
      // already; an encoding Woxi does not know passes the codes through.
      if args.len() == 2
        && let Expr::String(enc) = &args[1]
        && let Some(charset) =
          crate::functions::string_ast::ByteCharset::from_name(enc)
      {
        let codes = |e: &Expr| -> Option<Vec<u32>> {
          match e {
            Expr::Integer(n) => u32::try_from(*n).ok().map(|c| vec![c]),
            Expr::List(items) => items
              .iter()
              .map(|it| match it {
                Expr::Integer(n) => u32::try_from(*n).ok(),
                _ => None,
              })
              .collect(),
            _ => None,
          }
        };
        let decode = |c: Vec<u32>| Expr::String(charset.decode_codes(&c, true));
        if let Some(c) = codes(&args[0]) {
          return Some(Ok(decode(c)));
        }
        if let Expr::List(rows) = &args[0]
          && let Some(rows) = rows.iter().map(codes).collect::<Option<Vec<_>>>()
        {
          return Some(Ok(Expr::List(
            rows.into_iter().map(decode).collect::<Vec<_>>().into(),
          )));
        }
      }
      return Some(crate::functions::string_ast::from_character_code_ast(
        &args[0..1],
      ));
    }
    "CharacterRange" if args.len() == 2 => {
      return Some(crate::functions::string_ast::character_range_ast(args));
    }
    "CharacterName" if args.len() == 1 => {
      return Some(crate::functions::string_ast::character_name_ast(args));
    }
    "CharacterName" if matches!(args.get(1), Some(Expr::String(k)) if k == "LongName") =>
    {
      return Some(crate::functions::string_ast::character_name_ast(
        &args[..1],
      ));
    }
    // A name type must be a string; another names nothing.
    "CharacterName"
      if args.len() == 2 && !matches!(&args[1], Expr::String(_)) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "CharacterName::nat: The argument ",
        &args[1],
        " is not a known character name type.",
      ));
      return Some(Ok(Expr::FunctionCall {
        name: "Missing".to_string(),
        args: vec![Expr::String("NotAvailable".to_string())].into(),
      }));
    }
    "IntegerString" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::string_ast::integer_string_ast(args));
    }
    "Alphabet"
      if args.len() <= 1
        || args.len() == 2
          && args.iter().all(|a| matches!(a, Expr::String(_))) =>
    {
      return Some(crate::functions::string_ast::alphabet_ast(args));
    }
    "FromLetterNumber" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::from_letter_number_ast(args));
    }
    "LetterNumber" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::letter_number_ast(args));
    }
    "LetterQ" if args.len() == 1 => {
      return Some(crate::functions::string_ast::letter_q_ast(args));
    }
    "UpperCaseQ" if args.len() == 1 => {
      return Some(crate::functions::string_ast::upper_case_q_ast(args));
    }
    "LowerCaseQ" if args.len() == 1 => {
      return Some(crate::functions::string_ast::lower_case_q_ast(args));
    }
    "PrintableASCIIQ" if args.len() == 1 => {
      return Some(crate::functions::string_ast::printable_ascii_q_ast(args));
    }
    "DigitQ" if args.len() == 1 => {
      return Some(crate::functions::string_ast::digit_q_ast(args));
    }
    // A count that is no non-negative integer holds the call silently,
    // before the pattern is looked at.
    "DictionaryLookup"
      if args.get(1).is_some_and(|n| {
        !matches!(n, Expr::Rule { .. } | Expr::RuleDelayed { .. })
          && !matches!(n, Expr::Integer(k) if *k >= 0)
      }) =>
    {
      return Some(Ok(unevaluated("DictionaryLookup", args)));
    }
    "DictionaryLookup" => {
      return Some(crate::functions::string_ast::dictionary_lookup_ast(args));
    }
    "DictionaryWordQ" if !args.is_empty() => {
      return Some(crate::functions::string_ast::dictionary_word_q_ast(args));
    }
    "StringInsert" if args.len() == 3 => {
      return Some(crate::functions::string_ast::string_insert_ast(args));
    }
    "StringReplacePart" if args.len() == 3 => {
      return Some(crate::functions::string_ast::string_replace_part_ast(args));
    }
    "StringDelete" if args.len() >= 2 => {
      return Some(crate::functions::string_ast::string_delete_ast(args));
    }
    "Capitalize" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::capitalize_ast(args));
    }
    "Decapitalize" if args.len() == 1 => {
      return Some(crate::functions::string_ast::decapitalize_ast(args));
    }
    "StringPart" if args.len() == 2 => {
      return Some(crate::functions::string_ast::string_part_ast(args));
    }
    "StringTakeDrop" if args.len() == 2 => {
      return Some(crate::functions::string_ast::string_take_drop_ast(args));
    }
    "HammingDistance"
      if args.len() == 2
        || args.len() > 2
          && args[3..].iter().all(crate::syntax::is_rule_expr) =>
    {
      return Some(crate::functions::string_ast::hamming_distance_ast(args));
    }
    // CharacterCounts / LetterCounts count the characters of a string or
    // of the strings in a (nested) list; anything else is reported, with a
    // bad n-gram length after it.
    "CharacterCounts" | "LetterCounts"
      if !args.is_empty() && !strings_at_leaves(&args[0]) =>
    {
      crate::emit_message(&format!(
        "{name}::arg1: String or list of strings expected in position 1."
      ));
      if let Some(n) = args.get(1)
        && !matches!(n, Expr::Rule { .. })
        && !matches!(n, Expr::Integer(k) if *k >= 1)
      {
        crate::emit_message(&format!(
          "{name}::arg2: Positive integer expected in position 2."
        ));
      }
      if name == "LetterCounts"
        && let Some(letters) = args.get(2)
        && !matches!(letters, Expr::Rule { .. })
        && !matches!(letters, Expr::List(items) if items.iter().all(
          |i| matches!(i, Expr::String(s) if s.chars().count() == 1)))
      {
        crate::emit_message(
          "LetterCounts::arg3: List of characters expected in position 3.",
        );
      }
      return Some(Ok(Expr::FunctionCall {
        name: name.to_string(),
        args: args.to_vec().into(),
      }));
    }
    // CharacterCounts / LetterCounts [s, …, IgnoreCase -> b]: with True the
    // string is lower-cased first; False is the default.
    "CharacterCounts" | "LetterCounts"
      if args.len() >= 2
        && matches!(args.last(), Some(Expr::Rule { pattern, .. })
          if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "IgnoreCase")) =>
    {
      let Some(Expr::Rule { replacement, .. }) = args.last() else {
        return None;
      };
      let mut rest = args[..args.len() - 1].to_vec();
      match replacement.as_ref() {
        Expr::Identifier(b) if b == "True" => {
          if let Expr::String(text) = &rest[0] {
            rest[0] = Expr::String(text.to_lowercase());
          }
        }
        Expr::Identifier(b) if b == "False" => {}
        _ => return None,
      }
      return Some(crate::evaluator::evaluate_function_call_ast(name, &rest));
    }
    "CharacterCounts" if args.len() == 1 => {
      return Some(crate::functions::string_ast::character_counts_ast(args));
    }
    "CharacterCounts" if args.len() == 2 => {
      return Some(crate::functions::string_ast::character_counts_ngram_ast(
        args,
      ));
    }
    "RemoveDiacritics" if args.len() == 2 => {
      return Some(
        crate::functions::string_ast::remove_diacritics_language_ast(args),
      );
    }
    "RemoveDiacritics" if args.len() == 1 => {
      return Some(crate::functions::string_ast::remove_diacritics_ast(args));
    }
    "CharacterNormalize" if args.len() == 2 => {
      return Some(crate::functions::string_ast::character_normalize_ast(args));
    }
    // The 2-argument target-script forms are not implemented yet; they
    // fall through and stay unevaluated.
    "Transliterate" if args.len() == 1 => {
      return Some(crate::functions::transliterate_ast::transliterate_ast(
        args,
      ));
    }
    "StringRotateLeft" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::string_rotate_left_ast(args));
    }
    "StringRotateRight" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::string_rotate_right_ast(args));
    }
    "AlphabeticSort" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::alphabetic_sort_ast(args));
    }
    "StringPartition" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::string_ast::string_partition_ast(args));
    }
    "Hash" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::string_ast::hash_ast(args));
    }
    "SyntaxQ" if args.len() == 1 => {
      if let Expr::String(s) = &args[0] {
        let is_valid = crate::parse(s).is_ok()
          && !crate::functions::string_ast::has_invalid_number(s);
        return Some(Ok(bool_expr(is_valid)));
      }
    }
    "LetterCounts" if args.len() == 1 => {
      return Some(crate::functions::string_ast::letter_counts_ast(args));
    }
    "LetterCounts" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::string_ast::letter_counts_ngram_ast(args));
    }
    "TextSentences" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::string_ast::text_sentences_ast(args));
    }
    // TextCases[text, "Word"] and TextCases[text, "Sentence"] extract the
    // corresponding text units. They mirror TextWords / TextSentences, which
    // is exactly how the Wolfram Language relates these operations for the
    // "Word" and "Sentence" content types. An optional third argument n keeps
    // only the first n results.
    "TextCases" if args.len() == 2 || args.len() == 3 => {
      if let (Expr::String(s), Expr::String(spec)) = (&args[0], &args[1]) {
        let limit = match args.get(2) {
          None => None,
          Some(Expr::Integer(n)) if *n >= 1 => Some(*n as usize),
          Some(_) => return Some(Ok(unevaluated("TextCases", args))),
        };
        let mut units: Vec<Expr> = match spec.as_str() {
          "Word" => crate::functions::string_ast::text_word_tokens(s)
            .into_iter()
            .map(Expr::String)
            .collect(),
          "Sentence" => {
            match crate::functions::string_ast::text_sentences_ast(&[
              args[0].clone()
            ]) {
              Ok(Expr::List(ref items)) => items.to_vec(),
              other => return Some(other),
            }
          }
          _ => return Some(Ok(unevaluated("TextCases", args))),
        };
        if let Some(n) = limit {
          units.truncate(n);
        }
        return Some(Ok(Expr::List(units.into())));
      }
    }
    "TextWords" if args.len() == 1 || args.len() == 2 => {
      // Each malformed argument is reported, the text first.
      let bad_text = !matches!(&args[0], Expr::String(_))
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if name == "ContentObject");
      let bad_count =
        args.len() == 2 && !matches!(&args[1], Expr::Integer(n) if *n >= 1);
      if bad_text || bad_count {
        if bad_text {
          crate::emit_message(
            "TextWords::arg1: String or ContentObject expected at position 1.",
          );
        }
        if bad_count {
          crate::emit_message(
            "TextWords::arg2: Positive integer expected at position 2.",
          );
        }
        return Some(Ok(unevaluated("TextWords", args)));
      }
      if let Expr::String(s) = &args[0] {
        // Tokenize like WordCounts: surrounding punctuation is trimmed but
        // internal hyphens/apostrophes are kept ("YT-1300", "don't").
        let mut words = crate::functions::string_ast::text_word_tokens(s);
        // TextWords[s, n] returns the first n words (n must be positive).
        if args.len() == 2 {
          match &args[1] {
            Expr::Integer(n) if *n >= 1 => {
              words.truncate(*n as usize);
            }
            _ => {
              return Some(Ok(unevaluated("TextWords", args)));
            }
          }
        }
        let words: Vec<Expr> = words.into_iter().map(Expr::String).collect();
        return Some(Ok(Expr::List(words.into())));
      }
    }
    "WordCounts" if !args.is_empty() => {
      let (pos, opts) = super::split_trailing_options(args);
      if pos.is_empty() || pos.len() > 2 {
        return Some(Ok(unevaluated(name, args)));
      }
      let mut pos = pos.to_vec();
      for (opt, value) in &opts {
        match (opt.as_str(), value) {
          ("IgnoreCase", Expr::Identifier(v)) if v == "False" => {}
          // Case-insensitive counting counts the lower-cased words.
          ("IgnoreCase", Expr::Identifier(v)) if v == "True" => {
            if let Expr::String(s) = &pos[0] {
              pos[0] = Expr::String(s.to_lowercase());
            }
          }
          _ => return Some(Ok(unevaluated(name, args))),
        }
      }
      return Some(crate::functions::string_ast::word_counts_ast(&pos));
    }
    "DeleteStopwords" if args.len() == 1 => {
      return Some(crate::functions::string_ast::delete_stopwords_ast(args));
    }
    "WordFrequency" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::string_ast::word_frequency_ast(args));
    }
    // NumericalSort sorts any head's arguments, and an association by its
    // values (keeping each key with its value).
    "NumericalSort"
      if args.len() == 1
        && matches!(
          &args[0],
          Expr::FunctionCall { .. } | Expr::Association(_)
        ) =>
    {
      let (items, head) = match &args[0] {
        Expr::FunctionCall { name, args: items } => {
          (Expr::List(items.clone()), Some(name.clone()))
        }
        Expr::Association(pairs) => (
          Expr::List(
            pairs
              .iter()
              .map(|(k, v)| Expr::List(vec![v.clone(), k.clone()].into()))
              .collect::<Vec<_>>()
              .into(),
          ),
          None,
        ),
        _ => unreachable!(),
      };
      // An association's {value, key} pairs sort on their value first.
      let sorted = match crate::evaluator::evaluate_function_call_ast(
        "NumericalSort",
        &[items],
      ) {
        Ok(Expr::List(ref sorted)) => sorted.clone(),
        Ok(_) => return Some(Ok(unevaluated(name, args))),
        Err(e) => return Some(Err(e)),
      };
      return Some(Ok(match head {
        Some(h) => Expr::FunctionCall {
          name: h,
          args: sorted,
        },
        None => Expr::Association(
          sorted
            .iter()
            .filter_map(|p| match p {
              Expr::List(vk) if vk.len() == 2 => {
                Some((vk[1].clone(), vk[0].clone()))
              }
              _ => None,
            })
            .collect(),
        ),
      }));
    }
    "NumericalSort" if args.len() == 1 => {
      if let Expr::List(ref elems) = args[0] {
        let mut items: Vec<Expr> = elems.to_vec();
        crate::functions::list_helpers_ast::sort_by_tolerant(
          &mut items,
          crate::functions::list_helpers_ast::numerical_cmp,
        );
        return Some(Ok(Expr::List(items.into())));
      }
    }
    "StringReplaceList" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::string_ast::string_replace_list_ast(args));
    }
    // WordCount["string"] — count words in a string
    "WordCount" if args.len() == 1 => {
      if let Expr::String(s) = &args[0] {
        let count = s.split_whitespace().count();
        return Some(Ok(Expr::Integer(count as i128)));
      }
    }
    "URLEncode" if !args.is_empty() => {
      return Some(crate::functions::string_ast::url_encode_ast(args));
    }
    "URLDecode" if !args.is_empty() => {
      return Some(crate::functions::string_ast::url_decode_ast(args));
    }
    "URLQueryEncode" if !args.is_empty() => {
      return Some(crate::functions::string_ast::url_query_encode_ast(args));
    }
    "URLQueryDecode" if !args.is_empty() => {
      return Some(crate::functions::string_ast::url_query_decode_ast(args));
    }
    "StringToByteArray" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::string_to_byte_array_ast(
        args,
      ));
    }
    "ByteArrayToString" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::byte_array_to_string_ast(
        args,
      ));
    }
    "BinarySerialize" if args.len() == 1 => {
      return Some(crate::functions::wxf_ast::binary_serialize_ast(args));
    }
    "BinaryDeserialize" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::wxf_ast::binary_deserialize_ast(args));
    }
    "SyntaxLength" if args.len() == 1 => {
      if let Expr::String(source) = &args[0] {
        let length = crate::functions::string_ast::syntax_length(source);
        return Some(Ok(Expr::Integer(length as i128)));
      }
      let call = unevaluated("SyntaxLength", args);
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "SyntaxLength::string: String expected at position 1 in ",
        &call,
        ".",
      ));
      return Some(Ok(call));
    }
    "BaseEncode" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::base_encode_ast(args));
    }
    "BaseDecode" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::string_ast::base_decode_ast(args));
    }
    _ => {}
  }
  None
}

/// The convention a `CodeParser`SourceConvention -> "…"` option among `opts`
/// names, or the default when none does.
fn source_convention(
  opts: &[Expr],
) -> crate::functions::code_parser::Convention {
  use crate::functions::code_parser::Convention;
  for opt in opts {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = opt
    else {
      continue;
    };
    let names_convention = matches!(
      &**pattern,
      Expr::Identifier(name)
        if name == "SourceConvention" || name == "CodeParser`SourceConvention"
    );
    if names_convention && let Expr::String(value) = &**replacement {
      return Convention::from_option_value(value);
    }
  }
  Convention::LineColumn
}

/// A string, or a list (at any depth) of strings only.
fn strings_at_leaves(e: &Expr) -> bool {
  match e {
    Expr::String(_) => true,
    Expr::List(items) => items.iter().all(strings_at_leaves),
    _ => false,
  }
}
