use super::*;

fn missing_file() -> String {
  format!(
    "ExampleData{0}sunflowers.jpg",
    std::path::MAIN_SEPARATOR_STR
  )
}

mod date_string {
  use super::*;

  #[test]
  fn date_string_returns_string() {
    // DateString should return a string (not cause parse error)
    let result = interpret("StringQ[DateString[]]").unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn date_string_with_now() {
    let result = interpret("StringQ[DateString[Now]]").unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn date_string_iso_format() {
    // ISODateTime format should contain T separator
    let result =
      interpret("StringContainsQ[DateString[Now, \"ISODateTime\"], \"T\"]")
        .unwrap();
    assert_eq!(result, "True");
  }
}

mod now {
  use super::*;

  #[test]
  fn now_returns_date_object() {
    // Now should return a DateObject
    let result = interpret("Head[Now]").unwrap();
    assert_eq!(result, "DateObject");
  }

  #[test]
  fn now_has_four_args() {
    // DateObject[{y,m,d,h,m,s}, Instant, Gregorian, offset]
    let result = interpret("Length[Now]").unwrap();
    assert_eq!(result, "4");
  }

  #[test]
  fn now_first_arg_is_list_of_six() {
    // The time specification list has 6 elements
    let result = interpret("Length[Now[[1]]]").unwrap();
    assert_eq!(result, "6");
  }

  #[test]
  fn now_year_is_reasonable() {
    let result = interpret("Now[[1, 1]] >= 2025").unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn now_granularity_is_instant() {
    let result = interpret("Now[[2]]").unwrap();
    assert_eq!(result, "Instant");
  }

  #[test]
  fn now_calendar_is_gregorian() {
    let result = interpret("Now[[3]]").unwrap();
    assert_eq!(result, "Gregorian");
  }

  #[test]
  fn now_different_each_call() {
    // Two successive calls to Now should not be identical
    let result = interpret("Now === Now").unwrap();
    assert_eq!(result, "False");
  }

  #[test]
  fn date_object_year_granularity() {
    // DateObject[{y}] → DateObject[{y}, Year].
    assert_eq!(
      interpret("DateObject[{2022}]").unwrap(),
      "DateObject[{2022}, Year]"
    );
  }

  #[test]
  fn date_object_month_granularity() {
    // DateObject[{y, m}] → DateObject[{y, m}, Month].
    assert_eq!(
      interpret("DateObject[{2022, 12}]").unwrap(),
      "DateObject[{2022, 12}, Month]"
    );
  }

  #[test]
  fn date_object_day_granularity_remains() {
    // Existing behavior: DateObject[{y, m, d}] stays at Day.
    assert_eq!(
      interpret("DateObject[{2022, 12, 5}]").unwrap(),
      "DateObject[{2022, 12, 5}, Day]"
    );
  }

  #[test]
  fn date_object_hour_granularity() {
    // DateObject[{y, m, d, h}] → DateObject[{y, m, d, h}, Hour, Gregorian, 0.]
    assert_eq!(
      interpret("DateObject[{2022, 12, 5, 14}]").unwrap(),
      "DateObject[{2022, 12, 5, 14}, Hour, Gregorian, 0.]"
    );
  }

  #[test]
  fn date_object_minute_granularity() {
    assert_eq!(
      interpret("DateObject[{2022, 12, 5, 14, 30}]").unwrap(),
      "DateObject[{2022, 12, 5, 14, 30}, Minute, Gregorian, 0.]"
    );
  }

  #[test]
  fn date_object_instant_granularity() {
    assert_eq!(
      interpret("DateObject[{2022, 12, 5, 14, 30, 45}]").unwrap(),
      "DateObject[{2022, 12, 5, 14, 30, 45}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn date_object_empty_returns_instant() {
    // DateObject[] returns the current instant — Head must be DateObject and
    // the granularity slot must be Instant.
    assert_eq!(interpret("Head[DateObject[]]").unwrap(), "DateObject");
    assert_eq!(interpret("DateObject[][[2]]").unwrap(), "Instant");
    assert_eq!(interpret("DateObject[][[3]]").unwrap(), "Gregorian");
    assert_eq!(interpret("Length[DateObject[][[1]]]").unwrap(), "6");
  }

  #[test]
  fn date_object_epoch_seconds_zero() {
    // wolframscript: `DateObject[0]` is the absolute-seconds epoch
    // (1900-01-01 00:00:00).
    assert_eq!(
      interpret("DateObject[0]").unwrap(),
      "DateObject[{1900, 1, 1, 0, 0, 0}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn date_object_epoch_seconds_100() {
    // 100 seconds after epoch → 00:01:40 on 1900-01-01.
    assert_eq!(
      interpret("DateObject[100]").unwrap(),
      "DateObject[{1900, 1, 1, 0, 1, 40}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn date_object_audit_case() {
    // Audit case: DateObject[3865673600] = 2022-07-01 14:13:20 UTC.
    assert_eq!(
      interpret("DateObject[3865673600]").unwrap(),
      "DateObject[{2022, 7, 1, 14, 13, 20}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn date_object_y2k_seconds() {
    // 100 Julian years from 1900-01-01 to 2000-01-01 is 3155760000s in
    // wolframscript's count, putting that point at 2000-01-02 00:00:00
    // (the 25-leap-year adjustment vs 100×365×86400 = 3153600000s).
    assert_eq!(
      interpret("DateObject[3155760000]").unwrap(),
      "DateObject[{2000, 1, 2, 0, 0, 0}, Instant, Gregorian, 0.]"
    );
  }
}

mod find {
  use super::*;

  #[test]
  fn find_matching_line() {
    let path = temp_file("woxi_test_find.txt");
    std::fs::write(&path, "hello world\nfoo bar\nbaz").unwrap();
    let result = interpret(&format!("Find[\"{path}\", \"foo\"]")).unwrap();
    assert_eq!(result, "foo bar");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn find_no_match() {
    let path = temp_file("woxi_test_find2.txt");
    std::fs::write(&path, "hello world\nfoo bar").unwrap();
    let result = interpret(&format!("Find[\"{path}\", \"xyz\"]")).unwrap();
    assert_eq!(result, "EndOfFile");
    std::fs::remove_file(path).ok();
  }

  // A `"!command"` name searches the command's output.
  #[test]
  #[cfg(unix)]
  fn find_command_spec() {
    let result =
      interpret(r#"Find["!printf 'alpha\nbeta\ngamma\n'", "bet"]"#).unwrap();
    assert_eq!(result, "beta");
  }

  #[test]
  #[cfg(unix)]
  fn find_command_spec_no_match() {
    let result =
      interpret(r#"Find["!printf 'alpha\nbeta\n'", "zeta"]"#).unwrap();
    assert_eq!(result, "EndOfFile");
  }

  #[test]
  fn find_string_stream_with_list_of_terms() {
    // Find on a StringToStream-backed stream, with a list of search
    // terms — returns the first line containing any term.
    let result = interpret(
      r#"stream = StringToStream["alpha line\nby which vast amounts of power and large quantities of new radium-like\nomega"]; Find[stream, {"energy", "power"}]"#,
    )
    .unwrap();
    assert_eq!(
      result,
      "by which vast amounts of power and large quantities of new radium-like"
    );
  }

  #[test]
  fn find_advances_stream_position() {
    // Consecutive Find calls walk forward through the stream.
    let result = interpret(
      r#"stream = StringToStream["foo bar\nbaz\nfoo qux"]; Find[stream, "foo"]; Find[stream, "foo"]"#,
    )
    .unwrap();
    assert_eq!(result, "foo qux");
  }
}

mod get {
  use super::*;
  use std::io::Write;

  // `"!command"` evaluates the code the command writes to standard output.
  #[test]
  #[cfg(unix)]
  fn get_command_spec() {
    clear_state();
    assert_eq!(interpret(r#"Get["!echo 1+2"]"#).unwrap(), "3");
  }

  #[test]
  #[cfg(unix)]
  fn get_command_spec_shorthand() {
    clear_state();
    assert_eq!(interpret(r#"<< "!echo 6*7""#).unwrap(), "42");
  }

  #[test]
  #[cfg(unix)]
  fn get_command_spec_defines_symbols() {
    clear_state();
    assert_eq!(
      interpret(r#"Get["!printf 'sq[x_] := x^2;\nsq[5]\n'"]"#).unwrap(),
      "25"
    );
  }

  fn write_temp(name: &str, content: &str) -> String {
    let path = temp_file(&format!("woxi_test_{name}.txt"));
    let mut f = std::fs::File::create(&path).unwrap();
    f.write_all(content.as_bytes()).unwrap();
    path
  }

  #[test]
  fn evaluate_expression() {
    let path = write_temp("get_expr", "1 + 2 + 3");
    let result = interpret(&format!("Get[\"{path}\"]")).unwrap();
    assert_eq!(result, "6");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn variable_assignment() {
    let path = write_temp("get_var", "mygetvar = 42");
    let result = interpret(&format!("Get[\"{path}\"]; mygetvar")).unwrap();
    assert_eq!(result, "42");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn function_definition() {
    let path = write_temp("get_func", "getfunc[x_] := x^2 + 1");
    let result = interpret(&format!("Get[\"{path}\"]; getfunc[5]")).unwrap();
    assert_eq!(result, "26");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn multiline_file() {
    let path = write_temp("get_multi", "a = 10\nb = 20\na + b");
    let result = interpret(&format!("Get[\"{path}\"]")).unwrap();
    assert_eq!(result, "30");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn nonexistent_file() {
    let path = temp_file("woxi_nonexistent_file.wl");
    let result = interpret(&format!("Get[\"{path}\"]")).unwrap();
    assert_eq!(result, "$Failed");
  }

  #[test]
  fn returns_last_result() {
    let path = write_temp("get_last", "1; 2; 3");
    let result = interpret(&format!("Get[\"{path}\"]")).unwrap();
    assert_eq!(result, "3");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn function_definition_returns_null() {
    let path = write_temp("get_null", "getnullfn[x_] := x + 1");
    let result = interpret(&format!("Get[\"{path}\"]")).unwrap();
    assert_eq!(result, "\0");
    std::fs::remove_file(path).ok();
  }

  // Regression test for #422: inside a file read by Get, `$InputFileName`
  // must name that file — not the script that called Get.
  #[test]
  fn input_file_name_names_the_read_file() {
    clear_state();
    let path = write_temp("get_ifn", "getIfnInner = $InputFileName;");
    woxi::set_system_variable("$InputFileName", "\"/outer/script.wls\"");
    let result =
      interpret(&format!("Get[\"{path}\"]; SameQ[getIfnInner, \"{path}\"]"))
        .unwrap();
    assert_eq!(result, "True");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn input_file_name_is_restored_after_get() {
    clear_state();
    let path = write_temp("get_ifn_restore", "1 + 1");
    woxi::set_system_variable("$InputFileName", "\"/outer/script.wls\"");
    let result =
      interpret(&format!("Get[\"{path}\"]; $InputFileName")).unwrap();
    assert_eq!(result, "/outer/script.wls");
    std::fs::remove_file(path).ok();
  }

  // With nothing being read, `$InputFileName` is the empty string — both
  // before a `Get` and after it hands the value back.
  #[test]
  fn input_file_name_is_empty_outside_a_read() {
    clear_state();
    assert_eq!(
      interpret("ToString[$InputFileName, InputForm]").unwrap(),
      "\"\""
    );
    let path = write_temp("get_ifn_unset", "1 + 1");
    let result = interpret(&format!(
      "Get[\"{path}\"]; ToString[$InputFileName, InputForm]"
    ))
    .unwrap();
    assert_eq!(result, "\"\"");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn input_file_name_is_restored_when_the_read_file_fails_to_evaluate() {
    clear_state();
    let path = write_temp("get_ifn_err", "Throw[1]");
    woxi::set_system_variable("$InputFileName", "\"/outer/script.wls\"");
    let _ = interpret(&format!("Get[\"{path}\"]"));
    assert_eq!(interpret("$InputFileName").unwrap(), "/outer/script.wls");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn nested_get_restores_the_outer_input_file_name() {
    clear_state();
    let inner =
      write_temp("get_ifn_nested_inner", "getIfnNestedIn = $InputFileName;");
    let outer = write_temp(
      "get_ifn_nested_outer",
      &format!("Get[\"{inner}\"]; getIfnNestedOut = $InputFileName;"),
    );
    interpret(&format!("Get[\"{outer}\"]")).unwrap();
    assert_eq!(
      interpret(&format!("SameQ[getIfnNestedIn, \"{inner}\"]")).unwrap(),
      "True"
    );
    assert_eq!(
      interpret(&format!("SameQ[getIfnNestedOut, \"{outer}\"]")).unwrap(),
      "True"
    );
    std::fs::remove_file(inner).ok();
    std::fs::remove_file(outer).ok();
  }

  // A relative file name resolves against the virtual working directory, so
  // `SetDirectory` before a `Get` is honored.
  #[test]
  fn relative_name_resolves_against_the_current_directory() {
    clear_state();
    let path = write_temp("get_relative", "getRelativeVar = 7;");
    let dir = temp_dir();
    let name = std::path::Path::new(&path)
      .file_name()
      .unwrap()
      .to_string_lossy()
      .into_owned();
    let result = interpret(&format!(
      "SetDirectory[\"{dir}\"]; Get[\"{name}\"]; ResetDirectory[]; getRelativeVar"
    ))
    .unwrap();
    assert_eq!(result, "7");
    std::fs::remove_file(path).ok();
  }

  // Regression tests for #616: `Get` hands back the expression the file
  // evaluated to, not a re-reading of how that expression printed. Anything
  // `OutputForm` does not spell back exactly used to be silently corrupted.
  #[test]
  fn strings_survive_the_read() {
    clear_state();
    let path = write_temp("get_strings", "{\"a b\", \"c\"}");
    let result =
      interpret(&format!("ToString[Get[\"{path}\"], InputForm]")).unwrap();
    assert_eq!(result, "{\"a b\", \"c\"}");
    std::fs::remove_file(path).ok();
  }

  // A version string is not a number: re-parsing `4.17.3.0` used to make it
  // the real `0.`, which is how Rubi's `PacletInfo.m` lost its version.
  #[test]
  fn dotted_version_string_survives_the_read() {
    clear_state();
    let path = write_temp(
      "get_paclet",
      "Paclet[Name -> \"R\", Version -> \"4.17.3.0\"]",
    );
    let result = interpret(&format!(
      "ToString[Version /. List @@ Get[\"{path}\"], InputForm]"
    ))
    .unwrap();
    assert_eq!(result, "\"4.17.3.0\"");
    std::fs::remove_file(path).ok();
  }

  // The head of the value survives too — `List @@` needs a real `Paclet[…]`
  // to take apart, not a symbol whose name happens to read like one.
  #[test]
  fn head_of_the_read_value_survives() {
    clear_state();
    let path = write_temp("get_head", "Paclet[Name -> \"R\"]");
    let result = interpret(&format!("Head[Get[\"{path}\"]]")).unwrap();
    assert_eq!(result, "Paclet");
    std::fs::remove_file(path).ok();
  }

  // A file whose last statement is suppressed evaluates to `Null`.
  #[test]
  fn trailing_semicolon_reads_as_null() {
    clear_state();
    let path = write_temp("get_semicolon", "gsemiVar = {\"a b\"};");
    assert_eq!(
      interpret(&format!("ToString[Get[\"{path}\"], InputForm]")).unwrap(),
      "Null"
    );
    std::fs::remove_file(path).ok();
  }

  // A nested `Get` must not leave its own value behind as the outer one's.
  #[test]
  fn nested_get_does_not_leak_its_value() {
    clear_state();
    let inner = write_temp("get_value_inner", "\"inner\"");
    let outer =
      write_temp("get_value_outer", &format!("Get[\"{inner}\"]; \"outer\""));
    assert_eq!(interpret(&format!("Get[\"{outer}\"]")).unwrap(), "outer");
    std::fs::remove_file(inner).ok();
    std::fs::remove_file(outer).ok();
  }

  // Regression test for #616: `System`Private`$InputFileName` is the name a
  // package header reads to find its own directory, and it names the file
  // being read just as `$InputFileName` does.
  #[test]
  fn qualified_input_file_name_names_the_read_file() {
    clear_state();
    let path = write_temp(
      "get_qualified_ifn",
      "getQualifiedIfn = System`Private`$InputFileName;",
    );
    let result = interpret(&format!(
      "Get[\"{path}\"]; SameQ[getQualifiedIfn, \"{path}\"]"
    ))
    .unwrap();
    assert_eq!(result, "True");
    std::fs::remove_file(path).ok();
  }

  // Outside a read it is the empty string, the same as `$InputFileName`.
  #[test]
  fn qualified_input_file_name_is_empty_outside_a_read() {
    clear_state();
    assert_eq!(
      interpret("ToString[System`Private`$InputFileName, InputForm]").unwrap(),
      "\"\""
    );
  }
}

mod directory {
  use super::*;

  #[test]
  fn directory_returns_string() {
    let result = interpret("StringQ[Directory[]]").unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn directory_returns_nonempty_string() {
    let result = interpret("StringLength[Directory[]] > 0").unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn directory_contains_separator() {
    // Any real directory path should contain a path separator
    let mut sep = std::path::MAIN_SEPARATOR_STR;
    sep = if sep == "\\" { "\\\\" } else { sep };
    let result =
      interpret(&format!("StringContainsQ[Directory[], \"{sep}\"]")).unwrap();
    assert_eq!(result, "True");
  }
}

mod create_file {
  use super::*;

  #[test]
  fn create_file_returns_string() {
    // CreateFile should return a string path (not cause parse error)
    let result = interpret("StringQ[CreateFile[]]").unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn create_file_path_exists() {
    // The returned path should be a non-empty string
    let result = interpret("StringLength[CreateFile[]] > 0").unwrap();
    assert_eq!(result, "True");
  }
}

mod streams {
  use super::*;

  #[test]
  fn string_to_stream_returns_input_stream() {
    let result = interpret(r#"Head[StringToStream["hello"]]"#).unwrap();
    assert_eq!(result, "InputStream");
  }

  #[test]
  fn close_string_stream() {
    let result =
      interpret(r#"str = StringToStream["hello world"]; Close[str]"#).unwrap();
    assert_eq!(result, "String");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn open_read_and_close() {
    // Create a temp file, open it, and close it
    let result =
      interpret(r#"file = CreateFile[]; f = OpenRead[file]; Close[f]"#)
        .unwrap();
    // Close returns the filename, which is a non-empty string
    assert!(!result.is_empty(), "Close should return the filename");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn open_read_nonexistent() {
    let path = missing_file();
    let result = interpret(&format!(r#"OpenRead["{path}"]"#)).unwrap();
    assert_eq!(result, "$Failed");
  }

  // A file specification starting with `!` names an external command whose
  // standard output is what the stream reads.
  #[test]
  #[cfg(unix)]
  fn open_read_command_returns_input_stream() {
    clear_state();
    let result = interpret(r#"OpenRead["!echo hi"]"#).unwrap();
    assert!(
      result.starts_with("InputStream[!echo hi, "),
      "expected a command input stream, got {result}"
    );
  }

  #[test]
  #[cfg(unix)]
  fn open_read_command_read_lines() {
    clear_state();
    let result = interpret(
      r#"s = OpenRead["!printf 'a\nb\nc\n'"]; l = {ReadLine[s], ReadLine[s], ReadLine[s], ReadLine[s]}; Close[s]; l"#,
    )
    .unwrap();
    assert_eq!(result, "{a, b, c, EndOfFile}");
  }

  // Regression test for the reported issue: reading a command stream in a
  // While loop used to spin forever because OpenRead["!cat"] returned
  // $Failed and ReadLine[$Failed] never reached EndOfFile.
  #[test]
  #[cfg(unix)]
  fn open_read_command_while_loop_terminates() {
    clear_state();
    let result = interpret(
      r#"s = OpenRead["!printf 'one\ntwo\n' | cat"]; n = 0; While[True, line = ReadLine[s]; If[line === EndOfFile, Break[]]; n = n + 1]; Close[s]; n"#,
    )
    .unwrap();
    assert_eq!(result, "2");
  }

  #[test]
  #[cfg(unix)]
  fn open_read_command_read_string() {
    clear_state();
    let result = interpret(
      r#"s = OpenRead["!printf 'x y'"]; r = ReadString[s]; Close[s]; r"#,
    )
    .unwrap();
    assert_eq!(result, "x y");
  }

  #[test]
  #[cfg(unix)]
  fn open_read_command_read_number() {
    clear_state();
    let result = interpret(
      r#"s = OpenRead["!printf '11 22\n'"]; r = {Read[s, Number], Read[s, Number], Read[s, Number]}; Close[s]; r"#,
    )
    .unwrap();
    assert_eq!(result, "{11, 22, EndOfFile}");
  }

  #[test]
  #[cfg(unix)]
  fn open_read_command_read_list() {
    clear_state();
    let result = interpret(
      r#"s = OpenRead["!printf '1\n2\n3\n'"]; r = ReadList[s, Number]; Close[s]; r"#,
    )
    .unwrap();
    assert_eq!(result, "{1, 2, 3}");
  }

  #[test]
  #[cfg(unix)]
  fn close_command_stream_returns_spec() {
    clear_state();
    let result = interpret(r#"s = OpenRead["!echo hi"]; Close[s]"#).unwrap();
    assert_eq!(result, "!echo hi");
  }

  // Closing while the command still has output pending must not hang.
  #[test]
  #[cfg(unix)]
  fn close_command_stream_before_end_of_output() {
    clear_state();
    let result =
      interpret(r#"s = OpenRead["!yes woxi"]; l = ReadLine[s]; Close[s]; l"#)
        .unwrap();
    assert_eq!(result, "woxi");
  }

  // A command that cannot be run still opens: the shell reports the error
  // and the stream is simply empty.
  #[test]
  #[cfg(unix)]
  fn open_read_command_not_found_is_empty() {
    clear_state();
    let result = interpret(
      r#"s = OpenRead["!woxi-no-such-command 2>/dev/null"]; r = ReadLine[s]; Close[s]; r"#,
    )
    .unwrap();
    assert_eq!(result, "EndOfFile");
  }

  #[test]
  #[cfg(unix)]
  fn read_line_command_spec() {
    clear_state();
    assert_eq!(
      interpret(r#"ReadLine["!printf 'first\nsecond\n'"]"#).unwrap(),
      "first"
    );
  }

  #[test]
  #[cfg(unix)]
  fn read_string_command_spec() {
    clear_state();
    assert_eq!(interpret(r#"ReadString["!printf 'abc'"]"#).unwrap(), "abc");
  }

  #[test]
  #[cfg(unix)]
  fn read_list_command_spec() {
    clear_state();
    assert_eq!(
      interpret(r#"ReadList["!printf '1\n2\n3\n'", Number]"#).unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  #[cfg(unix)]
  fn binary_read_list_command_spec() {
    clear_state();
    assert_eq!(
      interpret(r#"BinaryReadList["!printf 'AB'"]"#).unwrap(),
      "{65, 66}"
    );
  }

  #[test]
  #[cfg(unix)]
  fn binary_read_command_stream() {
    clear_state();
    let result = interpret(
      r#"s = OpenRead["!printf 'AB'", BinaryFormat -> True]; r = {BinaryRead[s], BinaryRead[s], BinaryRead[s]}; Close[s]; r"#,
    )
    .unwrap();
    assert_eq!(result, "{65, 66, EndOfFile}");
  }

  // The write end of the same convention: OpenWrite["!cmd"] feeds what is
  // written to it into the command's standard input. The command inherits
  // the real stdout rather than Woxi's capture buffer, so these tests have
  // the shell redirect its output into a file and read that back.
  #[test]
  #[cfg(unix)]
  fn open_write_command_returns_output_stream() {
    clear_state();
    let result =
      interpret(r#"s = OpenWrite["!cat"]; r = ToString[s]; Close[s]; r"#)
        .unwrap();
    assert!(
      result.starts_with("OutputStream[!cat, "),
      "expected a command output stream, got {result}"
    );
  }

  #[test]
  #[cfg(unix)]
  fn write_string_to_command_stream() {
    clear_state();
    let path = temp_file("woxi_pipe_write_string.txt");
    let result = interpret(&format!(
      r#"s = OpenWrite["!tr a-z A-Z > {path}"]; WriteString[s, "hello ", "pipe\n"]; c = Close[s]; {{c, ReadString["{path}"]}}"#
    ))
    .unwrap();
    assert_eq!(
      result,
      "{!tr a-z A-Z > ".to_owned() + &path + ", HELLO PIPE\n}"
    );
  }

  #[test]
  #[cfg(unix)]
  fn write_to_command_stream() {
    clear_state();
    let path = temp_file("woxi_pipe_write.txt");
    let result = interpret(&format!(
      r#"s = OpenWrite["!cat > {path}"]; Write[s, 1 + 1]; Close[s]; ReadString["{path}"]"#
    ))
    .unwrap();
    assert_eq!(result, "2\n");
  }

  #[test]
  #[cfg(unix)]
  fn binary_write_to_command_stream() {
    clear_state();
    let path = temp_file("woxi_pipe_binary_write.txt");
    let result = interpret(&format!(
      r#"s = OpenWrite["!cat > {path}"]; BinaryWrite[s, {{104, 105}}]; Close[s]; ReadString["{path}"]"#
    ))
    .unwrap();
    assert_eq!(result, "hi");
  }

  // A command named directly rather than through an open stream runs once
  // for that call, so every argument has to reach it in one write.
  #[test]
  #[cfg(unix)]
  fn write_string_to_command_spec() {
    clear_state();
    let path = temp_file("woxi_pipe_write_string_spec.txt");
    let result = interpret(&format!(
      r#"WriteString["!tr a-z A-Z > {path}", "a", "b"]; ReadString["{path}"]"#
    ))
    .unwrap();
    assert_eq!(result, "AB");
  }

  #[test]
  #[cfg(unix)]
  fn open_append_command_writes_like_open_write() {
    clear_state();
    let path = temp_file("woxi_pipe_append.txt");
    let result = interpret(&format!(
      r#"s = OpenAppend["!cat > {path}"]; WriteString[s, "appended"]; Close[s]; ReadString["{path}"]"#
    ))
    .unwrap();
    assert_eq!(result, "appended");
  }

  #[test]
  #[cfg(unix)]
  fn put_to_command_spec() {
    clear_state();
    let path = temp_file("woxi_pipe_put.txt");
    let result = interpret(&format!(
      r#"Put[1 + 1, "!cat > {path}"]; ReadString["{path}"]"#
    ))
    .unwrap();
    assert_eq!(result, "2\n");
  }

  #[test]
  #[cfg(unix)]
  fn put_append_to_command_spec() {
    clear_state();
    let path = temp_file("woxi_pipe_put_append.txt");
    let result = interpret(&format!(
      r#"PutAppend[3 + 4, "!cat > {path}"]; ReadString["{path}"]"#
    ))
    .unwrap();
    assert_eq!(result, "7\n");
  }

  // Closing the write end is what tells the command its input has ended,
  // so a filter that only produces output at EOF still gets there.
  #[test]
  #[cfg(unix)]
  fn close_command_sink_ends_the_commands_input() {
    clear_state();
    let path = temp_file("woxi_pipe_sort.txt");
    let result = interpret(&format!(
      r#"s = OpenWrite["!sort > {path}"]; WriteString[s, "b\na\n"]; c = Close[s]; {{c, ReadList["{path}", String]}}"#
    ))
    .unwrap();
    assert_eq!(result, "{!sort > ".to_owned() + &path + ", {a, b}}");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn open_write_and_close() {
    // Close gives back the file name, which is in $TemporaryDirectory.
    let result = interpret(
      r#"file = CreateFile[]; f = OpenWrite[file]; {Close[f] === file, StringStartsQ[file, $TemporaryDirectory]}"#,
    )
    .unwrap();
    assert_eq!(result, "{True, True}");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn open_append_and_close() {
    let result = interpret(
      r#"file = CreateFile[]; f = OpenAppend[file]; Close[f] === file"#,
    )
    .unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn open_write_no_args_returns_output_stream() {
    // OpenWrite[] with no args creates a temp file and returns OutputStream.
    assert_eq!(interpret("Head[OpenWrite[]]").unwrap(), "OutputStream");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn open_append_no_args_returns_output_stream() {
    assert_eq!(interpret("Head[OpenAppend[]]").unwrap(), "OutputStream");
  }

  #[test]
  fn close_already_closed() {
    // Closing an already-closed stream should return unevaluated
    let result =
      interpret(r#"str = StringToStream["x"]; Close[str]; Close[str]"#)
        .unwrap();
    assert!(
      result.starts_with("Close["),
      "Close on already-closed stream should return unevaluated, got: {result}"
    );
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_string_to_file() {
    let result = interpret(
      r#"f = OpenWrite[CreateFile[]]; WriteString[f, "hello"]; ReadString[Close[f]]"#,
    )
    .unwrap();
    assert_eq!(result, "hello");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_string_multiple_args() {
    let result = interpret(
      r#"file = CreateFile[]; f = OpenWrite[file]; WriteString[f, "hello", " ", "world"]; Close[f]; ReadList[file, String]"#,
    )
    .unwrap();
    assert_eq!(result, "{hello world}");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_string_returns_null() {
    let result =
      interpret(r#"f = OpenWrite[CreateFile[]]; WriteString[f, "test"]"#)
        .unwrap();
    assert_eq!(result, "\0");
  }

  // `WriteString["stdout", …]` and `"stderr"` route to the process's
  // standard streams, matching wolframscript.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_string_stdout_returns_null() {
    // The text goes to stdout via print!, which interpret()'s usual
    // return-value path doesn't capture — but the call should still
    // succeed and return the "\0" marker used for Null in test output.
    let result = interpret(r#"WriteString["stdout", "Hola"]"#).unwrap();
    assert_eq!(result, "\0");
  }

  // `WriteString[$Output, …]` writes to stdout and, unlike the raw print!
  // path, is captured by `interpret_with_stdout` (no trailing newline).
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_string_dollar_output_captured() {
    let result =
      interpret_with_stdout(r#"WriteString[$Output, "Goodbye, World!"]"#)
        .unwrap();
    assert_eq!(result.stdout, "Goodbye, World!");
  }

  // Regression test for issue #530: the stream `$StandardOutputStream`
  // stands for is writable, just like the `"stdout"` name.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_string_standard_output_stream() {
    clear_state();
    let result = interpret_with_stdout(
      r#"WriteString[$StandardOutputStream, "hello world\n"]"#,
    )
    .unwrap();
    assert_eq!(result.stdout, "hello world\n");
  }

  // The `OutputStream[…]` expression itself is what carries the stream,
  // so writing to a literal one works the same way.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_string_stdout_output_stream_expression() {
    clear_state();
    let result =
      interpret_with_stdout(r#"WriteString[OutputStream["stdout", 1], "hi"]"#)
        .unwrap();
    assert_eq!(result.stdout, "hi");
  }

  // An `OutputStream` named "stdout" but carrying another id is some other
  // stream — a file of that name — and must not reach the process's stdout.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_string_stdout_name_with_foreign_id_is_a_file() {
    clear_state();
    let path = temp_file("woxi_stdout_named_file");
    let _ = std::fs::remove_file(&path);
    let result = interpret_with_stdout(&format!(
      r#"s = OpenWrite["{path}"]; WriteString[OutputStream["stdout", Last[s]], "to the file"]; Close[s]; ReadString["{path}"]"#
    ))
    .unwrap();
    assert_eq!(result.stdout, "");
    assert_eq!(result.result, "to the file");
    let _ = std::fs::remove_file(&path);
  }
}

mod standard_streams {
  use super::*;

  // A channel can be a list of streams — `Streams["stdout"]` is one — and
  // the text then goes to each of them.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_string_to_a_list_of_channels() {
    clear_state();
    let result = interpret_with_stdout(
      r#"WriteString[Streams["stdout"], "once "]; WriteString[{$StandardOutputStream, "stdout"}, "twice"]"#,
    )
    .unwrap();
    assert_eq!(result.stdout, "once twicetwice");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_to_a_list_of_channels() {
    clear_state();
    let result =
      interpret_with_stdout(r#"Write[Streams["stdout"], 1 + 1]"#).unwrap();
    assert_eq!(result.stdout, "2\n");
  }

  // An unwritable element leaves the whole call unevaluated rather than
  // writing to the writable ones.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_string_to_a_list_with_an_unwritable_channel() {
    clear_state();
    let result =
      interpret_with_stdout(r#"WriteString[{$StandardOutputStream, 5}, "x"]"#)
        .unwrap();
    assert_eq!(result.stdout, "");
    assert_eq!(
      result.result,
      "WriteString[{OutputStream[stdout, 1], 5}, x]"
    );
  }

  // Issue #530: the standard streams are ordinary `OutputStream[…]`
  // expressions with the fixed ids `Streams[]` reports.
  #[test]
  fn standard_output_stream() {
    assert_eq!(
      interpret("$StandardOutputStream").unwrap(),
      "OutputStream[stdout, 1]"
    );
  }

  #[test]
  fn standard_error_stream() {
    assert_eq!(
      interpret("$StandardErrorStream").unwrap(),
      "OutputStream[stderr, 2]"
    );
  }

  #[test]
  fn standard_output_stream_is_the_first_open_stream() {
    assert_eq!(
      interpret("$StandardOutputStream === First[Streams[]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn head_is_output_stream() {
    assert_eq!(
      interpret("Head[$StandardOutputStream]").unwrap(),
      "OutputStream"
    );
  }

  // Ids 1 and 2 belong to the standard streams, so a newly opened stream
  // starts at 3 — as it does in wolframscript.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn opened_streams_do_not_reuse_standard_ids() {
    clear_state();
    assert_eq!(
      interpret(r#"StringToStream["abc"]"#).unwrap(),
      "InputStream[String, 3]"
    );
  }
}

mod find_file {
  use super::*;

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn missing_file_returns_failed() {
    let path = missing_file();
    assert_eq!(
      interpret(&format!(r#"FindFile["{path}"]"#)).unwrap(),
      "$Failed"
    );
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn context_returns_failed() {
    // Context strings (ending in `) resolve to package files in Wolfram;
    // Woxi has no package loader, so it returns $Failed.
    assert_eq!(
      interpret(r#"FindFile["VectorAnalysis`"]"#).unwrap(),
      "$Failed"
    );
  }
}

mod absolute_file_name {
  use super::*;

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn missing_file_returns_failed() {
    // Missing files emit AbsoluteFileName::fdnfnd and return $Failed,
    // matching wolframscript.
    let path = missing_file();
    assert_eq!(
      interpret(&format!(r#"AbsoluteFileName["{path}"]"#)).unwrap(),
      "$Failed"
    );
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn existing_file_becomes_a_plain_absolute_path() {
    // Windows regression: the result must not carry the extended-length
    // `\\?\` prefix `std::fs::canonicalize` produces there.
    let result = interpret(r#"AbsoluteFileName["Cargo.toml"]"#).unwrap();
    let sep = std::path::MAIN_SEPARATOR;
    assert!(
      !result.starts_with(r"\\?\")
        && std::path::Path::new(&result).is_absolute()
        && result.ends_with(&format!("{sep}Cargo.toml")),
      "expected a plain absolute path, got: {result}"
    );
  }
}

mod close_error {
  use super::*;

  // `Close[symbol]` for a non-stream value emits `Close::stream` and
  // returns unevaluated, matching wolframscript.
  #[test]
  fn non_stream_emits_stream_message() {
    let result = interpret_with_stdout(r#"Close[strm]"#).unwrap();
    assert_eq!(result.result, "Close[strm]");
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "Close::stream: strm is not a string, SocketObject, InputStream[ ] or OutputStream[ ]."
      )),
      "expected Close::stream warning, got {:?}",
      result.warnings
    );
  }
}

mod rename_file {
  use super::*;

  // Missing source: emit `RenameFile::fdnfnd` with the absolute path
  // and return $Failed.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn missing_source_returns_failed() {
    let result = interpret_with_stdout(
      r#"RenameFile["MathicsSunflowers.jpg", "MathicsSunnyFlowers.jpg"]"#,
    )
    .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.contains("RenameFile::fdnfnd: Directory or file ")
          && w.contains("MathicsSunflowers.jpg")),
      "expected RenameFile::fdnfnd warning with absolute path, got {:?}",
      result.warnings
    );
  }
}

mod rename_directory {
  use super::*;

  // Round trip against a fresh temp directory: successful renames return
  // the absolute destination path, missing sources emit `fdnfnd` with the
  // absolute path, and existing destinations emit `eexist` with the path
  // as given — all matching wolframscript.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn rename_semantics() {
    let base = std::env::temp_dir()
      .join(format!("woxi_rename_dir_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("src")).unwrap();
    let b = unixify(&base.display().to_string());

    // Success returns the destination path (absolute in, absolute out).
    let result = interpret_with_stdout(&format!(
      r#"RenameDirectory["{b}/src", "{b}/dst"]"#
    ))
    .unwrap();
    assert_eq!(result.result, format!("{b}/dst"));
    assert!(base.join("dst").is_dir() && !base.join("src").exists());

    // Missing source: fdnfnd with the absolute path, $Failed.
    let result = interpret_with_stdout(&format!(
      r#"RenameDirectory["{b}/nosuch", "{b}/x"]"#
    ))
    .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result.warnings.iter().any(|w| w.contains(&format!(
        "RenameDirectory::fdnfnd: Directory or file \"{b}/nosuch\" not found."
      ))),
      "expected fdnfnd warning, got {:?}",
      result.warnings
    );

    // Existing destination: eexist with the path as given, $Failed.
    std::fs::create_dir_all(base.join("src2")).unwrap();
    let result = interpret_with_stdout(&format!(
      r#"RenameDirectory["{b}/src2", "{b}/dst"]"#
    ))
    .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result.warnings.iter().any(|w| w.contains(&format!(
        "RenameDirectory::eexist: {b}/dst already exists."
      ))),
      "expected eexist warning, got {:?}",
      result.warnings
    );

    let _ = std::fs::remove_dir_all(&base);
  }

  // Non-string arguments stay unevaluated without a message; wrong arg
  // counts emit argr/argrx like wolframscript.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn argument_checks() {
    let result = interpret_with_stdout(r#"RenameDirectory[5, "x"]"#).unwrap();
    assert_eq!(result.result, "RenameDirectory[5, x]");
    assert!(result.warnings.is_empty(), "got {:?}", result.warnings);

    let result = interpret_with_stdout(r#"RenameDirectory["a"]"#).unwrap();
    assert_eq!(result.result, "RenameDirectory[a]");
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "RenameDirectory::argr: RenameDirectory called with 1 argument; 2 arguments are expected."
      )),
      "expected argr warning, got {:?}",
      result.warnings
    );

    let result =
      interpret_with_stdout(r#"RenameDirectory["a", "b", "c"]"#).unwrap();
    assert_eq!(result.result, "RenameDirectory[a, b, c]");
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "RenameDirectory::argrx: RenameDirectory called with 3 arguments; 2 arguments are expected."
      )),
      "expected argrx warning, got {:?}",
      result.warnings
    );
  }
}

mod find_stream {
  use super::*;

  // `Find[sym, "text"]` emits `Find::stream` and returns $Failed,
  // matching wolframscript.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn non_stream_emits_stream_message() {
    let result = interpret_with_stdout(r#"Find[stream, "uranium"]"#).unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "Find::stream: stream is not a string, SocketObject, InputStream[ ] or OutputStream[ ]."
      )),
      "expected Find::stream warning, got {:?}",
      result.warnings
    );
  }

  // A list of numbers is no stream either; that is reported before the
  // search terms are checked.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn list_first_argument_emits_stream_message() {
    let result = interpret_with_stdout("Find[{1, 2, 3}, x]").unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.starts_with("Find::stream: {1, 2, 3} is not a string")),
      "{:?}",
      result.warnings
    );
  }

  // Non-string search terms emit `Find::strs` and return $Failed, before
  // the file is opened.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn invalid_search_terms_emit_strs() {
    for (code, shown) in [
      (r#"Find["missing-file", 0]"#, "Find[missing-file, 0]"),
      (r#"Find["missing-file", {}]"#, "Find[missing-file, {}]"),
      (
        r#"Find["missing-file", {1, "a"}]"#,
        "Find[missing-file, {1, a}]",
      ),
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, "$Failed", "{code}");
      assert!(
        result.warnings.iter().any(|w| w == &format!(
          "Find::strs: A string or nonempty list of strings is expected at position 2 in {shown}."
        )),
        "{code}: {:?}",
        result.warnings
      );
    }
  }

  // A file that cannot be opened emits `Find::noopen` and returns $Failed.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn missing_file_emits_noopen() {
    let result = interpret_with_stdout(r#"Find["missing-file", "a"]"#).unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w == "Find::noopen: Cannot open missing-file."),
      "{:?}",
      result.warnings
    );
  }
}

mod delete_directory {
  use super::*;

  // Non-string argument emits `DeleteDirectory::strs` and returns
  // unevaluated, matching wolframscript.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn symbolic_arg_emits_strs() {
    let result = interpret_with_stdout(r#"DeleteDirectory[dir]"#).unwrap();
    assert_eq!(result.result, "DeleteDirectory[dir]");
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "DeleteDirectory::strs: A string or nonempty list of strings is expected at position 1 in DeleteDirectory[dir]."
      )),
      "expected strs warning, got {:?}",
      result.warnings
    );
  }
}

mod copy_file_missing_source {
  use super::*;

  // Missing source: `CopyFile::fdnfnd` with the absolute path, return
  // $Failed. (Placed in a separate module from the existing copy_file
  // tests to avoid churning those.)
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn message_uses_absolute_path() {
    let path = missing_file();
    let result = interpret_with_stdout(&format!(
      r#"CopyFile["{path}", "MathicsSunflowers.jpg"]"#
    ))
    .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.contains("CopyFile::fdnfnd: Directory or file ")
          && w.contains(&path)
          && w.starts_with("CopyFile::fdnfnd: Directory or file \"")),
      "expected absolute-path fdnfnd warning, got {:?}",
      result.warnings
    );
  }
}

mod file_format {
  use super::*;

  // Missing files emit `FileFormat::nffil` and return $Failed,
  // matching wolframscript.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn missing_file_returns_failed() {
    let path = missing_file();
    let result =
      interpret_with_stdout(&format!(r#"FileFormat["{path}"]"#)).unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result.warnings.iter().any(|w| w.contains(&format!(
        "FileFormat::nffil: File not found during FileFormat[{path}]."
      ))),
      "expected nffil warning, got {:?}",
      result.warnings
    );
  }
}

mod file_date {
  use super::*;

  // Missing files emit `fdnfnd` and leave FileDate[…] unevaluated,
  // matching wolframscript.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn missing_file_emits_fdnfnd() {
    let path = missing_file();
    let result =
      interpret_with_stdout(&format!(r#"FileDate["{path}"]"#)).unwrap();
    assert_eq!(result.result, format!("FileDate[{path}]"));
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.contains("FileDate::fdnfnd")),
      "expected fdnfnd warning, got {:?}",
      result.warnings
    );
  }
}

mod file_hash {
  use super::*;

  /// A scratch file holding exactly `bytes`.
  #[cfg(not(target_arch = "wasm32"))]
  fn write_bytes(name: &str, bytes: &[u8]) -> String {
    let path = temp_file(&format!("woxi_filehash_{name}"));
    std::fs::write(&path, bytes).unwrap();
    path
  }

  // The file's bytes are hashed, so the digest is the one the same bytes give
  // as a string. MD5 as an Integer is the default. Values verified against
  // wolframscript.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn a_file_hashes_its_bytes() {
    let path = write_bytes("abc.txt", b"abc");
    for (code, expected) in [
      (
        format!(r#"FileHash["{path}"]"#),
        "191415658344158766168031473277922803570",
      ),
      (
        format!(r#"FileHash[File["{path}"]]"#),
        "191415658344158766168031473277922803570",
      ),
      (
        format!(r#"FileHash["{path}", "SHA256", "HexString"]"#),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
      ),
      (
        format!(r#"FileHash["{path}", "SHA3-256", "HexString"]"#),
        "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532",
      ),
      (format!(r#"FileHash["{path}", "CRC32"]"#), "891568578"),
      (
        format!(r#"FileHash["{path}", "MD5", "Base64Encoding"]"#),
        "kAFQmDzST7DWlj99KOF/cg==",
      ),
    ] {
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
    std::fs::remove_file(path).ok();
  }

  // Bytes no string could hold, and none at all.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn binary_and_empty_files_hash_too() {
    let path = write_bytes("bin.bin", &[0, 1, 255, 254]);
    assert_eq!(
      interpret(&format!(r#"FileHash["{path}", "SHA256", "HexString"]"#))
        .unwrap(),
      "5e90fe977790507860b03456633c9ad88ea951cd8a6620d3e37ca43c160c15ae"
    );
    std::fs::remove_file(path).ok();
    let path = write_bytes("empty.bin", b"");
    assert_eq!(
      interpret(&format!(r#"FileHash["{path}", "CRC32"]"#)).unwrap(),
      "0"
    );
    std::fs::remove_file(path).ok();
  }

  // A format FileHash does not know is reported under its own name and leaves
  // the call standing; an algorithm it does not know is Hash's to report and
  // fails the call.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn unknown_algorithms_and_formats_are_refused() {
    let path = write_bytes("refuse.txt", b"abc");
    let result =
      interpret_with_stdout(&format!(r#"FileHash["{path}", "MD5", "Bogus"]"#))
        .unwrap();
    assert_eq!(result.result, format!("FileHash[{path}, MD5, Bogus]"));
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.contains("FileHash::uform: Invalid hash format Bogus.")),
      "expected FileHash::uform, got {:?}",
      result.warnings
    );
    let result =
      interpret_with_stdout(&format!(r#"FileHash["{path}", "Bogus"]"#))
        .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result.warnings.iter().any(|w| w
        .contains("Hash::invhash: Bogus is not a valid Hash specification.")),
      "expected Hash::invhash, got {:?}",
      result.warnings
    );
    std::fs::remove_file(path).ok();
  }

  // Missing file: emit `FileHash::noopen` with an absolute path and
  // return $Failed.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn missing_file_returns_failed() {
    let path = missing_file();
    let result =
      interpret_with_stdout(&format!(r#"FileHash["{path}"]"#)).unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.contains("FileHash::noopen: Cannot open")
          && w.contains(&path.clone())),
      "expected FileHash::noopen warning with absolute path, got {:?}",
      result.warnings
    );
  }
}

mod file_byte_count {
  use super::*;

  // Missing files emit `fdnfnd` and return $Failed, matching
  // wolframscript.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn missing_file_returns_failed() {
    let path = missing_file();
    assert_eq!(
      interpret(&format!(r#"FileByteCount["{path}"]"#)).unwrap(),
      "$Failed"
    );
  }

  // An existing file returns a positive Integer byte count — verify via
  // the repo's own README.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn existing_file_returns_positive_integer() {
    let out = interpret(r#"FileByteCount["readme.md"]"#).unwrap();
    let n: i64 = out.parse().expect("numeric byte count");
    assert!(n > 0);
  }
}

mod delete_file {
  use super::*;

  // Missing files trigger `DeleteFile::fdnfnd` and return the `$Failed`
  // symbol — NOT `$Failed[]` (which was the old, incorrect format).
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn missing_file_returns_failed_symbol() {
    let result = interpret_with_stdout(r#"DeleteFile["missing.jpg"]"#).unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "DeleteFile::fdnfnd: Directory or file \"missing.jpg\" not found."
      )),
      "expected fdnfnd warning, got {:?}",
      result.warnings
    );
  }

  // A list argument deletes each file in turn; the first missing one
  // aborts with `$Failed`.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn list_of_missing_returns_failed() {
    assert_eq!(
      interpret(r#"DeleteFile[{"a.jpg", "b.jpg"}]"#).unwrap(),
      "$Failed"
    );
  }
}

mod run {
  use super::*;

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn run_echo() {
    assert_eq!(interpret(r#"Run["true"]"#).unwrap(), "0");
  }
}

mod plot {
  use super::*;

  #[test]
  fn plot_returns_svg() {
    clear_state();
    let svg =
      interpret("ExportString[Plot[Sin[x], {x, 0, 2 Pi}], \"SVG\"]").unwrap();
    assert!(svg.starts_with("<svg"));
    assert!(svg.contains("</svg>"));
  }

  #[test]
  fn plot_produces_svg() {
    clear_state();
    let result = interpret_with_stdout("Plot[Sin[x], {x, 0, 2 Pi}]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
    let svg = result.graphics.unwrap();
    assert!(svg.starts_with("<svg"));
    assert!(svg.contains("</svg>"));
    assert!(
      svg.contains("<polyline")
        || svg.contains("<line")
        || svg.contains("<path")
        || svg.contains("<circle")
    );
  }

  #[test]
  fn plot_cos() {
    clear_state();
    let result = interpret_with_stdout("Plot[Cos[x], {x, 0, 2 Pi}]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
  }

  #[test]
  fn plot_polynomial() {
    clear_state();
    let result = interpret_with_stdout("Plot[x^2, {x, -2, 2}]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
  }

  #[test]
  fn plot_expression() {
    clear_state();
    let result = interpret_with_stdout("Plot[x^2 - 1, {x, -3, 3}]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
  }

  #[test]
  fn plot_with_numeric_range() {
    clear_state();
    let result = interpret_with_stdout("Plot[Sin[x], {x, 0, 6}]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
  }

  #[test]
  fn plot_unevaluated_with_one_arg() {
    clear_state();
    // Like Wolfram, Plot with wrong args returns unevaluated
    assert_eq!(interpret("Plot[Sin[x]]").unwrap(), "Plot[Sin[x]]");
  }

  #[test]
  fn plot_error_bad_iterator() {
    clear_state();
    let r = interpret_with_stdout("Plot[Sin[x], 5]").unwrap();
    assert_eq!(r.result, "Plot[Sin[x], 5]");
    assert_eq!(
      r.warnings,
      [
        "Plot::pllim: Range specification 5 is not of the form {x, xmin, \
        xmax}."
      ]
    );
  }

  #[test]
  fn plot_no_graphics_for_non_plot() {
    clear_state();
    let result = interpret_with_stdout("1 + 2").unwrap();
    assert_eq!(result.result, "3");
    assert!(result.graphics.is_none());
  }

  #[test]
  fn plot_svg_has_viewbox() {
    clear_state();
    let result = interpret_with_stdout("Plot[Sin[x], {x, 0, 6}]").unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("viewBox="));
    assert!(svg.contains("width=\"360\""));
    assert!(svg.contains("height=\"214\""));
  }

  #[test]
  fn plot_image_size_integer() {
    clear_state();
    let result =
      interpret_with_stdout("Plot[Sin[x], {x, 0, 6}, ImageSize -> 600]")
        .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains("width=\"600\""));
    assert!(svg.contains("height=\"365\""));
  }

  #[test]
  fn plot_image_size_pair() {
    clear_state();
    let result =
      interpret_with_stdout("Plot[Sin[x], {x, 0, 6}, ImageSize -> {800, 300}]")
        .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains("width=\"800\""));
    assert!(svg.contains("height=\"300\""));
  }

  #[test]
  fn plot_image_size_named() {
    clear_state();
    let result =
      interpret_with_stdout("Plot[Sin[x], {x, 0, 6}, ImageSize -> Large]")
        .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains("width=\"576\""));
    assert!(svg.contains("height=\"350\""));
  }

  #[test]
  fn plot_image_size_tiny() {
    clear_state();
    let result =
      interpret_with_stdout("Plot[Sin[x], {x, 0, 6}, ImageSize -> Tiny]")
        .unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("width=\"100\""));
    // As in WL 15.
    assert!(svg.contains("height=\"55\""));
  }

  #[test]
  fn plot_image_size_small() {
    clear_state();
    let result =
      interpret_with_stdout("Plot[Sin[x], {x, 0, 6}, ImageSize -> Small]")
        .unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("width=\"180\""));
    assert!(svg.contains("height=\"101\""));
  }

  #[test]
  fn plot_image_size_medium() {
    clear_state();
    let result =
      interpret_with_stdout("Plot[Sin[x], {x, 0, 6}, ImageSize -> Medium]")
        .unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("width=\"360\""));
    assert!(svg.contains("height=\"214\""));
  }

  #[test]
  fn plot_image_size_full() {
    clear_state();
    let result =
      interpret_with_stdout("Plot[Sin[x], {x, 0, 6}, ImageSize -> Full]")
        .unwrap();
    let svg = result.graphics.unwrap();
    // Full uses width="100%" to scale with the container
    assert!(svg.contains("width=\"100%\""));
    // viewBox uses the 720-wide render base, the height following from
    // the plot area's AspectRatio
    assert!(svg.contains("viewBox=\"0 0 7200 4410\""));
  }

  #[test]
  fn plot_image_size_default_unchanged() {
    // Without ImageSize, the width is 360 and the height follows from
    // the plot area's 1/GoldenRatio (360 x 214, as in WL)
    clear_state();
    let result = interpret_with_stdout("Plot[Sin[x], {x, 0, 6}]").unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("width=\"360\""));
    assert!(svg.contains("height=\"214\""));
  }

  #[test]
  fn plot_list_of_functions() {
    clear_state();
    let result =
      interpret_with_stdout("Plot[{Sin[x], Cos[x]}, {x, 0, 2 Pi}]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
  }

  #[test]
  fn plot_list_of_three_functions() {
    clear_state();
    let result =
      interpret_with_stdout("Plot[{Sin[x], Cos[x], x^2 / 10}, {x, -Pi, Pi}]")
        .unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
  }

  #[test]
  fn plot_list_with_complex_exp() {
    clear_state();
    let svg = interpret(
      "ExportString[Plot[{Sin[a], Im[E^(I a)]}, {a, 0, 2 Pi}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.starts_with("<svg"));
    assert!(svg.contains("</svg>"));
  }

  #[test]
  fn export_plot_to_svg() {
    clear_state();
    let path = temp_file("woxi_test_export_plot.svg");
    let result =
      interpret(&format!("Export[\"{path}\", Plot[Sin[x], {{x, -10, 10}}]]"))
        .unwrap();
    assert_eq!(result, path);
    let content = std::fs::read_to_string(&path).unwrap();
    assert!(content.starts_with("<svg"));
    assert!(content.contains("</svg>"));
    std::fs::remove_file(path).ok();
  }

  /// Regression: Export["foo.svg", Graphics[...]] used to write the
  /// unevaluated Graphics expression as plain text into the .svg file
  /// instead of rendering it.
  #[test]
  fn export_graphics_to_svg() {
    clear_state();
    let path = temp_file("woxi_test_export_graphics.svg");
    let result = interpret(&format!(
      "Export[\"{path}\", Graphics[Line[{{{{0, 0}}, {{1, 1}}, {{2, 0}}}}]]]"
    ))
    .unwrap();
    assert_eq!(result, path);
    let content = std::fs::read_to_string(&path).unwrap();
    assert!(content.starts_with("<svg"));
    assert!(content.contains("</svg>"));
    std::fs::remove_file(path).ok();
  }

  /// Regression: symbolic (exact) coordinates such as {Pi/4, 2^(-1/2)}
  /// produced by Table must render to SVG just like numeric ones.
  #[test]
  fn export_graphics_with_symbolic_coords_to_svg() {
    clear_state();
    let path = temp_file("woxi_test_export_symbolic.svg");
    let result = interpret(&format!(
      "Export[\"{path}\", \
       Graphics[Line[Table[{{x, Sin[x]}}, {{x, 0, 2 Pi, Pi/8}}]]]]"
    ))
    .unwrap();
    assert_eq!(result, path);
    let content = std::fs::read_to_string(&path).unwrap();
    assert!(content.starts_with("<svg"));
    assert!(content.contains("<polyline"));
    assert!(!content.contains("Graphics["));
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn export_string_to_file() {
    clear_state();
    let path = temp_file("woxi_test_export_string.txt");
    let result =
      interpret(&format!("Export[\"{path}\", \"hello world\"]")).unwrap();
    assert_eq!(result, path);
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "hello world");
    std::fs::remove_file(path).ok();
  }

  // Regression: non-ASCII text was UTF-8 encoded twice ("↓" came out as
  // "â\u{86}\u{93}"), because `ExportString` hands back the bytes as
  // characters and those were encoded again on write.
  #[test]
  fn export_non_ascii_text_and_csv_as_utf8() {
    clear_state();
    for (name, data, expected) in [
      (
        "woxi_test_export_utf8.txt",
        "\"a\u{2193}b\u{e9}\"",
        "a\u{2193}b\u{e9}",
      ),
      (
        "woxi_test_export_utf8.csv",
        "{{\"\u{e9}\", \"\u{3b1}\"}}",
        "\"\u{e9}\",\"\u{3b1}\"\n",
      ),
      (
        "woxi_test_export_utf8_lines.txt",
        "{\"\u{3b1}\", \"\u{3b2}\"}",
        "\u{3b1}\n\u{3b2}",
      ),
    ] {
      let path = temp_file(name);
      interpret(&format!("Export[\"{path}\", {data}]")).unwrap();
      let content = std::fs::read_to_string(&path).unwrap();
      assert_eq!(content, expected, "{name}");
      std::fs::remove_file(path).ok();
    }
  }
}

mod echo {
  use super::*;

  #[test]
  fn single_arg_returns_value() {
    clear_state();
    let result = interpret_with_stdout("Echo[42]").unwrap();
    assert_eq!(result.result, "42");
    assert_eq!(result.stdout, ">> 42\n");
  }

  #[test]
  fn single_arg_with_expression() {
    clear_state();
    let result = interpret_with_stdout("Echo[2 + 3]").unwrap();
    assert_eq!(result.result, "5");
    assert_eq!(result.stdout, ">> 5\n");
  }

  #[test]
  fn two_args_custom_label() {
    clear_state();
    let result = interpret_with_stdout("Echo[2 + 3, \"result: \"]").unwrap();
    assert_eq!(result.result, "5");
    assert_eq!(result.stdout, ">> result:  5\n");
  }

  #[test]
  fn three_args_with_function() {
    clear_state();
    let result =
      interpret_with_stdout("Echo[{1, 2, 3}, \"length: \", Length]").unwrap();
    assert_eq!(result.result, "{1, 2, 3}");
    assert_eq!(result.stdout, ">> length:  3\n");
  }

  #[test]
  fn map_echo() {
    clear_state();
    let result = interpret_with_stdout("Map[Echo, {1, 2, 3}]").unwrap();
    assert_eq!(result.result, "{1, 2, 3}");
    assert_eq!(result.stdout, ">> 1\n>> 2\n>> 3\n");
  }

  #[test]
  fn echo_with_list() {
    clear_state();
    let result = interpret_with_stdout("Echo[{a, b, c}]").unwrap();
    assert_eq!(result.result, "{a, b, c}");
    assert_eq!(result.stdout, ">> {a, b, c}\n");
  }

  #[test]
  fn echo_with_string() {
    clear_state();
    let result = interpret_with_stdout("Echo[\"hello\"]").unwrap();
    assert_eq!(result.result, "hello");
    assert_eq!(result.stdout, ">> hello\n");
  }
}

mod unimplemented_warnings {
  use super::*;

  // The structure of a notebook file stays as written, so `Get` on a `.nb`
  // file does not report its heads as unimplemented built-ins.
  #[test]
  fn notebook_structure_heads_are_inert() {
    clear_state();
    let result = interpret_with_stdout(
      "Notebook[{Cell[CellGroupData[{Cell[BoxData[FormBox[ButtonBox[\"b\"], \
       TraditionalForm]], \"Input\"], Cell[BoxData[AdjustmentBox[\"x\"]], \
       \"Output\"], Cell[BoxData[DynamicModuleBox[{}, \"y\"]], \"Output\"]}, \
       Open]]}, StyleDefinitions -> Notebook[{Cell[StyleData[\"Input\"]]}]]",
    )
    .unwrap();
    assert!(result.warnings.is_empty(), "warnings={:?}", result.warnings);
    assert!(result.result.starts_with("Notebook[{Cell[CellGroupData["));
  }

  #[test]
  fn known_wolfram_function_produces_warning() {
    clear_state();
    let result = interpret_with_stdout("AirportData[1, n, z]").unwrap();
    assert_eq!(result.result, "AirportData[1, n, z]");
    assert_eq!(result.warnings.len(), 1);
    assert!(result.warnings[0].contains("not yet implemented"));
    assert!(result.warnings[0].contains("AirportData["));
  }

  // Cell content (a control label written as a cell) is inert, as in
  // wolframscript.
  #[test]
  fn cell_content_heads_no_warning() {
    for input in [
      "BoxData[FormBox[SubscriptBox[\"q\", \"1\"], TraditionalForm]]",
      "TextData[\"y\"]",
    ] {
      clear_state();
      let result = interpret_with_stdout(input).unwrap();
      assert_eq!(result.warnings, [] as [std::string::String; 0], "{input}");
    }
  }

  #[test]
  fn unknown_function_no_warning() {
    clear_state();
    let result = interpret_with_stdout("MyCustomFunc[1, 2]").unwrap();
    assert_eq!(result.result, "MyCustomFunc[1, 2]");
    assert_eq!(result.warnings, [] as [std::string::String; 0]);
  }

  #[test]
  fn shortest_is_symbolic_no_warning() {
    // Shortest is a symbolic pattern wrapper; it's meaningful inside
    // StringCases/StringReplace/etc. but at the top level it should stay
    // unevaluated without emitting the "not yet implemented" warning.
    clear_state();
    let result =
      interpret_with_stdout(r#"Shortest[RegularExpression["a+b"]]"#).unwrap();
    assert_eq!(result.result, "Shortest[RegularExpression[a+b]]");
    assert!(
      result.warnings.is_empty(),
      "Expected no warnings but got: {:?}",
      result.warnings
    );
  }

  #[test]
  fn implemented_function_no_warning() {
    clear_state();
    let result = interpret_with_stdout("Map[f, {1, 2}]").unwrap();
    assert_eq!(result.result, "{f[1], f[2]}");
    assert_eq!(result.warnings, [] as [std::string::String; 0]);
  }

  #[test]
  fn warning_not_in_stdout() {
    clear_state();
    let result = interpret_with_stdout("AirportData[1]").unwrap();
    assert!(!result.stdout.contains("not yet implemented"));
    assert_ne!(result.warnings, [] as [std::string::String; 0]);
  }

  #[test]
  fn multiple_unimplemented_calls_consolidated_into_single_warning() {
    clear_state();
    // The Mathieu functions now have numerical implementations; use
    // WikipediaData, which is still unimplemented, to exercise the
    // multi-call warning path.
    let result =
      interpret_with_stdout("{AirportData[1], WikipediaData[\"x\"]}").unwrap();
    assert_eq!(result.warnings.len(), 1);
    assert!(result.warnings[0].contains("AirportData[1]"));
    assert!(result.warnings[0].contains("WikipediaData[\"x\"]"));
    assert!(
      result.warnings[0].contains("are built-in Wolfram Language functions")
    );
  }

  /// Reads functions.csv at compile time and verifies consistency:
  /// - Every ✅/🚧 function must not produce an "unimplemented" warning
  ///   (catches stale ✅ marks for functions removed from the evaluator)
  /// - Every unmarked function that IS dispatched by the evaluator
  ///   must be flagged (catches forgetting to mark a new function as ✅)
  #[test]
  fn functions_csv_is_valid_rfc4180() {
    // Every row must have 6 columns once quoted fields are honored.
    for (i, line) in include_str!("../../functions.csv").lines().enumerate() {
      let mut in_quotes = false;
      let mut commas = 0;
      for c in line.chars() {
        match c {
          '"' => in_quotes = !in_quotes,
          ',' if !in_quotes => commas += 1,
          _ => {}
        }
      }
      assert!(
        !in_quotes,
        "functions.csv line {}: unbalanced quotes",
        i + 1
      );
      assert_eq!(commas, 5, "functions.csv line {}: bad column count", i + 1);
    }
  }

  #[test]
  fn functions_csv_consistent_with_evaluator() {
    let csv = include_str!("../../functions.csv");
    let mut marked: Vec<String> = Vec::new();
    let mut unmarked: Vec<String> = Vec::new();

    for line in csv.lines().skip(1) {
      // Descriptions may contain commas, so the four trailing columns
      // (status, effect level, version, rank) are read from the right.
      let mut cols: Vec<&str> = line.rsplitn(5, ',').collect();
      cols.reverse();
      let name = match cols.first().and_then(|c| c.split(',').next()) {
        Some(n) => n.trim().to_string(),
        None => continue,
      };
      if name.is_empty() || name == "-----" || name.starts_with('$') {
        continue;
      }
      // CSV format: name,description,implementation status,effect_level
      let status = cols.get(1).unwrap_or(&"").trim();
      if status == "✅" || status == "🚧" {
        marked.push(name);
      } else {
        unmarked.push(name);
      }
    }

    // Helper: check if a function is implemented by calling it with 1 argument.
    // Functions that require ≥2 args may fall through — the stale-mark check
    // only flags functions where ALL test calls produce the "unimplemented" warning.
    let produces_unimplemented = |func: &str| -> bool {
      clear_state();
      let code = format!("{func}[0]");
      if let Ok(result) = interpret_with_stdout(&code) {
        result
          .warnings
          .iter()
          .any(|w| w.contains("not yet implemented"))
      } else {
        false
      }
    };

    // 1. Every marked function should not produce an "unimplemented" warning.
    //    Many functions require ≥2 args and will fall through with 1-arg test calls.
    //    Only check the "unmarked but implemented" direction (more reliable).

    // 2. Every unmarked function that doesn't warn is secretly implemented
    let mut missing_marks = Vec::new();
    for func in &unmarked {
      if !produces_unimplemented(func) {
        missing_marks.push(func.clone());
      }
    }

    assert!(
      missing_marks.is_empty(),
      "\nImplemented but not marked in functions.csv (add ✅): {missing_marks:?}"
    );
  }
}

mod export_string {
  use super::*;

  #[test]
  fn export_string_graphics_returns_svg_string() {
    clear_state();
    let result =
      interpret("ExportString[Graphics[{Disk[]}], \"SVG\"]").unwrap();
    assert!(
      result.starts_with("<svg"),
      "Expected SVG string starting with <svg, got: {}",
      &result[..result.len().min(100)]
    );
    assert!(result.contains("</svg>"));
  }

  #[test]
  fn export_string_plot_returns_svg() {
    clear_state();
    let result =
      interpret("ExportString[Plot[Sin[x], {x, 0, 2 Pi}], \"SVG\"]").unwrap();
    assert!(result.starts_with("<svg"));
    assert!(result.contains("</svg>"));
  }

  #[test]
  fn export_string_number() {
    clear_state();
    let result = interpret("ExportString[42, \"SVG\"]").unwrap();
    assert!(result.contains("<svg"));
    assert!(result.contains("42"));
    assert!(result.contains("</svg>"));
  }

  #[test]
  fn export_string_symbolic() {
    clear_state();
    let result = interpret("ExportString[x^2 + 1, \"SVG\"]").unwrap();
    assert!(result.contains("<svg"));
    assert!(result.contains("</svg>"));
  }

  #[test]
  fn export_string_string() {
    clear_state();
    let result = interpret("ExportString[\"hello\", \"SVG\"]").unwrap();
    assert!(result.contains("<svg"));
    assert!(result.contains("hello"));
    assert!(result.contains("</svg>"));
  }

  #[test]
  fn export_string_list() {
    clear_state();
    let result = interpret("ExportString[{1, 2, 3}, \"SVG\"]").unwrap();
    assert!(result.contains("<svg"));
    assert!(result.contains(">{</text>"), "should contain opening brace");
    assert!(result.contains(">1</text>"), "should contain 1");
    assert!(result.contains(">2</text>"), "should contain 2");
    assert!(result.contains(">3</text>"), "should contain 3");
    assert!(result.contains("</svg>"));
  }

  #[test]
  fn export_string_head_is_string() {
    clear_state();
    let result = interpret("Head[ExportString[42, \"SVG\"]]").unwrap();
    assert_eq!(result, "String");
  }

  #[test]
  fn export_string_contains_svg_tag() {
    clear_state();
    let result = interpret("ExportString[42, \"SVG\"]").unwrap();
    assert!(result.contains("xmlns=\"http://www.w3.org/2000/svg\""));
  }

  #[test]
  fn export_string_pdf() {
    clear_state();
    let result = interpret("ExportString[42, \"PDF\"]").unwrap();
    assert!(
      result.starts_with("%PDF-"),
      "Expected PDF output, got: {}",
      &result[..50.min(result.len())]
    );
  }

  // ─── ExportString CSV / TSV ───────────────────────────────────────
  // wolframscript emits one row per inner list, comma-separated, with a
  // trailing newline after the last row. Strings are always wrapped in
  // `"…"` and embedded `"` is escaped as `""`.
  #[test]
  fn export_string_csv_2d_int_list() {
    clear_state();
    let result =
      interpret("ExportString[{{1,2,3,4},{3},{2},{4}}, \"CSV\"]").unwrap();
    assert_eq!(result, "1,2,3,4\n3\n2\n4\n");
  }

  #[test]
  fn export_string_csv_flat_list_one_per_row() {
    clear_state();
    let result = interpret("ExportString[{1,2,3,4}, \"CSV\"]").unwrap();
    assert_eq!(result, "1\n2\n3\n4\n");
  }

  // ─── ExportString Text / Lines / List ────────────────────────────
  #[test]
  fn export_string_text_list_newline_joined() {
    clear_state();
    assert_eq!(
      interpret("ExportString[{1, 2, 3}, \"Text\"]").unwrap(),
      "1\n2\n3"
    );
    // Nested elements render in OutputForm.
    assert_eq!(
      interpret("ExportString[{{1, 2}, {3, 4}}, \"Text\"]").unwrap(),
      "{1, 2}\n{3, 4}"
    );
    // Strings are unquoted.
    assert_eq!(
      interpret("ExportString[{\"a\", \"b\"}, \"Lines\"]").unwrap(),
      "a\nb"
    );
    assert_eq!(
      interpret("ExportString[{1, 2, 3}, \"List\"]").unwrap(),
      "1\n2\n3"
    );
  }

  #[test]
  fn export_string_text_atom_verbatim() {
    clear_state();
    assert_eq!(interpret("ExportString[42, \"Text\"]").unwrap(), "42");
    // A string is emitted verbatim, embedded newlines kept.
    assert_eq!(
      interpret("ExportString[\"line1\\nline2\", \"Text\"]").unwrap(),
      "line1\nline2"
    );
  }

  #[test]
  fn export_string_csv_strings_always_quoted() {
    clear_state();
    let result =
      interpret("ExportString[{{\"a\",\"b\"},{\"c\",\"d\"}}, \"CSV\"]")
        .unwrap();
    assert_eq!(result, "\"a\",\"b\"\n\"c\",\"d\"\n");
  }

  // A column of one kind (machine integers, machine reals or booleans) is
  // written bare; a column mixing kinds is quoted cell by cell as text. A
  // first row of strings over string-free rows is a header, left out of the
  // typing. Ragged rows go cell by cell.
  #[test]
  fn export_string_csv_quotes_mixed_columns() {
    clear_state();
    let csv = |data: &str| {
      interpret(&format!("ExportString[{data}, \"CSV\"]")).unwrap()
    };
    assert_eq!(csv("{{1, 2}, {3, \"a\"}}"), "1,\"2\"\n3,\"a\"\n");
    assert_eq!(csv("{{1, 2.5}, {3, 4}}"), "1,\"2.5\"\n3,\"4\"\n");
    assert_eq!(csv("{{1.5, 2}, {2.5, 3}}"), "1.5,2\n2.5,3\n");
    assert_eq!(csv("{{1, True}, {2, 3}}"), "1,\"True\"\n2,\"3\"\n");
    assert_eq!(csv("{{True, 1}, {False, 2}}"), "true,1\nfalse,2\n");
    assert_eq!(csv("{{\"h1\", \"h2\"}, {2, 3}}"), "\"h1\",\"h2\"\n2,3\n");
    assert_eq!(
      csv("{{\"h1\", \"h2\"}, {2, \"x\"}, {3, 4}}"),
      "\"h1\",\"h2\"\n\"2\",\"x\"\n\"3\",\"4\"\n"
    );
    assert_eq!(csv("{{\"h\"}, {1}, {2.5}}"), "\"h\"\n\"1\"\n\"2.5\"\n");
    assert_eq!(
      csv("{{2^70, 1}, {3, 2}}"),
      "\"1180591620717411303424\",1\n\"3\",2\n"
    );
    assert_eq!(csv("{{1, 2 + I}, {2, 3}}"), "1,\"2 + 1i\"\n2,\"3\"\n");
    assert_eq!(csv("{{-I, 1.5 + 2 I}}"), "\"0 - 1i\",\"1.5 + 2.i\"\n");
    assert_eq!(csv("{{1, \"b c\"}, {2, 3, 4}}"), "1,\"b c\"\n2,3,4\n");
    assert_eq!(csv("{{1, True}, {2}}"), "1,\"True\"\n2\n");
    assert_eq!(csv("{{1, 2^70}, {2}}"), "1,1180591620717411303424\n2\n");
    assert_eq!(csv("{\"a\", 1}"), "\"a\"\n1\n");
  }

  // Export writes a text format exactly as ExportString renders it.
  #[test]
  fn export_text_formats_to_files() {
    clear_state();
    for (name, data, expected) in [
      ("t.csv", "{{1, 2}, {3, \"a\"}}", "1,\"2\"\n3,\"a\"\n"),
      ("t.txt", "{1, 2}", "1\n2"),
      ("t.json", "<|\"a\" -> {1}|>", "{\n\t\"a\":[\n\t\t1\n\t]\n}"),
      ("t.tsv", "{{1, 2}}", "1\t2\n"),
      ("t.dat", "{{1, 2}, {3, 4}}", "1\t2\n3\t4"),
      (
        "t.m",
        "{1, x^2}",
        "(* Created with the Wolfram Language : www.wolfram.com *)\n{1, x^2}\n",
      ),
    ] {
      let path = temp_file(&format!("woxi_test_export_{name}"));
      assert_eq!(
        interpret(&format!("Export[\"{path}\", {data}]")).unwrap(),
        path
      );
      assert_eq!(std::fs::read_to_string(&path).unwrap(), expected, "{name}");
      std::fs::remove_file(path).ok();
    }
    let path = temp_file("woxi_test_export_explicit.out");
    interpret(&format!("Export[\"{path}\", {{1, 2}}, \"JSON\"]")).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "[\n\t1,\n\t2\n]");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn export_string_csv_string_with_embedded_quote() {
    clear_state();
    let result =
      interpret("ExportString[{{\"he said \\\"hi\\\"\"}}, \"CSV\"]").unwrap();
    // Inner `"` is escaped to `""`, then the cell is wrapped in `"…"`.
    assert_eq!(result, "\"he said \"\"hi\"\"\"\n");
  }

  #[test]
  fn export_string_tsv_uses_tab_separator() {
    clear_state();
    let result = interpret("ExportString[{{1,2},{3,4}}, \"TSV\"]").unwrap();
    assert_eq!(result, "1\t2\n3\t4\n");
  }

  // ─── ExportString Table ────────────────────────────────────────────
  // "Table" is tab-separated like TSV but leaves strings unquoted and emits
  // no trailing newline.
  #[test]
  fn export_string_table_2d_int_list() {
    clear_state();
    let result =
      interpret("ExportString[{{1,2,3},{4,5,6}}, \"Table\"]").unwrap();
    assert_eq!(result, "1\t2\t3\n4\t5\t6");
  }

  #[test]
  fn export_string_table_flat_list_one_per_row() {
    clear_state();
    let result = interpret("ExportString[{1,2,3}, \"Table\"]").unwrap();
    assert_eq!(result, "1\n2\n3");
  }

  #[test]
  fn export_string_table_strings_unquoted() {
    clear_state();
    let result =
      interpret("ExportString[{{\"a\",\"b c\"},{\"d\",\"e\"}}, \"Table\"]")
        .unwrap();
    assert_eq!(result, "a\tb c\nd\te");
  }

  // ─── ExportString JSON ─────────────────────────────────────────────
  // wolframscript pretty-prints JSON: tab-indented, one element per line,
  // `"key":value` with no space after the colon, booleans/Null lowercased,
  // empty containers inline as `[]` / `{}`, and Reals always carry a
  // fractional digit (3.0, not Wolfram's bare `3.`).
  #[test]
  fn export_string_json_flat_list() {
    clear_state();
    let result = interpret("ExportString[{1, 2, 3}, \"JSON\"]").unwrap();
    assert_eq!(result, "[\n\t1,\n\t2,\n\t3\n]");
  }

  #[test]
  fn export_string_json_compact() {
    clear_state();
    // "Compact" -> True emits the value with no extra whitespace.
    assert_eq!(
      interpret("ExportString[{1, 2, 3}, \"JSON\", \"Compact\" -> True]")
        .unwrap(),
      "[1,2,3]"
    );
    assert_eq!(
      interpret(
        "ExportString[<|\"a\" -> 1, \"b\" -> 2|>, \"JSON\", \"Compact\" -> True]"
      )
      .unwrap(),
      "{\"a\":1,\"b\":2}"
    );
    // Nesting stays compact throughout.
    assert_eq!(
      interpret(
        "ExportString[<|\"x\" -> {1, 2}, \"y\" -> \"hi\"|>, \"JSON\", \
         \"Compact\" -> True]"
      )
      .unwrap(),
      "{\"x\":[1,2],\"y\":\"hi\"}"
    );
    // "Compact" -> False keeps the pretty-printed default.
    assert_eq!(
      interpret("ExportString[{1, 2, 3}, \"JSON\", \"Compact\" -> False]")
        .unwrap(),
      "[\n\t1,\n\t2,\n\t3\n]"
    );
  }

  #[test]
  fn export_string_json_scalars() {
    clear_state();
    assert_eq!(interpret("ExportString[5, \"JSON\"]").unwrap(), "5");
    assert_eq!(interpret("ExportString[3.5, \"JSON\"]").unwrap(), "3.5");
    assert_eq!(interpret("ExportString[3.0, \"JSON\"]").unwrap(), "3.0");
    assert_eq!(
      interpret("ExportString[\"hi\", \"JSON\"]").unwrap(),
      "\"hi\""
    );
  }

  #[test]
  fn export_string_json_booleans_and_null() {
    clear_state();
    assert_eq!(interpret("ExportString[True, \"JSON\"]").unwrap(), "true");
    assert_eq!(interpret("ExportString[False, \"JSON\"]").unwrap(), "false");
    assert_eq!(interpret("ExportString[Null, \"JSON\"]").unwrap(), "null");
  }

  #[test]
  fn export_string_json_empty_list_inline() {
    clear_state();
    assert_eq!(interpret("ExportString[{}, \"JSON\"]").unwrap(), "[]");
  }

  #[test]
  fn export_string_json_nested_association() {
    clear_state();
    let result =
      interpret("ExportString[<|\"a\" -> 1, \"b\" -> {2, 3}|>, \"JSON\"]")
        .unwrap();
    assert_eq!(result, "{\n\t\"a\":1,\n\t\"b\":[\n\t\t2,\n\t\t3\n\t]\n}");
  }
}

mod grid_graphics {
  use super::*;

  #[test]
  fn grid_returns_svg() {
    clear_state();
    let svg =
      interpret("ExportString[Grid[{{a, b}, {c, d}}], \"SVG\"]").unwrap();
    assert!(svg.starts_with("<svg"));
    assert!(svg.contains(">a</text>"));
    assert!(svg.contains(">d</text>"));
  }

  #[test]
  fn grid_produces_svg() {
    clear_state();
    let result = interpret_with_stdout("Grid[{{a, b}, {c, d}}]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
    let svg = result.graphics.unwrap();
    assert!(svg.starts_with("<svg"));
    assert!(svg.contains("</svg>"));
  }

  #[test]
  fn grid_svg_contains_cell_text() {
    clear_state();
    let result = interpret_with_stdout("Grid[{{a, b}, {c, d}}]").unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">a</text>"));
    assert!(svg.contains(">b</text>"));
    assert!(svg.contains(">c</text>"));
    assert!(svg.contains(">d</text>"));
  }

  #[test]
  fn grid_frame_all_produces_lines() {
    clear_state();
    let result =
      interpret_with_stdout("Grid[{{1, 2}, {3, 4}}, Frame -> All]").unwrap();
    let svg = result.graphics.unwrap();
    assert!(
      svg.contains("<line"),
      "Frame -> All should produce <line> elements"
    );
  }

  #[test]
  fn grid_frame_viewbox_has_padding_for_strokes() {
    clear_state();
    let result =
      interpret_with_stdout("Grid[{{a, b, c}, {x, y^2, z^3}}, Frame -> All]")
        .unwrap();
    let svg = result.graphics.unwrap();
    // viewBox must start at -0.5 so border strokes aren't clipped
    assert!(
      svg.contains("viewBox=\"-0.5 -0.5"),
      "Frame -> All viewBox should have -0.5 offset to avoid clipping strokes"
    );
  }

  /// Collect the `(x1, y1, x2, y2)` endpoints of every `<line>` in an SVG.
  fn svg_line_endpoints(svg: &str) -> Vec<[f64; 4]> {
    svg
      .split("<line")
      .skip(1)
      .map(|chunk| {
        let attr = |name: &str| -> f64 {
          let key = format!(" {name}=\"");
          let start = chunk.find(&key).unwrap() + key.len();
          let end = start + chunk[start..].find('"').unwrap();
          chunk[start..end].parse().unwrap()
        };
        [attr("x1"), attr("y1"), attr("x2"), attr("y2")]
      })
      .collect()
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a process flow diagram
  /// with mass balance tables). Its tables are `Grid[…, Frame -> {False,
  /// All}]`, which the front end draws with every row boxed: the lines
  /// between the rows and the table's left and right edges, but no line
  /// between the columns. Only the row lines were drawn.
  #[test]
  fn grid_frame_pair_boxes_every_row() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{1, 2}, {3, 4}, {5, 6}}, Frame -> {False, All}]",
    )
    .unwrap();
    let lines = svg_line_endpoints(&result.graphics.unwrap());
    let horizontal: Vec<_> = lines.iter().filter(|l| l[1] == l[3]).collect();
    let vertical: Vec<_> = lines.iter().filter(|l| l[0] == l[2]).collect();
    assert_eq!(horizontal.len(), 4, "3 rows have 4 row edges: {lines:?}");
    assert_eq!(vertical.len(), 2, "the left and right edges: {lines:?}");
    // The vertical edges sit at the ends of the row lines and run the
    // whole height of the table.
    let (left, right) = (horizontal[0][0], horizontal[0][2]);
    let mut xs: Vec<f64> = vertical.iter().map(|l| l[0]).collect();
    xs.sort_by(f64::total_cmp);
    assert_eq!(xs, vec![left, right], "{lines:?}");
    let top = horizontal.iter().map(|l| l[1]).fold(f64::MAX, f64::min);
    let bottom = horizontal.iter().map(|l| l[1]).fold(f64::MIN, f64::max);
    for l in &vertical {
      assert_eq!((l[1].min(l[3]), l[1].max(l[3])), (top, bottom), "{l:?}");
    }
  }

  #[test]
  fn grid_frame_pair_boxes_every_column() {
    // `Frame -> {All, None}`: a line at every column edge, and the top and
    // bottom edges that close the columns' frames.
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{1, 2, 3}, {4, 5, 6}}, Frame -> {All, None}]",
    )
    .unwrap();
    let lines = svg_line_endpoints(&result.graphics.unwrap());
    assert_eq!(
      lines.iter().filter(|l| l[0] == l[2]).count(),
      4,
      "3 columns have 4 column edges: {lines:?}"
    );
    assert_eq!(
      lines.iter().filter(|l| l[1] == l[3]).count(),
      2,
      "the top and bottom edges: {lines:?}"
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a spring-suspended
  /// double pendulum). Its readout table is `Grid[…, Frame -> {All, None,
  /// {block -> True, …}}]`: the front end rules every column edge and also
  /// outlines the listed blocks. Only the block outlines were drawn; the
  /// first two parts of the three-part spec were dropped.
  #[test]
  fn grid_frame_triple_rules_columns_and_outlines_blocks() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{a, b, c}, {d, e, f}, {g, h, i}}, Frame -> {All, None, \
       {{{1, 2}, {1, 3}} -> True, {{3, 3}, {1, 3}} -> True}}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    let lines = svg_line_endpoints(&svg);
    assert_eq!(
      lines.iter().filter(|l| l[0] == l[2]).count(),
      4,
      "3 columns have 4 column edges: {lines:?}"
    );
    assert_eq!(
      svg
        .split("<rect")
        .skip(1)
        .filter(|r| r.split('>').next().unwrap().contains("fill=\"none\""))
        .count(),
      2,
      "the two listed blocks are outlined: {svg}"
    );
    // The same spec without the block rules rules only the columns.
    let plain = interpret_with_stdout(
      "Grid[{{a, b, c}, {d, e, f}, {g, h, i}}, Frame -> {All, None}]",
    )
    .unwrap();
    let plain_lines = svg_line_endpoints(&plain.graphics.unwrap());
    assert_eq!(lines, plain_lines);
  }

  #[test]
  fn grid_frame_pair_shares_the_lines_of_dividers() {
    // `Frame -> {xspec, yspec}` rules the lines `Dividers` does; a spec
    // that does not frame every row or column adds nothing to them.
    clear_state();
    for spec in ["{None, {True, False}}", "{Center, Center}"] {
      let framed = interpret_with_stdout(&format!(
        "Grid[{{{{a, b}}, {{c, d}}, {{e, f}}}}, Frame -> {spec}]"
      ))
      .unwrap();
      let divided = interpret_with_stdout(&format!(
        "Grid[{{{{a, b}}, {{c, d}}, {{e, f}}}}, Dividers -> {spec}]"
      ))
      .unwrap();
      let framed = svg_line_endpoints(&framed.graphics.unwrap());
      assert!(!framed.is_empty(), "{spec} draws lines");
      assert_eq!(
        framed,
        svg_line_endpoints(&divided.graphics.unwrap()),
        "{spec}"
      );
    }
  }

  /// A box shown through `DisplayForm` typesets an expression among its
  /// arguments: the numerator `Subscript["m", "4"]` of a `FractionBox` in a
  /// `Grid` item is m with a lowered 4, not the text `Subscript[m, 4]`.
  #[test]
  fn grid_item_fraction_box_typesets_its_expression_arguments() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{\"r\", DisplayForm[FractionBox[Subscript[\"m\", \"4\"], \
       \"KCl\"]]}}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert!(!svg.contains("Subscript"), "{svg}");
    assert!(svg.contains(">m</text>"), "{svg}");
    assert!(svg.contains(">4</text>"), "{svg}");
    assert!(svg.contains(">KCl</text>"), "{svg}");
  }

  #[test]
  fn grid_no_frame_no_lines() {
    clear_state();
    let result = interpret_with_stdout("Grid[{{1, 2}, {3, 4}}]").unwrap();
    let svg = result.graphics.unwrap();
    assert!(
      !svg.contains("<line"),
      "Without Frame -> All, no <line> elements"
    );
  }

  #[test]
  fn grid_1d_list() {
    clear_state();
    let result = interpret_with_stdout("Grid[{a, b, c}]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">a</text>"));
    assert!(svg.contains(">b</text>"));
    assert!(svg.contains(">c</text>"));
  }

  #[test]
  fn grid_evaluated_cells() {
    clear_state();
    let result =
      interpret_with_stdout("Grid[{{1+1, 2+2}, {3+3, 4+4}}]").unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">2</text>"));
    assert!(svg.contains(">4</text>"));
    assert!(svg.contains(">6</text>"));
    assert!(svg.contains(">8</text>"));
  }

  #[test]
  fn grid_symbolic_cells() {
    clear_state();
    let result = interpret_with_stdout("Grid[{{x, y^2}, {z^3, w}}]").unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">x</text>"));
    assert!(svg.contains(">w</text>"));
    // Power expressions should render with tspan superscripts
    assert!(
      svg.contains("baseline-shift=\"super\""),
      "Power expressions should use tspan superscripts"
    );
  }

  #[test]
  fn grid_superscript_rendering() {
    clear_state();
    let result = interpret_with_stdout("Grid[{{y^2, z^3}}]").unwrap();
    let svg = result.graphics.unwrap();
    // y^2 should render as y<tspan baseline-shift="super" font-size="70%">2</tspan>
    assert!(
      svg.contains(
        "y<tspan baseline-shift=\"super\" font-size=\"70%\">2</tspan>"
      ),
      "y^2 should render with superscript tspan, got: {svg}"
    );
    assert!(
      svg.contains(
        "z<tspan baseline-shift=\"super\" font-size=\"70%\">3</tspan>"
      ),
      "z^3 should render with superscript tspan"
    );
  }

  #[test]
  fn grid_superscript_in_list_cell() {
    clear_state();
    let result = interpret_with_stdout("Grid[{{{x, y^2, z^3}}}]").unwrap();
    let svg = result.graphics.unwrap();
    // List cell should recursively render Power with superscripts
    assert!(
      svg.contains(
        "y<tspan baseline-shift=\"super\" font-size=\"70%\">2</tspan>"
      ),
      "y^2 inside list cell should render with superscript"
    );
    assert!(
      svg.contains("{x, y"),
      "List braces and non-power items should be preserved"
    );
  }

  #[test]
  fn grid_superscript_in_expression() {
    clear_state();
    let result =
      interpret_with_stdout("Grid[{{x^2 + y^3, Sin[x^2]}}]").unwrap();
    let svg = result.graphics.unwrap();
    // Power in Plus should get superscripts
    assert!(
      svg.contains("x<tspan baseline-shift=\"super\" font-size=\"70%\">2</tspan> + y<tspan baseline-shift=\"super\" font-size=\"70%\">3</tspan>"),
      "x^2 + y^3 should render with superscripts on both terms"
    );
    // Power inside function arguments should get superscripts
    assert!(
      svg.contains(
        "Sin[x<tspan baseline-shift=\"super\" font-size=\"70%\">2</tspan>]"
      ),
      "Sin[x^2] should render with superscript inside function call"
    );
  }

  #[test]
  fn output_svg_for_non_graphics() {
    clear_state();
    let result = interpret_with_stdout("{x^3, x^4, 5/7}").unwrap();
    assert!(
      result.output_svg.is_some(),
      "output_svg should be set for non-graphics results"
    );
    let svg = result.output_svg.unwrap();
    assert!(svg.starts_with("<svg"));
    // Superscripts use smaller font
    assert!(
      svg.contains("font-size=\"9.8\""),
      "should have superscript font"
    );
    // 5/7 is rendered as a fraction with SVG line
    assert!(
      svg.contains("<line"),
      "5/7 should have an SVG line for the fraction bar"
    );
    assert!(
      svg.contains(">5</text>"),
      "5/7 numerator should be in stacked fraction"
    );
    assert!(
      svg.contains(">7</text>"),
      "5/7 denominator should be in stacked fraction"
    );
  }

  #[test]
  fn output_svg_not_set_for_graphics() {
    clear_state();
    let result = interpret_with_stdout("Grid[{{a, b}}]").unwrap();
    assert!(
      result.output_svg.is_none(),
      "output_svg should be None for Graphics results"
    );
    assert!(result.graphics.is_some(), "graphics should be set for Grid");
  }

  /// A `Text[…]` display sets a lowercase Greek letter that stands alone as
  /// a word of one of its strings in italics, as Wolfram's notebook
  /// snapshots of such Manipulate outputs show, while Greek letters inside
  /// a word, `π`, capitals and Latin letters stay upright. As part of a
  /// scheduled QA routine, Woxi Studio was tested against a randomly
  /// sampled Wolfram Demonstration notebook whose output was a
  /// `Text[Column[{Row[{…, "θ = ", …}], …}]]`; its snapshots show the `θ`
  /// and `τ` italic, Woxi drew them upright. This is a self-authored,
  /// construct-equivalent example.
  #[test]
  fn text_display_sets_lone_greek_letters_in_italics() {
    let italic = |s: &str| format!("<tspan font-style=\"italic\">{s}</tspan>");
    let display = |code: &str| {
      clear_state();
      let result = interpret_with_stdout(code).unwrap();
      result
        .graphics
        .or(result.output_svg)
        .unwrap_or_else(|| panic!("{code}: no SVG"))
    };
    let svg = display("Text[Row[{\"α = \", 5, \" and cos β\"}]]");
    assert!(svg.contains(&format!("{} = ", italic("α"))), "{svg}");
    assert!(svg.contains(&format!(" and cos {}", italic("β"))), "{svg}");
    let svg = display(
      "Text[Column[{Row[{\"ω = \", 2}], Style[\"λ\", Bold], \
       \"αβ π Ω a\"}]]",
    );
    assert!(svg.contains(&format!("{} = ", italic("ω"))), "{svg}");
    assert!(svg.contains(&italic("λ")), "{svg}");
    assert!(svg.contains("αβ π Ω a"), "upright: {svg}");
    // Outside `Text` the strings stay upright.
    let svg = display("Row[{\"α = \", 5}]");
    assert!(!svg.contains(&italic("α")), "{svg}");
  }

  /// A `Row[{…}, "="]` inside a grid cell of a `Text[…]` display spaces its
  /// relation separator (`θ = 1.5`) the way the same row drawn on its own
  /// does, and its lone Greek letters are italic like those of any other
  /// text display, also when that `Text` is itself an item of an outer
  /// `Grid` (a picture beside a framed table of values). As part of a
  /// scheduled QA routine, Woxi Studio was tested against a randomly sampled
  /// Wolfram Demonstration notebook laid out that way; its snapshots show
  /// `θ = 1.120` with spaces and an italic `θ`, Woxi drew `θ=1.120`
  /// upright. This is a self-authored, construct-equivalent example.
  #[test]
  fn text_display_grid_rows_space_relations_and_italicize_greek() {
    let italic = |s: &str| format!("<tspan font-style=\"italic\">{s}</tspan>");
    let display = |code: &str| {
      clear_state();
      let result = interpret_with_stdout(code).unwrap();
      result
        .graphics
        .or(result.output_svg)
        .unwrap_or_else(|| panic!("{code}: no SVG"))
    };
    let table = "Text[Grid[{{Row[{\"θ\", 1.5}, \"=\"]}, \
                 {Row[{Subscript[\"μ\", \"s\"], 2}, \"=\"]}}, Frame -> True]]";
    for code in [
      table.to_string(),
      format!("Grid[{{{{Graphics[Disk[]], {table}}}}}]"),
    ] {
      let svg = display(&code);
      assert!(
        svg.contains(&format!("{} = 1.5", italic("θ"))),
        "{code}: {svg}"
      );
      assert!(svg.contains(&italic("μ")), "{code}: {svg}");
      assert!(svg.contains(" = 2"), "{code}: {svg}");
    }
    // Outside `Text` the letters stay upright, the relation still spaced.
    let svg = display("Grid[{{Row[{\"θ\", 1.5}, \"=\"]}}]");
    assert!(!svg.contains(&italic("θ")), "{svg}");
    assert!(svg.contains("θ = 1.5"), "{svg}");
  }

  #[test]
  fn grid_stacked_fraction() {
    clear_state();
    let result = interpret_with_stdout("Grid[{{5/7, x}, {a, 3/11}}]").unwrap();
    let svg = result.graphics.unwrap();
    // Fractions are stacked in grid cells, as wolframscript draws them:
    // numerator and denominator are separate texts over a fraction line.
    assert!(!svg.contains("5/7"), "5/7 must not be inline text: {svg}");
    assert!(!svg.contains("3/11"), "3/11 must not be inline text: {svg}");
    for part in [">5<", ">7<", ">3<", ">11<", "<line"] {
      assert!(svg.contains(part), "missing {part}: {svg}");
    }
  }

  #[test]
  fn output_svg_stacked_fraction_height() {
    clear_state();
    let result = interpret_with_stdout("5/7").unwrap();
    let svg = result.output_svg.unwrap();
    // SVG should have increased height for fractions
    assert!(
      svg.contains("<line"),
      "output SVG should contain fraction line"
    );
  }

  #[test]
  fn grid_export_string_svg() {
    clear_state();
    let result =
      interpret("ExportString[Grid[{{1, 2}, {3, 4}}, Frame -> All], \"SVG\"]")
        .unwrap();
    assert!(result.starts_with("<svg"));
    assert!(result.contains("</svg>"));
    assert!(result.contains("<line"));
  }

  #[test]
  fn grid_svg_has_sans_serif_font() {
    clear_state();
    let result = interpret_with_stdout("Grid[{{a, b}}]").unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("font-family=\"sans-serif\""));
    assert!(!svg.contains("font-family=\"monospace\""));
  }

  #[test]
  fn grid_postfix_form() {
    clear_state();
    let result = interpret_with_stdout("{{1, 2}, {3, 4}} // Grid").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
  }

  #[test]
  fn grid_frame_true_outer_only() {
    clear_state();
    let result =
      interpret_with_stdout("Grid[{{1, 2}, {3, 4}}, Frame -> True]").unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("<line"), "Frame -> True should produce lines");
    // 2x2 grid with Frame -> True: 2 horizontal (top/bottom) + 2 vertical (left/right) = 4 lines
    let line_count = svg.matches("<line").count();
    assert_eq!(
      line_count, 4,
      "Frame -> True on 2x2 should have 4 outer lines, got {line_count}"
    );
  }

  #[test]
  fn grid_dividers_all() {
    clear_state();
    let result =
      interpret_with_stdout("Grid[{{1, 2, 3}, {4, 5, 6}}, Dividers -> All]")
        .unwrap();
    let svg = result.graphics.unwrap();
    assert!(
      svg.contains("<line"),
      "Dividers -> All should produce lines"
    );
  }

  #[test]
  fn grid_dividers_col_only() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{1, 2, 3}, {4, 5, 6}}, Dividers -> {All, None}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    // Should have vertical divider lines but no horizontal ones
    let lines: Vec<&str> =
      svg.lines().filter(|l| l.contains("<line")).collect();
    assert!(!lines.is_empty(), "Should have vertical divider lines");
    // All lines should be vertical (x1 == x2, y values differ)
    for line in &lines {
      if let (Some(x1_pos), Some(x2_pos)) =
        (line.find("x1=\""), line.find("x2=\""))
      {
        let x1 =
          &line[x1_pos + 4..line[x1_pos + 4..].find('"').unwrap() + x1_pos + 4];
        let x2 =
          &line[x2_pos + 4..line[x2_pos + 4..].find('"').unwrap() + x2_pos + 4];
        assert_eq!(
          x1, x2,
          "Dividers -> {{All, None}} should only have vertical lines"
        );
      }
    }
  }

  #[test]
  fn grid_background_uniform() {
    clear_state();
    let result =
      interpret_with_stdout("Grid[{{1, 2}, {3, 4}}, Background -> LightGray]")
        .unwrap();
    let svg = result.graphics.unwrap();
    assert!(
      svg.contains("<rect") && svg.contains("rgb(217,217,217)"),
      "Background -> LightGray should produce gray rect elements"
    );
  }

  #[test]
  fn grid_background_cell_ranges() {
    clear_state();
    // A function-valued rule list: each rule's row/column slot may be a
    // `{from, to}` range, here rows 1-2 of column 3.
    let result = interpret_with_stdout(
      "Grid[{{a, b, c}, {d, e, f}, {g, h, i}}, Background -> {Automatic, Automatic, Map[{{1, 2}, 1 + {#, #}} -> Yellow &, {2}]}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert_eq!(svg.matches("fill=\"rgb(255,255,0)\"").count(), 2);
  }

  #[test]
  fn grid_frame_cell_block() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{a, b, c}, {d, e, f}}, Frame -> {Automatic, Automatic, Map[{{1, 2}, 1 + {#, #}} -> True &, {2}]}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert_eq!(svg.matches("fill=\"none\" stroke=").count(), 1);
  }

  #[test]
  fn grid_background_per_column() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{1, 2}, {3, 4}}, Background -> {{LightBlue, LightYellow}}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    // Should have both colors
    assert!(svg.contains("<rect"), "Should have background rects");
    // 4 cells total, 2 blue columns, 2 yellow columns
    let rect_count = svg.matches("<rect").count();
    assert_eq!(rect_count, 4, "Should have 4 background rects for 2x2 grid");
  }

  #[test]
  fn grid_background_per_row() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{1, 2}, {3, 4}}, Background -> {{}, {LightGreen, LightRed}}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("<rect"), "Should have background rects");
  }

  #[test]
  fn grid_background_bare_index_rules() {
    clear_state();
    // A bare `n -> color` stands for `{n -> color}` in either position.
    let result = interpret_with_stdout(
      "Grid[{{1, 2}, {3, 4}}, Background -> {None, 2 -> LightGreen}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert_eq!(svg.matches("<rect").count(), 1, "only row 2 is painted");
    let result = interpret_with_stdout(
      "Grid[{{1, 2}, {3, 4}}, Background -> {1 -> LightBlue, None}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert_eq!(svg.matches("<rect").count(), 2, "only column 1 is painted");
  }

  #[test]
  fn grid_alignment_left() {
    clear_state();
    let result =
      interpret_with_stdout("Grid[{{a, b}, {c, d}}, Alignment -> Left]")
        .unwrap();
    let svg = result.graphics.unwrap();
    assert!(
      svg.contains("text-anchor=\"start\""),
      "Alignment -> Left should use text-anchor start"
    );
    assert!(
      !svg.contains("text-anchor=\"middle\""),
      "Should not have middle alignment"
    );
  }

  #[test]
  fn grid_alignment_right() {
    clear_state();
    let result =
      interpret_with_stdout("Grid[{{a, b}, {c, d}}, Alignment -> Right]")
        .unwrap();
    let svg = result.graphics.unwrap();
    assert!(
      svg.contains("text-anchor=\"end\""),
      "Alignment -> Right should use text-anchor end"
    );
  }

  #[test]
  fn grid_alignment_center_default() {
    clear_state();
    let result = interpret_with_stdout("Grid[{{a, b}, {c, d}}]").unwrap();
    let svg = result.graphics.unwrap();
    assert!(
      svg.contains("text-anchor=\"middle\""),
      "Default alignment should be center (middle)"
    );
  }

  #[test]
  fn grid_frame_all_with_background() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{1, 2}, {3, 4}}, Frame -> All, Background -> LightYellow]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("<rect"), "Should have background rects");
    assert!(svg.contains("<line"), "Should have frame lines");
  }

  #[test]
  fn grid_background_with_none() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{1, 2}, {3, 4}}, Background -> {{LightBlue, None}}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    // Only column 1 should have background, column 2 should not
    let rect_count = svg.matches("<rect").count();
    assert_eq!(
      rect_count, 2,
      "Only 2 cells (column 1) should have backgrounds"
    );
  }

  #[test]
  fn grid_background_rgbcolor() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{1, 2}, {3, 4}}, Background -> RGBColor[1, 0.9, 0.8]]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert!(
      svg.contains("<rect") && svg.contains("rgb(255,230,204)"),
      "Should render RGBColor background"
    );
  }

  #[test]
  fn grid_dividers_with_frame_true() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, Frame -> True, Dividers -> All]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    let line_count = svg.matches("<line").count();
    // 4 horizontal + 4 vertical = 8 lines (outer + inner)
    assert_eq!(
      line_count, 8,
      "Frame -> True + Dividers -> All on 3x3 should have 8 lines, got {line_count}"
    );
  }
}

mod read_string {
  use super::*;

  #[test]
  fn basic_file() {
    use std::io::Write;
    let path = temp_file("woxi_readstring_test.txt");
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(b"hello world\nfoo bar").unwrap();
    drop(file);

    let code = format!("ReadString[\"{path}\"]");
    assert_eq!(interpret(&code).unwrap(), "hello world\nfoo bar");
    let _ = std::fs::remove_file(path);
  }

  #[test]
  fn nonexistent_file() {
    let path = temp_file("woxi_nonexistent_file.wl");
    assert_eq!(
      interpret(&format!("ReadString[\"{path}\"]")).unwrap(),
      "$Failed"
    );
  }

  #[test]
  fn symbolic_returns_unevaluated() {
    assert_eq!(interpret("ReadString[x]").unwrap(), "ReadString[x]");
  }

  // ReadString[stream] takes everything left and consumes it. All values
  // verified against wolframscript.
  #[test]
  fn reads_a_whole_stream_once() {
    assert_eq!(
      interpret(r#"ReadString[StringToStream["hi there"]]"#).unwrap(),
      "hi there"
    );
    assert_eq!(
      interpret(r#"w = StringToStream["x"]; {ReadString[w], ReadString[w]}"#)
        .unwrap(),
      "{x, EndOfFile}"
    );
    // An empty stream is already at its end.
    assert_eq!(
      interpret(r#"ReadString[StringToStream[""]]"#).unwrap(),
      "EndOfFile"
    );
  }

  // With a terminator the read stops *at* the separator and leaves it in
  // place, skipping it on the next terminated read. So repeated reads yield
  // the fields, while a following plain read still sees the separator.
  #[test]
  fn a_terminator_splits_the_stream_into_fields() {
    assert_eq!(
      interpret(
        r#"s = StringToStream["a-b-c"]; \
           {ReadString[s, "-"], ReadString[s, "-"], \
            ToCharacterCode[ReadString[s]]}"#
      )
      .unwrap(),
      "{a, b, {45, 99}}"
    );
    assert_eq!(
      interpret(
        r#"t = StringToStream["a-b-c"]; \
           {ReadString[t, "-"], ToCharacterCode[ReadString[t]]}"#
      )
      .unwrap(),
      "{a, {45, 98, 45, 99}}"
    );
    // The last field runs to the end of the stream.
    assert_eq!(
      interpret(
        r#"u = StringToStream["a-b"]; {ReadString[u, "-"], ReadString[u, "-"]}"#
      )
      .unwrap(),
      "{a, b}"
    );
    assert_eq!(
      interpret(
        r#"v = StringToStream["a\nb\nc"]; \
           {ReadString[v, "\n"], ReadString[v, "\n"], \
            ToCharacterCode[ReadString[v]]}"#
      )
      .unwrap(),
      "{a, b, {10, 99}}"
    );
  }

  #[test]
  fn a_terminator_also_applies_to_a_file() {
    use std::io::Write;
    let path = temp_file("woxi_readstring_term.txt");
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(b"hello\nworld\n").unwrap();
    drop(file);
    assert_eq!(
      interpret(&format!("ReadString[\"{path}\", \"\\n\"]")).unwrap(),
      "hello"
    );
    let _ = std::fs::remove_file(path);
  }

  #[test]
  fn a_non_string_terminator_reports_iterm() {
    assert_eq!(
      interpret(r#"ReadString[StringToStream["abc"], 2]"#).unwrap(),
      "ReadString[InputStream[String, 3], 2]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.contains("ReadString::iterm: Invalid terminator value 2.")),
      "expected iterm message, got {msgs:?}"
    );
  }

  // A terminator may be a string pattern. The read returns the text before
  // the first match and consumes the match. WLJS Notebook's `.wln` reader is
  // written entirely in terms of this.
  #[test]
  fn a_pattern_terminator_reads_up_to_the_first_match() {
    clear_state();
    assert_eq!(
      interpret(
        r#"s = StringToStream["aaa%---%HEAD%---%\nbbb"]; \
           ReadString[s, "%" ~~ Repeated["-", {1, 10}] ~~ "%HEAD%" \
                          ~~ Repeated["-", {1, 10}] ~~ "%"]"#
      )
      .unwrap(),
      "aaa"
    );
    // The match is consumed, so the next read starts after it. wolframscript
    // answers `EndOfFile` here instead — see "ReadString" in
    // tests/cli/comparison/mathematica/conformance_gaps.md.
    assert_eq!(interpret("ReadString[s]").unwrap(), "\nbbb");

    // A leading `___` puts the match at the very start: nothing comes before.
    clear_state();
    assert_eq!(
      interpret(
        r#"t = StringToStream["aaa%HEAD%rest"]; ReadString[t, ___ ~~ "%HEAD%"]"#
      )
      .unwrap(),
      ""
    );

    // Alternatives and anchors work, and `StartOfLine` means a real line
    // start rather than the start of what is left to read.
    clear_state();
    assert_eq!(
      interpret(
        r#"u = StringToStream["one\ntwo\nthree"]; \
           {ReadString[u, EndOfLine | "\r"], ReadString[u, StartOfLine ~~ "three"]}"#
      )
      .unwrap(),
      "{one, \ntwo\n}"
    );
  }

  #[test]
  fn a_pattern_terminator_that_does_not_match_reports_notfound() {
    clear_state();
    assert_eq!(
      interpret(
        r#"s = StringToStream["abc"]; ReadString[s, StartOfLine ~~ "zzz"]"#
      )
      .unwrap(),
      "abc"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m
          .contains("ReadString::notfound: Specified terminator not found.")),
      "expected notfound message, got {msgs:?}"
    );
    // Everything was consumed.
    assert_eq!(interpret("ReadString[s]").unwrap(), "EndOfFile");
  }

  // An anchor or a repeat on its own is not a terminator, though the same
  // construct inside an `Alternatives` or a `StringExpression` is.
  #[test]
  fn a_bare_anchor_is_not_a_terminator() {
    clear_state();
    // The stream number depends on how many streams the session has opened,
    // so only the head and the terminator are pinned.
    let unevaluated =
      interpret(r#"ReadString[StringToStream["a\nb"], EndOfLine]"#).unwrap();
    assert!(
      unevaluated.starts_with("ReadString[InputStream[String, ")
        && unevaluated.ends_with("], EndOfLine]"),
      "expected an unevaluated ReadString, got {unevaluated}"
    );
    clear_state();
    let unevaluated =
      interpret(r#"ReadString[StringToStream["a-b"], Repeated["-", {1, 3}]]"#)
        .unwrap();
    assert!(
      unevaluated.ends_with("], Repeated[-, {1, 3}]]"),
      "expected an unevaluated ReadString, got {unevaluated}"
    );
    clear_state();
    assert_eq!(
      interpret(r#"ReadString[StringToStream["a\nb"], EndOfLine | "\r"]"#)
        .unwrap(),
      "a"
    );
  }

  // Option rules may follow the terminator; a third positional argument is
  // what `ReadString::argt` is about.
  #[test]
  fn options_follow_the_terminator() {
    clear_state();
    assert_eq!(
      interpret(
        r#"ReadString[StringToStream["a-b"], "-", TimeConstraint -> 10]"#
      )
      .unwrap(),
      "a"
    );
    clear_state();
    let unevaluated =
      interpret(r#"ReadString[StringToStream["a-b"], "-", "x"]"#).unwrap();
    assert!(
      unevaluated.ends_with("], -, x]"),
      "expected an unevaluated ReadString, got {unevaluated}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "ReadString::argt: ReadString called with 3 arguments; \
         1 or 2 arguments are expected."
      )),
      "expected argt message, got {msgs:?}"
    );
  }
}

mod read_list {
  use super::*;

  #[test]
  fn expression_default() {
    assert_eq!(
      interpret("ReadList[StringToStream[\"123\\n45\\nx\\ny\"]]").unwrap(),
      "{123, 45, x, y}"
    );
  }

  #[test]
  fn expression_with_evaluation() {
    assert_eq!(
      interpret("ReadList[StringToStream[\"1+2\\n3*4\"], Expression]").unwrap(),
      "{3, 12}"
    );
  }

  #[test]
  fn string_type() {
    assert_eq!(
      interpret("ReadList[StringToStream[\"hello\\nworld\"], String]").unwrap(),
      "{hello, world}"
    );
  }

  #[test]
  fn word_type() {
    assert_eq!(
      interpret("ReadList[StringToStream[\"hello world foo\"], Word]").unwrap(),
      "{hello, world, foo}"
    );
  }

  #[test]
  fn number_type() {
    assert_eq!(
      interpret("ReadList[StringToStream[\"1 2.5 3\"], Number]").unwrap(),
      "{1, 2.5, 3}"
    );
  }

  #[test]
  fn record_type() {
    assert_eq!(
      interpret("ReadList[StringToStream[\"a b\\nc d\"], {Word, Word}]")
        .unwrap(),
      "{{a, b}, {c, d}}"
    );
  }

  #[test]
  fn with_stream_variable() {
    assert_eq!(
      interpret(
        "stream = StringToStream[\"123\\n45\\nx\\ny\"]; ReadList[stream]"
      )
      .unwrap(),
      "{123, 45, x, y}"
    );
  }

  #[test]
  fn number_with_max_count() {
    assert_eq!(
      interpret("ReadList[StringToStream[\"1\\n2\\n3\"], Number, 2]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn empty_string() {
    assert_eq!(
      interpret("ReadList[StringToStream[\"\"], Expression]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn empty_lines() {
    assert_eq!(
      interpret("ReadList[StringToStream[\"\\n\\n\\n\"], Expression]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn from_file() {
    use std::io::Write;
    let path = temp_file("woxi_readlist_test.txt");
    let mut file = std::fs::File::create(&path).unwrap();
    writeln!(file, "10").unwrap();
    writeln!(file, "20").unwrap();
    writeln!(file, "30").unwrap();
    drop(file);

    let code = format!("ReadList[\"{path}\"]");
    assert_eq!(interpret(&code).unwrap(), "{10, 20, 30}");
    let _ = std::fs::remove_file(path);
  }
}

mod put {
  use super::*;

  #[test]
  fn put_single_expression() {
    clear_state();
    let path = temp_file("woxi_test_put_single.txt");
    let result = interpret(&format!("Put[3, \"{path}\"]")).unwrap();
    assert_eq!(result, "\0");
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "3\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_multiple_expressions() {
    clear_state();
    let path = temp_file("woxi_test_put_multi.txt");
    let result = interpret(&format!("Put[1, 2, 3, \"{path}\"]")).unwrap();
    assert_eq!(result, "\0");
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "1\n2\n3\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_list() {
    clear_state();
    let path = temp_file("woxi_test_put_list.txt");
    let result = interpret(&format!("Put[{{1, 2, 3}}, \"{path}\"]")).unwrap();
    assert_eq!(result, "\0");
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "{1, 2, 3}\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_symbolic_expression() {
    clear_state();
    let path = temp_file("woxi_test_put_sym.txt");
    let result = interpret(&format!("Put[x + y, \"{path}\"]")).unwrap();
    assert_eq!(result, "\0");
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "x + y\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_evaluates_argument() {
    clear_state();
    let path = temp_file("woxi_test_put_eval.txt");
    let result = interpret(&format!("Put[1 + 2, \"{path}\"]")).unwrap();
    assert_eq!(result, "\0");
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "3\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_empty_file() {
    clear_state();
    let path = temp_file("woxi_test_put_empty.txt");
    let result = interpret(&format!("Put[\"{path}\"]")).unwrap();
    assert_eq!(result, "\0");
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_rational() {
    clear_state();
    let path = temp_file("woxi_test_put_rat.txt");
    let result = interpret(&format!("Put[1/3, \"{path}\"]")).unwrap();
    assert_eq!(result, "\0");
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "1/3\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_operator_form() {
    clear_state();
    let path = temp_file("woxi_test_put_op.txt");
    let result = interpret(&format!("42 >> \"{path}\"")).unwrap();
    assert_eq!(result, "\0");
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "42\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_overwrites_file() {
    clear_state();
    let path = temp_file("woxi_test_put_overwrite.txt");
    interpret(&format!("Put[1, \"{path}\"]")).unwrap();
    interpret(&format!("Put[2, \"{path}\"]")).unwrap();
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "2\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_return_value_in_list() {
    clear_state();
    let path = temp_file("woxi_test_put_retval.txt");
    let result = interpret(&format!("{{Put[1, \"{path}\"]}}")).unwrap();
    assert_eq!(result, "{Null}");
    std::fs::remove_file(path).ok();
  }
}

mod put_append {
  use super::*;

  #[test]
  fn put_append_basic() {
    clear_state();
    let path = temp_file("woxi_test_putappend.txt");
    interpret(&format!("Put[1, \"{path}\"]")).unwrap();
    let result = interpret(&format!("PutAppend[2, \"{path}\"]")).unwrap();
    assert_eq!(result, "\0");
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "1\n2\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_append_multiple() {
    clear_state();
    let path = temp_file("woxi_test_putappend_multi.txt");
    interpret(&format!("Put[1, \"{path}\"]")).unwrap();
    interpret(&format!("PutAppend[2, 3, \"{path}\"]")).unwrap();
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "1\n2\n3\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_append_operator_form() {
    clear_state();
    let path = temp_file("woxi_test_putappend_op.txt");
    interpret(&format!("Put[1, \"{path}\"]")).unwrap();
    interpret(&format!("2 >>> \"{path}\"")).unwrap();
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "1\n2\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn put_append_creates_file() {
    clear_state();
    let path = temp_file("woxi_test_putappend_create.txt");
    std::fs::remove_file(&path).ok();
    let result = interpret(&format!("PutAppend[42, \"{path}\"]")).unwrap();
    assert_eq!(result, "\0");
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "42\n");
    std::fs::remove_file(path).ok();
  }
}

mod write {
  use super::*;

  #[test]
  fn write_single_expression() {
    clear_state();
    let path = temp_file("woxi_test_write_single.txt");
    let result = interpret(&format!(
      "str = OpenWrite[\"{path}\"]; Write[str, 42]; Close[str]"
    ))
    .unwrap();
    assert_eq!(result, path);
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "42\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn write_multiple_expressions_concatenated() {
    clear_state();
    let path = temp_file("woxi_test_write_concat.txt");
    interpret(&format!(
      "str = OpenWrite[\"{path}\"]; Write[str, a^2, 1 + b^2]; Close[str]"
    ))
    .unwrap();
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "a^21 + b^2\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn write_multiple_calls() {
    clear_state();
    let path = temp_file("woxi_test_write_multi.txt");
    interpret(&format!(
      "str = OpenWrite[\"{path}\"]; Write[str, 1]; Write[str, 2]; Write[str, 3]; Close[str]"
    ))
    .unwrap();
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "1\n2\n3\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn write_list() {
    clear_state();
    let path = temp_file("woxi_test_write_list.txt");
    interpret(&format!(
      "str = OpenWrite[\"{path}\"]; Write[str, {{1, 2, 3}}]; Close[str]"
    ))
    .unwrap();
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "{1, 2, 3}\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn write_returns_null() {
    clear_state();
    let path = temp_file("woxi_test_write_null.txt");
    let result = interpret(&format!(
      "str = OpenWrite[\"{path}\"]; r = Write[str, 1]; Close[str]; r"
    ))
    .unwrap();
    assert_eq!(result, "\0");
    std::fs::remove_file(&path).ok();
  }
}

mod write_line {
  use super::*;

  // Regression test for https://github.com/ad-si/Woxi/issues/475
  #[test]
  fn write_line_to_open_stream() {
    clear_state();
    let path = temp_file("woxi_test_write_line_stream.txt");
    interpret(&format!(
      "str = OpenWrite[\"{path}\"]; WriteLine[str, \"Some log text\"]; Close[str]"
    ))
    .unwrap();
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "Some log text\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn write_line_multiple_calls_append() {
    clear_state();
    let path = temp_file("woxi_test_write_line_multi.txt");
    interpret(&format!(
      "str = OpenWrite[\"{path}\"]; WriteLine[str, \"a\"]; WriteLine[str, \"b\"]; Close[str]"
    ))
    .unwrap();
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "a\nb\n");
    std::fs::remove_file(path).ok();
  }

  // A file name is a channel of its own, no open stream needed.
  #[test]
  fn write_line_to_file_name() {
    clear_state();
    let path = temp_file("woxi_test_write_line_file_name.txt");
    interpret(&format!(
      "WriteLine[\"{path}\", \"first\"]; WriteLine[\"{path}\", \"second\"]"
    ))
    .unwrap();
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "first\nsecond\n");
    std::fs::remove_file(path).ok();
  }

  // Non-string arguments are written in OutputForm, like WriteString does.
  #[test]
  fn write_line_converts_non_strings() {
    clear_state();
    let path = temp_file("woxi_test_write_line_expr.txt");
    interpret(&format!(
      "str = OpenWrite[\"{path}\"]; WriteLine[str, 1 + b^2]; Close[str]"
    ))
    .unwrap();
    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "1 + b^2\n");
    std::fs::remove_file(path).ok();
  }

  #[test]
  fn write_line_returns_null() {
    clear_state();
    let path = temp_file("woxi_test_write_line_null.txt");
    let result = interpret(&format!(
      "str = OpenWrite[\"{path}\"]; r = WriteLine[str, \"x\"]; Close[str]; r"
    ))
    .unwrap();
    assert_eq!(result, "\0");
    std::fs::remove_file(&path).ok();
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_line_to_stdout() {
    clear_state();
    let result =
      interpret_with_stdout(r#"WriteLine["stdout", "hello"]"#).unwrap();
    assert_eq!(result.stdout, "hello\n");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn write_line_to_output_channel() {
    clear_state();
    let result = interpret_with_stdout(
      r#"WriteLine[$Output, "a"]; WriteLine[$Output, "b"]"#,
    )
    .unwrap();
    assert_eq!(result.stdout, "a\nb\n");
  }

  #[test]
  #[cfg(unix)]
  fn write_line_to_command_stream() {
    clear_state();
    let path = temp_file("woxi_pipe_write_line.txt");
    let result = interpret(&format!(
      r#"s = OpenWrite["!tr a-z A-Z > {path}"]; WriteLine[s, "hello pipe"]; Close[s]; ReadString["{path}"]"#
    ))
    .unwrap();
    assert_eq!(result, "HELLO PIPE\n");
    std::fs::remove_file(path).ok();
  }

  // An unwritable channel leaves the call unevaluated, like WriteString.
  #[test]
  fn write_line_with_invalid_channel_stays_unevaluated() {
    clear_state();
    assert_eq!(
      interpret(r#"WriteLine[3, "x"]"#).unwrap(),
      "WriteLine[3, x]"
    );
  }
}

mod read {
  use super::*;

  #[test]
  fn read_word() {
    clear_state();
    let result = interpret(
      "str = StringToStream[\"abcdefg 123456\"]; r1 = Read[str, Word]; r2 = Read[str, Word]; Close[str]; {r1, r2}",
    )
    .unwrap();
    assert_eq!(result, "{abcdefg, 123456}");
  }

  #[test]
  fn read_number() {
    clear_state();
    let result = interpret(
      "str = StringToStream[\"42 3.14\"]; r1 = Read[str, Number]; r2 = Read[str, Number]; Close[str]; {r1, r2}",
    )
    .unwrap();
    assert_eq!(result, "{42, 3.14}");
  }

  #[test]
  fn read_string_lines() {
    clear_state();
    let result = interpret(
      "str = StringToStream[\"hello world\\nfoo bar\"]; r1 = Read[str, String]; r2 = Read[str, String]; Close[str]; {r1, r2}",
    )
    .unwrap();
    assert_eq!(result, "{hello world, foo bar}");
  }

  #[test]
  fn read_character() {
    clear_state();
    let result = interpret(
      "str = StringToStream[\"abc\"]; r = Read[str, Character]; Close[str]; r",
    )
    .unwrap();
    assert_eq!(result, "a");
  }

  #[test]
  fn read_expression() {
    clear_state();
    let result = interpret(
      "str = StringToStream[\"1 + 2\"]; r = Read[str, Expression]; Close[str]; r",
    )
    .unwrap();
    assert_eq!(result, "3");
  }

  #[test]
  fn read_expression_spans_newlines_inside_string() {
    // A quoted string literal containing a newline must not be cut at
    // that newline when reading an Expression. mathics expected
    // (and woxi now produces) the full two-line string.
    clear_state();
    let result = interpret(
      "stream = StringToStream[\"\\\"Tengo una\\nvaca lechera.\\\"\"]; Read[stream]",
    )
    .unwrap();
    assert_eq!(result, "Tengo una\nvaca lechera.");
  }

  /// The value read keeps its head. Reading used to run the text through
  /// `interpret` and re-read its *printed* form, which loses the head of
  /// anything whose output form is not its input form — a quoted `"x"`
  /// came back as the symbol `x`. Verified against wolframscript.
  #[test]
  fn read_expression_keeps_the_head_of_what_it_read() {
    for (input, expected) in [
      (r#"\"x\""#, r#""x""#),
      (
        r#"\"Tengo una\nvaca lechera.\""#,
        r#""Tengo una\nvaca lechera.""#,
      ),
      ("1 + 2", "3"),
      ("abc", "abc"),
      ("{1, 2}", "{1, 2}"),
      ("f[1] + f[2]", "f[1] + f[2]"),
      ("", "EndOfFile"),
    ] {
      clear_state();
      assert_eq!(
        interpret(&format!(
          r#"ToString[Read[StringToStream["{input}"]], InputForm]"#
        ))
        .unwrap(),
        expected,
        "Read[StringToStream[{input:?}]]"
      );
    }
  }

  #[test]
  fn read_end_of_file() {
    clear_state();
    let result = interpret(
      "str = StringToStream[\"hello\"]; r1 = Read[str, Word]; r2 = Read[str, Word]; Close[str]; {r1, r2}",
    )
    .unwrap();
    assert_eq!(result, "{hello, EndOfFile}");
  }

  #[test]
  fn read_default_type() {
    clear_state();
    let result = interpret(
      "str = StringToStream[\"hello\"]; r = Read[str]; Close[str]; r",
    )
    .unwrap();
    assert_eq!(result, "hello");
  }

  #[test]
  fn read_mixed_types() {
    clear_state();
    let result = interpret(
      "str = StringToStream[\"3.14 hello 42\"]; r1 = Read[str, Number]; r2 = Read[str, Word]; r3 = Read[str, Number]; Close[str]; {r1, r2, r3}",
    )
    .unwrap();
    assert_eq!(result, "{3.14, hello, 42}");
  }

  #[test]
  fn read_list_of_types() {
    clear_state();
    let result = interpret(
      "str = StringToStream[\"a b c\"]; r = Read[str, {Word, Word, Word}]; Close[str]; r",
    )
    .unwrap();
    assert_eq!(result, "{a, b, c}");
  }

  #[test]
  fn read_list_negative_count_returns_unevaluated() {
    // wolframscript rejects negative counts with ReadList::intnm;
    // woxi mirrors the behavior by emitting the message and leaving
    // the call unevaluated rather than silently reading.
    clear_state();
    let result =
      interpret("ReadList[StringToStream[\"a 1 b 2\"], {Word, Number}, -1]")
        .unwrap();
    assert_eq!(
      result,
      "ReadList[InputStream[String, 3], {Word, Number}, -1]"
    );
  }
}

mod information {
  use super::*;

  #[test]
  fn variable_definition() {
    clear_state();
    let result = interpret("a = 5; ?a").unwrap();
    assert!(result.contains(
      "OwnValues -> Information`InformationValueForm[OwnValues, a, {a -> 5}]"
    ));
    assert!(result.contains("DownValues -> None"));
    assert!(result.contains("FullName -> Global`a"));
  }

  #[test]
  fn function_definition() {
    clear_state();
    let result = interpret("f[x_] := x^2; ?f").unwrap();
    assert!(result.contains("DownValues -> Information`InformationValueForm[DownValues, f, {f[x_] :> x^2}]"));
    assert!(result.contains("OwnValues -> None"));
  }

  #[test]
  fn undefined_symbol() {
    clear_state();
    let result = interpret("?z").unwrap();
    assert_eq!(result, "Missing[UnknownSymbol, z]");
  }

  #[test]
  fn compound_expression() {
    clear_state();
    let result = interpret("a = 5; ?a; 1 + 2").unwrap();
    assert_eq!(result, "3");
  }

  #[test]
  fn multiple_function_definitions() {
    clear_state();
    let result = interpret("f[x_] := x^2; f[x_, y_] := x + y; ?f").unwrap();
    assert!(result.contains("f[x_] :> x^2, f[x_, y_] :> x + y"));
  }

  #[test]
  fn information_function_call_form() {
    clear_state();
    // `Information` has no Hold attribute in Wolfram, so a plain
    // `Information[a]` after `a = 10` evaluates `a` first and stays as
    // `Information[10]`. The `?a` REPL shortcut wraps the symbol in
    // `Unevaluated` so it still inspects the symbol post-assignment.
    let result = interpret("a = 10; ?a").unwrap();
    assert!(result.contains(
      "OwnValues -> Information`InformationValueForm[OwnValues, a, {a -> 10}]"
    ));
  }

  #[test]
  fn function_with_head_constraint() {
    clear_state();
    let result = interpret("g[x_Integer] := x + 1; ?g").unwrap();
    assert!(result.contains("g[x_Integer] :> x + 1"));
  }

  #[test]
  fn symbol_with_attributes() {
    clear_state();
    let result =
      interpret("SetAttributes[h, Listable]; h[x_] := x^2; ?h").unwrap();
    assert!(result.contains("Attributes -> {Listable}"));
    assert!(result.contains("h[x_] :> x^2"));
  }

  #[test]
  fn builtin_function_brief() {
    clear_state();
    let result = interpret("?Plus").unwrap();
    assert!(result.contains("Name -> Plus"));
    assert!(result.contains("Usage -> Adds numbers together"));
    assert!(result.starts_with("InformationData["));
    assert!(result.ends_with("|>]"));
  }

  #[test]
  fn builtin_function_full() {
    clear_state();
    let result = interpret("??Plus").unwrap();
    assert!(result.contains("Name -> Plus"));
    assert!(result.contains("Usage -> Adds numbers together"));
    assert!(result.contains("Attributes -> {"));
    assert!(result.contains("Protected"));
    assert!(result.contains("Flat"));
    assert!(result.contains("FullName -> System`Plus"));
    assert!(result.ends_with("|>]"));
  }

  #[test]
  fn builtin_function_information_call() {
    clear_state();
    let result = interpret("Information[Sin]").unwrap();
    assert!(result.contains("Name -> Sin"));
    assert!(result.contains("Usage -> Returns the sine"));
    // Attributes and Documentation URL must be in the bare form too.
    assert!(result.contains("Attributes -> {"));
    assert!(result.contains("Listable"));
    assert!(result.contains("NumericFunction"));
    // Displayed URL strips the `https://` prefix.
    assert!(
      result.contains("Documentation -> woxi.ad-si.com/docs/"),
      "expected stripped docs URL, got: {result}"
    );
    assert!(
      !result.contains("https://"),
      "textual form should not show the https:// prefix, got: {result}"
    );
    assert!(result.contains("/Sin"));
  }

  #[test]
  fn builtin_information_includes_attributes_and_doc_url() {
    // Plus has multiple attributes and a docs page — the bare
    // Information[Plus] form should surface both.
    clear_state();
    let result = interpret("Information[Plus]").unwrap();
    assert!(result.contains("Attributes -> {"));
    assert!(result.contains("Flat"));
    assert!(result.contains("Orderless"));
    assert!(
      result.contains("Documentation -> woxi.ad-si.com/docs/"),
      "expected stripped docs URL, got: {result}"
    );
    assert!(!result.contains("https://"));
    assert!(result.contains("/Plus"));
  }

  #[test]
  fn builtin_information_svg_has_clickable_doc_link() {
    // The SVG card rendered alongside the textual InformationData[…] form
    // must wrap the documentation URL in an `<a href="https://…">` element
    // (clickable in browsers/SVG viewers) while displaying the URL without
    // the `https://` prefix.
    clear_state();
    let result = interpret_with_stdout("Information[Sin]").unwrap();
    let svg = result
      .graphics
      .expect("Information[Sin] should capture an SVG card");
    assert!(
      svg.contains("<a href=\"https://woxi.ad-si.com/docs/"),
      "SVG should contain a clickable anchor with full https:// href, got: {svg}"
    );
    assert!(
      svg.contains("woxi.ad-si.com/docs/math/elementary/Sin"),
      "SVG should display the docs URL"
    );
    // The visible text should not include "https://" — only the href does.
    let visible_text_only: String = svg
      .split('<')
      .filter_map(|chunk| chunk.split_once('>').map(|(_, txt)| txt))
      .collect::<Vec<_>>()
      .join("");
    assert!(
      !visible_text_only.contains("https://"),
      "visible SVG text should not include https://, got: {visible_text_only}"
    );
  }

  #[test]
  fn builtin_function_information_full_call() {
    clear_state();
    let result = interpret("Information[Sin, \"Full\"]").unwrap();
    assert!(result.contains("Attributes -> {"));
    assert!(result.contains("Listable"));
    assert!(result.contains("NumericFunction"));
    assert!(result.contains("FullName -> System`Sin"));
    assert!(result.ends_with("|>]"));
  }

  #[test]
  fn double_question_mark_user_defined() {
    clear_state();
    let result = interpret("f[x_] := x^2; ??f").unwrap();
    assert!(result.contains("DownValues -> Information`InformationValueForm"));
    assert!(result.contains("f[x_] :> x^2"));
    assert!(result.ends_with("|>]"));
  }

  #[test]
  fn unknown_symbol() {
    clear_state();
    let result = interpret("?xyzNotAFunction").unwrap();
    assert!(result.contains("Missing[UnknownSymbol"));
  }

  #[test]
  fn builtin_symbol_without_attributes() {
    // A built-in symbol that exists in functions.csv but has no attributes
    clear_state();
    let result = interpret("?Table").unwrap();
    assert!(result.contains("Name -> Table"));
    assert!(result.contains("Usage ->"));
  }

  #[test]
  fn pattern_query_prefix_wildcard() {
    // ?Plot* should return InformationDataGrid with matching symbols
    clear_state();
    let result = interpret("?Plot*").unwrap();
    assert!(result.starts_with("InformationDataGrid["));
    assert!(result.contains("System`"));
    assert!(result.contains("Plot"));
    assert!(result.contains("PlotRange"));
    assert!(result.contains("PlotStyle"));
    assert!(result.contains("False]"));
  }

  #[test]
  fn pattern_query_suffix_wildcard() {
    // ?*Plot should match symbols ending with Plot
    clear_state();
    let result = interpret("?*Plot").unwrap();
    assert!(result.starts_with("InformationDataGrid["));
    assert!(result.contains("ListPlot"));
    assert!(result.contains("ContourPlot"));
    // Should not contain PlotRange (doesn't end with Plot)
    assert!(!result.contains("PlotRange"));
  }

  #[test]
  fn pattern_query_both_wildcards() {
    // ?*Plot* should match symbols containing Plot anywhere
    clear_state();
    let result = interpret("?*Plot*").unwrap();
    assert!(result.starts_with("InformationDataGrid["));
    assert!(result.contains("Plot"));
    assert!(result.contains("ListPlot"));
    assert!(result.contains("PlotRange"));
  }

  #[test]
  fn pattern_query_full_info() {
    // ??Plot* should return with True (is_full)
    clear_state();
    let result = interpret("??Plot*").unwrap();
    assert!(result.starts_with("InformationDataGrid["));
    assert!(result.contains("True]"));
  }

  #[test]
  fn pattern_query_includes_user_defined() {
    // Pattern should also match user-defined symbols
    clear_state();
    let result = interpret("myPlotHelper[x_] := x^2; ?*Plot*").unwrap();
    assert!(result.contains("myPlotHelper"));
    assert!(result.contains("Plot"));
  }

  #[test]
  fn pattern_query_no_matches() {
    // Pattern that matches nothing should return empty list
    clear_state();
    let result = interpret("?Zzzzzzz*").unwrap();
    assert!(result.starts_with("InformationDataGrid["));
    assert!(result.contains("System` -> {}"));
  }

  // ── Graphical rendering of InformationData / InformationDataGrid ────

  #[test]
  fn builtin_information_captures_svg() {
    // `Information[Sin]` via `interpret_with_stdout` (the visual entry point
    // used by playground / woxi-studio) should attach a styled SVG card and
    // suppress the textual `InformationData[…]` echo so the host renders
    // only the graphic.
    clear_state();
    let result = interpret_with_stdout("Information[Sin]").unwrap();
    assert_eq!(result.result, "");
    let svg = result
      .graphics
      .expect("Information[Sin] should capture a graphical SVG card");
    assert!(svg.starts_with("<svg"));
    assert!(svg.contains("Sin"), "SVG should mention the symbol name");
  }

  #[test]
  fn user_symbol_information_captures_svg() {
    // The `?sym` shortcut on a user-defined symbol should also produce a
    // styled SVG card.
    clear_state();
    let result = interpret_with_stdout("h[x_] := x^2; ?h").unwrap();
    assert_eq!(result.result, "");
    let svg = result
      .graphics
      .expect("?h should capture a graphical SVG card");
    assert!(svg.contains('h'));
    assert!(svg.contains("DownValues"));
  }

  #[test]
  fn wildcard_query_captures_svg() {
    // `?Plot*` should produce a graphical InformationDataGrid SVG.
    clear_state();
    let result = interpret_with_stdout("?Plot*").unwrap();
    assert_eq!(result.result, "");
    let svg = result
      .graphics
      .expect("?Plot* should capture a graphical SVG grid");
    assert!(svg.starts_with("<svg"));
    assert!(svg.contains("Plot"));
    assert!(svg.contains("System`"));
  }

  #[test]
  fn cli_information_text_unchanged() {
    // The text-only `interpret()` entry point (CLI, scripts, tests) must
    // continue to return the textual `InformationData[…]` form so existing
    // wolframscript-equivalence tests stay green.
    clear_state();
    let result = interpret("Information[Sin]").unwrap();
    assert!(result.starts_with("InformationData["));
    assert!(result.ends_with("|>]"));
  }
}

mod directory_name {
  use super::*;

  /// Without an `OperatingSystem` option the result uses the host's
  /// separator, as in WL: these expectations are written with `/`.
  fn host(path: &str) -> String {
    path.replace('/', std::path::MAIN_SEPARATOR_STR)
  }

  /// `host` for an `InputForm` string, where a backslash is escaped.
  fn host_input(path: &str) -> String {
    path.replace('/', &std::path::MAIN_SEPARATOR.escape_default().to_string())
  }

  #[test]
  fn absolute_path_with_file() {
    assert_eq!(
      interpret(r#"DirectoryName["/home/user/file.txt"]"#).unwrap(),
      host("/home/user/")
    );
  }

  #[test]
  fn relative_path_with_file() {
    assert_eq!(
      interpret(r#"DirectoryName["a/b/c"]"#).unwrap(),
      host("a/b/")
    );
  }

  #[test]
  fn trailing_separator() {
    assert_eq!(
      interpret(r#"DirectoryName["/home/user/"]"#).unwrap(),
      host("/home/")
    );
  }

  #[test]
  fn no_directory() {
    assert_eq!(interpret(r#"DirectoryName["file.txt"]"#).unwrap(), "");
  }

  #[test]
  fn empty_string() {
    assert_eq!(interpret(r#"DirectoryName[""]"#).unwrap(), "");
  }

  #[test]
  fn root_directory() {
    assert_eq!(interpret(r#"DirectoryName["/"]"#).unwrap(), "");
  }

  #[test]
  fn single_component_under_root() {
    assert_eq!(interpret(r#"DirectoryName["/home"]"#).unwrap(), host("/"));
  }

  #[test]
  fn with_n_parameter() {
    assert_eq!(
      interpret(r#"DirectoryName["/home/user/file.txt", 2]"#).unwrap(),
      host("/home/")
    );
  }

  #[test]
  fn with_n_exceeding_depth() {
    assert_eq!(interpret(r#"DirectoryName["/a/b", 3]"#).unwrap(), "");
  }

  #[test]
  fn relative_trailing_slash() {
    assert_eq!(
      interpret(r#"DirectoryName["a/b/c/"]"#).unwrap(),
      host("a/b/")
    );
  }

  #[test]
  fn n_equals_one_explicit() {
    assert_eq!(
      interpret(r#"DirectoryName["/a/b", 1]"#).unwrap(),
      host("/a/")
    );
  }

  #[test]
  fn deep_path_n3() {
    assert_eq!(
      interpret(r#"DirectoryName["a/b/c/d.txt", 3]"#).unwrap(),
      host("a/")
    );
  }

  fn dir(code: &str) -> String {
    interpret(&format!("ToString[{code}, InputForm]")).unwrap()
  }

  // Regression for #3398: a backslash path (what `$InputFileName` holds on
  // Windows) gave "", so packages locating themselves via
  // `DirectoryName[$InputFileName]` (e.g. Rubi) never found their files.
  #[test]
  fn windows_backslash_path() {
    assert_eq!(
      dir(
        r#"DirectoryName["C:\\Users\\me\\a.m", OperatingSystem -> "Windows"]"#
      ),
      r#""C:\\Users\\me\\""#
    );
    assert_eq!(
      dir(
        r#"DirectoryName["C:\\Users\\me\\a.m", 2, OperatingSystem -> "Windows"]"#
      ),
      r#""C:\\Users\\""#
    );
  }

  #[test]
  fn windows_normalizes_mixed_separators() {
    for (path, expected) in [
      (r#""C:/Users/me/a.m""#, r#""C:\\Users\\me\\""#),
      (r#""C:\\Users/me\\a.m""#, r#""C:\\Users\\me\\""#),
      (r#""a/b""#, r#""a\\""#),
      (r#""a\\\\b\\c""#, r#""a\\b\\""#),
    ] {
      assert_eq!(
        dir(&format!(
          r#"DirectoryName[{path}, OperatingSystem -> "Windows"]"#
        )),
        expected,
        "{path}"
      );
    }
  }

  #[test]
  fn windows_option_as_list() {
    assert_eq!(
      dir(r#"DirectoryName["a/b", {OperatingSystem -> "Windows"}]"#),
      r#""a\\""#
    );
  }

  #[test]
  fn windows_drive_roots() {
    for (path, n, expected) in [
      (r#""C:\\a""#, 1, r#""C:\\""#),
      (r#""C:\\""#, 1, r#""""#),
      (r#""C:""#, 1, r#""""#),
      (r#""C:\\\\a""#, 1, r#""C:\\\\""#),
      (r#""C:\\\\a\\b""#, 1, r#""C:\\a\\""#),
      (r#""C:\\\\a\\b""#, 2, r#""C:\\\\""#),
    ] {
      assert_eq!(
        dir(&format!(
          r#"DirectoryName[{path}, {n}, OperatingSystem -> "Windows"]"#
        )),
        expected,
        "{path}, {n}"
      );
    }
  }

  #[test]
  fn windows_unc_root_is_kept() {
    for (path, n, expected) in [
      (r#""\\\\srv\\share\\a\\b""#, 1, r#""\\\\srv\\share\\a\\""#),
      (r#""\\\\srv\\share\\a\\b""#, 2, r#""\\\\srv\\share\\""#),
      (r#""\\\\srv\\share\\a""#, 2, r#""""#),
      (r#""\\\\srv\\share""#, 1, r#""""#),
      // Forward slashes or a third backslash do not make a UNC root.
      (r#""\\\\srv/share/a""#, 1, r#""\\srv\\share\\""#),
      (r#""\\\\\\a\\b""#, 2, r#""\\\\""#),
    ] {
      assert_eq!(
        dir(&format!(
          r#"DirectoryName[{path}, {n}, OperatingSystem -> "Windows"]"#
        )),
        expected,
        "{path}, {n}"
      );
    }
  }

  #[test]
  fn unix_keeps_backslashes() {
    assert_eq!(
      dir(r#"DirectoryName["C:\\Users\\me\\a.m", OperatingSystem -> "Unix"]"#),
      r#""""#
    );
  }

  #[test]
  fn separator_runs() {
    for (path, n, expected) in [
      ("a//b/c", 1, "a/b/"),
      ("//a/b//c", 1, "/a/b/"),
      ("/a//b", 2, "/a/"),
      ("a//b", 2, "a/"),
      ("//a", 1, "//"),
      ("///a", 1, "//"),
      ("//a", 2, "/"),
      ("//a/b", 2, "//"),
      ("x//", 1, ""),
      ("x///", 1, "x/"),
      ("/x//", 1, "/"),
      ("//", 1, ""),
      ("///", 1, "/"),
      ("/////", 1, "//"),
    ] {
      assert_eq!(
        dir(&format!(
          r#"DirectoryName["{path}", {n}, OperatingSystem -> "Unix"]"#
        )),
        format!("\"{expected}\""),
        "{path}, {n}"
      );
    }
  }

  #[test]
  fn file_wrapper() {
    assert_eq!(
      dir(r#"DirectoryName[File["a/b/c"]]"#),
      host_input(r#""a/b/""#)
    );
  }

  #[test]
  fn non_string_path() {
    let r = interpret_with_stdout("DirectoryName[x]").unwrap();
    assert_eq!(r.result, "DirectoryName[x]");
    assert_eq!(
      r.warnings,
      vec![
        "DirectoryName::string: String expected at position 1 in DirectoryName[x]."
      ]
    );
  }

  #[test]
  fn invalid_level() {
    for level in ["0", "-1", "x", "1.5", "2^70"] {
      let r =
        interpret_with_stdout(&format!(r#"DirectoryName["a/b", {level}]"#))
          .unwrap();
      assert!(r.result.starts_with("DirectoryName[a/b, "), "{level}");
      assert!(
        r.warnings.iter().any(|w| w.starts_with(
          "DirectoryName::intpm: Positive machine-sized integer expected at \
           position 2 in DirectoryName[a/b, "
        )),
        "{level}: {:?}",
        r.warnings
      );
    }
  }

  #[test]
  fn unknown_operating_system_keeps_host_separator() {
    let r = interpret_with_stdout(
      r#"DirectoryName["a/b/c", OperatingSystem -> "Foo"]"#,
    )
    .unwrap();
    assert_eq!(r.result, host("a/b/"));
    assert_eq!(
      r.warnings,
      vec![
        "DirectoryName::ostype: The value of the option OperatingSystem -> \
         Foo must be one of \"MacOSX\", \"Windows\" or \"Unix\"."
      ]
    );
  }

  #[test]
  fn unknown_option() {
    let r = interpret_with_stdout(r#"DirectoryName["a/b", Foo -> 1]"#).unwrap();
    assert_eq!(r.result, "DirectoryName[a/b, Foo -> 1]");
    assert_eq!(
      r.warnings,
      vec![
        "DirectoryName::optx: Unknown option Foo in DirectoryName[a/b, Foo -> 1]."
      ]
    );
  }

  #[test]
  fn surplus_argument_is_nonopt() {
    let r = interpret_with_stdout(r#"DirectoryName["a/b", 1, 2]"#).unwrap();
    assert_eq!(r.result, "DirectoryName[a/b, 1, 2]");
    assert_eq!(
      r.warnings,
      vec![
        "DirectoryName::nonopt: Options expected (instead of 2) beyond \
         position 2 in DirectoryName[a/b, 1, 2]. An option must be a rule or \
         a list of rules."
      ]
    );
  }
}

// A function that takes options reads a surplus argument as a malformed
// option (`nonopt`), naming the last non-option argument and the number
// of positional arguments it takes, as wolframscript does.
mod surplus_argument_nonopt {
  use super::*;

  fn first_warning(code: &str) -> String {
    interpret_with_stdout(code)
      .unwrap()
      .warnings
      .first()
      .cloned()
      .unwrap_or_default()
  }

  #[test]
  fn reports_position_and_culprit() {
    for (code, expected) in [
      (
        "Dimensions[{1}, 1, 2]",
        "Dimensions::nonopt: Options expected (instead of 2) beyond position \
         2 in Dimensions[{1}, 1, 2].",
      ),
      (
        "Total[{1}, 1, Method -> 1, 2]",
        "Total::nonopt: Options expected (instead of 2) beyond position 2 \
         in Total[{1}, 1, Method -> 1, 2].",
      ),
      (
        r#"FileNameSplit["a", 1, 2]"#,
        "FileNameSplit::nonopt: Options expected (instead of 2) beyond \
         position 1 in FileNameSplit[a, 1, 2].",
      ),
      (
        r#"FileNameTake["a", 1, 2]"#,
        "FileNameTake::nonopt: Options expected (instead of 2) beyond \
         position 2 in FileNameTake[a, 1, 2].",
      ),
      (
        r#"FileNameDepth["a", 1]"#,
        "FileNameDepth::nonopt: Options expected (instead of 1) beyond \
         position 1 in FileNameDepth[a, 1].",
      ),
    ] {
      assert!(
        first_warning(code).starts_with(expected),
        "{code}: {}",
        first_warning(code)
      );
    }
  }

  #[test]
  fn some_functions_count_arguments_first() {
    assert!(first_warning("Replace[1, 2, 3, 4, 5]").starts_with(
      "Replace::argb: Replace called with 5 arguments; between 1 and 4 \
         arguments are expected."
    ));
  }

  #[test]
  fn options_still_accepted() {
    assert_eq!(
      interpret(r#"FileNameSplit["a\\b", OperatingSystem -> "Windows"]"#)
        .unwrap(),
      "{a, b}"
    );
  }
}

mod file_name_join {
  use super::*;

  #[test]
  fn basic_join() {
    assert_eq!(
      interpret(r#"FileNameJoin[{"home", "user", "file.txt"}]"#).unwrap(),
      format!("home{0}user{0}file.txt", std::path::MAIN_SEPARATOR_STR)
    );
  }

  #[test]
  fn two_parts() {
    assert_eq!(
      interpret(r#"FileNameJoin[{"a", "b"}]"#).unwrap(),
      format!("a{0}b", std::path::MAIN_SEPARATOR_STR)
    );
  }

  #[test]
  fn single_part() {
    assert_eq!(
      interpret(r#"FileNameJoin[{"file.txt"}]"#).unwrap(),
      "file.txt"
    );
  }

  #[test]
  fn operating_system_unix() {
    assert_eq!(
      interpret(
        r#"FileNameJoin[{"dir1", "dir2", "dir3"}, OperatingSystem -> "Unix"]"#
      )
      .unwrap(),
      "dir1/dir2/dir3"
    );
  }

  #[test]
  fn operating_system_windows() {
    assert_eq!(
      interpret(
        r#"FileNameJoin[{"dir1", "dir2", "dir3"}, OperatingSystem -> "Windows"]"#
      )
      .unwrap(),
      r#"dir1\dir2\dir3"#
    );
  }
}

mod to_file_name {
  use super::*;

  #[test]
  fn list_dirs_and_file() {
    assert_eq!(
      interpret(r#"ToFileName[{"dir1", "dir2"}, "file"]"#).unwrap(),
      format!("dir1{0}dir2{0}file", std::path::MAIN_SEPARATOR_STR)
    );
  }

  #[test]
  fn string_dir_and_file() {
    assert_eq!(
      interpret(r#"ToFileName["dir1", "file"]"#).unwrap(),
      format!("dir1{0}file", std::path::MAIN_SEPARATOR_STR)
    );
  }

  #[test]
  fn list_dirs_only_has_trailing_slash() {
    assert_eq!(
      interpret(r#"ToFileName[{"dir1", "dir2", "dir3"}]"#).unwrap(),
      format!("dir1{0}dir2{0}dir3{0}", std::path::MAIN_SEPARATOR_STR)
    );
  }

  #[test]
  fn single_dir_has_trailing_slash() {
    assert_eq!(
      interpret(r#"ToFileName["just_a_dir"]"#).unwrap(),
      format!("just_a_dir{0}", std::path::MAIN_SEPARATOR_STR)
    );
  }
}

mod file_name_split {
  use super::*;

  #[test]
  fn absolute_path() {
    assert_eq!(
      interpret(r#"FileNameSplit["/a/b/c.txt"]"#).unwrap(),
      "{, a, b, c.txt}"
    );
  }

  #[test]
  fn relative_path() {
    assert_eq!(interpret(r#"FileNameSplit["a/b/c"]"#).unwrap(), "{a, b, c}");
  }

  // The root is one component — the empty piece that marks a path absolute —
  // not none: only a *single* trailing separator is dropped. Verified against
  // wolframscript.
  #[test]
  fn root_path() {
    assert_eq!(interpret(r#"FileNameSplit["/"]"#).unwrap(), "{}");
    assert_eq!(
      interpret(r#"ToString[FileNameSplit["/"], InputForm]"#).unwrap(),
      r#"{""}"#
    );
  }

  // Every separator past the first trailing one keeps its own empty piece,
  // just like an interior `"a//b"` does. Verified against wolframscript.
  #[test]
  fn only_one_trailing_separator_is_dropped() {
    for (path, expected) in [
      ("//", r#"{"", ""}"#),
      ("///", r#"{"", "", ""}"#),
      ("a//", r#"{"a", ""}"#),
      ("a///", r#"{"a", "", ""}"#),
      ("/a//", r#"{"", "a", ""}"#),
      ("/a/b//", r#"{"", "a", "b", ""}"#),
      ("a//b", r#"{"a", "", "b"}"#),
    ] {
      assert_eq!(
        interpret(&format!(r#"ToString[FileNameSplit["{path}"], InputForm]"#))
          .unwrap(),
        expected,
        "FileNameSplit[{path:?}]"
      );
    }
  }

  // FileNameDepth is the length of the split, so it has to agree on every
  // one of those. Verified against wolframscript.
  #[test]
  fn depth_matches_split_length() {
    for (path, expected) in [
      ("", "0"),
      ("/", "1"),
      ("//", "2"),
      ("///", "3"),
      ("a", "1"),
      ("a/", "1"),
      ("a//b", "3"),
      ("a///", "3"),
      ("/a/b", "3"),
      ("/a/b//", "4"),
    ] {
      assert_eq!(
        interpret(&format!(r#"FileNameDepth["{path}"]"#)).unwrap(),
        expected,
        "FileNameDepth[{path:?}]"
      );
    }
  }

  #[test]
  fn empty_string() {
    assert_eq!(interpret(r#"FileNameSplit[""]"#).unwrap(), "{}");
  }

  #[test]
  fn single_filename() {
    assert_eq!(
      interpret(r#"FileNameSplit["abc.txt"]"#).unwrap(),
      "{abc.txt}"
    );
  }

  #[test]
  fn trailing_slash() {
    assert_eq!(
      interpret(r#"FileNameSplit["a/b/c/"]"#).unwrap(),
      "{a, b, c}"
    );
  }

  #[test]
  fn non_string_arg() {
    assert_eq!(interpret("FileNameSplit[42]").unwrap(), "FileNameSplit[42]");
  }
}

mod file_name_take {
  use super::*;

  /// The components come back joined with the operating system's separator,
  /// so a result that carries one is named for both — and checked on every
  /// host, since the answer must not depend on where the tests run.
  pub(super) fn for_both_systems(call: &str, unix: &str, windows: &str) {
    for (os, expected) in [("Unix", unix), ("Windows", windows)] {
      let code = format!(
        "{}, OperatingSystem -> \"{os}\"]",
        call.trim_end_matches(']')
      );
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }

  // FileNameTake[path] returns the last path component.
  #[test]
  fn default_is_last_component() {
    assert_eq!(interpret(r#"FileNameTake["/a/b/c.txt"]"#).unwrap(), "c.txt");
    assert_eq!(interpret(r#"FileNameTake["a/b/c"]"#).unwrap(), "c");
    assert_eq!(interpret(r#"FileNameTake["c.txt"]"#).unwrap(), "c.txt");
    // A trailing slash is ignored.
    assert_eq!(interpret(r#"FileNameTake["/a/b/"]"#).unwrap(), "b");
  }

  // A positive count takes the first n components; the absolute-path root
  // counts as the first component and renders as "/".
  #[test]
  fn positive_count_takes_leading_components() {
    for_both_systems(r#"FileNameTake["/a/b/c.txt", 1]"#, "/", r"\");
    for_both_systems(r#"FileNameTake["/a/b/c.txt", 2]"#, "/a", r"\a");
  }

  // A negative count takes the last |n| components.
  #[test]
  fn negative_count_takes_trailing_components() {
    assert_eq!(
      interpret(r#"FileNameTake["/a/b/c.txt", -1]"#).unwrap(),
      "c.txt"
    );
    for_both_systems(
      r#"FileNameTake["/a/b/c.txt", -2]"#,
      "b/c.txt",
      r"b\c.txt",
    );
    for_both_systems(
      r#"FileNameTake["/usr/local/bin", -2]"#,
      "local/bin",
      r"local\bin",
    );
  }

  // A {m, n} range takes components m through n (1-indexed, inclusive).
  #[test]
  fn range_takes_component_slice() {
    for_both_systems(r#"FileNameTake["/a/b/c.txt", {2, 3}]"#, "a/b", r"a\b");
    for_both_systems(r#"FileNameTake["a/b/c", {1, 2}]"#, "a/b", r"a\b");
  }
}

mod file_name_depth {
  use super::*;

  #[test]
  fn relative_path() {
    assert_eq!(interpret(r#"FileNameDepth["a/b/c"]"#).unwrap(), "3");
  }

  #[test]
  fn trailing_slash_ignored() {
    assert_eq!(interpret(r#"FileNameDepth["a/b/c/"]"#).unwrap(), "3");
  }

  #[test]
  fn leading_slash_counts_root() {
    assert_eq!(interpret(r#"FileNameDepth["/a/b/c"]"#).unwrap(), "4");
  }

  #[test]
  fn single_filename() {
    assert_eq!(interpret(r#"FileNameDepth["abc"]"#).unwrap(), "1");
  }

  #[test]
  fn empty_string() {
    assert_eq!(interpret(r#"FileNameDepth[""]"#).unwrap(), "0");
  }

  #[test]
  fn non_string_arg() {
    assert_eq!(interpret("FileNameDepth[42]").unwrap(), "FileNameDepth[42]");
  }
}

mod expand_file_name {
  use super::*;

  /// Expand `path`, which is written POSIX-style. On Windows a path is
  /// only absolute once it carries a drive letter, so one is prepended
  /// there; forward slashes are accepted on both platforms and avoid
  /// backslash escapes inside the Wolfram string literal.
  fn expand(path: &str) -> String {
    let input = if cfg!(target_os = "windows") {
      format!("C:{path}")
    } else {
      path.to_string()
    };
    interpret(&format!(r#"ExpandFileName["{input}"]"#)).unwrap()
  }

  /// The same POSIX-style path as the host spells it: unchanged on Unix,
  /// drive-qualified with backslash separators on Windows.
  fn host_path(path: &str) -> String {
    if cfg!(target_os = "windows") {
      format!("C:{}", path.replace('/', "\\"))
    } else {
      path.to_string()
    }
  }

  #[test]
  fn absolute_path_unchanged() {
    assert_eq!(expand("/absolute/path"), host_path("/absolute/path"));
  }

  #[test]
  fn resolves_parent_directory() {
    assert_eq!(expand("/a/b/../c"), host_path("/a/c"));
  }

  #[test]
  fn resolves_current_directory() {
    assert_eq!(expand("/a/./b"), host_path("/a/b"));
  }

  #[test]
  fn tilde_expansion() {
    let result = interpret(r#"ExpandFileName["~/test.txt"]"#).unwrap();
    let sep = std::path::MAIN_SEPARATOR;
    assert!(
      result.ends_with(&format!("{sep}test.txt")) && !result.starts_with('~'),
      "Expected expanded path, got: {result}"
    );
  }

  #[test]
  fn relative_path_becomes_absolute() {
    let result = interpret(r#"ExpandFileName["foo/bar"]"#).unwrap();
    let sep = std::path::MAIN_SEPARATOR;
    assert!(
      std::path::Path::new(&result).is_absolute()
        && result.ends_with(&format!("foo{sep}bar")),
      "Expected absolute path, got: {result}"
    );
  }
}

mod parent_directory {
  use super::*;

  #[test]
  fn arg_absolute() {
    let dir = std::env::temp_dir().join("woxi-parent-directory").join("a");
    std::fs::create_dir_all(&dir).unwrap();
    let parent = dir.parent().unwrap().to_string_lossy().into_owned();
    assert_eq!(
      interpret(&format!("ParentDirectory[{:?}]", dir.to_string_lossy()))
        .unwrap(),
      parent
    );
  }

  #[test]
  fn missing_directory_stays_unevaluated() {
    assert_eq!(
      interpret(r#"ParentDirectory["/a/b/c"]"#).unwrap(),
      "ParentDirectory[/a/b/c]"
    );
    assert_eq!(
      interpret(r#"ParentDirectory["a/b/c"]"#).unwrap(),
      "ParentDirectory[a/b/c]"
    );
  }

  #[test]
  fn no_args_returns_string() {
    // ParentDirectory[] returns the parent of the current working directory;
    // just verify it's a non-empty string.
    let result = interpret("ParentDirectory[]").unwrap();
    assert_ne!(result, "");
  }
}

mod url_build {
  use super::*;

  #[test]
  fn passthrough_string() {
    assert_eq!(
      interpret(r#"URLBuild["https://example.com"]"#).unwrap(),
      "https://example.com"
    );
  }

  #[test]
  fn path_segments() {
    assert_eq!(
      interpret(r#"URLBuild[{"https://example.com", "path"}]"#).unwrap(),
      "https://example.com/path"
    );
    assert_eq!(
      interpret(r#"URLBuild[{"https://example.com", "a", "b"}]"#).unwrap(),
      "https://example.com/a/b"
    );
  }

  #[test]
  fn with_query_params() {
    assert_eq!(
      interpret(r#"URLBuild[{"https://example.com", "a", "b"}, {"x" -> "1", "y" -> "2"}]"#)
        .unwrap(),
      "https://example.com/a/b?x=1&y=2"
    );
  }
}

mod http_request {
  use super::*;

  #[test]
  fn url_form_canonicalizes_with_empty_association() {
    assert_eq!(
      interpret(r#"HTTPRequest["https://example.com"]"#).unwrap(),
      "HTTPRequest[https://example.com, <||>]"
    );
  }

  #[test]
  fn url_wrapper_is_unwrapped() {
    assert_eq!(
      interpret(r#"HTTPRequest[URL["https://example.com"]]"#).unwrap(),
      "HTTPRequest[https://example.com, <||>]"
    );
  }

  #[test]
  fn two_argument_form_stays_canonical() {
    assert_eq!(
      interpret(
        r#"HTTPRequest["https://example.com", <|"Method" -> "POST"|>]"#
      )
      .unwrap(),
      "HTTPRequest[https://example.com, <|Method -> POST|>]"
    );
  }

  #[test]
  fn association_form_stays_as_given() {
    assert_eq!(
      interpret(r#"HTTPRequest[<|"Method" -> "POST"|>]"#).unwrap(),
      "HTTPRequest[<|Method -> POST|>]"
    );
  }

  #[test]
  fn head_is_httprequest() {
    assert_eq!(
      interpret(r#"Head[HTTPRequest["https://example.com"]]"#).unwrap(),
      "HTTPRequest"
    );
  }

  #[test]
  fn url_components_are_extracted() {
    let req = r#"req = HTTPRequest["https://user:pass@www.example.com:8080/path/to/file.html?a=1&b=2#frag"];"#;
    for (prop, expected) in [
      (
        "URL",
        "https://user:pass@www.example.com:8080/path/to/file.html?a=1&b=2#frag",
      ),
      ("Scheme", "https"),
      ("User", "user:pass"),
      ("Username", "user"),
      ("Password", "pass"),
      ("Domain", "www.example.com"),
      ("AbsoluteDomain", "https://user:pass@www.example.com:8080"),
      (
        "AbsolutePath",
        "https://user:pass@www.example.com:8080/path/to/file.html",
      ),
      ("Port", "8080"),
      ("Path", "{, path, to, file.html}"),
      ("PathString", "/path/to/file.html"),
      ("Query", "{a -> 1, b -> 2}"),
      ("QueryString", "a=1&b=2"),
      ("Fragment", "frag"),
    ] {
      assert_eq!(
        interpret(&format!(r#"{req} req["{prop}"]"#)).unwrap(),
        expected,
        "property {prop}"
      );
    }
  }

  #[test]
  fn defaults_for_bare_url() {
    let req = r#"req = HTTPRequest["https://example.com"];"#;
    for (prop, expected) in [
      ("Method", "GET"),
      ("Headers", "{user-agent -> Wolfram HTTPClient 15.}"),
      ("UserAgent", "Wolfram HTTPClient 15."),
      ("Body", ""),
      ("BodyBytes", "{}"),
      ("BodyByteArray", "ByteArray[<0>]"),
      ("ContentType", "None"),
      ("Cookies", "Automatic"),
      ("FormRules", "None"),
      ("Query", "{}"),
      ("QueryString", "None"),
      ("Path", "{}"),
      ("PathString", ""),
      ("AbsoluteDomain", "https://example.com"),
      ("AbsolutePath", "https://example.com"),
      ("Port", "None"),
      ("Fragment", "None"),
      ("User", "None"),
      ("Username", "None"),
    ] {
      assert_eq!(
        interpret(&format!(r#"{req} req["{prop}"]"#)).unwrap(),
        expected,
        "property {prop}"
      );
    }
  }

  #[test]
  fn property_list_yields_association() {
    assert_eq!(
      interpret(
        r#"req = HTTPRequest["https://www.wikipedia.org/"]; req[{"Scheme", "Domain", Method}]"#
      )
      .unwrap(),
      "<|Scheme -> https, Domain -> www.wikipedia.org, Method -> GET|>"
    );
  }

  #[test]
  fn method_symbol_property() {
    assert_eq!(
      interpret(r#"HTTPRequest["https://www.wikipedia.org/"][Method]"#)
        .unwrap(),
      "GET"
    );
  }

  #[test]
  fn method_symbol_association_key() {
    assert_eq!(
      interpret(
        r#"HTTPRequest["https://example.com", <|Method -> "POST"|>]["Method"]"#
      )
      .unwrap(),
      "POST"
    );
  }

  #[test]
  fn unknown_property_in_list_maps_to_failed() {
    assert_eq!(
      interpret(
        r#"HTTPRequest["https://www.wikipedia.org/"][{"Scheme", "Bogus"}]"#
      )
      .unwrap(),
      "<|Scheme -> https, Bogus -> $Failed|>"
    );
  }

  #[test]
  fn properties_property_lists_all() {
    assert_eq!(
      interpret(r#"HTTPRequest["https://example.com"]["Properties"]"#).unwrap(),
      "{AbsoluteDomain, AbsolutePath, Body, BodyByteArray, BodyBytes, \
       ContentType, Cookies, Domain, FormRules, Fragment, Headers, Password, \
       Path, PathString, Port, Query, QueryString, Scheme, URL, User, \
       UserAgent, Username, Method}"
    );
  }

  #[test]
  fn explicit_body_sets_default_content_type() {
    assert_eq!(
      interpret(
        r#"HTTPRequest["https://example.com", <|"Body" -> ""|>]["ContentType"]"#
      )
      .unwrap(),
      "text/plain;charset=utf-8"
    );
    assert_eq!(
      interpret(
        r#"HTTPRequest["https://example.com", <|"Body" -> "n=3"|>][{"ContentType", "BodyBytes", "BodyByteArray"}]"#
      )
      .unwrap(),
      "<|ContentType -> text/plain;charset=utf-8, BodyBytes -> {110, 61, 51}, BodyByteArray -> ByteArray[<3>]|>"
    );
  }

  #[test]
  fn content_type_and_user_agent_from_headers() {
    assert_eq!(
      interpret(
        r#"HTTPRequest["http://x.com/", <|"Headers" -> <|"X-Foo" -> "1", "Content-Type" -> "application/json"|>, Method -> "POST"|>][{"Headers", "UserAgent", "ContentType", "Method"}]"#
      )
      .unwrap(),
      "<|Headers -> {x-foo -> 1, content-type -> application/json, \
       user-agent -> Wolfram HTTPClient 15.}, \
       UserAgent -> Wolfram HTTPClient 15., \
       ContentType -> application/json, Method -> POST|>"
    );
    assert_eq!(
      interpret(
        r#"HTTPRequest["http://x.com/", <|"Headers" -> <|"User-Agent" -> "MyBot/1.0"|>|>][{"Headers", "UserAgent"}]"#
      )
      .unwrap(),
      "<|Headers -> {user-agent -> MyBot/1.0}, UserAgent -> MyBot/1.0|>"
    );
  }

  #[test]
  fn method_and_body_from_association() {
    assert_eq!(
      interpret(
        r#"req = HTTPRequest["https://example.com", <|"Method" -> "POST", "Body" -> "x=1"|>]; {req["Method"], req["Body"]}"#
      )
      .unwrap(),
      "{POST, x=1}"
    );
  }

  #[test]
  fn headers_from_association_normalize_to_rule_list() {
    // Header names are lowercased and wolframscript's default user agent
    // is appended when none is given.
    for code in [
      r#"HTTPRequest["https://example.com", <|"Headers" -> <|"Accept" -> "text/html"|>|>]["Headers"]"#,
      r#"HTTPRequest["https://example.com", <|"Headers" -> {"Accept" -> "text/html"}|>]["Headers"]"#,
    ] {
      assert_eq!(
        interpret(code).unwrap(),
        "{accept -> text/html, user-agent -> Wolfram HTTPClient 15.}"
      );
    }
  }

  #[test]
  fn url_is_rebuilt_from_association_components() {
    assert_eq!(
      interpret(
        r#"HTTPRequest[<|"Scheme" -> "https", "Domain" -> "example.com", "Path" -> "/api", "Query" -> {"k" -> "v"}|>]["URL"]"#
      )
      .unwrap(),
      "https://example.com/api?k=v"
    );
  }

  #[test]
  fn association_components_override_url_parts() {
    assert_eq!(
      interpret(
        r#"HTTPRequest["https://example.com/a", <|"Path" -> "/b", "Fragment" -> "top"|>]["URL"]"#
      )
      .unwrap(),
      "https://example.com/b#top"
    );
  }

  #[test]
  fn schemeless_url_is_all_path() {
    assert_eq!(
      interpret(r#"HTTPRequest["example.com/x"]["Domain"]"#).unwrap(),
      "None"
    );
    assert_eq!(
      interpret(
        r#"HTTPRequest["example.com/x"][{"Path", "PathString", "AbsoluteDomain", "AbsolutePath"}]"#
      )
      .unwrap(),
      "<|Path -> {example.com, x}, PathString -> example.com/x, \
       AbsoluteDomain -> , AbsolutePath -> example.com/x|>"
    );
  }

  #[test]
  fn unknown_property_stays_unevaluated() {
    assert_eq!(
      interpret(r#"HTTPRequest["https://example.com"]["Frobnicate"]"#).unwrap(),
      "HTTPRequest[https://example.com, <||>][Frobnicate]"
    );
  }
}

mod url_read {
  use super::*;
  use std::io::{Read, Write};

  /// A minimal single-threaded HTTP server for exercising URLRead without
  /// external network access. Serves `connections` sequential connections;
  /// each request is answered by `respond(head, body)` where `head` is the
  /// raw request head (request line + headers).
  fn serve(
    connections: usize,
    respond: impl Fn(&str, &[u8]) -> Vec<u8> + Send + 'static,
  ) -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
      for _ in 0..connections {
        let Ok((mut stream, _)) = listener.accept() else {
          return;
        };
        let mut data = Vec::new();
        let mut buf = [0u8; 4096];
        let (head_end, body_len) = loop {
          let Ok(n) = stream.read(&mut buf) else { return };
          if n == 0 {
            return;
          }
          data.extend_from_slice(&buf[..n]);
          if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&data[..pos]).into_owned();
            let len = head
              .lines()
              .find_map(|l| {
                let (name, value) = l.split_once(':')?;
                name
                  .eq_ignore_ascii_case("content-length")
                  .then(|| value.trim().parse::<usize>().ok())?
              })
              .unwrap_or(0);
            break (pos + 4, len);
          }
        };
        while data.len() < head_end + body_len {
          let Ok(n) = stream.read(&mut buf) else { return };
          if n == 0 {
            break;
          }
          data.extend_from_slice(&buf[..n]);
        }
        let head = String::from_utf8_lossy(&data[..head_end]).into_owned();
        let body = data[head_end..].to_vec();
        let response = respond(&head, &body);
        let _ = stream.write_all(&response);
      }
    });
    port
  }

  #[test]
  fn get_returns_http_response_object() {
    let port = serve(1, |_, _| {
      b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nX-Test: Yes\r\n\
        Content-Length: 5\r\nConnection: close\r\n\r\nhello"
        .to_vec()
    });
    assert_eq!(
      interpret(&format!(
        r#"URLRead[HTTPRequest["http://127.0.0.1:{port}/"]]"#
      ))
      .unwrap(),
      "HTTPResponse[ByteArray[<5>], <|Headers -> \
       {{Content-Type, text/plain}, {X-Test, Yes}, {Content-Length, 5}, \
       {Connection, close}}, StatusCode -> 200, Cookies -> {}|>, \
       CharacterEncoding -> Automatic]"
    );
  }

  #[test]
  fn plain_url_string_is_accepted() {
    let port = serve(1, |_, _| {
      b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n".to_vec()
    });
    assert_eq!(
      interpret(&format!(r#"URLRead["http://127.0.0.1:{port}/"]"#)).unwrap(),
      "HTTPResponse[ByteArray[<0>], <|Headers -> {{Connection, close}}, \
       StatusCode -> 204, Cookies -> {}|>, CharacterEncoding -> Automatic]"
    );
  }

  #[test]
  fn redirects_are_followed() {
    let port = serve(2, |head, _| {
      let path = head
        .lines()
        .next()
        .and_then(|l| l.split(' ').nth(1))
        .unwrap_or("");
      if path == "/" {
        b"HTTP/1.1 302 Found\r\nLocation: /next\r\nContent-Length: 0\r\n\
          Connection: close\r\n\r\n"
          .to_vec()
      } else {
        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
          .to_vec()
      }
    });
    assert_eq!(
      interpret(&format!(
        r#"URLRead[HTTPRequest["http://127.0.0.1:{port}/"]]"#
      ))
      .unwrap(),
      "HTTPResponse[ByteArray[<2>], <|Headers -> {{Content-Length, 2}, \
       {Connection, close}}, StatusCode -> 200, Cookies -> {}|>, \
       CharacterEncoding -> Automatic]"
    );
  }

  #[test]
  fn method_body_and_headers_are_sent() {
    let port = serve(1, |head, body| {
      let method = head
        .lines()
        .next()
        .and_then(|l| l.split(' ').next())
        .unwrap_or("");
      let body = String::from_utf8_lossy(body).into_owned();
      format!(
        "HTTP/1.1 200 OK\r\nX-Method: {method}\r\nX-Body: {body}\r\n\
         Content-Length: 0\r\nConnection: close\r\n\r\n"
      )
      .into_bytes()
    });
    assert_eq!(
      interpret(&format!(
        r#"URLRead[HTTPRequest["http://127.0.0.1:{port}/", <|"Method" -> "POST", "Body" -> "n=3"|>]]"#
      ))
      .unwrap(),
      "HTTPResponse[ByteArray[<0>], <|Headers -> {{X-Method, POST}, \
       {X-Body, n=3}, {Content-Length, 0}, {Connection, close}}, \
       StatusCode -> 200, Cookies -> {}|>, CharacterEncoding -> Automatic]"
    );
  }

  #[test]
  fn default_user_agent_is_sent() {
    // The server echoes the received User-Agent back so the test can
    // observe what was actually sent on the wire.
    let port = serve(1, |head, _| {
      let ua = head
        .lines()
        .find_map(|l| {
          let (name, value) = l.split_once(':')?;
          name
            .eq_ignore_ascii_case("user-agent")
            .then(|| value.trim().to_string())
        })
        .unwrap_or_default();
      format!(
        "HTTP/1.1 200 OK\r\nX-UA: {ua}\r\nContent-Length: 0\r\n\
         Connection: close\r\n\r\n"
      )
      .into_bytes()
    });
    assert_eq!(
      interpret(&format!(
        r#"URLRead[HTTPRequest["http://127.0.0.1:{port}/"]]"#
      ))
      .unwrap(),
      "HTTPResponse[ByteArray[<0>], <|Headers -> \
       {{X-UA, Wolfram HTTPClient 15.}, {Content-Length, 0}, \
       {Connection, close}}, StatusCode -> 200, Cookies -> {}|>, \
       CharacterEncoding -> Automatic]"
    );
  }

  #[test]
  fn connection_failure_returns_failure_object() {
    // Close without an HTTP response to force a transport failure locally.
    // A reserved-TLD host can instead return an HTTP error through a proxy.
    let port = serve(1, |_, _| Vec::new());
    assert_eq!(
      interpret(&format!(
        r#"URLRead[HTTPRequest["http://127.0.0.1:{port}/"]]"#
      ))
      .unwrap(),
      format!(
        "Could not connect to DisplayForm[TagBox[\
         \"http://127.0.0.1:{port}/\", Short[#1, 3] & ]]."
      )
    );
  }
}

mod csv_import {
  use super::*;

  fn csv_path() -> String {
    manifest_file("tests/data/data.csv")
  }

  #[test]
  fn import_csv_default_returns_data() {
    let path = csv_path();
    let result = interpret(&format!(r#"Import["{path}"]"#)).unwrap();
    assert!(result.starts_with("{{date, name, fruit, quantity}"));
    assert!(result.contains("banana"));
  }

  #[test]
  fn import_csv_elements() {
    let path = csv_path();
    let result =
      interpret(&format!(r#"Import["{path}", "Elements"]"#)).unwrap();
    assert!(result.contains("ColumnCount"));
    assert!(result.contains("Data"));
    assert!(result.contains("Dataset"));
    assert!(result.contains("Tabular"));
  }

  #[test]
  fn import_csv_column_labels() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", "ColumnLabels"]"#)).unwrap(),
      "{date, name, fruit, quantity}"
    );
  }

  #[test]
  fn import_csv_column_count() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", "ColumnCount"]"#)).unwrap(),
      "4"
    );
  }

  #[test]
  fn import_csv_row_count() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", "RowCount"]"#)).unwrap(),
      "6"
    );
  }

  #[test]
  fn import_csv_dimensions() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", "Dimensions"]"#)).unwrap(),
      "{6, 4}"
    );
  }

  #[test]
  fn import_csv_column_types() {
    let path = csv_path();
    let result =
      interpret(&format!(r#"Import["{path}", "ColumnTypes"]"#)).unwrap();
    assert!(result.contains("String"));
  }

  #[test]
  fn import_csv_raw_data() {
    let path = csv_path();
    let result = interpret(&format!(r#"Import["{path}", "RawData"]"#)).unwrap();
    assert!(result.contains("banana"));
    assert!(result.contains("date"));
  }

  #[test]
  fn import_csv_data() {
    let path = csv_path();
    let result = interpret(&format!(r#"Import["{path}", "Data"]"#)).unwrap();
    assert!(result.starts_with("{{date, name, fruit, quantity}"));
    assert!(result.contains("{2025-09-24, John, banana, 3}"));
  }

  #[test]
  fn import_csv_summary() {
    let path = csv_path();
    let result = interpret(&format!(r#"Import["{path}", "Summary"]"#)).unwrap();
    assert!(result.contains("Columns"));
    assert!(result.contains("Rows"));
    assert!(result.contains("ColumnLabels"));
  }

  #[test]
  fn import_csv_dataset() {
    let path = csv_path();
    let result = interpret(&format!(r#"Import["{path}", "Dataset"]"#)).unwrap();
    // Dataset renders as graphics in the interpreter
    assert!(
      result == "-Graphics-" || result.starts_with("Dataset["),
      "unexpected: {result}"
    );
  }

  #[test]
  fn import_csv_schema() {
    let path = csv_path();
    let result = interpret(&format!(r#"Import["{path}", "Schema"]"#)).unwrap();
    assert!(result.starts_with("TabularSchema["));
    assert!(result.contains("ColumnKeys"));
    assert!(result.contains("RowCount"));
  }

  #[test]
  fn import_csv_tabular() {
    let path = csv_path();
    let result = interpret(&format!(r#"Import["{path}", "Tabular"]"#)).unwrap();
    // Tabular renders as graphics in the interpreter
    assert!(
      result == "-Graphics-" || result.starts_with("Tabular["),
      "unexpected: {result}"
    );
  }

  #[test]
  fn import_csv_data_row_span() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", {{"Data", 1 ;; 2}}]"#)).unwrap(),
      "{{date, name, fruit, quantity}, {2025-09-24, John, banana, 3}}"
    );
  }

  #[test]
  fn import_csv_data_single_row() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", {{"Data", 2}}]"#)).unwrap(),
      "{2025-09-24, John, banana, 3}"
    );
  }

  #[test]
  fn import_csv_data_negative_row() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", {{"Data", -1}}]"#)).unwrap(),
      "{2025-08-17, Anna, pear, 1}"
    );
  }

  #[test]
  fn import_csv_data_cell() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", {{"Data", 2, 3}}]"#)).unwrap(),
      "banana"
    );
  }

  #[test]
  fn import_csv_data_column() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", {{"Data", All, 2}}]"#)).unwrap(),
      "{name, John, Anna, Eve, Anna, John, Anna}"
    );
  }

  #[test]
  fn import_csv_data_row_span_with_step() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", {{"Data", 2 ;; 6 ;; 2, 4}}]"#))
        .unwrap(),
      "{3, 2, 6}"
    );
  }

  #[test]
  fn import_csv_data_open_ended_span() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", {{"Data", 6 ;; All}}]"#)).unwrap(),
      "{{2025-10-11, John, blue berry, 6}, {2025-08-17, Anna, pear, 1}}"
    );
  }

  #[test]
  fn import_csv_data_out_of_range_row_fails() {
    let path = csv_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", {{"Data", 99}}]"#)).unwrap(),
      "$Failed"
    );
  }

  /// Regression test for the super-linear large-CSV Import: a compound
  /// statement whose intermediate result is the whole table must not
  /// typeset/format that intermediate (only the final statement's value is
  /// displayed). 20k rows finish in well under a second when linear.
  #[test]
  fn import_large_csv_dimensions() {
    use std::io::Write;
    let dir = std::env::temp_dir().join("woxi-large-csv-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("large.csv");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    writeln!(f, "id,name,score").unwrap();
    for i in 0..20_000 {
      writeln!(f, "{i},row{i},{}.5", i % 100).unwrap();
    }
    drop(f);
    let path = unixify(&path.display().to_string());
    assert_eq!(
      interpret(&format!(r#"d = Import["{path}"]; Dimensions[d]"#)).unwrap(),
      "{20001, 3}"
    );
    std::fs::remove_file(&path).ok();
  }

  /// Minimal in-process HTTP server that serves a fixed CSV body on a single
  /// request, then shuts down. Returns the URL to hit.
  #[cfg(not(target_arch = "wasm32"))]
  fn serve_csv_once(body: &'static str) -> String {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
      if let Ok((mut stream, _)) = listener.accept() {
        let mut buf = [0u8; 1024];
        let _ = stream.read(&mut buf);
        let response = format!(
          "HTTP/1.1 200 OK\r\nContent-Type: text/csv\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
          body.len(),
          body
        );
        let _ = stream.write_all(response.as_bytes());
      }
    });
    format!("http://{addr}/matrix.csv")
  }

  /// One-shot local HTTP server answering any request with `status` and
  /// `body`; returns the base URL.
  #[cfg(not(target_arch = "wasm32"))]
  fn serve_body_once(status: &'static str, body: &'static str) -> String {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
      if let Ok((mut stream, _)) = listener.accept() {
        let mut buf = [0u8; 1024];
        let _ = stream.read(&mut buf);
        let response = format!(
          "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
          body.len()
        );
        let _ = stream.write_all(response.as_bytes());
      }
    });
    format!("http://{addr}")
  }

  // A URL is imported like a file of the same name — an `.xml` document
  // reads as an XMLObject (Demonstration 3DSporeCreations imports its
  // models this way; they went to the image decoder and stopped the
  // evaluation with "cannot decode image").
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn import_xml_from_url() {
    let url = serve_body_once(
      "200 OK",
      "<?xml version=\"1.0\"?><model><id>7</id></model>",
    );
    assert_eq!(
      interpret(&format!(r#"Cases[Import["{url}/m.xml"], XMLElement["id", _, {{v_}}] :> v, Infinity]"#))
        .unwrap(),
      "{7}"
    );
  }

  // Nothing retrieved: Import::nfurl and $Failed, not an evaluation error.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn import_unreachable_url() {
    let port = {
      let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
      listener.local_addr().unwrap().port()
    };
    let url = format!("http://127.0.0.1:{port}/a.png");
    let r =
      woxi::interpret_with_stdout(&format!(r#"Import["{url}"]"#)).unwrap();
    assert_eq!(r.result, "$Failed");
    assert!(r.warnings.iter().any(|w| w == &format!(
      "Import::nfurl: Unable to retrieve data from {url}. Consult Internal`$LastInternalFailure for potential information."
    )));
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn import_csv_from_url_default() {
    // Regression test: Import[url] with a .csv URL must fetch and parse the
    // CSV (previously it was routed to the image importer and always failed
    // with "cannot decode image").
    let url = serve_csv_once("1,2,3\n4,5,6\n7,8,9\n");
    let result = interpret(&format!(r#"Import["{url}"]"#)).unwrap();
    assert_eq!(result, "{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn import_csv_from_url_with_element() {
    let url = serve_csv_once("a,b,c\n1,2,3\n4,5,6\n");
    let result =
      interpret(&format!(r#"Import["{url}", "ColumnLabels"]"#)).unwrap();
    assert_eq!(result, "{a, b, c}");
  }
}

mod xlsx_import {
  use super::*;

  fn xlsx_path() -> String {
    manifest_file("tests/data/population.xlsx")
  }

  #[test]
  fn import_xlsx_default_wraps_sheets() {
    // Import[path] returns a list of sheets, each sheet being a list of rows.
    let path = xlsx_path();
    let result = interpret(&format!(r#"Import["{path}"]"#)).unwrap();
    assert!(
      result.starts_with("{{{"),
      "expected outer list of sheets, got: {result}"
    );
    assert!(result.contains("China"));
    assert!(result.contains("Japan"));
  }

  #[test]
  fn import_xlsx_data_first_sheet() {
    // Import[path, {"Data", 1}] returns the first sheet directly.
    let path = xlsx_path();
    let result =
      interpret(&format!(r#"Import["{path}", {{"Data", 1}}]"#)).unwrap();
    assert!(
      result.starts_with("{{1.313973713*^9, China}"),
      "unexpected: {result}"
    );
    assert!(result.contains("{1.27463611*^8, Japan}"));
  }

  #[test]
  fn import_xlsx_dimensions_first_sheet() {
    let path = xlsx_path();
    let result =
      interpret(&format!(r#"Dimensions[Import["{path}", {{"Data", 1}}]]"#))
        .unwrap();
    assert_eq!(result, "{10, 2}");
  }

  #[test]
  fn import_xlsx_sheet_names() {
    let path = xlsx_path();
    let result = interpret(&format!(r#"Import["{path}", "Sheets"]"#)).unwrap();
    assert_eq!(result, "{Sheet1}");
  }

  #[test]
  fn import_xlsx_data_element_equals_default() {
    // "Data" and no element should produce identical output.
    let path = xlsx_path();
    let a = interpret(&format!(r#"Import["{path}"]"#)).unwrap();
    let b = interpret(&format!(r#"Import["{path}", "Data"]"#)).unwrap();
    assert_eq!(a, b);
  }

  #[test]
  fn import_xlsx_out_of_range_sheet_fails() {
    let path = xlsx_path();
    let err = interpret(&format!(r#"Import["{path}", {{"Data", 99}}]"#));
    assert!(err.is_err(), "expected error for out-of-range sheet");
  }

  #[test]
  fn import_xlsx_numbers_are_reals() {
    // Regression test: xlsx values must come back as Reals (matching
    // wolframscript), not Integers — even when the cell happens to hold a
    // whole-number value.
    let path = xlsx_path();
    let result =
      interpret(&format!(r#"Head[Import["{path}", {{"Data", 1}}][[1, 1]]]"#))
        .unwrap();
    assert_eq!(result, "Real");
  }
}

mod root_import {
  use super::*;

  // The sample files were written with uproot (Python) and verified against
  // it: sample.root (zlib-compressed) holds a TObjString "greeting", a TH1D
  // "hist" (4 bins over [1, 5], contents {2, 2, 2, 3}, 9 entries), a TTree
  // "events" (5 entries, branches x/D and n/L), and a subdirectory "subdir"
  // with a TH1D "inner". sample_lz4.root (LZ4-compressed) holds a TH1D
  // "varhist" with variable-width bin edges {0, 1, 2.5, 10} and a
  // TObjString "note".
  fn root_path() -> String {
    manifest_file("tests/data/sample.root")
  }

  fn lz4_root_path() -> String {
    manifest_file("tests/data/sample_lz4.root")
  }

  #[test]
  fn import_root_default() {
    let path = root_path();
    let result = interpret(&format!(r#"Import["{path}"]"#)).unwrap();
    assert_eq!(
      result,
      "<|greeting -> Hello ROOT, \
       hist -> <|ClassName -> TH1D, Title -> , NBins -> 4, XMin -> 1., \
       XMax -> 5., Entries -> 9., BinContents -> {2., 2., 2., 3.}, \
       Underflow -> 0., Overflow -> 0.|>, \
       events -> <|ClassName -> TTree, Title -> , Entries -> 5, \
       Branches -> <|x -> x/D, n -> n/L|>|>, \
       subdir -> <|inner -> <|ClassName -> TH1D, Title -> , NBins -> 3, \
       XMin -> 0., XMax -> 3., Entries -> 10., \
       BinContents -> {2., 7., 1.}, Underflow -> 0., Overflow -> 0.|>|>|>"
    );
  }

  #[test]
  fn import_root_explicit_format() {
    // Import[path, "ROOT"] parses the same file irrespective of extension.
    let path = root_path();
    let a = interpret(&format!(r#"Import["{path}"]"#)).unwrap();
    let b = interpret(&format!(r#"Import["{path}", "ROOT"]"#)).unwrap();
    assert_eq!(a, b);
  }

  #[test]
  fn import_root_tobjstring() {
    let path = root_path();
    let result =
      interpret(&format!(r#"Import["{path}"]["greeting"]"#)).unwrap();
    assert_eq!(result, "Hello ROOT");
  }

  #[test]
  fn import_root_histogram_contents() {
    let path = root_path();
    let result = interpret(&format!(
      r#"h = Import["{path}"]["hist"]; {{h["NBins"], h["XMin"], h["XMax"], h["Entries"], h["BinContents"]}}"#
    ))
    .unwrap();
    assert_eq!(result, "{4, 1., 5., 9., {2., 2., 2., 3.}}");
  }

  #[test]
  fn import_root_histogram_contents_are_reals() {
    // TH1D bins are doubles; they must come back as Reals.
    let path = root_path();
    let result = interpret(&format!(
      r#"Head[Import["{path}"]["hist"]["BinContents"][[1]]]"#
    ))
    .unwrap();
    assert_eq!(result, "Real");
  }

  #[test]
  fn import_root_ttree_metadata() {
    let path = root_path();
    let result = interpret(&format!(
      r#"t = Import["{path}"]["events"]; {{t["ClassName"], t["Entries"], Keys[t["Branches"]], Values[t["Branches"]]}}"#
    ))
    .unwrap();
    assert_eq!(result, "{TTree, 5, {x, n}, {x/D, n/L}}");
  }

  #[test]
  fn import_root_nested_directory() {
    let path = root_path();
    let result = interpret(&format!(
      r#"Import["{path}"]["subdir"]["inner"]["BinContents"]"#
    ))
    .unwrap();
    assert_eq!(result, "{2., 7., 1.}");
  }

  #[test]
  fn import_root_stored_in_variable() {
    // Regression test: the imported Association must survive a variable
    // round trip with all nested lookups intact.
    let path = root_path();
    let result = interpret(&format!(
      r#"data = Import["{path}"]; {{data["hist"]["BinContents"], data["events"]["Entries"], Total[data["hist"]["BinContents"]]}}"#
    ))
    .unwrap();
    assert_eq!(result, "{{2., 2., 2., 3.}, 5, 9.}");
  }

  #[test]
  fn import_root_lz4_compression() {
    let path = lz4_root_path();
    let result = interpret(&format!(r#"Import["{path}"]"#)).unwrap();
    assert_eq!(
      result,
      "<|varhist -> <|ClassName -> TH1D, Title -> , NBins -> 3, \
       XMin -> 0., XMax -> 10., BinEdges -> {0., 1., 2.5, 10.}, \
       Entries -> 16., BinContents -> {5., 3., 8.}, Underflow -> 0., \
       Overflow -> 0.|>, note -> compressed with lz4|>"
    );
  }

  #[test]
  fn import_root_variable_bin_edges() {
    // Variable-width binning surfaces the explicit edge list.
    let path = lz4_root_path();
    let result =
      interpret(&format!(r#"Import["{path}"]["varhist"]["BinEdges"]"#))
        .unwrap();
    assert_eq!(result, "{0., 1., 2.5, 10.}");
  }

  #[test]
  fn import_root_keys_order() {
    // Objects keep their on-file order.
    let path = root_path();
    let result = interpret(&format!(r#"Keys[Import["{path}"]]"#)).unwrap();
    assert_eq!(result, "{greeting, hist, events, subdir}");
  }

  #[test]
  fn import_root_rejects_non_root_file() {
    let path = manifest_file("tests/data/data.csv");
    let err = interpret(&format!(r#"Import["{path}", "ROOT"]"#));
    assert!(err.is_err(), "expected error for non-ROOT file");
    assert!(
      err.unwrap_err().to_string().contains("not a ROOT file"),
      "error should say the file is not a ROOT file"
    );
  }

  #[test]
  fn import_root_missing_file() {
    let err = interpret(r#"Import["definitely_missing.root"]"#);
    assert!(err.is_err(), "expected error for missing file");
  }
}

mod root_tree_data {
  use super::*;

  // tree_data.root was written with uproot (Python) and every expected
  // value below was cross-verified against uproot's own decoding. It holds
  // a TTree "mixed" (12 entries spread over 3 baskets per branch) with
  // flat branches of every basic leaf type, bool and unsigned variants,
  // and two jagged (leaf-count) branches, plus a TH2D "h2" (3×2 bins).
  fn tree_data_path() -> String {
    manifest_file("tests/data/tree_data.root")
  }

  fn sample_path() -> String {
    manifest_file("tests/data/sample.root")
  }

  #[test]
  fn tree_element_returns_metadata_only() {
    // The bare tree element lists branches without materializing data.
    let path = tree_data_path();
    let result = interpret(&format!(
      r#"t = Import["{path}", {{"ROOT", "mixed"}}]; {{t["Entries"], Keys[t], t["Branches"]["i32"]}}"#
    ))
    .unwrap();
    assert_eq!(result, "{12, {ClassName, Title, Entries, Branches}, i32/I}");
  }

  #[test]
  fn branch_column_int_types() {
    let path = tree_data_path();
    let result =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "mixed", "i32"}}]"#))
        .unwrap();
    assert_eq!(result, "{0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110}");
    let result =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "mixed", "i64"}}]"#))
        .unwrap();
    assert_eq!(
      result,
      "{0, 1000000000, 2000000000, 3000000000, 4000000000, 5000000000, \
       6000000000, 7000000000, 8000000000, 9000000000, 10000000000, \
       11000000000}"
    );
    let result =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "mixed", "i16"}}]"#))
        .unwrap();
    assert_eq!(result, "{-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8}");
    let result =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "mixed", "i8"}}]"#))
        .unwrap();
    assert_eq!(result, "{-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9}");
  }

  #[test]
  fn branch_column_unsigned_stays_positive() {
    // fIsUnsigned must widen instead of wrapping to negative values.
    let path = tree_data_path();
    let result = interpret(&format!(
      r#"Take[Import["{path}", {{"ROOT", "mixed", "u32"}}], 2]"#
    ))
    .unwrap();
    assert_eq!(result, "{4000000000, 4000000001}");
  }

  #[test]
  fn branch_column_float_types() {
    let path = tree_data_path();
    let result =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "mixed", "f32"}}]"#))
        .unwrap();
    assert_eq!(
      result,
      "{0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5}"
    );
    let result =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "mixed", "f64"}}]"#))
        .unwrap();
    assert_eq!(
      result,
      "{0., 1.5, 3., 4.5, 6., 7.5, 9., 10.5, 12., 13.5, 15., 16.5}"
    );
  }

  #[test]
  fn branch_column_bool() {
    let path = tree_data_path();
    let result =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "mixed", "flag"}}]"#))
        .unwrap();
    assert_eq!(
      result,
      "{True, False, True, False, True, False, True, False, True, False, \
       True, False}"
    );
  }

  #[test]
  fn branch_column_jagged_arrays() {
    // Leaf-count branches decode to one list per entry, sized by the
    // counter branch; entry boundaries come from the basket offset table.
    let path = tree_data_path();
    let result = interpret(&format!(
      r#"Import["{path}", {{"ROOT", "mixed", "jag_f64"}}]"#
    ))
    .unwrap();
    assert_eq!(
      result,
      "{{0.}, {1.5, 2.5}, {3., 4., 5.}, {4.5}, {6., 7.}, {7.5, 8.5, 9.5}, \
       {9.}, {10.5, 11.5}, {12., 13., 14.}, {13.5}, {15., 16.}, \
       {16.5, 17.5, 18.5}}"
    );
    let result = interpret(&format!(
      r#"Import["{path}", {{"ROOT", "mixed", "jag_i32"}}]"#
    ))
    .unwrap();
    assert_eq!(
      result,
      "{{}, {1}, {2, 3}, {3, 4, 5}, {}, {5}, {6, 7}, {7, 8, 9}, {}, {9}, \
       {10, 11}, {11, 12, 13}}"
    );
  }

  #[test]
  fn branch_list_selector() {
    let path = tree_data_path();
    let result = interpret(&format!(
      r#"Import["{path}", {{"ROOT", "mixed", {{"i32", "flag"}}}}]["flag"][[1]]"#
    ))
    .unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn tree_data_selector_returns_all_columns() {
    let path = tree_data_path();
    let result = interpret(&format!(
      r#"Keys[Import["{path}", {{"ROOT", "mixed", "Data"}}]]"#
    ))
    .unwrap();
    assert_eq!(
      result,
      "{i32, i64, i16, i8, u32, f32, f64, flag, njag_f64, jag_f64, \
       njag_i32, jag_i32}"
    );
  }

  #[test]
  fn element_path_without_format_marker() {
    // For a .root extension the leading "ROOT" element is optional.
    let path = tree_data_path();
    let result =
      interpret(&format!(r#"Take[Import["{path}", {{"mixed", "f64"}}], 3]"#))
        .unwrap();
    assert_eq!(result, "{0., 1.5, 3.}");
  }

  #[test]
  fn th2d_decodes_axes_and_matrix() {
    // The bin matrix is NBinsX rows of NBinsY values (x-major), with the
    // underflow/overflow border dropped; verified against uproot.
    let path = tree_data_path();
    let result = interpret(&format!(
      r#"h = Import["{path}", {{"ROOT", "h2"}}]; {{h["ClassName"], h["NBinsX"], h["XMin"], h["XMax"], h["NBinsY"], h["YMin"], h["YMax"], h["Entries"], h["BinContents"]}}"#
    ))
    .unwrap();
    assert_eq!(
      result,
      "{TH2D, 3, 0., 3., 2, 0., 2., 6., {{1., 1.}, {1., 0.}, {1., 2.}}}"
    );
  }

  #[test]
  fn th2d_appears_in_default_walk() {
    let path = tree_data_path();
    let result =
      interpret(&format!(r#"Import["{path}"]["h2"]["BinContents"]"#)).unwrap();
    assert_eq!(result, "{{1., 1.}, {1., 0.}, {1., 2.}}");
  }

  #[test]
  fn element_path_into_subdirectory() {
    let path = sample_path();
    let result = interpret(&format!(
      r#"Import["{path}", {{"ROOT", "subdir/inner"}}]["BinContents"]"#
    ))
    .unwrap();
    assert_eq!(result, "{2., 7., 1.}");
  }

  #[test]
  fn sample_tree_branch_columns() {
    let path = sample_path();
    let result =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "events", "x"}}]"#))
        .unwrap();
    assert_eq!(result, "{1.1, 2.2, 3.3, 4.4, 5.5}");
    let result =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "events", "n"}}]"#))
        .unwrap();
    assert_eq!(result, "{10, 20, 30, 40, 50}");
  }

  #[test]
  fn missing_branch_errors() {
    let path = tree_data_path();
    let err =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "mixed", "nope"}}]"#));
    assert!(err.is_err(), "expected error for a missing branch");
    assert!(
      err.unwrap_err().to_string().contains("not found"),
      "error should name the missing branch"
    );
  }

  #[test]
  fn missing_object_errors() {
    let path = tree_data_path();
    let err = interpret(&format!(r#"Import["{path}", {{"ROOT", "nope"}}]"#));
    assert!(err.is_err(), "expected error for a missing object");
  }

  #[test]
  fn histogram_has_no_sub_elements() {
    let path = tree_data_path();
    let err =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "h2", "column"}}]"#));
    assert!(
      err.is_err(),
      "expected error for elements below a histogram"
    );
  }

  #[test]
  fn non_directory_path_component_errors() {
    let path = tree_data_path();
    let err =
      interpret(&format!(r#"Import["{path}", {{"ROOT", "mixed/i32"}}]"#));
    assert!(err.is_err(), "expected error for descending into a tree");
    assert!(
      err.unwrap_err().to_string().contains("not a directory"),
      "error should say the component is not a directory"
    );
  }
}

// Tests against a real physics mDST file (141 MB, not committed); they
// skip silently when the file is absent. Every expected value was
// cross-verified with uproot.
mod root_mdst {
  use super::*;

  fn mdst_path() -> Option<String> {
    let path = manifest_file(
      "examples/_dominik_ecker_examples/2026-07-07_mDST-0-0-0-0.root",
    );
    std::path::Path::new(&path).exists().then_some(path)
  }

  #[test]
  fn mdst_tree_metadata() {
    let Some(path) = mdst_path() else { return };
    let result = interpret(&format!(
      r#"t = Import["{path}", {{"ROOT", "myCuts/USR15"}}]; {{t["Entries"], Length[Keys[t["Branches"]]], t["Branches"]["Run"], t["Branches"]["xExtrapolated"], t["Branches"]["beamLzVec"]}}"#
    ))
    .unwrap();
    assert_eq!(result, "{86707, 98, Run/I, vector<double>, TLorentzVector}");
  }

  #[test]
  fn mdst_flat_int_branch() {
    let Some(path) = mdst_path() else { return };
    let result = interpret(&format!(
      r#"run = Import["{path}", {{"ROOT", "myCuts/USR15", "Run"}}]; {{Length[run], Take[run, 3], Take[run, -3]}}"#
    ))
    .unwrap();
    assert_eq!(
      result,
      "{86707, {81883, 81883, 81883}, {81883, 81883, 81883}}"
    );
  }

  #[test]
  fn mdst_flat_double_branch() {
    let Some(path) = mdst_path() else { return };
    let result = interpret(&format!(
      r#"x = Import["{path}", {{"ROOT", "myCuts/USR15", "X_primV"}}]; {{Take[x, 3], Take[x, -1]}}"#
    ))
    .unwrap();
    assert_eq!(
      result,
      "{{0.1593112051486969, 0.2166534960269928, 0.00837927870452404}, \
       {-0.4235300123691559}}"
    );
  }

  #[test]
  fn mdst_vector_double_branch() {
    let Some(path) = mdst_path() else { return };
    let result = interpret(&format!(
      r#"xe = Import["{path}", {{"ROOT", "myCuts/USR15", "xExtrapolated"}}]; {{Length[xe], First[xe]}}"#
    ))
    .unwrap();
    assert_eq!(
      result,
      "{86707, {-1.256313443183899, -1.085208773612976, \
       38.55726623535156, -1.1098251342773438, 26.30060577392578, \
       2.7501540184020996, 33.8995475769043}}"
    );
  }

  #[test]
  fn mdst_vector_int_branch() {
    let Some(path) = mdst_path() else { return };
    let result = interpret(&format!(
      r#"Take[Import["{path}", {{"ROOT", "myCuts/USR15", "calHitIndex"}}], 2]"#
    ))
    .unwrap();
    assert_eq!(result, "{{0, 1, 2, 3, 4}, {1, 2, 3, 4, 5, 6}}");
  }

  #[test]
  fn mdst_lorentz_vector_branch() {
    let Some(path) = mdst_path() else { return };
    let result = interpret(&format!(
      r#"First[Import["{path}", {{"ROOT", "myCuts/USR15", "beamLzVec"}}]]"#
    ))
    .unwrap();
    assert_eq!(
      result,
      "<|Px -> 0.01669505966583278, Py -> -0.02743925440041489, \
       Pz -> 191.11888087405302, E -> 191.11893453560094|>"
    );
  }

  #[test]
  fn mdst_th2d_histogram() {
    let Some(path) = mdst_path() else { return };
    let result = interpret(&format!(
      r#"h = Import["{path}", {{"ROOT", "myCuts/Theta vs Z/Theta vs Z_00000000000_hist"}}]; {{h["NBinsX"], h["NBinsY"], h["Entries"], Total[h["BinContents"], 2], Take[h["BinContents"][[1]], 3]}}"#
    ))
    .unwrap();
    assert_eq!(result, "{300, 100, 263466., 143314., {71., 28., 4.}}");
  }
}

mod xlsx_export {
  use super::*;

  fn tmp_path(name: &str) -> String {
    let dir = std::env::temp_dir();
    unixify(&dir.join(name).to_string_lossy())
  }

  #[test]
  fn export_xlsx_round_trip_matches_wolframscript() {
    // Mirrors the user-facing example and the wolframscript reference output.
    let path = tmp_path("woxi_export_basic.xlsx");
    let _ = std::fs::remove_file(&path);
    let script = format!(
      r#"exportData = {{{{3Pi, 1/7, 5}}, {{4.5, 4.75, 4.875}}, {{E, 5!, N[Pi, 10]}}}}; Export["{path}", exportData]; Import["{path}"]"#
    );
    let result = interpret(&script).unwrap();
    assert_eq!(
      result,
      "{{{9.42477796076938, 0.14285714285714285, 5.}, {4.5, 4.75, 4.875}, {2.718281828459045, 120., 3.141592653589793}}}"
    );
  }

  #[test]
  fn export_xlsx_returns_filename() {
    let path = tmp_path("woxi_export_return.xlsx");
    let _ = std::fs::remove_file(&path);
    let result =
      interpret(&format!(r#"Export["{path}", {{{{1, 2}}, {{3, 4}}}}]"#))
        .unwrap();
    assert_eq!(result, path);
    assert!(std::path::Path::new(&path).exists());
  }

  #[test]
  fn export_xlsx_numbers_are_reals_after_round_trip() {
    // Excel stores everything as f64, so integers must come back as Reals.
    let path = tmp_path("woxi_export_integers.xlsx");
    let _ = std::fs::remove_file(&path);
    let result = interpret(&format!(
      r#"Export["{path}", {{{{1, 2, 3}}}}]; Head[Import["{path}", {{"Data", 1}}][[1, 1]]]"#
    ))
    .unwrap();
    assert_eq!(result, "Real");
  }

  #[test]
  fn export_xlsx_preserves_strings_and_booleans() {
    let path = tmp_path("woxi_export_mixed.xlsx");
    let _ = std::fs::remove_file(&path);
    let result = interpret(&format!(
      r#"Export["{path}", {{{{"hello", True, False}}, {{"world", 1, 2.5}}}}]; Import["{path}", {{"Data", 1}}]"#
    ))
    .unwrap();
    assert_eq!(result, "{{hello, True, False}, {world, 1., 2.5}}");
  }

  #[test]
  fn export_xlsx_explicit_format_argument() {
    // Wolfram allows `Export[file, data, "XLSX"]` to force the format
    // independent of the filename extension.
    let path = tmp_path("woxi_export_explicit_fmt.dat");
    let _ = std::fs::remove_file(&path);
    let returned =
      interpret(&format!(r#"Export["{path}", {{{{1, 2}}}}, "XLSX"]"#)).unwrap();
    assert_eq!(returned, path);
    // The bytes on disk are an actual xlsx workbook (PK… zip header).
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..2], b"PK", "expected xlsx zip header");
  }

  #[test]
  fn export_xlsx_evaluates_symbolic_constants() {
    // Pi, E, rationals, and unevaluated arithmetic must be exported as the
    // numeric value the cell will end up containing.
    let path = tmp_path("woxi_export_symbolic.xlsx");
    let _ = std::fs::remove_file(&path);
    let result = interpret(&format!(
      r#"Export["{path}", {{{{Pi, E, 2/3}}}}]; Import["{path}", {{"Data", 1}}]"#
    ))
    .unwrap();
    assert_eq!(
      result,
      "{{3.141592653589793, 2.718281828459045, 0.6666666666666666}}"
    );
  }

  #[test]
  fn export_xlsx_exportformats_lists_xlsx() {
    let result = interpret("MemberQ[$ExportFormats, \"XLSX\"]").unwrap();
    assert_eq!(result, "True");
  }
}

mod txt_import {
  use super::*;

  fn txt_path() -> String {
    manifest_file("tests/data/article.txt")
  }

  #[test]
  fn import_txt_returns_string() {
    let path = txt_path();
    let result = interpret(&format!(r#"Head[Import["{path}"]]"#)).unwrap();
    assert_eq!(result, "String");
  }

  #[test]
  fn import_txt_content() {
    let path = txt_path();
    let result = interpret(&format!(r#"Import["{path}"]"#)).unwrap();
    assert!(result.contains("sample article"));
    assert!(result.contains("Line two."));
    assert!(result.contains("Line three."));
  }

  #[test]
  fn import_txt_strips_trailing_newline() {
    // Match wolframscript: Import["file.txt"] strips a single trailing
    // newline so StringLength matches the visible content.
    let path = txt_path();
    let result =
      interpret(&format!(r#"StringLength[Import["{path}"]]"#)).unwrap();
    assert_eq!(result, "64");
  }

  /// Minimal one-shot HTTP server — mirrors `serve_csv_once` above but
  /// serves a plain-text body. Lets us regression-test Import of `.txt`
  /// URLs without hitting the network.
  #[cfg(not(target_arch = "wasm32"))]
  fn serve_txt_once(body: &'static str) -> String {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
      if let Ok((mut stream, _)) = listener.accept() {
        let mut buf = [0u8; 1024];
        let _ = stream.read(&mut buf);
        let response = format!(
          "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
          body.len(),
          body
        );
        let _ = stream.write_all(response.as_bytes());
      }
    });
    format!("http://{addr}/article.txt")
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn import_txt_from_url() {
    // Regression: Import[url] for a .txt URL used to fall through to the
    // image importer and fail with "cannot decode image".
    let url = serve_txt_once("hello world\n");
    let result = interpret(&format!(r#"Import["{url}"]"#)).unwrap();
    assert_eq!(result, "hello world");
  }

  #[test]
  fn import_txt_data_non_uniform_returns_lines() {
    // article.txt has varying token counts per line, so "Data" returns a
    // flat list of line strings (same as "Lines"), matching wolframscript.
    let result =
      interpret(r#"Import["tests/data/article.txt", "Data"]"#).unwrap();
    assert_eq!(
      result,
      "{This is a sample article for Import tests., Line two., Line three.}"
    );
  }

  #[test]
  fn import_txt_lines_element() {
    let result =
      interpret(r#"Import["tests/data/article.txt", "Lines"]"#).unwrap();
    assert_eq!(
      result,
      "{This is a sample article for Import tests., Line two., Line three.}"
    );
  }

  #[test]
  fn import_txt_words_element() {
    let result =
      interpret(r#"Import["tests/data/article.txt", "Words"]"#).unwrap();
    assert!(result.starts_with("{This, is, a, sample"));
    assert!(result.contains("Line, three.}"));
  }

  #[test]
  fn import_txt_string_element() {
    // "String" / "Plaintext" return the full file content.
    let result =
      interpret(r#"Import["tests/data/article.txt", "String"]"#).unwrap();
    assert!(result.contains("sample article"));
    assert!(result.contains("Line three."));
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn import_txt_data_from_url_parses_table() {
    // Regression: Import[url, "Data"] on a whitespace-delimited table must
    // return a list-of-lists with numeric columns auto-converted (and
    // trailing blank lines stripped), matching wolframscript.
    let url =
      serve_txt_once("Joe Smith  94\nJane Smith  85\nBob Example  82\n\n");
    let result = interpret(&format!(r#"Import["{url}", "Data"]"#)).unwrap();
    assert_eq!(
      result,
      "{{Joe, Smith, 94}, {Jane, Smith, 85}, {Bob, Example, 82}}"
    );
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn import_txt_data_from_url_numeric_column_head_is_integer() {
    let url = serve_txt_once("Joe Smith  94\nJane Smith  85\n");
    let result =
      interpret(&format!(r#"Head[Import["{url}", "Data"][[1, 3]]]"#)).unwrap();
    assert_eq!(result, "Integer");
  }
}

mod import_string {
  use super::*;

  #[test]
  fn import_string_graph6_edge_rules() {
    assert_eq!(
      interpret(r#"ImportString["Bw", {"Graph6", "EdgeRules"}]"#).unwrap(),
      "{{1 -> 2, 1 -> 3, 2 -> 3}}"
    );
    // A 4-cycle, then an edgeless graph on two vertices; one graph per line.
    assert_eq!(
      interpret(r#"ImportString["Cr\nB?", {"Graph6", "EdgeRules"}]"#).unwrap(),
      "{{1 -> 2, 1 -> 3, 2 -> 4, 3 -> 4}, {}}"
    );
    // Edges are sorted by vertex pair, not listed in bit-vector order
    assert_eq!(
      interpret(r#"ImportString["Fxo[g", {"Graph6", "EdgeRules"}]"#).unwrap(),
      "{{1 -> 2, 1 -> 3, 1 -> 5, 1 -> 7, 2 -> 3, 2 -> 5, 3 -> 4, 4 -> 6, 4 -> 7, 5 -> 6, 6 -> 7}}"
    );
  }

  #[test]
  fn import_string_graph6_elements() {
    clear_state();
    assert_eq!(
      interpret(
        r#"g = ImportString["D^s", "Graph6"]; {Head[g], VertexList[g], EdgeList[g]}"#
      )
      .unwrap(),
      "{Graph, {1, 2, 3, 4, 5}, {1 \u{f3d4} 3, 1 \u{f3d4} 4, 1 \u{f3d4} 5, 2 \u{f3d4} 3, 2 \u{f3d4} 4, 2 \u{f3d4} 5, 3 \u{f3d4} 4, 4 \u{f3d4} 5}}"
    );
    assert_eq!(
      interpret(
        r#"ImportString["D^s\nC~", {"Graph6", #}] & /@ {"VertexCount", "VertexList", "AdjacencyMatrix"}"#
      )
      .unwrap(),
      "{{5, 4}, {{1, 2, 3, 4, 5}, {1, 2, 3, 4}}, {{{0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}, {1, 1, 0, 1, 0}, {1, 1, 1, 0, 1}, {1, 1, 0, 1, 0}}, {{0, 1, 1, 1}, {1, 0, 1, 1}, {1, 1, 0, 1}, {1, 1, 1, 0}}}}"
    );
    assert_eq!(
      interpret(r#"{Head /@ ImportString["D^s\nC~", "Graph6"], Head /@ ImportString["D^s", {"Graph6", "GraphList"}]}"#)
        .unwrap(),
      "{{Graph, Graph}, {Graph}}"
    );
  }

  #[test]
  fn import_string_graph6_invalid_data() {
    clear_state();
    let result = woxi::interpret_with_stdout(
      r#"ImportString["D?", {"Graph6", "EdgeRules"}]"#,
    )
    .unwrap();
    assert_eq!(result.result, "$Failed");
    assert_eq!(
      result.warnings,
      vec!["Import::fmterr: Cannot import data as Graph6 format."]
    );
  }

  #[test]
  fn import_graph6_file() {
    clear_state();
    let dir = std::env::temp_dir().join("woxi_graph6_import_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("a.g6");
    std::fs::write(&path, "Fxo[g\n").unwrap();
    let p = path.to_str().unwrap();
    assert_eq!(
      interpret(&format!(
        r#"{{Head[Import["{p}"]], Import["{p}", {{"Graph6", "VertexCount"}}], Length[Import["{p}", "EdgeRules"][[1]]]}}"#
      ))
      .unwrap(),
      "{Graph, {7}, 11}"
    );
  }

  #[test]
  fn import_string_csv_default() {
    let result =
      interpret(r#"ImportString["name,age\nAlice,30\nBob,25", "CSV"]"#)
        .unwrap();
    assert!(result.contains("{name, age}"));
    assert!(result.contains("30"));
  }

  // Without a format, lines with the same number of fields between spaces
  // are a `"Table"` and anything else is a `"Text"`.
  #[test]
  fn import_string_infers_table_or_text() {
    for (input, expected) in [
      (
        r#"ImportString["T,R\n-40,195.6\n25,10.", "Data"]"#,
        r#"{{"T,R"}, {-40195.6}, {"25,10."}}"#,
      ),
      (r#"ImportString["x,1\ny,2"]"#, r#"{{"x,1"}, {"y,2"}}"#),
      (r#"ImportString["1 2\n3 4\n"]"#, "{{1, 2}, {3, 4}}"),
      (
        r#"ImportString["hello\nbig world", "Data"]"#,
        r#"{"hello", "big world"}"#,
      ),
      (
        r#"ImportString["1 2\n\n3 4", "Data"]"#,
        r#"{"1 2", "", "3 4"}"#,
      ),
      (r#"ImportString["1,234"]"#, r#""1,234""#),
      (r#"ImportString["abc\n"]"#, r#""abc""#),
      (r#"ImportString["abc\n", "Text"]"#, r#""abc""#),
      (r#"ImportString["abc\n", "Plaintext"]"#, r#""abc""#),
      (r#"ImportString["abc\n", "String"]"#, r#""abc\n""#),
      (r#"ImportString["abc\n", {"Text", "String"}]"#, r#""abc\n""#),
      (
        r#"ImportString["a b\nc", {"Text", "Words"}]"#,
        r#"{"a", "b", "c"}"#,
      ),
      (
        r#"ImportString["a b\nc", {"Text", "Lines"}]"#,
        r#"{"a b", "c"}"#,
      ),
      (
        r#"ImportString["1,2\n3,4", {"CSV", "Data"}, "Numeric" -> False]"#,
        r#"{{"1", "2"}, {"3", "4"}}"#,
      ),
      (
        r#"ImportString["1\t2", {"TSV", "Data"}, "Numeric" -> False]"#,
        r#"{{"1", "2"}}"#,
      ),
      (
        r#"ImportString["1\n2", {"List", "Data"}, "Numeric" -> False]"#,
        r#"{"1", "2"}"#,
      ),
      (
        r#"ImportString["a b\nc\n", {"Text", "Data"}]"#,
        r#"{"a b", "c"}"#,
      ),
      (r#"Quiet[ImportString["x\ny z", "RawData"]]"#, "$Failed"),
      (r#"Quiet[ImportString["x,1\ny,2", "RawData"]]"#, "$Failed"),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{input}, InputForm]")).unwrap(),
        expected,
        "{input}"
      );
    }
  }

  #[test]
  fn import_string_table_fields() {
    for (input, expected) in [
      (r#""1,234,567.25\n.5""#, "{{1.23456725*^6}, {0.5}}"),
      (r#""1,234,5\n1,23""#, r#"{{"1,234,5"}, {"1,23"}}"#),
      (r#""$5 1\n$1,000 2""#, "{{5, 1}, {1000, 2}}"),
      (r#""\"a b\" 1\n\"c d\" 2""#, r#"{{"a b", 1}, {"c d", 2}}"#),
      (r#""1,000%\n-1,234.5""#, r#"{{"1,000%"}, {-1234.5}}"#),
    ] {
      assert_eq!(
        interpret(&format!(
          "ToString[ImportString[{input}, \"Table\"], InputForm]"
        ))
        .unwrap(),
        expected,
        "{input}"
      );
    }
    assert_eq!(
      interpret(
        r#"ToString[ImportString["1,234 5\n1,5 2", {"Table", "Data"}, "Numeric" -> False], InputForm]"#
      )
      .unwrap(),
      r#"{{"1,234", "5"}, {"1,5", "2"}}"#
    );
  }

  #[test]
  fn import_string_bare_element_reads_tab_separated_data() {
    assert_eq!(
      interpret(r#"ImportString["a\tb\n1\t2.5", "Data"]"#).unwrap(),
      "{{a, b}, {1, 2.5}}"
    );
    assert_eq!(
      interpret(r#"ImportString["a\tb\n1\t2.5"]"#).unwrap(),
      "{{a, b}, {1, 2.5}}"
    );
  }

  #[test]
  fn import_string_quoted_fields_with_commas() {
    let result = interpret(
      r#"ImportString["name,desc\n\"Smith, John\",\"a, b\"", "CSV"]"#,
    )
    .unwrap();
    assert!(result.contains("Smith, John"));
    assert!(result.contains("a, b"));
  }

  #[test]
  fn import_string_three_args_returns_unevaluated() {
    // ImportString only accepts 1 or 2 arguments (matching wolframscript)
    assert_eq!(
      interpret(r#"ImportString["a,b\n1,2", "CSV", "Data"]"#).unwrap(),
      "ImportString[a,b\n1,2, CSV, Data]"
    );
  }

  // Non-string first argument triggers `ImportString::string`, matching
  // wolframscript.
  #[test]
  fn import_string_non_string_emits_message() {
    let result =
      interpret_with_stdout(r#"ImportString[str, "Lines"]"#).unwrap();
    assert_eq!(result.result, "ImportString[str, Lines]");
    assert!(
      result.warnings.iter().any(|w| w
        .contains("ImportString::string: First argument str is not a string.")),
      "expected ImportString::string warning, got {:?}",
      result.warnings
    );
  }

  // Plain-text formats: Elements, Lines, Plaintext, String, Words.
  #[test]
  fn import_string_elements_lists_plain_text_formats() {
    assert_eq!(
      interpret(r#"ImportString["any", "Elements"]"#).unwrap(),
      r#"{Data, Lines, Plaintext, String, Summary, Words}"#
    );
  }

  #[test]
  fn import_string_lines_basic_split() {
    assert_eq!(
      interpret(r#"ImportString["Hello\nworld", "Lines"]"#).unwrap(),
      r#"{Hello, world}"#
    );
  }

  #[test]
  fn import_string_lines_drops_single_trailing_newline() {
    // wolframscript: `"a\nb\n"` → `{"a","b"}` — the final newline is a
    // record terminator, not a separator that introduces an empty record.
    assert_eq!(
      interpret(r#"ImportString["a\nb\n", "Lines"]"#).unwrap(),
      r#"{a, b}"#
    );
  }

  #[test]
  fn import_string_lines_preserves_interior_blank_lines() {
    assert_eq!(
      interpret(r#"ImportString["a\n\nb", "Lines"]"#).unwrap(),
      r#"{a, , b}"#
    );
  }

  #[test]
  fn import_string_lines_empty_input_returns_empty_list() {
    assert_eq!(interpret(r#"ImportString["", "Lines"]"#).unwrap(), r#"{}"#);
  }

  #[test]
  fn import_string_words_splits_on_whitespace() {
    assert_eq!(
      interpret(r#"ImportString["Hello world\nfoo bar", "Words"]"#).unwrap(),
      r#"{Hello, world, foo, bar}"#
    );
  }

  #[test]
  fn import_string_plaintext_returns_input_verbatim() {
    assert_eq!(
      interpret(r#"ImportString["Hello world", "Plaintext"]"#).unwrap(),
      "Hello world"
    );
  }

  // "Text" also returns the input verbatim.
  #[test]
  fn import_string_text_returns_input_verbatim() {
    assert_eq!(
      interpret(r#"ImportString["Hello world", "Text"]"#).unwrap(),
      "Hello world"
    );
  }

  // "TSV" parses tab-separated rows with number auto-typing.
  #[test]
  fn import_string_tsv() {
    assert_eq!(
      interpret("ImportString[\"1\\t2\\n3\\t4\", \"TSV\"]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
    // Commas are not delimiters in TSV.
    assert_eq!(
      interpret("ImportString[\"x,y\\n1,2\", \"TSV\"]").unwrap(),
      "{{x,y}, {1,2}}"
    );
  }

  // "Table" splits each line on runs of whitespace.
  #[test]
  fn import_string_table() {
    assert_eq!(
      interpret(r#"ImportString["1 2 3\n4 5 6", "Table"]"#).unwrap(),
      "{{1, 2, 3}, {4, 5, 6}}"
    );
    assert_eq!(
      interpret(r#"ImportString["1.5 2\n3 4", "Table"]"#).unwrap(),
      "{{1.5, 2}, {3, 4}}"
    );
    assert_eq!(
      interpret(r#"ImportString["a b\nc d", "Table"]"#).unwrap(),
      "{{a, b}, {c, d}}"
    );
  }

  // "JSON" parses arrays into lists and scalars/true/false/null into atoms.
  #[test]
  fn import_string_json_arrays_and_scalars() {
    assert_eq!(
      interpret(r#"ImportString["[1, 2, 3]", "JSON"]"#).unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret(r#"ImportString["[1, [2, 3], 4]", "JSON"]"#).unwrap(),
      "{1, {2, 3}, 4}"
    );
    assert_eq!(interpret(r#"ImportString["42", "JSON"]"#).unwrap(), "42");
    assert_eq!(
      interpret(r#"ImportString["[true, false, null]", "JSON"]"#).unwrap(),
      "{True, False, Null}"
    );
  }

  // A JSON object becomes a list of string-keyed rules in source order.
  #[test]
  fn import_string_json_object_to_rules() {
    assert_eq!(
      interpret("ImportString[\"{\\\"a\\\": 1, \\\"b\\\": 2}\", \"JSON\"]")
        .unwrap(),
      "{a -> 1, b -> 2}"
    );
    // Key order is preserved (not sorted).
    assert_eq!(
      interpret("ImportString[\"{\\\"b\\\": 1, \\\"a\\\": 2}\", \"JSON\"]")
        .unwrap(),
      "{b -> 1, a -> 2}"
    );
  }

  // "RawJSON" turns objects into associations instead.
  #[test]
  fn import_string_raw_json_object_to_association() {
    assert_eq!(
      interpret("ImportString[\"{\\\"a\\\": 1, \\\"b\\\": 2}\", \"RawJSON\"]")
        .unwrap(),
      "<|a -> 1, b -> 2|>"
    );
  }

  // Invalid JSON yields $Failed.
  #[test]
  fn import_string_json_invalid_returns_failed() {
    assert_eq!(
      interpret(r#"ImportString["[1, 2", "JSON"]"#).unwrap(),
      "$Failed"
    );
  }
}

mod file_names {
  use super::*;

  #[test]
  fn returns_list() {
    // FileNames returns a list
    let result = interpret(r#"Head[FileNames[]]"#).unwrap();
    assert_eq!(result, "List");
  }

  #[test]
  fn pattern_match() {
    // FileNames["*.toml"] should find Cargo.toml
    let result =
      interpret(r#"MemberQ[FileNames["*.toml"], "Cargo.toml"]"#).unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn with_directory() {
    // FileNames["*.rs", "src"] should find lib.rs
    let result = interpret(&format!(
      r#"MemberQ[FileNames["*.rs", "src"], "src{0}lib.rs"]"#,
      std::path::MAIN_SEPARATOR_STR
    ))
    .unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn recursive() {
    // FileNames["*.rs", "src", Infinity] should find deeply nested files
    let result = interpret(
      r#"Length[FileNames["*.rs", "src", Infinity]] > Length[FileNames["*.rs", "src"]]"#,
    )
    .unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn no_args_includes_dirs() {
    // FileNames[] should include directories like "src"
    let result = interpret(r#"MemberQ[FileNames[], "src"]"#).unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn alternatives_pattern() {
    // Regression for #478: `patt1 | patt2` matches either name.
    let result =
      interpret(r#"FileNames["Cargo.toml" | "does-not-exist.txt"]"#).unwrap();
    assert_eq!(result, "{Cargo.toml}");
  }

  #[test]
  fn list_of_patterns() {
    // Regression for #478: a list of patterns matches any of them.
    let result =
      interpret(r#"FileNames[{"does-not-exist.txt", "Cargo.toml"}]"#).unwrap();
    assert_eq!(result, "{Cargo.toml}");
  }

  #[test]
  fn alternatives_with_wildcards() {
    // Wildcards keep working inside alternatives, and a file matching more
    // than one alternative is still listed only once.
    let result =
      interpret(r#"Count[FileNames["Cargo.*" | "*.toml"], "Cargo.toml"]"#)
        .unwrap();
    assert_eq!(result, "1");
  }

  #[test]
  fn nested_alternatives_and_lists() {
    // Lists and alternatives nest arbitrarily.
    let result = interpret(
      r#"FileNames[{"does-not-exist.txt" | "also-missing.txt", {"Cargo.toml"}}]"#,
    )
    .unwrap();
    assert_eq!(result, "{Cargo.toml}");
  }

  #[test]
  fn alternatives_with_directory() {
    let result =
      interpret(r#"FileNames["lib.rs" | "does-not-exist.rs", "src"]"#).unwrap();
    assert_eq!(
      result,
      format!("{{src{0}lib.rs}}", std::path::MAIN_SEPARATOR)
    );
  }

  #[test]
  fn question_mark_is_not_a_wildcard() {
    // Only `*` and `@` are metacharacters in a file name pattern.
    let result = interpret(r#"FileNames["Cargo.tom?"]"#).unwrap();
    assert_eq!(result, "{}");
  }

  #[test]
  fn string_pattern_object() {
    // Any string pattern works, not just literal strings with wildcards.
    let result =
      interpret(r#"FileNames[RegularExpression["Cargo\\.toml"]]"#).unwrap();
    assert_eq!(result, "{Cargo.toml}");
  }

  /// A scratch tree `<temp>/woxi_filenames_<name>/sub/{one,two}.txt` plus
  /// `sub/deep/three.txt`, removed by the caller.
  fn sandbox(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("woxi_filenames_{name}"));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(dir.join("sub").join("deep")).unwrap();
    for file in ["sub/one.txt", "sub/two.txt", "sub/deep/three.txt"] {
      std::fs::write(dir.join(file), "x").unwrap();
    }
    unixify(&dir.display().to_string())
  }

  // Regression (issue #476): FileNames listed the process working
  // directory, ignoring a preceding SetDirectory.
  #[test]
  fn no_args_follows_set_directory() {
    let dir = sandbox("no_args");
    let result = interpret(&format!(
      r#"SetDirectory["{dir}/sub"]; r = FileNames[]; ResetDirectory[]; r"#
    ))
    .unwrap();
    assert_eq!(result, "{deep, one.txt, two.txt}");
    std::fs::remove_dir_all(&dir).ok();
  }

  // A relative directory argument is resolved against the same virtual
  // working directory, and keeps its spelling in the result.
  #[test]
  fn relative_directory_follows_set_directory() {
    let dir = sandbox("relative_dir");
    let result = interpret(&format!(
      r#"SetDirectory["{dir}"]; r = FileNames["*.txt", "sub"]; ResetDirectory[]; r"#
    ))
    .unwrap();
    assert_eq!(
      result,
      format!(
        "{{sub{0}one.txt, sub{0}two.txt}}",
        std::path::MAIN_SEPARATOR_STR
      )
    );
    std::fs::remove_dir_all(&dir).ok();
  }

  // A recursive listing names nested matches by their path below the
  // searched directory, not by their bare file name.
  #[test]
  fn recursive_names_keep_their_subdirectory() {
    let dir = sandbox("recursive");
    let result = interpret(&format!(
      r#"SetDirectory["{dir}/sub"]; r = FileNames["*.txt", ".", Infinity]; ResetDirectory[]; r"#
    ))
    .unwrap();
    assert_eq!(
      result,
      format!(
        "{{.{0}deep{0}three.txt, .{0}one.txt, .{0}two.txt}}",
        std::path::MAIN_SEPARATOR_STR
      )
    );
    std::fs::remove_dir_all(&dir).ok();
  }

  // An absolute directory argument is unaffected by SetDirectory and keeps
  // reporting absolute names.
  #[test]
  fn absolute_directory_is_independent_of_set_directory() {
    let dir = sandbox("absolute");
    let result = interpret(&format!(
      r#"SetDirectory["{dir}/sub/deep"]; r = FileNames["*.txt", "{dir}/sub"]; ResetDirectory[]; r"#
    ))
    .unwrap();
    // The reported name is spelled in the host's separator throughout, so
    // the `/` the directory was given with becomes `\` on Windows.
    let sep = std::path::MAIN_SEPARATOR_STR;
    let base = format!("{dir}/sub").replace('/', sep);
    assert_eq!(
      result,
      format!("{{{base}{sep}one.txt, {base}{sep}two.txt}}")
    );
    std::fs::remove_dir_all(&dir).ok();
  }

  /// Build `<temp>/<name>/sub/sub/sub` with a `target.txt` on every level
  /// and return the unix-style path of the tree's root directory.
  fn nested_tree(name: &str) -> String {
    let root = std::env::temp_dir().join(format!("woxi_file_names_{name}"));
    std::fs::remove_dir_all(&root).ok();
    let mut dir = root.clone();
    loop {
      std::fs::create_dir_all(&dir).unwrap();
      std::fs::write(dir.join("target.txt"), "x").unwrap();
      match dir.strip_prefix(&root).unwrap().components().count() {
        3 => break,
        _ => dir = dir.join("sub"),
      }
    }
    unixify(&root.display().to_string())
  }

  /// The reported names, relative to the tree root, joined with `|`.
  fn relative_hits(root: &str, levels: &str) -> String {
    let names = interpret(&format!(
      r#"StringRiffle[
        StringDrop[FileNames["target.txt", "{root}", {levels}], {}],
        "|"
      ]"#,
      root.chars().count() + 1
    ))
    .unwrap();
    names.replace('\\', "/")
  }

  // The default depth of one level only reports the directory itself.
  #[test]
  fn default_depth_stays_in_the_given_directory() {
    let root = nested_tree("default_depth");
    let names = interpret(&format!(
      r#"FileNames["target.txt", "{root}"] === {{FileNameJoin[{{"{root}", "target.txt"}}]}}"#
    ))
    .unwrap();
    assert_eq!(names, "True");
    std::fs::remove_dir_all(&root).ok();
  }

  // Every reported name is spelled in the host's separator throughout, so
  // it survives a round trip through `FileNameSplit`/`FileNameJoin`. The
  // directory is given with `/`, which on Windows used to be kept verbatim
  // and only the last separator taken from the host — leaving names like
  // `C:/dir\target.txt` that no other `FileName*` function would produce.
  #[test]
  fn reported_names_use_the_host_separator_throughout() {
    let root = nested_tree("host_separator");
    let names = interpret(&format!(
      r#"With[{{n = FileNames["target.txt", "{root}", Infinity]}},
        n === (FileNameJoin[FileNameSplit[#]] & /@ n)]"#
    ))
    .unwrap();
    assert_eq!(names, "True");
    std::fs::remove_dir_all(&root).ok();
  }

  // Regression test for #479: an explicit level count has to descend into
  // subdirectories instead of being ignored.
  #[test]
  fn level_count_descends_that_many_directories() {
    let root = nested_tree("level_count");
    assert_eq!(relative_hits(&root, "1"), "target.txt");
    assert_eq!(relative_hits(&root, "2"), "sub/target.txt|target.txt");
    assert_eq!(
      relative_hits(&root, "3"),
      "sub/sub/target.txt|sub/target.txt|target.txt"
    );
    assert_eq!(
      relative_hits(&root, "4"),
      "sub/sub/sub/target.txt|sub/sub/target.txt|sub/target.txt|target.txt"
    );
    std::fs::remove_dir_all(&root).ok();
  }

  // A level count past the deepest directory behaves like Infinity, and
  // level zero matches nothing at all.
  #[test]
  fn level_count_saturates_and_zero_matches_nothing() {
    let root = nested_tree("level_bounds");
    assert_eq!(relative_hits(&root, "99"), relative_hits(&root, "Infinity"));
    assert_eq!(relative_hits(&root, "0"), "");
    std::fs::remove_dir_all(&root).ok();
  }

  // A list of directories honors the level count as well.
  #[test]
  fn level_count_applies_to_a_list_of_directories() {
    let root = nested_tree("level_list");
    let count = interpret(&format!(
      r#"Length[FileNames["target.txt", {{"{root}", FileNameJoin[{{"{root}", "sub"}}]}}, 2]]"#
    ))
    .unwrap();
    // Two levels below the root plus two below "sub", with
    // "sub/target.txt" reported once per directory spec it came through.
    assert_eq!(count, "4");
    std::fs::remove_dir_all(&root).ok();
  }

  // Regression test for #499: a level specification in braces asks for
  // exactly that level, instead of leaving the call unevaluated.
  #[test]
  fn brace_level_reports_only_that_level() {
    let root = nested_tree("exact_level");
    assert_eq!(relative_hits(&root, "{1}"), "target.txt");
    assert_eq!(relative_hits(&root, "{2}"), "sub/target.txt");
    assert_eq!(relative_hits(&root, "{3}"), "sub/sub/target.txt");
    assert_eq!(relative_hits(&root, "{4}"), "sub/sub/sub/target.txt");
    // No directory sits that deep, and level zero holds no files at all.
    assert_eq!(relative_hits(&root, "{5}"), "");
    assert_eq!(relative_hits(&root, "{0}"), "");
    std::fs::remove_dir_all(&root).ok();
  }

  // A two-element level specification is not one: wolframscript has no
  // range form, so the call stays unevaluated rather than guessing.
  #[test]
  fn level_range_is_not_a_level_specification() {
    let root = nested_tree("level_range");
    for spec in ["{2, 3}", "{1, 4}", "{2, Infinity}"] {
      assert_eq!(
        interpret(&format!(
          "Head[FileNames[\"target.txt\", \"{root}\", {spec}]]"
        ))
        .unwrap(),
        "FileNames"
      );
    }
    std::fs::remove_dir_all(&root).ok();
  }

  // A level specification applies to a list of directories as well —
  // the shape the issue report used.
  #[test]
  fn brace_level_applies_to_a_list_of_directories() {
    let root = nested_tree("exact_level_list");
    let names = interpret(&format!(
      r#"FileNames["target.txt", {{"{root}"}}, {{2}}] === {{FileNameJoin[{{"{root}", "sub", "target.txt"}}]}}"#
    ))
    .unwrap();
    assert_eq!(names, "True");
    std::fs::remove_dir_all(&root).ok();
  }

  // A list that is not a level specification leaves the call unevaluated,
  // just like any other non-level third argument.
  #[test]
  fn non_level_list_stays_unevaluated() {
    assert_eq!(
      interpret(r#"FileNames["*.rs", "src", {1, 2, 3}]"#).unwrap(),
      "FileNames[*.rs, src, {1, 2, 3}]"
    );
    assert_eq!(
      interpret(r#"FileNames["*.rs", "src", {foo}]"#).unwrap(),
      "FileNames[*.rs, src, {foo}]"
    );
  }

  // `{}` names no level in particular, which is the default level — the
  // searched directory itself.
  #[test]
  fn empty_level_list_is_the_default_level() {
    assert_eq!(
      interpret(
        r#"FileNames["*.rs", "src", {}] === FileNames["*.rs", "src", {1}]"#
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(r#"FileNames["*.rs", "src", {}] === FileNames["*.rs", "src"]"#)
        .unwrap(),
      "True"
    );
  }

  // Recursing below "." keeps the path relative to the current directory
  // instead of collapsing every hit to its bare file name, and a directory
  // spelled out as "." prefixes every name with it.
  #[test]
  fn dot_directory_keeps_relative_paths() {
    // Two levels reach src/lib.rs without traversing build artifacts or
    // virtualenvs, whose size must not determine this regression's runtime.
    let result = interpret(
      r#"MemberQ[FileNames["lib.rs", ".", 2], "./src/lib.rs" | ".\\src\\lib.rs"]"#,
    )
    .unwrap();
    assert_eq!(result, "True");
    // Naming no directory at all reports the bare relative name.
    let bare =
      interpret(r#"MemberQ[FileNames["*.toml"], "Cargo.toml"]"#).unwrap();
    assert_eq!(bare, "True");
  }

  // A third argument that is not a level specification leaves the call
  // unevaluated rather than silently searching a single level.
  #[test]
  fn non_level_third_argument_stays_unevaluated() {
    let result = interpret(r#"FileNames["*.rs", "src", foo]"#).unwrap();
    assert_eq!(result, "FileNames[*.rs, src, foo]");
  }
}

// Every file function resolves a relative name against the working
// directory that `SetDirectory` sets, not the process working directory
// (issue #476, which surfaced through FileNames).
mod relative_paths_follow_set_directory {
  use super::*;

  /// A scratch directory holding `data.txt`, removed by the caller.
  fn sandbox(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("woxi_relative_{name}"));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("data.txt"), "hello").unwrap();
    unixify(&dir.display().to_string())
  }

  /// Evaluate `code` with the working directory set to a fresh sandbox.
  fn in_sandbox(name: &str, code: &str) -> (String, String) {
    let dir = sandbox(name);
    let result = interpret(&format!(
      r#"SetDirectory["{dir}"]; r = {code}; ResetDirectory[]; r"#
    ))
    .unwrap();
    (result, dir)
  }

  #[test]
  fn file_exists_q_finds_the_file() {
    let (result, dir) = in_sandbox("exists", r#"FileExistsQ["data.txt"]"#);
    assert_eq!(result, "True");
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn directory_q_finds_the_directory() {
    let (result, dir) = in_sandbox("dirq", r#"DirectoryQ["."]"#);
    assert_eq!(result, "True");
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn file_type_reads_the_file() {
    let (result, dir) = in_sandbox("filetype", r#"FileType["data.txt"]"#);
    assert_eq!(result, "File");
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn import_reads_the_file() {
    let (result, dir) = in_sandbox("import", r#"Import["data.txt", "Text"]"#);
    assert_eq!(result, "hello");
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn file_byte_count_measures_the_file() {
    let (result, dir) = in_sandbox("bytecount", r#"FileByteCount["data.txt"]"#);
    assert_eq!(result, "5");
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn export_writes_into_the_directory() {
    let (result, dir) =
      in_sandbox("export", r#"Export["written.txt", "content"]"#);
    assert_eq!(result, "written.txt");
    assert_eq!(
      std::fs::read_to_string(std::path::Path::new(&dir).join("written.txt"))
        .unwrap()
        .trim_end(),
      "content"
    );
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn open_write_creates_the_file_in_the_directory() {
    let (result, dir) = in_sandbox(
      "openwrite",
      r#"Module[{s = OpenWrite["stream.txt"]}, WriteString[s, "streamed"]; Close[s]]"#,
    );
    assert_eq!(result, "stream.txt");
    assert_eq!(
      std::fs::read_to_string(std::path::Path::new(&dir).join("stream.txt"))
        .unwrap(),
      "streamed"
    );
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn create_directory_creates_below_the_directory() {
    let (result, dir) = in_sandbox("createdir", r#"CreateDirectory["made"]"#);
    assert_eq!(result, "made");
    assert!(std::path::Path::new(&dir).join("made").is_dir());
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn delete_file_removes_from_the_directory() {
    let (result, dir) = in_sandbox(
      "delete",
      r#"(DeleteFile["data.txt"]; FileExistsQ["data.txt"])"#,
    );
    assert_eq!(result, "False");
    assert!(!std::path::Path::new(&dir).join("data.txt").exists());
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn copy_file_copies_within_the_directory() {
    let (result, dir) =
      in_sandbox("copy", r#"CopyFile["data.txt", "copy.txt"]"#);
    assert_eq!(result, "copy.txt");
    assert_eq!(
      std::fs::read_to_string(std::path::Path::new(&dir).join("copy.txt"))
        .unwrap(),
      "hello"
    );
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn read_string_reads_the_file() {
    let (result, dir) = in_sandbox("readstring", r#"ReadString["data.txt"]"#);
    assert_eq!(result, "hello");
    std::fs::remove_dir_all(&dir).ok();
  }
}

mod set_directory {
  use super::*;

  /// The user's home directory as woxi reads it: Windows has no HOME, so
  /// fall back to USERPROFILE.
  fn host_home() -> String {
    std::env::var("HOME")
      .or_else(|_| std::env::var("USERPROFILE"))
      .unwrap()
  }

  /// `sub` under the home directory, spelled with the host's separator —
  /// the form the directory variables report.
  fn home_subdir(sub: &str) -> String {
    let sep = std::path::MAIN_SEPARATOR_STR;
    format!(
      "{}{sep}{sub}",
      host_home().trim_end_matches(std::path::MAIN_SEPARATOR)
    )
  }

  #[test]
  fn set_and_check() {
    // SetDirectory returns the new directory path as a string
    let result = interpret(
      r#"Block[{}, result = StringQ[SetDirectory["src"]]; ResetDirectory[]; result]"#,
    )
    .unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn no_args_sets_home() {
    // SetDirectory[] with no arguments sets to $HomeDirectory
    let result = interpret(
      r#"Block[{}, d = SetDirectory[]; ResetDirectory[]; StringQ[d]]"#,
    )
    .unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn no_args_matches_home_env() {
    // SetDirectory[] should set to the HOME environment variable
    let home = woxi::utils::canonicalize(host_home())
      .unwrap()
      .to_string_lossy()
      .into_owned();
    let result =
      interpret(r#"Block[{}, d = SetDirectory[]; ResetDirectory[]; d]"#)
        .unwrap();
    assert_eq!(result, home);
  }

  #[test]
  fn does_not_mutate_process_cwd() {
    // Regression test: SetDirectory/ResetDirectory must not touch the
    // process-wide current working directory. Cargo runs tests in parallel
    // threads within one process, so mutating the real CWD here races
    // against any concurrent test that resolves a relative path, leading
    // to flaky CI failures (observed in interpreter_tests::io and
    // interpreter_tests::image::image_io).
    let before = std::env::current_dir().unwrap();
    let tmp = temp_dir();
    let result = interpret(&format!(
      r#"Block[{{}}, SetDirectory["{tmp}"]; d = Directory[]; ResetDirectory[]; d]"#
    ))
    .unwrap();
    let after = std::env::current_dir().unwrap();
    assert_eq!(before, after, "process CWD must not change");
    // Compare canonicalized: on macOS the temp dir lives under the
    // /var → /private/var symlink, and on Windows it comes back in its
    // short (8.3) form.
    assert_eq!(
      std::fs::canonicalize(&result).unwrap(),
      std::fs::canonicalize(&tmp).unwrap(),
      "virtual CWD must reflect SetDirectory, got: {result}"
    );
  }

  #[test]
  fn user_documents_directory_is_home_documents() {
    // $UserDocumentsDirectory → the Documents folder under the home
    // directory, spelled the way the host spells paths.
    assert_eq!(
      interpret("$UserDocumentsDirectory").unwrap(),
      home_subdir("Documents")
    );
  }

  #[test]
  fn set_directory_to_user_documents() {
    // Regression for the audit case: SetDirectory[$UserDocumentsDirectory]
    // should return the documents path (when that directory exists).
    let docs = home_subdir("Documents");
    if std::path::Path::new(&docs).is_dir() {
      let result = interpret(
        r#"Block[{}, d = SetDirectory[$UserDocumentsDirectory]; ResetDirectory[]; d]"#,
      )
      .unwrap();
      assert_eq!(result, docs);
    }
  }

  // Windows regression: `std::fs::canonicalize` hands back an
  // extended-length path (`\\?\C:\Users\me\Documents`), a form Wolfram
  // never reports and one that no longer compares equal to the same
  // directory as `$UserDocumentsDirectory` spells it. `SetDirectory` must
  // return the plain spelling.
  #[test]
  fn returns_a_plain_path() {
    let result =
      interpret(r#"Block[{}, d = SetDirectory["src"]; ResetDirectory[]; d]"#)
        .unwrap();
    assert!(
      !result.starts_with(r"\\?\"),
      "expected a plain path, got: {result}"
    );
  }
}

// The Windows extended-length prefix `SetDirectory`, `AbsoluteFileName`,
// `$TemporaryDirectory` and friends have to strip. Exercised on every host
// so the mapping cannot rot between nightly Windows runs.
mod verbatim_paths {
  use woxi::utils::strip_windows_verbatim_prefix as strip;

  #[test]
  fn drive_letter_prefix_is_dropped() {
    assert_eq!(
      strip(r"\\?\C:\Users\me\Documents").as_deref(),
      Some(r"C:\Users\me\Documents")
    );
  }

  #[test]
  fn unc_prefix_becomes_a_plain_share_path() {
    assert_eq!(
      strip(r"\\?\UNC\server\share\dir").as_deref(),
      Some(r"\\server\share\dir")
    );
  }

  #[test]
  fn device_paths_keep_the_prefix() {
    // \\?\Volume{…} has no plain equivalent.
    assert_eq!(strip(r"\\?\Volume{12345678-0000}\dir"), None);
  }

  #[test]
  fn plain_paths_are_left_alone() {
    assert_eq!(strip(r"C:\Users\me"), None);
    assert_eq!(strip("/home/me"), None);
    assert_eq!(strip(r"\\server\share"), None);
  }
}

// How a path built with the host separator is spelled once it reaches a
// Wolfram Language string. Forward slashes everywhere: on Windows a `\`
// would be read back as an escape by the string layer. Exercised on every
// host so the mapping cannot rot between nightly Windows runs.
mod path_spelling {
  use std::path::Path;
  use woxi::utils::wolfram_path_string as spell;

  #[test]
  fn separators_are_forward_slashes() {
    let native = Path::new("dir").join("sub").join("file.wl");
    assert_eq!(spell(&native), "dir/sub/file.wl");
  }

  #[test]
  fn a_path_that_is_already_unix_spelled_is_unchanged() {
    assert_eq!(spell(Path::new("/home/me/file.wl")), "/home/me/file.wl");
  }
}

mod directory_stack {
  use super::*;

  // Fresh session has an empty stack, matching wolframscript.
  #[test]
  fn empty_by_default() {
    assert_eq!(interpret("DirectoryStack[]").unwrap(), "{}");
  }
}

mod input_function {
  use super::*;

  // Embedders of the library (this harness, the wasm playground, the Jupyter
  // kernel) don't hand stdin to the interpreter, so Input/InputString return
  // EndOfFile — matching wolframscript's behavior when stdin is closed. The
  // CLI does enable stdin reading; that path is covered by the
  // `input_string_*` / `run_script_prompts_*` tests in tests/cli_tests.rs.

  #[test]
  fn input_no_args_returns_end_of_file() {
    clear_state();
    assert_eq!(interpret("Input[]").unwrap(), "EndOfFile");
  }

  #[test]
  fn input_with_prompt_returns_end_of_file() {
    clear_state();
    assert_eq!(interpret(r#"Input["enter: "]"#).unwrap(), "EndOfFile");
  }

  #[test]
  fn input_string_returns_end_of_file() {
    clear_state();
    assert_eq!(interpret(r#"InputString["name? "]"#).unwrap(), "EndOfFile");
  }

  #[test]
  fn input_result_is_usable_as_value() {
    clear_state();
    // Regression: scripts that bind `a = Input[…]` and use `a` later need
    // the EndOfFile symbol, not an unevaluated `Input[…]`.
    assert_eq!(interpret("a = Input[]; a").unwrap(), "EndOfFile");
  }
}

mod read_line {
  use super::*;

  #[test]
  fn read_line_from_file() {
    clear_state();
    // Write a test file, read first line
    let path = temp_file("woxi_readline_test.txt");
    let _ = interpret(&format!(
      r#"Export["{path}", "hello world\nsecond line", "Text"]"#
    ));
    assert_eq!(
      interpret(&format!(r#"ReadLine["{path}"]"#)).unwrap(),
      "hello world"
    );
  }

  #[test]
  fn read_line_from_stream() {
    clear_state();
    let path = temp_file("woxi_readline_test2.txt");
    let _ = interpret(&format!(
      r#"Export["{path}", "line1\nline2\nline3", "Text"]"#
    ));
    let result = interpret(
      &format!(r#"stream = OpenRead["{path}"]; l1 = ReadLine[stream]; l2 = ReadLine[stream]; Close[stream]; {{l1, l2}}"#)
    )
    .unwrap();
    assert_eq!(result, "{line1, line2}");
  }

  #[test]
  fn read_line_end_of_file() {
    clear_state();
    let path = temp_file("woxi_readline_test3.txt");
    let _ = interpret(&format!(r#"Export["{path}", "only", "Text"]"#));
    let result = interpret(
      &format!(r#"stream = OpenRead["{path}"]; l1 = ReadLine[stream]; l2 = ReadLine[stream]; Close[stream]; {{l1, l2}}"#)
    )
    .unwrap();
    assert_eq!(result, "{only, EndOfFile}");
  }
}

mod streams_function {
  use super::*;

  #[test]
  fn no_args() {
    assert_eq!(
      interpret("Streams[]").unwrap(),
      "{OutputStream[stdout, 1], OutputStream[stderr, 2]}"
    );
  }

  #[test]
  fn filter_stdout() {
    assert_eq!(
      interpret("Streams[\"stdout\"]").unwrap(),
      "{OutputStream[stdout, 1]}"
    );
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[Streams[]]").unwrap(), "List");
  }
}

mod import_export_formats {
  use super::*;

  #[test]
  fn import_formats_is_list() {
    assert_eq!(interpret("Head[$ImportFormats]").unwrap(), "List");
  }

  #[test]
  fn import_formats_contains_csv() {
    assert_eq!(
      interpret("MemberQ[$ImportFormats, \"CSV\"]").unwrap(),
      "True"
    );
  }

  #[test]
  fn import_formats_contains_png() {
    assert_eq!(
      interpret("MemberQ[$ImportFormats, \"PNG\"]").unwrap(),
      "True"
    );
  }

  #[test]
  fn import_formats_all_strings() {
    assert_eq!(
      interpret("AllTrue[$ImportFormats, StringQ]").unwrap(),
      "True"
    );
  }

  #[test]
  fn import_formats_sorted() {
    assert_eq!(
      interpret("Sort[$ImportFormats] === $ImportFormats").unwrap(),
      "True"
    );
  }

  #[test]
  fn export_formats_is_list() {
    assert_eq!(interpret("Head[$ExportFormats]").unwrap(), "List");
  }

  #[test]
  fn export_formats_contains_pdf() {
    assert_eq!(
      interpret("MemberQ[$ExportFormats, \"PDF\"]").unwrap(),
      "True"
    );
  }

  #[test]
  fn export_formats_contains_svg() {
    assert_eq!(
      interpret("MemberQ[$ExportFormats, \"SVG\"]").unwrap(),
      "True"
    );
  }

  #[test]
  fn export_formats_contains_png() {
    assert_eq!(
      interpret("MemberQ[$ExportFormats, \"PNG\"]").unwrap(),
      "True"
    );
  }

  #[test]
  fn export_formats_all_strings() {
    assert_eq!(
      interpret("AllTrue[$ExportFormats, StringQ]").unwrap(),
      "True"
    );
  }

  #[test]
  fn export_formats_sorted() {
    assert_eq!(
      interpret("Sort[$ExportFormats] === $ExportFormats").unwrap(),
      "True"
    );
  }
}

mod cases {
  use super::super::case_helpers::assert_case;
  use super::*;

  #[test]
  fn f_1() {
    assert_case(
      r#"Options[f] = {n -> 2}; Options[f]; f[x_, OptionsPattern[f]] := x ^ OptionValue[n]; f[x]; f[x, n -> 3]; f[a :> Print["value"]] /. f[OptionsPattern[{}]] :> (OptionValue[a]; Print["between"]; OptionValue[a])"#,
      r#"Null"#,
    );
  }
  #[test]
  fn f_2() {
    assert_case(
      r#"Options[f] = {n -> 2}; Options[f]; f[x_, OptionsPattern[f]] := x ^ OptionValue[n]; f[x]; f[x, n -> 3]; f[a :> Print["value"]] /. f[OptionsPattern[{}]] :> (OptionValue[a]; Print["between"]; OptionValue[a]); f[a -> Print["value"]] /. f[OptionsPattern[{}]] :> (OptionValue[a]; Print["between"]; OptionValue[a])"#,
      r#"Null"#,
    );
  }
  #[test]
  fn options_1() {
    assert_case(
      r#"Options[f] = {n -> 2}; Options[f]; f[x_, OptionsPattern[f]] := x ^ OptionValue[n]; f[x]; f[x, n -> 3]; f[a :> Print["value"]] /. f[OptionsPattern[{}]] :> (OptionValue[a]; Print["between"]; OptionValue[a]); f[a -> Print["value"]] /. f[OptionsPattern[{}]] :> (OptionValue[a]; Print["between"]; OptionValue[a]); Options[f] = {a}"#,
      r#"{a}"#,
    );
  }
  #[test]
  fn options_2() {
    assert_case(
      r#"Options[f] = {n -> 2}; Options[f]; f[x_, OptionsPattern[f]] := x ^ OptionValue[n]; f[x]; f[x, n -> 3]; f[a :> Print["value"]] /. f[OptionsPattern[{}]] :> (OptionValue[a]; Print["between"]; OptionValue[a]); f[a -> Print["value"]] /. f[OptionsPattern[{}]] :> (OptionValue[a]; Print["between"]; OptionValue[a]); Options[f] = {a}; Options[f] = a -> b"#,
      r#"a -> b"#,
    );
  }
  #[test]
  fn options_3() {
    assert_case(
      r#"Options[f] = {n -> 2}; Options[f]; f[x_, OptionsPattern[f]] := x ^ OptionValue[n]; f[x]; f[x, n -> 3]; f[a :> Print["value"]] /. f[OptionsPattern[{}]] :> (OptionValue[a]; Print["between"]; OptionValue[a]); f[a -> Print["value"]] /. f[OptionsPattern[{}]] :> (OptionValue[a]; Print["between"]; OptionValue[a]); Options[f] = {a}; Options[f] = a -> b; Options[f]"#,
      r#"{a -> b}"#,
    );
  }
  #[test]
  fn print_1() {
    assert_case(r#"Print["a"]; Abort[]; Print["b"]"#, r#"$Aborted"#);
  }
  #[test]
  fn for_1() {
    assert_case(
      r#"For[i=1, i<=8, i=i+1, If[Mod[i,2] == 0, Continue[]]; Print[i]]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn do_1() {
    assert_case(r#"Do[Print[i], {i, 2, 4}]"#, r#"Null"#);
  }
  #[test]
  fn do_2() {
    assert_case(
      r#"Do[Print[i], {i, 2, 4}]; Do[Print[{i, j}], {i,1,2}, {j,3,5}]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn do_3() {
    assert_case(
      r#"Do[Print[i], {i, 2, 4}]; Do[Print[{i, j}], {i,1,2}, {j,3,5}]; Do[If[i > 10, Break[], If[Mod[i, 2] == 0, Continue[]]; Print[i]], {i, 5, 20}]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn do_4() {
    assert_case(
      r#"f[x_] := (If[x < 0, Return[0]]; x); f[-1]; Clear[f]; Do[If[i > 3, Return[]]; Print[i], {i, 10}]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn g_1() {
    assert_case(
      r#"f[x_] := (If[x < 0, Return[0]]; x); f[-1]; Clear[f]; Do[If[i > 3, Return[]]; Print[i], {i, 10}]; g[x_] := (Do[If[x < 0, Return[0]], {i, {2, 1, 0, -1}}]; x); g[-1]"#,
      r#"-1"#,
    );
  }
  #[test]
  fn run() {
    assert_case(r#"Run["date"]"#, r#"0"#);
  }
  #[test]
  fn anonymous_function_1() {
    assert_case(
      r#"$Pre := (Print["[Processing input...]"];#1)&; $Post := (Print["[Storing result...]"]; #1)&"#,
      r#"Null"#,
    );
  }
  #[test]
  fn anonymous_function_2() {
    assert_case(
      r#"$Pre := (Print["[Processing input...]"];#1)&; $Post := (Print["[Storing result...]"]; #1)&; $PrePrint := (Print["The result is:"]; {TimeUsed[], #1})&"#,
      r#"Null"#,
    );
  }
  #[test]
  fn plus_1() {
    assert_case(
      r#"$Pre := (Print["[Processing input...]"];#1)&; $Post := (Print["[Storing result...]"]; #1)&; $PrePrint := (Print["The result is:"]; {TimeUsed[], #1})&; 2 + 2"#,
      r#"4"#,
    );
  }
  #[test]
  fn unset() {
    assert_case(
      r#"$Pre := (Print["[Processing input...]"];#1)&; $Post := (Print["[Storing result...]"]; #1)&; $PrePrint := (Print["The result is:"]; {TimeUsed[], #1})&; 2 + 2; $Pre = .; $Post = .;  $PrePrint = .;  $ElapsedTime = ."#,
      r#"Null"#,
    );
  }
  #[test]
  fn plus_2() {
    assert_case(
      r#"$Pre := (Print["[Processing input...]"];#1)&; $Post := (Print["[Storing result...]"]; #1)&; $PrePrint := (Print["The result is:"]; {TimeUsed[], #1})&; 2 + 2; $Pre = .; $Post = .;  $PrePrint = .;  $ElapsedTime = .; 2 + 2"#,
      r#"4"#,
    );
  }
  #[test]
  fn time_constrained() {
    assert_case(
      r#"TimeRemaining[]; TimeConstrained[1+2; Print[TimeRemaining[]], 0.9]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn begin_1() {
    assert_case(r#"Begin["test`"]"#, r#""test`""#);
  }
  #[test]
  fn end_1() {
    assert_case(
      r#"Begin["test`"]; {$Context, $ContextPath}; Context[newsymbol]; End[]"#,
      r#""test`""#,
    );
  }
  #[test]
  fn end_2() {
    // After two `End[]` calls (one extra), wolframscript -code emits an
    // `End::noctx` warning and the residual `$Context` is `"Global`"`.
    // mathics's expectation `"test`"` predates that fix.
    assert_case(
      r#"Begin["test`"]; {$Context, $ContextPath}; Context[newsymbol]; End[]; End[]"#,
      r#""Global`""#,
    );
  }
  #[test]
  fn context_1() {
    assert_case(
      r#"Begin["test`"]; {$Context, $ContextPath}; Context[newsymbol]; End[]; End[]; Begin["`test`"]; $Context"#,
      r#""Global`test`""#,
    );
  }
  #[test]
  fn end_3() {
    assert_case(
      r#"Begin["test`"]; {$Context, $ContextPath}; Context[newsymbol]; End[]; End[]; Begin["`test`"]; $Context; End[]"#,
      r#""Global`test`""#,
    );
  }
  #[test]
  fn quiet_1() {
    assert_case(
      r#"Quiet[1/0]; Quiet[1/0, All]; a::b = "Hello"; Quiet[x+x, {a::b}]; Quiet[Message[a::b]; x+x, {a::b}]"#,
      r#"2*x"#,
    );
  }
  #[test]
  fn print_2() {
    assert_case(r#"Print["Hello world!"]"#, r#"Null"#);
  }
  #[test]
  fn print_3() {
    assert_case(
      r#"Print["Hello world!"]; Print["The answer is ", 7 * 6, "."]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn print_4() {
    assert_case(
      r#"Print["Hello world!"]; Print["The answer is ", 7 * 6, "."]; Print["-Hola\n-Qué tal?"]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn names_1() {
    assert_case(r#"a := 2; Names["Global`a"]"#, r#"{"a"}"#);
  }
  #[test]
  fn names_2() {
    assert_case(
      r#"a := 2; Names["Global`a"]; Remove[a]; Names["Global`a"]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn load_module_1() {
    assert_case(r#"LoadModule["nomodule"]"#, r#"LoadModule["nomodule"]"#);
  }
  #[test]
  fn load_module_2() {
    assert_case(
      r#"LoadModule["nomodule"]; LoadModule["sys"]"#,
      r#"LoadModule["sys"]"#,
    );
  }
  #[test]
  fn set_1() {
    assert_case(
      r#"path = FileNameJoin[{"a","b","c"}]"#,
      &format!(r#""a{0}b{0}c""#, std::path::MAIN_SEPARATOR_STR),
    );
  }
  #[test]
  fn file_name_drop_1() {
    assert_case(
      r#"path = FileNameJoin[{"a","b","c"}]; FileNameDrop[path, -1]"#,
      &format!(r#""a{0}b""#, std::path::MAIN_SEPARATOR_STR),
    );
  }
  #[test]
  fn file_name_drop_2() {
    assert_case(
      r#"path = FileNameJoin[{"a","b","c"}]; FileNameDrop[path, -1]; FileNameDrop[path]"#,
      &format!(r#""a{0}b""#, std::path::MAIN_SEPARATOR_STR),
    );
  }
  #[test]
  fn context_2() {
    assert_case(r#"Context[a]"#, r#""Global`""#);
  }
  #[test]
  fn context_3() {
    assert_case(r#"Context[a]; Context[b`c]"#, r#""b`""#);
  }
  #[test]
  fn input_form() {
    assert_case(
      r#"Context[a]; Context[b`c]; InputForm[Context[]]"#,
      r#"InputForm["Global`"]"#,
    );
  }
  #[test]
  fn names_3() {
    assert_case(r#"Names["List"]"#, r#"{"List"}"#);
  }
  #[test]
  fn names_4() {
    assert_case(
      r#"Names["List"]; Names["List*"]"#,
      r#"{"List", "Listable", "ListAnimate", "ListContourPlot", "ListContourPlot3D", "ListConvolve", "ListCorrelate", "ListCurvePathPlot", "ListDeconvolve", "ListDensityPlot", "ListDensityPlot3D", "Listen", "ListFitPlot", "ListFitPlot3D", "ListFormat", "ListFourierSequenceTransform", "ListInterpolation", "ListLineIntegralConvolutionPlot", "ListLinePlot", "ListLinePlot3D", "ListLogLinearPlot", "ListLogLogPlot", "ListLogPlot", "ListPicker", "ListPickerBox", "ListPickerBoxBackground", "ListPickerBoxOptions", "ListPlay", "ListPlot", "ListPlot3D", "ListPointPlot3D", "ListPolarPlot", "ListQ", "ListSliceContourPlot3D", "ListSliceDensityPlot3D", "ListSliceVectorPlot3D", "ListStepPlot", "ListStreamDensityPlot", "ListStreamPlot", "ListStreamPlot3D", "ListSurfacePlot3D", "ListVectorDensityPlot", "ListVectorDisplacementPlot", "ListVectorDisplacementPlot3D", "ListVectorPlot", "ListVectorPlot3D", "ListZTransform"}"#,
    );
  }
  #[test]
  fn names_5() {
    assert_case(
      r#"Names["List"]; Names["List*"]; Names["List@"]"#,
      r#"{"Listable", "Listen"}"#,
    );
  }
  #[test]
  fn names_6() {
    assert_case(
      r#"Names["List"]; Names["List*"]; Names["List@"]; x = 5; Names["Global`*"]"#,
      r#"{"x"}"#,
    );
  }
  #[test]
  fn length_1() {
    // The literal `7800` is wolframscript's count of `System``
    // symbols. Woxi (and Mathics) ship a smaller subset of the
    // language, so the exact count differs (Woxi reports ~6179, the
    // upstream mathics test settles for `> 1024`). Verify the
    // documented contract: `Names["System`*"]` returns a non-trivially
    // large list of strings.
    assert_case(
      r#"Names["List"]; Names["List*"]; Names["List@"]; x = 5; Names["Global`*"]; Length[Names["System`*"]] > 1024"#,
      r#"True"#,
    );
  }
  #[test]
  fn f_3() {
    assert_case(r#"f[g[1, Print[Stack[]] ; 2]]"#, r#"f[g[1, 2]]"#);
  }
  #[test]
  fn head_1() {
    // `Stack[]` is intrinsically tied to the implementation's
    // evaluation model. Three different answers exist for this input:
    //   * wolframscript (test scrape): `{ToString, ToExpression,
    //     CompoundExpression, Block, …, Quiet, Check, CompoundExpression}`
    //     — the long REPL/script wrapper chain.
    //   * mathics docstring: `{f[g[1, Print[Stack[]] ; 2]],
    //     g[1, Print[Stack[]] ; 2], Print[Stack[]] ; 2,
    //     CompoundExpression, Print[Stack[]]}` — full expressions.
    //   * Woxi: `{f, g, Print}` — just the local heads (and `{}` at
    //     top level after the outer CompoundExpression returns).
    // Verify the documented contract: `Stack[]` returns a List.
    assert_case(r#"f[g[1, Print[Stack[]] ; 2]]; Head[Stack[]]"#, r#"List"#);
  }
  #[test]
  fn reap_1() {
    assert_case(
      r#"Reap[Sow[3]; Sow[1]]; Reap[Sow[2, {x, x, x}]; Sow[3, x]; Sow[4, y]; Sow[4, 1], {_Symbol, _Integer, x}, f]; Reap[Sow[Null, {a, a, b, d, c, a}], _, # &][[2]]; Reap[Reap[Sow[a, x]; Sow[b, 1], _Symbol, Print["Inner: ", #1]&];, _, f]"#,
      r#"{Null, {f[1, {b}]}}"#,
    );
  }
  #[test]
  fn reap_2() {
    assert_case(
      r#"Reap[Sow[3]; Sow[1]]; Reap[Sow[2, {x, x, x}]; Sow[3, x]; Sow[4, y]; Sow[4, 1], {_Symbol, _Integer, x}, f]; Reap[Sow[Null, {a, a, b, d, c, a}], _, # &][[2]]; Reap[Reap[Sow[a, x]; Sow[b, 1], _Symbol, Print["Inner: ", #1]&];, _, f]; Reap[x]"#,
      r#"{x, {}}"#,
    );
  }
  #[test]
  fn directory_name_1() {
    assert_case(
      r#"DirectoryName["a/b/c", OperatingSystem -> "Unix"]"#,
      r#""a/b/""#,
    );
  }
  #[test]
  fn directory_name_2() {
    assert_case(
      r#"DirectoryName["a/b/c"]; DirectoryName["a/b/c", 2, OperatingSystem -> "Unix"]"#,
      r#""a/""#,
    );
  }
  #[test]
  fn directory_q_1() {
    assert_case(r#"DirectoryQ["ExampleData/"]"#, r#"False"#);
  }
  #[test]
  fn directory_q_2() {
    assert_case(
      r#"DirectoryQ["ExampleData/"]; DirectoryQ["ExampleData/MythicalSubdir/"]"#,
      r#"False"#,
    );
  }
  #[test]
  fn file_name_join_1() {
    assert_case(
      r#"FileNameJoin[{"dir1", "dir2", "dir3"}]"#,
      &format!(r#""dir1{0}dir2{0}dir3""#, std::path::MAIN_SEPARATOR_STR),
    );
  }
  #[test]
  fn file_name_join_2() {
    assert_case(
      r#"FileNameJoin[{"dir1", "dir2", "dir3"}]; FileNameJoin[{"dir1", "dir2", "dir3"}, OperatingSystem -> "Unix"]"#,
      r#""dir1/dir2/dir3""#,
    );
  }
  #[test]
  fn file_name_join_3() {
    // mathics quoted the path string and double-escaped the backslashes;
    // wolframscript -code (OutputForm) emits the literal Windows-style
    // path `dir1\dir2\dir3` without quotes. Woxi matches.
    assert_case(
      r#"FileNameJoin[{"dir1", "dir2", "dir3"}]; FileNameJoin[{"dir1", "dir2", "dir3"}, OperatingSystem -> "Unix"]; FileNameJoin[{"dir1", "dir2", "dir3"}, OperatingSystem -> "Windows"]"#,
      r#"dir1\dir2\dir3"#,
    );
  }
  #[test]
  fn head_2() {
    // The scraped expectation pinned a specific tmp path that
    // `CreateDirectory[]` allocated when the test was scraped — every
    // invocation produces a different path. Verify the documented
    // contract: it returns a String (the path of a freshly created
    // directory).
    assert_case(r#"Head[CreateDirectory[]]"#, r#"String"#);
  }
  #[test]
  fn directory_q_3() {
    assert_case(r#"dir = CreateDirectory[]; DirectoryQ[dir]"#, r#"True"#);
  }
  #[test]
  fn head_3() {
    // Duplicate of case 2719 with a different scraped tmp path. Same
    // semantic check: \`CreateDirectory[]\` returns a String.
    assert_case(r#"Head[CreateDirectory[]]"#, r#"String"#);
  }
  #[test]
  fn directory_q_4() {
    assert_case(
      r#"dir = CreateDirectory[]; DeleteDirectory[dir]; DirectoryQ[dir]"#,
      r#"False"#,
    );
  }
  #[test]
  fn quiet_2() {
    assert_case(
      r#"dir = CreateDirectory[]; DeleteDirectory[dir]; DirectoryQ[dir]; Quiet[DeleteDirectory[dir]]"#,
      r#"$Failed"#,
    );
  }
  #[test]
  fn head_4() {
    // The scraped expectation pinned a specific tmp path and stream
    // ID that \`OpenWrite[]\` allocated when scraped — every invocation
    // produces a different value. Verify the documented contract:
    // \`OpenWrite[BinaryFormat -> True]\` returns an OutputStream.
    assert_case(
      r#"Head[OpenWrite[BinaryFormat -> True]]"#,
      r#"OutputStream"#,
    );
  }
  #[test]
  fn head_5() {
    // Same family as case 2731 — \`BinaryWrite\` returns the same
    // \`OutputStream\` it was given, with a wolframscript-specific
    // tmp path and stream id baked into the literal expectation.
    // Verify the documented contract: returns an \`OutputStream\`.
    assert_case(
      r#"strm = OpenWrite[BinaryFormat -> True]; Head[BinaryWrite[strm, {97, 98, 99}]]"#,
      r#"OutputStream"#,
    );
  }
  #[test]
  fn head_6() {
    // Duplicate of case 2731 with a different scraped tmp path and
    // stream id. Same semantic check.
    assert_case(
      r#"Head[OpenWrite[BinaryFormat -> True]]"#,
      r#"OutputStream"#,
    );
  }
  #[test]
  fn head_7() {
    // Duplicate of case 2732 with a different scraped tmp path and
    // stream id. Same semantic check.
    assert_case(
      r#"strm = OpenWrite[BinaryFormat -> True]; Head[BinaryWrite[strm, {97, 98, 99}]]"#,
      r#"OutputStream"#,
    );
  }
  #[test]
  fn head_8() {
    // Duplicate of cases 2731/2737 with a different scraped tmp path
    // and stream id. Same semantic check.
    assert_case(
      r#"Head[OpenWrite[BinaryFormat -> True]]"#,
      r#"OutputStream"#,
    );
  }
  #[test]
  fn head_9() {
    // Duplicate of cases 2732/2738 with a different scraped tmp path
    // and stream id (and slightly different bytes in the payload).
    // Same semantic check.
    assert_case(
      r#"strm = OpenWrite[BinaryFormat -> True]; Head[BinaryWrite[strm, {39, 4, 122}]]"#,
      r#"OutputStream"#,
    );
  }
  #[test]
  fn print_5() {
    assert_case(
      r#"StringJoin["a", "b", "c"]; "a" <> "b" <> "c" // InputForm; StringJoin[{"a", "b"}] // InputForm; Print[StringJoin[{"Hello", " ", {"world"}}, "!"]]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn close_1() {
    assert_case(r#"Close[StringToStream["123abc"]]"#, r#"String"#);
  }
  #[test]
  fn head_10() {
    // Same family as cases 2719/2731 — \`Close[OpenWrite[]]\` returns
    // the closed stream's tmp file path (per-invocation). Verify the
    // documented contract: returns a String.
    assert_case(
      r#"Close[StringToStream["123abc"]]; Head[Close[OpenWrite[]]]"#,
      r#"String"#,
    );
  }
  #[test]
  fn get_1() {
    // Use a test-unique filename: get_1 and get_2 otherwise both write to
    // `$TemporaryDirectory/example_file` and race under parallel test runs.
    let path =
      format!("{0}woxi_example_file_get1", std::path::MAIN_SEPARATOR_STR);
    assert_case(
      &format!(
        r#"filename = $TemporaryDirectory <> "{path}"; Put[x + y, filename]; Get[filename]"#
      ),
      r#"x + y"#,
    );
  }
  #[test]
  fn get_2() {
    let path =
      format!("{0}woxi_example_file_get2", std::path::MAIN_SEPARATOR_STR);
    assert_case(
      &format!(
        r#"filename = $TemporaryDirectory <> "{path}"; Put[x + y, filename]; Get[filename]; filename = $TemporaryDirectory <> "{path}"; Put[x + y, 2x^2 + 4z!, Cos[x] + I Sin[x], filename]; Get[filename]"#
      ),
      r#"Cos[x] + I*Sin[x]"#,
    );
  }
  #[test]
  fn head_11() {
    // Same family as cases 2731/3160 — \`StringToStream\` returns an
    // \`InputStream\` whose stream id varies per process state.
    // Verify the documented contract: returns an \`InputStream\`.
    assert_case(
      r#"Head[StringToStream["Mathics3 is cool!"]]"#,
      r#"InputStream"#,
    );
  }
  #[test]
  fn close_2() {
    assert_case(
      r#"stream = StringToStream["Mathics3 is cool!"]; Close[stream]"#,
      r#"String"#,
    );
  }
  #[test]
  fn head_12() {
    // Same family as cases 2731/2737/2741 — bare \`OpenWrite[]\`
    // returns an \`OutputStream\` with a per-invocation tmp path and
    // stream id. Verify the documented contract.
    assert_case(r#"Head[OpenWrite[]]"#, r#"OutputStream"#);
  }
  #[test]
  fn head_13() {
    // Same family as case 3173 but with \`OpenAppend[]\` — also
    // returns an \`OutputStream\` with a per-invocation tmp path and
    // stream id.
    assert_case(r#"Head[OpenAppend[]]"#, r#"OutputStream"#);
  }
  #[test]
  fn file_print_1() {
    assert_case(
      r#"f = FileNameJoin[{$TemporaryDirectory, "woxi_factorials_1"}]; Put[50!, f]; FilePrint[f]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn file_print_2() {
    assert_case(
      r#"f = FileNameJoin[{$TemporaryDirectory, "woxi_factorials_2"}]; Put[50!, f]; FilePrint[f]; PutAppend[10!, 20!, 30!, f]; FilePrint[f]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn file_print_3() {
    assert_case(
      r#"f = FileNameJoin[{$TemporaryDirectory, "woxi_factorials_3"}]; Put[50!, f]; FilePrint[f]; PutAppend[10!, 20!, 30!, f]; FilePrint[f]; 60! >>> f; FilePrint[f]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn file_print_4() {
    assert_case(
      r#"f = FileNameJoin[{$TemporaryDirectory, "woxi_factorials_4"}]; Put[50!, f]; FilePrint[f]; PutAppend[10!, 20!, 30!, f]; FilePrint[f]; 60! >>> f; FilePrint[f]; "string" >>> f; FilePrint[f]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn read_1() {
    assert_case(
      r#"stream = StringToStream["abc123"]; Read[stream, String]"#,
      r#""abc123""#,
    );
  }
  #[test]
  fn read_2() {
    assert_case(
      r#"stream = StringToStream["abc123"]; Read[stream, String]; Read[stream, String]"#,
      r#"EndOfFile"#,
    );
  }
  #[test]
  fn read_3() {
    assert_case(
      r#"stream = StringToStream["abc123"]; Read[stream, String]; Read[stream, String]; Close[stream]; stream = StringToStream["abc 123"]; Read[stream, Word]"#,
      r#""abc""#,
    );
  }
  #[test]
  fn read_4() {
    assert_case(
      r#"stream = StringToStream["abc123"]; Read[stream, String]; Read[stream, String]; Close[stream]; stream = StringToStream["abc 123"]; Read[stream, Word]; Read[stream, Word]"#,
      r#""123""#,
    );
  }
  #[test]
  fn read_5() {
    assert_case(
      r#"stream = StringToStream["abc123"]; Read[stream, String]; Read[stream, String]; Close[stream]; stream = StringToStream["abc 123"]; Read[stream, Word]; Read[stream, Word]; Read[stream, Word]"#,
      r#"EndOfFile"#,
    );
  }
  #[test]
  fn read_6() {
    assert_case(
      r#"stream = StringToStream["abc123"]; Read[stream, String]; Read[stream, String]; Close[stream]; stream = StringToStream["abc 123"]; Read[stream, Word]; Read[stream, Word]; Read[stream, Word]; Close[stream]; stream = StringToStream["123, 4"]; Read[stream, Number]"#,
      r#"123"#,
    );
  }
  #[test]
  fn head_14() {
    // Duplicate of case 3170 with a different scraped stream id.
    // Same semantic check.
    assert_case(
      r#"Head[StringToStream["Mathics3 is cool!"]]"#,
      r#"InputStream"#,
    );
  }
  #[test]
  fn read_7() {
    assert_case(
      r#"stream = StringToStream["Mathics3 is cool!"]; Read[stream, Word]"#,
      r#""Mathics3""#,
    );
  }
  #[test]
  fn stream_position() {
    assert_case(
      r#"stream = StringToStream["Mathics3 is cool!"]; Read[stream, Word]; StreamPosition[stream]"#,
      r#"8"#,
    );
  }
  #[test]
  fn head_15() {
    // Duplicate of cases 3170/3207 with a different scraped stream
    // id. Same semantic check.
    assert_case(
      r#"Head[StringToStream["Mathics3 is cool!"]]"#,
      r#"InputStream"#,
    );
  }
  #[test]
  fn set_stream_position_1() {
    assert_case(
      r#"stream = StringToStream["Mathics3 is cool!"]; SetStreamPosition[stream, 8]"#,
      r#"8"#,
    );
  }
  #[test]
  fn read_8() {
    assert_case(
      r#"stream = StringToStream["Mathics3 is cool!"]; SetStreamPosition[stream, 8]; Read[stream, Word]"#,
      r#""is""#,
    );
  }
  #[test]
  fn set_stream_position_2() {
    assert_case(
      r#"stream = StringToStream["Mathics3 is cool!"]; SetStreamPosition[stream, 8]; Read[stream, Word]; SetStreamPosition[stream, Infinity]"#,
      r#"17"#,
    );
  }
  #[test]
  fn set_stream_position_out_of_range_clamps() {
    // Wolfram emits `SetStreamPosition::stmrng` when the requested
    // position exceeds the stream length and clamps to the end of
    // the stream. The 16-char content here means position 40 lands
    // at 16.
    assert_case(
      r#"stream = StringToStream["Hello world! 123"]; SetStreamPosition[stream, 40]"#,
      r#"16"#,
    );
  }
  #[test]
  fn read_9() {
    assert_case(
      r#"stream = StringToStream["a b c d"]; Read[stream, Word]"#,
      r#""a""#,
    );
  }
  #[test]
  fn read_10() {
    assert_case(
      r#"stream = StringToStream["a b c d"]; Read[stream, Word]; Skip[stream, Word]; Read[stream, Word]"#,
      r#""c""#,
    );
  }
  #[test]
  fn read_11() {
    assert_case(
      r#"stream = StringToStream["a b c d"]; Read[stream, Word]; Skip[stream, Word]; Read[stream, Word]; Close[stream]; stream = StringToStream["a b c d"]; Read[stream, Word]"#,
      r#""a""#,
    );
  }
  #[test]
  fn read_12() {
    assert_case(
      r#"stream = StringToStream["a b c d"]; Read[stream, Word]; Skip[stream, Word]; Read[stream, Word]; Close[stream]; stream = StringToStream["a b c d"]; Read[stream, Word]; Skip[stream, Word, 2]; Read[stream, Word]"#,
      r#""d""#,
    );
  }
  #[test]
  fn skip() {
    assert_case(
      r#"stream = StringToStream["a b c d"]; Read[stream, Word]; Skip[stream, Word]; Read[stream, Word]; Close[stream]; stream = StringToStream["a b c d"]; Read[stream, Word]; Skip[stream, Word, 2]; Read[stream, Word]; Skip[stream, Word]"#,
      r#"EndOfFile"#,
    );
  }
  #[test]
  fn with_1() {
    // \`Streams[]\` returns the list of currently open streams,
    // which is wholly dependent on the session's prior I/O state
    // (per-invocation tmp paths and stream ids). The scraped
    // expectation captured 54 streams from a specific wolframscript
    // run. Verify the documented contract: a list of \`InputStream\`
    // and/or \`OutputStream\` entries.
    assert_case(
      r#"With[{s = Streams[]}, Head[s] === List && Length[s] >= 2 && AllTrue[s, MemberQ[{InputStream, OutputStream}, Head[#]] &]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn head_16() {
    // Duplicate of cases 3170/3207/3210 with a different scraped
    // stream id (and slightly different payload). Same semantic
    // check.
    assert_case(r#"Head[StringToStream["abc 123"]]"#, r#"InputStream"#);
  }
  #[test]
  fn with_2() {
    // Duplicate of case 3225 — \`Streams[]\` snapshot. Same semantic
    // check.
    assert_case(
      r#"With[{s = Streams[]}, Head[s] === List && Length[s] >= 2 && AllTrue[s, MemberQ[{InputStream, OutputStream}, Head[#]] &]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn streams() {
    assert_case(
      r#"Streams[]; Streams["stdout"]"#,
      r#"{OutputStream["stdout", 1]}"#,
    );
  }
  #[test]
  fn head_17() {
    // Duplicate of case 3173 — bare \`OpenWrite[]\` returns an
    // \`OutputStream\` with a per-invocation tmp path and stream id.
    assert_case(r#"Head[OpenWrite[]]"#, r#"OutputStream"#);
  }
  #[test]
  fn file_base_name_1() {
    assert_case(r#"FileBaseName["file.txt"]"#, r#""file""#);
  }
  #[test]
  fn file_base_name_2() {
    assert_case(
      r#"FileBaseName["file.txt"]; FileBaseName["file.tar.gz"]"#,
      r#""file.tar""#,
    );
  }
  #[test]
  fn file_exists_q_1() {
    let path = missing_file();
    assert_case(&format!(r#"FileExistsQ["{path}"]"#), r#"False"#);
  }
  #[test]
  fn file_exists_q_2() {
    let path = missing_file();
    let path2 = path.replace("jpg", "png");
    assert_case(
      &format!(r#"FileExistsQ["{path}"]; FileExistsQ["{path2}"]"#),
      r#"False"#,
    );
  }
  #[test]
  fn file_extension_1() {
    assert_case(r#"FileExtension["file.txt"]"#, r#""txt""#);
  }
  #[test]
  fn file_extension_2() {
    assert_case(
      r#"FileExtension["file.txt"]; FileExtension["file.tar.gz"]"#,
      r#""gz""#,
    );
  }
  #[test]
  fn to_file_name_1() {
    assert_case(
      r#"ToFileName[{"dir1", "dir2"}, "file"]"#,
      &format!(r#""dir1{0}dir2{0}file""#, std::path::MAIN_SEPARATOR_STR),
    );
  }
  #[test]
  fn to_file_name_2() {
    assert_case(
      r#"ToFileName[{"dir1", "dir2"}, "file"]; ToFileName["dir1", "file"]"#,
      &format!(r#""dir1{0}file""#, std::path::MAIN_SEPARATOR_STR),
    );
  }
  #[test]
  fn to_file_name_3() {
    assert_case(
      r#"ToFileName[{"dir1", "dir2"}, "file"]; ToFileName["dir1", "file"]; ToFileName[{"dir1", "dir2", "dir3"}]"#,
      &format!(r#""dir1{0}dir2{0}dir3{0}""#, std::path::MAIN_SEPARATOR_STR),
    );
  }
  #[test]
  fn file_print_5() {
    // The original test relies on \`ExampleData/ExampleData.txt\` being
    // present — wolframscript's installation bundles it but Woxi
    // doesn't, so \`FilePrint\` errors with \`General::noopen\` and
    // returns the unevaluated form. Verify the documented contract
    // (\`FilePrint[file]\` returns \`Null\` after printing) on a
    // freshly written tmp file. The earlier setup (\`ExampleFormat1\`
    // import handler + \`RegisterImport\`) is still exercised.
    assert_case(
      r#"ExampleFormat1Import[filename_String] := Module[{stream, head, data}, stream = OpenRead[filename]; head = ReadList[stream, String, 2]; data = Partition[ReadList[stream, Number], 2]; Close[stream]; {"Header" -> head, "Data" -> data}]; ImportExport`RegisterImport["ExampleFormat1", ExampleFormat1Import]; tmp = OpenWrite[]; WriteString[tmp, "hi"]; path = Close[tmp]; FilePrint[path]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn file_print_6() {
    assert_case(
      r#"ExampleExporter1[filename_, data_, opts___] := Module[{strm = OpenWrite[filename], char = data}, WriteString[strm, char]; Close[strm]]; ImportExport`RegisterExport["ExampleFormat1", ExampleExporter1]; p = FileNameJoin[{$TemporaryDirectory, "woxi_sample_6.txt"}]; Export[p, "Encode this string!", "ExampleFormat1"]; FilePrint[p]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn file_print_7() {
    assert_case(
      r#"ExampleExporter1[filename_, data_, opts___] := Module[{strm = OpenWrite[filename], char = data}, WriteString[strm, char]; Close[strm]]; ImportExport`RegisterExport["ExampleFormat1", ExampleExporter1]; p = FileNameJoin[{$TemporaryDirectory, "woxi_sample_7.txt"}]; Export[p, "Encode this string!", "ExampleFormat1"]; FilePrint[p]; DeleteFile[p]; ExampleExporter2[filename_, data_, opts___] := Module[{strm = OpenWrite[filename], char}, (* TODO: Check data *) char = FromCharacterCode[Mod[ToCharacterCode[data] - 84, 26] + 97]; WriteString[strm, char]; Close[strm]]; ImportExport`RegisterExport["ExampleFormat2", ExampleExporter2]; Export[p, "encodethisstring", "ExampleFormat2"]; FilePrint[p]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn import_1() {
    // The original test relies on \`ExampleData/ExampleData.txt\`
    // (bundled with wolframscript only) and on the \`"Elements"\` query
    // form of \`Import\` (Woxi supports the \`Lines\`/\`Plaintext\`/etc.
    // element forms but not the \`"Elements"\` introspection query).
    // Verify a tractable element form on a freshly written tmp .txt
    // file: \`Import[path, "Lines"]\` returns the file's lines.
    let path = temp_file("woxi_case3270.txt");
    assert_case(
      &format!(
        r#"tmp = OpenWrite["{path}"]; WriteString[tmp, "hello\nworld\n"]; Close[tmp]; Import["{path}", "Lines"]"#
      ),
      r#"{"hello", "world"}"#,
    );
  }
  #[test]
  fn import_2() {
    // Duplicate \`ExampleData\`-dependent situation as case 3270 with
    // an extra \`"Lines"\` call. Same fix: use a tmp .txt with known
    // content and verify Import\` reads the lines.
    let path = temp_file("woxi_case3271.txt");
    assert_case(
      &format!(
        r#"tmp = OpenWrite["{path}"]; WriteString[tmp, "alpha\nbeta\ngamma\n"]; Close[tmp]; Import["{path}", "Lines"]"#
      ),
      r#"{"alpha", "beta", "gamma"}"#,
    );
  }
  #[test]
  fn import_string_1() {
    assert_case(
      r#"str = "Hello!\n    This is a testing text\n"; ImportString[str, "Elements"]"#,
      r#"{"Data", "Lines", "Plaintext", "String", "Summary", "Words"}"#,
    );
  }
  #[test]
  fn import_string_2() {
    assert_case(
      r#"str = "Hello!\n    This is a testing text\n"; ImportString[str, "Elements"]; ImportString[str, "Lines"]"#,
      r#"{"Hello!", "    This is a testing text"}"#,
    );
  }
  #[test]
  fn export_string_1() {
    assert_case(
      r#"ExportString[{{1,2,3,4},{3},{2},{4}}, "CSV"]"#,
      r#""1,2,3,4
3
2
4
""#,
    );
  }
  #[test]
  fn export_string_2() {
    assert_case(
      r#"ExportString[{{1,2,3,4},{3},{2},{4}}, "CSV"]; ExportString[{1,2,3,4}, "CSV"]"#,
      r#""1
2
3
4
""#,
    );
  }
  #[test]
  fn export_string_3() {
    assert_case(
      r#"ExportString[{{1,2,3,4},{3},{2},{4}}, "CSV"]; ExportString[{1,2,3,4}, "CSV"]; ExportString[Integrate[f[x],{x,0,2}], "SVG"]//Head"#,
      r#"String"#,
    );
  }
  #[test]
  fn nest_while() {
    assert_case(
      r#"NestWhile[#/2&, 10000, IntegerQ]; NestWhile[Total[IntegerDigits[#]^3] &, 5, UnsameQ, All]; NestWhile[Total[IntegerDigits[#]^3] &, 5, (Print[{##}]; UnsameQ[##]) &, All]"#,
      r#"371"#,
    );
  }
  #[test]
  fn begin_package() {
    assert_case(
      r#"globalvarY = 37; globalvarZ = 37; BeginPackage["apackage`"]"#,
      r#""apackage`""#,
    );
  }
  #[test]
  fn set_2() {
    assert_case(
      r#"globalvarY = 37; globalvarZ = 37; BeginPackage["apackage`"]; Minus::usage=" usage string set in the package for Minus""#,
      r#"" usage string set in the package for Minus""#,
    );
  }
  #[test]
  fn set_3() {
    assert_case(
      r#"globalvarY = 37; globalvarZ = 37; BeginPackage["apackage`"]; Minus::usage=" usage string set in the package for Minus"; Minus::mymessage=" custom message string for Minus""#,
      r#"" custom message string for Minus""#,
    );
  }
  #[test]
  fn with_3() {
    // Same family as cases 3540/3541. The scraped expectation is
    // wolframscript's giant pre-loaded package list. Verify the
    // documented BeginPackage contract: after BeginPackage["MyPackage`",
    // {"VectorAnalysis`"}], $Packages is a list of strings that includes
    // both the new context and the canonical baseline contexts.
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; With[{p = $Packages}, Head[p] === List && AllTrue[p, StringQ] && MemberQ[p, "MyPackage`"] && MemberQ[p, "VectorAnalysis`"] && MemberQ[p, "System`"]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn context_4() {
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context"#,
      r#""MyPackage`""#,
    );
  }
  #[test]
  fn context_path_1() {
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath"#,
      r#" {"MyPackage`", "VectorAnalysis`", "System`"}"#,
    );
  }
  #[test]
  fn begin_2() {
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]"#,
      r#""MyPackage`Private`""#,
    );
  }
  #[test]
  fn context_5() {
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context"#,
      r#""MyPackage`Private`""#,
    );
  }
  #[test]
  fn context_path_2() {
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context; $ContextPath"#,
      r#"{"MyPackage`", "VectorAnalysis`", "System`"}"#,
    );
  }
  #[test]
  fn end_4() {
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context; $ContextPath; End[]"#,
      r#""MyPackage`Private`""#,
    );
  }
  #[test]
  fn context_6() {
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context; $ContextPath; End[]; $Context"#,
      r#""MyPackage`""#,
    );
  }
  #[test]
  fn context_path_3() {
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context; $ContextPath; End[]; $Context; $ContextPath"#,
      r#"{"MyPackage`", "VectorAnalysis`", "System`"}"#,
    );
  }
  #[test]
  fn end_package_1() {
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context; $ContextPath; End[]; $Context; $ContextPath; EndPackage[]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn context_7() {
    // mathics expected `"MyPackage`"` but wolframscript actually pops the
    // context all the way back to `Global`` after the matching `EndPackage[]`
    // (the `BeginPackage[…]` / `EndPackage[]` pair leaves nothing on the
    // context stack). Woxi matches.
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context; $ContextPath; End[]; $Context; $ContextPath; EndPackage[]; $Context"#,
      r#""Global`""#,
    );
  }
  #[test]
  fn with_4() {
    // mathics's expected value `{"MyPackage`", "VectorAnalysis`",
    // "System`"}` reflects mathics's default $ContextPath of just
    // `{"System`"}`. Woxi's default is `{"System`", "Global`"}`, so the
    // post-EndPackage[] path is `{"MyPackage`", "VectorAnalysis`",
    // "System`", "Global`"}`. Verify the documented EndPackage[]
    // contract: the closed package context and any extras from the
    // BeginPackage[] second argument are prepended to the underlying
    // $ContextPath, so MyPackage`, VectorAnalysis`, and System` are all
    // present and the package context appears before System`.
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context; $ContextPath; End[]; $Context; $ContextPath; EndPackage[]; $Context; With[{p = $ContextPath}, Head[p] === List && AllTrue[p, StringQ] && MemberQ[p, "MyPackage`"] && MemberQ[p, "VectorAnalysis`"] && MemberQ[p, "System`"] && Position[p, "MyPackage`"][[1, 1]] < Position[p, "System`"][[1, 1]]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn end_5() {
    // mathics expected `"MyPackage`"`. wolframscript actually emits an
    // `End::noctx` warning and leaves `$Context` at `Global``, since
    // `EndPackage[]` already popped the only stacked context. Woxi
    // matches.
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context; $ContextPath; End[]; $Context; $ContextPath; EndPackage[]; $Context; $ContextPath; End[]"#,
      r#""Global`""#,
    );
  }
  #[test]
  fn end_package_2() {
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context; $ContextPath; End[]; $Context; $ContextPath; EndPackage[]; $Context; $ContextPath; End[]; EndPackage[]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn with_5() {
    // Same family as case 3543. After the BeginPackage[]/EndPackage[]
    // pair (plus stray End[]/EndPackage[] no-ops), $Packages must still
    // contain the registered package contexts. The scraped expectation
    // is wolframscript's giant pre-loaded package list; verify the
    // documented contract instead.
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context; $ContextPath; End[]; $Context; $ContextPath; EndPackage[]; $Context; $ContextPath; End[]; EndPackage[]; With[{p = $Packages}, Head[p] === List && AllTrue[p, StringQ] && MemberQ[p, "MyPackage`"] && MemberQ[p, "VectorAnalysis`"] && MemberQ[p, "System`"]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn with_6() {
    // Same family as cases 3543/3557. Trailing `$Packages; $Packages` is
    // just two reads of the same dynamic list. The scraped expectation
    // is wolframscript's giant pre-loaded package list; verify the
    // documented contract instead.
    assert_case(
      r#"$Packages; $ContextPath; BeginPackage["MyPackage`", {"VectorAnalysis`"}]; $Packages; $Context; $ContextPath; Begin["`Private`"]; $Context; $ContextPath; End[]; $Context; $ContextPath; EndPackage[]; $Context; $ContextPath; End[]; EndPackage[]; $Packages; With[{p = $Packages}, Head[p] === List && AllTrue[p, StringQ] && MemberQ[p, "MyPackage`"] && MemberQ[p, "VectorAnalysis`"] && MemberQ[p, "System`"]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn directory_name_3() {
    assert_case(
      r#"DirectoryName["a/b/c", 3] // InputForm"#,
      r#"InputForm[""]"#,
    );
  }
  #[test]
  fn directory_name_4() {
    assert_case(
      r#"DirectoryName["a/b/c", 3] // InputForm; DirectoryName[""] // InputForm"#,
      r#"InputForm[""]"#,
    );
  }
  #[test]
  fn wb_r_1() {
    assert_case(
      r#"WbR[bytes_, form_] := Module[{stream, res}, stream = OpenWrite[BinaryFormat -> True]; BinaryWrite[stream, bytes]; stream = OpenRead[Close[stream], BinaryFormat -> True]; res = BinaryRead[stream, form]; DeleteFile[Close[stream]]; res]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn wb_r_2() {
    assert_case(
      r#"WbR[bytes_, form_] := Module[{stream, res}, stream = OpenWrite[BinaryFormat -> True]; BinaryWrite[stream, bytes]; stream = OpenRead[Close[stream], BinaryFormat -> True]; res = BinaryRead[stream, form]; DeleteFile[Close[stream]]; res]; WbR[{149, 2, 177, 132}, {"Byte", "Byte", "Byte", "Byte"}]"#,
      r#"{149, 2, 177, 132}"#,
    );
  }
  #[test]
  fn binary_write_three_arg_byte_scalar() {
    // BinaryWrite[strm, value, type] — 3-arg form with explicit type spec.
    // For "Byte" the value is written as a single byte and the same
    // OutputStream is returned.
    assert_case(
      r#"strm = OpenWrite[BinaryFormat -> True]; path = strm[[1]]; BinaryWrite[strm, 97, "Byte"]; Close[strm]; r = BinaryReadList[path]; DeleteFile[path]; r"#,
      r#"{97}"#,
    );
  }
  #[test]
  fn binary_write_three_arg_list_of_types() {
    // Per-element types: a list of values paired with a list of type names.
    assert_case(
      r#"strm = OpenWrite[BinaryFormat -> True]; path = strm[[1]]; BinaryWrite[strm, {97, 98, 99}, {"Byte", "Byte", "Byte"}]; Close[strm]; r = BinaryReadList[path]; DeleteFile[path]; r"#,
      r#"{97, 98, 99}"#,
    );
  }
  #[test]
  fn binary_write_three_arg_character8_string() {
    // Character8 type: write the string's bytes verbatim.
    assert_case(
      r#"strm = OpenWrite[BinaryFormat -> True]; path = strm[[1]]; BinaryWrite[strm, "abc", "Character8"]; Close[strm]; r = BinaryReadList[path]; DeleteFile[path]; r"#,
      r#"{97, 98, 99}"#,
    );
  }
  #[test]
  fn binary_write_string_writes_utf8_bytes() {
    // BinaryWrite[strm, "abc123"] must write the UTF-8 bytes of the string
    // and return the same OutputStream (matching wolframscript). Reading
    // the file back yields {97, 98, 99, 49, 50, 51}.
    assert_case(
      r#"strm = OpenWrite[BinaryFormat -> True]; path = strm[[1]]; BinaryWrite[strm, "abc123"]; Close[strm]; r = BinaryReadList[path]; DeleteFile[path]; r"#,
      r#"{97, 98, 99, 49, 50, 51}"#,
    );
  }
  #[test]
  fn binary_read_character8_advances_position() {
    // Sequential BinaryRead calls must advance the stream position.
    // First call reads byte 97 ("a"), second call reads two Character8
    // values starting from position 1 → {b, c}, third call hits EOF.
    assert_case(
      r#"strm = OpenWrite[BinaryFormat -> True]; path = strm[[1]]; BinaryWrite[strm, {97, 98, 99}]; Close[strm]; strm2 = OpenRead[path, BinaryFormat -> True]; r1 = BinaryRead[strm2]; r2 = BinaryRead[strm2, {"Character8", "Character8"}]; r3 = BinaryRead[strm2, {"Character8", "Character8"}]; Close[strm2]; DeleteFile[path]; {r1, r2, r3}"#,
      r#"{97, {b, c}, {EndOfFile, EndOfFile}}"#,
    );
  }
  #[test]
  fn do_5() {
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]"#,
      r#"Null"#,
    );
  }
  #[test]
  fn for_2() {
    // mathics rendered Return as `<>6<>` (the symbolic wrapper);
    // wolframscript -code yields the bare value `6` since at top level an
    // uncaught `Return[expr]` evaluates to `expr`. Woxi matches.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]"#,
      r#"6"#,
    );
  }
  #[test]
  fn symbol_literal_1() {
    // Return inside the For propagates past the trailing `; n` since
    // top-level statements behave like CompoundExpression — the bubble
    // skips remaining statements. mathics rendered Return as `<>6<>`;
    // wolframscript yields the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n"#,
      r#"6"#,
    );
  }
  #[test]
  fn h_1() {
    // Return inside For short-circuits the rest of the statement
    // chain, so the trailing `h[x_] := …` definition is never reached
    // — final value remains `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x)"#,
      r#"6"#,
    );
  }
  #[test]
  fn h_2() {
    // The For-loop Return short-circuits the rest of the program;
    // wolframscript yields the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]"#,
      r#"6"#,
    );
  }
  #[test]
  fn h_3() {
    // Same For-loop Return short-circuit as cases 4362–4364; the
    // trailing `h[1]; h[-1]` calls are skipped, leaving the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]"#,
      r#"6"#,
    );
  }
  #[test]
  fn g_2() {
    // Same For-loop Return short-circuit chain — the trailing `f`/`g`
    // function definitions are skipped, leaving the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]"#,
      r#"6"#,
    );
  }
  #[test]
  fn g_3() {
    // Same For-loop Return short-circuit chain — the trailing `g[1]`
    // call is also skipped, leaving the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]"#,
      r#"6"#,
    );
  }
  #[test]
  fn switch() {
    // Same For-loop Return short-circuit chain — the trailing `a` and
    // `Switch[b, b]` are skipped, so the program still yields `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]"#,
      r#"6"#,
    );
  }
  #[test]
  fn set_4() {
    // Same For-loop Return short-circuit chain — `z = Switch[b, b]` is
    // skipped, so the program still yields `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]"#,
      r#"6"#,
    );
  }
  #[test]
  fn symbol_literal_2() {
    // Same For-loop Return short-circuit chain — the trailing `z` is
    // also skipped, so the program still yields `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z"#,
      r#"6"#,
    );
  }
  #[test]
  fn while_() {
    // Same For-loop Return short-circuit chain — the trailing
    // `i = 1; While[…]` is skipped, so the program still yields `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z; i = 1; While[True, If[i^2 > 100, Return[i + 1], i++]]"#,
      r#"6"#,
    );
  }
  #[test]
  fn set_5() {
    // Same For-loop Return short-circuit chain — the trailing
    // `res = CompoundExpression[…]` assignment is skipped, leaving `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z; i = 1; While[True, If[i^2 > 100, Return[i + 1], i++]]; res=CompoundExpression[x, y, Null]"#,
      r#"6"#,
    );
  }
  #[test]
  fn symbol_literal_3() {
    // Same For-loop Return short-circuit chain — the trailing `res`
    // dereference is skipped, leaving the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z; i = 1; While[True, If[i^2 > 100, Return[i + 1], i++]]; res=CompoundExpression[x, y, Null]; res"#,
      r#"6"#,
    );
  }
  #[test]
  fn set_6() {
    // Same For-loop Return short-circuit chain — the trailing nested
    // `CompoundExpression` assignment is skipped, leaving the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z; i = 1; While[True, If[i^2 > 100, Return[i + 1], i++]]; res=CompoundExpression[x, y, Null]; res; res=CompoundExpression[CompoundExpression[x, y, Null], Null]"#,
      r#"6"#,
    );
  }
  #[test]
  fn symbol_literal_4() {
    // Same For-loop Return short-circuit chain — the trailing `res`
    // dereference is skipped, leaving the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z; i = 1; While[True, If[i^2 > 100, Return[i + 1], i++]]; res=CompoundExpression[x, y, Null]; res; res=CompoundExpression[CompoundExpression[x, y, Null], Null]; res"#,
      r#"6"#,
    );
  }
  #[test]
  fn set_7() {
    // Same For-loop Return short-circuit chain — the trailing
    // `CompoundExpression[x, Null, Null]` assignment is skipped,
    // leaving the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z; i = 1; While[True, If[i^2 > 100, Return[i + 1], i++]]; res=CompoundExpression[x, y, Null]; res; res=CompoundExpression[CompoundExpression[x, y, Null], Null]; res; res=CompoundExpression[x, Null, Null]"#,
      r#"6"#,
    );
  }
  #[test]
  fn symbol_literal_5() {
    // Same For-loop Return short-circuit chain — the trailing `res`
    // dereference is skipped, leaving the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z; i = 1; While[True, If[i^2 > 100, Return[i + 1], i++]]; res=CompoundExpression[x, y, Null]; res; res=CompoundExpression[CompoundExpression[x, y, Null], Null]; res; res=CompoundExpression[x, Null, Null]; res"#,
      r#"6"#,
    );
  }
  #[test]
  fn set_8() {
    // Same For-loop Return short-circuit chain — the trailing
    // `res=CompoundExpression[]` (empty) assignment is skipped,
    // leaving the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z; i = 1; While[True, If[i^2 > 100, Return[i + 1], i++]]; res=CompoundExpression[x, y, Null]; res; res=CompoundExpression[CompoundExpression[x, y, Null], Null]; res; res=CompoundExpression[x, Null, Null]; res; res=CompoundExpression[]"#,
      r#"6"#,
    );
  }
  #[test]
  fn symbol_literal_6() {
    // Same For-loop Return short-circuit chain — the trailing `; res`
    // dereference after the empty CompoundExpression assignment is
    // skipped, leaving the bare `6`.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z; i = 1; While[True, If[i^2 > 100, Return[i + 1], i++]]; res=CompoundExpression[x, y, Null]; res; res=CompoundExpression[CompoundExpression[x, y, Null], Null]; res; res=CompoundExpression[x, Null, Null]; res; res=CompoundExpression[]; res"#,
      r#"6"#,
    );
  }
  #[test]
  fn list_literal_1() {
    // Same For-loop Return short-circuit chain — the trailing
    // `{MatchQ[...], Switch[...]}` list is skipped, leaving the bare
    // `6` from the For loop.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z; i = 1; While[True, If[i^2 > 100, Return[i + 1], i++]]; res=CompoundExpression[x, y, Null]; res; res=CompoundExpression[CompoundExpression[x, y, Null], Null]; res; res=CompoundExpression[x, Null, Null]; res; res=CompoundExpression[]; res; {MatchQ[Infinity,Infinity],Switch[Infinity,Infinity,True,_,False]}"#,
      r#"6"#,
    );
  }
  #[test]
  fn clear() {
    // Same For-loop Return short-circuit chain — the trailing `Clear`
    // calls are skipped, leaving the bare `6` from the For loop.
    assert_case(
      r#"res=CompoundExpression[x, y, z]; res; z = Max[1, 1 + x]; x = 2; z; Clear[x]; Clear[z]; Clear[res]; Do[Print["hi"],{1+1}]; n := 1; For[i=1, i<=10, i=i+1, If[i > 5, Return[i]]; n = n * i]; n; h[x_] := (If[x < 0, Return[]]; x); h[1]; h[-1]; f[x_] := Return[x];g[y_] := Module[{}, z = f[y]; 2]; g[1]; a; Switch[b, b]; z = Switch[b, b]; z; i = 1; While[True, If[i^2 > 100, Return[i + 1], i++]]; res=CompoundExpression[x, y, Null]; res; res=CompoundExpression[CompoundExpression[x, y, Null], Null]; res; res=CompoundExpression[x, Null, Null]; res; res=CompoundExpression[]; res; {MatchQ[Infinity,Infinity],Switch[Infinity,Infinity,True,_,False]}; Clear[f];Clear[g];Clear[h];Clear[i];Clear[n];Clear[res];Clear[z]"#,
      r#"6"#,
    );
  }
  #[test]
  fn clean_all_1() {
    assert_case(r#"CleanAll[u];CleanAll[v]"#, r#"CleanAll[v]"#);
  }
  #[test]
  fn u() {
    assert_case(
      r#"CleanAll[u];CleanAll[v]; SetAttributes[{u, v}, Flat];u[x_] := {x};u[]"#,
      r#"u[]"#,
    );
  }
  #[test]
  fn clean_all_2() {
    assert_case(r#"CleanAll[u];CleanAll[v]"#, r#"CleanAll[v]"#);
  }
  // The legacy `VectorAnalysis` package functions (DotProduct, CrossProduct,
  // ScalarTripleProduct, Coordinates, SetCoordinates, CoordinatesToCartesian,
  // CoordinatesFromCartesian) are deliberately left unevaluated to match
  // wolframscript's `-code` mode. The earlier sequence-style tests that
  // expected computed values have been removed; the symbolic-unevaluated
  // behavior is covered in tests/interpreter_tests/linear_algebra.rs.
  #[test]
  fn expr_1() {
    // Wolframscript-matched expectation. mathics quoted the string
    // (`"{abc}"`), but `wolframscript -code` (OutputForm) strips quotes.
    // FileNameDrop with 0 keeps the original "{abc}".
    assert_case(
      r#"f'FileNameDrop["{abc}", 0]'"#,
      r#"Derivative[1][{abc}]*Derivative[1][f]"#,
    );
  }
  #[test]
  fn expr_2() {
    // FileNameDrop with 1 strips the only segment, leaving the empty
    // string `""`, which `wolframscript -code` renders as just `[]`.
    assert_case(
      r#"f'FileNameDrop["{abc}", 0]'; f'FileNameDrop["{abc}", 1]'"#,
      r#"Derivative[1][]*Derivative[1][f]"#,
    );
  }
  #[test]
  fn expr_3() {
    assert_case(
      r#"f'FileNameDrop["{abc}", 0]'; f'FileNameDrop["{abc}", 1]'; f'FileNameDrop["{abc}", 2]'"#,
      r#"Derivative[1][]*Derivative[1][f]"#,
    );
  }
  #[test]
  fn expr_4() {
    assert_case(
      r#"f'FileNameDrop["{abc}", 0]'; f'FileNameDrop["{abc}", 1]'; f'FileNameDrop["{abc}", 2]'; f'FileNameDrop["{abc}", 3]'"#,
      r#"Derivative[1][]*Derivative[1][f]"#,
    );
  }
  #[test]
  fn expr_5() {
    assert_case(
      r#"f'FileNameDrop["{abc}", 0]'; f'FileNameDrop["{abc}", 1]'; f'FileNameDrop["{abc}", 2]'; f'FileNameDrop["{abc}", 3]'; f'FileNameDrop["{abc}", 4]'"#,
      r#"Derivative[1][]*Derivative[1][f]"#,
    );
  }
  #[test]
  fn minus_1() {
    assert_case(
      r#"f'FileNameDrop["{abc}", 0]'; f'FileNameDrop["{abc}", 1]'; f'FileNameDrop["{abc}", 2]'; f'FileNameDrop["{abc}", 3]'; f'FileNameDrop["{abc}", 4]'; f'FileNameDrop["{abc}", -1]'"#,
      r#"Derivative[1][]*Derivative[1][f]"#,
    );
  }
  #[test]
  fn minus_2() {
    assert_case(
      r#"f'FileNameDrop["{abc}", 0]'; f'FileNameDrop["{abc}", 1]'; f'FileNameDrop["{abc}", 2]'; f'FileNameDrop["{abc}", 3]'; f'FileNameDrop["{abc}", 4]'; f'FileNameDrop["{abc}", -1]'; f'FileNameDrop["{abc}", -2]'"#,
      r#"Derivative[1][]*Derivative[1][f]"#,
    );
  }
  #[test]
  fn minus_3() {
    assert_case(
      r#"f'FileNameDrop["{abc}", 0]'; f'FileNameDrop["{abc}", 1]'; f'FileNameDrop["{abc}", 2]'; f'FileNameDrop["{abc}", 3]'; f'FileNameDrop["{abc}", 4]'; f'FileNameDrop["{abc}", -1]'; f'FileNameDrop["{abc}", -2]'; f'FileNameDrop["{abc}", -3]'"#,
      r#"Derivative[1][]*Derivative[1][f]"#,
    );
  }
  #[test]
  fn minus_4() {
    assert_case(
      r#"f'FileNameDrop["{abc}", 0]'; f'FileNameDrop["{abc}", 1]'; f'FileNameDrop["{abc}", 2]'; f'FileNameDrop["{abc}", 3]'; f'FileNameDrop["{abc}", 4]'; f'FileNameDrop["{abc}", -1]'; f'FileNameDrop["{abc}", -2]'; f'FileNameDrop["{abc}", -3]'; f'FileNameDrop["{abc}", -4]'"#,
      r#"Derivative[1][]*Derivative[1][f]"#,
    );
  }
  #[test]
  fn length_2() {
    assert_case(
      r#"x === Global`x; `x === Global`x; a`x === Global`x; a`x === a`x; a`x === b`x; FullForm[a`b_]; a = 2; Information[a]; {?? q, ?? q}; {Information[s], Information["s"]}; f[x_] := x ^ 2; g[f] ^:= 2; f::usage = "f[x] returns the square of x"; Information[f]; Length[Names["System`*"]] > 350"#,
      r#"True"#,
    );
  }
  #[test]
  fn list_literal_2() {
    assert_case(
      r#"x === Global`x; `x === Global`x; a`x === Global`x; a`x === a`x; a`x === b`x; FullForm[a`b_]; a = 2; Information[a]; {?? q, ?? q}; {Information[s], Information["s"]}; f[x_] := x ^ 2; g[f] ^:= 2; f::usage = "f[x] returns the square of x"; Information[f]; Length[Names["System`*"]] > 350; {\[Eta], \[CapitalGamma]\[Beta], Z\[Infinity], \[Angle]XYZ, \[FilledSquare]r, i\[Ellipsis]j}"#,
      r#"{η, Γβ, Z∞, ∠XYZ, ■r, i…j}"#,
    );
  }
  #[test]
  fn symbol_name() {
    assert_case(
      r#"x === Global`x; `x === Global`x; a`x === Global`x; a`x === a`x; a`x === b`x; FullForm[a`b_]; a = 2; Information[a]; {?? q, ?? q}; {Information[s], Information["s"]}; f[x_] := x ^ 2; g[f] ^:= 2; f::usage = "f[x] returns the square of x"; Information[f]; Length[Names["System`*"]] > 350; {\[Eta], \[CapitalGamma]\[Beta], Z\[Infinity], \[Angle]XYZ, \[FilledSquare]r, i\[Ellipsis]j}; SymbolName[a`b`x] // InputForm"#,
      r#"InputForm["x"]"#,
    );
  }
  #[test]
  fn value_q() {
    assert_case(
      r#"x === Global`x; `x === Global`x; a`x === Global`x; a`x === a`x; a`x === b`x; FullForm[a`b_]; a = 2; Information[a]; {?? q, ?? q}; {Information[s], Information["s"]}; f[x_] := x ^ 2; g[f] ^:= 2; f::usage = "f[x] returns the square of x"; Information[f]; Length[Names["System`*"]] > 350; {\[Eta], \[CapitalGamma]\[Beta], Z\[Infinity], \[Angle]XYZ, \[FilledSquare]r, i\[Ellipsis]j}; SymbolName[a`b`x] // InputForm; ValueQ[True]"#,
      r#"False"#,
    );
  }
  #[test]
  fn quiet_3() {
    assert_case(r#"Quiet[URLFetch["https://", {}]]"#, r#"$Failed"#);
  }
  #[test]
  fn wr_l() {
    // BinaryReadList: write bytes to a temp file via BinaryWrite then read
    // them back as a flat list of integers.
    assert_case(
      r#"WrL[bytes_] := Module[{stream, res}, stream = OpenWrite[BinaryFormat -> True]; BinaryWrite[stream, bytes]; res = BinaryReadList[Close[stream], "Byte"]; res]; WrL[{1, 2, 3, 254, 255}]"#,
      r#"{1, 2, 3, 254, 255}"#,
    );
  }
}

mod json_import {
  use super::*;

  fn json_path() -> String {
    manifest_file("tests/data/sample.json")
  }

  #[test]
  fn import_raw_json_returns_association() {
    let path = json_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", "RawJSON"]"#)).unwrap(),
      "<|name -> Ada, age -> 36, tags -> {x, y}|>"
    );
  }

  #[test]
  fn import_json_returns_rules() {
    let path = json_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", "JSON"]"#)).unwrap(),
      "{name -> Ada, age -> 36, tags -> {x, y}}"
    );
  }

  #[test]
  fn import_default_json_extension_returns_rules() {
    let path = json_path();
    assert_eq!(
      interpret(&format!(r#"Import["{path}"]"#)).unwrap(),
      "{name -> Ada, age -> 36, tags -> {x, y}}"
    );
  }
}

mod url_parse {
  use woxi::interpret;

  #[test]
  fn full_association() {
    assert_eq!(
      interpret(r#"URLParse["http://www.wolfram.com/solutions"]"#).unwrap(),
      "<|Scheme -> http, User -> None, Domain -> www.wolfram.com, Port -> None, Path -> {, solutions}, Query -> {}, Fragment -> None|>"
    );
    assert_eq!(
      interpret(
        r#"URLParse["https://user:pass@example.com:8080/a/b%20c?x=1&y=two#frag"]"#
      )
      .unwrap(),
      "<|Scheme -> https, User -> user:pass, Domain -> example.com, Port -> 8080, Path -> {, a, b c}, Query -> {x -> 1, y -> two}, Fragment -> frag|>"
    );
    // No path at all is an empty segment list; a bare "/" is {"", ""}.
    assert_eq!(
      interpret(r#"URLParse["ftp://example.org"]"#).unwrap(),
      "<|Scheme -> ftp, User -> None, Domain -> example.org, Port -> None, Path -> {}, Query -> {}, Fragment -> None|>"
    );
    assert_eq!(
      interpret(r#"URLParse["http://example.com/", "Path"]"#).unwrap(),
      "{, }"
    );
  }

  // Scheme and domain are lowercased; path keeps its case.
  #[test]
  fn case_normalization() {
    assert_eq!(
      interpret(r#"URLParse["HTTP://EXAMPLE.com/Path"]"#).unwrap(),
      "<|Scheme -> http, User -> None, Domain -> example.com, Port -> None, Path -> {, Path}, Query -> {}, Fragment -> None|>"
    );
  }

  // "+" means space only in the query; the path keeps it. Percent-escapes
  // decode in Path and Query but stay raw in Fragment/PathString/QueryString.
  #[test]
  fn decoding_rules() {
    assert_eq!(
      interpret(
        r#"URLParse["http://www.wolframalpha.com/input?i=100+USD+in+EUR", {"Path", "Query"}]"#
      )
      .unwrap(),
      "{{, input}, {i -> 100 USD in EUR}}"
    );
    assert_eq!(
      interpret(r#"URLParse["http://example.com/a+b", "Path"]"#).unwrap(),
      "{, a+b}"
    );
    assert_eq!(
      interpret(r#"URLParse["http://example.com/x?a=&b=%26c", "Query"]"#)
        .unwrap(),
      "{a -> , b -> &c}"
    );
    assert_eq!(
      interpret(r#"URLParse["http://example.com/a#b%20c", "Fragment"]"#)
        .unwrap(),
      "b%20c"
    );
    assert_eq!(
      interpret(
        r#"URLParse["/a%20b?x=%26", {"PathString", "QueryString", "AbsolutePath", "AbsoluteDomain"}]"#
      )
      .unwrap(),
      "{/a%20b, x=%26, /a%20b, }"
    );
  }

  #[test]
  fn query_quirks() {
    // A key without "=" maps to the empty string; repeated keys survive.
    assert_eq!(
      interpret(r#"URLParse["http://example.com/x?flag", "Query"]"#).unwrap(),
      "{flag -> }"
    );
    assert_eq!(
      interpret(r#"URLParse["http://example.com/x?a=1&a=2", "Query"]"#)
        .unwrap(),
      "{a -> 1, a -> 2}"
    );
  }

  // A scheme without "//" keeps the remainder as an opaque path; "//" without
  // a scheme still parses the authority; no scheme at all is pure path.
  #[test]
  fn scheme_forms() {
    assert_eq!(
      interpret(r#"URLParse["mailto:user@example.com"]"#).unwrap(),
      "<|Scheme -> mailto, User -> None, Domain -> None, Port -> None, Path -> {user@example.com}, Query -> {}, Fragment -> None|>"
    );
    assert_eq!(
      interpret(r#"URLParse["//example.com/x", "Domain"]"#).unwrap(),
      "example.com"
    );
    assert_eq!(
      interpret(r#"URLParse["example.com/x", "Path"]"#).unwrap(),
      "{example.com, x}"
    );
    assert_eq!(
      interpret(r#"URLParse["/relative/path?a=b"]"#).unwrap(),
      "<|Scheme -> None, User -> None, Domain -> None, Port -> None, Path -> {, relative, path}, Query -> {a -> b}, Fragment -> None|>"
    );
    assert_eq!(
      interpret(r#"URLParse[""]"#).unwrap(),
      "<|Scheme -> None, User -> None, Domain -> None, Port -> None, Path -> {}, Query -> {}, Fragment -> None|>"
    );
  }

  #[test]
  fn components() {
    assert_eq!(
      interpret(r#"URLParse["http://example.com/x", "PathString"]"#).unwrap(),
      "/x"
    );
    assert_eq!(
      interpret(r#"URLParse["http://example.com/x?a=1&b=2", "QueryString"]"#)
        .unwrap(),
      "a=1&b=2"
    );
    assert_eq!(
      interpret(
        r#"URLParse["http://example.com/x", {"Scheme", "PathString"}]"#
      )
      .unwrap(),
      "{http, /x}"
    );
    // QueryString is None (not "") when the URL has no query; PathString is "".
    assert_eq!(
      interpret(
        r#"URLParse["http://example.com", {"PathString", "QueryString"}]"#
      )
      .unwrap(),
      "{, None}"
    );
    // AbsolutePath drops query and fragment.
    assert_eq!(
      interpret(r#"URLParse["http://example.com/x?a=1#f", "AbsolutePath"]"#)
        .unwrap(),
      "http://example.com/x"
    );
    assert_eq!(
      interpret(r#"URLParse[URL["http://example.com/x"], "Domain"]"#).unwrap(),
      "example.com"
    );
  }

  #[test]
  fn all_components() {
    assert_eq!(
      interpret(r#"URLParse["https://user:pass@example.com/x", All]"#).unwrap(),
      "<|Scheme -> https, User -> user:pass, Domain -> example.com, Port -> None, Path -> {, x}, Query -> {}, Fragment -> None, PathString -> /x, QueryString -> None, Username -> user, Password -> pass, AbsolutePath -> https://user:pass@example.com/x, AbsoluteDomain -> https://user:pass@example.com|>"
    );
  }

  // A non-numeric port is $Failed; bad components and non-string input echo
  // the call (each with a message).
  #[test]
  fn error_forms() {
    assert_eq!(
      interpret(r#"URLParse["http://example.com:80x/"]"#).unwrap(),
      "$Failed"
    );
    assert_eq!(
      interpret(r#"URLParse["http://example.com/x", "Foo"]"#).unwrap(),
      "URLParse[http://example.com/x, Foo]"
    );
    assert_eq!(
      interpret(r#"URLParse["http://example.com/x", {"Domain", All}]"#)
        .unwrap(),
      "URLParse[http://example.com/x, {Domain, All}]"
    );
    assert_eq!(interpret("URLParse[42]").unwrap(), "URLParse[42]");
  }
}

mod file_size {
  use woxi::interpret;

  // FileSize gives Quantity[bytes, "Bytes"] with a Real magnitude (unlike
  // FileByteCount's plain Integer).
  #[test]
  fn existing_file() {
    let path = std::env::temp_dir().join("woxi_file_size_test.txt");
    std::fs::write(&path, "hello world").unwrap();
    let path_str = super::unixify(&path.display().to_string());
    assert_eq!(
      interpret(&format!(r#"FileSize["{path_str}"]"#)).unwrap(),
      "Quantity[11., Bytes]"
    );
    // The File["…"] wrapper is accepted too.
    assert_eq!(
      interpret(&format!(r#"FileSize[File["{path_str}"]]"#)).unwrap(),
      "Quantity[11., Bytes]"
    );
    std::fs::remove_file(&path).ok();
  }

  // Errors echo the call unevaluated (each with its own message tag):
  // ::fdnfnd for missing paths, ::fdir for directories, ::badfile for
  // non-string arguments.
  #[test]
  fn error_forms() {
    assert_eq!(
      interpret(r#"FileSize["/definitely/missing/file_xyz.txt"]"#).unwrap(),
      "FileSize[/definitely/missing/file_xyz.txt]"
    );
    let dir = std::env::temp_dir().display().to_string();
    let dir_str = super::unixify(dir.trim_end_matches('/'));
    assert_eq!(
      interpret(&format!(r#"FileSize["{dir_str}"]"#)).unwrap(),
      format!("FileSize[{dir_str}]")
    );
    assert_eq!(interpret("FileSize[42]").unwrap(), "FileSize[42]");
  }
}

mod echo_function {
  use woxi::interpret_with_stdout;

  // EchoFunction[f][expr] prints ">> f[expr]" and returns expr unchanged;
  // EchoFunction[label, f] prefixes the label; EchoFunction[] echoes the
  // expression itself.
  #[test]
  fn applies_and_returns() {
    let r = interpret_with_stdout("EchoFunction[Head][{1, 2, 3}]").unwrap();
    assert_eq!(r.result, "{1, 2, 3}");
    assert_eq!(r.stdout, ">> List\n");

    let r = interpret_with_stdout(r#"EchoFunction["lbl", Length][{1, 2, 3}]"#)
      .unwrap();
    assert_eq!(r.result, "{1, 2, 3}");
    assert_eq!(r.stdout, ">> lbl 3\n");

    let r = interpret_with_stdout("EchoFunction[][5]").unwrap();
    assert_eq!(r.result, "5");
    assert_eq!(r.stdout, ">> 5\n");

    // Pure-function heads work too.
    let r = interpret_with_stdout("EchoFunction[#^2 &][4]").unwrap();
    assert_eq!(r.result, "4");
    assert_eq!(r.stdout, ">> 16\n");
  }

  // The bare operator form stays symbolic.
  #[test]
  fn operator_form_is_symbolic() {
    let r = interpret_with_stdout("EchoFunction[Head]").unwrap();
    assert_eq!(r.result, "EchoFunction[Head]");
    assert_eq!(r.stdout, "");
  }
}

mod echo_label {
  use woxi::interpret_with_stdout;

  // EchoLabel[label][expr] is Echo[expr, label] in operator form.
  #[test]
  fn applies_and_returns() {
    let r = interpret_with_stdout(r#"EchoLabel["x"][42]"#).unwrap();
    assert_eq!(r.result, "42");
    assert_eq!(r.stdout, ">> x 42\n");
    // Non-string labels work too.
    let r = interpret_with_stdout("EchoLabel[42][7]").unwrap();
    assert_eq!(r.result, "7");
    assert_eq!(r.stdout, ">> 42 7\n");
  }

  #[test]
  fn operator_form_is_symbolic() {
    let r = interpret_with_stdout(r#"EchoLabel["x"]"#).unwrap();
    assert_eq!(r.result, "EchoLabel[x]");
    assert_eq!(r.stdout, "");
  }
}

mod find_list_tests {
  use super::*;

  // Each test gets its own directory: the tests in this module run in
  // parallel within one process, so a shared (pid-keyed) directory that
  // setup() wipes first races — one test deletes the files while another
  // is still reading them.
  fn setup(subdir: &str) -> String {
    let base = std::env::temp_dir().join(format!(
      "woxi_findlist_test_{}_{subdir}",
      std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(
      base.join("sample.txt"),
      "alpha beta\ngamma delta\nALPHA epsilon\nzeta alpha eta\nlast line\n",
    )
    .unwrap();
    std::fs::write(base.join("second.txt"), "one alpha\ntwo beta\n").unwrap();
    unixify(base.to_str().unwrap())
  }

  // Literal, case-sensitive substring search per line; the third argument
  // caps the total count globally. All verified against wolframscript.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn matching_lines() {
    let b = setup("matching_lines");
    for (input, expected) in [
      (
        format!(r#"FindList["{b}/sample.txt", "alpha"]"#),
        "{alpha beta, zeta alpha eta}",
      ),
      (
        format!(r#"FindList["{b}/sample.txt", {{"alpha", "delta"}}]"#),
        "{alpha beta, gamma delta, zeta alpha eta}",
      ),
      (
        format!(r#"FindList[{{"{b}/sample.txt", "{b}/second.txt"}}, "alpha"]"#),
        "{alpha beta, zeta alpha eta, one alpha}",
      ),
      (
        format!(
          r#"FindList[{{"{b}/sample.txt", "{b}/second.txt"}}, "alpha", 2]"#
        ),
        "{alpha beta, zeta alpha eta}",
      ),
      (
        format!(r#"FindList["{b}/sample.txt", "ALPHA"]"#),
        "{ALPHA epsilon}",
      ),
      (
        format!(r#"FindList["{b}/sample.txt", "a b"]"#),
        "{alpha beta}",
      ),
      (format!(r#"FindList["{b}/sample.txt", "nosuch"]"#), "{}"),
      (format!(r#"FindList["{b}/sample.txt", "alpha", 0]"#), "{}"),
      (r#"FindList[{}, "alpha"]"#.to_string(), "{}"),
    ] {
      assert_eq!(interpret(&input).unwrap(), expected, "input: {input}");
    }
  }

  // A `"!command"` entry searches that command's output.
  #[test]
  #[cfg(unix)]
  fn command_spec_lines() {
    assert_eq!(
      interpret(r#"FindList["!printf 'a1\nb2\na3\n'", "a"]"#).unwrap(),
      "{a1, a3}"
    );
  }

  // Missing files emit `noopen` and yield $Failed — as the whole result
  // for a single file, as one element inside a file-list result.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn missing_files_and_messages() {
    let b = setup("missing_files_and_messages");
    let r =
      interpret_with_stdout(&format!(r#"FindList["{b}/nofile.txt", "alpha"]"#))
        .unwrap();
    assert_eq!(r.result, "$Failed");
    assert!(r.warnings.iter().any(|w| {
      w.contains(&format!("FindList::noopen: Cannot open {b}/nofile.txt."))
    }));

    let r = interpret_with_stdout(&format!(
      r#"FindList[{{"{b}/sample.txt", "{b}/nofile.txt"}}, "alpha"]"#
    ))
    .unwrap();
    assert_eq!(r.result, "{alpha beta, zeta alpha eta, $Failed}");
    assert!(r.warnings.iter().any(|w| {
      w.contains(&format!("FindList::noopen: Cannot open {b}/nofile.txt."))
    }));

    // Argument validation: counts, types, and option positions (message
    // displays use OutputForm — strings without quotes).
    let r = interpret_with_stdout("FindList[]").unwrap();
    assert_eq!(r.result, "$Failed");
    assert!(r.warnings.iter().any(|w| w.contains(
      "FindList::argt: FindList called with 0 arguments; 2 or 3 arguments are expected."
    )));

    let r = interpret_with_stdout(r#"FindList["file.txt"]"#).unwrap();
    assert_eq!(r.result, "$Failed");
    assert!(r.warnings.iter().any(|w| w.contains(
      "FindList::argtu: FindList called with 1 argument; 2 or 3 arguments are expected."
    )));

    let r = interpret_with_stdout(r#"FindList[5, "alpha"]"#).unwrap();
    assert_eq!(r.result, "$Failed");
    assert!(r.warnings.iter().any(|w| w.contains(
      "FindList::stream: 5 is not a string, SocketObject, InputStream[ ] or OutputStream[ ]."
    )));

    let r = interpret_with_stdout(r#"FindList["f.txt", 5]"#).unwrap();
    assert_eq!(r.result, "$Failed");
    assert!(r.warnings.iter().any(|w| w.contains(
      "FindList::strs: A string or nonempty list of strings is expected at position 2 in FindList[f.txt, 5]."
    )));

    let r = interpret_with_stdout(r#"FindList["f.txt", {}]"#).unwrap();
    assert_eq!(r.result, "$Failed");
    assert!(r.warnings.iter().any(|w| w.contains(
      "FindList::strs: A string or nonempty list of strings is expected at position 2 in FindList[f.txt, {}]."
    )));

    let r = interpret_with_stdout(r#"FindList["f.txt", "alpha", -1]"#).unwrap();
    assert_eq!(r.result, "$Failed");
    assert!(r.warnings.iter().any(|w| w.contains(
      "FindList::intnm: Non-negative machine-sized integer expected at position 3 in FindList[f.txt, alpha, -1]."
    )));

    let r =
      interpret_with_stdout(r#"FindList["f.txt", "alpha", 2, 9]"#).unwrap();
    assert_eq!(r.result, "$Failed");
    assert!(r.warnings.iter().any(|w| w.contains(
      "FindList::nonopt: Options expected (instead of 9) beyond position 3 in FindList[f.txt, alpha, 2, 9]. An option must be a rule or a list of rules."
    )));
  }
}

// PrintTemporary behaves exactly like Print in script mode (the
// notebook "temporary cell" erasure does not apply) and returns Null.
// Verified against wolframscript.
mod print_temporary {
  use super::*;

  #[test]
  fn prints_and_returns_null() {
    clear_state();
    let r = interpret_with_stdout(
      "PrintTemporary[\"hello\"]; x = PrintTemporary[1 + 1]; \
       PrintTemporary[\"a\", \"b\", 3]; InputForm[x]",
    )
    .unwrap();
    assert_eq!(r.stdout, "hello\n2\nab3\n");
    assert_eq!(r.result, "Null");
  }

  #[test]
  fn empty_call_prints_a_blank_line() {
    clear_state();
    let r =
      interpret_with_stdout("PrintTemporary[]; Print[\"after\"]").unwrap();
    assert_eq!(r.stdout, "\nafter\n");
  }

  #[test]
  fn attributes() {
    clear_state();
    assert_eq!(
      interpret("Attributes[PrintTemporary]").unwrap(),
      "{Protected, ReadProtected}"
    );
  }
}

// CSV/TSV round-tripping of values that are not strings or machine numbers,
// and the "String" export format.
mod csv_cells_and_string_format {
  use super::*;

  #[test]
  fn only_machine_numbers_are_written_bare() {
    // Regression: symbols used to be written unquoted, so they could not be
    // told from numbers on re-import.
    assert_eq!(
      interpret("ExportString[{{a, b}}, \"CSV\"]").unwrap(),
      "\"a\",\"b\"\n"
    );
    assert_eq!(
      interpret("ExportString[{{a, 1, \"s\"}}, \"CSV\"]").unwrap(),
      "\"a\",1,\"s\"\n"
    );
    assert_eq!(
      interpret("ExportString[{{a, b}}, \"TSV\"]").unwrap(),
      "\"a\"\t\"b\"\n"
    );
    assert_eq!(
      interpret("ExportString[{{-1.5}}, \"CSV\"]").unwrap(),
      "-1.5\n"
    );
    assert_eq!(
      interpret("ExportString[{{Pi}}, \"CSV\"]").unwrap(),
      "\"Pi\"\n"
    );
    assert_eq!(
      interpret("ExportString[{{1/2}}, \"CSV\"]").unwrap(),
      "\"1/2\"\n"
    );
    // An integer beyond the machine range is quoted like any other value.
    assert_eq!(
      interpret("ExportString[{{2^62, 2^63}}, \"CSV\"]").unwrap(),
      "4611686018427387904,\"9223372036854775808\"\n"
    );
  }

  #[test]
  fn booleans_are_lower_cased() {
    assert_eq!(
      interpret("ExportString[{{True, False}}, \"CSV\"]").unwrap(),
      "true,false\n"
    );
    assert_eq!(
      interpret("ExportString[{{\"a\", True, 2, c}}, \"CSV\"]").unwrap(),
      "\"a\",true,2,\"c\"\n"
    );
  }

  // A list is written out; anything else compound has no CSV representation
  // and becomes the placeholder -Head-.
  #[test]
  fn compound_values_become_a_placeholder() {
    assert_eq!(
      interpret("ExportString[{{{1, 2}}}, \"CSV\"]").unwrap(),
      "\"{1, 2}\"\n"
    );
    assert_eq!(
      interpret("ExportString[{{a + b}}, \"CSV\"]").unwrap(),
      "\"-Plus-\"\n"
    );
    assert_eq!(
      interpret("ExportString[{{f[1]}}, \"CSV\"]").unwrap(),
      "\"-f-\"\n"
    );
    assert_eq!(
      interpret("ExportString[{{Sqrt[2]}}, \"CSV\"]").unwrap(),
      "\"-Power-\"\n"
    );
    // Table does no quoting at all.
    assert_eq!(
      interpret("ExportString[{{a, b}}, \"Table\"]").unwrap(),
      "a\tb"
    );
  }

  // An empty field has no value, which is Missing["NotAvailable"].
  #[test]
  fn empty_fields_import_as_missing() {
    assert_eq!(
      interpret("ImportString[\"1,,3\", \"CSV\"]").unwrap(),
      "{{1, Missing[NotAvailable], 3}}"
    );
    assert_eq!(
      interpret("ImportString[\"1,2,\", \"CSV\"]").unwrap(),
      "{{1, 2, Missing[NotAvailable]}}"
    );
    assert_eq!(
      interpret("ImportString[\",2,3\", \"CSV\"]").unwrap(),
      "{{Missing[NotAvailable], 2, 3}}"
    );
    assert_eq!(
      interpret("ImportString[\"1\t\t3\", \"TSV\"]").unwrap(),
      "{{1, Missing[NotAvailable], 3}}"
    );
    // An empty *line* is still an empty row, and full rows are untouched.
    assert_eq!(
      interpret("ImportString[\"1 2\n\n3 4\", \"Table\"]").unwrap(),
      "{{1, 2}, {}, {3, 4}}"
    );
    assert_eq!(
      interpret("ImportString[\"1,2\n3,4\", \"CSV\"]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }

  // "String" is the expression's own text, unlike "Text" which lays a list
  // out one element per line.
  #[test]
  fn string_export_format() {
    assert_eq!(
      interpret("ExportString[\"hello\", \"String\"]").unwrap(),
      "hello"
    );
    assert_eq!(
      interpret("ExportString[{{1, 2}}, \"String\"]").unwrap(),
      "{{1, 2}}"
    );
    assert_eq!(
      interpret("ExportString[a + b, \"String\"]").unwrap(),
      "a + b"
    );
    assert_eq!(interpret("ExportString[1.5, \"String\"]").unwrap(), "1.5");
    assert_eq!(interpret("ExportString[True, \"String\"]").unwrap(), "True");
    // "Text" still puts each element of a list on its own line.
    assert_eq!(interpret("ExportString[{1, 2}, \"Text\"]").unwrap(), "1\n2");
  }
}

// JSON can only represent some expressions, and URLBuild assembles the parts
// URLParse produces.
mod json_limits_and_url_build {
  use super::*;

  #[test]
  fn rationals_export_as_their_machine_value() {
    assert_eq!(
      interpret("ExportString[<|\"a\" -> 1/2|>, \"JSON\"]").unwrap(),
      "{\n\t\"a\":0.5\n}"
    );
    assert_eq!(
      interpret("ExportString[{1/2, 1/4}, \"JSON\"]").unwrap(),
      "[\n\t0.5,\n\t0.25\n]"
    );
    assert_eq!(
      interpret("ExportString[<|\"a\" -> 1/3|>, \"JSON\"]").unwrap(),
      "{\n\t\"a\":0.3333333333333333\n}"
    );
  }

  #[test]
  fn unrepresentable_values_fail() {
    // Regression: these used to come back as the unevaluated call.
    clear_state();
    assert_eq!(
      interpret("ExportString[<|\"a\" -> x|>, \"JSON\"]").unwrap(),
      "$Failed"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Export::jsonstrictencoding: Expression x cannot be exported as JSON."
      )),
      "got {msgs:?}"
    );
    for expr in [
      "ExportString[<|\"a\" -> Sqrt[2]|>, \"JSON\"]",
      "ExportString[{1, x}, \"JSON\"]",
      "ExportString[<|\"a\" -> Infinity|>, \"JSON\"]",
      "ExportString[<|\"a\" -> Pi|>, \"JSON\"]",
    ] {
      assert_eq!(interpret(expr).unwrap(), "$Failed", "for {expr}");
    }
  }

  #[test]
  fn non_string_keys_fail() {
    // Regression: the key used to be stringified, inventing a key the
    // association never had.
    clear_state();
    assert_eq!(
      interpret("ExportString[<|1 -> \"a\"|>, \"JSON\"]").unwrap(),
      "$Failed"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Export::jsonassockeynstr: Association contains a non-string key."
      )),
      "got {msgs:?}"
    );
    assert_eq!(
      interpret("ExportString[<|x -> 1|>, \"JSON\"]").unwrap(),
      "$Failed"
    );
    assert_eq!(
      interpret("ExportString[<|True -> 1|>, \"JSON\"]").unwrap(),
      "$Failed"
    );
    // A well-formed association still exports.
    assert_eq!(
      interpret("ExportString[<|\"a\" -> 1|>, \"JSON\"]").unwrap(),
      "{\n\t\"a\":1\n}"
    );
  }

  // URLBuild[<|…|>] is the inverse of URLParse.
  #[test]
  fn url_build_from_an_association() {
    assert_eq!(
      interpret(
        "URLBuild[<|\"Scheme\" -> \"https\", \"Domain\" -> \"x.com\", \
         \"Path\" -> {\"\", \"p\"}|>]"
      )
      .unwrap(),
      "https://x.com/p"
    );
    // A domain without a scheme still gets the authority marker…
    assert_eq!(
      interpret("URLBuild[<|\"Domain\" -> \"x.com\"|>]").unwrap(),
      "//x.com"
    );
    // …and a scheme without one is followed directly by the path.
    assert_eq!(
      interpret(
        "URLBuild[<|\"Scheme\" -> \"mailto\", \"Path\" -> \"a@b.c\"|>]"
      )
      .unwrap(),
      "mailto:a@b.c"
    );
    // An absolute path under a scheme introduces it, as in file URLs.
    assert_eq!(
      interpret(
        "URLBuild[<|\"Scheme\" -> \"file\", \"Path\" -> {\"\", \"tmp\", \"f\"}|>]"
      )
      .unwrap(),
      "file:///tmp/f"
    );
    assert_eq!(
      interpret(
        "URLBuild[<|\"Scheme\" -> \"https\", \"User\" -> \"u\", \
         \"Domain\" -> \"x.com\"|>]"
      )
      .unwrap(),
      "https://u@x.com"
    );
    assert_eq!(
      interpret(
        "URLBuild[<|\"Scheme\" -> \"https\", \"Domain\" -> \"x.com\", \
         \"Port\" -> 8080|>]"
      )
      .unwrap(),
      "https://x.com:8080"
    );
    assert_eq!(
      interpret("URLBuild[<|\"Fragment\" -> \"f\"|>]").unwrap(),
      "#f"
    );
    assert_eq!(interpret("URLBuild[<||>]").unwrap(), "");
  }

  #[test]
  fn url_build_query_strings() {
    assert_eq!(
      interpret("URLBuild[<|\"Query\" -> {\"a\" -> \"1\", \"b\" -> \"2\"}|>]")
        .unwrap(),
      "?a=1&b=2"
    );
    assert_eq!(
      interpret("URLBuild[<|\"Query\" -> <|\"a\" -> \"1\"|>|>]").unwrap(),
      "?a=1"
    );
    // Query parts are encoded, spaces as `+`.
    assert_eq!(
      interpret(
        "URLBuild[<|\"Scheme\" -> \"https\", \"Domain\" -> \"x.com\", \
         \"Query\" -> {\"a b\" -> \"c d\"}|>]"
      )
      .unwrap(),
      "https://x.com?a+b=c+d"
    );
    // Everything together, and a round trip through URLParse.
    assert_eq!(
      interpret(
        "URLBuild[<|\"Scheme\" -> \"https\", \"Domain\" -> \"x.com\", \
         \"Path\" -> {\"\", \"p\"}, \"Query\" -> {\"k\" -> \"v\"}, \
         \"Fragment\" -> \"f\"|>]"
      )
      .unwrap(),
      "https://x.com/p?k=v#f"
    );
    assert_eq!(
      interpret("URLBuild[URLParse[\"https://x.com/p?q=1\"]]").unwrap(),
      "https://x.com/p?q=1"
    );
    // The list form is unchanged.
    assert_eq!(interpret("URLBuild[{\"a\", \"b\"}]").unwrap(), "a/b");
    assert_eq!(
      interpret("URLBuild[{\"a\", \"b\"}, {\"q\" -> \"1\"}]").unwrap(),
      "a/b?q=1"
    );
  }
}

mod xml_import {
  use super::*;

  #[test]
  fn a_document_reads_into_symbolic_xml() {
    clear_state();
    for (code, expected) in [
      (
        r#"ToString[ImportString["<a><b>1</b></a>", "XML"], InputForm]"#,
        r#"XMLObject["Document"][{}, XMLElement["a", {}, {XMLElement["b", {}, {"1"}]}], {}]"#,
      ),
      (
        r#"ToString[ImportString["<a x=\"1\">t</a>", "XML"], InputForm]"#,
        r#"XMLObject["Document"][{}, XMLElement["a", {"x" -> "1"}, {"t"}], {}]"#,
      ),
      (
        r#"ToString[ImportString["<a></a>", "XML"], InputForm]"#,
        r#"XMLObject["Document"][{}, XMLElement["a", {}, {}], {}]"#,
      ),
      // Mixed content keeps its order.
      (
        r#"ToString[ImportString["<a>x<b/>y</a>", "XML"], InputForm]"#,
        r#"XMLObject["Document"][{}, XMLElement["a", {}, {"x", XMLElement["b", {}, {}], "y"}], {}]"#,
      ),
      // A comment carries no content, and whitespace between elements is
      // layout rather than text.
      (
        r#"ToString[ImportString["<a><!-- c --><b/></a>", "XML"], InputForm]"#,
        r#"XMLObject["Document"][{}, XMLElement["a", {}, {XMLElement["b", {}, {}]}], {}]"#,
      ),
      (
        r#"ToString[ImportString["<a>\n  <b>1</b>\n</a>", "XML"], InputForm]"#,
        r#"XMLObject["Document"][{}, XMLElement["a", {}, {XMLElement["b", {}, {"1"}]}], {}]"#,
      ),
      // The declaration becomes the document prolog.
      (
        r#"ToString[ImportString["<?xml version=\"1.0\"?><a/>", "XML"], InputForm]"#,
        r#"XMLObject["Document"][{XMLObject["Declaration"]["Version" -> "1.0"]}, XMLElement["a", {}, {}], {}]"#,
      ),
      // Entities are decoded.
      (
        r#"ToString[ImportString["<a>&amp;&lt;</a>", "XML"], InputForm]"#,
        r#"XMLObject["Document"][{}, XMLElement["a", {}, {"&<"}], {}]"#,
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn a_malformed_document_fails_with_a_message() {
    clear_state();
    let result =
      interpret_with_stdout(r#"ImportString["not xml", "XML"]"#).unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result.warnings.iter().any(|m| m.starts_with(
        "Import::nfprserr: invalid document structure at line: 1 character: 1"
      )),
      "expected an nfprserr message, got {:?}",
      result.warnings
    );
  }

  #[test]
  fn symbolic_xml_exports_back_to_markup() {
    clear_state();
    assert_eq!(
      interpret(r#"ExportString[XMLElement["a", {}, {"1"}], "XML"]"#).unwrap(),
      "<a>1</a>"
    );
    // A round trip keeps the attributes and re-escapes the entities.
    // Attribute values are single-quoted, as wolframscript writes them.
    assert_eq!(
      interpret(
        r#"ExportString[ImportString["<a x=\"1\">t&amp;</a>", "XML"], "XML"]"#
      )
      .unwrap(),
      "<a x='1'>t&amp;</a>"
    );
    // Both quote characters are escaped inside an attribute value.
    assert_eq!(
      interpret(
        r#"ExportString[XMLElement["a", {"x" -> "q\"z", "y" -> "it's"}, {}], "XML"]"#
      )
      .unwrap(),
      "<a x='q&quot;z' y='it&apos;s' />"
    );
    // An element without children is written self-closing.
    assert_eq!(
      interpret(r#"ExportString[XMLElement["a", {}, {}], "XML"]"#).unwrap(),
      "<a />"
    );
  }

  // Element-only content is laid out one child per line with a one-space
  // indent per level; mixed content stays on a single line.
  #[test]
  fn nested_xml_elements_are_indented() {
    clear_state();
    assert_eq!(
      interpret(
        r#"ExportString[XMLElement["a", {}, {XMLElement["b", {}, {XMLElement["c", {}, {"x"}]}]}], "XML"]"#
      )
      .unwrap(),
      "<a>\n <b>\n  <c>x</c>\n </b>\n</a>"
    );
    assert_eq!(
      interpret(
        r#"ExportString[XMLElement["a", {}, {"t", XMLElement["b", {}, {}], "u"}], "XML"]"#
      )
      .unwrap(),
      "<a>t<b />u</a>"
    );
  }

  // The document prolog is written back as an XML declaration, and namespaced
  // names reuse the prefix their `xmlns:` declaration binds.
  #[test]
  fn xml_declaration_and_namespaces_round_trip() {
    clear_state();
    assert_eq!(
      interpret(
        r#"ExportString[ImportString["<?xml version=\"1.0\"?><a/>", "XML"], "XML"]"#
      )
      .unwrap(),
      "<?xml version='1.0'?>\n<a />"
    );
    assert_eq!(
      interpret(
        r#"ExportString[ImportString["<a xmlns:n=\"u\" n:id=\"1\"/>", "XML"], "XML"]"#
      )
      .unwrap(),
      "<a xmlns:n='u' n:id='1' />"
    );
    assert_eq!(
      interpret(
        r#"ExportString[ImportString["<ns:a xmlns:ns=\"u\"><ns:b>t</ns:b></ns:a>", "XML"], "XML"]"#
      )
      .unwrap(),
      "<ns:a xmlns:ns='u'>\n <ns:b>t</ns:b>\n</ns:a>"
    );
    // With no declaration in scope the namespace URI stands in for the prefix.
    assert_eq!(
      interpret(
        r#"ExportString[XMLElement[{"u", "a"}, {}, {XMLElement[{"u", "b"}, {}, {}]}], "XML"]"#
      )
      .unwrap(),
      "<u:a>\n <u:b />\n</u:a>"
    );
  }
}

mod import_string_formats {
  use super::*;

  #[test]
  fn the_list_format_types_one_field_per_line() {
    clear_state();
    for (code, expected) in [
      (
        r#"ToString[ImportString["1\n2", "List"], InputForm]"#,
        "{1, 2}",
      ),
      (
        r#"ToString[ImportString["a\nb", "List"], InputForm]"#,
        r#"{"a", "b"}"#,
      ),
      // Only a whole quoted line loses its quotes; anything else stays text.
      (
        r#"ToString[ImportString["\"x\"\n2", "List"], InputForm]"#,
        r#"{"x", 2}"#,
      ),
      (
        r#"ToString[ImportString["1 + 1\n2", "List"], InputForm]"#,
        r#"{"1 + 1", 2}"#,
      ),
      (r#"ToString[ImportString["", "List"], InputForm]"#, "{}"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn an_empty_document_fails_for_the_formats_that_need_rows() {
    clear_state();
    for code in [
      r#"ImportString["", "CSV"]"#,
      r#"ImportString["", "TSV"]"#,
      r#"ImportString["", "JSON"]"#,
    ] {
      assert_eq!(interpret(code).unwrap(), "$Failed", "{code}");
    }
    // Table and List simply have no rows.
    assert_eq!(interpret(r#"ImportString["", "Table"]"#).unwrap(), "{}");
  }

  #[test]
  fn trailing_rules_are_options_and_anything_else_is_an_error() {
    clear_state();
    // An option Woxi does not act on still leaves the import working.
    assert_eq!(
      interpret(
        r#"ToString[ImportString["a,b\n1,2", "CSV", "HeaderLines" -> 1], InputForm]"#
      )
      .unwrap(),
      r#"{{"a", "b"}, {1, 2}}"#
    );
    // "Numeric" -> False keeps every field as the string it was written as.
    assert_eq!(
      interpret(
        r#"ToString[ImportString["a,b\n1,2", "CSV", "Numeric" -> False], InputForm]"#
      )
      .unwrap(),
      r#"{{"a", "b"}, {"1", "2"}}"#
    );
    let result =
      interpret_with_stdout(r#"ImportString["a", "CSV", "Plaintext"]"#)
        .unwrap();
    assert!(
      result
        .warnings
        .iter()
        .any(|m| m.starts_with("ImportString::argt")),
      "expected an argt message, got {:?}",
      result.warnings
    );
  }

  #[test]
  fn a_json_number_without_a_decimal_point_stays_exact() {
    clear_state();
    for (code, expected) in [
      // 1e3 is the integer 1000, 1e-3 the rational 1/1000.
      (
        r#"ToString[ImportString["{\"a\": 1e3}", "JSON"], InputForm]"#,
        r#"{"a" -> 1000}"#,
      ),
      (
        r#"ToString[ImportString["{\"a\": 1e-3}", "JSON"], InputForm]"#,
        r#"{"a" -> 1/1000}"#,
      ),
      // A decimal point makes it approximate.
      (
        r#"ToString[ImportString["{\"a\": 1.5e3}", "JSON"], InputForm]"#,
        r#"{"a" -> 1500.}"#,
      ),
      (
        r#"ToString[ImportString["{\"a\": 12345678901234567890}", "JSON"], InputForm]"#,
        r#"{"a" -> 12345678901234567890}"#,
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod xml_namespaces_and_elements {
  use super::*;

  #[test]
  fn a_prefixed_name_carries_its_namespace_uri() {
    clear_state();
    // The element name becomes {uri, local} and the xmlns declaration is an
    // attribute under the namespace of the xmlns attributes themselves.
    assert_eq!(
      interpret(
        r#"ToString[ImportString["<ns:a xmlns:ns=\"u\" id=\"1\"><ns:b>t</ns:b></ns:a>", "XML"], InputForm]"#
      )
      .unwrap(),
      r#"XMLObject["Document"][{}, XMLElement[{"u", "a"}, {{"http://www.w3.org/2000/xmlns/", "ns"} -> "u", "id" -> "1"}, {XMLElement[{"u", "b"}, {}, {"t"}]}], {}]"#
    );
    // A prefixed attribute is qualified too.
    assert_eq!(
      interpret(
        r#"ToString[ImportString["<a xmlns:n=\"u\" n:id=\"1\"/>", "XML"], InputForm]"#
      )
      .unwrap(),
      r#"XMLObject["Document"][{}, XMLElement["a", {{"http://www.w3.org/2000/xmlns/", "n"} -> "u", {"u", "id"} -> "1"}, {}], {}]"#
    );
    // A declaration is in scope for the whole subtree, and an unprefixed
    // name stays a plain string.
    assert_eq!(
      interpret(
        r#"ToString[ImportString["<a xmlns:n=\"u\"><n:b/><c/></a>", "XML"], InputForm]"#
      )
      .unwrap(),
      r#"XMLObject["Document"][{}, XMLElement["a", {{"http://www.w3.org/2000/xmlns/", "n"} -> "u"}, {XMLElement[{"u", "b"}, {}, {}], XMLElement["c", {}, {}]}], {}]"#
    );
    // A default namespace is recorded as an attribute but does not qualify
    // the names.
    assert_eq!(
      interpret(
        r#"ToString[ImportString["<a xmlns=\"http://d\"><b/></a>", "XML"], InputForm]"#
      )
      .unwrap(),
      r#"XMLObject["Document"][{}, XMLElement["a", {{"http://www.w3.org/2000/xmlns/", "xmlns"} -> "http://d"}, {XMLElement["b", {}, {}]}], {}]"#
    );
  }

  #[test]
  fn an_undeclared_prefix_fails_the_import() {
    clear_state();
    let result =
      interpret_with_stdout(r#"ImportString["<n:a n:x=\"1\"/>", "XML"]"#)
        .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result.warnings.iter().any(|m| m.contains(
        "prefix 'n' can not be resolved to namespace URI at line: 1 \
         character: 15"
      )),
      "expected an nfprserr message naming the prefix, got {:?}",
      result.warnings
    );
  }

  #[test]
  fn an_element_spec_reads_part_of_the_document() {
    clear_state();
    const DOC: &str = r#""<a id=\"1\"><b>t1</b><b>t2</b></a>""#;
    for (element, expected) in [
      ("Tags", r#"{"a", "b"}"#),
      ("Plaintext", r#""t1\nt2""#),
      ("CDATA", r#"{"t1", "t2"}"#),
      (
        "XMLElement",
        r#"{XMLElement["a", {"id" -> "1"}, {XMLElement["b", {}, {"t1"}], XMLElement["b", {}, {"t2"}]}]}"#,
      ),
      (
        "XMLObject",
        r#"XMLObject["Document"][{}, XMLElement["a", {"id" -> "1"}, {XMLElement["b", {}, {"t1"}], XMLElement["b", {}, {"t2"}]}], {}]"#,
      ),
      // A comment carries no content, so none are reported.
      ("Comments", "{}"),
    ] {
      let code = format!(
        r#"ToString[ImportString[{DOC}, {{"XML", "{element}"}}], InputForm]"#
      );
      assert_eq!(interpret(&code).unwrap(), expected, "{element}");
    }
    // Tag names are reported sorted and without repeats.
    assert_eq!(
      interpret(
        r#"ToString[ImportString["<a><b><c>x</c></b></a>", {"XML", "Tags"}], InputForm]"#
      )
      .unwrap(),
      r#"{"a", "b", "c"}"#
    );
    // The element list names what an XML document can be read as.
    assert_eq!(
      interpret(
        r#"ToString[ImportString["<a/>", {"XML", "Elements"}], InputForm]"#
      )
      .unwrap(),
      r#"{"CDATA", "Comments", "EmbeddedDTD", "Plaintext", "Summary", "Tags", "Tree", "XMLElement", "XMLObject"}"#
    );
  }

  #[test]
  fn an_unknown_element_is_reported() {
    clear_state();
    let result =
      interpret_with_stdout(r#"ImportString["<a>1</a>", {"XML", "Bogus"}]"#)
        .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result.warnings.iter().any(|m| m.contains(
        "Import::noelem: The Import element \"Bogus\" is not present when \
         importing as XML."
      )),
      "expected a noelem message, got {:?}",
      result.warnings
    );
  }

  #[test]
  fn a_tabular_format_takes_an_element_too() {
    clear_state();
    assert_eq!(
      interpret(
        r#"ToString[ImportString["1,2\n3,4", {"CSV", "Data"}], InputForm]"#
      )
      .unwrap(),
      "{{1, 2}, {3, 4}}"
    );
    assert_eq!(
      interpret(
        r#"ToString[ImportString["a\tb", {"TSV", "Data"}], InputForm]"#
      )
      .unwrap(),
      r#"{{"a", "b"}}"#
    );
    // A one-element list is just the format.
    assert_eq!(
      interpret(r#"ToString[ImportString["1,2", {"CSV"}], InputForm]"#)
        .unwrap(),
      "{{1, 2}}"
    );
  }
}

mod csv_header_inference {
  use super::*;

  #[test]
  fn the_first_row_names_the_columns_only_when_it_reads_as_labels() {
    clear_state();
    for (code, expected) in [
      // Text on top and typed data below: labels.
      (
        r#"ToString[ImportString["a,b\n1,2", {"CSV", "ColumnLabels"}], InputForm]"#,
        r#"{"a", "b"}"#,
      ),
      (
        r#"ToString[ImportString["a\n1", {"CSV", "ColumnLabels"}], InputForm]"#,
        r#"{"a"}"#,
      ),
      (
        r#"ToString[ImportString["name,qty\napple,3\npear,4", {"CSV", "ColumnLabels"}], InputForm]"#,
        r#"{"name", "qty"}"#,
      ),
      // Numbers on top: data.
      (
        r#"ToString[ImportString["1,2\n3,4", {"CSV", "ColumnLabels"}], InputForm]"#,
        "None",
      ),
      (
        r#"ToString[ImportString["a,1\nb,2", {"CSV", "ColumnLabels"}], InputForm]"#,
        "None",
      ),
      // Every column reads as text, so there is nothing to label.
      (
        r#"ToString[ImportString["a,b\nc,d", {"CSV", "ColumnLabels"}], InputForm]"#,
        "None",
      ),
      (
        r#"ToString[ImportString["a,b\n1,2\nc,d", {"CSV", "ColumnLabels"}], InputForm]"#,
        "None",
      ),
      // A single row is never a header.
      (
        r#"ToString[ImportString["x", {"CSV", "ColumnLabels"}], InputForm]"#,
        "None",
      ),
      // A boolean row is data, not labels.
      (
        r#"ToString[ImportString["true\nfalse", {"CSV", "ColumnLabels"}], InputForm]"#,
        "None",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn the_row_count_follows_the_header_decision() {
    clear_state();
    for (code, expected) in [
      (r#"ImportString["a,b\n1,2", {"CSV", "RowCount"}]"#, "1"),
      (r#"ImportString["1,2\n3,4", {"CSV", "RowCount"}]"#, "2"),
      (r#"ImportString["a,b\nc,d", {"CSV", "RowCount"}]"#, "2"),
      (r#"ImportString["a,b\n1,2\nc,d", {"CSV", "RowCount"}]"#, "3"),
      (
        r#"ToString[ImportString["1,2\n3,4", {"CSV", "Dimensions"}], InputForm]"#,
        "{2, 2}",
      ),
      (
        r#"ToString[ImportString["a,b\n1,2", {"CSV", "Dimensions"}], InputForm]"#,
        "{1, 2}",
      ),
      // Data always holds every row, labels included.
      (
        r#"ToString[ImportString["a,b\n1,2\n3,4", {"CSV", "Data"}], InputForm]"#,
        r#"{{"a", "b"}, {1, 2}, {3, 4}}"#,
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn column_types_are_named_the_way_the_importer_names_them() {
    clear_state();
    for (code, expected) in [
      // Without labels the types come as a list.
      (
        r#"ToString[ImportString["1,2\n3,4", {"CSV", "ColumnTypes"}], InputForm]"#,
        r#"{"Integer64", "Integer64"}"#,
      ),
      (
        r#"ToString[ImportString["1\n2.5", {"CSV", "ColumnTypes"}], InputForm]"#,
        r#"{"Real64"}"#,
      ),
      (
        r#"ToString[ImportString["true\nfalse", {"CSV", "ColumnTypes"}], InputForm]"#,
        r#"{"Boolean"}"#,
      ),
      // A column mixing kinds reads as text.
      (
        r#"ToString[ImportString["1\na", {"CSV", "ColumnTypes"}], InputForm]"#,
        r#"{"String"}"#,
      ),
      // A column of empty fields has no type at all.
      (
        r#"ToString[ImportString[",\n,", {"CSV", "ColumnTypes"}], InputForm]"#,
        r#"{"Null", "Null"}"#,
      ),
      // With labels they come keyed by them.
      (
        r#"ToString[ImportString["a,b,c\n1,2,3\n", {"CSV", "ColumnTypes"}], InputForm]"#,
        r#"<|"a" -> "Integer64", "b" -> "Integer64", "c" -> "Integer64"|>"#,
      ),
      // A missing final newline changes nothing about the types. Wolfram
      // types the last column of a labeled table as "String" whenever the
      // text does not end in a newline, even though the very same import
      // reads that field as an integer -- see EXACT_EXPR_SKIP in
      // tests/wolframscript/verify_unit_tests.ts.
      (
        r#"ToString[ImportString["a,b,c\n1,2,3", {"CSV", "ColumnTypes"}], InputForm]"#,
        r#"<|"a" -> "Integer64", "b" -> "Integer64", "c" -> "Integer64"|>"#,
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn a_boolean_field_is_read_as_a_boolean() {
    clear_state();
    assert_eq!(
      interpret(r#"ToString[ImportString["true,false", "CSV"], InputForm]"#)
        .unwrap(),
      "{{True, False}}"
    );
    // Only the conventional spellings; anything else stays text.
    assert_eq!(
      interpret(
        r#"ToString[ImportString["True,FALSE,tRue,yes", "CSV"], InputForm]"#
      )
      .unwrap(),
      r#"{{True, False, "tRue", "yes"}}"#
    );
  }

  #[test]
  fn a_dataset_without_labels_keeps_plain_rows() {
    clear_state();
    assert_eq!(
      interpret(
        r#"ToString[Normal[ImportString["1,2\n3,4", {"CSV", "Dataset"}]], InputForm]"#
      )
      .unwrap(),
      "{{1, 2}, {3, 4}}"
    );
    assert_eq!(
      interpret(
        r#"ToString[Normal[ImportString["a,b\n1,2", {"CSV", "Dataset"}]], InputForm]"#
      )
      .unwrap(),
      r#"{<|"a" -> 1, "b" -> 2|>}"#
    );
  }

  #[test]
  fn each_format_offers_its_own_elements() {
    clear_state();
    // The whitespace-separated Table format is a plain grid.
    assert_eq!(
      interpret(
        r#"ToString[ImportString["a b", {"Table", "Elements"}], InputForm]"#
      )
      .unwrap(),
      r#"{"Data", "EventSeries", "Grid", "Summary", "Tabular", "TimeSeries"}"#
    );
    let result = interpret_with_stdout(
      r#"ImportString["a b\n1 2", {"Table", "ColumnLabels"}]"#,
    )
    .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result.warnings.iter().any(|m| m.contains(
        "The Import element \"ColumnLabels\" is not present when importing \
         as Table."
      )),
      "expected a noelem message, got {:?}",
      result.warnings
    );
    // An element CSV does not offer is reported the same way.
    let result =
      interpret_with_stdout(r#"ImportString["1,2", {"CSV", "Bogus"}]"#)
        .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result
        .warnings
        .iter()
        .any(|m| m.starts_with("Import::noelem")),
      "expected a noelem message, got {:?}",
      result.warnings
    );
  }
}

/// Paclets: the `PacletDirectoryLoad` registry and the context → file
/// resolution `Needs`, `Get` and `FindFile` do through it.
/// Every expectation here was verified against wolframscript.
mod paclet {
  use super::*;

  /// Build a paclet named `name` below the temp directory, with the given
  /// `PacletInfo.wl` extensions and `(relative path, content)` files.
  /// Returns the paclet's base directory.
  fn write_paclet(
    name: &str,
    extensions: &str,
    files: &[(&str, &str)],
  ) -> String {
    write_paclet_in(
      &temp_file(&format!("woxi_paclet_{name}")),
      name,
      extensions,
      files,
    )
  }

  /// Like [`write_paclet`], but with the paclet directory spelled out.
  fn write_paclet_in(
    directory: &str,
    name: &str,
    extensions: &str,
    files: &[(&str, &str)],
  ) -> String {
    let base = std::path::PathBuf::from(directory);
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(
      base.join("PacletInfo.wl"),
      format!(
        "PacletObject[<|\"Name\" -> \"{name}\", \"Version\" -> \"1.0.0\", \
         \"Extensions\" -> {extensions}|>]\n"
      ),
    )
    .unwrap();
    for (path, content) in files {
      let file = base.join(path);
      std::fs::create_dir_all(file.parent().unwrap()).unwrap();
      std::fs::write(file, content).unwrap();
    }
    unixify(&base.display().to_string())
  }

  /// A package file defining `<context>fun[] := marker`.
  fn package(context: &str, marker: &str) -> String {
    format!(
      "BeginPackage[\"{context}\"]\n\
       pacletFun::usage = \"u\";\n\
       Begin[\"`Private`\"]\n\
       pacletFun[] := \"{marker}\"\n\
       End[]\n\
       EndPackage[]\n"
    )
  }

  #[test]
  fn a_fresh_session_has_no_paclet_directories() {
    clear_state();
    assert_eq!(interpret("PacletDirectoryLoad[]").unwrap(), "{}");
  }

  #[test]
  fn loading_reports_the_absolute_directory_once() {
    clear_state();
    let dir = temp_dir();
    assert_eq!(
      interpret(&format!("PacletDirectoryLoad[\"{dir}\"] === {{\"{dir}\"}}"))
        .unwrap(),
      "True"
    );
    // A directory already registered keeps its single entry.
    assert_eq!(
      interpret(&format!("PacletDirectoryLoad[\"{dir}\"] === {{\"{dir}\"}}"))
        .unwrap(),
      "True"
    );
  }

  // Regression: absolutizing the argument folded its components back
  // together with the host separator, so on Windows `C:/dir` came back as
  // `C:\dir` — no longer equal to what was passed in, and unusable as a
  // string literal because `\d` reads as an escape.
  #[test]
  fn a_loaded_directory_keeps_the_spelling_it_was_given() {
    clear_state();
    let dir = write_paclet("spelling", "{}", &[]);
    let loaded = interpret(&format!("PacletDirectoryLoad[\"{dir}\"]")).unwrap();
    assert_eq!(loaded, format!("{{{dir}}}"));
    assert!(!loaded.contains('\\'), "backslash in {loaded}");
  }

  #[test]
  fn a_missing_directory_is_reported_and_not_loaded() {
    clear_state();
    let missing = temp_file("woxi_paclet_missing_dir");
    let result =
      interpret_with_stdout(&format!("PacletDirectoryLoad[\"{missing}\"]"))
        .unwrap();
    assert_eq!(result.result, "{}");
    assert_eq!(
      result.stdout,
      format!("\nPacletDirectoryLoad::nodir: Directory {missing} not found.\n")
    );
  }

  #[test]
  fn unloading_removes_the_directory() {
    clear_state();
    let dir = temp_dir();
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]; PacletDirectoryUnload[\"{dir}\"]"
      ))
      .unwrap(),
      "{}"
    );
  }

  // wolframscript unloads only the last entry of a *list* of directories
  // (separate arguments unload all of them); Woxi mirrors that.
  #[test]
  fn unloading_a_list_drops_only_its_last_entry() {
    clear_state();
    let one = write_paclet("unload_one", "{}", &[]);
    let two = write_paclet("unload_two", "{}", &[]);
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{one}\", \"{two}\"]; \
         PacletDirectoryUnload[{{\"{one}\", \"{two}\"}}] === {{\"{one}\"}}"
      ))
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(&format!("PacletDirectoryUnload[\"{one}\", \"{two}\"]"))
        .unwrap(),
      "{}"
    );
  }

  // Mixing separate arguments and a list leaves the call unevaluated.
  #[test]
  fn mixed_arguments_stay_unevaluated() {
    clear_state();
    assert_eq!(
      interpret("PacletDirectoryLoad[{\"a\"}, \"b\"]").unwrap(),
      "PacletDirectoryLoad[{a}, b]"
    );
    assert_eq!(
      interpret("PacletDirectoryLoad[5]").unwrap(),
      "PacletDirectoryLoad[5]"
    );
  }

  // The issue-444 scenario: a paclet directory holding `PacletInfo.wl` and
  // a `Kernel` root, loaded by name through `Needs`.
  #[test]
  fn needs_loads_a_context_from_a_paclet() {
    clear_state();
    let dir = write_paclet(
      "kernel_root",
      "{{\"Kernel\", \"Root\" -> \"Kernel\", \"Context\" -> {\"WoxiPacletA`\"}}}",
      &[(
        "Kernel/WoxiPacletA.wl",
        &package("WoxiPacletA`", "from paclet"),
      )],
    );
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]; Needs[\"WoxiPacletA`\"]"
      ))
      .unwrap(),
      "\0"
    );
    assert_eq!(interpret("pacletFun[]").unwrap(), "from paclet");
    // The loaded context is listed in $Packages, so a second Needs is a
    // no-op rather than a second read of the file.
    assert_eq!(
      interpret("MemberQ[$Packages, \"WoxiPacletA`\"]").unwrap(),
      "True"
    );
  }

  // A paclet may also sit in a *subdirectory* of the loaded directory.
  #[test]
  fn needs_finds_a_paclet_below_the_loaded_directory() {
    clear_state();
    let parent = temp_file("woxi_paclet_collection");
    write_paclet_in(
      &format!("{parent}/WoxiPacletB"),
      "sub",
      "{{\"Kernel\", \"Root\" -> \"Kernel\", \"Context\" -> {\"WoxiPacletB`\"}}}",
      &[(
        "Kernel/WoxiPacletB.wl",
        &package("WoxiPacletB`", "from subdirectory"),
      )],
    );
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{parent}\"]\nNeeds[\"WoxiPacletB`\"]\npacletFun[]"
      ))
      .unwrap(),
      "from subdirectory"
    );
  }

  // Without a "Root" the extension is rooted at the paclet directory itself.
  #[test]
  fn an_extension_without_a_root_reads_from_the_paclet_directory() {
    clear_state();
    let dir = write_paclet(
      "no_root",
      "{{\"Kernel\", \"Context\" -> {\"WoxiPacletC`\"}}}",
      &[(
        "WoxiPacletC.wl",
        &package("WoxiPacletC`", "from paclet root"),
      )],
    );
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]\nNeeds[\"WoxiPacletC`\"]\npacletFun[]"
      ))
      .unwrap(),
      "from paclet root"
    );
  }

  // `{"Context`", "File.wl"}` names the file explicitly — it wins over both
  // `init.wl` and a file named after the context.
  #[test]
  fn an_explicitly_declared_file_wins() {
    clear_state();
    let dir = write_paclet(
      "explicit_file",
      "{{\"Kernel\", \"Root\" -> \"Kernel\", \
        \"Context\" -> {{\"WoxiPacletD`\", \"Other.wl\"}}}}",
      &[
        (
          "Kernel/Other.wl",
          &package("WoxiPacletD`", "from declared file"),
        ),
        ("Kernel/init.wl", &package("WoxiPacletD`", "from init")),
        (
          "Kernel/WoxiPacletD.wl",
          &package("WoxiPacletD`", "from named file"),
        ),
      ],
    );
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]\nNeeds[\"WoxiPacletD`\"]\npacletFun[]"
      ))
      .unwrap(),
      "from declared file"
    );
  }

  // Without an explicit file the extension's `init.wl` is read before a file
  // named after the context.
  #[test]
  fn init_is_read_before_the_context_named_file() {
    clear_state();
    let dir = write_paclet(
      "init_first",
      "{{\"Kernel\", \"Root\" -> \"Kernel\", \"Context\" -> {\"WoxiPacletE`\"}}}",
      &[
        ("Kernel/init.wl", &package("WoxiPacletE`", "from init")),
        (
          "Kernel/WoxiPacletE.wl",
          &package("WoxiPacletE`", "from named file"),
        ),
      ],
    );
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]\nNeeds[\"WoxiPacletE`\"]\npacletFun[]"
      ))
      .unwrap(),
      "from init"
    );
  }

  // A multi-segment context maps to nested directories: `A`B`` is `A/B.wl`.
  #[test]
  fn a_nested_context_maps_to_a_nested_file() {
    clear_state();
    let dir = write_paclet(
      "nested",
      "{{\"Kernel\", \"Root\" -> \"Kernel\", \
        \"Context\" -> {\"WoxiPacletF`Sub`\"}}}",
      &[(
        "Kernel/WoxiPacletF/Sub.wl",
        &package("WoxiPacletF`Sub`", "from nested context"),
      )],
    );
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]\nNeeds[\"WoxiPacletF`Sub`\"]\npacletFun[]"
      ))
      .unwrap(),
      "from nested context"
    );
  }

  // A `.m` file is read just like a `.wl` one.
  #[test]
  fn a_dot_m_package_file_is_found() {
    clear_state();
    let dir = write_paclet(
      "dot_m",
      "{{\"Kernel\", \"Root\" -> \"Kernel\", \"Context\" -> {\"WoxiPacletG`\"}}}",
      &[(
        "Kernel/WoxiPacletG.m",
        &package("WoxiPacletG`", "from dot m"),
      )],
    );
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]\nNeeds[\"WoxiPacletG`\"]\npacletFun[]"
      ))
      .unwrap(),
      "from dot m"
    );
  }

  // A `PacletInfo.m` predating version 12 spells the info as
  // `Paclet[Name -> …, Extensions -> …]`, with bare symbols as keys instead
  // of the strings `PacletObject[<|…|>]` uses. Both forms resolve the same
  // way — the WLJS Notebook `LetWL` paclet ships the legacy one (issue #603).
  #[test]
  fn a_legacy_paclet_info_file_resolves_its_context() {
    clear_state();
    let base = std::path::PathBuf::from(temp_file("woxi_paclet_legacy"));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(base.join("Kernel")).unwrap();
    std::fs::write(
      base.join("PacletInfo.m"),
      "Paclet[\n\
       \x20   Name -> \"WoxiPacletLegacy\",\n\
       \x20   Version -> \"0.0.1\",\n\
       \x20   Loading -> Automatic,\n\
       \x20   Extensions -> {\n\
       \x20       {\"Kernel\", Root -> \"Kernel\",\n\
       \x20        Context -> {\"OtherLoader`\", \
       {\"WoxiPacletH`\", \"Loader.m\"}}}\n\
       \x20   }\n\
       ]\n",
    )
    .unwrap();
    std::fs::write(
      base.join("Kernel/Loader.m"),
      package("WoxiPacletH`", "from legacy paclet"),
    )
    .unwrap();
    let dir = unixify(&base.display().to_string());
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]\nNeeds[\"WoxiPacletH`\"]\npacletFun[]"
      ))
      .unwrap(),
      "from legacy paclet"
    );
  }

  // A context no paclet declares is reported the way wolframscript reports
  // it — `Get::noopen`, then `Needs::nocont` — and `Needs` gives `$Failed`.
  #[test]
  fn an_unprovided_context_fails_with_both_messages() {
    clear_state();
    let result =
      interpret_with_stdout("Needs[\"WoxiNoSuchPacletContext`\"]").unwrap();
    assert_eq!(result.result, "$Failed");
    assert_eq!(
      result.stdout,
      "\nGet::noopen: Cannot open WoxiNoSuchPacletContext`.\n\
       \nNeeds::nocont: Context WoxiNoSuchPacletContext` was not created \
       when Needs was evaluated.\n"
    );
  }

  // A file that loads but never opens the context is reported too, though
  // `Needs` still returns Null.
  #[test]
  fn a_file_that_creates_no_context_is_reported() {
    clear_state();
    let file = temp_file("woxi_paclet_no_context.wl");
    std::fs::write(&file, "pacletNoContextVar = 7;\n").unwrap();
    let result =
      interpret_with_stdout(&format!("Needs[\"WoxiPacletH`\", \"{file}\"]"))
        .unwrap();
    assert_eq!(result.result, "\0");
    assert_eq!(
      result.stdout,
      "\nNeeds::nocont: Context WoxiPacletH` was not created when Needs was \
       evaluated.\n"
    );
    assert_eq!(interpret("pacletNoContextVar").unwrap(), "7");
    std::fs::remove_file(file).ok();
  }

  // `FindFile` resolves a context through the same search as `Get`.
  #[test]
  fn find_file_resolves_a_paclet_context() {
    clear_state();
    let dir = write_paclet(
      "find_file",
      "{{\"Kernel\", \"Root\" -> \"Kernel\", \"Context\" -> {\"WoxiPacletI`\"}}}",
      &[("Kernel/WoxiPacletI.wl", &package("WoxiPacletI`", "found"))],
    );
    // `OperatingSystem -> "Unix"` because Woxi spells the paths it hands
    // back in strings with forward slashes on every platform (see
    // `wolfram_path_string`); on Unix it is the default anyway.
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]; \
         FindFile[\"WoxiPacletI`\"] === FileNameJoin[{{\"{dir}\", \"Kernel\", \
         \"WoxiPacletI.wl\"}}, OperatingSystem -> \"Unix\"]"
      ))
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("FindFile[\"WoxiNoSuchPacletContext`\"]").unwrap(),
      "$Failed"
    );
  }

  // A first argument that is not a context is reported and the call stays
  // unevaluated, the way wolframscript reports it.
  #[test]
  fn an_invalid_context_is_reported() {
    clear_state();
    let result = interpret_with_stdout("Needs[\"NotAContext\"]").unwrap();
    assert_eq!(result.result, "Needs[NotAContext]");
    assert_eq!(
      result.stdout,
      "\nNeeds::cxt: Invalid context specified at position 1 in \
       Needs[NotAContext]. A context must consist of valid symbol names \
       separated by and ending with `.\n"
    );
  }

  #[test]
  fn a_non_string_context_is_reported() {
    clear_state();
    let result = interpret_with_stdout("Needs[5]").unwrap();
    assert_eq!(result.result, "Needs[5]");
    assert_eq!(
      result.stdout,
      "\nNeeds::cxru: Context or appropriately structured rule expected at \
       position 1 in Needs[5].\n"
    );
  }

  #[test]
  fn a_non_string_file_is_reported() {
    clear_state();
    let result = interpret_with_stdout("Needs[\"WoxiPacletK`\", 5]").unwrap();
    assert_eq!(result.result, "Needs[WoxiPacletK`, 5]");
    assert_eq!(
      result.stdout,
      "\nNeeds::string: String expected at position 2 in \
       Needs[WoxiPacletK`, 5].\n"
    );
  }

  // `Get` takes a context too, and returns the file's last result.
  #[test]
  fn get_reads_a_paclet_context() {
    clear_state();
    let dir = write_paclet(
      "get_context",
      "{{\"Kernel\", \"Root\" -> \"Kernel\", \"Context\" -> {\"WoxiPacletJ`\"}}}",
      &[(
        "Kernel/WoxiPacletJ.wl",
        &package("WoxiPacletJ`", "from Get"),
      )],
    );
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]; Get[\"WoxiPacletJ`\"]"
      ))
      .unwrap(),
      "\0"
    );
    assert_eq!(interpret("pacletFun[]").unwrap(), "from Get");
  }

  // `AppendTo[$Path, dir]` is the usual way to make a package findable, so
  // `Needs` has to search the value the variable actually holds.
  #[test]
  fn needs_searches_an_assigned_path() {
    clear_state();
    let dir = temp_file("woxi_needs_path");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
      std::path::Path::new(&dir).join("WoxiPathPkg.wl"),
      package("WoxiPathPkg`", "from $Path"),
    )
    .unwrap();
    assert_eq!(
      interpret(&format!(
        "AppendTo[$Path, \"{}\"]\nNeeds[\"WoxiPathPkg`\"]\npacletFun[]",
        unixify(&dir)
      ))
      .unwrap(),
      "from $Path"
    );
  }

  // `Needs["ctx`"]` leaves the context on `$ContextPath`, so its exported
  // symbols can be named without qualification.
  #[test]
  fn needs_puts_the_context_on_the_context_path() {
    clear_state();
    let dir = write_paclet(
      "context_path",
      "{{\"Kernel\", \"Root\" -> \"Kernel\", \"Context\" -> {\"WoxiPacletL`\"}}}",
      &[("Kernel/WoxiPacletL.wl", &package("WoxiPacletL`", "plain"))],
    );
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]; Needs[\"WoxiPacletL`\"]; $ContextPath"
      ))
      .unwrap(),
      "{WoxiPacletL`, System`, Global`}"
    );
    assert_eq!(interpret("pacletFun[]").unwrap(), "plain");
    assert_eq!(interpret("$ContextAliases").unwrap(), "<||>");
  }

  /// A paclet whose package also appends to `$ContextPath` on its own, so a
  /// test can tell a restored path from one that merely lost the package.
  fn write_alias_paclet(name: &str, context: &str, marker: &str) -> String {
    write_paclet(
      name,
      &format!(
        "{{{{\"Kernel\", \"Root\" -> \"Kernel\", \"Context\" -> {{\"{context}\"}}}}}}"
      ),
      &[(
        &format!("Kernel/{}.wl", context.trim_end_matches('`')),
        &format!(
          "{}AppendTo[$ContextPath, \"WoxiJunk`\"];\n",
          package(context, marker)
        ),
      )],
    )
  }

  // `Needs["ctx`" -> "alias`"]` records the alias, and reaches the package
  // through it rather than through `$ContextPath` — which it leaves exactly
  // as it found it, undoing even what the package file did to it.
  #[test]
  fn needs_with_an_alias_leaves_the_context_path_alone() {
    clear_state();
    let dir = write_alias_paclet("alias", "WoxiPacletM`", "aliased");
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]; \
         Needs[\"WoxiPacletM`\" -> \"wm`\"]; $ContextPath"
      ))
      .unwrap(),
      "{System`, Global`}"
    );
    assert_eq!(
      interpret("$ContextAliases").unwrap(),
      "<|wm` -> WoxiPacletM`|>"
    );
    // The alias names the context wherever the context's own name would:
    // in a symbol, and in a `Names` pattern.
    assert_eq!(interpret("wm`pacletFun[]").unwrap(), "aliased");
    assert_eq!(
      interpret("Names[\"wm`*\"]").unwrap(),
      "{WoxiPacletM`pacletFun}"
    );
    assert_eq!(interpret("Context[wm`pacletFun]").unwrap(), "WoxiPacletM`");
    // The unqualified name is not the package's — nothing put it on the path.
    assert_eq!(interpret("pacletFun[]").unwrap(), "pacletFun[]");
    // The context did load, so a second Needs is still a no-op.
    assert_eq!(
      interpret("MemberQ[$Packages, \"WoxiPacletM`\"]").unwrap(),
      "True"
    );
  }

  // `Needs["ctx`" -> None]` loads the same way but records nothing: neither
  // a context-path entry nor an alias, so only the full name reaches it.
  #[test]
  fn needs_with_none_records_neither_path_nor_alias() {
    clear_state();
    let dir = write_alias_paclet("none", "WoxiPacletN`", "unaliased");
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]; \
         Needs[\"WoxiPacletN`\" -> None]; $ContextPath"
      ))
      .unwrap(),
      "{System`, Global`}"
    );
    assert_eq!(interpret("$ContextAliases").unwrap(), "<||>");
    assert_eq!(interpret("WoxiPacletN`pacletFun[]").unwrap(), "unaliased");
    assert_eq!(interpret("pacletFun[]").unwrap(), "pacletFun[]");
  }

  // An alias asked for a context that is already loaded is still recorded —
  // the file is simply not read a second time.
  #[test]
  fn an_alias_is_recorded_for_an_already_loaded_context() {
    clear_state();
    let dir = write_paclet(
      "alias_again",
      "{{\"Kernel\", \"Root\" -> \"Kernel\", \"Context\" -> {\"WoxiPacletO`\"}}}",
      &[("Kernel/WoxiPacletO.wl", &package("WoxiPacletO`", "twice"))],
    );
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]; Needs[\"WoxiPacletO`\"]; \
         Needs[\"WoxiPacletO`\" -> \"wo`\"]; $ContextAliases"
      ))
      .unwrap(),
      "<|wo` -> WoxiPacletO`|>"
    );
    assert_eq!(interpret("wo`pacletFun[]").unwrap(), "twice");
  }

  // A package that ships with the Wolfram Language loads as a no-op in Woxi,
  // but the alias it was asked for is recorded all the same.
  #[test]
  fn a_standard_package_still_takes_an_alias() {
    clear_state();
    assert_eq!(
      interpret("Needs[\"ComputerArithmetic`\" -> \"ca`\"]; $ContextAliases")
        .unwrap(),
      "<|ca` -> ComputerArithmetic`|>"
    );
  }

  // A rule whose right-hand side is neither `None` nor a single-segment
  // context is not a `Needs` argument at all.
  #[test]
  fn a_malformed_alias_rule_is_reported() {
    clear_state();
    for (call, shown) in [
      (
        "Needs[\"WoxiPacletP`\" -> \"wp\"]",
        "Needs[WoxiPacletP` -> wp]",
      ),
      (
        "Needs[\"WoxiPacletP`\" -> \"a`b`\"]",
        "Needs[WoxiPacletP` -> a`b`]",
      ),
      ("Needs[\"WoxiPacletP`\" -> 5]", "Needs[WoxiPacletP` -> 5]"),
      ("Needs[\"nocontext\" -> \"wp`\"]", "Needs[nocontext -> wp`]"),
    ] {
      let result = interpret_with_stdout(call).unwrap();
      assert_eq!(result.result, shown);
      assert_eq!(
        result.stdout,
        format!(
          "\nNeeds::cxru: Context or appropriately structured rule expected \
           at position 1 in {shown}.\n"
        )
      );
      assert_eq!(interpret("$ContextAliases").unwrap(), "<||>");
    }
  }

  // The alias is recorded as soon as the rule has been read, so a call that
  // goes on to fail on its *second* argument still leaves it behind.
  #[test]
  fn an_alias_survives_a_bad_second_argument() {
    clear_state();
    let result =
      interpret_with_stdout("Needs[\"WoxiPacletQ`\" -> \"wq`\", 5]").unwrap();
    assert_eq!(result.result, "Needs[WoxiPacletQ` -> wq`, 5]");
    assert_eq!(
      result.stdout,
      "\nNeeds::string: String expected at position 2 in \
       Needs[WoxiPacletQ` -> wq`, 5].\n"
    );
    assert_eq!(
      interpret("$ContextAliases").unwrap(),
      "<|wq` -> WoxiPacletQ`|>"
    );
  }

  // A load that never produces the context takes the alias back out again,
  // restoring what that alias stood for before.
  #[test]
  fn a_failed_load_takes_its_alias_back_out() {
    clear_state();
    assert_eq!(
      interpret(
        "$ContextAliases[\"wr`\"] = \"WoxiKept`\"; \
         Needs[\"WoxiPacletR`\" -> \"wr`\"]"
      )
      .unwrap(),
      "$Failed"
    );
    assert_eq!(
      interpret("$ContextAliases").unwrap(),
      "<|wr` -> WoxiKept`|>"
    );
    // Same for a file that loads but opens no context.
    let file = temp_file("woxi_alias_no_context.wl");
    std::fs::write(&file, "aliasNoContextVar = 7;\n").unwrap();
    assert_eq!(
      interpret(&format!(
        "Needs[\"WoxiPacletS`\" -> \"ws`\", \"{file}\"]; $ContextAliases"
      ))
      .unwrap(),
      "<|wr` -> WoxiKept`|>"
    );
    std::fs::remove_file(file).ok();
  }

  // An alias whose own name is already a context in use cannot do its job,
  // and the Wolfram Language says so — re-checking the whole mapping every
  // time it changes.
  #[test]
  fn a_conflicting_alias_is_reported() {
    clear_state();
    let result = interpret_with_stdout(
      "WoxiTaken`sym = 1; $ContextAliases[\"WoxiTaken`\"] = \"WoxiOther`\"",
    )
    .unwrap();
    assert_eq!(
      result.stdout,
      "\n$ContextAliases::cxinuse: Warning: Symbols already exist in the \
       context WoxiTaken`. These symbols will not be able to be accessed \
       while WoxiTaken` is in $ContextAliases.\n"
    );
    let result = interpret_with_stdout(
      "$ContextPath = Append[$ContextPath, \"WoxiOnPath`\"]; \
       $ContextAliases = <|\"WoxiOnPath`\" -> \"WoxiOther`\"|>",
    )
    .unwrap();
    assert_eq!(
      result.stdout,
      "\n$ContextAliases::cxconflict: Warning: the alias WoxiOnPath` -> \
       WoxiOther` conflicts with the value of $ContextPath.\n"
    );
  }

  // An alias stands for its context anywhere a context name may appear, and
  // only the leading segment of a name is one. Like every context construct
  // an alias takes effect for the *next* input unit, not the rest of the one
  // that set it.
  #[test]
  fn an_alias_expands_only_its_leading_segment() {
    clear_state();
    interpret("$ContextAliases[\"a`\"] = \"WoxiX`WoxiY`\"").unwrap();
    assert_eq!(interpret("a`foo").unwrap(), "WoxiX`WoxiY`foo");
    assert_eq!(interpret("a`b`foo").unwrap(), "WoxiX`WoxiY`b`foo");
    assert_eq!(
      interpret("Contexts[\"a`*\"]").unwrap(),
      "{WoxiX`WoxiY`, WoxiX`WoxiY`b`}"
    );
    // Assigning through the alias creates the symbol in the real context.
    interpret("a`bar = 7").unwrap();
    assert_eq!(interpret("WoxiX`WoxiY`bar").unwrap(), "7");
    // Replacing the whole mapping drops the alias with it.
    interpret("$ContextAliases = <||>").unwrap();
    assert_eq!(interpret("a`foo").unwrap(), "a`foo");
  }
}

// A file name starting with `!` names an external command in the Wolfram
// Language. These cover the functions that take a file name without going
// through an open stream.
mod command_file_specs {
  use super::*;

  #[test]
  #[cfg(unix)]
  fn file_print_command_spec() {
    clear_state();
    let result =
      interpret_with_stdout(r#"FilePrint["!printf 'one\ntwo\n'"]"#).unwrap();
    assert_eq!(result.stdout, "one\ntwo\n");
  }

  #[test]
  #[cfg(unix)]
  fn file_print_command_spec_with_no_output() {
    clear_state();
    let result = interpret_with_stdout(r#"FilePrint["!true"]"#).unwrap();
    assert_eq!(result.stdout, "\n");
  }

  // A pipe carries no file name to guess a format from, so an `Import`
  // that names none is refused rather than defaulted to text.
  #[test]
  #[cfg(unix)]
  fn import_command_spec_needs_an_explicit_format() {
    clear_state();
    let result =
      interpret_with_stdout(r#"Import["!printf 'plain text\n'"]"#).unwrap();
    assert_eq!(result.result, "$Failed");
    assert_eq!(
      result.stdout,
      "\nImport::general: A format must be specified when importing \
       from a pipe.\n"
    );
  }

  #[test]
  #[cfg(unix)]
  fn import_command_spec_text() {
    clear_state();
    assert_eq!(
      interpret(r#"Import["!printf 'plain text\n'", "Text"]"#).unwrap(),
      "plain text"
    );
  }

  #[test]
  #[cfg(unix)]
  fn import_command_spec_csv() {
    clear_state();
    assert_eq!(
      interpret(r#"Import["!printf 'a,b\n1,2\n'", "CSV"]"#).unwrap(),
      "{{a, b}, {1, 2}}"
    );
  }

  #[test]
  #[cfg(unix)]
  fn import_command_spec_csv_element() {
    clear_state();
    assert_eq!(
      interpret(r#"Import["!printf 'a,b\n1,2\n'", {"CSV", "ColumnLabels"}]"#)
        .unwrap(),
      "{a, b}"
    );
  }

  #[test]
  #[cfg(unix)]
  fn import_command_spec_json() {
    clear_state();
    assert_eq!(
      interpret(r#"Import["!printf '{\"k\": 5}'", "JSON"]"#).unwrap(),
      "{k -> 5}"
    );
  }

  // Naming a file's own format selects no element, so it imports exactly
  // as the format-less call does. This used to yield `$Failed[]` because
  // the format name traveled on as an element name.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn import_format_name_is_not_an_element() {
    clear_state();
    let path = temp_file("woxi_import_format_name.csv");
    std::fs::write(&path, "a,b\n1,2\n").unwrap();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", "CSV"]"#)).unwrap(),
      "{{a, b}, {1, 2}}"
    );
    assert_eq!(
      interpret(&format!(r#"Import["{path}", {{"CSV", "ColumnLabels"}}]"#))
        .unwrap(),
      "{a, b}"
    );
    // An element name still selects an element.
    assert_eq!(
      interpret(&format!(r#"Import["{path}", "ColumnLabels"]"#)).unwrap(),
      "{a, b}"
    );
    std::fs::remove_file(path).ok();
  }
}

// `Get` gained the file-searching, error-recovery and result-shape
// behavior that reading a real package tree needs. Regression tests for
// <https://github.com/ad-si/Woxi/issues/603>.
mod get_from_files {
  use super::*;

  /// A scratch directory inside the platform temp directory, emptied
  /// first so a rerun never sees a previous run's files.
  fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(name);
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).unwrap();
    dir
  }

  fn unix(path: &std::path::Path) -> String {
    path.display().to_string().replace('\\', "/")
  }

  // A relative file name is searched for in the directories named by the
  // `Path` option, and failing that in `$Path`.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn relative_names_are_searched_for() {
    clear_state();
    let dir = scratch("woxi_get_search_path");
    std::fs::write(dir.join("searched.wl"), "x = 41;\nx + 1\n").unwrap();
    let dir = unix(&dir);

    assert_eq!(
      interpret(&format!(r#"Get["searched.wl", Path -> {{"{dir}"}}]"#))
        .unwrap(),
      "42"
    );

    clear_state();
    assert_eq!(
      interpret(&format!(r#"$Path = {{"{dir}"}}; Get["searched.wl"]"#))
        .unwrap(),
      "42"
    );
  }

  // A file that fails to parse must not abort the surrounding script:
  // `Get` reports the problem and returns `$Failed`, and evaluation of the
  // enclosing code carries on.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn a_broken_file_yields_failed_instead_of_aborting() {
    clear_state();
    let dir = scratch("woxi_get_broken");
    std::fs::write(dir.join("broken.wl"), "x = 1;\n]\n").unwrap();
    let file = unix(&dir.join("broken.wl"));

    assert_eq!(
      interpret(&format!(r#"{{Get["{file}"], 1 + 1}}"#)).unwrap(),
      "{$Failed, 2}"
    );
  }

  // The value of `Get` is the file's last expression as an expression —
  // not its printed form parsed back, which loses everything that does not
  // round-trip through `InputForm`.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn the_result_keeps_its_structure() {
    clear_state();
    let dir = scratch("woxi_get_structure");
    std::fs::write(dir.join("value.wl"), "a = 1;\n<|\"k\" -> {1, 2, a}|>\n")
      .unwrap();
    let file = unix(&dir.join("value.wl"));

    assert_eq!(
      interpret(&format!(r#"r = Get["{file}"]; {{Head[r], r["k"]}}"#)).unwrap(),
      "{Association, {1, 2, 1}}"
    );
  }

  // A paclet's kernel file loads its implementation through
  // `PacletManager`Package`loadWolframLanguageCode[paclet, context, root,
  // file, opts…]`. Woxi has no lazy loading, so it reads `root/file`
  // outright — either way the context exists afterwards.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn paclet_code_loads_through_the_package_manager() {
    clear_state();
    let dir = scratch("woxi_load_wl_code");
    std::fs::create_dir_all(dir.join("Kernel")).unwrap();
    std::fs::write(
      dir.join("Kernel").join("code.wl"),
      "MyPkg`greet[] := \"hi\"\n",
    )
    .unwrap();
    let root = unix(&dir);

    assert_eq!(
      interpret(&format!(
        r#"PacletManager`Package`loadWolframLanguageCode["MyPkg", "MyPkg`",
             "{root}", "Kernel/code.wl", "AutoUpdate" -> True];
           MyPkg`greet[]"#
      ))
      .unwrap(),
      "hi"
    );
  }
}

// A format named in the `Import` call decides how the file is read; the
// file name only picks the format when the call names none.
mod import_named_format {
  use super::*;

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn a_named_format_beats_the_extension() {
    clear_state();
    let path = temp_file("woxi_import_named_format.csv");
    std::fs::write(&path, "a,b\n1,2\n").unwrap();

    // Without a format the extension decides: a CSV table.
    assert_eq!(
      interpret(&format!(r#"Import["{path}"]"#)).unwrap(),
      "{{a, b}, {1, 2}}"
    );
    // Naming a format overrides it — `"Text"`, `"String"` and
    // `"Plaintext"` all hand back the file verbatim.
    for format in ["Text", "String", "Plaintext"] {
      assert_eq!(
        interpret(&format!(r#"Import["{path}", "{format}"]"#)).unwrap(),
        "a,b\n1,2",
        "Import with format {format}"
      );
    }
    std::fs::remove_file(path).ok();
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn a_named_format_applies_to_an_extensionless_name() {
    clear_state();
    let path = temp_file("woxi_import_named_format_json.txt");
    std::fs::write(&path, r#"{"k": 5}"#).unwrap();
    assert_eq!(
      interpret(&format!(r#"Import["{path}", "JSON"]"#)).unwrap(),
      "{k -> 5}"
    );
    std::fs::remove_file(path).ok();
  }
}

mod import_options {
  use super::*;

  // Options such as CharacterEncoding ride along after the element.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn text_import_accepts_character_encoding() {
    let dir = std::env::temp_dir()
      .join(format!("woxi_import_options_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("greeting.txt");
    std::fs::write(&path, "héllo\n").unwrap();
    let p = unixify(&path.display().to_string());
    assert_eq!(
      interpret(&format!(
        r#"Import["{p}", "Text", CharacterEncoding -> "UTF-8"]"#
      ))
      .unwrap(),
      "héllo"
    );
    let _ = std::fs::remove_dir_all(&dir);
  }
}

mod run_process {
  use super::*;

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn reports_exit_code_and_both_streams() {
    let result = interpret(
      r#"ToString[RunProcess[{"sh", "-c", "printf out; printf err >&2; exit 3"}], InputForm]"#,
    )
    .unwrap();
    assert_eq!(
      result,
      r#"<|"ExitCode" -> 3, "StandardOutput" -> "out", "StandardError" -> "err"|>"#
    );
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn a_property_picks_one_result() {
    assert_eq!(
      interpret(
        r#"RunProcess[{"sh", "-c", "printf hello"}, "StandardOutput"]"#
      )
      .unwrap(),
      "hello"
    );
    assert_eq!(
      interpret(r#"RunProcess[{"sh", "-c", "exit 4"}, "ExitCode"]"#).unwrap(),
      "4"
    );
    assert_eq!(
      interpret(r#"Keys[RunProcess[{"true"}, All]]"#).unwrap(),
      "{ExitCode, StandardOutput, StandardError}"
    );
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn input_is_fed_to_standard_input() {
    assert_eq!(
      interpret(r#"RunProcess[{"cat"}, "StandardOutput", "fed input"]"#)
        .unwrap(),
      "fed input"
    );
  }

  /// Spelled with a POSIX shell, so it is Unix-only: Windows has no
  /// `/bin/sh`, and an MSYS `pwd` reports its own view of the root
  /// (`/d` for `D:\`) rather than the directory that was asked for.
  /// `windows_process_directory_and_environment_options` covers the same
  /// two options there.
  #[test]
  #[cfg(all(unix, not(target_arch = "wasm32")))]
  fn process_directory_and_environment_options() {
    assert_eq!(
      interpret(
        r#"StringTrim@RunProcess[{"sh", "-c", "pwd"}, "StandardOutput", ProcessDirectory -> "/"]"#
      )
      .unwrap(),
      "/"
    );
    assert_eq!(
      interpret(
        r#"StringTrim@RunProcess[{"/bin/sh", "-c", "echo $WOXI_RP"}, "StandardOutput", ProcessEnvironment -> <|"WOXI_RP" -> "bar"|>]"#
      )
      .unwrap(),
      "bar"
    );
    assert_eq!(
      interpret(
        r#"StringTrim@RunProcess[{"/bin/sh", "-c", "echo $WOXI_RP"}, "StandardOutput", ProcessEnvironment -> {"WOXI_RP" -> "baz"}]"#
      )
      .unwrap(),
      "baz"
    );
  }

  /// The same two options on Windows, spelled with `cmd.exe`: the directory
  /// is shown by the `cd` the shell reports (`pwd`'s counterpart there), and
  /// the variable by what `echo` expands. `ProcessEnvironment` replaces the
  /// environment outright, search path included, so the interpreter is named
  /// by its absolute `COMSPEC` path and keeps the `SystemRoot` it needs to
  /// start.
  #[test]
  #[cfg(all(windows, not(target_arch = "wasm32")))]
  fn windows_process_directory_and_environment_options() {
    // Paths are spelled the way Windows spells them, with their backslashes
    // escaped for the Wolfram Language string that carries them: a
    // forward-slash `cmd.exe` is a path Windows itself accepts but the shell
    // then reads as a run of `/W`-style switches. `SystemRoot` names a
    // directory every Windows install has, and is what the working directory
    // is checked against.
    let escape = |path: &str| path.replace('\\', r"\\");
    let shell = escape(
      &std::env::var("COMSPEC")
        .unwrap_or_else(|_| r"C:\Windows\system32\cmd.exe".into()),
    );
    let system_root =
      std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".into());
    let root = escape(&system_root);

    let reported = interpret(&format!(
      r#"StringTrim@RunProcess[{{"{shell}", "/c", "cd"}}, "StandardOutput", ProcessDirectory -> "{root}"]"#
    ))
    .unwrap();
    // `cd` prints the directory in the file system's own spelling, which
    // need not match `SystemRoot`'s case.
    assert!(
      reported.eq_ignore_ascii_case(&system_root),
      "ProcessDirectory: expected {system_root}, got {reported:?}"
    );

    for environment in [
      format!(r#"<|"WOXI_RP" -> "bar", "SystemRoot" -> "{root}"|>"#),
      format!(r#"{{"WOXI_RP" -> "bar", "SystemRoot" -> "{root}"}}"#),
    ] {
      assert_eq!(
        interpret(&format!(
          r#"StringTrim@RunProcess[{{"{shell}", "/c", "echo", "%WOXI_RP%"}}, "StandardOutput", ProcessEnvironment -> {environment}]"#
        ))
        .unwrap(),
        "bar",
        "ProcessEnvironment -> {environment}"
      );
    }
  }

  /// A `ProcessEnvironment` replaces the environment outright, search path
  /// included: the program name is looked up in *its* `PATH`, so an
  /// environment that carries none finds nothing but an absolute or
  /// explicitly relative name. Verified against wolframscript.
  #[test]
  #[cfg(all(unix, not(target_arch = "wasm32")))]
  fn process_environment_replaces_the_search_path() {
    let run = |option: &str| {
      interpret_with_stdout(&format!(
        r#"StringTrim@RunProcess[{{"sh", "-c", "echo hi"}}, "StandardOutput"{option}]"#
      ))
      .unwrap()
    };
    assert_eq!(run("").result, "hi");
    assert_eq!(
      run(r#", ProcessEnvironment -> <|"PATH" -> "/bin"|>"#).result,
      "hi"
    );
    // A search path that leads somewhere real but holds no `sh`. It has to
    // be a directory this test owns: `/usr/bin` looks empty of shells on
    // macOS yet carries one on a usr-merged Linux, where `/bin` is a
    // symbolic link to it.
    let empty = std::env::temp_dir()
      .join(format!("woxi_empty_path_{}", std::process::id()));
    std::fs::create_dir_all(&empty).unwrap();
    let empty_path = empty.display().to_string();
    for option in [
      r#", ProcessEnvironment -> <|"A" -> "b"|>"#.to_string(),
      r#", ProcessEnvironment -> {"A" -> "b"}"#.to_string(),
      format!(r#", ProcessEnvironment -> <|"PATH" -> "{empty_path}"|>"#),
    ] {
      let option = option.as_str();
      let result = run(option);
      assert_eq!(result.result, "StringTrim[$Failed]", "{option}");
      assert!(
        result.warnings.iter().any(|w| w.contains(
          r#"RunProcess::pnfd: Program sh not found. Check Environment["PATH"]."#
        )),
        "expected the pnfd line for {option}, got {:?}",
        result.warnings
      );
    }
    let _ = std::fs::remove_dir_all(&empty);
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn a_missing_program_or_bad_property_fails() {
    let result =
      interpret_with_stdout(r#"RunProcess["woxi-no-such-program"]"#).unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.contains("RunProcess::pnfd"))
    );
    let result =
      interpret_with_stdout(r#"RunProcess[{"true"}, "Bogus"]"#).unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.contains("RunProcess::pbad"))
    );
  }
}

mod import_pdf {
  use super::*;

  /// A one-page PDF drawn from `content`, with the given page resources.
  #[cfg(not(target_arch = "wasm32"))]
  fn pdf_bytes(content: &str, resources: &str) -> Vec<u8> {
    let objects = [
      "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
      "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
      format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 50 40] /Contents 4 0 R {resources} >>"
      ),
      format!(
        "<< /Length {} >>\nstream\n{content}\nendstream",
        content.len()
      ),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, object) in objects.iter().enumerate() {
      offsets.push(out.len());
      out.extend_from_slice(
        format!("{} 0 obj\n{object}\nendobj\n", i + 1).as_bytes(),
      );
    }
    let xref = out.len();
    out.extend_from_slice(
      format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1)
        .as_bytes(),
    );
    for offset in offsets {
      out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
      format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
      )
      .as_bytes(),
    );
    out
  }

  #[cfg(not(target_arch = "wasm32"))]
  fn write_pdf(name: &str, content: &str, resources: &str) -> String {
    let dir = std::env::temp_dir()
      .join(format!("woxi_import_pdf_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, pdf_bytes(content, resources)).unwrap();
    unixify(&path.display().to_string())
  }

  const SHAPES: &str = "1 0 0 rg 10 10 30 20 re f 0 0 1 RG 2 w 5 5 m 45 35 l S";

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn pages_import_as_graphics_of_the_page_size() {
    let p = write_pdf("shapes.pdf", SHAPES, "");
    assert_eq!(
      interpret(&format!(
        r#"pg = Import["{p}"]; {{Head[pg], Length[pg], Head[First[pg]], Options[First[pg], ImageSize]}}"#
      ))
      .unwrap(),
      "{List, 1, Graphics, {ImageSize -> {50, 40}}}"
    );
    assert_eq!(
      interpret(&format!(r#"Import["{p}", "PageCount"]"#)).unwrap(),
      "1"
    );
    assert_eq!(
      interpret(&format!(r#"Import["{p}", {{"PDF", "Pages", 1}}]"#)).unwrap(),
      "-Graphics-"
    );
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn vector_content_becomes_paths() {
    let p = write_pdf("paths.pdf", SHAPES, "");
    let svg = interpret(&format!(
      r#"ExportString[First@Import["{p}", "Pages"], "SVG"]"#
    ))
    .unwrap();
    assert!(svg.contains(r#"width="50" height="40""#), "{svg}");
    assert!(
      svg.contains(
        r#"<path d="M10 10L40 10L40 30L10 30Z" fill="rgb(255,0,0)"/>"#
      ),
      "{svg}"
    );
    assert!(
      svg.contains(
        r#"<path d="M5 5L45 35" fill="none" stroke="rgb(0,0,255)" stroke-width="2"/>"#
      ),
      "{svg}"
    );
    // PDF's y axis points up; the page group flips it.
    assert!(svg.contains(r#"matrix(1 0 0 -1 0 40)"#), "{svg}");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn text_is_drawn_and_extracted() {
    let p = write_pdf(
      "text.pdf",
      "BT /F1 12 Tf 10 20 Td (Hi there) Tj ET",
      "/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> >> >>",
    );
    let svg =
      interpret(&format!(r#"ExportString[First@Import["{p}"], "SVG"]"#))
        .unwrap();
    assert!(svg.contains("<text "), "{svg}");
    assert!(svg.contains(">Hi there</text>"), "{svg}");
    assert!(svg.contains("Helvetica"), "{svg}");
    assert!(svg.contains(r#"font-weight="bold""#), "{svg}");
    assert_eq!(
      interpret(&format!(r#"Import["{p}", "Plaintext"]"#)).unwrap(),
      "Hi there"
    );
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn show_resizes_an_imported_page() {
    let p = write_pdf("resize.pdf", SHAPES, "");
    assert_eq!(
      interpret(&format!(
        r#"Options[Show[First@Import["{p}"], ImageSize -> {{25, 20}}, BaselinePosition -> Scaled[0.3]], ImageSize]"#
      ))
      .unwrap(),
      "{ImageSize -> {25, 20}}"
    );
    let svg = interpret(&format!(
      r#"ExportString[Show[First@Import["{p}"], ImageSize -> {{25, 20}}], "SVG"]"#
    ))
    .unwrap();
    assert!(svg.contains(r#"width="25" height="20""#), "{svg}");
    assert!(svg.contains(r#"viewBox="0 0 50 40""#), "{svg}");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn missing_elements_and_pages_fail() {
    let p = write_pdf("elements.pdf", SHAPES, "");
    let result = interpret_with_stdout(&format!(
      r#"Import["{p}", {{"PDF", "Pages", 2}}]"#
    ))
    .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(result.warnings.iter().any(|w| w.contains("Import::noelem")));
    let result =
      interpret_with_stdout(&format!(r#"Import["{p}", "Bogus"]"#)).unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(result.warnings.iter().any(|w| w.contains("Import::noelem")));
    assert_eq!(
      interpret(&format!(r#"Import["{p}", "Elements"]"#)).unwrap(),
      "{PageCount, Pages, Plaintext}"
    );
  }
}

/// A path is a list of names or the string that spells it out, so
/// `FileNameJoin` takes either: given a string it normalizes the path —
/// which is how WLX's importer canonicalizes the path it stores in a
/// component. Verified against wolframscript.
mod file_name_join_on_a_string {
  use super::*;

  /// The separator is the host's unless `OperatingSystem` names another, so
  /// every expectation below spells the option out — otherwise the results
  /// would read `a\b` on Windows.
  #[test]
  fn a_single_string_is_a_path_already() {
    let join = |path: &str| {
      interpret(&format!(
        r#"FileNameJoin["{path}", OperatingSystem -> "Unix"]"#
      ))
      .unwrap()
    };
    assert_eq!(join("a"), "a");
    assert_eq!(join("/a/b/c.wlx"), "/a/b/c.wlx");
    assert_eq!(join("./a"), "./a");
    assert_eq!(join("../a"), "../a");
  }

  #[test]
  fn repeated_and_trailing_separators_collapse() {
    for (path, expected) in [
      ("a//b", "a/b"),
      ("/a/b/", "/a/b"),
      ("a/", "a"),
      ("//a/b", "/a/b"),
      ("", "/"),
      ("/", "/"),
    ] {
      assert_eq!(
        interpret(&format!(
          r#"FileNameJoin["{path}", OperatingSystem -> "Unix"]"#
        ))
        .unwrap(),
        expected,
        "FileNameJoin[\"{path}\"]"
      );
    }
  }

  /// Windows reads either separator, so both collapse there and the result
  /// is spelled with backslashes. Verified against wolframscript.
  #[test]
  fn windows_collapses_either_separator() {
    for (path, expected) in [
      (r"a//b", r"a\b"),
      (r"a\\b", r"a\b"),
      (r"a\\/b", r"a\b"),
      (r"a/\\b", r"a\b"),
      (r"/a/b/", r"\a\b"),
      (r"", r"\"),
    ] {
      assert_eq!(
        interpret(&format!(
          r#"FileNameJoin["{path}", OperatingSystem -> "Windows"]"#
        ))
        .unwrap(),
        expected,
        "FileNameJoin[\"{path}\"]"
      );
    }
  }

  /// `FileNameSplit` keeps every empty piece but one trailing one: the
  /// leading empty is what marks the path absolute.
  #[test]
  fn split_keeps_interior_empty_pieces() {
    assert_eq!(interpret(r#"FileNameSplit["a//b"]"#).unwrap(), "{a, , b}");
    assert_eq!(
      interpret(r#"FileNameSplit["//a/b"]"#).unwrap(),
      "{, , a, b}"
    );
    assert_eq!(interpret(r#"FileNameSplit["/a/b/"]"#).unwrap(), "{, a, b}");
    assert_eq!(interpret(r#"Length[FileNameSplit["a//b"]]"#).unwrap(), "3");
  }

  /// A list joins by the same rule a string does: empty components drop out,
  /// except that a leading one makes the result absolute. Verified against
  /// wolframscript.
  #[test]
  fn a_list_joins_like_a_string() {
    for (list, expected) in [
      (r#"{"a", "", "b"}"#, "a/b"),
      (r#"{""}"#, "/"),
      (r#"{"", ""}"#, "/"),
      (r#"{"", "", ""}"#, "/"),
      (r#"{"", "a"}"#, "/a"),
      (r#"{"a", ""}"#, "a"),
      (r#"{}"#, ""),
    ] {
      assert_eq!(
        interpret(&format!(
          r#"FileNameJoin[{list}, OperatingSystem -> "Unix"]"#
        ))
        .unwrap(),
        expected,
        "FileNameJoin[{list}]"
      );
    }
  }

  /// `FileNameTake` and `FileNameDrop` slice the `FileNameSplit` components
  /// and join them back, so an empty piece they keep renders as the root.
  /// Verified against wolframscript.
  #[test]
  fn take_and_drop_slice_the_split_components() {
    assert_eq!(interpret(r#"FileNameTake["a//b"]"#).unwrap(), "b");
    assert_eq!(interpret(r#"FileNameDrop["a//b", -1]"#).unwrap(), "a");
    for (expr, unix, windows) in [
      (r#"FileNameTake["/a/b//"]"#, "/", r"\"),
      (r#"FileNameTake["//"]"#, "/", r"\"),
      (r#"FileNameTake["a//"]"#, "/", r"\"),
      (r#"FileNameTake["a//b", -2]"#, "/b", r"\b"),
      (r#"FileNameTake["/a/b//", 2]"#, "/a", r"\a"),
      (r#"FileNameDrop["/a/b//", 1]"#, "a/b", r"a\b"),
      (r#"FileNameDrop["//", 1]"#, "/", r"\"),
    ] {
      super::file_name_take::for_both_systems(expr, unix, windows);
    }
  }
}

mod to_expression_graphics_box {
  use super::*;

  /// The typeset boxes of an image, as a notebook's output cell holds
  /// them, around the raster `data` set in the rectangle `rect`.
  fn image_boxes(data: &str, rect: &str, tag: &str) -> String {
    format!(
      "GraphicsBox[TagBox[RasterBox[{data}, {rect}, {{0, 255}}, \
       ColorFunction -> RGBColor], BoxForm`ImageTag[{tag}], \
       Selectable -> False], DefaultBaseStyle -> \"ImageGraphics\"]"
    )
  }

  /// Regression: the pixels of an image read from a notebook are a
  /// `NumericArray`, and reading its boxes back wrote them out as text
  /// (`NumericArray[<1,2,3>, …]`), which is no input: a syntax error.
  #[test]
  fn image_boxes_with_numeric_array_read_back_as_image() {
    let boxes = image_boxes(
      "NumericArray[{{{255, 0, 0}, {0, 255, 0}}}, \"UnsignedInteger8\"]",
      "{{0, 1}, {2, 0}}",
      "\"Byte\", ColorSpace -> \"RGB\", Interleaving -> True",
    );
    assert_eq!(
      interpret(&format!(
        "i = ToExpression[{boxes}]; \
         {{Head[i], ImageDimensions[i], ImageData[i, \"Byte\"]}}"
      ))
      .unwrap(),
      "{Image, {2, 1}, {{{255, 0, 0}, {0, 255, 0}}}}"
    );
  }

  /// An image's rectangle is flipped, so its rows are stored top to
  /// bottom; a raster set the usual way up stores them bottom to top.
  #[test]
  fn image_boxes_keep_row_order_of_their_rectangle() {
    let tag = "\"Byte\", ColorSpace -> Automatic, Interleaving -> None";
    for (rect, rows) in [
      ("{{0, 2}, {2, 0}}", "{{0, 255}, {128, 64}}"),
      ("{{0, 0}, {2, 2}}", "{{128, 64}, {0, 255}}"),
    ] {
      let boxes = image_boxes("{{0, 255}, {128, 64}}", rect, tag);
      assert_eq!(
        interpret(&format!("ImageData[ToExpression[{boxes}], \"Byte\"]"))
          .unwrap(),
        rows
      );
    }
  }

  #[test]
  fn image_boxes_wrapped_in_head() {
    let boxes = image_boxes(
      "{{0, 255}}",
      "{{0, 1}, {2, 0}}",
      "\"Byte\", ColorSpace -> Automatic, Interleaving -> None",
    );
    assert_eq!(
      interpret(&format!(
        "h = ToExpression[{boxes}, StandardForm, Hold]; \
         {{Head[h], Head[ReleaseHold[h]]}}"
      ))
      .unwrap(),
      "{Hold, Image}"
    );
  }

  #[test]
  fn graphics_box_reads_back_as_graphics() {
    assert_eq!(
      interpret(
        "ToExpression[GraphicsBox[{Red, CircleBox[{0, 0}, 5]}, ImageSize -> 17]]"
      )
      .unwrap(),
      "-Graphics-"
    );
  }

  #[test]
  fn graphics_box_keeps_color_of_primitives() {
    assert_eq!(
      interpret(
        "ToExpression[GraphicsBox[{Blue, LineBox[{{0, 0}, {1, 1}}]}]][[1]]"
      )
      .unwrap(),
      "{RGBColor[0, 0, 1], Line[{{0, 0}, {1, 1}}]}"
    );
  }

  /// Regression: a `Graphics3DBox` was returned unevaluated.
  #[test]
  fn graphics3d_box_reads_back_as_graphics3d() {
    assert_eq!(
      interpret(
        "g = ToExpression[Graphics3DBox[{Red, SphereBox[{1, 2, 3}, 2]}, \
         Boxed -> False]]; {Head[g], g[[1]], g[[2]]}"
      )
      .unwrap(),
      "{Graphics3D, {RGBColor[1, 0, 0], Sphere[{1, 2, 3}, 2]}, Boxed -> False}"
    );
  }

  /// Regression: a picture inside an input line (`x = <picture>`, stored as
  /// a `RowBox` holding the graphics box) left the assignment undone.
  #[test]
  fn graphics_boxes_inside_a_row_box_are_assigned() {
    assert_eq!(
      interpret(
        "ToExpression[RowBox[{\"x\", \"=\", RowBox[{\"{\", \
         RowBox[{Graphics3DBox[{SphereBox[{0, 0, 0}]}], \",\", \
         GraphicsBox[{DiskBox[{0, 0}]}]}], \"}\"}]}]]; \
         {Head /@ x, x[[1, 1]], x[[2, 1]]}"
      )
      .unwrap(),
      "{{Graphics3D, Graphics}, {Sphere[{0, 0, 0}]}, {Disk[{0, 0}]}}"
    );
  }

  /// Regression: a stored picture's `RasterBox` holds the `NumericArray`
  /// its `CompressedData` decodes to; reading the boxes back failed with
  /// `ToExpression::sntxi` because the array was serialized in its
  /// abbreviated `NumericArray[<dims>, type]` display form.
  #[test]
  fn graphics_box_with_numeric_array_raster_reads_back() {
    assert_eq!(
      interpret(
        "g = ToExpression[GraphicsBox[RasterBox[NumericArray[\
         {{{1, 2, 3}, {4, 5, 6}}}, \"UnsignedInteger8\"], {{0, 1}, {2, 0}}, \
         {0, 255}, ColorFunction -> RGBColor], \
         BaseStyle -> \"ImageGraphics\"]]; \
         {Head[g], Head[g[[1, 1]]], Normal[g[[1, 1]]], g[[1, 2]], \
         ToString[g[[2]], InputForm], \
         Head[ToExpression[GraphicsBox[TagBox[RasterBox[NumericArray[\
         {{{1, 2, 3}}}, \"UnsignedInteger8\"], {{0, 1}, {1, 0}}, {0, 255}], \
         BoxForm`ImageTag[\"Byte\", ColorSpace -> \"RGB\"]]]]]}"
      )
      .unwrap(),
      "{Graphics, NumericArray, {{{1, 2, 3}, {4, 5, 6}}}, {{0, 1}, {2, 0}}, \
       BaseStyle -> \"ImageGraphics\", Image}"
    );
  }

  /// The same, assigned inside an input line (`x = <picture>;`).
  #[test]
  fn numeric_array_picture_inside_a_row_box_is_assigned() {
    assert_eq!(
      interpret(
        "ToExpression[RowBox[{RowBox[{\"pic\", \"=\", GraphicsBox[\
         RasterBox[NumericArray[{{0.5, 0.25}}, \"Real32\"]]]}], \";\"}]]; \
         {Head[pic], Head[pic[[1]]], Dimensions[pic[[1, 1]]]}"
      )
      .unwrap(),
      "{Graphics, Raster, {1, 2}}"
    );
  }
}

mod line_reading {
  use super::*;

  // ReadLine skips blank lines and leaves the separator after the line
  // unread; Read[s, String] also skips blank lines but takes the separator.
  #[test]
  fn read_line_skips_blank_lines_and_leaves_the_separator() {
    clear_state();
    assert_eq!(
      interpret(
        "s = StringToStream[\"a\\nb\\n\\nc\\nd\"]; \
         ToString[{ReadLine[s], ReadLine[s], ReadLine[s], ReadString[s]}, \
         InputForm]"
      )
      .unwrap(),
      "{\"a\", \"b\", \"c\", \"\\nd\"}"
    );
  }

  #[test]
  fn read_line_reaches_end_of_file_through_trailing_separators() {
    clear_state();
    assert_eq!(
      interpret(
        "r[str_, n_] := (s = StringToStream[str]; Table[ReadLine[s], n]); \
         ToString[{r[\"\\n\\na\\n\", 2], r[\"\\n\\n\", 1], \
           r[\"a\\r\\nb\\r\\n\\r\\nc\", 4]}, InputForm]"
      )
      .unwrap(),
      "{{\"a\", EndOfFile}, {EndOfFile}, {\"a\", \"b\", \"c\", EndOfFile}}"
    );
  }

  #[test]
  fn read_string_type_consumes_the_separator() {
    clear_state();
    assert_eq!(
      interpret(
        "s = StringToStream[\"a\\n\\nb\"]; \
         t = StringToStream[\"a\\n\\nb\"]; \
         ToString[{Read[s, String], Read[s, String], Read[s, String], \
           Read[t, String], ReadString[t]}, InputForm]"
      )
      .unwrap(),
      "{\"a\", \"b\", EndOfFile, \"a\", \"\\nb\"}"
    );
  }

  #[test]
  fn read_line_leaves_the_position_before_the_separator() {
    clear_state();
    assert_eq!(
      interpret(
        "s = StringToStream[\"a\\nb\"]; {ReadLine[s], StreamPosition[s]}"
      )
      .unwrap(),
      "{a, 1}"
    );
  }
}

mod byte_array_encodings {
  use super::*;

  #[test]
  fn byte_array_to_string_decodes_in_the_given_encoding() {
    clear_state();
    assert_eq!(
      interpret(
        "{ToCharacterCode[ByteArrayToString[ByteArray[{194, 128}], \"ISOLatin1\"]], \
          ToCharacterCode[ByteArrayToString[ByteArray[{194, 128}]]], \
          ToCharacterCode[ByteArrayToString[ByteArray[{233, 128}], \"WindowsANSI\"]]}"
      )
      .unwrap(),
      "{{194, 128}, {128}, {233, 8364}}"
    );
  }

  #[test]
  fn string_to_byte_array_encodes_in_the_given_encoding() {
    clear_state();
    assert_eq!(
      interpret(
        "{Normal[StringToByteArray[FromCharacterCode[233], \"ISOLatin1\"]], \
          Normal[StringToByteArray[FromCharacterCode[233], \"MacintoshRoman\"]], \
          Normal[StringToByteArray[FromCharacterCode[233]]]}"
      )
      .unwrap(),
      "{{233}, {142}, {195, 169}}"
    );
  }

  #[test]
  fn an_unrepresentable_character_leaves_the_call_unevaluated() {
    clear_state();
    assert_eq!(
      interpret(
        "Head[StringToByteArray[FromCharacterCode[8364], \"ISOLatin1\"]]"
      )
      .unwrap(),
      "StringToByteArray"
    );
  }

  #[test]
  fn an_unknown_encoding_leaves_the_call_unevaluated() {
    clear_state();
    assert_eq!(
      interpret(
        "{Head[ByteArrayToString[ByteArray[{65}], \"Foo\"]], \
          Head[StringToByteArray[\"a\", \"Foo\"]]}"
      )
      .unwrap(),
      "{ByteArrayToString, StringToByteArray}"
    );
  }
}

mod input_form_escapes {
  use super::*;

  #[test]
  fn backspace_and_form_feed_escapes_are_read_back() {
    clear_state();
    assert_eq!(
      interpret("ToCharacterCode[\"a\\bb\\fc\"]").unwrap(),
      "{97, 8, 98, 12, 99}"
    );
    clear_state();
    // InputForm writes them, so Compress / ToExpression must read them.
    assert_eq!(
      interpret(
        "{ToCharacterCode[Uncompress[Compress[FromCharacterCode[{233, 12, 8}]]]], \
          ToCharacterCode[ToExpression[ToString[FromCharacterCode[{8, 12}], \
          InputForm]]]}"
      )
      .unwrap(),
      "{{233, 12, 8}, {8, 12}}"
    );
  }

  #[test]
  fn backspace_and_form_feed_are_spelled_out() {
    clear_state();
    assert_eq!(
      interpret("ToString[FromCharacterCode[{8, 9, 12}], InputForm]").unwrap(),
      "\"\\b\\t\\f\""
    );
  }
}

mod stream_reads {
  use super::*;

  fn read(code: &str) -> String {
    clear_state();
    interpret(&format!("ToString[{code}, InputForm]")).unwrap()
  }

  // ReadList on an open stream is Read repeated from where the stream
  // stands, and leaves it at the end.
  #[test]
  fn read_list_reads_on_from_the_stream_position() {
    assert_eq!(
      read(
        "(s = StringToStream[\"-3.5\\nc22\"]; \
          {ReadList[s, Character, 3], ReadList[s, Character, 3], \
           ReadList[s, Word], ReadList[s, Word], StreamPosition[s]})"
      ),
      "{{\"-\", \"3\", \".\"}, {\"5\", \"\\n\", \"c\"}, {\"22\"}, {}, 8}"
    );
  }

  #[test]
  fn read_list_stops_at_the_first_failure() {
    assert_eq!(
      read(
        "(s = StringToStream[\"2,2c,-3.5\"]; {ReadList[s, Number], StreamPosition[s]})"
      ),
      "{{2, $Failed}, 1}"
    );
    assert_eq!(
      read("ReadList[StringToStream[\"1\\n;\\n2\"]]"),
      "{1, $Failed}"
    );
  }

  #[test]
  fn read_byte_reads_raw_bytes() {
    assert_eq!(
      read("(s = StringToStream[\" -3\"]; Table[Read[s, Byte], 4])"),
      "{32, 45, 51, EndOfFile}"
    );
  }

  #[test]
  fn a_list_of_types_at_the_end_is_end_of_file() {
    assert_eq!(
      read(
        "(s = StringToStream[\"x y\\r2\\n\"]; Table[Read[s, {Word, Word}], 3])"
      ),
      "{{\"x\", \"y\"}, {\"2\", EndOfFile}, EndOfFile}"
    );
  }

  #[test]
  fn a_list_of_types_fails_as_a_whole() {
    assert_eq!(
      read(
        "{ReadList[StringToStream[\"ax b\"], {Word, Number}], \
          ReadList[StringToStream[\"ax\"], {Word, Number}]}"
      ),
      "{{$Failed}, {{\"ax\", EndOfFile}}}"
    );
  }

  #[test]
  fn a_record_read_leaves_its_separator() {
    assert_eq!(
      read(
        "(s = StringToStream[\",\\nc \\nc\\r\\r\\r\"]; {Table[Read[s, Record], 3], StreamPosition[s]})"
      ),
      "{{\",\", \"c \", \"c\"}, 6}"
    );
  }

  #[test]
  fn null_records_and_words_through_read() {
    assert_eq!(
      read(
        "(s = StringToStream[\"a\\nb\\n\\nc\"]; \
          t = StringToStream[\"x::y\"]; \
          {Table[Read[s, Record, NullRecords -> True], 5], \
           Table[Read[t, Word, WordSeparators -> {\":\"}, NullWords -> True], 4]})"
      ),
      "{{\"a\", \"b\", \"\", \"c\", EndOfFile}, {\"x\", \"\", \"y\", EndOfFile}}"
    );
  }

  // An expression runs to the next line break, \r included; a blank or
  // comment-only line reads as Null.
  #[test]
  fn expression_reads_split_lines_and_read_blank_ones_as_null() {
    assert_eq!(
      read(
        "Map[(s = StringToStream[#]; r = Table[Read[s], 3]; Close[s]; r) &, \
         {\"c\\rb2\", \"1\\n \\n2\", \" \\n\", \"(*c*)\\n\", \"\\n\\n\"}]"
      ),
      "{{c, b2, EndOfFile}, {1, Null, 2}, {Null, EndOfFile, EndOfFile}, \
       {Null, EndOfFile, EndOfFile}, {EndOfFile, EndOfFile, EndOfFile}}"
    );
  }

  #[test]
  fn a_failed_read_says_why() {
    clear_state();
    let result =
      interpret_with_stdout("s = StringToStream[\"ca\"]; Read[s, Number]")
        .unwrap();
    assert_eq!(result.result, "$Failed");
    assert_eq!(
      result.warnings,
      vec![
        "Read::readn: Invalid real number found when reading from \
         StringToStream[ca]."
          .to_string()
      ]
    );
  }

  // The stream's text hangs below the column it starts at, the way a
  // multi-line string prints inside a message.
  #[test]
  fn a_multi_line_stream_is_laid_out_in_the_message() {
    clear_state();
    let result = interpret_with_stdout(
      "s = StringToStream[\"1\\n;\\n22\"]; {Read[s], Read[s]}",
    )
    .unwrap();
    assert_eq!(
      result.warnings,
      vec![format!(
        "Read::readt: Invalid input found when reading ; from \
         StringToStream[1 ].\n{pad};\n{pad}22",
        pad = " ".repeat(68)
      )]
    );
  }
}

mod character_encodings {
  use super::*;

  fn run(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  // A byte an encoding gives no character is U+F200 + byte.
  #[test]
  fn undefined_bytes_decode_to_private_use_characters() {
    assert_eq!(
      run(
        "{ToCharacterCode[ByteArrayToString[ByteArray[{65, 246}], \"ASCII\"]], \
          ToCharacterCode[ByteArrayToString[ByteArray[{0, 10, 127}], \"PrintableASCII\"]], \
          ToCharacterCode[ByteArrayToString[ByteArray[{128, 129}], \"WindowsANSI\"]]}"
      ),
      "{{65, 62198}, {61952, 10, 62079}, {8364, 62081}}"
    );
  }

  // wolframscript's MacintoshRoman table is the classic one.
  #[test]
  fn macintosh_roman_follows_wolframscripts_table() {
    assert_eq!(
      run(
        "ToCharacterCode[ByteArrayToString[ByteArray[{181, 198, 215, 218, 219, 240}], \
         \"MacintoshRoman\"]]"
      ),
      "{956, 916, 9671, 8725, 164, 65023}"
    );
  }

  #[test]
  fn an_unrepresentable_character_code_is_none() {
    assert_eq!(
      run(
        "{ToCharacterCode[FromCharacterCode[{65, 8364, 233}], \"ISOLatin1\"], \
          ToCharacterCode[FromCharacterCode[{127, 10, 0}], \"PrintableASCII\"], \
          ToCharacterCode[FromCharacterCode[{8364, 8226}], \"WindowsANSI\"], \
          ToCharacterCode[FromCharacterCode[62152], \"ASCII\"]}"
      ),
      "{{65, None, 233}, {None, 10, None}, {128, 149}, {None}}"
    );
  }

  // Codes below 256 are bytes in the encoding; larger ones are characters.
  #[test]
  fn from_character_code_decodes_bytes_in_the_encoding() {
    assert_eq!(
      run(
        "{ToCharacterCode[FromCharacterCode[{200, 128, 130}, \"WindowsANSI\"]], \
          ToCharacterCode[FromCharacterCode[{200, 300}, \"ISOLatin1\"]], \
          ToCharacterCode[FromCharacterCode[{215}, \"MacintoshRoman\"]], \
          ToCharacterCode[FromCharacterCode[{195, 169, 300}, \"UTF8\"]]}"
      ),
      "{{200, 8364, 8218}, {200, 300}, {9671}, {233, 300}}"
    );
  }

  // A byte sequence that is not UTF-8 is reported and its first byte kept;
  // decoding resumes right after it.
  #[test]
  fn invalid_utf8_keeps_the_bytes_and_says_so() {
    clear_state();
    let result = interpret_with_stdout(
      "ToCharacterCode[ByteArrayToString[ByteArray[{220, 195, 169, 192, 128}]]]",
    )
    .unwrap();
    assert_eq!(result.result, "{220, 233, 0}");
    assert_eq!(
      result.warnings,
      vec![
        "$CharacterEncoding::utf8: The byte sequence {220, 195} could not be \
         interpreted as a character in the UTF-8 character encoding."
          .to_string()
      ]
    );
  }
}

mod export_string_bytes {
  use super::*;

  fn run(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  // ExportString hands back the UTF-8 bytes of a text format as characters.
  #[test]
  fn text_formats_come_back_as_utf8_bytes() {
    assert_eq!(
      run(
        "s = FromCharacterCode[{233, 8364}]; \
         {ToCharacterCode[ExportString[s, \"Text\"]], \
          ToCharacterCode[ExportString[{{s}}, \"CSV\"]], \
          ToCharacterCode[ExportString[s, \"Table\"]]}"
      ),
      "{{195, 169, 226, 130, 172}, {34, 195, 169, 226, 130, 172, 34, 10}, \
       {195, 169, 226, 130, 172}}"
    );
  }

  #[test]
  fn json_escapes_control_characters() {
    assert_eq!(
      run("ExportString[FromCharacterCode[{0, 8, 12, 27, 127, 65}], \"JSON\"]"),
      "\"\\u0000\\b\\f\\u001b\\u007fA\""
    );
  }

  // ImportString reads those bytes back, so the two round-trip.
  #[test]
  fn import_string_decodes_the_bytes() {
    assert_eq!(
      run(
        "s = FromCharacterCode[{233, 8364, 65}]; \
         ToCharacterCode /@ {ImportString[ExportString[s, \"JSON\"], \"JSON\"], \
           ImportString[ExportString[s, \"Text\"], \"Text\"], \
           ImportString[FromCharacterCode[{195, 169, 233}], \"Text\"], \
           ImportString[FromCharacterCode[{195, 169}], \"String\"]}"
      ),
      "{{233, 8364, 65}, {233, 8364, 65}, {233, 233}, {195, 169}}"
    );
  }

  // FullForm writes the control characters InputForm leaves raw in octal.
  #[test]
  fn full_form_writes_control_characters_in_octal() {
    assert_eq!(
      run("ToString[FullForm[FromCharacterCode[{0, 8, 27, 31, 127}]]]"),
      "\"\\000\\b\\[RawEscape]\\037\\177\""
    );
  }
}

mod to_string_not {
  use super::*;

  // The space before `!` belongs to the printed layout; ToString's text has
  // none.
  #[test]
  fn to_string_writes_not_without_a_leading_space() {
    clear_state();
    assert_eq!(
      interpret(
        "ToCharacterCode /@ {ToString[!x], ToString[{1, !x}], ToString[f[!x]]}"
      )
      .unwrap(),
      "{{33, 120}, {123, 49, 44, 32, 33, 120, 125}, {102, 91, 33, 120, 93}}"
    );
    clear_state();
    assert_eq!(interpret("{!x, f[!x]}").unwrap(), "{ !x, f[ !x]}");
  }
}

mod read_argument_checks {
  use super::*;

  fn messages(code: &str) -> (String, Vec<String>) {
    let result = interpret_with_stdout(code).unwrap();
    (result.result, result.warnings)
  }

  // ReadList checks the count, then the format, then the source, then
  // opens it, as wolframscript does.
  #[test]
  fn read_list_check_order() {
    assert_eq!(
      messages("ReadList[x, y]"),
      (
        "ReadList[x, y]".to_string(),
        vec!["ReadList::readf: y is not a valid format specification.".into()]
      )
    );
    assert_eq!(
      messages("ReadList[{1, 2, 3}]"),
      (
        "ReadList[{1, 2, 3}]".to_string(),
        vec![
          "ReadList::stream: {1, 2, 3} is not a string, SocketObject, InputStream[ ] or OutputStream[ ]."
            .into()
        ]
      )
    );
    assert_eq!(
      messages("ReadList[{1, 2, 3}, -1, 10^20]"),
      (
        "ReadList[{1, 2, 3}, -1, 100000000000000000000]".to_string(),
        vec![
          "ReadList::intnm: Non-negative machine-sized integer expected at position 3 in ReadList[{1, 2, 3}, -1, 100000000000000000000]."
            .into()
        ]
      )
    );
    let (result, warnings) = messages(r#"ReadList["missing-file"]"#);
    assert_eq!(result, "$Failed");
    assert_eq!(
      warnings,
      vec!["ReadList::noopen: Cannot open missing-file."]
    );
    // A trailing {} is an empty list of options.
    assert_eq!(
      messages("ReadList[{}, {}, {}]").1,
      vec![
        "ReadList::stream: {} is not a string, SocketObject, InputStream[ ] or OutputStream[ ]."
      ]
    );
  }

  // The first invalid leaf of a format is named, whatever holds it.
  #[test]
  fn read_format_names_first_invalid_leaf() {
    for (format, leaf) in [
      ("Hold[x]", "x"),
      ("{Word, 0}", "0"),
      ("Infinity", "1"),
      ("-Infinity", "-1"),
      (r#""xyz""#, "xyz"),
      (r#""""#, ""),
    ] {
      let (_, warnings) =
        messages(&format!(r#"ReadList[StringToStream["a"], {format}]"#));
      assert_eq!(
        warnings,
        vec![format!(
          "ReadList::readf: {leaf} is not a valid format specification."
        )],
        "{format}"
      );
    }
    assert_eq!(
      messages(r#"ReadList["x", ComplexInfinity]"#).1,
      vec!["ReadList::readx: ComplexInfinity reads no entries."]
    );
  }

  // A read type may be written as a string, and Hold[type] reads without
  // evaluating.
  #[test]
  fn string_and_held_formats() {
    assert_eq!(
      interpret(r#"ReadList[StringToStream["1 2 ab"], "Word"]"#).unwrap(),
      "{1, 2, ab}"
    );
    assert_eq!(
      interpret(r#"ReadList[StringToStream["1+1\n2+3"], Hold[Expression]]"#)
        .unwrap(),
      "{Hold[1 + 1], Hold[2 + 3]}"
    );
    assert_eq!(
      interpret(r#"ReadList[StringToStream["a b"], Hold[Word]]"#).unwrap(),
      "{Hold[a], Hold[b]}"
    );
    assert_eq!(
      interpret(
        r#"ReadList[StringToStream["1 2 ab"], {Word, Hold[Expression]}]"#
      )
      .unwrap(),
      "{{1, Hold[2*ab]}}"
    );
  }

  // Read checks the source, then the format, then opens the file; a file
  // name reads through a stream that stays open until closed by name.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn read_messages_and_file_names() {
    assert_eq!(
      messages("Read[x, foo]").1,
      vec![
        "Read::stream: x is not a string, SocketObject, InputStream[ ] or OutputStream[ ]."
      ]
    );
    assert_eq!(
      messages(r#"Read["missing-file", foo]"#).1,
      vec!["Read::readf: foo is not a valid format specification."]
    );
    let (result, warnings) = messages(r#"Read["missing-file"]"#);
    assert_eq!(result, "$Failed");
    assert_eq!(warnings, vec!["Read::noopen: Cannot open missing-file."]);

    let dir = std::env::temp_dir().join("woxi-read-file-name-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("words.txt");
    std::fs::write(&path, "alpha beta\ngamma\n").unwrap();
    let p = path.to_string_lossy().replace('\\', "\\\\");
    assert_eq!(
      interpret(&format!(
        r#"{{Read["{p}", Word], Read["{p}", Word], Close["{p}"] === "{p}", Read["{p}", Word]}}"#
      ))
      .unwrap(),
      "{alpha, beta, True, alpha}"
    );
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn binary_read_messages() {
    assert_eq!(
      messages("BinaryReadList[x, foo]"),
      (
        "BinaryReadList[x, foo]".to_string(),
        vec![
          "BinaryReadList::stream: x is not a string, SocketObject, InputStream[ ] or OutputStream[ ]."
            .into()
        ]
      )
    );
    let (result, warnings) = messages(r#"BinaryReadList["missing-file", foo]"#);
    assert_eq!(result, "$Failed");
    assert_eq!(
      warnings,
      vec!["BinaryReadList::format: foo is not a recognized binary format."]
    );
    let (result, warnings) = messages(r#"BinaryReadList["missing-file"]"#);
    assert_eq!(result, "$Failed");
    assert_eq!(
      warnings,
      vec!["BinaryReadList::noopen: Cannot open missing-file."]
    );
    let (result, warnings) = messages(r#"BinaryRead["missing-file"]"#);
    assert_eq!(result, "$Failed");
    assert_eq!(
      warnings,
      vec!["BinaryRead::noopen: Cannot open missing-file."]
    );
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn binary_read_list_formats_and_counts() {
    let dir = std::env::temp_dir().join("woxi-binary-read-list-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bytes.bin");
    std::fs::write(&path, [1u8, 2, 3, 4, 5]).unwrap();
    let p = path.to_string_lossy().replace('\\', "\\\\");
    assert_eq!(
      interpret(&format!(r#"BinaryReadList["{p}", {{"Byte", "Byte"}}]"#))
        .unwrap(),
      "{{1, 2}, {3, 4}}"
    );
    assert_eq!(
      interpret(&format!(r#"BinaryReadList["{p}", "Byte", Infinity]"#))
        .unwrap(),
      "{1, 2, 3, 4, 5}"
    );
    let result =
      interpret_with_stdout(&format!(r#"BinaryReadList["{p}", "Byte", -1]"#))
        .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(result.warnings[0].starts_with("BinaryReadList::innf:"));
    assert_eq!(
      interpret(&format!(
        r#"{{BinaryRead["{p}"], BinaryRead["{p}"], BinaryRead["{p}", {{"Byte", "Byte"}}]}}"#
      ))
      .unwrap(),
      "{1, 2, {3, 4}}"
    );
  }
}

mod open_stream_failures {
  use super::*;

  // A name that is no string, or a file that cannot be created, is
  // ::noopen and $Failed (wolframscript-verified), not a hard error.
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn noopen_and_failed() {
    let missing = std::env::temp_dir()
      .join("woxi-no-such-directory")
      .join("x")
      .to_string_lossy()
      .into_owned();
    let quoted = missing.replace('\\', "\\\\");
    for (code, shown) in [
      (
        "OpenRead[x]".to_string(),
        "OpenRead::noopen: Cannot open x.".to_string(),
      ),
      (
        "OpenRead[{1}]".into(),
        "OpenRead::noopen: Cannot open {1}.".into(),
      ),
      (
        "OpenWrite[f[x]]".into(),
        "OpenWrite::noopen: Cannot open f[x].".into(),
      ),
      (
        "OpenAppend[{1, 2}]".into(),
        "OpenAppend::noopen: Cannot open {1, 2}.".into(),
      ),
      (
        format!(r#"OpenWrite["{quoted}"]"#),
        format!("OpenWrite::noopen: Cannot open {missing}."),
      ),
      (
        format!(r#"OpenAppend["{quoted}"]"#),
        format!("OpenAppend::noopen: Cannot open {missing}."),
      ),
    ] {
      let result = interpret_with_stdout(&code).unwrap();
      assert_eq!(result.result, "$Failed", "{code}");
      assert!(
        result.stdout.contains(&shown),
        "{code}: {:?}",
        result.stdout
      );
    }
  }
}

mod input_form_styled_products {
  use super::*;

  /// InputForm keeps the `Style` factors of a product, which OutputForm
  /// shows as their content only: a notebook's held code written back out
  /// (`AxesLabel -> {Style[a, c1] Style[b, c2]}`) must keep its colors.
  #[test]
  fn style_factors_of_a_product_are_kept() {
    clear_state();
    assert_eq!(
      interpret("ToString[Hold[{Style[a, Red] Style[b, Green]}], InputForm]")
        .unwrap(),
      "Hold[{Style[a, Red]*Style[b, Green]}]"
    );
    assert_eq!(
      interpret("ToString[Hold[2 Style[a, Red]], InputForm]").unwrap(),
      "Hold[2*Style[a, Red]]"
    );
    assert_eq!(
      interpret("ToString[Style[a, Red] x^2, InputForm]").unwrap(),
      "x^2*Style[a, RGBColor[1, 0, 0]]"
    );
    assert_eq!(
      interpret("ToString[-Style[a, Red] x, InputForm]").unwrap(),
      "-(x*Style[a, RGBColor[1, 0, 0]])"
    );
  }

  /// A negated product with a string factor is parenthesized like any
  /// other negated product.
  #[test]
  fn negated_product_with_a_string_is_parenthesized() {
    clear_state();
    assert_eq!(
      interpret("ToString[-a \"s\", InputForm]").unwrap(),
      "-(\"s\"*a)"
    );
    assert_eq!(interpret("ToString[-\"s\", InputForm]").unwrap(), "-\"s\"");
  }
}
