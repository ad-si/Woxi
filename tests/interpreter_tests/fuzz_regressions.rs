//! Divergences from wolframscript that differential fuzzing found. Every
//! expected value is what wolframscript prints with `InputForm`.
use super::*;

/// Checks the `InputForm` of each input in a fresh session.
fn same(cases: &[(&str, &str)]) {
  for (input, expected) in cases {
    clear_state();
    assert_eq!(
      interpret(&format!("ToString[({input}), InputForm]")).unwrap(),
      *expected,
      "{input}"
    );
  }
}

/// Checks the result and the messages of `input` in a fresh session.
fn reports(input: &str, result: &str, messages: &[&str]) {
  clear_state();
  let r = interpret_with_stdout(input).unwrap();
  assert_eq!(r.result, result, "{input}");
  assert_eq!(r.warnings, messages, "{input}");
}

mod fuzz_regressions {
  use super::*;

  #[test]
  fn machine_overflow_continues_in_arbitrary_precision() {
    same(&[
      ("Sqrt[10^400+0.]", "1.`16.255619765854984*^200"),
      ("10^400+0.", "1.`15.954589770191005*^400"),
      (
        "Total[{1.*^308,1.*^308}]",
        "2.00000000000000002195812725888091083481`15.954589770191005*^308",
      ),
      ("10^400+1.5", "1.`15.954589770191005*^400"),
      (
        "1.*^308+10^309",
        "1.10000000000000000109790636294404554174`15.954589770191005*^309",
      ),
      ("10^400+1.5+x", "1.`15.954589770191005*^400 + x"),
      ("0.<10^-400", "True"),
      (
        "{0<10^-400, 0.==10^-400, 0.!=10^-400}",
        "{True, False, True}",
      ),
      ("1.==10^400", "False"),
      (
        "{Equal[1.5,10^400],Equal[2.^2000,2^2000],Equal[2.^2000,2^2000+1],Equal[2.^2000,3^2000]}",
        "{False, True, True, False}",
      ),
      (
        "{Greater[1.5, 10^400],Unequal[1.5,3^2000],Less[1.5,2,10^400]}",
        "{False, True, True}",
      ),
      ("1.5<Pi 10^400", "True"),
      ("Pi 10^400>E 10^400", "True"),
      ("Sqrt[2] 10^400<3 10^400", "True"),
      ("1.5<10^400<10^401", "True"),
      ("10^400<Infinity", "True"),
      ("10^400-1.", "1.`15.954589770191005*^400"),
      ("Total[{10^400,1.}]", "1.`15.954589770191005*^400"),
      ("If[10^400>2.5,a,b]", "a"),
      ("Piecewise[{{1,10^400>x},{2,True}}]/.x->3.5", "1"),
      ("(10^400+1.5)^2", "1.`15.653559774527023*^800"),
      ("Abs[1.*^200+1.*^200 I]", "1.414213562373095*^200"),
      (
        "Abs[1.*^250+1.*^250 I]^2",
        "1.9999999999999994751004975848061111585`15.653559774527023*^500",
      ),
      ("Exp[-10^400+0.]", "Underflow[]"),
      (
        "PDF[BinomialDistribution[2000,0.5],1000]",
        "0.01783901114585432",
      ),
      ("Sum[i,{i,1,5,0}]", "Sum[i, {i, 1, 5, 0}]"),
    ]);
  }

  #[test]
  fn iterators_and_products() {
    same(&[
      ("Product[i,{i,{1/3,2/3}}]", "2/9"),
      ("Product[f[i],{i,{a,b}}]", "f[a]*f[b]"),
      (
        "Product[i,{i,{10^20,10^30+1}}]",
        "100000000000000000000000000000100000000000000000000",
      ),
      (
        "Product[2i+1,{i,40}]",
        "6462013286957625464523030270184970433494674741834234775390625",
      ),
      (
        "Product[2^70+i,{i,3}]",
        "1645504557321206042163331962006799488660824746493650890437689350",
      ),
      ("Product[i,{i,1,2,1/2}]", "3"),
      ("Product[i,{i,1,5/2}]", "2"),
      ("Product[i,{i,1/2,5/2}]", "15/8"),
      ("Product[i+x,{i,1/2,5/2}]", "(1/2 + x)*(3/2 + x)*(5/2 + x)"),
      ("Product[i,{i,1,5,0}]", "Product[i, {i, 1, 5, 0}]"),
      ("Product[f[i],{i,1,3,x}]", "Product[f[i], {i, 1, 3, x}]"),
      ("Product[i,{i,3.5}]", "6"),
      ("Product[i 1.,{i,10}]", "3.6288*^6"),
      ("Product[0.1 i,{i,7}]", "0.0005040000000000003"),
      ("Sum[i,{i,1/2,5/2}]", "9/2"),
      ("Sum[i,{i,1,5,0}]", "Sum[i, {i, 1, 5, 0}]"),
      ("Product[i,{i,2,n,2}]", "2^Floor[n/2]*Gamma[1 + Floor[n/2]]"),
      (
        "PDF[BinomialDistribution[2000,0.5],1000]",
        "0.01783901114585432",
      ),
      (
        "PDF[NegativeBinomialDistribution[1000,0.5],1000]",
        "0.00891950557292716",
      ),
      ("Table[i,{i,1,1,0}]", "{1}"),
      ("Sum[i,{i,1,1,0}]", "1"),
      ("Sum[i,{i,1,5,0.}]", "Sum[i, {i, 1, 5, 0.}]"),
      ("Range[1,1,0]", "{1}"),
      ("Product[i,{i,a,a+3}]", "a*(1 + a)*(2 + a)*(3 + a)"),
      (
        r#"Table[i,{i,Quantity[1,"m"],Quantity[3,"m"]}]"#,
        r#"{Quantity[1, "Meters"], Quantity[2, "Meters"], Quantity[3, "Meters"]}"#,
      ),
      (
        r#"Range[Quantity[1,"m"],Quantity[3,"m"]]"#,
        r#"{Quantity[1, "Meters"], Quantity[2, "Meters"], Quantity[3, "Meters"]}"#,
      ),
    ]);
  }

  #[test]
  fn map_at_the_head_and_string_trim_conditions() {
    same(&[
      (
        r#"StringTrim["Hello World", x_ /; x == "a"]"#,
        r#""Hello World""#,
      ),
      (
        r#"StringTrim["aaHello Worlda", x_ /; x == "a"]"#,
        r#""aaHello Worlda""#,
      ),
      ("MapAt[f, {}, -1]", "f[List][]"),
      ("MapAt[f, {a}, -2]", "f[List][a]"),
      ("MapAt[f, {a,b}, -3]", "f[List][a, b]"),
      (r#"StringTrim["aab", x_ /; True]"#, r#""a""#),
      (r#"StringTrim["aab", (x_ /; x == "a")..]"#, r#""aab""#),
      (r#"StringTrim["aab", x:"a" /; True]"#, r#""ab""#),
      (r#"StringTrim["aab", x_?(#=="a"&)]"#, r#""ab""#),
      (r#"StringTrim["aab", "a"~~(x_ /; x=="a")]"#, r#""aab""#),
      (r#"StringTrim["aab", {x_ /; x == "a","b"}]"#, r#""aa""#),
      (r#"MapAt[f, <|"a"->1,"b"->2|>, -3]"#, "f[Association][1, 2]"),
      (r#"MapAt[f, <|"a"->1,"b"->2|>, 0]"#, "f[Association][1, 2]"),
    ]);
  }

  #[test]
  fn string_pattern_tests_apply_to_each_character() {
    same(&[
      (r#"StringCases["aab", x_?(#=="a"&)]"#, r#"{"a", "a"}"#),
      (r#"StringCases["aab", _?(#=="a"&)]"#, r#"{"a", "a"}"#),
      (r#"StringCases["aab", x__?(#=="a"&)]"#, r#"{"aa"}"#),
      (r#"StringMatchQ["aab", __?(MemberQ[{"a","b"},#]&)]"#, "True"),
      (r#"StringSplit["a1b2c",_?(#=="1"&)]"#, r#"{"a", "b2c"}"#),
      (r#"StringCases["a1b2c",_?(#=="1"&)~~_]"#, r#"{"1b"}"#),
      (r#"StringReplace["aab", _?(#=="a"&)->"z"]"#, r#""zzb""#),
      (
        r#"StringReplace["aab", x_?(#=="a"&):>x<>"z"]"#,
        r#""azazb""#,
      ),
      (r#"StringPosition["aab", _?(#=="a"&)]"#, "{{1, 1}, {2, 2}}"),
      (
        r#"StringPosition["aab", x_?(#=="a"&), Overlaps->All]"#,
        "{{1, 1}, {2, 2}}",
      ),
      (r#"StringCount["aab", _?(#=="a"&)]"#, "2"),
      (r#"StringContainsQ["aab", _?(#=="b"&)]"#, "True"),
      (r#"StringEndsQ["aab", _?(#=="b"&)]"#, "True"),
      (r#"StringDelete["aab", _?(#=="a"&)]"#, r#""b""#),
      (
        r#"StringCases["a1b22", _?(ToCharacterCode[#][[1]]>97&)..]"#,
        r#"{"b"}"#,
      ),
      (r#"StringCases["abc", _?(True&)]"#, r#"{"a", "b", "c"}"#),
      (r#"StringTrim["aab", __?(#=="a"&)]"#, r#""b""#),
      (r#"StringCases["aab", x:(_?(#=="a"&))]"#, r#"{"a", "a"}"#),
      (r#"StringCases["aab", x:_?(#=="a"&)]"#, r#"{"a", "a"}"#),
      (
        r#"StringCases["aab", x:_?(#=="a"&):>f[x]]"#,
        r#"{f["a"], f["a"]}"#,
      ),
      (r#"StringCases["aab", ("a"|"b")?(#=="b"&)]"#, r#"{"b"}"#),
      (
        r#"StringCases["abcab", {_?(#=="a"&),"c"}]"#,
        r#"{"a", "c", "a"}"#,
      ),
      (
        r#"StringCases["a1", _?(NumberQ[ToExpression[#]]&)]"#,
        r#"{"1"}"#,
      ),
      (
        r#"StringCases[{"aab","b"}, _?(#=="b"&)]"#,
        r#"{{"b"}, {"b"}}"#,
      ),
      (
        r#"StringCases["aab", _?(MemberQ[{"a","b"},#]&)]"#,
        r#"{"a", "a", "b"}"#,
      ),
      (
        r#"StringCases["aab", _?(MemberQ[{"a","c"},#]&)]"#,
        r#"{"a", "a"}"#,
      ),
      (
        r#"f1[c_]:=MemberQ[{"a"},c];StringCases["aab", _?f1]"#,
        r#"{"a", "a"}"#,
      ),
      (r#"StringCases["aab", _?(#==="a"&)]"#, r#"{"a", "a"}"#),
      (
        r#"StringCases["aab", _?(Function[c,c==="a"])]"#,
        r#"{"a", "a"}"#,
      ),
      (
        r#"StringCases["aab", _?(StringMatchQ[#,"a"]&)]"#,
        r#"{"a", "a"}"#,
      ),
      (
        r#"StringCases["aab", _?(StringMatchQ["a"])]"#,
        r#"{"a", "a"}"#,
      ),
      (r#"StringCases["aab", _?(MatchQ["a"])]"#, r#"{"a", "a"}"#),
      (r#"StringCases["aab", _?(MatchQ[#,"a"]&)]"#, r#"{"a", "a"}"#),
      (r#"StringMatchQ["aab", __?(#==="a"||#==="b"&)]"#, "True"),
      (
        r#"StringReplace["a1 b", _?(!LetterQ[#]&)->"-"]"#,
        r#""a--b""#,
      ),
      (
        r#"StringCases["aab", _?(If[#=="a",True,False]&)]"#,
        r#"{"a", "a"}"#,
      ),
      (
        r#"StringCases["a1b", _?(StringMatchQ[#,DigitCharacter]&)]"#,
        r#"{"1"}"#,
      ),
      (r#"StringCases["aab", _?(FreeQ[#,"a"]&)]"#, r#"{"b"}"#),
      (r#"StringCases["aab", _?(StringQ)]"#, r#"{"a", "a", "b"}"#),
      (
        r#"StringCases["aab", _?(StringQ[#]&)]"#,
        r#"{"a", "a", "b"}"#,
      ),
      (
        r#"StringCases["aab", _?(StringLength[#]==1&)]"#,
        r#"{"a", "a", "b"}"#,
      ),
      (r#"StringCases["abc", "ab"?(True&)]"#, r#"{"ab"}"#),
      (
        r#"StringCases["a1b22", (DigitCharacter)?(#=="2"&)]"#,
        r#"{"2", "2"}"#,
      ),
      (r#"StringCases["a1b22", ({"a","b"})?(#=="a"&)]"#, r#"{"a"}"#),
    ]);
  }

  #[test]
  fn invalid_iterators_and_positions_report() {
    reports(
      "Table[i, {3, i}]",
      "Table[i, {3, i}]",
      &["Table::itraw: Raw object 3 cannot be used as an iterator."],
    );
    reports(
      "MapAt[f, <|\"a\" -> 1|>, 5]",
      "MapAt[f, <|a -> 1|>, 5]",
      &["MapAt::partw: Part {5} of <|a -> 1|> does not exist."],
    );
    reports(
      "MapAt[f, <|\"a\" -> 1|>, \"z\"]",
      "MapAt[f, <|a -> 1|>, z]",
      &["MapAt::partw: Part {z} of <|a -> 1|> does not exist."],
    );
  }

  #[test]
  fn a_zero_step_reports_the_division() {
    for head in ["Sum", "Product"] {
      clear_state();
      let call = format!("{head}[i, {{i, 1, 5, 0}}]");
      let r = interpret_with_stdout(&call).unwrap();
      assert_eq!(r.result, call);
      assert_eq!(r.warnings.len(), 1, "{:?}", r.warnings);
      assert!(r.warnings[0].contains("Power::infy"), "{:?}", r.warnings);
    }
  }
}
