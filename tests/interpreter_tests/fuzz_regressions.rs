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

/// Checks that each input is within `10^tolerance` of a value and that it reports
/// nothing.
fn numerically(cases: &[(&str, &str, i32)]) {
  for (input, value, tolerance) in cases {
    clear_state();
    let r = interpret_with_stdout(&format!(
      "Max[Abs[({input}) - ({value})]] < 10^{tolerance}"
    ))
    .unwrap();
    assert_eq!(r.result, "True", "{input}");
    assert!(r.warnings.is_empty(), "{input}: {:?}", r.warnings);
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
  fn join_and_clip_report_unusable_arguments() {
    reports(
      "Join[{f[a]}, {g[b]}, 2]",
      "Join[{f[a]}, {g[b]}, 2]",
      &[
        "Join::headsd: Expression {g[b]} at position 2 is expected to have head f for all expressions at level 2.",
      ],
    );
    reports(
      "Join[{}, {{a}}, 2]",
      "Join[{}, {{a}}, 2]",
      &[
        "Join::normal1: Expression {} at position 1 is expected to have nonatomic subexpression at level 2.",
      ],
    );
    reports(
      "Join[<|a -> 1|>, {b -> 3}]",
      "Join[<|a -> 1|>, {b -> 3}]",
      &[
        "Join::incpt: Incompatible elements in Join[<|a -> 1|>, {b -> 3}] cannot be joined.",
      ],
    );
    reports(
      "Clip[{a, f[I]}, {0, 1}]",
      "Clip[{a, f[I]}, {0, 1}]",
      &[
        "Clip::ncompl: Symbolic or noncomplex numerical arguments are expected.",
      ],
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

  #[test]
  fn simplify_applies_the_pythagorean_relations() {
    same(&[
      ("Simplify[1-Sin[x]^2]", "Cos[x]^2"),
      ("Simplify[1-Cos[x]^2]", "Sin[x]^2"),
      ("Simplify[Cos[x]^2-1]", "-Sin[x]^2"),
      ("Simplify[Sin[x]^2-1]", "-Cos[x]^2"),
      ("Simplify[Sec[x]^2-1]", "Tan[x]^2"),
      ("Simplify[Csc[x]^2-1]", "Cot[x]^2"),
      ("Simplify[1-Sec[x]^2]", "-Tan[x]^2"),
      ("Simplify[1-Csc[x]^2]", "-Cot[x]^2"),
      ("Simplify[-1-Tan[x]^2]", "-Sec[x]^2"),
      ("Simplify[2-2Sin[x]^2]", "2*Cos[x]^2"),
      ("Simplify[a-a Sin[x]^2]", "a*Cos[x]^2"),
      ("Simplify[1+Sinh[x]^2]", "Cosh[x]^2"),
      ("Simplify[Cosh[x]^2-1]", "Sinh[x]^2"),
      ("Simplify[1-Cosh[x]^2]", "-Sinh[x]^2"),
      ("Simplify[Coth[x]^2-1]", "Csch[x]^2"),
      ("Simplify[1-Coth[x]^2]", "-Csch[x]^2"),
      ("Simplify[Tanh[x]^2-1]", "-Sech[x]^2"),
      ("Simplify[1-Sech[x]^2]", "Tanh[x]^2"),
      ("Simplify[1+Csch[x]^2]", "Coth[x]^2"),
      ("Simplify[Csc[x]^2-Cot[x]^2]", "1"),
      ("Simplify[Tan[x]^2-Sec[x]^2]", "-1"),
      ("Simplify[Tanh[x]^2+Sech[x]^2]", "1"),
      ("Simplify[Coth[x]^2-Csch[x]^2]", "1"),
      ("Simplify[Sin[x]^2/(1-Cos[x]^2)]", "1"),
      ("Simplify[Sin[x]^2/(1-Sin[x]^2)]", "Tan[x]^2"),
      ("Simplify[(1-Sin[x]^2)/Cos[x]]", "Cos[x]"),
      ("Simplify[Sqrt[1-Sin[x]^2]]", "Sqrt[Cos[x]^2]"),
      ("Simplify[(1-Sin[x]^2)^2]", "Cos[x]^4"),
      ("Simplify[1/(1+Tan[x]^2)]", "Cos[x]^2"),
      ("Simplify[(1+Tan[2x+1]^2)y]", "y*Sec[1 + 2*x]^2"),
      ("Simplify[1-2Sin[x]^2]", "Cos[2*x]"),
      ("Simplify[2Cos[x]^2-1]", "Cos[2*x]"),
      ("Simplify[Cosh[x]^2+Sinh[x]^2]", "Cosh[2*x]"),
      ("Simplify[f[1-Sin[x]^2]]", "f[Cos[x]^2]"),
      ("Simplify[{1-Sin[x]^2,1+Tan[x]^2}]", "{Cos[x]^2, Sec[x]^2}"),
      ("FullSimplify[1-Sin[x]^2]", "Cos[x]^2"),
      ("FullSimplify[1+Tan[x]^2]", "Sec[x]^2"),
      ("FullSimplify[Sec[x]^2-1]", "Tan[x]^2"),
      ("FullSimplify[1-Tanh[x]^2]", "Sech[x]^2"),
      ("FullSimplify[Sec[x]^2-Tan[x]^2]", "1"),
      ("Simplify[1/Cos[x]^2-1]", "Tan[x]^2"),
      ("Simplify[1/Cos[x]^2-Tan[x]^2]", "1"),
      ("Simplify[Sin[x]-Sin[x]^3]", "Cos[x]^2*Sin[x]"),
      ("Simplify[Cos[x]-Cos[x]^3]", "Cos[x]*Sin[x]^2"),
      ("Simplify[Tan[x]+Tan[x]^3]", "Sec[x]^2*Tan[x]"),
      ("Simplify[1+Tan[x]^2]", "Sec[x]^2"),
      ("Simplify[1+Cot[x]^2]", "Csc[x]^2"),
      ("Simplify[Sin[x]^2+Cos[x]^2+Cot[x]^2]", "Csc[x]^2"),
      ("Simplify[Sin[x]^2+Cos[x]^2+Sinh[x]^2]", "Cosh[x]^2"),
      ("Simplify[Sec[x]^2-Tan[x]^2]", "1"),
      ("Simplify[a Sin[x]^2+a Cos[x]^2+Tan[x]^2 a]", "a*Sec[x]^2"),
      ("Simplify[1-Tanh[x]^2]", "Sech[x]^2"),
      ("Simplify[Sin[x]^2+Cos[x]^2-Sin[y]^2]", "Cos[y]^2"),
    ]);
  }

  #[test]
  fn special_arguments_and_moduli() {
    same(&[
      ("CatalanNumber[1/2]", "8/(3*Pi)"),
      ("CatalanNumber[3/2]", "64/(15*Pi)"),
      ("CatalanNumber[-1/2]", "ComplexInfinity"),
      ("CatalanNumber[5/2]", "1024/(105*Pi)"),
      ("CatalanNumber[-3/2]", "ComplexInfinity"),
      ("Factorial2[-2]", "ComplexInfinity"),
      ("Factorial2[-4]", "ComplexInfinity"),
      ("Factorial2[-2.]", "ComplexInfinity"),
      ("Factorial2[Infinity]", "Infinity"),
      ("DiagonalMatrix[{a,b},1,{2,3}]", "{{0, a, 0}, {0, 0, b}}"),
      (
        "DiagonalMatrix[{a,b},0,{3,3}]",
        "{{a, 0, 0}, {0, b, 0}, {0, 0, 0}}",
      ),
      ("DiagonalMatrix[{a,b},-1,{3,2}]", "{{0, 0}, {a, 0}, {0, b}}"),
      ("DiagonalMatrix[{a,b},0,{1,1}]", "{{a}}"),
      (
        "DiagonalMatrix[{a,b,c},-1,{2,5}]",
        "{{0, 0, 0, 0, 0}, {a, 0, 0, 0, 0}}",
      ),
      ("PolynomialGCD[x^2-y^2,x-y,Modulus->2]", "x + y"),
      ("PolynomialGCD[x^2-y^2,x-y,Modulus->3]", "x + 2*y"),
      ("PolynomialGCD[2x^2-2y^2,4x-4y,Modulus->7]", "x + 6*y"),
      ("PolynomialGCD[x^2 y-y,x y+y,Modulus->5]", "y + x*y"),
      ("PolynomialGCD[x+y,x-y,Modulus->2]", "x + y"),
      (
        "PolynomialGCD[(x+y z)^2(x-1),(x+y z)(y+2),Modulus->5]",
        "x + y*z",
      ),
      ("PolynomialGCD[x y,y z,x y z,Modulus->3]", "y"),
      ("PolynomialGCD[x y+1,y z+1,Modulus->3]", "1"),
      ("PolynomialGCD[3x y+3y,x+1,Modulus->3]", "1 + x"),
      ("PolynomialGCD[2x+2y,2,Modulus->3]", "1"),
      ("PolynomialGCD[a x+a,b x+b,Modulus->7]", "1 + x"),
      ("PolynomialGCD[y^2-x^2,y-x,Modulus->5]", "x + 4*y"),
      ("PolynomialGCD[2 y+x^2 y,y^2,Modulus->5]", "y"),
      ("PolynomialGCD[x/2+y/2,x^2-y^2,Modulus->5]", "x + y"),
      (
        "PolynomialGCD[(3y+2)(x+1),(3y+2)(x+4),Modulus->7]",
        "2 + 3*y",
      ),
      (
        "PolynomialGCD[(3y+2x)(x+1),(3y+2x)(x+4),Modulus->7]",
        "2*x + 3*y",
      ),
      (
        "PolynomialGCD[(y+2x+1)(x+z),(y+2x+1)(x+4),Modulus->7]",
        "1 + 2*x + y",
      ),
      ("PolynomialGCD[(y+2)(x+z),(3y+6)(x+4),Modulus->7]", "2 + y"),
    ]);
  }

  #[test]
  fn join_at_a_level_and_clip() {
    same(&[
      (
        "Join[{{x, -Infinity}}, {{3}, {3}, {y}}, 2]",
        "{{x, -Infinity, 3}, {3}, {y}}",
      ),
      (
        "Join[{{a}},{{b},{c}},{{d},{e},{g}},2]",
        "{{a, b, d}, {c, e}, {g}}",
      ),
      (
        "Join[{}, {{x, 2.5, a}, {Pi, True, I}}, 2]",
        "Join[{}, {{x, 2.5, a}, {Pi, True, I}}, 2]",
      ),
      ("Join[{},{},2]", "Join[{}, {}, 2]"),
      ("Join[{f[a]},{f[b]},2]", "{f[a, b]}"),
      ("Join[{{{a}}},{{{b}},{{c}}},3]", "{{{a, b}}, {{c}}}"),
      ("Join[{a},{b},0]", "Join[{a}, {b}, 0]"),
      ("Join[{a b},{c d},2]", "{a*b*c*d}"),
      ("Join[{a+b},{c+d},2]", "{a + b + c + d}"),
      ("Join[f[{a}],f[{b}],2]", "f[{a, b}]"),
      ("Join[f[{a},{c}],f[{b}],2]", "f[{a, b}, {c}]"),
      ("Join[{{}},{{b},{c}},2]", "{{b}, {c}}"),
      ("Join[{a->b},{c->d},2]", "{Rule[a, b, c, d]}"),
      ("Join[{<|a->1|>},{<|b->2|>},2]", "{<|a -> 1, b -> 2|>}"),
      ("Join[{a^b},{c^d},2]", "{a^b^c^d}"),
      ("Join[{f[a],f[b]},{f[c],f[d]},2]", "{f[a, c], f[b, d]}"),
      ("Clip[5,{0,3},{I,2}]", "Clip[5, {0, 3}, {I, 2}]"),
    ]);
  }

  #[test]
  fn data_checks_carlson_and_polynomial_variables() {
    same(&[
      ("CarlsonRE[0,f]", "(2*Sqrt[f])/Pi"),
      ("CarlsonRE[f,0]", "(2*Sqrt[f])/Pi"),
      ("CarlsonRE[x,x]", "Sqrt[x]"),
      ("CarlsonRE[0,0]", "0"),
      ("CarlsonRE[x,4]", "CarlsonRE[4, x]"),
      ("CarlsonRC[-Infinity,9]", "0"),
      ("CarlsonRC[Infinity,9]", "0"),
      (
        "CarlsonRC[x,x]",
        "Piecewise[{{ComplexInfinity, Re[x] <= 0 && Im[x] == 0}}, 1/Sqrt[x]]",
      ),
      ("CarlsonRC[2,Infinity]", "0"),
      ("CarlsonRK[0,f]", "ComplexInfinity"),
      ("CarlsonRK[x,x]", "1/Sqrt[x]"),
      ("Construct[a]", "a[]"),
      ("Construct[{1}]", "{1}[]"),
      ("Norm[{1.,2.},{6}]", "Norm[{1., 2.}, {6}]"),
      ("Norm[{1,2},{6}]", "Norm[{1, 2}, {6}]"),
      ("Norm[{1.5,2},x]", "(1.5^x + 2.^x)^x^(-1)"),
      ("Norm[{1,2},I]", "Norm[{1, 2}, I]"),
      ("Norm[{1,2},-Infinity]", "Norm[{1, 2}, -Infinity]"),
      ("Normalize[a->1]", "Normalize[a -> 1]"),
      ("Normalize[x]", "Normalize[x]"),
      ("Normalize[f[x]]", "Normalize[f[x]]"),
      (r#"Normalize["a"]"#, r#"Normalize["a"]"#),
      ("Normalize[True]", "Normalize[True]"),
      ("Normalize[<|a->1|>]", "Normalize[<|a -> 1|>]"),
      ("Tr[{0,6,7},2+I]", "(2 + I)[0, 6, 7]"),
      ("Tr[{{a,b},{c,d}},#1&]", "a"),
      ("Tr[{a,b},x+y]", "(x + y)[a, b]"),
      ("Tr[{a,b},#1+#2&]", "a + b"),
      ("DuplicateFreeQ[<|a->0,b->5|>]", "True"),
      ("DuplicateFreeQ[<|a->0,b->0|>]", "False"),
      ("DuplicateFreeQ[{6,1},{a,c,c},10]", "True"),
      ("DuplicateFreeQ[{1,1},3,4]", "True"),
      ("JacobiNS[-0.1,m]", "-JacobiNS[0.1, m]"),
      ("JacobiSN[-0.1,m]", "-JacobiSN[0.1, m]"),
      ("JacobiCN[-0.1,m]", "JacobiCN[0.1, m]"),
      ("JacobiCS[-0.1,m]", "-JacobiCS[0.1, m]"),
      ("CarlsonRK[0,0]", "ComplexInfinity"),
      ("CarlsonRK[y,x]", "CarlsonRK[x, y]"),
      ("CarlsonRK[0,4]", "ComplexInfinity"),
      ("CarlsonRK[4,4]", "1/2"),
      ("CarlsonRK[4,0.]", "ComplexInfinity"),
      ("CarlsonRK[-4,-4]", "-1/2*I"),
      ("CarlsonRK[Infinity,2]", "0"),
      ("CarlsonRK[2.,2.]", "0.7071067811865475"),
      ("CarlsonRE[Infinity,2]", "Infinity"),
      ("CarlsonRE[0,4]", "4/Pi"),
      ("CarlsonRE[4,4]", "2"),
      ("CarlsonRE[-4,-4]", "2*I"),
      ("CarlsonRE[2,1]", "CarlsonRE[1, 2]"),
      ("CarlsonRC[-4,-4]", "ComplexInfinity"),
      ("CarlsonRC[ComplexInfinity,2]", "0"),
      ("CarlsonRC[x,Infinity]", "0"),
      ("CarlsonRC[2.,Infinity]", "0"),
      ("CarlsonRC[Infinity,Infinity]", "0"),
      ("CarlsonRF[Infinity,1,2]", "CarlsonRF[1, 2, Infinity]"),
      ("CarlsonRD[Infinity,1,2]", "CarlsonRD[1, Infinity, 2]"),
      ("CarlsonRG[Infinity,1,2]", "CarlsonRG[1, 2, Infinity]"),
      ("JacobiND[-2.5,m]", "JacobiND[2.5, m]"),
      ("JacobiAmplitude[-0.1,m]", "-JacobiAmplitude[0.1, m]"),
      ("EllipticF[-0.2,m]", "-EllipticF[0.2, m]"),
      ("EllipticE[-0.2,m]", "-EllipticE[0.2, m]"),
      ("EllipticPi[n,-x,m]", "-EllipticPi[n, x, m]"),
      ("EllipticPi[n,-2,m]", "-EllipticPi[n, 2, m]"),
      ("SphericalHankelH1[-1,x]", "SphericalHankelH1[-1, x]"),
      ("SphericalHankelH1[-1,2]", "SphericalHankelH1[-1, 2]"),
      ("ArcTanDegrees[{a}]", "{ArcTanDegrees[a]}"),
      ("ArcTanDegrees[{1,a}]", "{45, ArcTanDegrees[a]}"),
      ("ArcSinDegrees[{a}]", "{ArcSinDegrees[a]}"),
      ("SinDegrees[{a,30}]", "{SinDegrees[a], 1/2}"),
      ("ZTransform[{b,a},n,z]", "{(b*z)/(-1 + z), (a*z)/(-1 + z)}"),
      ("ZTransform[{b,2^n},n,z]", "{(b*z)/(-1 + z), z/(-2 + z)}"),
      (
        "InverseZTransform[{z/(z-1),z},z,n]",
        "{1, InverseZTransform[z, z, n]}",
      ),
      (
        "FourierTransform[{Exp[-t^2],1},t,w]",
        "{1/(Sqrt[2]*E^(w^2/4)), Sqrt[2*Pi]*DiracDelta[w]}",
      ),
      (
        "GeneratingFunction[{1,n},n,x]",
        "{(1 - x)^(-1), x/(-1 + x)^2}",
      ),
      ("GeneratingFunction[{1,n}]", "GeneratingFunction[{1, n}]"),
      (
        "MellinTransform[{Exp[-t],1},t,s]",
        "{Gamma[s], 2*Pi*DiracDelta[I*s]}",
      ),
      ("SumConvergence[{1/n,1/n^2},n]", "{False, True}"),
      (
        "PolynomialReduce[{x^2,x},{x-1},x]",
        "{{{1 + x}, 1}, {{1}, 1}}",
      ),
      ("PolynomialReduce[{x^2},{x-1}]", "{{{1 + x}, 1}}"),
      (
        "PolynomialQuotient[{x^2,x^3},x-1,x]",
        "PolynomialQuotient[{x^2, x^3}, -1 + x, x]",
      ),
      ("Apart[x,5]", "Apart[x, 5]"),
      (
        "Apart[{1/(x^2-1),a},1]",
        "{Apart[(-1 + x^2)^(-1), 1], Apart[a, 1]}",
      ),
      ("Apart[Length,5]", "Apart[Length, 5]"),
      ("CauchyMatrix[{a,a}]", "CauchyMatrix[{a, a}]"),
      ("StringExtract[{b,b,c},2]", "StringExtract[{b, b, c}, 2]"),
      ("BooleanConvert[6,1]", "6"),
      ("Binomial[-1,10^20]", "Binomial[-1, 100000000000000000000]"),
      ("Binomial[-2,10^20]", "Binomial[-2, 100000000000000000000]"),
      ("FactorInteger[0,a]", "{{0, 1}}"),
      ("Kurtosis[{{1},{1,7,6,7}}]", "Kurtosis[{{1}, {1, 7, 6, 7}}]"),
      ("Skewness[{{1},{1,7}}]", "Skewness[{{1}, {1, 7}}]"),
      ("Moment[{{1},{1,7}},2]", "Moment[{{1}, {1, 7}}, 2]"),
      (
        "Kurtosis[{a,b}]",
        "(2*((a + (-a - b)/2)^4 + ((-a - b)/2 + b)^4))/((a + (-a - b)/2)^2 + ((-a - b)/2 + b)^2)^2",
      ),
      ("CountRoots[5,{x,0,a}]", "CountRoots[5, {x, 0, a}]"),
    ]);
  }

  #[test]
  fn transforms_moments_and_norms_of_odd_arguments() {
    same(&[
      (
        "ExponentialGeneratingFunction[{1,n}]",
        "ExponentialGeneratingFunction[{1, n}]",
      ),
      ("ZTransform[{1,n}]", "ZTransform[{1, n}]"),
      ("InverseZTransform[{1,n}]", "InverseZTransform[{1, n}]"),
      ("ExponentialGeneratingFunction[{1,n},n,x]", "{E^x, E^x*x}"),
      (
        "FourierSinTransform[{Exp[-t],1/t},t,w]",
        "{(Sqrt[2/Pi]*w)/(1 + w^2), Sqrt[Pi/2]*Sign[w]}",
      ),
      (
        "FourierCosTransform[{Exp[-t],1/t},t,w]",
        "{Sqrt[2/Pi]/(1 + w^2), FourierCosTransform[t^(-1), t, w]}",
      ),
      (
        "InverseFourierSinTransform[{Exp[-w],1/w},w,t]",
        "{(Sqrt[2/Pi]*t)/(1 + t^2), Sqrt[Pi/2]*Sign[t]}",
      ),
      (
        "InverseMellinTransform[{Gamma[s],Gamma[s+1]},s,x]",
        "{E^(-x), x/E^x}",
      ),
      ("InverseLaplaceTransform[{1/s,1/s^2},s,t]", "{1, t}"),
      (
        "FourierCoefficient[{t,1},t,n]",
        "{Piecewise[{{0, n == 0}}, (I*(-1)^n)/n], DiscreteDelta[n]}",
      ),
      (
        "FourierSinCoefficient[{t,1},t,n]",
        "{(-2*(-1)^n)/n, (-2*(-1 + (-1)^n))/(n*Pi)}",
      ),
      ("SeriesCoefficient[{Exp[x],Sin[x]},{x,0,3}]", "{1/6, -1/6}"),
      ("SumConvergence[{},n]", "{}"),
      ("SumConvergence[{1/n,{1/n^2}},n]", "{False, {True}}"),
      ("ZTransform[{{1,n}},n,z]", "{{z/(-1 + z), z/(-1 + z)^2}}"),
      (
        "PolynomialReduce[{x^2,{x}},{x-1},x]",
        "{{{1 + x}, 1}, {{{1}, 1}}}",
      ),
      ("PolynomialReduce[{},{x-1},x]", "{}"),
      (
        "PolynomialQuotient[x^2,{x-1},x]",
        "PolynomialQuotient[x^2, {-1 + x}, x]",
      ),
      (
        "PolynomialRemainder[{x^2,x^3},x-1,x]",
        "PolynomialRemainder[{x^2, x^3}, -1 + x, x]",
      ),
      (
        "PolynomialQuotientRemainder[{x^2,x^3},x-1,x]",
        "PolynomialQuotientRemainder[{x^2, x^3}, -1 + x, x]",
      ),
      (
        "PolynomialExtendedGCD[{x^2,x^3},x-1,x]",
        "PolynomialExtendedGCD[{x^2, x^3}, -1 + x, x]",
      ),
      ("SinDegrees[{{a}}]", "{{SinDegrees[a]}}"),
      ("SinDegrees[{x,2.}]", "{SinDegrees[x], 0.03489949670250097}"),
      (
        "CotDegrees[{b,45,-a}]",
        "{CotDegrees[b], 1, -CotDegrees[a]}",
      ),
      ("ArcSecDegrees[{b,2}]", "{ArcSecDegrees[b], 60}"),
      (
        "PolynomialRemainder[x^2,{x-1},x]",
        "PolynomialRemainder[x^2, {-1 + x}, x]",
      ),
      ("PolynomialQuotient[1/x,x,x]", "x^(-2)"),
      ("PolynomialRemainder[1/x,x,x]", "0"),
      ("PolynomialQuotientRemainder[1/x,x,x]", "{x^(-2), 0}"),
      (
        "PolynomialExtendedGCD[1/x,x,x]",
        "PolynomialExtendedGCD[x^(-1), x, x]",
      ),
      ("PolynomialQuotient[x,0,x]", "PolynomialQuotient[x, 0, x]"),
      ("PolynomialRemainder[x,0,x]", "PolynomialRemainder[x, 0, x]"),
      (
        "PolynomialQuotientRemainder[x,0,x]",
        "PolynomialQuotientRemainder[x, 0, x]",
      ),
      (
        "PolynomialQuotient[x^a,x,x]",
        "PolynomialQuotient[x^a, x, x]",
      ),
      (
        "PolynomialQuotient[{y},x,x]",
        "PolynomialQuotient[{y}, x, x]",
      ),
      ("PolynomialQuotient[(x+1)/x,x,x]", "(1 + x)/x^2"),
      ("PolynomialRemainder[(x+1)/x,x,x]", "0"),
      ("PolynomialQuotient[x^2+1/x,x+1,x]", "(1 - x + x^2)/x"),
      ("PolynomialRemainder[x^2+1/x,x+1,x]", "0"),
      ("PolynomialQuotient[x^2,1/x,x]", "x^3"),
      ("PolynomialRemainder[x^2,1/x,x]", "0"),
      ("PolynomialQuotient[x^2/(x+1),x,x]", "x/(1 + x)"),
      ("PolynomialQuotient[1/(x+1),x^2,x]", "(1 + x)^(-1)"),
      ("PolynomialRemainder[1/(x+1),x^2,x]", "1 - x"),
      ("PolynomialQuotient[x^3,1/(x+1),x]", "x^3 + x^4"),
      ("PolynomialRemainder[x^3,1/(x+1),x]", "0"),
      (
        "PolynomialQuotient[Sqrt[x],x,x]",
        "PolynomialQuotient[Sqrt[x], x, x]",
      ),
      ("PolynomialRemainder[Sin[x]+x,x,x]", "Sin[x]"),
      ("PolynomialQuotient[x Sin[x],x,x]", "Sin[x]"),
      (
        "PolynomialQuotientRemainder[x^a,x,x]",
        "PolynomialQuotientRemainder[x^a, x, x]",
      ),
      (
        "PolynomialRemainder[x^a,x,x]",
        "PolynomialRemainder[x^a, x, x]",
      ),
      (
        "PolynomialExtendedGCD[x^a,x,x]",
        "PolynomialExtendedGCD[x^a, x, x]",
      ),
      (
        "PolynomialExtendedGCD[{x},x,x]",
        "PolynomialExtendedGCD[{x}, x, x]",
      ),
      ("PolynomialQuotient[f[x],x,f[x]]", "f[x]/x"),
      ("PolynomialQuotient[f[y]^2,f[y],f[y]]", "f[y]"),
      ("PolynomialRemainder[f[y]^2+1,f[y],f[y]]", "1"),
      (
        "PolynomialQuotientRemainder[f[y]^2+1,f[y],f[y]]",
        "{f[y], 1}",
      ),
      (
        "PolynomialExtendedGCD[f[y]^2+1,f[y],f[y]]",
        "{1, {1, -f[y]}}",
      ),
      ("PolynomialQuotient[x,0.,x]", "PolynomialQuotient[x, 0., x]"),
      ("PolynomialQuotient[0,0,x]", "PolynomialQuotient[0, 0, x]"),
      ("PolynomialQuotient[x,y-y,x]", "PolynomialQuotient[x, 0, x]"),
      ("PolynomialQuotient[1/x,x+1,x]", "x^(-1)"),
      ("PolynomialRemainder[1/x,x+1,x]", "-1"),
      ("PolynomialQuotient[1/x^2+x,x-1,x]", "(-1 - x + x^2)/x^2"),
      ("PolynomialRemainder[1/x^2+x,x-1,x]", "2"),
      ("PolynomialQuotient[1/x,1/x^2,x]", "x"),
      ("PolynomialRemainder[1/x,1/x^2,x]", "0"),
      ("PolynomialRemainder[x^3,(x+1)/x,x]", "-1"),
      ("PolynomialQuotient[x^3,(x+1)/x,x]", "x - x^2 + x^3"),
      ("PolynomialRemainder[1/(x+2),(x+1)/x,x]", "1"),
      ("PolynomialQuotient[1/(x+2),(x+1)/x,x]", "-(x/(2 + x))"),
      ("PolynomialRemainder[x^3+2,x^2/(x+1),x]", "2"),
      ("PolynomialQuotient[x^3+2,x^2/(x+1),x]", "x + x^2"),
      ("PolynomialRemainder[1/(x (x+1)),x (x-1),x]", "1/(2*x)"),
      ("PolynomialRemainder[y/(x+y),x^2,x]", "1 - x/y"),
      ("PolynomialRemainder[1/x,2,x]", "0"),
      ("PolynomialQuotient[1/x,2,x]", "1/(2*x)"),
      (
        "PolynomialRemainder[E^x,x,x]",
        "PolynomialRemainder[E^x, x, x]",
      ),
      (
        "PolynomialQuotient[x E^x+1,x,x]",
        "PolynomialQuotient[1 + E^x*x, x, x]",
      ),
      (
        "PolynomialRemainder[2^x+x,x,x]",
        "PolynomialRemainder[2^x + x, x, x]",
      ),
      (
        "PolynomialRemainder[x^x+x,x,x]",
        "PolynomialRemainder[x + x^x, x, x]",
      ),
      (
        "PolynomialRemainder[x^1.,x,x]",
        "PolynomialRemainder[x^1., x, x]",
      ),
      (
        "PolynomialRemainder[x^2.,x,x]",
        "PolynomialRemainder[x^2., x, x]",
      ),
      (
        "PolynomialRemainder[1/Sqrt[x],x,x]",
        "PolynomialRemainder[1/Sqrt[x], x, x]",
      ),
      (
        "PolynomialRemainder[Sqrt[x+1],x,x]",
        "PolynomialRemainder[Sqrt[1 + x], x, x]",
      ),
      (
        "PolynomialRemainder[Sin[{x}],x,x]",
        "PolynomialRemainder[{Sin[x]}, x, x]",
      ),
      ("PolynomialQuotient[f[x] x^2+g[x],x,x]", "x*f[x]"),
      ("PolynomialRemainder[x,x,x[1]]", "0"),
      ("PolynomialQuotient[x[1]^2,x[1],x[1]]", "x[1]"),
      (
        "PolynomialRemainder[{x},{x},x]",
        "PolynomialRemainder[{x}, {x}, x]",
      ),
      (
        "PolynomialRemainder[x,{x},x]",
        "PolynomialRemainder[x, {x}, x]",
      ),
      (
        "PolynomialRemainder[1/x,0,x]",
        "PolynomialRemainder[x^(-1), 0, x]",
      ),
      ("PolynomialRemainder[1/x,x^2,x,Modulus->3]", "x^(-1)"),
      (
        "PolynomialQuotient[{x},x^2,x,Modulus->3]",
        "PolynomialQuotient[{x}, x^2, x, Modulus -> 3]",
      ),
      (
        "PolynomialRemainder[x^2,0,x,Modulus->3]",
        "PolynomialRemainder[x^2, 0, x, Modulus -> 3]",
      ),
      (
        "PolynomialRemainder[x^2,3,x,Modulus->3]",
        "PolynomialRemainder[x^2, 3, x, Modulus -> 3]",
      ),
      (
        "PolynomialQuotient[f[y]^2,f[y]+1,f[y],Modulus->3]",
        "2 + f[y]",
      ),
      (
        "PolynomialRemainder[1.5/(x+1),x^2,x]",
        "PolynomialRemainder[1.5/(1 + x), x^2, x]",
      ),
    ]);
  }

  #[test]
  fn apart_boolean_forms_and_cauchy_matrices() {
    same(&[
      (
        "CentralMoment[{a,b},2]",
        "((a + (-a - b)/2)^2 + ((-a - b)/2 + b)^2)/2",
      ),
      (
        "CentralMoment[{a,b},3]",
        "((a + (-a - b)/2)^3 + ((-a - b)/2 + b)^3)/2",
      ),
      (
        "CentralMoment[{a,b,c},2]",
        "((a + (-a - b - c)/3)^2 + (b + (-a - b - c)/3)^2 + ((-a - b - c)/3 + c)^2)/3",
      ),
      (
        "CentralMoment[{a,b},r]",
        "((a + (-a - b)/2)^r + ((-a - b)/2 + b)^r)/2",
      ),
      (
        "CentralMoment[{1,2,4},r]",
        "((-4/3)^r + (-1/3)^r + (5/3)^r)/3",
      ),
      ("CentralMoment[{1,2,4},1/2]", "(Sqrt[5/3] + I*Sqrt[3])/3"),
      ("CentralMoment[{a},2]", "0"),
      (
        "CentralMoment[{{a,b},{c,d}},2]",
        "{((a + (-a - c)/2)^2 + ((-a - c)/2 + c)^2)/2, ((b + (-b - d)/2)^2 + ((-b - d)/2 + d)^2)/2}",
      ),
      ("CentralMoment[{a,b},0]", "1"),
      ("CentralMoment[{a,b},1]", "0"),
      (
        "CentralMoment[{a,b},-1]",
        "((a + (-a - b)/2)^(-1) + ((-a - b)/2 + b)^(-1))/2",
      ),
      (
        "Kurtosis[{a,b,c}]",
        "(3*((a + (-a - b - c)/3)^4 + (b + (-a - b - c)/3)^4 + ((-a - b - c)/3 + c)^4))/((a + (-a - b - c)/3)^2 + (b + (-a - b - c)/3)^2 + ((-a - b - c)/3 + c)^2)^2",
      ),
      (
        "Kurtosis[{{a,b},{c,d}}]",
        "{(2*((a + (-a - c)/2)^4 + ((-a - c)/2 + c)^4))/((a + (-a - c)/2)^2 + ((-a - c)/2 + c)^2)^2, (2*((b + (-b - d)/2)^4 + ((-b - d)/2 + d)^4))/((b + (-b - d)/2)^2 + ((-b - d)/2 + d)^2)^2}",
      ),
      (
        "Kurtosis[{x,1}]",
        "(2*((1 + (-1 - x)/2)^4 + ((-1 - x)/2 + x)^4))/((1 + (-1 - x)/2)^2 + ((-1 - x)/2 + x)^2)^2",
      ),
      (
        "Skewness[{a,b}]",
        "(Sqrt[2]*((a + (-a - b)/2)^3 + ((-a - b)/2 + b)^3))/((a + (-a - b)/2)^2 + ((-a - b)/2 + b)^2)^(3/2)",
      ),
      (
        "Skewness[{1,2,x}]",
        "(Sqrt[3]*((1 + (-3 - x)/3)^3 + (2 + (-3 - x)/3)^3 + ((-3 - x)/3 + x)^3))/((1 + (-3 - x)/3)^2 + (2 + (-3 - x)/3)^2 + ((-3 - x)/3 + x)^2)^(3/2)",
      ),
      ("QuartileSkewness[{a,b}]", "QuartileSkewness[{a, b}]"),
      (
        "Cumulant[{a,b},2]",
        "((a + (-a - b)/2)^2 + ((-a - b)/2 + b)^2)/2",
      ),
      ("MedianDeviation[{a,b}]", "MedianDeviation[{a, b}]"),
      ("Apart[1/(x (x+1)),x^2]", "x^(-1) - (1 + x)^(-1)"),
      (
        "Apart[1/(f[y] (f[y]+1)),f[y]]",
        "f[y]^(-1) - (1 + f[y])^(-1)",
      ),
      ("Apart[1/(x (x+1)),Pi]", "1/(x*(1 + x))"),
      ("Apart[5,5]", "Apart[5, 5]"),
      (r#"Apart[1/(x (x+1)),"a"]"#, "1/(x*(1 + x))"),
      ("Apart[1/(x (x+1)),1/x]", "x^(-1) - (1 + x)^(-1)"),
      ("Apart[x+1,x y]", "Apart[1 + x, x*y]"),
      ("Apart[a==b,3]", "Apart[a == b, 3]"),
      ("Apart[1/(x (x+1)),x[1]]", "1/(x*(1 + x))"),
      ("CauchyMatrix[{1,1}]", "CauchyMatrix[{1, 1}]"),
      ("CauchyMatrix[{1,1},{2,3}]", "CauchyMatrix[{1, 1}, {2, 3}]"),
      ("CauchyMatrix[{1,2},{3,3}]", "CauchyMatrix[{1, 2}, {3, 3}]"),
      ("CauchyMatrix[{x,x+0}]", "CauchyMatrix[{x, x}]"),
      ("FactorInteger[1,a]", "{{1, 1}}"),
      ("FactorInteger[12,Automatic]", "{{2, 2}, {3, 1}}"),
      ("Binomial[-1,2^63]", "Binomial[-1, 9223372036854775808]"),
      (
        "Binomial[-1,-10^20]",
        "Binomial[-1, -100000000000000000000]",
      ),
      (
        "Binomial[-3,-10^20]",
        "Binomial[-3, -100000000000000000000]",
      ),
      (
        "Binomial[2^70,2^65]",
        "Binomial[1180591620717411303424, 36893488147419103232]",
      ),
      ("Binomial[-2^70,3]", "Binomial[-1180591620717411303424, 3]"),
      (
        "Binomial[-2^70,-2^70-1]",
        "Binomial[-1180591620717411303424, -1180591620717411303425]",
      ),
      ("BooleanConvert[6,x]", "6"),
      ("BooleanConvert[a&&b,x]", "a && b"),
      ("BooleanConvert[a&&b,1]", "a && b"),
      ("BooleanConvert[a,1]", "a"),
      ("BooleanConvert[True,1]", "True"),
      (r#"BooleanConvert["a",1]"#, r#""a""#),
      ("BooleanConvert[a+b,1]", "a + b"),
      ("BooleanConvert[{a,c},1]", "{a, c}"),
      (r#"BooleanConvert[a&&b,"dnf"]"#, "a && b"),
      ("BooleanConvert[(a||b)&&c,x]", "(a && c) || (b && c)"),
      ("BooleanConvert[(a||b)&&c,1]", "(a && c) || (b && c)"),
      (r#"BooleanConvert[(a||b)&&c,"cnf"]"#, "(a || b) && c"),
      ("BooleanConvert[Xor[a,b],x]", "(a &&  !b) || ( !a && b)"),
      (
        "BooleanConvert[Xor[a,b],Automatic]",
        "(a &&  !b) || ( !a && b)",
      ),
      ("BooleanConvert[Implies[a,b],2]", " !a || b"),
      (
        "CentralMoment[{1,2,4},1.5]",
        "0.7172191381865586 - 0.5773502691896257*I",
      ),
      (
        "CentralMoment[{1.,2.,4.},1/2]",
        "0.4303314829119352 + 0.5773502691896258*I",
      ),
      (
        "CentralMoment[{1.,2.,4.},r]",
        "((-1.3333333333333335)^r + (-0.3333333333333335)^r + 1.6666666666666665^r)/3",
      ),
      ("CentralMoment[{1,2,3},0]", "1"),
      (
        "CentralMoment[{Pi,E},2]",
        "((E + (-E - Pi)/2)^2 + ((-E - Pi)/2 + Pi)^2)/2",
      ),
      (
        "CentralMoment[{Sqrt[2],1},2]",
        "((1 + (-1 - Sqrt[2])/2)^2 + (Sqrt[2] + (-1 - Sqrt[2])/2)^2)/2",
      ),
      ("CentralMoment[{1+I,2},2]", "-1/2*I"),
      (
        "CentralMoment[{x,1},2]",
        "((1 + (-1 - x)/2)^2 + ((-1 - x)/2 + x)^2)/2",
      ),
      (
        "CentralMoment[{x,1,3},3]",
        "((1 + (-4 - x)/3)^3 + (3 + (-4 - x)/3)^3 + ((-4 - x)/3 + x)^3)/3",
      ),
      (
        "CentralMoment[{a+b,1},2]",
        "((1 + (-1 - a - b)/2)^2 + (a + (-1 - a - b)/2 + b)^2)/2",
      ),
      (
        "CentralMoment[{2a,1},2]",
        "((1 + (-1 - 2*a)/2)^2 + ((-1 - 2*a)/2 + 2*a)^2)/2",
      ),
      ("CentralMoment[{x,x},2]", "0"),
      ("CentralMoment[{x,-x},2]", "x^2"),
      ("CentralMoment[{x,-x},4]", "x^4"),
      (
        "CentralMoment[{1.5,x},2]",
        "((1.5 + (-1.5 - x)/2)^2 + ((-1.5 - x)/2 + x)^2)/2",
      ),
      (
        r#"CentralMoment[{1,2,4},"a"]"#,
        r#"((-4/3)^"a" + (-1/3)^"a" + (5/3)^"a")/3"#,
      ),
      ("Kurtosis[{x,-x}]", "1"),
      (
        "Kurtosis[{Pi,E,1}]",
        "(3*((1 + (-1 - E - Pi)/3)^4 + (E + (-1 - E - Pi)/3)^4 + ((-1 - E - Pi)/3 + Pi)^4))/((1 + (-1 - E - Pi)/3)^2 + (E + (-1 - E - Pi)/3)^2 + ((-1 - E - Pi)/3 + Pi)^2)^2",
      ),
      (
        "Skewness[{Pi,E,1}]",
        "(Sqrt[3]*((1 + (-1 - E - Pi)/3)^3 + (E + (-1 - E - Pi)/3)^3 + ((-1 - E - Pi)/3 + Pi)^3))/((1 + (-1 - E - Pi)/3)^2 + (E + (-1 - E - Pi)/3)^2 + ((-1 - E - Pi)/3 + Pi)^2)^(3/2)",
      ),
      (
        "Kurtosis[{1,2,x}]",
        "(3*((1 + (-3 - x)/3)^4 + (2 + (-3 - x)/3)^4 + ((-3 - x)/3 + x)^4))/((1 + (-3 - x)/3)^2 + (2 + (-3 - x)/3)^2 + ((-3 - x)/3 + x)^2)^2",
      ),
      (
        "Kurtosis[{Sqrt[2],1,3}]",
        "(3*((1 + (-4 - Sqrt[2])/3)^4 + (3 + (-4 - Sqrt[2])/3)^4 + (Sqrt[2] + (-4 - Sqrt[2])/3)^4))/((1 + (-4 - Sqrt[2])/3)^2 + (3 + (-4 - Sqrt[2])/3)^2 + (Sqrt[2] + (-4 - Sqrt[2])/3)^2)^2",
      ),
      (
        "Skewness[{Sqrt[2],1,3}]",
        "(Sqrt[3]*((1 + (-4 - Sqrt[2])/3)^3 + (3 + (-4 - Sqrt[2])/3)^3 + (Sqrt[2] + (-4 - Sqrt[2])/3)^3))/((1 + (-4 - Sqrt[2])/3)^2 + (3 + (-4 - Sqrt[2])/3)^2 + (Sqrt[2] + (-4 - Sqrt[2])/3)^2)^(3/2)",
      ),
      (
        "Cumulant[{a,b},3]",
        "((a + (-a - b)/2)^3 + ((-a - b)/2 + b)^3)/2",
      ),
      (
        "Cumulant[{a,b},4]",
        "(-3*((a + (-a - b)/2)^2 + ((-a - b)/2 + b)^2)^2)/4 + ((a + (-a - b)/2)^4 + ((-a - b)/2 + b)^4)/2",
      ),
      (
        "Cumulant[{a,b,c},2]",
        "((a + (-a - b - c)/3)^2 + (b + (-a - b - c)/3)^2 + ((-a - b - c)/3 + c)^2)/3",
      ),
      ("MedianDeviation[{1,a}]", "MedianDeviation[{1, a}]"),
      ("QuartileDeviation[{a,b}]", "QuartileDeviation[{a, b}]"),
      ("InterquartileRange[{a,b}]", "InterquartileRange[{a, b}]"),
      ("Quartiles[{a,b}]", "Quartiles[{a, b}]"),
      ("Quantile[{a,b},1/2]", "Quantile[{a, b}, 1/2]"),
      ("Binomial[-2^63-1,3]", "Binomial[-9223372036854775809, 3]"),
      (
        "Binomial[2^70,2^63]",
        "Binomial[1180591620717411303424, 9223372036854775808]",
      ),
      ("Binomial[-1,-2^63-1]", "Binomial[-1, -9223372036854775809]"),
      ("Quartiles[{1,2,Infinity}]", "Quartiles[{1, 2, Infinity}]"),
      (
        "Quantile[{1,2,Infinity},1/2]",
        "Quantile[{1, 2, Infinity}, 1/2]",
      ),
      (r#"Quantile[{"a","b"},1/2]"#, r#"Quantile[{"a", "b"}, 1/2]"#),
      ("Quantile[{True,False},1/2]", "Quantile[{True, False}, 1/2]"),
      ("Quantile[{1+I,2},1/2]", "Quantile[{1 + I, 2}, 1/2]"),
      ("Quantile[{{1,2},{3}},1/2]", "Quantile[{{1, 2}, {3}}, 1/2]"),
      (
        "Quantile[{{a,2},{3,4}},1/2]",
        "Quantile[{{a, 2}, {3, 4}}, 1/2]",
      ),
      (
        "Median[{DateObject[{2020,1,1}],DateObject[{2021,1,1}],DateObject[{2022,1,1}]}]",
        r#"DateObject[{2021, 1, 1}, "Day"]"#,
      ),
      (
        "Quantile[{a,b},1/2,{{0,0},{1,0}}]",
        "Quantile[{a, b}, 1/2, {{0, 0}, {1, 0}}]",
      ),
      (
        "Quartiles[{a,b},{{0,0},{1,0}}]",
        "Quartiles[{a, b}, {{0, 0}, {1, 0}}]",
      ),
      ("Quartiles[{{1,2},{3}}]", "Quartiles[{{1, 2}, {3}}]"),
      (
        "QuartileSkewness[{{1,2},{3}}]",
        "QuartileSkewness[{{1, 2}, {3}}]",
      ),
      (
        "MedianDeviation[{{1,2},{3}}]",
        "MedianDeviation[{{1, 2}, {3}}]",
      ),
      ("MeanDeviation[{{1,2},{3}}]", "MeanDeviation[{{1, 2}, {3}}]"),
    ]);
  }

  #[test]
  fn templates_text_strings_and_date_granularity() {
    same(&[
      (r#"StringTemplate["a `x`"][<|x->3|>]"#, r#""a ""#),
      (
        r#"StringTemplate["`1` and `x`"][7,<|"x"->8|>]"#,
        r#""7 and 8""#,
      ),
      (r#"StringTemplate["``"][1/3]"#, r#""0.333333""#),
      (r#"StringTemplate["``"][a+b]"#, r#""Plus[a, b]""#),
      (r#"StringTemplate["``"][x^2]"#, r#""Power[x, 2]""#),
      (r#"StringTemplate["``"][Quantity[3,"Meters"]]"#, r#""3 m""#),
      (
        r#"StringTemplate["``"][DateObject[{2020,1,1}]]"#,
        r#""Wed 1 Jan 2020 00:00:00""#,
      ),
      (r#"StringTemplate["<* #+1 *>"][4]"#, r#""5""#),
      (
        r#"StringTemplate["a`x`",CombinerFunction->Identity][<|"x"->3|>]"#,
        r#"{"a", "3"}"#,
      ),
      (
        r#"StringTemplate["a`x`",{InsertionFunction->Identity,CombinerFunction->List}][<|"x"->3|>]"#,
        r#"{{"a", 3}}"#,
      ),
      (r#"StringTemplate["a `x` `y`",<|"x"->3|>][5]"#, r#""a 3 ""#),
      (r#"StringTemplate["a `1` `2`",{3}][5]"#, r#""a 3 ""#),
      (
        r#"StringTemplate["a `1` `2`",{3,4}]"#,
        r#"TemplateObject[{"a ", TemplateSlot[1], " ", TemplateSlot[2]}, {3, 4}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["a `1`",{3},InsertionFunction->f]"#,
        r#"TemplateObject[{"a ", TemplateSlot[1]}, {3}, InsertionFunction -> f, CombinerFunction -> StringJoin, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["a `x`",<|"x"->3|>,InsertionFunction->f][]"#,
        r#"StringJoin["a ", f[3]]"#,
      ),
      (
        r#"StringTemplate["a `x`",5]"#,
        r#"TemplateObject[{"a ", TemplateSlot["x"]}, 5, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["a `x`",x]"#,
        r#"TemplateObject[{"a ", TemplateSlot["x"]}, x, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["a `x`",Foo->1]"#,
        r#"TemplateObject[{"a ", TemplateSlot["x"]}, Foo -> 1, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"TemplateApply[StringTemplate["a `x`",InsertionFunction->f],<|"x"->3|>]"#,
        r#"StringJoin["a ", f[3]]"#,
      ),
      (r#"TemplateApply["a `x`",5]"#, r#""a ""#),
      (r#"TemplateApply["a ``",5]"#, r#""a 5""#),
      (
        r#"TemplateApply["a `x`",<|"x"->3|>,InsertionFunction->f]"#,
        r#"StringJoin["a ", f[3]]"#,
      ),
      (r#"TemplateApply["a `x`","x"->3]"#, r#""a ""#),
      (
        r#"TemplateApply[TemplateObject[{"a",TemplateSlot["x"]}],<|"x"->3|>]"#,
        r#"{"a", 3}"#,
      ),
      (
        r#"TemplateApply[TemplateObject[{"a",TemplateSlot[1]}],{3}]"#,
        r#"{"a", 3}"#,
      ),
      (r#"TemplateObject[{"a",TemplateSlot[1]}][3]"#, r#"{"a", 3}"#),
      (
        r#"TemplateObject[{"a",TemplateSlot[1]}][{3}]"#,
        r#"{"a", {3}}"#,
      ),
      (
        r#"TemplateObject[{"a",TemplateSlot[1]},CombinerFunction->StringJoin][3]"#,
        r#"StringJoin["a", 3]"#,
      ),
      (r#"TemplateObject["a"][3]"#, r#""a""#),
      (
        r#"StringTemplate["a \\` b"]"#,
        r#"TemplateObject[{"a \\` b"}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["`a b`"]"#,
        r#"TemplateObject[{TemplateSlot["a b"]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["` `"]"#,
        "TemplateObject[{TemplateSlot[1]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]",
      ),
      (r#"StringTemplate["`0`"][1]"#, r#""List""#),
      (r#"StringTemplate["`x`"][<|"x":>1+1|>]"#, r#""2""#),
      (r#"StringTemplate["`x`"][<|"x"->Missing[]|>]"#, r#""""#),
      (
        r#"StringTemplate["`x`"][<|"x"->Style["a",Red]|>]"#,
        r#""Style[a, RGBColor[1, 0, 0]]""#,
      ),
      (
        r#"InputForm[StringTemplate["a"]]"#,
        r#"InputForm[TemplateObject[{"a"}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]]"#,
      ),
      (
        r#"FullForm[StringTemplate["a`x`"]]"#,
        r#"FullForm[TemplateObject[{"a", TemplateSlot["x"]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]]"#,
      ),
      (
        r#"ToString[StringTemplate["a`x`"]]"#,
        r#""TemplateObject[{a, TemplateSlot[x]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]""#,
      ),
      (
        r#"StringTemplate["` x `"]"#,
        r#"TemplateObject[{TemplateSlot[" x "]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["````"]"#,
        r#"TemplateObject[{TemplateSlot[1], "", TemplateSlot[2]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["``<*1*>``"]"#,
        r#"TemplateObject[{TemplateSlot[1], "", TemplateExpression[1], "", TemplateSlot[2]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["<*1*><*2*>"]"#,
        r#"TemplateObject[{TemplateExpression[1], "", TemplateExpression[2]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["`-1`"]"#,
        r#"TemplateObject[{TemplateSlot["-1"]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["`01`"]"#,
        "TemplateObject[{TemplateSlot[1]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]",
      ),
      (
        r#"StringTemplate["`1.5`"]"#,
        r#"TemplateObject[{TemplateSlot["1.5"]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (r#"StringTemplate["a <* *> b"]"#, "$Failed"),
      (
        r#"StringTemplate["a <* 1"]"#,
        r#"TemplateObject[{"a <* 1"}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["a ` b"]"#,
        r#"TemplateObject[{"a ` b"}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["`a"]"#,
        r#"TemplateObject[{"`a"}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["<* #x + #2 & *>"]"#,
        "TemplateObject[{TemplateExpression[#x + #2 & ]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]",
      ),
      (
        r#"StringTemplate["<* TemplateSlot[1] *>"]"#,
        "TemplateObject[{TemplateExpression[TemplateSlot[1]]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]",
      ),
      (r#"StringTemplate["<* f[ *>"]"#, "$Failed"),
      (
        r#"StringTemplate["<* 1; 2 *>"]"#,
        "TemplateObject[{TemplateExpression[1; 2]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]",
      ),
      (
        r#"StringTemplate["`x` `y`",CombinerFunction->g][<|"x"->3|>]"#,
        r#"g[{"3", " ", ""}]"#,
      ),
      (
        r#"StringTemplate["`x` `y`",InsertionFunction->f,CombinerFunction->g][<|"x"->Missing[]|>]"#,
        r#"g[{f[Missing[]], " ", f[Missing["SlotAbsent", "y"]]}]"#,
      ),
      (
        r#"StringTemplate["`x`",InsertionFunction->f,CombinerFunction->g][<|"x"->Nothing|>]"#,
        "g[{f[Nothing]}]",
      ),
      (
        r#"StringTemplate["<*1+1*>",InsertionFunction->f,CombinerFunction->g][]"#,
        "g[{f[2]}]",
      ),
      (
        r#"StringTemplate["`1` `x`",<|"x"->3|>][5]"#,
        r#""<|x -> 3|> 3""#,
      ),
      (r#"StringTemplate["`1` `x`",{4}][<|"x"->3|>]"#, r#""4 3""#),
      (r#"StringTemplate["`1` `x`",4][<|"x"->3|>]"#, r#""4 3""#),
      (r#"StringTemplate["`1` `2`",{4,5}][]"#, r#""4 5""#),
      (r#"StringTemplate["`1` `2`",{4,5}][6,7]"#, r#""4 5""#),
      (
        r#"TemplateApply[StringTemplate["`1` `2`",{4}],{6,7}]"#,
        r#""4 ""#,
      ),
      (r#"TemplateObject["a",CombinerFunction->g][3]"#, r#"g["a"]"#),
      (
        "TemplateObject[TemplateSlot[1],CombinerFunction->g][3]",
        "g[3]",
      ),
      (
        "TemplateObject[TemplateSlot[1],InsertionFunction->f][3]",
        "f[3]",
      ),
      (
        "TemplateObject[h[TemplateSlot[1]],InsertionFunction->f][3]",
        "h[f[3]]",
      ),
      (
        "TemplateObject[{1,TemplateSlot[1],{2,TemplateSlot[1]}},InsertionFunction->f,CombinerFunction->g][3]",
        "g[{1, f[3], {2, f[3]}}]",
      ),
      (
        r#"TemplateObject[{"a",TemplateSlot["x"]}][<|"x"->3|>]"#,
        r#"{"a", 3}"#,
      ),
      (
        r#"TemplateObject[{TemplateSlot["x"],TemplateSlot["y"]}][<|"x"->3|>]"#,
        r#"{3, Missing["SlotAbsent", "y"]}"#,
      ),
      (
        r#"TemplateObject[{TemplateSlot["y",DefaultValue->7]}][<|"x"->3|>]"#,
        "{7}",
      ),
      (
        r#"TemplateObject[{TemplateSlot["y",7]}][<|"x"->3|>]"#,
        "$Failed",
      ),
      (
        r#"TemplateApply[TemplateSlot["y"],<|"x"->3|>]"#,
        r#"Missing["SlotAbsent", "y"]"#,
      ),
      (
        r#"TemplateApply[{TemplateSlot["y"]},<|"x"->3|>]"#,
        r#"{Missing["SlotAbsent", "y"]}"#,
      ),
      ("TemplateApply[TemplateSlot[0],{3}]", "List"),
      (
        "TemplateApply[TemplateSlot[2],{3}]",
        r#"Missing["SlotAbsent", 2]"#,
      ),
      (
        "TemplateObject[{TemplateExpression[1+TemplateSlot[1]]}][3]",
        "{4}",
      ),
      (
        "TemplateObject[{TemplateExpression[1+TemplateSlot[1]]},InsertionFunction->f][3]",
        "{f[4]}",
      ),
      (
        r#"TemplateObject[{TemplateIf[TemplateSlot[1]>2,"a","b"]}][3]"#,
        r#"{"a"}"#,
      ),
      (
        r#"TemplateObject[{TemplateIf[TemplateSlot[1]>2,TemplateSlot[1],"b"]},InsertionFunction->f][3]"#,
        "{f[3]}",
      ),
      (
        "TemplateObject[{TemplateSequence[TemplateSlot[1],{1,2}]},InsertionFunction->f,CombinerFunction->g][3]",
        "g[{f[1], f[2]}]",
      ),
      (
        "TemplateApply[{TemplateSlot[1]},{3},InsertionFunction->f]",
        "{f[3]}",
      ),
      (
        "TemplateApply[{TemplateSlot[1]},{3},CombinerFunction->f]",
        "{3}",
      ),
      (r#"TemplateApply["a",x]"#, r#""a""#),
      (
        r#"StringTemplate[{"a`x`",3}]"#,
        r#"{TemplateObject[{"a", TemplateSlot["x"]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>], StringTemplate[3]}"#,
      ),
      (
        r#"XMLTemplate["a`x`",InsertionFunction->f]"#,
        r#"TemplateObject[{"a", TemplateSlot["x"]}, InsertionFunction -> f, CombinerFunction -> StringJoin, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["a`x`",{"x"->3}]"#,
        r#"TemplateObject[{"a", TemplateSlot["x"]}, {"x" -> 3}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (r#"StringTemplate["a`x`",{"x"->3}][]"#, r#""a""#),
      (
        r#"StringTemplate["a`x`","x"->3]"#,
        r#"TemplateObject[{"a", TemplateSlot["x"]}, "x" -> 3, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      ("TextString[a+b]", r#""Plus[a, b]""#),
      (
        r#"TextString[Style["a",Red]]"#,
        r#""Style[a, RGBColor[1, 0, 0]]""#,
      ),
      ("TextString[f[1/3]]", r#""f[0.333333]""#),
      (r#"StringTemplate["abc <* *>"]"#, "$Failed"),
      (r#"StringTemplate["a\nb <* *>"]"#, "$Failed"),
      (r#"StringTemplate["`x` a <* *>"]"#, "$Failed"),
      (r#"StringTemplate["a\nbcd\nef <* f[ *>"]"#, "$Failed"),
      ("TextString[a*b]", r#""Times[a, b]""#),
      ("TextString[f[a+b]]", r#""f[Plus[a, b]]""#),
      ("TextString[{a+b}]", r#""{Plus[a, b]}""#),
      ("TextString[1+a]", r#""Plus[1, a]""#),
      ("TextString[2 a]", r#""Times[2, a]""#),
      ("TextString[a-b]", r#""Plus[a, Times[-1, b]]""#),
      ("TextString[a/b]", r#""Times[a, Power[b, -1]]""#),
      ("TextString[-a]", r#""Times[-1, a]""#),
      ("TextString[a==b]", r#""Equal[a, b]""#),
      ("TextString[a&&b]", r#""And[a, b]""#),
      ("TextString[#+1&]", r#""Function[Plus[Slot[1], 1]]""#),
      ("TextString[x_]", r#""Pattern[x, Blank[]]""#),
      ("TextString[f[2/3,Pi]]", r#""f[0.666667, Pi]""#),
      (
        "TextString[x^2+3 x+1]",
        r#""Plus[1, Times[3, x], Power[x, 2]]""#,
      ),
      ("TextString[1.5 x]", r#""Times[1.5, x]""#),
      ("TextString[Sqrt[x]]", r#""Power[x, 0.5]""#),
      ("TextString[I x]", r#""Times[0 + 1.0i, x]""#),
      ("TextString[Hold[1+1]]", r#""Hold[Plus[1, 1]]""#),
      ("TextString[HoldForm[1+1]]", r#""Plus[1, 1]""#),
      ("TextString[!a]", r#""Not[a]""#),
      ("TextString[a<b]", r#""Less[a, b]""#),
      ("TextString[a|b]", r#""Alternatives[a, b]""#),
      ("TextString[Subscript[a,1]]", r#""Subscript[a, 1]""#),
      ("TextString[Superscript[a,1]]", r#""Superscript[a, 1]""#),
      (
        "TextString[DirectedInfinity[I]]",
        r#""DirectedInfinity[0 + 1.0i]""#,
      ),
      (
        r#"TextString[<|"a"->{x+y}|>]"#,
        r#""<|a -> {Plus[x, y]}|>""#,
      ),
      ("TextString[Style[3,Bold]]", r#""Style[3, Bold]""#),
      ("TextString[Grid[{{1,2}}]]", r#""Grid[{{1, 2}}]""#),
      (
        "TextString[MatrixForm[{{1,2}}]]",
        r#""MatrixForm[{{1, 2}}]""#,
      ),
      ("TextString[FullForm[a+b]]", r#""FullForm[Plus[a, b]]""#),
      ("TextString[InputForm[a+b]]", r#""InputForm[Plus[a, b]]""#),
      (
        "TextString[TraditionalForm[a+b]]",
        r#""TraditionalForm[Plus[a, b]]""#,
      ),
      (r#"XMLTemplate["a`x`"][<|"x"->"<b>"|>]"#, r#""a<b>""#),
      (r#"XMLTemplate["a`x`"][<|"x"->"a & b"|>]"#, r#""aa & b""#),
      (
        r#"XMLTemplate["a`x`"][<|"x"->1.23456789|>]"#,
        r#""a1.23457""#,
      ),
      (r#"XMLTemplate["a`x`"][<|"x"->{1,2}|>]"#, r#""a{1, 2}""#),
      (r#"XMLTemplate["a`x`"][<|"x"->{"a","b"}|>]"#, r#""a{a, b}""#),
      (r#"XMLTemplate["a`x`"][<|"x"->1/3|>]"#, r#""a1/3""#),
      (r#"XMLTemplate["a`x`"][<|"x"->f[1]|>]"#, r#""af[1]""#),
      (r#"XMLTemplate["a`x`"][<||>]"#, r#""a""#),
      (
        r#"XMLTemplate["<b>`x`</b><* 1+1 *>"][<|"x"->3|>]"#,
        r#""<b>3</b>2""#,
      ),
      (
        r#"TemplateApply["a `x`",<|"x"->3|>,CombinerFunction->g]"#,
        r#"g[{"a ", "3"}]"#,
      ),
      (
        r#"TemplateApply[StringTemplate["a `x`",CombinerFunction->h],<|"x"->3|>,CombinerFunction->g]"#,
        r#"h[{"a ", "3"}]"#,
      ),
      (
        r#"TemplateApply[TemplateObject[{"a",TemplateSlot["x"]},InsertionFunction->h],<|"x"->3|>,InsertionFunction->f]"#,
        r#"{"a", h[3]}"#,
      ),
      (r#"TemplateApply["a `x`",<|"x"->3|>,Foo->f]"#, r#""a 3""#),
      (r#"TemplateObject[{"a"}][]"#, r#"{"a"}"#),
      ("TemplateObject[x,y,z][1]", "$Failed"),
      ("TextString[a->x+y]", r#""a -> Plus[x, y]""#),
      ("TextString[Row[{a+b,1/3}]]", r#""Plus[a, b]0.333333""#),
      ("TextString[Column[{a+b,2}]]", r#""Plus[a, b]\n2""#),
      ("TextString[NumberForm[a+b]]", r#""Plus[a, b]""#),
      ("TextString[ScientificForm[1234.5]]", r#""1.2345*10^3""#),
      ("TextString[BaseForm[10,2]]", r#""1010""#),
      ("TextString[Interval[{1,1/2}]]", r#""Interval[{0.5, 1}]""#),
      (
        "TextString[DateObject[{2020,1,1}]]",
        r#""Wed 1 Jan 2020 00:00:00""#,
      ),
      ("TextString[TimeObject[{1,2,3}]]", r#""01:02:03""#),
      ("TextString[a[1][1/2]]", r#""a[1][0.5]""#),
      ("TextString[(a+b)[x]]", r#""Plus[a, b][x]""#),
      (r#"TextString[URL["a"]]"#, r#""a""#),
      ("TextString[OutputForm[a+b]]", r#""OutputForm[Plus[a, b]]""#),
      (
        "TextString[StandardForm[a+b]]",
        r#""StandardForm[Plus[a, b]]""#,
      ),
      ("TextString[HoldForm[1/3]]", r#""Times[1, Power[3, -1]]""#),
      ("TextString[Hold[1/3]]", r#""Hold[Times[1, Power[3, -1]]]""#),
      ("TextString[Hold[a-b]]", r#""Hold[Plus[a, Times[-1, b]]]""#),
      (
        "TextString[Function[x,x+1]]",
        r#""Function[x, Plus[x, 1]]""#,
      ),
      ("TextString[#&]", r#""Function[Slot[1]]""#),
      ("TextString[##&]", r#""Function[SlotSequence[1]]""#),
      ("TextString[Hold[#a]]", r#""Hold[Slot[a]]""#),
      (
        "TextString[x__Integer]",
        r#""Pattern[x, BlankSequence[Integer]]""#,
      ),
      ("TextString[Hold[x=1]]", r#""Hold[Set[x, 1]]""#),
      ("TextString[Hold[x:=1]]", r#""Hold[SetDelayed[x, 1]]""#),
      (
        "TextString[Hold[a;b]]",
        r#""Hold[CompoundExpression[a, b]]""#,
      ),
      ("TextString[Hold[a[[1]]]]", r#""Hold[Part[a, 1]]""#),
      ("TextString[Hold[f/@x]]", r#""Hold[Map[f, x]]""#),
      ("TextString[a<b<c]", r#""Less[a, b, c]""#),
      ("TextString[a!=b]", r#""Unequal[a, b]""#),
      ("TextString[Element[x,Reals]]", r#""Element[x, Reals]""#),
      ("TextString[a.b]", r#""Dot[a, b]""#),
      ("TextString[a**b]", r#""NonCommutativeMultiply[a, b]""#),
      ("TextString[Not[a&&b]]", r#""Not[And[a, b]]""#),
      ("TextString[a||b]", r#""Or[a, b]""#),
      ("TextString[x']", r#""Derivative[1][x]""#),
      ("TextString[f'[x]]", r#""Derivative[1][f][x]""#),
      ("TextString[Sin[1.]+a]", r#""Plus[0.841471, a]""#),
      ("TextString[Pi+x]", r#""Plus[Pi, x]""#),
      ("TextString[2^x]", r#""Power[2, x]""#),
      ("TextString[E^x]", r#""Power[E, x]""#),
      ("TextString[Sin[2]x]", r#""Times[x, 0.909297]""#),
      ("TextString[1/3 x]", r#""Times[0.333333, x]""#),
      ("TextString[-x/2]", r#""Times[-0.5, x]""#),
      ("TextString[(1+I) x]", r#""Times[1 + 1.0i, x]""#),
      ("TextString[a b c]", r#""Times[a, b, c]""#),
      ("TextString[SparseArray[{1,2}]]", r#""…""#),
      ("TextString[x/;y]", r#""Condition[x, y]""#),
      ("TextString[Repeated[x]]", r#""Repeated[x]""#),
      (
        "TextString[Optional[x_,1]]",
        r#""Optional[Pattern[x, Blank[]], 1]""#,
      ),
      ("TextString[Span[1,2]]", r#""Span[1, 2]""#),
      ("TextString[Dataset[{1}]]", r#""Dataset[…]""#),
      ("TextString[TableForm[{1}]]", r#""TableForm[{1}]""#),
      (r#"TextString[Failure["a",<||>]]"#, r#""Failure[…]""#),
      (
        r#"TextString[StringTemplate["a`x`"]]"#,
        r#""TemplateObject[{a, TemplateSlot[x]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]""#,
      ),
      ("TextString[foo`x]", r#""x""#),
      (r#"TextString[\[Alpha]+1]"#, r#""Plus[1, α]""#),
      ("TextString[ByteArray[{1}]]", r#""…""#),
      ("TextString[Hold[-x]]", r#""Hold[Times[-1, x]]""#),
      ("TextString[Infinity x]", r#""Times[x, ∞]""#),
      ("TextString[x+Infinity y]", r#""Plus[x, Times[y, ∞]]""#),
      ("TextString[OverBar[a]]", r#""OverBar[a]""#),
      ("TextString[Superscript[a,1/2]]", r#""Superscript[a, 0.5]""#),
      ("TextString[MathMLForm[a]]", r#""MathMLForm[a]""#),
      ("TextString[TeXForm[a+b]]", r#""TeXForm[Plus[a, b]]""#),
      ("TextString[CForm[a+b]]", r#""CForm[Plus[a, b]]""#),
      (
        "TextString[HoldComplete[a+b]]",
        r#""HoldComplete[Plus[a, b]]""#,
      ),
      ("TextString[Defer[1+1]]", r#""Defer[Plus[1, 1]]""#),
      (
        "TextString[DateObject[{2020,1}]]",
        r#""Wed 1 Jan 2020 00:00:00""#,
      ),
      (
        "TextString[DateObject[{2020}]]",
        r#""Wed 1 Jan 2020 00:00:00""#,
      ),
      (
        "TextString[DateObject[{2020,1,2,3,4,5}]]",
        r#""Thu 2 Jan 2020 03:04:05""#,
      ),
      ("TextString[TimeObject[{1,2}]]", r#""01:02""#),
      ("TextString[TimeObject[{13}]]", r#""1 pm""#),
      ("TextString[TimeObject[{13,2,3.5}]]", r#""13:02:03""#),
      ("DateString[TimeObject[{1,2,3}]]", r#""01:02:03""#),
      ("DateString[DateObject[{2020,1}]]", r#""Jan 2020""#),
      ("TextString[ScientificForm[x]]", r#""x""#),
      ("TextString[ScientificForm[12345.678]]", r#""1.23457*10^4""#),
      ("TextString[ScientificForm[0.00012]]", r#""1.2*10^-4""#),
      ("TextString[BaseForm[1.5,2]]", r#""1.1""#),
      ("TextString[Dataset[{1,2}]]", r#""Dataset[…]""#),
      ("TextString[Hold[Graphics[{}]]]", r#""Hold[Graphics[…]]""#),
      ("TextString[f[Infinity]]", r#""f[∞]""#),
      (
        "TextString[Hold[-Infinity]]",
        r#""Hold[Times[-1, Infinity]]""#,
      ),
      (
        "TextString[Hold[2/3+x]]",
        r#""Hold[Plus[Times[2, Power[3, -1]], x]]""#,
      ),
      ("TextString[Hold[x^-1]]", r#""Hold[Power[x, -1]]""#),
      (
        "TextString[Hold[Pi/2]]",
        r#""Hold[Times[Pi, Power[2, -1]]]""#,
      ),
      ("TextString[Hold[1+I]]", r#""Hold[Plus[1, I]]""#),
      (
        "TextString[Interval[{1,2}]+x]",
        r#""Plus[x, Interval[{1, 2}]]""#,
      ),
      ("TextString[Graph[{1->2}]]", r#""…""#),
      ("TextString[Sound[x]]", r#""Sound[…]""#),
      (r#"TextString[Style["a"]]"#, r#""Style[a]""#),
      (
        "TextString[Style[a+b,Red,12]]",
        r#""Style[Plus[a, b], RGBColor[1, 0, 0], 12]""#,
      ),
      ("TextString[1/x]", r#""Power[x, -1]""#),
      ("TextString[x-1/2]", r#""Plus[-0.5, x]""#),
      ("TextString[Sqrt[x]+1]", r#""Plus[1, Power[x, 0.5]]""#),
      ("TextString[Rational[1,2]x]", r#""Times[0.5, x]""#),
      ("TextString[a[[1]]]", r#""Part[a, 1]""#),
      ("TextString[a/.b]", r#""ReplaceAll[a, b]""#),
      (
        "TextString[Function[{x,y},x y]]",
        r#""Function[{x, y}, Times[x, y]]""#,
      ),
      ("TextString[D[f[x],x]]", r#""Derivative[1][f][x]""#),
      ("DateString[DateObject[{2020}]]", r#""2020""#),
      (
        "DateString[DateObject[{2020,3,4,5}]]",
        r#""Wed 4 Mar 2020 5 am""#,
      ),
      (
        "DateString[DateObject[{2020,3,4,15,6}]]",
        r#""Wed 4 Mar 2020 15:06""#,
      ),
      ("DateString[TimeObject[{0}]]", r#""12 am""#),
      ("DateString[TimeObject[{12}]]", r#""12 pm""#),
      ("DateString[TimeObject[{12,30}]]", r#""12:30""#),
      ("DateString[TimeObject[{12,30,5.5}]]", r#""12:30:05""#),
      (r#"DateString[TimeObject[{12,30}],"Hour"]"#, r#""12""#),
      (
        r#"DateString[TimeObject[{12,30}],{"Hour",":","Minute"}]"#,
        r#""12:30""#,
      ),
      (r#"DateString[TimeObject[{12,30}],"Time"]"#, r#""12:30:00""#),
    ]);
  }

  #[test]
  fn symmetrized_arrays_and_tensor_symmetries() {
    same(&[
      (
        "SymmetrizedArray[{{0,1},{0,0}},{2,2},Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> 1/2}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,1}->a,{2,2}->b}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {2, 2} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,1}->a,{2,2}->b},{2,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {2, 2} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->b,{2,1}->-b},{2,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> b, {2, 1} -> -b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->b,{2,1}->b},{2,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> b, {2, 1} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[Table[If[i==k,1,0],{i,2},{j,2},{k,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2, 2}, {{{1, 1, 1} -> 1, {1, 2, 1} -> 1, {2, 1, 2} -> 1, {2, 2, 2} -> 1}, Symmetric[{1, 3}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{2,1.}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 2} -> 1.}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{2.,1}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 2., {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{0,1},{1,0}},{2,2},ZeroSymmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->b,{1,2}->c},{2,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> (b + c)/2}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->0},{2,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,1}->b},{2,2},Antisymmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,1}->b},{2,2},Hermitian[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> b}, Hermitian[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2,1}->b},{2,2,2},Symmetric[{1,2,3}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2, 2}, {{{1, 1, 2} -> b}, Symmetric[{1, 2, 3}]}]]",
      ),
      (
        "SymmetrizedArray[{{2,1,3}->b},{3,3,3},Antisymmetric[{1,2,3}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{{1, 2, 3} -> -b}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "SymmetrizedArray[{{2,1,3}->b},{3,3,3},Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{{1, 2, 3} -> b}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->b},{2,2},{}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->b},{2,2},{Symmetric[{1,2}]}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> b}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->b},2]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->b},Automatic]",
        "SymmetrizedArray[StructuredArray`StructuredData[{1, 2}, {{{1, 2} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{2,4}},Automatic,Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{_,_}->b},{2,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> b, {1, 2} -> b, {2, 1} -> b, {2, 2} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{i_,j_}->i+j},{2,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 2, {1, 2} -> 3, {2, 1} -> 3, {2, 2} -> 4}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{i_,j_}:>i+j},{2,2},Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 2, {1, 2} -> 3, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1}->a,{3}->b},{4}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{4}, {{{1} -> a, {3} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[SparseArray[{{1,2}->3},{2,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> 3}, {}}]]",
      ),
      ("ArrayQ[SymmetrizedArray[{{1,2},{2,4}}]]", "True"),
      ("Length[SymmetrizedArray[{{1,2},{2,4}}]]", "2"),
      ("MatrixQ[SymmetrizedArray[{{1,2},{2,4}}]]", "True"),
      (
        "SymmetrizedArray[{{1,2},{2,4}}]*2",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 2, {1, 2} -> 4, {2, 2} -> 8}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{2,4}}]+SymmetrizedArray[{{1,2},{2,4}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 2, {1, 2} -> 4, {2, 2} -> 8}, Symmetric[{1, 2}]}]]",
      ),
      ("SymmetrizedArray[{{1,2},{2,4}}].{1,2}", "{5, 10}"),
      ("Det[SymmetrizedArray[{{1,2},{2,5}}]]", "1"),
      ("Tr[SymmetrizedArray[{{1,2},{2,5}}]]", "6"),
      (
        "Transpose[SymmetrizedArray[{{1,2},{2,5}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 2} -> 5}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{2,5}}][[1]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 1, {2} -> 2}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{2,5}}][[All,1]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 1, {2} -> 2}, {}}]]",
      ),
      (r#"SymmetrizedArray[{{1,2},{2,5}}]["Dimensions"]"#, "{2, 2}"),
      (
        "SymmetrizedArrayRules[{{1,2},{2,5}}]",
        "{{1, 1} -> 1, {1, 2} -> 2, {2, 1} -> 2, {2, 2} -> 5, {_, _} -> 0}",
      ),
      (
        "SymmetrizedArrayRules[Symmetrize[{{1,2},{3,5}}]]",
        "{{1, 1} -> 1, {1, 2} -> 5/2, {2, 2} -> 5, {_, _} -> 0}",
      ),
      (
        r#"StringTemplate["a `x` b",<|"x"->3|>]"#,
        r#"TemplateObject[{"a ", TemplateSlot["x"], " b"}, <|"x" -> 3|>, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["a `x` b",InsertionFunction->f]"#,
        r#"TemplateObject[{"a ", TemplateSlot["x"], " b"}, InsertionFunction -> f, CombinerFunction -> StringJoin, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["a <* 1+1 *> b"]"#,
        r#"TemplateObject[{"a ", TemplateExpression[1 + 1], " b"}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (r#"StringTemplate["a <* `x`+1 *> b"]"#, "$Failed"),
      (
        r#"StringTemplate["a `x` b",CombinerFunction->g][<|"x"->3|>]"#,
        r#"g[{"a ", "3", " b"}]"#,
      ),
      (
        r#"StringTemplate[""]"#,
        "TemplateObject[{}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]",
      ),
      (
        r#"StringTemplate["``"]"#,
        "TemplateObject[{TemplateSlot[1]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]",
      ),
      (
        r#"StringTemplate["`a``b`"]"#,
        r#"TemplateObject[{TemplateSlot["a"], "", TemplateSlot["b"]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["a`"]"#,
        r#"TemplateObject[{"a`"}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (r#"Head[StringTemplate["a"]]"#, "TemplateObject"),
      (r#"StringTemplate[File["/nonexistent"]]"#, "$Failed"),
      (
        "SymmetrizedArray[{{1,2},{2,4}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{0,2},{-2,0}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> 2}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{0,I},{-I,0}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> I}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{0,a},{Conjugate[a],0}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> a, {2, 1} -> Conjugate[a]}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,I},{-I,2}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> I, {2, 2} -> 2}, Hermitian[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{0,0},{0,0}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,0},{0,1}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{3,4}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 1} -> 3, {2, 2} -> 4}, {}}]]",
      ),
      (
        "SymmetrizedArray[{1,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 1, {2} -> 2}, {}}]]",
      ),
      ("SymmetrizedArray[{{}}]", "{{}}"),
      ("SymmetrizedArray[5]", "5"),
      ("SymmetrizedArray[x]", "x"),
      (r#"SymmetrizedArray["a"]"#, r#""a""#),
      (
        "SymmetrizedArray[{{a,b},{b,c}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> b, {2, 2} -> c}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{a+b,b},{b,c}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a + b, {1, 2} -> b, {2, 2} -> c}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[Table[i+j+k,{i,2},{j,2},{k,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2, 2}, {{{1, 1, 1} -> 3, {1, 1, 2} -> 4, {1, 2, 2} -> 5, {2, 2, 2} -> 6}, Symmetric[{1, 2, 3}]}]]",
      ),
      (
        "SymmetrizedArray[Table[Signature[{i,j,k}],{i,3},{j,3},{k,3}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{{1, 2, 3} -> 1}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "SymmetrizedArray[Table[(i-j)k,{i,2},{j,2},{k,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2, 2}, {{{1, 2, 1} -> -1, {1, 2, 2} -> -2}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[Table[1,{2},{3}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 3}, {{{1, 1} -> 1, {1, 2} -> 1, {1, 3} -> 1, {2, 1} -> 1, {2, 2} -> 1, {2, 3} -> 1}, {}}]]",
      ),
      (
        "SymmetrizedArray[Table[1,{2},{2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 1, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{3,4}},{2,2},Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 5/2, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{3,4}},{2,2},Antisymmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> -1/2}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,I},{3,4}},{2,2},Hermitian[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 3/2 + I/2, {2, 2} -> 4}, Hermitian[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{2,4}},{2,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{2,4}},{3,3}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> a}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->a,{2,1}->b},{2,2},Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> (a + b)/2}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->a,{2,1}->b},{2,2},Antisymmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> (a - b)/2}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->a,{2,1}->b},{2,2},Hermitian[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> (a + Conjugate[b])/2}, Hermitian[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{2,1}->a},{2,2},Hermitian[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> Conjugate[a]}, Hermitian[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,1}->I},{2,2},Hermitian[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> I}, Hermitian[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{2,1}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> a}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> a}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[All]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> a}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->a},{2,2},{{Cycles[{{1,2}}],1}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> a}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->a},{2,2},{{Cycles[{{1,2}}],-1}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> a}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "Normal[SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]]]",
        "{{0, a}, {a, 0}}",
      ),
      (
        "Normal[SymmetrizedArray[{{1,2}->a},{2,2},Antisymmetric[{1,2}]]]",
        "{{0, a}, {-a, 0}}",
      ),
      (
        "Dimensions[SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]]]",
        "{2, 2}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s+1",
        "{{1, 1 + a}, {1 + a, 1}}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s+x",
        "{{x, a + x}, {a + x, x}}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];x s",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> a*x}, Symmetric[{1, 2}]}]]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s s",
        "{{0, a^2}, {a^2, 0}}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s^2",
        "{{0, a^2}, {a^2, 0}}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];-s",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> -a}, Symmetric[{1, 2}]}]]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s-s",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, Symmetric[{1, 2}]}]]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s+{{1,2},{3,4}}",
        "{{1, 2 + a}, {3 + a, 4}}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];Sin[s]",
        "{{0, Sin[a]}, {Sin[a], 0}}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s.s",
        "{{a^2, 0}, {0, a^2}}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];Map[f,s]",
        "{f[SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{2} -> a}, {}}]]], f[SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> a}, {}}]]]}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];Inverse[s]",
        "{{0, a^(-1)}, {a^(-1), 0}}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];Eigenvalues[s]",
        "{-a, a}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];Total[s]",
        "{a, a}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];First[s]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{2} -> a}, {}}]]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s[[1,2]]",
        "a",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s[[2]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> a}, {}}]]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s[[All,2]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> a}, {}}]]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];Flatten[s]",
        "SymmetrizedArray[StructuredArray`StructuredData[{4}, {{{2} -> a, {3} -> a}, {}}]]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];Transpose[s]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> a}, Symmetric[{1, 2}]}]]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2}];Transpose[s]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{2, 1} -> a}, {}}]]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];N[s]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> a}, Symmetric[{1, 2}]}]]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s/.a->3",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> a}, Symmetric[{1, 2}]}]]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];SymmetricMatrixQ[s]",
        "True",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];ArrayRules[s]",
        "{{1, 2} -> a, {2, 1} -> a, {_, _} -> 0}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];SymmetrizedArrayRules[s]",
        "{{1, 2} -> a, {_, _} -> 0}",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];TensorSymmetry[s]",
        "Symmetric[{1, 2}]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];SparseArray[s]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 2}, {{2}, {1}}}, {a, a}}]",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];ArrayDepth[s]",
        "2",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];MatrixQ[s]",
        "True",
      ),
      (
        "s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];AtomQ[s]",
        "True",
      ),
      (
        r#"s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s["Properties"]"#,
        r#"{"ArrayRules", "Symmetry", "Properties", "Structure", "StructuredData", "StructuredAlgorithms", "Summary"}"#,
      ),
      (
        r#"s=SymmetrizedArray[{{1,2}->a},{2,2},Symmetric[{1,2}]];s["Symmetry"]"#,
        "Symmetric[{1, 2}]",
      ),
      (
        "Symmetrize[{{1,2},{3,4}},Symmetric[{1,2}]][[1]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 1, {2} -> 5/2}, {}}]]",
      ),
      (
        "TensorSymmetry[Table[i+j+k,{i,2},{j,2},{k,2}]]",
        "Symmetric[{1, 2, 3}]",
      ),
      (
        "TensorSymmetry[Table[Signature[{i,j,k}],{i,3},{j,3},{k,3}]]",
        "Antisymmetric[{1, 2, 3}]",
      ),
      (
        "TensorSymmetry[Table[(i-j)k,{i,2},{j,2},{k,2}]]",
        "Antisymmetric[{1, 2}]",
      ),
      (
        "TensorSymmetry[Table[If[i==k,1,0],{i,2},{j,2},{k,2}]]",
        "Symmetric[{1, 3}]",
      ),
      ("TensorSymmetry[Table[0,{2},{2},{2}]]", "ZeroSymmetric[{}]"),
      ("TensorSymmetry[Table[0,{2},{3}]]", "ZeroSymmetric[{}]"),
      ("TensorSymmetry[Table[1,{2},{3},{3}]]", "Symmetric[{2, 3}]"),
      (
        "TensorSymmetry[Table[(i+j)(k+l),{i,2},{j,2},{k,2},{l,2}]]",
        "{{Cycles[{{3, 4}}], 1}, {Cycles[{{1, 2}}], 1}, {Cycles[{{1, 3}, {2, 4}}], 1}}",
      ),
      (
        "TensorSymmetry[Table[(i+j)(k^2+l^2),{i,2},{j,2},{k,2},{l,2}]]",
        "{{Cycles[{{3, 4}}], 1}, {Cycles[{{1, 2}}], 1}}",
      ),
      (
        "TensorSymmetry[Table[(i+k)(j^2+l^2),{i,2},{j,2},{k,2},{l,2}]]",
        "{{Cycles[{{2, 4}}], 1}, {Cycles[{{1, 3}}], 1}}",
      ),
      (
        "TensorSymmetry[Table[(i-j)(k-l),{i,2},{j,2},{k,2},{l,2}]]",
        "{{Cycles[{{3, 4}}], -1}, {Cycles[{{1, 2}}], -1}, {Cycles[{{1, 3}, {2, 4}}], 1}}",
      ),
      (
        "TensorSymmetry[Table[(i-j)(k+l),{i,2},{j,2},{k,2},{l,2}]]",
        "{{Cycles[{{3, 4}}], 1}, {Cycles[{{1, 2}}], -1}}",
      ),
      (
        "TensorSymmetry[Table[i j^2 k^3+j k^2 i^3+k i^2 j^3,{i,3},{j,3},{k,3}]]",
        "{{Cycles[{{1, 2, 3}}], 1}}",
      ),
      ("TensorSymmetry[{{1,I},{-I,2}}]", "Hermitian[{1, 2}]"),
      ("TensorSymmetry[{{0,1+I},{1-I,0}}]", "Hermitian[{1, 2}]"),
      (
        "TensorSymmetry[Table[i j+k l,{i,2},{j,2},{k,2},{l,2}]]",
        "{{Cycles[{{3, 4}}], 1}, {Cycles[{{1, 2}}], 1}, {Cycles[{{1, 3}, {2, 4}}], 1}}",
      ),
      ("TensorSymmetry[{0,0}]", "ZeroSymmetric[{}]"),
      ("TensorSymmetry[{{1,2},{3}}]", "{}"),
      ("TensorSymmetry[{}]", "ZeroSymmetric[{}]"),
      ("Symmetrize[{{1,2},{3,4}},{}]", "{{1, 2}, {3, 4}}"),
      (
        "Symmetrize[{{1,2},{3,4}},{Symmetric[{1,2}]}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 5/2, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      (
        "Symmetrize[{{1,2},{3,4}},Symmetric[All]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 5/2, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      (
        "Symmetrize[{{1,2},{3,4}},{{Cycles[{{1,2}}],-1}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> -1/2}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "Symmetrize[{{1,2},{3,4}}]+Symmetrize[{{1,2},{3,4}},Antisymmetric[{1,2}]]",
        "{{1, 2}, {3, 4}}",
      ),
      (
        "Symmetrize[{{1,2},{3,4}}]*Symmetrize[{{1,2},{3,4}},Antisymmetric[{1,2}]]",
        "{{0, -5/4}, {5/4, 0}}",
      ),
      (
        "Symmetrize[{{1,2},{3,4}}]/2",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1/2, {1, 2} -> 5/4, {2, 2} -> 2}, Symmetric[{1, 2}]}]]",
      ),
      (
        "a Symmetrize[{{1,2},{3,4}}]+b Symmetrize[{{1,2},{3,4}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a + b, {1, 2} -> (5*a)/2 + (5*b)/2, {2, 2} -> 4*a + 4*b}, Symmetric[{1, 2}]}]]",
      ),
      (
        "I Symmetrize[{{1,2},{3,4}},Hermitian[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> I, {1, 2} -> (5*I)/2, {2, 2} -> 4*I}, Antihermitian[{1, 2}]}]]",
      ),
      (
        "Symmetrize[{{1,2},{3,4}}].{x,y}",
        "{x + (5*y)/2, (5*x)/2 + 4*y}",
      ),
      (
        "{x,y}.Symmetrize[{{1,2},{3,4}}]",
        "{x + (5*y)/2, (5*x)/2 + 4*y}",
      ),
      (
        "MatrixPower[Symmetrize[{{1,2},{3,4}}],2]",
        "{{29/4, 25/2}, {25/2, 89/4}}",
      ),
      ("Tr[Symmetrize[{{1,2},{3,4}}]]", "5"),
      ("Length[Symmetrize[{{1,2},{3,4}}]]", "2"),
      ("Total[Symmetrize[{{1,2},{3,4}}],2]", "10"),
      ("Max[Symmetrize[{{1,2},{3,4}}]]", "4"),
      (
        "Take[Symmetrize[{{1,2},{3,4}}],1]",
        "{SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 1, {2} -> 5/2}, {}}]]}",
      ),
      (
        "Join[Symmetrize[{{1,2},{3,4}}],{{1,2}}]",
        "{{1, 5/2}, {5/2, 4}, {1, 2}}",
      ),
      ("Reverse[Symmetrize[{{1,2},{3,4}}]]", "{{5/2, 4}, {1, 5/2}}"),
      (
        "Apply[List,Symmetrize[{{1,2},{3,4}}]]",
        "{{1, 5/2}, {5/2, 4}}",
      ),
      (
        "Table[r,{r,Symmetrize[{{1,2},{3,4}}]}]",
        "{SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 1, {2} -> 5/2}, {}}]], SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 5/2, {2} -> 4}, {}}]]}",
      ),
      ("Diagonal[Symmetrize[{{1,2},{3,4}}]]", "{1, 4}"),
      (
        "ArrayFlatten[{{Symmetrize[{{1,2},{3,4}}],0},{0,1}}]",
        "{{1, 5/2, 0}, {5/2, 4, 0}, {0, 0, 1}}",
      ),
      (
        "KroneckerProduct[Symmetrize[{{1,2},{3,4}}],{1,2}]",
        "{{1, 2, 5/2, 5}, {5/2, 5, 4, 8}}",
      ),
      ("LinearSolve[Symmetrize[{{1,2},{3,4}}],{1,2}]", "{4/9, 2/9}"),
      ("MatrixRank[Symmetrize[{{1,2},{3,4}}]]", "2"),
      (
        "Norm[Symmetrize[{{1,2},{3,4}}]]",
        "Sqrt[59 + 10*Sqrt[34]]/2",
      ),
      (
        "ConjugateTranspose[Symmetrize[{{1,2},{3,4}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 5/2, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      (
        "AntisymmetricMatrixQ[Symmetrize[{{1,2},{3,4}},Antisymmetric[{1,2}]]]",
        "True",
      ),
      ("SparseArray[{1,2}]=={1,2}", "True"),
      ("SparseArray[{1,2}]!={1,2}", "False"),
      ("SparseArray[{1,2}]!={1,3}", "True"),
      ("SparseArray[{1,2}]=={1,2,3}", "False"),
      (
        "Table[r,{r,SparseArray[{1,2}]}]",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {1, 2}}]",
      ),
      (
        "Table[r,{r,SparseArray[{{1,2},{3,4}}]}]",
        "{SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {1, 2}}], SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 4}}]}",
      ),
      (
        "Table[r,{r,CauchyMatrix[{1,2}]}]",
        "{{1/2, 1/3}, {1/3, 1/4}}",
      ),
      ("Sum[r,{r,SparseArray[{1,2}]}]", "3"),
      ("Product[r,{r,SparseArray[{1,2}]}]", "2"),
      ("CauchyMatrix[{1,2}]^2", "{{1/4, 1/9}, {1/9, 1/16}}"),
      ("-CauchyMatrix[{1,2}]", "{{-1/2, -1/3}, {-1/3, -1/4}}"),
      ("CauchyMatrix[{1,2}]==Normal[CauchyMatrix[{1,2}]]", "True"),
      (
        "Sin[CauchyMatrix[{1,2}]]",
        "{{Sin[1/2], Sin[1/3]}, {Sin[1/3], Sin[1/4]}}",
      ),
      (
        "Sqrt[CauchyMatrix[{1,2}]]",
        "{{1/Sqrt[2], 1/Sqrt[3]}, {1/Sqrt[3], 1/2}}",
      ),
      ("AtomQ[CauchyMatrix[{1,2}]]", "True"),
      ("AtomQ[VandermondeMatrix[{1,2}]]", "True"),
      ("Depth[CauchyMatrix[{1,2}]]", "3"),
      ("LeafCount[CauchyMatrix[{1,2}]]", "1"),
      ("Depth[SymmetrizedArray[{{1,2},{2,1}}]]", "3"),
      ("LeafCount[SymmetrizedArray[{{1,2},{2,1}}]]", "1"),
      (
        "SymmetrizedArray[{{a,2},{2,1}}]/.a->3",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "CauchyMatrix[{a,2}]/.a->3",
        "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{a, 2}, {a, 2}}]]",
      ),
      (
        "ArrayFlatten[{{SparseArray[{{1,2},{3,4}}],0},{0,1}}]",
        "{{1, 2, 0}, {3, 4, 0}, {0, 0, 1}}",
      ),
      (
        "ArrayFlatten[{{CauchyMatrix[{1,2}],0},{0,1}}]",
        "{{1/2, 1/3, 0}, {1/3, 1/4, 0}, {0, 0, 1}}",
      ),
      ("FreeQ[SymmetrizedArray[{{a,2},{2,1}}],a]", "True"),
      (
        "LeviCivitaTensor[3,SymmetrizedArray]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{{1, 2, 3} -> 1}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "LeviCivitaTensor[2,SymmetrizedArray]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> 1}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "TensorWedge[{1,2},{3,4}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> -2}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "TensorWedge[{a,b},{c,d}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> -(b*c) + a*d}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "TensorWedge[{1,2,3},{3,4,5}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> -2, {1, 3} -> -4, {2, 3} -> -2}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "TensorWedge[{{0,1},{-1,0}},{1,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2, 2}, {{}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "TensorWedge[{1,2,3},{3,4,5},{1,0,1}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{{1, 2, 3} -> -4}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "TensorWedge[{1,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 1, {2} -> 2}, {}}]]",
      ),
      (
        "TensorWedge[2,{1,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 2, {2} -> 4}, {}}]]",
      ),
      (
        "HodgeDual[{1,2,3}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> 3, {1, 3} -> -2, {2, 3} -> 1}, Antisymmetric[{1, 2}]}]]",
      ),
      ("HodgeDual[{{0,1},{-1,0}}]", "1"),
      (
        "HodgeDual[{a,b}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> -b, {2} -> a}, {}}]]",
      ),
      (
        "TensorWedge[{{1,2},{3,4}},{1,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2, 2}, {{}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "TensorWedge[{{1,2},{3,4}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> -1/2}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "TensorWedge[Symmetrize[{{1,2},{3,4}},Antisymmetric[{1,2}]]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> -1/2}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "TensorWedge[SymmetrizedArray[{{0,1,2},{-1,0,3},{-2,-3,0}}],{1,2,3}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{{1, 2, 3} -> 2}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "TensorWedge[{{0,1,2},{-1,0,3},{-2,-3,0}},{x,y,z}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{{1, 2, 3} -> 3*x - 2*y + z}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "TensorWedge[{x,y,z},{{0,1,2},{-1,0,3},{-2,-3,0}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{{1, 2, 3} -> 3*x - 2*y + z}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "TensorWedge[{1,2},{1,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "TensorWedge[{1,2},{3,4},{5,6}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2, 2}, {{}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "TensorWedge[{1},{2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{1, 1}, {{}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "TensorWedge[2,{1,2},{3,4}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> -4}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "TensorWedge[{{1,2,3},{4,5,6}}]",
        "TensorWedge[{{1, 2, 3}, {4, 5, 6}}]",
      ),
      (
        "TensorWedge[{{1,2,3},{4,5,6}},{1,2}]",
        "{{1, 2, 3}, {4, 5, 6}}  {1, 2}",
      ),
      (
        "TensorWedge[SparseArray[{1,2}],{3,4}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> -2}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "TensorWedge[{1.,2},{3,4}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> -2.}, Antisymmetric[{1, 2}]}]]",
      ),
      ("TensorWedge[0,{1,2}]", "0"),
      (
        "HodgeDual[5,2]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> 5}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "HodgeDual[5,3]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{{1, 2, 3} -> 5}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "HodgeDual[{1,2,3},3]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> 3, {1, 3} -> -2, {2, 3} -> 1}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "HodgeDual[{1,2,3},2]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2, 3}, {{{1, 2, 1} -> 1, {1, 2, 2} -> 2, {1, 2, 3} -> 3}, Antisymmetric[{1, 2}]}]]",
      ),
      ("HodgeDual[{{1,2},{3,4}}]", "-1/2"),
      (
        "HodgeDual[{{0,a,b},{-a,0,c},{-b,-c,0}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3}, {{{1} -> c, {2} -> -b, {3} -> a}, {}}]]",
      ),
      (
        "HodgeDual[HodgeDual[{1,2,3}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3}, {{{1} -> 1, {2} -> 2, {3} -> 3}, {}}]]",
      ),
      (
        "HodgeDual[HodgeDual[{a,b}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> -a, {2} -> -b}, {}}]]",
      ),
      ("HodgeDual[LeviCivitaTensor[3]]", "1"),
      (
        "HodgeDual[TensorWedge[{1,2,3},{4,5,6}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3}, {{{1} -> -3, {2} -> 6, {3} -> -3}, {}}]]",
      ),
      ("HodgeDual[{1}]", "1"),
      (
        "HodgeDual[{1,2,3},3,{1}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> 3, {1, 3} -> -2, {2, 3} -> 1}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "HodgeDual[{{1,2,3},{4,5,6},{7,8,9}},3,{1,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3}, {{{1} -> -1, {2} -> 2, {3} -> -1}, {}}]]",
      ),
      (
        "HodgeDual[{{1,2,3},{4,5,6},{7,8,9}},3,{2,1}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3}, {{{1} -> -1, {2} -> 2, {3} -> -1}, {}}]]",
      ),
      (
        "HodgeDual[1.5,2]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> 1.5}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "HodgeDual[Table[Signature[{i,j,k}],{i,3},{j,3},{k,3}]]",
        "1",
      ),
      (
        "HodgeDual[IdentityMatrix[4]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{4, 4}, {{}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "HodgeDual[SparseArray[{1,2,3}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> 3, {1, 3} -> -2, {2, 3} -> 1}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "Table[r^2,{r,SparseArray[{1,2}]}]",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {1, 4}}]",
      ),
      (
        "Table[r+1,{r,SparseArray[{1,2}]}]",
        "SparseArray[Automatic, {2}, 1, {1, {{0, 2}, {{1}, {2}}}, {2, 3}}]",
      ),
      (
        "Table[f[r],{r,SparseArray[{0,2}]}]",
        "SparseArray[Automatic, {2}, f[0], {1, {{0, 1}, {{2}}}, {f[2]}}]",
      ),
      ("Table[{r},{r,SparseArray[{0,2}]}]", "{{0}, {2}}"),
      (
        "Table[r s,{r,SparseArray[{0,2}]},{s,2}]",
        "{{0, 0}, {2, 4}}",
      ),
      (
        "Table[r s,{s,2},{r,SparseArray[{0,2}]}]",
        "{SparseArray[Automatic, {2}, 0, {1, {{0, 1}, {{2}}}, {2}}], SparseArray[Automatic, {2}, 0, {1, {{0, 1}, {{2}}}, {4}}]}",
      ),
      (
        "Table[3,{r,SparseArray[{0,2}]}]",
        "SparseArray[Automatic, {2}, 3, {1, {{0, 1}, {{2}}}, {3}}]",
      ),
      ("Sum[r^2,{r,CauchyMatrix[{1,2}]}]", "{13/36, 25/144}"),
      (
        "Table[r,{r,SymmetrizedArray[{{1,2},{3,4}}]}]",
        "{SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 1, {2} -> 2}, {}}]], SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 3, {2} -> 4}, {}}]]}",
      ),
      (r#"NumericArray[{1,2},"Integer8"]=={1,2}"#, "True"),
      ("ByteArray[{1,2}]=={1,2}", "True"),
      ("SparseArray[{{1,2},{3,4}}]==CauchyMatrix[{1,2}]", "False"),
      (
        "Replace[SymmetrizedArray[{{a,2},{2,1}}],a->3,Infinity]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      ("Cases[SymmetrizedArray[{{a,2},{2,1}}],a,Infinity]", "{}"),
      (
        "Level[SymmetrizedArray[{{a,2},{2,1}}],{-1}]",
        "{SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]}",
      ),
      ("Count[CauchyMatrix[{1,2}],_Integer,Infinity]", "0"),
      ("Position[CauchyMatrix[{1,2}],1]", "{}"),
      (
        "ArrayFlatten[{{SparseArray[{{1,2},{3,4}}],{{5},{6}}}}]",
        "{{1, 2, 5}, {3, 4, 6}}",
      ),
      (
        "ArrayFlatten[{{SymmetrizedArray[{{1,2},{3,4}}],SymmetrizedArray[{{1,2},{3,4}}]}}]",
        "{{1, 2, 1, 2}, {3, 4, 3, 4}}",
      ),
      ("SparseArray[{a,2}]=={a,2}", "True"),
      ("SparseArray[{1,2}]=={1,2}=={1,2}", "True"),
      ("SparseArray[{1,2}]!={1,2}!={1,3}", "False"),
      ("CauchyMatrix[{1,2}]!={{1,2},{3,4}}", "True"),
      ("SparseArray[{1,2}]=={1.,2.}", "True"),
      (
        "SparseArray[{a,2}]/.a->3",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {a, 2}}]",
      ),
      (
        "SparseArray[{a,2}]/.SparseArray->f",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {a, 2}}]",
      ),
      (
        "SparseArray[{a,2}]//.a->3",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {a, 2}}]",
      ),
      (
        r#"NumericArray[{1,2},"Integer8"]==NumericArray[{1,2},"Integer16"]"#,
        "True",
      ),
      (r#"NumericArray[{1,2},"Integer8"]!={1,3}"#, "True"),
      ("SparseArray[{{1,2},{3,4}}]=={{1,2},{3,4}}", "True"),
      ("SparseArray[{{1,2},{3,4}}]=={{1,2},{3,5}}", "False"),
      (
        "LeviCivitaTensor[1,SymmetrizedArray]",
        "SymmetrizedArray[StructuredArray`StructuredData[{1}, {{{1} -> 1}, {}}]]",
      ),
      ("Sum[1,{r,SparseArray[{1,2}]}]", "2"),
      ("Sum[r+s,{r,SparseArray[{1,2}]},{s,2}]", "12"),
      ("Sum[s,{r,SparseArray[{1,2}]},{s,r}]", "4"),
      ("Table[s,{r,SparseArray[{1,2}]},{s,r}]", "{{1}, {1, 2}}"),
      (
        "Table[1,{SparseArray[{1,2}]}]",
        "SparseArray[Automatic, {2}, 1, {1, {{0, 2}, {{1}, {2}}}, {1, 1}}]",
      ),
      (
        "D[SymmetrizedArray[{{a,2},{2,1}}],a]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "D[SparseArray[{a,2}],a]",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {1, 0}}]",
      ),
      (
        "D[CauchyMatrix[{a,2}],a]",
        "{{-1/2*1/a^2, -(2 + a)^(-2)}, {-(2 + a)^(-2), 0}}",
      ),
      (
        "TensorProduct[SymmetrizedArray[{{1,2},{2,1}}],3]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 6, {2, 2} -> 3}, Symmetric[{1, 2}]}]]",
      ),
      (
        "TensorContract[SymmetrizedArray[{{1,2},{2,1}}],{{1,2}}]",
        "2",
      ),
      (
        "Curl[{x y,y z,z x,t},{x,y,z,t}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{4, 4}, {{{1, 4} -> -y, {2, 4} -> -z, {3, 4} -> -x}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "Curl[x y z,{x,y,z}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> x*y, {1, 3} -> -(x*z), {2, 3} -> y*z}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "HodgeDual[{1,2,3},3,{}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3, 3}, {{{1, 2, 3, 1} -> 1, {1, 2, 3, 2} -> 2, {1, 2, 3, 3} -> 3}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "HodgeDual[{{1,2,3},{4,5,6}},3]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 2}, {{{1, 2, 1} -> 3, {1, 2, 2} -> 6, {1, 3, 1} -> -2, {1, 3, 2} -> -5, {2, 3, 1} -> 1, {2, 3, 2} -> 4}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "HodgeDual[{{1,2,3},{4,5,6}},2]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 3}, {{{1, 1} -> -4, {1, 2} -> -5, {1, 3} -> -6, {2, 1} -> 1, {2, 2} -> 2, {2, 3} -> 3}, {}}]]",
      ),
      (
        "HodgeDual[{1.,2,3}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> 3, {1, 3} -> -2, {2, 3} -> 1.}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "HodgeDual[{1,2,3,4}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{4, 4, 4}, {{{1, 2, 3} -> -4, {1, 2, 4} -> 3, {1, 3, 4} -> -2, {2, 3, 4} -> 1}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "HodgeDual[I,2]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> I}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "HodgeDual[Pi,2]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> Pi}, Antisymmetric[{1, 2}]}]]",
      ),
      ("HodgeDual[0,2]", "0"),
      (
        "HodgeDual[{0,0,0}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{}, Antisymmetric[{1, 2}]}]]",
      ),
    ]);
  }

  #[test]
  fn list_functions_of_sparse_and_structured_arrays() {
    same(&[
      ("Cases[CauchyMatrix[{1,2}],_]", "{}"),
      ("Cases[SymmetrizedArray[{{a,2},{2,1}}],_]", "{}"),
      ("Position[SymmetrizedArray[{{a,2},{2,1}}],2]", "{}"),
      (
        "DeleteCases[SymmetrizedArray[{{a,2},{2,1}}],2]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "Select[SymmetrizedArray[{{a,2},{2,1}}],True&]",
        "Select[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], True & ]",
      ),
      (
        "Replace[SymmetrizedArray[{{a,2},{2,1}}],2->3,{2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      ("f@@SymmetrizedArray[{{a,2},{2,1}}]", "f[{a, 2}, {2, 1}]"),
      ("f@@CauchyMatrix[{1,2}]", "f[{1/2, 1/3}, {1/3, 1/4}]"),
      (
        "MapThread[f,{SparseArray[{1,2}],{3,4}}]",
        "{f[1, 3], f[2, 4]}",
      ),
      (
        "Fold[f,x,SparseArray[{1,2}]]",
        "Fold[f, x, SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {1, 2}}]]",
      ),
      (
        "FoldList[f,x,CauchyMatrix[{1,2}]]",
        "FoldList[f, x, CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]]",
      ),
      ("Total[SymmetrizedArray[{{a,2},{2,1}}]]", "{2 + a, 3}"),
      ("Total[SymmetrizedArray[{{a,2},{2,1}}],2]", "5 + a"),
      ("Sort[SymmetrizedArray[{{3,2},{2,1}}]]", "{{2, 1}, {3, 2}}"),
      (
        "Sort[SparseArray[{3,2}]]",
        "Sort[SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}]]",
      ),
      (
        "Partition[SymmetrizedArray[{{3,2},{2,1}}],1]",
        "{{{3, 2}}, {{2, 1}}}",
      ),
      (
        "Append[SymmetrizedArray[{{3,2},{2,1}}],{1,1}]",
        "{{3, 2}, {2, 1}, {1, 1}}",
      ),
      (
        "Append[CauchyMatrix[{1,2}],{1,1}]",
        "{{1/2, 1/3}, {1/3, 1/4}, {1, 1}}",
      ),
      (
        "Insert[CauchyMatrix[{1,2}],x,1]",
        "{x, {1/2, 1/3}, {1/3, 1/4}}",
      ),
      ("Delete[CauchyMatrix[{1,2}],1]", "{{1/3, 1/4}}"),
      (
        "ReplacePart[CauchyMatrix[{1,2}],{1,1}->x]",
        "{{x, 1/3}, {1/3, 1/4}}",
      ),
      (
        "ReplacePart[SymmetrizedArray[{{3,2},{2,1}}],{1,1}->x]",
        "{{x, 2}, {2, 1}}",
      ),
      (
        "MapAt[f,SymmetrizedArray[{{3,2},{2,1}}],1]",
        "{f[{3, 2}], {2, 1}}",
      ),
      ("MapAt[f,SparseArray[{1,2}],1]", "{f[1], 2}"),
      (
        "Union[CauchyMatrix[{1,2}]]",
        "Union[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]]",
      ),
      (
        "Tally[CauchyMatrix[{1,2}]]",
        "{{{1/2, 1/3}, 1}, {{1/3, 1/4}, 1}}",
      ),
      (
        "Riffle[CauchyMatrix[{1,2}],x]",
        "{{1/2, 1/3}, x, {1/3, 1/4}}",
      ),
      ("Differences[CauchyMatrix[{1,2}]]", "{{-1/6, -1/12}}"),
      ("Differences[SymmetrizedArray[{{3,2},{2,1}}]]", "{{-1, -1}}"),
      (
        "PadRight[CauchyMatrix[{1,2}],{3,3}]",
        "{{1/2, 1/3, 0}, {1/3, 1/4, 0}, {0, 0, 0}}",
      ),
      (
        "ArrayPad[CauchyMatrix[{1,2}],1]",
        "{{0, 0, 0, 0}, {0, 1/2, 1/3, 0}, {0, 1/3, 1/4, 0}, {0, 0, 0, 0}}",
      ),
      (
        "RotateLeft[CauchyMatrix[{1,2}]]",
        "RotateLeft[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]]",
      ),
      (
        "RotateLeft[SymmetrizedArray[{{3,2},{2,1}}]]",
        "RotateLeft[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "Thread[f[CauchyMatrix[{1,2}]]]",
        "{f[{1/2, 1/3}], f[{1/3, 1/4}]}",
      ),
      ("Extract[CauchyMatrix[{1,2}],{1,1}]", "1/2"),
      ("Extract[SymmetrizedArray[{{3,2},{2,1}}],{1,1}]", "3"),
      ("Table[1,{CauchyMatrix[{1,2}]}]", "{1, 1}"),
      (
        "D[SparseArray[{x,x^2}],x]",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {1, 2*x}}]",
      ),
      (
        "D[SparseArray[{x,x^2}],{x,2}]",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {0, 2}}]",
      ),
      (
        "D[SymmetrizedArray[{{x,x^2},{x^2,3}}],{{x,y}}]",
        "{{{1, 0}, {2*x, 0}}, {{2*x, 0}, {0, 0}}}",
      ),
      (
        "D[SparseArray[{x,x y}],x,y]",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {0, 1}}]",
      ),
      (
        "Integrate[SparseArray[{x,x^2}],x]",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {x^2/2, x^3/3}}]",
      ),
      (
        "Together[SymmetrizedArray[{{1/x+1,2},{2,1}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> (1 + x)/x, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "ToString[CauchyMatrix[{1,2}]]",
        r#""CauchyMatrix[{2, 2}, -Structured Data-]""#,
      ),
      (
        "Fold[f,x,SparseArray[{{3,2},{2,1}}]]",
        "Fold[f, x, SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]]",
      ),
      (
        "FoldList[f,x,SparseArray[{{3,2},{2,1}}]]",
        "FoldList[f, x, SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]]",
      ),
      (
        "Fold[f,SparseArray[{{3,2},{2,1}}]]",
        "Fold[f, SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]]",
      ),
      (
        "Union[SparseArray[{{3,2},{2,1}}]]",
        "Union[SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]]",
      ),
      (
        "Sort[SparseArray[{{3,2},{2,1}}]]",
        "Sort[SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]]",
      ),
      (
        "SortBy[SparseArray[{{3,2},{2,1}}],First]",
        "SortBy[SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}], First]",
      ),
      (
        "Ordering[SparseArray[{{3,2},{2,1}}]]",
        "Ordering[SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]]",
      ),
      (
        "SelectFirst[SparseArray[{{3,2},{2,1}}],True&]",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}]",
      ),
      (
        "DeleteDuplicates[SparseArray[{{3,2},{2,1}}]]",
        "{{3, 2}, {2, 1}}",
      ),
      (
        "DeleteDuplicatesBy[SparseArray[{{3,2},{2,1}}],First]",
        "{{3, 2}, {2, 1}}",
      ),
      (
        "Tally[SparseArray[{{3,2},{2,1}}]]",
        "{{{3, 2}, 1}, {{2, 1}, 1}}",
      ),
      (
        "Split[SparseArray[{{3,2},{2,1}}]]",
        "Split[SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]]",
      ),
      (
        "MapAt[f,SparseArray[{{3,2},{2,1}}],1]",
        "{f[SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}]], SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {2, 1}}]}",
      ),
      ("Differences[SparseArray[{{3,2},{2,1}}]]", "{{-1, -1}}"),
      ("Accumulate[SparseArray[{{3,2},{2,1}}]]", "{{3, 2}, {5, 3}}"),
      (
        "Extract[SparseArray[{{3,2},{2,1}}],1]",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}]",
      ),
      (
        "Extract[SparseArray[{{3,2},{2,1}}],{{1},{2}}]",
        "{SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}], SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {2, 1}}]}",
      ),
      (
        "Pick[SparseArray[{{3,2},{2,1}}],{True,False}]",
        "{SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}]}",
      ),
      (
        "TakeWhile[SparseArray[{{3,2},{2,1}}],True&]",
        "{SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}], SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {2, 1}}]}",
      ),
      ("LengthWhile[SparseArray[{{3,2},{2,1}}],True&]", "2"),
      ("AnyTrue[SparseArray[{{3,2},{2,1}}],ListQ]", "False"),
      ("NoneTrue[SparseArray[{{3,2},{2,1}}],ListQ]", "True"),
      (
        "AssociationThread[{a,b},SparseArray[{{3,2},{2,1}}]]",
        "<|a -> SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}], b -> SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {2, 1}}]|>",
      ),
      (
        "Permutations[SparseArray[{{3,2},{2,1}}]]",
        "Permutations[SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]]",
      ),
      (
        "Tuples[SparseArray[{{3,2},{2,1}}],1]",
        "{{SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}]}, {SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {2, 1}}]}}",
      ),
      (
        "Tuples[{SparseArray[{{3,2},{2,1}}],{x}}]",
        "{{SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}], x}, {SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {2, 1}}], x}}",
      ),
      (
        "Signature[SparseArray[{{3,2},{2,1}}]]",
        "Signature[SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]]",
      ),
      ("Nearest[SparseArray[{{3,2},{2,1}}],{1,1}]", "{{2, 1}}"),
      (
        "Inner[f,SparseArray[{{3,2},{2,1}}],{1,2},g]",
        "{g[f[3, 1], f[2, 2]], g[f[2, 1], f[1, 2]]}",
      ),
      (
        "Rescale[SparseArray[{{3,2},{2,1}}]]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {1, 1/2, 1/2, 0}}]",
      ),
      (
        "ToString[SparseArray[{{3,2},{2,1}}]]",
        r#""SparseArray[<4>, {2, 2}]""#,
      ),
      (
        "Replace[SparseArray[{{3,2},{2,1}}],{x_,y_}:>x,{1}]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]",
      ),
      (
        "Map[f,SparseArray[{{3,2},{2,1}}],{2}]",
        "SparseArray[Automatic, {2, 2}, f[0], {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {f[3], f[2], f[2], f[1]}}]",
      ),
      (
        "Clip[SparseArray[{{3,2},{2,1}}]]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {1, 1, 1, 1}}]",
      ),
      (
        "D[SparseArray[{{3,2},{2,1}}],x]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 0, 0}, {}}, {}}]",
      ),
      (
        "ConjugateTranspose[SparseArray[{{3,2},{2,1}}]]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]",
      ),
      (
        "SparseArray[SparseArray[{{3,2},{2,1}}]]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]",
      ),
      (
        "Covariance[SparseArray[{{3,2},{2,1}}]]",
        "{{1/2, 1/2}, {1/2, 1/2}}",
      ),
      (
        "Fold[f,x,CauchyMatrix[{1,2}]]",
        "Fold[f, x, CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]]",
      ),
      (
        "Fold[f,CauchyMatrix[{1,2}]]",
        "Fold[f, CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]]",
      ),
      ("Sort[CauchyMatrix[{1,2}]]", "{{1/3, 1/4}, {1/2, 1/3}}"),
      (
        "SortBy[CauchyMatrix[{1,2}],First]",
        "SortBy[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]], First]",
      ),
      (
        "ReverseSort[CauchyMatrix[{1,2}]]",
        "{{1/2, 1/3}, {1/3, 1/4}}",
      ),
      (
        "Ordering[CauchyMatrix[{1,2}]]",
        "Ordering[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]]",
      ),
      (
        "RotateRight[CauchyMatrix[{1,2}],1]",
        "RotateRight[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]], 1]",
      ),
      (
        "Select[CauchyMatrix[{1,2}],True&]",
        "Select[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]], True & ]",
      ),
      (
        "SelectFirst[CauchyMatrix[{1,2}],True&]",
        "SelectFirst[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]], True & ]",
      ),
      (
        "DeleteDuplicates[CauchyMatrix[{1,2}]]",
        "{{1/2, 1/3}, {1/3, 1/4}}",
      ),
      (
        "DeleteDuplicatesBy[CauchyMatrix[{1,2}],First]",
        "DeleteDuplicatesBy[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]], First]",
      ),
      (
        "Split[CauchyMatrix[{1,2}]]",
        "Split[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]]",
      ),
      (
        "Partition[CauchyMatrix[{1,2}],1]",
        "{{{1/2, 1/3}}, {{1/3, 1/4}}}",
      ),
      (
        "Prepend[CauchyMatrix[{1,2}],{1,1}]",
        "{{1, 1}, {1/2, 1/3}, {1/3, 1/4}}",
      ),
      (
        "Insert[CauchyMatrix[{1,2}],{1,1},2]",
        "{{1/2, 1/3}, {1, 1}, {1/3, 1/4}}",
      ),
      ("ReplacePart[CauchyMatrix[{1,2}],1->x]", "{x, {1/3, 1/4}}"),
      (
        "MapAt[f,CauchyMatrix[{1,2}],1]",
        "{f[{1/2, 1/3}], {1/3, 1/4}}",
      ),
      (
        "PadRight[CauchyMatrix[{1,2}],3]",
        "{{1/2, 1/3}, {1/3, 1/4}, 0}",
      ),
      (
        "PadLeft[CauchyMatrix[{1,2}],3]",
        "{0, {1/2, 1/3}, {1/3, 1/4}}",
      ),
      ("Extract[CauchyMatrix[{1,2}],1]", "{1/2, 1/3}"),
      (
        "Extract[CauchyMatrix[{1,2}],{{1},{2}}]",
        "{{1/2, 1/3}, {1/3, 1/4}}",
      ),
      (
        "MapIndexed[f,CauchyMatrix[{1,2}]]",
        "{f[{1/2, 1/3}, {1}], f[{1/3, 1/4}, {2}]}",
      ),
      (
        "MapThread[f,{CauchyMatrix[{1,2}],CauchyMatrix[{1,2}]}]",
        "{f[{1/2, 1/3}, {1/2, 1/3}], f[{1/3, 1/4}, {1/3, 1/4}]}",
      ),
      ("Position[CauchyMatrix[{1,2}],2]", "{}"),
      (
        "FirstPosition[CauchyMatrix[{1,2}],2]",
        r#"Missing["NotFound"]"#,
      ),
      ("FirstCase[CauchyMatrix[{1,2}],_]", r#"Missing["NotFound"]"#),
      ("Pick[CauchyMatrix[{1,2}],{True,False}]", "{{1/2, 1/3}}"),
      (
        "Intersection[CauchyMatrix[{1,2}],CauchyMatrix[{1,2}]]",
        "Intersection[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]], CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]]",
      ),
      ("Variance[CauchyMatrix[{1,2}]]", "{1/72, 1/288}"),
      ("Median[CauchyMatrix[{1,2}]]", "{5/12, 7/24}"),
      ("Commonest[CauchyMatrix[{1,2}]]", "{{1/2, 1/3}, {1/3, 1/4}}"),
      (
        "TakeWhile[CauchyMatrix[{1,2}],True&]",
        "TakeWhile[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]], True & ]",
      ),
      (
        "LengthWhile[CauchyMatrix[{1,2}],True&]",
        "LengthWhile[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]], True & ]",
      ),
      ("AllTrue[CauchyMatrix[{1,2}],ListQ]", "True"),
      ("AnyTrue[CauchyMatrix[{1,2}],ListQ]", "True"),
      ("NoneTrue[CauchyMatrix[{1,2}],ListQ]", "False"),
      (
        "AssociationThread[{a,b},CauchyMatrix[{1,2}]]",
        "<|a -> {1/2, 1/3}, b -> {1/3, 1/4}|>",
      ),
      (
        "Subsets[CauchyMatrix[{1,2}]]",
        "Subsets[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]]",
      ),
      (
        "Permutations[CauchyMatrix[{1,2}]]",
        "Permutations[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]]",
      ),
      (
        "Tuples[CauchyMatrix[{1,2}],1]",
        "{{{1/2, 1/3}}, {{1/3, 1/4}}}",
      ),
      (
        "Tuples[{CauchyMatrix[{1,2}],{x}}]",
        "{{{1/2, 1/3}, x}, {{1/3, 1/4}, x}}",
      ),
      (
        "ArrayReshape[CauchyMatrix[{1,2}],4]",
        "{1/2, 1/3, 1/3, 1/4}",
      ),
      (
        "Signature[CauchyMatrix[{1,2}]]",
        "Signature[CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]]",
      ),
      ("Nearest[CauchyMatrix[{1,2}],{1,1}]", "{{1/2, 1/3}}"),
      (
        "Inner[f,CauchyMatrix[{1,2}],{1,2},g]",
        "{g[f[1/2, 1], f[1/3, 2]], g[f[1/3, 1], f[1/4, 2]]}",
      ),
      ("Rescale[CauchyMatrix[{1,2}]]", "{{1, 1/3}, {1/3, 0}}"),
      ("CauchyMatrix[{1,2}][[All,1]]", "{1/2, 1/3}"),
      ("CauchyMatrix[{1,2}]^2", "{{1/4, 1/9}, {1/9, 1/16}}"),
      ("-CauchyMatrix[{1,2}]", "{{-1/2, -1/3}, {-1/3, -1/4}}"),
      (
        "Boole[CauchyMatrix[{1,2}]]",
        "{{Boole[1/2], Boole[1/3]}, {Boole[1/3], Boole[1/4]}}",
      ),
      ("Level[CauchyMatrix[{1,2}],1]", "{}"),
      ("Depth[CauchyMatrix[{1,2}]]", "3"),
      ("LeafCount[CauchyMatrix[{1,2}]]", "1"),
      (
        "N[CauchyMatrix[{1,2}]]",
        "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1., 2.}, {1., 2.}}]]",
      ),
      ("Re[CauchyMatrix[{1,2}]]", "{{1/2, 1/3}, {1/3, 1/4}}"),
      ("Factor[CauchyMatrix[{1,2}]]", "{{1/2, 1/3}, {1/3, 1/4}}"),
      ("Together[CauchyMatrix[{1,2}]]", "{{1/2, 1/3}, {1/3, 1/4}}"),
      ("Apart[CauchyMatrix[{1,2}]]", "{{1/2, 1/3}, {1/3, 1/4}}"),
      ("Round[CauchyMatrix[{1,2}]]", "{{0, 0}, {0, 0}}"),
      ("Clip[CauchyMatrix[{1,2}]]", "{{1/2, 1/3}, {1/3, 1/4}}"),
      ("UnitStep[CauchyMatrix[{1,2}]]", "{{1, 1}, {1, 1}}"),
      ("Mod[CauchyMatrix[{1,2}],2]", "{{1/2, 1/3}, {1/3, 1/4}}"),
      (
        "BitAnd[CauchyMatrix[{1,2}],1]",
        "{{BitAnd[1/2, 1], BitAnd[1/3, 1]}, {BitAnd[1/3, 1], BitAnd[1/4, 1]}}",
      ),
      ("GCD[CauchyMatrix[{1,2}],2]", "{{1/2, 1/3}, {1/3, 1/4}}"),
      ("Quotient[CauchyMatrix[{1,2}],2]", "{{0, 0}, {0, 0}}"),
      ("Sign[CauchyMatrix[{1,2}]]", "{{1, 1}, {1, 1}}"),
      (
        "Exp[CauchyMatrix[{1,2}]]",
        "{{Sqrt[E], E^(1/3)}, {E^(1/3), E^(1/4)}}",
      ),
      (
        "D[CauchyMatrix[{1,2}],x]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 0, 0}, {}}, {}}]",
      ),
      ("Coefficient[CauchyMatrix[{1,2}],x]", "{{0, 0}, {0, 0}}"),
      ("Exponent[CauchyMatrix[{1,2}],x]", "{{0, 0}, {0, 0}}"),
      (
        "ConjugateTranspose[CauchyMatrix[{1,2}]]",
        "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {1, 2}}]]",
      ),
      (
        "ListConvolve[CauchyMatrix[{1,2}],CauchyMatrix[{1,2}]]",
        "{{17/36}}",
      ),
      ("Correlation[CauchyMatrix[{1,2}]]", "{{1, 1}, {1, 1}}"),
      (
        "Covariance[CauchyMatrix[{1,2}]]",
        "{{1/72, 1/144}, {1/144, 1/288}}",
      ),
      (
        "Fold[f,x,SymmetrizedArray[{{3,2},{2,1}}]]",
        "Fold[f, x, SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "FoldList[f,x,SymmetrizedArray[{{3,2},{2,1}}]]",
        "FoldList[f, x, SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "Fold[f,SymmetrizedArray[{{3,2},{2,1}}]]",
        "Fold[f, SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "Union[SymmetrizedArray[{{3,2},{2,1}}]]",
        "Union[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "Union[SymmetrizedArray[{{3,2},{2,1}}],{x}]",
        "Union[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], {x}]",
      ),
      (
        "SortBy[SymmetrizedArray[{{3,2},{2,1}}],First]",
        "SortBy[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], First]",
      ),
      (
        "ReverseSort[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{3, 2}, {2, 1}}",
      ),
      (
        "Ordering[SymmetrizedArray[{{3,2},{2,1}}]]",
        "Ordering[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "RotateRight[SymmetrizedArray[{{3,2},{2,1}}],1]",
        "RotateRight[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], 1]",
      ),
      (
        "Select[SymmetrizedArray[{{3,2},{2,1}}],True&]",
        "Select[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], True & ]",
      ),
      (
        "SelectFirst[SymmetrizedArray[{{3,2},{2,1}}],True&]",
        "SelectFirst[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], True & ]",
      ),
      (
        "DeleteDuplicates[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{3, 2}, {2, 1}}",
      ),
      (
        "DeleteDuplicatesBy[SymmetrizedArray[{{3,2},{2,1}}],First]",
        "DeleteDuplicatesBy[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], First]",
      ),
      (
        "Tally[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{{3, 2}, 1}, {{2, 1}, 1}}",
      ),
      (
        "Counts[SymmetrizedArray[{{3,2},{2,1}}]]",
        "Counts[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "Gather[SymmetrizedArray[{{3,2},{2,1}}]]",
        "Gather[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "GatherBy[SymmetrizedArray[{{3,2},{2,1}}],First]",
        "GatherBy[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], First]",
      ),
      (
        "GroupBy[SymmetrizedArray[{{3,2},{2,1}}],First]",
        "GroupBy[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], First]",
      ),
      (
        "Split[SymmetrizedArray[{{3,2},{2,1}}]]",
        "Split[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "SplitBy[SymmetrizedArray[{{3,2},{2,1}}],First]",
        "SplitBy[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], First]",
      ),
      (
        "Prepend[SymmetrizedArray[{{3,2},{2,1}}],{1,1}]",
        "{{1, 1}, {3, 2}, {2, 1}}",
      ),
      (
        "Insert[SymmetrizedArray[{{3,2},{2,1}}],{1,1},2]",
        "{{3, 2}, {1, 1}, {2, 1}}",
      ),
      (
        "Delete[SymmetrizedArray[{{3,2},{2,1}}],1]",
        "{SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 2, {2} -> 1}, {}}]]}",
      ),
      (
        "ReplacePart[SymmetrizedArray[{{3,2},{2,1}}],1->x]",
        "{x, {2, 1}}",
      ),
      (
        "Riffle[SymmetrizedArray[{{3,2},{2,1}}],x]",
        "{{3, 2}, x, {2, 1}}",
      ),
      (
        "Accumulate[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{3, 2}, {5, 3}}",
      ),
      (
        "PadRight[SymmetrizedArray[{{3,2},{2,1}}],3]",
        "{{3, 2}, {2, 1}, 0}",
      ),
      (
        "PadLeft[SymmetrizedArray[{{3,2},{2,1}}],3]",
        "{0, {3, 2}, {2, 1}}",
      ),
      (
        "ArrayPad[SymmetrizedArray[{{3,2},{2,1}}],1]",
        "{{0, 0, 0, 0}, {0, 3, 2, 0}, {0, 2, 1, 0}, {0, 0, 0, 0}}",
      ),
      (
        "Thread[f[SymmetrizedArray[{{3,2},{2,1}}]]]",
        "{f[{3, 2}], f[{2, 1}]}",
      ),
      (
        "Extract[SymmetrizedArray[{{3,2},{2,1}}],1]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 3, {2} -> 2}, {}}]]",
      ),
      ("Position[SymmetrizedArray[{{3,2},{2,1}}],2]", "{}"),
      (
        "FirstPosition[SymmetrizedArray[{{3,2},{2,1}}],2]",
        r#"Missing["NotFound"]"#,
      ),
      (
        "FirstCase[SymmetrizedArray[{{3,2},{2,1}}],_]",
        r#"Missing["NotFound"]"#,
      ),
      (
        "Pick[SymmetrizedArray[{{3,2},{2,1}}],{True,False}]",
        "{SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 3, {2} -> 2}, {}}]]}",
      ),
      (
        "Complement[SymmetrizedArray[{{3,2},{2,1}}],{{3,2}}]",
        "Complement[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], {{3, 2}}]",
      ),
      (
        "Join[SymmetrizedArray[{{3,2},{2,1}}],{{1,1}}]",
        "{{3, 2}, {2, 1}, {1, 1}}",
      ),
      (
        "Reverse[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{2, 1}, {3, 2}}",
      ),
      (
        "Reverse[SymmetrizedArray[{{3,2},{2,1}}],2]",
        "{{2, 3}, {1, 2}}",
      ),
      ("Total[SymmetrizedArray[{{3,2},{2,1}}]]", "{5, 3}"),
      ("Total[SymmetrizedArray[{{3,2},{2,1}}],2]", "8"),
      ("Mean[SymmetrizedArray[{{3,2},{2,1}}]]", "{5/2, 3/2}"),
      ("Variance[SymmetrizedArray[{{3,2},{2,1}}]]", "{1/2, 1/2}"),
      ("Median[SymmetrizedArray[{{3,2},{2,1}}]]", "{5/2, 3/2}"),
      (
        "Commonest[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{3, 2}, {2, 1}}",
      ),
      ("Max[SymmetrizedArray[{{3,2},{2,1}}]]", "3"),
      ("MinMax[SymmetrizedArray[{{3,2},{2,1}}]]", "{1, 3}"),
      (
        "TakeWhile[SymmetrizedArray[{{3,2},{2,1}}],True&]",
        "TakeWhile[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], True & ]",
      ),
      (
        "LengthWhile[SymmetrizedArray[{{3,2},{2,1}}],True&]",
        "LengthWhile[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]], True & ]",
      ),
      (
        "Take[SymmetrizedArray[{{3,2},{2,1}}],1]",
        "{SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 3, {2} -> 2}, {}}]]}",
      ),
      (
        "TakeLast[{SymmetrizedArray[{{3,2},{2,1}}]},1]",
        "TakeLast[{SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]}, 1]",
      ),
      ("AllTrue[SymmetrizedArray[{{3,2},{2,1}}],ListQ]", "False"),
      ("AnyTrue[SymmetrizedArray[{{3,2},{2,1}}],ListQ]", "False"),
      ("NoneTrue[SymmetrizedArray[{{3,2},{2,1}}],ListQ]", "True"),
      (
        "Subsets[SymmetrizedArray[{{3,2},{2,1}}]]",
        "Subsets[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "Permutations[SymmetrizedArray[{{3,2},{2,1}}]]",
        "Permutations[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "Tuples[SymmetrizedArray[{{3,2},{2,1}}],1]",
        "{{{3, 2}}, {{2, 1}}}",
      ),
      (
        "Tuples[{SymmetrizedArray[{{3,2},{2,1}}],{x}}]",
        "{{{3, 2}, x}, {{2, 1}, x}}",
      ),
      (
        "ArrayReshape[SymmetrizedArray[{{3,2},{2,1}}],4]",
        "{3, 2, 2, 1}",
      ),
      ("Dimensions[SymmetrizedArray[{{3,2},{2,1}}]]", "{2, 2}"),
      ("ArrayDepth[SymmetrizedArray[{{3,2},{2,1}}]]", "2"),
      (
        "Signature[SymmetrizedArray[{{3,2},{2,1}}]]",
        "Signature[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      ("MatrixQ[SymmetrizedArray[{{3,2},{2,1}}]]", "True"),
      ("Nearest[SymmetrizedArray[{{3,2},{2,1}}],{1,1}]", "{{2, 1}}"),
      (
        "Inner[f,SymmetrizedArray[{{3,2},{2,1}}],{1,2},g]",
        "{g[f[3, 1], f[2, 2]], g[f[2, 1], f[1, 2]]}",
      ),
      (
        "Outer[f,SymmetrizedArray[{{3,2},{2,1}}],{1,2}]",
        "{{{f[3, 1], f[3, 2]}, {f[2, 1], f[2, 2]}}, {{f[2, 1], f[2, 2]}, {f[1, 1], f[1, 2]}}}",
      ),
      (
        "Rescale[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{1, 1/2}, {1/2, 0}}",
      ),
      (
        "Normalize[{1,2}.SymmetrizedArray[{{3,2},{2,1}}]]",
        "{7/Sqrt[65], 4/Sqrt[65]}",
      ),
      (
        "ToString[SymmetrizedArray[{{3,2},{2,1}}]]",
        r#""SymmetrizedArray[{2, 2}, <3,Symmetric[{1, 2}]>]""#,
      ),
      (
        "ToString[SymmetrizedArray[{{3,2},{2,1}}],InputForm]",
        r#""SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]""#,
      ),
      (
        r#"StringForm["``",SymmetrizedArray[{{3,2},{2,1}}]]"#,
        r#"StringForm["``", SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]"#,
      ),
      (
        "SymmetrizedArray[{{3,2},{2,1}}][[1]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 3, {2} -> 2}, {}}]]",
      ),
      ("SymmetrizedArray[{{3,2},{2,1}}][[1,1]]", "3"),
      (
        "SymmetrizedArray[{{3,2},{2,1}}][[All,1]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 3, {2} -> 2}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{3,2},{2,1}}][[-1]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 2, {2} -> 1}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{3,2},{2,1}}][[1;;1]]",
        "{SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 3, {2} -> 2}, {}}]]}",
      ),
      (
        "SymmetrizedArray[{{3,2},{2,1}}][[{1}]]",
        "{SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 3, {2} -> 2}, {}}]]}",
      ),
      ("SymmetrizedArray[{{3,2},{2,1}}]+1", "{{4, 3}, {3, 2}}"),
      (
        "2SymmetrizedArray[{{3,2},{2,1}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 6, {1, 2} -> 4, {2, 2} -> 2}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{3,2},{2,1}}].SymmetrizedArray[{{3,2},{2,1}}]",
        "{{13, 8}, {8, 5}}",
      ),
      (
        "SymmetrizedArray[{{3,2},{2,1}}]/2",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3/2, {1, 2} -> 1, {2, 2} -> 1/2}, Symmetric[{1, 2}]}]]",
      ),
      ("SymmetrizedArray[{{3,2},{2,1}}]^2", "{{9, 4}, {4, 1}}"),
      (
        "-SymmetrizedArray[{{3,2},{2,1}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> -3, {1, 2} -> -2, {2, 2} -> -1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{3,2},{2,1}}]-SymmetrizedArray[{{3,2},{2,1}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{3,2},{2,1}}]+{{1,1},{1,1}}",
        "{{4, 3}, {3, 2}}",
      ),
      ("SymmetrizedArray[{{3,2},{2,1}}]*{1,2}", "{{3, 2}, {4, 2}}"),
      ("{1,2}.SymmetrizedArray[{{3,2},{2,1}}]", "{7, 4}"),
      ("SymmetrizedArray[{{3,2},{2,1}}].{1,2}", "{7, 4}"),
      (
        "MatrixPower[SymmetrizedArray[{{3,2},{2,1}}],2]",
        "{{13, 8}, {8, 5}}",
      ),
      ("Tr[SymmetrizedArray[{{3,2},{2,1}}]]", "4"),
      ("Det[SymmetrizedArray[{{3,2},{2,1}}]]", "-1"),
      ("Diagonal[SymmetrizedArray[{{3,2},{2,1}}]]", "{3, 1}"),
      (
        "Boole[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{Boole[3], Boole[2]}, {Boole[2], Boole[1]}}",
      ),
      (
        "Replace[SymmetrizedArray[{{3,2},{2,1}}],{x_,y_}:>x,{1}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "Rest[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 2, {2} -> 1}, {}}]]}",
      ),
      (
        "Flatten[SymmetrizedArray[{{3,2},{2,1}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{4}, {{{1} -> 3, {2} -> 2, {3} -> 2, {4} -> 1}, {}}]]",
      ),
      ("Level[SymmetrizedArray[{{3,2},{2,1}}],1]", "{}"),
      ("Depth[SymmetrizedArray[{{3,2},{2,1}}]]", "3"),
      ("Length[SymmetrizedArray[{{3,2},{2,1}}]]", "2"),
      ("LeafCount[SymmetrizedArray[{{3,2},{2,1}}]]", "1"),
      (
        "Apply[f,SymmetrizedArray[{{3,2},{2,1}}]]",
        "f[{3, 2}, {2, 1}]",
      ),
      (
        "Apply[f,SymmetrizedArray[{{3,2},{2,1}}],{1}]",
        "{f[3, 2], f[2, 1]}",
      ),
      (
        "Map[f,SymmetrizedArray[{{3,2},{2,1}}],{2}]",
        "{{f[3], f[2]}, {f[2], f[1]}}",
      ),
      (
        "Nest[f,SymmetrizedArray[{{3,2},{2,1}}],1]",
        "f[SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]]",
      ),
      (
        "If[True,SymmetrizedArray[{{3,2},{2,1}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "N[SymmetrizedArray[{{3,2},{2,1}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3., {1, 2} -> 2., {2, 2} -> 1.}, Symmetric[{1, 2}]}]]",
      ),
      ("Re[SymmetrizedArray[{{3,2},{2,1}}]]", "{{3, 2}, {2, 1}}"),
      (
        "Expand[SymmetrizedArray[{{3,2},{2,1}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "Factor[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{3, 2}, {2, 1}}",
      ),
      (
        "Simplify[SymmetrizedArray[{{3,2},{2,1}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "Together[SymmetrizedArray[{{3,2},{2,1}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      ("Apart[SymmetrizedArray[{{3,2},{2,1}}]]", "{{3, 2}, {2, 1}}"),
      (
        "Normal[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{3, 2}, {2, 1}}",
      ),
      (
        "Rationalize[SymmetrizedArray[{{3,2},{2,1}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      ("Round[SymmetrizedArray[{{3,2},{2,1}}]]", "{{3, 2}, {2, 1}}"),
      ("Clip[SymmetrizedArray[{{3,2},{2,1}}]]", "{{1, 1}, {1, 1}}"),
      (
        "UnitStep[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{1, 1}, {1, 1}}",
      ),
      ("Mod[SymmetrizedArray[{{3,2},{2,1}}],2]", "{{1, 0}, {0, 1}}"),
      (
        "BitAnd[SymmetrizedArray[{{3,2},{2,1}}],1]",
        "{{1, 0}, {0, 1}}",
      ),
      ("GCD[SymmetrizedArray[{{3,2},{2,1}}],2]", "{{1, 2}, {2, 1}}"),
      (
        "Quotient[SymmetrizedArray[{{3,2},{2,1}}],2]",
        "{{1, 1}, {1, 0}}",
      ),
      ("Sign[SymmetrizedArray[{{3,2},{2,1}}]]", "{{1, 1}, {1, 1}}"),
      (
        "Exp[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{E^3, E^2}, {E^2, E}}",
      ),
      (
        "Integrate[SymmetrizedArray[{{3,2},{2,1}}],x]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3*x, {1, 2} -> 2*x, {2, 2} -> x}, Symmetric[{1, 2}]}]]",
      ),
      (
        "Limit[SymmetrizedArray[{{3,2},{2,1}}],x->1]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "Series[SymmetrizedArray[{{3,2},{2,1}}],{x,0,1}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "D[SymmetrizedArray[{{3,2},{2,1}}],x]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 0, 0}, {}}, {}}]",
      ),
      (
        "Variables[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]}",
      ),
      (
        "Coefficient[SymmetrizedArray[{{3,2},{2,1}}],x]",
        "{{0, 0}, {0, 0}}",
      ),
      (
        "Exponent[SymmetrizedArray[{{3,2},{2,1}}],x]",
        "{{0, 0}, {0, 0}}",
      ),
      (
        "Solve[SymmetrizedArray[{{3,2},{2,1}}].{x,y}=={1,2},{x,y}]",
        "{{x -> 3, y -> -4}}",
      ),
      (
        "LinearSolve[SymmetrizedArray[{{3,2},{2,1}}],{1,2}]",
        "{3, -4}",
      ),
      (
        "Eigenvalues[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{2 + Sqrt[5], 2 - Sqrt[5]}",
      ),
      (
        "Transpose[SymmetrizedArray[{{3,2},{2,1}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "ConjugateTranspose[SymmetrizedArray[{{3,2},{2,1}}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 3, {1, 2} -> 2, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SparseArray[SymmetrizedArray[{{3,2},{2,1}}]]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {3, 2, 2, 1}}]",
      ),
      (
        "ArrayRules[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{1, 1} -> 3, {1, 2} -> 2, {2, 1} -> 2, {2, 2} -> 1, {_, _} -> 0}",
      ),
      (
        "ListConvolve[SymmetrizedArray[{{3,2},{2,1}}],SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{14}}",
      ),
      (
        "Correlation[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{1, 1}, {1, 1}}",
      ),
      (
        "Covariance[SymmetrizedArray[{{3,2},{2,1}}]]",
        "{{1/2, 1/2}, {1/2, 1/2}}",
      ),
      (
        "ToString[VandermondeMatrix[{1,2}]]",
        r#""VandermondeMatrix[{2, 2}, -Structured Data-]""#,
      ),
      (
        "ToString[PermutationMatrix[{2,1}]]",
        r#""PermutationMatrix[{2, 2}, -Structured Data-]""#,
      ),
      (
        "ToString[BlockDiagonalMatrix[{{{1}},{{2}}}]]",
        r#""BlockDiagonalMatrix[{2, 2}, -Structured Data-]""#,
      ),
      (
        "ToString[SymmetrizedArray[{{0,2},{-2,0}}]]",
        r#""SymmetrizedArray[{2, 2}, <1,Antisymmetric[{1, 2}]>]""#,
      ),
      (
        "ToString[SymmetrizedArray[{{0,2},{5,1}}]]",
        r#""SymmetrizedArray[{2, 2}, <3,1>]""#,
      ),
      (
        "ToString[Symmetrize[Array[a,{2,2,2}],Symmetric[{1,2}]]]",
        r#""SymmetrizedArray[{2, 2, 2}, <6,Symmetric[{1, 2}]>]""#,
      ),
      (
        "ToString[{SparseArray[{1,2}],1}]",
        r#""{SparseArray[<2>, {2}], 1}""#,
      ),
      (
        r#""a"<>ToString[SparseArray[{1,2}]]"#,
        r#""aSparseArray[<2>, {2}]""#,
      ),
      (
        "N[VandermondeMatrix[{1,2}]]",
        "VandermondeMatrix[StructuredArray`StructuredData[{2, 2}, {{2., 1.}, {2, 1}, {1, 1}, False}]]",
      ),
      (
        "N[PermutationMatrix[{2,1}]]",
        "PermutationMatrix[StructuredArray`StructuredData[{2, 2}, {Cycles[{{1, 2}}], MachinePrecision}]]",
      ),
      (
        "N[BlockDiagonalMatrix[{{{1}},{{2}}}]]",
        "BlockDiagonalMatrix[StructuredArray`StructuredData[{2, 2}, {{{{1.}}, {{2.}}}, {1, 2}, {1, 2}}]]",
      ),
      (
        "N[CauchyMatrix[{1,2}],20]",
        "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1.`20., 2.`20.}, {1.`20., 2.`20.}}]]",
      ),
      (
        "ConjugateTranspose[CauchyMatrix[{I,2},{1,3}]]",
        "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 3}, {-I, 2}}]]",
      ),
      (
        "Conjugate[CauchyMatrix[{I,2}]]",
        "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{-I, 2}, {-I, 2}}]]",
      ),
      (
        "ConjugateTranspose[SparseArray[{{1,I},{2,3}}]]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, {{1}, {2}, {1}, {2}}}, {1, 2, -I, 3}}]",
      ),
      (
        "MapAt[f,SparseArray[{{3,2},{2,1}}],{1,1}]",
        "{{f[3], 2}, {2, 1}}",
      ),
      (
        "MapAt[f,SparseArray[{{3,2},{2,1}}],{{1},{2}}]",
        "{f[SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}]], f[SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {2, 1}}]]}",
      ),
      ("MapAt[f,SparseArray[{3,2}],-1]", "{3, f[2]}"),
      (
        "MapAt[f,SymmetrizedArray[{{3,2},{2,1}}],{1,1}]",
        "{{f[3], 2}, {2, 1}}",
      ),
      ("Extract[SparseArray[{{3,2},{2,1}}],{1,2}]", "2"),
      (
        "Extract[SparseArray[{{3,2},{2,1}}],{{1,2},{2,1}}]",
        "{2, 2}",
      ),
      ("Extract[SparseArray[{{3,2},{2,1}}],{1,2},f]", "f[2]"),
      (
        "Sort[SparseArray[{3,2}],Greater]",
        "Sort[SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {3, 2}}], Greater]",
      ),
      ("Pick[{a,b},SparseArray[{1,0}],1]", "{a}"),
      ("Pick[SparseArray[{1,2,0}],{True,False,True}]", "{1, 0}"),
      (
        "AssociationThread[SparseArray[{1,2}],{a,b}]",
        "<|1 -> a, 2 -> b|>",
      ),
      (
        "AssociationThread[SparseArray[{1,2}]->{a,b}]",
        "<|1 -> a, 2 -> b|>",
      ),
      (
        "Rescale[SparseArray[{0,2,4}]]",
        "SparseArray[Automatic, {3}, 0, {1, {{0, 2}, {{2}, {3}}}, {1/2, 1}}]",
      ),
      (
        "Clip[SparseArray[{0,2,4}],{1,3}]",
        "SparseArray[Automatic, {3}, 1, {1, {{0, 2}, {{2}, {3}}}, {2, 3}}]",
      ),
      (
        "Map[f,SparseArray[{{3,0},{2,1}}],{2}]",
        "SparseArray[Automatic, {2, 2}, f[0], {1, {{0, 1, 3}, {{1}, {1}, {2}}}, {f[3], f[2], f[1]}}]",
      ),
      (
        "Map[f,SparseArray[{{3,0},{2,1}}],{1}]",
        "{f[SparseArray[Automatic, {2}, 0, {1, {{0, 1}, {{1}}}, {3}}]], f[SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {2, 1}}]]}",
      ),
      ("Differences[SparseArray[{0,2,4}]]", "{2, 2}"),
      ("Differences[SparseArray[{0,2,4}],2]", "{0}"),
      ("DeleteDuplicates[SparseArray[{0,2,2}]]", "{0, 2}"),
      ("Tally[SparseArray[{0,2,2}]]", "{{0, 1}, {2, 2}}"),
      (
        "D[SparseArray[{0,x,2}],x]",
        "SparseArray[Automatic, {3}, 0, {1, {{0, 2}, {{2}, {3}}}, {1, 0}}]",
      ),
      (
        "D[SparseArray[{0,x,2}],y]",
        "SparseArray[Automatic, {3}, 0, {1, {{0, 2}, {{2}, {3}}}, {0, 0}}]",
      ),
      (
        "D[CauchyMatrix[{x,2}],y]",
        "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 0, 0}, {}}, {}}]",
      ),
      (
        "D[SymmetrizedArray[{{x,2},{2,x}}],x]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {2, 2} -> 1}, Symmetric[{1, 2}]}]]",
      ),
      (
        "D[SymmetrizedArray[{{x,2},{2,x}}],{x,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, Symmetric[{1, 2}]}]]",
      ),
      (
        "Integrate[SparseArray[{0,x,2}],{x,0,1}]",
        "SparseArray[Automatic, {3}, 0, {1, {{0, 2}, {{2}, {3}}}, {1/2, 2}}]",
      ),
      (
        "MapThread[f,{SparseArray[{1,2}],SparseArray[{0,1}]}]",
        "{f[1, 0], f[2, 1]}",
      ),
      (
        "MapThread[f,{SparseArray[{{1,2},{3,4}}],{{a,b},{c,d}}},2]",
        "{{f[1, a], f[2, b]}, {f[3, c], f[4, d]}}",
      ),
      (
        "StandardDeviation[CauchyMatrix[{1,2}]]",
        "{1/(6*Sqrt[2]), 1/(12*Sqrt[2])}",
      ),
      (
        "Standardize[SparseArray[{1,2,3}]]",
        "SparseArray[Automatic, {3}, -2, {1, {{0, 3}, {{1}, {2}, {3}}}, {-1, 0, 1}}]",
      ),
      (
        "Standardize[CauchyMatrix[{1,2}]]",
        "{{1/Sqrt[2], 1/Sqrt[2]}, {-(1/Sqrt[2]), -(1/Sqrt[2])}}",
      ),
      ("Cross[SparseArray[{1,2,3}],{0,1,0}]", "{-3, 0, 1}"),
      ("BinCounts[SparseArray[{3,4}]]", "{0, 1, 1}"),
      (
        "MovingAverage[SparseArray[{3,4,5}],2]",
        "SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {7/2, 9/2}}]",
      ),
      (
        "FoldPairList[{#1,#2}&,0,SparseArray[{1,2}]]",
        "FoldPairList[{#1, #2} & , 0, SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {1, 2}}]]",
      ),
      ("FromDigits[SparseArray[{1,2}]]", "12"),
      (r#"StringJoin[SparseArray[{"a","b"}]]"#, r#""ab""#),
      ("ContainsAll[SparseArray[{1,2}],{1}]", "True"),
      ("SubsetQ[SparseArray[{1,2}],{1}]", "True"),
      ("IntersectingQ[SparseArray[{1,2}],{1}]", "True"),
    ]);
  }

  #[test]
  fn distances_digits_and_transpose() {
    same(&[
      ("ArcTanDegrees[{a}]", "{ArcTanDegrees[a]}"),
      ("ArcTanDegrees[{1,a}]", "{45, ArcTanDegrees[a]}"),
      ("ArcSinDegrees[{a}]", "{ArcSinDegrees[a]}"),
      ("SinDegrees[{a,30}]", "{SinDegrees[a], 1/2}"),
      ("ZTransform[{b,a},n,z]", "{(b*z)/(-1 + z), (a*z)/(-1 + z)}"),
      ("ZTransform[{b,2^n},n,z]", "{(b*z)/(-1 + z), z/(-2 + z)}"),
      (
        "InverseZTransform[{z/(z-1),z},z,n]",
        "{1, InverseZTransform[z, z, n]}",
      ),
      (
        "FourierTransform[{Exp[-t^2],1},t,w]",
        "{1/(Sqrt[2]*E^(w^2/4)), Sqrt[2*Pi]*DiracDelta[w]}",
      ),
      (
        "GeneratingFunction[{1,n},n,x]",
        "{(1 - x)^(-1), x/(-1 + x)^2}",
      ),
      ("GeneratingFunction[{1,n}]", "GeneratingFunction[{1, n}]"),
      (
        "MellinTransform[{Exp[-t],1},t,s]",
        "{Gamma[s], 2*Pi*DiracDelta[I*s]}",
      ),
      ("SumConvergence[{1/n,1/n^2},n]", "{False, True}"),
      (
        "PolynomialReduce[{x^2,x},{x-1},x]",
        "{{{1 + x}, 1}, {{1}, 1}}",
      ),
      ("PolynomialReduce[{x^2},{x-1}]", "{{{1 + x}, 1}}"),
      (
        "PolynomialQuotient[{x^2,x^3},x-1,x]",
        "PolynomialQuotient[{x^2, x^3}, -1 + x, x]",
      ),
      ("Apart[x,5]", "Apart[x, 5]"),
      (
        "Apart[{1/(x^2-1),a},1]",
        "{Apart[(-1 + x^2)^(-1), 1], Apart[a, 1]}",
      ),
      ("Apart[Length,5]", "Apart[Length, 5]"),
      (
        "ListInterpolation[{1,2,3,4},True]",
        "ListInterpolation[{1, 2, 3, 4}, True]",
      ),
      (
        "ListInterpolation[{1,2,3,4},3]",
        "ListInterpolation[{1, 2, 3, 4}, 3]",
      ),
      ("CauchyMatrix[{a,a}]", "CauchyMatrix[{a, a}]"),
      ("StringExtract[{b,b,c},2]", "StringExtract[{b, b, c}, 2]"),
      ("BooleanConvert[6,1]", "6"),
      (
        "SquaredEuclideanDistance[1,x]",
        "SquaredEuclideanDistance[1, x]",
      ),
      (
        "EuclideanDistance[{1,{2}},{3,4}]",
        "EuclideanDistance[{1, {2}}, {3, 4}]",
      ),
      ("StringTemplate[{}]", "{}"),
      ("PositionLargest[{{-1,1/2,3}}]", "{1}"),
      ("Transpose[<|b->3,a->2|>,6]", "<|b -> 3, a -> 2|>"),
      (
        "Transpose[<|a-><|x->1|>,b-><|x->2|>|>]",
        "<|x -> <|a -> 1, b -> 2|>|>",
      ),
      (r#"SymmetrizedArray[""]"#, r#""""#),
      ("SymmetrizedArray[5]", "5"),
      (
        "SymmetrizedArray[{{1,2},{3,4}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 1} -> 3, {2, 2} -> 4}, {}}]]",
      ),
      ("Binomial[-1,10^20]", "Binomial[-1, 100000000000000000000]"),
      ("Binomial[-2,10^20]", "Binomial[-2, 100000000000000000000]"),
      ("FactorInteger[0,a]", "{{0, 1}}"),
      ("Norm[{{1,2},{3}}]", "Norm[{{1, 2}, {3}}]"),
      ("Kurtosis[{{1},{1,7,6,7}}]", "Kurtosis[{{1}, {1, 7, 6, 7}}]"),
      ("Skewness[{{1},{1,7}}]", "Skewness[{{1}, {1, 7}}]"),
      ("Moment[{{1},{1,7}},2]", "Moment[{{1}, {1, 7}}, 2]"),
      (
        "Kurtosis[{a,b}]",
        "(2*((a + (-a - b)/2)^4 + ((-a - b)/2 + b)^4))/((a + (-a - b)/2)^2 + ((-a - b)/2 + b)^2)^2",
      ),
      ("CountRoots[x^2+1,{x,-2I,2I}]", "2"),
      ("CountRoots[5,{x,0,a}]", "CountRoots[5, {x, 0, a}]"),
      ("CountRoots[Sin[x],{x,0,10}]", "4"),
      ("DigitCount[-1.5]", "{1, 0, 0, 0, 1, 0, 0, 0, 0, 14}"),
      ("Residue[{1/x,2/x},{x,0}]", "Residue[{x^(-1), 2/x}, {x, 0}]"),
      (
        "Transpose[<|a-><|x->1,y->2|>,b-><|x->3,y->4|>|>]",
        "<|x -> <|a -> 1, b -> 3|>, y -> <|a -> 2, b -> 4|>|>",
      ),
      ("Transpose[<|a->1|>,{1}]", "<|a -> 1|>"),
      (
        "SquaredEuclideanDistance[1,a]",
        "SquaredEuclideanDistance[1, a]",
      ),
      (
        "SquaredEuclideanDistance[a,b]",
        "SquaredEuclideanDistance[a, b]",
      ),
      ("EuclideanDistance[1,a]", "EuclideanDistance[1, a]"),
      ("EuclideanDistance[a,b]", "EuclideanDistance[a, b]"),
      ("ManhattanDistance[1,a]", "ManhattanDistance[1, a]"),
      ("ChessboardDistance[1,a]", "ChessboardDistance[1, a]"),
      (
        r#"EuclideanDistance["a","b"]"#,
        r#"EuclideanDistance["a", "b"]"#,
      ),
      (
        r#"SquaredEuclideanDistance["a","b"]"#,
        r#"SquaredEuclideanDistance["a", "b"]"#,
      ),
      (
        r#"StringTemplate[{"a",5}]"#,
        r#"{TemplateObject[{"a"}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>], StringTemplate[5]}"#,
      ),
      (
        r#"StringTemplate[{{"a"}}]"#,
        r#"{{TemplateObject[{"a"}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]}}"#,
      ),
      ("PositionLargest[{{a}}]", "{1}"),
      ("SymmetrizedArray[x]", "x"),
      (
        "SymmetrizedArray[{1,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 1, {2} -> 2}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,0},{0,4}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{0,0},{0,0}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{a,b},{c,d}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> b, {2, 1} -> c, {2, 2} -> d}, {}}]]",
      ),
      ("SymmetrizedArray[<|a->1|>]", "<|a -> 1|>"),
      ("SymmetrizedArray[f[1]]", "f[1]"),
      (
        "Normal[SymmetrizedArray[{{1,0},{0,4}}]]",
        "{{1, 0}, {0, 4}}",
      ),
      (
        "SymmetrizedArray[{{1,2},{2,4}},{2,2},Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      ("DigitCount[1.5]", "{1, 0, 0, 0, 1, 0, 0, 0, 0, 14}"),
      ("DigitCount[1.25]", "{1, 1, 0, 0, 1, 0, 0, 0, 0, 13}"),
      ("DigitCount[12.5,10]", "{1, 1, 0, 0, 1, 0, 0, 0, 0, 13}"),
      ("DigitCount[12.5,10,5]", "1"),
      ("DigitCount[12.5,2]", "{3, 50}"),
      ("DigitCount[N[Pi,20]]", "{2, 2, 4, 2, 3, 1, 1, 2, 3, 0}"),
      ("DigitCount[0.]", "{0, 0, 0, 0, 0, 0, 0, 0, 0, 1}"),
      ("DigitCount[1.*^20]", "{1, 0, 0, 0, 0, 0, 0, 0, 0, 15}"),
      ("FunctionDomain[{x,1/x},x]", "x < 0 || x > 0"),
      ("FunctionDomain[{Sqrt[x],1/x},x]", "x > 0"),
      (
        "FunctionDomain[{Sqrt[x],Log[1-x]},x]",
        "Inequality[0, LessEqual, x, Less, 1]",
      ),
      ("FunctionDomain[{x,1/y},{x,y}]", "y != 0"),
      ("ListInterpolation[{1,2,3,4},{0,1}][0.5]", "2.5"),
      (
        "ListInterpolation[{1,2,3,4},{0,1},InterpolationOrder->1][0.5]",
        "2.5",
      ),
      (
        r#"ListInterpolation[{1,2,3,4},{{0,1}}]["Domain"]"#,
        "{{0, 1}}",
      ),
      (
        r#"ListInterpolation[{1,2,3,4},{0,1}]["Domain"]"#,
        "{{0, 1}}",
      ),
      (
        "ListInterpolation[{1,2,3,4},{0,1,2}]",
        "ListInterpolation[{1, 2, 3, 4}, {0, 1, 2}]",
      ),
      (
        "ListInterpolation[{1,2,3,4},x]",
        "ListInterpolation[{1, 2, 3, 4}, x]",
      ),
      (
        r#"StringTemplate["a `x` b"]"#,
        r#"TemplateObject[{"a ", TemplateSlot["x"], " b"}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate["a"]"#,
        r#"TemplateObject[{"a"}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]"#,
      ),
      (
        r#"StringTemplate[{"a `x`"}]"#,
        r#"{TemplateObject[{"a ", TemplateSlot["x"]}, CombinerFunction -> StringJoin, InsertionFunction -> TextString, MetaInformation -> <||>]}"#,
      ),
      ("PositionLargest[{a}]", "{1}"),
      (r#"PositionLargest[{"b"}]"#, "{1}"),
      ("PositionLargest[{a},1]", "{{1}}"),
      ("PositionSmallest[{I}]", "{1}"),
      ("PositionLargest[f[a]]", "{1}"),
      ("PositionLargest[{Null}]", "{1}"),
      (
        "SymmetrizedArray[{{0,1},{-1,0}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> 1}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{0,I},{-I,0}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> I}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,I},{-I,2}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> I, {2, 2} -> 2}, Hermitian[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{a,b},{b,c}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> b, {2, 2} -> c}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{a,b},{-b,c}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> b, {2, 1} -> -b, {2, 2} -> c}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{0,b},{-b,0}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> b}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2,3},{4,5,6}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 3}, {{{1, 1} -> 1, {1, 2} -> 2, {1, 3} -> 3, {2, 1} -> 4, {2, 2} -> 5, {2, 3} -> 6}, {}}]]",
      ),
      (
        "SymmetrizedArray[Array[Plus,{2,2,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2, 2}, {{{1, 1, 1} -> 3, {1, 1, 2} -> 4, {1, 2, 2} -> 5, {2, 2, 2} -> 6}, Symmetric[{1, 2, 3}]}]]",
      ),
      (
        "SymmetrizedArray[{0,0}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{}, {}}]]",
      ),
      (
        "SymmetrizedArray[{5}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{1}, {{{1} -> 5}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{5}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{1, 1}, {{{1, 1} -> 5}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{0}}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{1, 1}, {{}, {}}]]",
      ),
      (
        "SymmetrizedArray[{1,1}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2}, {{{1} -> 1, {2} -> 1}, {}}]]",
      ),
      (
        "SymmetrizedArray[LeviCivitaTensor[3,List]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{{1, 2, 3} -> 1}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{3,4}},{2,2},Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 5/2, {2, 2} -> 4}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{3,4}},{2,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 1} -> 3, {2, 2} -> 4}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{3,4}},{3,3}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 1} -> 3, {2, 2} -> 4}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2},{3,4}},{2,2},Antisymmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2} -> -1/2}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,1}->a,{1,2}->b}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{1, 2}, {{{1, 1} -> a, {1, 2} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,1}->a,{1,2}->b},{2,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,1}->a,{1,2}->b},{2,2},Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> a, {1, 2} -> b}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->b},{3,3},Antisymmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> b}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{2,1}->b},{3,3},Antisymmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> -b}, Antisymmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{2,1}->b},{3,3},Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> b}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{2,1}->b},{3,3},Hermitian[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> Conjugate[b]}, Hermitian[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{1,2}->b,{3,3},Symmetric[All]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> b}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->b,{2,1}->c},{3,3},Symmetric[All]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> (b + c)/2}, Symmetric[{1, 2}]}]]",
      ),
      (
        "SymmetrizedArray[{},{2,2}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, {}}]]",
      ),
      (
        "SymmetrizedArray[{},{2,2},Symmetric[{1,2}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, Symmetric[{1, 2}]}]]",
      ),
      (
        "Normal[SymmetrizedArray[{{1,2}->b},{3,3},Antisymmetric[{1,2}]]]",
        "{{0, b, 0}, {-b, 0, 0}, {0, 0, 0}}",
      ),
      (
        "Normal[SymmetrizedArray[{{1,2,3}->1},{3,3,3},Antisymmetric[{1,2,3}]]]",
        "{{{0, 0, 0}, {0, 0, 1}, {0, -1, 0}}, {{0, 0, -1}, {0, 0, 0}, {1, 0, 0}}, {{0, 1, 0}, {-1, 0, 0}, {0, 0, 0}}}",
      ),
      (
        "SymmetrizedArray[{{1,2,3}->1},{3,3,3},Antisymmetric[{1,2,3}]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{{1, 2, 3} -> 1}, Antisymmetric[{1, 2, 3}]}]]",
      ),
      (
        "Dimensions[SymmetrizedArray[{{1,2}->b},{3,3},Antisymmetric[{1,2}]]]",
        "{3, 3}",
      ),
      (
        "SymmetrizedArray[{{1,2}->b},{3,3},Antisymmetric[{1,2}]][[1]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3}, {{{2} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{{1,2}->b},{3,3},Antisymmetric[{1,2}]][[2,1]]",
        "-b",
      ),
      (
        "SymmetrizedArray[{{1,2}->b},{3,3},Antisymmetric[{1,2}]]+1",
        "{{1, 1 + b, 1}, {1 - b, 1, 1}, {1, 1, 1}}",
      ),
      (
        "SymmetrizedArray[{{1,2}->b},{3,3},Antisymmetric[{1,2}]].{1,2,3}",
        "{2*b, -b, 0}",
      ),
      (
        "SymmetrizedArrayRules[SymmetrizedArray[{{1,2}->b},{3,3},Antisymmetric[{1,2}]]]",
        "{{1, 2} -> b, {_, _} -> 0}",
      ),
      (
        "ArrayRules[SymmetrizedArray[{{1,2}->b},{3,3},Antisymmetric[{1,2}]]]",
        "{{1, 2} -> b, {2, 1} -> -b, {_, _} -> 0}",
      ),
      (
        "Transpose[SymmetrizedArray[{{1,2}->b},{3,3},Antisymmetric[{1,2}]]]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> -b}, Antisymmetric[{1, 2}]}]]",
      ),
      ("DigitCount[1.5,10,{1,5}]", "{1, 1}"),
      ("DigitCount[0.05]", "{0, 0, 0, 0, 1, 0, 0, 0, 0, 15}"),
      ("DigitCount[1.1,3]", "{2, 16, 16}"),
      (
        "RealDigits[1.1,3]",
        "{{1, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 1}, 1}",
      ),
      ("DigitCount[2.^100]", "{1, 5, 0, 0, 1, 3, 1, 1, 1, 3}"),
      ("DigitCount[5,10,11]", "DigitCount[5, 10, 11]"),
      ("DigitCount[1.5,10,5,3]", "1"),
      ("EuclideanDistance[1.5,x]", "EuclideanDistance[1.5, x]"),
      (
        r#"EuclideanDistance[Quantity[1,"Meters"],Quantity[3,"Meters"]]"#,
        r#"EuclideanDistance[Quantity[1, "Meters"], Quantity[3, "Meters"]]"#,
      ),
      (
        "EuclideanDistance[True,False]",
        "EuclideanDistance[True, False]",
      ),
      (
        "EuclideanDistance[{{1,2},{3}},{{1,2},{3}}]",
        "EuclideanDistance[{{1, 2}, {3}}, {{1, 2}, {3}}]",
      ),
      (
        "ManhattanDistance[{1,{2}},{3,4}]",
        "ManhattanDistance[{1, {2}}, {3, 4}]",
      ),
      (
        "SquaredEuclideanDistance[{1,2},{3,{4}}]",
        "SquaredEuclideanDistance[{1, 2}, {3, {4}}]",
      ),
      (
        "SquaredEuclideanDistance[Pi,x]",
        "SquaredEuclideanDistance[Pi, x]",
      ),
      (
        "ChessboardDistance[{1,{2}},{3,4}]",
        "ChessboardDistance[{1, {2}}, {3, 4}]",
      ),
      (
        "EuclideanDistance[<|a->1|>,2]",
        "EuclideanDistance[<|a -> 1|>, 2]",
      ),
      (
        "EuclideanDistance[f[1],f[2]]",
        "EuclideanDistance[f[1], f[2]]",
      ),
      (
        "EuclideanDistance[{1,{2}},{3,{4}}]",
        "EuclideanDistance[{1, {2}}, {3, {4}}]",
      ),
      (
        "EuclideanDistance[{{1,2},{3}},{4,5}]",
        "EuclideanDistance[{{1, 2}, {3}}, {4, 5}]",
      ),
      (
        "BrayCurtisDistance[{1,{2}},{3,4}]",
        "BrayCurtisDistance[{1, {2}}, {3, 4}]",
      ),
      (
        "CanberraDistance[{1,{2}},{3,4}]",
        "CanberraDistance[{1, {2}}, {3, 4}]",
      ),
      (
        "CanberraDistance[{{1,2}},{{3,4}}]",
        "CanberraDistance[{{1, 2}}, {{3, 4}}]",
      ),
      ("CanberraDistance[{0,1},{0,2}]", "1/3"),
      (
        "NormalizedSquaredEuclideanDistance[{1,{2}},{3,4}]",
        "NormalizedSquaredEuclideanDistance[{1, {2}}, {3, 4}]",
      ),
      (
        "NormalizedSquaredEuclideanDistance[{{1,2}},{{3,4}}]",
        "NormalizedSquaredEuclideanDistance[{{1, 2}}, {{3, 4}}]",
      ),
      (
        r#"EuclideanDistance["a",1]"#,
        r#"EuclideanDistance["a", 1]"#,
      ),
      ("EuclideanDistance[True,1]", "EuclideanDistance[True, 1]"),
      (
        r#"EuclideanDistance[Quantity[1,"Meters"],2]"#,
        r#"EuclideanDistance[Quantity[1, "Meters"], 2]"#,
      ),
      (
        "EuclideanDistance[<|a->1|>,<|a->2|>]",
        "EuclideanDistance[<|a -> 1|>, <|a -> 2|>]",
      ),
      (
        "DigitCount[{1.5,2}]",
        "{{1, 0, 0, 0, 1, 0, 0, 0, 0, 14}, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0}}",
      ),
      ("DigitCount[5,10,{1,x}]", "DigitCount[5, 10, {1, x}]"),
      ("DigitCount[5,10,-1]", "DigitCount[5, 10, -1]"),
      ("DigitCount[5,10,{1,10}]", "DigitCount[5, 10, {1, 10}]"),
      ("DigitCount[1.5,10,5,20]", "1"),
      ("DigitCount[-0.001,10]", "{1, 0, 0, 0, 0, 0, 0, 0, 0, 15}"),
      ("DigitCount[1.`5,2]", "{1, 16}"),
      (
        "RealDigits[0.1,5]",
        "{{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3}, -1}",
      ),
      ("PositionLargest[<|a->x|>]", "{1}"),
      ("PositionSmallest[{x},2]", "{{1}}"),
      ("PositionLargest[{x},0]", "{}"),
      ("PositionLargest[{Indeterminate}]", "{1}"),
      ("ListInterpolation[{1,2,3,4},{1,0}][1/2]", "5/2"),
      (
        "ListInterpolation[{1,2,3,4},{1,1}]",
        "ListInterpolation[{1, 2, 3, 4}, {1, 1}]",
      ),
      (
        "ListInterpolation[{1,2,3,4},{x,y}]",
        "ListInterpolation[{1, 2, 3, 4}, {x, y}]",
      ),
      (
        "ListInterpolation[{1,2,3,4},{{x,y}}]",
        "ListInterpolation[{1, 2, 3, 4}, {{x, y}}]",
      ),
      (
        "ListInterpolation[{1,2,3,4},{{0,1},{0,1}}]",
        "ListInterpolation[{1, 2, 3, 4}, {{0, 1}, {0, 1}}]",
      ),
      (
        "ListInterpolation[{1,2,3,4},{{0,1,2}}]",
        "ListInterpolation[{1, 2, 3, 4}, {{0, 1, 2}}]",
      ),
      (
        r#"ListInterpolation[{1,2,3,4},{0.,1}]["Grid"]"#,
        "{{0.}, {0.3333333333333333}, {0.6666666666666666}, {1.}}",
      ),
      (
        r#"ListInterpolation[{1.,2,3,4},{0,1}]["Domain"]"#,
        "{{0., 1.}}",
      ),
      ("ListInterpolation[{1,2,5,7,11},{0,2}][1/3]", "35/27"),
      (
        "ListInterpolation[{1,2,3,4},{{1}}]",
        "ListInterpolation[{1, 2, 3, 4}, {{1}}]",
      ),
      (
        "ListInterpolation[{1,2,3,4},{1}]",
        "ListInterpolation[{1, 2, 3, 4}, {1}]",
      ),
      (
        "ListInterpolation[{1},{0,1}]",
        "ListInterpolation[{1}, {0, 1}]",
      ),
      (
        "Transpose[<|a->{1,2},b->{3,4}|>,1]",
        "<|a -> {1, 2}, b -> {3, 4}|>",
      ),
      (
        "Transpose[<|a->{1,2},b->{3,4}|>,{1,2}]",
        "<|a -> {1, 2}, b -> {3, 4}|>",
      ),
      (
        "Transpose[<|a->{1,2},b->{3,4}|>,{1}]",
        "<|a -> {1, 2}, b -> {3, 4}|>",
      ),
      (
        "Transpose[<|a-><|x->1|>,b-><|x->2|>|>,{1,2}]",
        "<|a -> <|x -> 1|>, b -> <|x -> 2|>|>",
      ),
      (
        "Transpose[<|a-><|x->1|>,b-><|x->2|>|>,2]",
        "<|a -> <|x -> 1|>, b -> <|x -> 2|>|>",
      ),
      ("Transpose[<|a-><||>,b-><||>|>]", "<||>"),
      ("Transpose[<|a-><|x->{1,2}|>|>]", "<|x -> <|a -> {1, 2}|>|>"),
      (
        "FunctionDomain[{Sqrt[x],Sqrt[1-y]},{x,y}]",
        "x >= 0 && y <= 1",
      ),
      (
        "FunctionDomain[{1/x,{Log[x]}},x]",
        "FunctionDomain[{x^(-1), {Log[x]}}, x]",
      ),
      (
        "FunctionDomain[{1/x,1/(x-1)},x]",
        "x < 0 || Inequality[0, Less, x, Less, 1] || x > 1",
      ),
      (
        "FunctionDomain[{Tan[x],1/x},x]",
        "NotElement[1/2 + x/Pi, Integers] && (x < 0 || x > 0)",
      ),
      ("FunctionDomain[1/x+Sqrt[x],x]", "x > 0"),
      ("FunctionDomain[{Sqrt[x],Sqrt[-x-1]},x]", "False"),
      ("CountRoots[x^3-1,{x,-2-2I,2+2I}]", "3"),
      ("CountRoots[(x^2+1)^2,{x,-2I,2I}]", "4"),
      ("CountRoots[x^2-1,{x,-2I,2I}]", "0"),
      ("CountRoots[x^3-1,{x,-1-I,0}]", "1"),
      ("CountRoots[Sin[x]-1/2,{x,0,10}]", "4"),
      ("CountRoots[Exp[x]-2,{x,0,10}]", "1"),
      ("Norm[{1,{2}}]", "Norm[{1, {2}}]"),
      ("Norm[{{1,2},3}]", "Norm[{{1, 2}, 3}]"),
      ("Norm[{{1,2},{3}},1]", "Norm[{{1, 2}, {3}}, 1]"),
      (
        "SymmetrizedArray[{1,2}->b,{3,3}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3}, {{{1, 2} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{1,2}->b]",
        "SymmetrizedArray[StructuredArray`StructuredData[{1, 2}, {{{1, 2} -> b}, {}}]]",
      ),
      (
        "SymmetrizedArray[{},3]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, {{}, {}}]]",
      ),
      (
        "SymmetrizedArray[{},{3}]",
        "SymmetrizedArray[StructuredArray`StructuredData[{3}, {{}, {}}]]",
      ),
      ("Normal[SymmetrizedArray[{},{2,2}]]", "{{0, 0}, {0, 0}}"),
      (
        "Normal[SymmetrizedArray[{1,2}->b,{2,2},Antisymmetric[{1,2}]]]",
        "{{0, b}, {-b, 0}}",
      ),
      (
        "ListInterpolation[{1,2,3,5},{{0,1}},InterpolationOrder->1][1/2]",
        "5/2",
      ),
      (
        "ListInterpolation[{1,2},{{0,1}},InterpolationOrder->1][1/2]",
        "3/2",
      ),
      ("PositionLargest[{{1,2.}}]", "{1}"),
      ("PositionLargest[{{1,x}}]", "{1}"),
      ("PositionLargest[{{}}]", "{1}"),
      ("PositionLargest[{{1/2}}]", "{1}"),
      ("PositionLargest[{I}]", "{1}"),
      (
        "DigitCount[{5,6},10,{1,x}]",
        "DigitCount[{5, 6}, 10, {1, x}]",
      ),
      ("DigitCount[x,10,{1,x}]", "DigitCount[x, 10, {1, x}]"),
      ("DigitCount[5,b,{1,x}]", "DigitCount[5, b, {1, x}]"),
    ]);
  }

  #[test]
  fn function_domains() {
    same(&[
      ("FunctionDomain[Log[1-x],x]", "x < 1"),
      ("FunctionDomain[Log[2-3x],x]", "x < 2/3"),
      ("FunctionDomain[Sqrt[-x-1],x]", "x <= -1"),
      (
        "FunctionDomain[Log[1-x]+Sqrt[x],x]",
        "Inequality[0, LessEqual, x, Less, 1]",
      ),
      (
        "FunctionDomain[Tan[x],x]",
        "NotElement[1/2 + x/Pi, Integers]",
      ),
      (
        "FunctionDomain[Sec[x],x]",
        "NotElement[1/2 + x/Pi, Integers]",
      ),
      ("FunctionDomain[Cot[x],x]", "NotElement[x/Pi, Integers]"),
      (
        "FunctionDomain[Csc[2x],x]",
        "NotElement[(2*x)/Pi, Integers]",
      ),
      (
        "FunctionDomain[Tan[x+1],x]",
        "NotElement[1/2 + (1 + x)/Pi, Integers]",
      ),
      (
        "FunctionDomain[Tan[x]+Cot[x],x]",
        "NotElement[x/Pi, Integers] && NotElement[1/2 + x/Pi, Integers]",
      ),
      (
        "FunctionDomain[Tan[x]+Sqrt[x],x]",
        "NotElement[1/2 + x/Pi, Integers] && x >= 0",
      ),
      ("FunctionDomain[1/Sin[x],x]", "NotElement[x/Pi, Integers]"),
      (
        "FunctionDomain[1/Cos[x],x]",
        "NotElement[1/2 + x/Pi, Integers]",
      ),
      (
        "FunctionDomain[Tan[x^2],x]",
        "NotElement[1/2 + x^2/Pi, Integers]",
      ),
      ("FunctionDomain[x^(1/3),x]", "x >= 0"),
      ("FunctionDomain[x^(-1/3),x]", "x > 0"),
      ("FunctionDomain[x^(3/2),x]", "x >= 0"),
      ("FunctionDomain[x^(-3/2),x]", "x > 0"),
      ("FunctionDomain[Surd[x,4],x]", "x >= 0"),
      (
        "FunctionDomain[x^x,x]",
        "(Element[x, Integers] && x <= -1) || x > 0",
      ),
      (
        "FunctionDomain[x^a,x]",
        "(Element[a, Integers] && x != 0) || (Element[a, Integers] && a >= 1) || (x >= 0 && a > 0) || x > 0",
      ),
      ("FunctionDomain[x^Pi,x]", "x >= 0"),
      ("FunctionDomain[(-2)^x,x]", "Element[x, Integers]"),
      (
        "FunctionDomain[a^x,x]",
        "(Element[x, Integers] && a != 0) || (Element[x, Integers] && x >= 1) || (a >= 0 && x > 0) || a > 0",
      ),
      (
        "FunctionDomain[Log[x,2],x]",
        "Inequality[0, Less, x, Less, 1] || x > 1",
      ),
      (
        "FunctionDomain[Log[x,x+1],x]",
        "Inequality[0, Less, x, Less, 1] || x > 1",
      ),
      ("FunctionDomain[Log[Log[x]],x]", "x > 1"),
      (
        "FunctionDomain[1/Log[x],x]",
        "Inequality[0, Less, x, Less, 1] || x > 1",
      ),
      ("FunctionDomain[Sqrt[Log[x]],x]", "x >= 1"),
      ("FunctionDomain[Log[x^2],x]", "x < 0 || x > 0"),
      ("FunctionDomain[Log[x^2-1],x]", "x < -1 || x > 1"),
      ("FunctionDomain[Sqrt[x^2-1],x]", "x <= -1 || x >= 1"),
      (
        "FunctionDomain[Sqrt[1-x^2],x]",
        "Inequality[-1, LessEqual, x, LessEqual, 1]",
      ),
      ("FunctionDomain[Sqrt[x^2+1],x]", "True"),
      ("FunctionDomain[1/(x^2+1),x]", "True"),
      ("FunctionDomain[1/Sqrt[x],x]", "x > 0"),
      ("FunctionDomain[1/Sqrt[1-x],x]", "x < 1"),
      (
        "FunctionDomain[x/(x^2-2),x]",
        "x < -Sqrt[2] || Inequality[-Sqrt[2], Less, x, Less, Sqrt[2]] || x > Sqrt[2]",
      ),
      ("FunctionDomain[ArcSec[x],x]", "x <= -1 || x >= 1"),
      ("FunctionDomain[ArcCsc[x],x]", "x <= -1 || x >= 1"),
      ("FunctionDomain[ArcCosh[x],x]", "x >= 1"),
      (
        "FunctionDomain[ArcTanh[x],x]",
        "Inequality[-1, Less, x, Less, 1]",
      ),
      ("FunctionDomain[ArcCoth[x],x]", "x < -1 || x > 1"),
      (
        "FunctionDomain[ArcSech[x],x]",
        "Inequality[0, Less, x, LessEqual, 1]",
      ),
      ("FunctionDomain[ArcCsch[x],x]", "x < 0 || x > 0"),
      ("FunctionDomain[Coth[x],x]", "x < 0 || x > 0"),
      ("FunctionDomain[Csch[x],x]", "x < 0 || x > 0"),
      (
        "FunctionDomain[Gamma[x],x]",
        "x > 0 || NotElement[x, Integers]",
      ),
      ("FunctionDomain[x!,x]", "x >= 0 || NotElement[x, Integers]"),
      ("FunctionDomain[LogGamma[x],x]", "x > 0"),
      (
        "FunctionDomain[PolyGamma[x],x]",
        "x >= 1 || NotElement[x, Integers]",
      ),
      ("FunctionDomain[Zeta[x],x]", "x < 1 || x > 1"),
      ("FunctionDomain[BesselJ[1/2,x],x]", "x > 0"),
      ("FunctionDomain[BesselY[0,x],x]", "x > 0"),
      ("FunctionDomain[BesselK[0,x],x]", "x > 0"),
      ("FunctionDomain[ExpIntegralEi[x],x]", "x < 0 || x > 0"),
      (
        "FunctionDomain[LogIntegral[x],x]",
        "Inequality[0, LessEqual, x, Less, 1] || x > 1",
      ),
      ("FunctionDomain[CosIntegral[x],x]", "x > 0"),
      ("FunctionDomain[PolyLog[2,x],x]", "x <= 1"),
      ("FunctionDomain[EllipticK[x],x]", "x < 1"),
      ("FunctionDomain[EllipticE[x],x]", "x <= 1"),
      ("FunctionDomain[ProductLog[x],x]", "x >= -E^(-1)"),
      (
        "FunctionDomain[InverseErf[x],x]",
        "Inequality[-1, Less, x, Less, 1]",
      ),
      ("FunctionDomain[f[x],x]", "FunctionDomain[f[x], x]"),
      ("FunctionDomain[Sqrt[x+a],x]", "a + x >= 0"),
      ("FunctionDomain[1/(x-a),x]", "a - x != 0"),
      ("FunctionDomain[I x,x]", "False"),
      ("FunctionDomain[Sqrt[-1]+x,x]", "False"),
      ("FunctionDomain[1/x,x,Complexes]", "x != 0"),
      ("FunctionDomain[Sqrt[x],x,Complexes]", "True"),
      ("FunctionDomain[Log[x],x,Complexes]", "x != 0"),
      (
        "FunctionDomain[Tan[x],x,Complexes]",
        "NotElement[1/2 + x/Pi, Integers]",
      ),
      (
        "FunctionDomain[Gamma[x],x,Complexes]",
        "Re[x] > 0 || NotElement[x, Integers]",
      ),
      (
        "FunctionDomain[Sqrt[x]/(x-1),x]",
        "Inequality[0, LessEqual, x, Less, 1] || x > 1",
      ),
      ("FunctionDomain[Sqrt[Exp[x]-1],x]", "x >= 0"),
      ("FunctionDomain[1/(Exp[x]-1),x]", "x != 0"),
      ("FunctionDomain[Sqrt[x-Sqrt[x]],x]", "x == 0 || x >= 1"),
      ("FunctionDomain[Sqrt[(x-1)/(x+2)],x]", "x < -2 || x >= 1"),
      (
        "FunctionDomain[Log[(1-x)/(1+x)],x]",
        "Inequality[-1, Less, x, Less, 1]",
      ),
      (
        "FunctionDomain[Sqrt[x^3-x],x]",
        "Inequality[-1, LessEqual, x, LessEqual, 0] || x >= 1",
      ),
      (
        "FunctionDomain[Sqrt[x^2-3x+2]/(x^2-5x+6),x]",
        "x <= 1 || Inequality[2, Less, x, Less, 3] || x > 3",
      ),
      ("FunctionDomain[Sqrt[x[1]],x[1]]", "x[1] >= 0"),
      (
        "FunctionDomain[Tan[Pi x],x]",
        "NotElement[1/2 + x, Integers]",
      ),
      (
        "FunctionDomain[Csc[x/2],x]",
        "NotElement[x/(2*Pi), Integers]",
      ),
      (
        "FunctionDomain[Csc[x/3+1],x]",
        "NotElement[(1 + x/3)/Pi, Integers]",
      ),
      (
        "FunctionDomain[Gamma[2x],x]",
        "x > 0 || NotElement[2*x, Integers]",
      ),
      (
        "FunctionDomain[Gamma[x+1/2],x]",
        "x > -1/2 || NotElement[1/2 + x, Integers]",
      ),
      (
        "FunctionDomain[1/Gamma[x],x]",
        "x > 0 || NotElement[x, Integers]",
      ),
      (
        "FunctionDomain[HarmonicNumber[x],x]",
        "x >= 0 || NotElement[x, Integers]",
      ),
      ("FunctionDomain[x^0.5,x]", "x >= 0"),
      (
        "FunctionDomain[InverseHaversine[x],x]",
        "Inequality[0, LessEqual, x, LessEqual, 1]",
      ),
      (
        "FunctionDomain[Derivative[1][f][x],x]",
        "FunctionDomain[Derivative[1][f][x], x]",
      ),
      (
        "FunctionDomain[LegendreQ[1,x],x]",
        "Inequality[-1, Less, x, Less, 1]",
      ),
      (
        "FunctionDomain[x^y,{x,y}]",
        "(Element[y, Integers] && x != 0) || (Element[y, Integers] && y >= 1) || (x >= 0 && y > 0) || x > 0",
      ),
      (
        "FunctionDomain[Tan[x y],{x,y}]",
        "NotElement[1/2 + (x*y)/Pi, Integers]",
      ),
      (
        "FunctionDomain[Tan[x]+Sqrt[y],{x,y}]",
        "NotElement[1/2 + x/Pi, Integers] && y >= 0",
      ),
      (
        "FunctionDomain[Log[x y],{x,y}]",
        "x != 0 && y != 0 && x*y > 0",
      ),
      ("FunctionDomain[ArcCosh[x+y],{x,y}]", "x + y >= 1"),
      (
        "FunctionDomain[Gamma[x+y],{x,y}]",
        "x + y > 0 || NotElement[x + y, Integers]",
      ),
      ("FunctionDomain[x+y,{}]", "True"),
      ("FunctionDomain[1/x,{x}]", "x < 0 || x > 0"),
      ("FunctionDomain[a/x+Log[x],x]", "x > 0"),
      ("FunctionDomain[Log[a x],x]", "a != 0 && x != 0 && a*x > 0"),
      (
        "FunctionDomain[Log[x+a]/(x-b),x]",
        "a + x > 0 && b - x != 0",
      ),
      (
        "FunctionDomain[Csc[x]+Sec[x],x]",
        "NotElement[x/Pi, Integers] && NotElement[1/2 + x/Pi, Integers]",
      ),
      ("FunctionDomain[1/Sin[x]^2,x]", "NotElement[x/Pi, Integers]"),
      (
        "FunctionDomain[1/(Sin[x]Cos[x]),x]",
        "NotElement[x/Pi, Integers] && NotElement[1/2 + x/Pi, Integers]",
      ),
      ("FunctionDomain[1/Tan[x],x]", "NotElement[x/Pi, Integers]"),
      (
        "FunctionDomain[1/Sin[x]+1/x,x]",
        "NotElement[x/Pi, Integers] && (x < 0 || x > 0)",
      ),
      (
        "FunctionDomain[Gamma[x]/x,x]",
        "x > 0 || (NotElement[x, Integers] && (x < 0 || x > 0))",
      ),
      (
        "FunctionDomain[Gamma[x]+Tan[x],x]",
        "(NotElement[1/2 + x/Pi, Integers] && x > 0) || (NotElement[x, Integers] && NotElement[1/2 + x/Pi, Integers])",
      ),
      (
        "FunctionDomain[Gamma[x]Gamma[1-x],x]",
        "Inequality[0, Less, x, Less, 1] || NotElement[x, Integers]",
      ),
      (
        "FunctionDomain[PolyGamma[1,x],x]",
        "x > 0 || NotElement[x, Integers]",
      ),
      ("FunctionDomain[Zeta[x-1],x]", "x < 2 || x > 2"),
      ("FunctionDomain[Sqrt[x]+I,x]", "False"),
      ("FunctionDomain[E^(I x),x]", "False"),
      ("FunctionDomain[Sqrt[-2],x]", "False"),
      ("FunctionDomain[Log[-1]x,x]", "False"),
      ("FunctionDomain[Infinity,x]", "False"),
      (
        "FunctionDomain[ArcTan[x],x,Complexes]",
        "(-I + x)*(I + x) != 0",
      ),
      ("FunctionDomain[ArcSin[x],x,Complexes]", "True"),
      (
        "FunctionDomain[ArcTanh[x],x,Complexes]",
        "(-1 + x)*(1 + x) != 0",
      ),
      ("FunctionDomain[ArcSec[x],x,Complexes]", "x != 0"),
      (
        "FunctionDomain[Sec[x],x,Complexes]",
        "NotElement[1/2 + x/Pi, Integers]",
      ),
      (
        "FunctionDomain[Tanh[x],x,Complexes]",
        "NotElement[1/2 - (I*x)/Pi, Integers]",
      ),
      (
        "FunctionDomain[Coth[x],x,Complexes]",
        "NotElement[((-I)*x)/Pi, Integers]",
      ),
      ("FunctionDomain[x/(x^2-1),x,Complexes]", "-1 + x^2 != 0"),
      (
        "FunctionDomain[Sqrt[x]/Log[x],x,Complexes]",
        "x != 0 && Log[x] != 0",
      ),
      ("FunctionDomain[1/Sqrt[x],x,Complexes]", "x != 0"),
      ("FunctionDomain[Zeta[x],x,Complexes]", "-1 + x != 0"),
      ("FunctionDomain[1/(x-y),{x,y},Complexes]", "x - y != 0"),
      (
        "FunctionDomain[1/Sin[x],x,Complexes]",
        "NotElement[x/Pi, Integers]",
      ),
      (
        "FunctionDomain[f[x],x,Complexes]",
        "FunctionDomain[f[x], x, Complexes]",
      ),
      (
        "FunctionDomain[Sqrt[x]==1,x]",
        "FunctionDomain[Sqrt[x] == 1, x]",
      ),
      ("FunctionDomain[Log[x]/x,x]", "x > 0"),
      (
        "FunctionDomain[Sqrt[4-x^2]/Log[x],x]",
        "Inequality[0, Less, x, Less, 1] || Inequality[1, Less, x, LessEqual, 2]",
      ),
      ("FunctionDomain[(x^2-4)^(1/4),x]", "x <= -2 || x >= 2"),
      ("FunctionDomain[Sqrt[x^2-2x],x]", "x <= 0 || x >= 2"),
      ("FunctionDomain[ArcSin[1/x],x]", "x <= -1 || x >= 1"),
      ("FunctionDomain[Log[Abs[x]],x]", "x < 0 || x > 0"),
      (
        "FunctionDomain[1/(Abs[x]-1),x]",
        "x < -1 || Inequality[-1, Less, x, Less, 1] || x > 1",
      ),
      ("FunctionDomain[Sqrt[Abs[x]-2],x]", "x <= -2 || x >= 2"),
      ("FunctionDomain[1/(x^2+x+1),x]", "True"),
      (
        "FunctionDomain[1/(x^5-x-1),x]",
        "x < Root[-1 - #1 + #1^5 & , 1, 0] || x > Root[-1 - #1 + #1^5 & , 1, 0]",
      ),
      ("FunctionDomain[Sqrt[x^3-2],x]", "x >= 2^(1/3)"),
      ("FunctionDomain[1/(x^3-2),x]", "x < 2^(1/3) || x > 2^(1/3)"),
      ("FunctionDomain[ArcCsch[x-2],x]", "x < 2 || x > 2"),
      (
        "FunctionDomain[Sqrt[Cosh[x]-2],x]",
        "x <= -ArcCosh[2] || x >= ArcCosh[2]",
      ),
      (
        "FunctionDomain[ArcSin[2x - y+1], {x, y}]",
        "Inequality[-2, LessEqual, 2*x - y, LessEqual, 0]",
      ),
      (
        "FunctionDomain[ArcTanh[x + y-1], {x, y}]",
        "Inequality[0, Less, x + y, Less, 2]",
      ),
    ]);
  }

  #[test]
  fn reduce_on_the_real_line() {
    same(&[
      (
        "Reduce[Log[x]!=0&&x>0,x,Reals]",
        "Inequality[0, Less, x, Less, 1] || x > 1",
      ),
      (
        "Reduce[Log[x]!=0,x,Reals]",
        "Inequality[0, Less, x, Less, 1] || x > 1",
      ),
      (
        "Reduce[Log[x]<2,x,Reals]",
        "Inequality[0, Less, x, Less, E^2]",
      ),
      ("Reduce[Log[x]<2,x]", "Inequality[0, Less, x, Less, E^2]"),
      (
        "Reduce[Log[x^2-1]<=0,x,Reals]",
        "Inequality[-Sqrt[2], LessEqual, x, Less, -1] || Inequality[1, Less, x, LessEqual, Sqrt[2]]",
      ),
      (
        "Reduce[Sqrt[x]<2,x,Reals]",
        "Inequality[0, LessEqual, x, Less, 4]",
      ),
      (
        "Reduce[Sqrt[x]<2,x]",
        "Inequality[0, LessEqual, x, Less, 4]",
      ),
      ("Reduce[Sqrt[x]>-1,x,Reals]", "x >= 0"),
      (
        "Reduce[Sqrt[x]!=2,x,Reals]",
        "Inequality[0, LessEqual, x, Less, 4] || x > 4",
      ),
      ("Reduce[Sqrt[x]<x,x,Reals]", "x > 1"),
      ("Reduce[Sqrt[x]<=x,x,Reals]", "x == 0 || x >= 1"),
      ("Reduce[x-Sqrt[x]>=0,x,Reals]", "x == 0 || x >= 1"),
      ("Reduce[x>=0&&x-Sqrt[x]>=0,x,Reals]", "x == 0 || x >= 1"),
      (
        "Reduce[Sqrt[x+1]>x,x,Reals]",
        "Inequality[-1, LessEqual, x, Less, (1 + Sqrt[5])/2]",
      ),
      (
        "Reduce[Sqrt[1-x^2]>x,x,Reals]",
        "Inequality[-1, LessEqual, x, Less, 1/Sqrt[2]]",
      ),
      ("Reduce[E^x>1,x,Reals]", "x > 0"),
      ("Reduce[E^x-1>=0,x,Reals]", "x >= 0"),
      ("Reduce[E^x-1!=0,x,Reals]", "x != 0"),
      ("Reduce[E^x<3,x,Reals]", "x < Log[3]"),
      ("Reduce[E^x>-1,x,Reals]", "True"),
      ("Reduce[E^x<-1,x,Reals]", "False"),
      ("Reduce[E^(-x)<1/2,x,Reals]", "x > Log[2]"),
      ("Reduce[E^(2x)-3E^x+2>0,x,Reals]", "x < 0 || x > Log[2]"),
      ("Reduce[2^x>8,x,Reals]", "x > 3"),
      ("Reduce[(1/2)^x>8,x,Reals]", "x < -3"),
      (
        "Reduce[E^x>2&&x<3,x,Reals]",
        "Inequality[Log[2], Less, x, Less, 3]",
      ),
      (
        "Reduce[x^2-2!=0,x,Reals]",
        "x < -Sqrt[2] || Inequality[-Sqrt[2], Less, x, Less, Sqrt[2]] || x > Sqrt[2]",
      ),
      ("Reduce[x!=1,x]", "-1 + x != 0"),
      (
        "Reduce[x^2!=1,x,Reals]",
        "x < -1 || Inequality[-1, Less, x, Less, 1] || x > 1",
      ),
      ("Reduce[Sin[x]>2,x,Reals]", "False"),
      (
        "Reduce[ArcSin[x]>0,x,Reals]",
        "Inequality[0, Less, x, LessEqual, 1]",
      ),
      (
        "Reduce[x^(1/3)<2,x,Reals]",
        "Inequality[0, LessEqual, x, Less, 8]",
      ),
      (
        "Reduce[1/Sqrt[x]>2,x,Reals]",
        "Inequality[0, Less, x, Less, 1/4]",
      ),
      (
        "Reduce[1/Log[x]>1,x,Reals]",
        "Inequality[1, Less, x, Less, E]",
      ),
      ("Reduce[Sinh[x]>1,x,Reals]", "x > ArcSinh[1]"),
      (
        "Reduce[Cosh[x]>2,x,Reals]",
        "x < -ArcCosh[2] || x > ArcCosh[2]",
      ),
      ("Reduce[Tanh[x]>1/2,x,Reals]", "x > ArcTanh[1/2]"),
      ("Reduce[f[x]>0,x,Reals]", "Reduce[f[x] > 0, x, Reals]"),
      (
        "Reduce[f[x]>0&&x>0,x,Reals]",
        "Reduce[f[x] > 0 && x > 0, x, Reals]",
      ),
      (
        "Reduce[Floor[x]>2,x,Reals]",
        "Reduce[Floor[x] > 2, x, Reals]",
      ),
      (
        "Reduce[Sin[x]>0&&0<x<10,x,Reals]",
        "Inequality[0, Less, x, Less, Pi] || Inequality[2*Pi, Less, x, Less, 3*Pi]",
      ),
      (
        "Reduce[Sin[x]>0&&0<x<10,x]",
        "Inequality[0, Less, x, Less, Pi] || Inequality[2*Pi, Less, x, Less, 3*Pi]",
      ),
      (
        "Reduce[Sin[x]!=0&&0<=x<=10,x]",
        "Inequality[0, Less, x, Less, Pi] || Inequality[Pi, Less, x, Less, 2*Pi] || Inequality[2*Pi, Less, x, Less, 3*Pi] || Inequality[3*Pi, Less, x, LessEqual, 10]",
      ),
      (
        "Reduce[Not[Log[x]>0],x,Reals]",
        "Inequality[0, Less, x, LessEqual, 1]",
      ),
      ("Reduce[1/x>0||x>-1,x,Reals]", "x > -1"),
      (
        "Reduce[Not[Sqrt[x]>1]||x<-3,x,Reals]",
        "x < -3 || Inequality[0, LessEqual, x, LessEqual, 1]",
      ),
      ("Reduce[x!=1&&x!=2,x]", "(-2 + x)*(-1 + x) != 0"),
      (
        "Reduce[1/x!=1,x,Reals]",
        "x < 0 || Inequality[0, Less, x, Less, 1] || x > 1",
      ),
      (
        "Reduce[Sqrt[x]!=x,x,Reals]",
        "Inequality[0, Less, x, Less, 1] || x > 1",
      ),
      ("Reduce[x^2!=1,x]", "-1 + x^2 != 0"),
      ("Reduce[x^3!=1,x,Reals]", "x < 1 || x > 1"),
      ("Reduce[2^x!=8,x,Reals]", "-3 + x != 0"),
      ("Reduce[E^x!=-1,x,Reals]", "True"),
      ("Reduce[Sqrt[x]>=0,x,Reals]", "x >= 0"),
      (
        "Reduce[Sqrt[x-1]+Sqrt[3-x]>1,x,Reals]",
        "Inequality[1, LessEqual, x, LessEqual, 3]",
      ),
      ("Reduce[Sqrt[x^2-4]>=x-3,x,Reals]", "x <= -2 || x >= 2"),
      ("Reduce[Log[x]+Log[x-1]>0,x,Reals]", "x > (1 + Sqrt[5])/2"),
      (
        "Reduce[Log[x]^2>1,x,Reals]",
        "Inequality[0, Less, x, Less, E^(-1)] || x > E",
      ),
      (
        "Reduce[Log[x]^2-3Log[x]+2<0,x,Reals]",
        "Inequality[E, Less, x, Less, E^2]",
      ),
      (
        "Reduce[Log[x]<Log[3],x,Reals]",
        "Inequality[0, Less, x, Less, 3]",
      ),
      (
        "Reduce[Log[x+1]>Log[2x-1],x,Reals]",
        "Inequality[1/2, Less, x, Less, 2]",
      ),
      ("Reduce[E^x>x,x,Reals]", "True"),
      ("Reduce[4^x-2^x>2,x,Reals]", "x > 1"),
      (
        "Reduce[E^(1/x)>2,x,Reals]",
        "Inequality[0, Less, x, Less, Log[2]^(-1)]",
      ),
      ("Reduce[(x-1)^(1/2)/(x-3)>0,x,Reals]", "x > 3"),
      (
        "Reduce[ArcCos[x]>1,x,Reals]",
        "Inequality[-1, LessEqual, x, Less, Cos[1]]",
      ),
      (
        "Reduce[ArcTanh[x]>1,x,Reals]",
        "Inequality[Tanh[1], Less, x, Less, 1]",
      ),
      ("Reduce[Tanh[x]<2,x,Reals]", "True"),
      ("Reduce[Abs[x]+Sqrt[x]>2,x,Reals]", "x > 1"),
      (
        "Reduce[Cos[x]>1/2&&0<x<2Pi,x,Reals]",
        "Inequality[0, Less, x, Less, Pi/3] || Inequality[(5*Pi)/3, Less, x, Less, 2*Pi]",
      ),
      (
        "Reduce[Cos[x]>1/2&&-Pi<=x<=Pi,x]",
        "Inequality[-1/3*Pi, Less, x, Less, Pi/3]",
      ),
      (
        "Reduce[Tan[x]>1&&0<x<Pi,x,Reals]",
        "Inequality[Pi/4, Less, x, Less, Pi/2]",
      ),
      (
        "Reduce[Sin[2x]>0&&0<x<Pi,x]",
        "Inequality[0, Less, x, Less, Pi/2]",
      ),
      (
        "Reduce[Sqrt[x]<1.5,x,Reals]",
        "Inequality[0, LessEqual, x, Less, 2.25]",
      ),
      (
        "Reduce[Log[x]>=0,x,Integers]",
        "Element[x, Integers] && x >= 1",
      ),
      (
        "Reduce[Sqrt[x]<3,x,Integers]",
        "x == 0 || x == 1 || x == 2 || x == 3 || x == 4 || x == 5 || x == 6 || x == 7 || x == 8",
      ),
      (
        "Reduce[Log[10,x]<2,x,Reals]",
        "Inequality[0, Less, x, Less, 100]",
      ),
      (
        "Reduce[x Sin[x]>0&&0<x<7,x]",
        "Inequality[0, Less, x, Less, Pi] || Inequality[2*Pi, Less, x, Less, 7]",
      ),
      ("Reduce[Sqrt[x]!=0,x,Reals]", "x > 0"),
      ("Reduce[E^x!=2,x,Reals]", "x - Log[2] != 0"),
      ("Reduce[2^x!=1,x,Reals]", "x != 0"),
      ("Reduce[x^3!=8,x,Reals]", "x < 2 || x > 2"),
      ("Reduce[E^(2x)!=1,x,Reals]", "x != 0"),
      ("Reduce[Sinh[x]!=0,x,Reals]", "x != 0"),
      ("Reduce[x E^x!=0,x,Reals]", "x != 0"),
      ("Reduce[E^x+x!=1,x,Reals]", "x != 0"),
      ("Reduce[Sinh[x]!=1,x,Reals]", "x - ArcSinh[1] != 0"),
      ("Reduce[ArcTan[x]!=1,x,Reals]", "x - Tan[1] != 0"),
      ("Reduce[Abs[x]+x!=3,x,Reals]", "x < 3/2 || x > 3/2"),
    ]);
  }

  #[test]
  fn solve_logarithms_and_products() {
    same(&[
      ("Solve[Log[x]^2==1,x]", "{{x -> E^(-1)}, {x -> E}}"),
      ("Solve[Log[x]^2==1,x,Reals]", "{{x -> E^(-1)}, {x -> E}}"),
      ("Solve[Log[x]^2-3Log[x]+2==0,x]", "{{x -> E}, {x -> E^2}}"),
      (
        "Solve[Log[x]^2==2,x]",
        "{{x -> E^(-Sqrt[2])}, {x -> E^Sqrt[2]}}",
      ),
      ("Solve[Log[x]^2==-1,x]", "{{x -> E^(-I)}, {x -> E^I}}"),
      ("Solve[Log[x]^2==-1,x,Reals]", "{}"),
      ("Solve[Log[x]^2==4Log[x]-4,x]", "{{x -> E^2}}"),
      ("Solve[Log[2,x]^2==9,x]", "{{x -> 1/8}, {x -> 8}}"),
      (
        "Solve[Log[x]+1/Log[x]==5/2,x]",
        "{{x -> Sqrt[E]}, {x -> E^2}}",
      ),
      ("Solve[ArcTan[x]^2==1,x]", "{{x -> -Tan[1]}, {x -> Tan[1]}}"),
      ("Solve[ArcSin[x]^2==1,x]", "{{x -> -Sin[1]}, {x -> Sin[1]}}"),
      ("Solve[ArcSin[x]^2==9,x]", "{}"),
      (
        "Solve[ArcTanh[x]^2==1,x]",
        "{{x -> -Tanh[1]}, {x -> Tanh[1]}}",
      ),
      ("Solve[Log[x]+Log[x-1]==0,x]", "{{x -> (1 + Sqrt[5])/2}}"),
      (
        "Solve[Log[x]+Log[x-1]==0,x,Reals]",
        "{{x -> (1 + Sqrt[5])/2}}",
      ),
      ("Solve[Log[x]==Log[2x-1],x]", "{{x -> 1}}"),
      ("Solve[Log[x+1]-Log[2x-1]==0,x]", "{{x -> 2}}"),
      ("Solve[Log[x+1]-Log[2x-1]==0,x,Reals]", "{{x -> 2}}"),
      (
        "Solve[Log[x]+Log[x+1]==1,x]",
        "{{x -> (-1 + Sqrt[1 + 4*E])/2}}",
      ),
      ("Solve[Log[x]+Log[x+3]==Log[4],x]", "{{x -> 1}}"),
      ("Solve[2Log[x]==Log[x+2],x]", "{{x -> 2}}"),
      (
        "Solve[Log[x]-1/2 Log[x+1]==0,x]",
        "{{x -> (1 + Sqrt[5])/2}}",
      ),
      ("Solve[Log[2,x]+Log[2,x-2]==3,x]", "{{x -> 4}}"),
      ("Solve[x Log[x]==x,x]", "{{x -> E}}"),
      ("Solve[Log[x]^2==1&&x>1,x]", "{{x -> E}}"),
      (
        "Solve[(x-1)Sin[x]==0&&0<=x<=7,x,Reals]",
        "{{x -> 0}, {x -> 1}, {x -> Pi}, {x -> 2*Pi}}",
      ),
      (
        "Solve[(x-1)Sin[x]==0&&0<=x<=7,x]",
        "{{x -> 0}, {x -> 1}, {x -> Pi}, {x -> 2*Pi}}",
      ),
      ("Solve[(x-1)(E^x-2)==0,x]", "{{x -> 1}, {x -> Log[2]}}"),
      ("Solve[x E^x==x,x]", "{{x -> 0}}"),
      (
        "Reduce[(x-1)Sin[x]==0,x,Reals]",
        "(Element[C[1], Integers] && (x == 2*Pi*C[1] || x == Pi + 2*Pi*C[1])) || x == 1",
      ),
      ("Solve[2^x==8,x,Reals]", "{{x -> 3}}"),
      ("Solve[4^x==2,x,Reals]", "{{x -> 1/2}}"),
      ("Solve[2^(2x-1)==8,x,Reals]", "{{x -> 2}}"),
      ("Solve[2^x==1/8,x,Reals]", "{{x -> -3}}"),
      ("Solve[(1/2)^x==8,x,Reals]", "{{x -> -3}}"),
      ("Solve[4^x==8,x,Reals]", "{{x -> 3/2}}"),
      ("Solve[2^x==6,x,Reals]", "{{x -> (Log[2] + Log[3])/Log[2]}}"),
      (
        "Solve[12^x==6,x,Reals]",
        "{{x -> (Log[2] + Log[3])/(2*Log[2] + Log[3])}}",
      ),
      ("Solve[2^(x^2)==16,x,Reals]", "{{x -> -2}, {x -> 2}}"),
      ("Solve[2 2^x==8,x,Reals]", "{{x -> 2}}"),
      ("Solve[Sqrt[2]^x==8,x,Reals]", "{{x -> 6}}"),
      ("Reduce[2^x==8,x,Reals]", "x == 3"),
      (
        "Solve[(x-1)Sin[x]==0,x,Reals]",
        "{{x -> 1}, {x -> ConditionalExpression[2*Pi*C[1], Element[C[1], Integers]]}, {x -> ConditionalExpression[Pi + 2*Pi*C[1], Element[C[1], Integers]]}}",
      ),
      (
        "Solve[(x-1)Cos[x]==0,x,Reals]",
        "{{x -> 1}, {x -> ConditionalExpression[-1/2*Pi + 2*Pi*C[1], Element[C[1], Integers]]}, {x -> ConditionalExpression[Pi/2 + 2*Pi*C[1], Element[C[1], Integers]]}}",
      ),
      (
        "Solve[x Tan[x]==0,x,Reals]",
        "{{x -> 0}, {x -> ConditionalExpression[Pi*C[1], Element[C[1], Integers]]}}",
      ),
      (
        "Solve[(x^2+1)Sin[x]==0,x,Reals]",
        "{{x -> ConditionalExpression[2*Pi*C[1], Element[C[1], Integers]]}, {x -> ConditionalExpression[Pi + 2*Pi*C[1], Element[C[1], Integers]]}}",
      ),
      (
        "Solve[(x^2-1)(E^x-2)==0,x]",
        "{{x -> -1}, {x -> 1}, {x -> Log[2]}}",
      ),
      ("Solve[(x-1)(2^x-8)==0,x]", "{{x -> 1}, {x -> 3}}"),
      ("Solve[x E^x==2x,x]", "{{x -> 0}, {x -> Log[2]}}"),
      ("Solve[x^2 E^x==3x^2,x]", "{{x -> 0}, {x -> Log[3]}}"),
      ("Solve[(x-a)(E^x-2)==0,x]", "{{x -> a}, {x -> Log[2]}}"),
      (
        "Solve[(x-1)(E^(2x)-2)==0,x]",
        "{{x -> 1}, {x -> Log[2]/2}, {x -> ((2*I)*Pi + Log[2])/2}}",
      ),
      ("Solve[x(x-1)(E^x-1)==0,x]", "{{x -> 0}, {x -> 1}}"),
      (
        "Reduce[(x-1)Cos[x]==0,x,Reals]",
        "(Element[C[1], Integers] && (x == -1/2*Pi + 2*Pi*C[1] || x == Pi/2 + 2*Pi*C[1])) || x == 1",
      ),
      (
        "Reduce[(x^2+1)Sin[x]==0,x,Reals]",
        "Element[C[1], Integers] && (x == 2*Pi*C[1] || x == Pi + 2*Pi*C[1])",
      ),
      (
        "Reduce[(x-1)(E^x-2)==0,x]",
        "(Element[C[1], Integers] && x == (2*I)*Pi*C[1] + Log[2]) || x == 1",
      ),
    ]);
  }

  #[test]
  fn order_of_sums_with_quotients() {
    same(&[
      ("Sort[{1/2+x/Pi,x/Pi}]", "{x/Pi, 1/2 + x/Pi}"),
      ("Sort[{1/2+x/Pi,x}]", "{x, 1/2 + x/Pi}"),
      ("Sort[{1+x/a,x/a}]", "{x/a, 1 + x/a}"),
      ("Sort[{1+x/Pi,x/Pi,x/E}]", "{x/E, x/Pi, 1 + x/Pi}"),
      ("Sort[{f[1+x/Pi],f[x/Pi]}]", "{f[x/Pi], f[1 + x/Pi]}"),
      ("Sort[{1+x/y,x,y,x/y}]", "{x, 1 + x/y, x/y, y}"),
      (
        "Sort[{NotElement[1/2+x/Pi,Integers],NotElement[x/Pi,Integers]}]",
        "{NotElement[x/Pi, Integers], NotElement[1/2 + x/Pi, Integers]}",
      ),
      ("Sort[{-1+x/a,x/a}]", "{x/a, -1 + x/a}"),
      ("Sort[{-1+x/a,x}]", "{x, -1 + x/a}"),
      ("Sort[{1+x/a,x,a}]", "{a, x, 1 + x/a}"),
      ("Sort[{1-x/a,x/a}]", "{x/a, 1 - x/a}"),
      ("Sort[{1-x/Pi,x/Pi,x}]", "{x, x/Pi, 1 - x/Pi}"),
      ("Sort[{1+a/x,a/x,x,a}]", "{a, 1 + a/x, a/x, x}"),
      ("Sort[{b+x/a,x/a,x}]", "{x, x/a, b + x/a}"),
      ("Sort[{b/a+x/a,x/a,x}]", "{x, x/a, b/a + x/a}"),
      ("Sort[{1+a^2/b,a^2/b,a,b}]", "{a, 1 + a^2/b, a^2/b, b}"),
      ("Sort[{1+a/b^2,a/b^2,a,b}]", "{a, 1 + a/b^2, a/b^2, b}"),
      ("Sort[{1+x/(a b),x/(a b),x}]", "{x, x/(a*b), 1 + x/(a*b)}"),
      ("Sort[{1+E/Pi,E/Pi,Pi,E}]", "{E, 1 + E/Pi, E/Pi, Pi}"),
      ("Sort[{1+x/Pi^2,x/Pi^2}]", "{x/Pi^2, 1 + x/Pi^2}"),
      ("Sort[{x+x/Pi,x/Pi}]", "{x/Pi, x + x/Pi}"),
      ("Sort[{1+x/Pi,x^2,1/x}]", "{x^(-1), x^2, 1 + x/Pi}"),
      ("Sort[{2-x^2/a,x^2,x,a}]", "{a, x, x^2, 2 - x^2/a}"),
      (
        "Sort[{1+1/(x y),1/(x y),x,y}]",
        "{x, 1 + 1/(x*y), 1/(x*y), y}",
      ),
      ("Sort[{1+z/y,z}]", "{z, 1 + z/y}"),
    ]);
  }

  #[test]
  fn integrals_by_substitution() {
    same(&[
      (
        "Integrate[1/(x^4+1),x]",
        "(-2*ArcTan[1 - Sqrt[2]*x] + 2*ArcTan[1 + Sqrt[2]*x] - Log[1 - Sqrt[2]*x + x^2] + Log[1 + Sqrt[2]*x + x^2])/(4*Sqrt[2])",
      ),
      (
        "Integrate[Sin[x]^3 Cos[x]^2,x]",
        "-1/8*Cos[x] - Cos[3*x]/48 + Cos[5*x]/80",
      ),
      (
        "Integrate[1/(1+Sin[x]),x]",
        "(2*Sin[x/2])/(Cos[x/2] + Sin[x/2])",
      ),
      ("Integrate[1/(2+Cos[x]),{x,0,2Pi}]", "(2*Pi)/Sqrt[3]"),
      (
        "Integrate[ArcSin[x]^2,x]",
        "-2*x + 2*Sqrt[1 - x^2]*ArcSin[x] + x*ArcSin[x]^2",
      ),
      (
        "Integrate[x Sin[x]^2,x]",
        "x^2/4 - Cos[2*x]/8 - (x*Sin[2*x])/4",
      ),
      ("Integrate[Cos[x]/(1+Sin[x]^2),x]", "ArcTan[Sin[x]]"),
      ("Integrate[Log[1+x]/x,x]", "-PolyLog[2, -x]"),
      ("Integrate[Log[1+x]/x,{x,0,1}]", "Pi^2/12"),
      ("Integrate[Max[x,x^2],{x,0,2}]", "17/6"),
      (
        "Integrate[Sqrt[x]/(1+x),x]",
        "2*Sqrt[x] - 2*ArcTan[Sqrt[x]]",
      ),
      (
        "Integrate[Sin[Sqrt[x]],x]",
        "-2*Sqrt[x]*Cos[Sqrt[x]] + 2*Sin[Sqrt[x]]",
      ),
      (
        "Integrate[Cos[Log[x]],x]",
        "(x*Cos[Log[x]])/2 + (x*Sin[Log[x]])/2",
      ),
      (
        "Integrate[x Sqrt[x+1],x]",
        "(2*(1 + x)^(3/2)*(-5 + 3*(1 + x)))/15",
      ),
      ("Integrate[BesselJ[1,x],x]", "-BesselJ[0, x]"),
      (
        "Integrate[1/(1-Sin[x]),x]",
        "(2*Sin[x/2])/(Cos[x/2] - Sin[x/2])",
      ),
      ("Integrate[1/(1+Cos[x]),x]", "Tan[x/2]"),
      ("Integrate[1/(1-Cos[x]),x]", "-Cot[x/2]"),
      (
        "Integrate[1/(2+Cos[x]),x]",
        "(2*ArcTan[Tan[x/2]/Sqrt[3]])/Sqrt[3]",
      ),
      (
        "Integrate[1/(2+Sin[x]),x]",
        "(2*ArcTan[(1 + 2*Tan[x/2])/Sqrt[3]])/Sqrt[3]",
      ),
      ("Integrate[1/(5+3Cos[x]),{x,0,Pi}]", "Pi/4"),
      ("Integrate[1/(2+Sin[x]),{x,0,2Pi}]", "(2*Pi)/Sqrt[3]"),
      ("Integrate[Sin[x]/(1+Cos[x]^2),x]", "-ArcTan[Cos[x]]"),
      ("Integrate[x^3 E^(x^2),x]", "(E^x^2*(-1 + x^2))/2"),
      ("Integrate[1/(x (1+Log[x]^2)),x]", "ArcTan[Log[x]]"),
      (
        "Integrate[Sin[Log[x]],x]",
        "-1/2*(x*Cos[Log[x]]) + (x*Sin[Log[x]])/2",
      ),
      ("Integrate[E^Sqrt[x],x]", "2*E^Sqrt[x]*(-1 + Sqrt[x])"),
      (
        "Integrate[Cos[Sqrt[x]],x]",
        "2*Cos[Sqrt[x]] + 2*Sqrt[x]*Sin[Sqrt[x]]",
      ),
      (
        "Integrate[1/(1+Sqrt[x]),x]",
        "2*Sqrt[x] - 2*Log[1 + Sqrt[x]]",
      ),
      (
        "Integrate[Sqrt[x]/(x+4),x]",
        "2*Sqrt[x] - 4*ArcTan[Sqrt[x]/2]",
      ),
      ("Integrate[1/(x+Sqrt[x]),x]", "2*Log[1 + Sqrt[x]]"),
      (
        "Integrate[Sqrt[x]/(1-x),x]",
        "-2*Sqrt[x] + 2*ArcTanh[Sqrt[x]]",
      ),
      (
        "Integrate[ArcTan[Sqrt[x]],x]",
        "-Sqrt[x] + (1 + x)*ArcTan[Sqrt[x]]",
      ),
      (
        "Integrate[ArcCos[x]^2,x]",
        "-2*x - 2*Sqrt[1 - x^2]*ArcCos[x] + x*ArcCos[x]^2",
      ),
      (
        "Integrate[x ArcSin[x],x]",
        "(x*Sqrt[1 - x^2] + (-1 + 2*x^2)*ArcSin[x])/4",
      ),
      ("Integrate[x ArcTan[x],x]", "(-x + (1 + x^2)*ArcTan[x])/2"),
      (
        "Integrate[x^2 ArcTan[x],x]",
        "(-x^2 + 2*x^3*ArcTan[x] + Log[1 + x^2])/6",
      ),
      ("Integrate[Log[1-x]/x,x]", "-PolyLog[2, x]"),
      ("Integrate[Log[1+x^2]/x,x]", "-1/2*PolyLog[2, -x^2]"),
      (
        "Integrate[Log[x]/(1+x),x]",
        "Log[x]*Log[1 + x] + PolyLog[2, -x]",
      ),
      (
        "Integrate[Log[x]/(1-x),x]",
        "-(Log[1 - x]*Log[x]) - PolyLog[2, x]",
      ),
      ("Integrate[Log[x]/(1-x),{x,0,1}]", "-1/6*Pi^2"),
      (
        "Integrate[Log[1+x^2],x]",
        "-2*x + 2*ArcTan[x] + x*Log[1 + x^2]",
      ),
      ("Integrate[Log[x]/x^2,x]", "(-1 - Log[x])/x"),
      (
        "Integrate[x Log[1+x],x]",
        "(-((-2 + x)*x) + 2*(-1 + x^2)*Log[1 + x])/4",
      ),
      ("Integrate[x/Sqrt[1+x],x]", "(2*(-2 + x)*Sqrt[1 + x])/3"),
      (
        "Integrate[x^2 Sqrt[1+x],x]",
        "(2*(1 + x)^(3/2)*(8 - 12*x + 15*x^2))/105",
      ),
      (
        "Integrate[x/(1+x)^(1/3),x]",
        "(3*(1 + x)^(2/3)*(-5 + 2*(1 + x)))/10",
      ),
      (
        "Integrate[Sin[x]^2 Cos[x]^3,x]",
        "Sin[x]/8 - Sin[3*x]/48 - Sin[5*x]/80",
      ),
      (
        "Integrate[x Cos[x]^2,x]",
        "x^2/4 + Cos[2*x]/8 + (x*Sin[2*x])/4",
      ),
      (
        "Integrate[x^2 Sin[x]^2,x]",
        "(4*x^3 - 6*x*Cos[2*x] + (3 - 6*x^2)*Sin[2*x])/24",
      ),
      (
        "Integrate[E^x Cos[x]^2,x]",
        "(E^x*(5 + Cos[2*x] + 2*Sin[2*x]))/10",
      ),
      ("Integrate[Sinh[x]^3,x]", "(-3*Cosh[x])/4 + Cosh[3*x]/12"),
      (
        "Integrate[BesselJ[0,x],x]",
        "x*HypergeometricPFQ[{1/2}, {1, 3/2}, -1/4*x^2]",
      ),
      ("Integrate[BesselI[1,x],x]", "BesselI[0, x]"),
      ("Integrate[BesselK[1,x],x]", "-BesselK[0, x]"),
      ("Integrate[PolyGamma[0,x],x]", "LogGamma[x]"),
      ("Integrate[Sin[x]/x^2,x]", "CosIntegral[x] - Sin[x]/x"),
      ("Integrate[E^x/x^2,x]", "-(E^x/x) + ExpIntegralEi[x]"),
      (
        "Integrate[x^2/(x^4+1),x]",
        "(-2*ArcTan[1 - Sqrt[2]*x] + 2*ArcTan[1 + Sqrt[2]*x] + Log[1 - Sqrt[2]*x + x^2] - Log[1 + Sqrt[2]*x + x^2])/(4*Sqrt[2])",
      ),
      ("Integrate[1/(1+x^4),{x,-Infinity,Infinity}]", "Pi/Sqrt[2]"),
      ("Integrate[Sqrt[Tan[x]],{x,0,Pi/2}]", "Pi/Sqrt[2]"),
      ("Integrate[Min[x,1-x],{x,0,1}]", "1/4"),
      ("Integrate[Floor[x],{x,0,4}]", "6"),
      ("Integrate[Abs[Sin[x]],{x,0,2Pi}]", "4"),
      ("Integrate[Boole[x^2<2],{x,-3,3}]", "2*Sqrt[2]"),
      (
        "Integrate[Sin[x]^2 Cos[x]^5,x]",
        "(5*Sin[x])/64 - Sin[3*x]/192 - (3*Sin[5*x])/320 - Sin[7*x]/448",
      ),
      (
        "Integrate[Sin[x]^3 Cos[x]^3,x]",
        "(-3*Cos[2*x])/64 + Cos[6*x]/192",
      ),
      (
        "Integrate[Sin[x]^3 Cos[x]^4,x]",
        "(-3*Cos[x])/64 - Cos[3*x]/64 + Cos[5*x]/320 + Cos[7*x]/448",
      ),
      (
        "Integrate[Sin[x]^3 Cos[x]^5,x]",
        "(-3*Cos[2*x])/128 - Cos[4*x]/256 + Cos[6*x]/384 + Cos[8*x]/1024",
      ),
      (
        "Integrate[Sin[x]^4 Cos[x]^3,x]",
        "(3*Sin[x])/64 - Sin[3*x]/64 - Sin[5*x]/320 + Sin[7*x]/448",
      ),
      (
        "Integrate[Sin[x]^4 Cos[x]^5,x]",
        "(3*Sin[x])/128 - Sin[3*x]/192 - Sin[5*x]/320 + Sin[7*x]/1792 + Sin[9*x]/2304",
      ),
      (
        "Integrate[Sin[x]^5 Cos[x]^2,x]",
        "(-5*Cos[x])/64 - Cos[3*x]/192 + (3*Cos[5*x])/320 - Cos[7*x]/448",
      ),
      (
        "Integrate[Sin[x]^5 Cos[x]^3,x]",
        "(-3*Cos[2*x])/128 + Cos[4*x]/256 + Cos[6*x]/384 - Cos[8*x]/1024",
      ),
      (
        "Integrate[Sin[x]^5 Cos[x]^4,x]",
        "(-3*Cos[x])/128 - Cos[3*x]/192 + Cos[5*x]/320 + Cos[7*x]/1792 - Cos[9*x]/2304",
      ),
      (
        "Integrate[Sin[x]^5 Cos[x]^5,x]",
        "(-5*Cos[2*x])/512 + (5*Cos[6*x])/3072 - Cos[10*x]/5120",
      ),
      ("Integrate[Sinh[x]^2 Cosh[x],x]", "Sinh[x]^3/3"),
      ("Integrate[Sinh[x] Cosh[x]^2,x]", "Cosh[x]^3/3"),
      ("Integrate[Sinh[x]^2 Cosh[x]^2,x]", "-1/8*x + Sinh[4*x]/32"),
      (
        "Integrate[Sinh[x]^3 Cosh[x]^2,x]",
        "-1/8*Cosh[x] - Cosh[3*x]/48 + Cosh[5*x]/80",
      ),
      ("Integrate[Sinh[x]^3 1,x]", "(-3*Cosh[x])/4 + Cosh[3*x]/12"),
      (
        "Integrate[Sinh[x]^2 Cosh[x]^3,x]",
        "-1/8*Sinh[x] + Sinh[3*x]/48 + Sinh[5*x]/80",
      ),
      ("Integrate[x/(x^4+1),x]", "ArcTan[x^2]/2"),
      ("Integrate[x/(x^4+4),x]", "ArcTan[x^2/2]/4"),
      (
        "Integrate[1/(x^4+16),x]",
        "(-2*ArcTan[1 - x/Sqrt[2]] + 2*ArcTan[1 + x/Sqrt[2]] - Log[4 - 2*Sqrt[2]*x + x^2] + Log[4 + 2*Sqrt[2]*x + x^2])/(32*Sqrt[2])",
      ),
      ("Integrate[x/(x^4+16),x]", "ArcTan[x^2/4]/8"),
      (
        "Integrate[x^2/(x^4+16),x]",
        "(-2*ArcTan[1 - x/Sqrt[2]] + 2*ArcTan[1 + x/Sqrt[2]] + Log[4 - 2*Sqrt[2]*x + x^2] - Log[4 + 2*Sqrt[2]*x + x^2])/(8*Sqrt[2])",
      ),
      (
        "Integrate[1/(x^4+2),x]",
        "(-2*ArcTan[1 - 2^(1/4)*x] + 2*ArcTan[1 + 2^(1/4)*x] - Log[2 - 2*2^(1/4)*x + Sqrt[2]*x^2] + Log[2 + 2*2^(1/4)*x + Sqrt[2]*x^2])/(8*2^(1/4))",
      ),
      ("Integrate[x/(x^4+2),x]", "ArcTan[x^2/Sqrt[2]]/(2*Sqrt[2])"),
      (
        "Integrate[x^2/(x^4+2),x]",
        "(-2*ArcTan[1 - 2^(1/4)*x] + 2*ArcTan[1 + 2^(1/4)*x] + Log[2 - 2*2^(1/4)*x + Sqrt[2]*x^2] - Log[2 + 2*2^(1/4)*x + Sqrt[2]*x^2])/(4*2^(3/4))",
      ),
      ("Integrate[x/(x^4+-1),x]", "Log[1 - x^2]/4 - Log[1 + x^2]/4"),
      (
        "Integrate[x/(x^4+-2),x]",
        "-1/2*ArcTanh[x^2/Sqrt[2]]/Sqrt[2]",
      ),
      (
        "Integrate[x/(x^4+-16),x]",
        "Log[4 - x^2]/16 - Log[4 + x^2]/16",
      ),
      (
        "Integrate[1/(x^4+1/4),x]",
        "-ArcTan[1 - 2*x] + ArcTan[1 + 2*x] - Log[1 - 2*x + 2*x^2]/2 + Log[1 + 2*x + 2*x^2]/2",
      ),
      ("Integrate[x/(x^4+1/4),x]", "ArcTan[2*x^2]"),
      (
        "Integrate[x^2/(x^4+1/4),x]",
        "-1/2*ArcTan[1 - 2*x] + ArcTan[1 + 2*x]/2 + Log[1 - 2*x + 2*x^2]/4 - Log[1 + 2*x + 2*x^2]/4",
      ),
      (
        "Integrate[1/(x^4+a),x]",
        "(-2*ArcTan[1 - (Sqrt[2]*x)/a^(1/4)] + 2*ArcTan[1 + (Sqrt[2]*x)/a^(1/4)] - Log[Sqrt[a] - Sqrt[2]*a^(1/4)*x + x^2] + Log[Sqrt[a] + Sqrt[2]*a^(1/4)*x + x^2])/(4*Sqrt[2]*a^(3/4))",
      ),
      ("Integrate[x/(x^4+a),x]", "ArcTan[x^2/Sqrt[a]]/(2*Sqrt[a])"),
      (
        "Integrate[x^2/(x^4+a),x]",
        "(-2*ArcTan[1 - (Sqrt[2]*x)/a^(1/4)] + 2*ArcTan[1 + (Sqrt[2]*x)/a^(1/4)] + Log[Sqrt[a] - Sqrt[2]*a^(1/4)*x + x^2] - Log[Sqrt[a] + Sqrt[2]*a^(1/4)*x + x^2])/(4*Sqrt[2]*a^(1/4))",
      ),
      (
        "Integrate[(1+x^2)/(1+x^4),x]",
        "(-ArcTan[1 - Sqrt[2]*x] + ArcTan[1 + Sqrt[2]*x])/Sqrt[2]",
      ),
      (
        "Integrate[(1-x^2)/(1+x^4),x]",
        "(-Log[1 - Sqrt[2]*x + x^2] + Log[1 + Sqrt[2]*x + x^2])/(2*Sqrt[2])",
      ),
      (
        "Integrate[x^2 Log[1+x],x]",
        "(x*(-6 + 3*x - 2*x^2) + 6*(1 + x^3)*Log[1 + x])/18",
      ),
      (
        "Integrate[x^2 Log[1-x],x]",
        "(-(x*(6 + 3*x + 2*x^2)) + 6*(-1 + x^3)*Log[1 - x])/18",
      ),
      (
        "Integrate[x Log[1-x],x]",
        "(-(x*(2 + x)) + 2*(-1 + x^2)*Log[1 - x])/4",
      ),
      (
        "Integrate[x Log[2+x],x]",
        "x - x^2/4 - 2*Log[2 + x] + (x^2*Log[2 + x])/2",
      ),
      (
        "Integrate[x Log[2x+1],x]",
        "(-2*(-1 + x)*x + (-1 + 4*x^2)*Log[1 + 2*x])/8",
      ),
      ("Integrate[Log[2x+1],x]", "-x + (1/2 + x)*Log[1 + 2*x]"),
      ("Integrate[Log[1-x],x]", "-x + (-1 + x)*Log[1 - x]"),
      (
        "Integrate[x^3 Log[1+x],x]",
        "(x*(12 - 6*x + 4*x^2 - 3*x^3) + 12*(-1 + x^4)*Log[1 + x])/48",
      ),
      (
        "Integrate[x Log[1+x^2],x]",
        "(-x^2 + (1 + x^2)*Log[1 + x^2])/2",
      ),
      (
        "Integrate[Log[1-x^2],x]",
        "-2*x + 2*ArcTanh[x] + x*Log[1 - x^2]",
      ),
      (
        "Integrate[Log[x^2-1],x]",
        "-2*x + 2*ArcTanh[x] + x*Log[-1 + x^2]",
      ),
      (
        "Integrate[Log[x^2+x+1],x]",
        "-2*x + Sqrt[3]*ArcTan[(1 + 2*x)/Sqrt[3]] + (1/2 + x)*Log[1 + x + x^2]",
      ),
      (
        "Integrate[Log[1+x^3],x]",
        "-3*x + Sqrt[3]*ArcTan[(-1 + 2*x)/Sqrt[3]] + Log[1 + x] - Log[1 - x + x^2]/2 + x*Log[1 + x^3]",
      ),
      (
        "Integrate[x^3 ArcTan[x],x]",
        "(-(x*(-3 + x^2)) + 3*(-1 + x^4)*ArcTan[x])/12",
      ),
      (
        "Integrate[ArcTan[2x],x]",
        "x*ArcTan[2*x] - Log[1 + 4*x^2]/4",
      ),
      (
        "Integrate[x ArcTanh[x],x]",
        "x/2 + (x^2*ArcTanh[x])/2 + Log[1 - x]/4 - Log[1 + x]/4",
      ),
      ("Integrate[ArcCot[x],x]", "x*ArcCot[x] + Log[1 + x^2]/2"),
      (
        "Integrate[x ArcCot[x],x]",
        "(x + x^2*ArcCot[x] - ArcTan[x])/2",
      ),
      (
        "Integrate[x^2 ArcSin[x],x]",
        "(Sqrt[1 - x^2]*(2 + x^2) + 3*x^3*ArcSin[x])/9",
      ),
      (
        "Integrate[x ArcCos[x],x]",
        "(-(x*Sqrt[1 - x^2]) + 2*x^2*ArcCos[x] + ArcSin[x])/4",
      ),
      (
        "Integrate[ArcSin[x]^3,x]",
        "-6*Sqrt[1 - x^2] - 6*x*ArcSin[x] + 3*Sqrt[1 - x^2]*ArcSin[x]^2 + x*ArcSin[x]^3",
      ),
      (
        "Integrate[Log[1+x]^2,x]",
        "2*x - 2*(1 + x)*Log[1 + x] + (1 + x)*Log[1 + x]^2",
      ),
      (
        "Integrate[Log[x]^2/x^2,x]",
        "-((2 + 2*Log[x] + Log[x]^2)/x)",
      ),
      ("Integrate[Log[x]/x^3,x]", "(-1 - 2*Log[x])/(4*x^2)"),
      (
        "Integrate[x Sin[x]^3,x]",
        "(-3*x*Cos[x])/4 + (x*Cos[3*x])/12 + (3*Sin[x])/4 - Sin[3*x]/36",
      ),
      (
        "Integrate[x Sin[x]Cos[x],x]",
        "-1/4*(x*Cos[2*x]) + Sin[2*x]/8",
      ),
      (
        "Integrate[x Sin[2x]^2,x]",
        "x^2/4 - Cos[4*x]/32 - (x*Sin[4*x])/8",
      ),
      (
        "Integrate[x^2 Cos[x]^2,x]",
        "(4*x^3 + 6*x*Cos[2*x] + (-3 + 6*x^2)*Sin[2*x])/24",
      ),
      (
        "Integrate[x Sinh[x]^2,x]",
        "-1/4*x^2 - Cosh[2*x]/8 + (x*Sinh[2*x])/4",
      ),
      (
        "Integrate[E^x Sin[x]^2,x]",
        "-1/10*(E^x*(-5 + Cos[2*x] + 2*Sin[2*x]))",
      ),
      (
        "Integrate[E^(-x) Sin[x]^2,x]",
        "(-5 + Cos[2*x] - 2*Sin[2*x])/(10*E^x)",
      ),
      (
        "Integrate[E^x x Cos[x],x]",
        "(E^x*(x*Cos[x] + (-1 + x)*Sin[x]))/2",
      ),
      (
        "Integrate[x E^(-x)Cos[2x],x]",
        "((3 - 5*x)*Cos[2*x] + 2*(2 + 5*x)*Sin[2*x])/(25*E^x)",
      ),
      (
        "Integrate[Sin[x]Sinh[x],x]",
        "(Cosh[x]*Sin[x])/2 - (Cos[x]*Sinh[x])/2",
      ),
      (
        "Integrate[Cos[x]Cosh[x],x]",
        "(Cosh[x]*Sin[x])/2 + (Cos[x]*Sinh[x])/2",
      ),
      (
        "Integrate[Sin[x^(1/3)],x]",
        "-3*(-2 + x^(2/3))*Cos[x^(1/3)] + 6*x^(1/3)*Sin[x^(1/3)]",
      ),
      (
        "Integrate[x Sin[Sqrt[x]],x]",
        "-2*(-6 + x)*Sqrt[x]*Cos[Sqrt[x]] + 6*(-2 + x)*Sin[Sqrt[x]]",
      ),
      ("Integrate[(x-1)/(Sqrt[x]+1),x]", "-x + (2*x^(3/2))/3"),
      ("Integrate[1/((1+x)Sqrt[x]),x]", "2*ArcTan[Sqrt[x]]"),
      ("Integrate[1/(x Sqrt[1+x]),x]", "-2*ArcTanh[Sqrt[1 + x]]"),
      (
        "Integrate[Sqrt[1+x]/x,x]",
        "2*Sqrt[1 + x] - 2*ArcTanh[Sqrt[1 + x]]",
      ),
      ("Integrate[1/(x Sqrt[x-1]),x]", "2*ArcTan[Sqrt[-1 + x]]"),
      (
        "Integrate[Sqrt[x-1]/x,x]",
        "2*Sqrt[-1 + x] - 2*ArcTan[Sqrt[-1 + x]]",
      ),
      (
        "Integrate[1/(1+Sqrt[x+1]),x]",
        "2*Sqrt[1 + x] - 2*Log[1 + Sqrt[1 + x]]",
      ),
      (
        "Integrate[x (1+x)^(3/2),x]",
        "(2*(1 + x)^(5/2)*(-7 + 5*(1 + x)))/35",
      ),
      ("Integrate[x Sqrt[2x+3],x]", "((-1 + x)*(3 + 2*x)^(3/2))/5"),
      (
        "Integrate[x^2/Sqrt[1+x],x]",
        "(2*Sqrt[1 + x]*(8 - 4*x + 3*x^2))/15",
      ),
      (
        "Integrate[x^3/Sqrt[1+x],x]",
        "(2*Sqrt[1 + x]*(-16 + 8*x - 6*x^2 + 5*x^3))/35",
      ),
      (
        "Integrate[x^3 Sqrt[1+x],x]",
        "(2*(1 + x)^(3/2)*(-16 + 24*x - 30*x^2 + 35*x^3))/315",
      ),
      (
        "Integrate[(x+2)Sqrt[1+x],x]",
        "(2*(1 + x)^(3/2)*(5 + 3*(1 + x)))/15",
      ),
      ("Integrate[x/Sqrt[2x-1],x]", "((1 + x)*Sqrt[-1 + 2*x])/3"),
      ("Integrate[x/(1+x)^(3/2),x]", "(2*(2 + x))/Sqrt[1 + x]"),
      (
        "Integrate[x (1-x)^(1/3),x]",
        "(-3*(1 - x)^(4/3)*(3 + 4*x))/28",
      ),
      ("Integrate[Sec[x]^2 Tan[x]^3,x]", "Tan[x]^4/4"),
      ("Integrate[Sec[x]^3 Tan[x],x]", "Sec[x]^3/3"),
      ("Integrate[1/(1+Sin[x]+Cos[x]),x]", "Log[1 + Tan[x/2]]"),
      (
        "Integrate[Sin[x]/(1+Sin[x]),x]",
        "x - (2*Sin[x/2])/(Cos[x/2] + Sin[x/2])",
      ),
      (
        "Integrate[1/(1+Sin[x]^2),x]",
        "ArcTan[Sqrt[2]*Tan[x]]/Sqrt[2]",
      ),
      (
        "Integrate[1/(1+Cos[x]^2),x]",
        "ArcTan[Tan[x]/Sqrt[2]]/Sqrt[2]",
      ),
      (
        "Integrate[1/(a+b Cos[x]),x]",
        "(-2*ArcTanh[((a - b)*Tan[x/2])/Sqrt[-a^2 + b^2]])/Sqrt[-a^2 + b^2]",
      ),
      ("Integrate[1/(4+5Cos[x]),x]", "(2*ArcTanh[Tan[x/2]/3])/3"),
      ("Integrate[1/(5+4Cos[x]),x]", "(2*ArcTan[Tan[x/2]/3])/3"),
      ("Integrate[1/(1+Sin[2x]),x]", "Sin[x]/(Cos[x] + Sin[x])"),
      ("Integrate[Log[Tan[x]]/(Sin[x]Cos[x]),x]", "Log[Tan[x]]^2/2"),
      ("Integrate[1/(1+Cosh[x]),x]", "Tanh[x/2]"),
      (
        "Integrate[1/(2+Cosh[x]),x]",
        "(2*ArcTanh[Tanh[x/2]/Sqrt[3]])/Sqrt[3]",
      ),
      (
        "Integrate[1/(1+Sinh[x]),x]",
        "Sqrt[2]*ArcTanh[(-1 + Tanh[x/2])/Sqrt[2]]",
      ),
      (
        "Integrate[3 x ArcTan[x],x]",
        "(3*(-x + (1 + x^2)*ArcTan[x]))/2",
      ),
      (
        "Integrate[a x ArcTan[x],x]",
        "(a*(-x + (1 + x^2)*ArcTan[x]))/2",
      ),
      (
        "Integrate[x+x Sin[x]^2,x]",
        "(3*x^2)/4 - Cos[2*x]/8 - (x*Sin[2*x])/4",
      ),
      (
        "Integrate[1/(2+Sin[x]^2),x]",
        "ArcTan[Sqrt[3/2]*Tan[x]]/Sqrt[6]",
      ),
      (
        "Integrate[1/(1+2Cos[x]^2),x]",
        "ArcTan[Tan[x]/Sqrt[3]]/Sqrt[3]",
      ),
      (
        "Integrate[Cos[x]^2/(1+Cos[x]^2),x]",
        "x - ArcTan[Tan[x]/Sqrt[2]]/Sqrt[2]",
      ),
    ]);
  }

  #[test]
  fn integrals_between_switches() {
    same(&[
      ("Integrate[Abs[x^2-1],{x,-2,2}]", "4"),
      ("Integrate[Floor[x]^2,{x,0,4}]", "14"),
      ("Integrate[Floor[2x],{x,0,2}]", "3"),
      ("Integrate[Ceiling[x],{x,0,3}]", "6"),
      ("Integrate[Round[x],{x,0,3}]", "9/2"),
      ("Integrate[FractionalPart[x],{x,0,3}]", "3/2"),
      ("Integrate[Mod[x,1],{x,0,5/2}]", "9/8"),
      ("Integrate[x Mod[x,2],{x,0,4}]", "28/3"),
      ("Integrate[Max[x,1-x],{x,0,1}]", "3/4"),
      ("Integrate[Max[0,x],{x,-1,2}]", "2"),
      ("Integrate[Max[Sin[x],Cos[x]],{x,0,Pi}]", "1 + Sqrt[2]"),
      ("Integrate[Min[1,1/x],{x,0,5}]", "1 + Log[5]"),
      ("Integrate[Boole[x^2<=1],{x,-2,2}]", "2"),
      ("Integrate[Boole[Sin[x]>0],{x,0,2Pi}]", "Pi"),
      ("Integrate[Abs[Cos[x]],{x,0,Pi}]", "2"),
      ("Integrate[Abs[Log[x]],{x,1/2,2}]", "(-1 + 3*Log[2])/2"),
      ("Integrate[Floor[x^2],{x,0,2}]", "5 - Sqrt[2] - Sqrt[3]"),
      ("Integrate[Floor[x],{x,0,5/2}]", "2"),
      ("Integrate[Max[x,x^2,x^3],{x,0,2}]", "17/4"),
    ]);
  }

  #[test]
  fn together_multiplies_out() {
    same(&[
      ("Together[-1 + 3*(2 - Sqrt[3])]", "5 - 3*Sqrt[3]"),
      (
        "Together[-1 + Sqrt[2] + 3*(2 - Sqrt[3]) + 2*(-Sqrt[2] + Sqrt[3])]",
        "5 - Sqrt[2] - Sqrt[3]",
      ),
      ("Together[x + 3*(2 - x)]", "-2*(-3 + x)"),
      ("Together[x + 3*(2 - y)]", "6 + x - 3*y"),
      ("Together[1 + 3*(2 - Pi)]", "7 - 3*Pi"),
      ("Together[Pi + 3*(2 - Pi)]", "-2*(-3 + Pi)"),
      ("Together[1 + (2 - Sqrt[3])^2]", "-4*(-2 + Sqrt[3])"),
      ("Together[a + 2(1+b)]", "2 + a + 2*b"),
      ("Together[a + b(1+c)]", "a + b + b*c"),
      ("Together[2(1+b) + 3(1-c)]", "5 + 2*b - 3*c"),
      ("Together[1+(1+x)^2]", "2 + 2*x + x^2"),
      ("Together[x + x(1+y)]", "2*x + x*y"),
      ("Together[E + 2(1-E)]", "2 - E"),
      ("Together[(1+x)(2+x)+1]", "3 + 3*x + x^2"),
      ("Together[(1+x)(2+x)+(1+x)]", "3 + 4*x + x^2"),
      ("Together[(1+x)^2+2(1+x)]", "3 + 4*x + x^2"),
      ("Together[a(1+x)+b(1+x)]", "a + b + a*x + b*x"),
      ("Together[(a+b)^2-(a-b)^2]", "4*a*b"),
      ("Together[Sin[x]+2(1+Sin[x])]", "2 + 3*Sin[x]"),
      (
        "Together[Sin[x]^2+Cos[x](1+Cos[x])]",
        "Cos[x] + Cos[x]^2 + Sin[x]^2",
      ),
      ("Together[Log[2](1+x)+x]", "x + Log[2] + x*Log[2]"),
      ("Together[Sqrt[x](1+Sqrt[x])+1]", "1 + Sqrt[x] + x"),
      ("Together[E^x(1+E^x)+1]", "1 + E^x + E^(2*x)"),
      ("Together[2^x(1+x)+x]", "2^x + x + 2^x*x"),
      ("Together[I(1+x)+x]", "I + (1 + I)*x"),
      (
        "Together[(1+x)^10+1]",
        "2 + 10*x + 45*x^2 + 120*x^3 + 210*x^4 + 252*x^5 + 210*x^6 + 120*x^7 + 45*x^8 + 10*x^9 + x^10",
      ),
      ("Together[a(b+c)+d]", "a*b + a*c + d"),
      ("Together[-(1+x)^2+y]", "-1 - 2*x - x^2 + y"),
    ]);
  }

  #[test]
  fn solve_keeps_products() {
    same(&[
      (
        "Integrate[Piecewise[{{1, t^2 < 1/4}}, 0.], {t, -1, 1}]",
        "1.",
      ),
      ("Integrate[Piecewise[{{1, t^2 < 1/4}}, 0], {t, -1, 1}]", "1"),
      ("Integrate[Piecewise[{{1, t^2 < 1/4}}, 2], {t, -1, 1}]", "3"),
      ("Solve[y - (a+1)^2==0, y]", "{{y -> (1 + a)^2}}"),
      ("Solve[y - (a+b)^2==0, y]", "{{y -> (a + b)^2}}"),
      ("Solve[y - (a+1)^3==0, y]", "{{y -> (1 + a)^3}}"),
      ("Solve[y - (a+1)(a+2)==0, y]", "{{y -> (1 + a)*(2 + a)}}"),
      ("Solve[y - (a+1)^2 b==0, y]", "{{y -> (1 + a)^2*b}}"),
      (
        "Solve[y - (a+1)^2 (a+2)==0, y]",
        "{{y -> (1 + a)^2*(2 + a)}}",
      ),
      ("Solve[y + (a+b)^2==0, y]", "{{y -> -(a + b)^2}}"),
      ("Solve[y + (a+1)(a+2)==0, y]", "{{y -> -((1 + a)*(2 + a))}}"),
      ("Solve[y - b(a+1)==0, y]", "{{y -> (1 + a)*b}}"),
      ("Solve[2y - b(a+1)^2==0, y]", "{{y -> ((1 + a)^2*b)/2}}"),
      ("Solve[(a+1)^2 - y==0, y]", "{{y -> (1 + a)^2}}"),
      (
        "Solve[y - Sin[a](1+Cos[a])==0, y]",
        "{{y -> (1 + Cos[a])*Sin[a]}}",
      ),
      ("Solve[y - (a+a^2)/(1+a)==0, y]", "{{y -> a}}"),
    ]);
  }

  #[test]
  fn quadratic_radicals() {
    same(&[
      ("Integrate[1/Sqrt[x^2-1],x]", "Log[x + Sqrt[-1 + x^2]]"),
      ("Integrate[1/Sqrt[x^2-4],x]", "Log[x + Sqrt[-4 + x^2]]"),
      ("Integrate[1/Sqrt[x^2+4],x]", "Log[x + Sqrt[4 + x^2]]"),
      (
        "Integrate[1/Sqrt[4-x^2],x]",
        "-ArcTan[(x*Sqrt[4 - x^2])/(-4 + x^2)]",
      ),
      ("Integrate[1/Sqrt[x^2+a],x]", "Log[x + Sqrt[a + x^2]]"),
      ("Integrate[1/Sqrt[x^2+a^2],x]", "Log[x + Sqrt[a^2 + x^2]]"),
      (
        "Integrate[1/Sqrt[a^2-x^2],x]",
        "-ArcTan[(x*Sqrt[a^2 - x^2])/(-a^2 + x^2)]",
      ),
      ("Integrate[1/Sqrt[x^2-a^2],x]", "Log[x + Sqrt[-a^2 + x^2]]"),
      (
        "Integrate[1/Sqrt[x^2+x+1],x]",
        "-Log[-1 - 2*x + 2*Sqrt[1 + x + x^2]]",
      ),
      (
        "Integrate[1/Sqrt[x^2+2x+2],x]",
        "-Log[-1 - x + Sqrt[2 + 2*x + x^2]]",
      ),
      (
        "Integrate[1/Sqrt[x^2+2x+5],x]",
        "-Log[-1 - x + Sqrt[5 + 2*x + x^2]]",
      ),
      (
        "Integrate[1/Sqrt[2x^2+3x+1],x]",
        "Sqrt[2]*ArcTanh[Sqrt[2 + 6*x + 4*x^2]/(1 + 2*x)]",
      ),
      (
        "Integrate[1/Sqrt[3-2x-x^2],x]",
        "-2*ArcTan[Sqrt[3 - 2*x - x^2]/(3 + x)]",
      ),
      (
        "Integrate[1/Sqrt[1+x-x^2],x]",
        "2*ArcTan[x/(-1 + Sqrt[1 + x - x^2])]",
      ),
      (
        "Integrate[1/Sqrt[a x^2+b x+c],x]",
        "-(Log[b + 2*a*x - 2*Sqrt[a]*Sqrt[c + b*x + a*x^2]]/Sqrt[a])",
      ),
      (
        "Integrate[Sqrt[x^2+1],x]",
        "(x*Sqrt[1 + x^2] + ArcSinh[x])/2",
      ),
      (
        "Integrate[Sqrt[x^2+4],x]",
        "(x*Sqrt[4 + x^2])/2 + 2*ArcTanh[x/Sqrt[4 + x^2]]",
      ),
      (
        "Integrate[Sqrt[x^2-1],x]",
        "(x*Sqrt[-1 + x^2])/2 - ArcTanh[x/Sqrt[-1 + x^2]]/2",
      ),
      (
        "Integrate[Sqrt[x^2-4],x]",
        "(x*Sqrt[-4 + x^2])/2 - 2*ArcTanh[x/Sqrt[-4 + x^2]]",
      ),
      (
        "Integrate[Sqrt[1-x^2],x]",
        "(x*Sqrt[1 - x^2] + ArcSin[x])/2",
      ),
      (
        "Integrate[Sqrt[1-4x^2],x]",
        "(x*Sqrt[1 - 4*x^2])/2 + ArcSin[2*x]/4",
      ),
      (
        "Integrate[Sqrt[9+4x^2],x]",
        "(x*Sqrt[9 + 4*x^2])/2 + (9*ArcTanh[(2*x)/Sqrt[9 + 4*x^2]])/4",
      ),
      (
        "Integrate[Sqrt[x^2+a],x]",
        "(x*Sqrt[a + x^2])/2 + (a*ArcTanh[x/Sqrt[a + x^2]])/2",
      ),
      (
        "Integrate[Sqrt[x^2+a^2],x]",
        "(x*Sqrt[a^2 + x^2])/2 + (a^2*ArcTanh[x/Sqrt[a^2 + x^2]])/2",
      ),
      (
        "Integrate[Sqrt[a^2-x^2],x]",
        "(x*Sqrt[a^2 - x^2])/2 + (a^2*ArcTan[x/Sqrt[a^2 - x^2]])/2",
      ),
      (
        "Integrate[Sqrt[x^2-a^2],x]",
        "(x*Sqrt[-a^2 + x^2])/2 - (a^2*ArcTanh[x/Sqrt[-a^2 + x^2]])/2",
      ),
      (
        "Integrate[Sqrt[x^2+x+1],x]",
        "((1 + 2*x)*Sqrt[1 + x + x^2])/4 - (3*Log[-1 - 2*x + 2*Sqrt[1 + x + x^2]])/8",
      ),
      (
        "Integrate[Sqrt[x^2+2x+2],x]",
        "((1 + x)*Sqrt[2 + 2*x + x^2])/2 - Log[-1 - x + Sqrt[2 + 2*x + x^2]]/2",
      ),
      (
        "Integrate[Sqrt[x^2+2x+5],x]",
        "((1 + x)*Sqrt[5 + 2*x + x^2])/2 - 2*Log[-1 - x + Sqrt[5 + 2*x + x^2]]",
      ),
      (
        "Integrate[Sqrt[2x^2+3x+1],x]",
        "((3 + 4*x)*Sqrt[1 + 3*x + 2*x^2])/8 - ArcTanh[Sqrt[2 + 6*x + 4*x^2]/(1 + 2*x)]/(8*Sqrt[2])",
      ),
      (
        "Integrate[Sqrt[3-2x-x^2],x]",
        "((1 + x)*Sqrt[3 - 2*x - x^2])/2 - 4*ArcTan[Sqrt[3 - 2*x - x^2]/(3 + x)]",
      ),
      (
        "Integrate[Sqrt[1+x-x^2],x]",
        "((-1 + 2*x)*Sqrt[1 + x - x^2])/4 + (5*ArcTan[x/(-1 + Sqrt[1 + x - x^2])])/4",
      ),
      (
        "Integrate[x/Sqrt[x^2+x+1],x]",
        "Sqrt[1 + x + x^2] + Log[-1 - 2*x + 2*Sqrt[1 + x + x^2]]/2",
      ),
      (
        "Integrate[x/Sqrt[1-x-x^2],x]",
        "-Sqrt[1 - x - x^2] - ArcTan[x/(-1 + Sqrt[1 - x - x^2])]",
      ),
      (
        "Integrate[x^2/Sqrt[x^2+1],x]",
        "(x*Sqrt[1 + x^2])/2 - ArcTanh[x/Sqrt[1 + x^2]]/2",
      ),
      (
        "Integrate[x^2/Sqrt[x^2-1],x]",
        "(x*Sqrt[-1 + x^2] + ArcTanh[x/Sqrt[-1 + x^2]])/2",
      ),
      (
        "Integrate[x^2/Sqrt[4-x^2],x]",
        "-1/2*(x*Sqrt[4 - x^2]) + 2*ArcTan[x/Sqrt[4 - x^2]]",
      ),
      (
        "Integrate[x^2 Sqrt[1-x^2],x]",
        "(x*Sqrt[1 - x^2]*(-1 + 2*x^2) + ArcTan[x/Sqrt[1 - x^2]])/8",
      ),
      (
        "Integrate[x^2 Sqrt[1+x^2],x]",
        "(Sqrt[1 + x^2]*(x + 2*x^3))/8 - ArcTanh[x/Sqrt[1 + x^2]]/8",
      ),
      (
        "Integrate[x Sqrt[1+x+x^2],x]",
        "(Sqrt[1 + x + x^2]*(5 + 2*x + 8*x^2))/24 + (3*Log[-1 - 2*x + 2*Sqrt[1 + x + x^2]])/16",
      ),
      (
        "Integrate[(1+x^2)^(3/2),x]",
        "(x*Sqrt[1 + x^2]*(5 + 2*x^2))/8 + (3*ArcTanh[x/Sqrt[1 + x^2]])/8",
      ),
      (
        "Integrate[Sqrt[x^2-1],{x,1,2}]",
        "Sqrt[3] - (I/4)*Pi - ArcTanh[2/Sqrt[3]]/2",
      ),
      ("Integrate[1/Sqrt[x^2-1],{x,1,2}]", "Log[2 + Sqrt[3]]"),
      ("Integrate[1/Sqrt[x-x^2],{x,0,1}]", "Pi"),
      (
        "Integrate[(2x+3)/Sqrt[x^2+x+1],x]",
        "2*Sqrt[1 + x + x^2] - 2*Log[-1 - 2*x + 2*Sqrt[1 + x + x^2]]",
      ),
      (
        "Integrate[3 Sqrt[x^2+1],x]",
        "(3*(x*Sqrt[1 + x^2] + ArcSinh[x]))/2",
      ),
      (
        "Integrate[a Sqrt[x^2+1],x]",
        "(a*(x*Sqrt[1 + x^2] + ArcSinh[x]))/2",
      ),
      (
        "Integrate[x^4/Sqrt[1-x^2],x]",
        "-1/8*(x*Sqrt[1 - x^2]*(3 + 2*x^2)) + (3*ArcTan[x/Sqrt[1 - x^2]])/8",
      ),
      (
        "Integrate[x^2 Sqrt[x^2+x+1],x]",
        "(Sqrt[1 + x + x^2]*(-37 + 14*x + 8*x^2 + 48*x^3))/192 - (3*Log[-1 - 2*x + 2*Sqrt[1 + x + x^2]])/128",
      ),
      (
        "Integrate[x^4/Sqrt[1+x^2],x]",
        "(x*Sqrt[1 + x^2]*(-3 + 2*x^2))/8 + (3*ArcTanh[x/Sqrt[1 + x^2]])/8",
      ),
      (
        "Integrate[x^2 Sqrt[x^2-1],x]",
        "(x*Sqrt[-1 + x^2]*(-1 + 2*x^2))/8 - ArcTanh[x/Sqrt[-1 + x^2]]/8",
      ),
      (
        "Integrate[x^2 Sqrt[x^2+4],x]",
        "(x*(2 + x^2)*Sqrt[4 + x^2])/4 - 2*ArcTanh[x/Sqrt[4 + x^2]]",
      ),
      (
        "Integrate[x^4 Sqrt[1+x^2],x]",
        "(x*Sqrt[1 + x^2]*(-3 + 2*x^2 + 8*x^4))/48 + ArcTanh[x/Sqrt[1 + x^2]]/16",
      ),
      (
        "Integrate[(x^2-1)^(3/2),x]",
        "(x*Sqrt[-1 + x^2]*(-5 + 2*x^2))/8 + (3*ArcTanh[x/Sqrt[-1 + x^2]])/8",
      ),
      (
        "Integrate[(x^2+4)^(3/2),x]",
        "(x*Sqrt[4 + x^2]*(10 + x^2))/4 + 6*ArcTanh[x/Sqrt[4 + x^2]]",
      ),
      (
        "Integrate[(1+x^2)^(5/2),x]",
        "(x*Sqrt[1 + x^2]*(33 + 26*x^2 + 8*x^4))/48 + (5*ArcTanh[x/Sqrt[1 + x^2]])/16",
      ),
      (
        "Integrate[Sqrt[x^2-4],{x,2,3}]",
        "(3*Sqrt[5])/2 - I*Pi - 2*ArcTanh[3/Sqrt[5]]",
      ),
      ("Integrate[1/Sqrt[3-2x-x^2],{x,-3,1}]", "Pi"),
      (
        "Integrate[Sqrt[r^2-x^2],{x,-r,r},Assumptions->r>0]",
        "(Pi*r^2)/2",
      ),
    ]);
  }

  #[test]
  fn powers_of_powers_in_products() {
    same(&[
      ("a*Sqrt[a^2]", "a*Sqrt[a^2]"),
      ("a (a^2)^(1/3)", "a*(a^2)^(1/3)"),
      ("x^2 Sqrt[x^2]", "(x^2)^(3/2)"),
      ("x Sqrt[x^4]", "x*Sqrt[x^4]"),
      ("x Sqrt[2 x^2]", "Sqrt[2]*x*Sqrt[x^2]"),
      ("a Sqrt[a^2] Pi", "a*Sqrt[a^2]*Pi"),
      ("Sqrt[a^2] a b", "a*Sqrt[a^2]*b"),
      ("x (x^y)^z", "x*(x^y)^z"),
      ("x^2 (x^2)^(1/3)", "(x^2)^(4/3)"),
      ("x^2 (x^2)^a", "(x^2)^(1 + a)"),
      ("x^2/Sqrt[x^2]", "Sqrt[x^2]"),
      ("x^-2 Sqrt[x^2]", "1/Sqrt[x^2]"),
      ("x^3 (x^3)^(1/2) y", "(x^3)^(3/2)*y"),
      ("x^2 y^2 Sqrt[x^2]", "(x^2)^(3/2)*y^2"),
      ("x^4 Sqrt[x^4]", "(x^4)^(3/2)"),
      ("(2x^2)^a x", "2^a*x*(x^2)^a"),
      ("(x^2)^a 2 x", "2*x*(x^2)^a"),
      ("Sin[x]^2 Sqrt[Sin[x]^2]", "(Sin[x]^2)^(3/2)"),
      ("x^2 (x^2)^(-1/2) y", "Sqrt[x^2]*y"),
    ]);
  }

  #[test]
  fn series_at_singular_points() {
    same(&[
      (
        "Series[Log[x],{x,0,2}]",
        "SeriesData[x, 0, {Log[x]}, 0, 3, 1]",
      ),
      (
        "Series[Log[2x],{x,0,2}]",
        "SeriesData[x, 0, {Log[2] + Log[x]}, 0, 3, 1]",
      ),
      (
        "Series[Log[x^2],{x,0,2}]",
        "SeriesData[x, 0, {Log[x^2]}, 0, 3, 1]",
      ),
      (
        "Series[Log[x+x^2],{x,0,3}]",
        "SeriesData[x, 0, {Log[x], 1, -1/2, 1/3}, 0, 4, 1]",
      ),
      (
        "Series[Log[Sin[x]],{x,0,4}]",
        "SeriesData[x, 0, {Log[x], 0, -1/6, 0, -1/180}, 0, 5, 1]",
      ),
      (
        "Series[Log[Tan[x]],{x,0,3}]",
        "SeriesData[x, 0, {Log[x], 0, 1/3}, 0, 4, 1]",
      ),
      (
        "Series[x Log[x],{x,0,3}]",
        "SeriesData[x, 0, {Log[x]}, 1, 4, 1]",
      ),
      (
        "Series[Log[x]^2,{x,0,2}]",
        "SeriesData[x, 0, {Log[x]^2}, 0, 3, 1]",
      ),
      (
        "Series[Log[x]/(1-x),{x,0,2}]",
        "SeriesData[x, 0, {Log[x], Log[x], Log[x]}, 0, 3, 1]",
      ),
      (
        "Series[Log[x] Sin[x],{x,0,4}]",
        "SeriesData[x, 0, {Log[x], 0, -1/6*Log[x]}, 1, 5, 1]",
      ),
      (
        "Series[Log[1-Cos[x]],{x,0,3}]",
        "SeriesData[x, 0, {Log[x^2/2], 0, -1/12}, 0, 4, 1]",
      ),
      (
        "Series[Log[E^x-1],{x,0,3}]",
        "SeriesData[x, 0, {Log[x], 1/2, 1/24}, 0, 4, 1]",
      ),
      (
        "Series[Log[(1+x)/x],{x,0,2}]",
        "SeriesData[x, 0, {Log[x^(-1)], 1, -1/2}, 0, 3, 1]",
      ),
      (
        "Series[Log[x-1],{x,1,2}]",
        "SeriesData[x, 1, {Log[-1 + x]}, 0, 3, 1]",
      ),
      (
        "Series[Log[1+x],{x,Infinity,3}]",
        "SeriesData[x, Infinity, {Log[x], 1, -1/2, 1/3}, 0, 4, 1]",
      ),
      (
        "Series[Log[x^2+1],{x,Infinity,3}]",
        "SeriesData[x, Infinity, {2*Log[x], 0, 1}, 0, 4, 1]",
      ),
      (
        "Series[Log[Log[x]],{x,0,2}]",
        "SeriesData[x, 0, {Log[Log[x]]}, 0, 3, 1]",
      ),
      (
        "Series[x^x,{x,0,3}]",
        "SeriesData[x, 0, {1, Log[x], Log[x]^2/2, Log[x]^3/6}, 0, 4, 1]",
      ),
      (
        "Series[x^(2x),{x,0,2}]",
        "SeriesData[x, 0, {1, 2*Log[x], 2*Log[x]^2}, 0, 3, 1]",
      ),
      (
        "Series[(1+x)^(1/x),{x,0,3}]",
        "SeriesData[x, 0, {E, -1/2*E, (11*E)/24, (-7*E)/16}, 0, 4, 1]",
      ),
      (
        "Series[Cos[x]^(1/x^2),{x,0,2}]",
        "SeriesData[x, 0, {1/Sqrt[E], 0, -1/12*1/Sqrt[E]}, 0, 3, 1]",
      ),
      (
        "Series[(Sin[x]/x)^(1/x^2),{x,0,2}]",
        "SeriesData[x, 0, {E^(-1/6), 0, -1/180*1/E^(1/6)}, 0, 3, 1]",
      ),
      (
        "Series[Sqrt[Sin[x]],{x,0,3}]",
        "SeriesData[x, 0, {1, 0, 0, 0, -1/12}, 1, 7, 2]",
      ),
      (
        "Series[Sqrt[x+x^2],{x,0,3}]",
        "SeriesData[x, 0, {1, 0, 1/2, 0, -1/8}, 1, 7, 2]",
      ),
      (
        "Series[Sqrt[x^2+x^3],{x,0,3}]",
        "SeriesData[x, 0, {Sqrt[x^2]/x, Sqrt[x^2]/(2*x), -1/8*Sqrt[x^2]/x}, 1, 4, 1]",
      ),
      (
        "Series[Sqrt[1-Cos[x]],{x,0,3}]",
        "SeriesData[x, 0, {Sqrt[x^2]/(Sqrt[2]*x), 0, -1/24*Sqrt[x^2]/(Sqrt[2]*x)}, 1, 4, 1]",
      ),
      (
        "Series[Sqrt[Tan[x]],{x,0,3}]",
        "SeriesData[x, 0, {1, 0, 0, 0, 1/6}, 1, 7, 2]",
      ),
      (
        "Series[1/Sqrt[Sin[x]],{x,0,2}]",
        "SeriesData[x, 0, {1, 0, 0, 0, 1/12}, -1, 5, 2]",
      ),
      (
        "Series[(x-x^2)^(1/3),{x,0,2}]",
        "SeriesData[x, 0, {1, 0, 0, -1/3}, 1, 7, 3]",
      ),
      (
        "Series[Sin[x]^(1/3),{x,0,2}]",
        "SeriesData[x, 0, {1}, 1, 7, 3]",
      ),
      (
        "Series[Sin[Sqrt[x]],{x,0,2}]",
        "SeriesData[x, 0, {1, 0, -1/6}, 1, 5, 2]",
      ),
      (
        "Series[E^Sqrt[x],{x,0,2}]",
        "SeriesData[x, 0, {1, 1, 1/2, 1/6, 1/24}, 0, 5, 2]",
      ),
      (
        "Series[1/(1+Sqrt[x]),{x,0,2}]",
        "SeriesData[x, 0, {1, -1, 1, -1, 1}, 0, 5, 2]",
      ),
      (
        "Series[Log[1+Sqrt[x]],{x,0,2}]",
        "SeriesData[x, 0, {1, -1/2, 1/3, -1/4}, 1, 5, 2]",
      ),
      (
        "Series[Sqrt[x] Sin[x],{x,0,2}]",
        "SeriesData[x, 0, {1}, 3, 5, 2]",
      ),
      (
        "Series[Cos[Sqrt[x]],{x,0,2}]",
        "SeriesData[x, 0, {1, 0, -1/2, 0, 1/24}, 0, 6, 2]",
      ),
      (
        "Series[Sin[Sqrt[x]]/Sqrt[x],{x,0,2}]",
        "SeriesData[x, 0, {1, 0, -1/6, 0, 1/120}, 0, 5, 2]",
      ),
      (
        "Series[Tan[x],{x,Pi/2,3}]",
        "SeriesData[x, Pi/2, {-1, 0, 1/3, 0, 1/45}, -1, 4, 1]",
      ),
      (
        "Series[Cot[x],{x,Pi,3}]",
        "SeriesData[x, Pi, {1, 0, -1/3, 0, -1/45}, -1, 4, 1]",
      ),
      (
        "Series[Sec[x],{x,Pi/2,3}]",
        "SeriesData[x, Pi/2, {-1, 0, -1/6, 0, -7/360}, -1, 4, 1]",
      ),
      (
        "Series[Csc[x],{x,Pi,2}]",
        "SeriesData[x, Pi, {-1, 0, -1/6}, -1, 3, 1]",
      ),
      (
        "Series[1/Sin[x]^2,{x,Pi,2}]",
        "SeriesData[x, Pi, {1, 0, 1/3, 0, 1/15}, -2, 3, 1]",
      ),
      (
        "Series[Coth[x],{x,0,3}]",
        "SeriesData[x, 0, {1, 0, 1/3, 0, -1/45}, -1, 4, 1]",
      ),
      (
        "Series[ArcTan[x],{x,Infinity,3}]",
        "SeriesData[x, Infinity, {Pi/2, -1, 0, 1/3}, 0, 4, 1]",
      ),
      (
        "Series[ArcCot[x],{x,Infinity,3}]",
        "SeriesData[x, Infinity, {1, 0, -1/3}, 1, 4, 1]",
      ),
      (
        "Series[(1+1/x)^x,{x,Infinity,3}]",
        "SeriesData[x, Infinity, {E, -1/2*E, (11*E)/24, (-7*E)/16}, 0, 4, 1]",
      ),
      (
        "Series[x^(1/x),{x,Infinity,2}]",
        "SeriesData[x, Infinity, {1, Log[x], Log[x]^2/2}, 0, 3, 1]",
      ),
      (
        "Series[Tanh[x],{x,Infinity,2}]",
        "Tanh[SeriesData[x, Infinity, {1}, -1, 3, 1]]",
      ),
      (
        "Series[E^-x,{x,Infinity,2}]",
        "E^SeriesData[x, Infinity, {-1}, -1, 3, 1]",
      ),
      (
        "Series[ArcSin[x],{x,1,2}]",
        "SeriesData[x, 1, {Pi/2, -((Sqrt[2]*Sqrt[1 - x])/Sqrt[-1 + x]), 0, Sqrt[1 - x]/(6*Sqrt[2]*Sqrt[-1 + x])}, 0, 5, 2]",
      ),
      (
        "Series[ArcCos[x],{x,1,1}]",
        "SeriesData[x, 1, {(Sqrt[2]*Sqrt[1 - x])/Sqrt[-1 + x]}, 1, 3, 2]",
      ),
      (
        "Series[ArcSin[Sqrt[x]],{x,0,2}]",
        "SeriesData[x, 0, {1, 0, 1/6}, 1, 5, 2]",
      ),
      (
        "Series[ArcCosh[x],{x,1,1}]",
        "SeriesData[x, 1, {Sqrt[2]}, 1, 3, 2]",
      ),
      ("Series[x^a,{x,0,2}]", "x^a"),
      (
        "Series[x^a (1+x),{x,0,2}]",
        "x^a*SeriesData[x, 0, {1, 1}, 0, 3, 1]",
      ),
      (
        "Series[x^a Sin[x],{x,0,3}]",
        "x^a*SeriesData[x, 0, {1, 0, -1/6}, 1, 4, 1]",
      ),
      (
        "Series[Sin[x]^a,{x,0,3}]",
        "x^a*SeriesData[x, 0, {1, 0, -1/6*a}, 0, 4, 1]",
      ),
      (
        "Series[(1+x)^a/x,{x,0,2}]",
        "SeriesData[x, 0, {1, a, ((-1 + a)*a)/2, (a*(2 - 3*a + a^2))/6}, -1, 3, 1]",
      ),
      (
        "Series[Gamma[x],{x,0,2}]",
        "SeriesData[x, 0, {1, -EulerGamma, (6*EulerGamma^2 + Pi^2)/12, (-2*EulerGamma^3 - EulerGamma*Pi^2 + 2*PolyGamma[2, 1])/12}, -1, 3, 1]",
      ),
      (
        "Series[Gamma[x],{x,-1,1}]",
        "SeriesData[x, -1, {-1, -1 + EulerGamma, (-12 + 12*EulerGamma - 6*EulerGamma^2 - Pi^2)/12}, -1, 2, 1]",
      ),
      (
        "Series[PolyGamma[0,x],{x,0,1}]",
        "SeriesData[x, 0, {-1, -EulerGamma, Pi^2/6}, -1, 2, 1]",
      ),
      (
        "Series[x^2 Sin[1/x],{x,0,3}]",
        "SeriesData[x, 0, {1}, 2, 4, 1]*Sin[SeriesData[x, 0, {1}, -1, 4, 1]]",
      ),
      (
        "Series[E^(1/x),{x,0,2}]",
        "E^SeriesData[x, 0, {1}, -1, 3, 1]",
      ),
      (
        "Series[(1+x)^n,{x,0,4}]",
        "SeriesData[x, 0, {1, n, ((-1 + n)*n)/2, (n*(2 - 3*n + n^2))/6, (n*(-6 + 11*n - 6*n^2 + n^3))/24}, 0, 5, 1]",
      ),
      (
        "Series[(1+a x)^n,{x,0,3}]",
        "SeriesData[x, 0, {1, a*n, (a^2*(-1 + n)*n)/2, (a^3*n*(2 - 3*n + n^2))/6}, 0, 4, 1]",
      ),
      (
        "Series[(1+x)^(n+1),{x,0,3}]",
        "SeriesData[x, 0, {1, 1 + n, (n*(1 + n))/2, (n*(-1 + n^2))/6}, 0, 4, 1]",
      ),
      (
        "Series[(a+x)^n,{x,0,3}]",
        "SeriesData[x, 0, {a^n, a^(-1 + n)*n, (a^(-2 + n)*(-1 + n)*n)/2, (a^(-3 + n)*n*(2 - 3*n + n^2))/6}, 0, 4, 1]",
      ),
      (
        "Series[1/(a+x)^n,{x,0,3}]",
        "SeriesData[x, 0, {a^(-n), -(a^(-1 - n)*n), (a^(-2 - n)*n*(1 + n))/2, -1/6*(a^(-3 - n)*n*(2 + 3*n + n^2))}, 0, 4, 1]",
      ),
      (
        "Series[(1-x)^(-n),{x,0,3}]",
        "SeriesData[x, 0, {1, n, (n*(1 + n))/2, (n*(2 + 3*n + n^2))/6}, 0, 4, 1]",
      ),
      (
        "Series[Gamma[1+x],{x,0,3}]",
        "SeriesData[x, 0, {1, -EulerGamma, (6*EulerGamma^2 + Pi^2)/12, (-2*EulerGamma^3 - EulerGamma*Pi^2 + 2*PolyGamma[2, 1])/12}, 0, 4, 1]",
      ),
      (
        "Series[Gamma[x],{x,1,3}]",
        "SeriesData[x, 1, {1, -EulerGamma, (6*EulerGamma^2 + Pi^2)/12, (-2*EulerGamma^3 - EulerGamma*Pi^2 + 2*PolyGamma[2, 1])/12}, 0, 4, 1]",
      ),
      (
        "Series[Cosh[Sqrt[x]],{x,0,2}]",
        "SeriesData[x, 0, {1, 0, 1/2, 0, 1/24}, 0, 6, 2]",
      ),
      (
        "Series[Cos[x^(1/3)],{x,0,2}]",
        "SeriesData[x, 0, {1, 0, -1/2, 0, 1/24, 0, -1/720}, 0, 8, 3]",
      ),
      (
        "Series[1+Cos[Sqrt[x]],{x,0,2}]",
        "SeriesData[x, 0, {2, 0, -1/2, 0, 1/24}, 0, 6, 2]",
      ),
      (
        "Series[Sqrt[a x+x^2],{x,0,2}]",
        "SeriesData[x, 0, {Sqrt[a*x]/Sqrt[x], 0, Sqrt[a*x]/(2*a*Sqrt[x])}, 1, 5, 2]",
      ),
      (
        "Series[Sqrt[-x],{x,0,2}]",
        "SeriesData[x, 0, {Sqrt[-x]/Sqrt[x]}, 1, 5, 2]",
      ),
      (
        "Series[Sqrt[x^3+x^4],{x,0,4}]",
        "SeriesData[x, 0, {Sqrt[x^3]/x^(3/2), 0, Sqrt[x^3]/(2*x^(3/2)), 0, -1/8*Sqrt[x^3]/x^(3/2)}, 3, 9, 2]",
      ),
      (
        "Series[(x^3+x^4)^(1/3),{x,0,4}]",
        "SeriesData[x, 0, {(x^3)^(1/3)/x, (x^3)^(1/3)/(3*x), -1/9*(x^3)^(1/3)/x, (5*(x^3)^(1/3))/(81*x)}, 1, 5, 1]",
      ),
      (
        "Series[Sqrt[1/x+1],{x,0,2}]",
        "SeriesData[x, 0, {Sqrt[x^(-1)]*Sqrt[x], 0, (Sqrt[x^(-1)]*Sqrt[x])/2, 0, -1/8*(Sqrt[x^(-1)]*Sqrt[x])}, -1, 5, 2]",
      ),
      (
        "Series[Log[a x],{x,0,2}]",
        "SeriesData[x, 0, {Log[a*x]}, 0, 3, 1]",
      ),
      (
        "Series[Log[-x],{x,0,2}]",
        "SeriesData[x, 0, {Log[-x]}, 0, 3, 1]",
      ),
      (
        "Series[Log[2 x+1],{x,Infinity,2}]",
        "SeriesData[x, Infinity, {Log[2] + Log[x], 1/2, -1/8}, 0, 3, 1]",
      ),
      (
        "Series[E^(2x),{x,Infinity,2}]",
        "E^SeriesData[x, Infinity, {2}, -1, 3, 1]",
      ),
      (
        "Series[E^(x) x^2,{x,Infinity,2}]",
        "E^SeriesData[x, Infinity, {1}, -1, 3, 1]*SeriesData[x, Infinity, {1}, -2, 3, 1]",
      ),
      (
        "Series[Sin[x],{x,Infinity,2}]",
        "Sin[SeriesData[x, Infinity, {1}, -1, 3, 1]]",
      ),
      (
        "Series[Sin[x]/x,{x,Infinity,2}]",
        "SeriesData[x, Infinity, {1}, 1, 3, 1]*Sin[SeriesData[x, Infinity, {1}, -1, 3, 1]]",
      ),
      (
        "Series[ArcTan[x^2],{x,Infinity,5}]",
        "SeriesData[x, Infinity, {Pi/2, 0, -1}, 0, 6, 1]",
      ),
      (
        "Series[ArcTan[-x],{x,Infinity,3}]",
        "SeriesData[x, Infinity, {-1/2*Pi, 1, 0, -1/3}, 0, 4, 1]",
      ),
      (
        "Series[x ArcTan[x],{x,Infinity,3}]",
        "SeriesData[x, Infinity, {Pi/2, -1, 0, 1/3}, -1, 4, 1]",
      ),
      (
        "Series[ArcTan[x],{x,-Infinity,3}]",
        "SeriesData[x, -Infinity, {-1/2*Pi, -1, 0, 1/3}, 0, 4, 1]",
      ),
      (
        "Series[1/x,{x,-Infinity,3}]",
        "SeriesData[x, -Infinity, {1}, 1, 4, 1]",
      ),
      (
        "Series[Tan[x]^2,{x,Pi/2,2}]",
        "SeriesData[x, Pi/2, {1, 0, -2/3, 0, 1/15}, -2, 3, 1]",
      ),
      (
        "Series[Gamma[x]^2,{x,0,1}]",
        "SeriesData[x, 0, {1, -2*EulerGamma, (12*EulerGamma^2 + Pi^2)/6, (-4*EulerGamma^3 - EulerGamma*Pi^2 + PolyGamma[2, 1])/3}, -2, 2, 1]",
      ),
      (
        "Series[PolyGamma[1,x],{x,0,1}]",
        "SeriesData[x, 0, {1, 0, Pi^2/6, PolyGamma[2, 1]}, -2, 2, 1]",
      ),
      (
        "Series[Zeta[1+x],{x,0,2}]",
        "SeriesData[x, 0, {1, EulerGamma, -StieltjesGamma[1], StieltjesGamma[2]/2}, -1, 3, 1]",
      ),
      (
        "Series[E^(x Log[x]),{x,0,2}]",
        "SeriesData[x, 0, {1, Log[x], Log[x]^2/2}, 0, 3, 1]",
      ),
      (
        "Series[x^(x^2),{x,0,4}]",
        "SeriesData[x, 0, {1, 0, Log[x], 0, Log[x]^2/2}, 0, 5, 1]",
      ),
      (
        "Series[x^(1/(x-1)),{x,1,2}]",
        "SeriesData[x, 1, {E, -1/2*E, (11*E)/24}, 0, 3, 1]",
      ),
      (
        "Series[Sqrt[x] Log[x],{x,0,2}]",
        "SeriesData[x, 0, {Log[x]}, 1, 5, 2]",
      ),
      (
        "Series[Sqrt[x+y^2],{x,0,2},{y,0,2}]",
        "SeriesData[x, 0, {SeriesData[y, 0, {Sqrt[y^2]/y}, 1, 3, 1], SeriesData[y, 0, {y/(2*Sqrt[y^2])}, -1, 3, 1], SeriesData[y, 0, {-1/8*Sqrt[y^2]/y}, -3, 3, 1]}, 0, 3, 1]",
      ),
      (
        "Normal[Series[Sqrt[Sin[x]],{x,0,3}]]",
        "Sqrt[x] - x^(5/2)/12",
      ),
      (
        "Series[Log[x+x^2],x->0]",
        "SeriesData[x, 0, {Log[x]}, 0, 1, 1]",
      ),
      (
        "Series[Sqrt[Sin[x]],x->0]",
        "SeriesData[x, 0, {1}, 1, 3, 2]",
      ),
      (
        "D[Series[Sqrt[Sin[x]],{x,0,3}],x]",
        "SeriesData[x, 0, {1/2, 0, 0, 0, -5/24}, -1, 5, 2]",
      ),
      (
        "Series[Sqrt[Sin[x]],{x,0,3}]^2",
        "SeriesData[x, 0, {1, 0, 0, 0, -1/6}, 2, 8, 2]",
      ),
      (
        "Series[x^x,{x,0,2}]",
        "SeriesData[x, 0, {1, Log[x], Log[x]^2/2}, 0, 3, 1]",
      ),
      (
        "Series[Cos[Sqrt[x]],{x,0,3}]",
        "SeriesData[x, 0, {1, 0, -1/2, 0, 1/24, 0, -1/720}, 0, 8, 2]",
      ),
      (
        "Series[Log[Sin[x]/x],{x,0,4}]",
        "SeriesData[x, 0, {-1/6, 0, -1/180}, 2, 5, 1]",
      ),
      (
        "Series[Tan[x],{x,Pi/2,2}]",
        "SeriesData[x, Pi/2, {-1, 0, 1/3}, -1, 3, 1]",
      ),
      (
        "Series[ArcSin[x],{x,1,1}]",
        "SeriesData[x, 1, {Pi/2, -((Sqrt[2]*Sqrt[1 - x])/Sqrt[-1 + x])}, 0, 3, 2]",
      ),
      (
        "Series[(1+1/x)^x,{x,Infinity,2}]",
        "SeriesData[x, Infinity, {E, -1/2*E, (11*E)/24}, 0, 3, 1]",
      ),
      (
        "Series[Sin[x]^x,{x,0,2}]",
        "SeriesData[x, 0, {1, Log[x], Log[x]^2/2}, 0, 3, 1]",
      ),
      (
        "Series[(1+x)^n,{x,0,3}]",
        "SeriesData[x, 0, {1, n, ((-1 + n)*n)/2, (n*(2 - 3*n + n^2))/6}, 0, 4, 1]",
      ),
    ]);
  }

  #[test]
  fn symbolic_sums_and_products() {
    same(&[
      ("Sum[1/(k(k+1)),{k,1,n}]", "1 - (1 + n)^(-1)"),
      (
        "Sum[1/(k(k+2)),{k,1,n}]",
        "3/4 - (3 + 2*n)/(2*(1 + n)*(2 + n))",
      ),
      ("Sum[1/((k+1)(k+2)),{k,1,n}]", "n/(4 + 2*n)"),
      ("Sum[1/((k+1)(k+2)),{k,0,n}]", "(1 + n)/(2 + n)"),
      ("Sum[1/((2k-1)(2k+1)),{k,1,n}]", "n/(1 + 2*n)"),
      ("Sum[1/(4k^2-1),{k,1,n}]", "n/(1 + 2*n)"),
      (
        "Sum[1/(k(k+1)(k+2)),{k,1,n}]",
        "1/4 - 1/(2*(1 + n)*(2 + n))",
      ),
      (
        "Sum[1/(k(k+3)),{k,1,n}]",
        "11/18 + (-(1 + n)^(-1) - (2 + n)^(-1) - (3 + n)^(-1))/3",
      ),
      ("Sum[(2k+1)/(k^2 (k+1)^2),{k,1,n}]", "1 - (1 + n)^(-2)"),
      ("Sum[k/(k+1),{k,1,n}]", "1 + n - HarmonicNumber[1 + n]"),
      (
        "Sum[1/(k^2(k+1)),{k,1,n}]",
        "-1 + (1 + n)^(-1) + HarmonicNumber[n, 2]",
      ),
      ("Sum[1/(k+a)/(k+a+1),{k,0,n}]", "a^(-1) - (1 + a + n)^(-1)"),
      ("Sum[1/(k(k+1)),{k,m,n}]", "m^(-1) - (1 + n)^(-1)"),
      ("Sum[1/(k(k+1)),{k,1,n-1}]", "(-1 + n)/n"),
      ("Sum[1/(k(k+1)),{k,1,2n}]", "(2*n)/(1 + 2*n)"),
      ("Sum[1/2^k,{k,0,n}]", "(-1 + 2^(1 + n))/2^n"),
      ("Sum[2^k,{k,1,n}]", "2*(-1 + 2^n)"),
      ("Sum[(1/3)^k,{k,0,n}]", "(-1 + 3^(1 + n))/(2*3^n)"),
      ("Sum[(-2)^k,{k,0,n}]", "(1 + (-1)^n*2^(1 + n))/3"),
      ("Sum[(-1/2)^k,{k,0,n}]", "(2 + (-1/2)^n)/3"),
      ("Sum[2^(k+1),{k,0,n}]", "-2 + 2^(2 + n)"),
      ("Sum[5 2^-k,{k,1,n}]", "(5*(-1 + 2^n))/2^n"),
      ("Sum[k 2^k,{k,1,n}]", "2 + 2^(1 + n)*(-1 + n)"),
      ("Sum[k 2^k,{k,0,n}]", "2 + 2^(1 + n)*(-1 + n)"),
      ("Sum[k/2^k,{k,1,n}]", "2 - (2 + n)/2^n"),
      ("Sum[k 3^k,{k,1,n}]", "(3*(1 + 3^n*(-1 + 2*n)))/4"),
      ("Sum[k (1/3)^k,{k,1,n}]", "3/4 - (3 + 2*n)/(4*3^n)"),
      ("Sum[(k+1) 2^k,{k,0,n}]", "1 + 2^(1 + n)*n"),
      (
        "Sum[k x^k,{k,0,n}]",
        "(x + (-1 + n*(-1 + x))*x^(1 + n))/(-1 + x)^2",
      ),
      ("Sum[x^k,{k,1,n}]", "(x*(-1 + x^n))/(-1 + x)"),
      ("Sum[(-1)^k,{k,0,n}]", "(1 + (-1)^n)/2"),
      ("Sum[(-1)^k,{k,1,n}]", "(-1 + (-1)^n)/2"),
      ("Sum[(-1)^k k,{k,1,n}]", "(-1 + (-1)^n*(1 + 2*n))/4"),
      (
        "Sum[(-1)^k k^2,{k,1,n}]",
        "-AlternatingHarmonicNumber[n, -2]",
      ),
      ("Sum[(-1)^(k+1) k,{k,1,n}]", "(1 - (-1)^n*(1 + 2*n))/4"),
      (
        "Sum[Sin[k x],{k,1,n}]",
        "Csc[x/2]*Sin[(n*x)/2]*Sin[((1 + n)*x)/2]",
      ),
      (
        "Sum[Sin[k x],{k,0,n}]",
        "Csc[x/2]*Sin[(n*x)/2]*Sin[((1 + n)*x)/2]",
      ),
      (
        "Sum[Cos[k x],{k,0,n}]",
        "Cos[(n*x)/2]*Csc[x/2]*Sin[((1 + n)*x)/2]",
      ),
      (
        "Sum[Cos[k x],{k,1,n}]",
        "Cos[((1 + n)*x)/2]*Csc[x/2]*Sin[(n*x)/2]",
      ),
      (
        "Sum[Sin[k],{k,1,n}]",
        "(Cot[1/2] - Cos[n]*Cot[1/2] + Sin[n])/2",
      ),
      ("Sum[Cos[k],{k,0,n}]", "(1 + Cos[n] + Cot[1/2]*Sin[n])/2"),
      ("Sum[Sin[2k x],{k,1,n}]", "Csc[x]*Sin[n*x]*Sin[x + n*x]"),
      ("Sum[Sin[(2k-1) x],{k,1,n}]", "Csc[x]*Sin[n*x]^2"),
      (
        "Sum[Sin[k x]^2,{k,1,n}]",
        "(1 + 2*n - Csc[x]*Sin[x + 2*n*x])/4",
      ),
      ("Sum[1/(k^2+1),{k,1,Infinity}]", "(-1 + Pi*Coth[Pi])/2"),
      ("Sum[1/(k^2+1),{k,0,Infinity}]", "(1 + Pi*Coth[Pi])/2"),
      ("Sum[1/(k^2+4),{k,1,Infinity}]", "(-1 + 2*Pi*Coth[2*Pi])/8"),
      (
        "Sum[1/(k^2+a^2),{k,1,Infinity}]",
        "(-1 + a*Pi*Coth[a*Pi])/(2*a^2)",
      ),
      (
        "Sum[1/(k^2-a^2),{k,1,Infinity}]",
        "(1 - a*Pi*Cot[a*Pi])/(2*a^2)",
      ),
      ("Sum[1/(4k^2+1),{k,1,Infinity}]", "(-2 + Pi*Coth[Pi/2])/4"),
      (
        "Sum[1/(k^2+2),{k,1,Infinity}]",
        "(-1 + Sqrt[2]*Pi*Coth[Sqrt[2]*Pi])/4",
      ),
      ("Sum[1/(k^2+1),{k,-Infinity,Infinity}]", "Pi*Coth[Pi]"),
      ("Sum[(-1)^k/(k^2+1),{k,0,Infinity}]", "(1 + Pi*Csch[Pi])/2"),
      ("Sum[1/(3k+1)/(3k+2),{k,0,Infinity}]", "Pi/(3*Sqrt[3])"),
      ("Sum[1/(k(2k+1)),{k,1,Infinity}]", "2 - 2*Log[2]"),
      ("Sum[k k!,{k,1,n}]", "-1 + (1 + n)!"),
      ("Sum[k/(k+1)!,{k,1,n}]", "1 - (1 + n)!^(-1)"),
      ("Sum[Log[k],{k,1,n}]", "Log[Pochhammer[1, n]]"),
      ("Sum[Binomial[k,2],{k,2,n}]", "((-1 + n)*n*(1 + n))/6"),
      ("Sum[Binomial[k,m],{k,m,n}]", "Binomial[1 + n, 1 + m]"),
      ("Sum[x^k/k!,{k,0,n}]", "(E^x*Gamma[1 + n, x])/n!"),
      ("Product[x+k,{k,0,n}]", "x*Pochhammer[1 + x, n]"),
      ("Product[x+k,{k,0,n-1}]", "x*Pochhammer[1 + x, -1 + n]"),
      ("Product[2k-1,{k,1,n}]", "(2^n*Gamma[1/2 + n])/Sqrt[Pi]"),
      ("Product[3k+1,{k,0,n}]", "(3^n*Gamma[4/3 + n])/Gamma[4/3]"),
      ("Product[k(k+1),{k,1,n}]", "Gamma[1 + n]*Gamma[2 + n]"),
      ("Product[1-x^2/k^2,{k,1,Infinity}]", "Sin[Pi*x]/(Pi*x)"),
      ("Product[1+x^2/k^2,{k,1,Infinity}]", "Sinh[Pi*x]/(Pi*x)"),
      ("Product[1-1/(4k^2),{k,1,Infinity}]", "2/Pi"),
      ("Product[4k^2/(4k^2-1),{k,1,Infinity}]", "Pi/2"),
      (
        "Product[1-1/(2k)^2,{k,1,n}]",
        "(2*Gamma[1/2 + n]*Gamma[3/2 + n])/(Pi*Gamma[1 + n]^2)",
      ),
      ("Product[E^(1/2^k),{k,1,Infinity}]", "E"),
      ("Product[2^k,{k,0,n}]", "2^((n*(1 + n))/2)"),
      ("Product[2^(1/2^k),{k,1,Infinity}]", "2"),
      ("Product[k^k,{k,1,n}]", "Hyperfactorial[n]"),
      ("Sum[5^k,{k,1,n}]", "(5*(-1 + 5^n))/4"),
      ("Sum[4^k,{k,1,n}]", "(4*(-1 + 4^n))/3"),
      ("Sum[3^k,{k,1,n}]", "(3*(-1 + 3^n))/2"),
      ("Sum[3^k,{k,2,n}]", "(3*(-3 + 3^n))/2"),
      ("Sum[2^k,{k,2,n}]", "2*(-2 + 2^n)"),
      ("Sum[2^k,{k,m,n}]", "-2^m + 2^(1 + n)"),
      ("Sum[2^k,{k,1,n-1}]", "-2 + 2^n"),
      ("Sum[(1/2)^k,{k,0,n-1}]", "2^(1 - n)*(-1 + 2^n)"),
      ("Sum[1/3^k,{k,1,n}]", "(-1 + 3^n)/(2*3^n)"),
      ("Sum[1/5^k,{k,1,n}]", "(-1 + 5^n)/(4*5^n)"),
      ("Sum[1/5^k,{k,0,n}]", "(-1 + 5^(1 + n))/(4*5^n)"),
      ("Sum[(-3)^k,{k,0,n}]", "(1 + (-1)^n*3^(1 + n))/4"),
      ("Sum[(-2)^k,{k,1,n}]", "(2*(-1 + (-2)^n))/3"),
      ("Sum[(-1/3)^k,{k,0,n}]", "(3 + (-1/3)^n)/4"),
      ("Sum[2^(k-1),{k,1,n}]", "-1 + 2^n"),
      ("Sum[2^(2k+1),{k,0,n}]", "(2*(-1 + 4^(1 + n)))/3"),
      ("Sum[7 3^k,{k,1,n}]", "(21*(-1 + 3^n))/2"),
      ("Sum[a r^k,{k,1,n}]", "(a*r*(-1 + r^n))/(-1 + r)"),
      ("Sum[a r^(k-1),{k,1,n}]", "(a*(-1 + r^n))/(-1 + r)"),
      ("Sum[r^k,{k,m,n}]", "(-r^m + r^(1 + n))/(-1 + r)"),
      ("Sum[1/r^k,{k,0,n}]", "(-1 + r^(1 + n))/((-1 + r)*r^n)"),
      ("Sum[E^k,{k,1,n}]", "(E*(-1 + E^n))/(-1 + E)"),
      ("Sum[E^-k,{k,0,n}]", "(-1 + E^(1 + n))/((-1 + E)*E^n)"),
      ("Sum[2^k+3^k,{k,0,n}]", "(-3 + 2^(2 + n) + 3^(1 + n))/2"),
      ("Sum[2^k+k,{k,1,n}]", "(-4 + 2^(2 + n) + n + n^2)/2"),
      ("Sum[2^k-1,{k,1,n}]", "2*(-1 + 2^n) - n"),
      ("Sum[2^k+1,{k,0,n}]", "2^(1 + n) + n"),
      ("Sum[k+1/k,{k,1,n}]", "(n*(1 + n))/2 + HarmonicNumber[n]"),
      ("Sum[k 4^k,{k,1,n}]", "(4*(1 + 4^n*(-1 + 3*n)))/9"),
      ("Sum[k 5^k,{k,0,n}]", "(5*(1 + 5^n*(-1 + 4*n)))/16"),
      ("Sum[k (-2)^k,{k,1,n}]", "(2*(-1 + (-2)^n*(1 + 3*n)))/9"),
      ("Sum[(2k+1) 3^k,{k,0,n}]", "1 + 3^(1 + n)*n"),
      ("Sum[(2k-1) 2^k,{k,1,n}]", "6 + 2^(1 + n)*(-3 + 2*n)"),
      ("Sum[k 2^(k-1),{k,1,n}]", "1 + 2^n*(-1 + n)"),
      ("Sum[k/3^k,{k,0,n}]", "3/4 - (3 + 2*n)/(4*3^n)"),
      ("Sum[k/2^k,{k,0,n}]", "2 - (2 + n)/2^n"),
      ("Sum[(k+1)/2^k,{k,0,n}]", "4 - (3 + n)/2^n"),
      (
        "Sum[k E^k,{k,1,n}]",
        "(E + E^(1 + n)*(-1 + (-1 + E)*n))/(-1 + E)^2",
      ),
      ("Sum[(-1)^k (2k+1),{k,0,n}]", "(-1)^n*(1 + n)"),
      ("Sum[(-1)^k,{k,m,n}]", "((-1)^m + (-1)^n)/2"),
      ("Sum[(-1)^k,{k,2,n}]", "(1 + (-1)^n)/2"),
      ("Sum[(-1)^(k+1),{k,1,n}]", "(1 + (-1)^(1 + n))/2"),
      ("Sum[(-1)^k k,{k,0,n}]", "(-1 + (-1)^n*(1 + 2*n))/4"),
      ("Sum[(-1)^k/k,{k,1,n}]", "-AlternatingHarmonicNumber[n]"),
      (
        "Sum[Cos[a k],{k,1,n}]",
        "Cos[(a*(1 + n))/2]*Csc[a/2]*Sin[(a*n)/2]",
      ),
      (
        "Sum[Sin[a k+b],{k,1,n}]",
        "Csc[a/2]*Sin[(a*n)/2]*Sin[(a + 2*b + a*n)/2]",
      ),
      (
        "Sum[Cos[a k+b],{k,0,n}]",
        "Cos[(2*b + a*n)/2]*Csc[a/2]*Sin[(a*(1 + n))/2]",
      ),
      ("Sum[Sin[2 k],{k,1,n}]", "Csc[1]*Sin[n]*Sin[1 + n]"),
      ("Sum[Cos[k],{k,1,n}]", "(-1 + Cos[n] + Cot[1/2]*Sin[n])/2"),
      ("Sum[Sin[k Pi/n],{k,1,n-1}]", "Cot[Pi/(2*n)]"),
      ("Sum[Cos[2 Pi k/n],{k,0,n-1}]", "0"),
      (
        "Sum[Cos[k x]^2,{k,0,n}]",
        "(3 + 2*n + Csc[x]*Sin[x + 2*n*x])/4",
      ),
      ("Sum[Cos[(2k-1) x],{k,1,n}]", "Cos[n*x]*Csc[x]*Sin[n*x]"),
      ("Sum[Cos[2 k x],{k,0,n}]", "Cos[n*x]*Csc[x]*Sin[x + n*x]"),
      (
        "Sum[Sinh[k x],{k,1,n}]",
        "Csch[x/2]*Sinh[(n*x)/2]*Sinh[((1 + n)*x)/2]",
      ),
      (
        "Sum[1/(k(k+4)),{k,1,n}]",
        "25/48 + (-(1 + n)^(-1) - (2 + n)^(-1) - (3 + n)^(-1) - (4 + n)^(-1))/4",
      ),
      ("Sum[1/((3k-2)(3k+1)),{k,1,n}]", "n/(1 + 3*n)"),
      ("Sum[1/((3k-1)(3k+2)),{k,1,n}]", "n/(4 + 6*n)"),
      ("Sum[1/((k+2)(k+3)),{k,1,n}]", "n/(9 + 3*n)"),
      ("Sum[2/(k(k+1)),{k,1,n}]", "(2*n)/(1 + n)"),
      ("Sum[1/(k(k+1)),{k,2,n}]", "1/2 - (1 + n)^(-1)"),
      ("Sum[1/(k(k+1)),{k,3,n}]", "1/3 - (1 + n)^(-1)"),
      ("Sum[1/(k(k-1)),{k,2,n}]", "1 - n^(-1)"),
      ("Sum[1/(k^2+k),{k,1,n}]", "n/(1 + n)"),
      ("Sum[1/(k^2+3k+2),{k,0,n}]", "(1 + n)/(2 + n)"),
      ("Sum[1/(k+1),{k,1,n}]", "-1 + HarmonicNumber[1 + n]"),
      ("Sum[1/(k+1),{k,0,n}]", "HarmonicNumber[1 + n]"),
      ("Sum[1/(k+2),{k,1,n}]", "-3/2 + HarmonicNumber[2 + n]"),
      ("Sum[1/(2k),{k,1,n}]", "HarmonicNumber[n]/2"),
      ("Sum[1/(k+1)^2,{k,1,n}]", "-1 + HarmonicNumber[1 + n, 2]"),
      (
        "Sum[k^2/(k+1),{k,1,n}]",
        "((-2 + n)*(1 + n))/2 + HarmonicNumber[1 + n]",
      ),
      (
        "Sum[(k-1)/(k+1),{k,1,n}]",
        "2 + n - 2*HarmonicNumber[1 + n]",
      ),
      ("Sum[1/k,{k,m,n}]", "-PolyGamma[0, m] + PolyGamma[0, 1 + n]"),
      ("Sum[1/k,{k,2,n}]", "-1 + HarmonicNumber[n]"),
      (
        "Sum[1/k,{k,n,2n}]",
        "-PolyGamma[0, n] + PolyGamma[0, 1 + 2*n]",
      ),
      ("Sum[1/k^2,{k,2,n}]", "-1 + HarmonicNumber[n, 2]"),
      ("Sum[(2k-1)^3,{k,1,n}]", "-n^2 + 2*n^4"),
      ("Sum[a k+b,{k,1,n}]", "(a*n + 2*b*n + a*n^2)/2"),
      ("Sum[a k+b,{k,0,n}]", "((1 + n)*(2*b + a*n))/2"),
      (
        "Sum[a k^2+b k+c,{k,1,n}]",
        "(a*n + 3*b*n + 6*c*n + 3*a*n^2 + 3*b*n^2 + 2*a*n^3)/6",
      ),
      (
        "Sum[(a+k)^2,{k,1,n}]",
        "(n + 6*a*n + 6*a^2*n + 3*n^2 + 6*a*n^2 + 2*n^3)/6",
      ),
      (
        "Sum[k^2,{k,m,n}]",
        "-1/6*((-1 + m - n)*(-m + 2*m^2 + n + 2*m*n + 2*n^2))",
      ),
      ("Sum[k-n,{k,1,n}]", "(n - n^2)/2"),
      ("Sum[n-k,{k,1,n}]", "(-n + n^2)/2"),
      ("Sum[k(n-k),{k,1,n}]", "((-1 + n)*n*(1 + n))/6"),
      ("Sum[k(n-k),{k,0,n}]", "((-1 + n)*n*(1 + n))/6"),
      ("Sum[i+j,{i,1,n},{j,1,i}]", "(n*(1 + n)^2)/2"),
      ("Sum[1,{i,1,n},{j,i,n}]", "(n + n^2)/2"),
      ("Sum[Sqrt[k],{k,1,n}]", "HarmonicNumber[n, -1/2]"),
      ("Sum[Sqrt[k+1]-Sqrt[k],{k,1,n}]", "-1 + Sqrt[1 + n]"),
      ("Sum[f[k+1]-f[k],{k,1,n}]", "-f[1] + f[1 + n]"),
      ("Sum[1/Sqrt[k],{k,1,n}]", "HarmonicNumber[n, 1/2]"),
      ("Sum[Sin[k],k]", "(Csc[1/2]*Sin[(-1 + 2*k - Pi)/2])/2"),
      ("Sum[Cos[k],k]", "(Cos[(-1 + 2*k - Pi)/2]*Csc[1/2])/2"),
      ("Sum[Sin[k x],k]", "(Csc[x/2]*Sin[(-Pi - x + 2*k*x)/2])/2"),
      ("Sum[2^k,k]", "2^k"),
      ("Sum[r^k,k]", "r^k/(-1 + r)"),
      ("Sum[k 2^k,k]", "2^k*(-2 + k)"),
      ("Sum[1/(k(k+1)),k]", "-k^(-1)"),
      ("Sum[1/(k+1),k]", "PolyGamma[0, 1 + k]"),
      ("Sum[k!k,k]", "k!"),
      ("Sum[a k+b,k]", "(k*(-a + 2*b + a*k))/2"),
      ("Sum[(-1)^k,k]", "-1/2*(-1)^k"),
      ("Sum[1/(9 n^2-1),{n,1,Infinity}]", "(9 - Sqrt[3]*Pi)/18"),
      ("Sum[1/(16 n^2-1),{n,1,Infinity}]", "(4 - Pi)/8"),
      (
        "Sum[1/(n^2+3),{n,0,Infinity}]",
        "(1 + Sqrt[3]*Pi*Coth[Sqrt[3]*Pi])/6",
      ),
      (
        "Sum[1/(n^2+9),{n,2,Infinity}]",
        "(-14 + 15*Pi*Coth[3*Pi])/90",
      ),
      ("Sum[(-1)^n/(n^2-1/4),{n,1,Infinity}]", "2 - Pi"),
      (
        "Sum[1/(n^2-2),{n,1,Infinity}]",
        "(1 - Sqrt[2]*Pi*Cot[Sqrt[2]*Pi])/4",
      ),
      ("Sum[1/(2n+1)/(2n+2),{n,0,Infinity}]", "Log[2]"),
      (
        "Sum[1/(n(3n-1)),{n,1,Infinity}]",
        "(-(Sqrt[3]*Pi) + 9*Log[3])/6",
      ),
      ("Sum[1/((4n+1)(4n+3)),{n,0,Infinity}]", "Pi/8"),
      ("Sum[1/((6n+1)(6n+5)),{n,0,Infinity}]", "Pi/(8*Sqrt[3])"),
      (
        "Product[(k+a)/(k+b),{k,1,n}]",
        "Pochhammer[1 + a, n]/Pochhammer[1 + b, n]",
      ),
      ("Product[1+a/k,{k,1,n}]", "Pochhammer[1 + a, n]/n!"),
      ("Product[k^2-1,{k,2,n}]", "(Gamma[n]*Gamma[2 + n])/2"),
      (
        "Product[2k/(2k+1),{k,1,n}]",
        "(Sqrt[Pi]*Gamma[1 + n])/(2*Gamma[3/2 + n])",
      ),
      (
        "Product[(2k-1)/(2k),{k,1,n}]",
        "Gamma[1/2 + n]/(Sqrt[Pi]*Gamma[1 + n])",
      ),
      ("Product[4k-1,{k,1,n}]", "(4^n*Gamma[3/4 + n])/Gamma[3/4]"),
      ("Product[2^(k^2),{k,1,n}]", "2^((n*(1 + n)*(1 + 2*n))/6)"),
      ("Product[a^k b,{k,1,n}]", "a^((n*(1 + n))/2)*b^n"),
      ("Product[x^(2k+1),{k,0,n}]", "x^(1 + n)^2"),
      ("Product[1-1/(9k^2),{k,1,Infinity}]", "(3*Sqrt[3])/(2*Pi)"),
      ("Product[1-4/(2k+1)^2,{k,1,Infinity}]", "1/3"),
      ("Product[x^(1/2^k),{k,1,Infinity}]", "x"),
      ("Sum[Sin[2k],k]", "(Csc[1]*Sin[(-2 + 4*k - Pi)/2])/2"),
      (
        "Sum[Sin[a k+b],k]",
        "(Csc[a/2]*Sin[(-a + 2*b + 2*a*k - Pi)/2])/2",
      ),
      (
        "Sum[k^2+1/k,k]",
        "((-1 + k)*k*(-1 + 2*k))/6 + PolyGamma[0, k]",
      ),
      ("Sum[k/(k+1),k]", "k - PolyGamma[0, 1 + k]"),
      ("Sum[1/((k+1)(k+2)),k]", "-(1 + k)^(-1)"),
      ("Sum[1/(2k+1),k]", "PolyGamma[0, 1/2 + k]/2"),
      ("Sum[3^-k,k]", "-1/2*3^(1 - k)"),
      ("Sum[k 3^-k,k]", "-1/4*(3^(1 - k)*(1 + 2*k))"),
      ("Sum[(2k+1)3^k,k]", "3^k*(-1 + k)"),
      ("Sum[2^k+k,k]", "2^k + ((-1 + k)*k)/2"),
      ("Sum[a^(2k),k]", "a^(2*k)/(-1 + a^2)"),
      (
        "Series[x^x,{x,0,2}]",
        "SeriesData[x, 0, {1, Log[x], Log[x]^2/2}, 0, 3, 1]",
      ),
      (
        "Series[Cos[Sqrt[x]],{x,0,3}]",
        "SeriesData[x, 0, {1, 0, -1/2, 0, 1/24, 0, -1/720}, 0, 8, 2]",
      ),
      (
        "Series[ArcTan[x],{x,Infinity,3}]",
        "SeriesData[x, Infinity, {Pi/2, -1, 0, 1/3}, 0, 4, 1]",
      ),
      (
        "Series[Log[Sin[x]/x],{x,0,4}]",
        "SeriesData[x, 0, {-1/6, 0, -1/180}, 2, 5, 1]",
      ),
      (
        "Series[Tan[x],{x,Pi/2,2}]",
        "SeriesData[x, Pi/2, {-1, 0, 1/3}, -1, 3, 1]",
      ),
      (
        "Series[Log[x],{x,0,2}]",
        "SeriesData[x, 0, {Log[x]}, 0, 3, 1]",
      ),
      (
        "Series[Sqrt[Sin[x]],{x,0,3}]",
        "SeriesData[x, 0, {1, 0, 0, 0, -1/12}, 1, 7, 2]",
      ),
      (
        "Series[ArcSin[x],{x,1,1}]",
        "SeriesData[x, 1, {Pi/2, -((Sqrt[2]*Sqrt[1 - x])/Sqrt[-1 + x])}, 0, 3, 2]",
      ),
      (
        "Series[(1+1/x)^x,{x,Infinity,2}]",
        "SeriesData[x, Infinity, {E, -1/2*E, (11*E)/24}, 0, 3, 1]",
      ),
      (
        "Series[Sin[x]^x,{x,0,2}]",
        "SeriesData[x, 0, {1, Log[x], Log[x]^2/2}, 0, 3, 1]",
      ),
      (
        "Series[(1+x)^n,{x,0,3}]",
        "SeriesData[x, 0, {1, n, ((-1 + n)*n)/2, (n*(2 - 3*n + n^2))/6}, 0, 4, 1]",
      ),
    ]);
  }

  #[test]
  fn dsolve_higher_order_and_reducible() {
    same(&[
      (
        "DSolve[y'''[x]-y[x]==0,y[x],x]",
        "{{y[x] -> E^x*C[1] + (C[2]*Cos[(Sqrt[3]*x)/2])/E^(x/2) + (C[3]*Sin[(Sqrt[3]*x)/2])/E^(x/2)}}",
      ),
      (
        "DSolve[y'''[x]-6y''[x]+11y'[x]-6y[x]==0,y[x],x]",
        "{{y[x] -> E^x*C[1] + E^(2*x)*C[2] + E^(3*x)*C[3]}}",
      ),
      (
        "DSolve[y''''[x]==y[x],y[x],x]",
        "{{y[x] -> E^x*C[1] + C[3]/E^x + C[2]*Cos[x] + C[4]*Sin[x]}}",
      ),
      (
        "DSolve[y'[x]^2==y[x],y[x],x]",
        "{{y[x] -> (x^2 - 2*x*C[1] + C[1]^2)/4}, {y[x] -> (x^2 + 2*x*C[1] + C[1]^2)/4}}",
      ),
      (
        "DSolve[y'[x]==(x+y[x])^2,y[x],x]",
        "{{y[x] -> -x + Tan[x + C[1]]}}",
      ),
      (
        "DSolve[y'''[x]+6y''[x]+11y'[x]+6y[x]==0,y[x],x]",
        "{{y[x] -> C[1]/E^(3*x) + C[2]/E^(2*x) + C[3]/E^x}}",
      ),
      (
        "DSolve[y'''[x]-2y''[x]-y'[x]+2y[x]==0,y[x],x]",
        "{{y[x] -> C[1]/E^x + E^x*C[2] + E^(2*x)*C[3]}}",
      ),
      (
        "DSolve[y'''[x]-y'[x]==0,y[x],x]",
        "{{y[x] -> E^x*C[1] - C[2]/E^x + C[3]}}",
      ),
      (
        "DSolve[y'''[x]+y'[x]==0,y[x],x]",
        "{{y[x] -> C[3] - C[2]*Cos[x] + C[1]*Sin[x]}}",
      ),
      (
        "DSolve[y'''[x]+y[x]==0,y[x],x]",
        "{{y[x] -> C[1]/E^x + E^(x/2)*C[3]*Cos[(Sqrt[3]*x)/2] + E^(x/2)*C[2]*Sin[(Sqrt[3]*x)/2]}}",
      ),
      (
        "DSolve[y'''[x]-8y[x]==0,y[x],x]",
        "{{y[x] -> E^(2*x)*C[1] + (C[2]*Cos[Sqrt[3]*x])/E^x + (C[3]*Sin[Sqrt[3]*x])/E^x}}",
      ),
      (
        "DSolve[y'''[x]-y''[x]+y'[x]-y[x]==0,y[x],x]",
        "{{y[x] -> E^x*C[3] + C[1]*Cos[x] + C[2]*Sin[x]}}",
      ),
      (
        "DSolve[y'''[x]+y''[x]+y'[x]+y[x]==0,y[x],x]",
        "{{y[x] -> C[3]/E^x + C[1]*Cos[x] + C[2]*Sin[x]}}",
      ),
      (
        "DSolve[y'''[x]-4y''[x]+5y'[x]-2y[x]==0,y[x],x]",
        "{{y[x] -> E^x*C[1] + E^x*x*C[2] + E^(2*x)*C[3]}}",
      ),
      (
        "DSolve[y''''[x]==0,y[x],x]",
        "{{y[x] -> C[1] + x*C[2] + x^2*C[3] + x^3*C[4]}}",
      ),
      (
        "DSolve[y''''[x]+y[x]==0,y[x],x]",
        "{{y[x] -> E^(x/Sqrt[2])*C[1]*Cos[x/Sqrt[2]] + (C[2]*Cos[x/Sqrt[2]])/E^(x/Sqrt[2]) + (C[3]*Sin[x/Sqrt[2]])/E^(x/Sqrt[2]) + E^(x/Sqrt[2])*C[4]*Sin[x/Sqrt[2]]}}",
      ),
      (
        "DSolve[y''''[x]-16y[x]==0,y[x],x]",
        "{{y[x] -> E^(2*x)*C[1] + C[3]/E^(2*x) + C[2]*Cos[2*x] + C[4]*Sin[2*x]}}",
      ),
      (
        "DSolve[y''''[x]-y''[x]==0,y[x],x]",
        "{{y[x] -> E^x*C[1] + C[2]/E^x + C[3] + x*C[4]}}",
      ),
      (
        "DSolve[y''''[x]+y''[x]==0,y[x],x]",
        "{{y[x] -> C[3] + x*C[4] - C[1]*Cos[x] - C[2]*Sin[x]}}",
      ),
      (
        "DSolve[y''''[x]+2y''[x]+y[x]==0,y[x],x]",
        "{{y[x] -> C[1]*Cos[x] + x*C[2]*Cos[x] + C[3]*Sin[x] + x*C[4]*Sin[x]}}",
      ),
      (
        "DSolve[y''''[x]-5y''[x]+4y[x]==0,y[x],x]",
        "{{y[x] -> C[1]/E^(2*x) + C[2]/E^x + E^x*C[3] + E^(2*x)*C[4]}}",
      ),
      (
        "DSolve[y''''[x]+5y''[x]+4y[x]==0,y[x],x]",
        "{{y[x] -> C[3]*Cos[x] + C[1]*Cos[2*x] + C[4]*Sin[x] + C[2]*Sin[2*x]}}",
      ),
      (
        "DSolve[y''''[x]-10y'''[x]+35y''[x]-50y'[x]+24y[x]==0,y[x],x]",
        "{{y[x] -> E^x*C[1] + E^(2*x)*C[2] + E^(3*x)*C[3] + E^(4*x)*C[4]}}",
      ),
      (
        "DSolve[y'''[x]-7y'[x]+6y[x]==0,y[x],x]",
        "{{y[x] -> C[1]/E^(3*x) + E^x*C[2] + E^(2*x)*C[3]}}",
      ),
      (
        "DSolve[y'''[x]-2y[x]==0,y[x],x]",
        "{{y[x] -> E^(2^(1/3)*x)*C[3] + (C[1]*Cos[(Sqrt[3]*x)/2^(2/3)])/E^(x/2^(2/3)) + (C[2]*Sin[(Sqrt[3]*x)/2^(2/3)])/E^(x/2^(2/3))}}",
      ),
      (
        "DSolve[y'''[x]-y[x]==x,y[x],x]",
        "{{y[x] -> -x + E^x*C[1] + (C[2]*Cos[(Sqrt[3]*x)/2])/E^(x/2) + (C[3]*Sin[(Sqrt[3]*x)/2])/E^(x/2)}}",
      ),
      (
        "DSolve[y'''[x]==y'[x]+1,y[x],x]",
        "{{y[x] -> -x + E^x*C[1] - C[2]/E^x + C[3]}}",
      ),
      (
        "DSolve[y''''[x]==x,y[x],x]",
        "{{y[x] -> x^5/120 + C[1] + x*C[2] + x^2*C[3] + x^3*C[4]}}",
      ),
      (
        "DSolve[y'[x]^2==4y[x],y[x],x]",
        "{{y[x] -> (4*x^2 - 4*x*C[1] + C[1]^2)/4}, {y[x] -> (4*x^2 + 4*x*C[1] + C[1]^2)/4}}",
      ),
      (
        "DSolve[y'[x]^2==1,y[x],x]",
        "{{y[x] -> -x + C[1]}, {y[x] -> x + C[1]}}",
      ),
      (
        "DSolve[y'[x]^2==x,y[x],x]",
        "{{y[x] -> (-2*x^(3/2))/3 + C[1]}, {y[x] -> (2*x^(3/2))/3 + C[1]}}",
      ),
      (
        "DSolve[y'[x]^2==y[x]^2,y[x],x]",
        "{{y[x] -> C[1]/E^x}, {y[x] -> E^x*C[1]}}",
      ),
      (
        "DSolve[y'[x]^2==1-y[x]^2,y[x],x]",
        "{{y[x] -> -Sin[x - C[1]]}, {y[x] -> Sin[x + C[1]]}}",
      ),
      (
        "DSolve[y'[x]^2+y[x]^2==1,y[x],x]",
        "{{y[x] -> -Sin[x - C[1]]}, {y[x] -> Sin[x + C[1]]}}",
      ),
      (
        "DSolve[y'[x]^2-3y'[x]+2==0,y[x],x]",
        "{{y[x] -> x + C[1]}, {y[x] -> 2*x + C[1]}}",
      ),
      (
        "DSolve[y'[x]==(x+y[x]+1)^2,y[x],x]",
        "{{y[x] -> -1 - x + Tan[x + C[1]]}}",
      ),
      (
        "DSolve[y''[x]==y'[x]^2,y[x],x]",
        "{{y[x] -> C[2] - Log[x + C[1]]}}",
      ),
      (
        "DSolve[y''[x]==2y[x]y'[x],y[x],x]",
        "{{y[x] -> Sqrt[C[1]]*Tan[x*Sqrt[C[1]] + Sqrt[C[1]]*C[2]]}}",
      ),
      (
        "DSolve[y[x]y''[x]==y'[x]^2,y[x],x]",
        "{{y[x] -> E^(x*C[1])*C[2]}}",
      ),
      (
        "DSolve[y''[x]+y[x]==x Sin[x],y[x],x]",
        "{{y[x] -> C[1]*Cos[x] + C[2]*Sin[x] + (-2*x^2*Cos[x] + Cos[x]*Cos[2*x] - 2*x*Cos[2*x]*Sin[x] + 2*x*Cos[x]*Sin[2*x] + Sin[x]*Sin[2*x])/8}}",
      ),
      (
        "DSolve[y''[x]-x y'[x]-y[x]==0,y[x],x]",
        "{{y[x] -> E^(x^2/2)*C[2] + E^(x^2/2)*Sqrt[Pi/2]*C[1]*Erf[x/Sqrt[2]]}}",
      ),
      (
        "DSolve[y[x]==x y'[x]+y'[x]^2,y[x],x]",
        "{{y[x] -> x*C[1] + C[1]^2}}",
      ),
      (
        "DSolve[D[u[x,t],t]+c D[u[x,t],x]==0,u[x,t],{x,t}]",
        "{{u[x, t] -> C[1][t - x/c]}}",
      ),
      (
        "DSolve[D[u[x,t],{t,2}]==c^2 D[u[x,t],{x,2}],u[x,t],{x,t}]",
        "{{u[x, t] -> C[1][t - x/Sqrt[c^2]] + C[2][t + x/Sqrt[c^2]]}}",
      ),
      (
        "DSolve[y'''[x]+y'[x]+y[x]==0,y[x],x]",
        "{{y[x] -> E^(x*Root[1 + #1 + #1^3 & , 1, 0])*C[1] + E^(x*Root[1 + #1 + #1^3 & , 2, 0])*C[2] + E^(x*Root[1 + #1 + #1^3 & , 3, 0])*C[3]}}",
      ),
      (
        "DSolve[y'''''[x]==0,y[x],x]",
        "{{y[x] -> C[1] + x*C[2] + x^2*C[3] + x^3*C[4] + x^4*C[5]}}",
      ),
      (
        "DSolve[y''''''[x]==y[x],y[x],x]",
        "{{y[x] -> E^x*C[1] + C[4]/E^x + E^(x/2)*C[2]*Cos[(Sqrt[3]*x)/2] + (C[3]*Cos[(Sqrt[3]*x)/2])/E^(x/2) + (C[5]*Sin[(Sqrt[3]*x)/2])/E^(x/2) + E^(x/2)*C[6]*Sin[(Sqrt[3]*x)/2]}}",
      ),
      (
        "DSolve[y''''[x]+y'''[x]==0,y[x],x]",
        "{{y[x] -> -(C[1]/E^x) + C[2] + x*C[3] + x^2*C[4]}}",
      ),
      (
        "DSolve[y''''[x]-y'''[x]-y'[x]+y[x]==0,y[x],x]",
        "{{y[x] -> E^x*C[3] + E^x*x*C[4] + (C[2]*Cos[(Sqrt[3]*x)/2])/E^(x/2) + (C[1]*Sin[(Sqrt[3]*x)/2])/E^(x/2)}}",
      ),
      (
        "DSolve[y''''[x]-y[x]==1,y[x],x]",
        "{{y[x] -> -1 + E^x*C[1] + C[3]/E^x + C[2]*Cos[x] + C[4]*Sin[x]}}",
      ),
      (
        "DSolve[y''''[x]==Sin[x],y[x],x]",
        "{{y[x] -> C[1] + x*C[2] + x^2*C[3] + x^3*C[4] + Sin[x]}}",
      ),
      (
        "DSolve[y'''[x]==E^x,y[x],x]",
        "{{y[x] -> E^x + C[1] + x*C[2] + x^2*C[3]}}",
      ),
      (
        "DSolve[y''''[x]==q/k,y[x],x]",
        "{{y[x] -> (q*x^4)/(24*k) + C[1] + x*C[2] + x^2*C[3] + x^3*C[4]}}",
      ),
      (
        "DSolve[{y''''[x]==1,y[0]==0,y'[0]==0,y[1]==0,y'[1]==0},y[x],x]",
        "{{y[x] -> (x^2 - 2*x^3 + x^4)/24}}",
      ),
      (
        "DSolve[y''[x]-k^2 y[x]==Sin[x],y[x],x]",
        "{{y[x] -> E^(k*x)*C[1] + C[2]/E^(k*x) - Sin[x]/(1 + k^2)}}",
      ),
      (
        "DSolve[D[u[x,t],t]==k D[u[x,t],x],u[x,t],{x,t}]",
        "{{u[x, t] -> C[1][t + x/k]}}",
      ),
      (
        "DSolve[a D[u[x,y],x]+b D[u[x,y],y]==c,u[x,y],{x,y}]",
        "{{u[x, y] -> (c*x)/a + C[1][-((b*x)/a) + y]}}",
      ),
      (
        "DSolve[y''[x]+x y'[x]+y[x]==0,y[x],x]",
        "{{y[x] -> C[2]/E^(x^2/2) + (Sqrt[Pi/2]*C[1]*Erfi[x/Sqrt[2]])/E^(x^2/2)}}",
      ),
      (
        "DSolve[{y'[x]==(x+y[x])^2,y[0]==0},y[x],x]",
        "{{y[x] -> -x + Tan[x]}}",
      ),
      (
        "DSolve[y''[x]==y'[x]^2+1,y[x],x]",
        "{{y[x] -> C[2] - Log[Cos[x + C[1]]]}}",
      ),
      (
        "DSolve[y''[x]==-y'[x]^2,y[x],x]",
        "{{y[x] -> C[2] + Log[x - C[1]]}}",
      ),
    ]);
  }

  #[test]
  fn exact_matrix_functions_and_jordan_forms() {
    same(&[
      (
        "JordanDecomposition[{{2,1,0},{0,2,0},{0,0,3}}]",
        "{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{2, 1, 0}, {0, 2, 0}, {0, 0, 3}}}",
      ),
      (
        "MatrixExp[{{0,1},{-1,0}}]",
        "{{1/(2*E^I) + E^I/2, (I/2)/E^I - (I/2)*E^I}, {(-1/2*I)/E^I + (I/2)*E^I, 1/(2*E^I) + E^I/2}}",
      ),
      (
        "LinearSolve[{{a,b},{c,d}},{x,y}]",
        "{(d*x - b*y)/(-(b*c) + a*d), (c*x - a*y)/(b*c - a*d)}",
      ),
      (
        "Det[VandermondeMatrix[{a,b,c}]]",
        "(-a + b)*(-a + c)*(-b + c)",
      ),
      ("OrthogonalMatrixQ[RotationMatrix[t]]", "True"),
      (
        "Eigensystem[{{a,1},{0,b}}]",
        "{{a, b}, {{1, 0}, {-(a - b)^(-1), 1}}}",
      ),
      (
        "MatrixExp[{{a,b},{0,c}}]",
        "{{E^a, (b*(E^a - E^c))/(a - c)}, {0, E^c}}",
      ),
      (
        "JordanDecomposition[{{1,1,1},{0,1,1},{0,0,1}}]",
        "{{{1, 0, 0}, {0, 1, -1}, {0, 0, 1}}, {{1, 1, 0}, {0, 1, 1}, {0, 0, 1}}}",
      ),
      (
        "JordanDecomposition[{{5,4,2,1},{0,1,-1,-1},{-1,-1,3,0},{1,1,-1,2}}]",
        "{{{-1, 1, 1, 1}, {1, -1, 0, 0}, {0, 0, -1, 0}, {0, 1, 1, 0}}, {{1, 0, 0, 0}, {0, 2, 0, 0}, {0, 0, 4, 1}, {0, 0, 0, 4}}}",
      ),
      (
        "JordanDecomposition[{{a,1},{0,a}}]",
        "{{{1, 0}, {0, 1}}, {{a, 1}, {0, a}}}",
      ),
      (
        "JordanDecomposition[{{a,1},{0,b}}]",
        "{{{1, -(a - b)^(-1)}, {0, 1}}, {{a, 0}, {0, b}}}",
      ),
      (
        "JordanDecomposition[{{3,0,0},{0,2,1},{0,0,2}}]",
        "{{{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}, {{2, 1, 0}, {0, 2, 0}, {0, 0, 3}}}",
      ),
      (
        "JordanDecomposition[{{0,1,0},{0,0,1},{0,0,0}}]",
        "{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{0, 1, 0}, {0, 0, 1}, {0, 0, 0}}}",
      ),
      (
        "JordanDecomposition[{{2,1,0,0},{0,2,0,0},{0,0,2,1},{0,0,0,2}}]",
        "{{{0, 0, 1, 0}, {0, 0, 0, 1}, {1, 0, 0, 0}, {0, 1, 0, 0}}, {{2, 1, 0, 0}, {0, 2, 0, 0}, {0, 0, 2, 1}, {0, 0, 0, 2}}}",
      ),
      ("MatrixExp[{{1,1},{0,2}}]", "{{E, -E + E^2}, {0, E^2}}"),
      (
        "MatrixExp[{{2,1},{1,2}}]",
        "{{E/2 + E^3/2, -1/2*E + E^3/2}, {-1/2*E + E^3/2, E/2 + E^3/2}}",
      ),
      (
        "MatrixExp[{{0,1},{1,0}} t]",
        "{{1/(2*E^t) + E^t/2, -1/2*1/E^t + E^t/2}, {-1/2*1/E^t + E^t/2, 1/(2*E^t) + E^t/2}}",
      ),
      (
        "MatrixExp[{{0,1,0},{0,0,1},{0,0,0}} t]",
        "{{1, t, t^2/2}, {0, 1, t}, {0, 0, 1}}",
      ),
      (
        "MatrixExp[{{1,2,3},{0,4,5},{0,0,6}}]",
        "{{E, (2*(-E + E^4))/3, (E - 25*E^4 + 24*E^6)/15}, {0, E^4, (5*(-E^4 + E^6))/2}, {0, 0, E^6}}",
      ),
      (
        "MatrixExp[{{1,1,0},{0,1,1},{0,0,1}}]",
        "{{E, E, E/2}, {0, E, E}, {0, 0, E}}",
      ),
      (
        "MatrixExp[{{1,1},{1,1}}]",
        "{{1/2 + E^2/2, -1/2 + E^2/2}, {-1/2 + E^2/2, 1/2 + E^2/2}}",
      ),
      (
        "MatrixExp[{{0,1},{-1,0}},{1,2}]",
        "{2*((I/2)/E^I - (I/2)*E^I) + 1/(2*E^I) + E^I/2, 2*(1/(2*E^I) + E^I/2) - (I/2)/E^I + (I/2)*E^I}",
      ),
      (
        "MatrixExp[{{1,2},{2,4}}]",
        "{{4/5 + E^5/5, -2/5 + (2*E^5)/5}, {-2/5 + (2*E^5)/5, 1/5 + (4*E^5)/5}}",
      ),
      (
        "MatrixExp[{{-1,1},{0,-2}} t]",
        "{{E^(-t), (-1 + E^t)/E^(2*t)}, {0, E^(-2*t)}}",
      ),
      (
        "MatrixExp[{{0,1},{-2,-3}} t]",
        "{{-E^(-2*t) + 2/E^t, -E^(-2*t) + E^(-t)}, {2/E^(2*t) - 2/E^t, 2/E^(2*t) - E^(-t)}}",
      ),
      (
        "MatrixExp[{{0,1},{-1,-2}} t]",
        "{{(1 + t)/E^t, t/E^t}, {-(t/E^t), (1 - t)/E^t}}",
      ),
      (
        "MatrixFunction[f,{{1,1},{0,1}}]",
        "{{f[1], Derivative[1][f][1]}, {0, f[1]}}",
      ),
      (
        "MatrixFunction[f,{{1,1},{0,2}}]",
        "{{f[1], -f[1] + f[2]}, {0, f[2]}}",
      ),
      (
        "Eigenvectors[{{a,1},{0,b}}]",
        "{{1, 0}, {-(a - b)^(-1), 1}}",
      ),
      ("Eigensystem[{{a,1},{0,a}}]", "{{a, a}, {{1, 0}, {0, 0}}}"),
      (
        "Eigensystem[{{a,b},{0,c}}]",
        "{{a, c}, {{1, 0}, {-(b/(a - c)), 1}}}",
      ),
      ("Det[VandermondeMatrix[{x,1,2}]]", "(1 - x)*(2 - x)"),
      (
        "Det[VandermondeMatrix[{a,b,c,d}]]",
        "(-a + b)*(-a + c)*(-b + c)*(-a + d)*(-b + d)*(-c + d)",
      ),
      (
        "OrthogonalMatrixQ[{{Cos[t],Sin[t]},{-Sin[t],Cos[t]}}]",
        "True",
      ),
      ("OrthogonalMatrixQ[RotationMatrix[t,{0,0,1}]]", "True"),
      (
        "LinearSolve[{{a,b},{c,d}},{1,0}]",
        "{d/(-(b*c) + a*d), c/(b*c - a*d)}",
      ),
      (
        "LinearSolve[{{a,1},{1,a}},{x,y}]",
        "{(a*x - y)/(-1 + a^2), (-x + a*y)/(-1 + a^2)}",
      ),
      (
        "LinearSolve[{{a,b},{b,a}},{1,2}]",
        "{(a - 2*b)/(a^2 - b^2), (2*a - b)/(a^2 - b^2)}",
      ),
      (
        "LinearSolve[{{a,b},{c,d}},{{1,0},{0,1}}]",
        "{{d/(-(b*c) + a*d), b/(b*c - a*d)}, {c/(b*c - a*d), a/(-(b*c) + a*d)}}",
      ),
      (
        "LinearSolve[{{2,b},{c,3}},{x,y}]",
        "{(-3*x + b*y)/(-6 + b*c), (c*x - 2*y)/(-6 + b*c)}",
      ),
      (
        "MatrixExp[{{0,-1},{1,0}}]",
        "{{1/(2*E^I) + E^I/2, (-1/2*I)/E^I + (I/2)*E^I}, {(I/2)/E^I - (I/2)*E^I, 1/(2*E^I) + E^I/2}}",
      ),
      (
        "MatrixExp[{{0,2},{-2,0}}]",
        "{{1/(2*E^(2*I)) + E^(2*I)/2, (I/2)/E^(2*I) - (I/2)*E^(2*I)}, {(-1/2*I)/E^(2*I) + (I/2)*E^(2*I), 1/(2*E^(2*I)) + E^(2*I)/2}}",
      ),
      (
        "MatrixExp[{{0,-2},{2,0}}]",
        "{{1/(2*E^(2*I)) + E^(2*I)/2, (-1/2*I)/E^(2*I) + (I/2)*E^(2*I)}, {(I/2)/E^(2*I) - (I/2)*E^(2*I), 1/(2*E^(2*I)) + E^(2*I)/2}}",
      ),
      (
        "MatrixExp[{{1,-1},{1,1}}]",
        "{{E^(1 - I)/2 + E^(1 + I)/2, (-1/2*I)*E^(1 - I) + (I/2)*E^(1 + I)}, {(I/2)*E^(1 - I) - (I/2)*E^(1 + I), E^(1 - I)/2 + E^(1 + I)/2}}",
      ),
      (
        "MatrixExp[{{1,-1},{1,1}} t]",
        "{{E^t*Cos[t], -(E^t*Sin[t])}, {E^t*Sin[t], E^t*Cos[t]}}",
      ),
      (
        "MatrixExp[{{0,1},{-w^2,0}} t]",
        "{{1/(2*E^(I*t*w)) + E^(I*t*w)/2, (I/2)/(E^(I*t*w)*w) - ((I/2)*E^(I*t*w))/w}, {((-1/2*I)*w)/E^(I*t*w) + (I/2)*E^(I*t*w)*w, 1/(2*E^(I*t*w)) + E^(I*t*w)/2}}",
      ),
      (
        "MatrixExp[{{2,1},{1,2}} t]",
        "{{E^t/2 + E^(3*t)/2, -1/2*E^t + E^(3*t)/2}, {-1/2*E^t + E^(3*t)/2, E^t/2 + E^(3*t)/2}}",
      ),
      (
        "MatrixExp[{{1,2},{2,1}}]",
        "{{1/(2*E) + E^3/2, -1/2*1/E + E^3/2}, {-1/2*1/E + E^3/2, 1/(2*E) + E^3/2}}",
      ),
      (
        "MatrixExp[{{3,1},{-1,1}} t]",
        "{{E^(2*t)*(1 + t), E^(2*t)*t}, {-(E^(2*t)*t), E^(2*t)*(1 - t)}}",
      ),
      (
        "MatrixExp[{{1,2},{3,2}}]",
        "{{3/(5*E) + (2*E^4)/5, -2/(5*E) + (2*E^4)/5}, {-3/(5*E) + (3*E^4)/5, 2/(5*E) + (3*E^4)/5}}",
      ),
      (
        "MatrixExp[{{1,2},{3,2}} t]",
        "{{3/(5*E^t) + (2*E^(4*t))/5, -2/(5*E^t) + (2*E^(4*t))/5}, {-3/(5*E^t) + (3*E^(4*t))/5, 2/(5*E^t) + (3*E^(4*t))/5}}",
      ),
      ("MatrixExp[{{1,0},{1,2}}]", "{{E, 0}, {-E + E^2, E^2}}"),
      (
        "MatrixExp[{{a,0},{b,c}}]",
        "{{E^a, 0}, {(b*(E^a - E^c))/(a - c), E^c}}",
      ),
      (
        "MatrixExp[{{2,0,0},{1,2,0},{0,1,3}}]",
        "{{E^2, 0, 0}, {E^2, E^2, 0}, {-2*E^2 + E^3, -E^2 + E^3, E^3}}",
      ),
      (
        "MatrixExp[{{2,1,0},{0,2,0},{0,0,3}}]",
        "{{E^2, E^2, 0}, {0, E^2, 0}, {0, 0, E^3}}",
      ),
      (
        "MatrixExp[{{2,1,0},{0,2,0},{0,0,3}} t]",
        "{{E^(2*t), E^(2*t)*t, 0}, {0, E^(2*t), 0}, {0, 0, E^(3*t)}}",
      ),
      (
        "MatrixExp[{{1,1,1},{1,1,1},{1,1,1}}]",
        "{{2/3 + E^3/3, -1/3 + E^3/3, -1/3 + E^3/3}, {-1/3 + E^3/3, 2/3 + E^3/3, -1/3 + E^3/3}, {-1/3 + E^3/3, -1/3 + E^3/3, 2/3 + E^3/3}}",
      ),
      (
        "MatrixExp[{{1,2,0},{2,1,0},{0,0,5}}]",
        "{{1/(2*E) + E^3/2, -1/2*1/E + E^3/2, 0}, {-1/2*1/E + E^3/2, 1/(2*E) + E^3/2, 0}, {0, 0, E^5}}",
      ),
      (
        "MatrixExp[{{0,1,1},{0,0,1},{0,0,0}}]",
        "{{1, 1, 3/2}, {0, 1, 1}, {0, 0, 1}}",
      ),
      (
        "MatrixExp[{{a,1,0},{0,a,1},{0,0,a}}]",
        "{{E^a, E^a, E^a/2}, {0, E^a, E^a}, {0, 0, E^a}}",
      ),
      (
        "MatrixExp[{{a,1,0},{0,b,1},{0,0,c}}]",
        "{{E^a, (E^a - E^b)/(a - b), (b*E^a - c*E^a - a*E^b + c*E^b + a*E^c - b*E^c)/((a - b)*(a - c)*(b - c))}, {0, E^b, (E^b - E^c)/(b - c)}, {0, 0, E^c}}",
      ),
      (
        "MatrixExp[{{1/2,1},{0,1/3}}]",
        "{{Sqrt[E], 6*(-E^(1/3) + Sqrt[E])}, {0, E^(1/3)}}",
      ),
      (
        "MatrixExp[{{1,2},{2,4}} t]",
        "{{4/5 + E^(5*t)/5, -2/5 + (2*E^(5*t))/5}, {-2/5 + (2*E^(5*t))/5, 1/5 + (4*E^(5*t))/5}}",
      ),
      (
        "MatrixExp[{{1,2},{4,3}},{x,y}]",
        "{(2/(3*E) + E^5/3)*x + (-1/3*1/E + E^5/3)*y, (-2/(3*E) + (2*E^5)/3)*x + (1/(3*E) + (2*E^5)/3)*y}",
      ),
      (
        "JordanDecomposition[{{2,1,0},{0,2,0},{0,0,2}}]",
        "{{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}, {{2, 0, 0}, {0, 2, 1}, {0, 0, 2}}}",
      ),
      (
        "JordanDecomposition[{{2,0,0},{0,2,1},{0,0,2}}]",
        "{{{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}, {{2, 1, 0}, {0, 2, 0}, {0, 0, 2}}}",
      ),
      (
        "JordanDecomposition[{{2,0,1},{0,2,0},{0,0,2}}]",
        "{{{0, 1, 0}, {1, 0, 0}, {0, 0, 1}}, {{2, 0, 0}, {0, 2, 1}, {0, 0, 2}}}",
      ),
      (
        "JordanDecomposition[{{2,0,0},{0,2,0},{0,0,2}}]",
        "{{{0, 0, 1}, {0, 1, 0}, {1, 0, 0}}, {{2, 0, 0}, {0, 2, 0}, {0, 0, 2}}}",
      ),
      (
        "JordanDecomposition[{{1,0,0},{0,1,0},{0,0,3}}]",
        "{{{0, 0, 1}, {0, 1, 0}, {1, 0, 0}}, {{3, 0, 0}, {0, 1, 0}, {0, 0, 1}}}",
      ),
      (
        "JordanDecomposition[{{3,1,0},{0,3,0},{0,0,2}}]",
        "{{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}, {{2, 0, 0}, {0, 3, 1}, {0, 0, 3}}}",
      ),
      (
        "JordanDecomposition[{{1,1,1},{1,1,1},{1,1,1}}]",
        "{{{1, -1, -1}, {1, 0, 1}, {1, 1, 0}}, {{3, 0, 0}, {0, 0, 0}, {0, 0, 0}}}",
      ),
      (
        "JordanDecomposition[{{4,-2,1},{2,0,1},{2,-2,3}}]",
        "{{{1, -1, 1}, {1, 0, 1}, {1, 2, 0}}, {{3, 0, 0}, {0, 2, 0}, {0, 0, 2}}}",
      ),
      (
        "JordanDecomposition[{{3,1,-2},{-1,0,5},{-1,-1,4}}]",
        "{{{-1, 1, -1}, {3, -2, 2}, {1, 0, 1}}, {{2, 1, 0}, {0, 2, 0}, {0, 0, 3}}}",
      ),
      (
        "JordanDecomposition[{{2,1,1},{0,2,1},{0,0,2}}]",
        "{{{1, 0, 0}, {0, 1, -1}, {0, 0, 1}}, {{2, 1, 0}, {0, 2, 1}, {0, 0, 2}}}",
      ),
      (
        "JordanDecomposition[{{2,1,0,0},{0,2,1,0},{0,0,2,0},{0,0,0,2}}]",
        "{{{0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, {1, 0, 0, 0}}, {{2, 0, 0, 0}, {0, 2, 1, 0}, {0, 0, 2, 1}, {0, 0, 0, 2}}}",
      ),
      (
        "JordanDecomposition[{{0,0,0,0},{1,0,0,0},{0,0,0,0},{0,0,1,0}}]",
        "{{{0, 0, 0, 1}, {0, 0, 1, 0}, {0, 1, 0, 0}, {1, 0, 0, 0}}, {{0, 1, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 1}, {0, 0, 0, 0}}}",
      ),
      (
        "JordanDecomposition[{{1,2,3},{0,4,5},{0,0,6}}]",
        "{{{16, 2, 1}, {25, 3, 0}, {10, 0, 0}}, {{6, 0, 0}, {0, 4, 0}, {0, 0, 1}}}",
      ),
      (
        "JordanDecomposition[{{1,2,0},{2,1,0},{0,0,5}}]",
        "{{{0, 1, -1}, {0, 1, 1}, {1, 0, 0}}, {{5, 0, 0}, {0, 3, 0}, {0, 0, -1}}}",
      ),
      (
        "JordanDecomposition[{{a,1,0},{0,a,1},{0,0,a}}]",
        "{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{a, 1, 0}, {0, a, 1}, {0, 0, a}}}",
      ),
      (
        "JordanDecomposition[{{a,1,0},{0,a,0},{0,0,b}}]",
        "{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{a, 1, 0}, {0, a, 0}, {0, 0, b}}}",
      ),
      (
        "JordanDecomposition[{{a,b},{b,a}}]",
        "{{{-1, 1}, {1, 1}}, {{a - b, 0}, {0, a + b}}}",
      ),
      (
        "JordanDecomposition[{{0,a},{b,0}}]",
        "{{{-(Sqrt[a]/Sqrt[b]), Sqrt[a]/Sqrt[b]}, {1, 1}}, {{-(Sqrt[a]*Sqrt[b]), 0}, {0, Sqrt[a]*Sqrt[b]}}}",
      ),
      (
        "JordanDecomposition[{{a,0},{0,b}}]",
        "{{{1, 0}, {0, 1}}, {{a, 0}, {0, b}}}",
      ),
      (
        "JordanDecomposition[{{a,a},{a,a}}]",
        "{{{1, -1}, {1, 1}}, {{2*a, 0}, {0, 0}}}",
      ),
      (
        "JordanDecomposition[{{1,I},{-I,1}}]",
        "{{{I, -I}, {1, 1}}, {{2, 0}, {0, 0}}}",
      ),
      ("JordanDecomposition[{{5}}]", "{{{1}}, {{5}}}"),
      (
        "MatrixFunction[f,{{a,b},{0,c}}]",
        "{{f[a], (b*f[a])/(a - c) - (b*f[c])/(a - c)}, {0, f[c]}}",
      ),
      (
        "MatrixFunction[f,{{1,2},{2,1}}]",
        "{{f[-1]/2 + f[3]/2, -1/2*f[-1] + f[3]/2}, {-1/2*f[-1] + f[3]/2, f[-1]/2 + f[3]/2}}",
      ),
      (
        "MatrixFunction[f,{{2,1,0},{0,2,1},{0,0,2}}]",
        "{{f[2], Derivative[1][f][2], Derivative[2][f][2]/2}, {0, f[2], Derivative[1][f][2]}, {0, 0, f[2]}}",
      ),
      (
        "MatrixFunction[f,{{3,1},{-1,1}}]",
        "{{f[2] + Derivative[1][f][2], Derivative[1][f][2]}, {-Derivative[1][f][2], f[2] - Derivative[1][f][2]}}",
      ),
      ("MatrixFunction[#^2&,{{1,1},{0,1}}]", "{{1, 2}, {0, 1}}"),
      (
        "MatrixFunction[Cos,{{a,1},{0,a}}]",
        "{{Cos[a], -Sin[a]}, {0, Cos[a]}}",
      ),
      (
        "MatrixFunction[Sqrt,{{2,1},{1,2}}]",
        "{{1/2 + Sqrt[3]/2, -1/2 + Sqrt[3]/2}, {-1/2 + Sqrt[3]/2, 1/2 + Sqrt[3]/2}}",
      ),
      (
        "MatrixLog[{{1,1,0},{0,1,1},{0,0,1}}]",
        "{{0, 1, -1/2}, {0, 0, 1}, {0, 0, 0}}",
      ),
      (
        "MatrixLog[{{2,0},{1,3}}]",
        "{{Log[2], 0}, {-Log[2] + Log[3], Log[3]}}",
      ),
      (
        "MatrixPower[{{1,1},{1,1}},n]",
        "{{0^n/2 + 2^(-1 + n), -1/2*0^n + 2^(-1 + n)}, {-1/2*0^n + 2^(-1 + n), 0^n/2 + 2^(-1 + n)}}",
      ),
      ("Eigenvectors[{{a,1},{0,a}}]", "{{1, 0}, {0, 0}}"),
      ("Eigenvectors[{{a,b},{0,a}}]", "{{1, 0}, {0, 0}}"),
      (
        "Eigenvectors[{{a,1,0},{0,a,1},{0,0,a}}]",
        "{{1, 0, 0}, {0, 0, 0}, {0, 0, 0}}",
      ),
      ("Eigenvectors[{{a,0},{1,a}}]", "{{0, 1}, {0, 0}}"),
      ("Eigenvectors[{{a,2},{0,b}}]", "{{1, 0}, {-2/(a - b), 1}}"),
      (
        "Eigenvectors[{{a,0,0},{b,c,0},{0,0,d}}]",
        "{{-((-a + c)/b), 1, 0}, {0, 1, 0}, {0, 0, 1}}",
      ),
      (
        "Eigensystem[{{a,1,0},{1,a,0},{0,0,b}}]",
        "{{-1 + a, 1 + a, b}, {{-1, 1, 0}, {1, 1, 0}, {0, 0, 1}}}",
      ),
      (
        "JordanReduce[{{2,0,0},{0,2,1},{0,0,2}}]",
        "{{2, 1, 0}, {0, 2, 0}, {0, 0, 2}}",
      ),
      (
        "JordanReduce[{{a,1,0},{0,a,0},{0,0,b}}]",
        "{{a, 1, 0}, {0, a, 0}, {0, 0, b}}",
      ),
      (
        "JordanDecomposition[{{2,0,0,0},{0,2,0,0},{0,0,3,1},{0,0,0,3}}]",
        "{{{0, 1, 0, 0}, {1, 0, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}, {{2, 0, 0, 0}, {0, 2, 0, 0}, {0, 0, 3, 1}, {0, 0, 0, 3}}}",
      ),
      (
        "JordanDecomposition[{{0,1,0,0},{0,0,1,0},{0,0,0,1},{0,0,0,0}}]",
        "{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}, {{0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, {0, 0, 0, 0}}}",
      ),
      (
        "JordanDecomposition[{{1,1,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}}]",
        "{{{0, 0, 1, 0}, {0, 0, 0, 1}, {0, 1, 0, 0}, {1, 0, 0, 0}}, {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 1}, {0, 0, 0, 1}}}",
      ),
      (
        "JordanDecomposition[{{-1,1,0},{0,-1,0},{0,0,-2}}]",
        "{{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}, {{-2, 0, 0}, {0, -1, 1}, {0, 0, -1}}}",
      ),
      (
        "JordanDecomposition[{{0,1,0,0},{-1,0,1,0},{0,0,0,1},{0,0,-1,0}}]",
        "{{{I, 1, -I, 1}, {1, 0, 1, 0}, {0, 2, 0, 2}, {0, -2*I, 0, 2*I}}, {{-I, 1, 0, 0}, {0, -I, 0, 0}, {0, 0, I, 1}, {0, 0, 0, I}}}",
      ),
      (
        "JordanDecomposition[{{1,2,1},{0,1,3},{0,0,1}}]",
        "{{{1, 0, 0}, {0, 1/2, -1/12}, {0, 0, 1/6}}, {{1, 1, 0}, {0, 1, 1}, {0, 0, 1}}}",
      ),
      (
        "JordanDecomposition[{{1,0,0},{2,1,0},{1,3,1}}]",
        "{{{0, 0, 1/6}, {0, 1/3, -1/18}, {1, 0, 0}}, {{1, 1, 0}, {0, 1, 1}, {0, 0, 1}}}",
      ),
      (
        "JordanDecomposition[{{6,2,1},{-7,-3,-1},{-11,-7,0}}]",
        "{{{-1, -1, -1/2}, {2, 1, 1/2}, {3, 2, 0}}, {{-1, 0, 0}, {0, 2, 1}, {0, 0, 2}}}",
      ),
      (
        "JordanDecomposition[{{1/2,1,0},{0,1/2,0},{0,0,1}}]",
        "{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{1/2, 1, 0}, {0, 1/2, 0}, {0, 0, 1}}}",
      ),
      ("Det[VandermondeMatrix[{a,a,c}]]", "(-a + c)^2"),
      (
        "Det[VandermondeMatrix[{1,x,x^2}]]",
        "(-1 + x)*(-1 + x^2)*(-x + x^2)",
      ),
      ("Det[VandermondeMatrix[{0,a,b}]]", "a*b*(-a + b)"),
      (
        "Det[VandermondeMatrix[{a,b,2}]]",
        "(2 - a)*(2 - b)*(-a + b)",
      ),
      ("OrthogonalMatrixQ[{{0.6,0.8},{-0.8,0.6}}]", "True"),
      ("OrthogonalMatrixQ[{{1,0},{0,1},{0,0}}]", "True"),
      ("OrthogonalMatrixQ[{{1,0,0},{0,1,0}}]", "True"),
      ("OrthogonalMatrixQ[{{0.6,0.8}}]", "True"),
      ("OrthogonalMatrixQ[{{1,0}}]", "True"),
      (
        "OrthogonalMatrixQ[{{0.60000000000001,0.8},{-0.8,0.6}}]",
        "True",
      ),
      ("OrthogonalMatrixQ[RotationMatrix[0.3]]", "True"),
      ("OrthogonalMatrixQ[N[RotationMatrix[1/3,{1,2,3}]]]", "True"),
      ("UnitaryMatrixQ[{{0.6,0.8 I},{0.8 I,0.6}}]", "True"),
      ("UnitaryMatrixQ[{{1,0},{0,1},{0,0}}]", "True"),
      ("UnitaryMatrixQ[{{1,0,0},{0,1,0}}]", "True"),
      ("OrthogonalMatrixQ[{{1},{0}}]", "True"),
      ("OrthogonalMatrixQ[{{0.,1.},{1.,0.}}]", "True"),
      ("Det[VandermondeMatrix[{a,c,a}]]", "-(-a + c)^2"),
      ("Det[VandermondeMatrix[{a,a,b,b}]]", "(-a + b)^4"),
      (
        "MatrixExp[{{0,-1,0},{1,0,0},{0,0,1}}]",
        "{{1/(2*E^I) + E^I/2, (-1/2*I)/E^I + (I/2)*E^I, 0}, {(I/2)/E^I - (I/2)*E^I, 1/(2*E^I) + E^I/2, 0}, {0, 0, E}}",
      ),
      (
        "MatrixExp[{{4,-8,1},{5,-9,1},{4,-6,-1}} c][[1,3]]",
        "-E^(-3*c) + E^(-2*c)",
      ),
      (
        "JordanDecomposition[{{1,1,0},{0,1,0},{0,0,2}}]",
        "{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{1, 1, 0}, {0, 1, 0}, {0, 0, 2}}}",
      ),
      (
        "MatrixExp[{{a,b},{-b,a}}]",
        "{{E^a*Cos[b], E^a*Sin[b]}, {-(E^a*Sin[b]), E^a*Cos[b]}}",
      ),
      (
        "MatrixExp[{{a,b},{-b,a}} t]",
        "{{E^(a*t)*Cos[b*t], E^(a*t)*Sin[b*t]}, {-(E^(a*t)*Sin[b*t]), E^(a*t)*Cos[b*t]}}",
      ),
      (
        "MatrixExp[{{0,1},{-w^2,0}}]",
        "{{1/(2*E^(I*w)) + E^(I*w)/2, (I/2)/(E^(I*w)*w) - ((I/2)*E^(I*w))/w}, {((-1/2*I)*w)/E^(I*w) + (I/2)*E^(I*w)*w, 1/(2*E^(I*w)) + E^(I*w)/2}}",
      ),
      (
        "MatrixExp[{{0,1},{-t^2,0}}]",
        "{{1/(2*E^(I*t)) + E^(I*t)/2, (I/2)/(E^(I*t)*t) - ((I/2)*E^(I*t))/t}, {((-1/2*I)*t)/E^(I*t) + (I/2)*E^(I*t)*t, 1/(2*E^(I*t)) + E^(I*t)/2}}",
      ),
      (
        "MatrixExp[{{0,1,0},{-1,0,0},{0,0,1}} t]",
        "{{Cos[t], Sin[t], 0}, {-Sin[t], Cos[t], 0}, {0, 0, E^t}}",
      ),
      (
        "MatrixExp[{{0,1,0},{-4,0,0},{0,0,1}} t]",
        "{{Cos[2*t], Sin[2*t]/2, 0}, {-2*Sin[2*t], Cos[2*t], 0}, {0, 0, E^t}}",
      ),
      (
        "MatrixExp[{{0,1},{-2,-2}} t]",
        "{{Cos[t]/E^t + Sin[t]/E^t, Sin[t]/E^t}, {(-2*Sin[t])/E^t, Cos[t]/E^t - Sin[t]/E^t}}",
      ),
    ]);
  }

  #[test]
  fn symbolic_eigenvalues_and_linear_systems() {
    same(&[
      (
        "LinearSolve[{{a,b},{c,d}},{x,y}]",
        "{(d*x - b*y)/(-(b*c) + a*d), (c*x - a*y)/(b*c - a*d)}",
      ),
      (
        "LinearSolve[{{a,b},{b,a}},{1,0}]",
        "{a/(a^2 - b^2), b/(-a^2 + b^2)}",
      ),
      (
        "RowReduce[{{a,b,1},{c,d,2}}]",
        "{{1, 0, (-2*b + d)/(-(b*c) + a*d)}, {0, 1, (2*a - c)/(-(b*c) + a*d)}}",
      ),
      (
        "LinearSolve[{{x^2,b},{c,d}},{1,2}]",
        "{(2*b - d)/(b*c - d*x^2), (c - 2*x^2)/(b*c - d*x^2)}",
      ),
      (
        "LinearSolve[{{1,a},{a,1}},{1,0}]",
        "{-(-1 + a^2)^(-1), a/(-1 + a^2)}",
      ),
      (
        "LinearSolve[{{a,b},{c,d}},{-1,2}]",
        "{(-2*b - d)/(-(b*c) + a*d), (2*a + c)/(-(b*c) + a*d)}",
      ),
      (
        "LinearSolve[{{a,b},{c,d}},{x,0}]",
        "{(d*x)/(-(b*c) + a*d), (c*x)/(b*c - a*d)}",
      ),
      (
        "LinearSolve[{{a,b},{c,d}},{{1,0},{0,1}}]",
        "{{d/(-(b*c) + a*d), b/(b*c - a*d)}, {c/(b*c - a*d), a/(-(b*c) + a*d)}}",
      ),
      ("Eigenvalues[{{0,1},{-w^2,0}}]", "{(-I)*w, I*w}"),
      ("Eigenvalues[{{0,t},{-t w^2,0}}]", "{(-I)*t*w, I*t*w}"),
      ("Eigenvalues[{{0,1},{-w,0}}]", "{(-I)*Sqrt[w], I*Sqrt[w]}"),
      (
        "Eigenvalues[{{0,1},{-k/m,0}}]",
        "{((-I)*Sqrt[k])/Sqrt[m], (I*Sqrt[k])/Sqrt[m]}",
      ),
      ("Eigenvectors[{{0,1},{-w^2,0}}]", "{{I/w, 1}, {(-I)/w, 1}}"),
      (
        "Eigenvalues[{{0,a},{-b,0}}]",
        "{(-I)*Sqrt[a]*Sqrt[b], I*Sqrt[a]*Sqrt[b]}",
      ),
      (
        "Eigenvalues[{{0,1},{a/b,0}}]",
        "{-(Sqrt[a]/Sqrt[b]), Sqrt[a]/Sqrt[b]}",
      ),
      ("Eigenvalues[{{0,1},{-4 w^2,0}}]", "{(-2*I)*w, (2*I)*w}"),
      (
        "Eigenvalues[{{0,1},{-2 w,0}}]",
        "{(-I)*Sqrt[2]*Sqrt[w], I*Sqrt[2]*Sqrt[w]}",
      ),
      (
        "Eigenvalues[{{0,1},{-(a+b),0}}]",
        "{-Sqrt[-a - b], Sqrt[-a - b]}",
      ),
      (
        "Eigenvalues[{{0,1,0},{-w^2,0,0},{0,0,1}}]",
        "{1, (-I)*w, I*w}",
      ),
      (
        "Eigenvalues[{{0,-c,b},{c,0,-a},{-b,a,0}}]",
        "{0, -Sqrt[-a^2 - b^2 - c^2], Sqrt[-a^2 - b^2 - c^2]}",
      ),
      ("Eigenvalues[{{a,1},{-w^2,a}}]", "{a - I*w, a + I*w}"),
      (
        "Eigenvectors[{{0,1},{-k,0}}]",
        "{{I/Sqrt[k], 1}, {(-I)/Sqrt[k], 1}}",
      ),
      (
        "Eigenvectors[{{0,1},{-k/m,0}}]",
        "{{(I*Sqrt[m])/Sqrt[k], 1}, {((-I)*Sqrt[m])/Sqrt[k], 1}}",
      ),
      (
        "Eigenvalues[{{0,a,0},{a,0,b},{0,b,0}}]",
        "{0, -Sqrt[a^2 + b^2], Sqrt[a^2 + b^2]}",
      ),
      (
        "Eigenvalues[{{0,1,0,0},{-k,0,k,0},{0,0,0,1},{k,0,-k,0}}]",
        "{0, 0, (-I)*Sqrt[2]*Sqrt[k], I*Sqrt[2]*Sqrt[k]}",
      ),
      (
        "Eigenvalues[{{0,1,0},{0,0,1},{0,-w^2,0}}]",
        "{0, (-I)*w, I*w}",
      ),
      (
        "MatrixExp[{{0,1},{-w^2,0}} t]",
        "{{1/(2*E^(I*t*w)) + E^(I*t*w)/2, (I/2)/(E^(I*t*w)*w) - ((I/2)*E^(I*t*w))/w}, {((-1/2*I)*w)/E^(I*t*w) + (I/2)*E^(I*t*w)*w, 1/(2*E^(I*t*w)) + E^(I*t*w)/2}}",
      ),
    ]);
  }

  #[test]
  fn together_denominator_signs() {
    same(&[
      (
        "Together[(x + (x - a*y)/(-1 + a^2))/a]",
        "(a*x - y)/(-1 + a^2)",
      ),
      ("Together[(1/a-1/b)/(1/a+1/b)]", "(-a + b)/(a + b)"),
      ("Together[(d-(b c)/a)^-1]", "a/(-(b*c) + a*d)"),
      (
        "Together[(y-(c x)/a)/(d-(b c)/a)]",
        "(-(c*x) + a*y)/(-(b*c) + a*d)",
      ),
      (
        "Together[(x-b (y-(c x)/a)/(d-(b c)/a))/a]",
        "(d*x - b*y)/(-(b*c) + a*d)",
      ),
      ("Together[(2-b/a)/(a-b^2/a)]", "(2*a - b)/(a^2 - b^2)"),
      ("Simplify[(2-b/a)/(a-b^2/a)]", "(2*a - b)/(a^2 - b^2)"),
      (
        "Simplify[(x + (x - a*y)/(-1 + a^2))/a]",
        "(a*x - y)/(-1 + a^2)",
      ),
      (
        "Numerator[Together[(x-b (y-(c x)/a)/(d-(b c)/a))/a]]",
        "d*x - b*y",
      ),
      (
        "RowReduce[{{a,b,1},{c,d,2}}]",
        "{{1, 0, (-2*b + d)/(-(b*c) + a*d)}, {0, 1, (2*a - c)/(-(b*c) + a*d)}}",
      ),
      ("Together[1/(d-c/a)]", "a/(-c + a*d)"),
      ("Together[1/(a-b/c)]", "c/(-b + a*c)"),
      ("Together[(x-y/a)/(z-w/a)]", "(a*x - y)/(-w + a*z)"),
      ("Together[a/(a d-b c)]", "a/(-(b*c) + a*d)"),
      ("Together[a/(a d-c)]", "a/(-c + a*d)"),
      ("Together[a/(c-a d)]", "-(a/(-c + a*d))"),
      ("Together[-(a/(b c-a d))]", "a/(-(b*c) + a*d)"),
      ("Cancel[a/(c-a d)]", "-(a/(-c + a*d))"),
      ("Together[a/(c-a d)+1]", "(-a - c + a*d)/(-c + a*d)"),
      ("Together[a/(b^2-a c)]", "-(a/(-b^2 + a*c))"),
      ("Together[a/(b-a+a c)]", "a/(-a + b + a*c)"),
      ("Together[a/(x-x y)]", "-(a/(x*(-1 + y)))"),
      ("Together[a b/(c-a d)]", "-((a*b)/(-c + a*d))"),
      ("Together[a^2/(c-a d)]", "-(a^2/(-c + a*d))"),
      ("Together[-a/(a d-c)]", "-(a/(-c + a*d))"),
      ("Together[Sqrt[a]/(c-a d)]", "-(Sqrt[a]/(-c + a*d))"),
      ("Together[a/(b-a c)]", "-(a/(-b + a*c))"),
      ("Together[c/(b-a c)]", "-(c/(-b + a*c))"),
      ("Together[a b/(b-a c)]", "-((a*b)/(-b + a*c))"),
      ("Together[d/(c-a d)]", "-(d/(-c + a*d))"),
      ("Together[d/(d-a c)]", "d/(-(a*c) + d)"),
      ("Together[b/(c-b d)]", "-(b/(-c + b*d))"),
      ("Together[d/(c-b d)]", "-(d/(-c + b*d))"),
      ("Together[a b/(c-b d)]", "-((a*b)/(-c + b*d))"),
      ("Together[c/(b-c d)]", "-(c/(-b + c*d))"),
      ("Together[d/(b-c d)]", "-(d/(-b + c*d))"),
      ("Together[c/(b^2-a c)]", "-(c/(-b^2 + a*c))"),
      ("Together[a b/(b^2-a c)]", "-((a*b)/(-b^2 + a*c))"),
      ("Together[b/(b-a+a c)]", "b/(-a + b + a*c)"),
      ("Together[c/(b-a+a c)]", "c/(-a + b + a*c)"),
      ("Together[d/(b-a+a c)]", "d/(-a + b + a*c)"),
      ("Together[x/(b-a+a c)]", "x/(-a + b + a*c)"),
      ("Together[z/(b-a+a c)]", "z/(-a + b + a*c)"),
      ("Together[a b/(b-a+a c)]", "(a*b)/(-a + b + a*c)"),
      ("Together[x^2/(b-a+a c)]", "x^2/(-a + b + a*c)"),
      ("Together[c/(c-a b)]", "c/(-(a*b) + c)"),
      ("Together[b/(a-b c)]", "-(b/(-a + b*c))"),
      ("Together[c/(a-b c)]", "-(c/(-a + b*c))"),
      ("Together[x/(x-a b)]", "x/(-(a*b) + x)"),
      ("Together[x^2/(x-a b)]", "x^2/(-(a*b) + x)"),
      ("Together[x/(a-x y)]", "-(x/(-a + x*y))"),
      ("Together[x^2/(a-x y)]", "-(x^2/(-a + x*y))"),
      ("Together[c/(c+d-a b)]", "c/(-(a*b) + c + d)"),
      ("Together[d/(c+d-a b)]", "d/(-(a*b) + c + d)"),
      ("Together[(x+y)/(a-c y)]", "(-x - y)/(-a + c*y)"),
      ("Together[(b+c)/(a-c y)]", "(-b - c)/(-a + c*y)"),
      ("Together[(b-c)/(a-c y)]", "(-b + c)/(-a + c*y)"),
      ("Together[(1+c)/(a-c y)]", "(-1 - c)/(-a + c*y)"),
      ("Together[(1-c)/(a-c y)]", "(-1 + c)/(-a + c*y)"),
      ("Together[(c-1)/(a-c y)]", "(1 - c)/(-a + c*y)"),
      ("Together[(c+d)/(a-c y)]", "(-c - d)/(-a + c*y)"),
      ("Together[(d-c)/(a-c y)]", "(c - d)/(-a + c*y)"),
      ("Together[(y-b)/(a-c y)]", "(b - y)/(-a + c*y)"),
      ("Together[(1-y)/(x-y)]", "(-1 + y)/(-x + y)"),
      ("Simplify[(b-d y)/(-a+c y)]", "(-b + d*y)/(a - c*y)"),
      (
        "MatrixExp[{{1,2},{3,2}} c]",
        "{{3/(5*E^c) + (2*E^(4*c))/5, -2/(5*E^c) + (2*E^(4*c))/5}, {-3/(5*E^c) + (3*E^(4*c))/5, 2/(5*E^c) + (3*E^(4*c))/5}}",
      ),
      (
        "MatrixExp[{{1,2,0},{2,1,0},{0,0,5}} t]",
        "{{1/(2*E^t) + E^(3*t)/2, -1/2*1/E^t + E^(3*t)/2, 0}, {-1/2*1/E^t + E^(3*t)/2, 1/(2*E^t) + E^(3*t)/2, 0}, {0, 0, E^(5*t)}}",
      ),
      (
        "MatrixPower[{{a,b},{b,a}},n]",
        "{{(a - b)^n/2 + (a + b)^n/2, -1/2*(a - b)^n + (a + b)^n/2}, {-1/2*(a - b)^n + (a + b)^n/2, (a - b)^n/2 + (a + b)^n/2}}",
      ),
      ("Together[y/(y^2-x)]", "y/(-x + y^2)"),
      ("Together[y/(x^2-y^2)]", "-(y/(-x^2 + y^2))"),
      ("Together[y^3/(x^2-y^2)]", "-(y^3/(-x^2 + y^2))"),
      ("Together[3 a/(b-a c)]", "(-3*a)/(-b + a*c)"),
      ("Together[3 d y/(b-c y)]", "(-3*d*y)/(-b + c*y)"),
      ("Together[a/(2 b-4 a c)]", "-1/2*a/(-b + 2*a*c)"),
      (
        "List@@(z/((x-y)(a-z b)))",
        "{(x - y)^(-1), z, (a - b*z)^(-1)}",
      ),
      (
        "List@@(z/((y-x)(b-z a)))",
        "{(-x + y)^(-1), z, (b - a*z)^(-1)}",
      ),
      ("Variables[z/((x-y)(a-z b))]", "{x, y, z, a, b}"),
      (
        "Together[z/((x-y)(a-z b))+1]",
        "-((-(a*x) + a*y - z + b*x*z - b*y*z)/((x - y)*(a - b*z)))",
      ),
      ("Together[z x/(a-z b)]", "-((x*z)/(-a + b*z))"),
      ("Together[z y/(a-z b)]", "-((y*z)/(-a + b*z))"),
      ("Together[z (x-y)/(a-z b)]", "-(((x - y)*z)/(-a + b*z))"),
      ("Together[z (x+y)/(a-z b)]", "-(((x + y)*z)/(-a + b*z))"),
      ("Together[1/(c-a d)+a]", "(-1 - a*c + a^2*d)/(-c + a*d)"),
      ("Together[b+a/(c-a d)]", "(-a - b*c + a*b*d)/(-c + a*d)"),
      (
        "Together[d/(c-a d)+1/b]",
        "-((-c + a*d - b*d)/(b*(c - a*d)))",
      ),
      ("Together[(1/a-1/b)/(c-b d)]", "(a - b)/(a*b*(-c + b*d))"),
      ("Together[(1-x/y)/(1+x/y)]", "(-x + y)/(x + y)"),
      ("Together[(x/y-1)/(1+x/y)]", "(x - y)/(x + y)"),
      ("List@@(z/(a-z b))", "{z, (a - b*z)^(-1)}"),
      ("List@@(w z/(a-z b))", "{w, z, (a - b*z)^(-1)}"),
      ("List@@(y/(a-x y))", "{y, (a - x*y)^(-1)}"),
      ("Together[1/(c(b-a c))]", "-(1/(c*(-b + a*c)))"),
      ("Together[a/(c(b-a c))]", "-(a/(c*(-b + a*c)))"),
      ("Together[b/(c(b-a c))]", "-(b/(c*(-b + a*c)))"),
      ("Together[z/(c(b-a c))]", "-(z/(c*(-b + a*c)))"),
      ("Together[1/(a(b-a c))]", "-(1/(a*(-b + a*c)))"),
      ("Together[b/(a(b-a c))]", "-(b/(a*(-b + a*c)))"),
      ("Together[c/(a(b-a c))]", "-(c/(a*(-b + a*c)))"),
      ("Together[z/(a(b-a c))]", "-(z/(a*(-b + a*c)))"),
      ("Together[1/((a-b)(c-a))]", "-(1/((a - b)*(a - c)))"),
      ("Together[1/((a-c)(b-c))]", "-(1/((a - c)*(-b + c)))"),
      ("Together[a/((a-c)(b-c))]", "-(a/((a - c)*(-b + c)))"),
      ("Together[c/((a-c)(b-c))]", "-(c/((a - c)*(-b + c)))"),
      ("Together[z/((a-c)(b-c))]", "-(z/((a - c)*(-b + c)))"),
      ("Together[1/((c-a)(c-b))]", "-(1/((a - c)*(-b + c)))"),
      ("Together[a/((c-a)(c-b))]", "-(a/((a - c)*(-b + c)))"),
      ("Together[z/((c-a)(c-b))]", "-(z/((a - c)*(-b + c)))"),
      ("Together[1/((1+a)(b-a c))]", "-(1/((1 + a)*(-b + a*c)))"),
      ("Together[a/((1+a)(b-a c))]", "-(a/((1 + a)*(-b + a*c)))"),
      ("Together[b/((1+a)(b-a c))]", "-(b/((1 + a)*(-b + a*c)))"),
      ("Together[c/((1+a)(b-a c))]", "-(c/((1 + a)*(-b + a*c)))"),
      ("Together[z/((1+a)(b-a c))]", "-(z/((1 + a)*(-b + a*c)))"),
      ("Together[1/(x(c-a))]", "-(1/((a - c)*x))"),
      ("Together[a/(2(b-a c))]", "-1/2*a/(-b + a*c)"),
      ("Together[c/(2(b-a c))]", "-1/2*c/(-b + a*c)"),
      ("Variables[d/(c-a d)+1/b]", "{b, d, c, a}"),
      ("Variables[z/((x-y)(a-z b))+1]", "{x, y, z, a, b}"),
      (
        "Together[1/b+d/(c-a d)]",
        "-((-c + a*d - b*d)/(b*(c - a*d)))",
      ),
      (
        "Together[1/z+a/(c-a d)]",
        "-((-c + a*d - a*z)/((c - a*d)*z))",
      ),
      (
        "LinearSolve[{{a,b},{c,d}},{1,2}]",
        "{(-2*b + d)/(-(b*c) + a*d), (2*a - c)/(-(b*c) + a*d)}",
      ),
      (
        "LinearSolve[{{a,b},{c,d}},{1,0}]",
        "{d/(-(b*c) + a*d), c/(b*c - a*d)}",
      ),
    ]);
  }

  #[test]
  fn joint_and_discrete_limits() {
    same(&[
      ("Limit[x+y,{x,y}->{1,2}]", "3"),
      ("Limit[Sin[x y]/(x y),{x,y}->{0,0}]", "1"),
      ("Limit[Sin[x y]/x,{x,y}->{0,0}]", "0"),
      ("Limit[(x y)/(x^2+y^2),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(x^2 y^2)/(x^2+y^2),{x,y}->{0,0}]", "0"),
      ("Limit[x^2/(x^2+y^2),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(x^2 y)/(x^4+y^2),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(x^4+y^4)/(x^2+y^2),{x,y}->{0,0}]", "0"),
      ("Limit[x/y,{x,y}->{0,1}]", "0"),
      ("Limit[1/(x y),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[1/x,{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[-1/(x^2+y^2),{x,y}->{0,0}]", "-Infinity"),
      ("Limit[Exp[-1/(x^2+y^2)],{x,y}->{0,0}]", "0"),
      ("Limit[(1-Cos[x y])/(x^2 y^2),{x,y}->{0,0}]", "1/2"),
      ("Limit[(1-Cos[x^2+y^2])/(x^2+y^2)^2,{x,y}->{0,0}]", "1/2"),
      ("Limit[Sqrt[x^2+y^2],{x,y}->{0,0}]", "0"),
      ("Limit[x y/Sqrt[x^2+y^2],{x,y}->{0,0}]", "0"),
      ("Limit[x/Sqrt[x^2+y^2],{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(x+y) Sin[1/x],{x,y}->{0,0}]", "0"),
      ("Limit[x Log[x^2+y^2],{x,y}->{0,0}]", "0"),
      ("Limit[Log[x^2+y^2],{x,y}->{0,0}]", "-Infinity"),
      ("Limit[(x^2-y^2)/(x-y),{x,y}->{1,1}]", "2"),
      ("Limit[(x^3-y^3)/(x-y),{x,y}->{0,0}]", "0"),
      ("Limit[ArcTan[y/x],{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[ArcTan[y/x],{x,y}->{1,1}]", "Pi/4"),
      ("Limit[Tan[x+y]/(x+y),{x,y}->{0,0}]", "1"),
      ("Limit[(E^(x y)-1)/(x y),{x,y}->{0,0}]", "1"),
      ("Limit[(x y)^2/(x^4+y^4),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(x^3 y)/(x^6+y^2),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(x^4 y)/(x^6+y^2),{x,y}->{0,0}]", "0"),
      ("Limit[x^2+a y,{x,y}->{a,b}]", "a^2 + a*b"),
      ("Limit[(a x y)/(x^2+y^2),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(a x^2 y)/(x^2+y^2),{x,y}->{0,0}]", "0"),
      ("Limit[1/(x^2+y^2),{x,y}->{Infinity,Infinity}]", "0"),
      ("Limit[x+y,{x,y}->{Infinity,Infinity}]", "Infinity"),
      ("Limit[x-y,{x,y}->{Infinity,Infinity}]", "Indeterminate"),
      ("Limit[x/y,{x,y}->{Infinity,Infinity}]", "Indeterminate"),
      ("Limit[(x+y)/(x^2+y^2),{x,y}->{Infinity,Infinity}]", "0"),
      ("Limit[x y,{x,y}->{0,Infinity}]", "Indeterminate"),
      ("Limit[x/y,{x,y}->{1,Infinity}]", "0"),
      ("Limit[Sin[x]/y,{x,y}->{Infinity,Infinity}]", "0"),
      ("Limit[{x,y,x/y},{x,y}->{1,2}]", "{1, 2, 1/2}"),
      ("Limit[x y z/(x^2+y^2+z^2),{x,y,z}->{0,0,0}]", "0"),
      (
        "Limit[(x y+y z)/(x^2+y^2+z^2),{x,y,z}->{0,0,0}]",
        "Indeterminate",
      ),
      ("Limit[5,{x,y}->{0,0}]", "5"),
      ("Limit[x,{x,y}->{0,0}]", "0"),
      ("Limit[x+y,{x}->{2}]", "2 + y"),
      ("Limit[x^y,{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[x^y,{x,y}->{2,3}]", "8"),
      ("Limit[Abs[x]+Abs[y],{x,y}->{0,0}]", "0"),
      ("Limit[Abs[x y]/(Abs[x]+Abs[y]),{x,y}->{0,0}]", "0"),
      (
        "Limit[(x-y)/(x+y),x->0,y->0]",
        "Limit[(x - y)/(x + y), x -> 0, y -> 0]",
      ),
      (
        r#"Limit[(x-y)/(x+y),{x,y}->{0,0},Direction->"FromAbove"]"#,
        "Indeterminate",
      ),
      (
        r#"Limit[1/(x+y),{x,y}->{0,0},Direction->"FromAbove"]"#,
        "Infinity",
      ),
      ("Limit[Floor[x]+y,{x,y}->{1,0}]", "Indeterminate"),
      ("Limit[(x^2+y^2)/(Sqrt[x^2+y^2+1]-1),{x,y}->{0,0}]", "2"),
      ("Limit[(x-1)^2 (y-2)/((x-1)^2+(y-2)^2),{x,y}->{1,2}]", "0"),
      ("Limit[Sin[x]/x Cos[y],{x,y}->{0,0}]", "1"),
      ("Limit[Sin[x] Sin[y]/(x y),{x,y}->{0,0}]", "1"),
      ("Limit[(x^3+x y^2)/(x^2+y^2),{x,y}->{0,0}]", "0"),
      (
        "Limit[(x^2+x y+y^2)/(x^2+y^2),{x,y}->{0,0}]",
        "Indeterminate",
      ),
      ("Limit[(x^3-3 x y^2)/(x^2+x y+y^2),{x,y}->{0,0}]", "0"),
      ("Limit[(x y^3)/(x^2+y^6),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(x^2 y^3)/(x^4+y^4),{x,y}->{0,0}]", "0"),
      ("Limit[(x^2 y^2)/(x^4+y^4),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[Sin[x^2+y^2]/Sqrt[x^2+y^2],{x,y}->{0,0}]", "0"),
      ("Limit[Sin[Sqrt[x^2+y^2]]/Sqrt[x^2+y^2],{x,y}->{0,0}]", "1"),
      ("Limit[(x^2+y^2) Log[x^2+y^2],{x,y}->{0,0}]", "0"),
      ("Limit[(x^2+y^2)^(x^2 y^2),{x,y}->{0,0}]", "1"),
      ("Limit[Sin[x-y]/(x-y),{x,y}->{0,0}]", "1"),
      ("Limit[Log[1+x y]/(x y),{x,y}->{0,0}]", "1"),
      ("Limit[(Sqrt[x y+1]-1)/(x y),{x,y}->{0,0}]", "1/2"),
      ("Limit[(Sqrt[x y+4]-2)/(x y),{x,y}->{0,0}]", "1/4"),
      ("Limit[(1-Cos[x])/(x^2+y^2),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(x-Sin[x])/(x^2+y^2),{x,y}->{0,0}]", "0"),
      ("Limit[(1-Cos[x] Cos[y])/(x^2+y^2),{x,y}->{0,0}]", "1/2"),
      ("Limit[x/(x+y),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[x^2/(x+y),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(x^2+y^2)/(x+y),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[x y/(x+y),{x,y}->{0,0}]", "Indeterminate"),
      (
        r#"Limit[x y/(x+y),{x,y}->{0,0},Direction->"FromAbove"]"#,
        "0",
      ),
      ("Limit[1/(x-y),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[1/(x-y)^2,{x,y}->{0,0}]", "Infinity"),
      ("Limit[1/Abs[x-y],{x,y}->{0,0}]", "Infinity"),
      ("Limit[Abs[x-y]/(x-y),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(x^2-y^2)/Sqrt[x^2+y^2],{x,y}->{0,0}]", "0"),
      ("Limit[(x-1)(y-1)/(Abs[x-1]+Abs[y-1]),{x,y}->{1,1}]", "0"),
      ("Limit[Exp[-1/(x^2+y^2)]/(x^2+y^2),{x,y}->{0,0}]", "0"),
      ("Limit[Tanh[1/(x^2+y^2)],{x,y}->{0,0}]", "1"),
      ("Limit[ArcTan[1/(x^2+y^2)],{x,y}->{0,0}]", "Pi/2"),
      ("Limit[ArcTan[1/(x y)],{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[Cos[1/x] y,{x,y}->{0,0}]", "0"),
      ("Limit[Cos[1/x],{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[x Cos[1/y]+y Sin[1/x],{x,y}->{0,0}]", "0"),
      (
        "Limit[(x+y+z)^2/(x^2+y^2+z^2),{x,y,z}->{0,0,0}]",
        "Indeterminate",
      ),
      (
        "Limit[(x y z)/(x^3+y^3+z^3),{x,y,z}->{0,0,0}]",
        "Indeterminate",
      ),
      ("Limit[(x^2 y^2 z^2)/(x^2+y^2+z^2),{x,y,z}->{0,0,0}]", "0"),
      (
        "Limit[(x^2+y^2-z^2)/(x^2+y^2+z^2),{x,y,z}->{0,0,0}]",
        "Indeterminate",
      ),
      ("Limit[Sin[x y z]/(x y z),{x,y,z}->{0,0,0}]", "1"),
      (
        "Limit[(x^2+2 x y+y^2)/(x^2+y^2),{x,y}->{0,0}]",
        "Indeterminate",
      ),
      ("Limit[(1+x)^(1/y),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[(1+x y)^(1/(x y)),{x,y}->{0,0}]", "E"),
      ("Limit[x^2+y^2/(1+x),{x,y}->{-1,0}]", "Indeterminate"),
      ("Limit[(x-y)/(x^2-y^2),{x,y}->{2,2}]", "1/4"),
      ("Limit[(x^2-1)/(y-1),{x,y}->{1,1}]", "Indeterminate"),
      ("Limit[Max[x,y],{x,y}->{1,2}]", "2"),
      ("Limit[If[x>y,1,0],{x,y}->{0,0}]", "Indeterminate"),
      (
        "Limit[Piecewise[{{1,x>y}},0],{x,y}->{0,0}]",
        "Indeterminate",
      ),
      (
        "Limit[(1+1/x)^y,{x,y}->{Infinity,Infinity}]",
        "Indeterminate",
      ),
      (
        "Limit[E^(-x) y,{x,y}->{Infinity,Infinity}]",
        "Indeterminate",
      ),
      ("Limit[E^(-x)+1/y,{x,y}->{Infinity,Infinity}]", "0"),
      (
        "Limit[(x^2+y)/(x+y^2),{x,y}->{Infinity,Infinity}]",
        "Indeterminate",
      ),
      ("Limit[x y,{x,y}->{Infinity,Infinity}]", "Infinity"),
      ("Limit[x y,{x,y}->{Infinity,-Infinity}]", "-Infinity"),
      ("Limit[1/x+1/y,{x,y}->{Infinity,-Infinity}]", "0"),
      (
        "Limit[Sin[x+y],{x,y}->{Infinity,Infinity}]",
        "Indeterminate",
      ),
      ("Limit[x^2-y^2,{x,y}->{a,b}]", "a^2 - b^2"),
      ("Limit[Gamma[x+y],{x,y}->{1,1}]", "1"),
      ("Limit[Sqrt[x-y],{x,y}->{0,0}]", "0"),
      ("Limit[(x^4-y^4)/(x^2+y^2),{x,y}->{0,0}]", "0"),
      ("Limit[Tan[x y]/(x^2+y^2),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[Tan[x^2 y]/(x^2+y^2),{x,y}->{0,0}]", "0"),
      ("Limit[I x+y,{x,y}->{1,1}]", "1 + I"),
      ("Limit[x y^2/(x^2+y^4),{x,y}->{0,0}]", "Indeterminate"),
      ("Limit[x^2 y/(x^2+y^4),{x,y}->{0,0}]", "0"),
      ("DiscreteLimit[n Sin[2 Pi n]+1/n,n->Infinity]", "0"),
      ("DiscreteLimit[Mod[n,2],n->Infinity]", "Indeterminate"),
      (
        "DiscreteLimit[Sin[Pi Sqrt[n^2+1]],n->Infinity]",
        "DiscreteLimit[Sin[Sqrt[1 + n^2]*Pi], n -> Infinity]",
      ),
      (
        "DiscreteLimit[a^n,n->Infinity]",
        "ConditionalExpression[Infinity, Log[a] > 0]",
      ),
      ("Limit[x+y,{x,y}->3]", "6"),
      ("Limit[x+y,{x,y}->{1,2},{3}]", "3"),
      ("Limit[x^2,x->2,y->3]", "Limit[x^2, x -> 2, y -> 3]"),
      ("Limit[x^2,x->2,Foo->3]", "Limit[x^2, x -> 2, Foo -> 3]"),
      ("Limit[x^2,x->2,3]", "Limit[x^2, x -> 2, 3]"),
    ]);
  }

  #[test]
  fn pythagorean_folds_in_several_arguments() {
    same(&[
      (
        "Simplify[Sin[a]^2 Sin[b]^2+Cos[a]^2 Sin[b]^2+Cos[b]^2-1]",
        "0",
      ),
      (
        "Simplify[Sin[a]^2 Sin[b]^2+Cos[a]^2 Sin[b]^2+Cos[b]^2+x]",
        "1 + x",
      ),
      (
        "Simplify[Cosh[a]^2 Cosh[b]^2-Sinh[a]^2 Cosh[b]^2-Sinh[b]^2]",
        "1",
      ),
      (
        "Simplify[(1-Sin[a]^2)(1-Sin[b]^2)+Sin[b]^2 Cos[a]^2]",
        "Cos[a]^2",
      ),
      (
        "OrthogonalMatrixQ[{{Cos[a],-Sin[a],0},{Sin[a],Cos[a],0},{0,0,1}}]",
        "True",
      ),
      (
        "OrthogonalMatrixQ[RotationMatrix[a,{0,0,1}].RotationMatrix[b,{1,0,0}]]",
        "True",
      ),
      ("OrthogonalMatrixQ[EulerMatrix[{a,b,c}]]", "True"),
      (
        "Simplify[Sin[t]^2 Cos[p]^2+Sin[t]^2 Sin[p]^2-1]",
        "-Cos[t]^2",
      ),
      (
        "Simplify[1-Sin[t]^2 Cos[p]^2-Sin[t]^2 Sin[p]^2]",
        "Cos[t]^2",
      ),
      (
        "Simplify[Cosh[a]^2 Cosh[b]^2+Sinh[a]^2 Sinh[b]^2-Sinh[a]^2 Cosh[b]^2-Cosh[a]^2 Sinh[b]^2]",
        "1",
      ),
      (
        "Simplify[Cosh[a]^2 Cos[b]^2+Cosh[a]^2 Sin[b]^2-Sinh[a]^2]",
        "1",
      ),
      ("Simplify[Cosh[a]^2+Sinh[a]^2]", "Cosh[2*a]"),
      ("OrthogonalMatrixQ[RotationMatrix[a,{0,1,0}]]", "True"),
    ]);
  }
}

mod issue_4212_derivatives_of_spherical_bessel_functions {
  use super::*;

  // The spherical Bessel functions have their derivative in the argument, and
  // `Derivative[0, 1][f]` of a built-in function is a pure function. A multiple
  // of a sum of calls takes its place in a sum by its last call.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "D[SphericalBesselJ[2, y], y]",
        "-1/2*SphericalBesselJ[2, y]/y + (SphericalBesselJ[1, y] - SphericalBesselJ[3, y])/2",
      ),
      (
        "D[SphericalBesselY[2, y], y]",
        "-1/2*SphericalBesselY[2, y]/y + (SphericalBesselY[1, y] - SphericalBesselY[3, y])/2",
      ),
      (
        "D[SphericalHankelH1[2, y], y]",
        "-1/2*SphericalHankelH1[2, y]/y + (SphericalHankelH1[1, y] - SphericalHankelH1[3, y])/2",
      ),
      (
        "D[SphericalHankelH2[2, y], y]",
        "-1/2*SphericalHankelH2[2, y]/y + (SphericalHankelH2[1, y] - SphericalHankelH2[3, y])/2",
      ),
      (
        "D[SphericalBesselJ[n, y], y]",
        "-1/2*SphericalBesselJ[n, y]/y + (SphericalBesselJ[-1 + n, y] - SphericalBesselJ[1 + n, y])/2",
      ),
      (
        "D[SphericalBesselY[n, y], y]",
        "-1/2*SphericalBesselY[n, y]/y + (SphericalBesselY[-1 + n, y] - SphericalBesselY[1 + n, y])/2",
      ),
      (
        "D[SphericalHankelH1[n, y], y]",
        "-1/2*SphericalHankelH1[n, y]/y + (SphericalHankelH1[-1 + n, y] - SphericalHankelH1[1 + n, y])/2",
      ),
      (
        "D[SphericalHankelH2[n, y], y]",
        "-1/2*SphericalHankelH2[n, y]/y + (SphericalHankelH2[-1 + n, y] - SphericalHankelH2[1 + n, y])/2",
      ),
      (
        "D[SphericalBesselJ[0, y], y]",
        "-1/2*SphericalBesselJ[0, y]/y + (SphericalBesselJ[-1, y] - SphericalBesselJ[1, y])/2",
      ),
      (
        "D[SphericalBesselJ[n, 3 y^2], y]",
        "6*y*(-1/6*SphericalBesselJ[n, 3*y^2]/y^2 + (SphericalBesselJ[-1 + n, 3*y^2] - SphericalBesselJ[1 + n, 3*y^2])/2)",
      ),
      (
        "D[SphericalBesselJ[2, y], {y, 2}]",
        "SphericalBesselJ[2, y]/(2*y^2) - (-1/2*SphericalBesselJ[2, y]/y + (SphericalBesselJ[1, y] - SphericalBesselJ[3, y])/2)/(2*y) + (-1/2*SphericalBesselJ[1, y]/y + (SphericalBesselJ[0, y] - SphericalBesselJ[2, y])/2 + SphericalBesselJ[3, y]/(2*y) + (-SphericalBesselJ[2, y] + SphericalBesselJ[4, y])/2)/2",
      ),
      (
        "D[SphericalBesselJ[y, y], y]",
        "-1/2*SphericalBesselJ[y, y]/y + (SphericalBesselJ[-1 + y, y] - SphericalBesselJ[1 + y, y])/2 + Derivative[1, 0][SphericalBesselJ][y, y]",
      ),
      (
        "D[SphericalBesselJ[y, x], y]",
        "Derivative[1, 0][SphericalBesselJ][y, x]",
      ),
      ("SphericalBesselJ'[x]", "Derivative[1][SphericalBesselJ][x]"),
      (
        "Derivative[0, 1][SphericalBesselJ]",
        "-1/2*SphericalBesselJ[#1, #2]/#2 + (SphericalBesselJ[-1 + #1, #2] - SphericalBesselJ[1 + #1, #2])/2 & ",
      ),
      (
        "Derivative[0, 1][SphericalBesselJ][2, y]",
        "-1/2*SphericalBesselJ[2, y]/y + (SphericalBesselJ[1, y] - SphericalBesselJ[3, y])/2",
      ),
      (
        "Derivative[0, 1][SphericalBesselY][n, z]",
        "-1/2*SphericalBesselY[n, z]/z + (SphericalBesselY[-1 + n, z] - SphericalBesselY[1 + n, z])/2",
      ),
      (
        "D[y SphericalBesselJ[1, y], y]",
        "SphericalBesselJ[1, y] + y*(-1/2*SphericalBesselJ[1, y]/y + (SphericalBesselJ[0, y] - SphericalBesselJ[2, y])/2)",
      ),
      (
        "D[SphericalBesselJ[1/2, y], y]",
        "-1/2*SphericalBesselJ[1/2, y]/y + (SphericalBesselJ[-1/2, y] - SphericalBesselJ[3/2, y])/2",
      ),
      (
        "D[SphericalBesselJ[a, b x], x]",
        "b*(-1/2*SphericalBesselJ[a, b*x]/(b*x) + (SphericalBesselJ[-1 + a, b*x] - SphericalBesselJ[1 + a, b*x])/2)",
      ),
      (
        "Dt[SphericalBesselJ[2, y], y]",
        "-1/2*SphericalBesselJ[2, y]/y + (SphericalBesselJ[1, y] - SphericalBesselJ[3, y])/2",
      ),
      (
        "-f[y]/(2 y) + (f[1] - f[3])/2",
        "(f[1] - f[3])/2 - f[y]/(2*y)",
      ),
      (
        "-f[2, y]/(2 y) + (f[1, y] - f[3, y])/2",
        "-1/2*f[2, y]/y + (f[1, y] - f[3, y])/2",
      ),
      (
        "-SphericalBesselJ[2, y]/(2 y) + (SphericalBesselJ[1, y] - SphericalBesselJ[3, y])/2",
        "-1/2*SphericalBesselJ[2, y]/y + (SphericalBesselJ[1, y] - SphericalBesselJ[3, y])/2",
      ),
      (
        "-BesselJ[2, y]/(2 y) + (BesselJ[1, y] - BesselJ[3, y])/2",
        "-1/2*BesselJ[2, y]/y + (BesselJ[1, y] - BesselJ[3, y])/2",
      ),
      (
        "-Sin[y]/(2 y) + (Cos[y] - Sin[3 y])/2",
        "-1/2*Sin[y]/y + (Cos[y] - Sin[3*y])/2",
      ),
      (
        "Sin[y]/(2 y) + (Cos[y] - Sin[3 y])/2",
        "Sin[y]/(2*y) + (Cos[y] - Sin[3*y])/2",
      ),
      (
        "g[y]/y + (f[1, y] - f[3, y])/2",
        "(f[1, y] - f[3, y])/2 + g[y]/y",
      ),
      ("g[y]/y + (f[1, y] - f[3, y])", "f[1, y] - f[3, y] + g[y]/y"),
      (
        "a[y]/y + (f[1, y] - f[3, y])/2",
        "a[y]/y + (f[1, y] - f[3, y])/2",
      ),
      (
        "Derivative[0, 1][BesselJ]",
        "(BesselJ[-1 + #1, #2] - BesselJ[1 + #1, #2])/2 & ",
      ),
      (
        "Derivative[0, 1][BesselJ][2, y]",
        "(BesselJ[1, y] - BesselJ[3, y])/2",
      ),
      ("BesselJ'[x]", "Derivative[1][BesselJ][x]"),
      (
        "Derivative[0, 1][BesselI]",
        "(BesselI[-1 + #1, #2] + BesselI[1 + #1, #2])/2 & ",
      ),
      (
        "Derivative[0, 1][HankelH1]",
        "(HankelH1[-1 + #1, #2] - HankelH1[1 + #1, #2])/2 & ",
      ),
      ("Derivative[0, 1][PolyLog]", "PolyLog[-1 + #1, #2]/#2 & "),
      (
        "Derivative[0, 1][ExpIntegralE]",
        "-ExpIntegralE[-1 + #1, #2] & ",
      ),
      (
        "Sin[y]/y + (Cos[y] + Log[y])/2",
        "(Cos[y] + Log[y])/2 + Sin[y]/y",
      ),
      (
        "Tan[y]/y + (Cos[y] + Log[y])/2",
        "(Cos[y] + Log[y])/2 + Tan[y]/y",
      ),
      (
        "Sin[4 y]/y + (Cos[y] - Sin[3 y])/2",
        "(Cos[y] - Sin[3*y])/2 + Sin[4*y]/y",
      ),
      (
        "Sin[3 y]/y + (Cos[y] - Sin[3 y])/2",
        "(Cos[y] - Sin[3*y])/2 + Sin[3*y]/y",
      ),
      (
        "2 Sin[y] + 3 (Cos[y] - Sin[3 y])",
        "2*Sin[y] + 3*(Cos[y] - Sin[3*y])",
      ),
      ("f[y]^2 + (f[y] + g[y])/2", "f[y]^2 + (f[y] + g[y])/2"),
      ("g[y]^2 + (f[y] + g[y])/2", "g[y]^2 + (f[y] + g[y])/2"),
      ("g[y] + (f[y] + g[y])/2", "g[y] + (f[y] + g[y])/2"),
      ("x g[y] + (f[y] + g[y])/2", "x*g[y] + (f[y] + g[y])/2"),
      ("z h[y] + (f[y] + g[y])/2", "(f[y] + g[y])/2 + z*h[y]"),
      (
        "Log[x] + (Sin[x] + x Cos[x])/3",
        "Log[x] + (x*Cos[x] + Sin[x])/3",
      ),
      (
        "Sin[x]/x + (Sin[x] + x Cos[x])/3",
        "Sin[x]/x + (x*Cos[x] + Sin[x])/3",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod issue_4213_the_machine_complex_zero {
  use super::*;

  #[test]
  fn has_no_reciprocal() {
    let infy = "Power::infy: Infinite expression --------- encountered.";
    for (code, expected, message) in [
      ("1/(0. + 0. I)", "ComplexInfinity", infy),
      ("(1. + 2. I)/(0. + 0. I)", "ComplexInfinity", infy),
      ("x/(0. + 0. I)", "ComplexInfinity", infy),
      (
        "{1. + 0. I, 1.}/(0. + 0. I)",
        "{ComplexInfinity, ComplexInfinity}",
        infy,
      ),
      ("0/(0. + 0. I)", "Indeterminate", infy),
      ("Sinh[0. + 0. I]/(0. + 0. I)", "Indeterminate", infy),
      (
        "(0. + 0. I)^-2",
        "ComplexInfinity",
        "Power::infy: Infinite expression (0. + 0. I)   encountered.",
      ),
      (
        "(0. + 0. I)^(-1/2)",
        "ComplexInfinity",
        "Power::infy: Infinite expression --------------- encountered.",
      ),
      (
        "(0. + 0. I)^0",
        "Indeterminate",
        "Power::indet: Indeterminate expression (0. + 0. I)  encountered.",
      ),
      (
        "Divide[1. + I, 0. + 0. I]",
        "ComplexInfinity",
        "Divide::infy: Infinite expression --------- encountered.",
      ),
      (
        "Divide[0, 0. + 0. I]",
        "Indeterminate",
        "Divide::indet: Indeterminate expression --------- encountered.",
      ),
      (
        "(0. + 0. I) ComplexInfinity",
        "Indeterminate",
        "Infinity::indet: Indeterminate expression (0. + 0. I) ComplexInfinity \
         encountered.",
      ),
    ] {
      clear_state();
      let r = interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, expected, "{code}");
      assert!(r.warnings[0].contains(message), "{code}: {:?}", r.warnings);
    }
  }

  #[test]
  fn keeps_its_other_values() {
    for (code, expected) in [
      ("Arg[0. + 0. I]", "0."),
      ("(0. + 0. I)^(1. + I)", "0. + 0.*I"),
      ("(0. + 0. I)^2", "0. + 0.*I"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // An Indeterminate component used to survive as a complex number whose
  // powers grew with every step.
  #[test]
  fn does_not_grow_under_iteration() {
    clear_state();
    assert_eq!(
      interpret(
        "z = Sinh[0. + 0. I]/(0. + 0. I); v = {z, 1.}; \
         Do[v = v/Total[Abs[v]], {12}]; v"
      )
      .unwrap(),
      "{Indeterminate, Indeterminate}"
    );
  }
}

mod issue_4214_limits_with_inexact_complex_coefficients {
  use super::*;

  // Inexact complex coefficients that cancel to `0. + 0.*I` are no leading term.
  // The values that differ in the last digit from Wolfram are left out.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Limit[(Exp[0.3 I w] (1 - 0.3 I w) - 1)/w^2, w -> 0]",
        "0.045",
      ),
      (
        "Limit[(Exp[3/10 I w] (1 - 3/10 I w) - 1)/w^2, w -> 0]",
        "9/200",
      ),
      ("Limit[(Exp[0.3 I w] - 1)/w, w -> 0]", "0. + 0.3*I"),
      ("Limit[(Exp[0.3 w] (1 - 0.3 w) - 1)/w^2, w -> 0]", "-0.045"),
      ("Limit[(1 - Cos[0.3 w])/w^2, w -> 0]", "0.045"),
      ("Limit[(Sin[0.3 w] - 0.3 w)/w^3, w -> 0]", "-0.0045"),
      ("Limit[(Exp[0.3 I w] - 1)/w^2, w -> 0]", "Indeterminate"),
      (
        "Limit[(Exp[(0.3 + 0.2 I) w] (1 - (0.3 + 0.2 I) w) - 1)/w^2, w -> 0]",
        "-0.024999999999999994 - 0.06*I",
      ),
      (
        "Limit[(Exp[0.3 I w] (1 - 0.3 I w) - 1)/(2. I w^2), w -> 0]",
        "0. - 0.0225*I",
      ),
      ("Limit[(Exp[0.3 I w] (1 - 0.3 I w) - 1)/w, w -> 0]", "0."),
      (
        "Limit[(Sinh[1.7 I w] - 1.7 I w)/w^3, w -> 0]",
        "0. - 0.8188333333333333*I",
      ),
      ("Limit[1.5/w, w -> 0]", "Indeterminate"),
      ("Limit[(1.5 I)/w^2, w -> 0]", "DirectedInfinity[I]"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod issue_4216_jumps_of_conditions {
  use super::*;

  // The range is split wherever a condition switches, also near its ends, where
  // the samples of the quadrature rule miss the jump.
  #[test]
  fn agrees_with_reference_values() {
    numerically(&[
      (
        r#"NIntegrate[If[x < 0.999, 1, 0], {x, 0, 1}]"#,
        "0.999",
        -12,
      ),
      (
        r#"NIntegrate[If[u < 0.999, 1/u, 0], {u, 0.002, 1}]"#,
        "Log[0.999/0.002]",
        -11,
      ),
      (
        r#"NIntegrate[If[x > 0.001, 1, 0], {x, 0, 1}]"#,
        "0.999",
        -12,
      ),
      (
        r#"NIntegrate[If[x < 0.999, 1, 0], {x, 0, 1}, Method -> "GlobalAdaptive"]"#,
        "0.999",
        -12,
      ),
      (
        r#"NIntegrate[If[x^2 < 0.999, 1, 0], {x, 0, 1}]"#,
        "Sqrt[0.999]",
        -12,
      ),
      (
        r#"NIntegrate[If[0.001 < x < 0.999, 1, 0], {x, 0, 1}]"#,
        "0.998",
        -12,
      ),
      (
        r#"NIntegrate[If[x > 0.001 && x < 0.998, x, 0], {x, 0, 1}]"#,
        "0.4980015",
        -12,
      ),
      (
        r#"NIntegrate[Which[x < 0.001, 5, x < 0.999, 1, True, 0], {x, 0, 1}]"#,
        "1.003",
        -12,
      ),
      (
        r#"NIntegrate[If[Exp[x] < 2.71, 1, 0], {x, 0, 1}]"#,
        "Log[2.71]",
        -12,
      ),
      (
        r#"NIntegrate[If[Sin[x] > 0.999, 1, 0], {x, 0, 3}]"#,
        "Pi - 2 ArcSin[0.999]",
        -12,
      ),
      (
        r#"NIntegrate[If[x < 0.999, If[x < 0.001, 7, 1], 0], {x, 0, 1}]"#,
        "1.005",
        -12,
      ),
      (
        r#"f[x_] := If[x < 0.999, 1, 0]; NIntegrate[f[x], {x, 0, 1}]"#,
        "0.999",
        -12,
      ),
      (
        r#"NIntegrate[If[x < 0.999, 1, 0], {x, 0, Infinity}]"#,
        "0.999",
        -12,
      ),
      (
        r#"NIntegrate[If[x < 0.999, 1, 0], {x, 1, 0}]"#,
        "-0.999",
        -12,
      ),
      (
        r#"NIntegrate[Clip[1000 x, {0, 1}], {x, 0, 1}]"#,
        "0.9995",
        -12,
      ),
      (
        r#"NIntegrate[Exp[-If[x < 0.999, 0, 3]], {x, 0, 1}]"#,
        "0.999 + 0.001 Exp[-3]",
        -12,
      ),
    ]);
  }
}

mod issue_4209_parts_with_complex_values {
  use super::*;

  // Each piece of the range is probed for complex values, and a complex sample is
  // never dropped.
  #[test]
  fn agrees_with_reference_values() {
    numerically(&[
      (
        r#"NIntegrate[If[k < 1, I, Exp[-k]], {k, 0, 1, 5}]"#,
        "Exp[-1] - Exp[-5] + I",
        -9,
      ),
      (
        r#"NIntegrate[If[k < 1, I, Exp[-k]], {k, 0, 5}]"#,
        "Exp[-1] - Exp[-5] + I",
        -9,
      ),
      (
        r#"NIntegrate[If[k < 1, I, Exp[-k]], {k, 0, 4}]"#,
        "Exp[-1] - Exp[-4] + I",
        -9,
      ),
      (
        r#"NIntegrate[If[k < 1, I, Exp[-k]], {k, 5, 0}]"#,
        "Exp[-5] - Exp[-1] - I",
        -9,
      ),
      (
        r#"NIntegrate[Piecewise[{{I, k < 1/10}}, Exp[-k]], {k, 0, 5}]"#,
        "Exp[-1/10] - Exp[-5] + I/10",
        -9,
      ),
      (
        r#"NIntegrate[If[k > 49/10, 2 + I k, 1], {k, 0, 5}]"#,
        "5.1 + 0.495 I",
        -9,
      ),
      (
        r#"NIntegrate[If[k < 1/10, I, Exp[-k]], {k, 0, Infinity}]"#,
        "Exp[-1/10] + I/10",
        -8,
      ),
      (
        r#"NIntegrate[If[k < 1, I k, 2], {k, 0, 1, 2, 7}]"#,
        "12 + I/2",
        -9,
      ),
      (
        r#"NIntegrate[Sqrt[x - 1/10], {x, 0, 5}]"#,
        "(2/3) (4.9^(3/2) + I 0.1^(3/2))",
        -6,
      ),
      (
        r#"NIntegrate[If[x + y < 1/5, I, 1], {x, 0, 1}, {y, 0, 1}]"#,
        "0.98 + 0.02 I",
        -9,
      ),
    ]);
  }
}

mod issue_4221_precision_with_a_singular_upper_end {
  use super::*;

  // `WorkingPrecision` was given up when a node rounded to a singular upper end.
  #[test]
  fn agrees_with_reference_values() {
    numerically(&[
      (
        r#"NIntegrate[1/Sqrt[1/6 - x], {x, 1/9, 1/6}, WorkingPrecision -> 30]"#,
        "Sqrt[2]/3",
        -28,
      ),
      (
        r#"NIntegrate[x/Sqrt[1 - 36 x^2], {x, 1/9, 1/6}, WorkingPrecision -> 30]"#,
        "Sqrt[5]/108",
        -28,
      ),
      (
        r#"NIntegrate[1/Sqrt[1/6 - x], {x, 1/6, 1/9}, WorkingPrecision -> 30]"#,
        "-Sqrt[2]/3",
        -28,
      ),
      (
        r#"NIntegrate[1/Sqrt[1/6 - x], {x, 1/9, 1/6}, WorkingPrecision -> 50]"#,
        "Sqrt[2]/3",
        -48,
      ),
      (
        r#"NIntegrate[1/Sqrt[1 - x^2], {x, -1, 1}, WorkingPrecision -> 30]"#,
        "Pi",
        -28,
      ),
      (
        r#"NIntegrate[Log[1/3 - x], {x, 0, 1/3}, WorkingPrecision -> 25]"#,
        "-(1 + Log[3])/3",
        -23,
      ),
      (
        r#"NIntegrate[1/(1/3 - x)^(3/4), {x, 0, 1/3}, WorkingPrecision -> 20]"#,
        "4/3^(1/4)",
        -18,
      ),
    ]);
  }
}

mod issue_4220_machine_constants_next_to_a_singular_end {
  use super::*;

  // Next to a singular end the integrand is taken at its distance from the zero
  // the end stands for, with machine constants as exact values.
  #[test]
  fn agrees_with_reference_values() {
    numerically(&[
      (
        r#"NIntegrate[1/Sqrt[x^2 - 1.], {x, 1., 2.}]"#,
        "ArcCosh[2.]",
        -11,
      ),
      (
        r#"NIntegrate[1/Sqrt[x^2 - 1.], {x, 1., 2.01}]"#,
        "ArcCosh[2.01]",
        -11,
      ),
      (
        r#"NIntegrate[p/(Sqrt[1/36. - p^2] Sqrt[p^2 - 1/64.]), {p, 1/8., 1/6.}]"#,
        "Pi/2",
        -10,
      ),
      (
        r#"NIntegrate[p/(Sqrt[1/36. - p^2] Sqrt[p^2 - 1/68.89]), {p, 1/8.3, 1/6.}]"#,
        "Pi/2",
        -10,
      ),
      (
        r#"NIntegrate[p/(Sqrt[1/36 - p^2] Sqrt[p^2 - 1/64]), {p, 1/8, 1/6}]"#,
        "Pi/2",
        -10,
      ),
      (
        r#"Table[NIntegrate[(2 Sqrt[1 - 36. p^2]/(0.03 p))/Sqrt[p^2 - c^-2], {p, 1/c, 1/6.}]/Pi, {c, {7., 8., 9.}}]"#,
        "{100/3, 200/3, 100}",
        -8,
      ),
      (r#"NIntegrate[1/Sqrt[4. - x^2], {x, 0, 2.}]"#, "Pi/2", -10),
      (
        r#"NIntegrate[1/(x - 1.)^(2/3), {x, 1., 3.}]"#,
        "3 2^(1/3)",
        -9,
      ),
      (
        r#"NIntegrate[1/Sqrt[x^2 - 0.49], {x, 0.7, 1.9}]"#,
        "ArcCosh[1.9/0.7]",
        -10,
      ),
      (
        r#"NIntegrate[1/Sqrt[x^2 - 1.], {x, 2., 1.}]"#,
        "-ArcCosh[2.]",
        -11,
      ),
    ]);
  }
}

mod issue_4218_near_singular_kernels {
  use super::*;

  // A smooth integrand over an iterated range is compiled as a whole and
  // integrated by nested adaptive rules, which follow a narrow peak.
  #[test]
  fn agrees_with_reference_values() {
    numerically(&[
      (
        r#"NIntegrate[0.0001/(4 Pi Sqrt[(x - 0.575)^2 + (y - 0.33)^2 + 1*^-08]^3), {y, 0, 1.1}, {x, 0.36363636363636365 y, 1.3 - 0.8181818181818181 y}]"#,
        "0.499886775361974",
        -10,
      ),
      (
        r#"NIntegrate[0.001/(4 Pi ((x - 0.543)^2 + (y - 1.008)^2 + 1*^-06)^(3/2)), {x, 0, 0.98}, {y, 0, 1.4}]"#,
        "0.499111977775",
        -10,
      ),
      (
        r#"NIntegrate[0.001/(4 Pi ((x - 0.3)^2 + (y - 0.45)^2 + 1*^-06)^(3/2)), {y, 0, 0.9}, {x, 0, 1.2}]"#,
        "0.498966977851",
        -10,
      ),
      (
        r#"NIntegrate[0.001/(4 Pi Sqrt[(x - 0.751)^2 + (y - 0.201)^2 + 1*^-06]^3), {y, 0, 0.56}, {x, 2.0 y, 1.94 - 1.464285714285714 y}]"#,
        "0.4981299449401398",
        -10,
      ),
      (
        r#"NIntegrate[0.001/(4 Pi Sqrt[(x - 0.751)^2 + (y - 0.201)^2 + 1*^-06]^3), {y, 0, 0.201, 0.56}, {x, 2.0 y, 0.751, 1.94 - 1.464285714285714 y}]"#,
        "0.4981299449401398",
        -10,
      ),
      (
        r#"NIntegrate[Exp[-10000 ((x - 1/3)^2 + (y - 1/5)^2)], {x, 0, 1}, {y, 0, 1 - x}]"#,
        "Pi/10000 + 0.",
        -10,
      ),
      (r#"NIntegrate[x y, {x, 0, 1}, {y, 0, x}]"#, "0.125", -10),
      (
        r#"NIntegrate[1/Sqrt[x^2 + y^2], {x, 0, 1}, {y, 0, x}]"#,
        "ArcSinh[1.]",
        -10,
      ),
      (
        r#"NIntegrate[1/((x - y)^2 + 1/10000), {x, 0, 1}, {y, 0, 1 - x}]"#,
        "151.474445827",
        -7,
      ),
    ]);
  }
}

mod issue_4219_near_singular_oscillating_kernels {
  use super::*;

  // The real and imaginary part of a Helmholtz kernel take the same way.
  #[test]
  fn agrees_with_reference_values() {
    numerically(&[
      (
        r#"NIntegrate[1.36 Exp[I 20 Sqrt[((2.0 u + 0.71 v) - 1.173)^2 + ((0.68 v) - 0.237)^2 + 1*^-06]]/(4 Pi Sqrt[((2.0 u + 0.71 v) - 1.173)^2 + ((0.68 v) - 0.237)^2 + 1*^-06]), {u, 0, 1}, {v, 0, 1 - u}]"#,
        "-0.00722752237242823 + 0.024469303803569 I",
        -10,
      ),
      (
        r#"NIntegrate[0.001 Exp[I 20 Sqrt[(x - 0.751)^2 + (y - 0.201)^2 + 1*^-06]] (1 - I 20 Sqrt[(x - 0.751)^2 + (y - 0.201)^2 + 1*^-06])/(4 Pi Sqrt[(x - 0.751)^2 + (y - 0.201)^2 + 1*^-06]^3), {y, 0, 0.56}, {x, 2.0 y, 1.94 - 1.464285714285714 y}]"#,
        "0.500522358039634 + 0.0107896108265751 I",
        -10,
      ),
      (
        r#"NIntegrate[0.001 (Cos[20 r] + 20 r Sin[20 r])/(4 Pi r^3) /. r -> Sqrt[(x - 0.751)^2 + (y - 0.201)^2 + 1*^-06], {y, 0, 0.56}, {x, 2.0 y, 1.94 - 1.464285714285714 y}]"#,
        "0.500522358039634",
        -10,
      ),
      (
        r#"NIntegrate[Exp[I (x + y)], {x, 0, 1}, {y, 0, 1}]"#,
        "((Exp[I] - 1)/I)^2 + 0.",
        -10,
      ),
    ]);
  }
}

mod issue_4215_principal_values {
  use super::*;

  // The Cauchy principal value around the singular points of the range.
  #[test]
  fn agrees_with_reference_values() {
    numerically(&[
      (
        r#"NIntegrate[Exp[x]/x, {x, -1, 0, 1}, Method -> "PrincipalValue"]"#,
        "ExpIntegralEi[1.] - ExpIntegralEi[-1.]",
        -10,
      ),
      (
        r#"NIntegrate[Cos[x]/(x - 1), {x, 0, 1, 5}, Method -> "PrincipalValue"]"#,
        "-2.53405123376",
        -8,
      ),
      (
        r#"NIntegrate[1/((x - 1) (x - 2)), {x, 0, 1, 2, 4}, Method -> "PrincipalValue"]"#,
        "-Log[3.]",
        -8,
      ),
      (
        r#"NIntegrate[Exp[-x^2]/(x - 1), {x, -Infinity, 1, Infinity}, Method -> "PrincipalValue"]"#,
        "-Pi Erfi[1.]/E",
        -7,
      ),
      (
        r#"NIntegrate[Exp[-x]/(x - 1), {x, 0, 1, Infinity}, Method -> "PrincipalValue"]"#,
        "-ExpIntegralEi[1.]/E",
        -7,
      ),
      (
        r#"NIntegrate[Exp[I x]/x, {x, -1, 0, 2}, Method -> "PrincipalValue"]"#,
        "0.08557690587389685 + 2.551496047169878 I",
        -9,
      ),
    ]);
  }

  // Where the two sides cancel altogether, that is reported.
  #[test]
  fn reports_that_the_sides_cancel() {
    for (input, value) in [
      (
        r#"NIntegrate[1/(x - 0.3), {x, 0, 0.3, 1}, Method -> "PrincipalValue"]"#,
        (7.0f64 / 3.0).ln(),
      ),
      (
        r#"NIntegrate[1/(x - 0.3), {x, 0, 0.3, 1}, Method -> {"PrincipalValue", "SingularPointIntegrationRadius" -> 0.1}]"#,
        (7.0f64 / 3.0).ln(),
      ),
      (
        r#"NIntegrate[1/x, {x, 2, 0, -1}, Method -> "PrincipalValue"]"#,
        -(2f64.ln()),
      ),
      (
        r#"NIntegrate[1/x, {x, -1, 2}, Method -> "PrincipalValue", Exclusions -> x == 0]"#,
        2f64.ln(),
      ),
      (
        r#"NIntegrate[Tan[x], {x, 0, Pi/2, 2}, Method -> "PrincipalValue"]"#,
        -(2f64.cos().abs().ln()),
      ),
    ] {
      clear_state();
      let r = interpret_with_stdout(input).unwrap();
      let got: f64 = r.result.parse().unwrap();
      assert!((got - value).abs() < 1e-9, "{input}: {got}");
      assert_eq!(r.warnings.len(), 1, "{input}");
      assert!(r.warnings[0].starts_with("NIntegrate::izero"), "{input}");
    }
  }

  #[test]
  fn asks_for_singular_points_and_one_dimension() {
    for (input, message) in [
      (
        r#"NIntegrate[x^2, {x, 0, 1}, Method -> "PrincipalValue"]"#,
        "NIntegrate::pvrng: Singular points must be specified in the \
         integration range in order to use PrincipalValue.",
      ),
      (
        r#"NIntegrate[x y, {x, 0, 1}, {y, 0, 1}, Method -> "PrincipalValue"]"#,
        "NIntegrate::pvdim: PrincipalValue can be used for one-dimensional \
         integrals only.",
      ),
    ] {
      clear_state();
      let r = interpret_with_stdout(input).unwrap();
      assert!(r.result.starts_with("NIntegrate["), "{}", r.result);
      assert_eq!(r.warnings[0], message);
    }
  }
}

mod issue_4217_tick_functions {
  use super::*;

  fn drawn_alike(a: &str, b: &str) {
    let svg = |code: &str| {
      clear_state();
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    let drawn = svg(a);
    assert!(drawn.contains("<svg"), "{a}");
    assert_eq!(drawn, svg(b), "{a}");
  }

  #[test]
  fn give_the_ticks_of_an_axis() {
    drawn_alike(
      "Plot[x, {x, -1, 1}, Ticks -> {{Round[#1], 0, Round[#2]} &, Automatic}]",
      "Plot[x, {x, -1, 1}, Ticks -> {{-1, 0, 1}, Automatic}]",
    );
    drawn_alike(
      "f[a_, b_] := Range[Ceiling[a], Floor[b]]; \
       Plot[2 x, {x, -1, 1}, Ticks -> f]",
      "Plot[2 x, {x, -1, 1}, Ticks -> {{-1, 0, 1}, {-2, -1, 0, 1, 2}}]",
    );
    drawn_alike(
      "ListPlot[{1, 4, 9}, Ticks -> {Automatic, {{Floor[#2], \"top\"}} &}]",
      "ListPlot[{1, 4, 9}, Ticks -> {Automatic, {{9, \"top\"}}}]",
    );
    drawn_alike(
      "Plot3D[x y, {x, 0, 1}, {y, 0, 2}, Ticks -> ({#1, #2} &)]",
      "Plot3D[x y, {x, 0, 1}, {y, 0, 2}, \
       Ticks -> {{0., 1.}, {0., 2.}, {0., 2.}}]",
    );
  }

  #[test]
  fn keep_automatic_ticks_without_a_list() {
    drawn_alike(
      "Plot[x, {x, -1, 1}, Ticks -> {undefined, Automatic}]",
      "Plot[x, {x, -1, 1}]",
    );
  }

  #[test]
  fn are_not_drawn_on_a_frame() {
    drawn_alike(
      "Plot[x, {x, -1, 1}, Frame -> True, Ticks -> ({#1, #2} &)]",
      "Plot[x, {x, -1, 1}, Frame -> True]",
    );
  }

  /// The ends come in original coordinates, in the order displayed.
  #[test]
  fn get_the_displayed_range() {
    for (plot, value) in [
      (
        "Plot[x, {x, -1, 1}, Ticks -> {f, Automatic}]",
        "{-25/24, 25/24}",
      ),
      (
        "LogPlot[Exp[x], {x, 0, 5}, Ticks -> {Automatic, f}]",
        "{1, 195.93396}",
      ),
      (
        "Plot[x, {x, 1, 2}, ScalingFunctions -> {None, \"Reverse\"}, \
         Ticks -> {Automatic, f}]",
        "{2, 0.94444446}",
      ),
    ] {
      clear_state();
      let code = format!(
        "f[a_, b_] := (Sow[{{a, b}}]; {{a, b}}); \
         Max[Abs[Reap[ExportString[{plot}, \"SVG\"]][[2, 1, 1]] - {value}]] \
         < 10^-4"
      );
      assert_eq!(interpret(&code).unwrap(), "True", "{plot}");
    }
  }
}

mod issue_4211_bessel_over_a_half_line {
  use super::*;

  // Weber and Lipschitz integrals.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("Integrate[BesselJ[0, k], {k, 0, Infinity}]", "1"),
      (
        "Integrate[BesselJ[0, k] Exp[-k], {k, 0, Infinity}]",
        "1/Sqrt[2]",
      ),
      (
        "Integrate[BesselJ[0, k r] Exp[-k z], {k, 0, Infinity}, Assumptions -> r > 0 && z > 0]",
        "1/Sqrt[r^2 + z^2]",
      ),
      ("Integrate[BesselJ[1, k], {k, 0, Infinity}]", "1"),
      ("Integrate[BesselJ[2, 3 k], {k, 0, Infinity}]", "1/3"),
      ("Integrate[BesselJ[1/2, k], {k, 0, Infinity}]", "1"),
      (
        "Integrate[BesselJ[n, k], {k, 0, Infinity}, Assumptions -> n > 0]",
        "1",
      ),
      (
        "Integrate[BesselJ[0, a k], {k, 0, Infinity}, Assumptions -> a > 0]",
        "a^(-1)",
      ),
      (
        "Integrate[BesselJ[1, k] Exp[-k], {k, 0, Infinity}]",
        "1 - 1/Sqrt[2]",
      ),
      (
        "Integrate[BesselJ[2, k] Exp[-k], {k, 0, Infinity}]",
        "-2 + 3/Sqrt[2]",
      ),
      (
        "Integrate[BesselJ[1, 2 k] Exp[-3 k], {k, 0, Infinity}]",
        "1/2 - 3/(2*Sqrt[13])",
      ),
      (
        "Integrate[k BesselJ[0, k] Exp[-k], {k, 0, Infinity}]",
        "1/(2*Sqrt[2])",
      ),
      (
        "Integrate[k^2 BesselJ[0, k] Exp[-k], {k, 0, Infinity}]",
        "1/(4*Sqrt[2])",
      ),
      (
        "Integrate[k BesselJ[1, k] Exp[-2 k], {k, 0, Infinity}]",
        "1/(5*Sqrt[5])",
      ),
      (
        "Integrate[BesselJ[0, k]/Exp[2 k], {k, 0, Infinity}]",
        "1/Sqrt[5]",
      ),
      ("Integrate[3 BesselJ[0, k], {k, 0, Infinity}]", "3"),
      ("Integrate[BesselJ[1, k]/k, {k, 0, Infinity}]", "1"),
      ("Integrate[BesselJ[2, k]/k, {k, 0, Infinity}]", "1/2"),
      (
        "Integrate[BesselJ[1, k r] Exp[-k z], {k, 0, Infinity}, Assumptions -> r > 0 && z > 0]",
        "(1 - z/Sqrt[r^2 + z^2])/r",
      ),
      (
        "Integrate[BesselJ[n, k] Exp[-k], {k, 0, Infinity}, Assumptions -> n > 0]",
        "1/(Sqrt[2]*(1 + Sqrt[2])^n)",
      ),
      (
        "Integrate[k BesselJ[0, k r] Exp[-k z], {k, 0, Infinity}, Assumptions -> r > 0 && z > 0]",
        "z/(r^2 + z^2)^(3/2)",
      ),
      (
        "Integrate[BesselJ[0, k] Exp[-k^2], {k, 0, Infinity}]",
        "(Sqrt[Pi]*BesselI[0, 1/8])/(2*E^(1/8))",
      ),
      (
        "Integrate[k BesselJ[0, k] Exp[-k^2], {k, 0, Infinity}]",
        "1/(2*E^(1/4))",
      ),
      (
        "Integrate[Exp[-s t] BesselJ[0, t], {t, 0, Infinity}, Assumptions -> s > 0]",
        "1/Sqrt[1 + s^2]",
      ),
      (
        "Integrate[BesselJ[0, k], {k, 0, 1}]",
        "HypergeometricPFQ[{1/2}, {1, 3/2}, -1/4]",
      ),
      ("Integrate[BesselY[0, k], {k, 0, Infinity}]", "0"),
      ("Integrate[BesselK[0, k], {k, 0, Infinity}]", "Pi/2"),
      (
        "Integrate[BesselJ[0, k]/Sqrt[k], {k, 0, Infinity}]",
        "Gamma[1/4]/(Sqrt[2]*Gamma[3/4])",
      ),
      (
        "Limit[k*HypergeometricPFQ[{1/2}, {1, 3/2}, -k^2/4], k -> Infinity]",
        "1",
      ),
      (
        "Integrate[BesselJ[0, k r], {k, 0, Infinity}, Assumptions -> r > 0]",
        "r^(-1)",
      ),
      (
        "Integrate[k BesselJ[2, k] Exp[-k], {k, 0, Infinity}]",
        "2 - 5/(2*Sqrt[2])",
      ),
      (
        "Integrate[BesselJ[3, k] Exp[-k], {k, 0, Infinity}]",
        "5 - 7/Sqrt[2]",
      ),
      (
        "Integrate[k^2 BesselJ[1, k] Exp[-k], {k, 0, Infinity}]",
        "3/(4*Sqrt[2])",
      ),
      (
        "Integrate[k^3 BesselJ[0, k] Exp[-2 k], {k, 0, Infinity}]",
        "6/(25*Sqrt[5])",
      ),
      (
        "Integrate[BesselJ[1, k] Exp[-k]/k, {k, 0, Infinity}]",
        "-1 + Sqrt[2]",
      ),
      (
        "Integrate[BesselJ[2, k r] Exp[-k z], {k, 0, Infinity}, Assumptions -> r > 0 && z > 0]",
        "(r^2 + 2*z*(z - Sqrt[r^2 + z^2]))/(r^2*Sqrt[r^2 + z^2])",
      ),
      (
        "Integrate[k BesselJ[1, k r] Exp[-k z], {k, 0, Infinity}, Assumptions -> r > 0 && z > 0]",
        "r/(r^2 + z^2)^(3/2)",
      ),
      (
        "Integrate[k^2 BesselJ[0, k r] Exp[-k z], {k, 0, Infinity}, Assumptions -> r > 0 && z > 0]",
        "(-r^2 + 2*z^2)/(r^2 + z^2)^(5/2)",
      ),
      (
        "Integrate[Exp[-s t] BesselJ[1, t], {t, 0, Infinity}, Assumptions -> s > 0]",
        "1 - s/Sqrt[1 + s^2]",
      ),
      (
        "Integrate[BesselJ[1, k] Exp[-k^2], {k, 0, Infinity}]",
        "1 - E^(-1/4)",
      ),
      (
        "Integrate[k^2 BesselJ[1, k] Exp[-k^2], {k, 0, Infinity}]",
        "1/(4*E^(1/4))",
      ),
      (
        "Integrate[k BesselJ[0, a k] Exp[-p k^2], {k, 0, Infinity}, Assumptions -> a > 0 && p > 0]",
        "1/(2*E^(a^2/(4*p))*p)",
      ),
      (
        "Integrate[BesselJ[0, k] (Exp[-k] + Exp[-2 k]), {k, 0, Infinity}]",
        "1/Sqrt[2] + 1/Sqrt[5]",
      ),
      (
        "Integrate[BesselJ[0, k] k^(-1/4), {k, 0, Infinity}]",
        "Gamma[3/8]/(2^(1/4)*Gamma[5/8])",
      ),
      ("Integrate[BesselJ[3, k]/k, {k, 0, Infinity}]", "1/3"),
      (
        "Integrate[BesselJ[n, k]/k, {k, 0, Infinity}, Assumptions -> n > 0]",
        "n^(-1)",
      ),
      ("Integrate[BesselJ[1, 2 k]/k, {k, 0, Infinity}]", "1"),
      ("Integrate[BesselJ[0, 2 k], {k, 0, Infinity}]", "1/2"),
      ("Integrate[BesselJ[-1, k], {k, 0, Infinity}]", "-1"),
      ("LaplaceTransform[BesselJ[0, t], t, s]", "1/Sqrt[1 + s^2]"),
      (
        "LaplaceTransform[BesselJ[1, t], t, s]",
        "1/(Sqrt[1 + s^2]*(s + Sqrt[1 + s^2]))",
      ),
      (
        "Integrate[BesselJ[n, k r] Exp[-k z], {k, 0, Infinity}, Assumptions -> r > 0 && z > 0 && n > 0]",
        "(r/(z + Sqrt[r^2 + z^2]))^n/Sqrt[r^2 + z^2]",
      ),
      (
        "Integrate[BesselJ[n, 2 k] Exp[-k]/k, {k, 0, Infinity}, Assumptions -> n > 0]",
        "(2/(1 + Sqrt[5]))^n/n",
      ),
      (
        "Limit[HypergeometricPFQ[{1/2}, {1, 3/2}, -x], x -> Infinity]",
        "0",
      ),
      (
        "Limit[Sqrt[x] HypergeometricPFQ[{1/2}, {1, 3/2}, -x], x -> Infinity]",
        "1/2",
      ),
      (
        "Limit[k^2 HypergeometricPFQ[{1}, {3/2, 5/2}, -k^2/4], k -> Infinity]",
        "3",
      ),
      ("Limit[BesselJ[0, x], x -> Infinity]", "0"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn reports_divergence() {
    clear_state();
    let input = "Integrate[k BesselJ[0, k], {k, 0, Infinity}]";
    let r = interpret_with_stdout(input).unwrap();
    assert_eq!(r.result, "Integrate[k*BesselJ[0, k], {k, 0, Infinity}]");
    assert_eq!(
      r.warnings,
      [
        "Integrate::idiv: Integral of k BesselJ[0, k] does not converge on \
        {0, Infinity}."
      ]
    );
  }
}

mod issue_4210_print_display_wrappers {
  use super::*;

  /// A notebook shows the form a wrapper asks for. (On the command line the
  /// wrapper is printed, as wolframscript does; see `tests/cli/basics.md`.)
  #[test]
  fn a_notebook_prints_the_form() {
    for (code, printed) in [
      ("Print[InputForm[1/2]]", "1/2\n"),
      ("Print[\"a\", InputForm[1/2]]", "a1/2\n"),
      ("Print[FullForm[1/2]]", "Rational[1, 2]\n"),
      ("Print[InputForm[x^2]]", "x^2\n"),
      ("Print[FullForm[x^2]]", "Power[x, 2]\n"),
      ("Print[InputForm[\"s\"]]", "\"s\"\n"),
      ("Print[StandardForm[\"s\"]]", "s\n"),
      ("PrintTemporary[OutputForm[{1, x}]]", "{1, x}\n"),
    ] {
      clear_state();
      assert_eq!(
        interpret_with_stdout(code).unwrap().stdout,
        printed,
        "{code}"
      );
    }
  }
}

mod issue_4222_ndsolve_option_sequences {
  use super::*;

  #[test]
  fn a_sequence_of_options_is_spliced() {
    for (code, expected) in [
      (
        "o = {MaxStepSize -> 0.01}; Head[y /. First[NDSolve[{y'[t] == -y[t], \
         y[0] == 1}, y, {t, 0, 1}, Sequence @@ o]]]",
        "InterpolatingFunction",
      ),
      (
        "opts = Sequence[MaxStepSize -> 0.01]; Head[y /. First[NDSolve[{y'[t] \
         == -y[t], y[0] == 1}, y, {t, 0, 1}, opts]]]",
        "InterpolatingFunction",
      ),
      (
        "Head[y /. First[NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 1}, \
         Sequence @@ {}]]]",
        "InterpolatingFunction",
      ),
      (
        "Round[NDSolveValue[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 1}, \
         Sequence @@ {MaxStepSize -> 0.01}][1], 0.00001]",
        "0.36788000000000004",
      ),
      // The unknown and its range can come out of one as well, and the
      // independent variable stays free of a value it has outside.
      (
        "t = 5; s = Sequence[y, {t, 0, 1}]; Head[NDSolveValue[{y'[t] == \
         -y[t], y[0] == 1}, y, {t, 0, 1}, Sequence @@ {}]]",
        "InterpolatingFunction",
      ),
      (
        "s = Sequence[y, {t, 0, 1}]; Round[NDSolveValue[{y'[t] == -y[t], y[0] \
         == 1}, s][1], 0.00001]",
        "0.36788000000000004",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod issue_4224_matrix_exp_of_complex_machine_matrices {
  use super::*;

  #[test]
  fn defective_and_diagonalizable() {
    for (code, expected) in [
      (
        "MatrixExp[{{0., 1. I, 0.}, {0., 0., 1.}, {0., 0., 0.}}]",
        "{{1. + 0.*I, 0. + 1.*I, 0. + 0.5*I}, {0. + 0.*I, 1. + 0.*I, 1. + \
         0.*I}, {0. + 0.*I, 0. + 0.*I, 1. + 0.*I}}",
      ),
      (
        "Max[Abs[MatrixExp[{{1., 2. I, 0.}, {0., 1., 0.}, {0., 0., 2.}}] - \
         {{E, 2 E I, 0}, {0, E, 0}, {0, 0, E^2}}]] < 10^-13",
        "True",
      ),
      (
        "Max[Abs[MatrixExp[{{0., -0.26 I, 0.0379, 0.}, {-0.083 I, 0., 0., \
         0.0129}, {-9.85, 0., 0., -0.083 I}, {0., -14.56, -0.26 I, 0.}}][[1]] \
         - {0.8099524336711089, -0.2279726700720331 I, 0.03518868108523991, \
         -0.003088940401438903 I}]] < 10^-13",
        "True",
      ),
      (
        "Max[Abs[MatrixExp[N[{{0, -I, 1}, {-I, 0, 0}, {-9, 0, 0}}]] - \
         N[MatrixExp[{{0, -I, 1}, {-I, 0, 0}, {-9, 0, 0}}]]]] < 10^-13",
        "True",
      ),
      (
        "Max[Abs[MatrixPower[{{1., 2. I, 0.}, {0., 1., 0.}, {0., 0., 2.}}, 0.5] \
         - {{1, I, 0}, {0, 1, 0}, {0, 0, Sqrt[2]}}]] < 10^-13",
        "True",
      ),
      // Exact entries among the machine numbers, and the action on a vector.
      (
        "Max[Abs[MatrixExp[{{1, 2 I, 0}, {0, 1, 0}, {0, 0, 2.}}, {1, I, 3}] - \
         {-E, I E, 3 E^2}]] < 10^-13",
        "True",
      ),
      (
        "Max[Abs[MatrixExp[{{1., Pi, 0}, {0, E, 1}, {0, 0, 1/2}}] - \
         {{2.718281828459045, 22.73712266442797, 7.22039701055688}, {0., \
         15.154262241479268, 6.088289052144883}, {0., 0., \
         1.648721270700128}}]] < 10^-12",
        "True",
      ),
      // A real matrix gives real entries, a complex one complex entries.
      (
        "Head /@ Flatten[MatrixExp[{{0., 1.}, {-1., 0.}}]]",
        "{Real, Real, Real, Real}",
      ),
      (
        "Head /@ Flatten[MatrixExp[{{1. + 0. I, 0.}, {0., 2.}}]]",
        "{Complex, Complex, Complex, Complex}",
      ),
      (
        "MatrixExp[N[{{0, I, 0}, {0, 0, 1}, {0, 0, 0}}, 20]]",
        "{{1.`20., 1.`20.*I, 0.5`20.*I}, {0, 1.`20., 1.`20.}, {0, 0, 1.`20.}}",
      ),
      (
        "MatrixLog[{{1., 2. I, 0.}, {0., 1., 0.}, {0., 0., 2.}}]",
        "{{0. + 0.*I, 0. + 2.*I, 0. + 0.*I}, {0. + 0.*I, 0. + 0.*I, 0. + \
         0.*I}, {0. + 0.*I, 0. + 0.*I, 0.6931471805599453 + 0.*I}}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  /// Complex entries with a characteristic polynomial over the integers.
  #[test]
  fn exact_eigenvalues() {
    for (code, expected) in [
      (
        "Eigenvalues[{{0, I, 0}, {-I, 0, 1}, {0, 1, 0}}]",
        "{-Sqrt[2], Sqrt[2], 0}",
      ),
      (
        "MatrixExp[{{0, -I, 1}, {-I, 0, 0}, {-9, 0, 0}}][[1, 1]]",
        "1/(2*E^(I*Sqrt[10])) + E^(I*Sqrt[10])/2",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod issue_4225_module_locals_in_numeric_functions {
  use super::*;

  #[test]
  fn a_held_branch_sees_the_variable() {
    let f = "f[x_] := Module[{g = x^2}, If[x > 0, g, -g]]; ";
    for (code, expected) in [
      ("Round[NIntegrate[f[t], {t, 1, 2}], 0.000001]", "2.333333"),
      (
        "Round[NMinimize[{f[t] - t, 0 < t < 3}, t][[1]], 0.000001]",
        "-0.25",
      ),
      (
        "Round[NMaximize[{t - f[t], 0 < t < 3}, t][[1]], 0.000001]",
        "0.25",
      ),
      (
        "Round[NMinimize[{f[t] - t + u^2, 0 < t < 3}, {t, u}][[1]], 0.000001]",
        "-0.25",
      ),
      ("Round[NArgMin[{f[t] - t, 0 < t < 3}, t], 0.0001]", "0.5"),
      ("Round[NSum[f[n]/n^4, {n, 1, 20}], 0.000001]", "1.596163"),
      ("Round[NSum[f[n]/n^4, {n, 1, Infinity}], 0.0001]", "1.6449"),
      (
        "Round[FindMinimum[f[t] - t, {t, 1}][[1]], 0.000001]",
        "-0.25",
      ),
      (
        "Round[FindMaximum[t - f[t], {t, 1}][[1]], 0.000001]",
        "0.25",
      ),
      // A local computed from another local.
      (
        "h[x_] := Module[{a = x^2, b}, b = a + 1; Which[x > 1, b, True, -b]]; \
         Round[NIntegrate[h[t], {t, 0, 2}], 0.000001]",
        "2.",
      ),
      // Wolfram evaluates the integrand with the variable symbolic, too:
      // the local of a Block is gone by then.
      (
        "b[x_] := Block[{g = x^2}, If[x > 0, g, -g]]; \
         Head[Quiet[NIntegrate[b[t], {t, 1, 2}]]]",
        "NIntegrate",
      ),
    ] {
      clear_state();
      let r = interpret_with_stdout(&format!("{f}{code}")).unwrap();
      assert_eq!(r.result, expected, "{code}");
      assert_eq!(r.warnings, Vec::<String>::new(), "{code}");
    }
  }
}

mod issue_4227_find_root_complex_start_not_numeric {
  use super::*;

  #[test]
  fn reports_nlnum_and_stays_unevaluated() {
    clear_state();
    let r = interpret_with_stdout(
      "r = FindRoot[f[x] - 0.1 I, {x, 2. + 0.1 I}]; Print[\"after\"]; r",
    )
    .unwrap();
    assert_eq!(r.stdout, "after\n");
    assert_eq!(r.result, "FindRoot[f[x] - 0.1*I, {x, 2. + 0.1*I}]");
    assert_eq!(
      r.warnings[0],
      "FindRoot::nlnum: The function value {(0. - 0.1 I) + f[2. + 0.1 I]} is \
       not a list of numbers with dimensions {1} at {x} = {2. + 0.1 I}."
    );
  }

  #[test]
  fn every_form_goes_on() {
    for (code, expected) in [
      (
        "Quiet[FindRoot[f[x] - 0.1 I, {x, 2. + 0.1 I, 2.1 + 0.1 I}]]",
        "FindRoot[f[x] - 0.1*I, {x, 2. + 0.1*I, 2.1 + 0.1*I}]",
      ),
      (
        "Check[FindRoot[f[x] - 0.1 I, {x, 2. + 0.1 I}], \"caught\"]",
        "caught",
      ),
      (
        "Quiet[FindRoot[x^2 + a, {x, I}]]",
        "FindRoot[x^2 + a, {x, I}]",
      ),
      (
        "Quiet[FindRoot[f[x] == 2, {x, I}]]",
        "FindRoot[f[x] == 2, {x, I}]",
      ),
      (
        "Quiet[FindRoot[{f[x] - y, y - 1}, {{x, I}, {y, 1}}]]",
        "FindRoot[{f[x] - y, y - 1}, {{x, I}, {y, 1}}]",
      ),
      // A system from a complex start is solved in the complex plane.
      (
        "Round[{x, y} /. FindRoot[{x^2 + 1, y - x}, {{x, I + 0.1}, {y, 1}}], \
         0.0001]",
        "{0. + 1.*I, 0. + 1.*I}",
      ),
    ] {
      clear_state();
      let value = interpret(code).unwrap();
      assert_eq!(value.lines().last().unwrap_or_default(), expected, "{code}");
    }
  }
}

mod issue_4228_find_root_complex_numerical_derivative {
  use super::*;

  #[test]
  fn a_function_of_numbers_only() {
    for (code, expected) in [
      (
        "g[x_?NumericQ] := Exp[x] - (1 + I); \
         Round[x /. FindRoot[g[x], {x, 1. + 1. I}], 0.0000001]",
        "0.3465736 + 0.7853981999999999*I",
      ),
      (
        "g[x_?NumericQ] := Exp[x] - (1 + I); \
         Round[x /. FindRoot[g[x], {x, 1. + 1. I, 1.1 + 1. I}], 0.0000001]",
        "0.3465736 + 0.7853981999999999*I",
      ),
      (
        "g[x_?NumericQ] := Exp[x] - (1 + I); Round[x /. FindRoot[g[x], \
         {x, 1. + 1. I}, Method -> \"Secant\"], 0.0000001]",
        "0.3465736 + 0.7853981999999999*I",
      ),
      (
        "g[x_?NumericQ] := x^2 - 2; \
         Round[x /. FindRoot[g[x], {x, 1 + I/2}], 0.0000001]",
        "1.4142135999999998",
      ),
      (
        "g[x_?NumericQ] := x^3 - I; \
         Round[x /. FindRoot[g[x] == 0, {x, 1. + 0.4 I}], 0.0000001]",
        "0.8660254 + 0.5*I",
      ),
      (
        "Round[x /. FindRoot[SphericalBesselJ[2, x] - 0.1 I, \
         {x, 2. + 0.1 I}], 0.0000001]",
        "0.8143824 + 0.9046835999999999*I",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  /// No step improves on the smallest modulus of a function without a root.
  #[test]
  fn reports_a_failed_line_search() {
    clear_state();
    let r = interpret_with_stdout(
      "g[x_?NumericQ] := Abs[x] + 1; \
       Round[x /. FindRoot[g[x], {x, 1. + 1. I}], 0.001]",
    )
    .unwrap();
    assert_eq!(r.result, "0. + 1.*I");
    assert!(r.warnings[0].starts_with("FindRoot::lstol: "));
  }
}

mod issue_4230_fourier_pairs {
  use super::*;

  // #4230: one-sided exponentials, powers times exponentials and Gaussians,
  // rational functions and steps have transforms.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "FourierTransform[Exp[-t] HeavisideTheta[t], t, w]",
        "I/(Sqrt[2*Pi]*(I + w))",
      ),
      (
        "FourierTransform[Exp[-2 t] HeavisideTheta[t], t, w]",
        "I/(Sqrt[2*Pi]*(2*I + w))",
      ),
      (
        "FourierTransform[UnitStep[t] Exp[-t], t, w]",
        "I/(Sqrt[2*Pi]*(I + w))",
      ),
      (
        "InverseFourierTransform[1/(Sqrt[2 Pi] (1 - I w)), w, t]",
        "HeavisideTheta[t]/E^t",
      ),
      (
        "FourierTransform[t/(1 + t^2), t, w]",
        "(-I*Sqrt[Pi/2]*(E^(2*w)*HeavisideTheta[-w] - HeavisideTheta[w]))/E^w",
      ),
      (
        "FourierTransform[t Exp[-t^2], t, w]",
        "(I/2*w)/(Sqrt[2]*E^(w^2/4))",
      ),
      (
        "FourierTransform[Sign[t] Exp[-Abs[t]], t, w]",
        "(I*Sqrt[2/Pi]*w)/(1 + w^2)",
      ),
      (
        "InverseFourierTransform[Sqrt[Pi/2] Exp[-Abs[w]], w, t]",
        "(1 + t^2)^(-1)",
      ),
      (
        "InverseFourierTransform[Exp[-Abs[w]], w, t]",
        "Sqrt[2/Pi]/(1 + t^2)",
      ),
      (
        "InverseFourierTransform[Exp[-2 Abs[w]], w, t]",
        "(2*Sqrt[2/Pi])/(4 + t^2)",
      ),
      (
        "FourierTransform[t Exp[-t] HeavisideTheta[t], t, w]",
        "-(1/(Sqrt[2*Pi]*(I + w)^2))",
      ),
      (
        "FourierTransform[t^2 Exp[-t] HeavisideTheta[t], t, w]",
        "(-I*Sqrt[2/Pi])/(I + w)^3",
      ),
      (
        "FourierTransform[t^2 Exp[-t^2], t, w]",
        "-1/4*(-2 + w^2)/(Sqrt[2]*E^(w^2/4))",
      ),
      (
        "FourierTransform[Exp[t] HeavisideTheta[-t], t, w]",
        "-I/(Sqrt[2*Pi]*(-I + w))",
      ),
      (
        "FourierTransform[Exp[-a t] HeavisideTheta[t], t, w]",
        "1/(Sqrt[2*Pi]*(a - I*w))",
      ),
      (
        "FourierTransform[Exp[-a t] HeavisideTheta[t], t, w, Assumptions -> a > 0]",
        "1/(Sqrt[2*Pi]*(a - I*w))",
      ),
      (
        "FourierTransform[Exp[-t] Sin[t] HeavisideTheta[t], t, w]",
        "-(1/(Sqrt[2*Pi]*(-2 + (2*I)*w + w^2)))",
      ),
      (
        "FourierTransform[Exp[-t] Cos[2 t] HeavisideTheta[t], t, w]",
        "(I*(I + w))/(Sqrt[2*Pi]*(-5 + (2*I)*w + w^2))",
      ),
      (
        "FourierTransform[HeavisideTheta[t], t, w]",
        "I/(Sqrt[2*Pi]*w) + Sqrt[Pi/2]*DiracDelta[w]",
      ),
      (
        "FourierTransform[UnitStep[t], t, w]",
        "I/(Sqrt[2*Pi]*w) + Sqrt[Pi/2]*DiracDelta[w]",
      ),
      ("FourierTransform[Sign[t], t, w]", "(I*Sqrt[2/Pi])/w"),
      (
        "FourierTransform[Exp[-t] HeavisideTheta[t - 1], t, w]",
        "(I*E^(-1 + I*w))/(Sqrt[2*Pi]*(I + w))",
      ),
      (
        "FourierTransform[t, t, w]",
        "-I*Sqrt[2*Pi]*Derivative[1][DiracDelta][w]",
      ),
      (
        "FourierTransform[t^2, t, w]",
        "-(Sqrt[2*Pi]*Derivative[2][DiracDelta][w])",
      ),
      (
        "FourierTransform[1/(1 + I t), t, w]",
        "(Sqrt[2*Pi]*HeavisideTheta[w])/E^w",
      ),
      (
        "FourierTransform[1/(1 - I t), t, w]",
        "E^w*Sqrt[2*Pi]*HeavisideTheta[-w]",
      ),
      (
        "FourierTransform[1/(1 + t^2)^2, t, w]",
        "(Sqrt[Pi/2]*(-(E^(2*w)*(-1 + w)*HeavisideTheta[-w]) + (1 + w)*HeavisideTheta[w]))/(2*E^w)",
      ),
      (
        "FourierTransform[t/(4 + t^2), t, w]",
        "(-I*Sqrt[Pi/2]*(E^(4*w)*HeavisideTheta[-w] - HeavisideTheta[w]))/E^(2*w)",
      ),
      (
        "FourierTransform[t/(1 + t^2)^2, t, w]",
        "(I/2*Sqrt[Pi/2]*w*(E^(2*w)*HeavisideTheta[-w] + HeavisideTheta[w]))/E^w",
      ),
      (
        "FourierTransform[t Exp[-Abs[t]], t, w]",
        "((2*I)*Sqrt[2/Pi]*w)/(1 + w^2)^2",
      ),
      (
        "FourierTransform[Abs[t] Exp[-Abs[t]], t, w]",
        "-((Sqrt[2/Pi]*(-1 + w^2))/(1 + w^2)^2)",
      ),
      (
        "FourierTransform[Exp[-3 Abs[t]] Sign[t], t, w]",
        "(I*Sqrt[2/Pi]*w)/(9 + w^2)",
      ),
      ("FourierTransform[t Exp[-2 t^2], t, w]", "(I/8*w)/E^(w^2/8)"),
      (
        "InverseFourierTransform[1/(1 + I w), w, t]",
        "E^t*Sqrt[2*Pi]*HeavisideTheta[-t]",
      ),
      (
        "InverseFourierTransform[1/(2 - I w), w, t]",
        "(Sqrt[2*Pi]*HeavisideTheta[t])/E^(2*t)",
      ),
      (
        "InverseFourierTransform[w/(1 + w^2), w, t]",
        "(I*Sqrt[Pi/2]*(E^(2*t)*HeavisideTheta[-t] - HeavisideTheta[t]))/E^t",
      ),
      (
        "InverseFourierTransform[w Exp[-w^2], w, t]",
        "((-1/2*I)*t)/(Sqrt[2]*E^(t^2/4))",
      ),
      (
        "InverseFourierTransform[1/(1 - I w)^2, w, t]",
        "(Sqrt[2*Pi]*t*HeavisideTheta[t])/E^t",
      ),
      (
        "FourierTransform[Exp[-t/2] HeavisideTheta[t], t, w]",
        "(I*Sqrt[2/Pi])/(I + 2*w)",
      ),
      (
        "FourierTransform[3 Exp[-2 t] HeavisideTheta[t], t, w]",
        "(3*I)/(Sqrt[2*Pi]*(2*I + w))",
      ),
      (
        "FourierTransform[(1 + t) Exp[-t] HeavisideTheta[t], t, w]",
        "(I*(2*I + w))/(Sqrt[2*Pi]*(I + w)^2)",
      ),
      (
        "FourierTransform[(Exp[-t] - Exp[-2 t]) HeavisideTheta[t], t, w]",
        "-(1/(Sqrt[2*Pi]*(-2 + (3*I)*w + w^2)))",
      ),
      (
        "FourierTransform[t^3 Exp[-2 t] HeavisideTheta[t], t, w]",
        "(3*Sqrt[2/Pi])/(2*I + w)^4",
      ),
      (
        "FourierTransform[t^2 Exp[-Abs[t]], t, w]",
        "(-2*Sqrt[2/Pi]*(-1 + 3*w^2))/(1 + w^2)^3",
      ),
      (
        "FourierTransform[t^3 Exp[-t^2], t, w]",
        "((-1/8*I)*w*(-6 + w^2))/(Sqrt[2]*E^(w^2/4))",
      ),
      (
        "FourierTransform[t^2 Exp[-3 t^2], t, w]",
        "-1/36*(-6 + w^2)/(Sqrt[6]*E^(w^2/12))",
      ),
      (
        "FourierTransform[(1 + t) Exp[-t^2], t, w]",
        "(2 + I*w)/(2*Sqrt[2]*E^(w^2/4))",
      ),
      (
        "FourierTransform[t Exp[-a t^2], t, w]",
        "(I/2*w)/(Sqrt[2]*a^(3/2)*E^(w^2/(4*a)))",
      ),
      (
        "FourierTransform[t Exp[-a t] HeavisideTheta[t], t, w]",
        "1/(Sqrt[2*Pi]*(a - I*w)^2)",
      ),
      (
        "FourierTransform[Exp[a t] HeavisideTheta[-t], t, w]",
        "1/(Sqrt[2*Pi]*(a + I*w))",
      ),
      (
        "FourierTransform[Exp[-t] Sin[3 t] UnitStep[t], t, w]",
        "-3/(Sqrt[2*Pi]*(-10 + (2*I)*w + w^2))",
      ),
      (
        "FourierTransform[t^3, t, w]",
        "I*Sqrt[2*Pi]*Derivative[3][DiracDelta][w]",
      ),
      (
        "FourierTransform[1 + t, t, w]",
        "Sqrt[2*Pi]*DiracDelta[w] - I*Sqrt[2*Pi]*Derivative[1][DiracDelta][w]",
      ),
      (
        "FourierTransform[t HeavisideTheta[t], t, w]",
        "-(1/(Sqrt[2*Pi]*w^2)) - I*Sqrt[Pi/2]*Derivative[1][DiracDelta][w]",
      ),
      ("FourierTransform[Abs[t], t, w]", "-(Sqrt[2/Pi]/w^2)"),
      (
        "FourierTransform[1/(2 + I t), t, w]",
        "(Sqrt[2*Pi]*HeavisideTheta[w])/E^(2*w)",
      ),
      (
        "FourierTransform[1/(3 + 2 I t), t, w]",
        "(Sqrt[Pi/2]*HeavisideTheta[w])/E^((3*w)/2)",
      ),
      (
        "FourierTransform[1/(1 + I t)^2, t, w]",
        "(Sqrt[2*Pi]*w*HeavisideTheta[w])/E^w",
      ),
      (
        "FourierTransform[1/(1 + I t)^3, t, w]",
        "(Sqrt[Pi/2]*w^2*HeavisideTheta[w])/E^w",
      ),
      (
        "FourierTransform[t/(2 + t^2), t, w]",
        "(-I*Sqrt[Pi/2]*(E^(2*Sqrt[2]*w)*HeavisideTheta[-w] - HeavisideTheta[w]))/E^(Sqrt[2]*w)",
      ),
      (
        "FourierTransform[t/(1 + 4 t^2), t, w]",
        "((-1/4*I)*Sqrt[Pi/2]*(E^w*HeavisideTheta[-w] - HeavisideTheta[w]))/E^(w/2)",
      ),
      (
        "FourierTransform[1/(4 + t^2)^2, t, w]",
        "(Sqrt[Pi/2]*(-(E^(4*w)*(-1 + 2*w)*HeavisideTheta[-w]) + (1 + 2*w)*HeavisideTheta[w]))/(16*E^(2*w))",
      ),
      (
        "FourierTransform[1/(2 + 2 t + t^2), t, w]",
        "(Sqrt[Pi/2]*(E^(2*w)*HeavisideTheta[-w] + HeavisideTheta[w]))/E^((1 + I)*w)",
      ),
      (
        "FourierTransform[t^2/(1 + t^2), t, w]",
        "-(Sqrt[Pi/2]/E^Abs[w]) + Sqrt[2*Pi]*DiracDelta[w]",
      ),
      ("FourierTransform[1/t^2, t, w]", "-(Sqrt[Pi/2]*w*Sign[w])"),
      (
        "FourierTransform[1/(t - 1), t, w]",
        "I*E^(I*w)*Sqrt[Pi/2]*Sign[w]",
      ),
      (
        "FourierTransform[Exp[-2 t] HeavisideTheta[t - 3], t, w]",
        "(I*E^(-6 + (3*I)*w))/(Sqrt[2*Pi]*(2*I + w))",
      ),
      (
        "FourierTransform[Exp[-t] HeavisideTheta[t] + DiracDelta[t], t, w]",
        "(2*I + w)/(Sqrt[2*Pi]*(I + w))",
      ),
      (
        "FourierTransform[Exp[-Abs[t]] HeavisideTheta[t], t, w]",
        "I/(Sqrt[2*Pi]*(I + w))",
      ),
      (
        "FourierTransform[Exp[-Abs[t]] Cos[t], t, w]",
        "(Sqrt[2/Pi]*(2 + w^2))/(4 + w^4)",
      ),
      (
        "FourierTransform[Exp[-t] HeavisideTheta[t] a, t, w]",
        "(I*a)/(Sqrt[2*Pi]*(I + w))",
      ),
      (
        "FourierTransform[Exp[t] HeavisideTheta[t], t, w]",
        "FourierTransform[E^t*HeavisideTheta[t], t, w]",
      ),
      (
        "FourierTransform[Exp[-t], t, w]",
        "FourierTransform[E^(-t), t, w]",
      ),
      (
        "FourierTransform[Exp[I t], t, w]",
        "Sqrt[2*Pi]*DiracDelta[1 + w]",
      ),
      (
        "FourierTransform[Exp[-t] HeavisideTheta[t], t, 3]",
        "(1/10 + (3*I)/10)/Sqrt[2*Pi]",
      ),
      (
        "InverseFourierTransform[1/(2 + I w)^2, w, t]",
        "-(E^(2*t)*Sqrt[2*Pi]*t*HeavisideTheta[-t])",
      ),
      (
        "InverseFourierTransform[1/(1 + w^2)^2, w, t]",
        "(Sqrt[Pi/2]*(-(E^(2*t)*(-1 + t)*HeavisideTheta[-t]) + (1 + t)*HeavisideTheta[t]))/(2*E^t)",
      ),
      (
        "InverseFourierTransform[HeavisideTheta[w] Exp[-w], w, t]",
        "-I/(Sqrt[2*Pi]*(-I + t))",
      ),
      (
        "InverseFourierTransform[Sign[w], w, t]",
        "(-I*Sqrt[2/Pi])/t",
      ),
      (
        "InverseFourierTransform[1/w, w, t]",
        "-I*Sqrt[Pi/2]*Sign[t]",
      ),
      (
        "InverseFourierTransform[w, w, t]",
        "I*Sqrt[2*Pi]*Derivative[1][DiracDelta][t]",
      ),
      (
        "InverseFourierTransform[Cos[w], w, t]",
        "Sqrt[Pi/2]*DiracDelta[-1 + t] + Sqrt[Pi/2]*DiracDelta[1 + t]",
      ),
      (
        "InverseFourierTransform[Sin[w], w, t]",
        "-I*Sqrt[Pi/2]*DiracDelta[-1 + t] + I*Sqrt[Pi/2]*DiracDelta[1 + t]",
      ),
      (
        "InverseFourierTransform[DiracDelta[w - 2], w, t]",
        "1/(E^((2*I)*t)*Sqrt[2*Pi])",
      ),
      (
        "InverseFourierTransform[UnitBox[w], w, t]",
        "Sinc[t/2]/Sqrt[2*Pi]",
      ),
      (
        "InverseFourierTransform[I/(Sqrt[2 Pi] (I + w)), w, t]",
        "HeavisideTheta[t]/E^t",
      ),
      (
        "InverseFourierTransform[w Exp[-Abs[w]], w, t]",
        "((-2*I)*Sqrt[2/Pi]*t)/(1 + t^2)^2",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod issue_4229_fourier_options {
  use super::*;

  // #4229: the Fourier transforms take their options, first of all
  // `FourierParameters`, and several variables.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("FourierTransform[Exp[-t^2], t, w]", "1/(Sqrt[2]*E^(w^2/4))"),
      (
        "FourierTransform[Exp[-t^2], t, w, FourierParameters -> {0, 1}]",
        "1/(Sqrt[2]*E^(w^2/4))",
      ),
      (
        "FourierTransform[Exp[-t^2], t, w, FourierParameters -> {1, 1}]",
        "Sqrt[Pi]/E^(w^2/4)",
      ),
      (
        "FourierTransform[Exp[-t^2], t, w, GenerateConditions -> False]",
        "1/(Sqrt[2]*E^(w^2/4))",
      ),
      (
        "FourierTransform[Exp[-Abs[t]], t, w, FourierParameters -> {1, -1}]",
        "2/(1 + w^2)",
      ),
      (
        "InverseFourierTransform[Sqrt[Pi] E^(-w^2/4), w, t, FourierParameters -> {1, 1}]",
        "E^(-t^2)",
      ),
      (
        "Options[FourierTransform]",
        "{AccuracyGoal -> Infinity, Assumptions :> $Assumptions, FourierParameters -> {0, 1}, GenerateConditions -> False, Method -> Automatic, PerformanceGoal :> $PerformanceGoal, PrecisionGoal -> Automatic, WorkingPrecision -> Automatic}",
      ),
      (
        "Options[InverseFourierTransform]",
        "{AccuracyGoal -> Infinity, Assumptions :> $Assumptions, FourierParameters -> {0, 1}, GenerateConditions -> False, Method -> Automatic, PerformanceGoal :> $PerformanceGoal, PrecisionGoal -> Automatic, WorkingPrecision -> Automatic}",
      ),
      (
        "FourierTransform[Exp[-t^2], t, w, FourierParameters -> {0, -2 Pi}]",
        "Sqrt[Pi]/E^(Pi^2*w^2)",
      ),
      (
        "FourierTransform[Exp[-t^2], t, w, FourierParameters -> {-1, 1}]",
        "1/(2*E^(w^2/4)*Sqrt[Pi])",
      ),
      (
        "FourierTransform[Exp[-t^2], t, w, FourierParameters -> {a, b}]",
        "(Sqrt[2^(-1 + a)*Pi^a]*Sqrt[Abs[b]])/E^((b^2*w^2)/4)",
      ),
      (
        "FourierTransform[1, t, w, FourierParameters -> {1, 1}]",
        "2*Pi*DiracDelta[w]",
      ),
      (
        "FourierTransform[1, t, w, FourierParameters -> {0, -2 Pi}]",
        "DiracDelta[w]",
      ),
      (
        "FourierTransform[Cos[3 t], t, w, FourierParameters -> {1, -1}]",
        "Pi*DiracDelta[-3 + w] + Pi*DiracDelta[3 + w]",
      ),
      (
        "FourierTransform[Sin[t], t, w, FourierParameters -> {1, -1}]",
        "-I*Pi*DiracDelta[-1 + w] + I*Pi*DiracDelta[1 + w]",
      ),
      (
        "FourierTransform[DiracDelta[t - 2], t, w, FourierParameters -> {1, -1}]",
        "E^((-2*I)*w)",
      ),
      (
        "FourierTransform[UnitBox[t], t, w, FourierParameters -> {0, -2 Pi}]",
        "Sinc[Pi*w]",
      ),
      (
        "FourierTransform[f[t], t, w, FourierParameters -> {1, -1}]",
        "FourierTransform[f[t], t, w, FourierParameters -> {1, -1}]",
      ),
      (
        "FourierTransform[f'[t], t, w, FourierParameters -> {1, -1}]",
        "I*w*FourierTransform[f[t], t, w]",
      ),
      (
        "FourierTransform[Exp[-a t^2], t, w, Assumptions -> a > 0]",
        "1/(Sqrt[2]*Sqrt[a]*E^(w^2/(4*a)))",
      ),
      (
        "FourierTransform[Exp[-a t^2], t, w, Assumptions -> a > 0, FourierParameters -> {1, -1}]",
        "Sqrt[Pi]/(Sqrt[a]*E^(w^2/(4*a)))",
      ),
      (
        "FourierTransform[Exp[-t^2], t, w, Foo -> 3]",
        "FourierTransform[E^(-t^2), t, w, Foo -> 3]",
      ),
      (
        "InverseFourierTransform[1/(1 + w^2), w, t, FourierParameters -> {1, -1}]",
        "1/(2*E^Abs[t])",
      ),
      (
        "InverseFourierTransform[DiracDelta[w - 2], w, t, FourierParameters -> {1, -1}]",
        "E^((2*I)*t)/(2*Pi)",
      ),
      (
        "InverseFourierTransform[1, w, t, FourierParameters -> {1, -1}]",
        "DiracDelta[t]",
      ),
      (
        "InverseFourierTransform[Exp[-w^2], w, t, FourierParameters -> {0, -2 Pi}]",
        "Sqrt[Pi]/E^(Pi^2*t^2)",
      ),
      (
        "FourierTransform[Exp[-x^2 - y^2], {x, y}, {u, v}]",
        "E^((-u^2 - v^2)/4)/2",
      ),
      (
        "FourierTransform[Exp[-x^2 - y^2], {x, y}, {u, v}, FourierParameters -> {1, -1}]",
        "E^((-u^2 - v^2)/4)*Pi",
      ),
      (
        "FourierSinTransform[Exp[-t], t, w, FourierParameters -> {1, 1}]",
        "(2*w)/(1 + w^2)",
      ),
      (
        "FourierCosTransform[Exp[-t], t, w, FourierParameters -> {1, 1}]",
        "2/(1 + w^2)",
      ),
      (
        "FourierTransform[f'[t], t, w]",
        "-I*w*FourierTransform[f[t], t, w]",
      ),
      (
        "FourierTransform[f''[t], t, w]",
        "-(w^2*FourierTransform[f[t], t, w])",
      ),
      (
        "FourierTransform[f''[t], t, w, FourierParameters -> {1, -1}]",
        "-(w^2*FourierTransform[f[t], t, w])",
      ),
      (
        "InverseFourierTransform[f'[w], w, t]",
        "I*t*InverseFourierTransform[f[w], w, t]",
      ),
      (
        "FourierTransform[f[t], t, w, FourierParameters -> {1, -1}]",
        "FourierTransform[f[t], t, w, FourierParameters -> {1, -1}]",
      ),
      (
        "FourierTransform[Exp[-a t^2], t, w]",
        "1/(Sqrt[2]*Sqrt[a]*E^(w^2/(4*a)))",
      ),
      (
        "FourierTransform[Exp[-Abs[t]], t, w, FourierParameters -> {0, -2 Pi}]",
        "2/(1 + 4*Pi^2*w^2)",
      ),
      (
        "FourierTransform[1/(1 + t^2), t, w, FourierParameters -> {1, -1}]",
        "Pi/E^Abs[w]",
      ),
      (
        "FourierTransform[Exp[-t] HeavisideTheta[t], t, w, FourierParameters -> {1, -1}]",
        "-I/(-I + w)",
      ),
      (
        "FourierTransform[Exp[-t] HeavisideTheta[t], t, w, FourierParameters -> {1, 1}]",
        "I/(I + w)",
      ),
      (
        "FourierTransform[Exp[-2 t] HeavisideTheta[t], t, w, FourierParameters -> {0, -2 Pi}]",
        "I/(2*I - 2*Pi*w)",
      ),
      (
        "FourierTransform[Exp[-a t] HeavisideTheta[t], t, w, FourierParameters -> {1, -1}]",
        "(a + I*w)^(-1)",
      ),
      (
        "FourierTransform[t Exp[-t^2], t, w, FourierParameters -> {1, -1}]",
        "((-1/2*I)*Sqrt[Pi]*w)/E^(w^2/4)",
      ),
      (
        "FourierTransform[Sign[t], t, w, FourierParameters -> {1, -1}]",
        "(-2*I)/w",
      ),
      (
        "FourierTransform[HeavisideTheta[t], t, w, FourierParameters -> {1, -1}]",
        "-I/w + Pi*DiracDelta[w]",
      ),
      (
        "FourierTransform[Sin[t], t, w, FourierParameters -> {0, -2 Pi}]",
        "-I*Pi*DiracDelta[1 - 2*Pi*w] + I*Pi*DiracDelta[1 + 2*Pi*w]",
      ),
      (
        "FourierTransform[UnitBox[t], t, w, FourierParameters -> {1, -1}]",
        "Sinc[w/2]",
      ),
      (
        "FourierTransform[1/t, t, w, FourierParameters -> {1, -1}]",
        "-I*Pi*Sign[w]",
      ),
      (
        "InverseFourierTransform[1/(1 + I w), w, t, FourierParameters -> {1, -1}]",
        "HeavisideTheta[t]/E^t",
      ),
      (
        "InverseFourierTransform[Exp[-Abs[w]], w, t, FourierParameters -> {1, -1}]",
        "1/(Pi*(1 + t^2))",
      ),
      (
        "InverseFourierTransform[Sinc[w], w, t, FourierParameters -> {1, -1}]",
        "Sign[1 - t]/4 + Sign[1 + t]/4",
      ),
      (
        "InverseFourierSinTransform[Exp[-w], w, t, FourierParameters -> {1, 1}]",
        "t/(Pi*(1 + t^2))",
      ),
      (
        "InverseFourierCosTransform[Exp[-w], w, t, FourierParameters -> {1, 1}]",
        "1/(Pi*(1 + t^2))",
      ),
      (
        "FourierSinTransform[Exp[-t], t, w, FourierParameters -> {0, 2 Pi}]",
        "(4*Pi*w)/(1 + 4*Pi^2*w^2)",
      ),
      (
        "FourierTransform[Exp[-x^2 - 2 y^2], {x, y}, {u, v}]",
        "E^(-1/4*u^2 - v^2/8)/(2*Sqrt[2])",
      ),
      (
        "InverseFourierTransform[Exp[-u^2 - v^2], {u, v}, {x, y}]",
        "E^((-x^2 - y^2)/4)/2",
      ),
      (
        "FourierTransform[Exp[-Abs[x] - Abs[y]], {x, y}, {u, v}]",
        "2/(Pi*(1 + u^2)*(1 + v^2))",
      ),
      (
        "FourierTransform[Exp[-x^2 - y^2 - z^2], {x, y, z}, {u, v, r}, FourierParameters -> {1, 1}]",
        "E^(-1/4*r^2 - u^2/4 - v^2/4)*Pi^(3/2)",
      ),
      (
        "FourierTransform[{Exp[-t^2], 1}, t, w, FourierParameters -> {1, 1}]",
        "{Sqrt[Pi]/E^(w^2/4), 2*Pi*DiracDelta[w]}",
      ),
      (
        "FourierTransform[Exp[-t^2], t, w, FourierParameters -> {1, 0}]",
        "FourierTransform[E^(-t^2), t, w, FourierParameters -> {1, 0}]",
      ),
      (
        "Options[FourierSinTransform]",
        "{AccuracyGoal -> Infinity, Assumptions :> $Assumptions, FourierParameters -> {0, 1}, GenerateConditions -> False, Method -> Automatic, PerformanceGoal :> $PerformanceGoal, PrecisionGoal -> Automatic, WorkingPrecision -> Automatic}",
      ),
      (
        "Options[FourierCosTransform]",
        "{AccuracyGoal -> Infinity, Assumptions :> $Assumptions, FourierParameters -> {0, 1}, GenerateConditions -> False, Method -> Automatic, PerformanceGoal :> $PerformanceGoal, PrecisionGoal -> Automatic, WorkingPrecision -> Automatic}",
      ),
      (
        "Options[InverseFourierSinTransform]",
        "{AccuracyGoal -> Infinity, Assumptions :> $Assumptions, FourierParameters -> {0, 1}, GenerateConditions -> False, Method -> Automatic, PerformanceGoal :> $PerformanceGoal, PrecisionGoal -> Automatic, WorkingPrecision -> Automatic}",
      ),
      (
        "Options[InverseFourierCosTransform]",
        "{AccuracyGoal -> Infinity, Assumptions :> $Assumptions, FourierParameters -> {0, 1}, GenerateConditions -> False, Method -> Automatic, PerformanceGoal :> $PerformanceGoal, PrecisionGoal -> Automatic, WorkingPrecision -> Automatic}",
      ),
      (
        "FourierTransform[Exp[-2 x^2 - 2 y^2], {x, y}, {u, v}]",
        "E^((-u^2 - v^2)/8)/4",
      ),
      (
        "FourierTransform[f'[t], t, w, FourierParameters -> {0, -2 Pi}]",
        "(2*I)*Pi*w*FourierTransform[f[t], t, w]",
      ),
      (
        "FourierTransform[f'[t], t, w, FourierParameters -> {1, 1}]",
        "-I*w*FourierTransform[f[t], t, w]",
      ),
      ("Attributes[FourierTransform]", "{Protected, ReadProtected}"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod issue_4236_substitution_state {
  use super::*;

  // An integrand the substitution search refuses leaves its depth and the
  // silenced messages as they were: later integrals and messages still work.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "x = Integrate[r BesselJ[0, r], r]; Integrate[BesselJ[1, r], r]",
        "-BesselJ[0, r]",
      ),
      (
        "Integrate[r BesselJ[1, r]^3, r]; {Integrate[BesselJ[1, r], r], Integrate[BesselJ[1, q], q], Integrate[BesselJ[1, r], {r, 0, 2}], Integrate[Sin[r], r]}",
        "{-BesselJ[0, r], -BesselJ[0, q], 1 - BesselJ[0, 2], -Cos[r]}",
      ),
      (
        "Integrate[r^2 BesselY[0, r]^3, r]; Integrate[BesselY[1, r], r]",
        "-BesselY[0, r]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod issue_4235_bessel_antiderivatives {
  use super::*;

  // Powers times Bessel functions integrate by the recurrences or to a
  // hypergeometric function, with and without bounds.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("Integrate[BesselJ[1, r], r]", "-BesselJ[0, r]"),
      (
        "Integrate[r BesselJ[0, r], r]",
        "(r^2*Hypergeometric0F1Regularized[2, -1/4*r^2])/2",
      ),
      (
        "Integrate[r^2 BesselJ[1, r], r]",
        "(r^4*Hypergeometric0F1Regularized[3, -1/4*r^2])/4",
      ),
      (
        "Integrate[r^3 BesselJ[2, r], r]",
        "(r^6*Hypergeometric0F1Regularized[4, -1/4*r^2])/8",
      ),
      (
        "Integrate[r BesselJ[0, k r], {r, 0, 1}, Assumptions -> k > 0]",
        "BesselJ[1, k]/k",
      ),
      (
        "Integrate[r BesselJ[0, k r], r]",
        "(r^2*Hypergeometric0F1Regularized[2, -1/4*(k^2*r^2)])/2",
      ),
      (
        "Integrate[r^2 BesselJ[1, k r], r]",
        "(k*r^4*Hypergeometric0F1Regularized[3, -1/4*(k^2*r^2)])/4",
      ),
      (
        "Integrate[r^n BesselJ[n - 1, r], r]",
        "(r^(2*n)*Hypergeometric0F1Regularized[1 + n, -1/4*r^2])/2^n",
      ),
      (
        "Integrate[r^(n + 1) BesselJ[n, r], r]",
        "2^(-1 - n)*r^(2 + 2*n)*Hypergeometric0F1Regularized[2 + n, -1/4*r^2]",
      ),
      (
        "Integrate[r^(1 - n) BesselJ[n, r], r]",
        "(n*(2^(1 - n) - r^(1 - n)*BesselJ[-1 + n, r]*Gamma[n]))/Gamma[1 + n]",
      ),
      (
        "Integrate[BesselJ[2, r]/r, r]",
        "(r - 2*BesselJ[1, r])/(2*r)",
      ),
      (
        "Integrate[BesselJ[1, r]/r^0, {r, 0, 2}]",
        "1 - BesselJ[0, 2]",
      ),
      ("Integrate[r BesselY[0, r], r]", "r*BesselY[1, r]"),
      (
        "Integrate[r BesselI[0, r], r]",
        "(r^2*Hypergeometric0F1Regularized[2, r^2/4])/2",
      ),
      ("Integrate[r BesselK[0, r], r]", "-(r*BesselK[1, r])"),
      (
        "Integrate[r^2 BesselI[1, r], r]",
        "(r^4*Hypergeometric0F1Regularized[3, r^2/4])/4",
      ),
      ("Integrate[BesselY[1, r], r]", "-BesselY[0, r]"),
      ("Integrate[BesselI[1, r], r]", "BesselI[0, r]"),
      ("Integrate[BesselK[1, r], r]", "-BesselK[0, r]"),
      ("Integrate[r BesselJ[0, r], {r, 0, 1}]", "BesselJ[1, 1]"),
      ("Integrate[r BesselJ[0, 2 r], {r, 0, 1}]", "BesselJ[1, 2]/2"),
      (
        "Integrate[r^2 BesselJ[1, r], {r, 0, 3/2}]",
        "(9*BesselJ[2, 3/2])/4",
      ),
      ("Integrate[r^3 BesselJ[2, r], {r, 0, 2}]", "8*BesselJ[3, 2]"),
      (
        "Integrate[r BesselJ[0, k r], {r, 0, a}]",
        "(a*BesselJ[1, a*k])/k",
      ),
      (
        "Integrate[BesselJ[0, r], r]",
        "r*HypergeometricPFQ[{1/2}, {1, 3/2}, -1/4*r^2]",
      ),
      (
        "Integrate[r BesselJ[1, r], r]",
        "(r^3*HypergeometricPFQ[{3/2}, {2, 5/2}, -1/4*r^2])/6",
      ),
      (
        "Integrate[r^3 BesselJ[0, r], r]",
        "-(r^2*(-2*BesselJ[2, r] + r*BesselJ[3, r]))",
      ),
      (
        "Integrate[r BesselJ[0, r]^2, r]",
        "(r^2*(BesselJ[0, r]^2 + BesselJ[1, r]^2))/2",
      ),
      (
        "Integrate[BesselJ[0, r] BesselJ[1, r], r]",
        "-1/2*BesselJ[0, r]^2",
      ),
      ("Integrate[BesselJ[1, 2 r], r]", "(1 - BesselJ[0, 2*r])/2"),
      (
        "Integrate[3 r BesselJ[0, r] + r, r]",
        "r^2/2 + (3*r^2*Hypergeometric0F1Regularized[2, -1/4*r^2])/2",
      ),
      (
        "Integrate[BesselJ[2, r], r]",
        "(r^3*HypergeometricPFQ[{3/2}, {5/2, 3}, -1/4*r^2])/24",
      ),
      (
        "Integrate[BesselJ[3, r], r]",
        "1 - (2*BesselJ[1, r])/r - BesselJ[2, r]",
      ),
      (
        "Integrate[BesselJ[1, r]^2/r, r]",
        "(1 - HypergeometricPFQ[{1/2}, {1, 2}, -r^2])/2",
      ),
      (
        "Integrate[r^2 BesselJ[0, r], r]",
        "(r^3*HypergeometricPFQ[{3/2}, {1, 5/2}, -1/4*r^2])/3",
      ),
      (
        "Integrate[BesselJ[2, r]/r^2, r]",
        "(r*HypergeometricPFQ[{1/2}, {3/2, 3}, -1/4*r^2])/8",
      ),
      ("Integrate[BesselJ[1, k r], r]", "(1 - BesselJ[0, k*r])/k"),
      ("Integrate[BesselJ[1, r/2], r]", "2*(1 - BesselJ[0, r/2])"),
      ("Integrate[BesselY[1, 2 r], r]", "-1/2*BesselY[0, 2*r]"),
      ("Integrate[BesselI[1, 2 r], r]", "(-1 + BesselI[0, 2*r])/2"),
      ("Integrate[BesselK[1, 2 r], r]", "-1/2*BesselK[0, 2*r]"),
      (
        "Integrate[BesselJ[5, r], r]",
        "1 - (8*BesselJ[2, r])/r^2 - (4*BesselJ[3, r])/r - BesselJ[4, r]",
      ),
      (
        "Integrate[BesselJ[4, r], r]",
        "(r^5*HypergeometricPFQ[{5/2}, {7/2, 5}, -1/4*r^2])/1920",
      ),
      (
        "Integrate[r^4 BesselJ[1, r], r]",
        "-(r^3*(-4*BesselJ[3, r] + r*BesselJ[4, r]))",
      ),
      (
        "Integrate[r^3 BesselJ[0, k r], r]",
        "-((r^2*(-2*BesselJ[2, k*r] + k*r*BesselJ[3, k*r]))/k^2)",
      ),
      ("Integrate[BesselJ[3, r]/r^2, r]", "1/8 - BesselJ[2, r]/r^2"),
      (
        "Integrate[BesselJ[1, r]/r, r]",
        "(r*HypergeometricPFQ[{1/2}, {3/2, 2}, -1/4*r^2])/2",
      ),
      (
        "Integrate[BesselJ[3, r]/r, r]",
        "(r^3*HypergeometricPFQ[{3/2}, {5/2, 4}, -1/4*r^2])/144",
      ),
      (
        "Integrate[BesselI[0, r], r]",
        "r*HypergeometricPFQ[{1/2}, {1, 3/2}, r^2/4]",
      ),
      (
        "Integrate[BesselI[2, r], r]",
        "(r^3*HypergeometricPFQ[{3/2}, {5/2, 3}, r^2/4])/24",
      ),
      ("Integrate[BesselI[2, r]/r, r]", "-1/2 + BesselI[1, r]/r"),
      ("Integrate[BesselK[2, r]/r, r]", "-(BesselK[1, r]/r)"),
      ("Integrate[BesselY[2, r]/r, r]", "-(BesselY[1, r]/r)"),
      (
        "Integrate[r BesselK[0, k r], r]",
        "-((r*BesselK[1, k*r])/k)",
      ),
      ("Integrate[r BesselY[0, k r], r]", "(r*BesselY[1, k*r])/k"),
      (
        "Integrate[r BesselI[0, k r], {r, 0, a}]",
        "(a*BesselI[1, a*k])/k",
      ),
      ("Integrate[r BesselK[0, r], {r, 0, 1}]", "1 - BesselK[1, 1]"),
      (
        "Integrate[r BesselY[0, r], {r, 0, 1}]",
        "2/Pi + BesselY[1, 1]",
      ),
      (
        "Integrate[r BesselJ[0, r], {r, 1, 2}]",
        "-BesselJ[1, 1] + 2*BesselJ[1, 2]",
      ),
      (
        "Integrate[r BesselJ[1, r]^2, r]",
        "(r^2*(BesselJ[1, r]^2 - BesselJ[0, r]*BesselJ[2, r]))/2",
      ),
      (
        "Integrate[r BesselJ[0, k r]^2, r]",
        "(r^2*(BesselJ[0, k*r]^2 + BesselJ[1, k*r]^2))/2",
      ),
      (
        "Integrate[r BesselJ[0, r]^2, {r, 0, 1}]",
        "(BesselJ[0, 1]^2 + BesselJ[1, 1]^2)/2",
      ),
      (
        "Integrate[r^3 BesselJ[0, r], {r, 0, 1}]",
        "2*BesselJ[2, 1] - BesselJ[3, 1]",
      ),
      (
        "Integrate[BesselJ[0, r], {r, 0, 1}]",
        "HypergeometricPFQ[{1/2}, {1, 3/2}, -1/4]",
      ),
      (
        "Integrate[r^2 BesselK[1, r], {r, 0, 1}]",
        "2 - BesselK[2, 1]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod issue_4226_bessel_k_integrals {
  use super::*;

  // Integral representations of BesselK, the transforms of steps and square
  // roots, nested assumptions, and half-integer Bessel functions at numbers.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "LaplaceTransform[HeavisideTheta[t - 1]/Sqrt[t^2 - 1], t, s]",
        "BesselK[0, s]",
      ),
      (
        "LaplaceTransform[UnitStep[t - 1]/Sqrt[t^2 - 1], t, s]",
        "BesselK[0, s]",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - 2]/Sqrt[t^2 - 4], t, s]",
        "BesselK[0, 2*s]",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - a]/Sqrt[t^2 - a^2], t, s, Assumptions -> a > 0]",
        "BesselK[0, a*s]",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - 1]/Sqrt[t - 1], t, s]",
        "Sqrt[Pi]/(E^s*Sqrt[s])",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - 1] t, t, s]",
        "(1 + s)/(E^s*s^2)",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - 1] Sqrt[t^2 - 1], t, s]",
        "BesselK[1, s]/s",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - 3]/Sqrt[(t - 2)^2 - 1], t, s]",
        "LaplaceTransform[HeavisideTheta[-3 + t]/Sqrt[-1 + (-2 + t)^2], t, s]",
      ),
      (
        "LaplaceTransform[1/Sqrt[t^2 + 1], t, s]",
        "(Pi*(-BesselY[0, s] + StruveH[0, s]))/2",
      ),
      (
        "Integrate[Exp[-s t]/Sqrt[t^2 - 1], {t, 1, Infinity}, Assumptions -> s > 0]",
        "BesselK[0, s]",
      ),
      (
        "Integrate[Exp[-2 t]/Sqrt[t^2 - 1], {t, 1, Infinity}]",
        "BesselK[0, 2]",
      ),
      (
        "Integrate[Exp[-s t]/Sqrt[t^2 - a^2], {t, a, Infinity}, Assumptions -> s > 0 && a > 0]",
        "BesselK[0, a*s]",
      ),
      (
        "Integrate[Exp[-s t] Sqrt[t^2 - 1], {t, 1, Infinity}, Assumptions -> s > 0]",
        "BesselK[1, s]/s",
      ),
      (
        "Integrate[t Exp[-s t]/Sqrt[t^2 - 1], {t, 1, Infinity}, Assumptions -> s > 0]",
        "BesselK[1, s]",
      ),
      (
        "Integrate[Exp[-s t] (t^2 - 1)^(3/2), {t, 1, Infinity}, Assumptions -> s > 0]",
        "(3*BesselK[2, s])/s^2",
      ),
      (
        "Integrate[Exp[-s Cosh[u]], {u, 0, Infinity}, Assumptions -> s > 0]",
        "Integrate[E^(-(s*Cosh[u])), {u, 0, Infinity}, Assumptions -> s > 0]",
      ),
      (
        "Integrate[Exp[-2 Cosh[u]], {u, 0, Infinity}]",
        "Integrate[E^(-2*Cosh[u]), {u, 0, Infinity}]",
      ),
      (
        "Integrate[Exp[-s Cosh[u]] Cosh[u], {u, 0, Infinity}, Assumptions -> s > 0]",
        "Integrate[Cosh[u]/E^(s*Cosh[u]), {u, 0, Infinity}, Assumptions -> s > 0]",
      ),
      (
        "Integrate[Exp[-s Cosh[u]] Cosh[2 u], {u, 0, Infinity}, Assumptions -> s > 0]",
        "Integrate[Cosh[2*u]/E^(s*Cosh[u]), {u, 0, Infinity}, Assumptions -> s > 0]",
      ),
      (
        "Integrate[Exp[-s Cosh[u]], {u, -Infinity, Infinity}, Assumptions -> s > 0]",
        "Integrate[E^(-(s*Cosh[u])), {u, -Infinity, Infinity}, Assumptions -> s > 0]",
      ),
      (
        "Integrate[Exp[-s Cosh[u]], {u, 0, Infinity}]",
        "Integrate[E^(-(s*Cosh[u])), {u, 0, Infinity}]",
      ),
      (
        "Integrate[Exp[-s t]/Sqrt[t^2 - 1], {t, 1, Infinity}]",
        "ConditionalExpression[BesselK[0, s], Re[s] > 0]",
      ),
      (
        "Integrate[Cos[s t]/Sqrt[t^2 + 1], {t, 0, Infinity}, Assumptions -> s > 0]",
        "BesselK[0, s]",
      ),
      (
        "Integrate[Exp[-t - s/t]/t, {t, 0, Infinity}, Assumptions -> s > 0]",
        "2*BesselK[0, 2*Sqrt[s]]",
      ),
      (
        "Integrate[Exp[-a t - b/t], {t, 0, Infinity}, Assumptions -> a > 0 && b > 0]",
        "2*Sqrt[b/a]*BesselK[1, 2*Sqrt[a*b]]",
      ),
      (
        "Integrate[Exp[-s Cosh[u]] Sinh[u]^2, {u, 0, Infinity}, Assumptions -> s > 0]",
        "Integrate[Sinh[u]^2/E^(s*Cosh[u]), {u, 0, Infinity}, Assumptions -> s > 0]",
      ),
      (
        "Integrate[Exp[-s t]/(t^2 - 1)^(3/4), {t, 1, Infinity}, Assumptions -> s > 0]",
        "(s^(1/4)*BesselK[-1/4, s]*Gamma[1/4])/(2^(1/4)*Sqrt[Pi])",
      ),
      (
        "Integrate[Exp[-3 t]/Sqrt[t^2 - 4], {t, 2, Infinity}]",
        "BesselK[0, 6]",
      ),
      (
        "Integrate[t Exp[-s t] Sqrt[t^2 - 1], {t, 1, Infinity}, Assumptions -> s > 0]",
        "BesselK[2, s]/s",
      ),
      (
        "Integrate[Exp[-s t] Sqrt[t^2 - a^2], {t, a, Infinity}, Assumptions -> s > 0 && a > 0]",
        "(a*BesselK[1, a*s])/s",
      ),
      (
        "Integrate[Cos[s t]/(t^2 + 1)^(3/2), {t, 0, Infinity}, Assumptions -> s > 0]",
        "s*BesselK[1, s]",
      ),
      (
        "Integrate[Cos[s t]/Sqrt[t^2 + a^2], {t, 0, Infinity}, Assumptions -> s > 0 && a > 0]",
        "BesselK[0, a*s]",
      ),
      (
        "Integrate[Cos[2 t]/Sqrt[t^2 + 9], {t, 0, Infinity}]",
        "BesselK[0, 6]",
      ),
      (
        "Integrate[Cos[s t]/Sqrt[t^2 + 1], {t, -Infinity, Infinity}, Assumptions -> s > 0]",
        "2*BesselK[0, s]",
      ),
      (
        "Integrate[Cos[s t]/Sqrt[t^2 + 1], {t, 0, Infinity}]",
        "ConditionalExpression[BesselK[0, Abs[s]], Element[s, Reals]]",
      ),
      (
        "Integrate[Exp[-t - 1/t]/t, {t, 0, Infinity}]",
        "2*BesselK[0, 2]",
      ),
      (
        "Integrate[Exp[-t - 1/t], {t, 0, Infinity}]",
        "2*BesselK[1, 2]",
      ),
      (
        "Integrate[t Exp[-t - 1/t], {t, 0, Infinity}]",
        "2*BesselK[2, 2]",
      ),
      (
        "Integrate[Exp[-t - 1/t]/t^2, {t, 0, Infinity}]",
        "2*BesselK[1, 2]",
      ),
      (
        "Integrate[Exp[-t - 1/t]/Sqrt[t], {t, 0, Infinity}]",
        "Sqrt[Pi]/E^2",
      ),
      (
        "Integrate[Exp[-a t - b/t]/t, {t, 0, Infinity}, Assumptions -> a > 0 && b > 0]",
        "2*BesselK[0, 2*Sqrt[a*b]]",
      ),
      (
        "Integrate[t^2 Exp[-a t - b/t], {t, 0, Infinity}, Assumptions -> a > 0 && b > 0]",
        "2*(b/a)^(3/2)*BesselK[3, 2*Sqrt[a*b]]",
      ),
      (
        "Integrate[Exp[-t - s/t]/t, {t, 0, Infinity}]",
        "ConditionalExpression[2*BesselK[0, 2*Sqrt[s]], Re[s] > 0]",
      ),
      (
        "Integrate[Exp[-t^2 - 1/t^2], {t, 0, Infinity}]",
        "Sqrt[Pi]/(2*E^2)",
      ),
      (
        "LaplaceTransform[1/Sqrt[t^2 + 4], t, s]",
        "(Pi*(-BesselY[0, 2*s] + StruveH[0, 2*s]))/2",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - 1] t^2, t, s]",
        "(2 + 2*s + s^2)/(E^s*s^3)",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - 2] Exp[-t], t, s]",
        "1/(E^(2*(1 + s))*(1 + s))",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - 2] Sin[t], t, s]",
        "(Cos[2] + s*Sin[2])/(E^(2*s)*(1 + s^2))",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - a] t, t, s, Assumptions -> a > 0]",
        "(1 + a*s)/(E^(a*s)*s^2)",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - 1] f[t], t, s]",
        "LaplaceTransform[f[t]*HeavisideTheta[-1 + t], t, s]",
      ),
      (
        "LaplaceTransform[HeavisideTheta[t - 1] t/Sqrt[t^2 - 1], t, s]",
        "BesselK[1, s]",
      ),
      ("LaplaceTransform[HeavisideTheta[t + 1] t, t, s]", "s^(-2)"),
      (
        "Options[LaplaceTransform]",
        "{AccuracyGoal -> Infinity, Analytic -> True, Assumptions :> $Assumptions, GenerateConditions -> False, Method -> Automatic, PerformanceGoal :> $PerformanceGoal, PrecisionGoal -> Automatic, PrincipalValue -> False, WorkingPrecision -> Automatic}",
      ),
      ("FunctionExpand[BesselK[1/2, 2]]", "Sqrt[Pi]/(2*E^2)"),
      ("FunctionExpand[BesselK[3/2, 2]]", "(3*Sqrt[Pi])/(4*E^2)"),
      ("FunctionExpand[BesselJ[1/2, 2]]", "Sin[2]/Sqrt[Pi]"),
      ("FunctionExpand[BesselI[1/2, 2]]", "Sinh[2]/Sqrt[Pi]"),
      ("FunctionExpand[BesselY[1/2, 2]]", "-(Cos[2]/Sqrt[Pi])"),
      (
        "FunctionExpand[BesselK[1/2, 2 Sqrt[a]]]",
        "Sqrt[Pi]/(2*a^(1/4)*E^(2*Sqrt[a]))",
      ),
      ("FunctionExpand[1 + BesselK[-1/2, 3]]", "1 + Sqrt[Pi/6]/E^3"),
      ("BesselK[1/2, 2]", "BesselK[1/2, 2]"),
      ("Assuming[{a > 0, b > 0}, $Assumptions]", "a > 0 && b > 0"),
      (
        "Assuming[a > 0, Assuming[{b > 0, c > 0}, $Assumptions]]",
        "b > 0 && c > 0 && a > 0",
      ),
      (
        "Assuming[a > 0, Assuming[b > 0, $Assumptions]]",
        "b > 0 && a > 0",
      ),
      (
        "Assuming[a > 0, Assuming[a > 0 && b > 0, $Assumptions]]",
        "a > 0 && b > 0 && a > 0",
      ),
      (
        "D[Hypergeometric0F1Regularized[2, x^2], x]",
        "2*x*Hypergeometric0F1Regularized[3, x^2]",
      ),
      (
        "D[Hypergeometric0F1Regularized[b, a x], x]",
        "a*Hypergeometric0F1Regularized[1 + b, a*x]",
      ),
      (
        "Assuming[a > 0, Assuming[b > 0, $Assumptions]]",
        "b > 0 && a > 0",
      ),
      ("Assuming[a > 0, Assuming[a > 0, $Assumptions]]", "a > 0"),
      (
        "Assuming[a > 0, Assuming[b > 0, Simplify[Sqrt[a^2 b^2]]]]",
        "a*b",
      ),
      ("Assuming[a > 0, Simplify[Sqrt[a^2 b^2], b > 0]]", "a*b"),
      (
        "Assuming[a > 0, Integrate[x^(a b - 1), {x, 0, 1}, Assumptions -> b > 0]]",
        "1/(a*b)",
      ),
      (
        "Assuming[a > 0, Limit[a x, x -> Infinity, Assumptions -> b > 0]]",
        "a*Infinity",
      ),
      ("Assuming[a > 0, Limit[a x, x -> Infinity]]", "Infinity"),
      (
        "Assuming[a > 0, Integrate[Exp[-a x], {x, 0, Infinity}, Assumptions -> b > 0]]",
        "a^(-1)",
      ),
      (
        "Assuming[a > 0, Assuming[b > 0, Integrate[Exp[-a b x], {x, 0, Infinity}]]]",
        "1/(a*b)",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod issue_4232_symbolic_poles {
  use super::*;

  // The place of a pole that depends on a symbol is a condition of the
  // integral, unless the assumptions decide it.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Integrate[1/(x - s)^2, {x, 0, 1}]",
        "ConditionalExpression[1/((-1 + s)*s), Re[s] > 1 || Re[s] < 0 || NotElement[s, Reals]]",
      ),
      (
        "Integrate[1/(x - s), {x, 0, 1}]",
        "ConditionalExpression[Log[1 - s] - Log[-s], Re[s] > 1 || Re[s] < 0 || NotElement[s, Reals]]",
      ),
      (
        "Integrate[1/(x - s)^2, {x, 0, 1}, Assumptions -> s > 1]",
        "1/((-1 + s)*s)",
      ),
      (
        "Integrate[1/(x - s), {x, 0, 1}, Assumptions -> s > 1]",
        "Log[(-1 + s)/s]",
      ),
      (
        "Integrate[1/(x - s)^2, {x, 0, 1}, Assumptions -> s < 0]",
        "1/((-1 + s)*s)",
      ),
      (
        "Integrate[1/(x - s), {x, 0, 1}, Assumptions -> s < 0]",
        "Log[(-1 + s)/s]",
      ),
      (
        "Integrate[1/(x + s), {x, 0, 1}, Assumptions -> s > 0]",
        "Log[1 + s^(-1)]",
      ),
      (
        "Integrate[1/(x + s)^2, {x, 0, 1}]",
        "ConditionalExpression[(s + s^2)^(-1), Re[s] > 0 || Re[s] < -1 || NotElement[s, Reals]]",
      ),
      (
        "Integrate[1/(x + s)^2, {x, 0, Infinity}, Assumptions -> s > 0]",
        "s^(-1)",
      ),
      (
        "Integrate[1/(x^2 + s^2), {x, 0, 1}, Assumptions -> s > 0]",
        "ArcTan[s^(-1)]/s",
      ),
      (
        "Integrate[1/(x - s)^2, {x, 0, 1}, GenerateConditions -> False]",
        "1/((-1 + s)*s)",
      ),
      (
        "Integrate[1/x, {x, a, b}, Assumptions -> 0 < a < b]",
        "Log[b/a]",
      ),
      (
        "Integrate[1/(1 - s x)^2, {x, 0, 1}, Assumptions -> 0 < s < 1]",
        "(1 - s)^(-1)",
      ),
      (
        "Integrate[1/(x - s), {x, 0, 1}, GenerateConditions -> False, Assumptions -> 0 < s < 1]",
        "-I*Pi + Log[-1 + s^(-1)]",
      ),
      (
        "Integrate[1/(x - s), {x, 0, 1}, GenerateConditions -> False]",
        "Log[1 - s] - Log[-s]",
      ),
      (
        "Integrate[1/(x - s), {x, 0, 1}, Assumptions -> s > 0]",
        "ConditionalExpression[Log[(-1 + s)/s], s > 1]",
      ),
      (
        "Integrate[1/(x - s), {x, 0, 1}, Assumptions -> Element[s, Reals]]",
        "ConditionalExpression[Log[(-1 + s)/s], s >= 1 || s <= 0]",
      ),
      (
        "Integrate[1/(x - s)^2, {x, -s, s}, Assumptions -> s > 0]",
        "Integrate[(-s + x)^(-2), {x, -s, s}, Assumptions -> s > 0]",
      ),
      (
        "Integrate[1/(x - s)^2, {x, 2 s, 3 s}, Assumptions -> s > 0]",
        "1/(2*s)",
      ),
      (
        "Integrate[1/(x - s), {x, 2 s, 3 s}, Assumptions -> s > 0]",
        "Log[2]",
      ),
      (
        "Integrate[1/(x^2 - s^2), {x, 0, 1}]",
        "ConditionalExpression[-(ArcTanh[s^(-1)]/s), Re[s] > 1 || Re[s] < -1 || NotElement[s, Reals]]",
      ),
      (
        "Integrate[1/(x - s)^2, {x, 1, Infinity}]",
        "ConditionalExpression[(1 - s)^(-1), Im[s] != 0 || Re[s] <= 1]",
      ),
      (
        "Integrate[1/(x - s)^3, {x, 1, Infinity}, Assumptions -> s < 0]",
        "1/(2*(-1 + s)^2)",
      ),
      (
        "Integrate[1/(x - s)^2, {x, 0, 1}, Assumptions -> s > 0]",
        "ConditionalExpression[1/((-1 + s)*s), s > 1]",
      ),
      (
        "Integrate[1/(2 x - s)^2, {x, 0, 1}]",
        "ConditionalExpression[1/((-2 + s)*s), Re[s] > 2 || Re[s] < 0 || NotElement[s, Reals]]",
      ),
      (
        "Integrate[1/(a x + 1)^2, {x, 0, 1}]",
        "ConditionalExpression[(1 + a)^(-1), Re[a] > 0 || Inequality[-1, Less, Re[a], Less, 0] || NotElement[a, Reals]]",
      ),
      (
        "Integrate[1/(a x + 1)^2, {x, 0, 1}, Assumptions -> a > 0]",
        "(1 + a)^(-1)",
      ),
      (
        "Integrate[x/(x + s), {x, 0, 1}, Assumptions -> s > 0]",
        "1 + s*Log[s] - s*Log[1 + s]",
      ),
      (
        "Integrate[1/(x - s - 1)^2, {x, 0, 1}]",
        "ConditionalExpression[(s + s^2)^(-1), Re[s] > 0 || Re[s] < -1 || NotElement[s, Reals]]",
      ),
      (
        "Integrate[1/(x - s t)^2, {x, 0, 1}]",
        "ConditionalExpression[1/(s*t*(-1 + s*t)), Re[s*t] > 1 || Re[s*t] < 0 || NotElement[s*t, Reals]]",
      ),
      (
        "Integrate[1/(x - s - t)^2, {x, 0, 1}]",
        "ConditionalExpression[1/((-1 + s + t)*(s + t)), Re[s + t] > 1 || Re[s + t] < 0 || NotElement[s + t, Reals]]",
      ),
      (
        "Integrate[1/(1 - s x)^2, {x, 0, 1}]",
        "ConditionalExpression[(1 - s)^(-1), Inequality[0, Less, Re[s], Less, 1] || Re[s] < 0 || NotElement[s, Reals]]",
      ),
      (
        "Integrate[1/(1 - s x), {x, 0, 1}]",
        "ConditionalExpression[-(Log[1 - s]/s), Inequality[0, Less, Re[s], Less, 1] || Re[s] < 0 || NotElement[s, Reals]]",
      ),
      (
        "Integrate[1/(a x + 1)^2, {x, 0, 3}]",
        "ConditionalExpression[3/(1 + 3*a), Re[a] > 0 || Inequality[-1/3, Less, Re[a], Less, 0] || NotElement[a, Reals]]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // The assumptions put the pole inside: the integral diverges.
  #[test]
  fn poles_inside_the_range() {
    for (code, expected) in [
      (
        "Integrate[(-s + x)^(-2), {x, 0, 1}, Assumptions -> 0 < s < 1]",
        "Integrate[(-s + x)^(-2), {x, 0, 1}, Assumptions -> 0 < s < 1]",
      ),
      (
        "Integrate[(-s + x)^(-1), {x, 0, 1}, Assumptions -> 0 < s < 1]",
        "Integrate[(-s + x)^(-1), {x, 0, 1}, Assumptions -> 0 < s < 1]",
      ),
      (
        "Integrate[Sqrt[x]/(-s + x), {x, 0, 1}, Assumptions -> 0 < s < 1]",
        "Integrate[Sqrt[x]/(-s + x), {x, 0, 1}, Assumptions -> 0 < s < 1]",
      ),
      (
        "Integrate[(-s^2 + x^2)^(-1), {x, 0, 1}, Assumptions -> 0 < s < 1]",
        "Integrate[(-s^2 + x^2)^(-1), {x, 0, 1}, Assumptions -> 0 < s < 1]",
      ),
      (
        "Integrate[(-s + x)^(-2), {x, 0, Infinity}, Assumptions -> s > 0]",
        "Integrate[(-s + x)^(-2), {x, 0, Infinity}, Assumptions -> s > 0]",
      ),
      (
        "Integrate[(-s + x)^(-2), {x, a, b}, Assumptions -> a < s < b]",
        "Integrate[(-s + x)^(-2), {x, a, b}, Assumptions -> a < s < b]",
      ),
      (
        "Integrate[(1 - s*x)^(-1), {x, 0, 1}, Assumptions -> s > 2]",
        "Integrate[(1 - s*x)^(-1), {x, 0, 1}, Assumptions -> s > 2]",
      ),
      (
        "Integrate[Cos[x]/(-s + x), {x, 0, 1}, Assumptions -> 0 < s < 1]",
        "Integrate[Cos[x]/(-s + x), {x, 0, 1}, Assumptions -> 0 < s < 1]",
      ),
    ] {
      clear_state();
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, expected, "{code}");
      assert!(
        result
          .warnings
          .iter()
          .any(|w| w.contains("Integrate::idiv")),
        "{code}: {:?}",
        result.warnings
      );
    }
  }
}

mod issue_4231_principal_values {
  use super::*;

  // PrincipalValue -> True approaches a pole, and the ends of the line,
  // symmetrically.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Integrate[1/x, {x, -1, 2}, PrincipalValue -> True]",
        "Log[2]",
      ),
      (
        "Integrate[1/(x - 1/3), {x, 0, 1}, PrincipalValue -> True]",
        "Log[2]",
      ),
      (
        "Integrate[Cos[x]/x, {x, -1, 2}, PrincipalValue -> True]",
        "-CosIntegral[1] + CosIntegral[2]",
      ),
      (
        "Integrate[1/((1 + t^2) (t - 2)), {t, -Infinity, Infinity}, PrincipalValue -> True]",
        "(-2*Pi)/5",
      ),
      (
        "Integrate[1/x^3, {x, -1, 2}, PrincipalValue -> True]",
        "3/8",
      ),
      ("Integrate[1/x^3, {x, -1, 1}, PrincipalValue -> True]", "0"),
      (
        "Integrate[1/(x^2 - 1), {x, 0, 2}, PrincipalValue -> True]",
        "-1/2*Log[3]",
      ),
      (
        "Integrate[1/(x^2 - 1), {x, 0, Infinity}, PrincipalValue -> True]",
        "0",
      ),
      (
        "Integrate[1/(x^2 - 1), {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "0",
      ),
      (
        "Integrate[Tan[x], {x, 0, 2}, PrincipalValue -> True]",
        "Log[-Sec[2]]",
      ),
      (
        "Integrate[Exp[x]/x, {x, -1, 2}, PrincipalValue -> True]",
        "-ExpIntegralEi[-1] + ExpIntegralEi[2]",
      ),
      (
        "Integrate[1/Log[x], {x, 0, 2}, PrincipalValue -> True]",
        "LogIntegral[2]",
      ),
      (
        "Integrate[x, {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "0",
      ),
      (
        "Integrate[x/(1 + x^2), {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "0",
      ),
      ("Integrate[x^2, {x, 0, 1}, PrincipalValue -> True]", "1/3"),
      (
        "Integrate[Sin[x]/x, {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "Pi",
      ),
      (
        "Integrate[1/x, {x, -a, b}, PrincipalValue -> True, Assumptions -> a > 0 && b > 0]",
        "Log[b/a]",
      ),
      (
        "Integrate[1/(x - s), {x, 0, 1}, PrincipalValue -> True, Assumptions -> 0 < s < 1]",
        "Log[-1 + s^(-1)]",
      ),
      (
        "Integrate[x^2/(x - s), {x, 0, 1}, PrincipalValue -> True, Assumptions -> 0 < s < 1]",
        "1/2 + s + s^2*Log[-1 + s^(-1)]",
      ),
      (
        "Integrate[Cos[x]/(x - 1), {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "-(Pi*Sin[1])",
      ),
      ("Integrate[1/x, x, PrincipalValue -> True]", "Log[x]"),
      (
        "Integrate[x^3, {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "0",
      ),
      (
        "Integrate[(1 + x)/(1 + x^2), {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "Pi",
      ),
      (
        "Integrate[Sin[x]/(x - 1), {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "Pi*Cos[1]",
      ),
      (
        "Integrate[Exp[I x]/x, {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "I*Pi",
      ),
      (
        "Integrate[Exp[I x]/(x - 2), {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "I*E^(2*I)*Pi",
      ),
      (
        "Integrate[Cos[k x]/(x - 1), {x, -Infinity, Infinity}, PrincipalValue -> True, Assumptions -> k > 0]",
        "-(Pi*Sin[k])",
      ),
      (
        "Integrate[Cos[x]/(x^2 - 1), {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "-(Pi*Sin[1])",
      ),
      (
        "Integrate[x/(x - 1), {x, 0, 2}, PrincipalValue -> True]",
        "2",
      ),
      (
        "Integrate[1/(x - s), {x, 0, 1}, PrincipalValue -> True]",
        "Log[1 - s] - Log[-s]",
      ),
      (
        "Integrate[1/(x - s), {x, -Infinity, Infinity}, PrincipalValue -> True, Assumptions -> Element[s, Reals]]",
        "Integrate[(-s + x)^(-1), {x, -Infinity, Infinity}, PrincipalValue -> True, Assumptions -> Element[s, Reals]]",
      ),
      (
        "Integrate[1/(x - s), {x, 0, 1}, PrincipalValue -> True, Assumptions -> s > 1]",
        "Log[(-1 + s)/s]",
      ),
      (
        "Integrate[1/(x^2 - a^2), {x, 0, Infinity}, PrincipalValue -> True, Assumptions -> a > 0]",
        "0",
      ),
      (
        "Integrate[Cot[x], {x, 1, 4}, PrincipalValue -> True]",
        "Log[-(Csc[1]*Sin[4])]",
      ),
      (
        "Integrate[1/x + 1/(x - 1), {x, -1, 2}, PrincipalValue -> True]",
        "0",
      ),
      (
        "Integrate[1/Sqrt[Abs[x]], {x, -1, 1}, PrincipalValue -> True]",
        "4",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // A pole of even order, one at an end, and a one-sided growth stay.
  #[test]
  fn values_that_do_not_exist() {
    for (code, expected) in [
      (
        "Integrate[x^(-2), {x, -1, 2}, PrincipalValue -> True]",
        "Integrate[x^(-2), {x, -1, 2}, PrincipalValue -> True]",
      ),
      (
        "Integrate[x^(-1), {x, 0, 1}, PrincipalValue -> True]",
        "Integrate[x^(-1), {x, 0, 1}, PrincipalValue -> True]",
      ),
      (
        "Integrate[x^2, {x, -Infinity, Infinity}, PrincipalValue -> True]",
        "Integrate[x^2, {x, -Infinity, Infinity}, PrincipalValue -> True]",
      ),
      (
        "Integrate[x^(-1), {x, 1, Infinity}, PrincipalValue -> True]",
        "Integrate[x^(-1), {x, 1, Infinity}, PrincipalValue -> True]",
      ),
      (
        "Integrate[(-s + x)^(-2), {x, 0, 1}, PrincipalValue -> True, Assumptions -> 0 < s < 1]",
        "Integrate[(-s + x)^(-2), {x, 0, 1}, PrincipalValue -> True, Assumptions -> 0 < s < 1]",
      ),
    ] {
      clear_state();
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, expected, "{code}");
      assert!(
        result
          .warnings
          .iter()
          .any(|w| w.contains("Integrate::idiv")),
        "{code}: {:?}",
        result.warnings
      );
    }
  }
}

/// `ExpIntegralE` and the incomplete `Gamma` stayed unevaluated at complex
/// arguments. <https://github.com/ad-si/Woxi/issues/4233>
mod issue_4233_complex_incomplete_gamma {
  use super::*;

  /// Checks that each input is within a relative `10^-12` of
  /// wolframscript's value.
  fn close(cases: &[(&str, &str)]) {
    for (input, value) in cases {
      clear_state();
      assert_eq!(
        interpret(&format!(
          "With[{{v = {input}}}, NumericQ[v] && \
           Abs[v - ({value})] <= 10^-12 Abs[{value}]]"
        ))
        .unwrap(),
        "True",
        "{input}"
      );
    }
  }

  #[test]
  fn machine_values() {
    close(&[
      (
        "ExpIntegralE[1, 0.5 + 0.2 I]",
        "0.4927687123319852 - 0.22342522586908423 I",
      ),
      (
        "ExpIntegralE[2, 0.5 I]",
        "0.33873810751445765 - 0.5683175780075093 I",
      ),
      (
        "N[ExpIntegralE[1, I]]",
        "-0.33740392290096816 - 0.6247132564277136 I",
      ),
      (
        "Gamma[0, 0.5 I]",
        "0.1777840788066129 - 1.0776889087518298 I",
      ),
      (
        "Gamma[0.5, 0.5 I]",
        "0.633452115329471 - 0.811573640824644 I",
      ),
      (
        "Gamma[3, 1. + I]",
        "2.0333039439981007 - 0.4431750612267971 I",
      ),
      (
        "Gamma[-2, 1. + I]",
        "-0.04955071536061256 - 0.012272298606401413 I",
      ),
      (
        "Gamma[-1.5, -3. + I]",
        "1.1370349782071376 - 1.353840252967868 I",
      ),
      (
        "ExpIntegralE[0, 1. + I]",
        "-0.055396882653349626 - 0.2541629929997626 I",
      ),
      (
        "ExpIntegralE[-2, 1. + I]",
        "-0.6191197513062243 - 0.3975322206928259 I",
      ),
    ]);
  }

  #[test]
  fn complex_orders() {
    close(&[
      (
        "ExpIntegralE[2 + I, 1.5]",
        "0.06827084723146398 - 0.019407012101288576 I",
      ),
      (
        "ExpIntegralE[1/2 + I, 2. + I]",
        "-0.004816375564064935 - 0.04575530719477437 I",
      ),
      (
        "Gamma[1. + I, 2.]",
        "0.06463204417295854 + 0.1128402940494263 I",
      ),
      (
        "Gamma[-1 + 0.5 I, -2.]",
        "0.03817902203592666 + 0.9753559217166174 I",
      ),
    ]);
  }

  // The continued fraction, the asymptotic series near the negative axis,
  // and the power series each cover their part of the plane.
  #[test]
  fn large_arguments() {
    close(&[
      (
        "ExpIntegralE[1, 30. + 40. I]",
        "-1.844267087203956*^-15 + 1.3144752332293905*^-16 I",
      ),
      (
        "ExpIntegralE[1, 100. I]",
        "0.005148825142610494 - 0.00857085990584033 I",
      ),
      (
        "Gamma[0, -20. + I]",
        "-1.4940241028177598*^7 + 2.0762891660880797*^7 I",
      ),
      (
        "ExpIntegralE[1, -50. + 0.1 I]",
        "-1.0534867485030333*^20 + 1.0352814161501688*^19 I",
      ),
      (
        "Gamma[20.5, 3. + 4. I]",
        "5.406248188696081*^17 - 2.762817133638087*^11 I",
      ),
      (
        "ExpIntegralE[1, 1.*^-10 I]",
        "22.448635265038924 - 1.5707963266948965 I",
      ),
    ]);
  }

  // The algorithms agree where one takes over from another.
  #[test]
  fn recurrence_across_the_plane() {
    // n E_{n+1}(z) = E^-z - z E_n(z)
    assert_eq!(
      interpret(
        "And @@ Flatten[Table[With[{z = r Exp[I t]}, \
         Abs[n ExpIntegralE[n + 1, z] - Exp[-z] + z ExpIntegralE[n, z]] <= \
         10^-12 (Abs[Exp[-z]] + Abs[z ExpIntegralE[n, z]])], \
         {n, {1, 2, 1/2, 3 + I}}, {r, {0.1, 1., 3.9, 4.1, 30., 131., 200.}}, \
         {t, {-3.1, -2., -0.7, 0.4, 1.6, 2.4, 3.14}}]]"
      )
      .unwrap(),
      "True"
    );
  }

  // The branch cut takes its value from above.
  #[test]
  fn negative_axis_and_zero() {
    same(&[
      (
        "ExpIntegralE[1, -1. + 0. I]",
        "-1.8951178163559368 - 3.141592653589793*I",
      ),
      (
        "Gamma[0, -1. - 0. I]",
        "-1.8951178163559368 - 3.141592653589793*I",
      ),
      ("ExpIntegralE[1, 0. + 0. I]", "ComplexInfinity"),
      ("Gamma[0, 0. + 0. I]", "Infinity"),
      ("Gamma[1/2, 0. + 0. I]", "1.772453850905516"),
    ]);
  }

  #[test]
  fn arbitrary_precision() {
    for (input, value) in [
      (
        "N[ExpIntegralE[1, I], 20]",
        "-0.33740392290096813466264620 - 0.62471325642771360428996838 I",
      ),
      (
        "N[Gamma[1/3, 2 + I], 25]",
        "0.021232682546110320137169096 - 0.061441448924396899178627291 I",
      ),
      (
        "ExpIntegralE[1, 1.`20 + I]",
        "0.000281624451981418325509928 - 0.179324535039358940145284149 I",
      ),
    ] {
      clear_state();
      assert_eq!(
        interpret(&format!(
          "With[{{v = {input}}}, {{Precision[v] > 17, \
           Abs[v - ({value})] < 10^-19}}]"
        ))
        .unwrap(),
        "{True, True}",
        "{input}"
      );
    }
  }

  #[test]
  fn exact_arguments() {
    same(&[
      ("Gamma[2, I]", "(1 + I)/E^I"),
      ("ExpIntegralE[1, I]", "ExpIntegralE[1, I]"),
      ("Gamma[1/2, I]", "Gamma[1/2, I]"),
    ]);
  }

  #[test]
  fn generalized_and_regularized() {
    close(&[
      (
        "Gamma[3, 0.5 I, 1.]",
        "0.17579781605514364 + 0.03858786933301748 I",
      ),
      (
        "Gamma[0.5, 0, 0.5 I]",
        "1.1390017355760451 + 0.811573640824644 I",
      ),
      (
        "GammaRegularized[0.5, 0.5 I]",
        "0.3573870851451795 - 0.45788139443519216 I",
      ),
      (
        "GammaRegularized[2, 0.5 I]",
        "1.1172953311924743 - 0.040634257659016654 I",
      ),
    ]);
    same(&[("Gamma[0, 0, 0.5 I]", "Infinity")]);
  }

  // Past the machine range the value is a big number, not `-Infinity`.
  #[test]
  fn beyond_the_machine_range() {
    assert_eq!(
      interpret(
        "{Abs[ExpIntegralE[1, -1000.]/(-1.97204513714123830280*^431) - 1] < \
         10^-12, Head[ExpIntegralE[1, -1000.]], \
         Abs[ExpIntegralE[1, -1000. + I]/(-1.06716054875235409923*^431 + \
         1.65835053270945501487*^431 I) - 1] < 10^-12}"
      )
      .unwrap(),
      "{True, Real, True}"
    );
  }
}

/// `Series` left the Bessel functions unevaluated at `Infinity`.
/// <https://github.com/ad-si/Woxi/issues/4234>
mod issue_4234_bessel_series_at_infinity {
  use super::*;

  #[test]
  fn first_kind() {
    same(&[
      (
        "Series[BesselJ[0, x], {x, Infinity, 2}]",
        "Cos[SeriesData[x, Infinity, {-1, Pi/4}, -1, 3, 1]]*SeriesData[x, Infinity, {Sqrt[2/Pi]}, 1, 5, 2] + SeriesData[x, Infinity, {-1/4*1/Sqrt[2*Pi]}, 3, 5, 2]*Sin[SeriesData[x, Infinity, {-1, Pi/4}, -1, 3, 1]]",
      ),
      (
        "Series[BesselJ[1, Pi x], {x, Infinity, 2}]",
        "Cos[SeriesData[x, Infinity, {Pi, Pi/4}, -1, 3, 1]]*SeriesData[x, Infinity, {-(Sqrt[2]/Pi)}, 1, 5, 2] + SeriesData[x, Infinity, {3/(4*Sqrt[2]*Pi^2)}, 3, 5, 2]*Sin[SeriesData[x, Infinity, {Pi, Pi/4}, -1, 3, 1]]",
      ),
      (
        "Series[BesselJ[a, x], {x, Infinity, 3}]",
        "Cos[SeriesData[x, Infinity, {-1, ((1 + 2*a)*Pi)/4}, -1, 4, 1]]*SeriesData[x, Infinity, {Sqrt[2/Pi], 0, 0, 0, -1/64*(9 - 40*a^2 + 16*a^4)/Sqrt[2*Pi]}, 1, 7, 2] + SeriesData[x, Infinity, {(-1 + 4*a^2)/(4*Sqrt[2*Pi])}, 3, 7, 2]*Sin[SeriesData[x, Infinity, {-1, ((1 + 2*a)*Pi)/4}, -1, 4, 1]]",
      ),
      (
        "Normal[Series[BesselJ[0, x], {x, Infinity, 2}]]",
        "(Sqrt[2/Pi]*Cos[Pi/4 - x])/Sqrt[x] - Sin[Pi/4 - x]/(4*Sqrt[2*Pi]*x^(3/2))",
      ),
    ]);
  }

  #[test]
  fn modified() {
    same(&[
      (
        "Series[BesselK[0, x], {x, Infinity, 2}]",
        "E^SeriesData[x, Infinity, {-1}, -1, 3, 1]*SeriesData[x, Infinity, {Sqrt[Pi/2], 0, -1/8*Sqrt[Pi/2]}, 1, 5, 2]",
      ),
      (
        "Series[BesselI[0, x], {x, Infinity, 2}]",
        "E^SeriesData[x, Infinity, {-1}, -1, 3, 1]*SeriesData[x, Infinity, {I/Sqrt[2*Pi], 0, (-1/8*I)/Sqrt[2*Pi]}, 1, 5, 2] + E^SeriesData[x, Infinity, {1}, -1, 3, 1]*SeriesData[x, Infinity, {1/Sqrt[2*Pi], 0, 1/(8*Sqrt[2*Pi])}, 1, 5, 2]",
      ),
    ]);
  }

  // Products with powers and exponentials, and sums.
  #[test]
  fn combinations() {
    same(&[
      (
        "Series[E^x BesselK[0, x], {x, Infinity, 0}]",
        "SeriesData[x, Infinity, {Sqrt[Pi/2]}, 1, 2, 2]",
      ),
      (
        "Series[BesselK[0, x]/x, {x, Infinity, 2}]",
        "E^SeriesData[x, Infinity, {-1}, -1, 3, 1]*SeriesData[x, Infinity, {Sqrt[Pi/2], 0, -1/8*Sqrt[Pi/2]}, 3, 6, 2]",
      ),
      (
        "Series[BesselK[0, x]/x^(3/2), {x, Infinity, 3}]",
        "E^SeriesData[x, Infinity, {-1}, -1, 4, 1]*SeriesData[x, Infinity, {Sqrt[Pi/2], 0, -1/8*Sqrt[Pi/2]}, 4, 8, 2]",
      ),
      (
        "Series[BesselI[1, x]/x, {x, Infinity, 2}]",
        "E^SeriesData[x, Infinity, {-1}, -1, 3, 1]*SeriesData[x, Infinity, {(-I)/Sqrt[2*Pi]}, 3, 5, 2] + E^SeriesData[x, Infinity, {1}, -1, 3, 1]*SeriesData[x, Infinity, {1/Sqrt[2*Pi]}, 3, 5, 2]",
      ),
      (
        "Series[3 BesselK[1, x], {x, Infinity, 0}]",
        "E^SeriesData[x, Infinity, {-1}, -1, 2, 1]*SeriesData[x, Infinity, {3*Sqrt[Pi/2]}, 1, 2, 2]",
      ),
    ]);
  }

  // Each expansion is close to its function, for every kind of phase.
  #[test]
  fn values() {
    assert_eq!(
      interpret(
        "And @@ Flatten[Table[With[{s = Normal[Series[f[n, c x], \
         {x, Infinity, 8}]]}, Abs[N[(s - f[n, c x]) /. x -> 30]] < \
         10^-7 Abs[N[BesselI[0, If[f === BesselI, 30 c, 0]]]]], \
         {f, {BesselJ, BesselY, BesselI, BesselK}}, \
         {n, {0, 1, 2, 3, -1/3, 1/4, 1/3, 2/3, 3/4, 7/5}}, {c, {1, 2}}]]"
      )
      .unwrap(),
      "True"
    );
  }

  // Half-integer orders are elementary; their sums of oscillations gave
  // `Interval[{0, 0}]` coefficients.
  #[test]
  fn elementary_oscillations() {
    same(&[
      (
        "Series[BesselJ[3/2, x], {x, Infinity, 3}]",
        "Cos[SeriesData[x, Infinity, {1}, -1, 4, 1]]*SeriesData[x, Infinity, {-Sqrt[2/Pi]}, 1, 7, 2] + SeriesData[x, Infinity, {Sqrt[2/Pi]}, 3, 7, 2]*Sin[SeriesData[x, Infinity, {1}, -1, 4, 1]]",
      ),
      (
        "Series[Sin[x] + Cos[x], {x, Infinity, 2}]",
        "Cos[SeriesData[x, Infinity, {1}, -1, 3, 1]] + Sin[SeriesData[x, Infinity, {1}, -1, 3, 1]]",
      ),
      (
        "Series[Sin[x]/x - Cos[x], {x, Infinity, 1}]",
        "-Cos[SeriesData[x, Infinity, {1}, -1, 2, 1]] + SeriesData[x, Infinity, {1}, 1, 2, 1]*Sin[SeriesData[x, Infinity, {1}, -1, 2, 1]]",
      ),
      (
        "Series[Sin[x] + 1/x + 1/x^2, {x, Infinity, 2}]",
        "SeriesData[x, Infinity, {1, 1}, 1, 3, 1] + Sin[SeriesData[x, Infinity, {1}, -1, 3, 1]]",
      ),
      (
        "Series[2 Cos[x], {x, Infinity, 2}]",
        "2*Cos[SeriesData[x, Infinity, {1}, -1, 3, 1]]",
      ),
    ]);
  }

  // The leading term next to an essential factor is always given.
  #[test]
  fn leading_term_past_the_order() {
    same(&[
      (
        "Series[Cos[x]/x^2, {x, Infinity, 0}]",
        "Cos[SeriesData[x, Infinity, {1}, -1, 2, 1]]*SeriesData[x, Infinity, {1}, 2, 3, 1]",
      ),
      (
        "Series[E^x/x^3, {x, Infinity, 1}]",
        "E^SeriesData[x, Infinity, {1}, -1, 2, 1]*SeriesData[x, Infinity, {1}, 3, 4, 1]",
      ),
      (
        "Series[x^2 E^(1/x), {x, 0, 0}]",
        "E^SeriesData[x, 0, {1}, -1, 2, 1]*SeriesData[x, 0, {1}, 2, 3, 1]",
      ),
    ]);
  }
}

/// `NDSolve` ignored `PrecisionGoal`, `AccuracyGoal` and `WorkingPrecision`.
/// <https://github.com/ad-si/Woxi/issues/4223>
mod issue_4223_ndsolve_accuracy_options {
  use super::*;

  fn is_true(code: &str) {
    clear_state();
    assert_eq!(interpret(code).unwrap(), "True", "{code}");
  }

  #[test]
  fn tighter_goals_reduce_the_error() {
    // The decimal logarithm of the largest error.
    let error = |options: &str| {
      clear_state();
      interpret(&format!(
        "s = NDSolveValue[{{x''[t] + 438.6490844928604 x[t] == 0, x[0] == 0, \
         x'[0] == 1}}, x, {{t, 0, 10}}{options}]; w = Sqrt[438.6490844928604]; \
         Log10[Max[Table[Abs[s[t] - Sin[w t]/w], {{t, 0.05, 10, 0.37}}]]]"
      ))
      .unwrap()
      .parse::<f64>()
      .unwrap()
    };
    let default = error("");
    let tight = error(", PrecisionGoal -> 12, AccuracyGoal -> 14");
    assert!(tight < -9.0, "{tight}");
    assert!(tight < default - 2.0, "{tight} {default}");
    assert!(error(", WorkingPrecision -> 30") < -12.0);
  }

  #[test]
  fn working_precision_gives_that_many_digits() {
    is_true(
      "s = NDSolveValue[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 10}, \
       WorkingPrecision -> 30]; \
       And @@ Table[Abs[s[t] Exp[t] - 1] < 10^-28, {t, 0, 10, 1/3}]",
    );
    is_true(
      "s = NDSolveValue[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 10}, \
       WorkingPrecision -> 30]; \
       {Precision[s[2]] > 25, MachineNumberQ[s[2.]], \
       Abs[s'[2] + Exp[-2]] < 10^-27} == {True, True, True}",
    );
    same(&[(
      "NDSolveValue[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 10}, \
       WorkingPrecision -> 30][\"Domain\"]",
      "{{0, 10.`30.}}",
    )]);
  }

  // Every elementary function of the right-hand side, against a solution
  // known in closed form.
  #[test]
  fn right_hand_sides() {
    for (rhs, exact) in [
      ("Exp[t] - y[t] + E^-t", "Sinh[t] + t E^-t"),
      ("Cos[t] + y[t] - Sin[t]", "Sin[t]"),
      ("y[t] Cos[t]", "Exp[Sin[t]] - 1"),
      ("2 t/(1 + t^2) + Log[1 + t^2] - y[t]", "Log[1 + t^2]"),
      ("ArcTan[t] - y[t] + 1/(1 + t^2)", "ArcTan[t]"),
      ("ArcSinh[t] - y[t] + 1/Sqrt[1 + t^2]", "ArcSinh[t]"),
      ("Tan[t/3] - y[t] + Sec[t/3]^2/3", "Tan[t/3]"),
      ("Tanh[t] - y[t] + Sech[t]^2", "Tanh[t]"),
      (
        "(1 + t)^(1/3) - y[t] + (1 + t)^(-2/3)/3",
        "(1 + t)^(1/3) - 1",
      ),
    ] {
      // The initial value makes up for the constant each one leaves out.
      let shift = match rhs {
        "y[t] Cos[t]" => "1",
        r if r.starts_with("(1 + t)") => "1",
        _ => "0",
      };
      is_true(&format!(
        "s = NDSolveValue[{{y'[t] == {rhs}, y[0] == {shift}}}, y, {{t, 0, 2}}, \
         WorkingPrecision -> 24]; \
         Abs[s[7/5] - {shift} - ({exact} /. t -> 7/5)] < 10^-21"
      ));
    }
  }

  // Integration in both directions, a second-order equation, and a coupled
  // nonlinear system (wolframscript: -9.378570009514…).
  #[test]
  fn systems() {
    is_true(
      "s = NDSolveValue[{y''[t] == -y[t], y[1] == 0, y'[1] == 1}, y, \
       {t, -1, 3}, WorkingPrecision -> 25]; \
       And @@ Table[Abs[s[t] - Sin[t - 1]] < 10^-23, {t, -1, 3, 1/2}]",
    );
    is_true(
      "f[p_] := (x /. First[NDSolve[{x'[t] == 10 (y[t] - x[t]), \
       y'[t] == x[t] (28 - z[t]) - y[t], z'[t] == x[t] y[t] - 8/3 z[t], \
       x[0] == 1, y[0] == 1, z[0] == 1}, {x, y, z}, {t, 0, 1}, \
       WorkingPrecision -> p]])[1]; \
       Abs[f[20] - f[40]] < 10^-16 && Abs[f[20] + 9.3785700095] < 10^-8",
    );
  }

  // A right-hand side that is not analytic still gets the tight goals.
  #[test]
  fn other_right_hand_sides_use_tight_machine_steps() {
    is_true(
      "s = NDSolveValue[{y'[t] == Abs[y[t] - 1/2], y[0] == 0}, y, {t, 0, 1}, \
       WorkingPrecision -> 20]; Abs[s[1] - (1 - Exp[-1])/2] < 10^-9",
    );
  }

  #[test]
  fn imprecise_equations_are_reported() {
    clear_state();
    let result = interpret_with_stdout(
      "NDSolve[{y'[t] == -1.5 y[t], y[0] == 1}, y, {t, 0, 1}, \
       WorkingPrecision -> 30];",
    )
    .unwrap();
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "NDSolve::precw: The precision of the differential equation \
         ({{Derivative[1][y][t] == -1.5*y[t], y[0] == 1}, {}, {}, {}, {}}) \
         is less than WorkingPrecision (30.)."
      )),
      "{:?}",
      result.warnings
    );
  }

  #[test]
  fn invalid_options_leave_the_call() {
    for (option, message) in [
      (
        "WorkingPrecision -> foo",
        "NDSolve::wprec: The value of the option WorkingPrecision -> foo is not a positive machine-sized real or integer.",
      ),
      (
        "PrecisionGoal -> foo",
        "NDSolve::precg: The value of the option PrecisionGoal -> foo is not Automatic, Infinity or a positive machine-sized integer or real.",
      ),
      (
        "AccuracyGoal -> foo",
        "NDSolve::accg: The value of the option AccuracyGoal -> foo is not Automatic, Infinity or a machine-sized real or integer.",
      ),
      (
        "AccuracyGoal -> Infinity, PrecisionGoal -> Infinity",
        "NDSolve::agpginf: Both Accuracy and Precision goals are sufficiently large to allow effectively zero tolerance. The numerical algorithm cannot solve the problem exactly.",
      ),
    ] {
      clear_state();
      let result = interpret_with_stdout(&format!(
        "NDSolve[{{y'[t] == -y[t], y[0] == 1}}, y, {{t, 0, 1}}, {option}]"
      ))
      .unwrap();
      assert!(result.result.starts_with("NDSolve["), "{}", result.result);
      assert!(
        result.warnings.iter().any(|w| w.contains(message)),
        "{option}: {:?}",
        result.warnings
      );
    }
  }
}

/// Checks that each input is a number within a relative `10^-12` of the
/// value next to it.
fn relatively_close(cases: &[(&str, &str)]) {
  for (input, value) in cases {
    clear_state();
    assert_eq!(
      interpret(&format!(
        "With[{{v = {input}, w = {value}}}, \
         NumericQ[v] && Abs[v - w] <= 10^-12 Abs[w]]"
      ))
      .unwrap(),
      "True",
      "{input}: {:?}",
      interpret(input)
    );
  }
}

/// `Hypergeometric2F1` summed cancelling terms in double precision, and was
/// continued past |z| = 0.75 with an error that grew with the parameters.
/// The values are mpmath's, which agree with wolframscript's to its
/// precision.
mod issue_4287_hypergeometric_2f1_large_parameters {
  use super::*;

  #[test]
  fn values_past_the_series_radius() {
    relatively_close(&[
      (
        "Hypergeometric2F1[-40.3, 41.3, 1, 0.75]",
        "-0.132606186723947",
      ),
      (
        "Hypergeometric2F1[-40.3, 41.3, 1, 0.76]",
        "-0.0947907451021234",
      ),
      (
        "Hypergeometric2F1[-40.3, 41.3, 1, 0.85]",
        "0.113565575639736",
      ),
      (
        "Hypergeometric2F1[-20.3, 21.3, 1, 0.85]",
        "-0.129068344624508",
      ),
      (
        "Hypergeometric2F1[-40.5, 20., 3., 0.8]",
        "-3.91362374485621*^-12",
      ),
      (
        "Hypergeometric2F1[-40.3, 41.3, 1, 0.8 + 0.1 I]",
        "1137.81597808221 - 831.613653522506 I",
      ),
      (
        "Hypergeometric2F1[50.3, -60.2, 2.1, 0.95]",
        "1.0575316179035995*^-11",
      ),
      (
        "Hypergeometric2F1[40.3, 41.3, 1, -3.]",
        "-1.28997969812139*^-26",
      ),
      (
        "Hypergeometric2F1[0.5, 0.5, 1, 1. - 1.*^-10]",
        "8.21189836325719",
      ),
      ("LegendreP[40.3, -0.7]", "0.113565575639736"),
    ]);
  }

  #[test]
  fn terminating_series_that_cancel() {
    relatively_close(&[(
      "Hypergeometric2F1[-33., -28.26, -60.26, 0.45 + 0.94 I]",
      "-0.34753773058582 + 0.32826715644572 I",
    )]);
  }

  // Real arguments past 1 lie on the branch cut and count as below it;
  // the imaginary part used to be dropped.
  #[test]
  fn values_on_the_branch_cut() {
    relatively_close(&[(
      "Hypergeometric2F1[0.5, 1.5, 2, 1.2]",
      "1.3774148866928352 - 1.7471100915154607 I",
    )]);
    relatively_close(&[(
      "Hypergeometric2F1[1.3, 2.3, 1.5, 1.0001]",
      "211589640.77620949 - 68749641.7564766 I",
    )]);
    relatively_close(&[(
      "Hypergeometric2F1[2.5, 1.5, 3, 10.^6]",
      "-4.000002500002187*^-15 + 1.6976717248827758*^-9 I",
    )]);
  }

  // The point where none of the arguments 1 - z, 1/z, … is small.
  #[test]
  fn values_near_the_sixth_root_of_unity() {
    relatively_close(&[(
      "Hypergeometric2F1[1.5, 2.5, 3.5, 0.5 + 0.8660254 I]",
      "0.4669511496711571 + 0.9721893439143213 I",
    )]);
  }

  #[test]
  fn arbitrary_precision() {
    same(&[
      (
        "N[Hypergeometric2F1[-403/10, 413/10, 1, 17/20], 20] == \
         0.11356557563973509800626862821736`20",
        "True",
      ),
      (
        "Hypergeometric2F1[-403/10, 413/10, 1, N[17/20, 30]] == \
         0.113565575639735098006268628217362367629785`30",
        "True",
      ),
      (
        "N[Hypergeometric2F1[1/3, 1/2, 3/2, 5], 20] == \
         0.86471884080892909688331843`20 - 0.49575374277203013535047318`20 I",
        "True",
      ),
      (
        "Precision[N[Hypergeometric2F1[1/3, 1/2, 3/2, -5], 20]]",
        "20.",
      ),
      (
        "Precision[Hypergeometric2F1[1/3, 1/3, 1, N[9/10, 25]]]",
        "25.",
      ),
    ]);
  }

  #[test]
  fn a_value_past_the_machine_range_is_a_big_number() {
    clear_state();
    assert_eq!(
      interpret(
        "Precision[Hypergeometric2F1[-400.3, 401.3, 1, -30.]] < 16 && \
         Hypergeometric2F1[-400.3, 401.3, 1, -30.] > 10^400"
      )
      .unwrap(),
      "True"
    );
  }
}

/// `Gamma[1 - m]` and the hypergeometric function are infinite at positive
/// integer orders, but their ratio is not.
mod issue_4297_legendre_p_integer_order {
  use super::*;

  #[test]
  fn machine_values() {
    relatively_close(&[
      ("LegendreP[1.2, 1, 0.5]", "-1.0356979596109512"),
      ("LegendreP[1.2, 1., 0.5]", "-1.0356979596109512"),
      ("LegendreP[1.2, 2, 0.5]", "0.22096417227051496"),
      ("LegendreP[1.2, 3, 0.5]", "0.15255179678442987"),
      ("LegendreP[1.2, -2, 0.5]", "0.13077898453510595"),
      ("LegendreP[0.5, 1, 0.5]", "-0.39003333511016997"),
      ("LegendreP[1/2, 1, 0.5]", "-0.39003333511016997"),
      ("LegendreP[2.5, 1, 0.5]", "-0.9873781785317005"),
      ("LegendreP[3.7, 1, 0.5]", "0.881389512582085"),
      ("LegendreP[20.3, 3, 0.9]", "927.0090244438511"),
      ("LegendreP[1.2, 2, -0.99]", "37.72813065691447"),
      ("LegendreP[1.2, 2, 0]", "0.490060852433172"),
      ("LegendreP[1.2, 1, 2.]", "-2.57769267885714 I"),
      (
        "LegendreP[1.2, 1, -2.]",
        "1.5151297415745049 - 2.146262558487484 I",
      ),
      (
        "LegendreP[1.2, 1, 0.5 + I]",
        "-1.8551331499514676 + 0.12863594801316558 I",
      ),
      (
        "LegendreP[1.2 + I, 1, 0.5]",
        "-1.463193156060998 - 1.0540968196557963 I",
      ),
    ]);
  }

  #[test]
  fn arbitrary_precision() {
    same(&[
      (
        "N[LegendreP[6/5, 1, 1/2], 20] == -1.0356979596109512310538271`20",
        "True",
      ),
      (
        "N[LegendreP[6/5, -2], 20] == \
         -1.922988103313586954702741547`20 - \
         1.416677915328901230249014244`20 I",
        "True",
      ),
      ("LegendreP[6/5, 1, 1/2]", "LegendreP[6/5, 1, 1/2]"),
    ]);
  }

  #[test]
  fn endpoints() {
    same(&[
      ("LegendreP[1.2, 1, 1.]", "0."),
      ("LegendreP[1.2, -1, 1.]", "0."),
      ("LegendreP[1.2, 0.5, 1.]", "ComplexInfinity"),
      ("LegendreP[1/2, 1, 1]", "0"),
      ("LegendreP[1/2, 1]", "1"),
      ("LegendreP[1/2, 1, -1]", "ComplexInfinity"),
      ("LegendreP[1.2, 1, -1.]", "ComplexInfinity"),
      ("LegendreP[1.2, -1.]", "Infinity"),
      ("LegendreP[1/2, -1]", "-Infinity"),
      ("LegendreP[2., 3, 0.5]", "0"),
      ("LegendreP[n, 0, x]", "LegendreP[n, x]"),
    ]);
  }
}

/// The connection formula for `LegendreQ[n, m, x]` divides by
/// `Sin[m Pi]`: integer orders gave `Indeterminate`, or rounding noise.
mod issue_4286_legendre_q_integer_order {
  use super::*;

  #[test]
  fn machine_values() {
    relatively_close(&[
      ("LegendreQ[2, 0, 0.3]", "-0.5629746555341358"),
      ("LegendreQ[2, 1, 0.3]", "1.5477961718781539"),
      ("LegendreQ[2., 1., 0.3]", "1.5477961718781539"),
      ("LegendreQ[2, 1, -0.3]", "1.5477961718781539"),
      ("LegendreQ[3, 1, 0.3]", "2.0754696315180867"),
      ("LegendreQ[4, 4, 0.3]", "112.42862700919213"),
      ("LegendreQ[1, 3, 0.3]", "-2.76470726168418"),
      ("LegendreQ[2, -1, 0.3]", "-0.257966028646359"),
      ("LegendreQ[2.1, 1, 0.3]", "1.7361946368078964"),
      ("LegendreQ[2.1, -1, 0.3]", "-0.26669656479383985"),
      ("LegendreQ[2.1, 1, 0.]", "2.0131891440035035"),
      ("LegendreQ[0.5, 1, 0.3]", "-1.136206250601332"),
      ("LegendreQ[-1, 1, 0.3]", "-0.3144854510165755"),
      ("LegendreQ[2, 1/2, 0.3]", "0.030366420660595306"),
      ("LegendreQ[30, 2, 0.3]", "32.50532704764018"),
      (
        "LegendreQ[2, 1, 2.]",
        "-16.32419427810796 + 0.06494578651818138 I",
      ),
      (
        "LegendreQ[2.1, 1, 1.5]",
        "-9.000843385446563 + 0.18410826339507227 I",
      ),
      (
        "LegendreQ[2, 1, 0.3 + 0.2 I]",
        "1.7534262232007922 - 0.6027525721452428 I",
      ),
    ]);
  }

  #[test]
  fn function_types() {
    relatively_close(&[
      ("LegendreQ[2, 1, 2, 0.3]", "1.5477961718781534"),
      ("LegendreQ[2, 1, 3, 2.]", "-0.06494578651818184"),
      ("LegendreQ[2, 0, 3, 2.]", "0.02118379383730165"),
      (
        "LegendreQ[1.2, 0.5, 3, 0.5]",
        "0.733505521319564 - 1.1294994530445475 I",
      ),
      ("LegendreP[1.2, 1, 3, 0.5]", "1.0356979596109512 I"),
      ("LegendreP[1.2, 1, 3, 2.]", "2.57769267885714"),
      ("LegendreP[1.2, 1, 2, 0.5]", "-1.0356979596109512"),
    ]);
  }

  #[test]
  fn closed_forms() {
    same(&[
      (
        "LegendreQ[2, 0, x]",
        "(-3*x)/2 + ((-1 + 3*x^2)*(-1/2*Log[1 - x] + Log[1 + x]/2))/2",
      ),
      ("LegendreQ[n, 0, x]", "LegendreQ[n, x]"),
      (
        "LegendreQ[2, 1, x]",
        "(Sqrt[1 - x^2]*(-2 + 3*x^2))/(-1 + x^2) - \
         3*x*Sqrt[1 - x^2]*(-1/2*Log[1 - x] + Log[1 + x]/2)",
      ),
      (
        "LegendreQ[2, 2, x]",
        "((1 - x^2)*(5*x - 3*x^3))/(-1 + x^2)^2 + \
         3*(1 - x^2)*(-1/2*Log[1 - x] + Log[1 + x]/2)",
      ),
      (
        "LegendreQ[5, 3, x]",
        "((1 - x^2)^(3/2)*(-663*x + 2359*x^3 - 2625*x^5 + 945*x^7))/\
         (2*(-1 + x^2)^3) - (105*(1 - x^2)^(3/2)*(-1 + 9*x^2)*\
         (-1/2*Log[1 - x] + Log[1 + x]/2))/2",
      ),
      (
        "LegendreQ[1, 1, x]",
        "(x*Sqrt[1 - x^2])/(-1 + x^2) + \
         Sqrt[1 - x^2]*(Log[1 - x]/2 - Log[1 + x]/2)",
      ),
      ("LegendreQ[0, 1, x]", "-(1/Sqrt[1 - x^2])"),
      ("LegendreQ[2, 3, x]", "(-8*Sqrt[1 - x^2])/(-1 + x^2)^2"),
      ("LegendreQ[1, 4, x]", "(8*(1 + 5*x^2))/(-1 + x^2)^2"),
      (
        "LegendreQ[2, 5, x]",
        "(48*(Sqrt[1 - x^2] + 7*x^2*Sqrt[1 - x^2]))/(-1 + x^2)^3",
      ),
      (
        "LegendreQ[2, -2, x]",
        "(((1 - x^2)*(5*x - 3*x^3))/(-1 + x^2)^2 + \
         3*(1 - x^2)*(-1/2*Log[1 - x] + Log[1 + x]/2))/24",
      ),
      (
        "LegendreQ[2, 1, 3/10]",
        "173/(10*Sqrt[91]) - \
         (9*Sqrt[91]*(Log[13/10]/2 + Log[10/7]/2))/100",
      ),
      ("LegendreQ[2, 1, 0]", "2"),
      ("LegendreQ[3, 2, 0]", "-8"),
    ]);
  }

  #[test]
  fn poles() {
    same(&[
      ("LegendreQ[2, -3, 0.3]", "ComplexInfinity"),
      ("LegendreQ[2, -3, x]", "ComplexInfinity"),
      ("LegendreQ[-2, 1, x]", "ComplexInfinity"),
      ("LegendreQ[2, 1, 1]", "ComplexInfinity"),
    ]);
  }

  #[test]
  fn arbitrary_precision() {
    same(&[
      (
        "N[LegendreQ[2, 1, 3/10], 20] == 1.5477961718781537162000530727`20",
        "True",
      ),
      (
        "N[LegendreQ[21/10, 1, 3/10], 20] == \
         1.736194636807897551759524075`20",
        "True",
      ),
    ]);
  }
}

/// `LegendreP[nu, x]` and `LegendreQ[nu, x]` with a complex degree stayed
/// unevaluated.
mod issue_4296_legendre_complex_degree {
  use super::*;

  #[test]
  fn machine_values() {
    relatively_close(&[
      (
        "LegendreP[1.2 + 0.5 I, 0.5]",
        "0.3727220340812694 - 0.340708758576958 I",
      ),
      (
        "LegendreQ[1.2 + 0.5 I, 0.5]",
        "-0.9646657115353192 - 0.1906404222316309 I",
      ),
      (
        "LegendreP[I, 0.5]",
        "1.286409441753706 - 0.3289702885474684 I",
      ),
      (
        "LegendreQ[-1.7 + 0.5 I, 0.5]",
        "0.458285965691098 - 1.6388991107609492 I",
      ),
      (
        "LegendreP[1.2 + 0.5 I, 2.]",
        "2.072401930509514 + 1.090357854279365 I",
      ),
      (
        "LegendreQ[1.2 + 0.5 I, 2.]",
        "1.7630270946462914 - 3.3051771836994392 I",
      ),
      (
        "LegendreP[1.2 + 0.5 I, -2.]",
        "-0.10898660820765947 - 0.42379433553773843 I",
      ),
      (
        "LegendreP[1.2 + 0.5 I, 0.5 + 0.3 I]",
        "0.23221120446481514 + 0.013657475290170439 I",
      ),
      (
        "LegendreQ[1.2 + 0.5 I, 0.5 + 0.3 I]",
        "-0.8784544082363451 + 0.06322564514373163 I",
      ),
      ("LegendreP[-1/2 + 30. I, -0.9]", "1.2416810520564612*^34"),
      (
        "LegendreQ[1.2 + 0.5 I, 1, 0.5]",
        "-1.0381897804369455 + 0.7258150114165492 I",
      ),
      ("LegendreQ[40.3, 0.7]", "-0.05697760710209198"),
      (
        "LegendreQ[-1.7, 2.]",
        "3.6910844892250103 - 2.4298379196405677 I",
      ),
    ]);
  }

  #[test]
  fn zero_imaginary_parts_stay() {
    same(&[
      ("Head[LegendreP[1.2 + 0. I, 0.5]]", "Complex"),
      ("Head[LegendreP[1.2, 0.5 + 0. I]]", "Complex"),
      ("Head[LegendreP[1.2, 0.5]]", "Real"),
    ]);
  }

  #[test]
  fn endpoints_and_exact_arguments() {
    same(&[
      ("LegendreP[1.2 + 0.5 I, 1]", "1."),
      ("LegendreQ[1.2 + I, 1.]", "ComplexInfinity"),
      ("LegendreQ[1.2 + I, -1.]", "ComplexInfinity"),
      ("LegendreP[I, 1/2]", "LegendreP[I, 1/2]"),
    ]);
  }

  #[test]
  fn arbitrary_precision() {
    same(&[
      (
        "N[LegendreP[6/5 + I/2, 1/2], 20] == \
         0.372722034081269464477137494`20 - \
         0.340708758576957976360722955`20 I",
        "True",
      ),
      (
        "N[LegendreQ[6/5 + I/2, 1/2], 20] == \
         -0.96466571153532292397852551752614`20 - \
         0.19064042223162072997997846092449`20 I",
        "True",
      ),
      (
        "N[LegendreQ[6/5, 3/10], 20] == \
        -0.94073827514964983230458059628`20",
        "True",
      ),
    ]);
  }
}

/// The Bessel and Hankel functions stayed unevaluated for a complex order.
mod issue_4295_bessel_complex_order {
  use super::*;

  #[test]
  fn machine_values() {
    relatively_close(&[
      (
        "BesselJ[1.2 + 0.5 I, 3.]",
        "0.48914859916915493 + 0.15172339461405937 I",
      ),
      (
        "BesselY[1.2 + 0.5 I, 3.]",
        "0.26447259193429595 - 0.2542840254634473 I",
      ),
      (
        "BesselI[1.2 + 0.5 I, 3.]",
        "3.6738582203310766 - 0.8871435269645549 I",
      ),
      (
        "BesselK[1.2 + 0.5 I, 3.]",
        "0.04069812822244023 + 0.007098470457178584 I",
      ),
      (
        "HankelH1[1.2 + 0.5 I, 3.]",
        "0.7434326246326022 + 0.4161959865483553 I",
      ),
      (
        "HankelH2[1.2 + 0.5 I, 3.]",
        "0.23486457370570762 - 0.11274919732023658 I",
      ),
      (
        "SphericalBesselJ[1.2 + 0.5 I, 3.]",
        "0.40010723231267126 + 0.00606931351194685 I",
      ),
      (
        "SphericalBesselY[1.2 + 0.5 I, 3.]",
        "-0.019863323428833863 - 0.18859621896613646 I",
      ),
      (
        "SphericalHankelH1[1.2 + 0.5 I, 3.]",
        "0.5887034512788077 - 0.013794009916887014 I",
      ),
      (
        "SphericalHankelH2[1.2 + 0.5 I, 3.]",
        "0.2115110133465348 + 0.025932636940780712 I",
      ),
      (
        "BesselJ[2 I, 3.]",
        "0.09214780613890028 + 4.858508321180977 I",
      ),
      ("BesselK[2 I, 3.]", "0.019156728326977335"),
      (
        "N[BesselJ[I, 2]]",
        "0.7981730610568447 + 0.9826959887913151 I",
      ),
    ]);
  }

  #[test]
  fn complex_and_negative_arguments() {
    relatively_close(&[
      (
        "BesselY[1.2 + 0.5 I, 3. + 0.5 I]",
        "0.22645423131911935 - 0.06299800326728616 I",
      ),
      (
        "BesselK[1.2 + 0.5 I, -3. + 0.5 I]",
        "-8.101277137637334 - 9.600189144715827 I",
      ),
      (
        "BesselJ[1.2 + 0.5 I, -3.]",
        "-0.06372522547006199 - 0.08528491144798855 I",
      ),
      (
        "BesselK[1.2 + 0.5 I, -3.]",
        "-2.9655019727118326 - 11.45431644087252 I",
      ),
      (
        "BesselY[1.2 + 0.5 I, -3.]",
        "-1.0175937525797432 - 0.6589598237122201 I",
      ),
      (
        "HankelH1[1.2 + 0.5 I, 3. + 0.5 I]",
        "0.4796596942529301 + 0.22887018089503594 I",
      ),
    ]);
  }

  // Large arguments use Hankel's expansions, and large orders lose most of
  // the series to cancellation.
  #[test]
  fn large_arguments_and_orders() {
    relatively_close(&[
      (
        "BesselK[1.2 + 0.5 I, 100.]",
        "4.6841964085388476*^-45 + 2.7965941961609687*^-47 I",
      ),
      (
        "BesselI[1.2 + 0.5 I, 100.]",
        "1.0673303424992118*^42 - 6.436301657591516*^39 I",
      ),
      (
        "BesselJ[1.2 + 0.5 I, 5000.]",
        "-0.008764214799264888 + 0.007938200042057197 I",
      ),
      (
        "BesselJ[1.2 + 0.5 I, -5000. + 3 I]",
        "0.049110114180393336 - 0.01600594926162384 I",
      ),
      (
        "BesselJ[1.2, 5000. + 3 I]",
        "-0.06664721680736291 - 0.091541718829244 I",
      ),
      (
        "BesselY[30. + 20. I, 3.]",
        "9.66145484540787*^21 + 2.5614463099757083*^22 I",
      ),
      ("BesselK[100. I, 3.]", "4.9821125279824415*^-70"),
      (
        "BesselI[1.2 + 0.5 I, 1000.]",
        "2.4842063652981131*^432 - 1.4912697723841316*^429 I",
      ),
      ("BesselY[2, 3000. I]", "-5.5657496660267134*^1300 I"),
      // The two halves cancel completely at the first precision tried.
      (
        "HankelH2[3.33 + 0. I, -9.16 - 52.95 I]",
        "-1.1364324153666456*^-24 - 4.227088182290028*^-25 I",
      ),
      (
        "HankelH2[2.7, -39.16 - 152.95 I]",
        "1.0605545715334708*^-68 + 2.1936794708721706*^-68 I",
      ),
    ]);
  }

  #[test]
  fn orders_with_a_zero_imaginary_part() {
    same(&[
      ("BesselJ[2. + 0. I, 3.] == BesselJ[2, 3.]", "True"),
      ("Head[BesselJ[2. + 0. I, 3.]]", "Real"),
      ("Head[BesselJ[2.5 + 0. I, 3.]]", "Complex"),
      ("Head[BesselK[2.5 + 0. I, 3.]]", "Real"),
      ("Head[BesselK[2. I, 3.]]", "Complex"),
    ]);
  }

  #[test]
  fn values_at_the_origin() {
    same(&[
      ("BesselJ[1.2 + 0.5 I, 0.]", "0."),
      ("BesselJ[I, 0]", "Indeterminate"),
      ("BesselK[I, 0.]", "Indeterminate"),
      ("BesselI[-1.2 + 0.5 I, 0.]", "ComplexInfinity"),
      ("BesselK[1.2 + 0.5 I, 0.]", "ComplexInfinity"),
      ("HankelH1[1.2 + 0.5 I, 0.]", "ComplexInfinity"),
      ("SphericalBesselJ[1.2 + 0.5 I, 0.]", "0. + 0.*I"),
      ("SphericalBesselY[1.2 + 0.5 I, 0.]", "ComplexInfinity"),
    ]);
  }

  #[test]
  fn exact_arguments_stay() {
    same(&[
      ("BesselJ[I, 2]", "BesselJ[I, 2]"),
      ("BesselK[2 I, 1]", "BesselK[2*I, 1]"),
      ("BesselJ[1.2 + 0.5 I, x]", "BesselJ[1.2 + 0.5*I, x]"),
    ]);
  }

  #[test]
  fn arbitrary_precision() {
    same(&[
      (
        "N[BesselJ[6/5 + I/2, 3], 20] == \
         0.489148599169153091192000910`20 + \
         0.151723394614058809913070297`20 I",
        "True",
      ),
      (
        "N[BesselY[6/5, 3 + I], 20] == \
         0.400598529198308111426724338`20 + \
         0.374907465814578047828478477`20 I",
        "True",
      ),
      (
        "N[BesselK[2, 3 + I], 20] == \
         0.015275965061514695559409063`20 - \
         0.055471749527056494443233131`20 I",
        "True",
      ),
      (
        "N[HankelH1[6/5 + I/2, 3], 20] == \
         0.743432624632597313276740423`20 + \
         0.416195986548354324624881814`20 I",
        "True",
      ),
      (
        "N[SphericalBesselY[6/5 + I/2, 3], 20] == \
         -0.019863323428833754434638713`20 - \
         0.188596218966134737191612642`20 I",
        "True",
      ),
    ]);
  }
}

/// Only `Cos[k Sin[x]]` over exactly `{0, Pi}` was recognized, and without
/// the condition on `k`.
mod issue_4289_bessel_angle_integrals {
  use super::*;

  #[test]
  fn cosine_of_a_wave() {
    same(&[
      (
        "Integrate[Cos[k Cos[p]],{p,0,Pi},Assumptions->k<0]",
        "Pi*BesselJ[0, k]",
      ),
      (
        "Integrate[Cos[k Cos[p]],{p,0,Pi},Assumptions->Element[k,Reals]]",
        "Pi*BesselJ[0, Abs[k]]",
      ),
      (
        "Integrate[Cos[k Sin[p]],{p,0,Pi},Assumptions->k>0]",
        "Pi*BesselJ[0, k]",
      ),
      (
        "Integrate[Cos[k Cos[p]],{p,0,Pi},GenerateConditions->False]",
        "Pi*BesselJ[0, k]",
      ),
      ("Integrate[Cos[-2 Cos[p]],{p,0,Pi}]", "Pi*BesselJ[0, 2]"),
      ("Integrate[Cos[Cos[p]],{p,0,Pi}]", "Pi*BesselJ[0, 1]"),
      ("Integrate[Cos[Sin[p]/3],{p,0,Pi}]", "Pi*BesselJ[0, 1/3]"),
      (
        "Integrate[Cos[2 I Cos[p]],{p,0,Pi}]",
        "Integrate[Cosh[2*Cos[p]], {p, 0, Pi}]",
      ),
      (
        "Integrate[Cos[(1+I) Cos[p]],{p,0,Pi}]",
        "Pi*BesselJ[0, 1 + I]",
      ),
      (
        "Integrate[Cos[a b Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, a*b], Element[a*b, Reals]]",
      ),
      (
        "Integrate[Cos[k^2 Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, k^2], Element[k^2, Reals]]",
      ),
      (
        "Integrate[Cos[2 k Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, 2*Abs[k]], Element[k, Reals]]",
      ),
      (
        "Integrate[Cos[-k Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      (
        "Integrate[Cos[k Cos[p]/2],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, Abs[k]/2], Element[k, Reals]]",
      ),
      (
        "Integrate[Cos[(a+b) Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, Abs[a + b]], Im[a] + Im[b] == 0]",
      ),
      (
        "Integrate[Cos[k Cos[p]],{p,0,Pi/2}]",
        "ConditionalExpression[(Pi*BesselJ[0, Abs[k]])/2, Element[k, Reals]]",
      ),
      (
        "Integrate[Cos[k Sin[p]],{p,0,Pi/2}]",
        "ConditionalExpression[(Pi*BesselJ[0, Abs[k]])/2, Element[k, Reals]]",
      ),
      (
        "Integrate[Cos[2 Cos[p]],{p,0,3Pi/2}]",
        "(3*Pi*BesselJ[0, 2])/2",
      ),
      ("Integrate[Cos[2 Cos[p]],{p,0,4Pi}]", "4*Pi*BesselJ[0, 2]"),
      ("Integrate[Cos[2 Cos[p]],{p,Pi,0}]", "-(Pi*BesselJ[0, 2])"),
      (
        "Integrate[Cos[2 Cos[p]],{p,-Pi/2,Pi/2}]",
        "Pi*BesselJ[0, 2]",
      ),
      (
        "Integrate[Cos[k Cos[p]]/Pi,{p,0,Pi}]",
        "ConditionalExpression[BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      (
        "Integrate[Cos[k Cos[p]],{p,0,Pi},Assumptions->k>0]/Pi",
        "BesselJ[0, k]",
      ),
      (
        "Integrate[Cos[2 a b Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, 2*a*b], Element[a*b, Reals]]",
      ),
      (
        "Integrate[Cos[-a b Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, a*b], Element[a*b, Reals]]",
      ),
      (
        "Integrate[Cos[Pi k Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, Pi*Abs[k]], Element[k, Reals]]",
      ),
      (
        "Integrate[Cos[k Cos[p]/a],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, k/a], Element[k/a, Reals]]",
      ),
      (
        "Integrate[Cos[a b Cos[p]],{p,0,Pi},Assumptions->a>0&&b>0]",
        "Pi*BesselJ[0, a*b]",
      ),
      (
        "Integrate[Cos[(2 a+1) Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, Abs[1 + 2*a]], Element[a, Reals]]",
      ),
      (
        "Integrate[Cos[k Cos[p]],{p,0,Pi},Assumptions->k>2]",
        "Pi*BesselJ[0, k]",
      ),
      ("Integrate[Cos[2 Cos[2 p]],{p,0,Pi}]", "Pi*BesselJ[0, 2]"),
      (
        "Integrate[Cos[k Cos[3 p]],{p,0,2Pi}]",
        "ConditionalExpression[2*Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      ("Integrate[Cos[2 Cos[p/2]],{p,0,Pi}]", "Pi*BesselJ[0, 2]"),
      ("Integrate[Cos[2 Cos[p+1]],{p,0,2Pi}]", "2*Pi*BesselJ[0, 2]"),
      (
        "Integrate[Cos[(a+2b) Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, Abs[a + 2*b]], Im[a] == -2*Im[b]]",
      ),
      (
        "Integrate[Cos[(a-b) Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, Abs[a - b]], Im[a] == Im[b]]",
      ),
      (
        "Integrate[Cos[k^2 Cos[p]],{p,0,Pi},Assumptions->Element[k,Reals]]",
        "Pi*BesselJ[0, k^2]",
      ),
      (
        "Integrate[Cos[a b Cos[p]],{p,0,Pi},Assumptions->a>0]",
        "ConditionalExpression[Pi*BesselJ[0, a*Abs[b]], Element[b, Reals]]",
      ),
      (
        "Integrate[Cos[k Cos[p]],{p,0,Pi},Assumptions->k>0]",
        "Pi*BesselJ[0, k]",
      ),
      (
        "Integrate[Cos[k Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      ("Integrate[Cos[2 Cos[p]],{p,0,Pi}]", "Pi*BesselJ[0, 2]"),
      ("Integrate[Cos[2 Cos[p]],{p,0,2Pi}]", "2*Pi*BesselJ[0, 2]"),
      (
        "Integrate[Cos[2 Cos[p]],{p,0,Pi/2}]",
        "(Pi*BesselJ[0, 2])/2",
      ),
      (
        "Integrate[Cos[2 Cos[p]],{p,Pi/2,Pi}]",
        "(Pi*BesselJ[0, 2])/2",
      ),
      (
        "Integrate[Cos[k Sin[p]],{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      ("Integrate[Cos[2 Sin[p]],{p,0,2Pi}]", "2*Pi*BesselJ[0, 2]"),
      (
        "Integrate[Cos[2 Sin[p]],{p,0,Pi/2}]",
        "(Pi*BesselJ[0, 2])/2",
      ),
      (
        "Integrate[Cos[k Sin[q]],{q,-Pi/2,Pi/2}]",
        "ConditionalExpression[Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      (
        "Integrate[Cos[k Cos[p]],{p,0,2Pi}]",
        "ConditionalExpression[2*Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      (
        "Integrate[Cos[k Sin[p]],{p,0,2Pi}]",
        "ConditionalExpression[2*Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      (
        "Integrate[Cos[k Cos[p]],{p,-Pi,Pi}]",
        "ConditionalExpression[2*Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
    ]);
  }

  #[test]
  fn sine_of_a_wave() {
    same(&[
      ("Integrate[Sin[2 Sin[p]],{p,0,Pi}]", "Pi*StruveH[0, 2]"),
      (
        "Integrate[Sin[k Sin[p]],{p,0,Pi/2}]",
        "(Pi*StruveH[0, k])/2",
      ),
      (
        "Integrate[Sin[k Cos[p]],{p,0,Pi/2}]",
        "(Pi*StruveH[0, k])/2",
      ),
      ("Integrate[Sin[2 Sin[p]],{p,0,2Pi}]", "0"),
      ("Integrate[Sin[2 Sin[p]],{p,-Pi,Pi}]", "0"),
      ("Integrate[Sin[2 Sin[p]],{p,Pi,2Pi}]", "-(Pi*StruveH[0, 2])"),
      (
        "Integrate[Sin[2 Cos[p]],{p,-Pi/2,Pi/2}]",
        "Pi*StruveH[0, 2]",
      ),
      (
        "Integrate[Sin[2 Sin[p]],{p,0,3Pi/2}]",
        "(Pi*StruveH[0, 2])/2",
      ),
      (
        "Integrate[Sin[(1+I) Sin[p]],{p,0,Pi}]",
        "Pi*StruveH[0, 1 + I]",
      ),
      ("Integrate[Sin[2 k Sin[p]],{p,0,Pi}]", "Pi*StruveH[0, 2*k]"),
      (
        "Integrate[Sin[k Sin[p]],{p,0,Pi},Assumptions->k<0]",
        "Pi*StruveH[0, k]",
      ),
      ("Integrate[Sin[k Sin[p]],{p,0,Pi}]", "Pi*StruveH[0, k]"),
      ("Integrate[Sin[k Cos[p]],{p,0,Pi}]", "0"),
      ("Integrate[Sin[k Cos[p]],{p,0,2Pi}]", "0"),
      (
        "Integrate[Sin[2 Cos[p]],{p,0,Pi/2}]",
        "(Pi*StruveH[0, 2])/2",
      ),
      (
        "Integrate[Sin[2 Sin[p]],{p,0,Pi/2}]",
        "(Pi*StruveH[0, 2])/2",
      ),
    ]);
  }

  #[test]
  fn exponential_of_a_wave() {
    same(&[
      ("Integrate[E^(2 Cos[p]),{p,0,Pi}]", "Pi*BesselI[0, 2]"),
      ("Integrate[E^Cos[p],{p,0,Pi}]", "Pi*BesselI[0, 1]"),
      ("Integrate[E^Cos[p],{p,0,2Pi}]", "2*Pi*BesselI[0, 1]"),
      ("Integrate[E^(-k Cos[p]),{p,0,Pi}]", "Pi*BesselI[0, k]"),
      ("Integrate[E^(-2 Cos[p]),{p,0,2Pi}]", "2*Pi*BesselI[0, 2]"),
      (
        "Integrate[E^(k Cos[p]),{p,0,Pi/2}]",
        "(Pi*(BesselI[0, k] + StruveL[0, k]))/2",
      ),
      (
        "Integrate[E^(2 Cos[p]),{p,0,Pi/2}]",
        "(Pi*(BesselI[0, 2] + StruveL[0, 2]))/2",
      ),
      (
        "Integrate[E^(k Sin[p]),{p,0,Pi}]",
        "Pi*(BesselI[0, k] + StruveL[0, k])",
      ),
      (
        "Integrate[E^(2 Sin[p]),{p,0,Pi}]",
        "Pi*(BesselI[0, 2] + StruveL[0, 2])",
      ),
      (
        "Integrate[E^(I k Sin[p]),{p,0,2Pi}]",
        "ConditionalExpression[2*Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      (
        "Integrate[E^(-I k Cos[p]),{p,0,2Pi}]",
        "ConditionalExpression[2*Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      ("Integrate[E^(2 I Cos[p]),{p,0,2Pi}]", "2*Pi*BesselJ[0, 2]"),
      ("Integrate[E^(I Cos[p]),{p,0,2Pi}]", "2*Pi*BesselJ[0, 1]"),
      (
        "Integrate[E^(I k Cos[p]),{p,0,2Pi},Assumptions->k>0]",
        "2*Pi*BesselJ[0, k]",
      ),
      ("Integrate[E^(k Cos[p]),{p,-Pi,Pi}]", "2*Pi*BesselI[0, k]"),
      (
        "Integrate[E^(k Sin[p]),{p,0,3Pi/2}]",
        "(Pi*(3*BesselI[0, k] + StruveL[0, k]))/2",
      ),
      (
        "Integrate[E^(2 Sin[p]),{p,0,3Pi/2}]",
        "(Pi*(3*BesselI[0, 2] + StruveL[0, 2]))/2",
      ),
      (
        "Integrate[E^(-k Cos[p]),{p,0,Pi/2}]",
        "(Pi*(BesselI[0, k] - StruveL[0, k]))/2",
      ),
      (
        "Integrate[E^(k Sin[p]),{p,Pi,2Pi}]",
        "Pi*(BesselI[0, k] - StruveL[0, k])",
      ),
      (
        "Integrate[E^(I k Cos[p]),{p,0,Pi/2}]",
        "ConditionalExpression[(Pi*(BesselJ[0, k] + I*StruveH[0, k]))/2, Element[k, Reals]]",
      ),
      (
        "Integrate[E^(2 I Cos[p]),{p,0,Pi/2}]",
        "(Pi*(BesselJ[0, 2] + I*StruveH[0, 2]))/2",
      ),
      (
        "Integrate[E^(I k Sin[p]),{p,0,Pi}]",
        "ConditionalExpression[Pi*(BesselJ[0, k] + I*StruveH[0, k]), Element[k, Reals]]",
      ),
      (
        "Integrate[E^((a+I b) Cos[p]),{p,0,Pi}]",
        "Integrate[E^((a + I*b)*Cos[p]), {p, 0, Pi}]",
      ),
      (
        "Integrate[E^(k Cos[p]),{p,0,Pi},GenerateConditions->False]",
        "Pi*BesselI[0, k]",
      ),
      (
        "Integrate[E^(I a b Cos[p]),{p,0,2Pi}]",
        "ConditionalExpression[2*Pi*BesselJ[0, a*b], Element[a*b, Reals]]",
      ),
      ("Integrate[E^(2 k Cos[p]),{p,0,Pi}]", "Pi*BesselI[0, 2*k]"),
      ("Integrate[E^(a b Cos[p]),{p,0,Pi}]", "Pi*BesselI[0, a*b]"),
      (
        "Integrate[E^((a+b) Cos[p]),{p,0,Pi}]",
        "Pi*BesselI[0, a + b]",
      ),
      (
        "Integrate[E^(I k Cos[p]),{p,0,2Pi}]",
        "ConditionalExpression[2*Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      (
        "Integrate[E^(I k Cos[p]),{p,0,Pi}]",
        "ConditionalExpression[Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      ("Integrate[E^(k Cos[p]),{p,0,Pi}]", "Pi*BesselI[0, k]"),
      ("Integrate[E^(k Cos[p]),{p,0,2Pi}]", "2*Pi*BesselI[0, k]"),
      ("Integrate[E^(k Sin[p]),{p,0,2Pi}]", "2*Pi*BesselI[0, k]"),
    ]);
  }

  #[test]
  fn products_and_nested_integrals() {
    same(&[
      (
        "Integrate[a Cos[k Cos[p]],{p,0,Pi}]",
        "ConditionalExpression[a*Pi*BesselJ[0, Abs[k]], Element[k, Reals]]",
      ),
      (
        "Integrate[Cosh[2 Cos[p]],{p,0,Pi}]",
        "Integrate[Cosh[2*Cos[p]], {p, 0, Pi}]",
      ),
      (
        "Integrate[r Cos[r Cos[p]],{r,0,1},{p,0,2Pi}]",
        "2*Pi*BesselJ[1, 1]",
      ),
      ("Integrate[3 Cos[2 Cos[p]],{p,0,Pi}]", "3*Pi*BesselJ[0, 2]"),
    ]);
  }

  // The closed forms agree with numerical integration.
  #[test]
  fn numeric_values() {
    relatively_close(&[
      (
        "Integrate[Cos[2. Cos[p]], {p, 0, Pi}]",
        "0.7033736269566009",
      ),
      ("Integrate[Sin[2. Sin[p]], {p, 0, Pi}]", "2.48455635164111"),
      (
        "N[Integrate[E^(2 Sin[p]), {p, 0, 3 Pi/2}]]",
        "NIntegrate[E^(2 Sin[p]), {p, 0, 3 Pi/2}]",
      ),
      (
        "N[Integrate[Cos[2 Cos[p]], {p, Pi/4, 5 Pi/4}]]",
        "0.7033736269566009",
      ),
    ]);
  }

  // Part of a quarter period has no closed form.
  #[test]
  fn other_ranges_stay() {
    same(&[
      (
        "Integrate[Sin[k Cos[p]], {p, Pi/4, 5 Pi/4}]",
        "Integrate[Sin[k*Cos[p]], {p, Pi/4, (5*Pi)/4}]",
      ),
      (
        "Integrate[Cos[k Cos[p]], {p, 0, Pi/4}]",
        "Integrate[Cos[k*Cos[p]], {p, 0, Pi/4}]",
      ),
    ]);
  }
}

mod mutated_test_snippets {
  use super::*;

  // Moments, hazard functions and parameter checks of distributions, and
  // polynomials with constant coefficients.
  #[test]
  fn distribution_properties() {
    for (input, expected) in [
      (
        "Skewness[ExtremeValueDistribution[a,b]]",
        "(12*Sqrt[6]*Zeta[3])/Pi^3",
      ),
      (
        "HazardFunction[ExtremeValueDistribution[a,b],x]",
        "E^((a - x)/b)/(b*(-1 + E^E^((a - x)/b)))",
      ),
      (
        "CentralMoment[ExtremeValueDistribution[a,b],2]",
        "(b^2*Pi^2)/6",
      ),
      (
        "Kurtosis[StudentTDistribution[n]]",
        "Piecewise[{{3 + 6/(-4 + n), n > 4}}, Indeterminate]",
      ),
      (
        "HazardFunction[StudentTDistribution[n],x]",
        "Piecewise[{{(2*(n/(n + x^2))^((1 + n)/2))/(Sqrt[n]*Beta[n/2, 1/2]*BetaRegularized[n/(n + x^2), n/2, 1/2]), x >= 0}}, (2*(n/(n + x^2))^((1 + n)/2))/(Sqrt[n]*Beta[n/2, 1/2]*(1 + BetaRegularized[x^2/(n + x^2), 1/2, n/2]))]",
      ),
      (
        "CentralMoment[StudentTDistribution[n],3]",
        "Piecewise[{{0, 3 < n}}, Indeterminate]",
      ),
      (
        "Skewness[BeniniDistribution[a,b,s]]",
        "(-2*s*(-6*b*E^((-3 + a)^2/(4*b))*Erfc[(-3 + a)/(2*Sqrt[b])] + 12*b*E^((-2 + a)^2/(4*b))*Erfc[(-2 + a)/(2*Sqrt[b])] - 6*b*E^((-1 + a)^2/(4*b))*Erfc[(-1 + a)/(2*Sqrt[b])] + 6*Sqrt[b]*E^((-2 + a)^2/(4*b) + (-1 + a)^2/(4*b))*Sqrt[Pi]*Erfc[(-2 + a)/(2*Sqrt[b])]*Erfc[(-1 + a)/(2*Sqrt[b])] - 6*Sqrt[b]*E^((-1 + a)^2/(2*b))*Sqrt[Pi]*Erfc[(-1 + a)/(2*Sqrt[b])]^2 - E^((3*(-1 + a)^2)/(4*b))*Pi*Erfc[(-1 + a)/(2*Sqrt[b])]^3))/(Sqrt[b]*Pi^(1/4)*(4*Sqrt[b]*E^((-2 + a)^2/(4*b))*Erfc[(-2 + a)/(2*Sqrt[b])] - 4*Sqrt[b]*E^((-1 + a)^2/(4*b))*Erfc[(-1 + a)/(2*Sqrt[b])] - E^((-1 + a)^2/(2*b))*Sqrt[Pi]*Erfc[(-1 + a)/(2*Sqrt[b])]^2)*Sqrt[(s^2*(4*Sqrt[b]*E^((-2 + a)^2/(4*b))*Erfc[(-2 + a)/(2*Sqrt[b])] - 4*Sqrt[b]*E^((-1 + a)^2/(4*b))*Erfc[(-1 + a)/(2*Sqrt[b])] - E^((-1 + a)^2/(2*b))*Sqrt[Pi]*Erfc[(-1 + a)/(2*Sqrt[b])]^2))/b])",
      ),
      (
        "HazardFunction[BeniniDistribution[a,b,s],x]",
        "Piecewise[{{(a + 2*b*Log[x/s])/x, x >= s}}, 0]",
      ),
      (
        "CentralMoment[BeniniDistribution[a,b,s],4]",
        "-1/16*(s^4*(32*b^(3/2)*E^((-1 + a)^2/(4*b))*Sqrt[Pi]*Erfc[(-1 + a)/(2*Sqrt[b])] + 48*b*E^((-1 + a)^2/(2*b))*Pi*Erfc[(-1 + a)/(2*Sqrt[b])]^2 + 24*Sqrt[b]*E^((3*(-1 + a)^2)/(4*b))*Pi^(3/2)*Erfc[(-1 + a)/(2*Sqrt[b])]^3 + 3*E^((-1 + a)^2/b)*Pi^2*Erfc[(-1 + a)/(2*Sqrt[b])]^4 - 64*b^(3/2)*HermiteH[-1, (-4 + a)/(2*Sqrt[b])] + 192*b^(3/2)*HermiteH[-1, (-3 + a)/(2*Sqrt[b])] + 96*b*E^((-1 + a)^2/(4*b))*Sqrt[Pi]*Erfc[(-1 + a)/(2*Sqrt[b])]*HermiteH[-1, (-3 + a)/(2*Sqrt[b])] - 192*b^(3/2)*HermiteH[-1, (-2 + a)/(2*Sqrt[b])] - 192*b*E^((-1 + a)^2/(4*b))*Sqrt[Pi]*Erfc[(-1 + a)/(2*Sqrt[b])]*HermiteH[-1, (-2 + a)/(2*Sqrt[b])] - 48*Sqrt[b]*E^((-1 + a)^2/(2*b))*Pi*Erfc[(-1 + a)/(2*Sqrt[b])]^2*HermiteH[-1, (-2 + a)/(2*Sqrt[b])]))/b^2",
      ),
      (
        "Kurtosis[WeibullDistribution[a,b]]",
        "(-3*Gamma[1 + a^(-1)]^4 + 6*Gamma[1 + a^(-1)]^2*Gamma[1 + 2/a] - 4*Gamma[1 + a^(-1)]*Gamma[1 + 3/a] + Gamma[1 + 4/a])/(-Gamma[1 + a^(-1)]^2 + Gamma[1 + 2/a])^2",
      ),
      (
        "HazardFunction[WeibullDistribution[a,b],x]",
        "Piecewise[{{(a*(x/b)^(-1 + a))/b, x > 0}}, 0]",
      ),
      (
        "CentralMoment[WeibullDistribution[a,b],2]",
        "-(b^2*Gamma[1 + a^(-1)]^2) + b^2*Gamma[1 + 2/a]",
      ),
      (
        "Skewness[BetaDistribution[a,b]]",
        "(2*(-a + b)*Sqrt[1 + a + b])/(Sqrt[a]*Sqrt[b]*(2 + a + b))",
      ),
      (
        "HazardFunction[BetaDistribution[a,b],x]",
        "Piecewise[{{((1 - x)^(-1 + b)*x^(-1 + a))/Beta[x, 1, a, b], 0 < x < 1}}, 0]",
      ),
      (
        "CentralMoment[BetaDistribution[a,b],3]",
        "(-2*a*(a*b - b^2))/((a + b)^3*(1 + a + b)*(2 + a + b))",
      ),
      (
        "Kurtosis[LogNormalDistribution[m,s]]",
        "-3 + 3*E^(2*s^2) + 2*E^(3*s^2) + E^(4*s^2)",
      ),
      (
        "HazardFunction[LogNormalDistribution[m,s],x]",
        "Piecewise[{{Sqrt[2/Pi]/(E^((m - Log[x])^2/(2*s^2))*s*x*Erfc[-((m - Log[x])/(Sqrt[2]*s))]), x > 0}}, 0]",
      ),
      (
        "CentralMoment[LogNormalDistribution[m,s],4]",
        "-3*E^(4*m + 2*s^2) + 6*E^(4*m + 3*s^2) - 4*E^(4*m + 5*s^2) + E^(4*m + 8*s^2)",
      ),
      (
        "Skewness[ParetoDistribution[k,a]]",
        "Piecewise[{{(2*Sqrt[(-2 + a)/a]*(1 + a))/(-3 + a), a > 3}}, Indeterminate]",
      ),
      (
        "HazardFunction[ParetoDistribution[k,a],x]",
        "Piecewise[{{a/x, x >= k}}, 0]",
      ),
      (
        "CentralMoment[ParetoDistribution[k,a],2]",
        "Piecewise[{{(a*k^2)/((1 - a)^2*(-2 + a)), 2 < a}}, Indeterminate]",
      ),
      (
        "Kurtosis[InverseGammaDistribution[a,b]]",
        "Piecewise[{{(3*(-2 + a)*(5 + a))/(12 - 7*a + a^2), a > 4}}, Indeterminate]",
      ),
      (
        "HazardFunction[InverseGammaDistribution[a,b],x]",
        "Piecewise[{{(b/x)^a/(E^(b/x)*x*Gamma[a, 0, b/x]), x > 0}}, 0]",
      ),
      (
        "CentralMoment[InverseGammaDistribution[a,b],3]",
        "Piecewise[{{((-2 + (3*(1 - a))/(2 - a) - (1 - a)^2/((2 - a)*(3 - a)))*b^3)/(1 - a)^3, 3 < a}}, Indeterminate]",
      ),
      (
        "Skewness[BernoulliDistribution[p]]",
        "(1 - 2*p)/Sqrt[(1 - p)*p]",
      ),
      (
        "HazardFunction[BernoulliDistribution[p],x]",
        "Piecewise[{{1 - p, x == 0}, {1, x == 1}}, 0]",
      ),
      (
        "CentralMoment[BernoulliDistribution[p],4]",
        "(1 - p)*p*((1 - p)^3 + p^3)",
      ),
      (
        "Kurtosis[DiscreteUniformDistribution[{a,b}]]",
        "(3*(3 - 4/(-1 + (1 - a + b)^2)))/5",
      ),
      (
        "HazardFunction[DiscreteUniformDistribution[{a,b}],x]",
        "Piecewise[{{(1 + b - x)^(-1), a <= x <= b}}, 0]",
      ),
      (
        "CentralMoment[DiscreteUniformDistribution[{a,b}],2]",
        "((-a + b)*(2 - a + b))/12",
      ),
      (
        "Skewness[TriangularDistribution[{a,b},c]]",
        "(Sqrt[2]*(2*a^3 - 3*a^2*b - 3*a*b^2 + 2*b^3 - 3*a^2*c + 12*a*b*c - 3*b^2*c - 3*a*c^2 - 3*b*c^2 + 2*c^3))/(5*(a^2 - a*b + b^2 - a*c - b*c + c^2)^(3/2))",
      ),
      (
        "HazardFunction[TriangularDistribution[{a,b},c],x]",
        "Piecewise[{{(2*(-a + x))/((-a + b)*(-a + c) - (-a + x)^2), a <= x <= c}, {2/(b - x), c < x < b}}, 0]",
      ),
      (
        "CentralMoment[TriangularDistribution[{a,b},c],3]",
        "((-a - b + 2*c)^3/27 + ((2*a - b - c)^2*((2*a - b - c)^3/27 - (-a - b + 2*c)^3/27))/(9*(-a + b)*(-a + c)) + ((-a + 2*b - c)^2*((-a + 2*b - c)^3/27 - (-a - b + 2*c)^3/27))/(9*(-a + b)*(b - c)))/10",
      ),
      (r#"Kurtosis[JohnsonDistribution["SN",g,d,m,s]]"#, "3"),
      (
        r#"HazardFunction[JohnsonDistribution["SN",g,d,m,s],x]"#,
        "Piecewise[{{0, Erfc[(g + (d*(-m + x))/s)/Sqrt[2]] == 0}}, (d*Sqrt[2/Pi])/(E^((g + (d*(-m + x))/s)^2/2)*s*Erfc[(g + (d*(-m + x))/s)/Sqrt[2]])]",
      ),
      (
        r#"CentralMoment[JohnsonDistribution["SN",g,d,m,s],4]"#,
        "(3*s^4)/d^4",
      ),
      (
        "Skewness[NakagamiDistribution[m,w]]",
        "(Pochhammer[m, 1/2]*(1/2 - 2*(m - Pochhammer[m, 1/2]^2)))/(m - Pochhammer[m, 1/2]^2)^(3/2)",
      ),
      (
        "HazardFunction[NakagamiDistribution[m,w],x]",
        "Piecewise[{{(2*((m*x^2)/w)^m)/(E^((m*x^2)/w)*x*Gamma[m, (m*x^2)/w]), x > 0}}, 0]",
      ),
      (
        "CentralMoment[NakagamiDistribution[m,w],2]",
        "(w*(-2*Pochhammer[m, 1/2]^2 + m*(1 + Pochhammer[m, 1/2]^2/m)))/m",
      ),
      ("Kurtosis[ArcSinDistribution[{a,b}]]", "3/2"),
      (
        "HazardFunction[ArcSinDistribution[{a,b}],x]",
        "Piecewise[{{1/(2*Sqrt[(b - x)*(-a + x)]*ArcCos[Sqrt[(-a + x)/(-a + b)]]), a < x < b}}, 0]",
      ),
      ("CentralMoment[ArcSinDistribution[{a,b}],3]", "0"),
      (
        "Skewness[MoyalDistribution[m,s]]",
        "(28*Sqrt[2]*Zeta[3])/Pi^3",
      ),
      (
        "HazardFunction[MoyalDistribution[m,s],x]",
        "E^(-1/2*1/E^((-m + x)/s) - (-m + x)/(2*s))/(Sqrt[2*Pi]*s*Erf[1/(Sqrt[2]*E^((-m + x)/(2*s)))])",
      ),
      ("CentralMoment[MoyalDistribution[m,s],4]", "(7*Pi^4*s^4)/4"),
      (
        "Kurtosis[KumaraswamyDistribution[a,b]]",
        "(-3*b^4*Beta[b, 1 + a^(-1)]^4 + 6*b^3*Beta[b, 1 + a^(-1)]^2*Beta[b, 1 + 2/a] - 4*b^2*Beta[b, 1 + a^(-1)]*Beta[b, 1 + 3/a] + b*Beta[b, 1 + 4/a])/(-(b^2*Beta[b, 1 + a^(-1)]^2) + b*Beta[b, 1 + 2/a])^2",
      ),
      (
        "HazardFunction[KumaraswamyDistribution[a,b],x]",
        "Piecewise[{{(a*b*x^(-1 + a))/(1 - x^a), 0 < x < 1}}, 0]",
      ),
      (
        "CentralMoment[KumaraswamyDistribution[a,b],2]",
        "-(b^2*Beta[b, 1 + a^(-1)]^2) + b*Beta[b, 1 + 2/a]",
      ),
      (
        "Skewness[LogLogisticDistribution[g,s]]",
        "Piecewise[{{(2*Pi^2*Csc[Pi/g]^3 - 6*g*Pi*Csc[Pi/g]*Csc[(2*Pi)/g] + 3*g^2*Csc[(3*Pi)/g])/(Sqrt[Pi]*(-(Pi*Csc[Pi/g]^2) + 2*g*Csc[(2*Pi)/g])^(3/2)), g > 3}}, Indeterminate]",
      ),
      (
        "HazardFunction[LogLogisticDistribution[g,s],x]",
        "Piecewise[{{g/(x*(1 + (x/s)^(-g))), x > 0}}, 0]",
      ),
      (
        "CentralMoment[LogLogisticDistribution[g,s],3]",
        "Piecewise[{{(2*Pi^3*s^3*Csc[Pi/g]^3)/g^3 - (3*Pi*s^3*Csc[Pi/g])/(g*Sinc[(2*Pi)/g]) + s^3/Sinc[(3*Pi)/g], g > 3}}, Indeterminate]",
      ),
      ("Kurtosis[BatesDistribution[n]]", "(3*(-2 + 5*n))/(5*n)"),
      (
        "HazardFunction[BatesDistribution[n],x]",
        "HazardFunction[BatesDistribution[n], x]",
      ),
      (
        "CentralMoment[BatesDistribution[n],4]",
        "(-2 + 5*n)/(240*n^3)",
      ),
      (
        "Skewness[SkewNormalDistribution[m,s,a]]",
        "(Sqrt[2]*a^3*(4 - Pi))/(a^2*(-2 + Pi) + Pi)^(3/2)",
      ),
      (
        "HazardFunction[SkewNormalDistribution[m,s,a],x]",
        "(Sqrt[2/Pi]*Erfc[-((a*(-m + x))/(Sqrt[2]*s))])/(E^((-m + x)^2/(2*s^2))*(s*Erfc[(-m + x)/(Sqrt[2]*s)] + 4*s*OwenT[(-m + x)/s, a]))",
      ),
      (
        "CentralMoment[SkewNormalDistribution[m,s,a],2]",
        "((-2*a^2 + Pi + a^2*Pi)*s^2)/((1 + a^2)*Pi)",
      ),
      ("Kurtosis[WignerSemicircleDistribution[r]]", "2"),
      (
        "HazardFunction[WignerSemicircleDistribution[r],x]",
        "Piecewise[{{(4*Sqrt[1 - x^2/r^2])/(Pi*r - 2*x*Sqrt[1 - x^2/r^2] - 2*r*ArcSin[x/r]), -r < x < r}}, 0]",
      ),
      ("CentralMoment[WignerSemicircleDistribution[r],3]", "0"),
      (
        "Skewness[FRatioDistribution[n,m]]",
        "Piecewise[{{(2*Sqrt[2]*Sqrt[-4 + m]*(-2 + m + 2*n))/((-6 + m)*Sqrt[n]*Sqrt[-2 + m + n]), m > 6}}, Indeterminate]",
      ),
      (
        "HazardFunction[FRatioDistribution[n,m],x]",
        "Piecewise[{{0, x <= 0}}, (m^(m/2)*n^(n/2)*x^(-1 + n/2)*(m + n*x)^((-m - n)/2))/(Beta[n/2, m/2]*BetaRegularized[m/(m + n*x), m/2, n/2])]",
      ),
      (
        "CentralMoment[FRatioDistribution[n,m],4]",
        "Piecewise[{{(12*m^4*(-32 + 48*m - 24*m^2 + 4*m^3 + 56*n - 52*m*n + 10*m^2*n + m^3*n - 40*n^2 + 16*m*n^2 + 2*m^2*n^2 + 10*n^3 + m*n^3))/((2 - m)^4*(-8 + m)*(-6 + m)*(-4 + m)*n^3), 8 < m}}, Indeterminate]",
      ),
      ("Kurtosis[LevyDistribution[m,s]]", "Indeterminate"),
      (
        "HazardFunction[LevyDistribution[m,s],x]",
        "Piecewise[{{(s/(-m + x))^(3/2)/(E^(s/(2*(-m + x)))*Sqrt[2*Pi]*s*Erf[Sqrt[s/(-m + x)]/Sqrt[2]]), -m + x > 0}}, 0]",
      ),
      ("CentralMoment[LevyDistribution[m,s],2]", "Infinity"),
      (
        "MonomialList[EulerGamma^2-EulerGamma]",
        "{-EulerGamma + EulerGamma^2}",
      ),
      ("MonomialList[Pi]", "{Pi}"),
      ("CoefficientRules[Pi^2+Pi]", "{{} -> Pi + Pi^2}"),
      (
        "CoefficientRules[x Sin[1]+x Cos[1]]",
        "{{1} -> Cos[1] + Sin[1]}",
      ),
      ("PolynomialGCD[Sin[1]^2-1,Sin[1]-1]", "-1 + Sin[1]"),
      (
        "PolynomialLCM[(Sin[1]^2+Cos[1]^2)/2,2]",
        "2*(Cos[1]^2 + Sin[1]^2)",
      ),
      ("DistributionParameterQ[BetaDistribution[2,3]]", "True"),
      (
        "DistributionParameterAssumptions[BetaDistribution[a,b]]",
        "a > 0 && b > 0",
      ),
      (
        "DistributionParameterAssumptions[TriangularDistribution[{a,b},c]]",
        "Element[a, Reals] && Element[b, Reals] && b >= c && a <= c && b > a",
      ),
      (
        "DistributionParameterAssumptions[BinomialDistribution[n,p]]",
        "Element[n, Integers] && n >= 0 && 0 <= p <= 1",
      ),
      ("Clear[f];f[x_]:=x^1;Derivative[-1][f]", "#1^2/2 & "),
      (
        "Probability[x>1,Distributed[x,GammaDistribution[-1,2]]]",
        "Probability[x > 1, Distributed[x, GammaDistribution[-1, 2]]]",
      ),
      (
        "Expectation[x,Distributed[x,GammaDistribution[-1,2]]]",
        "Expectation[x, Distributed[x, GammaDistribution[-1, 2]]]",
      ),
      ("MonomialList[x a+x b+y,{x,y}]", "{(a + b)*x, y}"),
      ("MonomialList[a+b+x,{x}]", "{x, a + b}"),
      ("MonomialList[2 a x+4 b x+x^2,{x}]", "{x^2, (2*a + 4*b)*x}"),
      (
        "MonomialList[(a+b x)^2+x y,{x,y}]",
        "{b^2*x^2, x*y, 2*a*b*x, a^2}",
      ),
      (
        r#"MonomialList[(x+y)^3,{x,y},"DegreeReverseLexicographic"]"#,
        "{x^3, 3*x^2*y, 3*x*y^2, y^3}",
      ),
      ("MonomialList[a x-b x+3,x]", "{(a - b)*x, 3}"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      "PDF[UniformDistribution[{1,1}],x]",
      "PDF[UniformDistribution[{1, 1}], x]",
      &[
        "UniformDistribution::lss: Parameter 1 at position {1, 1} in UniformDistribution[{1, 1}] is expected to be less than 1.",
      ],
    );
    reports(
      "PDF[NormalDistribution[I,1],x]",
      "PDF[NormalDistribution[I, 1], x]",
      &[
        "NormalDistribution::realprm: Parameter I at position 1 in NormalDistribution[I, 1] is expected to be real.",
      ],
    );
    reports(
      "Mean[GammaDistribution[-1,2]]",
      "Mean[GammaDistribution[-1, 2]]",
      &[
        "GammaDistribution::posprm: Parameter -1 at position 1 in GammaDistribution[-1, 2] is expected to be positive.",
      ],
    );
    reports(
      "Variance[BinomialDistribution[3,2]]",
      "Variance[BinomialDistribution[3, 2]]",
      &[
        "BinomialDistribution::probprm: Parameter 2 at position 2 in BinomialDistribution[3, 2] is expected to be between 0 and 1 inclusive.",
      ],
    );
    reports(
      "PDF[WeibullDistribution[0,1],x]",
      "PDF[WeibullDistribution[0, 1], x]",
      &[
        "WeibullDistribution::posprm: Parameter 0 at position 1 in WeibullDistribution[0, 1] is expected to be positive.",
      ],
    );
    reports(
      "Median[ExponentialDistribution[-1]]",
      "Median[ExponentialDistribution[-1]]",
      &[
        "ExponentialDistribution::posprm: Parameter -1 at position 1 in ExponentialDistribution[-1] is expected to be positive.",
      ],
    );
    reports(
      "PDF[TriangularDistribution[{0,1},3],x]",
      "PDF[TriangularDistribution[{0, 1}, 3], x]",
      &[
        "TriangularDistribution::grteq: Parameter 1 at position {1, 2} in TriangularDistribution[{0, 1}, 3] is expected to be greater than or equal to 3.",
      ],
    );
    reports(
      "PDF[HypergeometricDistribution[5,3,2],x]",
      "PDF[HypergeometricDistribution[5, 3, 2], x]",
      &[
        "HypergeometricDistribution::grteq: Parameter 2 at position 3 in HypergeometricDistribution[5, 3, 2] is expected to be greater than or equal to 5.",
      ],
    );
    reports(
      "Mean[ParetoDistribution[1,-2]]",
      "Mean[ParetoDistribution[1, -2]]",
      &[
        "ParetoDistribution::posprm: Parameter -2 at position 2 in ParetoDistribution[1, -2] is expected to be positive.",
      ],
    );
    reports(
      "PDF[DiscreteUniformDistribution[{3,1}],x]",
      "PDF[DiscreteUniformDistribution[{3, 1}], x]",
      &[
        "DiscreteUniformDistribution::grteq: Parameter 1 at position {1, 2} in DiscreteUniformDistribution[{3, 1}] is expected to be greater than or equal to 3.",
      ],
    );
    reports(
      "DistributionParameterQ[BetaDistribution[2,-3]]",
      "False",
      &[
        "BetaDistribution::posprm: Parameter -3 at position 2 in BetaDistribution[2, -3] is expected to be positive.",
      ],
    );
  }

  // Test snippets with one part changed.
  #[test]
  fn mutated_snippets() {
    for (input, expected) in [
      (
        "BlockMap[f, Range[6], 2]",
        "{f[{1, 2}], f[{3, 4}], f[{5, 6}]}",
      ),
      (
        "BlockMap[f, Range[7], 3, 1]",
        "{f[{1, 2, 3}], f[{2, 3, 4}], f[{3, 4, 5}], f[{4, 5, 6}], f[{5, 6, 7}]}",
      ),
      (
        "BlockMap[f, Partition[Range[16], 4], {2, 2}]",
        "{{f[{{1, 2}, {5, 6}}], f[{{3, 4}, {7, 8}}]}, {f[{{9, 10}, {13, 14}}], f[{{11, 12}, {15, 16}}]}}",
      ),
      ("BlockMap[f, g[1, 2, 3, 4], 2]", "{f[g[1, 2]], f[g[3, 4]]}"),
      ("Cot[2]*Infinity", "-Infinity"),
      ("Cot[-2] Infinity", "Infinity"),
      ("Pi Cos[2] Infinity", "-Infinity"),
      ("E^I*Infinity", "DirectedInfinity[E^I]"),
      (
        "(1+Sqrt[2] I) Infinity",
        "DirectedInfinity[(1 + I*Sqrt[2])/Sqrt[3]]",
      ),
      ("Sin[4] ComplexInfinity", "ComplexInfinity"),
      ("HypergeometricPFQ[{1, 3, 8}, {3}, 1]", "ComplexInfinity"),
      (
        "HypergeometricPFQ[{1, 3, 8}, {}, x]",
        "HypergeometricPFQ[{1, 3, 8}, {}, x]",
      ),
      ("HypergeometricPFQ[{1, -3, 8}, {}, 2]", "-32879"),
      ("HypergeometricPFQ[{1.5, 3, 8}, {}, 2]", "ComplexInfinity"),
      (
        "Probability[x>1, Distributed[x, NormalDistribution[0,-1]]]",
        "Probability[x > 1, Distributed[x, NormalDistribution[0, -1]]]",
      ),
      (
        "DistributionParameterAssumptions[StableDistribution[t,a,b,m,s]]",
        "DistributionParameterAssumptions[StableDistribution[t, a, b, m, s]]",
      ),
      (r#"Skewness[JohnsonDistribution["SN",1,2,3,4]]"#, "0"),
      ("Kurtosis[StudentTDistribution[7]]", "5"),
      ("Kurtosis[StudentTDistribution[3]]", "Indeterminate"),
      (
        "Skewness[MoyalDistribution[1.,2]]",
        "(28*Sqrt[2]*Zeta[3])/Pi^3",
      ),
      (
        "CentralMoment[GumbelDistribution[1.,2],3]",
        "8*PolyGamma[2, 1]",
      ),
      (
        "HazardFunction[GammaDistribution[2,3],x]",
        "Piecewise[{{x/(9*E^(x/3)*Gamma[2, x/3]), x > 0}}, 0]",
      ),
      ("HazardFunction[BetaDistribution[2,3],1/2]", "24/5"),
      (
        "HazardFunction[PoissonDistribution[2],3]",
        "4/(3*E^2*GammaRegularized[3, 0, 2])",
      ),
      ("HazardFunction[LaplaceDistribution[0,1],2.]", "1"),
      ("HazardFunction[UniformDistribution[{0,1}],1/4]", "4/3"),
      (
        "HazardFunction[UniformDistribution[],x]",
        "Piecewise[{{(1 - x)^(-1), Inequality[0, LessEqual, x, Less, 1]}, {Infinity, x == 1}}, 0]",
      ),
      (
        "HazardFunction[NormalDistribution[],2]",
        "Sqrt[2/Pi]/(E^2*Erfc[Sqrt[2]])",
      ),
      ("Groupings[{a,b,c},1]", "{}"),
      ("Groupings[3,1]", "{}"),
      ("Groupings[{a},1]", "{a, {a}}"),
      ("Groupings[{a,b,c},f->1]", "{}"),
      ("Groupings[{a},f->1]", "{a, f[a]}"),
      (
        "Groupings[{a,b},{f->1,g->2}]",
        "{g[a, b], f[g[a, b]], g[a, f[b]], f[g[a, f[b]]], g[f[a], b], f[g[f[a], b]], g[f[a], f[b]], f[g[f[a], f[b]]]}",
      ),
      ("Groupings[{},2]", "{}"),
      ("Groupings[1,2]", "{1}"),
      ("Variables[Sin[2]]", "{}"),
      ("Variables[Sin[x]]", "{Sin[x]}"),
      ("Variables[f[2]+Sqrt[2] y]", "{y, f[2]}"),
      ("Variables[Pi+Degree+EulerGamma+GoldenRatio x]", "{x}"),
      ("Variables[Log[3] y+Gamma[1/3]]", "{y}"),
      ("Variables[1.5+BesselJ[0,1]]", "{}"),
      ("LaguerreL[2/3,0]", "1"),
      ("LaguerreL[n,0]", "LaguerreL[n, 0]"),
      ("LaguerreL[n,a,0]", "LaguerreL[n, a, 0]"),
      ("LaguerreL[-2,0]", "1"),
      ("LaguerreL[2/3,0.]", "1."),
      ("ErlangC[1,1/Sqrt[2]]", "1/Sqrt[2]"),
      ("ErlangC[2,Sqrt[2]]", "2 - Sqrt[2]"),
      ("ErlangC[1,Pi]", "1"),
      (
        "ErlangC[2,a]",
        "Piecewise[{{0, a == 0}, {(1 + ((2 - a)*E^a*Gamma[2, a])/a^2)^(-1), Element[a, Reals] && 0 < a < 2}, {1, Element[a, Reals] && 2 <= a}}, Indeterminate]",
      ),
      ("ErlangC[3,1/Sqrt[2]]", "(8 + 13*Sqrt[2])^(-1)"),
      ("ErlangB[2,Sqrt[2]]", "(2 + Sqrt[2])^(-1)"),
      ("InverseHaversine[-1]", "InverseHaversine[-1]"),
      ("InverseHaversine[-2]", "InverseHaversine[-2]"),
      ("InverseHaversine[2]", "InverseHaversine[2]"),
      ("InverseHaversine[3/4]", "(2*Pi)/3"),
      ("InverseHaversine[-1.]", "0. + 1.762747174039086*I"),
      ("InverseHaversine[1/3]", "InverseHaversine[1/3]"),
      (r#"LetterNumber["1"]"#, "0"),
      (r#"LetterNumber["a","Greek"]"#, "0"),
      ("DiscreteLimit[n/(2 n+2.5),n->Infinity]", "0.5"),
      ("DiscreteLimit[(3n+1.)/(n),n->Infinity]", "3."),
      ("Limit[(3x+1.)/x,x->Infinity]", "3."),
      ("Limit[x/(2 x+2.5),x->Infinity]", "0.5"),
      ("Limit[x-x*Log[x],x->0.]", "0."),
      ("FindInstance[x>4&&x<5,x,Integers]", "{}"),
      ("FindInstance[x>4&&x<5,x,Reals]", "{{x -> 9/2}}"),
      ("FindInstance[2x==3,x,Integers]", "{}"),
      ("FindInstance[x^2==2,x,Integers]", "{}"),
      ("FindInstance[1<x<2&&y>0,{x,y},Integers]", "{}"),
      ("FindInstance[x^2<0,x,Integers]", "{}"),
      ("FindInstance[x>4&&x<5,x,Integers,3]", "{}"),
      ("Around[0.1]", "0.1"),
      ("Around[3]", "3"),
      ("Around[2/3]", "2/3"),
      ("Around[x]", "Around[x]"),
      (r#"Around["a"]"#, "Around[a]"),
      ("Around[Pi]", "Pi"),
      ("Around[{1,2}]", "Around[1.5, 0.7071067811865475]"),
      ("Around[1+I]", "1 + I"),
      ("Re[Around[-5,{1,2}]]", "Around[-5., {1., 2.}]"),
      ("Im[Around[5,1]]", "0"),
      ("Conjugate[Around[5,1]]", "Around[5., 1.]"),
      ("Pochhammer[3,-12]", "ComplexInfinity"),
      ("Pochhammer[3,-2]", "1/2"),
      ("Pochhammer[1,-1]", "ComplexInfinity"),
      ("Pochhammer[-3,-2]", "1/20"),
      ("Pochhammer[3.,-12]", "ComplexInfinity"),
      ("EdgeBetweennessCentrality[CycleGraph[2]]", "{1., 1.}"),
      (
        "EdgeBetweennessCentrality[Graph[{1<->2,1<->2}]]",
        "{1., 1.}",
      ),
      (
        "EdgeBetweennessCentrality[Graph[{1<->2,1<->2,2<->3}]]",
        "{2., 2., 4.}",
      ),
      (
        "EdgeBetweennessCentrality[Graph[{1->2,1->2,2->3}]]",
        "{1., 1., 2.}",
      ),
      ("EdgeCount[CycleGraph[2]]", "2"),
      ("FindDivisions[{0,Pi},5]", "{0, 1, 2, 3, 4}"),
      ("FindDivisions[{Sqrt[2],E},5]", "{1, 3/2, 2, 5/2, 3}"),
      ("FindDivisions[{1,2 Pi},4]", "{0, 2, 4, 6, 8}"),
      (
        "MatrixMinimalPolynomial[{{1,0},{0,2}},{a,b}]",
        "MatrixMinimalPolynomial[{{1, 0}, {0, 2}}, {a, b}]",
      ),
      ("MatrixMinimalPolynomial[{{1,0},{0,2}},2]", "0"),
      (
        "MatrixMinimalPolynomial[{{1,0},{0,2}},f[x]]",
        "2 - 3*f[x] + f[x]^2",
      ),
      ("PowerExpand[(x^2)^(1/2),x]", "x"),
      ("PowerExpand[(x^2 y^2)^(1/2),x]", "x*Sqrt[y^2]"),
      ("PowerExpand[(x^2 y^2)^(1/2),{x,y}]", "x*y"),
      ("PowerExpand[Log[a b^2],{a}]", "Log[a] + Log[b^2]"),
      ("PowerExpand[Log[a b^2],b]", "Log[a] + 2*Log[b]"),
      ("PowerExpand[Sqrt[x y],y]", "Sqrt[x]*Sqrt[y]"),
      ("PowerExpand[Log[a^b],a]", "b*Log[a]"),
      ("PowerExpand[Log[a^b],b]", "Log[a^b]"),
      ("PowerExpand[Log[a^b],c]", "Log[a^b]"),
      ("PowerExpand[Sqrt[x^2],Assumptions->x<0]", "-x"),
      (
        "PowerExpand[Sqrt[x^2],Assumptions->True]",
        "E^(I*Pi*Floor[1/2 - Arg[x]/Pi])*x",
      ),
      (
        "PowerExpand[Log[x y],Assumptions->True]",
        "(2*I)*Pi*Floor[1/2 - Arg[x]/(2*Pi) - Arg[y]/(2*Pi)] + Log[x] + Log[y]",
      ),
      ("PowerExpand[ArcTan[Tan[x]]]", "x"),
      (
        "PowerExpand[Sqrt[x y],Assumptions->True]",
        "E^(I*Pi*Floor[1/2 - Arg[x]/(2*Pi) - Arg[y]/(2*Pi)])*Sqrt[x]*Sqrt[y]",
      ),
      (
        "PowerExpand[(x y)^a,Assumptions->True]",
        "E^((2*I)*a*Pi*Floor[1/2 - Arg[x]/(2*Pi) - Arg[y]/(2*Pi)])*x^a*y^a",
      ),
      (
        "PowerExpand[(x^a)^b,Assumptions->True]",
        "E^((2*I)*b*Pi*Floor[1/2 - Im[a*Log[x]]/(2*Pi)])*x^(a*b)",
      ),
      (
        "PowerExpand[Log[x^a],Assumptions->True]",
        "(2*I)*Pi*Floor[1/2 - Im[a*Log[x]]/(2*Pi)] + a*Log[x]",
      ),
      (
        "PowerExpand[Log[x^2],Assumptions->True]",
        "(2*I)*Pi*Floor[1/2 - Arg[x]/Pi] + 2*Log[x]",
      ),
      (
        "PowerExpand[Log[x^2],Assumptions->x<0]",
        "(-2*I)*Pi + 2*Log[x]",
      ),
      ("PowerExpand[Sqrt[x y],Assumptions->x>0]", "Sqrt[x]*Sqrt[y]"),
      ("PowerExpand[(x^3)^(1/3),Assumptions->x>0]", "x"),
      (
        "PowerExpand[Sqrt[x^2 y],Assumptions->x>0&&y>0]",
        "x*Sqrt[y]",
      ),
      ("PowerExpand[ArcSin[Sin[x]]]", "x"),
      ("PowerExpand[ArcCos[Cos[x]]]", "x"),
      ("PowerExpand[ArcSinh[Sinh[x]]]", "x"),
      ("PowerExpand[ArcTanh[Tanh[x]]]", "x"),
      ("PowerExpand[Log[E^x]]", "x"),
      ("PowerExpand[Log[E^(x y)]]", "x*y"),
      ("PowerExpand[ProductLog[x E^x]]", "x"),
      ("PowerExpand[Log[x/y]]", "Log[x] - Log[y]"),
      ("PowerExpand[Log[1/x]]", "-Log[x]"),
      ("PowerExpand[{Sqrt[x^2],Log[x y]}]", "{x, Log[x] + Log[y]}"),
      ("PowerExpand[Sqrt[x^2]==y]", "x == y"),
      ("PowerExpand[Abs[x y]]", "Abs[x*y]"),
      ("PowerExpand[Arg[x]]", "Arg[x]"),
      (
        "PowerExpand[Sqrt[x^2+2 x y+y^2]]",
        "Sqrt[x^2 + 2*x*y + y^2]",
      ),
      ("PowerExpand[Sqrt[(x+y)^2],x]", "Sqrt[(x + y)^2]"),
      ("PowerExpand[Sqrt[(x+y)^2]]", "x + y"),
      ("PowerExpand[PolyLog[2,x]]", "PolyLog[2, x]"),
      ("PowerExpand[ArcTan[Tan[x]],y]", "x"),
      ("Groupings[{a,b,c},{f->1,g->2}]//Length", "64"),
      ("Groupings[{a,b},{f->1}]", "{}"),
      ("Groupings[2,{f->1,h->1}]", "{}"),
      (
        "Groupings[{a,b},{f->1,h->1,g->2}]",
        "{g[a, b], f[g[a, b]], h[g[a, b]], g[a, f[b]], f[g[a, f[b]]], h[g[a, f[b]]], g[f[a], b], f[g[f[a], b]], h[g[f[a], b]], g[a, h[b]], f[g[a, h[b]]], h[g[a, h[b]]], g[h[a], b], f[g[h[a], b]], h[g[h[a], b]], g[f[a], f[b]], f[g[f[a], f[b]]], h[g[f[a], f[b]]], g[f[a], h[b]], f[g[f[a], h[b]]], h[g[f[a], h[b]]], g[h[a], f[b]], f[g[h[a], f[b]]], h[g[h[a], f[b]]], g[h[a], h[b]], f[g[h[a], h[b]]], h[g[h[a], h[b]]]}",
      ),
      ("Groupings[{a},{f->1,h->1}]", "{a, f[a], h[a]}"),
      (
        "Groupings[{a,b},{1,2}]",
        "{{a, b}, {{a, b}}, {a, {b}}, {{a, {b}}}, {{a}, b}, {{{a}, b}}, {{a}, {b}}, {{{a}, {b}}}}",
      ),
      ("Groupings[{},1]", "{}"),
      ("Groupings[{a},{f->1,g->2}]", "{a, f[a]}"),
      ("Groupings[{a},2]", "{a}"),
      ("Groupings[{a,b},f->1]", "{}"),
      (
        "ErlangC[5,a]",
        "Piecewise[{{0, a == 0}, {(1 + ((5 - a)*E^a*Gamma[5, a])/a^5)^(-1), Element[a, Reals] && 0 < a < 5}, {1, Element[a, Reals] && 5 <= a}}, Indeterminate]",
      ),
      (
        "ErlangC[1,a]",
        "Piecewise[{{0, a == 0}, {(1 + (1 - a)/a)^(-1), Element[a, Reals] && 0 < a < 1}, {1, Element[a, Reals] && 1 <= a}}, Indeterminate]",
      ),
      ("ErlangC[2,Sqrt[7]]", "1"),
      (
        "ErlangB[c,a]",
        "Piecewise[{{a^c/(E^a*Gamma[1 + c, a]), Element[c, Integers] && Element[a, Reals] && a > 0 && c > 0}}, Indeterminate]",
      ),
      (
        "ErlangB[2,a]",
        "Piecewise[{{a^2/(E^a*Gamma[3, a]), Element[a, Reals] && a > 0}}, Indeterminate]",
      ),
      ("Limit[(3x+1.)/x,x->1]", "4."),
      ("Limit[2.5 x,x->Infinity]", "Infinity"),
      ("Limit[1/(2.5 x),x->Infinity]", "0."),
      ("Limit[Sin[1.5 x]/x,x->0]", "1.5"),
      ("Limit[x^2+2,x->1.5]", "4.25"),
      ("Limit[(x^2-1)/(x-1),x->1.]", "2."),
      ("Limit[Exp[-1.5 x],x->Infinity]", "0"),
      ("Limit[1.5,x->0]", "1.5"),
      ("Limit[Sin[x]/x,x->0.]", "1."),
      ("Limit[(1+1.5/x)^x,x->Infinity]", "4.4816890703380645"),
      ("Limit[a x+1.5 x^2,x->0]", "0."),
      ("DiscreteLimit[1.5^(-n),n->Infinity]", "0"),
      (
        "DiscreteLimit[(1+1/n)^n+1.5,n->Infinity]",
        "4.218281828459045",
      ),
      ("FindInstance[x>4&&x<6,x,Integers]", "{{x -> 5}}"),
      ("FindInstance[x>4&&x<5||x>7&&x<9,x,Integers]", "{{x -> 8}}"),
      ("FindInstance[3 x+6 y==1,{x,y},Integers]", "{}"),
      ("FindInstance[x>2.5&&x<2.7,x,Integers]", "{}"),
      ("FindInstance[x>4&&x<5,x,Rationals]", "{{x -> 9/2}}"),
      ("FindInstance[x+y>4&&x<1&&y<2,{x,y},Integers]", "{}"),
      ("FindInstance[x>4&&x<5,x,Primes]", "{}"),
      ("FindInstance[23<x<29,x,Primes]", "{}"),
      ("FindInstance[23<x<30,x,Primes]", "{{x -> 29}}"),
      ("Around[{1,2,3}]", "Around[2., 1.]"),
      ("Around[{1.5,2,4,6}]", "Around[3.375, 2.056493779875511]"),
      ("Around[{}]", "Around[{}]"),
      ("Around[{5}]", "5"),
      (
        "Around[{a,b}]",
        "Around[(a + b)/2, Sqrt[(a - b)*(Conjugate[a] - Conjugate[b])]/Sqrt[2]]",
      ),
      ("Around[Infinity]", "Around[Infinity]"),
      ("Around[I]", "I"),
      ("Around[Sqrt[2]+x]", "Around[Sqrt[2] + x]"),
      ("Re[Around[2,1]+I]", "Around[2., 1.]"),
      ("PowerExpand[Sqrt[(1+x) y],x]", "Sqrt[(1 + x)*y]"),
      ("PowerExpand[Sqrt[f[x] y],x]", "Sqrt[y*f[x]]"),
      ("PowerExpand[Sqrt[x^a y],a]", "Sqrt[x^a*y]"),
      ("PowerExpand[Log[f[x]^2],x]", "Log[f[x]^2]"),
      ("PowerExpand[Log[f[x]^2],f[x]]", "2*Log[f[x]]"),
      ("PowerExpand[Sqrt[x^2 z^2 y^2],{x,z}]", "x*Sqrt[y^2]*z"),
      ("FindDivisions[{0,10},5,2]", "{0, 2, 4, 6, 8, 10}"),
      ("FindDivisions[{0,3.14159},5,3]", "{0, 1, 2, 3, 4}"),
      ("FindInstance[x>0&&x^2<2,x,Rationals]", "{{x -> 1}}"),
      ("FindInstance[x^2==2,x,Rationals]", "{}"),
      ("FindInstance[x^2==4/9,x,Rationals]", "{{x -> 2/3}}"),
      ("Limit[1.5 E^(-x)+1/x,x->Infinity]", "0."),
      ("Limit[2.5/x^2,x->Infinity]", "0."),
      ("Limit[(1.5 x+1)/x^2,x->Infinity]", "0."),
      ("Limit[Exp[-x]/2.5,x->Infinity]", "0."),
      ("Limit[1.5 Log[x]/x,x->Infinity]", "0."),
      ("Limit[Sin[2.5 x]/x,x->Infinity]", "0."),
      ("Limit[2.5 x,x->0]", "0."),
      ("Limit[x Log[2.5 x],x->0]", "0"),
      ("Derivative[-1][Sin]", "-Cos[#1] & "),
      ("Derivative[-1][#^2&]", "#1^3/3 & "),
      ("Derivative[-2][#^2&]", "#1^4/12 & "),
      ("Derivative[-1][f]", "Derivative[-1][f]"),
      ("Derivative[-1][Tan][x]", "-Log[Cos[x]]"),
      ("Derivative[-1][1/#&]", "Log[#1] & "),
      ("Clear[f];f[x_]:=x^2;Derivative[-1][f]", "#1^3/3 & "),
      ("Clear[f];f[x_]:=x^2;Derivative[-2][f][y]", "y^4/12"),
      (
        "Clear[f];f[x_]:=Sin[x] x;Derivative[-1][f][2]",
        "-2*Cos[2] + Sin[2]",
      ),
      ("Derivative[-1][3]", "0 & "),
      ("Derivative[1/2][Sin]", "Derivative[1/2][Sin]"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      "BlockMap[{{1}}, {2, 2}, 1, -1]",
      "BlockMap[{{1}}, {2, 2}, 1, -1]",
      &[
        "BlockMap::ilsmp: The specified argument -1 should be a single or a list of positive machine-sized integers.",
      ],
    );
    reports(
      "PDF[StableDistribution[1,3,0,0,1],x]",
      "PDF[StableDistribution[1, 3, 0, 0, 1], x]",
      &[
        "StableDistribution::lsseq: Parameter 3 at position 2 in StableDistribution[1, 3, 0, 0, 1] is expected to be less than or equal to 2.",
      ],
    );
    reports(
      "PDF[MultivariateHypergeometricDistribution[3,{1,1}],{1,1}]",
      "PDF[MultivariateHypergeometricDistribution[3, {1, 1}], {1, 1}]",
      &[
        "MultivariateHypergeometricDistribution::bprm: The parameters of distribution MultivariateHypergeometricDistribution[3, {1, 1}] are not valid. Use DistributionParameterAssumptions to obtain the parameter assumptions.",
      ],
    );
    reports(
      "Mean[ChiDistribution[-2]]",
      "Mean[ChiDistribution[-2]]",
      &[
        "ChiDistribution::posprm: Parameter -2 at position 1 in ChiDistribution[-2] is expected to be positive.",
      ],
    );
    reports(
      "DistributionParameterQ[NormalDistribution[0,-1]]",
      "False",
      &[
        "NormalDistribution::posprm: Parameter -1 at position 2 in NormalDistribution[0, -1] is expected to be positive.",
      ],
    );
    reports(
      "Rescale[3,4]",
      "Rescale[3, 4]",
      &[
        "Rescale::rtwo: The argument 4 at position 2 is expected to be a list of a lower bound and an upper bound.",
      ],
    );
    reports(
      "Rescale[{3,5},3]",
      "Rescale[{3, 5}, 3]",
      &[
        "Rescale::rtwo: The argument 3 at position 2 is expected to be a list of a lower bound and an upper bound.",
      ],
    );
    reports(
      "Rescale[{3,5},{1,2,3}]",
      "Rescale[{3, 5}, {1, 2, 3}]",
      &[
        "Rescale::rtwo: The argument {1, 2, 3} at position 2 is expected to be a list of a lower bound and an upper bound.",
      ],
    );
    reports(
      "Rescale[x,y]",
      "Rescale[x, y]",
      &[
        "Rescale::rtwo: The argument y at position 2 is expected to be a list of a lower bound and an upper bound.",
      ],
    );
    reports(
      "Rescale[2,{0,1},5]",
      "Rescale[2, {0, 1}, 5]",
      &[
        "Rescale::rtwo: The argument 5 at position 3 is expected to be a list of a lower bound and an upper bound.",
      ],
    );
    reports(
      "Rescale[2,{0,1},{1,2,3}]",
      "Rescale[2, {0, 1}, {1, 2, 3}]",
      &[
        "Rescale::rtwo: The argument {1, 2, 3} at position 3 is expected to be a list of a lower bound and an upper bound.",
      ],
    );
    reports(
      "Rescale[2,{0},{1,2}]",
      "Rescale[2, {0}, {1, 2}]",
      &[
        "Rescale::rtwo: The argument {0} at position 2 is expected to be a list of a lower bound and an upper bound.",
      ],
    );
    reports(
      "Variables[PascalBinomial[5]]",
      "{}",
      &[
        "PascalBinomial::argr: PascalBinomial called with 1 argument; 2 arguments are expected.",
      ],
    );
    reports(
      r#"LetterNumber["1","1"]"#,
      "Missing[NotAvailable]",
      &[
        "Alphabet::noalpha: The alphabet 1 is not known or not available.",
        "LetterNumber::nalph: The alphabet 1 is not known or not available.",
      ],
    );
    reports(
      r#"LetterNumber["ab","Foo"]"#,
      "Missing[NotAvailable]",
      &[
        "Alphabet::noalpha: The alphabet Foo is not known or not available.",
        "LetterNumber::nalph: The alphabet Foo is not known or not available.",
      ],
    );
    reports(
      r#"LetterNumber[{"a","b"},"Foo"]"#,
      "{Missing[NotAvailable], Missing[NotAvailable]}",
      &[
        "Alphabet::noalpha: The alphabet Foo is not known or not available.",
        "LetterNumber::nalph: The alphabet Foo is not known or not available.",
        "Alphabet::noalpha: The alphabet Foo is not known or not available.",
        "LetterNumber::nalph: The alphabet Foo is not known or not available.",
      ],
    );
    reports(
      r#"Alphabet["Foo"]"#,
      "Alphabet[Foo]",
      &["Alphabet::noalpha: The alphabet Foo is not known or not available."],
    );
    reports(
      "Alphabet[3]",
      "Alphabet[3]",
      &["Alphabet::noalpha: The alphabet 3 is not known or not available."],
    );
    reports(
      r#"FromLetterNumber[3,"Foo"]"#,
      "Missing[NotAvailable]",
      &[
        "Alphabet::noalpha: The alphabet Foo is not known or not available.",
        "FromLetterNumber::nalph: The alphabet Foo is not known or not available.",
      ],
    );
    reports(
      "PowerExpand[x,y,z]",
      "PowerExpand[x, y, z]",
      &[
        "PowerExpand::nonopt: Options expected (instead of z) beyond position 2 in PowerExpand[x, y, z]. An option must be a rule or a list of rules.",
      ],
    );
    reports(
      "Groupings[{a,b,c},0]",
      "Groupings[{a, b, c}, 0]",
      &["Groupings::arity: Invalid arity specification 0."],
    );
    reports(
      "Groupings[{a,b,c},{f->{1,1}}]",
      "Groupings[{a, b, c}, {f -> {1, 1}}]",
      &[
        "Groupings::arities: Invalid list of arity specifications {f -> {1, 1}}.",
      ],
    );
    reports(
      "ErlangC[2,-1]",
      "ErlangC[2, -1]",
      &[
        "ErlangC::posprm: Parameter -1 at position 2 in ErlangC[2, -1] is expected to be positive.",
      ],
    );
    reports(
      "ErlangC[2,1+I]",
      "ErlangC[2, 1 + I]",
      &[
        "ErlangC::posprm: Parameter 1 + I at position 2 in ErlangC[2, 1 + I] is expected to be positive.",
      ],
    );
    reports(
      "ErlangC[0,1]",
      "ErlangC[0, 1]",
      &[
        "ErlangC::intp: Positive integer expected at position 1 in ErlangC[0, 1].",
      ],
    );
    reports(
      "FindInstance[x>4&&x<5&&a>2,x,Integers]",
      "FindInstance[x > 4 && x < 5 && a > 2, x, Integers]",
      &[
        "FindInstance::exvar: The system contains a nonconstant expression a independent of variables {x}.",
      ],
    );
    reports(
      "FindInstance[x>a,x]",
      "FindInstance[x > a, x]",
      &[
        "FindInstance::exvar: The system contains a nonconstant expression a independent of variables {x}.",
      ],
    );
    reports(
      "FindInstance[x==a,x]",
      "FindInstance[x == a, x]",
      &[
        "FindInstance::exvar: The system contains a nonconstant expression a independent of variables {x}.",
      ],
    );
    reports(
      "FindInstance[x>a&&x<3,x,Reals]",
      "FindInstance[x > a && x < 3, x, Reals]",
      &[
        "FindInstance::exvar: The system contains a nonconstant expression a independent of variables {x}.",
      ],
    );
    reports(
      "FindInstance[x^2==a,x,Integers]",
      "FindInstance[x^2 == a, x, Integers]",
      &[
        "FindInstance::exvar: The system contains a nonconstant expression a independent of variables {x}.",
      ],
    );
    reports(
      "FindInstance[a x==1,x]",
      "FindInstance[a*x == 1, x]",
      &[
        "FindInstance::exvar: The system contains a nonconstant expression a independent of variables {x}.",
      ],
    );
    reports(
      "FindInstance[x^2+y^2==a,{x,y},Reals]",
      "FindInstance[x^2 + y^2 == a, {x, y}, Reals]",
      &[
        "FindInstance::exvar: The system contains a nonconstant expression a independent of variables {x, y}.",
      ],
    );
  }

  #[test]
  fn map_over_an_invalid_sparse_array() {
    reports(
      "Map[f, SparseArray[3]]",
      "SparseArray[f[3]]",
      &[
        "SparseArray::list: List expected at position 1 in SparseArray[3].",
        "SparseArray::list: List expected at position 1 in SparseArray[f[3]].",
      ],
    );
  }

  #[test]
  fn argument_messages_and_closed_forms() {
    for (input, expected) in [
      (r#"IntegerName[3,"Ordinal"]"#, "third"),
      ("BellY[x]", "BellY[x]"),
      (
        "GraphReciprocity[Graph[{1,2,3},{}]]",
        "GraphReciprocity[Graph[<3>, <0>]]",
      ),
      ("GraphReciprocity[x]", "GraphReciprocity[x]"),
      ("NumberFieldDiscriminant[5]", "1"),
      ("Curl[x,{x,y}]", "{0, 1}"),
      (
        "SparseArray[{{1,2}->1},{2,2},x]",
        "SparseArray[Automatic, {2, 2}, x, {1, {{0, 1, 1}, {{2}}}, {1}}]",
      ),
      (
        "SparseArray[{-1->1},4]",
        "SparseArray[Automatic, {4}, 0, {1, {{0, 1}, {{4}}}, {1}}]",
      ),
      ("BooleanFunction[0,2]", "BooleanFunction[BDD -> {-2}]"),
      ("PaddedForm[{1,2},x]", "PaddedForm[{1, 2}, x]"),
      ("PaddedForm[1.5,-3]", "PaddedForm[1.5, -3]"),
      ("PaddedForm[1.5,{3,-1}]", "PaddedForm[1.5, {3, -1}]"),
      ("NumberForm[1.5,x]", "NumberForm[1.5, x]"),
      ("NumberForm[1.5,{3,x}]", "NumberForm[1.5, {3, x}]"),
      (
        "BSplineBasis[{2,{a,0,0,1,1,1}},0,1/2]",
        "BSplineBasis[{2, {a, 0, 0, 1, 1, 1}}, 0, 1/2]",
      ),
      ("BSplineBasis[2,7,1/2]", "0"),
      (
        "RollPitchYawMatrix[{a,b,c},{1,1,3}]",
        "{{Cos[c], -(Cos[a]*Cos[b]*Sin[c]) + Sin[a]*Sin[b]*Sin[c], Cos[b]*Sin[a]*Sin[c] + Cos[a]*Sin[b]*Sin[c]}, {Sin[c], Cos[a]*Cos[b]*Cos[c] - Cos[c]*Sin[a]*Sin[b], -(Cos[b]*Cos[c]*Sin[a]) - Cos[a]*Cos[c]*Sin[b]}, {0, Cos[b]*Sin[a] + Cos[a]*Sin[b], Cos[a]*Cos[b] - Sin[a]*Sin[b]}}",
      ),
      ("D[x^2,{}]", "x^2"),
      ("D[x^2,{{x},y}]", "D[x^2, {{x}, y}]"),
      (
        "CellularAutomaton[{777,{3,1}},{{1,2},0},2]",
        "{{0, 0, 1, 2, 0, 0}, {0, 1, 1, 1, 2, 0}, {1, 2, 1, 0, 1, 2}}",
      ),
      (
        "CellularAutomaton[{Total[#]&,{},1},{1,2,1},1]",
        "{{1, 2, 1}, {4, 4, 4}}",
      ),
      (
        "CellularAutomaton[{Total[#]&,{}},{a,b},1]",
        "{{a, b}, {a + 2*b, 2*a + b}}",
      ),
      (
        "CellularAutomaton[{{1,0,1}->1},{1,2,1},1]",
        "{{1, 2, 1}, {{1, 1, 2}, {1, 2, 1}, {2, 1, 1}}}",
      ),
      ("BooleanFunction[7,{a,b}]", " !a ||  !b"),
      ("BooleanFunction[{True,False},{a}]", "a"),
      ("BooleanFunction[7,0]", "True & "),
      ("BooleanFunction[1,0]", "True & "),
      ("BooleanFunction[7,{2}]", "True"),
      ("Sum[3^n/n!,{n,1,Infinity}]", "-1 + E^3"),
      ("Sum[(-1)^n/n^2,{n,1,Infinity}]", "-1/12*Pi^2"),
      ("Sum[x^n,{n,0,Infinity}]", "(1 - x)^(-1)"),
      ("Sum[f[n],{n,1,Infinity}]", "Sum[f[n], {n, 1, Infinity}]"),
      ("Sum[Sin[n]/n,{n,1,Infinity}]", "(-1 + Pi)/2"),
      (
        "Sum[Sin[1/n],{n,1,Infinity}]",
        "Sum[Sin[n^(-1)], {n, 1, Infinity}]",
      ),
      ("Product[1/n,{n,1,Infinity}]", "0"),
      (
        "Product[-1,{n,1,Infinity}]",
        "Product[-1, {n, 1, Infinity}]",
      ),
      (
        "Product[(-1)^n,{n,1,Infinity}]",
        "Product[(-1)^n, {n, 1, Infinity}]",
      ),
      ("Product[1/2,{n,1,Infinity}]", "0"),
      ("Product[n/(n+1),{n,1,Infinity}]", "0"),
      ("Refine[x,y]", "x"),
      ("Simplify[x,y]", "x"),
      ("Refine[Sqrt[x^2],Sin[x]>2]", "Sqrt[x^2]"),
      (
        "Sum[Log[n]/n,{n,1,Infinity}]",
        "Sum[Log[n]/n, {n, 1, Infinity}]",
      ),
      (
        "Sum[(-1)^n/Sqrt[n],{n,1,Infinity}]",
        "(-1 + Sqrt[2])*Zeta[1/2]",
      ),
      (
        "Sum[(-1)^n/Log[n],{n,2,Infinity}]",
        "Sum[(-1)^n/Log[n], {n, 2, Infinity}]",
      ),
      ("Sum[1/n^2,{n,-Infinity,-1}]", "Pi^2/6"),
      ("Sum[2^n,{n,-Infinity,0}]", "2"),
      ("Sum[(I/2)^n,{n,0,Infinity}]", "4/5 + (2*I)/5"),
      ("Sum[E^(-n),{n,0,Infinity}]", "E/(-1 + E)"),
      ("Sum[(1+I)^(-n),{n,0,Infinity}]", "1 - I"),
      ("Sum[Zeta[n]-1,{n,2,Infinity}]", "1"),
      (
        "Sum[ArcTan[n],{n,1,Infinity}]",
        "Sum[ArcTan[n], {n, 1, Infinity}]",
      ),
      (
        "Sum[n!/n^n,{n,1,Infinity}]",
        "Sum[n!/n^n, {n, 1, Infinity}]",
      ),
      ("Product[1+1/n^2,{n,1,Infinity}]", "Sinh[Pi]/Pi"),
      (
        "Product[1+x,{n,1,Infinity}]",
        "Product[1 + x, {n, 1, Infinity}]",
      ),
      ("Refine[x,x>1&&x>2]", "x"),
      ("Refine[x,x>=1&&x<=1]", "x"),
      ("Refine[x,Element[x,Primes]&&x<2]", "x"),
      ("Refine[x,Exp[x]<0]", "x"),
      ("Refine[x,Sin[x]>2]", "x"),
      ("Refine[x,x==y&&x!=y]", "x"),
      ("Refine[x,x==y&&y==z&&x!=z]", "x"),
      ("Infinity!", "Infinity"),
      ("Factorial[2 Infinity]", "Infinity"),
      ("Factorial2[Infinity]", "Infinity"),
      ("Gamma[Infinity]", "Infinity"),
      ("Decompose[x]", "{x}"),
      (
        "Hypergeometric0F1Regularized[-1,x]",
        "x^2*Hypergeometric0F1Regularized[3, x]",
      ),
      (
        "Hypergeometric0F1Regularized[-2,1/2]",
        "Hypergeometric0F1Regularized[4, 1/2]/8",
      ),
      ("NProduct[i+j,{i,1,3},{j,1,i}]", "2880."),
      (
        "RankedMax[{482,17,181,Interval[{1,3},{5,7}]},2]",
        "RankedMax[{482, 17, 181, Interval[{1, 3}, {5, 7}]}, 2]",
      ),
      ("RankedMax[{1,x,3},2]", "RankedMax[{1, x, 3}, 2]"),
      ("RankedMin[{1,2,x},1]", "Min[1, x]"),
      ("RankedMax[{1,Pi,3},1]", "Pi"),
      ("Floor[z,z]", "Floor[z, z]"),
      ("Floor[5+3I,2]", "4 + 2*I"),
      ("Floor[5+3I,1+I]", "5 + 3*I"),
      ("Ceiling[5+3I,1+I]", "5 + 3*I"),
      ("Round[5+3I,1+I]", "5 + 3*I"),
      ("Floor[7.5,2I]", "8"),
      ("Floor[Sqrt[2],Sqrt[2]]", "Sqrt[2]"),
      (
        "Integrate[x^3 Sec[x],x]",
        "(-2*I)*x^3*ArcTan[E^(I*x)] + (3*I)*x^2*PolyLog[2, -I*E^(I*x)] - (3*I)*x^2*PolyLog[2, I*E^(I*x)] - 6*x*PolyLog[3, -I*E^(I*x)] + 6*x*PolyLog[3, I*E^(I*x)] - (6*I)*PolyLog[4, -I*E^(I*x)] + (6*I)*PolyLog[4, I*E^(I*x)]",
      ),
      (
        "Integrate[x^2 Sec[x],x]",
        "(-2*I)*x^2*ArcTan[E^(I*x)] + (2*I)*x*PolyLog[2, -I*E^(I*x)] - (2*I)*x*PolyLog[2, I*E^(I*x)] - 2*PolyLog[3, -I*E^(I*x)] + 2*PolyLog[3, I*E^(I*x)]",
      ),
      (
        "Integrate[x Sec[x],x]",
        "(-2*I)*x*ArcTan[E^(I*x)] + I*PolyLog[2, -I*E^(I*x)] - I*PolyLog[2, I*E^(I*x)]",
      ),
      (
        "Integrate[x Csc[x],x]",
        "x*(Log[1 - E^(I*x)] - Log[1 + E^(I*x)]) + I*(PolyLog[2, -E^(I*x)] - PolyLog[2, E^(I*x)])",
      ),
      (
        "Integrate[x^2 Csc[x],x]",
        "x^2*(Log[1 - E^(I*x)] - Log[1 + E^(I*x)]) + (2*I)*x*(PolyLog[2, -E^(I*x)] - PolyLog[2, E^(I*x)]) + 2*(-PolyLog[3, -E^(I*x)] + PolyLog[3, E^(I*x)])",
      ),
      (
        "Integrate[x Sech[x],x]",
        "I*(x*(Log[1 - I*E^x] - Log[1 + I*E^x]) - PolyLog[2, -I*E^x] + PolyLog[2, I*E^x])",
      ),
      (
        "Integrate[E^(2x) Sin[x],x]",
        "-1/5*(E^(2*x)*(Cos[x] - 2*Sin[x]))",
      ),
      (
        "Integrate[E^(2x) Cos[x],x]",
        "(E^(2*x)*(2*Cos[x] + Sin[x]))/5",
      ),
      (
        "Integrate[E^(3x) Sin[2x],x]",
        "(E^(3*x)*(-2*Cos[2*x] + 3*Sin[2*x]))/13",
      ),
      (
        "Integrate[E^x Cos[2x],x]",
        "(E^x*(Cos[2*x] + 2*Sin[2*x]))/5",
      ),
      ("Integrate[E^(-x) Sin[x],x]", "-1/2*(Cos[x] + Sin[x])/E^x"),
      (
        r#"DistanceMatrix[{{"A","Sugar"},{"A",7},{"B","Sugar"}}]"#,
        "{{0, 1, 1}, {1, 0, 2}, {1, 2, 0}}",
      ),
      (
        r#"DistanceMatrix[{"abcd","bcde","xyz"}]"#,
        "{{0, 2, 4}, {2, 0, 4}, {4, 4, 0}}",
      ),
      ("Diagonal[{{1,2,3},x,{7,8,9}}]", "{1}"),
      ("Diagonal[{{1,2,3},{4},{7,8,9}}]", "{1}"),
      (
        "D[Piecewise[{{x^7,x<0},{x,x>9}}],x]",
        "Piecewise[{{7*x^6, x < 0}, {0, x == 0 || Inequality[0, Less, x, Less, 9]}, {1, x > 9}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{x^2,x<0},{x,x>1}}],x]",
        "Piecewise[{{2*x, x < 0}, {0, x == 0 || Inequality[0, Less, x, Less, 1]}, {1, x > 1}}, Indeterminate]",
      ),
      (
        "Quantile[ChiSquareDistribution[4],5/4]",
        "Quantile[ChiSquareDistribution[4], 5/4]",
      ),
      (
        "Quantile[NormalDistribution[],2]",
        "Quantile[NormalDistribution[0, 1], 2]",
      ),
      (
        "Quantile[NormalDistribution[],-1/2]",
        "Quantile[NormalDistribution[0, 1], -1/2]",
      ),
      (
        "Simplify[SeriesData[x,0,{a,b,c,d},2,4,1]]",
        "SeriesData[x, 0, {a, b}, 2, 4, 1]",
      ),
      (
        "SeriesData[x,0,{a,b,c,d},2,4,1]",
        "SeriesData[x, 0, {a, b}, 2, 4, 1]",
      ),
      (
        "SeriesData[x,0,{a,b,c,d},2,3,1]",
        "SeriesData[x, 0, {a}, 2, 3, 1]",
      ),
      (
        "SeriesData[x,0,{1,1,1},0,2,1]",
        "SeriesData[x, 0, {1, 1}, 0, 2, 1]",
      ),
      ("Limit[Not[x<1],x->Infinity]", "True"),
      ("Limit[x>=1,x->Infinity]", "True"),
      ("Limit[x>2 x,x->Infinity]", "False"),
      ("Simplify[(x^3+x)/(x^2+1)^3]", "x/(1 + x^2)^2"),
      ("Simplify[(x^2+x)/(x+2)^2]", "(x*(1 + x))/(2 + x)^2"),
      ("Simplify[(x^3+x)/(x+2)]", "(x + x^3)/(2 + x)"),
      ("Simplify[(x^3+x)/7]", "(x + x^3)/7"),
      (
        "Simplify[(a^3+a b)/(x^2+12)^2]",
        "(a*(a^2 + b))/(12 + x^2)^2",
      ),
      (
        "EventSeriesLookup[EventSeries[{{1,a},{2,b},{-1.5,c}}],10]",
        "{{2., b}}",
      ),
      ("ArcCurvature[{t,5,0},t]", "0"),
      ("IntegerPartitions[5,All,All,3]", "{{5}, {4, 1}, {3, 2}}"),
      (
        "IntegerPartitions[5,All,{1,2},2]",
        "{{2, 2, 1}, {2, 1, 1, 1}}",
      ),
      ("Quotient[n,0,1]", "Quotient[n, 0, 1]"),
      ("QuotientRemainder[n,0]", "QuotientRemainder[n, 0]"),
      (
        "FunctionExpand[Sin[4 ArcCos[x]]]",
        "4*(-(Sqrt[1 - x]*x*Sqrt[1 + x]) + 2*Sqrt[1 - x]*x^3*Sqrt[1 + x])",
      ),
      (
        "FunctionExpand[Sin[3 ArcCos[x]]]",
        "-(Sqrt[1 - x]*Sqrt[1 + x]) + 4*Sqrt[1 - x]*x^2*Sqrt[1 + x]",
      ),
      ("FunctionExpand[Cos[3 ArcCos[x]]]", "-3*x + 4*x^3"),
      ("FunctionExpand[Cos[4 ArcSin[x]]]", "1 - 8*x^2 + 8*x^4"),
      (
        "FunctionExpand[Sin[4 ArcSin[x]]]",
        "-4*(-(Sqrt[1 - x]*x*Sqrt[1 + x]) + 2*Sqrt[1 - x]*x^3*Sqrt[1 + x])",
      ),
      (
        "PseudoInverse[{{a},{I}}]",
        "{{Conjugate[a]/(1 + a*Conjugate[a]), -I/(1 + a*Conjugate[a])}}",
      ),
      (
        "PseudoInverse[{{a},{b}}]",
        "{{Conjugate[a]/(a*Conjugate[a] + b*Conjugate[b]), Conjugate[b]/(a*Conjugate[a] + b*Conjugate[b])}}",
      ),
      (
        "PseudoInverse[{{a,b}}]",
        "{{Conjugate[a]/(a*Conjugate[a] + b*Conjugate[b])}, {Conjugate[b]/(a*Conjugate[a] + b*Conjugate[b])}}",
      ),
      (
        "BooleanConvert[BooleanFunction[6,2][a,b]]",
        "(a &&  !b) || ( !a && b)",
      ),
      ("Series[E^x,x->0]", "SeriesData[x, 0, {1}, 0, 1, 1]"),
      ("Series[Sin[x]/x,x->0]", "SeriesData[x, 0, {1}, 0, 1, 1]"),
      (
        "Hypergeometric0F1Regularized[1,x]",
        "Hypergeometric0F1Regularized[1, x]",
      ),
      (
        "Hypergeometric0F1Regularized[2,x]",
        "Hypergeometric0F1Regularized[2, x]",
      ),
      (
        "Hypergeometric0F1Regularized[3,x]",
        "Hypergeometric0F1Regularized[3, x]",
      ),
      ("Hypergeometric0F1Regularized[5,0]", "1/24"),
      ("Hypergeometric0F1Regularized[1/2,0]", "1/Sqrt[Pi]"),
      (
        "Hypergeometric0F1Regularized[1/2,x]",
        "Cosh[2*Sqrt[x]]/Sqrt[Pi]",
      ),
      ("Hypergeometric0F1Regularized[a,0]", "Gamma[a]^(-1)"),
      ("Floor[1.5+2.7 I,I]", "2 + 2*I"),
      ("Floor[1.5+2.7 I,2]", "2*I"),
      ("Floor[7/2+5I,1+I]", "4 + 4*I"),
      ("Floor[7/2+5I,1+2I]", "4 + 3*I"),
      ("Floor[a,I]", "Floor[a, I]"),
      ("Floor[Pi,I]", "4"),
      ("Floor[Pi+I,E]", "E"),
      ("Floor[10,3+I]", "10"),
      ("Ceiling[10,3+I]", "10"),
      ("Round[10,3+I]", "10"),
      ("Ceiling[1.5+2.7 I,1+I]", "2 + 4*I"),
      ("Round[1.5+2.7 I,1+I]", "1 + 3*I"),
      ("Floor[Infinity,2]", "Infinity"),
      ("Floor[Sqrt[-2],Sqrt[-2]]", "I*Sqrt[2]"),
      ("Floor[2 Pi,Pi]", "2*Pi"),
      ("Floor[7,Pi]", "2*Pi"),
      ("Floor[7,-Pi]", "3*Pi"),
      ("Floor[x,1]", "Floor[x, 1]"),
      ("Floor[x,x]", "Floor[x, x]"),
      ("Ceiling[x,x]", "Ceiling[x, x]"),
      ("Round[x,x]", "Round[x, x]"),
      ("Floor[f[x],f[x]]", "Floor[f[x], f[x]]"),
      ("Quotient[x,x]", "Quotient[x, x]"),
      (
        "Quantile[NormalDistribution[],{2,1/2}]",
        "{Quantile[NormalDistribution[0, 1], 2], 0}",
      ),
      (
        "Quantile[NormalDistribution[],1.5]",
        "Quantile[NormalDistribution[0, 1], 1.5]",
      ),
      (
        "Quantile[NormalDistribution[],Pi]",
        "Quantile[NormalDistribution[0, 1], Pi]",
      ),
      (
        "Quantile[NormalDistribution[],I]",
        "Quantile[NormalDistribution[0, 1], I]",
      ),
      (
        "InverseCDF[NormalDistribution[],2]",
        "InverseCDF[NormalDistribution[0, 1], 2]",
      ),
      (
        "InverseSurvivalFunction[NormalDistribution[],2]",
        "InverseSurvivalFunction[NormalDistribution[0, 1], 2]",
      ),
      (
        "Quantile[PoissonDistribution[3],2]",
        "Quantile[PoissonDistribution[3], 2]",
      ),
      (
        "Quantile[ExponentialDistribution[a],2]",
        "Quantile[ExponentialDistribution[a], 2]",
      ),
      (
        "Quantile[ExponentialDistribution[a],-1]",
        "Quantile[ExponentialDistribution[a], -1]",
      ),
      ("RankedMax[{1,x},1]", "Max[1, x]"),
      ("RankedMax[{1,x},2]", "Min[1, x]"),
      ("RankedMin[{1,x,2},3]", "Max[2, x]"),
      ("RankedMin[{1,x,2},2]", "RankedMin[{1, x, 2}, 2]"),
      ("RankedMin[{1,x,2},-1]", "Max[2, x]"),
      ("RankedMax[{1,2,3},-1]", "1"),
      ("RankedMax[x,2]", "RankedMax[x, 2]"),
      ("RankedMax[{1,2,3},x]", "RankedMax[{1, 2, 3}, x]"),
      ("RankedMax[{a,b,c},1]", "Max[a, b, c]"),
      ("Limit[x<1,x->Infinity]", "False"),
      ("Limit[a>x,x->Infinity]", "Limit[a > x, x -> Infinity]"),
      ("Limit[1/x>0,x->Infinity]", "True"),
      ("Limit[x==1,x->1]", "False"),
      ("Limit[x>0&&x<5,x->Infinity]", "False"),
      ("Limit[x>=0,x->0]", "Indeterminate"),
      ("Limit[x>0,x->0]", "Indeterminate"),
      ("Limit[Sin[x]<2,x->Infinity]", "True"),
      (
        "Limit[Sin[x]>0,x->Infinity]",
        "Limit[Sin[x] > 0, x -> Infinity]",
      ),
      ("Limit[x^2>=0,x->0]", "True"),
      (r#"StringSplit["a:b:c",":",Infinity]"#, "{a, b, c}"),
      (r#"StringReplace["hello","l"->"x",Infinity]"#, "hexxo"),
      (r#"StringReplace["hello","l"->"x",0]"#, "hello"),
      ("Diagonal[{{1,2,3},{4,5},{7,8,9}}]", "{1, 5, 9}"),
      ("Diagonal[{{1,2},{3,4},{5,6}}]", "{1, 4}"),
      ("Diagonal[{{1,2},{3,4},{5,6}},-1]", "{3, 6}"),
      ("Diagonal[{{1,2,3},{4,5,6}},2]", "{3}"),
      ("Diagonal[{{1,2,3},{4,5,6}},-2]", "{}"),
      ("Diagonal[{{1,2,3},x,{7,8,9}},-1]", "{}"),
      ("Diagonal[{{1},{4,5},{7,8,9}}]", "{1, 5, 9}"),
      ("Diagonal[{{1},{4,5},{7,8,9}},1]", "{}"),
      ("Diagonal[{x,{4,5},{7,8,9}},-1]", "{4, 8}"),
      ("Diagonal[{1,2,3}]", "{}"),
      ("Diagonal[{}]", "{}"),
      ("Diagonal[{{1,2},{3,4}},5]", "{}"),
      ("ArcCurvature[{t^2,3},t]", "0"),
      ("ArcCurvature[{t,t},t]", "0"),
      (
        "EventSeriesLookup[EventSeries[{{1,a},{2.5,b}}],1]",
        "{{1., a}}",
      ),
      (r#"EventSeries[{{1,a},{2.5,b}}]["Times"]"#, "{1., 2.5}"),
      (
        r#"EventSeries[{{1,a},{2.5,b}}]["Path"]"#,
        "{{1., a}, {2.5, b}}",
      ),
      (r#"TimeSeries[{{1,3},{2.5,4}}]["Times"]"#, "{1., 2.5}"),
      (
        r#"TimeSeries[{{1,3},{2.5,4}}]["Path"]"#,
        "{{1., 3}, {2.5, 4}}",
      ),
      (
        "SeriesData[x,0,{a,b,c,d},0,4,2]",
        "SeriesData[x, 0, {a, b, c, d}, 0, 4, 2]",
      ),
      (
        "SeriesData[x,0,{0,0,a},0,5,1]",
        "SeriesData[x, 0, {a}, 2, 5, 1]",
      ),
      (
        "SeriesData[x,0,{a,0,0},0,5,1]",
        "SeriesData[x, 0, {a}, 0, 5, 1]",
      ),
      (
        "SeriesData[x,0,{a,b},2,2,1]",
        "SeriesData[x, 0, {}, 2, 2, 1]",
      ),
      (
        "SeriesData[x,0,{a,b},3,2,1]",
        "SeriesData[x, 0, {}, 2, 2, 1]",
      ),
      ("SeriesData[x,0,{},3,2,1]", "SeriesData[x, 0, {}, 2, 2, 1]"),
      ("Normal[SeriesData[x,0,{a,b,c,d},2,4,1]]", "a*x^2 + b*x^3"),
      ("Sum[E^(-2n),{n,0,Infinity}]", "E^2/(-1 + E^2)"),
      ("Sum[E^(-n),{n,1,Infinity}]", "(-1 + E)^(-1)"),
      ("Sum[3^(-n),{n,1,Infinity}]", "1/2"),
      ("Sum[Pi^(-n),{n,0,Infinity}]", "Pi/(-1 + Pi)"),
      ("Sum[a^(-n),{n,0,Infinity}]", "a/(-1 + a)"),
      ("Sum[n E^(-n),{n,0,Infinity}]", "E/(-1 + E)^2"),
      (
        "D[Piecewise[{{x^2,x<=0},{x,x>1}}],x]",
        "Piecewise[{{2*x, x < 0}, {0, x == 0 || Inequality[0, Less, x, Less, 1]}, {1, x > 1}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{x^2,0<x<1},{x,x>2}}],x]",
        "Piecewise[{{0, x < 0 || x == 0}, {2*x, Inequality[0, Less, x, Less, 1]}, {0, Inequality[1, Less, x, Less, 2]}, {1, x > 2}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{1,x<0},{x,x>1}},5],x]",
        "Piecewise[{{0, x < 0 || Inequality[0, Less, x, Less, 1]}, {1, x > 1}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{x,x<0}}],x]",
        "Piecewise[{{1, x < 0}, {0, x > 0}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{x^2,x<0}},x^3],x]",
        "Piecewise[{{2*x, x < 0}, {0, x == 0}}, 3*x^2]",
      ),
      (
        "D[Piecewise[{{x,1<x<2},{x^2,3<x<4}}],x]",
        "Piecewise[{{0, x < 1}, {1, Inequality[1, Less, x, Less, 2]}, {0, Inequality[2, Less, x, Less, 3]}, {2*x, Inequality[3, Less, x, Less, 4]}, {0, x > 4}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{x^2,x<0}}],x]",
        "Piecewise[{{2*x, x < 0}}, 0]",
      ),
      (
        "D[Piecewise[{{x^2,x<0},{x^3,x>=0}}],x]",
        "Piecewise[{{2*x, x < 0}, {0, x == 0}}, 3*x^2]",
      ),
      (
        "D[Piecewise[{{x^2,x<=0},{x^3,x>0}}],x]",
        "Piecewise[{{2*x, x < 0}, {0, x == 0}}, 3*x^2]",
      ),
      (
        "D[Piecewise[{{x^2,x<0},{2x,x>0}}],x]",
        "Piecewise[{{2*x, x < 0}, {2, x > 0}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{x^2,x<1},{2x-1,x>=1}}],x]",
        "Piecewise[{{2*x, x < 1}}, 2]",
      ),
      (
        "D[Piecewise[{{x^2,x<1},{2x,x>=1}}],x]",
        "Piecewise[{{2*x, x < 1}, {2, x > 1}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{x^2,-1<x<1}}],x]",
        "Piecewise[{{0, x < -1}, {2*x, Inequality[-1, Less, x, Less, 1]}, {0, x > 1}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{(x^2-1)^2,-1<x<1}}],x]",
        "Piecewise[{{0, x < -1 || x == -1}, {4*x*(-1 + x^2), Inequality[-1, Less, x, Less, 1]}}, 0]",
      ),
      (
        "D[Piecewise[{{x^2,x<0},{x^3,0<=x<1},{3x-2,x>=1}}],x]",
        "Piecewise[{{2*x, x < 0}, {0, x == 0}, {3*x^2, Inequality[0, Less, x, Less, 1]}}, 3]",
      ),
      (
        "D[Piecewise[{{1,x<0},{Cos[x],x>=0}}],x]",
        "Piecewise[{{0, x < 0 || x == 0}}, -Sin[x]]",
      ),
      (
        "D[Piecewise[{{Sin[x],x<0},{x,x>=0}}],x]",
        "Piecewise[{{Cos[x], x < 0}}, 1]",
      ),
      (
        "D[Piecewise[{{a x^2,x<0},{b x^3,x>=0}}],x]",
        "Piecewise[{{2*a*x, x < 0}, {0, x == 0}}, 3*b*x^2]",
      ),
      (
        "D[Piecewise[{{a x,x<0},{b x,x>=0}}],x]",
        "Piecewise[{{a, x < 0}, {b, x > 0}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{x^2,x<0},{x^3,x>0}}],x]",
        "Piecewise[{{2*x, x < 0}, {0, x == 0}}, 3*x^2]",
      ),
      (
        "D[Piecewise[{{x^2,x!=0}}],x]",
        "Piecewise[{{2*x, x != 0}}, 0]",
      ),
      (
        "D[Piecewise[{{x^2,x<=0},{x^3,x>=0}},1],x]",
        "Piecewise[{{2*x, x < 0}, {0, x == 0}}, 3*x^2]",
      ),
      (
        "D[UnitBox[x],x]",
        "Piecewise[{{Indeterminate, x == 1/2 || x == -1/2}}, 0]",
      ),
      (
        "D[Clip[x],x]",
        "Piecewise[{{0, x < -1}, {1, Inequality[-1, Less, x, Less, 1]}, {0, x > 1}}, Indeterminate]",
      ),
      (
        "D[Max[x,x^2],x]",
        "Piecewise[{{2*x, x < 0}, {1, Inequality[0, Less, x, Less, 1]}, {2*x, x > 1}}, Indeterminate]",
      ),
      ("D[Abs[x],x]", "Derivative[1][Abs][x]"),
      (
        "D[Min[x,0]^2,x]",
        "2*Min[0, x]*Piecewise[{{1, x < 0}, {0, x > 0}}, Indeterminate]",
      ),
      ("Decompose[x^4+x^2+1]", "{1 + x + x^2, x^2}"),
      ("Decompose[3]", "{3}"),
      ("Decompose[x^4+2x^2+1,x]", "{1 + 2*x + x^2, x^2}"),
      (
        "FunctionExpand[Sin[5 ArcCos[x]]]",
        "Sqrt[1 - x]*Sqrt[1 + x] - 12*Sqrt[1 - x]*x^2*Sqrt[1 + x] + 16*Sqrt[1 - x]*x^4*Sqrt[1 + x]",
      ),
      (
        "FunctionExpand[Sin[6 ArcCos[x]]]",
        "2*(3*Sqrt[1 - x]*x*Sqrt[1 + x] - 16*Sqrt[1 - x]*x^3*Sqrt[1 + x] + 16*Sqrt[1 - x]*x^5*Sqrt[1 + x])",
      ),
      (
        "FunctionExpand[Sin[2 ArcCos[x]]]",
        "2*Sqrt[1 - x]*x*Sqrt[1 + x]",
      ),
      ("FunctionExpand[Sin[3 ArcSin[x]]]", "3*x - 4*x^3"),
      ("FunctionExpand[Sin[5 ArcSin[x]]]", "5*x - 20*x^3 + 16*x^5"),
      (
        "FunctionExpand[Sin[6 ArcSin[x]]]",
        "2*(3*Sqrt[1 - x]*x*Sqrt[1 + x] - 16*Sqrt[1 - x]*x^3*Sqrt[1 + x] + 16*Sqrt[1 - x]*x^5*Sqrt[1 + x])",
      ),
      (
        "FunctionExpand[Cos[3 ArcSin[x]]]",
        "Sqrt[1 - x]*Sqrt[1 + x] - 4*Sqrt[1 - x]*x^2*Sqrt[1 + x]",
      ),
      (
        "FunctionExpand[Cos[5 ArcSin[x]]]",
        "Sqrt[1 - x]*Sqrt[1 + x] - 12*Sqrt[1 - x]*x^2*Sqrt[1 + x] + 16*Sqrt[1 - x]*x^4*Sqrt[1 + x]",
      ),
      (
        "FunctionExpand[Cos[6 ArcSin[x]]]",
        "1 - 18*x^2 + 48*x^4 - 32*x^6",
      ),
      ("FunctionExpand[Cos[5 ArcCos[x]]]", "5*x - 20*x^3 + 16*x^5"),
      (
        "FunctionExpand[Sin[3 ArcCos[2 x]]]",
        "-(Sqrt[1 - 2*x]*Sqrt[1 + 2*x]) + 16*Sqrt[1 - 2*x]*x^2*Sqrt[1 + 2*x]",
      ),
      (
        "Integrate[x^4 Sec[x],x]",
        "(-2*I)*x^4*ArcTan[E^(I*x)] + (4*I)*x^3*PolyLog[2, -I*E^(I*x)] - (4*I)*x^3*PolyLog[2, I*E^(I*x)] - 12*x^2*PolyLog[3, -I*E^(I*x)] + 12*x^2*PolyLog[3, I*E^(I*x)] - (24*I)*x*PolyLog[4, -I*E^(I*x)] + (24*I)*x*PolyLog[4, I*E^(I*x)] + 24*PolyLog[5, -I*E^(I*x)] - 24*PolyLog[5, I*E^(I*x)]",
      ),
      (
        "Integrate[x^3 Csc[x],x]",
        "(-1/8*I)*Pi^4 + I/4*x^4 + x^3*Log[1 - E^(-I*x)] - x^3*Log[1 + E^(I*x)] + (3*I)*x^2*PolyLog[2, E^(-I*x)] + (3*I)*x^2*PolyLog[2, -E^(I*x)] + 6*x*PolyLog[3, E^(-I*x)] - 6*x*PolyLog[3, -E^(I*x)] - (6*I)*PolyLog[4, E^(-I*x)] - (6*I)*PolyLog[4, -E^(I*x)]",
      ),
      (
        "Integrate[x^4 Csc[x],x]",
        "(-1/10*I)*Pi^5 + I/5*x^5 + x^4*Log[1 - E^(-I*x)] - x^4*Log[1 + E^(I*x)] + (4*I)*x^3*PolyLog[2, E^(-I*x)] + (4*I)*x^3*PolyLog[2, -E^(I*x)] + 12*x^2*PolyLog[3, E^(-I*x)] - 12*x^2*PolyLog[3, -E^(I*x)] - (24*I)*x*PolyLog[4, E^(-I*x)] - (24*I)*x*PolyLog[4, -E^(I*x)] - 24*PolyLog[5, E^(-I*x)] + 24*PolyLog[5, -E^(I*x)]",
      ),
      (
        "Integrate[x^2 Sec[2x],x]",
        "-I*x^2*ArcTan[E^((2*I)*x)] + I/2*x*PolyLog[2, -I*E^((2*I)*x)] - I/2*x*PolyLog[2, I*E^((2*I)*x)] - PolyLog[3, -I*E^((2*I)*x)]/4 + PolyLog[3, I*E^((2*I)*x)]/4",
      ),
      (
        "Integrate[x^2 Sec[a x],x]",
        "((-2*I)*x^2*ArcTan[E^(I*a*x)])/a + ((2*I)*x*PolyLog[2, -I*E^(I*a*x)])/a^2 - ((2*I)*x*PolyLog[2, I*E^(I*a*x)])/a^2 - (2*PolyLog[3, -I*E^(I*a*x)])/a^3 + (2*PolyLog[3, I*E^(I*a*x)])/a^3",
      ),
      (
        "Integrate[x Sec[2x],x]",
        "-I*x*ArcTan[E^((2*I)*x)] + I/4*PolyLog[2, -I*E^((2*I)*x)] - I/4*PolyLog[2, I*E^((2*I)*x)]",
      ),
      (
        "Integrate[x^2 Sech[x],x]",
        "I*(x^2*Log[1 - I*E^x] - x^2*Log[1 + I*E^x] - 2*x*PolyLog[2, -I*E^x] + 2*x*PolyLog[2, I*E^x] + 2*PolyLog[3, -I*E^x] - 2*PolyLog[3, I*E^x])",
      ),
      (
        "Integrate[x^2 Csch[x],x]",
        "x^2*Log[1 - E^x] - x^2*Log[1 + E^x] - 2*x*PolyLog[2, -E^x] + 2*x*PolyLog[2, E^x] + 2*PolyLog[3, -E^x] - 2*PolyLog[3, E^x]",
      ),
      (
        "Integrate[x^3 Sech[x],x]",
        "I*(x^3*Log[1 - I*E^x] - x^3*Log[1 + I*E^x] - 3*x^2*PolyLog[2, -I*E^x] + 3*x^2*PolyLog[2, I*E^x] + 6*x*PolyLog[3, -I*E^x] - 6*x*PolyLog[3, I*E^x] - 6*PolyLog[4, -I*E^x] + 6*PolyLog[4, I*E^x])",
      ),
      (
        "Integrate[x^3 Tan[x],x]",
        "I/4*x^4 - x^3*Log[1 + E^((2*I)*x)] + (3*I)/2*x^2*PolyLog[2, -E^((2*I)*x)] - (3*x*PolyLog[3, -E^((2*I)*x)])/2 - (3*I)/4*PolyLog[4, -E^((2*I)*x)]",
      ),
      (
        "Integrate[x^2 Tan[x],x]",
        "I/3*x^3 - x^2*Log[1 + E^((2*I)*x)] + I*x*PolyLog[2, -E^((2*I)*x)] - PolyLog[3, -E^((2*I)*x)]/2",
      ),
      (
        "Integrate[x^2 Cot[x],x]",
        "(-1/24*I)*Pi^3 + I/3*x^3 + x^2*Log[1 - E^((-2*I)*x)] + I*x*PolyLog[2, E^((-2*I)*x)] + PolyLog[3, E^((-2*I)*x)]/2",
      ),
      (
        "Integrate[x^2 Sec[x]^2,x]",
        "-I*x^2 + 2*x*Log[1 + E^((2*I)*x)] - I*PolyLog[2, -E^((2*I)*x)] + x^2*Tan[x]",
      ),
      (
        "Integrate[x^2 Csc[x]^2,x]",
        "-(x^2*Cot[x]) + 2*x*Log[1 - E^((2*I)*x)] - I*(x^2 + PolyLog[2, E^((2*I)*x)])",
      ),
      (
        "Integrate[x^2 Tanh[x],x]",
        "x^3/3 + x^2*Log[1 + E^(-2*x)] - x*PolyLog[2, -E^(-2*x)] - PolyLog[3, -E^(-2*x)]/2",
      ),
      (
        "Integrate[x^2 Coth[x],x]",
        "-1/3*x^3 + x^2*Log[1 - E^(2*x)] + x*PolyLog[2, E^(2*x)] - PolyLog[3, E^(2*x)]/2",
      ),
      (
        "Integrate[E^(3x) Sin[x],x]",
        "-1/10*(E^(3*x)*(Cos[x] - 3*Sin[x]))",
      ),
      (
        "Integrate[E^(2x) Sin[3x],x]",
        "(E^(2*x)*(-3*Cos[3*x] + 2*Sin[3*x]))/13",
      ),
      (
        "Integrate[E^(a x) Sin[b x],x]",
        "(E^(a*x)*(-(b*Cos[b*x]) + a*Sin[b*x]))/(a^2 + b^2)",
      ),
      (
        "Integrate[E^(-2x) Sin[3x],x]",
        "-1/13*(3*Cos[3*x] + 2*Sin[3*x])/E^(2*x)",
      ),
      (
        "Integrate[E^(-2x) Cos[3x],x]",
        "(-2*Cos[3*x] + 3*Sin[3*x])/(13*E^(2*x))",
      ),
      ("Integrate[E^(-x) Cos[x],x]", "(-Cos[x] + Sin[x])/(2*E^x)"),
      (
        "Integrate[2^x Sin[x],x]",
        "(2^x*(-Cos[x] + Log[2]*Sin[x]))/(1 + Log[2]^2)",
      ),
      ("Integrate[E^x Sin[x],x]", "(E^x*(-Cos[x] + Sin[x]))/2"),
      (
        "Integrate[E^(x/2) Sin[x],x]",
        "(-2*E^(x/2)*(2*Cos[x] - Sin[x]))/5",
      ),
      (
        "Integrate[5 E^(2x) Sin[x],x]",
        "-(E^(2*x)*(Cos[x] - 2*Sin[x]))",
      ),
      (
        "Integrate[E^(2x) Sin[x+1],x]",
        "-1/5*(E^(2*x)*(Cos[1 + x] - 2*Sin[1 + x]))",
      ),
      (
        r#"DistanceMatrix[{{"A",1},{"B",3}}]"#,
        "{{0, Sqrt[5]}, {Sqrt[5], 0}}",
      ),
      (
        r#"DistanceMatrix[{{"A",1},{"B",3},{"A",2}}]"#,
        "{{0, Sqrt[5], 1}, {Sqrt[5], 0, Sqrt[2]}, {1, Sqrt[2], 0}}",
      ),
      (
        r#"DistanceMatrix[{{"A",1,True},{"B",3,False}}]"#,
        "{{0, Sqrt[6]}, {Sqrt[6], 0}}",
      ),
      (
        r#"DistanceMatrix[{{1,2},{3,"x"}}]"#,
        "{{0, Sqrt[5]}, {Sqrt[5], 0}}",
      ),
      (
        r#"DistanceMatrix[{"a","b","ab"}]"#,
        "{{0, 1, 1}, {1, 0, 1}, {1, 1, 0}}",
      ),
      ("DistanceMatrix[{True,False}]", "{{0, 1}, {1, 0}}"),
      (
        "DistanceMatrix[{{True,False},{True,True}}]",
        "{{0, 1/2}, {1/2, 0}}",
      ),
      (r#"DistanceMatrix[{"a",1}]"#, "{{0, 1}, {1, 0}}"),
      (
        "EventSeriesLookup[EventSeries[{{1,a},{2,b}}],1]",
        "{{1, a}}",
      ),
      (r#"TimeSeries[{{1,3},{5/2,4}}]["Times"]"#, "{1, 5/2}"),
      ("TimeSeries[{{1,3},{2.5,4}}][2]", "3.6666666666666665"),
      (r#"TimeSeries[{{1,3},{2.5,4}}]["FirstTime"]"#, "1."),
      ("Normal[TimeSeries[{{1,3},{2.5,4}}]]", "{{1., 3}, {2.5, 4}}"),
      (
        r#"TemporalData[{{1,3},{2.5,4}}]["Path"]"#,
        "{{1., 3}, {2.5, 4}}",
      ),
      (
        "Normal[EventSeries[{{1,a},{2.5,b}}]]",
        "{{1., a}, {2.5, b}}",
      ),
      (
        r#"TimeSeriesShift[TimeSeries[{{1,3},{2.5,4}}],1]["Path"]"#,
        "{{2., 3}, {3.5, 4}}",
      ),
      (
        "PseudoInverse[{{a,1}}]",
        "{{Conjugate[a]/(1 + a*Conjugate[a])}, {(1 + a*Conjugate[a])^(-1)}}",
      ),
      (
        "PseudoInverse[{{a,2,I}}]",
        "{{Conjugate[a]/(5 + a*Conjugate[a])}, {2/(5 + a*Conjugate[a])}, {-I/(5 + a*Conjugate[a])}}",
      ),
      (
        "PseudoInverse[{{a},{1/2}}]",
        "{{(4*Conjugate[a])/(1 + 4*a*Conjugate[a]), 2/(1 + 4*a*Conjugate[a])}}",
      ),
      ("PseudoInverse[{{x}}]", "{{x^(-1)}}"),
      ("PseudoInverse[{{Sqrt[2],1}}]", "{{Sqrt[2]/3}, {1/3}}"),
      ("Quotient[1,1,x]", "Quotient[1, 1, x]"),
      (
        "D[UnitBox[2x],x]",
        "2*Piecewise[{{Indeterminate, 2*x == 1/2 || 2*x == -1/2}}, 0]",
      ),
      (
        "D[UnitBox[x^2],x]",
        "2*x*Piecewise[{{Indeterminate, x^2 == 1/2 || x^2 == -1/2}}, 0]",
      ),
      (
        "D[UnitBox[a x],x]",
        "a*Piecewise[{{Indeterminate, a*x == 1/2 || a*x == -1/2}}, 0]",
      ),
      (
        "D[Clip[2x],x]",
        "Piecewise[{{0, x < -1/2}, {2, Inequality[-1/2, Less, x, Less, 1/2]}, {0, x > 1/2}}, Indeterminate]",
      ),
      (
        "D[Clip[x,{0,3}],x]",
        "Piecewise[{{0, x < 0}, {1, Inequality[0, Less, x, Less, 3]}, {0, x > 3}}, Indeterminate]",
      ),
      (
        "D[Clip[x^2],x]",
        "Piecewise[{{0, x < -1}, {2*x, Inequality[-1, Less, x, Less, 1]}, {0, x > 1}}, Indeterminate]",
      ),
      (
        "D[Ramp[x],x]",
        "Piecewise[{{0, x < 0}, {1, x > 0}}, Indeterminate]",
      ),
      ("D[Clip[a x],x]", "Piecewise[{{0, a*x < -1 || a*x > 1}}, a]"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      "IntegerName[1,1]",
      "IntegerName[1, 1]",
      &["IntegerName::inputs: 1 is not a valid type."],
    );
    reports(
      r#"IntegerName[10,"Foo"]"#,
      "IntegerName[10, Foo]",
      &["IntegerName::inputs: Foo is not a valid type."],
    );
    reports(
      r#"IntegerName[10,{"English","Foo"}]"#,
      "IntegerName[10, {English, Foo}]",
      &["IntegerName::inputs: Foo is not a valid type."],
    );
    reports(
      "IntegerName[10,{0}]",
      "IntegerName[10, {0}]",
      &["IntegerName::inputs: 0 is not a valid type."],
    );
    reports(
      "IntegerName[x,1]",
      "IntegerName[x, 1]",
      &[
        "IntegerName::int: Integer expected at position 1 in IntegerName[x, 1].",
      ],
    );
    reports(
      "IntegerName[3,x]",
      "IntegerName[3, x]",
      &["IntegerName::inputs: x is not a valid type."],
    );
    reports(
      "Sum[(-5)^n/n,{n,1,Infinity}]",
      "Sum[(-5)^n/n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[2^n,{n,1,Infinity}]",
      "Sum[2^n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[2^n/n^2,{n,1,Infinity}]",
      "Sum[2^n/n^2, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[n,{n,1,Infinity}]",
      "Sum[n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[(-1)^n,{n,1,Infinity}]",
      "Sum[(-1)^n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[1/n,{n,1,Infinity}]",
      "Sum[n^(-1), {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[Sin[n],{n,1,Infinity}]",
      "Sum[Sin[n], {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Product[1+1/n,{n,1,Infinity}]",
      "Product[1 + n^(-1), {n, 1, Infinity}]",
      &["Product::div: Product does not converge."],
    );
    reports(
      "Product[2,{n,1,Infinity}]",
      "Product[2, {n, 1, Infinity}]",
      &["Product::div: Product does not converge."],
    );
    reports(
      "Refine[Round[x],0<x<0]",
      "Round[x]",
      &["Refine::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "Refine[x,x>1&&x<0]",
      "x",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "Refine[x,False]",
      "x",
      &["Refine::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "Simplify[x,1>2]",
      "x",
      &["Simplify::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "Simplify[x,x>1&&x<0]",
      "x",
      &[
        "Simplify::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "PadeApproximant[Exp[x],{8,1,{1,2}}]",
      "PadeApproximant[E^x, {8, 1, {1, 2}}]",
      &["PadeApproximant::ivar: 8 is not a valid variable."],
    );
    reports(
      "PadeApproximant[Exp[x],{x,0,-1}]",
      "PadeApproximant[E^x, {x, 0, -1}]",
      &[
        "PadeApproximant::intnm: Non-negative machine-sized integer expected at position 3 in {x, 0, -1}.",
      ],
    );
    reports(
      r#"Div[{r,2,9},{r,t},"Polar"]"#,
      "Div[{r, 2, 9}, {r, t}, Polar]",
      &[
        "Div::ndimv: There is no 2-dimensional divergence for the 3-dimensional vector {r, 2, 9}.",
      ],
    );
    reports(
      "Div[{x,y,z},{x,y}]",
      "Div[{x, y, z}, {x, y}]",
      &[
        "Div::ndimv: There is no 2-dimensional divergence for the 3-dimensional vector {x, y, z}.",
      ],
    );
    reports(
      "Div[{x,y},{x,y,z}]",
      "Div[{x, y}, {x, y, z}]",
      &[
        "Div::ndimv: There is no 3-dimensional divergence for the 2-dimensional vector {x, y}.",
      ],
    );
    reports(
      "Curl[{x,y,z},{x,y}]",
      "Curl[{x, y, z}, {x, y}]",
      &[
        "Curl::ndimv: There is no 2-dimensional curl for the 3-dimensional vector {x, y, z}.",
      ],
    );
    reports(
      "BellY[{{1,2},{3}}]",
      "BellY[{{1, 2}, {3}}]",
      &["BellY::mat: Argument {{1, 2}, {3}} at position 1 is not a matrix."],
    );
    reports(
      "BellY[{1,2}]",
      "BellY[{1, 2}]",
      &["BellY::mat: Argument {1, 2} at position 1 is not a matrix."],
    );
    reports(
      "GraphReciprocity[Graph[{1<->2,2->3}]]",
      "GraphReciprocity[Graph[<3>, <2>]]",
      &[
        "GraphReciprocity::supp: Mixed graphs and multigraphs are not supported.",
      ],
    );
    reports(
      "GraphReciprocity[Graph[{1->2,1->2}]]",
      "GraphReciprocity[Graph[<2>, <2>]]",
      &[
        "GraphReciprocity::supp: Mixed graphs and multigraphs are not supported.",
      ],
    );
    reports(
      "LinearModelFit[{1,4,3,6},x,x,Weights->{1,6}]",
      "LinearModelFit[{1, 4, 3, 6}, x, x, Weights -> {1, 6}]",
      &[
        "LinearModelFit::wtsln: The number of weights 2 specified by Weights -> {1, 6} is not the same as the number of data points 4.",
      ],
    );
    reports(
      r#"StringTake["abcd",{a,5}]"#,
      "StringTake[abcd, {a, 5}]",
      &[
        "StringTake::mseqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) or a list of sequence specifications expected at position 2 in StringTake[abcd, {a, 5}].",
      ],
    );
    reports(
      r#"StringTake["abcd",a]"#,
      "StringTake[abcd, a]",
      &[
        "StringTake::mseqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) or a list of sequence specifications expected at position 2 in StringTake[abcd, a].",
      ],
    );
    reports(
      r#"StringTake["abcd",1.5]"#,
      "StringTake[abcd, 1.5]",
      &[
        "StringTake::mseqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) or a list of sequence specifications expected at position 2 in StringTake[abcd, 1.5].",
      ],
    );
    reports(
      r#"StringTake["abcd",{1,2,3,4}]"#,
      "{a, ab, abc, abcd}",
      &[
        "StringTake::ambgsntx: Warning: interpreting list of integers as a list of sequence specifications.",
      ],
    );
    reports(
      r#"StringDrop["abcd",{a,5}]"#,
      "StringDrop[abcd, {a, 5}]",
      &[
        "StringDrop::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in StringDrop[abcd, {a, 5}].",
      ],
    );
    reports(
      r#"StringDrop["abcd",a]"#,
      "StringDrop[abcd, a]",
      &[
        "StringDrop::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in StringDrop[abcd, a].",
      ],
    );
    reports(
      "SetPrecision[1.5,x]",
      "SetPrecision[1.5, x]",
      &[
        "SetPrecision::precbd: Requested precision x is not a machine-sized real number between $MinPrecision and $MaxPrecision.",
      ],
    );
    reports(
      "SetAccuracy[1.5,x]",
      "SetAccuracy[1.5, x]",
      &[
        "SetAccuracy::accbd: Requested accuracy x is not a real number within the allowable range.",
      ],
    );
    reports(
      "NumberFieldDiscriminant[x]",
      "NumberFieldDiscriminant[x]",
      &[
        "NumberFieldDiscriminant::nalg: x is not an explicit algebraic number.",
      ],
    );
    reports(
      "NumberFieldDiscriminant[Pi]",
      "NumberFieldDiscriminant[Pi]",
      &[
        "NumberFieldDiscriminant::nalg: Pi is not an explicit algebraic number.",
      ],
    );
    reports(
      "CellularAutomaton[30,{{1},-1},2]",
      "CellularAutomaton[30, {{1}, -1}, 2]",
      &[
        "CellularAutomaton::bkgdn: The background -1 should be an integer i, 0 <= i <= 1 or a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,{{1},2},2]",
      "CellularAutomaton[30, {{1}, 2}, 2]",
      &[
        "CellularAutomaton::bkgdn: The background 2 should be an integer i, 0 <= i <= 1 or a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,{{3},0},2]",
      "CellularAutomaton[30, {{3}, 0}, 2]",
      &[
        "CellularAutomaton::initn: The initial condition specification {{3}, 0} should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,x,2]",
      "CellularAutomaton[30, x, 2]",
      &[
        "CellularAutomaton::initn: The initial condition specification x should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,{1,0,1},x]",
      "CellularAutomaton[30, {1, 0, 1}, x]",
      &[
        "CellularAutomaton::offg: The offset specification x should be an integer or {offt, offx1, offx2, ... offxk}, where offt is present and k does not exceed 1, the number of spatial dimensions.",
      ],
    );
    reports(
      "CellularAutomaton[-1,{1,0,1},2]",
      "CellularAutomaton[-1, {1, 0, 1}, 2]",
      &[
        "CellularAutomaton::rneg: The specified rule number -1 should be non-negative.",
      ],
    );
    reports(
      "CellularAutomaton[300,{1,0,1},2]",
      "CellularAutomaton[300, {1, 0, 1}, 2]",
      &[
        "CellularAutomaton::rsize: The specified rule number 300 is greater than the largest possible rule number (255).",
      ],
    );
    reports(
      "CellularAutomaton[30,{1,2,1},2]",
      "CellularAutomaton[30, {1, 2, 1}, 2]",
      &[
        "CellularAutomaton::initn: The initial condition specification {1, 2, 1} should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "SparseArray[{0.5->5,3->7},4]",
      "SparseArray[{0.5 -> 5, 3 -> 7}, 4]",
      &[
        "SparseArray::posd: The left-hand side of 0.5 -> 5 in {0.5 -> 5, 3 -> 7} is not a position or a pattern that will match the position of an element in an array with dimensions {4}.",
      ],
    );
    reports(
      "SparseArray[{{1,1}->5,3->7},4]",
      "SparseArray[{{1, 1} -> 5, 3 -> 7}, 4]",
      &[
        "SparseArray::posd: The left-hand side of 3 -> 7 in {{1, 1} -> 5, 3 -> 7} is not a position or a pattern that will match the position of an element in an array with dimensions {4, 4}.",
      ],
    );
    reports(
      "SparseArray[{5->1},4]",
      "SparseArray[{5 -> 1}, 4]",
      &[
        "SparseArray::posd: The left-hand side of 5 -> 1 in {5 -> 1} is not a position or a pattern that will match the position of an element in an array with dimensions {4}.",
      ],
    );
    reports(
      "SparseArray[{0->1},4]",
      "SparseArray[{0 -> 1}, 4]",
      &[
        "SparseArray::posd: The left-hand side of 0 -> 1 in {0 -> 1} is not a position or a pattern that will match the position of an element in an array with dimensions {4}.",
      ],
    );
    reports(
      "SparseArray[{{1,3}->1},{2,2}]",
      "SparseArray[{{1, 3} -> 1}, {2, 2}]",
      &[
        "SparseArray::posd: The left-hand side of {1, 3} -> 1 in {{1, 3} -> 1} is not a position or a pattern that will match the position of an element in an array with dimensions {2, 2}.",
      ],
    );
    reports(
      "SparseArray[{Band[{4,1}]->1},{3,3}]",
      "SparseArray[{Band[{4, 1}] -> 1}, {3, 3}]",
      &[
        "SparseArray::bndstd: The starting position {4, 1} for the band Band[{4, 1}] is not an explicit element position in an array with dimensions {3, 3}.",
      ],
    );
    reports(
      "Delete[-1,x]",
      "Delete[-1, x]",
      &[
        "Delete::pkspec: The expression x cannot be used as a part specification. Use Key[x] instead.",
      ],
    );
    reports(
      "Delete[{1,2},x]",
      "Delete[{1, 2}, x]",
      &[
        "Delete::pkspec: The expression x cannot be used as a part specification. Use Key[x] instead.",
      ],
    );
    reports(
      "Delete[{1,2},1.5]",
      "Delete[{1, 2}, 1.5]",
      &[
        "Delete::pkspec: The expression 1.5 cannot be used as a part specification. Use Key[1.5] instead.",
      ],
    );
    reports(
      "Delete[{1,2},{{1},{x}}]",
      "Delete[{1, 2}, {{1}, {x}}]",
      &[
        "Delete::psl: Position specification x in {1, 2} is not a machine-sized integer or a list of machine-sized integers.",
      ],
    );
    reports(
      "Delete[f,1]",
      "Delete[f, 1]",
      &["Delete::partw: Part 1 of f does not exist."],
    );
    reports(
      "Insert[{1,2},a,x]",
      "Insert[{1, 2}, a, x]",
      &[
        "Insert::psl: Position specification x in Insert[{1, 2}, a, x] is not a machine-sized integer or a list of machine-sized integers.",
      ],
    );
    reports(
      "Insert[{1,2},a,7]",
      "Insert[{1, 2}, a, 7]",
      &["Insert::ins: Cannot insert at position {7} in {1, 2}"],
    );
    reports(
      "Insert[f,a,1]",
      "Insert[f, a, 1]",
      &["Insert::ins: Cannot insert at position {1} in f"],
    );
    reports(
      "GroupOrbits[PermutationGroup[{x}],{1,2,3}]",
      "GroupOrbits[PermutationGroup[{x}], {1, 2, 3}]",
      &["GroupOrbits::perm: x is not a valid permutation."],
    );
    reports(
      "GroupOrder[PermutationGroup[{x}]]",
      "GroupOrder[PermutationGroup[{x}]]",
      &["GroupOrder::perm: x is not a valid permutation."],
    );
    reports(
      "GroupElements[PermutationGroup[{x}]]",
      "GroupElements[PermutationGroup[{x}]]",
      &["GroupElements::perm: x is not a valid permutation."],
    );
    reports(
      "BooleanFunction[0,x]",
      "BooleanFunction[0, x]",
      &[
        "BooleanFunction::bspec: BooleanFunction[0, x] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      r#"BooleanFunction[0," "]"#,
      "BooleanFunction[0,  ]",
      &[
        "BooleanFunction::bspec: BooleanFunction[0,  ] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      "BooleanFunction[1.5,2]",
      "BooleanFunction[1.5, 2]",
      &[
        "BooleanFunction::bspec: BooleanFunction[1.5, 2] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      "BooleanFunction[7,-1]",
      "BooleanFunction[7, -1]",
      &[
        "BooleanFunction::bspec: BooleanFunction[7, -1] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      "BSplineBasis[{2,{0,0,0,-1,1,1}},0,1/2]",
      "BSplineBasis[{2, {0, 0, 0, -1, 1, 1}}, 0, 1/2]",
      &[
        "BSplineBasis::knotsdec: Knot sequence {0, 0, 0, -1, 1, 1} should be a non-decreasing sequence of real numbers.",
      ],
    );
    reports(
      "BSplineBasis[-1,0,1/2]",
      "BSplineBasis[-1, 0, 1/2]",
      &[
        "BSplineBasis::invdeg: Degree -1 should be a non-negative machine-sized integer.",
      ],
    );
    reports(
      "RollPitchYawMatrix[{a,b,c},{8,1,3}]",
      "RollPitchYawMatrix[{a, b, c}, {8, 1, 3}]",
      &["RollPitchYawMatrix::bdir: The axis index 8 should be 1, 2 or 3."],
    );
    reports(
      "EulerMatrix[{a,b,c},{8,1,3}]",
      "EulerMatrix[{a, b, c}, {8, 1, 3}]",
      &["EulerMatrix::bdir: The axis index 8 should be 1, 2 or 3."],
    );
    reports(
      "D[x^2,{Infinity,x,0}]",
      "D[x^2, {Infinity, x, 0}]",
      &[
        "D::dvar: Multiple derivative specifier {Infinity, x, 0} does not have the form {variable, n}, where n is symbolic or a non-negative integer.",
      ],
    );
    reports(
      "D[x^2,{x,1,2}]",
      "D[x^2, {x, 1, 2}]",
      &[
        "D::dvar: Multiple derivative specifier {x, 1, 2} does not have the form {variable, n}, where n is symbolic or a non-negative integer.",
      ],
    );
    reports(
      "D[x^2,{x,-1}]",
      "D[x^2, {x, -1}]",
      &[
        "D::dvar: Multiple derivative specifier {x, -1} does not have the form {variable, n}, where n is symbolic or a non-negative integer.",
      ],
    );
    reports(
      "CellularAutomaton[{777,{3,1}},{{1,3},0},2]",
      "CellularAutomaton[{777, {3, 1}}, {{1, 3}, 0}, 2]",
      &[
        "CellularAutomaton::initn: The initial condition specification {{1, 3}, 0} should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 2.",
      ],
    );
    reports(
      "CellularAutomaton[{777,{3,1}},{{1,2},3},2]",
      "CellularAutomaton[{777, {3, 1}}, {{1, 2}, 3}, 2]",
      &[
        "CellularAutomaton::bkgdn: The background 3 should be an integer i, 0 <= i <= 2 or a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 2.",
      ],
    );
    reports(
      "CellularAutomaton[{777,{3,1}},{{1,2},{0,3}},2]",
      "CellularAutomaton[{777, {3, 1}}, {{1, 2}, {0, 3}}, 2]",
      &[
        "CellularAutomaton::bkgdn: The background {0, 3} should be an integer i, 0 <= i <= 2 or a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 2.",
      ],
    );
    reports(
      "CellularAutomaton[{224,{2,1},{1,1}},{{1,2},{3,4}},2]",
      "CellularAutomaton[{224, {2, 1}, {1, 1}}, {{1, 2}, {3, 4}}, 2]",
      &[
        "CellularAutomaton::initn: The initial condition specification {{1, 2}, {3, 4}} should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 2 array whose elements at level 2 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[{224,{2,1},{1,1}},{{{1}},3},2]",
      "CellularAutomaton[{224, {2, 1}, {1, 1}}, {{{1}}, 3}, 2]",
      &[
        "CellularAutomaton::bkgdn: The background 3 should be an integer i, 0 <= i <= 1 or a nonempty rank 2 array whose elements at level 2 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[{224,{2,1},{1,1}},{1,0,1},2]",
      "CellularAutomaton[{224, {2, 1}, {1, 1}}, {1, 0, 1}, 2]",
      &[
        "CellularAutomaton::initn: The initial condition specification {1, 0, 1} should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 2 array whose elements at level 2 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,{},2]",
      "CellularAutomaton[30, {}, 2]",
      &[
        "CellularAutomaton::initn: The initial condition specification {} should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,{{},0},2]",
      "CellularAutomaton[30, {{}, 0}, 2]",
      &[
        "CellularAutomaton::initn: The initial condition specification {{}, 0} should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,{1,0,x},2]",
      "CellularAutomaton[30, {1, 0, x}, 2]",
      &[
        "CellularAutomaton::initn: The initial condition specification {1, 0, x} should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,{1,0.,1},2]",
      "CellularAutomaton[30, {1, 0., 1}, 2]",
      &[
        "CellularAutomaton::initn: The initial condition specification {1, 0., 1} should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,{{1},x},2]",
      "CellularAutomaton[30, {{1}, x}, 2]",
      &[
        "CellularAutomaton::bkgdn: The background x should be an integer i, 0 <= i <= 1 or a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,{{1},{}},2]",
      "CellularAutomaton[30, {{1}, {}}, 2]",
      &[
        "CellularAutomaton::bkgdn: The background {} should be an integer i, 0 <= i <= 1 or a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,{1,0,1},{2,x}]",
      "CellularAutomaton[30, {1, 0, 1}, {2, x}]",
      &[
        "CellularAutomaton::offxg: The spatial offset specification x for dimension 1 should be x, {x}, {{x}}, {x1, x2} or {x1, x2, dx}, where x, x1, x2 and dx are machine integers and dx is positive.",
      ],
    );
    reports(
      "CellularAutomaton[30,{1,0,1},{{x}}]",
      "CellularAutomaton[30, {1, 0, 1}, {{x}}]",
      &[
        "CellularAutomaton::offtg: Temporal offset specification {x} should be t, {t}, {{t}}, {t1, t2} or {t1, t2, dt}, where t, t1, t2 and dt are machine integers and dt is positive.",
      ],
    );
    reports(
      "CellularAutomaton[30,{1,0,1},-1]",
      "CellularAutomaton[30, {1, 0, 1}, -1]",
      &[
        "CellularAutomaton::offts: The number of steps 0 requested by temporal offset specification -1 must be a positive machine integer.",
      ],
    );
    reports(
      "CellularAutomaton[30,{1,0,1},1.5]",
      "CellularAutomaton[30, {1, 0, 1}, 1.5]",
      &[
        "CellularAutomaton::offg: The offset specification 1.5 should be an integer or {offt, offx1, offx2, ... offxk}, where offt is present and k does not exceed 1, the number of spatial dimensions.",
      ],
    );
    reports(
      "CellularAutomaton[30,{1,0,1},{2,1,1}]",
      "CellularAutomaton[30, {1, 0, 1}, {2, 1, 1}]",
      &[
        "CellularAutomaton::offg: The offset specification {2, 1, 1} should be an integer or {offt, offx1, offx2, ... offxk}, where offt is present and k does not exceed 1, the number of spatial dimensions.",
      ],
    );
    reports(
      "CellularAutomaton[30,{1,2,1}]",
      "CellularAutomaton[30, {1, 2, 1}]",
      &[
        "CellularAutomaton::initn: The initial condition specification {1, 2, 1} should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[30,5]",
      "CellularAutomaton[30, 5]",
      &[
        "CellularAutomaton::initn: The initial condition specification 5 should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[{30,2},{1,2,1},1]",
      "CellularAutomaton[{30, 2}, {1, 2, 1}, 1]",
      &[
        "CellularAutomaton::initn: The initial condition specification {1, 2, 1} should be of the form aspec, {aspec, bspec} or {{{aspec1, off1}, {aspec2, off2},... {aspecn, offn}}, bspec} (n > 0). Each aspec must be a nonempty rank 1 array whose elements at level 1 are integers i in the range 0 <= i <= 1.",
      ],
    );
    reports(
      "CellularAutomaton[{-5,2},{1,0,1},1]",
      "CellularAutomaton[{-5, 2}, {1, 0, 1}, 1]",
      &[
        "CellularAutomaton::rneg: The specified rule number -5 should be non-negative.",
      ],
    );
    reports(
      "CellularAutomaton[{30,1},{1,0,1},1]",
      "CellularAutomaton[{30, 1}, {1, 0, 1}, 1]",
      &[
        "CellularAutomaton::kspec: Since position 1 of rule specification {30, 1} is not a function or rule list, position 2 (if present) must be of the form k, {k, 1} or {k, wts}, where k is a machine integer > 1 and wts is a nonempty array of non-negative machine integers.",
      ],
    );
    reports(
      "CellularAutomaton[{30,x},{1,0,1},1]",
      "CellularAutomaton[{30, x}, {1, 0, 1}, 1]",
      &[
        "CellularAutomaton::kspec: Since position 1 of rule specification {30, x} is not a function or rule list, position 2 (if present) must be of the form k, {k, 1} or {k, wts}, where k is a machine integer > 1 and wts is a nonempty array of non-negative machine integers.",
      ],
    );
    reports(
      "CellularAutomaton[{x,2},{1,0,1},1]",
      "CellularAutomaton[{x, 2}, {1, 0, 1}, 1]",
      &[
        "CellularAutomaton::nocol: Since position 2 of rule specification {x, 2} is not {}, position 1 must be an integer or a pure Boolean function.",
      ],
    );
    reports(
      "CellularAutomaton[x,{1,0,1},1]",
      "CellularAutomaton[x, {1, 0, 1}, 1]",
      &[
        "CellularAutomaton::nspecnl: Rule specification x should be an Integer, a List, a pure Boolean function, a String or an Association.",
      ],
    );
    reports(
      r#"CellularAutomaton["Foo",{1,0,1},1]"#,
      "CellularAutomaton[Foo, {1, 0, 1}, 1]",
      &[
        "CellularAutomaton::nspecnl: Rule specification Foo should be an Integer, a List, a pure Boolean function, a String or an Association.",
      ],
    );
    reports(
      "BooleanFunction[x,2]",
      "BooleanFunction[x, 2]",
      &[
        "BooleanFunction::bspec: BooleanFunction[x, 2] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      "BooleanFunction[x,{a,b}]",
      "BooleanFunction[x, {a, b}]",
      &[
        "BooleanFunction::bspec: BooleanFunction[x, {a, b}] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      "BooleanFunction[{True,False,True},{a}]",
      "BooleanFunction[{True, False, True}, {a}]",
      &[
        "BooleanFunction::bspec: BooleanFunction[{True, False, True}, {a}] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      "BooleanFunction[{1,2},{a}]",
      "BooleanFunction[{1, 2}, {a}]",
      &[
        "BooleanFunction::bspec: BooleanFunction[{1, 2}, {a}] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      r#"BooleanFunction["s",2]"#,
      "BooleanFunction[s, 2]",
      &[
        "BooleanFunction::bspec: BooleanFunction[s, 2] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      "BooleanFunction[{{True,True}->x},{a,b}]",
      "BooleanFunction[{{True, True} -> x}, {a, b}]",
      &[
        "BooleanFunction::bspec: BooleanFunction[{{True, True} -> x}, {a, b}] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      "BooleanFunction[x]",
      "BooleanFunction[x]",
      &[
        "BooleanFunction::bspec: BooleanFunction[x] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      "BooleanFunction[7,2.]",
      "BooleanFunction[7, 2.]",
      &[
        "BooleanFunction::bspec: BooleanFunction[7, 2.] is not a valid BooleanFunction specification.",
      ],
    );
    reports(
      "Sum[n!/2^n,{n,1,Infinity}]",
      "Sum[n!/2^n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[Cos[n],{n,1,Infinity}]",
      "Sum[Cos[n], {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[(-1)^n n,{n,1,Infinity}]",
      "Sum[(-1)^n*n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[(-3)^n,{n,0,Infinity}]",
      "Sum[(-3)^n, {n, 0, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[Sqrt[n],{n,1,Infinity}]",
      "Sum[Sqrt[n], {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[Log[n],{n,1,Infinity}]",
      "Sum[Log[n], {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[1/Log[n],{n,2,Infinity}]",
      "Sum[Log[n]^(-1), {n, 2, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[n/(n+1),{n,1,Infinity}]",
      "Sum[n/(1 + n), {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[E^n,{n,0,Infinity}]",
      "Sum[E^n, {n, 0, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[2^n x,{n,0,Infinity}]",
      "Sum[2^n*x, {n, 0, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[I^n,{n,0,Infinity}]",
      "Sum[I^n, {n, 0, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[(1+I)^n,{n,0,Infinity}]",
      "Sum[(1 + I)^n, {n, 0, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[1,{n,1,Infinity}]",
      "Sum[1, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[-n,{n,1,Infinity}]",
      "Sum[-n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[(-1)^n n/(n+1),{n,1,Infinity}]",
      "Sum[((-1)^n*n)/(1 + n), {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[n Sin[n],{n,1,Infinity}]",
      "Sum[n*Sin[n], {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[2^n n,{n,1,Infinity}]",
      "Sum[2^n*n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[2^n/(n+1),{n,1,Infinity}]",
      "Sum[2^n/(1 + n), {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[-2^n,{n,1,Infinity}]",
      "Sum[-2^n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[2^n-1,{n,1,Infinity}]",
      "Sum[-1 + 2^n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[(3/2)^n,{n,1,Infinity}]",
      "Sum[(3/2)^n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[1.5^n,{n,1,Infinity}]",
      "Sum[1.5^n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[(-1)^n,{n,-Infinity,Infinity}]",
      "Sum[(-1)^n, {n, -Infinity, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[1/n,{n,-Infinity,-1}]",
      "Sum[n^(-1), {n, -Infinity, -1}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[Cos[1/n],{n,1,Infinity}]",
      "Sum[Cos[n^(-1)], {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[HarmonicNumber[n],{n,1,Infinity}]",
      "Sum[HarmonicNumber[n], {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[Fibonacci[n],{n,1,Infinity}]",
      "Sum[Fibonacci[n], {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[Binomial[2n,n],{n,1,Infinity}]",
      "Sum[Binomial[2*n, n], {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[2^k,{k,j,Infinity}]",
      "Sum[2^k, {k, j, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Product[n,{n,1,Infinity}]",
      "Product[n, {n, 1, Infinity}]",
      &["Product::div: Product does not converge."],
    );
    reports(
      "Product[2^n,{n,1,Infinity}]",
      "Product[2^n, {n, 1, Infinity}]",
      &["Product::div: Product does not converge."],
    );
    reports(
      "Refine[x,1>2&&y>0]",
      "x",
      &["Refine::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "Refine[x,x!=x]",
      "x",
      &["Refine::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "Refine[Sqrt[x^2],x<0&&x>0]",
      "Sqrt[x^2]",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x < 0 && x > 0 encountered.",
      ],
    );
    reports(
      "Refine[Abs[x],x>2&&x<1&&y>0]",
      "Abs[x]",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x > 2 && x < 1 && y > 0 encountered.",
      ],
    );
    reports(
      "Refine[x,x==1&&x==2]",
      "x",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x == 1 && x == 2 encountered.",
      ],
    );
    reports(
      "Refine[x,x>0&&y>0&&x+y<0]",
      "x",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x > 0 && y > 0 && x + y < 0 encountered.",
      ],
    );
    reports(
      "Refine[x>0,x>1&&x<0]",
      "x > 0",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "FullSimplify[x,x>1&&x<0]",
      "x",
      &[
        "FullSimplify::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "FullSimplify[x,False]",
      "x",
      &[
        "FullSimplify::fas: Warning: one or more assumptions evaluated to False.",
      ],
    );
    reports(
      "Assuming[False,Refine[x]]",
      "x",
      &[
        "$Assumptions::fas: Warning: one or more assumptions evaluated to False.",
      ],
    );
    reports(
      "Assuming[x>1&&x<0,Simplify[x]]",
      "x",
      &[
        "$Assumptions::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "Integrate[1/x,{x,a,b},Assumptions->a>1&&a<0]",
      "Integrate[x^(-1), {x, a, b}, Assumptions -> a > 1 && a < 0]",
      &[
        "Integrate::cas: Warning: contradictory assumption(s) a > 1 && a < 0 encountered.",
      ],
    );
    reports(
      "Refine[x,2]",
      "x",
      &["Refine::bass: 2 is not a well-formed assumption."],
    );
    reports(
      "Refine[(x+1)^2-x^2,x>1&&x<0]",
      "-x^2 + (1 + x)^2",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "Simplify[(x+1)^2-x^2,x>1&&x<0]",
      "1 + 2*x",
      &[
        "Simplify::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "Simplify[Sqrt[x^2],x>1&&x<0]",
      "x",
      &[
        "Simplify::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "Refine[Sqrt[x^2],{x>1,x<0}]",
      "Sqrt[x^2]",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "Refine[Sqrt[x^2],{x>1,False}]",
      "Sqrt[x^2]",
      &["Refine::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "Assuming[x>1&&x<0,Simplify[Sqrt[x^2]]]",
      "x",
      &[
        "$Assumptions::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "Assuming[x>1,Simplify[Sqrt[x^2],x<0]]",
      "x",
      &[
        "Simplify::cas: Warning: contradictory assumption(s) x < 0 && x > 1 encountered.",
      ],
    );
    reports(
      "Assuming[x>1,Refine[Sqrt[x^2],x<0]]",
      "Sqrt[x^2]",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x < 0 && x > 1 encountered.",
      ],
    );
    reports(
      "Assuming[x>1&&x<0,Refine[Sqrt[y^2],y>0]]",
      "Sqrt[y^2]",
      &[
        "$Assumptions::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
        "Refine::cas: Warning: contradictory assumption(s) y > 0 && x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "Simplify[Sqrt[x^2],Assumptions->x>1&&x<0]",
      "x",
      &[
        "Simplify::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "Refine[Sqrt[x^2],Assumptions->x>1&&x<0]",
      "Sqrt[x^2]",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "FunctionExpand[Sqrt[x^2],x>1&&x<0]",
      "Sqrt[x^2]",
      &[
        "FunctionExpand::cas: Warning: contradictory assumption(s) x > 1 && x < 0 encountered.",
      ],
    );
    reports(
      "Limit[x a,x->Infinity,Assumptions->a>1&&a<0]",
      "Limit[a*x, x -> Infinity, Assumptions -> a > 1 && a < 0]",
      &[
        "Limit::cas: Warning: contradictory assumption(s) a > 1 && a < 0 encountered.",
      ],
    );
    reports(
      "Refine[Sqrt[x^2],x>0&&x!=x]",
      "Sqrt[x^2]",
      &["Refine::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "Refine[Sqrt[x^2],Mod[x,2]==0&&Mod[x,2]==1]",
      "Sqrt[x^2]",
      &[
        "Refine::cas: Warning: contradictory assumption(s) Mod[x, 2] == 0 && Mod[x, 2] == 1 encountered.",
      ],
    );
    reports(
      "Refine[Sqrt[x^2],f[x]>2&&f[x]<1]",
      "Sqrt[x^2]",
      &[
        "Refine::cas: Warning: contradictory assumption(s) f[x] > 2 && f[x] < 1 encountered.",
      ],
    );
    reports(
      "Refine[Sqrt[x^2],Not[x==x]]",
      "Sqrt[x^2]",
      &["Refine::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "Sum[HarmonicNumber[n]/n,{n,1,Infinity}]",
      "Sum[HarmonicNumber[n]/n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[2^n,{n,-Infinity,Infinity}]",
      "Sum[2^n, {n, -Infinity, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[n,{n,-Infinity,Infinity}]",
      "Sum[n, {n, -Infinity, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[a 2^n,{n,1,Infinity}]",
      "Sum[2^n*a, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[f[2] 2^n,{n,1,Infinity}]",
      "Sum[2^n*f[2], {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[2^n+x,{n,1,Infinity}]",
      "Sum[2^n + x, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[(2 I)^n,{n,0,Infinity}]",
      "Sum[(2*I)^n, {n, 0, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[E^(I n),{n,0,Infinity}]",
      "Sum[E^(I*n), {n, 0, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[E^(I n Pi/3),{n,0,Infinity}]",
      "Sum[E^(I/3*n*Pi), {n, 0, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[(-1)^n (n+1)/n,{n,1,Infinity}]",
      "Sum[((-1)^n*(1 + n))/n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[Zeta[n],{n,2,Infinity}]",
      "Sum[Zeta[n], {n, 2, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[Cosh[n],{n,1,Infinity}]",
      "Sum[Cosh[n], {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[(1+1/n)^n,{n,1,Infinity}]",
      "Sum[(1 + n^(-1))^n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[n^n,{n,1,Infinity}]",
      "Sum[n^n, {n, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[n^2,{n,1,Infinity,2}]",
      "Sum[n^2, {n, 1, Infinity, 2}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[1/n,{n,1,Infinity,2}]",
      "Sum[n^(-1), {n, 1, Infinity, 2}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[2^n,{n,1,Infinity},{m,1,2}]",
      "Sum[2^n, {n, 1, Infinity}, {m, 1, 2}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Sum[1/(m n),{n,1,Infinity},{m,1,Infinity}]",
      "Sum[1/(m*n), {n, 1, Infinity}, {m, 1, Infinity}]",
      &["Sum::div: Sum does not converge."],
    );
    reports(
      "Refine[x,x>1&&y>1&&z>x+y&&z<2]",
      "x",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x > 1 && y > 1 && z > x + y && z < 2 encountered.",
      ],
    );
    reports(
      "Refine[x,x>y&&y>x]",
      "x",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x > y && y > x encountered.",
      ],
    );
    reports(
      "Refine[x,x>y&&y>z&&z>x]",
      "x",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x > y && y > z && z > x encountered.",
      ],
    );
    reports(
      "Refine[x,!x>0&&x>0]",
      "x",
      &[
        "Refine::cas: Warning: contradictory assumption(s) x <= 0 && x > 0 encountered.",
      ],
    );
    reports(
      "Refine[x,(x>1||x>2)&&x<0]",
      "x",
      &[
        "Refine::cas: Warning: contradictory assumption(s) (x > 1 || x > 2) && x < 0 encountered.",
      ],
    );
    reports(
      "Refine[x,Abs[x]<0]",
      "x",
      &[
        "Refine::cas: Warning: contradictory assumption(s) Abs[x] < 0 encountered.",
      ],
    );
    reports(
      "Refine[x,Sqrt[x]<0]",
      "x",
      &[
        "Refine::cas: Warning: contradictory assumption(s) Sqrt[x] < 0 encountered.",
      ],
    );
    reports(
      "Refine[x,0<x<1&&x>2]",
      "x",
      &[
        "Refine::cas: Warning: contradictory assumption(s) 0 < x < 1 && x > 2 encountered.",
      ],
    );
    reports(
      "RankedMax[{1,2,3},4]",
      "RankedMax[{1, 2, 3}, 4]",
      &["RankedMax::rank: The rank 4 is not an integer between 1 and 3."],
    );
    reports(
      r#"StringReplace["hello","l"->"x",-1]"#,
      "StringReplace[hello, l -> x, -1]",
      &[
        "StringReplace::innf: Non-negative integer or Infinity expected at position 3 in StringReplace[hello, l -> x, -1].",
      ],
    );
    reports(
      r#"StringCases["hello","l",x]"#,
      "StringCases[hello, l, x]",
      &[
        "StringCases::innf: Non-negative integer or Infinity expected at position 3 in StringCases[hello, l, x].",
      ],
    );
    reports(
      r#"StringCases["hello","l",1.5]"#,
      "StringCases[hello, l, 1.5]",
      &[
        "StringCases::innf: Non-negative integer or Infinity expected at position 3 in StringCases[hello, l, 1.5].",
      ],
    );
    reports(
      "PDF[WeibullDistribution[3],1]",
      "PDF[WeibullDistribution[3], 1]",
      &[
        "WeibullDistribution::argtu: WeibullDistribution called with 1 argument; 2 or 3 arguments are expected.",
      ],
    );
    reports(
      "PDF[SinghMaddalaDistribution[3,2,3,1],2]",
      "PDF[SinghMaddalaDistribution[3, 2, 3, 1], 2]",
      &[
        "SinghMaddalaDistribution::argrx: SinghMaddalaDistribution called with 4 arguments; 3 arguments are expected.",
      ],
    );
    reports(
      "PDF[FRatioDistribution[5],3]",
      "PDF[FRatioDistribution[5], 3]",
      &[
        "FRatioDistribution::argr: FRatioDistribution called with 1 argument; 2 arguments are expected.",
      ],
    );
    reports(
      "Mean[NormalDistribution[1,2,3]]",
      "Mean[NormalDistribution[1, 2, 3]]",
      &[
        "NormalDistribution::argrx: NormalDistribution called with 3 arguments; 2 arguments are expected.",
      ],
    );
    reports(
      "Quotient[n,0]",
      "ComplexInfinity",
      &["Quotient::infy: Infinite expression Quotient[n, 0] encountered."],
    );
    reports(
      "Mod[n,0]",
      "Indeterminate",
      &["Mod::indet: Indeterminate expression Mod[n, 0] encountered."],
    );
    reports(
      "Quantile[{1,2,3},2]",
      "Quantile[{1, 2, 3}, 2]",
      &[
        "Quantile::nquan: The Quantile specification 2 should be a number or a list of numbers between 0 and 1.",
      ],
    );
    reports(
      "Quantile[{1,2,3},-1]",
      "Quantile[{1, 2, 3}, -1]",
      &[
        "Quantile::nquan: The Quantile specification -1 should be a number or a list of numbers between 0 and 1.",
      ],
    );
    reports(
      "RankedMax[{1,2,3},0]",
      "RankedMax[{1, 2, 3}, 0]",
      &[
        "RankedMax::intnz: Nonzero integer expected at position RankedMax[{1, 2, 3}, 0] in 2.",
      ],
    );
    reports(
      "RankedMin[{1,2,3},4]",
      "RankedMin[{1, 2, 3}, 4]",
      &["RankedMin::rank: The rank 4 is not an integer between 1 and 3."],
    );
    reports(
      "RankedMax[{},1]",
      "RankedMax[{}, 1]",
      &["RankedMax::rank: The rank 1 is not an integer between 1 and 0."],
    );
    reports(
      "RankedMin[{1,I},1]",
      "Min[{1, I}]",
      &["Min::nord: Invalid comparison with {1, I} attempted."],
    );
    reports(
      r#"StringSplit["a:b:c",":",0]"#,
      "StringSplit[a:b:c, :, 0]",
      &[
        "StringSplit::slen: Positive integer, All or Automatic expected at position 3 in StringSplit[a:b:c, :, 0].",
      ],
    );
    reports(
      r#"StringSplit["a:b:c",":",-1]"#,
      "StringSplit[a:b:c, :, -1]",
      &[
        "StringSplit::slen: Positive integer, All or Automatic expected at position 3 in StringSplit[a:b:c, :, -1].",
      ],
    );
    reports(
      r#"StringSplit["a:b:c",":",x]"#,
      "StringSplit[a:b:c, :, x]",
      &[
        "StringSplit::slen: Positive integer, All or Automatic expected at position 3 in StringSplit[a:b:c, :, x].",
      ],
    );
    reports(
      r#"StringReplace[{"hello","al"},"l"->"x",x]"#,
      "StringReplace[{hello, al}, l -> x, x]",
      &[
        "StringReplace::innf: Non-negative integer or Infinity expected at position 3 in StringReplace[{hello, al}, l -> x, x].",
      ],
    );
    reports(
      r#"StringCases["hello","l",-1]"#,
      "StringCases[hello, l, -1]",
      &[
        "StringCases::innf: Non-negative integer or Infinity expected at position 3 in StringCases[hello, l, -1].",
      ],
    );
    reports(
      r#"StringCases[{"hello"},"l",x]"#,
      "StringCases[{hello}, l, x]",
      &[
        "StringCases::innf: Non-negative integer or Infinity expected at position 3 in StringCases[{hello}, l, x].",
      ],
    );
    reports(
      r#"StringPosition["hello","l",x]"#,
      "StringPosition[hello, l, x]",
      &[
        "StringPosition::innf: Non-negative integer or Infinity expected at position 3 in StringPosition[hello, l, x].",
      ],
    );
    reports(
      r#"StringPosition["hello","l",-1]"#,
      "StringPosition[hello, l, -1]",
      &[
        "StringPosition::innf: Non-negative integer or Infinity expected at position 3 in StringPosition[hello, l, -1].",
      ],
    );
    reports(
      r#"StringCount["hello","l",x]"#,
      "StringCount[hello, l, x]",
      &[
        "StringCount::innf: Non-negative integer or Infinity expected at position 3 in StringCount[hello, l, x].",
      ],
    );
    reports(
      "Diagonal[{{1,2},{3,4}},x]",
      "Diagonal[{{1, 2}, {3, 4}}, x]",
      &[
        "Diagonal::intm: Machine-sized integer expected at position 2 in Diagonal[{{1, 2}, {3, 4}}, x].",
      ],
    );
    reports(
      "ArcCurvature[{1,2},t]",
      "ArcCurvature[{1, 2}, t]",
      &["ArcCurvature::sing: Input curve {1, 2} is singular."],
    );
    reports(
      "FrenetSerretSystem[{1,2},t]",
      "FrenetSerretSystem[{1, 2}, t]",
      &["FrenetSerretSystem::sing: Input curve {1, 2} is singular."],
    );
    reports(
      "PDF[NormalDistribution[1,2,3],x]",
      "PDF[NormalDistribution[1, 2, 3], x]",
      &[
        "NormalDistribution::argrx: NormalDistribution called with 3 arguments; 2 arguments are expected.",
      ],
    );
    reports(
      "CDF[ExponentialDistribution[],x]",
      "CDF[ExponentialDistribution[], x]",
      &[
        "ExponentialDistribution::argx: ExponentialDistribution called with 0 arguments; 1 argument is expected.",
      ],
    );
    reports(
      "Mean[ExponentialDistribution[1,2]]",
      "Mean[ExponentialDistribution[1, 2]]",
      &[
        "ExponentialDistribution::argx: ExponentialDistribution called with 2 arguments; 1 argument is expected.",
      ],
    );
    reports(
      "Moment[ExponentialDistribution[1,2],2]",
      "Moment[ExponentialDistribution[1, 2], 2]",
      &[
        "ExponentialDistribution::argx: ExponentialDistribution called with 2 arguments; 1 argument is expected.",
      ],
    );
    reports(
      "Quantile[GammaDistribution[1],1/2]",
      "Quantile[GammaDistribution[1], 1/2]",
      &[
        "GammaDistribution::argbu: GammaDistribution called with 1 argument; between 2 and 4 arguments are expected.",
      ],
    );
    reports(
      "Expectation[x,Distributed[x,NormalDistribution[1,2,3]]]",
      "Expectation[x, Distributed[x, NormalDistribution[1, 2, 3]]]",
      &[
        "NormalDistribution::argrx: NormalDistribution called with 3 arguments; 2 arguments are expected.",
      ],
    );
    reports(
      "Quotient[n,0,x]",
      "ComplexInfinity",
      &["Quotient::infy: Infinite expression Quotient[n, 0, x] encountered."],
    );
    reports(
      "Quotient[3,0,x]",
      "ComplexInfinity",
      &["Quotient::infy: Infinite expression Quotient[3, 0, x] encountered."],
    );
    reports(
      "Quotient[Pi,0,1]",
      "ComplexInfinity",
      &["Quotient::infy: Infinite expression Quotient[Pi, 0, 1] encountered."],
    );
  }

  // Functions of inverse functions, TrigFactor, infinite products, geometric
  // sums, conditions of Reduce and invalid graph arguments.
  #[test]
  fn closed_forms_of_inverse_functions_and_graph_arguments() {
    for (input, expected) in [
      ("BellY[7,1,{x1,x2}]", "0"),
      ("BellY[4,2,{x1,x2}]", "3*x2^2"),
      ("BellY[4,2,{x1,x2,x3}]", "3*x2^2 + 4*x1*x3"),
      ("BellY[5,3,{x1}]", "0"),
      ("BellY[3,3,{x1}]", "x1^3"),
      ("Cos[ArcCot[3/5]]", "3/Sqrt[34]"),
      ("Sin[ArcCot[3/5]]", "5/Sqrt[34]"),
      ("Tan[ArcCot[3/5]]", "5/3"),
      ("Cos[ArcCot[x]]", "1/Sqrt[1 + x^(-2)]"),
      ("Sin[ArcCot[x]]", "1/(Sqrt[1 + x^(-2)]*x)"),
      ("Cos[ArcCot[-3/5]]", "3/Sqrt[34]"),
      ("Cos[ArcCsc[2y]]", "Sqrt[1 - 1/(4*y^2)]"),
      ("Cos[ArcCsc[3]]", "(2*Sqrt[2])/3"),
      ("Sin[ArcSec[3]]", "(2*Sqrt[2])/3"),
      ("Sin[ArcSec[2y]]", "Sqrt[1 - 1/(4*y^2)]"),
      ("Tan[ArcCsc[y]]", "1/(Sqrt[1 - y^(-2)]*y)"),
      ("Tan[ArcSec[y]]", "Sqrt[1 - y^(-2)]*y"),
      ("Cot[ArcSec[y]]", "1/(Sqrt[1 - y^(-2)]*y)"),
      ("Cot[ArcSin[y]]", "Sqrt[1 - y^2]/y"),
      ("Cos[ArcCot[2y]]", "1/Sqrt[1 + 1/(4*y^2)]"),
      ("Sec[ArcCot[y]]", "Sqrt[1 + y^(-2)]"),
      ("Csc[ArcSec[y]]", "1/Sqrt[1 - y^(-2)]"),
      ("Reduce[(x-1) y==8,y]", "-1 + x != 0 && y == 8/(-1 + x)"),
      ("Reduce[(x-1) y==8,{x,y}]", "-1 + x != 0 && y == 8/(-1 + x)"),
      (
        "Reduce[a y==b,y]",
        "(b == 0 && a == 0) || (a != 0 && y == b/a)",
      ),
      ("Product[x^n/n!,{n,12,Infinity}]", "0"),
      ("Product[1/n!,{n,1,Infinity}]", "0"),
      ("Product[x^n/n!,{n,1,Infinity}]", "0"),
      ("Product[2^n/n!,{n,1,Infinity}]", "0"),
      ("Together[(1+a)^12,Modulus->3]", "(1 + a)^12"),
      (
        "Together[1/(1+a)+1/(2+a),Modulus->3]",
        "(2*a)/((1 + a)*(2 + a))",
      ),
      ("Together[(1+a)^4,Modulus->3]", "(1 + a)^4"),
      (
        "Series[ArcCoth[x],x->Infinity]",
        "SeriesData[x, Infinity, {1}, 1, 3, 1]",
      ),
      (
        "Series[ArcCoth[x],{x,Infinity,4}]",
        "SeriesData[x, Infinity, {1, 0, 1/3}, 1, 5, 1]",
      ),
      (
        "Series[ArcTan[x],x->Infinity]",
        "SeriesData[x, Infinity, {Pi/2}, 0, 1, 1]",
      ),
      (
        "Series[ArcCot[x],{x,Infinity,4}]",
        "SeriesData[x, Infinity, {1, 0, -1/3}, 1, 5, 1]",
      ),
      (
        "Series[ArcCsc[x],{x,Infinity,4}]",
        "SeriesData[x, Infinity, {1, 0, 1/6}, 1, 5, 1]",
      ),
      (
        "Series[ArcSec[x],{x,Infinity,4}]",
        "SeriesData[x, Infinity, {Pi/2, -1, 0, -1/6}, 0, 5, 1]",
      ),
      (
        "Series[ArcSinh[1/x],{x,Infinity,4}]",
        "SeriesData[x, Infinity, {1, 0, -1/6}, 1, 5, 1]",
      ),
      ("Dt[Sin[2 I],x]", "0"),
      ("Dt[I,x]", "0"),
      ("Dt[I x,x]", "I"),
      ("Dt[2+3I]", "0"),
      ("Dt[a I,x]", "I*Dt[a, x]"),
      ("Dt[Exp[I x],x]", "I*E^(I*x)"),
      (
        "LerchPhi[1,3,a]",
        "Zeta[3, a, IncludeSingularTerm -> False]",
      ),
      ("LerchPhi[1,s,a]", "LerchPhi[1, s, a]"),
      ("LerchPhi[1,3,2]", "-1 + Zeta[3]"),
      (
        "LerchPhi[-1,3,a]",
        "Zeta[3, a/2, IncludeSingularTerm -> False]/8 - Zeta[3, (1 + a)/2, IncludeSingularTerm -> False]/8",
      ),
      ("LerchPhi[z,1,1]", "-(Log[1 - z]/z)"),
      (
        "Integrate[Exp[a x^3],x]",
        "-1/3*(x*Gamma[1/3, -(a*x^3)])/(-(a*x^3))^(1/3)",
      ),
      (
        "Integrate[Exp[a x^2],x]",
        "(Sqrt[Pi]*Erfi[Sqrt[a]*x])/(2*Sqrt[a])",
      ),
      (
        "Integrate[Exp[-a x^4],x]",
        "-1/4*(x*Gamma[1/4, a*x^4])/(a*x^4)^(1/4)",
      ),
      (
        "Integrate[Exp[2 x^3],x]",
        "-1/3*(x*Gamma[1/3, -2*x^3])/(2^(1/3)*(-x^3)^(1/3))",
      ),
      (
        "Integrate[Exp[a x^n],x]",
        "-((x*Gamma[n^(-1), -(a*x^n)])/(n*(-(a*x^n))^n^(-1)))",
      ),
      (
        "Integrate[x Exp[a x^3],x]",
        "-1/3*(x^2*Gamma[2/3, -(a*x^3)])/(-(a*x^3))^(2/3)",
      ),
      ("FourierTransform[1,t,2]", "FourierTransform[1, t, 2]"),
      (
        "FourierTransform[t,t,w]",
        "-I*Sqrt[2*Pi]*Derivative[1][DiracDelta][w]",
      ),
      ("TrigFactor[-1-Cos[x]]", "-2*Cos[x/2]^2"),
      ("TrigFactor[1+Cos[x]]", "2*Cos[x/2]^2"),
      ("TrigFactor[1-Cos[x]]", "2*Sin[x/2]^2"),
      ("TrigFactor[Cos[x]-1]", "-2*Sin[x/2]^2"),
      ("TrigFactor[-1-Sin[x]]", "-2*Sin[Pi/4 + x/2]^2"),
      ("TrigFactor[1+Sin[x]]", "2*Sin[Pi/4 + x/2]^2"),
      ("TrigFactor[2+2Cos[x]]", "4*Cos[x/2]^2"),
      ("TrigFactor[1+Cos[2x]]", "2*Cos[x]^2"),
      (
        "Sum[a^(k n),{n,2/3,Infinity,10}]",
        "-(a^((2*k)/3)/(-1 + a^(10*k)))",
      ),
      ("Sum[a^n,{n,0,Infinity,2}]", "(1 - a^2)^(-1)"),
      ("Sum[a^n,{n,1,Infinity,3}]", "a/(1 - a^3)"),
      ("Sum[2^-n,{n,0,Infinity,2}]", "4/3"),
      ("Sum[1/n^2,{n,1,Infinity,2}]", "Pi^2/8"),
      (
        "Apart[c (1/(a-I x)+1/(a+I x))]",
        "(-I*c)/(-I*a + x) + (I*c)/(I*a + x)",
      ),
      (
        "Apart[c (1/(a-I x)+1/(a+I x)),x]",
        "(-I*c)/(-I*a + x) + (I*c)/(I*a + x)",
      ),
      ("Apart[1/(1+x^2)]", "(1 + x^2)^(-1)"),
      ("Apart[2a/(a^2+x^2),x]", "(2*a)/(a^2 + x^2)"),
      ("ArcCos[Cos[-I]]", "I"),
      ("ArcCos[Cosh[1]]", "I"),
      ("ArcCos[Cosh[2]]", "2*I"),
      ("ArcCos[Cosh[x]]", "ArcCos[Cosh[x]]"),
      ("ArcSin[I Sinh[1]]", "I"),
      ("ArcTan[I Tanh[1]]", "I"),
      ("ArcSinh[Sinh[2]]", "2"),
      ("ArcCosh[Cosh[-2]]", "2"),
      ("ArcTanh[Tanh[2]]", "2"),
      ("ArcSin[Sin[2 I]]", "2*I"),
      ("ArcTan[Tan[I]]", "I"),
      ("Cot[Interval[{0,2Pi}]]", "Interval[{-Infinity, Infinity}]"),
      ("Cot[Interval[{1,2}]]", "Interval[{Cot[2], Cot[1]}]"),
      (
        "Cot[Interval[{1,4}]]",
        "Interval[{-Infinity, Cot[1]}, {Cot[4], Infinity}]",
      ),
      ("Tan[Interval[{0,2Pi}]]", "Interval[{-Infinity, Infinity}]"),
      (
        "Tan[Interval[{1,2}]]",
        "Interval[{-Infinity, Tan[2]}, {Tan[1], Infinity}]",
      ),
      ("Sec[Interval[{0,1}]]", "Interval[{1, Sec[1]}]"),
      (
        "Sec[Interval[{0,2Pi}]]",
        "Interval[{-Infinity, -1}, {1, Infinity}]",
      ),
      ("Csc[Interval[{1,2}]]", "Interval[{1, Csc[1]}]"),
      ("Csc[Interval[{0,1}]]", "Interval[{Csc[1], Infinity}]"),
      ("Coth[Interval[{1,2}]]", "Interval[{Coth[2], Coth[1]}]"),
      (
        "Coth[Interval[{-1,2}]]",
        "Interval[{-Infinity, -Coth[1]}, {Coth[2], Infinity}]",
      ),
      ("Csch[Interval[{1,2}]]", "Interval[{Csch[2], Csch[1]}]"),
      ("Sech[Interval[{-1,2}]]", "Interval[{Sech[2], 1}]"),
      ("MannWhitneyTest[{{1,3,3},{1,2,3,4}}]", "0.8571428571428571"),
      ("MannWhitneyTest[{{1,2,3},{1,2,3}}]", "0.7"),
      ("MannWhitneyTest[{{1,2,3},{4,5,6}}]", "0."),
      ("MannWhitneyTest[{{1,2,2},{2,3,4}}]", "0.1"),
      ("MannWhitneyTest[{{1,5,6},{2,3,4,8}}]", "0.8571428571428571"),
      (
        "MannWhitneyTest[{{1,1,2},{2,2,5,7}}]",
        "0.05714285714285714",
      ),
      ("MannWhitneyTest[{{1,2},{3,4}}]", "0."),
      ("MultiplicativeOrder[2,9,2]", "1"),
      ("MultiplicativeOrder[2,9,{2,4}]", "1"),
      ("MultiplicativeOrder[2,9,3]", "MultiplicativeOrder[2, 9, 3]"),
      ("MultiplicativeOrder[2,9,5]", "5"),
      ("DirectedInfinity[I]^2", "-Infinity"),
      ("DirectedInfinity[I]^-1", "0"),
      ("DirectedInfinity[1+I]^2", "DirectedInfinity[I]"),
      ("DiscreteConvolve[1,1,n,m]", "DiscreteConvolve[1, 1, n, m]"),
      ("NearestTo[3][{1,5,8},2]", "NearestTo[3][{1, 5, 8}, 2]"),
      ("NearestTo[3,2][{1,5,8}]", "{1, 5}"),
      ("NearestTo[3][{1,5,8}]", "{1, 5}"),
      (r#"Total[NumericArray[{1,2},"UnsignedInteger8"]]"#, "3"),
      ("Function[x,x,Listable][{1,2}]", "{1, 2}"),
      ("GraphQ[Graph[{1->2},100]]", "False"),
      ("GraphQ[Graph[{1,2},{1->2,-1}]]", "False"),
      ("GraphQ[Graph[{2,2},{1<->2}]]", "True"),
      ("VertexList[Graph[{2,2},{1<->1,1<->2}]]", "{2, 1}"),
      (
        r#"MannWhitneyTest[{{1,3,3},{1,2,3,4}},0,AlternativeHypothesis->"Less"]"#,
        "0.42857142857142855",
      ),
      (
        r#"MannWhitneyTest[{{1,3,3},{1,2,3,4}},0,AlternativeHypothesis->"Greater"]"#,
        "0.42857142857142855",
      ),
      (
        r#"MannWhitneyTest[{{1,5,6},{2,3,4,8}},0,AlternativeHypothesis->"Less"]"#,
        "0.42857142857142855",
      ),
      (
        r#"MannWhitneyTest[{{1,5,6},{2,3,4,5}},0,AlternativeHypothesis->"Greater"]"#,
        "0.2",
      ),
      ("MannWhitneyTest[{{1,5,6,7},{2,3,4,5}}]", "0.2"),
      ("Cosh[ArcSech[x]]", "x^(-1)"),
      ("Sinh[ArcSech[x]]", "(Sqrt[(1 - x)/(1 + x)]*(1 + x))/x"),
      ("Sinh[ArcCsch[x]]", "x^(-1)"),
      ("Cosh[ArcCsch[x]]", "Sqrt[1 + x^(-2)]"),
      ("Tanh[ArcCoth[x]]", "x^(-1)"),
      ("Sinh[ArcCoth[x]]", "1/(Sqrt[1 - x^(-2)]*x)"),
      ("Cosh[ArcCoth[x]]", "1/Sqrt[1 - x^(-2)]"),
      ("Tanh[ArcSech[x]]", "Sqrt[(1 - x)/(1 + x)]*(1 + x)"),
      ("Coth[ArcCsch[x]]", "Sqrt[1 + x^(-2)]*x"),
      ("Sinh[ArcTanh[x]]", "x/Sqrt[1 - x^2]"),
      ("Sinh[ArcCosh[x]]", "Sqrt[(-1 + x)/(1 + x)]*(1 + x)"),
      ("Cosh[ArcCoth[3]]", "3/(2*Sqrt[2])"),
      ("Sin[ArcCot[2]]", "1/Sqrt[5]"),
      ("Sin[2 ArcCot[x]]", "Sin[2*ArcCot[x]]"),
      ("Product[1/n,{n,1,Infinity}]", "0"),
      ("Product[1/n^2,{n,1,Infinity}]", "0"),
      ("Product[x/n,{n,1,Infinity}]", "0"),
      ("Product[1/(n^2+1),{n,1,Infinity}]", "0"),
      ("Product[1/2,{n,1,Infinity}]", "0"),
      ("Product[2^-n,{n,1,Infinity}]", "0"),
      (
        "Product[x^n,{n,1,Infinity}]",
        "Product[x^n, {n, 1, Infinity}]",
      ),
      ("Product[1/(2n)!,{n,1,Infinity}]", "0"),
      ("Product[1/n!,{n,m,Infinity}]", "0"),
      ("Product[n/(n+1),{n,1,Infinity}]", "0"),
      ("Product[3^n/n!,{n,0,Infinity}]", "0"),
      ("Product[1/2+1/n,{n,1,Infinity}]", "0"),
      ("Product[E^-n,{n,1,Infinity}]", "0"),
      ("ArcCos[Cosh[1/2]]", "I/2"),
      ("ArcCos[-Cosh[1]]", "-I + Pi"),
      ("ArcCos[Cosh[Sqrt[2]]]", "I*Sqrt[2]"),
      ("ArcCosh[Cosh[1/2]]", "1/2"),
      ("ArcCosh[Cosh[x]]", "ArcCosh[Cosh[x]]"),
      ("ArcSec[Sech[1]]", "I"),
      ("ArcSech[Sech[2]]", "2"),
      ("ArcCosh[Cos[1]]", "I"),
      ("ArcCosh[Cos[5]]", "-5*I + (2*I)*Pi"),
      ("ArcCosh[-Cosh[2]]", "2 + I*Pi"),
      ("TrigFactor[-2-2Sin[x]]", "-4*Sin[Pi/4 + x/2]^2"),
      ("TrigFactor[a+a Cos[x]]", "2*a*Cos[x/2]^2"),
      ("TrigFactor[-1+Sin[x]]", "-2*Sin[Pi/4 - x/2]^2"),
      ("TrigFactor[3-3Cos[2x]]", "6*Sin[x]^2"),
      ("TrigFactor[-Sin[x]-Cos[x]]", "-(Sqrt[2]*Sin[Pi/4 + x])"),
      ("TrigFactor[2Sin[x]+2Cos[x]]", "2*Sqrt[2]*Sin[Pi/4 + x]"),
      ("TrigFactor[(1+Cos[x])/2]", "Cos[x/2]^2"),
      (
        "TrigFactor[-Sin[x]^2+Cos[x]^2]",
        "2*Sin[Pi/4 - x]*Sin[Pi/4 + x]",
      ),
      ("TrigFactor[-1-Cos[2x]]", "-2*Cos[x]^2"),
      ("TrigFactor[-1-Cos[3x+y]]", "-2*Cos[(3*x)/2 + y/2]^2"),
      (
        "Integrate[x^2 Exp[a x^5],x]",
        "-1/5*(x^3*Gamma[3/5, -(a*x^5)])/(-(a*x^5))^(3/5)",
      ),
      (
        "Integrate[Exp[x^3],x]",
        "-1/3*(x*Gamma[1/3, -x^3])/(-x^3)^(1/3)",
      ),
      (
        "Integrate[Exp[-x^3],x]",
        "-1/3*(x*Gamma[1/3, x^3])/(x^3)^(1/3)",
      ),
      (
        "Integrate[Exp[-2x^4],x]",
        "-1/4*(x*Gamma[1/4, 2*x^4])/(2^(1/4)*(x^4)^(1/4))",
      ),
      (
        "Integrate[Exp[-a x^3],x]",
        "-1/3*(x*Gamma[1/3, a*x^3])/(a*x^3)^(1/3)",
      ),
      (
        "Integrate[x^3 Exp[a x^2],x]",
        "(E^(a*x^2)*(-1 + a*x^2))/(2*a^2)",
      ),
      (
        "Integrate[Exp[-x^n],x]",
        "-((x*Gamma[n^(-1), x^n])/(n*(x^n)^n^(-1)))",
      ),
      (
        "Integrate[x^m Exp[-x^n],x]",
        "-((x^(1 + m)*Gamma[(1 + m)/n, x^n])/(n*(x^n)^((1 + m)/n)))",
      ),
      ("Integrate[Exp[a/x],x]", "E^(a/x)*x - a*ExpIntegralEi[a/x]"),
      (
        "Integrate[Exp[a Sqrt[x]],x]",
        "(2*E^(a*Sqrt[x])*(-1 + a*Sqrt[x]))/a^2",
      ),
      (
        "Integrate[2^(x^3),x]",
        "-1/3*(x*Gamma[1/3, -(x^3*Log[2])])/((-x^3)^(1/3)*Log[2]^(1/3))",
      ),
      (
        "Integrate[x^m Exp[a x],x]",
        "(x^m*Gamma[1 + m, -(a*x)])/(a*(-(a*x))^m)",
      ),
      (
        "Integrate[Exp[a x^3+b],x]",
        "-1/3*(E^b*x*Gamma[1/3, -(a*x^3)])/(-(a*x^3))^(1/3)",
      ),
      (
        "Integrate[c Exp[4 x^3],x]",
        "-1/3*(c*x*Gamma[1/3, -4*x^3])/(2^(2/3)*(-x^3)^(1/3))",
      ),
      (
        "Integrate[Exp[3 x^4],x]",
        "-1/4*(x*Gamma[1/4, -3*x^4])/(3^(1/4)*(-x^4)^(1/4))",
      ),
      (
        "Integrate[Exp[8 x^3],x]",
        "-1/6*(x*Gamma[1/3, -8*x^3])/(-x^3)^(1/3)",
      ),
      (
        "Integrate[Exp[-x^4],x]",
        "-1/4*(x*Gamma[1/4, x^4])/(x^4)^(1/4)",
      ),
      ("Together[(1+a)^12,Modulus->5]", "(1 + a)^12"),
      (
        "Together[(1+a)^2/(1+b)^2,Modulus->3]",
        "(1 + a)^2/(1 + b)^2",
      ),
      ("Together[(1+a^3)/(1+a),Modulus->3]", "1 + 2*a + a^2"),
      ("Together[(4+a)^2,Modulus->3]", "(1 + a)^2"),
      ("Together[(1+a)(2+a),Modulus->3]", "(1 + a)*(2 + a)"),
      ("Together[a+1/a,Modulus->3]", "(1 + a^2)/a"),
      (
        "Series[Sqrt[1+x^2],x->Infinity]",
        "SeriesData[x, Infinity, {1}, -1, 1, 1]",
      ),
      (
        "Series[1/(1+x^2),x->Infinity]",
        "SeriesData[x, Infinity, {1}, 2, 4, 1]",
      ),
      (
        "Series[Exp[1/x],x->Infinity]",
        "SeriesData[x, Infinity, {1}, 0, 1, 1]",
      ),
      ("Series[Sin[x],x->0]", "SeriesData[x, 0, {1}, 1, 2, 1]"),
      ("Series[Cos[x],x->0]", "SeriesData[x, 0, {1}, 0, 2, 1]"),
      ("Series[Exp[x],x->1]", "SeriesData[x, 1, {E}, 0, 1, 1]"),
      ("Series[ArcSin[x]/x,x->0]", "SeriesData[x, 0, {1}, 0, 1, 1]"),
      (
        "Series[ArcCsch[x],x->Infinity]",
        "SeriesData[x, Infinity, {1}, 1, 3, 1]",
      ),
      ("Series[1/x,x->0]", "SeriesData[x, 0, {1}, -1, 0, 1]"),
      ("Series[x^2,x->0]", "SeriesData[x, 0, {1}, 2, 3, 1]"),
      ("Reduce[(x-1)y==0,y]", "x == 1 || y == 0"),
      ("Reduce[(x-1)y==x-1,y]", "x == 1 || y == 1"),
      (
        "Reduce[(x^2-1)y==8,y]",
        "-1 + x^2 != 0 && y == 8/(-1 + x^2)",
      ),
      ("Reduce[(a+b)y==1,y]", "a + b != 0 && y == (a + b)^(-1)"),
      (
        "Reduce[(x-1)y>8,y]",
        "(x < 1 && y < 8/(-1 + x)) || (x > 1 && y > 8/(-1 + x))",
      ),
      ("Reduce[x y==8,y]", "x != 0 && y == 8/x"),
      ("Reduce[2y==x,y]", "y == x/2"),
      (
        "Reduce[(x-1)y+z==8,y]",
        "(z == 8 && x == 1) || (-1 + x != 0 && y == (8 - z)/(-1 + x))",
      ),
      ("Sum[a^n,{n,1/2,Infinity}]", "Sqrt[a]/(1 - a)"),
      ("Sum[2^-n,{n,1/2,Infinity}]", "Sqrt[2]"),
      ("Sum[a^n,{n,1/2,Infinity,2}]", "Sqrt[a]/(1 - a^2)"),
      ("Sum[1/n^2,{n,1/2,Infinity}]", "Pi^2/2"),
      ("Sum[a^n,{n,m,Infinity}]", "a^m/(1 - a)"),
      ("Sum[a^(-n),{n,2/3,Infinity,10}]", "a^(28/3)/(-1 + a^10)"),
      ("Dt[Pi x,x]", "Pi"),
      ("Dt[Sqrt[-2] x,x]", "I*Sqrt[2]"),
      ("Dt[(1+2I)x^2,x]", "(2 + 4*I)*x"),
      ("Dt[I y]", "I*Dt[y]"),
      ("Dt[Degree x,x]", "Degree"),
      ("Dt[Infinity,x]", "0"),
      ("Apart[1/((x+I)(x-I))]", "(-1/2*I)/(-I + x) + I/2/(I + x)"),
      ("Apart[1/(x-I)+1/(x+I)]", "(-I + x)^(-1) + (I + x)^(-1)"),
      (
        "Apart[1/((a-I x)(a+I x))]",
        "(-1/2*I)/(a*(-I*a + x)) + I/2/(a*(I*a + x))",
      ),
      ("Apart[c/(a^2+x^2)]", "c/(a^2 + x^2)"),
      (
        "Apart[1/((x-a)(x+a))]",
        "1/(2*a*(-a + x)) - 1/(2*a*(a + x))",
      ),
      (
        "Apart[2 a c/((a-I x)(a+I x)),x]",
        "(-I*c)/(-I*a + x) + (I*c)/(I*a + x)",
      ),
      ("MultiplicativeOrder[2,9,0]", "MultiplicativeOrder[2, 9, 0]"),
      ("MultiplicativeOrder[2,9,x]", "MultiplicativeOrder[2, 9, x]"),
      ("MultiplicativeOrder[3,9]", "MultiplicativeOrder[3, 9]"),
      ("Graph[{1,2,2},{1<->2}]//VertexCount", "2"),
      ("VertexList[Graph[{1,1,2,3},{1->2}]]", "{1, 2, 3}"),
      ("Graph[{1->2},x]//GraphQ", "False"),
      ("PathGraph[{a}]//GraphQ", "True"),
      ("PathGraph[{1,2,3,1}]//GraphQ", "True"),
      ("PathGraph[{}]//GraphQ", "True"),
      ("PathGraph[x]//GraphQ", "False"),
      ("Cot[Interval[{0,Pi}]]", "Interval[{-Infinity, Infinity}]"),
      ("Cot[Interval[{Pi/4,Pi/2}]]", "Interval[{0, 1}]"),
      ("Cot[Interval[{1,5}]]", "Interval[{-Infinity, Infinity}]"),
      (
        "Csc[Interval[{0,2Pi}]]",
        "Interval[{-Infinity, -1}, {1, Infinity}]",
      ),
      ("Tan[Interval[{0,Pi}]]", "Interval[{-Infinity, Infinity}]"),
      ("Cot[Interval[{0,1}]]", "Interval[{Cot[1], Infinity}]"),
      (
        "Cot[Interval[{-1,1}]]",
        "Interval[{-Infinity, -Cot[1]}, {Cot[1], Infinity}]",
      ),
      ("Series[Cos[x],{x,0,0}]", "SeriesData[x, 0, {1}, 0, 1, 1]"),
      ("Series[Cos[x],{x,0,1}]", "SeriesData[x, 0, {1}, 0, 2, 1]"),
      (
        "Series[1-Cos[x],{x,0,2}]",
        "SeriesData[x, 0, {1/2}, 2, 3, 1]",
      ),
      ("Series[1-Cos[x],x->0]", "SeriesData[x, 0, {1/2}, 2, 3, 1]"),
      ("Series[Sin[x],{x,0,1}]", "SeriesData[x, 0, {1}, 1, 2, 1]"),
      ("Series[Sin[x],{x,0,0}]", "SeriesData[x, 0, {}, 1, 1, 1]"),
      (
        "Series[1/(1+x^2),{x,Infinity,2}]",
        "SeriesData[x, Infinity, {1}, 2, 3, 1]",
      ),
      (
        "Series[1/(1+x^2),{x,Infinity,1}]",
        "SeriesData[x, Infinity, {}, 2, 2, 1]",
      ),
      (
        "Series[ArcCoth[x],{x,Infinity,1}]",
        "SeriesData[x, Infinity, {1}, 1, 2, 1]",
      ),
      (
        "Series[ArcCoth[x],{x,Infinity,0}]",
        "SeriesData[x, Infinity, {}, 1, 1, 1]",
      ),
      (
        "Series[Sqrt[1+x^2],{x,Infinity,0}]",
        "SeriesData[x, Infinity, {1}, -1, 1, 1]",
      ),
      (
        "Series[Sqrt[1+x^2],{x,Infinity,-1}]",
        "SeriesData[x, Infinity, {1}, -1, 0, 1]",
      ),
      (
        "Series[ArcTan[x],{x,Infinity,0}]",
        "SeriesData[x, Infinity, {Pi/2}, 0, 1, 1]",
      ),
      (
        "Series[Exp[1/x],{x,Infinity,0}]",
        "SeriesData[x, Infinity, {1}, 0, 1, 1]",
      ),
      (
        "Series[1/(1+x^2),{x,0,0}]",
        "SeriesData[x, 0, {1}, 0, 1, 1]",
      ),
      ("Series[1/(1+x^2),x->0]", "SeriesData[x, 0, {1}, 0, 2, 1]"),
      ("Series[Exp[-x^2],x->0]", "SeriesData[x, 0, {1}, 0, 2, 1]"),
      ("Series[Cosh[x],{x,0,0}]", "SeriesData[x, 0, {1}, 0, 1, 1]"),
      ("Series[Cosh[x],x->0]", "SeriesData[x, 0, {1}, 0, 2, 1]"),
      ("Series[x^2/(1+x^4),x->0]", "SeriesData[x, 0, {1}, 2, 3, 1]"),
      (
        "Series[1/(1+x),x->Infinity]",
        "SeriesData[x, Infinity, {1}, 1, 2, 1]",
      ),
      (
        "Series[x^2+1,x->Infinity]",
        "SeriesData[x, Infinity, {1}, -2, 0, 1]",
      ),
      (
        "Series[x,x->Infinity]",
        "SeriesData[x, Infinity, {1}, -1, 2, 1]",
      ),
      (
        "Series[Log[x],x->Infinity]",
        "SeriesData[x, Infinity, {Log[x]}, 0, 3, 1]",
      ),
      (
        "Series[(1+1/x)^x,{x,Infinity,1}]",
        "SeriesData[x, Infinity, {E, -1/2*E}, 0, 2, 1]",
      ),
      ("Series[Cos[2x],x->0]", "SeriesData[x, 0, {1}, 0, 2, 1]"),
      ("Series[1/Cos[x],x->0]", "SeriesData[x, 0, {1}, 0, 2, 1]"),
      ("Series[Cos[x]+x^3,x->0]", "SeriesData[x, 0, {1}, 0, 2, 1]"),
      (
        "Series[Cos[x]+x^3,{x,0,0}]",
        "SeriesData[x, 0, {1}, 0, 1, 1]",
      ),
      ("Series[x^4,x->0]", "SeriesData[x, 0, {1}, 4, 5, 1]"),
      ("Series[Sin[x]^2,x->0]", "SeriesData[x, 0, {1}, 2, 3, 1]"),
      ("Series[Sin[x]/x,x->0]", "SeriesData[x, 0, {1}, 0, 1, 1]"),
      ("Series[Tan[x],x->0]", "SeriesData[x, 0, {1}, 1, 2, 1]"),
      ("Series[ArcTan[x],x->0]", "SeriesData[x, 0, {1}, 1, 2, 1]"),
      ("Series[ArcSin[x],x->0]", "SeriesData[x, 0, {1}, 1, 2, 1]"),
      ("Series[x Cos[x],x->0]", "SeriesData[x, 0, {1}, 1, 2, 1]"),
      ("Series[x^2 Cos[x],x->0]", "SeriesData[x, 0, {1}, 2, 3, 1]"),
      ("Series[Sinh[x]^3,x->0]", "SeriesData[x, 0, {1}, 3, 4, 1]"),
      ("Series[Sinh[x],x->0]", "SeriesData[x, 0, {1}, 1, 2, 1]"),
      ("Series[Exp[x]-1,x->0]", "SeriesData[x, 0, {1}, 1, 2, 1]"),
      (
        "Series[Exp[x]-1-x,x->0]",
        "SeriesData[x, 0, {1/2}, 2, 3, 1]",
      ),
      ("Series[x+x^5,x->0]", "SeriesData[x, 0, {1}, 1, 2, 1]"),
      ("Series[1+x^5,x->0]", "SeriesData[x, 0, {1}, 0, 5, 1]"),
      ("Series[Cos[x^2],x->0]", "SeriesData[x, 0, {1}, 0, 4, 1]"),
      ("Series[Cos[x^3],x->0]", "SeriesData[x, 0, {1}, 0, 6, 1]"),
      ("Series[1/(1-x^3),x->0]", "SeriesData[x, 0, {1}, 0, 3, 1]"),
      ("Series[Cos[x]/x,x->0]", "SeriesData[x, 0, {1}, -1, 0, 1]"),
      ("Series[1/Sin[x],x->0]", "SeriesData[x, 0, {1}, -1, 0, 1]"),
      (
        "Series[1/Sin[x]^2,x->0]",
        "SeriesData[x, 0, {1}, -2, -1, 1]",
      ),
      (
        "Series[Sqrt[x] Cos[x],x->0]",
        "SeriesData[x, 0, {1}, 1, 3, 2]",
      ),
      ("Series[Gamma[x],x->0]", "SeriesData[x, 0, {1}, -1, 0, 1]"),
      ("Series[Zeta[x],x->1]", "SeriesData[x, 1, {1}, -1, 0, 1]"),
      (
        "Series[BesselJ[1,x],x->0]",
        "SeriesData[x, 0, {1/2}, 1, 2, 1]",
      ),
      (
        "Series[BesselJ[0,x],x->0]",
        "SeriesData[x, 0, {1}, 0, 2, 1]",
      ),
      ("Series[Log[1+x^2],x->0]", "SeriesData[x, 0, {1}, 2, 3, 1]"),
      (
        "Series[Log[Cos[x]],x->0]",
        "SeriesData[x, 0, {-1/2}, 2, 3, 1]",
      ),
      (
        "Series[Cos[x],x->Pi/2]",
        "SeriesData[x, Pi/2, {-1}, 1, 2, 1]",
      ),
      (
        "Series[Sin[x],x->Pi/2]",
        "SeriesData[x, Pi/2, {1}, 0, 2, 1]",
      ),
      ("Series[Exp[x],x->a]", "SeriesData[x, a, {E^a}, 0, 1, 1]"),
      ("Series[x^2,x->3]", "SeriesData[x, 3, {9}, 0, 1, 1]"),
      ("Series[(x-3)^2,x->3]", "SeriesData[x, 3, {1}, 2, 3, 1]"),
      ("Product[1/(n+1),{n,1,Infinity}]", "0"),
      ("Product[x/n^2,{n,1,Infinity}]", "0"),
      ("Product[1/3+1/n^2,{n,1,Infinity}]", "0"),
      ("Product[n/(2n+1),{n,1,Infinity}]", "0"),
      ("Product[Sin[1/n],{n,1,Infinity}]", "0"),
      ("Product[Exp[-n^2],{n,1,Infinity}]", "0"),
      ("Product[Exp[-1/n^2],{n,1,Infinity}]", "E^(-1/6*Pi^2)"),
      ("Product[n^2/2^n,{n,1,Infinity}]", "0"),
      ("Product[1/Log[n],{n,2,Infinity}]", "0"),
      ("Product[1/Binomial[2n,n],{n,1,Infinity}]", "0"),
      ("Product[n!/n^n,{n,1,Infinity}]", "0"),
      ("Product[a^n/n!,{n,0,Infinity}]", "0"),
      (
        "Product[1/f[n],{n,1,Infinity}]",
        "Product[f[n]^(-1), {n, 1, Infinity}]",
      ),
      ("Product[(n-3)/2^n,{n,1,Infinity}]", "0"),
      ("Product[-1/n,{n,1,Infinity}]", "0"),
      (
        "Product[-1/2,{n,1,Infinity}]",
        "Product[-1/2, {n, 1, Infinity}]",
      ),
      ("Product[(-1)^n/n!,{n,1,Infinity}]", "0"),
      ("Product[Tanh[n]/2,{n,1,Infinity}]", "0"),
      (
        "Integrate[x^m Exp[2x],x]",
        "(2^(-1 - m)*x^m*Gamma[1 + m, -2*x])/(-x)^m",
      ),
      (
        "Integrate[x^(2m) Exp[a x+b],x]",
        "(E^b*x^(2*m)*Gamma[1 + 2*m, -(a*x)])/(a*(-(a*x))^(2*m))",
      ),
      (
        "Integrate[x^m 2^x,x]",
        "(x^m*Gamma[1 + m, -(x*Log[2])]*Log[2]^(-1 - m))/(-x)^m",
      ),
      (
        "Integrate[x^m Exp[I x],x]",
        "(-I*x^m*Gamma[1 + m, -I*x])/(-I*x)^m",
      ),
      (
        "Integrate[x^m Exp[-a x],x]",
        "-((x^m*Gamma[1 + m, a*x])/(a*(a*x)^m))",
      ),
      (
        "Table[f[g[x]],{f,{Sinh,Cosh,Tanh,Coth,Sech,Csch}},{g,{ArcTanh,ArcCosh,ArcSinh}}]",
        "{{x/Sqrt[1 - x^2], Sqrt[(-1 + x)/(1 + x)]*(1 + x), x}, {1/Sqrt[1 - x^2], x, Sqrt[1 + x^2]}, {x, (Sqrt[(-1 + x)/(1 + x)]*(1 + x))/x, x/Sqrt[1 + x^2]}, {x^(-1), x/(Sqrt[(-1 + x)/(1 + x)]*(1 + x)), Sqrt[1 + x^2]/x}, {Sqrt[1 - x^2], x^(-1), 1/Sqrt[1 + x^2]}, {Sqrt[1 - x^2]/x, 1/(Sqrt[(-1 + x)/(1 + x)]*(1 + x)), x^(-1)}}",
      ),
      (
        "Table[f[g[x]],{f,{Sin,Cos,Tan,Cot,Sec,Csc}},{g,{ArcCot,ArcSec,ArcCsc}}]",
        "{{1/(Sqrt[1 + x^(-2)]*x), Sqrt[1 - x^(-2)], x^(-1)}, {1/Sqrt[1 + x^(-2)], x^(-1), Sqrt[1 - x^(-2)]}, {x^(-1), Sqrt[1 - x^(-2)]*x, 1/(Sqrt[1 - x^(-2)]*x)}, {x, 1/(Sqrt[1 - x^(-2)]*x), Sqrt[1 - x^(-2)]*x}, {Sqrt[1 + x^(-2)], x, 1/Sqrt[1 - x^(-2)]}, {Sqrt[1 + x^(-2)]*x, 1/Sqrt[1 - x^(-2)], x}}",
      ),
      (
        "Table[f[g[x]],{f,{Sinh,Cosh,Tanh,Coth,Sech,Csch}},{g,{ArcCoth,ArcSech,ArcCsch}}]",
        "{{1/(Sqrt[1 - x^(-2)]*x), (Sqrt[(1 - x)/(1 + x)]*(1 + x))/x, x^(-1)}, {1/Sqrt[1 - x^(-2)], x^(-1), Sqrt[1 + x^(-2)]}, {x^(-1), Sqrt[(1 - x)/(1 + x)]*(1 + x), 1/(Sqrt[1 + x^(-2)]*x)}, {x, 1/(Sqrt[(1 - x)/(1 + x)]*(1 + x)), Sqrt[1 + x^(-2)]*x}, {Sqrt[1 - x^(-2)], x, 1/Sqrt[1 + x^(-2)]}, {Sqrt[1 - x^(-2)]*x, x/(Sqrt[(1 - x)/(1 + x)]*(1 + x)), x}}",
      ),
      ("VertexList[PathGraph[{1,2,3,1}]]", "{1, 2, 3}"),
      ("VertexList[PathGraph[{a}]]", "{a}"),
      ("EdgeList[PathGraph[{a}]]", "{}"),
      ("FourierTransform[1,t,2.]", "FourierTransform[1, t, 2.]"),
      (
        "InverseFourierTransform[1,w,2]",
        "InverseFourierTransform[1, w, 2]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      "Interpolation[{{0,2.5},{1,2.5},{0,2.5}}]",
      "Interpolation[{{0, 2.5}, {1, 2.5}, {0, 2.5}}]",
      &["Interpolation::inddp: The point 0 in dimension 1 is duplicated."],
    );
    reports(
      "Interpolation[{{0,1},{1,2},{1,3},{2,2}}]",
      "Interpolation[{{0, 1}, {1, 2}, {1, 3}, {2, 2}}]",
      &["Interpolation::inddp: The point 1 in dimension 1 is duplicated."],
    );
    reports(
      r#"Accumulate[NumericArray[{1,2},"UnsignedInteger8"]]"#,
      "Accumulate[NumericArray[<2>, UnsignedInteger8]]",
      &[
        "Accumulate::normal: Nonatomic expression expected at position 1 in Accumulate[NumericArray[<2>, UnsignedInteger8]].",
      ],
    );
    reports(
      "Inactivate[f[g[x]],g|4]",
      "Inactivate[f[g[x]], g | 4]",
      &[
        "Inactivate::sympatt: Symbol or symbol pattern expected at position 2 in Inactivate[f[g[x]], g | 4].",
      ],
    );
    reports(
      "Inactivate[f[g[x]],4]",
      "Inactivate[f[g[x]], 4]",
      &[
        "Inactivate::sympatt: Symbol or symbol pattern expected at position 2 in Inactivate[f[g[x]], 4].",
      ],
    );
    reports(
      "RadialityCentrality[Graph[{1->2},100]]",
      "RadialityCentrality[Graph[{1 -> 2}, 100]]",
      &[
        "RadialityCentrality::graph: A graph object is expected at position 1 in RadialityCentrality[Graph[{1 -> 2}, 100]].",
      ],
    );
    reports(
      "VertexList[Graph[{1->2},100]]",
      "VertexList[Graph[{1 -> 2}, 100]]",
      &[
        "VertexList::graph: A graph object is expected at position 1 in VertexList[Graph[{1 -> 2}, 100]].",
      ],
    );
    reports(
      "GraphQ[PathGraph[{a,b,b,c}]]",
      "False",
      &[
        "PathGraph::inv: The argument {a, b, b, c} in PathGraph[{a, b, b, c}] is not a valid specification for a path.",
      ],
    );
    reports(
      "GraphQ[CompleteGraph[I]]",
      "False",
      &[
        "CompleteGraph::ilsmp: Single or list of positive machine-sized integers expected at position 1 of CompleteGraph[I].",
      ],
    );
    reports(
      "EdgeCount[CompleteGraph[-1]]",
      "EdgeCount[CompleteGraph[-1]]",
      &[
        "CompleteGraph::ilsmp: Single or list of positive machine-sized integers expected at position 1 of CompleteGraph[-1].",
        "EdgeCount::graph: A graph object is expected at position 1 in EdgeCount[CompleteGraph[-1]].",
      ],
    );
    reports(
      "Product[n,{n,1,Infinity}]",
      "Product[n, {n, 1, Infinity}]",
      &["Product::div: Product does not converge."],
    );
    reports(
      "Product[1/Gamma[n],{n,1,Infinity}]",
      "Product[Gamma[n]^(-1), {n, 1, Infinity}]",
      &["Product::div: Product does not converge."],
    );
    reports(
      "Graph[{1,2},{1->2},3]//GraphQ",
      "False",
      &[
        "Graph::nonopt: Options expected (instead of 3) beyond position 2 in Graph[{1, 2}, {1 -> 2}, 3]. An option must be a rule or a list of rules.",
      ],
    );
    reports(
      "PathGraph[{a,b,a}]//GraphQ",
      "False",
      &[
        "PathGraph::inv: The argument {a, b, a} in PathGraph[{a, b, a}] is not a valid specification for a path.",
      ],
    );
    reports(
      "CycleGraph[I]//GraphQ",
      "False",
      &[
        "CycleGraph::intpm: Positive machine-sized integer expected at position 1 in CycleGraph[I].",
      ],
    );
    reports(
      "CompleteGraph[{2,-1}]//GraphQ",
      "False",
      &[
        "CompleteGraph::ilsmp: Single or list of positive machine-sized integers expected at position 1 of CompleteGraph[{2, -1}].",
      ],
    );
    reports(
      "Product[1/Gamma[n+1],{n,1,Infinity}]",
      "Product[Gamma[1 + n]^(-1), {n, 1, Infinity}]",
      &["Product::div: Product does not converge."],
    );
    reports(
      "Product[n!,{n,1,Infinity}]",
      "Product[n!, {n, 1, Infinity}]",
      &["Product::div: Product does not converge."],
    );
    reports(
      "Product[2^n,{n,1,Infinity}]",
      "Product[2^n, {n, 1, Infinity}]",
      &["Product::div: Product does not converge."],
    );
    reports(
      "Product[-n,{n,1,Infinity}]",
      "Product[-n, {n, 1, Infinity}]",
      &["Product::div: Product does not converge."],
    );
    reports(
      "Interpolation[{{0.5,1},{1,2},{0.5,3},{1,7},{3,3},{4,4}}]",
      "Interpolation[{{0.5, 1}, {1, 2}, {0.5, 3}, {1, 7}, {3, 3}, {4, 4}}]",
      &["Interpolation::inddp: The point 0.5 in dimension 1 is duplicated."],
    );
    reports(
      "GraphQ[PathGraph[{1,2,3,4,2}]]",
      "False",
      &[
        "PathGraph::inv: The argument {1, 2, 3, 4, 2} in PathGraph[{1, 2, 3, 4, 2}] is not a valid specification for a path.",
      ],
    );
  }

  // Densities outside the integers, inequalities in Solve, common factors in Together, positions of MapAt, adjacency matrices and more.
  #[test]
  fn densities_products_and_checks_of_arguments() {
    for (input, expected) in [
      ("D[a[x]->x^2,x]", "Derivative[1][a][x] -> 2*x"),
      ("D[{x->x^2,y:>x},x]", "{1 -> 2*x, 0 :> 1}"),
      ("D[x==x^2,x]", "1 == 2*x"),
      ("D[x<x^2,x]", "D[x < x^2, x]"),
      ("D[a->b,x]", "0 -> 0"),
      ("D[x:>x^3,x]", "1 :> 3*x^2"),
      ("D[a==b x,x]", "0 == b"),
      ("D[x&&y,x]", "1 && 0"),
      ("D[x->x^2,{x,2}]", "0 -> 2"),
      (
        "LogLikelihood[BernoulliDistribution[p],{1,0,2}]",
        "-Infinity",
      ),
      (
        "LogLikelihood[PoissonDistribution[m],{1,2,1/2}]",
        "-Infinity",
      ),
      (
        "LogLikelihood[ExponentialDistribution[m],{1,-2}]",
        "-Infinity",
      ),
      (
        "LogLikelihood[GeometricDistribution[p],{1,-2}]",
        "-Infinity",
      ),
      (
        "LogLikelihood[UniformDistribution[{0,1}],{1/2,2}]",
        "-Infinity",
      ),
      ("Likelihood[BernoulliDistribution[p],{1,0,2/3}]", "0"),
      ("FactorialPower[2,5/2]", "2/Sqrt[Pi]"),
      ("FactorialPower[3,1/2]", "16/(5*Sqrt[Pi])"),
      ("FactorialPower[1/2,1/2]", "Sqrt[Pi]/2"),
      ("FactorialPower[5/2,1/3]", "(15*Sqrt[Pi])/(8*Gamma[19/6])"),
      ("FactorialPower[0,-1/2]", "2/Sqrt[Pi]"),
      ("FactorialPower[2,1/3]", "2/Gamma[8/3]"),
      ("FactorialPower[-2,1/2]", "ComplexInfinity"),
      ("FactorialPower[x,1/2]", "FactorialPower[x, 1/2]"),
      ("FactorialPower[2,1/2,3]", "(Sqrt[3]*Gamma[5/3])/Gamma[7/6]"),
      ("Product[1/k,{k,1,n}]", "n!^(-1)"),
      ("Product[1/k,{k,2,n}]", "n!^(-1)"),
      ("Product[1/k,{k,m,n}]", "Pochhammer[m, 1 - m + n]^(-1)"),
      ("Product[2/k,{k,4,n}]", "(3*2^(-2 + n))/n!"),
      ("Product[1/k^2,{k,1,n}]", "n!^(-2)"),
      ("Product[x/k,{k,3,n}]", "(2*x^(-2 + n))/n!"),
      ("Product[1/(k+1),{k,1,n}]", "Gamma[2 + n]^(-1)"),
      ("Product[1/(2k),{k,1,n}]", "1/(2^n*n!)"),
      ("E^(2I+I Pi)", "E^(2*I + I*Pi)"),
      ("E^(2+I Pi)", "-E^2"),
      ("E^(x+I Pi)", "E^(I*Pi + x)"),
      ("E^(3I+I Pi/2)", "E^(3*I + I/2*Pi)"),
      ("E^(a I+2 I Pi)", "E^(I*a + (2*I)*Pi)"),
      ("E^(2I+2 I Pi)", "E^(2*I + (2*I)*Pi)"),
      ("E^(1/2+I Pi)", "-Sqrt[E]"),
      ("E^(I/3-I Pi)", "E^(I/3 - I*Pi)"),
      ("E^(x+2 I Pi)", "E^((2*I)*Pi + x)"),
      ("E^(x+I Pi/2)", "E^(I/2*Pi + x)"),
      ("E^(1+I+I Pi)", "E^((1 + I) + I*Pi)"),
      ("E^(Sqrt[2]+I Pi)", "-E^Sqrt[2]"),
      ("E^(2 I Pi/3+x)", "E^((2*I)/3*Pi + x)"),
      ("E^(Log[2]+I Pi)", "-2"),
      ("E^(Pi+I Pi)", "-E^Pi"),
      (
        "Probability[x<2,Distributed[x,ChiSquareDistribution[1]]]",
        "Erf[1]",
      ),
      (
        "CDF[ChiSquareDistribution[1],x]",
        "Piecewise[{{GammaRegularized[1/2, 0, x/2], x > 0}}, 0]",
      ),
      (
        "CDF[ChiSquareDistribution[1],2]",
        "GammaRegularized[1/2, 0, 1]",
      ),
      ("GammaRegularized[1/2,0,1]", "GammaRegularized[1/2, 0, 1]"),
      ("GammaRegularized[1/2,0,x]", "GammaRegularized[1/2, 0, x]"),
      ("GammaRegularized[1/2,x]", "GammaRegularized[1/2, x]"),
      ("GammaRegularized[1/2,3]", "GammaRegularized[1/2, 3]"),
      ("GammaRegularized[1/2,1,2]", "GammaRegularized[1/2, 1, 2]"),
      ("Gamma[1/2,0,1]", "Gamma[1/2, 0, 1]"),
      ("GammaRegularized[3/2,0,1]", "GammaRegularized[3/2, 0, 1]"),
      ("GammaRegularized[2,0,1]", "GammaRegularized[2, 0, 1]"),
      ("GammaRegularized[1,0,x]", "1 - E^(-x)"),
      (
        "Median[SinghMaddalaDistribution[q,a,b]]",
        "(-1 + 2^q^(-1))^a^(-1)*b",
      ),
      (
        "Median[DagumDistribution[p,a,b]]",
        "b/(-1 + 2^p^(-1))^a^(-1)",
      ),
      ("Median[WeibullDistribution[a,b]]", "b*Log[2]^a^(-1)"),
      (
        "Median[GompertzMakehamDistribution[a,b]]",
        "Log[1 + Log[2]/b]/a",
      ),
      (
        "Median[BenktanderWeibullDistribution[a,b]]",
        "Piecewise[{{1 + Log[2]/a, b == 1}}, (((1 - b)*ProductLog[(2^(b/(1 - b))*a*E^(a/(1 - b)))/(1 - b)])/a)^b^(-1)]",
      ),
      ("HamiltonianGraphQ[PetersenGraph[5,9]]", "True"),
      ("EdgeCount[PetersenGraph[5,9]]", "15"),
      (
        "EdgeList[PetersenGraph[5,4]]",
        "{1  2, 1  5, 1  6, 2  3, 2  7, 3  4, 3  8, 4  5, 4  9, 5  10, 6  7, 6  10, 7  8, 8  9, 9  10}",
      ),
      (
        "EdgeList[PetersenGraph[4,2]]",
        "{1  3, 1  5, 2  4, 2  6, 3  7, 4  8, 5  6, 5  8, 6  7, 7  8}",
      ),
      ("HamiltonianGraphQ[PetersenGraph[5,2]]", "False"),
      ("Beta[0.5,1,0]", "0.6931471805599453"),
      ("Beta[1/2,1,0]", "Log[2]"),
      ("Beta[x,1,0]", "-Log[1 - x]"),
      ("Beta[x,2,0]", "Beta[x, 2, 0]"),
      ("Beta[x,1,1]", "x"),
      ("Beta[x,a,0]", "Beta[x, a, 0]"),
      ("Beta[0.5,0,1]", "ComplexInfinity"),
      ("Beta[1/3,0,2]", "ComplexInfinity"),
      ("Beta[-2,1,0]", "-Log[3]"),
      ("Beta[1/2,3/2,0]", "Beta[1/2, 3/2, 0]"),
      (
        "Factor[(-1+x)/Sqrt[x]]",
        "((-1 + Sqrt[x])*(1 + Sqrt[x]))/Sqrt[x]",
      ),
      ("Factor[x-1]", "-1 + x"),
      ("Factor[Sqrt[x]-x]", "-((-1 + Sqrt[x])*Sqrt[x])"),
      (
        "Factor[(x-4)/Sqrt[x]]",
        "((-2 + Sqrt[x])*(2 + Sqrt[x]))/Sqrt[x]",
      ),
      ("Factor[x^(3/2)-1]", "-1 + x^(3/2)"),
      ("Factor[1+x+Sqrt[x]]", "1 + Sqrt[x] + x"),
      ("Factor[x+2Sqrt[x]+1]", "(1 + Sqrt[x])^2"),
      (
        "Factor[(x^2-1)/x^(1/3)]",
        "((-1 + x^(1/3))*(1 + x^(1/3))*(1 - x^(1/3) + x^(2/3))*(1 + x^(1/3) + x^(2/3)))/x^(1/3)",
      ),
      ("Factor[(x-2)/Sqrt[x]]", "(-2 + x)/Sqrt[x]"),
      ("Factor[(x-1)/Sqrt[y]]", "(-1 + x)/Sqrt[y]"),
      ("Factor[x^(2/3)-y^(2/3)]", "x^(2/3) - y^(2/3)"),
      ("LCM[3/2+I,4]", "12 + 8*I"),
      ("LCM[2+I,3]", "6 + 3*I"),
      ("LCM[1+I,1-I]", "1 + I"),
      ("LCM[1/2,1/3]", "1"),
      ("LCM[2+2I,4,6]", "12"),
      ("GCD[3/2+I,4]", "1/2"),
      ("GCD[2+4I,6]", "2"),
      ("LCM[I,2]", "2"),
      ("LCM[0,2+I]", "0"),
      ("Derivative[0][Sin]", "Sin"),
      ("Derivative[0][f]", "f"),
      ("Derivative[0,0][f]", "f"),
      ("Derivative[0][#^2&]", "#1^2 & "),
      ("Derivative[0][Sin][x]", "Sin[x]"),
      ("Derivative[0,1][f]", "Derivative[0, 1][f]"),
      ("Expand[x({a,b}+{c,d})]", "{a*x + c*x, b*x + d*x}"),
      ("Expand[-({a,b}+{c,d}+{e,f})]", "{-a - c - e, -b - d - f}"),
      ("Expand[-(x+{b,c})]", "{-b - x, -c - x}"),
      ("N[Hold[1+2]]", "Hold[1. + 2.]"),
      ("N[Hold[1+2 x]]", "Hold[1. + 2.*x]"),
      ("N[Hold[Sin[1]]]", "Hold[Sin[1.]]"),
      ("N[Hold[1/3]]", "Hold[1.*0.3333333333333333]"),
      ("N[Hold[2^3]]", "Hold[8.]"),
      ("N[Hold[3-2]]", "Hold[3. - 2.]"),
      ("N[Hold[Pi+1]]", "Hold[3.141592653589793 + 1.]"),
      ("N[Hold[-2]]", "Hold[-2.]"),
      ("N[HoldForm[1+2]]", "HoldForm[1. + 2.]"),
      ("N[Hold[1+1]]", "Hold[1. + 1.]"),
      ("N[Hold[2*3]]", "Hold[2.*3.]"),
      ("N[Hold[a[1,2]]]", "Hold[a[1., 2.]]"),
      ("HyperHarmonicNumber[1,5,x]", "HarmonicNumber[5, x]"),
      ("HyperHarmonicNumber[1,n]", "HarmonicNumber[n]"),
      ("HyperHarmonicNumber[1,5,2]", "5269/3600"),
      ("HyperHarmonicNumber[0,5,x]", "5^(-x)"),
      ("CellularAutomaton[31,{{1,1},0}]", "{{1, 1, 0, 1}, {1}}"),
      ("CellularAutomaton[30,{{1},0}]", "{{1, 1, 1}, {0}}"),
      ("CellularAutomaton[30,{{1},0},0]", "{{1}}"),
      ("CellularAutomaton[30,{{1},0},1]", "{{0, 1, 0}, {1, 1, 1}}"),
      (
        "CellularAutomaton[90,{{1,0,1},0}]",
        "{{1, 0, 0, 0, 1}, {0}}",
      ),
      ("CellularAutomaton[1,{{1,0,1},0}]", "{{0, 0, 0, 0, 0}, {1}}"),
      ("CellularAutomaton[30,{1,0,0}]", "{1, 1, 1}"),
      (
        "CellularAutomaton[110,{{1,1,1},0}]",
        "{{1, 1, 0, 1, 0}, {0}}",
      ),
      (
        "CellularAutomaton[30,{{0,1,0},0}]",
        "{{0, 1, 1, 1, 0}, {0}}",
      ),
      ("ArcLength[{Cos[t],Sin[t]},{t,2,1}]", "1"),
      ("ArcLength[{t,2t},{t,3,1}]", "2*Sqrt[5]"),
      (
        "CDF[MinStableDistribution[-2,b,g],x]",
        "Piecewise[{{1 - E^(-E^((2 + x)/b)), g == 0}, {1 - E^(-(1 + (g*(-2 - x))/b)^(-g^(-1))), g != 0 && 1 + (g*(-2 - x))/b > 0}, {1, g > 0 && 1 + (g*(-2 - x))/b <= 0}}, 0]",
      ),
      (
        "CDF[MaxStableDistribution[-2,b,g],x]",
        "Piecewise[{{E^(-E^((-2 - x)/b)), g == 0}, {E^(-(1 + (g*(2 + x))/b)^(-g^(-1))), g != 0 && 1 + (g*(2 + x))/b > 0}, {0, g > 0 && 1 + (g*(2 + x))/b <= 0}}, 1]",
      ),
      (
        "PDF[MinStableDistribution[-2,b,g],x]",
        "Piecewise[{{E^(-E^((2 + x)/b) - (-2 - x)/b)/b, g == 0}, {(1 + (g*(-2 - x))/b)^(-1 - g^(-1))/(b*E^(1 + (g*(-2 - x))/b)^(-g^(-1))), g != 0 && 1 + (g*(-2 - x))/b > 0}}, 0]",
      ),
      (
        "Series[ExpIntegralEi[x],{x,0,3},Assumptions->x<0]",
        "SeriesData[x, 0, {EulerGamma + Log[-x], 1, 1/4, 1/18}, 0, 4, 1]",
      ),
      (
        "Series[ExpIntegralEi[x],{x,0,3},Assumptions->x>0]",
        "SeriesData[x, 0, {EulerGamma + Log[x], 1, 1/4, 1/18}, 0, 4, 1]",
      ),
      ("Together[a (x/a)^7+x]", "(a^6*x + x^7)/a^6"),
      ("Together[(x+x^3)/(x-1)^2]", "(x + x^3)/(-1 + x)^2"),
      (
        "Together[(x+x^3)/(x-1)^2+1/(x-1)]",
        "(-1 + 2*x + x^3)/(-1 + x)^2",
      ),
      ("Together[x+x^7/a^6]", "(a^6*x + x^7)/a^6"),
      ("Together[a+x/b]", "(a*b + x)/b"),
      ("Together[x^2/b+x]", "(b*x + x^2)/b"),
      ("Together[x/b+x]", "((1 + b)*x)/b"),
      ("Together[x/b+x/c]", "((b + c)*x)/(b*c)"),
      ("Together[x y/b+x]", "(x*(b + y))/b"),
      ("Together[2x/b+2]", "(2*(b + x))/b"),
      ("Simplify[1/2+1/(2x)]", "(1 + x)/(2*x)"),
      ("Simplify[1/3-1/(3x)]", "(-1 + x)/(3*x)"),
      ("Simplify[1/2-1/x]", "1/2 - x^(-1)"),
      ("Simplify[-1/2+1/x]", "-1/2 + x^(-1)"),
      ("Simplify[a/2+a/(2x)]", "(a*(1 + x))/(2*x)"),
      ("Solve[Abs[x]^2==4,x]", "{{x -> -2}, {x -> 2}}"),
      ("Solve[Abs[x]^3==-4,x]", "{}"),
      ("Solve[Abs[x]^2+Abs[x]==6,x]", "{{x -> -2}, {x -> 2}}"),
      (
        "Sum[k x^k,{k,m,Infinity}]",
        "(x^m*(m + x - m*x))/(-1 + x)^2",
      ),
      (
        "Sum[k^2 x^k,{k,m,Infinity}]",
        "(x + x^2)/(1 - x)^3 - HarmonicNumber[-1 + m, -2, x]",
      ),
      ("Sum[k/2^k,{k,m,Infinity}]", "2^(1 - m)*(1 + m)"),
      ("Sum[1/k^2,{k,m,Infinity}]", "PolyGamma[1, m]"),
      (
        "Sum[x^k/k,{k,m,Infinity}]",
        "-HarmonicNumber[-1 + m, 1, x] - Log[1 - x]",
      ),
      (
        "Sum[x^k/k!,{k,m,Infinity}]",
        "(E^x*(Gamma[m] - Gamma[m, x]))/Gamma[m]",
      ),
      ("Sum[1/k!,{k,m,Infinity}]", "E - (E*Gamma[m, 1])/Gamma[m]"),
      ("Sum[1/(k(k+1)),{k,m,Infinity}]", "m^(-1)"),
      ("FullSimplify[(2+4x)/(1+5x)]", "(2 + 4*x)/(1 + 5*x)"),
      ("FullSimplify[(-2-4x)/(1-5x)]", "(2 + 4*x)/(-1 + 5*x)"),
      ("Simplify[(-2-4x)/(1+5x)]", "-((2 + 4*x)/(1 + 5*x))"),
      ("MapAt[f,{a,b,c},2;;1]", "{a, b, c}"),
      ("GraphQ[Graph[{1<->3,5}]]", "False"),
      ("Solve[x>4&&x<7,x,Integers]", "{{x -> 5}, {x -> 6}}"),
      ("Solve[f[x]==2,f[x]]", "{{f[x] -> 2}}"),
      ("RudinShapiro[-3]", "RudinShapiro[-3]"),
      ("Mean[UniformDistribution[{{1,2},{3,4}}]]", "{3/2, 7/2}"),
      (
        "AdjacencyGraph[{{2,1},{1,0}}]//EdgeList",
        "{1  1, 1  1, 1  2}",
      ),
      ("Together[1/(Sqrt[2]+x)]", "(Sqrt[2] + x)^(-1)"),
      (
        "N[HoldComplete[1+Pi]]",
        "HoldComplete[1. + 3.141592653589793]",
      ),
      ("N[Hold[x^2]]", "Hold[x^2]"),
      ("N[Hold[Sqrt[2]]]", "Hold[Sqrt[2.]]"),
      ("N[Hold[2 I+E^x]]", "Hold[2.*I + 2.718281828459045^x]"),
      ("N[Hold[1+2],20]", "Hold[1.`20. + 2.`20.]"),
      ("N[HoldPattern[1+2]]", "HoldPattern[1. + 2.]"),
      ("D[x||y,x]", "1 || 0"),
      ("D[{x->x^2},{x,2}]", "{0 -> 2}"),
      ("D[{x->x^2},{{x,y}}]", "{{1 -> 2*x, 0}}"),
      (
        "LogLikelihood[GeometricDistribution[p],{1,2}]",
        "3*Log[1 - p] + 2*Log[p]",
      ),
      ("LogLikelihood[UniformDistribution[{0,1}],{1/2,1/3}]", "0"),
      (
        "LogLikelihood[BinomialDistribution[3,p],{1,2}]",
        "Log[9] + 3*Log[1 - p] + 3*Log[p]",
      ),
      (
        "LogLikelihood[BinomialDistribution[3,p],{1,5}]",
        "-Infinity",
      ),
      ("LogLikelihood[PoissonDistribution[m],{1,2.}]", "-Infinity"),
      (
        "LogLikelihood[BernoulliDistribution[1/3],{1,1/2}]",
        "-Infinity",
      ),
      ("LogLikelihood[ParetoDistribution[3,2],{1,2}]", "-Infinity"),
      (
        "LogLikelihood[DiscreteUniformDistribution[{1,6}],{1,2}]",
        "-2*Log[6]",
      ),
      (
        "LogLikelihood[DiscreteUniformDistribution[{1,6}],{1,7}]",
        "-Infinity",
      ),
      ("CellularAutomaton[250,{{0,1},0}]", "{{0, 1, 0, 1}, {0}}"),
      ("CellularAutomaton[0,{{1,1,1},0}]", "{{0, 0, 0, 0, 0}, {0}}"),
      (
        "CellularAutomaton[255,{{1,1,1},0}]",
        "{{1, 1, 1, 1, 1}, {1}}",
      ),
      (
        "CellularAutomaton[{30,2,2},{{1,1,1},0}]",
        "{{1, 1, 0, 0, 0, 0, 0}, {0}}",
      ),
      (
        "CellularAutomaton[{1599,{3,1}},{{1},0}]",
        "{{2, 2, 2}, {0}}",
      ),
      (
        "CellularAutomaton[{224,{2,{{2,2,2},{2,1,2},{2,2,2}}},{1,1}},{{{1,1,1}},0}]",
        "{{{0, 0, 1, 0, 0}, {0, 0, 1, 0, 0}, {0, 0, 1, 0, 0}}, {{0}}}",
      ),
      (
        "CellularAutomaton[30,{{0,0,1},1}]",
        "{{0, 1, 1, 1, 0}, {0}}",
      ),
      (
        "AdjacencyGraph[{{0,2},{1,0}}]//EdgeList",
        "{1  2, 1  2, 2  1}",
      ),
      ("AdjacencyGraph[{{1,1},{1,0}}]//EdgeList", "{1  1, 1  2}"),
      ("AdjacencyGraph[{{1,1},{0,0}}]//EdgeList", "{1  1, 1  2}"),
      (
        "AdjacencyGraph[{a,b},{{0,1},{1,0}},DirectedEdges->True]//EdgeList",
        "{a  b, b  a}",
      ),
      ("AdjacencyGraph[{}]", "Graph[<0>, <0>]"),
      ("Between[3,{}]", "False"),
      (
        "HermiteDecomposition[{{1,1/2},{2,3}}]",
        "{{{1, 0}, {-2, 1}}, {{1, 1/2}, {0, 2}}}",
      ),
      ("Product[x/k^2,{k,1,n}]", "x^n/n!^2"),
      ("Product[x/k^2,{k,3,n}]", "(4*x^(-2 + n))/n!^2"),
      ("Product[1/k^2,{k,3,n}]", "4/n!^2"),
      ("Product[3/(k+1),{k,1,n}]", "3^n/Gamma[2 + n]"),
      ("Product[k^2,{k,m,n}]", "Pochhammer[m, 1 - m + n]^2"),
      (
        "Product[2k,{k,m,n}]",
        "2^(1 - m + n)*Pochhammer[m, 1 - m + n]",
      ),
      (
        "Product[2/k,{k,m,n}]",
        "2^(1 - m + n)/Pochhammer[m, 1 - m + n]",
      ),
      ("Beta[x,0,2]", "ComplexInfinity"),
      ("Beta[x,0,b]", "ComplexInfinity"),
      ("Derivative[0][2]", "2"),
      ("Derivative[0][Derivative[1][f]]", "Derivative[1][f]"),
      ("Derivative[0][f+g]", "f + g"),
      ("E^(2.+I Pi)", "-7.38905609893065 + 9.04898390027565*^-16*I"),
      ("E^(x+2+I Pi)", "E^(2 + I*Pi + x)"),
      ("E^(2 Pi+I Pi/2)", "I*E^(2*Pi)"),
      ("E^(2 Pi+3I Pi)", "-E^(2*Pi)"),
      ("E^(Pi/2+I Pi/4)", "(-1)^(1/4 - I/2)"),
      ("E^(I Pi/7+Pi)", "(-1)^(1/7 - I)"),
      ("E^(Sqrt[2]I+I Pi)", "E^(I*Sqrt[2] + I*Pi)"),
      ("E^((1+3I)Pi/2)", "-I*E^(Pi/2)"),
      ("E^((1+I)Pi/3)", "(-1)^(1/3 - I/3)"),
      ("E^((1+5I/4)Pi)", "(-1)^(-3/4 - I)"),
      ("E^((1-I/4)Pi)", "(-1)^(-1/4 - I)"),
      ("E^((1-5I/4)Pi)", "(-1)^(3/4 - I)"),
      ("E^((-1+7I/3)Pi)", "(-1)^(1/3 + I)"),
      (
        "E^((1.+I)Pi)",
        "-23.140692632779267 + 2.8339175162785867*^-15*I",
      ),
      ("E^(2+Sqrt[2]+I Pi)", "-E^(2 + Sqrt[2])"),
      ("E^(Pi^2+I Pi)", "-E^Pi^2"),
      ("E^(Pi+1+I Pi)", "-E^(1 + Pi)"),
      ("E^(I Sqrt[2]+3+I Pi)", "E^(3 + I*Sqrt[2] + I*Pi)"),
      ("E^(EulerGamma+I Pi)", "-E^EulerGamma"),
      ("E^(Log[3]+I Pi)", "-3"),
      ("E^(Sin[1]+I Pi/2)", "I*E^Sin[1]"),
      ("E^((1+2I)Pi x)", "E^((1 + 2*I)*Pi*x)"),
      ("E^(I+Pi+I Pi)", "E^(I + (1 + I)*Pi)"),
      (
        "Probability[x<2,Distributed[x,GammaDistribution[1/2,3]]]",
        "Erf[Sqrt[2/3]]",
      ),
      (
        "Probability[x<1,Distributed[x,ChiSquareDistribution[1]]]",
        "Erf[1/Sqrt[2]]",
      ),
      (
        "Median[SinghMaddalaDistribution[2,3,4]]",
        "4*(-1 + Sqrt[2])^(1/3)",
      ),
      (
        "Median[BenktanderWeibullDistribution[2,1/2]]",
        "ProductLog[8*E^4]^2/16",
      ),
      ("Median[BenktanderWeibullDistribution[2,1]]", "1 + Log[2]/2"),
      (
        "Quantile[SinghMaddalaDistribution[2,3,4],1/4]",
        "4*(-1 + 2/Sqrt[3])^(1/3)",
      ),
      ("Dot[{{1,2},{3}},x]", "{{1, 2}, {3}} . x"),
      ("MapAt[f,{a,b,c},3;;2]", "{a, b, c}"),
      ("MapAt[f,{a,b,c},4;;3]", "{a, b, c}"),
      ("MapAt[f,{a,b,c},3;;1;;-1]", "{f[a], f[b], f[c]}"),
      ("MapAt[f,{a,b,c},2;;]", "{a, f[b], f[c]}"),
      ("N[Hold[x/3]]", "Hold[x*0.3333333333333333]"),
      ("N[Hold[1/x]]", "Hold[1./x]"),
      ("N[Hold[I]]", "Hold[I]"),
      ("N[Hold[2^x]]", "Hold[2.^x]"),
      ("N[Hold[2^(1/2)]]", "Hold[1.4142135623730951]"),
      ("N[Hold[E^2]]", "Hold[7.38905609893065]"),
      ("N[Hold[(1+2)^2]]", "Hold[9.]"),
      ("N[Hold[2^-1]]", "Hold[0.5]"),
      ("PDF[PoissonDistribution[m],1/2]", "0"),
      ("PDF[GeometricDistribution[p],1/2]", "0"),
      ("PDF[BinomialDistribution[3,p],1/2]", "0"),
      ("PDF[BinomialDistribution[n,p],1/2]", "0"),
      ("PDF[HypergeometricDistribution[3,4,10],1/2]", "0"),
      ("PDF[LogSeriesDistribution[1/3],3/2]", "0"),
      ("PDF[NegativeBinomialDistribution[3,p],1/2]", "0"),
      ("PDF[PoissonDistribution[m],2.5]", "0"),
      ("PDF[SkellamDistribution[1,2],1/2]", "0"),
      ("PDF[PascalDistribution[2,p],5/2]", "0"),
      ("PDF[PoissonDistribution[m],Pi]", "0"),
      ("PDF[PoissonConsulDistribution[2,1/3],1/2]", "0"),
      ("PDF[WaringYuleDistribution[a],1/2]", "0"),
      (
        "Solve[Abs[x]^2-3Abs[x]+2==0,x]",
        "{{x -> -2}, {x -> -1}, {x -> 1}, {x -> 2}}",
      ),
      ("Solve[Abs[x]^2+Abs[x]==-6,x]", "{}"),
      (
        "Solve[x<=4,x,PositiveIntegers]",
        "{{x -> 1}, {x -> 2}, {x -> 3}, {x -> 4}}",
      ),
      (
        "Solve[x<=4,x,NonNegativeIntegers]",
        "{{x -> 0}, {x -> 1}, {x -> 2}, {x -> 3}, {x -> 4}}",
      ),
      ("Solve[x^2<=0,x,Reals]", "{{x -> 0}}"),
      ("Solve[x^2<0,x,Reals]", "{}"),
      ("Solve[x>4&&x<3,x]", "{}"),
      ("Solve[x>=4&&x<=4,x,Reals]", "{{x -> 4}}"),
      ("Solve[x^2<4,x,Integers]", "{{x -> -1}, {x -> 0}, {x -> 1}}"),
      (
        "Sum[3k x^k,{k,m,Infinity}]",
        "(3*x^m*(m + x - m*x))/(-1 + x)^2",
      ),
      ("Sum[k 3^(-k),{k,m,Infinity}]", "(3^(1 - m)*(1 + 2*m))/4"),
      (
        "Sum[2^k/k!,{k,m,Infinity}]",
        "(E^2*(Gamma[m] - Gamma[m, 2]))/Gamma[m]",
      ),
      (
        "Sum[k^3 x^k,{k,m,Infinity}]",
        "(x + 4*x^2 + x^3)/(1 - x)^4 - HarmonicNumber[-1 + m, -3, x]",
      ),
      (
        "Sum[a/k!,{k,m,Infinity}]",
        "a*E - (a*E*Gamma[m, 1])/Gamma[m]",
      ),
      ("Sum[k^2/2^k,{k,m,Infinity}]", "2^(1 - m)*(3 + 2*m + m^2)"),
      (
        "Sum[1/(k 2^k),{k,m,Infinity}]",
        "HurwitzLerchPhi[1/2, 1, m]/2^m",
      ),
      (
        "Factor[(x-1)/x^(1/3)]",
        "((-1 + x^(1/3))*(1 + x^(1/3) + x^(2/3)))/x^(1/3)",
      ),
      ("Factor[a Sqrt[x]+a x]", "a*(1 + Sqrt[x])*Sqrt[x]"),
      ("Factor[x-Sqrt[x] y]", "Sqrt[x]*(Sqrt[x] - y)"),
      ("Factor[Sqrt[x+1]-1]", "-1 + Sqrt[1 + x]"),
      ("Factor[x^(-1/2)-1]", "-((-1 + Sqrt[x])/Sqrt[x])"),
      ("Factor[Sqrt[x]+Sin[x]]", "Sqrt[x] + Sin[x]"),
      (
        "Factor[Sqrt[x] Sqrt[y]-x]",
        "-(Sqrt[x]*(Sqrt[x] - Sqrt[y]))",
      ),
      ("Factor[{x-Sqrt[x],1}]", "{(-1 + Sqrt[x])*Sqrt[x], 1}"),
      (
        r#"VertexList[Graph[{Labeled[1<->2,"a"],2<->3}]]"#,
        "{1, 2, 3}",
      ),
      ("D[{x->x^2,y->1},{{x,y}}]", "{{1 -> 2*x, 0}, {0, 1 -> 0}}"),
      ("Together[x^2/b+x^2]", "((1 + b)*x^2)/b"),
      ("Together[x^2 y/b+x^2 z]", "(x^2*y + b*x^2*z)/b"),
      ("Together[x/b+1+x]", "(b + x + b*x)/b"),
      ("Together[2x/b+2x]", "(2*(1 + b)*x)/b"),
      ("Together[2x/b+4x]", "(2*(1 + 2*b)*x)/b"),
      ("Together[x/b+x+x y]", "(x + b*x + b*x*y)/b"),
      ("Together[x/b+x/b^2]", "((1 + b)*x)/b^2"),
      ("Together[x/b+x/c+x/d]", "((b*c + b*d + c*d)*x)/(b*c*d)"),
      ("Together[x/b-x]", "-(((-1 + b)*x)/b)"),
      ("Together[x^2/b+x^3]", "(x^2 + b*x^3)/b"),
      ("Together[x y/b+x y^2]", "(x*y + b*x*y^2)/b"),
      ("Together[x y/b+x^2 y]", "(x*y + b*x^2*y)/b"),
      ("Together[Sin[x]/b+Sin[x]]", "((1 + b)*Sin[x])/b"),
      ("Together[a/x+a/y]", "(a*(x + y))/(x*y)"),
      ("Together[a/x+b/y]", "(b*x + a*y)/(x*y)"),
      ("Together[a/x+a]", "(a*(1 + x))/x"),
      ("Together[a/(x+1)+a]", "(a*(2 + x))/(1 + x)"),
      ("Together[a x/(x+1)+a]", "(a*(1 + 2*x))/(1 + x)"),
      ("Together[x/(x+1)+x]", "(x*(2 + x))/(1 + x)"),
      ("Together[x/(x+1)+x/(x-1)]", "(2*x^2)/((-1 + x)*(1 + x))"),
      (
        "Together[x^2/(x+1)+x/(x-1)]",
        "(x + x^3)/((-1 + x)*(1 + x))",
      ),
      ("Together[(x+1)/b+(x+1)]", "((1 + b)*(1 + x))/b"),
      ("Together[(x+1)^2/b+(x+1)]", "((1 + x)*(1 + b + x))/b"),
      ("Together[(x+1)/b+(x+1)/c]", "((b + c)*(1 + x))/(b*c)"),
      ("Together[E^x/b+E^x]", "((1 + b)*E^x)/b"),
      ("Together[x/2+x/b]", "((2 + b)*x)/(2*b)"),
      ("Together[x/2+x y/b]", "(x*(b + 2*y))/(2*b)"),
      ("Together[Sqrt[x]/b+Sqrt[x]]", "((1 + b)*Sqrt[x])/b"),
      ("Together[x/b+x/(b c)]", "((1 + c)*x)/(b*c)"),
      ("Together[1/b+1/c]", "(b + c)/(b*c)"),
      ("Together[x/b^2+x^2/b]", "(x + b*x^2)/b^2"),
      ("Together[a b/c+a d]", "(a*b + a*c*d)/c"),
      ("Together[a b/c+a b d]", "(a*b + a*b*c*d)/c"),
      ("Together[a b/c+b d]", "(a*b + b*c*d)/c"),
      ("Together[a x+a x/b+a y]", "(a*x + a*b*x + a*b*y)/b"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      "Expand[-({a}+{b,c})]",
      "{-a} + {-b, -c}",
      &[
        "Thread::tdlen: Objects of unequal length in {a} + {b, c} cannot be combined.",
        "Thread::tdlen: Objects of unequal length in {-a} + {-b, -c} cannot be combined.",
        "Thread::tdlen: Objects of unequal length in {-a} + {-b, -c} cannot be combined.",
        "General::stop: Further output of Thread::tdlen will be suppressed during this calculation.",
      ],
    );
    reports(
      "Solve[Abs[x]^3==4,x]",
      "{{x -> -2^(2/3)}, {x -> 2^(2/3)}}",
      &[
        "Solve::ifun: Inverse functions are being used by Solve, so some solutions may not be found; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[Abs[x]==4,x]",
      "{{x -> -4}, {x -> 4}}",
      &[
        "Solve::ifun: Inverse functions are being used by Solve, so some solutions may not be found; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[Sqrt[Abs[x]]==4,x]",
      "{{x -> -16}, {x -> 16}}",
      &[
        "Solve::ifun: Inverse functions are being used by Solve, so some solutions may not be found; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[2Abs[x]==3,x]",
      "{{x -> -3/2}, {x -> 3/2}}",
      &[
        "Solve::ifun: Inverse functions are being used by Solve, so some solutions may not be found; use Reduce for complete solution information.",
      ],
    );
    reports(
      "MapAt[f,{a,b,c},6;;3]",
      "MapAt[f, {a, b, c}, Span[6, 3]]",
      &["MapAt::take: Cannot take positions 6 through 3 in {a, b, c}."],
    );
    reports(
      "MapAt[f,{a,b,c},4;;5]",
      "MapAt[f, {a, b, c}, Span[4, 5]]",
      &["MapAt::take: Cannot take positions 4 through 5 in {a, b, c}."],
    );
    reports(
      "Residue[Sin[1/z,1/z],{z,0}]",
      "Residue[Sin[z^(-1), z^(-1)], {z, 0}]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    reports(
      "Dot[{{1,2},{3}},{{1,-3},{0,1}}]",
      "{{1, 2}, {3}} . {{1, -3}, {0, 1}}",
      &["Dot::rect: Nonrectangular tensor encountered."],
    );
    reports(
      "Dot[{{1,2},{3}},{1,1}]",
      "{{1, 2}, {3}} . {1, 1}",
      &["Dot::rect: Nonrectangular tensor encountered."],
    );
    reports(
      "Solve[x>=4,x,Integers]",
      "Solve[x >= 4, x, Integers]",
      &[
        "Solve::nsmet: This system cannot be solved with the methods available to Solve. Try Reduce or FindInstance instead.",
      ],
    );
    reports(
      "Solve[x>4,x,Reals]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[2x-1==0,x+1]",
      "Solve[-1 + 2*x == 0, 1 + x]",
      &["Solve::ivar: 1 + x is not a valid variable."],
    );
    reports(
      "Between[15,{6}]",
      "Between[15, {6}]",
      &[
        "Between::pair: Argument {6} is expected to be a pair, a list of pairs or an Interval object.",
      ],
    );
    reports(
      "FindPermutation[head[a,b],List[a,b]]",
      "FindPermutation[head[a, b], {a, b}]",
      &[
        "FindPermutation::norel: Expressions head[a, b] and {a, b} cannot be related by a permutation.",
      ],
    );
    reports(
      "GroupOrder[CyclicGroup[0.5]]",
      "GroupOrder[CyclicGroup[0.5]]",
      &["GroupOrder::grp: CyclicGroup[0.5] is not a valid group."],
    );
    reports(
      "RudinShapiro[Pi]",
      "RudinShapiro[Pi]",
      &[
        "RudinShapiro::nnintprm: Parameter Pi at position 1 in RudinShapiro[Pi] is expected to be a non-negative integer.",
      ],
    );
    reports(
      "ThueMorse[Pi]",
      "ThueMorse[Pi]",
      &[
        "ThueMorse::nnintprm: Parameter Pi at position 1 in ThueMorse[Pi] is expected to be a non-negative integer.",
      ],
    );
    reports(
      "HermiteDecomposition[{{3,1,2,3},{4,1,6}}]",
      "HermiteDecomposition[{{3, 1, 2, 3}, {4, 1, 6}}]",
      &[
        "HermiteDecomposition::matrix: Argument {{3, 1, 2, 3}, {4, 1, 6}} at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    reports(
      "SmithDecomposition[{{3,1,2,3},{4,1,6}}]",
      "SmithDecomposition[{{3, 1, 2, 3}, {4, 1, 6}}]",
      &[
        "SmithDecomposition::matrix: Argument {{3, 1, 2, 3}, {4, 1, 6}} at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    reports(
      "HermiteDecomposition[{1,2}]",
      "HermiteDecomposition[{1, 2}]",
      &[
        "HermiteDecomposition::matrix: Argument {1, 2} at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    reports(
      "TensorContract[{{a,b}},{1,2}]",
      "TensorContract[{{a, b}}, {1, 2}]",
      &[
        "TensorContract::ctdims: Contraction levels {1, 2} have different dimensions {1, 2}.",
      ],
    );
    reports(
      "PolynomialReduce[x^2+1,{x},{x-3}]",
      "PolynomialReduce[1 + x^2, {x}, {-3 + x}]",
      &["General::ivar: -3 + x is not a valid variable."],
    );
    reports(
      "PolynomialReduce[x^2+1,{x},2]",
      "PolynomialReduce[1 + x^2, {x}, 2]",
      &["General::ivar: 2 is not a valid variable."],
    );
    reports(
      "AdjacencyGraph[{{-2,1},{1,0}}]",
      "AdjacencyGraph[Automatic, {{-2, 1}, {1, 0}}]",
      &[
        "AdjacencyGraph::inv: The argument {{-2, 1}, {1, 0}} in AdjacencyGraph[Automatic, {{-2, 1}, {1, 0}}] is not a valid adjacency matrix.",
      ],
    );
    reports(
      "AdjacencyGraph[{{0,1,1},{1,0,1}}]",
      "AdjacencyGraph[Automatic, {{0, 1, 1}, {1, 0, 1}}]",
      &[
        "AdjacencyGraph::matsq: Argument {{0, 1, 1}, {1, 0, 1}} at position 2 is not a nonempty square matrix.",
      ],
    );
    reports(
      "DiscreteRatio[{n,n^4},I]",
      "DiscreteRatio[{n, n^4}, I]",
      &["General::ivar: I is not a valid variable."],
    );
    reports(
      "DiscreteRatio[n^2,3]",
      "DiscreteRatio[n^2, 3]",
      &["General::ivar: 3 is not a valid variable."],
    );
    reports(
      "DifferenceDelta[n^2,3]",
      "DifferenceDelta[n^2, 3]",
      &["General::ivar: 3 is not a valid variable."],
    );
    reports(
      "Integrate[x,3]",
      "Integrate[x, 3]",
      &["Integrate::ilim: Invalid integration variable or limit(s) in 3."],
    );
    reports(
      "AdjacencyGraph[{{0,a},{a,0}}]",
      "AdjacencyGraph[Automatic, {{0, a}, {a, 0}}]",
      &[
        "AdjacencyGraph::inv: The argument {{0, a}, {a, 0}} in AdjacencyGraph[Automatic, {{0, a}, {a, 0}}] is not a valid adjacency matrix.",
      ],
    );
    reports(
      "AdjacencyGraph[{a,b,c},{{0,1},{1,0}}]",
      "AdjacencyGraph[{a, b, c}, {{0, 1}, {1, 0}}]",
      &[
        "AdjacencyGraph::ndims: The arguments {a, b, c} and {{0, 1}, {1, 0}} have incorrect dimensions.",
      ],
    );
    reports(
      "AdjacencyGraph[{a,b},{{0,-1},{1,0}}]",
      "AdjacencyGraph[{a, b}, {{0, -1}, {1, 0}}]",
      &[
        "AdjacencyGraph::inv: The argument {{0, -1}, {1, 0}} in AdjacencyGraph[{a, b}, {{0, -1}, {1, 0}}] is not a valid adjacency matrix.",
      ],
    );
    reports(
      "AdjacencyGraph[{1,2}]",
      "AdjacencyGraph[Automatic, {1, 2}]",
      &[
        "AdjacencyGraph::matsq: Argument {1, 2} at position 2 is not a nonempty square matrix.",
      ],
    );
    reports(
      "AdjacencyGraph[x]",
      "AdjacencyGraph[Automatic, x]",
      &[
        "AdjacencyGraph::matsq: Argument x at position 2 is not a nonempty square matrix.",
      ],
    );
    reports(
      "AdjacencyGraph[{{0,1},{1}}]",
      "AdjacencyGraph[Automatic, {{0, 1}, {1}}]",
      &[
        "AdjacencyGraph::matsq: Argument {{0, 1}, {1}} at position 2 is not a nonempty square matrix.",
      ],
    );
    reports(
      "GroupOrder[SymmetricGroup[x]]",
      "GroupOrder[SymmetricGroup[x]]",
      &["GroupOrder::grp: SymmetricGroup[x] is not a valid group."],
    );
    reports(
      "GroupElements[CyclicGroup[0.5]]",
      "GroupElements[CyclicGroup[0.5]]",
      &["GroupElements::grp: CyclicGroup[0.5] is not a valid group."],
    );
    reports(
      "GroupOrder[DihedralGroup[a]]",
      "GroupOrder[DihedralGroup[a]]",
      &["GroupOrder::grp: DihedralGroup[a] is not a valid group."],
    );
    reports(
      "Between[3,{1,2,3}]",
      "Between[3, {1, 2, 3}]",
      &[
        "Between::pair: Argument {1, 2, 3} is expected to be a pair, a list of pairs or an Interval object.",
      ],
    );
    reports(
      "Between[3,5]",
      "Between[3, 5]",
      &[
        "Between::pair: Argument 5 is expected to be a pair, a list of pairs or an Interval object.",
      ],
    );
    reports(
      "Between[x,{{1,2},{3}}]",
      "Between[x, {{1, 2}, {3}}]",
      &[
        "Between::pair: Argument {{1, 2}, {3}} is expected to be a pair, a list of pairs or an Interval object.",
      ],
    );
    reports(
      "Between[{6}][15]",
      "Between[15, {6}]",
      &[
        "Between::pair: Argument {6} is expected to be a pair, a list of pairs or an Interval object.",
      ],
    );
    reports(
      "FindPermutation[{a,b},{a,c}]",
      "FindPermutation[{a, b}, {a, c}]",
      &[
        "FindPermutation::norel: Expressions {a, b} and {a, c} cannot be related by a permutation.",
      ],
    );
    reports(
      "FindPermutation[{a,b},{a,b,c}]",
      "FindPermutation[{a, b}, {a, b, c}]",
      &[
        "FindPermutation::norel: Expressions {a, b} and {a, b, c} cannot be related by a permutation.",
      ],
    );
    reports(
      "FindPermutation[{a,a},{a,b}]",
      "FindPermutation[{a, a}, {a, b}]",
      &[
        "FindPermutation::norel: Expressions {a, a} and {a, b} cannot be related by a permutation.",
      ],
    );
    reports(
      "TensorContract[{{a,b},{c,d}},{1,3}]",
      "TensorContract[{{a, b}, {c, d}}, {1, 3}]",
      &["TensorContract::contr: Invalid contraction 1."],
    );
    reports(
      "TensorContract[Array[f,{2,3,2}],{{1,2}}]",
      "TensorContract[{{{f[1, 1, 1], f[1, 1, 2]}, {f[1, 2, 1], f[1, 2, 2]}, {f[1, 3, 1], f[1, 3, 2]}}, {{f[2, 1, 1], f[2, 1, 2]}, {f[2, 2, 1], f[2, 2, 2]}, {f[2, 3, 1], f[2, 3, 2]}}}, {{1, 2}}]",
      &[
        "TensorContract::ctdims: Contraction levels {1, 2} have different dimensions {2, 3}.",
      ],
    );
    reports(
      "HermiteDecomposition[{}]",
      "HermiteDecomposition[{}]",
      &[
        "HermiteDecomposition::matrix: Argument {} at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    reports(
      "HermiteDecomposition[{{1,x},{2,3}}]",
      "HermiteDecomposition[{{1, x}, {2, 3}}]",
      &[
        "HermiteDecomposition::latm: The matrix contains an entry that is not rational.",
      ],
    );
    reports(
      "HermiteDecomposition[{{1,1.5},{2,3}}]",
      "HermiteDecomposition[{{1, 1.5}, {2, 3}}]",
      &[
        "HermiteDecomposition::latm: The matrix contains an entry that is not rational.",
      ],
    );
    reports(
      "SmithDecomposition[{{1,x},{2,3}}]",
      "SmithDecomposition[{{1, x}, {2, 3}}]",
      &[
        "SmithDecomposition::latm: The matrix contains an entry that is not rational.",
      ],
    );
    reports(
      "Residue[Cos[x,2],{x,0}]",
      "Residue[Cos[x, 2], {x, 0}]",
      &["Cos::argx: Cos called with 2 arguments; 1 argument is expected."],
    );
    reports(
      "Dot[{1,1},{{1,2},{3}}]",
      "{1, 1} . {{1, 2}, {3}}",
      &["Dot::rect: Nonrectangular tensor encountered."],
    );
    reports(
      "Dot[{1,{2}},{1,2}]",
      "{1, {2}} . {1, 2}",
      &["Dot::rect: Nonrectangular tensor encountered."],
    );
    reports(
      "Dot[{{1,2},3},{1,2}]",
      "{{1, 2}, 3} . {1, 2}",
      &["Dot::rect: Nonrectangular tensor encountered."],
    );
    reports(
      "MapAt[f,{a,b,c},{1;;4}]",
      "MapAt[f, {a, b, c}, {Span[1, 4]}]",
      &["MapAt::take: Cannot take positions 1 through 4 in {a, b, c}."],
    );
    reports(
      "MapAt[f,{a,b,c},1;;5;;2]",
      "MapAt[f, {a, b, c}, Span[1, 5, 2]]",
      &["MapAt::take: Cannot take positions 1 through 5 in {a, b, c}."],
    );
    reports(
      "MapAt[f,{a,b,c},-5;;2]",
      "MapAt[f, {a, b, c}, Span[-5, 2]]",
      &["MapAt::take: Cannot take positions -5 through 2 in {a, b, c}."],
    );
    reports(
      "MapAt[f,{{a,b},{c,d}},{1,2;;4}]",
      "MapAt[f, {{a, b}, {c, d}}, {1, Span[2, 4]}]",
      &["MapAt::take: Cannot take positions 2 through 4 in {a, b}."],
    );
    reports(
      "MapAt[f,{a,b,c},0;;2]",
      "MapAt[f, {a, b, c}, Span[0, 2]]",
      &["MapAt::take: Cannot take positions 0 through 2 in {a, b, c}."],
    );
    reports(
      "ReplaceAt[{a,b,c},x_->1,5;;6]",
      "ReplaceAt[{a, b, c}, x_ -> 1, Span[5, 6]]",
      &["MapAt::take: Cannot take positions 5 through 6 in {a, b, c}."],
    );
    reports(
      "Solve[2Abs[x]^3+1==4,x]",
      "{{x -> -(3/2)^(1/3)}, {x -> (3/2)^(1/3)}}",
      &[
        "Solve::ifun: Inverse functions are being used by Solve, so some solutions may not be found; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[Abs[x]^3==a,x]",
      "{{x -> -a^(1/3)}, {x -> a^(1/3)}}",
      &[
        "Solve::ifun: Inverse functions are being used by Solve, so some solutions may not be found; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[1/Abs[x]==2,x]",
      "{{x -> -1/2}, {x -> 1/2}}",
      &[
        "Solve::ifun: Inverse functions are being used by Solve, so some solutions may not be found; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[Abs[x]^3==8,x]",
      "{{x -> -2}, {x -> 2}}",
      &[
        "Solve::ifun: Inverse functions are being used by Solve, so some solutions may not be found; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[x==1,1+x]",
      "Solve[x == 1, 1 + x]",
      &["Solve::ivar: 1 + x is not a valid variable."],
    );
    reports(
      "Solve[Sqrt[x]==2,Sqrt[x]]",
      "Solve[Sqrt[x] == 2, Sqrt[x]]",
      &["Solve::ivar: Sqrt[x] is not a valid variable."],
    );
    reports(
      "Solve[x y==2,x y]",
      "Solve[x*y == 2, x*y]",
      &["Solve::ivar: x y is not a valid variable."],
    );
    reports(
      "Solve[{x==1,y==2},{x,1+y}]",
      "Solve[{x == 1, y == 2}, {x, 1 + y}]",
      &["Solve::ivar: 1 + y is not a valid variable."],
    );
    reports(
      "Solve[x>4,x]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[x>4&&x<7,x,Reals]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[x^2<1,x,Reals]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[x+y>4,{x,y},Reals]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[x^2(x-1)>=0,x,Reals]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[x!=2,x]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[x!=2,x,Reals]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[x>4,x,Complexes]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[Abs[x]<1,x,Reals]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[x>4,x,Rationals]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[x>4,x,Integers]",
      "Solve[x > 4, x, Integers]",
      &[
        "Solve::nsmet: This system cannot be solved with the methods available to Solve. Try Reduce or FindInstance instead.",
      ],
    );
    reports(
      "Solve[x^2>4,x,Integers]",
      "Solve[x^2 > 4, x, Integers]",
      &[
        "Solve::nsmet: This system cannot be solved with the methods available to Solve. Try Reduce or FindInstance instead.",
      ],
    );
    reports(
      "Solve[x>4,{x,y}]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[1<x<3,x]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "NSolve[x>4,x,Reals]",
      "{{}}",
      &[
        "NSolve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "VertexList[Graph[{1,2,3}]]",
      "VertexList[Graph[{1, 2, 3}]]",
      &[
        "VertexList::graph: A graph object is expected at position 1 in VertexList[Graph[{1, 2, 3}]].",
      ],
    );
  }

  // Integers within bounds on absolute values, and Between with a CenteredInterval.
  #[test]
  fn integers_of_absolute_bounds_and_centered_intervals() {
    for (input, expected) in [
      (
        "Product[1-1/(2k)^2,{k,1,n}]",
        "(2*Gamma[1/2 + n]*Gamma[3/2 + n])/(Pi*Gamma[1 + n]^2)",
      ),
      (
        "Product[(k+1/2)/k^2,{k,1,n}]",
        "(2*Gamma[3/2 + n])/(Sqrt[Pi]*Gamma[1 + n]^2)",
      ),
      (
        "Product[1/(k(k+1/3)),{k,1,n}]",
        "Gamma[4/3]/(Gamma[1 + n]*Gamma[4/3 + n])",
      ),
      ("Product[x/k,{k,1,n}]", "x^n/n!"),
      ("Product[x/k^3,{k,2,n}]", "x^(-1 + n)/n!^3"),
      (
        "Solve[Abs[x]>1&&Abs[x]<4,x,Integers]",
        "{{x -> -3}, {x -> -2}, {x -> 2}, {x -> 3}}",
      ),
      (
        "Reduce[Abs[x]>1&&Abs[x]<4,x,Integers]",
        "x == -3 || x == -2 || x == 2 || x == 3",
      ),
      (
        "Reduce[Abs[x]>1,x,Integers]",
        "Element[x, Integers] && (x <= -2 || x >= 2)",
      ),
      (
        "Reduce[Abs[x]>1&&x<4,x,Integers]",
        "x == 2 || x == 3 || (Element[x, Integers] && x <= -2)",
      ),
      (
        "Reduce[Abs[x]>1&&x>-4,x,Integers]",
        "x == -3 || x == -2 || (Element[x, Integers] && x >= 2)",
      ),
      (
        "Reduce[Abs[x-1/2]>3,x,Integers]",
        "Element[x, Integers] && (x <= -3 || x >= 4)",
      ),
      (
        "Reduce[Abs[x]>=1/2&&Abs[x]<=1,x,Integers]",
        "x == -1 || x == 1",
      ),
      (
        "Reduce[Abs[x]>1/4,x,Integers]",
        "Element[x, Integers] && (x <= -1 || x >= 1)",
      ),
      ("Reduce[Abs[x]>-1,x,Integers]", "Element[x, Integers]"),
      (
        "Reduce[1/3<x<2/3||x>9/2,x,Integers]",
        "Element[x, Integers] && x >= 5",
      ),
      ("Reduce[Abs[x]<1/2||x==5,x,Integers]", "x == 0 || x == 5"),
      ("Between[Interval[{3, 4}], CenteredInterval[5, 3]]", "True"),
      ("Between[7,CenteredInterval[5,3]]", "True"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      r#"NSolveValues[x==1,"abc"]"#,
      "NSolveValues[x == 1, abc]",
      &["NSolveValues::ivar: abc is not a valid variable."],
    );
    reports(
      "Between[3,CenteredInterval[x,3]]",
      "Between[3, CenteredInterval[x, 3]]",
      &[
        "CenteredInterval::cen: x is not a valid specification of interval center.",
        "Between::pair: Argument CenteredInterval[x, 3] is expected to be a pair, a list of pairs or an Interval object.",
      ],
    );
    reports(
      "Between[3,x]",
      "Between[3, x]",
      &[
        "Between::pair: Argument x is expected to be a pair, a list of pairs or an Interval object.",
      ],
    );
  }

  // Mutations of seed 6.
  #[test]
  fn mutations_of_seed_6() {
    for (input, expected) in [
      (
        "Variance[MaxwellDistribution[(x+1)]]",
        "((-8 + 3*Pi)*(1 + x)^2)/Pi",
      ),
      ("Variance[ExponentialDistribution[x+1]]", "(1 + x)^(-2)"),
      (
        "Variance[RayleighDistribution[x+1]]",
        "(2 - Pi/2)*(1 + x)^2",
      ),
      ("Variance[LaplaceDistribution[m,x+1]]", "2*(1 + x)^2"),
      (
        "Variance[LogisticDistribution[m,x+1]]",
        "(Pi^2*(1 + x)^2)/3",
      ),
      ("Mean[MaxwellDistribution[x+1]]", "2*Sqrt[2/Pi]*(1 + x)"),
      ("Variance[GammaDistribution[a,x+1]]", "a*(1 + x)^2"),
      (
        "Kurtosis[MaxwellDistribution[x+1]]",
        "(-192 + Pi*(16 + 15*Pi))/(8 - 3*Pi)^2",
      ),
      (
        r#"MatchQ[<|"a"->3,"b"->2|>,KeyValuePattern[{"a"->_,"a"->_,"b"->_}]]"#,
        "False",
      ),
      (
        r#"MatchQ[<|"a"->3,"b"->2|>,KeyValuePattern[{"a"->_,"a"->_}]]"#,
        "False",
      ),
      (
        r#"MatchQ[<|"a"->3,"b"->2|>,KeyValuePattern[{_->_,_->_}]]"#,
        "True",
      ),
      (
        r#"MatchQ[<|"a"->3,"b"->2|>,KeyValuePattern[{_->_,_->_,_->_}]]"#,
        "False",
      ),
      (
        r#"MatchQ[{"a"->3,"a"->2},KeyValuePattern[{"a"->_,"a"->_}]]"#,
        "True",
      ),
      (
        r#"MatchQ[<|"a"->3,"b"->2|>,KeyValuePattern[{_->3,"a"->_}]]"#,
        "False",
      ),
      (
        r#"MatchQ[<|"a"->3,"b"->2|>,KeyValuePattern[{_->_,"a"->_}]]"#,
        "False",
      ),
      (
        "PDF[ProductDistribution[NormalDistribution[],ExponentialDistribution[2]],{0,y}]",
        "Piecewise[{{Sqrt[2/Pi]/E^(2*y), y >= 0}}, 0]",
      ),
      (
        "PDF[ProductDistribution[NormalDistribution[],NormalDistribution[]],{0,0}]",
        "1/(2*Pi)",
      ),
      (
        "InverseLaplaceTransform[2/s^3,t,s]",
        "2*InverseLaplaceTransform[s^(-3), t, s]",
      ),
      (
        "InverseLaplaceTransform[s,t,s]",
        "InverseLaplaceTransform[s, t, s]",
      ),
      ("InverseLaplaceTransform[a,t,s]", "a*DiracDelta[s]"),
      (
        "InverseLaplaceTransform[1/(p+q),{2,3},{x,y}]",
        "(DiracDelta[x]*DiracDelta[y])/(p + q)",
      ),
      (
        "InverseLaplaceTransform[1/(p+q),2,x]",
        "DiracDelta[x]/(p + q)",
      ),
      (
        "InverseLaplaceTransform[1/s,1,s]",
        "InverseLaplaceTransform[s^(-1), 1, s]",
      ),
      ("LaplaceTransform[t^2,s,t]", "t"),
      ("FourierTransform[t^2,w,t]", "FourierTransform[t^2, w, t]"),
      (
        "ContinuedFraction[Sqrt[25],Sqrt[12]]",
        "ContinuedFraction[5, 2*Sqrt[3]]",
      ),
      ("ContinuedFraction[5,x]", "ContinuedFraction[5, x]"),
      ("BooleanTable[p&&q,{p,1}]", "{q, q, False, False}"),
      ("SatisfiabilityInstances[p||q,{p},1]", "{{True}}"),
      ("SatisfiableQ[p||q,{p}]", "True"),
      ("FindRoot[x^2-2,{x,1,0,3}]", "{x -> 1.4142135623730951}"),
      ("Sum[k,3]", "Sum[k, 3]"),
      (
        "RiemannR[1.5+I]",
        "1.3324367394020404 + 0.5220926889611722*I",
      ),
      ("RiemannR[0]", "RiemannR[0]"),
      (
        "Median[ErlangDistribution[k,l]]",
        "InverseGammaRegularized[k, 0, 1/2]/l",
      ),
      (
        "Median[ErlangDistribution[2,l]]",
        "InverseGammaRegularized[2, 0, 1/2]/l",
      ),
      (
        "Median[GammaDistribution[k,l]]",
        "l*InverseGammaRegularized[k, 0, 1/2]",
      ),
      (
        "Quantile[ErlangDistribution[k,l],1/3]",
        "InverseGammaRegularized[k, 0, 1/3]/l",
      ),
      ("CDF[HypergeometricDistribution[20,49,100],25]", "1"),
      ("CDF[HypergeometricDistribution[20,49,100],-1]", "0"),
      ("CDF[HypergeometricDistribution[20,90,100],5]", "0"),
      ("CDF[HypergeometricDistribution[20,90,100],20]", "1"),
      ("CDF[HypergeometricDistribution[5,4,10],2]", "31/42"),
      (
        r#"HazardFunction[JohnsonDistribution["SB",0,1,6,1],1/2]"#,
        "0",
      ),
      (
        r#"HazardFunction[JohnsonDistribution["SB",0,1,6,1],8]"#,
        "0",
      ),
      (
        "HazardFunction[NegativeMultinomialDistribution[5,{1/5,2/5}],{3/2,2}]",
        "0",
      ),
      (
        "HazardFunction[NegativeMultinomialDistribution[5,{1/5,2/5}],{-1,2}]",
        "0",
      ),
      ("DistanceMatrix[{},{}]", "{}"),
      ("Abs[r*Cos[1]*x]", "Abs[r*x]*Cos[1]"),
      ("Abs[2 Pi x]", "2*Pi*Abs[x]"),
      ("Abs[x Log[3]]", "Abs[x]*Log[3]"),
      ("Abs[x y Sin[4]]", "-(Abs[x*y]*Sin[4])"),
      ("Abs[x Sqrt[2]]", "Sqrt[2]*Abs[x]"),
      ("Abs[x (1-Sqrt[2])]", "(-1 + Sqrt[2])*Abs[x]"),
      ("Abs[x E^2/3]", "(E^2*Abs[x])/3"),
      ("Abs[(1+I)x]", "Sqrt[2]*Abs[x]"),
      (
        "Conjugate[b/Log[2]^a^(-1)]",
        "Conjugate[b]/Log[2]^Conjugate[a]^(-1)",
      ),
      ("Conjugate[2^x]", "2^Conjugate[x]"),
      ("Conjugate[Pi^x]", "Pi^Conjugate[x]"),
      ("Conjugate[x^2]", "Conjugate[x]^2"),
      ("Conjugate[E^x]", "E^Conjugate[x]"),
      ("Conjugate[x^y]", "Conjugate[x^y]"),
      ("Conjugate[a b]", "Conjugate[a*b]"),
      ("Conjugate[a 2^x]", "2^Conjugate[x]*Conjugate[a]"),
      ("Conjugate[a^(1/2)]", "Conjugate[Sqrt[a]]"),
      ("Conjugate[(-2)^x]", "Conjugate[(-2)^x]"),
      ("Conjugate[a/b]", "Conjugate[a]/Conjugate[b]"),
      ("SumConvergence[0,n]", "True"),
      ("SumConvergence[3,n]", "False"),
      ("Delete[1][{a,b,c}]", "{b, c}"),
      ("Insert[x,2][{a,b,c}]", "{a, x, b, c}"),
      ("ReplacePart[2->x][{a,b,c}]", "{a, x, c}"),
      ("Default[Plus,Plus]", "Default[Plus, Plus]"),
      ("Default[Plus,1]", "0"),
      ("Default[Plus]", "0"),
      ("Default[Times,x]", "Default[Times, x]"),
      ("LeastSquares[{{1,1},{1,2},{-1,3}},{1,2,2}]", "{1/3, 11/14}"),
      (
        "ListCorrelate[{a,b},{x,y,z},{-3,1}]",
        "{a*y + b*z, b*x + a*z}",
      ),
      ("Area[Disk[{2.5,0},r]]", "3.141592653589793*r^2"),
      ("Area[Disk[{0,0},2.]]", "12.566370614359172"),
      ("Volume[Ball[{1.,0,0},r]]", "4.1887902047863905*r^3"),
      ("Area[Circle[{2.5,0},r]]", "Undefined"),
      ("ArcLength[Circle[{2.5,0},r]]", "6.283185307179586*r"),
      ("RegionMeasure[Disk[{2.5,0},r]]", "3.141592653589793*r^2"),
      ("Conjugate[b/Sqrt[a]]", "Conjugate[b/Sqrt[a]]"),
      ("Conjugate[a b/c]", "Conjugate[a*b]/Conjugate[c]"),
      ("Conjugate[a b/c^2]", "Conjugate[a*b]/Conjugate[c]^2"),
      ("Conjugate[a b c^2]", "Conjugate[a*b]*Conjugate[c]^2"),
      ("Conjugate[a b E^x]", "E^Conjugate[x]*Conjugate[a*b]"),
      ("Conjugate[f[x] g[y]/2]", "Conjugate[f[x]*g[y]]/2"),
      ("Conjugate[a/(b+c)]", "Conjugate[a]/Conjugate[b + c]"),
      ("Conjugate[1/(b+I)]", "(-I + Conjugate[b])^(-1)"),
      ("Conjugate[a^x b]", "Conjugate[a^x*b]"),
      ("Conjugate[1/a]", "Conjugate[a]^(-1)"),
      ("Conjugate[Sqrt[a]/b]", "Conjugate[Sqrt[a]]/Conjugate[b]"),
      ("Abs[a/2]", "Abs[a]/2"),
      ("Abs[a (Sqrt[2]-2)/3]", "((2 - Sqrt[2])*Abs[a])/3"),
      ("Abs[(3+4I) a b]", "5*Abs[a*b]"),
      ("Abs[a (1+I Pi)]", "Sqrt[1 + Pi^2]*Abs[a]"),
      ("Abs[a Log[1/2]]", "Abs[a]*Log[2]"),
      ("Abs[a (-1)^(1/3)]", "Abs[a]"),
      (
        "ListConvolve[{a,b},{x,y,z},{1,5}]",
        "{a*x + b*z, b*x + a*y, b*y + a*z, a*x + b*z, b*x + a*y, b*y + a*z, a*x + b*z}",
      ),
      (
        "ListConvolve[{a,b},{x,y,z},{3,2}]",
        "{b*y + a*z, a*x + b*z}",
      ),
      (
        "ListConvolve[{a,b},{x,y,z},3]",
        "{b*y + a*z, a*x + b*z, b*x + a*y}",
      ),
      (
        "ListCorrelate[{a,b},{x,y,z},3]",
        "{a*y + b*z, b*x + a*z, a*x + b*y}",
      ),
      (
        "ListCorrelate[{a,b},{x,y,z},4]",
        "{a*x + b*y, a*y + b*z, b*x + a*z}",
      ),
      (
        "ListCorrelate[{a,b},{x,y,z},{3,1},p]",
        "{a*p + b*p, a*p + b*x, a*x + b*y, a*y + b*z, b*p + a*z}",
      ),
      ("FunctionExpand[Sin[x],x+1]", "Sin[x]"),
      ("ArrayDot[{{1,2},{3,4}},{{1,2},{3,4}},2]", "30"),
      (
        "CellularAutomaton[30,{{1},0},{{3,6}}]",
        "{{0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0}, {0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0}, {0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0}, {1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1}}",
      ),
      (
        "AffineTransform[{{1,2},{3,4}}]",
        "TransformationFunction[{{1, 2, 0}, {3, 4, 0}, {0, 0, 1}}]",
      ),
      ("Differences[x,2]", "Differences[x, 2]"),
      (r#"BioSequence["DNA",x]"#, "BioSequence[DNA, x]"),
      ("Cycles[{{1,x}}]", "Cycles[{{1, x}}]"),
      ("Variables[False]", "{False}"),
      (r#"Variables["a"]"#, "{a}"),
      (r#"Variables[{"a",x,True}]"#, "{a, True, x}"),
      ("Variables[1.5]", "{}"),
      (r#"Variables[x+"a"]"#, "{x}"),
      ("FiniteGroupCount[x]", "FiniteGroupCount[x]"),
      ("Reduce[Conjugate[x]!=2,x,Reals]", "x < 2 || x > 2"),
      ("Reduce[Conjugate[x]<=3,x,Reals]", "x <= 3"),
      ("Apart[a-b a]", "a - a*b"),
      ("Apart[a x+a y]", "a*x + a*y"),
      ("PERTDistribution[{0},-2]", "PERTDistribution[{0}, -2]"),
      (
        "PDF[PERTDistribution[{0},-2],x]",
        "PDF[PERTDistribution[{0}, -2], x]",
      ),
      (
        "PDF[PERTDistribution[m,{a,b}],x]",
        "PDF[PERTDistribution[m, {a, b}], x]",
      ),
      ("CompleteGraph[x]", "CompleteGraph[x]"),
      ("PathGraph[5]", "PathGraph[5]"),
      ("PermutationProduct[{2,1},{1,3,2}]", "{3, 1, 2}"),
      ("PermutationProduct[x,{1,3,2}]", "x  {1, 3, 2}"),
      ("FunctionContinuous[1/x,x]", "False"),
      (
        "MultinormalDistribution[{-1,0},{{4,1},{1,1,9}}]",
        "MultinormalDistribution[{-1, 0}, {{4, 1}, {1, 1, 9}}]",
      ),
      ("Solve[2.x==3,x]", "{{x -> 1.5}}"),
      ("Mod[5,Infinity]", "5"),
      (
        "LogLikelihood[ExponentialDistribution[a],SparseArray[{1,0,3,0,5}]]",
        "-9*a + 5*Log[a]",
      ),
      ("RealExponent[7,x]", "RealExponent[7, x]"),
      (r#"StringCases["the cat","c",0]"#, "{}"),
      (
        r#"StringReplace["a<b",RegularExpression["\\<"]->"-"]"#,
        "a-b",
      ),
      ("Normal[ConditionalExpression[x,y>0]]", "x"),
      ("Normal[{x->ConditionalExpression[a,b>0]}]", "{x -> a}"),
      ("D[Sin[x],x,NonConstants->{a}]", "Cos[x]"),
      ("Simplify[4Sqrt[2]-8Sqrt[30]]", "4*Sqrt[2] - 8*Sqrt[30]"),
      ("Simplify[2 a-4 b]", "2*(a - 2*b)"),
      ("FullSimplify[2Sqrt[2]-4]", "2*(-2 + Sqrt[2])"),
      ("Simplify[1-x-y>0]", "x + y < 1"),
      ("Simplify[1-x>0]", "x < 1"),
      ("Simplify[2-2x-y>0]", "2*x + y < 2"),
      ("Simplify[x-y>0]", "x > y"),
      ("Simplify[1-x-y==0]", "x + y == 1"),
      ("Det[{{1,2},{-1,4}},Modulus->5]", "1"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      "SparseArray[{1->2},x]",
      "SparseArray[{1 -> 2}, x]",
      &[
        "SparseArray::adims: Array dimension specification x should be Automatic, a non-negative machine integer or a list of non-negative machine integers.",
      ],
    );
    reports(
      "SparseArray[{1->2},-3]",
      "SparseArray[{1 -> 2}, -3]",
      &[
        "SparseArray::adims: Array dimension specification -3 should be Automatic, a non-negative machine integer or a list of non-negative machine integers.",
      ],
    );
    reports(
      "SparseArray[{1->2},{2.5}]",
      "SparseArray[{1 -> 2}, {2.5}]",
      &[
        "SparseArray::adims: Array dimension specification {2.5} should be Automatic, a non-negative machine integer or a list of non-negative machine integers.",
      ],
    );
    reports(
      "ContinuedFraction[5,-1]",
      "ContinuedFraction[5, -1]",
      &[
        "ContinuedFraction::intpm: Positive machine-sized integer expected at position 2 in ContinuedFraction[5, -1].",
      ],
    );
    reports(
      "ContinuedFraction[Pi,2.5]",
      "ContinuedFraction[Pi, 2.5]",
      &[
        "ContinuedFraction::intpm: Positive machine-sized integer expected at position 2 in ContinuedFraction[Pi, 2.5].",
      ],
    );
    reports(
      "ContinuedFraction[Pi,0]",
      "ContinuedFraction[Pi, 0]",
      &[
        "ContinuedFraction::intpm: Positive machine-sized integer expected at position 2 in ContinuedFraction[Pi, 0].",
      ],
    );
    reports(
      "MapThread[f,{{{a,b},{c,d}},{{e,f},{g,h}}},(2.5)]",
      "MapThread[f, {{{a, b}, {c, d}}, {{e, f}, {g, h}}}, 2.5]",
      &[
        "MapThread::intnm: Non-negative machine-sized integer expected at position 3 in MapThread[f, {{{a, b}, {c, d}}, {{e, f}, {g, h}}}, 2.5].",
      ],
    );
    reports(
      "MapThread[f,{{a,b},{c,d}},-1]",
      "MapThread[f, {{a, b}, {c, d}}, -1]",
      &[
        "MapThread::intnm: Non-negative machine-sized integer expected at position 3 in MapThread[f, {{a, b}, {c, d}}, -1].",
      ],
    );
    reports(
      "MapThread[f,{{a,b},{c,d}},x]",
      "MapThread[f, {{a, b}, {c, d}}, x]",
      &[
        "MapThread::intnm: Non-negative machine-sized integer expected at position 3 in MapThread[f, {{a, b}, {c, d}}, x].",
      ],
    );
    reports(
      "BooleanTable[p&&q,{p,q},p&&q]",
      "BooleanTable[p && q, {p, q}, p && q]",
      &["BooleanTable::bvar: p && q is not a valid Boolean variable."],
    );
    reports(
      "BooleanTable[p&&q,p&&q]",
      "BooleanTable[p && q, p && q]",
      &["BooleanTable::bvar: p && q is not a valid Boolean variable."],
    );
    reports(
      "SatisfiabilityInstances[p||q,{p},2]",
      "SatisfiabilityInstances[p || q, {p}, 2]",
      &[
        "SatisfiabilityInstances::boolv: p || q is not Boolean valued at {False}.",
      ],
    );
    reports(
      "TautologyQ[p||q,{p}]",
      "TautologyQ[p || q, {p}]",
      &["TautologyQ::boolv: !(p || q) is not Boolean valued at {False}."],
    );
    reports(
      "FindRoot[Sin[x]-0.5,{x,10,0,1.2}]",
      "FindRoot[Sin[x] - 0.5, {x, 10, 0, 1.2}]",
      &[
        "FindRoot::streg: The starting point {10.} is not in the search region {{0.}, {1.2}}.",
        "FindRoot::streg: The starting point {10.} is not in the search region {{0.}, {1.2}}.",
        "FindRoot::streg: The starting point {10.} is not in the search region {{0.}, {1.2}}.",
        "General::stop: Further output of FindRoot::streg will be suppressed during this calculation.",
      ],
    );
    reports(
      "FindRoot[x^2-2,{x,1,2,3}]",
      "FindRoot[x^2 - 2, {x, 1, 2, 3}]",
      &[
        "FindRoot::streg: The starting point {1.} is not in the search region {{2.}, {3.}}.",
        "FindRoot::streg: The starting point {1.} is not in the search region {{2.}, {3.}}.",
        "FindRoot::streg: The starting point {1.} is not in the search region {{2.}, {3.}}.",
        "General::stop: Further output of FindRoot::streg will be suppressed during this calculation.",
      ],
    );
    reports(
      "Product[i,{1,3},{j,1,i}]",
      "Product[i, {1, 3}, {j, 1, i}]",
      &[
        "Product::itraw: Raw object 1 cannot be used as an iterator.",
        "Product::vloc: The variable 1 cannot be localized so that it can be assigned to numerical values.",
      ],
    );
    reports(
      "Product[i,{1,3}]",
      "Product[i, {1, 3}]",
      &[
        "Product::itraw: Raw object 1 cannot be used as an iterator.",
        "Product::vloc: The variable 1 cannot be localized so that it can be assigned to numerical values.",
      ],
    );
    reports(
      "Product[r^n,{4,1,-1}]",
      "Product[r^n, {4, 1, -1}]",
      &[
        "Product::itraw: Raw object 4 cannot be used as an iterator.",
        "Product::vloc: The variable 4 cannot be localized so that it can be assigned to numerical values.",
      ],
    );
    reports(
      "Sum[k,x+1]",
      "Sum[k, x + 1]",
      &[
        "Sum::vloc: The variable x + 1 cannot be localized so that it can be assigned to numerical values.",
      ],
    );
    reports(
      "Sum[k,{x+1,3}]",
      "Sum[k, {x + 1, 3}]",
      &[
        "Sum::write: Tag Plus in x + 1 is Protected.",
        "Sum::vloc: The variable x + 1 cannot be localized so that it can be assigned to numerical values.",
      ],
    );
    reports(
      "Product[k,x+1]",
      "Product[k, x + 1]",
      &[
        "Product::vloc: The variable x + 1 cannot be localized so that it can be assigned to numerical values.",
      ],
    );
    reports(
      "DistanceMatrix[x]",
      "DistanceMatrix[x]",
      &[
        "DistanceMatrix::mlmpty: The dataset should contain at least one informative example (non-missing) for training.",
      ],
    );
    reports(
      r#"StringPart[{5},"abcdefgh"]"#,
      "StringPart[{5}, abcdefgh]",
      &[
        "StringPart::pkspec1: The expression abcdefgh cannot be used as a part specification.",
      ],
    );
    reports(
      "StringPart[{5,6},2]",
      "StringPart[{5, 6}, 2]",
      &[
        "StringPart::strse: A string or list of strings is expected at position 1 in StringPart[{5, 6}, 2].",
      ],
    );
    reports(
      r#"AlphabeticOrder[][a,"c"]"#,
      "AlphabeticOrder[][a, c]",
      &["AlphabeticOrder::nstr: The argument a is not a string."],
    );
    reports(
      "AlphabeticOrder[][1,2]",
      "AlphabeticOrder[][1, 2]",
      &["AlphabeticOrder::nstr: The argument 1 is not a string."],
    );
    reports(
      r#"AlphabeticOrder["Spanish"][a,"c"]"#,
      "AlphabeticOrder[Spanish][a, c]",
      &["AlphabeticOrder::nstr: The argument a is not a string."],
    );
    reports(
      r#"AlphabeticOrder[a,"c"]"#,
      "AlphabeticOrder[a, c]",
      &["AlphabeticOrder::nstr: The argument a is not a string."],
    );
    reports(
      "Delete[4][{a,b,c}]",
      "Delete[4][{a, b, c}]",
      &["Delete::partw: Part {4} of {a, b, c} does not exist."],
    );
    reports(
      "Fit[{{1,2,3},{1,1,1}}]",
      "Fit[{{1, 2, 3}, {1, 1, 1}}]",
      &[
        "Fit::dmrv: If the number of argument to Fit is fewer than 3, the first argument should be a list {designMatrix, response}.",
      ],
    );
    reports(
      "Fit[{{{1,1},{1,2},{-1,3}},{1,2,x}}]",
      "Fit[{{{1, 1}, {1, 2}, {-1, 3}}, {1, 2, x}}]",
      &[
        "Fit::dmrv: If the number of argument to Fit is fewer than 3, the first argument should be a list {designMatrix, response}.",
      ],
    );
    reports(
      "ListCorrelate[{1.,2.},{3.,4.,5.},{1,100}]",
      "{}",
      &[
        "ListCorrelate::nlen: The end conditions cannot be satisfied. A zero-length list will be returned.",
      ],
    );
    reports(
      "ListCorrelate[{a,b},{x,y,z},{1,5}]",
      "{}",
      &[
        "ListCorrelate::nlen: The end conditions cannot be satisfied. A zero-length list will be returned.",
      ],
    );
    reports(
      "ListConvolve[{x,y},{a,b,c,d},{1,-1,2}]",
      "ListConvolve[{x, y}, {a, b, c, d}, {1, -1, 2}]",
      &[
        "ListConvolve::depth: The dimension 3 of the overhang parameters exceeds the rectangular rank of the kernel, 1.",
      ],
    );
    reports(
      "FromCoefficientRules[{{2,0}->1,{1}->1},{x,y}]",
      "FromCoefficientRules[{{2, 0} -> 1, {1} -> 1}, {x, y}]",
      &[
        "FromCoefficientRules::plen: Lists {1} and {x, y} must have the same length.",
      ],
    );
    reports(
      "FromCoefficientRules[{{2,0}->1},{x}]",
      "FromCoefficientRules[{{2, 0} -> 1}, {x}]",
      &[
        "FromCoefficientRules::plen: Lists {2, 0} and {x} must have the same length.",
      ],
    );
    reports(
      "ListConvolve[{a,b},{x,y,z},{5,1}]",
      "{}",
      &[
        "ListConvolve::nlen: The end conditions cannot be satisfied. A zero-length list will be returned.",
      ],
    );
    reports(
      "ListCorrelate[{a,b},{x,y,z},0]",
      "ListCorrelate[{a, b}, {x, y, z}, 0]",
      &[
        "ListCorrelate::ohp: Overhang parameters in 0 must be nonzero machine-sized integers or lists of nonzero machine-sized integers.",
      ],
    );
    reports(
      "ListConvolve[{a,b},{x,y,z},0]",
      "ListConvolve[{a, b}, {x, y, z}, 0]",
      &[
        "ListConvolve::ohp: Overhang parameters in 0 must be nonzero machine-sized integers or lists of nonzero machine-sized integers.",
      ],
    );
    reports(
      r#"CharacterName["a","a"]"#,
      "CharacterName[a, a]",
      &[
        "CharacterName::nat: The argument a is not a known character name type.",
      ],
    );
    reports(
      r#"CharacterName["a","Unicode"]"#,
      "CharacterName[a, Unicode]",
      &[
        "CharacterName::nat: The argument Unicode is not a known character name type.",
      ],
    );
    reports(
      "SeriesData[x,0,0,4,3]",
      "SeriesData[x, 0, 0, 4, 3]",
      &[
        "SeriesData::sdatc: Coefficient specification 0 in SeriesData[x, 0, 0, 4, 3] is not a list.",
      ],
    );
    reports(
      "SeriesData[x,0,5]",
      "SeriesData[x, 0, 5]",
      &[
        "SeriesData::sdatc: Coefficient specification 5 in SeriesData[x, 0, 5] is not a list.",
      ],
    );
    reports(
      "TreeCases[Tree[1,{Tree[2,None],Tree[3,None]}],_Integer,_Integer]",
      "TreeCases[Tree[1, {Tree[2, None], Tree[3, None]}], _Integer, _Integer]",
      &[
        "TreeCases::level: Level specification _Integer is not of the form n, {n} or {m, n}.",
      ],
    );
    reports(
      "FunctionExpand[Sin[x],10]",
      "Sin[x]",
      &["FunctionExpand::bass: 10 is not a well-formed assumption."],
    );
    reports(
      "ArrayDot[{{1,2,3}},{{1},{2},{3}},2]",
      "ArrayDot[{{1, 2, 3}}, {{1}, {2}, {3}}, 2]",
      &[
        "ArrayDot::bdims: The dimensions 1 in {{1, 2, 3}} and 1 in {{1}, {2}, {3}} do not match.",
      ],
    );
    reports(
      "ArrayDot[{{1,2},{3,4}},{{1,2,3},{3,4,5}},2]",
      "ArrayDot[{{1, 2}, {3, 4}}, {{1, 2, 3}, {3, 4, 5}}, 2]",
      &[
        "ArrayDot::bdims: The dimensions 2 in {{1, 2}, {3, 4}} and 2 in {{1, 2, 3}, {3, 4, 5}} do not match.",
      ],
    );
    reports(
      "AffineTransform[{{1,2},{3,4},9}]",
      "AffineTransform[{{1, 2}, {3, 4}, 9}]",
      &[
        "AffineTransform::inpf: {{1, 2}, {3, 4}, 9} is not a matrix or a list containing a matrix and a vector.",
      ],
    );
    reports(
      "AffineTransform[{1,2}]",
      "AffineTransform[{1, 2}]",
      &[
        "AffineTransform::inpf: {1, 2} is not a matrix or a list containing a matrix and a vector.",
      ],
    );
    reports(
      "AffineTransform[x]",
      "AffineTransform[x]",
      &[
        "AffineTransform::inpf: x is not a matrix or a list containing a matrix and a vector.",
      ],
    );
    reports(
      "AffineTransform[{{{1,2},{3,4}},{1,2,3}}]",
      "AffineTransform[{{{1, 2}, {3, 4}}, {1, 2, 3}}]",
      &[
        "AffineTransform::idimr: The number of rows in {{1, 2}, {3, 4}} is not equal to the length of {1, 2, 3}.",
      ],
    );
    reports(
      "MomentOfInertia[Triangle[],{0,0},n]",
      "MomentOfInertia[Triangle[{{0, 0}, {1, 0}, {0, 1}}], {0, 0}, n]",
      &[
        "MomentOfInertia::realnl: n should be a real-valued point or list of points in dimension 2.",
      ],
    );
    reports(
      "MomentOfInertia[Triangle[],n]",
      "MomentOfInertia[Triangle[{{0, 0}, {1, 0}, {0, 1}}], n]",
      &[
        "MomentOfInertia::realnl: n should be a real-valued point or list of points in dimension 2.",
      ],
    );
    reports(
      "DMSString[{{30,15,50},{87,9,18}}]",
      "DMSString[{{30, 15, 50}, {87, 9, 18}}]",
      &[
        "DMSString::dms: {{30, 15, 50}, {87, 9, 18}} cannot be interpreted as a degree-minute-second list specification.",
      ],
    );
    reports(
      "DMSString[{1,2,3,4}]",
      "DMSString[{1, 2, 3, 4}]",
      &[
        "DMSString::dms: {1, 2, 3, 4} cannot be interpreted as a degree-minute-second list specification.",
      ],
    );
    reports(
      "CycleIndexPolynomial[x,{a}]",
      "CycleIndexPolynomial[x, {a}]",
      &["CycleIndexPolynomial::grp: x is not a valid group."],
    );
    reports(
      "Differences[a+b]",
      "Differences[a + b]",
      &[
        "Differences::listrp: List, SparseArray object or structured array expected at position 1 in Differences[a + b].",
      ],
    );
    reports(
      "Differences[5]",
      "Differences[5]",
      &[
        "Differences::listrp: List, SparseArray object or structured array expected at position 1 in Differences[5].",
      ],
    );
    reports(
      r#"FromLetterNumber[0.5,"Russian"]"#,
      "FromLetterNumber[0.5, Russian]",
      &[
        "FromLetterNumber::nlst: The argument 0.5 is not an integer or a list of integers.",
      ],
    );
    reports(
      "FromLetterNumber[x]",
      "FromLetterNumber[x, English]",
      &[
        "FromLetterNumber::nlst: The argument x is not an integer or a list of integers.",
        "FromLetterNumber::nlst: The argument x is not an integer or a list of integers.",
      ],
    );
    reports(
      "FromLetterNumber[{1,x}]",
      "FromLetterNumber[{1, x}, English]",
      &[
        "FromLetterNumber::nlst: The argument {1, x} is not an integer or a list of integers.",
        "FromLetterNumber::nlst: The argument {1, x} is not an integer or a list of integers.",
      ],
    );
    reports(
      "PermutationPower[Cycles[{{4,2,5},{2,3}}],-2]",
      "PermutationPower[Cycles[{{4, 2, 5}, {2, 3}}], -2]",
      &[
        "Cycles::reppoint: Cycles[{{4, 2, 5}, {2, 3}}] contains repeated integers.",
      ],
    );
    reports(
      "Nearest[{1,2,3,10},4,{2,x}]",
      "Nearest[{1, 2, 3, 10}, 4, {2, x}]",
      &[
        "Nearest::near3: {2, x} is neither a non-negative integer nor a list of the form {n, r} with n a positive integer and r a non-negative search radius.",
      ],
    );
    reports(
      "Nearest[{1,2,3,10},4,-1]",
      "Nearest[{1, 2, 3, 10}, 4, -1]",
      &[
        "Nearest::near3: -1 is neither a non-negative integer nor a list of the form {n, r} with n a positive integer and r a non-negative search radius.",
      ],
    );
    reports(
      "Nearest[{{0,0},Pi},{0,1}]",
      "Nearest[{{0, 0}, Pi}, {0, 1}]",
      &[
        "Nearest::near1: {{0, 0}, Pi} is neither a list of real points nor a valid list of rules.",
      ],
    );
    reports(
      "Nearest[{{0,0},Pi},{0,1},DistanceFunction->ManhattanDistance]",
      "Nearest[{{0, 0}, Pi}, {0, 1}, DistanceFunction -> ManhattanDistance]",
      &[
        "Nearest::near1: {{0, 0}, Pi} is neither a list of real points nor a valid list of rules.",
      ],
    );
    reports(
      "FiniteGroupCount[-1]",
      "FiniteGroupCount[-1]",
      &[
        "FiniteGroupCount::intp: Positive integer expected at position 1 in FiniteGroupCount[-1].",
      ],
    );
    reports(
      "DeleteSmallComponents[x]",
      "DeleteSmallComponents[x]",
      &[
        "DeleteSmallComponents::arg1: Expecting an image or a label matrix instead of x.",
      ],
    );
    reports(
      "FunctionRange[x^2,x,y,10]",
      "FunctionRange[x^2, x, y, 10]",
      &[
        "FunctionRange::bdom: Domain specification 10 should be Reals or Complexes.",
      ],
    );
    reports(
      "FunctionRange[x^2,z,y,10]",
      "FunctionRange[x^2, z, y, 10]",
      &[
        "FunctionRange::bdom: Domain specification 10 should be Reals or Complexes.",
      ],
    );
    reports(
      "FunctionContinuous[1/x,x,Integers]",
      "FunctionContinuous[x^(-1), x, Integers]",
      &[
        "FunctionContinuous::bdom: Domain specification Integers should be Reals or Complexes.",
      ],
    );
    reports(
      "DSolve[y''[t]-y'[t,t]+3y[t]==0,y[t],t]",
      "DSolve[3*y[t] - Derivative[1][y][t, t] + Derivative[2][y][t] == 0, y[t], t]",
      &[
        "DSolve::dvlen: The function y'[t, t] does not have the same number of arguments as independent variables (1).",
      ],
    );
    reports(
      "RSolve[{a[n]==a[n-1],a[1,1]==1},a[n],n]",
      "RSolve[{a[n] == a[-1 + n], a[1, 1] == 1}, a[n], n]",
      &[
        "RSolve::dvlen: The function a[1, 1] does not have the same number of arguments as independent variables (1).",
      ],
    );
    reports(
      "RecurrenceTable[{y[n+1]==y[n],y[4,4]==1,y[3]==1},y,{n,2,10}]",
      "RecurrenceTable[{y[1 + n] == y[n], y[4, 4] == 1, y[3] == 1}, y, {n, 2, 10}]",
      &[
        "RecurrenceTable::dvlen: The function y[4, 4] does not have the same number of arguments as independent variables (1).",
      ],
    );
    reports(
      "Solve[x^2==4,x,Reals,3]",
      "Solve[x^2 == 4, x, Reals, 3]",
      &[
        "Solve::bddom: Value 3 of the domain argument should be Complexes, Reals, Algebraics, Rationals, Integers, Primes or Automatic.",
      ],
    );
    reports(
      "Solve[x^2==4,x,9]",
      "Solve[x^2 == 4, x, 9]",
      &[
        "Solve::bdomv: Warning: 9 is not a valid domain specification. Assuming it is a variable to eliminate.",
        "Solve::ivar: 9 is not a valid variable.",
      ],
    );
    reports(
      "Solve[x^2==4,x,foo]",
      "{{x -> -2}, {x -> 2}}",
      &[
        "Solve::bdomv: Warning: foo is not a valid domain specification. Assuming it is a variable to eliminate.",
      ],
    );
    reports(
      "Reduce[x^2==4,x,9]",
      "Reduce[x^2 == 4, x, 9]",
      &[
        "Reduce::bdomv: Warning: 9 is not a valid domain specification. Assuming it is a variable to eliminate.",
        "Reduce::ivar: 9 is not a valid variable.",
      ],
    );
    reports(
      "Reduce[x,x>2&&x<6]",
      "Reduce[x, x > 2 && x < 6]",
      &["Reduce::ivar: x > 2 && x < 6 is not a valid variable."],
    );
    reports(
      "Reduce[foo[0],x]",
      "Reduce[foo[0], x]",
      &[
        "Reduce::naqs: foo[0] is not a quantified system of equations and inequalities.",
      ],
    );
    reports(
      "Reduce[x+1,x]",
      "Reduce[1 + x, x]",
      &[
        "Reduce::naqs: 1 + x is not a quantified system of equations and inequalities.",
      ],
    );
    reports(
      "Reduce[Conjugate[x]<=3,x,x,Reals]",
      "Reduce[Conjugate[x] <= 3, x, x, Reals]",
      &["Reduce::disj: Variable lists {x} and {x} should be disjoint."],
    );
    reports(
      "FindDistributionParameters[{0,2,3},FooDistribution[a,b]]",
      "FindDistributionParameters[{0, 2, 3}, FooDistribution[a, b]]",
      &[
        "FindDistributionParameters::ntdist: The value FooDistribution[a, b] is not a recognized distribution.",
      ],
    );
    reports(
      "Roots[x==5,x,{a,b,c}]",
      "x == 5",
      &[
        "Roots::nonopt: Options expected (instead of {a, b, c}) beyond position 2 in Roots[x == 5, x, {a, b, c}]. An option must be a rule or a list of rules.",
      ],
    );
    reports(
      "Sign[1/2+I,2]",
      "Sign[1/2 + I, 2]",
      &["Sign::argx: Sign called with 2 arguments; 1 argument is expected."],
    );
    reports(
      "DiscreteAsymptotic[Gamma[n],{n,Infinity,Pi}]",
      "DiscreteAsymptotic[Gamma[n], {n, Infinity, Pi}]",
      &[
        "DiscreteAsymptotic::aord: Approximation order specification Pi should be a positive integer.",
      ],
    );
    reports(
      "LinearFractionalTransform[{{{2,0},{2,0},{0,2}},{1,1},{1,1},4}]",
      "LinearFractionalTransform[{{{2, 0}, {2, 0}, {0, 2}}, {1, 1}, {1, 1}, 4}]",
      &[
        "LinearFractionalTransform::idimr: The number of rows in {{2, 0}, {2, 0}, {0, 2}} is not equal to the length of {1, 1}.",
      ],
    );
    reports(
      "ReflectionTransform[{1,1},{}]",
      "ReflectionTransform[{1, 1}, {}]",
      &["ReflectionTransform::idim: {1, 1} and {} must have the same length."],
    );
    reports(
      "PDF[NormalDistribution[0],x]",
      "PDF[NormalDistribution[0], x]",
      &[
        "NormalDistribution::argr: NormalDistribution called with 1 argument; 2 arguments are expected.",
      ],
    );
    reports(
      "Mean[NormalDistribution[0]]",
      "Mean[NormalDistribution[0]]",
      &[
        "NormalDistribution::argr: NormalDistribution called with 1 argument; 2 arguments are expected.",
      ],
    );
    reports(
      "CDF[ExponentialDistribution[],x]",
      "CDF[ExponentialDistribution[], x]",
      &[
        "ExponentialDistribution::argx: ExponentialDistribution called with 0 arguments; 1 argument is expected.",
      ],
    );
    reports(
      "Probability[x<8,Distributed[x,NormalDistribution[0]]]",
      "Probability[x < 8, Distributed[x, NormalDistribution[0]]]",
      &[
        "NormalDistribution::argr: NormalDistribution called with 1 argument; 2 arguments are expected.",
      ],
    );
    reports(
      "Expectation[x,Distributed[x,NormalDistribution[0]]]",
      "Expectation[x, Distributed[x, NormalDistribution[0]]]",
      &[
        "NormalDistribution::argr: NormalDistribution called with 1 argument; 2 arguments are expected.",
      ],
    );
    reports(
      "Variance[GammaDistribution[1]]",
      "Variance[GammaDistribution[1]]",
      &[
        "GammaDistribution::argbu: GammaDistribution called with 1 argument; between 2 and 4 arguments are expected.",
      ],
    );
    reports(
      "Quantile[NormalDistribution[0],1/2]",
      "Quantile[NormalDistribution[0], 1/2]",
      &[
        "NormalDistribution::argr: NormalDistribution called with 1 argument; 2 arguments are expected.",
      ],
    );
    reports(
      "PDF[BinomialDistribution[3],x]",
      "PDF[BinomialDistribution[3], x]",
      &[
        "BinomialDistribution::argr: BinomialDistribution called with 1 argument; 2 arguments are expected.",
      ],
    );
    reports(
      "CompleteGraph[-1]",
      "CompleteGraph[-1]",
      &[
        "CompleteGraph::ilsmp: Single or list of positive machine-sized integers expected at position 1 of CompleteGraph[-1].",
      ],
    );
    reports(
      "CycleGraph[Sqrt[2]]",
      "CycleGraph[Sqrt[2]]",
      &[
        "CycleGraph::intpm: Positive machine-sized integer expected at position 1 in CycleGraph[Sqrt[2]].",
      ],
    );
    reports(
      "StarGraph[2.5]",
      "StarGraph[2.5]",
      &[
        "StarGraph::intpm: Positive machine-sized integer expected at position 1 in StarGraph[2.5].",
      ],
    );
    reports(
      "PermutationProduct[{2,1,4},{1,3,2}]",
      "{2, 1, 4}  {1, 3, 2}",
      &["PermutationProduct::perm: {2, 1, 4} is not a valid permutation."],
    );
    reports(
      "AlgebraicNumberTrace[-1.5+Sqrt[2]]",
      "AlgebraicNumberTrace[-0.08578643762690485]",
      &[
        "AlgebraicNumberTrace::nalg: -0.0857864 is not an explicit algebraic number.",
      ],
    );
    reports(
      "Round[1.5,Infinity]",
      "Indeterminate",
      &["Infinity::indet: Indeterminate expression 0 Infinity encountered."],
    );
    reports(
      "Round[5,Infinity]",
      "Indeterminate",
      &["Infinity::indet: Indeterminate expression 0 Infinity encountered."],
    );
    reports(
      "Round[x,Infinity]",
      "Indeterminate",
      &["Infinity::indet: Indeterminate expression 0 Infinity encountered."],
    );
    reports(
      "Floor[1.5,Infinity]",
      "Indeterminate",
      &["Infinity::indet: Indeterminate expression 0 Infinity encountered."],
    );
    reports(
      "ThreeJSymbol[{2,0},{-1,0},{4,0}]",
      "0",
      &[
        "ClebschGordan::tri: ThreeJSymbol[{2, 0}, {-1, 0}, {4, 0}] is not triangular.",
      ],
    );
    reports(
      "ClebschGordan[{2,0},{-1,0},{4,0}]",
      "0",
      &[
        "ClebschGordan::tri: ThreeJSymbol[{2, 0}, {-1, 0}, {4, 0}] is not triangular.",
      ],
    );
    reports(
      "LDLDecomposition[{{9,9},{2,1}}]",
      "LDLDecomposition[{{9, 9}, {2, 1}}]",
      &[
        "LDLDecomposition::herm: The matrix {{9, 9}, {2, 1}} is not Hermitian or real and symmetric.",
      ],
    );
    reports(
      "RealExponent[8,1]",
      "RealExponent[8, 1]",
      &["RealExponent::rbase: Base 1 is not a real number greater than 1."],
    );
    reports(
      r#"StringSplit["a1b2",5]"#,
      "StringSplit[a1b2, 5]",
      &[
        "StringExpression::invld: Element 5 is not a valid string or pattern element in 5.",
      ],
    );
    reports(
      "Integrate[a x,x,NonConstants->{a}]",
      "Integrate[a*x, x, NonConstants -> {a}]",
      &[
        "Integrate::optx: Unknown option NonConstants in Integrate[a x, x, NonConstants -> {a}].",
      ],
    );
    reports(
      "Integrate[a x,x,Foo->1]",
      "Integrate[a*x, x, Foo -> 1]",
      &["Integrate::optx: Unknown option Foo in Integrate[a x, x, Foo -> 1]."],
    );
    reports(
      "Part[{{1,2,3},{4,5,6},{7,8,9}},{8,3},-2;;-1]",
      "{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}[[{8, 3},Span[-2, -1]]]",
      &[
        "Part::partw: Part {8, 3} of {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}} does not exist.",
      ],
    );
    reports(
      "Part[{1,2,3},{8,3}]",
      "{1, 2, 3}[[{8, 3}]]",
      &["Part::partw: Part {8, 3} of {1, 2, 3} does not exist."],
    );
    reports(
      "FindClique[CycleGraph[6],2.5,All]",
      "FindClique[Graph[<6>, <6>], 2.5, All]",
      &[
        "FindClique::inv: The argument 2.5 in FindClique[Graph[<6>, <6>], 2.5, All] is not a valid parameter.",
      ],
    );
    reports(
      "EdgeConnectivity[CycleGraph[5],1,7]",
      "EdgeConnectivity[Graph[<5>, <5>], 1, 7]",
      &[
        "EdgeConnectivity::inv: The argument 3 in EdgeConnectivity[Graph[<5>, <5>], 1, 7] is not a valid vertex.",
      ],
    );
  }

  #[test]
  fn inequalities_in_simplify_and_argument_messages() {
    for (input, expected) in [
      ("Simplify[2x>4]", "x > 2"),
      ("Simplify[x-2>0]", "x > 2"),
      ("Simplify[x>y+1]", "x > 1 + y"),
      ("Simplify[x-y>=1]", "x >= 1 + y"),
      ("Simplify[x^2-4>0]", "x^2 > 4"),
      ("Simplify[4-x^2>0]", "x^2 < 4"),
      ("Simplify[1-x^2-y^2>=0]", "x^2 + y^2 <= 1"),
      ("Simplify[-x>0]", "x < 0"),
      ("Simplify[-x>=y]", "x + y <= 0"),
      ("Simplify[-x<=-3]", "x >= 3"),
      ("Simplify[a x>a]", "a*x > a"),
      ("Simplify[a-b<0]", "a < b"),
      ("Simplify[3x+6y<9]", "x + 2*y < 3"),
      ("Simplify[1<2-x]", "x < 1"),
      ("Simplify[x/2>1/3]", "3*x > 2"),
      ("Simplify[Sin[x]-1>0]", "Sin[x] > 1"),
      ("Simplify[0<1-x]", "x < 1"),
      ("Simplify[x+y>z+1]", "x + y > 1 + z"),
      ("Simplify[x(x-1)>0]", "x^2 > x"),
      ("Simplify[x^2-x>0]", "x^2 > x"),
      ("Simplify[1-x!=0]", "x != 1"),
      ("Simplify[2-2x!=0]", "x != 1"),
      ("Simplify[x-1<x^2]", "x < 1 + x^2"),
      ("Simplify[Sqrt[2]x>2]", "Sqrt[2]*x > 2"),
      ("Simplify[1-x>0&&y-2<0]", "x < 1 && y < 2"),
      (
        "Simplify[Piecewise[{{x,1-x>0}},0]]",
        "Piecewise[{{x, x < 1}}, 0]",
      ),
      ("FullSimplify[1-x-y>0]", "x + y < 1"),
      ("Simplify[1-x-y>0,x>0]", "x + y < 1"),
      ("Simplify[1.5-x>0]", "x < 1.5"),
      ("Simplify[Pi x>1]", "Pi*x > 1"),
      ("Simplify[0<=x<=2-1+y]", "0 <= x <= 1 + y"),
      ("Simplify[a+b>=-c]", "a + b + c >= 0"),
      ("Simplify[-a-b>=c]", "a + b + c <= 0"),
      ("Simplify[x>-y]", "x + y > 0"),
      ("Simplify[y-x>0]", "y > x"),
      ("Simplify[1.5-x==0]", "x == 1.5"),
      ("Simplify[Sin[x]-1==0]", "Sin[x] == 1"),
      ("Simplify[1-Sin[x]<0]", "Sin[x] > 1"),
      ("Simplify[2Log[x]>4]", "Log[x] > 2"),
      ("Simplify[f[x]-g[x]>=0]", "f[x] >= g[x]"),
      ("Simplify[x-1>0||y+2<=0]", "x > 1 || 2 + y <= 0"),
      ("Simplify[{x-1>0,3-y<0}]", "{x > 1, y > 3}"),
      ("Simplify[Sqrt[x]-2>0]", "Sqrt[x] > 2"),
      ("Simplify[2.x>4]", "2.*x > 4"),
      ("Simplify[x-y+z>0]", "x + z > y"),
      ("Simplify[a^2-b^2>0]", "a^2 > b^2"),
      ("Simplify[(a-b)^2>0]", "(a - b)^2 > 0"),
      ("Simplify[x>0]", "x > 0"),
      ("Simplify[0>x]", "0 > x"),
      ("Simplify[Abs[x]-2<0]", "Abs[x] < 2"),
      (r#"CharacterName["a","LongName"]"#, "LatinSmallLetterA"),
      ("FunctionExpand[x,y]", "x"),
      (r#"FunctionExpand[Sin[x],"a"]"#, "Sin[x]"),
      ("Differences[a]", "Differences[a]"),
      ("Differences[f[x]]", "Differences[f[x]]"),
      ("Differences[a,2]", "Differences[a, 2]"),
      ("Ratios[a]", "Ratios[a]"),
      ("FiniteGroupCount[x]", "FiniteGroupCount[x]"),
      (r#"FiniteGroupCount["a"]"#, "FiniteGroupCount[a]"),
      ("FiniteGroupCount[0]", "0"),
      ("FunctionContinuous[1/x,x,Complexes]", "False"),
      ("RealExponent[8,x]", "RealExponent[8, x]"),
      (r#"RealExponent[8,"a"]"#, "RealExponent[8, a]"),
      (
        "Series[Sin[x],{x,0,3},Foo->1]",
        "SeriesData[x, 0, {1, 0, -1/6}, 1, 4, 1]",
      ),
      ("PermutationProduct[{1,2},x]", "x"),
      ("NSolve[x^2==4,x,3]", "{{x -> -2.`3.}, {x -> 2.`3.}}"),
      ("Variables[1.5]", "{}"),
      ("Variables[None]", "{None}"),
      (r#"Variables[a["b"]]"#, "{a[b]}"),
      (r#"Variables["a"+x]"#, "{x}"),
      ("Variables[Pi]", "{}"),
      ("Variables[{Null,Infinity}]", "{Null}"),
      ("Normal[f[ConditionalExpression[x,y>0]]]", "f[x]"),
      (
        "Normal[ConditionalExpression[Series[Sin[x],{x,0,3}],y>0]]",
        "x - x^3/6",
      ),
      ("Mod[5,Infinity]", "5"),
      ("Quotient[5,Infinity]", "0"),
      (
        "Likelihood[ExponentialDistribution[a],SparseArray[{1,0,3}]]",
        "a^3/E^(4*a)",
      ),
      ("Roots[x==5,x,Foo->1]", "x == 5"),
      ("FindCycle[x,1]", "FindCycle[x, 1]"),
      (
        "Mean[PERTDistribution[{0},2]]",
        "Mean[PERTDistribution[{0}, 2]]",
      ),
      (
        "Quantile[PERTDistribution[{0},2],1/2]",
        "Quantile[PERTDistribution[{0}, 2], 1/2]",
      ),
      (r#"CharacterName["a"]"#, "LatinSmallLetterA"),
      (
        r#"CharacterName[{"a","b"},"LongName"]"#,
        "{LatinSmallLetterA, LatinSmallLetterB}",
      ),
      (r#"CharacterName[97,"LongName"]"#, "LatinSmallLetterA"),
      ("Simplify[2x==4&&y-2==0]", "x == 2 && y == 2"),
      ("Simplify[x-1==0||y-2==0]", "x == 1 || y == 2"),
      ("Simplify[Not[x-1>0]]", "x <= 1"),
      ("Simplify[0>=x]", "0 >= x"),
      ("Simplify[4>x]", "4 > x"),
      ("Simplify[4>2x]", "x < 2"),
      ("Simplify[3>x+y]", "x + y < 3"),
      ("Simplify[y>x]", "y > x"),
      ("Simplify[x>=1+y]", "x >= 1 + y"),
      ("Simplify[x-1>=y]", "x >= 1 + y"),
      ("Simplify[1+y<=x]", "1 + y <= x"),
      ("Simplify[y<=x-1]", "1 + y <= x"),
      ("Simplify[Cos[x]+Sin[x]>1]", "Cos[x] + Sin[x] > 1"),
      ("Simplify[Cos[x]-Sin[x]>0]", "Cos[x] > Sin[x]"),
      ("Simplify[Cos[x]-Sin[x]==0]", "Cos[x] == Sin[x]"),
      ("Simplify[Abs[x]-Abs[y]<=0]", "Abs[x] <= Abs[y]"),
      ("Simplify[Exp[x]-1>0]", "E^x > 1"),
      ("Simplify[Log[x]-Log[y]>0]", "Log[x] > Log[y]"),
      ("Simplify[Sin[x]-y==0]", "y == Sin[x]"),
      ("Simplify[2Sin[x]-2==0]", "Sin[x] == 1"),
      ("Simplify[0.5x-1<0]", "0.5*x < 1"),
      ("Simplify[1.5-x!=0]", "x != 1.5"),
      ("Simplify[x-2.5y>0]", "x > 2.5*y"),
      ("Simplify[2-Sin[x]^2>0]", "Sin[x]^2 < 2"),
      ("Reduce[Re[x]>2,x,Reals]", "x > 2"),
      ("Reduce[Conjugate[x]==x,x,Reals]", "True"),
      ("Reduce[Im[x]==0,x,Reals]", "True"),
      ("Nearest[{1,Pi,3},2]", "{1, 3}"),
      (r#"Nearest[{"a","b"},"a"]"#, "{a}"),
      ("Nearest[{1,2,3,10},4,{All,2}]", "{3, 2}"),
      ("Nearest[{1,2,3,10},4,{Infinity,2}]", "{3, 2}"),
      ("Nearest[{1,2,3,10},4,All]", "{3, 2, 1, 10}"),
      (
        "PermutationPower[Cycles[{{1,x}}],2]",
        "PermutationPower[Cycles[{{1, x}}], 2]",
      ),
      (
        "InversePermutation[Cycles[{{1,x}}]]",
        "InversePermutation[Cycles[{{1, x}}]]",
      ),
      (
        "Mean[MultinormalDistribution[{0,0},{{1,x},{x,1}}]]",
        "{0, 0}",
      ),
      (
        "MomentOfInertia[Disk[],{a,b}]",
        "{{Pi/4 + b^2*Pi, -(a*b*Pi)}, {-(a*b*Pi), Pi/4 + a^2*Pi}}",
      ),
      (r#"Variables[{x+"a"}]"#, "{x}"),
      (r#"Variables[{{"a"}}]"#, "{a}"),
      ("Variables[x+True]", "{True, x}"),
      ("Roots[x^2==5,x]", "x == Sqrt[5] || x == -Sqrt[5]"),
      ("Roots[x^2==4,x]", "x == 2 || x == -2"),
      ("Roots[x^2-3x+2==0,x]", "x == 1 || x == 2"),
      (
        "Simplify[Piecewise[{{x^2-1,0<=x<=1}},0]]",
        "Piecewise[{{-1 + x^2, 0 <= x <= 1}}, 0]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      "ListCorrelate[{a,b},{x,y,z},{0,1}]",
      "ListCorrelate[{a, b}, {x, y, z}, {0, 1}]",
      &[
        "ListCorrelate::ohp: Overhang parameters in {0, 1} must be nonzero machine-sized integers or lists of nonzero machine-sized integers.",
      ],
    );
    reports(
      "ListConvolve[{a,b},{x,y,z},{1,0}]",
      "ListConvolve[{a, b}, {x, y, z}, {1, 0}]",
      &[
        "ListConvolve::ohp: Overhang parameters in {-1, 0} must be nonzero machine-sized integers or lists of nonzero machine-sized integers.",
      ],
    );
    reports(
      r#"CharacterName["a","WolframLanguage"]"#,
      "CharacterName[a, WolframLanguage]",
      &[
        "CharacterName::nat: The argument WolframLanguage is not a known character name type.",
      ],
    );
    reports(
      r#"CharacterName["a","XML"]"#,
      "CharacterName[a, XML]",
      &[
        "CharacterName::nat: The argument XML is not a known character name type.",
      ],
    );
    reports(
      r#"CharacterName["a","TeX"]"#,
      "CharacterName[a, TeX]",
      &[
        "CharacterName::nat: The argument TeX is not a known character name type.",
      ],
    );
    reports(
      "SeriesData[x,0,c,0,3,1]",
      "SeriesData[x, 0, c, 0, 3, 1]",
      &[
        "SeriesData::sdatc: Coefficient specification c in SeriesData[x, 0, c, 0, 3, 1] is not a list.",
      ],
    );
    reports(
      "SeriesData[x,0,c]",
      "SeriesData[x, 0, c]",
      &[
        "SeriesData::sdatc: Coefficient specification c in SeriesData[x, 0, c] is not a list.",
      ],
    );
    reports(
      r#"TreeCases[Tree[1,{Tree[2,None]}],_,"a"]"#,
      "TreeCases[Tree[1, {Tree[2, None]}], _, a]",
      &[
        "TreeCases::level: Level specification a is not of the form n, {n} or {m, n}.",
      ],
    );
    reports(
      r#"TreeCount[Tree[1,{Tree[2,None]}],_,"a"]"#,
      "TreeCount[Tree[1, {Tree[2, None]}], _, a]",
      &[
        "TreeCount::level: Level specification a is not of the form n, {n} or {m, n}.",
      ],
    );
    reports(
      r#"TreePosition[Tree[1,{Tree[2,None]}],_,"a"]"#,
      "TreePosition[Tree[1, {Tree[2, None]}], _, a]",
      &[
        "TreePosition::level: Level specification a is not of the form n, {n} or {m, n}.",
      ],
    );
    reports(
      "Differences[5]",
      "Differences[5]",
      &[
        "Differences::listrp: List, SparseArray object or structured array expected at position 1 in Differences[5].",
      ],
    );
    reports(
      r#"Differences["a"]"#,
      "Differences[a]",
      &[
        "Differences::listrp: List, SparseArray object or structured array expected at position 1 in Differences[a].",
      ],
    );
    reports(
      r#"FromLetterNumber["a"]"#,
      "FromLetterNumber[a, English]",
      &[
        "FromLetterNumber::nlst: The argument a is not an integer or a list of integers.",
        "FromLetterNumber::nlst: The argument a is not an integer or a list of integers.",
      ],
    );
    reports(
      "FromLetterNumber[x]",
      "FromLetterNumber[x, English]",
      &[
        "FromLetterNumber::nlst: The argument x is not an integer or a list of integers.",
        "FromLetterNumber::nlst: The argument x is not an integer or a list of integers.",
      ],
    );
    reports(
      "FromLetterNumber[{1,x}]",
      "FromLetterNumber[{1, x}, English]",
      &[
        "FromLetterNumber::nlst: The argument {1, x} is not an integer or a list of integers.",
        "FromLetterNumber::nlst: The argument {1, x} is not an integer or a list of integers.",
      ],
    );
    reports(
      "FiniteGroupCount[1.5]",
      "FiniteGroupCount[1.5]",
      &[
        "FiniteGroupCount::intp: Positive integer expected at position 1 in FiniteGroupCount[1.5].",
      ],
    );
    reports(
      "DeleteSmallComponents[x]",
      "DeleteSmallComponents[x]",
      &[
        "DeleteSmallComponents::arg1: Expecting an image or a label matrix instead of x.",
      ],
    );
    reports(
      "DeleteSmallComponents[{1,2}]",
      "DeleteSmallComponents[{1, 2}]",
      &[
        "DeleteSmallComponents::arg1: Expecting an image or a label matrix instead of {1, 2}.",
      ],
    );
    reports(
      "FunctionRange[x^2,x,y,Integers]",
      "FunctionRange[x^2, x, y, Integers]",
      &[
        "FunctionRange::bdom: Domain specification Integers should be Reals or Complexes.",
      ],
    );
    reports(
      "FunctionDomain[1/x,x,5]",
      "FunctionDomain[x^(-1), x, 5]",
      &[
        "FunctionDomain::bdom: Domain specification 5 should be Reals or Complexes.",
      ],
    );
    reports(
      "FunctionDomain[1/x,x,Integers]",
      "FunctionDomain[x^(-1), x, Integers]",
      &[
        "FunctionDomain::bdom: Domain specification Integers should be Reals or Complexes.",
      ],
    );
    reports(
      "FunctionAnalytic[1/x,x,5]",
      "FunctionAnalytic[x^(-1), x, 5]",
      &[
        "FunctionAnalytic::bdom: Domain specification 5 should be Reals or Complexes.",
      ],
    );
    reports(
      "FunctionInjective[1/x,x,Integers]",
      "FunctionInjective[x^(-1), x, Integers]",
      &[
        "FunctionInjective::bdom: Domain specification Integers should be Reals or Complexes.",
      ],
    );
    reports(
      "FunctionSingularities[1/x,x,5]",
      "FunctionSingularities[x^(-1), x, 5]",
      &[
        "FunctionSingularities::bdom: Domain specification 5 should be Reals or Complexes.",
      ],
    );
    reports(
      "DSolve[y'[x]==y[x,x],y[x],x]",
      "DSolve[Derivative[1][y][x] == y[x, x], y[x], x]",
      &[
        "DSolve::dvlen: The function y[x, x] does not have the same number of arguments as independent variables (1).",
      ],
    );
    reports(
      "DSolve[y'[x]==y[1,2],y,x]",
      "DSolve[Derivative[1][y][x] == y[1, 2], y, x]",
      &[
        "DSolve::dvlen: The function y[1, 2] does not have the same number of arguments as independent variables (1).",
      ],
    );
    reports(
      "DSolveValue[y'[x]==y[1,2],y[x],x]",
      "DSolveValue[Derivative[1][y][x] == y[1, 2], y[x], x]",
      &[
        "DSolve::dvlen: The function y[1, 2] does not have the same number of arguments as independent variables (1).",
      ],
    );
    reports(
      "RSolveValue[a[n]==a[n-1,n],a[n],n]",
      "RSolveValue[a[n] == a[-1 + n, n], a[n], n]",
      &[
        "RSolveValue::dvlen: The dependent function has an incorrect number of arguments.",
      ],
    );
    reports(
      "NDSolve[{y'[x]==y[1,2],y[0]==1},y,{x,0,1}]",
      "NDSolve[{Derivative[1][y][x] == y[1, 2], y[0] == 1}, y, {x, 0, 1}]",
      &[
        "NDSolve::dvlen: The function y[1, 2] does not have the same number of arguments as independent variables (1).",
      ],
    );
    reports(
      "Reduce[x,x]",
      "Reduce[x, x]",
      &[
        "Reduce::naqs: x is not a quantified system of equations and inequalities.",
      ],
    );
    reports(
      "Reduce[5,x]",
      "Reduce[5, x]",
      &[
        "Reduce::naqs: 5 is not a quantified system of equations and inequalities.",
      ],
    );
    reports(
      r#"Reduce["a",x]"#,
      "Reduce[a, x]",
      &[
        "Reduce::naqs: a is not a quantified system of equations and inequalities.",
      ],
    );
    reports(
      "Reduce[{x+1,x>2},x]",
      "Reduce[{1 + x, x > 2}, x]",
      &[
        "Reduce::naqs: 1 + x && x > 2 is not a quantified system of equations and inequalities.",
      ],
    );
    reports(
      "Reduce[x>2||x+1,x]",
      "Reduce[x > 2 || 1 + x, x]",
      &[
        "Reduce::naqs: x > 2 || 1 + x is not a quantified system of equations and inequalities.",
      ],
    );
    reports(
      "Reduce[f[x],x]",
      "Reduce[f[x], x]",
      &[
        "Reduce::naqs: f[x] is not a quantified system of equations and inequalities.",
      ],
    );
    reports(
      "Reduce[a>0,{x,y},{y,z}]",
      "Reduce[a > 0, {x, y}, {y, z}]",
      &["Reduce::disj: Variable lists {x, y} and {y, z} should be disjoint."],
    );
    reports(
      "Reduce[x>1,x,y]",
      "x > 1",
      &[
        "Reduce::bdomv: Warning: y is not a valid domain specification. Assuming it is a variable to eliminate.",
      ],
    );
    reports(
      "FindDistributionParameters[{0,2,3},x]",
      "FindDistributionParameters[{0, 2, 3}, x]",
      &[
        "FindDistributionParameters::ntdist: The value x is not a recognized distribution.",
      ],
    );
    reports(
      "FindDistributionParameters[{1,2},5]",
      "FindDistributionParameters[{1, 2}, 5]",
      &[
        "FindDistributionParameters::ntdist: The value 5 is not a recognized distribution.",
      ],
    );
    reports(
      "EstimatedDistribution[{0,2,3},FooDistribution[a,b]]",
      "EstimatedDistribution[{0, 2, 3}, FooDistribution[a, b]]",
      &[
        "EstimatedDistribution::ntdist: The value FooDistribution[a, b] is not a recognized distribution.",
      ],
    );
    reports(
      "TensorTranspose[{{1,2},{3,4}},{x,1}]",
      "TensorTranspose[{{1, 2}, {3, 4}}, {x, 1}]",
      &[
        "TensorTranspose::symmperm: Invalid permutation or symmetry generator {x, 1}.",
      ],
    );
    reports(
      "TensorTranspose[{{1,2},{3,4}},{0,1}]",
      "TensorTranspose[{{1, 2}, {3, 4}}, {0, 1}]",
      &[
        "TensorTranspose::symmperm: Invalid permutation or symmetry generator {0, 1}.",
      ],
    );
    reports(
      "Grad[x y,{x,y},5]",
      "Grad[x*y, {x, y}, 5]",
      &["Grad::bdmtrc: 5 does not define a metric in 2 dimensions."],
    );
    reports(
      "Grad[x y,{x,y},{{1,0}}]",
      "Grad[x*y, {x, y}, {{1, 0}}]",
      &["Grad::bdmtrc: {{1, 0}} does not define a metric in 2 dimensions."],
    );
    reports(
      "DiscreteAsymptotic[Gamma[n],{n,Infinity,-1}]",
      "DiscreteAsymptotic[Gamma[n], {n, Infinity, -1}]",
      &[
        "DiscreteAsymptotic::aord: Approximation order specification -1 should be a positive integer.",
      ],
    );
    reports(
      "DiscreteAsymptotic[Gamma[n],{n,Infinity,0}]",
      "DiscreteAsymptotic[Gamma[n], {n, Infinity, 0}]",
      &[
        "DiscreteAsymptotic::aord: Approximation order specification 0 should be a positive integer.",
      ],
    );
    reports(
      "Asymptotic[Gamma[n],{n,Infinity,-1}]",
      "Asymptotic[Gamma[n], {n, Infinity, -1}]",
      &[
        "Asymptotic::aord: Approximation order specification -1 should be a positive integer or Infinity.",
      ],
    );
    reports(
      "RealExponent[8,-2]",
      "RealExponent[8, -2]",
      &["RealExponent::rbase: Base -2 is not a real number greater than 1."],
    );
    reports(
      "RealExponent[8,I]",
      "RealExponent[8, I]",
      &["RealExponent::rbase: Base I is not a real number greater than 1."],
    );
    reports(
      "Integrate[x,{x,0,1},Foo->1]",
      "Integrate[x, {x, 0, 1}, Foo -> 1]",
      &[
        "Integrate::optx: Unknown option Foo in Integrate[x, {x, 0, 1}, Foo -> 1].",
      ],
    );
    reports(
      r#"Integrate[x,x,"Foo"->1]"#,
      "Integrate[x, x, Foo -> 1]",
      &["Integrate::optx: Unknown option Foo in Integrate[x, x, Foo -> 1]."],
    );
    reports(
      "Integrate[x,x,GenerateConditions->False,Foo->1]",
      "Integrate[x, x, GenerateConditions -> False, Foo -> 1]",
      &[
        "Integrate::optx: Unknown option Foo in Integrate[x, x, GenerateConditions -> False, Foo -> 1].",
      ],
    );
    reports(
      "Limit[x,x->1,Foo->1]",
      "Limit[x, x -> 1, Foo -> 1]",
      &["Limit::optx: Unknown option Foo in Limit[x, x -> 1, Foo -> 1]."],
    );
    reports(
      "PermutationProduct[{2,1},{1,2,4}]",
      "{2, 1}  {1, 2, 4}",
      &["PermutationProduct::perm: {1, 2, 4} is not a valid permutation."],
    );
    reports(
      "PermutationProduct[Cycles[{{1,2}}],{1,3}]",
      "Cycles[{{1, 2}}]  {1, 3}",
      &["PermutationProduct::perm: {1, 3} is not a valid permutation."],
    );
    reports(
      "PermutationPower[{1,3},2]",
      "PermutationPower[{1, 3}, 2]",
      &["PermutationPower::permlist: Invalid permutation list {1, 3}."],
    );
    reports(
      "InversePermutation[Cycles[{{1,2},{2,3}}]]",
      "InversePermutation[Cycles[{{1, 2}, {2, 3}}]]",
      &[
        "Cycles::reppoint: Cycles[{{1, 2}, {2, 3}}] contains repeated integers.",
      ],
    );
    reports(
      "PermutationOrder[Cycles[{{1,2},{2,3}}]]",
      "PermutationOrder[Cycles[{{1, 2}, {2, 3}}]]",
      &[
        "Cycles::reppoint: Cycles[{{1, 2}, {2, 3}}] contains repeated integers.",
      ],
    );
    reports(
      "Solve[x==1,x>2]",
      "Solve[x == 1, x > 2]",
      &["Solve::ivar: x > 2 is not a valid variable."],
    );
    reports(
      "Solve[x==1,5]",
      "Solve[x == 1, 5]",
      &["Solve::ivar: 5 is not a valid variable."],
    );
    reports(
      r#"Solve[{x==1},"a"]"#,
      "Solve[{x == 1}, a]",
      &["Solve::ivar: a is not a valid variable."],
    );
    reports(
      "Solve[x^2==4,x,3]",
      "Solve[x^2 == 4, x, 3]",
      &[
        "Solve::bdomv: Warning: 3 is not a valid domain specification. Assuming it is a variable to eliminate.",
        "Solve::ivar: 3 is not a valid variable.",
      ],
    );
    reports(
      "Solve[x^2==4,x,y]",
      "{{x -> -2}, {x -> 2}}",
      &[
        "Solve::bdomv: Warning: y is not a valid domain specification. Assuming it is a variable to eliminate.",
      ],
    );
    reports(
      "Solve[x^2==4,x,Foo]",
      "{{x -> -2}, {x -> 2}}",
      &[
        "Solve::bdomv: Warning: Foo is not a valid domain specification. Assuming it is a variable to eliminate.",
      ],
    );
    reports(
      "ThreeJSymbol[{1,0},{1,0},{3,0}]",
      "0",
      &[
        "ClebschGordan::tri: ThreeJSymbol[{1, 0}, {1, 0}, {3, 0}] is not triangular.",
      ],
    );
    reports(
      "ClebschGordan[{1,0},{1,0},{3,0}]",
      "0",
      &[
        "ClebschGordan::tri: ThreeJSymbol[{1, 0}, {1, 0}, {3, 0}] is not triangular.",
      ],
    );
    reports(
      "ClebschGordan[{1,2},{1,0},{1,2}]",
      "0",
      &[
        "ClebschGordan::phy: ThreeJSymbol[{1, 2}, {1, 0}, {1, -2}] is not physical.",
      ],
    );
    reports(
      "ThreeJSymbol[{1,1},{1,1},{1,1}]",
      "0",
      &[
        "ClebschGordan::phy: ThreeJSymbol[{1, 1}, {1, 1}, {1, 1}] is not physical.",
      ],
    );
    reports(
      "ThreeJSymbol[{1,2},{1,-2},{1,0}]",
      "0",
      &[
        "ClebschGordan::phy: ThreeJSymbol[{1, 2}, {1, -2}, {1, 0}] is not physical.",
      ],
    );
    reports(
      "Ceiling[1.5,Infinity]",
      "Indeterminate",
      &["Infinity::indet: Indeterminate expression 0 Infinity encountered."],
    );
    reports(
      "Round[x,-Infinity]",
      "Indeterminate",
      &["Infinity::indet: Indeterminate expression 0 (-Infinity) encountered."],
    );
    reports(
      "Round[0,Infinity]",
      "Indeterminate",
      &["Infinity::indet: Indeterminate expression 0 Infinity encountered."],
    );
    reports(
      "Floor[x,ComplexInfinity]",
      "Indeterminate",
      &[
        "Infinity::indet: Indeterminate expression 0 ComplexInfinity encountered.",
      ],
    );
    reports(
      "{1,2,3}[[{5,1}]]",
      "{1, 2, 3}[[{5, 1}]]",
      &["Part::partw: Part {5, 1} of {1, 2, 3} does not exist."],
    );
    reports(
      "{1,2,3}[[{1,5,7}]]",
      "{1, 2, 3}[[{1, 5, 7}]]",
      &["Part::partw: Part {1, 5, 7} of {1, 2, 3} does not exist."],
    );
    reports(
      "{{1,2},{3,4}}[[1,{1,5}]]",
      "{{1, 2}, {3, 4}}[[1,{1, 5}]]",
      &["Part::partw: Part {1, 5} of {1, 2} does not exist."],
    );
    reports(
      "{{1,2},{3,4}}[[All,{1,5}]]",
      "{{1, 2}, {3, 4}}[[All,{1, 5}]]",
      &["Part::partw: Part {1, 5} of {1, 2} does not exist."],
    );
    reports(
      "f[a,b][[{1,3}]]",
      "f[a, b][[{1, 3}]]",
      &["Part::partw: Part {1, 3} of f[a, b] does not exist."],
    );
    reports(
      "Mean[ExponentialDistribution[2I]]",
      "Mean[ExponentialDistribution[2*I]]",
      &[
        "ExponentialDistribution::posprm: Parameter 2 I at position 1 in ExponentialDistribution[2 I] is expected to be positive.",
      ],
    );
    reports(
      "Mean[NormalDistribution[I,1]]",
      "Mean[NormalDistribution[I, 1]]",
      &[
        "NormalDistribution::realprm: Parameter I at position 1 in NormalDistribution[I, 1] is expected to be real.",
      ],
    );
    reports(
      "Mean[NormalDistribution[0,I]]",
      "Mean[NormalDistribution[0, I]]",
      &[
        "NormalDistribution::posprm: Parameter I at position 2 in NormalDistribution[0, I] is expected to be positive.",
      ],
    );
    reports(
      "Mean[MultinormalDistribution[{0,0},{{1,2},{3}}]]",
      "Mean[MultinormalDistribution[{0, 0}, {{1, 2}, {3}}]]",
      &[
        "MultinormalDistribution::posdefprm: The value {{1, 2}, {3}} at position 2 in MultinormalDistribution[{0, 0}, {{1, 2}, {3}}] is expected to be a symmetric positive definite matrix.",
      ],
    );
    reports(
      "Mean[MultinormalDistribution[{0,0},{{1,2},{2,1}}]]",
      "Mean[MultinormalDistribution[{0, 0}, {{1, 2}, {2, 1}}]]",
      &[
        "MultinormalDistribution::posdefprm: The value {{1, 2}, {2, 1}} at position 2 in MultinormalDistribution[{0, 0}, {{1, 2}, {2, 1}}] is expected to be a symmetric positive definite matrix.",
      ],
    );
    reports(
      "Mean[MultinormalDistribution[{0,0},{{1,2,3},{4,5,6}}]]",
      "Mean[MultinormalDistribution[{0, 0}, {{1, 2, 3}, {4, 5, 6}}]]",
      &[
        "MultinormalDistribution::posdefprm: The value {{1, 2, 3}, {4, 5, 6}} at position 2 in MultinormalDistribution[{0, 0}, {{1, 2, 3}, {4, 5, 6}}] is expected to be a symmetric positive definite matrix.",
      ],
    );
    reports(
      "AffineTransform[5]",
      "AffineTransform[5]",
      &[
        "AffineTransform::inpf: 5 is not a matrix or a list containing a matrix and a vector.",
      ],
    );
    reports(
      "AffineTransform[{1,2}]",
      "AffineTransform[{1, 2}]",
      &[
        "AffineTransform::inpf: {1, 2} is not a matrix or a list containing a matrix and a vector.",
      ],
    );
    reports(
      "AffineTransform[{{1,2},{3,4,5}}]",
      "AffineTransform[{{1, 2}, {3, 4, 5}}]",
      &[
        "AffineTransform::inpf: {{1, 2}, {3, 4, 5}} is not a matrix or a list containing a matrix and a vector.",
      ],
    );
    reports(
      "LinearFractionalTransform[5]",
      "LinearFractionalTransform[5]",
      &[
        "LinearFractionalTransform::inpf: 5 is not a matrix or a list containing a matrix, two vectors and a scalar.",
      ],
    );
    reports(
      "ReflectionTransform[{1,1},{1,2,3}]",
      "ReflectionTransform[{1, 1}, {1, 2, 3}]",
      &[
        "ReflectionTransform::idim: {1, 1} and {1, 2, 3} must have the same length.",
      ],
    );
    reports(
      "ReflectionTransform[{0,0}]",
      "ReflectionTransform[{0, 0}]",
      &[
        "ReflectionTransform::idir: Direction vector {0, 0} has zero magnitude.",
      ],
    );
    reports(
      "MomentOfInertia[Triangle[],{0,0,0}]",
      "MomentOfInertia[Triangle[{{0, 0}, {1, 0}, {0, 1}}], {0, 0, 0}]",
      &[
        "MomentOfInertia::realnl: {0, 0, 0} should be a real-valued point or list of points in dimension 2.",
      ],
    );
    reports(
      "MomentOfInertia[Disk[],{0,0},{1,2,3}]",
      "MomentOfInertia[Disk[{0, 0}], {0, 0}, {1, 2, 3}]",
      &[
        "MomentOfInertia::realnl: {1, 2, 3} should be a real-valued point or list of points in dimension 2.",
      ],
    );
    reports(
      "CDF[NormalDistribution[1],x]",
      "CDF[NormalDistribution[1], x]",
      &[
        "NormalDistribution::argr: NormalDistribution called with 1 argument; 2 arguments are expected.",
      ],
    );
    reports(
      "PDF[NormalDistribution[1,2,3],x]",
      "PDF[NormalDistribution[1, 2, 3], x]",
      &[
        "NormalDistribution::argrx: NormalDistribution called with 3 arguments; 2 arguments are expected.",
      ],
    );
    reports(
      "Expectation[x,Distributed[x,PoissonDistribution[1,2]]]",
      "Expectation[x, Distributed[x, PoissonDistribution[1, 2]]]",
      &[
        "PoissonDistribution::argx: PoissonDistribution called with 2 arguments; 1 argument is expected.",
      ],
    );
    reports(
      r#"CharacterName["a","XMLName"]"#,
      "CharacterName[a, XMLName]",
      &[
        "CharacterName::nat: The argument XMLName is not a known character name type.",
      ],
    );
    reports(
      r#"CharacterName["a","WolframName"]"#,
      "CharacterName[a, WolframName]",
      &[
        "CharacterName::nat: The argument WolframName is not a known character name type.",
      ],
    );
    reports(
      r#"CharacterName["a","WolframCharacterName"]"#,
      "CharacterName[a, WolframCharacterName]",
      &[
        "CharacterName::nat: The argument WolframCharacterName is not a known character name type.",
      ],
    );
    reports(
      r#"CharacterName["a","Name"]"#,
      "CharacterName[a, Name]",
      &[
        "CharacterName::nat: The argument Name is not a known character name type.",
      ],
    );
    reports(
      r#"CharacterName["a","EntityName"]"#,
      "CharacterName[a, EntityName]",
      &[
        "CharacterName::nat: The argument EntityName is not a known character name type.",
      ],
    );
    reports(
      "Nearest[{1,2,3,10},4,{0,1}]",
      "Nearest[{1, 2, 3, 10}, 4, {0, 1}]",
      &[
        "Nearest::near3: {0, 1} is neither a non-negative integer nor a list of the form {n, r} with n a positive integer and r a non-negative search radius.",
      ],
    );
    reports(
      "Nearest[{1,2,3,10},4,{2,-1}]",
      "Nearest[{1, 2, 3, 10}, 4, {2, -1}]",
      &[
        "Nearest::near3: {2, -1} is neither a non-negative integer nor a list of the form {n, r} with n a positive integer and r a non-negative search radius.",
      ],
    );
    reports(
      "Nearest[{1,2,3,10},4,x]",
      "Nearest[{1, 2, 3, 10}, 4, x]",
      &[
        "Nearest::near3: x is neither a non-negative integer nor a list of the form {n, r} with n a positive integer and r a non-negative search radius.",
      ],
    );
    reports(
      r#"Nearest[{1,2,3,10},4,"a"]"#,
      "Nearest[{1, 2, 3, 10}, 4, a]",
      &[
        "Nearest::near3: a is neither a non-negative integer nor a list of the form {n, r} with n a positive integer and r a non-negative search radius.",
      ],
    );
    reports(
      "Nearest[{1,2,3,10},4,0]",
      "Nearest[{1, 2, 3, 10}, 4, 0]",
      &[
        "Nearest::near3: 0 is neither a non-negative integer nor a list of the form {n, r} with n a positive integer and r a non-negative search radius.",
      ],
    );
    reports(
      "Nearest[{{1,2},{3}},{1,2}]",
      "Nearest[{{1, 2}, {3}}, {1, 2}]",
      &[
        "Nearest::near1: {{1, 2}, {3}} is neither a list of real points nor a valid list of rules.",
      ],
    );
    reports(
      "Nearest[{1,{3}},2]",
      "Nearest[{1, {3}}, 2]",
      &[
        "Nearest::near1: {1, {3}} is neither a list of real points nor a valid list of rules.",
      ],
    );
    reports(
      "Differences[a b]",
      "Differences[a*b]",
      &[
        "Differences::listrp: List, SparseArray object or structured array expected at position 1 in Differences[a b].",
      ],
    );
    reports(
      "Differences[a+b,2]",
      "Differences[a + b, 2]",
      &[
        "Differences::listrp: List, SparseArray object or structured array expected at position 1 in Differences[a + b, 2].",
      ],
    );
    reports(
      "FromLetterNumber[1.5]",
      "FromLetterNumber[1.5, English]",
      &[
        "FromLetterNumber::nlst: The argument 1.5 is not an integer or a list of integers.",
        "FromLetterNumber::nlst: The argument 1.5 is not an integer or a list of integers.",
      ],
    );
    reports(
      "PermutationPower[Cycles[{{1,2},{2,3}}],2]",
      "PermutationPower[Cycles[{{1, 2}, {2, 3}}], 2]",
      &[
        "Cycles::reppoint: Cycles[{{1, 2}, {2, 3}}] contains repeated integers.",
      ],
    );
    reports(
      "PermutationPower[Cycles[{{1,2},{2,3}}],-1]",
      "PermutationPower[Cycles[{{1, 2}, {2, 3}}], -1]",
      &[
        "Cycles::reppoint: Cycles[{{1, 2}, {2, 3}}] contains repeated integers.",
      ],
    );
    reports(
      "MomentOfInertia[Ball[],{1,2}]",
      "MomentOfInertia[Ball[{0, 0, 0}], {1, 2}]",
      &[
        "MomentOfInertia::realnl: {1, 2} should be a real-valued point or list of points in dimension 3.",
      ],
    );
    reports(
      "{{1,2},{3,4}}[[{1,5},1]]",
      "{{1, 2}, {3, 4}}[[{1, 5},1]]",
      &["Part::partw: Part {1, 5} of {{1, 2}, {3, 4}} does not exist."],
    );
    reports(
      "{{1,2},{3,4}}[[{1,2},{1,5}]]",
      "{{1, 2}, {3, 4}}[[{1, 2},{1, 5}]]",
      &["Part::partw: Part {1, 5} of {1, 2} does not exist."],
    );
    reports(
      "{{1,2},{3,4}}[[1;;2,{1,5}]]",
      "{{1, 2}, {3, 4}}[[Span[1, 2],{1, 5}]]",
      &["Part::partw: Part {1, 5} of {1, 2} does not exist."],
    );
    reports(
      "TensorTranspose[{{1,2},{3,4}},{1.5,2}]",
      "TensorTranspose[{{1, 2}, {3, 4}}, {1.5, 2}]",
      &[
        "TensorTranspose::symmperm: Invalid permutation or symmetry generator {1.5, 2}.",
      ],
    );
    reports(
      "TensorTranspose[{{1,2},{3,4}},{2,-1}]",
      "TensorTranspose[{{1, 2}, {3, 4}}, {2, -1}]",
      &[
        "TensorTranspose::symmperm: Invalid permutation or symmetry generator {2, -1}.",
      ],
    );
    reports(
      "TensorTranspose[{{1,2},{3,4}},{2,2}]",
      "TensorTranspose[{{1, 2}, {3, 4}}, {2, 2}]",
      &[
        "TensorTranspose::symmperm: Invalid permutation or symmetry generator {2, 2}.",
      ],
    );
    reports(
      "NSolve[x==1,x>2]",
      "NSolve[x == 1, x > 2]",
      &["NSolve::ivar: x > 2 is not a valid variable."],
    );
    reports(
      "Solve[x==1,Not[a]]",
      "Solve[x == 1,  !a]",
      &["Solve::ivar: !a is not a valid variable."],
    );
    reports(
      "Solve[x==1&&y==2,x&&y]",
      "Solve[x == 1 && y == 2, x && y]",
      &["Solve::ivar: x && y is not a valid variable."],
    );
  }

  #[test]
  fn messages_about_arguments() {
    for (input, message) in [
      (
        "Reduce[a > 0, {x, y}, {y, z}]",
        "Reduce::disj: Variable lists {x, y} and {y, z} should be disjoint.",
      ),
      (
        "Reduce[x + 1, x]",
        "Reduce::naqs: 1 + x is not a quantified system of equations and \
         inequalities.",
      ),
      (
        "DSolve[y'[x] == y[x, x], y[x], x]",
        "DSolve::dvlen: The function y[x, x] does not have the same number \
         of arguments as independent variables (1).",
      ),
      (
        "Integrate[a x, x, Foo -> 1]",
        "Integrate::optx: Unknown option Foo in Integrate[a x, x, Foo -> 1].",
      ),
      (
        "{{1, 2}, {3, 4}}[[{1, 5}, 1]]",
        "Part::partw: Part {1, 5} of {{1, 2}, {3, 4}} does not exist.",
      ),
      (
        "ThreeJSymbol[{1, 0}, {1, 0}, {3, 0}]",
        "ClebschGordan::tri: ThreeJSymbol[{1, 0}, {1, 0}, {3, 0}] is not \
         triangular.",
      ),
      (
        "Nearest[{1, 2, 3}, 4, x]",
        "Nearest::near3: x is neither a non-negative integer nor a list of \
         the form {n, r} with n a positive integer and r a non-negative \
         search radius.",
      ),
      (
        "MomentOfInertia[Ball[], {1, 2}]",
        "MomentOfInertia::realnl: {1, 2} should be a real-valued point or \
         list of points in dimension 3.",
      ),
    ] {
      clear_state();
      let warnings = interpret_with_stdout(input).unwrap().warnings;
      assert_eq!(warnings, [message], "{input}");
    }
  }

  // Mutations of seed 7.
  #[test]
  fn seed_7_mutations() {
    static CASES: &[(&str, &str)] = &[
      ("Reverse[<|a->1,b->2|>,1]/.a->b", "<|b -> 2, a -> 1|>"),
      ("Reverse[<|a->1,b->2|>]/.a->b", "<|b -> 2, a -> 1|>"),
      ("<|a->1,b->2|>/.a->b", "<|a -> 1, b -> 2|>"),
      ("<|b->2,a->1|>/.a->b", "<|b -> 2, a -> 1|>"),
      ("<|a->1,b->2|>/.a->c", "<|a -> 1, b -> 2|>"),
      ("<|a->1,b->a|>/.a->c", "<|a -> 1, b -> c|>"),
      (
        r#"g[n_/;n>10]:="big";g[n_/;n>0]:="small";g[n_]:="zero";g[22]"#,
        "big",
      ),
      (r#"g[n_/;n>0]:="small";g[n_]:="zero";g[22]"#, "small"),
      ("FindIntegerNullVector[{2,6}]", "{-3, 1}"),
      ("FindIntegerNullVector[{1,2,10}]", "{0, -5, 1}"),
      ("FindIntegerNullVector[{1,2}]", "{-2, 1}"),
      ("FindIntegerNullVector[{3,5}]", "{-5, 3}"),
      ("FindIntegerNullVector[{1,1}]", "{1, -1}"),
      ("FindIntegerNullVector[{1,2,3}]", "{1, 1, -1}"),
      ("FindIntegerNullVector[{4,6,9}]", "{0, 3, -2}"),
      ("LatticeReduce[{{1,-1},{0,1},{2,3}}]", "{{1, 0}, {0, 1}}"),
      ("LatticeReduce[{{1,1},{0,1},{2,3}}]", "{{1, 0}, {0, 1}}"),
      ("LatticeReduce[{{1,0},{0,1},{2,3}}]", "{{1, 0}, {0, 1}}"),
      ("Integrate[Cosh[3x]^3,x]", "Sinh[3*x]/3 + Sinh[3*x]^3/9"),
      ("Integrate[Cosh[x]^3,x]", "Sinh[x] + Sinh[x]^3/3"),
      ("Integrate[Sinh[3x]^3,x]", "-1/4*Cosh[3*x] + Cosh[9*x]/36"),
      ("Integrate[Cos[3x]^3,x]", "Sin[3*x]/3 - Sin[3*x]^3/9"),
      (
        "Integrate[Cosh[2x]^5,x]",
        "Sinh[2*x]/2 + Sinh[2*x]^3/3 + Sinh[2*x]^5/10",
      ),
      (
        "Integrate[Sinh[2x]^5,x]",
        "(5*Cosh[2*x])/16 - (5*Cosh[6*x])/96 + Cosh[10*x]/160",
      ),
      ("2FortranForm[Exp[x]]", "2*FortranForm[E^x]"),
      ("2CForm[Exp[x]]", "2*CForm[E^x]"),
      ("2TeXForm[Exp[x]]", "2*TeXForm[E^x]"),
      ("Abs[1/2-I f[x]]", "Abs[1/2 - I*f[x]]"),
      ("Quotient[7/2,3/(2I),0]", "2*I"),
      ("Quotient[7,2,1]", "3"),
      ("Quotient[7.5,2,1]", "3"),
      ("Quotient[7,2I,1]", "-3*I"),
      ("Quotient[7,2I]", "-4*I"),
      ("Depth[GegenbauerC[1/2,1,x]]", "5"),
      (
        "GegenbauerC[1/2,1,x]",
        "Sin[(3*ArcCos[x])/2]/(Sqrt[1 - x]*Sqrt[1 + x])",
      ),
      ("GegenbauerC[2,1/2,x]", "(-1 + 3*x^2)/2"),
      (
        "DSolve[y''[x]+y[x]==Sin[x],y[x],x]",
        "{{y[x] -> C[1]*Cos[x] + C[2]*Sin[x] + (-2*x*Cos[x] - 2*Cos[x]^2*Sin[x] + Cos[x]*Sin[2*x])/4}}",
      ),
      (
        "DSolve[y''[x]+4y[x]==Sin[2x],y[x],x]",
        "{{y[x] -> C[1]*Cos[2*x] + C[2]*Sin[2*x] + (-4*x*Cos[2*x] - Cos[4*x]*Sin[2*x] + Cos[2*x]*Sin[4*x])/16}}",
      ),
      ("f[;;2I]", "f[Span[1, 2*I]]"),
      (
        "PDF[LogSeriesDistribution[t],Infinity]",
        "PDF[LogSeriesDistribution[t], Infinity]",
      ),
      (
        "PDF[PoissonDistribution[t],Infinity]",
        "PDF[PoissonDistribution[t], Infinity]",
      ),
      (
        "PDF[NormalDistribution[],Infinity]",
        "PDF[NormalDistribution[0, 1], Infinity]",
      ),
      ("CDF[NormalDistribution[],Infinity]", "1"),
      (
        "PDF[GeometricDistribution[1/2],Infinity]",
        "PDF[GeometricDistribution[1/2], Infinity]",
      ),
      ("Reduce[Arg[x]>=0,x,Reals]", "True"),
      ("Reduce[Arg[x]==0,x,Reals]", "x >= 0"),
      ("Reduce[Sign[x]==1,x,Reals]", "x > 0"),
      ("ValueQ[FactorList[y-x]]", "True"),
      ("ValueQ[1+1]", "True"),
      ("ValueQ[f[x]]", "False"),
      ("ValueQ[Sin[x]]", "True"),
      ("ValueQ[Sin[0]]", "True"),
      ("ValueQ[5]", "False"),
      ("Cot[2/3]^-2.", "0.619121732714184"),
      ("Sin[2]^2.", "0.826821810431806"),
      ("Pi^-2.", "0.10132118364233778"),
      ("Log[3]^1.5", "1.1515072557929922"),
      ("Sqrt[2]^2.", "2.0000000000000004"),
      ("BooleanMinterms[{3,2,6},{b,c}]", "b"),
      ("BooleanMinterms[{3,2},{b,c}]", "b"),
      ("BooleanMinterms[{1,2,3},{b,c}]", "b || c"),
      (
        "BooleanMinterms[{2,6,4},{a,b,c}]",
        "(a &&  !c) || (b &&  !c)",
      ),
      ("BooleanMaxterms[{3,2},{b,c}]", "b"),
      (
        "Perimeter[DiskSegment[{0,0},{3,2},{0,Pi}]]",
        "6 + 4*EllipticE[-5/4]",
      ),
      (
        "Perimeter[DiskSegment[{0,0},{3,2},{0,Pi/2}]]",
        "5 + 2*EllipticE[-5/4]",
      ),
      ("Area[DiskSegment[{0,0},{3,2},{0,Pi}]]", "3*Pi"),
      ("Normalize[{0,-1.5}]", "{0., -1.}"),
      ("Normalize[{0,3,4.}]", "{0., 0.6000000000000001, 0.8}"),
      ("Normalize[{1.,0}]", "{1., 0.}"),
      ("Eigenvalues[{{a,5},{1,a}}]", "{-Sqrt[5] + a, Sqrt[5] + a}"),
      ("Eigenvalues[{{a,2},{1,a}}]", "{-Sqrt[2] + a, Sqrt[2] + a}"),
      (
        "Eigenvalues[{{a,3},{2,b}}]",
        "{(a + b - Sqrt[24 + a^2 - 2*a*b + b^2])/2, (a + b + Sqrt[24 + a^2 - 2*a*b + b^2])/2}",
      ),
      (
        "Eigensystem[{{a,5},{1,a}}]",
        "{{-Sqrt[5] + a, Sqrt[5] + a}, {{-Sqrt[5], 1}, {Sqrt[5], 1}}}",
      ),
      ("Apart[(a+c)(b+d)]", "b*(a + c) + (a + c)*d"),
      ("Apart[(a+b)(c+d)]", "(a + b)*c + (a + b)*d"),
      ("Apart[(x+1)(y+2)]", "2*(1 + x) + (1 + x)*y"),
      ("Apart[(x+1)(x+2)]", "2 + 3*x + x^2"),
      ("GoodmanKruskalGamma[{2,3,1,5,4}]", "1"),
      ("KendallTau[{2,3,1}]", "1"),
      (
        "SeriesCoefficient[Log[8+x],{x,-1,n}]",
        "Piecewise[{{-((-1/7)^n/n), n >= 1}, {Log[7], n == 0}}, 0]",
      ),
      (
        "SeriesCoefficient[Log[1+x],{x,0,n}]",
        "Piecewise[{{-((-1)^n/n), n >= 1}}, 0]",
      ),
      (
        "SeriesCoefficient[Log[2+3x],{x,0,n}]",
        "Piecewise[{{-((-3/2)^n/n), n >= 1}, {Log[2], n == 0}}, 0]",
      ),
      (
        "SeriesCoefficient[1/(3+x),{x,1,n}]",
        "Piecewise[{{(-1)^n*4^(-1 - n), n >= 0}}, 0]",
      ),
      (
        "SeriesCoefficient[Exp[x],{x,1,n}]",
        "Piecewise[{{E/n!, n >= 0}}, 0]",
      ),
      (
        "SeriesCoefficient[Sin[x],{x,1,n}]",
        "Piecewise[{{Sin[1 + (n*Pi)/2]/n!, n >= 0}}, 0]",
      ),
      ("ValueQ[{1,2}]", "False"),
      ("ValueQ[List]", "False"),
      ("ValueQ[Sin]", "False"),
      ("ValueQ[a->b]", "True"),
      ("ValueQ[a==b]", "True"),
      ("ValueQ[#&]", "True"),
      ("ValueQ[f[1][2]]", "False"),
      ("ValueQ[Automatic[1]]", "False"),
      ("ValueQ[Hold[x]]", "False"),
      ("ValueQ[Rational[1,2]]", "True"),
      ("ValueQ[Rule[a,b]]", "True"),
      ("ValueQ[Circle[]]", "True"),
      ("ValueQ[Graphics[{}]]", "True"),
      ("ValueQ[Plot[x,{x,0,1}]]", "True"),
      (r#"ValueQ["a"]"#, "False"),
      ("ValueQ[x^2]", "True"),
      ("ValueQ[-x]", "True"),
      ("ValueQ[x+1]", "True"),
      ("ValueQ[$Version]", "True"),
      ("ValueQ[Pi]", "False"),
      ("ValueQ[Red]", "True"),
      ("ValueQ[If[a,b]]", "True"),
      ("ValueQ[HoldForm[1]]", "False"),
      ("ValueQ[<|a->1|>]", "True"),
      ("ValueQ[f/@{1}]", "True"),
      ("ValueQ[x;y]", "True"),
      ("ValueQ[!a]", "True"),
      ("ValueQ[a&&b]", "True"),
      ("ValueQ[x[[1]]]", "True"),
      (r#"ValueQ[Quantity[1,"Meters"]]"#, "True"),
      ("ValueQ[Interval[{1,2}]]", "True"),
      ("ValueQ[x_]", "False"),
      ("ValueQ[x__]", "False"),
      ("ValueQ[Integrate[x,x]]", "True"),
      ("ValueQ[Legended[1,2]]", "True"),
      ("ValueQ[Missing[]]", "False"),
      (r#"ValueQ[Missing["a"]]"#, "False"),
      ("ValueQ[Style[1,2]]", "True"),
      ("ValueQ[Mean[{1,2}]]", "True"),
      ("ValueQ[Sin[x,y]]", "True"),
      ("ValueQ[1.5]", "False"),
      ("ValueQ[f[]]", "False"),
      ("f[]:=1;ValueQ[f[2]]", "True"),
      ("f[1][2]=3;ValueQ[f[1][2]]", "True"),
      ("f[1][2]=3;ValueQ[f[1]]", "True"),
      ("ValueQ[Integer]", "False"),
      ("ValueQ[Slot[1]]", "False"),
      ("ValueQ[x|y]", "False"),
      ("ValueQ[x..]", "False"),
      ("ValueQ[Row[{1}]]", "True"),
      ("<|{a}->1,b->2|>/.a->c", "<|{a} -> 1, b -> 2|>"),
      ("<|f[a]->1,b->2|>/.a->c", "<|f[a] -> 1, b -> 2|>"),
      ("<|a->1|>/.x_Symbol:>g[x]", "g[Association][a -> 1]"),
      ("<|a->1|>/.x_Integer:>g[x]", "<|a -> g[1]|>"),
      ("<|1->1|>/.x_Integer:>g[x]", "<|1 -> g[1]|>"),
      ("ReplaceAll[<|a->1|>,a->b]", "<|a -> 1|>"),
      ("ReplaceRepeated[<|a->a|>,a->b]", "<|a -> b|>"),
      ("<|a->1|>/.(a->1)->5", "<|a -> 1|>"),
      ("<|a->1|>/.Rule->List", "<|a -> 1|>"),
      ("<|a->1|>/.Association->f", "f[a -> 1]"),
      ("Replace[<|a->1|>,a->b,{1}]", "<|a -> 1|>"),
      ("Replace[<|a->1|>,a->b,All]", "<|a -> 1|>"),
      ("Replace[<|a->1|>,1->b,All]", "<|a -> b|>"),
      ("Replace[<|a->1|>,1->b,{1}]", "<|a -> b|>"),
      ("<|a->b|>/.{a->1,b->2}", "<|a -> 2|>"),
      (r#"<|"a"->"b"|>/."a"->1"#, "<|a -> b|>"),
      ("<|a:>b|>/.b->2", "<|a :> 2|>"),
      ("<|a:>b+a|>/.a->2", "<|a :> b + 2|>"),
      ("{<|a->b|>,a}/.a->1", "{<|a -> b|>, 1}"),
      ("f[<|a->a|>]/.a->1", "f[<|a -> 1|>]"),
      ("Normal[<|a->a|>/.a->1]", "{a -> 1}"),
      ("x=<|a->1|>;x/.a->b", "<|a -> 1|>"),
      ("Block[{a=3},<|a->1|>]", "<|3 -> 1|>"),
      ("With[{a=3},<|a->a|>]", "<|3 -> 3|>"),
      ("Function[a,<|a->a|>][3]", "<|3 -> 3|>"),
      ("Function[<|#->#|>][3]", "<|3 -> 3|>"),
      ("f[z_]:=<|z->z|>;f[2]", "<|2 -> 2|>"),
      ("{1}/.x_:><|x->1|>", "<|{1} -> 1|>"),
      ("Module[{a},a=3;<|a->a|>]", "<|3 -> 3|>"),
      ("LatticeReduce[{{0,1},{1,0},{2,3}}]", "{{1, 0}, {0, 1}}"),
      ("LatticeReduce[{{0,1},{1,0}}]", "{{0, 1}, {1, 0}}"),
      ("LatticeReduce[{{1,-1},{0,1}}]", "{{0, 1}, {1, 0}}"),
      ("LatticeReduce[{{1,1},{0,1}}]", "{{0, 1}, {1, 0}}"),
      ("LatticeReduce[{{0,1},{1,1}}]", "{{0, 1}, {1, 0}}"),
      (
        "LatticeReduce[{{1,-1},{0,1},{2,3},{5,7}}]",
        "{{1, 0}, {0, 1}}",
      ),
      ("LatticeReduce[{{2,1},{1,2},{1,1}}]", "{{1, 0}, {0, 1}}"),
      ("LatticeReduce[{{1,2},{2,4}}]", "{{1, 2}}"),
      ("LatticeReduce[{{1,2},{2,4},{3,7}}]", "{{1, 0}, {0, 1}}"),
      ("LatticeReduce[{{4,2},{6,4},{1,1}}]", "{{1, 1}, {-1, 1}}"),
      (
        "LatticeReduce[{{1,2,3},{4,5,6},{7,8,9}}]",
        "{{-2, -1, 0}, {-1, 1, 3}}",
      ),
      (
        "LatticeReduce[{{1,2,3},{4,5,6},{7,8,10}}]",
        "{{0, 0, 1}, {-1, 1, 0}, {2, 1, 0}}",
      ),
      (
        "LatticeReduce[{{1,2,3},{4,5,6},{7,8,10},{1,1,1}}]",
        "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}",
      ),
      (
        "LatticeReduce[{{1,0,12345},{0,1,12345}}]",
        "{{-1, 1, 0}, {1, 0, 12345}}",
      ),
      ("LatticeReduce[{{3},{5}}]", "{{1}}"),
      ("LatticeReduce[{{6},{4},{9}}]", "{{1}}"),
      ("LatticeReduce[{{0,0},{1,2}}]", "{{1, 2}}"),
      ("FindIntegerNullVector[{2,1}]", "{1, -2}"),
      ("FindIntegerNullVector[{3,7}]", "{7, -3}"),
      ("FindIntegerNullVector[{7,3}]", "{-3, 7}"),
      ("FindIntegerNullVector[{-3,7}]", "{7, 3}"),
      ("FindIntegerNullVector[{3,-7}]", "{7, 3}"),
      ("FindIntegerNullVector[{1,3}]", "{-3, 1}"),
      ("FindIntegerNullVector[{2,2}]", "{1, -1}"),
      ("FindIntegerNullVector[{1,-1}]", "{1, 1}"),
      ("FindIntegerNullVector[{1,1,1}]", "{1, 0, -1}"),
      ("FindIntegerNullVector[{1,1,2}]", "{1, -1, 0}"),
      ("FindIntegerNullVector[{1,2,2}]", "{0, 1, -1}"),
      ("FindIntegerNullVector[{1,2,4}]", "{0, -2, 1}"),
      ("FindIntegerNullVector[{1,2,5}]", "{-1, -2, 1}"),
      ("FindIntegerNullVector[{1,3,10}]", "{-1, -3, 1}"),
      ("FindIntegerNullVector[{2,3,5}]", "{1, 1, -1}"),
      ("FindIntegerNullVector[{2,3,7}]", "{-2, -1, 1}"),
      ("FindIntegerNullVector[{3,2,1}]", "{1, -1, -1}"),
      ("FindIntegerNullVector[{10,2,1}]", "{1, -4, -2}"),
      ("FindIntegerNullVector[{1,2,3,4}]", "{0, -2, 0, 1}"),
      ("FindIntegerNullVector[{1,2,3,4,5}]", "{0, 1, 1, 0, -1}"),
      ("FindIntegerNullVector[{12,18,30}]", "{1, 1, -1}"),
      ("FindIntegerNullVector[{1,10,100}]", "{0, -10, 1}"),
      ("FindIntegerNullVector[{1/2,1/3}]", "{2, -3}"),
      ("FindIntegerNullVector[{1.5,2.5}]", "{-5, 3}"),
      ("FindIntegerNullVector[{Log[2],Log[4]}]", "{-2, 1}"),
      (
        "FindIntegerNullVector[{Log[2],Log[3],Log[6]}]",
        "{1, 1, -1}",
      ),
      (
        "FindIntegerNullVector[{Pi,ArcTan[1/5],ArcTan[1/239]}]",
        "{1, -16, 4}",
      ),
      (
        "FindIntegerNullVector[{1,GoldenRatio,GoldenRatio^2}]",
        "{1, 1, -1}",
      ),
      ("FindIntegerNullVector[{1,Sqrt[2],Sqrt[8]}]", "{0, 2, -1}"),
      ("BooleanMinterms[{1,3},{b,c}]", "c"),
      ("BooleanMaxterms[{1,3},{b,c}]", "c"),
      ("BooleanMinimize[BooleanFunction[10,2]@@{b,c}]", "c"),
      (r#"BooleanConvert[BooleanFunction[10,2]@@{b,c},"DNF"]"#, "c"),
      ("BooleanMinterms[{0,2,3},{b,c}]", "b ||  !c"),
      ("BooleanMaxterms[{0,2,3},{b,c}]", "b &&  !c"),
      ("BooleanMinimize[BooleanFunction[13,2]@@{b,c}]", "b ||  !c"),
      (
        r#"BooleanConvert[BooleanFunction[13,2]@@{b,c},"DNF"]"#,
        "b ||  !c",
      ),
      ("BooleanMinterms[{2,3,0},{b,c}]", "b ||  !c"),
      ("BooleanMaxterms[{2,3,0},{b,c}]", "b &&  !c"),
      ("BooleanMinimize[BooleanFunction[12,2]@@{b,c}]", "b"),
      (r#"BooleanConvert[BooleanFunction[12,2]@@{b,c},"DNF"]"#, "b"),
      ("BooleanMinterms[{3,2,0},{b,c}]", "b ||  !c"),
      ("BooleanMaxterms[{3,2,0},{b,c}]", "b &&  !c"),
      ("BooleanMinterms[{1,2},{b,c}]", "(b &&  !c) || ( !b && c)"),
      ("BooleanMaxterms[{1,2},{b,c}]", "( !b || c) && (b ||  !c)"),
      (
        "BooleanMinimize[BooleanFunction[6,2]@@{b,c}]",
        "(b &&  !c) || ( !b && c)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[6,2]@@{b,c},"DNF"]"#,
        "(b &&  !c) || ( !b && c)",
      ),
      ("BooleanMinterms[{0,1},{b,c}]", " !b"),
      ("BooleanMaxterms[{0,1},{b,c}]", " !b"),
      ("BooleanMinimize[BooleanFunction[3,2]@@{b,c}]", " !b"),
      (
        r#"BooleanConvert[BooleanFunction[3,2]@@{b,c},"DNF"]"#,
        " !b",
      ),
      ("BooleanMinterms[{2,1},{b,c}]", "(b &&  !c) || ( !b && c)"),
      ("BooleanMaxterms[{2,1},{b,c}]", "( !b || c) && (b ||  !c)"),
      ("BooleanMinterms[{3,1,2},{b,c}]", "b || c"),
      ("BooleanMaxterms[{3,1,2},{b,c}]", "b && c"),
      ("BooleanMinimize[BooleanFunction[14,2]@@{b,c}]", "b || c"),
      (
        r#"BooleanConvert[BooleanFunction[14,2]@@{b,c},"DNF"]"#,
        "b || c",
      ),
      ("BooleanMinterms[{2,0},{b,c}]", " !c"),
      ("BooleanMaxterms[{2,0},{b,c}]", " !c"),
      ("BooleanMinimize[BooleanFunction[5,2]@@{b,c}]", " !c"),
      (
        r#"BooleanConvert[BooleanFunction[5,2]@@{b,c},"DNF"]"#,
        " !c",
      ),
      (
        "BooleanMinterms[{4,5,3},{a,b,c}]",
        "(a &&  !b) || ( !a && b && c)",
      ),
      (
        "BooleanMaxterms[{4,5,3},{a,b,c}]",
        "( !a || b || c) && (a ||  !b)",
      ),
      (
        "BooleanMinimize[BooleanFunction[56,3]@@{a,b,c}]",
        "(a &&  !b) || ( !a && b && c)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[56,3]@@{a,b,c},"DNF"]"#,
        "(a &&  !b) || ( !a && b && c)",
      ),
      ("BooleanMinterms[{4,3,7,6,2,5,1},{a,b,c}]", "a || b || c"),
      ("BooleanMaxterms[{4,3,7,6,2,5,1},{a,b,c}]", "a && b && c"),
      (
        "BooleanMinimize[BooleanFunction[254,3]@@{a,b,c}]",
        "a || b || c",
      ),
      (
        r#"BooleanConvert[BooleanFunction[254,3]@@{a,b,c},"DNF"]"#,
        "a || b || c",
      ),
      (
        "BooleanMinterms[{3,2,5,0,6,7},{a,b,c}]",
        "(a && c) || ( !a &&  !c) || b",
      ),
      (
        "BooleanMaxterms[{3,2,5,0,6,7},{a,b,c}]",
        "( !a ||  !c) && (a || c) && b",
      ),
      (
        "BooleanMinimize[BooleanFunction[237,3]@@{a,b,c}]",
        "(a && c) || ( !a &&  !c) || b",
      ),
      (
        r#"BooleanConvert[BooleanFunction[237,3]@@{a,b,c},"DNF"]"#,
        "(a && c) || ( !a &&  !c) || b",
      ),
      ("BooleanMinterms[{2,5,7,4,0,6,3},{a,b,c}]", "a || b ||  !c"),
      ("BooleanMaxterms[{2,5,7,4,0,6,3},{a,b,c}]", "a && b &&  !c"),
      (
        "BooleanMinimize[BooleanFunction[253,3]@@{a,b,c}]",
        "a || b ||  !c",
      ),
      (
        r#"BooleanConvert[BooleanFunction[253,3]@@{a,b,c},"DNF"]"#,
        "a || b ||  !c",
      ),
      (
        "BooleanMinterms[{4,2,0,5,3,6,1},{a,b,c}]",
        " !a ||  !b ||  !c",
      ),
      (
        "BooleanMaxterms[{4,2,0,5,3,6,1},{a,b,c}]",
        " !a &&  !b &&  !c",
      ),
      (
        "BooleanMinimize[BooleanFunction[127,3]@@{a,b,c}]",
        " !a ||  !b ||  !c",
      ),
      (
        r#"BooleanConvert[BooleanFunction[127,3]@@{a,b,c},"DNF"]"#,
        " !a ||  !b ||  !c",
      ),
      (
        "BooleanMinterms[{5,6},{a,b,c}]",
        "(a && b &&  !c) || (a &&  !b && c)",
      ),
      (
        "BooleanMaxterms[{5,6},{a,b,c}]",
        "(a ||  !b || c) && (a || b ||  !c)",
      ),
      (
        "BooleanMinimize[BooleanFunction[96,3]@@{a,b,c}]",
        "(a && b &&  !c) || (a &&  !b && c)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[96,3]@@{a,b,c},"DNF"]"#,
        "(a && b &&  !c) || (a &&  !b && c)",
      ),
      (
        "BooleanMinterms[{6,1},{a,b,c}]",
        "(a && b &&  !c) || ( !a &&  !b && c)",
      ),
      (
        "BooleanMaxterms[{6,1},{a,b,c}]",
        "( !a ||  !b || c) && (a || b ||  !c)",
      ),
      (
        "BooleanMinimize[BooleanFunction[66,3]@@{a,b,c}]",
        "(a && b &&  !c) || ( !a &&  !b && c)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[66,3]@@{a,b,c},"DNF"]"#,
        "(a && b &&  !c) || ( !a &&  !b && c)",
      ),
      (
        "BooleanMinterms[{4,3},{a,b,c}]",
        "(a &&  !b &&  !c) || ( !a && b && c)",
      ),
      (
        "BooleanMaxterms[{4,3},{a,b,c}]",
        "( !a || b || c) && (a ||  !b ||  !c)",
      ),
      (
        "BooleanMinimize[BooleanFunction[24,3]@@{a,b,c}]",
        "(a &&  !b &&  !c) || ( !a && b && c)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[24,3]@@{a,b,c},"DNF"]"#,
        "(a &&  !b &&  !c) || ( !a && b && c)",
      ),
      ("BooleanMinterms[{1,0,4,5,6},{a,b,c}]", "(a &&  !c) ||  !b"),
      ("BooleanMaxterms[{1,0,4,5,6},{a,b,c}]", "(a ||  !c) &&  !b"),
      (
        "BooleanMinimize[BooleanFunction[115,3]@@{a,b,c}]",
        "(a &&  !c) ||  !b",
      ),
      (
        r#"BooleanConvert[BooleanFunction[115,3]@@{a,b,c},"DNF"]"#,
        "(a &&  !c) ||  !b",
      ),
      (
        "BooleanMinterms[{5,4,2,6,1},{a,b,c}]",
        "(a &&  !b) || (b &&  !c) || ( !b && c)",
      ),
      (
        "BooleanMaxterms[{5,4,2,6,1},{a,b,c}]",
        "(a ||  !b) && ( !b || c) && (b ||  !c)",
      ),
      (
        "BooleanMinimize[BooleanFunction[118,3]@@{a,b,c}]",
        "(a &&  !b) || (b &&  !c) || ( !b && c)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[118,3]@@{a,b,c},"DNF"]"#,
        "(a &&  !b) || (b &&  !c) || ( !b && c)",
      ),
      ("BooleanMinterms[{4,0},{a,b,c}]", " !b &&  !c"),
      ("BooleanMaxterms[{4,0},{a,b,c}]", " !b ||  !c"),
      (
        "BooleanMinimize[BooleanFunction[17,3]@@{a,b,c}]",
        " !b &&  !c",
      ),
      (
        r#"BooleanConvert[BooleanFunction[17,3]@@{a,b,c},"DNF"]"#,
        " !b &&  !c",
      ),
      (
        "BooleanMinterms[{1,4},{a,b,c}]",
        "(a &&  !b &&  !c) || ( !a &&  !b && c)",
      ),
      (
        "BooleanMaxterms[{1,4},{a,b,c}]",
        "( !a ||  !b || c) && (a ||  !b ||  !c)",
      ),
      (
        "BooleanMinimize[BooleanFunction[18,3]@@{a,b,c}]",
        "(a &&  !b &&  !c) || ( !a &&  !b && c)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[18,3]@@{a,b,c},"DNF"]"#,
        "(a &&  !b &&  !c) || ( !a &&  !b && c)",
      ),
      (
        "BooleanMinterms[{6,15},{a,b,c,d}]",
        "(a && b && c && d) || ( !a && b && c &&  !d)",
      ),
      (
        "BooleanMaxterms[{6,15},{a,b,c,d}]",
        "( !a || b || c ||  !d) && (a || b || c || d)",
      ),
      (
        "BooleanMinimize[BooleanFunction[32832,4]@@{a,b,c,d}]",
        "(a && b && c && d) || ( !a && b && c &&  !d)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[32832,4]@@{a,b,c,d},"DNF"]"#,
        "(a && b && c && d) || ( !a && b && c &&  !d)",
      ),
      (
        "BooleanMinterms[{8,2,11,0,5,13},{a,b,c,d}]",
        "(a &&  !b && c && d) || ( !a &&  !b &&  !d) || (b &&  !c && d) || ( !b &&  !c &&  !d)",
      ),
      (
        "BooleanMaxterms[{8,2,11,0,5,13},{a,b,c,d}]",
        "( !a ||  !b ||  !d) && (a ||  !b || c || d) && ( !b ||  !c ||  !d) && (b ||  !c || d)",
      ),
      (
        "BooleanMinimize[BooleanFunction[10533,4]@@{a,b,c,d}]",
        "(a &&  !b && c && d) || ( !a &&  !b &&  !d) || (b &&  !c && d) || ( !b &&  !c &&  !d)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[10533,4]@@{a,b,c,d},"DNF"]"#,
        "(a &&  !b && c && d) || ( !a &&  !b &&  !d) || (b &&  !c && d) || ( !b &&  !c &&  !d)",
      ),
      (
        "BooleanMinterms[{4,14,13,6,12,7,8},{a,b,c,d}]",
        "(a && b &&  !c) || (a &&  !c &&  !d) || ( !a && b && c) || (b &&  !d)",
      ),
      (
        "BooleanMaxterms[{4,14,13,6,12,7,8},{a,b,c,d}]",
        "( !a || b || c) && (a || b ||  !c) && (a ||  !c ||  !d) && (b ||  !d)",
      ),
      (
        "BooleanMinimize[BooleanFunction[29136,4]@@{a,b,c,d}]",
        "(a && b &&  !c) || (a &&  !c &&  !d) || ( !a && b && c) || (b &&  !d)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[29136,4]@@{a,b,c,d},"DNF"]"#,
        "(a && b &&  !c) || (a &&  !c &&  !d) || ( !a && b && c) || (b &&  !d)",
      ),
      (
        "BooleanMinterms[{3,9,12,8,4,6,15,11},{a,b,c,d}]",
        "(a &&  !b &&  !c) || (a && c && d) || ( !a && b &&  !d) || (b &&  !c &&  !d) || ( !b && c && d)",
      ),
      (
        "BooleanMaxterms[{3,9,12,8,4,6,15,11},{a,b,c,d}]",
        "( !a || b ||  !d) && (a ||  !b ||  !c) && (a || c || d) && ( !b || c || d) && (b ||  !c ||  !d)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[39768,4]@@{a,b,c,d},"DNF"]"#,
        "(a &&  !b &&  !c) || (a && c && d) || ( !a && b &&  !d) || (b &&  !c &&  !d) || ( !b && c && d)",
      ),
      (
        "BooleanMinimize[BooleanFunction[51569,4]@@{a,b,c,d}]",
        "(a && c && d) || ( !a && b &&  !c) || (b && c &&  !d) || ( !b &&  !c &&  !d)",
      ),
      (
        "BooleanMinterms[{12,9},{a,b,c,d}]",
        "(a && b &&  !c &&  !d) || (a &&  !b &&  !c && d)",
      ),
      (
        "BooleanMaxterms[{12,9},{a,b,c,d}]",
        "(a ||  !b ||  !c || d) && (a || b ||  !c ||  !d)",
      ),
      (
        "BooleanMinimize[BooleanFunction[4608,4]@@{a,b,c,d}]",
        "(a && b &&  !c &&  !d) || (a &&  !b &&  !c && d)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[4608,4]@@{a,b,c,d},"DNF"]"#,
        "(a && b &&  !c &&  !d) || (a &&  !b &&  !c && d)",
      ),
      (
        "BooleanMinterms[{1,10,14,5},{a,b,c,d}]",
        "(a && c &&  !d) || ( !a &&  !c && d)",
      ),
      (
        "BooleanMaxterms[{1,10,14,5},{a,b,c,d}]",
        "( !a ||  !c || d) && (a || c ||  !d)",
      ),
      (
        "BooleanMinimize[BooleanFunction[17442,4]@@{a,b,c,d}]",
        "(a && c &&  !d) || ( !a &&  !c && d)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[17442,4]@@{a,b,c,d},"DNF"]"#,
        "(a && c &&  !d) || ( !a &&  !c && d)",
      ),
      (
        "BooleanMinterms[{11,10,5,9,15,4,7,0,8},{a,b,c,d}]",
        "(a &&  !b) || ( !a && b &&  !c) || (b && c && d) || ( !b &&  !c &&  !d)",
      ),
      (
        "BooleanMaxterms[{11,10,5,9,15,4,7,0,8},{a,b,c,d}]",
        "( !a || b ||  !c) && (a ||  !b) && ( !b ||  !c ||  !d) && (b || c || d)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[36785,4]@@{a,b,c,d},"DNF"]"#,
        "(a &&  !b) || ( !a && b &&  !c) || (b && c && d) || ( !b &&  !c &&  !d)",
      ),
      (
        "BooleanMinterms[{11,4},{a,b,c,d}]",
        "(a &&  !b && c && d) || ( !a && b &&  !c &&  !d)",
      ),
      (
        "BooleanMaxterms[{11,4},{a,b,c,d}]",
        "( !a || b ||  !c ||  !d) && (a ||  !b || c || d)",
      ),
      (
        "BooleanMinimize[BooleanFunction[2064,4]@@{a,b,c,d}]",
        "(a &&  !b && c && d) || ( !a && b &&  !c &&  !d)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[2064,4]@@{a,b,c,d},"DNF"]"#,
        "(a &&  !b && c && d) || ( !a && b &&  !c &&  !d)",
      ),
      (
        "BooleanMinterms[{9,15,14,5,2,12,11,10,8},{a,b,c,d}]",
        "(a &&  !b) || (a && c) || (a &&  !d) || ( !a && b &&  !c && d) || ( !b && c &&  !d)",
      ),
      (
        "BooleanMaxterms[{9,15,14,5,2,12,11,10,8},{a,b,c,d}]",
        "( !a || b ||  !c || d) && (a ||  !b) && (a || c) && (a ||  !d) && ( !b || c ||  !d)",
      ),
      (
        "BooleanMinimize[BooleanFunction[57124,4]@@{a,b,c,d}]",
        "(a &&  !b) || (a && c) || (a &&  !d) || ( !a && b &&  !c && d) || ( !b && c &&  !d)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[57124,4]@@{a,b,c,d},"DNF"]"#,
        "(a &&  !b) || (a && c) || (a &&  !d) || ( !a && b &&  !c && d) || ( !b && c &&  !d)",
      ),
      (
        "BooleanMinterms[{9,12,6,1,0,15},{a,b,c,d}]",
        "(a && b && c && d) || (a && b &&  !c &&  !d) || ( !a && b && c &&  !d) || ( !a &&  !b &&  !c) || ( !b &&  !c && d)",
      ),
      (
        "BooleanMaxterms[{9,12,6,1,0,15},{a,b,c,d}]",
        "( !a ||  !b ||  !c) && ( !a || b || c ||  !d) && (a || b ||  !c ||  !d) && (a || b || c || d) && ( !b ||  !c || d)",
      ),
      (
        "BooleanMinimize[BooleanFunction[37443,4]@@{a,b,c,d}]",
        "(a && b && c && d) || (a && b &&  !c &&  !d) || ( !a && b && c &&  !d) || ( !a &&  !b &&  !c) || ( !b &&  !c && d)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[37443,4]@@{a,b,c,d},"DNF"]"#,
        "(a && b && c && d) || (a && b &&  !c &&  !d) || ( !a && b && c &&  !d) || ( !a &&  !b &&  !c) || ( !b &&  !c && d)",
      ),
      (
        "BooleanMinterms[{9,8,3,10},{a,b,c,d}]",
        "(a &&  !b &&  !c) || (a &&  !b &&  !d) || ( !a &&  !b && c && d)",
      ),
      (
        "BooleanMaxterms[{9,8,3,10},{a,b,c,d}]",
        "( !a ||  !b || c || d) && (a ||  !b ||  !c) && (a ||  !b ||  !d)",
      ),
      (
        "BooleanMinimize[BooleanFunction[1800,4]@@{a,b,c,d}]",
        "(a &&  !b &&  !c) || (a &&  !b &&  !d) || ( !a &&  !b && c && d)",
      ),
      (
        r#"BooleanConvert[BooleanFunction[1800,4]@@{a,b,c,d},"DNF"]"#,
        "(a &&  !b &&  !c) || (a &&  !b &&  !d) || ( !a &&  !b && c && d)",
      ),
      ("Sum[n,{n,I,I+3}]", "6 + 4*I"),
      ("Product[n,{n,I,I+3}]", "-10"),
      ("Table[n,{n,I,I+3}]", "{I, 1 + I, 2 + I, 3 + I}"),
      ("Sum[n,{n,0,3I,I}]", "6*I"),
      ("Table[n,{n,0,3I,I}]", "{0, I, 2*I, 3*I}"),
      ("Sum[n,{n,0,Pi}]", "6"),
      ("Sum[n,{n,a,a+3}]", "6 + 4*a"),
      ("Sum[2^n,{n,-Infinity,3}]", "16"),
      ("Quotient[7,2,I]", "4"),
      ("Quotient[a,2,1]", "Quotient[a, 2, 1]"),
      ("Quotient[7+I,2]", "4"),
      ("Quotient[7+I,2+I]", "3 - I"),
      ("Quotient[7+I,2+I,1]", "3 - I"),
      ("Quotient[1.5+I,2+I,1]", "0"),
      ("Quotient[Pi,2,1]", "1"),
      ("Quotient[Pi,I]", "-4*I"),
      ("Quotient[Pi,I,1]", "-3*I"),
      ("Mod[7,2I,1]", "1"),
      ("Mod[7+I,2,1]", "1 + I"),
      ("Mod[1/2+I,2/3]", "-1/6 - I/3"),
      ("Mod[Pi,I]", "-4 + Pi"),
      (
        "PDF[ExponentialDistribution[1],Infinity]",
        "PDF[ExponentialDistribution[1], Infinity]",
      ),
      (
        "PDF[ExponentialDistribution[1],-Infinity]",
        "PDF[ExponentialDistribution[1], -Infinity]",
      ),
      (
        "PDF[UniformDistribution[],Infinity]",
        "PDF[UniformDistribution[{0, 1}], Infinity]",
      ),
      (
        "PDF[BinomialDistribution[3,1/2],Infinity]",
        "PDF[BinomialDistribution[3, 1/2], Infinity]",
      ),
      ("CDF[ExponentialDistribution[1],Infinity]", "1"),
      ("CDF[PoissonDistribution[2],Infinity]", "1"),
      ("CDF[NormalDistribution[],-Infinity]", "0"),
      (
        "CDF[NormalDistribution[],ComplexInfinity]",
        "CDF[NormalDistribution[0, 1], ComplexInfinity]",
      ),
      (
        "PDF[NormalDistribution[],ComplexInfinity]",
        "PDF[NormalDistribution[0, 1], ComplexInfinity]",
      ),
      ("PDF[NormalDistribution[],Indeterminate]", "Indeterminate"),
      ("SurvivalFunction[NormalDistribution[],Infinity]", "0"),
      (
        "HazardFunction[NormalDistribution[],Infinity]",
        "HazardFunction[NormalDistribution[0, 1], Infinity]",
      ),
      (
        "PDF[NormalDistribution[],{1,Infinity}]",
        "{1/Sqrt[2*E*Pi], PDF[NormalDistribution[0, 1], Infinity]}",
      ),
      (
        r#"PDF[NormalDistribution[],"a"]"#,
        "PDF[NormalDistribution[0, 1], a]",
      ),
      ("PDF[NormalDistribution[],1+I]", "0"),
      ("CDF[NormalDistribution[],1+I]", "Erfc[(-1 - I)/Sqrt[2]]/2"),
      (
        r#"CDF[NormalDistribution[],"a"]"#,
        "CDF[NormalDistribution[0, 1], a]",
      ),
      (
        "Quantile[NormalDistribution[],Infinity]",
        "Quantile[NormalDistribution[0, 1], Infinity]",
      ),
      ("Integrate[Cosh[x]^2,x]", "x/2 + Sinh[2*x]/4"),
      (
        "Integrate[Cosh[x]^4,x]",
        "(3*x)/8 + Sinh[2*x]/4 + Sinh[4*x]/32",
      ),
      (
        "Integrate[Cosh[x]^7,x]",
        "Sinh[x] + Sinh[x]^3 + (3*Sinh[x]^5)/5 + Sinh[x]^7/7",
      ),
      (
        "Integrate[Cosh[a x+b]^3,x]",
        "Sinh[b + a*x]/a + Sinh[b + a*x]^3/(3*a)",
      ),
      (
        "Integrate[Sinh[a x+b]^3,x]",
        "(-3*Cosh[b + a*x])/(4*a) + Cosh[3*(b + a*x)]/(12*a)",
      ),
      (
        "Integrate[Sin[a x+b]^3,x]",
        "(-3*Cos[b + a*x])/(4*a) + Cos[3*(b + a*x)]/(12*a)",
      ),
      (
        "Integrate[Cos[a x+b]^3,x]",
        "Sin[b + a*x]/a - Sin[b + a*x]^3/(3*a)",
      ),
      (
        "Integrate[Cos[x]^5,x]",
        "Sin[x] - (2*Sin[x]^3)/3 + Sin[x]^5/5",
      ),
      (
        "Integrate[Cos[x]^7,x]",
        "Sin[x] - Sin[x]^3 + (3*Sin[x]^5)/5 - Sin[x]^7/7",
      ),
      (
        "Integrate[Sinh[x]^5,x]",
        "(5*Cosh[x])/8 - (5*Cosh[3*x])/48 + Cosh[5*x]/80",
      ),
      ("Integrate[Cosh[x]^3 Sinh[x],x]", "Cosh[x]^4/4"),
      (
        "Integrate[Cosh[x]^3 Sinh[x]^2,x]",
        "-1/8*Sinh[x] + Sinh[3*x]/48 + Sinh[5*x]/80",
      ),
      ("GegenbauerC[1/3,1,x]", "ChebyshevU[1/3, x]"),
      (
        "GegenbauerC[3/2,1,x]",
        "Sin[(5*ArcCos[x])/2]/(Sqrt[1 - x]*Sqrt[1 + x])",
      ),
      (
        "GegenbauerC[-1/2,1,x]",
        "Sin[ArcCos[x]/2]/(Sqrt[1 - x]*Sqrt[1 + x])",
      ),
      ("GegenbauerC[n,1,x]", "ChebyshevU[n, x]"),
      ("GegenbauerC[1/2,1/2,x]", "LegendreP[1/2, x]"),
      ("GegenbauerC[a,x]", "(2*ChebyshevT[a, x])/a"),
      ("GegenbauerC[1/2,x]", "4*Cos[ArcCos[x]/2]"),
      ("Integrate[Cosh[x]^3,{x,0,1}]", "Sinh[1] + Sinh[1]^3/3"),
      ("Sin[2]^1.5", "0.867079549216214"),
      ("f[2]^2.", "f[2]^2."),
      ("Pi^1.5", "5.568327996831708"),
      ("E^1.5", "4.4816890703380645"),
      ("(1+Sqrt[2])^2.", "5.82842712474619"),
      ("Gamma[1/3]^2.", "7.176711672742095"),
      ("Gamma[1/3] 2.", "5.357877069415496"),
      ("Sin[2]+2.", "2.909297426825682"),
      (
        "Sin[2]^(1.+I)",
        "0.9051901419462727 - 0.08632854310766878*I",
      ),
      ("Sqrt[2]^3.", "2.8284271247461907"),
      ("(2Sqrt[2])^2.", "8.000000000000002"),
      ("2^2.", "4."),
      ("Pi^-1.", "0.3183098861837907"),
      ("Sin[2]^x", "Sin[2]^x"),
      ("Sqrt[Sin[2]]^2.", "0.9092974268256817"),
      ("Log[3]^-0.5", "0.9540645820000013"),
      ("Reduce[Sign[x]>=0,x,Reals]", "x >= 0"),
      ("Reduce[Arg[x]==Pi,x,Reals]", "x < 0"),
      ("Reduce[Arg[x]>0,x,Reals]", "x < 0"),
      ("Reduce[Arg[x]<0,x,Reals]", "False"),
      ("Reduce[Sign[x]!=0,x,Reals]", "x < 0 || x > 0"),
      ("Reduce[Sign[x]==2,x,Reals]", "False"),
      ("Reduce[Sign[x]==-1,x,Reals]", "x < 0"),
      ("Reduce[Sign[x]==0,x,Reals]", "x == 0"),
      ("Reduce[Arg[x]==1,x,Reals]", "False"),
      (
        "Reduce[Arg[x]>0&&x>-3,x,Reals]",
        "Inequality[-3, Less, x, Less, 0]",
      ),
      ("Reduce[Sign[x]<1,x,Reals]", "x <= 0"),
      (
        "Reduce[Sign[x]==1&&x<5,x,Reals]",
        "Inequality[0, Less, x, Less, 5]",
      ),
      ("KendallTau[{1,2,3}]", "1"),
      ("SpearmanRho[{1,2,3}]", "1"),
      ("BlomqvistBeta[{1,2,3}]", "1"),
      ("GoodmanKruskalGamma[{1.5,2.5}]", "1."),
      ("KendallTau[{1.5,2.5}]", "1."),
      ("Correlation[{1,2,3}]", "1"),
      ("Root[1/#-2&,1]", "1/2"),
      ("Root[a #-2&,1]", "2/a"),
      ("Root[#^3+a&,1]", "Root[a + #1^3 & , 1]"),
      ("CDF[BernoulliDistribution[1/3],Infinity]", "1"),
      ("CDF[GeometricDistribution[1/3],Infinity]", "1"),
      ("CDF[DiscreteUniformDistribution[{1,4}],Infinity]", "1"),
      ("CDF[PoissonDistribution[2],-Infinity]", "0"),
      ("CDF[GammaDistribution[2,3],Infinity]", "1"),
      ("CDF[WeibullDistribution[2,3],Infinity]", "1"),
      ("CDF[PoissonDistribution[t],Infinity]", "1"),
      ("CDF[NormalDistribution[m,s],Infinity]", "1"),
      ("SurvivalFunction[PoissonDistribution[2],Infinity]", "0"),
      (
        "PDF[NormalDistribution[m,s],Infinity]",
        "PDF[NormalDistribution[m, s], Infinity]",
      ),
      (
        "PDF[WeibullDistribution[2,3],DirectedInfinity[I]]",
        "PDF[WeibullDistribution[2, 3], DirectedInfinity[I]]",
      ),
      (
        r#"SurvivalFunction[NormalDistribution[],"a"]"#,
        "SurvivalFunction[NormalDistribution[0, 1], a]",
      ),
      (
        r#"HazardFunction[NormalDistribution[],"a"]"#,
        "HazardFunction[NormalDistribution[0, 1], a]",
      ),
      (
        "HazardFunction[ExponentialDistribution[2],Infinity]",
        "HazardFunction[ExponentialDistribution[2], Infinity]",
      ),
      (
        "InverseCDF[NormalDistribution[],Infinity]",
        "InverseCDF[NormalDistribution[0, 1], Infinity]",
      ),
      (
        "InverseCDF[NormalDistribution[],2]",
        "InverseCDF[NormalDistribution[0, 1], 2]",
      ),
      (
        "Quantile[NormalDistribution[],2]",
        "Quantile[NormalDistribution[0, 1], 2]",
      ),
      (
        "Quantile[ExponentialDistribution[1],Infinity]",
        "Quantile[ExponentialDistribution[1], Infinity]",
      ),
      (
        "Quantile[NormalDistribution[],-1]",
        "Quantile[NormalDistribution[0, 1], -1]",
      ),
      (
        "Quantile[NormalDistribution[],I]",
        "Quantile[NormalDistribution[0, 1], I]",
      ),
      (
        "Integrate[Sin[a x+b]^4,x]",
        "(12*(b + a*x) - 8*Sin[2*(b + a*x)] + Sin[4*(b + a*x)])/(32*a)",
      ),
      (
        "Integrate[Sin[a x+b]^2,x]",
        "-1/4*(-2*(b + a*x) + Sin[2*(b + a*x)])/a",
      ),
      (
        "Integrate[Sin[2x+b]^3,x]",
        "(-3*Cos[b + 2*x])/8 + Cos[3*(b + 2*x)]/24",
      ),
      (
        "Integrate[Sin[2x+1]^3,x]",
        "(-3*Cos[1 + 2*x])/8 + Cos[3*(1 + 2*x)]/24",
      ),
      ("Integrate[Cos[2x+1]^2,x]", "(2 + 4*x + Sin[2 + 4*x])/8"),
      (
        "Integrate[Cos[2x+1]^3,x]",
        "Sin[1 + 2*x]/2 - Sin[1 + 2*x]^3/6",
      ),
      (
        "Integrate[Cosh[2x+1]^4,x]",
        "(12 + 24*x + 8*Sinh[2 + 4*x] + Sinh[4 + 8*x])/64",
      ),
      ("Integrate[Cosh[2x+1]^2,x]", "(2 + 4*x + Sinh[2 + 4*x])/8"),
      (
        "Integrate[Sinh[2x+1]^3,x]",
        "(-3*Cosh[1 + 2*x])/8 + Cosh[3*(1 + 2*x)]/24",
      ),
      (
        "Integrate[Sin[x+1]^3,x]",
        "(-3*Cos[1 + x])/4 + Cos[3*(1 + x)]/12",
      ),
      (
        "Integrate[Sin[1-x]^3,x]",
        "(3*Cos[1 - x])/4 - Cos[3*(1 - x)]/12",
      ),
      (
        "Integrate[Cos[a x+b]^5,x]",
        "Sin[b + a*x]/a - (2*Sin[b + a*x]^3)/(3*a) + Sin[b + a*x]^5/(5*a)",
      ),
      (
        "Integrate[Cos[x+b]^4,x]",
        "(12*(b + x) + 8*Sin[2*(b + x)] + Sin[4*(b + x)])/32",
      ),
      (
        "Integrate[Cosh[2x+b]^3,x]",
        "Sinh[b + 2*x]/2 + Sinh[b + 2*x]^3/6",
      ),
      (
        "Integrate[Sinh[x+b]^5,x]",
        "(5*Cosh[b + x])/8 - (5*Cosh[3*(b + x)])/48 + Cosh[5*(b + x)]/80",
      ),
      (
        "Integrate[Sinh[x+b]^4,x]",
        "(12*(b + x) - 8*Sinh[2*(b + x)] + Sinh[4*(b + x)])/32",
      ),
      (
        "Integrate[Sinh[a x]^3,x]",
        "(-3*Cosh[a*x])/(4*a) + Cosh[3*a*x]/(12*a)",
      ),
      (
        "Integrate[Sinh[2x]^4,x]",
        "(3*x)/8 - Sinh[4*x]/8 + Sinh[8*x]/64",
      ),
      (
        "Integrate[Cosh[x/2]^4,x]",
        "(3*x)/8 + Sinh[x]/2 + Sinh[2*x]/16",
      ),
      (
        "Integrate[3 Sin[a x+b]^3,x]",
        "3*((-3*Cos[b + a*x])/(4*a) + Cos[3*(b + a*x)]/(12*a))",
      ),
      (
        "Integrate[c Cos[a x+b]^3,x]",
        "c*(Sin[b + a*x]/a - Sin[b + a*x]^3/(3*a))",
      ),
      (
        "Integrate[Sin[x+Pi/3]^3,x]",
        "-Sin[Pi/6 - x] + Sin[Pi/6 - x]^3/3",
      ),
      ("ValueQ[Blue]", "True"),
      ("ValueQ[Thick]", "True"),
      ("ValueQ[True]", "False"),
      ("ValueQ[Black]", "True"),
      ("ValueQ[Dashed]", "True"),
      ("ValueQ[Large]", "False"),
      ("BooleanConvert[!b&&!a]", " !b &&  !a"),
      ("BooleanConvert[d&&!b&&d]", " !b && d"),
      (r#"BooleanConvert[b&&a,"SOP"]"#, "b && a"),
      ("BooleanConvert[(b&&a)||(b&&!a)]", "b"),
      ("BooleanConvert[b||a]", "a || b"),
      ("BooleanConvert[!(a||b)]", " !a &&  !b"),
      ("BooleanConvert[f[x]&&a>1]", "f[x] && a > 1"),
      (
        "Quantile[NormalDistribution[],-Infinity]",
        "Quantile[NormalDistribution[0, 1], -Infinity]",
      ),
      (
        "Quantile[PoissonDistribution[2],Infinity]",
        "Quantile[PoissonDistribution[2], Infinity]",
      ),
      (
        "PDF[PoissonDistribution[2],{1,Infinity}]",
        "{2/E^2, PDF[PoissonDistribution[2], Infinity]}",
      ),
      (
        "CDF[NormalDistribution[],{1,Infinity}]",
        "{Erfc[-(1/Sqrt[2])]/2, 1}",
      ),
      ("PDF[ExponentialDistribution[1],1+I]", "0"),
      ("PDF[PoissonDistribution[2],1+I]", "0"),
      ("PDF[PoissonDistribution[2],I]", "0"),
      (
        "CDF[ExponentialDistribution[1],2 I]",
        "CDF[ExponentialDistribution[1], 2*I]",
      ),
      ("PDF[UniformDistribution[],I]", "0"),
      (
        "HazardFunction[NormalDistribution[],1+I]",
        "HazardFunction[NormalDistribution[0, 1], 1 + I]",
      ),
      (
        "Integrate[Sin[2x+b]^2,x]",
        "(b + 2*x)/4 - Sin[2*(b + 2*x)]/8",
      ),
      (
        "Integrate[Cos[2x+b]^2,x]",
        "(2*b + 4*x + Sin[2*(b + 2*x)])/8",
      ),
      (
        "Integrate[Cos[a x+b]^2,x]",
        "(2*(b + a*x) + Sin[2*(b + a*x)])/(4*a)",
      ),
      (
        "Integrate[Cosh[a x+b]^2,x]",
        "(2*(b + a*x) + Sinh[2*(b + a*x)])/(4*a)",
      ),
      (
        "Integrate[Sinh[a x+b]^2,x]",
        "(-2*(b + a*x) + Sinh[2*(b + a*x)])/(4*a)",
      ),
      ("Integrate[Sinh[2x+1]^2,x]", "(-2 - 4*x + Sinh[2 + 4*x])/8"),
      ("Integrate[Sin[2x+1]^2,x]", "(2 + 4*x - Sin[2 + 4*x])/8"),
      (
        "Integrate[Cos[2x+b]^4,x]",
        "(12*(b + 2*x) + 8*Sin[2*(b + 2*x)] + Sin[4*(b + 2*x)])/64",
      ),
      (
        "Integrate[Sin[2x+b]^4,x]",
        "(12*(b + 2*x) - 8*Sin[2*(b + 2*x)] + Sin[4*(b + 2*x)])/64",
      ),
      (
        "Integrate[Cos[a x+1]^4,x]",
        "(12 + 12*a*x + 8*Sin[2 + 2*a*x] + Sin[4 + 4*a*x])/(32*a)",
      ),
      (
        "Integrate[Cos[a x+1]^2,x]",
        "(2 + 2*a*x + Sin[2 + 2*a*x])/(4*a)",
      ),
      (
        "Integrate[Sin[x+1]^4,x]",
        "(12*(1 + x) - 8*Sin[2*(1 + x)] + Sin[4*(1 + x)])/32",
      ),
      (
        "Integrate[Sin[x+b]^8,x]",
        "(840*b + 840*x - 672*Sin[2*(b + x)] + 168*Sin[4*(b + x)] - 32*Sin[6*(b + x)] + 3*Sin[8*(b + x)])/3072",
      ),
      ("Integrate[Cos[b-x]^2,x]", "(-b + x)/2 - Sin[2*(b - x)]/4"),
      (
        "Integrate[Sin[b-x]^3,x]",
        "(3*Cos[b - x])/4 - Cos[3*(b - x)]/12",
      ),
      ("Integrate[Cos[b-x]^3,x]", "-Sin[b - x] + Sin[b - x]^3/3"),
      (
        "Integrate[Tan[a x+b]^2,x]",
        "-(ArcTan[Tan[b + a*x]]/a) + Tan[b + a*x]/a",
      ),
      (
        "Integrate[Tan[2x+1]^3,x]",
        "(2*Log[Cos[1 + 2*x]] + Sec[1 + 2*x]^2)/4",
      ),
      (
        "Integrate[Tan[a x+b]^3,x]",
        "(2*Log[Cos[b + a*x]] + Sec[b + a*x]^2)/(2*a)",
      ),
      ("Integrate[Sec[a x+b]^2,x]", "Tan[b + a*x]/a"),
      (
        "Integrate[Sec[2x+1]^3,x]",
        "ArcTanh[Sin[1 + 2*x]]/4 + (Sec[1 + 2*x]*Tan[1 + 2*x])/4",
      ),
      (
        "Integrate[Sinh[1-x]^3,x]",
        "(3*Cosh[1 - x])/4 - Cosh[3*(1 - x)]/12",
      ),
      (
        "CDF[LogisticDistribution[],1+I]",
        "CDF[LogisticDistribution[0, 1], 1 + I]",
      ),
      (
        "CDF[GumbelDistribution[],1+I]",
        "CDF[GumbelDistribution[0, 1], 1 + I]",
      ),
      (
        "CDF[ExtremeValueDistribution[],1+I]",
        "CDF[ExtremeValueDistribution[0, 1], 1 + I]",
      ),
      (
        "CDF[CauchyDistribution[],1+I]",
        "CDF[CauchyDistribution[0, 1], 1 + I]",
      ),
      (
        "CDF[StudentTDistribution[3],1+I]",
        "CDF[StudentTDistribution[3], 1 + I]",
      ),
      (
        "CDF[LaplaceDistribution[],1+I]",
        "CDF[LaplaceDistribution[0, 1], 1 + I]",
      ),
      (
        "CDF[GammaDistribution[2,1],1+I]",
        "CDF[GammaDistribution[2, 1], 1 + I]",
      ),
      (
        "CDF[UniformDistribution[],1+I]",
        "CDF[UniformDistribution[{0, 1}], 1 + I]",
      ),
      (
        "CDF[PoissonDistribution[2],1+I]",
        "CDF[PoissonDistribution[2], 1 + I]",
      ),
      (
        "SurvivalFunction[LogisticDistribution[],1+I]",
        "SurvivalFunction[LogisticDistribution[0, 1], 1 + I]",
      ),
      (
        "SurvivalFunction[ExponentialDistribution[1],1+I]",
        "SurvivalFunction[ExponentialDistribution[1], 1 + I]",
      ),
      ("PDF[LaplaceDistribution[],1+I]", "0"),
      ("PDF[CauchyDistribution[],I]", "0"),
      (
        "InverseCDF[NormalDistribution[],1+I]",
        "InverseCDF[NormalDistribution[0, 1], 1 + I]",
      ),
      (
        "Quantile[ExponentialDistribution[1],I]",
        "Quantile[ExponentialDistribution[1], I]",
      ),
      (
        "CDF[NormalDistribution[],{I,1}]",
        "{Erfc[-I/Sqrt[2]]/2, Erfc[-(1/Sqrt[2])]/2}",
      ),
      ("HararyGraph[a,3]", "HararyGraph[a, 3]"),
      (
        "Integrate[LogIntegral[x],x]",
        "-ExpIntegralEi[2*Log[x]] + x*LogIntegral[x]",
      ),
      (
        "Integrate[LogIntegral[2x],x]",
        "-1/2*ExpIntegralEi[2*Log[2*x]] + x*LogIntegral[2*x]",
      ),
      ("BetaRegularized[z,1,b]", "1 - (1 - z)^b"),
      ("BetaRegularized[z,a,1]", "-0^a + z^a"),
      ("Beta[z,1,b]", "(1 - (1 - z)^b)/b"),
      ("NullSpace[a]", "NullSpace[a]"),
      ("HypergeometricPFQ[{3},{},1]", "ComplexInfinity"),
      (
        "HypergeometricPFQ[{a},{},1]",
        "HypergeometricPFQ[{a}, {}, 1]",
      ),
      ("HypergeometricPFQ[{-3},{},1]", "0"),
      ("Subresultants[x^2,x+1,x]", "{1, 1}"),
      (
        "FunctionExpand[ExpIntegralE[1,z]]",
        "-ExpIntegralEi[-z] + (-Log[-z^(-1)] + Log[-z])/2 - Log[z]",
      ),
      (
        "D[Factor[x^6-1],x]",
        "(-1 + x)*(1 + x)*(1 + 2*x)*(1 - x + x^2) + (-1 + x)*(1 + x)*(-1 + 2*x)*(1 + x + x^2) + (-1 + x)*(1 - x + x^2)*(1 + x + x^2) + (1 + x)*(1 - x + x^2)*(1 + x + x^2)",
      ),
      ("Discriminant[3,x]", "1/9"),
      ("SymbolQ[a,b]", "SymbolQ[a, b]"),
      ("HermiteH[n,0]", "(2^n*Sqrt[Pi])/Gamma[(1 - n)/2]"),
      ("HermiteH[3.,n]", "-12.*n + 8.*n^3"),
      ("HermiteH[1/2,0]", "Sqrt[2*Pi]/Gamma[1/4]"),
      ("LegendreP[n,0]", "LegendreP[n, 0]"),
      ("LegendreP[n,1]", "1"),
      ("ChebyshevT[n,0]", "Cos[(n*Pi)/2]"),
      ("ChebyshevU[n,0]", "Cos[(n*Pi)/2]"),
      ("NumberForm[]", "NumberForm[]"),
      ("CForm[a,b]", "CForm[a, b]"),
      ("CForm[]", "CForm[]"),
      ("TeXForm[a,b]", "TeXForm[a, b]"),
      ("RomanNumeral[4999]", "MMMMCMXCIX"),
      ("FourierCoefficient[t^4,t,0]", "Pi^4/5"),
      ("FourierCoefficient[t^2,t,0]", "Pi^2/3"),
      ("FourierCoefficient[t,t,0]", "0"),
      ("FourierCoefficient[Cos[t],t,0]", "0"),
      (r#"StringCases["a"->"b"]["abc"]"#, "{b}"),
      ("Integrate[ExpIntegralE[2,x],x]", "-ExpIntegralE[3, x]"),
      ("Integrate[ExpIntegralE[1,x],x]", "-ExpIntegralE[2, x]"),
      (
        "FunctionExpand[FactorialPower[y,n,3]]",
        "(3^n*Gamma[1 + y/3])/Gamma[1 - n + y/3]",
      ),
      (
        "FunctionExpand[FactorialPower[y,n]]",
        "Gamma[1 + y]/Gamma[1 - n + y]",
      ),
      ("FactorialPower[y,3,2]", "FactorialPower[y, 3, 2]"),
      ("Integrate[Infinity,{x,0,1}]", "Infinity"),
      (r#"StringTake["abc",{}]"#, ""),
      ("D[Indeterminate,x]", "Indeterminate"),
      ("Dt[Indeterminate,x]", "Indeterminate"),
      ("Dt[Indeterminate]", "Indeterminate"),
      ("D[Infinity,x]", "0"),
      ("D[ComplexInfinity,x]", "0"),
      ("Dt[Infinity,x]", "0"),
      ("D[{x,Indeterminate},x]", "{1, Indeterminate}"),
      ("D[a Indeterminate,x]", "Indeterminate"),
      (
        "Integrate[LogIntegral[a x+b],x]",
        "-((-(b*ExpIntegralEi[Log[b + a*x]]) + ExpIntegralEi[2*Log[b + a*x]])/a) + x*LogIntegral[b + a*x]",
      ),
      (
        "Integrate[LogIntegral[x]^2,x]",
        "Integrate[LogIntegral[x]^2, x]",
      ),
      ("Integrate[ExpIntegralE[n,x],x]", "-ExpIntegralE[1 + n, x]"),
      (
        "Integrate[ExpIntegralE[2,3x],x]",
        "-1/3*ExpIntegralE[3, 3*x]",
      ),
      (
        "Integrate[ExpIntegralE[2,a x+b],x]",
        "-(ExpIntegralE[3, b + a*x]/a)",
      ),
      ("Integrate[ExpIntegralE[0,x],x]", "ExpIntegralEi[-x]"),
      ("Integrate[ExpIntegralE[1/2,x],x]", "-ExpIntegralE[3/2, x]"),
      ("Subresultants[x^2,x,Sin[x]]", "{1}"),
      (
        "D[(x+1)(x+2)(x+3),x]",
        "(1 + x)*(2 + x) + (1 + x)*(3 + x) + (2 + x)*(3 + x)",
      ),
      (
        "D[(x+1)(x+2)(x+3)(x+4),x]",
        "(1 + x)*(2 + x)*(3 + x) + (1 + x)*(2 + x)*(4 + x) + (1 + x)*(3 + x)*(4 + x) + (2 + x)*(3 + x)*(4 + x)",
      ),
      (
        "D[a(x+1)(x+2)(x+3),x]",
        "a*(1 + x)*(2 + x) + a*(1 + x)*(3 + x) + a*(2 + x)*(3 + x)",
      ),
      (
        "D[x (x+1)(x+2),x]",
        "x*(1 + x) + x*(2 + x) + (1 + x)*(2 + x)",
      ),
      ("D[Sin[x]Cos[x]Tan[x],x]", "2*Cos[x]*Sin[x]"),
      (
        "D[x^2 (x+1)^2 (x+2)^2,x]",
        "2*x^2*(1 + x)^2*(2 + x) + 2*x^2*(1 + x)*(2 + x)^2 + 2*x*(1 + x)^2*(2 + x)^2",
      ),
      (
        "D[f[x]g[x]h[x]k[x],x]",
        "g[x]*h[x]*k[x]*Derivative[1][f][x] + f[x]*h[x]*k[x]*Derivative[1][g][x] + f[x]*g[x]*k[x]*Derivative[1][h][x] + f[x]*g[x]*h[x]*Derivative[1][k][x]",
      ),
      ("SymbolQ[]", "SymbolQ[]"),
      ("SymbolQ[a,b,c]", "SymbolQ[a, b, c]"),
      ("HermiteH[n,0.]", "(2^n*Sqrt[Pi])/Gamma[(1 - n)/2]"),
      ("HermiteH[-1,0]", "Sqrt[Pi]/2"),
      ("HermiteH[1/3,0]", "(2^(1/3)*Sqrt[Pi])/Gamma[1/3]"),
      ("HermiteH[2.,n]", "-2. + 4.*n^2"),
      ("HermiteH[3.,x+1]", "-12.*(1. + x) + 8.*(1. + x)^3"),
      ("HermiteH[4.,x]", "12. - 48.*x^2 + 16.*x^4"),
      ("LegendreP[3.,x]", "0.5*(-3.*x + 5.*x^3)"),
      ("ChebyshevT[3.,x]", "-3.*x + 4.*x^3"),
      ("LegendreP[n,-1]", "LegendreP[n, -1]"),
      ("LegendreP[a+b,1]", "1"),
      ("LegendreP[1/2,1]", "1"),
      ("LegendreP[n,1.]", "1."),
      ("ChebyshevT[n,1]", "ChebyshevT[n, 1]"),
      ("ChebyshevU[n,1]", "1 + n"),
      ("LaguerreL[n,0]", "LaguerreL[n, 0]"),
      ("GegenbauerC[n,1,0]", "Cos[(n*Pi)/2]"),
      ("FourierCoefficient[t^3,t,0]", "0"),
      ("FourierCoefficient[Exp[t],t,0]", "(-E^(-Pi) + E^Pi)/(2*Pi)"),
      ("FourierCoefficient[Abs[t],t,0]", "Pi/2"),
      ("FourierCoefficient[Sin[t]^2,t,0]", "1/2"),
      ("FourierCosCoefficient[t^2,t,0]", "(2*Pi^2)/3"),
      ("VectorAngle[a,b]", "VectorAngle[a, b]"),
      (
        "FunctionExpand[FactorialPower[y,n,a]]",
        "(y^n*Gamma[1 + y/a])/((y/a)^n*Gamma[1 - n + y/a])",
      ),
      (
        "FunctionExpand[FactorialPower[y,n,-1]]",
        "(y^n*Gamma[1 - y])/((-y)^n*Gamma[1 - n - y])",
      ),
      ("Expand[x,Modulus->3]", "x"),
      ("Expand[(a+b)^2,Trig->True]", "a^2 + 2*a*b + b^2"),
      ("Integrate[Infinity,x]", "x*Infinity"),
      ("Integrate[-Infinity,{x,0,1}]", "-Infinity"),
      ("Integrate[ComplexInfinity,{x,0,1}]", "ComplexInfinity"),
      ("Integrate[Indeterminate,{x,0,1}]", "Indeterminate"),
      ("ToString[(1+2n)! b]", "b (1 + 2 n)!"),
      ("BooleanConvert[If[a,b,c]]", "(a && b) || ( !a && c)"),
      (
        r#"BooleanConvert[If[a,b,c],"CNF"]"#,
        "( !a || b) && (a || c)",
      ),
      (
        "BooleanConvert[Xor[a,b]||If[a,c,d]]",
        "(a &&  !b) || ( !a && b) || (b && c) || ( !b && d)",
      ),
      ("BooleanVariables[If[a,b,c]&&d]", "{a, b, c, d}"),
      ("SatisfiabilityCount[If[a,b,c]]", "4"),
      ("UnateQ[If[a,b,c]]", "False"),
      (
        "BooleanConvert[Xor[Nand[!d,c],!b]]",
        "(b &&  !c) || (b && d) || ( !b && c &&  !d)",
      ),
      (
        r#"BooleanConvert[Xor[Nand[!d,c],!b],"CNF"]"#,
        "( !b ||  !c || d) && (b || c) && (b ||  !d)",
      ),
      (
        "BooleanConvert[Xor[b,d,b||!c]]",
        "(b && d) || ( !b &&  !c &&  !d) || (c && d)",
      ),
      (
        r#"BooleanConvert[Implies[!b,d]&&Nand[!c,!a],"CNF"]"#,
        "(a || c) && (b || d)",
      ),
      (
        "BooleanConvert[Nand[Xor[d,!a],!d||c||!a]]",
        "(a &&  !c) || (a &&  !d) || ( !a && d)",
      ),
      ("FindIntegerNullVector[{2,4,6}]", "{1, 1, -1}"),
    ];
    for &(input, expected) in CASES {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      "ShiftRegisterSequence[2+x,Modulus->2]",
      "ShiftRegisterSequence[2 + x, Modulus -> 2]",
      &[
        "ShiftRegisterSequence::nupi: 2 + x is not a univariate polynomial function with integer coefficients of degree greater than 1.",
      ],
    );
    reports(
      "Product[r^n,{n,2I,11}]",
      "Product[r^n, {n, 2*I, 11}]",
      &[
        "Product::iterb: Iterator {n, 2 I, 11} does not have appropriate bounds.",
        "Product::iterb: Iterator {n, 2 I, 11} does not have appropriate bounds.",
      ],
    );
    reports(
      "Product[n,{n,1,2I}]",
      "Product[n, {n, 1, 2*I}]",
      &[
        "Product::iterb: Iterator {n, 1, 2 I} does not have appropriate bounds.",
        "Product::iterb: Iterator {n, 1, 2 I} does not have appropriate bounds.",
      ],
    );
    reports(
      "Sum[n,{n,2I,11}]",
      "Sum[n, {n, 2*I, 11}]",
      &[
        "Sum::iterb: Iterator {n, 2 I, 11} does not have appropriate bounds.",
        "Sum::iterb: Iterator {n, 2 I, 11} does not have appropriate bounds.",
      ],
    );
    reports(
      "Sum[n,{n,1,2I}]",
      "Sum[n, {n, 1, 2*I}]",
      &[
        "Sum::iterb: Iterator {n, 1, 2 I} does not have appropriate bounds.",
        "Sum::iterb: Iterator {n, 1, 2 I} does not have appropriate bounds.",
      ],
    );
    reports(
      "FindShortestCurve[Circle[],{1,0},{1,0,1}]",
      "FindShortestCurve[Circle[{0, 0}], {1, 0}, {1, 0, 1}]",
      &[
        "FindShortestCurve::realnl: {1, 0, 1} should be a real-valued point or list of points in dimension 2.",
      ],
    );
    reports(
      "Range[5][[;;2I]]",
      "{1, 2, 3, 4, 5}[[Span[1, 2*I]]]",
      &[
        "Part::span: 1 ;; 2 I is not a valid Span specification. A Span specification should be 1, 2 or 3 machine-sized integers separated by ;;. (Any of the integers can be omitted or replaced with All.)",
      ],
    );
    reports(
      "Range[5][[1.5;;3]]",
      "{1, 2, 3, 4, 5}[[Span[1.5, 3]]]",
      &[
        "Part::span: 1.5 ;; 3 is not a valid Span specification. A Span specification should be 1, 2 or 3 machine-sized integers separated by ;;. (Any of the integers can be omitted or replaced with All.)",
      ],
    );
    reports(
      "Range[5][[a;;3]]",
      "{1, 2, 3, 4, 5}[[Span[a, 3]]]",
      &[
        "Part::span: a ;; 3 is not a valid Span specification. A Span specification should be 1, 2 or 3 machine-sized integers separated by ;;. (Any of the integers can be omitted or replaced with All.)",
      ],
    );
    reports(
      "FindFit[{{t,3}},a x,{a},x]",
      "FindFit[{{t, 3}}, a*x, {a}, x]",
      &[
        "FindFit::fitm: Unable to solve for the fit parameters; the design matrix is nonrectangular, non-numerical or could not be inverted.",
      ],
    );
    reports(
      "ContinuedFractionK[k,{1,k,5}]",
      "ContinuedFractionK[k, {1, k, 5}]",
      &[
        "ContinuedFractionK::itraw: Raw object 1 cannot be used as an iterator.",
      ],
    );
    reports(
      "FindFit[{{1,2},{2,5},{3,10}},a x^2+b,{a,-2},x]",
      "FindFit[{{1, 2}, {2, 5}, {3, 10}}, b + a*x^2, {a, -2}, x]",
      &["FindFit::ivar: -2 is not a valid variable."],
    );
    reports(
      "Root[Sin[#]-#-1&,2]",
      "Root[Sin[#1] - #1 - 1 & , 2]",
      &["Root::npoly: -1 + Sin[#1] - #1 is not a polynomial in #1."],
    );
    reports(
      "Sum[f[n],{n,2I,11}]",
      "Sum[f[n], {n, 2*I, 11}]",
      &[
        "Sum::iterb: Iterator {n, 2 I, 11} does not have appropriate bounds.",
        "Sum::iterb: Iterator {n, 2 I, 11} does not have appropriate bounds.",
      ],
    );
    reports(
      "Sum[1,{n,1,2I}]",
      "Sum[1, {n, 1, 2*I}]",
      &[
        "Sum::iterb: Iterator {n, 1, 2 I} does not have appropriate bounds.",
        "Sum::iterb: Iterator {n, 1, 2 I} does not have appropriate bounds.",
      ],
    );
    reports(
      "Sum[n,{n,1.5,2I}]",
      "Sum[n, {n, 1.5, 2*I}]",
      &[
        "Sum::iterb: Iterator {n, 1.5, 2 I} does not have appropriate bounds.",
        "Sum::iterb: Iterator {n, 1.5, 2 I} does not have appropriate bounds.",
      ],
    );
    reports(
      "Sum[n,{n,1,10,I}]",
      "Sum[n, {n, 1, 10, I}]",
      &[
        "Sum::iterb: Iterator {n, 1, 10, I} does not have appropriate bounds.",
        "Sum::iterb: Iterator {n, 1, 10, I} does not have appropriate bounds.",
      ],
    );
    reports(
      "KendallTau[{1,1}]",
      "Indeterminate",
      &[
        "KendallTau::zrvr: The input data has zero variance. The statistic cannot be computed.",
      ],
    );
    reports(
      "KendallTau[{1}]",
      "KendallTau[{1}]",
      &[
        "KendallTau::rctneqln: The arguments to KendallTau are not a pair of vectors or matrices of equal length.",
      ],
    );
    reports(
      "KendallTau[{}]",
      "KendallTau[{}]",
      &[
        "KendallTau::rctneqln: The arguments to KendallTau are not a pair of vectors or matrices of equal length.",
      ],
    );
    reports(
      "KendallTau[{a,b}]",
      "KendallTau[{a, b}]",
      &[
        "KendallTau::rctneqln: The arguments to KendallTau are not a pair of vectors or matrices of equal length.",
      ],
    );
    reports(
      "GoodmanKruskalGamma[{1,1}]",
      "Indeterminate",
      &[
        "GoodmanKruskalGamma::zrvr: The input data has zero variance. The statistic cannot be computed.",
      ],
    );
    reports(
      "Root[Sin[#]&,1]",
      "Root[Sin[#1] & , 1]",
      &["Root::npoly: Sin[#1] is not a polynomial in #1."],
    );
    reports(
      "Root[Sqrt[#]-2&,1]",
      "Root[Sqrt[#1] - 2 & , 1]",
      &["Root::npoly: -2 + Sqrt[#1] is not a polynomial in #1."],
    );
    reports(
      "Root[{Sin[#]-#-1&,-1.9},1]",
      "Root[{Sin[#1] - #1 - 1 & , -1.9}, 1]",
      &[
        "Root::plst: {Sin[#1] - #1 - 1 & , -1.9} is not a pair of nonempty lists of equal length.",
      ],
    );
    reports(
      "Root[Abs[#]-1&,1]",
      "Root[Abs[#1] - 1 & , 1]",
      &["Root::npoly: -1 + Abs[#1] is not a polynomial in #1."],
    );
    reports(
      "FindFit[{{1,2},{2,3}},a x,{a,3},x]",
      "FindFit[{{1, 2}, {2, 3}}, a*x, {a, 3}, x]",
      &["FindFit::ivar: 3 is not a valid variable."],
    );
    reports(
      "FindFit[{1,2},a x^2,{a},{x,2}]",
      "FindFit[{1, 2}, a*x^2, {a}, {x, 2}]",
      &["General::ivar: 2 is not a valid variable."],
    );
    reports(
      "FindFit[{1,2},a x^2,{a},2]",
      "FindFit[{1, 2}, a*x^2, {a}, 2]",
      &["General::ivar: 2 is not a valid variable."],
    );
    reports(
      "LinearModelFit[{{t,3}},x,x]",
      "LinearModelFit[{{t, 3}}, x, x]",
      &[
        "LinearModelFit::desmat: Unable to construct a numeric design matrix. Nominal variables may need to be specified, or non-numeric entries for numeric variables may need to be replaced.",
      ],
    );
    reports(
      "FindMinimum[x^2,2]",
      "FindMinimum[x^2, 2]",
      &[
        "FindMinimum::fdssnv: Search specification 2 without variables should be a list with 1 to 4 elements.",
      ],
    );
    reports(
      "FindMinimum[x^2,{x,1},{3,1}]",
      "FindMinimum[x^2, {x, 1}, {3, 1}]",
      &["FindMinimum::ivar: 3 is not a valid variable."],
    );
    reports(
      "NMinimize[x^2,2]",
      "NMinimize[x^2, 2]",
      &["NMinimize::ivar: 2 is not a valid variable."],
    );
    reports(
      "NMinimize[x^2,{x,2}]",
      "NMinimize[x^2, {x, 2}]",
      &["NMinimize::ivar: 2 is not a valid variable."],
    );
    reports(
      "Minimize[x^2,Pi]",
      "Minimize[x^2, Pi]",
      &["Minimize::ivar: Pi is not a valid variable."],
    );
    reports(
      "NArgMin[x^2,2]",
      "NArgMin[x^2, 2]",
      &["NArgMin::ivar: 2 is not a valid variable."],
    );
    reports(
      "ArgMin[x^2,2]",
      "ArgMin[x^2, 2]",
      &["ArgMin::ivar: 2 is not a valid variable."],
    );
    reports(
      "ContinuedFractionK[k,{k,1,5,2}]",
      "ContinuedFractionK[k, {k, 1, 5, 2}]",
      &[
        "ContinuedFractionK::itform: Argument {k, 1, 5, 2} at position 2 does not have the correct form for an iterator.",
      ],
    );
    reports(
      r#"ContinuedFractionK[k,{"a",1,5}]"#,
      "ContinuedFractionK[k, {a, 1, 5}]",
      &[
        "ContinuedFractionK::itraw: Raw object a cannot be used as an iterator.",
      ],
    );
    reports(
      "ContinuedFractionK[1,k,{2,1,5}]",
      "ContinuedFractionK[1, k, {2, 1, 5}]",
      &[
        "ContinuedFractionK::itraw: Raw object 2 cannot be used as an iterator.",
      ],
    );
    reports(
      "ShiftRegisterSequence[x]",
      "ShiftRegisterSequence[x]",
      &[
        "ShiftRegisterSequence::nupi: x is not a univariate polynomial function with integer coefficients of degree greater than 1.",
      ],
    );
    reports(
      "ShiftRegisterSequence[1]",
      "ShiftRegisterSequence[1]",
      &[
        "ShiftRegisterSequence::rlpec: 1 is expected to be a polynomial; an integer n > 1; a pair {n, taps}; or a triple {n, taps, f}.",
      ],
    );
    reports(
      "ShiftRegisterSequence[a]",
      "ShiftRegisterSequence[a]",
      &[
        "ShiftRegisterSequence::nupi: a is not a univariate polynomial function with integer coefficients of degree greater than 1.",
      ],
    );
    reports(
      "ShiftRegisterSequence[Sin[x]]",
      "ShiftRegisterSequence[Sin[x]]",
      &[
        "ShiftRegisterSequence::nupi: Sin[x] is not a univariate polynomial function with integer coefficients of degree greater than 1.",
      ],
    );
    reports(
      "ShiftRegisterSequence[1+x+x^2,Modulus->4]",
      "ShiftRegisterSequence[1 + x + x^2, Modulus -> 4]",
      &[
        "ShiftRegisterSequence::modfp: The value of the option Modulus -> 4 should be a prime number.",
      ],
    );
    reports(
      "ShiftRegisterSequence[1+x+x^2,Modulus->1]",
      "ShiftRegisterSequence[1 + x + x^2, Modulus -> 1]",
      &[
        "ShiftRegisterSequence::modfp: The value of the option Modulus -> 1 should be a prime number.",
      ],
    );
    reports(
      "ShiftRegisterSequence[-3]",
      "ShiftRegisterSequence[-3]",
      &[
        "ShiftRegisterSequence::rlpec: -3 is expected to be a polynomial; an integer n > 1; a pair {n, taps}; or a triple {n, taps, f}.",
      ],
    );
    reports(
      "ShiftRegisterSequence[0]",
      "ShiftRegisterSequence[0]",
      &[
        "ShiftRegisterSequence::rlpec: 0 is expected to be a polynomial; an integer n > 1; a pair {n, taps}; or a triple {n, taps, f}.",
      ],
    );
    reports(
      "ShiftRegisterSequence[1.5]",
      "ShiftRegisterSequence[1.5]",
      &[
        "ShiftRegisterSequence::rlpec: 1.5 is expected to be a polynomial; an integer n > 1; a pair {n, taps}; or a triple {n, taps, f}.",
      ],
    );
    reports(
      "Maximize[{x,y},x]",
      "Maximize[{x, y}, x]",
      &[
        "Maximize::consf: Invalid constraint y encountered. Constraints should be equations, inequalities or variable domain specifications.",
      ],
    );
    reports(
      "Maximize[{x,x<3,y,z},x]",
      "Maximize[{x, x < 3, y, z}, x]",
      &[
        "Maximize::consf: Invalid constraint x < 3 && y && z encountered. Constraints should be equations, inequalities or variable domain specifications.",
      ],
    );
    reports(
      "Maximize[{x,x<3&&y},x]",
      "Maximize[{x, x < 3 && y}, x]",
      &[
        "Maximize::consf: Invalid constraint x < 3 && y encountered. Constraints should be equations, inequalities or variable domain specifications.",
      ],
    );
    reports(
      "NMaximize[{x,x<3,y},x]",
      "NMaximize[{x, x < 3, y}, x]",
      &[
        "NMaximize::bcons: The following constraints are not valid: {y, x < 3}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
    reports(
      "Minimize[{x^2,x<3,2},x]",
      "Minimize[{x^2, x < 3, 2}, x]",
      &[
        "Minimize::consf: Invalid constraint x < 3 && 2 encountered. Constraints should be equations, inequalities or variable domain specifications.",
      ],
    );
    reports(
      "Minimize[{x,x>3,2.5},x]",
      "Minimize[{x, x > 3, 2.5}, x]",
      &[
        "NMinimize::bcons: The following constraints are not valid: {2.5, x > 3}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
    reports(
      "Maximize[{x,x>3,2.5},x]",
      "Maximize[{x, x > 3, 2.5}, x]",
      &[
        "NMaximize::bcons: The following constraints are not valid: {2.5, x > 3}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
    reports(
      "NArgMax[{x,x<3,y},x]",
      "NArgMax[{x, x < 3, y}, x]",
      &[
        "NArgMax::bcons: The following constraints are not valid: {y, x < 3}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
    reports(
      "MaxValue[{x,x<3,y},x]",
      "MaxValue[{x, x < 3, y}, x]",
      &[
        "MaxValue::consf: Invalid constraint x < 3 && y encountered. Constraints should be equations, inequalities or variable domain specifications.",
      ],
    );
    reports(
      "Quantile[{1,2,3},Infinity]",
      "Quantile[{1, 2, 3}, Infinity]",
      &[
        "Quantile::nquan: The Quantile specification Infinity should be a number or a list of numbers between 0 and 1.",
      ],
    );
    reports(
      "FlattenAt[{1,{2,3}},a]",
      "FlattenAt[{1, {2, 3}}, a]",
      &[
        "FlattenAt::psl: Position specification a in {1, {2, 3}} is not a machine-sized integer or a list of machine-sized integers.",
      ],
    );
    reports(
      "FlattenAt[{1,{2,3}},{{1,2,3}}]",
      "FlattenAt[{1, {2, 3}}, {{1, 2, 3}}]",
      &["FlattenAt::partw: Part {1, 2, 3} of {1, {2, 3}} does not exist."],
    );
    reports(
      "RootApproximant[a]",
      "RootApproximant[a]",
      &[
        "RootApproximant::blnotn: The value of the argument a in position 1 is not a number.",
      ],
    );
    reports(
      r#"RootApproximant["a"]"#,
      "RootApproximant[a]",
      &[
        "RootApproximant::blnotn: The value of the argument a in position 1 is not a number.",
      ],
    );
    reports(
      "HararyGraph[2 I,3]",
      "HararyGraph[2*I, 3]",
      &[
        "HararyGraph::intpm: Positive machine-sized integer expected at position 1 in HararyGraph[2 I, 3].",
      ],
    );
    reports(
      "Function[EvenQ[x],x][3]",
      "Function[EvenQ[x], x][3]",
      &[
        "Function::flpar: Parameter specification EvenQ[x] in Function[EvenQ[x], x] should be a symbol or a list of symbols.",
        "Function::flpar: Parameter specification EvenQ[x] in Function[EvenQ[x], x] should be a symbol or a list of symbols.",
      ],
    );
    reports(
      "AlphabeticOrder[1,2]",
      "AlphabeticOrder[1, 2]",
      &["AlphabeticOrder::nstr: The argument 1 is not a string."],
    );
    reports(
      r#"AlphabeticOrder["a",2]"#,
      "AlphabeticOrder[a, 2]",
      &["AlphabeticOrder::nstr: The argument 2 is not a string."],
    );
    reports(
      "SatisfiableQ[a,b]",
      "SatisfiableQ[a, b]",
      &["SatisfiableQ::boolv: a is not Boolean valued at {True}."],
    );
    reports(
      "SatisfiableQ[a,{b}]",
      "SatisfiableQ[a, {b}]",
      &["SatisfiableQ::boolv: a is not Boolean valued at {True}."],
    );
    reports(
      "LexicographicSort[a]",
      "LexicographicSort[a]",
      &[
        "LexicographicSort::normal: Nonatomic expression expected at position 1 in LexicographicSort[a].",
      ],
    );
    reports(
      "LexicographicSort[3]",
      "LexicographicSort[3]",
      &[
        "LexicographicSort::normal: Nonatomic expression expected at position 1 in LexicographicSort[3].",
      ],
    );
    reports(
      "NullSpace[{1,2}]",
      "NullSpace[{1, 2}]",
      &[
        "NullSpace::matrix: Argument {1, 2} at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    reports(
      "Subresultants[x^2,x,2]",
      "Subresultants[x^2, x, 2]",
      &["Subresultants::ivar: 2 is not a valid variable."],
    );
    reports(
      "GraphUnion[1,2]",
      "GraphUnion[1, 2]",
      &[
        "GraphUnion::graph: A graph object is expected at position 1 in GraphUnion[1, 2].",
      ],
    );
    reports(
      "GraphIntersection[a,b]",
      "GraphIntersection[a, b]",
      &[
        "GraphIntersection::graph: A graph object is expected at position 1 in GraphIntersection[a, b].",
      ],
    );
    reports(
      "Discriminant[x^2+1,x,Modulus->4]",
      "Discriminant[1 + x^2, x, Modulus -> 4]",
      &[
        "Discriminant::modp: The value of the option Modulus -> 4 should be a prime number or zero.",
      ],
    );
    reports(
      "Exponent[Limit[a,x->0]]",
      "Exponent[a]",
      &[
        "Exponent::argtu: Exponent called with 1 argument; 2 or 3 arguments are expected.",
      ],
    );
    reports(
      "ChineseRemainder[{1,2},{3}]",
      "ChineseRemainder[{1, 2}, {3}]",
      &[
        "ChineseRemainder::pilist: The arguments to ChineseRemainder must be two lists of integers of identical length, with the second list containing only positive integers.",
      ],
    );
    reports(
      "ChineseRemainder[{1,2}]",
      "ChineseRemainder[{1, 2}]",
      &[
        "ChineseRemainder::argtu: ChineseRemainder called with 1 argument; 2 or 3 arguments are expected.",
      ],
    );
    reports(
      "VectorAngle[{1,2},{1,2,3}]",
      "VectorAngle[{1, 2}, {1, 2, 3}]",
      &[
        "VectorAngle::length: The vectors {1, 2} and {1, 2, 3} have different lengths.",
      ],
    );
    reports(
      "VectorAngle[1,2]",
      "VectorAngle[1, 2]",
      &["VectorAngle::vec: Input 1 is not a vector."],
    );
    reports(
      "Integrate[-Infinity,{x,-1,Infinity}]",
      "Integrate[-Infinity, {x, -1, Infinity}]",
      &[
        "Integrate::idiv: Integral of -Infinity does not converge on {-1, Infinity}.",
      ],
    );
    reports(
      r#"StringDrop["abc",a]"#,
      "StringDrop[abc, a]",
      &[
        "StringDrop::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in StringDrop[abc, a].",
      ],
    );
    reports(
      "Delete[{1,2},a]",
      "Delete[{1, 2}, a]",
      &[
        "Delete::pkspec: The expression a cannot be used as a part specification. Use Key[a] instead.",
      ],
    );
    reports(
      "Delete[{1,2},{a}]",
      "Delete[{1, 2}, {a}]",
      &[
        "Delete::psl: Position specification a in {1, 2} is not a machine-sized integer or a list of machine-sized integers.",
      ],
    );
    reports(
      "Function[1,x][3]",
      "Function[1, x][3]",
      &[
        "Function::flpar: Parameter specification 1 in Function[1, x] should be a symbol or a list of symbols.",
        "Function::flpar: Parameter specification 1 in Function[1, x] should be a symbol or a list of symbols.",
      ],
    );
    reports(
      "Function[{x,1},x][3]",
      "Function[{x, 1}, x][3]",
      &[
        "Function::flpar: Parameter specification {x, 1} in Function[{x, 1}, x] should be a symbol or a list of symbols.",
        "Function::flpar: Parameter specification {x, 1} in Function[{x, 1}, x] should be a symbol or a list of symbols.",
      ],
    );
    reports(
      "Subresultants[x^2,x,a+b]",
      "Subresultants[x^2, x, a + b]",
      &["Subresultants::ivar: a + b is not a valid variable."],
    );
    reports(
      "Discriminant[x^2+1,x,Modulus->6]",
      "Discriminant[1 + x^2, x, Modulus -> 6]",
      &[
        "Discriminant::modp: The value of the option Modulus -> 6 should be a prime number or zero.",
      ],
    );
    reports(
      "Discriminant[Sin[x],x]",
      "Discriminant[Sin[x], x]",
      &["Discriminant::poly2: Sin[x] is not a well-formed polynomial in x."],
    );
    reports(
      "Discriminant[x^2+1,x,Modulus->a]",
      "Discriminant[1 + x^2, x, Modulus -> a]",
      &["Discriminant::modint: Modulus a must be an integer."],
    );
    reports(
      "Resultant[x^2+1,x+1,x,Modulus->4]",
      "Resultant[1 + x^2, 1 + x, x, Modulus -> 4]",
      &[
        "Resultant::modp: The value of the option Modulus -> 4 should be a prime number or zero.",
      ],
    );
    reports(
      "StringQ[a,b]",
      "StringQ[a, b]",
      &[
        "StringQ::argx: StringQ called with 2 arguments; 1 argument is expected.",
      ],
    );
    reports(
      "VectorAngle[{1,2},1]",
      "VectorAngle[{1, 2}, 1]",
      &["VectorAngle::vec: Input 1 is not a vector."],
    );
    reports(
      "VectorAngle[{},{}]",
      "VectorAngle[{}, {}]",
      &["VectorAngle::vec: Input {} is not a vector."],
    );
    reports(
      "VectorAngle[{{1}},{1}]",
      "VectorAngle[{{1}}, {1}]",
      &["VectorAngle::vec: Input {{1}} is not a vector."],
    );
    reports(
      "VectorAngle[{1,2,3},{1,2}]",
      "VectorAngle[{1, 2, 3}, {1, 2}]",
      &[
        "VectorAngle::length: The vectors {1, 2, 3} and {1, 2} have different lengths.",
      ],
    );
    reports(
      "Collect[x+x a,x,Foo->1]",
      "Collect[x + a*x, x, Foo -> 1]",
      &["Collect::optx: Unknown option Foo in Collect[x + a x, x, Foo -> 1]."],
    );
    reports(
      "Simplify[x,Foo->1]",
      "Simplify[x, Foo -> 1]",
      &["Simplify::optx: Unknown option Foo in Simplify[x, Foo -> 1]."],
    );
    reports(
      "TrigExpand[Sin[2x],Foo->1]",
      "TrigExpand[Sin[2*x], Foo -> 1]",
      &[
        "TrigExpand::optx: Unknown option Foo in TrigExpand[Sin[2 x], Foo -> 1].",
      ],
    );
    reports(
      "Integrate[Infinity,{x,0,Infinity}]",
      "Integrate[Infinity, {x, 0, Infinity}]",
      &[
        "Integrate::idiv: Integral of Infinity does not converge on {0, Infinity}.",
      ],
    );
    reports(
      "Integrate[Infinity,{x,1,1}]",
      "Indeterminate",
      &["Infinity::indet: Indeterminate expression 0 Infinity encountered."],
    );
    reports(
      "Delete[{1,2},{{a}}]",
      "Delete[{1, 2}, {{a}}]",
      &[
        "Delete::psl: Position specification a in {1, 2} is not a machine-sized integer or a list of machine-sized integers.",
      ],
    );
    reports(
      "Delete[{1,2},{1,a}]",
      "Delete[{1, 2}, {1, a}]",
      &[
        "Delete::psl: Position specification a in {1, 2} is not a machine-sized integer or a list of machine-sized integers.",
      ],
    );
    reports(
      "Delete[{1,2},{1.}]",
      "Delete[{1, 2}, {1.}]",
      &[
        "Delete::psl: Position specification 1. in {1, 2} is not a machine-sized integer or a list of machine-sized integers.",
      ],
    );
    reports(
      "Delete[{1,2},{{1},{a}}]",
      "Delete[{1, 2}, {{1}, {a}}]",
      &[
        "Delete::psl: Position specification a in {1, 2} is not a machine-sized integer or a list of machine-sized integers.",
      ],
    );
    reports(
      "Delete[f[1,2],{a}]",
      "Delete[f[1, 2], {a}]",
      &[
        "Delete::psl: Position specification a in f[1, 2] is not a machine-sized integer or a list of machine-sized integers.",
      ],
    );
    reports(
      "HararyGraph[(1+2n)!,3]",
      "HararyGraph[(1 + 2*n)!, 3]",
      &[
        "HararyGraph::intpm: Positive machine-sized integer expected at position 1 in HararyGraph[(1 + 2 n)!, 3].",
      ],
    );
  }

  // Mutations of seed 8.
  #[test]
  fn seed_8_mutations() {
    for (input, expected) in [
      (
        "Integrate[x^2 LogIntegral[x],x]",
        "-1/3*ExpIntegralEi[4*Log[x]] + (x^3*LogIntegral[x])/3",
      ),
      (
        "Integrate[x^n LogIntegral[x],x]",
        "(-ExpIntegralEi[(2 + n)*Log[x]] + x^(1 + n)*LogIntegral[x])/(1 + n)",
      ),
      (
        "Integrate[x LogIntegral[2x],x]",
        "-1/8*ExpIntegralEi[3*Log[2*x]] + (x^2*LogIntegral[2*x])/2",
      ),
      (
        "Integrate[x LogIntegral[a x],x]",
        "-1/2*ExpIntegralEi[3*Log[a*x]]/a^2 + (x^2*LogIntegral[a*x])/2",
      ),
      (
        "Integrate[LogIntegral[x]/x,x]",
        "-x + Log[x]*LogIntegral[x]",
      ),
      (
        "Integrate[x^2 ExpIntegralE[2,x],x]",
        "-1/4*(x^3*ExpIntegralE[-2, x]) + (x^3*ExpIntegralE[2, x])/4",
      ),
      (
        "Integrate[x ExpIntegralE[n,x],x]",
        "(x^2*(-ExpIntegralE[-1, x] + ExpIntegralE[n, x]))/(1 + n)",
      ),
      (
        "Integrate[x^2 ExpIntegralE[1,a x],x]",
        "-1/3*(x^3*ExpIntegralE[-2, a*x]) + (x^3*ExpIntegralE[1, a*x])/3",
      ),
      (
        "Integrate[x^a ExpIntegralE[2,x],x]",
        "(x^(1 + a)*(ExpIntegralE[2, x] - ExpIntegralE[-a, x]))/(2 + a)",
      ),
      (
        "Integrate[3x LogIntegral[x],x]",
        "3*(-1/2*ExpIntegralEi[3*Log[x]] + (x^2*LogIntegral[x])/2)",
      ),
      (
        "Integrate[ExpIntegralE[2,x]/x,x]",
        "-ExpIntegralE[1, x] + ExpIntegralE[2, x]",
      ),
      ("Integrate[ExpIntegralE[2,x],{x,0,Infinity}]", "1/2"),
      (
        "Integrate[ExpIntegralE[2,x],{x,0,1}]",
        "1/2 - ExpIntegralE[3, 1]",
      ),
      ("Around[x,Scaled[0.1]]", "Around[x, 0.1*x]"),
      ("Around[5,Scaled[0.1]]", "Around[5., 0.5]"),
      ("Around[x,Scaled[y]]", "Around[x, x*y]"),
      ("Around[1,2,12]", "Around[1., 2., 12]"),
      ("FunctionContinuous[x^2+3*Infinity+1,x]", "False"),
      ("FunctionContinuous[Infinity,x]", "False"),
      (
        "FunctionContinuous[Indeterminate,x]",
        "FunctionContinuous[Indeterminate, x]",
      ),
      (
        "Product[x^n,{n,1,Infinity}]",
        "Product[x^n, {n, 1, Infinity}]",
      ),
      (
        "Product[(I x)^n,{n,1,Infinity}]",
        "Product[(I*x)^n, {n, 1, Infinity}]",
      ),
      ("Downsample[{{a,b},{c,d}},{1,2}]", "{{a}, {c}}"),
      ("ContinuedFraction[x]", "ContinuedFraction[x]"),
      ("ContinuedFraction[f[2]]", "ContinuedFraction[f[2]]"),
      ("ContinuedFraction[2,x]", "ContinuedFraction[2, x]"),
      (
        "Reduce[x^8<=4&&x>0,x]",
        "Inequality[0, Less, x, LessEqual, Root[-2 + #1^4 & , 2, 0]]",
      ),
      (
        "Reduce[x^4<=2,x]",
        "Inequality[Root[-2 + #1^4 & , 1, 0], LessEqual, x, LessEqual, Root[-2 + #1^4 & , 2, 0]]",
      ),
      (
        "Reduce[x^4<4,x]",
        "Inequality[-Sqrt[2], Less, x, Less, Sqrt[2]]",
      ),
      (
        "Reduce[x^6<=8&&x>0,x]",
        "Inequality[0, Less, x, LessEqual, Sqrt[2]]",
      ),
      ("Reduce[x^4==2&&x>0,x]", "x == 2^(1/4)"),
      (
        "Reduce[x^8<=4,x]",
        "Inequality[Root[-2 + #1^4 & , 1, 0], LessEqual, x, LessEqual, Root[-2 + #1^4 & , 2, 0]]",
      ),
      (
        "Reduce[x^3<=2&&x>0,x]",
        "Inequality[0, Less, x, LessEqual, Root[-2 + #1^3 & , 1, 0]]",
      ),
      (
        "Reduce[x^6<=4&&x>0,x]",
        "Inequality[0, Less, x, LessEqual, Root[-2 + #1^3 & , 1, 0]]",
      ),
      ("Reduce[x^4>=9&&x>0,x]", "x >= Sqrt[3]"),
      ("Root[x^2-3,2]", "Sqrt[3]"),
      ("Limit[OverDot[x],x->-1]", "Limit[OverDot[x], x -> -1]"),
      ("Limit[OverBar[x],x->-1]", "Limit[OverBar[x], x -> -1]"),
      (
        "Limit[Subscript[x,1],x->2]",
        "Limit[Subscript[x, 1], x -> 2]",
      ),
      ("Limit[SuperStar[x],x->2]", "Limit[SuperStar[x], x -> 2]"),
      ("Limit[f[x],x->2]", "Limit[f[x], x -> 2]"),
      ("Limit[CirclePlus[x,1],x->2]", "Limit[x ⊕ 1, x -> 2]"),
      (r#"Limit[x\[CirclePlus]1,x->2]"#, "Limit[x ⊕ 1, x -> 2]"),
      ("Limit[Hold[x],x->2]", "Limit[Hold[x], x -> 2]"),
      ("Deployed[x]", "Deployed[x]"),
      ("Sort[Deployed[x]]", "Deployed[x]"),
      ("FactorTermsList[2x+4,2]", "{2, 2 + x}"),
      ("FactorTerms[2x+4,2]", "2*(2 + x)"),
      ("Cos[182 Degree]", "-Cos[2*Degree]"),
      ("Sin[182 Degree]", "-Sin[2*Degree]"),
      ("Sin[91 Degree]", "Cos[Degree]"),
      ("Cos[100 Degree]", "-Sin[10*Degree]"),
      ("Tan[182 Degree]", "Tan[2*Degree]"),
      ("Cos[362 Degree]", "Cos[2*Degree]"),
      ("Sin[-2 Degree]", "-Sin[2*Degree]"),
      ("Cos[92 Degree]", "-Sin[2*Degree]"),
      ("Sin[100 Degree]", "Cos[10*Degree]"),
      ("Sec[182 Degree]", "-Sec[2*Degree]"),
      ("Sin[46 Degree]", "Cos[44*Degree]"),
      ("Cos[46 Degree]", "Sin[44*Degree]"),
      (r#""c"-"e""#, "c - e"),
      (r#""a"+"b"-"c""#, "a + b - c"),
      (r#""e"-c"#, "e - c"),
      (r#"2"b"-"a""#, "-a + 2*b"),
      (
        "Sqrt[Interval[Log[3^(2/5)]]]",
        "Interval[{Sqrt[(2*Log[3])/5], Sqrt[(2*Log[3])/5]}]",
      ),
      ("Interval[3]", "Interval[{3, 3}]"),
      ("Interval[Log[2]]", "Interval[{Log[2], Log[2]}]"),
      ("Interval[a]", "Interval[a]"),
      ("Sqrt[Interval[2]]", "Interval[{Sqrt[2], Sqrt[2]}]"),
      ("Interval[2]+1", "Interval[{3, 3}]"),
      ("Interval[2,{3,4}]", "Interval[{2, 2}, {3, 4}]"),
      (
        "BooleanTable[a&&b,{a},{b}]",
        "{{True, False}, {False, False}}",
      ),
      (
        "BooleanTable[a||b,{a,b},{c}]",
        "{{True, True}, {True, True}, {True, True}, {False, False}}",
      ),
      (
        "BooleanCountingFunction[{1,3},3][a,b,c,d]",
        "BooleanCountingFunction[{1, 3}, 3][a, b, c]",
      ),
      (
        "BooleanCountingFunction[{{2}},{a,b,c}]",
        "(a && b &&  !c) || (a &&  !b && c) || ( !a && b && c)",
      ),
      (
        "BooleanCountingFunction[{{0,2}},{a,b}]",
        "(a && b) || ( !a &&  !b)",
      ),
      (
        "MittagLefflerE[8,k]",
        "HypergeometricPFQ[{}, {1/8, 1/4, 3/8, 1/2, 5/8, 3/4, 7/8}, k/16777216]",
      ),
      (
        "MittagLefflerE[6,1]",
        "(E^(-1) + E + (2*Cos[Sqrt[3]/2])/Sqrt[E] + 2*Sqrt[E]*Cos[Sqrt[3]/2])/6",
      ),
      (
        "MittagLefflerE[3,x]",
        "E^x^(1/3)/3 + (2*Cos[(Sqrt[3]*x^(1/3))/2])/(3*E^(x^(1/3)/2))",
      ),
      ("MittagLefflerE[4,x]", "(Cos[x^(1/4)] + Cosh[x^(1/4)])/2"),
      (
        "MittagLefflerE[5,x]",
        "(E^x^(1/5) + 2*E^(((-1 - Sqrt[5])*x^(1/5))/4)*Cos[Sqrt[5/8 - Sqrt[5]/8]*x^(1/5)] + 2*E^(((-1 + Sqrt[5])*x^(1/5))/4)*Cos[Sqrt[5/8 + Sqrt[5]/8]*x^(1/5)])/5",
      ),
      ("MittagLefflerE[1/2,x]", "E^x^2*Erfc[-x]"),
      ("Subgraph[CycleGraph[7],{1,2}]", "Graph[<2>, <1>]"),
      ("Subgraph[CycleGraph[7],{1,9}]//EdgeList", "{}"),
      (
        "DiscreteConvolve[KroneckerDelta[n-2],a^n,n,m]",
        "a^(-2 + m)",
      ),
      ("DiscreteConvolve[KroneckerDelta[n-2],a^n,n,3]", "a"),
      ("KroneckerDelta[n-2]", "KroneckerDelta[2 - n]"),
      ("KroneckerDelta[2-n]", "KroneckerDelta[2 - n]"),
      ("KroneckerDelta[a-b]", "KroneckerDelta[a - b]"),
      ("KroneckerDelta[b-a]", "KroneckerDelta[a - b]"),
      ("KroneckerDelta[-n]", "KroneckerDelta[n]"),
      ("KroneckerDelta[1-n,m]", "KroneckerDelta[m, 1 - n]"),
      ("DiscreteDelta[2-n]", "DiscreteDelta[2 - n]"),
      ("DiscreteDelta[-n]", "DiscreteDelta[-n]"),
      (
        "JordanDecomposition[{{1,1},{0,8}}]",
        "{{{1, 1}, {7, 0}}, {{8, 0}, {0, 1}}}",
      ),
      (
        "JordanDecomposition[{{1,2},{0,8}}]",
        "{{{2, 1}, {7, 0}}, {{8, 0}, {0, 1}}}",
      ),
      (
        "JordanDecomposition[{{1,3},{2,2}}]",
        "{{{1, -3}, {1, 2}}, {{4, 0}, {0, -1}}}",
      ),
      (
        "JordanDecomposition[{{2,1},{1,2}}]",
        "{{{1, -1}, {1, 1}}, {{3, 0}, {0, 1}}}",
      ),
      (
        "JordanDecomposition[{{1,1},{0,3}}]",
        "{{{1, 1}, {2, 0}}, {{3, 0}, {0, 1}}}",
      ),
      ("Eigenvectors[{{1,1},{0,8}}]", "{{1, 7}, {1, 0}}"),
      ("Eigenvectors[{{1,3},{0,8}}]", "{{3, 7}, {1, 0}}"),
      ("PowerSymmetricPolynomial[0,{x,y,0}]", "3"),
      ("PowerSymmetricPolynomial[0,{x,y}]", "2"),
      ("PowerSymmetricPolynomial[0,{0}]", "1"),
      ("DiscreteShift[n,n^2+1]", "n"),
      (
        r#"CategoricalDistribution[{"A","B"},{x,2}]"#,
        "CategoricalDistribution[<|Probabilities -> {x/(2 + x), 2/(2 + x)}, Index -> <|A -> 1, B -> 2|>|>]",
      ),
      (
        r#"CategoricalDistribution[{"A"->1,"B"->2,"C"->3}]"#,
        "CategoricalDistribution[<|Probabilities -> SparseArray[Automatic, {3}, 0, {1, {{0, 3}, {{1}, {2}, {3}}}, {1/6, 1/3, 1/2}}], Index -> <|A -> 1, B -> 2, C -> 3|>|>]",
      ),
      ("ContinuedFractionK[7,{n,1,Infinity}]", "(-7 + Sqrt[53])/2"),
      ("ContinuedFractionK[1,{n,1,Infinity}]", "-1 + GoldenRatio"),
      (
        "ContinuedFractionK[a,{n,1,Infinity}]",
        "2/(a + Sqrt[4 + a^2])",
      ),
      ("ContinuedFractionK[1,2,{n,1,Infinity}]", "-1 + Sqrt[2]"),
      (
        "ContinuedFractionK[a,b,{n,1,Infinity}]",
        "(2*a)/(b + Sqrt[4*a + b^2])",
      ),
      (
        "ContinuedFractionK[2,3,{n,0,Infinity}]",
        "(-3 + Sqrt[17])/2",
      ),
      ("ContinuedFractionK[-1/4,1,{n,1,Infinity}]", "-1/2"),
      (
        "CardinalBSplineBasis[x,0.3]",
        "CardinalBSplineBasis[x, 0.3]",
      ),
      ("HypergeometricPFQRegularized[{1,2},{0},5]", "-5/32"),
      (
        "HypergeometricPFQRegularized[{1,2},{0},x]",
        "(2*x)/(1 - x)^3",
      ),
      ("HypergeometricPFQRegularized[{1},{0},x]", "E^x*x"),
      ("HypergeometricPFQRegularized[{1,2},{-1},1/2]", "24"),
      (
        "HypergeometricPFQRegularized[{a},{0},x]",
        "a*x*HypergeometricPFQ[{1 + a}, {2}, x]",
      ),
      ("Hypergeometric2F1Regularized[1,2,0,5]", "-5/32"),
      (
        "Hypergeometric2F1Regularized[1,2,-1,x]",
        "(6*x^2)/(1 - x)^4",
      ),
      ("Hypergeometric1F1Regularized[1,0,x]", "E^x*x"),
      ("Sum[(-1)^(n-10)/n,{n,1,1,Infinity}]", "-1"),
      ("Sum[n,{n,1,10,Infinity}]", "1"),
      ("Sum[n,{n,1,10,-Infinity}]", "1"),
      ("Table[n,{n,1,10,Infinity}]", "{1}"),
      ("Product[n+1,{n,1,10,Infinity}]", "2"),
      ("Range[1,10,Infinity]", "{1}"),
      (
        "Limit[{1,{x->3/4,y->-1}},x->Infinity]",
        "Limit[{1, {x -> 3/4, y -> -1}}, x -> Infinity]",
      ),
      ("Limit[x->3,x->2]", "Limit[x -> 3, x -> 2]"),
      ("Limit[{x,a->x},x->2]", "Limit[{x, a -> x}, x -> 2]"),
      ("Limit[x==3,x->2]", "False"),
      ("Limit[{x,x^2},x->2]", "{2, 4}"),
      ("Limit[x>3,x->2]", "False"),
      (
        "FunctionExpand[Gamma[-8,5]]",
        "-227/(56250000*E^5) - ExpIntegralEi[-5]/40320",
      ),
      (
        "FunctionExpand[Gamma[-1,z]]",
        "1/(E^z*z) + ExpIntegralEi[-z] + (Log[-z^(-1)] - Log[-z])/2 + Log[z]",
      ),
      (
        "FunctionExpand[Gamma[-2,z]]",
        "-((-1/2*z + z^2/2)/(E^z*z^3)) + (-ExpIntegralEi[-z] + (-Log[-z^(-1)] + Log[-z])/2 - Log[z])/2",
      ),
      (
        "FunctionExpand[Gamma[-3,z]]",
        "-((-1/3*z + z^2/6 - z^3/6)/(E^z*z^4)) + (ExpIntegralEi[-z] + (Log[-z^(-1)] - Log[-z])/2 + Log[z])/6",
      ),
      (
        "FunctionExpand[Gamma[-2,5]]",
        "-2/(25*E^5) - ExpIntegralEi[-5]/2",
      ),
      (
        "FunctionExpand[Gamma[-3,2]]",
        "1/(12*E^2) + ExpIntegralEi[-2]/6",
      ),
      ("FunctionExpand[Gamma[3,z]]", "(2*z + 2*z^2 + z^3)/(E^z*z)"),
      (
        "FunctionExpand[Gamma[0,z]]",
        "-ExpIntegralEi[-z] + (-Log[-z^(-1)] + Log[-z])/2 - Log[z]",
      ),
      (
        "FunctionExpand[Gamma[1/2,z]]",
        "Sqrt[Pi]*(1 - Erf[Sqrt[z]])",
      ),
      (
        "FunctionExpand[Gamma[-1/2,z]]",
        "2/(E^z*Sqrt[z]) - 2*Sqrt[Pi]*(1 - Erf[Sqrt[z]])",
      ),
      (
        "HazardFunction[LogGammaDistribution[a,b,m],x]",
        "Piecewise[{{((1 - m + x)^(-1 - b^(-1))*Log[1 - m + x]^(-1 + a))/(b^a*Gamma[a, Log[1 - m + x]/b]), x >= m}}, 0]",
      ),
      (
        "SurvivalFunction[LogGammaDistribution[a,b,m],x]",
        "Piecewise[{{GammaRegularized[a, Log[1 - m + x]/b], x >= m}}, 1]",
      ),
      (
        "CDF[LogGammaDistribution[a,b,m],x]",
        "Piecewise[{{GammaRegularized[a, 0, Log[1 - m + x]/b], x >= m}}, 0]",
      ),
      (
        "HazardFunction[LogGammaDistribution[1,2,3],x]",
        "Piecewise[{{1/(2*(-2 + x)), x >= 3}}, 0]",
      ),
      ("DifferenceQuotient[x^2,{x,2}]", "2 + 2*x"),
      ("DifferenceQuotient[x^2,x]", "DifferenceQuotient[x^2, x]"),
      ("DifferenceQuotient[x^2,{x,h}]", "h + 2*x"),
      ("Series[SquareWave[a],{x,0,2}]", "SquareWave[a]"),
      ("Series[f[a],{x,0,2}]", "f[a]"),
      ("Series[Sin[a],{x,0,2}]", "Sin[a]"),
      ("Series[a,{x,0,2}]", "a"),
      ("Series[Abs[a],{x,0,2}]", "Abs[a]"),
      ("Series[Floor[a],{x,0,2}]", "Floor[a]"),
      ("Eliminate[True,y]", "True"),
      (
        "TranslationTransform[{9,2}][Line[{{0,0},{1,1}}]]",
        "Line[{{{9, 2}, {10, 3}}}]",
      ),
      (
        "TranslationTransform[{9,2}][Point[{1,1}]]",
        "Point[{10, 3}]",
      ),
      (
        "TranslationTransform[{9,2}][Point[{{1,1},{2,3}}]]",
        "Point[{{10, 3}, {11, 5}}]",
      ),
      (
        "TranslationTransform[{9,2}][Disk[{0,0},1]]",
        "Disk[{9, 2}, 1]",
      ),
      (
        "TranslationTransform[{9,2}][Circle[{0,0},1]]",
        "Circle[{9, 2}, 1]",
      ),
      (
        "RotationTransform[Pi/2][Line[{{0,0},{1,1}}]]",
        "Line[{{{0, 0}, {-1, 1}}}]",
      ),
      (
        "Composition[TranslationTransform[{1,2}],RotationTransform[Pi/2]]",
        "TransformationFunction[{{0, -1, 1}, {1, 0, 2}, {0, 0, 1}}]",
      ),
      ("Solve[x^2==3,x,Modulus->7]", "{}"),
      (
        "LerchPhi[z,2,5]",
        "(-1 - z/4 - z^2/9 - z^3/16 + PolyLog[2, z]/z)/z^4",
      ),
      ("LerchPhi[z,2,1]", "PolyLog[2, z]/z"),
      ("LerchPhi[z,2,2]", "(-1 + PolyLog[2, z]/z)/z"),
      ("LerchPhi[z,1,3]", "(-1 - z/2 - Log[1 - z]/z)/z^2"),
      ("LerchPhi[z,3,2]", "(-1 + PolyLog[3, z]/z)/z"),
      ("LerchPhi[1/2,2,3]", "4*(-9/8 + 2*(Pi^2/12 - Log[2]^2/2))"),
      ("LerchPhi[z,s,2]", "LerchPhi[z, s, 2]"),
      ("LerchPhi[z,s,1]", "PolyLog[s, z]/z"),
      ("LerchPhi[-1,2,3]", "-3/4 + Pi^2/12"),
      ("LerchPhi[z,-1,2]", "(-1 + (1 - z)^(-2))/z"),
      ("LerchPhi[1,2,3]", "-5/4 + Pi^2/6"),
      ("TensorContract[{{a,b},{c,d}},{1,2}]", "a + d"),
      (
        "SeriesCoefficient[SeriesData[x,c,{1,2,3},7,17,3],1/7]",
        "SeriesCoefficient[SeriesData[x, c, {1, 2, 3}, 7, 17, 3], 1/7]",
      ),
      ("SeriesCoefficient[SeriesData[x,c,{1,2,3},7,17,3],8/3]", "2"),
      (
        "SeriesCoefficient[SeriesData[x,c,{1,2,3},7,17,3],100]",
        "Indeterminate",
      ),
      (
        "SeriesCoefficient[SeriesData[x,c,{1,2,3},7,17,3],6]",
        "Indeterminate",
      ),
      (
        "SeriesCoefficient[SeriesData[x,c,{1,2,3},7,17,3],n]",
        "SeriesCoefficient[SeriesData[x, c, {1, 2, 3}, 7, 17, 3], n]",
      ),
      (
        "CholeskyDecomposition[{{a,b},{b,d}}]",
        "{{Sqrt[a], b/Sqrt[a]}, {0, Sqrt[d - (b*Conjugate[b/Sqrt[a]])/Sqrt[a]]}}",
      ),
      (
        "BSplineFunction[{{1,1},{2,3},{3,-1},{4,1},{5,0}}][-1]",
        "BSplineFunction[1, {{0., 1.}}, {3}, {False}, {{{1., 1.}, {2., 3.}, {3., -1.}, {4., 1.}, {5., 0.}}, Automatic}, {{0., 0., 0., 0., 0.5, 1., 1., 1., 1.}}, {0}, MachinePrecision, Unevaluated][-1]",
      ),
      (
        "BSplineFunction[{{1,1},{2,3},{3,-1},{4,1},{5,0}}][2]",
        "BSplineFunction[1, {{0., 1.}}, {3}, {False}, {{{1., 1.}, {2., 3.}, {3., -1.}, {4., 1.}, {5., 0.}}, Automatic}, {{0., 0., 0., 0., 0.5, 1., 1., 1., 1.}}, {0}, MachinePrecision, Unevaluated][2]",
      ),
      (
        "BSplineFunction[{{1,1},{2,3},{3,-1},{4,1},{5,0}}][x]",
        "BSplineFunction[1, {{0., 1.}}, {3}, {False}, {{{1., 1.}, {2., 3.}, {3., -1.}, {4., 1.}, {5., 0.}}, Automatic}, {{0., 0., 0., 0., 0.5, 1., 1., 1., 1.}}, {0}, MachinePrecision, Unevaluated][x]",
      ),
      (
        "Integrate[(x+100)/(x^2+1),y]",
        "(100*y)/(1 + x^2) + (x*y)/(1 + x^2)",
      ),
      ("Integrate[(x+1)/x,y]", "y + y/x"),
      ("Integrate[(x+1)*x,y]", "x*y + x^2*y"),
      ("Integrate[(a+b)/c,x]", "(a*x)/c + (b*x)/c"),
      ("Integrate[a+b,x]", "a*x + b*x"),
      ("Integrate[Sin[a]+b,x]", "b*x + x*Sin[a]"),
      ("Accumulate[a+b]", "2*a + b"),
      ("Accumulate[f[a,b]]", "f[a, a + b]"),
      ("InverseLaplaceTransform[1/s,s,1]", "1"),
      ("InverseLaplaceTransform[1/s^2,s,3]", "3"),
      ("InverseLaplaceTransform[1/s,s,-1]", "1"),
      ("PrimitiveRoot[7,x]", "PrimitiveRoot[7, x]"),
      ("RomanNumeral[x]", "RomanNumeral[x]"),
      ("RomanNumeral[Pi]", "RomanNumeral[Pi]"),
      ("RomanNumeral[4999]", "MMMMCMXCIX"),
      ("RomanNumeral[0]", "N"),
      ("RomanNumeral[-5]", "V"),
      ("RomanNumeral[4000]", "MMMM"),
      ("KroneckerDelta[3-2n]", "KroneckerDelta[3 - 2*n]"),
      ("KroneckerDelta[2n-3]", "KroneckerDelta[3 - 2*n]"),
      ("KroneckerDelta[-2n]", "KroneckerDelta[2*n]"),
      ("KroneckerDelta[2n]", "KroneckerDelta[2*n]"),
      ("KroneckerDelta[n+1]", "KroneckerDelta[1 + n]"),
      ("KroneckerDelta[-n-1]", "KroneckerDelta[1 + n]"),
      ("KroneckerDelta[n^2-1]", "KroneckerDelta[1 - n^2]"),
      ("KroneckerDelta[n/2]", "KroneckerDelta[n/2]"),
      ("KroneckerDelta[n,-m]", "KroneckerDelta[-m, n]"),
      ("KroneckerDelta[x-y,2]", "KroneckerDelta[2, x - y]"),
      ("DiscreteDelta[n-2]", "DiscreteDelta[-2 + n]"),
      ("DiscreteDelta[n-2,1-m]", "DiscreteDelta[1 - m, -2 + n]"),
      (
        "MittagLefflerE[7,x]",
        "HypergeometricPFQ[{}, {1/7, 2/7, 3/7, 4/7, 5/7, 6/7}, x/823543]",
      ),
      (
        "MittagLefflerE[9,x]",
        "HypergeometricPFQ[{}, {1/9, 2/9, 1/3, 4/9, 5/9, 2/3, 7/9, 8/9}, x/387420489]",
      ),
      (
        "MittagLefflerE[6,x]",
        "(E^(-x^(1/6)) + E^x^(1/6) + (2*Cos[(Sqrt[3]*x^(1/6))/2])/E^(x^(1/6)/2) + 2*E^(x^(1/6)/2)*Cos[(Sqrt[3]*x^(1/6))/2])/6",
      ),
      (
        "MittagLefflerE[6,2]",
        "(E^(-2^(1/6)) + E^2^(1/6) + (2*Cos[Sqrt[3]/2^(5/6)])/E^2^(-5/6) + 2*E^2^(-5/6)*Cos[Sqrt[3]/2^(5/6)])/6",
      ),
      (
        "MittagLefflerE[3,1]",
        "E/3 + (2*Cos[Sqrt[3]/2])/(3*Sqrt[E])",
      ),
      ("MittagLefflerE[3,8]", "E^2/3 + (2*Cos[Sqrt[3]])/(3*E)"),
      ("MittagLefflerE[4,1]", "(Cos[1] + Cosh[1])/2"),
      ("MittagLefflerE[4,16]", "(Cos[2] + Cosh[2])/2"),
      (
        "MittagLefflerE[4,-1]",
        "(Cos[(-1)^(1/4)] + Cosh[(-1)^(1/4)])/2",
      ),
      (
        "MittagLefflerE[3,-1]",
        "E^(-1)^(1/3)/3 + (2*Cos[((-1)^(1/3)*Sqrt[3])/2])/(3*E^((-1)^(1/3)/2))",
      ),
      (
        "MittagLefflerE[10,x]",
        "HypergeometricPFQ[{}, {1/10, 1/5, 3/10, 2/5, 1/2, 3/5, 7/10, 4/5, 9/10}, x/10000000000]",
      ),
      (
        "MittagLefflerE[5,1]",
        "(E + 2*E^((-1 - Sqrt[5])/4)*Cos[Sqrt[5/8 - Sqrt[5]/8]] + 2*E^((-1 + Sqrt[5])/4)*Cos[Sqrt[5/8 + Sqrt[5]/8]])/5",
      ),
      ("MittagLefflerE[1/3,x]", "MittagLefflerE[1/3, x]"),
      ("MittagLefflerE[1/2,2]", "E^4*Erfc[-2]"),
      ("MittagLefflerE[1/2,2,x]", "MittagLefflerE[1/2, 2, x]"),
      ("MittagLefflerE[3.,2]", "1.33891096817156"),
      ("MittagLefflerE[8,2.]", "1.0000496031747943"),
      ("ContinuedFractionK[2,{n,1,Infinity}]", "-1 + Sqrt[2]"),
      ("ContinuedFractionK[2,{n,Infinity}]", "-1 + Sqrt[2]"),
      ("ContinuedFractionK[2,{n,5,Infinity}]", "-1 + Sqrt[2]"),
      (
        "ContinuedFractionK[a,b,{n,3,Infinity}]",
        "(2*a)/(b + Sqrt[4*a + b^2])",
      ),
      (
        "ContinuedFractionK[1/2,{n,1,Infinity}]",
        "(-1 + Sqrt[17])/4",
      ),
      (
        "ContinuedFractionK[I,{n,1,Infinity}]",
        "ContinuedFractionK[I, {n, 1, Infinity}]",
      ),
      (
        "ContinuedFractionK[2.,{n,1,Infinity}]",
        "ContinuedFractionK[2., {n, 1, Infinity}]",
      ),
      (
        "ContinuedFractionK[2.,3,{n,1,Infinity}]",
        "ContinuedFractionK[2., 3, {n, 1, Infinity}]",
      ),
      (
        "ContinuedFractionK[Sqrt[2],{n,1,Infinity}]",
        "(-1 + Sqrt[3])/Sqrt[2]",
      ),
      ("ContinuedFractionK[-2,3,{n,1,Infinity}]", "-1"),
      (
        "ContinuedFractionK[x,1,{n,1,Infinity}]",
        "(2*x)/(1 + Sqrt[1 + 4*x])",
      ),
      (
        "ContinuedFractionK[1,x,{n,1,Infinity}]",
        "2/(x + Sqrt[4 + x^2])",
      ),
      (
        "ContinuedFractionK[-x,1,{n,1,Infinity}]",
        "(-2*x)/(1 + Sqrt[1 - 4*x])",
      ),
      ("ContinuedFractionK[0,1,{n,1,Infinity}]", "0"),
      ("ContinuedFractionK[4,2,{n,1,Infinity}]", "-1 + Sqrt[5]"),
      (
        "ContinuedFractionK[a+1,b,{n,1,Infinity}]",
        "(2*(1 + a))/(b + Sqrt[4 + 4*a + b^2])",
      ),
      (
        "ContinuedFractionK[2a,{n,1,Infinity}]",
        "(a + Sqrt[1 + a^2])^(-1)",
      ),
      ("LerchPhi[z,1,2]", "(-1 - Log[1 - z]/z)/z"),
      ("LerchPhi[z,1,1]", "-(Log[1 - z]/z)"),
      ("LerchPhi[z,1,4]", "(-1 - z/2 - z^2/3 - Log[1 - z]/z)/z^3"),
      ("LerchPhi[z,2,3]", "(-1 - z/4 + PolyLog[2, z]/z)/z^2"),
      ("LerchPhi[z,s,3]", "LerchPhi[z, s, 3]"),
      ("LerchPhi[z,-1,1]", "(1 - z)^(-2)"),
      ("LerchPhi[z,-2,2]", "(-1 + (z + z^2)/((1 - z)^3*z))/z"),
      ("LerchPhi[z,-2,1]", "(z + z^2)/((1 - z)^3*z)"),
      ("LerchPhi[z,-1,a]", "a + ((1 + a)*z - a*z^2)/(1 - z)^2"),
      ("LerchPhi[z,-1,3]", "(-1 + (1 - z)^(-2) - 2*z)/z^2"),
      ("LerchPhi[1/2,1,3]", "4*(-5/4 + 2*Log[2])"),
      ("LerchPhi[1/2,1,2]", "2*(-1 + 2*Log[2])"),
      ("LerchPhi[1/3,2,3]", "9*(-13/12 + 3*PolyLog[2, 1/3])"),
      (
        "LerchPhi[1/2,3,2]",
        "2*(-1 + (-2*Pi^2*Log[2] + 4*Log[2]^3 + 21*Zeta[3])/12)",
      ),
      ("LerchPhi[-1,2,1]", "Pi^2/12"),
      ("LerchPhi[-1,2,2]", "1 - Pi^2/12"),
      ("LerchPhi[-1,1,3]", "-1/2 + Log[2]"),
      ("LerchPhi[-1,3,2]", "1 - (3*Zeta[3])/4"),
      ("LerchPhi[-1,2,4]", "31/36 - Pi^2/12"),
      ("LerchPhi[-1,2,1/2]", "4*Catalan"),
      ("LerchPhi[1,3,2]", "-1 + Zeta[3]"),
      ("LerchPhi[z,2,1/2]", "LerchPhi[z, 2, 1/2]"),
      ("LerchPhi[z,1,1/2]", "(2*ArcTanh[Sqrt[z]])/Sqrt[z]"),
      ("LerchPhi[z,2,0]", "PolyLog[2, z]"),
      ("LerchPhi[z,2,-1]", "1 + z*PolyLog[2, z]"),
      (
        "Hypergeometric1F1Regularized[a,0,x]",
        "a*x*HypergeometricPFQ[{1 + a}, {2}, x]",
      ),
      (
        "Hypergeometric1F1Regularized[a,-1,x]",
        "(a*(1 + a)*x^2*HypergeometricPFQ[{2 + a}, {3}, x])/2",
      ),
      (
        "Hypergeometric1F1Regularized[3,-2,x]",
        "10*E^x*x^3*(1 + x/2 + x^2/20)",
      ),
      ("Hypergeometric1F1Regularized[1,-1,x]", "E^x*x^2"),
      ("Hypergeometric1F1Regularized[-1,-2,x]", "0"),
      ("Hypergeometric1F1Regularized[-2,-1,x]", "x^2"),
      ("Hypergeometric1F1Regularized[-2,0,x]", "-2*(1 - x/2)*x"),
      ("Hypergeometric1F1Regularized[1,0,2]", "2*E^2"),
      ("Hypergeometric1F1Regularized[1,0,2.]", "14.7781121978613"),
      ("Hypergeometric2F1Regularized[1,1,0,x]", "x/(1 - x)^2"),
      (
        "Hypergeometric2F1Regularized[a,b,0,x]",
        "a*b*x*Hypergeometric2F1[1 + a, 1 + b, 2, x]",
      ),
      ("Hypergeometric2F1Regularized[-1,2,0,x]", "-2*x"),
      (
        "HypergeometricPFQRegularized[{},{0},x]",
        "x*Hypergeometric0F1[2, x]",
      ),
      (
        "HypergeometricPFQRegularized[{},{-1},x]",
        "x^2*Hypergeometric0F1Regularized[3, x]",
      ),
      (
        "HypergeometricPFQRegularized[{a,b},{-1},x]",
        "(a*(1 + a)*b*(1 + b)*x^2*HypergeometricPFQ[{2 + a, 2 + b}, {3}, x])/2",
      ),
      (
        "HypergeometricPFQRegularized[{a},{0,1},x]",
        "a*x*HypergeometricPFQ[{1 + a}, {2, 2}, x]",
      ),
      (
        "HypergeometricPFQRegularized[{a},{0,-1},x]",
        "(a*(1 + a)*x^2*HypergeometricPFQ[{2 + a}, {2, 3}, x])/2",
      ),
      (
        "HypergeometricPFQRegularized[{a},{0,c},x]",
        "a*x*HypergeometricPFQRegularized[{1 + a}, {1 + c, 2}, x]",
      ),
      ("HypergeometricPFQRegularized[{1,1},{0},1/2]", "2"),
      ("HypergeometricPFQRegularized[{1,2},{0},2.]", "-4."),
      ("HypergeometricPFQRegularized[{-1,2},{0},x]", "-2*x"),
      ("Integrate[a+b,{x,0,2}]", "2*(a + b)"),
      ("Integrate[a+b,{x,0,1}]", "a + b"),
      ("Integrate[a+b,{x,c,d}]", "(a + b)*(-c + d)"),
      ("Integrate[1+a,x]", "x + a*x"),
      ("Integrate[1+1/a,x]", "x + x/a"),
      ("Integrate[2(a+b),x]", "2*a*x + 2*b*x"),
      ("Integrate[3a+3b,x]", "3*a*x + 3*b*x"),
      ("Integrate[c(a+b),x]", "a*c*x + b*c*x"),
      ("Integrate[(a+b)^2,x]", "(a + b)^2*x"),
      ("Integrate[(a+b)(c+d),x]", "a*c*x + b*c*x + a*d*x + b*d*x"),
      ("Integrate[1/(a+b),x]", "x/(a + b)"),
      ("Integrate[Sqrt[2]+Sqrt[3],x]", "Sqrt[2]*x + Sqrt[3]*x"),
      ("Integrate[Pi+1,x]", "x + Pi*x"),
      ("Integrate[1+I,x]", "(1 + I)*x"),
      ("Integrate[(a+b)/(c+d),x]", "(a*x)/(c + d) + (b*x)/(c + d)"),
      ("Integrate[(1+a)/2,x]", "x/2 + (a*x)/2"),
      ("Integrate[a+b+x,x]", "a*x + b*x + x^2/2"),
      ("Integrate[(a+b)x,x]", "(a*x^2)/2 + (b*x^2)/2"),
      ("Integrate[(a+b)/x,x]", "(a + b)*Log[x]"),
      ("Integrate[(a+b)Sin[x],x]", "-(a*Cos[x]) - b*Cos[x]"),
      ("Integrate[Log[a]+Log[b],x]", "x*Log[a] + x*Log[b]"),
      ("Integrate[(1+x)/x^2,y]", "y/x^2 + y/x"),
      ("Integrate[a^2(b+c),x]", "a^2*b*x + a^2*c*x"),
      ("Integrate[a b+a c,x]", "a*b*x + a*c*x"),
      ("Integrate[Sqrt[a+b],x]", "Sqrt[a + b]*x"),
      ("Integrate[(a+b)Sqrt[c],x]", "a*Sqrt[c]*x + b*Sqrt[c]*x"),
      (
        "Integrate[(a-b)/(c-d)^2,x]",
        "(a*x)/(c - d)^2 - (b*x)/(c - d)^2",
      ),
      ("Integrate[-a-b,x]", "-(a*x) - b*x"),
      ("Integrate[-(a+b),x]", "-(a*x) - b*x"),
      ("Integrate[(a+b)/2,x]", "(a*x)/2 + (b*x)/2"),
      ("Integrate[f[a]+g[b],x]", "x*f[a] + x*g[b]"),
      ("Integrate[f[a](g[b]+1),x]", "x*f[a] + x*f[a]*g[b]"),
      ("Integrate[a+b,x,x]", "(a*x^2)/2 + (b*x^2)/2"),
      ("Integrate[a+b,x,y]", "a*x*y + b*x*y"),
      ("Integrate[x+y,x,y]", "(x^2*y)/2 + (x*y^2)/2"),
      ("Integrate[a+2,{x,1,3}]", "2*(2 + a)"),
      (
        "JordanDecomposition[{{1,2},{3,2}}]",
        "{{{2, -1}, {3, 1}}, {{4, 0}, {0, -1}}}",
      ),
      (
        "JordanDecomposition[{{0,1},{1,0}}]",
        "{{{-1, 1}, {1, 1}}, {{-1, 0}, {0, 1}}}",
      ),
      (
        "JordanDecomposition[{{1/2,1},{0,3}}]",
        "{{{2/5, 1}, {1, 0}}, {{3, 0}, {0, 1/2}}}",
      ),
      (
        "JordanDecomposition[{{1,0},{2,3}}]",
        "{{{0, -1}, {1, 1}}, {{3, 0}, {0, 1}}}",
      ),
      (
        "JordanDecomposition[{{5,4},{1,2}}]",
        "{{{4, -1}, {1, 1}}, {{6, 0}, {0, 1}}}",
      ),
      (
        "JordanDecomposition[{{1,2},{3,4}}]",
        "{{{(-3 + Sqrt[33])/6, (-3 - Sqrt[33])/6}, {1, 1}}, {{(5 + Sqrt[33])/2, 0}, {0, (5 - Sqrt[33])/2}}}",
      ),
      (
        "JordanDecomposition[{{2,1},{0,2}}]",
        "{{{1, 0}, {0, 1}}, {{2, 1}, {0, 2}}}",
      ),
      (
        "JordanDecomposition[{{0,1},{-1,0}}]",
        "{{{-I, I}, {1, 1}}, {{I, 0}, {0, -I}}}",
      ),
      (
        "JordanDecomposition[{{-1,2},{0,3}}]",
        "{{{1, 1}, {2, 0}}, {{3, 0}, {0, -1}}}",
      ),
      (
        "JordanDecomposition[{{3,1},{0,1}}]",
        "{{{1, -1}, {0, 2}}, {{3, 0}, {0, 1}}}",
      ),
      (
        "JordanDecomposition[{{3,0},{1,1}}]",
        "{{{2, 0}, {1, 1}}, {{3, 0}, {0, 1}}}",
      ),
      (
        "JordanDecomposition[{{1/2,1/3},{1/4,1}}]",
        "{{{(-3 + Sqrt[21])/3, (-3 - Sqrt[21])/3}, {1, 1}}, {{(9 + Sqrt[21])/12, 0}, {0, (9 - Sqrt[21])/12}}}",
      ),
      (
        "JordanDecomposition[{{1,2},{2,-2}}]",
        "{{{-1, 2}, {2, 1}}, {{-3, 0}, {0, 2}}}",
      ),
      (
        "JordanDecomposition[{{2,2},{1,3}}]",
        "{{{1, -2}, {1, 1}}, {{4, 0}, {0, 1}}}",
      ),
      ("Eigenvectors[{{1,2},{3,2}}]", "{{2, 3}, {-1, 1}}"),
      ("Eigenvectors[{{1/2,1},{0,3}}]", "{{2/5, 1}, {1, 0}}"),
      ("Eigenvectors[{{1,2},{2,-2}}]", "{{-1, 2}, {2, 1}}"),
      ("Eigenvectors[{{5,4},{1,2}}]", "{{4, 1}, {-1, 1}}"),
      (
        "Reduce[x^4>2,x]",
        "x < Root[-2 + #1^4 & , 1, 0] || x > Root[-2 + #1^4 & , 2, 0]",
      ),
      ("Reduce[x^4<16,x]", "Inequality[-2, Less, x, Less, 2]"),
      ("Reduce[x^3>2,x]", "x > Root[-2 + #1^3 & , 1, 0]"),
      ("Reduce[x^3<2,x]", "x < Root[-2 + #1^3 & , 1, 0]"),
      ("Reduce[x^5<=3,x]", "x <= Root[-3 + #1^5 & , 1, 0]"),
      (
        "Reduce[x^2<=2,x]",
        "Inequality[-Sqrt[2], LessEqual, x, LessEqual, Sqrt[2]]",
      ),
      (
        "Reduce[2x^4<=1,x]",
        "Inequality[Root[-1 + 2*#1^4 & , 1, 0], LessEqual, x, LessEqual, Root[-1 + 2*#1^4 & , 2, 0]]",
      ),
      (
        "Reduce[x^6<=4,x]",
        "Inequality[Root[2 + #1^3 & , 1, 0], LessEqual, x, LessEqual, Root[-2 + #1^3 & , 1, 0]]",
      ),
      (
        "Reduce[x^4<=9,x]",
        "Inequality[-Sqrt[3], LessEqual, x, LessEqual, Sqrt[3]]",
      ),
      ("Reduce[x^4==2,x,Reals]", "x == -2^(1/4) || x == 2^(1/4)"),
      ("Reduce[x^3==2,x,Reals]", "x == 2^(1/3)"),
      ("Reduce[x^3==2&&x>0,x,Reals]", "x == 2^(1/3)"),
      (
        "Reduce[x^4<=4,x]",
        "Inequality[-Sqrt[2], LessEqual, x, LessEqual, Sqrt[2]]",
      ),
      (
        "Reduce[x^4<=a,x]",
        "(a == 0 && x == 0) || (a > 0 && Inequality[-a^(1/4), LessEqual, x, LessEqual, a^(1/4)])",
      ),
      (
        "Reduce[x^4<=2,x,Reals]",
        "Inequality[Root[-2 + #1^4 & , 1, 0], LessEqual, x, LessEqual, Root[-2 + #1^4 & , 2, 0]]",
      ),
      (
        "Reduce[x^4<=2&&y>0,{x,y}]",
        "Inequality[Root[-2 + #1^4 & , 1, 0], LessEqual, x, LessEqual, Root[-2 + #1^4 & , 2, 0]] && y > 0",
      ),
      (
        "Reduce[x^8<=2,x]",
        "Inequality[Root[-2 + #1^8 & , 1, 0], LessEqual, x, LessEqual, Root[-2 + #1^8 & , 2, 0]]",
      ),
      (
        "Reduce[x^12<=8,x]",
        "Inequality[Root[-2 + #1^4 & , 1, 0], LessEqual, x, LessEqual, Root[-2 + #1^4 & , 2, 0]]",
      ),
      (
        "Reduce[x^8<=9,x]",
        "Inequality[Root[-3 + #1^4 & , 1, 0], LessEqual, x, LessEqual, Root[-3 + #1^4 & , 2, 0]]",
      ),
      (
        "Reduce[x^8<=16,x]",
        "Inequality[-Sqrt[2], LessEqual, x, LessEqual, Sqrt[2]]",
      ),
      (
        "Reduce[x^4+x^2<=2,x]",
        "Inequality[-1, LessEqual, x, LessEqual, 1]",
      ),
      ("Reduce[x^3>=8,x]", "x >= 2"),
      ("Reduce[8x^3<=2,x]", "x <= Root[-1 + 4*#1^3 & , 1, 0]"),
      (
        "Reduce[x^4-2<=0,x]",
        "Inequality[Root[-2 + #1^4 & , 1, 0], LessEqual, x, LessEqual, Root[-2 + #1^4 & , 2, 0]]",
      ),
      (
        "Reduce[(x^4-2)(x-1)<=0,x]",
        "x <= Root[-2 + #1^4 & , 1, 0] || Inequality[1, LessEqual, x, LessEqual, Root[-2 + #1^4 & , 2, 0]]",
      ),
      ("Limit[Tooltip[x],x->2]", "Limit[Tooltip[x], x -> 2]"),
      ("Limit[x&&y,x->3]", "Limit[x && y, x -> 3]"),
      (r#"Limit["a",x->3]"#, "a"),
      ("Limit[{x}.{x},x->3]", "9"),
      ("Limit[Max[x,3],x->3]", "3"),
      ("Limit[Boole[x>2],x->3]", "1"),
      ("Limit[HoldForm[x],x->3]", "Limit[HoldForm[x], x -> 3]"),
      (
        "Limit[Superscript[x,2],x->3]",
        "Limit[Superscript[x, 2], x -> 3]",
      ),
      ("Limit[Dot[x,y],x->3]", "Limit[x . y, x -> 3]"),
      ("Limit[Cross[x,y],x->3]", "Limit[Cross[x, y], x -> 3]"),
      ("Limit[If[x>1,x,2],x->3]", "3"),
      (
        "Limit[Interval[{x,2}],x->1]",
        "Limit[Interval[{x, 2}], x -> 1]",
      ),
      ("Limit[Around[x,2],x->1]", "Limit[Around[x, 2.], x -> 1]"),
      (r#"Limit[Quantity[x,"Meters"],x->1]"#, "Quantity[1, Meters]"),
      ("RootReduce[2^(1/4)]", "Root[-2 + #1^4 & , 2, 0]"),
      ("RootReduce[-2^(1/4)]", "Root[-2 + #1^4 & , 1, 0]"),
      ("RootReduce[2^(-2/3)]", "Root[-1 + 4*#1^3 & , 1, 0]"),
      ("RootReduce[-2^(1/3)]", "Root[2 + #1^3 & , 1, 0]"),
      (
        "RootReduce[Sqrt[1+Sqrt[2]]]",
        "Root[-1 - 2*#1^2 + #1^4 & , 2, 0]",
      ),
      (
        "Reduce[x^4-2x^2-1<=0,x]",
        "Inequality[Root[-1 - 2*#1^2 + #1^4 & , 1, 0], LessEqual, x, LessEqual, Root[-1 - 2*#1^2 + #1^4 & , 2, 0]]",
      ),
      (
        "Reduce[x^4-4x^2+1<=0,x]",
        "Inequality[Root[1 - 4*#1^2 + #1^4 & , 1, 0], LessEqual, x, LessEqual, Root[1 - 4*#1^2 + #1^4 & , 2, 0]] || Inequality[Root[1 - 4*#1^2 + #1^4 & , 3, 0], LessEqual, x, LessEqual, Root[1 - 4*#1^2 + #1^4 & , 4, 0]]",
      ),
      (
        "Reduce[(x-1)^3<=2,x]",
        "x <= Root[-3 + 3*#1 - 3*#1^2 + #1^3 & , 1, 0]",
      ),
      (
        "Reduce[(x-1)^2<=2,x]",
        "Inequality[1 - Sqrt[2], LessEqual, x, LessEqual, 1 + Sqrt[2]]",
      ),
      (
        "Reduce[x^4-3x^2+1<0,x]",
        "Inequality[(-1 - Sqrt[5])/2, Less, x, Less, (1 - Sqrt[5])/2] || Inequality[(-1 + Sqrt[5])/2, Less, x, Less, (1 + Sqrt[5])/2]",
      ),
      (
        "Reduce[x^3-3x+1<0,x]",
        "x < Root[1 - 3*#1 + #1^3 & , 1, 0] || Inequality[Root[1 - 3*#1 + #1^3 & , 2, 0], Less, x, Less, Root[1 - 3*#1 + #1^3 & , 3, 0]]",
      ),
      (
        "Reduce[x^4-10x^2+1<0,x]",
        "Inequality[Root[1 - 10*#1^2 + #1^4 & , 1, 0], Less, x, Less, Root[1 - 10*#1^2 + #1^4 & , 2, 0]] || Inequality[Root[1 - 10*#1^2 + #1^4 & , 3, 0], Less, x, Less, Root[1 - 10*#1^2 + #1^4 & , 4, 0]]",
      ),
      (
        "Reduce[(x^4-2)^2<=0,x]",
        "x == Root[-2 + #1^4 & , 1, 0] || x == Root[-2 + #1^4 & , 2, 0]",
      ),
      (
        "Reduce[x^4!=2,x,Reals]",
        "x < Root[-2 + #1^4 & , 1, 0] || Inequality[Root[-2 + #1^4 & , 1, 0], Less, x, Less, Root[-2 + #1^4 & , 2, 0]] || x > Root[-2 + #1^4 & , 2, 0]",
      ),
      (
        "Reduce[x^4<=2&&x!=0,x]",
        "Inequality[Root[-2 + #1^4 & , 1, 0], LessEqual, x, Less, 0] || Inequality[0, Less, x, LessEqual, Root[-2 + #1^4 & , 2, 0]]",
      ),
      (
        "Reduce[Sqrt[x]<=2^(1/3),x]",
        "Inequality[0, LessEqual, x, LessEqual, 2^(2/3)]",
      ),
      ("Reduce[x<2^(1/3),x]", "x < 2^(1/3)"),
      (
        "Reduce[x<2^(1/3)&&x>0,x]",
        "Inequality[0, Less, x, Less, 2^(1/3)]",
      ),
      (
        "Reduce[x<2^(1/4)&&x^4<=3,x]",
        "Inequality[Root[-3 + #1^4 & , 1, 0], LessEqual, x, Less, 2^(1/4)]",
      ),
      (
        "Reduce[x^3<=2&&y^3<=3,{x,y}]",
        "x <= Root[-2 + #1^3 & , 1, 0] && y <= Root[-3 + #1^3 & , 1, 0]",
      ),
      (
        "Reduce[x^2+y^2<=2^(1/3),{x,y}]",
        "(x == -2^(1/6) && y == 0) || (Inequality[-2^(1/6), Less, x, Less, 2^(1/6)] && Inequality[-Sqrt[2^(1/3) - x^2], LessEqual, y, LessEqual, Sqrt[2^(1/3) - x^2]]) || (x == 2^(1/6) && y == 0)",
      ),
      (
        "Reduce[x^(1/3)<=2,x]",
        "Inequality[0, LessEqual, x, LessEqual, 8]",
      ),
      (
        "Reduce[1/x^3<=2,x]",
        "x < 0 || x >= Root[-1 + 2*#1^3 & , 1, 0]",
      ),
      ("Reduce[x^3<=2/3,x]", "x <= Root[-2 + 3*#1^3 & , 1, 0]"),
      ("FunctionDomain[Sqrt[x^3-2],x]", "x >= 2^(1/3)"),
      (
        "FunctionDomain[Log[2-x^4],x]",
        "Inequality[-2^(1/4), Less, x, Less, 2^(1/4)]",
      ),
      ("Simplify[x^3<=2]", "x^3 <= 2"),
      ("Integrate[(a+b)^2x,x]", "((a + b)^2*x^2)/2"),
      ("Integrate[(a+b)^2(1+x),x]", "(a + b)^2*(x + x^2/2)"),
      ("Integrate[(a+b)(1+x),x]", "(a + b)*(x + x^2/2)"),
      (
        "Integrate[(a+b)x^2+c x,x]",
        "(c*x^2)/2 + (a*x^3)/3 + (b*x^3)/3",
      ),
      ("Integrate[(a+b)c x^2,x]", "(a*c*x^3)/3 + (b*c*x^3)/3"),
      ("Integrate[(a+b)/(1+x),x]", "(a + b)*Log[1 + x]"),
      ("Integrate[(a+b)Sqrt[x],x]", "(2*(a + b)*x^(3/2))/3"),
      ("Integrate[(a+b)x^n,x]", "((a + b)*x^(1 + n))/(1 + n)"),
      ("Integrate[(a+b)E^x,x]", "(a + b)*E^x"),
      ("Integrate[c(1+x),x]", "c*(x + x^2/2)"),
      ("Integrate[a(b+x),x]", "a*(b*x + x^2/2)"),
      ("Integrate[(a+b)(c+x),x]", "(a + b)*(c*x + x^2/2)"),
      (
        "Integrate[(a+b x)(c+d x),x]",
        "a*c*x + ((b*c + a*d)*x^2)/2 + (b*d*x^3)/3",
      ),
      ("Integrate[(1+Sqrt[2])x,x]", "x^2/2 + x^2/Sqrt[2]"),
      ("Integrate[(1+a)^(-1)x,x]", "x^2/(2*(1 + a))"),
      (
        "Integrate[(1+a)(1+b)^2 x,x]",
        "((1 + b)^2*x^2)/2 + (a*(1 + b)^2*x^2)/2",
      ),
      ("Integrate[f[a+b](1+c),x]", "x*f[a + b] + c*x*f[a + b]"),
      (
        "Integrate[x(a+b)+(c+d),x]",
        "c*x + d*x + (a*x^2)/2 + (b*x^2)/2",
      ),
      ("Integrate[(1+a)/3 x^2,x]", "x^3/9 + (a*x^3)/9"),
      ("Integrate[x(1+x),x]", "x^2/2 + x^3/3"),
      ("Integrate[3x(1+x),x]", "3*(x^2/2 + x^3/3)"),
      ("Integrate[a x(1+x),x]", "a*(x^2/2 + x^3/3)"),
      ("Integrate[a x(b+x),x]", "a*((b*x^2)/2 + x^3/3)"),
      ("Integrate[(a+b)/2+x,x]", "(a*x)/2 + (b*x)/2 + x^2/2"),
      ("Integrate[(x+1)/2,x]", "(x + x^2/2)/2"),
      ("Integrate[(x+a)/2,x]", "(a*x + x^2/2)/2"),
      ("Integrate[(x+a)/b,x]", "(a*x + x^2/2)/b"),
      ("Integrate[a+b,{x,0,3}]", "3*(a + b)"),
      ("Integrate[(a+b)x,{x,0,3}]", "(9*(a + b))/2"),
      (
        "MatrixPower[{{1,2},{0,8}},n]",
        "{{1, -2/7 + 2^(1 + 3*n)/7}, {0, 8^n}}",
      ),
      (
        "MatrixExp[{{1,2},{0,8}}]",
        "{{E, (2*(-E + E^8))/7}, {0, E^8}}",
      ),
      (
        "Eigenvectors[{{1/2,1/3},{1/4,1}}]",
        "{{(-3 + Sqrt[21])/3, 1}, {(-3 - Sqrt[21])/3, 1}}",
      ),
      (
        "Eigenvectors[{{1,2},{3,4}}]",
        "{{(-3 + Sqrt[33])/6, 1}, {(-3 - Sqrt[33])/6, 1}}",
      ),
      ("Around[x,Scaled[1/10]]", "Around[x, x/10]"),
      (
        "TranslationTransform[{1,2}][Line[{{0,0},{1,1}}]]",
        "Line[{{{1, 2}, {2, 3}}}]",
      ),
      (
        "Integrate[Piecewise[{{1/x^2,x<0}},x],{x,-1,1}]",
        "Integrate[Piecewise[{{x^(-2), x < 0}}, x], {x, -1, 1}]",
      ),
      (
        "Integrate[Piecewise[{{1/x,x<0}},1],{x,-1,1}]",
        "Integrate[Piecewise[{{x^(-1), x < 0}}, 1], {x, -1, 1}]",
      ),
      (
        "Limit[Integrate[t^2 UnitStep[t],{t,-T,T}]/T,T->Infinity]",
        "Infinity",
      ),
      (
        "Limit[Integrate[Sign[t]^2,{t,-T/2,T/2}]/T,T->Infinity]",
        "1",
      ),
      (
        "Limit[ConditionalExpression[x UnitStep[x],Element[x,Reals]],x->Infinity]",
        "Infinity",
      ),
      (
        "Limit[ConditionalExpression[1/x,Element[x,Reals]],x->Infinity]",
        "0",
      ),
      ("Limit[ConditionalExpression[1/x,x>0],x->Infinity]", "0"),
      (
        "Reduce[x^2+y^2==1&&x^2>y,{x,y},Reals]",
        "(x == -1 && y == 0) || (Inequality[-1, Less, x, Less, -Sqrt[(-1 + Sqrt[5])/2]] && (y == -Sqrt[1 - x^2] || y == Sqrt[1 - x^2])) || (Inequality[-Sqrt[(-1 + Sqrt[5])/2], LessEqual, x, LessEqual, Sqrt[(-1 + Sqrt[5])/2]] && y == -Sqrt[1 - x^2]) || (Inequality[Sqrt[(-1 + Sqrt[5])/2], Less, x, Less, 1] && (y == -Sqrt[1 - x^2] || y == Sqrt[1 - x^2])) || (x == 1 && y == 0)",
      ),
      (
        "Reduce[x^4+x^2>1,x]",
        "x < Root[-1 + #1^2 + #1^4 & , 1, 0] || x > Root[-1 + #1^2 + #1^4 & , 2, 0]",
      ),
      (
        "Reduce[x^4+x^2>1,x,Reals]",
        "x < Root[-1 + #1^2 + #1^4 & , 1, 0] || x > Root[-1 + #1^2 + #1^4 & , 2, 0]",
      ),
      (
        "Reduce[x^2+y^2==1&&x^3>2y,{x,y},Reals]",
        "(Inequality[Root[-4 + 4*#1^2 + #1^6 & , 1, 0], Less, x, LessEqual, Root[-4 + 4*#1^2 + #1^6 & , 2, 0]] && y == -Sqrt[1 - x^2]) || (Inequality[Root[-4 + 4*#1^2 + #1^6 & , 2, 0], Less, x, Less, 1] && (y == -Sqrt[1 - x^2] || y == Sqrt[1 - x^2])) || (x == 1 && y == 0)",
      ),
      (
        r#"CategoricalDistribution[{"A","B","C"},{"A"->1}]"#,
        "CategoricalDistribution[<|Probabilities -> SparseArray[Automatic, {3}, 0, {1, {{0, 1}, {{1}}}, {1}}], Index -> <|A -> 1, B -> 2, C -> 3|>|>]",
      ),
      (
        "Head[CategoricalDistribution[{a,b},{a->1,a->2,a->3}]]",
        "CategoricalDistribution",
      ),
      (
        "FunctionExpand[Gamma[-5/2,z]]",
        "-(((-2*z)/5 + (4*z^2)/15 - (8*z^3)/15)/(E^z*z^(7/2))) - (8*Sqrt[Pi]*(1 - Erf[Sqrt[z]]))/15",
      ),
      (
        "FunctionExpand[Gamma[-3/2,z]]",
        "-(((-2*z)/3 + (4*z^2)/3)/(E^z*z^(5/2))) + (4*Sqrt[Pi]*(1 - Erf[Sqrt[z]]))/3",
      ),
      (
        "FunctionExpand[Gamma[-1,3]]",
        "1/(3*E^3) + ExpIntegralEi[-3]",
      ),
      ("Sum[KroneckerDelta[n-2],{n,0,Infinity}]", "1"),
      ("Sum[KroneckerDelta[n-2]/n,{n,1,Infinity}]", "1/2"),
      ("GeneratingFunction[KroneckerDelta[n-3],n,x]", "x^3"),
      ("1<0<I", "False"),
      ("2<1<I<5", "False"),
      ("TensorContract[{{a,b},{c,d}},{2,1}]", "a + d"),
      (
        "Reduce[y==x^2&&y^2<2,{x,y},Reals]",
        "Inequality[-2^(1/4), Less, x, Less, 2^(1/4)] && y == x^2",
      ),
      (
        "Reduce[x^2+y^2<2^(1/3)&&x>y,{x,y},Reals]",
        "(Inequality[-2^(-1/3), Less, x, LessEqual, 2^(-1/3)] && Inequality[-Sqrt[2^(1/3) - x^2], Less, y, Less, x]) || (Inequality[2^(-1/3), Less, x, Less, 2^(1/6)] && Inequality[-Sqrt[2^(1/3) - x^2], Less, y, Less, Sqrt[2^(1/3) - x^2]])",
      ),
      ("Sum[KroneckerDelta[n-2] a^n,{n,0,Infinity}]", "a^2"),
      ("Sum[KroneckerDelta[n+2],{n,0,Infinity}]", "0"),
      ("Sum[DiscreteDelta[n-2] f[n],{n,0,Infinity}]", "f[2]"),
      ("Sum[KroneckerDelta[n-2],{n,-Infinity,Infinity}]", "1"),
      ("Sum[KroneckerDelta[2n-3],{n,0,Infinity}]", "0"),
      ("Sum[KroneckerDelta[n,3] n^2,{n,0,Infinity}]", "9"),
      ("GeneratingFunction[DiscreteDelta[n-3],n,x]", "x^3"),
      (
        "Limit[ConditionalExpression[1/x,Element[x,Integers]],x->Infinity]",
        "0",
      ),
      (
        "Limit[ConditionalExpression[1/x,Element[a,Reals]],x->Infinity]",
        "ConditionalExpression[0, Element[a, Reals]]",
      ),
      ("Limit[ConditionalExpression[x,Element[x,Reals]],x->2]", "2"),
      ("Limit[ConditionalExpression[x,x>3],x->2]", "Undefined"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      r#"Check[1/0,"err",f[x]]"#,
      "Check[1/0, err, f[x]]",
      &[
        "Message::name: Message name f[x] is not of the form symbol::name or symbol::name::language.",
      ],
    );
    reports(
      r#"Check[1/0,"err",3]"#,
      "Check[1/0, err, 3]",
      &[
        "Message::name: Message name 3 is not of the form symbol::name or symbol::name::language.",
      ],
    );
    reports(
      r#"Check[1,"err",f[x]]"#,
      "Check[1, err, f[x]]",
      &[
        "Message::name: Message name f[x] is not of the form symbol::name or symbol::name::language.",
      ],
    );
    reports(
      r#"Curl[{0,r,0},{r,t},"Polar"]"#,
      "Curl[{0, r, 0}, {r, t}, Polar]",
      &[
        "Curl::ndimv: There is no 2-dimensional curl for the 3-dimensional vector {0, r, 0}.",
      ],
    );
    reports(
      "Curl[{0,r,0},{r,t}]",
      "Curl[{0, r, 0}, {r, t}]",
      &[
        "Curl::ndimv: There is no 2-dimensional curl for the 3-dimensional vector {0, r, 0}.",
      ],
    );
    reports(
      "Curl[{a,b},{x,y,z}]",
      "Curl[{a, b}, {x, y, z}]",
      &[
        "Curl::ndimv: There is no 3-dimensional curl for the 2-dimensional vector {a, b}.",
      ],
    );
    reports(
      "Curl[{a,b,c,d},{x,y}]",
      "Curl[{a, b, c, d}, {x, y}]",
      &[
        "Curl::ndimv: There is no 2-dimensional curl for the 4-dimensional vector {a, b, c, d}.",
      ],
    );
    reports(
      "Downsample[{a,b,c,d},0.5]",
      "Downsample[{a, b, c, d}, 0.5]",
      &[
        "Downsample::factor: 0.5 is not a positive machine integer or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Downsample[{a,b,c,d},x]",
      "Downsample[{a, b, c, d}, x]",
      &[
        "Downsample::factor: x is not a positive machine integer or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Downsample[{a,b,c,d},0]",
      "Downsample[{a, b, c, d}, 0]",
      &[
        "Downsample::factor: 0 is not a positive machine integer or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Downsample[{a,b,c,d},{1,2}]",
      "Downsample[{a, b, c, d}, {1, 2}]",
      &[
        "Downsample::factor: {1, 2} is not a positive machine integer or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Downsample[{a,b,c,d},-1]",
      "Downsample[{a, b, c, d}, -1]",
      &[
        "Downsample::factor: -1 is not a positive machine integer or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Upsample[{a,b,c,d},0.5]",
      "Upsample[{a, b, c, d}, 0.5]",
      &[
        "Upsample::factor: 0.5 is not a positive machine integer or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Upsample[{a,b,c,d},0]",
      "Upsample[{a, b, c, d}, 0]",
      &[
        "Upsample::factor: 0 is not a positive machine integer or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Root[x,2]",
      "Root[x, 2]",
      &["Root::deg: x has fewer than 2 root(s) as a polynomial in x."],
    );
    reports(
      "Root[f[#]&,1]",
      "Root[f[#1] & , 1]",
      &["Root::npoly: f[#1] is not a polynomial in #1."],
    );
    reports(
      "BlockMap[f,{a,b,c},2,0]",
      "BlockMap[f, {a, b, c}, 2, 0]",
      &[
        "BlockMap::ilsmp: The specified argument 0 should be a single or a list of positive machine-sized integers.",
      ],
    );
    reports(
      "BlockMap[{a,b,c},2]",
      "BlockMap[{a, b, c}, 2]",
      &[
        "BlockMap::argt: BlockMap called with 2 arguments; 3 or 4 arguments are expected.",
      ],
    );
    reports(
      "BlockMap[{a,b,c},2,1]",
      "BlockMap[{a, b, c}, 2, 1]",
      &["BlockMap::ldep: The expression has insufficient depth 1."],
    );
    reports(
      "BlockMap[f,x,2]",
      "BlockMap[f, x, 2]",
      &["BlockMap::ldep: The expression has insufficient depth 1."],
    );
    reports(
      "BlockMap[f,{a,b,c},0]",
      "BlockMap[f, {a, b, c}, 0]",
      &[
        "BlockMap::ilsmp: The specified argument 0 should be a single or a list of positive machine-sized integers.",
      ],
    );
    reports(
      "BlockMap[f,{a,b,c},2,x]",
      "BlockMap[f, {a, b, c}, 2, x]",
      &[
        "BlockMap::ilsmp: The specified argument x should be a single or a list of positive machine-sized integers.",
      ],
    );
    reports(
      "BlockMap[f,{a,b,c},{1,2}]",
      "BlockMap[f, {a, b, c}, {1, 2}]",
      &[
        "BlockMap::ndep: The length 2 of the specified block size should not be greater than 1.",
      ],
    );
    reports(
      "FactorTerms[2x+4,x+1]",
      "FactorTerms[4 + 2*x, 1 + x]",
      &["FactorTerms::ivar: 1 + x is not a valid variable."],
    );
    reports(
      "Interval[{Log[2]}]",
      "Interval[{Log[2]}]",
      &[
        "Interval::nvld: The form Interval[{Log[2]}] does not represent a valid interval.",
      ],
    );
    reports(
      "DiscreteShift[n^2,2]",
      "DiscreteShift[n^2, 2]",
      &["General::ivar: 2 is not a valid variable."],
    );
    reports(
      r#"CategoricalDistribution[{"A","B","C"},{1,2}]"#,
      "CategoricalDistribution[{A, B, C}, {1, 2}]",
      &[
        "CategoricalDistribution::mlwrgcatweightconf: Probabilities should be a numeric vector of length 3 in order to conform with the domain specified.",
      ],
    );
    reports(
      "ContinuedFractionK[-1,1,{n,1,Infinity}]",
      "ContinuedFractionK[-1, 1, {n, 1, Infinity}]",
      &[
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[-1, 1, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[-1, 1, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[-1, 1, {n, 1, Infinity}] does not converge.",
        "General::stop: Further output of ContinuedFractionK::div will be suppressed during this calculation.",
      ],
    );
    reports(
      "CardinalBSplineBasis[1.5,0.3]",
      "CardinalBSplineBasis[1.5, 0.3]",
      &[
        "CardinalBSplineBasis::intnm: Non-negative machine-sized integer expected at position 1 in CardinalBSplineBasis[1.5, 0.3].",
      ],
    );
    reports(
      "CardinalBSplineBasis[-1,0.3]",
      "CardinalBSplineBasis[-1, 0.3]",
      &[
        "CardinalBSplineBasis::intnm: Non-negative machine-sized integer expected at position 1 in CardinalBSplineBasis[-1, 0.3].",
      ],
    );
    reports(
      r#"StringPartition["abc",0,{a,b,c}]"#,
      "StringPartition[abc, 0, {a, b, c}]",
      &[
        "StringPartition::intp: Positive integer expected at position 3 in StringPartition[abc, 0, {a, b, c}].",
      ],
    );
    reports(
      r#"StringPartition["abc",2,0]"#,
      "StringPartition[abc, 2, 0]",
      &[
        "StringPartition::intp: Positive integer expected at position 3 in StringPartition[abc, 2, 0].",
      ],
    );
    reports(
      r#"StringPartition["abc",2,x]"#,
      "StringPartition[abc, 2, x]",
      &[
        "StringPartition::intp: Positive integer expected at position 3 in StringPartition[abc, 2, x].",
      ],
    );
    reports(
      r#"StringPartition["abc",x]"#,
      "StringPartition[abc, x]",
      &[
        "StringPartition::intpm: Positive machine-sized integer expected at position 2 in StringPartition[abc, x].",
      ],
    );
    reports(
      r#"StringPartition["abc",{3,2}]"#,
      "StringPartition[abc, {3, 2}]",
      &[
        "StringPartition::intpm: Positive machine-sized integer expected at position 2 in StringPartition[abc, {3, 2}].",
      ],
    );
    reports(
      r#"StringPartition["abc",0,0]"#,
      "StringPartition[abc, 0, 0]",
      &[
        "StringPartition::intp: Positive integer expected at position 3 in StringPartition[abc, 0, 0].",
      ],
    );
    reports(
      "SeriesData[x,0,{a,b},0,Infinity,1]",
      "SeriesData[x, 0, {a, b}, 0, Infinity, 1]",
      &[
        "SeriesData::sdatn: Order specification Infinity in SeriesData[x, 0, {a, b}, 0, Infinity, 1] is not a machine-sized integer.",
      ],
    );
    reports(
      "SeriesData[x,0,{a,b},0,2,0]",
      "SeriesData[x, 0, {a, b}, 0, 2, 0]",
      &[
        "SeriesData::sdatd: Power denominator specification 0 in SeriesData[x, 0, {a, b}, 0, 2, 0] is not a positive machine-sized integer.",
      ],
    );
    reports(
      "SeriesData[x,0,{a,b},0,2,x]",
      "SeriesData[x, 0, {a, b}, 0, 2, x]",
      &[
        "SeriesData::sdatd: Power denominator specification x in SeriesData[x, 0, {a, b}, 0, 2, x] is not a positive machine-sized integer.",
      ],
    );
    reports(
      "DifferenceQuotient[x^(-1),{10,h}]",
      "DifferenceQuotient[x^(-1), {10, h}]",
      &["General::ivar: 10 is not a valid variable."],
    );
    reports(
      "DiscreteShift[x^2,10]",
      "DiscreteShift[x^2, 10]",
      &["General::ivar: 10 is not a valid variable."],
    );
    reports(
      "Eliminate[x,y]",
      "Eliminate[x, y]",
      &["Eliminate::eqf: x is not a well-formed equation."],
    );
    reports(
      "Eliminate[{x==y,3},y]",
      "Eliminate[{x == y, 3}, y]",
      &["Eliminate::eqf: 3 is not a well-formed equation."],
    );
    reports(
      "Eliminate[x==y,2]",
      "Eliminate[x == y, 2]",
      &["General::ivar: 2 is not a valid variable."],
    );
    reports(
      "Composition[TranslationTransform[{1}],RotationTransform[Pi/2]]",
      "TransformationFunction[{{1, 1}, {0, 1}}] @* TransformationFunction[{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}]",
      &[
        "TransformationFunction::comp: TransformationFunction[{{1, 1}, {0, 1}}] and TransformationFunction[{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}] in Composition have incompatible dimensions.",
      ],
    );
    reports(
      "MinValue[x^2,x,Foo]",
      "MinValue[x^2, x, Foo]",
      &[
        "MinValue::consf: Invalid constraint x encountered. Constraints should be equations, inequalities or variable domain specifications.",
      ],
    );
    reports(
      "Minimize[x^2,x,Foo]",
      "Minimize[x^2, x, Foo]",
      &[
        "Minimize::consf: Invalid constraint x encountered. Constraints should be equations, inequalities or variable domain specifications.",
      ],
    );
    reports(
      "MaxValue[x^2,x,2]",
      "MaxValue[x^2, x, 2]",
      &["MaxValue::ivar: 2 is not a valid variable."],
    );
    reports(
      "TensorContract[{{a,b},{c,d}},{{1,0}}]",
      "TensorContract[{{a, b}, {c, d}}, {{1, 0}}]",
      &["TensorContract::pcontr: Contraction level 0 must be positive."],
    );
    reports(
      "TensorContract[{{a,b},{c,d}},{{1,3}}]",
      "TensorContract[{{a, b}, {c, d}}, {{1, 3}}]",
      &["TensorContract::lvrank: Cannot contract level 3 because rank is 2."],
    );
    reports(
      "TensorContract[{{a,b},{c,d}},{{1,1}}]",
      "TensorContract[{{a, b}, {c, d}}, {{1, 1}}]",
      &["TensorContract::lvrep: Contraction {1, 1} contains repeated levels."],
    );
    reports(
      "TensorContract[{{a,b},{c,d}},{{1,2},{1,2}}]",
      "TensorContract[{{a, b}, {c, d}}, {{1, 2}, {1, 2}}]",
      &[
        "TensorContract::lvreps: Contractions {{1, 2}, {1, 2}} contain repeated levels.",
      ],
    );
    reports(
      "TensorContract[{{a,b},{c,d}},{{1,x}}]",
      "TensorContract[{{a, b}, {c, d}}, {{1, x}}]",
      &["TensorContract::contr: Invalid contraction {1, x}."],
    );
    reports(
      "CholeskyDecomposition[{{4,6},{2,0}}]",
      "CholeskyDecomposition[{{4, 6}, {2, 0}}]",
      &[
        "CholeskyDecomposition::herm: The matrix {{4, 6}, {2, 0}} is not Hermitian or real and symmetric.",
      ],
    );
    reports(
      "CholeskyDecomposition[{{4,2},{2,0}}]",
      "CholeskyDecomposition[{{4, 2}, {2, 0}}]",
      &[
        "CholeskyDecomposition::npdef: The matrix {{4, 2}, {2, 0}} is not positive definite.",
      ],
    );
    reports(
      "CholeskyDecomposition[{{4,2,3},{2,0,3}}]",
      "CholeskyDecomposition[{{4, 2, 3}, {2, 0, 3}}]",
      &[
        "CholeskyDecomposition::matsq: Argument {{4, 2, 3}, {2, 0, 3}} at position 1 is not a nonempty square matrix.",
      ],
    );
    reports(
      "CholeskyDecomposition[{{a,b},{c,d}}]",
      "CholeskyDecomposition[{{a, b}, {c, d}}]",
      &[
        "CholeskyDecomposition::herm: The matrix {{a, b}, {c, d}} is not Hermitian or real and symmetric.",
      ],
    );
    reports(
      "CholeskyDecomposition[{{4.,6.},{2.,0.}}]",
      "CholeskyDecomposition[{{4., 6.}, {2., 0.}}]",
      &[
        "CholeskyDecomposition::herm: The matrix {{4., 6.}, {2., 0.}} is not Hermitian or real and symmetric.",
      ],
    );
    reports(
      "Accumulate[x]",
      "Accumulate[x]",
      &[
        "Accumulate::normal: Nonatomic expression expected at position 1 in Accumulate[x].",
      ],
    );
    reports(
      "LessEqual[I,2,3]",
      "I <= 2",
      &[
        "LessEqual::nord: Invalid comparison with I attempted.",
        "LessEqual::nord: Invalid comparison with I attempted.",
        "LessEqual::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of LessEqual::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "Less[1,I,3]",
      "1 < I < 3",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "Less[1,2,I]",
      "2 < I",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "Less[1,2,x,I]",
      "2 < x < I",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "Less[I,x,2]",
      "I < x < 2",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "Less[x,I,2]",
      "x < I < 2",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "Greater[3,2,I]",
      "2 > I",
      &[
        "Greater::nord: Invalid comparison with I attempted.",
        "Greater::nord: Invalid comparison with I attempted.",
        "Greater::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Greater::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "PrimitiveRoot[-1,3]",
      "PrimitiveRoot[-1, 3]",
      &[
        "PrimitiveRoot::intg: Integer greater than 1 expected at position 1 in PrimitiveRoot[-1, 3].",
      ],
    );
    reports(
      "PrimitiveRoot[-1]",
      "PrimitiveRoot[-1]",
      &[
        "PrimitiveRoot::intg: Integer greater than 1 expected at position 1 in PrimitiveRoot[-1].",
      ],
    );
    reports(
      "PrimitiveRoot[1]",
      "PrimitiveRoot[1]",
      &[
        "PrimitiveRoot::intg: Integer greater than 1 expected at position 1 in PrimitiveRoot[1].",
      ],
    );
    reports(
      "RomanNumeral[2.5]",
      "RomanNumeral[2.5]",
      &[
        "RomanNumeral::int: The numeric expression RomanNumeral[2.5] is not an integer.",
      ],
    );
    reports(
      "ContinuedFractionK[-2,{n,1,Infinity}]",
      "ContinuedFractionK[-2, {n, 1, Infinity}]",
      &[
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, -2, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, -2, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, -2, {n, 1, Infinity}] does not converge.",
        "General::stop: Further output of ContinuedFractionK::div will be suppressed during this calculation.",
      ],
    );
    reports(
      "ContinuedFractionK[-3,{n,1,Infinity}]",
      "ContinuedFractionK[-3, {n, 1, Infinity}]",
      &[
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, -3, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, -3, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, -3, {n, 1, Infinity}] does not converge.",
        "General::stop: Further output of ContinuedFractionK::div will be suppressed during this calculation.",
      ],
    );
    reports(
      "ContinuedFractionK[2,-3,{n,1,Infinity}]",
      "ContinuedFractionK[2, -3, {n, 1, Infinity}]",
      &[
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[2, -3, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[2, -3, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[2, -3, {n, 1, Infinity}] does not converge.",
        "General::stop: Further output of ContinuedFractionK::div will be suppressed during this calculation.",
      ],
    );
    reports(
      "ContinuedFractionK[1,0,{n,1,Infinity}]",
      "ContinuedFractionK[1, 0, {n, 1, Infinity}]",
      &[
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, 0, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, 0, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, 0, {n, 1, Infinity}] does not converge.",
        "General::stop: Further output of ContinuedFractionK::div will be suppressed during this calculation.",
      ],
    );
    reports(
      "ContinuedFractionK[0,{n,1,Infinity}]",
      "ContinuedFractionK[0, {n, 1, Infinity}]",
      &[
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, 0, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, 0, {n, 1, Infinity}] does not converge.",
        "ContinuedFractionK::div: The continued fraction ContinuedFractionK[1, 0, {n, 1, Infinity}] does not converge.",
        "General::stop: Further output of ContinuedFractionK::div will be suppressed during this calculation.",
      ],
    );
    reports(
      "Solve[x^4<=2,x,Reals]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Solve[x^3<=2,x]",
      "{{}}",
      &[
        "Solve::fulldim: The solution set contains a full-dimensional component; use Reduce for complete solution information.",
      ],
    );
    reports(
      "Reduce[x^3<=2.,x]",
      "x <= 1.2599210498948732",
      &[
        "Reduce::ratnz: Reduce was unable to solve the system with inexact coefficients. The answer was obtained by solving a corresponding exact system and numericizing the result.",
      ],
    );
    reports(
      "1<2<1+I",
      "2 < 1 + I",
      &[
        "Less::nord: Invalid comparison with 1 + I attempted.",
        "Less::nord: Invalid comparison with 1 + I attempted.",
        "Less::nord: Invalid comparison with 1 + I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "1<2<3<I",
      "3 < I",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "I<2<1",
      "False",
      &["Less::nord: Invalid comparison with I attempted."],
    );
    reports(
      "1<I<0",
      "False",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "I<x<2",
      "I < x < 2",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "x<I<3",
      "x < I < 3",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "1<2<x<I",
      "2 < x < I",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "I<3<x",
      "I < 3 < x",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "TensorContract[{{a,b},{c,d}},{1,3}]",
      "TensorContract[{{a, b}, {c, d}}, {1, 3}]",
      &["TensorContract::contr: Invalid contraction 1."],
    );
    reports(
      "CategoricalDistribution[{a,b},{1,2,3}]",
      "CategoricalDistribution[{a, b}, {1, 2, 3}]",
      &[
        "CategoricalDistribution::mlwrgcatweightconf: Probabilities should be a numeric vector of length 2 in order to conform with the domain specified.",
      ],
    );
    reports(
      "I<3<2<5",
      "False",
      &["Less::nord: Invalid comparison with I attempted."],
    );
    reports(
      "1<I<3<2",
      "False",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
      ],
    );
    reports(
      "I<0<x<-1",
      "False",
      &[
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "Less::nord: Invalid comparison with I attempted.",
        "General::stop: Further output of Less::nord will be suppressed during this calculation.",
      ],
    );
    reports(
      "TensorContract[{{a,b},{c,d}},{1,1}]",
      "TensorContract[{{a, b}, {c, d}}, {1, 1}]",
      &["TensorContract::contr: Invalid contraction 1."],
    );
    reports(
      "TensorContract[{{a,b},{c,d}},{3,4}]",
      "TensorContract[{{a, b}, {c, d}}, {3, 4}]",
      &["TensorContract::contr: Invalid contraction 3."],
    );
    reports(
      "CategoricalDistribution[{a,b,c},{1,2}]",
      "CategoricalDistribution[{a, b, c}, {1, 2}]",
      &[
        "CategoricalDistribution::mlwrgcatweightconf: Probabilities should be a numeric vector of length 3 in order to conform with the domain specified.",
      ],
    );
  }

  // Mutations of seed 9.
  #[test]
  fn seed_9_mutations() {
    for (input, expected) in [
      ("Round[(1+I)Sqrt[2],(1+I)Sqrt[2]]", "(1 + I)*Sqrt[2]"),
      ("Round[3 Sqrt[2],Sqrt[2]]", "3*Sqrt[2]"),
      ("Round[7 I Sqrt[2],I Sqrt[2]]", "(7*I)*Sqrt[2]"),
      ("Floor[a,a]", "Floor[a, a]"),
      (
        "CircleThrough[{{0,0},{0,1},{0,1}}]",
        "Circle[{0, 1/2}, 1/2]",
      ),
      ("CircleThrough[{{0,0},{0,0}}]", "Circle[{0, 0}, 0]"),
      ("PadeApproximant[Cos[a],{x,0,{2,2}}]", "Cos[a]"),
      ("PadeApproximant[a+1,{x,0,2}]", "1 + a"),
      (
        "PadeApproximant[Exp[x],{x,3,2}]",
        "(E^3 + (E^3*(-3 + x))/2 + (E^3*(-3 + x)^2)/12)/(1 + (3 - x)/2 + (-3 + x)^2/12)",
      ),
      (
        "Solve[E^(5b)==12,b,Reals]",
        "{{b -> (2*Log[2] + Log[3])/5}}",
      ),
      ("Solve[E^b==12,b,Reals]", "{{b -> 2*Log[2] + Log[3]}}"),
      (
        "Solve[E^b==12,b]",
        "{{b -> ConditionalExpression[(2*I)*Pi*C[1] + Log[12], Element[C[1], Integers]]}}",
      ),
      (
        "Solve[2^b==12,b,Reals]",
        "{{b -> (2*Log[2] + Log[3])/Log[2]}}",
      ),
      (
        "Solve[E^(2b)==18,b,Reals]",
        "{{b -> (Log[2] + 2*Log[3])/2}}",
      ),
      (
        "Reduce[2y==5x-x^3,x]",
        "x == Root[2*y - 5*#1 + #1^3 & , 1] || x == Root[2*y - 5*#1 + #1^3 & , 2] || x == Root[2*y - 5*#1 + #1^3 & , 3]",
      ),
      (
        "Reduce[y==x^3+x,x]",
        "x == Root[-y + #1 + #1^3 & , 1] || x == Root[-y + #1 + #1^3 & , 2] || x == Root[-y + #1 + #1^3 & , 3]",
      ),
      (
        "Reduce[x^3==y,x]",
        "x == y^(1/3) || x == -((-1)^(1/3)*y^(1/3)) || x == (-1)^(2/3)*y^(1/3)",
      ),
      (
        "Reduce[x^3+x==1,x]",
        "x == Root[-1 + #1 + #1^3 & , 1, 0] || x == Root[-1 + #1 + #1^3 & , 2, 0] || x == Root[-1 + #1 + #1^3 & , 3, 0]",
      ),
      (
        "Reduce[x^4+x==y,x]",
        "x == Root[-y + #1 + #1^4 & , 1] || x == Root[-y + #1 + #1^4 & , 2] || x == Root[-y + #1 + #1^4 & , 3] || x == Root[-y + #1 + #1^4 & , 4]",
      ),
      (
        "Reduce[x^3+a x+b==0,x]",
        "x == Root[b + a*#1 + #1^3 & , 1] || x == Root[b + a*#1 + #1^3 & , 2] || x == Root[b + a*#1 + #1^3 & , 3]",
      ),
      (
        "Reduce[ArcCotDegrees[x]>7,x]",
        "Inequality[0, LessEqual, x, Less, CotDegrees[7]]",
      ),
      ("Solve[ArcCotDegrees[x]==59,x]", "{{x -> TanDegrees[31]}}"),
      ("Solve[ArcTanDegrees[x]==59,x]", "{{x -> CotDegrees[31]}}"),
      ("Solve[ArcSinDegrees[x]==59,x]", "{{x -> CosDegrees[31]}}"),
      ("Reduce[ArcTanDegrees[x]>7,x]", "x > TanDegrees[7]"),
      ("Last[x_?IntegerQ]", "IntegerQ"),
      ("First[x_?IntegerQ]", "x_"),
      ("Last[x_Integer]", "_Integer"),
      ("Rest[x_Integer]", "Pattern[_Integer]"),
      ("Most[a_|b_]", "Alternatives[a_]"),
      ("First[a..]", "a"),
      ("Last[x:_Integer]", "_Integer"),
      ("First[x_]", "x"),
      ("Last[x_:5]", "5"),
      ("Integrate[x,f[y]]", "x*f[y]"),
      (
        "SeriesCoefficient[{x,0,2},Sqrt[x^2+1]/(1+x)]",
        "SeriesCoefficient[{x, 0, 2}, Sqrt[1 + x^2]/(1 + x)]",
      ),
      ("SeriesCoefficient[{x,x^2},{x,0,2}]", "{0, 1}"),
      (
        "SurvivalFunction[LogLogisticDistribution[g,s],x]",
        "Piecewise[{{(1 + (x/s)^g)^(-1), x > 0}}, 1]",
      ),
      (
        "SurvivalFunction[LogLogisticDistribution[2,3],x]",
        "Piecewise[{{(1 + x^2/9)^(-1), x > 0}}, 1]",
      ),
      (
        "CDF[LogLogisticDistribution[g,s],x]",
        "Piecewise[{{(1 + (x/s)^(-g))^(-1), x > 0}}, 0]",
      ),
      ("Convolve[a,Exp[-x^2],x,y]", "a*Sqrt[Pi]"),
      (
        "Convolve[PDF[NormalDistribution[0,1],n-2],PDF[NormalDistribution[0,1],x-1],x,y]",
        "1/(E^((-2 + n)^2/2)*Sqrt[2*Pi])",
      ),
      ("Convolve[Exp[-x^2],3,x,y]", "3*Sqrt[Pi]"),
      ("Convolve[a,b,x,y]", "Convolve[a, b, x, y]"),
      ("HurwitzLerchPhi[-1,2,2]", "1 - Pi^2/12"),
      ("HurwitzLerchPhi[-1,2,3]", "-3/4 + Pi^2/12"),
      ("HurwitzLerchPhi[-1,3,2]", "1 - (3*Zeta[3])/4"),
      ("HurwitzLerchPhi[1/2,1,2]", "2*(-1 + 2*Log[2])"),
      ("BernsteinBasis[x,3,1.]", "BernsteinBasis[x, 3, 1.]"),
      ("QFactorial[-7,q]", "ComplexInfinity"),
      ("QFactorial[-1,q]", "ComplexInfinity"),
      ("QFactorial[-1/2,q]", "QFactorial[-1/2, q]"),
      (
        "Blend[{Opacity[7/2,Red],Blue},1/2]",
        "RGBColor[1/2, 0, 1/2, 1]",
      ),
      ("Opacity[7/2]", "Opacity[7/2]"),
      ("Coefficient[a x^2+3y,3,y]", "0"),
      ("Coefficient[3 x,3 x]", "1"),
      (
        "Mean[MixtureDistribution[{1,3},{GumbelDistribution[0,1],NormalDistribution[8,1]}]]",
        "(24 - EulerGamma)/4",
      ),
      (
        "Median[NakagamiDistribution[m,w]]",
        "Sqrt[(w*InverseGammaRegularized[m, 0, 1/2])/m]",
      ),
      (
        "Median[NakagamiDistribution[2,3]]",
        "Sqrt[(3*InverseGammaRegularized[2, 0, 1/2])/2]",
      ),
      (
        "Quantile[NakagamiDistribution[m,w],1/3]",
        "Sqrt[(w*InverseGammaRegularized[m, 0, 1/3])/m]",
      ),
      (
        "LDLDecomposition[{{Pi/2,1/3},{1/3,1/4}}]",
        "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 0}, {2/(3*Pi), 1}}]], DiagonalMatrix[StructuredArray`StructuredData[{2, 2}, {{Pi/2, 1/4 - 2/(9*Pi)}, 0}]]}",
      ),
      (
        "Product[k+a,{k,5,n}]",
        "Pochhammer[1 + a, n]/((1 + a)*(2 + a)*(3 + a)*(4 + a))",
      ),
      ("Product[k+a,{k,1,n}]", "Pochhammer[1 + a, n]"),
      ("Product[k+a,{k,0,n}]", "a*Pochhammer[1 + a, n]"),
      ("Product[k+a,{k,2,n}]", "Pochhammer[1 + a, n]/(1 + a)"),
      ("Product[k+1/2,{k,3,n}]", "(8*Gamma[3/2 + n])/(15*Sqrt[Pi])"),
      (
        "EllipticNomeQ[10]",
        "E^(-((Pi*EllipticK[-9])/EllipticK[10]))",
      ),
      ("EllipticNomeQ[2]", "E^(-((Pi*EllipticK[-1])/EllipticK[2]))"),
      (
        "EllipticNomeQ[1/3]",
        "E^(-((Pi*EllipticK[2/3])/EllipticK[1/3]))",
      ),
      (
        "EllipticNomeQ[-1]",
        "E^(-((Pi*EllipticK[2])/EllipticK[-1]))",
      ),
      ("Integrate[x,g[x]]", "x*g[x]"),
      ("Integrate[x,Subscript[x,1]]", "x*Subscript[x, 1]"),
      ("D[x,ArcSin[x/3]]", "0"),
      ("D[Sin[x],Sin[x]]", "1"),
      ("Integrate[x,Style[y]]", "x*y"),
      (
        "Reduce[a x^3+x==1,x]",
        "(a == 0 && x == 1) || (a != 0 && (x == Root[-1 + #1 + a*#1^3 & , 1] || x == Root[-1 + #1 + a*#1^3 & , 2] || x == Root[-1 + #1 + a*#1^3 & , 3]))",
      ),
      (
        "Reduce[x^3+x y==1,x]",
        "x == Root[-1 + y*#1 + #1^3 & , 1] || x == Root[-1 + y*#1 + #1^3 & , 2] || x == Root[-1 + y*#1 + #1^3 & , 3]",
      ),
      (
        "Reduce[x^5-x==y,x]",
        "x == Root[-y - #1 + #1^5 & , 1] || x == Root[-y - #1 + #1^5 & , 2] || x == Root[-y - #1 + #1^5 & , 3] || x == Root[-y - #1 + #1^5 & , 4] || x == Root[-y - #1 + #1^5 & , 5]",
      ),
      (
        "Reduce[x^4+x^2==y,x]",
        "x == -(Sqrt[-1 - Sqrt[1 + 4*y]]/Sqrt[2]) || x == Sqrt[-1 - Sqrt[1 + 4*y]]/Sqrt[2] || x == -(Sqrt[-1 + Sqrt[1 + 4*y]]/Sqrt[2]) || x == Sqrt[-1 + Sqrt[1 + 4*y]]/Sqrt[2]",
      ),
      (
        "Reduce[x^3==2 y,x]",
        "x == -((-2)^(1/3)*y^(1/3)) || x == 2^(1/3)*y^(1/3) || x == (-1)^(2/3)*2^(1/3)*y^(1/3)",
      ),
      (
        "Reduce[x^3-3x^2+3x==y,x]",
        "x == Root[-y + 3*#1 - 3*#1^2 + #1^3 & , 1] || x == Root[-y + 3*#1 - 3*#1^2 + #1^3 & , 2] || x == Root[-y + 3*#1 - 3*#1^2 + #1^3 & , 3]",
      ),
      (
        "Reduce[(x^3+x-y)(x-1)==0,x]",
        "x == 1 || x == Root[-y + #1 + #1^3 & , 1] || x == Root[-y + #1 + #1^3 & , 2] || x == Root[-y + #1 + #1^3 & , 3]",
      ),
      (
        "Reduce[3x^3+6x==9y,x]",
        "x == Root[-3*y + 2*#1 + #1^3 & , 1] || x == Root[-3*y + 2*#1 + #1^3 & , 2] || x == Root[-3*y + 2*#1 + #1^3 & , 3]",
      ),
      (
        "Reduce[x^3/2+x/3==y,x]",
        "x == Root[-6*y + 2*#1 + 3*#1^3 & , 1] || x == Root[-6*y + 2*#1 + 3*#1^3 & , 2] || x == Root[-6*y + 2*#1 + 3*#1^3 & , 3]",
      ),
      (
        "Reduce[x^3+x==Sqrt[2]y,x]",
        "x == Root[-(Sqrt[2]*y) + #1 + #1^3 & , 1] || x == Root[-(Sqrt[2]*y) + #1 + #1^3 & , 2] || x == Root[-(Sqrt[2]*y) + #1 + #1^3 & , 3]",
      ),
      ("Reduce[x^3+x==y,y]", "y == x + x^3"),
      (
        "Reduce[x^3+x==Sin[y],x]",
        "x == Root[-Sin[y] + #1 + #1^3 & , 1] || x == Root[-Sin[y] + #1 + #1^3 & , 2] || x == Root[-Sin[y] + #1 + #1^3 & , 3]",
      ),
      (
        "Solve[x^5-x==y,x]",
        "{{x -> Root[-y - #1 + #1^5 & , 1]}, {x -> Root[-y - #1 + #1^5 & , 2]}, {x -> Root[-y - #1 + #1^5 & , 3]}, {x -> Root[-y - #1 + #1^5 & , 4]}, {x -> Root[-y - #1 + #1^5 & , 5]}}",
      ),
      ("Root[2 y-5#+#^3&,1]", "Root[2*y - 5*#1 + #1^3 & , 1]"),
      ("Root[#^2-y&,1]", "-Sqrt[y]"),
      (
        "Reduce[ArcSinDegrees[x]>30,x]",
        "Inequality[1/2, Less, x, LessEqual, 1]",
      ),
      ("Reduce[ArcSecDegrees[x]>30,x]", "x > 2/Sqrt[3] || x <= -1"),
      (
        "Reduce[ArcCosDegrees[x]>50,x]",
        "Inequality[-1, LessEqual, x, Less, SinDegrees[40]]",
      ),
      ("Solve[ArcSinDegrees[x]==30,x]", "{{x -> 1/2}}"),
      ("Solve[ArcSecDegrees[x]==20,x]", "{{x -> SecDegrees[20]}}"),
      (
        "Solve[ArcCotDegrees[2x]==20,x]",
        "{{x -> CotDegrees[20]/2}}",
      ),
      ("TanDegrees[59]", "CotDegrees[31]"),
      ("SinDegrees[100]", "CosDegrees[10]"),
      ("CotDegrees[7]", "CotDegrees[7]"),
      ("CosDegrees[130]", "-SinDegrees[40]"),
      (
        "Solve[E^b==7/12,b,Reals]",
        "{{b -> -2*Log[2] - Log[3] + Log[7]}}",
      ),
      ("Solve[E^b==9,b,Reals]", "{{b -> 2*Log[3]}}"),
      ("Solve[E^b==8,b,Reals]", "{{b -> 3*Log[2]}}"),
      (
        "Solve[E^b==30,b,Reals]",
        "{{b -> Log[2] + Log[3] + Log[5]}}",
      ),
      (
        "Solve[E^b==15/2,b,Reals]",
        "{{b -> -Log[2] + Log[3] + Log[5]}}",
      ),
      (
        "Solve[3^b==12,b,Reals]",
        "{{b -> (2*Log[2] + Log[3])/Log[3]}}",
      ),
      (
        "Solve[Exp[b^2]==12,b,Reals]",
        "{{b -> -Sqrt[2*Log[2] + Log[3]]}, {b -> Sqrt[2*Log[2] + Log[3]]}}",
      ),
      ("Reduce[E^b==12,b,Reals]", "b == 2*Log[2] + Log[3]"),
      ("Floor[f[2.0],0.0001]", "Floor[f[2.], 0.0001]"),
      ("JoinAcross[{<|a->1|>},{<|a->1|>},b]", "{}"),
      ("CForm[1,2]", "CForm[1, 2]"),
      (
        "DivideSides[x==1,x]",
        "Piecewise[{{1 == x^(-1), x != 0}}, x == 1]",
      ),
      ("BooleanMaxterms[{{1,2}},{a,b}]", "a ||  !b"),
      ("BooleanMaxterms[4,{a,b}]", " !a ||  !b"),
      ("Series[Exp[x],{x,0,-1}]", "SeriesData[x, 0, {}, 0, 0, 1]"),
      (
        "Together[1/x+1/(x+1),Extension->Sqrt[2]]",
        "(1 + 2*x)/(x*(1 + x))",
      ),
      ("UnateQ[a&&b,1]", "True"),
      (
        "DiamondMatrix[-3,5]",
        "{{0, 0, 1, 0, 0}, {0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}, {0, 0, 1, 0, 0}}",
      ),
      ("SequenceCases[{1,2,3},{x_,y_},0]", "{}"),
      ("Resolve[Exists[x,x^-3==c],Reals]", "c < 0 || c > 0"),
      ("Resolve[Exists[x,x^2==c],Reals]", "c >= 0"),
      ("Resolve[Exists[x,1/x==c],Reals]", "c != 0"),
      ("Permute[{1,2,3},{1,2}]", "{1, 2, 3}"),
      (
        "Subsequences[{1,2,3,4},{2},{1,3}]",
        "{{1, 2}, {2, 3}, {3, 4}}",
      ),
      ("Subsequences[{1,2,3,4},{1,3},2]", "{{1}, {2}}"),
      (
        "Subsequences[{1,2,3,4},{2,4,2}]",
        "{{1, 2}, {2, 3}, {3, 4}, {1, 2, 3, 4}}",
      ),
      ("CoplanarPoints[{{0,0},{1,1},{2,3},{4,5}}]", "True"),
      (
        "RecurrenceTable[{a[n+1]==2a[n],a[1]==1},a,{n,0,3}]",
        "{1/2, 1, 2, 4}",
      ),
      (
        "RecurrenceTable[{a[n+1]==2a[n],a[1]==1},b,{n,1,3}]",
        "RecurrenceTable[{a[1 + n] == 2*a[n], a[1] == 1}, b, {n, 1, 3}]",
      ),
      ("Table[k,{k,1,2},{k,1,3}]", "{{1, 2, 3}, {1, 2, 3}}"),
      (
        "Integrate[x^3 Tan[3x+1],x]",
        "I/4*x^4 - (x^3*Log[1 + E^((2*I)*(1 + 3*x))])/3 + I/6*x^2*PolyLog[2, -E^((2*I)*(1 + 3*x))] - (x*PolyLog[3, -E^((2*I)*(1 + 3*x))])/18 - I/108*PolyLog[4, -E^((2*I)*(1 + 3*x))]",
      ),
      (
        "Integrate[x Tan[x],x]",
        "I/2*x^2 - x*Log[1 + E^((2*I)*x)] + I/2*PolyLog[2, -E^((2*I)*x)]",
      ),
      (
        "Integrate[x Cot[x],x]",
        "x*Log[1 - E^((2*I)*x)] - I/2*(x^2 + PolyLog[2, E^((2*I)*x)])",
      ),
      (
        "Integrate[x^2 Tan[x],x]",
        "I/3*x^3 - x^2*Log[1 + E^((2*I)*x)] + I*x*PolyLog[2, -E^((2*I)*x)] - PolyLog[3, -E^((2*I)*x)]/2",
      ),
      ("Simplify[x,y]", "x"),
      ("Simplify[x>0,{y}]", "x > 0"),
      (
        "FourierCosTransform[Exp[-t^2],t,w]",
        "1/(Sqrt[2]*E^(w^2/4))",
      ),
      (
        "DirichletConvolve[f[n]+n,1,n,m]",
        "DivisorSum[m, f[#1] + #1 & ]",
      ),
      ("DirichletConvolve[f[n],1,n,m]", "DivisorSum[m, f[#1] & ]"),
      ("DirichletConvolve[n,n,n,m]", "m*DivisorSigma[0, m]"),
      ("DirichletConvolve[EulerPhi[n],1,n,m]", "m"),
      (
        "DirichletConvolve[n+1,1,n,m]",
        "DivisorSigma[0, m] + DivisorSigma[1, m]",
      ),
      ("BooleanMaxterms[1,{a,b}]", " !a || b"),
      ("BooleanMaxterms[0,{a,b}]", " !a ||  !b"),
      ("BooleanMaxterms[5,{a,b}]", " !a || b"),
      ("BooleanMaxterms[-1,{a,b}]", "a || b"),
      ("BooleanMaxterms[{0,1},{a,b}]", " !a"),
      ("BooleanMaxterms[{{0,1}},{a,b}]", " !a || b"),
      (
        "BooleanMaxterms[{{0,1},{1,0}},{a,b}]",
        "( !a || b) && (a ||  !b)",
      ),
      ("BooleanMaxterms[{3},{a,b}]", "a || b"),
      (
        "BooleanMaxterms[{1,2},{a,b,c}]",
        "( !a ||  !b || c) && ( !a || b ||  !c)",
      ),
      ("BooleanMaxterms[{1,0,1},{a,b,c}]", " !a ||  !b"),
      (
        "BooleanMaxterms[2,3]",
        "BooleanFunction[BDD -> {3, 0, 2, 1, 1, 1, -3, 2, 1, -1}]",
      ),
      ("BooleanMinterms[1,{a,b}]", " !a && b"),
      ("BooleanMinterms[{{0,1}},{a,b}]", " !a && b"),
      (
        "BooleanMinterms[2,3]",
        "BooleanFunction[BDD -> {-3, 0, 1, 2, 1, 3, 1, 2, 1, -1}]",
      ),
      (
        "RotationTransform[Pi/2,{0,0,1},{1,0,0}]",
        "TransformationFunction[{{0, -1, 0, 1}, {1, 0, 0, -1}, {0, 0, 1, 0}, {0, 0, 0, 1}}]",
      ),
      (
        "RotationTransform[Pi/2,{0,0}]",
        "TransformationFunction[{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}]",
      ),
      (
        "RotationTransform[{{1,0},{0,1}}]",
        "TransformationFunction[{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}]",
      ),
      (
        "RotationTransform[{{1,0},{0,1}},{1,1}]",
        "TransformationFunction[{{0, -1, 2}, {1, 0, 0}, {0, 0, 1}}]",
      ),
      ("Discriminant[x^2+1,f[x]]", "(1 + x^2)^(-2)"),
      ("Discriminant[x^2+1,{x}]", "{-4}"),
      (
        "DiamondMatrix[2,5]",
        "{{0, 0, 1, 0, 0}, {0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}, {0, 0, 1, 0, 0}}",
      ),
      (
        "DiamondMatrix[1,5]",
        "{{0, 0, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 1, 1, 1, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 0, 0}}",
      ),
      ("DiamondMatrix[0,3]", "{{0, 0, 0}, {0, 1, 0}, {0, 0, 0}}"),
      (
        "DiamondMatrix[3,5]",
        "{{0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}}",
      ),
      (
        "DiamondMatrix[1,4]",
        "{{0, 0, 0, 0}, {0, 1, 1, 0}, {0, 1, 1, 0}, {0, 0, 0, 0}}",
      ),
      (
        "DiamondMatrix[{1,2},5]",
        "{{0, 0, 0, 0, 0}, {0, 0, 1, 0, 0}, {1, 1, 1, 1, 1}, {0, 0, 1, 0, 0}, {0, 0, 0, 0, 0}}",
      ),
      (
        "DiamondMatrix[1.5,5]",
        "{{0, 0, 1, 0, 0}, {0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}, {0, 0, 1, 0, 0}}",
      ),
      (
        "DiamondMatrix[-3,{5,3}]",
        "{{0, 1, 0}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {0, 1, 0}}",
      ),
      (
        "DiamondMatrix[-3,4]",
        "{{0, 1, 1, 0}, {1, 1, 1, 1}, {1, 1, 1, 1}, {0, 1, 1, 0}}",
      ),
      ("DiamondMatrix[-1]", "{{1}}"),
      (
        "DiskMatrix[-3,5]",
        "{{0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}}",
      ),
      (
        "DiskMatrix[1,5]",
        "{{0, 0, 0, 0, 0}, {0, 1, 1, 1, 0}, {0, 1, 1, 1, 0}, {0, 1, 1, 1, 0}, {0, 0, 0, 0, 0}}",
      ),
      (
        "DiskMatrix[{1,2},5]",
        "{{0, 0, 0, 0, 0}, {0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}, {0, 0, 0, 0, 0}}",
      ),
      (
        "BoxMatrix[-3,5]",
        "{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}",
      ),
      (
        "BoxMatrix[1,5]",
        "{{0, 0, 0, 0, 0}, {0, 1, 1, 1, 0}, {0, 1, 1, 1, 0}, {0, 1, 1, 1, 0}, {0, 0, 0, 0, 0}}",
      ),
      (
        "CrossMatrix[-3,5]",
        "{{0, 0, 1, 0, 0}, {0, 0, 1, 0, 0}, {1, 1, 1, 1, 1}, {0, 0, 1, 0, 0}, {0, 0, 1, 0, 0}}",
      ),
      (
        "CrossMatrix[1,5]",
        "{{0, 0, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 1, 1, 1, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 0, 0}}",
      ),
      ("Upsample[{1,2,3},2,2]", "{0, 1, 0, 2, 0, 3}"),
      ("Rational[a,0]", "Rational[a, 0]"),
      ("Rational[0,3]", "0"),
      ("Rational[2.5,3]", "Rational[2.5, 3]"),
      ("Rational[4,-6]", "-2/3"),
      ("Rational[I,2]", "Rational[I, 2]"),
      ("Subsequences[{1,2,3,4},{1,2},3]", "{{1}, {2}, {3}}"),
      ("Subsequences[{1,2,3,4},{2},{1,3,2}]", "{{1, 2}, {3, 4}}"),
      ("Subsequences[{1,2,3,4},{2},{-2,-1}]", "{{2, 3}, {3, 4}}"),
      ("Subsequences[{1,2,3,4},All,2]", "{{}, {1}}"),
      ("Subsequences[{1,2,3,4},{2},{3}]", "{{3, 4}}"),
      ("Subsequences[{1,2,3,4},{2},-1]", "{{3, 4}}"),
      ("DivideSides[x==1,2]", "x/2 == 1/2"),
      (r#"StringTakeDrop["abcdef",{2,4}]"#, "{bcd, aef}"),
      (r#"StringTakeDrop["abcdef",-2]"#, "{ef, abcd}"),
      (r#"StringTakeDrop[{"abc","de"},2]"#, "{{ab, c}, {de, }}"),
      ("Sum[k,{k,1,3},{k,1,4}]", "30"),
      (
        "RecurrenceTable[{a[n+1]==2a[n],a[2]==1},a,{n,0,3}]",
        "{1/4, 1/2, 1, 2}",
      ),
      (
        "RecurrenceTable[{a[n+2]==a[n+1]+a[n],a[1]==1,a[2]==1},a,{n,-1,3}]",
        "{1, 0, 1, 1, 2}",
      ),
      (
        "RecurrenceTable[{a[n+1]==2a[n],a[1]==x},a,{n,1,3}]",
        "{x, 2*x, 4*x}",
      ),
      ("Resolve[Exists[x,x^-2==c],Reals]", "c > 0"),
      ("Resolve[Exists[x,x^-2==c]]", "c != 0"),
      ("Resolve[Exists[x,1/x==c]]", "c != 0"),
      ("Resolve[Exists[x,x^3==c],Reals]", "True"),
      ("Resolve[Exists[x,1/(x-1)==c],Reals]", "c != 0"),
      (
        "Resolve[Exists[x,1/(x^2+1)==c],Reals]",
        "Inequality[0, Less, c, LessEqual, 1]",
      ),
      (
        "Integrate[x^2 Tan[2x],x]",
        "I/3*x^3 - (x^2*Log[1 + E^((4*I)*x)])/2 + I/4*x*PolyLog[2, -E^((4*I)*x)] - PolyLog[3, -E^((4*I)*x)]/16",
      ),
      (
        "Integrate[x^2 Tan[a x],x]",
        "I/3*x^3 - (x^2*Log[1 + E^((2*I)*a*x)])/a + (I*x*PolyLog[2, -E^((2*I)*a*x)])/a^2 - PolyLog[3, -E^((2*I)*a*x)]/(2*a^3)",
      ),
      (
        "Integrate[x^3 Tan[x],x]",
        "I/4*x^4 - x^3*Log[1 + E^((2*I)*x)] + (3*I)/2*x^2*PolyLog[2, -E^((2*I)*x)] - (3*x*PolyLog[3, -E^((2*I)*x)])/2 - (3*I)/4*PolyLog[4, -E^((2*I)*x)]",
      ),
      (
        "Integrate[x Tan[3x+1],x]",
        "I/2*x^2 - (x*Log[1 + E^((2*I)*(1 + 3*x))])/3 + I/18*PolyLog[2, -E^((2*I)*(1 + 3*x))]",
      ),
      (
        "Integrate[x^2 Tanh[x],x]",
        "x^3/3 + x^2*Log[1 + E^(-2*x)] - x*PolyLog[2, -E^(-2*x)] - PolyLog[3, -E^(-2*x)]/2",
      ),
      (
        "Integrate[x^2 Coth[x],x]",
        "-1/3*x^3 + x^2*Log[1 - E^(2*x)] + x*PolyLog[2, E^(2*x)] - PolyLog[3, E^(2*x)]/2",
      ),
      (
        "Integrate[x Tan[a x+b],x]",
        "I/2*x^2 - (x*Log[1 + E^((2*I)*(b + a*x))])/a + (I/2*PolyLog[2, -E^((2*I)*(b + a*x))])/a^2",
      ),
      (
        "Integrate[x Tan[2-x],x]",
        "I/2*x^2 + x*Log[1 + E^((2*I)*(2 - x))] + I/2*PolyLog[2, -E^((2*I)*(2 - x))]",
      ),
      (
        "Integrate[x Coth[2x+1],x]",
        "-1/2*x^2 + (x*Log[1 - E^(2 + 4*x)])/2 + PolyLog[2, E^(2 + 4*x)]/8",
      ),
      (
        "Integrate[x^2 Coth[2x+1],x]",
        "-1/3*x^3 + (x^2*Log[1 - E^(2 + 4*x)])/2 + (x*PolyLog[2, E^(2 + 4*x)])/4 - PolyLog[3, E^(2 + 4*x)]/16",
      ),
      (
        "Integrate[x^3 Coth[x+b],x]",
        "-1/4*x^4 + x^3*Log[1 - E^(2*b + 2*x)] + (3*x^2*PolyLog[2, E^(2*b + 2*x)])/2 - (3*x*PolyLog[3, E^(2*b + 2*x)])/2 + (3*PolyLog[4, E^(2*b + 2*x)])/4",
      ),
      (
        "Integrate[x^2 Coth[2x],x]",
        "-1/3*x^3 + (x^2*Log[1 - E^(4*x)])/2 + (x*PolyLog[2, E^(4*x)])/4 - PolyLog[3, E^(4*x)]/16",
      ),
      (
        "Integrate[x^3 Coth[2x],x]",
        "-1/4*x^4 + (x^3*Log[1 - E^(4*x)])/2 + (3*x^2*PolyLog[2, E^(4*x)])/8 - (3*x*PolyLog[3, E^(4*x)])/16 + (3*PolyLog[4, E^(4*x)])/64",
      ),
      (
        "Integrate[x Tan[I x+1],x]",
        "I/2*x^2 + I*x*Log[1 + E^((2*I)*(1 + I*x))] - I/2*PolyLog[2, -E^((2*I)*(1 + I*x))]",
      ),
      (
        "Integrate[x^4 Tan[2x],x]",
        "I/5*x^5 - (x^4*Log[1 + E^((4*I)*x)])/2 + I/2*x^3*PolyLog[2, -E^((4*I)*x)] - (3*x^2*PolyLog[3, -E^((4*I)*x)])/8 - (3*I)/16*x*PolyLog[4, -E^((4*I)*x)] + (3*PolyLog[5, -E^((4*I)*x)])/64",
      ),
      ("Resolve[Exists[x,x/(x+1)==c],Reals]", "-1 + c != 0"),
      (
        "Resolve[Exists[x,Sin[x]==c],Reals]",
        "Inequality[-1, LessEqual, c, LessEqual, 1]",
      ),
      ("Resolve[Exists[x,Exp[x]==c],Reals]", "c > 0"),
      ("Resolve[Exists[x,x^3+x==c]]", "True"),
      ("Resolve[Exists[x,x/(x+1)==c]]", "-1 + c != 0"),
      ("FunctionRange[x^-3,x,c]", "c < 0 || c > 0"),
      ("FunctionRange[x^-4,x,c]", "c > 0"),
      ("Sum[k,{k,1,3},{k,1,k}]", "10"),
      ("Product[k,{k,1,3},{k,1,2}]", "8"),
      ("Sum[k,{k,n},{k,n}]", "(n^2*(1 + n))/2"),
      ("Subsequences[{1,2,3,4},{2},{0}]", "{}"),
      (
        "Subsequences[{1,2,3,4},{2},All]",
        "{{1, 2}, {2, 3}, {3, 4}}",
      ),
      (
        "Subsequences[{1,2,3,4},{2},{3,1,-1}]",
        "{{3, 4}, {2, 3}, {1, 2}}",
      ),
      ("BooleanMaxterms[{{3,2}},{a,b}]", "a ||  !b"),
      ("BooleanMaxterms[{{1,-1}},{a,b}]", "a || b"),
      (
        "DiskMatrix[-3,4]",
        "{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}",
      ),
      (
        "DiskMatrix[{-1,1},5]",
        "{{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 1, 1, 1, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}}",
      ),
      (
        "DiskMatrix[-3,{5,3}]",
        "{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}}",
      ),
      (
        "BoxMatrix[{-1,1},5]",
        "{{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 1, 1, 1, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}}",
      ),
      (
        "DiamondMatrix[{-1,1},5]",
        "{{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 1, 1, 1, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}}",
      ),
      ("Reduce[y==a+a^4,y]", "y == a + a^4"),
      ("Reduce[y==2a+2a^3,y]", "y == 2*(a + a^3)"),
      ("Reduce[y==a^3-a,y]", "y == a*(-1 + a^2)"),
      (
        "Mean[MixtureDistribution[{a,b},{NormalDistribution[m,1],NormalDistribution[n,1]}]]",
        "(a*m + b*n)/(a + b)",
      ),
      (
        "Mean[MixtureDistribution[{2,2},{NormalDistribution[m,1],NormalDistribution[8,1]}]]",
        "(16 + 2*m)/4",
      ),
      (
        "Mean[MixtureDistribution[{1,2},{ExponentialDistribution[2],NormalDistribution[1,1]}]]",
        "5/6",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      "CircleThrough[{{0,0},{1,0},{0,1},{0,1}}]",
      "CircleThrough[{{0, 0}, {1, 0}, {0, 1}, {0, 1}}]",
      &[
        "CircleThrough::indep: CircleThrough does not exist for {{0, 0}, {1, 0}, {0, 1}, {0, 1}}.",
      ],
    );
    reports(
      "(2 I)>=Infinity",
      "2*I >= Infinity",
      &["GreaterEqual::nord: Invalid comparison with 2 I attempted."],
    );
    reports(
      "I<Infinity",
      "I < Infinity",
      &["Less::nord: Invalid comparison with I attempted."],
    );
    reports(
      "I<x",
      "I < x",
      &["Less::nord: Invalid comparison with I attempted."],
    );
    reports(
      "x>=2 I",
      "x >= 2*I",
      &["GreaterEqual::nord: Invalid comparison with 2 I attempted."],
    );
    reports(
      "Infinity>=2 I",
      "Infinity >= 2*I",
      &["GreaterEqual::nord: Invalid comparison with 2 I attempted."],
    );
    reports(
      "Integrate[x,2x]",
      "Integrate[x, 2*x]",
      &["Integrate::ilim: Invalid integration variable or limit(s) in 2 x."],
    );
    reports(
      "Integrate[x,a+b]",
      "Integrate[x, a + b]",
      &["Integrate::ilim: Invalid integration variable or limit(s) in a + b."],
    );
    reports(
      "Integrate[x,2]",
      "Integrate[x, 2]",
      &["Integrate::ilim: Invalid integration variable or limit(s) in 2."],
    );
    reports(
      r#"Integrate[x,"y"]"#,
      "Integrate[x, y]",
      &["Integrate::ilim: Invalid integration variable or limit(s) in y."],
    );
    reports(
      "BernsteinBasis[-1,3,1.]",
      "BernsteinBasis[-1, 3, 1.]",
      &[
        "BernsteinBasis::intnm: Non-negative machine-sized integer expected at position 1 in BernsteinBasis[-1, 3, 1.].",
      ],
    );
    reports(
      "BernsteinBasis[3,-1,1.]",
      "BernsteinBasis[3, -1, 1.]",
      &[
        "BernsteinBasis::intnm: Non-negative machine-sized integer expected at position 2 in BernsteinBasis[3, -1, 1.].",
      ],
    );
    reports(
      "BernsteinBasis[3,4,1.]",
      "BernsteinBasis[3, 4, 1.]",
      &[
        "BernsteinBasis::invidx2: Index 4 should be a machine-sized integer between 0 and 3.",
      ],
    );
    reports(
      "Coefficient[a x^2+3y,3]",
      "Coefficient[a*x^2 + 3*y, 3]",
      &["Coefficient::ivar: 3 is not a valid variable."],
    );
    reports(
      "Coefficient[x^2+2 x+7,2]",
      "Coefficient[7 + 2*x + x^2, 2]",
      &["Coefficient::ivar: 2 is not a valid variable."],
    );
    reports(
      "x<I",
      "x < I",
      &["Less::nord: Invalid comparison with I attempted."],
    );
    reports(
      "x<=I",
      "x <= I",
      &["LessEqual::nord: Invalid comparison with I attempted."],
    );
    reports(
      "x>I",
      "x > I",
      &["Greater::nord: Invalid comparison with I attempted."],
    );
    reports(
      "x<2 I",
      "x < 2*I",
      &["Less::nord: Invalid comparison with 2 I attempted."],
    );
    reports(
      "x>2 I",
      "x > 2*I",
      &["Greater::nord: Invalid comparison with 2 I attempted."],
    );
    reports(
      "f[x]<I",
      "f[x] < I",
      &["Less::nord: Invalid comparison with I attempted."],
    );
    reports(
      "I>x",
      "I > x",
      &["Greater::nord: Invalid comparison with I attempted."],
    );
    reports(
      "I<=x",
      "I <= x",
      &["LessEqual::nord: Invalid comparison with I attempted."],
    );
    reports(
      "x<1+I",
      "x < 1 + I",
      &["Less::nord: Invalid comparison with 1 + I attempted."],
    );
    reports(
      "a+b<I",
      "a + b < I",
      &["Less::nord: Invalid comparison with I attempted."],
    );
    reports(
      r#""a"<I"#,
      "a < I",
      &["Less::nord: Invalid comparison with I attempted."],
    );
    reports(
      "Integrate[x,Sin[x]]",
      "Integrate[x, Sin[x]]",
      &["Integrate::ivar: Sin[x] is not a valid variable."],
    );
    reports(
      "Integrate[x,Log[y]]",
      "Integrate[x, Log[y]]",
      &["Integrate::ivar: Log[y] is not a valid variable."],
    );
    reports(
      "Integrate[x,Sqrt[y]]",
      "Integrate[x, Sqrt[y]]",
      &[
        "Integrate::ilim: Invalid integration variable or limit(s) in Sqrt[y].",
      ],
    );
    reports(
      "Integrate[x,{Sin[x],0,1}]",
      "Integrate[x, {Sin[x], 0, 1}]",
      &["Integrate::ivar: Sin[x] is not a valid variable."],
    );
    reports(
      "Integrate[x,Gamma[y]]",
      "Integrate[x, Gamma[y]]",
      &["Integrate::ivar: Gamma[y] is not a valid variable."],
    );
    reports(
      "DiscreteAsymptotic[n!,n->Infinity,SeriesTermGoal->0]",
      "DiscreteAsymptotic[n!, n -> Infinity, SeriesTermGoal -> 0]",
      &[
        "DiscreteAsymptotic::aord: Approximation order specification 0 should be a positive integer.",
      ],
    );
    reports(
      "Asymptotic[Exp[x],x->0,SeriesTermGoal->0]",
      "Asymptotic[E^x, x -> 0, SeriesTermGoal -> 0]",
      &[
        "Asymptotic::aord: Approximation order specification 0 should be a positive integer or Infinity.",
      ],
    );
    reports(
      "Asymptotic[Exp[x],x->0,SeriesTermGoal->-2]",
      "Asymptotic[E^x, x -> 0, SeriesTermGoal -> -2]",
      &[
        "Asymptotic::aord: Approximation order specification -2 should be a positive integer or Infinity.",
      ],
    );
    reports(
      "ArcTanh[-2.0,-2.0]",
      "ArcTanh[-2., -2.]",
      &[
        "ArcTanh::argx: ArcTanh called with 2 arguments; 1 argument is expected.",
      ],
    );
    reports(
      "RotationTransform[Pi/2,{0,0},{1,0}]",
      "RotationTransform[Pi/2, {0, 0}, {1, 0}]",
      &["RotationTransform::v3d: {0, 0} is not a vector of length 3."],
    );
    reports(
      "N[Pi,2,3]",
      "N[Pi, 2, 3]",
      &["N::argt: N called with 3 arguments; 1 or 2 arguments are expected."],
    );
    reports(
      "DivideSides[a x==b,0]",
      "DivideSides[a*x == b, 0]",
      &[
        "DivideSides::arg2: Cannot divide sides of an equation or an inequality by 0.",
      ],
    );
    reports(
      r#"NumericArray[{a,b},"Real32"]"#,
      "NumericArray[{a, b}, Real32]",
      &[
        r#"NumericArray::nconvsa: The argument {a, b} cannot be automatically converted to a NumericArray of type Real32. Try using one of the following conversion methods: "Round", "ClipAndCoerce" or "ClipAndRound"."#,
      ],
    );
    reports(
      "Series[Exp[x],{x,0,a}]",
      "Series[E^x, {x, 0, a}]",
      &[
        "Series::serlim: Series order specification a is not a machine-sized integer.",
      ],
    );
    reports(
      "Discriminant[x^2+1,x->1]",
      "Discriminant[1 + x^2, x -> 1]",
      &["Discriminant::ivar: x -> 1 is not a valid variable."],
    );
    reports(
      "Upsample[{1,2,3},2,5]",
      "Upsample[{1, 2, 3}, 2, 5]",
      &[
        "Upsample::phase: 5 is not a positive machine integer not larger than a corresponding factor or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Upsample[{1,2,3},2,0]",
      "Upsample[{1, 2, 3}, 2, 0]",
      &[
        "Upsample::phase: 0 is not a positive machine integer not larger than a corresponding factor or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "ArrayDot[{1,2},{3,4},5]",
      "ArrayDot[{1, 2}, {3, 4}, 5]",
      &["ArrayDot::kspec: 5 is larger than the depth of array {1, 2}."],
    );
    reports(
      r#"StringTakeDrop["abc",5]"#,
      "StringTakeDrop[abc, 5]",
      &["StringTakeDrop::take: Cannot take positions 1 through 5 in abc."],
    );
    reports(
      r#"StringTakeDrop["abc",{2,7}]"#,
      "StringTakeDrop[abc, {2, 7}]",
      &["StringTakeDrop::take: Cannot take positions 2 through 7 in abc."],
    );
    reports(
      "Permute[{1,2,3},Cycles[{{1,5}}]]",
      "Permute[{1, 2, 3}, Cycles[{{1, 5}}]]",
      &[
        "Permute::lowlen: Required length 3 is smaller than maximum 5 of support of Cycles[{{1, 5}}].",
      ],
    );
    reports(
      "f[1,,2]",
      "f[1, Null, 2]",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
    reports(
      "{1,,2}",
      "{1, Null, 2}",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
    reports(
      "TuttePolynomial[{1,2},{x,y}]",
      "TuttePolynomial[{1, 2}, {x, y}]",
      &[
        "TuttePolynomial::graph: A graph object is expected at position 1 in TuttePolynomial[{1, 2}, {x, y}].",
      ],
    );
    reports(
      "Interpolation[{1,2,3}][2.5]",
      "2.5",
      &[
        "Interpolation::inhr: Requested order is too high; order has been reduced to {2}.",
      ],
    );
    reports(
      "RecurrenceTable[{a[n+1]==2a[n]},a,{n,1,3}]",
      "RecurrenceTable[{a[1 + n] == 2*a[n]}, a, {n, 1, 3}]",
      &[
        "RecurrenceTable::rtnc: The number of constraints or initial conditions given, 0, should be the same as the total order of the system, 1.",
      ],
    );
    reports(
      "Simplify[a,1]",
      "a",
      &["Simplify::bass: 1 is not a well-formed assumption."],
    );
    reports(
      "f[,]",
      "f[Null, Null]",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
    reports(
      "f[,1]",
      "f[Null, 1]",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
    reports(
      "f[1,]",
      "f[1, Null]",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
    reports(
      "{1,2,}",
      "{1, 2, Null}",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
    reports(
      "{,}",
      "{Null, Null}",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
    reports(
      "<|a->1,|>",
      "Association[a -> 1, Null]",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
    reports(
      "f[x][,1]",
      "f[x][Null, 1]",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
    reports(
      "{1,,2,,3}",
      "{1, Null, 2, Null, 3}",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
    reports(
      "RotationTransform[Pi/2,{1,0,0},{1,0}]",
      "RotationTransform[Pi/2, {1, 0, 0}, {1, 0}]",
      &[
        "RotationTransform::idim: {1, 0, 0} and {1, 0} must have the same length.",
      ],
    );
    reports(
      "RotationTransform[Pi/2,{0,0},{1,0,0}]",
      "RotationTransform[Pi/2, {0, 0}, {1, 0, 0}]",
      &[
        "RotationTransform::idim: {0, 0} and {1, 0, 0} must have the same length.",
      ],
    );
    reports(
      "RotationTransform[Pi/2,{0,0,0}]",
      "RotationTransform[Pi/2, {0, 0, 0}]",
      &[
        "RotationTransform::idir: Direction vector {0, 0, 0} has zero magnitude.",
      ],
    );
    reports(
      "RotationTransform[Pi/2,3]",
      "RotationTransform[Pi/2, 3]",
      &[
        "RotationTransform::inpf2: 3 is not a vector or a list of two vectors.",
      ],
    );
    reports(
      "RotationTransform[{{1,0},{0,0}}]",
      "RotationTransform[{{1, 0}, {0, 0}}]",
      &["RotationTransform::idir: Direction vector {0, 0} has zero magnitude."],
    );
    reports(
      "NumericArray[{a,b}]",
      "NumericArray[{a, b}]",
      &[
        "NumericArray::nata: Elements in {a, b} are inconsistent with all supported types.",
      ],
    );
    reports(
      r#"NumericArray[{1,2},"Foo"]"#,
      "NumericArray[{1, 2}, Foo]",
      &[
        "NumericArray::natype: Type Foo is not one of the supported array types {Integer8, UnsignedInteger8, Integer16, UnsignedInteger16, Integer32, UnsignedInteger32, Integer64, UnsignedInteger64, Real32, Real64, ComplexReal32, ComplexReal64, Real16, Automatic}.",
      ],
    );
    reports(
      r#"NumericArray[{1.5,2},"Integer8"]"#,
      "NumericArray[{1.5, 2}, Integer8]",
      &[
        r#"NumericArray::nconvsa: The argument {1.5, 2} cannot be automatically converted to a NumericArray of type Integer8. Try using one of the following conversion methods: "Round", "ClipAndCoerce" or "ClipAndRound"."#,
      ],
    );
    reports(
      r#"NumericArray[{300,2},"Integer8"]"#,
      "NumericArray[{300, 2}, Integer8]",
      &[
        r#"NumericArray::nconvsa: The argument {300, 2} cannot be automatically converted to a NumericArray of type Integer8. Try using one of the following conversion methods: "Round", "ClipAndCoerce" or "ClipAndRound"."#,
      ],
    );
    reports(
      r#"NumericArray[{1,{2,3}},"Real32"]"#,
      "NumericArray[{1, {2, 3}}, Real32]",
      &[
        "NumericArray::lend: The argument at position 1 in NumericArray[{1, {2, 3}}, Real32] should be a list of data.",
      ],
    );
    reports(
      r#"NumericArray[5,"Real32"]"#,
      "NumericArray[5, Real32]",
      &[
        "NumericArray::lend: The argument at position 1 in NumericArray[5, Real32] should be a list of data.",
      ],
    );
    reports(
      "Discriminant[x^2+1,2]",
      "Discriminant[1 + x^2, 2]",
      &["Discriminant::ivar: 2 is not a valid variable."],
    );
    reports(
      "Resultant[x^2+1,x-1,x->1]",
      "Resultant[1 + x^2, -1 + x, x -> 1]",
      &["Resultant::ivar: x -> 1 is not a valid variable."],
    );
    reports(
      "Resultant[x^2+1,x-1,2]",
      "Resultant[1 + x^2, -1 + x, 2]",
      &["Resultant::ivar: 2 is not a valid variable."],
    );
    reports(
      "Upsample[{1,2,3},2,1.5]",
      "Upsample[{1, 2, 3}, 2, 1.5]",
      &[
        "Upsample::phase: 1.5 is not a positive machine integer not larger than a corresponding factor or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Upsample[{1,2,3},0]",
      "Upsample[{1, 2, 3}, 0]",
      &[
        "Upsample::factor: 0 is not a positive machine integer or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Upsample[{1,2,3},-1]",
      "Upsample[{1, 2, 3}, -1]",
      &[
        "Upsample::factor: -1 is not a positive machine integer or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Upsample[{1,2,3},a]",
      "Upsample[{1, 2, 3}, a]",
      &[
        "Upsample::factor: a is not a positive machine integer or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Upsample[{1,2,3},2,a]",
      "Upsample[{1, 2, 3}, 2, a]",
      &[
        "Upsample::phase: a is not a positive machine integer not larger than a corresponding factor or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Downsample[{1,2,3},2,5]",
      "Downsample[{1, 2, 3}, 2, 5]",
      &[
        "Downsample::phase: 5 is not a positive machine integer not larger than a corresponding factor or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Downsample[{1,2,3},2,0]",
      "Downsample[{1, 2, 3}, 2, 0]",
      &[
        "Downsample::phase: 0 is not a positive machine integer not larger than a corresponding factor or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "Downsample[{1,2,3},0]",
      "Downsample[{1, 2, 3}, 0]",
      &[
        "Downsample::factor: 0 is not a positive machine integer or a vector of such numbers of length 1.",
      ],
    );
    reports(
      "DivideSides[x==1,0]",
      "DivideSides[x == 1, 0]",
      &[
        "DivideSides::arg2: Cannot divide sides of an equation or an inequality by 0.",
      ],
    );
    reports(
      "DivideSides[x<1,0]",
      "DivideSides[x < 1, 0]",
      &[
        "DivideSides::arg2: Cannot divide sides of an equation or an inequality by 0.",
      ],
    );
    reports(
      "MultiplySides[x==1,0]",
      "MultiplySides[x == 1, 0]",
      &[
        "MultiplySides::arg2: Cannot multiply sides of an equation or an inequality by 0.",
      ],
    );
    reports(
      "MultiplySides[x<1,0]",
      "MultiplySides[x < 1, 0]",
      &[
        "MultiplySides::arg2: Cannot multiply sides of an equation or an inequality by 0.",
      ],
    );
    reports(
      r#"StringTakeDrop["abc",-5]"#,
      "StringTakeDrop[abc, -5]",
      &["StringTakeDrop::take: Cannot take positions -5 through -1 in abc."],
    );
    reports(
      r#"StringTakeDrop["abc",{5}]"#,
      "StringTakeDrop[abc, {5}]",
      &["StringTakeDrop::take: Cannot take positions 5 through 5 in abc."],
    );
    reports(
      r#"StringTakeDrop["abc",a]"#,
      "StringTakeDrop[abc, a]",
      &[
        "StringTakeDrop::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in StringTakeDrop[abc, a].",
      ],
    );
    reports(
      "StringTakeDrop[5,2]",
      "StringTakeDrop[5, 2]",
      &[
        "StringTakeDrop::strse: A string or list of strings is expected at position 1 in StringTakeDrop[5, 2].",
      ],
    );
    reports(
      "RecurrenceTable[{a[n+2]==a[n+1]+a[n],a[1]==1},a,{n,1,3}]",
      "{1}",
      &[
        "RecurrenceTable::rtnc: The number of constraints or initial conditions given, 1, should be the same as the total order of the system, 2.",
      ],
    );
    reports(
      "RecurrenceTable[{a[n+1]==2a[n],a[1]==1,a[2]==2},a,{n,1,3}]",
      "{1, 2, 4}",
      &[
        "RecurrenceTable::rtnc: The number of constraints or initial conditions given, 2, should be the same as the total order of the system, 1.",
      ],
    );
    reports(
      "RecurrenceTable[a[n+1]==2a[n],a,{n,1,3}]",
      "RecurrenceTable[a[1 + n] == 2*a[n], a, {n, 1, 3}]",
      &[
        "RecurrenceTable::rtnc: The number of constraints or initial conditions given, 0, should be the same as the total order of the system, 1.",
      ],
    );
    reports(
      "Subsequences[{1,2,3,4},{2},{1,9}]",
      "Subsequences[{1, 2, 3, 4}, {2}, {1, 9}]",
      &[
        "Subsequences::take: Not all elements were found when attempting to take the sequence {1, 9, 1} from Subsequences[{1, 2, 3, 4}, {2}], which has length 3.",
      ],
    );
    reports(
      "Subsequences[{1,2,3,4},{2},{9}]",
      "Subsequences[{1, 2, 3, 4}, {2}, {9}]",
      &[
        "Subsequences::take: Not all elements were found when attempting to take the sequence {9, 9, 1} from Subsequences[{1, 2, 3, 4}, {2}], which has length 3.",
      ],
    );
    reports(
      "Subsequences[{1,2,3,4},{2},9]",
      "Subsequences[{1, 2, 3, 4}, {2}, 9]",
      &[
        "Subsequences::take: Not all elements were found when attempting to take the sequence {1, 9, 1} from Subsequences[{1, 2, 3, 4}, {2}], which has length 3.",
      ],
    );
    reports(
      "Subsequences[{1,2,3,4},{2},a]",
      "Subsequences[{1, 2, 3, 4}, {2}, a]",
      &[
        "Subsequences::seq: Position 3 of Subsequences[{1, 2, 3, 4}, {2}, a] must be All, None, m, {m}, {m, n} or {m, n, s}, where m and n are integers and s is a nonzero integer.",
      ],
    );
    reports(
      "<|,|>",
      "Association[Null, Null]",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
    reports(
      "<|a->1,,b->2|>",
      "Association[a -> 1, Null, b -> 2]",
      &[
        "Syntax::com: Warning: comma encountered with no adjacent expression. The expression will be treated as Null. .",
      ],
    );
  }

  /// The end of the range of `NDSolve` and `RecurrenceTable` may be a
  /// symbol. Regression: `{t, end}` was read as a list of two variables and
  /// the functions of one variable reported with `::dvlen`.
  #[test]
  fn ranges_with_a_symbolic_end_are_not_lists_of_variables() {
    for (input, expected) in [
      (
        "end = 1; Round[p[1] /. First[NDSolve[{p'[t] == q[t], \
         q'[t] == 0, p[0] == 1, q[0] == 2}, {p, q}, {t, end}]], 0.001]",
        "3.",
      ),
      (
        "end = 4; RecurrenceTable[{a[n + 1] == 2 a[n], a[1] == 1}, a, \
         {n, end}]",
        "{1, 2, 4, 8}",
      ),
    ] {
      clear_state();
      let result = interpret_with_stdout(input).unwrap();
      assert_eq!(result.result, expected, "{input}");
      assert!(result.warnings.is_empty(), "{:?}", result.warnings);
    }
  }

  // Mutations of seed 10.
  #[test]
  fn seed_10_mutations() {
    for (input, expected) in [
      (
        "ListFourierSequenceTransform[{1,2,3},2]",
        "1 + 2/E^(2*I) + 3/E^(4*I)",
      ),
      ("Roots[1/x-4==0,x]", "x == 1/4"),
      ("Roots[1/x-x==0,x]", "x == 1 || x == -1"),
      ("Blend[{Hue[1/3],Hue[1/2]},1/3]", "Hue[7/18, 1, 1]"),
      ("Blend[{Red,Blue},0.5,RGBColor]", "RGBColor[0.5, 0., 0.5]"),
      ("Table[x,1+2]", "{x, x, x}"),
      ("Sum[n,2]", "Sum[n, 2]"),
      ("Total[{},{-3}]", "0"),
      ("Total[{},{2},{}]", "0"),
      ("Total[{1,2},{1},{}]", "3"),
      (
        r#"BooleanConvert[1/x||b,"IMPLIES"]"#,
        "Implies[ !x^(-1), b]",
      ),
      (r#"BooleanConvert[a||b,"IMPLIES"]"#, "Implies[ !a, b]"),
      (r#"BooleanConvert[x^2||b,"IMPLIES"]"#, "Implies[ !x^2, b]"),
      ("ZTransform[z,n,a^n]", "(a^n*z)/(-1 + a^n)"),
      ("ZTransform[z,n,w^2]", "(w^2*z)/(-1 + w^2)"),
      (
        "Derivative[0,1,{}][f][x,y]",
        "Derivative[0, 1, {}][f][x, y]",
      ),
      (
        "Derivative[1,0,2][Function[{a,b},a^2+b]][3,4]",
        "Derivative[1, 0, 2][Function[{a, b}, a^2 + b]][3, 4]",
      ),
      (
        "EigenvectorCentrality[Graph[{1->2,2->12,3->2},{1->2,2->12,3->2}]]",
        "{0., 0., 0., 0., 0., 0., 0.}",
      ),
      (
        "DirichletConvolve[f[n]+n,3,n,m]",
        "DirichletConvolve[3, f[n], n, m] + 3*DivisorSigma[1, m]",
      ),
      (
        "DirichletConvolve[f[n],3,n,m]",
        "DirichletConvolve[f[n], 3, n, m]",
      ),
      (
        "DirichletConvolve[f[n]+n,1,n,m]",
        "DivisorSum[m, f[#1] + #1 & ]",
      ),
      ("CForm[Pi,Pi]", "CForm[Pi, Pi]"),
      ("TeXForm[Pi,Pi]", "TeXForm[Pi, Pi]"),
      ("FortranForm[Pi,Pi]", "FortranForm[Pi, Pi]"),
      ("InputForm[Pi,Pi]", "InputForm[Pi, Pi]"),
      ("MathMLForm[Pi,Pi]", "MathMLForm[Pi, Pi]"),
      ("OutputForm[Pi,Pi]", "OutputForm[Pi, Pi]"),
      ("Variables[{2->1,4->3}]", "{}"),
      ("Variables[{a->b,c}]", "{c}"),
      ("Variables[a->b]", "{}"),
      ("Round[10^13 Erf[1,2.]]", "1526214720692"),
      (
        r#"LetterCounts["Alabama",IgnoreCase->True]["a","a"]"#,
        "<|a -> 4, m -> 1, b -> 1, l -> 1|>[a, a]",
      ),
      (r#"<|"a"->1|>["a","b"]"#, "<|a -> 1|>[a, b]"),
      (r#"<|"a"-><|"b"->2|>|>["a","b"]"#, "2"),
      (r#"<|"a"-><|"b"->2|>|>["a","c"]"#, "Missing[KeyAbsent, c]"),
      (r#"<|"a"->{1,2}|>["a",1]"#, "<|a -> {1, 2}|>[a, 1]"),
      (r#"<|"a"->f|>["a",1]"#, "<|a -> f|>[a, 1]"),
      (r#"<|"a"->1|>["z","b"]"#, "Missing[KeyAbsent, z]"),
      (
        "HypergeometricPFQ[{1,2},{3},z]",
        "(-2*(z + Log[1 - z]))/z^2",
      ),
      ("Roots[1/x==4,x]", "x == 1/4"),
      (
        "Blend[{Red,Blue},0.5,Hue]",
        "Hue[0.3333333333333333, 1., 1.]",
      ),
      (
        "Blend[{Red,Blue},0.5,CMYKColor]",
        "CMYKColor[0.5, 1., 0.5, 0.]",
      ),
      ("Blend[{Red,Blue},0.5,GrayLevel]", "GrayLevel[0.2065]"),
      (
        "Blend[{Hue[0.1],Hue[0.5]},0.5,RGBColor]",
        "RGBColor[0.5, 0.8, 0.5]",
      ),
      (
        "Blend[{Hue[0.1],Hue[0.5]},0.5]",
        "Hue[0.30000000000000004, 1., 1.]",
      ),
      (
        "Integrate[x,{x,0,SeriesData[x,0,{1},1,5,1]}]",
        "SeriesData[x, 0, {1/2}, 2, 6, 1]",
      ),
      (r#"BooleanConvert[b||a,"IMPLIES"]"#, "Implies[ !b, a]"),
      (
        r#"BooleanConvert[x^2||b||a,"IMPLIES"]"#,
        "Implies[ !x^2, Implies[ !b, a]]",
      ),
      (r#"BooleanConvert[f[1]||b,"IMPLIES"]"#, "Implies[ !f[1], b]"),
      (r#"BooleanConvert[x^2&&b,"IMPLIES"]"#, " !Implies[x^2,  !b]"),
      (r#"BooleanConvert[z&&x^2||b,"OR"]"#, "b ||  !( !x^2 ||  !z)"),
      (
        "DirichletConvolve[f[n],n+1,n,m]",
        "DirichletConvolve[f[n], n, n, m] + DivisorSum[m, f[#1] & ]",
      ),
      (
        "DirichletConvolve[f[n],2n,n,m]",
        "2*DirichletConvolve[f[n], n, n, m]",
      ),
      (
        "DirichletConvolve[2f[n],n,n,m]",
        "2*DirichletConvolve[f[n], n, n, m]",
      ),
      (
        "DirichletConvolve[2f[n],1,n,m]",
        "DivisorSum[m, 2*f[#1] & ]",
      ),
      ("DirichletConvolve[1,f[n],n,m]", "DivisorSum[m, f[#1] & ]"),
      (
        "DirichletConvolve[3,f[n],n,m]",
        "DirichletConvolve[3, f[n], n, m]",
      ),
      (
        "DirichletConvolve[f[n]+g[n],1,n,m]",
        "DivisorSum[m, f[#1] + g[#1] & ]",
      ),
      (
        "DirichletConvolve[f[n]+g[n],3,n,m]",
        "DirichletConvolve[3, f[n], n, m] + DirichletConvolve[3, g[n], n, m]",
      ),
      (
        "DirichletConvolve[MoebiusMu[n],3,n,m]",
        "3*KroneckerDelta[1 - m]",
      ),
      ("DirichletConvolve[n,3,n,m]", "3*DivisorSigma[1, m]"),
      ("Variables[{a==b,c}]", "{c}"),
      ("Variables[{a:>b,c}]", "{c}"),
      ("Variables[{a&&b,c}]", "{c}"),
      ("Variables[{a<b,c}]", "{c}"),
      ("Variables[{f[a->b],c}]", "{c, f[a -> b]}"),
      ("Variables[<|a->b|>]", "{<|a -> b|>}"),
      ("Variables[{!a,c}]", "{c}"),
      ("Variables[a+(b->c)]", "{a}"),
      (
        "ArrayDot[{{1,2},{3,4}},{{5,6},{7,8}},{{1,1}}]",
        "{{26, 30}, {38, 44}}",
      ),
      ("ArrayDot[{{1,2},{3,4}},{{5,6},{7,8}},{{1,2},{2,1}}]", "69"),
      (
        "ArrayDot[{{1,2},{3,4}},{{5,6},{7,8}},{}]",
        "{{{{5, 6}, {7, 8}}, {{10, 12}, {14, 16}}}, {{{15, 18}, {21, 24}}, {{20, 24}, {28, 32}}}}",
      ),
      ("ArrayDot[a,b,2]", "ArrayDot[a, b, 2]"),
      ("OrderedQ[{1,2},{3}]", "True"),
      ("Erf[1.5,3.]", "0.03387276302769069"),
      ("Total[{1,2},{1},{{}}]", "3"),
      ("Total[{1,2},{}]", "3"),
      ("Total[{1,2},{3}]", "{1, 2}"),
      ("Total[{{1,2},{3,4}},{3}]", "{{1, 2}, {3, 4}}"),
      ("Total[{1,2},{-3}]", "{1, 2}"),
      ("FindMaximumFlow[Graph[{1->2,2->3}],1,1]", "0"),
      ("FindMinimumCostFlow[Graph[{1->2,2->3}],1,1]", "0"),
      ("Table[k,Evaluate[{k,1,3}]]", "{1, 2, 3}"),
      ("v={k,1,3};Table[k,Evaluate[v]]", "{1, 2, 3}"),
      (r#"x=<|"a"->{1,2}|>;x["a",1]"#, "<|a -> {1, 2}|>[a, 1]"),
      (r#"x=<|"a"-><|"b"->3|>|>;x["a","b"]"#, "3"),
      (
        r#"x=<|"a"-><|"b"->3|>|>;x["a","b","c"]"#,
        "<|a -> <|b -> 3|>|>[a, b, c]",
      ),
      (r#"x=<|"a"->f|>;x["a"][1]"#, "f[1]"),
      (r#"<|"a"->f|>["a"][1]"#, "f[1]"),
      (r#"<|"a"->Hold[1]|>["a",1]"#, "<|a -> Hold[1]|>[a, 1]"),
      (r#"<|"a"->"s"|>["a",1]"#, "<|a -> s|>[a, 1]"),
      ("Reduce[Mod[x+y,3]==4&&x==2y,{x,y},Integers]", "False"),
      ("Reduce[Mod[x,3]==4,x,Integers]", "False"),
      ("Reduce[Mod[x,3]==-1,x,Integers]", "False"),
      ("Skewness[VonMisesDistribution[m,k]]", "0"),
      (
        "Kurtosis[VonMisesDistribution[m,k]]",
        "Kurtosis[VonMisesDistribution[m, k]]",
      ),
      (
        "Variance[VonMisesDistribution[m,k]]",
        "Variance[VonMisesDistribution[m, k]]",
      ),
      ("Apart[x,1/a]", "x"),
      (
        "FactorSquareFreeList[-5x+2x^3]",
        "{{1, 1}, {x, 1}, {-5 + 2*x^2, 1}}",
      ),
      ("PowerSymmetricPolynomial[k,{x,y,z}]", "x^k + y^k + z^k"),
      (r#"StringExtract["a--bbb--ccc--dddd","--"->5;;]"#, "{}"),
      (r#"StringExtract["a--bbb--ccc--dddd","--"->4;;]"#, "{dddd}"),
      (r#"StringExtract["a--bbb--ccc--dddd","--"->6;;]"#, "{dddd}"),
      ("RealDigits[1/197,10,3,2]", "{{0, 0, 0}, 3}"),
      ("RealDigits[1/197,10,3,-3]", "{{5, 0, 7}, -2}"),
      ("RealDigits[1/197,10,3,0]", "{{0, 0, 0}, 1}"),
      ("RealDigits[Pi,10,3,2]", "{{0, 0, 3}, 3}"),
      ("RealDigits[12.5,10,3,2]", "{{0, 1, 2}, 3}"),
      ("RealDigits[1/3,10,3,1]", "{{0, 0, 3}, 2}"),
      ("RealDigits[1/3,2,3,1]", "{{0, 0, 0}, 2}"),
      ("RealDigits[0,10,3,1]", "{{0, 0, 0}, 2}"),
      ("RealDigits[1/197,10,3,x]", "RealDigits[1/197, 10, 3, x]"),
      ("Divisible[1+I,Sqrt[2]]", "False"),
      ("Divisible[Sqrt[8],Sqrt[2]]", "True"),
      ("Divisible[2Pi,Pi]", "True"),
      ("Divisible[x,2]", "Divisible[x, 2]"),
      ("Cancel[x(1/x+1/y)]", "(x + y)/y"),
      ("Cancel[(1/x+1/y)]", "x^(-1) + y^(-1)"),
      ("Cancel[x(1/x+1)]", "1 + x"),
      ("Cancel[(a+b)(1/(a+b)+1)]", "1 + a + b"),
      (
        "Multinomial[x,3,2]",
        "((1 + x)*(2 + x)*(3 + x)*(4 + x)*(5 + x))/12",
      ),
      ("Multinomial[x,2]", "((1 + x)*(2 + x))/2"),
      ("Multinomial[x,y]", "Binomial[x + y, y]"),
      ("Multinomial[x,1]", "1 + x"),
      ("Multinomial[x,3,y]", "Multinomial[3, x, y]"),
      ("Multinomial[x,-1]", "Binomial[-1 + x, x]"),
      (
        "Binomial[x+5,5]",
        "((1 + x)*(2 + x)*(3 + x)*(4 + x)*(5 + x))/120",
      ),
      (
        "Binomial[x+5,x]",
        "((1 + x)*(2 + x)*(3 + x)*(4 + x)*(5 + x))/120",
      ),
      (
        "KnotData[All]",
        "{{0, 1}, {3, 1}, {4, 1}, {5, 1}, {5, 2}, {6, 1}, {6, 2}, {6, 3}, {7, 1}, {7, 2}, {7, 3}, {7, 4}, {7, 5}, {7, 6}, {7, 7}, {8, 1}, {8, 2}, {8, 3}, {8, 4}, {8, 5}, {8, 6}, {8, 7}, {8, 8}, {8, 9}, {8, 10}, {8, 11}, {8, 12}, {8, 13}, {8, 14}, {8, 15}, {8, 16}, {8, 17}, {8, 18}, {8, 19}, {8, 20}, {8, 21}, {9, 1}, {9, 2}, {9, 3}, {9, 4}, {9, 5}, {9, 6}, {9, 7}, {9, 8}, {9, 9}, {9, 10}, {9, 11}, {9, 12}, {9, 13}, {9, 14}, {9, 15}, {9, 16}, {9, 17}, {9, 18}, {9, 19}, {9, 20}, {9, 21}, {9, 22}, {9, 23}, {9, 24}, {9, 25}, {9, 26}, {9, 27}, {9, 28}, {9, 29}, {9, 30}, {9, 31}, {9, 32}, {9, 33}, {9, 34}, {9, 35}, {9, 36}, {9, 37}, {9, 38}, {9, 39}, {9, 40}, {9, 41}, {9, 42}, {9, 43}, {9, 44}, {9, 45}, {9, 46}, {9, 47}, {9, 48}, {9, 49}, {10, 1}, {10, 2}, {10, 3}, {10, 4}, {10, 5}, {10, 6}, {10, 7}, {10, 8}, {10, 9}, {10, 10}, {10, 11}, {10, 12}, {10, 13}, {10, 14}, {10, 15}, {10, 16}, {10, 17}, {10, 18}, {10, 19}, {10, 20}, {10, 21}, {10, 22}, {10, 23}, {10, 24}, {10, 25}, {10, 26}, {10, 27}, {10, 28}, {10, 29}, {10, 30}, {10, 31}, {10, 32}, {10, 33}, {10, 34}, {10, 35}, {10, 36}, {10, 37}, {10, 38}, {10, 39}, {10, 40}, {10, 41}, {10, 42}, {10, 43}, {10, 44}, {10, 45}, {10, 46}, {10, 47}, {10, 48}, {10, 49}, {10, 50}, {10, 51}, {10, 52}, {10, 53}, {10, 54}, {10, 55}, {10, 56}, {10, 57}, {10, 58}, {10, 59}, {10, 60}, {10, 61}, {10, 62}, {10, 63}, {10, 64}, {10, 65}, {10, 66}, {10, 67}, {10, 68}, {10, 69}, {10, 70}, {10, 71}, {10, 72}, {10, 73}, {10, 74}, {10, 75}, {10, 76}, {10, 77}, {10, 78}, {10, 79}, {10, 80}, {10, 81}, {10, 82}, {10, 83}, {10, 84}, {10, 85}, {10, 86}, {10, 87}, {10, 88}, {10, 89}, {10, 90}, {10, 91}, {10, 92}, {10, 93}, {10, 94}, {10, 95}, {10, 96}, {10, 97}, {10, 98}, {10, 99}, {10, 100}, {10, 101}, {10, 102}, {10, 103}, {10, 104}, {10, 105}, {10, 106}, {10, 107}, {10, 108}, {10, 109}, {10, 110}, {10, 111}, {10, 112}, {10, 113}, {10, 114}, {10, 115}, {10, 116}, {10, 117}, {10, 118}, {10, 119}, {10, 120}, {10, 121}, {10, 122}, {10, 123}, {10, 124}, {10, 125}, {10, 126}, {10, 127}, {10, 128}, {10, 129}, {10, 130}, {10, 131}, {10, 132}, {10, 133}, {10, 134}, {10, 135}, {10, 136}, {10, 137}, {10, 138}, {10, 139}, {10, 140}, {10, 141}, {10, 142}, {10, 143}, {10, 144}, {10, 145}, {10, 146}, {10, 147}, {10, 148}, {10, 149}, {10, 150}, {10, 151}, {10, 152}, {10, 153}, {10, 154}, {10, 155}, {10, 156}, {10, 157}, {10, 158}, {10, 159}, {10, 160}, {10, 161}, {10, 162}, {10, 163}, {10, 164}, {10, 165}}",
      ),
      ("FindPeaks[{}]", "{}"),
      ("Series[a,x->0]", "a"),
      ("Area[RegularPolygon[-3]]", "Area[RegularPolygon[-3]]"),
      ("Area[RegularPolygon[2]]", "Undefined"),
      ("Area[RegularPolygon[a]]", "(a*Sin[(2*Pi)/a])/2"),
      (
        "Skewness[NoncentralFRatioDistribution[3,5/2,1]]",
        "Indeterminate",
      ),
      (
        "Mean[NoncentralFRatioDistribution[3,3/2,1]]",
        "Indeterminate",
      ),
      ("Variance[FRatioDistribution[3,3]]", "Indeterminate"),
      ("EqualTo[3][3,3]", "True"),
      ("UnequalTo[3][]", "True"),
      ("Minimize[x^2,z]", "{x^2, {z -> -12/5}}"),
      ("Minimize[x^2,z,Reals]", "{x^2, {z -> -12/5}}"),
      ("Maximize[a,z]", "{a, {z -> -12/5}}"),
      ("ChineseRemainder[{1,2},{3,5},7]", "7"),
      (
        "Collect[SeriesData[x,0,{a,b,c,d},0,4,1],x]",
        "a + b*x + c*x^2 + d*x^3",
      ),
      (
        "Collect[SeriesData[x,0,{a,b,c,d},0,4,1],a]",
        "a + b*x + c*x^2 + d*x^3",
      ),
      ("Limit[Ceiling[x^2+1],x->0]", "2"),
      ("Limit[Floor[x^2+1],x->0]", "1"),
      ("Limit[Ceiling[x],x->0]", "Indeterminate"),
      ("Limit[Floor[1-x^2],x->0]", "0"),
      ("Limit[Floor[-x^2],x->0]", "-1"),
      ("Limit[Round[x^2+1/2],x->0]", "1"),
      ("Limit[Ceiling[x^2],x->0]", "1"),
      ("Resolve[Exists[x,x^8==-1],Reals]", "False"),
      ("Resolve[Exists[x,x^4==-1],Reals]", "False"),
      ("Resolve[Exists[x,x^6+x^2==-1],Reals]", "False"),
      ("Resolve[Exists[x,x^8<0],Reals]", "False"),
      ("Reduce[x^8==-1,x,Reals]", "False"),
      ("Reduce[x^8<0,x,Reals]", "False"),
      ("Resolve[ForAll[x,x^8>=0],Reals]", "True"),
      (
        "Reduce[Abs[k]!=1,k,Reals]",
        "k < -1 || Inequality[-1, Less, k, Less, 1] || k > 1",
      ),
      ("Reduce[k!=1,x,Reals]", "k < 1 || k > 1"),
      (
        "Reduce[k^2!=1,x,Reals]",
        "k < -1 || Inequality[-1, Less, k, Less, 1] || k > 1",
      ),
      (
        "PermutationMax[Cycles[{{1,6,3},a}]]",
        "PermutationMax[Cycles[{{1, 6, 3}, a}]]",
      ),
      ("PermutationProduct[a,b]", "a  b"),
      (
        "InversePermutation[Cycles[{{1,a}}]]",
        "InversePermutation[Cycles[{{1, a}}]]",
      ),
      ("Refine[Sqrt[1/x],3<x]", "1/Sqrt[x]"),
      ("Refine[Sqrt[1/x],x>0]", "1/Sqrt[x]"),
      ("Refine[(1/x)^a,x>0]", "x^(-a)"),
      ("Refine[Sqrt[x/y],x>0&&y>0]", "Sqrt[x/y]"),
      ("Refine[Sqrt[a x],x>0]", "Sqrt[a]*Sqrt[x]"),
      (
        "PerpendicularBisector[{{0,0},{2,0}}]",
        "InfiniteLine[{1, 0}, {0, -2}]",
      ),
      (
        "PerpendicularBisector[Line[{{1,2},{3,4}}]]",
        "InfiniteLine[{2, 3}, {2, -2}]",
      ),
      (
        "PerpendicularBisector[{{0,0,0},{1,2,3}}]",
        "PerpendicularBisector[{{0, 0, 0}, {1, 2, 3}}]",
      ),
      ("IntegerExponent[x]", "IntegerExponent[x]"),
      ("IntegerExponent[8,x]", "IntegerExponent[8, x]"),
      (
        "D[Piecewise[{{x,Sin[x]>0}},100],x]",
        "Piecewise[{{0, Sin[x] <= 0}}, 1]",
      ),
      (
        "D[Piecewise[{{x,x>0}},100],x]",
        "Piecewise[{{0, x < 0}, {1, x > 0}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{x,Sin[x]>0}},x^2],x]",
        "Piecewise[{{1, Sin[x] > 0}}, 2*x]",
      ),
      (
        "D[Piecewise[{{x,Sin[x]>0}},5],x]",
        "Piecewise[{{0, Sin[x] <= 0}}, 1]",
      ),
      (
        "D[Piecewise[{{x^2,Sin[x]>0}},5],x]",
        "Piecewise[{{0, Sin[x] <= 0}}, 2*x]",
      ),
      (
        "D[Piecewise[{{x^2,Cos[x]>=0}}],x]",
        "Piecewise[{{2*x, Cos[x] >= 0}}, 0]",
      ),
      ("ByteCount[Infinity]", "64"),
      ("ByteCount[{{Infinity,2},{3,4}}]", "280"),
      ("ByteCount[{Infinity}]", "112"),
      (
        "GraphDensity[Graph[{1->2,2->3,3->4},{1->2,2->3,3->4}]]",
        "1/14",
      ),
      ("Graph[{1->2,2->3},{1->2,2->3}]", "Graph[<5>, <2>]"),
      (
        "VertexList[Graph[{1->2,2->3},{1->2,2->3}]]",
        "{1 -> 2, 2 -> 3, 1, 2, 3}",
      ),
      (
        "VertexList[Graph[{1,1->2,2->3},{1->2,2->3}]]",
        "{1, 1 -> 2, 2 -> 3, 2, 3}",
      ),
      ("Subgraph[CycleGraph[5],3]", "Graph[<1>, <0>]"),
      ("Subgraph[CycleGraph[5],7]", "Graph[<0>, <0>]"),
      ("DifferenceDelta[a^2,{i,n}]", "0"),
      ("DifferenceDelta[a^2,{f[x],n}]", "0"),
      ("DifferenceDelta[i,{f[x],n,h}]", "0"),
      ("FullForm[x,y]", "FullForm[x, y]"),
      ("Depth[{},{}]", "2"),
      ("Depth[{{1}},{}]", "3"),
      ("MittagLefflerE[2,2,z]", "Sinh[Sqrt[z]]/Sqrt[z]"),
      ("MittagLefflerE[1,2,z]", "(E^z*(1 - E^(-z)))/z"),
      ("MittagLefflerE[1,1,z]", "E^z"),
      (
        "MittagLefflerE[1,3,z]",
        "(E^z*GammaRegularized[2, 0, z])/z^2",
      ),
      ("MittagLefflerE[2,1,z]", "Cosh[Sqrt[z]]"),
      ("MittagLefflerE[0,2,z]", "(1 - z)^(-1)"),
      ("MittagLefflerE[a,1,z]", "MittagLefflerE[a, z]"),
      (
        "Skewness[MultinormalDistribution[{0,0},{{2,1},{1,3}}]]",
        "{0, 0}",
      ),
      (
        "Kurtosis[MultinormalDistribution[{0,0},{{2,1},{1,3}}]]",
        "{3, 3}",
      ),
      ("Limit[1/x,x->0,Direction->0]", "ComplexInfinity"),
      ("Limit[1/x,x->0,Direction->2]", "-Infinity"),
      ("Limit[1/x,x->0,Direction->-2]", "Infinity"),
      ("Limit[1/x,x->0,Direction->I]", "DirectedInfinity[I]"),
      ("Infinity[[1]]", "1"),
      ("Abs[Gamma[1/3]]", "Gamma[1/3]"),
      ("Abs[Gamma[-1/3]]", "-Gamma[-1/3]"),
      ("PowerMod[2,x,5]", "PowerMod[2, x, 5]"),
      (
        "Multinomial[x,3,1/(1/2)]",
        "((1 + x)*(2 + x)*(3 + x)*(4 + x)*(5 + x))/12",
      ),
      ("AngularGauge[5.5,{0,10}]//Head", "Graphics"),
      ("Refine[Sqrt[x y],x>0&&y>0]", "Sqrt[x*y]"),
      ("Refine[Sqrt[x y],x>0]", "Sqrt[x]*Sqrt[y]"),
      ("Refine[Sqrt[a/x],x>0]", "Sqrt[a]/Sqrt[x]"),
      ("Refine[Sqrt[x/a],x>0]", "Sqrt[a^(-1)]*Sqrt[x]"),
      ("Refine[Sqrt[x/a],a>0]", "Sqrt[x]/Sqrt[a]"),
      ("Refine[(a x)^b,x>0]", "a^b*x^b"),
      ("Refine[(a x)^(1/3),x>0]", "a^(1/3)*x^(1/3)"),
      ("Refine[(x y)^(1/3),x>0&&y>0]", "(x*y)^(1/3)"),
      ("Refine[Sqrt[x^3],x>0]", "x^(3/2)"),
      ("Refine[Sqrt[x^3 y],x>0]", "x^(3/2)*Sqrt[y]"),
      ("Refine[1/Sqrt[a x],x>0]", "1/(Sqrt[a]*Sqrt[x])"),
      ("Refine[Sqrt[2 a x],x>0]", "Sqrt[2]*Sqrt[a]*Sqrt[x]"),
      ("Refine[Sqrt[a x b],x>0]", "Sqrt[a*b]*Sqrt[x]"),
      ("Refine[Sqrt[1/x],x>=0]", "1/Sqrt[x]"),
      ("Refine[Sqrt[a x],x>=0]", "Sqrt[a]*Sqrt[x]"),
      ("Refine[(1/x)^(1/3),x>0]", "x^(-1/3)"),
      ("Refine[Sqrt[1/(x y)],x>0&&y>0]", "Sqrt[1/(x*y)]"),
      ("Refine[Sqrt[1/(x y)],x>0]", "Sqrt[y^(-1)]/Sqrt[x]"),
      ("Refine[Sqrt[1/x],Element[x,Reals]]", "Sqrt[x^(-1)]"),
      ("Refine[Sqrt[1/x],x<0]", "I/Sqrt[-x]"),
      ("Refine[Sqrt[-x],x<0]", "Sqrt[-x]"),
      ("Refine[Sqrt[a x],x<0]", "Sqrt[-a]*Sqrt[-x]"),
      ("Refine[Sqrt[1/x^2],x>0]", "x^(-1)"),
      ("Refine[Sqrt[x^2/y^2],x>0&&y>0]", "x/y"),
      ("Refine[(x^2)^(1/3),x>0]", "x^(2/3)"),
      ("Refine[(x^a)^b,x>0]", "(x^a)^b"),
      ("Refine[(x^a)^b,x>0&&Element[a,Reals]]", "x^(a*b)"),
      ("Simplify[Sqrt[a x],x>0]", "Sqrt[a*x]"),
      ("Limit[Floor[x^2],x->0]", "0"),
      ("Limit[Floor[x^3],x->0]", "Indeterminate"),
      ("Limit[Floor[Sin[x]],x->Pi/2]", "0"),
      ("Limit[Ceiling[Sin[x]],x->Pi/2]", "1"),
      ("Limit[Floor[2-Cos[x]],x->0]", "1"),
      ("Limit[Floor[x],x->1]", "Indeterminate"),
      (r#"Limit[Floor[x],x->1,Direction->"FromBelow"]"#, "0"),
      (r#"Limit[Floor[x^2],x->1,Direction->"FromBelow"]"#, "0"),
      (r#"Limit[Floor[-x^2],x->0,Direction->"FromAbove"]"#, "-1"),
      ("Limit[1+Floor[-x^2],x->0]", "0"),
      ("Limit[Round[1/2-x^2],x->0]", "0"),
      ("Limit[Round[3/2+x^2],x->0]", "2"),
      ("Limit[FractionalPart[-x^2],x->0]", "0"),
      ("Limit[IntegerPart[1-x^2],x->0]", "0"),
      ("Limit[Mod[-x^2,1],x->0]", "1"),
      ("Limit[Sign[x^2],x->0]", "1"),
      ("Limit[Sign[-x^2],x->0]", "-1"),
      ("Limit[UnitStep[-x^2],x->0]", "0"),
      ("Limit[HeavisideTheta[x^2],x->0]", "1"),
      ("Limit[Ceiling[1/x],x->Infinity]", "1"),
      ("Limit[Floor[1/x],x->Infinity]", "0"),
      ("Limit[Floor[-1/x],x->Infinity]", "-1"),
      ("Limit[Sqrt[x],x->0,Direction->3]", "0"),
      ("Limit[Exp[1/x],x->0,Direction->5/2]", "0"),
      ("Limit[Exp[1/x],x->0,Direction->0]", "Indeterminate"),
      ("Limit[Exp[1/x],x->0,Direction->I]", "Indeterminate"),
      ("Limit[Abs[x]/x,x->0,Direction->I]", "I"),
      ("Limit[Abs[x]/x,x->0,Direction->-3]", "1"),
      ("Limit[x^2,x->2,Direction->I]", "4"),
      ("Limit[1/x,x->0,Direction->Reals]", "Indeterminate"),
      ("Limit[1/x,x->0,Direction->Complexes]", "ComplexInfinity"),
      ("Limit[1/x^2,x->0,Direction->Complexes]", "ComplexInfinity"),
      (r#"Limit[1/x,x->0,Direction->"TwoSided"]"#, "Indeterminate"),
      ("Limit[1/x,x->0,Direction->1.5]", "-Infinity"),
      (
        "D[Piecewise[{{x,a>0}},100],x]",
        "Piecewise[{{0, a <= 0}}, 1]",
      ),
      (
        "D[Piecewise[{{x^2,a>0&&b<0}},100],x]",
        "Piecewise[{{0, b >= 0 || a <= 0}}, 2*x]",
      ),
      (
        "D[Piecewise[{{x^2,Sin[x]>0},{x^3,Cos[x]>0}},5],x]",
        "Piecewise[{{0, Sin[x] <= 0 && Cos[x] <= 0}, {2*x, Sin[x] > 0}}, 3*x^2]",
      ),
      (
        "D[Piecewise[{{x^2,Sin[x]==0}},5],x]",
        "Piecewise[{{2*x, Sin[x] == 0}}, 0]",
      ),
      (
        "D[Piecewise[{{x^2,x>0}},5],x]",
        "Piecewise[{{0, x < 0}, {2*x, x > 0}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{x^2,x<1}},x],x]",
        "Piecewise[{{2*x, x < 1}, {1, x > 1}}, Indeterminate]",
      ),
      (
        "D[Piecewise[{{x^2,Sin[x]>0}},x],x]",
        "Piecewise[{{1, Sin[x] <= 0}}, 2*x]",
      ),
      (
        "D[Piecewise[{{5,Sin[x]>0}},x],x]",
        "Piecewise[{{0, Sin[x] > 0}}, 1]",
      ),
      ("Multinomial[x,y,2]", "Multinomial[2, x, y]"),
      ("Multinomial[x,6]", "Binomial[6 + x, x]"),
      (
        "Multinomial[x,5]",
        "((1 + x)*(2 + x)*(3 + x)*(4 + x)*(5 + x))/120",
      ),
      ("Multinomial[x,3,3]", "20*Binomial[6 + x, x]"),
      ("Multinomial[x,1,1,1]", "(1 + x)*(2 + x)*(3 + x)"),
      ("Multinomial[x,1,1]", "(1 + x)*(2 + x)"),
      ("Multinomial[x,1/2]", "Binomial[1/2 + x, x]"),
      ("Binomial[x+6,x]", "Binomial[6 + x, x]"),
      ("Binomial[x+1,x]", "1 + x"),
      ("Binomial[x+3,x]", "((1 + x)*(2 + x)*(3 + x))/6"),
      ("Binomial[x+y,y]", "Binomial[x + y, y]"),
      ("Binomial[x+1/2,x]", "Binomial[1/2 + x, x]"),
      ("Binomial[x-1,x]", "Binomial[-1 + x, x]"),
      ("Binomial[2x+3,2x]", "((1 + 2*x)*(2 + 2*x)*(3 + 2*x))/6"),
      ("Binomial[x,x-2]", "((-1 + x)*x)/2"),
      ("Binomial[2+x,x-1]", "(x*(1 + x)*(2 + x))/6"),
      ("Cancel[x(1/x+1/y)/z]", "(x + y)/(y*z)"),
      ("Cancel[(1/x+1/y)(x+y)]", "(x + y)^2/(x*y)"),
      ("Cancel[(1+1/x)/x]", "(1 + x)/x^2"),
      ("Cancel[(1+1/x)/(1+x)]", "x^(-1)"),
      ("Cancel[a+x(1/x+1)]", "1 + a + x"),
      ("Cancel[(1+1/x)^2]", "(1 + x^(-1))^2"),
      ("Cancel[(1+1/x)^2 x^2]", "(1 + x)^2"),
      ("Cancel[Sin[x](1/Sin[x]+1)]", "(1 + Csc[x])*Sin[x]"),
      ("Fourier[{{1.,2.},{3.,4.}},{1,2}]", "{-1.}"),
      ("Fourier[{{1.,2.},{3.,4.}},{{1,2},{2,2}}]", "{-1., 0.}"),
      ("Fourier[{1.,2.,3.,4.},{3}]", "{-1.}"),
      (
        // The last digit depends on the platform's `sin` and `cos`.
        "Max[Abs[Fourier[{1,2,3,4,5},{2}]+{Sqrt[5]+I Sqrt[5+2Sqrt[5]]}/2]]<10^-12",
        "True",
      ),
      ("Graph[{1->2,2->3,3->1},{1->2}]", "Graph[<5>, <1>]"),
      ("EdgeList[Graph[{1->2,2->3},{1->2,2->3}]]", "{1  2, 2  3}"),
      ("Area[RegularPolygon[1]]", "Undefined"),
      ("Area[RegularPolygon[2,2]]", "Undefined"),
      ("Area[RegularPolygon[5/2]]", "Area[RegularPolygon[5/2]]"),
      (
        "Area[RegularPolygon[{0,0},1,-3]]",
        "Area[RegularPolygon[{0, 0}, 1, -3]]",
      ),
      (
        "RegionMeasure[RegularPolygon[-3]]",
        "RegionMeasure[RegularPolygon[-3]]",
      ),
      (
        "Perimeter[RegularPolygon[-3]]",
        "Perimeter[RegularPolygon[-3]]",
      ),
      ("MapAt[f,{a,b},{{}}]", "f[{a, b}]"),
      ("MapAt[f,{a,b},{}]", "{a, b}"),
      (r#"StringExtract["a b c",7;;9]"#, "{c}"),
      (r#"StringExtract["a b c",2;;9]"#, "{b, c}"),
      (r#"StringExtract["a b c",-7;;2]"#, "{a, b}"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      "Asymptotic[Sin[x],{5,8,x}]",
      "Asymptotic[Sin[x], {5, 8, x}]",
      &[
        "Asymptotic::aord: Approximation order specification x should be a positive integer or Infinity.",
      ],
    );
    reports(
      "Asymptotic[Sin[x],{x,0,a}]",
      "Asymptotic[Sin[x], {x, 0, a}]",
      &[
        "Asymptotic::aord: Approximation order specification a should be a positive integer or Infinity.",
      ],
    );
    reports(
      "Series[Sinc[2x],{x,0,2 I}]",
      "Series[Sinc[2*x], {x, 0, 2*I}]",
      &[
        "Series::serlim: Series order specification 2 I is not a machine-sized integer.",
      ],
    );
    reports(
      "Series[Sin[x],{x,0,2.5}]",
      "Series[Sin[x], {x, 0, 2.5}]",
      &[
        "Series::serlim: Series order specification 2.5 is not a machine-sized integer.",
      ],
    );
    reports(
      "Series[{{}},{x,0,2.5}]",
      "Series[{{}}, {x, 0, 2.5}]",
      &[
        "Series::serlim: Series order specification 2.5 is not a machine-sized integer.",
      ],
    );
    reports(
      "Series[Sin[x],{x,0,I}]",
      "Series[Sin[x], {x, 0, I}]",
      &[
        "Series::serlim: Series order specification I is not a machine-sized integer.",
      ],
    );
    reports(
      "ListFourierSequenceTransform[{1,2,3},{1,2}]",
      "ListFourierSequenceTransform[{1, 2, 3}, {1, 2}]",
      &["ListFourierSequenceTransform::ivar: {1, 2} is not a valid variable."],
    );
    reports(
      "Roots[Sqrt[x]-2==0,x]",
      "Roots[-2 + Sqrt[x] == 0, x]",
      &[
        "Roots::neq: -2 + Sqrt[x] is expected to be a polynomial in the variable x.",
      ],
    );
    reports(
      "Roots[Sin[x]==0,x]",
      "Roots[Sin[x] == 0, x]",
      &["Roots::neq: Sin[x] is expected to be a polynomial in the variable x."],
    );
    reports(
      "Blend[{Hue[1.3,0.5,0.5],Hue[0.2]},0.5,0.5]",
      "Blend[{Hue[1.3, 0.5, 0.5], Hue[0.2]}, 0.5, 0.5]",
      &[
        "Blend::argm: 0.5 should be one of RGBColor, Hue, CMYKColor or GrayLevel.",
      ],
    );
    reports(
      "LinearModelFit[{1,4,3,3/2},x,x,Weights->f]",
      "LinearModelFit[{1, 4, 3, 3/2}, x, x, Weights -> f]",
      &[
        "LinearModelFit::wts: The value of the option Weights -> f should be a list of real numbers or a pure function.",
      ],
    );
    reports(
      r#"JoinAcross[{<|"a"->1|>},{<|"a"->9|>,<|"a"->1|>},"a",Foo->1]"#,
      "JoinAcross[{<|a -> 1|>}, {<|a -> 9|>, <|a -> 1|>}, a, Foo -> 1]",
      &[
        r#"JoinAcross::jbspc: The join method Foo -> 1 is not "Inner", "Outer", "Left" or "Right"."#,
      ],
    );
    reports(
      r#"JoinAcross[{<|"a"->1|>},{<|"a"->9|>,<|"a"->1|>},"a","Foo"]"#,
      "JoinAcross[{<|a -> 1|>}, {<|a -> 9|>, <|a -> 1|>}, a, Foo]",
      &[
        r#"JoinAcross::jbspc: The join method Foo is not "Inner", "Outer", "Left" or "Right"."#,
      ],
    );
    reports(
      "Table[x,ArrayResample[{1,2,3},5]]",
      "Table[x, ArrayResample[{1, 2, 3}, 5]]",
      &[
        "Table::nliter: Nonlist iterator ArrayResample[{1, 2, 3}, 5] at position 2 does not evaluate to a real numeric value.",
      ],
    );
    reports(
      "Table[x,f[2]]",
      "Table[x, f[2]]",
      &[
        "Table::nliter: Nonlist iterator f[2] at position 2 does not evaluate to a real numeric value.",
      ],
    );
    reports(
      "Table[x,Range[2]]",
      "Table[x, Range[2]]",
      &[
        "Table::nliter: Nonlist iterator Range[2] at position 2 does not evaluate to a real numeric value.",
      ],
    );
    reports(
      "CoefficientList[2x]",
      "CoefficientList[2*x]",
      &[
        "CoefficientList::argtu: CoefficientList called with 1 argument; 2 or 3 arguments are expected.",
      ],
    );
    reports(
      r#"1/Sum[{n,1,Infinity},Regularization->"Abel"]"#,
      "Sum[{n, 1, Infinity}, Regularization -> Abel]^(-1)",
      &[
        "Sum::vloc: The variable Regularization -> Abel cannot be localized so that it can be assigned to numerical values.",
      ],
    );
    reports(
      r#"Sum[n,Regularization->"Abel"]"#,
      "Sum[n, Regularization -> Abel]",
      &[
        "Sum::vloc: The variable Regularization -> Abel cannot be localized so that it can be assigned to numerical values.",
      ],
    );
    reports(
      "RecurrenceTable[{a[n+2 I]==a[n],a[1]==1},a,{n,1,4}]",
      "RecurrenceTable[{a[2*I + n] == a[n], a[1] == 1}, a, {n, 1, 4}]",
      &[
        "RecurrenceTable::piarg: All arguments in position 1 of a[2 I + n] == a[n] should be in the form n + integer.",
      ],
    );
    reports(
      "RecurrenceTable[{a[2n]==a[n],a[1]==1},a,{n,1,4}]",
      "RecurrenceTable[{a[2*n] == a[n], a[1] == 1}, a, {n, 1, 4}]",
      &[
        "RecurrenceTable::rtde: Equations a[2 n] == a[n] are not recognized as simple difference equations.",
      ],
    );
    reports(
      "VertexContract[CompleteGraph[4],{1,9},Pi]",
      "VertexContract[Graph[<4>, <6>], {1, 9}, Pi]",
      &[
        "VertexContract::argrx: VertexContract called with 3 arguments; 2 arguments are expected.",
      ],
    );
    reports(
      "N[Exp[100],{Infinity,-10,{}}]",
      "N[E^100, {Infinity, -10, {}}]",
      &[
        "N::arg: Argument {Infinity, -10, {}} is not of the form {precision, accuracy}.",
      ],
    );
    reports(
      "N[Pi,{a,b}]",
      "N[Pi, {a, b}]",
      &[
        "N::precbd: Requested precision a is not a machine-sized real number between $MinPrecision and $MaxPrecision.",
      ],
    );
    reports(
      "N[Pi,{5}]",
      "N[Pi, {5}]",
      &["N::arg: Argument {5} is not of the form {precision, accuracy}."],
    );
    reports(
      "DivideSides[a,b]",
      "DivideSides[a, b]",
      &["DivideSides::eqin: a should be an equation or an inequality."],
    );
    reports(
      "DivideSides[a,b,Assumptions->b>0]",
      "DivideSides[a, b, Assumptions -> b > 0]",
      &["DivideSides::eqin: a should be an equation or an inequality."],
    );
    reports(
      "MultiplySides[a,b]",
      "MultiplySides[a, b]",
      &["MultiplySides::eqin: a should be an equation or an inequality."],
    );
    reports(
      "AddSides[a,b]",
      "AddSides[a, b]",
      &["AddSides::eqin: a should be an equation or an inequality."],
    );
    reports(
      "SubtractSides[a,b]",
      "SubtractSides[a, b]",
      &["SubtractSides::eqin: a should be an equation or an inequality."],
    );
    reports(
      "Extract[<|x->{1,2}|>,{Key[x],4}]",
      "Extract[<|x -> {1, 2}|>, {Key[x], 4}]",
      &["Extract::partw: Part 4 of {1, 2} does not exist."],
    );
    reports(
      "Extract[{{1,2}},{1,4}]",
      "Extract[{{1, 2}}, {1, 4}]",
      &["Extract::partw: Part 1 of {{1, 2}} does not exist."],
    );
    reports(
      "BinCounts[{0.1,0.7,0.8},{{0,a,1}}]",
      "BinCounts[{0.1, 0.7, 0.8}, {{0, a, 1}}]",
      &[
        "BinCounts::cvals: The bin specification {{0, a, 1}} is not a list containing real values, Infinity and -Infinity.",
      ],
    );
    reports(
      "BooleanMaxterms[{{True,False}},{x,y},-3]",
      "BooleanMaxterms[{{True, False}}, {x, y}, -3]",
      &[
        "BooleanMaxterms::bspec: BooleanMaxterms[{{True, False}}, {x, y}, -3] is not a valid BooleanMaxterms specification.",
      ],
    );
    reports(
      "BooleanMinterms[{{True,False}},{x,y},-3]",
      "BooleanMinterms[{{True, False}}, {x, y}, -3]",
      &[
        "BooleanMinterms::bspec: BooleanMinterms[{{True, False}}, {x, y}, -3] is not a valid BooleanMinterms specification.",
      ],
    );
    reports(
      "Head[GradientFilter,GradientFilter]",
      "GradientFilter[Symbol]",
      &[
        "GradientFilter::argr: GradientFilter called with 1 argument; 2 arguments are expected.",
      ],
    );
    reports(
      "OrderedQ[True]",
      "OrderedQ[True]",
      &[
        "OrderedQ::normal: Nonatomic expression expected at position 1 in OrderedQ[True].",
      ],
    );
    reports(
      "ArrayDot[1,{3,4},{1,2}]",
      "ArrayDot[1, {3, 4}, {1, 2}]",
      &["ArrayDot::bspec: {1, 2} is not a valid ArrayDot specification."],
    );
    reports(
      "ArrayDot[{1,2},{3,4},{1,2}]",
      "ArrayDot[{1, 2}, {3, 4}, {1, 2}]",
      &["ArrayDot::bspec: {1, 2} is not a valid ArrayDot specification."],
    );
    reports(
      "AngularGauge[5.5,{1}]//Head",
      "AngularGauge",
      &[
        "AngularGauge::nonopt: Options expected (instead of {1}) beyond position 2 in AngularGauge[5.5, {1}]. An option must be a rule or a list of rules.",
      ],
    );
    reports(
      "Roots[Sqrt[x]==2,x]",
      "Roots[Sqrt[x] == 2, x]",
      &[
        "Roots::neq: -2 + Sqrt[x] is expected to be a polynomial in the variable x.",
      ],
    );
    reports(
      "Roots[Sin[x]==y,x]",
      "Roots[Sin[x] == y, x]",
      &[
        "Roots::neq: -y + Sin[x] is expected to be a polynomial in the variable x.",
      ],
    );
    reports(
      r#"Blend[{Red,Blue},0.5,"RGB"]"#,
      "Blend[{RGBColor[1, 0, 0], RGBColor[0, 0, 1]}, 0.5, RGB]",
      &[
        "Blend::argm: RGB should be one of RGBColor, Hue, CMYKColor or GrayLevel.",
      ],
    );
    reports(
      "Blend[{Red,Blue},0.5,foo]",
      "Blend[{RGBColor[1, 0, 0], RGBColor[0, 0, 1]}, 0.5, foo]",
      &[
        "Blend::argm: foo should be one of RGBColor, Hue, CMYKColor or GrayLevel.",
      ],
    );
    reports(
      "RecurrenceTable[{a[a]==3*a[n-1]+1,a[0]==0},a,{n,0,5}]",
      "RecurrenceTable[{a[a] == 1 + 3*a[-1 + n], a[0] == 0}, a, {n, 0, 5}]",
      &["RecurrenceTable::dvnoarg: The function a appears with no arguments."],
    );
    reports(
      "RecurrenceTable[{a[n+k]==3*a[n-1]+1,a[0]==0},a,{n,0,5}]",
      "RecurrenceTable[{a[k + n] == 1 + 3*a[-1 + n], a[0] == 0}, a, {n, 0, 5}]",
      &[
        "RecurrenceTable::piarg: All arguments in position 1 of a[k + n] == 1 + 3 a[-1 + n] should be in the form n + integer.",
      ],
    );
    reports(
      "RecurrenceTable[{a[x]==3*a[n-1]+1,a[0]==0},a,{n,0,5}]",
      "RecurrenceTable[{a[x] == 1 + 3*a[-1 + n], a[0] == 0}, a, {n, 0, 5}]",
      &[
        "RecurrenceTable::piarg: All arguments in position 1 of a[x] == 1 + 3 a[-1 + n] should be in the form n + integer.",
      ],
    );
    reports(
      "RecurrenceTable[{a==3*a[n-1]+1,a[0]==0},a,{n,0,5}]",
      "RecurrenceTable[{a == 1 + 3*a[-1 + n], a[0] == 0}, a, {n, 0, 5}]",
      &["RecurrenceTable::dvnoarg: The function a appears with no arguments."],
    );
    reports(
      "RecurrenceTable[{a[n,1]==3*a[n-1]+1,a[0]==0},a,{n,0,5}]",
      "RecurrenceTable[{a[n, 1] == 1 + 3*a[-1 + n], a[0] == 0}, a, {n, 0, 5}]",
      &[
        "RecurrenceTable::dvlen: The function a[n, 1] does not have the same number of arguments as independent variables (1).",
      ],
    );
    reports(
      "Extract[<|x->{1,2}|>,{Key[x],1,3}]",
      "Extract[<|x -> {1, 2}|>, {Key[x], 1, 3}]",
      &[
        "Extract::partd: Part specification {Key[x], 1, 3} is longer than depth of object.",
      ],
    );
    reports(
      "Extract[<|x-><|y->{1,2}|>|>,{Key[x],Key[y],3}]",
      "Extract[<|x -> <|y -> {1, 2}|>|>, {Key[x], Key[y], 3}]",
      &["Extract::partw: Part 3 of {1, 2} does not exist."],
    );
    reports(
      "Extract[{<|x->{1,2}|>},{1,Key[x],3}]",
      "Extract[{<|x -> {1, 2}|>}, {1, Key[x], 3}]",
      &["Extract::partw: Part 3 of {1, 2} does not exist."],
    );
    reports(
      "Part[<|x->{1,2}|>,Key[x],4]",
      "<|x -> {1, 2}|>[[Key[x],4]]",
      &["Part::partw: Part 4 of {1, 2} does not exist."],
    );
    reports(
      "BinCounts[{1,2},{a,2,1}]",
      "BinCounts[{1, 2}, {a, 2, 1}]",
      &[
        "BinCounts::bins: The bin specification {a, 2, 1} is invalid for the given data.",
      ],
    );
    reports(
      "BinCounts[{1,2},a]",
      "BinCounts[{1, 2}, a]",
      &[
        "BinCounts::bins: The bin specification a is invalid for the given data.",
      ],
    );
    reports(
      "BinCounts[{1,2},{0,a,1}]",
      "BinCounts[{1, 2}, {0, a, 1}]",
      &[
        "BinCounts::bins: The bin specification {0, a, 1} is invalid for the given data.",
      ],
    );
    reports(
      "BinLists[{1,2},{{0,a}}]",
      "BinLists[{1, 2}, {{0, a}}]",
      &[
        "BinLists::cvals: The bin specification {{0, a}} is not a list containing real values, Infinity and -Infinity.",
      ],
    );
    reports(
      "BinCounts[{{1,2}},{{0,a}},{{0,5}}]",
      "BinCounts[{{1, 2}}, {{0, a}}, {{0, 5}}]",
      &[
        "BinCounts::cvals: The bin specification {{0, a}} is not a list containing real values, Infinity and -Infinity.",
      ],
    );
    reports(
      "ArrayDot[{{1,2},{3,4}},{{5,6},{7,8}},{{2,3}}]",
      "ArrayDot[{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}, {{2, 3}}]",
      &[
        "ArrayDot::lspec: The level specification 3 should be an integer between 1 and 2.",
      ],
    );
    reports(
      "ArrayDot[{{1,2},{3,4}},{{5,6},{7,8}},{{1,1},{1,2}}]",
      "ArrayDot[{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}, {{1, 1}, {1, 2}}]",
      &[
        "ArrayDot::bspec: {{1, 1}, {1, 2}} is not a valid ArrayDot specification.",
      ],
    );
    reports(
      "ArrayDot[a,b,-1]",
      "ArrayDot[a, b, -1]",
      &["ArrayDot::bspec: -1 is not a valid ArrayDot specification."],
    );
    reports(
      "ArrayDot[a,b,Pi]",
      "ArrayDot[a, b, Pi]",
      &["ArrayDot::bspec: Pi is not a valid ArrayDot specification."],
    );
    reports(
      "AngularGauge[5.5,{1,2,3}]//Head",
      "AngularGauge",
      &[
        "AngularGauge::nonopt: Options expected (instead of {1, 2, 3}) beyond position 2 in AngularGauge[5.5, {1, 2, 3}]. An option must be a rule or a list of rules.",
      ],
    );
    reports(
      "HorizontalGauge[5.5,{1}]//Head",
      "HorizontalGauge",
      &[
        "HorizontalGauge::nonopt: Options expected (instead of {1}) beyond position 2 in HorizontalGauge[5.5, {1}]. An option must be a rule or a list of rules.",
      ],
    );
    reports(
      "OrderedQ[x]",
      "OrderedQ[x]",
      &[
        "OrderedQ::normal: Nonatomic expression expected at position 1 in OrderedQ[x].",
      ],
    );
    reports(
      "OrderedQ[5,Less]",
      "OrderedQ[5, Less]",
      &[
        "OrderedQ::normal: Nonatomic expression expected at position 1 in OrderedQ[5, Less].",
      ],
    );
    reports(
      "Total[{1,2},{1},{x}]",
      "Total[{1, 2}, {1}, {x}]",
      &[
        "Total::nonopt: Options expected (instead of {x}) beyond position 2 in Total[{1, 2}, {1}, {x}]. An option must be a rule or a list of rules.",
      ],
    );
    reports(
      "DivideSides[x,y,z]",
      "DivideSides[x, y, z]",
      &[
        "DivideSides::nonopt: Options expected (instead of z) beyond position 2 in DivideSides[x, y, z]. An option must be a rule or a list of rules.",
      ],
    );
    reports(
      "DivideSides[a==b,c,Foo->1]",
      "DivideSides[a == b, c, Foo -> 1]",
      &[
        "DivideSides::optx: Unknown option Foo in DivideSides[a == b, c, Foo -> 1].",
      ],
    );
    reports(
      "v={k,1,3};Do[Print[k],v]",
      "Do[Print[k], v]",
      &[
        "Do::nliter: Nonlist iterator v at position 2 does not evaluate to a real numeric value.",
      ],
    );
    reports(
      "v={k,1,3};Array[k,v]",
      "Array[k, {k, 1, 3}]",
      &[
        "Array::ilsmn: Single or list of non-negative machine-sized integers expected at position 2 of Array[k, {k, 1, 3}].",
      ],
    );
    reports(
      "Table[k,Hold[3]]",
      "Table[k, Hold[3]]",
      &[
        "Table::nliter: Nonlist iterator Hold[3] at position 2 does not evaluate to a real numeric value.",
      ],
    );
    reports(
      "Table[k,v,3]",
      "Table[k, v, 3]",
      &[
        "Table::nliter: Nonlist iterator v at position 2 does not evaluate to a real numeric value.",
      ],
    );
    reports(
      "Do[k,Range[2],2]",
      "Do[k, Range[2], 2]",
      &[
        "Do::nliter: Nonlist iterator Range[2] at position 2 does not evaluate to a real numeric value.",
      ],
    );
    reports(
      "Series[{x},{x,0,a}]",
      "Series[{x}, {x, 0, a}]",
      &[
        "Series::serlim: Series order specification a is not a machine-sized integer.",
      ],
    );
    reports(
      "Series[1,{x,0,a}]",
      "Series[1, {x, 0, a}]",
      &[
        "Series::serlim: Series order specification a is not a machine-sized integer.",
      ],
    );
    reports(
      "Series[f[x,y],{x,0,a},{y,0,2}]",
      "Series[f[x, y], {x, 0, a}, {y, 0, 2}]",
      &[
        "Series::serlim: Series order specification a is not a machine-sized integer.",
      ],
    );
    reports(
      "Series[f[x,y],{x,0,2},{y,0,a}]",
      "Series[f[x, y], {x, 0, 2}, {y, 0, a}]",
      &[
        "Series::serlim: Series order specification a is not a machine-sized integer.",
      ],
    );
    reports(
      "Series[y,{x,0,1.}]",
      "Series[y, {x, 0, 1.}]",
      &[
        "Series::serlim: Series order specification 1. is not a machine-sized integer.",
      ],
    );
    reports(
      "Asymptotic[f[x],{x,0,-1}]",
      "Asymptotic[f[x], {x, 0, -1}]",
      &[
        "Asymptotic::aord: Approximation order specification -1 should be a positive integer or Infinity.",
      ],
    );
    reports(
      "Asymptotic[f[x],{x,0,1.5}]",
      "Asymptotic[f[x], {x, 0, 1.5}]",
      &[
        "Asymptotic::aord: Approximation order specification 1.5 should be a positive integer or Infinity.",
      ],
    );
    reports(
      "InverseFourier[{1.,2.},{1.,2.}]",
      "InverseFourier[{1., 2.}, {1., 2.}]",
      &[
        "InverseFourier::psl1: Position specification {1., 2.} in InverseFourier[{1., 2.}, {1., 2.}] is not applicable.",
      ],
    );
    reports(
      "Fourier[{1.,2.},{1.,2.}]",
      "Fourier[{1., 2.}, {1., 2.}]",
      &[
        "Fourier::psl1: Position specification {1., 2.} in Fourier[{1., 2.}, {1., 2.}] is not applicable.",
      ],
    );
    reports(
      "Fourier[{1.,2.,3.},{{1},{2}}]",
      "Fourier[{1., 2., 3.}, {{1}, {2}}]",
      &[
        "Fourier::partd1: Depth of object {1., 2., 3.} is not sufficient for the given part specification.",
      ],
    );
    reports(
      "Fourier[{1.,2.,3.},{4}]",
      "Fourier[{1., 2., 3.}, {4}]",
      &[
        "Fourier::psl1: Position specification {4} in Fourier[{1., 2., 3.}, {4}] is not applicable.",
      ],
    );
    reports(
      "Nearest[{{6,1},{1,2}},{a,b}]",
      "Nearest[{{6, 1}, {1, 2}}, {a, b}]",
      &[
        "Nearest::neard: The default distance function does not give a real numeric distance when applied to the point pair {a, b} and {6, 1}.",
      ],
    );
    reports(
      "Nearest[{1,2,3},a]",
      "Nearest[{1, 2, 3}, a]",
      &[
        "Nearest::neard: The default distance function does not give a real numeric distance when applied to the point pair a and 1.",
      ],
    );
    reports(
      "KeyDrop[{b},{b}]",
      "KeyDrop[{b}, {b}]",
      &[
        "KeyDrop::invru: The argument b is not a valid Association or a list of rules.",
      ],
    );
    reports(
      "NumericArray[{Sqrt[x],{8,4}}]",
      "NumericArray[{Sqrt[x], {8, 4}}]",
      &[
        "NumericArray::nata: Elements in {Sqrt[x], {8, 4}} are inconsistent with all supported types.",
      ],
    );
    reports(
      "Sum[x,a+b]",
      "Sum[x, a + b]",
      &[
        "Sum::vloc: The variable a + b cannot be localized so that it can be assigned to numerical values.",
      ],
    );
    reports(
      "LessEqualThan[3][3,3]",
      "LessEqualThan[3][3, 3]",
      &[
        "LessEqualThan::argx: LessEqualThan[3] called with 2 arguments; 1 argument is expected.",
      ],
    );
    reports(
      "GreaterThan[3][3,3]",
      "GreaterThan[3][3, 3]",
      &[
        "GreaterThan::argx: GreaterThan[3] called with 2 arguments; 1 argument is expected.",
      ],
    );
    reports(
      "GreaterEqualThan[1,2][3]",
      "GreaterEqualThan[1, 2][3]",
      &[
        "GreaterEqualThan::argx: GreaterEqualThan called with 2 arguments; 1 argument is expected.",
      ],
    );
    reports(
      "LessThan[3][]",
      "LessThan[3][]",
      &[
        "LessThan::argx: LessThan[3] called with 0 arguments; 1 argument is expected.",
      ],
    );
    reports(
      "MapAt[f,{a,b},{x}]",
      "MapAt[f, {a, b}, {x}]",
      &[
        "MapAt::pkspec1: The expression x cannot be used as a part specification.",
      ],
    );
    reports(
      "MapAt[f,{a,b},{{5}}]",
      "MapAt[f, {a, b}, {{5}}]",
      &["MapAt::partw: Part {5} of {a, b} does not exist."],
    );
    reports(
      "ChineseRemainder[{10,2,3},{10,2,3},{3,5,7}]",
      "ChineseRemainder[{10, 2, 3}, {10, 2, 3}, {3, 5, 7}]",
      &[
        "ChineseRemainder::int: Integer expected at position 3 in ChineseRemainder[{10, 2, 3}, {10, 2, 3}, {3, 5, 7}].",
      ],
    );
    reports(
      "ChineseRemainder[{1,2},{3,5},x]",
      "ChineseRemainder[{1, 2}, {3, 5}, x]",
      &[
        "ChineseRemainder::int: Integer expected at position 3 in ChineseRemainder[{1, 2}, {3, 5}, x].",
      ],
    );
    reports(
      "Cycles[{{1,2},{2,3}}]",
      "Cycles[{{1, 2}, {2, 3}}]",
      &[
        "Cycles::reppoint: Cycles[{{1, 2}, {2, 3}}] contains repeated integers.",
      ],
    );
    reports(
      r#"PermutationProduct[Cycles[{{1,"miss"}}],Cycles[{{2,3}}]]"#,
      "Cycles[{{1, miss}}]  Cycles[{{2, 3}}]",
      &[
        "PermutationProduct::perm: Cycles[{{1, miss}}] is not a valid permutation.",
      ],
    );
    reports(
      "PermutationProduct[Cycles[{{1,a}}],Cycles[{{2,3}}]]",
      "Cycles[{{1, a}}]  Cycles[{{2, 3}}]",
      &[
        "PermutationProduct::perm: Cycles[{{1, a}}] is not a valid permutation.",
      ],
    );
    reports(
      r#"ByteArray["a"]"#,
      "ByteArray[a]",
      &[
        "ByteArray::lend: The argument at position 1 in ByteArray[a] should be a vector of unsigned byte values or a Base64-encoded string.",
      ],
    );
    reports(
      "ByteArray[x]",
      "ByteArray[x]",
      &[
        "ByteArray::lend: The argument at position 1 in ByteArray[x] should be a vector of unsigned byte values or a Base64-encoded string.",
      ],
    );
    reports(
      "Refine[x,1>2]",
      "x",
      &["Refine::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "Refine[Sqrt[x^2],False]",
      "Sqrt[x^2]",
      &["Refine::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "IntegerExponent[2I]",
      "IntegerExponent[2*I]",
      &[
        "IntegerExponent::int: Integer expected at position 1 in IntegerExponent[2 I].",
      ],
    );
    reports(
      "IntegerExponent[2.5]",
      "IntegerExponent[2.5]",
      &[
        "IntegerExponent::int: Integer expected at position 1 in IntegerExponent[2.5].",
      ],
    );
    reports(
      "IntegerExponent[8,-2]",
      "IntegerExponent[8, -2]",
      &["IntegerExponent::ibase: Base -2 is not an integer greater than 1."],
    );
    reports(
      "BandpassFilter[{1},{0.1,0.3,100}]",
      "BandpassFilter[{1}, {0.1, 0.3, 100}]",
      &[
        "BandpassFilter::freq: {0.1, 0.3, 100} should be a vector of two non-negative, ordered real numbers or a list of such vectors.",
      ],
    );
    reports(
      "BandpassFilter[{1},x]",
      "BandpassFilter[{1}, x]",
      &[
        "BandpassFilter::freq: x should be a vector of two non-negative, ordered real numbers or a list of such vectors.",
      ],
    );
    reports(
      "LowpassFilter[{1,2,3},{1,2}]",
      "LowpassFilter[{1, 2, 3}, {1, 2}]",
      &[
        "LowpassFilter::freq: {1, 2} should be a non-negative real number or a vector of such numbers.",
      ],
    );
    reports(
      "HighpassFilter[{1,2,3},-1]",
      "HighpassFilter[{1, 2, 3}, -1]",
      &[
        "HighpassFilter::freq: -1 should be a non-negative real number or a vector of such numbers.",
      ],
    );
    reports(
      "FromCharacterCode[{-2,5}]",
      "FromCharacterCode[{-2, 5}]",
      &[
        "FromCharacterCode::notunicode: A character code, which should be a non-negative integer less than 1114112, is expected at position 1 in {-2, 5}.",
      ],
    );
    reports(
      "Sort[Subgraph[CycleGraph[5],{1,2}]]",
      "Sort[Graph[<2>, <1>]]",
      &[
        "Sort::normal: Nonatomic expression expected at position 1 in Sort[Graph[<2>, <1>]].",
      ],
    );
    reports(
      "Simplify[a,False]",
      "a",
      &["Simplify::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "Simplify[True,False]",
      "True",
      &["Simplify::fas: Warning: one or more assumptions evaluated to False."],
    );
    reports(
      "UnateQ[{x},x&&y]",
      "UnateQ[{x}, x && y]",
      &["UnateQ::bvar: x && y is not a valid Boolean variable."],
    );
    reports(
      "UnateQ[x,y&&z]",
      "UnateQ[x, y && z]",
      &["UnateQ::bvar: y && z is not a valid Boolean variable."],
    );
    reports(
      "UnateQ[True,True]",
      "UnateQ[True, True]",
      &["UnateQ::bvar: True is not a valid Boolean variable."],
    );
    reports(
      "UnateQ[x,True]",
      "UnateQ[x, True]",
      &["UnateQ::bvar: True is not a valid Boolean variable."],
    );
    reports(
      "BooleanCountingFunction[10^20,10^20]",
      "BooleanCountingFunction[100000000000000000000, 100000000000000000000]",
      &[
        "BooleanCountingFunction::intnm: Non-negative machine-sized integer expected at position 2 in BooleanCountingFunction.",
      ],
    );
    reports(
      "BooleanCountingFunction[2,-1]",
      "BooleanCountingFunction[2, -1]",
      &[
        "BooleanCountingFunction::intnm: Non-negative machine-sized integer expected at position 2 in BooleanCountingFunction.",
      ],
    );
    reports(
      "BooleanCountingFunction[-1,3]",
      "BooleanCountingFunction[-1, 3]",
      &[
        "BooleanCountingFunction::bspec: BooleanCountingFunction[-1, 3] is not a valid BooleanCountingFunction specification.",
      ],
    );
    reports(
      "RSolve[a[n+1]==a[n],a[n],3]",
      "RSolve[a[1 + n] == a[n], a[n], 3]",
      &["RSolve::dsvar: 3 cannot be used as a variable."],
    );
    reports(
      "Apart[1/((x^2+1)(x^2+4)),I]",
      "Apart[1/((1 + x^2)*(4 + x^2)), I]",
      &["General::ivar: I is not a valid variable."],
    );
    reports(
      r#"Limit[1/x,x->0,Direction->"foo"]"#,
      "Limit[x^(-1), x -> 0, Direction -> foo]",
      &[
        r#"Limit::ldir: The value of Direction -> foo should be a number, Reals, Complexes, "FromAbove", "FromBelow", "TwoSided" or a list of these."#,
      ],
    );
    reports(
      "x[[1]]",
      "x[[1]]",
      &[
        "Part::partd: Part specification x[[1]] is longer than depth of object.",
      ],
    );
    reports(
      "Reduce[x+1,x]",
      "Reduce[1 + x, x]",
      &[
        "Reduce::naqs: 1 + x is not a quantified system of equations and inequalities.",
      ],
    );
    reports(
      "Solve[x,x]",
      "Solve[x, x]",
      &[
        "Solve::naqs: x is not a quantified system of equations and inequalities.",
      ],
    );
    reports(
      "Solve[x==y,x,y]",
      "{{}}",
      &[
        "Solve::bdomv: Warning: y is not a valid domain specification. Assuming it is a variable to eliminate.",
      ],
    );
    reports(
      "Limit[1/x,x->0,Direction->a]",
      "Limit[x^(-1), x -> 0, Direction -> a]",
      &[
        r#"Limit::ldir: The value of Direction -> a should be a number, Reals, Complexes, "FromAbove", "FromBelow", "TwoSided" or a list of these."#,
      ],
    );
    reports(
      "Fourier[{1.,2.,3.},{{2}}]",
      "Fourier[{1., 2., 3.}, {{2}}]",
      &[
        "Fourier::partd1: Depth of object {1., 2., 3.} is not sufficient for the given part specification.",
      ],
    );
    reports(
      "Fourier[{1.,2.,3.},0]",
      "Fourier[{1., 2., 3.}, 0]",
      &[
        "Fourier::psl1: Position specification 0 in Fourier[{1., 2., 3.}, 0] is not applicable.",
      ],
    );
    reports(
      "MapAt[f,{{a,b},c},{{1,1,1}}]",
      "MapAt[f, {{a, b}, c}, {{1, 1, 1}}]",
      &["MapAt::partw: Part {1, 1, 1} of {{a, b}, c} does not exist."],
    );
    reports(
      "MapAt[f,{a,b},{{x}}]",
      "MapAt[f, {a, b}, {{x}}]",
      &[
        "MapAt::pkspec1: The expression x cannot be used as a part specification.",
      ],
    );
    reports(
      "MapAt[f,{a,b},x]",
      "MapAt[f, {a, b}, x]",
      &[
        "MapAt::psl: Position specification x in MapAt[f, {a, b}, x] is not a machine-sized integer or a list of machine-sized integers.",
      ],
    );
    reports(
      r#"MapAt[f,{a,b},{"k"}]"#,
      "MapAt[f, {a, b}, {k}]",
      &["MapAt::partw: Part {k} of {a, b} does not exist."],
    );
    reports(
      "MapAt[f,{a,b},{1.5}]",
      "MapAt[f, {a, b}, {1.5}]",
      &[
        "MapAt::pkspec1: The expression 1.5 cannot be used as a part specification.",
      ],
    );
    reports(
      "MapAt[f,{a,b},{{1},{x}}]",
      "MapAt[f, {a, b}, {{1}, {x}}]",
      &[
        "MapAt::pkspec1: The expression x cannot be used as a part specification.",
      ],
    );
  }

  // Cancel across constants, bounds on the variable in D, dsvar.
  #[test]
  fn cancel_and_piecewise_details() {
    for (input, expected) in [
      (
        "Cancel[(1+4Pi^2+8k Pi^2+4k^2 Pi^2)/(Pi^2(1+4(1+k)^2 Pi^2))]",
        "Pi^(-2)",
      ),
      (
        "Cancel[(2k+k^2+(1+4Pi^2)/(4Pi^2))/(1+4(1+k)^2Pi^2)]",
        "1/(4*Pi^2)",
      ),
      (
        "D[Piecewise[{{x^2,x>a}},1],x]",
        "Piecewise[{{2*x, a - x < 0}}, 0]",
      ),
      ("Limit[0^Floor[t],t->1]", "Indeterminate"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    reports(
      "DSolve[y'[x]==y[x],y[x],3]",
      "DSolve[Derivative[1][y][x] == y[x], y[x], 3]",
      &["DSolve::dsvar: 3 cannot be used as a variable."],
    );
    reports(
      "NDSolve[{y'[x]==y[x],y[0]==1},y,{Pi,0,1}]",
      "NDSolve[{Derivative[1][y][x] == y[x], y[0] == 1}, y, {Pi, 0, 1}]",
      &["NDSolve::dsvar: Pi cannot be used as a variable."],
    );
  }
}
