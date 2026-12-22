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
}
