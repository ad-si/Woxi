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
}
