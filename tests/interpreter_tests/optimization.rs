//! `Minimize`, `NMinimize`, `FindMinimum` and their kin. Iterative searches
//! are compared with a tolerance: their last digits are not wolframscript's.

use super::*;

/// The numbers of an output and the text between them.
fn split_numbers(s: &str) -> (Vec<f64>, Vec<String>) {
  let number =
    regex::Regex::new(r"-?\b[0-9]+(?:\.[0-9]*)?(?:`[0-9.]*)?(?:\*\^-?[0-9]+)?")
      .unwrap();
  let mut numbers = Vec::new();
  let mut text = Vec::new();
  let mut end = 0;
  for m in number.find_iter(s) {
    // The digit of a name such as `x1` is no number.
    if s[..m.start()].ends_with(|c: char| c.is_alphanumeric() || c == '#') {
      continue;
    }
    text.push(s[end..m.start()].to_string());
    end = m.end();
    let plain = m.as_str().split('`').next().unwrap().replace("*^", "e");
    numbers.push(plain.parse().unwrap());
  }
  text.push(s[end..].to_string());
  (numbers, text)
}

/// Asserts that `code` gives `expected`, its numbers to a relative (below 1
/// absolute) tolerance of `tolerance`.
fn assert_near(code: &str, expected: &str, tolerance: f64) {
  clear_state();
  let actual = interpret(code).unwrap();
  let (a, text_a) = split_numbers(&actual);
  let (e, text_e) = split_numbers(expected);
  assert!(
    text_a == text_e
      && a
        .iter()
        .zip(&e)
        .all(|(x, y)| (x - y).abs() <= tolerance * y.abs().max(1.0)),
    "{code}\n  gives    {actual}\n  expected {expected}"
  );
}

/// Issue #3982: an exact rational start is a starting value, not a second
/// variable.
mod rational_starting_values {
  use super::*;

  #[test]
  fn local_searches() {
    for (code, expected) in [
      (
        "FindMaximum[x (1 - x)^2, {x, 2/5}]",
        "{0.14814814814814806, {x -> 0.33333334181572133}}",
      ),
      (
        "FindMaximum[x (1 - x)^2, {x, 0.4}]",
        "{0.14814814814814806, {x -> 0.33333334181572133}}",
      ),
      ("FindMinimum[(x - 2)^2, {x, 3/2}]", "{0., {x -> 2.}}"),
      ("FindMinimum[(x - 2)^2, {x, 1}]", "{0., {x -> 2.}}"),
      ("FindRoot[x^2 - 2, {x, 3/2}]", "{x -> 1.4142135623730951}"),
      ("FindMinimum[(t - 7)^2 + 1, {t, -5/3}]", "{1., {t -> 7.}}"),
      (
        "FindMinimum[(x - 2)^2 + (y + 1)^2, {{x, 1/2}, {y, 2/3}}]",
        "{0., {x -> 2., y -> -1.}}",
      ),
      (
        "FindMinimum[(x - 2)^2 + (y + 1)^2, {x, 1/2}, {y, 2/3}]",
        "{0., {x -> 2., y -> -1.}}",
      ),
      (
        "FindMinimum[Cos[x], {x, 5/2, 0, 10}]",
        "{-1., {x -> 3.1415926535145804}}",
      ),
      (
        "FindMaximum[{x (1 - x)^2, 0 <= x <= 1}, {x, 2/5}]",
        "{0.1481481481481435, {x -> 0.3333334015274921}}",
      ),
      ("FindMinValue[(x - 2)^2 + 3, {x, 3/2}]", "3."),
      ("FindArgMin[(x - 2)^2 + 3, {x, 3/2}]", "{2.}"),
      ("FindMaxValue[5 - (x - 2)^2, {x, 3/2}]", "5."),
      ("FindArgMax[5 - (x - 2)^2, {x, 3/2}]", "{2.}"),
    ] {
      assert_near(code, expected, 1e-6);
    }
  }
}
