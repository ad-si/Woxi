//! `Minimize`, `NMinimize`, `FindMinimum` and their kin. Iterative searches
//! are compared with a tolerance: their last digits are not wolframscript's.

use super::case_helpers::assert_case;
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

/// Asserts the value of `code` and that it raises `message`.
fn assert_message(code: &str, value: &str, message: &str) {
  clear_state();
  let result = interpret_with_stdout(code).unwrap();
  assert_eq!(result.result, value, "{code}");
  assert!(
    result.warnings.iter().any(|w| w.contains(message)),
    "{code}: {:?}",
    result.warnings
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

/// Issue #4077: `NMinValue`, `NMaxValue`, `NArgMin` and `NArgMax` are the
/// parts of the `NMinimize` and `NMaximize` results, global searches.
mod numeric_value_and_position {
  use super::*;

  #[test]
  fn global_optimum() {
    for (code, expected) in [
      ("NMinValue[Cos[x], x]", "-1."),
      ("NMaxValue[Cos[x], x]", "1."),
      ("NMinValue[x^4 - 3 x^3 + x, x]", "-6.318427735806797"),
      ("NArgMin[x^4 - 3 x^3 + x, x]", "2.198265566947025"),
      (
        "NMaxValue[-(x - 5)^2 (x + 1)^2 + x, x]",
        "5.006912588358313",
      ),
      ("NArgMax[-(x - 5)^2 (x + 1)^2 + x, x]", "5.014073502465041"),
      (
        "NMinValue[{x^4 - 3 x^3 + x, x > 0}, x]",
        "-6.318427735806793",
      ),
      ("NMinValue[{Cos[x], x > -5, x < 5}, x]", "-1."),
      ("NMinValue[{Cos[x], 0 <= x <= 5}, x]", "-1."),
      ("NMinValue[Cos[x], {x}]", "-1."),
      ("NMinValue[(x y - 3)^2 + 1, {x, y}]", "1."),
      ("NMaxValue[1 - (x y - 3)^2, {x, y}]", "1."),
      ("NMinValue[x^2, x, Method -> \"NelderMead\"]", "0."),
      ("NArgMin[(x - 2)^2, x, WorkingPrecision -> 20]", "2."),
    ] {
      assert_near(code, expected, 1e-4);
    }
    assert_case("Abs[Cos[NArgMin[Cos[x], x]] + 1] < 10^-8", "True");
  }

  /// A bare variable gives a number, a list of variables a list.
  #[test]
  fn shape_of_the_position() {
    for (code, expected) in [
      ("NArgMin[(x - 2)^2, x]", "2."),
      ("NArgMin[(x - 2)^2, {x}]", "{2.}"),
      ("NArgMin[(x - 2)^2, {x, 0, 10}]", "2."),
      ("NArgMin[(x - 2)^2, {{x, 0, 10}}]", "{2.}"),
      (
        "NArgMin[(x - 2)^2 + (y - 1)^2, {{x, 0, 10}, y}]",
        "{2., 1.}",
      ),
      ("NArgMin[(x[1] - 2)^2, x[1]]", "2."),
    ] {
      assert_near(code, expected, 1e-6);
    }
  }

  /// Without an optimum, the message names the calling function.
  #[test]
  fn messages() {
    for (code, value, message) in [
      (
        "NMinValue[x^3, x]",
        "-Infinity",
        "NMinValue::ubnd: The problem is unbounded.",
      ),
      (
        "NArgMax[x + Abs[x], x]",
        "Indeterminate",
        "NArgMax::ubnd: The problem is unbounded.",
      ),
      (
        "NArgMin[{x + y, x + y >= 1, x + y <= 0}, {x, y}]",
        "{Indeterminate, Indeterminate}",
        "NArgMin::nsol: There are no points that satisfy the constraints {x + y >= 1, x + y <= 0}.",
      ),
      (
        "NMinValue[(x - 2)^2 + 1, x, Integers]",
        "NMinValue[1 + (-2 + x)^2, x, Integers]",
        "NMinValue::ivar: Integers is not a valid variable.",
      ),
    ] {
      assert_message(code, value, message);
    }
  }
}

/// Issue #4072: a linear program without a finite optimum is reported as
/// unbounded.
mod unbounded_linear_programs {
  use super::*;

  #[test]
  fn coupled_constraints() {
    for (head, problem, infinity) in [
      (
        "NMaximize",
        "{2 x - y, x + y >= 1, x >= 0, y >= 0}, {x, y}",
        "Infinity",
      ),
      (
        "NMinimize",
        "{-5 x + y, 3 x + y >= 1, x >= 0, y >= 0}, {x, y}",
        "-Infinity",
      ),
      ("NMinimize", "{2 x + 3 y, x > y + 1}, {x, y}", "-Infinity"),
      (
        "NMinimize",
        "{-x - 2 y, x - y <= 1, x >= 0, y >= 0}, {x, y}",
        "-Infinity",
      ),
      (
        "NMinimize",
        "{1.5 x - 2.5 y, x + y >= 1.25, x >= 0}, {x, y}",
        "-Infinity",
      ),
    ] {
      assert_message(
        &format!("{head}[{problem}]"),
        &format!("{{{infinity}, {{x -> Indeterminate, y -> Indeterminate}}}}"),
        &format!(
          "{head}::dinfeas: The dual appears to be infeasible, which implies that the primal optimization is either unbounded or infeasible."
        ),
      );
    }
    assert_message(
      "NMinimize[{-x + 4 y + 5 z, -2 x + y + 4 z <= -3, x >= 0, y >= 0, z >= 0}, {x, y, z}]",
      "{-Infinity, {x -> Indeterminate, y -> Indeterminate, z -> Indeterminate}}",
      "NMinimize::dinfeas",
    );
  }

  #[test]
  fn bounds_and_integers() {
    for problem in [
      "{-x - y, x >= 0, y >= 0}",
      "{-x, x + y <= 5, Element[x | y, Integers]}",
      "{-x - y, 2 x + y >= 3, x >= 0, y >= 0, Element[x | y, Integers]}",
    ] {
      assert_message(
        &format!("NMinimize[{problem}, {{x, y}}]"),
        "{-Infinity, {x -> Indeterminate, y -> Indeterminate}}",
        "NMinimize::ubnd: The problem is unbounded.",
      );
    }
  }

  #[test]
  fn value_and_position() {
    let problem = "{-x - 2 y, x - y <= 1, x >= 0, y >= 0}, {x, y}";
    assert_message(
      &format!("NMinValue[{problem}]"),
      "-Infinity",
      "NMinValue::dinfeas",
    );
    assert_message(
      &format!("NArgMin[{problem}]"),
      "{Indeterminate, Indeterminate}",
      "NArgMin::dinfeas",
    );
  }

  /// Bounded and infeasible problems keep their answers; a chain of
  /// comparisons and a strict inequality are linear constraints, too.
  #[test]
  fn bounded_and_infeasible() {
    for (code, expected) in [
      (
        "NMinimize[{x + 2 y, x + y > 1, x >= 0, y >= 0}, {x, y}]",
        "{1., {x -> 1., y -> 0.}}",
      ),
      (
        "NMaximize[{3 x + y, 1 <= x + y <= 4, 0 <= x <= 3, y >= 0}, {x, y}]",
        "{10., {x -> 3., y -> 1.}}",
      ),
      ("NMinValue[{x + y, x + y > 1}, {x, y}]", "1."),
    ] {
      assert_near(code, expected, 1e-6);
    }
    assert_message(
      "NMinimize[{x + y, x + y >= 1, x + y <= 0}, {x, y}]",
      "{Infinity, {x -> Indeterminate, y -> Indeterminate}}",
      "NMinimize::nsol: There are no points that satisfy the constraints {x + y >= 1, x + y <= 0}.",
    );
  }
}

/// Issue #4065: the units of the objective and the constraints do not
/// matter to the search, and it stays where the problem is defined.
mod coupled_constraints {
  use super::*;

  #[test]
  fn large_objectives() {
    for (code, value) in [
      (
        "NMaxValue[{x y, x y/1000 <= 1, 1 <= x <= 100, 1 <= y <= 100}, {x, y}]",
        "1000.",
      ),
      (
        "NMinValue[{x y, 100/(x y) <= 1, 1 <= x <= 1000, 1 <= y <= 1000}, {x, y}]",
        "100.",
      ),
      (
        "NMinValue[{1000 x y, 4/(x y) <= 1, 1 <= x <= 5, 1 <= y <= 5}, {x, y}]",
        "4000.",
      ),
      (
        "NMinValue[{50 x y, 4/(x y) <= 1, 1 <= x <= 5, 1 <= y <= 5}, {x, y}]",
        "200.",
      ),
      (
        "NMinValue[{b d, 10 - 366000000/(b d^2) >= 0, 1.2 - 189000/(b d) >= 0, 3 b - d >= 0, 100 <= b <= 500, 150 <= d <= 1000}, {b, d}]",
        "157500.",
      ),
    ] {
      assert_near(code, value, 1e-7);
    }
  }

  #[test]
  fn scaling_the_objective_keeps_the_position() {
    for factor in ["10^12", "10^6", "1", "10^-9"] {
      assert_near(
        &format!(
          "NArgMin[{{{factor} (x + y), x y >= 1, x >= 0, y >= 0}}, {{x, y}}]"
        ),
        "{1., 1.}",
        1e-5,
      );
    }
    assert_near(
      "NMinimize[{x + y, x y >= 10^8, x >= 0, y >= 0}, {x, y}]",
      "{20000., {x -> 10000., y -> 10000.}}",
      1e-5,
    );
  }

  #[test]
  fn known_problems() {
    for (code, expected) in [
      (
        "NMinimize[{x1 x4 (x1 + x2 + x3) + x3, x1 x2 x3 x4 >= 25, x1^2 + x2^2 + x3^2 + x4^2 == 40, 1 <= x1 <= 5, 1 <= x2 <= 5, 1 <= x3 <= 5, 1 <= x4 <= 5}, {x1, x2, x3, x4}]",
        "{17.01401728915, {x1 -> 1., x2 -> 4.7429996, x3 -> 3.8211499, x4 -> 1.3794083}}",
      ),
      (
        "NMinimize[{100 (y - x^2)^2 + (1 - x)^2, x^2 + y^2 <= 1}, {x, y}]",
        "{0.04567480871, {x -> 0.78641515, y -> 0.61769831}}",
      ),
      (
        "NMinimize[{(x - 1000)^2 + (y - 2000)^2, x^2 + y^2 <= 1}, {x, y}]",
        "{4995528.864045, {x -> 0.4472136, y -> 0.8944272}}",
      ),
      (
        "NMaximize[{5000 x + 7000 y, x^2 + y^2 <= 4}, {x, y}]",
        "{17204.6505, {x -> 1.1624764, y -> 1.6274669}}",
      ),
      (
        "NMinimize[{x^2 + y^2 + z^2, x y z == 1000, x > 0, y > 0, z > 0}, {x, y, z}]",
        "{300., {x -> 10., y -> 10., z -> 10.}}",
      ),
      (
        "NMinimize[{2 Pi r^2 + 2 Pi r h, Pi r^2 h == 355, r > 0, h > 0}, {r, h}]",
        "{277.54732, {r -> 3.8372, h -> 7.6744}}",
      ),
      // Kinks.
      (
        "NMinimize[{Max[x, y], x + y >= 2, x^2 + y^2 <= 10}, {x, y}]",
        "{1., {x -> 1., y -> 1.}}",
      ),
      // Of equally good points the lexicographically least.
      (
        "NMinimize[{x y, x^2 + y^2 <= 4}, {x, y}]",
        "{-2., {x -> -1.4142136, y -> 1.4142136}}",
      ),
      (
        "NMinimize[{Abs[x] + Abs[y], x y >= 1}, {x, y}]",
        "{2., {x -> -1., y -> -1.}}",
      ),
      // Two valleys among many, and a variable nothing depends on.
      (
        "NMinValue[{2 x + 7 z^2 + 3 Exp[x/3] - 2 x + 4 z, -z^2 - 5 Sin[x] == 2, -10 <= x <= 10, -10 <= y <= 10, -10 <= z <= 10}, {x, y, z}]",
        "-0.4218384070868042",
      ),
    ] {
      assert_near(code, expected, 1e-4);
    }
  }

  /// The equation fixes a variable: its value is a machine number, too.
  #[test]
  fn eliminated_variable() {
    assert_near(
      "NMinimize[{(x - 1)^2, 3 y == -2, -3 <= x <= 3}, {x, y}]",
      "{0., {x -> 1., y -> -0.6666666666666666}}",
      1e-9,
    );
  }

  #[test]
  fn no_optimum() {
    assert_message(
      "NMinimize[{x + y, x^2 + y^2 <= -1}, {x, y}]",
      "{Infinity, {x -> Indeterminate, y -> Indeterminate}}",
      "                                                                    2    2\nNMinimize::nsol: There are no points that satisfy the constraints {x  + y  <= -1}.",
    );
    assert_message(
      "NMinimize[{-x, x >= y^2}, {x, y}]",
      "{-Infinity, {x -> Indeterminate, y -> Indeterminate}}",
      "NMinimize::ubnd: The problem is unbounded.",
    );
  }
}

/// Issue #4064: a constrained `FindMinimum` ends in a local minimum, also
/// when it has to leave a bound again or an equation's curve turns back.
mod constrained_local_search {
  use super::*;

  #[test]
  fn leaves_a_bound_again() {
    for (code, expected) in [
      (
        "FindMinimum[{11 x^2 + 6 x y + 16 x z + 2 y^2 + 4 y z + 18 z^2 + 8 x - 6 y + 7 z, 3 x + 4 y + 2 z >= 4}, {{x, 2.9}, {y, 0.1}, {z, 0.3}}]",
        "{-15.6155063, {x -> -1.3101266, y -> 3.4620253, z -> 0.0031646}}",
      ),
      (
        "FindMaximum[{x y, x + 2 y <= 4, x >= 0, y >= 0}, {{x, 1}, {y, 1}}]",
        "{2., {x -> 2., y -> 1.}}",
      ),
      (
        "FindMinimum[{-x - y, x^2 + y^2 <= 1, x >= 0.9}, {{x, 0.95}, {y, -0.2}}]",
        "{-1.3358899, {x -> 0.9, y -> 0.4358899}}",
      ),
    ] {
      assert_near(code, expected, 1e-5);
    }
  }

  #[test]
  fn follows_the_curve_of_an_equation() {
    for (code, expected) in [
      (
        "FindMinimum[{x + y, x^2 + y^2 == 2}, {{x, 0.5}, {y, 1.2}}]",
        "{-2., {x -> -1., y -> -1.}}",
      ),
      (
        "FindMinimum[{x + y, x^2 + y^2 == 2}, {{x, 1.2}, {y, 0.5}}]",
        "{-2., {x -> -1., y -> -1.}}",
      ),
      (
        "FindArgMin[{x + y, x^2 + y^2 == 2}, {{x, 0.5}, {y, 1.2}}]",
        "{-1., -1.}",
      ),
      (
        "FindMinimum[{(x - 4)^2 + (y - 3)^2, x^2 + y^2 == 9}, {{x, -1}, {y, -1}}]",
        "{4., {x -> 2.4, y -> 1.8}}",
      ),
      (
        "FindMinimum[{(x - 1)^2 + (y - 2)^2 + (z - 3)^2, x^2 + y^2 + z^2 == 1}, {{x, -1}, {y, 0}, {z, 0}}]",
        "{7.5166852, {x -> 0.2672612, y -> 0.5345225, z -> 0.8017837}}",
      ),
      (
        "FindMinimum[{z, x^2 + y^2 + z^2 == 1, x + y + z == 0}, {{x, 0.5}, {y, 0.4}, {z, 0.3}}]",
        "{-0.8164966, {x -> 0.4082483, y -> 0.4082483, z -> -0.8164966}}",
      ),
    ] {
      assert_near(code, expected, 1e-5);
    }
  }

  /// Problem 71 of Hock and Schittkowski.
  #[test]
  fn equation_and_inequality() {
    for start in ["2.6, 2.6, 2.6, 2.6", "1, 5, 5, 1"] {
      assert_near(
        &format!(
          "FindMinimum[{{x1 x4 (x1 + x2 + x3) + x3, x1 x2 x3 x4 >= 25, x1^2 + x2^2 + x3^2 + x4^2 == 40, 1 <= x1 <= 5, 1 <= x2 <= 5, 1 <= x3 <= 5, 1 <= x4 <= 5}}, Transpose[{{{{x1, x2, x3, x4}}, {{{start}}}}}]]"
        ),
        "{17.0140173, {x1 -> 1., x2 -> 4.7429996, x3 -> 3.82115, x4 -> 1.3794083}}",
        1e-5,
      );
    }
  }

  #[test]
  fn constraint_that_never_holds() {
    assert_message(
      "FindMinimum[{x^2 + y^2, 3 y - 3 y <= -2}, {{x, 1}, {y, 1}}]",
      "FindMinimum[{x^2 + y^2, 3*y - 3*y <= -2}, {{x, 1}, {y, 1}}]",
      "FindMinimum::eqineq: Constraints in {False} are not all equality",
    );
  }
}

/// Issue #4070: from a start where the Hessian is not positive definite the
/// search takes bounded steps instead of running off.
mod start_without_convexity {
  use super::*;

  #[test]
  fn curve_fits() {
    for (code, expected) in [
      (
        "FindMinimum[(1 - a/(b + 1))^2 + (2 - 3 a/(b + 3))^2, {{a, 1}, {b, 1}}]",
        "{0., {a -> 4., b -> 3.}}",
      ),
      (
        "FindMinimum[(1 - a/(b + 1))^2 + (2 - 3 a/(b + 3))^2, {a, b}]",
        "{0., {a -> 4., b -> 3.}}",
      ),
      (
        "FindMinimum[(1 - a/(1 + b))^2 + (2 - 3 a/(3 + b))^2 + (2.5 - 5 a/(5 + b))^2 + (3 - 9 a/(9 + b))^2, {{a, 2}, {b, 2}}]",
        "{0., {a -> 4., b -> 3.}}",
      ),
      (
        "FindMinimum[(1.3 - a (1 - Exp[-b]))^2 + (2.3 - a (1 - Exp[-2 b]))^2 + (3.5 - a (1 - Exp[-4 b]))^2 + (4.5 - a (1 - Exp[-8 b]))^2, {{a, 1}, {b, 0.1}}]",
        "{0.000657446, {a -> 4.8984267, b -> 0.3138477}}",
      ),
      (
        "FindMinimum[(2 - a)^2 + (2.8284 - a 2^b)^2 + (4 - a 4^b)^2 + (5.6569 - a 8^b)^2, {{a, 5}, {b, 1}}]",
        "{0., {a -> 1.999981, b -> 0.500008}}",
      ),
    ] {
      assert_near(code, expected, 1e-5);
    }
  }

  /// The search ends in the valley the start leads to.
  #[test]
  fn nearest_valley() {
    for (code, expected) in [
      (
        "FindMinimum[(x^2 + y - 11)^2 + (x + y^2 - 7)^2, {{x, 0}, {y, 0}}]",
        "{0., {x -> 3., y -> 2.}}",
      ),
      (
        "FindMinimum[(x^2 + y - 11)^2 + (x + y^2 - 7)^2, {{x, -1}, {y, 1}}]",
        "{0., {x -> -2.8051181, y -> 3.1313125}}",
      ),
      (
        "FindMinimum[x^4 - 3 x y + y^4, {{x, -0.5}, {y, 0.1}}]",
        "{-1.125, {x -> -0.8660254, y -> -0.8660254}}",
      ),
      (
        "FindMinimum[Cos[x] Cos[y], {{x, 0.2}, {y, 0.1}}]",
        "{-1., {x -> 3.1415927, y -> 0.}}",
      ),
      (
        "FindMinimum[Sin[x] + Cos[y] + (x^2 + y^2)/20, {{x, 2}, {y, 0.5}}]",
        "{-0.5437523, {x -> 4.2710953, y -> 2.8523419}}",
      ),
    ] {
      assert_near(code, expected, 1e-5);
    }
  }

  /// Within bounds, the search goes on along the bound it reaches.
  #[test]
  fn bounded_variables() {
    for (code, expected) in [
      (
        "FindMinimum[(1 - a/(b + 1))^2 + (2 - 3 a/(b + 3))^2, {{a, 1, 0, 10}, {b, 1, 0, 10}}]",
        "{0., {a -> 4., b -> 3.}}",
      ),
      (
        "FindMinimum[(1 - a/(b + 1))^2 + (2 - 3 a/(b + 3))^2, {{a, 1, 0, 3}, {b, 1, 0, 10}}]",
        "{0.01923789, {a -> 3., b -> 1.7320508}}",
      ),
      (
        "FindMinimum[(x - 3)^2 + (y - 4)^2 + x y, {{x, 0, -1, 1}, {y, 0, -1, 1}}]",
        "{14., {x -> 1., y -> 1.}}",
      ),
    ] {
      assert_near(code, expected, 1e-5);
    }
  }
}

/// Issue #4066: without constraints, the exact optimizers give the exact
/// global optimum or leave the call alone.
mod exact_without_constraints {
  use super::*;

  #[test]
  fn no_exact_solution() {
    for (code, expected) in [
      (
        "Minimize[(x - 20)^2 + Cosh[y - x/10] + y^2, {x, y}]",
        "Minimize[(-20 + x)^2 + y^2 + Cosh[x/10 - y], {x, y}]",
      ),
      (
        "Minimize[x^2 + y^2 + Sin[x] + Sin[y], {x, y}]",
        "Minimize[x^2 + y^2 + Sin[x] + Sin[y], {x, y}]",
      ),
    ] {
      assert_case(code, expected);
    }
  }

  /// Wolfram leaves these unevaluated, though it finds the minimum of
  /// `E^x + x^2 + (y - x)^2`. The closed form has to be the true minimum.
  #[test]
  fn solutions_with_product_logs() {
    for (code, expected) in [
      (
        "N[Minimize[(x - 20)^2 + Exp[x/10] + x + (y - x)^2, {x, y}]]",
        "{26.6593290353174, {x -> 19.160303242584, y -> 19.160303242584}}",
      ),
      (
        "N[Maximize[-(x - 20)^2 - Exp[x/10] - x - (y - x)^2, {x, y}]]",
        "{-26.6593290353174, {x -> 19.160303242584, y -> 19.160303242584}}",
      ),
      (
        "N[ArgMin[(x - 20)^2 + Exp[x/10] + x + (y - x)^2, {x, y}]]",
        "{19.160303242584, 19.160303242584}",
      ),
    ] {
      assert_near(code, expected, 1e-10);
    }
  }

  /// A machine number in the objective asks for a numeric answer.
  #[test]
  fn inexact_objective() {
    assert_near(
      "Minimize[(x - 20)^2 + Exp[x/10.] + x + (y - x)^2, {x, y}]",
      "{26.6593290, {x -> 19.1603032, y -> 19.1603032}}",
      1e-5,
    );
  }

  #[test]
  fn sums_of_one_variable_each() {
    for (code, expected) in [
      (
        "Minimize[Sin[3 Pi x]^2 + (x - 1)^2 + (y - 1)^2, {x, y}]",
        "{0, {x -> 1, y -> 1}}",
      ),
      ("MinValue[1 - Cos[2 Pi x] + (x - 3)^2 + y^2, {x, y}]", "0"),
      (
        "Minimize[Exp[x] - x + y^2 - y, {x, y}]",
        "{3/4, {x -> 0, y -> 1/2}}",
      ),
      (
        "Minimize[Abs[x - 1] + Abs[y - 2], {x, y}]",
        "{0, {x -> 1, y -> 2}}",
      ),
      ("MinValue[Sin[x] + Sin[y], {x, y}]", "-2"),
    ] {
      assert_case(code, expected);
    }
    assert_message(
      "Minimize[Exp[x] + y^2, {x, y}]",
      "{0, {x -> Indeterminate, y -> Indeterminate}}",
      "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
    );
  }

  #[test]
  fn exponentials() {
    for (code, expected) in [
      (
        "Minimize[Exp[x + y] + Exp[x - y] + Exp[-x], {x, y}]",
        "{2*Sqrt[2], {x -> -1/2*Log[2], y -> 0}}",
      ),
      (
        "Minimize[Exp[x] + Exp[-x] + y^2, {x, y}]",
        "{2, {x -> 0, y -> 0}}",
      ),
    ] {
      assert_case(code, expected);
    }
  }

  #[test]
  fn polynomials() {
    for (code, expected) in [
      (
        "Minimize[x^4 + y^4 - 3 x y, {x, y}]",
        "{-9/8, {x -> -1/2*Sqrt[3], y -> -1/2*Sqrt[3]}}",
      ),
      (
        "Minimize[x^4 + y^4 - x^2 - y^2, {x, y}]",
        "{-1/2, {x -> -(1/Sqrt[2]), y -> -(1/Sqrt[2])}}",
      ),
      (
        "Maximize[1/(x^2 + y^2 + 1), {x, y}]",
        "{1, {x -> 0, y -> 0}}",
      ),
      ("Minimize[(x - y)^2, {x, y}]", "{0, {x -> 0, y -> 0}}"),
      ("Minimize[(x + y - 1)^2, {x, y}]", "{0, {x -> 0, y -> 1}}"),
    ] {
      assert_case(code, expected);
    }
  }

  /// A saddle point is no minimum.
  #[test]
  fn not_attained() {
    for (code, value) in [
      (
        "Minimize[x^3 + y^2 + x y, {x, y}]",
        "{-Infinity, {x -> Indeterminate, y -> Indeterminate}}",
      ),
      (
        "Minimize[(x y - 1)^2 + x^2, {x, y}]",
        "{0, {x -> Indeterminate, y -> Indeterminate}}",
      ),
      (
        "Minimize[1/(x^2 + y^2 + 1), {x, y}]",
        "{0, {x -> Indeterminate, y -> Indeterminate}}",
      ),
    ] {
      assert_message(
        code,
        value,
        "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
      );
    }
  }

  #[test]
  fn numeric_search_with_many_valleys() {
    for (code, expected) in [
      (
        "NMinimize[Sin[3 Pi x]^2 + (x - 1)^2 (1 + Sin[3 Pi y]^2) + (y - 1)^2 (1 + Sin[2 Pi y]^2), {x, y}]",
        "{0., {x -> 1., y -> 1.}}",
      ),
      (
        "NMinimize[Sin[x]^2 + (x - 1)^2 (1 + Sin[y]^2) + (y - 1)^2 (1 + Sin[y]^2), {x, y}]",
        "{0.5676367726, {x -> 0.7071096897, y -> 0.9762383642}}",
      ),
    ] {
      assert_near(code, expected, 1e-6);
    }
  }
}

/// Issue #4061: exact optima under constraints.
mod exact_with_constraints {
  use super::*;

  #[test]
  fn polynomials() {
    for (code, expected) in [
      (
        "Minimize[{x y, x^2 + y^2 <= 4}, {x, y}]",
        "{-2, {x -> -Sqrt[2], y -> Sqrt[2]}}",
      ),
      (
        "Maximize[{x y, x^2 + y^2 <= 4}, {x, y}]",
        "{2, {x -> -Sqrt[2], y -> -Sqrt[2]}}",
      ),
      (
        "Maximize[{x^2 + y^2, x^2 + y^2 <= 1}, {x, y}]",
        "{1, {x -> 0, y -> -1}}",
      ),
      (
        "Minimize[{x y, -1 <= x <= 1, -1 <= y <= 1}, {x, y}]",
        "{-1, {x -> -1, y -> 1}}",
      ),
      (
        "Minimize[{x + y, x^2 + y^2 == 2}, {x, y}]",
        "{-2, {x -> -1, y -> -1}}",
      ),
      (
        "Minimize[{x^2 + y^2, x y >= 1}, {x, y}]",
        "{2, {x -> -1, y -> -1}}",
      ),
      (
        "Minimize[{(x - 3)^2 + (y - 2)^2, x^2 + y^2 <= 1}, {x, y}]",
        "{(-2 + 2/Sqrt[13])^2 + (-3 + 3/Sqrt[13])^2, {x -> 3/Sqrt[13], y -> 2/Sqrt[13]}}",
      ),
      (
        "Minimize[{(x - 3)^2 + (y - 2)^2, x + y <= 1, x >= 0, y >= 0}, {x, y}]",
        "{8, {x -> 1, y -> 0}}",
      ),
      (
        "Maximize[{x + y + z, x^2 + y^2 + z^2 <= 1}, {x, y, z}]",
        "{Sqrt[3], {x -> 1/Sqrt[3], y -> 1/Sqrt[3], z -> 1/Sqrt[3]}}",
      ),
      (
        "Maximize[{x y z, x + y + z == 1, x >= 0, y >= 0, z >= 0}, {x, y, z}]",
        "{1/27, {x -> 1/3, y -> 1/3, z -> 1/3}}",
      ),
      (
        "Minimize[{x, x^2 + y^2 <= 1, y >= 1/2}, {x, y}]",
        "{-1/2*Sqrt[3], {x -> -1/2*Sqrt[3], y -> 1/2}}",
      ),
      (
        "Minimize[{x^2 y, x^2 + y^2 == 3}, {x, y}]",
        "{-2, {x -> -Sqrt[2], y -> -1}}",
      ),
      (
        "Minimize[{x/y, 1 <= x <= 2, 1 <= y <= 3}, {x, y}]",
        "{1/3, {x -> 1, y -> 3}}",
      ),
      ("MaxValue[{x y, x^2 + y^2 <= 4}, {x, y}]", "2"),
      (
        "ArgMin[{x y, x^2 + y^2 <= 4}, {x, y}]",
        "{-Sqrt[2], Sqrt[2]}",
      ),
    ] {
      assert_case(code, expected);
    }
  }

  /// The points of an optimum of higher degree are `Root` objects.
  #[test]
  fn roots() {
    assert_case(
      "ArgMax[{x^2 + 2 x - 3 y, x^2 + y^2 <= 1, x + y >= 0}, {x, y}][[1]]",
      "Root[-4 - 8*#1 + 9*#1^2 + 8*#1^3 + 4*#1^4 & , 2, 0]",
    );
    assert_near(
      "N[Minimize[{x^2 + 4 x y + 2 y^2 + x, x^2 + y^2 <= 4}, {x, y}]]",
      "{-3.8445383857, {x -> -1.6192428382, y -> 1.1739048645}}",
      1e-8,
    );
  }

  /// The set where two constraints touch is a single point.
  #[test]
  fn touching_constraints() {
    for (code, expected) in [
      (
        "Minimize[{x - 3 y, x^2 + y^2 <= 1, x <= -1}, {x, y}]",
        "{-1, {x -> -1, y -> 0}}",
      ),
      (
        "Minimize[{-4 x - 4 y, x^2 + y^2 <= 9, 3 y == y^2}, {x, y}]",
        "{-12, {x -> 0, y -> 3}}",
      ),
    ] {
      assert_case(code, expected);
    }
  }

  #[test]
  fn kinks_and_alternatives() {
    for (code, expected) in [
      (
        "Minimize[{Abs[x - y] + (x - 2)^2, x^2 + y^2 <= 2}, {x, y}]",
        "{1, {x -> 1, y -> 1}}",
      ),
      (
        "Minimize[{Max[x, y], x + y >= 2}, {x, y}]",
        "{1, {x -> 1, y -> 1}}",
      ),
      (
        "Minimize[Max[x, y] + x^2 + y^2, {x, y}]",
        "{-1/8, {x -> -1/4, y -> -1/4}}",
      ),
      (
        "Minimize[{x^2 + y^2, x + y >= 1 || x - y >= 3}, {x, y}]",
        "{1/2, {x -> 1/2, y -> 1/2}}",
      ),
      (
        "Minimize[{x + y, x^2 + y^2 <= 1 || (x - 4)^2 + y^2 <= 1}, {x, y}]",
        "{-Sqrt[2], {x -> -(1/Sqrt[2]), y -> -(1/Sqrt[2])}}",
      ),
    ] {
      assert_case(code, expected);
    }
  }

  const NO_MINIMUM: &str = "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.";
  const NO_MAXIMUM: &str = "Maximize::natt: The maximum is not attained at any point satisfying the given constraints.";

  #[test]
  fn unbounded() {
    for code in [
      "Minimize[{-x - y, x >= 0, y >= 0}, {x, y}]",
      "Minimize[{-x - y, x - 2 y <= 3, x >= 0, y >= 0}, {x, y}]",
      "Minimize[{x + y, x <= y^2}, {x, y}]",
      "Minimize[{x + y, x^2 + y^2 >= 1}, {x, y}]",
    ] {
      assert_message(
        code,
        "{-Infinity, {x -> Indeterminate, y -> Indeterminate}}",
        NO_MINIMUM,
      );
    }
    for (code, value, message) in [
      (
        "Minimize[{1/(x - 1), x < 1}, x]",
        "{-Infinity, {x -> 1}}",
        NO_MINIMUM,
      ),
      (
        "Minimize[{1/((x - 1) (x - 2)), 0 <= x <= 5}, x]",
        "{-Infinity, {x -> 1}}",
        NO_MINIMUM,
      ),
      (
        "Minimize[{Log[x], 0 < x < 1}, x]",
        "{-Infinity, {x -> 0}}",
        NO_MINIMUM,
      ),
      (
        "Maximize[{1/(x - 1), x > 1}, x]",
        "{Infinity, {x -> 1}}",
        NO_MAXIMUM,
      ),
      (
        "Minimize[{E^x, x < 0}, x]",
        "{0, {x -> -Infinity}}",
        NO_MINIMUM,
      ),
      (
        "Minimize[{-x^2, (x >= 2 || x <= -3) && x < 5}, x]",
        "{-Infinity, {x -> -Infinity}}",
        NO_MINIMUM,
      ),
    ] {
      assert_message(code, value, message);
    }
  }

  #[test]
  fn contradictory_constraints() {
    for (code, value, message) in [
      (
        "Minimize[{x + y, x + y >= 1, x + y <= 0}, {x, y}]",
        "{Infinity, {x -> Indeterminate, y -> Indeterminate}}",
        "Minimize::infeas: There are no values of {x, y} for which the constraints x + y >= 1 && x + y <= 0 are satisfied and the objective function x + y is real valued.",
      ),
      (
        "Maximize[{x + y, x^2 + y^2 <= 4, x y >= 3}, {x, y}]",
        "{-Infinity, {x -> Indeterminate, y -> Indeterminate}}",
        "                                                                           2    2\nMaximize::infeas: There are no values of {x, y} for which the constraints x  + y  <= 4 && x y >= 3 are satisfied and the objective function x + y is real valued.",
      ),
      (
        "Minimize[{x, x > 3, x < 2}, x]",
        "{Infinity, {x -> Indeterminate}}",
        "Minimize::infeas: There are no values of {x} for which the constraints x > 3 && x < 2 are satisfied and the objective function x is real valued.",
      ),
      (
        "Minimize[{x, 3 <= 1}, x]",
        "{Infinity, {x -> Indeterminate}}",
        "Minimize::infeas: There are no values of {x} for which the constraints False are satisfied and the objective function x is real valued.",
      ),
    ] {
      assert_message(code, value, message);
    }
  }

  #[test]
  fn open_region() {
    for (code, value, message) in [
      (
        "Maximize[{x - y, x^2 + y^2 < 1}, {x, y}]",
        "{Sqrt[2], {x -> 1/Sqrt[2], y -> -(1/Sqrt[2])}}",
        "Maximize::wksol: Warning: there is no maximum in the region in which the objective function is defined and the constraints are satisfied; a result on the boundary will be returned.",
      ),
      (
        "Maximize[{Sin[x]/x, 0 < x < 1}, x]",
        "{1, {x -> 0}}",
        "Maximize::wksol: Warning: there is no maximum in the region in which the objective function is defined and the constraints are satisfied; a result on the boundary will be returned.",
      ),
      (
        "Minimize[{x^2, x != 0}, x]",
        "{0, {x -> 0}}",
        "Minimize::wksol: Warning: there is no minimum in the region in which the objective function is defined and the constraints are satisfied; returning a result on the boundary.",
      ),
    ] {
      assert_message(code, value, message);
    }
  }

  #[test]
  fn one_variable() {
    for (code, expected) in [
      (
        "Minimize[{Abs[x - 1] + Abs[x - 2] + Abs[x - 6], -20 <= x <= 20}, x]",
        "{5, {x -> 2}}",
      ),
      (
        "Minimize[{Abs[x^2 - 2], 0 <= x <= 5}, x]",
        "{0, {x -> Sqrt[2]}}",
      ),
      (
        "Minimize[{Abs[x - 1] Abs[x + 2], -5 <= x <= 5}, x]",
        "{0, {x -> -2}}",
      ),
      ("Minimize[{x^2, x >= Pi}, x]", "{Pi^2, {x -> Pi}}"),
      (
        "Minimize[{x, x^2 >= 2, x >= 0}, x]",
        "{Sqrt[2], {x -> Sqrt[2]}}",
      ),
      (
        "Minimize[{x^3 - x, x^2 == 2}, x]",
        "{-Sqrt[2], {x -> -Sqrt[2]}}",
      ),
      ("Minimize[{x^2, (x >= 2 || x <= -3)}, x]", "{4, {x -> 2}}"),
      ("Minimize[{x Log[x], x > 0}, x]", "{-E^(-1), {x -> E^(-1)}}"),
      (
        "Minimize[{x - 2 Sin[x], 0 <= x <= Pi}, x]",
        "{-Sqrt[3] + Pi/3, {x -> Pi/3}}",
      ),
      (
        "Minimize[{x^4 - 3 x^3 + x, x >= 0}, x]",
        "{Root[1 - 9*#1^2 + 4*#1^3 & , 3, 0] - 3*Root[1 - 9*#1^2 + 4*#1^3 & , 3, 0]^3 + Root[1 - 9*#1^2 + 4*#1^3 & , 3, 0]^4, {x -> Root[1 - 9*#1^2 + 4*#1^3 & , 3, 0]}}",
      ),
    ] {
      assert_case(code, expected);
    }
  }

  /// All the periods within the bounds count, and the first optimal one is
  /// reported.
  #[test]
  fn periodic_objective() {
    for (code, expected) in [
      (
        "Minimize[{Sin[x], 100 <= x <= 120}, x]",
        "{-1, {x -> (67*Pi)/2}}",
      ),
      (
        "Minimize[{Cos[x], -10 <= x <= 10}, x]",
        "{-1, {x -> -3*Pi}}",
      ),
    ] {
      assert_case(code, expected);
    }
  }

  #[test]
  fn parametric_radius() {
    assert_case(
      "MaxValue[{x + y, x^2 + y^2 <= r^2}, {x, y}]",
      "Sqrt[2]*Sqrt[r^2]",
    );
  }
}

/// Integer variables, signs, regions and alternatives among the constraints.
mod domains {
  use super::*;

  #[test]
  fn numeric_integer_variables() {
    for (code, expected) in [
      (
        "NMinimize[{(x - 2.4)^2, Element[x, Integers]}, x]",
        "{0.16, {x -> 2}}",
      ),
      ("NArgMin[{(x - 2.4)^2, Element[x, Integers]}, x]", "2"),
      ("NMinValue[{(x - 2.4)^2, Element[x, Integers]}, x]", "0.16"),
      (
        "NMinimize[{(x - 2.4)^2 + (y + 1.7)^2, Element[x, Integers]}, {x, y}]",
        "{0.16, {x -> 2, y -> -1.7}}",
      ),
      (
        "NMinimize[{(x - 2.4)^2 + (y + 1.7)^2 + x y, Element[{x, y}, Integers]}, {x, y}]",
        "{-8.15, {x -> 4, y -> -4}}",
      ),
      (
        "NMinimize[{a + 2 b + 3 c, a^2 + b^2 + c^2 <= 50, Element[a | b | c, Integers]}, {a, b, c}]",
        "{-26., {a -> -3, b -> -4, c -> -5}}",
      ),
      (
        "NMinimize[{(a - 1.3)^2 + (b - 2.7)^2 + (c - a b)^2, Element[c, Integers]}, {a, b, c}]",
        "{0.023241461811, {a -> 1.42896373, b -> 2.76661021, c -> 4}}",
      ),
      (
        "NMinimize[{x^2 + y^2, x + y == 7/2, Element[x, Integers]}, {x, y}]",
        "{6.25, {x -> 2, y -> 1.5}}",
      ),
      (
        "FindMinimum[{(x - 2.4)^2 + (y - 1.7)^2, Element[x, Integers]}, {{x, 0}, {y, 0}}]",
        "{0.16, {x -> 2, y -> 1.7}}",
      ),
      (
        "NMinimize[{x[1]^2 + (x[2] - 1.6)^2, x[1] >= 1.5, Element[x[1] | x[2], Integers]}, {x[1], x[2]}]",
        "{4.16, {x[1] -> 2, x[2] -> 2}}",
      ),
    ] {
      assert_near(code, expected, 1e-6);
    }
  }

  /// A strict inequality excludes its boundary.
  #[test]
  fn strict_bounds_on_integers() {
    for (code, expected) in [
      (
        "NMinimize[{(x - 2.4)^2, x < 2 || x > 6, Element[x, Integers]}, x]",
        "{1.96, {x -> 1}}",
      ),
      ("Maximize[{x, x < 3}, x, Integers]", "{2, {x -> 2}}"),
      (
        "Maximize[{x y, 2 x + 2 y < 9, x > 0}, {x, y}, Integers]",
        "{4, {x -> 2, y -> 2}}",
      ),
    ] {
      assert_near(code, expected, 1e-9);
    }
  }

  #[test]
  fn exact_integer_variables() {
    for (code, expected) in [
      (
        "Minimize[{x^2 + y^2, x y == 2, x >= 0, Element[x | y, Integers]}, {x, y}]",
        "{5, {x -> 1, y -> 2}}",
      ),
      (
        "Minimize[x^2 + y^2 - 5 x + 3 y, {x, y}, Integers]",
        "{-8, {x -> 2, y -> -2}}",
      ),
      (
        "Minimize[{Abs[x - 5/2] + Abs[y - 1/3], Element[x | y, Integers]}, {x, y}]",
        "{5/6, {x -> 2, y -> 0}}",
      ),
      (
        "Minimize[{Sin[x], 0 <= x <= 20, Element[x, Integers]}, x]",
        "{Sin[11], {x -> 11}}",
      ),
      (
        "Maximize[{x y z, x^2 + y^2 + z^2 <= 20}, {x, y, z}, Integers]",
        "{12, {x -> -3, y -> -2, z -> 2}}",
      ),
      (
        "Minimize[{x^2 - 2 y^2, x^2 - 2 y^2 >= 1, y >= 1}, {x, y}, Integers]",
        "{1, {x -> -3, y -> 2}}",
      ),
      (
        "Minimize[{(x - 12/5)^2, Element[x, PositiveIntegers]}, x]",
        "{4/25, {x -> 2}}",
      ),
      (
        "Minimize[{x/3 + y/2, x/2 + y/5 >= 7/3, x >= 0, y >= 0}, {x, y}, Integers]",
        "{5/3, {x -> 5, y -> 0}}",
      ),
      (
        "Minimize[{8.5 x + y, x + y == 10, x >= 0, y >= 0}, {x, y}, Integers]",
        "{10., {x -> 0, y -> 10}}",
      ),
      (
        "ArgMin[{x^2 + y^2, x + y >= 3, Element[x | y, Integers]}, {x, y}]",
        "{1, 2}",
      ),
    ] {
      assert_case(code, expected);
    }
  }

  #[test]
  fn no_integer_solution() {
    let nowhere = "{Infinity, {x -> Indeterminate, y -> Indeterminate}}";
    assert_message(
      "NMinimize[{x + y, 2 x + 4 y == 5, Element[x | y, Integers]}, {x, y}]",
      nowhere,
      "NMinimize::nsol: There are no points that satisfy the constraints {2 x + 4 y == 5, (x | y) ∈ Integers}.",
    );
    assert_message(
      "NMinimize[{x y + x, 2 x + 4 y == 5, Element[x | y, Integers]}, {x, y}]",
      nowhere,
      "NMinimize::nsol: There are no points that satisfy the constraints {2 x + 4 y == 5, (x | y) ∈ Integers}.",
    );
    assert_message(
      "Minimize[{x + y, 2 x + 4 y == 5}, {x, y}, Integers]",
      nowhere,
      "Minimize::infeas: There are no values of {x, y} for which the constraints 2 x + 4 y == 5 are satisfied and the objective function x + y is real valued.",
    );
    assert_message(
      "Minimize[{x y, 2 x + 4 y == 5}, {x, y}, Integers]",
      nowhere,
      "Minimize::infeas: There are no values of {x, y} for which the constraints 2 x + 4 y == 5 are satisfied and the objective function x y is real valued.",
    );
  }

  #[test]
  fn unbounded_over_the_integers() {
    assert_message(
      "Maximize[E^x, x, Integers]",
      "{Infinity, {x -> Infinity}}",
      "Maximize::natt: The maximum is not attained at any point satisfying the given constraints.",
    );
    assert_message(
      "NMaximize[{x y, x + y <= 7, Element[x | y, Integers]}, {x, y}]",
      "{Infinity, {x -> Indeterminate, y -> Indeterminate}}",
      "NMaximize::ubnd: The problem is unbounded.",
    );
  }

  #[test]
  fn unsupported_domains() {
    assert_message(
      "Minimize[{x^2, Element[x, Primes]}, x]",
      "Minimize[{x^2, Element[x, Primes]}, x]",
      "Minimize::vdom: Variable domain Primes should be either Reals or Integers.",
    );
    assert_message(
      "NMinimize[{x^2, Element[x, Primes]}, x]",
      "NMinimize[{x^2, Element[x, Primes]}, x]",
      "NMinimize::vedom: The constraints include restrictions of some variables to the domain Primes. Currently there is only support for the Reals.",
    );
    assert_message(
      "Minimize[{x^2 + y^2, Element[x, Integers]}, {x, y}]",
      "Minimize[{x^2 + y^2, Element[x, Integers]}, {x, y}]",
      "Minimize::mixdom: Exact optimization with mixed real and integer variables is not yet implemented.",
    );
    assert_message(
      "NMinimize[{x + y, Element[{x, y}, foo]}, {x, y}]",
      "NMinimize[{x + y, Element[{x, y}, foo]}, {x, y}]",
      "NMinimize::elemc: Unable to resolve the domain or region membership condition {x, y} ∈ foo.",
    );
    assert_message(
      "NMinimize[{x^2 + y^2, Element[x + y, Integers]}, {x, y}]",
      "{Infinity, {x -> Indeterminate, y -> Indeterminate}}",
      "NMinimize::belt: Invalid integer elements: {x + y}. Currently only variables may have a specified domain.",
    );
  }

  #[test]
  fn numeric_regions() {
    for (code, expected) in [
      (
        "NMinimize[{(x - 5)^2 + (y - 5)^2, Element[{x, y}, Disk[]]}, {x, y}]",
        "{36.857864, {x -> 0.70710678, y -> 0.70710678}}",
      ),
      (
        "FindMinimum[{(x - 5)^2 + (y - 5)^2, Element[{x, y}, Disk[]]}, {{x, 0.1}, {y, 0.1}}]",
        "{36.857864, {x -> 0.70710678, y -> 0.70710678}}",
      ),
      (
        "NMinimize[(x - 5)^2 + (y - 5)^2, Element[{x, y}, Disk[{0, 0}, {2, 1}]]]",
        "{30.888915, {x -> 1.6643389, y -> 0.5545215}}",
      ),
      (
        "FindMinimum[{(x - 5)^2 + y^2, Element[{x, y}, Rectangle[]]}, {{x, 0.1}, {y, 0.1}}]",
        "{16., {x -> 1., y -> 0.}}",
      ),
    ] {
      assert_near(code, expected, 1e-6);
    }
    // Both sides of the notch of this polygon are as near.
    assert_near(
      "NMinValue[{(x - 2)^2 + (y - 3)^2, Element[{x, y}, Polygon[{{0, 0}, {4, 0}, {4, 4}, {2, 1}, {0, 4}}]]}, {x, y}]",
      "1.2307692",
      1e-6,
    );
  }

  #[test]
  fn exact_regions() {
    for (code, expected) in [
      (
        "Minimize[{(x - 5)^2 + (y - 5)^2, Element[{x, y}, Disk[]]}, {x, y}]",
        "{2*(-5 + 1/Sqrt[2])^2, {x -> 1/Sqrt[2], y -> 1/Sqrt[2]}}",
      ),
      (
        "Minimize[{x + y + z, Element[{x, y, z}, Ball[{0, 0, 0}, 2]]}, {x, y, z}]",
        "{-2*Sqrt[3], {x -> -2/Sqrt[3], y -> -2/Sqrt[3], z -> -2/Sqrt[3]}}",
      ),
      (
        "Minimize[{x + y, Element[{x, y}, Triangle[{{0, 0}, {1, 0}, {0, 1}}]]}, {x, y}]",
        "{0, {x -> 0, y -> 0}}",
      ),
      (
        "Minimize[{x^2 + y^2, Element[{x, y}, Line[{{1, 2}, {3, -1}}]]}, {x, y}]",
        "{49/13, {x -> 21/13, y -> 14/13}}",
      ),
      (
        "Minimize[{x + y, Element[{x, y}, ImplicitRegion[u^2 + v^2 <= 2, {u, v}]]}, {x, y}]",
        "{-2, {x -> -1, y -> -1}}",
      ),
      (
        "Minimize[{x^2 + y^2, Element[{x, y}, Annulus[{0, 0}, {1, 2}]]}, {x, y}]",
        "{1, {x -> 0, y -> -1}}",
      ),
      (
        "Minimize[{x + y, Element[{x, y}, Point[{{1, 2}, {0, 1}}]]}, {x, y}]",
        "{1, {x -> 0, y -> 1}}",
      ),
      (
        "Minimize[x^2 + y^2, Element[{x, y}, HalfPlane[{{0, 1}, {1, 0}}, {1, 1}]]]",
        "{1/2, {x -> 1/2, y -> 1/2}}",
      ),
      (
        "Maximize[x + 2 y, Element[{x, y}, Parallelogram[{0, 0}, {{1, 0}, {1, 1}}]]]",
        "{4, {x -> 2, y -> 1}}",
      ),
      (
        "Minimize[x + y + z, Element[{x, y, z}, Tetrahedron[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]]]",
        "{0, {x -> 0, y -> 0, z -> 0}}",
      ),
      (
        "Minimize[{x + 2 y, Element[{x, y}, RegionUnion[Disk[], Disk[{3, 0}, 1]]]}, {x, y}]",
        "{-Sqrt[5], {x -> -(1/Sqrt[5]), y -> -2/Sqrt[5]}}",
      ),
      (
        "Minimize[x, Element[{x, y}, RegionDifference[Disk[], Disk[{-1, 0}]]]]",
        "{-1/2, {x -> -1/2, y -> -1/2*Sqrt[3]}}",
      ),
      ("MinValue[x + y, Element[{x, y}, Disk[]]]", "-Sqrt[2]"),
      (
        "Minimize[{x, Element[x, Interval[{1, 2}]]}, x]",
        "{1, {x -> 1}}",
      ),
    ] {
      assert_case(code, expected);
    }
  }

  #[test]
  fn alternatives() {
    for (code, expected) in [
      (
        "NMinimize[{x^2 - 3 x, x <= 0 || x >= 4}, x]",
        "{0., {x -> 0.}}",
      ),
      (
        "FindMinimum[{x^2 - 3 x, x <= 0 || x >= 4}, {x, 3}]",
        "{0., {x -> 0.}}",
      ),
      (
        "NMinimize[{x + y, x^2 + y^2 <= 1 || (x + 5)^2 + y^2 <= 1}, {x, y}]",
        "{-6.4142136, {x -> -5.7071068, y -> -0.7071068}}",
      ),
    ] {
      assert_near(code, expected, 1e-6);
    }
  }
}

/// One variable without constraints: infima at the ends of the line and exact
/// values.
mod one_variable {
  use super::*;

  #[test]
  fn limits_at_infinity() {
    for (code, expected) in [
      ("Maximize[E^x, x]", "{Infinity, {x -> Infinity}}"),
      ("Minimize[-E^x, x]", "{-Infinity, {x -> Infinity}}"),
      ("Minimize[x E^(-x), x]", "{-Infinity, {x -> -Infinity}}"),
      ("Maximize[Log[x], x]", "{Infinity, {x -> Infinity}}"),
      ("Maximize[Sqrt[x], x]", "{Infinity, {x -> Infinity}}"),
      ("Maximize[ArcTan[x], x]", "{Pi/2, {x -> Infinity}}"),
      ("Minimize[E^x, x]", "{0, {x -> -Infinity}}"),
    ] {
      assert_case(code, expected);
    }
  }

  #[test]
  fn exact_values() {
    for (code, expected) in [
      ("Maximize[x E^(-x), x]", "{E^(-1), {x -> 1}}"),
      ("Minimize[x Log[x], x]", "{-E^(-1), {x -> E^(-1)}}"),
      (
        "Minimize[x^2 + E^x, x]",
        "{E^(-ProductLog[1/2]) + ProductLog[1/2]^2, {x -> -ProductLog[1/2]}}",
      ),
    ] {
      assert_case(code, expected);
    }
  }
}

/// A product, power, relation or numeric-function call is no variable to
/// optimize in: `Minimize::ivar` (the numerical optimizers also refuse
/// `Sin[x]` and other numeric functions), and the call stays unevaluated.
/// Found by cargo-fuzz: `NMinimize` searched over `x[i, j] q` for minutes.
mod invalid_optimization_variables {
  use super::*;

  #[test]
  fn compound_variables_are_rejected() {
    for (code, value, message) in [
      (
        "NMinimize[{x q, 0 <= x q <= 1}, {x q}]",
        "NMinimize[{q*x, 0 <= q*x <= 1}, {q*x}]",
        "NMinimize::ivar: q x is not a valid variable.",
      ),
      (
        "NMinimize[x^2 + 1, {2 y}]",
        "NMinimize[1 + x^2, {2*y}]",
        "NMinimize::ivar: 2 y is not a valid variable.",
      ),
      (
        "NMaximize[x^2, {x q}]",
        "NMaximize[x^2, {q*x}]",
        "NMaximize::ivar: q x is not a valid variable.",
      ),
      (
        "Minimize[x^2, {x q}]",
        "Minimize[x^2, {q*x}]",
        "Minimize::ivar: q x is not a valid variable.",
      ),
      (
        "Minimize[x^2, {Sqrt[x]}]",
        "Minimize[x^2, {Sqrt[x]}]",
        "Minimize::ivar: Sqrt[x] is not a valid variable.",
      ),
      (
        "NMinimize[x^2, {Sin[x]}]",
        "NMinimize[x^2, {Sin[x]}]",
        "NMinimize::ivar: Sin[x] is not a valid variable.",
      ),
      (
        "NMinValue[x^2, {Gamma[x]}]",
        "NMinValue[x^2, {Gamma[x]}]",
        "NMinValue::ivar: Gamma[x] is not a valid variable.",
      ),
      (
        "NMinimize[x^2, {x == 1}]",
        "NMinimize[x^2, {x == 1}]",
        "NMinimize::ivar: x == 1 is not a valid variable.",
      ),
      (
        "NMinimize[x^2, {\"s\"}]",
        "NMinimize[x^2, {s}]",
        "NMinimize::ivar: s is not a valid variable.",
      ),
    ] {
      assert_message(code, value, message);
    }
  }

  #[test]
  fn indexed_variables_stay_valid() {
    assert_case("NMinimize[(x[1] - 1)^2, {x[1]}]", "{0., {x[1] -> 1.}}");
    assert_case(
      "NMinimize[{(x - 1)^2, x > 1}, {{x, 0, 3}}]",
      "{0., {x -> 1.}}",
    );
  }
}

/// `{x, y, z, …}` names variables without starting values, however many
/// there are, also as indexed variables and under constraints.
mod variable_lists {
  use super::*;

  #[test]
  fn three_or_more_bare_variables() {
    for (code, expected) in [
      (
        "FindMaximum[-(x - 1)^2 - (y - 2)^2 - (z - 3)^2, {x, y, z}]",
        "{0., {x -> 1., y -> 2., z -> 3.}}",
      ),
      (
        "FindMinimum[(c[1] - 1)^2 + (c[2] + 2)^2 + (c[3] - 3)^2 + c[4]^2, \
         {c[1], c[2], c[3], c[4]}]",
        "{0., {c[1] -> 1., c[2] -> -2., c[3] -> 3., c[4] -> 0.}}",
      ),
    ] {
      assert_near(code, expected, 1e-6);
    }
  }

  #[test]
  fn constraints_from_thread() {
    for (code, expected) in [
      (
        "FindMinimum[{(x - 1)^2 + (y - 2)^2 + (z + 1)^2, x + y + z == 1, \
         Thread[{x, y, z} >= 0]}, {x, y, z}]",
        "{3., {x -> 0., y -> 1., z -> 0.}}",
      ),
      (
        "FindMinimum[{(a[1] - 1)^2 + (a[2] - 2)^2 + (a[3] + 1)^2, \
         a[1] + a[2] + a[3] == 1, Thread[Array[a, 3] >= 0]}, Array[a, 3]]",
        "{3., {a[1] -> 0., a[2] -> 1., a[3] -> 0.}}",
      ),
    ] {
      assert_near(code, expected, 1e-6);
    }
  }

  /// The dual problem of a support vector regression: a concave quadratic
  /// in 32 variables under an equation and nonnegativity. The local search
  /// must reach the optimum the global search finds.
  #[test]
  fn quadratic_program_in_many_variables() {
    let problem = "d = Table[{4.5 + 0.21 i, \
      8 - 0.3 (4.5 + 0.21 i - 6)^2 + 0.25 Sin[3 i]}, {i, 16}]; \
      aa = Array[a, 16]; bb = Array[b, 16]; \
      obj = -Total[(aa - bb) d[[All, 2]]] - 0.2 Total[aa + bb] - \
      Total[aa^2 + bb^2]/20 - 0.5 Sum[(a[i] - b[i]) (a[j] - b[j]) \
      (1 + d[[i, 1]] d[[j, 1]])^2, {i, 16}, {j, 16}]; ";
    assert_near(
      &format!(
        "{problem} First[FindMaximum[{{obj, Total[aa - bb] == 0, \
         Thread[aa >= 0], Thread[bb >= 0]}}, Join[aa, bb], \
         Method -> {{\"InteriorPoint\", \"Scaling\" -> False}}]]"
      ),
      "1.25937005237",
      1e-10,
    );
  }
}
