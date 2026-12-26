use super::assert_reduces;

#[test]
fn coefficients_larger_than_i128_remain_exact() {
  assert_reduces(
    "Reduce[100000000000000000000000000000000000000000*x == \
     200000000000000000000000000000000000000000, x, Rationals]",
    "x == 2",
  );
}

#[test]
fn negation_flips_strictness_without_approximation() {
  assert_reduces("Reduce[!(3*x < 1), x, Reals]", "x >= 1/3");
}

#[test]
fn real_domain_drops_non_real_polynomial_roots() {
  assert_reduces("Reduce[x^3 == 1, x, Reals]", "x == 1");
  assert_reduces("Reduce[x^2 == -1, x, Reals]", "False");
  assert_reduces(
    "Reduce[x^5 - x - 1 == 0, x, Reals]",
    "x == Root[-1 - #1 + #1^5 & , 1, 0]",
  );
}

#[test]
fn real_domain_filters_high_degree_polynomial_roots() {
  // Degree-100 sparse polynomial with four real roots (it changes sign
  // between -141 and -140, -99/100 and -95/100, -95/100 and -9/10, and
  // 11/10 and 2); the numeric root finders used to overflow and report
  // every Root[…] as real, and then failed to converge and found one.
  assert_reduces(
    "Length[{ToRules[Reduce[150 - 129*x^14 + 510*x^17 - 298*x^36 - \
     17*x^84 - 24*x^94 + 588*x^96 + 650*x^98 - 841*x^99 - 6*x^100 == 0, \
     x, Reals]]}]",
    "4",
  );
}

#[test]
fn closed_interval_bounds_split_off_the_point_where_they_meet() {
  // At x == 0 the bounds of y meet; that point is a cell of its own, as in
  // wolframscript's `Reduce[x y>=2&&x+y<=3,{x,y},Reals]`.
  assert_reduces(
    "Reduce[0 <= y <= x, {x, y}, Reals]",
    "(x == 0 && y == 0) || (x > 0 && Inequality[0, LessEqual, y, LessEqual, x])",
  );
  assert_reduces(
    "Reduce[b >= 5/6 && c >= 1/2 && b + c <= 2, {b, c}, Reals]",
    "(Inequality[5/6, LessEqual, b, Less, 3/2] && \
     Inequality[1/2, LessEqual, c, LessEqual, 2 - b]) || (b == 3/2 && c == 1/2)",
  );
}

#[test]
fn inequalities_make_their_variables_real_without_a_domain() {
  assert_reduces(
    "Reduce[x >= 0 && y >= 0 && x + y <= 1, {x, y}]",
    "(Inequality[0, LessEqual, x, Less, 1] && \
     Inequality[0, LessEqual, y, LessEqual, 1 - x]) || (x == 1 && y == 0)",
  );
  assert_reduces(
    "Reduce[x > 0 && y > 0 && x + y < 1, {x, y}]",
    "Inequality[0, Less, x, Less, 1] && Inequality[0, Less, y, Less, 1 - x]",
  );
  assert_reduces(
    "Reduce[{x >= 0 && y >= 0 && x + y <= 1}, {x, y}]",
    "(Inequality[0, LessEqual, x, Less, 1] && \
     Inequality[0, LessEqual, y, LessEqual, 1 - x]) || (x == 1 && y == 0)",
  );
}

#[test]
fn inexact_linear_inequality_systems_are_solved_exactly_and_numericized() {
  assert_reduces(
    "Reduce[{b >= 2.5/3 && c >= 0.5 && b + c <= 2}, {b, c}, Reals]",
    "Inequality[0.8333333333333334, LessEqual, b, LessEqual, 1.5] && \
     Inequality[0.5, LessEqual, c, LessEqual, 2. - 1.*b]",
  );
  assert_reduces(
    "Rationalize[Reduce[{b >= 2.5/3 && c >= 0.5 && b + c <= 2}, Reals]]",
    "Inequality[5/6, LessEqual, b, LessEqual, 3/2] && \
     Inequality[1/2, LessEqual, c, LessEqual, 2 - b]",
  );
}
