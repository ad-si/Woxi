use super::*;

mod ill_conditioned_polynomial_roots {
  use super::*;

  // Rational roots are tried up to Fujiwara's root bound, so a constant
  // term with thousands of divisors (16!) no longer stops the search.
  #[test]
  fn factor_wilkinson_polynomial() {
    assert_eq!(
      interpret("Factor[Expand[Product[x - k, {k, 1, 16}]]]").unwrap(),
      "(-16 + x)*(-15 + x)*(-14 + x)*(-13 + x)*(-12 + x)*(-11 + x)*\
       (-10 + x)*(-9 + x)*(-8 + x)*(-7 + x)*(-6 + x)*(-5 + x)*(-4 + x)*\
       (-3 + x)*(-2 + x)*(-1 + x)"
    );
    assert_eq!(
      interpret("Factor[Expand[Product[2 x - k, {k, 1, 9}]]]").unwrap(),
      "16*(-4 + x)*(-3 + x)*(-2 + x)*(-1 + x)*(-9 + 2*x)*(-7 + 2*x)*\
       (-5 + 2*x)*(-3 + 2*x)*(-1 + 2*x)"
    );
  }

  #[test]
  fn nsolve_wilkinson_polynomial() {
    assert_eq!(
      interpret(
        "Sort[x /. NSolve[Expand[Product[x - k, {k, 1, 20}]] == 0, x]]"
      )
      .unwrap(),
      "{1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., \
       16., 17., 18., 19., 20.}"
    );
  }

  // An irreducible ill-conditioned polynomial: its roots are found in
  // arbitrary precision, since the machine root finder loses them.
  #[test]
  fn nsolve_perturbed_wilkinson_polynomial() {
    let result = interpret(
      "Sort[x /. NSolve[Expand[Product[x - k, {k, 1, 20}]] + 1 == 0, x]]",
    )
    .unwrap();
    let exact = interpret(
      "N[Sort[x /. NSolve[Expand[Product[x - k, {k, 1, 20}]] + 1 == 0, x, \
       30]]]",
    );
    let roots: Vec<f64> = result
      .trim_matches(|c| c == '{' || c == '}')
      .split(", ")
      .map(|s| s.parse().unwrap())
      .collect();
    assert_eq!(roots.len(), 20, "{result} / {exact:?}");
    for (k, r) in roots.iter().enumerate() {
      assert!((r - (k + 1) as f64).abs() < 1e-11, "{result}");
    }
    assert_eq!(
      interpret(
        "N[Root[Function[x, Evaluate[Expand[Product[x - k, {k, 1, 16}]] + \
         1]], 16]]"
      )
      .unwrap(),
      "15.999999999999236"
    );
  }

  // `Root[Function[x, f], k]` is `Root[f /. x -> #1 &, k]`.
  #[test]
  fn root_of_named_function() {
    assert_eq!(
      interpret("Root[Function[x, x^5 - x - 1], 1]").unwrap(),
      "Root[-1 - #1 + #1^5 & , 1, 0]"
    );
    assert_eq!(
      interpret("Root[Function[x, x^2 - 2], 1]").unwrap(),
      "-Sqrt[2]"
    );
    assert_eq!(
      interpret("N[Root[Function[{x}, x^2 - 2], 2]]").unwrap(),
      "1.4142135623730951"
    );
  }
}

#[test]
fn simplify_keeps_distinct_denominator_sum_bases_expanded() {
  for (code, expected) in [
    (
      "Simplify[(-x-5x^2)/(-2-3x-x^2)]",
      "(x*(1 + 5*x))/(2 + 3*x + x^2)",
    ),
    (
      "Simplify[(x+3x^2)/(6+5x+x^2)]",
      "(x*(1 + 3*x))/(6 + 5*x + x^2)",
    ),
    (
      "Simplify[(x+x^2)/(6+5x+x^2)]",
      "(x*(1 + x))/(6 + 5*x + x^2)",
    ),
    ("Simplify[(1+2x+x^2)/(2x+3x^2)]", "(1 + x)^2/(x*(2 + 3*x))"),
    ("Simplify[(x+5x^2)/(1+2x+x^2)]", "(x*(1 + 5*x))/(1 + x)^2"),
    (
      "Simplify[(x+5x^2)/Expand[(x-1)^2*(x+2)]]",
      "(x*(1 + 5*x))/(2 - 3*x + x^3)",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

mod polynomial_q {
  use super::*;

  #[test]
  fn basic_polynomial() {
    assert_eq!(interpret("PolynomialQ[x^2 + 1, x]").unwrap(), "True");
    assert_eq!(
      interpret("PolynomialQ[3*x^3 + 2*x + 1, x]").unwrap(),
      "True"
    );
  }

  #[test]
  fn constant_is_polynomial() {
    assert_eq!(interpret("PolynomialQ[5, x]").unwrap(), "True");
  }

  #[test]
  fn variable_is_polynomial() {
    assert_eq!(interpret("PolynomialQ[x, x]").unwrap(), "True");
  }

  #[test]
  fn non_polynomial() {
    assert_eq!(interpret("PolynomialQ[Sin[x], x]").unwrap(), "False");
    assert_eq!(interpret("PolynomialQ[1/x, x]").unwrap(), "False");
  }

  #[test]
  fn multivariate() {
    assert_eq!(interpret("PolynomialQ[x^2 + y, x]").unwrap(), "True");
  }

  #[test]
  fn multivariate_list_of_vars() {
    // PolynomialQ with a list of variables
    assert_eq!(interpret("PolynomialQ[x + y^2, {x, y}]").unwrap(), "True");
    assert_eq!(
      interpret("PolynomialQ[x^2 + 2*x*y + y^2, {x, y}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("PolynomialQ[Sin[x] + y, {x, y}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn subexpression_as_variable() {
    // f[a] treated as an atomic variable — f[a] + f[a]^2 is a polynomial in f[a]
    assert_eq!(
      interpret("PolynomialQ[f[a] + f[a]^2, f[a]]").unwrap(),
      "True"
    );
    // Subexpression inside a list of variables
    assert_eq!(
      interpret("PolynomialQ[f[a] + g[b]^2, {f[a], g[b]}]").unwrap(),
      "True"
    );
    // Not a polynomial: 1/f[a] has negative power of f[a]
    assert_eq!(interpret("PolynomialQ[1/f[a], f[a]]").unwrap(), "False");
  }
}

mod exponent {
  use super::*;

  #[test]
  fn basic_exponent() {
    assert_eq!(interpret("Exponent[x^3 + x, x]").unwrap(), "3");
    assert_eq!(interpret("Exponent[x^2 + 3*x + 2, x]").unwrap(), "2");
  }

  // A bare number in the form slot is not a variable that ever appears, so
  // Exponent is 0 — it must not raise an error. (Integers, reals, rationals,
  // and 0 all behave the same.)
  #[test]
  fn number_form_gives_zero() {
    assert_eq!(interpret("Exponent[x^2, 5]").unwrap(), "0");
    assert_eq!(interpret("Exponent[x^2 + 3 x, 5]").unwrap(), "0");
    assert_eq!(interpret("Exponent[x^2, 2.5]").unwrap(), "0");
    assert_eq!(interpret("Exponent[x^2, 1/2]").unwrap(), "0");
    assert_eq!(interpret("Exponent[x^2, 0]").unwrap(), "0");
  }

  // A compound form (a sum, a product, or a function application) is treated
  // as an atomic unit: Exponent reports the highest power of that whole
  // subexpression, without expanding it.
  #[test]
  fn compound_form_as_unit() {
    assert_eq!(interpret("Exponent[(x + 1)^2, x + 1]").unwrap(), "2");
    assert_eq!(interpret("Exponent[(x + 1)^2 y, x + 1]").unwrap(), "2");
    assert_eq!(interpret("Exponent[(x + 1)^2 + 1, x + 1]").unwrap(), "2");
    assert_eq!(interpret("Exponent[Sin[x]^3, Sin[x]]").unwrap(), "3");
    assert_eq!(
      interpret("Exponent[Sin[x]^2 + Sin[x], Sin[x]]").unwrap(),
      "2"
    );
    // A form that never appears gives 0.
    assert_eq!(interpret("Exponent[x^2 y, 2 x]").unwrap(), "0");
  }

  #[test]
  fn bigint_coefficient_is_constant() {
    // Regression: is_constant_wrt did not recognize BigInteger, so a term with
    // a coefficient beyond i128 was treated as variable-dependent. Exponent
    // returned the coefficient (or stayed unevaluated) instead of the degree.
    assert_eq!(
      interpret(
        "Exponent[100000000000000000000000000000000000000000 x^2 + 5 x + 7, x]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Exponent[100000000000000000000000000000000000000000, x]")
        .unwrap(),
      "0"
    );
  }

  // Exponent reduces a SeriesData to its polynomial first, so it reports the
  // series truncation degree (and Min reports the lowest order).
  #[test]
  fn from_series_data() {
    assert_eq!(
      interpret("Exponent[Series[Exp[x], {x, 0, 5}], x]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("Exponent[Series[Sin[x], {x, 0, 7}], x]").unwrap(),
      "7"
    );
    // Sin starts at x^1, so Min gives 1.
    assert_eq!(
      interpret("Exponent[Series[Sin[x], {x, 0, 7}], x, Min]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Exponent[SeriesData[x, 0, {1, 2, 3}, 0, 3, 1], x]").unwrap(),
      "2"
    );
  }

  #[test]
  fn constant_exponent() {
    assert_eq!(interpret("Exponent[5, x]").unwrap(), "0");
  }

  #[test]
  fn linear_exponent() {
    assert_eq!(interpret("Exponent[3*x + 1, x]").unwrap(), "1");
  }

  #[test]
  fn rational_exponent() {
    assert_eq!(interpret("Exponent[b*x^(3/2), x]").unwrap(), "3/2");
    assert_eq!(interpret("Exponent[x^(1/2) + x^(5/2), x]").unwrap(), "5/2");
    assert_eq!(interpret("Exponent[x^(1/3) + x^(2/3), x]").unwrap(), "2/3");
  }

  #[test]
  fn rational_exponent_min() {
    assert_eq!(
      interpret("Exponent[x^(1/2) + x^(5/2), x, Min]").unwrap(),
      "1/2"
    );
  }

  #[test]
  fn exponent_list() {
    assert_eq!(interpret("Exponent[-4x, x, List]").unwrap(), "{1}");
    assert_eq!(
      interpret("Exponent[x^3 + 2x^2 - 5x + 1, x, List]").unwrap(),
      "{0, 1, 2, 3}"
    );
    assert_eq!(interpret("Exponent[x^2 + 1, x, List]").unwrap(), "{0, 2}");
    assert_eq!(interpret("Exponent[5, x, List]").unwrap(), "{0}");
  }

  #[test]
  fn exponent_list_in_map() {
    assert_eq!(
      interpret(
        "u = -4x; Map[Function[Coefficient[u,x,#]*x^#], Exponent[u,x,List]]"
      )
      .unwrap(),
      "{-4*x}"
    );
  }

  // Symbolic exponents should produce a Max[...] expression rather than
  // staying unevaluated. Regression for mathics algebra.py:1320.
  #[test]
  fn symbolic_exponent_yields_max() {
    assert_eq!(
      interpret("Exponent[x^(n + 1) + Sqrt[x] + 1, x]").unwrap(),
      "Max[1/2, 1 + n]"
    );
    assert_eq!(interpret("Exponent[x^n + x^2, x]").unwrap(), "Max[2, n]");
  }
}

mod coefficient {
  use super::*;

  // A non-symbol kernel (`Sqrt[5]`, `Sin[x]`, `f[y]`) is a variable like
  // any symbol for every power, not only the first: its constant term used
  // to stay unevaluated, so `Coefficient[a + b Sqrt[5], Sqrt[5], 0]`
  // never gave back `a`.
  #[test]
  fn kernel_forms_at_any_power() {
    assert_eq!(
      interpret(
        "{Coefficient[3 - 2 Sqrt[5], Sqrt[5], 0], \
         Coefficient[3 + 2 Sqrt[3] + 5 Sqrt[5], Sqrt[5], 0], \
         Coefficient[2 Sqrt[5], Sqrt[5], 0], Coefficient[7, Sqrt[5], 0], \
         Coefficient[7, Sqrt[5], 2], Coefficient[(1 + Sqrt[5])^2, Sqrt[5], 0], \
         Coefficient[3 + 2 Sin[x] + y, Sin[x], 0], \
         Coefficient[1 + Sin[x]^2, Sin[x], 2], \
         Coefficient[(a + Sin[x])^2, Sin[x], 0], \
         Coefficient[(1 + x)^2, Sin[x], 0], \
         Coefficient[a f[y]^3 + b f[y] + c, f[y], 3]}"
      )
      .unwrap(),
      "{3, 3 + 2*Sqrt[3], 0, 7, 0, 6, 3 + y, 1, a^2, (1 + x)^2, a}"
    );
  }

  // The rational and irrational parts of an element of Q(Sqrt[5]) read off
  // with `Coefficient`, then the quotient rationalized by the conjugate.
  #[test]
  fn quadratic_field_division_via_coefficients() {
    assert_eq!(
      interpret(
        "re[z_] := Coefficient[z, Sqrt[5], 0]; im[z_] := Coefficient[z, Sqrt[5], 1]; \
         quot[u_, v_] := Simplify[Expand[u (re[v] - im[v] Sqrt[5])]/(re[v]^2 - 5 im[v]^2)]; \
         quot[1 + 4 Sqrt[5], 2 + Sqrt[5]]"
      )
      .unwrap(),
      "18 - 7*Sqrt[5]"
    );
  }

  // A product of many factors that are no power of the variable used to
  // overflow the power count (a panic in checked builds).
  #[test]
  fn many_non_power_factors() {
    assert_eq!(
      interpret(
        "Coefficient[Sqrt[1 + x] Sqrt[2 + x] Sqrt[3 + x] Sqrt[4 + x] Sqrt[5 + x] Sqrt[6 + x] + 3 x, x]"
      )
      .unwrap(),
      "3"
    );
  }

  // A factor that depends on the variable other than as a power of it
  // (`3^x`, `E^x`, `(1 + x)^x`, `Sin[x]`) belongs to the coefficient, while
  // `x^(1/2)` or `x^y` match no integer power. Exponentials used to vanish,
  // so `Solve[3^x + 5^x == 8 x, x]` claimed `x -> 0`.
  #[test]
  fn non_polynomial_factors_are_coefficients() {
    assert_eq!(
      interpret(
        "{Coefficient[x 3^x + 2^x, x], Coefficient[3^x + x^-1, x, -1], \
         Coefficient[(1 + x)^x, x, 0], Coefficient[x^(1/2) + 2, x, 0], \
         Coefficient[x^y + 1, x, 0], Coefficient[E^x x^2, x, 2], \
         CoefficientList[Sin[x] x^2 + 3^x, x], CoefficientList[x 2^x + 1, x]}"
      )
      .unwrap(),
      "{3^x, 1, (1 + x)^x, 2, 1, E^x, {3^x, 0, Sin[x]}, {1, 2^x}}"
    );
    assert_eq!(
      interpret(
        "{Exponent[3^x x^2 + x, x], Exponent[E^x x + 1, x], \
         Exponent[E^(2 x) x, x], Exponent[3^x + x^2, x], Exponent[E^x, x]}"
      )
      .unwrap(),
      "{2, 1, 1, Exponent[3^x + x^2, x], Exponent[E^x, x]}"
    );
    assert_eq!(
      interpret(
        "{Solve[3^x + 5^x == 8 x, x], Solve[2^x + 4^x == 6, x, Reals]}"
      )
      .unwrap(),
      "{Solve[3^x + 5^x == 8*x, x], {{x -> 1}}}"
    );
  }

  #[test]
  fn quadratic_coefficients() {
    assert_eq!(interpret("Coefficient[x^2 + 3*x + 2, x, 2]").unwrap(), "1");
    assert_eq!(interpret("Coefficient[x^2 + 3*x + 2, x, 1]").unwrap(), "3");
    assert_eq!(interpret("Coefficient[x^2 + 3*x + 2, x, 0]").unwrap(), "2");
  }

  // A bare number in the form slot is not a valid variable: emit
  // Coefficient::ivar and stay unevaluated, rather than treating the number
  // as an absent monomial and returning 0.
  #[test]
  fn number_form_emits_ivar() {
    for (input, call, bad) in [
      ("Coefficient[x^2, 5]", "Coefficient[x^2, 5]", "5"),
      ("Coefficient[x^2, 2.5]", "Coefficient[x^2, 2.5]", "2.5"),
      ("Coefficient[x^2, 0]", "Coefficient[x^2, 0]", "0"),
      ("Coefficient[x^2, 5, 2]", "Coefficient[x^2, 5, 2]", "5"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call, "for {input}");
      let expected =
        format!("Coefficient::ivar: {bad} is not a valid variable.");
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?} for {input}, got {msgs:?}"
      );
    }
  }

  // A rational form is also invalid; only the unevaluated result is checked
  // here because wolframscript renders the message in 2D.
  #[test]
  fn rational_form_unevaluated() {
    assert_eq!(
      interpret("Coefficient[x^2, 1/2]").unwrap(),
      "Coefficient[x^2, 1/2]"
    );
  }

  // Symbolic monomial forms (a power, a product, a sum) remain valid.
  #[test]
  fn symbolic_form_unaffected() {
    assert_eq!(interpret("Coefficient[x^2, x^2]").unwrap(), "1");
    assert_eq!(interpret("Coefficient[3 x y, x y]").unwrap(), "3");
    assert_eq!(interpret("Coefficient[x^2, 2 y]").unwrap(), "0");
    assert_eq!(interpret("Coefficient[x^2, x + 1]").unwrap(), "0");
  }

  // CoefficientList shares the ivar rule: a bare number in the variable slot
  // emits CoefficientList::ivar and stays unevaluated.
  #[test]
  fn coefficient_list_number_form_emits_ivar() {
    for (input, call, bad) in [
      ("CoefficientList[x^2, 5]", "CoefficientList[x^2, 5]", "5"),
      ("CoefficientList[x^2, 0]", "CoefficientList[x^2, 0]", "0"),
      (
        "CoefficientList[x^2, 2.5]",
        "CoefficientList[x^2, 2.5]",
        "2.5",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call, "for {input}");
      let expected =
        format!("CoefficientList::ivar: {bad} is not a valid variable.");
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?} for {input}, got {msgs:?}"
      );
    }
  }

  // A rational is also invalid; only the result is checked because
  // wolframscript renders the message in 2D.
  #[test]
  fn coefficient_list_rational_form_unevaluated() {
    assert_eq!(
      interpret("CoefficientList[x^2, 1/2]").unwrap(),
      "CoefficientList[x^2, 1/2]"
    );
  }

  // A genuine variable is unaffected.
  #[test]
  fn coefficient_list_symbol_unaffected() {
    assert_eq!(
      interpret("CoefficientList[1 + 2 x + 3 x^2, x]").unwrap(),
      "{1, 2, 3}"
    );
  }

  // Coefficient extracts from a SeriesData by reducing it to its polynomial
  // first (Normal): the x^k coefficient, or 0 past the truncation order.
  #[test]
  fn from_series_data() {
    assert_eq!(
      interpret("Coefficient[Series[Exp[x], {x, 0, 5}], x, 3]").unwrap(),
      "1/6"
    );
    assert_eq!(
      interpret("Coefficient[Series[Sin[x], {x, 0, 7}], x, 5]").unwrap(),
      "1/120"
    );
    assert_eq!(
      interpret("Coefficient[Series[1/(1 - x), {x, 0, 5}], x, 0]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret(
        "Coefficient[SeriesData[x, 0, {1, 1, 1/2, 1/6}, 0, 4, 1], x, 2]"
      )
      .unwrap(),
      "1/2"
    );
    // Past the truncation order the coefficient is 0.
    assert_eq!(
      interpret("Coefficient[Series[Exp[x], {x, 0, 5}], x, 10]").unwrap(),
      "0"
    );
  }

  #[test]
  fn default_power_is_one() {
    assert_eq!(interpret("Coefficient[x^2 + 3*x + 2, x]").unwrap(), "3");
  }

  #[test]
  fn symbolic_coefficients() {
    assert_eq!(
      interpret("Coefficient[a*x^2 + b*x + c, x, 2]").unwrap(),
      "a"
    );
    assert_eq!(
      interpret("Coefficient[a*x^2 + b*x + c, x, 1]").unwrap(),
      "b"
    );
    assert_eq!(
      interpret("Coefficient[a*x^2 + b*x + c, x, 0]").unwrap(),
      "c"
    );
  }

  #[test]
  fn zero_coefficient() {
    assert_eq!(interpret("Coefficient[x^2 + 1, x, 1]").unwrap(), "0");
  }

  #[test]
  fn bigint_coefficient_extraction() {
    // Regression: Coefficient returned 0 (or a mis-attributed power) when the
    // coefficient exceeded i128, because term_var_power_and_coeff did not
    // recognize BigInteger as a constant factor.
    assert_eq!(
      interpret(
        "Coefficient[88888888888888888888888888888888888888888 x^3 + 5 x^2, x, 3]"
      )
      .unwrap(),
      "88888888888888888888888888888888888888888"
    );
    // The central binomial coefficient of (1 + x)^200 is a 60-digit BigInteger.
    assert_eq!(
      interpret("Coefficient[Expand[(1 + x)^200], x, 100]").unwrap(),
      interpret("Binomial[200, 100]").unwrap()
    );
  }

  #[test]
  fn monomial_second_argument() {
    // Coefficient[expr, x^n] should mean "coefficient of x^n" — the
    // same result as Coefficient[expr, x, n].
    assert_eq!(interpret("Coefficient[(x + 1)^5, x^3]").unwrap(), "10");
    assert_eq!(interpret("Coefficient[3 x^2 + 5 x, x^2]").unwrap(), "3");
    assert_eq!(interpret("Coefficient[(x + y)^4, x^2]").unwrap(), "6*y^2");
  }

  #[test]
  fn multivariate_monomial_second_argument() {
    // Coefficient[expr, x^a * y^b] extracts the coefficient of that
    // exact monomial across multiple variables.
    assert_eq!(
      interpret("Coefficient[(x + y)^4, (x^2) * (y^2)]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("Coefficient[(x + 3 y)^5, x * y^4]").unwrap(),
      "405"
    );
  }

  #[test]
  fn non_polynomial_factor() {
    // x*Cos[x+3] is linear in x; Cos[x+3] is the coefficient
    assert_eq!(
      interpret("Coefficient[x*Cos[x + 3] + 6*y, x]").unwrap(),
      "Cos[3 + x]"
    );
  }

  // `Coefficient[expr, var, 0]` where expr doesn't mention var should
  // return expr unchanged — wolframscript preserves the user's form, so we
  // skip the pre-expand step. Regression for mathics algebra.py:1316.
  #[test]
  fn degree_zero_in_unmentioned_variable_preserves_form() {
    assert_eq!(
      interpret("Coefficient[(x + 2)^3 + (x + 3)^2, y, 0]").unwrap(),
      "(2 + x)^3 + (3 + x)^2"
    );
  }

  #[test]
  fn rational_expression_coefficient() {
    // Coefficient[(x+2)/(y-3) + (x+3)/(y-2), x] extracts coefficients of x.
    // Matches wolframscript.
    assert_eq!(
      interpret("Coefficient[(x + 2)/(y - 3) + (x + 3)/(y - 2), x]").unwrap(),
      "(-3 + y)^(-1) + (-2 + y)^(-1)"
    );
  }

  // Wolfram's `Coefficient[expr, form]` does *literal* factor-multiset
  // matching on `form`. The form's numeric coefficient is just another
  // factor that has to appear as-is in a term — `6*x` does not contain
  // `2*x` as a literal factor (6 ≠ 2), so the coefficient is 0, not 3.
  #[test]
  fn composite_form_with_numeric_factor() {
    assert_eq!(interpret("Coefficient[6*x, 2*x]").unwrap(), "0");
    assert_eq!(interpret("Coefficient[2*x, 2*x]").unwrap(), "1");
    assert_eq!(interpret("Coefficient[a*(2*x), 2*x]").unwrap(), "a");
    assert_eq!(interpret("Coefficient[2*x*y + 4*x, 2*x]").unwrap(), "y");
    assert_eq!(interpret("Coefficient[2*x*y + 2*x, 2*x]").unwrap(), "1 + y");
    assert_eq!(interpret("Coefficient[6*x + 2*x*y, 2*x]").unwrap(), "y");
  }

  // Sign matters in literal factor matching: `-2` and `2` are distinct
  // factors, so `-2 x` does not contribute to `Coefficient[..., 2 x]`.
  #[test]
  fn composite_form_negative_numeric() {
    assert_eq!(interpret("Coefficient[-2*x*y + 2*x, 2*x]").unwrap(), "1");
    assert_eq!(interpret("Coefficient[2*x*y - 2*x, 2*x]").unwrap(), "y");
    assert_eq!(interpret("Coefficient[-2*x*y - 2*x, 2*x]").unwrap(), "0");
  }

  // 3-arg form with composite second argument: for n = 1 it reduces to
  // the 2-arg form. Matches wolframscript.
  #[test]
  fn composite_form_three_arg_power_one() {
    assert_eq!(interpret("Coefficient[2*a*x + b*y, 2*x, 1]").unwrap(), "a");
  }
}

mod expand {
  use super::*;

  // Squaring `Sqrt[a + b] r` leaves `(a + b) r^2`; the sum is distributed
  // so the `r^2` terms merge (here to a unit coefficient).
  #[test]
  fn radical_square_coefficient_merges() {
    assert_eq!(
      interpret(
        "Coefficient[Expand[(Cos[9 Pi/10] r - a)^2 + (Sin[9 Pi/10] r - b)^2], \
         r, 2]"
      )
      .unwrap(),
      "1"
    );
  }

  // Large polynomial powers are multiplied out on exponent vectors; this one
  // has 4368 terms and used to take seconds.
  #[test]
  fn large_multivariate_power() {
    assert_eq!(
      interpret(
        "t = Expand[(a + b + c + d - e - f)^11]; \
         {Length[t], t /. {a -> 1, b -> 2, c -> 3, d -> 4, e -> 5, f -> 6}, \
         Coefficient[t, a^2 b^2 c^2 d^2 e^2 f]}"
      )
      .unwrap(),
      "{4368, -1, -1247400}"
    );
  }

  // Calls of undefined functions multiply out as opaque generators, like
  // symbols (issue #1772).
  #[test]
  fn calls_as_generators() {
    assert_eq!(
      interpret("Expand[(x[1] + x[2])^2]").unwrap(),
      "x[1]^2 + 2*x[1]*x[2] + x[2]^2"
    );
    assert_eq!(
      interpret("Expand[(f[x] + 1)^2 - f[x]^2]").unwrap(),
      "1 + 2*f[x]"
    );
    assert_eq!(
      interpret("Expand[g[a] (g[b] - g[a])]").unwrap(),
      "-g[a]^2 + g[a]*g[b]"
    );
    assert_eq!(
      interpret("Expand[(f[x] + 1)^2/2]").unwrap(),
      "1/2 + f[x] + f[x]^2/2"
    );
  }

  // The Dirac trace recursion of issue #1772: every pairing of the indices
  // appears once, and with all metric entries 1 the trace is 4.
  #[test]
  fn dirac_trace_recursion() {
    assert_eq!(
      interpret(
        "diracTr[] := 4; diracTr[a_, b_] := 4 g[a, b]; \
         diracTr[a_, rest___] := Module[{list = {rest}}, \
           Sum[(-1)^(m + 1) Expand[g[a, list[[m]]] diracTr @@ Delete[list, m]], \
             {m, 1, Length[list]}]]; \
         t = diracTr @@ Array[x, 8]; \
         {Length[t], Length[Union[Cases[t, _g, Infinity]]], t /. g[_, _] -> 1}"
      )
      .unwrap(),
      "{105, 28, 4}"
    );
  }

  // Ten indices: 945 products of five metric tensors each (issue #1772).
  #[test]
  fn dirac_trace_recursion_ten_indices() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "diracTr[] := 4; diracTr[a_, b_] := 4 g[a, b]; \
         diracTr[a_, rest___] := Module[{list = {rest}}, \
           Sum[(-1)^(m + 1) Expand[g[a, list[[m]]] diracTr @@ Delete[list, m]], \
             {m, 1, Length[list]}]]; \
         t = diracTr @@ Array[x, 10]; \
         {Length[t], Length[Union[Cases[t, _g, Infinity]]], t /. g[_, _] -> 1}"
      )
      .unwrap(),
      "{945, 45, 4}"
    );
    assert!(start.elapsed().as_secs() < 30, "took {:?}", start.elapsed());
  }

  // Issue #2142: 10395 terms reuse just 66 distinct metric calls. Check
  // the signs as well as the term and kernel counts after expansion.
  #[test]
  fn dirac_trace_recursion_twelve_indices() {
    assert_eq!(
      interpret(
        "diracTr[] := 4; diracTr[a_, b_] := 4 g[a, b]; \
         diracTr[a_, rest___] := Module[{list = {rest}, n}, \
           Sum[(-1)^(m + 1) Expand[g[a, list[[m]]] diracTr @@ Delete[list, m]], \
             {m, 1, Length[list]}]]; \
         t = diracTr @@ Array[x, 12]; \
         {Length[t], Length[Union[Cases[t, _g, Infinity]]], t /. g[_, _] -> 1}"
      )
      .unwrap(),
      "{10395, 66, 4}"
    );
  }

  // The terms of a product of sums of calls are assembled in canonical
  // order as they are; a rule attached to `Times` (here an upvalue of the
  // calls) still has to see every product.
  #[test]
  fn expanded_call_products_obey_rules_for_times() {
    clear_state();
    assert_eq!(
      interpret(
        "before = ToString[Expand[(g[1] + g[3]) (g[2] + g[4])], InputForm]; \
         g /: g[1] g[2] := seven; \
         {before, Expand[(g[1] + g[3]) (g[2] + g[4])]}"
      )
      .unwrap(),
      "{g[1]*g[2] + g[2]*g[3] + g[1]*g[4] + g[3]*g[4], \
       seven + g[2]*g[3] + g[1]*g[4] + g[3]*g[4]}"
    );
  }

  // Calls that evaluate to something else, to each other, or to the same
  // thing are multiplied out as what they evaluate to.
  #[test]
  fn expanded_call_products_use_evaluated_calls() {
    clear_state();
    assert_eq!(
      interpret(
        "e = Hold[Expand[(g[1] + g[2]) (g[3] + g[4])]]; g[3] = g[1]; g[4] = 5; \
         ReleaseHold[e]"
      )
      .unwrap(),
      "5*g[1] + g[1]^2 + 5*g[2] + g[1]*g[2]"
    );
  }

  // `-1` distributes over a sum of products of calls, flipping the sign of
  // each coefficient in place (issue #2142).
  #[test]
  fn minus_a_sum_of_call_products() {
    clear_state();
    assert_eq!(
      interpret(
        "s = g[1] g[2] - 3 g[3] + g[1]/2 - g[4] h[1]; \
         {-s, -(g[2] - g[1]), -(1 + g[1]), -(x + g[1]), -(g[1]^2 + g[2]), s - s}"
      )
      .unwrap(),
      "{-1/2*g[1] - g[1]*g[2] + 3*g[3] + g[4]*h[1], g[1] - g[2], -1 - g[1], \
       -x - g[1], -g[1]^2 - g[2], 0}"
    );
  }

  // Radicals of one integer still merge after a long sum is expanded, and a
  // sum without two such terms is returned as it is.
  #[test]
  fn expand_merges_integer_radicals_among_other_terms() {
    clear_state();
    assert_eq!(
      interpret("Expand[a/Sqrt[3] + a Sqrt[3] + g[1] (g[2] + g[3])]").unwrap(),
      "(4*a)/Sqrt[3] + g[1]*g[2] + g[1]*g[3]"
    );
    assert_eq!(
      interpret("Expand[Sqrt[3] g[1] (g[2] + g[3])]").unwrap(),
      "Sqrt[3]*g[1]*g[2] + Sqrt[3]*g[1]*g[3]"
    );
  }

  #[test]
  fn expanded_kernels_follow_later_definitions() {
    assert_eq!(
      interpret(
        "t = Expand[(g[x[1], x[2]] + g[x[3], x[4]])^3]; \
         before = t; g[a_, b_] := a + b; x[i_] := i; \
         {t, before}"
      )
      .unwrap(),
      "{1000, 1000}"
    );
  }

  #[test]
  fn rational_coefficients() {
    assert_eq!(
      interpret("Expand[(x - 2 y/3)^3]").unwrap(),
      "x^3 - 2*x^2*y + (4*x*y^2)/3 - (8*y^3)/27"
    );
  }

  // Symbols sort in canonical order — `a` before `B`, `x` before `x1` —
  // both between the terms and inside each term.
  #[test]
  fn canonical_symbol_order() {
    assert_eq!(interpret("Expand[(a + B)^2]").unwrap(), "a^2 + 2*a*B + B^2");
    assert_eq!(
      interpret("Expand[x^3 x1^2 (1 + x)]").unwrap(),
      "x^3*x1^2 + x^4*x1^2"
    );
    assert_eq!(
      interpret("Plus[Zz^2, 2 a Zz, a^2]").unwrap(),
      "a^2 + 2*a*Zz + Zz^2"
    );
  }

  // The distributed result is in canonical order like any evaluated sum.
  #[test]
  fn result_is_canonically_ordered() {
    assert_eq!(
      interpret("Expand[(Sin[x] + c) Sin[2 x]]").unwrap(),
      "c*Sin[2*x] + Sin[x]*Sin[2*x]"
    );
    assert_eq!(
      interpret("Expand[(I Sin[2 y] + Sinh[2 x])/d]").unwrap(),
      "(I*Sin[2*y])/d + Sinh[2*x]/d"
    );
    assert_eq!(
      interpret("Expand[2 I Sin[x] Sinh[y]/d]").unwrap(),
      "((2*I)*Sin[x]*Sinh[y])/d"
    );
  }

  #[test]
  fn simple_product() {
    assert_eq!(
      interpret("Expand[(x + 1)*(x + 2)]").unwrap(),
      "2 + 3*x + x^2"
    );
  }

  #[test]
  fn square() {
    assert_eq!(interpret("Expand[(x + 1)^2]").unwrap(), "1 + 2*x + x^2");
  }

  #[test]
  fn cube() {
    assert_eq!(
      interpret("Expand[(x + 1)^3]").unwrap(),
      "1 + 3*x + 3*x^2 + x^3"
    );
  }

  #[test]
  fn distribute() {
    assert_eq!(interpret("Expand[x*(x + 1)]").unwrap(), "x + x^2");
  }

  #[test]
  fn already_expanded() {
    assert_eq!(interpret("Expand[x^2 + 3*x + 2]").unwrap(), "2 + 3*x + x^2");
  }

  // Regression: a positive unit-numerator rational coefficient renders as a
  // division (`x/4`), not `x*1/4`, even when Expand leaves the rational as the
  // trailing factor of the Times. `|n| > 1` keeps the `(n*X)/d` form.
  #[test]
  fn unit_rational_coefficient_display() {
    assert_eq!(interpret("Expand[x/4]").unwrap(), "x/4");
    assert_eq!(interpret("Expand[Pi/4]").unwrap(), "Pi/4");
    assert_eq!(interpret("Expand[Pi/3]").unwrap(), "Pi/3");
    assert_eq!(interpret("Expand[2 x/4]").unwrap(), "x/2");
    assert_eq!(interpret("Expand[3 Pi/4]").unwrap(), "(3*Pi)/4");
  }

  #[test]
  fn constant() {
    assert_eq!(interpret("Expand[5]").unwrap(), "5");
  }

  // Regression (issue #766): terms whose rational coefficients are spelled
  // differently still share one bucket, so they cancel instead of piling up
  // as `1 - 1 + x - x`. A rational factor is part of the coefficient, not of
  // the monomial's variable part.
  #[test]
  fn rational_coefficients_cancel() {
    assert_eq!(interpret("Expand[1 + x - 2*(1/2 + x/2)]").unwrap(), "0");
    assert_eq!(
      interpret("Expand[(1 + x + x^2 - x^3) - 2*(1/2 + x/2 + x^2/2 - x^3/2)]")
        .unwrap(),
      "0"
    );
    assert_eq!(interpret("Expand[(1 + x) - 3*(1/3 + x/3)]").unwrap(), "0");
    assert_eq!(interpret("Expand[(y + 1)*x/2 - x/2]").unwrap(), "(x*y)/2");
    assert_eq!(
      interpret("Expand[(49*(16 + 2*x))/26 - (19*(20 + 3*x))/13]").unwrap(),
      "12/13 - (8*x)/13"
    );
  }

  #[test]
  fn difference_of_squares() {
    assert_eq!(interpret("Expand[(x + 2)*(x - 2)]").unwrap(), "-4 + x^2");
  }

  #[test]
  fn multivariate_two_vars() {
    assert_eq!(interpret("Expand[(x + y)^2]").unwrap(), "x^2 + 2*x*y + y^2");
  }

  #[test]
  fn multivariate_four_vars() {
    assert_eq!(
      interpret("Expand[(a + b)*(c + d)]").unwrap(),
      "a*c + b*c + a*d + b*d"
    );
  }

  #[test]
  fn multivariate_with_constant() {
    assert_eq!(
      interpret("Expand[(x + y + 1)^2]").unwrap(),
      "1 + 2*x + x^2 + 2*y + 2*x*y + y^2"
    );
  }

  #[test]
  fn expand_inside_equal() {
    assert_eq!(
      interpret("Expand[(x - 1)*(x^2 + 1) == 0]").unwrap(),
      "-1 + x - x^2 + x^3 == 0"
    );
  }

  #[test]
  fn expand_inside_comparison() {
    assert_eq!(
      interpret("Expand[(a + b)^2 == (c + d)^2]").unwrap(),
      "a^2 + 2*a*b + b^2 == c^2 + 2*c*d + d^2"
    );
  }

  #[test]
  fn expand_inside_inequality() {
    assert_eq!(
      interpret("Expand[(x + 1)^2 > x]").unwrap(),
      "1 + 2*x + x^2 > x"
    );
  }

  /// A symbolic mixed `Inequality[…]` chain is the same expression as the
  /// parsed `a <= x < b`, while a uniform one is not `a < x < b`
  /// (`Less[a, x, b]`).
  #[test]
  fn symbolic_inequality_equals_parsed_chain() {
    assert_eq!(
      interpret(
        "{Inequality[0, LessEqual, x, Less, 30] === (0 <= x < 30), \
          Inequality[a, Greater, b, GreaterEqual, c] === (a > b >= c), \
          Inequality[0, Less, x, Less, y] === (0 < x < y), \
          FullForm[Inequality[0, LessEqual, x, Less, 30]]}"
      )
      .unwrap(),
      "{True, True, False, FullForm[Inequality[0, LessEqual, x, Less, 30]]}"
    );
  }

  #[test]
  fn inequality_numeric_evaluation() {
    assert_eq!(
      interpret("Inequality[1, Less, 3, Less, 5]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Inequality[1, Less, 0, Less, 5]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Inequality[1, Less, x, Less, 5] /. x -> 3").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Inequality[1, Less, x, Less, 5] /. x -> 0").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Inequality[1, LessEqual, 1, LessEqual, 5]").unwrap(),
      "True"
    );
  }
}

mod simplify {
  use super::*;

  // Arbitrary-precision input is simplified at its working precision (the
  // lowest precision among its numbers): expanding a Bernstein-form
  // polynomial does not lose the digits that per-coefficient error tracking
  // would, so every coefficient keeps the input's precision.
  #[test]
  fn arbitrary_precision_input_keeps_working_precision() {
    assert_eq!(
      interpret("Simplify[3.`4 (1.`4 - 1.`4 t)^2 + 2.5`6 t]").unwrap(),
      "3.`4. - 3.5`4.*t + 3.`4.*t^2"
    );
    assert_eq!(
      interpret(
        "Simplify[SetAccuracy[1.5 (1 - t)^2 - 3.2 (1 - t) t + 1.6 t^2, 4]]"
      )
      .unwrap(),
      "1.5`4. - 6.2000000000000001776`4.*t + 6.3000000000000002664`4.*t^2"
    );
    // A coefficient left small by cancellation keeps the working precision.
    assert_eq!(
      interpret(
        "ToString[Simplify[SetAccuracy[3.7 (1 - t)^2 + 7.2 (1 - t) t + 9.4 t^2, 4]], TraditionalForm]"
      )
      .unwrap(),
      "DisplayForm[FormBox[RowBox[{RowBox[{5.9000000000000003553`4.,  , SuperscriptBox[t, 2]}], -, RowBox[{0.2000000000000001776`4.,  , t}], +, 3.7000000000000001776`4.}], TraditionalForm]]"
    );
    // Machine-precision input stays machine precision.
    assert_eq!(
      interpret("Simplify[1.5 (1 - t)^2 - 3.2 (1 - t) t + 1.6 t^2]").unwrap(),
      "1.5 - 6.2*t + 6.300000000000001*t^2"
    );
  }

  #[test]
  fn common_radicals_are_extracted_inside_quotients() {
    for (code, expected) in [
      (
        "Simplify[Divide[Subtract[Sqrt[15], Times[2, Sqrt[3]]], Sqrt[25]]]",
        "(Sqrt[3]*(-2 + Sqrt[5]))/5",
      ),
      (
        "Simplify[(Sqrt[21]-2 Sqrt[3])/7]",
        "(Sqrt[3]*(-2 + Sqrt[7]))/7",
      ),
      (
        "Simplify[(Sqrt[30]-3 Sqrt[6])/11]",
        "(Sqrt[6]*(-3 + Sqrt[5]))/11",
      ),
      (
        "Simplify[(Sqrt[10]+3 Sqrt[2])/5]",
        "(Sqrt[2]*(3 + Sqrt[5]))/5",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn tangent_differences_cancel_shared_argument_terms() {
    for (code, expected) in [
      ("Simplify[Tan[x+y]-Tan[x]]", "Sec[x]*Sec[x + y]*Sin[y]"),
      (
        "Simplify[Tan[x+y]-Tan[x]+Sin[3x] Sin[x]]",
        "Sin[x]*Sin[3*x] + Sec[x]*Sec[x + y]*Sin[y]",
      ),
      ("Simplify[Tan[x+1]-Tan[x]]", "Sec[x]*Sec[1 + x]*Sin[1]"),
      ("Simplify[Tan[2x]-Tan[x]]", "Sec[2*x]*Tan[x]"),
      ("Simplify[Tan[x+y]-Tan[y]]", "Sec[y]*Sec[x + y]*Sin[x]"),
      (
        "Simplify[2 Tan[x+y]-2 Tan[x]]",
        "2*Sec[x]*Sec[x + y]*Sin[y]",
      ),
      ("Simplify[Tanh[x+y]-Tanh[x]]", "Sech[x]*Sech[x + y]*Sinh[y]"),
      ("Simplify[Tan[a]-Tan[b]]", "Tan[a] - Tan[b]"),
      ("Simplify[Tan[x+y]+Tan[x]]", "Tan[x] + Tan[x + y]"),
      ("Simplify[Cot[x+y]-Cot[x]]", "-Cot[x] + Cot[x + y]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn combine_like_terms() {
    assert_eq!(interpret("Simplify[x + x]").unwrap(), "2*x");
  }

  // Simplify prefers the square-free factored form when its FullForm node
  // count wins: -2*x*(-1 + x^2) is 8 nodes vs 9 for 2*x - 2*x^3 and for
  // -2*(-x + x^3). The count follows Wolfram's FullForm (Times/Plus
  // chains flat, -x as Times[-1, x]), not the display tree
  // (differential fuzzer, seed 1785246333519574598;
  // all wolframscript-verified).
  #[test]
  fn square_free_factored_form_wins_on_node_count() {
    assert_eq!(
      interpret("Simplify[2*x - 2*x^3]").unwrap(),
      "-2*x*(-1 + x^2)"
    );
    assert_eq!(
      interpret("Simplify[3*x - 3*x^3]").unwrap(),
      "-3*x*(-1 + x^2)"
    );
    assert_eq!(
      interpret("Simplify[6*x - 6*x^3]").unwrap(),
      "-6*x*(-1 + x^2)"
    );
    assert_eq!(
      interpret("Simplify[3*x^2 - 3*x^4]").unwrap(),
      "-3*x^2*(-1 + x^2)"
    );
    // The content-only extraction stays when it is cheaper …
    assert_eq!(interpret("Simplify[2*x + 2*x^3]").unwrap(), "2*(x + x^3)");
    // … the plain sum stays when everything else is more complex …
    assert_eq!(interpret("Simplify[x - x^3]").unwrap(), "x - x^3");
    assert_eq!(interpret("Simplify[3 - 3*x]").unwrap(), "3 - 3*x");
    assert_eq!(interpret("Simplify[9 - 9*x]").unwrap(), "9 - 9*x");
    // … and the fully factored linear split still wins where it should.
    assert_eq!(interpret("Simplify[2*x - 2*x^2]").unwrap(), "-2*(-1 + x)*x");
    assert_eq!(interpret("Simplify[-2*x - 2]").unwrap(), "-2*(1 + x)");
    assert_eq!(interpret("Simplify[100 - 100*x]").unwrap(), "-100*(-1 + x)");
  }

  // A rational function whose numerator and denominator share a
  // polynomial factor cancels it, and the surviving denominator is
  // displayed expanded (differential fuzzer, seed 1785246333519574598;
  // wolframscript-verified).
  #[test]
  fn rational_function_cancels_shared_factor() {
    assert_eq!(
      interpret("Simplify[(1 + 4*x + 3*x^2)/(2*x - 2*x^3)]").unwrap(),
      "(1 + 3*x)/(2*x - 2*x^2)"
    );
  }

  // Quotient displays around sign normalization and factored
  // denominators, all wolframscript-verified (differential fuzzer, seed
  // 1785246333519574598 follow-up):
  // - an already-canonical quotient is a fixed point, keeping even a
  //   factored denominator verbatim;
  // - a negative-content numerator flips both parts, the rebuilt
  //   denominator showing expanded when its leading coefficient ends up
  //   negative and in x^k-split form when positive;
  // - integer content never extracts from a denominator divisible by x
  //   ((1+3x)/(2*(-x+x^2)) is not a Wolfram display).
  #[test]
  fn quotient_sign_normalization_displays() {
    assert_eq!(
      interpret("Simplify[(1 + 3*x)/(2*(-1 + x)*x)]").unwrap(),
      "(1 + 3*x)/(2*(-1 + x)*x)"
    );
    assert_eq!(
      interpret("Simplify[(2 + x)/((-1 + x)*x)]").unwrap(),
      "(2 + x)/((-1 + x)*x)"
    );
    assert_eq!(
      interpret("Simplify[(1 + 3*x)/(2*x - 2*x^2)]").unwrap(),
      "(1 + 3*x)/(2*x - 2*x^2)"
    );
    assert_eq!(
      interpret("Simplify[(1 + 3*x)/(2*x^2 - 2*x)]").unwrap(),
      "(1 + 3*x)/(-2*x + 2*x^2)"
    );
    assert_eq!(
      interpret("Simplify[(-1 - 3*x)/(2*x^2 - 2*x)]").unwrap(),
      "(1 + 3*x)/(2*x - 2*x^2)"
    );
    assert_eq!(
      interpret("Simplify[(-1 - 3*x)/(2*(-1 + x)*x)]").unwrap(),
      "(1 + 3*x)/(2*x - 2*x^2)"
    );
    assert_eq!(
      interpret("Simplify[(-1 - 3*x)/(2*x - 2*x^2)]").unwrap(),
      "(1 + 3*x)/(2*(-1 + x)*x)"
    );
    assert_eq!(
      interpret("Simplify[(5*x)/((1 - x)*(2 + x))]").unwrap(),
      "(-5*x)/(-2 + x + x^2)"
    );
    assert_eq!(
      interpret("Simplify[(1 + x)/((1 - x)*(2 + x))]").unwrap(),
      "-((1 + x)/(-2 + x + x^2))"
    );
    assert_eq!(
      interpret("Simplify[1/(x^2*(-3 + 5*x))]").unwrap(),
      "1/(x^2*(-3 + 5*x))"
    );
  }

  // On a SimplifyCount tie the sign-only -(…) pull beats the numeric
  // content extraction (both count 16), while a strict win keeps the
  // extraction; wolframscript-verified (differential fuzzer, seed
  // 5520550946540289960).
  #[test]
  fn sign_pull_beats_extraction_on_tie() {
    assert_eq!(
      interpret("Simplify[(-2 - 4 x)/(1 + 5 x)]").unwrap(),
      "-((2 + 4*x)/(1 + 5*x))"
    );
    assert_eq!(
      interpret("Simplify[(-3 - 6 x)/(1 + 5 x)]").unwrap(),
      "-((3 + 6*x)/(1 + 5*x))"
    );
    assert_eq!(
      interpret("Simplify[(-4 - 8 x)/(1 + 5 x)]").unwrap(),
      "-((4 + 8*x)/(1 + 5*x))"
    );
    // Strict count wins keep the extraction.
    assert_eq!(
      interpret("Simplify[(-5 - 10 x)/(1 + 7 x)]").unwrap(),
      "(-5*(1 + 2*x))/(1 + 7*x)"
    );
    assert_eq!(
      interpret("Simplify[(-10 - 20 x)/(1 + 5 x)]").unwrap(),
      "(-10*(1 + 2*x))/(1 + 5*x)"
    );
    // Positive content and mixed signs stay plain.
    assert_eq!(
      interpret("Simplify[(2 + 4 x)/(1 + 5 x)]").unwrap(),
      "(2 + 4*x)/(1 + 5*x)"
    );
    assert_eq!(
      interpret("Simplify[(-2 + 4 x)/(1 + 5 x)]").unwrap(),
      "(-2 + 4*x)/(1 + 5*x)"
    );
  }

  // A monomial denominator with a coefficient displays the pull as a
  // rational prefactor; a coefficient-free monomial splits termwise
  // (wolframscript-verified).
  #[test]
  fn mono_denominator_pull_prefactor() {
    assert_eq!(
      interpret("Simplify[(-2 - 4 x)/(5 x)]").unwrap(),
      "-1/5*(2 + 4*x)/x"
    );
    assert_eq!(
      interpret("Simplify[(-1 - 4 x)/(5 x)]").unwrap(),
      "-1/5*(1 + 4*x)/x"
    );
    assert_eq!(
      interpret("Simplify[(-2 - 4 x)/(5 x^2)]").unwrap(),
      "-1/5*(2 + 4*x)/x^2"
    );
    assert_eq!(interpret("Simplify[(-2 - 4 x)/x]").unwrap(), "-4 - 2/x");
  }

  // Sums of c·x^e monomials with negative exponents: ALL-NEGATIVE
  // content never split-extracts; the recombined quotient over the
  // common x^k competes instead — full content out on unit cofactors,
  // sign and denominator lcm only otherwise. Positive content keeps the
  // split-extract with a strict-win, has-constant gate; all
  // wolframscript-verified.
  #[test]
  fn reciprocal_sum_recombination() {
    assert_eq!(interpret("Simplify[-4 - 2/x]").unwrap(), "-4 - 2/x");
    assert_eq!(interpret("Simplify[-4 - 2/x^2]").unwrap(), "-4 - 2/x^2");
    assert_eq!(interpret("Simplify[-2 - 2/x]").unwrap(), "(-2*(1 + x))/x");
    assert_eq!(
      interpret("Simplify[-2 - 2/x - 2 x]").unwrap(),
      "(-2*(1 + x + x^2))/x"
    );
    assert_eq!(
      interpret("Simplify[-2/5 - 2/(5 x)]").unwrap(),
      "(-2*(1 + x))/(5*x)"
    );
    assert_eq!(
      interpret("Simplify[-4/5 - 2/(5 x)]").unwrap(),
      "-1/5*(2 + 4*x)/x"
    );
    assert_eq!(
      interpret("Simplify[-4/3 - 2/(3 x)]").unwrap(),
      "-1/3*(2 + 4*x)/x"
    );
    assert_eq!(
      interpret("Simplify[-4/5 - 2/(5 x^2)]").unwrap(),
      "-4/5 - 2/(5*x^2)"
    );
    // InputForm of a Plus term whose negative coefficient sits on the *right*
    // factor of a Times (as Expand/Simplify can leave it, e.g.
    // Times[x^(-2), Rational[-2, 5]]) must still fold to a subtraction, not
    // render `+ -2/(5*x^2)`. Regression for the ToString[_, InputForm] path.
    assert_eq!(
      interpret("ToString[Expand[-4/5 - 2/(5 x^2)], InputForm]").unwrap(),
      "-4/5 - 2/(5*x^2)"
    );
    assert_eq!(
      interpret("ToString[Simplify[-4/5 - 2/(5 x^2)], InputForm]").unwrap(),
      "-4/5 - 2/(5*x^2)"
    );
    // Positive/mixed content split-extracts on a strict win with a
    // constant term present.
    assert_eq!(
      interpret("Simplify[-2 + 2/x + 2 x]").unwrap(),
      "2*(-1 + x^(-1) + x)"
    );
    assert_eq!(
      interpret("Simplify[-4 + 2/x + 2 x]").unwrap(),
      "2*(-2 + x^(-1) + x)"
    );
    assert_eq!(
      interpret("Simplify[4 + 2/x + 2 x]").unwrap(),
      "2*(2 + x^(-1) + x)"
    );
    // Ties and constant-free sums keep their form.
    assert_eq!(interpret("Simplify[4 + 2/x]").unwrap(), "4 + 2/x");
    assert_eq!(interpret("Simplify[-2 + 2/x]").unwrap(), "-2 + 2/x");
    assert_eq!(interpret("Simplify[2 - 2/x]").unwrap(), "2 - 2/x");
    assert_eq!(interpret("Simplify[2/x + 2 x]").unwrap(), "2/x + 2*x");
    assert_eq!(interpret("Simplify[-4 + 6/x]").unwrap(), "-4 + 6/x");
    assert_eq!(
      interpret("Simplify[-4/5 + 6/(5 x)]").unwrap(),
      "-4/5 + 6/(5*x)"
    );
  }

  // Simplify minimizes a Boolean expression when that reduces the leaf count
  // (idempotence/complementarity/absorption), but keeps Xor/Implies whose DNF
  // expansion is larger — matching wolframscript's cost model.
  #[test]
  fn boolean_minimization() {
    assert_eq!(interpret("Simplify[a && a]").unwrap(), "a");
    assert_eq!(interpret("Simplify[a || a]").unwrap(), "a");
    assert_eq!(interpret("Simplify[a && ! a]").unwrap(), "False");
    assert_eq!(interpret("Simplify[a || ! a]").unwrap(), "True");
    assert_eq!(interpret("Simplify[a && b && a]").unwrap(), "a && b");
    assert_eq!(interpret("Simplify[(a || b) && (a || ! b)]").unwrap(), "a");
    assert_eq!(interpret("Simplify[a || (a && b)]").unwrap(), "a");
    // Xor and Implies stay because minimizing them enlarges the expression.
    assert_eq!(interpret("Simplify[Xor[a, b]]").unwrap(), "Xor[a, b]");
    assert_eq!(
      interpret("Simplify[Implies[a, b]]").unwrap(),
      "Implies[a, b]"
    );
    // Non-reducible Boolean expressions and arithmetic are unchanged.
    assert_eq!(interpret("Simplify[a && b]").unwrap(), "a && b");
    assert_eq!(interpret("Simplify[a + a]").unwrap(), "2*a");
  }

  // An And/Or of repeated comparison predicates (opaque to BooleanMinimize)
  // collapses to the single predicate when every operand is identical.
  #[test]
  fn boolean_predicate_idempotence() {
    assert_eq!(interpret("Simplify[a > 2 && a > 2]").unwrap(), "a > 2");
    assert_eq!(interpret("Simplify[a > 2 || a > 2]").unwrap(), "a > 2");
    assert_eq!(interpret("Simplify[a == 1 && a == 1]").unwrap(), "a == 1");
    assert_eq!(
      interpret("Simplify[a > 2 && a > 2 && a > 2]").unwrap(),
      "a > 2"
    );
  }

  // Simplify pulls a -1 out in front of a quotient when the univariate
  // numerator's highest-degree coefficient is negative, or when the
  // denominator is entirely nonpositive; two flips cancel. All
  // wolframscript-verified (differential fuzzer, seeds
  // 1783520505113402110 and 1783530056735545937).
  #[test]
  fn quotient_minus_extraction() {
    assert_eq!(
      interpret(
        "Simplify[Divide[Plus[-2, Times[-3, x]], Plus[0, Times[4, x], \
         Times[3, Power[x, 2]]]]]"
      )
      .unwrap(),
      "-((2 + 3*x)/(4*x + 3*x^2))"
    );
    assert_eq!(
      interpret("Simplify[(1 - 5 x - 3 x^2 - x^3)/(-1 - 2 x + 4 x^2)]")
        .unwrap(),
      "-((-1 + 5*x + 3*x^2 + x^3)/(-1 - 2*x + 4*x^2))"
    );
    assert_eq!(
      interpret("Simplify[(2 + 3 x)/(-4 x - 3 x^2)]").unwrap(),
      "-((2 + 3*x)/(4*x + 3*x^2))"
    );
    assert_eq!(
      interpret("Simplify[(-2 - 3 x)/(-4 x - 3 x^2)]").unwrap(),
      "(2 + 3*x)/(4*x + 3*x^2)"
    );
    // Multivariate and non-polynomial numerators keep their form.
    assert_eq!(
      interpret("Simplify[(-b + d*y)/(a - c*y)]").unwrap(),
      "(-b + d*y)/(a - c*y)"
    );
    // Converse power reduction: (1 - Cos[2 x])/2 collapses to the power form.
    assert_eq!(interpret("Simplify[(1 - Cos[2*x])/2]").unwrap(), "Sin[x]^2");
    assert_eq!(interpret("Simplify[(1 + Cos[2*x])/2]").unwrap(), "Cos[x]^2");
    assert_eq!(
      interpret("Simplify[a (1 - Cos[2*x])/2]").unwrap(),
      "a*Sin[x]^2"
    );
  }

  // Univariate polynomial quotients follow the SimplifyCount candidate
  // selection (plain / content-extracted / minus-pulled / termwise-split
  // / flipped). Differential fuzzer, seed 1783631489573774000; all
  // wolframscript-verified.
  #[test]
  fn quotient_candidate_selection() {
    // fuzzer divergence #1: flip wins strictly
    assert_eq!(
      interpret(
        "Simplify[Divide[Plus[-5, Times[-1, x], Times[2, Power[x, 2]]], \
         Plus[3, Times[-5, x], Times[5, Power[x, 2]], Times[-4, Power[x, \
         3]]]]]"
      )
      .unwrap(),
      "(5 + x - 2*x^2)/(-3 + 5*x - 5*x^2 + 4*x^3)"
    );
    // fuzzer divergence #3: flip costs more, input form kept verbatim
    assert_eq!(
      interpret("Simplify[(2 + 2 x - 5 x^2)/(1 - 2 x)]").unwrap(),
      "(2 + 2*x - 5*x^2)/(1 - 2*x)"
    );
    // fuzzer divergence #5: numerator content extraction over a monomial
    assert_eq!(
      interpret("Simplify[(2 - 2 x + 2 x^2)/(5 x)]").unwrap(),
      "(2*(1 - x + x^2))/(5*x)"
    );
    // flip ties keep the plain form unless its first term is negative
    assert_eq!(
      interpret("Simplify[(2 + 3 x)/(1 - x)]").unwrap(),
      "(2 + 3*x)/(1 - x)"
    );
    assert_eq!(
      interpret("Simplify[(-2 + 3 x)/(1 - 2 x)]").unwrap(),
      "(2 - 3*x)/(-1 + 2*x)"
    );
    // a flipped denominator displays its content extracted
    assert_eq!(
      interpret("Simplify[(2 - x)/(5 - 5 x)]").unwrap(),
      "(-2 + x)/(5*(-1 + x))"
    );
    assert_eq!(
      interpret("Simplify[(5 - 4 x - 3 x^2)/(5 - 5 x)]").unwrap(),
      "(5 - 4*x - 3*x^2)/(5 - 5*x)"
    );
    // termwise split over monomial denominators when it costs less
    assert_eq!(
      interpret("Simplify[(6 - 4 x)/(5 x)]").unwrap(),
      "-4/5 + 6/(5*x)"
    );
    assert_eq!(
      interpret("Simplify[(2 + 2 x - 5 x^2)/(5 x)]").unwrap(),
      "2/5 + 2/(5*x) - x"
    );
    assert_eq!(
      interpret("Simplify[(5 + 3 x)/(5 x)]").unwrap(),
      "3/5 + x^(-1)"
    );
    // …but not when the quotient (or a factored numerator) is cheaper
    assert_eq!(
      interpret("Simplify[(6 - 4 x)/(5 x^2)]").unwrap(),
      "(6 - 4*x)/(5*x^2)"
    );
    assert_eq!(
      interpret("Simplify[(1 + 2 n + n^2)/n^2]").unwrap(),
      "(1 + n)^2/n^2"
    );
    // the pure sign normalization -a…/-b… → a…/b…
    assert_eq!(
      interpret("Simplify[(-2 + 2 x - 2 x^2)/(-1 + 2 x)]").unwrap(),
      "(2 - 2*x + 2*x^2)/(1 - 2*x)"
    );
    assert_eq!(
      interpret("Simplify[(-2 + 2 x - 2 x^2)/(-5 + 5 x)]").unwrap(),
      "(2 - 2*x + 2*x^2)/(5 - 5*x)"
    );
    // split results keep their form (no content re-extraction without a
    // constant term / strict SimplifyCount win)
    assert_eq!(
      interpret("Simplify[-4/5 + 6/(5*x)]").unwrap(),
      "-4/5 + 6/(5*x)"
    );
    assert_eq!(
      interpret("Simplify[(2 - 2 x + 2 x^2)/x]").unwrap(),
      "2*(-1 + x^(-1) + x)"
    );
  }

  // All-negative sums over reciprocal powers recombine over the common
  // x^(-k): with UNIT cofactors the full content comes out, otherwise
  // only the sign and denominator lcm — and the candidate loses when it
  // costs more than the split form (wolframscript-verified; differential
  // fuzzer, seed 1784234939556239488).
  #[test]
  fn negative_reciprocal_sum_recombines() {
    assert_eq!(interpret("Simplify[-2 - 2/x]").unwrap(), "(-2*(1 + x))/x");
    assert_eq!(
      interpret("Simplify[-2 - 2/x - 2 x]").unwrap(),
      "(-2*(1 + x + x^2))/x"
    );
    assert_eq!(
      interpret("Simplify[-2/5 - 2/(5 x)]").unwrap(),
      "(-2*(1 + x))/(5*x)"
    );
    // Non-unit cofactors only pull the sign and the denominator lcm —
    // and the Together candidate's raw denominator-product combine
    // ((-10 - 20*x)/(25*x)) must reduce its shared integer content
    // before the quotient selection displays it.
    assert_eq!(
      interpret("Simplify[-4/5 - 2/(5 x)]").unwrap(),
      "-1/5*(2 + 4*x)/x"
    );
    assert_eq!(
      interpret("Simplify[1/2 + 1/(2 x)]").unwrap(),
      "(1 + x)/(2*x)"
    );
    assert_eq!(
      interpret("Simplify[(-2 - 4 x)/(3 x)]").unwrap(),
      "-1/3*(2 + 4*x)/x"
    );
    // The recombined quotient loses when it counts higher than the sum.
    assert_eq!(interpret("Simplify[-4 - 2/x]").unwrap(), "-4 - 2/x");
    assert_eq!(interpret("Simplify[-4 - 2/x^2]").unwrap(), "-4 - 2/x^2");
    assert_eq!(
      interpret("Simplify[-4/5 - 2/(5 x^2)]").unwrap(),
      "-4/5 - 2/(5*x^2)"
    );
    // Mixed-sign sums with a positive content still split-extract —
    // three-term sums parse the raw Divide[c, x] term shape.
    assert_eq!(
      interpret("Simplify[-2 + 2/x + 2 x]").unwrap(),
      "2*(-1 + x^(-1) + x)"
    );
    assert_eq!(
      interpret("Simplify[4 + 2/x + 2 x]").unwrap(),
      "2*(2 + x^(-1) + x)"
    );
    assert_eq!(interpret("Simplify[4 + 2/x]").unwrap(), "4 + 2/x");
  }

  // Sums of radicals pull out their integer content (the content goes
  // negative only when EVERY term is negative). Differential fuzzer,
  // seed 1783537668073123846; wolframscript-verified.
  #[test]
  fn radical_sum_content_extraction() {
    assert_eq!(
      interpret(
        "Simplify[Plus[Times[Times[-1, Sqrt[9]], Times[4, Sqrt[5]]], \
         Times[Sqrt[19], Sqrt[9]]]]"
      )
      .unwrap(),
      "3*(-4*Sqrt[5] + Sqrt[19])"
    );
    assert_eq!(
      interpret("Simplify[Plus[9, Times[Sqrt[19], 9]]]").unwrap(),
      "9*(1 + Sqrt[19])"
    );
    assert_eq!(
      interpret("Simplify[-2 - 2*Sqrt[2]]").unwrap(),
      "-2*(1 + Sqrt[2])"
    );
    assert_eq!(
      interpret("Simplify[-9 + 9*Sqrt[19]]").unwrap(),
      "9*(-1 + Sqrt[19])"
    );
    assert_eq!(
      interpret("Simplify[(3/2) + (3/2)*Sqrt[2]]").unwrap(),
      "(3*(1 + Sqrt[2]))/2"
    );
    // Content 1 stays untouched.
    assert_eq!(
      interpret("Simplify[Sqrt[2] + Sqrt[3]]").unwrap(),
      "Sqrt[2] + Sqrt[3]"
    );
  }

  // A mixed-sign numerator with a negative leading coefficient only
  // pulls the minus out when the denominator is already in canonical
  // positive-leading form (differential fuzzer, seed
  // 1783537668073123846).
  #[test]
  fn no_flip_when_denominator_leading_negative() {
    assert_eq!(
      interpret("Simplify[(5 - 4 x - 3 x^2)/(5 - 5 x)]").unwrap(),
      "(5 - 4*x - 3*x^2)/(5 - 5*x)"
    );
  }

  // Standalone polynomials factor (2*x*(-1+2*x), canonical factor order),
  // and quotient NUMERATORS factor too — but a quotient's DENOMINATOR
  // stays expanded unless it collapses to a power of a single factor.
  #[test]
  fn factoring_respects_quotient_denominators() {
    assert_eq!(
      interpret("Simplify[4 x^2 - 2 x]").unwrap(),
      "2*x*(-1 + 2*x)"
    );
    assert_eq!(interpret("Simplify[x^2 + x]").unwrap(), "x*(1 + x)");
    assert_eq!(
      interpret("Simplify[1/(4 x + 3 x^2)]").unwrap(),
      "(4*x + 3*x^2)^(-1)"
    );
    assert_eq!(
      interpret(
        "Simplify[Divide[1, Plus[0, Times[2, x], Times[3, Power[x, 2]]]]]"
      )
      .unwrap(),
      "(2*x + 3*x^2)^(-1)"
    );
    assert_eq!(
      interpret("Simplify[(4 x^2 - 2 x)/(2 + 3 x)]").unwrap(),
      "(2*x*(-1 + 2*x))/(2 + 3*x)"
    );
    assert_eq!(interpret("Simplify[(x^2 + x)/3]").unwrap(), "(x*(1 + x))/3");
    // A denominator that IS a perfect power still factors.
    assert_eq!(
      interpret("Simplify[x^2/(1 - 3 x + 3 x^2 - x^3)]").unwrap(),
      "-(x^2/(-1 + x)^3)"
    );
  }

  // wolframscript's Simplify flips p/q → (-p)/(-q) only when the
  // denominator's leading sign is negative AND the numerator is constant
  // or itself negative-signed (found by the differential fuzzer).
  #[test]
  fn quotient_sign_flip_is_conditional() {
    assert_eq!(
      interpret("Simplify[(-1 - 5 x - 5 x^2)/(-5 + 2 x - 5 x^2 - 2 x^3)]")
        .unwrap(),
      "(1 + 5*x + 5*x^2)/(5 - 2*x + 5*x^2 + 2*x^3)"
    );
    assert_eq!(interpret("Simplify[3/(1 - x)]").unwrap(), "-3/(-1 + x)");
    assert_eq!(
      interpret("Simplify[(2 - x)/(1 - x)]").unwrap(),
      "(-2 + x)/(-1 + x)"
    );
    assert_eq!(interpret("Simplify[-x/(1 - x)]").unwrap(), "x/(-1 + x)");
    // Positive-leading numerators keep the quotient untouched.
    assert_eq!(
      interpret("Simplify[(1 + x)/(1 - x)]").unwrap(),
      "(1 + x)/(1 - x)"
    );
    assert_eq!(interpret("Simplify[x/(1 - x)]").unwrap(), "x/(1 - x)");
    assert_eq!(interpret("Simplify[1/(1 - x)]").unwrap(), "(1 - x)^(-1)");
  }

  // Numeric-content factoring follows the digit-weighted complexity with
  // a negative-count tie-break (found by the differential fuzzer:
  // Simplify[3 - 3x] over-factored to -3*(-1 + x)).
  #[test]
  fn numeric_content_factoring_threshold() {
    for (input, expected) in [
      // One-digit contents with a sign flip stay unfactored...
      ("Simplify[3 - 3*x]", "3 - 3*x"),
      ("Simplify[9 - 9*x]", "9 - 9*x"),
      // ... two-digit contents factor (fewer total digits win)
      ("Simplify[10 - 10*x]", "-10*(-1 + x)"),
      ("Simplify[100 - 100*x]", "-100*(-1 + x)"),
      // Sign-preserving ties prefer the factored form
      ("Simplify[2*x + 2]", "2*(1 + x)"),
      ("Simplify[3*x - 3*y]", "3*(x - y)"),
      // ... including when factoring REDUCES the negatives
      ("Simplify[-2*x - 2]", "-2*(1 + x)"),
      // Strictly fewer leaves always factors
      ("Simplify[2*x + 2*y]", "2*(x + y)"),
      ("Simplify[10*x + 10*y]", "10*(x + y)"),
      // No gain, no factoring
      ("Simplify[6*x + 9]", "9 + 6*x"),
      ("Simplify[4 - 4*x^2]", "4 - 4*x^2"),
      ("Simplify[-x - y]", "-x - y"),
      ("Simplify[x^2 - 2*x + 1]", "(-1 + x)^2"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // A standalone `c*Log[n]` (positive integers) folds to `Log[n^c]` when that
  // is simpler under wolframscript's digit-aware complexity measure. Large
  // powers (many digits) and symbolic bases/coefficients stay factored.
  #[test]
  fn folds_standalone_integer_log() {
    assert_eq!(interpret("Simplify[2*Log[2]]").unwrap(), "Log[4]");
    assert_eq!(interpret("Simplify[2*Log[3]]").unwrap(), "Log[9]");
    assert_eq!(interpret("Simplify[3*Log[3]]").unwrap(), "Log[27]");
    assert_eq!(interpret("Simplify[2*Log[100]]").unwrap(), "Log[10000]");
    // Right at the digit-count threshold for base 2: 2^13 folds, 2^14 does not.
    assert_eq!(interpret("Simplify[13*Log[2]]").unwrap(), "Log[8192]");
    assert_eq!(interpret("Simplify[14*Log[2]]").unwrap(), "14*Log[2]");
    // A large power stays factored (Log[1048576] is more complex).
    assert_eq!(interpret("Simplify[20*Log[2]]").unwrap(), "20*Log[2]");
    // 3^7 = 2187 has too many digits to be worth folding.
    assert_eq!(interpret("Simplify[7*Log[3]]").unwrap(), "7*Log[3]");
    // A symbolic base or coefficient is never folded.
    assert_eq!(interpret("Simplify[2*Log[x]]").unwrap(), "2*Log[x]");
    assert_eq!(interpret("Simplify[a*Log[2]]").unwrap(), "a*Log[2]");
    // A single Log is left as-is.
    assert_eq!(interpret("Simplify[Log[2]]").unwrap(), "Log[2]");
  }

  // Integer-base logs in a sum merge into a single Log, choosing between the
  // fully-merged `Log[prod n^c]` and the coefficient-GCD-factored `g*Log[…]`
  // forms by wolframscript's digit-aware complexity measure.
  #[test]
  fn merges_integer_logs_in_sum() {
    // Basic products and quotients.
    assert_eq!(interpret("Simplify[Log[2] + Log[3]]").unwrap(), "Log[6]");
    assert_eq!(interpret("Simplify[Log[6] - Log[2]]").unwrap(), "Log[3]");
    assert_eq!(
      interpret("Simplify[Log[2] + Log[3] + Log[5]]").unwrap(),
      "Log[30]"
    );
    // Coefficients: fully merged when the product stays small.
    assert_eq!(
      interpret("Simplify[3*Log[2] + 2*Log[3]]").unwrap(),
      "Log[72]"
    );
    assert_eq!(
      interpret("Simplify[5*Log[2] - Log[6]]").unwrap(),
      "Log[16/3]"
    );
    // Large shared coefficient: GCD-factored form wins over the huge product.
    assert_eq!(
      interpret("Simplify[20*Log[2] + 20*Log[3]]").unwrap(),
      "20*Log[6]"
    );
    assert_eq!(
      interpret("Simplify[4*Log[2] + 4*Log[3]]").unwrap(),
      "4*Log[6]"
    );
    // Right at the threshold between fully-merged and GCD-factored.
    assert_eq!(
      interpret("Simplify[3*Log[2] + 3*Log[3]]").unwrap(),
      "Log[216]"
    );
    // A negative result flips to `-Log[...]`.
    assert_eq!(interpret("Simplify[Log[2] - Log[3]]").unwrap(), "-Log[3/2]");
    assert_eq!(interpret("Simplify[-2*Log[2]]").unwrap(), "-Log[4]");
    // Logs cancel to zero.
    assert_eq!(interpret("Simplify[2*Log[2] - 2*Log[2]]").unwrap(), "0");
    // Non-log terms are kept alongside the merged Log.
    assert_eq!(interpret("Simplify[2*Log[2] + 1]").unwrap(), "1 + Log[4]");
    assert_eq!(interpret("Simplify[x + 2*Log[2]]").unwrap(), "x + Log[4]");
    // Symbolic bases/coefficients are never merged (would need a > 0 etc.).
    assert_eq!(
      interpret("Simplify[Log[a] + Log[b]]").unwrap(),
      "Log[a] + Log[b]"
    );
    assert_eq!(
      interpret("Simplify[a*Log[2] + b*Log[3]]").unwrap(),
      "a*Log[2] + b*Log[3]"
    );
  }

  // Simplify must keep the canonical radical form for a numeric base:
  // `2*Sqrt[2]` (= 2^1 * 2^(1/2)) stays factored rather than merging into the
  // less-standard `2^(3/2)`. Symbolic bases still merge (`x*Sqrt[x]`).
  #[test]
  fn keeps_numeric_radical_factored() {
    assert_eq!(interpret("Simplify[2*Sqrt[2]]").unwrap(), "2*Sqrt[2]");
    assert_eq!(interpret("Simplify[3*Sqrt[3]]").unwrap(), "3*Sqrt[3]");
    assert_eq!(interpret("Simplify[5*5^(1/2)]").unwrap(), "5*Sqrt[5]");
    assert_eq!(interpret("Simplify[2*2^(1/3)]").unwrap(), "2*2^(1/3)");
    // A bare radical power extracts its integer factor.
    assert_eq!(interpret("Simplify[2^(3/2)]").unwrap(), "2*Sqrt[2]");
    assert_eq!(interpret("Simplify[Sqrt[8]]").unwrap(), "2*Sqrt[2]");
  }

  #[test]
  fn symbolic_radical_still_merges() {
    assert_eq!(interpret("Simplify[x*Sqrt[x]]").unwrap(), "x^(3/2)");
  }

  #[test]
  fn combine_like_terms_implicit_coefficient() {
    // `x + 2 x` should collapse to `3*x` without needing Simplify.
    assert_eq!(interpret("x + 2 x").unwrap(), "3*x");
  }

  #[test]
  fn distribute_sign_over_parens() {
    // `a - (5 + a + 2 b) + 3 a q` — the negated parenthesis is distributed
    // and like terms collapse, leaving `-5 - 2*b + 3*a*q`.
    assert_eq!(
      interpret("a - (5+ a+ 2 b) + 3 a q").unwrap(),
      "-5 - 2*b + 3*a*q"
    );
  }

  #[test]
  fn pythagorean_identity_not_auto_simplified() {
    // Sin[1]^2 + Cos[1]^2 - 1 is not collapsed to 0 without Simplify —
    // the expression remains symbolic with a literal -1 (matches wolframscript).
    assert_eq!(
      interpret("1/(Sin[1]^2+Cos[1]^2-1)").unwrap(),
      "(-1 + Cos[1]^2 + Sin[1]^2)^(-1)"
    );
  }

  #[test]
  fn combine_powers() {
    assert_eq!(interpret("Simplify[x*x]").unwrap(), "x^2");
  }

  #[test]
  fn cancel_division() {
    assert_eq!(interpret("Simplify[(x^2 - 1)/(x - 1)]").unwrap(), "1 + x");
  }

  #[test]
  fn trivial() {
    assert_eq!(interpret("Simplify[5]").unwrap(), "5");
    assert_eq!(interpret("Simplify[x]").unwrap(), "x");
  }

  /// Regression test for issue #93: Simplify must handle canonical
  /// Times[Power[]] form identically to Divide form
  #[test]
  fn simplify_canonical_division_form() {
    assert_eq!(interpret("Simplify[(x^2 - 1)/(x - 1)]").unwrap(), "1 + x");
    assert_eq!(
      interpret("Simplify[(x^2 - 1) * (x - 1)^-1]").unwrap(),
      "1 + x"
    );
  }

  #[test]
  fn simplify_combines_conjugate_partial_fractions() {
    // Sum of complex-conjugate partial fractions must combine and factor the
    // resulting denominator: 1/2*(1/(1-I x)+1/(1+I x)) -> 1/(1+x^2).
    assert_eq!(
      interpret("Simplify[1/2 * (1/(1 - I x) + 1/(1 + I x))]").unwrap(),
      "(1 + x^2)^(-1)"
    );
    assert_eq!(
      interpret("Simplify[1/(1 - I x) + 1/(1 + I x)]").unwrap(),
      "2/(1 + x^2)"
    );
  }

  #[test]
  fn simplify_scalar_times_sum_of_fractions() {
    // `k * (sum of fractions)` must distribute and combine for any scalar k
    // (numeric, rational, or symbolic), not stay as an uncombined product.
    assert_eq!(
      interpret("Simplify[3 (1/(a - I x) + 1/(a + I x))]").unwrap(),
      "(6*a)/(a^2 + x^2)"
    );
    assert_eq!(
      interpret("Simplify[1/2 (1/(a - I x) + 1/(a + I x))]").unwrap(),
      "a/(a^2 + x^2)"
    );
    assert_eq!(
      interpret("Simplify[c (1/(a - I x) + 1/(a + I x))]").unwrap(),
      "(2*a*c)/(a^2 + x^2)"
    );
  }

  #[test]
  fn simplify_complex_conjugate_difference_sign() {
    // Together produces the correct `-2 I x` numerator; the Factor sign bug
    // used to flip it to `+2 I x` during Simplify.
    assert_eq!(
      interpret("Simplify[1/(1 + I x) - 1/(1 - I x)]").unwrap(),
      "((-2*I)*x)/(1 + x^2)"
    );
  }

  #[test]
  fn simplify_rational_equality_proves_true() {
    // Equation simplification must combine rational functions over a common
    // denominator, not just Expand: both sides reduce to 1/(1+x^2).
    assert_eq!(
      interpret("Simplify[1/2 * (1/(1 - I x) + 1/(1 + I x)) == 1/(1 + x*x)]")
        .unwrap(),
      "True"
    );
    // A genuinely-unequal pair stays an unevaluated comparison.
    assert_eq!(
      interpret("Simplify[1/(1 + x) == 1/(1 + x^2)]").unwrap(),
      "(1 + x)^(-1) == (1 + x^2)^(-1)"
    );
  }

  #[test]
  fn pythagorean_identity() {
    assert_eq!(interpret("Simplify[Sin[x]^2 + Cos[x]^2]").unwrap(), "1");
  }

  /// `Sin[u] Cos[u]` folds into `Sin[2 u]/2` when that is simpler.
  #[test]
  fn double_angle_product() {
    assert_eq!(interpret("Simplify[2 Sin[x] Cos[x]]").unwrap(), "Sin[2*x]");
    // The bare product is already the smaller form.
    assert_eq!(
      interpret("Simplify[Sin[x] Cos[x]]").unwrap(),
      "Cos[x]*Sin[x]"
    );
  }

  /// At a rational multiple of Pi the doubled angle evaluates on:
  /// 7 Cos[Pi/7] Sin[Pi/7] = 7/2 Sin[2 Pi/7] = 7/2 Cos[3 Pi/14].
  #[test]
  fn double_angle_product_at_rational_pi_multiples() {
    assert_eq!(
      interpret("Simplify[7 Cos[Pi/7] Sqrt[Sin[Pi/7]^2]]").unwrap(),
      "(7*Cos[(3*Pi)/14])/2"
    );
    assert_eq!(
      interpret("Simplify[8 Cos[Pi/8] Sin[Pi/8]]").unwrap(),
      "2*Sqrt[2]"
    );
    assert_eq!(
      interpret("Simplify[9 Cos[Pi/9] Sin[Pi/9]]").unwrap(),
      "(9*Sin[(2*Pi)/9])/2"
    );
  }

  /// The fold also reaches products inside sums, lists and function
  /// arguments, keeping the result only when it is smaller.
  #[test]
  fn double_angle_product_nested() {
    assert_eq!(
      interpret("Simplify[2 Pi/7 - 2 Cos[Pi/7] Sin[Pi/7]]").unwrap(),
      "(2*Pi)/7 - Cos[(3*Pi)/14]"
    );
    assert_eq!(
      interpret("Simplify[{2 Sin[x] Cos[x], y}]").unwrap(),
      "{Sin[2*x], y}"
    );
    assert_eq!(
      interpret("Simplify[f[2 Sin[x] Cos[x]] + 1]").unwrap(),
      "1 + f[Sin[2*x]]"
    );
    assert_eq!(
      interpret("Simplify[a + Sin[x] Cos[x]]").unwrap(),
      "a + Cos[x]*Sin[x]"
    );
  }

  /// FullSimplify is at least as strong as Simplify on double angles.
  #[test]
  fn full_simplify_double_angle_product() {
    assert_eq!(
      interpret("FullSimplify[2 Sin[x] Cos[x]]").unwrap(),
      "Sin[2*x]"
    );
    assert_eq!(
      interpret("FullSimplify[2 Sin[2 Pi/11] Cos[2 Pi/11]]").unwrap(),
      "Cos[(3*Pi)/22]"
    );
    assert_eq!(
      interpret("FullSimplify[{2 Sin[x] Cos[x], y}]").unwrap(),
      "{Sin[2*x], y}"
    );
    assert_eq!(
      interpret(
        "Expand[FullSimplify[7 (2 Pi/7 - 2 Cos[Pi/7] Sin[Pi/7] \
         + 2 Cos[3 Pi/14] Sin[3 Pi/14])]]"
      )
      .unwrap(),
      "2*Pi + 7*Cos[Pi/14] - 7*Cos[(3*Pi)/14]"
    );
  }

  #[test]
  fn pythagorean_with_coefficient() {
    assert_eq!(interpret("Simplify[2*Sin[x]^2 + 2*Cos[x]^2]").unwrap(), "2");
  }

  #[test]
  fn pythagorean_with_extra_terms() {
    assert_eq!(interpret("Simplify[Sin[y]^2 + Cos[y]^2 + 1]").unwrap(), "2");
  }

  // The hyperbolic Pythagorean identity Cosh[x]^2 - Sinh[x]^2 = 1.
  #[test]
  fn hyperbolic_pythagorean_identity() {
    assert_eq!(interpret("Simplify[Cosh[x]^2 - Sinh[x]^2]").unwrap(), "1");
    assert_eq!(
      interpret("FullSimplify[Cosh[x]^2 - Sinh[x]^2]").unwrap(),
      "1"
    );
    // Sinh^2 - Cosh^2 = -1 (the Cosh coefficient wins).
    assert_eq!(interpret("Simplify[Sinh[x]^2 - Cosh[x]^2]").unwrap(), "-1");
  }

  #[test]
  fn hyperbolic_pythagorean_with_coefficient() {
    assert_eq!(
      interpret("Simplify[3 Cosh[x]^2 - 3 Sinh[x]^2]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Simplify[2 Cosh[x]^2 - 2 Sinh[x]^2 + 5]").unwrap(),
      "7"
    );
  }

  #[test]
  fn pythagorean_induced_singularity() {
    // Simplify[1/(Sin[1]^2 + Cos[1]^2 - 1)] cancels to 1/0 → ComplexInfinity.
    // Regression for mathics test_structure.py:37 (test_numericq) ensuring
    // Simplify collapses exposed `0^(-1)` rather than leaving it raw.
    assert_eq!(
      interpret("Simplify[1/(Sin[1]^2 + Cos[1]^2 - 1)]").unwrap(),
      "ComplexInfinity"
    );
  }

  #[test]
  fn combine_like_denominator_fractions() {
    assert_eq!(interpret("Simplify[a/x + b/x]").unwrap(), "(a + b)/x");
  }

  // A number built from square roots that equals a rational is reduced to
  // it, whatever form it comes in.
  #[test]
  fn square_radical_numbers_reduce_to_rationals() {
    assert_eq!(
      interpret("Simplify[(-6 - 2 Sqrt[5])/(1 + Sqrt[5])^2]").unwrap(),
      "-1"
    );
    assert_eq!(
      interpret("Simplify[(6 + 2 Sqrt[5])/(1 + Sqrt[5])^2]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Simplify[1/(1 + Sqrt[2]) + 1/(1 - Sqrt[2])]").unwrap(),
      "-2"
    );
    // Irrational ones keep their form.
    assert_eq!(
      interpret("Simplify[Sqrt[2] + Sqrt[3]]").unwrap(),
      "Sqrt[2] + Sqrt[3]"
    );
  }

  // A sum over a quadratic radical denominator is rationalized when that is
  // simpler.
  #[test]
  fn rationalizes_sum_over_radical_denominator() {
    assert_eq!(
      interpret("FullSimplify[(1 + Sqrt[5])/(6 + 2 Sqrt[5])]").unwrap(),
      "(-1 + Sqrt[5])/4"
    );
    assert_eq!(
      interpret("Simplify[(2 + Sqrt[3])/(1 + Sqrt[3])]").unwrap(),
      "(1 + Sqrt[3])/2"
    );
  }

  // The result is evaluated (and simplified) again, so factors that cancel
  // do and the form of the input does not matter.
  #[test]
  fn result_is_reevaluated() {
    assert_eq!(
      interpret("FullSimplify[(-2 (-1 - Sqrt[5]))/(1 + Sqrt[5])^2]").unwrap(),
      interpret("FullSimplify[2/(1 + Sqrt[5])]").unwrap()
    );
  }

  #[test]
  fn combine_like_denominator_with_extra() {
    assert_eq!(
      interpret("Simplify[a/x + b/x + c/y]").unwrap(),
      "(a + b)/x + c/y"
    );
  }

  #[test]
  fn combine_fractions_different_denominators() {
    assert_eq!(
      interpret(
        "Simplify[k*q/(2*a^4*(1 + s)^(3/2)) + k*q*(1 + s)^(9/4)/(2*a^4)]"
      )
      .unwrap(),
      "(k*q*(1 + (1 + s)^(15/4)))/(2*a^4*(1 + s)^(3/2))"
    );
  }

  #[test]
  fn trig_polynomial_power_reduction() {
    // Simplify[D[Sin[x]^10, {x, 4}]] should use double-angle forms
    assert_eq!(
      interpret("Simplify[D[Sin[x]^10, {x, 4}]]").unwrap(),
      "10*(141 + 238*Cos[2*x] + 125*Cos[4*x])*Sin[x]^6"
    );
  }

  #[test]
  fn trig_polynomial_simple() {
    assert_eq!(
      interpret("Simplify[3*Cos[x]^2*Sin[x]^2 + Sin[x]^4]").unwrap(),
      "(2 + Cos[2*x])*Sin[x]^2"
    );
  }

  // A sum that combines into a single fraction must simplify to the same
  // form as the already-combined spelling of the same value: the sum used to
  // stop at `(12 - 8x)/13` (displayed `-((-12 + 8x)/13)`) while the quotient
  // reached the content-extracted `(-4*(-3 + 2x))/13`.
  #[test]
  fn sum_and_quotient_spellings_agree() {
    for spelling in [
      "Simplify[12/13 - (8*x)/13]",
      "Simplify[(12 - 8*x)/13]",
      "Simplify[(24 - 16*x)/26]",
      "Simplify[24/26 - (16*x)/26]",
    ] {
      assert_eq!(interpret(spelling).unwrap(), "(-4*(-3 + 2*x))/13");
    }
    assert_eq!(interpret("Simplify[3/2 + x/2]").unwrap(), "(3 + x)/2");
    assert_eq!(interpret("Simplify[(3 + x)/2]").unwrap(), "(3 + x)/2");
  }

  #[test]
  fn trig_polynomial_cos_dominant() {
    assert_eq!(
      interpret("Simplify[2*Cos[x]^4 - Cos[x]^2*Sin[x]^2]").unwrap(),
      "(Cos[x]^2*(1 + 3*Cos[2*x]))/2"
    );
  }

  #[test]
  fn equation_algebraically_equal() {
    // x^2 - y^2 == (x+y)(x-y) is always True
    assert_eq!(
      interpret("Simplify[x^2 - y^2 == (x + y)(x - y)]").unwrap(),
      "True"
    );
  }

  #[test]
  fn equation_expansion_equal() {
    assert_eq!(
      interpret("Simplify[(a + b)^2 == a^2 + 2 a b + b^2]").unwrap(),
      "True"
    );
  }

  #[test]
  fn equation_constant_difference_false() {
    // x^2 == x^2 + 1 is always False
    assert_eq!(interpret("Simplify[x^2 == x^2 + 1]").unwrap(), "False");
  }

  #[test]
  fn equation_symbolic_stays_unevaluated() {
    assert_eq!(interpret("Simplify[x == y]").unwrap(), "x == y");
  }

  // Both sides of a polynomial equation are divided by the constant
  // content all their terms share, numbers and constants like Pi alike.
  #[test]
  fn equation_cancels_common_constant_factor() {
    assert_eq!(interpret("Simplify[2 x == 4 y]").unwrap(), "x == 2*y");
    assert_eq!(
      interpret("Simplify[3 x + 6 == 9 y]").unwrap(),
      "2 + x == 3*y"
    );
    assert_eq!(interpret("Simplify[x/2 == y]").unwrap(), "x == 2*y");
    assert_eq!(interpret("Simplify[2 x^2 == 6]").unwrap(), "x^2 == 3");
    assert_eq!(interpret("Simplify[Pi x == Pi^2]").unwrap(), "x == Pi");
    assert_eq!(
      interpret("FullSimplify[Pi/2 (x - Pi) == -Pi (y - Pi/2)]").unwrap(),
      "-Pi + x == Pi - 2*y"
    );
  }

  // A symbolic factor may vanish, so it is not cancelled.
  #[test]
  fn equation_keeps_symbolic_common_factor() {
    assert_eq!(interpret("Simplify[a x == a y]").unwrap(), "a*x == a*y");
    assert_eq!(
      interpret("Simplify[1/(1 + x) == 1/(1 + x^2)]").unwrap(),
      "(1 + x)^(-1) == (1 + x^2)^(-1)"
    );
  }

  // Simplify applies FactorSquareFree to polynomial sums, not Factor:
  // square-free polynomials stay expanded even when the fully factored
  // form has fewer leaves (wolframscript-verified; found by the
  // differential fuzzer, seed 8250707).
  #[test]
  fn square_free_polynomials_stay_expanded() {
    assert_eq!(
      interpret("Simplify[-3 - 5 x + 2 x^2]").unwrap(),
      "-3 - 5*x + 2*x^2"
    );
    assert_eq!(
      interpret("Simplify[2 + 3 x + x^2]").unwrap(),
      "2 + 3*x + x^2"
    );
    assert_eq!(interpret("Simplify[x^2 - 1]").unwrap(), "-1 + x^2");
  }

  #[test]
  fn square_free_factorization_is_applied() {
    assert_eq!(
      interpret("Simplify[x^3 + 4 x^2 + 5 x + 2]").unwrap(),
      "(1 + x)^2*(2 + x)"
    );
    // FactorSquareFree keeps the square-free base whole: (-1+x^2)^2,
    // not (-1+x)^2*(1+x)^2.
    assert_eq!(
      interpret("Simplify[x^4 - 2 x^2 + 1]").unwrap(),
      "(-1 + x^2)^2"
    );
    assert_eq!(interpret("Simplify[x + x^2]").unwrap(), "x*(1 + x)");
    assert_eq!(interpret("Simplify[2 x + 2 x^2]").unwrap(), "2*x*(1 + x)");
  }
}

mod factor {
  use super::*;

  // A sum of fractions whose denominators cancel completely when put over
  // a common denominator factors as the polynomial that is left, not as
  // the original sum.
  #[test]
  fn sum_of_fractions_with_cancelling_denominators() {
    assert_eq!(
      interpret("Factor[1/(x - 1) - 1/(x + 1) + 2/(1 - x^2)]").unwrap(),
      "0"
    );
    assert_eq!(interpret("Factor[1/(x - 1) + 1/(1 - x)]").unwrap(), "0");
    assert_eq!(
      interpret("Factor[1/(x - 1) - 1/(x + 1) + 2/(1 - x^2) + x^2 - 1]")
        .unwrap(),
      "(-1 + x)*(1 + x)"
    );
    assert_eq!(interpret("Factor[a/(a - b) + b/(b - a)]").unwrap(), "1");
    assert_eq!(
      interpret("Factor[x/(x + y) + y/(x + y) + x y - 1]").unwrap(),
      "x*y"
    );
  }

  // A univariate polynomial with machine-number coefficients factors
  // numerically: the leading coefficient times monic linear factors for
  // the real roots and monic quadratics for complex-conjugate pairs, every
  // coefficient written out (`1.*x`, not `x`).
  #[test]
  fn inexact_real_roots() {
    assert_eq!(
      interpret("Factor[2. x^2 + 3. x + 1.]").unwrap(),
      "2.0000000000000004*(0.5 + 1.*x)*(1. + 1.*x)"
    );
    assert_eq!(
      interpret("Factor[x^3 - 1. x]").unwrap(),
      "1.*x*(-1. + 1.*x)*(1. + 1.*x)"
    );
    assert_eq!(interpret("Factor[2. y + 1.]").unwrap(), "2.*(0.5 + 1.*y)");
  }

  // The leading coefficient is rebuilt from |lc|^(1/n) per root, a factor
  // of degree k contributing its k-th power, in the order of the roots'
  // real parts — hence its last-place noise.
  #[test]
  fn inexact_leading_coefficient_rounding() {
    assert_eq!(
      interpret("Factor[3. x^2 - 1.]").unwrap(),
      "2.9999999999999996*(-0.5773502691896257 + 1.*x)*(0.5773502691896257 + 1.*x)"
    );
    assert_eq!(
      interpret("Factor[4. x^2 - 1.]").unwrap(),
      "4.*(-0.5 + 1.*x)*(0.5 + 1.*x)"
    );
    assert_eq!(
      interpret("Factor[-2. x^2 + 2.]").unwrap(),
      "-2.0000000000000004*(-1. + 1.*x)*(1. + 1.*x)"
    );
    assert_eq!(
      interpret("Factor[3. x^5 - 3. x^4]").unwrap(),
      "3.0000000000000004*x^4*(-1. + 1.*x)"
    );
    assert_eq!(
      interpret("Factor[2. x^5 - 2. x^3]").unwrap(),
      "2.000000000000001*x^3*(-1. + 1.*x)*(1. + 1.*x)"
    );
    assert_eq!(
      interpret("Factor[7. x^4 - 7.]").unwrap(),
      "6.999999999999998*(-1. + 1.*x)*(1. + 1.*x)*(1. + 1.*x^2)"
    );
    assert_eq!(
      interpret("Factor[-9. x^3 - 6. x^2 - 2. x - 5.]").unwrap(),
      "-9.*(1. + 1.*x)*(0.5555555555555556 - 0.3333333333333333*x + 1.*x^2)"
    );
  }

  #[test]
  fn inexact_complex_roots() {
    assert_eq!(
      interpret("Factor[-5. - 5. x - 5. x^2]").unwrap(),
      "-5.*(1. + 1.*x + 1.*x^2)"
    );
    // A lone irreducible quadratic keeps its coefficient ratios exactly.
    assert_eq!(
      interpret("Factor[-9. - 7. x - 6. x^2]").unwrap(),
      "-6.*(1.5 + 1.1666666666666667*x + 1.*x^2)"
    );
    assert_eq!(
      interpret("Factor[x^3 + x^2 + x + 1.]").unwrap(),
      "1.*(1. + 1.*x)*(1. + 1.*x^2)"
    );
    // Rebuilt from the roots once a root at zero is split off.
    assert_eq!(
      interpret("Factor[2. x^3 + 2. x^2 + 2. x]").unwrap(),
      "2.*x*(0.9999999999999999 + 1.*x + 1.*x^2)"
    );
    assert_eq!(
      interpret("Head[Factor[1.5 x^2 - 4.5 x + 3.]]").unwrap(),
      "Times"
    );
  }

  #[test]
  fn inexact_repeated_root() {
    assert_eq!(
      interpret("Factor[x^2 + 2. x + 1.]").unwrap(),
      "1.*(1. + 1.*x)^2"
    );
    assert_eq!(
      interpret("Factor[3. x^3 - 9. x - 6.]").unwrap(),
      "3.*(-2. + 1.*x)*(1. + 1.*x)^2"
    );
  }

  // A multivariate one only has its lexicographically leading coefficient
  // pulled out.
  #[test]
  fn inexact_multivariate() {
    assert_eq!(interpret("Factor[x y + 1.]").unwrap(), "1.*(1. + 1.*x*y)");
    assert_eq!(
      interpret("Factor[2. x^2 + 3. y^3 + 1.]").unwrap(),
      "2.*(0.5 + 1.*x^2 + 1.5*y^3)"
    );
    assert_eq!(
      interpret("Factor[3. x + 2. y^2]").unwrap(),
      "3.*(1.*x + 0.6666666666666666*y^2)"
    );
    assert_eq!(
      interpret("Factor[x^2 - 1. y^2]").unwrap(),
      "1.*(1.*x^2 - 1.*y^2)"
    );
    assert_eq!(
      interpret("Factor[2. a + 3. b + 4. c]").unwrap(),
      "2.*(1.*a + 1.5*b + 2.*c)"
    );
  }

  #[test]
  fn quadratic() {
    assert_eq!(
      interpret("Factor[x^2 + 3*x + 2]").unwrap(),
      "(1 + x)*(2 + x)"
    );
  }

  // General square-free factorization via Zassenhaus (mod-p Berlekamp +
  // Hensel lifting); found by the differential fuzzer, which produced a
  // product of two cubics that the cyclotomic/Kronecker paths missed.
  #[test]
  fn zassenhaus_products() {
    assert_eq!(
      interpret(
        "Factor[Times[Plus[3, Times[-3, x], Power[x, 2], Power[x, 3]], Plus[2, Times[-2, x], Times[-4, Power[x, 2]], Times[-3, Power[x, 3]]]]]"
      )
      .unwrap(),
      "-((3 - 3*x + x^2 + x^3)*(-2 + 2*x + 4*x^2 + 3*x^3))"
    );
    // Quartic times quadratic, both irreducible
    assert_eq!(
      interpret("Factor[(x^2 + 3)*(x^4 + x + 7)]").unwrap(),
      "(3 + x^2)*(7 + x + x^4)"
    );
    // Non-monic factors
    assert_eq!(
      interpret("Factor[(2*x^2 + 3*x + 4)*(3*x^2 + x + 5)]").unwrap(),
      "(4 + 3*x + 2*x^2)*(5 + x + 3*x^2)"
    );
    // Irreducible sextics and quartics stay whole
    assert_eq!(
      interpret("Factor[x^6 + 7*x^5 + 9*x^4 - 7*x^3 - 20*x^2 - 5*x + 12]")
        .unwrap(),
      "12 - 5*x - 20*x^2 - 7*x^3 + 9*x^4 + 7*x^5 + x^6"
    );
    assert_eq!(
      interpret("Factor[x^4 + x^3 + x^2 + x + 73]").unwrap(),
      "73 + x + x^2 + x^3 + x^4"
    );
  }

  // Coefficients in the thousands push the Landau–Mignotte lift target
  // past what the modulus cap used to allow, so these gave up and reported
  // the sextic as irreducible. They are the minimal-polynomial candidates
  // of square roots taken inside a cubic field, where each splits into a
  // conjugate pair of cubics.
  #[test]
  fn large_coefficient_sextics() {
    assert_eq!(
      interpret("Factor[5184 x^6 - 153 x^4 + 130 x^2 - 9]").unwrap(),
      "(3 + 2*x - 21*x^2 + 72*x^3)*(-3 + 2*x + 21*x^2 + 72*x^3)"
    );
    assert_eq!(
      interpret("Factor[5184 x^6 - 18729 x^4 + 23992 x^2 - 8464]").unwrap(),
      "(-92 + 260*x - 237*x^2 + 72*x^3)*(92 + 260*x + 237*x^2 + 72*x^3)"
    );
  }

  // A bare monomial factor sorts against sum factors by the canonical
  // Times rule (found by the differential fuzzer: the x used to trail).
  #[test]
  fn monomial_factor_position() {
    for (input, expected) in [
      ("Factor[x^3 + x^2 - x]", "x*(-1 + x + x^2)"),
      ("Factor[x^5 + x^4 - x^3]", "x^3*(-1 + x + x^2)"),
      // ... while the two-term negative-constant exception keeps the sum
      // first, and sums keep their construction order among themselves
      ("Factor[x^4 - x]", "(-1 + x)*x*(1 + x + x^2)"),
      ("Factor[x^3 - 2*x^2 + x]", "(-1 + x)^2*x"),
      ("Factor[x*y + y^2]", "y*(x + y)"),
      ("Factor[x*y - y^2]", "(x - y)*y"),
      (
        "FactorList[x^3 + x^2 - x]",
        "{{1, 1}, {x, 1}, {-1 + x + x^2, 1}}",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn modulus_option_factors_over_gf_p() {
    for (input, expected) in [
      (
        "Factor[x^5 + x + 1, Modulus -> 2]",
        "(1 + x + x^2)*(1 + x^2 + x^3)",
      ),
      (
        "Factor[x^8 + x^4 + 1, Modulus -> 3]",
        "(1 + x)^2*(2 + x)^2*(1 + x^2)^2",
      ),
      (
        "Factor[x^4 - 1, Modulus -> 5]",
        "(1 + x)*(2 + x)*(3 + x)*(4 + x)",
      ),
      // A non-unit leading coefficient stays as a constant prefactor
      ("Factor[2*x^4 + 2, Modulus -> 5]", "2*(2 + x^2)*(3 + x^2)"),
      ("Factor[x^2 + x, Modulus -> 2]", "x*(1 + x)"),
      // Equal-degree factors order by coefficients at the first differing
      // monomial from the top (needs the sum-vs-sum Times ordering rule)
      (
        "Factor[x^9 + x, Modulus -> 3]",
        "x*(2 + x^2 + x^4)*(2 + 2*x^2 + x^4)",
      ),
      // Repeated factors (including the derivative == 0 path f = g(x^p))
      ("Factor[(x + 1)^4, Modulus -> 2]", "(1 + x)^4"),
      ("Factor[x^6 + 1, Modulus -> 2]", "(1 + x)^2*(1 + x + x^2)^2"),
      ("Factor[x^2, Modulus -> 2]", "x^2"),
      // Constants reduce mod p
      ("Factor[5, Modulus -> 3]", "2"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn difference_of_squares() {
    assert_eq!(interpret("Factor[x^2 - 4]").unwrap(), "(-2 + x)*(2 + x)");
  }

  #[test]
  fn with_common_factor() {
    assert_eq!(
      interpret("Factor[2*x^2 + 6*x + 4]").unwrap(),
      "2*(1 + x)*(2 + x)"
    );
  }

  #[test]
  fn irreducible() {
    assert_eq!(interpret("Factor[x^2 + 1]").unwrap(), "1 + x^2");
  }

  // Regression: non-monic quadratics with rational (non-integer) roots must
  // factor via the rational-root theorem, ordering factors by leading
  // coefficient like wolframscript.
  #[test]
  fn non_monic_quadratic_rational_roots() {
    assert_eq!(
      interpret("Factor[6*x^2 + 11*x + 3]").unwrap(),
      "(3 + 2*x)*(1 + 3*x)"
    );
    assert_eq!(
      interpret("Factor[4*x^2 - 9]").unwrap(),
      "(-3 + 2*x)*(3 + 2*x)"
    );
    assert_eq!(
      interpret("Factor[6*x^2 - x - 2]").unwrap(),
      "(1 + 2*x)*(-2 + 3*x)"
    );
    assert_eq!(
      interpret("Factor[10*x^2 + 11*x + 3]").unwrap(),
      "(1 + 2*x)*(3 + 5*x)"
    );
    assert_eq!(
      interpret("Factor[12*x^2 + 7*x + 1]").unwrap(),
      "(1 + 3*x)*(1 + 4*x)"
    );
  }

  // Regression: a non-monic cubic that splits into three linear factors.
  #[test]
  fn non_monic_cubic_rational_roots() {
    assert_eq!(
      interpret("Factor[6*x^3 + 11*x^2 + 6*x + 1]").unwrap(),
      "(1 + x)*(1 + 2*x)*(1 + 3*x)"
    );
  }

  // Regression: numeric content on top of a non-monic factorization.
  #[test]
  fn non_monic_with_numeric_content() {
    assert_eq!(
      interpret("Factor[12*x^2 + 22*x + 6]").unwrap(),
      "2*(3 + 2*x)*(1 + 3*x)"
    );
  }

  // Regression: a leading minus over a multi-factor product is wrapped by
  // wolframscript as -((..)*(..)) and -(1 + x)^2, while a single irreducible
  // factor is returned expanded.
  #[test]
  fn negative_leading_sign_factorizations() {
    assert_eq!(
      interpret("Factor[-x^2 - 5*x - 6]").unwrap(),
      "-((2 + x)*(3 + x))"
    );
    assert_eq!(interpret("Factor[-(x + 1)^2]").unwrap(), "-(1 + x)^2");
    assert_eq!(interpret("Factor[-x - 2]").unwrap(), "-2 - x");
    assert_eq!(interpret("Factor[-x^2 - 1]").unwrap(), "-1 - x^2");
    assert_eq!(
      interpret("Factor[-6*x^2 - 11*x - 3]").unwrap(),
      "-((3 + 2*x)*(1 + 3*x))"
    );
  }

  #[test]
  fn cubic() {
    assert_eq!(
      interpret("Factor[x^3 - 1]").unwrap(),
      "(-1 + x)*(1 + x + x^2)"
    );
  }

  #[test]
  fn linear() {
    assert_eq!(interpret("Factor[2*x + 4]").unwrap(), "2*(2 + x)");
  }

  #[test]
  fn cyclotomic_x6_minus_1() {
    assert_eq!(
      interpret("Factor[x^6 - 1]").unwrap(),
      "(-1 + x)*(1 + x)*(1 - x + x^2)*(1 + x + x^2)"
    );
  }

  #[test]
  fn cyclotomic_x12_minus_1() {
    assert_eq!(
      interpret("Factor[x^12 - 1]").unwrap(),
      "(-1 + x)*(1 + x)*(1 + x^2)*(1 - x + x^2)*(1 + x + x^2)*(1 - x^2 + x^4)"
    );
  }

  #[test]
  fn cyclotomic_x100_minus_1() {
    assert_eq!(
      interpret("Factor[x^100 - 1]").unwrap(),
      "(-1 + x)*(1 + x)*(1 + x^2)*(1 - x + x^2 - x^3 + x^4)*(1 + x + x^2 + x^3 + x^4)*(1 - x^2 + x^4 - x^6 + x^8)*(1 - x^5 + x^10 - x^15 + x^20)*(1 + x^5 + x^10 + x^15 + x^20)*(1 - x^10 + x^20 - x^30 + x^40)"
    );
  }

  #[test]
  fn irreducible_x4_plus_1() {
    assert_eq!(interpret("Factor[x^4 + 1]").unwrap(), "1 + x^4");
  }

  #[test]
  fn cyclotomic_x4_minus_1() {
    assert_eq!(
      interpret("Factor[x^4 - 1]").unwrap(),
      "(-1 + x)*(1 + x)*(1 + x^2)"
    );
  }

  #[test]
  fn repeated_root_squared() {
    assert_eq!(interpret("Factor[x^2 + 2*x + 1]").unwrap(), "(1 + x)^2");
  }

  #[test]
  fn repeated_root_cubed() {
    assert_eq!(
      interpret("Factor[x^3 + 3*x^2 + 3*x + 1]").unwrap(),
      "(1 + x)^3"
    );
  }

  /// Fractions nested inside a sum's terms are put over one common
  /// denominator too, also when the bases are subscripted strings with no
  /// symbol in them.
  #[test]
  fn factor_combines_nested_fractions() {
    assert_eq!(
      interpret("Factor[a (1/b + 1/c) + 1]").unwrap(),
      "(a*b + a*c + b*c)/(b*c)"
    );
    assert_eq!(
      interpret(
        "Factor[x (1/Subscript[\"s\", 1] + 1/Subscript[\"s\", 2]) + y]"
      )
      .unwrap(),
      "(x*Subscript[s, 1] + x*Subscript[s, 2] + y*Subscript[s, 1]*Subscript[s, 2])/(Subscript[s, 1]*Subscript[s, 2])"
    );
    assert_eq!(
      interpret(
        "Denominator[Factor[x/(1/Subscript[\"s\", 1] + 1/Subscript[\"s\", 2]) + y]]"
      )
      .unwrap(),
      "Subscript[s, 1] + Subscript[s, 2]"
    );
  }

  #[test]
  fn factor_threads_over_list() {
    // Factor is Listable — threads over list arguments.
    assert_eq!(
      interpret("Factor[{x + x^2, 2 x + 2 y + 2}]").unwrap(),
      "{x*(1 + x), 2*(1 + x + y)}"
    );
  }

  #[test]
  fn factor_threads_over_equation() {
    // Factor on an equation factors each side separately, matching
    // wolframscript. Regression for mathics algebra.py:1393.
    assert_eq!(
      interpret("x^2 - x == 0 // Factor").unwrap(),
      "(-1 + x)*x == 0"
    );
  }

  #[test]
  fn factor_orders_sum_factors_by_ascending_degree() {
    // wolframscript lists sum factors ascending by degree, also inside a
    // negated product (wolframscript-verified; found by the differential
    // fuzzer, seed 8250707).
    assert_eq!(
      interpret("Factor[(-5 + 2 x - x^2 - x^3)*(-4 - 2 x + 5 x^2 + 3 x^3)]")
        .unwrap(),
      "-((1 + x)*(-4 + 2*x + 3*x^2)*(5 - 2*x + x^2 + x^3))"
    );
  }

  // Multivariate factorization (square-free decomposition + Hensel
  // lifting); https://github.com/ad-si/Woxi/issues/1157.
  #[test]
  fn multivariate_power_of_sum() {
    assert_eq!(
      interpret("Factor[Expand[(a + b + c + d)^3]]").unwrap(),
      "(a + b + c + d)^3"
    );
    assert_eq!(
      interpret("Factor[Expand[(a + b + c + d)^5]]").unwrap(),
      "(a + b + c + d)^5"
    );
  }

  #[test]
  fn multivariate_repeated_and_distinct_factors() {
    assert_eq!(
      interpret("Factor[Expand[(x + 2 y - 3 z)^2 (x y + z)]]").unwrap(),
      "(x + 2*y - 3*z)^2*(x*y + z)"
    );
    assert_eq!(
      interpret("Factor[Expand[(1 + x y z + x^2 y)^2 (x - y z^3)]]").unwrap(),
      "(1 + x^2*y + x*y*z)^2*(x - y*z^3)"
    );
  }

  #[test]
  fn multivariate_nonmonic_factors() {
    assert_eq!(
      interpret("Factor[Expand[(x^2 + y z + 1) (x y - z^3 + 2)]]").unwrap(),
      "(1 + x^2 + y*z)*(2 + x*y - z^3)"
    );
    assert_eq!(
      interpret("Factor[Expand[(2 x y - 3) (5 x^2 - y)]]").unwrap(),
      "(5*x^2 - y)*(-3 + 2*x*y)"
    );
  }

  #[test]
  fn multivariate_irreducible_cubic() {
    assert_eq!(
      interpret("Factor[a^3 + b^3 + c^3 - 3 a b c]").unwrap(),
      "(a + b + c)*(a^2 - a*b + b^2 - a*c - b*c + c^2)"
    );
    // Irreducible input stays unchanged.
    assert_eq!(interpret("Factor[x^4 + y^4]").unwrap(), "x^4 + y^4");
  }

  #[test]
  fn multivariate_square_has_lex_positive_factor() {
    assert_eq!(interpret("Factor[a^2 - 2 a b + b^2]").unwrap(), "(a - b)^2");
  }

  #[test]
  fn non_polynomial_atoms_are_generators() {
    assert_eq!(
      interpret("Factor[2 a x + 2 a Sin[x]]").unwrap(),
      "2*a*(x + Sin[x])"
    );
    assert_eq!(
      interpret("Factor[Sin[x]^2 - Cos[x]^2]").unwrap(),
      "-((Cos[x] - Sin[x])*(Cos[x] + Sin[x]))"
    );
  }
}

mod factor_multivariate {
  use super::*;

  // A high power in many variables: its square-free decomposition needs the
  // gcd with its derivative, which used to take many seconds.
  #[test]
  fn power_of_a_six_term_sum() {
    assert_eq!(
      interpret("Factor[Expand[(a + b + c + d - e - f)^11]]").unwrap(),
      "(a + b + c + d - e - f)^11"
    );
  }

  #[test]
  fn repeated_factors_in_several_variables() {
    assert_eq!(
      interpret("Factor[Expand[(x + y - 2 z)^3 (x - y)^2]]").unwrap(),
      "(x - y)^2*(x + y - 2*z)^3"
    );
  }

  #[test]
  fn bivariate_perfect_square() {
    assert_eq!(interpret("Factor[x^2 + 2*x*y + y^2]").unwrap(), "(x + y)^2");
  }

  #[test]
  fn bivariate_difference_of_squares() {
    assert_eq!(interpret("Factor[x^2 - y^2]").unwrap(), "(x - y)*(x + y)");
  }

  #[test]
  fn common_variable_factor() {
    assert_eq!(interpret("Factor[x^2*y + x*y^2]").unwrap(), "x*y*(x + y)");
  }

  #[test]
  fn negative_monomial_keeps_sign() {
    // A single monomial has no nontrivial factorization; the multivariate
    // content-extraction used to drop the leading sign (`-2 a x` → `2 a x`).
    assert_eq!(interpret("Factor[-2 a x]").unwrap(), "-2*a*x");
    assert_eq!(interpret("Factor[-6 x y]").unwrap(), "-6*x*y");
  }

  #[test]
  fn imaginary_monomial_keeps_sign() {
    // The imaginary unit parses as a symbol, so `-2 I x` was a two-"variable"
    // monomial that hit the same sign-dropping bug, yielding `(2 I) x`.
    assert_eq!(interpret("Factor[-2 I x]").unwrap(), "(-2*I)*x");
    assert_eq!(interpret("Factor[-I x]").unwrap(), "-I*x");
    assert_eq!(interpret("Factor[-3 I x^2]").unwrap(), "(-3*I)*x^2");
  }

  #[test]
  fn laurent_product_keeps_denominator() {
    // Expanding `a (1/b + 1/c)` yields the Laurent form `a/b + a/c`, which the
    // polynomial factorer mishandled by dropping `1/(b c)` and returning the
    // wrong value `a (b + c)`. Together first, then factor num/den.
    assert_eq!(
      interpret("Factor[a (1/b + 1/c)]").unwrap(),
      "(a*(b + c))/(b*c)"
    );
    // Simplify keeps the leaf-smaller uncombined form (matching wolframscript);
    // the point is that it no longer returns the *wrong* value `a (b + c)`.
    assert_eq!(
      interpret("Simplify[a (1/b + 1/c)]").unwrap(),
      "a*(b^(-1) + c^(-1))"
    );
  }

  #[test]
  fn perfect_cube() {
    assert_eq!(
      interpret("Factor[x^3 + 3*x^2*y + 3*x*y^2 + y^3]").unwrap(),
      "(x + y)^3"
    );
  }

  #[test]
  fn target_expression() {
    assert_eq!(
      interpret("Factor[Expand[Expand[(x + y)^2 + 9(2 + x)(x + y)]^3]]")
        .unwrap(),
      "(x + y)^3*(18 + 10*x + y)^3"
    );
  }

  #[test]
  fn irreducible_sum_of_squares() {
    assert_eq!(interpret("Factor[x^2 + y^2]").unwrap(), "x^2 + y^2");
  }

  #[test]
  fn with_numeric_gcd() {
    assert_eq!(
      interpret("Factor[6*x^2 + 12*x*y + 6*y^2]").unwrap(),
      "6*(x + y)^2"
    );
  }

  // Factor's internal grouping previously used a single-variable-first
  // sort that doesn't match Wolfram's canonical Times order, so e.g.
  // `Factor[x*a == x*b + x*c]` would emit `x*(b + c)` instead of
  // `(b + c)*x`. The result now flows through `times_ast` so factors are
  // canonically ordered.
  #[test]
  fn equation_canonical_factor_order() {
    assert_eq!(
      interpret("Factor[x a == x b + x c]").unwrap(),
      "a*x == (b + c)*x"
    );
  }

  // Regression: Factor[x^10 - y^10] used to time out (Kronecker
  // substitution produced a degree-110 sparse polynomial that
  // factor_integer_poly tried every cyclotomic divisor against). The
  // homogeneous-binomial fast path emits the cyclotomic decomposition
  // directly.
  #[test]
  fn x10_minus_y10_homogeneous() {
    assert_eq!(
      interpret("Factor[x^10 - y^10]").unwrap(),
      "(x - y)*(x + y)*(x^4 - x^3*y + x^2*y^2 - x*y^3 + y^4)*(x^4 + x^3*y + x^2*y^2 + x*y^3 + y^4)"
    );
  }

  #[test]
  fn x6_minus_y6_homogeneous() {
    assert_eq!(
      interpret("Factor[x^6 - y^6]").unwrap(),
      "(x - y)*(x + y)*(x^2 - x*y + y^2)*(x^2 + x*y + y^2)"
    );
  }

  #[test]
  fn x4_minus_y4_homogeneous() {
    assert_eq!(
      interpret("Factor[x^4 - y^4]").unwrap(),
      "(x - y)*(x + y)*(x^2 + y^2)"
    );
  }

  #[test]
  fn x8_minus_y8_homogeneous() {
    assert_eq!(
      interpret("Factor[x^8 - y^8]").unwrap(),
      "(x - y)*(x + y)*(x^2 + y^2)*(x^4 + y^4)"
    );
  }

  #[test]
  fn x12_minus_y12_homogeneous() {
    assert_eq!(
      interpret("Factor[x^12 - y^12]").unwrap(),
      "(x - y)*(x + y)*(x^2 + y^2)*(x^2 - x*y + y^2)*(x^2 + x*y + y^2)*(x^4 - x^2*y^2 + y^4)"
    );
  }

  // x^n + y^n should still factor for composite n (e.g. n = 6).
  #[test]
  fn x6_plus_y6_homogeneous() {
    assert_eq!(
      interpret("Factor[x^6 + y^6]").unwrap(),
      "(x^2 + y^2)*(x^4 - x^2*y^2 + y^4)"
    );
  }

  // Regression: the multivariate content extraction dropped the sign of the
  // integer content, yielding `4*(-x^2 + x*y - y^2)` instead of the
  // wolframscript form `-4*(x^2 - x*y + y^2)`. The content carries the sign
  // of the highest total-degree term (FactorTerms rule), and for |content|
  // > 1 the negative integer stays a standalone factor instead of being
  // absorbed into a polynomial factor.
  #[test]
  fn negative_integer_content_keeps_sign() {
    assert_eq!(
      interpret("Factor[-4*y^2 + 4*x*y - 4*x^2]").unwrap(),
      "-4*(x^2 - x*y + y^2)"
    );
    assert_eq!(
      interpret("Factor[4*y^2 - 4*x*y + 4*x^2]").unwrap(),
      "4*(x^2 - x*y + y^2)"
    );
    assert_eq!(
      interpret("Factor[-4*y^2 + 4*x*y + 4*x^2]").unwrap(),
      "4*(x^2 + x*y - y^2)"
    );
  }
}

mod factor_list {
  use super::*;

  #[test]
  fn normalized_factors_use_canonical_order() {
    for (input, expected) in [
      ("(5*x-2*x^2)^2", "{{1, 1}, {x, 2}, {-5 + 2*x, 2}}"),
      ("Expand[(5*x-2*x^2)^2]", "{{1, 1}, {x, 2}, {-5 + 2*x, 2}}"),
      ("x*(x-5)", "{{1, 1}, {-5 + x, 1}, {x, 1}}"),
      ("x*(2*x-5)", "{{1, 1}, {x, 1}, {-5 + 2*x, 1}}"),
      ("(3*x-1)*(2*x-5)", "{{1, 1}, {-5 + 2*x, 1}, {-1 + 3*x, 1}}"),
      ("(x^2+3)*(2*x-1)^2", "{{1, 1}, {-1 + 2*x, 2}, {3 + x^2, 1}}"),
      (
        "(x^2+7)*(x^2-2*x+3)",
        "{{1, 1}, {7 + x^2, 1}, {3 - 2*x + x^2, 1}}",
      ),
      (
        "(2*x^2+1)*(x^2+x+1)",
        "{{1, 1}, {1 + x + x^2, 1}, {1 + 2*x^2, 1}}",
      ),
    ] {
      let code = format!("FactorList[{input}]");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }

  // A factor's sign follows its lexicographically leading monomial (the
  // variables in canonical order): x - y stays, y^2 - x flips.
  #[test]
  fn multivariate_factor_sign() {
    assert_eq!(
      interpret("FactorList[(x - y) (x + y)]").unwrap(),
      "{{1, 1}, {x - y, 1}, {x + y, 1}}"
    );
    assert_eq!(
      interpret("FactorList[y - x]").unwrap(),
      "{{-1, 1}, {x - y, 1}}"
    );
    assert_eq!(
      interpret("FactorList[y^2 - x]").unwrap(),
      "{{-1, 1}, {x - y^2, 1}}"
    );
    assert_eq!(
      interpret("FactorList[b c - a]").unwrap(),
      "{{-1, 1}, {a - b*c, 1}}"
    );
  }

  #[test]
  fn cubic() {
    assert_eq!(
      interpret("FactorList[x^3 - 1]").unwrap(),
      "{{1, 1}, {-1 + x, 1}, {1 + x + x^2, 1}}"
    );
  }

  #[test]
  fn with_numeric_coefficient() {
    assert_eq!(
      interpret("FactorList[2*x^2 + 4*x + 2]").unwrap(),
      "{{2, 1}, {1 + x, 2}}"
    );
  }

  /// wolframscript normalizes every factor to a positive leading
  /// coefficient and moves the sign into the unit entry. A factor whose
  /// numeric content is ±1 — `Factor[-(1 + x)]` is the bare sum `-1 - x` —
  /// used to keep the sign, giving `{{1, 1}, {-1 - x, 1}}`. Found by the
  /// differential fuzzer.
  #[test]
  fn unit_content_moves_into_the_unit_entry() {
    assert_eq!(
      interpret("FactorList[-(1 + x)]").unwrap(),
      "{{-1, 1}, {1 + x, 1}}"
    );
    assert_eq!(
      interpret("FactorList[1 - x]").unwrap(),
      "{{-1, 1}, {-1 + x, 1}}"
    );
    assert_eq!(
      interpret("FactorList[2 - x]").unwrap(),
      "{{-1, 1}, {-2 + x, 1}}"
    );
    assert_eq!(
      interpret("FactorList[-x - y]").unwrap(),
      "{{-1, 1}, {x + y, 1}}"
    );
    assert_eq!(
      interpret("FactorList[-x^2 - x - 1]").unwrap(),
      "{{-1, 1}, {1 + x + x^2, 1}}"
    );
    assert_eq!(
      interpret("FactorList[-1/2 - x/2]").unwrap(),
      "{{-1, 1}, {2, -1}, {1 + x, 1}}"
    );
  }

  /// An even exponent absorbs the sign, so only odd multiplicities flip
  /// the unit: `-(1 + x)^2` keeps its `-1`, `(-(1 + x))^2` has none.
  #[test]
  fn even_exponents_absorb_the_sign() {
    assert_eq!(
      interpret("FactorList[-(1 + x)^2]").unwrap(),
      "{{-1, 1}, {1 + x, 2}}"
    );
    assert_eq!(
      interpret("FactorList[(-(1 + x))^2]").unwrap(),
      "{{1, 1}, {1 + x, 2}}"
    );
    assert_eq!(
      interpret("FactorList[-(1 + x)^3]").unwrap(),
      "{{-1, 1}, {1 + x, 3}}"
    );
  }

  /// A denominator factor is normalized too, and its negative exponent is
  /// odd, so it flips the unit as well.
  #[test]
  fn denominator_factors_are_normalized() {
    assert_eq!(
      interpret("FactorList[-(1 + x)/(2 + x)]").unwrap(),
      "{{-1, 1}, {1 + x, 1}, {2 + x, -1}}"
    );
    assert_eq!(
      interpret("FactorList[(1 + x)/(-2 - x)]").unwrap(),
      "{{-1, 1}, {1 + x, 1}, {2 + x, -1}}"
    );
  }

  #[test]
  fn modulus_option_factors_over_gf_p() {
    for (input, expected) in [
      (
        "FactorList[x^8 + x^4 + 1, Modulus -> 3]",
        "{{1, 1}, {1 + x, 2}, {2 + x, 2}, {1 + x^2, 2}}",
      ),
      (
        "FactorList[x^5 + x + 1, Modulus -> 2]",
        "{{1, 1}, {1 + x + x^2, 1}, {1 + x^2 + x^3, 1}}",
      ),
      (
        "FactorList[2*x^4 + 2, Modulus -> 5]",
        "{{2, 1}, {2 + x^2, 1}, {3 + x^2, 1}}",
      ),
      ("FactorList[5, Modulus -> 3]", "{{2, 1}}"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn irreducible() {
    assert_eq!(
      interpret("FactorList[x^2 + 1]").unwrap(),
      "{{1, 1}, {1 + x^2, 1}}"
    );
  }

  #[test]
  fn constant() {
    assert_eq!(interpret("FactorList[6]").unwrap(), "{{6, 1}}");
  }

  #[test]
  fn quartic() {
    assert_eq!(
      interpret("FactorList[x^4 - 1]").unwrap(),
      "{{1, 1}, {-1 + x, 1}, {1 + x, 1}, {1 + x^2, 1}}"
    );
  }

  #[test]
  fn repeated_root() {
    assert_eq!(
      interpret("FactorList[x^3 + 3*x^2 + 3*x + 1]").unwrap(),
      "{{1, 1}, {1 + x, 3}}"
    );
  }

  #[test]
  fn quadratic() {
    assert_eq!(
      interpret("FactorList[x^2 + 3*x + 2]").unwrap(),
      "{{1, 1}, {1 + x, 1}, {2 + x, 1}}"
    );
  }

  #[test]
  fn rational_number() {
    // A rational splits into numerator/denominator entries (kept whole, not
    // prime-factored): {p, 1} then {q, -1}.
    assert_eq!(interpret("FactorList[3/4]").unwrap(), "{{3, 1}, {4, -1}}");
    assert_eq!(interpret("FactorList[6/35]").unwrap(), "{{6, 1}, {35, -1}}");
    // A unit numerator is elided.
    assert_eq!(interpret("FactorList[1/2]").unwrap(), "{{2, -1}}");
    // The sign rides on the numerator.
    assert_eq!(interpret("FactorList[-3/4]").unwrap(), "{{-3, 1}, {4, -1}}");
    assert_eq!(interpret("FactorList[-1/2]").unwrap(), "{{-1, 1}, {2, -1}}");
  }

  #[test]
  fn negative_integer_constant() {
    assert_eq!(interpret("FactorList[-6]").unwrap(), "{{-6, 1}}");
    assert_eq!(interpret("FactorList[-1]").unwrap(), "{{-1, 1}}");
  }

  #[test]
  fn rational_function() {
    // Denominator factors carry negative exponents and come after the
    // numerator factors.
    assert_eq!(
      interpret("FactorList[(x^2 - 1)/(x + 2)]").unwrap(),
      "{{1, 1}, {-1 + x, 1}, {1 + x, 1}, {2 + x, -1}}"
    );
    // The rational content becomes the leading {q, -1} entry.
    assert_eq!(
      interpret("FactorList[(x^2 - 1)/2]").unwrap(),
      "{{2, -1}, {-1 + x, 1}, {1 + x, 1}}"
    );
    // Numerator content + numerator/denominator polynomial factors.
    assert_eq!(
      interpret("FactorList[6*(x - 1)/(x + 2)]").unwrap(),
      "{{6, 1}, {-1 + x, 1}, {2 + x, -1}}"
    );
    // A pure reciprocal polynomial: all factors in the denominator.
    assert_eq!(
      interpret("FactorList[2/(x^2 - 1)]").unwrap(),
      "{{2, 1}, {-1 + x, -1}, {1 + x, -1}}"
    );
  }
}

mod cancel {
  use super::*;

  // A Cancel result is evaluated, so the products in it are flat; a
  // later Cancel of an expression built from it keeps its value (the
  // rational factor nested in `Times[-1, Times[-1/432, …]]` was lost).
  #[test]
  fn result_feeds_a_later_cancel_unchanged_in_value() {
    clear_state();
    assert_eq!(
      interpret(
        "t = Cancel[(9/a + 3/(a (a^2 - 1)) - a/(a^2 - 1))/12]; \
         s = q t (3 - a^2)/(a^2 - 1)/36 + q^3 t/(54 (a^2 - 1)); \
         Together[Cancel[s/p] - s/p]"
      )
      .unwrap(),
      "0"
    );
    assert_eq!(
      interpret("StringFreeQ[ToString[FullForm[t]], \"Times[-1, Times[\"]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn expanded_numerator_powers_are_not_newly_factored() {
    for head in ["Cancel", "Together"] {
      for (expr, expected) in [
        ("(2-4x+2x^2)/(-5-4x^3)", "(-2*(1 - 2*x + x^2))/(5 + 4*x^3)"),
        ("(1-2x+x^2)/(1+x^3)", "(1 - 2*x + x^2)/(1 + x^3)"),
        ("(1-x)^2/(1+x^3)", "(-1 + x)^2/(1 + x^3)"),
        ("(1-x)^3/(1+x^4)", "-((-1 + x)^3/(1 + x^4))"),
        (
          "(3+9z+9z^2+3z^3)/(7+z^4)",
          "(3*(1 + 3*z + 3*z^2 + z^3))/(7 + z^4)",
        ),
      ] {
        let code = format!("{head}[{expr}]");
        assert_eq!(interpret(&code).unwrap(), expected, "{code}");
      }
    }
  }

  // A radical of a quotient with a symbolic denominator stays whole (one
  // with a numeric denominator splits), so D's cancellation no longer turns
  // `(m w/h)^(1/4)` into `(m w)^(1/4)/h^(1/4)` and like terms meet: the
  // lowering operator annihilates the oscillator ground state (Demonstration
  // EnergyLevelsOfAQuantumHarmonicOscillatorInSecondQuantization).
  // Radicals of one symbolic base cancel as powers of its root, sums are
  // canceled term by term, and Simplify uses both: the number operator
  // gives the level n for every oscillator eigenstate, quickly — the
  // heuristic gcd of the six-variable quotients D cancels is bounded
  // instead of retrying 6^depth images.
  #[test]
  fn radicals_of_one_base_and_sums() {
    assert_eq!(
      interpret(
        "{Cancel[(Sqrt[r] + r)/Sqrt[r]], Cancel[(r - 1)/(Sqrt[r] - 1)], \
          Cancel[(a^(3/2) + a^(5/2) x)/(a^(1/2) + a^(3/2) x)], \
          Cancel[(x^2 - 1)/(x - 1) + (x^2 - 4)/(x - 2)], Cancel[1/x + 1/y], \
          Cancel[x/(x + x y) + 2]}"
      )
      .unwrap(),
      "{1 + Sqrt[r], 1 + Sqrt[r], a, 3 + 2*x, x^(-1) + y^(-1), 2 + (1 + y)^(-1)}"
    );
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "p := -I h D[#, x] &; a = Sqrt[m w/(2 h)] (x # + I/(m w) p@#) &; \
         ad = Sqrt[m w/(2 h)] (x # - I/(m w) p@#) &; \
         psi[n_] := (m w/h)^(1/4) 1/Sqrt[2^n n! Sqrt[Pi]] Exp[-z^2/2] HermiteH[n, z] /. \
           z -> Sqrt[m w/h] x; \
         Table[Simplify[ad[a[psi[n]]]/psi[n]], {n, 0, 3}]"
      )
      .unwrap(),
      "{0, 1, 2, 3}"
    );
    assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
  }

  #[test]
  fn radical_of_symbolic_quotient_stays_whole() {
    assert_eq!(
      interpret(
        "{Cancel[Sqrt[m/h]], Cancel[(m/2)^(1/4)], D[(m/h)^(1/4) x, x], \
          Together[Sqrt[m/h] + 1/x], Together[(m/2)^(1/4) + 1/x]}"
      )
      .unwrap(),
      "{Sqrt[m/h], m^(1/4)/2^(1/4), (m/h)^(1/4), (1 + Sqrt[m/h]*x)/x, \
       (2 + 2^(3/4)*m^(1/4)*x)/(2*x)}"
    );
    assert_eq!(
      interpret(
        "p := -I h D[#, x] &; a = Sqrt[m w/(2 h)] (x # + I/(m w) p@#) &; \
         a[(m w/h)^(1/4) Exp[-m w x^2/(2 h)]]"
      )
      .unwrap(),
      "0"
    );
  }

  // A function call that appears only on one side of the quotient is a
  // coefficient for the polynomial engine, exactly like a plain symbol
  // (wolframscript-verified).
  #[test]
  fn cancel_with_call_coefficients() {
    assert_eq!(
      interpret("Cancel[(-1 + f[a] + z - 2 f[a] z + f[a] z^2)/((-1 + z) z)]")
        .unwrap(),
      "(1 - f[a] + z*f[a])/z"
    );
    assert_eq!(
      interpret("Cancel[(-1 + s[1] + z - 2 s[1] z + s[1] z^2)/((-1 + z) z)]")
        .unwrap(),
      "(1 - s[1] + z*s[1])/z"
    );
  }

  #[test]
  fn cancel_simple() {
    assert_eq!(interpret("Cancel[(x^2 - 1)/(x - 1)]").unwrap(), "1 + x");
  }

  // Cancel keeps quotient numerators EXPANDED, pulling out only their
  // numeric content — unlike Simplify, which factors them. A bare
  // negative-constant denominator absorbs its sign into the numerator.
  // (differential fuzzer, seed 1783537668073123846; wolframscript-verified)
  #[test]
  fn cancel_keeps_numerator_expanded() {
    assert_eq!(
      interpret(
        "Cancel[Divide[Plus[0, Times[4, x], Times[2, Power[x, 2]]], \
         Plus[-3, Times[-4, x], Times[2, Power[x, 2]]]]]"
      )
      .unwrap(),
      "(2*(2*x + x^2))/(-3 - 4*x + 2*x^2)"
    );
    assert_eq!(
      interpret("Cancel[(4 x^2 - 2 x)/(2 + 3 x)]").unwrap(),
      "(2*(-x + 2*x^2))/(2 + 3*x)"
    );
    assert_eq!(
      interpret("Cancel[Divide[Plus[0, x, Power[x, 2]], -3]]").unwrap(),
      "(-x - x^2)/3"
    );
    assert_eq!(
      interpret("Cancel[(x^2 + x)/(3 + x)]").unwrap(),
      "(x + x^2)/(3 + x)"
    );
    // The perfect-power denominator collapse is kept.
    assert_eq!(
      interpret("Cancel[x^2/(1 - 3 x + 3 x^2 - x^3)]").unwrap(),
      "-(x^2/(-1 + x)^3)"
    );
  }

  #[test]
  fn cancel_cubic() {
    assert_eq!(interpret("Cancel[(x^3 - x)/(x^2 - 1)]").unwrap(), "x");
  }

  /// A quotient whose "variables" are opaque subexpressions — an applied
  /// function, a part extraction, a transcendental call — cancels the same
  /// way it would with plain symbols in their place. The polynomial gcd
  /// only knows how to take a symbol as a variable, so these are
  /// abstracted into stand-in symbols first and put back afterwards
  /// (`opaque_atoms`); without that, such a quotient came back untouched.
  #[test]
  fn cancel_over_opaque_subexpressions() {
    for (code, expected) in [
      ("Cancel[(f[1]*f[2] - f[2]^2)/(f[1] - f[2])]", "f[2]"),
      ("Cancel[(q[[1]]^2 - 1)/(q[[1]] - 1)]", "1 + q[[1]]"),
      ("Cancel[(Log[x]^2 - 1)/(Log[x] - 1)]", "1 + Log[x]"),
      ("Simplify[(f[1]*f[2] - f[2]^2)/(f[1] - f[2])]", "f[2]"),
      ("Simplify[(Log[x]^2 - 1)/(Log[x] - 1)]", "1 + Log[x]"),
      ("Simplify[Sin[x]/(2*Sin[x])]", "1/2"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn cancel_symbolic_common_factor() {
    assert_eq!(interpret("Cancel[(a*b)/(a*c)]").unwrap(), "b/c");
  }

  #[test]
  fn cancel_symbolic_powers() {
    assert_eq!(interpret("Cancel[(a^2*b)/(a*b^2)]").unwrap(), "a/b");
  }

  #[test]
  fn cancel_numeric_content() {
    assert_eq!(interpret("Cancel[(2*x)/(4*x)]").unwrap(), "1/2");
  }

  #[test]
  fn cancel_mixed_symbolic_and_poly() {
    assert_eq!(interpret("Cancel[(a*b*x)/(a*c*x^2)]").unwrap(), "b/(c*x)");
  }

  #[test]
  fn cancel_quadratic() {
    assert_eq!(
      interpret("Cancel[(x^2 + 2*x + 1)/(x + 1)]").unwrap(),
      "1 + x"
    );
  }

  /// Regression test for issue #93: Cancel must handle canonical
  /// Times[Power[]] form identically to Divide form
  #[test]
  fn cancel_canonical_times_power_form() {
    // Both forms must produce the same result
    assert_eq!(interpret("Cancel[(x^2 - 1)/(x - 1)]").unwrap(), "1 + x");
    assert_eq!(
      interpret("Cancel[(x^2 - 1) * (x - 1)^-1]").unwrap(),
      "1 + x"
    );
  }

  // Cancel keeps an all-negative numerator inline where Simplify would
  // pull -(...) out front (differential fuzzer, seed 8887;
  // wolframscript-verified).
  #[test]
  fn cancel_keeps_negative_content_numerator() {
    assert_eq!(
      interpret("Cancel[(-5 - 2 x - 4 x^2)/(3 + 2 x^2 + 5 x^3)]").unwrap(),
      "(-5 - 2*x - 4*x^2)/(3 + 2*x^2 + 5*x^3)"
    );
    // Simplify's minus-extraction on the same input is unchanged.
    assert_eq!(
      interpret("Simplify[(-5 - 2 x - 4 x^2)/(3 + 2 x^2 + 5 x^3)]").unwrap(),
      "-((5 + 2*x + 4*x^2)/(3 + 2*x^2 + 5*x^3))"
    );
  }

  // A flipped denominator leaves its integer content behind as a plain
  // numeric factor, raised to the factor's power; a unit-monomial
  // numerator hoists it into a rational prefactor
  // (wolframscript-verified).
  #[test]
  fn cancel_flipped_denominator_content_forms() {
    assert_eq!(interpret("Cancel[x/(2 - 2 x)]").unwrap(), "-1/2*x/(-1 + x)");
    assert_eq!(
      interpret("Cancel[(x/2)/(1 - x)]").unwrap(),
      "-1/2*x/(-1 + x)"
    );
    assert_eq!(
      interpret("Cancel[(x y)/(2 - 2 x)]").unwrap(),
      "-1/2*(x*y)/(-1 + x)"
    );
    assert_eq!(
      interpret("Cancel[(3 - 5 x)/(2 - 2 x)]").unwrap(),
      "(-3 + 5*x)/(2*(-1 + x))"
    );
    assert_eq!(
      interpret("Cancel[(3 - 5 x)/(4 - 6 x)]").unwrap(),
      "(-3 + 5*x)/(2*(-2 + 3*x))"
    );
    assert_eq!(
      interpret("Cancel[(5 x)/(2 - 2 x)]").unwrap(),
      "(-5*x)/(2*(-1 + x))"
    );
    assert_eq!(
      interpret("Cancel[(5 x)/(1 - 5 x)]").unwrap(),
      "(-5*x)/(-1 + 5*x)"
    );
    // Content leaves a power as content^exp; even powers keep the sign.
    assert_eq!(
      interpret("Cancel[x/(2 - 2 x)^2]").unwrap(),
      "x/(4*(-1 + x)^2)"
    );
    assert_eq!(
      interpret("Cancel[x/(2 - 2 x)^3]").unwrap(),
      "-1/8*x/(-1 + x)^3"
    );
  }

  // Shared integer content cancels; the numerator keeps its sign as long
  // as the denominator's leading coefficient is already positive
  // (wolframscript-verified).
  #[test]
  fn integer_content_cancels_without_sign_flip() {
    assert_eq!(
      interpret("Cancel[(2 - 4 x)/(2 + 2 x)]").unwrap(),
      "(1 - 2*x)/(1 + x)"
    );
    assert_eq!(
      interpret("Cancel[(2 - 4 x)/(-2 + 2 x)]").unwrap(),
      "(1 - 2*x)/(-1 + x)"
    );
    assert_eq!(interpret("Cancel[(2 - 4 x)/2]").unwrap(), "1 - 2*x");
  }

  // wolframscript's Cancel canonicalizes the quotient so the denominator's
  // leading (highest-degree) coefficient is positive, the numerator
  // absorbing the sign; bare reciprocals are exempt.
  #[test]
  fn quotient_denominator_sign_canonicalization() {
    assert_eq!(
      interpret("Cancel[(-4 - 3 x^2)/(4 + x - 4 x^2)]").unwrap(),
      "(4 + 3*x^2)/(-4 - x + 4*x^2)"
    );
    assert_eq!(
      interpret("Cancel[(2 - 4 x)/(2 - 2 x)]").unwrap(),
      "(-1 + 2*x)/(-1 + x)"
    );
    assert_eq!(
      interpret("Cancel[(1 + x)/(1 - x)]").unwrap(),
      "(-1 - x)/(-1 + x)"
    );
    assert_eq!(interpret("Cancel[x/(1 - x)]").unwrap(), "-(x/(-1 + x))");
    assert_eq!(interpret("Cancel[2/(2 - 2 x)]").unwrap(), "(1 - x)^(-1)");
    assert_eq!(interpret("Cancel[1/(1 - x)]").unwrap(), "(1 - x)^(-1)");
  }

  // Regression (diff-fuzz seed 1783624199336595105): a reciprocal whose
  // numerator cancels to 1 over a denominator carrying integer content
  // keeps the content as a rational coefficient — 1/(2*(-1+2*x)), never
  // (2*(-1+2*x))^(-1) — and a bare -1 numerator folds into a sum
  // denominator: -1/(1+x) → (-1-x)^(-1). All wolframscript-verified.
  #[test]
  fn unit_numerator_reciprocal_forms() {
    // Integer content stays a rational coefficient, not inside the power.
    assert_eq!(
      interpret("Cancel[-1/(2 - 4 x)]").unwrap(),
      "1/(2*(-1 + 2*x))"
    );
    assert_eq!(
      interpret("Cancel[-1/(3 - 6 x)]").unwrap(),
      "1/(3*(-1 + 2*x))"
    );
    // A bare -1 numerator folds into a sum denominator.
    assert_eq!(interpret("Cancel[-1/(1 + x)]").unwrap(), "(-1 - x)^(-1)");
    assert_eq!(interpret("Cancel[-1/(2 + x)]").unwrap(), "(-2 - x)^(-1)");
    assert_eq!(interpret("Cancel[-1/(x + y)]").unwrap(), "(-x - y)^(-1)");
    assert_eq!(interpret("Cancel[-1/(-1 + x)]").unwrap(), "(1 - x)^(-1)");
    assert_eq!(interpret("Together[-1/(1 + x)]").unwrap(), "(-1 - x)^(-1)");
    // Boundaries: a product denominator keeps its rational coefficient, a
    // non-unit numerator is untouched, and Simplify does NOT fold.
    assert_eq!(interpret("Cancel[-1/(2 + 2 x)]").unwrap(), "-1/2*1/(1 + x)");
    assert_eq!(interpret("Cancel[-2/(1 + x)]").unwrap(), "-2/(1 + x)");
    assert_eq!(interpret("Simplify[-1/(1 + x)]").unwrap(), "-(1 + x)^(-1)");
  }

  // A unit numerator has nothing to cancel: the fraction returns unchanged,
  // keeping factored denominators factored and expanded ones expanded
  // (differential fuzzer, seed 7037214829039037119; all
  // wolframscript-verified).
  #[test]
  fn unit_numerator_returns_input_unchanged() {
    assert_eq!(interpret("Cancel[1/(2 + 2 x)]").unwrap(), "(2 + 2*x)^(-1)");
    assert_eq!(interpret("Cancel[1/(2 - 2 x)]").unwrap(), "(2 - 2*x)^(-1)");
    assert_eq!(interpret("Cancel[1/(x^2 - x)]").unwrap(), "(-x + x^2)^(-1)");
    assert_eq!(
      interpret("Cancel[1/((x - 1) (x + 1))]").unwrap(),
      "1/((-1 + x)*(1 + x))"
    );
    assert_eq!(interpret("Cancel[1/(x (x + 1))]").unwrap(), "1/(x*(1 + x))");
    // A nested fraction bypasses the unit-numerator shortcut (and stays
    // in wolframscript's uncombined display).
    assert_eq!(
      interpret("Cancel[1/(x + 1/x)]").unwrap(),
      "(x^(-1) + x)^(-1)"
    );
  }

  // With a non-unit numerator the result denominator presents with its
  // content hoisted, and an untouched factored input keeps its shape
  // (wolframscript-verified).
  #[test]
  fn denominator_content_hoisted() {
    assert_eq!(
      interpret("Cancel[(x + 1)/(4 x + 5 x^2)]").unwrap(),
      "(1 + x)/(x*(4 + 5*x))"
    );
    assert_eq!(
      interpret("Cancel[2/(4 x + 5 x^2)]").unwrap(),
      "2/(x*(4 + 5*x))"
    );
    assert_eq!(
      interpret("Cancel[(x + 2)/(x^2 - x)]").unwrap(),
      "(2 + x)/((-1 + x)*x)"
    );
    assert_eq!(
      interpret("Cancel[(x + 1)/(x^2 + x^4)]").unwrap(),
      "(1 + x)/(x^2*(1 + x^2))"
    );
    assert_eq!(
      interpret("Cancel[(x + 1)/((x - 1) (x + 2))]").unwrap(),
      "(1 + x)/((-1 + x)*(2 + x))"
    );
    assert_eq!(
      interpret("Cancel[x/(4 x^2 + 4 x^3)]").unwrap(),
      "1/(4*x*(1 + x))"
    );
    // A single-Plus (or power-of-one) denominator keeps cancel's own sign
    // normalization instead of preserving the input shape.
    assert_eq!(
      interpret("Cancel[2/(1 - 2 x)^2]").unwrap(),
      "2/(-1 + 2*x)^2"
    );
  }
}

mod expand_modulus {
  use super::*;

  #[test]
  fn modulus_3() {
    assert_eq!(
      interpret("Expand[(1 + a)^12, Modulus -> 3]").unwrap(),
      "1 + a^3 + a^9 + a^12"
    );
  }

  #[test]
  fn modulus_4() {
    assert_eq!(
      interpret("Expand[(1 + a)^12, Modulus -> 4]").unwrap(),
      "1 + 2*a^2 + 3*a^4 + 3*a^8 + 2*a^10 + a^12"
    );
  }

  #[test]
  fn modulus_simple() {
    assert_eq!(
      interpret("Expand[(1 + a)^3, Modulus -> 3]").unwrap(),
      "1 + a^3"
    );
  }

  #[test]
  fn trig_sin_sum() {
    assert_eq!(
      interpret("Expand[Sin[x + y], Trig -> True]").unwrap(),
      "Cos[y]*Sin[x] + Cos[x]*Sin[y]"
    );
  }

  #[test]
  fn trig_tanh_sum() {
    assert_eq!(
      interpret("Expand[Tanh[x + y], Trig -> True]").unwrap(),
      "(Cosh[y]*Sinh[x])/(Cosh[x]*Cosh[y] + Sinh[x]*Sinh[y]) + (Cosh[x]*Sinh[y])/(Cosh[x]*Cosh[y] + Sinh[x]*Sinh[y])"
    );
  }
}

mod expand_with_pattern {
  use super::*;

  // Expand[e, pat] leaves every part free of pat unexpanded, for any
  // pattern, not just a symbol (#3779).
  #[test]
  fn leaves_pattern_free_parts_unexpanded() {
    for (code, expected) in [
      (
        "Expand[(1 + x)^2 + (1 + y)^2, x]",
        "1 + 2*x + x^2 + (1 + y)^2",
      ),
      (
        "Expand[Sin[(1 + x)^2] (1 + y)^2, x]",
        "(1 + y)^2*Sin[(1 + x)^2]",
      ),
      (
        "Expand[(x + a)^2 + (y + a)^2 + (x + y) (x + a), y]",
        "a^2 + x*(a + x) + (a + x)^2 + 2*a*y + (a + x)*y + y^2",
      ),
      (
        "Expand[(a + b) (c + d x)^2, x]",
        "(a + b)*c^2 + 2*(a + b)*c*d*x + (a + b)*d^2*x^2",
      ),
      ("Expand[(1 + x)^2 (1 + y)^2, x^_]", "(1 + x)^2*(1 + y)^2"),
      (
        "Expand[(1 + x)^2 + (1 + y)^2, x | a]",
        "1 + 2*x + x^2 + (1 + y)^2",
      ),
      (
        "Expand[{(1 + x)^2, (1 + y)^2}, x]",
        "{1 + 2*x + x^2, (1 + y)^2}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod expand_all {
  use super::*;

  // A denominator that is a product or has several reciprocal factors is
  // multiplied out too (#3779).
  #[test]
  fn expands_compound_denominators() {
    for (code, expected) in [
      ("ExpandAll[1/(x*(1 + x))]", "(x + x^2)^(-1)"),
      ("ExpandAll[Sin[(x + x^2)^-1]]", "Sin[(x + x^2)^(-1)]"),
      ("ExpandAll[a/(x + 2 x^2 + x^3)]", "a/(x + 2*x^2 + x^3)"),
      ("ExpandAll[Sqrt[x]/(x*(1 + x))]", "(Sqrt[x] + x^(3/2))^(-1)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // With a pattern only the parts containing it are expanded.
  #[test]
  fn with_pattern_leaves_free_parts() {
    for (code, expected) in [
      (
        "ExpandAll[(1 + x)^2/(y*(1 + y)), x]",
        "1/(y*(1 + y)) + (2*x)/(y*(1 + y)) + x^2/(y*(1 + y))",
      ),
      (
        "ExpandAll[1/((1 + y)(1 - x)), x]",
        "(1 + y - x*(1 + y))^(-1)",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn expand_all_basic() {
    assert_eq!(
      interpret("ExpandAll[x*(x + 1)^2]").unwrap(),
      "x + 2*x^2 + x^3"
    );
  }

  #[test]
  fn expand_all_expands_denominator() {
    // ExpandAll expands both the numerator and the denominator. Regression
    // for mathics algebra.py:1229.
    assert_eq!(
      interpret("ExpandAll[(a + b) ^ 2 / (c + d)^2]").unwrap(),
      "a^2/(c^2 + 2*c*d + d^2) + (2*a*b)/(c^2 + 2*c*d + d^2) \
       + b^2/(c^2 + 2*c*d + d^2)"
    );
  }

  #[test]
  fn expand_all_with_modulus_reduces_denominator() {
    // ExpandAll now accepts a Modulus option (like Expand) and applies the
    // reduction to coefficients in both numerator and denominator
    // subexpressions. Here `3*x^2*y` and `3*x*y^2` drop out of `(x+y)^3`
    // mod 3, leaving just `x^3 + y^3`. wolframscript keeps the resulting
    // fraction together (rather than distributing each numerator term over
    // the denominator) when a Modulus is supplied.
    assert_eq!(
      interpret("ExpandAll[(1 + a) ^ 6 / (x + y)^3, Modulus -> 3]").unwrap(),
      "(1 + 2*a^3 + a^6)/(x^3 + y^3)"
    );
  }
}

mod collect_tests {
  use super::*;

  // A power target collects every power of its base whose exponent is an
  // integer multiple of the target's, negative ones included
  // (OpticalFilterWithSinusoidallyVaryingPermittivityUsingMathieu).
  #[test]
  fn collect_by_power_targets() {
    assert_eq!(
      interpret("Collect[a E^z + b E^z + c E^(-z) + d E^(-z), E^z]").unwrap(),
      "(c + d)/E^z + (a + b)*E^z"
    );
    assert_eq!(
      interpret(
        "Collect[TrigToExp[a Cos[k x] + b Sin[k x]], \
         {E^(I k x), E^(-I k x)}]"
      )
      .unwrap(),
      "(a/2 + I/2*b)/E^(I*k*x) + (a/2 - I/2*b)*E^(I*k*x)"
    );
    assert_eq!(
      interpret("Collect[a/u + b/u + c, 1/u]").unwrap(),
      "c + (a + b)/u"
    );
    assert_eq!(
      interpret("Collect[a x^2 + b x^4 + c x^4 + d x^3, x^2]").unwrap(),
      "a*x^2 + d*x^3 + (b + c)*x^4"
    );
    assert_eq!(
      interpret("Collect[a f[x]^2 + b f[x]^2 + c, f[x]^2]").unwrap(),
      "c + (a + b)*f[x]^2"
    );
  }

  // A list is collected element by element
  // (CurvatureExtremaForConstrainedBezierCurves).
  #[test]
  fn collect_threads_over_a_list() {
    assert_eq!(
      interpret("Collect[{1 + 2 t, 3 t^2}, t]").unwrap(),
      "{1 + 2*t, 3*t^2}"
    );
    assert_eq!(
      interpret("Collect[{0.7 + 2.3 t, 1.5 t^2}, t]").unwrap(),
      "{0.7 + 2.3*t, 1.5*t^2}"
    );
    assert_eq!(
      interpret("Collect[{a x + b x, x^2 + c x^2}, x, Simplify]").unwrap(),
      "{(a + b)*x, (1 + c)*x^2}"
    );
  }

  #[test]
  fn collect_basic() {
    assert_eq!(interpret("Collect[x*y + x*z, x]").unwrap(), "x*(y + z)");
  }

  // Collecting with respect to a bare number is a no-op: the expression is
  // returned unchanged, rather than staying unevaluated.
  #[test]
  fn collect_by_number_returns_expression() {
    assert_eq!(interpret("Collect[x^2, 5]").unwrap(), "x^2");
    assert_eq!(interpret("Collect[a x + b x, 5]").unwrap(), "a*x + b*x");
    assert_eq!(interpret("Collect[x^2, 2.5]").unwrap(), "x^2");
    assert_eq!(interpret("Collect[x^2 + x, 0]").unwrap(), "x + x^2");
  }

  #[test]
  fn collect_constant_after_collect_variable() {
    // A bare-symbol constant term that sorts after the collect variable must
    // be placed last, matching wolframscript's canonical order, e.g.
    // `Collect[x^3 + y + x, x]` → `x + x^3 + y` (not `y + x + x^3`).
    assert_eq!(interpret("Collect[x^3 + y + x, x]").unwrap(), "x + x^3 + y");
    assert_eq!(
      interpret("Collect[x^2 + 2 x^2 + y, x]").unwrap(),
      "3*x^2 + y"
    );
    assert_eq!(
      interpret("Collect[x^3 + y + x^2, x]").unwrap(),
      "x^2 + x^3 + y"
    );
    // A constant that sorts before the collect variable still leads.
    assert_eq!(interpret("Collect[z + x + x^2, x]").unwrap(), "x + x^2 + z");
    assert_eq!(interpret("Collect[x^2 + a, x]").unwrap(), "a + x^2");
  }

  #[test]
  fn collect_compound_target_function() {
    // Collect accepts a compound target like q[x] as the variable.
    assert_eq!(
      interpret("Collect[q[x] + q[x] q[y], q[x]]").unwrap(),
      "q[x]*(1 + q[y])"
    );
  }

  #[test]
  fn collect_compound_target_with_constant() {
    // When the compound target only appears linearly with no other copies,
    // Collect returns the sum unchanged (with canonical term ordering).
    assert_eq!(
      interpret("Collect[q[0, x] q[0, y] + 1, q[0, x]]").unwrap(),
      "1 + q[0, x]*q[0, y]"
    );
  }

  #[test]
  fn collect_symbolic_coefficients() {
    // Coefficients with variables before the collect variable go first
    assert_eq!(
      interpret("Collect[a*x^2 + b*x + c*x^2 + d*x, x]").unwrap(),
      "(b + d)*x + (a + c)*x^2"
    );
  }

  #[test]
  fn collect_mixed_coefficients() {
    // Coefficient (2+y) has y > x alphabetically, so x goes first
    assert_eq!(
      interpret("Collect[x*y + 2*x + 3*y + 6, x]").unwrap(),
      "6 + 3*y + x*(2 + y)"
    );
  }

  #[test]
  fn collect_with_constant_term() {
    assert_eq!(
      interpret("Collect[a*x^2 + b*x^2 + c*x + d*x + e, x]").unwrap(),
      "e + (c + d)*x + (a + b)*x^2"
    );
  }

  #[test]
  fn collect_product_coefficient_canonical_ordering() {
    // When the coefficient is a product (not a sum), factors should be
    // flattened and sorted in canonical order (alphabetical).
    assert_eq!(
      interpret("Collect[a x^2 + b x^2 y + c x y, x]").unwrap(),
      "c*x*y + x^2*(a + b*y)"
    );
  }

  // The collected terms are ordered with Wolfram's canonical Plus order, which
  // compares the constant term against the whole var-term expression rather
  // than by a "does the constant sort after the variable" shortcut. When the
  // x-term carries a non-trivial (Plus) coefficient the constant leads, but
  // against bare powers it trails. Verified against wolframscript.
  #[test]
  fn collect_constant_placement_canonical() {
    // Constant y leads because it sorts before x*(y + z).
    assert_eq!(
      interpret("Collect[x y + x z + y, x]").unwrap(),
      "y + x*(y + z)"
    );
    // Constant y trails because it sorts after the bare powers x and x^3.
    assert_eq!(interpret("Collect[x + x^3 + y, x]").unwrap(), "x + x^3 + y");
    // Constant z trails a single product term x*y.
    assert_eq!(interpret("Collect[x y + z, x]").unwrap(), "x*y + z");
    // Numeric constant leads a symbolic-coefficient term.
    assert_eq!(interpret("Collect[a x + b, x]").unwrap(), "b + a*x");
    // Constant w leads a grouped-coefficient term.
    assert_eq!(
      interpret("Collect[x a + x b + w, x]").unwrap(),
      "w + (a + b)*x"
    );
  }

  #[test]
  fn collect_with_head() {
    assert_eq!(
      interpret("Collect[a x + b x + c, x, h]").unwrap(),
      "x*h[a + b] + h[c]"
    );
  }

  #[test]
  fn collect_two_variables_shared_factor_ascending_powers() {
    // Regression: when collecting by {x, y} and every grouped term shares
    // the y factor, terms should be ordered by ascending power of x and
    // each term's Plus coefficient should appear *before* the monomial
    // factors (Plus * x^k * y), matching wolframscript exactly.
    assert_eq!(
      interpret(
        "Collect[a^2 y + 2 a b y + b^2 y + 2 a x y + 2 b x y + x^2 y + c^2 x^2 y + 2 c d x^2 y + d^2 x^2 y, {x, y}]"
      )
      .unwrap(),
      "(a^2 + 2*a*b + b^2)*y + (2*a + 2*b)*x*y + (1 + c^2 + 2*c*d + d^2)*x^2*y"
    );
  }
}

// Together over an integer denominator gives the canonical product, which
// sorts and compares like the same quotient typed in.
mod together_integer_denominator_form {
  use super::*;

  #[test]
  fn rational_coefficient_times_sum() {
    assert_eq!(
      interpret("ToString[FullForm[Together[1/2 - w^2/2]]]").unwrap(),
      "Times[Rational[1, 2], Plus[1, Times[-1, Power[w, 2]]]]"
    );
    assert_eq!(
      interpret("Ordering[{Together[1/2 - w^2/2], (3*w^2)/2}]").unwrap(),
      "{2, 1}"
    );
  }
}

mod together {
  use super::*;

  // A fraction whose integer content cancels completely is the bare sum,
  // not a one-argument product `Times[1 + x]`.
  #[test]
  fn fully_canceled_content_is_bare_sum() {
    assert_eq!(interpret("Together[(2 + 2 x)/2]").unwrap(), "1 + x");
    assert_eq!(interpret("Together[(3 + 3 x)/3]").unwrap(), "1 + x");
    assert_eq!(interpret("Together[(2 y + 2 x)/2]").unwrap(), "x + y");
    assert_eq!(interpret("Head[Together[(2 + 2 x)/2]]").unwrap(), "Plus");
  }

  // Sums that canceled down to polynomials flatten into the result and
  // their terms combine.
  #[test]
  fn canceled_sums_combine() {
    assert_eq!(
      interpret("Together[(-2 - 2 x)/2 + (2 + 2 x)/2]").unwrap(),
      "0"
    );
    assert_eq!(interpret("Together[(4 + 2 x)/2 - (2 + x)]").unwrap(), "0");
    assert_eq!(interpret("Together[(2 + 2 x)/2 + y]").unwrap(), "1 + x + y");
    assert_eq!(
      interpret("Together[(6 + 3 x)/3 + 2 y]").unwrap(),
      "2 + x + 2*y"
    );
  }

  // A bare integer numerator cancels against the denominator's content.
  #[test]
  fn integer_numerator_cancels_content() {
    assert_eq!(
      interpret("Together[(1/2)/(-1/2 + x^2)] === 1/(-1 + 2 x^2)").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Together[(-3/2)/(-1/2 + x^2)] === -3/(-1 + 2 x^2)").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Inverse[{{1/2, x}, {x, 1}}][[2, 2]] === -1/(-1 + 2 x^2)")
        .unwrap(),
      "True"
    );
  }

  // The combined fraction is an evaluated expression.
  #[test]
  fn result_is_evaluated() {
    assert_eq!(
      interpret(
        "Together[(-1 - Sqrt[5])/(-(1 + Sqrt[5])^2)] === 1/(1 + Sqrt[5])"
      )
      .unwrap(),
      "True"
    );
  }

  // Combining a sum reads `c^(-1 + n)` as `c^n/c`; a lone power keeps it
  #[test]
  fn integer_exponent_offsets_join_the_denominator() {
    assert_eq!(
      interpret(
        "{Together[5 c^(-1 + n) + d (c^(-1 + n) - 1)/(c - 1)], Together[1 + 2 3^(-2 + n)], Together[x^(-1 + a)], D[Beta[x, a, b], x]}"
      )
      .unwrap(),
      "{(-5*c^n + 5*c^(1 + n) - c*d + c^n*d)/((-1 + c)*c), (9 + 2*3^n)/9, x^(-1 + a), (1 - x)^(-1 + b)*x^(-1 + a)}"
    );
    // Solve clears denominators with the offset kept whole
    assert_eq!(
      interpret("Solve[2^x/12 == 5, x]").unwrap(),
      "{{x -> ConditionalExpression[2 + ((2*I)*Pi*C[1])/Log[2] + Log[15]/Log[2], Element[C[1], Integers]]}}"
    );
  }

  // Combining terms rationalizes a numeric radical denominator.
  #[test]
  fn rationalizes_numeric_radical_denominators() {
    assert_eq!(
      interpret("Together[a + b/Sqrt[3]]").unwrap(),
      "(3*a + Sqrt[3]*b)/3"
    );
    assert_eq!(
      interpret("Together[a + b/3^(1/3)]").unwrap(),
      "(3*a + 3^(2/3)*b)/3"
    );
    assert_eq!(
      interpret("Together[a/Sqrt[2] + b/Sqrt[3]]").unwrap(),
      "(3*Sqrt[2]*a + 2*Sqrt[3]*b)/6"
    );
    assert_eq!(
      interpret("Together[1/Sqrt[2] + 1/x]").unwrap(),
      "(2 + Sqrt[2]*x)/(2*x)"
    );
    // A lone term and symbolic radicals are left alone.
    assert_eq!(interpret("Together[b/Sqrt[2]]").unwrap(), "b/Sqrt[2]");
    assert_eq!(
      interpret("Together[a + b/Sqrt[x]]").unwrap(),
      "(b + a*Sqrt[x])/Sqrt[x]"
    );
  }

  // A denominator carrying both 2 and 2^(1/2) is 2^(3/2), not 2.
  #[test]
  fn together_keeps_radical_denominator_factor() {
    assert_eq!(
      interpret("Together[r Sqrt[5/8 + x/8] + 1] - (r Sqrt[5/8 + x/8] + 1) /. {r -> 2, x -> 3}")
        .unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Together[x/3 + y/(2 Sqrt[2])]").unwrap(),
      "(4*x + 3*Sqrt[2]*y)/12"
    );
  }

  // Integer denominators that each fit a machine integer but whose LCM
  // does not still combine by their LCM, keeping the shared factors once.
  #[test]
  fn integer_lcm_beyond_machine_integers() {
    assert_eq!(
      interpret("Together[1/(2^60 3^30) + x/(2^60 5^20) + y/2^120]").unwrap(),
      "(109951162777600000000000000000000 + 237376313799769806328950291431424*x + 19635308465447330474853515625*y)/26099801718145147149084040184515458731763302400000000000000000000"
    );
    // A term whose missing factor was dropped changed the value.
    assert_eq!(
      interpret(
        "e = 1/(38496193^2 50349853^2) + b x/(89 571^2 50349853) + x^2/(89 571^2 50349853)^2; Expand[Together[e] - e]"
      )
      .unwrap(),
      "0"
    );
  }

  // Solving with rationalized machine coefficients goes through such
  // denominators: the nearest point of a line to (a, b) stays linear in b.
  #[test]
  fn nsolve_line_circle_with_machine_coefficients() {
    assert_eq!(
      interpret(
        "c = 1/Sqrt[0.65^2 + 1]; sol = NSolve[{(x - a)^2 + (y - b)^2 == d^2, -0.65 c x + c y + 1.1 c == 0}, {x, y}]; Round[{x, y} /. sol /. {a -> 3.5, b -> 0.81, d -> -0.65 c 3.5 + c 0.81 + 1.1 c}, 10^-4]"
      )
      .unwrap(),
      "{{8333/2500, 5333/5000}, {8333/2500, 5333/5000}}"
    );
  }

  // The roots of a multi-variable polynomial system come out of an
  // eigenvalue routine that lists the root farther from zero first: two
  // negative intersections list the more negative one first, while positive
  // ones stay descending. (Ground truth: the stored snapshots of a
  // Demonstration that takes `[[1]]` of a line-circle NSolve and draws the
  // lower-left intersection.)
  #[test]
  fn nsolve_system_lists_the_larger_magnitude_root_first() {
    assert_eq!(
      interpret("NSolve[y == -0.5 x && (x + 2.)^2 + y^2 == 1., {x, y}]")
        .unwrap(),
      "{{x -> -2., y -> 1.}, {x -> -1.2, y -> 0.6}}"
    );
    assert_eq!(
      interpret(
        "Round[10^4 {x, y} /. NSolve[y == 2.5 x && (x - 0.9)^2 + (y + 0.7)^2 == 2., {x, y}]]"
      )
      .unwrap(),
      "{{-4494, -11234}, {2149, 5372}}"
    );
    assert_eq!(
      interpret(
        "Round[10^4 {x, y} /. NSolve[y == 2.5 x && (x - 0.9)^2 + (y - 0.7)^2 == 1.2, {x, y}]]"
      )
      .unwrap(),
      "{{7117, 17791}, {194, 485}}"
    );
  }

  #[test]
  fn together_basic() {
    assert_eq!(interpret("Together[1/x + 1/y]").unwrap(), "(x + y)/(x*y)");
  }

  // `Modulus -> p`: a single fraction keeps its shape and only reduces its
  // coefficients and cancels a common GF(p) factor; a sum is combined over
  // GF(p), its terms' constants inverted, over a gcd-free product of the
  // terms' denominators. All wolframscript-verified.
  #[test]
  fn together_modulus() {
    assert_eq!(
      interpret("Together[(2 + 7*x)/(2*x), Modulus -> 7]").unwrap(),
      "x^(-1)"
    );
    assert_eq!(
      interpret("Together[1/(2*x), Modulus -> 7]").unwrap(),
      "1/(2*x)"
    );
    assert_eq!(
      interpret("Together[(x^2 + 1)/(x + 1), Modulus -> 2]").unwrap(),
      "1 + x"
    );
    assert_eq!(
      interpret("Together[1/x + 1/(x + 1), Modulus -> 2]").unwrap(),
      "1/(x*(1 + x))"
    );
    assert_eq!(
      interpret("Together[(x^2 - 1)/(x + 1) + 3/(2*x), Modulus -> 5]").unwrap(),
      "(4 + 4*x + x^2)/x"
    );
    assert_eq!(
      interpret("Together[x/2 + 1/3, Modulus -> 5]").unwrap(),
      "2 + 3*x"
    );
    assert_eq!(
      interpret("Together[{1/(2*x), 7*x/(x + 1)}, Modulus -> 7]").unwrap(),
      "{1/(2*x), 0}"
    );
  }

  #[test]
  fn together_modulus_shapes() {
    assert_eq!(
      interpret(
        "{Together[(6x + 2)/(2x^2 + 4), Modulus -> 7], \
          Together[(x^2 - 1)/(2x + 2), Modulus -> 7], \
          Together[1/(x^2 + 3x + 2) + 1/(x + 1), Modulus -> 7], \
          Together[1/(2x^2 + 3x + 2) + 1/x, Modulus -> 7], \
          Together[3/(2x + 1) + 1/x, Modulus -> 7]}"
      )
      .unwrap(),
      "{(2 + 6*x)/(2*(2 + x^2)), 3 + 4*x, (3 + x)/((1 + x)*(2 + x)), \
       (1 + 2*x + x^2)/(x*(6 + x)^2), (6*(3 + x))/(x*(4 + x))}"
    );
  }

  // A *symbolic* negative exponent is a denominator too — `E^(-t)` is
  // `1/E^t` — so it takes part in the common denominator, and exponents
  // that are rational multiples of the same symbol combine by LCM rather
  // than by product (`E^(-t) + E^(-2*t)` needs `E^(2*t)`, not `E^(3*t)`).
  // All wolframscript-verified.
  #[test]
  fn together_symbolic_negative_exponents() {
    assert_eq!(
      interpret("Together[E^(-t) + E^t]").unwrap(),
      "(1 + E^(2*t))/E^t"
    );
    assert_eq!(
      interpret("Together[1/(2*E^t) + E^t/2]").unwrap(),
      "(1 + E^(2*t))/(2*E^t)"
    );
    assert_eq!(
      interpret("Together[E^(-t) + E^(-2*t)]").unwrap(),
      "(1 + E^t)/E^(2*t)"
    );
    assert_eq!(
      interpret("Together[E^(-t/2) + E^(t/2)]").unwrap(),
      "(1 + E^t)/E^(t/2)"
    );
    assert_eq!(interpret("Together[x^(-t) + 1]").unwrap(), "(1 + x^t)/x^t");
    assert_eq!(
      interpret("Together[2^(-t) + 3]").unwrap(),
      "(1 + 3*2^t)/2^t"
    );
    assert_eq!(
      interpret("Together[E^(-2*t)*C[1] + E^(3*t)*C[2]]").unwrap(),
      "(C[1] + E^(5*t)*C[2])/E^(2*t)"
    );
  }

  // A denominator whose symbolic exponent is Times[Rational, symbol] (not
  // a bare symbol) exercises split_exponent_coefficient's Times[Rational,
  // ...] branch — a match-arm guard there once used the unstable
  // `if_let_guard` feature and failed to build on current stable rustc.
  #[test]
  fn together_symbolic_rational_coefficient_exponent() {
    assert_eq!(
      interpret("Together[E^(-3*t/2) + E^(t/2)]").unwrap(),
      "(1 + E^(2*t))/E^((3*t)/2)"
    );
    assert_eq!(
      interpret("Together[x^(-3*t/2) + x^(t/2)]").unwrap(),
      "(1 + x^(2*t))/x^((3*t)/2)"
    );
  }

  // The exponent-coefficient split that powers the above also has to
  // recognize a `Rational[n, d]` head reaching it directly (not just a
  // `-t/2`-shaped literal the parser turns into one internally), since
  // `evaluate_expr_to_expr` can canonicalize an exponent into that exact
  // shape before `split_exponent_coefficient` inspects it.
  #[test]
  fn together_rational_head_exponent_coefficient() {
    assert_eq!(
      interpret("Together[x^(Rational[-1, 2]*t) + x^(Rational[3, 2]*t)]")
        .unwrap(),
      "(1 + x^(2*t))/x^(t/2)"
    );
    assert_eq!(
      interpret("Together[x^(-t/2) + x^(3*t/2)]").unwrap(),
      "(1 + x^(2*t))/x^(t/2)"
    );
  }

  // Together divides out the polynomial GCD even when the denominator is
  // held in factored/content-extracted form, where string-level factor
  // matching can't see the shared factor ((1+x) divides -1+x^2). A
  // quotient with nothing to cancel keeps its factored form. All
  // wolframscript-verified (differential fuzzer, seed
  // 1785246333519574598).
  #[test]
  fn together_cancels_gcd_behind_factored_denominator() {
    assert_eq!(
      interpret("Together[((1 + x)*(1 + 3*x))/(2*x - 2*x^3)]").unwrap(),
      "(-1 - 3*x)/(2*(-1 + x)*x)"
    );
    assert_eq!(
      interpret("Together[(1 + 4*x + 3*x^2)/(2*x - 2*x^3)]").unwrap(),
      "(-1 - 3*x)/(2*(-1 + x)*x)"
    );
    // No shared polynomial factor: the factored quotient stays put.
    assert_eq!(
      interpret("Together[(5*x*(1 + x))/((1 - x)*(2 + x))]").unwrap(),
      "(-5*x*(1 + x))/((-1 + x)*(2 + x))"
    );
  }

  // A negative numeric factor produced by denominator factoring flips
  // out of the quotient: sum numerators negate termwise with the content
  // staying in the denominator; monomial/unit numerators get a rational
  // prefactor with the content leaving it. Found by the differential
  // fuzzer; all outputs verified against wolframscript 15.0.
  #[test]
  fn together_negative_denominator_content() {
    assert_eq!(
      interpret("Together[(3 - 5*x)/(2 - 2*x)]").unwrap(),
      "(-3 + 5*x)/(2*(-1 + x))"
    );
    assert_eq!(
      interpret("Together[(3 - 5*x)/(4 - 2*x)]").unwrap(),
      "(-3 + 5*x)/(2*(-2 + x))"
    );
    assert_eq!(
      interpret("Together[(-5*x + 3*x^2 - x^3)/(-4 - 2*x - 2*x^2)]").unwrap(),
      "(5*x - 3*x^2 + x^3)/(2*(2 + x + x^2))"
    );
    assert_eq!(
      interpret("Together[1/(2 - 2*x)]").unwrap(),
      "-1/2*1/(-1 + x)"
    );
    assert_eq!(
      interpret("Together[x/(6 - 3*x)]").unwrap(),
      "-1/3*x/(-2 + x)"
    );
  }

  // Arguments that evaluate to plain numbers stay those numbers.
  // Together[1/3 + I/3] previously spun the complex scalar through an
  // infinite Together/Cancel/Factor recursion (stack overflow); Simplify
  // of any product with a complex-rational coefficient crashed the same
  // way. All expected outputs verified against wolframscript 15.0.
  #[test]
  fn together_numeric_scalars() {
    assert_eq!(interpret("Together[1/3 + I/3]").unwrap(), "1/3 + I/3");
    assert_eq!(
      interpret("Together[2*(1/3 + I/3)]").unwrap(),
      "2/3 + (2*I)/3"
    );
    assert_eq!(interpret("Together[6/4]").unwrap(), "3/2");
    // Constant expressions that are not number atoms still combine
    assert_eq!(interpret("Together[1 - E^(-2)]").unwrap(), "(-1 + E^2)/E^2");
  }

  // Regression: these overflowed the stack via the numeric-fraction
  // Cancel/Factor cycle before the pure-number guards existed.
  #[test]
  fn simplify_complex_rational_coefficient_terminates() {
    assert!(interpret("Simplify[Sqrt[2]*(1/3 + I/3)]").is_ok());
    assert!(interpret("FullSimplify[Sqrt[2]*(1/3 + I/3)]").is_ok());
    assert!(interpret("Simplify[(Sqrt[11]*(-4/11 + (4*I)/11))/4]").is_ok());
  }

  // A negative NUMERIC denominator factor flips too, and denominator
  // content hoists out through sums and powers. Differential fuzzer,
  // seed 1783631489573774000; all wolframscript-verified.
  #[test]
  fn denominator_numeric_content_flip_and_hoist() {
    // fuzzer divergence #2
    assert_eq!(
      interpret(
        "Together[Divide[Plus[-2, Times[-5, x], Times[-5, Power[x, 2]], \
         Times[-5, Power[x, 3]]], Plus[-5, Times[-5, x]]]]"
      )
      .unwrap(),
      "(2 + 5*x + 5*x^2 + 5*x^3)/(5*(1 + x))"
    );
    assert_eq!(
      interpret("Together[(2 + x)/(-5 - 5 x)]").unwrap(),
      "(-2 - x)/(5*(1 + x))"
    );
    // a sign-free monomial numerator folds the sign into the coefficient
    assert_eq!(
      interpret("Together[x/(-5 - 5 x)]").unwrap(),
      "-1/5*x/(1 + x)"
    );
    assert_eq!(
      interpret("Together[1/(2 - 2 x)]").unwrap(),
      "-1/2*1/(-1 + x)"
    );
    assert_eq!(
      interpret("Together[(2 x)/(-5 - 5 x)]").unwrap(),
      "(-2*x)/(5*(1 + x))"
    );
    assert_eq!(
      interpret("Together[3/(-5 - 5 x)]").unwrap(),
      "-3/(5*(1 + x))"
    );
    // positive-content hoist without a flip, incl. powers + multivariate
    assert_eq!(interpret("Together[x/(5 + 5 x)]").unwrap(), "x/(5*(1 + x))");
    assert_eq!(interpret("Cancel[x/(5 + 5 x)]").unwrap(), "x/(5*(1 + x))");
    assert_eq!(
      interpret("Together[1/(2 - 2 x)^2]").unwrap(),
      "1/(4*(-1 + x)^2)"
    );
    assert_eq!(
      interpret("Cancel[(2 + x*y)/(4 + 4 x*y)]").unwrap(),
      "(2 + x*y)/(4*(1 + x*y))"
    );
    assert_eq!(interpret("Cancel[x/(-5 - 5 x)]").unwrap(), "-1/5*x/(1 + x)");
    assert_eq!(
      interpret("Cancel[(2 + x)/(-5 - 5 x)]").unwrap(),
      "(-2 - x)/(5*(1 + x))"
    );
    // shared numeric content between numerator and denominator cancels
    assert_eq!(interpret("Together[(4 + 2 x)/6]").unwrap(), "(2 + x)/3");
    assert_eq!(
      interpret("Together[(4 + 2 x)/(6 x)]").unwrap(),
      "(2 + x)/(3*x)"
    );
  }

  // Together pulls the signed numeric content (FactorTerms sign rule)
  // out of a quotient's sum numerator. wolframscript-verified.
  #[test]
  fn numerator_signed_content_extraction() {
    assert_eq!(
      interpret("Together[(3 - 3 x)/(5 x)]").unwrap(),
      "(-3*(-1 + x))/(5*x)"
    );
    assert_eq!(
      interpret("Together[(6 - 4 x)/(5 x^2)]").unwrap(),
      "(-2*(-3 + 2*x))/(5*x^2)"
    );
    assert_eq!(
      interpret("Together[(2 - 2 x + 2 x^2)/(1 - 2 x)]").unwrap(),
      "(-2*(1 - x + x^2))/(-1 + 2*x)"
    );
    // |content| == 1 stays untouched
    assert_eq!(
      interpret("Together[(1 + x - x^2)/(5 x)]").unwrap(),
      "(1 + x - x^2)/(5*x)"
    );
  }

  // wolframscript canonicalizes every variable-bearing sum factor of the
  // denominator to a positive sign (univariate: leading coefficient;
  // multivariate: first non-numeric canonical term), the numerator
  // absorbing the accumulated sign. Bare reciprocals stay untouched.
  #[test]
  fn denominator_sign_canonicalization() {
    assert_eq!(
      interpret("Together[(-5 + 3 x + 5 x^2)/(-1 - x)]").unwrap(),
      "(5 - 3*x - 5*x^2)/(1 + x)"
    );
    assert_eq!(
      interpret("Together[1/(2 - x) + 1/(1 + x)]").unwrap(),
      "-3/((-2 + x)*(1 + x))"
    );
    assert_eq!(
      interpret("Together[x/((1 - x)*(2 + x))]").unwrap(),
      "-(x/((-1 + x)*(2 + x)))"
    );
    assert_eq!(
      interpret("Together[1/((1 - x)*(2 - x))]").unwrap(),
      "1/((-2 + x)*(-1 + x))"
    );
    assert_eq!(
      interpret("Together[1/(1 - x) + 1/(1 - x)^2]").unwrap(),
      "(2 - x)/(-1 + x)^2"
    );
    assert_eq!(interpret("Together[1/(1 - x)]").unwrap(), "(1 - x)^(-1)");
    assert_eq!(interpret("Together[2/(1 - x)]").unwrap(), "-2/(-1 + x)");
  }

  // Multivariate denominators flip on the sign of the first non-numeric
  // canonical term, not the highest-degree term (wolframscript-verified:
  // b - a*c and a*c - d both stay, d - a*c flips).
  #[test]
  fn multivariate_denominator_sign_uses_first_symbolic_term() {
    assert_eq!(interpret("Together[x/(b - a*c)]").unwrap(), "x/(b - a*c)");
    assert_eq!(interpret("Together[x/(a*c - d)]").unwrap(), "x/(a*c - d)");
    assert_eq!(
      interpret("Together[x/(d - a*c)]").unwrap(),
      "-(x/(a*c - d))"
    );
    assert_eq!(
      interpret("Together[(1 + a)/(y - x)]").unwrap(),
      "(-1 - a)/(x - y)"
    );
    assert_eq!(
      interpret("Together[(1 + a)/(3 - c*y)]").unwrap(),
      "(-1 - a)/(-3 + c*y)"
    );
    assert_eq!(interpret("Together[x/(a - c*y)]").unwrap(), "x/(a - c*y)");
    // Complex-coefficient sums never flip.
    assert_eq!(
      interpret("Simplify[1/(1 - I x) + 1/(1 + I x)]").unwrap(),
      "2/(1 + x^2)"
    );
    // Slot-bearing quotients keep the form Solve constructed.
    assert_eq!(
      interpret("Solve[(a*x + b)/(c*x + d) == y, x]").unwrap(),
      "{{x -> (-b + d*y)/(a - c*y)}}"
    );
  }

  // Together cancels a common polynomial factor between numerator and a bare
  // (unfactored) polynomial denominator, like wolframscript: (x^2+x)/(x^2-1)
  // shares (x+1), reducing to x/(x-1).
  #[test]
  fn together_cancels_polynomial_gcd() {
    assert_eq!(
      interpret("Together[(x^2 + x)/(x^2 - 1)]").unwrap(),
      "x/(-1 + x)"
    );
    assert_eq!(
      interpret("Together[x^2/(x^2 - 1) + x/(x^2 - 1)]").unwrap(),
      "x/(-1 + x)"
    );
    assert_eq!(
      interpret("Together[(x^2 - 4)/(x^2 - x - 2)]").unwrap(),
      "(2 + x)/(1 + x)"
    );
    // No common factor: the fraction is left combined but uncanceled.
    assert_eq!(
      interpret("Together[(2 x)/(x^2 - 1)]").unwrap(),
      "(2*x)/(-1 + x^2)"
    );
    // Factored denominators keep their factored form (no spurious expansion).
    assert_eq!(
      interpret("Together[1/(x - 1) + 1/(x + 1)]").unwrap(),
      "(2*x)/((-1 + x)*(1 + x))"
    );
  }

  #[test]
  fn together_symbolic_fractions() {
    assert_eq!(
      interpret("Together[a/b + c/d]").unwrap(),
      "(b*c + a*d)/(b*d)"
    );
  }

  #[test]
  fn together_merges_numeric_content_of_a_product() {
    // Content a sum factor gives up multiplies into the product's own.
    assert_eq!(interpret("Together[2 (6 + 3 x)]").unwrap(), "6*(2 + x)");
    assert_eq!(
      interpret("Together[x (6 + 3 x)/(1 + y)]").unwrap(),
      "(3*x*(2 + x))/(1 + y)"
    );
    assert_eq!(
      interpret(
        "Together[(2*(6 + 3*Sqrt[2] - 6*Sqrt[5] + 3*Sqrt[10]))/(4 + 3*Sqrt[2] + Sqrt[10])]"
      )
      .unwrap(),
      "(6*(2 + Sqrt[2] - 2*Sqrt[5] + Sqrt[10]))/(4 + 3*Sqrt[2] + Sqrt[10])"
    );
  }

  #[test]
  fn together_scalar_times_sum_of_fractions() {
    // A sum of fractions wrapped in a scalar product must still be combined;
    // preprocessing previously left `Times[scalar, Plus[...]]` uncombined.
    assert_eq!(interpret("Together[x (1/x + 1/y)]").unwrap(), "(x + y)/y");
    assert_eq!(
      interpret("Together[3 (1/(a - I x) + 1/(a + I x))]").unwrap(),
      "(6*a)/((a - I*x)*(a + I*x))"
    );
  }

  #[test]
  fn together_subtracted_fractions() {
    assert_eq!(
      interpret("Together[1/(x-1) - 1/(x+1)]").unwrap(),
      "2/((-1 + x)*(1 + x))"
    );
  }

  #[test]
  fn together_added_fractions_with_binomial_denominators() {
    assert_eq!(
      interpret("Together[1/(x-1) + 1/(x+1)]").unwrap(),
      "(2*x)/((-1 + x)*(1 + x))"
    );
  }

  // Together cancels the numerator/denominator GCD when the fraction reduces
  // to a polynomial.
  #[test]
  fn together_cancels_to_polynomial() {
    assert_eq!(interpret("Together[(x^2 - 1)/(x - 1)]").unwrap(), "1 + x");
    assert_eq!(
      interpret("Together[(x^3 - 1)/(x - 1)]").unwrap(),
      "1 + x + x^2"
    );
    assert_eq!(
      interpret("Together[(x^2 + 2 x + 1)/(x + 1)]").unwrap(),
      "1 + x"
    );
    // Two variables.
    assert_eq!(interpret("Together[(x^2 - y^2)/(x - y)]").unwrap(), "x + y");
  }

  // When the reduced polynomial carries numeric content, it is factored out
  // (FactorTerms behavior), matching wolframscript.
  #[test]
  fn together_factors_numeric_content_after_cancel() {
    assert_eq!(
      interpret("Together[(6 x^2 - 6)/(3 x - 3)]").unwrap(),
      "2*(1 + x)"
    );
    assert_eq!(interpret("Together[(2 x + 2)/(x + 1)]").unwrap(), "2");
  }

  // A flipped denominator sends the sign into the numerator's integer
  // coefficient when it has one; numeric denominator content stays put
  // (differential fuzzer, seed 8887; all wolframscript-verified).
  #[test]
  fn together_monomial_coefficient_absorbs_flip() {
    assert_eq!(
      interpret("Together[(5 x)/(1 - 5 x)]").unwrap(),
      "(-5*x)/(-1 + 5*x)"
    );
    assert_eq!(
      interpret("Together[(2 x)/(1 - 2 x)]").unwrap(),
      "(-2*x)/(-1 + 2*x)"
    );
    assert_eq!(
      interpret("Together[(5 x)/(6 - 3 x)]").unwrap(),
      "(-5*x)/(3*(-2 + x))"
    );
    assert_eq!(
      interpret("Together[(3 x)/(2 - 2 x)]").unwrap(),
      "(-3*x)/(2*(-1 + x))"
    );
    assert_eq!(
      interpret("Together[(5 x y)/(1 - 5 x)]").unwrap(),
      "(-5*x*y)/(-1 + 5*x)"
    );
    assert_eq!(
      interpret("Together[(5 x^2)/(1 - 5 x)]").unwrap(),
      "(-5*x^2)/(-1 + 5*x)"
    );
    // A negative coefficient flips to positive the same way.
    assert_eq!(
      interpret("Together[(-5 x)/(1 - 5 x)]").unwrap(),
      "(5*x)/(-1 + 5*x)"
    );
  }

  // A unit monomial can't absorb the flip: numeric denominator content
  // hoists into a rational prefactor, and a content-free denominator
  // keeps the outer minus (wolframscript-verified).
  #[test]
  fn together_unit_monomial_flip_forms() {
    assert_eq!(
      interpret("Together[(x/2)/(1 - x)]").unwrap(),
      "-1/2*x/(-1 + x)"
    );
    assert_eq!(
      interpret("Together[x/(6 - 3 x)]").unwrap(),
      "-1/3*x/(-2 + x)"
    );
    assert_eq!(
      interpret("Together[(x y)/(1 - x)]").unwrap(),
      "-((x*y)/(-1 + x))"
    );
    assert_eq!(
      interpret("Together[x/((1 - x) (2 + x))]").unwrap(),
      "-(x/((-1 + x)*(2 + x)))"
    );
  }

  // A single fraction whose numerator shares no factor with the
  // denominator is not recombined — the factored denominator survives
  // (wolframscript-verified).
  #[test]
  fn together_keeps_factored_denominator_without_cancellation() {
    assert_eq!(
      interpret("Together[(5 x)/((1 - x) (2 + x))]").unwrap(),
      "(-5*x)/((-1 + x)*(2 + x))"
    );
    assert_eq!(
      interpret("Together[(x/2)/((1 - x) (2 + x))]").unwrap(),
      "-1/2*x/((-1 + x)*(2 + x))"
    );
    assert_eq!(
      interpret("Together[(5 (1 + x))/((1 - x) (2 + x))]").unwrap(),
      "(-5*(1 + x))/((-1 + x)*(2 + x))"
    );
    assert_eq!(
      interpret("Together[(5 x (1 + x))/((1 - x) (2 + x))]").unwrap(),
      "(-5*x*(1 + x))/((-1 + x)*(2 + x))"
    );
    // A genuinely shared factor still folds and cancels.
    assert_eq!(interpret("Together[x (x + y)/(x y)]").unwrap(), "(x + y)/y");
  }

  // Integer denominators combine by their integer LCM, not by product,
  // and a nested purely numeric denominator folds to a single number
  // (wolframscript-verified).
  #[test]
  fn together_integer_denominator_lcm() {
    assert_eq!(interpret("Together[a/2 + b/6]").unwrap(), "(3*a + b)/6");
    assert_eq!(interpret("Together[a/2 + b/12]").unwrap(), "(6*a + b)/12");
    assert_eq!(interpret("Together[x/4 + y/6]").unwrap(), "(3*x + 2*y)/12");
    assert_eq!(interpret("Together[x/2 + y/3]").unwrap(), "(3*x + 2*y)/6");
    assert_eq!(interpret("Together[(a + b/6)/2]").unwrap(), "(6*a + b)/12");
    // Rationalized radicals keep their fractional missing factors: the
    // integer fast path must not swallow 2^(1/2)
    // (regression: Simplify[(3/2) + (3/2)*Sqrt[2]] came out 9/2).
    assert_eq!(
      interpret("Together[1/2 + Sqrt[2]/2]").unwrap(),
      "(1 + Sqrt[2])/2"
    );
    assert_eq!(
      interpret("Together[x/2 + Sqrt[2]/2]").unwrap(),
      "(Sqrt[2] + x)/2"
    );
    assert_eq!(
      interpret("Together[1/2 + 1/Sqrt[2]]").unwrap(),
      "(1 + Sqrt[2])/2"
    );
  }

  // Together pulls the numeric content out of a plain (fraction-free) sum,
  // like FactorTerms (wolframscript-verified).
  #[test]
  fn bare_sum_numeric_content() {
    assert_eq!(
      interpret("Together[2 - 4 x - 4 x^2]").unwrap(),
      "-2*(-1 + 2*x + 2*x^2)"
    );
    assert_eq!(interpret("Together[3 + 3 x^3]").unwrap(), "3*(1 + x^3)");
    assert_eq!(interpret("Together[2 + 3 x]").unwrap(), "2 + 3*x");
    assert_eq!(
      interpret("Together[2 Sin[x] + 4 Sin[y]]").unwrap(),
      "2*(Sin[x] + 2*Sin[y])"
    );
  }

  // Over a pure integer denominator the numerator's numeric content is
  // factored out (wolframscript-verified).
  #[test]
  fn integer_denominator_numerator_content() {
    assert_eq!(
      interpret("Together[3/2 - (3 x)/2]").unwrap(),
      "(-3*(-1 + x))/2"
    );
    assert_eq!(
      interpret("Together[2/3 + (4 x)/3]").unwrap(),
      "(2*(1 + 2*x))/3"
    );
    assert_eq!(interpret("Together[x/2 + 3/2]").unwrap(), "(3 + x)/2");
    assert_eq!(interpret("Together[x/2 + 1/2]").unwrap(), "(1 + x)/2");
  }

  // Integer factors of the common denominator fold into one number
  // (wolframscript-verified).
  #[test]
  fn integer_denominator_factors_fold() {
    assert_eq!(interpret("Together[x/2 + y/3]").unwrap(), "(3*x + 2*y)/6");
    assert_eq!(
      interpret("Together[x/2 + y/(3 z)]").unwrap(),
      "(2*y + 3*x*z)/(6*z)"
    );
  }

  // Content cancellation in a fraction keeps term signs as they fall —
  // no leading-sign extraction (wolframscript-verified).
  #[test]
  fn fraction_content_cancellation_no_sign_flip() {
    assert_eq!(
      interpret("Together[(2 - 4 x)/(2 + 2 x)]").unwrap(),
      "(1 - 2*x)/(1 + x)"
    );
  }

  // The result denominator presents with its content hoisted: the largest
  // common monomial and the positive integer content move in front of the
  // primitive polynomial (differential-fuzzer regression, seed
  // 12223212876560045487; all wolframscript-verified).
  #[test]
  fn denominator_content_hoisted() {
    assert_eq!(
      interpret("Together[1/(x + x^2 + 4 x^3)]").unwrap(),
      "1/(x*(1 + x + 4*x^2))"
    );
    assert_eq!(
      interpret("Together[(-3 + x + 2 x^2)/(-3 x + 4 x^2 + 4 x^3)]").unwrap(),
      "(-1 + x)/(x*(-1 + 2*x))"
    );
    assert_eq!(interpret("Together[1/(2 + 2 x)]").unwrap(), "1/(2*(1 + x))");
    assert_eq!(
      interpret("Together[1/(x^2 + x^4)]").unwrap(),
      "1/(x^2*(1 + x^2))"
    );
    assert_eq!(
      interpret("Together[1/(x^2 y + x y^2)]").unwrap(),
      "1/(x*y*(x + y))"
    );
    assert_eq!(
      interpret("Together[1/(6 x + 4 x^2)]").unwrap(),
      "1/(2*x*(3 + 2*x))"
    );
    assert_eq!(
      interpret("Together[1/(x^2 - x)]").unwrap(),
      "1/((-1 + x)*x)"
    );
    assert_eq!(
      interpret("Together[1/(-2 x - 2 x^2)]").unwrap(),
      "-1/2*1/(x*(1 + x))"
    );
    // A content-free polynomial denominator keeps the ^(-1) display.
    assert_eq!(
      interpret("Together[1/(1 + x + x^2)]").unwrap(),
      "(1 + x + x^2)^(-1)"
    );
    // A factored denominator stays factored, primitive factors untouched.
    assert_eq!(
      interpret("Together[1/((x - 1) (x + 1))]").unwrap(),
      "1/((-1 + x)*(1 + x))"
    );
  }

  // A unit-negative numerator coefficient distributes into a single sum
  // factor instead of staying a scalar prefactor; larger coefficients
  // stay factored and multi-sum numerators keep their prefactor
  // (wolframscript-verified; differential fuzzer, seed
  // 1067626979549797460).
  #[test]
  fn unit_negative_numerator_distributes() {
    assert_eq!(
      interpret("Together[(2 + 5 x)/(-2 x)]").unwrap(),
      "(-2 - 5*x)/(2*x)"
    );
    assert_eq!(
      interpret("Together[(2 + 5 x)/(-x)]").unwrap(),
      "(-2 - 5*x)/x"
    );
    assert_eq!(
      interpret("Together[(2 + 5 x)/(-6 x)]").unwrap(),
      "(-2 - 5*x)/(6*x)"
    );
    assert_eq!(
      interpret("Together[(2 + 5 x)/(-2 x^2)]").unwrap(),
      "(-2 - 5*x)/(2*x^2)"
    );
    assert_eq!(
      interpret("Together[(2 + 5 x)/(-2 x y)]").unwrap(),
      "(-2 - 5*x)/(2*x*y)"
    );
    assert_eq!(
      interpret("Together[(x/2 + 1)/(-2 x)]").unwrap(),
      "(-2 - x)/(4*x)"
    );
    assert_eq!(
      interpret("Cancel[(2 + 5 x)/(-2 x)]").unwrap(),
      "(-2 - 5*x)/(2*x)"
    );
    // Two flips cancel back to positive content.
    assert_eq!(
      interpret("Together[(-2 - 5 x)/(-2 x)]").unwrap(),
      "(2 + 5*x)/(2*x)"
    );
    // A coefficient larger than 1 stays factored on the numerator.
    assert_eq!(
      interpret("Together[(3 (2 + 5 x))/(-2 x)]").unwrap(),
      "(-3*(2 + 5*x))/(2*x)"
    );
    assert_eq!(
      interpret("Together[(2 + 5 x)/(4 x/3)]").unwrap(),
      "(3*(2 + 5*x))/(4*x)"
    );
    // Several sum factors keep the scalar prefactor.
    assert_eq!(
      interpret("Together[((1 + x) (2 + x))/(-2 x)]").unwrap(),
      "-1/2*((1 + x)*(2 + x))/x"
    );
    // A monomial numerator keeps the scalar prefactor too.
    assert_eq!(
      interpret("Together[x/(-2 - 4 x)]").unwrap(),
      "-1/2*x/(1 + 2*x)"
    );
  }

  // The polynomial GCD cancellation sees through the numeric-content
  // wrapper on a denominator: x/(4*(x^2 + x^3)) — the canonical form of
  // x/(4 x^2 + 4 x^3) — still cancels the shared x
  // (wolframscript-verified).
  #[test]
  fn cancellation_through_numeric_content() {
    assert_eq!(
      interpret("Together[x/(4 x^2 + 4 x^3)]").unwrap(),
      "1/(4*x*(1 + x))"
    );
    assert_eq!(
      interpret("Together[(x + x^2)/(4 x^2 + 4 x^3)]").unwrap(),
      "1/(4*x)"
    );
  }
}

mod apart {
  use super::*;

  // Without a variable, a multivariate expression whose denominator has a
  // single variable decomposes in it, also when that is `y[x]`.
  #[test]
  fn apart_in_single_denominator_variable() {
    assert_eq!(
      interpret("Apart[(a + b x)/a^2]").unwrap(),
      "a^(-1) + (b*x)/a^2"
    );
    assert_eq!(
      interpret("Apart[(y[x] + x y'[x])/y[x]^2]").unwrap(),
      "y[x]^(-1) + (x*Derivative[1][y][x])/y[x]^2"
    );
    assert_eq!(
      interpret("Apart[(2 y[x] + y'[x])/y[x]^2]").unwrap(),
      "2/y[x] + Derivative[1][y][x]/y[x]^2"
    );
  }

  // Without a variable, Apart decomposes in the last kernel, the symbols
  // ordered before the other kernels such as `y[x]` or `Sin[x]`. The rest
  // are constants whose coefficients only get a factored denominator.
  #[test]
  fn apart_keeps_dependent_variables_constant() {
    assert_eq!(
      interpret("Apart[((x y[x])/(x^2 - 1) + 2 y'[x]) y[x]]").unwrap(),
      "(x*y[x]^2)/((-1 + x)*(1 + x)) + 2*y[x]*Derivative[1][y][x]"
    );
    assert_eq!(
      interpret("Apart[(x y[x])/(x^2 - 1), x]").unwrap(),
      "y[x]/(2*(-1 + x)) + y[x]/(2*(1 + x))"
    );
  }

  #[test]
  fn apart_in_last_kernel() {
    for (input, expected) in [
      (
        "Apart[(x Sin[x])/(x^2 - 1)]",
        "(x*Sin[x])/((-1 + x)*(1 + x))",
      ),
      (
        "Apart[x/(x^2 - 1) + Sin[x]]",
        "x/((-1 + x)*(1 + x)) + Sin[x]",
      ),
      ("Apart[(x^2 - 1) Sin[x]/(x - 1)]", "(1 + x)*Sin[x]"),
      (
        "Apart[(x^3 + 1) Sin[x]/(x^2 - 1)]",
        "((1 - x + x^2)*Sin[x])/(-1 + x)",
      ),
      ("Apart[Exp[x]/(x^2 - 1)]", "E^x/((-1 + x)*(1 + x))"),
      (
        "Apart[x Sin[x]/(x^2 - 1) + Sin[x]/(x + 1)]",
        "((-1 + 2*x)*Sin[x])/((-1 + x)*(1 + x))",
      ),
      (
        "Apart[(2 x + 2) Sin[x] + 3 x/(x - 1)]",
        "(3*x)/(-1 + x) + 2*(1 + x)*Sin[x]",
      ),
      (
        "Apart[x Exp[x]/(x^2 - 1) + y/(y^2 - 1)]",
        "(E^x*x)/((-1 + x)*(1 + x)) + y/((-1 + y)*(1 + y))",
      ),
      ("Apart[x/(x^2 - 1) + y]", "x/((-1 + x)*(1 + x)) + y"),
      ("Apart[x/(x^2 - 1) + y, y]", "x/((-1 + x)*(1 + x)) + y"),
      (
        "Apart[(x^3 + 1) s/(x^2 - 1), s]",
        "(s*(1 - x + x^2))/(-1 + x)",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn variables_of_powers_with_symbolic_exponents() {
    assert_eq!(interpret("Variables[E^x]").unwrap(), "{}");
    assert_eq!(interpret("Variables[2^x + y]").unwrap(), "{y}");
    assert_eq!(interpret("Variables[x^n]").unwrap(), "{x^n}");
  }

  // A product holding a fraction is brought over a common denominator.
  #[test]
  fn apart_nested_fraction_in_product() {
    assert_eq!(
      interpret("Apart[((x a)/(x^2 - 1) + 2 b) a]").unwrap(),
      "2*a*b + a^2/(2*(-1 + x)) + a^2/(2*(1 + x))"
    );
  }

  // The polynomial part of an improper fraction with symbolic coefficients
  // is kept.
  #[test]
  fn apart_symbolic_improper_linear_factors() {
    assert_eq!(
      interpret("Apart[(x a^2 + 2 x^2 a b - 2 a b)/(x^2 - 1), x]").unwrap(),
      "2*a*b + a^2/(2*(-1 + x)) + a^2/(2*(1 + x))"
    );
  }

  // Rational powers of the variable decompose in its root.
  #[test]
  fn apart_rational_powers() {
    assert_eq!(
      interpret("Apart[(1 + x)/Sqrt[x]]").unwrap(),
      "1/Sqrt[x] + Sqrt[x]"
    );
    assert_eq!(
      interpret("Apart[(-4 y[x] + x y'[x])/Sqrt[y[x]]]").unwrap(),
      "-4*Sqrt[y[x]] + (x*Derivative[1][y][x])/Sqrt[y[x]]"
    );
  }

  // Nonlinear and repeated factors with symbolic coefficients are split by
  // undetermined coefficients.
  #[test]
  fn apart_symbolic_nonlinear_factors() {
    assert_eq!(
      interpret("Apart[1/(s (s^2 + a^2)), s]").unwrap(),
      "1/(a^2*s) - s/(a^2*(a^2 + s^2))"
    );
    assert_eq!(
      interpret("Apart[1/(s (s^2 + Pi^2)), s]").unwrap(),
      "1/(Pi^2*s) - s/(Pi^2*(Pi^2 + s^2))"
    );
    assert_eq!(
      interpret("Apart[1/((x^2 + a) (x^2 + b)), x]").unwrap(),
      "1/((-a + b)*(a + x^2)) + 1/((a - b)*(b + x^2))"
    );
  }

  #[test]
  fn apart_symbolic_repeated_factors() {
    assert_eq!(
      interpret("Apart[s/(s + a)^2, s]").unwrap(),
      "-(a/(a + s)^2) + (a + s)^(-1)"
    );
    assert_eq!(
      interpret("Apart[1/((s + a)^2 (s + b)), s]").unwrap(),
      "1/((-a + b)*(a + s)^2) - 1/((a - b)^2*(a + s)) + 1/((a - b)^2*(b + s))"
    );
  }

  #[test]
  fn apart_symbolic_improper_fraction() {
    assert_eq!(
      interpret("Apart[s^3/(s^2 + a^2), s]").unwrap(),
      "s - (a^2*s)/(a^2 + s^2)"
    );
    assert_eq!(
      interpret("Apart[(x^2 + 1)/(x^2 + a^2), x]").unwrap(),
      "1 + (1 - a^2)/(a^2 + x^2)"
    );
    // A proper fraction over one irreducible factor is already apart.
    assert_eq!(
      interpret("Apart[1/(x^2 + a^2), x]").unwrap(),
      "(a^2 + x^2)^(-1)"
    );
  }

  // A polynomial has no denominator to split, but Apart multiplies it out.
  #[test]
  fn apart_expands_polynomials() {
    assert_eq!(interpret("Apart[(x - 1)^2]").unwrap(), "1 - 2*x + x^2");
    assert_eq!(
      interpret("Apart[2 (x + 1) (x + 3)]").unwrap(),
      "6 + 8*x + 2*x^2"
    );
    assert_eq!(
      interpret("Apart[(x - a) (x - b)]").unwrap(),
      "a*b - (a + b)*x + x^2"
    );
    assert_eq!(interpret("Apart[x]").unwrap(), "x");
  }

  // Collected by powers of the variable, each coefficient factored.
  #[test]
  fn apart_collects_polynomials_in_the_variable() {
    assert_eq!(
      interpret("Apart[(x - a) (x - b) (x - c)]").unwrap(),
      "-(a*b*c) + (a*b + a*c + b*c)*x - (a + b + c)*x^2 + x^3"
    );
    assert_eq!(
      interpret("Apart[2 (x + 1) (x + 3) + a x]").unwrap(),
      "6 + (8 + a)*x + 2*x^2"
    );
    assert_eq!(
      interpret("Apart[a - b + (b - a) x]").unwrap(),
      "a - b - (a - b)*x"
    );
    assert_eq!(
      interpret("Apart[(x - a) (y - b)]").unwrap(),
      "b*(a - x) - (a - x)*y"
    );
    assert_eq!(
      interpret("Apart[(x - a) (y - b), x]").unwrap(),
      "a*(b - y) - x*(b - y)"
    );
  }

  #[test]
  fn apart_basic() {
    assert_eq!(
      interpret("Apart[1/(x^2 - 1)]").unwrap(),
      "1/(2*(-1 + x)) - 1/(2*(1 + x))"
    );
  }

  // Denominators with rational (non-integer) roots decompose through the
  // general linear-system path (differential fuzzer, seed
  // 10107924694092248000; all wolframscript-verified).
  #[test]
  fn apart_rational_roots() {
    assert_eq!(
      interpret("Apart[(5 + 3 x)/(-1 - 2 x + 3 x^2)]").unwrap(),
      "2/(-1 + x) - 3/(1 + 3*x)"
    );
    assert_eq!(
      interpret("Apart[1/(x + 3 x^2)]").unwrap(),
      "x^(-1) - 3/(1 + 3*x)"
    );
    assert_eq!(
      interpret("Apart[1/((2 x - 1) (x + 2))]").unwrap(),
      "-1/5*1/(2 + x) + 2/(5*(-1 + 2*x))"
    );
  }

  #[test]
  fn apart_x2_plus_1_over_x3_minus_x() {
    assert_eq!(
      interpret("Apart[(x^2 + 1)/(x^3 - x)]").unwrap(),
      "(-1 + x)^(-1) - x^(-1) + (1 + x)^(-1)"
    );
  }

  // Polynomial division with a NON-integer leading quotient still
  // decomposes (the shrunk differential-fuzzer reproducers, seed
  // 1783520505113402110; all wolframscript-verified).
  #[test]
  fn apart_rational_quotient() {
    assert_eq!(
      interpret("Apart[Divide[Plus[2, Times[-4, x]], Plus[2, Times[-5, x]]]]")
        .unwrap(),
      "4/5 - 2/(5*(-2 + 5*x))"
    );
    assert_eq!(
      interpret("Apart[Divide[Plus[2, Times[-1, x]], Plus[0, Times[-3, x]]]]")
        .unwrap(),
      "1/3 - 2/(3*x)"
    );
    assert_eq!(
      interpret("Apart[(x^3 + 2)/(2 x + 1)]").unwrap(),
      "1/8 - x/4 + x^2/2 + 15/(8*(1 + 2*x))"
    );
    assert_eq!(
      interpret("Apart[(3 x^2 + 2 x + 1)/(x^2 + x)]").unwrap(),
      "3 + x^(-1) - 2/(1 + x)"
    );
  }

  // A reciprocal-of-a-sum term orders against a monomial by the base
  // polynomial: lower degree first, then coefficients from the LEADING
  // term down (differential-fuzzer regression, seed 1783672988021454491:
  // the 87/(4*(-5 + 2*x)) term must trail (5*x)/2, not lead it).
  #[test]
  fn apart_reciprocal_term_order() {
    assert_eq!(
      interpret(
        "Apart[Divide[Plus[-3, Times[5, x], Times[-5, Power[x, 2]]], \
         Plus[5, Times[-2, x]]]]"
      )
      .unwrap(),
      "15/4 + (5*x)/2 + 87/(4*(-5 + 2*x))"
    );
    // wolframscript-verified sum orderings around reciprocal bases.
    assert_eq!(interpret("x + 1/(-5+2 x)").unwrap(), "x + (-5 + 2*x)^(-1)");
    assert_eq!(interpret("x + 1/(-1+x)").unwrap(), "(-1 + x)^(-1) + x");
    assert_eq!(interpret("x + 1/(1-2 x)").unwrap(), "(1 - 2*x)^(-1) + x");
    assert_eq!(interpret("x + 1/(1-x)").unwrap(), "(1 - x)^(-1) + x");
    assert_eq!(interpret("x + 1/(1+x)").unwrap(), "x + (1 + x)^(-1)");
    assert_eq!(interpret("x + 1/(1+x^2)").unwrap(), "x + (1 + x^2)^(-1)");
    assert_eq!(
      interpret("1/(-1+x) + 1/(-5+2 x)").unwrap(),
      "(-1 + x)^(-1) + (-5 + 2*x)^(-1)"
    );
    assert_eq!(
      interpret("1/(1+2 x) + 1/(2+x)").unwrap(),
      "(2 + x)^(-1) + (1 + 2*x)^(-1)"
    );
    assert_eq!(
      interpret("1/(3-x) + 1/(-3+x)").unwrap(),
      "(3 - x)^(-1) + (-3 + x)^(-1)"
    );
  }

  // Apart returns ordinary evaluated expressions: a variable-free
  // argument passes through, and single-fraction results take their
  // canonical evaluated form (not a hand-built Divide tree).
  #[test]
  fn apart_result_is_canonical() {
    assert_eq!(interpret("Apart[Divide[1, 2]]").unwrap(), "1/2");
    assert_eq!(interpret("Apart[1/(-3 x)]").unwrap(), "-1/3*1/x");
    assert_eq!(
      interpret("Apart[(x^2 + 1)/(x - 1)]").unwrap(),
      "1 + 2/(-1 + x) + x"
    );
  }

  // Reciprocal-of-sum terms order by base polynomial, constant term
  // first — a bare-x base counts as constant 0 (wolframscript-verified).
  #[test]
  fn sum_reciprocal_term_order() {
    assert_eq!(interpret("x + 1/(-1 + x)").unwrap(), "(-1 + x)^(-1) + x");
    assert_eq!(interpret("x + 2/(-1 + x)").unwrap(), "2/(-1 + x) + x");
    assert_eq!(interpret("x + 1/(1 + x)").unwrap(), "x + (1 + x)^(-1)");
    assert_eq!(interpret("x^2 + 2/(-1 + x)").unwrap(), "2/(-1 + x) + x^2");
    assert_eq!(
      interpret("1/x + 1/(-1 + x)").unwrap(),
      "(-1 + x)^(-1) + x^(-1)"
    );
    assert_eq!(
      interpret("1/x + 1/(1 + x)").unwrap(),
      "x^(-1) + (1 + x)^(-1)"
    );
  }

  // Named constants (Pi, E, …) order exactly like symbols in the
  // reciprocal-of-sum rule, and base polynomials may carry rational
  // coefficients (differential fuzzer, seed 1785246333519574598:
  // Pi - 59/(9/2 + Pi) put Pi last). All wolframscript-verified.
  #[test]
  fn sum_reciprocal_term_order_constants_and_rationals() {
    assert_eq!(interpret("Pi + 1/(1 + Pi)").unwrap(), "Pi + (1 + Pi)^(-1)");
    assert_eq!(interpret("E + 1/(1 + E)").unwrap(), "E + (1 + E)^(-1)");
    assert_eq!(
      interpret("Pi + 1/(-1 + Pi)").unwrap(),
      "(-1 + Pi)^(-1) + Pi"
    );
    assert_eq!(
      interpret("Pi + 1/(1 - 2 Pi)").unwrap(),
      "(1 - 2*Pi)^(-1) + Pi"
    );
    assert_eq!(interpret("Pi + 2/(-1 + Pi)").unwrap(), "2/(-1 + Pi) + Pi");
    assert_eq!(
      interpret("Pi^2 + 1/(1 + Pi)").unwrap(),
      "Pi^2 + (1 + Pi)^(-1)"
    );
    assert_eq!(
      interpret("Pi + 1/(1 + Pi^2)").unwrap(),
      "Pi + (1 + Pi^2)^(-1)"
    );
    // Mixed variables fall back to the general rules unchanged.
    assert_eq!(interpret("Pi + 1/(1 + x)").unwrap(), "Pi + (1 + x)^(-1)");
    assert_eq!(interpret("x + 1/(1 + Pi)").unwrap(), "(1 + Pi)^(-1) + x");
    // Rational coefficients in the base compare by value.
    assert_eq!(
      interpret("Pi + 1/(9/2 + Pi)").unwrap(),
      "Pi + (9/2 + Pi)^(-1)"
    );
    assert_eq!(interpret("x + 1/(9/2 + x)").unwrap(), "x + (9/2 + x)^(-1)");
    assert_eq!(
      interpret("x + 1/(-1/2 + x)").unwrap(),
      "(-1/2 + x)^(-1) + x"
    );
    assert_eq!(interpret("x + 1/(1/2 - x)").unwrap(), "(1/2 - x)^(-1) + x");
    assert_eq!(
      interpret("x + 1/(3/2 + 2 x)").unwrap(),
      "x + (3/2 + 2*x)^(-1)"
    );
    assert_eq!(
      interpret("x^2 + 2/(-1/2 + x)").unwrap(),
      "2/(-1/2 + x) + x^2"
    );
    // The full fuzzer case.
    assert_eq!(
      interpret("Pi + Divide[Plus[14, -73], Plus[Pi, Divide[9, 2]]]").unwrap(),
      "Pi - 59/(9/2 + Pi)"
    );
  }

  #[test]
  fn apart_two_linear_factors() {
    assert_eq!(
      interpret("Apart[1/((x - 1)*(x - 2))]").unwrap(),
      "(-2 + x)^(-1) - (-1 + x)^(-1)"
    );
  }

  #[test]
  fn apart_three_linear_factors() {
    assert_eq!(
      interpret("Apart[1/((x-1)*(x-2)*(x-3))]").unwrap(),
      "1/(2*(-3 + x)) - (-2 + x)^(-1) + 1/(2*(-1 + x))"
    );
  }

  // Multi-term numerators over irreducible factors hoist their signed
  // integer content ((6+3x) → 3*(2+x)); the denominator's content is
  // divided out against the numerator's, and negative numerators render
  // without an outer -( ) wrap. All wolframscript-verified (differential
  // fuzzer, seed 1783515124284605000).
  #[test]
  fn apart_numerator_content_hoist() {
    assert_eq!(
      interpret("Apart[(3 + 5 x + 4 x^2)/(3 x - x^2 + x^3)]").unwrap(),
      "x^(-1) + (3*(2 + x))/(3 - x + x^2)"
    );
    assert_eq!(
      interpret("Apart[(6 - 3 x)/(3 - x + x^2)]").unwrap(),
      "(-3*(-2 + x))/(3 - x + x^2)"
    );
    assert_eq!(
      interpret("Apart[(6 + 3 x)/(3 - x + x^2)^2]").unwrap(),
      "(3*(2 + x))/(3 - x + x^2)^2"
    );
    // Content-1 numerators stay expanded.
    assert_eq!(
      interpret("Apart[(1 + 2 x)/(3 - x + x^2)]").unwrap(),
      "(1 + 2*x)/(3 - x + x^2)"
    );
    assert_eq!(
      interpret("Apart[(2 + 4 x + 6 x^2 + 3 x^3)/((3 - x + x^2)*(1 + x^2))]")
        .unwrap(),
      "(-9 - 2*x)/(5*(1 + x^2)) + (37 + 17*x)/(5*(3 - x + x^2))"
    );
  }

  #[test]
  fn apart_irreducible_quotient_canonicalization() {
    // Denominator sign and integer content fold into the numerator.
    assert_eq!(
      interpret("Apart[(2 + 4 x)/(-3 + x - x^2)]").unwrap(),
      "(-2*(1 + 2*x))/(3 - x + x^2)"
    );
    // A -1 content distributes back into the sum.
    assert_eq!(
      interpret("Apart[(1 + 2 x)/(-3 + x - x^2)]").unwrap(),
      "(-1 - 2*x)/(3 - x + x^2)"
    );
    // Shared content cancels; leftover denominator content stays factored.
    assert_eq!(
      interpret("Apart[(2 + 4 x)/(2 + 2 x^2)]").unwrap(),
      "(1 + 2*x)/(1 + x^2)"
    );
    assert_eq!(
      interpret("Apart[(3 + 6 x)/(2 + 2 x^2)]").unwrap(),
      "(3*(1 + 2*x))/(2*(1 + x^2))"
    );
    assert_eq!(
      interpret("Apart[(6 + 3 x)/(6 - 2 x + 2 x^2)]").unwrap(),
      "(3*(2 + x))/(2*(3 - x + x^2))"
    );
    // Polynomial-division remainders normalize the same way.
    assert_eq!(
      interpret("Apart[(2 x + 4 x^2)/(3 - x + x^2)]").unwrap(),
      "4 + (6*(-2 + x))/(3 - x + x^2)"
    );
  }

  #[test]
  fn apart_unit_numerator_and_constant_denominator() {
    // ±1 numerators over an unscaled irreducible denominator render as
    // (den)^(-1); a scaled one keeps the 1/(2*(...)) shape.
    assert_eq!(
      interpret("Apart[2/(-2 - 2 x - 4 x^2)]").unwrap(),
      "-(1 + x + 2*x^2)^(-1)"
    );
    assert_eq!(
      interpret("Apart[1/(2 + 2 x^2)]").unwrap(),
      "1/(2*(1 + x^2))"
    );
    // Constant denominators split termwise — and no spurious leading 0.
    assert_eq!(interpret("Apart[(4 + 2 x)/5]").unwrap(), "4/5 + (2*x)/5");
    assert_eq!(
      interpret("Apart[(6 x^2 + 4 x + 2)/3]").unwrap(),
      "2/3 + (4*x)/3 + 2*x^2"
    );
  }

  #[test]
  fn apart_negative_numerator_display() {
    // Negative numerators render -n/d, not -(n/d) — and never "+ -n/d"
    // inside a sum.
    assert_eq!(interpret("Apart[2/(-x^2)]").unwrap(), "-2/x^2");
    assert_eq!(interpret("Apart[1/(-x^2)]").unwrap(), "-x^(-2)");
    assert_eq!(interpret("Apart[3/(-2 x^2)]").unwrap(), "-3/(2*x^2)");
    assert_eq!(
      interpret("Apart[(2 + 3 x)/(-x^2)]").unwrap(),
      "-2/x^2 - 3/x"
    );
    assert_eq!(interpret("Apart[1/(-(1+x)^2)]").unwrap(), "-(1 + x)^(-2)");
    assert_eq!(
      interpret("Apart[(4 + 6 x)/((1 + x)*(2 + x))]").unwrap(),
      "-2/(1 + x) + 8/(2 + x)"
    );
  }

  #[test]
  fn apart_on_non_rational_is_noop() {
    // Apart on an expression without a denominator should return it unchanged.
    assert_eq!(
      interpret("Apart[Sin[1 / (x ^ 2 - y ^ 2)]]").unwrap(),
      "Sin[(x^2 - y^2)^(-1)]"
    );
  }

  #[test]
  fn apart_on_equation_is_noop() {
    // Apart on a non-numeric expression without a denominator returns it
    // unchanged. Wolframscript -code prints OutputForm, which strips the
    // quotes around held strings inside comparisons (e.g. `a == A`).
    assert_eq!(interpret("Apart[a == \"A\"]").unwrap(), "a == A");
  }

  // A factor whose residue is zero must not produce a spurious `0/(...)`
  // term: (x + 1)/(x^2 + x) = (x + 1)/(x (x + 1)) = 1/x.
  #[test]
  fn apart_drops_zero_residue_term() {
    assert_eq!(interpret("Apart[(x + 1)/(x^2 + x)]").unwrap(), "x^(-1)");
  }

  // A removable factor (the numerator cancels one root) leaves only the
  // surviving partial fraction: (x - 3)/((x - 3)(x + 1)) = 1/(x + 1).
  #[test]
  fn apart_canceling_factor() {
    assert_eq!(
      interpret("Apart[(x - 3)/(x^2 - 2 x - 3)]").unwrap(),
      "(1 + x)^(-1)"
    );
  }

  #[test]
  fn apart_numerator_x_over_two_factors() {
    assert_eq!(
      interpret("Apart[x/((x - 1) (x - 2))]").unwrap(),
      "2/(-2 + x) - (-1 + x)^(-1)"
    );
  }

  // A constant polynomial part is spliced in as a flat sum (no spurious
  // parentheses around the partial-fraction part).
  #[test]
  fn apart_with_constant_quotient_is_flat() {
    assert_eq!(
      interpret("Apart[(x^2 + 1)/(x^2 - 1)]").unwrap(),
      "1 + (-1 + x)^(-1) - (1 + x)^(-1)"
    );
  }

  // Repeated (squared) denominator factors: each root of multiplicity m
  // contributes terms 1/(x-r), …, 1/(x-r)^m, highest power first.
  #[test]
  fn apart_squared_factor() {
    assert_eq!(
      interpret("Apart[1/(x^2 (x + 1))]").unwrap(),
      "x^(-2) - x^(-1) + (1 + x)^(-1)"
    );
  }

  #[test]
  fn apart_repeated_linear_factor_only() {
    assert_eq!(interpret("Apart[1/(x + 2)^2]").unwrap(), "(2 + x)^(-2)");
    assert_eq!(interpret("Apart[3/(x + 2)^2]").unwrap(), "3/(2 + x)^2");
    assert_eq!(
      interpret("Apart[(2 x + 5)/(x + 2)^2]").unwrap(),
      "(2 + x)^(-2) + 2/(2 + x)"
    );
  }

  // Irreducible quadratic factors: constant numerators over the linear
  // factors and linear numerators `B x + C` over the quadratics, matching
  // wolframscript's canonical output exactly.
  #[test]
  fn apart_irreducible_quadratic_factors() {
    // Two distinct quadratics; numerators collapse to constants by symmetry.
    assert_eq!(
      interpret("Apart[1/((x^2 + 1)(x^2 + 4))]").unwrap(),
      "1/(3*(1 + x^2)) - 1/(3*(4 + x^2))"
    );
    // Coefficient 1 renders with the `^(-1)` reciprocal form.
    assert_eq!(
      interpret("Apart[1/((x^2 + 1)(x^2 + 2))]").unwrap(),
      "(1 + x^2)^(-1) - (2 + x^2)^(-1)"
    );
    // Linear numerator over the quadratic factor; linear factor term first.
    assert_eq!(
      interpret("Apart[1/((x + 1)(x^2 + 1))]").unwrap(),
      "1/(2*(1 + x)) + (1 - x)/(2*(1 + x^2))"
    );
    assert_eq!(
      interpret("Apart[(x + 1)/((x^2 + 1)(x - 1))]").unwrap(),
      "(-1 + x)^(-1) - x/(1 + x^2)"
    );
    // Numerator with an x term over each quadratic.
    assert_eq!(
      interpret("Apart[x/((x^2 + 1)(x^2 + 4))]").unwrap(),
      "x/(3*(1 + x^2)) - x/(3*(4 + x^2))"
    );
    // Quadratic with a middle term, plus a linear factor.
    assert_eq!(
      interpret("Apart[(2 x + 1)/((x^2 + x + 1)(x - 5))]").unwrap(),
      "11/(31*(-5 + x)) + (-4 - 11*x)/(31*(1 + x + x^2))"
    );
    // The quartic factors into two conjugate quadratics automatically.
    assert_eq!(
      interpret("Apart[1/(x^4 + x^2 + 1)]").unwrap(),
      "(1 - x)/(2*(1 - x + x^2)) + (1 + x)/(2*(1 + x + x^2))"
    );
    // Repeated quadratic factor times a linear factor (powers k = 1, 2).
    assert_eq!(
      interpret("Apart[1/((x^2 + 1)^2 (x - 1))]").unwrap(),
      "1/(4*(-1 + x)) + (-1 - x)/(2*(1 + x^2)^2) + (-1 - x)/(4*(1 + x^2))"
    );
    // Mixed linear + quadratic.
    assert_eq!(
      interpret("Apart[1/(x (x^2 + 1))]").unwrap(),
      "x^(-1) - x/(1 + x^2)"
    );
  }

  #[test]
  fn apart_squared_factor_with_simple_factor() {
    assert_eq!(
      interpret("Apart[1/((x - 1)^2 (x + 1))]").unwrap(),
      "1/(2*(-1 + x)^2) - 1/(4*(-1 + x)) + 1/(4*(1 + x))"
    );
  }

  #[test]
  fn apart_cubic_repeated_factor() {
    assert_eq!(
      interpret("Apart[1/((x - 1)^3 (x + 2))]").unwrap(),
      "1/(3*(-1 + x)^3) - 1/(9*(-1 + x)^2) + 1/(27*(-1 + x)) - 1/(27*(2 + x))"
    );
  }

  #[test]
  fn apart_pure_power_denominator() {
    assert_eq!(interpret("Apart[1/x^3]").unwrap(), "x^(-3)");
    assert_eq!(interpret("Apart[5/(x - 1)^2]").unwrap(), "5/(-1 + x)^2");
  }

  #[test]
  fn apart_two_repeated_factors() {
    assert_eq!(
      interpret("Apart[1/(x^2 (x + 1)^2)]").unwrap(),
      "x^(-2) - 2/x + (1 + x)^(-2) + 2/(1 + x)"
    );
  }
}

mod switch {
  use super::*;

  #[test]
  fn basic_match() {
    assert_eq!(interpret("Switch[2, 1, a, 2, b, 3, c]").unwrap(), "b");
  }

  #[test]
  fn first_match() {
    assert_eq!(interpret("Switch[1, 1, a, 2, b, 3, c]").unwrap(), "a");
  }

  #[test]
  fn evaluate_splices_computed_branches() {
    assert_eq!(
      interpret(
        "Switch[\"y\", Evaluate[{{\"x\", 1}, {\"y\", 2}, {\"z\", 3}} /. List -> Sequence]]"
      )
      .unwrap(),
      "2"
    );
  }

  #[test]
  fn no_match_returns_unevaluated() {
    assert_eq!(
      interpret("Switch[4, 1, a, 2, b, 3, c]").unwrap(),
      "Switch[4, 1, a, 2, b, 3, c]"
    );
  }

  #[test]
  fn symbolic_target_no_match_returns_unevaluated() {
    assert_eq!(
      interpret("Switch[p, a, 1, b, 2]").unwrap(),
      "Switch[p, a, 1, b, 2]"
    );
  }

  #[test]
  fn wildcard_match() {
    assert_eq!(interpret("Switch[4, 1, a, _, c]").unwrap(), "c");
  }

  #[test]
  fn evaluated_expression() {
    assert_eq!(interpret("Switch[1 + 1, 1, a, 2, b, 3, c]").unwrap(), "b");
  }

  #[test]
  fn head_constrained_blank() {
    // _Head pattern matches expressions with matching head
    assert_eq!(
      interpret("Switch[C[1], _C, matched, _, other]").unwrap(),
      "matched"
    );
  }

  #[test]
  fn head_constrained_blank_no_match() {
    // _Head pattern doesn't match different head
    assert_eq!(
      interpret("Switch[D[1], _C, matched, _, other]").unwrap(),
      "other"
    );
  }

  #[test]
  fn head_of_number_applied_as_head() {
    assert_eq!(interpret("IntegerQ[Head[10[2, 5]]]").unwrap(), "True");
    assert_eq!(interpret("Head[(2*10)[2, 3]] + 1").unwrap(), "21");
    assert_eq!(interpret("Head[f[x]]").unwrap(), "f");
  }

  #[test]
  fn head_constrained_blank_integer() {
    assert_eq!(
      interpret("Switch[42, _Integer, num, _String, str]").unwrap(),
      "num"
    );
  }

  #[test]
  fn named_pattern() {
    // x_ matches anything — Switch does NOT bind pattern variables
    assert_eq!(interpret("Switch[42, x_, x + 1]").unwrap(), "1 + x");
  }
}

mod piecewise {
  use super::*;

  #[test]
  fn first_true() {
    assert_eq!(interpret("Piecewise[{{1, True}}]").unwrap(), "1");
  }

  #[test]
  fn second_true() {
    assert_eq!(
      interpret("Piecewise[{{1, False}, {2, True}}]").unwrap(),
      "2"
    );
  }

  #[test]
  fn default_value() {
    assert_eq!(
      interpret("Piecewise[{{1, False}, {2, False}}, 42]").unwrap(),
      "42"
    );
  }

  #[test]
  fn no_match_default_zero() {
    assert_eq!(interpret("Piecewise[{{1, False}}]").unwrap(), "0");
  }

  #[test]
  fn with_conditions() {
    clear_state();
    assert_eq!(
      interpret("x = 5; Piecewise[{{1, x < 0}, {2, x >= 0}}]").unwrap(),
      "2"
    );
  }

  #[test]
  fn prefix_apply() {
    // Piecewise @ {{...}} should work the same as Piecewise[{{...}}]
    assert_eq!(
      interpret("Piecewise @ {{1, True}, {2, False}}").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Piecewise @ {{1, False}, {2, True}}").unwrap(),
      "2"
    );
  }

  #[test]
  fn prefix_apply_with_conditions() {
    clear_state();
    assert_eq!(
      interpret("x = 3; Piecewise @ {{1, x < 0}, {2, x >= 0}}").unwrap(),
      "2"
    );
  }

  #[test]
  fn with_chained_inequality() {
    clear_state();
    assert_eq!(
      interpret("x = 0.5; Piecewise[{{1, 0 <= x < 1}, {2, 1 <= x < 2}}]")
        .unwrap(),
      "1"
    );
    assert_eq!(
      interpret("x = 1.5; Piecewise[{{1, 0 <= x < 1}, {2, 1 <= x < 2}}]")
        .unwrap(),
      "2"
    );
  }

  #[test]
  fn via_table_prefix_apply() {
    assert_eq!(
      interpret("With[{l = {1, 2, 1}}, Piecewise @ Table[{(-1)^i, Accumulate[Prepend[l, 0]][[i]] <= t < Accumulate[Prepend[l, 0]][[i + 1]]}, {i, 1, Length[l]}] /. t -> 0.5]").unwrap(),
      "-1"
    );
    assert_eq!(
      interpret("With[{l = {1, 2, 1}}, Piecewise @ Table[{(-1)^i, Accumulate[Prepend[l, 0]][[i]] <= t < Accumulate[Prepend[l, 0]][[i + 1]]}, {i, 1, Length[l]}] /. t -> 1.5]").unwrap(),
      "1"
    );
  }

  #[test]
  fn variable_holding_pairs_evaluates_to_inner_value() {
    // Regression: `Piecewise[x]` where `x` is bound to a literal list of
    // pairs erroneously errored out because the head check ran before the
    // arg was evaluated. With the eval-the-arg-first change, the variable
    // resolves to its bound List first.
    assert_eq!(
      interpret("x = {{1, True}, {2, False}}; Piecewise[x]").unwrap(),
      "1"
    );
  }
}

mod match_q {
  use super::*;

  #[test]
  fn head_matching() {
    assert_eq!(interpret("MatchQ[{1, 2, 3}, _List]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[42, _Integer]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[3.14, _Real]").unwrap(), "True");
    assert_eq!(interpret(r#"MatchQ["hello", _String]"#).unwrap(), "True");
  }

  #[test]
  fn head_mismatch() {
    assert_eq!(interpret("MatchQ[1, _String]").unwrap(), "False");
    assert_eq!(interpret("MatchQ[1, _List]").unwrap(), "False");
    assert_eq!(interpret(r#"MatchQ["x", _Integer]"#).unwrap(), "False");
  }

  #[test]
  fn blank_matches_anything() {
    assert_eq!(interpret("MatchQ[42, _]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[{1, 2}, _]").unwrap(), "True");
    assert_eq!(interpret(r#"MatchQ["x", _]"#).unwrap(), "True");
  }

  #[test]
  fn literal_matching() {
    assert_eq!(interpret("MatchQ[42, 42]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[42, 43]").unwrap(), "False");
    assert_eq!(interpret("MatchQ[x, x]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[x, y]").unwrap(), "False");
  }

  #[test]
  fn operator_form() {
    assert_eq!(interpret("MatchQ[_Integer][123]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[_String][123]").unwrap(), "False");
  }

  #[test]
  fn repeated_pattern_variable_must_match() {
    // Regression: matches_pattern_ast ignored Pattern names, so both `a_`
    // positions in {a_, b_, a_} would match independently.
    assert_eq!(
      interpret("MatchQ[{1, 2, 3}, {a_, b_, a_}]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("MatchQ[{1, 2, 1}, {a_, b_, a_}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn repeated_pattern_variable_in_function_args() {
    // Pattern variable `x_` used twice must match the same value
    assert_eq!(interpret("MatchQ[f[1, 1], f[x_, x_]]").unwrap(), "True");
    assert_eq!(interpret("MatchQ[f[1, 2], f[x_, x_]]").unwrap(), "False");
  }
}

mod replace_all_after_operators {
  use super::*;

  #[test]
  fn replace_all_after_plus() {
    assert_eq!(interpret("x + y /. x -> 1").unwrap(), "1 + y");
  }

  #[test]
  fn replace_all_after_times() {
    assert_eq!(interpret("x * y /. x -> 2").unwrap(), "2*y");
  }

  #[test]
  fn replace_all_after_power() {
    assert_eq!(interpret("x^2 + y /. x -> 3").unwrap(), "9 + y");
  }

  #[test]
  fn replace_all_multiple_operators() {
    assert_eq!(interpret("x + y + z /. {x -> 1, y -> 2}").unwrap(), "3 + z");
  }

  #[test]
  fn replace_all_times_multiple_vars() {
    assert_eq!(interpret("x * y * z /. {x -> 2, y -> 3}").unwrap(), "6*z");
  }

  #[test]
  fn replace_all_with_implicit_times() {
    assert_eq!(interpret("2 x + 3 y /. {x -> 1, y -> 2}").unwrap(), "8");
  }

  #[test]
  fn replace_repeated_after_plus() {
    assert_eq!(interpret("x + y //. x -> 1").unwrap(), "1 + y");
  }

  #[test]
  fn replace_repeated_after_times() {
    assert_eq!(interpret("x * y //. x -> 2").unwrap(), "2*y");
  }

  #[test]
  fn replace_all_after_comparison() {
    assert_eq!(interpret("x > y /. x -> 3").unwrap(), "3 > y");
  }

  #[test]
  fn replace_all_all_vars_replaced() {
    assert_eq!(interpret("x + y /. {x -> 10, y -> 20}").unwrap(), "30");
  }

  #[test]
  fn replace_all_list_of_rules_simultaneous() {
    // Rules should be applied simultaneously, not sequentially
    // 2->1 and 1->0 should NOT chain (2 becomes 1, not 0)
    assert_eq!(
      interpret("{1,1,2,2,2,2} /. {2 -> 1, 1 -> 0}").unwrap(),
      "{0, 0, 1, 1, 1, 1}"
    );
  }

  #[test]
  fn replace_all_list_of_rules_first_match_wins() {
    // x->y should match, then y->z should NOT apply to the result
    assert_eq!(interpret("x /. {x -> y, y -> z}").unwrap(), "y");
  }

  #[test]
  fn replace_all_list_of_rules_no_match() {
    // No rule matches, original expression returned
    assert_eq!(
      interpret("{3, 4, 5} /. {1 -> a, 2 -> b}").unwrap(),
      "{3, 4, 5}"
    );
  }

  #[test]
  fn replace_all_list_of_rules_partial_match() {
    // Only some elements match
    assert_eq!(
      interpret("{a, b, c} /. {a -> x, b -> y}").unwrap(),
      "{x, y, c}"
    );
  }

  #[test]
  fn replace_all_list_of_rules_swap() {
    // Swap a and b simultaneously
    assert_eq!(
      interpret("{a, b, a, b} /. {a -> b, b -> a}").unwrap(),
      "{b, a, b, a}"
    );
  }
}

/// A rule list of calls with a compound head (`u[i][s]`, the unknowns of an
/// NDSolve system substituted at every step of
/// TrackingTheFrankKamenetskiiProblem) is indexed like one of plain calls:
/// such a rule can only match another compound-head call — or the flat
/// `Derivative[n][f][x]` — and the rest is skipped without matching.
mod replace_all_compound_head_rules {
  use super::*;

  #[test]
  fn compound_head_rule_lists() {
    assert_eq!(
      interpret(
        "{u[1][s], u[2][s], u[1]'[s], f[x], u[1][t], g[u[1][s]]} /. \
         Thread[{u[1][s], u[2][s]} -> {10, 20}]"
      )
      .unwrap(),
      "{10, 20, Derivative[1][u[1]][s], f[x], u[1][t], g[10]}"
    );
    assert_eq!(
      interpret(
        "{u[1][s], u[2][s], f[x], h[1][2][s]} /. {u[i_][s] :> i, f[y_] :> y^2}"
      )
      .unwrap(),
      "{1, 2, x^2, h[1][2][s]}"
    );
    assert_eq!(
      interpret(
        "{u[1][s], Derivative[1][u[1]][s], Derivative[1][u][s]} /. \
         {Derivative[1][u[1]][s] -> d, u[1][s] -> a}"
      )
      .unwrap(),
      "{a, d, Derivative[1][u][s]}"
    );
  }
}

/// A rule whose pattern has a pattern head (`_[t]`, `x_[t]`) matches calls of
/// every head, so a rule list holding one must not skip nodes by head
/// (issue #3548: `u[t] /. {_[t] :> 0}` came back unchanged).
mod replace_all_pattern_head_rules {
  use super::*;

  #[test]
  fn pattern_head_in_rule_list() {
    assert_eq!(interpret("u[t] /. {_[t] :> 0}").unwrap(), "0");
    assert_eq!(interpret("a u[t] /. {x_[t] :> 0}").unwrap(), "0");
    assert_eq!(interpret("a u[t] /. {_[s_] :> 0}").unwrap(), "0");
    assert_eq!(interpret("u[t] /. {v[t] :> 1, _[t] :> 0}").unwrap(), "0");
    assert_eq!(interpret("u[1][t] /. {x_[1][t] :> 0}").unwrap(), "0");
  }

  #[test]
  fn pattern_head_through_dispatch_and_replace_repeated() {
    assert_eq!(interpret("u[t] /. Dispatch[{_[t] :> 0}]").unwrap(), "0");
    assert_eq!(interpret("u[t] //. {_[t] :> 0}").unwrap(), "0");
  }

  #[test]
  fn equilibrium_idiom() {
    assert_eq!(
      interpret("{f'[t], u[t]} /. {Derivative[_][_][t] :> 0, _[t] :> 0}")
        .unwrap(),
      "{0, 0}"
    );
    assert_eq!(
      interpret(
        "{0 == a u[t], 0 == -g + Cos[phi[t]] u1[t]/m} /. \
         {Derivative[_][_][t] :> 0, _[t] :> 0}"
      )
      .unwrap(),
      "{True, 0 == -g}"
    );
  }

  #[test]
  fn pattern_sequence_rule_in_list() {
    assert_eq!(
      interpret("f[x] /. {PatternSequence[f[x]] -> 1}").unwrap(),
      "1"
    );
  }
}

mod replace_all_derivative_heads {
  use super::*;

  // A derivative's head is a subexpression before the function in it: the
  // rule for u'' is tried before the rule for u.
  #[test]
  fn head_before_function() {
    assert_eq!(
      interpret("Derivative[2][u][x] /. {Derivative[2][u] -> g, u -> h}")
        .unwrap(),
      "g[x]"
    );
    assert_eq!(
      interpret("u''[x] + u'[x] + u[x] /. {u'' -> g, u' -> k, u -> h}")
        .unwrap(),
      "g[x] + h[x] + k[x]"
    );
    assert_eq!(
      interpret("Derivative[1, 0][f][x, y] /. {f -> g}").unwrap(),
      "Derivative[1, 0][g][x, y]"
    );
  }
}

mod replace_all_expression_rhs {
  use super::*;

  #[test]
  fn rule_delayed_with_division() {
    assert_eq!(
      interpret("{0, 0, 1, 1, 1, 1} /. {any_Integer :> any / 2}").unwrap(),
      "{0, 0, 1/2, 1/2, 1/2, 1/2}"
    );
  }

  #[test]
  fn rule_delayed_with_addition() {
    assert_eq!(
      interpret("{1, 2, 3} /. {x_ :> x + 10}").unwrap(),
      "{11, 12, 13}"
    );
  }

  #[test]
  fn rule_with_expression_rhs() {
    assert_eq!(
      interpret("{1, 2, 3} /. x_Integer -> x + 10").unwrap(),
      "{11, 12, 13}"
    );
  }

  #[test]
  fn rule_delayed_with_power() {
    assert_eq!(interpret("5 /. x_Integer :> x^2").unwrap(), "25");
  }
}

// A rule targeting an operator symbol rewrites the operator of a held infix
// expression, e.g. `Hold[a + b] /. Plus -> Times` → `Hold[a*b]`.
mod replace_all_held_operator_head {
  use super::*;

  #[test]
  fn plus_to_times() {
    assert_eq!(
      interpret("Hold[1 + 2] /. Plus -> Times").unwrap(),
      "Hold[1*2]"
    );
    assert_eq!(
      interpret("Hold[a + b + c] /. Plus -> Times").unwrap(),
      "Hold[a*b*c]"
    );
  }

  #[test]
  fn times_and_power_and_and() {
    assert_eq!(
      interpret("Hold[a*b] /. Times -> Plus").unwrap(),
      "Hold[a + b]"
    );
    assert_eq!(
      interpret("Hold[x^2] /. Power -> f").unwrap(),
      "Hold[f[x, 2]]"
    );
    assert_eq!(
      interpret("Hold[a && b] /. And -> Or").unwrap(),
      "Hold[a || b]"
    );
  }

  #[test]
  fn to_list_and_arbitrary_head() {
    // Replacing with List yields an actual list, not List[...].
    assert_eq!(
      interpret("Hold[1 + 2] /. Plus -> List").unwrap(),
      "Hold[{1, 2}]"
    );
    assert_eq!(
      interpret("Hold[a + b] /. Plus -> f").unwrap(),
      "Hold[f[a, b]]"
    );
  }

  // Operand replacement (not the head) still returns the infix form.
  #[test]
  fn operand_replacement_unaffected() {
    assert_eq!(interpret("Hold[a + b] /. a -> z").unwrap(), "Hold[z + b]");
  }
}

mod replace_all_head_constraint {
  use super::*;

  // A comparison is its call form to /.: rules reach its operands and its
  // head, with one rule as with a list of them.
  #[test]
  fn comparison_is_a_call() {
    assert_eq!(
      interpret("{x[s] == 1, y[s] < 2} /. f_Symbol[s] :> f").unwrap(),
      "{x == 1, y < 2}"
    );
    assert_eq!(
      interpret("{a == b} /. x_Symbol :> g[x]").unwrap(),
      "g[List][g[Equal][g[a], g[b]]]"
    );
    assert_eq!(
      interpret("{a < b <= c} /. x_Symbol :> g[x]").unwrap(),
      "g[List][g[Inequality][g[a], g[Less], g[b], g[LessEqual], g[c]]]"
    );
    assert_eq!(
      interpret("{a == b} /. {x_Symbol :> g[x], z -> 1}").unwrap(),
      "g[List][g[Equal][g[a], g[b]]]"
    );
    assert_eq!(
      interpret("Hold[a; x[s]] /. f_Symbol[s] :> f").unwrap(),
      "Hold[a; x]"
    );
  }

  #[test]
  fn integer_head_matches() {
    assert_eq!(
      interpret("{0, 0, 1, 1, 1, 1} /. {any_Integer :> any / 2}").unwrap(),
      "{0, 0, 1/2, 1/2, 1/2, 1/2}"
    );
  }

  #[test]
  fn integer_head_skips_non_integers() {
    assert_eq!(
      interpret(r#"{1, 2.5, "hello", x} /. a_Integer :> a + 100"#).unwrap(),
      "{101, 2.5, hello, x}"
    );
  }

  #[test]
  fn string_head_matches() {
    assert_eq!(
      interpret(r#"{1, "hi", "bye"} /. s_String :> StringLength[s]"#).unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn real_head_matches() {
    assert_eq!(
      interpret("{1, 2.5, 3.0} /. x_Real :> x * 10").unwrap(),
      "{1, 25., 30.}"
    );
  }

  #[test]
  fn head_no_match_returns_unchanged() {
    assert_eq!(
      interpret(r#""hello" /. x_Integer :> x^2"#).unwrap(),
      "hello"
    );
  }

  #[test]
  fn multiple_head_rules() {
    assert_eq!(
      interpret("{1, 2.5, 3} /. {a_Integer :> a + 100, b_Real :> b * 10}")
        .unwrap(),
      "{101, 25., 103}"
    );
  }
}

mod replace_all_conditional_multi_rules {
  use super::*;

  #[test]
  fn conditional_pattern_single_rule() {
    assert_eq!(interpret("27 /. n_ /; OddQ[n] :> 3 n + 1").unwrap(), "82");
  }

  #[test]
  fn conditional_pattern_multi_rules_scalar() {
    // Multi-rule ReplaceAll with conditional patterns on a scalar
    assert_eq!(
      interpret("6 /. {n_ /; EvenQ[n] :> n/2, n_ /; OddQ[n] :> 3 n + 1}")
        .unwrap(),
      "3"
    );
  }

  #[test]
  fn conditional_pattern_multi_rules_list() {
    assert_eq!(
      interpret("{27, 6} /. {n_ /; EvenQ[n] :> n/2, n_ /; OddQ[n] :> 3 n + 1}")
        .unwrap(),
      "{82, 3}"
    );
  }

  #[test]
  fn nested_list_multi_rules() {
    // Multi-rule ReplaceAll should recurse into nested lists
    assert_eq!(
      interpret("{C[1], {X, 4, Y, C[1]}} /. {X -> a, Y -> b}").unwrap(),
      "{C[1], {a, 4, b, C[1]}}"
    );
  }

  #[test]
  fn nested_list_swap() {
    assert_eq!(
      interpret("{{a, b}, {c, d}} /. {a -> 1, d -> 4}").unwrap(),
      "{{1, b}, {c, 4}}"
    );
  }

  // Regression: `expr /. rules-tree` should recurse into *every* level of
  // List in the rules argument, not just when each top-level element is a
  // flat rule list. Matches wolframscript's tree-of-rule-lists semantics.
  #[test]
  fn nested_rule_tree_three_levels() {
    assert_eq!(
      interpret("{a, b} /. {{{a->x, b->y}, {a->w, b->z}}, {a->u, b->v}}")
        .unwrap(),
      "{{{x, y}, {w, z}}, {u, v}}"
    );
  }

  #[test]
  fn nested_rule_tree_two_levels() {
    assert_eq!(
      interpret("{a, b} /. {{a->x, b->y}, {a->w, b->z}}").unwrap(),
      "{{x, y}, {w, z}}"
    );
  }
}

mod replace_all_variable_rhs {
  use super::*;

  #[test]
  fn variable_holding_rules() {
    clear_state();
    assert_eq!(
      interpret("r = {x -> 1, y -> 2}; {x, y, z} /. r").unwrap(),
      "{1, 2, z}"
    );
  }

  #[test]
  fn variable_holding_conditional_rules() {
    clear_state();
    assert_eq!(
      interpret("r = {x_ /; EvenQ[x] :> x/2}; Map[# /. r &, {4, 7}]").unwrap(),
      "{2, 7}"
    );
  }

  #[test]
  fn variable_in_anonymous_function() {
    clear_state();
    assert_eq!(
      interpret("r = {a -> b, b -> c}; Nest[# /. r &, a, 2]").unwrap(),
      "c"
    );
  }
}

mod replace_repeated {
  use super::*;

  #[test]
  fn untouched_comparison_is_a_fixed_point() {
    // A rule list leaves `x <= 2` alone; it used to come back as the call
    // `LessEqual[x, 2]`, which never compared equal to the comparison it
    // evaluates back to, so `//.` ran into its iteration limit.
    clear_state();
    assert_eq!(
      interpret(
        "dr = {False -> None, And[a_, b_] -> g[a, b]}; \
         (x <= 2 - y && x >= 1) //. dr"
      )
      .unwrap(),
      "g[x <= 2 - y, x >= 1]"
    );
    assert!(
      !woxi::get_captured_warnings()
        .iter()
        .any(|w| w.contains("rrlim"))
    );
  }

  #[test]
  fn replace_repeated_applies_multiple_times() {
    assert_eq!(interpret("f[f[f[f[2]]]] //. f[2] -> 2").unwrap(), "2");
  }

  #[test]
  fn replace_repeated_simple() {
    assert_eq!(interpret("f[f[2]] //. f[2] -> 2").unwrap(), "2");
  }

  // A list of rule lists (several solutions) gives one result per list
  // instead of rescanning the list of results forever.
  #[test]
  fn replace_repeated_with_several_rule_lists() {
    assert_eq!(
      interpret("{x, y} //. {{x -> 1, y -> 2}, {x -> 3, y -> 4}}").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
    assert_eq!(
      interpret("x //. {{x -> y, y -> 2}, {x -> 5}}").unwrap(),
      "{2, 5}"
    );
  }
}

mod replace_repeated_operator_form {
  use super::*;

  #[test]
  fn operator_form_works() {
    // ReplaceRepeated[rule][expr] should work like expr //. rule
    let result =
      interpret("ReplaceRepeated[f[2] -> 2][f[f[f[f[2]]]]]").unwrap();
    assert_eq!(result, "2");
  }

  #[test]
  fn infix_form_works() {
    let result = interpret("f[f[f[2]]] //. f[2] -> 2").unwrap();
    assert_eq!(result, "2");
  }
}

mod symbolic_equal {
  use super::*;

  #[test]
  fn numeric_equal() {
    assert_eq!(interpret("1 == 1").unwrap(), "True");
    assert_eq!(interpret("1 == 2").unwrap(), "False");
  }

  #[test]
  fn identical_symbols() {
    assert_eq!(interpret("x == x").unwrap(), "True");
  }

  #[test]
  fn reciprocal_product_equal() {
    // Power[Times[...], -1] should distribute and match 1/(...) form
    assert_eq!(interpret("1/(a*b) == (a*b)^-1").unwrap(), "True");
    assert_eq!(interpret("1/(x*y) == (x*y)^-1").unwrap(), "True");
    assert_eq!(
      interpret("1/(Sqrt[x]*(a + b*x)) == (Sqrt[x]*(a + b*x))^-1").unwrap(),
      "True"
    );
  }

  #[test]
  fn different_symbols_stay_symbolic() {
    assert_eq!(interpret("x == y").unwrap(), "x == y");
  }

  #[test]
  fn symbolic_expression_vs_number() {
    assert_eq!(interpret("x + 1 == 0").unwrap(), "1 + x == 0");
  }

  #[test]
  fn same_q_always_evaluates() {
    assert_eq!(interpret("x === x").unwrap(), "True");
    assert_eq!(interpret("x === y").unwrap(), "False");
  }

  #[test]
  fn unequal_symbolic() {
    assert_eq!(interpret("x != x").unwrap(), "False");
    assert_eq!(interpret("x != y").unwrap(), "x != y");
  }

  #[test]
  fn unsame_q_always_evaluates() {
    assert_eq!(interpret("x =!= x").unwrap(), "False");
    assert_eq!(interpret("x =!= y").unwrap(), "True");
  }

  // SameQ/UnsameQ compare deeply nested expressions without overflowing the
  // stack. Regression: comparing Nest[f, x, 5000] used to crash with a
  // stack overflow because the formatter (expr_to_string) was not stack-safe.
  // Machine reals inside an expression are identified up to one unit in the
  // last place, as top-level ones are; `===`, `=!=`, SameQ, UnsameQ and the
  // memoized-definition lookup share the one test.
  #[test]
  fn same_q_nested_machine_reals() {
    clear_state();
    assert_eq!(
      interpret(
        "g[{0.30000000000000004}] = 1; {g[{0.3}], {0.30000000000000004, x} === {0.3, x}, \
         {0.3, x} === {0.3, y}, f[x, 1.] === f[x, 1.0000000000000002], \
         {{1., 2}} === {{1.0000000000000002, 2}}, {1.} === {1.0000000000000004}, \
         {1} === {1.}, SameQ[{0.3}, {0.30000000000000004}], \
         UnsameQ[{0.3}, {0.30000000000000004}], 1. =!= 1.0000000000000002}"
      )
      .unwrap(),
      "{1, True, False, True, True, False, False, True, False, False}"
    );
  }

  // Thousands of memoized values with a machine-real argument: a new one
  // is matched against the others by spelling, not by SameQ on each.
  #[test]
  fn many_memoized_real_arguments() {
    clear_state();
    assert_eq!(
      interpret(
        "Do[h[{i, i + 1}, 0.85] = i, {i, 3000}]; {h[{7, 8}, 0.85], h[{7, 8}, 0.8500000000000001], h[{7, 8}, 0.9]}"
      )
      .unwrap(),
      "{7, 7, h[{7, 8}, 0.9]}"
    );
  }

  // Thousands of memoized values whose every argument holds machine reals
  // (a shared real polygon plus a distinct real point, as a Demonstration's
  // saved `f[poly, pt] = …` definitions are): each new one is told apart
  // from the stored ones by its reals, not by formatting every stored key.
  #[test]
  fn many_memoized_all_real_arguments() {
    clear_state();
    assert_eq!(
      interpret(
        "poly = N[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}]; \
         Do[k[poly, {i/10., 0.5}] = i, {i, 4000}]; \
         {Length[DownValues[k]], k[poly, {0.7000000000000001, 0.5}], \
          k[poly, {0.7, 0.5000000000000002}], k[poly + 1., {0.7, 0.5}]}"
      )
      .unwrap(),
      "{4000, 7, k[{{0., 0.}, {1., 0.}, {1., 1.}, {0., 1.}}, {0.7, 0.5000000000000002}], k[{{1., 1.}, {2., 1.}, {2., 2.}, {1., 2.}}, {0.7, 0.5}]}"
    );
  }

  #[test]
  fn same_q_deeply_nested_no_overflow() {
    // Depth 600 is comfortably past the old ~500-deep stack-overflow point
    // while staying cheap enough to run under the parallel test harness.
    assert_eq!(
      interpret("UnsameQ[Nest[f, x, 600], Nest[f, x, 601]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("SameQ[Nest[f, x, 600], Nest[f, x, 600]]").unwrap(),
      "True"
    );
  }

  // Rendering a deeply nested result — the plain script-mode display, FullForm,
  // and a ReplaceAll result — must not overflow the stack. Regression: the SVG
  // typesetting pre-pass and expr_to_input_form recursed unbounded.
  #[test]
  fn deeply_nested_render_no_overflow() {
    assert_eq!(interpret("Nest[f, x, 3]").unwrap(), "f[f[f[x]]]");
    // Depth 600 result renders as f[f[...f[x]...]]: each level is "f[" + "]"
    // (3 chars) plus the single "x".
    let out = interpret("Nest[f, x, 600]").unwrap();
    assert_eq!(out.len(), 600 * 3 + 1);
    assert!(out.starts_with("f[f[f["));
    // FullForm of a deep expression renders without overflow.
    let ff = interpret("FullForm[Nest[f, x, 600]]").unwrap();
    assert!(ff.contains("f[f["));
    // Stripping the outer f via ReplaceAll then rendering the result.
    let stripped =
      interpret("ReplaceAll[Nest[f, x, 600], f[a_] -> a]").unwrap();
    assert_eq!(stripped.len(), 599 * 3 + 1);
  }
}

mod solve {
  use super::*;

  // A factor of the denominator that machine arithmetic leaves only
  // approximately in the numerator is cancelled exactly, so no spurious
  // roots appear beside the removable pole.
  #[test]
  fn machine_rational_equation_has_no_roots_beside_the_pole() {
    assert_eq!(
      interpret(
        "Length[Solve[(0.5/(1 - x/3))/((2 + 0.5/(1 - x/3))^2 + 1.) == x/10, x]]"
      )
      .unwrap(),
      "3"
    );
    assert_eq!(
      interpret(
        "Round[10^6 x /. Solve[(0.5/(1 - x/3))/((2 + 0.5/(1 - x/3))^2 + 1.) \
         == x/10, x]]"
      )
      .unwrap(),
      "{840926, 3179537 - 770087*I, 3179537 + 770087*I}"
    );
  }

  // A repeated root of a machine-coefficient polynomial comes back as the
  // root itself, repeated, instead of a ring of points scattered around it.
  #[test]
  fn machine_polynomial_repeated_roots() {
    assert_eq!(
      interpret(
        "Round[10^8 {Re[z], Im[z]} /. \
         Solve[Expand[(z - 3.7)^5 (z^2 + 1)] == 0, z]]"
      )
      .unwrap(),
      "{{0, -100000000}, {0, 100000000}, {370000000, 0}, {370000000, 0}, \
       {370000000, 0}, {370000000, 0}, {370000000, 0}}"
    );
    assert_eq!(
      interpret(
        "Round[10^10 x /. Solve[Expand[(x - 1.1)^2 (x - 1.2)] == 0, x]]"
      )
      .unwrap(),
      "{11000000000, 11000000000, 12000000000}"
    );
    // Repeated complex roots of a real polynomial stay conjugate pairs.
    assert_eq!(
      interpret(
        "Round[10^8 x /. Solve[Expand[(x - 0.5)^3 (x^2 + x + 1)^2] == 0, x]]"
      )
      .unwrap(),
      "{-50000000 - 86602540*I, -50000000 - 86602540*I, \
       -50000000 + 86602540*I, -50000000 + 86602540*I, 50000000, 50000000, \
       50000000}"
    );
    // Roots of the derivatives keep the multiplicity of the shared factor.
    assert_eq!(
      interpret(
        "Table[Length[Union[Round[10^6 x /. Solve[D[Expand[(x - 2.5)^6 \
         (x^2 + 1)], {x, k}] == 0, x]]]], {k, 5}]"
      )
      .unwrap(),
      "{3, 3, 3, 3, 3}"
    );
  }

  // From multiplicity 6 on wolframscript leaves the copies scattered by
  // rounding (up to 0.13 away for the 9-fold root below) in an order that
  // varies with the multiplicity; Woxi still merges them (see
  // conformance_gaps.md, so this case is skip-listed in the verifier).
  #[test]
  fn machine_polynomial_high_multiplicity_roots_are_merged() {
    assert_eq!(
      interpret(
        "Round[10^8 {Re[z], Im[z]} /. \
         Solve[Expand[(z - 3.7)^9 (z^2 + 1)] == 0, z]]"
      )
      .unwrap(),
      "{{0, -100000000}, {0, 100000000}, {370000000, 0}, {370000000, 0}, \
       {370000000, 0}, {370000000, 0}, {370000000, 0}, {370000000, 0}, \
       {370000000, 0}, {370000000, 0}, {370000000, 0}}"
    );
    // Every copy of a 4-fold root next to a simple one is merged into it:
    // polishing a scattered copy used to carry it over to the simple root,
    // leaving three copies (with an imaginary residue) and the simple root
    // twice.
    assert_eq!(
      interpret(
        "Round[10^8 x /. Solve[Expand[(x - 1.1)^4 (x - 1.2)] == 0, x]]"
      )
      .unwrap(),
      "{110000000, 110000000, 110000000, 110000000, 120000000}"
    );
  }

  // The power sums of the roots are fixed by the coefficients, however a
  // repeated root's copies are placed, so a copy that is lost to a nearby
  // root shows up in them.
  #[test]
  fn machine_polynomial_repeated_root_power_sums() {
    assert_eq!(
      interpret(
        "Round[100 Table[Total[(x /. \
         Solve[Expand[(x - 1.1)^4 (x - 1.2)] == 0, x])^k], {k, 3}]]"
      )
      .unwrap(),
      "{560, 628, 705}"
    );
  }

  // Close but distinct roots are not merged.
  #[test]
  fn machine_polynomial_close_distinct_roots() {
    assert_eq!(
      interpret(
        "Round[10^6 x /. Solve[Expand[(x - 1)(x - 1.001)(x - 2)] == 0, x]]"
      )
      .unwrap(),
      "{1000000, 1001000, 2000000}"
    );
  }

  #[test]
  fn machine_quadratic_with_removable_pole() {
    assert_eq!(
      interpret("Solve[(x^2 - 1.)/(x - 1) == 3, x]").unwrap(),
      "{{x -> 2.}}"
    );
    assert_eq!(
      interpret("Solve[(x^2 - 1.)/(x - 1) == 2 x^2, x]").unwrap(),
      "{{x -> -0.5}, {x -> 1.}}"
    );
  }

  // The difference is brought over a common denominator with its common
  // factors cancelled, so a removable singularity is a solution; a root of
  // the cancelled denominator is none.
  #[test]
  fn exact_equation_with_removable_pole() {
    assert_eq!(
      interpret("Solve[(x^2 - 1)/(x - 1) == 3, x]").unwrap(),
      "{{x -> 2}}"
    );
    assert_eq!(
      interpret("Solve[(x^2 - 1)/(x - 1) == y, x]").unwrap(),
      "{{x -> -1 + y}}"
    );
    assert_eq!(
      interpret("Solve[(x^2 - 1)/(x - 1) == 2, x]").unwrap(),
      "{{x -> 1}}"
    );
    assert_eq!(
      interpret("Solve[(x^2 - 1)/(x - 1) == 2 x^2, x]").unwrap(),
      "{{x -> -1/2}, {x -> 1}}"
    );
    assert_eq!(
      interpret("Solve[(x^3 - 1)/(x - 1) == 3, x]").unwrap(),
      "{{x -> -2}, {x -> 1}}"
    );
    assert_eq!(
      interpret("Solve[(x^2 - x)/(x^2 - 1) == 1/2, x]").unwrap(),
      "{{x -> 1}}"
    );
    assert_eq!(interpret("Solve[x/(x - 1) == 1, x]").unwrap(), "{}");
    assert_eq!(interpret("Solve[1/x == 0, x]").unwrap(), "{}");
  }

  // A polynomial with arbitrary-precision coefficients is solved
  // numerically rather than factored over its exact rational image.
  #[test]
  fn arbitrary_precision_polynomial_of_high_degree() {
    assert_eq!(
      interpret(
        "sol = Solve[N[BernoulliB[20, z], 10] == 0, z]; \
         {Length[sol], Round[10^6 Max[Abs[BernoulliB[20, z] /. sol]]]}"
      )
      .unwrap(),
      "{20, 0}"
    );
  }

  // A mass balance: seven unknowns, all but one equation linear, one
  // bilinear term. The linear unknowns are substituted away first, so it
  // solves at once ("Evaporative Crystallization with Recycle").
  #[test]
  fn mostly_linear_system_with_a_bilinear_term() {
    assert_eq!(
      interpret(
        "Solve[{400 == m2 + m4 + m5, 60 == m4 + 33/100 m5, \
         340 == m2 + 67/100 m5, 60 + 33/100 mr == m1 xk1, \
         m2 == m1 (1 - xk1) - m3 (1 - 35/100), m1 == m2 + m3, \
         m3 35/100 == m4 + m5 33/100 + mr 33/100, m3 == m4 + m5 + mr, \
         m5 33/100 == 3}, {m1, m2, m3, m4, m5, mr, xk1}]"
      )
      .unwrap(),
      "{{m1 -> 49355/22, m2 -> 3673/11, m3 -> 3819/2, m4 -> 57, \
       m5 -> 100/11, mr -> 40555/22, xk1 -> 294063/987100}}"
    );
  }

  // An exponential with a positive constant base never vanishes, so it
  // drops out of `product == 0`.
  // A content the two terms share stays a factor of the root.
  #[test]
  fn quadratic_roots_keep_shared_content() {
    assert_eq!(
      interpret("Solve[x^2 + 6 x - 9 == 0, x]").unwrap(),
      "{{x -> 3*(-1 - Sqrt[2])}, {x -> 3*(-1 + Sqrt[2])}}"
    );
    assert_eq!(
      interpret("InputForm[Solve[16 x^2 + 270 x - 315 == 0, x]]").unwrap(),
      "InputForm[{{x -> (3*(-45 - Sqrt[2585]))/16}, {x -> (3*(-45 + Sqrt[2585]))/16}}]"
    );
    assert_eq!(
      interpret("Solve[x^2 + 6 x + 27 == 0, x]").unwrap(),
      "{{x -> 3*(-1 - I*Sqrt[2])}, {x -> 3*(-1 + I*Sqrt[2])}}"
    );
  }

  // An irreducible quartic in x^2 is solved in radicals, the roots with
  // real square roots first.
  #[test]
  fn biquadratic_in_radicals() {
    assert_eq!(
      interpret("Solve[x^4 - 10 x^2 + 1 == 0, x]").unwrap(),
      "{{x -> -Sqrt[5 - 2*Sqrt[6]]}, {x -> Sqrt[5 - 2*Sqrt[6]]}, \
{x -> -Sqrt[5 + 2*Sqrt[6]]}, {x -> Sqrt[5 + 2*Sqrt[6]]}}"
    );
    assert_eq!(
      interpret("InputForm[Solve[x^4 + 3 x^2 - 2 == 0, x]]").unwrap(),
      "InputForm[{{x -> -Sqrt[(-3 + Sqrt[17])/2]}, {x -> Sqrt[(-3 + Sqrt[17])/2]}, \
{x -> -I*Sqrt[(3 + Sqrt[17])/2]}, {x -> I*Sqrt[(3 + Sqrt[17])/2]}}]"
    );
    assert_eq!(
      interpret("InputForm[Solve[x^4 - 2 x^2 + 7 == 0, x]]").unwrap(),
      "InputForm[{{x -> -Sqrt[1 - I*Sqrt[6]]}, {x -> Sqrt[1 - I*Sqrt[6]]}, \
{x -> -Sqrt[1 + I*Sqrt[6]]}, {x -> Sqrt[1 + I*Sqrt[6]]}}]"
    );
    assert_eq!(
      interpret("InputForm[Solve[x^4 + a x^2 + b == 0, x]]").unwrap(),
      "InputForm[{{x -> -(Sqrt[-a - Sqrt[a^2 - 4*b]]/Sqrt[2])}, \
{x -> Sqrt[-a - Sqrt[a^2 - 4*b]]/Sqrt[2]}, {x -> -(Sqrt[-a + Sqrt[a^2 - 4*b]]/Sqrt[2])}, \
{x -> Sqrt[-a + Sqrt[a^2 - 4*b]]/Sqrt[2]}}]"
    );
  }

  // Radical equations with parameters: candidates the generic check
  // confirms are kept (with nongen when only some parameter values work),
  // the ones it refutes dropped.
  #[test]
  fn radical_equations_with_parameters() {
    clear_state();
    assert_eq!(
      interpret("Solve[Sqrt[x + a] + Sqrt[x - a] == 3, x]").unwrap(),
      "{{x -> (81 + 4*a^2)/36}}"
    );
    assert!(
      woxi::get_captured_warnings()
        .iter()
        .any(|w| w.starts_with("Solve::nongen"))
    );
    assert_eq!(
      interpret("Solve[Sqrt[(x-1)^2 + y^2] + Sqrt[(x+1)^2 + y^2] == 3, y]")
        .unwrap(),
      "{{y -> -1/6*(Sqrt[5]*Sqrt[9 - 4*x^2])}, {y -> (Sqrt[5]*Sqrt[9 - 4*x^2])/6}}"
    );
    assert_eq!(
      interpret("Solve[Sqrt[x^2 + 1] + Sqrt[x^2 + 4] == 3, x]").unwrap(),
      "{{x -> 0}}"
    );
  }

  // Undoing a square root with a symbolic other side keeps the candidates
  // that hold for some parameter values, with nongen — also the ones that
  // fail for positive values (`x == -Sqrt[4 - y^2]`).
  #[test]
  fn inverse_square_root_with_parameters() {
    clear_state();
    assert_eq!(
      interpret("Solve[x == -Sqrt[4 - y^2], y]").unwrap(),
      "{{y -> -Sqrt[4 - x^2]}, {y -> Sqrt[4 - x^2]}}"
    );
    assert!(
      woxi::get_captured_warnings()
        .iter()
        .any(|w| w.starts_with("Solve::nongen"))
    );
    clear_state();
    assert_eq!(interpret("Solve[x == Sqrt[y], y]").unwrap(), "{{y -> x^2}}");
    assert!(
      woxi::get_captured_warnings()
        .iter()
        .any(|w| w.starts_with("Solve::nongen"))
    );
  }

  // A system with a parameter: the solution is back-substituted and
  // simplified, branches that hold only for special parameter values are
  // no solutions, and an equation linear in one variable is solved first.
  #[test]
  fn parametric_system_back_substitution() {
    assert_eq!(
      interpret("Solve[{8 == p/a + p/b, 3 == p}, {b, p}]").unwrap(),
      "{{b -> (3*a)/(-3 + 8*a), p -> 3}}"
    );
    assert_eq!(
      interpret("Solve[{a TA == (b Pfi)^(2/7), c == d Pfi}, {TA, Pfi}]")
        .unwrap(),
      "{{TA -> ((b*c)/d)^(2/7)/a, Pfi -> c/d}}"
    );
    assert_eq!(
      interpret(
        "{TA, TB, Pfi} /. First[Solve[{8.314 == (22.4*Pfi)/TA + \
         (22.4*Pfi)/TB, 0.0036639754618530535*TA == \
         (0.009871668311944718*Pfi)^(2/7), 2269.12 == 44.8*Pfi}, \
         {TA, TB, Pfi}]] // Round"
      )
      .unwrap(),
      "{224, 349, 51}"
    );
  }

  // Roots nested in roots are eliminated through norms, outermost first.
  #[test]
  fn nested_radical_equations() {
    assert_eq!(
      interpret("Solve[Sqrt[1 + Sqrt[x]] + Sqrt[x] == 3, x]").unwrap(),
      "{{x -> (33 - 7*Sqrt[17])/2}}"
    );
    assert_eq!(
      interpret("Solve[Sqrt[1 - Sqrt[x]] + Sqrt[1 + Sqrt[x]] == 3/2, x]")
        .unwrap(),
      "{{x -> 63/64}}"
    );
    assert_eq!(
      interpret(
        "Solve[Sqrt[x^2 + (Sqrt[1 - x^2] - 1)^2] + \
         Sqrt[x^2 + (Sqrt[1 - x^2] + 1)^2] == 3, x]"
      )
      .unwrap(),
      "{{x -> -5/4}, {x -> 5/4}}"
    );
  }

  // Two ellipses through their foci: the elimination substitutes one
  // radical solution into the other equation, without a nongen warning.
  #[test]
  fn radical_system() {
    clear_state();
    assert_eq!(
      interpret(
        "Solve[{Sqrt[(x - 1)^2 + y^2] + Sqrt[(x + 1)^2 + y^2] == 3, \
         Sqrt[x^2 + (y - 1)^2] + Sqrt[x^2 + (y + 1)^2] == 3}, {x, y}]"
      )
      .unwrap(),
      "{{x -> (-3*Sqrt[5/14])/2, y -> (-3*Sqrt[5/14])/2}, \
{x -> (3*Sqrt[5/14])/2, y -> (-3*Sqrt[5/14])/2}, \
{x -> (-3*Sqrt[5/14])/2, y -> (3*Sqrt[5/14])/2}, \
{x -> (3*Sqrt[5/14])/2, y -> (3*Sqrt[5/14])/2}}"
    );
    assert_eq!(woxi::get_captured_warnings(), Vec::<String>::new());
  }

  // Machine radicals the exact elimination cannot handle are searched
  // numerically.
  #[test]
  fn nsolve_radical_system_with_machine_numbers() {
    clear_state();
    assert_eq!(
      interpret(
        "s = NSolve[{11.464832350802919 == Sqrt[x^2 + (y - 3.5)^2] + \
         Sqrt[(x + 5.)^2 + (y + 5.)^2], 12.476647545814785 == \
         Sqrt[(x - 6.)^2 + (y + 4.)^2] + Sqrt[(x + 5.)^2 + (y + 5.)^2]}, \
         {x, y}]; Round[{x, y} /. s, 0.001]"
      )
      .unwrap(),
      // wolframscript's order: the root farther from zero first.
      "{{-5.557, -5.59}, {0.365, -1.6}}"
    );
  }

  #[test]
  fn nonvanishing_exponential_factors() {
    assert_eq!(interpret("Solve[E^x == 0, x]").unwrap(), "{}");
    assert_eq!(
      interpret("Solve[E^(1 - x) x (2 - x) == 0, x]").unwrap(),
      "{{x -> 0}, {x -> 2}}"
    );
    assert_eq!(
      interpret("Solve[2^x (x - 1) == 0, x]").unwrap(),
      "{{x -> 1}}"
    );
    assert_eq!(
      interpret("Solve[D[x^2 E^(1 - x), x] == 0, x]").unwrap(),
      "{{x -> 0}, {x -> 2}}"
    );
    assert_eq!(
      interpret("Solve[D[x^2 E^(1 - x/3), {x, 2}] == 0, x]").unwrap(),
      "{{x -> 3*(2 - Sqrt[2])}, {x -> 3*(2 + Sqrt[2])}}"
    );
  }

  // Unknowns written as curried calls, as method-of-lines code names its
  // grid values.
  #[test]
  fn curried_call_unknowns() {
    assert_eq!(
      interpret("Solve[{c[1][t] == 0, c[35][t] == 1}, {c[1][t], c[35][t]}]")
        .unwrap(),
      "{{c[1][t] -> 0, c[35][t] -> 1}}"
    );
    assert_eq!(
      interpret("Solve[c[1][t]^2 == 4, c[1][t]]").unwrap(),
      "{{c[1][t] -> -2}, {c[1][t] -> 2}}"
    );
    assert_eq!(
      interpret("Solve[{a + c[1][t] == 3, c[1][t] - a == 1}, {a, c[1][t]}]")
        .unwrap(),
      "{{a -> 1, c[1][t] -> 2}}"
    );
  }

  // Radical equation whose coefficients are exact trigonometric values: both
  // roots must satisfy the original equation.
  #[test]
  fn radical_equation_with_exact_trig_coefficients() {
    assert_eq!(
      interpret(
        "f = Sqrt[(r Cos[9 Pi/10] - 3/10)^2 + (r Sin[9 Pi/10] - 6/5)^2]; \
         Round[10^6 (f /. Solve[f == 4, r])]"
      )
      .unwrap(),
      "{4000000, 4000000}"
    );
  }

  #[test]
  fn linear_equation() {
    assert_eq!(interpret("Solve[x - 5 == 0, x]").unwrap(), "{{x -> 5}}");
    assert_eq!(interpret("Solve[2*x + 6 == 0, x]").unwrap(), "{{x -> -3}}");
    assert_eq!(interpret("Solve[3*x + 9 == 0, x]").unwrap(), "{{x -> -3}}");
  }

  // A vector equation threads element-wise over equal-length lists, so a
  // line–line intersection written as `r1 + t e1 == r2 + u e2` is solved
  // as the two scalar equations. Regression test for the
  // `intersection2lines` helper in Demonstration notebooks.
  #[test]
  fn vector_equation_threads_over_lists() {
    assert_eq!(
      interpret("Solve[{1 + 2 t, 3 - t} == {4 + u, 5 u}, {t, u}]").unwrap(),
      "{{t -> 18/11, u -> 3/11}}"
    );
    assert_eq!(
      interpret(
        "First[({0, 0} + t {1, 1}) /. \
         Solve[{0, 0} + t {1, 1} == {0, 2} + u {1, -1}, {t, u}]]"
      )
      .unwrap(),
      "{1, 1}"
    );
  }

  // Threading also applies to list equations inside an equation list, and
  // to the one-argument form's variable auto-detection.
  #[test]
  fn vector_equation_inside_equation_list() {
    assert_eq!(
      interpret("Solve[{{x, y} == {2, 4}, x + y == 6}, {x, y}]").unwrap(),
      "{{x -> 2, y -> 4}}"
    );
    assert_eq!(
      interpret("Solve[{x, y} == {1, 2}]").unwrap(),
      "{{x -> 1, y -> 2}}"
    );
  }

  // A two-variable system whose coefficients are opaque — here an
  // unevaluated `{}[[1]]`/`{}[[2]]` Part-on-empty-list, but a `f[1]` or a
  // `q[[1]]` behaves the same — is solved for the unknowns with those
  // coefficients carried along, exactly as it would be with plain symbols
  // in their place: `{{x -> {}[[1]], y -> {}[[2]]}}`. Three things had to
  // hold for that:
  //
  //   * a `Part` counts as constant with respect to a variable
  //     (`is_constant_wrt`), or the linear-system path refuses the system;
  //   * `Simplify` can cancel a quotient whose "variables" are opaque
  //     subexpressions, or the answer comes back as the uncanceled
  //     quotients Gaussian elimination produced;
  //   * the elimination fallback must not recurse into itself — it used to
  //     re-spell the equation list as a conjunction and retry `Solve`,
  //     whose own And-to-List pre-pass folded it straight back into the
  //     identical equation list, hanging and eventually crashing.
  //
  // Found via a random Wolfram Demonstrations Project notebook
  // (independently constructed here, not copied from it) whose Manipulate
  // solved an equivalent two-equation system for two draggable points'
  // coordinates.
  #[test]
  fn multi_var_system_with_opaque_coefficients_is_solved() {
    for coefficients in ["{}[[1]], {}[[2]]", "q[[1]], q[[2]]", "f[1], f[2]"] {
      let (a, b) = coefficients.split_once(", ").unwrap();
      assert_eq!(
        interpret(&format!(
          "Solve[{{(-1 + y)*(-1 + {a}) == (-1 + x)*(-1 + {b}), \
           (1 + y)*(1 + {a}) == (1 + x)*(1 + {b})}}, {{x, y}}]"
        ))
        .unwrap(),
        format!("{{{{x -> {a}, y -> {b}}}}}"),
        "coefficients {coefficients}"
      );
    }
  }

  // Generalized variables: an applied function `y[x]` is a valid unknown and
  // is solved for as a whole, matching wolframscript.
  #[test]
  fn generalized_variable_linear() {
    assert_eq!(
      interpret("Solve[y[x] + 2 == 5, y[x]]").unwrap(),
      "{{y[x] -> 3}}"
    );
    assert_eq!(
      interpret("Solve[2 y[x] == x, y[x]]").unwrap(),
      "{{y[x] -> x/2}}"
    );
  }

  #[test]
  fn generalized_variable_quadratic() {
    assert_eq!(
      interpret("Solve[y[x]^2 == 4, y[x]]").unwrap(),
      "{{y[x] -> -2}, {y[x] -> 2}}"
    );
    assert_eq!(
      interpret("Solve[a[t]^2 == 9, a[t]]").unwrap(),
      "{{a[t] -> -3}, {a[t] -> 3}}"
    );
  }

  #[test]
  fn generalized_variable_system() {
    assert_eq!(
      interpret("Solve[{y[x] + z[x] == 1, y[x] - z[x] == 3}, {y[x], z[x]}]")
        .unwrap(),
      "{{y[x] -> 2, z[x] -> -1}}"
    );
  }

  // A Laurent equation (negative powers only) must not overflow / panic when
  // computing the polynomial degree; x^-2 == -1 solves to x = +/-I.
  #[test]
  fn negative_power_equation() {
    assert_eq!(
      interpret("Solve[x^-2 + 1 == 0, x]").unwrap(),
      "{{x -> -I}, {x -> I}}"
    );
  }

  #[test]
  fn quadratic_integer_roots() {
    assert_eq!(
      interpret("Solve[x^2 + 3x - 10 == 0, x]").unwrap(),
      "{{x -> -5}, {x -> 2}}"
    );
  }

  // A list of equations with a bare-symbol variable is a valid system:
  // Solve[{x == 1, x == 2}, x] behaves like Solve[..., {x}], not a
  // Solve::naqs error. Previously it fell through to the single-equation
  // path and stayed unevaluated with a bogus message.
  #[test]
  fn list_equations_with_bare_variable() {
    // Inconsistent system → no solutions.
    assert_eq!(interpret("Solve[{x == 1, x == 2}, x]").unwrap(), "{}");
    // Redundant consistent system → the solution.
    assert_eq!(
      interpret("Solve[{x == 1, x == 1}, x]").unwrap(),
      "{{x -> 1}}"
    );
    // A single equation in a list still enumerates its roots.
    assert_eq!(
      interpret("Solve[{x^2 == 1}, x]").unwrap(),
      "{{x -> -1}, {x -> 1}}"
    );
    // An inequality constraint alongside the equation is honored.
    assert_eq!(
      interpret("Solve[{x^2 == 1, x > 0}, x]").unwrap(),
      "{{x -> 1}}"
    );
    // The And form is flattened to the same list system.
    assert_eq!(interpret("Solve[x == 1 && x == 2, x]").unwrap(), "{}");
  }

  #[test]
  fn one_argument_auto_detects_variable() {
    // Single-variable: the variable is inferred from the equation.
    assert_eq!(interpret("Solve[2 x == 6]").unwrap(), "{{x -> 3}}");
    assert_eq!(
      interpret("Solve[x^2 - 5 x + 6 == 0]").unwrap(),
      "{{x -> 2}, {x -> 3}}"
    );
    // Determined system: solve for all variables.
    assert_eq!(
      interpret("Solve[{x + y == 3, x - y == 1}]").unwrap(),
      "{{x -> 2, y -> 1}}"
    );
    // A trivially-true condition yields the empty solution {{}}.
    assert_eq!(interpret("Solve[x == x]").unwrap(), "{{}}");
  }

  #[test]
  fn one_argument_underdetermined_solves_for_last_variables() {
    // An underdetermined system is solved for its last variables (in
    // canonical order), the earlier ones staying free parameters. No
    // `svars` message: no variables were asked for.
    assert_eq!(interpret("Solve[x + y == 3]").unwrap(), "{{y -> 3 - x}}");
    assert_eq!(
      woxi::get_captured_messages_raw(),
      [] as [std::string::String; 0]
    );
    assert_eq!(
      interpret("Solve[{x + y == 2, x - y == z}]").unwrap(),
      "{{y -> 2 - x, z -> -2 + 2*x}}"
    );
    assert_eq!(
      interpret("Solve[{y + z == 1, y + z + x == 2}]").unwrap(),
      "{{x -> 1, z -> 1 - y}}"
    );
    // Nonlinear: a clean linear unknown first, then the lowest degree,
    // then the later variable.
    assert_eq!(
      interpret("Solve[x + y^2 == 2]").unwrap(),
      "{{x -> 2 - y^2}}"
    );
    assert_eq!(interpret("Solve[a*x + b == 0]").unwrap(), "{{b -> -(a*x)}}");
    assert_eq!(interpret("Solve[x*y == 1]").unwrap(), "{{y -> x^(-1)}}");
    assert_eq!(
      interpret("Solve[x^2 - y^3 == 1]").unwrap(),
      "{{x -> -Sqrt[1 + y^3]}, {x -> Sqrt[1 + y^3]}}"
    );
    // Rules come out in canonical variable order, not appearance order.
    assert_eq!(
      interpret("Solve[{y == 1, x == 2}]").unwrap(),
      "{{x -> 2, y -> 1}}"
    );
    // A conjunction counts as several equations.
    assert_eq!(
      interpret("Solve[x^2 + y^2 == 1 && x == y]").unwrap(),
      "{{x -> -(1/Sqrt[2]), y -> -(1/Sqrt[2])}, {x -> 1/Sqrt[2], y -> 1/Sqrt[2]}}"
    );
  }

  #[test]
  fn explicit_underdetermined_solves_for_last_variables() {
    // With an explicit variable list the same choice is made, and `svars`
    // reports that some of the requested variables stay free.
    assert_eq!(
      interpret("Solve[x + y == 2, {x, y}]").unwrap(),
      "{{y -> 2 - x}}"
    );
    assert_eq!(
      woxi::get_captured_messages_raw(),
      vec![
        "Solve::svars: Equations may not give solutions for all \"solve\" variables."
      ]
    );
    assert_eq!(
      interpret("Quiet[Solve[x + 2*y == 3, {x, y}]]").unwrap(),
      "{{y -> 3/2 - x/2}}"
    );
    assert_eq!(
      interpret("Quiet[Solve[x + 2*y == 3, {y, x}]]").unwrap(),
      "{{x -> 3 - 2*y}}"
    );
    assert_eq!(
      interpret("Quiet[Solve[a*x + b*y + c*z == d, {x, y, z}]]").unwrap(),
      "{{z -> d/c - (a*x)/c - (b*y)/c}}"
    );
    assert_eq!(
      interpret(
        "Quiet[Solve[{2 x + y + 2*z == 2, x - y + 3 z == 1}, {x, y, z}]]"
      )
      .unwrap(),
      "{{y -> 4/5 - (4*x)/5, z -> 3/5 - (3*x)/5}}"
    );
    assert_eq!(
      interpret("Quiet[Solve[x^2 + y^2 == 1, {x, y}]]").unwrap(),
      "{{y -> -Sqrt[1 - x^2]}, {y -> Sqrt[1 - x^2]}}"
    );
    // A requested variable no equation mentions is never the one solved for.
    assert_eq!(
      interpret("Quiet[Solve[x^2 == 4, {x, z}]]").unwrap(),
      "{{x -> -2}, {x -> 2}}"
    );
  }

  #[test]
  fn nsolve_large_dense_machine_linear_system() {
    // A 16x16 system of machine numbers must be solved by pivoting; the
    // first-nonzero pivot lost the solution to rounding noise.
    assert_eq!(
      interpret(
        "SeedRandom[1]; n = 16; v = Table[Subscript[z, i], {i, n}]; \
         M = RandomReal[{-1, 1}, {n, n}]; b = RandomReal[{-1, 1}, n]; \
         s = NSolve[Thread[M . v == b], v]; \
         {Length[s], Max[Abs[M . (v /. s[[1]]) - b]] < 10^-9}"
      )
      .unwrap(),
      "{1, True}"
    );
  }

  #[test]
  fn nsolve_quadratic_system_with_large_canceling_terms() {
    // The eliminant's terms are ~1e15 while its value at a root is O(1), so
    // the residual check must weigh the canceled terms, not the sum.
    clear_state();
    assert_eq!(
      interpret(
        "s = NSolve[{100 (a^2 + b^2 + a b) == 157.5, \
         100 (b^2 + c^2 + b c) == 314., \
         100 (c^2 + a^2 + c a) == 204.5}, {a, b, c}]; \
         {Length[s], Max[Abs[{a^2 + b^2 + a b - 1.575, b^2 + c^2 + b c - 3.14, \
         c^2 + a^2 + c a - 2.045} /. s]] < 10^-9}"
      )
      .unwrap(),
      "{4, True}"
    );
  }

  #[test]
  fn nsolve_radical_system_finds_every_equilibrium() {
    // Equations with fractional powers leave Solve with a lone `y -> 0`
    // branch; NSolve completes it numerically. The restricted three-body
    // problem has three collinear points and the triangular pair.
    assert_eq!(
      interpret(
        "mu = 0.1; s = NSolve[{-x == -((1 - mu) (x + mu)/Sqrt[(x + mu)^2 + \
y^2]^3) + (-mu) (x - 1 + mu)/Sqrt[(x - 1 + mu)^2 + y^2]^3, \
-y == (-((1 - mu)/Sqrt[(x + mu)^2 + y^2]^3 - (-mu)/Sqrt[(x - 1 + mu)^2 + \
y^2]^3)) y}, {x, y}]; \
{Length[s], Sort[Round[{x, y} /. s, 0.001]]}"
      )
      .unwrap(),
      "{5, {{-1.042, 0.}, {0.4, -0.866}, {0.4, 0.866}, {0.609, 0.}, {1.26, 0.}}}"
    );
  }

  #[test]
  fn nsolve_radical_system_orders_by_radicals_descending() {
    // Regression: the equilibria of a system with radicals were listed
    // descending by the first variable, so `Last` picked the outermost
    // point. Each radical counts as an unknown ahead of the variables: the
    // solutions run descending by the radicals' values, which puts the
    // point between the two centers (nearest to both) last, and rounding
    // noise in a coordinate does not reorder the symmetric pair.
    for mu in ["0.1", "0.0123001", "0.03"] {
      clear_state();
      assert_eq!(
        interpret(&format!(
          "mu = {mu}; s = {{x, y}} /. NSolve[{{-x == -((1 - mu) (x + mu)/Sqrt[(x + mu)^2 + \
y^2]^3) + (-mu) (x - 1 + mu)/Sqrt[(x - 1 + mu)^2 + y^2]^3, \
-y == (-((1 - mu)/Sqrt[(x + mu)^2 + y^2]^3 - (-mu)/Sqrt[(x - 1 + mu)^2 + \
y^2]^3)) y}}, {{x, y}}]; \
d = Norm[# - {{1 - mu, 0}}] & /@ s; \
{{Length[s], OrderedQ[Reverse[Round[d, 10.^-6]]], \
-mu < s[[-1, 1]] < 1 - mu, Abs[s[[-1, 2]]] < 10^-9, \
Sign[Round[s[[All, 2]], 0.001]]}}"
        ))
        .unwrap(),
        "{5, True, True, True, {0, 1, -1, 0, 0}}"
      );
    }
  }

  #[test]
  fn nsolve_underdetermined_linear_solves_for_first_variables() {
    // NSolve, unlike Solve, solves a linear underdetermined system for its
    // first variables and reports no `svars`.
    assert_eq!(
      interpret("NSolve[{x + y + z == 2, x - y == 1}, {x, y, z}]").unwrap(),
      "{{x -> 1.5 - 0.5*z, y -> 0.5 - 0.5*z}}"
    );
    assert_eq!(
      woxi::get_captured_messages_raw(),
      [] as [std::string::String; 0]
    );
    assert_eq!(
      interpret("NSolve[x + y == 2, Reals]").unwrap(),
      "{{x -> 2. - 1.*y}}"
    );
  }

  #[test]
  fn nsolve_polynomial_with_complex_coefficients() {
    // Every root of a polynomial with non-real coefficients is found, and
    // each one satisfies the equation.
    assert_eq!(
      interpret("Length[NSolve[x^7 + (0.5 + 0.5*I)*x/1.3 + 1 == 0, x]]")
        .unwrap(),
      "7"
    );
    assert_eq!(
      interpret(
        "r = NSolve[x^5 + (1 - 2*I)*x^2 + 3 == 0, x]; \
         Max[Abs[(x^5 + (1 - 2*I)*x^2 + 3) /. r]] < 10^-10"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn nsolve_coefficient_with_inexact_zero_imaginary_part() {
    // `c + 0.*I` is a complex coefficient, not a real one; the polynomial
    // is still solved, for every degree.
    assert_eq!(
      interpret(
        "r = NSolve[x^8 + 3.*x^4 + (-4. + 0.*I) == 0, x]; \
         {Length[r], Max[Abs[(x^8 + 3.*x^4 - 4.) /. r]] < 10^-9}"
      )
      .unwrap(),
      "{8, True}"
    );
    assert_eq!(
      interpret(
        "r = NSolve[x^3 + (2. + 0.*I)*x - 5. == 0, x]; \
         {Length[r], Max[Abs[(x^3 + 2.*x - 5.) /. r]] < 10^-9}"
      )
      .unwrap(),
      "{3, True}"
    );
  }

  #[test]
  fn quadratic_symmetric() {
    assert_eq!(
      interpret("Solve[x^2 - 4 == 0, x]").unwrap(),
      "{{x -> -2}, {x -> 2}}"
    );
  }

  #[test]
  fn quadratic_with_leading_coeff() {
    assert_eq!(
      interpret("Solve[2*x^2 - 8 == 0, x]").unwrap(),
      "{{x -> -2}, {x -> 2}}"
    );
  }

  #[test]
  fn quadratic_repeated_root() {
    assert_eq!(
      interpret("Solve[x^2 + 2*x + 1 == 0, x]").unwrap(),
      "{{x -> -1}, {x -> -1}}"
    );
  }

  #[test]
  fn quadratic_complex_roots() {
    assert_eq!(
      interpret("Solve[x^2 + 1 == 0, x]").unwrap(),
      "{{x -> -I}, {x -> I}}"
    );
  }

  #[test]
  fn quadratic_irrational_roots() {
    assert_eq!(
      interpret("Solve[x^2 - 5 == 0, x]").unwrap(),
      "{{x -> -Sqrt[5]}, {x -> Sqrt[5]}}"
    );
  }

  #[test]
  fn quadratic_golden_ratio() {
    assert_eq!(
      interpret("Solve[x^2 + x - 1 == 0, x]").unwrap(),
      "{{x -> (-1 - Sqrt[5])/2}, {x -> (-1 + Sqrt[5])/2}}"
    );
  }

  #[test]
  fn denominator_of_rational_function_roots() {
    // Solve[Denominator[f[x]] == 0, x] for f[x] = 4x/(x^2 + 3x + 5).
    // Matches wolframscript; mathics docstring displays as "-3/2 +/- I/2 Sqrt[11]".
    assert_eq!(
      interpret(
        "f[x_] := 4 x / (x^2 + 3 x + 5); Solve[Denominator[f[x]] == 0, x]"
      )
      .unwrap(),
      "{{x -> (-3 - I*Sqrt[11])/2}, {x -> (-3 + I*Sqrt[11])/2}}"
    );
  }

  #[test]
  fn quadratic_general() {
    assert_eq!(
      interpret("Solve[x^2 - 2*x - 3 == 0, x]").unwrap(),
      "{{x -> -1}, {x -> 3}}"
    );
  }

  #[test]
  fn trivial_x_equals_zero() {
    assert_eq!(interpret("Solve[x == 0, x]").unwrap(), "{{x -> 0}}");
  }

  #[test]
  fn tautology() {
    assert_eq!(interpret("Solve[x == x, x]").unwrap(), "{{}}");
  }

  // An equation that only holds identically after simplification (a
  // Pythagorean identity) constrains nothing either.
  #[test]
  fn trigonometric_identity() {
    for code in [
      "Solve[Cos[t]^2 + Sin[t]^2 == 1, t]",
      "Solve[4 Cos[t]^2 + 4 Sin[t]^2 == 4, t, Reals]",
      "Solve[(a Cos[t])^2 + (a Sin[t])^2 == a^2, t, Reals, WorkingPrecision -> 10]",
      "Solve[(0. - 2.5 Cos[t])^2 + (0. - 2.5 Sin[t])^2 == 2.5^2, t, Reals]",
    ] {
      assert_eq!(interpret(code).unwrap(), "{{}}", "{code}");
    }
  }

  // An equation whose sides differ by a nonzero constant after
  // simplification has no solution.
  #[test]
  fn trigonometric_contradiction() {
    for code in [
      "Solve[Cos[t]^2 + Sin[t]^2 == 2, t]",
      "Solve[Cos[t]^2 + Sin[t]^2 == Sqrt[2], t, Reals]",
    ] {
      assert_eq!(interpret(code).unwrap(), "{}", "{code}");
    }
  }

  // An unsolved Solve keeps its WorkingPrecision option.
  #[test]
  fn unsolved_keeps_working_precision() {
    assert_eq!(
      interpret("Solve[3^x + 5^x == 8 x, x, WorkingPrecision -> 10]").unwrap(),
      "Solve[3^x + 5^x == 8*x, x, WorkingPrecision -> 10]"
    );
  }

  #[test]
  fn contradiction() {
    assert_eq!(interpret("Solve[2 == 3, x]").unwrap(), "{}");
  }

  #[test]
  fn rational_solution() {
    assert_eq!(interpret("Solve[2*x - 1 == 0, x]").unwrap(), "{{x -> 1/2}}");
  }

  #[test]
  fn constant_variable_rejected() {
    assert_eq!(
      interpret("Solve[x + E == 0, E]").unwrap(),
      "Solve[E + x == 0, E]"
    );
  }

  #[test]
  fn fractional_power_equation() {
    // Physics: find extrema of E-field on axis of ring charge
    // Common constant factors (2*k*q) are factored out before the quadratic formula
    assert_eq!(
      interpret(
        "Solve[(2*k*q*(a^2 + x^2)^(3/2) - 6*k*q*x^2*(a^2 + x^2)^(1/2))/(a^2 + x^2)^3 == 0, x]"
      )
      .unwrap(),
      "{{x -> -(a/Sqrt[2])}, {x -> a/Sqrt[2]}}"
    );
  }

  #[test]
  fn symbolic_quadratic_simple() {
    assert_eq!(
      interpret("Solve[a^2 - 2*x^2 == 0, x]").unwrap(),
      "{{x -> -(a/Sqrt[2])}, {x -> a/Sqrt[2]}}"
    );
  }

  #[test]
  fn symbolic_quadratic_general() {
    assert_eq!(
      interpret("Solve[a*x^2 + b*x + c == 0, x]").unwrap(),
      "{{x -> (-b - Sqrt[b^2 - 4*a*c])/(2*a)}, {x -> (-b + Sqrt[b^2 - 4*a*c])/(2*a)}}"
    );
  }

  /// The `4 a c` product is distributed over a sum coefficient, so its
  /// constants combine with `b^2` in the discriminant; `b^2` itself keeps
  /// its power.
  #[test]
  fn symbolic_quadratic_distributes_four_ac() {
    assert_eq!(
      interpret("Solve[x^2 - x + c + d == 0, x]").unwrap(),
      "{{x -> (1 - Sqrt[1 - 4*c - 4*d])/2}, {x -> (1 + Sqrt[1 - 4*c - 4*d])/2}}"
    );
    assert_eq!(
      interpret("Solve[x^2 + b x + 2 (c + d) == 0, x]").unwrap(),
      "{{x -> (-b - Sqrt[b^2 - 8*c - 8*d])/2}, {x -> (-b + Sqrt[b^2 - 8*c - 8*d])/2}}"
    );
    assert_eq!(
      interpret("Solve[x^2 + (a + 1) x + c == 0, x]").unwrap(),
      "{{x -> (-1 - a - Sqrt[1 + 2*a + a^2 - 4*c])/2}, {x -> (-1 - a + Sqrt[1 + 2*a + a^2 - 4*c])/2}}"
    );
    // The discriminant is expanded unless that adds more than four leaves.
    assert_eq!(
      interpret("Solve[x^2 + (a + b) x + c == 0, x]").unwrap(),
      "{{x -> (-a - b - Sqrt[(a + b)^2 - 4*c])/2}, {x -> (-a - b + Sqrt[(a + b)^2 - 4*c])/2}}"
    );
    assert_eq!(
      interpret("Solve[x^2 + (a - b) x + c == 0, x]").unwrap(),
      "{{x -> (-a + b - Sqrt[a^2 - 2*a*b + b^2 - 4*c])/2}, {x -> (-a + b + Sqrt[a^2 - 2*a*b + b^2 - 4*c])/2}}"
    );
    assert_eq!(
      interpret("Solve[x^2 + (a + a^2) x + c == 0, x]").unwrap(),
      "{{x -> (-a - a^2 - Sqrt[a^2 + 2*a^3 + a^4 - 4*c])/2}, {x -> (-a - a^2 + Sqrt[a^2 + 2*a^3 + a^4 - 4*c])/2}}"
    );
    assert_eq!(
      interpret("Solve[x (1 - x) (x - 1/4) == 1/2 e x, x]").unwrap(),
      "{{x -> 0}, {x -> (5 - Sqrt[9 - 32*e])/8}, {x -> (5 + Sqrt[9 - 32*e])/8}}"
    );
  }

  /// With machine-number coefficients each root is distributed over `2 a`
  /// and no stray input coefficient survives, so a later numeric rule (here
  /// `0.25 -> 0.1`) leaves the roots alone.
  #[test]
  fn symbolic_quadratic_machine_coefficients_distributed() {
    assert_eq!(
      interpret("Solve[x (1 - x) (x - 0.25) == 0.5 e x, x]").unwrap(),
      "{{x -> 0.}, {x -> 0.625 - 0.5*Sqrt[0.5625 - 2.*e]}, \
{x -> 0.625 + 0.5*Sqrt[0.5625 - 2.*e]}}"
    );
    assert_eq!(
      interpret("Solve[-2. x^2 + x + a == 0, x]").unwrap(),
      "{{x -> 0.25 - 0.25*Sqrt[1 + 8.*a]}, {x -> 0.25 + 0.25*Sqrt[1 + 8.*a]}}"
    );
    assert_eq!(
      interpret(
        "x /. Drop[Solve[x (1 - x) (x - 0.25) == 0.5 e x, x], 1] /. \
{0.25 -> 0.1} /. e -> 0.2"
      )
      .unwrap(),
      "{0.42344355629253627, 0.8265564437074637}"
    );
    // A machine radical system eliminated through quadratics whose `b` holds
    // the other unknown keeps only its two real solutions.
    assert_eq!(
      interpret(
        "Length[Solve[{11.464832350802919 == Sqrt[x^2 + (y - 3.5)^2] + \
         Sqrt[(x + 5.)^2 + (y + 5.)^2], 12.476647545814785 == \
         Sqrt[(x - 6.)^2 + (y + 4.)^2] + Sqrt[(x + 5.)^2 + (y + 5.)^2]}, \
         {x, y}]]"
      )
      .unwrap(),
      "2"
    );
  }

  #[test]
  fn quartic_factor_based() {
    assert_eq!(
      interpret("Solve[x^4 - x == 0, x]").unwrap(),
      "{{x -> 0}, {x -> 1}, {x -> -(-1)^(1/3)}, {x -> (-1)^(2/3)}}"
    );
  }

  #[test]
  fn cubic_factor_based() {
    assert_eq!(
      interpret("Solve[x^3 - 1 == 0, x]").unwrap(),
      "{{x -> 1}, {x -> -(-1)^(1/3)}, {x -> (-1)^(2/3)}}"
    );
  }

  #[test]
  fn cubic_integer_roots_sorted() {
    // Solutions must be sorted ascending, matching Wolfram Language
    assert_eq!(
      interpret("Solve[x^3 - 6 x^2 + 11 x - 6 == 0, x]").unwrap(),
      "{{x -> 1}, {x -> 2}, {x -> 3}}"
    );
  }

  #[test]
  fn quartic_integer_roots_sorted() {
    // Solutions must be sorted ascending, matching Wolfram Language
    assert_eq!(
      interpret("Solve[x^4 - 10 x^2 + 9 == 0, x]").unwrap(),
      "{{x -> -3}, {x -> -1}, {x -> 1}, {x -> 3}}"
    );
  }

  #[test]
  fn cyclotomic_phi3() {
    assert_eq!(
      interpret("Solve[x^2 + x + 1 == 0, x]").unwrap(),
      "{{x -> -(-1)^(1/3)}, {x -> (-1)^(2/3)}}"
    );
  }

  #[test]
  fn cyclotomic_phi6() {
    assert_eq!(
      interpret("Solve[x^2 - x + 1 == 0, x]").unwrap(),
      "{{x -> (-1)^(1/3)}, {x -> -(-1)^(2/3)}}"
    );
  }

  #[test]
  fn nonlinear_system() {
    assert_eq!(
      interpret("Solve[{3 x ^ 2 - 3 y == 0, 3 y ^ 2 - 3 x == 0}, {x, y}]")
        .unwrap(),
      "{{x -> 0, y -> 0}, {x -> 1, y -> 1}, {x -> -(-1)^(1/3), y -> (-1)^(2/3)}, {x -> (-1)^(2/3), y -> -(-1)^(1/3)}}"
    );
  }

  // Two conics are intersected by dividing one equation into the other,
  // which for two circles leaves the line through their intersections.
  #[test]
  fn two_circles_meeting_twice() {
    assert_eq!(
      interpret("Solve[{x^2 + y^2 == 1, (x - 1)^2 + (y - 1)^2 == 1}, {x, y}]")
        .unwrap(),
      "{{x -> 0, y -> 1}, {x -> 1, y -> 0}}"
    );
    // The conjunction spelling of the same system.
    assert_eq!(
      interpret("Solve[x^2 + y^2 == 1 && (x - 1)^2 + (y - 1)^2 == 1, {x, y}]")
        .unwrap(),
      "{{x -> 0, y -> 1}, {x -> 1, y -> 0}}"
    );
  }

  // Both intersections share an x coordinate, so eliminating y leaves a
  // squared factor rather than two separate roots.
  #[test]
  fn two_circles_meeting_above_each_other() {
    assert_eq!(
      interpret("Solve[{(x + 1)^2 + y^2 == 2, (x - 1)^2 + y^2 == 2}, {x, y}]")
        .unwrap(),
      "{{x -> 0, y -> -1}, {x -> 0, y -> 1}}"
    );
    assert_eq!(
      interpret("Solve[{x^2 + y^2 == 4, (x - 3)^2 + y^2 == 4}, {x, y}]")
        .unwrap(),
      "{{x -> 3/2, y -> -1/2*Sqrt[7]}, {x -> 3/2, y -> Sqrt[7]/2}}"
    );
  }

  // Touching circles meet in one point, reported once: a system whose
  // variables have to be eliminated against each other gives the plain
  // intersection points, however tangential the meeting.
  #[test]
  fn two_circles_touching() {
    assert_eq!(
      interpret("Solve[{x^2 + y^2 == 1, (x - 2)^2 + y^2 == 1}, {x, y}]")
        .unwrap(),
      "{{x -> 1, y -> 0}}"
    );
    // Same for a circle touching a line, and for a triple root that only
    // reaches the second variable through a substitution.
    assert_eq!(
      interpret("Solve[{x^2 + y^2 == 1, x == 1}, {x, y}]").unwrap(),
      "{{x -> 1, y -> 0}}"
    );
    assert_eq!(
      interpret("Solve[{x^3 == 0, y == x}, {x, y}]").unwrap(),
      "{{x -> 0, y -> 0}}"
    );
  }

  // A system that falls apart into separate one-variable problems keeps
  // each root's multiplicity, one factor per group — wolframscript-verified.
  #[test]
  fn uncoupled_system_keeps_root_multiplicities() {
    assert_eq!(
      interpret("Solve[{x^2 == 0, y == 1}, {x, y}]").unwrap(),
      "{{x -> 0, y -> 1}, {x -> 0, y -> 1}}"
    );
    assert_eq!(
      interpret("Solve[{x^2 == 0, y^2 == 0}, {x, y}]").unwrap(),
      "{{x -> 0, y -> 0}, {x -> 0, y -> 0}, {x -> 0, y -> 0}, \
       {x -> 0, y -> 0}}"
    );
    // Redundant equations in the same unknown count the smallest
    // multiplicity, not their product.
    assert_eq!(
      interpret("Solve[{x^2 == 0, x^3 == 0, y == 1}, {x, y}]").unwrap(),
      "{{x -> 0, y -> 1}, {x -> 0, y -> 1}}"
    );
    // Mixed: `y` stands on its own and counts twice, `x` and `z` are tied
    // together and count once.
    assert_eq!(
      interpret("Solve[{x^2 == 0, y^2 == 0, z == x}, {x, y, z}]").unwrap(),
      "{{x -> 0, y -> 0, z -> 0}, {x -> 0, y -> 0, z -> 0}}"
    );
  }

  // Each equation is a product of two lines (a reducible, degenerate
  // "conic"), so eliminating one variable divides through by the other
  // equation's leading coefficient in that variable — which vanishes along
  // one of those lines. That used to inflate the multiplicity reported for
  // the corner solutions sitting on the vanishing branch, duplicating them
  // even though every one of the four intersections here is transversal
  // (a two-species competition model's population Manipulate hits exactly
  // this shape when solving for equilibria: two logistic-growth factors
  // each split into a trivial and a nontrivial branch).
  #[test]
  fn factored_conics_meet_transversally_without_duplicates() {
    assert_eq!(
      interpret(
        "Solve[{p*(1 - p/100 - 3/500*q) == 0, \
         q*(1 - q/100 - 1/200*p) == 0}, {p, q}]"
      )
      .unwrap(),
      "{{p -> 0, q -> 0}, {p -> 0, q -> 100}, {p -> 400/7, q -> 500/7}, \
       {p -> 100, q -> 0}}"
    );
    // The same system with inexact coefficients, as a slider-driven
    // Manipulate would hand Solve, must not duplicate either. (The
    // near-zero noise in the last pair's `q` is a pre-existing
    // floating-point elimination artifact, unrelated to the duplication
    // this test targets.)
    // The order of the solutions is incidental (WL's own differs between
    // the `Reals` and the unrestricted form), so compare them sorted.
    assert_eq!(
      interpret(
        "Sort[Round[{p, q} /. Solve[{0.5*p*(1 - p/100 - 0.6*q/100) == 0, \
         0.5*q*(1 - q/100 - 0.5*p/100) == 0}, {p, q}, Reals], 10^-6]]"
      )
      .unwrap(),
      "{{0, 0}, {0, 100}, {57142857/1000000, 71428571/1000000}, {100, 0}}"
    );
  }

  // Circles too far apart to meet still meet over the complex numbers.
  #[test]
  fn two_circles_meeting_nowhere_real() {
    assert_eq!(
      interpret("Solve[{x^2 + y^2 == 1, (x - 5)^2 + y^2 == 1}, {x, y}]")
        .unwrap(),
      "{{x -> 5/2, y -> (-1/2*I)*Sqrt[21]}, {x -> 5/2, y -> I/2*Sqrt[21]}}"
    );
  }

  // Inexact coefficients are what a Demonstration computing intersections
  // from a slider position hands the solver.
  #[test]
  fn two_circles_with_inexact_coefficients() {
    assert_eq!(
      interpret("Solve[{x^2 + y^2 == 1., x^2 + (y - 1.)^2 == 0.49}, {x, y}]")
        .unwrap(),
      "{{x -> -0.6557247898318318, y -> 0.755}, \
       {x -> 0.6557247898318318, y -> 0.755}}"
    );
    // Two equal circles whose intersections sit above each other: the
    // squared factor this leaves is what a floating-point elimination has
    // to get through without turning a double root into a complex pair.
    assert_eq!(
      interpret(
        "Solve[{(x - 2.)^2 + y^2 == 2., (x - 4.)^2 + y^2 == 2.}, {x, y}]"
      )
      .unwrap(),
      "{{x -> 3., y -> -1.}, {x -> 3., y -> 1.}}"
    );
  }

  // A sphere cut by two planes, which needs two eliminations in a row.
  #[test]
  fn nonlinear_system_in_three_variables() {
    assert_eq!(
      interpret(
        "Solve[{x + y + z == 6, x^2 + y^2 + z^2 == 14, x - y == 1}, \
         {x, y, z}]"
      )
      .unwrap(),
      "{{x -> 2, y -> 1, z -> 3}, {x -> 3, y -> 2, z -> 1}}"
    );
  }

  // Two parabolas touching: the tangency is still one point.
  #[test]
  fn parabolas_touching() {
    assert_eq!(
      interpret("Solve[{y == x^2, y == 2 x^2}, {x, y}]").unwrap(),
      "{{x -> 0, y -> 0}}"
    );
  }

  // Regression: a multi-equation system combined with an inequality (as an
  // And expression, not a list) used to fall through to Solve's
  // non-identifier-target branch and return unevaluated, because only the
  // single-variable path recognized "equation && inequality". The equality
  // system is solved first and the inequality then filters the result.
  #[test]
  fn system_with_trailing_inequality() {
    assert_eq!(
      interpret("Solve[x + y == 3 && x - y == 1 && x > 0, {x, y}]").unwrap(),
      "{{x -> 2, y -> 1}}"
    );
    // The inequality rules out every solution of the equality system.
    assert_eq!(
      interpret("Solve[x + y == 3 && x - y == 1 && x > 5, {x, y}]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn linear_system_with_and_in_list() {
    // Solve[{eq1 && eq2}, {x, y}] should behave like
    // Solve[{eq1, eq2}, {x, y}] — the conjunction inside the list is
    // flattened into individual equations.
    assert_eq!(
      interpret(
        "{x, y} /. Solve[{2 x + y == 12 && x + 4 y == 34}, {x, y}] // First"
      )
      .unwrap(),
      "{2, 8}"
    );
  }

  #[test]
  fn underdetermined_quadratic_cubic() {
    // Single equation with two variables: solve for lowest-degree variable
    assert_eq!(
      interpret("Solve[x^2 - y^3 == 1, {x, y}]").unwrap(),
      "{{x -> -Sqrt[1 + y^3]}, {x -> Sqrt[1 + y^3]}}"
    );
  }

  #[test]
  fn underdetermined_quintic_quadratic() {
    // Prefers y (degree 2) over x (degree 5)
    assert_eq!(
      interpret("Solve[x^5 - y^2 == 1, {x, y}]").unwrap(),
      "{{y -> -Sqrt[-1 + x^5]}, {y -> Sqrt[-1 + x^5]}}"
    );
  }

  /// Equations between equal-length lists thread componentwise:
  /// `{xx, yy} == {a, b}` contributes `xx == a` and `yy == b`.
  /// (Regression: the vector equation was silently dropped, so
  /// parametric-intersection systems like the parabolic-mirror
  /// Demonstration solved only the scalar equations.)
  #[test]
  fn solve_threads_list_equations() {
    assert_eq!(
      interpret("Solve[{xx, yy} == {1, 2}, {xx, yy}]").unwrap(),
      "{{xx -> 1, yy -> 2}}"
    );
    assert_eq!(
      interpret(
        "Quiet[Solve[{yy^2 == 20 xx, {xx, yy} == t*{0.6, 0.8} + {5, 0}}, \
         {t, xx, yy}]]"
      )
      .unwrap(),
      // wolframscript solves the exact system (Solve::ratnz) and numericizes.
      "{{t -> -6.25, xx -> 1.25, yy -> -5.}, {t -> 25., xx -> 20., yy -> 20.}}"
    );
    // Threading composes with And-of-equations flattening.
    assert_eq!(
      interpret("Solve[{x, y} == {1, 2} && x + z == 3, {x, y, z}]").unwrap(),
      "{{x -> 1, y -> 2, z -> 2}}"
    );
  }

  /// A scalar side of a list equation broadcasts over the list, so
  /// `{e1, e2} == 0` stands for `e1 == 0 && e2 == 0`. `Solve[Table[…] == 0]`
  /// (the Roots-of-the-Bernoulli-Polynomials Demonstration) relies on it,
  /// including in the one-argument form that auto-detects the variable.
  #[test]
  fn solve_broadcasts_scalar_across_list_equation() {
    assert_eq!(
      interpret("Solve[{x^2 - 1} == 0, x]").unwrap(),
      "{{x -> -1}, {x -> 1}}"
    );
    // One-argument form: the variable comes from the threaded equations.
    assert_eq!(
      interpret("Solve[{x^2 - 1} == 0]").unwrap(),
      "{{x -> -1}, {x -> 1}}"
    );
    // Several elements make a system, one equation per element.
    assert_eq!(
      interpret("Solve[{x - 1, y - 2} == 0, {x, y}]").unwrap(),
      "{{x -> 1, y -> 2}}"
    );
    // The scalar can sit on the left just as well.
    assert_eq!(interpret("Solve[0 == {x - 3}, x]").unwrap(), "{{x -> 3}}");
    // Table[…] == 0 is the Demonstration's shape: a one-element list of a
    // numericized polynomial, solved without naming the variable.
    assert_eq!(
      interpret("Solve[N[Table[BernoulliB[n, z], {n, 3, 3}] == 0]]").unwrap(),
      "{{z -> 0.}, {z -> 0.5}, {z -> 1.}}"
    );
  }

  // Regression: a rational equation whose denominator is a repeated linear
  // factor lost its roots (or reported "all values") once `Together` left the
  // factors uncanceled.
  #[test]
  fn solve_rational_equation_repeated_denominator_factor() {
    assert_eq!(
      interpret("Solve[1/(2 (u+1)^2) - 1/(u+1) == 0, u]").unwrap(),
      "{{u -> -1/2}}"
    );
    assert_eq!(
      interpret("Solve[1/(2 (u+3)^2) - 1/(u+3) == 1/2, u]").unwrap(),
      "{{u -> -4 - Sqrt[2]}, {u -> -4 + Sqrt[2]}}"
    );
  }

  // Regression: the pole `a + b q == 0` is not a root of the equation.
  #[test]
  fn solve_rational_equation_drops_pole_with_symbolic_parameters() {
    assert_eq!(
      interpret("Length[Solve[1/(2 (a + b q)^2) - k/(a + b q) == 1/4, q]]")
        .unwrap(),
      "2"
    );
  }

  // A denominator linear in the unknown is solved for as a unit, then the
  // linear relation is solved for the unknown.
  #[test]
  fn solve_through_linear_denominator_substitution() {
    assert_eq!(
      interpret(
        "sol = Solve[1/(2 (a + b q)^2) - k/(a + b q) + c == 1/4, q]; \
         {Length[sol], Chop[N[(1/(2 (a + b q)^2) - k/(a + b q) + c - 1/4) /. sol /. {a -> 1, b -> 2, k -> 3, c -> 5}]]}"
      )
      .unwrap(),
      "{2, {0, 0}}"
    );
  }

  // Regression (issue #1908): a polynomial that factors into a single
  // repeated factor (`(1 + x)^3`) is solved through that factor instead of
  // falling back to `Root` objects.
  #[test]
  fn solve_perfect_power_polynomial() {
    assert_eq!(
      interpret("Solve[x^3 + 3 x^2 + 3 x + 1 == 0, x]").unwrap(),
      "{{x -> -1}, {x -> -1}, {x -> -1}}"
    );
    assert_eq!(
      interpret("Solve[x^4 - 8 x^3 + 24 x^2 - 32 x + 16 == 0, x]").unwrap(),
      "{{x -> 2}, {x -> 2}, {x -> 2}, {x -> 2}}"
    );
    assert_eq!(
      interpret("Solve[2 (x - 3)^3 == 0, x]").unwrap(),
      "{{x -> 3}, {x -> 3}, {x -> 3}}"
    );
    assert_eq!(
      interpret("Solve[(x^2 + 1)^2 == 0, x]").unwrap(),
      "{{x -> -I}, {x -> -I}, {x -> I}, {x -> I}}"
    );
  }

  #[test]
  fn solve_pure_cubic_symbolic() {
    assert_eq!(
      interpret("Solve[y^3 == a, y]").unwrap(),
      "{{y -> a^(1/3)}, {y -> -((-1)^(1/3)*a^(1/3))}, {y -> (-1)^(2/3)*a^(1/3)}}"
    );
  }

  #[test]
  fn solve_pure_quintic_symbolic() {
    assert_eq!(
      interpret("Solve[y^5 == a, y]").unwrap(),
      "{{y -> a^(1/5)}, {y -> -((-1)^(1/5)*a^(1/5))}, {y -> (-1)^(2/5)*a^(1/5)}, {y -> -((-1)^(3/5)*a^(1/5))}, {y -> (-1)^(4/5)*a^(1/5)}}"
    );
  }

  // Regression: a negative leading coefficient (e.g. the `c - x^2` factors of
  // x^4 - 4) must still yield simplified, correctly ordered roots — not
  // `-(-Sqrt[2])` / `I*(-Sqrt[2])` and not a flipped order.
  #[test]
  fn solve_negative_leading_coefficient() {
    // Irrational real roots.
    assert_eq!(
      interpret("Solve[2 - x^2 == 0, x]").unwrap(),
      "{{x -> -Sqrt[2]}, {x -> Sqrt[2]}}"
    );
    assert_eq!(
      interpret("Solve[3 - x^2 == 0, x]").unwrap(),
      "{{x -> -Sqrt[3]}, {x -> Sqrt[3]}}"
    );
    // Complex roots stay simplified.
    assert_eq!(
      interpret("Solve[-2 - x^2 == 0, x]").unwrap(),
      "{{x -> -I*Sqrt[2]}, {x -> I*Sqrt[2]}}"
    );
    // Perfect-square discriminant: smaller (more negative) root first.
    assert_eq!(
      interpret("Solve[6 - x - x^2 == 0, x]").unwrap(),
      "{{x -> -3}, {x -> 2}}"
    );
    // The audit case: real-domain roots of a biquadratic factor product.
    assert_eq!(
      interpret("SolveValues[(x^2 + 2)*(x^2 - 2) == 0, x, Reals]").unwrap(),
      "{-Sqrt[2], Sqrt[2]}"
    );
  }

  // Regression: the negated reciprocal root of x^2 == 1/2 was left as a raw
  // `UnaryOp[Minus, …]` wrapper that printed as `-2^(-1/2)`; wolframscript
  // shows `-(1/Sqrt[2])`. Both roots must share the canonical reciprocal form.
  // A radical over a negative integer kept its sign only on paper:
  // Sqrt[2]/(-1) evaluated to Sqrt[2], so these roots came out negated.
  #[test]
  fn linear_root_with_negative_radical_constant() {
    assert_eq!(
      interpret("Solve[-Sqrt[2] - y == 0, y]").unwrap(),
      "{{y -> -Sqrt[2]}}"
    );
    assert_eq!(
      interpret("Reduce[-Sqrt[2] - y == 0, y]").unwrap(),
      "y == -Sqrt[2]"
    );
    assert_eq!(
      interpret("Solve[{x^2 + y^2 == 1, x == 2 y}, {x, y}]").unwrap(),
      "{{x -> -2/Sqrt[5], y -> -(1/Sqrt[5])}, {x -> 2/Sqrt[5], y -> 1/Sqrt[5]}}"
    );
    assert_eq!(
      interpret("Solve[5 x^2 == 4, x]").unwrap(),
      "{{x -> -2/Sqrt[5]}, {x -> 2/Sqrt[5]}}"
    );
  }

  // A list of conditions is their conjunction, so it reduces exactly like
  // the `&&` form instead of staying an unevaluated `Reduce`.
  #[test]
  fn reduce_list_of_conditions_is_a_conjunction() {
    assert_eq!(
      interpret("Reduce[{b >= 1/2, c >= 1/2, b + c <= 2}, {b, c}, Reals]")
        .unwrap(),
      interpret("Reduce[b >= 1/2 && c >= 1/2 && b + c <= 2, {b, c}, Reals]")
        .unwrap()
    );
    assert_eq!(
      interpret("Reduce[{b + c <= 2, b >= 0}, {b, c}, Reals]").unwrap(),
      interpret("Reduce[b + c <= 2 && b >= 0, {b, c}, Reals]").unwrap()
    );
  }

  #[test]
  fn solve_negated_reciprocal_root() {
    assert_eq!(
      interpret("Solve[x^2 == 1/2, x]").unwrap(),
      "{{x -> -(1/Sqrt[2])}, {x -> 1/Sqrt[2]}}"
    );
    assert_eq!(
      interpret("Solve[2 x^2 == 1, x]").unwrap(),
      "{{x -> -(1/Sqrt[2])}, {x -> 1/Sqrt[2]}}"
    );
    assert_eq!(
      interpret("Solve[3 x^2 == 1, x]").unwrap(),
      "{{x -> -(1/Sqrt[3])}, {x -> 1/Sqrt[3]}}"
    );
    // The same reciprocal form must survive through a two-variable system.
    assert_eq!(
      interpret("Solve[x^2 + y^2 == 1 && x == y, {x, y}]").unwrap(),
      "{{x -> -(1/Sqrt[2]), y -> -(1/Sqrt[2])}, \
       {x -> 1/Sqrt[2], y -> 1/Sqrt[2]}}"
    );
  }

  #[test]
  fn solve_sqrt_equation() {
    assert_eq!(interpret("Solve[Sqrt[x] == 3, x]").unwrap(), "{{x -> 9}}");
  }

  #[test]
  fn solve_sqrt_nested() {
    assert_eq!(
      interpret("Solve[Sqrt[x + 1] == 4, x]").unwrap(),
      "{{x -> 15}}"
    );
  }

  // A root of the unknown on both sides is squared away, and the roots that
  // only solve the squared equation are dropped again.
  #[test]
  fn solve_sqrt_equation_with_unknown_on_both_sides() {
    assert_eq!(
      interpret("Solve[Sqrt[x] == x, x]").unwrap(),
      "{{x -> 0}, {x -> 1}}"
    );
    // Squaring turns this into x^2 - 2 x - 3 == 0, whose root -1 solves the
    // squared equation and not this one.
    assert_eq!(
      interpret("Solve[Sqrt[2 x + 3] == x, x]").unwrap(),
      "{{x -> 3}}"
    );
    assert_eq!(
      interpret("Solve[x + Sqrt[x] == 6, x]").unwrap(),
      "{{x -> 4}}"
    );
    assert_eq!(
      interpret("Solve[Sqrt[1 - x^2] == 1 - x, x]").unwrap(),
      "{{x -> 0}, {x -> 1}}"
    );
    assert_eq!(
      interpret("Solve[Sqrt[1 - x^2] == x + 1, x]").unwrap(),
      "{{x -> -1}, {x -> 0}}"
    );
    assert_eq!(
      interpret("Solve[Sqrt[4 - x^2] == x - 2, x]").unwrap(),
      "{{x -> 2}}"
    );
  }

  // Two roots take two squarings, one after the other.
  #[test]
  fn solve_equation_with_two_square_roots() {
    assert_eq!(
      interpret("Solve[Sqrt[x + 5] - Sqrt[x] == 1, x]").unwrap(),
      "{{x -> 4}}"
    );
    assert_eq!(
      interpret("Solve[Sqrt[x] == Sqrt[3 x - 2], x]").unwrap(),
      "{{x -> 1}}"
    );
  }

  // `Sqrt` is the principal root, so it never equals a negative number —
  // squaring the equation away must not invent the root that would.
  #[test]
  fn solve_sqrt_equal_to_a_negative_number() {
    assert_eq!(interpret("Solve[Sqrt[x] == -1, x]").unwrap(), "{}");
    assert_eq!(interpret("Solve[Sqrt[x - 3] == -2, x]").unwrap(), "{}");
  }

  // Abs[f(x)] == c → f == c ∪ f == -c.
  #[test]
  fn solve_abs_basic() {
    assert_eq!(
      interpret("Solve[Abs[x] == 3, x]").unwrap(),
      "{{x -> -3}, {x -> 3}}"
    );
    assert_eq!(interpret("Solve[Abs[x] == 0, x]").unwrap(), "{{x -> 0}}");
    assert_eq!(interpret("Solve[Abs[x] == -1, x]").unwrap(), "{}");
  }

  // A chained equality a == b == c is the conjunction a == b && b == c.
  #[test]
  fn solve_chained_equality() {
    assert_eq!(
      interpret("Solve[x == y == 2, {x, y}]").unwrap(),
      "{{x -> 2, y -> 2}}"
    );
    assert_eq!(
      interpret("Solve[{a == b == c, c == 1}, {a, b, c}]").unwrap(),
      "{{a -> 1, b -> 1, c -> 1}}"
    );
  }

  // Points at distance 2 from two centers: the intersection of two circles.
  #[test]
  fn solve_equidistant_norms() {
    assert_eq!(
      interpret(
        "Solve[Norm[{x, y} - {1, 1}] == Norm[{x, y} - {3, 1}] == 2, {x, y}]"
      )
      .unwrap(),
      "{{x -> 2, y -> 1 - Sqrt[3]}, {x -> 2, y -> 1 + Sqrt[3]}}"
    );
    assert_eq!(
      interpret(
        "Solve[Norm[{x, y} - {1., 1.}] == Norm[{x, y} - {3., 1.}] == 2, {x, y}]"
      )
      .unwrap(),
      "{{x -> 2., y -> -0.7320508075688773}, {x -> 2., y -> 2.732050807568877}}"
    );
  }

  #[test]
  fn solve_squared_abs_keeps_real_solutions() {
    assert_eq!(
      interpret("Solve[Abs[x]^2 == 4, x]").unwrap(),
      "{{x -> -2}, {x -> 2}}"
    );
    assert_eq!(interpret("Solve[Abs[x]^2 == -4, x]").unwrap(), "{}");
  }

  // The equation that fixes only x must not hide the solution of the system.
  #[test]
  fn solve_system_with_radical_independent_of_last_variable() {
    assert_eq!(
      interpret(
        "Solve[{Sqrt[x^2 + y^2] == Sqrt[(x - 2)^2 + y^2], y == 1}, {x, y}]"
      )
      .unwrap(),
      "{{x -> 1, y -> 1}}"
    );
  }

  #[test]
  fn solve_abs_shifted_and_scaled() {
    assert_eq!(
      interpret("Solve[Abs[x - 2] == 5, x]").unwrap(),
      "{{x -> -3}, {x -> 7}}"
    );
    assert_eq!(
      interpret("Solve[Abs[2 x] == 4, x]").unwrap(),
      "{{x -> -2}, {x -> 2}}"
    );
    assert_eq!(
      interpret("Solve[3 Abs[x] == 12, x]").unwrap(),
      "{{x -> -4}, {x -> 4}}"
    );
  }

  #[test]
  fn solve_abs_symbolic_rhs() {
    assert_eq!(
      interpret("Solve[Abs[x] == a, x]").unwrap(),
      "{{x -> -a}, {x -> a}}"
    );
  }

  // Inverting `Abs` splits the equation into a positive and a negative branch,
  // and over the complexes that loses the rest of the circle — wolframscript
  // says so with `Solve::ifun`, tagged with whichever solver was called.
  #[test]
  fn solve_abs_reports_inverse_function_use() {
    assert_eq!(
      interpret("Solve[Abs[x] == 2, x]; $MessageList").unwrap(),
      "{HoldForm[MessageName[Solve, ifun]]}"
    );
    assert_eq!(
      interpret("SolveValues[Abs[x] == 2, x]; $MessageList").unwrap(),
      "{HoldForm[MessageName[SolveValues, ifun]]}"
    );
    assert_eq!(
      interpret("NSolve[Abs[x] == 2, x]; $MessageList").unwrap(),
      "{HoldForm[MessageName[NSolve, ifun]]}"
    );
    assert_eq!(
      interpret("NSolveValues[Abs[x] == 2, x]; $MessageList").unwrap(),
      "{HoldForm[MessageName[NSolveValues, ifun]]}"
    );
  }

  // Nothing is lost when the branches are the whole answer: a `Reals` domain
  // rules out the circle, a constraint narrows the split to one side, and a
  // right-hand side of zero or a negative number never splits at all.
  #[test]
  fn solve_abs_reports_nothing_when_no_solutions_are_lost() {
    for code in [
      "Solve[Abs[x] == 2, x, Reals]",
      "SolveValues[Abs[x] == 2, x, Reals]",
      "Solve[{Abs[x] == 2, x > 0}, x]",
      "Solve[Abs[x] == 2 && x > 0, x]",
      "Solve[Abs[x] == 0, x]",
      "Solve[Abs[x] == -1, x]",
    ] {
      assert_eq!(
        interpret(&format!("{code}; $MessageList")).unwrap(),
        "{}",
        "{code} should raise no message"
      );
    }
    // `Complexes` is the default domain, so it does report.
    assert_eq!(
      interpret("Solve[Abs[x] == 2, x, Complexes]; $MessageList").unwrap(),
      "{HoldForm[MessageName[Solve, ifun]]}"
    );
  }

  // A constraint list is the same system as the conjunction, and used to leak
  // an unreduced `ToRules[Reduce[...]]` whenever the equation was one the
  // multi-variable elimination could not take apart on its own.
  #[test]
  fn solve_constraint_list_matches_the_conjunction() {
    for (constraints, expected) in [
      ("{Abs[x] == 2, x > 0}", "{{x -> 2}}"),
      ("{Abs[x] == 2, x < 0}", "{{x -> -2}}"),
      ("{Sin[x] == 0, 0 < x < 7}", "{{x -> Pi}, {x -> 2*Pi}}"),
      ("{x^2 == 4, x > 0}", "{{x -> 2}}"),
    ] {
      let listed = interpret(&format!("Solve[{constraints}, x]")).unwrap();
      assert_eq!(listed, expected);
      let conjunction =
        constraints.trim_matches(['{', '}']).replace(", ", "&&");
      assert_eq!(
        interpret(&format!("Solve[{conjunction}, x]")).unwrap(),
        expected
      );
    }
  }

  // `Solve[eqns, dom]`/`NSolve[eqns, dom]` (a domain — Reals/Integers/…, no
  // explicit variable list) auto-detects the unknowns from `eqns`, exactly
  // as the bare one-argument form does; it must not treat the domain name
  // itself as the sole variable. This is how the Wolfram Demonstrations
  // Project idiom `NSolve[{eqn1, eqn2, 0 < x < 1, 0 < y < 1}, Reals]`
  // restricts a system to its real solutions without spelling the unknowns
  // out a second time.
  #[test]
  fn solve_domain_only_form_auto_detects_variables() {
    // Rounded: wolframscript's numerical root is off in the last digits
    // (`0.6180339887498907`).
    assert_eq!(
      interpret(
        "Round[{x, y} /. NSolve[{x^2 + y == 1, x + y^2 == 1, 0 < x < 1, \
         0 < y < 1}, Reals], 10^-9]"
      )
      .unwrap(),
      "{{618033989/1000000000, 618033989/1000000000}}"
    );
    assert_eq!(
      interpret("NSolve[{x^2 - 4 == 0, x > 0}, Reals]").unwrap(),
      "{{x -> 2.}}"
    );
    // The symbolic form takes the same path through `solve_core`.
    assert_eq!(
      interpret("Solve[{x^2 - 4 == 0, x > 0}, Reals]").unwrap(),
      "{{x -> 2}}"
    );
    // A domain name is a protected Wolfram symbol and can never be an
    // ordinary equation variable, so the ordinary `Solve[eqns, x]` form
    // (ordinary variable, no domain) is unaffected by this auto-detection.
    assert_eq!(
      interpret("Solve[x^2 - 4 == 0, x]").unwrap(),
      "{{x -> -2}, {x -> 2}}"
    );
  }

  // Regression for review findings on the domain-only form above: an
  // underdetermined system must not fall through to solving for the domain
  // name itself — it is solved for its last variables like `Solve[eqns]` —
  // and a domain name occurring inside the equations (via
  // `Element[x, Reals]`) must never be picked up as a spurious extra
  // variable.
  #[test]
  fn solve_domain_only_form_underdetermined() {
    assert_eq!(
      interpret("Solve[x + y == 2, Reals]").unwrap(),
      "{{y -> 2 - x}}"
    );
    assert_eq!(
      interpret("Solve[{x + y == 3, Element[x, Reals]}, Reals]").unwrap(),
      "{{y -> 3 - x}}"
    );
  }

  // Regression: `NSolve[eqns, Reals]` (domain-only, no explicit variable
  // list) must still drop the complex roots of a polynomial with no radical
  // form, exactly as the explicit `NSolve[eqns, x, Reals]` form does — the
  // real-root filter must not miss the domain because it moved from the
  // third argument to the second.
  #[test]
  fn nsolve_domain_only_form_filters_to_real_roots() {
    assert_eq!(
      interpret("NSolve[x^5 - x - 1 == 0, Reals]").unwrap(),
      interpret("NSolve[x^5 - x - 1 == 0, x, Reals]").unwrap()
    );
    assert_eq!(
      interpret("NSolve[x^5 - x - 1 == 0, Reals]").unwrap(),
      "{{x -> 1.1673039782614187}}"
    );
  }

  #[test]
  fn solve_log_equation() {
    assert_eq!(interpret("Solve[Log[x] == 2, x]").unwrap(), "{{x -> E^2}}");
  }

  #[test]
  fn solve_exp_equation() {
    // Matches wolframscript: returns the full complex solution with
    // ConditionalExpression, covering all integer branches.
    assert_eq!(
      interpret("Solve[Exp[x] == 1, x]").unwrap(),
      "{{x -> ConditionalExpression[(2*I)*Pi*C[1], Element[C[1], Integers]]}}"
    );
  }

  #[test]
  fn solve_general_base_exponential() {
    // b^x == val for a concrete base > 1 gets the full 2*Pi*I/Log[b] periodic
    // branches (previously only the principal Log[val]/Log[b] was returned).
    assert_eq!(
      interpret("Solve[2^x == 8, x]").unwrap(),
      "{{x -> ConditionalExpression[((2*I)*Pi*C[1])/Log[2] + Log[8]/Log[2], \
       Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[10^x == 1000, x]").unwrap(),
      "{{x -> ConditionalExpression[((2*I)*Pi*C[1])/Log[10] + \
       Log[1000]/Log[10], Element[C[1], Integers]]}}"
    );
    // val == 1 drops the principal Log term.
    assert_eq!(
      interpret("Solve[2^x == 1, x]").unwrap(),
      "{{x -> ConditionalExpression[((2*I)*Pi*C[1])/Log[2], \
       Element[C[1], Integers]]}}"
    );
    // A symbolic base has no periodic branches, matching wolframscript.
    assert_eq!(
      interpret("Solve[a^x == b, x]").unwrap(),
      "{{x -> Log[b]/Log[a]}}"
    );
  }

  // An invertible-function atom (an exponential, Log, or trig call) combined
  // additively or by division with terms constant w.r.t. the solve variable
  // used to look like a degree-0 polynomial to the solver's degree
  // detection, which treats `constant^f(x)` as if the exponent didn't
  // matter — the coefficient extraction then silently dropped the atom term
  // and Solve reported no solutions (`{}`) instead of solving
  // `atom == target`. Regression tests for isolating the atom first.
  mod linear_combination_of_invertible_atom {
    use super::*;

    #[test]
    fn exponential_divided_by_constant() {
      assert_eq!(
        interpret("Solve[2^x/12 == 5, x]").unwrap(),
        "{{x -> ConditionalExpression[2 + ((2*I)*Pi*C[1])/Log[2] + \
         Log[15]/Log[2], Element[C[1], Integers]]}}"
      );
    }

    #[test]
    fn exponential_plus_constant_offset() {
      assert_eq!(
        interpret("Solve[2^x - 60 == 0, x]").unwrap(),
        "{{x -> ConditionalExpression[((2*I)*Pi*C[1])/Log[2] + \
         Log[60]/Log[2], Element[C[1], Integers]]}}"
      );
    }

    // `b^(linear in x) == c` keeps the whole periodic family, not just the
    // principal value, whatever the exponent's slope and offset.
    #[test]
    fn exponential_with_linear_exponent_keeps_periodic_family() {
      assert_eq!(
        interpret("Solve[2^(x + 1) == 5, x]").unwrap(),
        "{{x -> ConditionalExpression[-1 + ((2*I)*Pi*C[1])/Log[2] + \
         Log[5]/Log[2], Element[C[1], Integers]]}}"
      );
      assert_eq!(
        interpret("Solve[2^(2 x) == 5, x]").unwrap(),
        "{{x -> ConditionalExpression[(((2*I)*Pi*C[1])/Log[2] + \
         Log[5]/Log[2])/2, Element[C[1], Integers]]}}"
      );
      assert_eq!(
        interpret("Solve[2^(a x + b) == 5, x]").unwrap(),
        "{{x -> ConditionalExpression[(-b + ((2*I)*Pi*C[1])/Log[2] + \
         Log[5]/Log[2])/a, Element[C[1], Integers]]}}"
      );
      assert_eq!(
        interpret("Solve[E^(x + 1) == 1, x]").unwrap(),
        "{{x -> ConditionalExpression[-1 + (2*I)*Pi*C[1], \
         Element[C[1], Integers]]}}"
      );
    }

    // A negative slope takes the family with `-C[1]`, which keeps the
    // periodic term positive.
    #[test]
    fn exponential_with_negative_slope_keeps_periodic_term_positive() {
      assert_eq!(
        interpret("Solve[3^(1 - x) == 5, x]").unwrap(),
        "{{x -> ConditionalExpression[1 + ((2*I)*Pi*C[1])/Log[3] - \
         Log[5]/Log[3], Element[C[1], Integers]]}}"
      );
      assert_eq!(
        interpret("Solve[3^(-2 x) == 5, x]").unwrap(),
        "{{x -> ConditionalExpression[(((2*I)*Pi*C[1])/Log[3] - \
         Log[5]/Log[3])/2, Element[C[1], Integers]]}}"
      );
      assert_eq!(
        interpret("Solve[E^(1 - x) == 5, x]").unwrap(),
        "{{x -> ConditionalExpression[1 + (2*I)*Pi*C[1] - Log[5], \
         Element[C[1], Integers]]}}"
      );
    }

    #[test]
    fn log_plus_constant_offset() {
      assert_eq!(
        interpret("Solve[Log[x] + 3 == 5, x]").unwrap(),
        "{{x -> E^2}}"
      );
    }

    #[test]
    fn sin_plus_constant_offset() {
      assert_eq!(
        interpret("Solve[Sin[x] + 1 == 2, x]").unwrap(),
        "{{x -> ConditionalExpression[Pi/2 + 2*Pi*C[1], \
         Element[C[1], Integers]]}}"
      );
    }

    // A term with more than one variable-dependent factor (here `x` and
    // `Sin[x]` both) has no single atom to isolate, so this must still fall
    // through to reporting no closed form rather than misfiring.
    #[test]
    fn no_single_atom_stays_unevaluated() {
      assert_eq!(
        interpret("Solve[x*Sin[x] == 1, x]").unwrap(),
        "Solve[x*Sin[x] == 1, x]"
      );
    }

    // A genuine polynomial (integer power of the variable) must keep using
    // the ordinary polynomial solver, not the invertible-atom shortcut.
    #[test]
    fn polynomial_is_unaffected() {
      assert_eq!(
        interpret("Solve[x^2 - 5*x + 6 == 0, x]").unwrap(),
        "{{x -> 2}, {x -> 3}}"
      );
    }
  }

  #[test]
  fn solve_log_with_linear_inner() {
    // Matches wolframscript's preferred form: (-1 + E^3)/2 over
    // -((1 - E^3)/2).
    assert_eq!(
      interpret("Solve[Log[2*x + 1] == 3, x]").unwrap(),
      "{{x -> (-1 + E^3)/2}}"
    );
  }

  // wolframscript's `Solve` orders solutions lexicographically by
  // (real, imag) — `-I` and `I` slot between `0` and `1` because they
  // share real part 0. (`Root` uses a different rule that floats every
  // real to the head of the whole list.)
  #[test]
  fn solve_orders_complex_roots_by_real_part() {
    assert_eq!(
      interpret("Solve[x^5 == x, x]").unwrap(),
      "{{x -> -1}, {x -> 0}, {x -> -I}, {x -> I}, {x -> 1}}"
    );
  }

  #[test]
  fn solve_orders_pure_complex_roots() {
    // `x^4 == 1`: real ±1 split around the unit-circle complex pair.
    assert_eq!(
      interpret("Solve[x^4 == 1, x]").unwrap(),
      "{{x -> -1}, {x -> -I}, {x -> I}, {x -> 1}}"
    );
  }

  // A root of x is reported once per multiplicity. Regression: factoring
  // out x^k contributed a single `x -> 0` no matter how many powers were
  // pulled out, so `x^3 - 4 x^2 == 0` came back with two solutions.
  #[test]
  fn repeated_zero_root_keeps_its_multiplicity() {
    assert_eq!(
      interpret("Solve[x^3 - 4 x^2 == 0, x]").unwrap(),
      "{{x -> 0}, {x -> 0}, {x -> 4}}"
    );
    assert_eq!(
      interpret("Solve[x^4 - 2 x^3 == 0, x]").unwrap(),
      "{{x -> 0}, {x -> 0}, {x -> 0}, {x -> 2}}"
    );
    // An inexact coefficient anywhere makes the whole solution set inexact,
    // so the repeated root is reported as `0.`.
    assert_eq!(
      interpret("Solve[x^3 - 4. x^2 == 0, x]").unwrap(),
      "{{x -> 0.}, {x -> 0.}, {x -> 4.}}"
    );
  }

  // With machine-precision coefficients wolframscript answers numerically
  // instead of returning `Root[…]` objects or radical forms. Regression:
  // these cubics used to come back unevaluated.
  #[test]
  fn machine_precision_polynomial_solves_numerically() {
    // Every root satisfies the equation, and there are three of them.
    assert_eq!(
      interpret(
        "sol = Solve[x^3 + 1.5 x^2 - 3.2 x + 4.7 == 0, x]; Length[sol]"
      )
      .unwrap(),
      "3"
    );
    assert_eq!(
      interpret(
        "sol = Solve[x^3 + 1.5 x^2 - 3.2 x + 4.7 == 0, x]; \
         Chop[(x^3 + 1.5 x^2 - 3.2 x + 4.7) /. sol, 10^-9]"
      )
      .unwrap(),
      "{0, 0, 0}"
    );
    // One real root and a conjugate pair, ordered by ascending real part
    // and then ascending imaginary part.
    assert_eq!(
      interpret(
        "Round[x /. Solve[x^3 + 1.5 x^2 - 3.2 x + 4.7 == 0, x], 1/10^6]"
      )
      .unwrap(),
      "{-19079/6250, 2426/3125 - (120997*I)/125000, \
       2426/3125 + (120997*I)/125000}"
    );
    // A degree-5 polynomial has no radical form at all, so this is the
    // only route to an answer.
    assert_eq!(
      interpret("Round[x /. Solve[x^5 + 1.5 x - 1. == 0, x], 1/10^6]").unwrap(),
      "{-912087/1000000 - (402027*I)/500000, \
       -912087/1000000 + (402027*I)/500000, \
       151741/250000 - (215059*I)/250000, \
       151741/250000 + (215059*I)/250000, 305123/500000}"
    );
  }

  // A pure power with an inexact coefficient is numeric too: `x^3 == 8.`
  // must not keep the exact `-2 (-1)^(1/3)` radical forms.
  #[test]
  fn machine_precision_pure_power_solves_numerically() {
    assert_eq!(
      interpret("Solve[x^3 == 8., x]").unwrap(),
      "{{x -> -1. - 1.7320508075688772*I}, \
       {x -> -1. + 1.7320508075688772*I}, {x -> 2.}}"
    );
    assert_eq!(
      interpret("Solve[x^4 == 16., x]").unwrap(),
      "{{x -> -2.}, {x -> 0. - 2.*I}, {x -> 0. + 2.*I}, {x -> 2.}}"
    );
    // The exact equation keeps its radical solutions.
    assert_eq!(
      interpret("Solve[x^3 == 8, x]").unwrap(),
      "{{x -> 2}, {x -> -2*(-1)^(1/3)}, {x -> 2*(-1)^(2/3)}}"
    );
  }

  // A machine polynomial with complex coefficients (here a rounding-noise
  // imaginary part) is solved numerically like a real one.
  #[test]
  fn inexact_polynomial_with_complex_coefficients() {
    clear_state();
    let result = interpret(
      "Chop[z /. Solve[(0. + 0.*I) + 2.*z + (0. - 4.4*^-16*I)*z - 3.*z^2 + \
       z^3 == 0, z], 10^-12]",
    )
    .unwrap();
    assert_eq!(result, "{0, 1., 2.}");
  }

  // `NSolve[{eqn, bounds}]` finds every root of a transcendental equation
  // in the interval the inequalities give, and picks the variable itself.
  #[test]
  fn nsolve_transcendental_on_bounded_interval() {
    clear_state();
    assert_eq!(
      interpret(
        "NSolve[{50.*Sin[x] == 48.31*Sin[0.087 - 1.*x], 0. <= x < 3.14}]"
      )
      .unwrap(),
      "{{x -> 0.042751740504714975}}"
    );
    assert_eq!(
      interpret(
        "Max[Abs[(x /. NSolve[{Sin[x] == 0.5, 0 < x < 10}, x]) - \
         N[{Pi/6, 5 Pi/6, 13 Pi/6, 17 Pi/6}]]] < 10^-12"
      )
      .unwrap(),
      "True"
    );
    // A sign change across a pole of Tan is not a root.
    assert_eq!(
      interpret("NSolve[{Tan[x] == 0, 1 < x < 2}, x]").unwrap(),
      "{}"
    );
  }
}

// Solve::ratnz (an inexact system solved through its exact form) is reported
// for polynomial systems only; equations with radicals of the unknowns
// (`Norm[{x, y} - c] == r`) are solved without it, as in Wolfram
// (LinkingTwoRings).
// One-argument Solve takes a Subscript or a call of a head with no built-in
// meaning as one unknown, and reads True/False entries of an equation list
// as constraining nothing/everything (LinearMultistepMethodsGenerator).
mod solve_one_argument_unknowns {
  use super::*;

  #[test]
  fn indexed_unknowns_and_trivial_entries() {
    clear_state();
    assert_eq!(
      interpret(
        "{Solve[1 - Subscript[b, 0] == 0], Solve[{a[1] + a[2] == 0, a[1] == 2}], \
         Solve[f[x] == 1], Solve[{True}], Solve[{x == 1, True}], \
         Solve[{x == 1, False}]}"
      )
      .unwrap(),
      "{{{Subscript[b, 0] -> 1}}, {{a[1] -> 2, a[2] -> -2}}, {{f[x] -> 1}}, \
       {{}}, {{x -> 1}}, {}}"
    );
  }

  /// A disjunction of equations — the form `Roots` returns — is solved
  /// for the unknowns of its alternatives.
  #[test]
  fn disjunction_of_equations() {
    clear_state();
    assert_eq!(
      interpret(
        "{Solve[x == 1 || x == 2], Solve[Roots[x^2 - 3 x + 2 == 0, x]], \
         Solve[(x == 1 && y == 2) || (x == 3 && y == 4)]}"
      )
      .unwrap(),
      "{{{x -> 1}, {x -> 2}}, {{x -> 1}, {x -> 2}}, \
       {{x -> 1, y -> 2}, {x -> 3, y -> 4}}}"
    );
  }
}

// A nonlinear system with arbitrary machine coefficients takes the exact
// route right away: its inexact elimination grew huge machine-number
// intermediates and did not finish.
mod solve_inexact_nonlinear_system_exactly {
  use super::*;

  #[test]
  fn rational_vapor_liquid_balance() {
    clear_state();
    assert_eq!(
      interpret(
        "Quiet[Solve[u a == w q && (1 - u) b == (1 - w) q && l + v == 2 && \
         l (u/7.6 + (1 - u)/6.154) + v c/q == 500 && u l + w v == 2 /. \
         {a -> 0.31234, b -> 0.1, c -> 25.6}, {u, w, q, l, v}]]"
      )
      .unwrap(),
      "{{u -> 0.48196742025887407, w -> 0.7439803712628227, \
       q -> 0.20234096201776933, l -> -1.9542517097433016, \
       v -> 3.9542517097433016}, {u -> 1., w -> 1., q -> 0.31234, \
       l -> -4.106983837025372, v -> 6.106983837025372}}"
    );
  }

  #[test]
  fn polynomial_system_reports_ratnz_once() {
    clear_state();
    let result = interpret(
      "Solve[{x y == 0.31234, x + y^2 == 1.71828}, {x, y}] // Length",
    )
    .unwrap();
    assert_eq!(result, "3");
    let messages = woxi::get_captured_messages_raw();
    assert_eq!(messages.iter().filter(|m| m.contains("ratnz")).count(), 1);
  }

  /// Eliminating `r` from three circles with collinear centers leaves
  /// equations in `x` alone that contradict each other. With machine
  /// coefficients the system has no solution either, instead of roots of
  /// rounding noise around 10^16.
  #[test]
  fn inconsistent_system_after_elimination_has_no_solution() {
    clear_state();
    assert_eq!(
      interpret(
        "Solve[{x^2 + y^2 == (0.3 + r)^2, (x - 1)^2 + y^2 == (0.3 + r)^2, \
         (x - 2)^2 + y^2 == (0.3 + r)^2}, {x, y, r}]"
      )
      .unwrap(),
      "{}"
    );
    assert_eq!(
      interpret(
        "Solve[{x^2 + y^2 == (0.7 + r)^2, (x - 3)^2 + y^2 == (0.7 + r)^2, \
         (x - 5)^2 + y^2 == (0.7 + r)^2}, {x, y, r}]"
      )
      .unwrap(),
      "{}"
    );
    assert_eq!(
      interpret(
        "Solve[{x + y == 1.5, x - y == 0.5, x^2 + y^2 + z^2 == 1.25, \
         2.1 x - 0.3 == y}, {x, y, z}]"
      )
      .unwrap(),
      "{}"
    );
  }

  /// The same circles with a different radius on the last one do touch.
  #[test]
  fn consistent_collinear_circle_system_keeps_its_solutions() {
    clear_state();
    assert_eq!(
      interpret(
        "Length[Quiet[Solve[{x^2 + y^2 == (0.7 + r)^2, \
         (x - 3)^2 + y^2 == (0.7 + r)^2, (x - 5)^2 + y^2 == (1.2 + r)^2}, \
         {x, y, r}]]]"
      )
      .unwrap(),
      "2"
    );
  }
}

mod solve_ratnz_only_for_polynomial_systems {
  use super::*;

  /// A machine-number exponent of a parameter (`a^0.5`) is no inexact
  /// coefficient: wolframscript solves such a cubic without Solve::ratnz,
  /// while one with machine coefficients still reports it.
  #[test]
  fn inexact_exponents_are_quiet() {
    let ratnz = |input: &str| {
      clear_state();
      interpret(input).unwrap();
      woxi::get_captured_messages_raw()
        .iter()
        .any(|m| m.contains("ratnz"))
    };
    assert!(!ratnz("Solve[z^3 + a^0.5 z + 1 == 0, z];"));
    assert!(!ratnz("Solve[z^3 + 0.5 a^0.5 z + 1 == 0, z];"));
    assert!(ratnz("Solve[z^3 + 0.5 a z + 1 == 0, z];"));
  }

  /// An exp-log equation with machine coefficients over the reals is
  /// solved for all its real roots, rounded as wolframscript's exact
  /// route rounds them, with Solve::ratnz
  /// (ContinuousStirredTankReactorThatLosesCooling).
  #[test]
  fn real_exp_log_equations() {
    let solve = |input: &str| {
      clear_state();
      let out = interpret(input).unwrap();
      let ratnz = woxi::get_captured_messages_raw()
        .iter()
        .any(|m| m.contains("ratnz"));
      (out, ratnz)
    };
    assert_eq!(
      solve("Solve[Exp[x] == 3.5 x, x, Reals]"),
      (
        "{{x -> 0.44654268551263593}, {x -> 1.8885974120298281}}".into(),
        true
      )
    );
    assert_eq!(
      solve("Solve[Log[x] == 0.2 x, x, Reals]"),
      (
        "{{x -> 1.2958555090953687}, {x -> 12.713206788867632}}".into(),
        true
      )
    );
    assert_eq!(
      solve("Solve[2.^x == x^2, x, Reals]"),
      (
        "{{x -> -0.766664695962123}, {x -> 2.}, {x -> 4.}}".into(),
        true
      )
    );
    assert_eq!(
      solve("Solve[Exp[x] (x - 1.5) == 0, x, Reals]"),
      ("{{x -> 1.5}}".into(), true)
    );
    assert_eq!(
      solve("Solve[Exp[x] == -1. - x^2, x, Reals]"),
      ("{}".into(), false)
    );
    assert_eq!(
      solve(
        "Solve[(70000000000/(E^(4330.045706038009/T)*(2 + \
         70000/E^(4330.045706038009/T))) + 3800*(325 - T) - \
         3000*(-350 + T))/15000 == 0, T, Reals]"
      ),
      ("{{T -> 365.49893230547883}}".into(), true)
    );
  }

  /// A univariate system (one unknown, any number of equations and
  /// inequalities, no parameters) is solved numerically without
  /// Solve::ratnz; systems in several unknowns still report it
  /// (TheobaldsNonagonToTriangleDissection).
  #[test]
  fn univariate_systems_are_quiet() {
    let ratnz = |input: &str| {
      clear_state();
      interpret(input).unwrap();
      woxi::get_captured_messages_raw()
        .iter()
        .any(|m| m.contains("ratnz"))
    };
    clear_state();
    assert_eq!(
      interpret("Solve[{x^2 == 2.5, x > 0}, x]").unwrap(),
      "{{x -> 1.5811388300841895}}"
    );
    assert!(!ratnz("Solve[{x^2 == 2.5, x > 0}, x];"));
    assert!(!ratnz("Solve[{x^2 == 2.5, x > 0}, {x}];"));
    assert!(!ratnz("Solve[{0.43 + (0.94 - 1.*t)^2 == 4.65, t > 0}, t];"));
    assert!(!ratnz("Solve[{x^2 == 2.25, x^3 == 3.375}, x];"));
    assert!(ratnz("Solve[{x^2 + y^2 == 1.5, x - y == 0.3}, {x, y}];"));
    assert!(ratnz("Solve[{x^2 + y == 2.5, y > 0, y == x}, {x, y}];"));
  }

  /// A system with machine exponents that are simple fractions (a
  /// Cobb-Douglas Lagrangian) is solved with exact exponents and
  /// numericized; it used to stop half-way with Solve::svars.
  #[test]
  fn simple_machine_exponents_in_systems() {
    assert_eq!(
      interpret(
        "z = 0.5 l^0.5 k^0.5 + m (2200 - 20 l - 50 k); \
         Solve[{D[z, k] == 0, D[z, l] == 0, D[z, m] == 0}, {l, k, m}]"
      )
      .unwrap(),
      "{{l -> 55., k -> 22., m -> 0.007905694150420948}}"
    );
    assert_eq!(
      interpret("Solve[{x^0.5 + y == 3, x - y == 1}, {x, y}]").unwrap(),
      "{{x -> 2.4384471871911697, y -> 1.4384471871911697}}"
    );
  }

  /// Rationalized machine numbers are binary fractions whose exact
  /// solutions are radicals of integers beyond the machine range: they used
  /// to evaluate to `0.` in machine arithmetic, so the exact solver dropped
  /// or duplicated roots of a two-circle system, and NSolve back-substituted
  /// into a circle with a numerically double root instead of the line
  /// through the intersections.
  #[test]
  fn huge_exact_coefficients() {
    assert_eq!(
      interpret(
        "r = Rationalize[#, 0] &; s = N[Solve[{x^2 + (r[-0.532088886237956] - \
         y)^2 == r[0.4679111137620437], (r[0.5652579374235682] - x)^2 + \
         (r[-0.32635182233306964] - y)^2 == r[0.05643698595227112]}, \
         {x, y}]]; Round[10^6 {x, y} /. s]"
      )
      .unwrap(),
      "{{524005, -92396}, {684040, -532089}}"
    );
    assert_eq!(
      interpret(
        "Length[NSolve[{x^2 + (-0.532088886237956 - y)^2 == \
         0.4679111137620437, (0.5652579374235682 - x)^2 + \
         (-0.32635182233306964 - y)^2 == 0.05643698595227112}, {x, y}]]"
      )
      .unwrap(),
      "2"
    );
  }

  #[test]
  fn norm_equations_are_quiet() {
    clear_state();
    interpret(
      "Solve[{Norm[{x, y}] == 1, Norm[{x, y} - {1, 1}] == 0.6}, {x, y}]",
    )
    .unwrap();
    assert!(
      !woxi::get_captured_messages_raw()
        .iter()
        .any(|m| m.contains("ratnz")),
      "{:?}",
      woxi::get_captured_messages_raw()
    );
    clear_state();
    interpret("Solve[{x^2 + y^2 == 1, (x - 1)^2 + (y - 1)^2 == 0.36}, {x, y}]")
      .unwrap();
    assert!(
      woxi::get_captured_messages_raw()
        .iter()
        .any(|m| m.starts_with("Solve::ratnz"))
    );
  }
}

mod solve_parametric_system_back_substitution {
  use super::*;

  fn input_form(code: &str) -> String {
    interpret(&format!("ToString[{code}, InputForm]")).unwrap()
  }

  // An elimination through a case split on a parameter factor (`a x == a
  // b`) left the triangular form's `y -> 1/x` beside `x -> b`.
  #[test]
  fn solved_unknown_is_put_into_the_other_values() {
    assert_eq!(
      input_form("Solve[{y == 1/x, a x == a b}, {x, y}]"),
      "{{x -> b, y -> b^(-1)}}"
    );
    assert_eq!(
      input_form("Solve[{y x == 1, a x == a b}, {x, y}]"),
      "{{x -> b, y -> b^(-1)}}"
    );
    assert_eq!(
      input_form("y /. First[Solve[{y == 1/x, a x == a b}, {x, y}]]"),
      "b^(-1)"
    );
    assert_eq!(
      input_form("Solve[{y == (x - b)^2/x^3, 3 a (x - b) == a x}, {x, y}]"),
      "{{x -> (3*b)/2, y -> 2/(27*b)}}"
    );
  }

  #[test]
  fn critical_point_of_a_cubic_equation_of_state() {
    assert_eq!(
      input_form(
        "Solve[{2 a/v^3 - R T/(v - b)^2 == 0, -6 a/v^4 + 2 R T/(v - b)^3 == 0}, {v, T}]"
      ),
      "{{v -> 3*b, T -> (8*a)/(27*b*R)}}"
    );
  }

  // `y -> 0` with `x -> 2 b` solves `y == b/x` only when `b == 0`.
  #[test]
  fn solution_failing_for_generic_parameters_is_dropped() {
    assert_eq!(
      input_form("Solve[{y == b/x, a x == 2 a b}, {y, x}]"),
      "{{y -> 1/2, x -> 2*b}}"
    );
  }
}

mod solve_system_rejects_invalid_candidates {
  use super::*;

  // A solution whose check against an equation leaves an exact zero not
  // written as 0 (`-g + 2 g/(2 + g) + g^2/(2 + g)`) is kept: that Equal is
  // True, not False.
  #[test]
  fn exact_zero_check_keeps_the_solution() {
    assert_eq!(
      interpret(
        "-GoldenRatio + 2 GoldenRatio/(2 + GoldenRatio) + GoldenRatio^2/(2 + GoldenRatio) == 0"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "N[{x, y} /. First[Solve[{2 x + y GoldenRatio - GoldenRatio == 0, x == y}, {x, y}]]]"
      )
      .unwrap(),
      "{0.4472135954999579, 0.4472135954999579}"
    );
    assert_eq!(
      interpret(
        "N[{x, y, t} /. First[Solve[{(x - 1) Sqrt[2] + (y - 2) GoldenRatio == 0, x == 1 + t, y == 1 + 2 t}, {x, y, t}]]]"
      )
      .unwrap(),
      "{1.3479432320121685, 1.6958864640243367, 0.3479432320121684}"
    );
  }

  // A leading coefficient that is zero in value does not set the divisor's
  // degree (it used to be divided by).
  #[test]
  fn exact_zero_leading_coefficient() {
    assert_eq!(
      interpret(
        "PolynomialRemainder[x^2 + 1, ((1 + Sqrt[2])^2 - 3 - 2 Sqrt[2]) x^2 + x + 2, x]"
      )
      .unwrap(),
      "5"
    );
  }

  // Like terms written with operator nodes and with calls combine.
  #[test]
  fn like_terms_over_radical_bases_combine() {
    assert_eq!(
      interpret(
        "Sqrt[2 + GoldenRatio] x/(1 + y)^2 - 3 (2 + GoldenRatio)^(1/2) x (1 + y)^-2 + 2 x Sqrt[2 + GoldenRatio]/(1 + y)^2"
      )
      .unwrap(),
      "0"
    );
  }

  // An elimination through a fractional power must not report an infinite
  // candidate, nor one (`p -> 0`, `t -> 405`) that fails `p == t^(-7/2)`.
  #[test]
  fn no_infinite_or_failing_candidates() {
    clear_state();
    assert_eq!(
      interpret(
        "{FreeQ[Solve[{1 == u*t/p, 1000*(t - 400) == (10000 - u^2)/2, \
         t == p^(-2/7)}, {p, u, t}], ComplexInfinity], \
         MemberQ[Solve[{u == p/t, 1000*(t - 400) == (10000 - u^2)/2, \
         p == t^(-7/2)}, {p, u, t}], {p -> 0, __}]}"
      )
      .unwrap(),
      "{True, False}"
    );
  }
}

mod machine_radical_equations {
  use super::*;

  // A machine-number equation with a radical term next to a square of the
  // unknown was taken for a quadratic, dropping the radical term.
  #[test]
  fn radical_term_is_not_dropped_as_a_quadratic() {
    clear_state();
    assert_eq!(
      interpret("Solve[r^2 - 12 Sqrt[2. + r^2] == 3, r]").unwrap(),
      "{{r -> -12.322235627076532}, {r -> 12.322235627076532}}"
    );
    assert_eq!(
      interpret("Solve[r - 12 Sqrt[1. + r^2] == 3, r]").unwrap(),
      "{}"
    );
  }

  // Squaring a sum of two radicals with machine coefficients cancels the
  // squares of the unknown only up to round-off; the residue raised the
  // degree and lost every real root.
  #[test]
  fn two_radicals_with_machine_coefficients() {
    clear_state();
    assert_eq!(
      interpret(
        "s = r /. NSolve[Sqrt[(-1.5 + 0.48 r)^2 + (-7. + 0.88 r)^2] + \
         Sqrt[(-3. + 0.48 r)^2 + (0.88 r)^2] == 9.84, r]; \
         {Length[s], Max[Abs[Sqrt[(-1.5 + 0.48 s)^2 + (-7. + 0.88 s)^2] + \
         Sqrt[(-3. + 0.48 s)^2 + (0.88 s)^2] - 9.84]] < 10^-9}"
      )
      .unwrap(),
      "{2, True}"
    );
  }

  // wolframscript lists the real roots of a machine-number radical
  // equation descending, so `First` of the positive ones is the larger.
  #[test]
  fn roots_of_a_machine_radical_equation_descend() {
    clear_state();
    assert_eq!(
      interpret(
        "Round[10^6 (r /. NSolve[Sqrt[(0.5 r - 1)^2 + 4] + Sqrt[r^2 + 1] \
         == 6, r])]"
      )
      .unwrap(),
      "{3694930, -2726456}"
    );
    assert_eq!(
      interpret(
        "Round[10^6 First[Select[r /. NSolve[Sqrt[(-1.5 + 0.48 r)^2 + \
         (-7. + 0.88 r)^2] + Sqrt[(-3. + 0.48 r)^2 + (0.88 r)^2] == 9.84, \
         r], Positive]]] > 10^6"
      )
      .unwrap(),
      "True"
    );
  }
}

mod nsolve_drops_extraneous_radical_solutions {
  use super::*;

  // A sum with terms that are no integer power of the unknown (`y^2 Sqrt[1
  // + y^2]`) was read as a cubic whose terms were dropped; its vanishing
  // leading coefficient gave three ComplexInfinity "roots", and NSolve then
  // reported none. The squared equation's imaginary candidates do not hold.
  #[test]
  fn radical_equation_with_an_irrational_constant() {
    clear_state();
    // Sorted and rounded: wolframscript lists the positive root first here
    // and differs in the last digits (see conformance_gaps.md).
    assert_eq!(
      interpret(
        "Round[10^12 Sort[y /. NSolve[y^2 + 1/Sqrt[2] == 1/Sqrt[1 + y^2], y]]]"
      )
      .unwrap(),
      "{-451861504730, 451861504730}"
    );
    assert_eq!(
      interpret(
        "s = y /. NSolve[y^2/32 + 1/Sqrt[1 + Cot[Pi/4]^2] == \
         1/Sqrt[1 + (y/12)^2], y]; \
         {Length[s], Max[Abs[s^2/32 + 1/Sqrt[2] - 1/Sqrt[1 + (s/12)^2]]] \
         < 10^-12}"
      )
      .unwrap(),
      "{2, True}"
    );
  }

  /// A polynomial with surd coefficients and no closed-form roots is
  /// solved with numericized coefficients, complex roots included (the
  /// bracketing search used to report only the real ones).
  #[test]
  fn polynomial_with_surd_coefficients_keeps_complex_roots() {
    clear_state();
    assert_eq!(
      interpret("Round[10^6 (y /. NSolve[y^6 + Sqrt[2] y^4 - 1 == 0, y])]")
        .unwrap(),
      "{-830339, -276125 - 1062112*I, -276125 + 1062112*I, \
       276125 - 1062112*I, 276125 + 1062112*I, 830339}"
    );
    assert_eq!(
      interpret("Length[NSolve[y^6 + Sqrt[2] y^4 - 1 == 0, y, Reals]]")
        .unwrap(),
      "2"
    );
  }

  #[test]
  fn solve_reports_no_infinite_roots_for_a_radical_sum() {
    clear_state();
    assert_eq!(
      interpret(
        "FreeQ[Solve[y^2 + Sqrt[2] == 1/Sqrt[1 + y^2], y], ComplexInfinity]"
      )
      .unwrap(),
      "True"
    );
  }

  // The Malfatti circles of a triangle: squaring the radicals away gave an
  // answer whose `Sqrt` terms have the wrong sign. NSolve checks its numeric
  // solutions against the equations as written and searches numerically
  // when none holds. wolframscript: h -> 1.150959189917622 (one solution).
  #[test]
  fn malfatti_system() {
    clear_state();
    assert_eq!(
      interpret(
        "a = {-1., -1.}; b = {1., 0.}; c = {0., 1.}; \
         {ab, ac, bc} = Norm /@ {a - b, a - c, b - c}; \
         al = VectorAngle[b - a, c - a]; be = VectorAngle[c - b, a - b]; \
         ga = VectorAngle[a - c, b - c]; \
         sol = NSolve[{h + 2 Sqrt[r1 r2] + k == ab, \
         h + 2 Sqrt[r1 r3] + l == ac, k + 2 Sqrt[r2 r3] + l == bc, \
         r1 == Tan[al/2] h, r2 == Tan[be/2] k, r3 == Tan[ga/2] l}, \
         {h, k, l, r1, r2, r3}]; \
         {Length[sol], Abs[(h /. First[sol]) - 1.150959189917622] < 10^-9}"
      )
      .unwrap(),
      "{1, True}"
    );
  }

  // A root of a polynomial with large coefficients leaves a rounding
  // residual far above 1; it is judged against the size of the terms that
  // cancel, so it is kept. Regression: the quartic secular equation of the
  // Rayleigh-Ritz Demonstration lost all four roots.
  #[test]
  fn roots_of_a_large_coefficient_polynomial_are_kept() {
    clear_state();
    assert_eq!(
      interpret(
        "h[a_, m_, n_] := -((((1/m + 1/n) a)^(-m - n)) (-m (-1 + n) n \
         (-2 + a) + m^3 a + (-1 + n) n^2 a - m^2 (n (-2 + a) + a)) \
         (-2 + m + n)!)/(2 m n); \
         s[a_, m_, n_] := (((1/m + 1/n) a)^(-1 - m - n)) (m + n)!; \
         mat = Table[h[0.5, m, n] - l s[0.5, m, n], {m, 4}, {n, 4}]; \
         sol = l /. NSolve[Det[mat] == 0, l]; \
         {Length[sol], Abs[First[sol] + 0.40319833706648545] < 10^-12}"
      )
      .unwrap(),
      "{4, True}"
    );
  }
}

mod reduce_univariate_polynomial_inequalities {
  use super::*;

  // An inequality restricts the variable to the reals: complex roots of
  // the equation are dropped, without ::nord messages.
  #[test]
  fn equation_with_an_inequality_drops_complex_roots() {
    clear_state();
    let r =
      woxi::interpret_with_stdout("Reduce[x^4 == 16 && x > 0, x]").unwrap();
    assert_eq!(r.result, "x == 2");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
    let r =
      woxi::interpret_with_stdout("Solve[x^4 == 16 && x > 0, x]").unwrap();
    assert_eq!(r.result, "{{x -> 2}}");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }

  // Any polynomial in one variable with numeric coefficients: its real
  // roots split the line, and runs of pieces where it holds are joined in
  // Wolfram's interval form.
  #[test]
  fn exact_coefficients() {
    clear_state();
    assert_eq!(
      interpret(
        "{Reduce[t/2 + 7/25 >= 0, t], Reduce[x^3/2 - x > 0, x], \
         Reduce[x^2 - 1/4 < 0, x], Reduce[(x - 1)^2 > 0, x], \
         Reduce[(x - 1)^2 (x - 2) >= 0, x], Reduce[x^2 + 1 > 0, x], \
         Reduce[x^2 + 1 > 0, x, Reals], Reduce[x^2 + 1 < 0, x]}"
      )
      .unwrap(),
      "{t >= -14/25, Inequality[-Sqrt[2], Less, x, Less, 0] || x > Sqrt[2], \
       Inequality[-1/2, Less, x, Less, 1/2], x < 1 || x > 1, \
       x == 1 || x >= 2, Element[x, Reals], True, False}"
    );
  }

  // A rational function also splits the line at its poles, where it never
  // holds.
  #[test]
  fn rational_functions() {
    clear_state();
    assert_eq!(
      interpret(
        "{Reduce[1/x > 2, x], Reduce[(x - 1)/(x + 2) >= 0, x], \
         Reduce[x/(x^2 - 4) <= 0, x], Reduce[(x^2 - 1)/x < 0, x]}"
      )
      .unwrap(),
      "{Inequality[0, Less, x, Less, 1/2], x < -2 || x >= 1, \
       x < -2 || Inequality[0, LessEqual, x, Less, 2], \
       x < -1 || Inequality[0, Less, x, Less, 1]}"
    );
  }

  // Machine coefficients are rationalized, reduced exactly and numericized
  // with Reduce::ratnz; a root at zero stays exact.
  #[test]
  fn inexact_coefficients() {
    clear_state();
    assert_eq!(
      interpret(
        "Quiet[{Reduce[0.2244994432064365*t + 0.28 >= 0, t], \
         Reduce[x^2 < 2., x], Reduce[x^2 - 2. x > 0, x], \
         Reduce[0.5 t > 1 && t < 5., t]}]"
      )
      .unwrap(),
      "{t >= -1.247219128924647, \
       Inequality[-1.4142135623730951, Less, x, Less, 1.4142135623730951], \
       x < 0 || x > 2., Inequality[2., Less, t, Less, 5.]}"
    );
    clear_state();
    interpret("Reduce[x^2 < 2., x]").unwrap();
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.starts_with("Reduce::ratnz")),
      "{msgs:?}"
    );
  }
}

// `Element[Piecewise[…], Reals]` holds where the applicable branch is real;
// an `Indeterminate` branch never is. It used to stay unevaluated.
mod reduce_piecewise_in_reals {
  use super::*;

  #[test]
  fn indeterminate_kinks_are_excluded() {
    assert_eq!(
      interpret(
        "r = Reduce[Element[D[Max[(10 - q)/2, (18 - q)/5, (28 - q)/7], q], \
         Reals], q]; {r, Reduce[!r && q > 0, q]}"
      )
      .unwrap(),
      "{q < 14/5 || q > 14/5, q == 14/5}"
    );
  }
}

// A comparison against `±Infinity` used to fold the variable into the
// infinity and return a statement without it (`-Infinity < 0`).
mod reduce_infinite_bounds {
  use super::*;

  #[test]
  fn always_true_over_reals() {
    assert_eq!(
      interpret(
        "{Reduce[-Infinity < x, x, Reals], Reduce[x < Infinity, x, Reals], \
         Reduce[x <= Infinity, x, Reals], Reduce[-Infinity < x^2 + 1, x, \
         Reals], Reduce[-Infinity < x < Infinity, x, Reals]}"
      )
      .unwrap(),
      "{True, True, True, True, True}"
    );
  }

  #[test]
  fn never_true() {
    assert_eq!(
      interpret(
        "{Reduce[x > Infinity, x, Reals], Reduce[x >= Infinity, x, Reals], \
         Reduce[x > Infinity, x], Reduce[x == Infinity, x, Reals]}"
      )
      .unwrap(),
      "{False, False, False, False}"
    );
  }

  #[test]
  fn real_domain_of_the_other_side() {
    assert_eq!(
      interpret(
        "{Reduce[1/x > -Infinity, x, Reals], Reduce[Sqrt[x] > -Infinity, x, \
         Reals], Reduce[Log[x - 1] + 1/x < Infinity, x, Reals]}"
      )
      .unwrap(),
      "{x < 0 || x > 0, x >= 0, x > 1}"
    );
  }

  #[test]
  fn no_domain_linear() {
    assert_eq!(
      interpret("{Reduce[-Infinity < x, x], Reduce[2 x + 1 > -Infinity, x]}")
        .unwrap(),
      "{Element[x, Reals], Element[x, Reals]}"
    );
  }

  #[test]
  fn chained_infinite_end_drops_out() {
    assert_eq!(
      interpret(
        "{Reduce[-Infinity < x < 3, x, Reals], Reduce[0 <= x < Infinity, x, \
         Reals], Reduce[x < Infinity && x > 2, x, Reals]}"
      )
      .unwrap(),
      "{x < 3, x >= 0, x > 2}"
    );
  }
}

// Linear conditions over `Reals` came back as the conjunction given, not
// in cylindrical form: `x > 1 && x == 3` stayed as written, `x != 1` too.
mod reduce_linear_reals_cylindrical {
  use super::*;

  #[test]
  fn equation_absorbs_compatible_bound() {
    assert_eq!(
      interpret("Reduce[x > 1 && x == 3, x, Reals]").unwrap(),
      "x == 3"
    );
  }

  #[test]
  fn excluded_points_split_the_line() {
    assert_eq!(
      interpret(
        "{Reduce[x != 1, x, Reals], Reduce[x != 1 && x != 2, x, Reals], \
         Reduce[x > 0 && x != 1, x, Reals]}"
      )
      .unwrap(),
      "{x < 1 || x > 1, x < 1 || Inequality[1, Less, x, Less, 2] || x > 2, \
       Inequality[0, Less, x, Less, 1] || x > 1}"
    );
  }

  #[test]
  fn bounds_follow_variable_order() {
    assert_eq!(
      interpret("Reduce[x + y > 1 && x < 2, {x, y}, Reals]").unwrap(),
      "x < 2 && y > 1 - x"
    );
  }
}

// `Backsubstitution -> True` and equations between lists (`{a, b} == 0`)
// used to leave Reduce unevaluated.
mod reduce_backsubstitution_and_list_equations {
  use super::*;

  #[test]
  fn backsubstitution_option() {
    assert_eq!(
      interpret(
        "Reduce[{{x - 1, y - 2} == 0, 0 <= x <= 3}, {x, y}, Reals, \
         Backsubstitution -> True]"
      )
      .unwrap(),
      "x == 1 && y == 2"
    );
    assert_eq!(
      interpret(
        "Reduce[x^2 == a && y == x + 1, {x, y}, Backsubstitution -> True]"
      )
      .unwrap(),
      "(x == -Sqrt[a] && y == 1 - Sqrt[a]) || (x == Sqrt[a] && y == 1 + Sqrt[a])"
    );
  }

  // Reduce does not pass on Solve's caveats about its intermediate steps.
  #[test]
  fn no_solve_messages() {
    clear_state();
    interpret("Reduce[x^2 == a && y == x + 1, {x, y}];").unwrap();
    assert!(
      !woxi::get_captured_messages_raw()
        .iter()
        .any(|m| m.starts_with("Solve::")),
      "{:?}",
      woxi::get_captured_messages_raw()
    );
  }
}

mod reduce_generalized_variables {
  use super::*;

  // Reduce treats an indexed variable like `m[1]` as an unknown, as Solve
  // does.
  #[test]
  fn indexed_variables() {
    clear_state();
    assert_eq!(
      interpret(
        "{Reduce[m[1] == 1, {m[1]}], Reduce[x == 1, {m[1]}], \
         Reduce[False, m[1]], ToRules[Reduce[True, {m[1, 1], m[1, 2]}]]}"
      )
      .unwrap(),
      "{m[1] == 1, x == 1, False, {}}"
    );
    assert_eq!(
      interpret("Reduce[m[1]^2 < 1, m[1]] // InputForm // ToString").unwrap(),
      "Inequality[-1, Less, m[1], Less, 1]"
    );
  }
}

mod rsolve {
  use super::*;

  // Regression for #4011: a chained initial condition is one condition per
  // link. The result is compared by value, since its form differs from
  // wolframscript's (see conformance_gaps.md).
  #[test]
  fn chained_initial_condition() {
    assert_eq!(
      interpret(
        "sol = RSolve[{a[n] == a[n - 1] + 2 a[n - 2], a[0] == a[1] == 1}, \
         a[n], n]; Table[Expand[a[n] /. First[sol]], {n, 0, 5}]"
      )
      .unwrap(),
      "{1, 1, 3, 5, 11, 21}"
    );
  }

  // The Riccati recurrence k0 + k1 x[n] + k2 x[n+1] + x[n] x[n+1] == 0. Its
  // closed form is written differently from wolframscript's, but C[1] means
  // the same (which root it goes with differs between numeric and symbolic
  // coefficients there, and here), and the continuation to real n agrees.
  #[test]
  fn riccati_recurrence() {
    let numeric = "s = RSolve[0.4 + 0.6666666666666666 x[n] - 2.177777777777778 x[n + 1] + \
                   x[n] x[n + 1] == 0, x[n], n]; ";
    assert_eq!(
      interpret(&format!(
        "{numeric}Round[Chop[N[Table[x[n] /. s[[1]] /. C[1] -> c, {{c, {{0, 1, -2.5}}}}, \
         {{n, {{0, 3}}}}]]], 10.^-6]"
      ))
      .unwrap(),
      "{{1.1689129999999999, 1.1689129999999999}, {0.635417, 0.411329}, {0.109231, 0.31088}}"
    );
    // With an initial value.
    assert_eq!(
      interpret(
        "s = RSolve[{2 + 3 x[n] - 4 x[n + 1] + x[n] x[n + 1] == 0, x[0] == 1/2}, \
         x[n], n]; Round[Re[N[Table[x[n] /. s[[1]], {n, 0, 4}]]], 10.^-9]"
      )
      .unwrap(),
      "{0.5, 1., 1.666666667, 3., 11.}"
    );
    // Symbolic coefficients put C[1] on the other root, and a real n gives
    // a real value.
    let symbolic = "s = RSolve[x[n + 1] x[n] + a x[n + 1] + b x[n] + c == 0, x[n], n]; \
                    {a, b, c} = {-2.177777777777778, 0.6666666666666666, 0.4}; ";
    assert_eq!(
      interpret(&format!(
        "{symbolic}Round[N[{{x[n] /. s[[1]] /. {{C[1] -> 0, n -> 2}}, \
         x[n] /. s[[1]] /. {{C[1] -> 2, n -> 1}}, \
         x[n] /. s[[1]] /. {{C[1] -> 1, n -> 1.5}}}}], 10.^-6]"
      ))
      .unwrap(),
      "{0.342198, 0.653555, 0.49346399999999996}"
    );
  }

  #[test]
  fn constant_coeff_second_order() {
    assert_eq!(
      interpret("RSolve[{a[n + 2] == a[n], a[0] == 1, a[1] == 4}, a, n]")
        .unwrap(),
      "{{a -> Function[{n}, (5 - 3*(-1)^n)/2]}}"
    );
  }

  // Repeated characteristic root with initial conditions: the basis is
  // r^n, n r^n, so the linear system uses n^mult * r^n columns.
  #[test]
  fn repeated_root_double_two() {
    assert_eq!(
      interpret(
        "RSolve[{a[n] == 4 a[n-1] - 4 a[n-2], a[1] == 2, a[2] == 8}, a[n], n]"
      )
      .unwrap(),
      "{{a[n] -> 2^n*n}}"
    );
  }

  #[test]
  fn repeated_root_double_three() {
    assert_eq!(
      interpret(
        "RSolve[{a[n] == 6 a[n-1] - 9 a[n-2], a[1] == 3, a[2] == 18}, a[n], n]"
      )
      .unwrap(),
      "{{a[n] -> 3^n*n}}"
    );
  }

  // Repeated root r = 1 (1^n = 1) yields a polynomial in n.
  #[test]
  fn repeated_root_unity_linear() {
    assert_eq!(
      interpret(
        "RSolve[{a[n] == 2 a[n-1] - a[n-2], a[0] == 1, a[1] == 3}, a[n], n]"
      )
      .unwrap(),
      "{{a[n] -> 1 + 2*n}}"
    );
    assert_eq!(
      interpret(
        "RSolve[{a[n] == 2 a[n-1] - a[n-2], a[1] == 1, a[2] == 2}, a[n], n]"
      )
      .unwrap(),
      "{{a[n] -> n}}"
    );
  }

  // First-order arithmetic progression a[n] == a[n-1] + d (constant step d).
  // General solution d*n + C[1]; with one initial condition, the specific
  // value v + d*(n - k0).
  #[test]
  fn arithmetic_progression_general() {
    assert_eq!(
      interpret("RSolve[a[n] == a[n-1] + 1, a[n], n]").unwrap(),
      "{{a[n] -> n + C[1]}}"
    );
    assert_eq!(
      interpret("RSolve[a[n] == a[n-1] + 2, a[n], n]").unwrap(),
      "{{a[n] -> 2*n + C[1]}}"
    );
    assert_eq!(
      interpret("RSolve[a[n] == a[n-1] - 1, a[n], n]").unwrap(),
      "{{a[n] -> -n + C[1]}}"
    );
    // Symbolic step, and the forward-shift spelling a[n+1] == a[n] + 3.
    assert_eq!(
      interpret("RSolve[a[n] == a[n-1] + k, a[n], n]").unwrap(),
      "{{a[n] -> k*n + C[1]}}"
    );
    assert_eq!(
      interpret("RSolve[a[n+1] == a[n] + 3, a[n], n]").unwrap(),
      "{{a[n] -> 3*n + C[1]}}"
    );
  }

  #[test]
  fn arithmetic_progression_with_initial_condition() {
    assert_eq!(
      interpret("RSolve[{a[n] == a[n-1] + 1, a[0] == 0}, a[n], n]").unwrap(),
      "{{a[n] -> n}}"
    );
    assert_eq!(
      interpret("RSolve[{a[n] == a[n-1] + 2, a[1] == 3}, a[n], n]").unwrap(),
      "{{a[n] -> 1 + 2*n}}"
    );
    assert_eq!(
      interpret("RSolve[{a[n] == a[n-1] + 5, a[2] == 10}, a[n], n]").unwrap(),
      "{{a[n] -> 5*n}}"
    );
    assert_eq!(
      interpret("RSolve[{a[n] == a[n-1] + d, a[0] == c}, a[n], n]").unwrap(),
      "{{a[n] -> c + d*n}}"
    );
  }

  // Equations may be joined with `&&` instead of a list; the conjunction is
  // flattened and solved identically, matching wolframscript.
  #[test]
  fn conditions_joined_with_and() {
    assert_eq!(
      interpret("RSolve[a[n] == a[n-1] + 1 && a[1] == 1, a[n], n]").unwrap(),
      "{{a[n] -> n}}"
    );
    assert_eq!(
      interpret("RSolve[a[n] == 2 a[n-1] && a[0] == 1, a[n], n]").unwrap(),
      "{{a[n] -> 2^n}}"
    );
    // Three conjuncts: recurrence plus two initial conditions.
    assert_eq!(
      interpret(
        "RSolve[a[n] == 4 a[n-1] - 4 a[n-2] && a[1] == 2 && a[2] == 8, a[n], n]"
      )
      .unwrap(),
      "{{a[n] -> 2^n*n}}"
    );
    // RSolveValue accepts the conjunction form too (it delegates to RSolve).
    assert_eq!(
      interpret("RSolveValue[a[n] == 2 a[n-1] && a[0] == 1, a[n], n]").unwrap(),
      "2^n"
    );
  }

  // An index-dependent forcing term (a[n-1] + n) is not yet closed-formed
  #[test]
  fn index_dependent_forcing_stays_unevaluated() {
    assert_eq!(
      interpret("RSolve[a[n] == a[n-1] + n, a[n], n]").unwrap(),
      "RSolve[a[n] == n + a[-1 + n], a[n], n]"
    );
  }

  // A first-order linear recurrence with any constant coefficient and
  // forcing, symbolic ones included (PayThePoints' loan balance)
  #[test]
  fn first_order_linear_with_constant_coefficients() {
    assert_eq!(
      interpret("RSolve[a[n] == 3 a[n-1] + 1, a[n], n]").unwrap(),
      "{{a[n] -> (3^n*(1 - 3^(-n)))/2 + 3^(-1 + n)*C[1]}}"
    );
    assert_eq!(
      interpret("RSolve[a[n + 1] == c a[n] + d, a[n], n]").unwrap(),
      "{{a[n] -> (c^n*(1 - c^(-n))*d)/(-1 + c) + c^(-1 + n)*C[1]}}"
    );
    assert_eq!(
      interpret("RSolve[{a[n] == c a[n - 1] + d, a[1] == 5}, a[n], n]")
        .unwrap(),
      "{{a[n] -> (-5*c^n + 5*c^(1 + n) - c*d + c^n*d)/((-1 + c)*c)}}"
    );
    assert_eq!(
      interpret("RSolve[{2 a[n + 1] == 6 a[n] + 4, a[2] == 1}, a[n], n]")
        .unwrap(),
      "{{a[n] -> (-9 + 2*3^n)/9}}"
    );
    assert_eq!(
      interpret("RSolve[{p[0] == p0, p[t + 1] == (1 + r) p[t] - k}, p[t], t]")
        .unwrap(),
      "{{p[t] -> (k - k*(1 + r)^t + p0*r*(1 + r)^t)/r}}"
    ); // Machine coefficients solve too, to the same values
    assert_eq!(
      interpret(
        "Chop[(p[t] /. RSolve[{p[0] == 100000, p[t + 1] == 1.05 p[t] - k}, p[t], t][[1]] /. {t -> 3, k -> 5000}) - 100000.]"
      )
      .unwrap(),
      "0"
    );
  }

  // A linear equation whose coefficients hold a huge power of a sum is read
  // off without expanding it (a 30-year monthly loan: (12 + r)^360)
  #[test]
  fn linear_equation_with_a_huge_power_is_solved_without_expanding() {
    assert!(
      interpret("k /. First[Solve[1000 (1 + r/12)^360 + 12 k (1 - (1 + r/12)^360)/r == 0, k]] /. r -> 0.06")
        .unwrap()
        .parse::<f64>()
        .map(|v| (v - 5.99550525).abs() < 1e-6)
        .unwrap()
    );
  }
}

mod full_simplify {
  use super::*;

  // FullSimplify runs Simplify's closing rewrites (integer-base log merging,
  // Boolean minimization), with or without assumptions, so it is never
  // weaker than Simplify (issue #3694). All wolframscript-verified.
  #[test]
  fn never_weaker_than_simplify() {
    for (input, expected) in [
      ("FullSimplify[Log[2] + Log[3] - Log[6]]", "0"),
      ("FullSimplify[Log[2] + Log[3]]", "Log[6]"),
      ("FullSimplify[2 Log[2]]", "Log[4]"),
      ("FullSimplify[Log[10] - Log[5]]", "Log[2]"),
      ("FullSimplify[x + Log[2] + Log[3] - Log[6]]", "x"),
      ("FullSimplify[3 Log[2] - Log[8] + y]", "y"),
      (
        "FullSimplify[{Log[4] - 2 Log[2], Log[8] - Log[2]}]",
        "{0, Log[4]}",
      ),
      ("FullSimplify[a && a]", "a"),
      ("FullSimplify[Log[2] + Log[3] - Log[6], x > 0]", "0"),
      ("Simplify[Log[2] + Log[3] - Log[6], x > 0]", "0"),
      ("Simplify[{Log[2] + Log[3], a && a}]", "{Log[6], a}"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // Univariate integer polynomials: Factor wins when no more expensive by
  // SimplifyCount, then the remaining polynomials take their cheapest
  // nested Horner form. All wolframscript-verified (differential fuzzer,
  // seed 20261010).
  #[test]
  fn polynomial_factor_or_horner() {
    for (input, expected) in [
      ("1 - 2x - 3x^2", "-((1 + x)*(-1 + 3*x))"),
      ("1 + 2x - 3x^2", "1 + (2 - 3*x)*x"),
      ("1 - 2x + 3x^2", "1 + x*(-2 + 3*x)"),
      ("6 - 5x + x^2", "(-3 + x)*(-2 + x)"),
      ("-6 + 5x - x^2", "-((-3 + x)*(-2 + x))"),
      ("2 + 3x + x^2", "(1 + x)*(2 + x)"),
      ("x^2 + x", "x*(1 + x)"),
      ("1 - x^2", "1 - x^2"),
      ("1 + x + x^2", "1 + x + x^2"),
      (
        "1 + 2x + 3x^2 + 4x^3 + 5x^4",
        "1 + x*(2 + x*(3 + x*(4 + 5*x)))",
      ),
      ("1 + 2x^2 + 3x^3", "1 + x^2*(2 + 3*x)"),
      ("1 + 2x + 3x^3", "1 + 2*x + 3*x^3"),
      ("2x + 3x^2 + 5x^3", "x*(2 + x*(3 + 5*x))"),
      ("2 - 5x + 2x^2 + x^3", "(-1 + x)*(-2 + x*(3 + x))"),
      ("1 + x - x^2 - x^3", "-((-1 + x)*(1 + x)^2)"),
      ("-1 - 2x - 3x^2", "-1 - x*(2 + 3*x)"),
      ("1 + 2x - 3x^2 - 4x^3", "1 + x*(2 - x*(3 + 4*x))"),
      ("1 - x + x^2 - x^3 + 2 x^4", "1 + x*(-1 + x - x^2 + 2*x^3)"),
      ("2 + 4x + 6x^2", "2 + 4*x + 6*x^2"),
      ("-2 - 4x - 6x^2", "-2*(1 + x*(2 + 3*x))"),
      ("100 + 200x + 300x^2", "100*(1 + x*(2 + 3*x))"),
      ("2x + 2", "2*(1 + x)"),
      ("-3 + 2x - x^2", "-3 - (-2 + x)*x"),
      ("5 + 6x - 3x^2", "5 - 3*(-2 + x)*x"),
      ("4 + x - 6x^2 + 3x^3", "4 + x + 3*(-2 + x)*x^2"),
      ("-1 + x - x^2 + 2x^3", "-1 + x - x^2 + 2*x^3"),
      ("1 - 5x - 4x^2 + x^3", "1 + (-5 + x)*x*(1 + x)"),
      ("-1 - 2x - 3x^2 + 6x^3", "(-1 + x)*(1 + 3*x + 6*x^2)"),
      (
        "4 + 3x - 6x^2 + 3x^3 + 3x^4",
        "4 + 3*x*(1 + x*(-2 + x + x^2))",
      ),
      ("7x^2 + x^3 - 3x^4", "x^2*(7 + x - 3*x^2)"),
      ("5x^2 + 9x^3 + 7x^4 - 4x^5", "x^2*(5 + x*(9 + (7 - 4*x)*x))"),
      ("-7x + 5x^2 - 4x^5", "x*(-7 + 5*x - 4*x^4)"),
    ] {
      assert_eq!(
        interpret(&format!("FullSimplify[{input}]")).unwrap(),
        expected,
        "{input}"
      );
    }
  }

  // FullSimplify starts from the Simplify result, so a quotient keeps the
  // expanded denominator Simplify chose.
  #[test]
  fn quotient_keeps_simplify_denominator() {
    assert_eq!(
      interpret("FullSimplify[(-4 + 2x + 4x^2)/(-2 - 5x - 3x^2)]").unwrap(),
      "(-2*(-2 + x + 2*x^2))/(2 + 5*x + 3*x^2)"
    );
  }

  // Full Factor, not FactorSquareFree, and FactorTerms only on a strict win.
  #[test]
  fn multivariate_factor() {
    assert_eq!(
      interpret("FullSimplify[x^2 - y^2]").unwrap(),
      "(x - y)*(x + y)"
    );
    assert_eq!(
      interpret("FullSimplify[x^2 y - y^3]").unwrap(),
      "(x - y)*y*(x + y)"
    );
    assert_eq!(
      interpret("FullSimplify[x^2 - 4 y^2]").unwrap(),
      "x^2 - 4*y^2"
    );
  }

  // Arguments of function calls are simplified when that is strictly
  // cheaper; a tie keeps the argument.
  #[test]
  fn simplifies_function_arguments() {
    assert_eq!(
      interpret("FullSimplify[Sin[x^2 + 2x + 1]]").unwrap(),
      "Sin[(1 + x)^2]"
    );
    assert_eq!(
      interpret("FullSimplify[Sin[x] + Sin[1 + 2x + 3x^2]]").unwrap(),
      "Sin[x] + Sin[1 + x*(2 + 3*x)]"
    );
    assert_eq!(
      interpret("FullSimplify[Exp[1 + 2x + 3x^2]]").unwrap(),
      "E^(1 + x*(2 + 3*x))"
    );
    assert_eq!(
      interpret("FullSimplify[a/Sin[1 + 2x + x^2]]").unwrap(),
      "a*Csc[(1 + x)^2]"
    );
    assert_eq!(
      interpret("FullSimplify[f[6 - 5x + x^2]]").unwrap(),
      "f[6 - 5*x + x^2]"
    );
    assert_eq!(
      interpret("FullSimplify[Hold[x^2 + 2x + 1]]").unwrap(),
      "Hold[x^2 + 2*x + 1]"
    );
  }

  #[test]
  fn algebraic_factoring() {
    assert_eq!(
      interpret("FullSimplify[x^2 + 2*x + 1]").unwrap(),
      "(1 + x)^2"
    );
  }

  #[test]
  fn trig_identity() {
    assert_eq!(interpret("FullSimplify[Sin[x]^2 + Cos[x]^2]").unwrap(), "1");
  }

  // Denesting nested radicals: Sqrt[a + b Sqrt[c]] -> Sqrt[d] +/- Sqrt[e]
  // when a^2 - b^2 c is a perfect square.
  #[test]
  fn denest_two_surds() {
    assert_eq!(
      interpret("FullSimplify[Sqrt[5 + 2 Sqrt[6]]]").unwrap(),
      "Sqrt[2] + Sqrt[3]"
    );
  }

  #[test]
  fn denest_integer_plus_surd() {
    assert_eq!(
      interpret("FullSimplify[Sqrt[3 + 2 Sqrt[2]]]").unwrap(),
      "1 + Sqrt[2]"
    );
  }

  #[test]
  fn denest_with_coefficient_four() {
    assert_eq!(
      interpret("FullSimplify[Sqrt[7 + 4 Sqrt[3]]]").unwrap(),
      "2 + Sqrt[3]"
    );
  }

  #[test]
  fn denest_minus_sign() {
    assert_eq!(
      interpret("FullSimplify[Sqrt[7 - 2 Sqrt[10]]]").unwrap(),
      "-Sqrt[2] + Sqrt[5]"
    );
  }

  #[test]
  fn denest_sum_combines() {
    assert_eq!(
      interpret("FullSimplify[Sqrt[5 + 2 Sqrt[6]] + Sqrt[5 - 2 Sqrt[6]]]")
        .unwrap(),
      "2*Sqrt[3]"
    );
  }

  // Non-denestable radical (a^2 - b^2 c not a perfect square) stays nested.
  #[test]
  fn non_denestable_stays_nested() {
    assert_eq!(
      interpret("FullSimplify[Sqrt[5 + 2 Sqrt[5]]]").unwrap(),
      "Sqrt[5 + 2*Sqrt[5]]"
    );
  }

  // Plain Simplify must NOT denest (only FullSimplify does).
  #[test]
  fn simplify_does_not_denest() {
    assert_eq!(
      interpret("Simplify[Sqrt[3 + 2 Sqrt[2]]]").unwrap(),
      "Sqrt[3 + 2*Sqrt[2]]"
    );
  }

  // Gamma[a]/Gamma[b], a - b = k a positive integer: the rising-factorial
  // product. Leaf-count gated, so k <= 3 reduces but k = 4 keeps the ratio.
  #[test]
  fn gamma_ratio_rising_factorial() {
    assert_eq!(
      interpret("FullSimplify[Gamma[n + 1]/Gamma[n]]").unwrap(),
      "n"
    );
    assert_eq!(
      interpret("FullSimplify[Gamma[n + 2]/Gamma[n]]").unwrap(),
      "n*(1 + n)"
    );
    assert_eq!(
      interpret("FullSimplify[Gamma[n + 3]/Gamma[n]]").unwrap(),
      "n*(1 + n)*(2 + n)"
    );
    // a - b = 1 with a shifted denominator.
    assert_eq!(
      interpret("FullSimplify[Gamma[2 n]/Gamma[2 n - 1]]").unwrap(),
      "-1 + 2*n"
    );
    assert_eq!(
      interpret("FullSimplify[Gamma[x + 3]/Gamma[x + 1]]").unwrap(),
      "(1 + x)*(2 + x)"
    );
  }

  // Factorial ratios reduce like Gamma ratios (n! = Gamma[n+1]): n!/(n-k)! ->
  // rising-factorial product for small k.
  #[test]
  fn factorial_ratio_rising_factorial() {
    assert_eq!(interpret("FullSimplify[n! / (n - 1)!]").unwrap(), "n");
    assert_eq!(
      interpret("FullSimplify[n! / (n - 2)!]").unwrap(),
      "(-1 + n)*n"
    );
    assert_eq!(interpret("FullSimplify[(n + 1)! / n!]").unwrap(), "1 + n");
    assert_eq!(
      interpret("FullSimplify[(n + 2)! / n!]").unwrap(),
      "(1 + n)*(2 + n)"
    );
    // k = 3 with an all-binomial product (longer than the ratio) still
    // reduces, matching wolframscript.
    assert_eq!(
      interpret("FullSimplify[(n + 3)! / n!]").unwrap(),
      "(1 + n)*(2 + n)*(3 + n)"
    );
    // k = 4: left unevaluated.
    assert_eq!(
      interpret("FullSimplify[n! / (n - 4)!]").unwrap(),
      "n!/(-4 + n)!"
    );
  }

  // z Gamma[z] -> Gamma[z+1] (the Gamma recurrence), but only when the result
  // is no more complex than the input (matching wolframscript's LeafCount
  // comparison).
  #[test]
  fn gamma_factor_absorption() {
    assert_eq!(
      interpret("FullSimplify[x Gamma[x]]").unwrap(),
      "Gamma[1 + x]"
    );
    assert_eq!(
      interpret("FullSimplify[n Gamma[n]]").unwrap(),
      "Gamma[1 + n]"
    );
    assert_eq!(
      interpret("FullSimplify[(x + 1) Gamma[x + 1]]").unwrap(),
      "Gamma[2 + x]"
    );
    assert_eq!(
      interpret("FullSimplify[Sin[x] Gamma[Sin[x]]]").unwrap(),
      "Gamma[1 + Sin[x]]"
    );
    // A numeric coefficient makes the absorbed form longer, so it is kept.
    assert_eq!(
      interpret("FullSimplify[2 x Gamma[x]]").unwrap(),
      "2*x*Gamma[x]"
    );
    // No matching factor: unchanged.
    assert_eq!(interpret("FullSimplify[x Gamma[y]]").unwrap(), "x*Gamma[y]");
  }

  #[test]
  fn gamma_ratio_not_reduced() {
    // k = 4: the product is longer than the ratio, so the ratio is kept.
    assert_eq!(
      interpret("FullSimplify[Gamma[n + 4]/Gamma[n]]").unwrap(),
      "Gamma[4 + n]/Gamma[n]"
    );
    // Non-integer difference, different symbols, and plain Simplify: unchanged.
    assert_eq!(
      interpret("FullSimplify[Gamma[n + 1/2]/Gamma[n]]").unwrap(),
      "Gamma[1/2 + n]/Gamma[n]"
    );
    assert_eq!(
      interpret("Simplify[Gamma[n + 1]/Gamma[n]]").unwrap(),
      "Gamma[1 + n]/Gamma[n]"
    );
  }

  // ArcSin[u] + ArcCos[u] -> Pi/2 (and the ArcSec/ArcCsc pair). A
  // FullSimplify-only identity, applied only to a bare two-term sum.
  #[test]
  fn complementary_inverse_trig() {
    assert_eq!(
      interpret("FullSimplify[ArcSin[x] + ArcCos[x]]").unwrap(),
      "Pi/2"
    );
    assert_eq!(
      interpret("FullSimplify[ArcSec[x] + ArcCsc[x]]").unwrap(),
      "Pi/2"
    );
    assert_eq!(
      interpret("FullSimplify[ArcSin[2 x] + ArcCos[2 x]]").unwrap(),
      "Pi/2"
    );
    assert_eq!(
      interpret("FullSimplify[2 ArcSin[x] + 2 ArcCos[x]]").unwrap(),
      "Pi"
    );
  }

  // Must NOT reduce: ArcTan + ArcCot is +-Pi/2 by sign; an extra term blocks
  // it; and plain Simplify never applies it.
  #[test]
  fn complementary_inverse_trig_no_false_positive() {
    assert_eq!(
      interpret("FullSimplify[ArcTan[x] + ArcCot[x]]").unwrap(),
      "ArcCot[x] + ArcTan[x]"
    );
    assert_eq!(
      interpret("FullSimplify[ArcSin[x] + ArcCos[x] + z]").unwrap(),
      "z + ArcCos[x] + ArcSin[x]"
    );
    assert_eq!(
      interpret("Simplify[ArcSin[x] + ArcCos[x]]").unwrap(),
      "ArcCos[x] + ArcSin[x]"
    );
  }

  #[test]
  fn trig_ratio_cot() {
    assert_eq!(interpret("Simplify[Cos[x]/Sin[x]]").unwrap(), "Cot[x]");
  }

  #[test]
  fn trig_ratio_tan() {
    assert_eq!(interpret("Simplify[Sin[x]/Cos[x]]").unwrap(), "Tan[x]");
  }

  #[test]
  fn trig_ratio_with_arg() {
    assert_eq!(
      interpret("Simplify[Sin[2*x]/Cos[2*x]]").unwrap(),
      "Tan[2*x]"
    );
  }

  #[test]
  fn trig_with_symbolic_coefficients() {
    assert_eq!(
      interpret(
        "FullSimplify[{a^2*((-1 + Sin[theta])^2 + Cos[theta]^2), a^2*((1 + Sin[theta])^2 + Cos[theta]^2)}]"
      )
      .unwrap(),
      "{-2*a^2*(-1 + Sin[theta]), 2*a^2*(1 + Sin[theta])}"
    );
  }

  #[test]
  fn numeric_factoring() {
    assert_eq!(interpret("FullSimplify[3*x + 6]").unwrap(), "3*(2 + x)");
  }

  #[test]
  fn trivial() {
    assert_eq!(interpret("FullSimplify[5]").unwrap(), "5");
    assert_eq!(interpret("FullSimplify[x]").unwrap(), "x");
  }

  #[test]
  fn combine_like_denominator_fractions() {
    assert_eq!(interpret("FullSimplify[a/x + b/x]").unwrap(), "(a + b)/x");
  }

  #[test]
  fn abs_quotient() {
    // Abs[a]/Abs[b] → Abs[a/b] with expansion
    assert_eq!(
      interpret("FullSimplify[Abs[1 + x^3]/Abs[x]]").unwrap(),
      "Abs[x^(-1) + x^2]"
    );
  }

  #[test]
  fn abs_product() {
    // Abs[a]*Abs[b] → Abs[a*b]
    assert_eq!(
      interpret("FullSimplify[Abs[x]*Abs[y]]").unwrap(),
      "Abs[x*y]"
    );
  }

  #[test]
  fn combine_fractions_different_denominators() {
    assert_eq!(
      interpret(
        "FullSimplify[k*q/(2*a^4*(1 + s)^(3/2)) + k*q*(1 + s)^(9/4)/(2*a^4)]"
      )
      .unwrap(),
      "(k*q*(1 + (1 + s)^(15/4)))/(2*a^4*(1 + s)^(3/2))"
    );
  }

  // Regression: FullSimplify should partially factor sums whose terms split
  // into variable-disjoint groups. `1 + c^2 + 2 c d + d^2` has a constant
  // `1` plus a group connected by c,d that factors to `(c+d)^2`.
  #[test]
  fn partial_factor_disjoint_groups() {
    assert_eq!(
      interpret("FullSimplify[1 + c^2 + 2 c d + d^2]").unwrap(),
      "1 + (c + d)^2"
    );
  }

  // Regression: FullSimplify should recursively re-simplify inside a factored
  // product. After pulling `y` out of the sum, the remaining polynomial in x
  // should be collected by x with each coefficient factored in turn.
  #[test]
  fn nested_factor_after_common_factor() {
    assert_eq!(
      interpret(
        "FullSimplify[(a^2 + 2 a b + b^2) y + (2 a + 2 b) x y + (1 + c^2 + 2 c d + d^2) x^2 y]"
      )
      .unwrap(),
      "((a + b)^2 + 2*(a + b)*x + (1 + (c + d)^2)*x^2)*y"
    );
  }

  // Regression: FullSimplify should collect a multi-variable polynomial by a
  // chosen variable and factor each collected coefficient.
  #[test]
  fn collect_and_factor_coefficients() {
    assert_eq!(
      interpret(
        "FullSimplify[a^2 + 2 a b + b^2 + 2 a x + 2 b x + x^2 + c^2 x^2 + 2 c d x^2 + d^2 x^2]"
      )
      .unwrap(),
      "(a + b)^2 + 2*(a + b)*x + (1 + (c + d)^2)*x^2"
    );
  }

  // A sum of exponentials regroups as `E^(k_min u)` times a polynomial in
  // `E^(g u)` when that is cheaper by the same count Simplify uses
  // elsewhere — the shape an inverse Laplace transform's residue sum has.
  // All wolframscript-verified.
  #[test]
  fn collect_a_sum_of_exponentials() {
    assert_eq!(
      interpret("Simplify[1/2 E^(-t) - E^(-2 t) + 1/2 E^(-3 t)]").unwrap(),
      "(-1 + E^t)^2/(2*E^(3*t))"
    );
    assert_eq!(
      interpret("Simplify[E^(-t) - E^(-2 t)]").unwrap(),
      "(-1 + E^t)/E^(2*t)"
    );
    // Half-integer rates: the polynomial is in `E^(t/2)`.
    assert_eq!(
      interpret("Simplify[E^(t/2) - E^(-t/2)]").unwrap(),
      "(-1 + E^t)/E^(t/2)"
    );
    // A tie goes to the regrouped form, as with the Factor candidate.
    assert_eq!(
      interpret("Simplify[E^x + E^(2 x)]").unwrap(),
      "E^x*(1 + E^x)"
    );
    assert_eq!(
      interpret("Simplify[Exp[a] + Exp[2 a] + Exp[3 a]]").unwrap(),
      "E^a*(1 + E^a + E^(2*a))"
    );
    // Coefficients that aren't constants come along unchanged.
    assert_eq!(
      interpret("Simplify[Sin[t] E^(-t) + E^(-2 t)]").unwrap(),
      "(1 + E^t*Sin[t])/E^(2*t)"
    );
    assert_eq!(
      interpret("Simplify[1/5 - Cos[2 t]/(5 E^t) - Sin[2 t]/(10 E^t)]")
        .unwrap(),
      "(2*E^t - 2*Cos[2*t] - Sin[2*t])/(10*E^t)"
    );
    // Regrouping that costs more is rejected: both of these stay sums.
    assert_eq!(
      interpret("Simplify[-1 + t + E^(-t)]").unwrap(),
      "-1 + E^(-t) + t"
    );
    assert_eq!(interpret("Simplify[E^t + E^(-t)]").unwrap(), "E^(-t) + E^t");
  }

  #[test]
  fn simplify_conditional_expression_passthrough() {
    // Simplify[ConditionalExpression[1, a > 0]] leaves the conditional
    // intact — matches wolframscript. (Mathics returns Undefined, a
    // different design choice.)
    assert_eq!(
      interpret("Simplify[ConditionalExpression[1, a > 0]]").unwrap(),
      "ConditionalExpression[1, a > 0]"
    );
  }
}

mod simplify_assumptions {
  use super::*;

  #[test]
  fn simplify_with_assumptions_option() {
    assert_eq!(
      interpret("Simplify[x + x, Assumptions -> x > 0]").unwrap(),
      "2*x"
    );
  }

  #[test]
  fn full_simplify_with_assumptions_option() {
    assert_eq!(
      interpret("FullSimplify[x + x, Assumptions -> x > 0]").unwrap(),
      "2*x"
    );
  }

  // Regression: Simplify should accept a direct assumption (not only
  // `Assumptions -> val`), and `Assuming[...]` should propagate to a nested
  // `Simplify[...]` call via `$Assumptions`.
  #[test]
  fn simplify_with_direct_assumption() {
    assert_eq!(interpret("Simplify[Sqrt[x^2], x > 0]").unwrap(), "x");
  }

  // A list of assumptions is their conjunction, and a root of a product of
  // positive factors distributes over them.
  #[test]
  fn simplify_root_of_product_under_assumption_list() {
    assert_eq!(
      interpret("Simplify[Sqrt[k^4 x], {x > 0, k > 0}]").unwrap(),
      "k^2*Sqrt[x]"
    );
    assert_eq!(
      interpret("Simplify[(k^4 x)^(1/4), {x > 0, k > 0}]").unwrap(),
      "k*x^(1/4)"
    );
    // The reciprocal root would be no simpler by wolframscript's
    // SimplifyCount (11 against 10), so it stays.
    assert_eq!(
      interpret("Simplify[1/(k^4 x)^(1/4), {x > 0, k > 0}]").unwrap(),
      "(k^4*x)^(-1/4)"
    );
    assert_eq!(
      interpret("Simplify[((1 + x)^4)^(-1/2), x > 0]").unwrap(),
      "(1 + x)^(-2)"
    );
    assert_eq!(interpret("Refine[Sqrt[k^2], {k > 0, x > 0}]").unwrap(), "k");
  }

  // A sum that is a perfect power under a root: Sqrt[(1 + x)^4] = (1 + x)^2
  // for x > 0, also written out as an expanded polynomial.
  #[test]
  fn simplify_root_of_perfect_power_sum_under_assumption() {
    assert_eq!(
      interpret("Simplify[Sqrt[(1 + x)^4], x > 0]").unwrap(),
      "(1 + x)^2"
    );
    assert_eq!(
      interpret("Simplify[Sqrt[1 + 4 x + 6 x^2 + 4 x^3 + x^4], x > 0]")
        .unwrap(),
      "(1 + x)^2"
    );
    assert_eq!(
      interpret("Simplify[Sqrt[8 k^4 x/(1 + x)^4*2], {x > 0, k > 0}]").unwrap(),
      "(4*k^2*Sqrt[x])/(1 + x)^2"
    );
    // An even power of a real base needs no sign: x > -5 only makes x real.
    assert_eq!(
      interpret("Simplify[Sqrt[(1 + x)^4], x > -5]").unwrap(),
      "(1 + x)^2"
    );
    assert_eq!(
      interpret(
        "{Simplify[Sqrt[x^4], Element[x, Reals]], \
          Simplify[(x^6)^(1/2), Element[x, Reals]], \
          Simplify[Abs[x]^4, Element[x, Reals]], Simplify[Sqrt[(1 + x)^4]]}"
      )
      .unwrap(),
      "{x^2, Abs[x]^3, x^4, Sqrt[(1 + x)^4]}"
    );
  }

  #[test]
  fn simplify_power_one_half_with_assumption() {
    // (x^2)^(1/2) is the unevaluated Power form of Sqrt[x^2].
    assert_eq!(interpret("Simplify[(x^2)^(1/2), x > 0]").unwrap(), "x");
  }

  // Trigonometric functions at integer multiples of Pi, under an integer
  // assumption: Sin[k Pi] = 0, Tan[k Pi] = 0, Cos[k Pi] = (-1)^k. The
  // coefficient may be any ordering/arity (n Pi, Pi n, 2 Pi n, (2n+1) Pi).
  #[test]
  fn simplify_trig_at_integer_multiples_of_pi() {
    assert_eq!(
      interpret("Simplify[Sin[Pi n], Element[n, Integers]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Simplify[Sin[2 Pi n], Element[n, Integers]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Simplify[Tan[Pi n], Element[n, Integers]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Simplify[Cos[Pi n], Element[n, Integers]]").unwrap(),
      "(-1)^n"
    );
    assert_eq!(
      interpret("Simplify[Cos[2 Pi n], Element[n, Integers]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Simplify[Cos[(2 n + 1) Pi], Element[n, Integers]]").unwrap(),
      "-1"
    );
  }

  // (-1)^k collapses to ±1 when the parity of the integer exponent is known.
  #[test]
  fn simplify_neg_one_integer_power() {
    assert_eq!(
      interpret("Simplify[(-1)^(2 n), Element[n, Integers]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Simplify[(-1)^(2 n + 1), Element[n, Integers]]").unwrap(),
      "-1"
    );
    // Parity unknown: stays symbolic.
    assert_eq!(
      interpret("Simplify[(-1)^n, Element[n, Integers]]").unwrap(),
      "(-1)^n"
    );
  }

  #[test]
  fn assuming_propagates_to_simplify() {
    assert_eq!(
      interpret("Assuming[x > 0, Simplify[Sqrt[x^2]]]").unwrap(),
      "x"
    );
  }

  // Refinement under an active Assuming must re-combine additive terms, so the
  // refined `x + x` collapses to `2 x` — matching the explicit-assumption form
  // Simplify[expr, x > 0].
  #[test]
  fn assuming_recombines_refined_sum() {
    assert_eq!(
      interpret("Assuming[x > 0, Simplify[Sqrt[x^2] + Abs[x]]]").unwrap(),
      "2*x"
    );
    assert_eq!(
      interpret("Assuming[x > 0, Simplify[2 Sqrt[x^2] + 3 Abs[x]]]").unwrap(),
      "5*x"
    );
    assert_eq!(
      interpret("Assuming[x < 0, Simplify[Sqrt[x^2] + Abs[x]]]").unwrap(),
      "-2*x"
    );
  }

  #[test]
  fn assuming_combines_with_inner_simplify_assumption() {
    // Outer Assuming and inner direct assumption should combine via And.
    assert_eq!(
      interpret("Assuming[x > 0, Simplify[Sqrt[x^2] + Sqrt[y^2], y > 0]]")
        .unwrap(),
      "x + y"
    );
  }

  #[test]
  fn assuming_propagates_to_simplify_multi_var() {
    assert_eq!(
      interpret("Assuming[x > 0 && y > 0, Simplify[Sqrt[x^2] + Sqrt[y^2]]]")
        .unwrap(),
      "x + y"
    );
  }

  // A list integrand integrates element-wise, at every nesting depth.
  #[test]
  fn integrate_threads_over_list_integrand() {
    assert_eq!(interpret("Integrate[{1, x}, x]").unwrap(), "{x, x^2/2}");
    assert_eq!(
      interpret("Integrate[{{1, x, x^2}}, {x, 1, 2}]").unwrap(),
      "{{1, 3/2, 7/3}}"
    );
  }

  // Regression (mathics test_assumptions.py:22): `Assuming[var == value,
  // Integrate[...]]` substitutes `var → value` in the Integrate body
  // before evaluating, so the definite integral specializes to the
  // concrete numeric result.
  #[test]
  fn assuming_eq_one_integrate_x_n() {
    assert_eq!(
      interpret("Assuming[n == 1, Integrate[x^n, {x, 0, 1}]]").unwrap(),
      "1/2"
    );
  }

  #[test]
  fn assuming_eq_two_integrate_x_n() {
    assert_eq!(
      interpret("Assuming[n == 2, Integrate[x^n, {x, 0, 1}]]").unwrap(),
      "1/3"
    );
  }

  // Substitution must only kick in when the body has an Integrate /
  // Sum / Product / Limit subexpression. A bare `x^n` keeps its
  // symbolic form (matching wolframscript).
  #[test]
  fn assuming_eq_does_not_substitute_into_bare_power() {
    assert_eq!(interpret("Assuming[n == 1, x^n]").unwrap(), "x^n");
  }

  // Under an inequality assumption `n > 0`, the lower-limit boundary term
  // `0^(1 + n)` resolves to 0 (Re[1 + n] > 0), so the symbolic power integral
  // simplifies to `1/(1 + n)` — matching wolframscript. Both the `Assuming`
  // wrapper and the `Assumptions ->` option must honor this.
  #[test]
  fn assuming_positive_integrate_x_n() {
    assert_eq!(
      interpret("Assuming[n > 0, Integrate[x^n, {x, 0, 1}]]").unwrap(),
      "(1 + n)^(-1)"
    );
  }

  #[test]
  fn integrate_x_n_assumptions_option_positive() {
    assert_eq!(
      interpret("Integrate[x^n, {x, 0, 1}, Assumptions -> n > 0]").unwrap(),
      "(1 + n)^(-1)"
    );
  }

  #[test]
  fn assuming_positive_integrate_x_a_upper_two() {
    assert_eq!(
      interpret("Assuming[a > 0, Integrate[x^a, {x, 0, 2}]]").unwrap(),
      "2^(1 + a)/(1 + a)"
    );
  }
}

// Regression: Simplify should collapse nested continued-fraction-like
// expressions by combining inner fractions, not leave them in the
// `1 + (1 + x^(-1))^(-1)` form.
mod simplify_continued_fractions {
  use super::*;

  #[test]
  fn single_level_nested_inverse() {
    // 1/(1 + 1/x) → x/(1 + x)
    assert_eq!(interpret("Simplify[1/(1 + 1/x)]").unwrap(), "x/(1 + x)");
  }

  #[test]
  fn plus_with_single_level_nested_inverse() {
    // 1 + 1/(1 + 1/x) → 1 + x/(1 + x)
    assert_eq!(
      interpret("Simplify[1 + 1/(1 + 1/x)]").unwrap(),
      "1 + x/(1 + x)"
    );
  }

  #[test]
  fn two_level_nested_inverse() {
    // 1/(1 + 1/(1 + 1/x)) → (1 + x)/(1 + 2 x)
    assert_eq!(
      interpret("Simplify[1/(1 + 1/(1 + 1/x))]").unwrap(),
      "(1 + x)/(1 + 2*x)"
    );
  }

  #[test]
  fn plus_with_two_level_nested_inverse() {
    // 1 + 1/(1 + 1/(1 + 1/x)) → (2 + 3 x)/(1 + 2 x)
    assert_eq!(
      interpret("Simplify[1 + 1/(1 + 1/(1 + 1/x))]").unwrap(),
      "(2 + 3*x)/(1 + 2*x)"
    );
  }

  #[test]
  fn nested_inverse_with_symbolic_coefficients() {
    // a / (b + c/d) → a d / (c + b d)
    assert_eq!(
      interpret("Simplify[a/(b + c/d)]").unwrap(),
      "(a*d)/(c + b*d)"
    );
  }

  #[test]
  fn together_continued_fraction() {
    // Same input — Together alone should also combine fully.
    assert_eq!(
      interpret("Together[1 + 1/(1 + 1/(1 + 1/x))]").unwrap(),
      "(2 + 3*x)/(1 + 2*x)"
    );
  }
}

mod roots {
  use super::*;

  #[test]
  fn roots_linear() {
    assert_eq!(interpret("Roots[x == 5, x]").unwrap(), "x == 5");
  }

  #[test]
  fn roots_quadratic_integer() {
    let result = interpret("Roots[x^2 - 4 == 0, x]").unwrap();
    assert_eq!(result, "x == 2 || x == -2");
  }

  #[test]
  fn roots_quadratic_symbolic() {
    let result = interpret("Roots[a*x^2 + b*x + c == 0, x]").unwrap();
    assert!(result.contains("||"), "Should have two roots: {result}");
    assert!(result.contains("Sqrt"), "Should have Sqrt: {result}");
  }

  #[test]
  fn roots_no_solution() {
    // x^2 + 1 == 0 has complex roots
    let result = interpret("Roots[x^2 + 1 == 0, x]").unwrap();
    assert!(
      result.contains("||"),
      "Should return complex roots: {result}"
    );
  }

  #[test]
  fn roots_quadratic_repeated() {
    // Double root: x == 1 repeated twice (matching Wolfram behavior)
    let result = interpret("Roots[x^2 - 2*x + 1 == 0, x]").unwrap();
    assert_eq!(result, "x == 1 || x == 1");
  }

  // For a general polynomial (roots that are not negatives of each other),
  // wolframscript lists the roots in ascending order, matching Solve.
  #[test]
  fn roots_general_ascending() {
    assert_eq!(
      interpret("Roots[x^2 - 5*x + 6 == 0, x]").unwrap(),
      "x == 2 || x == 3"
    );
    assert_eq!(
      interpret("Roots[x^2 + x - 6 == 0, x]").unwrap(),
      "x == -3 || x == 2"
    );
    assert_eq!(
      interpret("Roots[x^3 - 6*x^2 + 11*x - 6 == 0, x]").unwrap(),
      "x == 1 || x == 2 || x == 3"
    );
    assert_eq!(
      interpret("Roots[x^4 - 5*x^2 + 4 == 0, x]").unwrap(),
      "x == -2 || x == -1 || x == 1 || x == 2"
    );
  }

  // A pure quadratic x^2 == c has roots ±r summing to zero; wolframscript
  // lists the principal `+` root first (3 || -3, Sqrt[2] || -Sqrt[2], I || -I).
  #[test]
  fn roots_pure_quadratic_positive_first() {
    assert_eq!(
      interpret("Roots[x^2 - 9 == 0, x]").unwrap(),
      "x == 3 || x == -3"
    );
    assert_eq!(
      interpret("Roots[x^2 - 2 == 0, x]").unwrap(),
      "x == Sqrt[2] || x == -Sqrt[2]"
    );
    assert_eq!(
      interpret("Roots[x^2 + 1 == 0, x]").unwrap(),
      "x == I || x == -I"
    );
  }

  // Complex conjugate roots from a quadratic with a linear term keep Solve's
  // order (the `1 - 2 I` branch first).
  #[test]
  fn roots_complex_conjugates() {
    assert_eq!(
      interpret("Roots[x^2 - 2*x + 5 == 0, x]").unwrap(),
      "x == 1 - 2*I || x == 1 + 2*I"
    );
  }
}

mod nroots {
  use super::*;

  // Helper to extract numeric value (Re or Im) from a "k.kkk" or "k.kkk*I" or
  // "k.kkk + k.kkk*I" string. Returns (re, im).
  fn parse_root(s: &str) -> (f64, f64) {
    let s = s.trim();
    if let Some(stripped) = s.strip_suffix("*I") {
      if let Some(idx) = stripped.rfind(" + ") {
        return (
          stripped[..idx].parse().unwrap(),
          stripped[idx + 3..].parse().unwrap(),
        );
      } else if let Some(idx) = stripped.rfind(" - ") {
        return (
          stripped[..idx].parse().unwrap(),
          -stripped[idx + 3..].parse::<f64>().unwrap(),
        );
      }
      return (0.0, stripped.parse().unwrap());
    }
    (s.parse().unwrap(), 0.0)
  }

  #[test]
  fn nroots_linear() {
    assert_eq!(interpret("NRoots[x - 2 == 0, x]").unwrap(), "x == 2.");
  }

  #[test]
  fn nroots_quadratic_real() {
    // x^2 - 2 == 0 → ±Sqrt[2]
    assert_eq!(
      interpret("NRoots[x^2 - 2 == 0, x]").unwrap(),
      "x == -1.4142135623730951 || x == 1.4142135623730951"
    );
  }

  #[test]
  fn nroots_quadratic_imag() {
    // x^2 + 1 == 0 → ±I
    assert_eq!(
      interpret("NRoots[x^2 + 1 == 0, x]").unwrap(),
      "x == 0. - 1.*I || x == 0. + 1.*I"
    );
  }

  #[test]
  fn nroots_cubic_audit_case() {
    // Audit case: 1 + 2x + 3x^2 + 4x^3 = 0
    let result = interpret("NRoots[1 + 2*x + 3*x^2 + 4*x^3 == 0, x]").unwrap();
    let parts: Vec<&str> = result.split(" || ").collect();
    assert_eq!(parts.len(), 3);
    let roots: Vec<(f64, f64)> = parts
      .iter()
      .map(|p| {
        let s = p.strip_prefix("x == ").unwrap();
        parse_root(s)
      })
      .collect();
    // Real root then two complex conjugates, sorted by (re, im).
    let expected = [
      (-0.605829586188268_f64, 0.0_f64),
      (-0.07208520690586598, -0.6383267351483765),
      (-0.07208520690586598, 0.6383267351483765),
    ];
    for (i, (er, ei)) in expected.iter().enumerate() {
      assert!((roots[i].0 - er).abs() < 1e-9, "Re mismatch at {i}");
      assert!((roots[i].1 - ei).abs() < 1e-9, "Im mismatch at {i}");
    }
  }

  #[test]
  fn nroots_cubic_unity() {
    // x^3 - 1 == 0: complex roots first (real -0.5), then real root 1.
    let result = interpret("NRoots[x^3 - 1 == 0, x]").unwrap();
    let parts: Vec<&str> = result.split(" || ").collect();
    assert_eq!(parts.len(), 3);
    let roots: Vec<(f64, f64)> = parts
      .iter()
      .map(|p| {
        let s = p.strip_prefix("x == ").unwrap();
        parse_root(s)
      })
      .collect();
    let expected = [
      (-0.5, -0.8660254037844386),
      (-0.5, 0.8660254037844386),
      (1.0, 0.0),
    ];
    for (i, (er, ei)) in expected.iter().enumerate() {
      assert!((roots[i].0 - er).abs() < 1e-9, "Re mismatch at {i}");
      assert!((roots[i].1 - ei).abs() < 1e-9, "Im mismatch at {i}");
    }
  }
}

mod eliminate {
  use super::*;

  #[test]
  fn eliminate_single_variable_linear() {
    // Eliminate y from {x == 2 + y, y == z}
    let result = interpret("Eliminate[{x == 2 + y, y == z}, y]").unwrap();
    assert_eq!(result, "2 + z == x");
  }

  #[test]
  fn eliminate_single_from_two_linear() {
    // Eliminate a from {x == a + b, y == a - b}
    let result = interpret("Eliminate[{x == a + b, y == a - b}, a]").unwrap();
    assert_eq!(result, "x - y == 2*b");
  }

  // Solving an equation with a fractional coefficient for the eliminated
  // variable simplifies the quotient (t = 2*x), instead of leaving a nested
  // fraction like -(x/-1/2).
  #[test]
  fn eliminate_fractional_coefficient() {
    let result = interpret("Eliminate[{x == t/2, y == t}, t]").unwrap();
    assert_eq!(result, "y == 2*x");
  }

  #[test]
  fn eliminate_to_constant() {
    // Eliminate y from {x + y == 3, x - y == 1}
    let result = interpret("Eliminate[{x + y == 3, x - y == 1}, y]").unwrap();
    assert_eq!(result, "x == 2");
  }

  // Wolfram keeps the eliminated equation as a primitive polynomial rather
  // than solving for the variable: 2 x == 3, not x == 3/2. Content that
  // divides evenly still collapses (3 x == 6 -> x == 2).
  #[test]
  fn eliminate_keeps_primitive_polynomial() {
    assert_eq!(
      interpret("Eliminate[{x + y == 1, x - y == 2}, y]").unwrap(),
      "2*x == 3"
    );
    assert_eq!(
      interpret("Eliminate[{5 x + y == 2, y == 0}, y]").unwrap(),
      "5*x == 2"
    );
    assert_eq!(
      interpret("Eliminate[{2 x + y == 5, x - y == 1}, y]").unwrap(),
      "x == 2"
    );
  }

  #[test]
  fn eliminate_with_product() {
    // Eliminate x from {a == x + y, b == x*y}
    let result = interpret("Eliminate[{a == x + y, b == x*y}, x]").unwrap();
    assert_eq!(result, "-b + a*y - y^2 == 0");
  }

  #[test]
  fn eliminate_variable_not_found() {
    // If variable doesn't appear, equation is returned unchanged
    let result = interpret("Eliminate[{x == 2}, y]").unwrap();
    assert_eq!(result, "x == 2");
  }

  #[test]
  fn eliminate_single_equation() {
    // With a single equation and the variable in it, eliminating gives True
    let result = interpret("Eliminate[{x == 2}, x]").unwrap();
    assert_eq!(result, "True");
  }
}

mod to_rules {
  use super::*;

  #[test]
  fn to_rules_single_equation() {
    // x == 5 → {x -> 5}
    assert_eq!(interpret("ToRules[x == 5]").unwrap(), "{x -> 5}");
  }

  #[test]
  fn to_rules_or_conditions() {
    // x == -2 || x == 2 → Sequence[{x -> -2}, {x -> 2}] (displays as "{x -> -2}{x -> 2}")
    assert_eq!(
      interpret("ToRules[x == -2 || x == 2]").unwrap(),
      "{x -> -2}{x -> 2}"
    );
  }

  #[test]
  fn to_rules_from_roots() {
    // Convert Roots output to Solve-style rules
    assert_eq!(
      interpret("ToRules[Roots[x^2 - 4 == 0, x]]").unwrap(),
      "{x -> 2}{x -> -2}"
    );
  }

  #[test]
  fn to_rules_and_conditions() {
    // x == 1 && y == 2 → {x -> 1, y -> 2}
    assert_eq!(
      interpret("ToRules[x == 1 && y == 2]").unwrap(),
      "{x -> 1, y -> 2}"
    );
  }

  #[test]
  fn to_rules_true() {
    assert_eq!(interpret("ToRules[True]").unwrap(), "{}");
  }

  #[test]
  fn to_rules_false() {
    // ToRules[False] returns Sequence[] (empty, matches Wolfram behavior)
    // When wrapped in ToString[(ToRules[False]), InputForm] → "InputForm"
    assert_eq!(interpret("ToRules[False]").unwrap(), "");
  }
}

mod reduce {
  // Regression for #4014: a statement without variables is its own answer.
  #[test]
  fn boolean_statement_without_variables() {
    assert_eq!(interpret("Reduce[True]").unwrap(), "True");
    assert_eq!(interpret("Reduce[False]").unwrap(), "False");
    assert_eq!(interpret("Reduce[x == x]").unwrap(), "True");
    assert_eq!(interpret("Reduce[2 > 3]").unwrap(), "False");
    assert_eq!(interpret("Reduce[True, {}]").unwrap(), "True");
  }

  #[test]
  fn linear_equations_back_substitute_expanded() {
    assert_eq!(
      interpret("Reduce[{a + 2 b + c == 10, a - b == 1}, {a, b, c}]").unwrap(),
      "b == -1 + a && c == 12 - 3*a"
    );
    assert_eq!(
      interpret("Reduce[{x + 2 y + 3 z == 1, x - 3 y == 2}, {x, y, z}]")
        .unwrap(),
      "y == -2/3 + x/3 && z == 7/9 - (5*x)/9"
    );
    assert_eq!(
      interpret("Reduce[x - 3 y == 2, {x, y}]").unwrap(),
      "y == -2/3 + x/3"
    );
    // A quotient by a variable stays a quotient.
    assert_eq!(
      interpret("Reduce[(x + 1) y == x^2 + 3, {x, y}]").unwrap(),
      "1 + x != 0 && y == (3 + x^2)/(1 + x)"
    );
  }

  #[test]
  fn linear_equations_under_inequalities_stay_cylindrical() {
    // With inequalities each variable stays expressed in the earlier ones.
    assert_eq!(
      interpret(
        "ToString[Reduce[{a + 2 b + c == 10, a - b == 1, a > 0, b > 0, \
         c > 0}, {a, b, c}, Reals], InputForm]"
      )
      .unwrap(),
      "Inequality[1, Less, a, Less, 4] && b == -1 + a && c == 10 - a - 2*b"
    );
    assert_eq!(
      interpret(
        "ToString[Reduce[{x + 2 y + 3 z == 1, x - 3 y == 2, x > 0}, \
         {x, y, z}, Reals], InputForm]"
      )
      .unwrap(),
      "x > 0 && y == (-2 + x)/3 && z == (1 - x - 2*y)/3"
    );
  }

  #[test]
  fn zero_product_equation_keeps_every_factor_branch() {
    // `a c == 0` also holds for `a == 0`; solving it only for `c` used to
    // lose that branch and report `False` here.
    assert_eq!(
      interpret("Reduce[{A*C==0,B*C==1},{A,B,C}]").unwrap(),
      "A == 0 && B != 0 && C == B^(-1)"
    );
    // Unit vector {0, 0, 1, 0} factors as {A, B} x {C, D} with A = 0.
    assert_eq!(
      interpret(
        "q={0,0,1,0}; Reduce[{A*C==q[[1]],A*D==q[[2]],B*C==q[[3]],B*D==q[[4]],\
         A^2+B^2==1,C^2+D^2==1,A>=0,C>=0,B!=-1||D!=-1},{A,B,C,D}]"
      )
      .unwrap(),
      "A == 0 && B == 1 && C == 1 && D == 0"
    );
    assert_eq!(
      interpret(
        "q={0,0,0,1}; Reduce[{A*C==q[[1]],A*D==q[[2]],B*C==q[[3]],B*D==q[[4]],\
         A^2+B^2==1,C^2+D^2==1,A>=0,C>=0,B!=-1||D!=-1},{A,B,C,D}]"
      )
      .unwrap(),
      "A == 0 && B == 1 && C == 0 && D == 1"
    );
  }

  // A solution with the other unknowns in its denominator holds only where
  // that denominator does not vanish; where it does, the equation is solved
  // afresh.
  #[test]
  fn denominators_of_a_solution_are_excluded() {
    assert_eq!(
      interpret("Reduce[x y == 2, {x, y}]").unwrap(),
      "x != 0 && y == 2/x"
    );
    assert_eq!(
      interpret("Reduce[a y == b, {a, b, y}]").unwrap(),
      "(a == 0 && b == 0) || (a != 0 && y == b/a)"
    );
    assert_eq!(
      interpret("Reduce[(x - 1) y == 3, {x, y}]").unwrap(),
      "-1 + x != 0 && y == 3/(-1 + x)"
    );
    assert_eq!(
      interpret("Reduce[{x y == 1, x + z == 2}, {x, y, z}]").unwrap(),
      "x != 0 && y == x^(-1) && z == 2 - x"
    );
    assert_eq!(
      interpret("Reduce[{A*C == 0, B*C == 1}, {C, A, B}]").unwrap(),
      "A == 0 && C != 0 && B == C^(-1)"
    );
  }

  #[test]
  fn factorable_qubit_state_with_denominators() {
    assert_eq!(
      interpret(
        "q={1/Sqrt[2],0,1/Sqrt[2],0}; Reduce[{A*C==q[[1]],A*D==q[[2]],B*C==q[[3]],\
         B*D==q[[4]],A^2+B^2==1,C^2+D^2==1,A>=0,C>=0,B!=-1||D!=-1},{A,B,C,D}]"
      )
      .unwrap(),
      "A == 1/Sqrt[2] && B == 1/Sqrt[2] && C == 1 && D == 0"
    );
  }

  use super::*;

  // ── Trivial cases ──

  #[test]
  fn reduce_true() {
    assert_eq!(interpret("Reduce[True, x]").unwrap(), "True");
  }

  /// A statement the target variable does not appear in is still *reduced* —
  /// over its own variables. The second argument only says which variables to
  /// eliminate last, so `Reduce[a^2 < 4, x]` solves for `a` all the same.
  /// Verified against wolframscript.
  #[test]
  fn target_independent_parameter_condition_is_reduced() {
    assert_eq!(interpret("Reduce[a > 0, x]").unwrap(), "a > 0");
    assert_eq!(
      interpret("Reduce[a^2 < 4, x]").unwrap(),
      "Inequality[-2, Less, a, Less, 2]"
    );
    assert_eq!(interpret("Reduce[a^2 > 4, x]").unwrap(), "a < -2 || a > 2");
    assert_eq!(
      interpret("Reduce[a^2 == 4, x]").unwrap(),
      "a == -2 || a == 2"
    );
    assert_eq!(interpret("Reduce[b^3 < 8, x]").unwrap(), "b < 2");
  }

  /// Independent conjuncts reduce independently and the ones the target does
  /// not appear in come first, the order wolframscript eliminates them in.
  /// Conjuncts sharing a variable still reduce together.
  #[test]
  fn independent_conjuncts_reduce_separately_and_lead() {
    assert_eq!(
      interpret("Reduce[x > 1 && a^2 < 4, x]").unwrap(),
      "Inequality[-2, Less, a, Less, 2] && x > 1"
    );
    assert_eq!(
      interpret("Reduce[x > 1 && a^2 < 4 && b^2 < 9, x]").unwrap(),
      "Inequality[-2, Less, a, Less, 2] && Inequality[-3, Less, b, Less, 3] \
       && x > 1"
    );
    assert_eq!(
      interpret("Reduce[a^2 < 4 || x > 1, x]").unwrap(),
      "Inequality[-2, Less, a, Less, 2] || x > 1"
    );
    // `a^2 < 4` and `a > 0` share `a`, so they are one constraint.
    assert_eq!(
      interpret("Reduce[a^2 < 4 && a > 0, x]").unwrap(),
      "Inequality[0, Less, a, Less, 2]"
    );
  }

  /// `Reduce[expr]` names no variables, so every variable of the statement
  /// is eliminated. Verified against wolframscript.
  #[test]
  fn one_argument_reduces_over_every_variable() {
    assert_eq!(
      interpret("Reduce[a^2 < 4]").unwrap(),
      "Inequality[-2, Less, a, Less, 2]"
    );
    assert_eq!(
      interpret("Reduce[a^2 < 4 && x > 1]").unwrap(),
      "Inequality[-2, Less, a, Less, 2] && x > 1"
    );
  }

  // A linear equation with a symbolic leading coefficient must include the
  // degenerate case where that coefficient vanishes. Expected strings verified
  // against wolframscript.
  #[test]
  fn linear_parametric_coefficient() {
    assert_eq!(
      interpret("Reduce[a x == b, x]").unwrap(),
      "(b == 0 && a == 0) || (a != 0 && x == b/a)"
    );
    // A nonzero numeric constant drops the degenerate branch.
    assert_eq!(
      interpret("Reduce[a x == 5, x]").unwrap(),
      "a != 0 && x == 5/a"
    );
    // A zero constant makes the whole line a solution when the coefficient is 0.
    assert_eq!(
      interpret("Reduce[a x == 0, x]").unwrap(),
      "a == 0 || x == 0"
    );
    // A shifted constant term.
    assert_eq!(
      interpret("Reduce[a x + c == 0, x]").unwrap(),
      "(c == 0 && a == 0) || (a != 0 && x == -(c/a))"
    );
  }

  // A numeric factor (or sign) on the coefficient collapses in the condition
  // (2 a == 0 -> a == 0) but is kept in the solution value.
  #[test]
  fn linear_parametric_numeric_factor() {
    assert_eq!(
      interpret("Reduce[2 a x == b, x]").unwrap(),
      "(b == 0 && a == 0) || (a != 0 && x == b/(2*a))"
    );
    assert_eq!(
      interpret("Reduce[-a x == b, x]").unwrap(),
      "(b == 0 && a == 0) || (a != 0 && x == -(b/a))"
    );
  }

  // A plain numeric coefficient keeps the single-solution form (no degenerate
  // branch) — the parametric path must not fire here.
  #[test]
  fn linear_numeric_coefficient_unchanged() {
    assert_eq!(interpret("Reduce[2 x == 6, x]").unwrap(), "x == 3");
    assert_eq!(interpret("Reduce[x == y, x]").unwrap(), "x == y");
  }

  // Reduce of a trig equation over a bounded interval gives the concrete
  // in-range roots as a disjunction (or a single equation / False).
  #[test]
  fn trig_bounded_sin_zero() {
    assert_eq!(
      interpret("Reduce[Sin[x] == 0 && 0 < x < 2 Pi, x]").unwrap(),
      "x == Pi"
    );
  }

  #[test]
  fn solve_sin_equals_shifted_sin() {
    assert_eq!(
      interpret("Solve[Sin[t] == Sin[t + 2 Pi/5], t]").unwrap(),
      "{{t -> ConditionalExpression[(-7*Pi)/10 + 2*Pi*C[1], Element[C[1], Integers]]}, {t -> ConditionalExpression[(3*Pi)/10 + 2*Pi*C[1], Element[C[1], Integers]]}}"
    );
    // Families of period 2*Pi, the bare 2*Pi*C[1] first and the rest by
    // their constant, as wolframscript writes them.
    assert_eq!(
      interpret("Solve[Sin[t] == Cos[t], t]").unwrap(),
      "{{t -> ConditionalExpression[(-3*Pi)/4 + 2*Pi*C[1], Element[C[1], Integers]]}, {t -> ConditionalExpression[Pi/4 + 2*Pi*C[1], Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[Sin[t] == Sin[2 t], t]").unwrap(),
      "{{t -> ConditionalExpression[2*Pi*C[1], Element[C[1], Integers]]}, {t -> ConditionalExpression[-1/3*Pi + 2*Pi*C[1], Element[C[1], Integers]]}, {t -> ConditionalExpression[Pi/3 + 2*Pi*C[1], Element[C[1], Integers]]}, {t -> ConditionalExpression[Pi + 2*Pi*C[1], Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[Cos[t] == Cos[3 t], t]").unwrap(),
      "{{t -> ConditionalExpression[2*Pi*C[1], Element[C[1], Integers]]}, {t -> ConditionalExpression[-1/2*Pi + 2*Pi*C[1], Element[C[1], Integers]]}, {t -> ConditionalExpression[Pi/2 + 2*Pi*C[1], Element[C[1], Integers]]}, {t -> ConditionalExpression[Pi + 2*Pi*C[1], Element[C[1], Integers]]}}"
    );
  }

  #[test]
  fn trig_bounded_sin_equals_shifted_sin() {
    assert_eq!(
      interpret("Reduce[Sin[t] == Sin[t + 2 Pi/5] && 0 <= t < 2 Pi, t, Reals]")
        .unwrap(),
      "t == (3*Pi)/10 || t == (13*Pi)/10"
    );
  }

  // The bounds on `t` must survive when another unknown depends on it.
  #[test]
  fn trig_bounded_multi_var() {
    assert_eq!(
      interpret(
        "Reduce[z == Sin[t] && Sin[t] == 1/2 && 0 <= t < 2 Pi && z > 0, {z, t}, Reals]"
      )
      .unwrap(),
      "(z == 1/2 && t == Pi/6) || (z == 1/2 && t == (5*Pi)/6)"
    );
    assert_eq!(
      interpret(
        "Reduce[z == Sin[t] && Sin[t] == Sin[t + 2 Pi/5] && Inequality[0, LessEqual, t, Less, 2 Pi] && z > 0, {z, t}, Reals]"
      )
      .unwrap(),
      "z == (1 + Sqrt[5])/4 && t == (3*Pi)/10"
    );
  }

  #[test]
  fn trig_bounded_cos_half() {
    assert_eq!(
      interpret("Reduce[Cos[x] == 1/2 && 0 < x < 2 Pi, x]").unwrap(),
      "x == Pi/3 || x == (5*Pi)/3"
    );
  }

  #[test]
  fn trig_bounded_tan_one() {
    assert_eq!(
      interpret("Reduce[Tan[x] == 1 && 0 < x < 2 Pi, x]").unwrap(),
      "x == Pi/4 || x == (5*Pi)/4"
    );
  }

  #[test]
  fn trig_bounded_no_solution() {
    assert_eq!(
      interpret("Reduce[Cos[x] == 5 && 0 < x < 2 Pi, x]").unwrap(),
      "False"
    );
  }

  // Without a bounding constraint the general periodic family is kept.
  #[test]
  fn trig_unbounded_keeps_family() {
    assert_eq!(
      interpret("Reduce[Cos[x] == 1/2, x]").unwrap(),
      "x == ConditionalExpression[-1/3*Pi + 2*Pi*C[1], \
       Element[C[1], Integers]] || x == ConditionalExpression[Pi/3 + \
       2*Pi*C[1], Element[C[1], Integers]]"
    );
  }

  #[test]
  fn reduce_exists_quadratic_linear_audit_case() {
    // Audit case: find conditions on `a` such that some (x, y) satisfies
    // x² + a·y² ≤ 1 ∧ x − y ≥ 2. Lagrange max of (x − y) over the
    // ellipse-or-strip is `sqrt(1 + 1/a)` for a > 0 and unbounded for
    // a ≤ 0, so the system is satisfiable iff `a <= 1/3`.
    assert_eq!(
      interpret("Reduce[Exists[{x, y}, x^2 + a*y^2 <= 1 && x - y >= 2], a]")
        .unwrap(),
      "a <= 1/3"
    );
  }

  #[test]
  fn reduce_exists_quadratic_linear_unit_circle_lower_bound() {
    // Same shape but tighter linear bound: x − y ≥ 1 (instead of 2).
    // 1/a ≥ 1²/1 - 1 = 0, so a > 0 always works and a ≤ 0 trivially
    // works as well — the system is satisfiable for every real `a`.
    assert_eq!(
      interpret("Reduce[Exists[{x, y}, x^2 + a*y^2 <= 1 && x - y >= 1], a]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn reduce_false() {
    assert_eq!(interpret("Reduce[False, x]").unwrap(), "False");
  }

  // A chained two-sided numeric bound reduces to the canonical Inequality
  // form, just like the equivalent And-of-inequalities.
  #[test]
  fn reduce_chained_inequality_numeric() {
    assert_eq!(
      interpret("Reduce[0 < x < 5, x]").unwrap(),
      "Inequality[0, Less, x, Less, 5]"
    );
    assert_eq!(
      interpret("Reduce[1 <= x <= 3, x]").unwrap(),
      "Inequality[1, LessEqual, x, LessEqual, 3]"
    );
    // Mixed strictness parses as an Inequality[...] and must also reduce.
    assert_eq!(
      interpret("Reduce[0 < x <= 10, x]").unwrap(),
      "Inequality[0, Less, x, LessEqual, 10]"
    );
    assert_eq!(
      interpret("Reduce[-2 <= x < 7, x]").unwrap(),
      "Inequality[-2, LessEqual, x, Less, 7]"
    );
  }

  #[test]
  fn reduce_chained_inequality_empty() {
    // An impossible two-sided bound reduces to False.
    assert_eq!(interpret("Reduce[5 < x < 1, x]").unwrap(), "False");
  }

  // Reduce[Abs[f] op c, x, Reals] splits the absolute value into the
  // corresponding real intervals (previously these returned False/garbage).
  #[test]
  fn reduce_abs_inequality_reals() {
    assert_eq!(
      interpret("Reduce[Abs[x] < 3, x, Reals]").unwrap(),
      "Inequality[-3, Less, x, Less, 3]"
    );
    assert_eq!(
      interpret("Reduce[Abs[x] <= 3, x, Reals]").unwrap(),
      "Inequality[-3, LessEqual, x, LessEqual, 3]"
    );
    assert_eq!(
      interpret("Reduce[Abs[x] > 2, x, Reals]").unwrap(),
      "x < -2 || x > 2"
    );
    assert_eq!(
      interpret("Reduce[Abs[x] >= 2, x, Reals]").unwrap(),
      "x <= -2 || x >= 2"
    );
    // Shifted argument: -1 < x < 3.
    assert_eq!(
      interpret("Reduce[Abs[x - 1] < 2, x, Reals]").unwrap(),
      "Inequality[-1, Less, x, Less, 3]"
    );
    // A constant coefficient (Abs[2 x] evaluates to 2 Abs[x]) divides through.
    assert_eq!(
      interpret("Reduce[Abs[2 x] < 6, x, Reals]").unwrap(),
      "Inequality[-3, Less, x, Less, 3]"
    );
    // The bound flips with a negative coefficient.
    assert_eq!(
      interpret("Reduce[-2 Abs[x] > -6, x, Reals]").unwrap(),
      "Inequality[-3, Less, x, Less, 3]"
    );
    // Quadratic argument is solved on the bare polynomial.
    assert_eq!(
      interpret("Reduce[Abs[x^2 - 1] < 3, x, Reals]").unwrap(),
      "Inequality[-2, Less, x, Less, 2]"
    );
  }

  #[test]
  fn reduce_abs_inequality_boundary_reals() {
    // c <= 0 boundaries.
    assert_eq!(interpret("Reduce[Abs[x] < 0, x, Reals]").unwrap(), "False");
    assert_eq!(
      interpret("Reduce[Abs[x] <= 0, x, Reals]").unwrap(),
      "x == 0"
    );
    assert_eq!(
      interpret("Reduce[Abs[x] > 0, x, Reals]").unwrap(),
      "x < 0 || x > 0"
    );
    assert_eq!(interpret("Reduce[Abs[x] >= 0, x, Reals]").unwrap(), "True");
    assert_eq!(interpret("Reduce[Abs[x] > -1, x, Reals]").unwrap(), "True");
  }

  #[test]
  fn reduce_abs_not_equal_reals() {
    assert_eq!(
      interpret("Reduce[Abs[x] != 2, x, Reals]").unwrap(),
      "x < -2 || Inequality[-2, Less, x, Less, 2] || x > 2"
    );
    assert_eq!(
      interpret("Reduce[Abs[x] != 0, x, Reals]").unwrap(),
      "x < 0 || x > 0"
    );
    // c < 0: every real satisfies it.
    assert_eq!(interpret("Reduce[Abs[x] != -1, x, Reals]").unwrap(), "True");
  }

  // Reduce[..., Modulus -> n] enumerates solutions in Z/nZ.
  #[test]
  fn reduce_modulus_one_var_quadratic() {
    assert_eq!(
      interpret("Reduce[x^2 == 1, x, Modulus -> 5]").unwrap(),
      "x == 1 || x == 4"
    );
  }

  #[test]
  fn reduce_modulus_one_var_quadratic_mod4() {
    assert_eq!(
      interpret("Reduce[x^2 == 1, x, Modulus -> 4]").unwrap(),
      "x == 1 || x == 3"
    );
  }

  // Two-variable polynomial mod 4 (the audit case).
  #[test]
  fn reduce_modulus_two_vars() {
    assert_eq!(
      interpret("Reduce[x^5 == y^4 + x*y + 1, {x, y}, Modulus -> 4]").unwrap(),
      "(x == 1 && y == 0) || (x == 1 && y == 3) || (x == 2 && y == 1) || \
       (x == 2 && y == 3) || (x == 3 && y == 2) || (x == 3 && y == 3)"
    );
  }

  // No solutions returns False.
  #[test]
  fn reduce_modulus_no_solutions() {
    assert_eq!(
      interpret("Reduce[x^2 == 2, x, Modulus -> 4]").unwrap(),
      "False"
    );
  }

  // ── Linear equations ──

  #[test]
  fn linear_equation() {
    assert_eq!(interpret("Reduce[2*x + 3 == 7, x]").unwrap(), "x == 2");
  }

  #[test]
  fn linear_equation_negative() {
    assert_eq!(interpret("Reduce[x - 5 == 0, x]").unwrap(), "x == 5");
  }

  #[test]
  fn trivial_equation() {
    assert_eq!(interpret("Reduce[x == 5, x]").unwrap(), "x == 5");
  }

  // ── Quadratic equations ──

  #[test]
  fn quadratic_integer_roots() {
    assert_eq!(
      interpret("Reduce[x^2 - 4 == 0, x]").unwrap(),
      "x == -2 || x == 2"
    );
  }

  #[test]
  fn quadratic_two_roots() {
    assert_eq!(
      interpret("Reduce[x^2 + x - 6 == 0, x]").unwrap(),
      "x == -3 || x == 2"
    );
  }

  #[test]
  fn quadratic_repeated_root() {
    assert_eq!(
      interpret("Reduce[x^2 + 2*x + 1 == 0, x]").unwrap(),
      "x == -1"
    );
  }

  #[test]
  fn quadratic_irrational_roots() {
    assert_eq!(
      interpret("Reduce[x^2 - 3 == 0, x]").unwrap(),
      "x == -Sqrt[3] || x == Sqrt[3]"
    );
  }

  #[test]
  fn quadratic_complex_roots() {
    assert_eq!(
      interpret("Reduce[x^2 + 1 == 0, x]").unwrap(),
      "x == -I || x == I"
    );
  }

  // ── Higher degree equations (via factoring) ──

  #[test]
  fn cubic_equation() {
    assert_eq!(
      interpret("Reduce[x^3 - 3*x^2 + 2*x == 0, x]").unwrap(),
      "x == 0 || x == 1 || x == 2"
    );
  }

  #[test]
  fn cubic_factored() {
    assert_eq!(
      interpret("Reduce[(x - 1)*(x - 2)*(x - 3) == 0, x]").unwrap(),
      "x == 1 || x == 2 || x == 3"
    );
  }

  #[test]
  fn quartic_factored() {
    assert_eq!(
      interpret("Reduce[x*(x - 1)*(x - 2)*(x - 3) == 0, x]").unwrap(),
      "x == 0 || x == 1 || x == 2 || x == 3"
    );
  }

  // ── Domain filtering ──

  #[test]
  fn complex_roots_over_reals() {
    assert_eq!(
      interpret("Reduce[x^2 + 1 == 0, x, Reals]").unwrap(),
      "False"
    );
  }

  #[test]
  fn complex_roots_over_integers() {
    assert_eq!(
      interpret("Reduce[x^2 + 1 == 0, x, Integers]").unwrap(),
      "False"
    );
  }

  #[test]
  fn real_roots_over_reals() {
    assert_eq!(
      interpret("Reduce[x^2 - 1 == 0, x, Reals]").unwrap(),
      "x == -1 || x == 1"
    );
  }

  // ── Or (disjunction) ──

  #[test]
  fn reduce_or() {
    assert_eq!(
      interpret("Reduce[x == 1 || x == 2, x]").unwrap(),
      "x == 1 || x == 2"
    );
  }

  // ── Simple inequalities ──

  #[test]
  fn simple_inequality_gt() {
    assert_eq!(interpret("Reduce[x > 0, x]").unwrap(), "x > 0");
  }

  // ── Quadratic inequalities ──

  #[test]
  fn quadratic_inequality_less() {
    assert_eq!(
      interpret("Reduce[x^2 < 4, x]").unwrap(),
      "Inequality[-2, Less, x, Less, 2]"
    );
  }

  #[test]
  fn quadratic_inequality_greater() {
    assert_eq!(
      interpret("Reduce[x^2 - 1 > 0, x]").unwrap(),
      "x < -1 || x > 1"
    );
  }

  #[test]
  fn quadratic_inequality_geq() {
    assert_eq!(
      interpret("Reduce[x^2 - 1 >= 0, x]").unwrap(),
      "x <= -1 || x >= 1"
    );
  }

  #[test]
  fn factored_inequality_less() {
    assert_eq!(
      interpret("Reduce[(x - 1)*(x + 2) < 0, x]").unwrap(),
      "Inequality[-2, Less, x, Less, 1]"
    );
  }

  #[test]
  fn factored_inequality_leq() {
    assert_eq!(
      interpret("Reduce[(x - 1)*(x + 2) <= 0, x]").unwrap(),
      "Inequality[-2, LessEqual, x, LessEqual, 1]"
    );
  }

  #[test]
  fn factored_inequality_greater() {
    assert_eq!(
      interpret("Reduce[(x - 1)*(x + 2) > 0, x]").unwrap(),
      "x < -2 || x > 1"
    );
  }

  // ── Always true / always false inequalities ──

  #[test]
  fn always_true_inequality() {
    assert_eq!(
      interpret("Reduce[x^2 + 1 > 0, x]").unwrap(),
      "Element[x, Reals]"
    );
  }

  #[test]
  fn always_true_with_reals_domain() {
    assert_eq!(interpret("Reduce[x^2 + 1 > 0, x, Reals]").unwrap(), "True");
  }

  #[test]
  fn always_false_inequality() {
    assert_eq!(interpret("Reduce[x^2 + 1 < 0, x]").unwrap(), "False");
  }

  // ── And (conjunction) ──

  #[test]
  fn equation_with_inequality_constraint() {
    assert_eq!(interpret("Reduce[x^2 == 9 && x > 0, x]").unwrap(), "x == 3");
  }

  #[test]
  fn combined_inequalities() {
    assert_eq!(
      interpret("Reduce[x > 0 && x < 5 && x > 3, x]").unwrap(),
      "Inequality[3, Less, x, Less, 5]"
    );
  }

  #[test]
  fn combined_two_bounds() {
    assert_eq!(
      interpret("Reduce[x > 2 && x < 10, x]").unwrap(),
      "Inequality[2, Less, x, Less, 10]"
    );
  }

  #[test]
  fn mixed_equation_inequality() {
    assert_eq!(
      interpret("Reduce[x^2 <= 4 && x > 0, x]").unwrap(),
      "Inequality[0, Less, x, LessEqual, 2]"
    );
  }

  // Over the integers, a bounded two-sided interval enumerates the contained
  // integers (respecting strict vs non-strict bounds); without a domain it
  // stays an Inequality.
  #[test]
  fn integers_bounded_interval_strict() {
    assert_eq!(
      interpret("Reduce[x > 2 && x < 5, x, Integers]").unwrap(),
      "x == 3 || x == 4"
    );
  }

  #[test]
  fn integers_bounded_interval_inclusive() {
    assert_eq!(
      interpret("Reduce[0 <= x <= 3, x, Integers]").unwrap(),
      "x == 0 || x == 1 || x == 2 || x == 3"
    );
  }

  #[test]
  fn integers_bounded_interval_mixed_strictness() {
    assert_eq!(
      interpret("Reduce[1 < x <= 4, x, Integers]").unwrap(),
      "x == 2 || x == 3 || x == 4"
    );
    assert_eq!(
      interpret("Reduce[x >= 2 && x < 6, x, Integers]").unwrap(),
      "x == 2 || x == 3 || x == 4 || x == 5"
    );
  }

  #[test]
  fn integers_bounded_interval_empty() {
    assert_eq!(
      interpret("Reduce[2 < x < 3, x, Integers]").unwrap(),
      "False"
    );
  }

  #[test]
  fn integers_bounded_interval_single() {
    assert_eq!(
      interpret("Reduce[2 <= x <= 2, x, Integers]").unwrap(),
      "x == 2"
    );
  }

  #[test]
  fn integers_bounded_interval_no_domain_stays_inequality() {
    // Without the Integers domain the interval form is retained.
    assert_eq!(
      interpret("Reduce[x > 2 && x < 5, x]").unwrap(),
      "Inequality[2, Less, x, Less, 5]"
    );
  }

  // A single one-sided bound over the integers is tightened to the nearest
  // admissible integer and paired with the domain-membership conjunct, matching
  // wolframscript: Reduce[x > 2, x, Integers] -> Element[x, Integers] && x >= 3.
  #[test]
  fn integers_one_sided_strict_lower() {
    assert_eq!(
      interpret("Reduce[x > 2, x, Integers]").unwrap(),
      "Element[x, Integers] && x >= 3"
    );
  }

  #[test]
  fn integers_one_sided_inclusive_lower() {
    assert_eq!(
      interpret("Reduce[x >= 2, x, Integers]").unwrap(),
      "Element[x, Integers] && x >= 2"
    );
  }

  #[test]
  fn integers_one_sided_strict_upper() {
    assert_eq!(
      interpret("Reduce[x < 5, x, Integers]").unwrap(),
      "Element[x, Integers] && x <= 4"
    );
  }

  #[test]
  fn integers_one_sided_inclusive_upper() {
    assert_eq!(
      interpret("Reduce[x <= 5, x, Integers]").unwrap(),
      "Element[x, Integers] && x <= 5"
    );
  }

  #[test]
  fn integers_one_sided_negative_bound() {
    assert_eq!(
      interpret("Reduce[x < -3, x, Integers]").unwrap(),
      "Element[x, Integers] && x <= -4"
    );
  }

  // A non-integer rational bound is rounded inward to the nearest integer; an
  // integer coefficient on the variable is divided out first.
  #[test]
  fn integers_one_sided_rational_bound() {
    assert_eq!(
      interpret("Reduce[x > 5/2, x, Integers]").unwrap(),
      "Element[x, Integers] && x >= 3"
    );
    assert_eq!(
      interpret("Reduce[2 x > 5, x, Integers]").unwrap(),
      "Element[x, Integers] && x >= 3"
    );
  }

  // Over the integers, a bounded interval carrying an extra `Mod[x, n] == k`
  // constraint enumerates the interval and keeps the congruent integers,
  // matching wolframscript:
  //   Reduce[Mod[x,3]==1 && 0<=x<=10, x, Integers]
  //     -> x == 1 || x == 4 || x == 7 || x == 10.
  #[test]
  fn integers_bounded_with_mod_constraint() {
    assert_eq!(
      interpret("Reduce[Mod[x, 3] == 1 && 0 <= x <= 10, x, Integers]").unwrap(),
      "x == 1 || x == 4 || x == 7 || x == 10"
    );
    assert_eq!(
      interpret("Reduce[Mod[x, 2] == 0 && 1 <= x <= 8, x, Integers]").unwrap(),
      "x == 2 || x == 4 || x == 6 || x == 8"
    );
  }

  #[test]
  fn integers_bounded_with_mod_constraint_strict() {
    assert_eq!(
      interpret("Reduce[Mod[x, 3] == 1 && 0 < x < 10, x, Integers]").unwrap(),
      "x == 1 || x == 4 || x == 7"
    );
    assert_eq!(
      interpret("Reduce[Mod[x, 3] == 1 && 0 < x < 3, x, Integers]").unwrap(),
      "x == 1"
    );
  }

  // The bound may be written with the variable on the right (`10 >= x >= 0`).
  #[test]
  fn integers_bounded_with_mod_reversed_chain() {
    assert_eq!(
      interpret("Reduce[10 >= x >= 0 && Mod[x, 4] == 2, x, Integers]").unwrap(),
      "x == 2 || x == 6 || x == 10"
    );
  }

  // An empty residue class within the range collapses to False.
  #[test]
  fn integers_bounded_with_mod_constraint_empty() {
    assert_eq!(
      interpret("Reduce[Mod[x, 5] == 0 && 1 <= x <= 4, x, Integers]").unwrap(),
      "False"
    );
  }

  // Excluded values (`x != v`) are filtered out of the enumerated interval,
  // matching wolframscript:
  //   Reduce[1<=x<=4 && x!=2, x, Integers] -> x == 1 || x == 3 || x == 4.
  #[test]
  fn integers_bounded_with_unequal_constraints() {
    assert_eq!(
      interpret("Reduce[1 <= x <= 4 && x != 2, x, Integers]").unwrap(),
      "x == 1 || x == 3 || x == 4"
    );
    assert_eq!(
      interpret("Reduce[1 <= x <= 10 && x != 3 && x != 7, x, Integers]")
        .unwrap(),
      "x == 1 || x == 2 || x == 4 || x == 5 || x == 6 || x == 8 || x == 9 || x == 10"
    );
  }

  // Without the Integers domain a one-sided bound is left as the bare
  // comparison.
  #[test]
  fn integers_one_sided_no_domain_stays_comparison() {
    assert_eq!(interpret("Reduce[x > 2, x]").unwrap(), "x > 2");
  }

  // ── Reduce InputForm: chained inequalities use Inequality[] head ──

  #[test]
  fn reduce_quadratic_inequality_input_form() {
    assert_eq!(
      interpret("ToString[Reduce[x^2 < 4, x], InputForm]").unwrap(),
      "Inequality[-2, Less, x, Less, 2]"
    );
  }

  #[test]
  fn reduce_factored_inequality_input_form() {
    assert_eq!(
      interpret("ToString[Reduce[(x - 1)*(x + 2) < 0, x], InputForm]").unwrap(),
      "Inequality[-2, Less, x, Less, 1]"
    );
  }

  #[test]
  fn reduce_factored_inequality_leq_input_form() {
    assert_eq!(
      interpret("ToString[Reduce[(x - 1)*(x + 2) <= 0, x], InputForm]")
        .unwrap(),
      "Inequality[-2, LessEqual, x, LessEqual, 1]"
    );
  }

  #[test]
  fn reduce_combined_inequalities_input_form() {
    assert_eq!(
      interpret("ToString[Reduce[x > 0 && x < 5 && x > 3, x], InputForm]")
        .unwrap(),
      "Inequality[3, Less, x, Less, 5]"
    );
  }

  #[test]
  fn reduce_two_bounds_input_form() {
    assert_eq!(
      interpret("ToString[Reduce[x > 2 && x < 10, x], InputForm]").unwrap(),
      "Inequality[2, Less, x, Less, 10]"
    );
  }

  // ── And of a higher-degree inequality with a linear constraint ──
  // The cubic factor reduces to a disjunction (`-1<x<0 || x>1`); the And must
  // distribute over that Or and intersect each branch with the linear bound.
  // Regression: the compound-bound Or-branch used to be wrapped in an
  // unevaluated Reduce[...] and silently dropped, so the whole result collapsed
  // to just the linear constraint.

  #[test]
  fn reduce_cubic_and_upper_bound() {
    assert_eq!(
      interpret("ToString[Reduce[x^3 - x > 0 && x < 1/2, x], InputForm]")
        .unwrap(),
      "Inequality[-1, Less, x, Less, 0]"
    );
  }

  #[test]
  fn reduce_cubic_and_lower_bound_selects_branch() {
    assert_eq!(
      interpret("Reduce[x^3 - x > 0 && x > 0, x]").unwrap(),
      "x > 1"
    );
  }

  #[test]
  fn reduce_cubic_and_inclusive_bound() {
    assert_eq!(
      interpret("ToString[Reduce[x^3 - x >= 0 && x <= 1/2, x], InputForm]")
        .unwrap(),
      "Inequality[-1, LessEqual, x, LessEqual, 0]"
    );
  }

  #[test]
  fn reduce_quartic_and_lower_bound() {
    assert_eq!(
      interpret("ToString[Reduce[x^4 - 5 x^2 + 4 < 0 && x > 0, x], InputForm]")
        .unwrap(),
      "Inequality[1, Less, x, Less, 2]"
    );
  }

  // ── Multi-variable systems ──

  #[test]
  fn two_variable_linear_system() {
    assert_eq!(
      interpret("Reduce[x + y == 5 && x - y == 1, {x, y}]").unwrap(),
      "x == 3 && y == 2"
    );
  }

  #[test]
  fn two_variable_list_input() {
    assert_eq!(
      interpret("Reduce[{x + y == 5, x - y == 1}, {x, y}]").unwrap(),
      "x == 3 && y == 2"
    );
  }

  // A single equation compared as equal-length lists threads into the
  // conjunction of componentwise equations, matching how Solve already
  // handles `{a, b} == {c, d}`.
  #[test]
  fn vector_equation_threads_into_scalar_equations() {
    assert_eq!(
      interpret("Reduce[{x, y} == {1, 2}, {x, y}]").unwrap(),
      "x == 1 && y == 2"
    );
  }

  #[test]
  fn vector_equation_threads_and_solves() {
    assert_eq!(
      interpret("Reduce[{x + y, x - y} == {5, 1}, {x, y}]").unwrap(),
      "x == 3 && y == 2"
    );
  }

  // ── Linear Diophantine equations over Integers ──
  //
  // A single linear equation with more unknowns than equations is
  // underdetermined: expressing one variable directly in terms of the others
  // (as the general elimination path does for unrestricted domains) only
  // yields integer values for every integer assignment to the free variables
  // when every coefficient divides evenly, which isn't true in general. Over
  // Integers, Reduce must instead parametrize the full solution lattice with
  // fresh integer parameters `C[1], C[2], ...`.

  #[test]
  fn diophantine_homogeneous_two_var() {
    // 2x == 4y has general solution x = 2t, y = t for integer t — not
    // y == x/2, which is non-integral for odd x.
    assert_eq!(
      interpret("Reduce[2 x == 4 y, {x, y}, Integers]").unwrap(),
      "Element[C[1], Integers] && x == 2*C[1] && y == C[1]"
    );
  }

  #[test]
  fn diophantine_coprime_coefficients() {
    assert_eq!(
      interpret("Reduce[3 x + 5 y == 1, {x, y}, Integers]").unwrap(),
      "Element[C[1], Integers] && x == 2 + 5*C[1] && y == -1 - 3*C[1]"
    );
  }

  // Two parameters share one membership conjunct, and the lattice basis is
  // reported in Hermite normal form: echelon by variable, positive pivots.
  #[test]
  fn diophantine_three_variables() {
    assert_eq!(
      interpret("Reduce[2 x + 3 y == 5 z, {x, y, z}, Integers]").unwrap(),
      "Element[C[1] | C[2], Integers] && x == C[1] && y == C[1] + 5*C[2] && z == C[1] + 3*C[2]"
    );
  }

  // The particular solution is reduced against the lattice, so each pivot
  // coordinate is the smallest non-negative member of its residue class.
  #[test]
  fn diophantine_offset_is_reduced() {
    assert_eq!(
      interpret("Reduce[3 x + 5 y == 7, {x, y}, Integers]").unwrap(),
      "Element[C[1], Integers] && x == 4 + 5*C[1] && y == -1 - 3*C[1]"
    );
    assert_eq!(
      interpret("Reduce[6 x + 4 y == 10, {x, y}, Integers]").unwrap(),
      "Element[C[1], Integers] && x == 1 + 2*C[1] && y == 1 - 3*C[1]"
    );
  }

  // A variable the equation never mentions is left as itself, under its own
  // membership conjunct, rather than being given a parameter.
  #[test]
  fn diophantine_untouched_variable_stays_itself() {
    assert_eq!(
      interpret("Reduce[2 x == 4, {x, y}, Integers]").unwrap(),
      "Element[y, Integers] && x == 2"
    );
    assert_eq!(
      interpret("Reduce[2 x + 3 y == 5 z, {x, y, z, w}, Integers]").unwrap(),
      "Element[w, Integers] && Element[C[1] | C[2], Integers] \
       && x == C[1] && y == C[1] + 5*C[2] && z == C[1] + 3*C[2]"
    );
  }

  // A system of linear equations is one lattice, parametrized jointly.
  #[test]
  fn diophantine_system() {
    assert_eq!(
      interpret("Reduce[{2 x == y, 3 y == 2 z}, {x, y, z}, Integers]").unwrap(),
      "Element[C[1], Integers] && x == C[1] && y == 2*C[1] && z == 3*C[1]"
    );
    assert_eq!(
      interpret("Reduce[2 x == y && 3 y == 2 z, {x, y, z}, Integers]").unwrap(),
      "Element[C[1], Integers] && x == C[1] && y == 2*C[1] && z == 3*C[1]"
    );
    assert_eq!(
      interpret("Reduce[{a + b == c + d, a - b == 1}, {a, b, c, d}, Integers]")
        .unwrap(),
      "Element[C[1] | C[2], Integers] && a == C[1] && b == -1 + C[1] \
       && c == C[2] && d == -1 + 2*C[1] - C[2]"
    );
    assert_eq!(
      interpret(
        "Reduce[{x + 2 y + 3 z == 6, 4 x + 5 y + 6 z == 15}, {x, y, z}, \
         Integers]"
      )
      .unwrap(),
      "Element[C[1], Integers] && x == C[1] && y == 3 - 2*C[1] && z == C[1]"
    );
    assert_eq!(
      interpret("Reduce[x == 2 y && z == 3, {x, y, z}, Integers]").unwrap(),
      "Element[C[1], Integers] && x == 2*C[1] && y == C[1] && z == 3"
    );
    assert_eq!(
      interpret("Reduce[{x + y == 2, x - y == 2}, {x, y}, Integers]").unwrap(),
      "x == 2 && y == 0"
    );
    assert_eq!(
      interpret("Reduce[{x + y == 1, x - y == 2}, {x, y}, Integers]").unwrap(),
      "False"
    );
  }

  // A linear system with radical coefficients — the invariance conditions
  // of a matrix under a 60° rotation, a dependent system — is eliminated
  // exactly, never dividing by an unrecognized zero coefficient.
  #[test]
  fn linear_system_with_radical_coefficients() {
    assert_eq!(
      interpret(
        "With[{m = Array[a, {3, 3}], r = {{1/2, -Sqrt[3]/2, 0}, \
         {Sqrt[3]/2, 1/2, 0}, {0, 0, 1}}}, \
         Reduce[m == r.m.Transpose[r], Flatten[m]]]"
      )
      .unwrap(),
      "a[1, 3] == 0 && a[2, 1] == -a[1, 2] && a[2, 2] == a[1, 1] && \
       a[2, 3] == 0 && a[3, 1] == 0 && a[3, 2] == 0"
    );
    assert_eq!(
      interpret("Reduce[{x + Sqrt[2] y == 1, Sqrt[2] x + 2 y == 0}, {x, y}]")
        .unwrap(),
      "False"
    );
    assert!(
      !interpret(
        "Reduce[{a == (a/2 - (Sqrt[3]*c)/2)/2 - \
         (Sqrt[3]*(b/2 - (Sqrt[3]*d)/2))/2, d == (Sqrt[3]*((Sqrt[3]*a)/2 \
         + c/2))/2 + ((Sqrt[3]*b)/2 + d/2)/2}, {a, b, c, d}]"
      )
      .unwrap()
      .contains("Indeterminate")
    );
  }

  // A congruence in a system of equations restricts the lattice.
  #[test]
  fn diophantine_system_with_congruence() {
    assert_eq!(
      interpret(
        "Reduce[Mod[x + 2 y, 4] == 1 && x == 3 y + 1, {x, y}, Integers]"
      )
      .unwrap(),
      "Element[C[1], Integers] && x == 1 + 12*C[1] && y == 4*C[1]"
    );
    assert_eq!(
      interpret("Reduce[Mod[x + y, 3] == 1 && x == 2 y, {x, y}, Integers]")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Reduce[Mod[x + y, 3] == 4 && x == 2 y, {x, y}, Integers]")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret(
        "Solve[Mod[x + 2 y, 4] == 1 && x == 3 y + 1, {x, y}, Integers]"
      )
      .unwrap(),
      "{{x -> ConditionalExpression[1 + 12*C[1], Element[C[1], Integers]], \
       y -> ConditionalExpression[4*C[1], Element[C[1], Integers]]}}"
    );
  }

  // Solve takes a congruence's residue class from Reduce.
  #[test]
  fn solve_congruence_over_integers() {
    assert_eq!(
      interpret("Solve[Mod[x, 3] == 1, x, Integers]").unwrap(),
      "{{x -> ConditionalExpression[1 + 3*C[1], Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[Mod[x, 3] == 1 && Mod[x, 2] == 0, x, Integers]")
        .unwrap(),
      "{{x -> ConditionalExpression[4 + 6*C[1], Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[Mod[x, 3] == 1 && 0 <= x < 10, x, Integers]").unwrap(),
      "{{x -> 1}, {x -> 4}, {x -> 7}}"
    );
  }

  // A coefficient of -1 is read as the integer it is.
  #[test]
  fn diophantine_negative_unit_coefficient() {
    assert_eq!(
      interpret("Reduce[x - y == 3, {x, y}, Integers]").unwrap(),
      "Element[C[1], Integers] && x == C[1] && y == -3 + C[1]"
    );
  }

  // Solve over the integers gives the same lattice as rules, the parametric
  // values under the membership conditions.
  #[test]
  fn diophantine_solve_rules() {
    assert_eq!(
      interpret("Solve[3 x + 5 y == 7, {x, y}, Integers]").unwrap(),
      "{{x -> ConditionalExpression[4 + 5*C[1], Element[C[1], Integers]], \
       y -> ConditionalExpression[-1 - 3*C[1], Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[{2 x == y, 3 y == 2 z}, {x, y, z}, Integers]").unwrap(),
      "{{x -> ConditionalExpression[C[1], Element[C[1], Integers]], \
       y -> ConditionalExpression[2*C[1], Element[C[1], Integers]], \
       z -> ConditionalExpression[3*C[1], Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[x == 2 y && z == 3, {x, y, z}, Integers]").unwrap(),
      "{{x -> ConditionalExpression[2*C[1], Element[C[1], Integers]], \
       y -> ConditionalExpression[C[1], Element[C[1], Integers]], z -> 3}}"
    );
    assert_eq!(
      interpret("Solve[x == 2 y, {x, y, z}, Integers]").unwrap(),
      "{{x -> ConditionalExpression[2*C[1], Element[z, Integers] && \
       Element[C[1], Integers]], y -> ConditionalExpression[C[1], \
       Element[z, Integers] && Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[{x + y == 2, x - y == 2}, {x, y}, Integers]").unwrap(),
      "{{x -> 2, y -> 0}}"
    );
    assert_eq!(
      interpret("Solve[{x + y == 1, x - y == 2}, {x, y}, Integers]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn diophantine_no_solution_when_gcd_does_not_divide_target() {
    // gcd(2, 4) = 2 does not divide 5, so no integer x, y satisfy this.
    assert_eq!(
      interpret("Reduce[2 x + 4 y == 5, {x, y}, Integers]").unwrap(),
      "False"
    );
  }

  #[test]
  fn diophantine_unrestricted_domain_still_solves_directly() {
    // Without the Integers domain, expressing y directly in terms of x is
    // correct — only the integer-parametrized form is required over Integers.
    assert_eq!(interpret("Reduce[2 x == 4 y, {x, y}]").unwrap(), "y == x/2");
  }

  // ── Multi-variable nonlinear ──

  #[test]
  fn reduce_two_var_nonlinear() {
    assert_eq!(
      interpret("Reduce[x^2 - y^3 == 1, {x, y}]").unwrap(),
      "y == (-1 + x^2)^(1/3) || y == -((-1)^(1/3)*(-1 + x^2)^(1/3)) || y == (-1)^(2/3)*(-1 + x^2)^(1/3)"
    );
  }

  #[test]
  fn reduce_two_var_solve_for_lower_degree() {
    assert_eq!(
      interpret("Reduce[x^5 - y^2 == 1, {x, y}]").unwrap(),
      "y == -Sqrt[-1 + x^5] || y == Sqrt[-1 + x^5]"
    );
  }

  // ── Cubic with expanded polynomial ──

  #[test]
  fn cubic_expanded() {
    assert_eq!(
      interpret("Reduce[x^3 - 6 x^2 + 11 x - 6 == 0, x]").unwrap(),
      "x == 1 || x == 2 || x == 3"
    );
  }

  // Higher-degree polynomial inequalities use a root sign chart. Previously
  // these returned False (the numeric test point collapsed to the 0.0 fallback).
  #[test]
  fn cubic_and_quartic_inequalities() {
    assert_eq!(
      interpret("Reduce[x^3 - x > 0, x]").unwrap(),
      "Inequality[-1, Less, x, Less, 0] || x > 1"
    );
    assert_eq!(
      interpret("Reduce[x^3 - x < 0, x]").unwrap(),
      "x < -1 || Inequality[0, Less, x, Less, 1]"
    );
    assert_eq!(interpret("Reduce[x^3 > 8, x]").unwrap(), "x > 2");
    assert_eq!(
      interpret("Reduce[x^4 - 1 > 0, x]").unwrap(),
      "x < -1 || x > 1"
    );
    assert_eq!(
      interpret("Reduce[(x - 1) (x - 2) (x - 3) > 0, x]").unwrap(),
      "Inequality[1, Less, x, Less, 2] || x > 3"
    );
  }

  // Inclusive comparisons include the boundary roots.
  #[test]
  fn higher_degree_inclusive_inequalities() {
    assert_eq!(
      interpret("Reduce[x^3 - x >= 0, x]").unwrap(),
      "Inequality[-1, LessEqual, x, LessEqual, 0] || x >= 1"
    );
    assert_eq!(
      interpret("Reduce[x^3 - x <= 0, x]").unwrap(),
      "x <= -1 || Inequality[0, LessEqual, x, LessEqual, 1]"
    );
    assert_eq!(interpret("Reduce[x^3 >= 8, x]").unwrap(), "x >= 2");
    assert_eq!(
      interpret("Reduce[x^4 - 1 >= 0, x]").unwrap(),
      "x <= -1 || x >= 1"
    );
    // A double root with no satisfied neighborhood is an isolated point.
    assert_eq!(interpret("Reduce[(x - 1)^2 <= 0, x]").unwrap(), "x == 1");
  }

  #[test]
  fn quadratic_ineq_with_sign_constraint_negative() {
    // x^2 > 4 && x < 0  →  x < -2
    assert_eq!(interpret("Reduce[x^2 > 4 && x < 0, x]").unwrap(), "x < -2");
  }

  #[test]
  fn quadratic_ineq_with_sign_constraint_positive() {
    // x^2 > 4 && x > 0  →  x > 2
    assert_eq!(interpret("Reduce[x^2 > 4 && x > 0, x]").unwrap(), "x > 2");
  }

  #[test]
  fn quadratic_ineq_with_range_constraint() {
    // x^2 > 4 && x > 0 && x < 10  →  2 < x < 10
    assert_eq!(
      interpret("Reduce[x^2 > 4 && x > 0 && x < 10, x]").unwrap(),
      "Inequality[2, Less, x, Less, 10]"
    );
  }

  // ── Inverse trig (degrees) ──

  #[test]
  fn arc_cos_degrees_greater_than_60() {
    // arccos(x) > 60° iff -1 <= x < cos(60°) = 1/2.
    assert_eq!(
      interpret("Reduce[ArcCosDegrees[x] > 60, x]").unwrap(),
      "Inequality[-1, LessEqual, x, Less, 1/2]"
    );
  }

  #[test]
  fn arc_sin_degrees_greater_than_60() {
    // arcsin(x) > 60° iff sin(60°) = Sqrt[3]/2 < x <= 1.
    assert_eq!(
      interpret("Reduce[ArcSinDegrees[x] > 60, x]").unwrap(),
      "Inequality[Sqrt[3]/2, Less, x, LessEqual, 1]"
    );
  }

  #[test]
  fn arc_tan_degrees_greater_than_60() {
    // arctan(x) > 60° iff x > tan(60°) = Sqrt[3].
    assert_eq!(
      interpret("Reduce[ArcTanDegrees[x] > 60, x]").unwrap(),
      "x > Sqrt[3]"
    );
  }

  #[test]
  fn arc_cot_degrees_greater_than_60() {
    // arccot(x) > 60° iff 0 <= x < cot(60°) = 1/Sqrt[3].
    assert_eq!(
      interpret("Reduce[ArcCotDegrees[x] > 60, x]").unwrap(),
      "Inequality[0, LessEqual, x, Less, 1/Sqrt[3]]"
    );
  }

  #[test]
  fn arc_csc_degrees_greater_than_60() {
    // arccsc(x) > 60° iff 1 <= x < csc(60°) = 2/Sqrt[3].
    assert_eq!(
      interpret("Reduce[ArcCscDegrees[x] > 60, x]").unwrap(),
      "Inequality[1, LessEqual, x, Less, 2/Sqrt[3]]"
    );
  }

  #[test]
  fn arc_sec_degrees_greater_than_60() {
    // arcsec(x) > 60° iff x > 2 || x <= -1.
    assert_eq!(
      interpret("Reduce[ArcSecDegrees[x] > 60, x]").unwrap(),
      "x > 2 || x <= -1"
    );
  }
}

mod nsolve {
  use super::*;

  // Two circle arcs with exact trig coefficients of a small angle. The
  // back-substituted root is a large canceling sum of radicals whose
  // machine value drifts by ~1e-12, which the exact check in `Equal` used
  // to take for a mismatch, so the only solution was dropped.
  #[test]
  fn radical_system_with_small_exact_angle_keeps_its_root() {
    for (angle, expected) in [
      ("Pi/50", "{0.99994185663, 0.01078347615}"),
      ("Pi/25", "{0.99976698683, 0.02158638546}"),
    ] {
      let code = format!(
        "sols = NSolve[{{y == Sqrt[1 - x^2], \
         y == Sqrt[2 - (x - (Sqrt[2] + Cos[{angle}]))^2] - Sin[{angle}]}}, \
         {{x, y}}]; \
         {{Length[sols], Chop[({{x, y}} /. First[sols]) - {expected}, 10^-10]}}"
      );
      assert_eq!(interpret(&code).unwrap(), "{1, {0, 0}}", "{angle}");
    }
    assert_eq!(
      interpret(
        "Length[Solve[{y == Sqrt[1 - x^2], \
         y == Sqrt[2 - (x - (Sqrt[2] + Cos[Pi/50]))^2] - Sin[Pi/50]}, {x, y}]]"
      )
      .unwrap(),
      "1"
    );
  }

  // A line tangent to a circle meets it in a real double root. Rounding of
  // the machine coefficients used to push the discriminant negative and
  // split that root into a conjugate pair with ~1e-9 imaginary parts.
  #[test]
  fn tangent_line_circle_double_root_is_real() {
    assert_eq!(
      interpret(
        "NSolve[{y == 0., (x - 0.6743742537909496)^2 + \
         (y - 0.2685912942633248)^2 == 0.2685912942633248^2}, {x, y}]"
      )
      .unwrap(),
      "{{x -> 0.6743742537909496, y -> 0.}, \
       {x -> 0.6743742537909496, y -> 0.}}"
    );
    // A slanted tangent whose circle comes out of a longer computation.
    assert_eq!(
      interpret(
        "Chop[Im[{x, y} /. NSolve[{(y - 0.73) (0.07 - 0.97) == \
         (0 - 0.73) (x - 0.97), (x - 0.062583012467254)^2 + \
         (y - 0.02091829882753737)^2 == 0.020918298827542037^2}, \
         {x, y}]], 0]"
      )
      .unwrap(),
      "{{0, 0}, {0, 0}}"
    );
  }

  // Unknowns pinned to exact numbers (`y == 0`) leave a univariate problem, whose
  // solutions wolframscript lists ascending by the one remaining unknown —
  // not descending as for a general system — with the pinned unknowns'
  // rules first. Regression: the two intersections of a circle with the
  // horizontal axis came out swapped.
  #[test]
  fn pinned_unknowns_list_solutions_ascending_by_the_free_one() {
    assert_eq!(
      interpret("NSolve[(x - 1)^2 + (y - 1)^2 == 2 && y == 0, {x, y}]")
        .unwrap(),
      "{{y -> 0., x -> 0.}, {y -> 0., x -> 2.}}"
    );
    assert_eq!(
      interpret(
        "x /. NSolve[(x - 1.02)^2 + (y - 0.7)^2 == 0.56 && y == 0, {x, y}]"
      )
      .unwrap(),
      "{0.7554248688935408, 1.2845751311064593}"
    );
    // Pinned first, with the free unknown listed last.
    assert_eq!(
      interpret("Sign[y /. NSolve[{x == 1/2, x^2 + y^2 == 1.}, {x, y}]]")
        .unwrap(),
      "{-1, 1}"
    );
    // A complex pair ascends by imaginary part.
    assert_eq!(
      interpret("y /. NSolve[{x == 2, x^2 + y^2 == -1.}, {x, y}]").unwrap(),
      "{0. - 2.23606797749979*I, 0. + 2.23606797749979*I}"
    );
  }

  // A genuinely complex pair is kept, however small its imaginary parts.
  #[test]
  fn tiny_genuine_imaginary_parts_are_kept() {
    assert_eq!(
      interpret("NSolve[{y == 2. x, x^2 + y^2 == -1.}, {x, y}]").unwrap(),
      "{{x -> 0. + 0.4472135954999579*I, y -> 0. + 0.8944271909999159*I}, \
       {x -> 0. - 0.4472135954999579*I, y -> 0. - 0.8944271909999159*I}}"
    );
    assert_eq!(
      interpret(
        "Sort[Im[x /. NSolve[{y == 0., x^2 + y^2 == -1.*^-14}, {x, y}]]]"
      )
      .unwrap(),
      "{-1.*^-7, 1.*^-7}"
    );
  }

  // Exact roots are told apart relative to their size: an absolute floor
  // merged the distinct roots `±I/10^10` of a system into one.
  #[test]
  fn tiny_distinct_exact_roots_of_a_system_are_kept() {
    assert_eq!(
      interpret("Solve[{y == 0, x^2 + y^2 == -1/10^20}, {x, y}]").unwrap(),
      "{{x -> -1/10000000000*I, y -> 0}, {x -> I/10000000000, y -> 0}}"
    );
    assert_eq!(
      interpret("Solve[{y == 0, x^2 == 1/10^20}, {x, y}]").unwrap(),
      "{{x -> -1/10000000000, y -> 0}, {x -> 1/10000000000, y -> 0}}"
    );
  }

  // Factoring the rationalized system's polynomial differentiated its huge
  // integer coefficients before reducing them mod p, overflowing i128.
  #[test]
  fn huge_rationalized_coefficients_do_not_overflow() {
    assert_eq!(
      interpret(
        "NSolve[{(y - 0.44) (0.29 - 0.58) == (0 - 0.44) (x - 0.58), \
         (x - 0.6043481160101969)^2 + (y - 0.16929966868588614)^2 == \
         0.16929966868588617^2}, {x, y}]"
      )
      .unwrap(),
      "{{x -> 0.4629899686020044, y -> 0.2624675385685585}, \
       {x -> 0.4629899686020044, y -> 0.2624675385685585}}"
    );
  }

  // An InterpolatingFunction is inverted: the first root in its domain,
  // with NSolve::ifun.
  #[test]
  fn interpolating_function_root() {
    let r = interpret_with_stdout(
      "f = Interpolation[Table[{t, 3 - t^2}, {t, 0, 2, 0.1}]]; NSolve[f[t] == 0, t]",
    )
    .unwrap();
    assert_eq!(r.result, "{{t -> 1.7320508075688772}}");
    assert!(r.warnings.iter().any(|w| w.starts_with("NSolve::ifun:")));
    assert_eq!(
      interpret(
        "f = Interpolation[Table[{t, Sin[t]}, {t, 0, 7, 0.1}]]; NSolve[f[t] == 0.5, t]"
      )
      .unwrap(),
      "{{t -> 0.5235997548400227}}"
    );
    let r = interpret_with_stdout(
      "f = Interpolation[Table[{t, 3 - t^2}, {t, 0, 2, 0.1}]]; Solve[f[t] == 0, t]",
    )
    .unwrap();
    assert_eq!(r.result, "{{t -> 1.7320508075688772}}");
    assert!(r.warnings.iter().any(|w| w.starts_with("Solve::ifun:")));
  }

  // Wolfram's numeric inverse runs FindRoot from 0.365626 (then
  // -0.523097, …) and keeps the first converged root, not the first root in
  // the domain. Demonstration TrajectoryOfATennisServe solves for the
  // bounce of a curve that starts on the court (y == 0 at t == 0): the
  // answer is the later crossing, not t == 0.
  #[test]
  fn interpolating_function_root_from_wolframs_starting_points() {
    assert_eq!(
      interpret(
        "b = Interpolation[{{0, -1.}, {0.1, 0.}, {0.2, 1.}, {0.4, 1.2}, \
         {0.6, 1.1}, {0.8, 1.}, {0.95, 0.}, {1, -0.5}}]; \
         Round[10^6 {t /. Quiet[Solve[b[t] == 0, t]][[1]], \
         t /. Quiet[Solve[b[t] == 0.5, t]][[1]]}]"
      )
      .unwrap(),
      "{950000, 888802}"
    );
    assert_eq!(
      interpret(
        "f = Interpolation[Table[{t, t (0.7 - t)}, {t, 0, 1, 0.05}]]; \
         Round[10^6 t /. Quiet[NSolve[f[t] == 0, t]][[1]]]"
      )
      .unwrap(),
      "700000"
    );
    // Without a root in the domain, a monotone function is inverted on its
    // extrapolation.
    assert_eq!(
      interpret(
        "Quiet[Solve[Interpolation[{{0, 1.}, {1, 2.}, {2, 3.}}][t] == 0, t]]"
      )
      .unwrap(),
      "{{t -> -1.}}"
    );
  }

  #[test]
  fn linear_equation() {
    assert_eq!(interpret("NSolve[x - 5 == 0, x]").unwrap(), "{{x -> 5.}}");
  }

  #[test]
  fn quadratic_integer_roots() {
    assert_eq!(
      interpret("NSolve[x^2 - 4 == 0, x]").unwrap(),
      "{{x -> -2.}, {x -> 2.}}"
    );
  }

  #[test]
  fn quadratic_irrational_roots() {
    assert_eq!(
      interpret("NSolve[x^2 + x - 1 == 0, x]").unwrap(),
      "{{x -> -1.618033988749895}, {x -> 0.6180339887498948}}"
    );
  }

  // A multi-variable polynomial system lists the eliminated variable's roots
  // descending (the larger intersection first), unlike the ascending
  // single-variable order. Ground truth: the kernel-saved definitions of the
  // Freese-dissection Demonstration notebook, whose `p8 = sol[[2]]` is the
  // smaller root {-0.16669911088252198, -0.8090169943749475}.
  #[test]
  fn nsolve_never_reports_ratnz() {
    let r = interpret_with_stdout(
      "Length[NSolve[{u Cos[0.5], u Sin[0.5]} == (1-t)^2 {-2.8,-1.} + \
       2(1-t)t {0.,1.} + t^2 {2.8,-1.}]]",
    )
    .unwrap();
    assert_eq!(r.result, "2");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }

  #[test]
  fn line_circle_with_simple_decimals_numericizes_the_closed_form() {
    // The rationalized system's quadratic is numericized from its closed
    // form instead of being solved and simplified in radicals, which cost
    // seconds per intersection (AConcurrencyOfLinesJoiningOrthocenters).
    // A two-unknown system lists the root farther from zero first.
    assert_eq!(
      interpret(
        "Round[{x, y} /. NSolve[{(y - 0.2) 1.5 == 0.5 (x - 0.1), \
         (x - 0.3)^2 + (y - 0.4)^2 == 1.2^2}, {x, y}], 10.^-12]"
      )
      .unwrap(),
      "{{1.472077735847, 0.657359245282}, {-0.792077735847, -0.097359245282}}"
    );
  }

  #[test]
  fn system_solutions_larger_root_first() {
    assert_eq!(
      interpret(
        "NSolve[y == -0.8090169943749475 && \
         (x - 0.7694208842938133)^2 + (y - (-0.25))^2 == \
         1.090330521158122^2, {x, y}]"
      )
      .unwrap(),
      "{{x -> 1.7055408794701485, y -> -0.8090169943749475}, \
       {x -> -0.166699110882522, y -> -0.8090169943749475}}"
    );
  }

  // Regression: solving a parametrized-line/plane intersection for a system
  // of coordinate equations plus a bound on the line parameter (a common
  // pattern for clipping a segment to a face) used to return unevaluated
  // rather than the numeric rules, because the multi-equation-plus-
  // inequality path only existed for a single variable.
  #[test]
  fn system_with_parameter_bound() {
    assert_eq!(
      interpret(
        "NSolve[z == -1. + 2.*t && x == -1. && y == -1. && z == 0. && \
         0. < t < 1., {t, x, y, z}]"
      )
      .unwrap(),
      "{{t -> 0.5, x -> -1., y -> -1., z -> 0.}}"
    );
    // Out of bounds for t: no solution survives the filter.
    assert_eq!(
      interpret(
        "NSolve[z == -1. + 2.*t && x == -1. && y == -1. && z == 5. && \
         0. < t < 1., {t, x, y, z}]"
      )
      .unwrap(),
      "{}"
    );
  }

  #[test]
  fn quadratic_complex_roots() {
    assert_eq!(
      interpret("NSolve[x^2 + 1 == 0, x]").unwrap(),
      "{{x -> 0. - 1.*I}, {x -> 0. + 1.*I}}"
    );
  }

  #[test]
  fn cubic_roots() {
    assert_eq!(
      interpret("NSolve[x^3 - 3*x^2 + 2*x == 0, x]").unwrap(),
      "{{x -> 0.}, {x -> 1.}, {x -> 2.}}"
    );
  }

  // The "Sliding the Roots of Cubics" Demonstration feeds slider values
  // straight into the coefficients, so the cubic usually has machine reals.
  // Regression: such a cubic used to leave NSolve unevaluated, and a
  // repeated root at the origin was reported only once.
  #[test]
  fn cubic_with_machine_real_coefficients() {
    assert_eq!(
      interpret(
        "Round[{Re[x], Im[x]} /. \
         NSolve[x^3 + 1.5 x^2 - 3.2 x + 4.7 == 0, x], 1/10^6]"
      )
      .unwrap(),
      "{{-19079/6250, 0}, {2426/3125, -120997/125000}, \
       {2426/3125, 120997/125000}}"
    );
    assert_eq!(
      interpret("NSolve[x^3 - 4. x^2 == 0, x]").unwrap(),
      "{{x -> 0.}, {x -> 0.}, {x -> 4.}}"
    );
  }

  #[test]
  fn roots_ordered_by_real_then_imaginary_part() {
    // Regression: roots must be ordered by ascending real part, then ascending
    // imaginary part (matching wolframscript) rather than inheriting symbolic
    // Solve's order. Previously the real cube root sorted first.
    assert_eq!(
      interpret("NSolve[x^3 - 2 == 0, x]").unwrap(),
      "{{x -> -0.6299605249474366 - 1.0911236359717214*I}, \
       {x -> -0.6299605249474366 + 1.0911236359717214*I}, \
       {x -> 1.2599210498948732}}"
    );
    // Real root between two complex pairs stays correctly placed.
    assert_eq!(
      interpret("NSolve[x^4 - 1 == 0, x]").unwrap(),
      "{{x -> -1.}, {x -> 0. - 1.*I}, {x -> 0. + 1.*I}, {x -> 1.}}"
    );
  }

  #[test]
  fn with_user_defined_function() {
    assert_eq!(
      interpret("f[x_] := x^2 + x + 1; NSolve[f[b] - 2 == 0, b]").unwrap(),
      "{{b -> -1.618033988749895}, {b -> 0.6180339887498948}}"
    );
  }

  // Opening a random Wolfram Demonstration ("Peregrine Soliton with
  // Controllable Center in the Causal Interpretation") in Woxi Studio, its
  // Manipulate solved for a Cardano cube-root formula's own generated
  // constant by way of `NSolve[cardanoFormula[c] == x0 + dx, c]`. The
  // formula added the cube root to its own reciprocal, `A^(1/3) + k/A^(1/3)`
  // — isolating either term and cubing (the existing radical-elimination
  // strategy) reintroduces a *different* fractional power of the same base
  // rather than clearing it, so the elimination loop gave up and NSolve came
  // back unevaluated instead of a numeric answer. Reduced here to a plain
  // cube root and its reciprocal.
  #[test]
  fn nsolve_falls_back_to_numeric_search_for_reciprocal_fractional_powers() {
    // The roots are 79 ∓ 33 Sqrt[6]. wolframscript lists them the other way
    // round and the numeric search lands a few ULPs off, so they are
    // compared sorted and rounded (see conformance_gaps.md).
    assert_eq!(
      interpret(
        "Round[Sort[y /. NSolve[(2 + y)^(1/3) + 3/(2 + y)^(1/3) == 6, y]], \
         10^-10]"
      )
      .unwrap(),
      "{-9165807559/5000000000, 799165807559/5000000000}"
    );
    // The generated constant `Solve` itself introduces for an equation it
    // cannot solve in closed form, `C[1]`, is exactly this kind of
    // non-identifier "variable" — confirm the numeric fallback solves for
    // it too, not only for a plain symbol.
    assert_eq!(
      interpret(
        "Round[Sort[C[1] /. NSolve[(2 + C[1])^(1/3) + 3/(2 + C[1])^(1/3) \
         == 6, C[1]]], 10^-10]"
      )
      .unwrap(),
      "{-9165807559/5000000000, 799165807559/5000000000}"
    );
  }

  #[test]
  fn rational_solution() {
    assert_eq!(
      interpret("NSolve[2*x - 1 == 0, x]").unwrap(),
      "{{x -> 0.5}}"
    );
  }

  #[test]
  fn cube_roots_of_unity_fully_numericized() {
    // Regression: Solve returns the complex roots of x^3 == 1 as radical
    // forms (1, -(-1)^(1/3), (-1)^(2/3)). NSolve previously left the
    // Times[-1, Power[-1, 1/3]] root symbolic; every root must numericize.
    // No symbolic Power may leak into the result.
    assert_eq!(
      interpret("FreeQ[NSolve[x^3 == 1, x], Power]").unwrap(),
      "True"
    );
    // Rounding away the last-digit float noise exposes the exact structure
    // and ordering (ascending real part, then imaginary), matching
    // wolframscript.
    assert_eq!(
      interpret("Round[x /. NSolve[x^3 == 1, x], 1/1000]").unwrap(),
      "{-1/2 - (433*I)/500, -1/2 + (433*I)/500, 1}"
    );
  }

  // NSolve accepts an optional domain as its third argument, matching Solve.
  // Reals keeps only the real roots; Complexes keeps all; Integers/Rationals
  // keep only integer/rational roots. Verified against wolframscript.
  #[test]
  fn domain_argument() {
    assert_eq!(
      interpret("NSolve[x^2 == 2, x, Reals]").unwrap(),
      "{{x -> -1.4142135623730951}, {x -> 1.4142135623730951}}"
    );
    // A purely-complex root set is empty over the reals.
    assert_eq!(interpret("NSolve[x^2 + 1 == 0, x, Reals]").unwrap(), "{}");
    // Reals drops the complex conjugate pair of a cubic, keeping the real root.
    assert_eq!(
      interpret("NSolve[x^3 - 1 == 0, x, Reals]").unwrap(),
      "{{x -> 1.}}"
    );
    // Integers/Rationals reject irrational roots.
    assert_eq!(interpret("NSolve[x^2 == 2, x, Integers]").unwrap(), "{}");
    assert_eq!(interpret("NSolve[x^2 == 2, x, Rationals]").unwrap(), "{}");
    // Rational and integer roots survive their respective domains.
    assert_eq!(
      interpret("NSolve[x^2 - 4 == 0, x, Rationals]").unwrap(),
      "{{x -> -2.}, {x -> 2.}}"
    );
    // Multi-variable linear system over the reals.
    assert_eq!(
      interpret("NSolve[{x + y == 3, x - y == 1}, {x, y}, Reals]").unwrap(),
      "{{x -> 2., y -> 1.}}"
    );
  }

  // A polynomial system whose elimination polynomial has no closed-form
  // roots is solved numerically, and `{p, q} == 0` is the system
  // `{p == 0, q == 0}`.
  #[test]
  fn polynomial_system_without_radical_roots() {
    assert_eq!(
      interpret("Length[NSolve[{x^2 + y^2 == 1, x^3 - y == 1/5}, {x, y}]]")
        .unwrap(),
      "6"
    );
    assert_eq!(
      interpret(
        "Round[Sort[Select[{x, y} /. NSolve[{x^2 + y^2 == 3, x^3 - x y == \
         1/7}, {x, y}], Element[Alternatives @@ #, Reals] &]], 0.01]"
      )
      .unwrap(),
      "{{-1.1, 1.34}, {-0.08, 1.73}, {0.08, -1.73}, {1.18, 1.27}}"
    );
    // The roots of z^3 + z + 1 split into real and imaginary parts: nine
    // complex points, three of them with real coordinates.
    assert_eq!(
      interpret(
        "Length[NSolve[{1 + x + x^3 - 3 x y^2, y + 3 x^2 y - y^3} == 0, \
         {x, y}]]"
      )
      .unwrap(),
      "9"
    );
    assert_eq!(
      interpret(
        "Length[Select[{x, y} /. NSolve[{1 + x + x^3 - 3 x y^2, \
         y + 3 x^2 y - y^3} == 0, {x, y}], Element[Alternatives @@ #, \
         Reals] &]]"
      )
      .unwrap(),
      "3"
    );
    assert_eq!(
      interpret("NSolve[{x - 1, y - 2} == 0, {x, y}]").unwrap(),
      "{{x -> 1., y -> 2.}}"
    );
  }

  // A rational equation (one side divided by an expression that contains
  // the variable) inside a multi-variable system must not be mistaken for
  // a constant. The variable-power/coefficient extractor reports a factor
  // it cannot decompose, like `(1 + z)^-1`, with a sentinel power of -1;
  // multiplying that by a genuine `z^1` factor elsewhere in the same term
  // summed the powers to 0 (1 + -1) and disguised the still-z-dependent
  // `(1 + z)^-1` as a constant coefficient. The symbolic linear solver then
  // built a bogus augmented matrix and reported the (solvable) system as
  // inconsistent instead of falling back to the general solver.
  #[test]
  fn solve_system_with_rational_equation() {
    assert_eq!(
      interpret("Solve[{z/(1 + z) == 1/2, y == 3}, {z, y}]").unwrap(),
      "{{z -> 1, y -> 3}}"
    );
    assert_eq!(
      interpret("NSolve[{z/(1 + z) == 0.5, y == 3}, {z, y}]").unwrap(),
      "{{z -> 1., y -> 3.}}"
    );
    // The same collision can chain across more than two variables.
    assert_eq!(
      interpret(
        "NSolve[{z/(1 + z) == 0.5, y == z + 1, w == y + 1}, {z, y, w}]"
      )
      .unwrap(),
      "{{z -> 1., y -> 2., w -> 3.}}"
    );
  }

  // A polynomial with no radical solution falls back to numeric roots, which
  // previously arrived unfiltered — the Reals domain must still drop the
  // complex roots. Verified against wolframscript.
  #[test]
  fn domain_reals_numeric_roots() {
    // Quintic x^5 - x - 1: one real root, four complex.
    assert_eq!(
      interpret("NSolve[x^5 - x - 1 == 0, x, Reals]").unwrap(),
      "{{x -> 1.1673039782614187}}"
    );
    // Quartic x^4 - 1: real roots +/-1, complex +/-I dropped.
    assert_eq!(
      interpret("NSolve[x^4 - 1 == 0, x, Reals]").unwrap(),
      "{{x -> -1.}, {x -> 1.}}"
    );
    // The default (Complexes) domain still returns every root.
    assert_eq!(
      interpret("Length[NSolve[x^5 - x - 1 == 0, x]]").unwrap(),
      "5"
    );
  }

  // A bare polynomial in place of an equation means `poly == 0`. Previously
  // this fell through to Solve and only produced a Solve::naqs message.
  #[test]
  fn bare_polynomial_means_equal_zero() {
    assert_eq!(
      interpret("NSolve[x^2 - 1, x]").unwrap(),
      interpret("NSolve[x^2 - 1 == 0, x]").unwrap()
    );
    assert_eq!(
      interpret("NSolve[x^3 - 2 x + 1, x]").unwrap(),
      interpret("NSolve[x^3 - 2 x + 1 == 0, x]").unwrap()
    );
    // No message is emitted for the accepted form.
    assert_eq!(interpret("NSolve[x^2 - 1, x]; $MessageList").unwrap(), "{}");
    // A list of bare polynomials is a system of equations.
    assert_eq!(
      interpret("NSolve[{x + y - 3, x - y - 1}, {x, y}]").unwrap(),
      "{{x -> 2., y -> 1.}}"
    );
    // Mixed lists keep the parts that already are equations.
    assert_eq!(
      interpret("NSolve[{x + y - 3, x - y == 1}, {x, y}]").unwrap(),
      "{{x -> 2., y -> 1.}}"
    );
  }

  // Two solutions of a multi-variable system come in the order of the
  // eigenvalues of the companion matrix of the last unknown's quadratic.
  #[test]
  fn two_point_system_order() {
    // Two circles through the origin: the other intersection comes first.
    for r in ["2.44", "1.7", "0.6"] {
      assert_eq!(
        interpret(&format!(
          "Sign[y /. NSolve[{{(x + 1)^2 + y^2 == 1, \
           x^2 + (y + {r})^2 == {r}^2}}, {{x, y}}]]"
        ))
        .unwrap(),
        "{-1, 0}",
        "{r}"
      );
    }
    assert_eq!(
      interpret(
        "Round[1000 {x, y} /. NSolve[{(x + 1)^2 + y^2 == 1, \
         x^2 + (y + 2.44)^2 == 2.44^2}, {x, y}]]"
      )
      .unwrap(),
      "{{-1712, -702}, {0, 0}}"
    );
    // wolframscript-verified: roots of the last unknown `y` summing to a
    // positive number come smaller first ...
    assert_eq!(
      interpret(
        "Round[10^4 y /. NSolve[x == 0.47 ss + 0.13 && y == 0.85 ss + 0.99 && \
         (-0.039 + x)^2 + (-1.015 + y)^2 == 0.034, {x, y, ss}]]"
      )
      .unwrap(),
      "{8306, 11106}"
    );
    // ... and summing to a negative number larger first.
    assert_eq!(
      interpret(
        "Round[10^4 y /. NSolve[x == 1 + ss && y == 2 ss && \
         x^2 + y^2 == 3., {x, y, ss}]]"
      )
      .unwrap(),
      "{9266, -17266}"
    );
  }

  // The optional third argument may be a working precision rather than a
  // domain; it must not be mistaken for one.
  #[test]
  fn precision_third_argument() {
    assert_eq!(
      interpret("NSolve[x^2 - 2 == 0, x, MachinePrecision]").unwrap(),
      interpret("NSolve[x^2 - 2 == 0, x]").unwrap()
    );
    // wolframscript-verified: a number is the working precision, also
    // without variables, after a domain, or as the option.
    for code in [
      "NSolve[x^2 == 2, x, 20]",
      "NSolve[x^2 == 2, 20]",
      "NSolve[x^2 == 2, x, WorkingPrecision -> 20]",
    ] {
      assert_eq!(
        interpret(&format!("ToString[{code}, InputForm]")).unwrap(),
        "{{x -> -1.41421356237309504880168872420969807857`20.}, \
         {x -> 1.41421356237309504880168872420969807857`20.}}",
        "{code}"
      );
    }
    assert_eq!(
      interpret("ToString[NSolve[x^2 == 2, x, 2.5], InputForm]").unwrap(),
      "{{x -> -1.4142135623730950488`2.5}, {x -> 1.4142135623730950488`2.5}}"
    );
    // The solutions keep the order of the machine-precision ones.
    assert_eq!(
      interpret("Sign[x /. NSolve[{x^2 + y^2 == 1, x == y}, {x, y}, 20]]")
        .unwrap(),
      "{1, -1}"
    );
    for spec in ["MachinePrecision", "20"] {
      // The complex roots survive — a precision is not a `Reals` domain.
      assert_eq!(
        interpret(&format!("Length[NSolve[x^2 + 1 == 0, x, {spec}]]")).unwrap(),
        "2"
      );
    }
  }

  // Every numeric root finder ends in the same polish-and-pair step, so
  // NSolve, NRoots and N[Root[…]] report identical digits and conjugate pairs
  // come out exactly mirrored.
  #[test]
  fn conjugate_pairs_are_exact_mirrors() {
    // Sum of all roots equals -a[n-1]/a[n] exactly when the pairs mirror.
    assert_eq!(
      interpret("Im[Total[x /. NSolve[x^10 - 3 x + 1 == 0, x]]]").unwrap(),
      "0."
    );
    assert_eq!(
      interpret(
        "(x /. NSolve[x^10 - 3 x + 1 == 0, x]) == \
         (x /. NSolve[x^10 - 3 x + 1, x])"
      )
      .unwrap(),
      "True"
    );
    // NRoots agrees digit for digit with NSolve.
    assert_eq!(
      interpret(
        "(x /. NSolve[x^10 - 3 x + 1 == 0, x]) == \
         (x /. {ToRules[NRoots[x^10 - 3 x + 1 == 0, x]]})"
      )
      .unwrap(),
      "True"
    );
  }
}

// NSolveValues is the numeric analog of SolveValues: it returns the variable
// values from NSolve rather than the {var -> value} rules. Verified against
// wolframscript.
mod nsolve_values {
  use super::*;

  #[test]
  fn single_variable() {
    assert_eq!(
      interpret("NSolveValues[x^2 == 2, x]").unwrap(),
      "{-1.4142135623730951, 1.414213562373095}"
    );
    assert_eq!(interpret("NSolveValues[2 x - 1 == 0, x]").unwrap(), "{0.5}");
  }

  #[test]
  fn reals_domain() {
    // Quintic: only the real root survives.
    assert_eq!(
      interpret("NSolveValues[x^5 - x - 1 == 0, x, Reals]").unwrap(),
      "{1.1673039782614187}"
    );
    assert_eq!(
      interpret("NSolveValues[x^4 - 1 == 0, x, Reals]").unwrap(),
      "{-1., 1.}"
    );
    assert_eq!(
      interpret("NSolveValues[x^2 + 1 == 0, x, Reals]").unwrap(),
      "{}"
    );
    // The default (Complexes) domain returns every root.
    assert_eq!(
      interpret("Length[NSolveValues[x^5 - x - 1 == 0, x]]").unwrap(),
      "5"
    );
  }

  // A list of variables yields a value-list per solution, in variable order.
  #[test]
  fn multiple_variables() {
    assert_eq!(
      interpret("NSolveValues[{x + y == 3, x - y == 1}, {x, y}]").unwrap(),
      "{{2., 1.}}"
    );
  }
}

// SolveValues follows the shape of its variable specification: a bare symbol
// gives a flat list of values, a list of variables gives one value-list per
// solution. All values verified against wolframscript.
mod solve_values_shape {
  use super::*;

  #[test]
  fn a_bare_symbol_gives_a_flat_list() {
    assert_eq!(interpret("SolveValues[x^2 == 1, x]").unwrap(), "{-1, 1}");
    assert_eq!(interpret("SolveValues[a x == b, x]").unwrap(), "{b/a}");
    assert_eq!(interpret("SolveValues[x^2 == -1, x]").unwrap(), "{-I, I}");
    assert_eq!(
      interpret("SolveValues[x^2 + a x + 1 == 0, x]").unwrap(),
      "{(-a - Sqrt[-4 + a^2])/2, (-a + Sqrt[-4 + a^2])/2}"
    );
  }

  // Even a one-element variable list nests the result.
  #[test]
  fn a_variable_list_gives_one_tuple_per_solution() {
    assert_eq!(
      interpret("SolveValues[x^2 == 1, {x}]").unwrap(),
      "{{-1}, {1}}"
    );
    assert_eq!(interpret("SolveValues[{x == 1}, {x}]").unwrap(), "{{1}}");
  }

  #[test]
  fn systems_of_equations() {
    assert_eq!(
      interpret("SolveValues[{x + y == 2, x - y == 0}, {x, y}]").unwrap(),
      "{{1, 1}}"
    );
    // Values come out in the order the variables are named.
    assert_eq!(
      interpret("SolveValues[{x + y == 2, x - y == 0}, {y, x}]").unwrap(),
      "{{1, 1}}"
    );
    assert_eq!(
      interpret("SolveValues[{x^2 + y^2 == 1, y == x}, {x, y}]").unwrap(),
      "{{-(1/Sqrt[2]), -(1/Sqrt[2])}, {1/Sqrt[2], 1/Sqrt[2]}}"
    );
  }

  #[test]
  fn a_domain_still_filters() {
    assert_eq!(
      interpret("SolveValues[x^2 == 1, x, Reals]").unwrap(),
      "{-1, 1}"
    );
  }
}

// Solve[eqns, vars, Rationals] keeps only rational-valued solutions; an
// irrational algebraic root such as Sqrt[2] is filtered out. Verified against
// wolframscript.
mod solve_rationals_domain {
  use super::*;

  #[test]
  fn irrational_roots_filtered() {
    assert_eq!(interpret("Solve[x^2 == 2, x, Rationals]").unwrap(), "{}");
    assert_eq!(interpret("Solve[x^2 == -1, x, Rationals]").unwrap(), "{}");
  }

  #[test]
  fn rational_roots_kept() {
    assert_eq!(
      interpret("Solve[x^2 == 4, x, Rationals]").unwrap(),
      "{{x -> -2}, {x -> 2}}"
    );
    assert_eq!(
      interpret("Solve[2 x == 3, x, Rationals]").unwrap(),
      "{{x -> 3/2}}"
    );
  }
}

// LinearProgramming[c, m, b] minimizes c.x subject to the constraints from
// m and b (bare b entries mean >=; {value, sign} pairs select >=/==/<=) and
// x >= 0. The exact two-phase simplex returns the same vertex wolframscript
// reports. All expected values verified against wolframscript.
mod linear_programming {
  use super::*;

  #[test]
  fn integer_domain() {
    // Ties between equally good integer points resolve the way Wolfram's
    // branch and bound does.
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, {{3, 2}}, {7}, 0, Integers]")
        .unwrap(),
      "{3, 0}"
    );
    assert_eq!(
      interpret("LinearProgramming[{-1, -1}, {{-3, -2}}, {-7}, 0, Integers]")
        .unwrap(),
      "{0, 3}"
    );
    assert_eq!(
      interpret("LinearProgramming[{1, 2}, {{1, 1}}, {5/2}, 0, Integers]")
        .unwrap(),
      "{3, 0}"
    );
    // A 0/1 knapsack: bounds {0, 1} on every variable.
    assert_eq!(
      interpret(
        "LinearProgramming[-{3, 4, 5}, -{{2, 3, 4}}, {-7}, \
         Table[{0, 1}, {3}], Integers]"
      )
      .unwrap(),
      "{0, 1, 1}"
    );
    // A free integer variable.
    assert_eq!(
      interpret(
        "LinearProgramming[{1, 1}, {{1, 1}}, {7}, {-Infinity, 0}, Integers]"
      )
      .unwrap(),
      "{7, 0}"
    );
  }

  #[test]
  fn integer_domain_infeasible() {
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, {{2, 2}}, {{3, 0}}, 0, Integers]")
        .unwrap(),
      "LinearProgramming[{1, 1}, {{2, 2}}, {{3, 0}}, 0, Integers]"
    );
  }

  #[test]
  fn mixed_domains() {
    // Continuous variables of a mixed problem come back as machine reals; a
    // short domain list leaves the remaining variables real.
    assert_eq!(
      interpret(
        "LinearProgramming[{1, 1}, {{3, 2}}, {7}, 0, {Integers, Reals}]"
      )
      .unwrap(),
      "{2, 0.5}"
    );
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, {{3, 2}}, {7}, 0, {Integers}]")
        .unwrap(),
      "{2, 0.5}"
    );
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, {{3, 2}}, {7}, 0, Reals]").unwrap(),
      "{7/3, 0}"
    );
  }

  #[test]
  fn integer_domain_messages() {
    let exact = interpret_with_stdout(
      "LinearProgramming[{1, 1}, {{3, 2}}, {7}, 0, Integers]",
    )
    .unwrap();
    assert!(exact.warnings.iter().any(|w| w.contains("::lpip")));
    // Inputs that are already machine numbers give no precision warning.
    let inexact = interpret_with_stdout(
      "LinearProgramming[{1., 1}, {{3, 2}}, {7}, 0, Integers]",
    )
    .unwrap();
    assert_eq!(inexact.result, "{3, 0}");
    assert!(!inexact.warnings.iter().any(|w| w.contains("::lpip")));
    // An unknown domain is reported and ignored.
    let bad = interpret_with_stdout(
      "LinearProgramming[{1, 1}, {{3, 2}}, {7}, 0, Rationals]",
    )
    .unwrap();
    assert_eq!(bad.result, "{7/3, 0}");
    assert!(bad.warnings.iter().any(|w| w.contains("::lpdom")));
  }

  #[test]
  fn default_ge_constraints() {
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 3}]").unwrap(),
      "{3/5, 6/5}"
    );
    // A bare b vector means every constraint is >=.
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, {{1, 0}, {0, 1}}, {1, 1}]").unwrap(),
      "{1, 1}"
    );
  }

  #[test]
  fn mixed_constraint_signs() {
    // {value, sign}: sign 1 => >=, 0 => ==, -1 => <=.
    assert_eq!(
      interpret(
        "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {{3, -1}, {3, 1}}]"
      )
      .unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret("LinearProgramming[{2, 3}, {{1, 1}}, {{10, 0}}]").unwrap(),
      "{10, 0}"
    );
    assert_eq!(
      interpret(
        "LinearProgramming[{-2, -3}, {{1, 1}, {2, 1}}, {{4, -1}, {6, -1}}]"
      )
      .unwrap(),
      "{0, 4}"
    );
  }

  #[test]
  fn multiple_optima_matches_wolfram_vertex() {
    // Objective 18 is attained at several vertices; Dantzig pivoting lands on
    // the same one wolframscript reports.
    assert_eq!(
      interpret(
        "LinearProgramming[{3, 2, 1}, {{1, 1, 1}, {2, 1, 0}}, {10, 8}]"
      )
      .unwrap(),
      "{4, 0, 6}"
    );
  }

  #[test]
  fn fractional_costs_and_larger_system() {
    assert_eq!(
      interpret("LinearProgramming[{1/2, 1/3}, {{1, 1}}, {{6, 1}}]").unwrap(),
      "{0, 6}"
    );
    assert_eq!(
      interpret(
        "LinearProgramming[{5, 4, 3}, {{2, 3, 1}, {4, 1, 2}, {3, 4, 2}}, \
         {{5, 1}, {11, 1}, {8, 1}}]"
      )
      .unwrap(),
      "{11/4, 0, 0}"
    );
  }

  #[test]
  fn unbounded_returns_indeterminate() {
    assert_eq!(
      interpret("LinearProgramming[{-1, 0}, {{1, -1}}, {{0, 1}}]").unwrap(),
      "{Indeterminate, Indeterminate}"
    );
  }

  #[test]
  fn infeasible_stays_unevaluated() {
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, {{1, 1}}, {{-5, -1}}]").unwrap(),
      "LinearProgramming[{1, 1}, {{1, 1}}, {{-5, -1}}]"
    );
  }

  // A fourth argument replaces the default x >= 0 bounds: a scalar lower bound
  // for every variable, or a vector of them.
  #[test]
  fn scalar_and_vector_lower_bounds() {
    // Restating the default changes nothing.
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, {0, 0}]")
        .unwrap(),
      "{1, 1}"
    );
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, 0]")
        .unwrap(),
      "{1, 1}"
    );
    // Raising the floor to 1 leaves the same optimum feasible.
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, {1, 1}]")
        .unwrap(),
      "{1, 1}"
    );
    // Lowering it does not pull the optimum below the constraints.
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, -5]")
        .unwrap(),
      "{1, 1}"
    );
    // A scalar -Infinity makes every variable free below.
    assert_eq!(
      interpret(
        "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, -Infinity]"
      )
      .unwrap(),
      "{1, 1}"
    );
    // Exact rationals survive the substitution.
    assert_eq!(
      interpret(
        "LinearProgramming[{3, 2}, {{1, 1}, {1, -1}}, {{4, 1}, {1, 1}}, \
         {{0, Infinity}, {0, Infinity}}]"
      )
      .unwrap(),
      "{5/2, 3/2}"
    );
  }

  // A matrix of {lower, upper} pairs bounds each variable on both sides, and an
  // entry may be Infinity or -Infinity.
  #[test]
  fn lower_and_upper_bound_pairs() {
    assert_eq!(
      interpret(
        "LinearProgramming[{1, -1}, {{1, 1}}, {{2, 0}}, {{-5, 5}, {-5, 5}}]"
      )
      .unwrap(),
      "{-3, 5}"
    );
    assert_eq!(
      interpret(
        "LinearProgramming[{-1, -1}, {{1, 1}}, {{2, -1}}, {{0, 1}, {0, 1}}]"
      )
      .unwrap(),
      "{1, 1}"
    );
    assert_eq!(
      interpret(
        "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, {{2, 3}, {2, 3}}]"
      )
      .unwrap(),
      "{2, 2}"
    );
    // An upper bound can bind on its own while the variable is free below.
    assert_eq!(
      interpret(
        "LinearProgramming[{-1, 0}, {{1, 0}}, {{1, -1}}, \
         {{-Infinity, Infinity}, {0, 0}}]"
      )
      .unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret(
        "LinearProgramming[{-1, -2, -3}, {{1, 1, 1}}, {{6, -1}}, \
         {{0, 2}, {0, 2}, {0, 2}}]"
      )
      .unwrap(),
      "{2, 2, 2}"
    );
  }

  // Bounds that leave nothing feasible report lpsnf like any other infeasible
  // problem.
  #[test]
  fn contradictory_bounds_are_infeasible() {
    use woxi::interpret_with_stdout;
    let r = interpret_with_stdout(
      "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, {{5, 0}, {5, 0}}]",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, {{5, 0}, {5, 0}}]"
    );
    assert!(
      r.warnings.iter().any(|w| w
        == "LinearProgramming::lpsnf: No solution can be found that satisfies \
            the constraints."),
      "expected lpsnf message, got {:?}",
      r.warnings
    );
    // Requiring x + y >= 2 with both variables at most 0 cannot be met.
    let r = interpret_with_stdout(
      "LinearProgramming[{1, 1}, {{1, 1}}, {{2, 1}}, \
       {{-Infinity, 0}, {-Infinity, 0}}]",
    )
    .unwrap();
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("LinearProgramming::lpsnf")),
      "expected lpsnf message, got {:?}",
      r.warnings
    );
  }

  // Each way of malforming the bounds has its own message.
  #[test]
  fn invalid_bounds_emit_messages() {
    use woxi::interpret_with_stdout;
    let check = |code: &str, expected: &str| {
      let r = interpret_with_stdout(code).unwrap();
      assert!(
        r.warnings.iter().any(|w| w.contains(expected)),
        "expected {:?} for {}, got {:?}",
        expected,
        code,
        r.warnings
      );
    };
    // Neither a scalar, a vector, nor a matrix with two columns.
    check(
      "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, {{0, 5}, 2}]",
      "LinearProgramming::lprank012: {{0, 5}, 2} must be a scalar, a vector \
       or a matrix with 2 columns.",
    );
    check(
      "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, \
       {{0, 5, 1}, {0, 5, 1}}]",
      "LinearProgramming::lprank012:",
    );
    // The right shape but the wrong number of variables.
    check(
      "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, {0}]",
      "LinearProgramming::lpdim: Invalid input: the dimensions of the input \
       vectors or matrices must match.",
    );
    check(
      "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, \
       {{0, 5}, {0, 5}, {0, 5}}]",
      "LinearProgramming::lpdim:",
    );
    // An entry that is not a real number or an infinity.
    check(
      "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, {x, 0}]",
      "LinearProgramming::lpbd: The input that specifies lower/upper bounds \
       contains elements that are not real numbers, Infinity or -Infinity.",
    );
    check(
      "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, {{x, 5}, {0, 5}}]",
      "LinearProgramming::lpbd:",
    );
    // A scalar Infinity sets both bounds at Infinity.
    check(
      "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, Infinity]",
      "LinearProgramming::lpsbnn: Found lower bound and upper bound both set \
       at Infinity.",
    );
  }

  // Mismatched objective, matrix and right-hand-side sizes now report lpdim
  // instead of quietly staying unevaluated.
  #[test]
  fn mismatched_dimensions_emit_lpdim() {
    use woxi::interpret_with_stdout;
    let r =
      interpret_with_stdout("LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3}]")
        .unwrap();
    assert_eq!(r.result, "LinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3}]");
    assert!(
      r.warnings.iter().any(|w| w
        == "LinearProgramming::lpdim: Invalid input: the dimensions of the \
            input vectors or matrices must match."),
      "expected lpdim message, got {:?}",
      r.warnings
    );
    let r = interpret_with_stdout(
      "LinearProgramming[{1, 1}, {{1, 2, 3}, {3, 1, 2}}, {3, 4}]",
    )
    .unwrap();
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("LinearProgramming::lpdim")),
      "expected lpdim message, got {:?}",
      r.warnings
    );
  }
}

mod find_root {
  use super::*;

  // A multivariate Newton step is first cut back to 10 times the norm of
  // the current point (`"MaxRelativeStepSize" -> 10`) and then shortened
  // by the quadratic/cubic backtracking line search; a trial whose
  // residual overflows shrinks the step by the minimum factor 1/10. An
  // uncapped first step from this poor start of a ternary NRTL
  // liquid-liquid split (water/DMSO/THF at 20 °C) jumped to mole
  // fractions of ~30 and stalled in a spurious minimum of the merit
  // function, returning the start point unchanged. wolframscript reaches
  // the split heavy {0.514, 0.063} / light {0.171, 0.009} phases.
  #[test]
  fn multivariate_line_search_caps_the_newton_step() {
    clear_state();
    assert_eq!(
      interpret(
        "tau = {{0, -173.01, 71.45}, {-1031.42, 0, 473.31}, \
         {556.49, -402.56, 0}}/293.15; g = Exp[-0.2 tau]; \
         lnGamma[x_] := Table[Sum[tau[[j, i]] g[[j, i]] x[[j]], {j, 3}]/\
         Sum[g[[k, i]] x[[k]], {k, 3}] + Sum[x[[j]] g[[i, j]]/\
         Sum[g[[k, j]] x[[k]], {k, 3}] (tau[[i, j]] - Sum[x[[m]] tau[[m, j]] \
         g[[m, j]], {m, 3}]/Sum[g[[k, j]] x[[k]], {k, 3}]), {j, 3}], {i, 3}]; \
         heavy = {a1, a2, 1 - a1 - a2}; light = {b1, b2, 1 - b1 - b2}; \
         eqs = Join[Thread[heavy Exp[lnGamma[heavy]] == \
         light Exp[lnGamma[light]]], {p + q == 1, a1 p + b1 q == 3/4, \
         a2 p + b2 q == 1/10}]; \
         sol = FindRoot[eqs, {a2, 0.1}, {a1, 0.2}, {b2, 0.8}, {b1, 0.1}, \
         {p, 0.05}, {q, 0.5}]; \
         Round[1000 {a1, a2, b1, b2, p} /. sol]"
      )
      .unwrap(),
      "{514, 63, 171, 9, 1689}"
    );
  }

  // In a search region a Newton step is cut back to the region's edge
  // and then shortened by a quadratic/cubic line search, so no point
  // outside the region is evaluated
  // (TXYAndXYDiagramsForBinaryVaporLiquidEquilibriumVLEInFlashDru).
  #[test]
  fn bounded_newton_stays_in_the_region() {
    clear_state();
    assert_eq!(
      interpret(
        "tx = Interpolation[Transpose[{{96.58, 93.66, 91., 88.56, 86.31, \
         84.22, 82.28, 80.47, 78.77, 77.17, 75.66, 74.23, 72.88, 71.6, \
         70.38, 69.21, 68.1, 67.03, 66.01, 65.03, 64.09}, Range[0, 1, 0.05]}]]; \
         ty = Interpolation[Transpose[{{96.58, 95.57, 94.52, 93.45, 92.33, \
         91.17, 89.97, 88.72, 87.42, 86.06, 84.64, 83.14, 81.56, 79.89, \
         78.12, 76.23, 74.21, 72.02, 69.63, 67.01, 64.09}, Range[0, 1, 0.05]}]]; \
         Reap[FindRoot[2. == (ty[t] - 0.5)/(0.5 - tx[t]), {t, 95, 65, 96}, \
         StepMonitor :> Sow[t]]] /. {r_, {s_}} :> {r, Take[s, 2]}"
      )
      .unwrap(),
      "{{t -> 78.56728425768658}, {81.26210104102717, 80.77216360676098}}"
    );
    assert!(
      !woxi::get_captured_messages_raw()
        .iter()
        .any(|m| m.contains("dmval"))
    );
    clear_state();
    assert_eq!(
      interpret(
        "Reap[FindRoot[Sin[x] - 0.5, {x, 1, 0, 1.2}, StepMonitor :> Sow[x]]]"
      )
      .unwrap(),
      "{{x -> 0.5235987755982989}, {{0.36800013418556066, \
       0.5183136441498523, 0.5235907856809277, 0.5235987755798704, \
       0.5235987755982989}}}"
    );
    clear_state();
    assert_eq!(
      interpret("FindRoot[x^2 - 2, {x, 3, 2.5, 4}]").unwrap(),
      "{x -> 2.5}"
    );
    assert!(woxi::get_captured_messages_raw().iter().any(|m| m.contains(
      "FindRoot::reged: The point {2.5} is at the edge of the search region \
       {2.5, 4.} in coordinate 1 and the computed search direction points \
       outside the region."
    )));
  }

  // An entry of the held equation list may splice in several equations
  // (ShearAngleModelsForObliqueMetalCutting).
  #[test]
  fn spliced_equations_in_the_held_list() {
    assert_eq!(
      interpret(
        "g[a_, b_] := {a + b == 3, a - b == 1}; \
         {FindRoot[{Evaluate @@ g[x, y]}, {{x, 1}, {y, 1}}], \
          FindRoot[{Evaluate @@ g[x, y], z == 2}, {{x, 1}, {y, 1}, {z, 0}}], \
          FindRoot[{Sequence @@ g[x, y]}, {{x, 1}, {y, 1}}]}"
      )
      .unwrap(),
      "{{x -> 2., y -> 1.}, {x -> 2., y -> 1., z -> 2.}, {x -> 2., y -> 1.}}"
    );
  }

  // `FindRoot[f, {x0}]` finds a root of the function itself and reports
  // it as `{x}` (Demonstration TheRefinanceDecision, with an
  // InterpolatingFunction); it used to stop the evaluation.
  #[test]
  fn function_with_bare_start_value() {
    assert_eq!(
      interpret("FindRoot[Sin, {3}]").unwrap(),
      "{3.141592653589793}"
    );
    assert_eq!(
      interpret("FindRoot[Cos[#] - # &, {1}]").unwrap(),
      "{0.7390851332151607}"
    );
  }

  // With two starting values, a residual that is complex at one of them (a
  // logarithm of a negative number) moves the secant iteration into the
  // complex plane; it still finds the real root, keeping a vanishing
  // imaginary part as wolframscript does.
  #[test]
  fn secant_through_complex_residuals() {
    assert_eq!(
      interpret(
        "r = x /. FindRoot[Log[x] == -1, {x, 0.2, -0.5}]; \
         {Round[Re[r], 10.^-12], Abs[Im[r]] < 10^-15}"
      )
      .unwrap(),
      "{0.36787944117099997, True}"
    );
  }

  // A large linear system mixing exact rationals with machine numbers goes
  // through the machine elimination with pivoting (CliffWalkingProblem lost
  // two unknowns to the fraction-free route).
  #[test]
  fn large_mixed_exact_inexact_linear_system() {
    assert_eq!(
      interpret(
        "n = 38; eqs = Table[v[i] == 1/4 (-2 + 0.99 v[Max[i - 1, 1]] + 0.99 v[i] + \
         0.99 v[Min[i + 1, n]] + If[i == 5, -98, 0]), {i, n}]; \
         sol = Solve[eqs, Array[v, n]]; {Length[sol[[1]]], Round[10^6 v[5] /. sol[[1]]]}"
      )
      .unwrap(),
      "{38, -45175327}"
    );
  }

  // A single indexed variable is solved for like a plain one
  // (DistillationColumnCalculationIncorporatingPressureDropEffect).
  #[test]
  fn single_indexed_variable() {
    assert_eq!(
      interpret("FindRoot[T[1]^2 == 2, {T[1], 1}]").unwrap(),
      "{T[1] -> 1.4142135623730951}"
    );
    assert_eq!(
      interpret("FindRoot[x[1][0]^2 == 2, {x[1][0], 1}]").unwrap(),
      "{x[1][0] -> 1.4142135623730951}"
    );
  }

  // A vector function that only evaluates at numbers stands for as many
  // equations as its value at the starting point has components.
  #[test]
  fn numeric_black_box_vector_function() {
    assert_eq!(
      interpret(
        "g[a_?NumericQ, b_?NumericQ] := {a^2 + b - 3, a - b + 1}; \
         Round[10^8 ({a, b} /. FindRoot[g[a, b], {{a, 1}, {b, 1}}])]"
      )
      .unwrap(),
      "{100000000, 200000000}"
    );
  }

  // Newton uses the derivative of an interpolating function instead of
  // differencing past the end of its domain.
  #[test]
  fn interpolating_function_root_at_domain_end() {
    clear_state();
    let r = interpret_with_stdout(
      "f = Interpolation[{{0, 0}, {1, 1}, {2, 4}, {3, 9}}]; FindRoot[f[a] == 4, {a, 3}]",
    )
    .unwrap();
    assert_eq!(r.result, "{a -> 1.9999999999999998}");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }

  // A starting value that is no number leaves the call unevaluated with
  // FindRoot::srect instead of aborting the evaluation.
  #[test]
  fn non_numeric_start_is_srect() {
    clear_state();
    let r = interpret_with_stdout("FindRoot[x^2 == 2, {x, a}]").unwrap();
    assert_eq!(r.result, "FindRoot[x^2 == 2, {x, a}]");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "FindRoot::srect: Value a in search specification {x, a} is not a number or array of numbers."
      )),
      "{:?}",
      r.warnings
    );
    assert_eq!(
      interpret("Quiet[FindRoot[{x^2 == 2, y == 1}, {{x, a}, {y, 1}}]]")
        .unwrap(),
      "FindRoot[{x^2 == 2, y == 1}, {{x, a}, {y, 1}}]"
    );
  }

  // More variables than equations is FindRoot::nveq, not an abort.
  #[test]
  fn equation_count_mismatch_is_nveq() {
    clear_state();
    let r = interpret_with_stdout("FindRoot[{x + y == 1}, {{x, 0}, {y, 0}}]")
      .unwrap();
    assert_eq!(r.result, "FindRoot[{x + y == 1}, {{x, 0}, {y, 0}}]");
    assert!(
      r.warnings.iter().any(|w| w.starts_with("FindRoot::nveq")),
      "{:?}",
      r.warnings
    );
  }

  // The held equations are evaluated before the search point is put in, so
  // a rule that strips the argument of `x[s]` sees `x[s]`, not a number.
  #[test]
  fn held_equations_evaluate_symbolically_first() {
    assert_eq!(
      interpret(
        "FindRoot[{x[s]^2 == 2, y[s] == 1} /. f_Symbol[s] :> f, {{x, 1}, {y, 0}}]"
      )
      .unwrap(),
      "{x -> 1.4142135623730951, y -> 1.}"
    );
  }

  // An equation between lists is one equation per component.
  #[test]
  fn vector_equations_thread() {
    assert_eq!(
      interpret("FindRoot[{x, y} - {1, 1} == {1, 2}, {{x, 0}, {y, 0}}]")
        .unwrap(),
      "{x -> 2., y -> 3.}"
    );
  }

  // `{var, x0, xmin, xmax}` specs in the multivariate form keep the search
  // within the bounds; they used to be rejected as "variable must be a
  // symbol".
  #[test]
  fn bounded_multivariate_specs() {
    assert_eq!(
      interpret(
        "FindRoot[{x + y == 3, x - y == 1}, {{x, 1, 0, 5}, {y, 1, 0, 5}}]"
      )
      .unwrap(),
      "{x -> 2., y -> 1.}"
    );
    assert_eq!(
      interpret("Round[{x, y} /. FindRoot[{x^2 == 4, y == x}, {{x, 1, 0, 5}, {y, 1, 0, 5}}], 10^-9]")
        .unwrap(),
      "{2, 2}"
    );
  }

  fn root_value(code: &str) -> (f64, f64) {
    let re: f64 = interpret(&format!("Re[x /. {code}]"))
      .unwrap()
      .parse()
      .unwrap();
    let im: f64 = interpret(&format!("Im[x /. {code}]"))
      .unwrap()
      .parse()
      .unwrap();
    (re, im)
  }

  // An iterate that leaves the function's real domain used to abort the
  // search with a spurious FindRoot::nlnum. Wolfram continues the damped
  // Newton iteration in the complex plane.
  #[test]
  fn iterate_leaving_the_real_domain() {
    let (re, im) = root_value(
      "FindRoot[x Hypergeometric2F1[1/2, 1/2, 2, x] - 7/2/Pi, {x, 0}]",
    );
    assert!(
      (re - 0.9212998367788913).abs() < 1e-12 && im.abs() < 1e-12,
      "{re} {im}"
    );
    // The damping keeps this one real: the full step to -0.65 makes |f| worse.
    let (re, im) = root_value("FindRoot[Log[x] + 3, {x, 0.5}]");
    assert!(
      (re - 0.04978706836786395).abs() < 1e-15 && im == 0.0,
      "{re} {im}"
    );
  }

  // A one-equation system in a list is that equation.
  #[test]
  fn single_equation_in_a_list() {
    assert_eq!(
      interpret(
        "f1[x_] := Sin[x] - x/10; FindRoot[{f1[x] == 0}, {x, 8.4}, AccuracyGoal -> 30]"
      )
      .unwrap(),
      "{x -> 8.423203932360492}"
    );
    assert_eq!(
      interpret("FindRoot[{x^2 - 2}, {x, 1}]").unwrap(),
      "{x -> 1.4142135623730951}"
    );
  }

  /// Regression: an equation wrapped in `/.` (`eq /. z -> c[i]`) was not
  /// evaluated before FindRoot rewrote it, so the residual never became a
  /// number and FindRoot failed with `FindRoot::nlnum`.
  #[test]
  fn equation_with_replace_all() {
    assert_eq!(
      interpret(
        "c[1] = 3; i = 1; FindRoot[(x - z) == 0 /. z -> c[i], {x, 0.}]"
      )
      .unwrap(),
      "{x -> 3.}"
    );
    assert_eq!(
      interpret("y = x^2/z; x /. FindRoot[(y - z) == 0 /. z -> 4, {x, 1.}]")
        .unwrap(),
      "4."
    );
  }

  #[test]
  fn equations_held_in_variables() {
    assert_eq!(
      interpret(
        "e1 = a + b == 5; e2 = a - b == 1; FindRoot[{e1, e2}, {a, 1}, {b, 1}]"
      )
      .unwrap(),
      "{a -> 3., b -> 2.}"
    );
  }

  #[test]
  fn equations_held_in_module_variables() {
    assert_eq!(
      interpret(
        "Module[{a, b, e1, e2}, e1 = a + b == 5; e2 = a - b == 1; FindRoot[{e1, e2}, {a, 1}, {b, 1}][[1, 2]]]"
      )
      .unwrap(),
      "3."
    );
  }

  /// Regression: an equation produced by a call to a user-defined function
  /// (`eq[i_] := y[i] == 2 x[i]`) was never rewritten to `lhs - rhs`, so
  /// every residual evaluated to `False` and FindRoot failed with
  /// `FindRoot::nlnum`.
  #[test]
  fn equations_from_function_calls() {
    assert_eq!(
      interpret(
        "eq[i_] := y[i] == 2 x[i]; FindRoot[{eq[1], eq[2], x[1] + y[1] + x[2] == 7, x[2] - y[2] == -1}, {x[1], 1}, {y[1], 1}, {x[2], 1}, {y[2], 1}]"
      )
      .unwrap(),
      "{x[1] -> 2., y[1] -> 4., x[2] -> 1., y[2] -> 2.}"
    );
  }

  /// Regression: equations with thousands of nodes made the symbolic
  /// Jacobian (differentiate + simplify per entry) effectively never
  /// finish; oversized rows now use the finite-difference path.
  #[test]
  fn very_large_equation_still_solves() {
    assert_eq!(
      interpret(
        "big = Total[Table[Sin[i x + y]/10^30, {i, 1, 700}]]; r = FindRoot[{x + y + big == 3, x - y == 1}, {x, 1}, {y, 1}]; Round[{x, y} /. r, 0.001]"
      )
      .unwrap(),
      "{2., 1.}"
    );
  }

  #[test]
  fn find_root_with_search_bounds() {
    // {var, x0, xmin, xmax} confines the search to [xmin, xmax].
    assert_eq!(
      interpret(
        "Abs[(t /. FindRoot[Cos[t] - 1/2, {t, 1.2, 0.95, 2.2}]) - Pi/3] < 10^-10"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Abs[(t /. FindRoot[Cos[t] - 1/2, {t, 4.9, 4., 5.35}]) - 5*Pi/3] < 10^-10"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn nonlinear_system_not_monotone_in_max_norm() {
    // The first full Newton step trades one component's residual for the
    // other's; it must still be taken instead of stalling at the start.
    assert_eq!(
      interpret("FindRoot[{x*z == 2, z == 3}, {x, 1}, {z, 1}]").unwrap(),
      "{x -> 0.6666666666666666, z -> 3.}"
    );
  }

  /// Regression: an equation whose closed form is huge used to be
  /// differentiated and simplified symbolically for the Jacobian, which ran
  /// for minutes (a Demonstration's equation-of-state model never finished).
  /// It now falls back to a finite-difference Jacobian and still converges.
  #[test]
  fn huge_equation_converges() {
    assert_eq!(
      interpret(
        "sol = FindRoot[{Sum[Sin[k x]/k^2, {k, 1, 400}] + y == 1, x - y == 0.5}, {x, 1}, {y, 0.5}]; {Abs[Sum[Sin[k x]/k^2, {k, 1, 400}] + y - 1 /. sol] < 10^-6, Abs[x - y - 0.5 /. sol] < 10^-6}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  /// Regression: FindRoot holds its arguments, so an equation stored in a
  /// variable (a Module local in a Demonstration's Manipulate body) reached
  /// it as a bare symbol and failed with `FindRoot::nlnum`.
  #[test]
  fn equation_stored_in_module_local() {
    assert_eq!(
      interpret(
        "Module[{t, eq}, eq = t == 1 + 1/(4 t); t /. FindRoot[eq, {t, 0.5, 2}]]"
      )
      .unwrap()
      .parse::<f64>()
      .map(|v| (v * 1e9).round() / 1e9)
      .unwrap(),
      1.207106781
    );
  }

  #[test]
  fn equation_stored_in_global_variable() {
    assert_eq!(
      interpret("eqn = x^2 == 2; FindRoot[eqn, {x, 1}]").unwrap(),
      "{x -> 1.4142135623730951}"
    );
  }

  #[test]
  fn polynomial_root() {
    assert_eq!(
      interpret("FindRoot[x^2 - 2, {x, 1}]").unwrap(),
      "{x -> 1.4142135623730951}"
    );
  }

  #[test]
  fn polynomial_root_negative_start() {
    assert_eq!(
      interpret("FindRoot[x^2 - 2, {x, -1}]").unwrap(),
      "{x -> -1.4142135623730951}"
    );
  }

  #[test]
  fn equation_form() {
    assert_eq!(
      interpret("FindRoot[Cos[x] == x, {x, 0}]").unwrap(),
      "{x -> 0.7390851332151607}"
    );
  }

  #[test]
  fn transcendental() {
    assert_eq!(
      interpret("FindRoot[Sin[x] + Exp[x], {x, 0}]").unwrap(),
      "{x -> -0.5885327439818611}"
    );
  }

  #[test]
  fn cubic() {
    assert_eq!(
      interpret("FindRoot[x^3 - x - 1, {x, 1}]").unwrap(),
      "{x -> 1.324717957244746}"
    );
  }

  #[test]
  fn exponential() {
    assert_eq!(
      interpret("FindRoot[Exp[x] - 2, {x, 0}]").unwrap(),
      "{x -> 0.6931471805599453}"
    );
  }

  #[test]
  fn multivariate_through_downvalues() {
    // Regression: the equations of a multivariate FindRoot expand through
    // user-defined downvalues before the Jacobian is built. Previously
    // `r[s, t]` stayed opaque, the symbolic derivative could not be
    // evaluated numerically, and the call emitted FindRoot::nlnum and
    // returned unevaluated (the Doyle-spirals Demonstration hit this).
    assert_eq!(
      interpret(
        "r[s_, t_] := s^2 - t - 2; \
         FindRoot[{r[s, t] == 0, s - t == 1}, {{s, 1.5}, {t, 0}}]"
      )
      .unwrap(),
      "{s -> 1.618033988749895, t -> 0.6180339887498949}"
    );
  }

  // Regression: the documented multivariate calling convention —
  // `FindRoot[{eqns}, {x, x0}, {y, y0}, ...]`, each variable spec its own
  // trailing argument — was not recognized as multivariate at all. Only the
  // single-list form `{{x, x0}, {y, y0}}` was detected, so this call fell
  // through to the single-variable path, which built a "function" out of
  // the whole two-equation list and failed with FindRoot::nlnum ("not a
  // number") on evaluating it.
  #[test]
  fn multivariate_separate_trailing_specs() {
    assert_eq!(
      interpret("FindRoot[{x + y == 3, x - y == 1}, {x, 0}, {y, 0}]").unwrap(),
      "{x -> 2., y -> 1.}"
    );
    // Must agree with the equivalent single-list form.
    assert_eq!(
      interpret("FindRoot[{x + y == 3, x - y == 1}, {x, 0}, {y, 0}]").unwrap(),
      interpret("FindRoot[{x + y == 3, x - y == 1}, {{x, 0}, {y, 0}}]")
        .unwrap()
    );
  }

  // Regression: collocation methods for boundary-value problems name one
  // unknown per grid point as an indexed variable (`u[1]`, `u[2]`, ...)
  // rather than a plain symbol — real Wolfram accepts any FindRoot variable
  // that isn't a bare symbol, not just plain identifiers. The multivariate
  // spec detection previously required every variable to be
  // `Expr::Identifier`, so this form errored with "second argument must be
  // {var, x0} or {var, x0, x1}" (the Laplace-equation-on-a-square
  // Demonstration hits this).
  #[test]
  fn multivariate_indexed_variables() {
    assert_eq!(
      interpret(
        "FindRoot[{u[1] + u[2] == 3, u[1] - u[2] == 1}, \
         {{u[1], 0}, {u[2], 0}}]"
      )
      .unwrap(),
      "{u[1] -> 2., u[2] -> 1.}"
    );
  }

  // Regression: time-dependent families in Demonstrations name one unknown
  // per grid point *and* time as a curried indexed variable (`T[0][t]`,
  // `T[1][t]`, ...) rather than a single-level `u[1]`. `is_findroot_var_expr`
  // only recognized a symbol applied once to literal indices, so a curried
  // chain like `T[0][t]` (`Expr::CurriedCall`) fell through to "variable
  // must be a symbol" (the Multicomponent Distillation Column Demonstration
  // hits this).
  #[test]
  fn multivariate_curried_indexed_variables() {
    assert_eq!(
      interpret(
        "FindRoot[{T[0][t] + T[1][t] == 3, T[0][t] - T[1][t] == 1}, \
         {T[0][t], 0}, {T[1][t], 0}]"
      )
      .unwrap(),
      "{T[0][t] -> 2., T[1][t] -> 1.}"
    );
  }

  // Regression: `T[0, 1]` (one call, two arguments) and `T[0][1]` (a curried
  // chain of single-argument calls) are structurally distinct expressions in
  // Wolfram, so a search variable written in one notation must not rename
  // occurrences of the other. Flattening a curried chain into one index
  // sequence made both key as `("T", [0, 1])`, and this call silently solved
  // for variables that never appear in the equations. The index key is
  // level-aware, so the mismatch is now what it should be: the residual never
  // reduces to a number, and FindRoot reports `nlnum` and stays unevaluated.
  #[test]
  fn curried_and_multiarg_variables_do_not_collide() {
    assert_eq!(
      interpret(
        "FindRoot[{T[0][1] + T[1][1] == 3, T[0][1] - T[1][1] == 1}, \
         {T[0, 1], 0}, {T[1, 1], 0}]"
      )
      .unwrap(),
      "FindRoot[{T[0][1] + T[1][1] == 3, T[0][1] - T[1][1] == 1}, \
       {T[0, 1], 0}, {T[1, 1], 0}]"
    );
  }

  // Regression: FindRoot is HoldAll, so equations and a spec list built
  // separately and passed by name (`sys = {...}; initguess = {{x, x0},
  // ...}; FindRoot[sys, initguess]` — the idiom collocation methods use to
  // build a long spec list programmatically) reached find_root_ast as bare
  // unevaluated identifiers rather than literal lists, so neither the
  // equations nor the variable specs were ever recognized.
  #[test]
  fn equations_and_spec_passed_by_name() {
    assert_eq!(
      interpret(
        "eqns = {x^2 - 2 == 0}; spec = {{x, 1}}; \
         FindRoot[eqns, spec]"
      )
      .unwrap(),
      "{x -> 1.4142135623730951}"
    );
    // A literal spec written directly at the call site must still work
    // (and must not have its variable name resolved against some unrelated
    // stray global value).
    assert_eq!(
      interpret("FindRoot[x^2 - 2 == 0, {x, 1}]").unwrap(),
      "{x -> 1.4142135623730951}"
    );
  }

  #[test]
  fn trivial() {
    assert_eq!(interpret("FindRoot[x, {x, 5}]").unwrap(), "{x -> 0.}");
  }

  #[test]
  fn non_smooth_function_falls_back_to_numeric_derivative() {
    // Differentiating a non-smooth function leaves `Derivative[1, 0][Max][…]`
    // standing, so the symbolic derivative never reduces to a number. That is
    // no worse than having no symbolic derivative at all: the iteration falls
    // back to a difference quotient and still converges. Regression: the
    // unusable derivative propagated its error out of the Newton loop, so the
    // call emitted FindRoot::nlnum and returned unevaluated.
    assert_eq!(
      interpret("FindRoot[Max[x, 2 x] - 6, {x, 1}]").unwrap(),
      "{x -> 3.}"
    );
  }

  #[test]
  fn non_smooth_function_reports_no_internal_messages() {
    use woxi::interpret_with_stdout;
    // The failed symbolic-derivative attempt is internal bookkeeping —
    // differentiating a user function at an already-substituted point makes
    // `D` complain about a numeric "variable". None of that reaches the user
    // (wolframscript reports nothing either).
    let result = interpret_with_stdout(
      "netthrust[v_] := Max[Map[# v &, {1, 2}]] - 6; \
       FindRoot[netthrust[u], {u, 1}]",
    )
    .unwrap();
    assert_eq!(result.result, "{u -> 3.}");
    assert!(
      result.warnings.is_empty(),
      "unexpected messages: {:?}",
      result.warnings
    );
  }

  #[test]
  fn piecewise_guarded_interpolation() {
    use woxi::interpret_with_stdout;
    // The shape a Demonstration uses to solve for a vehicle's top speed: a
    // tabulated curve wrapped in a `Piecewise` range guard, maximized over a
    // set of gear ratios, minus a drag term. Neither the `Piecewise` nor the
    // `Max` survives symbolic differentiation, so the whole solve rides on the
    // numeric-derivative fallback.
    let result = interpret_with_stdout(
      "torque = Interpolation[{{0, 0}, {50, 100}, {100, 60}, {150, 0}}, \
                              InterpolationOrder -> 1]; \
       gear[w_] := Piecewise[{{torque[w], 0 <= w <= 150}}, 0]; \
       thrust[v_] := Max[Map[gear[# v] &, {1, 2}]] - v^2/40; \
       FindRoot[thrust[v], {v, 60}]",
    )
    .unwrap();
    assert_eq!(result.result, "{v -> 60.52450587883596}");
    assert!(
      result.warnings.is_empty(),
      "unexpected messages: {:?}",
      result.warnings
    );
  }

  /// The iteration stops once the step just taken is within
  /// `max(10^-AccuracyGoal, |x| 10^-PrecisionGoal)` and the residual within
  /// `10^-AccuracyGoal` (both goals 8 by default). A badly scaled residual
  /// whose rounding noise never fell below a fixed 1e-15 used to run the
  /// whole budget and report FindRoot::cvmit; the goals were ignored.
  #[test]
  fn stops_at_the_accuracy_and_precision_goals() {
    use woxi::interpret_with_stdout;
    let f = "200. - 10^(8.07131 - 1730.63/(T + 233.426))*Exp[0.135]*0.4 - \
             10^(8.08097 - 1582.271/(T + 239.726))*Exp[0.1404]*0.6";
    let run = |opts: &str| {
      interpret_with_stdout(&format!(
        "s = {{}}; r = FindRoot[{f}, {{T, 60}}{opts}, \
         StepMonitor :> AppendTo[s, T]]; {{r, Length[s]}}"
      ))
      .unwrap()
    };
    let default = run("");
    assert_eq!(default.result, "{{T -> 39.09908711789684}, 6}");
    assert!(default.warnings.is_empty(), "{:?}", default.warnings);
    assert_eq!(
      run(", AccuracyGoal -> 3, PrecisionGoal -> 3").result,
      "{{T -> 39.099089223489365}, 4}"
    );
    let x2 = |opts: &str| {
      interpret(&format!(
        "s = {{}}; FindRoot[x^2 - 2, {{x, 1}}{opts}, \
         StepMonitor :> AppendTo[s, x]]; Length[s]"
      ))
      .unwrap()
    };
    assert_eq!(x2(""), "5");
    assert_eq!(x2(", PrecisionGoal -> 3"), "4");
  }

  /// A Newton step out of the function's real domain (`Log[T]` at a
  /// negative `T`) is shortened like one that makes the residual worse; it
  /// used to abandon the real iteration for the complex one, which ran out
  /// of iterations.
  #[test]
  fn backtracks_into_the_real_domain() {
    use woxi::interpret_with_stdout;
    let result = interpret_with_stdout(
      "ps = Exp[31.233 - 1090.44/T - 3.30115 Log[T] + 4.05692*^-5 T^2]; \
       FindRoot[101.325/ps == 1, {T, 250}]",
    )
    .unwrap();
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
    assert!(result.result.starts_with("{T -> 9"), "{}", result.result);
  }

  /// `a == h /. sol` is `(a == h) /. sol`: the equation is still a
  /// computation, which with a nested rule list gives a nested equation
  /// list. Both are evaluated with the unknowns symbolic and flattened; they
  /// used to report FindRoot::nlnum.
  #[test]
  fn equations_given_as_computations() {
    assert_eq!(
      interpret(
        "FindRoot[{x + y == h /. {{h -> 50.}}, x - y == 0}, {x, 1}, {y, 1}]"
      )
      .unwrap(),
      "{x -> 25., y -> 25.}"
    );
    assert_eq!(
      interpret("FindRoot[{{x + y == 50.}, x - y == 0}, {{x, 1}, {y, 1}}]")
        .unwrap(),
      "{x -> 25., y -> 25.}"
    );
  }

  #[test]
  fn quadratic_larger_start() {
    assert_eq!(
      interpret("FindRoot[x^2 - 10^5 x + 1 == 0, {x, 10^6}]").unwrap(),
      "{x -> 99999.99999000001}"
    );
  }

  #[test]
  fn bessel_j_root() {
    // FindRoot should work with BesselJ using numerical derivatives
    let result = interpret("FindRoot[BesselJ[0,x], {x,10.5}]").unwrap();
    assert!(
      result.starts_with("{x -> 18.07106396"),
      "Expected root near 18.071..., got: {result}"
    );
  }

  #[test]
  fn undefined_function_returns_unevaluated() {
    // Matches wolframscript: if the function can't be evaluated numerically
    // (e.g. f[x] undefined), FindRoot emits FindRoot::nlnum and returns
    // the expression unevaluated rather than erroring out.
    assert_eq!(
      interpret("FindRoot[f[x] == 0, {x, 0}]").unwrap(),
      "FindRoot[f[x] == 0, {x, 0}]"
    );
  }
  #[test]
  fn find_root_complex_starting_point() {
    // Complex starting points must drive Newton iteration in C, not abort
    // with "starting point must be numeric". For x^2+x+1 starting at -I
    // the iteration converges to the lower root -1/2 - sqrt(3)/2 i.
    let result = interpret("FindRoot[x^2 + x + 1, {x, -I}]").unwrap();
    // wolframscript yields {x -> -0.5 - 0.8660254037844386*I};
    // accept any complex value within a small tolerance of that root.
    assert!(
      result.contains("-0.5") && result.contains("0.866"),
      "Expected complex root near -0.5 - 0.866*I, got: {result}"
    );
  }

  // A badly scaled function sends the first plain Newton step far past the
  // root; damping walks it back instead of running out of iterations somewhere
  // meaningless. Before this, FindRoot returned 268.87944117144235 for the
  // first of these — not a root at all — with no warning.
  #[test]
  fn badly_scaled_exponential_converges() {
    assert_eq!(
      interpret("FindRoot[Exp[x] - 1000, {x, 1}]").unwrap(),
      "{x -> 6.907755278982137}"
    );
    assert_eq!(
      interpret("FindRoot[Exp[x] - 10^6, {x, 1}]").unwrap(),
      "{x -> 13.815510557964274}"
    );
    assert_eq!(
      interpret("FindRoot[Sinh[x] - 100, {x, 0}]").unwrap(),
      "{x -> 5.298342365610589}"
    );
  }

  // MaxIterations caps the Newton steps, reports FindRoot::cvmit and hands back
  // the point reached. The values are the plain Newton iterates from x0 = 1.
  #[test]
  fn max_iterations_caps_the_iteration() {
    use woxi::interpret_with_stdout;
    assert_eq!(
      interpret("FindRoot[x^2 - 2, {x, 1}, MaxIterations -> 1]").unwrap(),
      "{x -> 1.5}"
    );
    assert_eq!(
      interpret("FindRoot[x^2 - 2, {x, 1}, MaxIterations -> 2]").unwrap(),
      "{x -> 1.4166666666666667}"
    );
    assert_eq!(
      interpret("FindRoot[x^2 - 2, {x, 1}, MaxIterations -> 3]").unwrap(),
      "{x -> 1.4142156862745099}"
    );
    assert_eq!(
      interpret("FindRoot[Cos[x] == x, {x, 1}, MaxIterations -> 2]").unwrap(),
      "{x -> 0.7391128909113617}"
    );
    let r =
      interpret_with_stdout("FindRoot[x^2 - 2, {x, 1}, MaxIterations -> 2]")
        .unwrap();
    assert!(
      r.warnings.iter().any(|w| w
        == "FindRoot::cvmit: Failed to converge to the requested accuracy or \
            precision within 2 iterations."),
      "expected cvmit message, got {:?}",
      r.warnings
    );
    // A budget large enough to converge says nothing.
    let r =
      interpret_with_stdout("FindRoot[x^2 - 2, {x, 1}, MaxIterations -> 50]")
        .unwrap();
    assert_eq!(r.result, "{x -> 1.4142135623730951}");
    assert!(
      r.warnings.is_empty(),
      "expected no messages, got {:?}",
      r.warnings
    );
    // Infinity and Automatic are both accepted.
    assert_eq!(
      interpret("FindRoot[x^2 - 2, {x, 1}, MaxIterations -> Infinity]")
        .unwrap(),
      "{x -> 1.4142135623730951}"
    );
    assert_eq!(
      interpret("FindRoot[x^2 - 2, {x, 1}, MaxIterations -> Automatic]")
        .unwrap(),
      "{x -> 1.4142135623730951}"
    );
  }

  #[test]
  fn max_iterations_rejects_non_positive() {
    use woxi::interpret_with_stdout;
    let r =
      interpret_with_stdout("FindRoot[x^2 - 2, {x, 1}, MaxIterations -> 0]")
        .unwrap();
    assert_eq!(r.result, "FindRoot[x^2 - 2, {x, 1}, MaxIterations -> 0]");
    assert!(
      r.warnings.iter().any(|w| w
        == "FindRoot::ioppfa: The value of the option MaxIterations -> 0 \
            should be a positive integer, Infinity or Automatic."),
      "expected ioppfa message, got {:?}",
      r.warnings
    );
  }

  // A vanishing derivative reports the singular Jacobian and hands back the
  // point it stalled at, rather than aborting the whole evaluation as it used
  // to ("FindRoot: derivative is zero, cannot converge").
  #[test]
  fn singular_derivative_reports_jsing() {
    use woxi::interpret_with_stdout;
    let r = interpret_with_stdout("FindRoot[x^2 + 1, {x, 1}]").unwrap();
    assert_eq!(r.result, "{x -> 0.}");
    assert!(
      r.warnings.iter().any(|w| w
        == "FindRoot::jsing: Encountered a singular Jacobian at the point \
            {x} = {0.}. Try perturbing the initial point(s)."),
      "expected jsing message, got {:?}",
      r.warnings
    );
  }

  // Regression: FindRoot is HoldAll (so the search variable isn't looked up
  // as an OwnValue before the iteration starts), so its equation argument
  // arrives unevaluated — still containing a raw `D[f[x], x]`. Substituting
  // a numeric trial value straight into that raw form used to land the
  // number inside D's variable slot (`D[f[3.], 3.]`) and fail with
  // `D::ivar`, so every derivative-based FindRoot (the standard
  // "extremum of f" idiom, `FindRoot[D[f[x], x] == 0, {x, x0}]`) errored
  // out. The objective is now evaluated once — with the variable still
  // free — before any substitution, exactly like the already-correct
  // multivariate path.
  #[test]
  fn derivative_equation_evaluates_before_substitution() {
    assert_eq!(
      interpret("FindRoot[D[Sin[x], x] == 0, {x, 1}]").unwrap(),
      "{x -> 1.5707963267948966}"
    );
  }

  #[test]
  fn derivative_equation_no_ivar_message() {
    use woxi::interpret_with_stdout;
    let r =
      interpret_with_stdout("FindRoot[D[Sin[x], x] == 0, {x, 1}]").unwrap();
    assert!(
      r.warnings.iter().all(|w| !w.contains("D::ivar")),
      "the derivative must resolve before substitution, not after: {:?}",
      r.warnings
    );
  }

  // The same pattern with a special function (the Demonstrations idiom this
  // was found from: locating a Bessel function's stationary points via
  // `FindRoot[D[BesselJ[m, r], r] == 0, {r, BesselJZero[n, k]}]`). The
  // result is a genuine root of `BesselJ`'s derivative — cross-checked here
  // via `D[BesselJ[0, r], r] == -BesselJ[1, r]`, so its root is exactly
  // `BesselJZero[1, 1]`. The last digits follow BesselJ's own (a few ulps
  // off in both engines near a zero), hence the rounding.
  #[test]
  fn derivative_of_special_function_equation() {
    assert_eq!(
      interpret(
        "Round[r /. FindRoot[D[BesselJ[0, r], r] == 0, {r, 3}], 10^-12]"
      )
      .unwrap(),
      "119740811569/31250000000"
    );
    assert_eq!(
      interpret("Round[N[BesselJZero[1, 1]], 10^-14]").unwrap(),
      "383170597020751/100000000000000"
    );
  }

  // Regression: a multivariate FindRoot on a genuinely *linear* system
  // (a Jacobian that doesn't depend on x) should converge in essentially
  // one Newton step. When the equations come from a numerically
  // ill-conditioned matrix — a Chebyshev spectral-collocation
  // differentiation matrix is a classic example, and PDE-solving
  // Demonstrations commonly build one to discretize a Laplacian — the
  // achievable residual can plateau well above the loop's tolerance
  // purely from f64 rounding in the linear solve. The Newton loop used
  // to burn through all `MaxIterations -> 100` iterations chasing that
  // unreachable tolerance every single time, each iteration paying for a
  // fresh equation/Jacobian evaluation — turning a solve that should
  // finish in a handful of steps into the dominant cost of the whole
  // computation. Tracking the best iterate seen and stopping as soon as
  // the residual stops improving fixes this without weakening genuinely
  // (even slowly) converging cases.
  #[test]
  fn ill_conditioned_linear_system_does_not_exhaust_max_iterations() {
    // A Chebyshev differentiation matrix (Trefethen's standard formula)
    // for a small spectral grid, applied twice (`Dm . Dm`) to get a
    // second-derivative operator, then combined via a Kronecker sum into
    // a 2D discrete Laplacian. Dirichlet boundary points get a trivial
    // `u == 0` equation; interior points get the Laplacian row dotted
    // against the full unknown vector, equal to zero except at one
    // source point — a standard finite-difference/spectral Poisson setup.
    let code = "\
      n = 16; \
      Dm = Table[ \
        Which[ \
          i == 0 && j == 0, (2 n^2 + 1)/6., \
          i == n && j == n, -(2 n^2 + 1)/6., \
          i == j, -N[Cos[i Pi/n]]/(2 (1 - Cos[i Pi/n]^2)), \
          True, (If[i == 0 || i == n, 2., 1.]/If[j == 0 || j == n, 2., 1.]) * \
            (-1)^(i + j)/(N[Cos[i Pi/n]] - N[Cos[j Pi/n]]) \
        ], \
        {i, 0, n}, {j, 0, n} \
      ]; \
      Dm2 = Dm . Dm; \
      Lap = KroneckerProduct[Dm2, IdentityMatrix[n + 1]] + \
        KroneckerProduct[IdentityMatrix[n + 1], Dm2]; \
      m = (n + 1)^2; \
      U = Array[u, m]; \
      idx[p_, q_] := p*(n + 1) + q + 1; \
      eqns = Flatten[Table[ \
        If[p == 0 || p == n || q == 0 || q == n, \
          u[idx[p, q]] == 0, \
          Lap[[idx[p, q]]] . U == If[p == 8 && q == 8, 1., 0.]], \
        {p, 0, n}, {q, 0, n}]]; \
      guess = Table[{u[i], 0.}, {i, 1, m}]; \
      sol = FindRoot[eqns, guess]; \
      Length[sol]";
    let start = std::time::Instant::now();
    let result = interpret(code).unwrap();
    assert!(
      start.elapsed().as_secs() < 15,
      "FindRoot on an ill-conditioned but linear system must stop once \
       the residual stops improving, not chase every MaxIterations step"
    );
    assert_eq!(result, "289");
  }
}

mod replace {
  use super::*;

  #[test]
  fn simple_match() {
    assert_eq!(interpret("Replace[x, x -> 2]").unwrap(), "2");
  }

  #[test]
  fn operator_form() {
    // Replace[rules][expr] is the curried form — expr goes first when
    // flattened (unlike Map/Apply, where the list comes first).
    assert_eq!(interpret("Replace[{x_ -> x + 1}][10]").unwrap(), "11");
    assert_eq!(interpret("Replace[{x_ -> x^2}][y]").unwrap(), "y^2");
  }

  #[test]
  fn operator_form_replace_all() {
    assert_eq!(
      interpret("ReplaceAll[{x -> 1, y -> 2}][x + y]").unwrap(),
      "3"
    );
  }

  #[test]
  fn with_rule_list() {
    assert_eq!(interpret("Replace[x, {x -> 2}]").unwrap(), "2");
  }

  #[test]
  fn no_subexpression_match() {
    assert_eq!(interpret("Replace[1 + x, {x -> 2}]").unwrap(), "1 + x");
  }

  #[test]
  fn multiple_rule_sets() {
    assert_eq!(
      interpret("Replace[x, {{x -> 1}, {x -> 2}}]").unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn first_matching_rule() {
    assert_eq!(interpret("Replace[x, {x -> 10, y -> 20}]").unwrap(), "10");
  }

  #[test]
  fn pattern_match() {
    assert_eq!(interpret("Replace[42, n_Integer -> n + 1]").unwrap(), "43");
  }

  #[test]
  fn negative_levelspec_leaves() {
    // {-1} matches all atoms (Depth = 1).
    assert_eq!(
      interpret("Replace[f[1, g[2, h[3]]], _Integer -> 0, {-1}]").unwrap(),
      "f[0, g[0, h[0]]]"
    );
  }

  #[test]
  fn negative_levelspec_leaves_in_list() {
    assert_eq!(
      interpret("Replace[{1, {2, {3, 4}}}, _Integer -> 0, {-1}]").unwrap(),
      "{0, {0, {0, 0}}}"
    );
  }

  #[test]
  fn negative_levelspec_subtree_depth_two() {
    // {-2} matches subtrees with Depth = 2 (e.g. h[3] in this expression).
    assert_eq!(
      interpret("Replace[f[1, g[2, h[3]]], h[_] -> X, {-2}]").unwrap(),
      "f[1, g[2, X]]"
    );
  }

  #[test]
  fn negative_levelspec_no_match_at_wrong_depth() {
    // {-3} of f[1,g[2,h[3]]] only matches the subtree g[2,h[3]] (Depth = 3).
    assert_eq!(
      interpret("Replace[f[1, g[2, h[3]]], _ -> X, {-3}]").unwrap(),
      "f[1, X]"
    );
  }
}

mod distribute {
  use super::*;

  #[test]
  fn over_list_wraps_rule_without_lists() {
    assert_eq!(interpret("Distribute[a -> b, List]").unwrap(), "{a -> b}");
  }

  #[test]
  fn rule_distributes_over_list_values() {
    assert_eq!(
      interpret("Distribute[a -> {1, 2}, List]").unwrap(),
      "{a -> 1, a -> 2}"
    );
  }

  #[test]
  fn basic() {
    assert_eq!(
      interpret("Distribute[f[a + b, c]]").unwrap(),
      "f[a, c] + f[b, c]"
    );
  }

  #[test]
  fn both_sums() {
    assert_eq!(
      interpret("Distribute[f[a + b, c + d]]").unwrap(),
      "f[a, c] + f[a, d] + f[b, c] + f[b, d]"
    );
  }

  #[test]
  fn times_over_plus() {
    assert_eq!(
      interpret("Distribute[(a + b)(c + d)]").unwrap(),
      "a*c + b*c + a*d + b*d"
    );
  }

  #[test]
  fn three_terms() {
    assert_eq!(
      interpret("Distribute[f[a + b + c, d]]").unwrap(),
      "f[a, d] + f[b, d] + f[c, d]"
    );
  }

  #[test]
  fn three_args() {
    let result = interpret("Distribute[f[a + b, c + d, e + g]]").unwrap();
    assert!(result.contains("f[a, c, e]"));
    assert!(result.contains("f[b, d, g]"));
  }

  #[test]
  fn no_distribution_needed() {
    assert_eq!(interpret("Distribute[f[a, b]]").unwrap(), "f[a, b]");
  }

  #[test]
  fn with_head_restriction() {
    assert_eq!(
      interpret("Distribute[(a + b)(c + d), Plus, Times]").unwrap(),
      "a*c + b*c + a*d + b*d"
    );
  }

  #[test]
  fn atom_input() {
    assert_eq!(interpret("Distribute[x]").unwrap(), "x");
  }

  #[test]
  fn distribute_over_list() {
    assert_eq!(
      interpret("Distribute[f[{a, b}, {c, d}], List]").unwrap(),
      "{f[a, c], f[a, d], f[b, c], f[b, d]}"
    );
  }

  #[test]
  fn distribute_nested_lists() {
    assert_eq!(
      interpret("Distribute[{{1, 2}, {3, 4}}, List]").unwrap(),
      "{{1, 3}, {1, 4}, {2, 3}, {2, 4}}"
    );
  }

  #[test]
  fn distribute_over_alternatives() {
    assert_eq!(
      interpret("Distribute[f[a | b, c | d], Alternatives]").unwrap(),
      "f[a, c] | f[a, d] | f[b, c] | f[b, d]"
    );
  }

  #[test]
  fn distribute_over_alternatives_single_side() {
    assert_eq!(
      interpret("Distribute[f[a | b, c], Alternatives]").unwrap(),
      "f[a, c] | f[b, c]"
    );
  }

  #[test]
  fn distribute_over_alternatives_chain() {
    assert_eq!(
      interpret("Distribute[f[a | b | e, c | d], Alternatives]").unwrap(),
      "f[a, c] | f[a, d] | f[b, c] | f[b, d] | f[e, c] | f[e, d]"
    );
  }
}

mod polynomial_remainder {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("PolynomialRemainder[x^3 + 2x + 1, x^2 + 1, x]").unwrap(),
      "1 + x"
    );
  }

  #[test]
  fn exact_division() {
    assert_eq!(
      interpret("PolynomialRemainder[x (x^2 + 1), x^2 + 1, x]").unwrap(),
      "0"
    );
  }

  #[test]
  fn symbolic_coefficients() {
    assert_eq!(
      interpret("PolynomialRemainder[a x^2 + b x + c, x + 1, x]").unwrap(),
      "a - b + c"
    );
  }

  #[test]
  fn lower_degree_dividend() {
    assert_eq!(
      interpret("PolynomialRemainder[x + 1, x^2, x]").unwrap(),
      "1 + x"
    );
  }

  #[test]
  fn quotient_basic() {
    assert_eq!(
      interpret("PolynomialQuotient[x^3 + 2x + 1, x^2 + 1, x]").unwrap(),
      "x"
    );
  }

  #[test]
  fn quotient_and_remainder_consistency() {
    // p = q * quotient + remainder
    let q =
      interpret("PolynomialQuotient[x^4 + 3x^2 + x, x^2 + 1, x]").unwrap();
    let r =
      interpret("PolynomialRemainder[x^4 + 3x^2 + x, x^2 + 1, x]").unwrap();
    // q should be x^2 + 2, r should be x - 2
    assert_eq!(q, "2 + x^2");
    assert_eq!(r, "-2 + x");
  }

  // The Modulus option performs the division over the field GF(p).
  #[test]
  fn modulus_option_of_large_powers() {
    // A power is reduced modulo the divisor as it is raised, and its
    // coefficients modulo p, instead of being expanded over the integers
    // first (Demonstration GolayCode raises a degree-11 factor to every
    // power up to 2047).
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "g = Factor[x^23 + 1, Modulus -> 2][[3]]; \
         {g, PolynomialRemainder[g^2047, x^23 + 1, x, Modulus -> 2], \
          PolynomialRemainder[(x^2 + 3 x/2 + 1)^5, x^3 + 2, x, Modulus -> 7], \
          PolynomialRemainder[(x + 1)^0, x^2 + 1, x, Modulus -> 5], \
          PolynomialRemainder[(x + 1)^3, x + 1, x, Modulus -> 5], \
          PolynomialGCD[(x + 1)^10, x^2 - 1, Modulus -> 3], \
          Length[Select[Table[PolynomialRemainder[g^k, x^23 + 1, x, Modulus -> 2], \
            {k, 2^11 - 1}], Length[#] == 7 &]]}"
      )
      .unwrap(),
      "{1 + x^2 + x^4 + x^5 + x^6 + x^10 + x^11, \
       x^5 + x^7 + x^10 + x^11 + x^14 + x^15 + x^17 + x^19 + x^20 + x^21 + x^22, \
       6 + 6*x + x^2, 1, 0, 1 + x, 253}"
    );
    assert!(start.elapsed().as_secs() < 20, "took {:?}", start.elapsed());
  }

  #[test]
  fn modulus_option() {
    // Over GF(2), (x^2-1)/(x-1) = x+1 exactly.
    assert_eq!(
      interpret("PolynomialQuotient[x^2 - 1, x - 1, x, Modulus -> 2]").unwrap(),
      "1 + x"
    );
    assert_eq!(
      interpret("PolynomialRemainder[x^2 + 1, x + 1, x, Modulus -> 2]")
        .unwrap(),
      "0"
    );
    // (x^3+1)/(x+1) = x^2 - x + 1 == x^2 + x + 1 over GF(2).
    assert_eq!(
      interpret("PolynomialQuotient[x^3 + 1, x + 1, x, Modulus -> 2]").unwrap(),
      "1 + x + x^2"
    );
    // A nonzero modular remainder.
    assert_eq!(
      interpret("PolynomialRemainder[x^3 + x + 1, x^2 + 1, x, Modulus -> 2]")
        .unwrap(),
      "1"
    );
    // Over GF(5): (x^2+3x+2)/(x+1) = x+2.
    assert_eq!(
      interpret("PolynomialQuotient[x^2 + 3x + 2, x + 1, x, Modulus -> 5]")
        .unwrap(),
      "2 + x"
    );
    // PolynomialQuotientRemainder returns the {quotient, remainder} pair.
    assert_eq!(
      interpret("PolynomialQuotientRemainder[x^2 - 1, x - 1, x, Modulus -> 2]")
        .unwrap(),
      "{1 + x, 0}"
    );
  }
}

mod polynomial_lcm {
  use super::*;

  // `Pi` and `E` are generators of their own, so a power of them common
  // to every argument is part of the gcd.
  #[test]
  fn gcd_with_transcendental_constants() {
    assert_eq!(interpret("PolynomialGCD[Pi x, Pi^2]").unwrap(), "Pi");
    assert_eq!(interpret("PolynomialGCD[Pi x, Pi]").unwrap(), "Pi");
    assert_eq!(interpret("PolynomialGCD[E x, E^2]").unwrap(), "E");
    assert_eq!(
      interpret("PolynomialGCD[Pi x/2, -Pi^2/2, Pi y]").unwrap(),
      "Pi/2"
    );
    assert_eq!(
      interpret("PolynomialGCD[Pi x^2 - Pi, x + 1]").unwrap(),
      "1 + x"
    );
  }

  // Coprime inputs have GCD 1 and an unscaled LCM; rational contents
  // combine (differential fuzzer, seed 20261011; wolframscript-verified).
  // Rational functions: the gcd of the numerators over the lcm of the
  // denominators, the rule the rational-content case above follows.
  #[test]
  fn rational_functions() {
    assert_eq!(
      interpret(
        "PolynomialGCD[(x - 1) (x - 2)/((x - 3) (x - 4)), \
         (x - 1) (x - 5)/((x - 3) (x - 6))]"
      )
      .unwrap(),
      "(-1 + x)/((-6 + x)*(-4 + x)*(-3 + x))"
    );
    assert_eq!(
      interpret("PolynomialGCD[x^2/(x + 1), x/(x - 1)]").unwrap(),
      "x/((-1 + x)*(1 + x))"
    );
    assert_eq!(
      interpret("PolynomialGCD[(x^2 - 1)/(x + 2), (x - 1)/(x + 3)]").unwrap(),
      "(-1 + x)/((2 + x)*(3 + x))"
    );
  }

  #[test]
  fn coprime_and_rational_content() {
    assert_eq!(interpret("PolynomialGCD[x^2, 1 - 4x^2]").unwrap(), "1");
    assert_eq!(
      interpret("PolynomialGCD[4 + x + 3x^2, -3 - 4x^2]").unwrap(),
      "1"
    );
    assert_eq!(interpret("PolynomialGCD[x/2, x/3]").unwrap(), "x/6");
    assert_eq!(interpret("PolynomialGCD[x/2, x]").unwrap(), "x/2");
    assert_eq!(
      interpret("PolynomialLCM[x^2, 1 - 4x^2]").unwrap(),
      "x^2*(1 - 4*x^2)"
    );
    assert_eq!(
      interpret("PolynomialLCM[-3 - 2x - 4x^2, -3 - 4x]").unwrap(),
      "(-3 - 4*x)*(-3 - 2*x - 4*x^2)"
    );
    assert_eq!(interpret("PolynomialLCM[x/2, x]").unwrap(), "x");
  }

  // PolynomialLCM[a, b] = (a / gcd) * b, displayed as an unexpanded product
  // matching Wolfram's factored form rather than the expanded polynomial.
  #[test]
  fn factored_two_factors() {
    assert_eq!(
      interpret("PolynomialLCM[x^2 - 1, x - 1]").unwrap(),
      "(-1 + x)*(1 + x)"
    );
  }

  #[test]
  fn factored_with_repeated_root() {
    assert_eq!(
      interpret("PolynomialLCM[x^2 - 1, x^2 + 2 x + 1]").unwrap(),
      "(-1 + x)*(1 + 2*x + x^2)"
    );
  }

  // The modular form keeps the same (a/gcd)*b product presentation, with
  // both parts reduced mod p (equal factors merge into a power).
  #[test]
  fn modulus_option_computes_over_gf_p() {
    for (input, expected) in [
      ("PolynomialLCM[x^2 + 1, x + 1, Modulus -> 2]", "(1 + x)^2"),
      (
        "PolynomialLCM[x^3 + 1, x^2 + 1, Modulus -> 2]",
        "(1 + x^2)*(1 + x + x^2)",
      ),
      (
        "PolynomialLCM[x^4 - 1, x^2 + 4*x + 3, Modulus -> 5]",
        "(3 + x + x^2)*(3 + 4*x + x^2)",
      ),
      // Coprime inputs after reduction: the raw product, unnormalized
      (
        "PolynomialLCM[2*x^2 + 2, x + 1, Modulus -> 5]",
        "(1 + x)*(2 + 2*x^2)",
      ),
      (
        "PolynomialLCM[x + 1, 2*x^2 + 2, Modulus -> 5]",
        "(1 + x)*(2 + 2*x^2)",
      ),
      (
        "PolynomialLCM[x^2 - 1, x^3 - 1, Modulus -> 7]",
        "(1 + x)*(6 + x^3)",
      ),
      // An input vanishing mod p gives the zero polynomial
      ("PolynomialLCM[5*x + 5, x + 1, Modulus -> 5]", "0"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn factored_distinct_quadratics() {
    assert_eq!(
      interpret("PolynomialLCM[x^2 + 3 x + 2, x^2 + 4 x + 3]").unwrap(),
      "(2 + x)*(3 + 4*x + x^2)"
    );
  }

  #[test]
  fn numeric_coefficients() {
    assert_eq!(interpret("PolynomialLCM[2 x, 3 x]").unwrap(), "6*x");
  }

  #[test]
  fn integer_arguments() {
    assert_eq!(interpret("PolynomialLCM[6, 4]").unwrap(), "12");
  }

  // When one polynomial divides the other the quotient is 1, so the LCM is the
  // multiple itself (a single, expanded factor).
  #[test]
  fn divisible_pair_single_factor() {
    assert_eq!(
      interpret("PolynomialLCM[x - 1, x^2 - 1]").unwrap(),
      "-1 + x^2"
    );
  }

  #[test]
  fn three_arguments() {
    assert_eq!(
      interpret("PolynomialLCM[x^2 - 1, x - 1, x + 1]").unwrap(),
      "(-1 + x)*(1 + x)"
    );
  }
}

mod polynomial_extended_gcd {
  use super::*;

  // PolynomialExtendedGCD[p, q, x] returns {g, {s, t}} with s*p + t*q == g.
  #[test]
  fn basic() {
    assert_eq!(
      interpret("PolynomialExtendedGCD[x^2 - 1, x^3 - 1, x]").unwrap(),
      "{-1 + x, {-x, 1}}"
    );
  }

  // With a Modulus the extended GCD is computed over the field GF(p), with a
  // monic GCD; s*p + t*q == g (mod p).
  #[test]
  fn modulus_option() {
    assert_eq!(
      interpret("PolynomialExtendedGCD[x^2 - 1, x - 1, x, Modulus -> 2]")
        .unwrap(),
      "{1 + x, {0, 1}}"
    );
    assert_eq!(
      interpret("PolynomialExtendedGCD[x^3 + x, x^2 + 1, x, Modulus -> 2]")
        .unwrap(),
      "{1 + x^2, {0, 1}}"
    );
    assert_eq!(
      interpret("PolynomialExtendedGCD[x^2 + 1, x + 2, x, Modulus -> 5]")
        .unwrap(),
      "{2 + x, {0, 1}}"
    );
    // Nontrivial Bezout coefficients over GF(3).
    assert_eq!(
      interpret("PolynomialExtendedGCD[x^4 - 1, x^2 + x, x, Modulus -> 3]")
        .unwrap(),
      "{1 + x, {2, 1 + 2*x + x^2}}"
    );
  }
}

mod polynomial_reduce {
  use super::*;

  #[test]
  fn single_divisor() {
    // x^2 + 1 = (x - 1)(x + 1) + 2.
    assert_eq!(
      interpret("PolynomialReduce[x^2 + 1, {x + 1}, x]").unwrap(),
      "{{-1 + x}, 2}"
    );
  }

  #[test]
  fn two_divisors_exact() {
    // x^3 + 2x + 1 = x(x^2 + 1) + 1(x + 1).
    assert_eq!(
      interpret("PolynomialReduce[x^3 + 2 x + 1, {x^2 + 1, x + 1}, x]")
        .unwrap(),
      "{{x, 1}, 0}"
    );
  }

  #[test]
  fn geometric_quotient() {
    assert_eq!(
      interpret("PolynomialReduce[x^3, {x - 1}, x]").unwrap(),
      "{{1 + x + x^2}, 1}"
    );
  }

  #[test]
  fn rational_coefficients() {
    assert_eq!(
      interpret("PolynomialReduce[x^2, {3 x + 1}, x]").unwrap(),
      "{{-1/9 + x/3}, 1/9}"
    );
  }

  #[test]
  fn divisor_degree_exceeds_dividend() {
    // No reduction possible; the whole polynomial is the remainder.
    assert_eq!(
      interpret("PolynomialReduce[x^2 + 1, {x^3 + 1}, x]").unwrap(),
      "{{0}, 1 + x^2}"
    );
  }

  #[test]
  fn constant_dividend() {
    assert_eq!(
      interpret("PolynomialReduce[5, {x + 1}, x]").unwrap(),
      "{{0}, 5}"
    );
  }

  #[test]
  fn variable_as_single_element_list() {
    assert_eq!(
      interpret("PolynomialReduce[x^2 + 1, {x + 1}, {x}]").unwrap(),
      "{{-1 + x}, 2}"
    );
  }

  // Multivariate division (lexicographic order over the given variables).
  #[test]
  fn multivariate_single_divisor() {
    assert_eq!(
      interpret("PolynomialReduce[x^2 + y^2, {x - y}, {x, y}]").unwrap(),
      "{{x + y}, 2*y^2}"
    );
    assert_eq!(
      interpret("PolynomialReduce[x^3 + y^3, {x + y}, {x, y}]").unwrap(),
      "{{x^2 - x*y + y^2}, 0}"
    );
  }

  #[test]
  fn multivariate_two_divisors() {
    assert_eq!(
      interpret("PolynomialReduce[x^2 + y^2, {x + y, x - y}, {x, y}]").unwrap(),
      "{{x - y, 0}, 2*y^2}"
    );
    assert_eq!(
      interpret("PolynomialReduce[x^2 y^2, {x^2 - y, x y - 1}, {x, y}]")
        .unwrap(),
      "{{y^2, 0}, y^3}"
    );
  }

  #[test]
  fn multivariate_rational_coefficient_quotient() {
    assert_eq!(
      interpret("PolynomialReduce[2 x^2, {3 x}, {x, y}]").unwrap(),
      "{{(2*x)/3}, 0}"
    );
  }

  #[test]
  fn multivariate_nonzero_remainder() {
    assert_eq!(
      interpret("PolynomialReduce[x^2 y + x y^2, {x y - 1}, {x, y}]").unwrap(),
      "{{x + y}, x + y}"
    );
  }

  /// A "variable" need not be a bare identifier — a function application
  /// like `f[a]` is just as valid an indeterminate to real Mathematica as
  /// `x`. Regression: the multivariate path required every entry of the
  /// variable list to be an `Identifier`, so a divisor/dividend written in
  /// terms of `f[a]`, `g[a]` (a common shape once a derivation replaces a
  /// derivative with its own function call) never reduced at all.
  #[test]
  fn multivariate_function_call_variables() {
    assert_eq!(
      interpret(
        "PolynomialReduce[f[a]*g[a] + g[a]^2 - 1, {f[a] - 1}, {f[a], g[a]}]"
      )
      .unwrap(),
      "{{g[a]}, -1 + g[a] + g[a]^2}"
    );
  }

  /// A coefficient that is not one of the given variables — a free
  /// parameter, or an irrational constant like `Sqrt[3]` — rides along
  /// symbolically instead of being required to be an exact rational
  /// number, exactly like the single-variable path above already allows.
  /// Regression: the multivariate engine's internal polynomial
  /// representation only stored exact `i128` fractions, so a bare free
  /// symbol or `Sqrt[3]` anywhere in the input made the whole call stay
  /// unevaluated — including a symbol that appears only additively (never
  /// multiplied by one of the target variables), which is the common case
  /// for a derivation parametrized by an external constant.
  #[test]
  fn multivariate_symbolic_coefficient() {
    assert_eq!(
      interpret("PolynomialReduce[a*x^2 + x*y - 1, {x - 1}, {x, y}]").unwrap(),
      "{{a + a*x + y}, -1 + a + y}"
    );
    assert_eq!(
      interpret(
        "PolynomialReduce[x^2 - x*y/Sqrt[3] + y^2 - k, \
         {x^2 + y^2 - k}, {x, y}]"
      )
      .unwrap(),
      "{{1}, -((x*y)/Sqrt[3])}"
    );
  }

  /// A divisor with rational coefficients divides exactly (issue #766).
  /// The reduction only terminates once the running remainder collapses to
  /// the literal 0 — Expand used to leave `1/2 - 1/2 + x/2 - x/2 + …`
  /// uncombined, so the loop hit its guard and gave up unevaluated.
  ///
  /// The clearing factor stays in front of the quotient rather than being
  /// distributed into it — `2 (1 - x)`, not `2 - 2 x`. Only
  /// `PolynomialReduce` presents it that way; `PolynomialQuotient` expands.
  /// Verified against wolframscript.
  #[test]
  fn rational_divisor_divides_exactly() {
    assert_eq!(
      interpret(
        "PolynomialReduce[1 - 2 x^3 + x^4, {(1 + x + x^2 - x^3)/2}, x]"
      )
      .unwrap(),
      "{{2*(1 - x)}, 0}"
    );
    assert_eq!(
      interpret(
        "PolynomialReduce[1 - 2 x^3 + x^4, {(1 + x + x^2 - x^3)/3}, x]"
      )
      .unwrap(),
      "{{3*(1 - x)}, 0}"
    );
    // Each divisor carries its own factor: `x + 1` clears nothing.
    assert_eq!(
      interpret("PolynomialReduce[x^4, {x^2/2 + x, x + 1}, x]").unwrap(),
      "{{2*(4 - 2*x + x^2), -8}, 8}"
    );
    assert_eq!(
      interpret("PolynomialQuotientRemainder[x^4, x^2/2 + x, x]").unwrap(),
      "{8 - 4*x + 2*x^2, -8*x}"
    );
  }

  /// A single divisor may be given without the surrounding list.
  #[test]
  fn divisor_without_list() {
    assert_eq!(
      interpret("PolynomialReduce[x^2 + 1, x + 1, x]").unwrap(),
      "{{-1 + x}, 2}"
    );
    assert_eq!(
      interpret("PolynomialReduce[1 - 2 x^3 + x^4, (1 + x + x^2 - x^3)/2, x]")
        .unwrap(),
      "{{2*(1 - x)}, 0}"
    );
  }
}

mod solve_expression_target {
  use super::*;

  #[test]
  fn solve_for_function_call() {
    assert_eq!(
      interpret("Solve[f[x + y] == 3, f[x + y]]").unwrap(),
      "{{f[x + y] -> 3}}"
    );
  }
}

mod solve_with_domain {
  use super::*;

  #[test]
  fn reals_no_complex() {
    assert_eq!(interpret("Solve[x^2 == -1, x, Reals]").unwrap(), "{}");
  }

  #[test]
  fn reals_with_solutions() {
    assert_eq!(
      interpret("Solve[x^2 == 1, x, Reals]").unwrap(),
      "{{x -> -1}, {x -> 1}}"
    );
  }

  #[test]
  fn integers_filters_non_integer() {
    assert_eq!(
      interpret("Solve[-4 - 4 x + x^4 + x^5 == 0, x, Integers]").unwrap(),
      "{{x -> -1}}"
    );
  }

  #[test]
  fn integers_abs_bound_on_either_side() {
    assert_eq!(
      interpret("Solve[Abs[x] <= 2, x, Integers]").unwrap(),
      "{{x -> -2}, {x -> -1}, {x -> 0}, {x -> 1}, {x -> 2}}"
    );
    assert_eq!(
      interpret("Solve[Abs[x] > 1 && Abs[x] < 4, x, Integers]").unwrap(),
      "{{x -> -3}, {x -> -2}, {x -> 2}, {x -> 3}}"
    );
    assert_eq!(
      interpret("Solve[3 > Abs[x - 1], x, Integers]").unwrap(),
      "{{x -> -1}, {x -> 0}, {x -> 1}, {x -> 2}, {x -> 3}}"
    );
    assert_eq!(
      interpret("Solve[Abs[x] == 2, x, Integers]").unwrap(),
      "{{x -> -2}, {x -> 2}}"
    );
    assert_eq!(interpret("Solve[Abs[x] == -2, x, Integers]").unwrap(), "{}");
  }

  #[test]
  fn integers_abs_bound_with_linear_equation() {
    assert_eq!(
      interpret(
        "Solve[a + 11 x == 18 && x > 0 && x <= 6 && Abs[a] < 80, {x, a}, Integers]"
      )
      .unwrap(),
      "{{x -> 1, a -> 7}, {x -> 2, a -> -4}, {x -> 3, a -> -15}, {x -> 4, a -> -26}, {x -> 5, a -> -37}, {x -> 6, a -> -48}}"
    );
  }

  #[test]
  fn integers_no_solutions() {
    assert_eq!(interpret("Solve[x^4 == 4, x, Integers]").unwrap(), "{}");
  }

  #[test]
  fn integers_bounded_linear_two_vars_unique() {
    assert_eq!(
      interpret(
        "Solve[{15 n + 17 m == 200, n >= 0, m >= 0}, {n, m}, Integers]"
      )
      .unwrap(),
      "{{n -> 2, m -> 10}}"
    );
  }

  #[test]
  fn integers_bounded_linear_two_vars_multi() {
    assert_eq!(
      interpret("Solve[{x + y == 5, x >= 0, y >= 0}, {x, y}, Integers]")
        .unwrap(),
      "{{x -> 0, y -> 5}, {x -> 1, y -> 4}, {x -> 2, y -> 3}, {x -> 3, y -> 2}, {x -> 4, y -> 1}, {x -> 5, y -> 0}}"
    );
  }

  #[test]
  fn integers_bounded_linear_with_upper_bounds() {
    assert_eq!(
      interpret(
        "Solve[{x + y == 10, x >= 0, y >= 0, x <= 5, y <= 5}, {x, y}, Integers]"
      )
      .unwrap(),
      "{{x -> 5, y -> 5}}"
    );
  }

  // Strict `>` excludes the boundary integer (x > 0 means x >= 1), unlike the
  // non-strict `>= 0` case above which includes 0.
  #[test]
  fn integers_bounded_strict_lower() {
    assert_eq!(
      interpret("Solve[{x + y == 5, x > 0, y > 0}, {x, y}, Integers]").unwrap(),
      "{{x -> 1, y -> 4}, {x -> 2, y -> 3}, {x -> 3, y -> 2}, {x -> 4, y -> 1}}"
    );
  }

  #[test]
  fn integers_bounded_strict_lower_shifted() {
    // x > 2 and y > 2 means both >= 3.
    assert_eq!(
      interpret("Solve[{x + y == 10, x > 2, y > 2}, {x, y}, Integers]")
        .unwrap(),
      "{{x -> 3, y -> 7}, {x -> 4, y -> 6}, {x -> 5, y -> 5}, {x -> 6, y -> 4}, {x -> 7, y -> 3}}"
    );
  }

  #[test]
  fn integers_bounded_mixed_strict_nonstrict() {
    // x > 0 (>= 1) but y >= 0 (includes 0).
    assert_eq!(
      interpret("Solve[{x + y == 5, x > 0, y >= 0}, {x, y}, Integers]")
        .unwrap(),
      "{{x -> 1, y -> 4}, {x -> 2, y -> 3}, {x -> 3, y -> 2}, {x -> 4, y -> 1}, {x -> 5, y -> 0}}"
    );
  }

  #[test]
  fn integers_single_variable_interval() {
    assert_eq!(
      interpret("Solve[-2 <= s <= 2, s, Integers]").unwrap(),
      "{{s -> -2}, {s -> -1}, {s -> 0}, {s -> 1}, {s -> 2}}"
    );
  }

  #[test]
  fn integers_affine_congruence_system() {
    assert_eq!(
      interpret(
        "Solve[0 <= x <= 5 && 0 <= y <= 5 && Mod[x + 2 y, 4] == 3, {x, y}, Integers]"
      )
      .unwrap(),
      "{{x -> 1, y -> 1}, {x -> 1, y -> 3}, {x -> 1, y -> 5}, {x -> 3, y -> 0}, {x -> 3, y -> 2}, {x -> 3, y -> 4}, {x -> 5, y -> 1}, {x -> 5, y -> 3}, {x -> 5, y -> 5}}"
    );
  }

  #[test]
  fn integers_unary_congruence_uses_exact_residue_class() {
    assert_eq!(
      interpret("Solve[0 <= x <= 20 && Mod[6 x + 4, 10] == 0, x, Integers]")
        .unwrap(),
      "{{x -> 1}, {x -> 6}, {x -> 11}, {x -> 16}}"
    );
    assert_eq!(
      interpret("Solve[0 <= x <= 20 && Mod[2 x + 1, 4] == 0, x, Integers]")
        .unwrap(),
      "{}"
    );
  }

  #[test]
  fn integers_boolean_disjunction_and_disequality() {
    assert_eq!(
      interpret(
        "Solve[0 <= x <= 3 && x != 1 && (x == 0 || x >= 2), x, Integers]"
      )
      .unwrap(),
      "{{x -> 0}, {x -> 2}, {x -> 3}}"
    );
  }

  #[test]
  fn integers_derive_bounds_through_equalities() {
    assert_eq!(
      interpret(
        "Solve[r == 0 && g >= 0 && h >= 0 && h <= 8 && m >= 0 && g + h == 4 && 2 m == g && Mod[g + 2 h, 4] == 0 && m != 1, {r, g, h, m}, Integers]"
      )
      .unwrap(),
      "{{r -> 0, g -> 0, h -> 4, m -> 0}, {r -> 0, g -> 4, h -> 0, m -> 2}}"
    );
  }

  #[test]
  fn integers_exact_beyond_binary64() {
    assert_eq!(
      interpret(
        "Solve[9007199254740993 x == 9007199254740993 && 0 <= x <= 2, x, Integers]"
      )
      .unwrap(),
      "{{x -> 1}}"
    );
  }

  #[test]
  fn integers_consume_finite_reduce_disjunction() {
    assert_eq!(
      interpret(
        "Solve[Reduce[-2 <= s <= 2, s, Integers] && -100 <= s <= 100, s, Integers]"
      )
      .unwrap(),
      "{{s -> -2}, {s -> -1}, {s -> 0}, {s -> 1}, {s -> 2}}"
    );
  }

  #[test]
  fn integers_unbounded_affine_is_not_false_empty() {
    assert_eq!(
      interpret("Solve[x >= 0, x, Integers]").unwrap(),
      "Solve[x >= 0, x, Integers]"
    );
    assert_eq!(
      interpret("Head[Solve[0 <= x <= 1000001, x, Integers]]").unwrap(),
      "Solve"
    );
  }

  #[test]
  fn integers_preserve_trivial_truth_values() {
    assert_eq!(interpret("Solve[False, x, Integers]").unwrap(), "{}");
    assert_eq!(interpret("Solve[True, x, Integers]").unwrap(), "{{}}");
  }
}

// Modulus -> n solves over the integers modulo n. Without it Solve answered
// over the rationals and reported those roots as if they were residues:
// Solve[x^2 == 2, x, Modulus -> 7] gave {{x -> -Sqrt[2]}, {x -> Sqrt[2]}}.
mod solve_modulus {
  use super::*;

  // One polynomial in one variable is solved modulo each prime power by
  // lifting the roots modulo the prime, then combined by the Chinese
  // remainder theorem, rather than by trying every residue (Demonstration
  // NewtonsMethodInPAdicForm: 7^12 residues, 30 s).
  #[test]
  fn prime_power_moduli() {
    assert_eq!(
      interpret("Solve[17 x - 3 == 0, {x}, Modulus -> 7^12]").unwrap(),
      "{{x -> 4070966824}}"
    );
    assert_eq!(
      interpret("Solve[x^2 - 2 == 0, {x}, Modulus -> 7^3]").unwrap(),
      "{{x -> 108}, {x -> 235}}"
    );
    assert_eq!(
      interpret("Reduce[x^2 == 4, x, Modulus -> 32]").unwrap(),
      "x == 2 || x == 6 || x == 10 || x == 14 || x == 18 || x == 22 || x == 26 || x == 30"
    );
    assert_eq!(
      interpret("Solve[x^2 == 1, x, Modulus -> 24]").unwrap(),
      "{{x -> 1}, {x -> 5}, {x -> 7}, {x -> 11}, {x -> 13}, {x -> 17}, {x -> 19}, {x -> 23}}"
    );
  }

  #[test]
  fn quadratic_residues() {
    assert_eq!(
      interpret("Solve[x^2 == 2, x, Modulus -> 7]").unwrap(),
      "{{x -> 3}, {x -> 4}}"
    );
    assert_eq!(
      interpret("Solve[x^2 + 1 == 0, x, Modulus -> 5]").unwrap(),
      "{{x -> 2}, {x -> 3}}"
    );
    assert_eq!(
      interpret("Solve[x^3 == 1, x, Modulus -> 7]").unwrap(),
      "{{x -> 1}, {x -> 2}, {x -> 4}}"
    );
  }

  #[test]
  fn no_residue_gives_no_solutions() {
    // 3 is not a quadratic residue mod 7.
    assert_eq!(interpret("Solve[x^2 == 3, x, Modulus -> 7]").unwrap(), "{}");
    // Nor is 2 a square mod 4.
    assert_eq!(interpret("Solve[x^2 == 2, x, Modulus -> 4]").unwrap(), "{}");
  }

  #[test]
  fn composite_modulus_and_reduction() {
    // 2 x == 4 mod 6 has two residues, not the single rational root 2.
    assert_eq!(
      interpret("Solve[2 x == 4, x, Modulus -> 6]").unwrap(),
      "{{x -> 2}, {x -> 5}}"
    );
    // A modular inverse rather than a fraction.
    assert_eq!(
      interpret("Solve[2 x == 1, x, Modulus -> 5]").unwrap(),
      "{{x -> 3}}"
    );
    // The right-hand side is reduced too.
    assert_eq!(
      interpret("Solve[x == 3, x, Modulus -> 2]").unwrap(),
      "{{x -> 1}}"
    );
  }

  #[test]
  fn modulus_zero_is_the_default() {
    assert_eq!(
      interpret("Solve[x^2 == 2, x, Modulus -> 0]").unwrap(),
      "{{x -> -Sqrt[2]}, {x -> Sqrt[2]}}"
    );
  }

  // A system of equations — a `{eq, …}` list or an `eq && …` conjunction —
  // is enumerated over the residues just like a single equation.
  #[test]
  fn multivariate_nonlinear_system() {
    assert_eq!(
      interpret("Solve[{x^2 == 2, y == x}, {x, y}, Modulus -> 7]").unwrap(),
      "{{x -> 3, y -> 3}, {x -> 4, y -> 4}}"
    );
    assert_eq!(
      interpret("Solve[x^2 == 2 && y == x, {x, y}, Modulus -> 7]").unwrap(),
      "{{x -> 3, y -> 3}, {x -> 4, y -> 4}}"
    );
    // No residue pair satisfies both equations.
    assert_eq!(
      interpret("Solve[{x^2 == 3, y == x}, {x, y}, Modulus -> 7]").unwrap(),
      "{}"
    );
  }
}

// MaxRoots keeps only the leading solutions.
mod solve_max_roots {
  use super::*;

  #[test]
  fn truncates_to_the_requested_count() {
    assert_eq!(
      interpret("Solve[x^3 == 1, x, MaxRoots -> 1]").unwrap(),
      "{{x -> 1}}"
    );
    assert_eq!(
      interpret("Solve[x^3 == 1, x, MaxRoots -> 2]").unwrap(),
      "{{x -> 1}, {x -> -(-1)^(1/3)}}"
    );
    assert_eq!(
      interpret("Solve[x^4 == 1, x, MaxRoots -> 3]").unwrap(),
      "{{x -> -1}, {x -> -I}, {x -> I}}"
    );
    assert_eq!(
      interpret("Solve[x^5 - x - 1 == 0, x, MaxRoots -> 1]").unwrap(),
      "{{x -> Root[-1 - #1 + #1^5 & , 1, 0]}}"
    );
  }

  #[test]
  fn a_larger_budget_than_there_are_roots() {
    assert_eq!(
      interpret("Solve[x^2 == 1, x, MaxRoots -> 5]").unwrap(),
      "{{x -> -1}, {x -> 1}}"
    );
  }

  #[test]
  fn infinity_and_automatic_keep_everything() {
    assert_eq!(
      interpret("Solve[x^2 == 2, x, MaxRoots -> Infinity]").unwrap(),
      "{{x -> -Sqrt[2]}, {x -> Sqrt[2]}}"
    );
    assert_eq!(
      interpret("Solve[x^2 == 2, x, MaxRoots -> Automatic]").unwrap(),
      "{{x -> -Sqrt[2]}, {x -> Sqrt[2]}}"
    );
  }

  #[test]
  fn non_positive_count_is_refused() {
    use woxi::interpret_with_stdout;
    let r = interpret_with_stdout("Solve[x^3 == 1, x, MaxRoots -> 0]").unwrap();
    assert_eq!(r.result, "Solve[x^3 == 1, x, MaxRoots -> 0]");
    assert!(
      r.warnings.iter().any(|w| w
        == "Solve::maxrts: The value 0 of the MaxRoots option is not a \
            positive integer, Infinity or Automatic."),
      "expected maxrts message, got {:?}",
      r.warnings
    );
    let r =
      interpret_with_stdout("Solve[x^2 == 2, x, MaxRoots -> 1.5]").unwrap();
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("Solve::maxrts: The value 1.5")),
      "expected maxrts message, got {:?}",
      r.warnings
    );
  }
}

// Solving a periodic (trig) equation over a bounded interval specializes the
// general ConditionalExpression family to the concrete solutions in range.
mod solve_periodic_bounded {
  use super::*;

  #[test]
  fn sin_open_interval() {
    assert_eq!(
      interpret("Solve[Sin[x] == 0 && 0 < x < 2 Pi, x]").unwrap(),
      "{{x -> Pi}}"
    );
  }

  // A closed interval includes the endpoints, sorted ascending.
  #[test]
  fn sin_closed_interval() {
    assert_eq!(
      interpret("Solve[Sin[x] == 0 && 0 <= x <= 2 Pi, x]").unwrap(),
      "{{x -> 0}, {x -> Pi}, {x -> 2*Pi}}"
    );
  }

  #[test]
  fn cos_open_interval() {
    assert_eq!(
      interpret("Solve[Cos[x] == 0 && 0 < x < 2 Pi, x]").unwrap(),
      "{{x -> Pi/2}, {x -> (3*Pi)/2}}"
    );
  }

  #[test]
  fn sin_symmetric_interval() {
    assert_eq!(
      interpret("Solve[Sin[x] == 0 && -Pi < x < Pi, x]").unwrap(),
      "{{x -> 0}}"
    );
  }

  // Without a bounding constraint the general periodic family is kept.
  #[test]
  fn unbounded_keeps_general_family() {
    assert_eq!(
      interpret("Solve[Sin[x] == 0, x]").unwrap(),
      "{{x -> ConditionalExpression[2*Pi*C[1], Element[C[1], Integers]]}, \
       {x -> ConditionalExpression[Pi + 2*Pi*C[1], Element[C[1], Integers]]}}"
    );
  }

  // A non-special right-hand side uses the inverse-trig family, so a bounded
  // interval still yields concrete solutions.
  #[test]
  fn cos_half_bounded() {
    assert_eq!(
      interpret("Solve[Cos[x] == 1/2 && 0 < x < 2 Pi, x]").unwrap(),
      "{{x -> Pi/3}, {x -> (5*Pi)/3}}"
    );
  }

  #[test]
  fn sin_half_bounded() {
    assert_eq!(
      interpret("Solve[Sin[x] == 1/2 && 0 < x < 2 Pi, x]").unwrap(),
      "{{x -> Pi/6}, {x -> (5*Pi)/6}}"
    );
  }

  // Tan has period Pi, so a 2-Pi interval gives two solutions.
  #[test]
  fn tan_one_bounded() {
    assert_eq!(
      interpret("Solve[Tan[x] == 1 && 0 < x < 2 Pi, x]").unwrap(),
      "{{x -> Pi/4}, {x -> (5*Pi)/4}}"
    );
  }

  // An exact irrational right-hand side also resolves.
  #[test]
  fn sin_sqrt2_over_2_bounded() {
    assert_eq!(
      interpret("Solve[Sin[x] == Sqrt[2]/2 && 0 < x < 2 Pi, x]").unwrap(),
      "{{x -> Pi/4}, {x -> (3*Pi)/4}}"
    );
  }

  // The unbounded general family matches wolframscript's two branches.
  #[test]
  fn cos_half_unbounded_family() {
    assert_eq!(
      interpret("Solve[Cos[x] == 1/2, x]").unwrap(),
      "{{x -> ConditionalExpression[-1/3*Pi + 2*Pi*C[1], \
       Element[C[1], Integers]]}, {x -> ConditionalExpression[Pi/3 + 2*Pi*C[1], \
       Element[C[1], Integers]]}}"
    );
  }

  // A |rhs| > 1 for Sin/Cos still solves symbolically via ArcSin/ArcCos (the
  // inverse is complex-valued), matching wolframscript rather than staying
  // unevaluated.
  #[test]
  fn cos_out_of_range_symbolic() {
    assert_eq!(
      interpret("Solve[Cos[x] == 2, x]").unwrap(),
      "{{x -> ConditionalExpression[-ArcCos[2] + 2*Pi*C[1], \
       Element[C[1], Integers]]}, {x -> ConditionalExpression[ArcCos[2] + \
       2*Pi*C[1], Element[C[1], Integers]]}}"
    );
  }

  #[test]
  fn cos_out_of_range_rational() {
    assert_eq!(
      interpret("Solve[Cos[x] == 3/2, x]").unwrap(),
      "{{x -> ConditionalExpression[-ArcCos[3/2] + 2*Pi*C[1], \
       Element[C[1], Integers]]}, {x -> ConditionalExpression[ArcCos[3/2] + \
       2*Pi*C[1], Element[C[1], Integers]]}}"
    );
  }

  #[test]
  fn sin_out_of_range_symbolic() {
    assert_eq!(
      interpret("Solve[Sin[x] == 3, x]").unwrap(),
      "{{x -> ConditionalExpression[Pi - ArcSin[3] + 2*Pi*C[1], \
       Element[C[1], Integers]]}, {x -> ConditionalExpression[ArcSin[3] + \
       2*Pi*C[1], Element[C[1], Integers]]}}"
    );
  }

  // For a symbolic ArcSin right-hand side wolframscript lists the
  // `Pi - ArcSin[c]` branch first; when it simplifies to a multiple of Pi the
  // pair is in ascending value order instead.
  #[test]
  fn sin_symbolic_rhs_branch_order() {
    assert_eq!(
      interpret("Solve[Sin[x] == 1/3, x]").unwrap(),
      "{{x -> ConditionalExpression[Pi - ArcSin[1/3] + 2*Pi*C[1], \
       Element[C[1], Integers]]}, {x -> ConditionalExpression[ArcSin[1/3] + \
       2*Pi*C[1], Element[C[1], Integers]]}}"
    );
  }

  #[test]
  fn sin_special_rhs_ascending_order() {
    // Simplifies to Pi/6 and 5*Pi/6 → ascending order.
    assert_eq!(
      interpret("Solve[Sin[x] == 1/2, x]").unwrap(),
      "{{x -> ConditionalExpression[Pi/6 + 2*Pi*C[1], \
       Element[C[1], Integers]]}, {x -> ConditionalExpression[(5*Pi)/6 + \
       2*Pi*C[1], Element[C[1], Integers]]}}"
    );
  }
}

mod solve_always {
  use super::*;

  #[test]
  fn linear_single_variable() {
    assert_eq!(
      interpret("SolveAlways[a*x + b == 0, x]").unwrap(),
      "{{a -> 0, b -> 0}}"
    );
  }

  #[test]
  fn quadratic_with_offsets() {
    assert_eq!(
      interpret("SolveAlways[(a - 2)*x^2 + (b + 1)*x + c == 0, x]").unwrap(),
      "{{a -> 2, b -> -1, c -> 0}}"
    );
  }

  #[test]
  fn matching_polynomial() {
    assert_eq!(
      interpret("SolveAlways[a*x^2 + b*x + c == 3*x^2 - 5*x + 7, x]").unwrap(),
      "{{a -> 3, b -> -5, c -> 7}}"
    );
  }

  #[test]
  fn trivially_true() {
    assert_eq!(interpret("SolveAlways[0 == 0, x]").unwrap(), "{{}}");
  }

  #[test]
  fn impossible_equation() {
    assert_eq!(interpret("SolveAlways[x + 1 == 0, x]").unwrap(), "{}");
  }

  #[test]
  fn no_parameters() {
    assert_eq!(
      interpret("SolveAlways[3*x^2 + 5*x + 7 == 0, x]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn multivariate() {
    assert_eq!(
      interpret("SolveAlways[(a - 2)*x + (b + 1)*y + c == 0, {x, y}]").unwrap(),
      "{{a -> 2, b -> -1, c -> 0}}"
    );
  }

  #[test]
  fn multivariate_all_zero() {
    assert_eq!(
      interpret("SolveAlways[a*x + b*y + c == 0, {x, y}]").unwrap(),
      "{{a -> 0, b -> 0, c -> 0}}"
    );
  }

  #[test]
  fn list_form_single_var() {
    assert_eq!(
      interpret("SolveAlways[a*x + b == 0, {x}]").unwrap(),
      "{{a -> 0, b -> 0}}"
    );
  }

  #[test]
  fn quadratic_cross_terms() {
    assert_eq!(
      interpret("SolveAlways[a*x^2 + b*x*y + c*y^2 == 0, {x, y}]").unwrap(),
      "{{a -> 0, b -> 0, c -> 0}}"
    );
  }
}

mod factor_terms {
  use super::*;

  // A radical of a number ranks like a variable for the content's sign.
  #[test]
  fn numeric_radical_leads_the_sign() {
    for (code, expected) in [
      ("FactorTerms[-2 + 4 Sqrt[2]]", "2*(-1 + 2*Sqrt[2])"),
      ("FactorTerms[2 - 4 Sqrt[2]]", "-2*(-1 + 2*Sqrt[2])"),
      (
        "FactorTerms[-2 + 4 Sqrt[2] - 6 Sqrt[3]]",
        "2*(-1 + 2*Sqrt[2] - 3*Sqrt[3])",
      ),
      ("FactorTerms[-2 + 4 2^(1/3)]", "2*(-1 + 2*2^(1/3))"),
      (
        "FactorTerms[-4 Sqrt[2] + 6 2^(1/3)]",
        "-2*(-3*2^(1/3) + 2*Sqrt[2])",
      ),
      (
        "FactorTerms[-4 Sqrt[2] + 6 Sqrt[3]]",
        "-2*(2*Sqrt[2] - 3*Sqrt[3])",
      ),
      ("Together[-2/3 + (4*Sqrt[2])/3]", "(2*(-1 + 2*Sqrt[2]))/3"),
      ("Together[-4/3 + (2*Sqrt[2])/3]", "(2*(-2 + Sqrt[2]))/3"),
      (
        "FactorTerms[2 Sqrt[3] - 4 3^(1/3)]",
        "2*(-2*3^(1/3) + Sqrt[3])",
      ),
      (
        "FactorTerms[2 Sqrt[3] - 4 2^(1/3)]",
        "-2*(2*2^(1/3) - Sqrt[3])",
      ),
      ("FactorTerms[-2 Sqrt[2] + 4 x]", "-2*(Sqrt[2] - 2*x)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // Radicands sharing a factor rank over their coprime basis: Sqrt[6] is
  // Sqrt[2] Sqrt[3], and a basis element that is itself a radicand comes
  // first. Coprime radicands rank by value.
  #[test]
  fn radicands_rank_over_their_coprime_basis() {
    for (code, expected) in [
      (
        "FactorTerms[2 Sqrt[3] - 4 Sqrt[6]]",
        "-2*(-Sqrt[3] + 2*Sqrt[6])",
      ),
      (
        "FactorTerms[2 Sqrt[2] - 4 Sqrt[6]]",
        "-2*(-Sqrt[2] + 2*Sqrt[6])",
      ),
      (
        "FactorTerms[6 Sqrt[3] - 2 Sqrt[21]]",
        "-2*(-3*Sqrt[3] + Sqrt[21])",
      ),
      (
        "FactorTerms[2 Sqrt[3] - 4 Sqrt[10]]",
        "2*(Sqrt[3] - 2*Sqrt[10])",
      ),
      (
        "FactorTerms[2 Sqrt[21] - 4 Sqrt[2]]",
        "-2*(2*Sqrt[2] - Sqrt[21])",
      ),
      (
        "FactorTerms[2 Sqrt[6] - 4 Sqrt[10]]",
        "2*(Sqrt[6] - 2*Sqrt[10])",
      ),
      (
        "FactorTerms[2 Sqrt[15] - 4 Sqrt[10]]",
        "-2*(2*Sqrt[10] - Sqrt[15])",
      ),
      (
        "FactorTerms[2 Sqrt[3] - 4 Sqrt[6] + 6 Sqrt[2]]",
        "-2*(-3*Sqrt[2] - Sqrt[3] + 2*Sqrt[6])",
      ),
      (
        "FactorTerms[2 6^(1/3) - 4 Sqrt[3]]",
        "-2*(2*Sqrt[3] - 6^(1/3))",
      ),
      (
        "FactorTerms[2 6^(1/3) - 4 3^(1/3)]",
        "2*(-2*3^(1/3) + 6^(1/3))",
      ),
      (
        "FactorTerms[2 Sqrt[6] - 4 2^(1/3)]",
        "2*(-2*2^(1/3) + Sqrt[6])",
      ),
      ("FactorTerms[28 - 12 Sqrt[5]]", "-4*(-7 + 3*Sqrt[5])"),
      (
        "Together[Sqrt[12] - 2*Sqrt[7/3]]",
        "(-2*(-3*Sqrt[3] + Sqrt[21]))/3",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // The divided terms are canonical products.
  #[test]
  fn primitive_terms_are_canonical_products() {
    assert_eq!(
      interpret("FactorTerms[2 Sqrt[2] x - 4 x^2]").unwrap(),
      "2*(Sqrt[2]*x - 2*x^2)"
    );
    assert_eq!(
      interpret("FactorTerms[2 Sqrt[2] x - 4 x^2] === 2*(Sqrt[2]*x - 2*x^2)")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn basic_integer_gcd() {
    assert_eq!(
      interpret("FactorTerms[3 + 6 x + 3 x^2]").unwrap(),
      "3*(1 + 2*x + x^2)"
    );
  }

  #[test]
  fn factor_from_all_terms() {
    assert_eq!(
      interpret("FactorTerms[6 x + 9 x^2]").unwrap(),
      "3*(2*x + 3*x^2)"
    );
  }

  #[test]
  fn simple_factoring() {
    assert_eq!(interpret("FactorTerms[5 + 10 x]").unwrap(), "5*(1 + 2*x)");
  }

  #[test]
  fn gcd_one_no_change() {
    assert_eq!(interpret("FactorTerms[x + x^2]").unwrap(), "x + x^2");
  }

  #[test]
  fn single_term() {
    assert_eq!(interpret("FactorTerms[7 x]").unwrap(), "7*x");
  }

  #[test]
  fn constant() {
    assert_eq!(interpret("FactorTerms[42]").unwrap(), "42");
  }

  #[test]
  fn zero() {
    assert_eq!(interpret("FactorTerms[0]").unwrap(), "0");
  }

  #[test]
  fn variable_only() {
    assert_eq!(interpret("FactorTerms[x]").unwrap(), "x");
  }

  #[test]
  fn negative_gcd() {
    assert_eq!(
      interpret("FactorTerms[-6*x - 9*x^2]").unwrap(),
      "-3*(2*x + 3*x^2)"
    );
  }

  #[test]
  fn negative_gcd_with_constant() {
    assert_eq!(interpret("FactorTerms[-3 - 6*x]").unwrap(), "-3*(1 + 2*x)");
  }

  #[test]
  fn symbolic_coefficients() {
    assert_eq!(
      interpret("FactorTerms[2 a + 4 b + 6 c]").unwrap(),
      "2*(a + 2*b + 3*c)"
    );
  }

  #[test]
  fn no_common_factor() {
    assert_eq!(interpret("FactorTerms[a + b]").unwrap(), "a + b");
  }

  #[test]
  fn rational_coefficients() {
    assert_eq!(
      interpret("FactorTerms[2/3 + (4/3)*x]").unwrap(),
      "(2*(1 + 2*x))/3"
    );
  }

  #[test]
  fn with_variable_argument() {
    assert_eq!(
      interpret("FactorTerms[3 + 3 a + 6 a x + 6 x + 12 a x^2 + 12 x^2, x]")
        .unwrap(),
      "3*(1 + a)*(1 + 2*x + 4*x^2)"
    );
  }

  #[test]
  fn threads_over_list() {
    assert_eq!(
      interpret("FactorTerms[{6 + 12 x, 4 + 8 x}]").unwrap(),
      "{6*(1 + 2*x), 4*(1 + 2*x)}"
    );
  }

  // The content carries the sign of the highest-degree coefficient
  // (wolframscript-verified).
  #[test]
  fn content_sign_from_highest_degree_term() {
    assert_eq!(
      interpret("FactorTerms[2 - 4 x - 4 x^2]").unwrap(),
      "-2*(-1 + 2*x + 2*x^2)"
    );
    assert_eq!(interpret("FactorTerms[-2 + 4 x]").unwrap(), "2*(-1 + 2*x)");
    assert_eq!(
      interpret("FactorTerms[2 - 4 x + 6 x^2 - 4 x^3]").unwrap(),
      "-2*(-1 + 2*x - 3*x^2 + 2*x^3)"
    );
  }

  #[test]
  fn content_sign_multivariate() {
    assert_eq!(
      interpret("FactorTerms[2 y - 4 x y - 4 x^2 y]").unwrap(),
      "-2*(-y + 2*x*y + 2*x^2*y)"
    );
    assert_eq!(
      interpret("FactorTerms[-4*y^2 + 4*x*y - 4*x^2]").unwrap(),
      "-4*(x^2 - x*y + y^2)"
    );
  }

  // A -1/d rational content folds its sign into the sum
  // (wolframscript-verified).
  #[test]
  fn unit_rational_content_folds_sign_into_sum() {
    assert_eq!(
      interpret("FactorTerms[x/2 - x^2/2]").unwrap(),
      "(x - x^2)/2"
    );
    assert_eq!(
      interpret("FactorTerms[1/2 - x^2/2]").unwrap(),
      "(1 - x^2)/2"
    );
  }

  #[test]
  fn negative_rational_content() {
    assert_eq!(
      interpret("FactorTerms[3/2 - (3 x)/2]").unwrap(),
      "(-3*(-1 + x))/2"
    );
  }

  // The sign comes from the highest TOTAL-degree term (Sin[x] counts like
  // a variable); among equal-degree maxima the first in canonical order
  // wins (wolframscript-verified).
  #[test]
  fn content_sign_total_degree_and_ties() {
    assert_eq!(
      interpret("FactorTerms[2 - 2 Sin[theta]]").unwrap(),
      "-2*(-1 + Sin[theta])"
    );
    assert_eq!(
      interpret("FactorTerms[2 Sin[x] - 4 Sin[y]]").unwrap(),
      "2*(Sin[x] - 2*Sin[y])"
    );
    assert_eq!(
      interpret("FactorTerms[-2 Sin[x] + 4 Sin[y]]").unwrap(),
      "-2*(Sin[x] - 2*Sin[y])"
    );
    assert_eq!(interpret("FactorTerms[2 x - 4 y]").unwrap(), "2*(x - 2*y)");
    assert_eq!(
      interpret("FactorTerms[2 x y - 4 x]").unwrap(),
      "2*(-2*x + x*y)"
    );
    assert_eq!(
      interpret("FactorTerms[2 - 4 Sin[theta]^2]").unwrap(),
      "-2*(-1 + 2*Sin[theta]^2)"
    );
    assert_eq!(
      interpret("FactorTerms[2 a^2 - 2 a^2 Sin[theta]]").unwrap(),
      "-2*(-a^2 + a^2*Sin[theta])"
    );
  }
}

mod cyclotomic {
  use super::*;

  #[test]
  fn phi_1() {
    assert_eq!(interpret("Cyclotomic[1, x]").unwrap(), "-1 + x");
  }

  #[test]
  fn phi_2() {
    assert_eq!(interpret("Cyclotomic[2, x]").unwrap(), "1 + x");
  }

  #[test]
  fn phi_3() {
    assert_eq!(interpret("Cyclotomic[3, x]").unwrap(), "1 + x + x^2");
  }

  #[test]
  fn phi_4() {
    assert_eq!(interpret("Cyclotomic[4, x]").unwrap(), "1 + x^2");
  }

  #[test]
  fn phi_5() {
    assert_eq!(
      interpret("Cyclotomic[5, x]").unwrap(),
      "1 + x + x^2 + x^3 + x^4"
    );
  }

  #[test]
  fn phi_6() {
    assert_eq!(interpret("Cyclotomic[6, x]").unwrap(), "1 - x + x^2");
  }

  #[test]
  fn phi_8() {
    assert_eq!(interpret("Cyclotomic[8, x]").unwrap(), "1 + x^4");
  }

  #[test]
  fn phi_12() {
    assert_eq!(interpret("Cyclotomic[12, x]").unwrap(), "1 - x^2 + x^4");
  }

  #[test]
  fn phi_0() {
    assert_eq!(interpret("Cyclotomic[0, x]").unwrap(), "1");
  }

  #[test]
  fn numeric_evaluation() {
    assert_eq!(interpret("Cyclotomic[1, 3]").unwrap(), "2");
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[Cyclotomic]").unwrap(),
      "{Listable, Protected}"
    );
  }
}

mod expand_numerator {
  use super::*;

  #[test]
  fn basic_square() {
    assert_eq!(
      interpret("ExpandNumerator[(1 + x)^2/(1 + y)^2]").unwrap(),
      "(1 + 2*x + x^2)/(1 + y)^2"
    );
  }

  #[test]
  fn cubic_numerator() {
    assert_eq!(
      interpret("ExpandNumerator[(a + b)^3/(c + d)]").unwrap(),
      "(a^3 + 3*a^2*b + 3*a*b^2 + b^3)/(c + d)"
    );
  }

  #[test]
  fn no_fraction() {
    assert_eq!(interpret("ExpandNumerator[x + 1]").unwrap(), "1 + x");
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[ExpandNumerator]").unwrap(),
      "{Protected}"
    );
  }
}

mod expand_denominator {
  use super::*;

  #[test]
  fn basic_square() {
    assert_eq!(
      interpret("ExpandDenominator[(1 + x)^2/(1 + y)^2]").unwrap(),
      "(1 + x)^2/(1 + 2*y + y^2)"
    );
  }

  #[test]
  fn cubic_denominator() {
    assert_eq!(
      interpret("ExpandDenominator[(a + b)/(c + d)^3]").unwrap(),
      "(a + b)/(c^3 + 3*c^2*d + 3*c*d^2 + d^3)"
    );
  }

  #[test]
  fn no_denominator() {
    assert_eq!(interpret("ExpandDenominator[x + 1]").unwrap(), "1 + x");
  }

  #[test]
  fn simple_fraction() {
    assert_eq!(
      interpret("ExpandDenominator[x/(y+z)]").unwrap(),
      "x/(y + z)"
    );
  }

  #[test]
  fn sum_of_fractions() {
    assert_eq!(
      interpret("ExpandDenominator[a/(1+x)^2 + b/(1+y)^2]").unwrap(),
      "a/(1 + 2*x + x^2) + b/(1 + 2*y + y^2)"
    );
  }

  #[test]
  fn multi_factor_denominator() {
    // A denominator that's a product of two sums must be fully distributed,
    // not expanded factor-by-factor. Regression for mathics algebra.py:1288
    // (ExpandDenominator[(a+b)^2 / ((c+d)^2 (e+f))]).
    assert_eq!(
      interpret("ExpandDenominator[(a + b)^2 / ((c + d)^2 (e + f))]").unwrap(),
      "(a + b)^2/(c^2*e + 2*c*d*e + d^2*e + c^2*f + 2*c*d*f + d^2*f)"
    );
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[ExpandDenominator]").unwrap(),
      "{Protected}"
    );
  }
}

mod power_expand {
  use super::*;

  #[test]
  fn product_power() {
    assert_eq!(interpret("PowerExpand[(a*b)^s]").unwrap(), "a^s*b^s");
  }

  #[test]
  fn product_power_three_factors() {
    assert_eq!(interpret("PowerExpand[(a*b*c)^s]").unwrap(), "a^s*b^s*c^s");
  }

  #[test]
  fn nested_power() {
    assert_eq!(interpret("PowerExpand[(a^r)^s]").unwrap(), "a^(r*s)");
  }

  #[test]
  fn quotient_power() {
    assert_eq!(interpret("PowerExpand[(x/y)^n]").unwrap(), "x^n/y^n");
  }

  #[test]
  fn integer_exponent() {
    assert_eq!(interpret("PowerExpand[(x*y)^2]").unwrap(), "x^2*y^2");
  }

  #[test]
  fn numeric_factor_power() {
    assert_eq!(interpret("PowerExpand[(2*x)^n]").unwrap(), "2^n*x^n");
  }

  #[test]
  fn compound_powers_in_product() {
    assert_eq!(
      interpret("PowerExpand[(x^a*y^b)^c]").unwrap(),
      "x^(a*c)*y^(b*c)"
    );
  }

  #[test]
  fn sqrt_product() {
    assert_eq!(
      interpret("PowerExpand[Sqrt[a*b]]").unwrap(),
      "Sqrt[a]*Sqrt[b]"
    );
  }

  #[test]
  fn sqrt_power_product() {
    assert_eq!(interpret("PowerExpand[Sqrt[x^2*y^4]]").unwrap(), "x*y^2");
  }

  #[test]
  fn sqrt_squared() {
    assert_eq!(interpret("PowerExpand[Sqrt[x^2]]").unwrap(), "x");
  }

  #[test]
  fn fractional_power() {
    assert_eq!(interpret("PowerExpand[(x^2)^(1/3)]").unwrap(), "x^(2/3)");
  }

  #[test]
  fn sqrt_three_factors() {
    assert_eq!(
      interpret("PowerExpand[(a*b*c)^(1/2)]").unwrap(),
      "Sqrt[a]*Sqrt[b]*Sqrt[c]"
    );
  }

  #[test]
  fn half_power_compound() {
    assert_eq!(
      interpret("PowerExpand[(x^2*y^3)^(1/2)]").unwrap(),
      "x*y^(3/2)"
    );
  }

  #[test]
  fn log_product() {
    assert_eq!(
      interpret("PowerExpand[Log[a*b]]").unwrap(),
      "Log[a] + Log[b]"
    );
  }

  #[test]
  fn log_product_three() {
    assert_eq!(
      interpret("PowerExpand[Log[a*b*c]]").unwrap(),
      "Log[a] + Log[b] + Log[c]"
    );
  }

  #[test]
  fn log_power() {
    assert_eq!(interpret("PowerExpand[Log[a^b]]").unwrap(), "b*Log[a]");
  }

  #[test]
  fn log_quotient() {
    assert_eq!(
      interpret("PowerExpand[Log[a/b]]").unwrap(),
      "Log[a] - Log[b]"
    );
  }

  #[test]
  fn log_sqrt() {
    assert_eq!(interpret("PowerExpand[Log[Sqrt[x]]]").unwrap(), "Log[x]/2");
  }

  #[test]
  fn log_e_power() {
    assert_eq!(interpret("PowerExpand[Log[E^x]]").unwrap(), "x");
  }

  #[test]
  fn log_compound_product_powers() {
    assert_eq!(
      interpret("PowerExpand[Log[x^2*y^3]]").unwrap(),
      "2*Log[x] + 3*Log[y]"
    );
  }

  #[test]
  fn log_symbolic_powers() {
    assert_eq!(
      interpret("PowerExpand[Log[x^a*y^b*z^c]]").unwrap(),
      "a*Log[x] + b*Log[y] + c*Log[z]"
    );
  }

  #[test]
  fn exp_log_identity() {
    assert_eq!(interpret("PowerExpand[Exp[x*Log[y]]]").unwrap(), "y^x");
  }

  #[test]
  fn sum_passthrough() {
    assert_eq!(interpret("PowerExpand[(a+b)^n]").unwrap(), "(a + b)^n");
  }

  #[test]
  fn log_sum_passthrough() {
    assert_eq!(interpret("PowerExpand[Log[a+b]]").unwrap(), "Log[a + b]");
  }

  #[test]
  fn atom_passthrough() {
    assert_eq!(interpret("PowerExpand[x]").unwrap(), "x");
    assert_eq!(interpret("PowerExpand[5]").unwrap(), "5");
  }

  #[test]
  fn additive_passthrough() {
    assert_eq!(interpret("PowerExpand[x+y]").unwrap(), "x + y");
  }

  #[test]
  fn thread_over_list() {
    assert_eq!(
      interpret("PowerExpand[{(a*b)^s, Log[a*b], Sqrt[x*y]}]").unwrap(),
      "{a^s*b^s, Log[a] + Log[b], Sqrt[x]*Sqrt[y]}"
    );
  }

  #[test]
  fn nested_in_function() {
    assert_eq!(
      interpret("PowerExpand[Sin[(a*b)^s]]").unwrap(),
      "Sin[a^s*b^s]"
    );
  }

  #[test]
  fn sum_of_powers() {
    assert_eq!(
      interpret("PowerExpand[(x+y)^n + (a*b)^s]").unwrap(),
      "a^s*b^s + (x + y)^n"
    );
  }

  #[test]
  fn with_assumptions() {
    // Second argument (Assumptions) is accepted
    assert_eq!(
      interpret("PowerExpand[(a*b)^s, Assumptions -> a > 0]").unwrap(),
      "a^s*b^s"
    );
  }
}

mod resultant {
  use super::*;

  #[test]
  fn basic_integer() {
    assert_eq!(interpret("Resultant[x^2 + 1, x^3 - 1, x]").unwrap(), "2");
  }

  #[test]
  fn common_root() {
    // x^2 - 1 and x^3 - 1 share x=1 as a root
    assert_eq!(interpret("Resultant[x^2 - 1, x^3 - 1, x]").unwrap(), "0");
  }

  #[test]
  fn linear_polynomials() {
    assert_eq!(interpret("Resultant[2*x + 3, 4*x - 1, x]").unwrap(), "-14");
  }

  #[test]
  fn symbolic_linear() {
    assert_eq!(
      interpret("Resultant[a*x + b, c*x + d, x]").unwrap(),
      "-(b*c) + a*d"
    );
  }

  #[test]
  fn symbolic_quadratic_expanded() {
    assert_eq!(
      interpret("Expand[Resultant[x^2 + a*x + b, x^2 + c*x + d, x]]").unwrap(),
      "b^2 - a*b*c + b*c^2 + a^2*d - 2*b*d - a*c*d + d^2"
    );
  }

  #[test]
  fn quadratic_common_root() {
    // x^2 - 5x + 6 = (x-2)(x-3), x^2 - 3x + 2 = (x-1)(x-2), share x=2
    assert_eq!(
      interpret("Resultant[x^2 - 5*x + 6, x^2 - 3*x + 2, x]").unwrap(),
      "0"
    );
  }

  #[test]
  fn zero_polynomial() {
    assert_eq!(interpret("Resultant[x, x^2, x]").unwrap(), "0");
  }

  #[test]
  fn constant_and_polynomial() {
    assert_eq!(interpret("Resultant[3, x + 1, x]").unwrap(), "3");
  }

  #[test]
  fn symbolic_stays_unevaluated() {
    assert_eq!(interpret("Resultant[f, g, x]").unwrap(), "1");
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[Resultant]").unwrap(),
      "{Listable, Protected}"
    );
  }

  // A Modulus option reduces the resultant's coefficients modulo p.
  #[test]
  fn modulus_option() {
    // Res(x^2-1, x-1) = 0, reduced mod 2.
    assert_eq!(
      interpret("Resultant[x^2 - 1, x - 1, x, Modulus -> 2]").unwrap(),
      "0"
    );
    // Res(x^2+1, x+1) = 2, mod 5 stays 2.
    assert_eq!(
      interpret("Resultant[x^2 + 1, x + 1, x, Modulus -> 5]").unwrap(),
      "2"
    );
    // Symbolic coefficients: Res(x^2+a, x+b) = a + b^2 (mod 3).
    assert_eq!(
      interpret("Resultant[x^2 + a, x + b, x, Modulus -> 3]").unwrap(),
      "a + b^2"
    );
    // A leading coefficient divisible by p: Res over Z is 3, reduced to 1.
    assert_eq!(
      interpret("Resultant[2x^2 + 1, x + 1, x, Modulus -> 2]").unwrap(),
      "1"
    );
  }
}

mod discriminant {
  use super::*;

  // The Modulus option reduces the discriminant's coefficients modulo p.
  #[test]
  fn modulus_option() {
    // Disc(x^2+b x+c) = b^2 - 4c == b^2 over GF(2).
    assert_eq!(
      interpret("Discriminant[x^2 + b x + c, x, Modulus -> 2]").unwrap(),
      "b^2"
    );
    // Disc(x^3+p x+q) = -4 p^3 - 27 q^2 == 2 p^3 over GF(3).
    assert_eq!(
      interpret("Discriminant[x^3 + p x + q, x, Modulus -> 3]").unwrap(),
      "2*p^3"
    );
    // Disc(a x^2+b x+c) = b^2 - 4 a c == b^2 + 2 a c over GF(3).
    assert_eq!(
      interpret("Discriminant[a x^2 + b x + c, x, Modulus -> 3]").unwrap(),
      "b^2 + 2*a*c"
    );
    // The unmodulated discriminant is unchanged.
    assert_eq!(
      interpret("Discriminant[x^2 + b x + c, x]").unwrap(),
      "b^2 - 4*c"
    );
  }
}

mod factor_square_free {
  use super::*;

  #[test]
  fn monomial_content_controls_multivariate_factor_signs() {
    for (polynomial, expected) in [
      ("y(3-2x^2+x y)", "y*(3 - 2*x^2 + x*y)"),
      ("y(-3+2x^2-x y)", "-(y*(3 - 2*x^2 + x*y))"),
      ("x(3-2x^2+x y)", "-(x*(-3 + 2*x^2 - x*y))"),
      ("y(3-2x^3+x y)", "y*(3 - 2*x^3 + x*y)"),
      ("x*y(3-2x^2+x y)", "-(x*y*(-3 + 2*x^2 - x*y))"),
      ("y*z(3-2x^2+x y)", "y*(3 - 2*x^2 + x*y)*z"),
      ("y(3-2x^2)^2", "(-3 + 2*x^2)^2*y"),
    ] {
      for code in [
        format!("FactorSquareFree[{polynomial}]"),
        format!("FactorSquareFree[Expand[{polynomial}]]"),
      ] {
        assert_eq!(interpret(&code).unwrap(), expected, "{code}");
      }
    }
  }

  // Factors of an explicit product that share a gcd are refined into
  // coprime ones, so the result is square-free.
  #[test]
  fn refines_non_coprime_product_factors() {
    assert_eq!(
      interpret("FactorSquareFree[(x^2 - 1) (x + 1)]").unwrap(),
      "(-1 + x)*(1 + x)^2"
    );
    assert_eq!(
      interpret("FactorSquareFree[(x^2 - 4) (x^2 + 4 x + 4) (x + 7)]").unwrap(),
      "(-2 + x)*(2 + x)^3*(7 + x)"
    );
    assert_eq!(
      interpret("FactorSquareFree[(x^3 - x) (x^2 - 1)]").unwrap(),
      "x*(-1 + x^2)^2"
    );
  }

  // A monomial against a power of a sum takes the evaluator's Times order.
  #[test]
  fn monomial_vs_power_of_sum_order() {
    assert_eq!(
      interpret("FactorSquareFree[8 x^5 (x + 1)^3 (x - 2)^2]").unwrap(),
      "8*(-2 + x)^2*x^5*(1 + x)^3"
    );
    assert_eq!(
      interpret("FactorSquareFree[x^2 (x - 2)^2 (x + 1)]").unwrap(),
      "(-2 + x)^2*x^2*(1 + x)"
    );
  }

  #[test]
  fn basic_repeated_factor() {
    assert_eq!(
      interpret("FactorSquareFree[x^5 - x^4 - x + 1]").unwrap(),
      "(-1 + x)^2*(1 + x + x^2 + x^3)"
    );
  }

  #[test]
  fn with_x_factor() {
    assert_eq!(
      interpret("FactorSquareFree[x^4 - 2*x^3 + x^2]").unwrap(),
      "(-1 + x)^2*x^2"
    );
  }

  #[test]
  fn with_integer_content() {
    assert_eq!(
      interpret("FactorSquareFree[12*x^3 + 36*x^2 + 36*x + 12]").unwrap(),
      "12*(1 + x)^3"
    );
  }

  #[test]
  fn square_free_unchanged() {
    assert_eq!(interpret("FactorSquareFree[x^6 - 1]").unwrap(), "-1 + x^6");
  }

  // Sum factors sort by degree, then leading coefficient, then termwise on
  // the nonzero (degree, coefficient) terms ascending — zero coefficients
  // are skipped (differential-fuzzer regression, seed 1783672988021454491;
  // all wolframscript-verified).
  #[test]
  fn factor_order_matches_wolframscript() {
    assert_eq!(
      interpret("FactorSquareFree[(2 - 4 x^2 + x^3)(-2 + x^3)]").unwrap(),
      "(-2 + x^3)*(2 - 4*x^2 + x^3)"
    );
    assert_eq!(
      interpret("FactorSquareFree[(1 - x^2 + x^3)(1 + x + x^3)]").unwrap(),
      "(1 + x + x^3)*(1 - x^2 + x^3)"
    );
    assert_eq!(
      interpret(
        "FactorSquareFree[(2 - 5 x + 2 x^2 + x^3)(-5 - x + 5 x^2 + 5 x^3)]"
      )
      .unwrap(),
      "(2 - 5*x + 2*x^2 + x^3)*(-5 - x + 5*x^2 + 5*x^3)"
    );
    assert_eq!(
      interpret("FactorSquareFree[(-2 + x^4)(2 + x^2)]").unwrap(),
      "(2 + x^2)*(-2 + x^4)"
    );
  }

  // A monomial factor takes its canonical position before the sum, and the
  // extracted -1 stays outside the product (differential-fuzzer regression,
  // seed 424242; wolframscript-verified).
  #[test]
  fn multivariate_monomial_before_sum() {
    assert_eq!(
      interpret("InputForm[FactorSquareFree[5 y - 3 x y^2]]").unwrap(),
      "InputForm[-(y*(-5 + 3*x*y))]"
    );
    assert_eq!(
      interpret("InputForm[FactorSquareFree[5 x - 3 x^2]]").unwrap(),
      "InputForm[-(x*(-5 + 3*x))]"
    );
    assert_eq!(
      interpret("InputForm[Factor[5 y - 3 x y]]").unwrap(),
      "InputForm[-((-5 + 3*x)*y)]"
    );
    assert_eq!(
      interpret("InputForm[Factor[5 x y - 3 x^2 y^2]]").unwrap(),
      "InputForm[-(x*y*(-5 + 3*x*y))]"
    );
    // The homogeneous-binomial fast path extracts the sign the same way.
    assert_eq!(
      interpret("InputForm[Factor[-x^2 + y^2]]").unwrap(),
      "InputForm[-((x - y)*(x + y))]"
    );
    assert_eq!(
      interpret("InputForm[Factor[x^2 - y^2]]").unwrap(),
      "InputForm[(x - y)*(x + y)]"
    );
  }

  // Regression: negative integer content stays a standalone `-4` factor
  // (matching wolframscript), not `-(4*(...))` or `4*(-...)`.
  #[test]
  fn negative_integer_content_keeps_sign() {
    assert_eq!(
      interpret("FactorSquareFree[-4*y^2 + 4*x*y - 4*x^2]").unwrap(),
      "-4*(x^2 - x*y + y^2)"
    );
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[FactorSquareFree]").unwrap(),
      "{Listable, Protected}"
    );
  }

  // Multivariate square-free factorization: repeated factors split out,
  // square-free polynomials stay expanded (wolframscript-verified).
  #[test]
  fn multivariate_perfect_square() {
    assert_eq!(
      interpret("FactorSquareFree[a^2 + 2 a b + b^2]").unwrap(),
      "(a + b)^2"
    );
    assert_eq!(
      interpret("FactorSquareFree[-a^2 - 2 a b - b^2]").unwrap(),
      "-(a + b)^2"
    );
    assert_eq!(
      interpret("FactorSquareFree[2 a^2 + 4 a b + 2 b^2]").unwrap(),
      "2*(a + b)^2"
    );
    assert_eq!(
      interpret("FactorSquareFree[x^2 y + 2 x y + y]").unwrap(),
      "(1 + x)^2*y"
    );
  }

  #[test]
  fn multivariate_square_free_unchanged() {
    assert_eq!(
      interpret("FactorSquareFree[a^2 + 3 a b + 2 b^2]").unwrap(),
      "a^2 + 3*a*b + 2*b^2"
    );
  }

  // Monomial and sign content is pulled out even when nothing repeats
  // (wolframscript-verified; found by the differential fuzzer, seed
  // 90260727) — only coprime SUM factors stay unsplit.
  #[test]
  fn multivariate_monomial_content_extracted() {
    assert_eq!(
      interpret("FactorSquareFree[x^2 + 2 x y^2]").unwrap(),
      "x*(x + 2*y^2)"
    );
    assert_eq!(
      interpret("FactorSquareFree[-x^2 - x y]").unwrap(),
      "-(x*(x + y))"
    );
    assert_eq!(
      interpret("FactorSquareFree[2 x^2 + 4 x y]").unwrap(),
      "2*x*(x + 2*y)"
    );
    assert_eq!(
      interpret("FactorSquareFree[-x^2 y + 3 x^2 y^2 - 2 x y^2]").unwrap(),
      "x*y*(-x - 2*y + 3*x*y)"
    );
  }

  #[test]
  fn keeps_square_free_base_whole() {
    // (-1+x^2)^2, not (-1+x)^2*(1+x)^2.
    assert_eq!(
      interpret("FactorSquareFree[x^4 - 2 x^2 + 1]").unwrap(),
      "(-1 + x^2)^2"
    );
  }

  // Explicit products factor square-free per factor and keep the
  // structure unexpanded (wolframscript-verified; found by the
  // differential fuzzer, seed 7726070).
  #[test]
  fn product_keeps_factor_structure() {
    assert_eq!(
      interpret("FactorSquareFree[(-4 - 5 x)*(-2 - 4 x - 5 x^2)]").unwrap(),
      "(4 + 5*x)*(2 + 4*x + 5*x^2)"
    );
    assert_eq!(
      interpret("FactorSquareFree[(2 + 2 x - 2 x^2)*(-2 + 2 x)]").unwrap(),
      "-4*(-1 + x)*(-1 - x + x^2)"
    );
    assert_eq!(
      interpret("FactorSquareFree[(2 x - 2)*(3 x + 6)]").unwrap(),
      "6*(-1 + x)*(2 + x)"
    );
    assert_eq!(
      interpret("FactorSquareFree[3 (2 x - 2)]").unwrap(),
      "6*(-1 + x)"
    );
  }

  #[test]
  fn product_merges_repeated_factors() {
    assert_eq!(
      interpret("FactorSquareFree[(x - 1)*(x - 1)]").unwrap(),
      "(-1 + x)^2"
    );
    assert_eq!(
      interpret("FactorSquareFree[(x - 1)*(1 - x)]").unwrap(),
      "-(-1 + x)^2"
    );
    assert_eq!(
      interpret("FactorSquareFree[(x + 1)*(x - 1)*(x + 1)]").unwrap(),
      "(-1 + x)*(1 + x)^2"
    );
    assert_eq!(
      interpret("FactorSquareFree[(x - 1)^2 (x + 1)^2]").unwrap(),
      "(-1 + x)^2*(1 + x)^2"
    );
  }

  #[test]
  fn product_factors_each_factor_square_free() {
    assert_eq!(
      interpret("FactorSquareFree[(x^2 - 2 x + 1)*(x + 1)]").unwrap(),
      "(-1 + x)^2*(1 + x)"
    );
    // Powers of a non-square-free base multiply exponents; a square-free
    // base stays whole.
    assert_eq!(
      interpret("FactorSquareFree[(x^2 - 2 x + 1)^2]").unwrap(),
      "(-1 + x)^4"
    );
    assert_eq!(
      interpret("FactorSquareFree[(x^2 - 1)^2]").unwrap(),
      "(-1 + x^2)^2"
    );
  }

  #[test]
  fn product_factor_ordering() {
    // Equal-degree sums order by leading coefficient (1 before 5),
    // independent of input order.
    assert_eq!(
      interpret(
        "FactorSquareFree[(5 + x - 5 x^2 - 5 x^3)*(-2 + 5 x - 2 x^2 - x^3)]"
      )
      .unwrap(),
      "(2 - 5*x + 2*x^2 + x^3)*(-5 - x + 5*x^2 + 5*x^3)"
    );
    assert_eq!(
      interpret(
        "FactorSquareFree[(-2 + 5 x - 2 x^2 - x^3)*(5 + x - 5 x^2 - 5 x^3)]"
      )
      .unwrap(),
      "(2 - 5*x + 2*x^2 + x^3)*(-5 - x + 5*x^2 + 5*x^3)"
    );
    // Monomials and non-polynomial factors place per wolframscript.
    assert_eq!(
      interpret("FactorSquareFree[x^2 (x - 1)]").unwrap(),
      "(-1 + x)*x^2"
    );
    assert_eq!(
      interpret("FactorSquareFree[Sin[x]*(x^2 - 2 x + 1)]").unwrap(),
      "(-1 + x)^2*Sin[x]"
    );
  }

  // Unit-content square-free sums stay untouched; a -1 content wraps the
  // whole product (wolframscript-verified).
  #[test]
  fn unit_content_conventions() {
    assert_eq!(interpret("FactorSquareFree[1 - x]").unwrap(), "1 - x");
    assert_eq!(
      interpret("FactorSquareFree[-x^3 - x^2]").unwrap(),
      "-(x^2*(1 + x))"
    );
    assert_eq!(
      interpret("FactorSquareFree[-x^2 + 2 x - 1]").unwrap(),
      "-(-1 + x)^2"
    );
  }
}

mod factor_terms_list {
  use super::*;

  #[test]
  fn common_integer_factor() {
    assert_eq!(
      interpret("FactorTermsList[6*x^2 - 12*x + 6]").unwrap(),
      "{6, 1 - 2*x + x^2}"
    );
  }

  #[test]
  fn no_common_factor() {
    assert_eq!(
      interpret("FactorTermsList[x^2 + 2*x + 1]").unwrap(),
      "{1, 1 + 2*x + x^2}"
    );
  }

  #[test]
  fn negative_leading() {
    assert_eq!(
      interpret("FactorTermsList[-3*x^2 + 6*x - 9]").unwrap(),
      "{-3, 3 - 2*x + x^2}"
    );
  }

  #[test]
  fn constant_input() {
    assert_eq!(interpret("FactorTermsList[5]").unwrap(), "{5, 1}");
  }

  #[test]
  fn no_numeric_content() {
    assert_eq!(
      interpret("FactorTermsList[x^3 + x]").unwrap(),
      "{1, x + x^3}"
    );
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[FactorTermsList]").unwrap(),
      "{Protected}"
    );
  }

  // Two-arg form always returns a 3-element list {numeric_content,
  // non-var-part, var-part}, even when the polynomial coefficients aren't
  // integers (regression for mathics Factor doctest).
  #[test]
  fn two_arg_symbol_independent_of_var() {
    assert_eq!(interpret("FactorTermsList[f, x]").unwrap(), "{1, f, 1}");
  }

  #[test]
  fn two_arg_scaled_symbol_independent_of_var() {
    assert_eq!(interpret("FactorTermsList[3*f, x]").unwrap(), "{3, f, 1}");
  }

  #[test]
  fn two_arg_var_independent_pure_number() {
    // Pure numeric inputs still collapse to the 2-element form.
    assert_eq!(interpret("FactorTermsList[4, x]").unwrap(), "{4, 1}");
  }

  // Rational content, signed by the highest-degree coefficient
  // (wolframscript-verified).
  #[test]
  fn rational_content() {
    assert_eq!(
      interpret("FactorTermsList[x/2 - x^2/2]").unwrap(),
      "{-1/2, -x + x^2}"
    );
    assert_eq!(
      interpret("FactorTermsList[3/2 - (3 x)/2]").unwrap(),
      "{-3/2, -1 + x}"
    );
    assert_eq!(
      interpret("FactorTermsList[1/2 - x^2/2]").unwrap(),
      "{-1/2, -1 + x^2}"
    );
  }

  #[test]
  fn rational_content_two_arg() {
    assert_eq!(
      interpret("FactorTermsList[x/2 - x^2/2, x]").unwrap(),
      "{-1/2, 1, -x + x^2}"
    );
  }

  #[test]
  fn negative_unit_content() {
    assert_eq!(
      interpret("FactorTermsList[x - x^2]").unwrap(),
      "{-1, -x + x^2}"
    );
  }

  #[test]
  fn two_arg_var_part_stays_expanded() {
    assert_eq!(
      interpret("FactorTermsList[3*(-1 + 2 x)^2*(-1 + y), x]").unwrap(),
      "{3, -1 + y, 1 - 4*x + 4*x^2}"
    );
  }
}

mod refine {
  use super::*;

  #[test]
  fn sqrt_x_squared_positive() {
    assert_eq!(interpret("Refine[Sqrt[x^2], x > 0]").unwrap(), "x");
  }

  // Max/Min collapse when the assumption orders their arguments.
  #[test]
  fn max_min_ordered() {
    assert_eq!(interpret("Refine[Max[a, b], a > b]").unwrap(), "a");
    assert_eq!(interpret("Refine[Max[a, b], a < b]").unwrap(), "b");
    assert_eq!(interpret("Refine[Max[a, b], a >= b]").unwrap(), "a");
    assert_eq!(interpret("Refine[Min[a, b], a < b]").unwrap(), "a");
    assert_eq!(interpret("Refine[Min[a, b], a > b]").unwrap(), "b");
    // Reversed assumption order is handled symmetrically.
    assert_eq!(interpret("Refine[Max[a, b], b < a]").unwrap(), "a");
    // Simplify accepts assumptions the same way.
    assert_eq!(interpret("Simplify[Max[a, b], a > b]").unwrap(), "a");
    // x > 0 orders Max[x, 0] (which canonicalizes to Max[0, x]).
    assert_eq!(interpret("Refine[Max[x, 0], x > 0]").unwrap(), "x");
    assert_eq!(interpret("Refine[Min[x, 0], x > 0]").unwrap(), "0");
    // No ordering known -> unchanged.
    assert_eq!(interpret("Refine[Max[a, b], a == b]").unwrap(), "Max[a, b]");
  }

  // A condition the assumption settles collapses the enclosing head, rather
  // than being left as Boole[True] / If[True, …]. Values verified against
  // wolframscript.
  #[test]
  fn boole_and_if_collapse() {
    assert_eq!(interpret("Refine[Boole[x > 0], x > 0]").unwrap(), "1");
    assert_eq!(interpret("Refine[Boole[x > 0], x < 0]").unwrap(), "0");
    assert_eq!(interpret("Simplify[Boole[x > 0], x > 0]").unwrap(), "1");
    assert_eq!(interpret("Refine[If[x > 0, a, b], x > 0]").unwrap(), "a");
    assert_eq!(interpret("Refine[If[x > 0, a, b], x < 0]").unwrap(), "b");
    // A stronger assumption still decides it.
    assert_eq!(interpret("Refine[If[x > 0, a, b], x > 1]").unwrap(), "a");
  }

  // Boolean combinations fold: settled parts drop out, and the whole
  // collapses when that settles it.
  #[test]
  fn boolean_combinations_fold() {
    assert_eq!(interpret("Refine[x > 0 && x < 1, x > 2]").unwrap(), "False");
    assert_eq!(interpret("Refine[x > 0 && x < 3, x > 2]").unwrap(), "x < 3");
    assert_eq!(interpret("Refine[x > 0 || x < 1, x > 2]").unwrap(), "True");
    assert_eq!(interpret("Refine[!(x < 1), x > 2]").unwrap(), "True");
    assert_eq!(
      interpret("Refine[Boole[x > 0 && x < 1], x > 2]").unwrap(),
      "0"
    );
  }

  // Step functions resolve once the assumption fixes the sign. The boundary
  // matters: UnitStep[0] is 1, Ramp[0] is 0, HeavisideTheta[0] is not fixed.
  #[test]
  fn step_functions_resolve_by_sign() {
    assert_eq!(interpret("Refine[UnitStep[x], x > 0]").unwrap(), "1");
    assert_eq!(interpret("Refine[UnitStep[x], x < 0]").unwrap(), "0");
    assert_eq!(interpret("Refine[UnitStep[x], x >= 0]").unwrap(), "1");
    // x <= 0 spans both sides of the step, so it stays.
    assert_eq!(
      interpret("Refine[UnitStep[x], x <= 0]").unwrap(),
      "UnitStep[x]"
    );

    assert_eq!(interpret("Refine[Ramp[x], x > 0]").unwrap(), "x");
    assert_eq!(interpret("Refine[Ramp[x], x >= 0]").unwrap(), "x");
    assert_eq!(interpret("Refine[Ramp[x], x < 0]").unwrap(), "0");
    assert_eq!(interpret("Refine[Ramp[x], x <= 0]").unwrap(), "0");

    assert_eq!(interpret("Refine[HeavisideTheta[x], x > 0]").unwrap(), "1");
    assert_eq!(interpret("Refine[HeavisideTheta[x], x < 0]").unwrap(), "0");
    // HeavisideTheta[0] is indeterminate, so x >= 0 settles nothing.
    assert_eq!(
      interpret("Refine[HeavisideTheta[x], x >= 0]").unwrap(),
      "HeavisideTheta[x]"
    );
  }

  // Clip is not refined by a sign assumption, matching wolframscript.
  #[test]
  fn clip_is_left_alone() {
    assert_eq!(
      interpret("Refine[Clip[x, {0, 1}], x > 2]").unwrap(),
      "Clip[x, {0, 1}]"
    );
  }

  // A finite factor with a known sign collapses `factor * Infinity` to the
  // correctly-signed infinity (matching wolframscript).
  #[test]
  fn signed_factor_times_infinity() {
    assert_eq!(interpret("Refine[a*Infinity, a > 0]").unwrap(), "Infinity");
    assert_eq!(interpret("Refine[a*Infinity, a < 0]").unwrap(), "-Infinity");
    assert_eq!(
      interpret("Refine[a*(-Infinity), a > 0]").unwrap(),
      "-Infinity"
    );
    assert_eq!(
      interpret("Refine[a*(-Infinity), a < 0]").unwrap(),
      "Infinity"
    );
    // A strict lower bound above zero is also positive.
    assert_eq!(interpret("Refine[a*Infinity, a > 5]").unwrap(), "Infinity");
    // A positive numeric coefficient does not change the sign.
    assert_eq!(
      interpret("Refine[2 a*Infinity, a > 0]").unwrap(),
      "Infinity"
    );
    // Product of two positive factors stays positive.
    assert_eq!(
      interpret("Refine[a b*Infinity, a > 0 && b > 0]").unwrap(),
      "Infinity"
    );
    // Simplify accepts the assumption the same way.
    assert_eq!(
      interpret("Simplify[a*Infinity, a > 0]").unwrap(),
      "Infinity"
    );
    // Assuming propagates the assumption to an inner Simplify.
    assert_eq!(
      interpret("Assuming[x > 0, Simplify[x*Infinity]]").unwrap(),
      "Infinity"
    );
    // `a >= 0` is not decidable (0 * Infinity is Indeterminate): unchanged.
    assert_eq!(
      interpret("Refine[a*Infinity, a >= 0]").unwrap(),
      "a*Infinity"
    );
  }

  #[test]
  fn sqrt_y_squared_positive() {
    assert_eq!(interpret("Refine[Sqrt[y^2], y > 0]").unwrap(), "y");
  }

  #[test]
  fn abs_x_positive() {
    assert_eq!(interpret("Refine[Abs[x], x > 0]").unwrap(), "x");
  }

  #[test]
  fn abs_y_positive() {
    assert_eq!(interpret("Refine[Abs[y], y > 0]").unwrap(), "y");
  }

  // Regression: assumption substitution left refined sums uncombined —
  // Floor[x] and Ceiling[x] both refine to x, giving `x + x` instead of the
  // combined `2*x`, and `2 Abs[x]` under x < 0 gave the malformed `2*-1*x`.
  #[test]
  fn refined_sum_combines_like_terms() {
    assert_eq!(
      interpret("Simplify[Floor[x] + Ceiling[x], Element[x, Integers]]")
        .unwrap(),
      "2*x"
    );
    assert_eq!(
      interpret("Simplify[2 Floor[x] + Ceiling[x], Element[x, Integers]]")
        .unwrap(),
      "3*x"
    );
    assert_eq!(
      interpret("Refine[Floor[x] + Ceiling[x], Element[x, Integers]]").unwrap(),
      "2*x"
    );
    // Numeric Times coefficient folds through the refined -x.
    assert_eq!(interpret("Refine[Abs[x] + Abs[x], x < 0]").unwrap(), "-2*x");
  }

  #[test]
  fn assumptions_option_form() {
    // Refine[expr, Assumptions -> cond] behaves like Refine[expr, cond].
    assert_eq!(
      interpret("Refine[Abs[x], Assumptions -> x > 0]").unwrap(),
      "x"
    );
    assert_eq!(
      interpret("Refine[Sqrt[x^2], Assumptions -> x > 0]").unwrap(),
      "x"
    );
    assert_eq!(
      interpret("Refine[Sign[x], Assumptions -> x > 0]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Refine[Floor[x], Assumptions -> Element[x, Integers]]")
        .unwrap(),
      "x"
    );
  }

  // 0^k resolves to 0 when the exponent is provably positive (Re[k] > 0).
  #[test]
  fn refine_zero_to_positive_power() {
    assert_eq!(interpret("Refine[0^k, k > 0]").unwrap(), "0");
    assert_eq!(interpret("Refine[0^(1 + n), n > 0]").unwrap(), "0");
    assert_eq!(interpret("Simplify[0^(1 + n), n > 0]").unwrap(), "0");
  }

  // Without a positivity guarantee the power stays unevaluated: `n > 0` does
  // not force `n - 1 > 0`, and with no assumption `0^(1 + n)` is undetermined.
  #[test]
  fn refine_zero_power_undetermined_stays() {
    assert_eq!(interpret("Refine[0^(1 + n)]").unwrap(), "0^(1 + n)");
    assert_eq!(interpret("Refine[0^(n - 1), n > 0]").unwrap(), "0^(-1 + n)");
  }

  #[test]
  fn sqrt_x_squared_no_assumption() {
    // Without assumptions, Sqrt[x^2] should stay as Sqrt[x^2]
    assert_eq!(interpret("Sqrt[x^2]").unwrap(), "Sqrt[x^2]");
  }

  #[test]
  fn sqrt_integer_squared() {
    // Sqrt[4] = 2, Sqrt[9] = 3 (exact integers, no assumptions needed)
    assert_eq!(interpret("Sqrt[4]").unwrap(), "2");
    assert_eq!(interpret("Sqrt[9]").unwrap(), "3");
  }

  #[test]
  fn sqrt_known_non_negative_squared() {
    // Sqrt[(positive_constant)^2] should simplify without Refine
    assert_eq!(interpret("Sqrt[Pi^2]").unwrap(), "Pi");
  }

  #[test]
  fn refine_nested_expression() {
    assert_eq!(
      interpret("Refine[Sqrt[x^2] + Sqrt[y^2], x > 0 && y > 0]").unwrap(),
      "x + y"
    );
  }

  #[test]
  fn refine_no_simplification_needed() {
    // Expression that doesn't benefit from assumptions
    assert_eq!(interpret("Refine[x + 1, x > 0]").unwrap(), "1 + x");
  }

  #[test]
  fn sqrt_x_squared_x_gt_positive() {
    // x > 2 implies x > 0, so Sqrt[x^2] → x
    assert_eq!(interpret("Refine[Sqrt[x^2], x > 2]").unwrap(), "x");
  }

  #[test]
  fn sqrt_x_squared_x_ge_positive() {
    // x >= 5 implies x > 0, so Sqrt[x^2] → x
    assert_eq!(interpret("Refine[Sqrt[x^2], x >= 5]").unwrap(), "x");
  }

  #[test]
  fn sqrt_x_squared_positive_lt_x() {
    // 3 < x implies x > 0, so Sqrt[x^2] → x
    assert_eq!(interpret("Refine[Sqrt[x^2], 3 < x]").unwrap(), "x");
  }

  #[test]
  fn sqrt_x_squared_positive_le_x() {
    // 1 <= x implies x > 0, so Sqrt[x^2] → x
    assert_eq!(interpret("Refine[Sqrt[x^2], 1 <= x]").unwrap(), "x");
  }

  #[test]
  fn abs_x_gt_positive() {
    // x > 7 implies x > 0, so Abs[x] → x
    assert_eq!(interpret("Refine[Abs[x], x > 7]").unwrap(), "x");
  }

  // --- Single argument ---

  #[test]
  fn single_arg_symbol() {
    assert_eq!(interpret("Refine[x]").unwrap(), "x");
  }

  #[test]
  fn single_arg_numeric() {
    assert_eq!(interpret("Refine[Abs[2]]").unwrap(), "2");
  }

  // --- Negative variable assumptions ---

  #[test]
  fn abs_x_negative() {
    assert_eq!(interpret("Refine[Abs[x], x < 0]").unwrap(), "-x");
  }

  #[test]
  fn sqrt_x_squared_negative() {
    assert_eq!(interpret("Refine[Sqrt[x^2], x < 0]").unwrap(), "-x");
  }

  // --- General (x^n)^(1/m) simplification ---

  #[test]
  fn cube_root_x_cubed_positive() {
    assert_eq!(interpret("Refine[(x^3)^(1/3), x >= 0]").unwrap(), "x");
  }

  #[test]
  fn fifth_root_x_fifth_positive() {
    assert_eq!(interpret("Refine[(x^5)^(1/5), x >= 0]").unwrap(), "x");
  }

  #[test]
  fn fourth_root_x_fourth_positive() {
    assert_eq!(interpret("Refine[(x^4)^(1/4), x >= 0]").unwrap(), "x");
  }

  #[test]
  fn fourth_root_x_fourth_negative() {
    // x^4 is always positive, (x^4)^(1/4) = |x| = -x when x < 0
    assert_eq!(interpret("Refine[(x^4)^(1/4), x < 0]").unwrap(), "-x");
  }

  #[test]
  fn sixth_power_cube_root_positive() {
    // (x^6)^(1/3) = x^2 when x >= 0
    assert_eq!(interpret("Refine[(x^6)^(1/3), x >= 0]").unwrap(), "x^2");
  }

  #[test]
  fn sixth_power_cube_root_negative() {
    // (x^6)^(1/3) = x^2 when x < 0 (x^6 always positive, result is |x|^2 = x^2)
    assert_eq!(interpret("Refine[(x^6)^(1/3), x < 0]").unwrap(), "x^2");
  }

  // --- Sign function ---

  #[test]
  fn sign_x_positive() {
    assert_eq!(interpret("Refine[Sign[x], x > 0]").unwrap(), "1");
  }

  #[test]
  fn sign_x_negative() {
    assert_eq!(interpret("Refine[Sign[x], x < 0]").unwrap(), "-1");
  }

  #[test]
  fn sign_x_gt_5() {
    // x > 5 implies positive
    assert_eq!(interpret("Refine[Sign[x], x > 5]").unwrap(), "1");
  }

  // --- Arg function ---

  #[test]
  fn arg_x_positive() {
    assert_eq!(interpret("Refine[Arg[x], x > 0]").unwrap(), "0");
  }

  #[test]
  fn arg_x_negative() {
    assert_eq!(interpret("Refine[Arg[x], x < 0]").unwrap(), "Pi");
  }

  // --- Re/Im with Element assumptions ---

  #[test]
  fn re_x_real() {
    assert_eq!(interpret("Refine[Re[x], Element[x, Reals]]").unwrap(), "x");
  }

  #[test]
  fn im_x_real() {
    assert_eq!(interpret("Refine[Im[x], Element[x, Reals]]").unwrap(), "0");
  }

  // --- Abs[u]^(even) → u^(even) for real u ---

  #[test]
  fn abs_squared_real() {
    assert_eq!(
      interpret("Refine[Abs[x]^2, Element[x, Reals]]").unwrap(),
      "x^2"
    );
    assert_eq!(
      interpret("Simplify[Abs[x]^2, Element[x, Reals]]").unwrap(),
      "x^2"
    );
  }

  #[test]
  fn abs_higher_even_power_real() {
    assert_eq!(
      interpret("Refine[Abs[x]^4, Element[x, Reals]]").unwrap(),
      "x^4"
    );
    assert_eq!(
      interpret("Refine[Abs[x]^6, Element[x, Reals]]").unwrap(),
      "x^6"
    );
  }

  // Odd powers of Abs stay, even with a real assumption.
  #[test]
  fn abs_odd_power_real_unchanged() {
    assert_eq!(
      interpret("Simplify[Abs[x]^3, Element[x, Reals]]").unwrap(),
      "Abs[x]^3"
    );
  }

  // The Abs argument may itself be a real expression.
  #[test]
  fn abs_squared_real_expression() {
    assert_eq!(
      interpret("Simplify[Abs[x + 1]^2, Element[x, Reals]]").unwrap(),
      "(1 + x)^2"
    );
    assert_eq!(
      interpret("Simplify[Abs[2 x]^2, Element[x, Reals]]").unwrap(),
      "4*x^2"
    );
  }

  // Without any real assumption the form is preserved (x may be complex).
  #[test]
  fn abs_squared_no_assumption_unchanged() {
    assert_eq!(interpret("Simplify[Abs[x]^2]").unwrap(), "Abs[x]^2");
  }

  // --- Floor/Ceiling with Element[x, Integers] ---

  #[test]
  fn floor_x_integer() {
    assert_eq!(
      interpret("Refine[Floor[x], Element[x, Integers]]").unwrap(),
      "x"
    );
  }

  #[test]
  fn ceiling_x_integer() {
    assert_eq!(
      interpret("Refine[Ceiling[x], Element[x, Integers]]").unwrap(),
      "x"
    );
  }

  // --- Inequality simplification under assumptions ---

  #[test]
  fn x_gt_0_given_x_gt_1() {
    assert_eq!(interpret("Refine[x > 0, x > 1]").unwrap(), "True");
  }

  #[test]
  fn x_lt_0_given_x_gt_1() {
    assert_eq!(interpret("Refine[x < 0, x > 1]").unwrap(), "False");
  }

  #[test]
  fn x_geq_0_given_x_gt_0() {
    assert_eq!(interpret("Refine[x >= 0, x > 0]").unwrap(), "True");
  }

  #[test]
  fn same_inequality() {
    assert_eq!(interpret("Refine[x > 0, x > 0]").unwrap(), "True");
  }

  // --- Compound assumptions ---

  #[test]
  fn abs_sum_compound() {
    assert_eq!(
      interpret("Refine[Abs[x] + Abs[y], x > 0 && y > 0]").unwrap(),
      "x + y"
    );
  }

  #[test]
  fn abs_product_positive() {
    assert_eq!(
      interpret("Refine[Abs[x*y], x > 0 && y > 0]").unwrap(),
      "x*y"
    );
  }

  // --- Positive var implied by Element and inequality ---

  #[test]
  fn abs_x_reals_nonneg() {
    assert_eq!(
      interpret("Refine[Abs[x], Element[x, Reals] && x >= 0]").unwrap(),
      "x"
    );
  }

  // --- Element with Alternatives pattern ---

  #[test]
  fn element_alternatives_reals() {
    assert_eq!(
      interpret("Refine[Re[a + b I], Element[a | b, Reals]]").unwrap(),
      "a"
    );
  }

  #[test]
  fn element_alternatives_integers() {
    assert_eq!(
      interpret("Refine[Floor[x], Element[x, Integers]]").unwrap(),
      "x"
    );
  }

  // --- Sqrt[x^2] with x ∈ Reals → Abs[x] ---

  #[test]
  fn sqrt_x_squared_real() {
    assert_eq!(
      interpret("Refine[Sqrt[x^2], Element[x, Reals]]").unwrap(),
      "Abs[x]"
    );
  }

  // --- Power rules ---

  #[test]
  fn power_of_power_bounded_exp() {
    assert_eq!(interpret("Refine[(a^b)^c, -1 < b < 1]").unwrap(), "a^(b*c)");
  }

  #[test]
  fn combine_power_product_positive_bases() {
    assert_eq!(
      interpret("Refine[a^p b^p, a > 0 && b > 0]").unwrap(),
      "(a*b)^p"
    );
  }

  // --- Log simplifications ---

  #[test]
  fn log_negative_var() {
    assert_eq!(
      interpret("Refine[Log[x], x < 0]").unwrap(),
      "I*Pi + Log[-x]"
    );
  }

  #[test]
  fn log_power_bounded_exp() {
    assert_eq!(
      interpret("Refine[Log[x^p], -1 < p < 1]").unwrap(),
      "p*Log[x]"
    );
  }

  // Log[E^y] -> y when y is known real (the exponent's principal log).
  #[test]
  fn log_exp_real_var() {
    assert_eq!(
      interpret("Refine[Log[E^x], Element[x, Reals]]").unwrap(),
      "x"
    );
  }

  #[test]
  fn log_exp_positive_var() {
    assert_eq!(interpret("Refine[Log[E^x], x > 0]").unwrap(), "x");
  }

  #[test]
  fn log_exp_real_linear_exponent() {
    assert_eq!(
      interpret("Refine[Log[E^(2 x)], Element[x, Reals]]").unwrap(),
      "2*x"
    );
    assert_eq!(
      interpret("Refine[Log[Exp[x]], Element[x, Reals]]").unwrap(),
      "x"
    );
  }

  #[test]
  fn log_exp_unknown_var_unchanged() {
    // No realness assumption: the 2*Pi*I branch ambiguity remains, so the
    // logarithm must not be simplified.
    assert_eq!(interpret("Refine[Log[E^x], True]").unwrap(), "Log[E^x]");
    assert_eq!(
      interpret("Refine[Log[E^x], Element[x, Complexes]]").unwrap(),
      "Log[E^x]"
    );
  }

  // --- Conjugate of a real-valued expression ---

  // Conjugate[x] -> x when x is known real (Element[x, Reals], x > 0, ...).
  #[test]
  fn conjugate_real_var() {
    assert_eq!(
      interpret("Refine[Conjugate[x], Element[x, Reals]]").unwrap(),
      "x"
    );
    assert_eq!(interpret("Refine[Conjugate[x], x > 0]").unwrap(), "x");
  }

  #[test]
  fn conjugate_real_compound() {
    assert_eq!(
      interpret(
        "Refine[Conjugate[x + y], Element[x, Reals] && Element[y, Reals]]"
      )
      .unwrap(),
      "x + y"
    );
    assert_eq!(
      interpret("Refine[Conjugate[2 x], Element[x, Reals]]").unwrap(),
      "2*x"
    );
    assert_eq!(
      interpret("Refine[Conjugate[x^2], Element[x, Reals]]").unwrap(),
      "x^2"
    );
  }

  #[test]
  fn conjugate_unknown_or_imaginary_unchanged() {
    // No realness assumption: Conjugate stays put.
    assert_eq!(
      interpret("Refine[Conjugate[x], Element[x, Complexes]]").unwrap(),
      "Conjugate[x]"
    );
    // I*x with x real is imaginary, so Conjugate flips its sign rather than
    // vanishing.
    assert_eq!(
      interpret("Refine[Conjugate[I x], Element[x, Reals]]").unwrap(),
      "-I*x"
    );
  }

  // --- Sign predicates under assumptions ---

  #[test]
  fn positive_predicate() {
    assert_eq!(interpret("Refine[Positive[x], x > 0]").unwrap(), "True");
    assert_eq!(interpret("Refine[Positive[x], x < 0]").unwrap(), "False");
    assert_eq!(interpret("Refine[Positive[x], x <= 0]").unwrap(), "False");
    assert_eq!(interpret("Refine[Positive[x + 1], x > 0]").unwrap(), "True");
    assert_eq!(interpret("Refine[Positive[2 x], x > 0]").unwrap(), "True");
  }

  #[test]
  fn negative_predicate() {
    assert_eq!(interpret("Refine[Negative[x], x < 0]").unwrap(), "True");
    assert_eq!(interpret("Refine[Negative[x], x > 0]").unwrap(), "False");
    assert_eq!(interpret("Refine[Negative[-x], x > 0]").unwrap(), "True");
  }

  #[test]
  fn nonnegative_predicate() {
    assert_eq!(interpret("Refine[NonNegative[x], x >= 0]").unwrap(), "True");
    assert_eq!(interpret("Refine[NonNegative[x], x < 0]").unwrap(), "False");
    assert_eq!(
      interpret("Refine[NonNegative[x^2], Element[x, Reals]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn nonpositive_predicate() {
    assert_eq!(interpret("Refine[NonPositive[x], x < 0]").unwrap(), "True");
    assert_eq!(interpret("Refine[NonPositive[x], x <= 0]").unwrap(), "True");
  }

  // x <= 0 means non-positive, NOT strictly negative: these stay unevaluated
  // (x could be 0), and Sqrt[x^2] still collapses to -x.
  #[test]
  fn nonpositive_assumption_is_not_strict() {
    assert_eq!(
      interpret("Refine[Negative[x], x <= 0]").unwrap(),
      "Negative[x]"
    );
    assert_eq!(
      interpret("Refine[NonNegative[x], x <= 0]").unwrap(),
      "NonNegative[x]"
    );
    assert_eq!(interpret("Refine[Sqrt[x^2], x <= 0]").unwrap(), "-x");
    assert_eq!(interpret("Refine[Abs[x], x <= 0]").unwrap(), "-x");
  }

  // --- Trig with integer multiples of Pi ---

  #[test]
  fn sin_k_pi_integer() {
    assert_eq!(
      interpret("Refine[Sin[k Pi], Element[k, Integers]]").unwrap(),
      "0"
    );
  }

  #[test]
  fn cos_x_plus_k_pi_integer() {
    assert_eq!(
      interpret("Refine[Cos[x + k Pi], Element[k, Integers]]").unwrap(),
      "(-1)^k*Cos[x]"
    );
  }

  // --- ArcTan[Tan[x]] ---

  #[test]
  fn arctan_tan_in_range() {
    assert_eq!(
      interpret("Refine[ArcTan[Tan[x]], -Pi/2 < Re[x] < Pi/2]").unwrap(),
      "x"
    );
  }

  // --- Algebraic comparisons ---

  #[test]
  fn equation_by_substitution() {
    assert_eq!(
      interpret("Refine[a^2 - b^2 + 1 == 0, a + b == 0]").unwrap(),
      "False"
    );
  }

  #[test]
  fn quadratic_form_nonneg() {
    assert_eq!(
      interpret("Refine[a^2 - a b + b^2 >= 0, Element[a | b, Reals]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn sign_positive_definite() {
    assert_eq!(
      interpret("Refine[Sign[x^2 - x y + y^2 + 1], Element[x | y, Reals]]")
        .unwrap(),
      "1"
    );
  }

  // --- Element membership ---

  #[test]
  fn element_real_positive_division() {
    assert_eq!(
      interpret(
        "Refine[Element[(2 x + x^p)/(x Gamma[x + 2]), Reals], x > 0 && p > 0]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn element_integer_floor_power() {
    assert_eq!(
      interpret("Refine[Element[2 k^3 Floor[x]^k, Integers], Element[k, Integers] && k > 0 && Element[x, Reals]]").unwrap(),
      "True"
    );
  }

  // --- Floor/Ceiling with compound expressions ---

  #[test]
  fn floor_integer_linear() {
    assert_eq!(
      interpret("Refine[Floor[2 a + 1], Element[a, Integers]]").unwrap(),
      "1 + 2*a"
    );
  }

  #[test]
  fn ceiling_bounded_var() {
    assert_eq!(interpret("Refine[Ceiling[x], 2 < x <= 3]").unwrap(), "3");
  }

  // --- FractionalPart and Mod ---

  #[test]
  fn fractional_part_negative_with_mod() {
    assert_eq!(
      interpret("Refine[FractionalPart[a], a < 0 && Mod[a, 1] == 1/3]")
        .unwrap(),
      "-2/3"
    );
  }

  #[test]
  fn mod_from_integer_element() {
    assert_eq!(
      interpret("Refine[Mod[a, 4], Element[(a + 3)/4, Integers]]").unwrap(),
      "1"
    );
  }

  // --- Assuming + Refine ---

  #[test]
  fn assuming_refine_compound_comparison() {
    assert_eq!(
      interpret("Assuming[x >= 0 && y < 0, Refine[x - y > 0]]").unwrap(),
      "True"
    );
  }

  // --- Nonnegative variable handling ---

  #[test]
  fn sqrt_x_squared_nonneg() {
    assert_eq!(interpret("Refine[Sqrt[x^2], x >= 0]").unwrap(), "x");
  }

  #[test]
  fn inequality_false_under_sum_of_squares_constraint() {
    // (x-1)^2 + (y-2)^2 >= 2 when x^2 + y^2 <= 1, so < 3/2 is False
    assert_eq!(
      interpret("Refine[(x - 1)^2 + (y - 2)^2 < 3/2, x^2 + y^2 <= 1]").unwrap(),
      "False"
    );
  }

  // Refining a Piecewise re-evaluates it once the assumption resolves a case
  // condition to True/False, so the Piecewise collapses to a plain value.
  #[test]
  fn refine_piecewise_collapses() {
    // The single case's condition becomes True -> its value.
    assert_eq!(
      interpret("Refine[Piecewise[{{x, x > 0}}], x > 0]").unwrap(),
      "x"
    );
    // The only case's condition becomes False -> the default (0).
    assert_eq!(
      interpret("Refine[Piecewise[{{x, x > 0}}], x < 0]").unwrap(),
      "0"
    );
    // The first still-possible case wins.
    assert_eq!(
      interpret("Refine[Piecewise[{{a, x > 0}, {b, x < 0}}], x > 0]").unwrap(),
      "a"
    );
    // Earlier case falsified; a later literal-True case supplies the value.
    assert_eq!(
      interpret("Refine[Piecewise[{{a, x > 0}, {b, True}}], x < 0]").unwrap(),
      "b"
    );
    // A symbolic value is preserved when its condition holds.
    assert_eq!(
      interpret("Refine[Piecewise[{{x^2, x > 0}}], x > 0]").unwrap(),
      "x^2"
    );
  }
}

mod simplify_solve_verification {
  use super::*;

  #[test]
  fn simplify_quadratic_formula_substitution() {
    // Substituting quadratic formula roots back into polynomial should give 0
    assert_eq!(
      interpret(
        "sol = Solve[a x^2 + b x + c == 0, x]; Simplify[a x^2 + b x + c /. sol]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }

  #[test]
  fn simplify_threads_over_list() {
    assert_eq!(interpret("Simplify[{1 + 1, 2 + 3}]").unwrap(), "{2, 5}");
  }

  #[test]
  fn together_fraction_power() {
    // Together should correctly handle (sum/product)^n terms
    assert_eq!(
      interpret("Together[a*(x/a)^2 + x]").unwrap(),
      "(a*x + x^2)/a"
    );
  }
}

mod expand_fraction_power {
  use super::*;

  #[test]
  fn expand_fraction_squared() {
    // (x+y)^2/z^2 expanded, displaying negative exponents as fractions
    assert_eq!(
      interpret("Expand[((x + y)/z)^2]").unwrap(),
      "x^2/z^2 + (2*x*y)/z^2 + y^2/z^2"
    );
  }

  #[test]
  fn expand_product_power() {
    assert_eq!(interpret("Expand[(2*a)^2]").unwrap(), "4*a^2");
  }

  #[test]
  fn expand_product_power_three() {
    assert_eq!(interpret("Expand[(3*x)^3]").unwrap(), "27*x^3");
  }

  #[test]
  fn expand_high_power_bigint_coefficients() {
    // Regression: Expand[(1 + x)^200] panicked with i128 overflow once the
    // binomial coefficients exceeded i128 (~p >= 132), then produced
    // uncombined/wrong terms. It must promote to BigInteger and stay exact.
    // 201 distinct powers, and the result equals the binomial sum.
    assert_eq!(interpret("Length[Expand[(1 + x)^200]]").unwrap(), "201");
    assert_eq!(
      interpret(
        "Expand[(1 + x)^200] - Sum[Binomial[200, k] x^k, {k, 0, 200}] // Expand"
      )
      .unwrap(),
      "0"
    );
    // Small integer cases are unchanged.
    assert_eq!(
      interpret("Expand[(1 + x)^4]").unwrap(),
      "1 + 4*x + 6*x^2 + 4*x^3 + x^4"
    );
  }

  #[test]
  fn expand_rational_coefficient_folds_term_numerics() {
    // Regression: a rational leading coefficient times a binomial power left
    // each cross-term with an uncombined numeric product (e.g. 15*2 instead
    // of 30). The per-term numeric fold now matches wolframscript.
    assert_eq!(
      interpret("Expand[15 (-1 + x)^2 / 4]").unwrap(),
      "15/4 - (15*x)/2 + (15*x^2)/4"
    );
    assert_eq!(
      interpret("Expand[15 (-1 + x)^2 / 2]").unwrap(),
      "15/2 - 15*x + (15*x^2)/2"
    );
    // A single foldable cross term collapses cleanly.
    assert_eq!(interpret("Expand[(x/2 + 1)^2]").unwrap(), "1 + x + x^2/4");
    assert_eq!(
      interpret("Expand[6 (x + 1/2)^2]").unwrap(),
      "3/2 + 6*x + 6*x^2"
    );
    // Integer-coefficient and multivariate expansions are unchanged.
    assert_eq!(
      interpret("Expand[15 (-1 + x)^2]").unwrap(),
      "15 - 30*x + 15*x^2"
    );
    assert_eq!(
      interpret("Expand[(a + b + c)^2]").unwrap(),
      "a^2 + 2*a*b + b^2 + 2*a*c + 2*b*c + c^2"
    );
  }

  #[test]
  fn expand_rational_coefficient_inputform_subtracts() {
    // Regression: a Plus term with a negative Rational/Real coefficient
    // (`Times[Rational[-15, 2], x]`) rendered in InputForm as an addition of a
    // negative coefficient (`+ (-15*x)/2`) instead of a subtraction. The
    // BinaryOp::Times branch of the Plus InputForm renderer only pulled the
    // sign out for negative Integer coefficients; now it handles negative
    // Rational and Real coefficients too, matching wolframscript.
    assert_eq!(
      interpret("ToString[Expand[15 (-1 + x)^2 / 4], InputForm]").unwrap(),
      "15/4 - (15*x)/2 + (15*x^2)/4"
    );
    assert_eq!(
      interpret("ToString[3/4 + (-1/2) x, InputForm]").unwrap(),
      "3/4 - x/2"
    );
    assert_eq!(
      interpret("ToString[Expand[1.5 (x - 1)], InputForm]").unwrap(),
      "-1.5 + 1.5*x"
    );
  }
}

mod factor_terms_big_content {
  use super::*;

  // Dividing out a content whose product with a coefficient passes i128
  // goes through big integers instead of overflowing.
  #[test]
  fn content_beyond_i128() {
    assert_eq!(
      interpret("FactorTerms[10^30/7^20 x + 10^28/11^18 y]").unwrap(),
      "(10000000000000000000000000000*(555991731349223148100*x + \
       79792266297612001*y))/443638402870875640328493255015603481"
    );
  }
}

mod root {
  use super::*;

  // The polynomial is kept primitive with a positive leading coefficient.
  #[test]
  fn polynomial_is_normalized() {
    assert_eq!(
      interpret("Root[10 + 99*#1 - 4*#1^7 &, 1]").unwrap(),
      "Root[-10 - 99*#1 + 4*#1^7 & , 1, 0]"
    );
    assert_eq!(
      interpret("Root[-#^5 + # + 1 &, 1]").unwrap(),
      "Root[-1 - #1 + #1^5 & , 1, 0]"
    );
    assert_eq!(
      interpret("Root[#^5/2 - # - 1 &, 1]").unwrap(),
      "Root[-2 - 2*#1 + #1^5 & , 1, 0]"
    );
  }

  // With approximate coefficients a root is evaluated numerically, in
  // Root's order: the real roots ascending, then the complex ones.
  #[test]
  fn inexact_coefficients_give_a_number() {
    assert_eq!(
      interpret("Root[#^2 - 2. &, 2]").unwrap(),
      "1.4142135623730951"
    );
    assert_eq!(
      interpret("Root[#^2 - 2. &, 1]").unwrap(),
      "-1.4142135623730951"
    );
    assert_eq!(interpret("Root[#^3 - 0.5 # &, 2]").unwrap(), "0.");
    assert_eq!(
      interpret("Round[100 Root[x^3 - 2.5 x + 1., 3]]").unwrap(),
      "132"
    );
    assert_eq!(interpret("Im[Root[#^2 + 1. &, 2]]").unwrap(), "1.");
    assert_eq!(interpret("Im[Root[#^2 + 1. &, 1]]").unwrap(), "-1.");
  }

  // `Root[poly, x, k]` is the k-th root of the polynomial in `x`.
  #[test]
  fn polynomial_and_variable_form() {
    assert_eq!(interpret("Root[x^2 - 2, x, 2]").unwrap(), "Sqrt[2]");
    assert_eq!(
      interpret("Root[x^3 - 2, x, 1]").unwrap(),
      "Root[-2 + #1^3 & , 1, 0]"
    );
    assert_eq!(
      interpret("Array[Root[t^3 - t + 0., t, #] &, 3]").unwrap(),
      "{-1., 0., 1.}"
    );
  }

  // A Root is a constant to the polynomial machinery.
  #[test]
  fn root_is_a_constant() {
    assert_eq!(
      interpret("Exponent[b - Root[#^5 - # - 1 &, 1], b]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("PolynomialQ[b - Root[#^5 - # - 1 &, 1], b]").unwrap(),
      "True"
    );
  }

  #[test]
  fn machine_value_is_correctly_rounded() {
    assert_eq!(
      interpret(
        "InputForm[N[{Root[2401 + 209916*#1^2 - 508032*#1^4 + 46656*#1^6 &, \
         4], Root[1 - 36*#1^2 + 144*#1^4 &, 3]}]]"
      )
      .unwrap(),
      "InputForm[{3.2339152928559787, 0.17841104488654497}]"
    );
  }

  #[test]
  fn sqrt_2_first_root() {
    assert_eq!(interpret("Root[#^2 - 2 &, 1]").unwrap(), "-Sqrt[2]");
  }

  #[test]
  fn sqrt_2_second_root() {
    assert_eq!(interpret("Root[#^2 - 2 &, 2]").unwrap(), "Sqrt[2]");
  }

  #[test]
  fn linear() {
    assert_eq!(interpret("Root[# &, 1]").unwrap(), "0");
  }

  // A polynomial expression in a single variable is normalized to the pure
  // function form (variable -> Slot[1]), matching wolframscript.
  #[test]
  fn polynomial_expression_form() {
    // Closed-form (quadratic) roots evaluate.
    assert_eq!(interpret("Root[x^2 - 2, 2]").unwrap(), "Sqrt[2]");
    assert_eq!(interpret("Root[x^2 - 2, 1]").unwrap(), "-Sqrt[2]");
    // The variable name does not matter.
    assert_eq!(interpret("Root[y^2 - 3, 1]").unwrap(), "-Sqrt[3]");
    // Higher-degree roots keep the canonical Root[poly &, k, 0] form.
    assert_eq!(
      interpret("Root[x^3 - 2, 1]").unwrap(),
      "Root[-2 + #1^3 & , 1, 0]"
    );
    assert_eq!(
      interpret("Root[x^4 + x + 1, 2]").unwrap(),
      "Root[1 + #1 + #1^4 & , 2, 0]"
    );
    // Two variables are ambiguous, so the call stays unevaluated.
    assert_eq!(interpret("Root[x^2 + y, 1]").unwrap(), "Root[x^2 + y, 1]");
  }

  #[test]
  fn quadratic_integer_roots() {
    assert_eq!(interpret("Root[#^2 - 3*# + 2 &, 1]").unwrap(), "1");
    assert_eq!(interpret("Root[#^2 - 3*# + 2 &, 2]").unwrap(), "2");
  }

  #[test]
  fn complex_roots() {
    assert_eq!(interpret("Root[#^2 + 1 &, 1]").unwrap(), "-I");
    assert_eq!(interpret("Root[#^2 + 1 &, 2]").unwrap(), "I");
  }

  #[test]
  fn fourth_roots_of_unity_minus_one() {
    // x^4 - 1: roots are -1, 1, -I, I
    assert_eq!(interpret("Root[#^4 - 1 &, 1]").unwrap(), "-1");
    assert_eq!(interpret("Root[#^4 - 1 &, 2]").unwrap(), "1");
    assert_eq!(interpret("Root[#^4 - 1 &, 3]").unwrap(), "-I");
    assert_eq!(interpret("Root[#^4 - 1 &, 4]").unwrap(), "I");
  }

  #[test]
  fn cubic_with_real_root() {
    // x^3 - 1: real root is 1
    assert_eq!(interpret("Root[#^3 - 1 &, 1]").unwrap(), "1");
  }

  #[test]
  fn numerical_value() {
    let result = interpret("N[Root[#^2 - 2 &, 1]]").unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!(
      (val + std::f64::consts::SQRT_2).abs() < 1e-10,
      "Expected -1.414..., got {val}"
    );
  }

  // Coefficients beyond 128 bits (from eliminating a system) still give a
  // numeric value; N leaves the index of `Root[f, k, 0]` alone (NHoldAll).
  #[test]
  fn numerical_value_with_huge_coefficients() {
    assert_eq!(
      interpret(
        "{N[Root[-2*10^40 + #^3 + # &, 1]], N[Root[-2*10^40 + #^3 + # &, 2]], \
         N[RootSum[-2*10^40 + #^3 + # &, #^2 &]], Attributes[Root]}"
      )
      .unwrap(),
      "{2.7144176165949066*^13, \
       -1.3572088082974533*^13 - 2.3507546124511977*^13*I, -2., \
       {NHoldAll, Protected, ReadProtected}}"
    );
  }

  // An index past the degree reports Root::deg, every time (Root results
  // are remembered, but not those of calls that printed a message), and the
  // call stays unevaluated.
  #[test]
  fn index_past_degree() {
    clear_state();
    assert_eq!(
      interpret(
        "{Root[#^2 - 2 &, 5], Root[#^2 - 2 &, 5], Root[#^5 - # - 1 &, 7]}"
      )
      .unwrap(),
      "{Root[#1^2 - 2 & , 5], Root[#1^2 - 2 & , 5], Root[#1^5 - #1 - 1 & , 7]}"
    );
    let msgs = woxi::get_captured_messages_raw();
    let deg = msgs.iter().filter(|m| m.contains("\nRoot::deg:")).count();
    assert_eq!(deg, 3, "{msgs:?}");
    assert!(msgs.iter().any(|m| m.contains(
      "Root::deg: -2 + #1  has fewer than 5 root(s) as a polynomial in #1."
    )));
  }

  // N of a higher-degree Root (no radical form) numerically finds the k-th
  // root: real roots first in increasing order.
  #[test]
  fn numerical_value_quintic_real_root() {
    let result = interpret("N[Root[#^5 - # - 1 &, 1]]").unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!(
      (val - 1.1673039782614187).abs() < 1e-10,
      "Expected 1.1673..., got {val}"
    );
  }

  // Root also accepts an ordinary polynomial expression in one symbol (not
  // only a pure function). N[Root[x^3 - 2, 1]] finds the real cube root of 2.
  #[test]
  fn numerical_value_expression_form_cube_root() {
    assert_eq!(
      interpret("N[Root[x^3 - 2, 1]]").unwrap(),
      "1.2599210498948732"
    );
  }

  #[test]
  fn numerical_value_expression_form_sqrt_ordering() {
    // x^2 - 2 → roots -Sqrt[2], Sqrt[2] in increasing order.
    assert_eq!(
      interpret("N[Root[x^2 - 2, 1]]").unwrap(),
      "-1.4142135623730951"
    );
    assert_eq!(
      interpret("N[Root[x^2 - 2, 2]]").unwrap(),
      "1.4142135623730951"
    );
  }

  #[test]
  fn numerical_value_expression_form_casus_irreducibilis() {
    // x^3 - x - 1 has one real root; no radical form, so N finds it numerically.
    assert_eq!(
      interpret("N[Root[x^3 - x - 1, 1]]").unwrap(),
      "1.324717957244746"
    );
  }

  // A quartic with four real roots is returned in increasing order.
  #[test]
  fn numerical_value_quartic_all_real() {
    assert_eq!(
      interpret("Table[N[Root[#^4 - 5 #^2 + 4 &, k]], {k, 1, 4}]").unwrap(),
      "{-2., -1., 1., 2.}"
    );
  }

  // Complex roots follow the reals, ordered by increasing real then
  // imaginary part. Re/Im are checked to avoid last-digit float noise.
  #[test]
  fn numerical_value_complex_root() {
    let re = interpret("Re[N[Root[#^3 - 2 &, 2]]]")
      .unwrap()
      .parse::<f64>()
      .unwrap();
    let im = interpret("Im[N[Root[#^3 - 2 &, 2]]]")
      .unwrap()
      .parse::<f64>()
      .unwrap();
    assert!((re - (-0.6299605249474366)).abs() < 1e-10);
    assert!((im - (-1.0911236359717214)).abs() < 1e-10);
  }

  #[test]
  fn out_of_range_stays_unevaluated() {
    assert_eq!(
      interpret("Root[#^2 - 1 &, 3]").unwrap(),
      "Root[#1^2 - 1 & , 3]"
    );
  }

  // `N[Root[…], prec]` — arbitrary-precision evaluation of a root with no
  // closed radical form (the "casus irreducibilis" cubic case). Digits
  // beyond machine precision must be correct, not garbage padding: this is
  // the plastic constant, the real root of x^3 - x - 1.
  #[test]
  fn arbitrary_precision_casus_irreducibilis() {
    assert_eq!(
      interpret("N[Root[#^3 - # - 1 &, 1], 10]").unwrap(),
      "1.32471795724474602596090885447809734073`10."
    );
    assert_eq!(
      interpret("N[Root[#^3 - # - 1 &, 1], 30]").unwrap(),
      "1.324717957244746025960908854478097340734404056901733364534`30."
    );
  }

  // A higher precision request keeps agreeing with the machine-precision
  // value on their shared leading digits.
  #[test]
  fn arbitrary_precision_matches_machine_precision_prefix() {
    let machine = interpret("N[Root[#^3 - # - 1 &, 1]]").unwrap();
    let arbitrary = interpret("N[Root[#^3 - # - 1 &, 1], 12]").unwrap();
    let arbitrary_digits = arbitrary.split('`').next().unwrap();
    assert!(
      arbitrary_digits.starts_with(&machine[..machine.len() - 3]),
      "machine={machine} arbitrary={arbitrary}"
    );
  }

  // Arbitrary precision agrees with the closed radical form for a
  // quadratic root, and with the machine-precision digits for a quartic
  // with an irrational real root.
  #[test]
  fn arbitrary_precision_quadratic_and_quartic() {
    assert_eq!(
      interpret("N[Root[#^2 - 2 &, 1], 15]").unwrap(),
      "-1.41421356237309504880168872420969807857`15."
    );
    assert_eq!(
      interpret("N[Root[#^4 - # - 1 &, 1], 15]").unwrap(),
      "-0.72449195900051561158837228218703656579`15."
    );
  }
}

mod root_sum {
  use super::*;

  // RootSum is not implemented; the call stays symbolic. Woxi's output
  // matches wolframscript byte-for-byte, including the formatting of
  // nested pure functions.
  #[test]
  fn irreducible_cyclotomic_stays_symbolic() {
    assert_eq!(
      interpret("RootSum[1+#+#^2+#^3+#^4 &, Log[x + #] &]").unwrap(),
      "RootSum[1 + #1 + #1^2 + #1^3 + #1^4 & , Log[x + #1] & ]"
    );
  }

  // For a polynomial f with numeric coefficients and a polynomial form, the
  // sum over the roots is a symmetric function obtainable from Newton's power
  // sums — an exact rational that needs no explicit roots (e.g. it works even
  // for the unsolvable quintic below).
  #[test]
  fn sum_of_roots() {
    // Sum of the roots of x^2 - 2 is 0 (no x term).
    assert_eq!(interpret("RootSum[#^2 - 2 &, # &]").unwrap(), "0");
    assert_eq!(interpret("RootSum[#^3 - 2 &, # &]").unwrap(), "0");
    assert_eq!(interpret("RootSum[#^4 - 1 &, # &]").unwrap(), "0");
  }

  #[test]
  fn sum_of_powers_of_roots() {
    // Roots 1, 2: sum of squares = 5, sum of cubes = 35.
    assert_eq!(interpret("RootSum[#^2 - 3 # + 2 &, #^2 &]").unwrap(), "5");
    assert_eq!(interpret("RootSum[#^2 - 5 # + 6 &, #^3 &]").unwrap(), "35");
    // Sum of squares of the roots of x^2 - 2 is 2 + 2 = 4.
    assert_eq!(interpret("RootSum[#^2 - 2 &, #^2 &]").unwrap(), "4");
  }

  #[test]
  fn unsolvable_cubic_and_quintic_power_sums() {
    // x^3 - x - 1 (no closed-form roots): sum of squares = e1^2 - 2 e2 = 2.
    assert_eq!(interpret("RootSum[#^3 - # - 1 &, #^2 &]").unwrap(), "2");
    assert_eq!(interpret("RootSum[#^3 + # + 1 &, #^2 &]").unwrap(), "-2");
    // x^5 - x - 1 (unsolvable by radicals): sum of squares = 0.
    assert_eq!(interpret("RootSum[#^5 - # - 1 &, #^2 &]").unwrap(), "0");
  }

  #[test]
  fn non_monic_and_affine_form() {
    // 2 x^2 - 8 has roots ±2; sum of squares = 8.
    assert_eq!(interpret("RootSum[2 #^2 - 8 &, #^2 &]").unwrap(), "8");
    // form 3 #^2 + 1: 3*(sum of squares) + 1*(root count) = 3*4 + 2 = 14.
    assert_eq!(interpret("RootSum[#^2 - 2 &, 3 #^2 + 1 &]").unwrap(), "14");
    // Constant form sums to constant * (number of roots).
    assert_eq!(interpret("RootSum[#^2 - 2 &, 5 &]").unwrap(), "10");
    // Linear polynomial: single root 3, squared = 9.
    assert_eq!(interpret("RootSum[# - 3 &, #^2 &]").unwrap(), "9");
  }
}

mod polynomial_mod {
  use super::*;

  #[test]
  fn basic_cubic() {
    assert_eq!(
      interpret("PolynomialMod[x^3 + 2x + 1, 3]").unwrap(),
      "1 + 2*x + x^3"
    );
  }

  #[test]
  fn all_coefficients_zero() {
    assert_eq!(interpret("PolynomialMod[6x^2 + 9x + 12, 3]").unwrap(), "0");
  }

  #[test]
  fn mod_one() {
    assert_eq!(interpret("PolynomialMod[x + y + z, 1]").unwrap(), "0");
  }

  #[test]
  fn constant_polynomial() {
    assert_eq!(interpret("PolynomialMod[7, 3]").unwrap(), "1");
  }

  #[test]
  fn zero_polynomial() {
    assert_eq!(interpret("PolynomialMod[0, 5]").unwrap(), "0");
  }

  #[test]
  fn with_large_coefficients() {
    assert_eq!(
      interpret("PolynomialMod[5x^2 + 3x + 7, 4]").unwrap(),
      "3 + 3*x + x^2"
    );
  }

  #[test]
  fn multivariate() {
    assert_eq!(interpret("PolynomialMod[3x + 4y + 5, 3]").unwrap(), "2 + y");
  }

  #[test]
  fn symbolic_modulus_unevaluated() {
    assert_eq!(interpret("PolynomialMod[x^2, m]").unwrap(), "x^2");
  }
}

mod interpolating_polynomial {
  use super::*;

  #[test]
  fn quadratic_explicit_points() {
    // Through (1,1),(2,4),(3,9) → x^2
    assert_eq!(
      interpret("Expand[InterpolatingPolynomial[{{1,1},{2,4},{3,9}}, x]]")
        .unwrap(),
      "x^2"
    );
  }

  #[test]
  fn hermite_value_and_slope_at_both_ends() {
    assert_eq!(
      interpret("Expand[InterpolatingPolynomial[{{{0},1,2},{{1},3,0}}, {x}]]")
        .unwrap(),
      "1 + 2*x + 2*x^2 - 2*x^3"
    );
  }

  #[test]
  fn hermite_slope_at_one_end_only() {
    assert_eq!(
      interpret("Expand[InterpolatingPolynomial[{{{0},1,2},{{1},3}}, {x}]]")
        .unwrap(),
      "1 + 2*x"
    );
  }

  #[test]
  fn hermite_second_derivative_and_plain_variable() {
    // f(2)=1, f'(2)=0, f''(2)=2 and f(3)=5
    assert_eq!(
      interpret(
        "With[{p = InterpolatingPolynomial[{{{2},1,0,2},{{3},5}}, x]}, {p /. x -> 2, D[p, x] /. x -> 2, D[p, {x, 2}] /. x -> 2, p /. x -> 3}]"
      )
      .unwrap(),
      "{1, 0, 2, 5}"
    );
  }

  #[test]
  fn quadratic_implicit_points() {
    // {1,4,9} at x=1,2,3 → x^2
    assert_eq!(
      interpret("Expand[InterpolatingPolynomial[{1,4,9}, x]]").unwrap(),
      "x^2"
    );
  }

  #[test]
  fn linear_two_points() {
    // Through (0,0),(1,1) → x
    assert_eq!(
      interpret("InterpolatingPolynomial[{{0,0},{1,1}}, x]").unwrap(),
      "x"
    );
  }

  #[test]
  fn constant_one_point() {
    // Single point → constant
    assert_eq!(
      interpret("InterpolatingPolynomial[{{5,3}}, x]").unwrap(),
      "3"
    );
  }

  #[test]
  fn cubic_values() {
    // {0,1,8,27} at x=1,2,3,4 should give (x-1)^3
    let result =
      interpret("Expand[InterpolatingPolynomial[{0, 1, 8, 27}, x]]").unwrap();
    assert_eq!(result, "-1 + 3*x - 3*x^2 + x^3");
  }

  #[test]
  fn newton_form_structure() {
    // InterpolatingPolynomial[{{1,1},{2,4},{3,9}}, x]
    // Newton form: 1 + (x-1)*(1 + 3*(x-2)) = 1 + (x-1)*(1 + 3x - 6) = 1 + (-1+x)*(3*(-1+x) - 2)
    let _result =
      interpret("InterpolatingPolynomial[{{1,1},{2,4},{3,9}}, x]").unwrap();
    // Just verify it evaluates to correct values
    let at1 =
      interpret("InterpolatingPolynomial[{{1,1},{2,4},{3,9}}, x] /. x -> 1")
        .unwrap();
    let at2 =
      interpret("InterpolatingPolynomial[{{1,1},{2,4},{3,9}}, x] /. x -> 2")
        .unwrap();
    let at3 =
      interpret("InterpolatingPolynomial[{{1,1},{2,4},{3,9}}, x] /. x -> 3")
        .unwrap();
    assert_eq!(at1, "1");
    assert_eq!(at2, "4");
    assert_eq!(at3, "9");
  }

  #[test]
  fn linear_three_collinear() {
    // Through (0,0),(1,2),(2,4) → 2x
    assert_eq!(
      interpret("Expand[InterpolatingPolynomial[{{0,0},{1,2},{2,4}}, x]]")
        .unwrap(),
      "2*x"
    );
  }

  #[test]
  fn non_list_unevaluated() {
    assert_eq!(
      interpret("InterpolatingPolynomial[5, x]").unwrap(),
      "InterpolatingPolynomial[5, x]"
    );
  }
}

// RootReduce[α] reduces an algebraic number to canonical form: rationals stay
// rational, degree-2 numbers become a simplified radical, and higher-degree
// numbers become a Root[minpoly &, k, 0] object. All expected values verified
// against wolframscript.
mod root_reduce {
  use super::*;

  #[test]
  fn rationals_pass_through() {
    assert_eq!(interpret("RootReduce[3]").unwrap(), "3");
    assert_eq!(interpret("RootReduce[2/3]").unwrap(), "2/3");
  }

  #[test]
  fn quadratics_stay_radical() {
    assert_eq!(interpret("RootReduce[Sqrt[2]]").unwrap(), "Sqrt[2]");
    assert_eq!(interpret("RootReduce[1 + Sqrt[2]]").unwrap(), "1 + Sqrt[2]");
    assert_eq!(
      interpret("RootReduce[(1 + Sqrt[5])/2]").unwrap(),
      "(1 + Sqrt[5])/2"
    );
    assert_eq!(interpret("RootReduce[Sqrt[2]*Sqrt[3]]").unwrap(), "Sqrt[6]");
    assert_eq!(interpret("RootReduce[I]").unwrap(), "I");
  }

  #[test]
  fn nested_radical_denests() {
    // Sqrt[3 + 2 Sqrt[2]] = 1 + Sqrt[2]; the annihilating polynomial is
    // reducible (x^4 - 6 x^2 + 1) so RootReduce must pick the degree-2 factor.
    assert_eq!(
      interpret("RootReduce[Sqrt[3 + 2 Sqrt[2]]]").unwrap(),
      "1 + Sqrt[2]"
    );
  }

  #[test]
  fn higher_degree_becomes_root_object() {
    assert_eq!(
      interpret("RootReduce[Sqrt[2] + Sqrt[3]]").unwrap(),
      "Root[1 - 10*#1^2 + #1^4 & , 4, 0]"
    );
    assert_eq!(
      interpret("RootReduce[2^(1/3) + 2^(2/3)]").unwrap(),
      "Root[-6 - 6*#1 + #1^3 & , 1, 0]"
    );
    // Sqrt[5 + 2 Sqrt[6]] = Sqrt[2] + Sqrt[3] (degree 4).
    assert_eq!(
      interpret("RootReduce[Sqrt[5 + 2 Sqrt[6]]]").unwrap(),
      "Root[1 - 10*#1^2 + #1^4 & , 4, 0]"
    );
  }

  #[test]
  fn existing_root_is_kept() {
    assert_eq!(
      interpret("RootReduce[Root[#^3 - 2 &, 1]]").unwrap(),
      "Root[-2 + #1^3 & , 1, 0]"
    );
  }

  #[test]
  fn non_algebraic_returns_unchanged() {
    assert_eq!(interpret("RootReduce[x]").unwrap(), "x");
    assert_eq!(interpret("RootReduce[Pi]").unwrap(), "Pi");
    assert_eq!(interpret("RootReduce[Sin[1]]").unwrap(), "Sin[1]");
  }

  // A rational polynomial in one `Root` object is an element of that root's
  // cubic field, so its minimal polynomial is a cubic too. Composing the
  // three terms with pairwise resultants instead built a degree-27
  // annihilating polynomial and then tried to factor it, which took minutes
  // per number; the field's own multiplication matrix answers directly.
  #[test]
  fn polynomial_in_a_root_object_stays_in_its_field() {
    let alpha = "Root[-32 - 6*#1 + #1^3 &, 1, 0]";
    assert_eq!(
      interpret(&format!("RootReduce[1/144 + {alpha}/18 + 5 {alpha}^2/288]"))
        .unwrap(),
      "Root[-1 - 14*#1 - 33*#1^2 + 144*#1^3 & , 1, 0]"
    );
    // And the square root of such an element, when it happens to live in a
    // cubic field too, comes back as that cubic rather than as the
    // reducible sextic the resultant produces.
    assert_eq!(
      interpret(&format!(
        "RootReduce[Sqrt[1/144 + {alpha}/18 + 5 {alpha}^2/288]]"
      ))
      .unwrap(),
      "Root[-1 + 2*#1 - 9*#1^2 + 12*#1^3 & , 1, 0]"
    );
  }
}

mod minimal_polynomial {
  use super::*;

  // Only a number that is not explicitly algebraic reports ::nalg; one
  // Woxi cannot reduce stays quiet (wolframscript-verified).
  #[test]
  fn non_algebraic_input_reports_nalg() {
    for (input, shown) in [
      ("ComplexInfinity", "ComplexInfinity"),
      ("Pi", "Pi"),
      ("1.5", "1.5"),
      ("Log[2]", "Log[2]"),
      ("Sqrt[y]", "Sqrt[y]"),
    ] {
      clear_state();
      assert_eq!(
        interpret(&format!("MinimalPolynomial[{input}, x]")).unwrap(),
        format!("MinimalPolynomial[{shown}, x]")
      );
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(&format!(
          "MinimalPolynomial::nalg: {shown} is not an explicit algebraic number."
        ))),
        "{input}: {msgs:?}"
      );
    }
    clear_state();
    interpret("MinimalPolynomial[Sin[Pi/7], x]").unwrap();
    assert_eq!(woxi::get_captured_messages_raw(), Vec::<String>::new());
  }

  #[test]
  fn integer() {
    assert_eq!(interpret("MinimalPolynomial[3, x]").unwrap(), "-3 + x");
  }

  // The variable may be any expression, not just a symbol: the minimal
  // polynomial is evaluated at it, like `MinimalPolynomial[s][x]`.
  #[test]
  fn non_symbol_variable_is_substituted() {
    assert_eq!(interpret("MinimalPolynomial[Sqrt[2], 3]").unwrap(), "7");
    assert_eq!(
      interpret("MinimalPolynomial[Sqrt[2], 1 + y]").unwrap(),
      "-2 + (1 + y)^2"
    );
    assert_eq!(
      interpret("MinimalPolynomial[GoldenRatio, f[z]]").unwrap(),
      "-1 - f[z] + f[z]^2"
    );
    assert_eq!(
      interpret(
        "r = Root[#^3 - #^2 - 1 &, 1]; MinimalPolynomial[r, r] === -1 - r^2 + r^3"
      )
      .unwrap(),
      "True"
    );
  }

  // Sums of radicals over one base live in a single field extension; the
  // pairwise resultant composition used to return a reducible degree-9
  // annihilating polynomial for these instead of the cubic minimal
  // polynomial.
  #[test]
  fn same_base_radical_sums() {
    assert_eq!(
      interpret("MinimalPolynomial[2^(1/3) + 4^(1/3), x]").unwrap(),
      "-6 - 6*x + x^3"
    );
    assert_eq!(
      interpret("MinimalPolynomial[2^(1/3) + 2^(2/3), x]").unwrap(),
      "-6 - 6*x + x^3"
    );
    assert_eq!(
      interpret("MinimalPolynomial[1 + 2^(1/3) + 4^(1/3), x]").unwrap(),
      "-1 - 3*x - 3*x^2 + x^3"
    );
  }

  #[test]
  fn rational() {
    assert_eq!(interpret("MinimalPolynomial[1/3, x]").unwrap(), "-1 + 3*x");
  }

  #[test]
  fn sqrt_2() {
    assert_eq!(
      interpret("MinimalPolynomial[Sqrt[2], x]").unwrap(),
      "-2 + x^2"
    );
  }

  #[test]
  fn sqrt_3() {
    assert_eq!(
      interpret("MinimalPolynomial[Sqrt[3], x]").unwrap(),
      "-3 + x^2"
    );
  }

  // MinimalPolynomial is Listable: it threads over a list (or matrix) of
  // algebraic numbers in the first argument.
  #[test]
  fn threads_over_list() {
    assert_eq!(
      interpret("MinimalPolynomial[{2, 3}, x]").unwrap(),
      "{-2 + x, -3 + x}"
    );
    assert_eq!(
      interpret("MinimalPolynomial[{Sqrt[2], Sqrt[3]}, x]").unwrap(),
      "{-2 + x^2, -3 + x^2}"
    );
    assert_eq!(
      interpret("MinimalPolynomial[{{2, 0}, {0, 2}}, x]").unwrap(),
      "{{-2 + x, x}, {x, -2 + x}}"
    );
  }

  #[test]
  fn cube_root_2() {
    assert_eq!(
      interpret("MinimalPolynomial[2^(1/3), x]").unwrap(),
      "-2 + x^3"
    );
  }

  #[test]
  fn golden_ratio() {
    assert_eq!(
      interpret("MinimalPolynomial[GoldenRatio, x]").unwrap(),
      "-1 - x + x^2"
    );
  }

  #[test]
  fn imaginary_unit() {
    assert_eq!(interpret("MinimalPolynomial[I, x]").unwrap(), "1 + x^2");
  }

  #[test]
  fn sum_of_square_roots() {
    assert_eq!(
      interpret("MinimalPolynomial[Sqrt[2] + Sqrt[3], x]").unwrap(),
      "1 - 10*x^2 + x^4"
    );
  }

  #[test]
  fn scaled_sqrt() {
    assert_eq!(
      interpret("MinimalPolynomial[2*Sqrt[3], x]").unwrap(),
      "-12 + x^2"
    );
  }

  #[test]
  fn one_plus_sqrt_2() {
    assert_eq!(
      interpret("MinimalPolynomial[1 + Sqrt[2], x]").unwrap(),
      "-1 - 2*x + x^2"
    );
  }

  // A quotient that stays a Divide BinaryOp (e.g. Cos[Pi/5] → (1+Sqrt[5])/4)
  // is rewritten as a product a * b^-1, so its minimal polynomial is found.
  #[test]
  fn divide_form() {
    assert_eq!(
      interpret("MinimalPolynomial[Cos[Pi/5], x]").unwrap(),
      "-1 - 2*x + 4*x^2"
    );
    assert_eq!(
      interpret("MinimalPolynomial[Cos[2*Pi/5], x]").unwrap(),
      "-1 + 2*x + 4*x^2"
    );
    assert_eq!(
      interpret("MinimalPolynomial[(3 + Sqrt[2])/7, x]").unwrap(),
      "1 - 6*x + 7*x^2"
    );
  }

  // The reciprocal of an algebraic number (e.g. Cos[Pi/4] = Sqrt[2]^-1) has the
  // coefficient-reversed minimal polynomial of the base.
  #[test]
  fn reciprocal_of_algebraic() {
    assert_eq!(
      interpret("MinimalPolynomial[Cos[Pi/4], x]").unwrap(),
      "-1 + 2*x^2"
    );
    assert_eq!(
      interpret("MinimalPolynomial[1/2^(1/3), x]").unwrap(),
      "-1 + 2*x^3"
    );
    assert_eq!(
      interpret("MinimalPolynomial[1/(1 + Sqrt[2]), x]").unwrap(),
      "-1 + 2*x + x^2"
    );
  }

  // A pure-imaginary radical I*Sqrt[n] has the irreducible degree-2 minimal
  // polynomial x^2 + n. Previously the resultant construction returned the
  // non-minimal perfect power (x^2 + n)^2 because no real numeric value was
  // available to pick the irreducible factor.
  #[test]
  fn imaginary_square_root() {
    assert_eq!(
      interpret("MinimalPolynomial[Sqrt[-2], x]").unwrap(),
      "2 + x^2"
    );
    assert_eq!(
      interpret("MinimalPolynomial[I*Sqrt[3], x]").unwrap(),
      "3 + x^2"
    );
    assert_eq!(
      interpret("MinimalPolynomial[Sqrt[-8], x]").unwrap(),
      "8 + x^2"
    );
  }

  // The one-argument form returns the minimal polynomial as a pure function
  // of #1 (verified against wolframscript), e.g. Sqrt[2] -> -2 + #1^2 &.
  #[test]
  fn pure_function_form() {
    assert_eq!(
      interpret("MinimalPolynomial[Sqrt[2]]").unwrap(),
      "-2 + #1^2 & "
    );
    assert_eq!(
      interpret("MinimalPolynomial[GoldenRatio]").unwrap(),
      "-1 - #1 + #1^2 & "
    );
    assert_eq!(interpret("MinimalPolynomial[3]").unwrap(), "-3 + #1 & ");
    assert_eq!(
      interpret("MinimalPolynomial[Sqrt[2] + Sqrt[3]]").unwrap(),
      "1 - 10*#1^2 + #1^4 & "
    );
  }

  #[test]
  fn negative_sqrt() {
    assert_eq!(
      interpret("MinimalPolynomial[-Sqrt[2], x]").unwrap(),
      "-2 + x^2"
    );
  }
}

mod algebraic_integer_q {
  use super::*;

  // Ordinary integers (including 0 and negatives) are algebraic integers.
  #[test]
  fn integers() {
    assert_eq!(interpret("AlgebraicIntegerQ[5]").unwrap(), "True");
    assert_eq!(interpret("AlgebraicIntegerQ[0]").unwrap(), "True");
    assert_eq!(interpret("AlgebraicIntegerQ[-7]").unwrap(), "True");
  }

  // Non-integer rationals are not algebraic integers.
  #[test]
  fn rationals() {
    assert_eq!(interpret("AlgebraicIntegerQ[1/2]").unwrap(), "False");
    assert_eq!(interpret("AlgebraicIntegerQ[2/3]").unwrap(), "False");
  }

  // Radicals and other algebraic numbers with a monic minimal polynomial.
  #[test]
  fn algebraic_integers() {
    assert_eq!(interpret("AlgebraicIntegerQ[Sqrt[2]]").unwrap(), "True");
    assert_eq!(interpret("AlgebraicIntegerQ[I]").unwrap(), "True");
    assert_eq!(interpret("AlgebraicIntegerQ[GoldenRatio]").unwrap(), "True");
    assert_eq!(
      interpret("AlgebraicIntegerQ[(1 + Sqrt[5])/2]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AlgebraicIntegerQ[Sqrt[2] + Sqrt[3]]").unwrap(),
      "True"
    );
    assert_eq!(interpret("AlgebraicIntegerQ[2^(1/3)]").unwrap(), "True");
    assert_eq!(interpret("AlgebraicIntegerQ[Sqrt[-3]]").unwrap(), "True");
  }

  // Algebraic numbers whose minimal polynomial is not monic.
  #[test]
  fn non_algebraic_integers() {
    assert_eq!(interpret("AlgebraicIntegerQ[Sqrt[2]/2]").unwrap(), "False");
    assert_eq!(interpret("AlgebraicIntegerQ[Sqrt[2]/3]").unwrap(), "False");
  }

  // Transcendentals, free symbols, and inexact numbers are not algebraic
  // integers.
  #[test]
  fn non_algebraic() {
    assert_eq!(interpret("AlgebraicIntegerQ[Pi]").unwrap(), "False");
    assert_eq!(interpret("AlgebraicIntegerQ[x]").unwrap(), "False");
    assert_eq!(interpret("AlgebraicIntegerQ[3.5]").unwrap(), "False");
    assert_eq!(interpret("AlgebraicIntegerQ[2.0]").unwrap(), "False");
  }
}

mod find_instance {
  use super::*;

  #[test]
  fn simple_equation() {
    assert_eq!(
      interpret("FindInstance[x^2 == 4, x]").unwrap(),
      "{{x -> 2}}"
    );
  }

  #[test]
  fn multiple_solutions() {
    assert_eq!(
      interpret("FindInstance[x^2 == 4, x, 3]").unwrap(),
      "{{x -> -2}, {x -> 2}}"
    );
  }

  #[test]
  fn quadratic() {
    assert_eq!(
      interpret("FindInstance[x^2 - 5 x + 6 == 0, x]").unwrap(),
      "{{x -> 3}}"
    );
  }

  #[test]
  fn two_variable_equation() {
    assert_eq!(
      interpret("FindInstance[x^2 + y^2 == 1, {x, y}]").unwrap(),
      "{{x -> -1, y -> 0}}"
    );
  }

  #[test]
  fn integer_domain_inequality() {
    assert_eq!(
      interpret("FindInstance[x > 3 && x < 5, x, Integers]").unwrap(),
      "{{x -> 4}}"
    );
  }

  #[test]
  fn inequality_far_from_the_origin() {
    assert_eq!(
      interpret("FindInstance[x > 1000, x]").unwrap(),
      "{{x -> 1001}}"
    );
    assert_eq!(
      interpret("FindInstance[x < -1000, x]").unwrap(),
      "{{x -> -1001}}"
    );
    assert_eq!(
      interpret("FindInstance[2574.175 - 96.95 x >= 10711.575 - 41 x, x]")
        .unwrap(),
      "{{x -> -145.44057193923146}}"
    );
  }

  #[test]
  fn linear_system_over_the_reals() {
    // Equations eliminate variables; the largest slack of the strict
    // inequalities centers the instance.
    assert_eq!(
      interpret(
        "FindInstance[{x + y == 2, x > 0, y > 0, x < 1}, {x, y}, Reals]"
      )
      .unwrap(),
      "{{x -> 1/2, y -> 3/2}}"
    );
    assert_eq!(
      interpret("FindInstance[x > 3 && x < 10, x]").unwrap(),
      "{{x -> 13/2}}"
    );
    // A non-strict bound may be met with equality.
    assert_eq!(interpret("FindInstance[x >= 3, x]").unwrap(), "{{x -> 3}}");
    assert_eq!(
      interpret("FindInstance[x >= 2.5, x]").unwrap(),
      "{{x -> 2.5}}"
    );
  }

  #[test]
  fn linear_system_instances_satisfy_it() {
    clear_state();
    assert_eq!(
      interpret(
        "cs = {a + 2 b + c == 10, a - b == 1, a > 0, b > 0, c > 0}; \
         s = FindInstance[cs, {a, b, c}, Reals, 4]; \
         {Length[s], And @@ (And @@ cs /. s)}"
      )
      .unwrap(),
      "{4, True}"
    );
    assert_eq!(
      interpret(
        "cs = {0.5 x + y < 1, x > 0.1, y > 0}; \
         s = FindInstance[cs, {x, y}, 3]; \
         {Length[s], And @@ (And @@ cs /. s)}"
      )
      .unwrap(),
      "{3, True}"
    );
  }

  #[test]
  fn inequality_chain_with_symbolic_bounds() {
    clear_state();
    assert_eq!(
      interpret(
        "cs = Inequality[a - 3, Less, b, LessEqual, a + 4] && c == b + 2; \
         s = FindInstance[cs, {a, b, c}, Reals, 5]; \
         {Length[s], Length[Union[s]], And @@ (cs /. s)}"
      )
      .unwrap(),
      "{5, 5, True}"
    );
  }

  #[test]
  fn unbounded_region_gives_requested_count() {
    clear_state();
    assert_eq!(
      interpret(
        "s = FindInstance[x == 1 && y > 2 x, {x, y}, Reals, 4]; \
         {Length[s], Length[Union[s]], And @@ (x == 1 && y > 2 x /. s)}"
      )
      .unwrap(),
      "{4, 4, True}"
    );
  }

  #[test]
  fn disjunction_of_linear_systems() {
    clear_state();
    assert_eq!(
      interpret(
        "cs = (a < -5 && b == 2) || (a > 1 && (b > a || b < -a)); \
         s = FindInstance[cs, {a, b}, Reals, 5]; \
         {Length[s], Length[Union[s]], And @@ (cs /. s)}"
      )
      .unwrap(),
      "{5, 5, True}"
    );
    assert_eq!(
      interpret("FindInstance[(x > 1 && x < 0) || (x > 5 && x < 4), x, Reals]")
        .unwrap(),
      "{}"
    );
  }

  #[test]
  fn infeasible_linear_system_has_no_instance() {
    assert_eq!(interpret("FindInstance[x > 1 && x < 1, x]").unwrap(), "{}");
    assert_eq!(
      interpret("FindInstance[{x + y < 1, x + y > 2}, {x, y}]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn boolean_instances() {
    assert_eq!(
      interpret(
        "FindInstance[Xor[p, q] && Implies[p, r], {p, q, r}, Booleans, 3]"
      )
      .unwrap(),
      "{{p -> True, q -> False, r -> True}, \
{p -> False, q -> True, r -> True}, {p -> False, q -> True, r -> False}}"
    );
    assert_eq!(
      interpret("FindInstance[(p || q) && !p, {p, q}]").unwrap(),
      "{{p -> False, q -> True}}"
    );
    assert_eq!(
      interpret("FindInstance[p && !p, {p}, Booleans]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn boolean_equations_over_booleans() {
    // A list of equations between truth values, on indexed variables.
    assert_eq!(
      interpret(
        "FindInstance[{q[1] == (q[2] && !q[3]), q[2] == (q[1] || q[3]), \
         q[3] == Implies[q[1], q[2]]}, {q[1], q[2], q[3]}, Booleans]"
      )
      .unwrap(),
      "{{q[1] -> False, q[2] -> True, q[3] -> True}}"
    );
    assert_eq!(
      interpret(
        "FindInstance[{a == (b || c), b == !a, c == (a && b)}, {a, b, c}, \
         Booleans, 3]"
      )
      .unwrap(),
      "{}"
    );
  }

  #[test]
  fn non_boolean_system_over_booleans() {
    clear_state();
    assert_eq!(
      interpret("FindInstance[p || q, p, Booleans, 2]").unwrap(),
      "FindInstance[p || q, p, Booleans, 2]"
    );
    assert!(woxi::get_captured_warnings().iter().any(|w| w
      == "FindInstance::boolv: The system is not Boolean valued at {p -> False}."));
  }

  #[test]
  fn inequality_raises_no_solve_message() {
    clear_state();
    interpret("FindInstance[2574.175 - 96.95 x >= 10711.575 - 41 x, x]")
      .unwrap();
    assert!(
      !woxi::get_captured_warnings()
        .iter()
        .any(|w| w.contains("Solve::naqs"))
    );
  }

  #[test]
  fn no_solution() {
    assert_eq!(
      interpret("FindInstance[x^2 == -1, x, Reals]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn single_var_in_list() {
    assert_eq!(
      interpret("FindInstance[x^2 == 9, {x}]").unwrap(),
      "{{x -> 3}}"
    );
  }

  // Three or more variables are searched by walking each one outwards from
  // zero, so the small instance is the one that turns up first — the same
  // one wolframscript reports.
  #[test]
  fn many_variables_find_the_small_instance() {
    assert_eq!(
      interpret(
        "FindInstance[x^5 + y^5 + z^5 == w^5 && x > 0, {x, y, z, w}, \
         Integers]"
      )
      .unwrap(),
      "{{x -> 1, y -> 0, z -> 0, w -> 1}}"
    );
    assert_eq!(
      interpret("FindInstance[x^3 + y^3 == z^3 && x > 0, {x, y, z}, Integers]")
        .unwrap(),
      "{{x -> 1, y -> 0, z -> 1}}"
    );
  }

  #[test]
  fn unsolved_search_stays_unevaluated() {
    // When neither Solve nor the bounded search can decide, FindInstance
    // must NOT claim `{}` (provably empty) — it stays unevaluated. Euler's
    // sum-of-powers conjecture needs 27^5+84^5+110^5+133^5 == 144^5, far
    // outside the search radius; returning `{}` caused a spurious
    // Part::partw in eulers_sum_of_powers_conjecture.wls.
    assert_eq!(
      interpret(
        "FindInstance[x0^5 + x1^5 + x2^5 + x3^5 == y^5 && x0 > 0 && \
         x1 > 0 && x2 > 0 && x3 > 0, {x0, x1, x2, x3, y}, Integers]"
      )
      .unwrap(),
      "FindInstance[x0^5 + x1^5 + x2^5 + x3^5 == y^5 && x0 > 0 && x1 > 0 \
       && x2 > 0 && x3 > 0, {x0, x1, x2, x3, y}, Integers]"
    );
  }
}

mod find_sequence_function {
  use super::*;

  // wolframscript-verified forms of short and geometric sequences.
  #[test]
  fn linear_and_geometric_forms() {
    for (data, expected) in [
      ("{3, 1}", "3 - 2*(-1 + n)"),
      ("{2, 4, 6}", "2 + 2*(-1 + n)"),
      ("{1/2, 3/2, 5/2}", "-1/2 + n"),
      ("{5, 5, 5}", "5"),
      ("{3, 1, -1, -3}", "5 - 2*n"),
      ("{x, y}", "x + (-1 + n)*(-x + y)"),
      ("{1, 2, 4, 8}", "2^(-1 + n)"),
      ("{2, 6, 18, 54}", "2*3^(-1 + n)"),
      ("{1, 3, 9}", "3^(-1 + n)"),
      ("{2, -6, 18}", "2*(-3)^(-1 + n)"),
      ("{1, -2, 4, -8}", "-((-1)^n*2^(-1 + n))"),
      ("{3, -3, 3, -3}", "-3*(-1)^n"),
      ("{-2, 4, -8, 16}", "(-2)^n"),
    ] {
      assert_eq!(
        interpret(&format!("FindSequenceFunction[{data}, n]")).unwrap(),
        expected,
        "{data}"
      );
    }
    assert_eq!(
      interpret("FindSequenceFunction[{1, 3}]").unwrap(),
      "1 + 2*(-1 + #1) & "
    );
  }

  // Too few terms for the polynomial, or terms that are not exact numbers:
  // the call stays unevaluated.
  #[test]
  fn unfound_sequences_stay_unevaluated() {
    for code in [
      "FindSequenceFunction[{1, 4, 9}, n]",
      "FindSequenceFunction[{x, y, z}]",
      "FindSequenceFunction[{1.5, 2.5, 3.5}]",
      "FindSequenceFunction[{1}]",
      "FindSequenceFunction[{}]",
    ] {
      assert_eq!(interpret(code).unwrap(), code);
    }
  }

  // A value for the variable gives the term there; anything but a list of
  // terms is FindSequenceFunction::list.
  #[test]
  fn value_argument_and_non_list_data() {
    assert_eq!(
      interpret("FindSequenceFunction[{1, 2, 3}, 10^20]").unwrap(),
      "100000000000000000000"
    );
    assert_eq!(
      interpret("FindSequenceFunction[{x, y}, 3]").unwrap(),
      "x + 2*(-x + y)"
    );
    let result = interpret_with_stdout("FindSequenceFunction[x, y]").unwrap();
    assert_eq!(result.result, "FindSequenceFunction[x, y]");
    assert_eq!(
      result.warnings,
      vec![
        "FindSequenceFunction::list: List expected at position 1 in \
         FindSequenceFunction[x, y]."
      ]
    );
    // A rational in the message is typeset in 2D, as wolframscript does.
    let result = interpret_with_stdout("FindSequenceFunction[1/2]").unwrap();
    assert_eq!(result.result, "FindSequenceFunction[1/2]");
    assert_eq!(
      result.warnings,
      vec![format!(
        "{0}1\nFindSequenceFunction::list: List expected at position 1 in \
         FindSequenceFunction[-].\n{0}2",
        " ".repeat(80)
      )]
    );
  }

  #[test]
  fn linear_sequence() {
    assert_eq!(
      interpret("FindSequenceFunction[{1, 2, 3, 4, 5}, n]").unwrap(),
      "n"
    );
  }

  #[test]
  fn squares() {
    assert_eq!(
      interpret("FindSequenceFunction[{1, 4, 9, 16, 25}, n]").unwrap(),
      "n^2"
    );
  }

  #[test]
  fn operator_form_applied() {
    // One-argument operator form: FindSequenceFunction[seq][k] is the k-th term.
    assert_eq!(
      interpret("FindSequenceFunction[{1, 4, 9, 16, 25}][6]").unwrap(),
      "36"
    );
  }

  #[test]
  fn operator_form_mapped() {
    // Operator form composes with Map (`/@`).
    assert_eq!(
      interpret("FindSequenceFunction[{1, 2, 4, 7, 11}] /@ Range[6]").unwrap(),
      "{1, 2, 4, 7, 11, 16}"
    );
  }

  #[test]
  fn cubes() {
    assert_eq!(
      interpret("FindSequenceFunction[{1, 8, 27, 64, 125}, n]").unwrap(),
      "n^3"
    );
  }

  #[test]
  fn constant() {
    assert_eq!(
      interpret("FindSequenceFunction[{5, 5, 5, 5}, n]").unwrap(),
      "5"
    );
  }

  #[test]
  fn powers_of_2() {
    assert_eq!(
      interpret("FindSequenceFunction[{2, 4, 8, 16, 32}, n]").unwrap(),
      "2^n"
    );
  }

  #[test]
  fn powers_of_3() {
    assert_eq!(
      interpret("FindSequenceFunction[{3, 9, 27, 81, 243}, n]").unwrap(),
      "3^n"
    );
  }

  #[test]
  fn factorial() {
    assert_eq!(
      interpret("FindSequenceFunction[{1, 2, 6, 24, 120}, n]").unwrap(),
      "n!"
    );
  }

  #[test]
  fn triangular_numbers() {
    // (n*(1+n))/2 expanded form
    assert_eq!(
      interpret("FindSequenceFunction[{1, 3, 6, 10, 15}, n]").unwrap(),
      "n/2 + n^2/2"
    );
  }

  #[test]
  fn formula_is_correct() {
    // Verify the found formula gives correct values by substitution
    assert_eq!(
      interpret("FindSequenceFunction[{1, 4, 9, 16, 25}, n] /. n -> 6")
        .unwrap(),
      "36"
    );
  }
}

mod horner_form {
  use super::*;

  #[test]
  fn basic_univariate() {
    assert_eq!(
      interpret("HornerForm[11 x^3 - 4 x^2 + 7 x + 2]").unwrap(),
      "2 + x*(7 + x*(-4 + 11*x))"
    );
  }

  #[test]
  fn explicit_variable() {
    assert_eq!(
      interpret("HornerForm[a + b x + c x^2, x]").unwrap(),
      "a + x*(b + c*x)"
    );
  }

  #[test]
  fn constant() {
    assert_eq!(interpret("HornerForm[5]").unwrap(), "5");
  }

  #[test]
  fn zero() {
    assert_eq!(interpret("HornerForm[0]").unwrap(), "0");
  }

  #[test]
  fn single_variable() {
    assert_eq!(interpret("HornerForm[x]").unwrap(), "x");
  }

  #[test]
  fn monomial() {
    assert_eq!(interpret("HornerForm[x^3]").unwrap(), "x^3");
  }

  #[test]
  fn linear_polynomial() {
    assert_eq!(interpret("HornerForm[x + 2]").unwrap(), "2 + x");
  }

  #[test]
  fn non_polynomial() {
    assert_eq!(interpret("HornerForm[Sin[x]]").unwrap(), "Sin[x]");
  }

  #[test]
  fn degree_four() {
    assert_eq!(
      interpret("HornerForm[x^4 + 2 x^3 - x + 5]").unwrap(),
      "5 + x*(-1 + x^2*(2 + x))"
    );
  }

  #[test]
  fn univariate_in_a() {
    assert_eq!(
      interpret("HornerForm[a^2 + 3 a + 1]").unwrap(),
      "1 + a*(3 + a)"
    );
  }

  #[test]
  fn multivariate_explicit_x() {
    assert_eq!(
      interpret("HornerForm[x^2 + 2 x y + y^2, x]").unwrap(),
      "y^2 + x*(x + 2*y)"
    );
  }

  #[test]
  fn multivariate_explicit_y() {
    assert_eq!(
      interpret("HornerForm[x^2 + 2 x y + y^2, y]").unwrap(),
      "x^2 + y*(2*x + y)"
    );
  }

  #[test]
  fn unrelated_variable() {
    assert_eq!(
      interpret("HornerForm[3 x^2 + 2 x + 1, y]").unwrap(),
      "1 + 2*x + 3*x^2"
    );
  }

  #[test]
  fn rational_function() {
    let result =
      interpret("HornerForm[(11 x^3 - 4 x^2 + 7 x + 2)/(x^2 - 3 x + 1)]")
        .unwrap();
    assert_eq!(result, "(2 + x*(7 + x*(-4 + 11*x)))/(1 + (-3 + x)*x)");
  }

  #[test]
  fn all_numeric_coefficients() {
    assert_eq!(
      interpret("HornerForm[1 + 2 x + 3 x^2 + 4 x^3]").unwrap(),
      "1 + x*(2 + x*(3 + 4*x))"
    );
  }

  #[test]
  fn quadratic() {
    assert_eq!(
      interpret("HornerForm[x^2 + 5 x + 6]").unwrap(),
      "6 + x*(5 + x)"
    );
  }
}

mod function_expand {
  use super::*;

  #[test]
  fn pochhammer() {
    assert_eq!(
      interpret("FunctionExpand[Pochhammer[a, n]]").unwrap(),
      "Gamma[a + n]/Gamma[a]"
    );
  }

  // The incomplete Gamma of a positive integer order is elementary. Wolfram
  // writes the sum over its common denominator, and Rubi's exponential rules
  // depend on the expansion happening at all: `Int[x E^x, x]` is
  // `Simplify[FunctionExpand[Gamma[2, -x]]]`.
  #[test]
  fn incomplete_gamma_of_integer_order() {
    assert_eq!(interpret("FunctionExpand[Gamma[1, z]]").unwrap(), "E^(-z)");
    assert_eq!(
      interpret("FunctionExpand[Gamma[2, z]]").unwrap(),
      "(z + z^2)/(E^z*z)"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[3, z]]").unwrap(),
      "(2*z + 2*z^2 + z^3)/(E^z*z)"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[5, z]]").unwrap(),
      "(24*z + 24*z^2 + 12*z^3 + 4*z^4 + z^5)/(E^z*z)"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[2, -x]]").unwrap(),
      "-((E^x*(-x + x^2))/x)"
    );
    assert_eq!(interpret("FunctionExpand[Gamma[2, 3]]").unwrap(), "4/E^3");
    // A symbolic order has no closed form at all, so it stays put.
    assert_eq!(
      interpret("FunctionExpand[Gamma[n, z]]").unwrap(),
      "Gamma[n, z]"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[1/3, z]]").unwrap(),
      "Gamma[1/3, z]"
    );
  }

  // Order zero is the exponential integral instead: `Gamma[0, z]` is
  // `-Ei[-z] - Log[z] + (Log[-z] - Log[-1/z])/2`, where the halved logarithm
  // difference is the branch-cut correction that makes the identity hold off
  // the positive real axis — on it the logarithms cancel, leaving the bare
  // `-ExpIntegralEi`.
  #[test]
  fn incomplete_gamma_of_order_zero() {
    assert_eq!(
      interpret("FunctionExpand[Gamma[0, z]]").unwrap(),
      "(-Log[-z^(-1)] + Log[-z])/2 - ExpIntegralEi[-z] - Log[z]"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[0, -z]]").unwrap(),
      "(-Log[z^(-1)] + Log[z])/2 - ExpIntegralEi[z] - Log[-z]"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[0, 2]]").unwrap(),
      "-ExpIntegralEi[-2]"
    );
  }

  // Every negative order follows from order zero through the recurrence
  // `Gamma[a, z] = (Gamma[a + 1, z] - z^a E^-z)/a`, adding one elementary
  // term per step: `Gamma[-1, z]` is `E^-z/z - Gamma[0, z]`.
  #[test]
  fn incomplete_gamma_of_negative_order() {
    assert_eq!(
      interpret("FunctionExpand[Gamma[-1, z]]").unwrap(),
      "1/(E^z*z) + (Log[-z^(-1)] - Log[-z])/2 + ExpIntegralEi[-z] + Log[z]"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[-2, z]]").unwrap(),
      "(1/(E^z*z^2) - 1/(E^z*z) + (-Log[-z^(-1)] + Log[-z])/2 \
       - ExpIntegralEi[-z] - Log[z])/2"
    );
    // Each step is the recurrence applied to the one above it.
    for order in 1..=4 {
      assert_eq!(
        interpret(&format!(
          "Simplify[FunctionExpand[Gamma[{}, z]] \
           - (FunctionExpand[Gamma[{}, z]] - z^{} E^-z)/{}]",
          -order,
          1 - order,
          -order,
          -order
        ))
        .unwrap(),
        "0",
        "the Gamma[{}, z] expansion should satisfy the recurrence",
        -order
      );
    }
  }

  // A half-integer order is the complementary error function rather than the
  // exponential integral — `Gamma[1/2, z]` is `Sqrt[Pi] Erfc[Sqrt[z]]`, which
  // Wolfram writes out as `Sqrt[Pi] (1 - Erf[Sqrt[z]])` — and the same
  // recurrence walks from there to every other half-integer.
  #[test]
  fn incomplete_gamma_of_half_integer_order() {
    assert_eq!(
      interpret("FunctionExpand[Gamma[1/2, z]]").unwrap(),
      "Sqrt[Pi]*(1 - Erf[Sqrt[z]])"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[3/2, z]]").unwrap(),
      "Sqrt[z]/E^z + (Sqrt[Pi]*(1 - Erf[Sqrt[z]]))/2"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[-1/2, z]]").unwrap(),
      "-2*(-(1/(E^z*Sqrt[z])) + Sqrt[Pi]*(1 - Erf[Sqrt[z]]))"
    );
    // Every step satisfies the recurrence it was built from.
    for numerator in [-5, -3, -1, 3, 5, 7] {
      assert_eq!(
        interpret(&format!(
          "Simplify[FunctionExpand[Gamma[{numerator}/2, z]] \
           - (FunctionExpand[Gamma[{}/2, z]] - z^({numerator}/2) E^-z) \
           / ({numerator}/2)]",
          numerator + 2
        ))
        .unwrap(),
        "0",
        "the Gamma[{numerator}/2, z] expansion should satisfy the recurrence"
      );
    }
  }

  // ExpIntegralE[n, z] is z^(n-1) Gamma[1 - n, z]: an integer or half-integer
  // order goes on to expand that incomplete Gamma, a symbolic one stops there.
  #[test]
  fn generalized_exponential_integral() {
    assert_eq!(
      interpret("FunctionExpand[ExpIntegralE[1, z]]").unwrap(),
      interpret("FunctionExpand[Gamma[0, z]]").unwrap()
    );
    assert_eq!(
      interpret("FunctionExpand[ExpIntegralE[1, 2]]").unwrap(),
      "-ExpIntegralEi[-2]"
    );
    assert_eq!(
      interpret("FunctionExpand[ExpIntegralE[0, z]]").unwrap(),
      "1/(E^z*z)"
    );
    assert_eq!(
      interpret("FunctionExpand[ExpIntegralE[2, z]]").unwrap(),
      "z*(1/(E^z*z) + (Log[-z^(-1)] - Log[-z])/2 + ExpIntegralEi[-z] + Log[z])"
    );
    assert_eq!(
      interpret("FunctionExpand[ExpIntegralE[1/2, z]]").unwrap(),
      "(Sqrt[Pi]*(1 - Erf[Sqrt[z]]))/Sqrt[z]"
    );
    assert_eq!(
      interpret("FunctionExpand[ExpIntegralE[n, z]]").unwrap(),
      "z^(-1 + n)*Gamma[1 - n, z]"
    );
    // The expansions agree numerically with the function they came from.
    for order in 1..=4 {
      assert_eq!(
        interpret(&format!(
          "Round[10^12 N[(FunctionExpand[ExpIntegralE[{order}, z]] \
           /. z -> 13/10) - ExpIntegralE[{order}, 1.3]]]"
        ))
        .unwrap(),
        "0",
        "the E_{order} expansion should agree with ExpIntegralE"
      );
    }
  }

  #[test]
  fn beta() {
    assert_eq!(
      interpret("FunctionExpand[Beta[a, b]]").unwrap(),
      "(Gamma[a]*Gamma[b])/Gamma[a + b]"
    );
  }

  // Squared-modulus identity: Abs[z]^(2m) → (Re[z]^2 + Im[z]^2)^m. Odd powers
  // keep the Abs.
  #[test]
  fn abs_squared() {
    assert_eq!(
      interpret("FunctionExpand[Abs[x]^2]").unwrap(),
      "Im[x]^2 + Re[x]^2"
    );
    assert_eq!(
      interpret("FunctionExpand[Abs[x]^4]").unwrap(),
      "(Im[x]^2 + Re[x]^2)^2"
    );
    assert_eq!(interpret("FunctionExpand[Abs[x]^3]").unwrap(), "Abs[x]^3");
    assert_eq!(interpret("FunctionExpand[Abs[3]^2]").unwrap(), "9");
  }

  // Re/Im distribute over a sum, so a composite modulus expands fully.
  #[test]
  fn abs_squared_of_sum() {
    assert_eq!(
      interpret("FunctionExpand[Abs[x + y]^2]").unwrap(),
      "(Im[x] + Im[y])^2 + (Re[x] + Re[y])^2"
    );
  }

  #[test]
  fn re_im_distribute_over_plus() {
    assert_eq!(
      interpret("FunctionExpand[Re[x + y]]").unwrap(),
      "Re[x] + Re[y]"
    );
    assert_eq!(
      interpret("FunctionExpand[Im[a + b + c]]").unwrap(),
      "Im[a] + Im[b] + Im[c]"
    );
  }

  // FactorialPower[x, n] with integer n is the falling factorial
  // x (x-1) … (x-n+1).
  #[test]
  fn factorial_power_integer_n() {
    assert_eq!(
      interpret("FunctionExpand[FactorialPower[x, 3]]").unwrap(),
      "(-2 + x)*(-1 + x)*x"
    );
    assert_eq!(
      interpret("FunctionExpand[FactorialPower[x, 4]]").unwrap(),
      "(-3 + x)*(-2 + x)*(-1 + x)*x"
    );
    assert_eq!(
      interpret("FunctionExpand[FactorialPower[x, 0]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("FunctionExpand[FactorialPower[x, 1]]").unwrap(),
      "x"
    );
    assert_eq!(
      interpret("FunctionExpand[FactorialPower[5, 3]]").unwrap(),
      "60"
    );
  }

  // The step-h form x (x-h) … (x-(n-1)h) for a numeric step.
  #[test]
  fn factorial_power_numeric_step() {
    assert_eq!(
      interpret("FunctionExpand[FactorialPower[y, 2, 3]]").unwrap(),
      "(-3 + y)*y"
    );
    assert_eq!(
      interpret("FunctionExpand[FactorialPower[a, 3, 2]]").unwrap(),
      "(-4 + a)*(-2 + a)*a"
    );
  }

  // A symbolic n expands to the Gamma-function ratio.
  #[test]
  fn factorial_power_symbolic_n() {
    assert_eq!(
      interpret("FunctionExpand[FactorialPower[x, n]]").unwrap(),
      "Gamma[1 + x]/Gamma[1 - n + x]"
    );
  }

  // Multinomial[a1, …, ak] → Gamma[1 + Σ ai] / ∏ Gamma[1 + ai].
  #[test]
  fn multinomial_symbolic() {
    assert_eq!(
      interpret("FunctionExpand[Multinomial[a, b, c]]").unwrap(),
      "Gamma[1 + a + b + c]/(Gamma[1 + a]*Gamma[1 + b]*Gamma[1 + c])"
    );
    assert_eq!(
      interpret("FunctionExpand[Multinomial[a, b]]").unwrap(),
      "Gamma[1 + a + b]/(Gamma[1 + a]*Gamma[1 + b])"
    );
  }

  // A single argument collapses to 1; all-integer arguments evaluate directly.
  #[test]
  fn multinomial_edge_cases() {
    assert_eq!(interpret("FunctionExpand[Multinomial[n]]").unwrap(), "1");
    assert_eq!(
      interpret("FunctionExpand[Multinomial[2, 3]]").unwrap(),
      "10"
    );
  }

  #[test]
  fn binomial_n_2() {
    assert_eq!(
      interpret("FunctionExpand[Binomial[n, 2]]").unwrap(),
      "((-1 + n)*n)/2"
    );
  }

  #[test]
  fn haversine() {
    assert_eq!(
      interpret("FunctionExpand[Haversine[x]]").unwrap(),
      "(1 - Cos[x])/2"
    );
  }

  #[test]
  fn inverse_haversine() {
    assert_eq!(
      interpret("FunctionExpand[InverseHaversine[x]]").unwrap(),
      "2*ArcSin[Sqrt[x]]"
    );
  }

  // Trig of an integer multiple of an inverse trig expands to a polynomial via
  // the multiple-angle (Chebyshev) identities.
  #[test]
  fn trig_of_multiple_inverse_trig() {
    assert_eq!(
      interpret("FunctionExpand[Cos[2 ArcSin[x]]]").unwrap(),
      "1 - 2*x^2"
    );
    assert_eq!(
      interpret("FunctionExpand[Cos[2 ArcCos[x]]]").unwrap(),
      "-1 + 2*x^2"
    );
    assert_eq!(
      interpret("FunctionExpand[Sin[3 ArcSin[x]]]").unwrap(),
      "3*x - 4*x^3"
    );
    assert_eq!(
      interpret("FunctionExpand[Cos[3 ArcCos[x]]]").unwrap(),
      "-3*x + 4*x^3"
    );
    assert_eq!(
      interpret("FunctionExpand[Cos[4 ArcCos[x]]]").unwrap(),
      "1 - 8*x^2 + 8*x^4"
    );
    assert_eq!(
      interpret("FunctionExpand[Sin[5 ArcSin[x]]]").unwrap(),
      "5*x - 20*x^3 + 16*x^5"
    );
    assert_eq!(
      interpret("FunctionExpand[Cos[4 ArcSin[x]]]").unwrap(),
      "1 - 8*x^2 + 8*x^4"
    );
  }

  // Expansions that leave a square root get the radical split the way
  // wolframscript does, since FunctionExpand assumes nothing about the sign
  // of the parts: Sqrt[1 - x^2] becomes Sqrt[1-x] Sqrt[1+x].
  #[test]
  fn sqrt_producing_cases_split_the_radical() {
    assert_eq!(
      interpret("FunctionExpand[Sin[2 ArcSin[x]]]").unwrap(),
      "2*Sqrt[1 - x]*x*Sqrt[1 + x]"
    );
    assert_eq!(
      interpret("FunctionExpand[Sin[2 ArcCos[x]]]").unwrap(),
      "2*Sqrt[1 - x]*x*Sqrt[1 + x]"
    );
  }

  // FunctionExpand splits a Sqrt of a difference of squares on its own too,
  // recursing so Sqrt[1 - x^4] fully factors.
  #[test]
  fn sqrt_of_square_difference_splits() {
    assert_eq!(
      interpret("FunctionExpand[Sqrt[1 - x^2]]").unwrap(),
      "Sqrt[1 - x]*Sqrt[1 + x]"
    );
    assert_eq!(
      interpret("FunctionExpand[Sqrt[4 - x^2]]").unwrap(),
      "Sqrt[2 - x]*Sqrt[2 + x]"
    );
    assert_eq!(
      interpret("FunctionExpand[Sqrt[1 - x^4]]").unwrap(),
      "Sqrt[1 - x]*Sqrt[1 + x]*Sqrt[1 + x^2]"
    );
    // When the squared term's coefficient is not a perfect square the
    // radicand is scaled by its squarefree part, and the scale stays outside.
    assert_eq!(
      interpret("FunctionExpand[Sqrt[1 - 2 x^2]]").unwrap(),
      "(Sqrt[Sqrt[2] - 2*x]*Sqrt[Sqrt[2] + 2*x])/Sqrt[2]"
    );
    assert_eq!(
      interpret("FunctionExpand[Sqrt[3 - 5 x^2]]").unwrap(),
      "(Sqrt[Sqrt[15] - 5*x]*Sqrt[Sqrt[15] + 5*x])/Sqrt[5]"
    );
    assert_eq!(
      interpret("FunctionExpand[Sqrt[1 - 8 x^2]]").unwrap(),
      "(Sqrt[Sqrt[2] - 4*x]*Sqrt[Sqrt[2] + 4*x])/Sqrt[2]"
    );
    assert_eq!(
      interpret("FunctionExpand[Sqrt[1 - x^2/2]]").unwrap(),
      "(Sqrt[Sqrt[2] - x]*Sqrt[Sqrt[2] + x])/Sqrt[2]"
    );
    // A constant that divides out into a perfect square comes out front.
    assert_eq!(
      interpret("FunctionExpand[Sqrt[3 - 12 x^2]]").unwrap(),
      "Sqrt[3]*Sqrt[1 - 2*x]*Sqrt[1 + 2*x]"
    );
    assert_eq!(
      interpret("FunctionExpand[Sqrt[1/4 - x^2]]").unwrap(),
      "(Sqrt[1 - 2*x]*Sqrt[1 + 2*x])/2"
    );
    // Both coefficients square: no scaling at all.
    assert_eq!(
      interpret("FunctionExpand[Sqrt[4 - 9 x^2]]").unwrap(),
      "Sqrt[2 - 3*x]*Sqrt[2 + 3*x]"
    );
    assert_eq!(
      interpret("FunctionExpand[Sqrt[6 - 4 x^2]]").unwrap(),
      "Sqrt[Sqrt[6] - 2*x]*Sqrt[Sqrt[6] + 2*x]"
    );
    // The squared term need not be a monomial, and both sides are expanded.
    assert_eq!(
      interpret("FunctionExpand[Sqrt[9 - 4 (x + 1)^2]]").unwrap(),
      "Sqrt[1 - 2*x]*Sqrt[5 + 2*x]"
    );
    assert_eq!(
      interpret("FunctionExpand[Sqrt[1 - 2 Sin[x]^2]]").unwrap(),
      "(Sqrt[Sqrt[2] - 2*Sin[x]]*Sqrt[Sqrt[2] + 2*Sin[x]])/Sqrt[2]"
    );
    // An exact constant that is not rational works the same way.
    assert_eq!(
      interpret("FunctionExpand[Sqrt[Pi - x^2]]").unwrap(),
      "Sqrt[Sqrt[Pi] - x]*Sqrt[Sqrt[Pi] + x]"
    );
  }

  // The split needs a positive constant on one side and a square (or fourth
  // power) of a single expression on the other — wolframscript leaves every
  // other shape alone, and so does Woxi.
  #[test]
  fn sqrt_of_square_difference_leaves_other_radicands_alone() {
    for code in [
      // The sign of the leading term is unknown.
      "FunctionExpand[Sqrt[x^2 - 1]]",
      "FunctionExpand[Sqrt[x^2 - y^2]]",
      // Several symbolic factors, or a higher power.
      "FunctionExpand[Sqrt[1 - x^2 y^2]]",
      "FunctionExpand[Sqrt[1 - x^6]]",
      "FunctionExpand[Sqrt[1 - x^8]]",
      // A symbolic coefficient, and an inexact one.
      "FunctionExpand[Sqrt[1 - a x^2]]",
      "FunctionExpand[Sqrt[1.5 - x^2]]",
      // Not a difference at all.
      "FunctionExpand[Sqrt[1 + x^2]]",
    ] {
      let radicand = code
        .trim_start_matches("FunctionExpand[Sqrt[")
        .trim_end_matches("]]");
      assert_eq!(
        interpret(code).unwrap(),
        interpret(&format!("Sqrt[{radicand}]")).unwrap(),
        "{code}"
      );
    }
  }

  #[test]
  fn inverse_gudermannian() {
    // wolframscript: FunctionExpand[InverseGudermannian[x]] gives the standard
    // identity Log[Tan[Pi/4 + x/2]]. Plain InverseGudermannian[x] stays held.
    assert_eq!(
      interpret("FunctionExpand[InverseGudermannian[x]]").unwrap(),
      "Log[Tan[Pi/4 + x/2]]"
    );
    assert_eq!(
      interpret("FunctionExpand[InverseGudermannian[y]]").unwrap(),
      "Log[Tan[Pi/4 + y/2]]"
    );
    // Numeric argument still evaluates to the same value as the direct call.
    let r = interpret("FunctionExpand[InverseGudermannian[0.5]]").unwrap();
    let m = "^0.522238103278440[23]$";
    assert!(regex::Regex::new(m).unwrap().is_match(&r));
  }

  #[test]
  fn inverse_haversine_complex_numeric() {
    // 2 * ArcSin[Sqrt[z]] for complex z must be correctly-rounded to match
    // wolframscript bit-for-bit (regression for mathics
    // numbers/trig.py:723).
    assert_eq!(
      interpret("InverseHaversine[1 + 2.5 I]").unwrap(),
      "1.764589463349829 + 2.3309746530493123*I"
    );
  }

  #[test]
  fn sinc() {
    assert_eq!(interpret("FunctionExpand[Sinc[x]]").unwrap(), "Sin[x]/x");
  }

  // LogisticSigmoid[x] -> 1/(1 + E^(-x)).
  #[test]
  fn logistic_sigmoid() {
    assert_eq!(
      interpret("FunctionExpand[LogisticSigmoid[x]]").unwrap(),
      "(1 + E^(-x))^(-1)"
    );
    assert_eq!(
      interpret("FunctionExpand[LogisticSigmoid[2 x]]").unwrap(),
      "(1 + E^(-2*x))^(-1)"
    );
    assert_eq!(
      interpret("FunctionExpand[LogisticSigmoid[a + b]]").unwrap(),
      "(1 + E^(-a - b))^(-1)"
    );
  }

  #[test]
  fn chebyshev_t() {
    assert_eq!(
      interpret("FunctionExpand[ChebyshevT[n, x]]").unwrap(),
      "Cos[n*ArcCos[x]]"
    );
  }

  #[test]
  fn chebyshev_u() {
    assert_eq!(
      interpret("FunctionExpand[ChebyshevU[n, x]]").unwrap(),
      "Sin[(1 + n)*ArcCos[x]]/(Sqrt[1 - x]*Sqrt[1 + x])"
    );
  }

  #[test]
  fn fibonacci() {
    assert_eq!(
      interpret("FunctionExpand[Fibonacci[n]]").unwrap(),
      "(((1 + Sqrt[5])/2)^n - (2/(1 + Sqrt[5]))^n*Cos[n*Pi])/Sqrt[5]"
    );
  }

  #[test]
  fn lucas_l() {
    assert_eq!(
      interpret("FunctionExpand[LucasL[n]]").unwrap(),
      "((1 + Sqrt[5])/2)^n + (2/(1 + Sqrt[5]))^n*Cos[n*Pi]"
    );
  }

  #[test]
  fn gamma_half() {
    assert_eq!(interpret("FunctionExpand[Gamma[1/2]]").unwrap(), "Sqrt[Pi]");
  }

  // Gamma[A]/Gamma[B] with A - B a positive integer collapses to the rising
  // factorial; a negative difference gives its reciprocal. Expected strings
  // verified against wolframscript.
  #[test]
  fn gamma_ratio() {
    assert_eq!(
      interpret("FunctionExpand[Gamma[n + 1]/Gamma[n]]").unwrap(),
      "n"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[n + 2]/Gamma[n]]").unwrap(),
      "n*(1 + n)"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[n + 3]/Gamma[n]]").unwrap(),
      "n*(1 + n)*(2 + n)"
    );
    // A numeric prefactor survives.
    assert_eq!(
      interpret("FunctionExpand[2 Gamma[n + 1]/Gamma[n]]").unwrap(),
      "2*n"
    );
    // Reciprocal ratio.
    assert_eq!(
      interpret("FunctionExpand[Gamma[n]/Gamma[n + 1]]").unwrap(),
      "n^(-1)"
    );
    assert_eq!(
      interpret("FunctionExpand[Gamma[n]/Gamma[n + 2]]").unwrap(),
      "1/(n*(1 + n))"
    );
    // A lone Gamma is left unchanged (it is only the ratio that collapses).
    assert_eq!(
      interpret("FunctionExpand[Gamma[n + 1]]").unwrap(),
      "Gamma[1 + n]"
    );
  }

  // HarmonicNumber expands to the digamma form; the generalized order gives the
  // Zeta / HurwitzZeta difference. Verified against wolframscript.
  #[test]
  fn harmonic_number() {
    assert_eq!(
      interpret("FunctionExpand[HarmonicNumber[n]]").unwrap(),
      "EulerGamma + PolyGamma[0, 1 + n]"
    );
    assert_eq!(
      interpret("FunctionExpand[HarmonicNumber[m + 1]]").unwrap(),
      "EulerGamma + PolyGamma[0, 2 + m]"
    );
    assert_eq!(
      interpret("FunctionExpand[HarmonicNumber[n, r]]").unwrap(),
      "-HurwitzZeta[r, 1 + n] + Zeta[r]"
    );
    // An integer order reduces the HurwitzZeta to a PolyGamma.
    assert_eq!(
      interpret("FunctionExpand[HarmonicNumber[n, 2]]").unwrap(),
      "Pi^2/6 - PolyGamma[1, 1 + n]"
    );
    assert_eq!(
      interpret("FunctionExpand[HarmonicNumber[n, 3]]").unwrap(),
      "PolyGamma[2, 1 + n]/2 + Zeta[3]"
    );
    // A concrete HarmonicNumber still evaluates numerically.
    assert_eq!(
      interpret("FunctionExpand[HarmonicNumber[5]]").unwrap(),
      "137/60"
    );
  }

  // HurwitzZeta[m, a] with an integer m >= 2 reduces to a PolyGamma.
  #[test]
  fn hurwitz_zeta() {
    assert_eq!(
      interpret("FunctionExpand[HurwitzZeta[2, a]]").unwrap(),
      "PolyGamma[1, a]"
    );
    assert_eq!(
      interpret("FunctionExpand[HurwitzZeta[3, a]]").unwrap(),
      "-1/2*PolyGamma[2, a]"
    );
    assert_eq!(
      interpret("FunctionExpand[HurwitzZeta[4, a]]").unwrap(),
      "PolyGamma[3, a]/6"
    );
    // A symbolic order is left unchanged.
    assert_eq!(
      interpret("FunctionExpand[HurwitzZeta[s, a]]").unwrap(),
      "HurwitzZeta[s, a]"
    );
  }

  // Factorial[n] (n!) expands to the Gamma function.
  #[test]
  fn factorial() {
    assert_eq!(
      interpret("FunctionExpand[Factorial[n]]").unwrap(),
      "Gamma[1 + n]"
    );
    assert_eq!(interpret("FunctionExpand[n!]").unwrap(), "Gamma[1 + n]");
    // A concrete factorial still evaluates numerically.
    assert_eq!(interpret("FunctionExpand[Factorial[5]]").unwrap(), "120");
  }

  // Binomial with a symbolic second argument expands to the Gamma form.
  #[test]
  fn binomial_symbolic_k() {
    assert_eq!(
      interpret("FunctionExpand[Binomial[n, k]]").unwrap(),
      "Gamma[1 + n]/(Gamma[1 + k]*Gamma[1 - k + n])"
    );
  }

  #[test]
  fn catalan_number() {
    assert_eq!(
      interpret("FunctionExpand[CatalanNumber[n]]").unwrap(),
      "(2^(2*n)*Gamma[1/2 + n])/(Sqrt[Pi]*Gamma[2 + n])"
    );
    // A concrete value still evaluates.
    assert_eq!(interpret("FunctionExpand[CatalanNumber[3]]").unwrap(), "5");
  }

  #[test]
  fn subfactorial() {
    assert_eq!(
      interpret("FunctionExpand[Subfactorial[n]]").unwrap(),
      "Gamma[1 + n, -1]/E"
    );
  }

  #[test]
  fn passthrough() {
    // Functions without expansion rules pass through
    assert_eq!(interpret("FunctionExpand[Sin[x]]").unwrap(), "Sin[x]");
  }
}

mod root_objects_are_numeric {
  use super::*;

  // A `Root[…]` object is an exact algebraic number: it keeps its exact form
  // when printed, but it counts as a number wherever one is wanted. Wolfram
  // writes the vertex coordinates of a polyhedron this way when they are not
  // expressible in radicals, and a `Graphics3D` built from them used to drop
  // every face that touched one.
  #[test]
  fn a_root_object_is_numeric() {
    assert_eq!(interpret("NumericQ[Root[#^2 - 2 &, 1]]").unwrap(), "True");
    assert_eq!(
      interpret("NumericQ[Root[1 - 20 #^2 + 80 #^4 &, 1]]").unwrap(),
      "True"
    );
    // A root of a polynomial with symbolic coefficients is not a number.
    assert_eq!(interpret("NumericQ[Root[#^2 - a &, 1]]").unwrap(), "False");
  }

  #[test]
  fn a_root_object_evaluates_where_a_number_is_wanted() {
    let value: f64 = interpret("Root[1 - 20 #^2 + 80 #^4 &, 1] + 0.0")
      .unwrap()
      .parse()
      .expect("should be a number");
    assert!(
      (value - -0.42532540417601994).abs() < 1e-12,
      "expected -0.4253254041760199, got {value}"
    );
    // The whole point: such a coordinate reaches the renderer.
    let svg = interpret(
      "ExportString[Graphics3D[{Polygon[{{0, 0, Root[#^2 - 2 &, 1]}, \
       {1, 0, 0}, {1, 1, 0}}]}, Boxed -> False], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(
      svg.matches("<polygon").count(),
      1,
      "the face must be drawn: {svg}"
    );
  }
}

mod to_radicals {
  use super::*;

  // A root of a cyclotomic polynomial is a root of unity, written as a
  // power of -1; its real and imaginary parts are the cosine and sine.
  #[test]
  fn roots_of_unity() {
    assert_eq!(
      interpret(
        "{Table[ToRadicals[Root[1 + #1 + #1^2 + #1^3 + #1^4 &, k]], {k, 4}], \
         Table[ToRadicals[Root[1 - #1^2 + #1^4 &, k]], {k, 4}]}"
      )
      .unwrap(),
      "{{-(-1)^(1/5), (-1)^(4/5), -(-1)^(3/5), (-1)^(2/5)}, \
       {-(-1)^(1/6), (-1)^(5/6), -(-1)^(5/6), (-1)^(1/6)}}"
    );
    assert_eq!(
      interpret(
        "{Re[(-1)^(2/5)], Im[(-1)^(2/5)], Re[(-1)^(2/5) - (-1)^(3/5)], \
         Im[-(-1)^(1/4)]}"
      )
      .unwrap(),
      "{(-1 + Sqrt[5])/4, Sqrt[5/8 + Sqrt[5]/8], (-1 + Sqrt[5])/2, \
       -(1/Sqrt[2])}"
    );
  }

  #[test]
  fn quadratic() {
    assert_eq!(
      interpret("ToRadicals[Root[#^2 - 3 &, 1]]").unwrap(),
      "-Sqrt[3]"
    );
    assert_eq!(
      interpret("ToRadicals[Root[#^2 - 3 &, 2]]").unwrap(),
      "Sqrt[3]"
    );
  }

  #[test]
  fn quadratic_with_linear() {
    assert_eq!(
      interpret("ToRadicals[Root[#^2 + 3# + 1 &, 1]]").unwrap(),
      "(-3 - Sqrt[5])/2"
    );
    assert_eq!(
      interpret("ToRadicals[Root[#^2 + 3# + 1 &, 2]]").unwrap(),
      "(-3 + Sqrt[5])/2"
    );
  }

  #[test]
  fn cubic_pure() {
    assert_eq!(
      interpret("ToRadicals[Root[#^3 - 2 &, 1]]").unwrap(),
      "2^(1/3)"
    );
  }

  #[test]
  fn quartic_pure() {
    assert_eq!(
      interpret("ToRadicals[Root[#^4 - 2 &, 1]]").unwrap(),
      "-2^(1/4)"
    );
    assert_eq!(
      interpret("ToRadicals[Root[#^4 - 2 &, 2]]").unwrap(),
      "2^(1/4)"
    );
  }

  #[test]
  fn quintic_pure() {
    assert_eq!(
      interpret("ToRadicals[Root[#^5 - 2 &, 1]]").unwrap(),
      "2^(1/5)"
    );
  }

  #[test]
  fn sixth_root() {
    assert_eq!(
      interpret("ToRadicals[Root[#^6 - 2 &, 1]]").unwrap(),
      "-2^(1/6)"
    );
  }
}

mod cases {
  use super::super::case_helpers::assert_case;

  #[test]
  fn solve_trig_linear_argument() {
    assert_case(
      r#"Solve[Cos[2 x] == 0, x]"#,
      r#"{{x -> ConditionalExpression[(-1/2*Pi + 2*Pi*C[1])/2, Element[C[1], Integers]]}, {x -> ConditionalExpression[(Pi/2 + 2*Pi*C[1])/2, Element[C[1], Integers]]}}"#,
    );
    assert_case(
      r#"Solve[Cos[4 Pi x] == 0, x]"#,
      r#"{{x -> ConditionalExpression[(-1/2*Pi + 2*Pi*C[1])/(4*Pi), Element[C[1], Integers]]}, {x -> ConditionalExpression[(Pi/2 + 2*Pi*C[1])/(4*Pi), Element[C[1], Integers]]}}"#,
    );
    assert_case(
      r#"Solve[Tan[3 x] == 1, x]"#,
      r#"{{x -> ConditionalExpression[(Pi/4 + Pi*C[1])/3, Element[C[1], Integers]]}}"#,
    );
  }

  // An inexact trig equation is inverted to principal values instead of the
  // periodic family: ArcSin alone, ±ArcCos alone, ArcTan alone, and for a
  // Sin/Cos mix the angles of the points (c, ±s) that satisfy it.
  #[test]
  fn solve_inexact_trig_principal_values() {
    assert_case(
      r#"Solve[Sin[b] == -0.5, b]"#,
      r#"{{b -> -0.5235987755982989}}"#,
    );
    assert_case(
      r#"Solve[Cos[b] == -0.5, b]"#,
      r#"{{b -> -2.0943951023931957}, {b -> 2.0943951023931957}}"#,
    );
    assert_case(r#"Solve[Cos[b] == 1., b]"#, r#"{{b -> 0.}}"#);
    assert_case(
      r#"Solve[Tan[b] == 0.3, b]"#,
      r#"{{b -> 0.2914567944778671}}"#,
    );
    assert_case(
      r#"Solve[Tan[b]^2 == 0.5, b]"#,
      r#"{{b -> -0.6154797086703874}, {b -> 0.6154797086703874}}"#,
    );
    assert_case(
      r#"Solve[Sin[b]^2 == 0.3, b]"#,
      r#"{{b -> -0.5796397403637042}, {b -> 0.5796397403637042}}"#,
    );
    assert_case(
      r#"Solve[Sin[2 b + 1] == 0.3, b]"#,
      r#"{{b -> -0.34765367299230127}}"#,
    );
    assert_case(
      r#"Solve[Sin[b] + 0.5 Cos[b] == -0.5, b]"#,
      r#"{{b -> -3.141592653589793}, {b -> -0.9272952180016122}, {b -> 3.141592653589793}}"#,
    );
    assert_case(
      r#"Solve[Cos[b]^2 + Cos[b] == 0.5, b]"#,
      r#"{{b -> -3.141592653589793 + 0.8314429455293105*I}, {b -> -1.1960618940861565}, {b -> 1.1960618940861565}, {b -> 3.141592653589793 - 0.8314429455293105*I}}"#,
    );
    assert_case(r#"Length[Solve[Sin[b] Cos[b] == 0.3, b]]"#, r#"4"#);
    assert_case(
      r#"Chop[(b /. Solve[(-928.8662998576833 + 935.8*Cos[b])^2 + (382.41655327144696 + 935.8*Sin[b])^2 == 542874.24, b]) - {-1.1665072424315626, 0.38539957829657223}, 10^-12]"#,
      r#"{0, 0}"#,
    );
  }

  #[test]
  fn solve_inexact_trig_reports_ifun() {
    woxi::clear_state();
    woxi::interpret("Solve[Sin[b] == 0.5 Cos[b], b]").unwrap();
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("Solve::ifun")),
      "expected Solve::ifun, got {msgs:?}"
    );
  }

  // A variable tied through shared equations to an inexact one is given an
  // inexact value; one fixed only by exact equations stays exact.
  #[test]
  fn solve_inexact_components() {
    for (input, expected) in [
      (
        "Solve[{0.5 x + y == 1., x == 0}, {x, y}]",
        "{{x -> 0., y -> 1.}}",
      ),
      (
        "Solve[0.5 x + y == 0. && x == 0 && z == 0, {x, y, z}]",
        "{{x -> 0., y -> 0., z -> 0}}",
      ),
      ("Solve[{x == 0, 2. y == 1}, {x, y}]", "{{x -> 0, y -> 0.5}}"),
    ] {
      assert_eq!(woxi::interpret(input).unwrap(), expected, "{input}");
    }
  }

  // Parts of undefined lists can be the unknowns of a system.
  #[test]
  fn solve_part_variables() {
    assert_eq!(
      woxi::interpret(
        "Quiet[Solve[{s[[1]] == 150, e[[1]] == 75, p[[1]] == s[[1]] - e[[1]]}, \
         {s[[1]], e[[1]], p[[1]]}]]"
      )
      .unwrap(),
      "{{s[[1]] -> 150, e[[1]] -> 75, p[[1]] -> 75}}"
    );
    assert_eq!(
      woxi::interpret(
        "Quiet[Solve[{s[[1]] + s[[2]] == 3, s[[1]] - s[[2]] == 1}, \
         {s[[1]], s[[2]]}]]"
      )
      .unwrap(),
      "{{s[[1]] -> 2, s[[2]] -> 1}}"
    );
  }

  // With machine numbers an exponential is inverted, not solved in full:
  // only the principal value, no `C[1]` family, and one `ifun` per Solve.
  #[test]
  fn solve_inexact_exponential_gives_principal_value() {
    for (input, expected) in [
      (
        "Solve[0.000225 Exp[0.0693 x] == 1, x]",
        "{{x -> 121.20360975122445}}",
      ),
      ("Solve[Exp[x] == 2., x]", "{{x -> 0.6931471805599453}}"),
      ("Solve[2.0^x == 5, x]", "{{x -> 2.321928094887362}}"),
      ("Solve[2^(x - 2) == 15., x]", "{{x -> 5.906890595608519}}"),
      ("Solve[3^x == 15., x]", "{{x -> 2.464973520717927}}"),
      ("Solve[Exp[x] == 1., x]", "{{x -> 0.}}"),
      (
        "Solve[Exp[2 x] - 3. Exp[x] + 2 == 0, x]",
        "{{x -> 0.}, {x -> 0.6931471805599453}}",
      ),
    ] {
      woxi::clear_state();
      assert_eq!(woxi::interpret(input).unwrap(), expected, "{input}");
      let ifun = woxi::get_captured_messages_raw()
        .iter()
        .filter(|m| m.contains("Solve::ifun"))
        .count();
      assert_eq!(ifun, 1, "{input}: expected one Solve::ifun");
    }
    // Exact input keeps the whole family, without the message.
    woxi::clear_state();
    assert_eq!(
      woxi::interpret("Solve[Exp[x] == 2, x]").unwrap(),
      "{{x -> ConditionalExpression[(2*I)*Pi*C[1] + Log[2], Element[C[1], Integers]]}}"
    );
    assert!(
      !woxi::get_captured_messages_raw()
        .iter()
        .any(|m| m.contains("Solve::ifun"))
    );
  }

  // A parameter with a value inside the inverted function takes part as
  // that value, without any spurious messages.
  #[test]
  fn inverse_function_with_valued_parameter() {
    for input in [
      "cy = 0.25; InverseFunction[((1 - cy)/2 - #/2) &][z]",
      "cy = 0.25; f[r_] := (1 - cy)/2 - r/2; InverseFunction[f][z]",
    ] {
      woxi::clear_state();
      assert_eq!(woxi::interpret(input).unwrap(), "0.75 - 2*z", "{input}");
      assert!(
        !woxi::get_captured_messages_raw()
          .iter()
          .any(|m| m.contains("Power::infy")),
        "{input}"
      );
    }
  }

  // A function without definitions is inverted symbolically, the value
  // taking the place of the argument that holds the unknown.
  #[test]
  fn solve_undefined_function_inverse() {
    assert_case(
      r#"Solve[f[x] == 4, x]"#,
      r#"{{x -> InverseFunction[f, 1, 1][4]}}"#,
    );
    assert_case(
      r#"Solve[f[2 x + 1] == y, x]"#,
      r#"{{x -> (-1 + InverseFunction[f, 1, 1][y])/2}}"#,
    );
    assert_case(
      r#"Solve[f[1, x] == 4, x]"#,
      r#"{{x -> InverseFunction[f, 2, 2][1, 4]}}"#,
    );
    assert_case(
      r#"Solve[f[x, 1] == 4, x]"#,
      r#"{{x -> InverseFunction[f, 1, 2][4, 1]}}"#,
    );
    assert_case(
      r#"Solve[F[4][x] == 4, x]"#,
      r#"{{x -> InverseFunction[F[4], 1, 1][4]}}"#,
    );
    assert_case(
      r#"Solve[f[x] + 1 == 4, x]"#,
      r#"{{x -> InverseFunction[f, 1, 1][3]}}"#,
    );
    assert_case(
      r#"Solve[F[4][x]^2 == 4, x]"#,
      r#"{{x -> InverseFunction[F[4], 1, 1][-2]}, {x -> InverseFunction[F[4], 1, 1][2]}}"#,
    );
    assert_case(
      r#"Solve[f[x]^2 + f[x] == a, x]"#,
      r#"{{x -> InverseFunction[f, 1, 1][(-1 - Sqrt[1 + 4*a])/2]}, {x -> InverseFunction[f, 1, 1][(-1 + Sqrt[1 + 4*a])/2]}}"#,
    );
  }

  // CoefficientList cut or padded to given dimensions, threaded over a list
  // of polynomials, and of a rational expression whose denominators cancel.
  #[test]
  fn coefficient_list_dimensions_lists_and_cancellation() {
    assert_case(
      r#"CoefficientList[1 + 2 x + 3 x^2, x, 5]"#,
      r#"{1, 2, 3, 0, 0}"#,
    );
    assert_case(r#"CoefficientList[1 + 2 x + 3 x^2, x, 2]"#, r#"{1, 2}"#);
    assert_case(r#"CoefficientList[1 + x, x, 0]"#, r#"{}"#);
    assert_case(r#"CoefficientList[0, x, 3]"#, r#"{0, 0, 0}"#);
    assert_case(
      r#"CoefficientList[x^2 y + x y^3, {x, y}, {4, 2}]"#,
      r#"{{0, 0}, {0, 0}, {0, 1}, {0, 0}}"#,
    );
    assert_case(
      r#"CoefficientList[{1 + x, x^2}, x]"#,
      r#"{{1, 1}, {0, 0, 1}}"#,
    );
    assert_case(
      r#"CoefficientList[{1 + x, x^2}, x, 3]"#,
      r#"{{1, 1, 0}, {0, 0, 1}}"#,
    );
    assert_case(r#"CoefficientList[(x^2 - 1)/(x - 1), x]"#, r#"{1, 1}"#);
    assert_case(
      r#"CoefficientList[(2 x^2 + 3 x - 2) (a + b/(2 + x)), x]"#,
      r#"{-2*a - b, 3*a + 2*b, 2*a}"#,
    );
  }

  #[test]
  fn distribute_with_result_heads() {
    assert_case(
      r#"Distribute[f[g[a, b], g[c, d]], g, f, gp, fp]"#,
      r#"gp[fp[a, c], fp[a, d], fp[b, c], fp[b, d]]"#,
    );
    assert_case(
      r#"Distribute[f[g[a, b], g[c, d]], g, f, gp]"#,
      r#"gp[f[a, c], f[a, d], f[b, c], f[b, d]]"#,
    );
    assert_case(
      r#"Distribute[(a + b) (c + d), Plus, Times, List, Times]"#,
      r#"{a*c, a*d, b*c, b*d}"#,
    );
  }

  #[test]
  fn polynomial_gcd_preserves_exposed_factors() {
    for (input, expected) in [
      (
        "PolynomialGCD[(-1+x-2*x^2-4*x^3)*(1-2*x+x^2),(-3+2*x+x^2)*(-1+x)]",
        "(-1 + x)^2",
      ),
      ("PolynomialGCD[1-2*x+x^2,(-3+2*x+x^2)*(-1+x)]", "(-1 + x)^2"),
      ("PolynomialGCD[(-3+2*x+x^2)*(-1+x),1-2*x+x^2]", "(-1 + x)^2"),
      (
        "PolynomialGCD[(2*x-1)^4*(x+2),Expand[(2*x-1)^3*(x+3)]]",
        "(-1 + 2*x)^3",
      ),
      ("PolynomialGCD[(x-1)^2,(x-1)*(x+2)]", "-1 + x"),
      ("PolynomialGCD[3*(x-1)^2,6*(x-1)^3]", "3*(-1 + x)^2"),
      (
        "PolynomialGCD[(x-1)*(x+2),(x-1)*(x+2)*(x+3)]",
        "(-1 + x)*(2 + x)",
      ),
      ("PolynomialGCD[(x-1)^3,(x-1)^2,(x-1)*(x+2)]", "-1 + x"),
      ("PolynomialGCD[(x-1)^2/2,(x-1)^3/3]", "(-1 + x)^2/6"),
      ("PolynomialGCD[2*(1+x),4*(1+x)]", "2*(1 + x)"),
      ("PolynomialGCD[2+2*x,4+4*x]", "2 + 2*x"),
      ("PolynomialGCD[1-2*x+x^2,-1+3*x-3*x^2+x^3]", "1 - 2*x + x^2"),
    ] {
      assert_case(input, expected);
    }
  }

  // The gcd of polynomials in several variables, and of inexact ones.
  #[test]
  fn polynomial_gcd_multivariate_and_inexact() {
    assert_case(
      r#"PolynomialGCD[-4 a - 2 b + 4 a x + 3 b x + 7 a x^2 + 2 b x^2 + 2 a x^3, 2 + x]"#,
      r#"2 + x"#,
    );
    assert_case(r#"PolynomialGCD[x^2 - y^2, x^2 + 2 x y + y^2]"#, r#"x + y"#);
    assert_case(
      r#"PolynomialGCD[2 a x + 2 a y, 4 a^2 x + 4 a^2 y]"#,
      r#"2*a*x + 2*a*y"#,
    );
    assert_case(r#"PolynomialGCD[x y/2, x^2 y/3]"#, r#"(x*y)/6"#);
    assert_case(r#"PolynomialGCD[x^2 y + y, x z]"#, r#"1"#);
    assert_case(r#"PolynomialGCD[2.0 x, x]"#, r#"1.*x"#);
    assert_case(
      r#"PolynomialGCD[2.0 x y + 1.5 y, 3 x + 2.25]"#,
      r#"0.75 + 1.*x"#,
    );
    assert_case(r#"PolynomialGCD[0.5, 0.25]"#, r#"1."#);
  }

  #[test]
  fn cancel_multivariate_gcd() {
    assert_case(
      r#"Cancel[(-4 a - 2 b + 4 a x + 3 b x + 7 a x^2 + 2 b x^2 + 2 a x^3)/(2 + x)]"#,
      r#"-2*a - b + 3*a*x + 2*b*x + 2*a*x^2"#,
    );
    assert_case(r#"Cancel[(a x^2 - a y^2)/(x + y)]"#, r#"a*x - a*y"#);
    assert_case(
      r#"Cancel[(x^2 - y^2)/(x^2 + 2 x y + y^2)]"#,
      r#"(x - y)/(x + y)"#,
    );
  }

  // Maximize finds its critical points with Solve but never reports the
  // inverse functions Solve used.
  #[test]
  fn maximize_does_not_report_solve_ifun() {
    woxi::clear_state();
    assert_eq!(
      woxi::interpret("Maximize[-2*2*0.4*Pi*Sin[2*2*Pi*T], T]").unwrap(),
      "{5.026548245743669, {T -> -0.125}}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(!msgs.iter().any(|m| m.contains("ifun")), "{msgs:?}");
  }

  // Abs of a Sin or Cos that keeps its sign over the assumed interval.
  #[test]
  fn simplify_abs_trig_on_interval() {
    assert_case(r#"Simplify[Abs[Sin[u]], 0 <= u <= Pi]"#, r#"Sin[u]"#);
    assert_case(r#"Simplify[Abs[Cos[u]], -Pi/2 <= u <= Pi/2]"#, r#"Cos[u]"#);
    assert_case(r#"Simplify[Abs[2 Sin[u]], 0 < u < 1]"#, r#"2*Sin[u]"#);
    assert_case(r#"Simplify[Abs[Sin[2 u]], 0 <= u <= Pi/2]"#, r#"Sin[2*u]"#);
    assert_case(
      r#"Simplify[Abs[Sin[u]], ArcCos[0.5] <= u <= ArcCos[-0.2]]"#,
      r#"Sin[u]"#,
    );
    assert_case(r#"Simplify[Abs[Sin[u]], 0 <= u <= 4]"#, r#"Abs[Sin[u]]"#);
    assert_case(
      r#"Simplify[Abs[Sin[u]], Pi <= u <= 2 Pi]"#,
      r#"Abs[Sin[u]]"#,
    );
  }

  // Sin^2 + Cos^2 == 1 across several angles at once.
  #[test]
  fn simplify_pythagorean_identity_several_angles() {
    assert_case(
      r#"Simplify[Cos[u]^4 Cos[v]^2 + 2 Cos[u]^2 Cos[v]^2 Sin[u]^2 + Cos[v]^2 Sin[u]^4 + Sin[v]^2]"#,
      r#"1"#,
    );
    assert_case(
      r#"Simplify[Sin[v]^2 (Cos[u]^4 Cos[v]^2 + 2 Cos[u]^2 Cos[v]^2 Sin[u]^2 + Cos[v]^2 Sin[u]^4 + Sin[v]^2)]"#,
      r#"Sin[v]^2"#,
    );
    assert_case(
      r#"Simplify[Sin[a]^2 Cos[b]^2 + Cos[a]^2 Cos[b]^2]"#,
      r#"Cos[b]^2"#,
    );
    assert_case(
      r#"Simplify[Cos[x]^2 Sin[y] + Sin[x]^2 Sin[y]]"#,
      r#"Sin[y]"#,
    );
  }

  // The measure of a parametrized surface or solid.
  #[test]
  fn area_and_volume_of_parametrizations() {
    assert_case(
      r#"Area[{u Cos[v], u Sin[v]}, {u, 0, 1}, {v, 0, 2 Pi}]"#,
      r#"Pi"#,
    );
    assert_case(
      r#"Area[{Cos[u] Sin[v], Sin[u] Sin[v], Cos[v]}, {u, 0, 2 Pi}, {v, 0, Pi}]"#,
      r#"4*Pi"#,
    );
    assert_case(
      r#"Area[{Sin[u] Sin[t], Sin[u] Cos[t], Cos[u]}, {t, 0, 2 Pi}, {u, ArcCos[1/2], ArcCos[-1/5]}]"#,
      r#"(7*Pi)/5"#,
    );
    assert_case(
      r#"Volume[{r Cos[t], r Sin[t], z}, {r, 0, 1}, {t, 0, 2 Pi}, {z, 0, 1}]"#,
      r#"Pi"#,
    );
    assert_case(
      r#"Area[{u, v, 0.5 u}, {u, 0, 1}, {v, 0, 2}]"#,
      r#"2.23606797749979"#,
    );
    assert_case(r#"Area[{u, v}, {u, 0, 1}]"#, r#"Area[{u, v}, {u, 0, 1}]"#);
  }

  // A number in NSolve's variable slot is the legacy precision argument.
  #[test]
  fn nsolve_legacy_precision_argument() {
    assert_case(
      r#"NSolve[{x + y == 1, x - y == 0}, 5]"#,
      r#"{{x -> 0.5, y -> 0.5}}"#,
    );
    assert_case(r#"Length[NSolve[x^2 == 2, 10]]"#, r#"2"#);
  }

  // N gives the imaginary unit and negated expressions machine values.
  #[test]
  fn n_of_imaginary_unit_and_negation() {
    assert_case(r#"N[I]"#, r#"0. + 1.*I"#);
    assert_case(r#"N[-I]"#, r#"0. - 1.*I"#);
    assert_case(r#"N[{I, 2}]"#, r#"{0. + 1.*I, 2.}"#);
    assert_case(r#"N[x + I]"#, r#"(0. + 1.*I) + x"#);
    assert_case(r#"N[-x]"#, r#"-1.*x"#);
    assert_case(r#"N[-Sqrt[2] x]"#, r#"-1.4142135623730951*x"#);
  }

  // Element is silent about an unknown domain symbol; only the singular
  // spelling of a number domain is reported.
  #[test]
  fn element_unknown_domain_is_silent() {
    woxi::clear_state();
    assert_eq!(
      woxi::interpret("Element[2, foo]").unwrap(),
      "Element[2, foo]"
    );
    assert_eq!(woxi::get_captured_messages_raw(), Vec::<String>::new());
    woxi::clear_state();
    woxi::interpret("Element[x, Real]").unwrap();
    assert!(
      woxi::get_captured_messages_raw()
        .iter()
        .any(|m| m.contains("Element::bset: The second argument Real"))
    );
  }

  // Inner over the n-th index of the first tensor.
  #[test]
  fn inner_over_a_chosen_index() {
    assert_case(
      r#"Inner[f, {a, b}, {c, d}, g, 1]"#,
      r#"g[f[a, c], f[b, d]]"#,
    );
    assert_case(
      r#"Inner[f, {{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}, g, 1]"#,
      r#"{{g[f[1, 5], f[3, 7]], g[f[1, 6], f[3, 8]]}, {g[f[2, 5], f[4, 7]], g[f[2, 6], f[4, 8]]}}"#,
    );
    assert_case(
      r#"Inner[Times, {{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}, Plus, 2]"#,
      r#"{{19, 22}, {43, 50}}"#,
    );
    assert_case(
      r#"Inner[f, {a, b}, {c, d}, g, 3]"#,
      r#"Inner[f, {a, b}, {c, d}, g, 3]"#,
    );
  }

  // An integer-valued machine real is that integer in a sequence spec.
  #[test]
  fn take_drop_with_integral_reals() {
    assert_case(
      r#"{Take[{1, 2, 3}, 2.], Drop[{1, 2, 3}, 1.], Take[{1, 2, 3}, -1.], Drop[{1, 2, 3}, {2.}], Take[{1, 2, 3, 4, 5}, {1., 5., 2.}]}"#,
      r#"{{1, 2}, {2, 3}, {3}, {1, 3}, {1, 3, 5}}"#,
    );
    assert_case(r#"Take[{1, 2, 3}, 0.]"#, r#"{}"#);
    assert_case(r#"Take[{1, 2, 3}, UpTo[2.]]"#, r#"{1, 2}"#);
    assert_case(r#"UpTo[2.]"#, r#"UpTo[2]"#);
    assert_case(r#"Take[{1, 2, 3}, 1.5]"#, r#"Take[{1, 2, 3}, 1.5]"#);
  }

  #[test]
  fn divisible_arity_message() {
    woxi::clear_state();
    assert_eq!(woxi::interpret("Divisible[6]").unwrap(), "Divisible[6]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Divisible::argmu: Divisible called with 1 argument; 2 or more arguments are expected."
      )),
      "{msgs:?}"
    );
  }

  #[test]
  fn arctan_two_argument_machine_complex() {
    assert_case(
      r#"Chop[ArcTan[1.2, 0.5 I] - 0.44365159750045163 I, 10^-14]"#,
      r#"0"#,
    );
    assert_case(
      r#"Chop[ArcTan[1. + 2. I, 3.] - (1.0793994651712322 - 0.6412373393653842 I), 10^-14]"#,
      r#"0"#,
    );
    assert_case(
      r#"Chop[ArcTan[-1.5 + 0.1 I, 0.2 I] - (-3.1325846193127656 - 0.1335206214825643 I), 10^-14]"#,
      r#"0"#,
    );
  }

  // `N` must not turn a held machine Sqrt of a negative number into
  // Indeterminate (its real-only shortcut produced NaN).
  #[test]
  fn n_held_sqrt_of_negative_real() {
    assert_case(
      r#"ReleaseHold[N[Hold[Sqrt[-3.]]]]"#,
      r#"0. + 1.7320508075688772*I"#,
    );
  }

  #[test]
  fn maximize_minimize_machine_precision_falls_back_to_numeric() {
    // With approximate coefficients and no closed form, Maximize/Minimize
    // return a numeric {value, rules} result instead of staying unevaluated.
    assert_case(
      r#"Maximize[{Exp[-1./x]/(1 + y), 250 < x < 750, 250 < y < 750}, {x, y}][[2]]"#,
      r#"{x -> 750., y -> 250.}"#,
    );
    assert_case(
      r#"Minimize[{1./y + x, 250 < x < 750, 250 < y < 750}, {x, y}][[2]]"#,
      r#"{x -> 250., y -> 750.}"#,
    );
  }

  #[test]
  fn maximize_sinusoid_with_scaled_argument() {
    assert_case(r#"Maximize[5 Sin[4 Pi t], t]"#, r#"{5, {t -> 1/8}}"#);
    assert_case(r#"Minimize[5 Sin[2 t], t]"#, r#"{-5, {t -> -1/4*Pi}}"#);
  }

  #[test]
  fn maximize() {
    assert_case(r#"Maximize[-2 x^2 - 3 x + 5, x]"#, r#"{49/8, {x -> -3/4}}"#);
  }
  #[test]
  fn maximize_unsolved_keeps_original_objective() {
    // When Maximize can't solve a constrained problem it echoes the call
    // unevaluated; it must show the user's original objective, not the
    // internally-negated one (was `Maximize[{-(x*y), ...}]`).
    assert_case(
      r#"Maximize[{x y, Sin[x] + Sin[y] == 1}, {x, y}]"#,
      r#"Maximize[{x*y, Sin[x] + Sin[y] == 1}, {x, y}]"#,
    );
    assert_case(
      r#"Maximize[{x y z, Sin[x] + Sin[y] + Sin[z] == 1}, {x, y, z}]"#,
      r#"Maximize[{x*y*z, Sin[x] + Sin[y] + Sin[z] == 1}, {x, y, z}]"#,
    );
  }
  #[test]
  fn minimize() {
    assert_case(r#"Minimize[2 x^2 - 3 x + 5, x]"#, r#"{31/8, {x -> 3/4}}"#);
  }
  #[test]
  fn arg_max_unconstrained() {
    // ArgMax[f, x] returns the bare argument maximizing f (scalar for a
    // single variable). Matches wolframscript `2`.
    assert_case(r#"ArgMax[-(x^2) + 4 x + 1, x]"#, r#"2"#);
  }
  #[test]
  fn solve_product_with_sqrt_of_variable_stays_unevaluated() {
    // A zero product holding a square root next to a transcendental factor
    // used to re-enter Solve forever and hit $RecursionLimit.
    assert_case(r#"Head[Solve[Sin[t] Sqrt[t + 2] == 0, t]]"#, r#"Solve"#);
  }
  #[test]
  fn minimize_sqrt_of_trig_sum_finds_the_minimum() {
    // The numeric critical-point search must sweep enough starting points
    // to reach the true minimum, not just the first oscillation it lands on.
    assert_case(
      r#"First[Minimize[Sqrt[Cos[t]^2 + Sin[t]^2/4], t]]"#,
      r#"1/2"#,
    );
  }
  #[test]
  fn arg_min_unconstrained() {
    assert_case(r#"ArgMin[x^2 + 2 x + 5, x]"#, r#"-1"#);
  }
  #[test]
  fn arg_max_box_constraint() {
    assert_case(r#"ArgMax[{x^2, -1 <= x <= 3}, x]"#, r#"3"#);
  }
  #[test]
  fn arg_max_interval_objective() {
    assert_case(r#"ArgMax[{x (10 - x), 0 <= x <= 10}, x]"#, r#"5"#);
  }
  #[test]
  fn arg_max_disk_multivar() {
    // Multiple variables yield a list of the optimizing arguments.
    assert_case(
      r#"ArgMax[{x + y, x^2 + y^2 <= 1}, {x, y}]"#,
      r#"{1/Sqrt[2], 1/Sqrt[2]}"#,
    );
  }
  #[test]
  fn arg_min_equality_multivar() {
    assert_case(
      r#"ArgMin[{x^2 + y^2, x + y == 1}, {x, y}]"#,
      r#"{1/2, 1/2}"#,
    );
  }
  #[test]
  fn min_value_univariate() {
    assert_case(r#"MinValue[2 x^2 - 3 x + 5, x]"#, r#"31/8"#);
  }
  #[test]
  fn min_value_multivariate() {
    assert_case(r#"MinValue[(x y - 3)^2 + 1, {x, y}]"#, r#"1"#);
    assert_case(r#"MinValue[x^2 + y^2 - 2 x, {x, y}]"#, r#"-1"#);
  }
  #[test]
  fn min_value_disk_constraint() {
    assert_case(
      r#"MinValue[{x - 2 y, x^2 + y^2 <= 1}, {x, y}]"#,
      r#"-Sqrt[5]"#,
    );
  }
  #[test]
  fn max_value_univariate() {
    assert_case(r#"MaxValue[-x^2 + 4 x, x]"#, r#"4"#);
  }
  #[test]
  fn max_value_disk_constraint() {
    assert_case(
      r#"MaxValue[{x + 2 y, x^2 + y^2 <= 1}, {x, y}]"#,
      r#"Sqrt[5]"#,
    );
  }
  #[test]
  fn max_value_equality_constraint() {
    assert_case(r#"MaxValue[{x y, x + y == 4}, {x, y}]"#, r#"4"#);
  }
  #[test]
  fn max_value_unbounded_no_message() {
    // Maximize emits Maximize::natt here; MaxValue must return Infinity
    // without any message (matches wolframscript). Check[] detects a
    // stray message and would return the fallback string instead.
    assert_case(r#"MaxValue[x^2, x]"#, r#"Infinity"#);
    assert_case(r#"Check[MaxValue[x^2, x], "msg emitted"]"#, r#"Infinity"#);
  }
  #[test]
  fn extremum_value_unbounded_constraint_region() {
    // An unbounded feasible direction that carries the objective off to
    // infinity has no finite extremum — the boundary value is the *other*
    // extremum, not this one.
    assert_case(r#"MaxValue[{x^2, x > 1}, x]"#, r#"Infinity"#);
    assert_case(r#"MinValue[{x^2, x > 1}, x]"#, r#"1"#);
    assert_case(r#"MaxValue[{x^2, x >= 1}, x]"#, r#"Infinity"#);
    assert_case(r#"MaxValue[{x^3, x > 1}, x]"#, r#"Infinity"#);
    assert_case(r#"MinValue[{x^3, x > 1}, x]"#, r#"1"#);
    // Unbounded downwards, and unbounded through the *lower* end.
    assert_case(r#"MinValue[{-x^2, x > 1}, x]"#, r#"-Infinity"#);
    assert_case(r#"MaxValue[{x^2, x < -1}, x]"#, r#"Infinity"#);
    // Still no message, unlike Maximize/Minimize.
    assert_case(
      r#"Check[MaxValue[{x^2, x > 1}, x], "msg emitted"]"#,
      r#"Infinity"#,
    );
  }
  #[test]
  fn unbounded_optimum_reports_the_diverging_end() {
    // The variable value is the end of the axis the objective runs off at,
    // which is not determined by the direction of the optimization.
    assert_case(r#"Maximize[x, x]"#, r#"{Infinity, {x -> Infinity}}"#);
    assert_case(r#"Minimize[x, x]"#, r#"{-Infinity, {x -> -Infinity}}"#);
    assert_case(r#"Maximize[-x, x]"#, r#"{Infinity, {x -> -Infinity}}"#);
    assert_case(r#"Minimize[-x, x]"#, r#"{-Infinity, {x -> Infinity}}"#);
  }
  #[test]
  fn extremum_value_chained_inequality_constraint() {
    // `1 < x < 3` is one chained comparison, not two separate constraints.
    assert_case(r#"MaxValue[{x^2, 1 < x < 3}, x]"#, r#"9"#);
    assert_case(r#"MinValue[{x^2, 1 < x < 3}, x]"#, r#"1"#);
    assert_case(r#"MinValue[{x^2, -2 < x < 1}, x]"#, r#"0"#);
    assert_case(r#"MaxValue[{Sin[x], 0 < x < 2 Pi}, x]"#, r#"1"#);
  }
  #[test]
  fn extremum_value_approached_only_at_infinity() {
    // 1/x never reaches 0 on x > 1, but 0 is still the infimum.
    assert_case(r#"MinValue[{1/x, x > 1}, x]"#, r#"0"#);
    assert_case(r#"MaxValue[{1/x, x > 1}, x]"#, r#"1"#);
    assert_case(r#"MaxValue[{-1/x, x > 1}, x]"#, r#"0"#);
    assert_case(r#"MinValue[{-1/x, x > 1}, x]"#, r#"-1"#);
  }
  #[test]
  fn maximize_periodic_objective_over_an_interval() {
    // The critical points come back as a periodic family; the member inside
    // the constraint region is reported exactly, not as a float.
    assert_case(
      r#"Maximize[{Sin[x], 0 < x < 2 Pi}, x]"#,
      r#"{1, {x -> Pi/2}}"#,
    );
    assert_case(
      r#"Minimize[{Sin[x], 0 < x < 2 Pi}, x]"#,
      r#"{-1, {x -> (3*Pi)/2}}"#,
    );
  }
  #[test]
  fn solve_strips_a_constant_factor_from_a_trig_equation() {
    // A nonzero constant multiplier does not move the roots of `... == 0`.
    assert_case(
      r#"Solve[-Cos[x] == 0, x] === Solve[Cos[x] == 0, x]"#,
      r#"True"#,
    );
    assert_case(
      r#"Solve[3 Sin[x] == 0, x] === Solve[Sin[x] == 0, x]"#,
      r#"True"#,
    );
  }
  #[test]
  fn apart_1() {
    assert_case(
      r#"Apart[1 / (x^2 + 5x + 6)]"#,
      r#"(2 + x)^(-1) - (3 + x)^(-1)"#,
    );
  }
  #[test]
  fn apart_2() {
    assert_case(
      r#"Apart[1 / (x^2 + 5x + 6)]; Apart[1 / (x^2 - y^2), x]"#,
      r#"1/(2*(x - y)*y) - 1/(2*y*(x + y))"#,
    );
  }
  #[test]
  fn apart_3() {
    assert_case(
      r#"Apart[1 / (x^2 + 5x + 6)]; Apart[1 / (x^2 - y^2), x]; Apart[1 / (x^2 - y^2), y]"#,
      r#"-1/2*1/(x*(-x + y)) + 1/(2*x*(x + y))"#,
    );
  }
  #[test]
  fn apart_4() {
    assert_case(
      r#"Apart[1 / (x^2 + 5x + 6)]; Apart[1 / (x^2 - y^2), x]; Apart[1 / (x^2 - y^2), y]; Apart[{1 / (x^2 + 5x + 6)}]"#,
      r#"{(2 + x)^(-1) - (3 + x)^(-1)}"#,
    );
  }
  #[test]
  fn sin() {
    assert_case(
      r#"Apart[1 / (x^2 + 5x + 6)]; Apart[1 / (x^2 - y^2), x]; Apart[1 / (x^2 - y^2), y]; Apart[{1 / (x^2 + 5x + 6)}]; Sin[1 / (x ^ 2 - y ^ 2)] // Apart"#,
      r#"Sin[(x^2 - y^2)^(-1)]"#,
    );
  }
  #[test]
  fn equal_1() {
    assert_case(
      r#"Apart[1 / (x^2 + 5x + 6)]; Apart[1 / (x^2 - y^2), x]; Apart[1 / (x^2 - y^2), y]; Apart[{1 / (x^2 + 5x + 6)}]; Sin[1 / (x ^ 2 - y ^ 2)] // Apart; a == "A" // Apart // InputForm"#,
      r#"InputForm[a == "A"]"#,
    );
  }
  #[test]
  fn cancel_1() {
    assert_case(r#"Cancel[x / x ^ 2]"#, r#"x^(-1)"#);
  }
  #[test]
  fn cancel_2() {
    assert_case(
      r#"Cancel[x / x ^ 2]; Cancel[x / x ^ 2 + y / y ^ 2]"#,
      r#"x^(-1) + y^(-1)"#,
    );
  }
  #[test]
  fn cancel_3() {
    assert_case(
      r#"Cancel[x / x ^ 2]; Cancel[x / x ^ 2 + y / y ^ 2]; Cancel[f[x] / x + x * f[x] / x ^ 2]"#,
      r#"(2*f[x])/x"#,
    );
  }
  #[test]
  fn equal_2() {
    assert_case(
      r#"Cancel[x / x ^ 2]; Cancel[x / x ^ 2 + y / y ^ 2]; Cancel[f[x] / x + x * f[x] / x ^ 2]; a == "A" // Cancel // InputForm"#,
      r#"InputForm[a == "A"]"#,
    );
  }
  #[test]
  fn coefficient_1() {
    assert_case(r#"Coefficient[(x + y)^4, (x^2) * (y^2)]"#, r#"6"#);
  }
  #[test]
  fn coefficient_2() {
    assert_case(
      r#"Coefficient[(x + y)^4, (x^2) * (y^2)]; Coefficient[a x^2 + b y^3 + c x + d y + 5, x]"#,
      r#"c"#,
    );
  }
  #[test]
  fn coefficient_3() {
    assert_case(
      r#"Coefficient[(x + y)^4, (x^2) * (y^2)]; Coefficient[a x^2 + b y^3 + c x + d y + 5, x]; Coefficient[(x + 3 y)^5, x]"#,
      r#"405*y^4"#,
    );
  }
  #[test]
  fn coefficient_4() {
    assert_case(
      r#"Coefficient[(x + y)^4, (x^2) * (y^2)]; Coefficient[a x^2 + b y^3 + c x + d y + 5, x]; Coefficient[(x + 3 y)^5, x]; Coefficient[(x + 3 y)^5, x * y^4]"#,
      r#"405"#,
    );
  }
  #[test]
  fn coefficient_5() {
    assert_case(
      r#"Coefficient[(x + y)^4, (x^2) * (y^2)]; Coefficient[a x^2 + b y^3 + c x + d y + 5, x]; Coefficient[(x + 3 y)^5, x]; Coefficient[(x + 3 y)^5, x * y^4]; Coefficient[(x + 2)/(y - 3) + (x + 3)/(y - 2), x]"#,
      r#"(-3 + y)^(-1) + (-2 + y)^(-1)"#,
    );
  }
  #[test]
  fn coefficient_6() {
    assert_case(
      r#"Coefficient[(x + y)^4, (x^2) * (y^2)]; Coefficient[a x^2 + b y^3 + c x + d y + 5, x]; Coefficient[(x + 3 y)^5, x]; Coefficient[(x + 3 y)^5, x * y^4]; Coefficient[(x + 2)/(y - 3) + (x + 3)/(y - 2), x]; Coefficient[x*Cos[x + 3] + 6*y, x]"#,
      r#"Cos[3 + x]"#,
    );
  }
  #[test]
  fn coefficient_7() {
    assert_case(
      r#"Coefficient[(x + y)^4, (x^2) * (y^2)]; Coefficient[a x^2 + b y^3 + c x + d y + 5, x]; Coefficient[(x + 3 y)^5, x]; Coefficient[(x + 3 y)^5, x * y^4]; Coefficient[(x + 2)/(y - 3) + (x + 3)/(y - 2), x]; Coefficient[x*Cos[x + 3] + 6*y, x]; Coefficient[(x + 1)^3, x, 2]"#,
      r#"3"#,
    );
  }
  #[test]
  fn coefficient_8() {
    assert_case(
      r#"Coefficient[(x + y)^4, (x^2) * (y^2)]; Coefficient[a x^2 + b y^3 + c x + d y + 5, x]; Coefficient[(x + 3 y)^5, x]; Coefficient[(x + 3 y)^5, x * y^4]; Coefficient[(x + 2)/(y - 3) + (x + 3)/(y - 2), x]; Coefficient[x*Cos[x + 3] + 6*y, x]; Coefficient[(x + 1)^3, x, 2]; Coefficient[a x^2 + b y^3 + c x + d y + 5, y, 3]"#,
      r#"b"#,
    );
  }
  #[test]
  fn coefficient_9() {
    assert_case(
      r#"Coefficient[(x + y)^4, (x^2) * (y^2)]; Coefficient[a x^2 + b y^3 + c x + d y + 5, x]; Coefficient[(x + 3 y)^5, x]; Coefficient[(x + 3 y)^5, x * y^4]; Coefficient[(x + 2)/(y - 3) + (x + 3)/(y - 2), x]; Coefficient[x*Cos[x + 3] + 6*y, x]; Coefficient[(x + 1)^3, x, 2]; Coefficient[a x^2 + b y^3 + c x + d y + 5, y, 3]; Coefficient[(x + 2)^3 + (x + 3)^2, x, 0]"#,
      r#"17"#,
    );
  }
  #[test]
  fn coefficient_10() {
    assert_case(
      r#"Coefficient[(x + y)^4, (x^2) * (y^2)]; Coefficient[a x^2 + b y^3 + c x + d y + 5, x]; Coefficient[(x + 3 y)^5, x]; Coefficient[(x + 3 y)^5, x * y^4]; Coefficient[(x + 2)/(y - 3) + (x + 3)/(y - 2), x]; Coefficient[x*Cos[x + 3] + 6*y, x]; Coefficient[(x + 1)^3, x, 2]; Coefficient[a x^2 + b y^3 + c x + d y + 5, y, 3]; Coefficient[(x + 2)^3 + (x + 3)^2, x, 0]; Coefficient[(x + 2)^3 + (x + 3)^2, y, 0]"#,
      r#"(2 + x) ^ 3 + (3 + x) ^ 2"#,
    );
  }
  #[test]
  fn coefficient_11() {
    assert_case(
      r#"Coefficient[(x + y)^4, (x^2) * (y^2)]; Coefficient[a x^2 + b y^3 + c x + d y + 5, x]; Coefficient[(x + 3 y)^5, x]; Coefficient[(x + 3 y)^5, x * y^4]; Coefficient[(x + 2)/(y - 3) + (x + 3)/(y - 2), x]; Coefficient[x*Cos[x + 3] + 6*y, x]; Coefficient[(x + 1)^3, x, 2]; Coefficient[a x^2 + b y^3 + c x + d y + 5, y, 3]; Coefficient[(x + 2)^3 + (x + 3)^2, x, 0]; Coefficient[(x + 2)^3 + (x + 3)^2, y, 0]; Coefficient[a x^2 + b y^3 + c x + d y + 5, x, 0]"#,
      r#"5 + d*y + b*y^3"#,
    );
  }
  #[test]
  fn coefficient_list_1() {
    assert_case(
      r#"CoefficientList[(x + 3)^5, x]"#,
      r#"{243, 405, 270, 90, 15, 1}"#,
    );
  }
  #[test]
  fn coefficient_list_bigint_coefficient() {
    // Regression: a coefficient beyond i128 made max_power/is_constant_wrt
    // treat the term as variable-dependent, so CoefficientList stayed
    // unevaluated. It must list the BigInteger coefficient.
    assert_case(
      r#"CoefficientList[100000000000000000000000000000000000000000 x^2 + 5 x + 7, x]"#,
      r#"{7, 5, 100000000000000000000000000000000000000000}"#,
    );
    // The leading coefficient of (2 x + 3)^60 is 2^60.
    assert_case(
      r#"Last[CoefficientList[(2 x + 3)^60, x]]"#,
      r#"1152921504606846976"#,
    );
  }
  #[test]
  fn coefficient_list_2() {
    assert_case(
      r#"CoefficientList[(x + 3)^5, x]; CoefficientList[(x + y)^4, x]"#,
      r#"{y^4, 4*y^3, 6*y^2, 4*y, 1}"#,
    );
  }
  #[test]
  fn coefficient_list_3() {
    assert_case(
      r#"CoefficientList[(x + 3)^5, x]; CoefficientList[(x + y)^4, x]; CoefficientList[a x^2 + b y^3 + c x + d y + 5, x]"#,
      r#"{5 + d*y + b*y^3, c, a}"#,
    );
  }
  #[test]
  fn coefficient_list_4() {
    assert_case(
      r#"CoefficientList[(x + 3)^5, x]; CoefficientList[(x + y)^4, x]; CoefficientList[a x^2 + b y^3 + c x + d y + 5, x]; CoefficientList[(x + 2)/(y - 3) + x/(y - 2), x]"#,
      r#"{2/(-3 + y), (-3 + y)^(-1) + (-2 + y)^(-1)}"#,
    );
  }
  #[test]
  fn coefficient_list_5() {
    assert_case(
      r#"CoefficientList[(x + 3)^5, x]; CoefficientList[(x + y)^4, x]; CoefficientList[a x^2 + b y^3 + c x + d y + 5, x]; CoefficientList[(x + 2)/(y - 3) + x/(y - 2), x]; CoefficientList[(x + y)^3, z]"#,
      r#"{(x + y) ^ 3}"#,
    );
  }
  #[test]
  fn coefficient_list_6() {
    assert_case(
      r#"CoefficientList[(x + 3)^5, x]; CoefficientList[(x + y)^4, x]; CoefficientList[a x^2 + b y^3 + c x + d y + 5, x]; CoefficientList[(x + 2)/(y - 3) + x/(y - 2), x]; CoefficientList[(x + y)^3, z]; CoefficientList[a x^2 + b y^3 + c x + d y + 5, {x, y}]"#,
      r#"{{5, d, 0, b}, {c, 0, 0, 0}, {a, 0, 0, 0}}"#,
    );
  }
  #[test]
  fn coefficient_list_7() {
    assert_case(
      r#"CoefficientList[(x + 3)^5, x]; CoefficientList[(x + y)^4, x]; CoefficientList[a x^2 + b y^3 + c x + d y + 5, x]; CoefficientList[(x + 2)/(y - 3) + x/(y - 2), x]; CoefficientList[(x + y)^3, z]; CoefficientList[a x^2 + b y^3 + c x + d y + 5, {x, y}]; CoefficientList[(x - 2 y + 3 z)^3, {x, y, z}]"#,
      r#"{{{0, 0, 0, 27}, {0, 0, -54, 0}, {0, 36, 0, 0}, {-8, 0, 0, 0}}, {{0, 0, 27, 0}, {0, -36, 0, 0}, {12, 0, 0, 0}, {0, 0, 0, 0}}, {{0, 9, 0, 0}, {-6, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}, {{1, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}}"#,
    );
  }
  #[test]
  fn collect_1() {
    assert_case(r#"Collect[(x+y)^3, y]"#, r#"x^3 + 3*x^2*y + 3*x*y^2 + y^3"#);
  }
  #[test]
  fn collect_2() {
    assert_case(
      r#"Collect[(x+y)^3, y]; Collect[2 Sin[x z] (x+2 y^2 + Sin[y] x), y]"#,
      r#"4*y^2*Sin[x*z] + 2*(x + x*Sin[y])*Sin[x*z]"#,
    );
  }
  #[test]
  fn collect_3() {
    assert_case(
      r#"Collect[(x+y)^3, y]; Collect[2 Sin[x z] (x+2 y^2 + Sin[y] x), y]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, y]"#,
      r#"x^3 + (3*x + 3*x^2)*y + y^3 + 4*x*Sin[x*z] + y^2*(3*x + 4*Sin[x*z])"#,
    );
  }
  #[test]
  fn collect_4() {
    assert_case(
      r#"Collect[(x+y)^3, y]; Collect[2 Sin[x z] (x+2 y^2 + Sin[y] x), y]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, y]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, {x,y}]"#,
      r#"x^3 + 3*x^2*y + y^3 + 4*y^2*Sin[x*z] + x*(3*y + 3*y^2 + 4*Sin[x*z])"#,
    );
  }
  #[test]
  fn collect_5() {
    assert_case(
      r#"Collect[(x+y)^3, y]; Collect[2 Sin[x z] (x+2 y^2 + Sin[y] x), y]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, y]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, {x,y}]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, {x,y}, h]"#,
      r#"x^3*h[1] + y^3*h[1] + x^2*y*h[3] + y^2*h[4*Sin[x*z]] + x*(y*h[3] + y^2*h[3] + h[4*Sin[x*z]])"#,
    );
  }
  #[test]
  fn collect_6() {
    assert_case(
      r#"Collect[(x+y)^3, y]; Collect[2 Sin[x z] (x+2 y^2 + Sin[y] x), y]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, y]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, {x,y}]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, {x,y}, h]; Collect[(1 + a + x)^3, x]"#,
      r#"1 + 3*a + 3*a^2 + a^3 + (3 + 6*a + 3*a^2)*x + (3 + 3*a)*x^2 + x^3"#,
    );
  }
  #[test]
  fn collect_7() {
    assert_case(
      r#"Collect[(x+y)^3, y]; Collect[2 Sin[x z] (x+2 y^2 + Sin[y] x), y]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, y]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, {x,y}]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, {x,y}, h]; Collect[(1 + a + x)^3, x]; Collect[a x + b y + c x + d y, y]"#,
      r#"a*x + c*x + (b + d)*y"#,
    );
  }
  #[test]
  fn collect_8() {
    assert_case(
      r#"Collect[(x+y)^3, y]; Collect[2 Sin[x z] (x+2 y^2 + Sin[y] x), y]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, y]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, {x,y}]; Collect[3 x y+2 Sin[x z] (x+2 y^2 + x) + (x+y)^3, {x,y}, h]; Collect[(1 + a + x)^3, x]; Collect[a x + b y + c x + d y, y]; Collect[(1 + a + x)^3, x, Simplify]"#,
      r#"(1 + a)^3 + 3*(1 + a)^2*x + 3*(1 + a)*x^2 + x^3"#,
    );
  }
  #[test]
  fn denominator_1() {
    assert_case(r#"Denominator[2 / 3]"#, r#"3"#);
  }
  #[test]
  fn denominator_2() {
    assert_case(r#"Denominator[2 / 3]; Denominator[a / b]"#, r#"b"#);
  }
  #[test]
  fn denominator_3() {
    assert_case(
      r#"Denominator[2 / 3]; Denominator[a / b]; Denominator[a + b]"#,
      r#"1"#,
    );
  }
  #[test]
  fn denominator_4() {
    assert_case(
      r#"Denominator[2 / 3]; Denominator[a / b]; Denominator[a + b]; Denominator[a x^n y^-m]"#,
      r#"y ^ m"#,
    );
  }
  #[test]
  fn denominator_5() {
    assert_case(
      r#"Denominator[2 / 3]; Denominator[a / b]; Denominator[a + b]; Denominator[a x^n y^-m]; Denominator[Sin[x]^a (Sin[x] - 2)^-b]"#,
      r#"(-2 + Sin[x]) ^ b"#,
    );
  }
  #[test]
  fn denominator_6() {
    assert_case(
      r#"Denominator[2 / 3]; Denominator[a / b]; Denominator[a + b]; Denominator[a x^n y^-m]; Denominator[Sin[x]^a (Sin[x] - 2)^-b]; Denominator[3/7 + I/11]"#,
      r#"77"#,
    );
  }
  #[test]
  fn denominator_7() {
    assert_case(
      r#"Denominator[2 / 3]; Denominator[a / b]; Denominator[a + b]; Denominator[a x^n y^-m]; Denominator[Sin[x]^a (Sin[x] - 2)^-b]; Denominator[3/7 + I/11]; Denominator[{1, 2, 3, 4, 5, 6}/3]"#,
      r#"{3, 3, 1, 3, 3, 1}"#,
    );
  }
  #[test]
  fn denominator_8() {
    assert_case(
      r#"Denominator[2 / 3]; Denominator[a / b]; Denominator[a + b]; Denominator[a x^n y^-m]; Denominator[Sin[x]^a (Sin[x] - 2)^-b]; Denominator[3/7 + I/11]; Denominator[{1, 2, 3, 4, 5, 6}/3]; Denominator[{Sin[x], Cos[x], Tan[x], Csc[x], Sec[x], Cot[x]}, Trig -> True]"#,
      r#"{1, 1, Cos[x], Sin[x], Cos[x], Sin[x]}"#,
    );
  }
  #[test]
  fn denominator_9() {
    assert_case(
      r#"Denominator[2 / 3]; Denominator[a / b]; Denominator[a + b]; Denominator[a x^n y^-m]; Denominator[Sin[x]^a (Sin[x] - 2)^-b]; Denominator[3/7 + I/11]; Denominator[{1, 2, 3, 4, 5, 6}/3]; Denominator[{Sin[x], Cos[x], Tan[x], Csc[x], Sec[x], Cot[x]}, Trig -> True]; Denominator[{Sinh[x], Cosh[x], Tanh[x], Csch[x] , Sech[x], Coth[x]}, Trig -> True]"#,
      r#"{1, 1, Cosh[x], Sinh[x], Cosh[x], Sinh[x]}"#,
    );
  }
  // A bare negative power (Power[base, -n] not inside a Times) is a pure
  // denominator: Denominator[x^-2] = x^2 and Numerator[x^-2] = 1. Previously
  // the standalone-Power case fell through to Denominator -> 1.
  #[test]
  fn denominator_bare_negative_power() {
    assert_case(r#"Denominator[x^-1]"#, r#"x"#);
    assert_case(r#"Denominator[x^-2]"#, r#"x^2"#);
    assert_case(r#"Denominator[(x + 1)^-2]"#, r#"(1 + x)^2"#);
    // A positive power still has denominator 1.
    assert_case(r#"Denominator[x^2]"#, r#"1"#);
  }
  #[test]
  fn numerator_bare_negative_power() {
    assert_case(r#"Numerator[x^-1]"#, r#"1"#);
    assert_case(r#"Numerator[x^-2]"#, r#"1"#);
    assert_case(r#"Numerator[a^-3]"#, r#"1"#);
    // A positive power is its own numerator.
    assert_case(r#"Numerator[x^2]"#, r#"x^2"#);
  }
  // A negative RATIONAL exponent (x^(-1/2) = 1/Sqrt[x]) is also a denominator
  // power. Previously negate_if_negative did not recognize Rational[-n, d].
  #[test]
  fn denominator_negative_rational_power() {
    assert_case(r#"Denominator[x^(-1/2)]"#, r#"Sqrt[x]"#);
    assert_case(r#"Denominator[x^(-3/2)]"#, r#"x^(3/2)"#);
    assert_case(r#"Denominator[1/Sqrt[2]]"#, r#"Sqrt[2]"#);
    // A positive fractional exponent has denominator 1.
    assert_case(r#"Denominator[x^(1/2)]"#, r#"1"#);
  }
  #[test]
  fn numerator_negative_rational_power() {
    assert_case(r#"Numerator[x^(-1/2)]"#, r#"1"#);
    assert_case(r#"Numerator[x^(-3/2)]"#, r#"1"#);
  }
  #[test]
  fn expand_1() {
    assert_case(r#"Expand[(x + y) ^ 3]"#, r#"x^3 + 3*x^2*y + 3*x*y^2 + y^3"#);
  }
  #[test]
  fn expand_2() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]"#,
      r#"a^2 + a*b + a*c + b*c + a*d + b*d"#,
    );
  }
  #[test]
  fn expand_3() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]; Expand[(a + b) (a + c + d) (e + f) + e a a]"#,
      r#"2*a^2*e + a*b*e + a*c*e + b*c*e + a*d*e + b*d*e + a^2*f + a*b*f + a*c*f + b*c*f + a*d*f + b*d*f"#,
    );
  }
  #[test]
  fn expand_4() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]; Expand[(a + b) (a + c + d) (e + f) + e a a]; Expand[(a + b) ^ 2 * (c + d)]"#,
      r#"a^2*c + 2*a*b*c + b^2*c + a^2*d + 2*a*b*d + b^2*d"#,
    );
  }
  #[test]
  fn expand_5() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]; Expand[(a + b) (a + c + d) (e + f) + e a a]; Expand[(a + b) ^ 2 * (c + d)]; Expand[(x + y) ^ 2 + x y]"#,
      r#"x^2 + 3*x*y + y^2"#,
    );
  }
  #[test]
  fn expand_6() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]; Expand[(a + b) (a + c + d) (e + f) + e a a]; Expand[(a + b) ^ 2 * (c + d)]; Expand[(x + y) ^ 2 + x y]; Expand[((a + b) (c + d)) ^ 2 + b (1 + a)]"#,
      r#"b + a*b + a^2*c^2 + 2*a*b*c^2 + b^2*c^2 + 2*a^2*c*d + 4*a*b*c*d + 2*b^2*c*d + a^2*d^2 + 2*a*b*d^2 + b^2*d^2"#,
    );
  }
  #[test]
  fn expand_7() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]; Expand[(a + b) (a + c + d) (e + f) + e a a]; Expand[(a + b) ^ 2 * (c + d)]; Expand[(x + y) ^ 2 + x y]; Expand[((a + b) (c + d)) ^ 2 + b (1 + a)]; Expand[{4 (x + y), 2 (x + y) -> 4 (x + y)}]"#,
      r#"{4*x + 4*y, 2*x + 2*y -> 4*x + 4*y}"#,
    );
  }
  #[test]
  fn expand_8() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]; Expand[(a + b) (a + c + d) (e + f) + e a a]; Expand[(a + b) ^ 2 * (c + d)]; Expand[(x + y) ^ 2 + x y]; Expand[((a + b) (c + d)) ^ 2 + b (1 + a)]; Expand[{4 (x + y), 2 (x + y) -> 4 (x + y)}]; Expand[Sin[x + y], Trig -> True]"#,
      r#"Cos[y]*Sin[x] + Cos[x]*Sin[y]"#,
    );
  }
  #[test]
  fn expand_9() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]; Expand[(a + b) (a + c + d) (e + f) + e a a]; Expand[(a + b) ^ 2 * (c + d)]; Expand[(x + y) ^ 2 + x y]; Expand[((a + b) (c + d)) ^ 2 + b (1 + a)]; Expand[{4 (x + y), 2 (x + y) -> 4 (x + y)}]; Expand[Sin[x + y], Trig -> True]; Expand[Tanh[x + y], Trig -> True]"#,
      r#"(Cosh[y]*Sinh[x])/(Cosh[x]*Cosh[y] + Sinh[x]*Sinh[y]) + (Cosh[x]*Sinh[y])/(Cosh[x]*Cosh[y] + Sinh[x]*Sinh[y])"#,
    );
  }
  #[test]
  fn expand_10() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]; Expand[(a + b) (a + c + d) (e + f) + e a a]; Expand[(a + b) ^ 2 * (c + d)]; Expand[(x + y) ^ 2 + x y]; Expand[((a + b) (c + d)) ^ 2 + b (1 + a)]; Expand[{4 (x + y), 2 (x + y) -> 4 (x + y)}]; Expand[Sin[x + y], Trig -> True]; Expand[Tanh[x + y], Trig -> True]; Expand[Sin[x (1 + y)]]"#,
      r#"Sin[x*(1 + y)]"#,
    );
  }
  #[test]
  fn expand_11() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]; Expand[(a + b) (a + c + d) (e + f) + e a a]; Expand[(a + b) ^ 2 * (c + d)]; Expand[(x + y) ^ 2 + x y]; Expand[((a + b) (c + d)) ^ 2 + b (1 + a)]; Expand[{4 (x + y), 2 (x + y) -> 4 (x + y)}]; Expand[Sin[x + y], Trig -> True]; Expand[Tanh[x + y], Trig -> True]; Expand[Sin[x (1 + y)]]; Expand[(x+a)^2+(y+a)^2+(x+y)(x+a), y]"#,
      r#"a^2 + x*(a + x) + (a + x)^2 + 2*a*y + (a + x)*y + y^2"#,
    );
  }
  #[test]
  fn expand_12() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]; Expand[(a + b) (a + c + d) (e + f) + e a a]; Expand[(a + b) ^ 2 * (c + d)]; Expand[(x + y) ^ 2 + x y]; Expand[((a + b) (c + d)) ^ 2 + b (1 + a)]; Expand[{4 (x + y), 2 (x + y) -> 4 (x + y)}]; Expand[Sin[x + y], Trig -> True]; Expand[Tanh[x + y], Trig -> True]; Expand[Sin[x (1 + y)]]; Expand[(x+a)^2+(y+a)^2+(x+y)(x+a), y]; Expand[(1 + a)^12, Modulus -> 3]"#,
      r#"1 + a ^ 3 + a ^ 9 + a ^ 12"#,
    );
  }
  #[test]
  fn expand_13() {
    assert_case(
      r#"Expand[(x + y) ^ 3]; Expand[(a + b) (a + c + d)]; Expand[(a + b) (a + c + d) (e + f) + e a a]; Expand[(a + b) ^ 2 * (c + d)]; Expand[(x + y) ^ 2 + x y]; Expand[((a + b) (c + d)) ^ 2 + b (1 + a)]; Expand[{4 (x + y), 2 (x + y) -> 4 (x + y)}]; Expand[Sin[x + y], Trig -> True]; Expand[Tanh[x + y], Trig -> True]; Expand[Sin[x (1 + y)]]; Expand[(x+a)^2+(y+a)^2+(x+y)(x+a), y]; Expand[(1 + a)^12, Modulus -> 3]; Expand[(1 + a)^12, Modulus -> 4]"#,
      r#"1 + 2*a^2 + 3*a^4 + 3*a^8 + 2*a^10 + a^12"#,
    );
  }
  #[test]
  fn exponent_1() {
    assert_case(r#"Exponent[5 x^2 - 3 x + 7, x]"#, r#"2"#);
  }
  #[test]
  fn exponent_2() {
    assert_case(
      r#"Exponent[5 x^2 - 3 x + 7, x]; Exponent[(x^3 + 1)^2 + 1, x]"#,
      r#"6"#,
    );
  }
  #[test]
  fn exponent_3() {
    assert_case(
      r#"Exponent[5 x^2 - 3 x + 7, x]; Exponent[(x^3 + 1)^2 + 1, x]; Exponent[x^(n + 1) + Sqrt[x] + 1, x]"#,
      r#"Max[1 / 2, 1 + n]"#,
    );
  }
  #[test]
  fn exponent_4() {
    assert_case(
      r#"Exponent[5 x^2 - 3 x + 7, x]; Exponent[(x^3 + 1)^2 + 1, x]; Exponent[x^(n + 1) + Sqrt[x] + 1, x]; Exponent[x / y, y]"#,
      r#"-1"#,
    );
  }
  #[test]
  fn exponent_5() {
    assert_case(
      r#"Exponent[5 x^2 - 3 x + 7, x]; Exponent[(x^3 + 1)^2 + 1, x]; Exponent[x^(n + 1) + Sqrt[x] + 1, x]; Exponent[x / y, y]; Exponent[(x^2 + 1)^3 - 1, x, Min]"#,
      r#"2"#,
    );
  }
  #[test]
  fn exponent_6() {
    assert_case(
      r#"Exponent[5 x^2 - 3 x + 7, x]; Exponent[(x^3 + 1)^2 + 1, x]; Exponent[x^(n + 1) + Sqrt[x] + 1, x]; Exponent[x / y, y]; Exponent[(x^2 + 1)^3 - 1, x, Min]; Exponent[0, x]"#,
      r#"-Infinity"#,
    );
  }
  #[test]
  fn exponent_7() {
    assert_case(
      r#"Exponent[5 x^2 - 3 x + 7, x]; Exponent[(x^3 + 1)^2 + 1, x]; Exponent[x^(n + 1) + Sqrt[x] + 1, x]; Exponent[x / y, y]; Exponent[(x^2 + 1)^3 - 1, x, Min]; Exponent[0, x]; Exponent[1, x]"#,
      r#"0"#,
    );
  }
  #[test]
  fn factor_1() {
    assert_case(r#"Factor[x ^ 2 + 2 x + 1]"#, r#"(1 + x) ^ 2"#);
  }
  #[test]
  fn factor_2() {
    assert_case(
      r#"Factor[x ^ 2 + 2 x + 1]; Factor[1 / (x^2+2x+1) + 1 / (x^4+2x^2+1)]"#,
      r#"(2 + 2*x + 3*x^2 + x^4)/((1 + x)^2*(1 + x^2)^2)"#,
    );
  }
  #[test]
  fn factor_3() {
    assert_case(
      r#"Factor[x ^ 2 + 2 x + 1]; Factor[1 / (x^2+2x+1) + 1 / (x^4+2x^2+1)]; Factor[x a == x b + x c]"#,
      r#"a*x == (b + c)*x"#,
    );
  }
  #[test]
  fn factor_4() {
    assert_case(
      r#"Factor[x ^ 2 + 2 x + 1]; Factor[1 / (x^2+2x+1) + 1 / (x^4+2x^2+1)]; Factor[x a == x b + x c]; Factor[{x + x^2, 2 x + 2 y + 2}]"#,
      r#"{x*(1 + x), 2*(1 + x + y)}"#,
    );
  }
  #[test]
  fn factor_5() {
    assert_case(
      r#"Factor[x ^ 2 + 2 x + 1]; Factor[1 / (x^2+2x+1) + 1 / (x^4+2x^2+1)]; Factor[x a == x b + x c]; Factor[{x + x^2, 2 x + 2 y + 2}]; Factor[x ^ 3 + 3 x ^ 2 y + 3 x y ^ 2 + y ^ 3]"#,
      r#"(x + y) ^ 3"#,
    );
  }
  #[test]
  fn equal_3() {
    assert_case(
      r#"Factor[x ^ 2 + 2 x + 1]; Factor[1 / (x^2+2x+1) + 1 / (x^4+2x^2+1)]; Factor[x a == x b + x c]; Factor[{x + x^2, 2 x + 2 y + 2}]; Factor[x ^ 3 + 3 x ^ 2 y + 3 x y ^ 2 + y ^ 3]; x^2 - x == 0 // Factor"#,
      r#"(-1 + x)*x == 0"#,
    );
  }
  #[test]
  fn equal_4() {
    assert_case(
      r#"Factor[x ^ 2 + 2 x + 1]; Factor[1 / (x^2+2x+1) + 1 / (x^4+2x^2+1)]; Factor[x a == x b + x c]; Factor[{x + x^2, 2 x + 2 y + 2}]; Factor[x ^ 3 + 3 x ^ 2 y + 3 x y ^ 2 + y ^ 3]; x^2 - x == 0 // Factor; a == "A" // Factor // InputForm"#,
      r#"InputForm[a == "A"]"#,
    );
  }
  #[test]
  fn simplify_1() {
    assert_case(r#"Simplify[2*Sin[x]^2 + 2*Cos[x]^2]"#, r#"2"#);
  }
  #[test]
  fn simplify_2() {
    assert_case(r#"Simplify[2*Sin[x]^2 + 2*Cos[x]^2]; Simplify[x]"#, r#"x"#);
  }
  #[test]
  fn simplify_3() {
    assert_case(
      r#"Simplify[2*Sin[x]^2 + 2*Cos[x]^2]; Simplify[x]; Simplify[f[x]]"#,
      r#"f[x]"#,
    );
  }
  #[test]
  fn simplify_4() {
    assert_case(
      r#"Simplify[2*Sin[x]^2 + 2*Cos[x]^2]; Simplify[x]; Simplify[f[x]]; $Assumptions={a <= 0}; Simplify[ConditionalExpression[1, a > 0]]"#,
      r#"Undefined"#,
    );
  }
  #[test]
  fn simplify_5() {
    assert_case(
      r#"Simplify[2*Sin[x]^2 + 2*Cos[x]^2]; Simplify[x]; Simplify[f[x]]; $Assumptions={a <= 0}; Simplify[ConditionalExpression[1, a > 0]]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], { b > 0 }]"#,
      r#"Undefined"#,
    );
  }
  #[test]
  fn simplify_6() {
    assert_case(
      r#"Simplify[2*Sin[x]^2 + 2*Cos[x]^2]; Simplify[x]; Simplify[f[x]]; $Assumptions={a <= 0}; Simplify[ConditionalExpression[1, a > 0]]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], { b > 0 }]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], Assumptions -> { b > 0 }]"#,
      r#"ConditionalExpression[1, a > 0]"#,
    );
  }
  #[test]
  fn simplify_7() {
    assert_case(
      r#"Simplify[2*Sin[x]^2 + 2*Cos[x]^2]; Simplify[x]; Simplify[f[x]]; $Assumptions={a <= 0}; Simplify[ConditionalExpression[1, a > 0]]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], { b > 0 }]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], Assumptions -> { b > 0 }]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], {a>0},Assumptions -> { b > 0 }]"#,
      r#"1"#,
    );
  }
  #[test]
  fn simplify_8() {
    assert_case(
      r#"Simplify[2*Sin[x]^2 + 2*Cos[x]^2]; Simplify[x]; Simplify[f[x]]; $Assumptions={a <= 0}; Simplify[ConditionalExpression[1, a > 0]]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], { b > 0 }]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], Assumptions -> { b > 0 }]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], {a>0},Assumptions -> { b > 0 }]; $Assumptions={}; Simplify[20 Log[2]]"#,
      r#"20*Log[2]"#,
    );
  }
  #[test]
  fn simplify_9() {
    assert_case(
      r#"Simplify[2*Sin[x]^2 + 2*Cos[x]^2]; Simplify[x]; Simplify[f[x]]; $Assumptions={a <= 0}; Simplify[ConditionalExpression[1, a > 0]]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], { b > 0 }]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], Assumptions -> { b > 0 }]; Simplify[ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0], {a>0},Assumptions -> { b > 0 }]; $Assumptions={}; Simplify[20 Log[2]]; Simplify[20 Log[2], ComplexityFunction->LeafCount]"#,
      r#"Log[1048576]"#,
    );
  }
  #[test]
  fn full_simplify() {
    assert_case(r#"FullSimplify[2*Sin[x]^2 + 2*Cos[x]^2]"#, r#"2"#);
  }
  #[test]
  fn minimal_polynomial_1() {
    assert_case(r#"MinimalPolynomial[7, x]"#, r#"-7 + x"#);
  }
  #[test]
  fn minimal_polynomial_2() {
    assert_case(
      r#"MinimalPolynomial[7, x]; MinimalPolynomial[Sqrt[2] + Sqrt[3], x]"#,
      r#"1 - 10*x^2 + x^4"#,
    );
  }
  #[test]
  fn minimal_polynomial_3() {
    assert_case(
      r#"MinimalPolynomial[7, x]; MinimalPolynomial[Sqrt[2] + Sqrt[3], x]; MinimalPolynomial[Sqrt[1 + Sqrt[3]], x]"#,
      r#"-2 - 2*x^2 + x^4"#,
    );
  }
  #[test]
  fn minimal_polynomial_4() {
    assert_case(
      r#"MinimalPolynomial[7, x]; MinimalPolynomial[Sqrt[2] + Sqrt[3], x]; MinimalPolynomial[Sqrt[1 + Sqrt[3]], x]; MinimalPolynomial[Sqrt[I + Sqrt[6]], x]"#,
      r#"49 - 10*x^4 + x^8"#,
    );
  }
  #[test]
  fn numerator_1() {
    assert_case(r#"Numerator[2 / 3]"#, r#"2"#);
  }
  #[test]
  fn numerator_2() {
    assert_case(r#"Numerator[2 / 3]; Numerator[a / b]"#, r#"a"#);
  }
  #[test]
  fn numerator_3() {
    assert_case(
      r#"Numerator[2 / 3]; Numerator[a / b]; Numerator[(x - 1) (x - 2)/(x - 3)^2]"#,
      r#"(-2 + x)*(-1 + x)"#,
    );
  }
  #[test]
  fn numerator_4() {
    assert_case(
      r#"Numerator[2 / 3]; Numerator[a / b]; Numerator[(x - 1) (x - 2)/(x - 3)^2]; Numerator[3/7 + I/11]"#,
      r#"33 + 7*I"#,
    );
  }
  #[test]
  fn numerator_5() {
    assert_case(
      r#"Numerator[2 / 3]; Numerator[a / b]; Numerator[(x - 1) (x - 2)/(x - 3)^2]; Numerator[3/7 + I/11]; Numerator[{Sin[x], Cos[x], Tan[x], Csc[x], Sec[x], Cot[x]}, Trig -> True]"#,
      r#"{Sin[x], Cos[x], Sin[x], 1, 1, Cos[x]}"#,
    );
  }
  #[test]
  fn numerator_6() {
    assert_case(
      r#"Numerator[2 / 3]; Numerator[a / b]; Numerator[(x - 1) (x - 2)/(x - 3)^2]; Numerator[3/7 + I/11]; Numerator[{Sin[x], Cos[x], Tan[x], Csc[x], Sec[x], Cot[x]}, Trig -> True]; Numerator[{Sinh[x], Cosh[x], Tanh[x], Csch[x], Sech[x], Coth[x]}, Trig -> True]"#,
      r#"{Sinh[x], Cosh[x], Sinh[x], 1, 1, Cosh[x]}"#,
    );
  }
  #[test]
  fn set_1() {
    assert_case(
      r#"Numerator[2 / 3]; Numerator[a / b]; Numerator[(x - 1) (x - 2)/(x - 3)^2]; Numerator[3/7 + I/11]; Numerator[{Sin[x], Cos[x], Tan[x], Csc[x], Sec[x], Cot[x]}, Trig -> True]; Numerator[{Sinh[x], Cosh[x], Tanh[x], Csch[x], Sech[x], Coth[x]}, Trig -> True]; expr = 5/7 (x - 1)^2/(x - 2)^3 a^b c^-d"#,
      r#"(5*a^b*(-1 + x)^2)/(7*c^d*(-2 + x)^3)"#,
    );
  }
  #[test]
  fn set_2() {
    assert_case(
      r#"Numerator[2 / 3]; Numerator[a / b]; Numerator[(x - 1) (x - 2)/(x - 3)^2]; Numerator[3/7 + I/11]; Numerator[{Sin[x], Cos[x], Tan[x], Csc[x], Sec[x], Cot[x]}, Trig -> True]; Numerator[{Sinh[x], Cosh[x], Tanh[x], Csch[x], Sech[x], Coth[x]}, Trig -> True]; expr = 5/7 (x - 1)^2/(x - 2)^3 a^b c^-d; num = Numerator[expr]"#,
      r#"5*a^b*(-1 + x)^2"#,
    );
  }
  #[test]
  fn set_3() {
    assert_case(
      r#"Numerator[2 / 3]; Numerator[a / b]; Numerator[(x - 1) (x - 2)/(x - 3)^2]; Numerator[3/7 + I/11]; Numerator[{Sin[x], Cos[x], Tan[x], Csc[x], Sec[x], Cot[x]}, Trig -> True]; Numerator[{Sinh[x], Cosh[x], Tanh[x], Csch[x], Sech[x], Coth[x]}, Trig -> True]; expr = 5/7 (x - 1)^2/(x - 2)^3 a^b c^-d; num = Numerator[expr]; den = Denominator[expr]"#,
      r#"7*c^d*(-2 + x)^3"#,
    );
  }
  #[test]
  fn equal_5() {
    assert_case(
      r#"Numerator[2 / 3]; Numerator[a / b]; Numerator[(x - 1) (x - 2)/(x - 3)^2]; Numerator[3/7 + I/11]; Numerator[{Sin[x], Cos[x], Tan[x], Csc[x], Sec[x], Cot[x]}, Trig -> True]; Numerator[{Sinh[x], Cosh[x], Tanh[x], Csch[x], Sech[x], Coth[x]}, Trig -> True]; expr = 5/7 (x - 1)^2/(x - 2)^3 a^b c^-d; num = Numerator[expr]; den = Denominator[expr]; expr === num / den"#,
      r#"True"#,
    );
  }
  #[test]
  fn polynomial_q_1() {
    assert_case(r#"PolynomialQ[x^2]"#, r#"True"#);
  }
  #[test]
  fn polynomial_q_2() {
    assert_case(r#"PolynomialQ[x^2]; PolynomialQ[2]"#, r#"True"#);
  }
  #[test]
  fn polynomial_q_3() {
    assert_case(
      r#"PolynomialQ[x^2]; PolynomialQ[2]; PolynomialQ[x^2 + x/y]"#,
      r#"False"#,
    );
  }
  #[test]
  fn polynomial_q_4() {
    assert_case(
      r#"PolynomialQ[x^2]; PolynomialQ[2]; PolynomialQ[x^2 + x/y]; PolynomialQ[x^3 - 2 x/y + 3xz, x]"#,
      r#"True"#,
    );
  }
  #[test]
  fn polynomial_q_5() {
    assert_case(
      r#"PolynomialQ[x^2]; PolynomialQ[2]; PolynomialQ[x^2 + x/y]; PolynomialQ[x^3 - 2 x/y + 3xz, x]; PolynomialQ[x^3 - 2 x/y^2 + 3xz, y]"#,
      r#"False"#,
    );
  }
  #[test]
  fn polynomial_q_6() {
    assert_case(
      r#"PolynomialQ[x^2]; PolynomialQ[2]; PolynomialQ[x^2 + x/y]; PolynomialQ[x^3 - 2 x/y + 3xz, x]; PolynomialQ[x^3 - 2 x/y^2 + 3xz, y]; PolynomialQ[f[a] + f[a]^2, f[a]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn polynomial_q_7() {
    assert_case(
      r#"PolynomialQ[x^2]; PolynomialQ[2]; PolynomialQ[x^2 + x/y]; PolynomialQ[x^3 - 2 x/y + 3xz, x]; PolynomialQ[x^3 - 2 x/y^2 + 3xz, y]; PolynomialQ[f[a] + f[a]^2, f[a]]; PolynomialQ[x^2 + axy^2 - bSin[c], {x, y}]"#,
      r#"True"#,
    );
  }
  #[test]
  fn polynomial_q_8() {
    assert_case(
      r#"PolynomialQ[x^2]; PolynomialQ[2]; PolynomialQ[x^2 + x/y]; PolynomialQ[x^3 - 2 x/y + 3xz, x]; PolynomialQ[x^3 - 2 x/y^2 + 3xz, y]; PolynomialQ[f[a] + f[a]^2, f[a]]; PolynomialQ[x^2 + axy^2 - bSin[c], {x, y}]; PolynomialQ[x^2 + axy^2 - bSin[c], {a, b, c}]"#,
      r#"False"#,
    );
  }
  #[test]
  fn together_1() {
    assert_case(r#"Together[a / c + b / c]"#, r#"(a + b) / c"#);
  }
  #[test]
  fn together_2() {
    assert_case(
      r#"Together[a / c + b / c]; Together[{x / (y+1) + x / (y+1)^2}]"#,
      r#"{(x*(2 + y))/(1 + y)^2}"#,
    );
  }
  #[test]
  fn together_3() {
    assert_case(
      r#"Together[a / c + b / c]; Together[{x / (y+1) + x / (y+1)^2}]; Together[f[a / c + b / c]]"#,
      r#"f[a / c + b / c]"#,
    );
  }
  #[test]
  fn together_shared_symbol_factor_of_product_denominators() {
    // `e` occurs in both denominators once; it must not enter the common
    // denominator twice (was `(3 e + 2 e p)/(e e (1 + p) (2 + p))`).
    assert_case(
      r#"Together[1/(e (2 + p)) + 1/(e (1 + p))]"#,
      r#"(3 + 2*p)/(e*(1 + p)*(2 + p))"#,
    );
    assert_case(
      r#"Together[1/((2 + p) e) + 1/(2 + p)^2]"#,
      r#"(2 + e + p)/(e*(2 + p)^2)"#,
    );
    assert_case(
      r#"Together[(-a + (a (1 + p))/(2 + p))/(e (-1 - p))]"#,
      r#"a/(e*(1 + p)*(2 + p))"#,
    );
  }
  #[test]
  fn find_maximum_constrained_large_erfc_objective() {
    // A big objective with nested `Erfc` terms and non-integer powers: the
    // constrained search stays on the compiled numeric path and skips the
    // exact solver's clean-up, so it finishes instead of stalling.
    assert_case(
      r#"f = Sum[Exp[-a i] Erfc[-(L - i)/(i + 1)] L^(1/(i + 2)) Log[L + i a + 2], {i, 1, 8}] - (a - 1)^2 (L - 3)^2 Erfc[a L]; r = FindMaximum[{f, L >= 1 && a > 0}, {{L, 1}, {a, 0}}]; {LeafCount[f] > 150, Head[r], Length[r], NumberQ[r[[1]]], r[[2, 1, 2]] >= 1, r[[2, 2, 2]] > 0}"#,
      r#"{True, List, 2, True, True, True}"#,
    );
  }
  #[test]
  fn find_maximum_1() {
    assert_case(r#"FindMaximum[-(x-3)^2+2., {x, 1}]"#, r#"{2., {x -> 3.}}"#);
  }
  #[test]
  fn find_maximum_2() {
    assert_case(
      r#"FindMaximum[-(x-3)^2+2., {x, 1}]; FindMaximum[-10*^-30 *(x-3)^2+2., {x, 1}]"#,
      r#"{2., {x -> 3.}}"#,
    );
  }
  #[test]
  fn find_maximum_3() {
    assert_case(
      r#"FindMaximum[-(x-3)^2+2., {x, 1}]; FindMaximum[-10*^-30 *(x-3)^2+2., {x, 1}]; FindMaximum[Sin[x], {x, 1}]"#,
      r#"{1., {x -> 1.5707963267948957}}"#,
    );
  }
  #[test]
  fn find_maximum_accepts_options() {
    // Trailing options (Method, MaxIterations, ...) must not abort the
    // call. Wolfram accepts the 3-arg form; Woxi previously rejected it
    // with FindMaximum::argrx.
    assert_case(
      r#"FindMaximum[-(x-3)^2+2., {x, 1}, MaxIterations->2]"#,
      r#"{2., {x -> 3.}}"#,
    );
    assert_case(
      r#"FindMaximum[Sin[x], {x, 1}, Method->"Newton"]"#,
      r#"{1., {x -> 1.5707963267948957}}"#,
    );
  }
  #[test]
  fn find_maximum_several_constraints() {
    assert_case(
      r#"FindMaximum[{9 - x^2 - y^2, -3 <= x <= 3, -3 <= y <= 3}, {{x, 0.1}, {y, 0.1}}]"#,
      r#"{9., {x -> 0., y -> 0.}}"#,
    );
  }
  #[test]
  fn find_minimum_several_constraints() {
    assert_case(
      r#"FindMinimum[{(x - 5)^2, x >= 1, x <= 3}, {x, 2}]"#,
      r#"{4., {x -> 3.}}"#,
    );
  }
  #[test]
  fn find_maximum_boole_objective_is_silent() {
    assert_case(
      r#"FindMaximum[{(9 - x^2 - y^2) Boole[x^2 + y^2 < 9], -3 <= x <= 3, -3 <= y <= 3}, {x, y}]"#,
      r#"{9., {x -> 0., y -> 0.}}"#,
    );
  }
  // Past a handful of variables the Hessian is differenced from the symbolic
  // gradient instead of being built symbolically (n² second derivatives).
  #[test]
  fn find_minimum_many_coupled_variables() {
    assert_case(
      r#"r = FindMinimum[(a-1)^2+(b-2)^2+(c-3)^2+(d-4)^2+(e-5)^2+(f-6)^2+(g-7)^2+(h-8)^2+(a+b+c+d+e+f+g+h)^2, {{a,0},{b,0},{c,0},{d,0},{e,0},{f,0},{g,0},{h,0}}]; {Round[r[[1]], 0.001], Round[r[[2, All, 2]], 0.001]}"#,
      "{144., {-3., -2., -1., 0., 1., 2., 3., 4.}}",
    );
  }
  #[test]
  fn find_minimum_1() {
    assert_case(r#"FindMinimum[(x-3)^2+2., {x, 1}]"#, r#"{2., {x -> 3.}}"#);
  }
  // At x = 1 machine arithmetic gives `E^800 (E^-800 - …)` = inf * 0. The
  // compiled objective is re-evaluated past machine range, where (as in
  // Wolfram) the overflow survives and the underflow flushes to 0.
  #[test]
  fn find_minimum_overflow_times_underflow() {
    assert_case(
      r#"Last[FindMinimum[(Exp[800 x] (Exp[-800 x] - Exp[-800 x - x^2]) - 1/2)^2, {x, 1}]]"#,
      r#"{x -> 1.}"#,
    );
  }
  #[test]
  fn find_minimum_2() {
    assert_case(
      r#"FindMinimum[(x-3)^2+2., {x, 1}]; FindMinimum[10*^-30 *(x-3)^2+2., {x, 1}]"#,
      r#"{2., {x -> 3.}}"#,
    );
  }
  #[test]
  fn find_minimum_3() {
    assert_case(
      r#"FindMinimum[(x-3)^2+2., {x, 1}]; FindMinimum[10*^-30 *(x-3)^2+2., {x, 1}]; FindMinimum[Sin[x], {x, 1}]"#,
      r#"{-1., {x -> -1.5707963267955243}}"#,
    );
  }
  #[test]
  fn nminvalue_bounded_interval() {
    // NMinValue[{f, a <= x <= b}, x] minimizes over the bounded interval,
    // even for a non-convex/oscillatory objective. Matches wolframscript's
    // -2.4050151239695476.
    assert_case(
      r#"f = Sin[Sqrt[2] x] + Sin[x]; NMinValue[{D[f, x], 0 <= x <= 20}, x]"#,
      r#"-2.4050151239695476"#,
    );
  }
  #[test]
  fn nmaxvalue_bounded_interval() {
    assert_case(
      r#"f = Sin[Sqrt[2] x] + Sin[x]; NMaxValue[{D[f, x], 0 <= x <= 20}, x]"#,
      r#"2.414213562373095"#,
    );
  }
  #[test]
  fn find_root_1() {
    assert_case(
      r#"FindRoot[Cos[x], {x, 1}]"#,
      r#"{x -> 1.5707963267948966}"#,
    );
  }
  #[test]
  fn find_root_2() {
    assert_case(
      r#"FindRoot[Cos[x], {x, 1}]; FindRoot[Sin[x] + Exp[x],{x, 0}]"#,
      r#"{x -> -0.5885327439818611}"#,
    );
  }
  #[test]
  fn find_root_3() {
    assert_case(
      r#"FindRoot[Cos[x], {x, 1}]; FindRoot[Sin[x] + Exp[x],{x, 0}]; FindRoot[Sin[x] + Exp[x] == Pi,{x, 0}]"#,
      r#"{x -> 0.8668152399114581}"#,
    );
  }
  #[test]
  fn find_root_4() {
    assert_case(
      r#"FindRoot[Cos[x], {x, 1}]; FindRoot[Sin[x] + Exp[x],{x, 0}]; FindRoot[Sin[x] + Exp[x] == Pi,{x, 0}]; x = "I am the result!"; FindRoot[Tan[x] + Sin[x] == Pi, {x, 1}]"#,
      r#"{"I am the result!" -> 1.1491129543142686}"#,
    );
  }
  #[test]
  fn solve_1() {
    assert_case(
      r#"Solve[-4 - 4 x + x^4 + x^5 == 0, x, Integers]"#,
      r#"{{x -> -1}}"#,
    );
  }
  #[test]
  fn solve_2() {
    assert_case(
      r#"Solve[-4 - 4 x + x^4 + x^5 == 0, x, Integers]; Solve[x^4 == 4, x, Integers]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn solve_3() {
    assert_case(r#"Solve[x^3 == 1, x, Reals]"#, r#"{{x -> 1}}"#);
  }
  #[test]
  fn root_1() {
    assert_case(r#"Root[#1 ^ 2 - 1&, 1]"#, r#"-1"#);
  }
  #[test]
  fn root_2() {
    assert_case(r#"Root[#1 ^ 2 - 1&, 1]; Root[#1 ^ 2 - 1&, 2]"#, r#"1"#);
  }
  #[test]
  fn root_3() {
    assert_case(
      r#"Root[#1 ^ 2 - 1&, 1]; Root[#1 ^ 2 - 1&, 2]; Root[#1 ^ 5 + 2 #1 + 1&, 2]"#,
      r#"Root[1 + 2*#1 + #1^5 & , 2, 0]"#,
    );
  }

  #[test]
  fn root_three_argument_form_accepted() {
    // wolframscript prints Root with an explicit 0 (exact) tag. Calling
    // Root[f, k, 0] directly should not emit `Root::argrx` and should
    // come back unchanged (it is already in canonical form).
    assert_case(
      r#"Root[1 + 2*#1 + #1^5 & , 1, 0]"#,
      r#"Root[1 + 2*#1 + #1^5 & , 1, 0]"#,
    );
    assert_case(
      r#"Root[1 + 2*#1 + #1^5 & , 3, 0]"#,
      r#"Root[1 + 2*#1 + #1^5 & , 3, 0]"#,
    );
  }

  #[test]
  fn solve_unsolvable_quintic_returns_root_list() {
    // The audit's Root diff case. wolframscript returns five Root
    // expressions for an irreducible quintic with no radical solution.
    assert_case(
      r#"Solve[x^5 + 2*x + 1 == 0, x]"#,
      r#"{{x -> Root[1 + 2*#1 + #1^5 & , 1, 0]}, {x -> Root[1 + 2*#1 + #1^5 & , 2, 0]}, {x -> Root[1 + 2*#1 + #1^5 & , 3, 0]}, {x -> Root[1 + 2*#1 + #1^5 & , 4, 0]}, {x -> Root[1 + 2*#1 + #1^5 & , 5, 0]}}"#,
    );
  }
  #[test]
  fn solve_4() {
    assert_case(r#"Solve[x ^ 2 - 3 x == 4, x]"#, r#"{{x -> -1}, {x -> 4}}"#);
  }
  #[test]
  fn solve_5() {
    assert_case(
      r#"Solve[x ^ 2 - 3 x == 4, x]; Solve[4 y - 8 == 0, y]"#,
      r#"{{y -> 2}}"#,
    );
  }
  #[test]
  fn equal_6() {
    assert_case(
      r#"Solve[x ^ 2 - 3 x == 4, x]; Solve[4 y - 8 == 0, y]; sol = Solve[2 x^2 - 10 x - 12 == 0, x]"#,
      r#"{{x -> -1}, {x -> 6}}"#,
    );
  }
  #[test]
  fn divide() {
    assert_case(
      r#"Solve[x ^ 2 - 3 x == 4, x]; Solve[4 y - 8 == 0, y]; sol = Solve[2 x^2 - 10 x - 12 == 0, x]; x /. sol"#,
      r#"{-1, 6}"#,
    );
  }
  #[test]
  fn solve_6() {
    assert_case(
      r#"Solve[x ^ 2 - 3 x == 4, x]; Solve[4 y - 8 == 0, y]; sol = Solve[2 x^2 - 10 x - 12 == 0, x]; x /. sol; Solve[x + 1 == x, x]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn solve_7() {
    assert_case(
      r#"Solve[x ^ 2 - 3 x == 4, x]; Solve[4 y - 8 == 0, y]; sol = Solve[2 x^2 - 10 x - 12 == 0, x]; x /. sol; Solve[x + 1 == x, x]; Solve[x ^ 2 == x ^ 2, x]"#,
      r#"{{}}"#,
    );
  }
  #[test]
  fn solve_8() {
    assert_case(
      r#"Solve[x ^ 2 - 3 x == 4, x]; Solve[4 y - 8 == 0, y]; sol = Solve[2 x^2 - 10 x - 12 == 0, x]; x /. sol; Solve[x + 1 == x, x]; Solve[x ^ 2 == x ^ 2, x]; Solve[x / (x ^ 2 + 1) == 1, x]"#,
      r#"{{x -> (-1)^(1/3)}, {x -> -(-1)^(2/3)}}"#,
    );
  }
  #[test]
  fn solve_9() {
    assert_case(
      r#"Solve[x ^ 2 - 3 x == 4, x]; Solve[4 y - 8 == 0, y]; sol = Solve[2 x^2 - 10 x - 12 == 0, x]; x /. sol; Solve[x + 1 == x, x]; Solve[x ^ 2 == x ^ 2, x]; Solve[x / (x ^ 2 + 1) == 1, x]; Solve[(x^2 + 3 x + 2)/(4 x - 2) == 0, x]"#,
      r#"{{x -> -2}, {x -> -1}}"#,
    );
  }
  #[test]
  fn solve_10() {
    assert_case(
      r#"Solve[x ^ 2 - 3 x == 4, x]; Solve[4 y - 8 == 0, y]; sol = Solve[2 x^2 - 10 x - 12 == 0, x]; x /. sol; Solve[x + 1 == x, x]; Solve[x ^ 2 == x ^ 2, x]; Solve[x / (x ^ 2 + 1) == 1, x]; Solve[(x^2 + 3 x + 2)/(4 x - 2) == 0, x]; Solve[Cos[x] == 0, x]"#,
      r#"{{x -> ConditionalExpression[-1/2*Pi + 2*Pi*C[1], Element[C[1], Integers]]}, {x -> ConditionalExpression[Pi/2 + 2*Pi*C[1], Element[C[1], Integers]]}}"#,
    );
  }
  #[test]
  fn solve_11() {
    assert_case(
      r#"Solve[x ^ 2 - 3 x == 4, x]; Solve[4 y - 8 == 0, y]; sol = Solve[2 x^2 - 10 x - 12 == 0, x]; x /. sol; Solve[x + 1 == x, x]; Solve[x ^ 2 == x ^ 2, x]; Solve[x / (x ^ 2 + 1) == 1, x]; Solve[(x^2 + 3 x + 2)/(4 x - 2) == 0, x]; Solve[Cos[x] == 0, x]; Solve[f[x + y] == 3, f[x + y]]"#,
      r#"{{f[x + y] -> 3}}"#,
    );
  }
  #[test]
  fn simplify_10() {
    assert_case(
      r#"LeastSquares[{{1, 2}, {2, 3}, {5, 6}}, {1, 5, 3}]; Simplify[LeastSquares[{{1, 2}, {2, 3}, {5, 6}}, {1, x, 3}]]"#,
      r#"{(-4*(-3 + 2*x))/13, (-4 + 7*x)/13}"#,
    );
  }
  #[test]
  fn least_squares() {
    assert_case(
      r#"LeastSquares[{{1, 2}, {2, 3}, {5, 6}}, {1, 5, 3}]; Simplify[LeastSquares[{{1, 2}, {2, 3}, {5, 6}}, {1, x, 3}]]; LeastSquares[{{1, 1, 1}, {1, 1, 2}}, {1, 3}]"#,
      r#"{-1/2, -1/2, 2}"#,
    );
  }
  #[test]
  fn simplify_11() {
    assert_case(
      r#"Simplify[Gamma[z] - (z - 1)!]"#,
      r#"-(-1 + z)! + Gamma[z]"#,
    );
  }
  #[test]
  fn gamma_1() {
    assert_case(r#"Simplify[Gamma[z] - (z - 1)!]; Gamma[8]"#, r#"5040"#);
  }
  #[test]
  fn gamma_2() {
    assert_case(
      r#"Simplify[Gamma[z] - (z - 1)!]; Gamma[8]; Gamma[1/2]"#,
      r#"Sqrt[Pi]"#,
    );
  }
  #[test]
  fn gamma_3() {
    assert_case(
      r#"Simplify[Gamma[z] - (z - 1)!]; Gamma[8]; Gamma[1/2]; Gamma[123.78]"#,
      r#"4.210777742909557*^204"#,
    );
  }
  #[test]
  fn gamma_4() {
    assert_case(
      r#"Simplify[Gamma[z] - (z - 1)!]; Gamma[8]; Gamma[1/2]; Gamma[123.78]; Gamma[1. + I]"#,
      r#"0.49801566811835557 - 0.15494982830181037*I"#,
    );
  }
  #[test]
  fn gamma_5() {
    assert_case(
      r#"Simplify[Gamma[z] - (z - 1)!]; Gamma[8]; Gamma[1/2]; Gamma[123.78]; Gamma[1. + I]; Gamma[1, x]"#,
      r#"E ^ (-x)"#,
    );
  }
  #[test]
  fn gamma_6() {
    assert_case(
      r#"Simplify[Gamma[z] - (z - 1)!]; Gamma[8]; Gamma[1/2]; Gamma[123.78]; Gamma[1. + I]; Gamma[1, x]; Gamma[0, x]"#,
      r#"Gamma[0, x]"#,
    );
  }
  #[test]
  fn boolean_q() {
    assert_case(
      r#"BooleanQ["string"]; BooleanQ[Together[x/y + y/x]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn max() {
    assert_case(
      r#"BooleanQ["string"]; BooleanQ[Together[x/y + y/x]]; Max[x]"#,
      r#"x"#,
    );
  }
  #[test]
  fn min() {
    assert_case(
      r#"BooleanQ["string"]; BooleanQ[Together[x/y + y/x]]; Max[x]; Min[x]"#,
      r#"x"#,
    );
  }
  #[test]
  fn unequal_1() {
    assert_case(
      r#"BooleanQ["string"]; BooleanQ[Together[x/y + y/x]]; Max[x]; Min[x]; Pi != N[Pi]"#,
      r#"False"#,
    );
  }
  #[test]
  fn unequal_2() {
    assert_case(
      r#"BooleanQ["string"]; BooleanQ[Together[x/y + y/x]]; Max[x]; Min[x]; Pi != N[Pi]; a_ != b_"#,
      r#"(a_) != (b_)"#,
    );
  }
  #[test]
  fn unequal_3() {
    assert_case(
      r#"BooleanQ["string"]; BooleanQ[Together[x/y + y/x]]; Max[x]; Min[x]; Pi != N[Pi]; a_ != b_; Clear[a, b];a != a != a"#,
      r#"False"#,
    );
  }
  #[test]
  fn string_literal() {
    assert_case(
      r#"BooleanQ["string"]; BooleanQ[Together[x/y + y/x]]; Max[x]; Min[x]; Pi != N[Pi]; a_ != b_; Clear[a, b];a != a != a; "abc" != "def" != "abc""#,
      r#"False"#,
    );
  }
  #[test]
  fn unequal_4() {
    assert_case(
      r#"BooleanQ["string"]; BooleanQ[Together[x/y + y/x]]; Max[x]; Min[x]; Pi != N[Pi]; a_ != b_; Clear[a, b];a != a != a; "abc" != "def" != "abc"; a != b != a"#,
      r#"a != b != a"#,
    );
  }
  #[test]
  fn solve_12() {
    assert_case(r#"Solve[x^2 +1 == 0, x]"#, r#"{{x -> -I}, {x -> I}}"#);
  }
  #[test]
  fn solve_13() {
    assert_case(
      r#"Solve[x^2 +1 == 0, x]; Solve[x^5==x,x]"#,
      r#"{{x -> -1}, {x -> 0}, {x -> -I}, {x -> I}, {x -> 1}}"#,
    );
  }
  #[test]
  fn apart_5() {
    assert_case(
      r#"Attributes[f] = {HoldAll}; Apart[f[x + x]]"#,
      r#"f[x + x]"#,
    );
  }
  #[test]
  fn apart_6() {
    assert_case(
      r#"Attributes[f] = {HoldAll}; Apart[f[x + x]]; Attributes[f] = {}; Apart[f[x + x]]"#,
      r#"f[2*x]"#,
    );
  }
}

mod irreducible_polynomial_q {
  use super::*;

  #[test]
  fn irreducible_univariate() {
    // Irreducible over the rationals.
    assert_eq!(
      interpret("IrreduciblePolynomialQ[x^2 + 1]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("IrreduciblePolynomialQ[x^4 + 1]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("IrreduciblePolynomialQ[x^2 + x + 1]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("IrreduciblePolynomialQ[x^6 + x^3 + 1]").unwrap(),
      "True"
    );
    // Linear polynomials are irreducible.
    assert_eq!(interpret("IrreduciblePolynomialQ[x]").unwrap(), "True");
    assert_eq!(interpret("IrreduciblePolynomialQ[x + 1]").unwrap(), "True");
  }

  #[test]
  fn modulus_option_tests_over_gf_p() {
    for (input, expected) in [
      ("IrreduciblePolynomialQ[x^4 + x + 1, Modulus -> 2]", "True"),
      (
        "IrreduciblePolynomialQ[x^4 + x^2 + 1, Modulus -> 2]",
        "False",
      ),
      ("IrreduciblePolynomialQ[x + 1, Modulus -> 2]", "True"),
      ("IrreduciblePolynomialQ[7, Modulus -> 2]", "False"),
      ("IrreduciblePolynomialQ[(x + 1)^2, Modulus -> 2]", "False"),
      // Scalar multiples do not affect irreducibility
      (
        "IrreduciblePolynomialQ[2*x^2 + 2*x + 2, Modulus -> 5]",
        "True",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn reducible_univariate() {
    assert_eq!(
      interpret("IrreduciblePolynomialQ[x^2 - 1]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("IrreduciblePolynomialQ[x^3 - x]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("IrreduciblePolynomialQ[x^4 - 1]").unwrap(),
      "False"
    );
    // Repeated factor (x+1)^2 — not irreducible.
    assert_eq!(
      interpret("IrreduciblePolynomialQ[x^2 + 2 x + 1]").unwrap(),
      "False"
    );
  }

  #[test]
  fn constant_content_is_ignored() {
    // 2 (x^2 + 1) — the numeric content does not count as a factor.
    assert_eq!(
      interpret("IrreduciblePolynomialQ[2 x^2 + 2]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("IrreduciblePolynomialQ[3 x + 6]").unwrap(),
      "True"
    );
    // Rational coefficients are allowed.
    assert_eq!(
      interpret("IrreduciblePolynomialQ[x^2/4 + 1]").unwrap(),
      "True"
    );
  }

  #[test]
  fn multivariate() {
    assert_eq!(
      interpret("IrreduciblePolynomialQ[x^2 + y^2]").unwrap(),
      "True"
    );
    assert_eq!(interpret("IrreduciblePolynomialQ[x*y]").unwrap(), "False");
  }

  #[test]
  fn constants_are_not_irreducible() {
    assert_eq!(interpret("IrreduciblePolynomialQ[5]").unwrap(), "False");
    assert_eq!(interpret("IrreduciblePolynomialQ[6]").unwrap(), "False");
    assert_eq!(interpret("IrreduciblePolynomialQ[0]").unwrap(), "False");
    assert_eq!(interpret("IrreduciblePolynomialQ[1]").unwrap(), "False");
    assert_eq!(interpret("IrreduciblePolynomialQ[Pi]").unwrap(), "False");
    assert_eq!(interpret("IrreduciblePolynomialQ[E]").unwrap(), "False");
  }
}

mod primitive_polynomial_q {
  use super::*;

  // Primitive polynomials over GF(2): x is a generator of GF(2^d)*.
  #[test]
  fn primitive_over_gf2() {
    assert_eq!(
      interpret("PrimitivePolynomialQ[1 + x + x^2, 2]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("PrimitivePolynomialQ[1 + x + x^3, 2]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("PrimitivePolynomialQ[1 + x^2 + x^3, 2]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("PrimitivePolynomialQ[1 + x + x^4, 2]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("PrimitivePolynomialQ[x^5 + x^2 + 1, 2]").unwrap(),
      "True"
    );
    // Degree 1: x + 1 has root 1, the generator of GF(2)*.
    assert_eq!(interpret("PrimitivePolynomialQ[1 + x, 2]").unwrap(), "True");
  }

  // Reducible polynomials and ones with a zero constant term are not primitive.
  #[test]
  fn reducible_or_nonunit_is_not_primitive() {
    // 1 + x^3 = (1 + x)(1 + x + x^2) over GF(2).
    assert_eq!(
      interpret("PrimitivePolynomialQ[1 + x^3, 2]").unwrap(),
      "False"
    );
    // 1 + x^2 = (1 + x)^2 over GF(2).
    assert_eq!(
      interpret("PrimitivePolynomialQ[1 + x^2, 2]").unwrap(),
      "False"
    );
    // x has a zero constant term, so x is not a unit.
    assert_eq!(interpret("PrimitivePolynomialQ[x, 2]").unwrap(), "False");
  }

  // Irreducible but not primitive: the order of x is a proper divisor of
  // p^d - 1. 1 + x + x^2 + x^3 + x^4 is the 5th cyclotomic polynomial, whose
  // roots have order 5, not 2^4 - 1 = 15.
  #[test]
  fn irreducible_but_not_primitive() {
    assert_eq!(
      interpret("PrimitivePolynomialQ[1 + x + x^2 + x^3 + x^4, 2]").unwrap(),
      "False"
    );
  }

  // Odd prime moduli.
  #[test]
  fn primitive_over_odd_primes() {
    assert_eq!(
      interpret("PrimitivePolynomialQ[2 + x + x^2, 3]").unwrap(),
      "True"
    );
    // Irreducible over GF(3) but x has order 4, not 3^2 - 1 = 8.
    assert_eq!(
      interpret("PrimitivePolynomialQ[1 + x^2, 3]").unwrap(),
      "False"
    );
    // Reducible over GF(3): x = 1 is a root.
    assert_eq!(
      interpret("PrimitivePolynomialQ[1 + x + x^2, 3]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PrimitivePolynomialQ[3 + 2 x + x^2, 5]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("PrimitivePolynomialQ[x^4 + 3 x^3 + 2 x^2 + x + 7, 13]")
        .unwrap(),
      "True"
    );
  }

  // A composite modulus and the one-argument form stay unevaluated, matching
  // wolframscript (which issues nprimemod / argrx messages and echoes).
  #[test]
  fn unevaluated_forms() {
    assert_eq!(
      interpret("PrimitivePolynomialQ[1 + x + x^2, 4]").unwrap(),
      "PrimitivePolynomialQ[1 + x + x^2, 4]"
    );
    assert_eq!(
      interpret("PrimitivePolynomialQ[1 + x + x^2]").unwrap(),
      "PrimitivePolynomialQ[1 + x + x^2]"
    );
  }
}

mod inequality_display {
  use super::*;

  // A false numeric pair decides the chain; true numeric pairs at either
  // end are dropped, one in the middle stays.
  #[test]
  fn numeric_pairs_of_an_inequality() {
    assert_eq!(
      interpret(
        "{Inequality[x, LessEqual, 1, Less, 2], Inequality[x, LessEqual, 3, Less, 2], \
          Inequality[x, Less, 1, Less, 2, LessEqual, y], \
          Inequality[1, Less, 2, LessEqual, x, Less, y], Inequality[1, Less, 2, LessEqual, x]}"
      )
      .unwrap(),
      "{x <= 1, False, Inequality[x, Less, 1, Less, 2, LessEqual, y], \
       Inequality[2, LessEqual, x, Less, y], 2 <= x}"
    );
  }

  #[test]
  fn mixed_strictness_keeps_head() {
    // Regression: mixed-strictness Inequality used to print as the
    // chained 1 < x <= 10; wolframscript keeps the head in script mode
    assert_eq!(
      interpret("1 < x <= 10").unwrap(),
      "Inequality[1, Less, x, LessEqual, 10]"
    );
    assert_eq!(
      interpret("Inequality[1, Less, x, Less, 5]").unwrap(),
      "Inequality[1, Less, x, Less, 5]"
    );
  }

  #[test]
  fn numeric_inequalities_still_evaluate() {
    assert_eq!(interpret("1 < 3 <= 10").unwrap(), "True");
    assert_eq!(
      interpret("Inequality[1, Less, x, LessEqual, 10] /. x -> 0").unwrap(),
      "False"
    );
  }

  #[test]
  fn function_range_inequality_form() {
    assert_eq!(
      interpret("FunctionRange[1/(1 + x^2), x, y]").unwrap(),
      "Inequality[0, Less, y, LessEqual, 1]"
    );
  }
}

mod sinusoid_extremum_values {
  use super::super::case_helpers::assert_case;

  #[test]
  fn plain_sin_cos() {
    assert_case(r#"MinValue[Sin[x], x]"#, r#"-1"#);
    assert_case(r#"MaxValue[Sin[x], x]"#, r#"1"#);
  }

  #[test]
  fn scaled_and_shifted() {
    assert_case(r#"MinValue[2 Sin[x] + 1, x]"#, r#"-1"#);
    assert_case(r#"MaxValue[3 Cos[x] - 2, x]"#, r#"1"#);
    // Inner argument doesn't affect the range
    assert_case(r#"MinValue[2 Sin[3 x + 1] + 5, x]"#, r#"3"#);
    assert_case(r#"MaxValue[2 Sin[3 x + 1] + 5, x]"#, r#"7"#);
  }

  #[test]
  fn negative_and_rational_amplitudes() {
    assert_case(r#"MinValue[-4 Cos[2 x], x]"#, r#"-4"#);
    assert_case(r#"MinValue[Sin[x]/3, x]"#, r#"-1/3"#);
  }
}

mod groebner_basis {
  use super::*;

  #[test]
  fn linear_system() {
    assert_eq!(
      interpret("GroebnerBasis[{x + y, x - y}, {x, y}]").unwrap(),
      "{y, x}"
    );
  }

  // GroebnerBasis[polys, vars, Modulus -> p] computes over GF(p) with
  // monic generators and coefficients in [0, p).
  #[test]
  fn modulus_option_computes_over_gf_p() {
    for (input, expected) in [
      (
        "GroebnerBasis[{x^2 + y, y^2 + x}, {x, y}, Modulus -> 2]",
        "{y + y^4, x + y^2}",
      ),
      // Leading coefficients invert mod p (basis is monic)
      (
        "GroebnerBasis[{2*x + y, 3*y^2 - x}, {x, y}, Modulus -> 5]",
        "{y + y^2, x + 3*y}",
      ),
      (
        "GroebnerBasis[{x^2 - 1, x*y - 1}, {x, y}, Modulus -> 3]",
        "{2 + y^2, x + 2*y}",
      ),
      (
        "GroebnerBasis[{x^2 + 2*y, y^2 + 3*x}, {x, y}, Modulus -> 7]",
        "{4*y + y^4, x + 5*y^2}",
      ),
      // Rational input coefficients become modular inverses
      (
        "GroebnerBasis[{x/2 + y}, {x, y}, Modulus -> 5]",
        "{x + 2*y}",
      ),
      // The trivial ideal is {1}, and inputs vanishing mod p leave {}
      (
        "GroebnerBasis[{x^2 + y^2 - 1, x - y}, {x, y}, Modulus -> 2]",
        "{1}",
      ),
      ("GroebnerBasis[{6*x + 3}, {x}, Modulus -> 3]", "{}"),
      // Modulus -> 0 is ordinary arithmetic
      (
        "GroebnerBasis[{x^2 + y, y^2 + x}, {x, y}, Modulus -> 0]",
        "{y + y^4, x + y^2}",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn circle_and_line() {
    assert_eq!(
      interpret("GroebnerBasis[{x^2 + y^2 - 1, x - y}, {x, y}]").unwrap(),
      "{-1 + 2*y^2, x - y}"
    );
  }

  #[test]
  fn hyperbola_and_circle() {
    assert_eq!(
      interpret("GroebnerBasis[{x y - 1, x^2 + y^2 - 4}, {x, y}]").unwrap(),
      "{1 - 4*y^2 + y^4, x - 4*y + y^3}"
    );
  }

  #[test]
  fn cyclic_three() {
    assert_eq!(
      interpret(
        "GroebnerBasis[{x + y + z, x y + y z + z x, x y z - 1}, {x, y, z}]"
      )
      .unwrap(),
      "{-1 + z^3, y^2 + y*z + z^2, x + y + z}"
    );
  }

  #[test]
  fn normalization() {
    // Content is divided out
    assert_eq!(
      interpret("GroebnerBasis[{2 x + 2 y}, {x, y}]").unwrap(),
      "{x + y}"
    );
    assert_eq!(
      interpret("GroebnerBasis[{x^2 - 1}, {x}]").unwrap(),
      "{-1 + x^2}"
    );
  }

  #[test]
  fn inconsistent_system_is_unit_ideal() {
    assert_eq!(interpret("GroebnerBasis[{x, x + 1}, {x}]").unwrap(), "{1}");
  }

  #[test]
  fn unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("GroebnerBasis[{Sin[x]}, {x}]").unwrap(),
      "GroebnerBasis[{Sin[x]}, {x}]"
    );
  }

  /// A "variable" need not be a bare identifier — `f[x]`, say, is just as
  /// valid an indeterminate to real Mathematica as `x`. Regression: the
  /// variable list was required to hold only `Identifier`s, so a system
  /// written in terms of function applications never computed a basis.
  #[test]
  fn function_call_variables() {
    assert_eq!(
      interpret("GroebnerBasis[{f[x]^2 - f[x], f[x]*g[y] - 1}, {f[x], g[y]}]")
        .unwrap(),
      "{-1 + g[y], -1 + f[x]}"
    );
  }
}

mod resolve {
  use super::*;

  #[test]
  fn boolean_quantifiers_decided() {
    assert_eq!(
      interpret("Resolve[Exists[{p, q}, p && !q]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Resolve[ForAll[{p, q}, Xor[p, q]]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("Resolve[ForAll[p, p || !p]]").unwrap(), "True");
    assert_eq!(
      interpret("Resolve[ForAll[p, Exists[q, Xor[p, q]]]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Resolve[Exists[p, p && !p], Booleans]").unwrap(),
      "False"
    );
  }

  #[test]
  fn boolean_quantifiers_over_boolean_functions() {
    // Relations between two-place truth functions: BooleanFunction[15, 2]
    // is always true, BooleanFunction[9, 2] is the equivalence.
    for (code, expected) in [
      (
        "Resolve[ForAll[{p, q}, Implies[BooleanFunction[15, 2][p, q], \
         BooleanFunction[9, 2][p, q]]]]",
        "False",
      ),
      (
        "Resolve[ForAll[{p, q}, Implies[BooleanFunction[9, 2][p, q], \
         BooleanFunction[15, 2][p, q]]]]",
        "True",
      ),
      (
        "Resolve[Exists[{p, q}, BooleanFunction[15, 2][p, q] && \
         !BooleanFunction[9, 2][p, q]]]",
        "True",
      ),
      (
        "Resolve[Exists[{p, q}, BooleanFunction[6, 2][p, q] && \
         BooleanFunction[9, 2][p, q]]]",
        "False",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn boolean_quantifiers_with_free_variables() {
    assert_eq!(interpret("Resolve[Exists[p, p && q]]").unwrap(), "q");
    assert_eq!(
      interpret("Resolve[Exists[a, (a || b) && (!a || c)]]").unwrap(),
      "b || c"
    );
  }

  #[test]
  fn boolean_quantifiers_with_conditions() {
    // Exists[x, cond, body] and ForAll[x, cond, body]
    assert_eq!(interpret("Resolve[Exists[p, q, p && q]]").unwrap(), "q");
    assert_eq!(interpret("Resolve[ForAll[p, q, p || q]]").unwrap(), "True");
  }

  #[test]
  fn exists_decisions() {
    assert_eq!(
      interpret("Resolve[Exists[x, x^2 == 4], Reals]").unwrap(),
      "True"
    );
    // Solutions are complex, so nothing exists over the reals
    assert_eq!(
      interpret("Resolve[Exists[x, x^2 == -1], Reals]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Resolve[Exists[x, x > 0 && x < 1]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn forall_decisions() {
    assert_eq!(
      interpret("Resolve[ForAll[x, x^2 >= 0], Reals]").unwrap(),
      "True"
    );
    // x = 0 violates the strict inequality
    assert_eq!(
      interpret("Resolve[ForAll[x, x^2 > 0], Reals]").unwrap(),
      "False"
    );
  }

  #[test]
  fn parametric_conditions() {
    assert_eq!(
      interpret("Resolve[Exists[x, x^2 == c], Reals]").unwrap(),
      "c >= 0"
    );
    assert_eq!(
      interpret("Resolve[ForAll[x, x^2 + c > 0], Reals]").unwrap(),
      "c > 0"
    );
  }

  // Multiple bound variables, additively separable polynomial conditions.
  #[test]
  fn exists_multivar() {
    // The unit disc is non-empty.
    assert_eq!(
      interpret("Resolve[Exists[{x, y}, x^2 + y^2 < 1]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Resolve[Exists[{x, y}, x^2 + y^2 < 1], Reals]").unwrap(),
      "True"
    );
    // x^2 + y^2 >= 0, so it can never be < -1.
    assert_eq!(
      interpret("Resolve[Exists[{x, y}, x^2 + y^2 < -1]]").unwrap(),
      "False"
    );
    // Over the reals the sum of squares can't equal -1 ...
    assert_eq!(
      interpret("Resolve[Exists[{x, y}, x^2 + y^2 == -1], Reals]").unwrap(),
      "False"
    );
    // ... but over the (default) complexes it can.
    assert_eq!(
      interpret("Resolve[Exists[{x, y}, x^2 + y^2 == -1]]").unwrap(),
      "True"
    );
    // An odd power makes the range all of R.
    assert_eq!(
      interpret("Resolve[Exists[{x, y}, x^2 - y^2 == 5], Reals]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Resolve[Exists[{x, y, z}, x^2 + y^2 + z^2 < 1], Reals]")
        .unwrap(),
      "True"
    );
    // Single-element variable lists behave like the scalar form.
    assert_eq!(interpret("Resolve[Exists[{x}, x^2 < 1]]").unwrap(), "True");
  }

  #[test]
  fn forall_multivar() {
    assert_eq!(
      interpret("Resolve[ForAll[{x, y}, x^2 + y^2 >= 0], Reals]").unwrap(),
      "True"
    );
    // x = y = 0 violates the strict inequality.
    assert_eq!(
      interpret("Resolve[ForAll[{x, y}, x^2 + y^2 > 0], Reals]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Resolve[ForAll[{x, y}, x^2 + y^2 + 1 > 0], Reals]").unwrap(),
      "True"
    );
    // x^2 - y^2 ranges over all reals, so it is not always positive.
    assert_eq!(
      interpret("Resolve[ForAll[{x, y}, x^2 - y^2 > 0], Reals]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Resolve[ForAll[{x, y}, x^2 + y^2 != -1], Reals]").unwrap(),
      "True"
    );
  }
}

mod trig_factor {
  use super::*;

  #[test]
  fn sin_plus_minus_cos() {
    // Pi/4 leads when the variable sorts after "Pi"
    assert_eq!(
      interpret("TrigFactor[Sin[x] + Cos[x]]").unwrap(),
      "Sqrt[2]*Sin[Pi/4 + x]"
    );
    assert_eq!(
      interpret("TrigFactor[Sin[x] - Cos[x]]").unwrap(),
      "-(Sqrt[2]*Sin[Pi/4 - x])"
    );
    assert_eq!(
      interpret("TrigFactor[Cos[x] - Sin[x]]").unwrap(),
      "Sqrt[2]*Sin[Pi/4 - x]"
    );
    // The variable leads when it sorts before "Pi"
    assert_eq!(
      interpret("TrigFactor[Sin[a] + Cos[a]]").unwrap(),
      "Sqrt[2]*Sin[a + Pi/4]"
    );
    assert_eq!(
      interpret("TrigFactor[Sin[a] - Cos[a]]").unwrap(),
      "Sqrt[2]*Sin[a - Pi/4]"
    );
    assert_eq!(
      interpret("TrigFactor[Cos[a] - Sin[a]]").unwrap(),
      "-(Sqrt[2]*Sin[a - Pi/4])"
    );
    // Composite arguments
    assert_eq!(
      interpret("TrigFactor[Sin[a + b] + Cos[a + b]]").unwrap(),
      "Sqrt[2]*Sin[a + b + Pi/4]"
    );
    assert_eq!(
      interpret("TrigFactor[Sin[a + b] - Cos[a + b]]").unwrap(),
      "Sqrt[2]*Sin[a + b - Pi/4]"
    );
    assert_eq!(
      interpret("TrigFactor[Cos[a + b] - Sin[a + b]]").unwrap(),
      "-(Sqrt[2]*Sin[a + b - Pi/4])"
    );
  }

  #[test]
  fn one_plus_minus_trig_half_angle_squares() {
    assert_eq!(interpret("TrigFactor[1 + Cos[x]]").unwrap(), "2*Cos[x/2]^2");
    assert_eq!(interpret("TrigFactor[1 - Cos[x]]").unwrap(), "2*Sin[x/2]^2");
    assert_eq!(
      interpret("TrigFactor[1 + Sin[x]]").unwrap(),
      "2*Sin[Pi/4 + x/2]^2"
    );
    assert_eq!(
      interpret("TrigFactor[1 - Sin[x]]").unwrap(),
      "2*Sin[Pi/4 - x/2]^2"
    );
    assert_eq!(
      interpret("TrigFactor[1 - Sin[a]]").unwrap(),
      "2*Sin[a/2 - Pi/4]^2"
    );
    // Double angles halve exactly instead of printing (2*a)/2
    assert_eq!(interpret("TrigFactor[1 + Cos[2 a]]").unwrap(), "2*Cos[a]^2");
    assert_eq!(interpret("TrigFactor[1 - Cos[2 a]]").unwrap(), "2*Sin[a]^2");
    assert_eq!(
      interpret("TrigFactor[1 + Sin[2 a]]").unwrap(),
      "2*Sin[a + Pi/4]^2"
    );
    assert_eq!(
      interpret("TrigFactor[1 - Sin[2 a]]").unwrap(),
      "2*Sin[a - Pi/4]^2"
    );
  }

  #[test]
  fn double_angles() {
    assert_eq!(
      interpret("TrigFactor[Sin[2 x]]").unwrap(),
      "2*Cos[x]*Sin[x]"
    );
    assert_eq!(
      interpret("TrigFactor[Sin[2 t]]").unwrap(),
      "2*Cos[t]*Sin[t]"
    );
    assert_eq!(
      interpret("TrigFactor[Cos[2 x]]").unwrap(),
      "2*Sin[Pi/4 - x]*Sin[Pi/4 + x]"
    );
    assert_eq!(
      interpret("TrigFactor[Cos[2 a]]").unwrap(),
      "-2*Sin[a - Pi/4]*Sin[a + Pi/4]"
    );
  }

  #[test]
  fn difference_of_squares() {
    assert_eq!(
      interpret("TrigFactor[Sin[x]^2 - Cos[x]^2]").unwrap(),
      "-2*Sin[Pi/4 - x]*Sin[Pi/4 + x]"
    );
    assert_eq!(
      interpret("TrigFactor[Cos[x]^2 - Sin[x]^2]").unwrap(),
      "2*Sin[Pi/4 - x]*Sin[Pi/4 + x]"
    );
    assert_eq!(
      interpret("TrigFactor[Sin[a]^2 - Cos[a]^2]").unwrap(),
      "2*Sin[a - Pi/4]*Sin[a + Pi/4]"
    );
    assert_eq!(
      interpret("TrigFactor[Sin[2 x]^2 - Cos[2 x]^2]").unwrap(),
      "-2*Sin[Pi/4 - 2*x]*Sin[Pi/4 + 2*x]"
    );
  }

  #[test]
  fn sin_sum_to_product() {
    // Sin[p] +- Sin[q] sum-to-product for distinct atomic arguments.
    assert_eq!(
      interpret("TrigFactor[Sin[x] + Sin[y]]").unwrap(),
      "2*Cos[x/2 - y/2]*Sin[x/2 + y/2]"
    );
    assert_eq!(
      interpret("TrigFactor[Sin[x] - Sin[y]]").unwrap(),
      "2*Cos[x/2 + y/2]*Sin[x/2 - y/2]"
    );
    assert_eq!(
      interpret("TrigFactor[Sin[a] + Sin[b]]").unwrap(),
      "2*Cos[a/2 - b/2]*Sin[a/2 + b/2]"
    );
    assert_eq!(
      interpret("TrigFactor[Sin[a] - Sin[b]]").unwrap(),
      "2*Cos[a/2 + b/2]*Sin[a/2 - b/2]"
    );
    // Both terms negative: overall sign folds into the leading -2.
    assert_eq!(
      interpret("TrigFactor[-Sin[x] - Sin[y]]").unwrap(),
      "-2*Cos[x/2 - y/2]*Sin[x/2 + y/2]"
    );
    // Reversed difference normalizes to x-before-y with a pulled sign.
    assert_eq!(
      interpret("TrigFactor[Sin[y] - Sin[x]]").unwrap(),
      "-2*Cos[x/2 + y/2]*Sin[x/2 - y/2]"
    );
  }

  #[test]
  fn passthrough_when_nothing_factors() {
    assert_eq!(interpret("TrigFactor[Sin[x]]").unwrap(), "Sin[x]");
    assert_eq!(interpret("TrigFactor[x + 1]").unwrap(), "1 + x");
    // Integer-multiple arguments factor further in Wolfram, so the
    // single-step sum-to-product rule deliberately leaves them alone.
    assert_eq!(
      interpret("TrigFactor[Sin[2 x] + Sin[4 x]]").unwrap(),
      "Sin[2*x] + Sin[4*x]"
    );
  }

  // Hyperbolic sum-to-product, half-angle squares, double angle, and the
  // fundamental identity. Verified against wolframscript.
  #[test]
  fn hyperbolic() {
    assert_eq!(
      interpret("TrigFactor[Sinh[x] + Sinh[y]]").unwrap(),
      "2*Cosh[x/2 - y/2]*Sinh[x/2 + y/2]"
    );
    assert_eq!(
      interpret("TrigFactor[Sinh[x] - Sinh[y]]").unwrap(),
      "2*Cosh[x/2 + y/2]*Sinh[x/2 - y/2]"
    );
    assert_eq!(
      interpret("TrigFactor[Cosh[x] + Cosh[y]]").unwrap(),
      "2*Cosh[x/2 - y/2]*Cosh[x/2 + y/2]"
    );
    assert_eq!(
      interpret("TrigFactor[Cosh[x] - Cosh[y]]").unwrap(),
      "2*Sinh[x/2 - y/2]*Sinh[x/2 + y/2]"
    );
    // Half-angle squares from a constant term.
    assert_eq!(
      interpret("TrigFactor[Cosh[x] + 1]").unwrap(),
      "2*Cosh[x/2]^2"
    );
    assert_eq!(
      interpret("TrigFactor[Cosh[x] - 1]").unwrap(),
      "2*Sinh[x/2]^2"
    );
    assert_eq!(
      interpret("TrigFactor[1 + Cosh[x]]").unwrap(),
      "2*Cosh[x/2]^2"
    );
    // Double angle.
    assert_eq!(
      interpret("TrigFactor[Sinh[2 x]]").unwrap(),
      "2*Cosh[x]*Sinh[x]"
    );
    // The fundamental identity collapses to a constant.
    assert_eq!(interpret("TrigFactor[Cosh[x]^2 - Sinh[x]^2]").unwrap(), "1");
    assert_eq!(
      interpret("TrigFactor[Sinh[x]^2 - Cosh[x]^2]").unwrap(),
      "-1"
    );
    // Non-factoring hyperbolic sums pass through unchanged.
    assert_eq!(interpret("TrigFactor[1 + Sinh[x]]").unwrap(), "1 + Sinh[x]");
  }
}

mod subresultants {
  use super::*;

  #[test]
  fn integer_chains() {
    // First element is the resultant; 0 there signals a common root
    assert_eq!(
      interpret("Subresultants[x^2 - 1, x^3 - 1, x]").unwrap(),
      "{0, 1, 1}"
    );
    assert_eq!(
      interpret("Subresultants[x^4 + x^2 + 1, x^2 + 1, x]").unwrap(),
      "{1, 0, 1}"
    );
    assert_eq!(
      interpret("Subresultants[x^3 - 2 x + 1, x^2 - 1, x]").unwrap(),
      "{0, -1, 1}"
    );
    // gcd of degree 1: s_0 = 0, s_1 != 0
    assert_eq!(
      interpret("Subresultants[x^2 - 4, x^2 - 5 x + 6, x]").unwrap(),
      "{0, -5, 1}"
    );
  }

  #[test]
  fn argument_order_changes_sign() {
    assert_eq!(interpret("Subresultants[x - 2, x^3, x]").unwrap(), "{8, 1}");
    assert_eq!(
      interpret("Subresultants[x^3, x - 2, x]").unwrap(),
      "{-8, 1}"
    );
  }

  #[test]
  fn symbolic_coefficients() {
    assert_eq!(
      interpret("Subresultants[x^2 + a, x + b, x]").unwrap(),
      "{a + b^2, 1}"
    );
    // Classic discriminant pair (p, p')
    assert_eq!(
      interpret("Subresultants[a x^2 + b x + c, 2 a x + b, x]").unwrap(),
      "{-(a*b^2) + 4*a^2*c, 2*a}"
    );
  }

  #[test]
  fn modulus_option_computes_over_gf_p() {
    assert_eq!(
      interpret(
        "Subresultants[(x - 1)^2*(x - 2)*(x - 3), (x - 1)*(x - 4)^2, x, Modulus -> 7]"
      )
      .unwrap(),
      "{0, 1, 4, 1}"
    );
    assert_eq!(
      interpret("Subresultants[x^5 + 3, 2*x^2 + 1, x, Modulus -> 5]").unwrap(),
      "{4, 4, 3}"
    );
    // The second input drops to degree 0 mod 2, shortening the chain
    assert_eq!(
      interpret("Subresultants[x^2 + 1, 2*x^2 - 1, x, Modulus -> 2]").unwrap(),
      "{1}"
    );
    // ... and an input vanishing mod p leaves no chain at all
    assert_eq!(
      interpret("Subresultants[x^2 + 1, 5, x, Modulus -> 5]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("Subresultants[5*x^2 + 5, x + 3, x, Modulus -> 5]").unwrap(),
      "{}"
    );
    // The first input dropping degree below the second selects the
    // signed-swap presentation
    assert_eq!(
      interpret("Subresultants[3*x^3 + x, x^2 + 4, x, Modulus -> 3]").unwrap(),
      "{1, 1}"
    );
    // Symbolic coefficients ignore the modulus
    assert_eq!(
      interpret("Subresultants[a*x^2 + b, x + 1, x, Modulus -> 5]").unwrap(),
      "{a + b, 1}"
    );
  }

  // For deg1 < deg2 wolframscript normalizes the swapped-argument value to
  // [0, p) and then applies the transposition sign (-1)^((m-j)(n-j))
  // without renormalizing, so entries can print as negative residues.
  #[test]
  fn modulus_option_lower_first_degree_uses_signed_swap_representatives() {
    assert_eq!(
      interpret("Subresultants[x + 1, x^3 + 2, x, Modulus -> 5]").unwrap(),
      "{-4, 1}"
    );
    assert_eq!(
      interpret("Subresultants[x + 1, x^3 + 2, x, Modulus -> 7]").unwrap(),
      "{-6, 1}"
    );
    assert_eq!(
      interpret("Subresultants[x + 2, x^3 + 5, x, Modulus -> 5]").unwrap(),
      "{-3, 1}"
    );
    assert_eq!(
      interpret("Subresultants[x^2 + x + 1, x^4 + 3, x, Modulus -> 5]")
        .unwrap(),
      "{2, -4, 1}"
    );
    // ... while the swapped argument order stays fully normalized
    assert_eq!(
      interpret("Subresultants[x^4 + 3, x^2 + x + 1, x, Modulus -> 5]")
        .unwrap(),
      "{2, 4, 1}"
    );
    // Even-sign positions and zero entries are unaffected
    assert_eq!(
      interpret("Subresultants[x^2 + 1, x^3 + 2, x, Modulus -> 7]").unwrap(),
      "{5, 6, 1}"
    );
    assert_eq!(
      interpret("Subresultants[x + 1, x^3 + 1, x, Modulus -> 5]").unwrap(),
      "{0, 1}"
    );
    assert_eq!(
      interpret("Subresultants[2*x + 1, x^4 + x + 1, x, Modulus -> 3]")
        .unwrap(),
      "{0, 2}"
    );
  }

  #[test]
  fn degenerate_inputs() {
    // Constant polynomial: only the resultant c^deg remains
    assert_eq!(interpret("Subresultants[3, x^2 + 1, x]").unwrap(), "{9}");
    // Two constants: empty Sylvester block determinant
    assert_eq!(interpret("Subresultants[3, 5, x]").unwrap(), "{1}");
    // Zero polynomial has no subresultant chain
    assert_eq!(interpret("Subresultants[x^2 + 1, 0, x]").unwrap(), "{}");
    // Identical polynomials: everything but the trivial entry vanishes
    assert_eq!(
      interpret("Subresultants[x^2 + 1, x^2 + 1, x]").unwrap(),
      "{0, 0, 1}"
    );
  }
}

mod subresultant_polynomials {
  use super::*;

  #[test]
  fn integer_chains() {
    // Documentation example: the coefficient of x^j in entry j is the
    // matching Subresultants entry {0, 36, 11, 1}
    assert_eq!(
      interpret(
        "SubresultantPolynomials[(x - 1)^2*(x - 2)*(x - 3), (x - 1)*(x - 4)^2, x]"
      )
      .unwrap(),
      "{0, -36 + 36*x, 38 - 49*x + 11*x^2, -16 + 24*x - 9*x^2 + x^3}"
    );
    assert_eq!(
      interpret("SubresultantPolynomials[x^2 + 1, x^2 - 1, x]").unwrap(),
      "{4, -2, -1 + x^2}"
    );
    assert_eq!(
      interpret("SubresultantPolynomials[x^2 - 4, x - 2, x]").unwrap(),
      "{0, -2 + x}"
    );
    // A degree-1 entry can vanish entirely mid-chain
    assert_eq!(
      interpret("SubresultantPolynomials[x^4 + x^2 + 1, x^2 + x + 1, x]")
        .unwrap(),
      "{0, 0, 1 + x + x^2}"
    );
    assert_eq!(
      interpret("SubresultantPolynomials[x^5 + 3, 2*x^2 + 1, x]").unwrap(),
      "{289, 48 + 4*x, 4 + 8*x^2}"
    );
  }

  #[test]
  fn last_entry_lc_scaling() {
    // Final entry is lc^(m-n-1) * poly2, expanded when m > n
    assert_eq!(
      interpret("SubresultantPolynomials[x^4 + x^2 + 1, 2*x^2 + x + 1, x]")
        .unwrap(),
      "{7, -5 + x, 2 + 2*x + 4*x^2}"
    );
    // ... and kept as the quotient poly2/lc when m == n
    assert_eq!(
      interpret("SubresultantPolynomials[x^2 + 1, 2*x^2 - 1, x]").unwrap(),
      "{9, -3, (-1 + 2*x^2)/2}"
    );
    assert_eq!(
      interpret("SubresultantPolynomials[2*x + 3, 4*x + 1, x]").unwrap(),
      "{-10, (1 + 4*x)/4}"
    );
    assert_eq!(
      interpret("SubresultantPolynomials[x^3 + 1, 2*x^3 - x, x]").unwrap(),
      "{-7, 2 + x, -2 - x, (-x + 2*x^3)/2}"
    );
    // Negative leading coefficient distributes instead of dividing
    assert_eq!(
      interpret("SubresultantPolynomials[2*x^2 - 1, -x^2 + 3, x]").unwrap(),
      "{25, 5, -3 + x^2}"
    );
  }

  #[test]
  fn symbolic_coefficients() {
    // Documentation example: cubic against a general quadratic
    assert_eq!(
      interpret(
        "SubresultantPolynomials[a*x^3 + b*x^2 + c*x + d, 3*a*x^2 + b*x + c, x]"
      )
      .unwrap(),
      "{4*a^2*c^3 + 2*a*b^3*d - 18*a^2*b*c*d + 27*a^3*d^2, \
       -2*a*b*c + 9*a^2*d - 2*a*b^2*x + 6*a^2*c*x, c + b*x + 3*a*x^2}"
    );
    assert_eq!(
      interpret("SubresultantPolynomials[a*x^2 + b*x + c, d*x^2 + e*x + f, x]")
        .unwrap(),
      "{c^2*d^2 - b*c*d*e + a*c*e^2 + b^2*d*f - 2*a*c*d*f - a*b*e*f + a^2*f^2, \
       -(c*d) + a*f - b*d*x + a*e*x, (f + e*x + d*x^2)/d}"
    );
    // Symbolic leading coefficient with m > n expands the scaled final entry
    assert_eq!(
      interpret("SubresultantPolynomials[x^4 + x^2 + 1, d*x^2 + e*x + f, x]")
        .unwrap(),
      "{d^4 + d^2*e^2 + e^4 - 2*d^3*f - 4*d*e^2*f + 3*d^2*f^2 + e^2*f^2 - \
       2*d*f^3 + f^4, -d^3 + d^2*f + e^2*f - d*f^2 + d^2*e*x + e^3*x - \
       2*d*e*f*x, d*f + d*e*x + d^2*x^2}"
    );
    // Any symbol can serve as the variable
    assert_eq!(
      interpret("SubresultantPolynomials[x^2 + y, x + y, y]").unwrap(),
      "{x - x^2, x + y}"
    );
  }

  #[test]
  fn degenerate_inputs() {
    // Constant second polynomial: only the resultant lc^m remains
    assert_eq!(
      interpret("SubresultantPolynomials[x^2 + 1, 5, x]").unwrap(),
      "{25}"
    );
    assert_eq!(
      interpret("SubresultantPolynomials[5, 5, x]").unwrap(),
      "{1}"
    );
    // Zero second polynomial has no subresultant chain
    assert_eq!(
      interpret("SubresultantPolynomials[x^2 + 1, 0, x]").unwrap(),
      "{}"
    );
    assert_eq!(interpret("SubresultantPolynomials[0, 0, x]").unwrap(), "{}");
    // Identical polynomials: all proper entries vanish
    assert_eq!(
      interpret("SubresultantPolynomials[x^3 + 2*x, x^3 + 2*x, x]").unwrap(),
      "{0, 0, 0, 2*x + x^3}"
    );
    assert_eq!(
      interpret("SubresultantPolynomials[x + 3, x + 1, x]").unwrap(),
      "{-2, 1 + x}"
    );
  }

  #[test]
  fn modulus_option() {
    assert_eq!(
      interpret(
        "SubresultantPolynomials[(x - 1)^2*(x - 2)*(x - 3), (x - 1)*(x - 4)^2, x, Modulus -> 7]"
      )
      .unwrap(),
      "{0, 6 + x, 3 + 4*x^2, 5 + 3*x + 5*x^2 + x^3}"
    );
    assert_eq!(
      interpret(
        "SubresultantPolynomials[x^3 - 2*x + 1, 3*x^2 - 2, x, Modulus -> 5]"
      )
      .unwrap(),
      "{0, 4 + 3*x, 3 + 3*x^2}"
    );
    // The scaled final entry reduces mod p ...
    assert_eq!(
      interpret("SubresultantPolynomials[x^5 + 3, 2*x^2 + 1, x, Modulus -> 5]")
        .unwrap(),
      "{4, 3 + 4*x, 4 + 3*x^2}"
    );
    // ... but the m == n quotient keeps its unreduced divisor
    assert_eq!(
      interpret("SubresultantPolynomials[x^2 + 1, 2*x^2 - 1, x, Modulus -> 5]")
        .unwrap(),
      "{4, 2, (4 + 2*x^2)/2}"
    );
  }

  // A first polynomial of lower degree emits `npolys` and stays unevaluated.
  #[test]
  fn lower_first_degree_emits_npolys() {
    let result =
      woxi::interpret_with_stdout("SubresultantPolynomials[2, x + 1, x]")
        .unwrap();
    assert_eq!(result.result, "SubresultantPolynomials[2, 1 + x, x]");
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "SubresultantPolynomials::npolys: 2 and 1 + x should be polynomials \
         with exact coefficients and the degree of 2 in x should not be \
         less than the degree of 1 + x in x."
      )),
      "expected npolys, got {:?}",
      result.warnings
    );
  }
}

mod subresultant_polynomial_remainders {
  use super::*;

  #[test]
  fn integer_chains() {
    // Documentation example: both inputs expanded, then the remainders
    assert_eq!(
      interpret(
        "SubresultantPolynomialRemainders[(x - 1)^2*(x - 2)*(x - 3), (x - 1)*(x - 4)^2, x]"
      )
      .unwrap(),
      "{6 - 17*x + 17*x^2 - 7*x^3 + x^4, -16 + 24*x - 9*x^2 + x^3, \
       38 - 49*x + 11*x^2, -36 + 36*x}"
    );
    // Knuth's classic subresultant PRS example
    assert_eq!(
      interpret(
        "SubresultantPolynomialRemainders[x^8 + x^6 - 3*x^4 - 3*x^3 + 8*x^2 + 2*x - 5, 3*x^6 + 5*x^4 - 4*x^2 - 9*x + 21, x]"
      )
      .unwrap(),
      "{-5 + 2*x + 8*x^2 - 3*x^3 - 3*x^4 + x^6 + x^8, \
       21 - 9*x - 4*x^2 + 5*x^4 + 3*x^6, 9 - 3*x^2 + 15*x^4, \
       -245 + 125*x + 65*x^2, -12300 + 9326*x, 260708}"
    );
    // Degree gaps in the chain (defective case)
    assert_eq!(
      interpret("SubresultantPolynomialRemainders[x^7 - x, x^3 + 2, x]")
        .unwrap(),
      "{-x + x^7, 2 + x^3, -3*x, 54}"
    );
    assert_eq!(
      interpret("SubresultantPolynomialRemainders[x^6 - 1, x^2, x]").unwrap(),
      "{-1 + x^6, x^2, 1}"
    );
    // Equal degrees: the first pseudo-remainder gets sign (-1)^(0+1)
    assert_eq!(
      interpret("SubresultantPolynomialRemainders[x^2 + 1, x^2 - 1, x]")
        .unwrap(),
      "{1 + x^2, -1 + x^2, -2}"
    );
  }

  #[test]
  fn symbolic_coefficients() {
    assert_eq!(
      interpret(
        "SubresultantPolynomialRemainders[a*x^2 + b*x + c, d*x + e, x]"
      )
      .unwrap(),
      "{c + b*x + a*x^2, e + d*x, c*d^2 - b*d*e + a*e^2}"
    );
    // delta = 2 flips the sign of the first pseudo-remainder
    assert_eq!(
      interpret("SubresultantPolynomialRemainders[x^4 + a, x^2 + b, x]")
        .unwrap(),
      "{a + x^4, b + x^2, -a - b^2}"
    );
    // Documentation example: a longer chain whose later steps divide the
    // pseudo-remainder by a symbolic beta factor
    assert_eq!(
      interpret(
        "SubresultantPolynomialRemainders[(x - a)^2*(x - b)*(x - c), (x - a)*(x - b)^2*(x - d), x]"
      )
      .unwrap(),
      "{a^2*b*c - a^2*b*x - a^2*c*x - 2*a*b*c*x + a^2*x^2 + 2*a*b*x^2 + \
       2*a*c*x^2 + b*c*x^2 - 2*a*x^3 - b*x^3 - c*x^3 + x^4, \
       a*b^2*d - a*b^2*x - 2*a*b*d*x - b^2*d*x + 2*a*b*x^2 + b^2*x^2 + \
       a*d*x^2 + 2*b*d*x^2 - a*x^3 - 2*b*x^3 - d*x^3 + x^4, \
       -(a^2*b*c) + a*b^2*d + a^2*b*x - a*b^2*x + a^2*c*x + 2*a*b*c*x - \
       2*a*b*d*x - b^2*d*x - a^2*x^2 + b^2*x^2 - 2*a*c*x^2 - b*c*x^2 + \
       a*d*x^2 + 2*b*d*x^2 + a*x^3 - b*x^3 + c*x^3 - d*x^3, \
       -(a^3*b^2*c) + a^2*b^3*c + a^3*b*c^2 - a^2*b^2*c^2 + a^3*b^2*d - \
       a^2*b^3*d - a^3*b*c*d + 2*a^2*b^2*c*d - a*b^3*c*d - a^2*b*c^2*d + \
       a*b^2*c^2*d - a^2*b^2*d^2 + a*b^3*d^2 + a^2*b*c*d^2 - a*b^2*c*d^2 + \
       a^3*b*c*x - a*b^3*c*x - a^3*c^2*x + a*b^2*c^2*x - a^3*b*d*x + \
       a*b^3*d*x + a^3*c*d*x - a^2*b*c*d*x - a*b^2*c*d*x + b^3*c*d*x + \
       a^2*c^2*d*x - b^2*c^2*d*x + a^2*b*d^2*x - b^3*d^2*x - a^2*c*d^2*x + \
       b^2*c*d^2*x - a^2*b*c*x^2 + a*b^2*c*x^2 + a^2*c^2*x^2 - a*b*c^2*x^2 + \
       a^2*b*d*x^2 - a*b^2*d*x^2 - a^2*c*d*x^2 + 2*a*b*c*d*x^2 - \
       b^2*c*d*x^2 - a*c^2*d*x^2 + b*c^2*d*x^2 - a*b*d^2*x^2 + b^2*d^2*x^2 + \
       a*c*d^2*x^2 - b*c*d^2*x^2}"
    );
  }

  #[test]
  fn zero_remainders_terminate_the_chain() {
    // An exact division stops the sequence without appending the zero
    assert_eq!(
      interpret("SubresultantPolynomialRemainders[x^2 - 1, x - 1, x]").unwrap(),
      "{-1 + x^2, -1 + x}"
    );
    assert_eq!(
      interpret("SubresultantPolynomialRemainders[x^3 + 2*x, x^3 + 2*x, x]")
        .unwrap(),
      "{2*x + x^3, 2*x + x^3}"
    );
    assert_eq!(
      interpret("SubresultantPolynomialRemainders[x^4, x^2, x]").unwrap(),
      "{x^4, x^2}"
    );
    // ... but a literal zero second argument is echoed
    assert_eq!(
      interpret("SubresultantPolynomialRemainders[x^2 + 1, 0, x]").unwrap(),
      "{1 + x^2, 0}"
    );
    assert_eq!(
      interpret("SubresultantPolynomialRemainders[0, 0, x]").unwrap(),
      "{0, 0}"
    );
    // A constant second argument stops immediately
    assert_eq!(
      interpret("SubresultantPolynomialRemainders[x^2 + 1, 5, x]").unwrap(),
      "{1 + x^2, 5}"
    );
  }

  #[test]
  fn modulus_option_computes_over_gf_p() {
    assert_eq!(
      interpret(
        "SubresultantPolynomialRemainders[(x - 1)^2*(x - 2)*(x - 3), (x - 1)*(x - 4)^2, x, Modulus -> 7]"
      )
      .unwrap(),
      "{6 + 4*x + 3*x^2 + x^4, 5 + 3*x + 5*x^2 + x^3, 3 + 4*x^2, 6 + x}"
    );
    // Leading coefficients vanish mod 5, so the chain genuinely differs
    // from a coefficient reduction of the plain sequence
    assert_eq!(
      interpret(
        "SubresultantPolynomialRemainders[x^8 + x^6 - 3*x^4 - 3*x^3 + 8*x^2 + 2*x - 5, 3*x^6 + 5*x^4 - 4*x^2 - 9*x + 21, x, Modulus -> 5]"
      )
      .unwrap(),
      "{2*x + 3*x^2 + 2*x^3 + 2*x^4 + x^6 + x^8, 1 + x + x^2 + 3*x^6, \
       4 + 2*x^2, x, 3}"
    );
    // The second input drops to degree 1 after reduction mod 2
    assert_eq!(
      interpret(
        "SubresultantPolynomialRemainders[x^4 + x^2 + 1, 2*x^2 + x + 1, x, Modulus -> 2]"
      )
      .unwrap(),
      "{1 + x^2 + x^4, 1 + x, 1}"
    );
  }

  // A first polynomial of lower degree emits `npolys` and stays unevaluated.
  #[test]
  fn lower_first_degree_emits_npolys() {
    let result = woxi::interpret_with_stdout(
      "SubresultantPolynomialRemainders[2, x + 1, x]",
    )
    .unwrap();
    assert_eq!(
      result.result,
      "SubresultantPolynomialRemainders[2, 1 + x, x]"
    );
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "SubresultantPolynomialRemainders::npolys: 2 and 1 + x should be \
         polynomials with exact coefficients and the degree of 2 in x \
         should not be less than the degree of 1 + x in x."
      )),
      "expected npolys, got {:?}",
      result.warnings
    );
  }
}

mod power_symmetric_polynomial {
  use super::*;

  #[test]
  fn scalar_exponent() {
    assert_eq!(
      interpret("PowerSymmetricPolynomial[3, {x, y, z}]").unwrap(),
      "x^3 + y^3 + z^3"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[1, {a, b, c, d}]").unwrap(),
      "a + b + c + d"
    );
    // Exponent 0 counts the elements
    assert_eq!(
      interpret("PowerSymmetricPolynomial[0, {x, y, z}]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[3, {2, 3, 4}]").unwrap(),
      "99"
    );
    assert_eq!(interpret("PowerSymmetricPolynomial[2, {}]").unwrap(), "0");
  }

  #[test]
  fn symbolic_rational_and_real_exponents() {
    assert_eq!(
      interpret("PowerSymmetricPolynomial[k, {x, y}]").unwrap(),
      "x^k + y^k"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[1/2, {x, y}]").unwrap(),
      "Sqrt[x] + Sqrt[y]"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[2.5, {x, y}]").unwrap(),
      "x^2.5 + y^2.5"
    );
  }

  #[test]
  fn multivariate_tuple_spec() {
    assert_eq!(
      interpret("PowerSymmetricPolynomial[{2, 1}, {{x1, y1}, {x2, y2}}]")
        .unwrap(),
      "x1^2*y1 + x2^2*y2"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[{2, 1}, {{1, 2}, {3, 4}}]").unwrap(),
      "38"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[{2, 1, 3}, {{a, b, c}, {d, e, f}}]")
        .unwrap(),
      "a^2*b*c^3 + d^2*e*f^3"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[{2}, {{x}, {y}}]").unwrap(),
      "x^2 + y^2"
    );
    // Symbolic exponents and zero components evaluate too
    assert_eq!(
      interpret("PowerSymmetricPolynomial[{k, 1}, {{x, y}, {u, v}}]").unwrap(),
      "u^k*v + x^k*y"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[{2, 0}, {{x, y}, {u, v}}]").unwrap(),
      "u^2 + x^2"
    );
  }

  #[test]
  fn augmented_symmetric_polynomial() {
    // Distinct parts: sum over ordered tuples of distinct variables.
    assert_eq!(
      interpret("AugmentedSymmetricPolynomial[{2, 1}, {a, b, c}]").unwrap(),
      "a^2*b + a*b^2 + a^2*c + b^2*c + a*c^2 + b*c^2"
    );
    // Equal parts double-count each unordered selection.
    assert_eq!(
      interpret("AugmentedSymmetricPolynomial[{1, 1}, {a, b, c}]").unwrap(),
      "2*a*b + 2*a*c + 2*b*c"
    );
    assert_eq!(
      interpret("AugmentedSymmetricPolynomial[{2, 2}, {a, b, c}]").unwrap(),
      "2*a^2*b^2 + 2*a^2*c^2 + 2*b^2*c^2"
    );
    // Single-part partition is the power sum.
    assert_eq!(
      interpret("AugmentedSymmetricPolynomial[{2}, {a, b, c}]").unwrap(),
      "a^2 + b^2 + c^2"
    );
    // Full-length partition of ones gives m! times the product.
    assert_eq!(
      interpret("AugmentedSymmetricPolynomial[{1, 1, 1}, {a, b, c}]").unwrap(),
      "6*a*b*c"
    );
    // Repeated ones with a distinct part.
    assert_eq!(
      interpret("AugmentedSymmetricPolynomial[{2, 1, 1}, {a, b, c}]").unwrap(),
      "2*a^2*b*c + 2*a*b^2*c + 2*a*b*c^2"
    );
    // Partition longer than the variable list vanishes.
    assert_eq!(
      interpret("AugmentedSymmetricPolynomial[{1, 1, 1, 1}, {a, b, c}]")
        .unwrap(),
      "0"
    );
    // Empty partition is the empty product.
    assert_eq!(
      interpret("AugmentedSymmetricPolynomial[{}, {a, b, c}]").unwrap(),
      "1"
    );
    // Fewer variables than parts still works when m <= n.
    assert_eq!(
      interpret("AugmentedSymmetricPolynomial[{3, 1}, {a, b}]").unwrap(),
      "a^3*b + a*b^3"
    );
    // Numeric variables reduce to a number.
    assert_eq!(
      interpret("AugmentedSymmetricPolynomial[{2, 1}, {1, 2, 3}]").unwrap(),
      "48"
    );
  }

  #[test]
  fn scalar_exponent_threads_listably_over_rows() {
    assert_eq!(
      interpret("PowerSymmetricPolynomial[2, {{1, 2}, {3, 4}}]").unwrap(),
      "{10, 20}"
    );
  }

  #[test]
  fn unevaluated_forms() {
    // Explicitly negative numeric exponents stay unevaluated
    assert_eq!(
      interpret("PowerSymmetricPolynomial[-2, {x, y}]").unwrap(),
      "PowerSymmetricPolynomial[-2, {x, y}]"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[-1/2, {x, y}]").unwrap(),
      "PowerSymmetricPolynomial[-1/2, {x, y}]"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[{2, -1}, {{x, y}, {u, v}}]").unwrap(),
      "PowerSymmetricPolynomial[{2, -1}, {{x, y}, {u, v}}]"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[-2, {2, 3}]").unwrap(),
      "PowerSymmetricPolynomial[-2, {2, 3}]"
    );
    // A list spec needs tuple rows of the same length
    assert_eq!(
      interpret("PowerSymmetricPolynomial[{2, 1}, {x, y}]").unwrap(),
      "PowerSymmetricPolynomial[{2, 1}, {x, y}]"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[{2}, {x, y}]").unwrap(),
      "PowerSymmetricPolynomial[{2}, {x, y}]"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[{2, 1}, {{1, 2}, {3, 4, 5}}]")
        .unwrap(),
      "PowerSymmetricPolynomial[{2, 1}, {{1, 2}, {3, 4, 5}}]"
    );
    // Non-list data and the one-argument formal form
    assert_eq!(
      interpret("PowerSymmetricPolynomial[2, x]").unwrap(),
      "PowerSymmetricPolynomial[2, x]"
    );
    assert_eq!(
      interpret("PowerSymmetricPolynomial[3]").unwrap(),
      "PowerSymmetricPolynomial[3]"
    );
  }
}

mod count_roots {
  use super::*;

  #[test]
  fn all_reals_simple() {
    assert_eq!(interpret("CountRoots[x^2 - 1, x]").unwrap(), "2");
    assert_eq!(interpret("CountRoots[x^2 + 1, x]").unwrap(), "0");
    assert_eq!(interpret("CountRoots[x^3 - x, x]").unwrap(), "3");
    assert_eq!(interpret("CountRoots[x^4 + 1, x]").unwrap(), "0");
    assert_eq!(interpret("CountRoots[x^6 - 1, x]").unwrap(), "2");
  }

  #[test]
  fn counts_with_multiplicity() {
    assert_eq!(interpret("CountRoots[(x - 2)^3, x]").unwrap(), "3");
    assert_eq!(interpret("CountRoots[(x^2 - 2)^2, x]").unwrap(), "4");
    assert_eq!(
      interpret("CountRoots[(x - 1)^2 (x - 2)^3 (x - 3), x]").unwrap(),
      "6"
    );
    // Triple root at the origin.
    assert_eq!(interpret("CountRoots[x^3, x]").unwrap(), "3");
  }

  #[test]
  fn closed_interval_includes_endpoints() {
    let p = "(x - 1) (x - 2) (x - 3) (x - 4)";
    assert_eq!(
      interpret(&format!("CountRoots[{p}, {{x, 0, 5}}]")).unwrap(),
      "4"
    );
    assert_eq!(
      interpret(&format!("CountRoots[{p}, {{x, 2, 4}}]")).unwrap(),
      "3"
    );
    assert_eq!(
      interpret(&format!("CountRoots[{p}, {{x, 2, 3}}]")).unwrap(),
      "2"
    );
  }

  #[test]
  fn interval_with_irrational_roots() {
    // Sqrt[2] ~ 1.414 lies in [0, 2] but not [0, 1].
    assert_eq!(interpret("CountRoots[x^2 - 2, {x, 0, 1}]").unwrap(), "0");
    assert_eq!(interpret("CountRoots[x^2 - 2, {x, 0, 2}]").unwrap(), "1");
    assert_eq!(interpret("CountRoots[x^2 - 2, x]").unwrap(), "2");
  }

  #[test]
  fn rational_roots_and_bounds() {
    assert_eq!(
      interpret("CountRoots[(x - 1/2) (x - 3/2), x]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("CountRoots[(x - 1/2) (x - 3/2), {x, 0, 1}]").unwrap(),
      "1"
    );
  }

  #[test]
  fn infinite_bounds() {
    assert_eq!(
      interpret(
        "CountRoots[(x - 1) (x - 2) (x - 3) (x - 4), {x, -Infinity, Infinity}]"
      )
      .unwrap(),
      "4"
    );
    assert_eq!(
      interpret("CountRoots[(x + 5) (x - 5), {x, -Infinity, 0}]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("CountRoots[(x + 5) (x - 5), {x, 0, Infinity}]").unwrap(),
      "1"
    );
  }

  #[test]
  fn multiplicity_inside_interval() {
    // Double root at 1, triple at 2, simple at 3; on [1, 2]: 2 + 3 = 5.
    assert_eq!(
      interpret("CountRoots[(x - 1)^2 (x - 2)^3 (x - 3), {x, 1, 2}]").unwrap(),
      "5"
    );
  }

  #[test]
  fn constants_and_linear() {
    assert_eq!(interpret("CountRoots[5, x]").unwrap(), "0");
    assert_eq!(interpret("CountRoots[x, x]").unwrap(), "1");
  }

  #[test]
  fn non_polynomial_stays_unevaluated() {
    assert_eq!(
      interpret("CountRoots[Sin[x], x]").unwrap(),
      "CountRoots[Sin[x], x]"
    );
  }
}

mod arctan_two_arg {
  use super::*;

  // ArcTan[x, y] reduces to the quadrant-adjusted ArcTan[y/x], kept symbolic
  // when it doesn't simplify further.
  #[test]
  fn first_quadrant() {
    assert_eq!(interpret("ArcTan[3, 4]").unwrap(), "ArcTan[4/3]");
    assert_eq!(interpret("ArcTan[2, 6]").unwrap(), "ArcTan[3]");
    assert_eq!(interpret("ArcTan[1/2, 3/4]").unwrap(), "ArcTan[3/2]");
  }

  #[test]
  fn other_quadrants() {
    assert_eq!(interpret("ArcTan[3, -4]").unwrap(), "-ArcTan[4/3]");
    assert_eq!(interpret("ArcTan[-3, 4]").unwrap(), "Pi - ArcTan[4/3]");
    assert_eq!(interpret("ArcTan[-3, -4]").unwrap(), "-Pi + ArcTan[4/3]");
    assert_eq!(interpret("ArcTan[-1/2, 3/4]").unwrap(), "Pi - ArcTan[3/2]");
  }

  #[test]
  fn axes_and_special_angles() {
    assert_eq!(interpret("ArcTan[0, 5]").unwrap(), "Pi/2");
    assert_eq!(interpret("ArcTan[5, 0]").unwrap(), "0");
    assert_eq!(interpret("ArcTan[-5, 0]").unwrap(), "Pi");
    assert_eq!(interpret("ArcTan[1, 1]").unwrap(), "Pi/4");
    assert_eq!(interpret("ArcTan[1, Sqrt[3]]").unwrap(), "Pi/3");
  }

  // Single-argument ArcTan is odd: negative integers/rationals factor the sign.
  #[test]
  fn single_arg_odd_function() {
    assert_eq!(interpret("ArcTan[-2]").unwrap(), "-ArcTan[2]");
    assert_eq!(interpret("ArcTan[-4/3]").unwrap(), "-ArcTan[4/3]");
    assert_eq!(interpret("ArcTan[-1]").unwrap(), "-1/4*Pi");
  }
}

// Numeric evaluation of the inverse trig / hyperbolic functions at complex
// float arguments. Values verified against wolframscript (to machine
// precision; last-digit differences are libm-level rounding).
mod inverse_trig_complex {
  use super::*;

  #[test]
  fn arctan() {
    assert_eq!(
      interpret("ArcTan[1.0 + 1.0 I]").unwrap(),
      "1.0172219678978514 + 0.40235947810852507*I"
    );
  }

  #[test]
  fn arcsin() {
    assert_eq!(
      interpret("ArcSin[1.0 + 1.0 I]").unwrap(),
      "0.6662394324925153 + 1.0612750619050355*I"
    );
  }

  #[test]
  fn arccos() {
    assert_eq!(
      interpret("ArcCos[0.5 + 0.5 I]").unwrap(),
      "1.118517879643706 - 0.5306375309525178*I"
    );
  }

  #[test]
  fn arcsinh() {
    assert_eq!(
      interpret("ArcSinh[1.0 + 1.0 I]").unwrap(),
      "1.0612750619050357 + 0.6662394324925153*I"
    );
  }

  // ArcTan[±I] is a pole: wolframscript returns Indeterminate.
  #[test]
  fn arctan_pole_is_indeterminate() {
    assert_eq!(interpret("ArcTan[1.0 I]").unwrap(), "Indeterminate");
    assert_eq!(interpret("ArcTan[-1.0 I]").unwrap(), "Indeterminate");
  }

  // Exact/symbolic arguments stay symbolic (unchanged by the numeric path).
  #[test]
  fn exact_arguments_unchanged() {
    assert_eq!(interpret("ArcTan[1]").unwrap(), "Pi/4");
    assert_eq!(interpret("ArcSin[1/2]").unwrap(), "Pi/6");
    assert_eq!(interpret("ArcTan[x]").unwrap(), "ArcTan[x]");
  }
}

mod arccot_exact {
  use super::*;

  // ArcCot keeps exact arguments symbolic unless they reduce to a closed
  // form; it must not numericize an exact integer like ArcCot[2].
  #[test]
  fn integer_arguments_stay_symbolic() {
    assert_eq!(interpret("ArcCot[2]").unwrap(), "ArcCot[2]");
    assert_eq!(interpret("ArcCot[3]").unwrap(), "ArcCot[3]");
  }

  #[test]
  fn closed_form_values() {
    assert_eq!(interpret("ArcCot[0]").unwrap(), "Pi/2");
    assert_eq!(interpret("ArcCot[1]").unwrap(), "Pi/4");
    assert_eq!(interpret("ArcCot[Sqrt[3]]").unwrap(), "Pi/6");
    assert_eq!(interpret("ArcCot[1/Sqrt[3]]").unwrap(), "Pi/3");
  }

  #[test]
  fn limits_at_infinity() {
    assert_eq!(interpret("ArcCot[Infinity]").unwrap(), "0");
    assert_eq!(interpret("ArcCot[-Infinity]").unwrap(), "0");
  }

  // Odd function: the sign factors out.
  #[test]
  fn odd_function() {
    assert_eq!(interpret("ArcCot[-1]").unwrap(), "-1/4*Pi");
    assert_eq!(interpret("ArcCot[-2]").unwrap(), "-ArcCot[2]");
    assert_eq!(interpret("ArcCot[-3]").unwrap(), "-ArcCot[3]");
  }

  // Inexact arguments still evaluate numerically. The exact last ULP of the
  // result depends on the platform's libm (macOS/wolframscript give
  // 0.46364760900080615; glibc on Linux CI differs by one ULP), so compare
  // numerically rather than by exact string — matching how the other
  // floating-point tests in this suite assert (see `rms_reals`).
  #[test]
  fn real_argument_is_numeric() {
    let result = interpret("ArcCot[2.0]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.46364760900080615).abs() < 1e-12);
  }
}

mod arccsch_arccoth_exact {
  use super::*;

  // ArcCsch keeps exact arguments symbolic (it had numericized ArcCsch[2]).
  #[test]
  fn arccsch_exact_symbolic() {
    assert_eq!(interpret("ArcCsch[2]").unwrap(), "ArcCsch[2]");
    assert_eq!(interpret("ArcCsch[1]").unwrap(), "ArcCsch[1]");
  }

  #[test]
  fn arccsch_special_and_odd() {
    assert_eq!(interpret("ArcCsch[0]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("ArcCsch[Infinity]").unwrap(), "0");
    assert_eq!(interpret("ArcCsch[-Infinity]").unwrap(), "0");
    assert_eq!(interpret("ArcCsch[-2]").unwrap(), "-ArcCsch[2]");
    assert_eq!(interpret("ArcCsch[-1/2]").unwrap(), "-ArcCsch[1/2]");
  }

  #[test]
  fn arccsch_real_numeric() {
    assert_eq!(interpret("ArcCsch[2.0]").unwrap(), "0.48121182505960347");
  }

  // ArcCoth gains the odd-function negation and ±Infinity limits.
  #[test]
  fn arccoth_odd_and_infinity() {
    assert_eq!(interpret("ArcCoth[-2]").unwrap(), "-ArcCoth[2]");
    assert_eq!(interpret("ArcCoth[-1/2]").unwrap(), "-ArcCoth[1/2]");
    assert_eq!(interpret("ArcCoth[Infinity]").unwrap(), "0");
    assert_eq!(interpret("ArcCoth[-Infinity]").unwrap(), "0");
  }

  #[test]
  fn arccoth_existing_values_unchanged() {
    assert_eq!(interpret("ArcCoth[1]").unwrap(), "Infinity");
    assert_eq!(interpret("ArcCoth[-1]").unwrap(), "-Infinity");
    assert_eq!(interpret("ArcCoth[2]").unwrap(), "ArcCoth[2]");
  }
}

#[cfg(test)]
mod log_power_exact {
  use woxi::interpret;

  // Log[Sqrt[n]] = Log[n]/2 for positive integers (verified against wolframscript)
  #[test]
  fn log_sqrt_integer() {
    assert_eq!(interpret("Log[Sqrt[2]]").unwrap(), "Log[2]/2");
    assert_eq!(interpret("Log[Sqrt[15]]").unwrap(), "Log[15]/2");
    assert_eq!(interpret("Log[Sqrt[7]]").unwrap(), "Log[7]/2");
  }

  // Log[n^(p/q)] = (p/q) Log[n] for fractional exponents
  #[test]
  fn log_integer_fractional_power() {
    assert_eq!(interpret("Log[3^(2/5)]").unwrap(), "(2*Log[3])/5");
    assert_eq!(interpret("Log[2^(1/3)]").unwrap(), "Log[2]/3");
    assert_eq!(interpret("Log[6^(2/3)]").unwrap(), "(2*Log[6])/3");
  }

  // Negative fractional exponent
  #[test]
  fn log_integer_negative_power() {
    assert_eq!(interpret("Log[5^(-1/2)]").unwrap(), "-1/2*Log[5]");
  }

  // Positive real constant bases: Pi, EulerGamma, GoldenRatio, Catalan
  #[test]
  fn log_constant_power() {
    assert_eq!(interpret("Log[Pi^(1/2)]").unwrap(), "Log[Pi]/2");
    assert_eq!(interpret("Log[Pi^(3/2)]").unwrap(), "(3*Log[Pi])/2");
    assert_eq!(
      interpret("Log[EulerGamma^(1/2)]").unwrap(),
      "Log[EulerGamma]/2"
    );
    assert_eq!(
      interpret("Log[GoldenRatio^(1/2)]").unwrap(),
      "Log[GoldenRatio]/2"
    );
    assert_eq!(interpret("Log[Catalan^(1/3)]").unwrap(), "Log[Catalan]/3");
  }

  // LogGamma[1/2] = Log[Sqrt[Pi]] must now simplify to Log[Pi]/2
  #[test]
  fn log_gamma_half() {
    assert_eq!(interpret("LogGamma[1/2]").unwrap(), "Log[Pi]/2");
  }

  // Symbolic bases must NOT simplify (sign unknown); E base handled separately;
  // integer base with |exp|>1 stays a product; perfect powers reduce first.
  #[test]
  fn log_power_passthrough_and_special() {
    assert_eq!(interpret("Log[Sqrt[x]]").unwrap(), "Log[Sqrt[x]]");
    assert_eq!(interpret("Log[E^(1/2)]").unwrap(), "1/2");
    assert_eq!(interpret("Log[2^(3/2)]").unwrap(), "Log[2*Sqrt[2]]");
    assert_eq!(interpret("Log[8^(1/3)]").unwrap(), "Log[2]");
  }

  // Numeric value is unchanged by the symbolic simplification
  #[test]
  fn log_sqrt_numeric() {
    assert_eq!(interpret("N[Log[Sqrt[2]]]").unwrap(), "0.34657359027997264");
  }
}

// Sqrt[a]/Sqrt[b] = Sqrt[a/b] for positive numeric/constant radicands, matching
// wolframscript. Free symbols stay split; a non-radical numerator stays as-is.
mod sqrt_ratio_combination {
  use super::*;

  #[test]
  fn integer_over_constant() {
    assert_eq!(interpret("Sqrt[2]/Sqrt[Pi]").unwrap(), "Sqrt[2/Pi]");
    assert_eq!(interpret("Sqrt[2]/Sqrt[E]").unwrap(), "Sqrt[2/E]");
  }

  #[test]
  fn constant_over_integer() {
    assert_eq!(interpret("Sqrt[Pi]/Sqrt[2]").unwrap(), "Sqrt[Pi/2]");
  }

  #[test]
  fn constant_over_constant() {
    assert_eq!(interpret("Sqrt[Pi]/Sqrt[E]").unwrap(), "Sqrt[Pi/E]");
  }

  #[test]
  fn with_outer_coefficient() {
    assert_eq!(interpret("2*Sqrt[2]/Sqrt[Pi]").unwrap(), "2*Sqrt[2/Pi]");
  }

  #[test]
  fn product_radicands() {
    assert_eq!(interpret("Sqrt[2*Pi]/Sqrt[3]").unwrap(), "Sqrt[(2*Pi)/3]");
    assert_eq!(interpret("Sqrt[2]/Sqrt[3*Pi]").unwrap(), "Sqrt[2/(3*Pi)]");
  }

  // The merged radicand must be canonicalized: Sqrt[2/Pi]/Sqrt[5] has a
  // numerator base of 2/Pi, and dividing it by 5 must reduce to 2/(5*Pi)
  // rather than leaving the unreduced (2*Pi^(-1))/5 inside the Sqrt.
  #[test]
  fn reciprocal_radicand_is_normalized() {
    assert_eq!(interpret("Sqrt[2/Pi]/Sqrt[5]").unwrap(), "Sqrt[2/(5*Pi)]");
    assert_eq!(interpret("Sqrt[2/Pi]/Sqrt[3]").unwrap(), "Sqrt[2/(3*Pi)]");
    assert_eq!(
      interpret("2*Sqrt[2/Pi]*1/Sqrt[1 + 2^2]").unwrap(),
      "2*Sqrt[2/(5*Pi)]"
    );
  }

  #[test]
  fn integer_over_integer_unchanged() {
    assert_eq!(interpret("Sqrt[3]/Sqrt[5]").unwrap(), "Sqrt[3/5]");
    assert_eq!(interpret("Sqrt[6]/Sqrt[2]").unwrap(), "Sqrt[3]");
  }

  #[test]
  fn free_symbols_stay_split() {
    assert_eq!(interpret("Sqrt[x]/Sqrt[y]").unwrap(), "Sqrt[x]/Sqrt[y]");
    assert_eq!(interpret("Sqrt[2]/Sqrt[a]").unwrap(), "Sqrt[2]/Sqrt[a]");
  }

  #[test]
  fn non_radical_numerator_stays() {
    // Numerator 2 is not a square root, so wolframscript keeps 2/Sqrt[Pi].
    assert_eq!(interpret("2/Sqrt[Pi]").unwrap(), "2/Sqrt[Pi]");
  }

  #[test]
  fn besselj_half_integer() {
    assert_eq!(
      interpret("BesselJ[1/2, x]").unwrap(),
      "(Sqrt[2/Pi]*Sin[x])/Sqrt[x]"
    );
    assert_eq!(
      interpret("BesselJ[-1/2, x]").unwrap(),
      "(Sqrt[2/Pi]*Cos[x])/Sqrt[x]"
    );
  }
}

mod apart_square_free_tests {
  use woxi::interpret;

  // The denominator's syntactic bases are used as given and never factored:
  // an expanded square-free denominator stays put.
  #[test]
  fn square_free_bases_stay_unfactored() {
    assert_eq!(
      interpret("ApartSquareFree[1/(x^2 - 1)]").unwrap(),
      "(-1 + x^2)^(-1)"
    );
    assert_eq!(
      interpret("ApartSquareFree[1/(x^2 + x - 2)^2]").unwrap(),
      "(-2 + x + x^2)^(-2)"
    );
    // …while explicitly factored products split fully.
    assert_eq!(
      interpret("ApartSquareFree[(3 + x)/((1 + x) (2 + x))]").unwrap(),
      "2/(1 + x) - (2 + x)^(-1)"
    );
  }

  #[test]
  fn repeated_factors_split() {
    assert_eq!(
      interpret("ApartSquareFree[(x^2 + 1)/((x - 1)^2 (x + 2))]").unwrap(),
      "2/(3*(-1 + x)^2) + 4/(9*(-1 + x)) + 5/(9*(2 + x))"
    );
    assert_eq!(
      interpret("ApartSquareFree[(x^2 + 1)/((x - 1)^2 (x + 2)^2)]").unwrap(),
      "2/(9*(-1 + x)^2) + 2/(27*(-1 + x)) + 5/(9*(2 + x)^2) - 2/(27*(2 + x))"
    );
    assert_eq!(
      interpret("ApartSquareFree[1/((x - 1) (x + 2)^2)]").unwrap(),
      "1/(9*(-1 + x)) - 1/(3*(2 + x)^2) - 1/(9*(2 + x))"
    );
  }

  // Quadratic bases stay quadratic in the split terms.
  #[test]
  fn quadratic_bases() {
    assert_eq!(
      interpret("ApartSquareFree[1/((x^2 + 1) (x - 1)^2)]").unwrap(),
      "1/(2*(-1 + x)^2) - 1/(2*(-1 + x)) + x/(2*(1 + x^2))"
    );
    assert_eq!(
      interpret("ApartSquareFree[1/((x^2 - 2) (x - 1)^2)]").unwrap(),
      "-(-1 + x)^(-2) - 2/(-1 + x) + (3 + 2*x)/(-2 + x^2)"
    );
  }

  // Improper fractions split off their whole part; non-polynomial
  // numerators pass through; lists thread.
  #[test]
  fn whole_parts_and_fallbacks() {
    assert_eq!(
      interpret("ApartSquareFree[(x^2 + 1)/(x^2 - 1)]").unwrap(),
      "1 + 2/(-1 + x^2)"
    );
    assert_eq!(
      interpret("ApartSquareFree[Sin[x]/(x^2 - 1)]").unwrap(),
      "Sin[x]/(-1 + x^2)"
    );
    assert_eq!(
      interpret("ApartSquareFree[{1/((x-1)(x+2)^2), 1/(x^2-1)}]").unwrap(),
      "{1/(9*(-1 + x)) - 1/(3*(2 + x)^2) - 1/(9*(2 + x)), (-1 + x^2)^(-1)}"
    );
  }
}

mod unate_q_tests {
  use woxi::interpret;

  // UnateQ tests POSITIVE unateness (monotone increasing) in every
  // variable by default — so x || !y is False despite being unate in the
  // signed sense.
  #[test]
  fn default_all_variables() {
    assert_eq!(interpret("UnateQ[x && y]").unwrap(), "True");
    assert_eq!(interpret("UnateQ[x || (y && z)]").unwrap(), "True");
    assert_eq!(interpret("UnateQ[x]").unwrap(), "True");
    assert_eq!(interpret("UnateQ[x || ! y]").unwrap(), "False");
    assert_eq!(interpret("UnateQ[! x]").unwrap(), "False");
    assert_eq!(interpret("UnateQ[! x && ! y]").unwrap(), "False");
    assert_eq!(interpret("UnateQ[Xor[x, y]]").unwrap(), "False");
    assert_eq!(
      interpret("UnateQ[Or[And[x, ! y], And[! x, y]], {x, y}]").unwrap(),
      "False"
    );
  }

  // The second argument restricts the check to the listed variables.
  #[test]
  fn selected_variables() {
    assert_eq!(interpret("UnateQ[x && y, {x, y}]").unwrap(), "True");
    assert_eq!(interpret("UnateQ[x && y, {x}]").unwrap(), "True");
    assert_eq!(interpret("UnateQ[x || ! y, {x}]").unwrap(), "True");
    assert_eq!(interpret("UnateQ[! x, {x}]").unwrap(), "False");
  }

  // Constants and opaque non-Boolean atoms are vacuously unate.
  #[test]
  fn vacuous_cases() {
    assert_eq!(interpret("UnateQ[True]").unwrap(), "True");
    assert_eq!(interpret("UnateQ[False]").unwrap(), "True");
    assert_eq!(interpret("UnateQ[5]").unwrap(), "True");
    assert_eq!(interpret("UnateQ[x + y]").unwrap(), "True");
  }
}

// Regression tests for ReplaceAll descending into UnaryOp operands
// (previously `!y /. y -> True` left the expression untouched).
mod replace_all_unary_op_tests {
  use woxi::interpret;

  #[test]
  fn substitutes_inside_not() {
    assert_eq!(interpret("ReplaceAll[! y, {y -> True}]").unwrap(), "False");
    assert_eq!(
      interpret("ReplaceAll[x || ! y, {x -> False, y -> True}]").unwrap(),
      "False"
    );
    assert_eq!(interpret("(x || ! y) /. y -> True").unwrap(), "x");
  }
}

mod boolean_maxterms_tests {
  use woxi::interpret;

  // The dual of BooleanMinterms: Or-terms with the same literal polarity
  // (plain where True / bit 1), conjoined in ascending index order.
  #[test]
  fn rows_and_indices() {
    assert_eq!(
      interpret("BooleanMaxterms[{{True, False}}, {x, y}]").unwrap(),
      "x ||  !y"
    );
    assert_eq!(
      interpret("BooleanMaxterms[{1, 2}, {x, y}]").unwrap(),
      "( !x || y) && (x ||  !y)"
    );
    // Indices sort ascending regardless of the given order.
    assert_eq!(
      interpret("BooleanMaxterms[{2, 1}, {x, y}]").unwrap(),
      "( !x || y) && (x ||  !y)"
    );
    assert_eq!(
      interpret("BooleanMaxterms[{{False, False}}, {x, y}]").unwrap(),
      " !x ||  !y"
    );
    assert_eq!(interpret("BooleanMaxterms[{0}, {x}]").unwrap(), " !x");
    // Prefix rows cover the remaining variables.
    assert_eq!(interpret("BooleanMaxterms[{{True}}, {x, y}]").unwrap(), "x");
    // An empty specification is True (dual of Minterms' False).
    assert_eq!(interpret("BooleanMaxterms[{}, {x, y}]").unwrap(), "True");
  }
}

mod boolean_quantifier_tests {
  use woxi::interpret;

  // Conjunction/Disjunction are And/Or over all True/False assignments of
  // the given variables, minimized like wolframscript.
  #[test]
  fn conjunction() {
    assert_eq!(interpret("Conjunction[x && y || z, {x}]").unwrap(), "z");
    assert_eq!(
      interpret("Conjunction[Xor[x, y], {x, y}]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Conjunction[x || y, {x, y, z}]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Conjunction[(x && y) || (! x && z), {x}]").unwrap(),
      "y && z"
    );
    // A bare symbol counts as one variable.
    assert_eq!(interpret("Conjunction[x, x]").unwrap(), "False");
  }

  #[test]
  fn disjunction() {
    assert_eq!(interpret("Disjunction[x && y, {x}]").unwrap(), "y");
    assert_eq!(interpret("Disjunction[x, {y}]").unwrap(), "x");
    assert_eq!(
      interpret("Disjunction[(x && y) || (! x && z), {x}]").unwrap(),
      "y || z"
    );
  }
}

mod algebraic_number_functions {
  use super::*;

  #[test]
  fn algebraic_unit_q() {
    for (input, expected) in [
      ("AlgebraicUnitQ[I]", "True"),
      ("AlgebraicUnitQ[Sqrt[2]]", "False"),
      ("AlgebraicUnitQ[1 + Sqrt[2]]", "True"),
      ("AlgebraicUnitQ[GoldenRatio]", "True"),
      ("AlgebraicUnitQ[2]", "False"),
      ("AlgebraicUnitQ[1]", "True"),
      ("AlgebraicUnitQ[-1]", "True"),
      ("AlgebraicUnitQ[0]", "False"),
      ("AlgebraicUnitQ[1/2]", "False"),
      ("AlgebraicUnitQ[Sqrt[2]/2]", "False"),
      ("AlgebraicUnitQ[(1 + Sqrt[5])/2]", "True"),
      ("AlgebraicUnitQ[2^(1/3)]", "False"),
      ("AlgebraicUnitQ[1 + 2^(1/3) + 4^(1/3)]", "True"),
      ("AlgebraicUnitQ[3 + 4*I]", "False"),
      // Non-algebraic input gives False without a message
      ("AlgebraicUnitQ[Pi]", "False"),
      ("AlgebraicUnitQ[1.5]", "False"),
      ("AlgebraicUnitQ[x]", "False"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn algebraic_number_norm() {
    for (input, expected) in [
      ("AlgebraicNumberNorm[Sqrt[2]]", "-2"),
      ("AlgebraicNumberNorm[1 + Sqrt[2]]", "-1"),
      ("AlgebraicNumberNorm[I]", "1"),
      ("AlgebraicNumberNorm[3]", "3"),
      ("AlgebraicNumberNorm[1/2]", "1/2"),
      ("AlgebraicNumberNorm[GoldenRatio]", "-1"),
      ("AlgebraicNumberNorm[2^(1/3)]", "2"),
      ("AlgebraicNumberNorm[1 + I]", "2"),
      ("AlgebraicNumberNorm[3 + 4*I]", "25"),
      ("AlgebraicNumberNorm[0]", "0"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn algebraic_number_trace() {
    for (input, expected) in [
      ("AlgebraicNumberTrace[Sqrt[2]]", "0"),
      ("AlgebraicNumberTrace[1 + Sqrt[2]]", "2"),
      ("AlgebraicNumberTrace[I]", "0"),
      ("AlgebraicNumberTrace[3]", "3"),
      ("AlgebraicNumberTrace[1/2]", "1/2"),
      ("AlgebraicNumberTrace[GoldenRatio]", "1"),
      ("AlgebraicNumberTrace[2^(1/3)]", "0"),
      ("AlgebraicNumberTrace[1 + I]", "2"),
      ("AlgebraicNumberTrace[3 + 4*I]", "6"),
      ("AlgebraicNumberTrace[0]", "0"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn algebraic_number_denominator() {
    for (input, expected) in [
      ("AlgebraicNumberDenominator[Sqrt[2]]", "1"),
      ("AlgebraicNumberDenominator[Sqrt[2]/2]", "2"),
      ("AlgebraicNumberDenominator[1/2]", "2"),
      ("AlgebraicNumberDenominator[3]", "1"),
      ("AlgebraicNumberDenominator[GoldenRatio]", "1"),
      ("AlgebraicNumberDenominator[(1 + Sqrt[5])/2]", "1"),
      ("AlgebraicNumberDenominator[2^(1/3)/3]", "3"),
      ("AlgebraicNumberDenominator[I/2]", "2"),
      ("AlgebraicNumberDenominator[(1 + I)/2]", "2"),
      ("AlgebraicNumberDenominator[0]", "1"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // Non-algebraic arguments emit `nalg` and stay unevaluated.
  #[test]
  fn non_algebraic_emits_nalg() {
    for (head, shown) in [
      ("AlgebraicNumberNorm", "Pi"),
      ("AlgebraicNumberTrace", "Pi"),
      ("AlgebraicNumberDenominator", "1.5"),
    ] {
      let input = format!("{head}[{shown}]");
      let result = woxi::interpret_with_stdout(&input).unwrap();
      assert_eq!(result.result, input);
      assert!(
        result.warnings.iter().any(|w| w.contains(&format!(
          "{head}::nalg: {shown} is not an explicit algebraic number."
        ))),
        "expected nalg for {input}, got {:?}",
        result.warnings
      );
    }
  }
}

mod number_field_signature_tests {
  use woxi::interpret;

  // {r1, r2}: the minimal polynomial has r1 real roots and r2
  // complex-conjugate pairs. All values verified against wolframscript.
  #[test]
  fn signatures_of_algebraic_numbers() {
    assert_eq!(
      interpret("NumberFieldSignature[Sqrt[2]]").unwrap(),
      "{2, 0}"
    );
    assert_eq!(
      interpret("NumberFieldSignature[2^(1/3)]").unwrap(),
      "{1, 1}"
    );
    assert_eq!(interpret("NumberFieldSignature[I]").unwrap(), "{0, 1}");
    assert_eq!(interpret("NumberFieldSignature[3]").unwrap(), "{1, 0}");
    assert_eq!(interpret("NumberFieldSignature[1/2]").unwrap(), "{1, 0}");
    assert_eq!(
      interpret("NumberFieldSignature[Sqrt[2] + Sqrt[3]]").unwrap(),
      "{4, 0}"
    );
    assert_eq!(
      interpret("NumberFieldSignature[GoldenRatio]").unwrap(),
      "{2, 0}"
    );
    assert_eq!(interpret("NumberFieldSignature[1 + I]").unwrap(), "{0, 1}");
    assert_eq!(
      interpret("NumberFieldSignature[Sqrt[-5]]").unwrap(),
      "{0, 1}"
    );
  }

  #[test]
  fn signatures_of_root_objects() {
    assert_eq!(
      interpret("NumberFieldSignature[Root[#^5 - # - 1 &, 1]]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("NumberFieldSignature[Root[#^4 + 2 #^2 + 2 &, 1]]").unwrap(),
      "{0, 2}"
    );
    // A Root that collapses to a rational.
    assert_eq!(
      interpret("NumberFieldSignature[Root[#^2 - 1 &, 2]]").unwrap(),
      "{1, 0}"
    );
    // Multi-argument form is interpreted as a Root specification.
    assert_eq!(
      interpret("NumberFieldSignature[#^2 - 2 &, 1]").unwrap(),
      "{2, 0}"
    );
  }

  // Non-algebraic arguments emit `nalg` and stay unevaluated.
  #[test]
  fn non_algebraic_emits_nalg() {
    for (input, shown) in [
      ("NumberFieldSignature[Pi]", "Pi"),
      ("NumberFieldSignature[x]", "x"),
      ("NumberFieldSignature[1.5]", "1.5"),
      ("NumberFieldSignature[Sqrt[2], 3]", "Root[Sqrt[2], 3]"),
    ] {
      let result = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(result.result, input);
      assert!(
        result.warnings.iter().any(|w| w.contains(&format!(
          "NumberFieldSignature::nalg: {shown} is not an explicit algebraic number."
        ))),
        "expected nalg for {input}, got {:?}",
        result.warnings
      );
    }
  }

  // The Root-object arm also closes a MinimalPolynomial gap.
  #[test]
  fn minimal_polynomial_of_root_objects() {
    assert_eq!(
      interpret("MinimalPolynomial[Root[#^5 - # - 1 &, 1], x]").unwrap(),
      "-1 - x + x^5"
    );
    assert_eq!(
      interpret("MinimalPolynomial[Root[#^4 + 2 #^2 + 2 &, 1], x]").unwrap(),
      "2 + 2*x^2 + x^4"
    );
  }
}

// Differential-fuzzer regression tests (seed 1784293790651335963):
// canonical ordering, Apart normalization, Simplify extraction, and
// machine-fold divergences against wolframscript 15.0. All expectations
// wolframscript-verified.
mod fuzz_diff_round_2026_07_17 {
  use super::super::case_helpers::assert_case;

  #[test]
  fn rational_base_radicals_order_by_numeric_base() {
    // case seed 3699346173710306347
    assert_case(
      "Numerator[Plus[Divide[Sqrt[10], Sqrt[6]], Sqrt[3]]]",
      "Sqrt[5/3] + Sqrt[3]",
    );
    // case seed 320857114228749038
    assert_case(
      "Expand[Plus[Plus[Sqrt[9], Sqrt[11]], Divide[Times[4, Sqrt[10]], Sqrt[29]]]]",
      "3 + 4*Sqrt[10/29] + Sqrt[11]",
    );
    // case seed 17866292230593708820
    assert_case(
      "Abs[Subtract[Divide[Sqrt[24], Sqrt[29]], Divide[Times[-2, Sqrt[27]], Sqrt[14]]]]",
      "2*Sqrt[6/29] + 3*Sqrt[6/7]",
    );
    assert_case("Sort[{Sqrt[3], Sqrt[5/3]}]", "{Sqrt[5/3], Sqrt[3]}");
    assert_case("Sort[{Sqrt[3], Sqrt[7/2]}]", "{Sqrt[3], Sqrt[7/2]}");
    assert_case("Sort[{Sqrt[2], Sqrt[1/2]}]", "{1/Sqrt[2], Sqrt[2]}");
  }

  #[test]
  fn rational_coefficient_merges_into_a_numeric_radical() {
    // The coefficient squares into the radicand and square factors come
    // back out, also when other factors ride along.
    assert_case("Sqrt[6] x/4", "(Sqrt[3/2]*x)/2");
    assert_case("2 x/Sqrt[30]", "Sqrt[2/15]*x");
    assert_case("4 x/Sqrt[2 Pi]", "2*Sqrt[2/Pi]*x");
    assert_case("3 x/Sqrt[2 Pi]", "(3*x)/Sqrt[2*Pi]");
    // A radicand with reciprocal constants joins in too.
    assert_case("Sqrt[6/Pi]/4", "Sqrt[3/(2*Pi)]/2");
    assert_case("Sqrt[6/Pi] Sin[t]/4", "(Sqrt[3/(2*Pi)]*Sin[t])/2");
  }

  #[test]
  fn unit_fraction_bases_flip() {
    // A unit fraction under a root or a power flips to its denominator.
    assert_case("Sqrt[1/(2 Pi)]", "1/Sqrt[2*Pi]");
    assert_case("Sqrt[x/(2 Pi)]", "Sqrt[x]/Sqrt[2*Pi]");
    assert_case("Sqrt[1/(2 Pi)]/3", "1/(3*Sqrt[2*Pi])");
    assert_case(
      "{(1/2)^x, (1/3)^(-x), (1/2)^(x + 1), (1/2)^Pi}",
      "{2^(-x), 3^x, 2^(-1 - x), 2^(-Pi)}",
    );
    assert_case(
      "{(1/2)^(1/3), (1/4)^(1/3), (1/2)^(I x)}",
      "{2^(-1/3), 2^(-2/3), 2^(-I*x)}",
    );
    // A complex number exponent keeps the fraction, and (2/3)^x is no
    // unit fraction.
    assert_case(
      "{(1/2)^I, (1/2)^(1 + I), (2/3)^x}",
      "{(1/2)^I, (1/2)^(1 + I), (2/3)^x}",
    );
    // A perfect-power base reduces under a negative exponent as it does
    // under a positive one.
    assert_case(
      "{4^(-1/3), 8^(-2/9), 100^(-1/3)}",
      "{2^(-2/3), 2^(-2/3), 10^(-2/3)}",
    );
  }

  #[test]
  fn number_base_powers_lead_a_product() {
    assert_case("Sqrt[3/2] E^(I p)", "Sqrt[3/2]*E^(I*p)");
    assert_case("(3/2)^x E^y", "(3/2)^x*E^y");
    assert_case("Sqrt[3] (-1)^(1/4) x", "(-1)^(1/4)*Sqrt[3]*x");
    assert_case("I Sqrt[3/2] x", "I*Sqrt[3/2]*x");
  }

  #[test]
  fn exact_numeric_factor_joins_a_bigfloat() {
    assert_case(
      "N[2, 20] 3^(1/3)",
      "2.88449914061481676464327662156021917678`20.",
    );
  }

  #[test]
  fn number_base_powers_sort_before_symbols_and_strings() {
    // A power of a number compares by its base, and a number precedes any
    // symbol, string or compound.
    assert_case("Sort[{E, Sqrt[2]}]", "{Sqrt[2], E}");
    assert_case(
      "Sort[{1 + x, Sqrt[2], f[x], x, Pi, a^2, 2^x, E^2, Sqrt[x], \
       1/Sqrt[2], Sqrt[2/3], \"s\", 2^(1/3)}]",
      "{Sqrt[2/3], 1/Sqrt[2], 2^(1/3), Sqrt[2], 2^x, s, a^2, E^2, Pi, \
       Sqrt[x], x, 1 + x, f[x]}",
    );
    assert_case(
      "Sort[{Pi, Sqrt[2], 3^(1/3), E, GoldenRatio, Sqrt[5]}]",
      "{Sqrt[2], 3^(1/3), Sqrt[5], E, GoldenRatio, Pi}",
    );
    assert_case(
      "{Order[Sqrt[2], E], Order[E, Sqrt[2]], Order[\"s\", 2^x]}",
      "{1, -1, -1}",
    );
  }

  // The infinities sort after everything else, ComplexInfinity first.
  #[test]
  fn sort_infinities() {
    assert_case(
      "Sort[{Infinity, 3, -Infinity, ComplexInfinity, x}]",
      "{3, x, ComplexInfinity, -Infinity, Infinity}",
    );
    assert_case(
      "Sort[{ComplexInfinity, -Infinity, Infinity, Indeterminate}]",
      "{Indeterminate, ComplexInfinity, -Infinity, Infinity}",
    );
  }

  // A power orders by its base, then its exponent.
  #[test]
  fn sort_power_by_base() {
    assert_case("Sort[{Pi, 1/f[x]}]", "{Pi, f[x]^(-1)}");
    assert_case("Sort[{z, f[x]^2}]", "{z, f[x]^2}");
    assert_case("Sort[{Pi, Log[2]/Log[3]}]", "{Pi, Log[2]/Log[3]}");
    assert_case("Sort[{g[x]^2, f[x]^3, f[x]}]", "{f[x], f[x]^3, g[x]^2}");
    assert_case("Sort[{a^b, a^c, b^a, a}]", "{a, a^b, a^c, b^a}");
  }

  // Rules order as the Rule/RuleDelayed calls, lists as List calls
  // among plain calls.
  #[test]
  fn sort_rules_and_lists_as_calls() {
    assert_case(
      "Sort[{b -> x + Log[2], b -> x}]",
      "{b -> x, b -> x + Log[2]}",
    );
    assert_case(
      "Sort[{a -> 2, a :> 1, b -> 0, f[a], a, {a}}]",
      "{a, f[a], {a}, a -> 2, b -> 0, a :> 1}",
    );
    assert_case(
      "Sort[{g[a], {a}, z[a], m[a], k[a], Li[a], Lz[a]}]",
      "{g[a], k[a], Li[a], {a}, Lz[a], m[a], z[a]}",
    );
    assert_case(
      "Sort[{{a}, x + y, x y, x^2, \"s\", 1, a}]",
      "{1, s, a, x^2, x*y, x + y, {a}}",
    );
  }

  #[test]
  fn sort_union_same_base_powers_and_sums() {
    // case seed 16300912233182470467 (Union canonical order)
    assert_case("Union[{Pi}, {1/Pi}]", "{Pi^(-1), Pi}");
    assert_case("Sort[{Pi, 1/Pi}]", "{Pi^(-1), Pi}");
    assert_case("Sort[{Pi, 1 + 1/Pi}]", "{1 + Pi^(-1), Pi}");
    assert_case("Sort[{Pi, -3910 + 93/Pi}]", "{-3910 + 93/Pi, Pi}");
    assert_case("Sort[{Pi, 2 + Pi}]", "{Pi, 2 + Pi}");
    assert_case("Sort[{Pi^2, 1 + Pi}]", "{Pi^2, 1 + Pi}");
    assert_case("Sort[{x, 5 - x}]", "{5 - x, x}");
    assert_case("Sort[{x, -3 + x}]", "{-3 + x, x}");
    assert_case("Sort[{1/x, x - x^2}]", "{x^(-1), x - x^2}");
    assert_case("Sort[{Cos[x], 1 + x}]", "{1 + x, Cos[x]}");
    // A sum precedes a call only when its greatest term does.
    assert_case("Sort[{C[1] + Log[2], C[1]}]", "{C[1], C[1] + Log[2]}");
    assert_case("Sort[{g[x], a + f[x]}]", "{a + f[x], g[x]}");
    assert_case(
      "Union[{27, 5.7, Pi}, {Plus[Divide[18, 3], Times[81, Divide[-17, 3]]], Subtract[Times[85, -46], Divide[-93, Pi]], Divide[Subtract[8, Divide[6, 2]], Divide[17, 5]]}]",
      "{-453, 25/17, 5.7, 27, -3910 + 93/Pi, Pi}",
    );
  }

  #[test]
  fn apart_denominator_leading_positive_with_content() {
    // case seed 8021134854569802508
    assert_case(
      "Apart[Divide[Plus[0, Times[4, x], Times[-3, Power[x, 2]], Times[-1, Power[x, 3]]], Plus[0, Times[1, x], Times[1, Power[x, 2]], Times[-5, Power[x, 3]]]]]",
      "1/5 + (-19 + 16*x)/(5*(-1 - x + 5*x^2))",
    );
    assert_case(
      "Apart[1/(x + x^2 - 5*x^3)]",
      "x^(-1) + (1 - 5*x)/(-1 - x + 5*x^2)",
    );
    assert_case(
      "Apart[1/(2*x + x^2 - 5*x^3)]",
      "1/(2*x) + (1 - 5*x)/(2*(-2 - x + 5*x^2))",
    );
    // unchanged conventions
    assert_case(
      "Apart[(5 + 3*x)/(-1 - 2*x + 3*x^2)]",
      "2/(-1 + x) - 3/(1 + 3*x)",
    );
    assert_case("Apart[1/(x^2*(x + 1))]", "x^(-2) - x^(-1) + (1 + x)^(-1)");
    assert_case("Apart[(2 - 4*x)/(2 - 5*x)]", "4/5 - 2/(5*(-2 + 5*x))");
  }

  #[test]
  fn simplify_radical_and_content_extraction() {
    // case seed 16005587802477298591
    assert_case(
      "Simplify[Times[Subtract[Sqrt[16], Sqrt[3]], Divide[Sqrt[8], Sqrt[26]]]]",
      "(-2*(-4 + Sqrt[3]))/Sqrt[13]",
    );
    assert_case("Simplify[Sqrt[8] - Sqrt[24]]", "-2*Sqrt[2]*(-1 + Sqrt[3])");
    assert_case("Simplify[-Sqrt[8] + Sqrt[24]]", "2*Sqrt[2]*(-1 + Sqrt[3])");
    assert_case("Simplify[Sqrt[8] + Sqrt[24]]", "2*(Sqrt[2] + Sqrt[6])");
    assert_case("Simplify[-Sqrt[8] - Sqrt[24]]", "-2*(Sqrt[2] + Sqrt[6])");
    assert_case(
      "Simplify[(8 + 2*Sqrt[3])/Sqrt[13]]",
      "(2*(4 + Sqrt[3]))/Sqrt[13]",
    );
    assert_case(
      "Simplify[(-8 - 2*Sqrt[3])/Sqrt[13]]",
      "(-2*(4 + Sqrt[3]))/Sqrt[13]",
    );
    assert_case(
      "Simplify[(5 - 3*Sqrt[3])/Sqrt[13]]",
      "(5 - 3*Sqrt[3])/Sqrt[13]",
    );
    // bare sums keep their form on the SimplifyCount tie
    assert_case("Simplify[8 - 2*Sqrt[3]]", "8 - 2*Sqrt[3]");
    assert_case("Simplify[-3*Sqrt[2] + Sqrt[10]]", "Sqrt[2]*(-3 + Sqrt[5])");
    assert_case("Simplify[4*Sqrt[2] - 8*Sqrt[30]]", "4*Sqrt[2] - 8*Sqrt[30]");

    // case seed 14323847961001369104: a radical times a sum of radicals.
    // Pulling the shared Sqrt out only wins when a cofactor collapses to a
    // bare integer; here every cofactor stays a Sqrt, so the content-only
    // form is kept, and on the unit-cofactor cost tie WL keeps it factored
    // only when the leading term stays positive.
    assert_case(
      "Simplify[Times[Subtract[Sqrt[3], Sqrt[17]], Times[Sqrt[19], Times[-3, Sqrt[28]]]]]",
      "-6*Sqrt[399] + 6*Sqrt[2261]",
    );
    assert_case(
      "Simplify[2*Sqrt[19]*(Sqrt[3] - Sqrt[17])]",
      "2*(Sqrt[57] - Sqrt[323])",
    );
    assert_case(
      "Simplify[6*Sqrt[133]*(Sqrt[3] - Sqrt[17])]",
      "6*(Sqrt[399] - Sqrt[2261])",
    );
    assert_case(
      "Simplify[Sqrt[19]*(Sqrt[3] - Sqrt[17])]",
      "Sqrt[57] - Sqrt[323]",
    );
    // unit-cofactor cost tie: factored only when the leading term is positive
    assert_case("Simplify[2*Sqrt[3] - 2*Sqrt[5]]", "2*(Sqrt[3] - Sqrt[5])");
    assert_case(
      "Simplify[6*Sqrt[399] - 6*Sqrt[2261]]",
      "6*(Sqrt[399] - Sqrt[2261])",
    );
    // non-unit cofactor: strict cost win keeps the content form even with a
    // negative leading term
    assert_case(
      "Simplify[-12*Sqrt[5] + 3*Sqrt[19]]",
      "3*(-4*Sqrt[5] + Sqrt[19])",
    );
    assert_case(
      "Simplify[12*Sqrt[5] - 3*Sqrt[19]]",
      "12*Sqrt[5] - 3*Sqrt[19]",
    );
  }

  #[test]
  fn simplify_quotient_sign_and_denominator_content() {
    // case seed 862368627941598145
    assert_case(
      "Simplify[Divide[Plus[4, Times[-3, x]], Plus[-4, Times[-1, x], Times[-3, Power[x, 2]], Times[5, Power[x, 3]]]]]",
      "-((4 - 3*x)/(4 + x + 3*x^2 - 5*x^3))",
    );
    assert_case("Simplify[1/(-3*x^2 + 5*x^3)]", "1/(x^2*(-3 + 5*x))");
    assert_case("Simplify[1/(3*x^2 - 5*x^3)]", "1/((3 - 5*x)*x^2)");
    assert_case("Simplify[1/(4*x + 3*x^2)]", "(4*x + 3*x^2)^(-1)");
    assert_case("Simplify[1/(2*x^2 + 4*x^3)]", "(2*x^2 + 4*x^3)^(-1)");
    assert_case(
      "Simplify[(1 - 5*x - 3*x^2 - x^3)/(-1 - 2*x + 4*x^2)]",
      "-((-1 + 5*x + 3*x^2 + x^3)/(-1 - 2*x + 4*x^2))",
    );
    assert_case(
      "Simplify[(2 - 2*x + 2*x^2)/(1 - 2*x)]",
      "(2 - 2*x + 2*x^2)/(1 - 2*x)",
    );
  }

  #[test]
  fn machine_times_nested_exact_const_fold() {
    // case seed 4134943276941009607
    assert_case(
      "Times[39, Times[Plus[Divide[-63, -70], Plus[-83, Divide[4, 8]]], Pi], Subtract[Plus[Subtract[Pi, -19.5], -76], -5.2]]",
      "481478.3397922004",
    );
    assert_case(
      "Times[39, Times[-35, Pi], -51.3 + Pi]",
      "206516.44476381145",
    );
    assert_case("(-1365*Pi)*(-51.3 + Pi)", "206516.44476381148");
    assert_case(
      "Times[13, Times[-17, Pi], Plus[-51.3, Pi]]",
      "33435.995818902804",
    );
    assert_case(
      "Times[7, Times[11, E], Plus[-51.3, Pi]]",
      "-10079.92551545021",
    );
    // case seed 4125733669514322931
    assert_case(
      "Times[Subtract[Divide[58, -60], Divide[-83, Plus[Divide[-4, 5], Pi]]], Divide[Plus[21, Times[Pi, -22]], Pi], -14.9]",
      "7868.203629768974",
    );
    assert_case(
      "Times[-14.9, Divide[Plus[21, Times[Pi, -22]], Pi]]",
      "228.2008366130919",
    );
    // flat folds keep their order
    assert_case("Times[2.7, Times[3, Pi]]", "25.44690049407733");
    assert_case("Times[0.1, Pi, 0.3, -Pi]", "-0.2960881320326807");
    // real-first exact factors multiply sequentially in input order
    // (case seed 15183690236476585210)
    assert_case(
      "Times[Times[Plus[Pi, 51], Times[Plus[64, -7.3], Plus[16, Pi]]], -10, Divide[-15, 5]]",
      "1.762842087037921*^6",
    );
  }

  #[test]
  fn factor_content_sign_follows_lex_leading_term() {
    assert_case("Factor[2*x^2 - 3*x*y^2]", "x*(2*x - 3*y^2)");
    assert_case("Factor[5*y - 3*x*y^2]", "-(y*(-5 + 3*x*y))");
    assert_case("Factor[5*y - 3*x*y]", "-((-5 + 3*x)*y)");
    assert_case("Factor[-2*x^2*y + 4*x*y^2]", "-2*x*(x - 2*y)*y");
    assert_case("FactorTerms[2 - 4*x - 4*x^2]", "-2*(-1 + 2*x + 2*x^2)");
  }
}

mod binomial_equation_roots {
  use super::*;

  // wolframscript keeps the roots of x^n == c in radical form and lists them
  // in canonical order, so the real root of x^3 == 8 comes first and the
  // complex ones stay as roots of unity times the radical.
  #[test]
  fn perfect_power_keeps_roots_of_unity() {
    assert_eq!(
      interpret("Solve[x^3 == 8, x]").unwrap(),
      "{{x -> 2}, {x -> -2*(-1)^(1/3)}, {x -> 2*(-1)^(2/3)}}"
    );
    assert_eq!(
      interpret("Solve[x^3 == 27, x]").unwrap(),
      "{{x -> 3}, {x -> -3*(-1)^(1/3)}, {x -> 3*(-1)^(2/3)}}"
    );
    assert_eq!(
      interpret("Solve[8 x^3 == 1, x]").unwrap(),
      "{{x -> 1/2}, {x -> -1/2*(-1)^(1/3)}, {x -> (-1)^(2/3)/2}}"
    );
    assert_eq!(
      interpret("Solve[x^3 == 1/8, x]").unwrap(),
      "{{x -> 1/2}, {x -> -1/2*(-1)^(1/3)}, {x -> (-1)^(2/3)/2}}"
    );
  }

  // A radicand that is not a perfect power stays in radicals rather than
  // falling back to Root objects.
  #[test]
  fn irrational_radicand_stays_in_radicals() {
    assert_eq!(
      interpret("Solve[x^3 - 2 == 0, x]").unwrap(),
      "{{x -> -(-2)^(1/3)}, {x -> 2^(1/3)}, {x -> (-1)^(2/3)*2^(1/3)}}"
    );
    assert_eq!(
      interpret("Solve[x^3 == 5, x]").unwrap(),
      "{{x -> -(-5)^(1/3)}, {x -> 5^(1/3)}, {x -> (-1)^(2/3)*5^(1/3)}}"
    );
    assert_eq!(
      interpret("Solve[x^3 == 12, x]").unwrap(),
      "{{x -> -((-3)^(1/3)*2^(2/3))}, {x -> (-2)^(2/3)*3^(1/3)}, \
       {x -> 2^(2/3)*3^(1/3)}}"
    );
    assert_eq!(
      interpret("Solve[x^4 == 2, x]").unwrap(),
      "{{x -> -2^(1/4)}, {x -> -I*2^(1/4)}, {x -> I*2^(1/4)}, {x -> 2^(1/4)}}"
    );
  }

  #[test]
  fn roots_of_unity_of_every_degree() {
    assert_eq!(
      interpret("Solve[x^4 == 1, x]").unwrap(),
      "{{x -> -1}, {x -> -I}, {x -> I}, {x -> 1}}"
    );
    assert_eq!(
      interpret("Solve[x^5 == 1, x]").unwrap(),
      "{{x -> 1}, {x -> -(-1)^(1/5)}, {x -> (-1)^(2/5)}, \
       {x -> -(-1)^(3/5)}, {x -> (-1)^(4/5)}}"
    );
    assert_eq!(
      interpret("Solve[x^6 == 1, x]").unwrap(),
      "{{x -> -1}, {x -> 1}, {x -> -(-1)^(1/3)}, {x -> (-1)^(1/3)}, \
       {x -> -(-1)^(2/3)}, {x -> (-1)^(2/3)}}"
    );
  }

  // For an odd degree the generating root is the REAL one, so x^3 == -2
  // reports -2^(1/3) rather than expanding (-2)^(1/3) everywhere.
  #[test]
  fn negative_right_hand_side() {
    assert_eq!(
      interpret("Solve[x^3 == -8, x]").unwrap(),
      "{{x -> -2}, {x -> 2*(-1)^(1/3)}, {x -> -2*(-1)^(2/3)}}"
    );
    assert_eq!(
      interpret("Solve[x^3 == -2, x]").unwrap(),
      "{{x -> (-2)^(1/3)}, {x -> -2^(1/3)}, {x -> -((-1)^(2/3)*2^(1/3))}}"
    );
    assert_eq!(
      interpret("Solve[x^5 == -1, x]").unwrap(),
      "{{x -> -1}, {x -> (-1)^(1/5)}, {x -> -(-1)^(2/5)}, \
       {x -> (-1)^(3/5)}, {x -> -(-1)^(4/5)}}"
    );
    assert_eq!(
      interpret("Solve[x^4 == -1, x]").unwrap(),
      "{{x -> -(-1)^(1/4)}, {x -> (-1)^(1/4)}, {x -> -(-1)^(3/4)}, \
       {x -> (-1)^(3/4)}}"
    );
  }

  // x^n == 0 reports the single root with its multiplicity.
  #[test]
  fn zero_right_hand_side_repeats_the_root() {
    assert_eq!(
      interpret("Solve[x^3 == 0, x]").unwrap(),
      "{{x -> 0}, {x -> 0}, {x -> 0}}"
    );
  }

  #[test]
  fn solve_values_and_replacement_agree() {
    assert_eq!(
      interpret("SolveValues[x^3 == 8, x]").unwrap(),
      "{2, -2*(-1)^(1/3), 2*(-1)^(2/3)}"
    );
    assert_eq!(
      interpret("x /. Solve[x^3 == 8, x]").unwrap(),
      "{2, -2*(-1)^(1/3), 2*(-1)^(2/3)}"
    );
  }

  // NSolve stays on the numeric root finder, so a conjugate pair agrees to
  // the last bit instead of rounding each radical on its own.
  #[test]
  fn numeric_roots_are_conjugate_pairs() {
    assert_eq!(
      interpret("NSolve[x^3 == 8, x]").unwrap(),
      "{{x -> -1. - 1.7320508075688772*I}, \
       {x -> -1. + 1.7320508075688772*I}, {x -> 2.}}"
    );
    assert_eq!(
      interpret("NSolve[x^3 == -2, x]").unwrap(),
      "{{x -> -1.2599210498948732}, \
       {x -> 0.6299605249474366 - 1.0911236359717214*I}, \
       {x -> 0.6299605249474366 + 1.0911236359717214*I}}"
    );
    assert_eq!(
      interpret("NSolve[x^3 == 2, x, Reals]").unwrap(),
      "{{x -> 1.2599210498948732}}"
    );
  }

  // Root reports an explicit value only when the polynomial factors over the
  // rationals into pieces of degree at most 2; an irreducible cubic keeps the
  // canonical Root form even though Solve writes that root as 2^(1/3).
  #[test]
  fn root_resolves_only_reducible_polynomials() {
    assert_eq!(
      interpret("Root[x^3 - 2, 1]").unwrap(),
      "Root[-2 + #1^3 & , 1, 0]"
    );
    assert_eq!(
      interpret("Root[x^4 - 2, 1]").unwrap(),
      "Root[-2 + #1^4 & , 1, 0]"
    );
    assert_eq!(interpret("Root[x^3 - 8, 1]").unwrap(), "2");
    assert_eq!(interpret("Root[x^3 - 8, 2]").unwrap(), "-1 - I*Sqrt[3]");
    assert_eq!(interpret("Root[x^3 - 8, 3]").unwrap(), "-1 + I*Sqrt[3]");
    assert_eq!(interpret("Root[x^4 - 16, 1]").unwrap(), "-2");
  }

  // Complex roots of a quadratic index by ascending imaginary part, which
  // needs the -I Sqrt[3] term to be read as a number and not as a symbol.
  #[test]
  fn quadratic_roots_index_by_imaginary_part() {
    assert_eq!(
      interpret("Root[x^2 + 2 x + 4, 1]").unwrap(),
      "-1 - I*Sqrt[3]"
    );
    assert_eq!(
      interpret("Root[x^2 + 2 x + 4, 2]").unwrap(),
      "-1 + I*Sqrt[3]"
    );
  }
}

mod polynomial_mod_and_monomial_orders {
  use super::*;

  // A polynomial modulus divides and keeps the remainder, in the variable
  // the modulus is written in.
  #[test]
  fn polynomial_modulus_divides() {
    assert_eq!(interpret("PolynomialMod[x^3 + 2 x, x^2 + 1]").unwrap(), "x");
    assert_eq!(interpret("PolynomialMod[x^2 - 1, x - 1]").unwrap(), "0");
    assert_eq!(interpret("PolynomialMod[x^5, x^2 - 1]").unwrap(), "x");
    assert_eq!(
      interpret("PolynomialMod[a x^2 + 1, x^2 + 1]").unwrap(),
      "1 - a"
    );
    assert_eq!(
      interpret("PolynomialMod[2 x^2 + 1, 3 x + 1]").unwrap(),
      "11/9"
    );
    assert_eq!(interpret("PolynomialMod[5, x]").unwrap(), "5");
    assert_eq!(interpret("PolynomialMod[x, 0]").unwrap(), "x");
  }

  #[test]
  fn polynomial_modulus_picks_its_own_variable() {
    assert_eq!(
      interpret("PolynomialMod[x^2 + y, y - 1]").unwrap(),
      "1 + x^2"
    );
    assert_eq!(interpret("PolynomialMod[x^2, x + y]").unwrap(), "y^2");
    assert_eq!(interpret("PolynomialMod[x^2 y + x, y]").unwrap(), "x");
  }

  // A list of moduli reduces modulo all of them at once — modulo the ideal
  // they generate, so integers that are coprime kill the polynomial.
  #[test]
  fn a_list_of_moduli_reduces_by_all_of_them() {
    assert_eq!(
      interpret("PolynomialMod[7 x^2 + 3, {x^2 - 1, 5}]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("PolynomialMod[6 x^2 + 4 x + 2, {x + 1, 4}]").unwrap(),
      "0"
    );
    assert_eq!(interpret("PolynomialMod[x^4, {x^2 - 2, 3}]").unwrap(), "1");
    assert_eq!(interpret("PolynomialMod[3 x^2 + 2, {2, x}]").unwrap(), "0");
    assert_eq!(
      interpret("PolynomialMod[x^2 + y^2, {x + y, 3}]").unwrap(),
      "2*y^2"
    );
    assert_eq!(interpret("PolynomialMod[7, {5, 3}]").unwrap(), "0");
  }

  // A numeric modulus keeps reducing the coefficients, and the whole thing
  // threads over a list of polynomials.
  #[test]
  fn numeric_modulus_and_threading() {
    assert_eq!(interpret("PolynomialMod[2 x + 7, 3]").unwrap(), "1 + 2*x");
    assert_eq!(interpret("PolynomialMod[-3 x, 2]").unwrap(), "x");
    assert_eq!(
      interpret("PolynomialMod[{2 x, 4 x}, 3]").unwrap(),
      "{2*x, x}"
    );
  }

  // MonomialList takes a monomial order as its third argument.
  #[test]
  fn monomial_orders() {
    let p = "x^2 + y^3 + x*y";
    assert_eq!(
      interpret(&format!("MonomialList[{p}, {{x, y}}, \"Lexicographic\"]"))
        .unwrap(),
      "{x^2, x*y, y^3}"
    );
    assert_eq!(
      interpret(&format!(
        "MonomialList[{p}, {{x, y}}, \"DegreeLexicographic\"]"
      ))
      .unwrap(),
      "{y^3, x^2, x*y}"
    );
    assert_eq!(
      interpret(&format!(
        "MonomialList[{p}, {{x, y}}, \"DegreeReverseLexicographic\"]"
      ))
      .unwrap(),
      "{y^3, x^2, x*y}"
    );
    assert_eq!(
      interpret(&format!(
        "MonomialList[{p}, {{x, y}}, \"NegativeLexicographic\"]"
      ))
      .unwrap(),
      "{y^3, x*y, x^2}"
    );
    assert_eq!(
      interpret(&format!(
        "MonomialList[{p}, {{x, y}}, \"NegativeDegreeLexicographic\"]"
      ))
      .unwrap(),
      "{x^2, x*y, y^3}"
    );
    assert_eq!(
      interpret(&format!(
        "MonomialList[{p}, {{x, y}}, \"NegativeDegreeReverseLexicographic\"]"
      ))
      .unwrap(),
      "{x^2, x*y, y^3}"
    );
  }

  #[test]
  fn monomial_orders_keep_the_coefficients() {
    assert_eq!(
      interpret(
        r#"MonomialList[(1 + x + y)^2, {x, y}, "DegreeReverseLexicographic"]"#
      )
      .unwrap(),
      "{x^2, 2*x*y, y^2, 2*x, 2*y, 1}"
    );
    assert_eq!(
      interpret(
        r#"MonomialList[3 x^2 y + 2 x y^2 + z, {x, y, z}, "Lexicographic"]"#
      )
      .unwrap(),
      "{3*x^2*y, 2*x*y^2, z}"
    );
    assert_eq!(
      interpret(r#"MonomialList[x + 1, {x}, "NegativeLexicographic"]"#)
        .unwrap(),
      "{1, x}"
    );
  }

  #[test]
  fn an_unknown_monomial_order_is_refused() {
    let r = woxi::interpret_with_stdout(
      r#"MonomialList[x^2 + x*y + y^3, {x, y}, "Foo"]"#,
    )
    .unwrap();
    assert_eq!(r.result, "MonomialList[x^2 + x*y + y^3, {x, y}, Foo]");
    assert!(
      r.warnings.iter().any(|w| w
        .contains("MonomialList::mnmord1: Foo is not a valid monomial order.")),
      "expected mnmord1, got {:?}",
      r.warnings
    );
  }
}

mod constrained_numeric_optimization {
  use super::*;

  // A `{f, cons}` objective states a constrained problem; the starting
  // values are only a hint. wolframscript's interior-point method reports
  // these to about 8 digits (e.g. 1.000000013 for the second one) — the
  // values below agree with it and are the exact optima.
  #[test]
  fn find_minimum_with_constraints() {
    assert_eq!(
      interpret("FindMinimum[{x^2 + y^2, x + y == 1}, {{x, 0}, {y, 0}}]")
        .unwrap(),
      "{0.5, {x -> 0.5, y -> 0.5}}"
    );
    assert_eq!(
      interpret("FindMinimum[{x^2, x >= 1}, {x, 0}]").unwrap(),
      "{1., {x -> 1.}}"
    );
    assert_eq!(
      interpret("FindMinimum[{-x, x <= 5}, {x, 0}]").unwrap(),
      "{-5., {x -> 5.}}"
    );
  }

  // The variables may be given without starting values.
  #[test]
  fn find_minimum_without_starting_values() {
    assert_eq!(
      interpret("FindMinimum[{x^2, x >= 1}, x]").unwrap(),
      "{1., {x -> 1.}}"
    );
    // Rounded restatement of the same call: wolframscript's interior-point
    // method stops at 1.000000013282579 here, so only a rounded projection
    // can be compared against it.
    assert_eq!(
      interpret(
        "Round[{#[[1]], x /. #[[2]]} &[FindMinimum[{x^2, x >= 1}, x]], 10^-6]"
      )
      .unwrap(),
      "{1, 1}"
    );
  }

  #[test]
  fn find_maximum_with_constraints() {
    assert_eq!(
      interpret("FindMaximum[{2 x, x <= 3}, {x, 0}]").unwrap(),
      "{6., {x -> 3.}}"
    );
    // wolframscript answers the circle case with 1.4142157575770362, so the
    // agreement is only to about 5 digits — round to 10^-4 to compare.
    assert_eq!(
      interpret(
        "Round[{#[[1]], {x, y} /. #[[2]]} &[\
         FindMaximum[{x + y, x^2 + y^2 <= 1}, {{x, 0.5}, {y, 0.5}}]], 10^-4]"
      )
      .unwrap(),
      "{7071/5000, {7071/10000, 7071/10000}}"
    );
  }

  // Linear equality constraints are solved for some of the variables and
  // the search runs locally from the starting values over the rest,
  // strictly inside the inequalities (a mole number under a logarithm never
  // turns negative). Demonstration DrivingAReactionByChemicalCoupling's
  // Gibbs minimization diverged to -3*10^302 in 33 s; Wolfram's IPOPT
  // agrees with the result to 8 digits.
  #[test]
  fn linear_equalities_with_strict_bounds() {
    assert_eq!(
      interpret(
        "Round[10^5 {#[[1]], {x, y} /. #[[2]]} &[FindMinimum[{x Log[x] + y Log[y], \
         x + y == 1, x > 0, y > 0}, {{x, 0.3}, {y, 0.7}}]]]"
      )
      .unwrap(),
      "{-69315, {50000, 50000}}"
    );
    assert_eq!(
      interpret(
        "Round[10^8 {#[[1]], {x, y, z} /. #[[2]]} &[FindMinimum[{(x - 2)^2 + (y - 1)^2 + z^2, \
         x + y + z == 1, x - y == 0}, {{x, 0}, {y, 0}, {z, 0}}]]]"
      )
      .unwrap(),
      "{183333333, {83333333, 83333333, -66666667}}"
    );
    // An active non-strict bound becomes an equality.
    assert_eq!(
      interpret(
        "Round[10^6 {#[[1]], {x, y} /. #[[2]]} &[FindMinimum[{(x - 3)^2 + y^2, \
         x + y == 1, x <= 1}, {{x, 0}, {y, 0}}]]]"
      )
      .unwrap(),
      "{4000000, {1000000, 0}}"
    );
  }

  // A nonlinear equality determines one variable implicitly (re-solved by
  // Newton's method at every point), and the local search runs over the
  // rest from the starting values. Demonstration
  // GibbsFreeEnergyMinimizationAppliedToTheHaberProcess's equation of state
  // (a cubic in the compressibility factor) sent FindMinimum into a global
  // penalty search that did not finish in 300 s; wolframscript takes 0.2 s.
  #[test]
  fn nonlinear_equalities_solved_implicitly() {
    assert_eq!(
      interpret(
        "Round[10^6 {#[[1]], {x, y} /. #[[2]]} &[FindMinimum[{x + y, \
         x^2 + y^2 == 1}, {{x, -0.5}, {y, -0.5}}]]]"
      )
      .unwrap(),
      "{-1414214, {-707107, -707107}}"
    );
    assert_eq!(
      interpret(
        "Round[10^6 {#[[1]], {z, x, y} /. #[[2]]} &[FindMinimum[{Re[x Log[x] \
         + y Log[y] + (z - 2)^2], x + y == 1, z^3 + x z - 1 == 0, x > 0, \
         y > 0}, {{z, 1}, {x, 0.3}, {y, 0.7}}]]]"
      )
      .unwrap(),
      "{596782, {891982, 325467, 674533}}"
    );
  }

  // Eight or more variables: BFGS on forward-mode gradients of the
  // compiled objective instead of n^2 symbolic second derivatives
  // (Demonstration RegularizedLogisticRegression's 28-parameter fit spent
  // over a minute differentiating; wolframscript takes 0.1 s).
  #[test]
  fn many_variables_quasi_newton() {
    assert_eq!(
      interpret(
        "vars = Table[Symbol[\"x\" <> ToString[i]], {i, 10}]; \
         r = FindMinimum[Total[Cosh[vars - Range[10]/10]] + (x1 - x2)^2 + \
         Log[1 + Exp[x3 x4]], Thread[{vars, 0}]]; \
         Round[10^6 {r[[1]], vars /. r[[2]]}]"
      )
      .unwrap(),
      "{10733757, {139998, 160002, 130496, 333382, 500000, 600000, 700000, \
       800000, 900000, 1000000}}"
    );
  }

  // `{x, x0, xmin, xmax}` bounds the variable in the constrained local
  // search too; an interpolating function in the problem is evaluated
  // directly (Demonstration SolvingTheSubprimeLoanProblem).
  #[test]
  fn bounded_specs_and_interpolation_in_constrained_search() {
    assert_eq!(
      interpret(
        "Round[10^6 {#[[1]], {x, y} /. #[[2]]} &[FindMaximum[{x + y, \
         x^2 + y^2 == 1}, {{x, 0.5, 0, 0.6}, {y, 0.5}}]]]"
      )
      .unwrap(),
      "{1400000, {600000, 800000}}"
    );
    // Quiet: the line search probes past the data (dmval), which
    // wolframscript's search does not.
    assert_eq!(
      interpret(
        "g = ListInterpolation[Table[(x - 2)^2 + (y - 3)^2 + x y/10, \
         {x, 0, 4}, {y, 0, 5}], {{0, 4}, {0, 5}}]; \
         Round[10^4 {#[[1]], {x, y} /. #[[2]]} &[Quiet[FindMinimum[{g[x, y], \
         x + y >= 1}, {{x, 1.2}, {y, 1.3}}]]]]"
      )
      .unwrap(),
      "{5689, {18546, 29073}}"
    );
  }

  // Inequalities alone also get the local search from the starting values
  // (Demonstration AmericanCappedCallOptionsWithExponentialCap's
  // FindMaximum went to a global search that ended at L -> 60042 instead
  // of the local maximum near 52).
  #[test]
  fn inequality_constrained_local_search() {
    assert_eq!(
      interpret(
        "Round[10^6 {#[[1]], {L, a} /. #[[2]]} &[FindMaximum[{100 a \
         Exp[-a^2/2] + Exp[-(L - 52)^2/100], a > 0 && L >= 45}, \
         {{L, 45}, {a, 0.05}}]]]"
      )
      .unwrap(),
      "{61653066, {52000000, 1000000}}"
    );
  }

  // A `StepMonitor` sees the steps when wolframscript would use its
  // interior method: no equalities, an objective that is not linear or
  // quadratic, and a stationary point reached inside the bounds. Otherwise
  // it reports `noopmon` and fires nothing.
  #[test]
  fn constrained_step_monitor() {
    assert_eq!(
      interpret(
        "r = Reap[FindMaximum[{Sin[x] + Cos[y], 0 < x < 3 && 0 < y < 3}, \
         {{x, 1}, {y, 1}}, StepMonitor :> Sow[{x, y}]]]; \
         {Round[r[[1, 1]], 10^-6], Round[x /. r[[1, 2]], 10^-6], \
         r[[2, 1, 1]], Length[r[[2, 1]]] > 3}"
      )
      .unwrap(),
      "{2, 392699/250000, {1., 1.}, True}"
    );
    clear_state();
    let r = woxi::interpret_with_stdout(
      "Reap[FindMinimum[{Exp[x] + y^2, x >= 1}, {{x, 2}, {y, 2}}, \
       StepMonitor :> Sow[{x, y}]]][[2]]",
    )
    .unwrap();
    assert_eq!(r.result, "{}");
    assert!(r.warnings[0].starts_with("FindMinimum::noopmon:"));
    clear_state();
    let r = woxi::interpret_with_stdout(
      "Reap[FindMinimum[{x Log[x] + y Log[y], x + y == 1, x > 0, y > 0}, \
       {{x, 0.3}, {y, 0.7}}, StepMonitor :> Sow[{x, y}]]][[2]]",
    )
    .unwrap();
    assert_eq!(r.result, "{}");
    assert!(r.warnings[0].starts_with("FindMinimum::noopmon:"));
  }

  // Several constraints combine with And.
  #[test]
  fn several_constraints() {
    assert_eq!(
      interpret(
        "FindMinimum[{x^2 + y^2, x + y == 1 && x >= 0.7}, {{x, 0}, {y, 0}}]"
      )
      .unwrap(),
      "{0.58, {x -> 0.7, y -> 0.30000000000000004}}"
    );
    // wolframscript lands on 0.580000011263976 for the same problem; the
    // rounded projection is what both engines agree on.
    assert_eq!(
      interpret(
        "Round[{#[[1]], {x, y} /. #[[2]]} &[\
         FindMinimum[{x^2 + y^2, x + y == 1 && x >= 0.7}, {{x, 0}, {y, 0}}]], 10^-6]"
      )
      .unwrap(),
      "{29/50, {7/10, 3/10}}"
    );
  }

  // NArgMin and NArgMax report where the optimum sits: one value for a
  // single variable, a list for several.
  #[test]
  fn narg_min_and_max_with_constraints() {
    assert_eq!(
      interpret("NArgMin[{x^2 + y^2, x + y == 1}, {x, y}]").unwrap(),
      "{0.5, 0.5}"
    );
    assert_eq!(
      interpret("NArgMin[{x^2 + y^2, x + y == 2}, {x, y}]").unwrap(),
      "{1., 1.}"
    );
    assert_eq!(
      interpret("NArgMax[{x + y, x^2 + y^2 <= 1}, {x, y}]").unwrap(),
      "{0.7071067811865475, 0.7071067811865475}"
    );
    assert_eq!(interpret("NArgMin[{x^2, x >= 1}, x]").unwrap(), "1.");
    // wolframscript stops at 1.0000000066412895 for the inequality case.
    assert_eq!(
      interpret("Round[NArgMin[{x^2, x >= 1}, x], 10^-6]").unwrap(),
      "1"
    );
  }

  #[test]
  fn narg_min_over_several_variables_without_constraints() {
    assert_eq!(interpret("NArgMin[x^2 + y^2, {x, y}]").unwrap(), "{0., 0.}");
  }
}

mod refine_bounded_variables {
  use super::*;

  // A chained inequality pins Floor when the range cannot straddle an
  // integer boundary.
  #[test]
  fn floor_of_a_bounded_variable() {
    assert_eq!(interpret("Refine[Floor[x], 0 < x < 1]").unwrap(), "0");
    assert_eq!(interpret("Refine[Floor[x], 2 < x < 3]").unwrap(), "2");
    assert_eq!(interpret("Refine[Floor[x], -1 < x < 0]").unwrap(), "-1");
    assert_eq!(interpret("Refine[Floor[x], 0 <= x < 1]").unwrap(), "0");
    // x could be 1 here, so the floor is not settled.
    assert_eq!(
      interpret("Refine[Floor[x], 0 < x <= 1]").unwrap(),
      "Floor[x]"
    );
  }

  #[test]
  fn ceiling_of_a_bounded_variable() {
    assert_eq!(interpret("Refine[Ceiling[x], 0 < x < 1]").unwrap(), "1");
    assert_eq!(interpret("Refine[Ceiling[x], 1 < x < 2]").unwrap(), "2");
    // x could be 0 here, which ceils to 0 rather than 1.
    assert_eq!(
      interpret("Refine[Ceiling[x], 0 <= x < 1]").unwrap(),
      "Ceiling[x]"
    );
  }

  // IntegerPart truncates toward zero, so it settles on either side of it.
  #[test]
  fn integer_and_fractional_part_of_a_bounded_variable() {
    assert_eq!(interpret("Refine[IntegerPart[x], 0 < x < 1]").unwrap(), "0");
    assert_eq!(
      interpret("Refine[IntegerPart[x], -1 < x < 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Refine[FractionalPart[x], 0 < x < 1]").unwrap(),
      "x"
    );
  }

  // Round is not settled by that range: it is 0 below 1/2 and 1 above.
  #[test]
  fn round_stays_when_the_range_does_not_settle_it() {
    assert_eq!(
      interpret("Refine[Round[x], 0 < x < 1]").unwrap(),
      "Round[x]"
    );
  }

  // The sign facts of a chained inequality reach the other refinements too.
  #[test]
  fn a_chained_inequality_gives_the_sign() {
    assert_eq!(interpret("Refine[Sign[x], 0 < x < 1]").unwrap(), "1");
    assert_eq!(interpret("Refine[Abs[x], 0 < x < 1]").unwrap(), "x");
  }

  #[test]
  fn simplify_and_assuming_take_the_same_route() {
    assert_eq!(interpret("Simplify[Floor[x], 0 < x < 1]").unwrap(), "0");
    assert_eq!(
      interpret("Assuming[0 < x < 1, Simplify[Floor[x]]]").unwrap(),
      "0"
    );
  }

  // The explicit Inequality form works the same way.
  #[test]
  fn the_inequality_head_is_understood() {
    assert_eq!(
      interpret("Refine[Floor[x], Inequality[0, Less, x, Less, 1]]").unwrap(),
      "0"
    );
  }
}

mod fuzz_diff_round_2026_07_26 {
  use super::super::case_helpers::assert_case;

  // Simplify displays a univariate polynomial quotient's parts in
  // FactorSquareFree form, never fully factored: a squarefree numerator
  // stays expanded even when the factored form has a lower SimplifyCount
  // (case seed 13512828096256521534; wolframscript-verified).
  #[test]
  fn simplify_squarefree_quotient_numerator_stays_expanded() {
    assert_case(
      "Simplify[Divide[Plus[-4, Times[-5, x], Times[-5, Power[x, 2]], Times[-4, Power[x, 3]]], Plus[0, Times[-2, x], Times[-3, Power[x, 2]]]]]",
      "(4 + 5*x + 5*x^2 + 4*x^3)/(2*x + 3*x^2)",
    );
    assert_case(
      "Simplify[(-4 - 5*x - 5*x^2 - 4*x^3)/(2*x + 3*x^2)]",
      "-((4 + 5*x + 5*x^2 + 4*x^3)/(2*x + 3*x^2))",
    );
    assert_case(
      "Simplify[(2 + 3*x + x^2)/(2 + 3*x)]",
      "(2 + 3*x + x^2)/(2 + 3*x)",
    );
    assert_case(
      "Simplify[(2 + 3*x + x^2)/(1 - 2*x + x^2)]",
      "(2 + 3*x + x^2)/(-1 + x)^2",
    );
    // Monomial content and perfect powers still come out, and the
    // denominator follows into squarefree form when the numerator
    // changed.
    assert_case(
      "Simplify[(4*x^2 - 2*x)/(2 + 3*x)]",
      "(2*x*(-1 + 2*x))/(2 + 3*x)",
    );
    assert_case(
      "Simplify[(1 + 2*x + x^2)/(2*x + 3*x^2)]",
      "(1 + x)^2/(x*(2 + 3*x))",
    );
    // Full cancellation keeps the reduced pair's own orientation:
    // x/(x*(1-3x)) leaves a positive constant numerator.
    assert_case(
      "Simplify[Divide[x, Plus[0, x, Times[-3, Power[x, 2]]]]]",
      "(1 - 3*x)^(-1)",
    );
    // Sign handling around the squarefree display is unchanged.
    assert_case("Simplify[x^2/(1 - 3*x + 3*x^2 - x^3)]", "-(x^2/(-1 + x)^3)");
    assert_case("Simplify[1/(1 - 3*x + 3*x^2 - x^3)]", "-(-1 + x)^(-3)");
    assert_case("Simplify[-1/(2 - 4*x)]", "(-2 + 4*x)^(-1)");
    assert_case(
      "Simplify[(2 + 3*x + x^2)/(4 + 5*x + 5*x^2 + 4*x^3)]",
      "(2 + x)/(4 + x + 4*x^2)",
    );
  }
}

mod constrained_solve_roots {
  use super::*;

  /// `NSolve[eqns]` with the variable left out solves for whatever the
  /// equations contain, as `Solve[eqns]` does. The "Filling Cone,
  /// Hemisphere and Cylinder" Demonstration inverts its hemisphere volume
  /// this way.
  #[test]
  fn nsolve_infers_its_variable() {
    clear_state();
    assert_eq!(
      interpret("NSolve[x^2 == 2]").unwrap(),
      "{{x -> -1.4142135623730951}, {x -> 1.414213562373095}}"
    );
  }

  /// An inequality alongside the equation narrows the answer even when the
  /// roots have no radical form: the bound is decided on the root's value.
  /// Regression: a cubic whose roots came back as `Root[…]` objects kept
  /// all three, so the notebook read the wrong one out of position 1.
  #[test]
  fn an_exact_root_is_filtered_by_its_bounds() {
    clear_state();
    assert_eq!(
      interpret("NSolve[1 == f^2 (3 - f) && 0 <= f <= 1, f]").unwrap(),
      "{{f -> 0.6527036446661393}}"
    );
    assert_eq!(
      interpret("Solve[1 == f^2 (3 - f) && 0 <= f <= 1, f]").unwrap(),
      "{{f -> Root[1 - 3*#1^2 + #1^3 & , 2, 0]}}"
    );
  }

  /// Nothing orders a complex number, so an ordering bound rules one out.
  #[test]
  fn an_ordering_bound_rules_out_complex_roots() {
    clear_state();
    assert_eq!(
      interpret("Solve[x^4 == 16 && x > 0, x]").unwrap(),
      "{{x -> 2}}"
    );
    assert_eq!(
      interpret("Solve[x^3 == 8 && x > 0, x]").unwrap(),
      "{{x -> 2}}"
    );
  }

  /// A `!=` constraint is not an ordering: it still admits any value that
  /// differs, and the real roots either side of the bound stay.
  #[test]
  fn inequality_constraints_are_not_ordering_bounds() {
    clear_state();
    assert_eq!(
      interpret("NSolve[x^2 - 1 == 0 && x != 1, x]").unwrap(),
      "{{x -> -1.}}"
    );
  }
}

/// `Simplify` used to expand a `(sum)^n` denominator, which both diverged from
/// wolframscript and destroyed the shared base that `Together` needs to take
/// the LCM of a sum's denominators. Re-simplifying its own output then combined
/// over a *product* of coprime-looking polynomials and blew the interpreter
/// stack (issue #426).
mod power_denominators_survive_simplify {
  use super::*;

  /// wolframscript keeps the power form: expanding it is never a
  /// simplification. The multivariate case has no polynomial-GCD path that
  /// would rebuild the base, so it has to survive untouched.
  #[test]
  fn a_multivariate_power_denominator_stays_factored() {
    assert_eq!(
      interpret("Simplify[(x^2 + y^2)/(x^2 + y^2 + z^2)^3]").unwrap(),
      "(x^2 + y^2)/(x^2 + y^2 + z^2)^3"
    );
    assert_eq!(
      interpret("Simplify[(a*x^2 + b*y^2)/(x^2 + y^2 + z^2)^7]").unwrap(),
      "(a*x^2 + b*y^2)/(x^2 + y^2 + z^2)^7"
    );
    assert_eq!(
      interpret("Expand[(a + b)/(x + y)^2]").unwrap(),
      "a/(x + y)^2 + b/(x + y)^2"
    );
  }

  /// A denominator that genuinely shares a factor with the numerator still
  /// cancels — the power form is only restored when nothing reduced.
  #[test]
  fn a_canceling_power_denominator_still_reduces() {
    assert_eq!(
      interpret("Simplify[(x^2 - 1)/(x - 1)^2]").unwrap(),
      "(1 + x)/(-1 + x)"
    );
    assert_eq!(
      interpret("Simplify[(x^3 + x)/(x^2 + 1)^2]").unwrap(),
      "x/(1 + x^2)"
    );
    assert_eq!(
      interpret("Simplify[1/(x^2 + y^2)^2 + 1/(x^2 + y^2)^3]").unwrap(),
      "(1 + x^2 + y^2)/(x^2 + y^2)^3"
    );
  }

  /// The reported crash: `Simplify` is idempotent, so a second pass over a sum
  /// of quotients with ascending powers of one base returns its own input
  /// instead of combining over their degree-70 product.
  #[test]
  fn simplify_is_idempotent_on_a_sum_of_power_quotients() {
    let once =
      interpret("Simplify[D[1/(x^2 + y^2 + z^2), {x, 6}, {y, 2}]]").unwrap();
    assert!(
      once.contains("(x^2 + y^2 + z^2)^9"),
      "denominators stay factored, got {once}"
    );
    let twice =
      interpret("Simplify[Simplify[D[1/(x^2 + y^2 + z^2), {x, 6}, {y, 2}]]]")
        .unwrap();
    assert_eq!(once, twice);
  }

  /// The single-quotient shape of the same bug: `D[…, {x, 4}, {y, 2}]`
  /// simplifies to one fraction over `(x^2 + y^2 + z^2)^7`, and a second
  /// `Simplify` used to expand that denominator to degree 14.
  #[test]
  fn simplify_is_idempotent_on_a_single_power_quotient() {
    let once =
      interpret("Simplify[D[1/(x^2 + y^2 + z^2), {x, 4}, {y, 2}]]").unwrap();
    let twice =
      interpret("Simplify[Simplify[D[1/(x^2 + y^2 + z^2), {x, 4}, {y, 2}]]]")
        .unwrap();
    assert_eq!(once, twice);
    assert!(
      once.ends_with("/(x^2 + y^2 + z^2)^7"),
      "denominator stays factored, got {once}"
    );
  }
}

mod nested_product_expansion_stays_bounded {
  use super::*;

  /// `distribute_product` multiplies out one product of sums, so a *nested*
  /// product multiplied the term count at every level and only collapsed
  /// them at the very top. The Newton form `InterpolatingPolynomial`
  /// returns is the worst case: one symbolic ordinate among ten numeric ones
  /// made degree 10 build ~130000 intermediate terms for a 21-term answer,
  /// which took 68s (11s at degree 9, 0.8s at 8 — it grew ~4x per degree).
  /// Combining after each multiplication bounds the intermediate by the
  /// number of distinct monomials; the same expansion now takes 0.2s.
  ///
  /// Found by the nightly fuzzer, which reported it as an interpreter hang.
  /// These cases are the regression guard: the assertions are cheap, but a
  /// return to the old behavior makes them take minutes.
  #[test]
  fn a_symbolic_ordinate_does_not_blow_up_the_intermediate() {
    let pts = "{{0,1},{1,6},{2,17},{3,34},{4,57},{5,q},{6,121},{7,162},\
               {8,209},{9,262},{10,321}}";
    assert_eq!(
      interpret(&format!("Expand[InterpolatingPolynomial[{pts}, x]]")).unwrap(),
      "1 - (21662*x)/5 + (252*q*x)/5 + (295786*x^2)/25 - (6877*q*x^2)/50 \
       - (51471*x^3)/4 + (1197*q*x^3)/8 + (2689607*x^4)/360 \
       - (62549*q*x^4)/720 - (1862717*x^5)/720 + (43319*q*x^5)/1440 \
       + (4032239*x^6)/7200 - (93773*q*x^6)/14400 - (688*x^7)/9 \
       + (8*q*x^7)/9 + (4601*x^8)/720 - (107*q*x^8)/1440 - (43*x^9)/144 \
       + (q*x^9)/288 + (43*x^10)/7200 - (q*x^10)/14400"
    );
    // The all-numeric interpolation has to keep reducing to the exact
    // quadratic it came from — combining early must not lose a term.
    assert_eq!(
      interpret(
        "Expand[InterpolatingPolynomial[{{0,1},{1,6},{2,17},{3,34},{4,57},\
         {5,86},{6,121},{7,162},{8,209},{9,262},{10,321}}, x]]"
      )
      .unwrap(),
      "1 + 2*x + 3*x^2"
    );
  }

  /// The same expansion reached through `Simplify`, which runs it twice.
  /// Asserted by value rather than by form: Woxi expands the numerator where
  /// wolframscript keeps `(-86 + q)` factored out of each coefficient, and
  /// that difference is not what this test is about.
  #[test]
  fn simplify_over_a_symbolic_interpolation_terminates() {
    let pts = "{{0,1},{1,6},{2,17},{3,34},{4,57},{5,q},{6,121},{7,162},\
               {8,209},{9,262},{10,321}}";
    assert_eq!(
      interpret(&format!(
        "Expand[Simplify[InterpolatingPolynomial[{pts}, x]] \
         - Expand[InterpolatingPolynomial[{pts}, x]]]"
      ))
      .unwrap(),
      "0"
    );
    // It still interpolates: substituting the symbolic ordinate back gives
    // every sample point. Simplify once outside the Table: the Newton form
    // is exponentially large, and re-simplifying it per sample pushed this
    // test past the 20s timeout on the Windows runner.
    assert_eq!(
      interpret(&format!(
        "With[{{p = Simplify[InterpolatingPolynomial[{pts}, x]]}}, \
         Table[p /. {{q -> 86, x -> k}}, {{k, 0, 10}}]]"
      ))
      .unwrap(),
      "{1, 6, 17, 34, 57, 86, 121, 162, 209, 262, 321}"
    );
  }

  /// Expanding a deeply nested product of binomials is the same shape
  /// without the rational coefficients: 2^12 products collapse to 13 terms.
  #[test]
  fn a_deep_product_of_binomials_collapses() {
    let prod = (0..12)
      .map(|i| format!("(x + {i})"))
      .collect::<Vec<_>>()
      .join("*");
    let out = interpret(&format!("Expand[{prod}]")).unwrap();
    assert!(out.starts_with("39916800*x"), "got {out}");
    assert!(out.ends_with("+ x^12"), "got {out}");
    // Every power from 1 to 12 is present exactly once.
    for k in 2..=12 {
      assert!(out.contains(&format!("x^{k}")), "missing x^{k} in {out}");
    }
  }

  #[test]
  fn solve_single_equation_list_keeps_root_multiplicity() {
    // A one-element equation list is the bare equation, so a double root
    // is reported twice in both forms.
    assert_eq!(
      interpret("Solve[(x - 2)^2 == 0, x]").unwrap(),
      "{{x -> 2}, {x -> 2}}"
    );
    assert_eq!(
      interpret("Solve[{(x - 2)^2 == 0}, x]").unwrap(),
      "{{x -> 2}, {x -> 2}}"
    );
    assert_eq!(
      interpret("k = -1; Solve[{2 - x^2/4 == k (x - 2) + 1}]").unwrap(),
      "{{x -> 2}, {x -> 2}}"
    );
  }
}

mod decompose {
  use super::*;

  // A monic inner polynomial with integer coefficients is kept as found.
  #[test]
  fn monic_integer_inner() {
    assert_eq!(
      interpret("Decompose[(x^2 + x - 1)^2, x]").unwrap(),
      "{1 - 2*x + x^2, x + x^2}"
    );
    assert_eq!(
      interpret("Decompose[x^4 + 2 x^2 + 3, x]").unwrap(),
      "{3 + 2*x + x^2, x^2}"
    );
  }

  // Otherwise the inner polynomial gets primitive integer coefficients, its
  // sign making the outer polynomial's highest odd-degree coefficient
  // positive. Regression: Woxi returned the monic inner polynomial
  // (`{1 - 8*x + 16*x^2, (5*x)/4 + x^2/2 + x^3}` for the first one).
  #[test]
  fn inner_made_integral() {
    assert_eq!(
      interpret("Decompose[(-1 + 5 x + 2 x^2 + 4 x^3)^2, x]").unwrap(),
      "{1 + 2*x + x^2, -5*x - 2*x^2 - 4*x^3}"
    );
    assert_eq!(
      interpret("Decompose[(2 x^2 + x - 3)^2, x]").unwrap(),
      "{9 + 6*x + x^2, -x - 2*x^2}"
    );
    assert_eq!(
      interpret("Decompose[(2 x^2 + 3 x)^2, x]").unwrap(),
      "{x^2, 3*x + 2*x^2}"
    );
    assert_eq!(
      interpret("Decompose[(2 x^2 + x)^3 - 3 (2 x^2 + x), x]").unwrap(),
      "{-3*x + x^3, x + 2*x^2}"
    );
    assert_eq!(
      interpret("Decompose[(x^2 + x/2)^2 - 3 (x^2 + x/2), x]").unwrap(),
      "{(3*x)/2 + x^2/4, -x - 2*x^2}"
    );
    assert_eq!(
      interpret("Decompose[(-2 x^2 + 3 x)^2 + 1, x]").unwrap(),
      "{1 + x, x^2, -3*x + 2*x^2}"
    );
    assert_eq!(
      interpret("Decompose[(3 x^2 - x)^3, x]").unwrap(),
      "{x^3, -x + 3*x^2}"
    );
  }
}

mod sum_with_symbolic_bounds_and_step {
  use super::*;

  #[test]
  fn stepped_symbolic_bounds_run_to_the_floor_of_the_trip_count() {
    assert_eq!(
      interpret("Sum[k^i, {i, 0, n, 2}]").unwrap(),
      "(-1 + k^(2 + 2*Floor[n/2]))/(-1 + k^2)"
    );
    assert_eq!(
      interpret("Sum[i, {i, 0, n, 2}]").unwrap(),
      "Floor[n/2]*(1 + Floor[n/2])"
    );
    assert_eq!(
      interpret("Sum[i^2, {i, 1, n, 2}]").unwrap(),
      "((1 + Floor[(-1 + n)/2])*(1 + 2*Floor[(-1 + n)/2])*(3 + 2*Floor[(-1 + n)/2]))/3"
    );
  }

  #[test]
  fn stepped_symbolic_bounds_are_not_an_error() {
    assert_eq!(
      interpret("Sum[f[i], {i, 1, n, 2}]").unwrap(),
      "Sum[f[i], {i, 1, n, 2}]"
    );
  }

  #[test]
  fn geometric_sum_with_offset_exponent() {
    assert_eq!(
      interpret("Sum[k^(1 + 3 j), {j, 0, m}]").unwrap(),
      "(k*(-1 + k^(3 + 3*m)))/(-1 + k^3)"
    );
    assert_eq!(
      interpret("Sum[k^(3 j), {j, 0, Floor[m]}]").unwrap(),
      "(-1 + k^(3 + 3*Floor[m]))/(-1 + k^3)"
    );
  }

  #[test]
  fn polynomial_sum_from_any_integer_lower_bound() {
    assert_eq!(
      interpret("Sum[j^2, {j, 0, m}]").unwrap(),
      "(m*(1 + m)*(1 + 2*m))/6"
    );
    assert_eq!(
      interpret("Sum[j + 1, {j, 0, m}]").unwrap(),
      "((1 + m)*(2 + m))/2"
    );
    assert_eq!(
      interpret("Sum[j^2 + j, {j, 1, m}]").unwrap(),
      "(m*(1 + m)*(2 + m))/3"
    );
    assert_eq!(interpret("Sum[j + 1, {j, 1, m}]").unwrap(), "(3*m + m^2)/2");
    assert_eq!(interpret("Sum[j, {j, 2, m}]").unwrap(), "(-2 + m + m^2)/2");
    assert_eq!(
      interpret("Sum[j, {j, -1, m}]").unwrap(),
      "-1 + (m*(1 + m))/2"
    );
    assert_eq!(
      interpret("Sum[j^2 + 1, {j, -2, m}]").unwrap(),
      "7 + ((1 + m)*(6 + m + 2*m^2))/6"
    );
  }

  #[test]
  fn symbolic_step_dividing_the_span_evaluates_once_numeric() {
    assert_eq!(
      interpret("len[k_, h_, q_] = Sum[k^i, {i, q h, 0, -q}]; len[2, 2, 2]")
        .unwrap(),
      "21"
    );
    assert_eq!(
      interpret("len[k_, h_, q_] = Sum[k^i, {i, q h, 0, -q}]; len[3, 1, 2]")
        .unwrap(),
      "10"
    );
  }
}

mod rgbcolor_channels_clip {
  use super::*;

  #[test]
  fn out_of_range_channels_render_like_clipped_ones_in_3d() {
    let svg = |color: &str| {
      interpret(&format!(
        "ExportString[Graphics3D[{{{color}, Polygon[{{{{0, 0, 0}}, \
         {{1, 0, 0}}, {{1, 1, 0}}}}]}}, Boxed -> False], \"SVG\"]"
      ))
      .unwrap()
    };
    assert_eq!(
      svg("RGBColor[0.48, 0.11, 56]"),
      svg("RGBColor[0.48, 0.11, 1]")
    );
    assert_eq!(svg("RGBColor[2, -1, 0.5]"), svg("RGBColor[1, 0, 0.5]"));
  }
}

mod find_minimum_variable_specs {
  use super::*;

  // A constrained problem with each `{var, start}` as its own argument
  // optimizes over all of them; only the first used to be taken, leaving
  // the objective symbolic in the others.
  #[test]
  fn constrained_with_separate_variable_specs() {
    assert_eq!(
      interpret(
        "FindMaximum[{-(x - 1)^2 - (y - 2)^2, x >= 0 && y >= 0}, {x, 5}, {y, 5}]"
      )
      .unwrap(),
      "{0., {x -> 1., y -> 2.}}"
    );
    assert_eq!(
      interpret(
        "r = FindMinimum[{(x - 1)^2 + (y - 2)^2, x <= 0}, {x, 5}, {y, 5}]; \
         Round[{First[r], {x, y} /. Last[r]}, 10^-6]"
      )
      .unwrap(),
      "{1, {0, 2}}"
    );
  }

  // Indexed variables (`n[j]`) used to be rejected as a bad variable spec.
  #[test]
  fn indexed_variables() {
    assert_eq!(
      interpret(
        "FindMinimum[(n[1] - 1)^2 + (n[2] - 2)^2, {{n[1], 0.5}, {n[2], 0.5}}]"
      )
      .unwrap(),
      "{0., {n[1] -> 1., n[2] -> 2.}}"
    );
    assert_eq!(
      interpret(
        "Round[n[1] /. Last[FindMinimum[{(n[1] - 1)^2 + (n[2] - 2)^2, n[1] >= 0}, {{n[1], 0.5}, {n[2], 0.5}}]], 10^-6]"
      )
      .unwrap(),
      "1"
    );
  }

  // `{x, x0, x1}` names two starting values.
  #[test]
  fn two_starting_values() {
    assert_eq!(
      interpret("Round[x /. Last[FindMaximum[Sin[x], {x, 1, 2}]], 10^-6]")
        .unwrap(),
      "392699/250000"
    );
  }
}

mod nsolve_mixed_precision {
  use super::*;

  // Exact irrational coefficients mixed with machine numbers used to lose
  // every root in the symbolic elimination.
  #[test]
  fn exact_and_machine_coefficients() {
    assert_eq!(
      interpret(
        "Length[NSolve[x == ss (Sqrt[3] Cos[Pi/24] - Sin[Pi/24]) + Sin[Pi/24] && \
         y == ss (Sqrt[2] - Cos[Pi/24]) + Cos[Pi/24] && (x - 0.04)^2 + (y - 1.0)^2 == 0.1, {x, y, ss}]]"
      )
      .unwrap(),
      "2"
    );
  }
}

mod reduce_bounded_integers {
  use super::*;

  // Every factor of a polynomial equal to a nonzero integer is one of its
  // divisors; linear factors that determine the variables bound each of
  // them (x - y and x + y bound x and y).
  #[test]
  fn factor_divisor_bounds() {
    assert_eq!(
      interpret("Reduce[x^2 - y^2 == 15, {x, y}, Integers]").unwrap(),
      "(x == -8 && y == -7) || (x == -8 && y == 7) || (x == -4 && y == -1) || \
       (x == -4 && y == 1) || (x == 4 && y == -1) || (x == 4 && y == 1) || \
       (x == 8 && y == -7) || (x == 8 && y == 7)"
    );
    assert_eq!(
      interpret("Reduce[x y + x == 6, {x, y}, Integers]").unwrap(),
      "(x == -6 && y == -2) || (x == -3 && y == -3) || (x == -2 && y == -4) || \
       (x == -1 && y == -7) || (x == 1 && y == 5) || (x == 2 && y == 2) || \
       (x == 3 && y == 1) || (x == 6 && y == 0)"
    );
    assert_eq!(
      interpret("Reduce[x^2 - 4 y^2 == 7, {x, y}, Integers]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret(
        "Reduce[r (m^2 - n^2) == 60 && (m | n | r) \\[Element] Integers && m > n > 0, {m, n}, Integers]"
      )
      .unwrap(),
      "(r == 1 && m == 8 && n == 2) || (r == 1 && m == 16 && n == 14) || \
       (r == 3 && m == 6 && n == 4) || (r == 4 && m == 4 && n == 1) || \
       (r == 4 && m == 8 && n == 7) || (r == 5 && m == 4 && n == 2) || \
       (r == 12 && m == 3 && n == 2) || (r == 20 && m == 2 && n == 1)"
    );
  }

  // An equation of degree at most two in the last variable is solved for
  // it, so a sphere of radius 29 needs only 59^2 points; a product equal
  // to a nonzero integer bounds its factors by its divisors.
  #[test]
  fn last_variable_solved_and_divisor_bounds() {
    assert_eq!(
      interpret(
        "{Length[Reduce[x^2 + y^2 + z^2 == 841, {x, y, z}, Integers]], \
          Length[Reduce[x^2 + y^2 + z^2 == 29^2, {x, y}, Integers]]}"
      )
      .unwrap(),
      "{174, 174}"
    );
    assert_eq!(
      interpret("Reduce[x y == 6 && x > 0, {x, y}, Integers]").unwrap(),
      "(x == 1 && y == 6) || (x == 2 && y == 3) || (x == 3 && y == 2) || \
       (x == 6 && y == 1)"
    );
    assert_eq!(
      interpret("Reduce[x^2 y == 12, {x, y}, Integers]").unwrap(),
      "(x == -2 && y == 3) || (x == -1 && y == 12) || (x == 1 && y == 12) || \
       (x == 2 && y == 3)"
    );
  }

  #[test]
  fn domain_alone_reduces_over_all_variables() {
    assert_eq!(
      interpret("Reduce[2 == x^2 + y^2, Integers]").unwrap(),
      "(x == -1 && y == -1) || (x == -1 && y == 1) || (x == 1 && y == -1) || (x == 1 && y == 1)"
    );
    assert_eq!(
      interpret("Reduce[b + a^2 == 2 && a > 0 && b >= 0, Integers]").unwrap(),
      "a == 1 && b == 1"
    );
    assert_eq!(
      interpret("Reduce[x^2 == 4, Reals]").unwrap(),
      "x == -2 || x == 2"
    );
  }

  #[test]
  fn bounded_systems_are_enumerated() {
    assert_eq!(
      interpret("Reduce[x + y == 3 && x > 0 && y > 0, {x, y}, Integers]")
        .unwrap(),
      "(x == 1 && y == 2) || (x == 2 && y == 1)"
    );
    assert_eq!(
      interpret("Reduce[y^2 + x == 1 && x > 0 && x < 3, {x, y}, Integers]")
        .unwrap(),
      "x == 1 && y == 0"
    );
    assert_eq!(
      interpret("Reduce[x^2 < 5, x, Integers]").unwrap(),
      "x == -2 || x == -1 || x == 0 || x == 1 || x == 2"
    );
    assert_eq!(
      interpret("Reduce[x^3 == 27, x, Integers]").unwrap(),
      "x == 3"
    );
    assert_eq!(
      interpret("Reduce[11 == x^2 + y^2, {x, y}, Integers]").unwrap(),
      "False"
    );
  }

  #[test]
  fn definite_quadratic_forms_bound_their_variables() {
    assert_eq!(
      interpret("Reduce[1 == q^2 - q r + r^2, {q, r}, Integers]").unwrap(),
      "(q == -1 && r == -1) || (q == -1 && r == 0) || (q == 0 && r == -1) || (q == 0 && r == 1) || (q == 1 && r == 0) || (q == 1 && r == 1)"
    );
    assert_eq!(
      interpret("Reduce[-x^2 - y^2 + 2 x == -3, {x, y}, Integers]").unwrap(),
      "(x == -1 && y == 0) || (x == 1 && y == -2) || (x == 1 && y == 2) || (x == 3 && y == 0)"
    );
  }

  #[test]
  fn sum_of_two_squares_parts_are_reachable() {
    // The EquilateralTrianglesIn3DWithIntegerCoordinates Demonstration reads
    // the representations through Part.
    assert_eq!(
      interpret(
        "u = Reduce[25 == x^2 + y^2 && x > 0 && y > 0, {x, y}, Integers]; {Length[u], u[[1, 1, 2]], u[[2, 2, 2]]}"
      )
      .unwrap(),
      "{2, 3, 3}"
    );
  }
}

mod solve_with_max_min {
  use super::*;

  #[test]
  fn extrema_are_split_into_cases() {
    assert_eq!(
      interpret("Solve[x == Max[x/2, 1], x]").unwrap(),
      "{{x -> 1}}"
    );
    assert_eq!(
      interpret("Solve[x == Max[2 - x, x/2 + 1/2], x]").unwrap(),
      "{{x -> 1}}"
    );
    assert_eq!(
      interpret("Solve[{x == Max[y, 1], y == 2 - x}, {x, y}]").unwrap(),
      "{{x -> 1, y -> 1}}"
    );
    assert_eq!(interpret("Solve[Max[x, 2] == 3, x]").unwrap(), "{{x -> 3}}");
    assert_eq!(
      interpret("Solve[Min[x, 2] == 1 && x > -5, x]").unwrap(),
      "{{x -> 1}}"
    );
  }

  // A negative integer power has every root, not just the principal one
  // (InfiniteLimitAtAFinitePoint takes the second root of 1/(x - 3)^2)
  #[test]
  fn negative_integer_powers_give_every_root() {
    assert_eq!(
      interpret(
        "{Solve[1/x^2 == 4, x], Solve[y == x^(-2), x], Solve[x^(-3) == 8, x]}"
      )
      .unwrap(),
      "{{{x -> -1/2}, {x -> 1/2}}, {{x -> -(1/Sqrt[y])}, {x -> 1/Sqrt[y]}}, {{x -> 1/2}, {x -> -1/2*(-1)^(1/3)}, {x -> (-1)^(2/3)/2}}}"
    );
    assert_eq!(
      interpret("Length[Solve[y == 1/(x - 3)^2, x]]").unwrap(),
      "2"
    );
  }

  // Piecewise is split the same way: each piece where its condition holds
  // and no earlier one does, the default where none holds (DuopolyModelIn3D)
  #[test]
  fn piecewise_equations_split_by_pieces() {
    assert_eq!(
      interpret(
        "Solve[Piecewise[{{0.4 - 0.6*r, r < 2/3}}, 0] == 0.75 - 2*r, r]"
      )
      .unwrap(),
      "{{r -> 0.25}}"
    );
    // x == -1 solves x^2 == 1 but lies in the first piece, where x == 1 fails
    assert_eq!(
      interpret("Solve[Piecewise[{{x, x < 0}, {x^2, x < 2}}, 4] == 1, x]")
        .unwrap(),
      "{{x -> 1}}"
    );
    assert_eq!(
      interpret("Solve[Piecewise[{{x - 1, x > 0}}, x + 1] == 3, x]").unwrap(),
      "{{x -> 4}}"
    );
    // A solution whose piece cannot be decided is not reported
    assert_eq!(
      interpret("Solve[Piecewise[{{x - 1, x > 0}}, x + 1] == y, x]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn inexact_bellman_system_is_solved_exactly_then_numericized() {
    // The RecyclingRobotInReinforcementLearning Demonstration's Bellman
    // optimality equations.
    assert_eq!(
      interpret(
        "rwait = 0; alpha = 0.3; rsearch = 1; beta = 0.1; rrescue = -3; gamma = 0.9; rrecharge = 0; Solve[qhwo == rwait + gamma*Max[qhwo, qhso] && qhso == alpha*(rsearch + gamma*Max[qhwo, qhso]) + (1 - alpha)*(rsearch + gamma*Max[qlro, qlwo, qlso]) && qlso == beta*(rsearch + gamma*Max[qlro, qlwo, qlso]) + (1 - beta)*(rrescue + gamma*Max[qhwo, qhso]) && qlwo == rwait + gamma*Max[qlro, qlwo, qlso] && qlro == rrecharge + gamma*Max[qhwo, qhso], {qhwo, qhso, qlro, qlwo, qlso}]"
      )
      .unwrap(),
      "{{qhwo -> 5.521472392638037, qhso -> 6.134969325153374, qlro -> 5.521472392638037, qlwo -> 4.969325153374233, qlso -> 2.8662576687116563}}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.starts_with("Solve::ratnz")),
      "{msgs:?}"
    );
  }

  #[test]
  fn inexact_quartic_system_does_not_overflow() {
    // CenterDunTriangleequilateralCirconscritaUneParaboleFrench: solving the
    // rationalized system multiplied two machine-size integers past i128.
    let v = interpret(
      r#"eq1[a_,b_,x_,y_] :=(((a)^(2)) (1+Sqrt[3] y)==((1)/(2)) (Sqrt[3]-2 b) b x+a (x+Sqrt[3] b x-((Sqrt[3] y)/(2))+b y));eq2[a_,b_,x_,y_] :=(a ((2-2 Sqrt[3] b) x+(Sqrt[3]+2 b) y+2 a (-1+Sqrt[3] y))==b (Sqrt[3]+2 b) x); eq3[a_,b_,x_,y_] :=(27 ((a)^(2))+36 ((a)^(3))+12 ((a)^(4))-18 Sqrt[3] a b-36 Sqrt[3] ((a)^(2)) b-16 Sqrt[3] ((a)^(3)) b+9 ((b)^(2))-12 a ((b)^(2))-8 ((a)^(2)) ((b)^(2))+12 Sqrt[3] ((b)^(3))+16 Sqrt[3] a ((b)^(3))+12 ((b)^(4))+(2 ((a)^(2))+24 ((a)^(3))+72 ((a)^(4))+4 Sqrt[3] a b+40 Sqrt[3] ((a)^(2)) b+96 Sqrt[3] ((a)^(3)) b+6 ((b)^(2))+56 a ((b)^(2))+144 ((a)^(2)) ((b)^(2))+8 Sqrt[3] ((b)^(3))+32 Sqrt[3] a ((b)^(3))+8 ((b)^(4))) x+(-6 Sqrt[3] ((a)^(2))-40 Sqrt[3] ((a)^(3))-24 Sqrt[3] ((a)^(4))-12 a b-40 ((a)^(2)) b+6 Sqrt[3] ((b)^(2))+24 Sqrt[3] a ((b)^(2))+48 Sqrt[3] ((a)^(2)) ((b)^(2))+24 ((b)^(3))+64 a ((b)^(3))+8 Sqrt[3] ((b)^(4))) y==0); g[al_] := Module[{x,y},(Plus @@ Map[({x,y}/.First[Solve[#]]&), {{eq1[al,Sqrt[3al^2+5al+3/4],x,y], eq2[al,Sqrt[3al^2+5al+3/4],x,y]}, {eq2[al,Sqrt[3al^2+5al+3/4],x,y], eq3[al,Sqrt[3al^2+5al+3/4],x,y]}, {eq3[al,Sqrt[3al^2+5al+3/4],x,y], eq1[al,Sqrt[3al^2+5al+3/4],x,y]}}])/3]; g[-0.16]"#,
    )
    .unwrap();
    assert!(v.contains(", -2.61931288699918"), "{v}");
  }

  #[test]
  fn inexact_vector_line_plane_intersection_is_solved_directly() {
    // A vector equation is linear when its second derivatives are all lists
    // of zeros (BezdeksUnistablePolyhedronWith18Faces).
    assert_eq!(
      interpret(
        "Length[Solve[{({x,y,z}-{0.1,0.2,0.3}).{1.,2.,0.5}==0, \
         {x,y,z}=={1.,0.,0.}+t{0.3,0.2,0.1}}, {x,y,z,t}]]"
      )
      .unwrap(),
      "1"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      !msgs.iter().any(|m| m.starts_with("Solve::ratnz")),
      "{msgs:?}"
    );
  }

  #[test]
  fn inexact_linear_system_with_alternatives_is_solved_directly() {
    // An `Or` of linear equations is no nonlinear system, so wolframscript
    // solves it without Solve::ratnz (BilliardsInRegularPolygons).
    assert_eq!(
      interpret(
        "Length[Solve[{y - 0.1 == 0.3*(x - 0.2), Or[y - 0.5 == 0.3 (x - 1.5), \
         y == 2. x + 0.7]}, {x, y}]]"
      )
      .unwrap(),
      "1"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      !msgs.iter().any(|m| m.starts_with("Solve::ratnz")),
      "{msgs:?}"
    );
  }
}

mod rationalize_structural {
  use super::*;

  #[test]
  fn machine_numbers_inside_any_expression() {
    assert_eq!(interpret("Rationalize[f[0.5], 0]").unwrap(), "f[1/2]");
    assert_eq!(interpret("Rationalize[x == 0.5]").unwrap(), "x == 1/2");
    assert_eq!(interpret("Rationalize[{a -> 0.5}]").unwrap(), "{a -> 1/2}");
    assert_eq!(
      interpret("Rationalize[x == 0.9*Max[x, y] && y == 0.3 x, 0]").unwrap(),
      "x == (9*Max[x, y])/10 && y == (3*x)/10"
    );
  }

  #[test]
  fn tolerance_approximates_only_numeric_expressions() {
    assert_eq!(interpret("Rationalize[Sqrt[2], 1/1000]").unwrap(), "41/29");
    assert_eq!(
      interpret("Rationalize[Sqrt[2] x, 1/1000]").unwrap(),
      "Sqrt[2]*x"
    );
    assert_eq!(
      interpret("Rationalize[f[Sqrt[2]], 1/1000]").unwrap(),
      "f[Sqrt[2]]"
    );
    assert_eq!(
      interpret("Rationalize[{Pi, 0.5}, 1/100]").unwrap(),
      "{Pi, 1/2}"
    );
    assert_eq!(
      interpret("Rationalize[{0.333, 0.5}, 1/100]").unwrap(),
      "{1/3, 1/2}"
    );
  }
}

mod inexact_systems_solved_exactly {
  use super::*;

  // Nonlinear systems with machine coefficients: rationalize, solve,
  // numericize, in the exact solution's order (wolframscript).
  #[test]
  fn solve_and_nsolve_keep_every_branch() {
    assert_eq!(
      interpret(
        "NSolve[{(0.5 x2/(1 + x2) - 0.25) x1 == 0, (3 - x2) - x2 x1/(1 + x2) == 0}, \
         {x1, x2}]"
      )
      .unwrap(),
      "{{x1 -> 4., x2 -> 1.}, {x1 -> 0., x2 -> 3.}}"
    );
    assert_eq!(
      interpret("Quiet[Solve[{x y == 1.5, x + y == 3}, {x, y}]]").unwrap(),
      "{{x -> 0.633975, y -> 2.36603}, {x -> 2.36603, y -> 0.633975}}"
        .replace("0.633975", "0.6339745962155614")
        .replace("2.36603", "2.3660254037844384")
    );
  }

  #[test]
  fn nonlinear_inexact_system_numericizes_its_eliminant_roots() {
    // The rationalized system's eliminant roots are found as numbers, in
    // Solve's order (ascending; the negative imaginary part first).
    assert_eq!(
      interpret("Quiet[Solve[{x^2 + y^2 == 0.5, x + y == 3}, {x, y}]]")
        .unwrap(),
      "{{x -> 1.5 - 1.4142135623730951*I, y -> 1.5 + 1.4142135623730951*I}, \
       {x -> 1.5 + 1.4142135623730951*I, y -> 1.5 - 1.4142135623730951*I}}"
    );
    assert_eq!(
      interpret(
        "Length[Quiet[Solve[{(x - 0.1234567)^2 + (y - 0.7654321)^2 == 0.9876543^2, \
         (x + 0.3141592)^2 + (y - 0.2718281)^2 == 0.8^2}, {x, y}]]]"
      )
      .unwrap(),
      "2"
    );
  }

  #[test]
  fn linear_inexact_system_stays_direct() {
    let result =
      interpret_with_stdout("Solve[{x + y == 1.5, x - y == 0.3}, {x, y}]")
        .unwrap();
    assert_eq!(result.result, "{{x -> 0.9, y -> 0.6}}");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
  }
}

mod option_value_with_head_in_definitions {
  use super::*;

  #[test]
  fn matched_options_answer_option_value_f_name() {
    assert_eq!(
      interpret("k[x_, OptionsPattern[{a -> 1}]] := OptionValue[k, a]; {k[1], k[1, a -> 3]}")
        .unwrap(),
      "{1, 3}"
    );
    assert_eq!(
      interpret(
        "Options[k2] = {a -> 1}; k2[x_, OptionsPattern[]] := OptionValue[k2, a]; \
         {k2[1], k2[1, a -> 3]}"
      )
      .unwrap(),
      "{1, 3}"
    );
  }
}

mod root_of_repeated_factors {
  use super::*;

  // Values from wolframscript; Root[(#1 - 1)^3 &, 1] recursed forever.
  #[test]
  fn repeated_linear_factors() {
    assert_eq!(
      interpret(
        "{Root[-1 + 3 #1 - 3 #1^2 + #1^3 &, 1], Root[(#1 - 2)^2 (#1 + 1) &, 2], \
         Root[(#1 - 2)^2 (#1 + 1) &, 3]}"
      )
      .unwrap(),
      "{1, 2, 2}"
    );
  }

  #[test]
  fn huge_quadratic_coefficients_do_not_overflow() {
    assert_eq!(
      interpret("Length[Solve[10^20 x^2 + 3*10^19 x - 7*10^20 == 0, x]]")
        .unwrap(),
      "2"
    );
  }

  #[test]
  fn symbolic_sum_keeps_evaluated_summand_for_later_replacement() {
    // The inner `/.` must evaluate before the outer rules reach into the Sum.
    assert_eq!(
      interpret(
        "g = Cos[3*Pi*x]; Sum[(g /. x -> k/n)*Binomial[n, k]*x^k, {k, 0, n}] /. {x -> 3/10, n -> 3}"
      )
      .unwrap(),
      "343/1000"
    );
    assert_eq!(
      interpret("Sum[a[k] + a[k], {k, 1, n}]").unwrap(),
      "Sum[2*a[k], {k, 1, n}]"
    );
  }
}

mod reduce_overdetermined {
  use super::*;

  #[test]
  fn an_extra_equation_the_solution_violates_gives_false() {
    assert_eq!(
      interpret("Reduce[{x == 1, x + 1 == 3}, x]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Reduce[2 x == 2 && x + 1 == 2, x]").unwrap(),
      "x == 1"
    );
    assert_eq!(
      interpret(
        "Reduce[{x - 4 z == -16, -x + 8 z == 27, 2 x + 4 z == 7}, {x, y, z}]"
      )
      .unwrap(),
      "False"
    );
  }
}

mod reduce_integers_free_symbols {
  use super::*;

  #[test]
  fn symbols_outside_the_variable_list_are_integers_listed_first() {
    assert_eq!(
      interpret("Reduce[x^2 + y^2 == 1, {x}, Integers]").unwrap(),
      "(y == -1 && x == 0) || (y == 0 && x == -1) || (y == 0 && x == 1) || (y == 1 && x == 0)"
    );
    assert_eq!(
      interpret("Length[Reduce[x^2 + y^2 + z^2 == 1, {x, y}, Integers]]")
        .unwrap(),
      "6"
    );
  }
}

mod polynomial_system_with_large_coefficients {
  use super::*;

  // A Lagrange-multiplier condition `grad f x grad g == 0` together with
  // `g == 1/3`: no equation can be solved for either unknown in closed form,
  // and eliminating one needs coefficients far beyond 128 bits.
  const SYSTEM: &str = "f = x^2 + x y^2 - 2 y; \
     g = ((x^2 + y^2)^2 - 8 x y)/8; \
     cond = D[f, x] D[g, y] - D[f, y] D[g, x]; \
     eqs = {cond == 0, g == 1/3};";

  #[test]
  fn groebner_basis_beyond_machine_integers() {
    assert_eq!(
      interpret(&format!(
        "{SYSTEM} gb = GroebnerBasis[Numerator[Together[#[[1]] - #[[2]]]] & /@ \
         eqs, {{y, x}}]; {{Length[gb], Exponent[First[gb], x]}}"
      ))
      .unwrap(),
      "{2, 16}"
    );
  }

  #[test]
  fn solve_over_reals_drops_complex_root_objects() {
    assert_eq!(
      interpret(&format!(
        "{SYSTEM} {{Length[Solve[eqs, {{x, y}}]], \
         Length[Solve[eqs, {{x, y}}, Reals]]}}"
      ))
      .unwrap(),
      "{16, 6}"
    );
  }

  #[test]
  fn reduce_over_reals_gives_the_real_points() {
    assert_eq!(
      interpret(&format!(
        "{SYSTEM} r = Reduce[eqs, {{x, y}}, Reals]; \
         pts = {{x, y}} //. {{ToRules[N[r]]}}; \
         {{Head[r], Length[r], Round[pts, 1/1000], \
         Max[Abs[Table[{{cond, g - 1/3}} /. {{x -> p[[1]], y -> p[[2]]}}, \
         {{p, pts}}]]] < 10^-6}}"
      ))
      .unwrap(),
      "{Or, 6, {{-437/250, -91/125}, {-1167/1000, -1723/1000}, \
       {-53/500, -1397/1000}, {69/1000, 1357/1000}, {201/250, -327/1000}, \
       {337/200, 1267/1000}}, True}"
    );
  }

  #[test]
  fn solve_over_reals_keeps_only_real_root_values() {
    assert_eq!(
      interpret(
        "Length[Solve[{x^3 + y^3 + x y == 3, x^2 + x y^2 == 2}, {x, y}, Reals]]"
      )
      .unwrap(),
      "3"
    );
  }
}

mod reduce_vanishing_coefficient_branch {
  use super::*;

  #[test]
  fn the_degenerate_branch_pins_the_unknown_first() {
    // Solving the first equation for y divides by 1 - x; the x == 1 branch
    // must not re-solve through that value (it gave x == f[x] solutions).
    assert_eq!(
      interpret(
        "Round[Sort[N[{x, y} /. Solve[{(1 - x) (x + y) - 4 x == 0, \
         (1 - y) (x + y) - y == 0}, {x, y}]] 10^6]]"
      )
      .unwrap(),
      "{{-4737034, 1434259}, {0, 0}, {70368, 232408}}"
    );
    // Reduce keeps y as a polynomial in x, which ToRules leaves alone.
    assert_eq!(
      interpret(
        "Round[Sort[N[{x, y} /. {ToRules[Reduce[{(1 - x) (x + y) - 4 x == 0, \
         (1 - y) (x + y) - y == 0}, {x, y}]]}] 10^6]]"
      )
      .unwrap(),
      "{{-4737034, Round[250000.*x*(13. + 3.*x)]}, \
       {0, Round[250000.*x*(13. + 3.*x)]}, \
       {70368, Round[250000.*x*(13. + 3.*x)]}}"
    );
    assert_eq!(
      interpret(
        "NSolve[{(1 - v1) 0.5 (0.5 v2 + 0.5 v1) - v1 == 0, \
         (1 - v2) 2 (0.5 v1 + 0.5 v2) - v2 == 0, 0 < v1 < 1, 0 < v2 < 1}, {v1, v2}, Reals] \
         // Length"
      )
      .unwrap(),
      "1"
    );
  }

  mod solve_eliminating {
    use super::*;

    #[test]
    fn chain_of_equations() {
      assert_eq!(
        interpret("Solve[{x == y + k, y == 3, z == x}, {x, z}, {y}]").unwrap(),
        "{{x -> 3 + k, z -> 3 + k}}"
      );
    }

    #[test]
    fn coupled_linear_system() {
      assert_eq!(
        interpret(
          "Solve[{a == 2 b, p == a + q, q == b r}, {p}, {a, b, q}] // Length"
        )
        .unwrap(),
        "1"
      );
      assert_eq!(
        interpret(
          "Expand[u /. First[Solve[{u == w s, w == 2 z, z == t + 1}, {u}, {w, z}]]]"
        )
        .unwrap(),
        "2*s + 2*s*t"
      );
    }

    #[test]
    fn result_satisfies_equations() {
      assert_eq!(
        interpret(
          "eqs = {av == v ((m - dt)/m), ni == i + l (nv - av), nv == v + k np, \
           np == dt (v/m) (r - i) + av (ni - i), \
           nm == (av (m - dt) + (nv - av) t)/nv, nc == c + np, v == c k}; \
           sol = Solve[eqs, {nc, nm, ni, np}, {nv, av, v}]; \
           Length[sol] == 1 && Keys[First[sol]] === {nc, nm, ni, np}"
        )
        .unwrap(),
        "True"
      );
    }
  }
}

// A cubic with symbolic coefficients is solved by Cardano's formula in
// wolframscript's form (Δ0 = 3 a c - b^2, Δ1 = -2 b^3 + 9 a b c - 27 a^2 d,
// C = (Δ1 + Sqrt[4 Δ0^3 + Δ1^2])^(1/3)).
mod solve_symbolic_cubic {
  use super::*;

  #[test]
  fn cardano_forms() {
    assert_eq!(
      interpret("Solve[z^3 + p z + q == 0, z]").unwrap(),
      "{{z -> -(((2/3)^(1/3)*p)/(-9*q + Sqrt[3]*Sqrt[4*p^3 + 27*q^2])^(1/3)) + (-9*q + Sqrt[3]*Sqrt[4*p^3 + 27*q^2])^(1/3)/(2^(1/3)*3^(2/3))}, {z -> ((1 + I*Sqrt[3])*p)/(2^(2/3)*3^(1/3)*(-9*q + Sqrt[3]*Sqrt[4*p^3 + 27*q^2])^(1/3)) - ((1 - I*Sqrt[3])*(-9*q + Sqrt[3]*Sqrt[4*p^3 + 27*q^2])^(1/3))/(2*2^(1/3)*3^(2/3))}, {z -> ((1 - I*Sqrt[3])*p)/(2^(2/3)*3^(1/3)*(-9*q + Sqrt[3]*Sqrt[4*p^3 + 27*q^2])^(1/3)) - ((1 + I*Sqrt[3])*(-9*q + Sqrt[3]*Sqrt[4*p^3 + 27*q^2])^(1/3))/(2*2^(1/3)*3^(2/3))}}"
    );
    assert_eq!(
      interpret("Solve[z^3 + c z + 1 == 0, z]").unwrap(),
      "{{z -> -(((2/3)^(1/3)*c)/(-9 + Sqrt[3]*Sqrt[27 + 4*c^3])^(1/3)) + (-9 + Sqrt[3]*Sqrt[27 + 4*c^3])^(1/3)/(2^(1/3)*3^(2/3))}, {z -> ((1 + I*Sqrt[3])*c)/(2^(2/3)*3^(1/3)*(-9 + Sqrt[3]*Sqrt[27 + 4*c^3])^(1/3)) - ((1 - I*Sqrt[3])*(-9 + Sqrt[3]*Sqrt[27 + 4*c^3])^(1/3))/(2*2^(1/3)*3^(2/3))}, {z -> ((1 - I*Sqrt[3])*c)/(2^(2/3)*3^(1/3)*(-9 + Sqrt[3]*Sqrt[27 + 4*c^3])^(1/3)) - ((1 + I*Sqrt[3])*(-9 + Sqrt[3]*Sqrt[27 + 4*c^3])^(1/3))/(2*2^(1/3)*3^(2/3))}}"
    );
    assert_eq!(
      interpret("Solve[z^3 + a z + b + 1 == 0, z]").unwrap(),
      "{{z -> -(((2/3)^(1/3)*a)/(-9 - 9*b + Sqrt[3]*Sqrt[27 + 4*a^3 + 54*b + 27*b^2])^(1/3)) + (-9 - 9*b + Sqrt[3]*Sqrt[27 + 4*a^3 + 54*b + 27*b^2])^(1/3)/(2^(1/3)*3^(2/3))}, {z -> ((1 + I*Sqrt[3])*a)/(2^(2/3)*3^(1/3)*(-9 - 9*b + Sqrt[3]*Sqrt[27 + 4*a^3 + 54*b + 27*b^2])^(1/3)) - ((1 - I*Sqrt[3])*(-9 - 9*b + Sqrt[3]*Sqrt[27 + 4*a^3 + 54*b + 27*b^2])^(1/3))/(2*2^(1/3)*3^(2/3))}, {z -> ((1 - I*Sqrt[3])*a)/(2^(2/3)*3^(1/3)*(-9 - 9*b + Sqrt[3]*Sqrt[27 + 4*a^3 + 54*b + 27*b^2])^(1/3)) - ((1 + I*Sqrt[3])*(-9 - 9*b + Sqrt[3]*Sqrt[27 + 4*a^3 + 54*b + 27*b^2])^(1/3))/(2*2^(1/3)*3^(2/3))}}"
    );
    assert_eq!(
      interpret("Solve[z^3 + 3 z^2 + 3 z + c == 0, z]").unwrap(),
      "{{z -> -1 + (1 - c)^(1/3)}, {z -> -1 - ((1 - I*Sqrt[3])*(1 - c)^(1/3))/2}, {z -> -1 - ((1 + I*Sqrt[3])*(1 - c)^(1/3))/2}}"
    );
  }

  // A shifted cube (Δ0 = 0): the cube root of 2 Δ1 with its integer
  // content outside, and a negative leading coefficient negated away.
  #[test]
  fn shifted_cubes() {
    assert_eq!(
      interpret("Solve[(a + y)^3 == v, y]").unwrap(),
      "{{y -> -a + v^(1/3)}, {y -> -a - ((1 - I*Sqrt[3])*v^(1/3))/2}, {y -> -a - ((1 + I*Sqrt[3])*v^(1/3))/2}}"
    );
    assert_eq!(
      interpret("Solve[(y + 1)^3 == c + 1, y]").unwrap(),
      "{{y -> -1 + (1 + c)^(1/3)}, {y -> -1 - ((1 - I*Sqrt[3])*(1 + c)^(1/3))/2}, {y -> -1 - ((1 + I*Sqrt[3])*(1 + c)^(1/3))/2}}"
    );
    assert_eq!(
      interpret("Solve[(1 + y)^3 == 2 c, y]").unwrap(),
      "{{y -> -1 + 2^(1/3)*c^(1/3)}, {y -> -1 - ((1 - I*Sqrt[3])*c^(1/3))/2^(2/3)}, {y -> -1 - ((1 + I*Sqrt[3])*c^(1/3))/2^(2/3)}}"
    );
    assert_eq!(
      interpret("Solve[v == (1 + u + y)^3, y]").unwrap(),
      "{{y -> -1 - u + v^(1/3)}, {y -> -1 - u - ((1 - I*Sqrt[3])*v^(1/3))/2}, {y -> -1 - u - ((1 + I*Sqrt[3])*v^(1/3))/2}}"
    );
  }

  // A system with a cubic in which one equation fixes an unknown: the value
  // is substituted and the rest solved (EstimatingConditionalExpectations).
  #[test]
  fn system_with_a_defined_unknown() {
    assert_eq!(
      interpret("Solve[{u == x, v == y^3}, {x, y}]").unwrap(),
      "{{x -> u, y -> v^(1/3)}, {x -> u, y -> -((-1)^(1/3)*v^(1/3))}, \
       {x -> u, y -> (-1)^(2/3)*v^(1/3)}}"
    );
    assert_eq!(
      interpret("Solve[{u == x, v == (1 + x + y)^3}, {x, y}]").unwrap(),
      "{{x -> u, y -> -1 - u + v^(1/3)}, {x -> u, y -> -1 - u - ((1 - I*Sqrt[3])*v^(1/3))/2}, \
       {x -> u, y -> -1 - u - ((1 + I*Sqrt[3])*v^(1/3))/2}}"
    );
  }

  // Every root of a battery of parametric cubics checks out numerically.
  #[test]
  fn roots_satisfy_the_cubic() {
    assert_eq!(
      interpret(
        "polys = {a z^3 + b z^2 + c z + d, z^3 - z^2 + c, 2 z^3 + c z^2 + 1, \
         z^3 - z^2 + a z - b/2, z^3 + a z^2 + b, z^3 + z^2 + z + c, \
         a z^3 + z + 1, z^3 + a z^2 + z + 1, z^3 + 3 z^2 + a, \
         z^3 + (a + 1) z + 1}; \
         vals = {a -> 1.3, b -> -0.7, c -> 2.1, d -> 0.4}; \
         Union[Table[Max[Abs[(poly /. vals) /. (Solve[poly == 0, z] /. vals)]] \
         < 10^-9, {poly, polys}]]"
      )
      .unwrap(),
      "{True}"
    );
  }

  // Many-digit coefficients keep wolframscript's root order: the cubic is
  // not re-solved through a rescaled copy of itself.
  #[test]
  fn root_order_with_many_digit_coefficients() {
    assert_eq!(
      interpret(
        "k = 6969103999999999/10^16; \
         r = Z /. Solve[Z^3 - Z^2 + (43/100 (1 + k (1 - Sqrt[T]))^2/T^2) Z - c == 0, Z]; \
         Round[Re[N[r /. {c -> 1/50, T -> 6/5}, 20]], 10^-6]"
      )
      .unwrap(),
      "{128867/200000, 76827/500000, 202011/1000000}"
    );
  }

  // Inexact coefficients: the exact system is solved and numericized.
  #[test]
  fn inexact_coefficients_are_rationalized() {
    let r = interpret_with_stdout(
      "sol = Solve[z^3 - z^2 + a z - 0.5 b == 0, z]; \
       {Length[sol], Max[Abs[(z^3 - z^2 + a z - 0.5 b /. {a -> 0.3, b -> 0.2}) \
         /. (sol /. {a -> 0.3, b -> 0.2})]] < 10^-9}",
    )
    .unwrap();
    assert_eq!(r.result, "{3, True}");
    assert!(r.warnings.iter().any(|w| w.starts_with("Solve::ratnz")));
  }
}

// A variable occurring once, inside a power of a linear expression, is
// isolated instead of expanding a polynomial with symbolic coefficients
// (which left these unevaluated).
mod solve_isolated_power {
  use super::*;

  #[test]
  fn shifted_cube() {
    assert_eq!(
      interpret("Solve[(1 + y)^3 == c, y]").unwrap(),
      "{{y -> -1 + c^(1/3)}, {y -> -1 - ((1 - I*Sqrt[3])*c^(1/3))/2}, \
       {y -> -1 - ((1 + I*Sqrt[3])*c^(1/3))/2}}"
    );
  }

  #[test]
  fn scaled_and_shifted_quartic() {
    assert_eq!(
      interpret(
        "sols = Solve[2 (y + 1/3)^4 + a == 0, y]; \
         {Length[sols], Simplify[(2 (y + 1/3)^4 + a) /. sols]}"
      )
      .unwrap(),
      "{4, {0, 0, 0, 0}}"
    );
    assert_eq!(
      interpret("Length[Solve[(-1 + (-1/2 + x)^2 + 2*(1/3 + y)^4)/3 == 0, y]]")
        .unwrap(),
      "4"
    );
  }
}

// A requested variable that no equation mentions is dropped before solving.
// svars is reported only when a solution leaves it free: an inconsistent
// system has none, and NSolve said nothing either way but answered {}.
mod solve_unused_variable {
  use super::*;

  #[test]
  fn nsolve_ignores_an_absent_variable() {
    assert_eq!(interpret("NSolve[x == 1, {x, y}]").unwrap(), "{{x -> 1.}}");
    let r = interpret_with_stdout(
      "NSolve[{-0.1 == 1.*^-6 u, 0 == 1.*^-6 - 1.*^-6 u}, {t, u}]",
    )
    .unwrap();
    assert_eq!(r.result, "{}");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }

  #[test]
  fn inconsistent_system_reports_nothing() {
    let r = interpret_with_stdout("Solve[{x == 1, x == 2}, {x, y}]").unwrap();
    assert_eq!(r.result, "{}");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }
}

// Equations in exponentials of the variable.
mod solve_exponentials {
  use super::*;

  // A polynomial in one exponential is solved for it, each root giving
  // its own family; the families are listed in canonical order.
  #[test]
  fn polynomial_in_an_exponential() {
    assert_eq!(
      interpret("Solve[E^(5 b) + E^(10 b) == 2, b]").unwrap(),
      "{{b -> ConditionalExpression[(2*I)/5*Pi*C[1], Element[C[1], Integers]]}, \
       {b -> ConditionalExpression[(I*Pi + (2*I)*Pi*C[1] + Log[2])/5, \
       Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[E^b - 3 E^(-b) == 2, b]").unwrap(),
      "{{b -> ConditionalExpression[I*Pi + (2*I)*Pi*C[1], Element[C[1], Integers]]}, \
       {b -> ConditionalExpression[(2*I)*Pi*C[1] + Log[3], Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[E^(2 b) - 2 E^b + 1 == 0, b]").unwrap(),
      "{{b -> ConditionalExpression[(2*I)*Pi*C[1], Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[E^(3 b) - 6 E^(2 b) + 11 E^b == 6, b]").unwrap(),
      "{{b -> ConditionalExpression[(2*I)*Pi*C[1], Element[C[1], Integers]]}, \
       {b -> ConditionalExpression[(2*I)*Pi*C[1] + Log[2], Element[C[1], Integers]]}, \
       {b -> ConditionalExpression[(2*I)*Pi*C[1] + Log[3], Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[E^(b/2) + E^b == 6, b]").unwrap(),
      "{{b -> ConditionalExpression[2*((2*I)*Pi*C[1] + Log[2]), Element[C[1], Integers]]}, \
       {b -> ConditionalExpression[2*(I*Pi + (2*I)*Pi*C[1] + Log[3]), \
       Element[C[1], Integers]]}}"
    );
  }

  // Integer bases are powers of one smallest root.
  #[test]
  fn polynomial_in_a_common_integer_base() {
    assert_eq!(
      interpret("Solve[2^b + 4^b == 6, b]").unwrap(),
      "{{b -> ConditionalExpression[1 + ((2*I)*Pi*C[1])/Log[2], Element[C[1], Integers]]}, \
       {b -> ConditionalExpression[((2*I)*Pi*C[1])/Log[2] + (I*Pi + Log[3])/Log[2], \
       Element[C[1], Integers]]}}"
    );
    assert_eq!(
      interpret("Solve[4^x - 2^(x + 1) == 3, x, Reals]").unwrap(),
      "{{x -> Log[3]/Log[2]}}"
    );
    assert_eq!(
      interpret("Solve[8^x + 2^x == 10, x, Reals]").unwrap(),
      "{{x -> 1}}"
    );
  }

  // Over the reals an exponential family keeps its real member only.
  #[test]
  fn real_member_of_an_exponential_family() {
    assert_eq!(
      interpret("Solve[E^(5 b) == 2, b, Reals]").unwrap(),
      "{{b -> Log[2]/5}}"
    );
    assert_eq!(
      interpret("Solve[E^(2 b) - 3 E^b + 2 == 0, b, Reals]").unwrap(),
      "{{b -> 0}, {b -> Log[2]}}"
    );
    assert_eq!(interpret("Solve[E^b == -1, b, Reals]").unwrap(), "{}");
    assert_eq!(
      interpret("Solve[Sin[x] == 0, x, Reals]").unwrap(),
      "{{x -> ConditionalExpression[2*Pi*C[1], Element[C[1], Integers]]}, \
       {x -> ConditionalExpression[Pi + 2*Pi*C[1], Element[C[1], Integers]]}}"
    );
  }

  // The real roots of a degree-7 polynomial in E^(5 b) stay Root objects
  // (ComparingRegressionModelsWithAndWithoutDataTransformation).
  #[test]
  fn root_valued_exponential() {
    assert_eq!(
      interpret(
        "Solve[50 E^(5 b) + 500 E^(10 b) + 900 E^(15 b) + 2000 E^(20 b) == \
         5 E^(10 b) + 10 E^(20 b) + 15 E^(30 b) + 20 E^(40 b), b, Reals]"
      )
      .unwrap(),
      "{{b -> Log[Root[-10 - 99*#1 - 180*#1^2 - 398*#1^3 + 3*#1^5 + 4*#1^7 & , 3, 0]]/5}}"
    );
    assert_eq!(
      interpret("Solve[b == Root[#^5 - # - 1 &, 1], b]").unwrap(),
      "{{b -> Root[-1 - #1 + #1^5 & , 1, 0]}}"
    );
  }

  // An unsolvable equation over a domain stays the three-argument call.
  #[test]
  fn unsolved_keeps_its_domain() {
    assert_eq!(
      interpret("Quiet[Solve[2^x + Sin[x] == 5, x, Reals]]").unwrap(),
      "Solve[2^x + Sin[x] == 5, x, Reals]"
    );
  }

  // Over the reals an exponential polynomial's roots are isolated: exact
  // where a small rational is one, `Root[{f, x0}]` otherwise, with `N` the
  // correctly rounded root.
  #[test]
  fn exponential_polynomial_real_roots() {
    clear_state();
    assert_eq!(
      interpret(
        "{Solve[2^x + 3^x == 5, x, Reals], Solve[2^x + 3^x == 10, x, Reals], \
         Solve[3^x + 5^x == 8 x, x, Reals], Solve[E^x + 2^x == 0, x, Reals], \
         N[t /. Solve[2/2^t + 2/3^t == 1, t, Reals]]}"
      )
      .unwrap(),
      "{{{x -> 1}}, {{x -> Root[{-10 + 2^#1 + 3^#1 & , 1.7292555589818597}]}}, \
       {{x -> 1}, {x -> Root[{3^#1 + 5^#1 - 8*#1 & , 0.4874846052754014}]}}, \
       {}, {1.605524844424328}}"
    );
  }

  // Over the reals a non-real Lambert solution is dropped and no `ifun` is
  // reported.
  #[test]
  fn reals_drop_complex_product_log() {
    clear_state();
    let r = interpret_with_stdout(
      "{Solve[x^2 E^x == 1, x, Reals], Solve[x E^x == -1, x, Reals], \
       Solve[x E^x == -1/4, x, Reals]}",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "{{{x -> 2*ProductLog[1/2]}}, {}, \
       {{x -> ProductLog[-1/4]}, {x -> ProductLog[-1, -1/4]}}}"
    );
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }

  // Root[{f, x0}] stands for the root of f near x0; a pattern is left
  // alone, and anything else is not a root specification.
  #[test]
  fn transcendental_root_objects() {
    clear_state();
    assert_eq!(
      interpret(
        "{N[Root[{Cos[#] - # &, 0.7390851332151607}]], \
         MatchQ[Root[{Cos[#] - # &, 0.7390851332151607}], Root[_]], Root[x_]}"
      )
      .unwrap(),
      "{0.7390851332151607, True, Root[x_]}"
    );
    let r =
      interpret_with_stdout("Root[{Cos[#] - # &, 0.74}]; Root[x]").unwrap();
    assert_eq!(
      r.warnings,
      vec![
        "Root::invrt: 0.7400000000000000 is not equal to a root of Cos[#1] - #1 & .",
        "Root::trsp: Nonpolynomial root specification x is not a list with two elements."
      ]
    );
  }

  // `a b^t == c d^t` was read as a degree-0 polynomial with constant 0, so
  // every t was reported a solution ({{}}); the powers now combine.
  #[test]
  fn two_exponentials() {
    assert_eq!(
      interpret("Solve[a b^t == c d^t, t]").unwrap(),
      "{{t -> -(Log[a/c]/(Log[b] - Log[d]))}}"
    );
    assert_eq!(
      interpret("Solve[a b^t - c d^t == 0, t]").unwrap(),
      "{{t -> -(Log[a/c]/(Log[b] - Log[d]))}}"
    );
    assert_eq!(
      interpret("Solve[2 b^t == 3 d^t, t]").unwrap(),
      "{{t -> Log[3/2]/(Log[b] - Log[d])}}"
    );
    assert_eq!(
      interpret("Solve[b^t == c d^t, t]").unwrap(),
      "{{t -> -(Log[c^(-1)]/(Log[b] - Log[d]))}}"
    );
    assert_eq!(
      interpret(
        "Abs[Re[t /. First[Solve[560000*1.12^t == 865000*0.95^t, t]] \
         /. C[1] -> 0] - 2.641158392150406] < 10^-12"
      )
      .unwrap(),
      "True"
    );
  }

  // Lambert W for a base other than E (it used to give ComplexInfinity).
  #[test]
  fn lambert_with_any_base() {
    let r = interpret_with_stdout("Solve[x 2^x == 3, x]").unwrap();
    assert_eq!(r.result, "{{x -> ProductLog[3*Log[2]]/Log[2]}}");
  }
}

// Reduce reads a chained equality as the conjunction it stands for, as
// Solve does; it stayed unevaluated (FairEquitableCompensationArrangements).
mod reduce_chained_equality {
  use super::*;

  #[test]
  fn chain_of_three() {
    assert_eq!(
      interpret("Reduce[{3 - b - c == 6 b/5 == 2 c}]").unwrap(),
      "c == 9/14 && b == 15/14"
    );
  }

  // Unnamed variables: conjuncts sharing variables group in order of first
  // appearance, each group in reverse canonical order.
  #[test]
  fn default_variable_order() {
    assert_eq!(interpret("Reduce[x + y == 1]").unwrap(), "x == 1 - y");
    assert_eq!(
      interpret("Reduce[{a + b == 2, a - b == 0, c == 1}]").unwrap(),
      "b == 1 && a == 1 && c == 1"
    );
    assert_eq!(
      interpret("Reduce[{z == 2, x + y == 1}]").unwrap(),
      "z == 2 && x == 1 - y"
    );
    assert_eq!(
      interpret("Reduce[{x + y + z == 1, x - y == 0, z == 2 x}]").unwrap(),
      "z == 1/2 && y == 1/4 && x == 1/4"
    );
  }
}

// A conjunction of a disjunction of inequalities and further bounds is
// intersected branch by branch instead of being returned as written.
mod reduce_disjunction_with_bounds {
  use super::*;

  #[test]
  fn lower_bound_clips_a_branch() {
    assert_eq!(
      interpret("Reduce[(x <= -1 || x >= 2) && x >= -4, x]").unwrap(),
      "Inequality[-4, LessEqual, x, LessEqual, -1] || x >= 2"
    );
  }

  #[test]
  fn bounds_drop_a_branch() {
    assert_eq!(
      interpret("Reduce[(x <= -1 || x >= 2) && x >= 3, x]").unwrap(),
      "x >= 3"
    );
    assert_eq!(
      interpret("Reduce[(x <= -1 || x >= 2) && x >= 0 && x <= 1, x]").unwrap(),
      "False"
    );
  }

  #[test]
  fn nested_reduce_results_combine() {
    assert_eq!(
      interpret("Reduce[And[Reduce[(x - 2) (x + 1) >= 0, x], x + 4 >= 0], x]")
        .unwrap(),
      "Inequality[-4, LessEqual, x, LessEqual, -1] || x >= 2"
    );
  }
}

// `Element[{x, y}, region]` for a basic geometric region is the system of
// equations and inequalities describing it; Solve/NSolve used to stay
// unevaluated on it.
mod solve_region_membership {
  use super::*;

  #[test]
  fn segments_rays_and_lines() {
    for (input, expected) in [
      (
        "Solve[Element[{x, y}, Line[{{1, 0}, {0, 1}}]] && \
         Element[{x, y}, HalfLine[{0, 0}, {1, 1}]], {x, y}]",
        "{{x -> 1/2, y -> 1/2}}",
      ),
      (
        "Solve[Element[{x, y}, Line[{{1, 0}, {0, 1}}]] && \
         Element[{x, y}, HalfLine[{0, 0}, {-1, -1}]], {x, y}]",
        "{}",
      ),
      (
        "Solve[Element[{x, y}, InfiniteLine[{{0, 0}, {1, 2}}]] && x + y == 3, \
         {x, y}]",
        "{{x -> 1, y -> 2}}",
      ),
      (
        "NSolve[Element[{x, y}, Line[{{0, 0}, {2, 0}, {2, 2}}]] && x == 2 y, \
         {x, y}]",
        "{{x -> 2., y -> 1.}, {x -> 0., y -> 0.}}",
      ),
      (
        "Solve[Element[{x, y, z}, InfiniteLine[{0, 0, 0}, {1, 1, 1}]] && \
         x + y + z == 3, {x, y, z}]",
        "{{x -> 1, y -> 1, z -> 1}}",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn circles() {
    assert_eq!(
      interpret("Solve[Element[{x, y}, Circle[{0, 0}, 2]] && y == 0, {x, y}]")
        .unwrap(),
      "{{x -> -2, y -> 0}, {x -> 2, y -> 0}}"
    );
  }
}

// A disjunction, also one inside a conjunction, is solved branch by branch
// (it was reported as Solve::naqs).
mod solve_disjunction {
  use super::*;

  #[test]
  fn branches_are_united() {
    assert_eq!(
      interpret("Solve[x == 1 || x == 2, x]").unwrap(),
      "{{x -> 1}, {x -> 2}}"
    );
    assert_eq!(
      interpret("Solve[x^2 == 1 || x == 5, x]").unwrap(),
      "{{x -> -1}, {x -> 1}, {x -> 5}}"
    );
    assert_eq!(
      interpret("Solve[(x == -1 || x == 2) && 1 + x != 0, x]").unwrap(),
      "{{x -> 2}}"
    );
  }

  // An equation list is a conjunction, so a conjunction wrapped in a list
  // (`Solve[{a && (b || c)}, …]`) is solved like the bare one; it used to
  // stay unevaluated.
  #[test]
  fn conjunction_inside_an_equation_list() {
    assert_eq!(
      interpret("Solve[{x + y == 1 && (x == 0 || y == 0)}, {x, y}]").unwrap(),
      "{{x -> 0, y -> 1}, {x -> 1, y -> 0}}"
    );
    assert_eq!(
      interpret("Solve[{x^2 == 1 && x > 0, y == x}, {x, y}]").unwrap(),
      "{{x -> 1, y -> 1}}"
    );
  }

  // An equation between two lists inside a disjunction is the conjunction
  // of its components; the branches used to be dropped (Solve::svars).
  #[test]
  fn list_equations_inside_branches() {
    assert_eq!(
      interpret(
        "Solve[x + y + z == 6 && ({x, y} == {1, 2} || {y, z} == {1, 1}), \
         {x, y, z}]"
      )
      .unwrap(),
      "{{x -> 1, y -> 2, z -> 3}, {x -> 4, y -> 1, z -> 1}}"
    );
  }

  // Linear branches keep their order — a written disjunction its own, one
  // inside a conjunction `LogicalExpand`'s — while a polynomial disjunction
  // is sorted.
  #[test]
  fn linear_branches_keep_their_order() {
    for (input, expected) in [
      ("Solve[x == 2 || x == 1, x]", "{{x -> 2}, {x -> 1}}"),
      (
        "Solve[(y == 3 && x == 2) || (y == 1 && x == 1), {x, y}]",
        "{{x -> 2, y -> 3}, {x -> 1, y -> 1}}",
      ),
      (
        "Solve[x + y == 3 && (x == 2 || x == 1), {x, y}]",
        "{{x -> 1, y -> 2}, {x -> 2, y -> 1}}",
      ),
      (
        "Solve[x + y == 3 && (x - y == 7 || x - y == 1), {x, y}]",
        "{{x -> 2, y -> 1}, {x -> 5, y -> -2}}",
      ),
      (
        "Solve[8 w + 2 x + y + 4 z == 0 && ((-x - y == 1 && w == 0 && z == 0) || (-x - z == 1 && w == 0 && y == 0) || (-w - x == 1 && y == 0 && z == 0)), {x, y, z, w}]",
        "{{x -> 1, y -> -2, z -> 0, w -> 0}, {x -> -2, y -> 0, z -> 1, w -> 0}, {x -> -4/3, y -> 0, z -> 0, w -> 1/3}}",
      ),
      (
        "Solve[x == 5 || x^2 == 1, x]",
        "{{x -> -1}, {x -> 1}, {x -> 5}}",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn svars_reported_once() {
    let r = interpret_with_stdout("Solve[i == 1 || j == 30, {i, j}]").unwrap();
    assert_eq!(r.result, "{{i -> 1}, {j -> 30}}");
    assert_eq!(r.warnings.len(), 1, "{:?}", r.warnings);
  }

  /// Regression: a `SparseArray` constraint matrix left LinearProgramming
  /// unevaluated.
  #[test]
  fn linear_programming_accepts_a_sparse_matrix() {
    assert_eq!(
      interpret("LinearProgramming[{1, 1}, SparseArray[{{1, 2}, {3, 1}}], {{4, 1}, {6, 1}}]")
        .unwrap(),
      "{8/5, 6/5}"
    );
  }

  /// `DualLinearProgramming` gives the primal solution and the duals of the
  /// constraints (sign by relation) and of the lower and upper bounds.
  #[test]
  fn dual_linear_programming() {
    assert_eq!(
      interpret(
        "{DualLinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}], \
         DualLinearProgramming[{1, 2}, {{1, 1}, {1, -1}}, {{2, 0}, {1, -1}}], \
         DualLinearProgramming[{-1, -1}, {{1, 2}}, {{4, -1}}, {{0, 3}, {0, 3}}], \
         DualLinearProgramming[{1, 1}, {{1, -1}, {1, 1}}, {0, 2}, {-Infinity, 0}], \
         DualLinearProgramming[{2, 3}, SparseArray[{{1, 1}}], {1}, {{1/2, 1}, {0, Infinity}}]}"
      )
      .unwrap(),
      "{{{1, 1}, {2/5, 1/5}, {0, 0}, {0, 0}}, {{3/2, 1/2}, {3/2, -1/2}, {0, 0}, {0, 0}}, \
       {{3, 1/2}, {-1/2}, {0, 0}, {1/2, 0}}, {{1, 1}, {0, 1}, {0, 0}, {0, 0}}, \
       {{1, 0}, {2}, {0, 1}, {0, 0}}}"
    );
    let r = interpret_with_stdout(
      "DualLinearProgramming[{1, 1}, {{1, 2}, {3, 1}}, {3, 4}, \
       Method -> \"InteriorPoint\"]",
    )
    .unwrap();
    assert_eq!(r.result, "{{1., 1.}, {0.4, 0.2}, {0., 0.}, {0., 0.}}");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.starts_with("DualLinearProgramming::lpipp"))
    );
  }

  /// `LinearOptimization` in matrix form solves the same problem as
  /// `LinearProgramming` over free variables.
  #[test]
  fn linear_optimization_matrix_forms() {
    assert_eq!(
      interpret("LinearOptimization[{1, 1}, {{{1, 2}, {3, 1}}, {-4, -6}}]")
        .unwrap(),
      "{8/5, 6/5}"
    );
    assert_eq!(
      interpret("LinearOptimization[{1, 1}, {{{1, 2}, {3, 1}}, {-4, -6}}, {{{1, -1}}, {0}}]")
        .unwrap(),
      "{3/2, 3/2}"
    );
  }

  /// Inexact input is solved in machine precision and answered in machine
  /// reals (exact pivoting of machine reals used to take minutes on
  /// a hundred-variable problem).
  #[test]
  fn linear_programming_with_machine_reals() {
    assert_eq!(
      interpret("LinearProgramming[{1., 1.}, {{1, 2}, {3, 1}}, {{4, 1}, {6, 0}}, {{0, 10}, {0, 10}}]")
        .unwrap(),
      "{1.6, 1.2}"
    );
  }
}

// Systems with the unknowns in denominators are solved through the
// numerators, without the points where a denominator vanishes; inexact ones
// rationalize, solve exactly and numericize. Demonstration
// LeastSquaresEstimationOfAnEllipse's normal equations hung for minutes.
mod rational_equation_systems {
  use super::*;

  #[test]
  fn exact_and_inexact() {
    assert_eq!(
      interpret(
        "{Solve[{-19/a^5 + 31/a^3 - 8/(a^3*b^2) == 0, -8/b^5 + 18/b^3 - 8/(a^2*b^3) == 0}, {a, b}], \
          Solve[{1/x + y == 2, x - y == 0}, {x, y}]}"
      )
      .unwrap(),
      "{{{a -> -Sqrt[11/13], b -> -2*Sqrt[11/47]}, {a -> -Sqrt[11/13], b -> 2*Sqrt[11/47]}, \
       {a -> Sqrt[11/13], b -> -2*Sqrt[11/47]}, {a -> Sqrt[11/13], b -> 2*Sqrt[11/47]}}, \
       {{x -> 1, y -> 1}}}"
    );
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "Round[10^8 ({a, b} /. Solve[{-19.461854333350573/a^5 + 31.792576924839167/a^3 - \
         8.832059556488895/(a^3*b^2) == 0, -8.535004297291929/b^5 + 18.889248979048332/b^3 - \
         8.832059556488895/(a^2*b^3) == 0}, {a, b}])]"
      )
      .unwrap(),
      "{{-91811060, -100732041}, {-91811060, 100732041}, {91811060, -100732041}, {91811060, 100732041}}"
    );
    assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
  }

  // An exact algebraic difference that cancels to 0 in machine arithmetic
  // only to rounding noise is equal to 0, judged against its terms.
  #[test]
  fn equal_of_a_canceling_radical_expression() {
    assert_eq!(
      interpret(
        "a0 = -1/3*Sqrt[459166902557462217177787456152124786724708855/60525454535147937288340513937925780045854903]; \
         b0 = -1/16644801528365193838479693525982456362489722172097894284*Sqrt[281120495811090581500403314531678958786552526625631649534322881595968276998634709369166425259547288011517806894]; \
         e = -235556515/(12103498*a^5) + 639760563/(20122954*a^3) - 195767705/(22165578*a^3*b^2) /. {a -> a0, b -> b0}; \
         {e == 0, Sqrt[2] + Sqrt[3] == Sqrt[5 + 2 Sqrt[6]], Sqrt[2] == 1414213562373095/10^15}"
      )
      .unwrap(),
      "{True, True, False}"
    );
  }

  // A resultant with repeated factors still yields every point (NSolve).
  #[test]
  fn nsolve_with_repeated_eliminant_roots() {
    assert_eq!(
      interpret(
        "{Length[NSolve[{1 + x + x^3 - 3 x y^2, y + 3 x^2 y - y^3} == 0, {x, y}]], \
          Round[10^6 Sort[Cases[{x, y} /. NSolve[{x^2 y^2 - 2 x^2 - y^2 == 0, \
            x^2 y^2 - x^2 - 3 y^2 == 0}, {x, y}], {_, b_} /; b != 0]]]}"
      )
      .unwrap(),
      "{9, {{-2236068, -1581139}, {-2236068, 1581139}, {2236068, -1581139}, {2236068, 1581139}}}"
    );
  }
}

// NMinimize of a sum of distances in three variables (the Fermat point of
// a tetrahedron) answers numerically: the exact Minimize refinement, which
// squared radicals into gigabytes, is skipped for multivariate radicals
// (Demonstration TetrahedronCenters).
mod nminimize_radical_objective {
  use super::*;

  #[test]
  fn fermat_point_of_a_tetrahedron() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "pts = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}; \
         Round[10^5 Flatten[{#[[1]], {a, b, c} /. #[[2]]} &[NMinimize[Total[(EuclideanDistance[{a, b, c}, #] &) /@ pts], {a, b, c}]]]]"
      )
      .unwrap(),
      "{288675, 16667, 16667, 16667}"
    );
    assert!(start.elapsed().as_secs() < 20, "took {:?}", start.elapsed());
  }
}

// A larger FindRoot system is solved with compiled equations and their
// exact (forward-mode) gradients instead of a symbolic Jacobian
// (Demonstration OperationOfADepropanizer: 47 s -> 7 s).
mod find_root_compiled_system {
  use super::*;

  #[test]
  fn twelve_coupled_equations() {
    assert_eq!(
      interpret(
        "sol = FindRoot[Table[x[i] - Cos[x[Mod[i, 12] + 1]]/2 - Exp[-x[i]^2]/3 - i/10 == 0, {i, 12}], \
         Table[{x[i], 0}, {i, 12}]]; Round[10^8 (Table[x[i], {i, 12}] /. sol)]"
      )
      .unwrap(),
      "{67919779, 74056033, 80114767, 86135178, 92072908, 98138622, 103758045, 110628414, \
       114119615, 126492200, 116445629, 161369703}"
    );
  }
}

mod solve_symbolic_root_forms {
  use super::*;

  // A polynomial with symbolic coefficients that factors is solved factor
  // by factor; linear roots come over one denominator.
  #[test]
  fn factored_and_linear_roots() {
    assert_eq!(
      interpret("Solve[(x - b) (x - a) == 0, x]").unwrap(),
      "{{x -> a}, {x -> b}}"
    );
    assert_eq!(
      interpret("Solve[p x^2 - x + 1 - p == 0, x]").unwrap(),
      "{{x -> 1}, {x -> (1 - p)/p}}"
    );
    assert_eq!(
      interpret("Solve[x^3 - (1 + a) x^2 + a x == 0, x]").unwrap(),
      "{{x -> 0}, {x -> 1}, {x -> a}}"
    );
    assert_eq!(
      interpret("Solve[x == a + 1/b, x]").unwrap(),
      "{{x -> (1 + a*b)/b}}"
    );
  }

  // Roots of monomials take their whole powers out, a negative radicand
  // under a square root giving I.
  #[test]
  fn monomial_roots_split() {
    assert_eq!(
      interpret("Solve[x^2 + a^2 b == 0, x]").unwrap(),
      "{{x -> -I*a*Sqrt[b]}, {x -> I*a*Sqrt[b]}}"
    );
    assert_eq!(
      interpret("Solve[x^2 == a/b, x]").unwrap(),
      "{{x -> -(Sqrt[a]/Sqrt[b])}, {x -> Sqrt[a]/Sqrt[b]}}"
    );
    assert_eq!(
      interpret("Solve[x^4 - a^4 == 0, x]").unwrap(),
      "{{x -> -a}, {x -> -I*a}, {x -> I*a}, {x -> a}}"
    );
    assert_eq!(
      interpret("Solve[x^3 == a^3 b, x]").unwrap(),
      "{{x -> a*b^(1/3)}, {x -> -((-1)^(1/3)*a*b^(1/3))}, {x -> (-1)^(2/3)*a*b^(1/3)}}"
    );
  }

  // The relation symbols of an Inequality are no unknowns.
  #[test]
  fn inequality_relations_are_not_variables() {
    assert_eq!(
      interpret(
        "NSolve[{50.*Sin[x] == 48.31*Sin[0.08726646259971638 - 1.*x], Inequality[0, LessEqual, x, Less, Pi]}]"
      )
      .unwrap(),
      "{{x -> 0.04288267713792277}}"
    );
  }
}

mod together_negated_and_shared_factors {
  use super::*;

  // A denominator factor that is another negated is the same factor, and a
  // common polynomial factor in several variables cancels.
  #[test]
  fn combines_and_cancels() {
    assert_eq!(
      interpret("Together[a/(-1 + y) + 1/(1 - y)]").unwrap(),
      "(-1 + a)/(-1 + y)"
    );
    assert_eq!(
      interpret("Together[1/(1 - x)^2 + 1/(x - 1)]").unwrap(),
      "x/(-1 + x)^2"
    );
    assert_eq!(
      interpret("Together[1/(a - b) + 1/(b - a) + c]").unwrap(),
      "c"
    );
    assert_eq!(
      interpret("Together[x/(x^2 - y^2) - y/(x^2 - y^2)]").unwrap(),
      "(x + y)^(-1)"
    );
  }
}

mod expand_keeps_symbolic_power_bases {
  use super::*;

  // A power with a non-integer exponent is not multiplied out.
  #[test]
  fn bases_stay() {
    assert_eq!(
      interpret("Expand[c + ((1 - p)/p)^n d]").unwrap(),
      "c + d*((1 - p)/p)^n"
    );
    assert_eq!(interpret("Expand[(a (b + c))^n]").unwrap(), "(a*(b + c))^n");
    assert_eq!(
      interpret("Expand[Sqrt[a (b + c)]]").unwrap(),
      "Sqrt[a*(b + c)]"
    );
  }
}

mod rsolve_symbolic_constant_coefficients {
  use super::*;

  // Roots in Roots' order, repeated roots times powers of n, and boundary
  // values at a symbolic index.
  #[test]
  fn general_and_boundary_value_solutions() {
    assert_eq!(
      interpret("RSolve[p a[n + 2] - a[n + 1] + (1 - p) a[n] == 0, a[n], n]")
        .unwrap(),
      "{{a[n] -> ((1 - p)/p)^n*C[1] + C[2]}}"
    );
    assert_eq!(
      interpret("RSolve[a[n + 2] == (q + s) a[n + 1] - q s a[n], a[n], n]")
        .unwrap(),
      "{{a[n] -> s^n*C[1] + q^n*C[2]}}"
    );
    assert_eq!(
      interpret("RSolve[a[n + 2] == 2 c a[n + 1] - c^2 a[n], a[n], n]")
        .unwrap(),
      "{{a[n] -> c^n*C[1] + c^n*n*C[2]}}"
    );
    assert_eq!(
      interpret(
        "RSolve[{f[0] == 0, f[n] == 1, f[k] == (1 - p) f[k - 1] + p f[k + 1]}, f[k], k]"
      )
      .unwrap(),
      "{{f[k] -> (-1 + ((1 - p)/p)^k)/(-1 + ((1 - p)/p)^n)}}"
    );
  }

  // A constant inhomogeneity: A n^m with m the multiplicity of the root 1.
  #[test]
  fn constant_inhomogeneity() {
    assert_eq!(
      interpret("RSolve[a[n + 1] == q a[n] + c, a[n], n]").unwrap(),
      "{{a[n] -> (c*q^n*(1 - q^(-n)))/(-1 + q) + q^(-1 + n)*C[1]}}"
    );
    assert_eq!(
      interpret("RSolve[a[n + 2] == 3 a[n + 1] - 2 a[n] + c, a[n], n]")
        .unwrap(),
      "{{a[n] -> -(c*n) + C[1] + 2^n*C[2]}}"
    );
    assert_eq!(
      interpret("RSolve[a[n + 2] == 2 a[n + 1] - a[n] + c, a[n], n]").unwrap(),
      "{{a[n] -> (c*n^2)/2 + C[1] + n*C[2]}}"
    );
    assert_eq!(
      interpret(
        "RSolve[a[n + 3] == 3 a[n + 2] - 3 a[n + 1] + a[n] + c, a[n], n]"
      )
      .unwrap(),
      "{{a[n] -> (c*n^3)/6 + C[1] + n*C[2] + n^2*C[3]}}"
    );
    assert_eq!(
      interpret(
        "RSolve[{a[n + 2] == 2 a[n + 1] - a[n] + c, a[0] == 0, a[1] == 1}, a[n], n]"
      )
      .unwrap(),
      "{{a[n] -> (2*n - c*n + c*n^2)/2}}"
    );
  }

  // The combined boundary-value solution keeps its denominator factored.
  #[test]
  fn boundary_values_with_inhomogeneity() {
    assert_eq!(
      interpret(
        "RSolve[{g[0] == 0, g[n] == 0, g[k] == (1 - p) (1 + g[k - 1]) + p (1 + g[k + 1])}, g[k], k]"
      )
      .unwrap(),
      "{{g[k] -> -((-k + n - n*((1 - p)/p)^k + k*((1 - p)/p)^n)/((-1 + ((1 - p)/p)^n)*(-1 + 2*p)))}}"
    );
  }
}

mod solve_inequality_constraints {
  use super::*;

  // A polynomial system whose equations factor is solved branch by branch;
  // an inconsistent branch (Gröbner basis {1}) contributes nothing.
  #[test]
  fn polynomial_system_split_on_factors() {
    assert_eq!(
      interpret(
        "q = (-3 + 8 v1^2 - 5 v1^4 - 10 v1 v2 + 4 v1^3 v2 - 5 v1^2 v2^2 + 4 v1 v2^3 - \
         5 v1^2 v3^2 + 4 v1 v2 v3^2)/3; \
         Solve[{(v1 - v2) (v1 + v2) (-4 + v1^2 + v2^2 + v3^2) == 0, q == 0, \
           v1^2 + v2^2 + v3^2 == 1}, {v1, v2, v3}]"
      )
      .unwrap(),
      "{{v1 -> -I, v2 -> -I, v3 -> -Sqrt[3]}, {v1 -> -I, v2 -> -I, v3 -> Sqrt[3]}, \
       {v1 -> I, v2 -> I, v3 -> -Sqrt[3]}, {v1 -> I, v2 -> I, v3 -> Sqrt[3]}, \
       {v1 -> -(1/Sqrt[3]), v2 -> 1/Sqrt[3], v3 -> -(1/Sqrt[3])}, \
       {v1 -> -(1/Sqrt[3]), v2 -> 1/Sqrt[3], v3 -> 1/Sqrt[3]}, \
       {v1 -> 1/Sqrt[3], v2 -> -(1/Sqrt[3]), v3 -> -(1/Sqrt[3])}, \
       {v1 -> 1/Sqrt[3], v2 -> -(1/Sqrt[3]), v3 -> 1/Sqrt[3]}}"
    );
    assert_eq!(
      interpret("Solve[{x^2 + y^2 == 4, x^2 + y^2 == 1}, {x, y}]").unwrap(),
      "{}"
    );
  }

  // Inequality[…] (a mixed chained comparison) restricts the solutions.
  #[test]
  fn mixed_chained_comparison() {
    assert_eq!(
      interpret("Solve[{x^2 == 2, Inequality[0, Less, x, LessEqual, 3]}, x]")
        .unwrap(),
      "{{x -> Sqrt[2]}}"
    );
    assert_eq!(
      interpret("Solve[x^3 == x && Inequality[-1, Less, x, LessEqual, 1], x]")
        .unwrap(),
      "{{x -> 0}, {x -> 1}}"
    );
    assert_eq!(
      interpret("NSolve[x^2 == 2 && Inequality[0, Less, x, LessEqual, 3], x]")
        .unwrap(),
      "{{x -> 1.4142135623730951}}"
    );
  }
}

mod nminimize_non_numeric_objective {

  // An objective that is never a number is NMinimize::nnum and the call
  // stays unevaluated (wolframscript reports it at a random probe point).
  #[test]
  fn nnum_message_and_unevaluated() {
    let out =
      woxi::interpret_with_stdout("NMaximize[{f[r], 0 < r < 1}, r]").unwrap();
    assert_eq!(out.result, "NMaximize[{f[r], 0 < r < 1}, r]");
    assert!(
      out
        .warnings
        .iter()
        .any(|w| w.starts_with("NMaximize::nnum")),
      "{:?}",
      out.warnings
    );
  }
}

mod parametric_quadratic_optimization {
  use super::*;

  #[test]
  fn numeric_leading_coefficient() {
    assert_eq!(
      interpret("Maximize[-x^2 + b x, x]").unwrap(),
      "{b^2/4, {x -> b/2}}"
    );
    assert_eq!(
      interpret("Minimize[(x - p)^2 + q, x]").unwrap(),
      "{q, {x -> p}}"
    );
  }

  #[test]
  fn constraint_fixes_the_sign() {
    assert_eq!(
      interpret("ToString[Maximize[{a x^2 + b x, a < -1}, x], InputForm]")
        .unwrap(),
      "{Piecewise[{{-1/4*b^2/a, a < -1}}, -Infinity], \
       {x -> Piecewise[{{-1/2*b/a, a < -1}}, Indeterminate]}}"
    );
    assert_eq!(
      interpret("ToString[Minimize[{a x^2 + b x + c, a > 0}, x], InputForm]")
        .unwrap(),
      "{Piecewise[{{(-b^2 + 4*a*c)/(4*a), a > 0}}, Infinity], \
       {x -> Piecewise[{{-1/2*b/a, a > 0}}, Indeterminate]}}"
    );
    assert_eq!(
      interpret("ToString[Maximize[{-x^2 + b x, b > 0}, x], InputForm]")
        .unwrap(),
      "{Piecewise[{{b^2/4, b > 0}}, -Infinity], \
       {x -> Piecewise[{{b/2, b > 0}}, Indeterminate]}}"
    );
  }

  #[test]
  fn coefficients_with_other_variables() {
    assert_eq!(
      interpret(
        "ToString[Maximize[{a + b x + c x^2 + d y + e x y + f y^2, c < 0}, x], \
         InputForm]"
      )
      .unwrap(),
      "{Piecewise[{{(-b^2 + 4*a*c + 4*c*d*y - 2*b*e*y - e^2*y^2 + 4*c*f*y^2)/(4*c), \
       c < 0}}, -Infinity], {x -> Piecewise[{{(-b - e*y)/(2*c), c < 0}}, \
       Indeterminate]}}"
    );
  }
}

mod linear_programming_none_bounds {
  use super::*;

  // A bound specification of None leaves every variable unbounded.
  #[test]
  fn none_frees_every_variable() {
    assert_eq!(
      interpret(
        "LinearProgramming[{0, 0, -1}, {{-1, -1, -1}, {1, -1, -1}, {0, 1, -1}}, \
         {-1, -1, -1}, None]"
      )
      .unwrap(),
      "{0, 0, 1}"
    );
    assert_eq!(
      interpret("LinearProgramming[{1, -1}, {{1, 1}}, {1}, None]").unwrap(),
      "{Indeterminate, Indeterminate}"
    );
  }
}

mod reduce_parameters_in_equations {
  use super::*;

  #[test]
  fn a_parameter_is_no_unknown_of_the_system() {
    // `a` sits in the equations but is not solved for: it gave `{}`.
    assert_eq!(
      interpret(
        "Sort[{ex, ey, ez} /. Solve[{ey == ez a, ex + ez == 0, \
         ex^2 + ey^2 + ez^2 == 1}, {ex, ey, ez}] /. a -> 2]"
      )
      .unwrap(),
      "{{-(1/Sqrt[6]), Sqrt[2/3], 1/Sqrt[6]}, {1/Sqrt[6], -Sqrt[2/3], -(1/Sqrt[6])}}"
    );
    assert_eq!(
      interpret(
        "Sort[Round[10^6 N[{ex, ey, ez} /. Solve[ey nz - ez ny == 0 && \
         ex^2 + ey^2 + ez^2 == r^2 && ex nx + ey ny + ez nz == 0, \
         {ex, ey, ez}] /. {nx -> 1, ny -> 2, nz -> 3, r -> 1}]]]"
      )
      .unwrap(),
      "{{-963624, 148250, 222375}, {963624, -148250, -222375}}"
    );
  }

  #[test]
  fn a_parameter_under_an_inequality_is_eliminated_after_the_unknowns() {
    // It was solved for `a` in terms of `ex`.
    assert_eq!(
      interpret(
        "FreeQ[Reduce[ex^2 + 2 a^2 ex^2 == 1 && a != 0, {ex}], a == _]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod nroots_bare_polynomial_and_repeated_roots {
  use super::*;

  #[test]
  fn a_bare_polynomial_means_poly_equals_zero() {
    // It stayed unevaluated, so `Part[NRoots[…], All, 2]` failed.
    assert_eq!(
      interpret("List @@ Part[NRoots[z^3 - 2 z + 1, z], All, 2]").unwrap(),
      "{-1.618033988749895, 0.6180339887498949, 1.}"
    );
  }

  #[test]
  fn repeated_roots_come_out_exactly_repeated() {
    // Durand-Kerner stalled near the triple root: 1.0000008 - 1.6*^-6 I.
    assert_eq!(
      interpret("NRoots[(z - 1)^3 (z^2 + 1) == 0, z]").unwrap(),
      "z == 0. - 1.*I || z == 0. + 1.*I || z == 1. || z == 1. || z == 1."
    );
  }
}

mod solve_high_degree_machine_polynomials {
  use super::*;

  #[test]
  fn every_root_is_finite_and_accurate() {
    // Regression: the simultaneous iteration overflowed for degrees around
    // 40 and up, so every root came out as `Indeterminate` (and sorting the
    // NaNs could panic). The backward error of each root is checked against
    // the size of the terms it cancels.
    for degree in [40, 60, 100] {
      for solver in ["Solve", "NSolve"] {
        assert_eq!(
          interpret(&format!(
            "SeedRandom[3]; c = RandomReal[{{-2, 2}}, {degree} + 1]; \
             e = Range[0, {degree}]; r = x /. {solver}[c . x^e == 0, x]; \
             {{Length[r], FreeQ[r, Indeterminate], \
              Max[Map[Abs[c . #^e]/(Abs[c] . Abs[#]^e) &, r]] < 10^-12}}"
          ))
          .unwrap(),
          format!("{{{degree}, True, True}}"),
          "{solver} at degree {degree}"
        );
      }
    }
  }

  #[test]
  fn roots_of_a_matrix_polynomial_determinant_are_found() {
    // The characteristic polynomial of a lag-10 system of 4 series has
    // degree 40; its roots are the reciprocals of the companion matrix's
    // eigenvalues, so their product is the reciprocal leading coefficient.
    assert_eq!(
      interpret(
        "SeedRandom[7]; a = RandomReal[{-0.3, 0.3}, {10, 4, 4}]; \
         det = Det[IdentityMatrix[4] - Sum[a[[i]] x^i, {i, 10}]]; \
         r = x /. Solve[det == 0, x]; lead = Coefficient[det, x, 40]; \
         {Length[r], FreeQ[r, Indeterminate], \
          Abs[Times @@ r lead - 1] < 10^-6}"
      )
      .unwrap(),
      "{40, True, True}"
    );
  }
}

mod solve_substitution_of_symbols {
  use super::*;

  #[test]
  fn symbols_substitute_by_name_in_large_expressions() {
    // Substituting a symbol spelled every node of the expression out as a
    // string; a chain of 40 equations solves quickly and correctly.
    assert_eq!(
      interpret(
        "vars = Table[x[i], {i, 40}]; \
         eqs = Join[{x[1] == 1}, Table[x[i] == x[i - 1] + i, {i, 2, 40}]]; \
         x[40] /. First[Solve[eqs, vars]]"
      )
      .unwrap(),
      "820"
    );
  }

  #[test]
  fn nsolve_finds_root_of_residual_flat_away_from_its_root() {
    // Newton stalls on a CDF that is ~0 or ~1 almost everywhere; a scan for
    // sign changes finds the root.
    assert_eq!(
      interpret(
        "x /. First[NSolve[GammaRegularized[100., 400.*x] == 0.025, x]] \
         // Round[#, 0.0001] &"
      )
      .unwrap(),
      "0.3013"
    );
    assert_eq!(
      interpret(
        "l /. First[NSolve[1 - CDF[ErlangDistribution[100, l], 400.] \
         == 0.975, l]] // Round[#, 0.0001] &"
      )
      .unwrap(),
      "0.2034"
    );
  }

  // The solutions of such a system repeat with period 2 Pi in every angle.
  // Woxi lists the principal angles of each; Wolfram lists a sample of 16
  // period-shifted instances of its own choosing. The tests therefore
  // compare what both agree on, the cosines and sines of the angles found
  // (which name the solutions up to the period). The assertions that pin
  // Woxi's own list are skip-listed in the conformance check.

  #[test]
  fn nsolve_trig_system_in_two_angles() {
    // Polynomial in the cosines and sines of both unknowns.
    assert_eq!(
      interpret(
        "Union[Round[10^4 {Cos[x], Sin[x], Cos[y], Sin[y]} /. \
         NSolve[{Cos[x] == 1 + 1.5 Cos[y], Sin[x] == 1.5 Sin[y]}, {x, y}]]]"
      )
      .unwrap(),
      "{{-1250, -9922, -7500, -6614}, {-1250, 9922, -7500, 6614}}"
    );
    let principal = interpret(
      "Round[10^4 {x, y} /. NSolve[{Cos[x] == 1 + 1.5 Cos[y], \
       Sin[x] == 1.5 Sin[y]}, {x, y}]]",
    )
    .unwrap();
    assert_eq!(principal, "{{16961, 24189}, {-16961, -24189}}");
    // The arguments may be shifted by a multiple of Pi/2 (folded away by
    // the evaluator), and the equations may be a conjunction.
    assert_eq!(
      interpret(
        "Union[Round[10^4 {Cos[a], Sin[a], Cos[b], Sin[b]} /. \
         NSolve[Cos[a] == 2 - 2 Cos[Pi - b] && Sin[a] == 2 Sin[Pi - b], \
         {a, b}]]]"
      )
      .unwrap(),
      "{{2500, -9682, -8750, -4841}, {2500, 9682, -8750, 4841}}"
    );
    let principal = interpret(
      "Round[10^4 {a, b} /. NSolve[Cos[a] == 2 - 2 Cos[Pi - b] && \
       Sin[a] == 2 Sin[Pi - b], {a, b}]]",
    )
    .unwrap();
    assert_eq!(principal, "{{13181, 26362}, {-13181, -26362}}");
    // The solutions satisfy the equations as written.
    assert_eq!(
      interpret(
        "Max[Abs[{Cos[x] - 0.3 - 0.9 Cos[y], Sin[x] - 0.2 - 0.9 Sin[y]} /. \
         NSolve[{Cos[x] == 0.3 + 0.9 Cos[y], Sin[x] == 0.2 + 0.9 Sin[y]}, \
         {x, y}]]] < 10^-9"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn nsolve_trig_system_independent_equations() {
    assert_eq!(
      interpret(
        "Union[Round[10^4 {Cos[x], Sin[x], Cos[y], Sin[y]} /. \
         NSolve[{Cos[x] == 1/2, Sin[y] == 1/2}, {x, y}]]]"
      )
      .unwrap(),
      "{{5000, -8660, -8660, 5000}, {5000, -8660, 8660, 5000}, \
       {5000, 8660, -8660, 5000}, {5000, 8660, 8660, 5000}}"
    );
    let principal = interpret(
      "Round[10^4 {x, y} /. NSolve[{Cos[x] == 1/2, Sin[y] == 1/2}, {x, y}]]",
    )
    .unwrap();
    assert_eq!(
      principal,
      "{{10472, 26180}, {10472, 5236}, {-10472, 26180}, {-10472, 5236}}"
    );
  }

  #[test]
  fn nsolve_trig_system_with_plain_unknown() {
    assert_eq!(
      interpret(
        "Union[Round[10^4 {Cos[x], Sin[x], Cos[y], Sin[y], z} /. \
         NSolve[{Cos[x] + Cos[y] == z, Sin[x] == Sin[y], z == 1}, {x, y, z}]]]"
      )
      .unwrap(),
      "{{5000, -8660, 5000, -8660, 10000}, {5000, 8660, 5000, 8660, 10000}}"
    );
    let principal = interpret(
      "Round[10^4 {x, y, z} /. NSolve[{Cos[x] + Cos[y] == z, \
       Sin[x] == Sin[y], z == 1}, {x, y, z}]]",
    )
    .unwrap();
    assert_eq!(
      principal,
      "{{10472, 10472, 10000}, {-10472, -10472, 10000}}"
    );
  }

  #[test]
  fn nsolve_trig_system_tangent_and_disjoint_cases() {
    // A double solution is listed once (at `y = Pi` here, `-Pi` in
    // Wolfram: the same point).
    assert_eq!(
      interpret(
        "Union[Round[10^4 {Cos[x], Sin[x], Cos[y], Sin[y]} /. \
         NSolve[{Cos[x] == 5/2 + 3/2 Cos[y], Sin[x] == 3/2 Sin[y]}, {x, y}]]]"
      )
      .unwrap(),
      "{{10000, 0, -10000, 0}}"
    );
    assert_eq!(
      interpret(
        "Length[NSolve[{Cos[x] == 5/2 + 3/2 Cos[y], Sin[x] == 3/2 Sin[y]}, \
         {x, y}]]"
      )
      .unwrap(),
      "1"
    );
    // No real solution: complex angles, none over the reals. Cos[x] is
    // exactly 59/32 and Cos[y] -23/16, so the scale avoids a rounding tie
    // (`Round[18437.5]`) that floating-point noise would decide.
    assert_eq!(
      interpret(
        "Union[Round[10^5 {Cos[x], Sin[x], Cos[y], Sin[y]} /. \
         NSolve[{Cos[x] == 4 + 1.5 Cos[y], Sin[x] == 1.5 Sin[y]}, {x, y}]]]"
      )
      .unwrap(),
      "{{184375, -154900*I, -143750, -103267*I}, \
       {184375, 154900*I, -143750, 103267*I}}"
    );
    let count = interpret(
      "Length[NSolve[{Cos[x] == 4 + 1.5 Cos[y], Sin[x] == 1.5 Sin[y]}, \
       {x, y}]]",
    )
    .unwrap();
    assert_eq!(count, "2");
    assert_eq!(
      interpret(
        "NSolve[{Cos[x] == 4 + 1.5 Cos[y], Sin[x] == 1.5 Sin[y]}, {x, y}, \
         Reals]"
      )
      .unwrap(),
      "{}"
    );
  }

  #[test]
  fn nsolve_unsolved_system_stays_unevaluated() {
    // Used to leak the internal `ToRules[Reduce[...]]` fallback. (Wolfram
    // finds some of the infinitely many complex solutions numerically.)
    assert_eq!(
      interpret(
        "FreeQ[NSolve[{x + Cos[x] == Cos[y], Sin[x] == Sin[y]}, {x, y}], \
         ToRules | Reduce]"
      )
      .unwrap(),
      "True"
    );
    let unsolved =
      interpret("NSolve[{x + Cos[x] == Cos[y], Sin[x] == Sin[y]}, {x, y}]")
        .unwrap();
    assert_eq!(
      unsolved,
      "NSolve[{x + Cos[x] == Cos[y], Sin[x] == Sin[y]}, {x, y}]"
    );
  }
}

mod difference_root {
  use super::*;

  const FIB: &str = "DifferenceRoot[Function[{y, n}, {y[n + 2] == y[n + 1] + y[n], y[0] == 0, y[1] == 1}]]";

  #[test]
  fn values_forwards_backwards_and_listable() {
    assert_eq!(
      interpret(&format!(
        "f = {FIB}; {{f[10], f[-3], f[100], f[{{1, 2, 3}}]}}"
      ))
      .unwrap(),
      "{55, 2, 354224848179261915075, {1, 1, 2}}"
    );
  }

  #[test]
  fn symbolic_and_inexact_arguments_stay_unevaluated() {
    assert_eq!(
      interpret(&format!("Head[{FIB}[k]]")).unwrap(),
      "DifferenceRoot[Function[{\u{F818}, \u{F80D}}, {-\u{F818}[\u{F80D}] - \u{F818}[1 + \u{F80D}] + \u{F818}[2 + \u{F80D}] == 0, \u{F818}[0] == 0, \u{F818}[1] == 1}]]"
    );
    let r =
      interpret_with_stdout(&format!("{FIB}[2.5] === {FIB}[2.5]")).unwrap();
    assert_eq!(r.result, "True");
    assert!(r.warnings.iter().any(|w| w.contains(
      "DifferenceRoot::exact: Argument 2.5 in DifferenceRoot is not an exact number."
    )));
    let r = interpret_with_stdout(&format!("{FIB}[1/2]; 0")).unwrap();
    assert!(r.warnings.iter().any(|w| w.contains(
      "DifferenceRoot::int: Integer expected at position 1 in DifferenceRoot."
    )));
  }

  #[test]
  fn recurrence_is_normalized() {
    // Shifted to start at y[n], denominators cleared, the polynomial
    // content divided out, the top coefficient made positive, factored.
    let normal = |eq: &str| {
      interpret(&format!(
        "DifferenceRoot[Function[{{y, n}}, {{{eq}, y[0] == 1}}]][[1, 2, 1]] /. {{\\[FormalY] -> y, \\[FormalN] -> n}}"
      ))
      .unwrap()
    };
    assert_eq!(
      normal("y[n] == 2 y[n-1] + n"),
      "-1 - n - 2*y[n] + y[1 + n] == 0"
    );
    assert_eq!(
      normal("y[n+1] == n y[n+1]/2 + y[n]"),
      "2*y[n] + (-2 + n)*y[1 + n] == 0"
    );
    assert_eq!(
      normal("y[n+1]/3 == y[n]/2 + 1/5"),
      "-6 - 15*y[n] + 10*y[1 + n] == 0"
    );
    assert_eq!(
      normal("(n+1)^2 y[n+1] == (n^2+2n+1) y[n]"),
      "-y[n] + y[1 + n] == 0"
    );
    assert_eq!(
      normal("y[n+1] == a (n+1)^2 y[n] + b (n+1)^2 y[n]"),
      "-((a + b)*(1 + n)^2*y[n]) + y[1 + n] == 0"
    );
    assert_eq!(
      normal("y[n] == y[n-1] (n+1)/(n+2)"),
      "(-2 - n)*y[n] + (3 + n)*y[1 + n] == 0"
    );
  }

  #[test]
  fn symbolic_coefficients_and_singular_points() {
    assert_eq!(
      interpret("DifferenceRoot[Function[{y, n}, {(n+1) y[n + 1] == a y[n], y[0] == 1}]][4]").unwrap(),
      "a^4/24"
    );
    // Backwards across a vanishing coefficient of y[n + 1].
    assert_eq!(
      interpret(
        "DifferenceRoot[Function[{y, n}, {n y[n+1] == y[n], y[1] == 1}]][0]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn too_few_initial_values_is_undefined() {
    let r = interpret_with_stdout(
      "DifferenceRoot[Function[{y, n}, {y[n + 2] == y[n], y[0] == 1}]]",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "DifferenceRoot[Function[{y, n}, {y[n + 2] == y[n], y[0] == 1}]]"
    );
    assert!(r.warnings.iter().any(|w| w.contains(
      "DifferenceRoot::undef: DifferenceRoot[Function[{y, n}, {y[n + 2] == y[n], y[0] == 1}]] does not define a suitable difference root object."
    )));
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[DifferenceRoot]").unwrap(),
      "{NHoldAll, Protected, ReadProtected}"
    );
  }
}

mod difference_root_invalid {
  use super::*;

  #[test]
  fn nonlinear_recurrence_reports_ieqn() {
    let r = interpret_with_stdout(
      "DifferenceRoot[Function[{y, n}, {y[n + 1] == y[n]^2, y[0] == 1}]]",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "DifferenceRoot[Function[{y, n}, {y[n + 1] == y[n]^2, y[0] == 1}]]"
    );
    assert!(r.warnings.iter().any(|w| w.starts_with(
      "DifferenceRoot::ieqn: The supplied equation in Function[{y, n}, "
    )));
  }

  #[test]
  fn non_polynomial_coefficient_is_undefined() {
    let r = interpret_with_stdout(
      "DifferenceRoot[Function[{y, n}, {y[n + 1] == Sin[n] y[n], y[0] == 1}]]",
    )
    .unwrap();
    assert!(r.warnings.iter().any(|w| w.contains(
      "DifferenceRoot::undef: DifferenceRoot[Function[{y, n}, {y[n + 1] == Sin[n] y[n], y[0] == 1}]] does not define a suitable difference root object."
    )));
  }
}

// A radical coefficient is a generator of its own, as in wolframscript
// without `Extension`; the Euclidean steps used to compute over Q(Sqrt[5])
// (giving x - Sqrt[5] for x^2 - 5) and swelled until Together hung.
mod polynomial_gcd_radical_coefficients {
  use super::*;

  #[test]
  fn radicals_are_variables() {
    assert_eq!(
      interpret("PolynomialGCD[x^2 - 5, x - Sqrt[5]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret(
        "PolynomialGCD[Expand[(x - Sqrt[5]) (x + 1)], \
         Expand[(x - Sqrt[5]) (x + 2)]]"
      )
      .unwrap(),
      "Sqrt[5] - x"
    );
  }

  #[test]
  fn together_with_radical_denominators_finishes() {
    assert_eq!(
      interpret(
        "e = (1 + Sqrt[5])/(10 (1 - x) (1 + x + x^2 - ((1 + Sqrt[5]) x)/2)) \
         - 2/(5 (1 + Sqrt[5]) (1 - x) (1 + x^2 + ((1 + Sqrt[5]) x)/2)); \
         Simplify[Together[e] - e]"
      )
      .unwrap(),
      "0"
    );
  }
}

// Constants that are not rational numbers share no content: their coefficient
// gcd used to come back as an inert `GCD[…]` that nested into itself with
// every division step, so a linear system with such coefficients never
// finished.
mod polynomial_gcd_irrational_constants {
  use super::*;

  #[test]
  fn constants_without_common_content() {
    assert_eq!(interpret("PolynomialGCD[2 Pi - 6 E, Pi - E]").unwrap(), "1");
    assert_eq!(
      interpret(
        "PolynomialGCD[2 Cos[Pi/8] - 6 Sin[Pi/8], Cos[Pi/8] - Sin[Pi/8]]"
      )
      .unwrap(),
      "1"
    );
    assert_eq!(interpret("PolynomialGCD[6, 4]").unwrap(), "2");
    assert_eq!(interpret("PolynomialGCD[1/2, 3/4]").unwrap(), "1/4");
  }

  #[test]
  fn linear_system_with_trigonometric_coefficients_finishes() {
    assert_eq!(
      interpret(
        "c = Cos[Pi/8]; s = Sin[Pi/8]; r = Sqrt[9 c^2 + 9 s^2]; \
         sol = Solve[{(y - 2)/Sqrt[2] == (x + 2)/Sqrt[2], \
           (y - 2) 3 c/r == 3 s (x - 2)/r}, {x, y}]; \
         {Length[sol], \
          Chop[N[({x, y} /. First[sol]) - \
            {-2 (c + s)/(c - s), 2 (c - 3 s)/(c - s)}]]}"
      )
      .unwrap(),
      "{1, {0, 0}}"
    );
    assert_eq!(
      interpret(
        "c = Cos[Pi/8]; s = Sin[Pi/8]; r = Sqrt[9 c^2 + 9 s^2]; \
         sol = NSolve[{(y - 2)/Sqrt[2] == (x + 2)/Sqrt[2], \
           (y - 2) 3 c/r == 3 s (x - 2)/r}, {x, y}]; \
         Chop[({x, y} /. First[sol]) - \
           N[{-2 (c + s)/(c - s), 2 (c - 3 s)/(c - s)}], 10^-9]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }
}

// The numeric content of a radical's base comes out of the radical wherever
// it stands, so the radicals of a sum agree and cancel.
mod together_radical_content {
  use super::*;

  #[test]
  fn content_leaves_the_radical() {
    for (input, expected) in [
      ("Together[Sqrt[4 c + 4]]", "2*Sqrt[1 + c]"),
      (
        "Together[a/Sqrt[4 c + 4] + b/Sqrt[4 c + 4]]",
        "(a + b)/(2*Sqrt[1 + c])",
      ),
      (
        "Together[a/Sqrt[4 c + 4] + b/Sqrt[c + 1]]",
        "(a + 2*b)/(2*Sqrt[1 + c])",
      ),
      ("Together[a Sqrt[4 c + 4] + b]", "b + 2*a*Sqrt[1 + c]"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn shared_radical_cancels_in_a_quotient() {
    for (input, expected) in [
      (
        "Together[(a/Sqrt[c + 4] + b/Sqrt[c + 4])/(d/Sqrt[c + 4] + e/Sqrt[c + 4])]",
        "(a + b)/(d + e)",
      ),
      (
        "Together[(a/(c + 4)^(1/3) + b/(c + 4)^(1/3))/(d/(c + 4)^(1/3) + e/(c + 4)^(1/3))]",
        "(a + b)/(d + e)",
      ),
      (
        "Together[(a/Sqrt[4 c^2 + 4 s^2] + b/Sqrt[4 c^2 + 4 s^2])/(d/Sqrt[4 c^2 + 4 s^2])]",
        "(a + b)/d",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}

// A transcendental equation with machine coefficients on a bounded interval
// has its real roots there found numerically; the interval used to be
// dropped (an unevaluated Solve) or only the principal inverse kept.
mod solve_bounded_inexact_transcendental {
  use super::*;

  #[test]
  fn all_roots_in_the_interval() {
    assert_eq!(
      interpret("Solve[Sin[x] + Cos[2 x] == 0.3 && 0 <= x <= 3, x]").unwrap(),
      "{{x -> 1.102329579202033}, {x -> 2.0392630743877604}}"
    );
    assert_eq!(
      interpret("Length[Solve[Sin[x] == 0.3 && 0 <= x <= 10, x]]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("{Solve[Cos[x] == 2.5 && 0 <= x <= 1, x], NSolve[Cos[x] == 2.5 && 0 <= x <= 1, x]}").unwrap(),
      "{{}, {}}"
    );
  }
}

// FindRoot gives its unknown a value with Block, so a definition that
// mentions the unknown's symbol sees it; the substituted-only evaluation
// left such an integrand symbolic (NIntegrate::inumr).
mod find_root_block_semantics {
  #[test]
  fn definitions_see_the_unknown() {
    let r = woxi::interpret_with_stdout(
      "g[r_] := k r^2; q[k_?NumericQ] := NIntegrate[g[r], {r, 0, 1}]; \
       FindRoot[q[k] == 2, {k, 1}]",
    )
    .unwrap();
    assert!(r.result.starts_with("{k -> 6."), "{}", r.result);
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }
}

// The quadratic formula cancels a factor common to the numerator and 2a.
mod solve_quadratic_common_factor {
  use super::*;

  #[test]
  fn common_factor_cancels() {
    assert_eq!(
      interpret("Solve[x^2 - 2 a x - 3 b == 0, x]").unwrap(),
      "{{x -> a - Sqrt[a^2 + 3*b]}, {x -> a + Sqrt[a^2 + 3*b]}}"
    );
    assert_eq!(
      interpret("Solve[x^2 + 4 a x + b == 0, x]").unwrap(),
      "{{x -> -2*a - Sqrt[4*a^2 - b]}, {x -> -2*a + Sqrt[4*a^2 - b]}}"
    );
    assert_eq!(
      interpret("Solve[4 x^2 - 8 x + 1 == 0, x]").unwrap(),
      "{{x -> (2 - Sqrt[3])/2}, {x -> (2 + Sqrt[3])/2}}"
    );
  }
}

// The integer content of a radicand comes out of the square root.
mod solve_radicand_content {
  use super::*;

  #[test]
  fn content_leaves_the_radical() {
    assert_eq!(
      interpret("Solve[y^2 == 45 - 20 x^2, y]").unwrap(),
      "{{y -> -(Sqrt[5]*Sqrt[9 - 4*x^2])}, {y -> Sqrt[5]*Sqrt[9 - 4*x^2]}}"
    );
    assert_eq!(
      interpret("Solve[x^2 == 6 a + 9 b, x]").unwrap(),
      "{{x -> -(Sqrt[3]*Sqrt[2*a + 3*b])}, {x -> Sqrt[3]*Sqrt[2*a + 3*b]}}"
    );
    assert_eq!(
      interpret("Solve[2 x^2 + 4 a x + b == 0, x]").unwrap(),
      "{{x -> (-2*a - Sqrt[2]*Sqrt[2*a^2 - b])/2}, {x -> (-2*a + Sqrt[2]*Sqrt[2*a^2 - b])/2}}"
    );
  }
}

// Reduce of a two-variable polynomial system in shape position keeps the
// second variable as a polynomial in the first; the roots are in canonical
// order and a solved linear value is in its square-free factored form.
mod reduce_shape_position_and_root_order {
  use super::*;

  #[test]
  fn second_variable_as_polynomial_in_first() {
    assert_eq!(
      interpret(
        "Reduce[{(1 - x) (x + y) - 4 x == 0, (1 - y) (x + y) - y == 0}, {x, y}]"
      )
      .unwrap(),
      "(x == 0 || x == (-7 - 2*Sqrt[13])/3 || x == (-7 + 2*Sqrt[13])/3) && \
       y == (x*(13 + 3*x))/4"
    );
    assert_eq!(
      interpret("Reduce[{x^2 + y^2 == 1, x == y}, {x, y}]").unwrap(),
      "(x == -(1/Sqrt[2]) || x == 1/Sqrt[2]) && y == x"
    );
    assert_eq!(
      interpret("Reduce[{x^2 + y^2 == 5, x y == 2}, {x, y}]").unwrap(),
      "(x == -2 || x == -1 || x == 1 || x == 2) && y == (5*x - x^3)/2"
    );
    assert_eq!(
      interpret("Reduce[{x^2 + y == 1, x^2 + 2 y == 3}, {x, y}]").unwrap(),
      "(x == -I || x == I) && y == 2"
    );
    assert_eq!(
      interpret("Reduce[{y^2 == x, x == 4}, {x, y}]").unwrap(),
      "x == 4 && (y == -2 || y == 2)"
    );
    assert_eq!(
      interpret("Reduce[{x^2 + y^2 == 1, x == y}, {x, y}, Reals]").unwrap(),
      "(x == -(1/Sqrt[2]) || x == 1/Sqrt[2]) && y == x"
    );
    assert_eq!(
      interpret("Reduce[{x^2 + y == 1, x^2 + 2 y == 3}, {x, y}, Reals]")
        .unwrap(),
      "False"
    );
    // A product equation still splits into branches.
    assert_eq!(
      interpret("Reduce[{x y == 0, x + y == 1}, {x, y}]").unwrap(),
      "(x == 0 && y == 1) || (x == 1 && y == 0)"
    );
    // Solve gives the values.
    assert_eq!(
      interpret("Solve[{x^2 + y^2 == 1, x == y}, {x, y}]").unwrap(),
      "{{x -> -(1/Sqrt[2]), y -> -(1/Sqrt[2])}, {x -> 1/Sqrt[2], y -> 1/Sqrt[2]}}"
    );
  }

  #[test]
  fn to_rules_distributes_a_disjunction() {
    assert_eq!(
      interpret("{ToRules[(x == 0 || x == 1) && y == x^2 + 1]}").unwrap(),
      "{{x -> 0, y -> 1 + x^2}, {x -> 1, y -> 1 + x^2}}"
    );
    assert_eq!(
      interpret("{ToRules[x == 4 && (y == -2 || y == 2)]}").unwrap(),
      "{{x -> 4, y -> -2}, {x -> 4, y -> 2}}"
    );
  }

  #[test]
  fn roots_in_canonical_order() {
    assert_eq!(
      interpret("Reduce[-x + 14 x^2 + 3 x^3 == 0, x]").unwrap(),
      "x == 0 || x == (-7 - 2*Sqrt[13])/3 || x == (-7 + 2*Sqrt[13])/3"
    );
    assert_eq!(
      interpret("Reduce[1 - 3 x + x^2 == 0, x]").unwrap(),
      "x == (3 - Sqrt[5])/2 || x == (3 + Sqrt[5])/2"
    );
    assert_eq!(
      interpret("Reduce[(x^2 + 1) (x - 3) == 0, x]").unwrap(),
      "x == -I || x == I || x == 3"
    );
    assert_eq!(
      interpret("Reduce[(x^2 - 2) (x - 5) == 0, x]").unwrap(),
      "x == 5 || x == -Sqrt[2] || x == Sqrt[2]"
    );
    assert_eq!(
      interpret("Reduce[-x + x^4 == 0, x]").unwrap(),
      "x == 0 || x == 1 || x == -(-1)^(1/3) || x == (-1)^(2/3)"
    );
  }

  #[test]
  fn linear_value_square_free_form() {
    assert_eq!(
      interpret("Reduce[2 y == x^2 + x, y]").unwrap(),
      "y == (x*(1 + x))/2"
    );
    assert_eq!(
      interpret("Reduce[y == x^2 - x, y]").unwrap(),
      "y == (-1 + x)*x"
    );
    assert_eq!(
      interpret("Reduce[2 y == x^2 - 1, y]").unwrap(),
      "y == (-1 + x^2)/2"
    );
    assert_eq!(
      interpret("Reduce[3 y == x^2 + 2 x + 1, y]").unwrap(),
      "y == (1 + x)^2/3"
    );
    assert_eq!(
      interpret("Reduce[2 y == 5 x - x^3, y]").unwrap(),
      "y == (5*x - x^3)/2"
    );
    assert_eq!(
      interpret("Reduce[y + x^2 + x == 0, y]").unwrap(),
      "y == -x - x^2"
    );
    // A symbolic denominator must not vanish.
    assert_eq!(
      interpret("Reduce[2 y == a/b + 1, y]").unwrap(),
      "b != 0 && y == (a + b)/(2*b)"
    );
    assert_eq!(
      interpret("Reduce[y == 1/x + 1/(x+1), y]").unwrap(),
      "x*(1 + x) != 0 && y == (1 + 2*x)/(x*(1 + x))"
    );
    // Not linear: the radical is no coefficient.
    assert_eq!(
      interpret("Reduce[-4 + Sqrt[x] + x == 0, x]").unwrap(),
      "x == (9 - Sqrt[17])/2"
    );
  }
}

#[test]
fn simplify_keeps_negative_polynomial_content_outside_positive_leading_denominators()
 {
  for (code, expected) in [
    (
      "Simplify[(-4-x)/(1-5x+2x^2)]",
      "-((4 + x)/(1 - 5*x + 2*x^2))",
    ),
    (
      "Simplify[(-4-2x)/(1-5x+2x^2)]",
      "(-2*(2 + x))/(1 - 5*x + 2*x^2)",
    ),
    (
      "Simplify[(-3-x-x^2)/(2-x+3x^3)]",
      "-((3 + x + x^2)/(2 - x + 3*x^3))",
    ),
    ("Simplify[(-4-x)/(-1+5x-2x^2)]", "(4 + x)/(1 - 5*x + 2*x^2)"),
    ("Simplify[-2/(-2x+2x^2)]", "(x - x^2)^(-1)"),
    ("Simplify[-3/(-3x+3x^2)]", "(x - x^2)^(-1)"),
    ("Simplify[-4/(-2x+2x^2)]", "2/(x - x^2)"),
    ("Simplify[-2/(1-5x+2x^2)]", "-2/(1 - 5*x + 2*x^2)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn simplify_negative_leading_numerators_split_denominator_monomials_on_ties() {
  for (code, expected) in [
    ("Simplify[(-2+4x)/(5x+2x^2)]", "(-2 + 4*x)/(x*(5 + 2*x))"),
    ("Simplify[(-2+3x)/(4x+3x^2)]", "(-2 + 3*x)/(x*(4 + 3*x))"),
    ("Simplify[(-3+5x)/(7x+2x^2)]", "(-3 + 5*x)/(x*(7 + 2*x))"),
    ("Simplify[(2+4x)/(5x+2x^2)]", "(2 + 4*x)/(5*x + 2*x^2)"),
    ("Simplify[x/(2x+2x^2)]", "(2 + 2*x)^(-1)"),
    ("Simplify[x/(3x+3x^2)]", "(3 + 3*x)^(-1)"),
    ("Simplify[x/(2x+2x^3)]", "(2 + 2*x^2)^(-1)"),
    ("Simplify[x/(2x+4x^2+2x^3)]", "1/(2*(1 + x)^2)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn simplify_negative_polynomial_numerators_flip_linear_denominators() {
  for head in ["Simplify", "FullSimplify"] {
    for (fraction, expected) in [
      ("(-1-x-3x^2)/(-3+5x)", "(1 + x + 3*x^2)/(3 - 5*x)"),
      ("(-2-3x-4x^3)/(-7+2x)", "(2 + 3*x + 4*x^3)/(7 - 2*x)"),
      (
        "(-1-x-3x^2)/(-3+5x+x^2)",
        "-((1 + x + 3*x^2)/(-3 + 5*x + x^2))",
      ),
    ] {
      let code = format!("{head}[{fraction}]");
      let expected = if head == "FullSimplify" && fraction.ends_with("+x^2)") {
        "-((1 + x + 3*x^2)/(-3 + x*(5 + x)))"
      } else {
        expected
      };
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }
}

#[test]
fn simplify_compares_outer_minus_for_positive_leading_numerators() {
  for (code, expected) in [
    (
      "Simplify[(-5-3x-2x^2+4x^3)/(3+5x)]",
      "-((5 + 3*x + 2*x^2 - 4*x^3)/(3 + 5*x))",
    ),
    (
      "Simplify[(-2-x-2x^2+4x^3)/(3+5x)]",
      "-((2 + x + 2*x^2 - 4*x^3)/(3 + 5*x))",
    ),
    (
      "Simplify[(-2+x+2x^2+4x^3)/(3+5x)]",
      "(-2 + x + 2*x^2 + 4*x^3)/(3 + 5*x)",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn full_simplify_normalizes_constant_remainders_before_comparing_costs() {
  for (code, expected) in [
    (
      "FullSimplify[(-2+4x+3x^2)/(-1+3x)]",
      "5/3 + (3 - 9*x)^(-1) + x",
    ),
    (
      "FullSimplify[(1+4x+3x^2)/(-1+3x)]",
      "5/3 + x + 8/(-3 + 9*x)",
    ),
    ("Simplify[-1/(3*(-1+3x))]", "(3 - 9*x)^(-1)"),
    ("FullSimplify[-1/(3*(-1+3x))]", "(3 - 9*x)^(-1)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn minimal_polynomial_four_independent_square_roots() {
  for (alpha, expected) in [
    (
      "Sqrt[2]+Sqrt[3]+Sqrt[5]+Sqrt[7]",
      "46225 - 5596840*x^2 + 13950764*x^4 - 7453176*x^6 + 1513334*x^8 - 141912*x^10 + 6476*x^12 - 136*x^14 + x^16",
    ),
    (
      "Sqrt[2]-Sqrt[13]-Sqrt[24]+Sqrt[22]",
      "485018923489 - 284135124776*x^2 + 58793126780*x^4 - 5485092312*x^6 + 261669350*x^8 - 6592920*x^10 + 84284*x^12 - 488*x^14 + x^16",
    ),
    (
      "Sqrt[5]-Sqrt[13]-Sqrt[24]+Sqrt[22]",
      "105796669696 - 137631985664*x^2 + 51494021888*x^4 - 6051956736*x^6 + 306075488*x^8 - 7548672*x^10 + 91952*x^12 - 512*x^14 + x^16",
    ),
  ] {
    assert_eq!(
      interpret(&format!("MinimalPolynomial[{alpha},x]")).unwrap(),
      expected,
      "{alpha}"
    );
  }
}

#[test]
fn simplify_compares_outer_minus_for_negative_leading_denominators() {
  for (code, expected) in [
    (
      "Simplify[(1+3*x+4*x^2)/(-5+3*x-x^2)]",
      "-((1 + 3*x + 4*x^2)/(5 - 3*x + x^2))",
    ),
    ("Simplify[x/(-2+3*x-x^2)]", "-(x/(2 - 3*x + x^2))"),
    ("Simplify[x/(-5+3*x-x^2)]", "-(x/(5 - 3*x + x^2))"),
    ("Simplify[(1+x)/(-5+3*x-x^2)]", "-((1 + x)/(5 - 3*x + x^2))"),
    (
      "Simplify[(1+3*x+4*x^2)/(-5+3*x-2*x^2)]",
      "(1 + 3*x + 4*x^2)/(-5 + 3*x - 2*x^2)",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn simplify_double_angle_sines_cancel_quotient_factors() {
  for (code, expected) in [
    ("Simplify[Tan[x]*Sin[2*x]]", "2*Sin[x]^2"),
    ("Simplify[Cot[x]*Sin[2*x]]", "2*Cos[x]^2"),
    ("Simplify[Tanh[x]*Sinh[2*x]]", "2*Sinh[x]^2"),
    ("Simplify[Coth[x]*Sinh[2*x]]", "2*Cosh[x]^2"),
    ("Simplify[Tan[x+y]*Sin[2*x+2*y]]", "2*Sin[x + y]^2"),
    ("Simplify[a*Tan[3*x]*Sin[6*x]]", "2*a*Sin[3*x]^2"),
    ("Simplify[Sin[x]*Tan[x/2]]", "Sin[x]*Tan[x/2]"),
    (
      "Simplify[Tan[x+y]^3*Tan[x*y]^3-Tan[x]*Sin[2*x]]",
      "-2*Sin[x]^2 + Tan[x*y]^3*Tan[x + y]^3",
    ),
    ("FullSimplify[Tan[x]*Sin[2*x]]", "2*Sin[x]^2"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn full_simplify_preserves_compact_outer_quotient_signs() {
  for (code, expected) in [
    (
      "FullSimplify[(-3+5*x-2*x^2-3*x^3)/(5-2*x+3*x^2+x^3)]",
      "-((3 + (-1 + x)*x*(5 + 3*x))/(5 + x*(-2 + x*(3 + x))))",
    ),
    (
      "FullSimplify[-1/(-2*x+3*x^2+x^3)]",
      "-(1/(x*(-2 + x*(3 + x))))",
    ),
    (
      "FullSimplify[1/(2*x-3*x^2-x^3)]",
      "-(1/(x*(-2 + x*(3 + x))))",
    ),
    (
      "FullSimplify[-1/(-4*x+2*x^2+x^3)]",
      "-(1/(x*(-4 + x*(2 + x))))",
    ),
    (
      "FullSimplify[(-3+5*x-2*x^2-3*x^3)/(7-2*x+3*x^2+x^3)]",
      "-((3 + (-1 + x)*x*(5 + 3*x))/(7 + x*(-2 + x*(3 + x))))",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn full_simplify_keeps_simple_negative_numerators_inside_quotients() {
  for (code, expected) in [
    (
      "FullSimplify[(1+3*x^2)/(-1-2*x+4*x^2-x^3)]",
      "(-1 - 3*x^2)/(1 + x*(2 + (-4 + x)*x))",
    ),
    (
      "FullSimplify[(1+3*x)/(-1-2*x+4*x^2-x^3)]",
      "(-1 - 3*x)/(1 + x*(2 + (-4 + x)*x))",
    ),
    (
      "FullSimplify[(2+7*x^2)/(-1-2*x+4*x^2-x^3)]",
      "(-2 - 7*x^2)/(1 + x*(2 + (-4 + x)*x))",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn simplify_extracts_radicals_and_nonunit_numeric_content_together() {
  for (code, expected) in [
    (
      "Simplify[-4*Sqrt[14]*Sqrt[28]-4*Sqrt[6]]",
      "-4*Sqrt[2]*(14 + Sqrt[3])",
    ),
    ("Simplify[56*Sqrt[2]+4*Sqrt[6]]", "4*Sqrt[2]*(14 + Sqrt[3])"),
    (
      "Simplify[-12*Sqrt[2]-4*Sqrt[6]]",
      "-4*Sqrt[2]*(3 + Sqrt[3])",
    ),
    (
      "Simplify[-12*Sqrt[2]+4*Sqrt[6]]",
      "4*Sqrt[2]*(-3 + Sqrt[3])",
    ),
    ("Simplify[-4*Sqrt[2]-4*Sqrt[6]]", "-4*(Sqrt[2] + Sqrt[6])"),
    ("Simplify[-28*Sqrt[2]-4]", "-4*(1 + 7*Sqrt[2])"),
    ("Simplify[-4-12*Sqrt[2]]", "-4*(1 + 3*Sqrt[2])"),
    ("Simplify[-4-8*Sqrt[3]]", "-4 - 8*Sqrt[3]"),
    ("Simplify[28*Sqrt[2]+4]", "4 + 28*Sqrt[2]"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn simplify_extracts_denominator_monomials_on_negative_leading_term_ties() {
  for (code, expected) in [
    (
      "Simplify[(1+x)/(-5*x+4*x^2+x^3)]",
      "(1 + x)/(x*(-5 + 4*x + x^2))",
    ),
    ("Simplify[2/(-2*x+4*x^2+x^3)]", "2/(x*(-2 + 4*x + x^2))"),
    ("Simplify[(2+3*x)/(-4*x+3*x^2)]", "(2 + 3*x)/(x*(-4 + 3*x))"),
    (
      "Simplify[(1+x)/(-2*x+4*x^2+3*x^3)]",
      "(1 + x)/(x*(-2 + 4*x + 3*x^2))",
    ),
    (
      "Simplify[(1+x)/(5*x+4*x^2+x^3)]",
      "(1 + x)/(5*x + 4*x^2 + x^3)",
    ),
    ("Simplify[(2+3*x)/(4*x-3*x^2)]", "(2 + 3*x)/(4*x - 3*x^2)"),
    ("Simplify[1/(-5*x+4*x^2+x^3)]", "(-5*x + 4*x^2 + x^3)^(-1)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn simplify_factors_coprime_radical_coefficients_on_cost_ties() {
  for (code, expected) in [
    (
      "Simplify[Sqrt[24]*Sqrt[16]+3*Sqrt[2]]",
      "Sqrt[2]*(3 + 8*Sqrt[3])",
    ),
    ("Simplify[Sqrt[24]-Sqrt[2]]", "Sqrt[2]*(-1 + 2*Sqrt[3])"),
    ("Simplify[-3*Sqrt[2]+8*Sqrt[6]]", "Sqrt[2]*(-3 + 8*Sqrt[3])"),
    (
      "Simplify[-3*Sqrt[2]-8*Sqrt[6]]",
      "-(Sqrt[2]*(3 + 8*Sqrt[3]))",
    ),
    ("Simplify[2*Sqrt[2]+3*Sqrt[6]]", "Sqrt[2]*(2 + 3*Sqrt[3])"),
    (
      "Simplify[3*Sqrt[2]+8*Sqrt[6]+7*Sqrt[10]]",
      "Sqrt[2]*(3 + 8*Sqrt[3] + 7*Sqrt[5])",
    ),
    ("Simplify[3*Sqrt[2]-8*Sqrt[6]]", "3*Sqrt[2] - 8*Sqrt[6]"),
    ("Simplify[Sqrt[2]+2*Sqrt[6]]", "Sqrt[2] + 2*Sqrt[6]"),
    ("Simplify[-4*Sqrt[2]+8*Sqrt[6]]", "-4*Sqrt[2] + 8*Sqrt[6]"),
    ("Simplify[4*Sqrt[2]+8*Sqrt[6]]", "4*(Sqrt[2] + 2*Sqrt[6])"),
    ("Simplify[4*Sqrt[3]+8*Sqrt[5]]", "4*(Sqrt[3] + 2*Sqrt[5])"),
    ("Simplify[8*Sqrt[3]+4*Sqrt[5]]", "4*(2*Sqrt[3] + Sqrt[5])"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn simplification_preserves_cheaper_numeric_radical_products() {
  for head in ["Simplify", "FullSimplify"] {
    for (expression, expected) in [
      (
        "(4+Sqrt[11])*3*Sqrt[22]/(4*Sqrt[13])",
        "(3*Sqrt[11/26]*(4 + Sqrt[11]))/2",
      ),
      (
        "(2+Sqrt[11])*3*Sqrt[22]/(4*Sqrt[13])",
        "(3*Sqrt[11/26]*(2 + Sqrt[11]))/2",
      ),
      ("(3+Sqrt[5])*Sqrt[10]/Sqrt[7]", "Sqrt[10/7]*(3 + Sqrt[5])"),
    ] {
      let code = format!("{head}[{expression}]");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }
}

#[test]
fn simplify_absorbs_polynomial_minus_only_when_cheaper() {
  for (code, expected) in [
    ("Simplify[5*x-2*x^2]", "(5 - 2*x)*x"),
    ("Simplify[-x+2*x^2-5*x^3]", "x*(-1 + 2*x - 5*x^2)"),
    ("Simplify[2*x^2-5*x^3]", "(2 - 5*x)*x^2"),
    ("Simplify[-x-x^2]", "-(x*(1 + x))"),
    ("Simplify[-x-2*x^2-5*x^3]", "-(x*(1 + 2*x + 5*x^2))"),
    ("Simplify[x-x^2]", "-((-1 + x)*x)"),
    ("Simplify[2*x-2*x^3]", "-2*x*(-1 + x^2)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn simplify_numeric_radical_sums_compare_signed_content() {
  for function in ["Simplify", "FullSimplify"] {
    for (body, expected) in [
      ("(Sqrt[16]-4*Sqrt[2])*(2*Sqrt[9])", "-24*(-1 + Sqrt[2])"),
      ("16-2*Sqrt[2]", "-2*(-8 + Sqrt[2])"),
      ("16+2*Sqrt[2]", "2*(8 + Sqrt[2])"),
      ("-16+2*Sqrt[2]", "2*(-8 + Sqrt[2])"),
      ("10-2*Sqrt[2]-4*Sqrt[3]", "-2*(-5 + Sqrt[2] + 2*Sqrt[3])"),
      ("3-3*Sqrt[2]", "3 - 3*Sqrt[2]"),
      ("2-2*Sqrt[3]", "2 - 2*Sqrt[3]"),
      ("4-8*Sqrt[3]", "4 - 8*Sqrt[3]"),
      ("-4-8*Sqrt[3]", "-4 - 8*Sqrt[3]"),
      ("2-Sqrt[3]", "2 - Sqrt[3]"),
      ("1-Sqrt[2]", "1 - Sqrt[2]"),
    ] {
      let code = format!("{function}[{body}]");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }
}

#[test]
fn full_simplify_retains_negative_radical_content_on_cost_ties() {
  for (code, expected) in [
    ("FullSimplify[16*(-1-2*Sqrt[23])]", "-16*(1 + 2*Sqrt[23])"),
    ("FullSimplify[-20-40*Sqrt[7]]", "-20*(1 + 2*Sqrt[7])"),
    ("FullSimplify[-8-16*Sqrt[5]]", "-8*(1 + 2*Sqrt[5])"),
    ("FullSimplify[-4-8*Sqrt[3]]", "-4 - 8*Sqrt[3]"),
    ("FullSimplify[16+32*Sqrt[23]]", "16 + 32*Sqrt[23]"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn numeric_radical_products_prefer_cheaper_outer_signs() {
  assert_eq!(
    interpret("Simplify[Sqrt[2/13]*(5-Sqrt[21])]").unwrap(),
    "-(Sqrt[2/13]*(-5 + Sqrt[21]))"
  );
  for function in ["Simplify", "FullSimplify"] {
    for (body, expected) in [
      (
        "(2-Sqrt[21])/(Sqrt[13]/Sqrt[2])",
        "-(Sqrt[2/13]*(-2 + Sqrt[21]))",
      ),
      ("Sqrt[2/13]*(1-Sqrt[10])", "-(Sqrt[2/13]*(-1 + Sqrt[10]))"),
      ("Sqrt[2/13]*(2+Sqrt[21])", "Sqrt[2/13]*(2 + Sqrt[21])"),
      ("Sqrt[2/13]*(-2-Sqrt[21])", "-(Sqrt[2/13]*(2 + Sqrt[21]))"),
      ("Sqrt[2/13]*(3-2*Sqrt[21])", "Sqrt[2/13]*(3 - 2*Sqrt[21])"),
      ("Sqrt[2/13]*(2-3*Sqrt[21])", "Sqrt[2/13]*(2 - 3*Sqrt[21])"),
    ] {
      let code = format!("{function}[{body}]");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }
}

#[test]
fn simplify_keeps_monomial_content_when_rejecting_a_split_numerator() {
  for (code, expected) in [
    (
      "Simplify[(2*x+5*x^2+3*x^3)/(4+3*x+2*x^2)]",
      "(x*(2 + 5*x + 3*x^2))/(4 + 3*x + 2*x^2)",
    ),
    (
      "Simplify[(2*x^2+5*x^3+3*x^4)/(4+3*x+2*x^2)]",
      "(x^2*(2 + 5*x + 3*x^2))/(4 + 3*x + 2*x^2)",
    ),
    (
      "Simplify[(6*x+15*x^2+9*x^3)/(4+3*x+2*x^2)]",
      "(3*x*(2 + 5*x + 3*x^2))/(4 + 3*x + 2*x^2)",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn quadratic_gaussian_roots_normalize_negative_leading_coefficients() {
  for (polynomial, roots) in [
    ("-5+4*x-4*x^2", "{1/2 - I, 1/2 + I}"),
    ("-10+4*x-4*x^2", "{1/2 - (3*I)/2, 1/2 + (3*I)/2}"),
    ("-5-4*x-4*x^2", "{-1/2 - I, -1/2 + I}"),
    ("5-4*x+4*x^2", "{1/2 - I, 1/2 + I}"),
    ("-4-x^2", "{-2*I, 2*I}"),
  ] {
    let code = format!("SolveValues[{polynomial}==0,x]");
    assert_eq!(interpret(&code).unwrap(), roots, "{code}");
    assert_eq!(
      interpret(&format!("x /. Solve[{polynomial}==0,x]")).unwrap(),
      roots
    );
    assert_eq!(
      interpret(&format!("Simplify[({polynomial}) /. x -> #]& /@ {roots}"))
        .unwrap(),
      "{0, 0}"
    );
  }
}

#[test]
fn simplification_distributes_radical_denominators_only_when_cheaper() {
  for function in ["Simplify", "FullSimplify"] {
    for (body, expected) in [
      (
        "Sqrt[28]/Sqrt[18]+Sqrt[10]*(4*Sqrt[22])",
        "Sqrt[14]/3 + 8*Sqrt[55]",
      ),
      ("Sqrt[14]/9+8*Sqrt[55]", "Sqrt[14]/9 + 8*Sqrt[55]"),
      ("Sqrt[2]/3+8*Sqrt[5]", "Sqrt[2]/3 + 8*Sqrt[5]"),
      ("Sqrt[2]/3+Sqrt[5]/3", "(Sqrt[2] + Sqrt[5])/3"),
    ] {
      let code = format!("{function}[{body}]");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }
}

#[test]
fn simplification_collects_cheaper_rational_radical_denominators() {
  for function in ["Simplify", "FullSimplify"] {
    for (body, expected) in [
      ("Sqrt[8]-3*Sqrt[23]/Sqrt[2]", "(4 - 3*Sqrt[23])/Sqrt[2]"),
      ("Sqrt[8]+Sqrt[11/2]", "(4 + Sqrt[11])/Sqrt[2]"),
      ("Sqrt[12]+Sqrt[7/3]", "(6 + Sqrt[7])/Sqrt[3]"),
      ("Sqrt[12]-2*Sqrt[7/3]", "(-2*(-3 + Sqrt[7]))/Sqrt[3]"),
      ("Sqrt[2/3]+Sqrt[5/3]", "Sqrt[2/3] + Sqrt[5/3]"),
      ("Sqrt[2/3]+Sqrt[5/7]", "Sqrt[2/3] + Sqrt[5/7]"),
    ] {
      let code = format!("{function}[{body}]");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }
}

#[test]
fn simplify_canonicalizes_negative_reciprocal_powers() {
  for degree in [2, 3, 4, 7] {
    for body in [
      format!("-1/x^{degree}"),
      format!("-2/(2*x^{degree})"),
      format!("-a/(a*x^{degree})"),
    ] {
      for function in ["Simplify", "FullSimplify"] {
        let code = format!("{function}[{body}]");
        assert_eq!(
          interpret(&code).unwrap(),
          format!("-x^(-{degree})"),
          "{code}"
        );
      }
    }
  }
}

#[test]
fn simplification_rationalizes_quadratic_radical_quotients_when_cheaper() {
  for function in ["Simplify", "FullSimplify"] {
    for (body, expected) in [
      ("Sqrt[15]/(Sqrt[9]+Sqrt[8])", "Sqrt[15]*(3 - 2*Sqrt[2])"),
      ("Sqrt[3]/(1+Sqrt[2])", "Sqrt[3]*(-1 + Sqrt[2])"),
      ("Sqrt[5]/(2+Sqrt[3])", "Sqrt[5]/(2 + Sqrt[3])"),
      ("1/(2+Sqrt[8])", "-1/2 + 1/Sqrt[2]"),
      ("2/(2+Sqrt[8])", "-1 + Sqrt[2]"),
    ] {
      let code = format!("{function}[{body}]");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }
}

#[test]
fn simplification_cancels_factored_radicals_in_numeric_quotients() {
  for function in ["Simplify", "FullSimplify"] {
    for (body, expected) in [
      ("(-Sqrt[27]-Sqrt[21])/Sqrt[30]", "-((3 + Sqrt[7])/Sqrt[10])"),
      ("(Sqrt[27]+Sqrt[21])/Sqrt[30]", "(3 + Sqrt[7])/Sqrt[10]"),
      ("(-Sqrt[27]+Sqrt[21])/Sqrt[30]", "(-3 + Sqrt[7])/Sqrt[10]"),
      ("(-1-Sqrt[5])/Sqrt[30]", "-((1 + Sqrt[5])/Sqrt[30])"),
    ] {
      let code = format!("{function}[{body}]");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }
}

#[test]
fn simplify_combines_common_roots_across_radical_denominators() {
  for function in ["Simplify", "FullSimplify"] {
    for (body, expected) in [
      (
        "(3*Sqrt[2]-Sqrt[10])/Sqrt[17]",
        "-(Sqrt[2/17]*(-3 + Sqrt[5]))",
      ),
      (
        "(5*Sqrt[3]-2*Sqrt[21])/Sqrt[11]",
        "Sqrt[3/11]*(5 - 2*Sqrt[7])",
      ),
      ("(3*Sqrt[2]+Sqrt[10])/Sqrt[17]", "Sqrt[2/17]*(3 + Sqrt[5])"),
      (
        "(-3*Sqrt[2]-Sqrt[10])/Sqrt[17]",
        "-(Sqrt[2/17]*(3 + Sqrt[5]))",
      ),
      (
        "(7*Sqrt[5]-Sqrt[35])/Sqrt[13]",
        "-(Sqrt[5/13]*(-7 + Sqrt[7]))",
      ),
      ("(Sqrt[2]+Sqrt[5])/3", "(Sqrt[2] + Sqrt[5])/3"),
    ] {
      let code = format!("{function}[{body}]");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }
}

#[test]
fn full_simplify_extracts_square_content_from_nested_root_candidates() {
  for (body, expected) in [
    ("3*Sqrt[2]-Sqrt[10]", "2*Sqrt[7 - 3*Sqrt[5]]"),
    ("6*Sqrt[2]-2*Sqrt[10]", "4*Sqrt[7 - 3*Sqrt[5]]"),
    ("Sqrt[10]-3*Sqrt[2]", "Sqrt[2]*(-3 + Sqrt[5])"),
    ("Sqrt[2]+Sqrt[10]", "Sqrt[2] + Sqrt[10]"),
    ("3*Sqrt[2]+Sqrt[10]", "Sqrt[2]*(3 + Sqrt[5])"),
    ("5*Sqrt[2]-Sqrt[10]", "-(Sqrt[2]*(-5 + Sqrt[5]))"),
  ] {
    let code = format!("FullSimplify[{body}]");
    assert_eq!(interpret(&code).unwrap(), expected, "{code}");
  }
}

#[test]
fn full_simplify_nests_opposite_sign_radicals_only_when_cheaper() {
  for (body, expected) in [
    ("2*Sqrt[3]-Sqrt[2]", "Sqrt[14 - 4*Sqrt[6]]"),
    ("Sqrt[2]-2*Sqrt[3]", "Sqrt[2] - 2*Sqrt[3]"),
    ("3*Sqrt[2]-Sqrt[7]", "3*Sqrt[2] - Sqrt[7]"),
    ("Sqrt[7]-3*Sqrt[2]", "-3*Sqrt[2] + Sqrt[7]"),
  ] {
    let code = format!("FullSimplify[{body}]");
    assert_eq!(interpret(&code).unwrap(), expected, "{code}");
  }
}

#[test]
fn cancel_normalizes_numerator_content_with_factored_denominators() {
  for (code, expected) in [
    ("Cancel[(4-4*x)/(x+3*x^2)]", "(-4*(-1 + x))/(x*(1 + 3*x))"),
    ("Cancel[(2-2*x)/(x+3*x^2)]", "(-2*(-1 + x))/(x*(1 + 3*x))"),
    ("Cancel[(6-6*x)/(x*(2+5*x))]", "(-6*(-1 + x))/(x*(2 + 5*x))"),
    (
      "Cancel[(2-2*x^2)/(x*(1+3*x))]",
      "(-2*(-1 + x^2))/(x*(1 + 3*x))",
    ),
    ("Cancel[(2+2*x)/(x*(1+3*x))]", "(2*(1 + x))/(x*(1 + 3*x))"),
    ("Cancel[(1-x)/(x*(1+3*x))]", "(1 - x)/(x*(1 + 3*x))"),
    ("Cancel[(2*x+2*x^2)/(1+3*x)]", "(2*(x + x^2))/(1 + 3*x)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn simplify_extracts_common_radicals_with_negative_unit_cofactors() {
  for (body, expected) in [
    (
      "(Sqrt[6]/(-Sqrt[3]))*(Sqrt[21]-Sqrt[6])",
      "-(Sqrt[3]*(-2 + Sqrt[14]))",
    ),
    ("2*Sqrt[3]-Sqrt[42]", "-(Sqrt[3]*(-2 + Sqrt[14]))"),
    ("3*Sqrt[2]-Sqrt[10]", "-(Sqrt[2]*(-3 + Sqrt[5]))"),
    ("3*Sqrt[3]-Sqrt[42]", "-(Sqrt[3]*(-3 + Sqrt[14]))"),
    ("2*Sqrt[5]-Sqrt[70]", "-(Sqrt[5]*(-2 + Sqrt[14]))"),
    ("4*Sqrt[3]-2*Sqrt[42]", "-2*Sqrt[3]*(-2 + Sqrt[14])"),
    ("2*Sqrt[3]-3*Sqrt[42]", "2*Sqrt[3] - 3*Sqrt[42]"),
    ("3*Sqrt[3]-2*Sqrt[42]", "3*Sqrt[3] - 2*Sqrt[42]"),
    ("-2*Sqrt[3]+Sqrt[42]", "Sqrt[3]*(-2 + Sqrt[14])"),
    ("2*Sqrt[3]+Sqrt[42]", "Sqrt[3]*(2 + Sqrt[14])"),
    ("2*Sqrt[3]-Sqrt[7]", "2*Sqrt[3] - Sqrt[7]"),
  ] {
    let code = format!("Simplify[{body}]");
    assert_eq!(interpret(&code).unwrap(), expected, "{code}");
  }
}

mod simplify_list_scalar_equations {
  use super::*;

  /// `Equal` leaves a list compared with a number unevaluated, and so do
  /// Simplify and FullSimplify; two lists of different lengths are decided.
  #[test]
  fn list_against_a_number_stays_unevaluated() {
    assert_eq!(interpret("{1, 2} == 3").unwrap(), "{1, 2} == 3");
    assert_eq!(interpret("Simplify[{1, 2} == 3]").unwrap(), "{1, 2} == 3");
    assert_eq!(
      interpret("FullSimplify[{a, b} == Pi]").unwrap(),
      "{a, b} == Pi"
    );
    assert_eq!(
      interpret("Simplify[Infinity == {a}]").unwrap(),
      "Infinity == {a}"
    );
    assert_eq!(
      interpret("FullSimplify[{1., 2} != Infinity]").unwrap(),
      "{1., 2} != Infinity"
    );
    assert_eq!(interpret("Simplify[{a, b} == c]").unwrap(), "{a, b} == c");
    assert_eq!(interpret("Simplify[{1, 2} == {1, 2, 3}]").unwrap(), "False");
  }

  /// The undecided condition of an `If` stays held.
  #[test]
  fn keeps_if_condition() {
    assert_eq!(
      interpret(
        "r = {2.5, 1}; FullSimplify[{If[r == Infinity, 1 == 0, x == r[[1]]]}]"
      )
      .unwrap(),
      "{If[{2.5, 1} == Infinity, 1 == 0, x == r[[1]]]}"
    );
  }
}

// A relation that is not a comparison splits an Inequality chain there.
// Regression: Solve rewrote such an Inequality into comparisons, got it
// back unchanged and recursed until the stack overflowed (crash fuzzer).
mod inequality_with_unknown_relation {
  use super::*;

  #[test]
  fn splits_at_unknown_relations() {
    for (input, expected) in [
      (
        "Inequality[0, Less, x, Ldss, 3]",
        "0 < x && Inequality[x, Ldss, 3]",
      ),
      (
        "Inequality[0, Less, x, Ldss, 3, Less, 5]",
        "0 < x && Inequality[x, Ldss, 3]",
      ),
      ("Inequality[a, Ldss, b]", "Inequality[a, Ldss, b]"),
      (
        "Inequality[0, Ldss, x, Foo, 3]",
        "Inequality[0, Ldss, x] && Inequality[x, Foo, 3]",
      ),
      ("Inequality[1, Less, 2, Ldss, x]", "Inequality[2, Ldss, x]"),
      (
        "Inequality[0, Less, x, Less, y, Ldss, z]",
        "Inequality[0, Less, x, Less, y] && Inequality[y, Ldss, z]",
      ),
      ("Inequality[5, Less, 3, Ldss, x]", "False"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn solve_does_not_recurse_forever() {
    let r = woxi::interpret_with_stdout(
      "Solve[Inequality[0, Ldss, x, LessEqual, 3], x]",
    )
    .unwrap();
    assert_eq!(r.result, "Solve[Inequality[0, Ldss, x] && x <= 3, x]");
    assert_eq!(r.warnings.len(), 1);
    assert!(r.warnings[0].starts_with("Solve::naqs: "));
  }
}

// A system with a part that is no equation or inequality is rejected as a
// whole with Solve::naqs instead of having that part ignored.
#[test]
fn solve_rejects_non_relational_system_parts() {
  for code in ["Solve[{x == 1, y}, x]", "Solve[x^2 == 2 && f[x], x]"] {
    let r = woxi::interpret_with_stdout(code).unwrap();
    assert_eq!(r.result, code, "{code}");
    assert_eq!(r.warnings.len(), 1, "{code}");
    assert!(r.warnings[0].starts_with("Solve::naqs: "), "{code}");
  }
  assert_eq!(interpret("Solve[{x == 1, True}, x]").unwrap(), "{{x -> 1}}");
  assert_eq!(
    interpret("Solve[{x == 1, Element[x, Reals]}, x]").unwrap(),
    "{{x -> 1}}"
  );
}

// FullSimplify's polynomial part plus remainder is returned as one
// canonical sum. Found by the differential fuzzer.
#[test]
fn full_simplify_returns_a_canonical_sum() {
  assert_eq!(
    interpret("FullSimplify[(-5 + 2 x - 5 x^2 + 5 x^3)/x]").unwrap(),
    "2 - 5/x - 5*x + 5*x^2"
  );
}

// Together orients every sum factor of a *product* numerator by its
// FactorTerms content (the lex-leading term's sign moves out), while a lone
// sum numerator keeps its form. All wolframscript-verified.
mod together_product_numerator_orientation {
  use super::*;

  #[test]
  fn sum_factors_of_a_product_are_oriented() {
    for (code, expected) in [
      ("Together[x (3 - 4 x)/(1 + y)]", "-((x*(-3 + 4*x))/(1 + y))"),
      ("Together[x (3 - 4 x)]", "-(x*(-3 + 4*x))"),
      ("Together[(1 - x) (2 - x)]", "(-2 + x)*(-1 + x)"),
      ("Together[2 (3 - 4 x)/(1 + y)]", "(-2*(-3 + 4*x))/(1 + y)"),
      ("Together[(1/2 - x) y/z]", "-1/2*((-1 + 2*x)*y)/z"),
      ("Together[(b - a) (c - d)/e]", "-(((a - b)*(c - d))/e)"),
      ("Together[(-a - b) c/e]", "-(((a + b)*c)/e)"),
      (
        "Together[x (3 - x (4 + 5 x))/y]",
        "-((x*(-3 + 4*x + 5*x^2))/y)",
      ),
      ("Together[a (b (c + d) + 1)/y]", "(a*(1 + b*c + b*d))/y"),
      ("Together[y (1 - Sin[x])/z]", "-((y*(-1 + Sin[x]))/z)"),
      ("Together[x (3 - 4 x)/(1 + x)]", "-((x*(-3 + 4*x))/(1 + x))"),
      (
        "Together[x (3 - 4 x)/(4 + 2 y)]",
        "-1/2*(x*(-3 + 4*x))/(2 + y)",
      ),
      (
        "Together[x (3 - 4 x)/(4 + 2 x)]",
        "-1/2*(x*(-3 + 4*x))/(2 + x)",
      ),
      ("Together[x (1 + x)/(4 + 2 x)]", "(x*(1 + x))/(2*(2 + x))"),
      (
        "Together[x (3 - 4 x)/(y (1 - y))]",
        "(x*(-3 + 4*x))/((-1 + y)*y)",
      ),
      (
        "Together[x (3 - x (4 + 5 x))/(-4 + 2 x)]",
        "-1/2*(x*(-3 + 4*x + 5*x^2))/(-2 + x)",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn lone_sums_and_inexact_or_complex_factors_keep_their_form() {
    for (code, expected) in [
      ("Together[(3 - 4 x)/(1 + y)]", "(3 - 4*x)/(1 + y)"),
      ("Together[(1 - x)/x]", "(1 - x)/x"),
      ("Together[y (a - Sin[x])/z]", "(y*(a - Sin[x]))/z"),
      ("Together[(1 - 2 I x) y/z]", "((1 - (2*I)*x)*y)/z"),
      ("Together[(x (3 - 4 x))^k]", "((3 - 4*x)*x)^k"),
      ("Together[(1 - x)^k x/y]", "((1 - x)^k*x)/y"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

// FactorTermsList takes its sign from the lex-leading term, with variables
// in canonical expression order (symbols before Cos[x] before Sin[x]) and a
// rational exponent counting by value (x outranks Sqrt[x]).
#[test]
fn factor_terms_list_sign_follows_canonical_variable_order() {
  for (code, expected) in [
    ("FactorTermsList[a - Sin[x]]", "{1, a - Sin[x]}"),
    ("FactorTermsList[Cos[x] - Sin[x]]", "{1, Cos[x] - Sin[x]}"),
    ("FactorTermsList[Sin[x] - Cos[x]]", "{-1, Cos[x] - Sin[x]}"),
    ("FactorTermsList[b - a]", "{-1, a - b}"),
    ("FactorTermsList[x y - x^2]", "{-1, x^2 - x*y}"),
    ("FactorTermsList[x - x^2 y]", "{-1, -x + x^2*y}"),
    ("FactorTermsList[Sqrt[x] - x]", "{-1, -Sqrt[x] + x}"),
    ("FactorTermsList[1 - Sin[x]]", "{-1, -1 + Sin[x]}"),
    ("FactorTermsList[-x/2 - y/3]", "{-1/6, 3*x + 2*y}"),
    ("FactorTermsList[1 - E x]", "{1, 1 - E*x}"),
    ("FactorTermsList[-Pi + x]", "{1, -Pi + x}"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

// With symbolic coefficients the Euclidean remainders are rational functions
// whose zero coefficients only show after canceling; uncanceled, the loop
// never saw a zero remainder and ran on with growing expressions (a hang
// found by the interpret fuzzer). wolframscript-verified.
#[test]
fn polynomial_extended_gcd_symbolic_coefficients_terminate() {
  for (code, expected) in [
    (
      "PolynomialExtendedGCD[x^3 a + 1, x^2 + 1, x]",
      "{1, {(1 + a*x)/(1 + a^2), (a^2 - a*x - a^2*x^2)/(1 + a^2)}}",
    ),
    (
      "PolynomialExtendedGCD[(x - a) (x - b), (x - a) (x + b), x]",
      "{-a + x, {-1/2*1/b, 1/(2*b)}}",
    ),
    (
      "PolynomialExtendedGCD[x^2 + a, x + 1, x]",
      "{1, {(1 + a)^(-1), (1 - x)/(1 + a)}}",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

// Equation systems with nothing to solve for, or a divisor that is no
// polynomial, used to index past an empty list and panic (found by the
// interpret fuzzer). All wolframscript-verified except the last, which
// wolframscript does not finish.
#[test]
fn solve_degenerate_systems() {
  for (code, expected) in [
    ("Solve[{}, x]", "{{}}"),
    ("Solve[{}, {x, y}]", "{{}}"),
    ("Solve[{}]", "{{}}"),
    ("NSolve[{}, x]", "{{}}"),
    ("NSolve[{}]", "{{}}"),
    ("NSolve[{0. == 0}]", "{{}}"),
    ("NSolve[True]", "{{}}"),
    ("NSolve[False]", "{}"),
    ("NSolve[{x}]", "{{x -> 0.}}"),
    // `ey` is defined by the others; it used to stall the elimination. The
    // radical form of `ez` differs from wolframscript's (see
    // conformance_gaps.md), so only the rest is checked.
    (
      "Sort[{ex, ey} /. Solve[{ey == ez a q ex + ez == 0, ex^2 + ey^2 + ez^2 == 1}, {ex, ey, ez}] /. a -> 2]",
      "{{-1, 0}, {1, 0}, {-1/2*1/q, 0}, {-1/2*1/q, 0}}",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

// A linear system with machine numbers keeps a small right-hand side it
// states outright: only rounding noise left by cancellation is snapped to
// zero, judged against the terms that cancelled, and pivots are judged
// against the coefficients alone, never against the right-hand side.
mod solve_linear_machine_small_right_hand_sides {
  use super::*;

  fn solve(input: &str) -> (String, bool) {
    clear_state();
    let out = interpret(input).unwrap();
    let ratnz = woxi::get_captured_messages_raw()
      .iter()
      .any(|m| m.contains("ratnz"));
    (out, ratnz)
  }

  #[test]
  fn small_stated_values_stay() {
    assert_eq!(
      solve("Solve[{x == 1.*^-12, y == 1}, {x, y}]"),
      ("{{x -> 1.*^-12, y -> 1.}}".to_string(), false)
    );
    assert_eq!(
      solve("Solve[{2.*x + y == 1.*^-12, -2.*x + y == -1.*^-12}, {x, y}]"),
      ("{{x -> 5.*^-13, y -> 0.}}".to_string(), false)
    );
    assert_eq!(
      solve("Solve[{4.*x == 2.*^-20, y - x == 0}, {x, y}]"),
      ("{{x -> 5.*^-21, y -> 5.*^-21}}".to_string(), false)
    );
  }

  /// Two nearly parallel lines meeting close to the origin.
  #[test]
  fn nearly_parallel_lines() {
    let (out, ratnz) = solve(
      "Solve[{y == 0.8 - 22918.311790689946*(0.00003490658506198784 + x), \
       y == 0.8 + 22918.311790689946*(-0.00003490658506208581 + x)}, {x, y}]",
    );
    assert!(!ratnz);
    assert!(out.starts_with("{{x -> 4.898"), "{out}");
  }

  #[test]
  fn large_right_hand_side() {
    assert_eq!(
      solve("Solve[{x + y == 1.*^15, x - y == 1.}, {x, y}]"),
      (
        "{{x -> 5.000000000000005*^14, y -> 4.999999999999995*^14}}"
          .to_string(),
        false
      )
    );
  }

  /// Rounding noise from cancellation still vanishes, so a dependent
  /// system stays underdetermined rather than inconsistent.
  #[test]
  fn cancellation_noise_vanishes() {
    assert_eq!(
      solve("Solve[{0.1 x + 0.2 y == 0.3, 0.3 x + 0.6 y == 0.9}, {x, y}]").0,
      "{{y -> 1.5 - 0.5*x}}"
    );
  }
}

/// Linear systems whose coefficients are rational functions of a parameter.
mod solve_rational_function_coefficients {
  use super::*;

  /// The coefficient of `x` cancels to zero, so `x` stays free.
  #[test]
  fn singular_system_keeps_its_free_variable() {
    clear_state();
    let r = interpret_with_stdout(
      "Solve[{c0 + c1 (a/(1 - a) + a/(a - 1)) == 0, c1 - c2 == 0}, {c0, c1, c2}]",
    )
    .unwrap();
    assert_eq!(r.result, "{{c0 -> 0, c2 -> c1}}");
  }

  /// The parametric solution of a singular system is found, not just the
  /// trivial one, and its coefficients come out brought together.
  #[test]
  fn parametric_solution_is_found_and_reduced() {
    clear_state();
    assert_eq!(
      interpret(
        "Quiet[Solve[{c0 + (1 + 1/(1 - a)) c1 == 0, \
         (a/(1 - a) + 1) c0 + (2 - a)/(1 - a)^2 c1 == 0}, {c0, c1}]]"
      )
      .unwrap(),
      interpret("Quiet[Solve[{c0 + (2 - a)/(1 - a) c1 == 0}, {c0, c1}]]")
        .unwrap()
    );
  }

  #[test]
  fn regular_system_with_rational_coefficients() {
    clear_state();
    assert_eq!(
      interpret("Solve[{a/(1 - a) x + y == 1, x - y/(a + 1) == 2}, {x, y}]")
        .unwrap(),
      "{{x -> (-3 + a + 2*a^2)/(-1 - a + a^2), y -> (1 - 2*a - 3*a^2)/(1 + a - a^2)}}"
    );
  }
}

/// `True` among the equations (what `0 == 0` evaluates to) constrains
/// nothing; `False` rules out every solution.
mod solve_with_boolean_equations {
  use super::*;

  #[test]
  fn true_entries_are_dropped() {
    clear_state();
    assert_eq!(
      interpret("Solve[{x + y == 1, True, x - y == 0}, {x, y}]").unwrap(),
      "{{x -> 1/2, y -> 1/2}}"
    );
    assert_eq!(
      interpret("Solve[{x - 1 == 0, True}, x]").unwrap(),
      "{{x -> 1}}"
    );
  }

  #[test]
  fn false_entry_has_no_solution() {
    clear_state();
    assert_eq!(interpret("Solve[{x == 1, False}, x]").unwrap(), "{}");
  }
}

/// Polynomials whose coefficients (or the arithmetic on them) exceed the
/// machine-integer range.
mod large_coefficient_polynomials {
  use super::*;

  /// The Hensel lift needs a modulus beyond `i128`.
  #[test]
  fn factor_needs_a_big_lifting_modulus() {
    clear_state();
    assert_eq!(
      interpret(
        "Factor[Expand[(1368 x^3 - 6144 x^2 + 1378 x - 17) \
         (13608 x^5 - 32958 x^4 + 45061 x^3 - 20426 x^2 + 486 x + 8)]]"
      )
      .unwrap(),
      "(-17 + 1378*x - 6144*x^2 + 1368*x^3)*(8 + 486*x - 20426*x^2 + \
       45061*x^3 - 32958*x^4 + 13608*x^5)"
    );
  }

  /// Coefficients near the `i128` limit overflowed the derivative and the
  /// Zassenhaus arithmetic (a panic).
  #[test]
  fn factor_coefficients_near_the_machine_limit() {
    clear_state();
    let poly = "Expand[(9 + 320 x)^3 (-729 - 49464 x + 50000 x^2)^4 \
                (-243 - 35028 x + 100000 x^2)^2]";
    let factored = "(9 + 320*x)^3*(-729 - 49464*x + 50000*x^2)^4*\
                    (-243 - 35028*x + 100000*x^2)^2";
    assert_eq!(interpret(&format!("Factor[{poly}]")).unwrap(), factored);
    assert_eq!(
      interpret(&format!("FactorSquareFree[{poly}]")).unwrap(),
      factored
    );
  }

  /// The machine-integer square-free decomposition gave up and reported
  /// the whole polynomial as square-free.
  #[test]
  fn square_free_list_with_large_coefficients() {
    clear_state();
    assert_eq!(
      interpret(
        "FactorSquareFreeList[Expand[(9 + 320 x)^3 (-729 - 49464 x + 50000 x^2)^4]]"
      )
      .unwrap(),
      "{{1, 1}, {9 + 320*x, 3}, {-729 - 49464*x + 50000*x^2, 4}}"
    );
  }

  /// A common factor whose coefficients exceed `i128` is still cancelled.
  #[test]
  fn together_and_cancel_divide_out_a_large_gcd() {
    clear_state();
    let frac =
      "Expand[(3 x^2 + 7 x - 5)^9 (x - 1)]/Expand[(3 x^2 + 7 x - 5)^8 (x + 2)]";
    let reduced = "(5 - 12*x + 4*x^2 + 3*x^3)/(2 + x)";
    assert_eq!(interpret(&format!("Together[{frac}]")).unwrap(), reduced);
    assert_eq!(interpret(&format!("Cancel[{frac}]")).unwrap(), reduced);
  }

  #[test]
  fn polynomial_gcd_of_high_degree_polynomials() {
    clear_state();
    assert_eq!(
      interpret(
        "PolynomialGCD[Expand[(3 x^2 + 7 x - 5)^9 (x - 1)], \
         Expand[(3 x^2 + 7 x - 5)^8 (x + 2)]] === Expand[(3 x^2 + 7 x - 5)^8]"
      )
      .unwrap(),
      "True"
    );
  }
}

/// `Reduce` over the reals for sparse polynomials of high degree: the real
/// roots are counted directly instead of factoring the dense polynomial
/// or finding all of its complex roots.
mod reduce_sparse_real_roots {
  use super::*;

  #[test]
  fn degree_ten_thousand() {
    // 1 - 3 x^7 + x^10000 vanishes near (1/3)^(1/7) and just above 1, and
    // is positive for every negative x.
    assert_eq!(
      interpret("Reduce[x^10000 - 3 x^7 + 1 == 0, x, Reals]").unwrap(),
      "x == Root[1 - 3*#1^7 + #1^10000 & , 1, 0] || \
       x == Root[1 - 3*#1^7 + #1^10000 & , 2, 0]"
    );
  }

  #[test]
  fn negative_root() {
    assert_eq!(
      interpret("Reduce[x^1001 + 3 x^7 + 1 == 0, x, Reals]").unwrap(),
      "x == Root[1 + 3*#1^7 + #1^1001 & , 1, 0]"
    );
  }

  #[test]
  fn zero_and_rational_roots_are_written_out() {
    assert_eq!(
      interpret("Reduce[x^1001 - 3 x^8 + 2 x == 0, x, Reals]").unwrap(),
      "x == 0 || x == 1 || x == Root[2 - 3*#1^7 + #1^1000 & , 1, 0]"
    );
    // The rational root 1 is the second real root, so the `Root` objects
    // are the first and the third.
    assert_eq!(
      interpret("Reduce[x^1002 - x^1001 - 3 x^9 + x^8 + 2 x^7 == 0, x, Reals]")
        .unwrap(),
      "x == 0 || x == 1 || \
       x == Root[2 + #1 - 3*#1^2 - #1^994 + #1^995 & , 1, 0] || \
       x == Root[2 + #1 - 3*#1^2 - #1^994 + #1^995 & , 3, 0]"
    );
  }

  #[test]
  fn polynomial_in_a_power_of_x() {
    // A polynomial in x^40 of degree 250.
    assert_eq!(
      interpret(
        "Length[{ToRules[Reduce[5 + 310 x^4440 - 795 x^5200 - 77 x^8200 \
         + 878 x^10000 == 0, x, Reals]]}]"
      )
      .unwrap(),
      "4"
    );
  }

  #[test]
  fn binomials_keep_their_radicals() {
    assert_eq!(
      interpret("Reduce[x^600 == 2, x, Reals]").unwrap(),
      "x == -2^(1/600) || x == 2^(1/600)"
    );
    assert_eq!(
      interpret("Reduce[x^1000 - 3 x^500 + 2 == 0, x, Reals]").unwrap(),
      "x == -1 || x == 1 || x == -2^(1/500) || x == 2^(1/500)"
    );
  }

  /// A polynomial of high degree in `x^g` is solved for `x^g` first and
  /// takes the real `g`-th roots, instead of finding all its complex
  /// roots: an odd `g` keeps the sign of a negative root, an even one has
  /// none for it.
  #[test]
  fn polynomials_in_a_high_power_take_real_roots() {
    assert_eq!(
      interpret("Reduce[x^1002 + 3 x^501 + 2 == 0, x, Reals]").unwrap(),
      "x == -1 || x == -2^(1/501)"
    );
    assert_eq!(
      interpret("Reduce[x^1000 + 3 x^500 + 2 == 0, x, Reals]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Reduce[x^1000 - 5 x^500 + 6 == 0, x, Reals]").unwrap(),
      "x == -2^(1/500) || x == 2^(1/500) || x == -3^(1/500) || x == 3^(1/500)"
    );
  }

  #[test]
  fn root_objects_of_low_degree_are_filtered_by_counting() {
    assert_eq!(
      interpret("Reduce[x^5 - 3 x + 1 == 0, x, Reals]").unwrap(),
      "x == Root[1 - 3*#1 + #1^5 & , 1, 0] || \
       x == Root[1 - 3*#1 + #1^5 & , 2, 0] || \
       x == Root[1 - 3*#1 + #1^5 & , 3, 0]"
    );
    assert_eq!(
      interpret("Length[{ToRules[Reduce[x^100 - 3 x^7 + 1 == 0, x, Reals]]}]")
        .unwrap(),
      "2"
    );
  }

  #[test]
  fn repeated_root_falls_back_to_factoring() {
    assert_eq!(
      interpret("Reduce[(x - 1)^2 (x + 2) == 0, x, Reals]").unwrap(),
      "x == -2 || x == 1"
    );
  }

  #[test]
  fn root_of_high_degree_stays_canonical() {
    assert_eq!(
      interpret("Root[#^10000 - 3 #^7 + 1 &, 2]").unwrap(),
      "Root[1 - 3*#1^7 + #1^10000 & , 2, 0]"
    );
  }

  #[test]
  fn numeric_value_of_a_real_root_of_high_degree() {
    // x^10000 is far below machine precision near (1/3)^(1/7).
    assert_eq!(
      interpret("N[Root[#^10000 - 3 #^7 + 1 &, 1]] == N[(1/3)^(1/7)]").unwrap(),
      "True"
    );
    // Roots of very different sizes, where the dense root finder does not
    // converge: the four real roots are real numbers in their brackets.
    assert_eq!(
      interpret(
        "p = 150 - 129*#^14 + 510*#^17 - 298*#^36 - 17*#^84 - 24*#^94 \
         + 588*#^96 + 650*#^98 - 841*#^99 - 6*#^100 &; \
         r = Table[N[Root[p, k]], {k, 4}]; \
         {Head /@ r, -141 < r[[1]] < -140, -99/100 < r[[2]] < -95/100, \
         -95/100 < r[[3]] < -9/10, 11/10 < r[[4]] < 2}"
      )
      .unwrap(),
      "{{Real, Real, Real, Real}, True, True, True, True}"
    );
    assert_eq!(
      interpret("Round[10^6 (N[Root[#^10000 - 3 #^7 + 1 &, 2]] - 1)]").unwrap(),
      "69"
    );
  }

  // A machine zero standing as an addend (what `0.5 m 0^2` leaves behind)
  // marks the equation as inexact without keeping the symbolic factor of
  // the coefficients from cancelling.
  #[test]
  fn solve_ignores_machine_zero_addends() {
    for (code, expected) in [
      (
        "Solve[m*9.8*12 + .5 m*0^2 == m*9.8*9.5 + .5 m*v^2, v]",
        "{{v -> -7.}, {v -> 7.}}",
      ),
      (
        "u0 = 0; Solve[m*9.8*12 + .5 m*u0^2 == m*9.8*9.5 + .5 m*v^2, v]",
        "{{v -> -7.}, {v -> 7.}}",
      ),
      ("Solve[0. + m x^2 == 4 m, x]", "{{x -> -2.}, {x -> 2.}}"),
      ("Solve[0. + m x == 4 m, x]", "{{x -> 4.}}"),
      (
        "Solve[0. + 24 m - m v^2/2 == 0, v]",
        "{{v -> -6.928203230275509}, {v -> 6.928203230275509}}",
      ),
      ("Solve[0. + x^2 == 4, x]", "{{x -> -2.}, {x -> 2.}}"),
      ("Solve[0. + 2 x == 4, x]", "{{x -> 2.}}"),
      (
        "Solve[{0. + m x + y == 3 m, y == m}, {x, y}]",
        "{{x -> 2., y -> m}}",
      ),
      ("Solve[m x^2 == 4 m, x]", "{{x -> -2}, {x -> 2}}"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod minimize_constraint_lists {
  use super::*;

  // The constraints of `{f, cons}` may be a list — nested to any depth —
  // standing for their conjunction, as a portfolio optimization builds
  // them (`{Total[w] == 1, (# >= 0 &) /@ w, w.m >= alpha}`).
  #[test]
  fn list_of_constraints() {
    clear_state();
    for (code, expected) in [
      (
        "NMinimize[{x^2 + y^2, {x + y == 1}}, {x, y}]",
        "{0.5, {x -> 0.5, y -> 0.5}}",
      ),
      (
        "NMinimize[{x^2 + y^2, {x + y == 1, {x >= 3/4, y >= 0}}}, {x, y}]",
        "{0.625, {x -> 0.75, y -> 0.25}}",
      ),
      (
        "Minimize[{x^2 + y^2, {x + y == 1}}, {x, y}]",
        "{1/2, {x -> 1/2, y -> 1/2}}",
      ),
      (
        "NMinimize[{w[1]^2 + w[2]^2, {w[1] + w[2] == 1, \
         (# >= 0 &) /@ {w[1], w[2]}, w[1] >= 0.75}}, {w[1], w[2]}]",
        "{0.625, {w[1] -> 0.75, w[2] -> 0.25}}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

// An integer power of a sub-expression that Together combines into a
// fraction is itself one fraction, so the enclosing sum finds its
// denominator (wolframscript-verified).
mod together_integer_power_of_fraction {
  use super::*;

  #[test]
  fn power_of_nested_fraction_in_a_sum() {
    assert_eq!(
      interpret("Together[x/(-9 + (35*x^2)/(2 + 3*x^2))^2 + 1]").unwrap(),
      "(324 + 4*x - 288*x^2 + 12*x^3 + 64*x^4 + 9*x^5)/(4*(-9 + 4*x^2)^2)"
    );
    assert_eq!(
      interpret("Together[(1 + 1/x)^2 + 1]").unwrap(),
      "(1 + 2*x + 2*x^2)/x^2"
    );
  }

  #[test]
  fn negative_power_of_nested_fraction() {
    assert_eq!(
      interpret("Together[1/(-9 + (35*x^2)/(2 + 3*x^2))^4]").unwrap(),
      "(2 + 3*x^2)^4/(16*(-9 + 4*x^2)^4)"
    );
    assert_eq!(
      interpret("Together[1/(1 + 1/x)^2]").unwrap(),
      "x^2/(1 + x)^2"
    );
  }

  #[test]
  fn power_of_plain_fraction() {
    assert_eq!(interpret("Together[(a/b)^3]").unwrap(), "a^3/b^3");
  }
}

// Inverse (hyperbolic) trig functions of an imaginary argument reduce to
// their counterparts, as wolframscript does.
mod inverse_trig_imaginary_argument {
  use super::*;

  #[test]
  fn odd_inverse_functions() {
    assert_eq!(interpret("ArcSin[I x]").unwrap(), "I*ArcSinh[x]");
    assert_eq!(interpret("ArcSin[-2 I x]").unwrap(), "-I*ArcSinh[2*x]");
    assert_eq!(interpret("ArcSin[2 I]").unwrap(), "I*ArcSinh[2]");
    assert_eq!(interpret("ArcTan[I x]").unwrap(), "I*ArcTanh[x]");
    assert_eq!(interpret("ArcSinh[I x]").unwrap(), "I*ArcSin[x]");
    assert_eq!(interpret("ArcTanh[I x]").unwrap(), "I*ArcTan[x]");
    assert_eq!(
      interpret("ArcSin[I Sqrt[2] x/3]").unwrap(),
      "I*ArcSinh[(Sqrt[2]*x)/3]"
    );
  }

  #[test]
  fn reciprocal_inverse_functions() {
    assert_eq!(interpret("ArcCot[I x]").unwrap(), "-I*ArcCoth[x]");
    assert_eq!(interpret("ArcCsc[I x]").unwrap(), "-I*ArcCsch[x]");
    assert_eq!(interpret("ArcCsch[I x]").unwrap(), "-I*ArcCsc[x]");
    assert_eq!(interpret("ArcCoth[I x]").unwrap(), "-I*ArcCot[x]");
  }

  #[test]
  fn mixed_arguments_stay() {
    assert_eq!(interpret("ArcSin[(1 + I) x]").unwrap(), "ArcSin[(1 + I)*x]");
    assert_eq!(interpret("ArcSin[1 + I x]").unwrap(), "ArcSin[1 + I*x]");
    assert_eq!(interpret("ArcCos[I x]").unwrap(), "ArcCos[I*x]");
  }
}

// A non-integer power of a base that depends on the variable is not a
// polynomial term, even when its nominal degree is an integer: `Sqrt[1 +
// x^2]` was counted as degree 1 with coefficient 0, so `Series` dropped it.
// Wolfram's `Coefficient` and `CoefficientList` read such a factor as a
// coefficient, and file a term that is no polynomial at all under x^0.
// Regression for issue #3472.
mod coefficient_list_non_polynomial {
  use super::*;

  #[test]
  fn radical_factors_are_coefficients() {
    for (code, expected) in [
      ("CoefficientList[Sqrt[1 + x^2], x]", "{Sqrt[1 + x^2]}"),
      (
        "CoefficientList[1 + Sqrt[1 + x^2], x]",
        "{1 + Sqrt[1 + x^2]}",
      ),
      (
        "CoefficientList[x + Sqrt[1 + x^2], x]",
        "{Sqrt[1 + x^2], 1}",
      ),
      (
        "CoefficientList[x + (1 + x^4)^(1/2), x]",
        "{Sqrt[1 + x^4], 1}",
      ),
      (
        "CoefficientList[x^2 + x Sqrt[1 + x], x]",
        "{0, Sqrt[1 + x], 1}",
      ),
      (
        "CoefficientList[x^2 Sqrt[x^2 + 1] + Sqrt[x^2 + 1], x]",
        "{Sqrt[1 + x^2], 0, Sqrt[1 + x^2]}",
      ),
      (
        "CoefficientList[x + Sqrt[1 + x^2] y, {x, y}]",
        "{{0, Sqrt[1 + x^2]}, {1, 0}}",
      ),
      ("Coefficient[x Sqrt[1 + x] + x^2, x]", "Sqrt[1 + x]"),
      ("Coefficient[Sqrt[1 + x], x, 0]", "Sqrt[1 + x]"),
      ("Coefficient[Sqrt[1 + x^2] x^2 + x, x, 2]", "Sqrt[1 + x^2]"),
      (
        "Coefficient[x^2 (1 + x^2)^(-1/2) + x, x, 2]",
        "1/Sqrt[1 + x^2]",
      ),
      // A negative integer power is no coefficient.
      ("Coefficient[x/(1 + x), x]", "0"),
      ("Coefficient[x/(1 + x), x, 0]", "0"),
      // Coefficient keeps x^(1 + y) whole.
      ("Coefficient[x^(1 + y) + x, x]", "1"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
    // A power of a base free of the variable is a coefficient.
    assert_eq!(
      interpret("CoefficientList[(1 + x)^2 Sqrt[y], x]").unwrap(),
      "{Sqrt[y], 2*Sqrt[y], Sqrt[y]}"
    );
    assert_eq!(
      interpret("CoefficientList[Sin[x] x^2 + 3^x, x]").unwrap(),
      "{3^x, 0, Sin[x]}"
    );
  }

  #[test]
  fn series_keeps_square_root() {
    assert_eq!(
      interpret("Normal[Series[Sqrt[x^2 + 1]/(1 + x), {x, 0, 3}]]").unwrap(),
      "1 - x + (3*x^2)/2 - (3*x^3)/2"
    );
    assert_eq!(
      interpret("SeriesCoefficient[Sqrt[x^2 + 1]/(1 + x), {x, 0, 2}]").unwrap(),
      "3/2"
    );
    assert_eq!(
      interpret("Normal[Series[x/(x^2 + 1) + Sqrt[x^2 + 3], {x, 0, 4}]]")
        .unwrap(),
      "Sqrt[3] + x + x^2/(2*Sqrt[3]) - x^3 - x^4/(24*Sqrt[3])"
    );
    assert_eq!(
      interpret("Normal[Series[Sqrt[1 + x^4]/(1 - x), {x, 0, 5}]]").unwrap(),
      "1 + x + x^2 + x^3 + (3*x^4)/2 + (3*x^5)/2"
    );
  }

  // A term that is no polynomial in the variable belongs to x^0; a pole
  // there emits CoefficientList::poly, a root of the variable does not.
  #[test]
  fn non_polynomial_terms_go_to_power_zero() {
    for (code, expected, message) in [
      ("CoefficientList[Sqrt[x], x]", "{Sqrt[x]}", None),
      ("CoefficientList[x^2 + Sqrt[x], x]", "{Sqrt[x], 0, 1}", None),
      ("CoefficientList[x + x^(5/2), x]", "{x^(5/2), 1}", None),
      ("CoefficientList[x + x^y, x]", "{x^y, 1}", None),
      ("CoefficientList[1 + x^(2 + y), x]", "{1, 0, x^y}", None),
      (
        "CoefficientList[1/x + Sqrt[x], x]",
        "{x^(-1) + Sqrt[x]}",
        None,
      ),
      (
        "CoefficientList[x + 1/x, x]",
        "{x^(-1), 1}",
        Some("x^(-1) + x"),
      ),
      ("CoefficientList[1/x^2, x]", "{x^(-2)}", Some("x^(-2)")),
      (
        "CoefficientList[x/(1 + x), x]",
        "{x/(1 + x)}",
        Some("x/(1 + x)"),
      ),
      (
        "CoefficientList[x^2 + 1/(1 + x), x]",
        "{(1 + x)^(-1), 0, 1}",
        Some("x^2 + (1 + x)^(-1)"),
      ),
      (
        "CoefficientList[1/x + y, {x, y}]",
        "{{x^(-1), 1}}",
        Some("x^(-1) + y"),
      ),
      ("CoefficientList[0, x]", "{}", None),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
      let msgs = woxi::get_captured_messages_raw();
      let poly: Vec<_> = msgs
        .iter()
        .filter(|m| m.contains("CoefficientList::poly"))
        .collect();
      match message {
        None => assert!(poly.is_empty(), "{code}: {poly:?}"),
        Some(expr) => {
          let expected =
            format!("CoefficientList::poly: {expr} is not a polynomial.");
          assert!(
            poly.len() == 1 && poly[0].contains(&expected),
            "{code}: expected {expected:?}, got {msgs:?}"
          );
        }
      }
    }
  }
}

// A system of equations narrowed by inequalities is solved by solving the
// equations over the reals and dropping the solutions an inequality rules
// out. Eliminating the whole system cylindrically took seconds for two
// circles and a line, too slow for a Manipulate redrawn on every slider move.
mod solve_system_with_inequality_constraints {
  use super::*;

  #[test]
  fn exact_system_keeps_solutions_satisfying_the_inequality() {
    clear_state();
    assert_eq!(
      interpret("Solve[{x^2 + y^2 == 5, x - y == 1, x > 0}, {x, y}]").unwrap(),
      "{{x -> 2, y -> 1}}"
    );
    assert_eq!(
      interpret("Solve[{x^2 + y^2 == 5, x - y == 1, x < 0}, {x, y}]").unwrap(),
      "{{x -> -1, y -> -2}}"
    );
    // The list and conjunction spellings agree.
    assert_eq!(
      interpret("Solve[x^2 + y^2 == 5 && x - y == 1 && x > 0, {x, y}]")
        .unwrap(),
      "{{x -> 2, y -> 1}}"
    );
  }

  #[test]
  fn circle_tangent_to_two_circles_and_a_line() {
    clear_state();
    let start = std::time::Instant::now();
    // Every solution of the equations has a negative radius.
    assert_eq!(
      interpret(
        "NSolve[{(x + 4)^2 + (y - 5)^2 == (r + 10)^2, \
           (x - 4)^2 + (y - 4)^2 == (r + 1)^2, y - 1.5 == -r, r > 0}, \
           {x, y, r}, Reals]"
      )
      .unwrap(),
      "{}"
    );
    assert_eq!(
      interpret(
        "Round[10^6 {x, y, r} /. NSolve[{(x + 4)^2 + (y - 5)^2 == (r - 10.)^2, \
           (x - 4)^2 + (y - 4)^2 == (r + 8.45)^2, y + 2.4 == r, r > 0}, \
           {x, y, r}, Reals]]"
      )
      .unwrap(),
      "{{-8717355, 2020492, 4420492}}"
    );
    assert!(start.elapsed().as_secs() < 3, "took {:?}", start.elapsed());
  }
}

mod simplify_function_arguments {
  use super::*;

  #[test]
  fn arguments_shrink_independently() {
    for (code, expected) in [
      ("Simplify[g[2 x + 2 y]]", "g[2*(x + y)]"),
      ("Simplify[Log[2 x + 2 x y]]", "Log[2*x*(1 + y)]"),
      ("Simplify[f[(x^2 - 1)/(x - 1)]]", "f[1 + x]"),
      ("Simplify[Cos[y - x*(-1 + 2*y)]]", "Cos[x + y - 2*x*y]"),
      // A tie in leaf count keeps the argument as written.
      ("Simplify[f[x + x y]]", "f[x + x*y]"),
      (
        "Simplify[{x + x y, f[2 a + 2 b]}]",
        "{x*(1 + y), f[2*(a + b)]}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn equal_arguments_written_differently_cancel() {
    for (code, expected) in [
      ("Simplify[Cos[y - x*(-1 + 2*y)] - Cos[x + y - 2*x*y]]", "0"),
      ("Simplify[f[y - x*(-1 + 2*y)] - f[x + y - 2 x y]]", "0"),
      ("Simplify[Sin[(x^2 - 1)/(x - 1)]^2 + Cos[x + 1]^2]", "1"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

/// SimplifyCount ties of a univariate quotient: a monomial numerator's
/// coefficient joins the flat Times (`-(x/(-2 + x))` costs 11, as its flip
/// `x/(2 - x)` does, and the input stays), and a flip beats the numerator's
/// minus-pull.
mod simplify_quotient_flip_ties {
  use super::*;

  #[test]
  fn ties() {
    for (code, expected) in [
      ("Simplify[-x/(-2 + x)]", "-(x/(-2 + x))"),
      ("Simplify[-x^2/(-2 + x)]", "-(x^2/(-2 + x))"),
      ("Simplify[-x/(1 - x)]", "x/(-1 + x)"),
      ("Simplify[(-2 - x)/(-2 + x)]", "(2 + x)/(2 - x)"),
      ("Simplify[(-1 - x)/(-2 + x)]", "(1 + x)/(2 - x)"),
      ("Simplify[(-1 - 2 x)/(-2 + x)]", "(1 + 2*x)/(2 - x)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

/// FactorSquareFreeList orders its factors as Wolfram does: by degree in
/// y = x^g (g the gcd of the exponents, the bare factor x being y), then
/// as Sort orders the polynomials in y.
mod factor_square_free_list_order {
  use super::*;

  #[test]
  fn order() {
    for (code, expected) in [
      (
        "FactorSquareFreeList[5 x - 5 x^3]",
        "{{-5, 1}, {x, 1}, {-1 + x^2, 1}}",
      ),
      (
        "FactorSquareFreeList[x^4 - x^2]",
        "{{1, 1}, {-1 + x^2, 1}, {x, 2}}",
      ),
      (
        "FactorSquareFreeList[Expand[x^2 (x^4 - 2)]]",
        "{{1, 1}, {x, 2}, {-2 + x^4, 1}}",
      ),
      (
        "FactorSquareFreeList[Expand[x^6 (x^3 - 2)]]",
        "{{1, 1}, {-2 + x^3, 1}, {x, 6}}",
      ),
      (
        "FactorSquareFreeList[Expand[(3 x + 2) (x^2 + 3)^2]]",
        "{{1, 1}, {2 + 3*x, 1}, {3 + x^2, 2}}",
      ),
      (
        "FactorSquareFreeList[Expand[(x^2 + 1) (x^2 - x + 2)^2]]",
        "{{1, 1}, {1 + x^2, 1}, {2 - x + x^2, 2}}",
      ),
      (
        "FactorSquareFreeList[Expand[(x^2 - x + 3)^2 (x^2 + x + 3)]]",
        "{{1, 1}, {3 - x + x^2, 2}, {3 + x + x^2, 1}}",
      ),
      (
        "FactorSquareFreeList[Expand[x (x - 1)^2]]",
        "{{1, 1}, {-1 + x, 2}, {x, 1}}",
      ),
      (
        "FactorSquareFreeList[(5 x + 5 x^2 - 5 x^3)^2]",
        "{{25, 1}, {x, 2}, {-1 - x + x^2, 2}}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

/// A power of a sum lists the factors of its base, whose own exponent gcd
/// sets the order; sums in different variables keep the product order.
mod factor_square_free_product_order {
  use super::*;

  #[test]
  fn order() {
    for (code, expected) in [
      (
        "FactorSquareFreeList[(x - x^3)^2]",
        "{{1, 1}, {x, 2}, {-1 + x^2, 2}}",
      ),
      (
        "FactorSquareFreeList[(x^2 - x^4)^2]",
        "{{1, 1}, {-1 + x^2, 2}, {x, 4}}",
      ),
      (
        "FactorSquareFreeList[x^2 (x^2 - 2)^2]",
        "{{1, 1}, {-2 + x^2, 2}, {x, 2}}",
      ),
      (
        "FactorSquareFreeList[(3 + x^3) (2 + y)]",
        "{{1, 1}, {3 + x^3, 1}, {2 + y, 1}}",
      ),
      (
        "FactorSquareFree[(3 + x^3) (2 + y)^2]",
        "(3 + x^3)*(2 + y)^2",
      ),
      (
        "FactorSquareFree[(5 x + 5 x^2 - 5 x^3)^2]",
        "25*x^2*(-1 - x + x^2)^2",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

/// Simplify and FullSimplify try TrigExpand as one of their
/// transformations, so identities between multiple or summed angles and
/// their plain-angle forms cancel (issue #3693). The expanded form is kept
/// only when it is strictly simpler.
mod simplify_trig_expansion {
  use super::*;

  #[test]
  fn multiple_and_sum_angle_identities_cancel() {
    for (code, expected) in [
      ("Simplify[Sin[2x] - 2 Sin[x] Cos[x]]", "0"),
      ("FullSimplify[Sin[2x] - 2 Sin[x] Cos[x]]", "0"),
      ("Simplify[Cos[2x] - (1 - 2 Sin[x]^2)]", "0"),
      ("FullSimplify[Cos[2x] - (1 - 2 Sin[x]^2)]", "0"),
      ("Simplify[Sin[x+y] - Sin[x] Cos[y] - Cos[x] Sin[y]]", "0"),
      (
        "FullSimplify[Sin[x+y] - Sin[x] Cos[y] - Cos[x] Sin[y]]",
        "0",
      ),
      ("Simplify[Cos[3x] - 4 Cos[x]^3 + 3 Cos[x]]", "0"),
      ("Simplify[Cos[4x] - 8 Cos[x]^4 + 8 Cos[x]^2 - 1]", "0"),
      ("Simplify[Sinh[2x] - 2 Sinh[x] Cosh[x]]", "0"),
      ("Simplify[Cosh[2x] - Cosh[x]^2 - Sinh[x]^2]", "0"),
      ("Simplify[a Sin[2x] - 2 a Sin[x] Cos[x] + b]", "b"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn expanded_form_kept_only_when_simpler() {
    for (code, expected) in [
      ("Simplify[Sin[2x]/(Sin[x] Cos[x])]", "2"),
      ("Simplify[Sin[2x]/Sin[x]]", "2*Cos[x]"),
      ("FullSimplify[Sin[2x]/Sin[x]]", "2*Cos[x]"),
      ("Simplify[Sin[2x] - Sin[x] Cos[x]]", "Cos[x]*Sin[x]"),
      ("Simplify[Cos[x+y] + Cos[x-y]]", "2*Cos[x]*Cos[y]"),
      // Ties and larger expansions keep the input.
      ("Simplify[Sin[a+b] Sin[a-b]]", "Sin[a - b]*Sin[a + b]"),
      ("Simplify[Sin[2x] + Cos[x]^2]", "Cos[x]^2 + Sin[2*x]"),
      ("Simplify[Sin[2x] Cos[x]]", "Cos[x]*Sin[2*x]"),
      ("Simplify[Sin[x+y]]", "Sin[x + y]"),
      ("Simplify[Tan[x+y]]", "Tan[x + y]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  /// Regression: an expansion thousands of leaves long (a cube of a
  /// summed-angle tangent times another cube) was simplified in full before
  /// being thrown away as larger, taking well over ten seconds. Such
  /// expansions are no longer tried.
  #[test]
  fn oversized_expansion_is_not_tried() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret("Simplify[Tan[x+y]^3*Tan[x*y]^3 - Tan[x]*Sin[2*x]]").unwrap(),
      "-2*Sin[x]^2 + Tan[x*y]^3*Tan[x + y]^3"
    );
    let elapsed = start.elapsed();
    assert!(elapsed.as_secs() < 8, "took {elapsed:?}");
  }
}

// An underdetermined equation that factors was solved for one variable
// only, which keeps the generic branch: `(x - 1) (y + 1) == 0` gave
// `{{y -> -1}}`, dropping `x -> 1`.
mod solve_underdetermined_factored {
  use super::*;

  #[test]
  fn each_factor_is_a_branch() {
    for (code, expected) in [
      (
        "Solve[{(x - 1)*(y + 1) == 0}, {x, y}]",
        "{{x -> 1}, {y -> -1}}",
      ),
      (
        "Solve[(x - 1)*(y + 1) == 0, {y, x}]",
        "{{x -> 1}, {y -> -1}}",
      ),
      ("Solve[x*y == 0, {x, y}]", "{{x -> 0}, {y -> 0}}"),
      (
        "Solve[(x - 1)*(y + 1)*(x + y) == 0, {x, y}]",
        "{{x -> 1}, {y -> -1}, {y -> -x}}",
      ),
      (
        "Solve[(x - 1)^2*(y - 2) == 0, {x, y}]",
        "{{x -> 1}, {y -> 2}}",
      ),
      (
        "Solve[(x^2 - 1)*y == 0, {x, y}]",
        "{{x -> -1}, {x -> 1}, {y -> 0}}",
      ),
      (
        "Solve[{x*y == 0, z == 1}, {x, y, z}]",
        "{{x -> 0, z -> 1}, {y -> 0, z -> 1}}",
      ),
      (
        "Solve[(x - 1)*(x^2 + y^2 - 1) == 0, {x, y}]",
        "{{x -> 1}, {y -> -Sqrt[1 - x^2]}, {y -> Sqrt[1 - x^2]}}",
      ),
      (
        "Solve[(a x - 1) b == 0, {a, b, x}]",
        "{{b -> 0}, {x -> a^(-1)}}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn svars_once() {
    clear_state();
    let result = interpret_with_stdout("Solve[x*y == 0, {x, y}]").unwrap();
    assert_eq!(
      result.warnings,
      vec![
        "Solve::svars: Equations may not give solutions for all \"solve\" \
         variables."
          .to_string()
      ]
    );
  }
}

// A variable list mixing a plain and an indexed variable (`{x, y[1]}`) was
// renamed to fresh names in every position but in the objective only for
// the indexed ones, so the solver never saw `x`.
mod optimize_mixed_plain_and_indexed_variables {
  use super::*;

  #[test]
  fn numeric() {
    for (code, expected) in [
      (
        "NMinimize[(x - 1)^2 + y[1]^2, {x, y[1]}]",
        "{0., {x -> 1., y[1] -> 0.}}",
      ),
      (
        "NMaximize[-(x - 1)^2 - y[1]^2, {x, y[1]}]",
        "{0., {x -> 1., y[1] -> 0.}}",
      ),
      (
        "NMinimize[(y[1] - 1)^2 + x^2, {y[1], x}]",
        "{0., {y[1] -> 1., x -> 0.}}",
      ),
      (
        "NMinimize[(x - 1)^2 + y[1]^2 + z^2, {x, y[1], z}]",
        "{0., {x -> 1., y[1] -> 0., z -> 0.}}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn exact() {
    for (code, expected) in [
      (
        "Minimize[(x - 1)^2 + y[1]^2, {x, y[1]}]",
        "{0, {x -> 1, y[1] -> 0}}",
      ),
      (
        "Maximize[-(x - 1)^2 - y[1]^2, {x, y[1]}]",
        "{0, {x -> 1, y[1] -> 0}}",
      ),
      (
        "Minimize[{(x - 1)^2 + y[1]^2, x + y[1] >= 3}, {x, y[1]}]",
        "{2, {x -> 2, y[1] -> 1}}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn nnum_message_substitutes_indexed_variables() {
    clear_state();
    let result =
      interpret_with_stdout("NMinimize[(x - 1)^2 + y[1]^2 + a, {x, y[1]}]")
        .unwrap();
    assert_eq!(
      result.warnings,
      vec![
        "NMinimize::nnum: The function value 0.5 + a is not a number at \
         {x, y[1]} = {0.5, 0.5}."
          .to_string()
      ]
    );
  }
}

// A zero-dimensional ideal gets its lex basis by FGLM from the
// degree-reverse-lexicographic one. Lex Buchberger alone never finished on the
// gradient of a chain of four squared products.
mod groebner_basis_fglm {
  use super::*;

  #[test]
  fn zero_dimensional_bases() {
    for (code, expected) in [
      (
        "GroebnerBasis[{x^2 + y^2 + z^2 - 1, x - y, y - z^2}, {x, y, z}]",
        "{-1 + z^2 + 2*z^4, y - z^2, x - z^2}",
      ),
      (
        "GroebnerBasis[{x^2 - y, y^2 - x}, {x, y}]",
        "{-y + y^4, x - y^2}",
      ),
      (
        "GroebnerBasis[{x y - 1, y z - 1, z x - 1}, {x, y, z}]",
        "{-1 + z^2, y - z, x - z}",
      ),
      (
        "GroebnerBasis[{x^2 + y, x y - 1}, {x, y}]",
        "{1 + y^3, x + y^2}",
      ),
      (
        "GroebnerBasis[{x y - 1, x^2 - y}, {y, x}]",
        "{-1 + x^3, -x^2 + y}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn chain_of_squared_products() {
    let code = "f = (x1-1)^2 + (x1 x2-1)^2 + (x2-1)^2 + (x2 x3-1)^2 + \
                (x3-1)^2 + (x3 x4-1)^2 + (x4-1)^2; \
                gb = GroebnerBasis[D[f, {{x1, x2, x3, x4}}], {x1, x2, x3, x4}]; \
                {Length[gb], Exponent[gb[[1]], x4], \
                 Table[Exponent[gb[[k]], {x1, x2, x3}], {k, 2, 4}]}";
    assert_eq!(
      interpret(code).unwrap(),
      "{4, 21, {{0, 0, 1}, {0, 1, 0}, {1, 0, 0}}}"
    );
  }
}

// The joint Solve of the gradient eliminated by pseudo-division and never
// finished for four coupled variables; the critical points now come from the
// gradient's lex basis in shape position.
mod minimize_shape_basis {
  use super::*;

  const CHAIN: &str = "f = (x1-1)^2 + (x1 x2-1)^2 + (x2-1)^2 + \
                       (x2 x3-1)^2 + (x3-1)^2 + (x3 x4-1)^2 + (x4-1)^2;";

  #[test]
  fn chain_of_squared_products() {
    for (call, expected) in [
      (
        "Minimize[f, {x1, x2, x3, x4}]",
        "{0, {x1 -> 1, x2 -> 1, x3 -> 1, x4 -> 1}}",
      ),
      (
        "Maximize[-f, {x1, x2, x3, x4}]",
        "{0, {x1 -> 1, x2 -> 1, x3 -> 1, x4 -> 1}}",
      ),
      (
        "NMinimize[f, {x1, x2, x3, x4}]",
        "{0., {x1 -> 1., x2 -> 1., x3 -> 1., x4 -> 1.}}",
      ),
    ] {
      clear_state();
      assert_eq!(
        interpret(&format!("{CHAIN} {call}")).unwrap(),
        expected,
        "{call}"
      );
    }
  }

  #[test]
  fn equal_minima_give_the_least_point() {
    for (code, expected) in [
      (
        "Minimize[x^4 + y^4 - 4 x y, {x, y}]",
        "{-2, {x -> -1, y -> -1}}",
      ),
      (
        "Maximize[-(x^2 - 1)^2 - (y - 2 x)^2, {x, y}]",
        "{0, {x -> -1, y -> -2}}",
      ),
      (
        "Minimize[(x^2 - 1)^2 + (y + x)^2, {x, y}]",
        "{0, {x -> -1, y -> 1}}",
      ),
      (
        "Minimize[(x - 1)^2 (x + 2)^2 + (y - x)^2, {x, y}]",
        "{0, {x -> -2, y -> -2}}",
      ),
      (
        "Minimize[(x^2 - 1)^2 + (y - x)^2 + (z - y)^2, {x, y, z}]",
        "{0, {x -> -1, y -> -1, z -> -1}}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn irrational_minimizer() {
    assert_eq!(
      interpret("Minimize[(x^2 - 2)^2 + (y - x)^2, {x, y}]").unwrap(),
      "{0, {x -> -Sqrt[2], y -> -Sqrt[2]}}"
    );
  }
}

mod exponent_head {
  use super::*;

  // wolframscript-verified: the third argument is applied to the exponents.
  #[test]
  fn applies_head() {
    assert_eq!(interpret("Exponent[x^2 + x, x, h]").unwrap(), "h[1, 2]");
    assert_eq!(interpret("Exponent[x^-2 + x, x, Plus]").unwrap(), "-1");
    assert_eq!(
      interpret("Exponent[{x^2, x^3}, x, h]").unwrap(),
      "{h[2], h[3]}"
    );
    assert_eq!(interpret("Exponent[0, x, h]").unwrap(), "h[]");
    assert_eq!(interpret("Exponent[0, x, List]").unwrap(), "{}");
  }
}

mod roots_and_solve_values_messages {
  use super::*;

  // wolframscript-verified.
  #[test]
  fn roots_needs_an_equation() {
    for (code, shown) in [
      ("Roots[x, x]", "x"),
      ("Roots[x == 1 && y == 2, x]", "x == 1 && y == 2"),
      ("Roots[{x == 1}, x]", "{x == 1}"),
    ] {
      let r = interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, code);
      assert_eq!(
        r.warnings,
        vec![format!("Roots::eqn: {shown} is not an equation.")]
      );
    }
    let r = interpret_with_stdout("Roots[x^2 == 1, 2]").unwrap();
    assert_eq!(
      r.warnings,
      vec!["General::ivar: 2 is not a valid variable."]
    );
    assert_eq!(
      interpret("Roots[x == 1 || x == 2, x]").unwrap(),
      "x == 1 || x == 2"
    );
  }

  #[test]
  fn solve_values_messages_carry_its_name() {
    let r = interpret_with_stdout("SolveValues[x, y]").unwrap();
    assert_eq!(
      r.warnings,
      vec![
        "SolveValues::naqs: x is not a quantified system of equations and inequalities."
      ]
    );
    let r = interpret_with_stdout("SolveValues[x == 1, x, Foo]").unwrap();
    assert_eq!(r.result, "{1}");
    assert_eq!(
      r.warnings,
      vec![
        "SolveValues::bdomv: Warning: Foo is not a valid domain specification. Assuming it is a variable to eliminate."
      ]
    );
  }
}

// A square polynomial system with machine coefficients is solved for all
// its isolated roots (numerically, by homotopy continuation, where the
// rationalized system is beyond exact elimination). Regressions: a
// coefficient off by rounding (`0.1 + 0.2`) rationalized to a fraction
// with a 17-digit denominator, whose exact elimination did not finish or
// lost roots, and a chained equation `a == b == c` was not recognized as
// polynomial, so the inexact elimination dropped roots (or found none).
mod solve_inexact_square_polynomial_systems {
  use super::*;

  /// The roots, each rounded to six decimals (as integers).
  fn rounded(system: &str) -> String {
    clear_state();
    interpret(&format!(
      "Round[10^6 ({{x, y, z}} /. Solve[{system}, {{x, y, z}}])]"
    ))
    .unwrap()
  }

  #[test]
  fn rounded_coefficient_keeps_every_root() {
    // The roots at x == 0, where every term of x (x - y) vanishes, were
    // the ones lost.
    assert_eq!(
      rounded(
        "x (x - y) == 0 && z^2 - (0.1 + 0.2) x == 1 && \
         x^2 + y^2 + z^2 == 2.7"
      ),
      "{{-1000000, -1000000, -836660}, {-1000000, -1000000, 836660}, \
       {0, -1303840, -1000000}, {0, -1303840, 1000000}, \
       {0, 1303840, -1000000}, {0, 1303840, 1000000}, \
       {850000, 850000, -1120268}, {850000, 850000, 1120268}}"
    );
    let messages = woxi::get_captured_messages_raw();
    assert_eq!(messages.iter().filter(|m| m.contains("ratnz")).count(), 1);
  }

  /// Directions `v` along which a triangle's vertices, projected onto
  /// the plane through its centroid orthogonal to `v`, form an
  /// equilateral triangle. Rounding makes the chained system's
  /// coefficients noisy; the elimination found no solution at all.
  #[test]
  fn equilateral_projection_directions() {
    clear_state();
    assert_eq!(
      interpret(
        "onto[p_, g_] := p + ((g - p) . {x, y, z}) {x, y, z}; \
         d2[p_, q_, g_] := Total[(onto[p, g] - onto[q, g])^2]; \
         c = N[{-1/3, 4/5, 0}]; a = {0, 0, 0}; b = {1, 0, 0}; \
         g = (a + b + c)/3; \
         s = Solve[d2[a, b, g] == d2[a, c, g] == d2[b, c, g] && \
         x^2 + y^2 + z^2 == 1, {x, y, z}]; \
         {Length[s], Round[10^6 Cases[{x, y, z} /. s, {__Real}]], \
         Max[Abs[{d2[a, b, g] - d2[a, c, g], d2[a, c, g] - d2[b, c, g], \
         x^2 + y^2 + z^2 - 1} /. s]] < 10^-12}"
      )
      .unwrap(),
      // The two antipodal pairs of real directions, then four complex
      // solutions.
      "{8, {{-805302, 454654, -380497}, {-805302, 454654, 380497}, \
       {805302, -454654, -380497}, {805302, -454654, 380497}}, True}"
    );
  }
}

mod trig_to_exp_expansion_rule {
  use super::*;

  // TrigToExp substitutes each function by its scaled-sum exponential form
  // and expands the result only when that leaves it less than 1.5 times as
  // large by LeafCount.
  #[test]
  fn expands_when_small() {
    for (code, expected) in [
      (
        "TrigToExp[Cos[x]^2]",
        "1/2 + 1/(4*E^((2*I)*x)) + E^((2*I)*x)/4",
      ),
      (
        "TrigToExp[x (Cos[y] - Cos[x])]",
        "-1/2*x/E^(I*x) - (E^(I*x)*x)/2 + x/(2*E^(I*y)) + (E^(I*y)*x)/2",
      ),
      (
        "TrigToExp[Cos[x] (Cos[x] + 1)]",
        "1/2 + 1/(2*E^(I*x)) + E^(I*x)/2 + 1/(4*E^((2*I)*x)) + E^((2*I)*x)/4",
      ),
      (
        "TrigToExp[(Sin[x] - Cos[x])^3]",
        "(-3/4 + (3*I)/4)/E^(I*x) - (3/4 + (3*I)/4)*E^(I*x) + (1/4 + I/4)/E^((3*I)*x) + (1/4 - I/4)*E^((3*I)*x)",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn keeps_the_scaled_sums_when_large() {
    for (code, expected) in [
      (
        "TrigToExp[(Cos[x] + 1)^2]",
        "(1 + (E^(-I*x) + E^(I*x))/2)^2",
      ),
      ("TrigToExp[(2 Cos[x] + 1)^2]", "(1 + E^(-I*x) + E^(I*x))^2"),
      (
        "TrigToExp[Cos[x] Sin[y]]",
        "I/4*(E^(-I*x) + E^(I*x))*(E^(-I*y) - E^(I*y))",
      ),
      (
        "TrigToExp[(Cos[x] + y)^2 + z]",
        "((E^(-I*x) + E^(I*x))/2 + y)^2 + z",
      ),
      (
        "TrigToExp[1/(Cos[x] + 1)]",
        "(1 + (E^(-I*x) + E^(I*x))/2)^(-1)",
      ),
      (
        "TrigToExp[(1 + Cos[2 (x + y)])^2]",
        "(1 + (E^((-2*I)*(x + y)) + E^((2*I)*(x + y)))/2)^2",
      ),
      (
        "TrigToExp[Sin[x]/(Cos[x] + Sin[x])]",
        "(I/2*(E^(-I*x) - E^(I*x)))/(I/2*(E^(-I*x) - E^(I*x)) + (E^(-I*x) + E^(I*x))/2)",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn inside_numeric_functions_and_relations() {
    for (code, expected) in [
      ("TrigToExp[Log[Cos[x]]]", "Log[(E^(-I*x) + E^(I*x))/2]"),
      ("TrigToExp[Abs[Cos[x]]]", "Abs[E^(-I*x) + E^(I*x)]/2"),
      (
        "TrigToExp[Max[Cos[x], 1]]",
        "Max[1, (E^(-I*x) + E^(I*x))/2]",
      ),
      (
        "TrigToExp[Sin[Cos[x]]]",
        "I/2/E^(I/2*(E^(-I*x) + E^(I*x))) - I/2*E^(I/2*(E^(-I*x) + E^(I*x)))",
      ),
      ("TrigToExp[g[Cos[x]]]", "g[Cos[x]]"),
      ("TrigToExp[Cos[x] :> Sin[x]]", "Cos[x] :> Sin[x]"),
      (
        "TrigToExp[Cos[x] == Sin[x]^2]",
        "1/(2*E^(I*x)) + E^(I*x)/2 == 1/2 - 1/(4*E^((2*I)*x)) - E^((2*I)*x)/4",
      ),
      (
        "TrigToExp[Cos[x] -> Sin[x]]",
        "1/(2*E^(I*x)) + E^(I*x)/2 -> I/2/E^(I*x) - I/2*E^(I*x)",
      ),
      (
        "TrigToExp[Cos[x] > 0 && Sin[x] < 1]",
        "1/(2*E^(I*x)) + E^(I*x)/2 > 0 && I/2/E^(I*x) - I/2*E^(I*x) < 1",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod expand_keeps_denominators {
  use super::*;

  // Expand multiplies out numerators only; ExpandDenominator and ExpandAll
  // expand denominators.
  #[test]
  fn denominators_stay_as_written() {
    for (code, expected) in [
      ("Expand[x/(2 (a + b) + c)]", "x/(2*(a + b) + c)"),
      (
        "Expand[(x + y)/(2 (a + b) + c)]",
        "x/(2*(a + b) + c) + y/(2*(a + b) + c)",
      ),
      ("Expand[1/(2 (a + b) + c)]", "(2*(a + b) + c)^(-1)"),
      ("Expand[(2 (a + b) + c)^-2]", "(2*(a + b) + c)^(-2)"),
      ("Expand[x/((a + b)^2 + c)]", "x/((a + b)^2 + c)"),
      ("Expand[1/(I (a + b) + c)]", "(I*(a + b) + c)^(-1)"),
      ("ExpandAll[x/(2 (a + b) + c)]", "x/(2*a + 2*b + c)"),
      ("ExpandDenominator[x/(2 (a + b) + c)]", "x/(2*a + 2*b + c)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod trig_to_exp_reciprocal_hyperbolics {
  use super::*;

  #[test]
  fn coth_arccsch_arcsech() {
    for (code, expected) in [
      ("TrigToExp[Coth[x]]", "(E^(-x) + E^x)/(-E^(-x) + E^x)"),
      (
        "TrigToExp[Coth[2 x + y]]",
        "(E^(-2*x - y) + E^(2*x + y))/(-E^(-2*x - y) + E^(2*x + y))",
      ),
      ("TrigToExp[Csch[x]]", "2/(-E^(-x) + E^x)"),
      ("TrigToExp[ArcCsch[x]]", "Log[Sqrt[1 + x^(-2)] + x^(-1)]"),
      (
        "TrigToExp[ArcSech[x]]",
        "Log[Sqrt[-1 + x^(-1)]*Sqrt[1 + x^(-1)] + x^(-1)]",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod cancel_factorwise {
  use super::*;

  // Cancel works factor by factor on products: content comes out of each
  // sum factor, gcds split numerator and denominator factors, and factors
  // with nothing to cancel stay as written.
  #[test]
  fn products_cancel_factor_by_factor() {
    for (code, expected) in [
      ("Cancel[(x + 1) (x^2 - 1)/(x - 1)]", "(1 + x)^2"),
      ("Cancel[(x + 2) (x^2 - 1)/(x - 1)]", "(1 + x)*(2 + x)"),
      (
        "Cancel[(x^2 - 1) (y^2 - 1)/((x - 1) (y - 1))]",
        "(1 + x)*(1 + y)",
      ),
      ("Cancel[2 (x^2 - 1)/(x - 1)]", "2*(1 + x)"),
      ("Cancel[a (x^2 - 1)/(x + 2)]", "(a*(-1 + x^2))/(2 + x)"),
      ("Cancel[(1 + a) (x^2 - 1)/(x - 1)]", "(1 + a)*(1 + x)"),
      (
        "Cancel[Sqrt[2 - x] (x^2 - 4)/(x - 2)]",
        "Sqrt[2 - x]*(2 + x)",
      ),
      ("Cancel[(2 x + 2) y/(4 x)]", "((1 + x)*y)/(2*x)"),
      ("Cancel[a (2 x + 2)]", "2*a*(1 + x)"),
      ("Cancel[a (2 x + 2)/(4 x + 6)]", "(a*(1 + x))/(3 + 2*x)"),
      (
        "Cancel[(2 x + 2 y) (x - 1)/(x + 3)]",
        "(2*(-1 + x)*(x + y))/(3 + x)",
      ),
      ("Cancel[(x^2 - 1)/((1 - x) y)]", "(-1 - x)/y"),
      ("Cancel[(x^2 - 1)/(2 (x - 1))]", "(1 + x)/2"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // A power b^k with gcd g against the denominator splits into
  // g^k (b/g)^k.
  #[test]
  fn powers_split_by_the_gcd() {
    for (code, expected) in [
      ("Cancel[(x^2 - 1)^2/(x - 1)]", "(-1 + x)*(1 + x)^2"),
      ("Cancel[(x^2 - 1)^3/(x - 1)^2]", "(-1 + x)*(1 + x)^3"),
      ("Cancel[(x^2 - 1)^2/(x^2 + 2 x + 1)]", "(-1 + x)^2"),
      ("Cancel[(2 x + 2)^2/(4 x)]", "(1 + x)^2/x"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod simplify_sine_power_reduction {
  use super::*;

  // Regression for #3971: an even power of Sin reduces to cosines with
  // alternating signs (Sin[x]^2 = (1 - Cos[2 x])/2), not to Sin[2 x].
  #[test]
  fn sin_squared_minus_cos_squared() {
    assert_eq!(
      interpret("Simplify[Sin[x]^2 - Cos[x]^2]").unwrap(),
      "-Cos[2*x]"
    );
    assert_eq!(interpret("Simplify[-Cos[2 x]]").unwrap(), "-Cos[2*x]");
    assert_eq!(
      interpret("FullSimplify[Sin[x]^2 - Cos[x]^2]").unwrap(),
      "-Cos[2*x]"
    );
    assert_eq!(
      interpret("Simplify[Sin[2 x]^2 - Cos[2 x]^2]").unwrap(),
      "-Cos[4*x]"
    );
    assert_eq!(
      interpret("Simplify[Sin[x]^4 - Cos[x]^4]").unwrap(),
      "-Cos[2*x]"
    );
    assert_eq!(
      interpret("Simplify[3 Sin[x]^2 - Cos[x]^2]").unwrap(),
      "1 - 2*Cos[2*x]"
    );
  }
}

mod inverse_trig_of_its_function_on_an_interval {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("Simplify[ArcTan[Tan[t]], -Pi/2 < t < Pi/2]", "t"),
      (
        "Simplify[ArcTan[Tan[t]], t >= -Pi/2 && t < Pi/2]",
        "ArcTan[Tan[t]]",
      ),
      ("Simplify[ArcTan[Tan[t]], 0 < t < 1]", "t"),
      ("Simplify[ArcTan[Tan[t]], t > 0 && t < 1]", "t"),
      ("Simplify[ArcTan[Tan[t]], t > 0 && t < 2]", "ArcTan[Tan[t]]"),
      ("Simplify[ArcTan[Tan[t]], 0 < t < Pi]", "ArcTan[Tan[t]]"),
      ("Simplify[ArcTan[Tan[t]], {t > -Pi/2, t < Pi/2}]", "t"),
      ("Simplify[ArcCot[Cot[t]], -Pi/2 < t < Pi/2]", "t"),
      ("Simplify[ArcCot[Cot[t]], t > 0 && t < Pi/2]", "t"),
      ("Simplify[ArcCot[Cot[t]], 0 < t <= Pi/2]", "t"),
      ("Simplify[ArcCot[Cot[t]], t > -Pi/2 && t < 0]", "t"),
      ("Simplify[ArcCot[Cot[t]], 0 < t < Pi]", "ArcCot[Cot[t]]"),
      ("Refine[ArcTan[Tan[t]], t > -Pi/2 && t < Pi/2]", "t"),
      ("Refine[ArcCot[Cot[t]], t > 0 && t < Pi/2]", "t"),
      ("Simplify[2 ArcTan[Tan[t]] + 1, t > -1 && t < 1]", "1 + 2*t"),
      ("FullSimplify[ArcTan[Tan[t]], t > -Pi/2 && t < Pi/2]", "t"),
      ("Simplify[ArcSin[Sin[t]], {t > -Pi/2, t < Pi/2}]", "t"),
      ("Refine[ArcTan[Tan[x]], -Pi/2 < Re[x] < Pi/2]", "x"),
      ("Simplify[ArcCos[Cos[t]], {t > 0, t < 2, t < 5}]", "t"),
      (
        "Simplify[ArcCos[Cos[t]], t > 0 && t < 2 && t < 5 && t > -3]",
        "t",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod eliminate_matches_the_groebner_normal_form {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("Eliminate[{x, y} == {2 t + 1, t - 3}, t]", "7 + 2*y == x"),
      ("Eliminate[{x == 2 t + 1, y == t - 3}, t]", "7 + 2*y == x"),
      (
        "Eliminate[{{x, y} == {2 t + 1, t - 3}, z == t}, t]",
        "x == 1 + 2*z && y == -3 + z",
      ),
      (
        "Eliminate[{x, y} == {t + 1, t^2}, t]",
        "1 - 2*x + x^2 - y == 0",
      ),
      (
        "Eliminate[{x == t + 1, y == t^2}, t]",
        "1 - 2*x + x^2 - y == 0",
      ),
      ("Eliminate[{x == 3 t, y == 2 t}, t]", "3*y == 2*x"),
      (
        "Eliminate[{x == t/2, y == t/3 + 1}, t]",
        "3*(-1 + y) == 2*x",
      ),
      ("Eliminate[{x == 2 t, y == t^3}, t]", "x^3 - 8*y == 0"),
      ("Eliminate[{x == Cos[t], y == Sin[t]}, t]", "1 - y^2 == x^2"),
      (
        "Eliminate[{2 x + y == z, 3 x - y == 5}, x]",
        "-10 + 3*z == 5*y",
      ),
      (
        "Eliminate[{2 x + 3 y == z, x - y == w}, y]",
        "5*x - z == 3*w",
      ),
      (
        "Eliminate[{a x + y == 1, x - y == 2}, y]",
        "-3 + x + a*x == 0",
      ),
      (
        "Eliminate[{x == 2 s + t, y == s - t, z == s + 3 t}, {s, t}]",
        "5*y + 3*z == 4*x",
      ),
      (
        "Eliminate[{{x, y}, z} == {{2 t + 1, t - 3}, t}, t]",
        "x == 1 + 2*z && y == -3 + z",
      ),
      ("Eliminate[x == 2 t && y == 3 t, t]", "2*y == 3*x"),
      ("Eliminate[{x == t/3 + 1, y == 5 t/6}, t]", "5 + 2*y == 5*x"),
      (
        "Eliminate[{f == x^2 + y^2, x == 2 y}, y]",
        "-4*f + 5*x^2 == 0",
      ),
      ("Eliminate[{x - 2 t == 1, y - t == 4}, t]", "-7 + 2*y == x"),
      ("Eliminate[x^2 + y^2 == 1, t]", "-1 + x^2 + y^2 == 0"),
      ("Eliminate[x^2 - y == 0, t]", "x^2 - y == 0"),
      ("Eliminate[x - y^2 == 0, t]", "-x + y^2 == 0"),
      ("Eliminate[x + y^2 == 3, t]", "-3 + x + y^2 == 0"),
      ("Eliminate[x^2 + y == 3, t]", "-3 + x^2 + y == 0"),
      ("Eliminate[x y == 1, t]", "-1 + x*y == 0"),
      ("Eliminate[x y == x + y, t]", "-x - y + x*y == 0"),
      ("Eliminate[x^2 == 4, t]", "-4 + x^2 == 0"),
      ("Eliminate[x == 4, t]", "x == 4"),
      ("Eliminate[2 x == 4, t]", "x == 2"),
      ("Eliminate[2 x + 3 == 4 y - 7, t]", "-5 + 2*y == x"),
      ("Eliminate[x^2 == y^2, t]", "x^2 - y^2 == 0"),
      ("Eliminate[x^3 + y^3 == z^3, t]", "x^3 + y^3 - z^3 == 0"),
      ("Eliminate[x^2 + y^2 == z^2, t]", "x^2 + y^2 - z^2 == 0"),
      (
        "Eliminate[x^2 + x y + y^2 == 1, t]",
        "-1 + x^2 + x*y + y^2 == 0",
      ),
      (
        "Eliminate[x^2 + y^2 + x == 1, t]",
        "-1 + x + x^2 + y^2 == 0",
      ),
      (
        "Eliminate[x^2 + y^2 + y == 1, t]",
        "-1 + x^2 + y + y^2 == 0",
      ),
      ("Eliminate[a x + b y == c, t]", "-c + a*x + b*y == 0"),
      ("Eliminate[a x + y == 1, t]", "-1 + a*x + y == 0"),
      ("Eliminate[a x^2 + b x + c == 0, t]", "c + b*x + a*x^2 == 0"),
      ("Eliminate[x/2 + y/3 == 1, t]", "-2*(-3 + y) == 3*x"),
      ("Eliminate[x/2 - y/3 == 1, t]", "2*(3 + y) == 3*x"),
      ("Eliminate[2 x + 4 y == 6, t]", "3 - 2*y == x"),
      ("Eliminate[2 x + 4 y + 2 z == 6, t]", "3 - 2*y - z == x"),
      ("Eliminate[x + y + z == 0, t]", "-y - z == x"),
      ("Eliminate[x - y - z == 0, t]", "y + z == x"),
      ("Eliminate[-x - y - z == 1, t]", "-1 - y - z == x"),
      ("Eliminate[y + 2 z == 4 w + 6, t]", "-6 + y + 2*z == 4*w"),
      ("Eliminate[2 x - 3 y == 0, t]", "3*y == 2*x"),
      ("Eliminate[2 x + 3 y == 0, t]", "-3*y == 2*x"),
      ("Eliminate[3 x == 5 y + 10, t]", "5*(2 + y) == 3*x"),
      ("Eliminate[3 x == 5 y + 10 z, t]", "5*(y + 2*z) == 3*x"),
      ("Eliminate[x^4 + y^2 == 1, t]", "-1 + x^4 + y^2 == 0"),
      ("Eliminate[x^2 + y^4 == 1, t]", "-1 + x^2 + y^4 == 0"),
      (
        "Eliminate[2 x^2 + 3 y^2 == 5, t]",
        "-5 + 2*x^2 + 3*y^2 == 0",
      ),
      ("Eliminate[x^2 == 2 y + 3, t]", "-3 + x^2 - 2*y == 0"),
      ("Eliminate[f == m g, t]", "-f + g*m == 0"),
      ("Eliminate[v^2 == u^2 + 2 a s, t]", "2*a*s + u^2 - v^2 == 0"),
      (
        "Eliminate[{x == r Cos[t], y == r Sin[t]}, t]",
        "r^2 - y^2 == x^2",
      ),
      (
        "Eliminate[{v == a t, s == a t^2/2}, t]",
        "-2*a*s + v^2 == 0",
      ),
      (
        "Eliminate[{v == u + a t, s == u t + a t^2/2}, t]",
        "-2*a*s - u^2 + v^2 == 0",
      ),
      ("Eliminate[{x == t^2, y == t^3}, t]", "x^3 - y^2 == 0"),
      (
        "Eliminate[{x == t^2 + 1, y == t^3 - t}, t]",
        "-4 + 8*x - 5*x^2 + x^3 - y^2 == 0",
      ),
      (
        "Eliminate[{a == x + y, b == x*y}, x]",
        "-b + a*y - y^2 == 0",
      ),
      (
        "Eliminate[{a == x + y, b == x*y, c == x^2 + y^2}, {x, y}]",
        "a^2 - 2*b - c == 0",
      ),
      ("Eliminate[{x + y == 3, x - y == 1}, y]", "x == 2"),
      ("Eliminate[{x + y == 3, x - y == 1}, {x, y}]", "True"),
      ("Eliminate[{x == 1, x == 2}, x]", "False"),
      ("Eliminate[{x == 1, y == 2}, x]", "y == 2"),
      ("Eliminate[{x == E^t, y == E^(2 t)}, t]", "y == x^2"),
      ("Eliminate[{x == 1/t, y == t + 1}, t]", "x*y == 1 + x"),
      (
        "Eliminate[{x == Sqrt[t], y == t + 1}, t]",
        "1 + x^2 - y == 0",
      ),
      ("Eliminate[{x == t, y == t, z == t}, t]", "x == y && y == z"),
      (
        "Eliminate[{x == 2 t, y == 3 t, z == t^2}, t]",
        "3*x - 2*y == 0 && y^2 - 9*z == 0",
      ),
      ("Eliminate[{x == y, y == z}, w]", "x == y && y == z"),
      (
        "Eliminate[{f[1] == t + 1, y == t^2}, t]",
        "1 - y - 2*f[1] + f[1]^2 == 0",
      ),
      (
        "Eliminate[{x[1] == t + 1, x[2] == t - 1}, t]",
        "2 + x[2] == x[1]",
      ),
      (
        "Eliminate[{x == 2 t + 1, y == t - 3, 3 z == t}, t]",
        "x == 1 + 6*z && y == 3*(-1 + z)",
      ),
      (
        "Eliminate[{2 x == 3 y, 5 y == 7 z}, w]",
        "2*x == 3*y && 5*y == 7*z",
      ),
      (
        "Eliminate[{x == 2 t, y == 3 t, z == 5 t}, t]",
        "3*x == 2*y && 5*y == 3*z",
      ),
      (
        "Eliminate[{x + y + z == 1, x - y == 3}, t]",
        "x == 3 + y && 2*y == -2 - z",
      ),
      ("Eliminate[{x == 2, y == 3}, t]", "x == 2 && y == 3"),
      ("Eliminate[{2 x == 3, y == 3}, t]", "2*x == 3 && y == 3"),
      (
        "Eliminate[{x == t, y == 2, z == t^2}, t]",
        "-2 + y == 0 && x^2 - z == 0",
      ),
      (
        "Eliminate[{x == y z, y == 2}, t]",
        "-2 + y == 0 && x - 2*z == 0",
      ),
      ("Eliminate[{x == E^t, y == E^(3 t)}, t]", "y == x^3"),
      ("Eliminate[{x == E^t, y == E^(-t)}, t]", "x*y == 1"),
      (
        "Eliminate[{x == 2 Cos[t], y == 3 Sin[t]}, t]",
        "36 - 4*y^2 == 9*x^2",
      ),
      ("Eliminate[{x == t^(1/3), y == t}, t]", "x^3 - y == 0"),
      (
        "Eliminate[{x == Sqrt[1 - t^2], y == 2 t}, t]",
        "-4 + 4*x^2 + y^2 == 0",
      ),
      (
        "Eliminate[{x == t/(1 + t), y == 1/(1 + t)}, t]",
        "1 - y == x",
      ),
      (
        "Eliminate[{x == (1 - t^2)/(1 + t^2), y == 2 t/(1 + t^2)}, t]",
        "1 - y^2 == x^2",
      ),
      ("Eliminate[True, t]", "True"),
      ("Eliminate[False, t]", "False"),
      ("Eliminate[{x == t, False}, t]", "False"),
      ("Eliminate[{x == 2 t, y == t}, {t}]", "2*y == x"),
      ("Eliminate[{x == a t, y == b t}, t]", "-(b*x) + a*y == 0"),
      (
        "Eliminate[{p == 2 (a + b), s == a b}, b]",
        "-2*a^2 + a*p - 2*s == 0",
      ),
      ("Eliminate[{e == m c^2, m == r v}, m]", "-e + c^2*r*v == 0"),
      (
        "Eliminate[{x^2 + y^2 == 1, x + y == s}, y]",
        "-1 + s^2 - 2*s*x + 2*x^2 == 0",
      ),
      ("Eliminate[{x == t}, t]", "True"),
      (
        "Eliminate[{x == u v, y == u^2, z == v^2}, {u, v}]",
        "x^2 - y*z == 0",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod reduce_recognizes_vanishing_coefficients {
  use super::*;

  // A coefficient that is zero only over a common denominator (`1 - a/(1 + a) -\n1/(1 + a)`) drops its variable from the equation.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("Reduce[x == (a x + x)/(a + 1), x]", "True"),
      ("Solve[x == (a x + x)/(a + 1), x]", "{{}}"),
      ("Reduce[x (a + 1) == a x + x, x]", "True"),
      (
        "Reduce[{p, q} == ((p u + q v)/(u^2 + v^2)) {u, v} + ((p v - q u)/(u^2 + v^2)) {v, -u}, {p, q}]",
        "True",
      ),
      ("Reduce[x/(a + 1) == (x a + x)/(a + 1)^2, x]", "True"),
      ("Solve[(a x + x)/(a + 1) == 2, x]", "{{x -> 2}}"),
      ("Reduce[(a x + x)/(a + 1) == 2, x]", "x == 2"),
      (
        "Solve[{x == (a x + x)/(a + 1), y == 1}, {x, y}]",
        "{{y -> 1}}",
      ),
      ("Reduce[(x^2 - 1)/(x - 1) == x + 1, x]", "True"),
      ("Solve[(x^2 - 1)/(x - 1) == x + 1, x]", "{{}}"),
      ("Reduce[x == (a x - x)/(a - 1) + 1, x]", "False"),
      ("Solve[x == (a x - x)/(a - 1) + 1, x]", "{}"),
      ("Reduce[x == (a x + x)/(a + 1) + b, x]", "b == 0"),
      ("Solve[x == (a x + x)/(a + 1) + b, x]", "{}"),
      ("Reduce[x == (a x + x)/(a + 1) && x > 0, x]", "x > 0"),
      ("Reduce[x == (a x + x)/(a + 1) && y == 2, {x, y}]", "y == 2"),
      (
        "Solve[{x == (a x + x)/(a + 1), y == 2}, {x, y}]",
        "{{y -> 2}}",
      ),
      ("Reduce[x^2 == (a x^2 + x^2)/(a + 1), x]", "True"),
      (
        "Solve[x^2 + x == (a x^2 + x^2)/(a + 1) + 3, x]",
        "{{x -> 3}}",
      ),
      ("Reduce[x^2 + x == (a x^2 + x^2)/(a + 1) + 3, x]", "x == 3"),
      ("Reduce[x == x/a + (a - 1) x/a + y, x]", "y == 0"),
      ("Reduce[x == x/a + (a - 1) x/a + y, {x, y}]", "y == 0"),
      ("Solve[x == x/a + (a - 1) x/a, {x, y}]", "{{}}"),
      ("Reduce[1/(1 + a) + a/(1 + a) == 1, x]", "True"),
      ("Reduce[1/(1 + a) + a/(1 + a) == 1, a]", "True"),
      ("Solve[1/(1 + a) + a/(1 + a) == 1, a]", "{{}}"),
      ("Reduce[x + y == x, x]", "y == 0"),
      ("Reduce[x (a + 1) + y == x a + x, x]", "y == 0"),
      ("Reduce[x (a + 1) + y == x a + x + 2, x]", "y == 2"),
      ("Solve[x (a + 1) + y == x a + x + 2, x]", "{}"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod solve_radical_quotients_with_indexed_parameters {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("Solve[(t - a[1])/Sqrt[1 + t^2] == 0, t]", "{{t -> a[1]}}"),
      (
        "Solve[(t b[1] - a[1])/Sqrt[1 + t^2] == 0, t]",
        "{{t -> a[1]/b[1]}}",
      ),
      ("Solve[(t - a)/Sqrt[1 + t^2] == 0, t]", "{{t -> a}}"),
      ("Solve[(t b - a)/Sqrt[1 + t^2] == 0, t]", "{{t -> a/b}}"),
      (
        "Solve[(t^2 - a[1])/Sqrt[1 + t^2] == 0, t]",
        "{{t -> -Sqrt[a[1]]}, {t -> Sqrt[a[1]]}}",
      ),
      ("Solve[(t - a[1])/Sqrt[t] == 0, t]", "{{t -> a[1]}}"),
      (
        "Solve[(t - Subscript[a, 1])/Sqrt[1 + t^2] == 0, t]",
        "{{t -> Subscript[a, 1]}}",
      ),
      (
        "Solve[(t - a[1]) Sqrt[1 + t^2] == 0, t]",
        "{{t -> -I}, {t -> I}, {t -> a[1]}}",
      ),
      ("Solve[(t - a[1])/(1 + t^2)^(3/2) == 0, t]", "{{t -> a[1]}}"),
      (
        "Solve[(t - a[1])/Sqrt[1 + t^2] == 1, t]",
        "{{t -> (-1 + a[1]^2)/(2*a[1])}}",
      ),
      ("Solve[Sqrt[t + a[1]] == 2, t]", "{{t -> 4 - a[1]}}"),
      (
        "Solve[(x[1] - a[1])/Sqrt[1 + x[1]^2] == 0, x[1]]",
        "{{x[1] -> a[1]}}",
      ),
      (
        "Solve[(t - a)/Sqrt[1 + t^2] == 1, t]",
        "{{t -> (-1 + a^2)/(2*a)}}",
      ),
      (
        "Solve[(t^2 - a)/Sqrt[1 + t^2] == 0, t]",
        "{{t -> -Sqrt[a]}, {t -> Sqrt[a]}}",
      ),
      ("Solve[(t^2 - 3 t + 2)/Sqrt[t - 1] == 0, t]", "{{t -> 2}}"),
      ("Solve[t/Sqrt[1 + t^2] == 1/2, t]", "{{t -> 1/Sqrt[3]}}"),
      ("Solve[1/Sqrt[t] + 1/Sqrt[t + 1] == 0, t]", "{}"),
      ("Solve[a[1]/Sqrt[t] == 2, t]", "{{t -> a[1]^2/4}}"),
      (
        "Solve[a[1]/Sqrt[t] + b[2] == 0, t]",
        "{{t -> a[1]^2/b[2]^2}}",
      ),
      (
        "Solve[Sqrt[t + a[1]] == b[1], t]",
        "{{t -> -a[1] + b[1]^2}}",
      ),
      ("Solve[Sqrt[t + f[a, b]] == 2, t]", "{{t -> 4 - f[a, b]}}"),
      (
        "Solve[{Sqrt[x] == a[1], y == x + a[2]}, {x, y}]",
        "{{x -> a[1]^2, y -> a[1]^2 + a[2]}}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod solve_with_variables_to_eliminate {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Solve[{x == t + 1, y == t^2}, y, {t}]",
        "{{y -> (-1 + x)^2}}",
      ),
      (
        "Solve[{x == t + 1, y == 2 t}, y, {t}]",
        "{{y -> 2*(-1 + x)}}",
      ),
      ("Solve[{x == 2 t, y == t^3}, {y}, {t}]", "{{y -> x^3/8}}"),
      ("Solve[{x == 2 t, y == t^3}, y, t]", "{{y -> x^3/8}}"),
      (
        "Solve[{x == t + 1, y == t^2}, x, {t}]",
        "{{x -> 1 - Sqrt[y]}, {x -> 1 + Sqrt[y]}}",
      ),
      (
        "Solve[{x == t + s, y == t - s, z == t s}, z, {t, s}]",
        "{{z -> (x^2 - y^2)/4}}",
      ),
      (
        "Solve[{f[1] == t + 1, y == t^2}, y, {t}]",
        "{{y -> (-1 + f[1])^2}}",
      ),
      (
        "Solve[{x == 3 t, y == 2 t + 1}, y, {t}]",
        "{{y -> (3 + 2*x)/3}}",
      ),
      (
        "Solve[{x == t + 1, y == t^2 + t}, y, {t}]",
        "{{y -> (-1 + x)*x}}",
      ),
      (
        "Solve[{x == Cos[t], y == Sin[t]}, y, {t}]",
        "{{y -> -Sqrt[1 - x^2]}, {y -> Sqrt[1 - x^2]}}",
      ),
      (
        "Solve[{x == t^2, y == t^3}, y, {t}]",
        "{{y -> -x^(3/2)}, {y -> x^(3/2)}}",
      ),
      (
        "Solve[{x == 2 s + t, y == s - t, z == s + 3 t}, {z}, {s, t}]",
        "{{z -> (4*x - 5*y)/3}}",
      ),
      (
        "Solve[{x == 2 s + t, y == s - t, z == s + 3 t}, z, {s, t}]",
        "{{z -> (4*x - 5*y)/3}}",
      ),
      (
        "Solve[{x == t, y == t + 1, z == t^2}, {y, z}, {t}]",
        "{{y -> 1 + x, z -> x^2}}",
      ),
      ("Solve[{x == 1, y == 2}, y, {}]", "{}"),
      ("Solve[{x == a t, y == b t}, y, {t}]", "{{y -> (b*x)/a}}"),
      ("Solve[{x == a t, y == b t}, y, t]", "{{y -> (b*x)/a}}"),
      ("Solve[{x == t, x == t + 1}, x, {t}]", "{}"),
      (
        "Solve[x == t + 1 && y == t^2, y, {t}]",
        "{{y -> (-1 + x)^2}}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}
