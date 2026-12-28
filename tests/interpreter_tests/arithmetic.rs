use super::*;

#[test]
fn symbolic_coefficients_in_sums_keep_monomials_first() {
  for (code, expected) in [
    ("y*(1-x*y)", "y*(1 - x*y)"),
    ("y*(1-2*y)", "(1 - 2*y)*y"),
    ("y*(1-a*y)", "y*(1 - a*y)"),
    ("y*(1-2*x*y)", "y*(1 - 2*x*y)"),
    ("y^2*(1-x*y)", "y^2*(1 - x*y)"),
    ("y*(1-x*y^2)", "y*(1 - x*y^2)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

/// A rational coefficient whose numerator or denominator is a big integer
/// formats like a machine-size one (`x/d`, `n/(d*x)`), not as
/// `1/d*x` or `(n*x^(-1))/d`.
#[test]
fn big_rational_coefficients_format_like_small_ones() {
  let d = "40000000000000000000000000000000000000000000000";
  for (code, expected) in [
    (format!("x/{d}"), format!("x/{d}")),
    (format!("Pi/{d}"), format!("Pi/{d}")),
    (format!("3/({d} x)"), format!("3/({d}*x)")),
    (format!("1/({d} x)"), format!("1/({d}*x)")),
    (format!("-(a + b)/{d}"), format!("(-a - b)/{d}")),
    (format!("x y/{d}"), format!("(x*y)/{d}")),
    (format!("3 x y/{d}"), format!("(3*x*y)/{d}")),
    (format!("-x y/{d}"), format!("-1/{d}*(x*y)")),
  ] {
    assert_eq!(interpret(&code).unwrap(), expected, "{code}");
  }
}

#[test]
fn n_accepts_positive_precisions_below_one() {
  for (code, expected) in [
    ("N[Pi, 1/2]", "3.1415926535897932385`0.5"),
    ("N[1/3, 1/4]", "0.3333333333333333333`0.25"),
    ("N[10, 3/4]", "10.`0.75"),
    ("N[{0, Pi}, 1/2]", "{0, 3.1415926535897932385`0.5}"),
    ("N[Pi, 1/10]", "3.1415926535897932385`0.1"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

mod arithmetic {
  use super::*;

  mod integer {
    use super::*;

    #[test]
    fn addition() {
      assert_eq!(interpret("1 + 2").unwrap(), "3");
      assert_eq!(interpret("1 + 2 + 3").unwrap(), "6");
      assert_eq!(interpret("(1 + 2) + 3").unwrap(), "6");
      assert_eq!(interpret("1 + (2 + 3)").unwrap(), "6");
      assert_eq!(interpret("(1 + 2 + 3)").unwrap(), "6");
    }

    #[test]
    fn subtraction() {
      assert_eq!(interpret("3 - 1").unwrap(), "2");
      assert_eq!(interpret("7 - 3 - 1").unwrap(), "3");
    }

    #[test]
    fn multiple_operations() {
      assert_eq!(interpret("1 + 2 - 3 + 4").unwrap(), "4");
    }

    #[test]
    fn negative_numbers() {
      assert_eq!(interpret("-1 + 3").unwrap(), "2");
    }

    #[test]
    fn multiplication() {
      assert_eq!(interpret("3 * 4").unwrap(), "12");
    }

    #[test]
    fn complex_multiplication() {
      assert_eq!(interpret("2 * 3 + 4 * 5").unwrap(), "26");
    }

    #[test]
    fn division() {
      assert_eq!(interpret("10 / 2").unwrap(), "5");
    }

    #[test]
    fn division_repeating_decimal() {
      // Wolfram keeps this as a fraction 10/3
      assert_eq!(interpret("10 / 3").unwrap(), "10/3");
    }

    #[test]
    fn complex_division() {
      assert_eq!(interpret("10 / 2 + 3 / 3").unwrap(), "6");
    }

    #[test]
    fn integer_plus_rational_stays_exact() {
      // Must not convert to float (was returning 4.6)
      assert_eq!(interpret("1 + 18/5").unwrap(), "23/5");
      assert_eq!(interpret("2 + 1/3").unwrap(), "7/3");
      assert_eq!(interpret("1/3 + 1/6").unwrap(), "1/2");
      assert_eq!(interpret("1/3 + 2/3").unwrap(), "1");
      assert_eq!(interpret("5 + 1/2 + 1/3").unwrap(), "35/6");
    }
  }

  mod float {
    use super::*;

    // A machine real times `Degree`, `Pi` or `E` takes the constant's
    // machine value, beside symbols and imaginary factors too.
    #[test]
    fn times_real_constants() {
      assert_eq!(interpret("60. Degree").unwrap(), "1.0471975511965976");
      assert_eq!(interpret("2.5 Pi").unwrap(), "7.853981633974483");
      assert_eq!(interpret("1.5 E").unwrap(), "4.077422742688568");
      assert_eq!(interpret("2 x 30. Degree").unwrap(), "1.0471975511965976*x");
      assert_eq!(interpret("2. E I").unwrap(), "0. + 5.43656365691809*I");
    }

    #[test]
    fn addition() {
      assert_eq!(interpret("1.5 + 2.7").unwrap(), "4.2");
    }

    #[test]
    fn subtraction() {
      assert_eq!(interpret("3.5 - 1.2").unwrap(), "2.3");
    }

    #[test]
    fn multiple_operations() {
      assert_eq!(interpret("1.1 + 2.2 - 3.3 + 4.4").unwrap(), "4.4");
    }

    #[test]
    fn multiplication() {
      assert_eq!(interpret("1.5 * 2.5").unwrap(), "3.75");
    }

    #[test]
    fn complex_multiplication() {
      assert_eq!(interpret("1.5 * 2.0 + 3.0 * 1.5").unwrap(), "7.5");
    }

    #[test]
    fn division() {
      assert_eq!(interpret("9.6 / 3").unwrap(), "3.1999999999999997");
    }

    #[test]
    fn complex_division() {
      assert_eq!(interpret("9.6 / 3 + 3.0 / 3").unwrap(), "4.199999999999999");
    }

    #[test]
    fn addition_ieee754_precision() {
      // Must preserve IEEE 754 representation, not round
      assert_eq!(interpret("0.1 + 0.2").unwrap(), "0.30000000000000004");
    }

    #[test]
    fn division_repeating() {
      assert_eq!(interpret("1.0 / 3.0").unwrap(), "0.3333333333333333");
    }

    #[test]
    fn sqrt_real() {
      assert_eq!(interpret("Sqrt[2.0]").unwrap(), "1.4142135623730951");
    }

    #[test]
    fn sqrt_inexact_complex_numericizes() {
      // Sqrt of a machine-precision complex number numericizes (matching
      // wolframscript) instead of staying wrapped as a symbolic Sqrt[…].
      assert_eq!(
        interpret("Sqrt[2.0 + 3.0 I]").unwrap(),
        "1.6741492280355401 + 0.895977476129838*I"
      );
      // An exact complex argument keeps the symbolic form.
      assert_eq!(interpret("Sqrt[2 + 3 I]").unwrap(), "Sqrt[2 + 3*I]");
    }

    #[test]
    fn power_inexact_complex_rational_exponent() {
      // A rational exponent on an inexact complex base also numericizes;
      // previously the exact-radical rewrites intercepted the 1/2 and left it
      // symbolic.
      assert_eq!(
        interpret("(2.0 + 3.0 I)^(1/2)").unwrap(),
        "1.6741492280355401 + 0.895977476129838*I"
      );
    }

    #[test]
    fn exact_irrational_times_inexact_complex_numericizes() {
      // An exact irrational factor like Sqrt[2] (Power[2, 1/2]) combined
      // with an inexact Complex[…] factor previously stayed symbolic:
      // try_extract_complex_float had no case for Complex[re, im] or
      // Power[base, exp], so the numeric-contagion check in Times (which
      // requires every factor to extract as a float) silently gave up.
      // Sqrt[2] numericizes to the correctly rounded 1.4142135623730951,
      // not the 1-ulp-off value going through exp(log(2)/2) gives.
      assert_eq!(
        interpret("Sqrt[2] * (1.0 + 2.0*I)").unwrap(),
        "1.4142135623730951 + 2.8284271247461903*I"
      );
      // An all-exact product is unaffected and stays symbolic, with the
      // complex number leading like any other numeric coefficient.
      assert_eq!(
        interpret("Sqrt[2] * (1 + 2*I)").unwrap(),
        "(1 + 2*I)*Sqrt[2]"
      );
      assert_eq!(
        interpret("{E*(1 + 2*I), 2^(1/3)*(1 + 2*I), Sqrt[2]*(-1 - I)*x}")
          .unwrap(),
        "{(1 + 2*I)*E, (1 + 2*I)*2^(1/3), (-1 - I)*Sqrt[2]*x}"
      );
    }

    #[test]
    fn slots_order_as_slot_calls() {
      // `#1` is the compound `Slot[1]`, so it orders by head like any call:
      // after symbols, powers and calls whose head precedes "Slot".
      assert_eq!(
        interpret("{a*#, 2*#*a^2, #*f[x], a*##}").unwrap(),
        "{a*#1, 2*a^2*#1, f[x]*#1, a*##1}"
      );
      assert_eq!(
        interpret("Sort[{#, a, a^2, f[x]}]").unwrap(),
        "{a, a^2, f[x], #1}"
      );
      assert_eq!(interpret("Order[#, f[x]]").unwrap(), "-1");
    }

    #[test]
    fn complex_with_zero_imaginary_part_is_real_for_numeric_purposes() {
      // Complex[re, 0.0] — the shape numeric cancellation leaves behind —
      // counts as the real number `re` for callers of try_eval_to_f64 (e.g.
      // a plot's per-point sampler), matching wolframscript treating it as
      // real rather than complex.
      assert_eq!(interpret("Floor[Complex[3.5, 0.0]]").unwrap(), "3");
      // A genuinely complex number floors component-wise, unaffected.
      assert_eq!(interpret("Floor[Complex[3.5, 1.0]]").unwrap(), "3 + I");
    }

    #[test]
    fn whole_number_real() {
      // Whole-number reals keep trailing dot
      assert_eq!(interpret("1.0").unwrap(), "1.");
      assert_eq!(interpret("100.0").unwrap(), "100.");
    }

    #[test]
    fn real_type_preserved_in_addition() {
      assert_eq!(interpret("2.0 + 3.0").unwrap(), "5.");
      assert_eq!(interpret("Head[2.0 + 3.0]").unwrap(), "Real");
    }

    #[test]
    fn real_type_preserved_in_subtraction() {
      assert_eq!(interpret("6.0 - 3.0").unwrap(), "3.");
      assert_eq!(interpret("Head[6.0 - 3.0]").unwrap(), "Real");
    }

    #[test]
    fn real_type_preserved_in_multiplication() {
      assert_eq!(interpret("2.0 * 3.0").unwrap(), "6.");
      assert_eq!(interpret("Head[2.0 * 3.0]").unwrap(), "Real");
    }

    #[test]
    fn real_type_preserved_in_negation() {
      assert_eq!(interpret("-3.0").unwrap(), "-3.");
      assert_eq!(interpret("Head[-3.0]").unwrap(), "Real");
    }
  }

  mod exact_zero_times_real {
    use super::*;

    // An exact zero times a machine real is the machine zero `0.`
    // (wolframscript 15); arbitrary-precision factors keep the exact 0.
    #[test]
    fn exact_zero_times_machine_real_is_machine_zero() {
      assert_eq!(interpret("0*1.5").unwrap(), "0.");
      assert_eq!(interpret("2.5*0").unwrap(), "0.");
      assert_eq!(interpret("0*0.").unwrap(), "0.");
      assert_eq!(interpret("Times[0, 2.5, x]").unwrap(), "0.");
      assert_eq!(interpret("0.3*Sin[2 Pi 1]").unwrap(), "0.");
      assert_eq!(interpret("Head[0*1.5`20]").unwrap(), "Integer");
    }

    // Regression: `0` and `0.` are distinct to Union, so a coordinate
    // computed as `j*0.5` with j = 0 must be `0.` like its neighbors.
    #[test]
    fn union_of_offsets_with_zero_step() {
      assert_eq!(
        interpret(
          "Union[Flatten[Table[{2, 0} + {0.5, j*0.5}, {k, 2}, {j, -1, 1}], 1]]"
        )
        .unwrap(),
        "{{2.5, -0.5}, {2.5, 0.}, {2.5, 0.5}}"
      );
    }

    #[test]
    fn recurrence_with_machine_coefficients_numericizes_initial_values() {
      assert_eq!(
        interpret(
          "RecurrenceTable[{x[n+1]==x[n]+0.3 Sin[2 Pi y[n]], y[n+1]==y[n]+0.3 Sin[2 Pi x[n+1]], x[1]==1, y[1]==1}, {x, y}, {n, 1, 3}]"
        )
        .unwrap(),
        "{{1., 1.}, {0.9999999999999999, 0.9999999999999997}, \
         {0.9999999999999993, 0.9999999999999982}}"
      );
      assert_eq!(
        interpret(
          "RecurrenceTable[{a[n+1] == 0.5 a[n], a[1] == 1}, a, {n, 1, 3}]"
        )
        .unwrap(),
        "{1., 0.5, 0.25}"
      );
      assert_eq!(
        interpret(
          "RecurrenceTable[{a[n+1] == a[n]/2, a[1] == 1}, a, {n, 1, 3}]"
        )
        .unwrap(),
        "{1, 1/2, 1/4}"
      );
    }
  }

  mod head_of_comparisons {
    use super::*;

    // Regression: Head of comparison expressions used to return "Comparison"
    // instead of the actual operator name (Equal, Less, etc.).
    #[test]
    fn head_equal() {
      assert_eq!(interpret("Head[x == y]").unwrap(), "Equal");
    }

    #[test]
    fn head_less() {
      assert_eq!(interpret("Head[x < y]").unwrap(), "Less");
    }

    #[test]
    fn head_greater_equal() {
      assert_eq!(interpret("Head[x >= y]").unwrap(), "GreaterEqual");
    }

    #[test]
    fn head_unequal() {
      assert_eq!(interpret("Head[x != y]").unwrap(), "Unequal");
    }

    #[test]
    fn head_uniform_chain() {
      // Uniform chain: all operators the same → head is that operator
      assert_eq!(interpret("Head[1 < x < 10]").unwrap(), "Less");
    }

    #[test]
    fn head_mixed_chain() {
      // Mixed chain: different operators → head is Inequality
      assert_eq!(interpret("Head[1 < x <= 10]").unwrap(), "Inequality");
    }

    // FullForm of a uniform comparison chain collapses to the operator head,
    // matching Wolfram (a > b > c prints as Greater[a, b, c], not Inequality).
    // wolframscript's REPL keeps the `FullForm[…]` wrapper around comparison
    // expressions; the bare head form is reachable via `ToString[…]`.
    #[test]
    fn full_form_uniform_chain_greater() {
      assert_eq!(
        interpret("a > b > c // FullForm").unwrap(),
        "FullForm[a > b > c]"
      );
      assert_eq!(
        interpret("ToString[a > b > c // FullForm]").unwrap(),
        "Greater[a, b, c]"
      );
    }

    #[test]
    fn full_form_mixed_chain_stays_inequality() {
      assert_eq!(
        interpret("a < b <= c // FullForm").unwrap(),
        "FullForm[Inequality[a, Less, b, LessEqual, c]]"
      );
      assert_eq!(
        interpret("ToString[a < b <= c // FullForm]").unwrap(),
        "Inequality[a, Less, b, LessEqual, c]"
      );
    }

    #[test]
    fn inequality_display_output_form() {
      // wolframscript keeps the Inequality head in script-mode output
      // (this previously asserted the chained -2 < x < 2 form)
      assert_eq!(
        interpret("Inequality[-2, Less, x, Less, 2]").unwrap(),
        "Inequality[-2, Less, x, Less, 2]"
      );
    }

    #[test]
    fn inequality_less_equal_display() {
      assert_eq!(
        interpret("Inequality[0, LessEqual, x, LessEqual, 1]").unwrap(),
        "Inequality[0, LessEqual, x, LessEqual, 1]"
      );
    }
  }

  mod comparison_of_compound_heads {
    use super::*;

    // Regression: an expression whose head is itself an expression —
    // `Subscript[c, 1][0]`, the shape a discretized PDE writes its unknowns
    // in — used to be treated as free of symbols, so comparing it with a
    // number collapsed to False instead of staying unevaluated.
    #[test]
    fn subscripted_function_value_stays_unevaluated() {
      assert_eq!(
        interpret("Subscript[c, 1][0] == 0").unwrap(),
        "Subscript[c, 1][0] == 0"
      );
      assert_eq!(
        interpret("Subscript[c, 1][t] != 0").unwrap(),
        "Subscript[c, 1][t] != 0"
      );
    }

    #[test]
    fn curried_call_stays_unevaluated() {
      assert_eq!(interpret("h[1][0] == 0").unwrap(), "h[1][0] == 0");
      assert_eq!(interpret("f[a][b][c] == 2").unwrap(), "f[a][b][c] == 2");
    }

    // A pure function is an opaque object, never a number, so comparing one
    // is unevaluated even though its body holds no free symbol.
    #[test]
    fn pure_function_stays_unevaluated() {
      assert_eq!(interpret("(# &) == 0").unwrap(), "(#1 & ) == 0");
    }

    // Operands looser than `==` are parenthesized so the printed form
    // re-parses to the same tree.
    #[test]
    fn looser_operands_are_parenthesized() {
      assert_eq!(interpret("a == (b -> c)").unwrap(), "a == (b -> c)");
      assert_eq!(interpret("a == (b :> c)").unwrap(), "a == (b :> c)");
      assert_eq!(interpret("a == (b && c)").unwrap(), "a == (b && c)");
      assert_eq!(interpret("a == (b || c)").unwrap(), "a == (b || c)");
      assert_eq!(interpret("a == (b | c)").unwrap(), "a == (b | c)");
      assert_eq!(
        interpret("Hold[a == (b < c)]").unwrap(),
        "Hold[a == (b < c)]"
      );
      assert_eq!(
        interpret("Hold[a == (b = c)]").unwrap(),
        "Hold[a == (b = c)]"
      );
      assert_eq!(interpret("Hold[a == (b:c)]").unwrap(), "Hold[a == (b:c)]");
      assert_eq!(
        interpret("Hold[a == (x_ /; y)]").unwrap(),
        "Hold[a == (x_ /; y)]"
      );
    }

    // The same rule holds for the InputForm string, which used to come from a
    // second renderer that had drifted and printed every operand bare.
    #[test]
    fn to_string_input_form_parenthesizes_the_same_way() {
      for (code, expected) in [
        ("a == (b -> c)", "a == (b -> c)"),
        ("a == (b :> c)", "a == (b :> c)"),
        ("a == (b && c)", "a == (b && c)"),
        ("a == (b || c)", "a == (b || c)"),
        ("a == (b | c)", "a == (b | c)"),
        ("(# &) == 0", "(#1 & ) == 0"),
        ("Hold[a == (b < c)]", "Hold[a == (b < c)]"),
        ("Hold[a == (b = c)]", "Hold[a == (b = c)]"),
        ("Hold[a_ == b_ == c_]", "Hold[(a_) == (b_) == (c_)]"),
        // Operands that bind tighter than `==` still print bare.
        ("Hold[a == b + c]", "Hold[a == b + c]"),
        ("Hold[a == f /@ b]", "Hold[a == f /@ b]"),
      ] {
        assert_eq!(
          interpret(&format!("ToString[({code}), InputForm]")).unwrap(),
          expected,
          "{code}"
        );
      }
    }

    // Operands that bind tighter than `==` print bare.
    #[test]
    fn tighter_operands_print_bare() {
      assert_eq!(interpret("a == (b + c)").unwrap(), "a == b + c");
      assert_eq!(interpret("a == (b*c)").unwrap(), "a == b*c");
      assert_eq!(interpret("a == b^c").unwrap(), "a == b^c");
      assert_eq!(interpret("a == (b . c)").unwrap(), "a == b . c");
      assert_eq!(
        interpret("Hold[a == (f /@ b)]").unwrap(),
        "Hold[a == f /@ b]"
      );
    }
  }

  mod times_simplification {
    use super::*;

    #[test]
    fn zero_times_symbol() {
      assert_eq!(interpret("0*x").unwrap(), "0");
      assert_eq!(interpret("x*0").unwrap(), "0");
    }

    #[test]
    fn one_times_symbol() {
      assert_eq!(interpret("1*x").unwrap(), "x");
      assert_eq!(interpret("x*1").unwrap(), "x");
    }

    #[test]
    fn times_function_zero() {
      assert_eq!(interpret("Times[0, x]").unwrap(), "0");
      assert_eq!(interpret("Times[x, 0]").unwrap(), "0");
      assert_eq!(interpret("Times[0, x, y]").unwrap(), "0");
    }

    #[test]
    fn times_function_one() {
      assert_eq!(interpret("Times[1, x]").unwrap(), "x");
      assert_eq!(interpret("Times[x, 1]").unwrap(), "x");
    }

    #[test]
    fn times_coefficient() {
      assert_eq!(interpret("Times[2, x]").unwrap(), "2*x");
      assert_eq!(interpret("Times[-1, x]").unwrap(), "-x");
    }

    #[test]
    fn zero_times_list() {
      assert_eq!(interpret("0*{a, b, c}").unwrap(), "{0, 0, 0}");
    }

    #[test]
    fn one_times_list() {
      assert_eq!(interpret("1*{a, b, c}").unwrap(), "{a, b, c}");
    }
  }

  mod times_canonical_ordering {
    use super::*;

    #[test]
    fn symbols_sorted_alphabetically() {
      assert_eq!(interpret("z*a*m*b").unwrap(), "a*b*m*z");
    }

    #[test]
    fn number_first_then_symbols() {
      assert_eq!(interpret("x*3").unwrap(), "3*x");
      assert_eq!(interpret("b*a*5").unwrap(), "5*a*b");
    }

    #[test]
    fn transcendental_after_polynomial() {
      assert_eq!(interpret("Sin[x]*a*Cos[x]").unwrap(), "a*Cos[x]*Sin[x]");
      assert_eq!(interpret("Log[x]*x*Cos[y]").unwrap(), "x*Cos[y]*Log[x]");
    }

    #[test]
    fn times_function_sorted() {
      assert_eq!(interpret("Times[z, a, m, b]").unwrap(), "a*b*m*z");
    }

    #[test]
    fn rational_preserved_in_product() {
      assert_eq!(interpret("Rational[1, 3]*Sin[x]").unwrap(), "Sin[x]/3");
    }

    #[test]
    fn derivative_sorted() {
      assert_eq!(interpret("D[Sin[x]^2, x]").unwrap(), "2*Cos[x]*Sin[x]");
    }

    // A variable-power factor against a univariate polynomial sum in the
    // same variable compares by coefficient vector, the power flattening
    // to plain-x coefficients [0, 1] whatever its exponent: degree
    // ascending, then coefficients from the leading term down, a full
    // tie keeping the factor first. All wolframscript-verified
    // (differential fuzzer, seed 1785246333519574598 follow-up).
    #[test]
    fn var_power_vs_univar_sum_orders_by_coefficients() {
      assert_eq!(interpret("x^2*(1 + x)").unwrap(), "x^2*(1 + x)");
      assert_eq!(interpret("x^2*(2 + x)").unwrap(), "x^2*(2 + x)");
      assert_eq!(interpret("x^2*(1/2 + x)").unwrap(), "x^2*(1/2 + x)");
      assert_eq!(interpret("x^2*(-1 + 2*x)").unwrap(), "x^2*(-1 + 2*x)");
      assert_eq!(interpret("x^3*(-1 + x^2)").unwrap(), "x^3*(-1 + x^2)");
      assert_eq!(interpret("x^2*(-1 + x^2)").unwrap(), "x^2*(-1 + x^2)");
      assert_eq!(
        interpret("x^2*(-1 + x - x^2)").unwrap(),
        "x^2*(-1 + x - x^2)"
      );
      assert_eq!(interpret("Pi^2*(-1 + Pi^2)").unwrap(), "Pi^2*(-1 + Pi^2)");
      assert_eq!(interpret("x^2*y*(-1 + x^2)").unwrap(), "x^2*(-1 + x^2)*y");
      assert_eq!(
        interpret("x^2*(-1 + x^2)*(1 + x^2)").unwrap(),
        "x^2*(-1 + x^2)*(1 + x^2)"
      );
      // Negative constants / leading coefficients pull the sum forward.
      assert_eq!(interpret("x^2*(-1 + x)").unwrap(), "(-1 + x)*x^2");
      assert_eq!(interpret("x^2*(-2 + x)").unwrap(), "(-2 + x)*x^2");
      assert_eq!(interpret("x^2*(-1/2 + x)").unwrap(), "(-1/2 + x)*x^2");
      assert_eq!(interpret("x^3*(-1 + x)").unwrap(), "(-1 + x)*x^3");
      // Bare x keeps its existing behavior.
      assert_eq!(interpret("x*(1 + x)").unwrap(), "x*(1 + x)");
      assert_eq!(interpret("x*(-1 + x^2)").unwrap(), "x*(-1 + x^2)");
    }

    // When two reciprocal factors share the same sort key (e.g. y vs (x-y)),
    // the additive base sorts FIRST when it contains the negation of the
    // bare identifier — matching Wolfram. Regression for `Apart` output.
    #[test]
    fn reciprocal_additive_with_negated_ident_sorts_first() {
      assert_eq!(interpret("y^-1 * (x - y)^-1").unwrap(), "1/((x - y)*y)");
      assert_eq!(interpret("(x - y)^-1 * y^-1").unwrap(), "1/((x - y)*y)");
    }

    #[test]
    fn reciprocal_additive_without_negated_ident_keeps_default_order() {
      // `x + y` does not contain `-y`, so the shorter `y` factor stays first.
      assert_eq!(interpret("y^-1 * (x + y)^-1").unwrap(), "1/(y*(x + y))");
    }

    #[test]
    fn apart_partial_fraction_canonical_factor_order() {
      assert_eq!(
        interpret("Apart[1 / (x^2 - y^2), x]").unwrap(),
        "1/(2*(x - y)*y) - 1/(2*y*(x + y))"
      );
    }

    // Bare-identifier vs additive: Wolfram's `Order[Plus[2,a,b], z]` is 1
    // because Plus's highest-key arg `b` is alphabetically smaller than
    // `z`, so the additive sorts first in `Times`. This applies only to
    // bare identifiers — Power[x, n] vs additive keeps its existing
    // ordering (`x^x*(1 + Log[x])`, not `(1 + Log[x])*x^x`).
    #[test]
    fn additive_before_bare_identifier_when_key_is_smaller() {
      assert_eq!(interpret("(2 + a + b)*z").unwrap(), "(2 + a + b)*z");
      assert_eq!(interpret("z*(2 + a + b)").unwrap(), "(2 + a + b)*z");
    }

    #[test]
    fn bare_identifier_keeps_first_when_additive_key_is_larger() {
      assert_eq!(interpret("a*(b + c)").unwrap(), "a*(b + c)");
    }

    // Two polynomial sums order by their terms from the highest canonical
    // monomial down; the first differing position decides (smaller monomial
    // first, equal monomials by numerically smaller coefficient) —
    // wolframscript-verified.
    // A numeric factor of a power's base comes out, its sign staying inside.
    #[test]
    fn numeric_factor_out_of_a_power() {
      assert_eq!(interpret("(-2 p)^(3/2)").unwrap(), "2*Sqrt[2]*(-p)^(3/2)");
      assert_eq!(interpret("(-3 p)^(1/3)").unwrap(), "3^(1/3)*(-p)^(1/3)");
      assert_eq!(interpret("(2 p)^n").unwrap(), "2^n*p^n");
      assert_eq!(interpret("(-2 p)^n").unwrap(), "2^n*(-p)^n");
      assert_eq!(interpret("(2/3 p)^n").unwrap(), "(2/3)^n*p^n");
      assert_eq!(interpret("(2 Pi)^n").unwrap(), "(2*Pi)^n");
    }

    // A scaled sum against a symbol: by the sum's last term, a tie going to
    // the symbol unless that term is negated.
    #[test]
    fn scaled_sum_against_a_symbol() {
      assert_eq!(interpret("c + 0.5 (b - c)").unwrap(), "0.5*(b - c) + c");
      assert_eq!(interpret("c + (b + c)/2").unwrap(), "c + (b + c)/2");
      assert_eq!(interpret("c + (a + b)/2").unwrap(), "(a + b)/2 + c");
      assert_eq!(
        interpret("b + c + 0.5 (2 a - b - c)").unwrap(),
        "b + 0.5*(2*a - b - c) + c"
      );
    }

    // Numeric constants scale a term like a number does, and a bare
    // constant orders as the symbol it is named by (wolframscript-verified).
    #[test]
    fn scaled_sum_against_a_constant_or_constant_multiple() {
      assert_eq!(interpret("Pi - 16 (2x+y)").unwrap(), "Pi - 16*(2*x + y)");
      assert_eq!(interpret("Pi + 2 (a+b)").unwrap(), "2*(a + b) + Pi");
      assert_eq!(interpret("E + 2 (D+F)").unwrap(), "E + 2*(D + F)");
      assert_eq!(interpret("E + (a+b)/2").unwrap(), "(a + b)/2 + E");
      assert_eq!(interpret("Pi y + (x+y)/2").unwrap(), "Pi*y + (x + y)/2");
      assert_eq!(interpret("Pi y - 2 (x-y)").unwrap(), "-2*(x - y) + Pi*y");
      assert_eq!(
        interpret("Sqrt[2] z + 2 (x+y)").unwrap(),
        "2*(x + y) + Sqrt[2]*z"
      );
      assert_eq!(interpret("Pi*E*y + 2(x+y)").unwrap(), "E*Pi*y + 2*(x + y)");
      assert_eq!(
        interpret("76 + (24*x)/Pi - 11520*(2*x + y)").unwrap(),
        "76 + (24*x)/Pi - 11520*(2*x + y)"
      );
    }

    // A sum topped by a reciprocal leads a symbolic power of its base.
    #[test]
    fn reciprocal_topped_sum_before_symbolic_power() {
      assert_eq!(interpret("(1 + 1/n) n^a").unwrap(), "(1 + n^(-1))*n^a");
      assert_eq!(
        interpret("(1 + 1/(12 n)) n^(1/2 + n)").unwrap(),
        "(1 + 1/(12*n))*n^(1/2 + n)"
      );
      assert_eq!(interpret("(1 + n) n^n").unwrap(), "n^n*(1 + n)");
    }

    // A power of `-s` sorts before `s` in a product.
    #[test]
    fn power_of_negated_symbol_before_the_symbol() {
      assert_eq!(interpret("p (-p)^(3/2)").unwrap(), "(-p)^(3/2)*p");
      assert_eq!(interpret("p Sqrt[-p]").unwrap(), "Sqrt[-p]*p");
      assert_eq!(interpret("p q (-p)^n").unwrap(), "(-p)^n*p*q");
    }

    // A sum in front of a power of a symbol orders like a coefficient.
    #[test]
    fn sum_coefficient_term_orders_by_its_power() {
      assert_eq!(interpret("x^2 + (a + b) x").unwrap(), "(a + b)*x + x^2");
      assert_eq!(interpret("x^2 - (a + b) x").unwrap(), "-((a + b)*x) + x^2");
      assert_eq!(interpret("x^3 + (a + b) x^2").unwrap(), "(a + b)*x^2 + x^3");
      assert_eq!(interpret("x^2 + (a + b) x^3").unwrap(), "x^2 + (a + b)*x^3");
    }

    // A sum whose last term holds a reciprocal power of a positive power's
    // base goes first (wolframscript-verified).
    #[test]
    fn sum_topped_by_reciprocal_power_leads_the_power() {
      let cases = [
        ("Sqrt[k]*(a + b/Sqrt[k])", "(a + b/Sqrt[k])*Sqrt[k]"),
        ("k*(a + b/k)", "(a + b/k)*k"),
        ("Sqrt[k]*(a + b c/Sqrt[k])", "(a + (b*c)/Sqrt[k])*Sqrt[k]"),
        ("Sqrt[k] (a + b/k)", "(a + b/k)*Sqrt[k]"),
        (
          "Sqrt[k] (1/Sqrt[k] + Sqrt[1-k]/Sqrt[k])",
          "(1/Sqrt[k] + Sqrt[1 - k]/Sqrt[k])*Sqrt[k]",
        ),
        ("k^2*(a + b k)", "k^2*(a + b*k)"),
        ("k (1 + x/k^2)", "k*(1 + x/k^2)"),
        ("k (a + f[b]/k)", "k*(a + f[b]/k)"),
        ("(x + 1/Sqrt[k]) Sqrt[k]", "Sqrt[k]*(1/Sqrt[k] + x)"),
      ];
      for (input, expected) in cases {
        assert_eq!(
          interpret(&format!("Hold[{input}] // ReleaseHold")).unwrap(),
          expected,
          "{input}"
        );
      }
    }

    #[test]
    fn sum_vs_sum_factor_order_by_top_coefficients() {
      assert_eq!(
        interpret("(4 - x - 5 x^2)*(-2 - 2 x - 6 x^2)").unwrap(),
        "(-2 - 2*x - 6*x^2)*(4 - x - 5*x^2)"
      );
      assert_eq!(
        interpret("(3 - 4 x - 3 x^2)*(-3 + x + 4 x^2)").unwrap(),
        "(3 - 4*x - 3*x^2)*(-3 + x + 4*x^2)"
      );
      assert_eq!(interpret("(1 - x)*(2 + x)").unwrap(), "(1 - x)*(2 + x)");
      assert_eq!(interpret("(2 + x)*(1 - x)").unwrap(), "(1 - x)*(2 + x)");
      assert_eq!(interpret("(3 + x)*(2 + x)").unwrap(), "(2 + x)*(3 + x)");
      assert_eq!(interpret("(1 + 2 x)*(2 + x)").unwrap(), "(2 + x)*(1 + 2*x)");
      assert_eq!(
        interpret("(2 + 2 x^2 + x^4)*(2 + x^2 + x^4)").unwrap(),
        "(2 + x^2 + x^4)*(2 + 2*x^2 + x^4)"
      );
    }

    // Plus terms sharing a denominator base order by ascending exponent
    // (den^-2 term first) for call-free terms; function-call factors keep
    // their own order instead — wolframscript-verified.
    #[test]
    fn plus_terms_with_shared_denominator_base_order_by_exponent() {
      assert_eq!(
        interpret("(a + b)/(1 + x) - (c + d)/(1 + x)^2").unwrap(),
        "-((c + d)/(1 + x)^2) + (a + b)/(1 + x)"
      );
      assert_eq!(
        interpret("(a + b)/(1 + x) + (c + d)/(1 + x)^2").unwrap(),
        "(c + d)/(1 + x)^2 + (a + b)/(1 + x)"
      );
      assert_eq!(interpret("f[x]/y + g[x]/y^2").unwrap(), "f[x]/y + g[x]/y^2");
      assert_eq!(interpret("Dt[x/y]").unwrap(), "Dt[x]/y - (x*Dt[y])/y^2");
      // Numerators containing the base itself keep their input order.
      assert_eq!(
        interpret("(1 - 4*x)/(5*x) + (x - 2*x^2)/(5*x^2)").unwrap(),
        "(1 - 4*x)/(5*x) + (x - 2*x^2)/(5*x^2)"
      );
      assert_eq!(
        interpret("D[(x - 2 x^2)/(-5 x), x]").unwrap(),
        "-1/5*(1 - 4*x)/x + (x - 2*x^2)/(5*x^2)"
      );
    }

    // System symbols (`N`, `D`, `Sin`, `Plot`) are ordered in a sum by name
    // like any other symbol: case-insensitively, the lowercase letter first
    // on a tie, as `Sort` orders them.
    #[test]
    fn system_symbols_order_by_name_in_a_sum() {
      assert_eq!(interpret("N - n").unwrap(), "-n + N");
      assert_eq!(interpret("D + d").unwrap(), "d + D");
      assert_eq!(interpret("Sin + a").unwrap(), "a + Sin");
      assert_eq!(interpret("Plus[z, Sin]").unwrap(), "Sin + z");
      assert_eq!(interpret("Plot + a").unwrap(), "a + Plot");
      assert_eq!(interpret("x + N + Pi").unwrap(), "N + Pi + x");
      assert_eq!(interpret("k*(N - n)*n").unwrap(), "k*n*(-n + N)");
      assert_eq!(
        interpret("FullForm[N - n] // ToString").unwrap(),
        "Plus[Times[-1, n], N]"
      );
    }

    // Same symbolic monomial with different numeric coefficients orders by
    // coefficient ascending — wolframscript-verified.
    #[test]
    fn order_same_monomial_by_coefficient() {
      assert_eq!(interpret("Order[-x, x]").unwrap(), "1");
      assert_eq!(interpret("Order[-6*x^2, -5*x^2]").unwrap(), "1");
      assert_eq!(interpret("Order[2*x, x]").unwrap(), "-1");
    }

    // Two sums compare from their LAST term backwards, so the leading term
    // decides and the constant only breaks a tie — all wolframscript-verified.
    #[test]
    fn order_sums_compare_from_the_leading_term() {
      assert_eq!(interpret("Order[-3 + x^2, 3 + x]").unwrap(), "-1");
      assert_eq!(interpret("Order[2 + x^3, 1 + x^4]").unwrap(), "1");
      // Element-wise comparison beats the shorter length.
      assert_eq!(interpret("Order[3 + x^5, 1 + x + x^2]").unwrap(), "-1");
      // Running out of terms first sorts first.
      assert_eq!(interpret("Order[x + x^2, 1 + x + x^2]").unwrap(), "1");
      assert_eq!(interpret("Order[1 + x^2, 1 + x + x^2]").unwrap(), "1");
      assert_eq!(
        interpret(
          "Order[3 + 2*x - 21*x^2 + 72*x^3, -3 + 2*x + 21*x^2 + 72*x^3]"
        )
        .unwrap(),
        "1"
      );
      assert_eq!(
        interpret("Sort[{-3 + x^2, 3 + x}]").unwrap(),
        "{3 + x, -3 + x^2}"
      );
    }

    #[test]
    fn bare_identifier_keeps_first_when_keys_tie() {
      // Plus[x, y].sort_key = "y" ties with `y`; bare identifier wins
      // (matches `Order[x+y, y] = -1`).
      assert_eq!(interpret("y*(x + y)").unwrap(), "y*(x + y)");
    }

    #[test]
    fn power_factor_keeps_existing_order_against_additive() {
      // D[x^x, x] → x^x*(1 + Log[x]). Power[x, x] is NOT a bare
      // identifier, so the additive doesn't sort first even though
      // sort_key("Log[x]") < sort_key("x") would suggest it should.
      assert_eq!(interpret("D[x^x, x]").unwrap(), "x^x*(1 + Log[x])");
    }

    // BigFloat factors sort BEFORE the imaginary unit (matches Wolfram:
    // `N[Pi, 30]*I` displays as `<BigFloat>*I`, not `I*<BigFloat>`).
    // Machine-precision Reals continue to use the `0. + r*I` Re/Im
    // split that wolframscript prints for them.
    #[test]
    fn bigfloat_sorts_before_imaginary_unit() {
      assert!(
        interpret("N[Pi, 30] * I").unwrap().ends_with("*I"),
        "N[Pi, 30] * I should display BigFloat first then *I"
      );
      assert!(
        !interpret("N[Pi, 30] * I").unwrap().starts_with("I*"),
        "N[Pi, 30] * I must not display I*BigFloat"
      );
    }

    #[test]
    fn machine_real_keeps_re_im_split() {
      assert_eq!(interpret("3.5 I").unwrap(), "0. + 3.5*I");
    }
  }

  mod combine_like_bases {
    use super::*;

    #[test]
    fn function_call_squared() {
      assert_eq!(interpret("f[x]*f[x]").unwrap(), "f[x]^2");
    }

    #[test]
    fn function_call_cubed() {
      assert_eq!(interpret("g[x, y]*g[x, y]*g[x, y]").unwrap(), "g[x, y]^3");
    }

    #[test]
    fn tan_squared() {
      assert_eq!(interpret("Tan[x]*Tan[x]").unwrap(), "Tan[x]^2");
    }

    #[test]
    fn plus_expr_squared() {
      assert_eq!(interpret("(a + b)*(a + b)").unwrap(), "(a + b)^2");
    }

    #[test]
    fn unary_minus_in_times() {
      // -Sin[x]*Sin[x] should simplify to -Sin[x]^2
      assert_eq!(interpret("Times[-Sin[x], Sin[x]]").unwrap(), "-Sin[x]^2");
    }

    // Named numeric constants (Pi, E, Degree, …) raised to a
    // *concrete* integer exponent sort like polynomial variables
    // in Plus, so `Pi^2 + 3*Pi` lands as `3*Pi + Pi^2` (ascending
    // exponent, low first). Symbolic exponents (e.g. `E^x`) still
    // route through the old term-sort-key path. Regression for
    // mathics mathics3.py `E^2 + 3E` row.
    #[test]
    fn plus_pi_orders_by_concrete_exponent() {
      assert_eq!(interpret("Pi^2 + 3 Pi").unwrap(), "3*Pi + Pi^2");
    }

    #[test]
    fn plus_e_orders_by_concrete_exponent() {
      assert_eq!(interpret("E^2 + 3 E").unwrap(), "3*E + E^2");
    }
  }

  // `n^(p/q)` for a perfect-power base reduces to its primitive base: the
  // primes of n collapse to a smaller base sharing one fractional exponent.
  mod radical_perfect_power_base {
    use super::*;

    #[test]
    fn cube_root_of_square() {
      // 100 = 10^2, so 100^(1/3) = 10^(2/3).
      assert_eq!(interpret("100^(1/3)").unwrap(), "10^(2/3)");
      assert_eq!(interpret("36^(1/3)").unwrap(), "6^(2/3)");
    }

    #[test]
    fn fourth_root_collapses_to_sqrt() {
      // 100^(1/4) = (10^2)^(1/4) = 10^(1/2).
      assert_eq!(interpret("100^(1/4)").unwrap(), "Sqrt[10]");
    }

    #[test]
    fn fourth_root_of_cube_power() {
      // 1000 = 10^3, so 1000^(1/4) = 10^(3/4).
      assert_eq!(interpret("1000^(1/4)").unwrap(), "10^(3/4)");
      assert_eq!(interpret("216^(1/4)").unwrap(), "6^(3/4)");
    }

    // Squarefree bases have no perfect-power reduction and stay as written
    // (the simplifier must not loop here).
    #[test]
    fn squarefree_base_unchanged() {
      assert_eq!(interpret("6^(1/3)").unwrap(), "6^(1/3)");
      assert_eq!(interpret("6^(2/3)").unwrap(), "6^(2/3)");
      assert_eq!(interpret("10^(2/3)").unwrap(), "10^(2/3)");
    }

    // Extraction still composes with the reduction.
    #[test]
    fn extraction_then_combine() {
      // 1000000 = 10^6, 1000000^(1/4) = 10^(3/2) = 10*Sqrt[10].
      assert_eq!(interpret("1000000^(1/4)").unwrap(), "10*Sqrt[10]");
      // 72 = 8*9, 72^(1/3) = 2*9^(1/3) = 2*3^(2/3).
      assert_eq!(interpret("72^(1/3)").unwrap(), "2*3^(2/3)");
    }

    // The motivating case: the p-norm.
    #[test]
    fn norm_p3() {
      assert_eq!(interpret("Norm[{1, 2, 3, 4}, 3]").unwrap(), "10^(2/3)");
    }

    // A rational coefficient sharing a prime with a root merges prime by
    // prime: the total exponent's whole part stays in the coefficient
    // (truncated toward zero), its fraction in the root.
    #[test]
    fn coefficient_merges_into_root_by_prime() {
      for (input, expected) in [
        ("3^(1/3)/(3 2^(1/3))", "1/(2^(1/3)*3^(2/3))"),
        ("6^(1/3)/2", "3^(1/3)/2^(2/3)"),
        ("2 (3/2)^(1/3)", "2^(2/3)*3^(1/3)"),
        ("(2/3)^(1/3)/2", "1/(2^(2/3)*3^(1/3))"),
        ("4/2^(1/3)", "2*2^(2/3)"),
        ("8/2^(2/3)", "4*2^(1/3)"),
        ("6/(2^(1/3) 3^(1/3))", "6^(2/3)"),
        ("6 (2/3)^(1/4)", "2*2^(1/4)*3^(3/4)"),
        ("10 (2/5)^(1/3)", "2*2^(1/3)*5^(2/3)"),
        ("12^(1/3)/6", "1/(2^(1/3)*3^(2/3))"),
        ("x 2^(1/3)/2", "x/2^(2/3)"),
        ("4 (3/2)^(1/3)", "2*2^(2/3)*3^(1/3)"),
        // Shared primes with the coefficient's sign stay put.
        ("2 6^(1/3)", "2*6^(1/3)"),
        ("(3/2)^(1/3)/2", "(3/2)^(1/3)/2"),
        ("2 3^(1/3) 5^(1/3)", "2*15^(1/3)"),
      ] {
        assert_eq!(interpret(input).unwrap(), expected, "{input}");
      }
    }
  }
}

/// Wolfram's canonical Plus order for terms led by a function call: every
/// call sorts after the symbols, powers and products; calls order by head
/// name (case-insensitive, like symbols), then from the last factor of a
/// product by that call's arguments, its exponent, and only then by the
/// remaining factors. Every expectation is wolframscript-verified.
mod plus_radical_like_terms {
  use super::*;

  // Terms over rational powers of rationals group structurally (without
  // printing every base); a Dot of two exact 20×19 matrices of radicals
  // spent nearly all its time printing them.
  #[test]
  fn radical_bases_combine() {
    assert_eq!(
      interpret(
        "Sqrt[2] + 3 Sqrt[2] + 5^(1/3) - 5^(1/3) + 2/Sqrt[7] + 1/Sqrt[7] + x Sqrt[3] + y Sqrt[3]"
      )
      .unwrap(),
      "4*Sqrt[2] + 3/Sqrt[7] + Sqrt[3]*x + Sqrt[3]*y"
    );
  }

  // A coefficient merged onto a radical folds into it, as in a product.
  #[test]
  fn merged_coefficient_folds_into_radical() {
    assert_eq!(interpret("x/Sqrt[2] + x/Sqrt[2]").unwrap(), "Sqrt[2]*x");
    assert_eq!(
      interpret("y/Sqrt[3] + y/(2 Sqrt[3])").unwrap(),
      "(Sqrt[3]*y)/2"
    );
    assert_eq!(interpret("x/2^(1/3) + x/2^(1/3)").unwrap(), "2^(2/3)*x");
  }

  // Folding a merged coefficient can make the term a like term of another
  // one in the sum, which then combines too. Radicals whose exponents
  // differ by an integer are not like terms of `Plus` (only `Expand`
  // combines them).
  #[test]
  fn folded_coefficient_recombines() {
    assert_eq!(
      interpret("c/Sqrt[3] - Sqrt[3] c/4 - c/(4 Sqrt[3])").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Sqrt[2] + 1/Sqrt[2]").unwrap(),
      "1/Sqrt[2] + Sqrt[2]"
    );
    assert_eq!(interpret("Sqrt[2] + Sqrt[3]").unwrap(), "Sqrt[2] + Sqrt[3]");
  }
}

// A quotient over a sum against a power or product with no sum in it
// orders as `Sort` does.
mod plus_quotient_over_sum_ordering {
  use super::*;

  #[test]
  fn follows_sort_order() {
    assert_eq!(interpret("y^4 + y^3/(c - y)").unwrap(), "y^3/(c - y) + y^4");
    assert_eq!(interpret("y^2 + y/(c - y)").unwrap(), "y/(c - y) + y^2");
    assert_eq!(
      interpret("y^4 + y^3/(c^2 - y^2)").unwrap(),
      "y^4 + y^3/(c^2 - y^2)"
    );
    assert_eq!(
      interpret("Sin[x]/(Cos[x]^2 - Sin[x]^2) + Sin[x]^2").unwrap(),
      "Sin[x]^2 + Sin[x]/(Cos[x]^2 - Sin[x]^2)"
    );
    // A bare symbol keeps its own rule.
    assert_eq!(interpret("x + 1/(a + b)").unwrap(), "(a + b)^(-1) + x");
  }
}

mod plus_relation_ordering {
  use super::*;

  // A relation in a sum orders as the call it is (`Equal[a, b]`,
  // `Greater[a, b]`), by its head among the other calls.
  #[test]
  fn relation_orders_as_its_head() {
    assert_eq!(
      interpret(
        "ToString[{(a == b) + f[x], (a == b) + x, (z == b) + a, \
         (z == b) + Sin[x], (a > b) + f[x], (a == b) + Less[a, b], \
         (a == b) + a^2}, InputForm]"
      )
      .unwrap(),
      "{(a == b) + f[x], x + (a == b), a + (z == b), (z == b) + Sin[x], \
       f[x] + (a > b), (a == b) + (a < b), a^2 + (a == b)}"
    );
  }
}

mod plus_call_led_ordering {
  use super::*;

  fn check(cases: &[(&str, &str)]) {
    for (input, expected) in cases {
      assert_eq!(
        interpret(&format!("InputForm[{input}]")).unwrap(),
        format!("InputForm[{expected}]"),
        "{input}"
      );
    }
  }

  // Like terms over products and powers of calls combine (grouped
  // structurally rather than by printed form, issue #1772), and the factors
  // of each product come out in canonical order.
  #[test]
  fn like_terms_of_call_products_combine() {
    assert_eq!(
      interpret("g[a] g[b] + 2 g[b] g[a] - g[a] g[b]").unwrap(),
      "2*g[a]*g[b]"
    );
    assert_eq!(
      interpret("x[1] x[2] - x[2] x[1] + x[1]^2 + 3 x[1]^2").unwrap(),
      "4*x[1]^2"
    );
    assert_eq!(
      interpret("f[1] + f[-1] + f[-1] + f[2]").unwrap(),
      "2*f[-1] + f[1] + f[2]"
    );
    assert_eq!(interpret("g[b] g[a] g[c, 1]").unwrap(), "g[a]*g[b]*g[c, 1]");
  }

  #[test]
  fn calls_sort_after_symbols_powers_and_products() {
    check(&[
      ("Sqrt[z] + ArcTanh[y]", "Sqrt[z] + ArcTanh[y]"),
      ("z^2 + ArcTanh[y]", "z^2 + ArcTanh[y]"),
      ("z + Abs[y]", "z + Abs[y]"),
      ("z + Beta[a, b]", "z + Beta[a, b]"),
      ("z + Subst[a, b]", "z + Subst[a, b]"),
      ("z + Conjugate[y]", "z + Conjugate[y]"),
      ("Re[x]^2 + x^2", "x^2 + Re[x]^2"),
      ("Conjugate[x] x + x^2", "x^2 + x*Conjugate[x]"),
      ("Abs[x] + x", "x + Abs[x]"),
      ("z + Subscript[a, 1]", "z + Subscript[a, 1]"),
      ("E^y + f[c]", "E^y + f[c]"),
      ("E^(-t) + f[t]", "E^(-t) + f[t]"),
      ("Sin[x] + x[1]", "Sin[x] + x[1]"),
      (
        "Sqrt[1 + x^2] x/2 + ArcSinh[x]/2",
        "(x*Sqrt[1 + x^2])/2 + ArcSinh[x]/2",
      ),
      ("Log[x] + Sqrt[1 + x]", "Sqrt[1 + x] + Log[x]"),
      ("Log[2] + Sqrt[2]", "Sqrt[2] + Log[2]"),
      ("x^x + Log[x]", "x^x + Log[x]"),
      ("I Pi + Log[2]", "I*Pi + Log[2]"),
      // A sum hiding calls is not algebraic: the leading-variable rule holds.
      (
        "Log[a] + d^e (Log[b] + Log[c]) + Log[f]",
        "Log[a] + d^e*(Log[b] + Log[c]) + Log[f]",
      ),
    ]);
  }

  #[test]
  fn calls_order_by_head_name_case_insensitively() {
    check(&[
      ("Subst[a, b] + Log[c]", "Log[c] + Subst[a, b]"),
      ("Zeta[c] + Log[c]", "Log[c] + Zeta[c]"),
      ("Star[a, b] + Log[c]", "Log[c] + a \u{22C6} b"),
      ("f[c] + Gamma[y]", "f[c] + Gamma[y]"),
      ("Erf[y] + f[c]", "Erf[y] + f[c]"),
      ("f[c] + Floor[y]", "f[c] + Floor[y]"),
      ("Beta[a, b] + f[c]", "Beta[a, b] + f[c]"),
      ("Log[c] + Re[y]", "Log[c] + Re[y]"),
      ("Log[c] + Max[a, b]", "Log[c] + Max[a, b]"),
      ("f[c] + y!", "f[c] + y!"),
      (
        "Log[x^2 + y^2]/2 + I Arg[x + I y]",
        "I*Arg[x + I*y] + Log[x^2 + y^2]/2",
      ),
      (
        "GeneratingFunction[f[n], n, x] - f[0]",
        "-f[0] + GeneratingFunction[f[n], n, x]",
      ),
    ]);
  }

  #[test]
  fn products_order_by_their_last_call_factor() {
    check(&[
      ("x ArcSinh[y] + Log[c]", "x*ArcSinh[y] + Log[c]"),
      ("Log[c] + x Zeta[y]", "Log[c] + x*Zeta[y]"),
      ("Sin[c] ArcTan[y] + Log[c]", "Log[c] + ArcTan[y]*Sin[c]"),
      ("Log[c] + Sin[c] Zeta[y]", "Log[c] + Sin[c]*Zeta[y]"),
      (
        "Cosh[y] Sin[x] + I Cos[x] Sinh[y]",
        "Cosh[y]*Sin[x] + I*Cos[x]*Sinh[y]",
      ),
      (
        "Log[c] Sin[b] + Log[b] Sin[c]",
        "Log[c]*Sin[b] + Log[b]*Sin[c]",
      ),
      (
        "C[1] Cos[x] + Cos[x] Log[Cos[x]] + x Sin[x] + C[2] Sin[x]",
        "C[1]*Cos[x] + Cos[x]*Log[Cos[x]] + x*Sin[x] + C[2]*Sin[x]",
      ),
      (
        "Sin[a] Cos[b] + Cos[a] Sin[b] + Sin[a] Sin[b] + Cos[a] Cos[b]",
        "Cos[a]*Cos[b] + Cos[b]*Sin[a] + Cos[a]*Sin[b] + Sin[a]*Sin[b]",
      ),
    ]);
  }

  #[test]
  fn same_head_orders_by_arguments_then_exponent_then_rest() {
    check(&[
      ("x Sin[a] + Sin[b]", "x*Sin[a] + Sin[b]"),
      ("Sin[a] + Sin[b] x", "Sin[a] + x*Sin[b]"),
      ("x^2 Dt[a] + 2 a x Dt[x]", "x^2*Dt[a] + 2*a*x*Dt[x]"),
      ("x h[a + b] + h[c]", "x*h[a + b] + h[c]"),
      ("h[c] + h[a b] + h[a + b]", "h[a*b] + h[a + b] + h[c]"),
      ("Sin[a]^2 + Cos[b] Sin[a]", "Cos[b]*Sin[a] + Sin[a]^2"),
      ("x Sin[a] + Sin[a]^2", "x*Sin[a] + Sin[a]^2"),
      ("x Sin[a]^2 + y Sin[a]", "y*Sin[a] + x*Sin[a]^2"),
      ("Sin[x]^2 + Sin[x] Log[x]", "Log[x]*Sin[x] + Sin[x]^2"),
      (
        "Sin[x]^2 + Sin[y]^2 + Sin[x] Sin[y]",
        "Sin[x]^2 + Sin[x]*Sin[y] + Sin[y]^2",
      ),
      (
        "Cos[x]^3 Sin[x] + Cos[x] Sin[x]^3",
        "Cos[x]^3*Sin[x] + Cos[x]*Sin[x]^3",
      ),
      ("x Sin[a] + y Sin[a]", "x*Sin[a] + y*Sin[a]"),
      ("x^2 Sin[a] + y Sin[a]", "x^2*Sin[a] + y*Sin[a]"),
      ("Sin[x]/x + Sin[x]", "Sin[x] + Sin[x]/x"),
      ("Sin[x]/x^2 + Sin[x]/x", "Sin[x]/x^2 + Sin[x]/x"),
      ("E^x Sin[x] + x Sin[x]", "E^x*Sin[x] + x*Sin[x]"),
      ("Sqrt[x] Sin[x] + x Sin[x]", "Sqrt[x]*Sin[x] + x*Sin[x]"),
      ("Log[x] Sin[x] + x Sin[x]", "x*Sin[x] + Log[x]*Sin[x]"),
      ("f[x] Sin[x] + x Sin[x]", "x*Sin[x] + f[x]*Sin[x]"),
      ("Sin[x]/f[x] + Sin[x]/x", "Sin[x]/x + Sin[x]/f[x]"),
      (
        "Sin[x] + Sin[x] (1 + Log[x])",
        "Sin[x] + (1 + Log[x])*Sin[x]",
      ),
      (
        "Sin[x] Log[x] + Sin[x] (1 + Log[x])",
        "Log[x]*Sin[x] + (1 + Log[x])*Sin[x]",
      ),
      (
        "(1 + x) Sin[x] + Log[x] Sin[x]",
        "(1 + x)*Sin[x] + Log[x]*Sin[x]",
      ),
      (
        "Sin[a] + a Sin[a] + Sin[a]^2 + a Sin[a]^2 + Sin[b] + a Sin[b]",
        "Sin[a] + a*Sin[a] + Sin[a]^2 + a*Sin[a]^2 + Sin[b] + a*Sin[b]",
      ),
      ("Sin[x]^x + Sin[x]", "Sin[x] + Sin[x]^x"),
      ("Sin[x]^n + Sin[x]^2", "Sin[x]^2 + Sin[x]^n"),
      ("Log[x]/x + Log[x]^2/x", "Log[x]/x + Log[x]^2/x"),
      ("Log[x]/x^2 + Log[x]^2/x", "Log[x]/x^2 + Log[x]^2/x"),
      (
        "b Beta[b, 1 + 2/a] - b^2 Beta[b, 1 + a^(-1)]^2",
        "-(b^2*Beta[b, 1 + a^(-1)]^2) + b*Beta[b, 1 + 2/a]",
      ),
      (
        "2 g Csc[2 Pi/g] - Pi Csc[Pi/g]^2",
        "-(Pi*Csc[Pi/g]^2) + 2*g*Csc[(2*Pi)/g]",
      ),
      ("Conjugate[2 c + a b]", "Conjugate[a*b] + 2*Conjugate[c]"),
      (
        "Im[z]^2 Re[z] + Im[z] Re[z]^2",
        "Im[z]^2*Re[z] + Im[z]*Re[z]^2",
      ),
    ]);
  }

  #[test]
  fn call_arguments_compare_in_canonical_order() {
    check(&[
      ("Log[1 - x] + Log[1 + x]", "Log[1 - x] + Log[1 + x]"),
      ("Log[1 - x] + Log[x]", "Log[1 - x] + Log[x]"),
      ("Log[-1 + x] + Log[x]", "Log[-1 + x] + Log[x]"),
      ("Log[x] + Log[x + y]", "Log[x] + Log[x + y]"),
      ("Log[x y] + Log[x + y]", "Log[x*y] + Log[x + y]"),
      ("Log[2] + Log[x]", "Log[2] + Log[x]"),
      ("Sin[a + b] + Sin[c]", "Sin[a + b] + Sin[c]"),
      ("Sin[a b] + Sin[c]", "Sin[a*b] + Sin[c]"),
      ("Sin[1 + a] + Sin[a]", "Sin[a] + Sin[1 + a]"),
      ("Sin[2 a] + Sin[a]", "Sin[a] + Sin[2*a]"),
      ("Sin[a] + Sin[a^2]", "Sin[a] + Sin[a^2]"),
      ("Sin[a]^2 + Sin[a^2]", "Sin[a]^2 + Sin[a^2]"),
      ("Sin[x]^2 + Sin[2 x]", "Sin[x]^2 + Sin[2*x]"),
      ("Sin[a - b] + Sin[a + b]", "Sin[a - b] + Sin[a + b]"),
      ("f[2 x] + f[x^2]", "f[2*x] + f[x^2]"),
      ("f[1 + x] + f[2 x]", "f[2*x] + f[1 + x]"),
      ("f[1 + x] + f[x^2]", "f[x^2] + f[1 + x]"),
      ("f[a b] + f[2 a]", "f[2*a] + f[a*b]"),
      ("f[-x] + f[x]", "f[-x] + f[x]"),
      ("f[x/2] + f[2 x]", "f[x/2] + f[2*x]"),
      ("f[1/x] + f[x]", "f[x^(-1)] + f[x]"),
      ("f[1/x] + f[1]", "f[1] + f[x^(-1)]"),
      ("f[Sqrt[x]] + f[x]", "f[Sqrt[x]] + f[x]"),
      ("f[E^x] + f[x]", "f[E^x] + f[x]"),
      ("f[Sin[x]] + f[x]", "f[x] + f[Sin[x]]"),
      ("f[a x] + f[a + x]", "f[a*x] + f[a + x]"),
      ("f[a + b x] + f[b + a x]", "f[b + a*x] + f[a + b*x]"),
      ("f[1 + x] + f[2 + x]", "f[1 + x] + f[2 + x]"),
      ("f[1 + x] + f[-2 + x]", "f[-2 + x] + f[1 + x]"),
      ("f[1 + x] + f[-1 - x]", "f[-1 - x] + f[1 + x]"),
      ("f[x] + f[Pi]", "f[Pi] + f[x]"),
      ("f[y, 1] + f[x, 2]", "f[x, 2] + f[y, 1]"),
      (
        "f[x] + f[x, y] + f[y] + f[x, x]",
        "f[x] + f[y] + f[x, x] + f[x, y]",
      ),
      ("f[{1, 2}] + f[{1}]", "f[{1}] + f[{1, 2}]"),
      ("f[{1, 2}] + f[x]", "f[x] + f[{1, 2}]"),
    ]);
    // Strings sort before symbols (the `InputForm[…]` wrapper itself prints
    // strings bare, so go through ToString).
    assert_eq!(
      interpret("ToString[InputForm[f[\"b\"] + f[a]]]").unwrap(),
      "f[\"b\"] + f[a]"
    );
  }

  #[test]
  fn curried_derivatives_sort_after_every_call() {
    check(&[
      ("x + Derivative[1][f][x]", "x + Derivative[1][f][x]"),
      (
        "Derivative[1][f][t] + E^(-t)",
        "E^(-t) + Derivative[1][f][t]",
      ),
      ("Derivative[1][f][t] + f[t]", "f[t] + Derivative[1][f][t]"),
      (
        "Log[x] + x Derivative[1][f][x]",
        "Log[x] + x*Derivative[1][f][x]",
      ),
      (
        "g[x] + x Derivative[1][f][x]",
        "g[x] + x*Derivative[1][f][x]",
      ),
      (
        "Derivative[1][DiracDelta][t] + E^(-t) - DiracDelta[t]",
        "E^(-t) - DiracDelta[t] + Derivative[1][DiracDelta][t]",
      ),
      (
        "Derivative[1][f][x] + Derivative[2][f][x]",
        "Derivative[1][f][x] + Derivative[2][f][x]",
      ),
      (
        "x Derivative[1][f][x] + Derivative[2][f][x]",
        "x*Derivative[1][f][x] + Derivative[2][f][x]",
      ),
      (
        "Derivative[1][g][x] + Derivative[1][f][x]^2",
        "Derivative[1][f][x]^2 + Derivative[1][g][x]",
      ),
      ("D[x Sign[x], x]", "Sign[x] + x*Derivative[1][Sign][x]"),
      ("f[x][y] + f[x]", "f[x] + f[x][y]"),
      ("f[x][y] + f[a][y]", "f[a][y] + f[x][y]"),
    ]);
  }
}

/// `Star` (Precedence 390) binds looser than `Times` (400) and tighter than
/// `Plus` (310): it is parenthesized as a factor and parenthesizes a sum
/// operand. wolframscript-verified.
mod star_operator_parenthesization {
  use super::*;

  #[test]
  fn star_inside_a_product() {
    assert_eq!(
      interpret("InputForm[x Star[a, b]]").unwrap(),
      "InputForm[x*(a \u{22C6} b)]"
    );
    assert_eq!(
      interpret("InputForm[Sin[c] Star[a, b] + Log[c]]").unwrap(),
      "InputForm[Log[c] + Sin[c]*(a \u{22C6} b)]"
    );
    assert_eq!(
      interpret("InputForm[-x Star[a, b]]").unwrap(),
      "InputForm[-(x*(a \u{22C6} b))]"
    );
    assert_eq!(
      interpret("InputForm[Star[a, b]/x]").unwrap(),
      "InputForm[(a \u{22C6} b)/x]"
    );
    assert_eq!(
      interpret("InputForm[Star[a, b]^2]").unwrap(),
      "InputForm[(a \u{22C6} b)^2]"
    );
    assert_eq!(
      interpret("ToString[x Star[a, b]]").unwrap(),
      "x (a \u{22C6} b)"
    );
  }

  #[test]
  fn star_operands() {
    assert_eq!(
      interpret("InputForm[Star[x, a + b]]").unwrap(),
      "InputForm[x \u{22C6} (a + b)]"
    );
    assert_eq!(
      interpret("InputForm[Star[x, a b]]").unwrap(),
      "InputForm[x \u{22C6} a*b]"
    );
    assert_eq!(
      interpret("InputForm[z + Star[a, b]]").unwrap(),
      "InputForm[z + a \u{22C6} b]"
    );
  }
}

mod negative_real_exponent_form {
  use super::*;

  // wolframscript parenthesizes a negative real exponent like a negative
  // integer one: `x^(-2.)`, `Sin[x]^(-2.)`.
  #[test]
  fn negative_real_exponent_is_parenthesized() {
    assert_eq!(interpret("InputForm[x^-2.]").unwrap(), "InputForm[x^(-2.)]");
    assert_eq!(interpret("Sin[x]^-2.").unwrap(), "Sin[x]^(-2.)");
    assert_eq!(interpret("InputForm[x^2.]").unwrap(), "InputForm[x^2.]");
  }
}

mod interval_symbolic_scalars {
  use super::*;

  // Interval arithmetic only absorbs numeric scalars (wolframscript-verified).
  #[test]
  fn symbolic_scalars_stay_outside() {
    assert_eq!(
      interpret("Interval[{1, 2}] + z").unwrap(),
      "z + Interval[{1, 2}]"
    );
    assert_eq!(
      interpret("Interval[{1, 2}] - z").unwrap(),
      "-z + Interval[{1, 2}]"
    );
    assert_eq!(
      interpret("Interval[{1, 2}] z").unwrap(),
      "z*Interval[{1, 2}]"
    );
    assert_eq!(
      interpret("Interval[{1, 2}] + z + Interval[{3, 4}]").unwrap(),
      "z + Interval[{4, 6}]"
    );
  }

  #[test]
  fn numeric_scalars_are_absorbed() {
    assert_eq!(
      interpret("Interval[{1, 2}] + Pi").unwrap(),
      "Interval[{1 + Pi, 2 + Pi}]"
    );
    assert_eq!(
      interpret("Interval[{1, 2}] + Sqrt[2]").unwrap(),
      "Interval[{1 + Sqrt[2], 2 + Sqrt[2]}]"
    );
    assert_eq!(interpret("2 Interval[{1, 2}]").unwrap(), "Interval[{2, 4}]");
  }
}

mod real_number_formatting {
  use super::*;

  #[test]
  fn power_with_decimal_exponent() {
    // In Wolfram, 0.5 is Real so result is Real (2.)
    assert_eq!(interpret("Power[4, 0.5]").unwrap(), "2.");
  }

  // A real-valued symbolic constant raised to an inexact exponent numericizes
  // under contagion (Pi^0.5 = 1.7724…), while a free variable stays symbolic.
  #[test]
  fn power_constant_base_inexact_exponent() {
    assert_eq!(interpret("Pi^0.5").unwrap(), "1.7724538509055159");
    assert_eq!(interpret("Pi^2.0").unwrap(), "9.869604401089358");
    assert_eq!(interpret("GoldenRatio^2.0").unwrap(), "2.618033988749895");
    assert_eq!(interpret("E^0.5").unwrap(), "1.6487212707001282");
    // Exact exponents keep the symbolic form.
    assert_eq!(interpret("Pi^2").unwrap(), "Pi^2");
    assert_eq!(interpret("Pi^(1/2)").unwrap(), "Sqrt[Pi]");
    // A free variable base does not numericize.
    assert_eq!(interpret("x^2.0").unwrap(), "x^2.");
    assert_eq!(interpret("x^0.5").unwrap(), "x^0.5");
  }

  #[test]
  fn accumulate_preserves_real() {
    assert_eq!(interpret("Accumulate[{1.5, 2.5}]").unwrap(), "{1.5, 4.}");
  }

  #[test]
  fn division_preserves_real_type() {
    assert_eq!(interpret("10.0 / 2").unwrap(), "5.");
  }

  #[test]
  fn integer_division_stays_integer() {
    assert_eq!(interpret("10 / 2").unwrap(), "5");
  }

  #[test]
  fn trailing_dot_float_standalone() {
    assert_eq!(interpret("1.").unwrap(), "1.");
  }

  #[test]
  fn trailing_dot_float_in_function_call() {
    assert_eq!(interpret("Head[1.]").unwrap(), "Real");
  }

  #[test]
  fn trailing_dot_float_in_list() {
    assert_eq!(interpret("{1., 2., 3.}").unwrap(), "{1., 2., 3.}");
  }

  #[test]
  fn trailing_dot_float_arithmetic() {
    assert_eq!(interpret("1. + 2.").unwrap(), "3.");
  }

  #[test]
  fn trailing_dot_float_equals_explicit() {
    assert_eq!(interpret("1. == 1.0").unwrap(), "True");
  }
}

// A machine complex number with a zero imaginary part (`Complex[1., 0.]`)
// stays complex through every elementary function, as in Wolfram.
mod machine_complex_zero_imaginary {
  use super::super::case_helpers::assert_case;

  // The machine complex zero: a positive power is `0. + 0.*I`, a negative
  // one ComplexInfinity, and Log has no direction (Indeterminate).
  // Regression: Sqrt and Power handed `0. + 0.*I` back and forth until
  // the stack overflowed.
  #[test]
  fn machine_complex_zero() {
    assert_case(
      "Quiet[{Sqrt[Complex[0., 0.]], Complex[0., 0.]^0.5, \
       Complex[0., 0.]^(-1/2), Exp[Complex[0., 0.]], Log[Complex[0., 0.]], \
       With[{u = 0., v = 0.}, (u + I v)^(1/2)]}]",
      "{0. + 0.*I, 0. + 0.*I, ComplexInfinity, 1. + 0.*I, Indeterminate, \
       0. + 0.*I}",
    );
  }

  #[test]
  fn elementary_functions_keep_it_complex() {
    assert_case(
      "{Complex[1., 0.]^0.5, Complex[1., 0.]^(1/3), Sqrt[Complex[-4., 0.]], \
       Exp[Complex[1., 0.]], Log[Complex[1., 0.]], Log[Complex[-1., 0.]], \
       Sinh[Complex[1., 0.]], Sign[Complex[-2., 0.]]}",
      "{1. + 0.*I, 1. + 0.*I, 0. + 2.*I, 2.718281828459045 + 0.*I, \
       0. + 0.*I, 0. + 3.141592653589793*I, 1.1752011936438014 + 0.*I, \
       -1. + 0.*I}",
    );
  }
}

mod plus_numeric_contagion {
  use super::*;

  // `-I` is stored as a unary minus; it must turn machine-complex next to a
  // Real like any other imaginary term.
  #[test]
  fn real_minus_unit_imaginary() {
    assert_eq!(interpret("2.5 - I").unwrap(), "2.5 - 1.*I");
    assert_eq!(interpret("-I + 3.").unwrap(), "3. - 1.*I");
    assert_eq!(interpret("2.5 + Times[-1, I]").unwrap(), "2.5 - 1.*I");
    assert_eq!(interpret("Im[2.5 - I]").unwrap(), "-1.");
  }

  // Regression (mathics test_comparison.py:570): a machine Real among
  // the Plus terms numerifies named numeric constants (Pi, E, ...) and
  // any numeric constants embedded inside otherwise-symbolic summands
  // (e.g. `Pi*I`), matching wolframscript. Bare variables stay symbolic.
  #[test]
  fn real_plus_pi_numerifies() {
    assert_eq!(interpret("2. + Pi").unwrap(), "5.141592653589793");
  }

  #[test]
  fn real_plus_e_numerifies() {
    assert_eq!(interpret("2. + E").unwrap(), "4.718281828459045");
  }

  #[test]
  fn real_plus_sqrt2_numerifies() {
    assert_eq!(interpret("2. + Sqrt[2]").unwrap(), "3.414213562373095");
  }

  #[test]
  fn real_plus_pi_times_i_numerifies_pi_only() {
    // Pi is numerified but I stays symbolic, matching wolframscript.
    assert_eq!(interpret("2.+ Pi I").unwrap(), "2. + 3.141592653589793*I");
  }

  #[test]
  fn real_plus_pi_plus_symbol() {
    // Pi numerified into the Real sum; bare symbol stays.
    assert_eq!(interpret("2. + Pi + a").unwrap(), "5.141592653589793 + a");
  }

  #[test]
  fn real_plus_symbol_stays_symbolic() {
    // No numeric constants in the symbolic part — nothing to numerify.
    assert_eq!(interpret("2. + a").unwrap(), "2. + a");
  }

  // Regression: numeric contagion must not over-eagerly numerify
  // bare integer exponents or unrelated integer summands inside the
  // symbolic part.
  #[test]
  fn real_plus_polynomial_keeps_exact_exponent() {
    assert_eq!(interpret("Plus[2., (x-3)^2]").unwrap(), "2. + (-3 + x)^2");
  }

  // Every summand that is a number numericizes — not only those containing
  // a named constant, and whichever way `Pi` was spelled internally (the
  // `Pi I` and `I Pi` orders store it differently). A summand that is not a
  // number keeps its exact parts. Regression: `2. + I Pi`, `2. + Sqrt[2] I`
  // and `2. + Log[3] I` stayed unevaluated.
  #[test]
  fn real_plus_numeric_imaginary_terms() {
    assert_eq!(interpret("2. + I Pi").unwrap(), "2. + 3.141592653589793*I");
    assert_eq!(
      interpret("2. + Sqrt[2] I").unwrap(),
      "2. + 1.4142135623730951*I"
    );
    assert_eq!(
      interpret("2. + Log[3] I").unwrap(),
      "2. + 1.0986122886681098*I"
    );
    assert_eq!(interpret("2. + Pi x").unwrap(), "2. + Pi*x");
    assert_eq!(interpret("2. + f[Pi]").unwrap(), "2. + f[Pi]");
    assert_eq!(interpret("2. + Sqrt[2] I x").unwrap(), "2. + I*Sqrt[2]*x");
  }

  // A machine imaginary summand is a machine Complex number, so it is just
  // as contagious as a machine Real. Regression: `1.5 I + I Pi` and
  // `1/2 + 0.5 I` kept their exact parts.
  #[test]
  fn inexact_imaginary_is_contagious() {
    assert_eq!(
      interpret("1.5 I + I Pi").unwrap(),
      "0. + 4.641592653589793*I"
    );
    assert_eq!(
      interpret("(2. - 1.5 I) + I Pi").unwrap(),
      "2. + 1.6415926535897931*I"
    );
    assert_eq!(
      interpret("1.5 I + Sqrt[2]").unwrap(),
      "1.4142135623730951 + 1.5*I"
    );
    assert_eq!(interpret("1/2 + 0.5 I").unwrap(), "0.5 + 0.5*I");
    assert_eq!(interpret("1 + 2.5 I").unwrap(), "1. + 2.5*I");
    assert_eq!(
      interpret("I Pi - 3.14 I").unwrap(),
      "0. + 0.0015926535897929917*I"
    );
    assert_eq!(
      interpret("1.5 I + E^I").unwrap(),
      "0.5403023058681398 + 2.3414709848078967*I"
    );
    assert_eq!(interpret("0. + 0. I").unwrap(), "0. + 0.*I");
  }

  // Regression: a machine complex number whose imaginary part is `0.` was
  // not folded by Times, so `(-2.2 + 0.*I)/2` stayed an unevaluated
  // quotient and `ArcCos` of it (and `Sin`/`Cos`/`Tan`) never evaluated.
  #[test]
  fn machine_complex_with_zero_imaginary_part() {
    assert_eq!(interpret("(-2.2 + 0.*I)/2").unwrap(), "-1.1 + 0.*I");
    assert_eq!(interpret("2*(1. + 0.*I)").unwrap(), "2. + 0.*I");
    assert_eq!(
      interpret("Sin[1. + 0.*I]").unwrap(),
      "0.8414709848078965 + 0.*I"
    );
    assert_eq!(
      interpret("Cos[1. + 0.*I]").unwrap(),
      "0.5403023058681398 + 0.*I"
    );
    assert_eq!(
      interpret("ArcCos[(-2.2 + 0.*I)/2]").unwrap(),
      "3.141592653589793 - 0.4435682543851153*I"
    );
    // The last digit of the real part is libm's; the imaginary part must be
    // an exact `0.`, not rounding noise.
    assert_eq!(
      interpret("{Re[#], Im[#]} &[ArcSin[0.5 + 0.*I]] // Round[#, 0.001] &")
        .unwrap(),
      "{0.524, 0.}"
    );
    assert_eq!(
      interpret("Im[ArcCos[0.5 + 0.*I]] == 0 && Im[ArcTan[0.5 + 0.*I]] == 0")
        .unwrap(),
      "True"
    );
  }

  // Round[z, a] of a machine complex is a Round[z/a], so a part that rounds
  // to zero vanishes.
  #[test]
  fn round_machine_complex_with_step() {
    assert_eq!(
      interpret("Round[0.5235987755982988 + 0.*I, 0.001]").unwrap(),
      "0.524"
    );
    assert_eq!(interpret("Round[0.3 + 0.0001 I, 0.001]").unwrap(), "0.3");
    assert_eq!(interpret("Round[2.6 + 0.*I, 0.5]").unwrap(), "2.5");
    assert_eq!(interpret("Round[2.6 + 3.4 I, 0.5]").unwrap(), "2.5 + 3.5*I");
    assert_eq!(interpret("Round[Pi + E I, 1/2]").unwrap(), "3 + (5*I)/2");
  }

  // A complex number prints as one unit: a machine pure-imaginary one keeps
  // its `0.` real part and a complex summand or factor is bracketed.
  // Regression: `ToString[2. I - 2. I, InputForm]` was `0.*I` and
  // `x + 2 + 3 I` printed as `2 + x + 3*I`.
  #[test]
  fn complex_number_prints_as_one_unit() {
    assert_eq!(interpret("3.5 I").unwrap(), "0. + 3.5*I");
    assert_eq!(interpret("-1.5 I").unwrap(), "0. - 1.5*I");
    assert_eq!(interpret("x + 1.5 I").unwrap(), "(0. + 1.5*I) + x");
    assert_eq!(interpret("x - 1.5 I").unwrap(), "(0. - 1.5*I) + x");
    assert_eq!(interpret("x + 2. + 1.5 I").unwrap(), "(2. + 1.5*I) + x");
    assert_eq!(interpret("x + 2 + 3 I").unwrap(), "(2 + 3*I) + x");
    assert_eq!(interpret("x + 3 I").unwrap(), "3*I + x");
    assert_eq!(interpret("1.5 I x + y").unwrap(), "(0. + 1.5*I)*x + y");
    assert_eq!(interpret("Sqrt[x] 2. I").unwrap(), "(0. + 2.*I)*Sqrt[x]");
    assert_eq!(interpret("x^(1.5 I)").unwrap(), "x^(0. + 1.5*I)");
    assert_eq!(interpret("{f[1.5 I]}").unwrap(), "{f[0. + 1.5*I]}");
    assert_eq!(interpret("Hold[1.5 I]").unwrap(), "Hold[1.5*I]");
    assert_eq!(
      interpret(
        "ToString[{2. I - 2. I, 1.5 I + I Pi, x + 2 + 3 I}, InputForm]"
      )
      .unwrap(),
      "{0. + 0.*I, 0. + 4.641592653589793*I, (2 + 3*I) + x}"
    );
    assert_eq!(interpret("ToString[2. I - 2. I]").unwrap(), "0. + 0. I");
  }

  // A machine pure imaginary is Complex[0., b]: its real part is 0.
  #[test]
  fn real_part_of_machine_imaginary() {
    assert_eq!(
      interpret("{Re[1.5 I], Re[2. I - 2. I], Re[I Pi], Re[3 I]}").unwrap(),
      "{0., 0., 0, 0}"
    );
  }

  // A nested sum is bracketed in InputForm wherever it stands.
  #[test]
  fn nested_plus_input_form() {
    assert_eq!(
      interpret("ToString[Hold[Plus[Plus[a, b], c]], InputForm]").unwrap(),
      "Hold[(a + b) + c]"
    );
  }

  // A machine number makes the sum machine precision, so an arbitrary-
  // precision summand joins the machine fold. Regression: it was dropped
  // (`1.5 + 2.5`30` gave 1.5).
  #[test]
  fn machine_plus_arbitrary_precision() {
    assert_eq!(interpret("1.5 + 2.5`30").unwrap(), "4.");
    assert_eq!(interpret("1.5`30 - 1.2").unwrap(), "0.30000000000000004");
    assert_eq!(interpret("1.5 - 1.5`30").unwrap(), "0.");
    assert_eq!(interpret("1.5 - 1.5`30 + x").unwrap(), "0. + x");
    assert_eq!(interpret("2. I - 2.`30 I").unwrap(), "0. + 0.*I");
    assert_eq!(
      interpret("(1.5 + 2.*I) - (1.5`30 + 2.`30*I)").unwrap(),
      "0. + 0.*I"
    );
  }

  // A machine zero is kept as the numeric term of a symbolic sum, and
  // canceling machine imaginary parts leave a machine Complex zero.
  #[test]
  fn machine_zero_is_kept() {
    assert_eq!(interpret("x + 0.").unwrap(), "0. + x");
    assert_eq!(interpret("2. x + 0.").unwrap(), "0. + 2.*x");
    assert_eq!(interpret("x - 1. + 1").unwrap(), "0. + x");
    assert_eq!(interpret("2. I - 2. I").unwrap(), "0. + 0.*I");
    assert_eq!(interpret("I + (-I)").unwrap(), "0");
  }
}

mod arbitrary_precision_complex_powers {
  use super::*;

  // A negative or complex base under any exponent is evaluated on the
  // principal branch (PowersOfComplexPoints): the values, rounded
  #[test]
  fn values_on_the_principal_branch() {
    clear_state();
    assert_eq!(
      interpret(
        "Round[10^15 {Re[#], Im[#]}] & /@ {N[(1 + 2 I)^(3/2), 20], N[(-1)^(2/3), 20], N[(-1 - I)^(2/3), 20], N[I^(2/3), 20], N[(-8)^(1/3), 30]}"
      )
      .unwrap(),
      "{{-300283106000778, 3330190676785561}, {-500000000000000, 866025403784439}, {0, -1259921049894873}, {500000000000000, 866025403784439}, {1000000000000000, 1732050807568877}}"
    );
    assert_eq!(
      interpret("{N[(2 + I)^5, 20], N[(1 + I)^(-2), 20]}").unwrap(),
      "{-38.`19.982873583608754 + 41.`20.01587384371168*I, -0.5`20.*I}"
    );
  }
}

mod plus_arbitrary_precision_terms {
  use super::*;

  // Without a machine number, arbitrary-precision summands combine with
  // each other and with exact ones wherever they stand in the sum, and
  // arbitrary-precision coefficients of a common term add up. Regression:
  // `x + 1.5`30 + 1` kept both numbers and two equal complex numbers summed
  // to `2*1.5`30 + 4.`30*I`.
  #[test]
  fn numbers_and_coefficients_combine() {
    assert_eq!(
      interpret("x + 1.5`30 + 1").unwrap(),
      "2.5`30.221848749616356 + x"
    );
    assert_eq!(
      interpret("(1.5`30 + 2.`30 I) + (1.5`30 + 2.`30 I)").unwrap(),
      "3.`30. + 4.`30.*I"
    );
    assert_eq!(interpret("1.5`30 I + 1.5`30 I").unwrap(), "3.`30.*I");
    assert_eq!(
      interpret("1 + (1.5`30 + 2.`30 I)").unwrap(),
      "2.5`30.221848749616356 + 2.`30.*I"
    );
  }

  // A negative arbitrary-precision coefficient prints as a subtraction.
  #[test]
  fn negative_coefficient_prints_as_minus() {
    assert_eq!(interpret("1 + Times[-1.5`30, I]").unwrap(), "1 - 1.5`30.*I");
    assert_eq!(
      interpret("ToString[x - 2.5`20 y, InputForm]").unwrap(),
      "x - 2.5`20.*y"
    );
  }

  // `N` builds a complex result as the evaluated `Plus[re, Times[im, I]]`,
  // so further arithmetic on it works. Regression: it was an unevaluated
  // operator form (and, with per-part precision, raw strings), so
  // `1 - N[…]` did not distribute.
  #[test]
  fn n_complex_result_is_arithmetic() {
    assert_eq!(interpret("Chop[(1 + 2 I) - N[1 + 2 I, 30]]").unwrap(), "0");
    assert_eq!(
      interpret("Chop[LogIntegral[-2.] - N[LogIntegral[-2], 30], 10^-14]")
        .unwrap(),
      "0"
    );
  }
}

mod big_integer {
  use super::*;

  /// `n^(p/q)` pulls the whole part of the exponent out in front. The
  /// exponent arithmetic must stay in i128 and the extracted factor must be a
  /// BigInt: a numerator past `u64::MAX` used to wrap, so
  /// `2^(29904177082838066039/10^18)` simplified as if the exponent were
  /// 11.457… instead of 29.904… (Project Euler 197 iterates such a power),
  /// and an extracted part beyond i128 used to panic outright.
  #[test]
  fn rational_exponent_whole_part_extraction() {
    // 29904177082838066039/10^18 = 29.904…, so 2^29 = 536870912 comes out.
    assert_eq!(
      interpret("2^(29904177082838066039/1000000000000000000)").unwrap(),
      "536870912*2^(904177082838066039/1000000000000000000)"
    );
    // 1000/7 = 142 + 6/7, and 2^142 needs more than i128.
    assert_eq!(
      interpret("2^(1000/7)").unwrap(),
      "5575186299632655785383929568162090376495104*2^(6/7)"
    );
    // Past `$MaxNumber` there is nothing to extract: the whole power is
    // `Overflow[]`.
    assert_eq!(
      interpret("2^(1000000000000000000/3)").unwrap(),
      "Overflow[]"
    );
    // The everyday cases are unchanged.
    assert_eq!(
      interpret("{2^(7/2), 8^(1/3), 100^(1/3), 6^(1/3), 12^(3/2)}").unwrap(),
      "{8*Sqrt[2], 2, 10^(2/3), 6^(1/3), 24*Sqrt[3]}"
    );
  }

  #[test]
  fn power_exceeding_i128() {
    assert_eq!(
      interpret("2^127").unwrap(),
      "170141183460469231731687303715884105728"
    );
  }

  #[test]
  fn negate_i128_min() {
    // -2^127 == i128::MIN. It fits in i128 (stored as Integer), but negating
    // it directly overflows. Regression test for issue #180 (used to panic
    // with "attempt to negate with overflow").
    assert_eq!(
      interpret("-2^127").unwrap(),
      "-170141183460469231731687303715884105728"
    );
    // Abs must promote to BigInteger because 2^127 exceeds i128::MAX.
    assert_eq!(
      interpret("Abs[-2^127]").unwrap(),
      "170141183460469231731687303715884105728"
    );
    // Multiplying i128::MIN by a negative factor also went through the
    // overflowing negation (via gcd on the exact-rational path).
    assert_eq!(
      interpret("-2^127 * -1").unwrap(),
      "170141183460469231731687303715884105728"
    );
    assert_eq!(interpret("GCD[-2^127, 4]").unwrap(), "4");
    // Display forms (box/SVG) negate the magnitude for the leading sign.
    assert_eq!(
      interpret("FullForm[-2^127]").unwrap(),
      "FullForm[-170141183460469231731687303715884105728]"
    );
  }

  #[test]
  fn power_200() {
    assert_eq!(
      interpret("2^200").unwrap(),
      "1606938044258990275541962092341162602522202993782792835301376"
    );
  }

  #[test]
  fn big_power_minus_one_fits_i128() {
    // 2^127 - 1 = i128::MAX, should convert back to Integer
    assert_eq!(
      interpret("2^127 - 1").unwrap(),
      "170141183460469231731687303715884105727"
    );
  }

  #[test]
  fn big_power_addition() {
    assert_eq!(
      interpret("2^127 + 1").unwrap(),
      "170141183460469231731687303715884105729"
    );
  }

  #[test]
  fn big_power_multiplication() {
    assert_eq!(
      interpret("2^127 * 2").unwrap(),
      "340282366920938463463374607431768211456"
    );
  }

  #[test]
  fn big_reciprocal_folds_to_rational() {
    // A negative exponent on a BigInteger base (2^130 exceeds i128) must fold
    // to an exact Rational, mirroring the Integer-base case, instead of
    // lingering as an unevaluated `...^(-1)` Power. Regression for issue #215
    // (which surfaced this as LaguerreL[3, x] /. x -> 3 printing `6/6`).
    assert_eq!(
      interpret("Power[2^130, -1]").unwrap(),
      "1/1361129467683753853853498429727072845824"
    );
    assert_eq!(interpret("Power[2^130, -1] * 2^130").unwrap(), "1");
  }

  #[test]
  fn large_i128_subtraction() {
    // 2^67 fits in i128 but exceeds f64 precision (> 2^53)
    assert_eq!(interpret("2^67 - 1").unwrap(), "147573952589676412927");
  }

  #[test]
  fn large_i128_addition() {
    assert_eq!(interpret("2^67 + 1").unwrap(), "147573952589676412929");
  }

  #[test]
  fn large_i128_multiplication() {
    assert_eq!(interpret("2^67 * 3").unwrap(), "442721857769029238784");
  }

  #[test]
  fn large_i128_sum_of_two() {
    assert_eq!(interpret("10^20 + 10^20").unwrap(), "200000000000000000000");
  }

  #[test]
  fn factor_integer_large() {
    assert_eq!(
      interpret("FactorInteger[2^67 - 1]").unwrap(),
      "{{193707721, 1}, {761838257287, 1}}"
    );
    // This would panic with num-prime 0.4.4
    assert_eq!(
      interpret("FactorInteger[2^64 - 6]").unwrap(),
      "{{2, 1}, {5, 1}, {23, 1}, {53301701, 1}, {1504703107, 1}}"
    );
  }

  #[test]
  fn factor_integer_bigint_2_128_minus_1() {
    assert_eq!(
      interpret("FactorInteger[2^128 - 1]").unwrap(),
      "{{3, 1}, {5, 1}, {17, 1}, {257, 1}, {641, 1}, {65537, 1}, {274177, 1}, {6700417, 1}, {67280421310721, 1}}"
    );
  }

  #[test]
  fn factor_integer_bigint_power_of_2() {
    assert_eq!(interpret("FactorInteger[2^200]").unwrap(), "{{2, 200}}");
  }

  #[test]
  fn factor_integer_negative_bigint() {
    assert_eq!(
      interpret("FactorInteger[-(2^128 - 1)]").unwrap(),
      "{{-1, 1}, {3, 1}, {5, 1}, {17, 1}, {257, 1}, {641, 1}, {65537, 1}, {274177, 1}, {6700417, 1}, {67280421310721, 1}}"
    );
  }

  #[test]
  fn factor_integer_bigint_mersenne_prime() {
    assert_eq!(
      interpret("FactorInteger[2^127 - 1]").unwrap(),
      "{{170141183460469231731687303715884105727, 1}}"
    );
  }

  #[test]
  fn head_of_big_integer() {
    assert_eq!(interpret("Head[2^128]").unwrap(), "Integer");
  }

  #[test]
  fn integer_q_big_integer() {
    assert_eq!(interpret("IntegerQ[2^128]").unwrap(), "True");
  }

  #[test]
  fn even_q_big_integer() {
    assert_eq!(interpret("EvenQ[2^128]").unwrap(), "True");
  }

  #[test]
  fn square_free_q_true() {
    assert_eq!(interpret("SquareFreeQ[10]").unwrap(), "True");
  }

  #[test]
  fn square_free_q_false() {
    assert_eq!(interpret("SquareFreeQ[12]").unwrap(), "False");
  }

  #[test]
  fn square_free_q_one() {
    assert_eq!(interpret("SquareFreeQ[1]").unwrap(), "True");
  }

  #[test]
  fn square_free_q_zero() {
    assert_eq!(interpret("SquareFreeQ[0]").unwrap(), "False");
  }

  #[test]
  fn square_free_q_negative() {
    assert_eq!(interpret("SquareFreeQ[-12]").unwrap(), "False");
  }

  #[test]
  fn perfect_number_q() {
    // Perfect numbers: sum of proper divisors equals the number
    assert_eq!(interpret("PerfectNumberQ[6]").unwrap(), "True");
    assert_eq!(interpret("PerfectNumberQ[28]").unwrap(), "True");
    assert_eq!(interpret("PerfectNumberQ[496]").unwrap(), "True");
    assert_eq!(interpret("PerfectNumberQ[12]").unwrap(), "False");
    assert_eq!(interpret("PerfectNumberQ[1]").unwrap(), "False");
    assert_eq!(interpret("PerfectNumberQ[0]").unwrap(), "False");
    assert_eq!(
      interpret("Select[Range[500], PerfectNumberQ]").unwrap(),
      "{6, 28, 496}"
    );
  }

  // wolframscript reports any non-(positive-integer) argument as not a
  // perfect number, rather than leaving the call unevaluated.
  #[test]
  fn perfect_number_q_non_integer_is_false() {
    assert_eq!(interpret("PerfectNumberQ[6.0]").unwrap(), "False");
    assert_eq!(interpret("PerfectNumberQ[28.0]").unwrap(), "False");
    assert_eq!(interpret("PerfectNumberQ[Pi]").unwrap(), "False");
    assert_eq!(interpret("PerfectNumberQ[3/2]").unwrap(), "False");
    assert_eq!(interpret("PerfectNumberQ[x]").unwrap(), "False");
    assert_eq!(interpret("PerfectNumberQ[-6]").unwrap(), "False");
  }

  #[test]
  fn square_free_q_prime() {
    assert_eq!(interpret("SquareFreeQ[7]").unwrap(), "True");
  }

  #[test]
  fn square_free_q_product_of_distinct_primes() {
    assert_eq!(interpret("SquareFreeQ[30]").unwrap(), "True");
  }

  #[test]
  fn square_free_q_perfect_square() {
    assert_eq!(interpret("SquareFreeQ[49]").unwrap(), "False");
  }

  // A rational p/q is square-free when both numerator and denominator are
  // square-free; an explicit real number is never square-free. Verified
  // against wolframscript.
  #[test]
  fn square_free_q_rational_and_real() {
    assert_eq!(interpret("SquareFreeQ[3/2]").unwrap(), "True");
    assert_eq!(interpret("SquareFreeQ[12/5]").unwrap(), "False");
    assert_eq!(interpret("SquareFreeQ[8/9]").unwrap(), "False");
    assert_eq!(interpret("SquareFreeQ[18/25]").unwrap(), "False");
    assert_eq!(interpret("SquareFreeQ[-3/2]").unwrap(), "True");
    assert_eq!(interpret("SquareFreeQ[5.0]").unwrap(), "False");
    assert_eq!(interpret("SquareFreeQ[2.5]").unwrap(), "False");
  }

  // A univariate polynomial is square-free when it has no repeated factor,
  // i.e. gcd(p, p') is a constant. Verified against wolframscript.
  #[test]
  fn square_free_q_univariate_polynomial() {
    assert_eq!(interpret("SquareFreeQ[x^2 - 1]").unwrap(), "True");
    assert_eq!(interpret("SquareFreeQ[x^3 - x]").unwrap(), "True");
    assert_eq!(interpret("SquareFreeQ[x^2 + 1]").unwrap(), "True");
    assert_eq!(interpret("SquareFreeQ[x^2 - 2]").unwrap(), "True");
    assert_eq!(interpret("SquareFreeQ[x^4 - 1]").unwrap(), "True");
    // A bare variable and a monomial scaled by a constant are square-free.
    assert_eq!(interpret("SquareFreeQ[x]").unwrap(), "True");
    assert_eq!(interpret("SquareFreeQ[2 x]").unwrap(), "True");
  }

  #[test]
  fn square_free_q_polynomial_with_repeated_factor() {
    assert_eq!(interpret("SquareFreeQ[(x - 1)^2]").unwrap(), "False");
    assert_eq!(interpret("SquareFreeQ[x^2 + 2 x + 1]").unwrap(), "False");
    assert_eq!(interpret("SquareFreeQ[4 x^2 - 4 x + 1]").unwrap(), "False");
  }

  #[test]
  fn odd_q_big_integer() {
    assert_eq!(interpret("OddQ[2^128 + 1]").unwrap(), "True");
  }

  #[test]
  fn number_q_big_integer() {
    assert_eq!(interpret("NumberQ[2^128]").unwrap(), "True");
  }

  #[test]
  fn number_q_complex() {
    assert_eq!(interpret("NumberQ[3 + 2 I]").unwrap(), "True");
    assert_eq!(interpret("NumberQ[I]").unwrap(), "True");
  }

  #[test]
  fn number_q_rational() {
    assert_eq!(interpret("NumberQ[3/4]").unwrap(), "True");
  }

  #[test]
  fn number_q_symbolic() {
    assert_eq!(interpret("NumberQ[x]").unwrap(), "False");
  }

  #[test]
  fn divisible_big_integer() {
    assert_eq!(interpret("Divisible[2^128, 4]").unwrap(), "True");
    assert_eq!(interpret("Divisible[2^128 + 1, 2]").unwrap(), "False");
  }

  #[test]
  fn divisible_gaussian_integers() {
    assert_eq!(interpret("Divisible[5 + 5 I, 5]").unwrap(), "True");
    assert_eq!(interpret("Divisible[5 + 5 I, 2]").unwrap(), "False");
    assert_eq!(interpret("Divisible[5, 2 + I]").unwrap(), "True");
    assert_eq!(interpret("Divisible[7, 2 + I]").unwrap(), "False");
    assert_eq!(interpret("Divisible[3 + I, 1 + I]").unwrap(), "True");
    assert_eq!(interpret("Divisible[2 I, 2]").unwrap(), "True");
  }

  #[test]
  fn composite_q_big_integer() {
    assert_eq!(interpret("CompositeQ[2^128]").unwrap(), "True");
  }

  // CompositeQ matches wolframscript's broad convention: negative composites,
  // non-integer numbers, and composite Gaussian integers are all True; primes,
  // units (±1, ±I), zero, and non-numbers are False.
  #[test]
  fn composite_q_conventions() {
    // Negative integers mirror their absolute value.
    assert_eq!(interpret("CompositeQ[-4]").unwrap(), "True");
    assert_eq!(interpret("CompositeQ[-2]").unwrap(), "False");
    // Units and zero are never composite.
    assert_eq!(interpret("CompositeQ[1]").unwrap(), "False");
    assert_eq!(interpret("CompositeQ[0]").unwrap(), "False");
    assert_eq!(interpret("CompositeQ[-1]").unwrap(), "False");
    // Any explicit non-integer number is composite — even 1.0 and 0.0.
    assert_eq!(interpret("CompositeQ[6.5]").unwrap(), "True");
    assert_eq!(interpret("CompositeQ[1.0]").unwrap(), "True");
    assert_eq!(interpret("CompositeQ[0.0]").unwrap(), "True");
    assert_eq!(interpret("CompositeQ[1/2]").unwrap(), "True");
    // Gaussian integers: composite iff the norm exceeds 1.
    assert_eq!(interpret("CompositeQ[2 I]").unwrap(), "True");
    assert_eq!(interpret("CompositeQ[3 + 4 I]").unwrap(), "True");
    assert_eq!(interpret("CompositeQ[I]").unwrap(), "False");
    assert_eq!(interpret("CompositeQ[1 + I]").unwrap(), "False");
    // Symbols and symbolic constants are not numbers, hence not composite.
    assert_eq!(interpret("CompositeQ[x]").unwrap(), "False");
    assert_eq!(interpret("CompositeQ[Pi]").unwrap(), "False");
    assert_eq!(interpret("CompositeQ[Sqrt[2]]").unwrap(), "False");
  }

  // CompositeQ, DigitSum, IntegerReverse, DigitCount are Listable: they
  // thread element-wise over a list argument (previously CompositeQ wrongly
  // returned a single False for the whole list).
  #[test]
  fn number_theory_predicates_thread() {
    assert_eq!(
      interpret("CompositeQ[{4, 5, 6}]").unwrap(),
      "{True, False, True}"
    );
    assert_eq!(interpret("DigitSum[{12, 123}]").unwrap(), "{3, 6}");
    assert_eq!(interpret("IntegerReverse[{12, 34}]").unwrap(), "{21, 43}");
    assert_eq!(
      interpret("DigitCount[{12, 123}, 10]").unwrap(),
      "{{1, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 0, 0, 0, 0, 0, 0, 0}}"
    );
    // Scalar forms unchanged.
    assert_eq!(interpret("CompositeQ[7]").unwrap(), "False");
    assert_eq!(interpret("DigitSum[123]").unwrap(), "6");
  }

  // DigitSum[n, MixedRadix[{...}]] sums the mixed-radix digits. A radix of 1 is
  // valid (e.g. MixedRadix[{60, 60, 1}]) and must not be rejected.
  #[test]
  fn digit_sum_mixed_radix() {
    assert_eq!(
      interpret("DigitSum[123, MixedRadix[{60, 60, 1}]]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("DigitSum[3723, MixedRadix[{60, 60, 1}]]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("DigitSum[3661, MixedRadix[{24, 60, 60}]]").unwrap(),
      "3"
    );
    // The leading place absorbs overflow; sum still matches the digit list.
    assert_eq!(
      interpret("DigitSum[100000, MixedRadix[{60, 60, 1}]]").unwrap(),
      "113"
    );
    assert_eq!(
      interpret("DigitSum[0, MixedRadix[{60, 60, 1}]]").unwrap(),
      "0"
    );
    // Consistent with summing the mixed-radix digits.
    assert_eq!(
      interpret(
        "DigitSum[100000, MixedRadix[{60, 60, 1}]] == Total[IntegerDigits[100000, MixedRadix[{60, 60, 1}]]]"
      )
      .unwrap(),
      "True"
    );
  }

  // ThueMorse[n] is the parity of the number of 1-bits in the binary
  // expansion of |n|.
  #[test]
  fn thue_morse() {
    assert_eq!(
      interpret("Table[ThueMorse[n], {n, 0, 10}]").unwrap(),
      "{0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0}"
    );
    assert_eq!(interpret("ThueMorse[5]").unwrap(), "0");
    assert_eq!(interpret("ThueMorse[255]").unwrap(), "0");
    // Negative integers use the absolute value.
    assert_eq!(interpret("ThueMorse[-5]").unwrap(), "0");
    assert_eq!(interpret("ThueMorse[-2]").unwrap(), "1");
    // Listable over a vector of arguments.
    assert_eq!(interpret("ThueMorse[{1, 2, 3}]").unwrap(), "{1, 1, 0}");
    // Non-integer / symbolic arguments stay unevaluated.
    assert_eq!(interpret("ThueMorse[x]").unwrap(), "ThueMorse[x]");
    assert_eq!(interpret("ThueMorse[2.5]").unwrap(), "ThueMorse[2.5]");
  }

  // RudinShapiro[n] is (-1)^(number of overlapping "11" pairs in the binary
  // expansion of n); defined only for non-negative integers.
  #[test]
  fn rudin_shapiro() {
    assert_eq!(
      interpret("Table[RudinShapiro[n], {n, 0, 10}]").unwrap(),
      "{1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1}"
    );
    assert_eq!(interpret("RudinShapiro[3]").unwrap(), "-1");
    // 111 → two overlapping "11" pairs → (-1)^2 = 1.
    assert_eq!(interpret("RudinShapiro[7]").unwrap(), "1");
    assert_eq!(interpret("RudinShapiro[100]").unwrap(), "-1");
    assert_eq!(interpret("RudinShapiro[0]").unwrap(), "1");
    // Listable over a vector of arguments.
    assert_eq!(interpret("RudinShapiro[{1, 2, 3}]").unwrap(), "{1, 1, -1}");
    // Negative / symbolic arguments stay unevaluated.
    assert_eq!(interpret("RudinShapiro[-3]").unwrap(), "RudinShapiro[-3]");
    assert_eq!(interpret("RudinShapiro[x]").unwrap(), "RudinShapiro[x]");
  }

  #[test]
  fn nest_with_big_integer() {
    assert_eq!(
      interpret("Nest[#+1&, 2^128, 3]").unwrap(),
      "340282366920938463463374607431768211459"
    );
  }

  #[test]
  fn fibonacci_big_integer() {
    assert_eq!(
      interpret("Fibonacci[200]").unwrap(),
      "280571172992510140037611932413038677189525"
    );
  }

  #[test]
  fn factorial_big_integer() {
    // 50! is larger than i128
    assert_eq!(
      interpret("Factorial[50]").unwrap(),
      "30414093201713378043612608166064768844377641568960512000000000000"
    );
  }

  // An integer-valued real index yields the exact factorial rounded to a
  // machine real, not the float-Gamma approximation (which drifted, e.g.
  // 120.00000000000021). Verified against wolframscript.
  #[test]
  fn factorial_integer_valued_real_is_exact() {
    assert_eq!(interpret("Factorial[5.0]").unwrap(), "120.");
    assert_eq!(interpret("Factorial[0.0]").unwrap(), "1.");
    assert_eq!(interpret("Factorial[1.0]").unwrap(), "1.");
    assert_eq!(interpret("Factorial[10.0]").unwrap(), "3.6288*^6");
    assert_eq!(
      interpret("Factorial[20.0]").unwrap(),
      "2.43290200817664*^18"
    );
  }

  // `a! b!` is implicit multiplication of two factorials. Each factor
  // in an ImplicitTimes accepts a trailing `!` / `!!` postfix, matching
  // Wolfram's binding (Factorial > implicit Times > Power).
  #[test]
  fn factorial_implicit_times_two_symbols() {
    assert_eq!(interpret("a! b!").unwrap(), "a!*b!");
  }

  // Only a "!" directly followed by "=" is Unequal; with a space between,
  // `x! == 3` compares a factorial (a notebook's `RowBox[{"x", "!"}] ==`
  // comes out that way).
  #[test]
  fn factorial_before_spaced_comparison() {
    assert_eq!(
      interpret("ToString[Hold[x! == 3], InputForm]").unwrap(),
      "Hold[x! == 3]"
    );
    assert_eq!(
      interpret("{3! == 6, 3! != 6, 3!=6}").unwrap(),
      "{True, False, True}"
    );
    assert_eq!(
      interpret("ToString[Hold[x!=3], InputForm]").unwrap(),
      "Hold[x != 3]"
    );
  }

  // A factorial of a call multiplies the factor that follows it.
  #[test]
  fn factorial_of_call_then_implicit_times() {
    assert_eq!(interpret("Length[{a, b, c}]!Total[{1, 2}]").unwrap(), "18");
    assert_eq!(
      interpret("ToString[Hold[f[x]! y], InputForm]").unwrap(),
      "Hold[f[x]!*y]"
    );
  }

  #[test]
  fn factorial_implicit_times_two_integers() {
    assert_eq!(interpret("5! 3!").unwrap(), "720");
  }

  #[test]
  fn factorial_in_power_exponent_binds_tighter() {
    // `a^b!` parses as `a^(b!)` because Factorial binds tighter than Power.
    assert_eq!(
      interpret("ToString[FullForm[Hold[a^b!]]]").unwrap(),
      "Hold[Power[a, Factorial[b]]]"
    );
  }

  #[test]
  fn factorial_quotient_of_factorials() {
    // The Catalan-number style expression `(2 n)!/((n + 1)! n!)`
    // exercises factorials nested in parentheses and implicit times.
    assert_eq!(interpret("(2 n)!/((n + 1)! n!) /. n -> 5").unwrap(), "42");
  }

  #[test]
  fn digit_count_big_integer() {
    assert_eq!(interpret("DigitCount[2^128, 10, 3]").unwrap(), "7");
  }

  #[test]
  fn part_of_list_with_big_integer() {
    assert_eq!(
      interpret("{2^128, 2^129}[[1]]").unwrap(),
      "340282366920938463463374607431768211456"
    );
  }

  #[test]
  fn bit_length_big_integer() {
    assert_eq!(interpret("BitLength[2^128]").unwrap(), "129");
  }

  // Regression: f64 conversion silently rounded 1-ULP differences
  // above ~2^53 to a tie, so `2^60 < 2^60 + 1` returned False.
  #[test]
  fn big_integer_strict_less_one_ulp() {
    assert_eq!(interpret("2^60 < 2^60 + 1").unwrap(), "True");
    assert_eq!(interpret("2^10000 < 2^10000 + 1").unwrap(), "True");
  }

  #[test]
  fn big_integer_equal_one_ulp() {
    assert_eq!(interpret("2^60 == 2^60 + 1").unwrap(), "False");
    assert_eq!(interpret("2^10000 == 2^10000 + 1").unwrap(), "False");
  }

  #[test]
  fn big_integer_unequal_one_ulp() {
    assert_eq!(interpret("2^60 != 2^60 + 1").unwrap(), "True");
  }

  // Regression: storing a BigInteger via Set used to round-trip through
  // `expr_to_string` + `string_to_expr`'s f64 fallback, collapsing
  // `2^200` to a `Real`. After the fix `Head[a]` is `Integer`.
  #[test]
  fn big_integer_set_preserves_head() {
    assert_eq!(interpret("a = 2^200; Head[a]").unwrap(), "Integer");
  }

  // Regression: compound destructuring `{a, b} = {2^60, 2^60 + 1}`
  // collapsed both bindings to the same f64 when comparing for
  // equality.
  #[test]
  fn big_integer_destructured_comparison() {
    assert_eq!(
      interpret("{a, b} = {2^10000, 2^10000 + 1}; {a == b, a < b, a <= b}")
        .unwrap(),
      "{False, True, True}"
    );
  }

  // Regression: dividing a rational whose denominator fits in i128 by a value
  // that pushes it past 2^127 overflowed and collapsed to a lossy Real instead
  // of promoting to BigInteger. `1/2^126 / 2` must stay the exact `1/2^127`.
  #[test]
  fn rational_divide_overflows_to_bigint() {
    assert_eq!(
      interpret("1/85070591730234615865843651857942052864 / 2").unwrap(),
      "1/170141183460469231731687303715884105728"
    );
    // Iterating `#/2 &` past the i128 boundary keeps exact fractions.
    assert_eq!(
      interpret("Nest[#/2 &, 8, 130]").unwrap(),
      "1/170141183460469231731687303715884105728"
    );
    // The Divide head takes the same path.
    assert_eq!(
      interpret("Divide[1/85070591730234615865843651857942052864, 2]").unwrap(),
      "1/170141183460469231731687303715884105728"
    );
  }
}

mod nary_power {
  use super::*;

  // Power folds right-associatively: Power[a, b, c] = a^(b^c).
  #[test]
  fn three_args_numeric() {
    assert_eq!(interpret("Power[2, 3, 2]").unwrap(), "512");
  }

  #[test]
  fn three_args_symbolic() {
    assert_eq!(interpret("Power[x, y, z]").unwrap(), "x^y^z");
  }

  #[test]
  fn four_args() {
    assert_eq!(interpret("Power[2, 3, 2, 1]").unwrap(), "512");
  }

  #[test]
  fn one_arg_is_identity() {
    assert_eq!(interpret("Power[x]").unwrap(), "x");
  }

  #[test]
  fn zero_args_is_one() {
    assert_eq!(interpret("Power[]").unwrap(), "1");
  }

  #[test]
  fn two_args_unchanged() {
    assert_eq!(interpret("Power[2, 3]").unwrap(), "8");
  }
}

mod sequence_in_operators {
  use super::*;

  // Sequence operands splice into the n-ary form of arithmetic operators.
  #[test]
  fn plus_two_sequences() {
    assert_eq!(interpret("Sequence[1, 2] + Sequence[3, 4]").unwrap(), "10");
  }

  #[test]
  fn plus_mixed() {
    assert_eq!(interpret("1 + Sequence[2, 3, 4]").unwrap(), "10");
  }

  #[test]
  fn times_sequences() {
    assert_eq!(interpret("Sequence[2, 3] * Sequence[4, 5]").unwrap(), "120");
  }

  #[test]
  fn times_scalar() {
    assert_eq!(interpret("2 Sequence[3, 4]").unwrap(), "24");
  }

  // Subtraction and division map onto Plus/Times after splicing.
  #[test]
  fn minus_splices_into_plus() {
    assert_eq!(interpret("Sequence[1, 2] - 3").unwrap(), "0");
  }

  #[test]
  fn divide_splices_into_times() {
    assert_eq!(interpret("Sequence[10, 20]/2").unwrap(), "100");
  }

  #[test]
  fn power_splices() {
    assert_eq!(interpret("x^Sequence[2, 3]").unwrap(), "x^8");
  }

  #[test]
  fn symbolic_plus() {
    assert_eq!(interpret("a + Sequence[b, c]").unwrap(), "a + b + c");
  }
}

mod power_with_negative_exponent {
  use super::*;

  #[test]
  fn power_negative_one_exponent() {
    assert_eq!(interpret("Power[2, -1]").unwrap(), "1/2");
  }

  #[test]
  fn power_negative_two_exponent() {
    assert_eq!(interpret("Power[3, -2]").unwrap(), "1/9");
  }

  #[test]
  fn rational_to_rational_power_negative_half() {
    // (5/2)^(-1/2) → Sqrt[2/5], exact symbolic (not a numeric decimal).
    assert_eq!(interpret("(5/2)^(-1/2)").unwrap(), "Sqrt[2/5]");
  }

  #[test]
  fn rational_to_rational_power_perfect_cube_root() {
    assert_eq!(interpret("(8/27)^(1/3)").unwrap(), "2/3");
  }

  #[test]
  fn rational_to_rational_power_stays_unevaluated_when_no_simplification() {
    // (5/2)^(1/3) has no exact simplification — keep unevaluated.
    assert_eq!(interpret("(5/2)^(1/3)").unwrap(), "(5/2)^(1/3)");
  }

  #[test]
  fn rational_to_rational_power_three_halves() {
    assert_eq!(interpret("(2/3)^(3/2)").unwrap(), "(2*Sqrt[2/3])/3");
  }

  #[test]
  fn rational_to_rational_power_minus_three_halves() {
    assert_eq!(interpret("(2/3)^(-3/2)").unwrap(), "(3*Sqrt[3/2])/2");
  }
}

mod machine_complex_power_zero_imaginary {
  use super::*;

  // A machine complex base raised to an integer stays a machine complex
  // number when the imaginary part comes out zero, so a Newton iteration
  // on the real axis does not turn exact (Flower Fractals).
  #[test]
  fn integer_power_stays_inexact() {
    assert_eq!(
      interpret(
        "{InputForm[(-1. + 0.*I)^4], InputForm[(0. + 1. I)^2], \
         InputForm[(1. + 1. I)^4]}"
      )
      .unwrap(),
      "{InputForm[1. + 0.*I], InputForm[-1. + 0.*I], InputForm[-4. + 0.*I]}"
    );
  }

  #[test]
  fn e_to_complex_with_zero_imaginary() {
    // Regression: a structurally complex exponent whose imaginary part
    // works out to `0.` still numericizes. Previously `E^(0.5 + 0.*I)`
    // stayed symbolic, so `s*Exp[I*t]` at `t = 0.` never evaluated. The
    // result is a machine complex number, as in Wolfram.
    assert_eq!(
      interpret("E^(0.5 + 0.*I)").unwrap(),
      "1.6487212707001282 + 0.*I"
    );
  }

  #[test]
  fn real_base_complex_exponent_with_zero_imaginary() {
    assert_eq!(
      interpret("2.^(0.5 + 0.*I)").unwrap(),
      "1.414213562373095 + 0.*I"
    );
  }

  #[test]
  fn exact_complex_exponents_stay_symbolic() {
    // Exact symbolic forms keep their shape — only inexact operands
    // numericize.
    assert_eq!(interpret("Exp[I]").unwrap(), "E^I");
    assert_eq!(interpret("Exp[I*Pi/3]").unwrap(), "E^(I/3*Pi)");
  }
}

mod power_of_i {
  use super::*;

  #[test]
  fn i_squared() {
    assert_eq!(interpret("I^2").unwrap(), "-1");
  }

  #[test]
  fn i_cubed() {
    assert_eq!(interpret("I^3").unwrap(), "-I");
  }

  #[test]
  fn i_fourth() {
    assert_eq!(interpret("I^4").unwrap(), "1");
  }

  #[test]
  fn i_negative_one() {
    assert_eq!(interpret("I^(-1)").unwrap(), "-I");
  }

  #[test]
  fn i_negative_two() {
    assert_eq!(interpret("I^(-2)").unwrap(), "-1");
  }

  #[test]
  fn x_to_zero() {
    assert_eq!(interpret("a^0").unwrap(), "1");
    assert_eq!(interpret("5^0").unwrap(), "1");
  }
}

mod negative_base_fractional_exponent {
  use super::*;

  #[test]
  fn n_neg1_one_third() {
    // N[(-1)^(1/3)] should give a complex number, not Indeterminate
    let result = interpret("N[(-1)^(1/3)]").unwrap();
    assert!(
      result.contains('I'),
      "Expected complex result, got: {result}"
    );
    assert!(
      result.contains("0.5"),
      "Expected real part ~0.5, got: {result}"
    );
  }

  #[test]
  fn n_neg1_two_thirds() {
    let result = interpret("N[(-1)^(2/3)]").unwrap();
    assert!(
      result.contains('I'),
      "Expected complex result, got: {result}"
    );
  }

  #[test]
  fn float_negative_base_fractional_exp() {
    // (-1.0)^0.5 should give I, not Indeterminate
    let result = interpret("(-1.0)^0.5").unwrap();
    assert!(
      result.contains('I'),
      "Expected complex result, got: {result}"
    );
  }

  #[test]
  fn negative_base_power_not_indeterminate() {
    // Negative base with fractional exponent must not return Indeterminate
    let result = interpret("(-2.0)^0.5").unwrap();
    assert_ne!(result, "Indeterminate");
    assert!(
      result.contains('I'),
      "Expected complex result, got: {result}"
    );
  }
}

mod subtract_function {
  use super::*;

  #[test]
  fn subtract_basic() {
    assert_eq!(interpret("Subtract[5, 2]").unwrap(), "3");
  }

  #[test]
  fn subtract_negative_result() {
    assert_eq!(interpret("Subtract[2, 5]").unwrap(), "-3");
  }

  #[test]
  fn subtract_distributes_minus_over_plus() {
    // a - (b - c) should distribute: a + (-b) + c
    assert_eq!(interpret("a - (b - c)").unwrap(), "a - b + c");
  }

  #[test]
  fn subtract_distributes_minus_over_sum() {
    // x - (a + b + c) = x - a - b - c
    assert_eq!(interpret("x - (a + b + c)").unwrap(), "-a - b - c + x");
  }

  #[test]
  fn negate_sum() {
    // -(a + b) = -a - b
    assert_eq!(interpret("-(a + b)").unwrap(), "-a - b");
  }

  #[test]
  fn subtract_nested() {
    // a - (b - (c - d)) = a - b + c - d
    assert_eq!(interpret("a - (b - (c - d))").unwrap(), "a - b + c - d");
  }
}

mod multiplication_formatting {
  use super::*;

  #[test]
  fn times_no_spaces() {
    assert_eq!(interpret("Times[2, x]").unwrap(), "2*x");
  }

  // A negative non-integer rational coefficient absorbs its sign into a
  // single additive factor, negating every term (found via the
  // differential fuzzer's -126/(54 + Pi) case); integer and symbolic
  // coefficients keep their sign.
  #[test]
  fn negative_rational_absorbs_sign_into_sum() {
    for (input, expected) in [
      ("(-1/3)*(-2 + x)", "(2 - x)/3"),
      ("(-1/3)*(-2 - x)", "(2 + x)/3"),
      ("(-1/42)*(-54 - Pi)", "(54 + Pi)/42"),
      ("(-1/3)*(2 - x)", "(-2 + x)/3"),
      ("(-54 - Pi)/(-42)", "(54 + Pi)/42"),
      ("-2*(-1 - x)", "-2*(-1 - x)"),
      ("(1/3)*(-2 - x)", "(-2 - x)/3"),
      ("a*(-2 - x)", "a*(-2 - x)"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // Divide evaluates its operands before quotient rewrites, so a
  // once-evaluated inner quotient participates in sign-normalized form.
  #[test]
  fn divide_head_evaluates_operands() {
    assert_eq!(
      interpret("Divide[-3, Divide[54 + Pi, 42]]").unwrap(),
      "-126/(54 + Pi)"
    );
    assert_eq!(interpret("Divide[6, Divide[4, 2]]").unwrap(), "3");
  }

  // Quotient evaluation normalizes a Rational[-1, d] coefficient into the
  // sum INTERNALLY, so enclosing quotient rewrites see the flipped form
  // (the differential fuzzer's -126/(54 + Pi) chain); a typed negative-led
  // denominator stays put like wolframscript.
  #[test]
  fn nested_quotients_normalize_signs() {
    assert_eq!(
      interpret("-3/((-54 - Pi)/(-42))").unwrap(),
      "-126/(54 + Pi)"
    );
    assert_eq!(
      interpret(
        "Divide[Plus[-83, 80], Divide[Times[Subtract[Pi, -54], Plus[-7, 6]], -42]]"
      )
      .unwrap(),
      "-126/(54 + Pi)"
    );
    assert_eq!(interpret("126/(-54 - Pi)").unwrap(), "126/(-54 - Pi)");
  }

  #[test]
  fn power_no_spaces() {
    assert_eq!(interpret("Power[x, 2]").unwrap(), "x^2");
  }

  #[test]
  fn negated_division_formatting() {
    // Wolfram displays -(a/b) not -a/b or (-a)/b
    assert_eq!(interpret("-a/b").unwrap(), "-(a/b)");
    assert_eq!(interpret("{-a/b}").unwrap(), "{-(a/b)}");
  }

  #[test]
  fn negated_product_formatting() {
    // Wolfram displays -(a*b) not -a*b
    assert_eq!(interpret("-a*b").unwrap(), "-(a*b)");
    assert_eq!(interpret("{-a*b}").unwrap(), "{-(a*b)}");
  }
}

mod implicit_times_in_function_body {
  use super::*;

  #[test]
  fn numeric_times_variable() {
    assert_eq!(interpret("f[x_] := 2 x; f[5]").unwrap(), "10");
  }

  #[test]
  fn numeric_times_function_call() {
    assert_eq!(
      interpret("L[n_] := 2 Fibonacci[n + 1] - 1; L[5]").unwrap(),
      "15"
    );
  }

  #[test]
  fn numeric_times_slot() {
    assert_eq!(interpret("3 # &[5]").unwrap(), "15");
  }

  #[test]
  fn numeric_times_slot_in_function_arg() {
    assert_eq!(interpret("f[3 # + 1]").unwrap(), "f[1 + 3*#1]");
  }

  #[test]
  fn numeric_times_slot_in_list() {
    assert_eq!(interpret("{3 #}").unwrap(), "{3*#1}");
  }

  #[test]
  fn numeric_times_slot_in_anonymous_function() {
    // The anonymous function is passed as an argument, not called directly
    assert_eq!(
      interpret("Map[If[EvenQ[#], #/2, 3 # + 1] &, {4, 5}]").unwrap(),
      "{2, 16}"
    );
  }
}

mod exact_value_returns {
  use super::*;

  #[test]
  fn sin_pi_half_returns_integer() {
    // Sin[Pi/2] should return 1 (Integer), not 1. (Real)
    assert_eq!(interpret("Sin[Pi/2]").unwrap(), "1");
  }

  #[test]
  fn cos_zero_returns_integer() {
    assert_eq!(interpret("Cos[0]").unwrap(), "1");
  }

  #[test]
  fn power_cube_root_returns_integer() {
    // Power[27, 1/3] should return 3 (Integer) when result is exact
    assert_eq!(interpret("Power[27, 1/3]").unwrap(), "3");
  }

  #[test]
  fn power_square_root_returns_integer() {
    assert_eq!(interpret("Power[16, 1/2]").unwrap(), "4");
  }

  #[test]
  fn large_float_power_scientific_notation() {
    // 1.05^1578 is ~2.73e33, must not overflow to i64::MAX
    let result = interpret("1.05^1578").unwrap();
    assert!(
      result.contains("*^"),
      "Expected scientific notation, got: {result}"
    );
    assert!(result.starts_with("2.73346"));
  }

  #[test]
  fn large_float_multiplication_scientific_notation() {
    // 50 * 1.05^1578 should produce scientific notation
    let result = interpret("50 * (1 + 0.05)^1578").unwrap();
    assert!(result.contains("*^35"), "Expected *^35, got: {result}");
  }

  #[test]
  fn real_scientific_notation_formatting() {
    assert_eq!(interpret("1000000.").unwrap(), "1.*^6");
    assert_eq!(interpret("999999.").unwrap(), "999999.");
    assert_eq!(interpret("0.000001").unwrap(), "1.*^-6");
    assert_eq!(interpret("0.00001").unwrap(), "0.00001");
  }

  #[test]
  fn real_scientific_notation_in_list() {
    assert_eq!(
      interpret("{1000000., 0.000001}").unwrap(),
      "{1.*^6, 1.*^-6}"
    );
  }

  #[test]
  fn parse_scientific_notation_literal() {
    // *^ notation should be parseable as a number literal
    assert_eq!(interpret("2.7*^7").unwrap(), "2.7*^7");
    assert_eq!(interpret("1.5*^-6").unwrap(), "1.5*^-6");
    assert_eq!(interpret("-3.14*^10").unwrap(), "-3.14*^10");
    assert_eq!(interpret("1.*^3").unwrap(), "1000.");
  }

  // Parsing `1.09*^12` as `mantissa * 10^exp` in f64 introduces rounding
  // (1.09 * 1e12 = 1090000000000.0001). Parsing the full literal as
  // `1.09e12` in one step yields the exact nearest f64, matching
  // wolframscript's display `1.09*^12`.
  #[test]
  fn scientific_literal_is_exact_to_nearest_f64() {
    assert_eq!(interpret("1.09*^12").unwrap(), "1.09*^12");
    assert_eq!(
      interpret("Complex[1.09*^12, 3.]").unwrap(),
      "1.09*^12 + 3.*I"
    );
  }

  #[test]
  fn scientific_notation_arithmetic() {
    // Arithmetic with *^ notation should work
    assert_eq!(interpret("2.5*^7 + 3.0*^7").unwrap(), "5.5*^7");
    assert_eq!(interpret("1.*^6 * 2").unwrap(), "2.*^6");
  }

  #[test]
  fn scientific_notation_in_compound_expression() {
    // *^ results from intermediate computations should be usable in subsequent expressions
    assert_eq!(interpret("x = 1.*^6; x * 2").unwrap(), "2.*^6");
  }

  #[test]
  fn integer_scientific_notation() {
    // Integer *^ with positive exponent produces Integer
    assert_eq!(interpret("5*^3").unwrap(), "5000");
    assert_eq!(interpret("5*^0").unwrap(), "5");
    assert_eq!(interpret("1*^6").unwrap(), "1000000");
    assert_eq!(interpret("Head[5*^3]").unwrap(), "Integer");

    // Integer *^ with negative exponent produces Rational
    assert_eq!(interpret("5*^-13").unwrap(), "1/2000000000000");
    assert_eq!(interpret("Head[5*^-13]").unwrap(), "Rational");
    assert_eq!(interpret("12*^-3").unwrap(), "3/250");
    assert_eq!(interpret("100*^-2").unwrap(), "1");

    // Negative mantissa
    assert_eq!(interpret("-5*^3").unwrap(), "-5000");
    assert_eq!(interpret("-5*^-13").unwrap(), "-1/2000000000000");
    assert_eq!(interpret("-2/3 // Head").unwrap(), "Rational");
    assert_eq!(interpret("-2/3").unwrap(), "-2/3");

    // Works in Quantity
    assert_eq!(
      interpret("Quantity[5*^-13, \"Bars\"]").unwrap(),
      "Quantity[1/2000000000000, Bars]"
    );
  }

  #[test]
  fn integer_scientific_notation_signed_exponent() {
    // An explicit `+` on the exponent is legal Wolfram; it used to be a
    // parse error.
    assert_eq!(interpret("2*^+5").unwrap(), "200000");
    assert_eq!(interpret("-3*^+2").unwrap(), "-300");
    assert_eq!(interpret("1.5*^+3").unwrap(), "1500.");
    assert_eq!(interpret("Head[2*^+5]").unwrap(), "Integer");
  }

  #[test]
  fn integer_scientific_notation_stays_exact_past_i128() {
    // The rational stayed exact only while 10^|exp| fit in an i128; beyond
    // that it fell back to a machine real and lost the value.
    assert_eq!(interpret("Head[1*^-300]").unwrap(), "Rational");
    assert_eq!(interpret("1*^-300 * 10^300").unwrap(), "1");
    assert_eq!(interpret("Head[1*^+150]").unwrap(), "Integer");
    assert_eq!(interpret("1*^+150 / 10^150").unwrap(), "1");
    assert_eq!(interpret("2*^-40 * 5*^40").unwrap(), "10");
  }

  #[test]
  fn mean_returns_rational() {
    // Mean[{0, 0, 0, 10}] = 10/4 = 5/2
    assert_eq!(interpret("Mean[{0, 0, 0, 10}]").unwrap(), "5/2");
  }

  #[test]
  fn mean_returns_integer_when_exact() {
    // Mean[{2, 4, 6}] = 12/3 = 4
    assert_eq!(interpret("Mean[{2, 4, 6}]").unwrap(), "4");
  }

  #[test]
  fn median_even_count_returns_rational() {
    // Median[{1, 2, 3, 4}] = (2+3)/2 = 5/2
    assert_eq!(interpret("Median[{1, 2, 3, 4}]").unwrap(), "5/2");
  }

  #[test]
  fn median_odd_count_returns_integer() {
    // Median[{1, 2, 3}] = 2
    assert_eq!(interpret("Median[{1, 2, 3}]").unwrap(), "2");
  }

  #[test]
  fn median_preserves_real_type() {
    // Median of reals should return real
    assert_eq!(interpret("Median[{1.5, 2.5, 3.5, 4.5}]").unwrap(), "3.");
  }

  // On an association, statistics operate on the values.
  #[test]
  fn median_association() {
    assert_eq!(
      interpret("Median[<|a -> 1, b -> 2, c -> 3|>]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Median[<|a -> 1, b -> 2, c -> 3, d -> 4|>]").unwrap(),
      "5/2"
    );
  }

  #[test]
  fn min_max_association() {
    assert_eq!(
      interpret("MinMax[<|a -> 3, b -> 1, c -> 5|>]").unwrap(),
      "{1, 5}"
    );
  }

  #[test]
  fn variance_and_stddev_association() {
    assert_eq!(
      interpret("Variance[<|a -> 1, b -> 2, c -> 3|>]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("StandardDeviation[<|a -> 2, b -> 4, c -> 6|>]").unwrap(),
      "2"
    );
  }

  #[test]
  fn variance_symbolic_list() {
    // Symbolic Variance[list] == Covariance[list, list], using the
    // Conjugate-based deviation product. wolframscript factors the n == 2 case
    // and leaves n >= 3 expanded — Woxi must match both forms exactly.
    assert_eq!(
      interpret("Variance[{a, b}]").unwrap(),
      "((a - b)*(Conjugate[a] - Conjugate[b]))/2"
    );
    assert_eq!(
      interpret("Variance[{a, b, c}]").unwrap(),
      "((2*a - b - c)*Conjugate[a] + (-a + 2*b - c)*Conjugate[b] + \
       (-a - b + 2*c)*Conjugate[c])/6"
    );
    // Mixed symbolic/numeric entries keep the factored n == 2 shape.
    assert_eq!(
      interpret("Variance[{x, 2}]").unwrap(),
      "((-2 + x)*(-2 + Conjugate[x]))/2"
    );
    // Numeric paths are unaffected by the symbolic delegation.
    assert_eq!(interpret("Variance[{1, 2, 3, 4, 5}]").unwrap(), "5/2");
    assert_eq!(interpret("Variance[{2 + I, 3 - I}]").unwrap(), "5/2");
  }

  #[test]
  fn quantile_association() {
    assert_eq!(
      interpret("Quantile[<|a -> 1, b -> 2, c -> 3, d -> 4|>, 1/2]").unwrap(),
      "2"
    );
  }

  #[test]
  fn quotient_positive() {
    assert_eq!(interpret("Quotient[23, 7]").unwrap(), "3");
  }

  #[test]
  fn quotient_negative_dividend() {
    // Floor division, not truncation
    assert_eq!(interpret("Quotient[-23, 7]").unwrap(), "-4");
  }

  #[test]
  fn quotient_negative_divisor() {
    assert_eq!(interpret("Quotient[23, -7]").unwrap(), "-4");
  }

  #[test]
  fn quotient_remainder_basic() {
    assert_eq!(interpret("QuotientRemainder[23, 7]").unwrap(), "{3, 2}");
  }

  #[test]
  fn quotient_remainder_negative() {
    assert_eq!(interpret("QuotientRemainder[-23, 7]").unwrap(), "{-4, 5}");
  }

  #[test]
  fn quotient_remainder_negative_divisor() {
    assert_eq!(interpret("QuotientRemainder[23, -7]").unwrap(), "{-4, -5}");
  }

  // Gaussian Quotient = Round[m/n] (component-wise round-half-to-even); the
  // result displays as `a + b*I`, not a raw Complex[...] literal.
  #[test]
  fn quotient_gaussian_integer() {
    assert_eq!(interpret("Quotient[7 + 3 I, 2]").unwrap(), "4 + 2*I");
    assert_eq!(interpret("Quotient[1 + I, 2]").unwrap(), "0");
    assert_eq!(interpret("Quotient[3 + I, 2]").unwrap(), "2");
    assert_eq!(interpret("Quotient[1 + 6 I, 2 + I]").unwrap(), "2 + 2*I");
    assert_eq!(interpret("Quotient[5, 2 + I]").unwrap(), "2 - I");
  }

  #[test]
  fn quotient_remainder_gaussian() {
    assert_eq!(
      interpret("QuotientRemainder[7 + 3 I, 2]").unwrap(),
      "{4 + 2*I, -1 - I}"
    );
    assert_eq!(
      interpret("QuotientRemainder[1 + I, 2]").unwrap(),
      "{0, 1 + I}"
    );
  }

  #[test]
  fn quotient_with_offset_positive() {
    // Quotient[n, m, d] = Floor[(n - d) / m]
    // (17 - 3)/5 = 2.8, Floor = 2
    assert_eq!(interpret("Quotient[17, 5, 3]").unwrap(), "2");
  }

  #[test]
  fn quotient_with_offset_one() {
    assert_eq!(interpret("Quotient[17, 5, 1]").unwrap(), "3");
  }

  #[test]
  fn quotient_with_offset_negative_dividend() {
    // (-17 - 3)/5 = -4, Floor = -4
    assert_eq!(interpret("Quotient[-17, 5, 3]").unwrap(), "-4");
  }

  #[test]
  fn quotient_with_offset_invariant() {
    // n == Quotient[n, m, d] * m + Mod[n, m, d]
    assert_eq!(
      interpret("17 - (Quotient[17, 5, 3] * 5 + Mod[17, 5, 3])").unwrap(),
      "0"
    );
  }

  #[test]
  fn quotient_with_offset_rationals() {
    // Quotient[17/2, 3/2, 1/2] = Floor[((17/2) - (1/2)) / (3/2)]
    //                         = Floor[8 / (3/2)]
    //                         = Floor[16/3] = 5
    assert_eq!(interpret("Quotient[17/2, 3/2, 1/2]").unwrap(), "5");
  }
}

mod infinity_arithmetic {
  use super::*;

  /// Infinite terms order in a sum as the `DirectedInfinity[…]` calls they
  /// are, and a negative direction prints inside the term.
  #[test]
  fn infinite_terms_in_sums() {
    assert_eq!(
      interpret(
        "{x Infinity + y, y + Infinity f[x], f[x] + x Infinity, \
       a + x Infinity + z^2 + g[1], x^2 Infinity + x, Infinity x + Sqrt[x], \
       Infinity x + a b, x I Infinity + y}"
      )
      .unwrap(),
      "{y + x*Infinity, y + Infinity*f[x], x*Infinity + f[x], \
       a + z^2 + x*Infinity + g[1], x + x^2*Infinity, Sqrt[x] + x*Infinity, \
       a*b + x*Infinity, y + x*DirectedInfinity[I]}"
    );
    assert_eq!(interpret("b + x*(-Infinity)").unwrap(), "b + x*-Infinity");
    assert_eq!(
      interpret("f[y] - x Infinity").unwrap(),
      "x*-Infinity + f[y]"
    );
  }

  #[test]
  fn infinity_plus_finite() {
    assert_eq!(interpret("Infinity + 100").unwrap(), "Infinity");
  }

  #[test]
  fn neg_infinity_plus_finite() {
    assert_eq!(interpret("-Infinity + 100").unwrap(), "-Infinity");
  }

  #[test]
  fn real_coefficient_times_infinity() {
    // A positive real coefficient × Infinity collapses to Infinity;
    // a negative one to -Infinity (matching the integer/rational cases).
    assert_eq!(interpret("2.5 Infinity").unwrap(), "Infinity");
    assert_eq!(interpret("-2.5 Infinity").unwrap(), "-Infinity");
    assert_eq!(interpret("2.5 (-Infinity)").unwrap(), "-Infinity");
  }

  #[test]
  fn positive_constant_times_infinity() {
    // Known-positive constants and algebraic factors are absorbed.
    assert_eq!(interpret("Pi Infinity").unwrap(), "Infinity");
    assert_eq!(interpret("E Infinity").unwrap(), "Infinity");
    assert_eq!(interpret("GoldenRatio Infinity").unwrap(), "Infinity");
    assert_eq!(interpret("Degree Infinity").unwrap(), "Infinity");
    assert_eq!(interpret("Sqrt[2] Infinity").unwrap(), "Infinity");
    assert_eq!(interpret("-Pi Infinity").unwrap(), "-Infinity");
  }

  #[test]
  fn symbolic_coefficient_times_infinity_unchanged() {
    // A factor of unknown sign keeps the product symbolic.
    assert_eq!(interpret("a Infinity").unwrap(), "a*Infinity");
  }

  #[test]
  fn e_to_infinity() {
    assert_eq!(interpret("E^Infinity").unwrap(), "Infinity");
  }

  #[test]
  fn e_to_neg_infinity() {
    assert_eq!(interpret("E^(-Infinity)").unwrap(), "0");
  }

  #[test]
  fn exp_infinity() {
    assert_eq!(interpret("Exp[Infinity]").unwrap(), "Infinity");
  }

  #[test]
  fn machine_exp_overflow_promotes_to_arbitrary_precision() {
    // Past the machine range the result is an arbitrary-precision number
    // instead of `Infinity`, and it keeps combining with others.
    assert_eq!(interpret("Head[Exp[1000.]]").unwrap(), "Real");
    assert_eq!(
      interpret("Exp[1000.]/Exp[999.] // N").unwrap(),
      "2.718281828459045"
    );
  }

  #[test]
  fn machine_gamma_overflow_promotes_to_arbitrary_precision() {
    // Gamma and Factorial of a machine real past the machine range continue
    // as arbitrary-precision numbers at machine precision, like Exp, instead
    // of ComplexInfinity.
    for input in ["Gamma[201.]", "200.!", "Factorial[200.]"] {
      assert_eq!(
        interpret(input).unwrap(),
        "7.886578673647905035523632139`15.954589770191005*^374",
        "{input}"
      );
      assert_eq!(
        interpret(&format!("Precision[{input}]")).unwrap(),
        "15.954589770191005",
        "{input}"
      );
    }
    assert_eq!(interpret("N[Gamma[401/2]/Gamma[200.5]]").unwrap(), "1.");
    assert_eq!(
      interpret("Factorial[999.5] == Gamma[1000.5]").unwrap(),
      "True"
    );
    // Within the machine range the result stays a machine real.
    assert_eq!(interpret("Head[Gamma[171.5]]").unwrap(), "Real");
  }

  #[test]
  fn machine_gamma_far_past_range_overflows() {
    for input in ["Gamma[1.*^15]", "Factorial[1.*^15]"] {
      let result = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(result.result, "Overflow[]", "{input}");
      assert!(
        result.warnings.iter().any(|w| w.contains("General::ovfl")),
        "{input}: {:?}",
        result.warnings
      );
    }
  }

  // An operand already past machine range is carried on as the
  // arbitrary-precision number it is rather than made exact: the exact
  // value of `Exp[6.*^6]` has millions of digits, and raising it to a
  // machine power took a quarter of a second.
  #[test]
  fn machine_power_of_number_past_range() {
    assert_eq!(interpret("Exp[6.*^6]^0.5 == Exp[3.*^6]").unwrap(), "True");
    assert_eq!(
      interpret("Precision[Exp[6.*^6]^1.5]").unwrap(),
      "15.954589770191005"
    );
    assert_eq!(
      interpret("(-Exp[6.*^6])^0.5").unwrap(),
      "0. + 2.790678172222337324074659`15.954589770191005*^1302883*I"
    );
    assert_eq!(
      interpret("First[AbsoluteTiming[Do[Exp[6.*^6 + k]^0.5, {k, 20}]]] < 1")
        .unwrap(),
      "True"
    );
  }

  fn assert_munfl(input: &str, expected: &str, culprit: &str) {
    let result = woxi::interpret_with_stdout(input).unwrap();
    assert_eq!(result.result, expected, "{input}");
    let message = format!(
      "General::munfl: {culprit} is too small to represent as a normalized \
       machine number; precision may be lost."
    );
    assert!(
      result.warnings.iter().any(|w| w.contains(&message)),
      "{input}: expected {message:?}, got {:?}",
      result.warnings
    );
  }

  // A machine result below `$MinMachineNumber` keeps the machine value (a
  // subnormal or 0.) and reports General::munfl.
  #[test]
  fn machine_underflow_reports_munfl() {
    assert_munfl("Exp[-800.]", "0.", "Exp[-800.]");
    assert_munfl("Exp[-745.]", "5.*^-324", "Exp[-745.]");
    // A culprit with a power of ten is typeset in 2D, as in wolframscript.
    let munfl_2d = |input: &str, expected: &str, culprit: &str| {
      let result = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(result.result, expected, "{input}");
      assert!(
        result.warnings.iter().any(|w| w.contains(culprit)
          && w.contains("General::munfl: ")
          && w.contains(" is too small to represent")),
        "{input}: got {:?}",
        result.warnings
      );
    };
    munfl_2d(
      "1.*^-200*1.*^-200",
      "0.",
      "1. 10     1. 10     is too small",
    );
    munfl_2d(
      "1.*^-300*1.*^-10",
      "1.*^-310",
      "1. 10     1. 10    is too small",
    );
    munfl_2d(
      "1.*^-300/1.*^10",
      "1.*^-310",
      "1. 10     1. 10    is too small",
    );
    // The product is folded from the left: the message names the two
    // factors whose product first left the normalized range.
    munfl_2d("2*1.*^-300*1.*^-30", "0.", "-300      -30");
    munfl_2d(
      "1.*^-200*1.*^-200*x",
      "0.",
      "1. 10     1. 10     is too small",
    );
    munfl_2d("2.^-1023", "1.1125369292536007*^-308", "-1023");
    munfl_2d("N[Pi^-1000]", "0.", "3.14159      is too small");
    munfl_2d("0.5^2000.", "0.", "0.5      is too small");
    let quiet = woxi::interpret_with_stdout("0.*1.*^-300").unwrap();
    assert_eq!(quiet.result, "0.");
    assert!(quiet.warnings.is_empty(), "{:?}", quiet.warnings);
  }

  // Dividing by a subnormal machine number multiplies by its reciprocal,
  // which leaves the machine range and promotes to arbitrary precision, so
  // the quotient comes back into range instead of becoming Infinity.
  #[test]
  fn divide_by_subnormal_machine_number() {
    assert_eq!(interpret("x = 1.*^-315; x/x").unwrap(), "1.");
    assert_eq!(interpret("a = 1.36930634*^-315; a/(a + 0.)").unwrap(), "1.");
    assert_eq!(
      interpret("1/1.*^-310").unwrap(),
      "1.0000000000000030550672497102401364998425`15.954589770191005*^310"
    );
    assert_eq!(
      interpret("2./1.*^-310").unwrap(),
      "2.000000000000006110134499420480272999685`15.954589770191005*^310"
    );
    // A softmax weight whose terms underflow past the normalized range.
    let quiet = "Quiet[Exp[-725.]/(Exp[-725.] + Exp[-875.])]";
    assert_eq!(interpret(quiet).unwrap(), "1.");
  }

  // The explicit `Divide` head and a quotient by an exact number promote a
  // result past the machine range like the `/` operator does.
  #[test]
  fn divide_past_machine_range_promotes() {
    assert_eq!(
      interpret("Divide[1.*^300, 1.*^-10]").unwrap(),
      "1.0000000000000000160725629397066780839801`15.954589770191005*^310"
    );
    let big =
      "1.0000000000000000525047602552044202487045`15.954589770191005*^310";
    assert_eq!(interpret("Divide[1.*^300, 10^-10]").unwrap(), big);
    assert_eq!(interpret("1.*^300/10^-10").unwrap(), big);
    assert_eq!(interpret("1.*^300/(1/10^10)").unwrap(), big);
    assert_eq!(
      interpret("Divide[2., 1.*^-310]").unwrap(),
      "2.000000000000006110134499420480272999685`15.954589770191005*^310"
    );
    // The message lays the product out in 2D, its exponents raised.
    for input in ["Divide[1.*^-300, 1.*^10]", "1.*^-300/10^10"] {
      let result = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(result.result, "1.*^-310", "{input}");
      assert_eq!(
        result.warnings,
        vec![
          "                     -300      -10\nGeneral::munfl: 1. 10     \
           1. 10    is too small to represent as a normalized machine \
           number; precision may be lost."
            .to_string()
        ],
        "{input}"
      );
    }
    // In-range quotients keep their single machine rounding.
    assert_eq!(interpret("Divide[37, 1.8]").unwrap(), "20.555555555555554");
    assert_eq!(interpret("7./10").unwrap(), "0.7000000000000001");
  }

  // N evaluates an expression whose machine value underflowed or overflowed
  // part by part, so overflowing parts carry on as arbitrary-precision
  // numbers and underflowing ones report General::munfl.
  #[test]
  fn n_of_parts_outside_the_machine_range() {
    assert_munfl("N[Exp[-800]]", "0.", "Exp[-800.]");
    assert_munfl("N[E^-750]", "0.", "Exp[-750.]");
    assert_munfl("N[Cosh[750]/Exp[750]]", "0.", "Exp[-750.]");
    assert_eq!(
      interpret("N[Exp[750]]").unwrap(),
      "5.25849454145480416680773554928684006`13.079528506799303*^325"
    );
    assert_eq!(
      interpret("N[Exp[750]/(Exp[750] + Exp[747])] // N").unwrap(),
      "0.9525741268224333"
    );
    assert_eq!(
      interpret("Precision[N[Exp[750]/(Exp[750] + Exp[747])]] < 13").unwrap(),
      "True"
    );
    assert_eq!(interpret("N[E^x]").unwrap(), "2.718281828459045^x");
    assert_eq!(interpret("N[Sin[Pi/7] - Sin[Pi/7]]").unwrap(), "0.");
  }

  // Sinh and Cosh of a machine real past the machine range are
  // arbitrary-precision numbers, like the Exp they amount to.
  #[test]
  fn hyperbolic_machine_overflow_promotes() {
    assert_eq!(
      interpret("Cosh[750.]").unwrap(),
      "2.62924727072740208340386777464342003`13.079528506799303*^325"
    );
    assert_eq!(
      interpret("Sinh[-750.]").unwrap(),
      "-2.62924727072740208340386777464342003`13.079528506799303*^325"
    );
    assert_eq!(interpret("Cosh[700.]").unwrap(), "5.0711602736750225*^303");
  }

  // A machine result far past the machine range is still a number: it is
  // stored with its exponent instead of every decimal digit, so it stays
  // cheap however large the exponent is.
  #[test]
  fn machine_overflow_far_past_the_machine_range_stays_a_number() {
    assert_eq!(
      interpret("Exp[30000.]").unwrap(),
      "6.83057237791488419327351`11.47746851547134*^13028"
    );
    assert_eq!(
      interpret("Exp[1.*^9]").unwrap(),
      "8.002981770660972533`6.954589770191003*^434294481"
    );
    assert_eq!(
      interpret("10.^30000.").unwrap(),
      "1.`11.115252826771878*^30000"
    );
    assert_eq!(
      interpret("2.^1.*^6").unwrap(),
      "9.9006562292958982506979236163018810186`10.113764309145864*^301029"
    );
    assert_eq!(
      interpret("-1 + E^1.*^9").unwrap(),
      "8.002981770660972533`6.954589770191003*^434294481"
    );
    assert_eq!(interpret("Head[Exp[1.*^6]]").unwrap(), "Real");
  }

  // An underflowed factor annihilates an overflowed one: the product is
  // `0.`, not the `Indeterminate` that `0. * Infinity` would be.
  #[test]
  fn underflow_times_overflow_is_zero() {
    assert_eq!(interpret("E^-30000.*(-1 + E^30000.)").unwrap(), "0.");
    assert_eq!(interpret("E^-1.*^9*(-1 + E^1.*^9)").unwrap(), "0.");
    assert_eq!(
      interpret("Table[E^(-E^x) (E^(E^x) - 1), {x, {1., 7., 12., 20.}}]")
        .unwrap(),
      "{0.9340119641546875, 0., 0., 0.}"
    );
  }

  #[test]
  fn arithmetic_on_numbers_with_huge_exponents() {
    assert_eq!(
      interpret(
        "x = 1.5`20*^50000; {x > 10^50000, x < 10^50001, Sqrt[x], 1/x, \
         x - x, Precision[x], x === 1.5`20*^50000}"
      )
      .unwrap(),
      "{True, True, \
       1.2247448713915890490986420373529`20.30102999566398*^25000, \
       6.66666666666666666666666666666667`20.*^-50001, \
       0``-49980.47712125472, 20., True}"
    );
    // WL's last bit differs (`-480.17609125905574`), so the accuracy is
    // pinned to ten decimals.
    assert_eq!(
      interpret(
        "{Round[Accuracy[1.5`20*^500], 10^-10], 1.5`20*^50 - 1.5`20*^50}"
      )
      .unwrap(),
      "{-4801760912591/10000000000, 0``-30.477121254719663}"
    );
    assert_eq!(
      interpret("N[Exp[1.*^6] - Exp[1.*^6]/2]").unwrap(),
      "1.516607698401043772543`9.47746851547134*^434294"
    );
    assert_eq!(
      interpret("Log[Exp[1.*^6]]").unwrap(),
      "999999.999999999999999999999867420751412`15.954589770191003"
    );
    assert_eq!(
      interpret("SetPrecision[1.5`20*^10002, Infinity] == 15*10^10001")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn huge_exponent_literals_and_display() {
    assert_eq!(
      interpret("InputForm[{1.*^50000, 1.5`20*^-50000, -2.5`20*^123456}]")
        .unwrap(),
      "InputForm[{1.`15.954589770191005*^50000, 1.5`20.*^-50000, \
       -2.5`20.*^123456}]"
    );
    assert_eq!(
      interpret("ToString[1.5`20*^50000]").unwrap(),
      "                        50000\n1.5000000000000000000 10"
    );
    assert_eq!(
      interpret("ToString[TeXForm[1.5`3*^10005]] // StringLength").unwrap(),
      "21"
    );
    assert_eq!(
      interpret(
        "ToString[TeXForm[#]] & /@ {1.5`3*^5, 1.5`3*^7, 123.456`10*^100, \
         1.5`20*^-7}"
      )
      .unwrap(),
      "{150000., 1.50\\times 10^7, 1.234560000\\times 10^{102}, \
       \\text{1.5$\\grave{ }$20.*${}^{\\wedge}$-7}}"
    );
  }

  // Past the range of the arbitrary-precision type itself.
  #[test]
  fn results_past_the_arbitrary_precision_range_overflow() {
    assert_eq!(interpret("Exp[2.*^9]").unwrap(), "Infinity");
    assert_eq!(interpret("Exp[1.*^9]*Exp[1.*^9]").unwrap(), "Overflow[]");
    assert_eq!(interpret("Exp[1.*^9]^2").unwrap(), "Overflow[]");
    assert_eq!(interpret("Exp[1.*^9]^-2").unwrap(), "Underflow[]");
  }

  // The value lies outside the machine range; this used to panic. The
  // mantissa keeps the precision of the number.
  #[test]
  fn mantissa_exponent_beyond_machine_range_does_not_panic() {
    assert_eq!(
      interpret("MantissaExponent[1.5`20*^5000]").unwrap(),
      "{0.15`20., 5001}"
    );
    assert_eq!(
      interpret("MantissaExponent[-1.5`20*^-5000]").unwrap(),
      "{-0.15`20., -4999}"
    );
    assert_eq!(
      interpret("MantissaExponent[1.5`20]").unwrap(),
      "{0.15`20., 1}"
    );
    assert_eq!(
      interpret("MantissaExponent[1.5`20*^5000, 2]").unwrap(),
      "{0.58456564020360417067573715749585715928`20., 16611}"
    );
  }

  #[test]
  fn machine_overflow_in_products_sums_and_powers() {
    // `/` binds tighter than `*`: this is `1.*^200 (1.*^200/1.*^400)`,
    // whose quotient underflows to 0. in wolframscript as well.
    assert_eq!(
      interpret("1.*^200 * 1.*^200 / (1.*^300 * 1.*^100) // N").unwrap(),
      "0."
    );
    assert_eq!(
      interpret("(10.^400 + 10.^400) / 10.^399 // N").unwrap(),
      "20."
    );
    assert_eq!(interpret("1.5^3000 / 1.5^2999 // N").unwrap(), "1.5");
    assert_eq!(
      interpret("Total[{1.7*^308, 1.7*^308, -1.7*^308}] // N").unwrap(),
      "1.7*^308"
    );
  }

  #[test]
  fn machine_overflow_ratio_of_exponentials() {
    // Each exponential overflows on its own, their ratio does not.
    assert_eq!(
      interpret(
        "(3. E^(29248./10.) + 2. E^(29240./10.)) / (3. E^(29248./10.)) // N"
      )
      .unwrap(),
      "1.2995526427448143"
    );
  }

  #[test]
  fn exp_neg_infinity() {
    assert_eq!(interpret("Exp[-Infinity]").unwrap(), "0");
  }

  #[test]
  fn infinity_to_positive_power() {
    assert_eq!(interpret("Infinity^2").unwrap(), "Infinity");
    assert_eq!(interpret("Infinity^10").unwrap(), "Infinity");
  }

  #[test]
  fn infinity_to_negative_power() {
    assert_eq!(interpret("Infinity^(-1)").unwrap(), "0");
    assert_eq!(interpret("Infinity^(-3)").unwrap(), "0");
  }

  #[test]
  fn neg_infinity_to_integer_power() {
    assert_eq!(interpret("(-Infinity)^2").unwrap(), "Infinity");
    assert_eq!(interpret("(-Infinity)^3").unwrap(), "-Infinity");
    assert_eq!(interpret("(-Infinity)^(-1)").unwrap(), "0");
  }

  #[test]
  fn base_to_infinity() {
    assert_eq!(interpret("2^Infinity").unwrap(), "Infinity");
    assert_eq!(interpret("Power[1/2, Infinity]").unwrap(), "0");
    assert_eq!(interpret("1^Infinity").unwrap(), "Indeterminate");
  }

  #[test]
  fn base_to_neg_infinity() {
    assert_eq!(interpret("2^(-Infinity)").unwrap(), "0");
    assert_eq!(interpret("Power[1/2, -Infinity]").unwrap(), "Infinity");
  }

  #[test]
  fn infinity_divide_infinity() {
    assert_eq!(interpret("Infinity / Infinity").unwrap(), "Indeterminate");
  }

  #[test]
  fn complex_infinity_power() {
    assert_eq!(interpret("ComplexInfinity^2").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("ComplexInfinity^(-1)").unwrap(), "0");
  }

  #[test]
  fn infinity_power_zero_is_indeterminate() {
    assert_eq!(interpret("Infinity^0").unwrap(), "Indeterminate");
  }

  // Every `::indet` report sets the exponent above the baseline where it
  // would be typeset, and none of them carries a leading blank line of its
  // own — the emitter already prints one, so a second would print two where
  // wolframscript prints one.
  #[test]
  fn indeterminate_power_messages_are_typeset_alike() {
    for (code, message) in [
      (
        "0^0",
        "                                        0\n\
         Power::indet: Indeterminate expression 0  encountered.",
      ),
      (
        "(-1)^Infinity",
        "                                              Infinity\n\
         Infinity::indet: Indeterminate expression (-1)         encountered.",
      ),
      (
        "Infinity^0",
        "                                                  0\n\
         Infinity::indet: Indeterminate expression Infinity  encountered.",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), "Indeterminate");
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m == message),
        "{code}: expected {message:?}, got {msgs:?}"
      );
    }
  }

  #[test]
  fn sqrt_infinity() {
    assert_eq!(interpret("Sqrt[Infinity]").unwrap(), "Infinity");
    assert_eq!(
      interpret("Sqrt[ComplexInfinity]").unwrap(),
      "ComplexInfinity"
    );
  }

  #[test]
  fn infinity_times_zero() {
    assert_eq!(interpret("Infinity * 0").unwrap(), "Indeterminate");
    assert_eq!(interpret("0 * Infinity").unwrap(), "Indeterminate");
    assert_eq!(interpret("-Infinity * 0").unwrap(), "Indeterminate");
    assert_eq!(interpret("0 * (-Infinity)").unwrap(), "Indeterminate");
    assert_eq!(interpret("ComplexInfinity * 0").unwrap(), "Indeterminate");
    assert_eq!(interpret("0 * ComplexInfinity").unwrap(), "Indeterminate");
  }

  #[test]
  fn division_by_zero() {
    // n/0 → ComplexInfinity
    assert_eq!(interpret("1/0").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("5/0").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("(-1)/0").unwrap(), "ComplexInfinity");
    // 0/0 → Indeterminate (0 * ComplexInfinity)
    assert_eq!(interpret("0/0").unwrap(), "Indeterminate");
  }

  #[test]
  fn power_zero_negative() {
    // 0^(-n) → ComplexInfinity
    assert_eq!(interpret("Power[0, -1]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("Power[0, -2]").unwrap(), "ComplexInfinity");
  }

  #[test]
  fn one_to_any_power() {
    // 1^x → 1 for any x
    assert_eq!(interpret("1^x").unwrap(), "1");
    assert_eq!(interpret("1^(2 + 3 I)").unwrap(), "1");
    assert_eq!(interpret("1^100").unwrap(), "1");
  }

  #[test]
  fn integral_with_infinity_boundary() {
    assert_eq!(
      interpret("Integrate[x^2 Exp[-x], {x, 0, Infinity}]").unwrap(),
      "2"
    );
  }
}

mod power_zero_exponent {
  use super::*;

  // An inexact numeric base to the 0th power gives an inexact 1 (found
  // by the differential fuzzer: Woxi returned the exact 1).
  #[test]
  fn inexact_base_gives_inexact_one() {
    assert_eq!(interpret("2.0^0").unwrap(), "1.");
    assert_eq!(interpret("(-4.3)^0").unwrap(), "1.");
    assert_eq!(interpret("Power[Times[Pi, -4.3], 0]").unwrap(), "1.");
    assert_eq!(interpret("(1.5 + 2.5*I)^0").unwrap(), "1. + 0.*I");
    // Exact and symbolic bases stay exact — even when the symbolic
    // expression merely contains an inexact coefficient
    assert_eq!(interpret("2^0").unwrap(), "1");
    assert_eq!(interpret("(2 + I)^0").unwrap(), "1");
    assert_eq!(interpret("Pi^0").unwrap(), "1");
    assert_eq!(interpret("(2.0*x)^0").unwrap(), "1");
  }
}

mod infinity_comparisons {
  use super::*;

  // The functional comparison forms route through the same evaluation as
  // the operator syntax (found by the differential fuzzer: the nord
  // message was missing for LessEqual[1/0, 0]).
  #[test]
  fn functional_forms_match_operator_forms() {
    let result =
      woxi::interpret_with_stdout("LessEqual[Divide[1, 0], 0]").unwrap();
    assert_eq!(result.result, "ComplexInfinity <= 0");
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "LessEqual::nord: Invalid comparison with ComplexInfinity attempted."
      )),
      "expected nord, got {:?}",
      result.warnings
    );
    assert_eq!(interpret("Less[1, 2, 3]").unwrap(), "True");
    assert_eq!(interpret("Less[3, 2]").unwrap(), "False");
    assert_eq!(interpret("GreaterEqual[x, x]").unwrap(), "x >= x");
  }

  // Order comparisons with complex infinities are invalid: they emit
  // `<Head>::nord` and stay unevaluated (found by the differential
  // fuzzer). Real-directed infinities stay comparable.
  #[test]
  fn complex_infinity_order_comparisons_emit_nord() {
    for (input, head) in [
      ("Pi >= ComplexInfinity", "GreaterEqual"),
      ("1 < ComplexInfinity", "Less"),
      ("ComplexInfinity > 5", "Greater"),
      ("x < ComplexInfinity", "Less"),
      ("ComplexInfinity <= ComplexInfinity", "LessEqual"),
    ] {
      let result = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(result.result, input, "{input}");
      assert!(
        result.warnings.iter().any(|w| w.contains(&format!(
          "{head}::nord: Invalid comparison with ComplexInfinity attempted."
        ))),
        "expected nord for {input}, got {:?}",
        result.warnings
      );
    }
    // A non-real directed infinity names its direction in the message.
    let result =
      woxi::interpret_with_stdout("1 < DirectedInfinity[I]").unwrap();
    assert_eq!(result.result, "1 < DirectedInfinity[I]");
    assert!(
      result.warnings.iter().any(|w| w
        .contains("Less::nord: Invalid comparison with I Infinity attempted.")),
      "expected nord, got {:?}",
      result.warnings
    );
    // ... while a real direction is an ordinary -Infinity.
    assert_eq!(interpret("1 < DirectedInfinity[-1]").unwrap(), "False");
  }

  // A false numeric pair decides a chain before a complex infinity is
  // reported (found by the differential fuzzer: `55 < -70.7 <
  // ComplexInfinity` stayed unevaluated with a nord message).
  #[test]
  fn false_pair_decides_chain_with_complex_infinity() {
    for input in [
      "55 < -70.7 < ComplexInfinity",
      "Less[ComplexInfinity, 2, 1]",
      "LessEqual[2, 1, ComplexInfinity]",
    ] {
      let result = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(result.result, "False", "{input}");
      assert!(result.warnings.is_empty(), "{input}: {:?}", result.warnings);
    }
    let result =
      woxi::interpret_with_stdout("1 < 2 < ComplexInfinity").unwrap();
    assert_eq!(result.result, "2 < ComplexInfinity");
  }
}

mod chained_order_comparisons {
  use super::*;

  // Holding numeric pairs drop out of a chain; a numeric run keeps only
  // the ends next to a symbolic operand.
  #[test]
  fn numeric_runs_shrink_to_bounding_ends() {
    for (input, expected) in [
      ("Less[1, 2, a]", "2 < a"),
      ("Less[1, 2, 3, a]", "3 < a"),
      ("Less[a, 1, 2, 3]", "a < 1"),
      ("Less[a, 1, 2, b]", "a < 1 < 2 < b"),
      ("Less[a, 1, 2, 3, b]", "a < 1 < 3 < b"),
      ("Less[a, b, 1, 2]", "a < b < 1"),
      ("Less[1, 2, a, b, 3, 4]", "2 < a < b < 3"),
      ("LessEqual[a, 1, 1, b]", "a <= 1 <= 1 <= b"),
      ("Less[a, 1, Pi, b]", "a < 1 < Pi < b"),
      ("Less[1.5, 2, a]", "2 < a"),
      ("Greater[3, 2, a, 1]", "2 > a > 1"),
      ("Less[1, 2, a, 0]", "False"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // Ordering a non-real number against another number gives ::nord naming
  // the non-real operand; a symbolic partner compares nothing.
  #[test]
  fn non_real_order_comparisons_emit_nord() {
    let run = |code: &str| {
      let r = woxi::interpret_with_stdout(code).unwrap();
      (r.result, r.warnings)
    };
    assert_eq!(
      run("2 I < 1"),
      (
        "2*I < 1".to_string(),
        vec!["Less::nord: Invalid comparison with 2 I attempted.".to_string()]
      )
    );
    assert_eq!(
      run("1. I <= 2"),
      (
        "0. + 1.*I <= 2".to_string(),
        vec![
          "LessEqual::nord: Invalid comparison with 0. + 1. I attempted."
            .to_string()
        ]
      )
    );
    assert_eq!(
      run("Sqrt[-2] > 0").1,
      vec!["Greater::nord: Invalid comparison with I Sqrt[2] attempted."]
    );
    // The held prefix is dropped and the remainder is evaluated again.
    let (result, w) = run("1 < 2 < 1 + I");
    assert_eq!(result, "2 < 1 + I");
    assert_eq!(w.len(), 4, "{w:?}");
    // A contradiction is reported as well.
    let (result, w) = run("1 < I < 0");
    assert_eq!(result, "False");
    assert_eq!(w.len(), 4, "{w:?}");
    // A symbolic partner makes no difference.
    let (result, w) = run("x < I");
    assert_eq!(result, "x < I");
    assert_eq!(w.len(), 1, "{w:?}");
    let (result, w) = run("I < x < 2");
    assert_eq!(result, "I < x < 2");
    assert_eq!(w.len(), 4, "{w:?}");
  }

  // A string term sorts after the numbers and before every symbolic term.
  #[test]
  fn strings_in_a_sum() {
    assert_eq!(
      interpret(
        "{\"s\" + x, x + \"s\", \"s\" + 2 x, f[x] + \"s\", 1 + \"s\", \"b\" + x + \"a\" + 1}"
      )
      .unwrap(),
      "{s + x, s + x, s + 2*x, s + f[x], 1 + s, 1 + a + b + x}"
    );
  }

  // A power of a string orders by its base, and a string base comes before
  // every symbol: `"c"^n + n`, `1/"c" + n`, `("c"^(-1))^n + n`.
  #[test]
  fn string_powers_in_a_sum() {
    assert_eq!(
      interpret(
        "ToString[FullForm[{n + \"c\"^n, n + \"c\"^2, n + 1/\"c\", \
         n + (1/\"c\")^n, x^3 + 2 \"c\"^n}]]"
      )
      .unwrap(),
      "List[Plus[Power[\"c\", n], n], Plus[Power[\"c\", 2], n], \
       Plus[Power[\"c\", -1], n], Plus[Power[Power[\"c\", -1], n], n], \
       Plus[Times[2, Power[\"c\", n]], Power[x, 3]]]"
    );
  }

  // A power of a power orders by its base, itself a power: `(a^2)^n + n`,
  // `(1/a)^n + b`, but `a + (1/b)^n`.
  #[test]
  fn powers_of_powers_in_a_sum() {
    assert_eq!(
      interpret(
        "ToString[FullForm[{n + (a^2)^n, b + (a^-1)^n, a + (b^-1)^n, \
         y + Sqrt[x^2], x + Sqrt[x^2]}]]"
      )
      .unwrap(),
      "List[Plus[Power[Power[a, 2], n], n], Plus[Power[Power[a, -1], n], b], \
       Plus[a, Power[Power[b, -1], n]], \
       Plus[Power[Power[x, 2], Rational[1, 2]], y], \
       Plus[x, Power[Power[x, 2], Rational[1, 2]]]]"
    );
  }

  // The real arguments still reduce to their extreme one beside a non-real
  // number, and the smaller call is evaluated (and reported) again.
  #[test]
  fn max_reduces_reals_beside_non_real_numbers() {
    for (code, result, count) in [
      ("Max[I, 1]", "Max[I, 1]", 1),
      ("Max[I, 1, 2]", "Max[I, 2]", 2),
      ("Max[I, x, 1]", "Max[I, 1, x]", 1),
      ("Max[ComplexInfinity, 1, 2]", "Max[2, ComplexInfinity]", 2),
      ("Min[Sqrt[-2], 1, 2]", "Min[1, I*Sqrt[2]]", 2),
      ("Min[I, 2 I, x, 1, 2]", "Min[I, 2*I, 1, 2, x]", 1),
    ] {
      let r = woxi::interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, result, "{code}");
      assert_eq!(r.warnings.len(), count, "{code}: {:?}", r.warnings);
    }
  }

  // Max names each non-real argument in canonical order, Min in reverse;
  // Min over plain arguments without ComplexInfinity names the whole call.
  #[test]
  fn min_max_nord_naming_and_order() {
    let warnings =
      |code: &str| woxi::interpret_with_stdout(code).unwrap().warnings;
    assert_eq!(
      warnings("Max[2 I, I, 1]"),
      vec![
        "Max::nord: Invalid comparison with I attempted.",
        "Max::nord: Invalid comparison with 2 I attempted."
      ]
    );
    assert_eq!(
      warnings("Min[ComplexInfinity, 2 I, x]"),
      vec![
        "Min::nord: Invalid comparison with ComplexInfinity attempted.",
        "Min::nord: Invalid comparison with 2 I attempted."
      ]
    );
    let r = woxi::interpret_with_stdout("Min[2, 1 + I, x]").unwrap();
    assert_eq!(r.result, "Min[1 + I, 2, x]");
    assert_eq!(
      r.warnings,
      vec!["Min::nord: Invalid comparison with Min[1 + I, 2, x] attempted."]
    );
  }

  // Numeric complex constants compare by real and imaginary part; a symbol
  // anywhere keeps the comparison open.
  #[test]
  fn complex_constant_equality() {
    assert_eq!(interpret("1 + I == 0").unwrap(), "False");
    assert_eq!(interpret("-6/17 - 24 I/17 == 0").unwrap(), "False");
    assert_eq!(interpret("Sqrt[2] + I == 0").unwrap(), "False");
    assert_eq!(interpret("1 + I == 1 - I").unwrap(), "False");
    assert_eq!(interpret("1.5 + I == 2").unwrap(), "False");
    assert_eq!(interpret("1 + I != 0").unwrap(), "True");
    assert_eq!(interpret("1 + I == 1 + I").unwrap(), "True");
    assert_eq!(interpret("1/2 + I == 0.5 + I").unwrap(), "True");
    assert_eq!(interpret("If[1 + I == 0, a, b]").unwrap(), "b");
    assert_eq!(interpret("x + I == 0").unwrap(), "I + x == 0");
  }

  // Exact complex numbers compare by their exact difference, not by machine
  // values that carry the rounding of the terms canceling in them: the
  // square of `(3*10^8 - I Sqrt[10])/10^9 - 3/10` is `-1/10^17`, though its
  // machine value has an imaginary part of `-3.5*^-25`.
  #[test]
  fn exact_complex_equality_ignores_machine_rounding() {
    assert_eq!(
      interpret("((300000000 - I Sqrt[10])/1000000000 - 3/10)^2 == -1/10^17")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("((300000000 - I Sqrt[10])/1000000000 - 3/10)^2 != -1/10^17")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("(1 + Sqrt[2] I)^2 == -1 + 2 Sqrt[2] I").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("(1 + Sqrt[2] I)^2 == -1 + 2 Sqrt[2] I + 10^-20").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("(1 + Sqrt[2] I)^2 != -1 + 2 Sqrt[2] I + 10^-20").unwrap(),
      "True"
    );
  }

  // Equal/Unequal between two complex infinities is indeterminate and
  // stays unevaluated without a message; against a number it decides.
  #[test]
  fn complex_infinity_equality() {
    assert_eq!(
      interpret("ComplexInfinity == ComplexInfinity").unwrap(),
      "ComplexInfinity == ComplexInfinity"
    );
    assert_eq!(
      interpret("ComplexInfinity != ComplexInfinity").unwrap(),
      "ComplexInfinity != ComplexInfinity"
    );
    assert_eq!(interpret("1 == ComplexInfinity").unwrap(), "False");
    assert_eq!(interpret("1 != ComplexInfinity").unwrap(), "True");
    // SameQ stays structural
    assert_eq!(
      interpret("ComplexInfinity === ComplexInfinity").unwrap(),
      "True"
    );
  }

  #[test]
  fn less_than_infinity() {
    assert_eq!(interpret("5 < Infinity").unwrap(), "True");
    assert_eq!(interpret("0 < Infinity").unwrap(), "True");
    assert_eq!(interpret("-100 < Infinity").unwrap(), "True");
    assert_eq!(interpret("Infinity < 5").unwrap(), "False");
    assert_eq!(interpret("Infinity < Infinity").unwrap(), "False");
    assert_eq!(interpret("-Infinity < Infinity").unwrap(), "True");
    assert_eq!(interpret("-Infinity < 0").unwrap(), "True");
  }

  #[test]
  fn greater_than_infinity() {
    assert_eq!(interpret("Infinity > 5").unwrap(), "True");
    assert_eq!(interpret("Infinity > 0").unwrap(), "True");
    assert_eq!(interpret("Greater[Infinity, -100]").unwrap(), "True");
    assert_eq!(interpret("5 > Infinity").unwrap(), "False");
    assert_eq!(interpret("Infinity > Infinity").unwrap(), "False");
    assert_eq!(interpret("Greater[Infinity, -Infinity]").unwrap(), "True");
    assert_eq!(interpret("Greater[0, -Infinity]").unwrap(), "True");
  }

  #[test]
  fn less_equal_infinity() {
    assert_eq!(interpret("5 <= Infinity").unwrap(), "True");
    assert_eq!(interpret("Infinity <= Infinity").unwrap(), "True");
    assert_eq!(interpret("Infinity <= 5").unwrap(), "False");
    assert_eq!(interpret("-Infinity <= Infinity").unwrap(), "True");
    assert_eq!(
      interpret("LessEqual[-Infinity, -Infinity]").unwrap(),
      "True"
    );
  }

  #[test]
  fn greater_equal_infinity() {
    assert_eq!(interpret("Infinity >= 5").unwrap(), "True");
    assert_eq!(interpret("Infinity >= Infinity").unwrap(), "True");
    assert_eq!(interpret("5 >= Infinity").unwrap(), "False");
    assert_eq!(
      interpret("GreaterEqual[Infinity, -Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("GreaterEqual[-Infinity, -Infinity]").unwrap(),
      "True"
    );
  }

  #[test]
  fn infinity_in_if_condition() {
    clear_state();
    assert_eq!(
      interpret("If[5 < Infinity, \"yes\", \"no\"]").unwrap(),
      "yes"
    );
    assert_eq!(
      interpret("If[Infinity < 5, \"yes\", \"no\"]").unwrap(),
      "no"
    );
  }

  // Equal/Unequal with infinities (wolframscript-verified; found by the
  // differential fuzzer, seed 60707261): an infinity never equals a
  // finite numeric quantity; two explicit directions compare by
  // direction; ComplexInfinity vs any infinity is indeterminate.
  #[test]
  fn infinity_equality_vs_finite_numerics() {
    assert_eq!(interpret("ComplexInfinity == -1/2").unwrap(), "False");
    assert_eq!(interpret("ComplexInfinity != -1/2").unwrap(), "True");
    assert_eq!(interpret("ComplexInfinity == Pi").unwrap(), "False");
    assert_eq!(interpret("DirectedInfinity[I] == 3").unwrap(), "False");
    assert_eq!(interpret("DirectedInfinity[I] != 3").unwrap(), "True");
    assert_eq!(interpret("Equal[Infinity, 2 + 3 I]").unwrap(), "False");
    // The functional forms behave identically (fuzzer shape).
    assert_eq!(
      interpret("Equal[Divide[1, 0], Divide[-4, 8]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn directed_infinity_equality_by_direction() {
    assert_eq!(
      interpret("Equal[DirectedInfinity[I], DirectedInfinity[I]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Equal[DirectedInfinity[I], DirectedInfinity[-I]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Equal[DirectedInfinity[I], Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Equal[DirectedInfinity[1], Infinity]").unwrap(),
      "True"
    );
    assert_eq!(interpret("Equal[-Infinity, Infinity]").unwrap(), "False");
    assert_eq!(interpret("Equal[Infinity, Infinity]").unwrap(), "True");
  }

  #[test]
  fn complex_infinity_vs_infinity_indeterminate() {
    assert_eq!(
      interpret("ComplexInfinity == Infinity").unwrap(),
      "ComplexInfinity == Infinity"
    );
    assert_eq!(
      interpret("ComplexInfinity != Infinity").unwrap(),
      "ComplexInfinity != Infinity"
    );
    assert_eq!(
      interpret("Unequal[ComplexInfinity, ComplexInfinity]").unwrap(),
      "ComplexInfinity != ComplexInfinity"
    );
    // Machine reals within tolerance are Equal, so Unequal is False.
    assert_eq!(interpret("0.1 + 0.2 != 0.3").unwrap(), "False");
    assert_eq!(interpret("Unequal[0.1 + 0.2, 0.3]").unwrap(), "False");
    assert_eq!(interpret("Unequal[1, 2., 3]").unwrap(), "True");
    assert_eq!(interpret("Unequal[1, 2, 1.]").unwrap(), "False");
    // Symbolic operands stay unevaluated too.
    assert_eq!(
      interpret("ComplexInfinity == x").unwrap(),
      "ComplexInfinity == x"
    );
  }
}

mod length_atoms {
  use super::*;

  #[test]
  fn rational_length_zero() {
    assert_eq!(interpret("Length[1/3]").unwrap(), "0");
  }

  #[test]
  fn integer_length_zero() {
    assert_eq!(interpret("Length[42]").unwrap(), "0");
  }
}

mod complement_tests {
  use super::*;

  #[test]
  fn complement_with_function_head() {
    assert_eq!(
      interpret("Complement[f[z, y, x, w], f[x], f[x, z]]").unwrap(),
      "f[w, y]"
    );
  }
}

mod negative_symbolic {
  use super::*;

  #[test]
  fn negative_symbolic_stays_unevaluated() {
    clear_state();
    assert_eq!(interpret("Negative[a + b]").unwrap(), "Negative[a + b]");
  }

  #[test]
  fn negative_known_value() {
    assert_eq!(interpret("Negative[-5]").unwrap(), "True");
  }
}

mod n_beyond_machine_range {
  use super::*;

  // Exact parts too large for a machine number no longer turn the value
  // into Infinity (TheFuhrmannCircle: NSolve's exact re-solve).
  #[test]
  fn overflowing_parts_of_a_machine_sized_value() {
    assert_eq!(
      interpret("N[(10^230 + 10^70 Sqrt[10^320])/10^229]").unwrap(),
      "20."
    );
    assert_eq!(
      interpret("N[10^400]").unwrap(),
      "1.`15.954589770191005*^400"
    );
    assert_eq!(
      interpret(
        "Length[NSolve[{-2.789999999999999 (7.062291470709586 - qx) + \
         11.86 (1.7656866107318427 - qy) == 0, 3.0380178905140145 - \
         Sqrt[(qx - 4.105000000000002)^2 + (qy - 1.069999999999993)^2] == 0}, \
         {qx, qy}] /. Infinity -> Nothing]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(
      interpret(
        "Max[Abs[{qx, qy} /. NSolve[{-2.789999999999999 (7.062291470709586 - qx) + \
         11.86 (1.7656866107318427 - qy) == 0, 3.0380178905140145 - \
         Sqrt[(qx - 4.105000000000002)^2 + (qy - 1.069999999999993)^2] == 0}, \
         {qx, qy}]]] < 8"
      )
      .unwrap(),
      "True"
    );
  }
}

mod n_constants {
  use super::*;

  #[test]
  fn euler_gamma() {
    let r = interpret("N[EulerGamma]").unwrap();
    assert!(r.starts_with("0.577215"), "got: {r}");
  }

  #[test]
  fn golden_ratio() {
    let r = interpret("N[GoldenRatio]").unwrap();
    assert!(r.starts_with("1.61803"), "got: {r}");
  }

  #[test]
  fn catalan() {
    let r = interpret("N[Catalan]").unwrap();
    assert!(r.starts_with("0.91596"), "got: {r}");
  }

  #[test]
  fn glaisher() {
    let r = interpret("N[Glaisher]").unwrap();
    assert!(r.starts_with("1.28242"), "got: {r}");
  }

  #[test]
  fn khinchin() {
    let r = interpret("N[Khinchin]").unwrap();
    assert!(r.starts_with("2.68545"), "got: {r}");
  }

  #[test]
  fn machine_precision() {
    let r = interpret("N[MachinePrecision]").unwrap();
    assert!(r.starts_with("15.9545"), "got: {r}");
  }

  #[test]
  fn machine_precision_exact() {
    // Full double-precision value matches wolframscript exactly.
    assert_eq!(
      interpret("N[MachinePrecision]").unwrap(),
      "15.954589770191003"
    );
  }
}

mod symbol_function {
  use super::*;

  #[test]
  fn symbol_creates_identifier() {
    clear_state();
    assert_eq!(interpret("Symbol[\"x\"] + Symbol[\"x\"]").unwrap(), "2*x");
  }

  #[test]
  fn symbol_name() {
    clear_state();
    assert_eq!(interpret("SymbolName[x]").unwrap(), "x");
  }

  // Built-in constants are symbols too; anything else is rejected with
  // SymbolName::sym (#3779).
  #[test]
  fn symbol_name_of_constants_and_non_symbols() {
    for (code, expected) in [
      ("SymbolName[E]", "E"),
      ("SymbolName[Pi]", "Pi"),
      ("SymbolName[Degree]", "Degree"),
      ("SymbolName[a`b`c]", "c"),
      ("SymbolName[f[x]]", "SymbolName[f[x]]"),
      ("SymbolName[Infinity]", "SymbolName[Infinity]"),
      ("SymbolName[3]", "SymbolName[3]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
    let result = interpret_with_stdout("SymbolName[f[x]]").unwrap();
    assert_eq!(
      result.warnings,
      vec![
        "SymbolName::sym: Argument f[x] at position 1 is expected to be a \
         symbol."
      ]
    );
  }
}

mod composition_flatten {
  use super::*;

  #[test]
  fn flatten_rule_is_unchanged() {
    assert_eq!(interpret("Flatten[a -> b]").unwrap(), "a -> b");
    assert_eq!(
      interpret("Flatten[Distribute[x -> y, List]]").unwrap(),
      "{x -> y}"
    );
  }

  #[test]
  fn flatten_nested() {
    clear_state();
    assert_eq!(
      interpret("Composition[f, Composition[g, h]]").unwrap(),
      "f @* g @* h"
    );
  }

  // Composition binds tighter than prefix application: `f @* g @ x` parses as
  // `(f @* g) @ x`, i.e. f[g[x]].
  #[test]
  fn binds_tighter_than_apply() {
    clear_state();
    assert_eq!(interpret("f @* g @ x").unwrap(), "f[g[x]]");
    assert_eq!(
      interpret("Identity @* Reverse @ {1, 2, 3}").unwrap(),
      "{3, 2, 1}"
    );
    assert_eq!(
      interpret("Reverse @* Sort @ {3, 1, 2}").unwrap(),
      "{3, 2, 1}"
    );
    assert_eq!(interpret("Length @* Reverse @ {1, 2, 3, 4}").unwrap(), "4");
  }
}

mod rotate_nonlist {
  use super::*;

  #[test]
  fn rotate_right_function_head() {
    clear_state();
    assert_eq!(
      interpret("RotateRight[x[a, b, c], 2]").unwrap(),
      "x[b, c, a]"
    );
  }

  #[test]
  fn rotate_left_function_head() {
    clear_state();
    assert_eq!(
      interpret("RotateLeft[x[a, b, c], 1]").unwrap(),
      "x[b, c, a]"
    );
  }
}

mod exp_function {
  use super::*;

  #[test]
  fn exp_zero() {
    assert_eq!(interpret("Exp[0]").unwrap(), "1");
  }

  #[test]
  fn exp_one() {
    assert_eq!(interpret("Exp[1]").unwrap(), "E");
  }

  #[test]
  fn exp_integer() {
    assert_eq!(interpret("Exp[2]").unwrap(), "E^2");
  }

  #[test]
  fn exp_negative_integer() {
    assert_eq!(interpret("Exp[-1]").unwrap(), "E^(-1)");
  }

  #[test]
  fn exp_symbol() {
    assert_eq!(interpret("Exp[x]").unwrap(), "E^x");
  }

  #[test]
  fn exp_sum() {
    assert_eq!(interpret("Exp[y + z]").unwrap(), "E^(y + z)");
  }

  #[test]
  fn exp_real() {
    assert_eq!(interpret("Exp[1.0]").unwrap(), "2.718281828459045");
  }
}

mod power_of_power {
  use super::*;

  #[test]
  fn power_of_power_both_positive_integers() {
    assert_eq!(interpret("(y^2)^3").unwrap(), "y^6");
  }

  #[test]
  fn power_of_power_negative_outer() {
    assert_eq!(interpret("(x^3)^(-2)").unwrap(), "x^(-6)");
  }

  #[test]
  fn power_of_power_negative_inner() {
    assert_eq!(interpret("(x^(-1))^3").unwrap(), "x^(-3)");
  }

  #[test]
  fn power_of_power_both_negative() {
    assert_eq!(interpret("(x^(-2))^(-3)").unwrap(), "x^6");
  }

  #[test]
  fn power_of_power_outer_zero() {
    assert_eq!(interpret("(x^2)^0").unwrap(), "1");
  }

  #[test]
  fn power_of_power_outer_one() {
    assert_eq!(interpret("(x^2)^1").unwrap(), "x^2");
  }

  #[test]
  fn power_of_power_numeric_base() {
    assert_eq!(interpret("(2^3)^2").unwrap(), "64");
  }

  #[test]
  fn power_of_rational_raised_to_real() {
    // (a^(1/2))^3. → a^1.5 — real outer exponent combines with numeric inner.
    assert_eq!(interpret("(a^(1/2))^3.").unwrap(), "a^1.5");
  }

  #[test]
  fn power_of_real_raised_to_real() {
    // (a^0.3)^3. → a^0.9 (float imprecision expected, matches wolframscript).
    assert_eq!(interpret("(a^(.3))^3.").unwrap(), "a^0.8999999999999999");
  }

  #[test]
  fn power_of_integer_raised_to_real() {
    // (a^2)^3. stays unevaluated: Wolfram only combines exponents through a
    // Real outer when the inner exponent satisfies |p| < 1 (branch safety).
    assert_eq!(interpret("(a^2)^3.").unwrap(), "(a^2)^3.");
  }

  // The same |inner| < 1 branch-safety rule governs an exact fractional outer
  // exponent, so Sqrt[Sqrt[z]] folds to z^(1/4) but Sqrt[z^2] does not fold.
  #[test]
  fn fractional_outer_exponent_combines_below_one() {
    assert_eq!(interpret("Sqrt[Sqrt[z]]").unwrap(), "z^(1/4)");
    assert_eq!(interpret("(z^(1/2))^(1/2)").unwrap(), "z^(1/4)");
    assert_eq!(interpret("(z^(1/3))^(1/2)").unwrap(), "z^(1/6)");
    assert_eq!(interpret("(z^(3/4))^(1/2)").unwrap(), "z^(3/8)");
    assert_eq!(interpret("(z^(-1/2))^(1/2)").unwrap(), "z^(-1/4)");
    assert_eq!(interpret("(z^(1/2))^(-1/2)").unwrap(), "z^(-1/4)");
    assert_eq!(interpret("Sqrt[Sqrt[a + b]]").unwrap(), "(a + b)^(1/4)");
    assert_eq!(interpret("Sqrt[Sqrt[2]]").unwrap(), "2^(1/4)");
    // |inner| >= 1 keeps the nesting.
    assert_eq!(interpret("(z^2)^(1/2)").unwrap(), "Sqrt[z^2]");
    assert_eq!(interpret("(z^(-1))^(1/2)").unwrap(), "Sqrt[z^(-1)]");
    assert_eq!(interpret("(z^(5/4))^(1/2)").unwrap(), "Sqrt[z^(5/4)]");
  }
}

mod power_combining {
  use super::*;

  // A power of an integer base with a non-real exponent absorbs the part of
  // a rational coefficient made of the base's primes.
  #[test]
  fn coefficient_absorbed_into_symbolic_power() {
    assert_eq!(interpret("2^x/12").unwrap(), "2^(-2 + x)/3");
    assert_eq!(interpret("12 2^x").unwrap(), "3*2^(2 + x)");
    assert_eq!(interpret("2^(x + 1)/8").unwrap(), "2^(-2 + x)");
    assert_eq!(interpret("-2 2^x").unwrap(), "-2^(1 + x)");
    assert_eq!(interpret("a 2^x/2").unwrap(), "2^(-1 + x)*a");
    assert_eq!(interpret("2^x/2 + 1").unwrap(), "1 + 2^(-1 + x)");
    // Constant and complex exponents are not real numbers either.
    assert_eq!(interpret("2 2^Pi").unwrap(), "2^(1 + Pi)");
    assert_eq!(interpret("4 2^I").unwrap(), "2^(2 + I)");
    assert_eq!(interpret("2 2^(1/3 + I)").unwrap(), "2^(4/3 + I)");
  }

  #[test]
  fn coefficient_absorption_leaves_coprime_and_real_cases() {
    assert_eq!(interpret("3 2^x").unwrap(), "3*2^x");
    assert_eq!(interpret("2 x^y").unwrap(), "2*x^y");
    assert_eq!(interpret("2.0 2^x").unwrap(), "2.*2^x");
    // A real exponent keeps its own canonical form.
    assert_eq!(interpret("4 Sqrt[2]").unwrap(), "4*Sqrt[2]");
    assert_eq!(interpret("2^x/Sqrt[2]").unwrap(), "2^(-1/2 + x)");
  }

  #[test]
  fn coefficient_absorption_splits_composite_bases() {
    // The part of the base the coefficient shares no prime with splits off.
    assert_eq!(interpret("6^x/4").unwrap(), "2^(-2 + x)*3^x");
    assert_eq!(interpret("2 30^x").unwrap(), "2^(1 + x)*15^x");
    assert_eq!(interpret("6 30^x").unwrap(), "5^x*6^(1 + x)");
    assert_eq!(interpret("30^x/10").unwrap(), "3^x*10^(-1 + x)");
    assert_eq!(interpret("4 12^x").unwrap(), "3^x*4^(1 + x)");
    assert_eq!(interpret("18 6^x").unwrap(), "2^(1 + x)*3^(2 + x)");
    // A perfect power is rewritten over its root.
    assert_eq!(interpret("16 4^x").unwrap(), "4^(2 + x)");
    assert_eq!(interpret("2 4^x").unwrap(), "2^(1 + 2*x)");
    assert_eq!(interpret("8 4^x").unwrap(), "2^(3 + 2*x)");
    assert_eq!(interpret("12^x/8").unwrap(), "2^(-3 + 2*x)*3^x");
    assert_eq!(interpret("6 36^x").unwrap(), "6^(1 + 2*x)");
    assert_eq!(interpret("2 36^x").unwrap(), "2^(1 + 2*x)*9^x");
    // Otherwise the base splits into its prime-power parts.
    assert_eq!(interpret("6 72^x").unwrap(), "2^(1 + 3*x)*3^(1 + 2*x)");
    assert_eq!(interpret("2/3 6^x").unwrap(), "2^(1 + x)*3^(-1 + x)");
  }

  #[test]
  fn coefficient_absorption_negative_bases() {
    // The sign stays with the unshared part of the base, or becomes (-1)^x.
    assert_eq!(interpret("2 (-2)^x").unwrap(), "(-1)^x*2^(1 + x)");
    assert_eq!(interpret("-8 (-2)^x").unwrap(), "-((-1)^x*2^(3 + x))");
    assert_eq!(interpret("2 (-30)^x").unwrap(), "(-15)^x*2^(1 + x)");
    assert_eq!(interpret("4 (-4)^x").unwrap(), "(-1)^x*4^(1 + x)");
    assert_eq!(interpret("2 (-36)^x").unwrap(), "(-9)^x*2^(1 + 2*x)");
    assert_eq!(interpret("3 (-2)^x").unwrap(), "3*(-2)^x");
    // A coefficient equal to the base is one more factor of it.
    assert_eq!(interpret("-2 (-2)^x").unwrap(), "(-2)^(1 + x)");
    assert_eq!(interpret("-4 (-4)^x").unwrap(), "(-4)^(1 + x)");
  }

  #[test]
  fn fraction_below_one_flips_to_drop_exponent_minus() {
    assert_eq!(interpret("(2/3)^(-x)").unwrap(), "(3/2)^x");
    assert_eq!(interpret("(2/3)^(-a b)").unwrap(), "(3/2)^(a*b)");
    assert_eq!(interpret("1/(2/3)^x").unwrap(), "(3/2)^x");
    assert_eq!(interpret("(3/2)^(-x)").unwrap(), "(3/2)^(-x)");
    assert_eq!(interpret("(2/3)^(-2 x)").unwrap(), "(2/3)^(-2*x)");
    assert_eq!(interpret("(2/3)^(1 - x)").unwrap(), "(2/3)^(1 - x)");
    assert_eq!(interpret("(-2/3)^(-x)").unwrap(), "(-2/3)^(-x)");
  }

  #[test]
  fn coefficient_absorption_big_integers() {
    assert_eq!(interpret("2^(10 x) 2^100").unwrap(), "2^(100 + 10*x)");
    assert_eq!(interpret("2^200 2^x").unwrap(), "2^(200 + x)");
    assert_eq!(interpret("-2^100 (-2)^x").unwrap(), "-((-1)^x*2^(100 + x))");
  }

  #[test]
  fn coefficient_absorption_merges_with_same_base_powers() {
    assert_eq!(interpret("12 2^x 3^y").unwrap(), "2^(2 + x)*3^(1 + y)");
    assert_eq!(interpret("2 6^x 3^y").unwrap(), "2^(1 + x)*3^(x + y)");
    assert_eq!(interpret("2 2^x 2^y").unwrap(), "2^(1 + x + y)");
  }

  #[test]
  fn same_base_add_exponents() {
    assert_eq!(interpret("x^2 * x^3").unwrap(), "x^5");
  }

  #[test]
  fn bare_times_bare() {
    assert_eq!(interpret("x * x").unwrap(), "x^2");
  }

  #[test]
  fn bare_times_power() {
    assert_eq!(interpret("x * x^2").unwrap(), "x^3");
  }

  #[test]
  fn negative_exponent_combining() {
    assert_eq!(interpret("x^(-1) * x^2").unwrap(), "x");
  }

  #[test]
  fn exponents_cancel_to_zero() {
    assert_eq!(interpret("x^3 * x^(-3)").unwrap(), "1");
  }

  #[test]
  fn three_factors_same_base() {
    assert_eq!(interpret("x * x^2 * x^3").unwrap(), "x^6");
  }

  #[test]
  fn different_bases_no_combining() {
    assert_eq!(interpret("x^2 * y^3").unwrap(), "x^2*y^3");
  }

  #[test]
  fn mixed_bases_partial_combining() {
    assert_eq!(interpret("x^2 * y * x^3").unwrap(), "x^5*y");
  }

  #[test]
  fn sqrt_combining_numeric() {
    assert_eq!(interpret("Sqrt[2] * Sqrt[3]").unwrap(), "Sqrt[6]");
  }

  #[test]
  fn sqrt_same_base_gives_base() {
    assert_eq!(interpret("Sqrt[x] * Sqrt[x]").unwrap(), "x");
  }

  #[test]
  fn sqrt_display_from_power() {
    assert_eq!(interpret("6^(1/2)").unwrap(), "Sqrt[6]");
  }

  #[test]
  fn cube_root_combining_numeric() {
    assert_eq!(interpret("2^(1/3) * 3^(1/3)").unwrap(), "6^(1/3)");
  }

  #[test]
  fn sqrt_of_perfect_square_simplifies() {
    assert_eq!(interpret("Sqrt[4]").unwrap(), "2");
  }

  #[test]
  fn coefficient_times_power() {
    assert_eq!(interpret("3 * x^2 * x^3").unwrap(), "3*x^5");
  }
}

mod sqrt_negative {
  use super::*;

  // An exact sum with a negative value is I times the root of its negation;
  // a rational factor of a numeric sum stays inside the radical.
  #[test]
  fn negative_exact_sum() {
    assert_eq!(
      interpret(
        "InputForm[{Sqrt[-3 - Sqrt[17]], Sqrt[(-3 - Sqrt[17])/2], \
         Sqrt[9/16 (-15 - 2 Sqrt[70])], Sqrt[1 - Sqrt[3]], Sqrt[-1 + x]}]"
      )
      .unwrap(),
      "InputForm[{I*Sqrt[3 + Sqrt[17]], I*Sqrt[(3 + Sqrt[17])/2], \
(3*I)/4*Sqrt[15 + 2*Sqrt[70]], I*Sqrt[-1 + Sqrt[3]], Sqrt[-1 + x]}]"
    );
    assert_eq!(
      interpret(
        "InputForm[{Power[Times[1/2, 3 + Sqrt[17]], 1/3], \
         Sqrt[3/8 (1 + Sqrt[2])], (16 (2 + Sqrt[3]))^(1/3), \
         x = Sqrt[(3 + Sqrt[17])/2]; I x}]"
      )
      .unwrap(),
      "InputForm[{((3 + Sqrt[17])/2)^(1/3), Sqrt[(3*(1 + Sqrt[2]))/2]/2, \
2*(2*(2 + Sqrt[3]))^(1/3), I*Sqrt[(3 + Sqrt[17])/2]}]"
    );
  }

  #[test]
  fn sqrt_neg_1() {
    assert_eq!(interpret("Sqrt[-1]").unwrap(), "I");
  }

  #[test]
  fn sqrt_neg_4() {
    assert_eq!(interpret("Sqrt[-4]").unwrap(), "2*I");
  }

  #[test]
  fn sqrt_neg_9() {
    assert_eq!(interpret("Sqrt[-9]").unwrap(), "3*I");
  }

  #[test]
  fn sqrt_neg_2() {
    assert_eq!(interpret("Sqrt[-2]").unwrap(), "I*Sqrt[2]");
  }

  #[test]
  fn sqrt_neg_12() {
    assert_eq!(interpret("Sqrt[-12]").unwrap(), "(2*I)*Sqrt[3]");
  }

  // The square factor of a product's rational part past i128 used to be
  // computed on a truncated u64.
  #[test]
  fn sqrt_of_product_with_big_rational() {
    assert_eq!(
      interpret("Sqrt[Pi/2615113087333005558800036120]").unwrap(),
      "Sqrt[Pi/653778271833251389700009030]/2"
    );
    assert_eq!(
      interpret("Sqrt[41/2615113087333005558800036120/Pi]").unwrap(),
      "Sqrt[41/(653778271833251389700009030*Pi)]/2"
    );
    assert_eq!(
      interpret("Sqrt[10^41 x]").unwrap(),
      "100000000000000000000*Sqrt[10]*Sqrt[x]"
    );
  }

  // A big coefficient folds into a radical like a small one does.
  #[test]
  fn big_coefficient_merges_into_radical() {
    assert_eq!(
      interpret(
        "Times[8200794532637891559375/2, 1/2432902008176640000, Sqrt[41/(176726319 Pi)], x]"
      )
      .unwrap(),
      "(5*Sqrt[7245779079/Pi]*x)/524288"
    );
    assert_eq!(
      interpret("10^30 Sqrt[2/3]").unwrap(),
      "1000000000000000000000000000000*Sqrt[2/3]"
    );
  }

  // Sqrt of the square of a numeric quantity with a known sign.
  #[test]
  fn sqrt_of_square_of_numeric_quantity() {
    assert_eq!(interpret("Sqrt[Sin[Pi/24]^2]").unwrap(), "Sin[Pi/24]");
    assert_eq!(
      interpret("Norm[{-2 Sin[Pi/24], 0}]").unwrap(),
      "2*Sin[Pi/24]"
    );
    assert_eq!(interpret("Sqrt[(1 - Sqrt[2])^2]").unwrap(), "-1 + Sqrt[2]");
    assert_eq!(
      interpret("Sqrt[(1 - Sqrt[2])^4]").unwrap(),
      "(-1 + Sqrt[2])^2"
    );
    assert_eq!(interpret("Sqrt[x^2]").unwrap(), "Sqrt[x^2]");
  }

  #[test]
  fn radical_over_integer() {
    assert_eq!(interpret("Sqrt[2]/(-1)").unwrap(), "-Sqrt[2]");
    assert_eq!(interpret("Sqrt[6]/(-2)").unwrap(), "-Sqrt[3/2]");
    assert_eq!(interpret("Sqrt[6]/2").unwrap(), "Sqrt[3/2]");
    assert_eq!(interpret("Sqrt[3]/4").unwrap(), "Sqrt[3]/4");
    assert_eq!(interpret("Sqrt[15/11]/3").unwrap(), "Sqrt[5/33]");
    assert_eq!(interpret("2 Sqrt[5]/5").unwrap(), "2/Sqrt[5]");
    assert_eq!(interpret("3 Sqrt[2]/6").unwrap(), "1/Sqrt[2]");
    assert_eq!(interpret("(4 x y)/6").unwrap(), "(2*x*y)/3");
  }

  #[test]
  fn sqrt_negative_rational_and_big_integer() {
    assert_eq!(interpret("Sqrt[-4/9]").unwrap(), "(2*I)/3");
    assert_eq!(interpret("Sqrt[-2/3]").unwrap(), "I*Sqrt[2/3]");
    assert_eq!(
      interpret("Sqrt[-10^40]").unwrap(),
      "100000000000000000000*I"
    );
    assert_eq!(
      interpret("Sqrt[-10^41/3]").unwrap(),
      "(100000000000000000000*I)*Sqrt[10/3]"
    );
  }

  #[test]
  fn sqrt_equals_i() {
    assert_eq!(interpret("I == Sqrt[-1]").unwrap(), "True");
  }
}

mod sqrt_power {
  use super::*;

  #[test]
  fn perfect_root_of_large_integer() {
    // Regression: the perfect-root extraction cast the i128 base to u64 (and
    // used imprecise f64), so roots of large bases were 1 / garbage.
    // (2^90 as u64 == 0 made (2^90)^(1/3) return 1.)
    assert_eq!(interpret("(2^90)^(1/3)").unwrap(), "1073741824");
    assert_eq!(interpret("(10^30)^(1/3)").unwrap(), "10000000000");
    // BigInteger base (beyond i128).
    assert_eq!(
      interpret("(10^60)^(1/2)").unwrap(),
      "1000000000000000000000000000000"
    );
    assert_eq!(interpret("Sqrt[10^40]").unwrap(), "100000000000000000000");
    // Edge cases and non-perfect roots are unaffected.
    assert_eq!(interpret("0^(1/3)").unwrap(), "0");
    assert_eq!(interpret("1^(1/5)").unwrap(), "1");
    assert_eq!(interpret("100^(1/3)").unwrap(), "10^(2/3)");
    assert_eq!(interpret("Sqrt[12]").unwrap(), "2*Sqrt[3]");
  }

  #[test]
  fn sqrt_partial_square_factor_of_bigint() {
    // Regression: Sqrt of a large/BigInteger non-square pulled out no perfect
    // square factor (stayed Sqrt[10^41] etc.). It now extracts it, matching
    // wolframscript. This also fixes Norm of large-integer vectors.
    assert_eq!(
      interpret("Sqrt[10^41]").unwrap(),
      "100000000000000000000*Sqrt[10]"
    );
    assert_eq!(
      interpret("Sqrt[8*10^40]").unwrap(),
      "200000000000000000000*Sqrt[2]"
    );
    assert_eq!(
      interpret("Sqrt[12*10^30]").unwrap(),
      "2000000000000000*Sqrt[3]"
    );
    assert_eq!(
      interpret("Norm[{10^20, 10^20, 10^20}]").unwrap(),
      "100000000000000000000*Sqrt[3]"
    );
    // Skewness of a large-integer list is now value-correct (its central
    // moment m2^(3/2) = Sqrt[2744*10^90/729] now extracts its square factor),
    // rather than the garbage integer it used to give.
    let skew = interpret("N[Skewness[{10^15, 2*10^15, 4*10^15}]]").unwrap();
    assert!(
      skew.starts_with("0.38180177"),
      "skewness should be ~0.3818, got {skew}"
    );
  }

  #[test]
  fn times_large_integer_rational_symbolic_cancels() {
    // Regression: the >2^53 ("needs BigInt") branch of times_ast folded only
    // Integer/BigInteger factors and pushed a Rational coefficient into the
    // symbolic args, so `large_int * (1/large_int) * sym` stayed unreduced as
    // `(N*sym)/N`. It now folds the rational into a BigInt fraction and cancels.
    assert_eq!(
      interpret("Times[15000000000000000, Rational[1, 10000000000000000], x]")
        .unwrap(),
      "(3*x)/2"
    );
    assert_eq!(interpret("10^20*x/10^20").unwrap(), "x");
    assert_eq!(
      interpret("Times[10^18, Rational[2, 3], x, y]").unwrap(),
      "(2000000000000000000*x*y)/3"
    );
    // BigInt × Real coefficient still collapses to a single Real.
    assert_eq!(interpret("2.5*10^20").unwrap(), "2.5*^20");
  }

  #[test]
  fn sqrt_rational_numerator_exceeding_u64() {
    // Regression: Sqrt of a Rational whose numerator fit i128 but exceeded u64
    // truncated via `as u64`, giving a garbage radicand. The u64 fast path is
    // now guarded so such inputs take the BigInt extraction path.
    assert_eq!(
      interpret("Sqrt[7*10^30/3]").unwrap(),
      "1000000000000000*Sqrt[7/3]"
    );
    assert_eq!(
      interpret("Sqrt[7*10^40/3]").unwrap(),
      "100000000000000000000*Sqrt[7/3]"
    );
  }

  #[test]
  fn sqrt_absorb_coefficient_no_overflow_panic() {
    // Regression: the `(1/d)*Sqrt[p/q]` absorption optimization computed `d*d`
    // unchecked, panicking with "attempt to multiply with overflow" for a large
    // denominator. It now uses checked arithmetic and skips on overflow.
    assert_eq!(
      interpret("150000000000000000000*(100000000000000000000*Sqrt[7/3])^(-1)")
        .unwrap(),
      "(3*Sqrt[3/7])/2"
    );
    // Small absorption case is unchanged.
    assert_eq!(interpret("(1/3)*Sqrt[15/11]").unwrap(), "Sqrt[5/33]");
  }

  #[test]
  fn sqrt_squared() {
    assert_eq!(interpret("Sqrt[a]^2").unwrap(), "a");
  }

  #[test]
  fn sqrt_cubed() {
    assert_eq!(interpret("Sqrt[3]^2").unwrap(), "3");
  }

  #[test]
  fn sqrt_to_fourth() {
    assert_eq!(interpret("Sqrt[2]^4").unwrap(), "4");
  }

  #[test]
  fn sqrt_neg1_squared() {
    assert_eq!(interpret("Sqrt[-1]^2").unwrap(), "-1");
  }
}

mod expand_complex {
  use super::*;

  #[test]
  fn expand_conjugate_product() {
    assert_eq!(interpret("Expand[(3+I)*(3-I)]").unwrap(), "10");
  }

  #[test]
  fn expand_i_squared() {
    assert_eq!(interpret("Expand[(1+I)^2]").unwrap(), "2*I");
  }
}

mod radical_simplification {
  use super::*;

  #[test]
  fn cube_root_4() {
    assert_eq!(interpret("4^(1/3)").unwrap(), "2^(2/3)");
  }

  #[test]
  fn cube_root_8() {
    assert_eq!(interpret("8^(1/3)").unwrap(), "2");
  }

  #[test]
  fn cube_root_27() {
    assert_eq!(interpret("27^(1/3)").unwrap(), "3");
  }

  #[test]
  fn sqrt_12() {
    assert_eq!(interpret("12^(1/2)").unwrap(), "2*Sqrt[3]");
  }

  #[test]
  fn sqrt_18() {
    assert_eq!(interpret("18^(1/2)").unwrap(), "3*Sqrt[2]");
  }

  #[test]
  fn sqrt_72() {
    assert_eq!(interpret("72^(1/2)").unwrap(), "6*Sqrt[2]");
  }

  #[test]
  fn fifth_root_32() {
    assert_eq!(interpret("32^(1/5)").unwrap(), "2");
  }

  #[test]
  fn sixth_root_irreducible() {
    assert_eq!(interpret("6^(1/3)").unwrap(), "6^(1/3)");
  }
}

mod division_flattening {
  use super::*;

  #[test]
  fn nested_division_flattens() {
    assert_eq!(interpret("a/b/c").unwrap(), "a/(b*c)");
  }

  #[test]
  fn division_by_division() {
    assert_eq!(interpret("a/(b/c)").unwrap(), "(a*c)/b");
  }

  #[test]
  fn simple_symbolic_division() {
    assert_eq!(interpret("a/b").unwrap(), "a/b");
  }

  #[test]
  fn real_division_two_by_nine() {
    assert_eq!(interpret("2./9.").unwrap(), "0.2222222222222222");
  }

  #[test]
  fn division_by_one_simplifies() {
    assert_eq!(interpret("x/1").unwrap(), "x");
    assert_eq!(interpret("Log[x]/1").unwrap(), "Log[x]");
    assert_eq!(interpret("Sin[x]/1").unwrap(), "Sin[x]");
    assert_eq!(interpret("(a + b)/1").unwrap(), "a + b");
    assert_eq!(interpret("2/1").unwrap(), "2");
  }

  #[test]
  fn numeric_division_unchanged() {
    assert_eq!(interpret("2/3").unwrap(), "2/3");
  }

  #[test]
  fn reciprocal() {
    assert_eq!(interpret("1/x").unwrap(), "x^(-1)");
  }

  #[test]
  fn rational_direct_evaluation() {
    // Already simplified
    assert_eq!(interpret("Rational[4, 3]").unwrap(), "4/3");
    // GCD simplification
    assert_eq!(interpret("Rational[6, 4]").unwrap(), "3/2");
    // Integer when denom = 1
    assert_eq!(interpret("Rational[4, 2]").unwrap(), "2");
    // Zero numerator
    assert_eq!(interpret("Rational[0, 5]").unwrap(), "0");
    // Sign normalization
    assert_eq!(interpret("Rational[-3, -5]").unwrap(), "3/5");
    // Division by zero
    assert_eq!(interpret("Rational[3, 0]").unwrap(), "ComplexInfinity");
    // Identity cases
    assert_eq!(interpret("Rational[1, 1]").unwrap(), "1");
    assert_eq!(interpret("Rational[-7, 1]").unwrap(), "-7");
    // Arithmetic with direct Rational
    assert_eq!(interpret("Rational[1, 3] + Rational[1, 6]").unwrap(), "1/2");
  }

  #[test]
  fn rational_division() {
    // Rational / Rational
    assert_eq!(interpret("(1/3) / (1/4)").unwrap(), "4/3");
    // Rational / Integer
    assert_eq!(interpret("(2/3) / 5").unwrap(), "2/15");
    // Integer / Rational
    assert_eq!(interpret("5 / (2/3)").unwrap(), "15/2");
    // Simplification
    assert_eq!(interpret("(2/3) / (4/9)").unwrap(), "3/2");
  }
}

mod round_with_step {
  use super::*;

  #[test]
  fn round_real_step_gives_real() {
    assert_eq!(interpret("Round[0.04, 0.1]").unwrap(), "0.");
  }

  #[test]
  fn round_pi_real_step() {
    assert_eq!(interpret("Round[Pi, .5]").unwrap(), "3.");
  }

  #[test]
  fn round_rational_step() {
    assert_eq!(interpret("Round[2.6, 1/3]").unwrap(), "8/3");
  }

  #[test]
  fn round_symbolic_step() {
    assert_eq!(interpret("Round[10, Pi]").unwrap(), "3*Pi");
  }
}

mod round_exact_complex_algebraic {
  use super::*;

  #[test]
  fn round_exact_complex_with_surd() {
    assert_eq!(interpret("Round[(1 + I) Sqrt[2]]").unwrap(), "1 + I");
  }

  #[test]
  fn round_complex_root_sum() {
    assert_eq!(
      interpret("Round[Root[#^3 - # - 1 &, 2] + 3]").unwrap(),
      "2 - I"
    );
  }

  #[test]
  fn round_conjugate_root_sum_is_real() {
    // Closed form of the Tribonacci numbers: the exact sum of conjugate
    // algebraic terms is real, so the result is a plain integer.
    assert_eq!(
      interpret(
        "T[n_] := Round[1/(2 Sqrt[11]) (I (Root[-1 - #1 - #1^2 + #1^3 &, 3]^n \
         Root[44 + 4 #1^2 + 4 #1^4 + #1^6 &, 2] + \
         Root[-1 - #1 - #1^2 + #1^3 &, 1]^n Root[44 + 4 #1^2 + 4 #1^4 + #1^6 &, 3] + \
         Root[-1 - #1 - #1^2 + #1^3 &, 2]^n Root[44 + 4 #1^2 + 4 #1^4 + #1^6 &, 6]))]; \
         Table[T[n], {n, 0, 10}]"
      )
      .unwrap(),
      "{0, 1, 1, 2, 4, 7, 13, 24, 44, 81, 149}"
    );
  }
}

// Rounding a real whose magnitude exceeds the i128 range must produce an exact
// BigInteger (the float's exact integer value), not saturate to i128::MAX.
mod round_large_reals {
  use super::*;

  const TEN_POW_40: &str = "10000000000000000303786028427003666890752";

  #[test]
  fn round_one_arg() {
    assert_eq!(interpret("Round[10.0^40]").unwrap(), TEN_POW_40);
    assert_eq!(
      interpret("Round[-1.0*^40]").unwrap(),
      "-10000000000000000303786028427003666890752"
    );
  }

  #[test]
  fn round_integer_step() {
    assert_eq!(interpret("Round[10.0^40, 1]").unwrap(), TEN_POW_40);
    assert_eq!(interpret("Round[1.0*^40, 2]").unwrap(), TEN_POW_40);
  }

  #[test]
  fn floor_ceiling_integer_part() {
    assert_eq!(interpret("Floor[10.0^40]").unwrap(), TEN_POW_40);
    assert_eq!(interpret("Ceiling[10.0^40]").unwrap(), TEN_POW_40);
    assert_eq!(interpret("IntegerPart[10.0^40]").unwrap(), TEN_POW_40);
  }

  // Floor/Ceiling/Round/IntegerPart applied to an already-integer-valued
  // argument (one of the same four, single-arg) is idempotent and returns the
  // inner expression, matching wolframscript.
  #[test]
  fn nested_rounding_idempotent() {
    assert_eq!(interpret("Floor[Floor[x]]").unwrap(), "Floor[x]");
    assert_eq!(interpret("Ceiling[Ceiling[x]]").unwrap(), "Ceiling[x]");
    assert_eq!(interpret("Round[Round[x]]").unwrap(), "Round[x]");
    assert_eq!(
      interpret("IntegerPart[IntegerPart[x]]").unwrap(),
      "IntegerPart[x]"
    );
    assert_eq!(interpret("Floor[Ceiling[x]]").unwrap(), "Ceiling[x]");
    assert_eq!(interpret("Ceiling[Floor[x]]").unwrap(), "Floor[x]");
    assert_eq!(interpret("Round[Floor[x]]").unwrap(), "Floor[x]");
    assert_eq!(interpret("Floor[Round[x]]").unwrap(), "Round[x]");
    assert_eq!(
      interpret("Floor[IntegerPart[x]]").unwrap(),
      "IntegerPart[x]"
    );
    // The two-argument inner form is not integer-valued, so it stays nested.
    assert_eq!(
      interpret("Floor[Floor[x, 2]]").unwrap(),
      "Floor[Floor[x, 2]]"
    );
  }
}

mod logistic_sigmoid {
  use super::*;

  #[test]
  fn logistic_sigmoid_real() {
    assert_eq!(
      interpret("LogisticSigmoid[0.5]").unwrap(),
      "0.6224593312018546"
    );
  }

  #[test]
  fn logistic_sigmoid_zero() {
    assert_eq!(interpret("LogisticSigmoid[0]").unwrap(), "1/2");
  }

  // The ±Infinity limits are 1 and 0. Exact non-zero arguments (integers,
  // rationals, I, symbols) stay symbolic and are NOT numericized — only Real
  // (and inexact-complex) inputs evaluate numerically. Per wolframscript.
  #[test]
  fn logistic_sigmoid_infinity_and_exact() {
    assert_eq!(interpret("LogisticSigmoid[Infinity]").unwrap(), "1");
    assert_eq!(interpret("LogisticSigmoid[-Infinity]").unwrap(), "0");
    assert_eq!(
      interpret("LogisticSigmoid[2]").unwrap(),
      "LogisticSigmoid[2]"
    );
    assert_eq!(
      interpret("LogisticSigmoid[-2]").unwrap(),
      "LogisticSigmoid[-2]"
    );
    assert_eq!(
      interpret("LogisticSigmoid[I]").unwrap(),
      "LogisticSigmoid[I]"
    );
  }
}

mod expand_threading {
  use super::*;

  #[test]
  fn expand_over_list() {
    assert_eq!(
      interpret("Expand[{4 (x + y), 2 (x + y) -> 4 (x + y)}]").unwrap(),
      "{4*x + 4*y, 2*x + 2*y -> 4*x + 4*y}"
    );
  }

  #[test]
  fn from_digits_symbolic() {
    assert_eq!(
      interpret("FromDigits[{a, b, c}, 5]").unwrap(),
      "5*(5*a + b) + c"
    );
  }

  #[test]
  fn binomial_real() {
    let result = interpret("Binomial[10.5, 3.2]").unwrap();
    assert!(result.starts_with("165.286"));
  }

  #[test]
  fn binomial_large_result_uses_bigint() {
    // Regression: small arguments can still produce a result far beyond i128
    // (Binomial[1000, 500] has 300 digits). It must not overflow/panic.
    assert_eq!(
      interpret("IntegerLength[Binomial[1000, 500]]").unwrap(),
      "300"
    );
    assert_eq!(interpret("Binomial[50, 25]").unwrap(), "126410606437752");
    // Exact 300-digit value matching wolframscript.
    assert_eq!(
      interpret("Binomial[1000, 500]").unwrap(),
      "270288240945436569515614693625975275496152008446548287007392875\
106625428705522193898612483924502370165362606085021546104802209750\
050679917549894219699518475423665484263751733356162464079737887344\
364574161119497604571044985756287880514600994219426752366915856603\
136862602484428109296905863799821216320"
    );
  }

  #[test]
  fn multinomial_large_result_uses_bigint() {
    // Multinomial accumulates products of binomials; a large case must also
    // use BigInt rather than overflowing i128.
    assert_eq!(interpret("Multinomial[2, 3, 4]").unwrap(), "1260");
    assert_eq!(
      interpret("IntegerLength[Multinomial[100, 100, 100]]").unwrap(),
      "141"
    );
  }

  #[test]
  fn string_repeat_max_length() {
    assert_eq!(
      interpret("StringRepeat[\"abc\", 10, 7]").unwrap(),
      "abcabca"
    );
  }

  #[test]
  fn euclidean_distance_scalar() {
    assert_eq!(interpret("EuclideanDistance[-7, 5]").unwrap(), "12");
  }

  #[test]
  fn euclidean_distance_vector() {
    assert_eq!(
      interpret("EuclideanDistance[{-1, -1}, {1, 1}]").unwrap(),
      "2*Sqrt[2]"
    );
  }

  #[test]
  fn manhattan_distance_scalar() {
    assert_eq!(interpret("ManhattanDistance[-7, 5]").unwrap(), "12");
  }

  #[test]
  fn manhattan_distance_vector() {
    assert_eq!(interpret("ManhattanDistance[{1, 2}, {3, 4}]").unwrap(), "4");
  }

  #[test]
  fn chessboard_distance_scalar() {
    assert_eq!(interpret("ChessboardDistance[-7, 5]").unwrap(), "12");
  }

  #[test]
  fn chessboard_distance_vector() {
    assert_eq!(
      interpret("ChessboardDistance[{-1, -1}, {1, 1}]").unwrap(),
      "2"
    );
  }

  #[test]
  fn chessboard_distance_symbolic() {
    assert_eq!(
      interpret("ChessboardDistance[{a, b, c}, {x, y, z}]").unwrap(),
      "Max[Abs[a - x], Abs[b - y], Abs[c - z]]"
    );
  }

  #[test]
  fn bray_curtis_distance_scalar() {
    assert_eq!(interpret("BrayCurtisDistance[-7, 5]").unwrap(), "6");
  }

  #[test]
  fn bray_curtis_distance_vector() {
    assert_eq!(
      interpret("BrayCurtisDistance[{-1, -1}, {10, 10}]").unwrap(),
      "11/9"
    );
  }

  #[test]
  fn canberra_distance_scalar() {
    assert_eq!(interpret("CanberraDistance[-7, 5]").unwrap(), "1");
  }

  #[test]
  fn canberra_distance_vector() {
    assert_eq!(
      interpret("CanberraDistance[{-1, -1}, {1, 1}]").unwrap(),
      "2"
    );
  }

  #[test]
  fn warping_distance() {
    // Dynamic time warping with |a - b| local cost; result is a Real.
    assert_eq!(
      interpret("WarpingDistance[{1, 2, 3}, {1, 2, 3}]").unwrap(),
      "0."
    );
    assert_eq!(
      interpret("WarpingDistance[{1, 2, 3}, {2, 3, 4}]").unwrap(),
      "2."
    );
    // Warping stretches a value over several positions for free.
    assert_eq!(
      interpret("WarpingDistance[{0, 1, 2}, {0, 0, 1, 2}]").unwrap(),
      "0."
    );
    assert_eq!(
      interpret("WarpingDistance[{1, 2, 3, 4}, {1, 4}]").unwrap(),
      "2."
    );
  }

  #[test]
  fn warping_distance_non_numeric_warns() {
    use woxi::interpret_with_stdout;
    let r = interpret_with_stdout("WarpingDistance[{1, 2}, {x, 3}]").unwrap();
    assert_eq!(r.result, "WarpingDistance[{1, 2}, {x, 3}]");
    assert!(r.warnings[0].contains(
      "WarpingDistance::invarg: Expecting a real-valued numeric or Boolean \
       vector or matrix instead of {x, 3}."
    ));
  }

  #[test]
  fn warping_correspondence() {
    // Identical sequences align one-to-one along the diagonal.
    assert_eq!(
      interpret("WarpingCorrespondence[{1, 2, 3}, {1, 2, 3}]").unwrap(),
      "{{1, 2, 3}, {1, 2, 3}}"
    );
    // Repeated values in the second sequence map back to one source index.
    assert_eq!(
      interpret("WarpingCorrespondence[{1, 2, 3}, {1, 1, 2, 3, 3}]").unwrap(),
      "{{1, 1, 2, 3, 3}, {1, 2, 3, 4, 5}}"
    );
    assert_eq!(
      interpret("WarpingCorrespondence[{0, 1, 0}, {0, 0, 1, 1, 0}]").unwrap(),
      "{{1, 1, 2, 2, 3}, {1, 2, 3, 4, 5}}"
    );
  }

  #[test]
  fn warping_correspondence_ties_and_edges() {
    // A single value stretches over the whole other sequence.
    assert_eq!(
      interpret("WarpingCorrespondence[{5}, {1, 2, 3, 4, 5}]").unwrap(),
      "{{1, 1, 1, 1, 1}, {1, 2, 3, 4, 5}}"
    );
    // Tie-heavy constant sequences follow Wolfram's path exactly.
    assert_eq!(
      interpret("WarpingCorrespondence[{1, 1, 1, 1}, {1, 1}]").unwrap(),
      "{{1, 2, 3, 4}, {1, 1, 1, 2}}"
    );
    assert_eq!(
      interpret("WarpingCorrespondence[{10, 20, 30}, {10, 30}]").unwrap(),
      "{{1, 2, 3}, {1, 1, 2}}"
    );
    // Single element pair.
    assert_eq!(
      interpret("WarpingCorrespondence[{5}, {5}]").unwrap(),
      "{{1}, {1}}"
    );
  }

  #[test]
  fn warping_correspondence_non_numeric_warns() {
    use woxi::interpret_with_stdout;
    let r = interpret_with_stdout("WarpingCorrespondence[{1, 2}, x]").unwrap();
    assert_eq!(r.result, "WarpingCorrespondence[{1, 2}, x]");
    assert!(r.warnings[0].contains(
      "WarpingCorrespondence::invarg: Expecting a real-valued numeric or \
       Boolean vector or matrix instead of x."
    ));
  }

  #[test]
  fn string_functions_conditional_patterns() {
    // A `/;`-conditioned string pattern (`x_ /; test`) must evaluate its test
    // per candidate match. These all returned no-match before the fix.
    assert_eq!(
      interpret(
        "StringReplace[\"aAbB\", x_ /; LowerCaseQ[x] :> ToUpperCase[x]]"
      )
      .unwrap(),
      "AABB"
    );
    assert_eq!(
      interpret("StringReplace[\"aAbB\", x_ /; LowerCaseQ[x] :> \"_\"]")
        .unwrap(),
      "_A_B"
    );
    assert_eq!(
      interpret("StringCases[\"aAbB\", x_ /; LowerCaseQ[x]]").unwrap(),
      "{a, b}"
    );
    assert_eq!(
      interpret("StringCount[\"aAbB\", x_ /; LowerCaseQ[x]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("StringPosition[\"a1b2c3\", d_ /; DigitQ[d]]").unwrap(),
      "{{2, 2}, {4, 4}, {6, 6}}"
    );
    assert_eq!(
      interpret("StringSplit[\"aXbXc\", x_ /; UpperCaseQ[x]]").unwrap(),
      "{a, b, c}"
    );
    // The conditional limit form still honors the max-replacements count.
    assert_eq!(
      interpret(
        "StringReplace[\"aAbB\", x_ /; LowerCaseQ[x] :> ToUpperCase[x], 1]"
      )
      .unwrap(),
      "AAbB"
    );
  }

  #[test]
  fn string_replace_with_limit() {
    assert_eq!(
      interpret("StringReplace[\"xyxyxyyyxxxyyxy\", \"xy\" -> \"A\", 2]")
        .unwrap(),
      "AAxyyyxxxyyxy"
    );
  }

  #[test]
  fn string_replace_rule_list_with_limit() {
    assert_eq!(
      interpret("StringReplace[\"abba\", {\"a\" -> \"A\", \"b\" -> \"B\"}, 2]")
        .unwrap(),
      "ABba"
    );
  }

  #[test]
  fn string_replace_list_of_strings() {
    assert_eq!(
      interpret(
        "StringReplace[{\"xyxyxxy\", \"yxyxyxxxyyxy\"}, \"xy\" -> \"A\"]"
      )
      .unwrap(),
      "{AAxA, yAAxxAyA}"
    );
  }

  #[test]
  fn squared_euclidean_distance_scalar() {
    assert_eq!(interpret("SquaredEuclideanDistance[-7, 5]").unwrap(), "144");
  }

  #[test]
  fn squared_euclidean_distance_vector() {
    assert_eq!(
      interpret("SquaredEuclideanDistance[{-1, -1}, {1, 1}]").unwrap(),
      "8"
    );
  }

  #[test]
  fn factorial2_negative_odd() {
    assert_eq!(interpret("Factorial2[-1]").unwrap(), "1");
    assert_eq!(interpret("Factorial2[-3]").unwrap(), "-1");
    assert_eq!(interpret("Factorial2[-5]").unwrap(), "1/3");
    assert_eq!(interpret("Factorial2[-7]").unwrap(), "-1/15");
  }

  // The denominator (|n| - 2)!! exceeds i128 for n < -57, so these need
  // BigInt arithmetic. Also covers both signs of (-1)^((|n| - 1)/2).
  #[test]
  fn factorial2_negative_odd_large() {
    assert_eq!(
      interpret("Factorial2[-59]").unwrap(),
      "-1/495179769008019818390136611716089140625"
    );
    assert_eq!(
      interpret("Factorial2[-61]").unwrap(),
      "1/29215606371473169285018060091249259296875"
    );
    assert_eq!(
      interpret("Factorial2[-101]").unwrap(),
      "1/2725392139750729502980713245400918633290796330545803413734328823443106201171875"
    );
  }

  // Factorial2 should render with the `!!` suffix (not as `Factorial2[x]`),
  // matching wolframscript. Parentheses wrap Plus/Times operands so the
  // suffix binds to the whole expression.
  #[test]
  fn factorial2_renders_with_double_bang_suffix() {
    assert_eq!(interpret("Factorial2[x]").unwrap(), "x!!");
    assert_eq!(interpret("I!! + 1").unwrap(), "1 + I!!");
    assert_eq!(interpret("(a + b)!!").unwrap(), "(a + b)!!");
  }

  // Real-valued Factorial2 uses the analytic continuation
  // `x!! = 2^(x/2 + (1 - Cos[Pi x])/4) Gamma[x/2 + 1] / Pi^((1 - Cos[Pi x])/4)`
  // so non-integer inputs now evaluate numerically instead of staying symbolic.
  #[test]
  fn factorial2_real_non_integer() {
    // 3.14!! ≈ 3.3477, to 6 significant figures.
    let s = interpret("Factorial2[3.14]").unwrap();
    assert!(s.starts_with("3.347742585544"), "got {s}");
  }

  #[test]
  fn factorial2_real_integer() {
    // 3.0!! should evaluate, even if subject to 1-ULP error.
    let s = interpret("Factorial2[3.0]").unwrap();
    assert!(s.starts_with("3.0"), "got {s}");
  }

  #[test]
  fn cases_except_two_arg() {
    assert_eq!(
      interpret("Cases[{a, 0, b, 1, c, 2, 3}, Except[1, _Integer]]").unwrap(),
      "{0, 2, 3}"
    );
  }

  #[test]
  fn delete_cases_symbol() {
    assert_eq!(
      interpret("DeleteCases[{a, b, 1, c, 2, 3}, _Symbol]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn delete_cases_alternatives() {
    assert_eq!(
      interpret("DeleteCases[{a, 1, 2.5, \"string\"}, _Integer|_Real]")
        .unwrap(),
      "{a, string}"
    );
  }

  #[test]
  fn string_insert_list_positions() {
    assert_eq!(
      interpret("StringInsert[\"adac\", \"he\", {1, 5}]").unwrap(),
      "headache"
    );
  }

  #[test]
  fn string_insert_list_strings() {
    assert_eq!(
      interpret("StringInsert[{\"something\", \"sometimes\"}, \" \", 5]")
        .unwrap(),
      "{some thing, some times}"
    );
  }

  #[test]
  fn norm_symbolic_vector() {
    assert_eq!(
      interpret("Norm[{x, y, z}]").unwrap(),
      "Sqrt[Abs[x]^2 + Abs[y]^2 + Abs[z]^2]"
    );
  }

  #[test]
  fn norm_mixed_inexact_and_symbolic_vector() {
    assert_eq!(
      interpret("Norm[{-2., y - 1}]").unwrap(),
      "Sqrt[4. + Abs[-1 + y]^2]"
    );
  }

  #[test]
  fn norm_infinity_symbolic() {
    assert_eq!(
      interpret("Norm[{x, y, z}, Infinity]").unwrap(),
      "Max[Abs[x], Abs[y], Abs[z]]"
    );
  }

  #[test]
  fn norm_infinity_numeric() {
    assert_eq!(interpret("Norm[{-100, 2, 3, 4}, Infinity]").unwrap(), "100");
  }

  #[test]
  fn norm_complex_scalar() {
    assert_eq!(interpret("Norm[1 + I]").unwrap(), "Sqrt[2]");
  }

  #[test]
  fn norm_exact_real_scalar_kept_exact() {
    // Real numeric scalars give an exact Abs, not a machine float.
    assert_eq!(interpret("Norm[Pi]").unwrap(), "Pi");
    assert_eq!(interpret("Norm[-Pi]").unwrap(), "Pi");
    assert_eq!(interpret("Norm[2/3]").unwrap(), "2/3");
    assert_eq!(interpret("Norm[-2/3]").unwrap(), "2/3");
    assert_eq!(interpret("Norm[Sqrt[2]]").unwrap(), "Sqrt[2]");
  }

  #[test]
  fn norm_symbolic_scalar_unevaluated() {
    // A non-numeric scalar leaves Norm unevaluated (real-ness unknown).
    assert_eq!(interpret("Norm[x]").unwrap(), "Norm[x]");
    assert_eq!(interpret("Norm[a]").unwrap(), "Norm[a]");
    assert_eq!(interpret("Norm[a + b I]").unwrap(), "Norm[a + I*b]");
  }

  #[test]
  fn norm_numeric_complex_scalar_evaluates() {
    assert_eq!(interpret("Norm[3 + 4 I]").unwrap(), "5");
    assert_eq!(interpret("Norm[2 - 3 I]").unwrap(), "Sqrt[13]");
    assert_eq!(interpret("Norm[3 I]").unwrap(), "3");
  }

  #[test]
  fn norm_symbolic_list_with_sin() {
    // Known-real scalar elements (integers, Sin[k] for integer k, etc.)
    // should stay exact/symbolic — not collapse to a machine float.
    assert_eq!(
      interpret("myFunction[x_] := x Sin[x]; Norm[Array[myFunction, 5]]")
        .unwrap(),
      "Sqrt[Sin[1]^2 + 4*Sin[2]^2 + 9*Sin[3]^2 + 16*Sin[4]^2 + 25*Sin[5]^2]"
    );
  }

  #[test]
  fn norm_exact_integer_list() {
    assert_eq!(interpret("Norm[{1, 2, 3}]").unwrap(), "Sqrt[14]");
  }

  #[test]
  fn norm_list_with_pi() {
    assert_eq!(interpret("Norm[{1, 2, Pi}]").unwrap(), "Sqrt[5 + Pi^2]");
  }

  #[test]
  fn norm_list_with_real_is_numeric() {
    // The machine 2-norm uses Wolfram's scaled formula m*Sqrt[Sum[(x/m)^2]]
    // (m = Max[Abs]) whose rounding differs from Sqrt[Sum[x^2]] = 3.741…413
    // in the last digit.
    assert_eq!(interpret("Norm[{1.0, 2, 3}]").unwrap(), "3.741657386773941");
  }

  // The scaled machine 2-norm (differential fuzzer, seed
  // 1783515124284605000); Frobenius keeps the PLAIN sum of squares.
  #[test]
  fn norm_machine_two_norm_is_scaled() {
    assert_eq!(
      interpret("Norm[{10.9, -10.3}]").unwrap(),
      "14.996666296213968"
    );
    assert_eq!(
      interpret("Norm[{3.3, 4.4, 5.5}]").unwrap(),
      "7.778174593052023"
    );
    assert_eq!(interpret("Norm[{0.3, 0.4}]").unwrap(), "0.5");
    assert_eq!(interpret("Norm[{0., 0.}]").unwrap(), "0.");
    assert_eq!(
      interpret("Norm[{{1.5, 2.5}, {3.5, 4.5}}, \"Frobenius\"]").unwrap(),
      "6.4031242374328485"
    );
  }

  #[test]
  fn norm_vector_general_p_integer() {
    // General p-norm: (Sum Abs[x]^p)^(1/p). Numeric inputs collapse.
    assert_eq!(interpret("Norm[{3, 4}, 4]").unwrap(), "337^(1/4)");
    assert_eq!(interpret("Norm[{3, 4}, 3]").unwrap(), "91^(1/3)");
  }

  // Wolfram's machine-precision Plus fold is input-order-sensitive: every
  // numeric term (exact or real) converts to f64 individually — exact
  // terms are NOT coalesced first — and the terms combine as a balanced
  // divide-and-conquer tree (ceil split), while numerified constants
  // (Pi, E, …) fold one at a time at the very end — they never cancel
  // symbolically once a Real is present. All wolframscript-verified
  // (differential fuzzer, seeds 1783515124284605000 and
  // 1783520505113402110).
  #[test]
  fn machine_constants_fold_in_canonical_order() {
    // wolframscript-verified: the numerified constants are taken as sorted
    // (E before Pi, -3 Pi before 2 Pi, Sqrt[3] before E), whatever the
    // input order.
    for (code, expected) in [
      ("Plus[0.1, 2 Pi, E]", "9.101467135638632"),
      ("Plus[0.1, E, 2 Pi]", "9.101467135638632"),
      ("Plus[0.1, 5 Pi, 9 E]", "40.272499724080376"),
      ("Plus[0.1, Pi, -3 Sqrt[2]]", "-1.001048033529493"),
      ("Plus[0.1, 0.2, 2 Pi, -3 Pi]", "-2.8415926535897924"),
      ("Plus[-396.5, 89 Pi, 1325/46 Pi]", "-26.406726308628492"),
      ("Times[0.1, Pi, E]", "0.8539734222673567"),
      ("Times[0.1, Pi, Sqrt[2]]", "0.4442882938158367"),
      ("Times[0.1, E, Sqrt[3]]", "0.47082022361822934"),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{code}, InputForm]")).unwrap(),
        expected,
        "{code}"
      );
    }
  }

  #[test]
  fn plus_machine_fold_order() {
    // Balanced tree: 22-59 and 34+14.6 combine first, so the integers do
    // not coalesce to an exact -3 (which would give exactly 11.6).
    assert_eq!(
      interpret("Plus[22, -59, 34, 14.6]").unwrap(),
      "11.600000000000001"
    );
    // Exact terms convert to f64 individually: the 1 is absorbed into
    // 2^60 in machine precision (exact coalescing would give 1.5).
    assert_eq!(interpret("Plus[2^60, 1, -2^60, 0.5]").unwrap(), "0.");
    assert_eq!(
      interpret("Plus[-7.4, Subtract[38, Pi]]").unwrap(),
      "27.45840734641021"
    );
    assert_eq!(
      interpret("Plus[-7.4, 38, -Pi]").unwrap(),
      "27.45840734641021"
    );
    assert_eq!(
      interpret("Plus[0.1, 0.7, 0.3]").unwrap(),
      "1.0999999999999999"
    );
    assert_eq!(interpret("Plus[0.1, 0.3, 0.7]").unwrap(), "1.1");
    assert_eq!(interpret("Plus[0.3, 0.1, 0.7]").unwrap(), "1.1");
    // Exact seed when the first numeric term is exact…
    assert_eq!(
      interpret("Plus[1/3, 0.1, 0.7, 0.3]").unwrap(),
      "1.4333333333333333"
    );
    // …but exact sum folds after the reals otherwise.
    assert_eq!(
      interpret("Plus[0.1, 0.7, 1/3, 0.3]").unwrap(),
      "1.4333333333333331"
    );
    // Constants numerify at the end, one at a time (no Pi - Pi cancel).
    assert_eq!(
      interpret("Plus[0.1, 0.2, Pi, -Pi]").unwrap(),
      "0.2999999999999998"
    );
    assert_eq!(
      interpret("Plus[1.*10^16, Pi, -1.*10^16]").unwrap(),
      "3.141592653589793"
    );
  }

  #[test]
  fn total_machine_fold_order() {
    assert_eq!(
      interpret("Total[{-7/5, Pi, 16., 89, 70}]").unwrap(),
      "176.74159265358978"
    );
    assert_eq!(
      interpret("Total[{-7.4, 38, -Pi}]").unwrap(),
      "27.45840734641021"
    );
    assert_eq!(
      interpret("Total[{0.1, 0.7, 0.3}]").unwrap(),
      "1.0999999999999999"
    );
    assert_eq!(interpret("Total[{1/3, 1/3, 1/3, 0.5}]").unwrap(), "1.5");
    assert_eq!(interpret("Total[{0.5, 1/3, 1/3, 1/3}]").unwrap(), "1.5");
    // The balanced tree sums Table[0.1, 10] to exactly 1. (left-to-right
    // gives 0.9999999999999999) but leaves the half-ulp drift at 7 terms.
    assert_eq!(interpret("Total[Table[0.1, 10]]").unwrap(), "1.");
    assert_eq!(
      interpret("Total[Table[0.1, 7]]").unwrap(),
      "0.7000000000000001"
    );
    assert_eq!(
      interpret("Total[{1, 2.2, 3, 4.4, 5, 6.6}]").unwrap(),
      "22.2"
    );
    assert_eq!(
      interpret("Total[{1, 2.2, 3, 4.4, 5, 6.6, 7}]").unwrap(),
      "29.200000000000003"
    );
  }

  // Mixed numeric vectors use Total's fold followed by direct machine
  // division, rather than multiplication by a rounded reciprocal.
  #[test]
  fn mean_machine_fold_order() {
    assert_eq!(
      interpret("Mean[{22, -59, 34, 14.6}]").unwrap(),
      "2.9000000000000004"
    );
    assert_eq!(
      interpret("Mean[{0, -59, 34, 14.6}]").unwrap(),
      "-2.5999999999999996"
    );
    for (code, expected) in [
      ("Mean[{-21, -43, 0.8, 27, 62}]", "5.159999999999999"),
      ("Mean[{1, -21, 0.8, 0, 62}]", "8.559999999999999"),
      ("Mean[{1/3, 0.8, 2}]", "1.0444444444444445"),
      ("Mean[{0.8, 1/3, 2}]", "1.0444444444444445"),
      ("Mean[{1, 2.2, 3, 4.4, 5, 6.6, 7}]", "4.171428571428572"),
      (
        "Mean[{100000000000000000000, 0.8, -100000000000000000000}]",
        "0.",
      ),
      ("Mean[{1/3, 2/3, 2}]", "1"),
      ("Mean[{1., x}]", "(1. + x)/2"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // Wolfram's machine-precision Times mirrors Plus's balanced tree for
  // the Real factors, but — unlike Plus — coalesces the exact factors
  // into ONE exact product, which seeds the tree fold iff the first
  // numeric factor is exact and multiplies after the reals otherwise.
  // Numerified constants (Pi, E, …) multiply last, one at a time. All
  // wolframscript-verified (differential fuzzer, seed
  // 1783530056735545937).
  #[test]
  fn times_machine_fold_order() {
    assert_eq!(
      interpret("Times[0.1, 0.2, 0.3]").unwrap(),
      "0.006000000000000001"
    );
    assert_eq!(interpret("Times[0.3, 0.2, 0.1]").unwrap(), "0.006");
    // Balanced tree over the reals: left-to-right would give
    // 0.0005040000000000001.
    assert_eq!(
      interpret("Times[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]").unwrap(),
      "0.000504"
    );
    // Exact product seeds the fold when the first numeric factor is exact…
    assert_eq!(
      interpret("Times[3, 1/7, 0.1, 0.2, 0.3]").unwrap(),
      "0.0025714285714285713"
    );
    // …and multiplies after the reals otherwise.
    assert_eq!(
      interpret("Times[0.1, 0.2, 3, 1/7, 0.3]").unwrap(),
      "0.0025714285714285717"
    );
    assert_eq!(
      interpret("Times[1.5, 2, 3, 0.1]").unwrap(),
      "0.9000000000000001"
    );
    // Constants numerify at the end, one at a time (no Pi*Pi collapse
    // before the reals combine).
    assert_eq!(
      interpret("Times[0.1, Pi, 0.3, -Pi]").unwrap(),
      "-0.2960881320326807"
    );
    // The shrunk differential-fuzzer reproducer: exact -36 * (-6179/56)
    // coalesces exactly before the real factor multiplies in.
    assert_eq!(
      interpret(
        "Times[-36, Subtract[Subtract[Subtract[Divide[-13, 8], -56], \
         Plus[83, Divide[-16, 7]]], 84], Subtract[Divide[Divide[17, 1], \
         67], -17.5]]"
      )
      .unwrap(),
      "70521.62526652453"
    );
  }

  // The exact 2-norm squares Abs[item]: numerically negative exact
  // entries flip sign inside the square, and a one-element vector IS its
  // Abs (wolframscript-verified; differential fuzzer, seed
  // 1783520505113402110).
  #[test]
  fn norm_exact_entries_square_via_abs() {
    assert_eq!(
      interpret("Norm[{-46, -63, Plus[Plus[1, -81], Pi]}]").unwrap(),
      "Sqrt[6085 + (80 - Pi)^2]"
    );
    assert_eq!(
      interpret("Norm[{2, Pi - 4}]").unwrap(),
      "Sqrt[4 + (4 - Pi)^2]"
    );
    assert_eq!(interpret("Norm[{1 + Pi}]").unwrap(), "1 + Pi");
    assert_eq!(interpret("Norm[{Pi - 4}]").unwrap(), "4 - Pi");
    assert_eq!(interpret("Norm[{-3}]").unwrap(), "3");
    assert_eq!(interpret("Norm[{x}]").unwrap(), "Abs[x]");
  }

  #[test]
  fn norm_vector_general_p_symbolic_entries() {
    assert_eq!(
      interpret("Norm[{a, b}, 3]").unwrap(),
      "(Abs[a]^3 + Abs[b]^3)^(1/3)"
    );
  }

  #[test]
  fn norm_vector_symbolic_p() {
    assert_eq!(
      interpret("Norm[{a, b, c}, p]").unwrap(),
      "(Abs[a]^p + Abs[b]^p + Abs[c]^p)^p^(-1)"
    );
  }

  #[test]
  fn norm_vector_general_p_real() {
    assert_eq!(
      interpret("Norm[{1.0, 2.0}, 3]").unwrap(),
      "2.080083823051904"
    );
  }

  #[test]
  fn norm_matrix_spectral() {
    // Default matrix norm is the spectral norm (largest singular value).
    assert_eq!(
      interpret("Norm[{{1, 2}, {3, 4}}]").unwrap(),
      "Sqrt[15 + Sqrt[221]]"
    );
    assert_eq!(interpret("Norm[{{3, 0}, {0, 4}}]").unwrap(), "4");
  }

  // A single-row or single-column matrix: its rank-one Gram matrix gives the
  // spectral norm as a scalar, also once numbers are substituted later.
  // wolframscript writes it with conjugates, as for a complex entry.
  #[test]
  fn norm_matrix_single_row_or_column() {
    assert_eq!(
      interpret("Norm[{{a, b, c}}]").unwrap(),
      "Sqrt[a*Conjugate[a] + b*Conjugate[b] + c*Conjugate[c]]"
    );
    assert_eq!(
      interpret("Norm[{{a, b, c}}] /. {a -> 1, b -> 2, c -> 2}").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Norm[{{x}, {y}}]").unwrap(),
      "Sqrt[x*Conjugate[x] + y*Conjugate[y]]"
    );
    assert_eq!(interpret("Norm[{{1 + I, 2}}]").unwrap(), "Sqrt[6]");
    assert_eq!(interpret("Norm[{{1, 2, 2}}]").unwrap(), "3");
    assert_eq!(interpret("Norm[{{2}, {3}, {6}}]").unwrap(), "7");
  }

  // A machine matrix takes its largest singular value; the eigenvalues of
  // its rank-deficient Gram matrix carry complex round-off that Max cannot
  // compare (it used to stay as Sqrt[Max[{… + … I, …}]]).
  #[test]
  fn norm_machine_matrix_is_largest_singular_value() {
    assert_eq!(
      interpret(
        "Norm[{{-2.8580302530167856*^-7, -4.889001473662447*^-7, \
         -2.749290768377932*^-7}}]"
      )
      .unwrap(),
      "6.295178477670104*^-7"
    );
    assert_eq!(interpret("Norm[{{1.5, 2., 6.}}]").unwrap(), "6.5");
    assert_eq!(
      interpret(
        "Norm[{{-2.8580302530167856*^-7, -4.889001473662447*^-7, \
         -2.749290768377932*^-7}, {0., 0., 0.}, {0., 0., 0.}}]"
      )
      .unwrap(),
      "6.295178477670105*^-7"
    );
  }

  /// Regression: a machine matrix's 2-norm came from the Gram matrix's
  /// eigenvalues, which lose digits; it is the SVD's largest singular value.
  #[test]
  fn norm_machine_matrix_matches_singular_value_list() {
    for m in [
      "{{1., 2.}, {3., 4.}}",
      "{{2., -1., 0.}, {-1., 2., -1.}, {0., -1., 2.}}",
      "{{1.5, 0.25, 3.}, {0.5, 2., 1.}}",
    ] {
      assert_eq!(
        interpret(&format!("Norm[{m}] === First[SingularValueList[{m}]]"))
          .unwrap(),
        "True",
        "Norm[{m}]"
      );
    }
  }

  #[test]
  fn norm_matrix_one_is_max_column_sum() {
    assert_eq!(interpret("Norm[{{1, 2}, {3, 4}}, 1]").unwrap(), "6");
    assert_eq!(interpret("Norm[{{1, -2}, {-3, 4}}, 1]").unwrap(), "6");
  }

  #[test]
  fn norm_matrix_infinity_is_max_row_sum() {
    assert_eq!(interpret("Norm[{{1, 2}, {3, 4}}, Infinity]").unwrap(), "7");
  }

  #[test]
  fn norm_matrix_frobenius() {
    assert_eq!(
      interpret(r#"Norm[{{1, 2}, {3, 4}}, "Frobenius"]"#).unwrap(),
      "Sqrt[30]"
    );
  }

  #[test]
  fn string_replace_operator_form() {
    assert_eq!(
      interpret("StringReplace[\"y\" -> \"ies\"][\"city\"]").unwrap(),
      "cities"
    );
  }

  #[test]
  fn ceiling_complex() {
    assert_eq!(interpret("Ceiling[1.3 + 0.7 I]").unwrap(), "2 + I");
  }

  #[test]
  fn floor_complex() {
    assert_eq!(interpret("Floor[1.5 + 2.7 I]").unwrap(), "1 + 2*I");
  }

  #[test]
  fn integer_part_complex() {
    // IntegerPart applies componentwise, truncating toward zero, and always
    // yields integer components regardless of input exactness.
    assert_eq!(interpret("IntegerPart[2.5 + 3.5 I]").unwrap(), "2 + 3*I");
    assert_eq!(interpret("IntegerPart[-2.5 - 3.5 I]").unwrap(), "-2 - 3*I");
    assert_eq!(interpret("IntegerPart[5/2 + 7/2 I]").unwrap(), "2 + 3*I");
    assert_eq!(interpret("IntegerPart[2 + 3 I]").unwrap(), "2 + 3*I");
  }

  #[test]
  fn fractional_part_complex() {
    // Exact rational complex keeps exact rational components.
    assert_eq!(
      interpret("FractionalPart[5/2 + 3/2 I]").unwrap(),
      "1/2 + I/2"
    );
    assert_eq!(interpret("FractionalPart[2 + 3 I]").unwrap(), "0");
    // Inexact complex: forming a complex from a Real promotes both parts, so
    // an integer-valued component prints as `0.`.
    assert_eq!(
      interpret("FractionalPart[1.5 + 2.7 I]").unwrap(),
      "0.5 + 0.7000000000000002*I"
    );
    assert_eq!(
      interpret("FractionalPart[2 + 2.5 I]").unwrap(),
      "0. + 0.5*I"
    );
    assert_eq!(
      interpret("FractionalPart[1.5 + 3 I]").unwrap(),
      "0.5 + 0.*I"
    );
  }

  #[test]
  fn rounding_symbolic_complex() {
    // Floor/Ceiling/Round/IntegerPart of a complex with symbolic-real parts
    // (Pi + E I, Sqrt[2] + Sqrt[3] I) apply componentwise.
    assert_eq!(interpret("Floor[Pi + E I]").unwrap(), "3 + 2*I");
    assert_eq!(interpret("Ceiling[Pi + E I]").unwrap(), "4 + 3*I");
    assert_eq!(interpret("Round[Pi + E I]").unwrap(), "3 + 3*I");
    assert_eq!(interpret("IntegerPart[Pi + E I]").unwrap(), "3 + 2*I");
    assert_eq!(interpret("Floor[Sqrt[2] + Sqrt[3] I]").unwrap(), "1 + I");
    assert_eq!(interpret("Floor[E I]").unwrap(), "2*I");
    // Fully symbolic (unknown sign) stays unevaluated, like wolframscript.
    assert_eq!(interpret("Floor[x + y I]").unwrap(), "Floor[x + I*y]");
  }

  #[test]
  fn floor_ceiling_extract_integer_offset() {
    // wolframscript extracts an integer additive constant from Floor and
    // Ceiling: Floor[x + 3] = 3 + Floor[x].
    assert_eq!(interpret("Floor[x + 3]").unwrap(), "3 + Floor[x]");
    assert_eq!(interpret("Ceiling[x + 2]").unwrap(), "2 + Ceiling[x]");
    assert_eq!(interpret("Floor[2 x + 3]").unwrap(), "3 + Floor[2*x]");
    assert_eq!(interpret("Floor[x - 4]").unwrap(), "-4 + Floor[x]");
    assert_eq!(interpret("Floor[a + b + 5]").unwrap(), "5 + Floor[a + b]");
    assert_eq!(interpret("Ceiling[2 x + 5]").unwrap(), "5 + Ceiling[2*x]");
    // Only integer offsets are extracted: non-integer constants and the Round /
    // IntegerPart heads keep the sum inside.
    assert_eq!(interpret("Ceiling[x + 3/2]").unwrap(), "Ceiling[3/2 + x]");
    assert_eq!(interpret("Floor[3.5 + n]").unwrap(), "Floor[3.5 + n]");
    assert_eq!(interpret("Round[x + 5]").unwrap(), "Round[5 + x]");
    assert_eq!(
      interpret("IntegerPart[x + 3]").unwrap(),
      "IntegerPart[3 + x]"
    );
  }

  #[test]
  fn rounding_of_infinity() {
    // Floor/Ceiling/Round/IntegerPart leave (un)signed infinities unchanged.
    assert_eq!(interpret("Floor[Infinity]").unwrap(), "Infinity");
    assert_eq!(interpret("Ceiling[Infinity]").unwrap(), "Infinity");
    assert_eq!(interpret("Round[Infinity]").unwrap(), "Infinity");
    assert_eq!(interpret("IntegerPart[Infinity]").unwrap(), "Infinity");

    assert_eq!(interpret("Floor[-Infinity]").unwrap(), "-Infinity");
    assert_eq!(interpret("Ceiling[-Infinity]").unwrap(), "-Infinity");
    assert_eq!(interpret("Round[-Infinity]").unwrap(), "-Infinity");
    assert_eq!(interpret("IntegerPart[-Infinity]").unwrap(), "-Infinity");

    assert_eq!(
      interpret("Floor[ComplexInfinity]").unwrap(),
      "ComplexInfinity"
    );
    assert_eq!(
      interpret("Round[ComplexInfinity]").unwrap(),
      "ComplexInfinity"
    );
    assert_eq!(
      interpret("IntegerPart[ComplexInfinity]").unwrap(),
      "ComplexInfinity"
    );
  }

  #[test]
  fn rounding_of_infinity_two_arg() {
    // The two-argument forms also pass the infinity through.
    assert_eq!(interpret("Floor[Infinity, 2]").unwrap(), "Infinity");
    assert_eq!(interpret("Ceiling[-Infinity, 2]").unwrap(), "-Infinity");
    assert_eq!(interpret("Round[Infinity, 5]").unwrap(), "Infinity");
  }

  #[test]
  fn floor_ceiling_symbolic_exact_step() {
    // An exact symbolic step yields an exact multiple of the step.
    assert_eq!(interpret("Floor[3 Pi/5, Pi/2]").unwrap(), "Pi/2");
    assert_eq!(interpret("Ceiling[E, Pi/4]").unwrap(), "Pi");
    assert_eq!(interpret("Floor[Sqrt[8], Sqrt[2]]").unwrap(), "2*Sqrt[2]");
    assert_eq!(interpret("Floor[-Pi, Pi/2]").unwrap(), "-Pi");
    assert_eq!(interpret("Floor[2.5, Pi]").unwrap(), "0");
    assert_eq!(interpret("Floor[x, Pi]").unwrap(), "Floor[x, Pi]");
    // A machine step keeps the machine result.
    assert_eq!(interpret("Floor[Pi, 0.5]").unwrap(), "3.");
  }

  #[test]
  fn floor_ceiling_symbolic_step_exact_boundaries() {
    // Exact multiples of the step land on themselves; a machine division
    // used to drop some of them one step below.
    assert_eq!(interpret("Floor[Pi, Pi/2]").unwrap(), "Pi");
    assert_eq!(interpret("Ceiling[Pi, Pi/2]").unwrap(), "Pi");
    assert_eq!(
      interpret("Table[Floor[8 j Pi/100, Pi/2]/(Pi/2), {j, 0, 100, 25/2}]")
        .unwrap(),
      "{0, 2, 4, 6, 8, 10, 12, 14, 16}"
    );
    assert_eq!(
      interpret("Table[Mod[Floor[8 t, Pi/2], Pi], {t, 0, Pi/4, Pi/40}]")
        .unwrap(),
      "{0, 0, 0, Pi/2, Pi/2, 0, 0, 0, Pi/2, Pi/2, 0}"
    );
  }

  #[test]
  fn fractional_part_of_infinity() {
    // FractionalPart of an infinity is the full unit interval in that
    // direction.
    assert_eq!(
      interpret("FractionalPart[Infinity]").unwrap(),
      "Interval[{0, 1}]"
    );
    assert_eq!(
      interpret("FractionalPart[-Infinity]").unwrap(),
      "Interval[{-1, 0}]"
    );
    assert_eq!(
      interpret("FractionalPart[ComplexInfinity]").unwrap(),
      "Interval[{0, 1}]"
    );
    // 2 Infinity collapses to Infinity first.
    assert_eq!(
      interpret("FractionalPart[2 Infinity]").unwrap(),
      "Interval[{0, 1}]"
    );
  }

  #[test]
  fn rounding_of_indeterminate() {
    // Floor/Ceiling/Round/IntegerPart/FractionalPart of Indeterminate stay
    // Indeterminate.
    assert_eq!(interpret("Floor[Indeterminate]").unwrap(), "Indeterminate");
    assert_eq!(
      interpret("Ceiling[Indeterminate]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(interpret("Round[Indeterminate]").unwrap(), "Indeterminate");
    assert_eq!(
      interpret("IntegerPart[Indeterminate]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("FractionalPart[Indeterminate]").unwrap(),
      "Indeterminate"
    );
  }

  #[test]
  fn integer_length_negative_base() {
    assert_eq!(
      interpret("IntegerLength[3, -2]").unwrap(),
      "IntegerLength[3, -2]"
    );
  }

  #[test]
  fn power_mod_zero_modulus() {
    assert_eq!(interpret("PowerMod[5, 2, 0]").unwrap(), "PowerMod[5, 2, 0]");
  }

  #[test]
  fn power_mod_non_invertible() {
    assert_eq!(
      interpret("PowerMod[0, -1, 2]").unwrap(),
      "PowerMod[0, -1, 2]"
    );
  }

  // These functions are Listable and thread over any list argument.
  #[test]
  fn power_mod_threads_over_lists() {
    assert_eq!(interpret("PowerMod[{2, 3}, 2, 5]").unwrap(), "{4, 4}");
    assert_eq!(interpret("PowerMod[2, {2, 3}, 5]").unwrap(), "{4, 3}");
    assert_eq!(interpret("PowerMod[{2, 3}, {2, 3}, 5]").unwrap(), "{4, 2}");
  }

  #[test]
  fn bit_set_clear_thread_over_lists() {
    assert_eq!(interpret("BitSet[{4, 8}, 1]").unwrap(), "{6, 10}");
    assert_eq!(interpret("BitClear[{15, 7}, 0]").unwrap(), "{14, 6}");
  }

  #[test]
  fn jacobi_symbol_threads_over_lists() {
    assert_eq!(interpret("JacobiSymbol[{3, 5}, 7]").unwrap(), "{-1, -1}");
    assert_eq!(interpret("JacobiSymbol[3, {7, 11}]").unwrap(), "{-1, 1}");
  }

  #[test]
  fn integer_exponent_threads_over_lists() {
    assert_eq!(
      interpret("IntegerExponent[{100, 1000}, 10]").unwrap(),
      "{2, 3}"
    );
    assert_eq!(
      interpret("IntegerExponent[1000, {2, 5}]").unwrap(),
      "{3, 3}"
    );
  }

  #[test]
  fn newly_listable_functions_report_attributes() {
    for f in [
      "PowerMod",
      "BitSet",
      "BitClear",
      "JacobiSymbol",
      "IntegerExponent",
    ] {
      assert_eq!(
        interpret(&format!("Attributes[{f}]")).unwrap(),
        "{Listable, Protected}",
        "{f} should be Listable and Protected"
      );
    }
  }

  #[test]
  fn mod_zero_modulus() {
    assert_eq!(interpret("Mod[5, 0]").unwrap(), "Indeterminate");
  }

  #[test]
  fn mod_real_operand_keeps_real_result() {
    // When an operand is an inexact machine real, Mod returns a Real even for a
    // whole-number result (regression: Woxi returned Integer 0).
    assert_eq!(interpret("Mod[1.5, 0.5]").unwrap(), "0.");
    assert_eq!(interpret("Mod[10.0, 5.0]").unwrap(), "0.");
    assert_eq!(interpret("Mod[5, 2.0]").unwrap(), "1.");
    assert_eq!(interpret("Mod[6.0, 3]").unwrap(), "0.");
    assert_eq!(interpret("Mod[1.0, 1.0]").unwrap(), "0.");
    // Non-whole real results are unaffected.
    assert_eq!(interpret("Mod[5.5, 2]").unwrap(), "1.5");
    assert_eq!(interpret("Mod[-5.5, 2]").unwrap(), "0.5");
    // 3-argument form behaves the same.
    assert_eq!(interpret("Mod[6.0, 3, 0]").unwrap(), "0.");
    assert_eq!(interpret("Mod[10, 3.0, 1]").unwrap(), "1.");
    // Pure-integer Mod still yields an Integer.
    assert_eq!(interpret("Mod[17, 5]").unwrap(), "2");
    assert_eq!(interpret("Mod[6, 3]").unwrap(), "0");
  }

  #[test]
  fn coth_zero() {
    assert_eq!(interpret("Coth[0]").unwrap(), "ComplexInfinity");
  }

  #[test]
  fn arccosh_zero() {
    assert_eq!(interpret("ArcCosh[0]").unwrap(), "I/2*Pi");
  }

  #[test]
  fn arccosh_one() {
    assert_eq!(interpret("ArcCosh[1]").unwrap(), "0");
  }

  #[test]
  fn arccoth_zero() {
    assert_eq!(interpret("ArcCoth[0]").unwrap(), "I/2*Pi");
  }

  #[test]
  fn arccoth_one() {
    assert_eq!(interpret("ArcCoth[1]").unwrap(), "Infinity");
  }

  #[test]
  fn arcsech_zero() {
    assert_eq!(interpret("ArcSech[0]").unwrap(), "Infinity");
  }

  #[test]
  fn arcsech_one() {
    assert_eq!(interpret("ArcSech[1]").unwrap(), "0");
  }

  #[test]
  fn arcsech_half() {
    // ArcSech[0.5] = ArcCosh[2] ≈ 1.3169578969248166. The last ULP is
    // platform-dependent (system libm differs across OSes; Linux CI gives
    // ...168), so compare numerically rather than by exact string.
    let val: f64 = interpret("ArcSech[0.5]").unwrap().parse().unwrap();
    assert!((val - 1.3169578969248166).abs() < 1e-12);
  }

  /// Regression: the real ArcCoth outside [-1, 1] and ArcCosh inside it
  /// came from the platform libm's `atanh` and `acos`, which put the last
  /// digit off wolframscript's on Linux.
  #[test]
  fn arccoth_and_arccosh_last_digit_is_platform_independent() {
    assert_eq!(interpret("ArcCoth[2.]").unwrap(), "0.5493061443340549");
    assert_eq!(interpret("ArcCoth[-2.]").unwrap(), "-0.5493061443340549");
    assert_eq!(
      interpret("ArcCosh[0.5]").unwrap(),
      "0. + 1.0471975511965976*I"
    );
    assert_eq!(
      interpret("ArcSech[2.]").unwrap(),
      "0. + 1.0471975511965976*I"
    );
  }

  #[test]
  fn arccoth_half() {
    // Round to avoid a last-ULP libm divergence between platforms in the real
    // part (macOS ...549 vs Linux ...548).
    assert_eq!(
      interpret("Round[ArcCoth[0.5], 0.0001]").unwrap(),
      "0.5493 - 1.5708*I"
    );
  }

  #[test]
  fn arccoth_machine_real_outside_unit_interval_is_correctly_rounded() {
    // ArcCoth[x] = ArcTanh[1/x] is correctly rounded on every platform (a
    // platform libm's atanh gave ...548 on Linux), matching both ArcTanh
    // and the complex argument on the real axis.
    assert_eq!(
      interpret("{ArcCoth[2.], ArcTanh[0.5], ArcCoth[-2.]}").unwrap(),
      "{0.5493061443340549, 0.5493061443340549, -0.5493061443340549}"
    );
  }

  #[test]
  fn arcsech_machine_complex_on_the_real_axis_is_i_arccos_of_reciprocal() {
    // ArcSech[z] = I ArcCos[1/z] for a machine complex on the real axis
    // with |z| >= 1, correctly rounded on every platform.
    assert_eq!(
      interpret(
        "{ArcSech[Complex[2., 0.]], ArcSech[Complex[-2., 0.]], \
         ArcSech[Complex[1., 0.]], ArcSech[Complex[-1., 0.]]}"
      )
      .unwrap(),
      "{0. + 1.0471975511965976*I, 0. + 2.0943951023931957*I, \
       0. + 0.*I, 0. + 3.141592653589793*I}"
    );
  }

  #[test]
  fn arccoth_arbitrary_precision_inside_unit_interval() {
    // Was left unevaluated: ArcCoth[x] = ArcTanh[x] ∓ I Pi/2 for |x| < 1.
    assert_eq!(interpret("Head[ArcCoth[N[1/3, 30]]]").unwrap(), "Complex");
    assert_eq!(
      interpret(
        "Chop[N[ArcCoth[1/3], 30] - N[ArcTanh[1/3] - I Pi/2, 30], 10^-25]"
      )
      .unwrap(),
      "0"
    );
    assert_eq!(
      interpret(
        "Chop[N[ArcCoth[-1/3], 30] - N[-ArcTanh[1/3] + I Pi/2, 30], 10^-25]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn arccos_half() {
    assert_eq!(interpret("ArcCos[1/2]").unwrap(), "Pi/3");
  }

  #[test]
  fn arccos_neg_half() {
    assert_eq!(interpret("ArcCos[-1/2]").unwrap(), "(2*Pi)/3");
  }

  #[test]
  fn arccos_sqrt2_over_2() {
    assert_eq!(interpret("ArcCos[Sqrt[2]/2]").unwrap(), "Pi/4");
  }

  // Regression (mathics test_trig.py:20): `ArcCos[1/2 Sqrt[2]]` is the
  // same value as `ArcCos[Sqrt[2]/2]`. mathics expects `1/4 Pi` (its
  // own rendering of `Times[Rational[1,4], Pi]`); Woxi (and
  // wolframscript) render it as `Pi/4`.
  #[test]
  fn arccos_half_sqrt2() {
    assert_eq!(interpret("ArcCos[1/2 Sqrt[2]]").unwrap(), "Pi/4");
  }

  // Regression (mathics test_trig.py:21): the negative variant.
  #[test]
  fn arccos_neg_half_sqrt2() {
    assert_eq!(interpret("ArcCos[-1/2 Sqrt[2]]").unwrap(), "(3*Pi)/4");
  }

  // Regression (mathics test_trig.py:22): `ArcCos[1/2 Sqrt[3]]` → Pi/6.
  #[test]
  fn arccos_half_sqrt3() {
    assert_eq!(interpret("ArcCos[1/2 Sqrt[3]]").unwrap(), "Pi/6");
  }

  // Regression (mathics test_trig.py:23): the negative variant.
  #[test]
  fn arccos_neg_half_sqrt3() {
    assert_eq!(interpret("ArcCos[-1/2 Sqrt[3]]").unwrap(), "(5*Pi)/6");
  }

  // Regression (mathics test_basic.py:48): `E^(I Pi/4)` stays in
  // symbolic exponent form rather than being expanded to roots of
  // unity. mathics's expected `E ^ (I / 4 Pi)` is the same value
  // rendered with a different surface form.
  #[test]
  fn e_to_imaginary_pi_quarter() {
    assert_eq!(interpret("E^(I Pi/4)").unwrap(), "E^(I/4*Pi)");
  }

  #[test]
  fn arccos_neg_sqrt2_over_2() {
    assert_eq!(interpret("ArcCos[-Sqrt[2]/2]").unwrap(), "(3*Pi)/4");
  }

  #[test]
  fn arccos_sqrt3_over_2() {
    assert_eq!(interpret("ArcCos[Sqrt[3]/2]").unwrap(), "Pi/6");
  }

  // ArcCos[±I·Infinity] → DirectedInfinity[∓I] (matches wolframscript).
  // Regression for mathics test_trig.py:15.
  #[test]
  fn arccos_imaginary_infinity_positive() {
    assert_eq!(
      interpret("ArcCos[I Infinity]").unwrap(),
      "DirectedInfinity[-I]"
    );
  }

  #[test]
  fn arccos_imaginary_infinity_negative() {
    assert_eq!(
      interpret("ArcCos[-I Infinity]").unwrap(),
      "DirectedInfinity[I]"
    );
  }

  #[test]
  fn arcsin_half() {
    assert_eq!(interpret("ArcSin[1/2]").unwrap(), "Pi/6");
  }

  #[test]
  fn arcsin_neg_half() {
    assert_eq!(interpret("ArcSin[-1/2]").unwrap(), "-1/6*Pi");
  }

  #[test]
  fn arcsin_sqrt2_over_2() {
    assert_eq!(interpret("ArcSin[Sqrt[2]/2]").unwrap(), "Pi/4");
  }

  #[test]
  fn arcsin_sqrt3_over_2() {
    assert_eq!(interpret("ArcSin[Sqrt[3]/2]").unwrap(), "Pi/3");
  }

  #[test]
  fn complex_iterated_i() {
    assert_eq!(interpret("Complex[1, Complex[0, 1]]").unwrap(), "0");
  }

  #[test]
  fn complex_iterated_one_plus_i() {
    assert_eq!(interpret("Complex[1, Complex[1, 1]]").unwrap(), "I");
  }

  #[test]
  fn complex_negative_imag() {
    assert_eq!(interpret("Complex[1, -2]").unwrap(), "1 - 2*I");
  }

  #[test]
  fn indeterminate_propagation() {
    assert_eq!(interpret("Sin[Indeterminate]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Cos[Indeterminate]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Tan[Indeterminate]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Exp[Indeterminate]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Log[Indeterminate]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Sqrt[Indeterminate]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Sinh[Indeterminate]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Cosh[Indeterminate]").unwrap(), "Indeterminate");
    // Arithmetic propagation
    assert_eq!(interpret("Indeterminate + 1").unwrap(), "Indeterminate");
    assert_eq!(interpret("Indeterminate * 5").unwrap(), "Indeterminate");
    assert_eq!(interpret("ComplexInfinity + 1").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("ComplexInfinity * 3").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("ComplexInfinity * 0").unwrap(), "Indeterminate");
  }

  #[test]
  fn complex_infinity_trig() {
    assert_eq!(interpret("Sin[ComplexInfinity]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Cos[ComplexInfinity]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Tan[ComplexInfinity]").unwrap(), "Indeterminate");
  }

  #[test]
  fn log_zero_real() {
    assert_eq!(interpret("Log[0.]").unwrap(), "Indeterminate");
  }

  #[test]
  fn log_negative_real() {
    assert_eq!(interpret("Log[-1.]").unwrap(), "0. + 3.141592653589793*I");
  }

  #[test]
  fn log_negative_integer() {
    assert_eq!(interpret("Log[-1]").unwrap(), "I*Pi");
    assert_eq!(interpret("Log[-2]").unwrap(), "I*Pi + Log[2]");
    assert_eq!(interpret("Log[-3]").unwrap(), "I*Pi + Log[3]");
  }

  #[test]
  fn log_negative_expr() {
    assert_eq!(interpret("Log[-E]").unwrap(), "1 + I*Pi");
    assert_eq!(interpret("Log[-Pi]").unwrap(), "I*Pi + Log[Pi]");
    assert_eq!(interpret("Log[-Sqrt[2]]").unwrap(), "I*Pi + Log[2]/2");
    // Any exact number on the negative real axis.
    assert_eq!(
      interpret("Log[1 - Sqrt[5]]").unwrap(),
      "I*Pi + Log[-1 + Sqrt[5]]"
    );
    assert_eq!(interpret("Log[1 - Pi]").unwrap(), "I*Pi + Log[-1 + Pi]");
    assert_eq!(
      interpret("Log[Root[#^5 - # + 3 &, 1]]").unwrap(),
      "I*Pi + Log[-Root[3 - #1 + #1^5 & , 1, 0]]"
    );
    assert_eq!(interpret("Log[I - 3]").unwrap(), "Log[-3 + I]");
  }

  // An imaginary rational coefficient is bracketed only in InputForm.
  #[test]
  fn imaginary_rational_coefficient_display() {
    assert_eq!(interpret("(2 I/5) x").unwrap(), "(2*I)/5*x");
    assert_eq!(interpret("(-2 I/5) x").unwrap(), "(-2*I)/5*x");
    assert_eq!(interpret("(2 I/5) Pi C[1]").unwrap(), "(2*I)/5*Pi*C[1]");
    assert_eq!(
      interpret("ToString[(2 I/5) x, InputForm]").unwrap(),
      "((2*I)/5)*x"
    );
  }

  // Splitting `Log[-x]` into `I Pi + Log[x]` needs `x` to be a positive real:
  // nothing says a symbol is, so a negated symbolic argument stays put, the
  // same as in wolframscript. A product with a numeric factor never split
  // (its `Times` has three factors), but `Log[-x]` and `Log[-x^2]` used to.
  #[test]
  fn log_of_a_negated_symbol_stays_put() {
    assert_eq!(interpret("Log[-x]").unwrap(), "Log[-x]");
    assert_eq!(interpret("Log[-x^2]").unwrap(), "Log[-x^2]");
    assert_eq!(interpret("Log[-x*y]").unwrap(), "Log[-(x*y)]");
    assert_eq!(interpret("Log[-Sqrt[x]]").unwrap(), "Log[-Sqrt[x]]");
    assert_eq!(interpret("Log[-2*x]").unwrap(), "Log[-2*x]");
  }

  #[test]
  fn log_negative_rational() {
    assert_eq!(interpret("Log[-5/2]").unwrap(), "I*Pi + Log[5/2]");
    assert_eq!(interpret("Log[-1/3]").unwrap(), "I*Pi - Log[3]");
  }

  #[test]
  fn log_pure_imaginary() {
    // Log[c I] = Log[Abs[c]] + Sign[c]*I*Pi/2 for exact rational c.
    assert_eq!(interpret("Log[2 I]").unwrap(), "I/2*Pi + Log[2]");
    assert_eq!(interpret("Log[3 I]").unwrap(), "I/2*Pi + Log[3]");
    assert_eq!(interpret("Log[-2 I]").unwrap(), "(-1/2*I)*Pi + Log[2]");
    assert_eq!(interpret("Log[I/2]").unwrap(), "I/2*Pi - Log[2]");
    assert_eq!(interpret("Log[-I/3]").unwrap(), "(-1/2*I)*Pi - Log[3]");
  }

  #[test]
  fn log_imaginary_symbolic_coefficient_unevaluated() {
    // A symbolic-real coefficient (Pi, Sqrt[2], a) stays unevaluated, as in
    // Wolfram, since Sign/Abs of it can't be determined here.
    assert_eq!(interpret("Log[Pi I]").unwrap(), "Log[I*Pi]");
    assert_eq!(interpret("Log[Sqrt[2] I]").unwrap(), "Log[I*Sqrt[2]]");
    assert_eq!(interpret("Log[a I]").unwrap(), "Log[I*a]");
  }

  #[test]
  fn sin_complex_float() {
    assert_eq!(
      interpret("Sin[1.0 + I]").unwrap(),
      "1.2984575814159773 + 0.6349639147847361*I"
    );
  }

  #[test]
  fn cos_complex_float() {
    assert_eq!(
      interpret("Cos[1.0 + I]").unwrap(),
      "0.8337300251311491 - 0.9888977057628651*I"
    );
  }

  // Regression: Sinh/Cosh of a complex float with both real and imaginary
  // parts nonzero used to stay unevaluated (only the pure-imaginary case
  // reduced, via Sinh[I*x] = I*Sin[x] / Cosh[I*x] = Cos[x]), which made
  // Plot3D[Abs[Cosh[x + I*y]], ...] over a range spanning nonzero x report
  // "function produced no finite values in the given range".
  #[test]
  fn sinh_complex_float() {
    assert_eq!(
      interpret("Sinh[1.0 + I]").unwrap(),
      "0.6349639147847361 + 1.2984575814159773*I"
    );
  }

  #[test]
  fn cosh_complex_float() {
    assert_eq!(
      interpret("Cosh[1.0 + I]").unwrap(),
      "0.8337300251311491 + 0.9888977057628651*I"
    );
  }

  #[test]
  fn abs_cosh_complex_float_is_finite() {
    let result = interpret("N[Abs[Cosh[5.0 + 8.0*I]]]").unwrap();
    let v: f64 = result.parse().expect("expected a finite real number");
    assert!(
      v.is_finite(),
      "Abs[Cosh[5+8I]] should be finite, got {result}"
    );
  }

  #[test]
  fn conjugate_real_constants() {
    assert_eq!(interpret("Conjugate[Pi]").unwrap(), "Pi");
    assert_eq!(interpret("Conjugate[E]").unwrap(), "E");
    assert_eq!(
      interpret("{Conjugate[Pi], Conjugate[E]}").unwrap(),
      "{Pi, E}"
    );
  }

  // Conjugate of any real-valued (NumericQ) expression is the expression
  // itself, not just exact constants. Verified against wolframscript.
  #[test]
  fn conjugate_real_valued_expressions() {
    assert_eq!(interpret("Conjugate[Sqrt[2]]").unwrap(), "Sqrt[2]");
    assert_eq!(interpret("Conjugate[Pi^2]").unwrap(), "Pi^2");
    assert_eq!(interpret("Conjugate[Log[2]]").unwrap(), "Log[2]");
    assert_eq!(interpret("Conjugate[Sin[2]]").unwrap(), "Sin[2]");
    assert_eq!(interpret("Conjugate[2^(1/3)]").unwrap(), "2^(1/3)");
    assert_eq!(
      interpret("Conjugate[Sqrt[2] + Pi]").unwrap(),
      "Sqrt[2] + Pi"
    );
  }

  // Complex-valued expressions must still be conjugated, not treated as real.
  #[test]
  fn conjugate_complex_still_works() {
    assert_eq!(interpret("Conjugate[3 + 4 I]").unwrap(), "3 - 4*I");
    assert_eq!(interpret("Conjugate[I]").unwrap(), "-I");
    assert_eq!(interpret("Conjugate[Sqrt[-2]]").unwrap(), "-I*Sqrt[2]");
    assert_eq!(
      interpret("Conjugate[a + b I]").unwrap(),
      "Conjugate[a] - I*Conjugate[b]"
    );
  }

  // Re/Im of a real-valued (NumericQ) expression: the expression and 0.
  #[test]
  fn re_im_real_valued_expressions() {
    assert_eq!(interpret("Re[Sqrt[2]]").unwrap(), "Sqrt[2]");
    assert_eq!(interpret("Im[Sqrt[2]]").unwrap(), "0");
    assert_eq!(interpret("Re[Pi^2]").unwrap(), "Pi^2");
    assert_eq!(interpret("Im[Log[2]]").unwrap(), "0");
    assert_eq!(interpret("Re[Sqrt[2] + Pi]").unwrap(), "Sqrt[2] + Pi");
    assert_eq!(interpret("Im[Sqrt[2] + Pi]").unwrap(), "0");
  }

  // Re/Im still extract parts of genuine complex values.
  #[test]
  fn re_im_complex_still_works() {
    assert_eq!(interpret("Re[3 + 4 I]").unwrap(), "3");
    assert_eq!(interpret("Im[3 + 4 I]").unwrap(), "4");
    assert_eq!(interpret("Im[2 I]").unwrap(), "2");
    assert_eq!(interpret("Re[a]").unwrap(), "Re[a]");
  }

  // A complex exponential resolves to Cos/Sin however the exponent was
  // written. Regression: `Pi I/25` leaves `Pi` as a plain symbol, which
  // made the argument fail `NumericQ` and left `Re` unevaluated — the
  // "Two Circular Windows" Demonstration builds its polygons this way.
  #[test]
  fn re_im_of_a_complex_exponential() {
    assert_eq!(interpret("Re[E^(Pi I/25)]").unwrap(), "Cos[Pi/25]");
    assert_eq!(interpret("Im[E^(Pi I/25)]").unwrap(), "Sin[Pi/25]");
    assert_eq!(interpret("Re[2 E^(Pi I/25)]").unwrap(), "2*Cos[Pi/25]");
    assert_eq!(interpret("Im[2 E^(Pi I/25)]").unwrap(), "2*Sin[Pi/25]");
    // The other spellings of the same exponent agree.
    assert_eq!(interpret("Re[2 E^(I Pi/25)]").unwrap(), "2*Cos[Pi/25]");
    assert_eq!(interpret("Re[2*E^(I/25*Pi)]").unwrap(), "2*Cos[Pi/25]");
    // A symbolic exponent stays unevaluated.
    assert_eq!(interpret("Re[E^(I x)]").unwrap(), "Re[E^(I*x)]");
  }

  // Conjugate folds numeric quotients with radical denominators; symbolic
  // quotients stay wrapped as a whole, matching wolframscript.
  #[test]
  fn conjugate_numeric_quotients() {
    assert_eq!(
      interpret("Conjugate[(1 + I)/Sqrt[2]]").unwrap(),
      "(1 - I)/Sqrt[2]"
    );
    assert_eq!(
      interpret("Conjugate[(1 - I)/Sqrt[2]]").unwrap(),
      "(1 + I)/Sqrt[2]"
    );
    assert_eq!(
      interpret("Conjugate[(3 + 2 I)/5]").unwrap(),
      "3/5 - (2*I)/5"
    );
    assert_eq!(
      interpret("Conjugate[b/Sqrt[a]]").unwrap(),
      "Conjugate[b/Sqrt[a]]"
    );
  }

  // Re/Im of the bare imaginary unit, including the constant spelling that
  // eigenvalue results carry internally (previously Re[I] on an extracted
  // eigenvalue stayed unevaluated).
  #[test]
  fn re_im_of_imaginary_unit() {
    assert_eq!(interpret("Re[I]").unwrap(), "0");
    assert_eq!(interpret("Im[I]").unwrap(), "1");
    assert_eq!(
      interpret("Re[Eigenvalues[{{0, -1}, {1, 0}}][[1]]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Im[Eigenvalues[{{0, -1}, {1, 0}}][[1]]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Im[Eigenvalues[{{0, -1}, {1, 0}}][[2]]]").unwrap(),
      "-1"
    );
  }

  // Re/Im pull real coefficients out of products: Re[c x] = c Re[x].
  #[test]
  fn re_im_pull_real_coefficient() {
    assert_eq!(interpret("Re[2 a]").unwrap(), "2*Re[a]");
    assert_eq!(interpret("Im[3 b]").unwrap(), "3*Im[b]");
    assert_eq!(interpret("Re[2 b I]").unwrap(), "-2*Im[b]");
  }

  // Re/Im split a symbolic Plus along its explicit-I terms; the non-I terms
  // stay grouped. Verified against wolframscript.
  #[test]
  fn re_im_distribute_over_plus() {
    assert_eq!(interpret("Re[a + b I]").unwrap(), "-Im[b] + Re[a]");
    assert_eq!(interpret("Im[a + b I]").unwrap(), "Im[a] + Re[b]");
    assert_eq!(interpret("Re[x + y + z I]").unwrap(), "-Im[z] + Re[x + y]");
    assert_eq!(interpret("Re[a - b I]").unwrap(), "Im[b] + Re[a]");
    assert_eq!(interpret("Re[2 a + 3 b I]").unwrap(), "-3*Im[b] + 2*Re[a]");
    assert_eq!(interpret("Im[a + b I + c]").unwrap(), "Im[a + c] + Re[b]");
  }

  // A plain Plus with no imaginary terms is not distributed.
  #[test]
  fn re_im_plain_plus_not_distributed() {
    assert_eq!(interpret("Re[a + b]").unwrap(), "Re[a + b]");
    assert_eq!(interpret("Im[a + b]").unwrap(), "Im[a + b]");
  }

  // Arg of a real-valued expression: 0 for positive, Pi for negative.
  #[test]
  fn arg_real_valued_expressions() {
    assert_eq!(interpret("Arg[Sqrt[2]]").unwrap(), "0");
    assert_eq!(interpret("Arg[Log[2]]").unwrap(), "0");
    assert_eq!(interpret("Arg[Pi^2]").unwrap(), "0");
    assert_eq!(interpret("Arg[Pi - 4]").unwrap(), "Pi");
    assert_eq!(interpret("Arg[-Sqrt[2]]").unwrap(), "Pi");
  }

  // Arg of a complex number with surd parts: Arg[z] = ArcTan[Re[z], Im[z]].
  #[test]
  fn arg_surd_complex() {
    assert_eq!(interpret("Arg[1 + I Sqrt[3]]").unwrap(), "Pi/3");
    assert_eq!(interpret("Arg[Sqrt[3] + I]").unwrap(), "Pi/6");
    assert_eq!(interpret("Arg[-Sqrt[3] + I]").unwrap(), "(5*Pi)/6");
    assert_eq!(interpret("Arg[I Sqrt[3]]").unwrap(), "Pi/2");
    assert_eq!(interpret("Arg[-1 - I Sqrt[3]]").unwrap(), "(-2*Pi)/3");
  }

  #[test]
  fn product_log_special_values() {
    assert_eq!(interpret("ProductLog[0]").unwrap(), "0");
    assert_eq!(interpret("ProductLog[E]").unwrap(), "1");
    // Branch point of the principal branch: W_0(-1/e) = -1.
    assert_eq!(interpret("ProductLog[-1/E]").unwrap(), "-1");
  }

  #[test]
  fn product_log_branch_minus_one() {
    // The second real branch W_{-1}(z), real on [-1/e, 0).
    assert_eq!(
      interpret("ProductLog[-1, -0.1]").unwrap(),
      "-3.577152063957297"
    );
    assert_eq!(
      interpret("ProductLog[-1, -0.3]").unwrap(),
      "-1.7813370234216275"
    );
    // Exact branch point: W_{-1}(-1/e) = -1.
    assert_eq!(interpret("ProductLog[-1, -1/E]").unwrap(), "-1");
    // Inexact branch point evaluates to the machine number -1.
    assert_eq!(interpret("ProductLog[-1, -1.0/E]").unwrap(), "-1.");
    // Exact (non-branch-point) argument stays symbolic, matching wolframscript.
    assert_eq!(
      interpret("ProductLog[-1, -1/10]").unwrap(),
      "ProductLog[-1, -1/10]"
    );
  }

  // ─── Trig with exact complex arguments ────────────────────────────

  #[test]
  fn sin_pure_imaginary() {
    assert_eq!(interpret("Sin[I]").unwrap(), "I*Sinh[1]");
    assert_eq!(interpret("Sin[2*I]").unwrap(), "I*Sinh[2]");
    assert_eq!(interpret("Sin[-I]").unwrap(), "-I*Sinh[1]");
  }

  #[test]
  fn cos_pure_imaginary() {
    assert_eq!(interpret("Cos[I]").unwrap(), "Cosh[1]");
    assert_eq!(interpret("Cos[2*I]").unwrap(), "Cosh[2]");
    assert_eq!(interpret("Cos[-I]").unwrap(), "Cosh[1]");
  }

  #[test]
  fn tan_pure_imaginary() {
    assert_eq!(interpret("Tan[I]").unwrap(), "I*Tanh[1]");
    assert_eq!(interpret("Tan[-I]").unwrap(), "-I*Tanh[1]");
  }

  #[test]
  fn sin_exact_complex_unevaluated() {
    // Non-Pi-fraction real part: stays unevaluated
    assert_eq!(interpret("Sin[1 + I]").unwrap(), "Sin[1 + I]");
    assert_eq!(interpret("Sin[1/2 + I]").unwrap(), "Sin[1/2 + I]");
  }

  #[test]
  fn sin_pi_fraction_complex() {
    // Pi-fraction real part: decomposes symbolically
    assert_eq!(interpret("Sin[Pi + I]").unwrap(), "-I*Sinh[1]");
  }

  // ─── Exact fifth/tenth-angle trig values ──────────────────────────
  // Folded first-octant forms are reused across calls (they were parsed
  // from their spelling every time), and stay the same.
  #[test]
  fn repeated_exact_trig_forms() {
    assert_eq!(
      interpret(
        "{Table[Sin[k Pi/7], {k, 0, 3}], Cos[(3 Pi)/14], Table[Cos[k Pi/12], {k, 1, 5}], \
         Length[Union[Table[Sin[(k Pi)/7], {k, 2000}]]]}"
      )
      .unwrap(),
      "{{0, Sin[Pi/7], Cos[(3*Pi)/14], Cos[Pi/14]}, Cos[(3*Pi)/14], \
       {(1 + Sqrt[3])/(2*Sqrt[2]), Sqrt[3]/2, 1/Sqrt[2], 1/2, (-1 + Sqrt[3])/(2*Sqrt[2])}, 7}"
    );
  }
  #[test]
  fn cos_fifth_angles() {
    assert_eq!(interpret("Cos[Pi/5]").unwrap(), "(1 + Sqrt[5])/4");
    assert_eq!(interpret("Cos[2 Pi/5]").unwrap(), "(-1 + Sqrt[5])/4");
    assert_eq!(interpret("Cos[Pi/10]").unwrap(), "Sqrt[5/8 + Sqrt[5]/8]");
    assert_eq!(interpret("Cos[3 Pi/10]").unwrap(), "Sqrt[5/8 - Sqrt[5]/8]");
  }

  #[test]
  fn sin_fifth_angles() {
    assert_eq!(interpret("Sin[Pi/5]").unwrap(), "Sqrt[5/8 - Sqrt[5]/8]");
    assert_eq!(interpret("Sin[2 Pi/5]").unwrap(), "Sqrt[5/8 + Sqrt[5]/8]");
    assert_eq!(interpret("Sin[Pi/10]").unwrap(), "(-1 + Sqrt[5])/4");
    assert_eq!(interpret("Sin[3 Pi/10]").unwrap(), "(1 + Sqrt[5])/4");
  }

  #[test]
  fn sin_fifth_angles_second_quadrant() {
    // sin(Pi - x) = sin(x): these stay positive, so they match exactly.
    assert_eq!(interpret("Sin[3 Pi/5]").unwrap(), "Sqrt[5/8 + Sqrt[5]/8]");
    assert_eq!(interpret("Sin[4 Pi/5]").unwrap(), "Sqrt[5/8 - Sqrt[5]/8]");
    assert_eq!(interpret("Sin[7 Pi/10]").unwrap(), "(1 + Sqrt[5])/4");
    assert_eq!(interpret("Sin[9 Pi/10]").unwrap(), "(-1 + Sqrt[5])/4");
  }

  #[test]
  fn fifth_angle_gcd_reduction() {
    // 2*Pi/10 reduces to Pi/5.
    assert_eq!(interpret("Sin[2 Pi/10]").unwrap(), "Sqrt[5/8 - Sqrt[5]/8]");
    assert_eq!(interpret("Cos[2 Pi/10]").unwrap(), "(1 + Sqrt[5])/4");
  }

  // ─── First-octant canonicalization (no radical form) ──────────────
  // Wolfram folds Sin/Cos of k*Pi/n to the first octant [0, Pi/4] using
  // co-function identities, keeping the reference angle symbolic when there
  // is no nice radical form.
  #[test]
  fn eighth_angles_canonical() {
    // Pi/8 itself is already first-octant: stays unevaluated.
    assert_eq!(interpret("Sin[Pi/8]").unwrap(), "Sin[Pi/8]");
    assert_eq!(interpret("Cos[Pi/8]").unwrap(), "Cos[Pi/8]");
    // 3Pi/8 > Pi/4 → co-function of Pi/8.
    assert_eq!(interpret("Sin[3 Pi/8]").unwrap(), "Cos[Pi/8]");
    assert_eq!(interpret("Cos[3 Pi/8]").unwrap(), "Sin[Pi/8]");
    // Second/third quadrant signs.
    assert_eq!(interpret("Sin[5 Pi/8]").unwrap(), "Cos[Pi/8]");
    assert_eq!(interpret("Cos[5 Pi/8]").unwrap(), "-Sin[Pi/8]");
    assert_eq!(interpret("Sin[7 Pi/8]").unwrap(), "Sin[Pi/8]");
    assert_eq!(interpret("Cos[7 Pi/8]").unwrap(), "-Cos[Pi/8]");
  }

  #[test]
  fn octant_reduction_other_denominators() {
    assert_eq!(interpret("Sin[3 Pi/7]").unwrap(), "Cos[Pi/14]");
    assert_eq!(interpret("Cos[5 Pi/7]").unwrap(), "-Sin[(3*Pi)/14]");
    assert_eq!(interpret("Sin[5 Pi/16]").unwrap(), "Cos[(3*Pi)/16]");
    assert_eq!(interpret("Cos[7 Pi/16]").unwrap(), "Sin[Pi/16]");
    // Already first-octant: unchanged.
    assert_eq!(interpret("Sin[2 Pi/9]").unwrap(), "Sin[(2*Pi)/9]");
  }

  #[test]
  fn octant_reduction_negative_and_periodic() {
    assert_eq!(interpret("Sin[-3 Pi/8]").unwrap(), "-Cos[Pi/8]");
    assert_eq!(interpret("Sin[9 Pi/8]").unwrap(), "-Sin[Pi/8]");
    assert_eq!(interpret("Cos[9 Pi/8]").unwrap(), "-Cos[Pi/8]");
  }

  #[test]
  fn octant_reduction_full_period() {
    // Angles beyond 2*Pi reduce to the canonical first-octant form.
    assert_eq!(interpret("Sin[17 Pi/8]").unwrap(), "Sin[Pi/8]");
    assert_eq!(interpret("Cos[17 Pi/8]").unwrap(), "Cos[Pi/8]");
    assert_eq!(interpret("Tan[9 Pi/8]").unwrap(), "Tan[Pi/8]");
  }

  // ─── Tan/Cot/Sec/Csc first-octant canonicalization ────────────────
  #[test]
  fn tan_cot_octant_reduction() {
    // 3Pi/8 > Pi/4: Tan <-> Cot co-function.
    assert_eq!(interpret("Tan[3 Pi/8]").unwrap(), "Cot[Pi/8]");
    assert_eq!(interpret("Cot[3 Pi/8]").unwrap(), "Tan[Pi/8]");
    // Already first-octant: unchanged.
    assert_eq!(interpret("Tan[Pi/8]").unwrap(), "Tan[Pi/8]");
    assert_eq!(interpret("Cot[2 Pi/9]").unwrap(), "Cot[(2*Pi)/9]");
    // Other denominators / signs.
    assert_eq!(interpret("Tan[2 Pi/7]").unwrap(), "Cot[(3*Pi)/14]");
    assert_eq!(interpret("Tan[5 Pi/8]").unwrap(), "-Cot[Pi/8]");
  }

  #[test]
  fn sec_csc_octant_reduction() {
    // 3Pi/8 > Pi/4: Sec <-> Csc co-function.
    assert_eq!(interpret("Sec[3 Pi/8]").unwrap(), "Csc[Pi/8]");
    assert_eq!(interpret("Csc[3 Pi/8]").unwrap(), "Sec[Pi/8]");
    // Quadrant sign + co-function.
    assert_eq!(interpret("Sec[5 Pi/7]").unwrap(), "-Csc[(3*Pi)/14]");
    assert_eq!(interpret("Csc[5 Pi/16]").unwrap(), "Sec[(3*Pi)/16]");
    // Already first-octant: unchanged.
    assert_eq!(interpret("Sec[2 Pi/9]").unwrap(), "Sec[(2*Pi)/9]");
  }

  // ─── Sec/Csc exact values at twelfths ─────────────────────────────
  // Wolfram evaluates the twelfth-angle Sec/Csc to a radical (unlike the
  // eighth angles, which it leaves symbolic). These follow from
  //   Sin[Pi/12]  = (Sqrt[3]-1)/(2 Sqrt[2]),
  //   Sin[5Pi/12] = (Sqrt[3]+1)/(2 Sqrt[2]).
  #[test]
  fn sec_csc_twelfths_exact() {
    assert_eq!(interpret("Csc[Pi/12]").unwrap(), "Sqrt[2]*(1 + Sqrt[3])");
    assert_eq!(interpret("Csc[5 Pi/12]").unwrap(), "Sqrt[2]*(-1 + Sqrt[3])");
    assert_eq!(interpret("Sec[Pi/12]").unwrap(), "Sqrt[2]*(-1 + Sqrt[3])");
    assert_eq!(interpret("Sec[5 Pi/12]").unwrap(), "Sqrt[2]*(1 + Sqrt[3])");
  }

  // ─── Reciprocal trig/hyperbolic products ──────────────────────────
  // A function times its own reciprocal of the same argument collapses:
  // Sin[x] Csc[x] -> 1, Sin[x]^2 Csc[x] -> Sin[x], Csc[x]/Sin[x] -> Csc[x]^2.
  #[test]
  fn reciprocal_trig_products_collapse() {
    assert_eq!(interpret("Sin[x] Csc[x]").unwrap(), "1");
    assert_eq!(interpret("Cos[x] Sec[x]").unwrap(), "1");
    assert_eq!(interpret("Tan[x] Cot[x]").unwrap(), "1");
    assert_eq!(interpret("Sinh[x] Csch[x]").unwrap(), "1");
    assert_eq!(interpret("2 Sin[x] Csc[x]").unwrap(), "2");
    assert_eq!(interpret("Sin[x]^2 Csc[x]").unwrap(), "Sin[x]");
    assert_eq!(interpret("Sin[x]^3 Csc[x]^2").unwrap(), "Sin[x]");
    assert_eq!(interpret("Csc[x]/Sin[x]").unwrap(), "Csc[x]^2");
    assert_eq!(
      interpret("Csc[x] Sin[x]^2 Cos[x]").unwrap(),
      "Cos[x]*Sin[x]"
    );
  }

  // Boundaries that must NOT collapse: different arguments and lone
  // reciprocals. Cross-function quotients of one argument DO reduce, as in
  // Wolfram (`Cos[x]/Sin[x]` is `Cot[x]`).
  #[test]
  fn reciprocal_trig_non_pairs_unchanged() {
    assert_eq!(interpret("Sin[x] Csc[y]").unwrap(), "Csc[y]*Sin[x]");
    assert_eq!(interpret("Csc[x]").unwrap(), "Csc[x]");
    assert_eq!(interpret("Cos[x]/Sin[x]").unwrap(), "Cot[x]");
    assert_eq!(interpret("Sin[x]/Sin[2 x]").unwrap(), "Csc[2*x]*Sin[x]");
  }

  // wolframscript's automatic reciprocal-trig canonicalization: a negative
  // integer power of a trig function is its reciprocal partner, and two
  // trig factors of one argument reduce pairwise (`Cos[x]*Csc[x]` → `Cot[x]`,
  // `Cos[x]^2/Sin[x]^3` → `Cot[x]^2*Csc[x]`). All wolframscript-verified.
  #[test]
  fn reciprocal_trig_powers_and_pairs() {
    let cases = [
      ("Sin[x]^-1", "Csc[x]"),
      ("Sin[x]^-2", "Csc[x]^2"),
      ("Sin[2 x]^-1", "Csc[2*x]"),
      ("Tan[x]^-1", "Cot[x]"),
      ("Cot[x]^-2", "Tan[x]^2"),
      ("Sec[x]^-1", "Cos[x]"),
      ("Csc[x]^-1", "Sin[x]"),
      ("Sinh[x]^-1", "Csch[x]"),
      ("Tanh[x]^-1", "Coth[x]"),
      ("Coth[x]^-1", "Tanh[x]"),
      ("Sech[x]^-1", "Cosh[x]"),
      ("Csch[x]^-1", "Sinh[x]"),
      ("Cosh[x]^-1", "Sech[x]"),
      ("Sin[x]^(-3/2)", "Sin[x]^(-3/2)"),
      ("Sin[x]^(-n)", "Sin[x]^(-n)"),
      ("(1/Sin[x])^(1/2)", "Sqrt[Csc[x]]"),
      ("Cos[x]/Sin[x]", "Cot[x]"),
      ("Cos[x]^2/Sin[x]", "Cos[x]*Cot[x]"),
      ("Cos[x]/Sin[x]^2", "Cot[x]*Csc[x]"),
      ("Cos[x]^2/Sin[x]^3", "Cot[x]^2*Csc[x]"),
      ("Sin[x]/Cos[x]", "Tan[x]"),
      ("Sin[x]^2/Cos[x]", "Sin[x]*Tan[x]"),
      ("Tan[x]/Sin[x]", "Sec[x]"),
      ("Sin[x] Cot[x]", "Cos[x]"),
      ("Cos[x] Tan[x]", "Sin[x]"),
      ("Sin[x]/Tan[x]", "Cos[x]"),
      ("Cos[x]/Tan[x]", "Cos[x]*Cot[x]"),
      ("Tan[x]/Cos[x]", "Sec[x]*Tan[x]"),
      ("Sinh[x]/Cosh[x]", "Tanh[x]"),
      ("Cosh[x]/Sinh[x]", "Coth[x]"),
      ("Sec[x] Sin[x]", "Tan[x]"),
      ("Csc[x] Cos[x]", "Cot[x]"),
      ("Sec[x] Cos[x]", "1"),
      ("Csc[x]^2 Cos[x]^2", "Cot[x]^2"),
      ("Sin[x]^-1 Sin[y]", "Csc[x]*Sin[y]"),
      ("x/Sin[x]", "x*Csc[x]"),
      ("E^x/Sin[x]", "E^x*Csc[x]"),
      ("1/(2 Sin[x])", "Csc[x]/2"),
      ("1/(x Sin[x])", "Csc[x]/x"),
      ("Sin[x]^-1 Cos[x]^-1", "Csc[x]*Sec[x]"),
      ("Cos[x]^3/Sin[x]^3", "Cot[x]^3"),
      ("Tan[x]^2/Sin[x]", "Sec[x]*Tan[x]"),
      ("Tan[x]/Sin[x]^2", "Csc[x]*Sec[x]"),
      ("Cot[x]/Cos[x]", "Csc[x]"),
      ("Cot[x] Sin[x]^2", "Cos[x]*Sin[x]"),
      ("Tan[x]^2 Cos[x]", "Sin[x]*Tan[x]"),
      ("Sec[x]^2 Cos[x]", "Sec[x]"),
      ("Csc[x]^2 Sin[x]", "Csc[x]"),
      ("Tan[x] Cot[x]", "1"),
      ("Sin[x] Cos[x] Csc[x]", "Cos[x]"),
      ("Tan[x] Csc[x]", "Sec[x]"),
      ("Cot[x] Sec[x]", "Csc[x]"),
      ("Tan[x] Sec[x]", "Sec[x]*Tan[x]"),
      ("Sec[x]/Tan[x]", "Csc[x]"),
      ("Csc[x]/Cot[x]", "Sec[x]"),
      ("Tan[x]/Sec[x]", "Sin[x]"),
      ("Cot[x]/Csc[x]", "Cos[x]"),
      ("Cos[x] Sin[x]^-3", "Cot[x]*Csc[x]^2"),
      ("Cosh[x] Csch[x]", "Coth[x]"),
      ("Sinh[x] Sech[x]", "Tanh[x]"),
      ("Tanh[x] Cosh[x]", "Sinh[x]"),
      ("Coth[x] Sinh[x]", "Cosh[x]"),
      ("Sinh[x]^2/Cosh[x]", "Sinh[x]*Tanh[x]"),
    ];
    for (input, expected) in cases {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // ─── Hyperbolic parity ────────────────────────────────────────────

  #[test]
  fn sinh_negative_arg() {
    assert_eq!(interpret("Sinh[-1]").unwrap(), "-Sinh[1]");
    assert_eq!(interpret("Sinh[-2]").unwrap(), "-Sinh[2]");
    assert_eq!(interpret("Sinh[-x]").unwrap(), "-Sinh[x]");
  }

  #[test]
  fn hyperbolic_negative_sum_with_real_coefficients() {
    // Regression: negating a term with a machine-real coefficient stacked a
    // -1 on it, so the flipped sum still looked negative and recursed.
    assert_eq!(
      interpret("Sinh[-2.*a - 2.*b]").unwrap(),
      "-Sinh[2.*a + 2.*b]"
    );
    assert_eq!(
      interpret("Cosh[-2.*a - 2.*b]").unwrap(),
      "Cosh[2.*a + 2.*b]"
    );
    assert_eq!(interpret("Tanh[-2.*a - b]").unwrap(), "-Tanh[2.*a + b]");
    assert_eq!(interpret("Sinh[-2*a - 2.*b]").unwrap(), "-Sinh[2*a + 2.*b]");
    assert_eq!(
      interpret("Sin[I*(-2.*a - 2.*b)]").unwrap(),
      "-I*Sinh[2.*a + 2.*b]"
    );
  }

  #[test]
  fn sin_of_sum_whose_negation_also_leads_negative() {
    // Regression: the leading-sign flip of an argument whose negation
    // re-sorts with a negative term in front again recursed forever.
    assert_eq!(
      interpret("Sin[-2*(1 - t) + I*(-a - b)] /. {a -> 1, b -> 2, t -> 3}")
        .unwrap(),
      "-I*Sinh[3 + 4*I]"
    );
    assert_eq!(
      interpret(
        "Chop[N[Sin[2*(1 - t) - I*(-a - b)] /. {a -> 1, b -> 2, t -> 3}] \
         - N[Sin[-4 + 3*I]]]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn cosh_negative_arg() {
    assert_eq!(interpret("Cosh[-1]").unwrap(), "Cosh[1]");
    assert_eq!(interpret("Cosh[-x]").unwrap(), "Cosh[x]");
  }

  #[test]
  fn tanh_negative_arg() {
    assert_eq!(interpret("Tanh[-1]").unwrap(), "-Tanh[1]");
    assert_eq!(interpret("Tanh[-x]").unwrap(), "-Tanh[x]");
  }

  // ─── Hyperbolic of Log ────────────────────────────────────────────
  // f[Log[u]] reduces to a rational function of u, since E^Log[u] = u.

  #[test]
  fn sinh_of_log_rational() {
    assert_eq!(interpret("Sinh[Log[2]]").unwrap(), "3/4");
    assert_eq!(interpret("Sinh[Log[5]]").unwrap(), "12/5");
    assert_eq!(interpret("Sinh[Log[2/3]]").unwrap(), "-5/12");
  }

  #[test]
  fn cosh_of_log_rational() {
    assert_eq!(interpret("Cosh[Log[2]]").unwrap(), "5/4");
    assert_eq!(interpret("Cosh[Log[3]]").unwrap(), "5/3");
    assert_eq!(interpret("Cosh[Log[2/3]]").unwrap(), "13/12");
  }

  #[test]
  fn tanh_coth_of_log_rational() {
    assert_eq!(interpret("Tanh[Log[2]]").unwrap(), "3/5");
    assert_eq!(interpret("Coth[Log[3]]").unwrap(), "5/4");
  }

  #[test]
  fn sech_csch_of_log_rational() {
    assert_eq!(interpret("Sech[Log[2]]").unwrap(), "4/5");
    assert_eq!(interpret("Csch[Log[2]]").unwrap(), "4/3");
  }

  #[test]
  fn hyperbolic_of_log_symbolic() {
    assert_eq!(interpret("Sinh[Log[x]]").unwrap(), "(-1 + x^2)/(2*x)");
    assert_eq!(interpret("Cosh[Log[x]]").unwrap(), "(1 + x^2)/(2*x)");
    assert_eq!(interpret("Tanh[Log[x]]").unwrap(), "(-1 + x^2)/(1 + x^2)");
    assert_eq!(interpret("Coth[Log[x]]").unwrap(), "(1 + x^2)/(-1 + x^2)");
    assert_eq!(interpret("Sech[Log[x]]").unwrap(), "(2*x)/(1 + x^2)");
    assert_eq!(interpret("Csch[Log[x]]").unwrap(), "(2*x)/(-1 + x^2)");
  }

  // Integer powers inside the Log still reduce (Log[x^2]).
  #[test]
  fn sinh_of_log_integer_power() {
    assert_eq!(interpret("Sinh[Log[x^2]]").unwrap(), "(-1 + x^4)/(2*x^2)");
    assert_eq!(interpret("Sinh[Log[4]]").unwrap(), "15/8");
  }

  // Sign extraction composes with the reduction.
  #[test]
  fn sinh_of_negated_log() {
    assert_eq!(interpret("Sinh[-Log[2]]").unwrap(), "-3/4");
    assert_eq!(interpret("Tanh[Log[1/2]]").unwrap(), "-3/5");
  }

  // wolframscript leaves a non-unit Log coefficient unevaluated, as does
  // Woxi: only a bare Log[u] triggers the reduction.
  #[test]
  fn scaled_log_not_reduced() {
    assert_eq!(interpret("Sinh[2 Log[2]]").unwrap(), "Sinh[2*Log[2]]");
  }

  // ─── N[trig, prec] with complex arguments ─────────────────────────

  #[test]
  fn n_sin_i_100_digits() {
    let result = interpret("N[Sin[I], 100]").unwrap();
    // Should start with correct digits and end with *I
    assert!(
      result.starts_with("1.175201193643801456882381850595600815"),
      "N[Sin[I],100] should have correct digits, got: {result}"
    );
    assert!(
      result.contains("*I"),
      "N[Sin[I],100] should be purely imaginary, got: {result}"
    );
    assert!(
      !result.contains('+') && !result.contains("0.`"),
      "N[Sin[I],100] should not have a real part, got: {result}"
    );
  }

  #[test]
  fn n_cos_i_100_digits() {
    let result = interpret("N[Cos[I], 100]").unwrap();
    assert!(
      result.starts_with("1.543080634815243778477905620757061682"),
      "N[Cos[I],100] digits wrong, got: {result}"
    );
    assert!(
      !result.contains('I'),
      "N[Cos[I],100] should be purely real, got: {result}"
    );
  }

  #[test]
  fn n_sin_complex_100_digits() {
    let result = interpret("N[Sin[1 + I], 100]").unwrap();
    // Both real and imaginary parts should be present
    assert!(
      result.starts_with("1.298457581415977294826042365807815"),
      "N[Sin[1+I],100] real part wrong, got: {result}"
    );
    assert!(
      result.contains("0.634963914784736108255082202991509"),
      "N[Sin[1+I],100] imaginary part wrong, got: {result}"
    );
    assert!(
      result.contains("*I"),
      "N[Sin[1+I],100] should have imaginary part, got: {result}"
    );
  }

  // Wolfram caps the digit count AFTER the decimal point per bit budget.
  // For prec 40 (192-bit equivalent), that cap is 58 fractional digits, so
  // a value ≥ 1 (one integer digit) shows 59 sig digits while a value < 1
  // shows 58 — and the last shown digit is rounded, not truncated.
  #[test]
  fn n_sqrt2_prec40_rounds_last_digit() {
    assert_eq!(
      interpret("N[Sqrt[2], 40]").unwrap(),
      "1.4142135623730950488016887242096980785696718753769480731767`40."
    );
  }

  #[test]
  fn n_sin1_prec40_caps_at_58_fraction_digits() {
    assert_eq!(
      interpret("N[Sin[1], 40]").unwrap(),
      "0.8414709848078965066525023216302989996225630607983710656728`40."
    );
  }

  #[test]
  fn n_sqrt2_prec4_shows_20_significant_digits() {
    // Bit budget for prec ≤ 8 is 64 bits → 19 fractional digits cap; with
    // a single integer digit that yields the 20-significant-digit form
    // Wolfram displays for any prec in this band.
    assert_eq!(
      interpret("N[Sqrt[2], 4]").unwrap(),
      "1.4142135623730950488`4."
    );
  }

  // The fraction-digit count depends on the magnitude too: WL keeps
  // ceil(p·log2 10) + 33 bits below the leading bit in 64-bit limbs aligned
  // to the binary point, so a smaller value needs the second limb at a
  // lower precision. All verified against wolframscript.
  #[test]
  fn n_display_digits_depend_on_magnitude() {
    // 4/3 and 1/3 switch to two limbs at p = 10, 1/7 already at p = 9.
    assert_eq!(
      interpret("N[-4/3, 9]").unwrap(),
      "-1.3333333333333333333`9."
    );
    assert_eq!(
      interpret("N[-4/3, 10]").unwrap(),
      "-1.33333333333333333333333333333333333333`10."
    );
    assert_eq!(interpret("N[1/3, 9]").unwrap(), "0.3333333333333333333`9.");
    assert_eq!(interpret("N[1/7, 8]").unwrap(), "0.1428571428571428571`8.");
    assert_eq!(
      interpret("N[1/7, 9]").unwrap(),
      "0.14285714285714285714285714285714285714`9."
    );
    // Leading fraction zeros draw from the same fixed fraction digits.
    assert_eq!(
      interpret("N[1/7000000, 2]").unwrap(),
      "1.428571428571`2.*^-7"
    );
    // The digits are those of the value rounded to the limb grid, not of
    // the exact rational: …571|42… shows as …572.
    assert_eq!(
      interpret("N[3/700000000, 20]").unwrap(),
      "4.28571428571428571428571428572`20.*^-9"
    );
    // Large integer parts get no fraction limb, or even lose integer digits.
    assert_eq!(
      interpret("N[2^63/3, 1]").unwrap(),
      "3.074457345618258603`1.*^18"
    );
    assert_eq!(
      interpret("N[10^40/7, 3]").unwrap(),
      "1.42857142857142857143`3.*^39"
    );
    assert_eq!(
      interpret("N[10^40/7, 30]").unwrap(),
      "1.4285714285714285714285714285714285714285714285714285714286`30.*^39"
    );
  }

  #[test]
  fn bigfloat_arithmetic_display_digits_depend_on_magnitude() {
    assert_eq!(
      interpret("N[1/3, 5]*2").unwrap(),
      "0.6666666666666666666`5."
    );
    assert_eq!(
      interpret("Exp[N[1, 5]]").unwrap(),
      "2.7182818284590452354`5."
    );
    assert_eq!(
      interpret("Log[N[2, 5]]").unwrap(),
      "0.6931471805599453094`4.840825461045139"
    );
    assert_eq!(
      interpret("SetPrecision[10^6/7, 5]").unwrap(),
      "142857.1428571428571428571`5."
    );
    assert_eq!(
      interpret("Sqrt[N[2, 9]]").unwrap(),
      "1.4142135623730950488`9.301029995663981"
    );
    assert_eq!(
      interpret("N[x + 1/3, 9]").unwrap(),
      "0.3333333333333333333`9. + x"
    );
  }

  // An arbitrary-precision number switches to `*^` notation from 10^6 on,
  // like a machine real.
  #[test]
  fn bigfloat_scientific_notation_from_a_million() {
    assert_eq!(
      interpret("N[10^6/7, 14]").unwrap(),
      "142857.1428571428571428571`14."
    );
    assert_eq!(interpret("N[10^5, 20]").unwrap(), "100000.`20.");
    assert_eq!(interpret("999999.5`20").unwrap(), "999999.5`20.");
    assert_eq!(interpret("N[10^6, 20]").unwrap(), "1.`20.*^6");
    assert_eq!(interpret("1234567.1`20").unwrap(), "1.2345671`20.*^6");
  }

  // N[expr, {precision, accuracy}] carries the effective precision tag
  // min(p, a + Log10[|value|]). Verified against wolframscript.
  #[test]
  fn n_precision_accuracy_spec() {
    // Magnitude ≈ 1: equal to N[expr, p].
    assert_eq!(
      interpret("N[Sqrt[2], {5, 5}]").unwrap(),
      "1.4142135623730950488`5."
    );
    // Magnitude < 1: the accuracy constraint lowers the precision tag.
    assert_eq!(
      interpret("N[1/3, {6, 6}]").unwrap(),
      "0.3333333333333333333`5.522878745280337"
    );
    assert_eq!(interpret("N[1/100, {5, 5}]").unwrap(), "0.01`3.");
    // Magnitude > 1: the precision p is the binding constraint.
    assert_eq!(
      interpret("N[100/3, {5, 5}]").unwrap(),
      "33.3333333333333333333`5."
    );
  }

  // Each list element is capped by its own magnitude, as for a lone number.
  #[test]
  fn n_precision_accuracy_spec_list() {
    assert_eq!(
      interpret("N[{1/3, 100/3, {1/100}}, {5, 5}]").unwrap(),
      format!(
        "{{{}, {}, {{{}}}}}",
        interpret("N[1/3, {5, 5}]").unwrap(),
        interpret("N[100/3, {5, 5}]").unwrap(),
        interpret("N[1/100, {5, 5}]").unwrap()
      )
    );
    assert_eq!(interpret("N[{1/100}, {5, 5}]").unwrap(), "{0.01`3.}");
  }
}

/// Regression tests for unary minus after operators (issues 2 & 5)
mod unary_minus_after_operator {
  use super::*;

  #[test]
  fn times_minus_var() {
    // a * -b should parse as a * (-b)
    assert_eq!(interpret("2 * -3").unwrap(), "-6");
  }

  #[test]
  fn times_minus_expr() {
    // a*(b + c)*-d
    assert_eq!(
      interpret("a*(b + c)*-d /. {a -> 2, b -> 3, c -> 4, d -> 5}").unwrap(),
      "-70"
    );
  }

  #[test]
  fn assign_minus_map() {
    // y = -f /@ list should parse (unary minus before /@ )
    let result = interpret("f[x_] := x^2; y = -f /@ {1,2,3}; y").unwrap();
    // -f mapped over list: (-f)[1] etc. — depends on evaluation
    assert!(result.contains('{'), "Expected list result, got: {result}");
  }

  #[test]
  fn minus_power_precedence() {
    // a * -b^2 should be a * (-(b^2)), not a * (-b)^2
    assert_eq!(interpret("a * -b^2 /. {a -> 2, b -> 3}").unwrap(), "-18");
  }

  #[test]
  fn plus_minus() {
    // a + -b should be a - b
    assert_eq!(interpret("5 + -3").unwrap(), "2");
  }

  #[test]
  fn negative_base_power_parens() {
    // (-1)^n should display with parentheses around -1
    assert_eq!(interpret("Power[-1, n]").unwrap(), "(-1)^n");
  }

  #[test]
  fn negative_imaginary_base_power_parens() {
    // A -I base must be parenthesized: `-I^k` reparses as `-(I^k)`, a
    // different (wrong) value. wolframscript keeps (-I)^k.
    assert_eq!(interpret("(-I)^k").unwrap(), "(-I)^k");
    assert_eq!(interpret("(-I)^I").unwrap(), "(-I)^I");
    assert_eq!(interpret("(-I)^n").unwrap(), "(-I)^n");
    // Integer exponents still fold to a concrete value.
    assert_eq!(interpret("(-I)^2").unwrap(), "-1");
    assert_eq!(interpret("(-I)^3").unwrap(), "I");
    // A non-unit imaginary coefficient was already parenthesized.
    assert_eq!(interpret("(-2 I)^k").unwrap(), "(-2*I)^k");
  }

  #[test]
  fn rational_exponent_parens() {
    // (-1)^(1/3) should have parens around the Rational exponent
    assert_eq!(interpret("Power[-1, 1/3]").unwrap(), "(-1)^(1/3)");
  }

  #[test]
  fn neg1_rational_power_simplification() {
    // ((-1)^(1/3))^2 = (-1)^(2/3)
    assert_eq!(interpret("((-1)^(1/3))^2").unwrap(), "(-1)^(2/3)");
  }

  #[test]
  fn neg_neg1_rational_power_simplification() {
    // (-(-1)^(1/3))^2 = (-1)^(2/3)
    assert_eq!(interpret("(-(-1)^(1/3))^2").unwrap(), "(-1)^(2/3)");
  }

  #[test]
  fn neg1_rational_power_simplification_4_3() {
    // ((-1)^(2/3))^2 = -(-1)^(1/3)
    assert_eq!(interpret("((-1)^(2/3))^2").unwrap(), "-(-1)^(1/3)");
  }

  #[test]
  fn neg1_half_power_is_i() {
    assert_eq!(interpret("(-1)^(1/2)").unwrap(), "I");
  }

  #[test]
  fn negative_base_cube_root() {
    assert_eq!(interpret("(-8)^(1/3)").unwrap(), "2*(-1)^(1/3)");
    assert_eq!(interpret("(-27)^(1/3)").unwrap(), "3*(-1)^(1/3)");
  }

  #[test]
  fn negative_base_sqrt() {
    assert_eq!(interpret("(-4)^(1/2)").unwrap(), "2*I");
    assert_eq!(interpret("(-9)^(1/2)").unwrap(), "3*I");
  }
}

/// Regression test for @ prefix application in ReplaceAll context (issue 3)
mod prefix_apply_in_replace_all {
  use super::*;

  #[test]
  fn first_at_list_in_replace_all() {
    assert_eq!(interpret("x /. First@{x -> 42}").unwrap(), "42");
  }

  #[test]
  fn last_at_list_in_replace_all() {
    assert_eq!(interpret("x /. Last@{x -> 10, x -> 20}").unwrap(), "20");
  }
}

/// Regression test for multi-line expression continuation (issue 4)
mod multiline_continuation {
  use super::*;

  #[test]
  fn division_across_lines() {
    assert_eq!(interpret("a = 6 /\n  2\na").unwrap(), "3");
  }

  #[test]
  fn plus_across_lines() {
    assert_eq!(interpret("a = 3 +\n  4\na").unwrap(), "7");
  }

  #[test]
  fn times_across_lines() {
    assert_eq!(interpret("a = 3 *\n  4\na").unwrap(), "12");
  }
}

mod midpoint {
  use super::*;

  #[test]
  fn two_points_2d() {
    assert_eq!(interpret("Midpoint[{{0, 0}, {4, 6}}]").unwrap(), "{2, 3}");
  }

  #[test]
  fn two_points_3d() {
    assert_eq!(
      interpret("Midpoint[{{1, 2, 3}, {5, 6, 7}}]").unwrap(),
      "{3, 4, 5}"
    );
  }

  #[test]
  fn symbolic_points() {
    assert_eq!(
      interpret("Midpoint[{{a, b}, {c, d}}]").unwrap(),
      "{(a + c)/2, (b + d)/2}"
    );
  }

  #[test]
  fn with_line() {
    assert_eq!(
      interpret("Midpoint[Line[{{0, 0}, {4, 6}}]]").unwrap(),
      "{2, 3}"
    );
  }

  #[test]
  fn scalar_midpoint_unevaluated() {
    // Midpoint[{2, 8}] returns unevaluated because {2, 8} are scalars, not points
    assert_eq!(interpret("Midpoint[{2, 8}]").unwrap(), "Midpoint[{2, 8}]");
  }
}

mod qfactorial {
  use super::*;

  #[test]
  fn zero() {
    assert_eq!(interpret("QFactorial[0, q]").unwrap(), "1");
  }

  #[test]
  fn one() {
    assert_eq!(interpret("QFactorial[1, q]").unwrap(), "1");
  }

  #[test]
  fn three_half() {
    assert_eq!(interpret("QFactorial[3, 1/2]").unwrap(), "21/8");
  }

  // An inexact (machine-real) q makes the collapsed value `1` inexact too,
  // matching wolframscript's numeric contagion. Regression: these used to
  // return the exact integer `1`.
  #[test]
  fn zero_real_q_is_real() {
    assert_eq!(interpret("QFactorial[0, 0.5]").unwrap(), "1.");
  }

  #[test]
  fn one_real_q_is_real() {
    assert_eq!(interpret("QFactorial[1, 0.5]").unwrap(), "1.");
  }

  #[test]
  fn qgamma_two_real_q_is_real() {
    assert_eq!(interpret("QGamma[2, 0.5]").unwrap(), "1.");
  }

  #[test]
  fn qgamma_one_real_q_is_real() {
    assert_eq!(interpret("QGamma[1, 0.5]").unwrap(), "1.");
  }

  // Exact rational q keeps the value exact.
  #[test]
  fn qgamma_two_rational_q_is_exact() {
    assert_eq!(interpret("QGamma[2, 1/2]").unwrap(), "1");
  }

  #[test]
  fn qgamma_three_real_q() {
    assert_eq!(interpret("QGamma[3, 0.5]").unwrap(), "1.5");
  }

  #[test]
  fn four_half() {
    assert_eq!(interpret("QFactorial[4, 1/2]").unwrap(), "315/64");
  }

  #[test]
  fn series_at_zero_n3() {
    assert_eq!(
      interpret("Series[QFactorial[3, q], {q, 0, 3}]").unwrap(),
      "SeriesData[q, 0, {1, 2, 2, 1}, 0, 4, 1]"
    );
  }

  #[test]
  fn series_at_zero_n5() {
    assert_eq!(
      interpret("Series[QFactorial[5, q], {q, 0, 5}]").unwrap(),
      "SeriesData[q, 0, {1, 4, 9, 15, 20, 22}, 0, 6, 1]"
    );
  }

  #[test]
  fn series_at_zero_n10() {
    // Audit case: must not time out.
    assert_eq!(
      interpret("Series[QFactorial[10, q], {q, 0, 10}]").unwrap(),
      "SeriesData[q, 0, {1, 9, 44, 155, 440, 1068, 2298, 4489, 8095, 13640, 21670}, 0, 11, 1]"
    );
  }

  #[test]
  fn series_partial_order() {
    // Lower truncation than the polynomial degree.
    assert_eq!(
      interpret("Series[QFactorial[5, q], {q, 0, 2}]").unwrap(),
      "SeriesData[q, 0, {1, 4, 9}, 0, 3, 1]"
    );
  }
}

mod plus_term_ordering {
  use super::*;

  // A sum times other factors against a product of several factors orders
  // from the last factor, as Sort does.
  #[test]
  fn scaled_sum_against_product() {
    assert_eq!(interpret("(a + b)/x + c/y").unwrap(), "(a + b)/x + c/y");
    assert_eq!(interpret("c/y + (a + b)/x").unwrap(), "(a + b)/x + c/y");
    assert_eq!(interpret("(a + b)*x + c*y").unwrap(), "(a + b)*x + c*y");
    assert_eq!(interpret("(a + b)*y + c*x").unwrap(), "c*x + (a + b)*y");
  }

  // Powers of one base with symbolic exponents order by the exponents, and a
  // power of a plain sum with a symbolic exponent orders after the variable
  #[test]
  fn symbolic_exponents_of_one_base() {
    assert_eq!(
      interpret("{c^(1 + n) + c^n, c^n + c^(n - 1), a c^(1 + n) + b c^n, 5 c^(1 + n) - 5 c^n, 2^n + 2^(n + 1) + 3}")
        .unwrap(),
      "{c^n + c^(1 + n), c^(-1 + n) + c^n, b*c^n + a*c^(1 + n), -5*c^n + 5*c^(1 + n), 3 + 2^n + 2^(1 + n)}"
    );
    assert_eq!(
      interpret("{r (1 + r)^t, r (1 + r)^(-t), x (1 + x)^n, Sqrt[1 + x]^t x, x^(-1 + a) (1 - x^a)^(-1 + b)}")
        .unwrap(),
      "{r*(1 + r)^t, r/(1 + r)^t, x*(1 + x)^n, x*(1 + x)^(t/2), x^(-1 + a)*(1 - x^a)^(-1 + b)}"
    ); // A power under a symbolic exponent leads a sum of powers of its base
    assert_eq!(
      interpret(
        "{c^n (1 - c^(-n)), c^n (1 + c^n), x^a (1 + x^b), (-1 + E^t) E^t}"
      )
      .unwrap(),
      "{c^n*(1 - c^(-n)), c^n*(1 + c^n), x^a*(1 + x^b), E^t*(-1 + E^t)}"
    );
  }

  // The terms are sorted through an index permutation; every term has to
  // land exactly once, in canonical order, however scrambled the input is.
  #[test]
  fn many_terms_sort_into_canonical_order() {
    assert_eq!(
      interpret("Sin[b] + 2 y + Log[z] + x^3 + c + b + 3 a^2").unwrap(),
      "3*a^2 + b + c + x^3 + 2*y + Log[z] + Sin[b]"
    );
    // A sum nested in itself re-sorts its terms at every level.
    assert_eq!(
      interpret("Nest[2 (# - y) + # &, x, 3] /. y -> 0").unwrap(),
      "27*x"
    );
  }

  // A pure-imaginary literal is a coefficient like any other, so the terms
  // order by what is left once it is stripped.
  #[test]
  fn imaginary_literal_is_a_coefficient() {
    assert_eq!(interpret("x + 2 Pi I").unwrap(), "(2*I)*Pi + x");
    assert_eq!(interpret("x + Pi I").unwrap(), "I*Pi + x");
    assert_eq!(interpret("x + I E").unwrap(), "I*E + x");
    assert_eq!(interpret("x + I y").unwrap(), "x + I*y");
    assert_eq!(interpret("y + I x").unwrap(), "I*x + y");
    assert_eq!(interpret("b + I a").unwrap(), "I*a + b");
    assert_eq!(interpret("Sin[x] + I Cos[x]").unwrap(), "I*Cos[x] + Sin[x]");
  }

  #[test]
  fn monomial_before_multi_var_sqrt() {
    // When Sqrt has more variables than the monomial, monomial comes first
    assert_eq!(
      interpret("Plus[Sqrt[b^2 - 4*a*c], b]").unwrap(),
      "b + Sqrt[b^2 - 4*a*c]"
    );
    assert_eq!(
      interpret("Plus[-b, -Sqrt[b^2 - 4*a*c]]").unwrap(),
      "-b - Sqrt[b^2 - 4*a*c]"
    );
  }

  #[test]
  fn monomial_before_multi_var_power() {
    assert_eq!(interpret("Plus[(a+c)^2, b]").unwrap(), "b + (a + c)^2");
    assert_eq!(interpret("Plus[Sqrt[a*c], b]").unwrap(), "b + Sqrt[a*c]");
  }

  #[test]
  fn compound_before_monomial_when_all_vars_earlier() {
    // When all compound vars are alphabetically before the monomial
    assert_eq!(interpret("Plus[(a+b)^2, c]").unwrap(), "(a + b)^2 + c");
    assert_eq!(
      interpret("Plus[5*(5*a + b), c]").unwrap(),
      "5*(5*a + b) + c"
    );
  }

  #[test]
  fn single_var_sqrt_before_later_monomial() {
    assert_eq!(interpret("Plus[Sqrt[a], b]").unwrap(), "Sqrt[a] + b");
    assert_eq!(interpret("Plus[Sqrt[x], x]").unwrap(), "Sqrt[x] + x");
    assert_eq!(interpret("Plus[Sqrt[b], b]").unwrap(), "Sqrt[b] + b");
  }

  // A real-variable term (bare symbol or power) always sorts before an
  // indexed-variable function call like C[1] or x[3], regardless of head
  // name. Indexed-vs-indexed still orders by name. Verified against
  // wolframscript; surfaces in DSolve/RSolve results (`x^2 + C[1]`).
  #[test]
  fn real_var_before_indexed_function_call() {
    assert_eq!(interpret("C[1] + x").unwrap(), "x + C[1]");
    assert_eq!(interpret("C[1] + x^2").unwrap(), "x^2 + C[1]");
    assert_eq!(interpret("C[1] + x + x^2").unwrap(), "x + x^2 + C[1]");
    assert_eq!(interpret("f[1] + x").unwrap(), "x + f[1]");
    assert_eq!(interpret("2 x + C[1]").unwrap(), "2*x + C[1]");
    // A bare symbol precedes an indexed call even with the same head/name.
    assert_eq!(interpret("x[2] + x").unwrap(), "x + x[2]");
    assert_eq!(interpret("z + a[1]").unwrap(), "z + a[1]");
    // Indexed-vs-indexed orders by name (unchanged).
    assert_eq!(interpret("b[1] + a[1]").unwrap(), "a[1] + b[1]");
    assert_eq!(interpret("C[1] + x[1]").unwrap(), "C[1] + x[1]");
  }
}

// A machine-real scalar times a complex number folds into a single machine
// complex number (wolframscript collapses the inexact product). Integer
// coefficients already folded; this covers Real/constant scalars. Verified
// against wolframscript.
mod real_scalar_times_complex {
  use super::*;

  #[test]
  fn real_scalar_folds() {
    assert_eq!(interpret("2.*(3 + 4 I)").unwrap(), "6. + 8.*I");
    assert_eq!(interpret("0.5*(2 + 4 I)").unwrap(), "1. + 2.*I");
  }

  #[test]
  fn inexact_constant_numerifies() {
    assert_eq!(
      interpret("Pi*(2. + I)").unwrap(),
      "6.283185307179586 + 3.141592653589793*I"
    );
  }

  #[test]
  fn complex_product_with_real_part() {
    // A product of two complex numbers that is real keeps the `+ 0.*I`.
    assert_eq!(interpret("I*(2.*I)").unwrap(), "-2. + 0.*I");
    assert_eq!(interpret("(1. + I)*(1 - I)").unwrap(), "2. + 0.*I");
  }

  #[test]
  fn exact_product_stays_symbolic() {
    // No inexact factor: the exact form is preserved, not numerified.
    assert_eq!(interpret("Pi*(2 + I)").unwrap(), "(2 + I)*Pi");
    // A symbolic factor blocks folding entirely.
    assert_eq!(interpret("x*(2. + I)").unwrap(), "(2. + 1.*I)*x");
  }

  #[test]
  fn cube_root_of_unity_numerifies() {
    // N of -(-1)^(1/3) must distribute the -1. into the complex value.
    assert_eq!(
      interpret("N[-(-1)^(1/3)]").unwrap(),
      "-0.5000000000000001 - 0.8660254037844386*I"
    );
  }

  // Regression: `1/(2 Pi I)` reduces to `Times[Rational[1,2], Times[-1,I],
  // Power[Pi,-1]]`, where the `Pi^-1` factor is a `BinaryOp` (from the `^`
  // operator), not the `FunctionCall["Power", …]` shape a freshly
  // constructed `Pi^-1` has. `try_extract_complex_float` used to only
  // recognize `Pi`/`E` as `Expr::Constant`, never as the `Expr::Identifier`
  // this reciprocal carries, so it silently returned `None` for the `Pi^-1`
  // factor and the whole "float complex multiplication" fast path bailed
  // out — leaving the product as an un-combined `Times[value, -1]` instead
  // of a single signed number.
  #[test]
  fn reciprocal_of_two_pi_i_times_complex_folds() {
    assert_eq!(
      interpret("1/(2 Pi I) * (4. I)").unwrap(),
      "0.6366197723675814 + 0.*I"
    );
    assert_eq!(
      interpret("(4. I)/(2 Pi I)").unwrap(),
      "0.6366197723675814 + 0.*I"
    );
  }
}

mod complex_division {
  use super::*;

  #[test]
  fn basic_complex_over_complex() {
    assert_eq!(interpret("(2 + 3 I) / (1 - I)").unwrap(), "-1/2 + (5*I)/2");
  }

  #[test]
  fn complex_over_complex_2() {
    assert_eq!(
      interpret("(3 + 4 I) / (1 + 2 I)").unwrap(),
      "11/5 - (2*I)/5"
    );
  }

  #[test]
  fn one_over_complex() {
    assert_eq!(interpret("1/(2 + I)").unwrap(), "2/5 - I/5");
  }

  #[test]
  fn imaginary_over_complex() {
    assert_eq!(interpret("I / (1 + I)").unwrap(), "1/2 + I/2");
  }

  #[test]
  fn complex_self_division() {
    assert_eq!(interpret("(1 + I) / (1 + I)").unwrap(), "1");
  }

  #[test]
  fn one_over_i() {
    assert_eq!(interpret("1/I").unwrap(), "-I");
  }

  // An intermediate product past i128 used to recurse until the stack
  // overflowed (Newton steps on an exact complex starting point).
  #[test]
  fn quotient_with_products_past_i128() {
    assert_eq!(
      interpret("1/(-11410801/25431849 - (195863200*I)/228886641)").unwrap(),
      "-8318473929/17308296721 + (15864919200*I)/17308296721"
    );
  }

  #[test]
  fn quotient_with_big_integer_parts() {
    assert_eq!(
      interpret(
        "(123456789012345678901/7 + 3 I)/(98765432109876543210/11 - 5 I)"
      )
      .unwrap(),
      "26825178850144794949441487575089525984321/13656454811790885535948483462890595949975 + (19501234433970123443323*I)/13656454811790885535948483462890595949975"
    );
  }

  #[test]
  fn plus_sort_total_order_with_opaque_fn() {
    // Regression test for #107: sorting Plus terms with a mix of
    // constants, polynomials, and opaque function calls must not panic.
    let result = interpret(
      "Simplify[Int[(2+3*x)^2*(4+5*x)^3,x] - (2+3*x)^3*(4+5*x)^3/(3*8) \
       + (3*(3*4-2*5))/(3*8)*((2*(2 + 3*x)^3)/405 \
       + ((2 + 3*x)^3*(4 + 5*x)^2)/15 + ((2 + 3*x)^3*(4 + 5*x))/45)]",
    );
    assert!(
      result.is_ok(),
      "should not panic with total order violation"
    );
  }
}

mod min_max_identity {
  use super::*;

  /// Evaluate `code` from a clean state and return its result together with
  /// the number of `::nord` messages it emitted.
  fn with_nord_count(code: &str) -> (String, usize) {
    clear_state();
    let result = interpret(code).unwrap();
    let count = woxi::get_captured_messages_raw()
      .iter()
      .filter(|m| m.contains("::nord"))
      .count();
    (result, count)
  }

  // ComplexInfinity stays beside the real extremum, with one ::nord per
  // evaluation that compares it: the given call (unless it is a lone list),
  // and the re-evaluation of a changed result. All wolframscript-verified
  // (differential fuzzer, seed 20261010).
  #[test]
  fn complex_infinity_nord_count() {
    for (code, result, count) in [
      (
        "Min[-76.5, ComplexInfinity]",
        "Min[-76.5, ComplexInfinity]",
        1,
      ),
      ("Min[ComplexInfinity, 1]", "Min[1, ComplexInfinity]", 1),
      ("Min[1, 2, ComplexInfinity]", "Min[1, ComplexInfinity]", 2),
      ("Min[{1}, ComplexInfinity]", "Min[1, ComplexInfinity]", 2),
      (
        "Min[x, y, 3, ComplexInfinity]",
        "Min[3, x, y, ComplexInfinity]",
        1,
      ),
      ("Min[ComplexInfinity, x, x]", "Min[x, ComplexInfinity]", 2),
      (
        "Min[ComplexInfinity, ComplexInfinity, ComplexInfinity]",
        "ComplexInfinity",
        1,
      ),
      ("Max[{ComplexInfinity, 1, 2}]", "Max[2, ComplexInfinity]", 1),
      ("Min[{ComplexInfinity}]", "ComplexInfinity", 0),
      ("Min[1, Indeterminate, ComplexInfinity]", "Indeterminate", 0),
    ] {
      assert_eq!(with_nord_count(code), (result.to_string(), count), "{code}");
    }
  }

  // A non-real number cannot be ordered: the call stays unevaluated (lists
  // unflattened) with one ::nord per such item.
  #[test]
  fn non_real_numbers_stay_unevaluated() {
    for (code, result, count) in [
      ("Min[I, 1]", "Min[I, 1]", 1),
      ("Min[I, 2, 1]", "Min[I, 1, 2]", 1),
      ("Min[{I, 2, 1}]", "Min[{I, 2, 1}]", 1),
      ("Min[1 + I, 2 - I]", "Min[1 + I, 2 - I]", 2),
      ("Min[Sqrt[-2], 1]", "Min[1, I*Sqrt[2]]", 1),
      (
        "Min[DirectedInfinity[I], 1]",
        "Min[1, DirectedInfinity[I]]",
        1,
      ),
      (
        "Min[1, 2, ComplexInfinity, I]",
        "Min[I, 1, 2, ComplexInfinity]",
        2,
      ),
    ] {
      assert_eq!(with_nord_count(code), (result.to_string(), count), "{code}");
    }
  }

  #[test]
  fn nord_message_text() {
    clear_state();
    interpret("Min[DirectedInfinity[I], 1]").unwrap();
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.iter().any(|m| {
      m.contains("Min::nord: Invalid comparison with I Infinity attempted.")
    }));
  }

  // The kept arguments are in canonical order; a real infinity is not
  // compared away against a symbol.
  #[test]
  fn kept_arguments_canonical_order() {
    assert_eq!(
      interpret("Max[y, x, Infinity]").unwrap(),
      "Max[x, y, Infinity]"
    );
    assert_eq!(interpret("Min[x, -Infinity]").unwrap(), "Min[x, -Infinity]");
    assert_eq!(interpret("Max[x, -Infinity]").unwrap(), "Max[x, -Infinity]");
    assert_eq!(interpret("Max[-Infinity, 1, x]").unwrap(), "Max[1, x]");
  }

  #[test]
  fn min_zero_args() {
    // Min[] is the identity element: Infinity
    assert_eq!(interpret("Min[]").unwrap(), "Infinity");
  }

  #[test]
  fn max_zero_args() {
    // Max[] is the identity element: -Infinity
    assert_eq!(interpret("Max[]").unwrap(), "-Infinity");
    // It is the real -Infinity: it compares and is SameQ to it.
    assert_eq!(
      interpret("{Max[{}] <= 6, Max[] === -Infinity, Max[Flatten[{}]] < 0}")
        .unwrap(),
      "{True, True, True}"
    );
  }

  #[test]
  fn min_single_arg() {
    assert_eq!(interpret("Min[3]").unwrap(), "3");
  }

  #[test]
  fn max_single_arg() {
    assert_eq!(interpret("Max[5]").unwrap(), "5");
  }

  // Lists of plain numbers (an image's pixel data) are scanned once rather
  // than sorted, so a large matrix is reduced quickly.
  #[test]
  fn max_min_plain_number_matrix() {
    assert_eq!(interpret("Max[{{3, 7.5}, {-2, 7}}, 1]").unwrap(), "7.5");
    assert_eq!(interpret("Min[{{3, 7.5}, {-2, 7}}, 1]").unwrap(), "-2");
    assert_eq!(interpret("Max[{4, 9, 2}, {8}]").unwrap(), "9");
    assert_eq!(interpret("Min[{0.25, 0.5}, 0.125]").unwrap(), "0.125");
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "d = Table[Mod[x y, 251]/250., {x, 300}, {y, 300}]; \
         Table[{Max[d], Min[d]}, {20}] // Union"
      )
      .unwrap(),
      "{{1., 0.}}"
    );
    assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
  }

  #[test]
  fn max_min_deduplicate_symbolic_args() {
    // Max/Min are idempotent: duplicate symbolic arguments are removed.
    assert_eq!(interpret("Max[a, b, a]").unwrap(), "Max[a, b]");
    assert_eq!(interpret("Min[a, b, a]").unwrap(), "Min[a, b]");
    assert_eq!(interpret("Max[a, a, a]").unwrap(), "a");
    assert_eq!(interpret("Max[a, b, c, b]").unwrap(), "Max[a, b, c]");
    // Numeric duplicates collapse into the best value alongside symbols.
    assert_eq!(interpret("Max[2, a, 2, a]").unwrap(), "Max[2, a]");
  }

  #[test]
  fn min_max_basic() {
    assert_eq!(
      interpret("MinMax[{3, 1, 4, 1, 5, 9, 2, 6}]").unwrap(),
      "{1, 9}"
    );
  }

  #[test]
  fn min_max_of_stored_list() {
    // The stored list was marked as evaluating to itself; `Min[…]` and
    // `Max[…]` built from the same elements must still be evaluated.
    assert_eq!(interpret("x = {3, 1, 2}; MinMax[x]").unwrap(), "{1, 3}");
    assert_eq!(
      interpret("x = {0., 1.5, -2.}; MinMax[x]").unwrap(),
      "{-2., 1.5}"
    );
    assert_eq!(
      interpret("x = {3, 1, 2}; f[l_] := MinMax[l]; f[x]").unwrap(),
      "{1, 3}"
    );
    assert_eq!(
      interpret("x = {3, 1, 2}; {MinMax[x, 1], MinMax[x]}").unwrap(),
      "{{0, 4}, {1, 3}}"
    );
  }

  #[test]
  fn min_max_with_integer_expansion() {
    assert_eq!(
      interpret("MinMax[{3, 1, 4, 1, 5, 9, 2, 6}, 1]").unwrap(),
      "{0, 10}"
    );
  }

  #[test]
  fn min_max_with_rational_expansion() {
    assert_eq!(
      interpret("MinMax[{3, 1, 4, 1, 5, 9, 2, 6}, 1/2]").unwrap(),
      "{1/2, 19/2}"
    );
  }

  #[test]
  fn min_max_with_asymmetric_expansion() {
    assert_eq!(
      interpret("MinMax[{3, 1, 4, 1, 5, 9, 2, 6}, {1, 2}]").unwrap(),
      "{0, 11}"
    );
  }

  #[test]
  fn min_max_with_scaled_expansion() {
    assert_eq!(
      interpret("MinMax[{1.0, 2.0, 3.0}, Scaled[0.1]]").unwrap(),
      "{0.8, 3.2}"
    );
  }
}

mod exp_log_identity {
  use super::*;

  #[test]
  fn exp_log_simplifies() {
    // E^Log[x] = x (inverse function identity)
    assert_eq!(interpret("Exp[Log[x]]").unwrap(), "x");
    assert_eq!(interpret("E^Log[x]").unwrap(), "x");
  }

  #[test]
  fn exp_log_numeric() {
    assert_eq!(interpret("E^Log[5]").unwrap(), "5");
    assert_eq!(interpret("Exp[Log[42]]").unwrap(), "42");
  }

  #[test]
  fn exp_log_compound() {
    assert_eq!(interpret("E^Log[a + b]").unwrap(), "a + b");
  }

  /// `Log[b, x]` evaluates to `Log[x]/Log[b]`; raising `b` to it undoes the
  /// logarithm for any base, not only `E`.
  #[test]
  fn base_power_of_log_in_same_base() {
    assert_eq!(interpret("10^Log[10, 300]").unwrap(), "300");
    assert_eq!(interpret("2^Log[2, x]").unwrap(), "x");
    assert_eq!(interpret("b^Log[b, x + y]").unwrap(), "x + y");
    assert_eq!(interpret("10^(Log[10, 3] + 0)").unwrap(), "3");
    // `Log[5/7]` is `-Log[7/5]`, so the exponent carries a leading -1.
    assert_eq!(interpret("2^Log[2, 5/7]").unwrap(), "5/7");
    assert_eq!(interpret("10^Log[10, 1/1000]").unwrap(), "1/1000");
    // A different base leaves the power alone.
    assert_eq!(interpret("3^Log[2, x]").unwrap(), "3^(Log[x]/Log[2])");
  }

  #[test]
  fn exp_n_log_x() {
    // E^(n*Log[x]) = x^n (generalized inverse)
    assert_eq!(interpret("Exp[2 Log[x]]").unwrap(), "x^2");
    assert_eq!(interpret("Exp[3 Log[2]]").unwrap(), "8");
    assert_eq!(interpret("Exp[a Log[x]]").unwrap(), "x^a");
  }

  // E^(Plus[...]) pulls each Log term out as a factor, keeping the rest under
  // a single E^(rest). Verified against wolframscript.
  #[test]
  fn exp_of_log_sum() {
    assert_eq!(interpret("Exp[Log[x] + Log[y]]").unwrap(), "x*y");
    assert_eq!(interpret("Exp[Log[x] - Log[y]]").unwrap(), "x/y");
    assert_eq!(interpret("Exp[Log[x] + Log[y] + z]").unwrap(), "E^z*x*y");
    assert_eq!(interpret("E^(Log[5] + Log[3])").unwrap(), "15");
  }

  #[test]
  fn exp_of_log_plus_constant() {
    assert_eq!(interpret("Exp[Log[2] + 1]").unwrap(), "2*E");
    assert_eq!(interpret("Exp[Log[x] + a]").unwrap(), "E^a*x");
    assert_eq!(interpret("Exp[Log[2] + Log[3] + 1]").unwrap(), "6*E");
  }

  // A Plus exponent with no Log term is left untouched.
  #[test]
  fn exp_of_plain_sum_unchanged() {
    assert_eq!(interpret("Exp[a + b]").unwrap(), "E^(a + b)");
    assert_eq!(interpret("Exp[1 + a]").unwrap(), "E^(1 + a)");
  }

  #[test]
  fn exp_half_log_x() {
    assert_eq!(interpret("Exp[Log[x] / 2]").unwrap(), "Sqrt[x]");
  }
}

mod float_division_fold {
  use super::*;

  // An exact QUOTIENT dividend folds its symbolic denominator with the
  // machine divisor and divides once — N[42+Pi]/(N[Pi-10]*(-92.7)) —
  // while non-quotient dividends keep wolframscript's reciprocal-multiply
  // (differential fuzzer, seed 15033838239546199922; all
  // wolframscript-verified).
  #[test]
  fn exact_quotient_over_machine_real() {
    assert_eq!(
      interpret("(42 + Pi)/(Pi - 10)/(-92.7)").unwrap(),
      "0.07100253709778288"
    );
    assert_eq!(
      interpret(
        "Divide[Times[Times[5, Times[2, Pi]], \
         Divide[Plus[84, Pi], Plus[Pi, -10]]], Subtract[-87, 5.7]]"
      )
      .unwrap(),
      "4.305983444610272"
    );
  }

  // The mirror direction: a machine-Real dividend over an EXACT symbolic
  // quotient folds the divisor's numeric content into one exact rational
  // and multiplies through left-to-right — (19.6*N[86/145])*(1/N[63+Pi])
  // (differential fuzzer, seed 14911319143061223866, the divergence left
  // open by the previous fuzzing round; wolframscript-verified).
  #[test]
  fn machine_real_over_exact_quotient() {
    assert_eq!(
      interpret(
        "Divide[19.6, Times[Divide[Subtract[-63, Pi], -86], \
         Subtract[96, Plus[27, -76]]]]"
      )
      .unwrap(),
      "0.17575669287388962"
    );
    assert_eq!(interpret("19.6/(63 + Pi)").unwrap(), "0.296333958915279");
  }

  #[test]
  fn non_quotient_dividends_keep_reciprocal() {
    assert_eq!(interpret("Sqrt[2]/1.8").unwrap(), "0.7856742013183863");
    assert_eq!(interpret("37/1.8").unwrap(), "20.555555555555557");
    assert_eq!(interpret("1.5/1.8").unwrap(), "0.8333333333333334");
    assert_eq!(interpret("1.5/1.8/2.3").unwrap(), "0.3623188405797102");
    assert_eq!(
      interpret("(42 + Pi)*(-92.7)").unwrap(),
      "-4184.625638987774"
    );
    assert_eq!(
      interpret("(42 + Pi)/(-92.7)").unwrap(),
      "-0.48696432204519735"
    );
  }
}

mod rationalize {
  use super::*;

  // An arbitrary-precision number is rationalized exactly, to its own
  // precision (with tolerance 0), to the given tolerance, or (with none)
  // only when the result lies within 10^-4/k^2 of it (#3779).
  #[test]
  fn arbitrary_precision_input() {
    for (code, expected) in [
      (
        "Rationalize[N[Pi, 40], 0]",
        "262452630335382199398/83541266890691994833",
      ),
      ("Rationalize[N[Pi, 20], 0]", "14885392687/4738167652"),
      (
        "Rationalize[N[E, 30], 0]",
        "1085079390005041/399178399621704",
      ),
      (
        "Rationalize[N[-Pi, 40], 0]",
        "-262452630335382199398/83541266890691994833",
      ),
      (
        "Rationalize[N[10^20 Pi, 40], 0]",
        "153041596929453778030391897418/487146533",
      ),
      (
        "Rationalize[N[Pi/10^20, 40], 0]",
        "20461650019/651314548868044823176278367284",
      ),
      ("Rationalize[1.5`30, 0]", "3/2"),
      (
        "Rationalize[N[Pi, 40], 10^-30]",
        "4850225745369133/1543874804974140",
      ),
      ("Rationalize[N[Pi, 40], 1/100]", "22/7"),
      ("Rationalize[N[Pi, 40], 0.001]", "201/64"),
      (
        "Rationalize[N[Pi, 40] x + 1.5, 0]",
        "3/2 + (262452630335382199398*x)/83541266890691994833",
      ),
      (
        "Rationalize[N[22/7 + 10^-10, 30]]",
        "220000000007/70000000000",
      ),
      (
        "Rationalize[N[1/3 + 10^-15, 40]]",
        "1000000000000003/3000000000000000",
      ),
      ("Rationalize[N[355/113, 25]]", "355/113"),
      ("Rationalize[N[22/7 + 10^-20, 30]] // Precision", "30."),
      ("Rationalize[N[Pi, 40]] // Precision", "40."),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn rationalize_decimal_fractions() {
    // Wolfram converts machine-precision numbers to exact decimal fractions.
    // Numbers close to simple fractions (denom ≤ 3) are returned unchanged as Real.
    assert_eq!(interpret("Rationalize[0.333333]").unwrap(), "0.333333");
    assert_eq!(
      interpret("Rationalize[0.333333]; Rationalize[0.142857]").unwrap(),
      "142857/1000000"
    );
  }

  #[test]
  fn rationalize_pi_approx() {
    assert_eq!(interpret("Rationalize[3.14159]").unwrap(), "314159/100000");
  }

  // The default acceptance: the first continued-fraction convergent h/k
  // that matches x to machine precision with |h|*k ≤ 2^38 (differential
  // fuzzer, seed 15336548261066338105; all wolframscript-verified).
  #[test]
  fn machine_default_acceptance() {
    // A float arithmetic result within an ulp of a modest rational.
    assert_eq!(
      interpret("Rationalize[1/-41 + -17.2/-7]").unwrap(),
      "3491/1435"
    );
    assert_eq!(interpret("Rationalize[0.1 + 0.2]").unwrap(), "3/10");
    // Opaque machine reals stay Real.
    assert_eq!(
      interpret("Rationalize[3.141592653589793]").unwrap(),
      "3.141592653589793"
    );
    assert_eq!(interpret("Rationalize[1.234567]").unwrap(), "1.234567");
    // Size boundary: |h|*k just under/over the bound.
    assert_eq!(
      interpret("Rationalize[N[123456/999983]]").unwrap(),
      "123456/999983"
    );
    assert_eq!(
      interpret("Rationalize[N[999999/1000003]]").unwrap(),
      "0.999996000012"
    );
    // Exact binary fractions follow the same size bound.
    assert_eq!(interpret("Rationalize[N[1/2^31]]").unwrap(), "1/2147483648");
    assert_eq!(
      interpret("Rationalize[N[1/2^40]]").unwrap(),
      "9.094947017729282*^-13"
    );
    assert_eq!(interpret("Rationalize[1234567.5]").unwrap(), "2469135/2");
    // 499999/1000000 has |h|*k just above 2^38; 199999/1000000 just below.
    assert_eq!(interpret("Rationalize[0.499999]").unwrap(), "0.499999");
    assert_eq!(
      interpret("Rationalize[0.199999]").unwrap(),
      "199999/1000000"
    );
    // Five decimal places rationalize even near a simple fraction — the
    // former "close to s/2 or s/3" ambiguity guard wrongly bailed here.
    assert_eq!(interpret("Rationalize[0.33333]").unwrap(), "33333/100000");
    assert_eq!(interpret("Rationalize[0.66667]").unwrap(), "66667/100000");
    assert_eq!(interpret("Rationalize[0.666666]").unwrap(), "333333/500000");
    // Boundary straddle at 2^38: 262143*10^6 is under, 276999*10^6 over.
    assert_eq!(
      interpret("Rationalize[0.262143]").unwrap(),
      "262143/1000000"
    );
    assert_eq!(interpret("Rationalize[0.276999]").unwrap(), "0.276999");
  }

  #[test]
  fn exact_fraction() {
    assert_eq!(interpret("Rationalize[0.25]").unwrap(), "1/4");
    assert_eq!(interpret("Rationalize[0.5]").unwrap(), "1/2");
    assert_eq!(interpret("Rationalize[1.5]").unwrap(), "3/2");
  }

  #[test]
  fn one_tenth() {
    assert_eq!(interpret("Rationalize[0.1]").unwrap(), "1/10");
  }

  #[test]
  fn zero() {
    assert_eq!(interpret("Rationalize[0.0]").unwrap(), "0");
  }

  #[test]
  fn with_tolerance() {
    assert_eq!(interpret("Rationalize[0.333333, 0.001]").unwrap(), "1/3");
    // Rationalize finds smallest-denominator rational within tolerance
    assert_eq!(interpret("Rationalize[3.14159, 0.001]").unwrap(), "201/64");
  }

  #[test]
  fn integer_input() {
    assert_eq!(interpret("Rationalize[5]").unwrap(), "5");
  }

  // Rationalize acts on the real and imaginary parts of a complex number.
  #[test]
  fn complex() {
    assert_eq!(
      interpret("Rationalize[2.5 + 3.5 I]").unwrap(),
      "5/2 + (7*I)/2"
    );
    assert_eq!(interpret("Rationalize[0.1 + 0.2 I]").unwrap(), "1/10 + I/5");
    assert_eq!(
      interpret("Rationalize[1.5 - 2.5 I]").unwrap(),
      "3/2 - (5*I)/2"
    );
    // A Gaussian integer is already exact.
    assert_eq!(interpret("Rationalize[3 + 4 I]").unwrap(), "3 + 4*I");
  }

  // The tolerance form applies to each component.
  #[test]
  fn complex_with_tolerance() {
    assert_eq!(
      interpret("Rationalize[2.5 + 3.5 I, 0.01]").unwrap(),
      "5/2 + (7*I)/2"
    );
  }

  // All-or-nothing: if either part has no nearby rational, both stay real.
  #[test]
  fn complex_all_or_nothing() {
    assert_eq!(
      interpret("Rationalize[Pi + 0.5 I]").unwrap(),
      "3.141592653589793 + 0.5*I"
    );
    assert_eq!(
      interpret("Rationalize[0.333333 I]").unwrap(),
      "0. + 0.333333*I"
    );
  }

  // Rationalize threads element-wise over lists (WL has no Listable
  // attribute for it but threads via built-in list handling).
  #[test]
  fn list_threads() {
    assert_eq!(
      interpret("Rationalize[{1.5, 2.7}]").unwrap(),
      "{3/2, 27/10}"
    );
    assert_eq!(
      interpret("Rationalize[{0.5, 0.25, 0.1}]").unwrap(),
      "{1/2, 1/4, 1/10}"
    );
    // Exact and symbolic elements pass through unchanged.
    assert_eq!(
      interpret("Rationalize[{Pi, 0.5, 3}]").unwrap(),
      "{Pi, 1/2, 3}"
    );
  }

  // The tolerance argument is carried into each element.
  #[test]
  fn list_with_tolerance() {
    assert_eq!(
      interpret("Rationalize[{1.5, 2.7}, 0.1]").unwrap(),
      "{3/2, 8/3}"
    );
  }

  // Nested lists thread recursively.
  #[test]
  fn list_nested() {
    assert_eq!(
      interpret("Rationalize[{{1.5, 0.5}, {0.25, 0.1}}]").unwrap(),
      "{{3/2, 1/2}, {1/4, 1/10}}"
    );
  }

  // List elements may themselves be complex.
  #[test]
  fn list_complex_elements() {
    assert_eq!(
      interpret("Rationalize[{2.5 + 3.5 I, 0.1}]").unwrap(),
      "{5/2 + (7*I)/2, 1/10}"
    );
  }

  // Rationalize is not Listable in WL (it threads via built-in handling).
  #[test]
  fn not_listable_attribute() {
    assert_eq!(interpret("Attributes[Rationalize]").unwrap(), "{Protected}");
  }

  // Regression: an input very close to (but not exactly) a simple fraction
  // yields a continued fraction with an astronomically large partial quotient
  // (~10^9). The semi-convergent scan used to loop over every value up to that
  // quotient, hanging for minutes. These must terminate immediately; the value
  // is left as the machine real, matching wolframscript.
  #[test]
  fn near_simple_fraction_does_not_hang() {
    assert_eq!(
      interpret("Rationalize[0.142857142857]").unwrap(),
      "0.142857142857"
    );
    assert_eq!(
      interpret("Rationalize[0.166666666666]").unwrap(),
      "0.166666666666"
    );
  }

  // Exact symbolic expressions stay exact — no numeric evaluation
  // (wolframscript-verified; found by the differential fuzzer, seed
  // 90260727). Approximate reals INSIDE a symbolic expression are
  // rationalized in place.
  #[test]
  fn exact_symbolic_expressions_stay_exact() {
    assert_eq!(
      interpret("Rationalize[-432/(5 Pi)]").unwrap(),
      "-432/(5*Pi)"
    );
    assert_eq!(interpret("Rationalize[1/Pi]").unwrap(), "Pi^(-1)");
    assert_eq!(interpret("Rationalize[Sqrt[2]]").unwrap(), "Sqrt[2]");
    assert_eq!(interpret("Rationalize[0.5 x]").unwrap(), "x/2");
    // Nonzero tolerance still approximates symbolic constants.
    assert_eq!(interpret("Rationalize[Pi, 1/100]").unwrap(), "22/7");
  }
}

mod biginteger_division {
  use super::*;

  #[test]
  fn factorial_ratio_34_33() {
    assert_eq!(interpret("34!/33!").unwrap(), "34");
  }

  #[test]
  fn factorial_ratio_100_99() {
    assert_eq!(interpret("100!/99!").unwrap(), "100");
  }

  #[test]
  fn factorial_ratio_100_98() {
    assert_eq!(interpret("100!/98!").unwrap(), "9900");
  }

  #[test]
  fn factorial_ratio_50_48() {
    assert_eq!(interpret("50!/48!").unwrap(), "2450");
  }

  #[test]
  fn big_integer_fraction_reduces() {
    // 200! / 199! should reduce to 200
    assert_eq!(interpret("200!/199!").unwrap(), "200");
  }
}

mod rational_overflow {
  use super::*;

  #[test]
  fn plus_three_large_rationals_no_panic() {
    // Regression: previously panicked with "attempt to multiply with
    // overflow" in plus_ast's i128 rational sum. The sum path must now
    // promote to BigInt on overflow.
    assert_eq!(
      interpret(
        "Rational[1,99999999999999999] + Rational[1,99999999999999998] + Rational[1,99999999999999997]"
      )
      .unwrap(),
      "29999999999999998800000000000000011/\
       999999999999999940000000000000001099999999999999994"
        .replace(|c: char| c.is_whitespace(), "")
    );
  }

  #[test]
  fn plus_symbolic_with_large_rationals_no_panic() {
    // Same overflow path, but with a symbolic term forcing the second
    // rational-sum branch (~ line 218 before the fix).
    let out = interpret(
      "Rational[1,99999999999999999] + Rational[1,99999999999999998] + x",
    )
    .unwrap();
    assert!(out.contains(" + x"), "unexpected output: {out}");
  }
}

mod real_digits_base {
  use super::*;

  // A base that is not a real number above 1 is reported (rbase) and a
  // symbolic one leaves the call alone; neither is an evaluation error.
  #[test]
  fn invalid_or_symbolic_base() {
    clear_state();
    assert_eq!(
      interpret("RealDigits[1/7, b]").unwrap(),
      "RealDigits[1/7, b]"
    );
    assert_eq!(
      interpret("RealDigits[1/7, 1]").unwrap(),
      "RealDigits[1/7, 1]"
    );
    assert!(
      woxi::get_captured_warnings().iter().any(|w| w
        == "RealDigits::rbase: Base 1 is not a real number greater than 1.")
    );
    assert_eq!(
      interpret("RealDigits[1/7, 10, x]").unwrap(),
      "RealDigits[1/7, 10, x]"
    );
    assert!(woxi::get_captured_warnings().iter().any(|w| w
      == "                                                                                           1\n\
          RealDigits::intnm: Non-negative machine-sized integer expected at \
          position 3 in RealDigits[-, 10, x].\n\
          \x20                                                                                          7"));
  }

  #[test]
  fn zero_digits_keep_the_exponent() {
    assert_eq!(interpret("RealDigits[1/7, 10, 0]").unwrap(), "{{}, 0}");
    assert_eq!(interpret("RealDigits[Pi, 10, 0]").unwrap(), "{{}, 1}");
  }

  #[test]
  fn base_140() {
    assert_eq!(interpret("RealDigits[220, 140]").unwrap(), "{{1, 80}, 2}");
  }

  #[test]
  fn base_7_rational() {
    assert_eq!(interpret("RealDigits[1/2, 7]").unwrap(), "{{{3}}, 0}");
    assert_eq!(interpret("RealDigits[3/2, 7]").unwrap(), "{{1, {3}}, 1}");
  }

  #[test]
  fn rational_with_leading_fractional_zeros() {
    // The zeros after the point live in the exponent, not in the digits.
    assert_eq!(
      interpret("RealDigits[3/70]").unwrap(),
      "{{{4, 2, 8, 5, 7, 1}}, -1}"
    );
    assert_eq!(
      interpret("RealDigits[1/70]").unwrap(),
      "{{{1, 4, 2, 8, 5, 7}}, -1}"
    );
    assert_eq!(interpret("RealDigits[1/12]").unwrap(), "{{8, {3}}, -1}");
    assert_eq!(interpret("RealDigits[1/300]").unwrap(), "{{{3}}, -2}");
    assert_eq!(interpret("RealDigits[1/80]").unwrap(), "{{1, 2, 5}, -1}");
  }

  #[test]
  fn base_6_terminating() {
    assert_eq!(interpret("RealDigits[3/2, 6]").unwrap(), "{{1, 3}, 1}");
  }

  #[test]
  fn zero() {
    assert_eq!(interpret("RealDigits[0]").unwrap(), "{{0}, 1}");
  }
}

mod number_digit {
  use super::*;

  #[test]
  fn positive_position() {
    assert_eq!(interpret("NumberDigit[210.345, 2]").unwrap(), "2");
    assert_eq!(interpret("NumberDigit[210.345, 1]").unwrap(), "1");
    assert_eq!(interpret("NumberDigit[210.345, 0]").unwrap(), "0");
  }

  #[test]
  fn negative_position() {
    assert_eq!(interpret("NumberDigit[210.345, -1]").unwrap(), "3");
    assert_eq!(interpret("NumberDigit[210.345, -2]").unwrap(), "4");
    assert_eq!(interpret("NumberDigit[210.345, -3]").unwrap(), "5");
  }
}

mod cases {
  use super::super::case_helpers::assert_case;

  #[test]
  fn filter_rules_1() {
    assert_case(r#"FilterRules[{x -> 100, y -> 1000}, x]"#, r#"{x -> 100}"#);
  }
  #[test]
  fn filter_rules_2() {
    assert_case(
      r#"FilterRules[{x -> 100, y -> 1000}, x]; FilterRules[{x -> 100, y -> 1000, z -> 10000}, {a, b, x, z}]"#,
      r#"{x -> 100, z -> 10000}"#,
    );
  }
  #[test]
  fn power_1() {
    assert_case(r#"I^2"#, r#"-1"#);
  }
  #[test]
  fn plus_1() {
    assert_case(r#"I^2; (3+I)*(3-I)"#, r#"10"#);
  }
  #[test]
  fn trace_evaluation() {
    assert_case(r#"TraceEvaluation[(x + x)^2]"#, r#"TraceEvaluation[4*x^2]"#);
  }
  #[test]
  fn get_environment_1() {
    assert_case(
      // Each test uses its own variable: the environment is process-wide and
      // tests run in parallel.
      r#"SetEnvironment["WOXI_GET_ENV_1" -> "bar"]; GetEnvironment["WOXI_GET_ENV_1"]"#,
      r#""WOXI_GET_ENV_1" -> "bar""#,
    );
  }
  #[test]
  fn get_environment_2() {
    assert_case(
      r#"SetEnvironment["WOXI_GET_ENV_2" -> "bar"]; GetEnvironment["WOXI_GET_ENV_2"]; SetEnvironment[{"WOXI_GET_ENV_2" -> "baz", "A" -> "B"}]; GetEnvironment["WOXI_GET_ENV_2"]"#,
      r#""WOXI_GET_ENV_2" -> "baz""#,
    );
  }
  #[test]
  fn greater_1() {
    assert_case(r#"a /. f[x_:0, u_] -> {u}"#, r#"a"#);
  }
  #[test]
  fn divide_1() {
    assert_case(r#"b // a"#, r#"a[b]"#);
  }
  #[test]
  fn divide_2() {
    assert_case(r#"b // a; c // b // a"#, r#"a[b[c]]"#);
  }
  #[test]
  fn precedence_form() {
    assert_case(
      r#"PrecedenceForm[x/y, 12] - z"#,
      r#"-z + PrecedenceForm[x/y, 12]"#,
    );
  }
  #[test]
  fn contexts() {
    assert_case(r#"Contexts[]; Contexts["HTML*"]"#, r#"{}"#);
  }
  #[test]
  fn hold_form() {
    assert_case(r#"HoldForm[1 + 2 + 3]"#, r#"HoldForm[1 + 2 + 3]"#);
  }
  #[test]
  fn real_sign_1() {
    assert_case(r#"RealSign[-3.]"#, r#"-1"#);
  }
  #[test]
  fn real_sign_2() {
    assert_case(
      r#"RealSign[-3.]; RealSign[2. + 3. I]"#,
      r#"RealSign[2. + 3.*I]"#,
    );
  }
  #[test]
  fn integer_literal_1() {
    assert_case(r#"42"#, r#"42"#);
  }
  #[test]
  fn power_2() {
    assert_case(r#"\(x \^ 2\)"#, r#"SuperscriptBox["x", "2"]"#);
  }
  #[test]
  fn expression_1() {
    assert_case(r#"\(x \^ 2\); \(x \_ 2\)"#, r#"SubscriptBox["x", "2"]"#);
  }
  #[test]
  fn plus_2() {
    assert_case(
      r#"\(x \^ 2\); \(x \_ 2\); \( a \+ b \% c\)"#,
      r#"UnderoverscriptBox["a", "b", "c"]"#,
    );
  }
  #[test]
  fn anonymous_function() {
    assert_case(
      r#"\(x \^ 2\); \(x \_ 2\); \( a \+ b \% c\); \( a \& b \% c\)"#,
      r#"UnderoverscriptBox["a", "c", "b"]"#,
    );
  }

  // Box-form `\/` is the FractionBox operator. It binds tighter
  // than the surrounding RowBox so `\(x \/ y + z\)` parses as
  // `RowBox[{FractionBox["x", "y"], "+", "z"}]`. Regression for
  // mathics makeboxes_tests.yaml `\(x \/ y + z\)` row.
  #[test]
  fn box_form_fraction_simple() {
    assert_case(r#"\(x \/ y\)"#, r#"FractionBox["x", "y"]"#);
  }

  #[test]
  fn box_form_fraction_in_rowbox() {
    assert_case(
      r#"\(x \/ y + z\)"#,
      r#"RowBox[{FractionBox["x", "y"], "+", "z"}]"#,
    );
  }

  // `\`` is the box-form FormBox operator. `<form> \` <body>`
  // wraps the body in `FormBox[body, form]`, where the body is
  // the entire remaining chain (as a RowBox when multiple tokens).
  // Regression for mathics makeboxes_tests.yaml `FormBox` row.
  #[test]
  fn box_form_form_box() {
    assert_case(
      r#"\(TraditionalForm \` a + b\)"#,
      r#"FormBox[RowBox[{"a", "+", "b"}], TraditionalForm]"#,
    );
  }

  /// TraditionalForm writes an equation with a bare `=` and reads it back as
  /// `==`; reading it as `Set` assigned instead of typesetting (a Manipulate
  /// body holding `Text[TraditionalForm[a == b]]` overwrote `a`).
  #[test]
  fn traditional_form_equation_round_trips_as_equal() {
    assert_case(
      r#"ToExpression[ToString[TraditionalForm[a == b], InputForm], InputForm, Hold]"#,
      "Hold[a == b]",
    );
  }

  /// `Cross` sets infix with `\[Cross]` between its operands, any number of
  /// them, and parenthesizes an operand binding less tightly: `(a + b)×c`.
  #[test]
  fn traditional_form_cross_is_infix() {
    assert_case(
      r#"ToBoxes[TraditionalForm[Cross[a, b, c]]]"#,
      "TagBox[FormBox[RowBox[{a, \u{F4A0}, b, \u{F4A0}, c}], TraditionalForm], TraditionalForm, Editable -> True]",
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[Cross[a + b, c]]]"#,
      "TagBox[FormBox[RowBox[{RowBox[{(, RowBox[{a, +, b}], )}], \u{F4A0}, c}], TraditionalForm], TraditionalForm, Editable -> True]",
    );
  }

  /// Only the exact exponent `1/2` sets as a radical: a machine-real
  /// exponent such as `0.5` stays a superscript (with a parenthesized sum
  /// as its base), and `-0.5` keeps it in the denominator.
  #[test]
  fn traditional_form_real_half_exponent_stays_superscript() {
    assert_case(
      r#"ToBoxes[TraditionalForm[x^(1/2)]]"#,
      r#"TagBox[FormBox[SqrtBox[x], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[x^0.5]]"#,
      r#"TagBox[FormBox[SuperscriptBox[x, 0.5`], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[(a + b)^0.5]]"#,
      r#"TagBox[FormBox[SuperscriptBox[RowBox[{(, RowBox[{a, +, b}], )}], 0.5`], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[x^-0.5]]"#,
      r#"TagBox[FormBox[FractionBox[1, SuperscriptBox[x, 0.5`]], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// A style wrapper or a `Row` adds no weight of its own to the factors of
  /// a rational coefficient: `Style[a, Red]/2` stacks over the bar like
  /// `a/2`, and so does a `Row` of styled letters, rather than setting the
  /// `1/2` as a separate fraction in front.
  #[test]
  fn traditional_form_styled_factor_over_rational_coefficient() {
    assert_case(
      r#"ToBoxes[TraditionalForm[3 Style[a, Red]/4]]"#,
      r#"TagBox[FormBox[FractionBox[RowBox[{3,  , StyleBox[a, RGBColor[1, 0, 0], StripOnInput -> False]}], 4], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[Style[a, Red] x/2]]"#,
      r#"TagBox[FormBox[FractionBox[RowBox[{StyleBox[a, RGBColor[1, 0, 0], StripOnInput -> False],  , x}], 2], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[Row[{Style["a", Italic], "+", Style["b", Italic]}]/2]]"#,
      r#"TagBox[FormBox[FractionBox[TemplateBox[{StyleBox["a", Italic, StripOnInput -> False], "+", StyleBox["b", Italic, StripOnInput -> False]}, RowDefault], 2], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(r#"ToString[TeXForm[Style[a, Red]/2]]"#, r#"\frac{a}{2}"#);
  }

  /// A grid cell holding `Row[{styled letters}]/2` beside a caption draws
  /// the row over a fraction bar above the 2, not a lone `1/2` in front.
  #[test]
  fn grid_cell_styled_row_over_two_stacks() {
    let svg = woxi::interpret(
      r#"ExportString[Grid[{{Row[{Row[{Style["a", Italic], "+", Style["b", Italic]}]/2, " = s"}]}}], "SVG"]"#,
    )
    .unwrap();
    assert!(!svg.contains(">1</text>"), "{svg}");
    assert!(svg.contains(">2</text>"), "{svg}");
  }

  /// `Subscript[p, x]^0` stacks both scripts on the base, and `SuperStar`/
  /// `SuperDagger` set their mark as an exponent.
  #[test]
  fn traditional_form_subsuperscript_and_super_marks() {
    assert_case(
      r#"ToBoxes[TraditionalForm[HoldForm[Subscript[p, x]^0]]]"#,
      r#"TagBox[FormBox[TagBox[SubsuperscriptBox[p, x, 0], HoldForm], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[SuperStar[x]]]"#,
      r#"TagBox[FormBox[SuperscriptBox[x, *], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"StringContainsQ[ExportString[GraphicsGrid[{{Row[{TraditionalForm[HoldForm[SuperDagger[x]]]}]}}], "SVG"], "SuperDagger"]"#,
      "False",
    );
  }

  /// StandardForm sets `Transpose` and `ConjugateTranspose` through the
  /// FrontEnd's postfix superscript template (`"Transpose2"` with a
  /// permutation); a `Conjugate` keeps its function form there and takes
  /// the template only in TraditionalForm.
  #[test]
  fn standard_form_postfix_marks() {
    assert_case(
      "ToBoxes[Transpose[m]]",
      "TemplateBox[{m}, Transpose, SyntaxForm -> SuperscriptBox]",
    );
    assert_case(
      "ToBoxes[ConjugateTranspose[m]]",
      "TemplateBox[{m}, ConjugateTranspose, SyntaxForm -> SuperscriptBox]",
    );
    assert_case("ToBoxes[Conjugate[z]]", "RowBox[{Conjugate, [, z, ]}]");
    assert_case(
      "ToBoxes[Conjugate[a + b]]",
      "RowBox[{Conjugate, [, RowBox[{a, +, b}], ]}]",
    );
    assert_case(
      "ToBoxes[Conjugate[a + b]^2]",
      "SuperscriptBox[RowBox[{Conjugate, [, RowBox[{a, +, b}], ]}], 2]",
    );
    assert_case(
      "ToBoxes[f[Transpose[g[a]]]]",
      "RowBox[{f, [, TemplateBox[{RowBox[{g, [, a, ]}]}, Transpose, \
       SyntaxForm -> SuperscriptBox], ]}]",
    );
    assert_case(
      "ToBoxes[Transpose[m, {2, 1, 3}]]",
      "TemplateBox[{m, RowBox[{{, RowBox[{2, ,, 1, ,, 3}], }}]}, Transpose2, \
       SyntaxForm -> SuperscriptBox]",
    );
    assert_case(
      "ToBoxes[ConjugateTranspose[m, 2]]",
      "TemplateBox[{m, 2}, ConjugateTranspose2, SyntaxForm -> SuperscriptBox]",
    );
    assert_case(
      "ToBoxes[Conjugate[z], TraditionalForm]",
      "FormBox[TemplateBox[{z}, Conjugate, SyntaxForm -> SuperscriptBox], \
       TraditionalForm]",
    );
    assert_case(
      "ToBoxes[Conjugate[a + b], TraditionalForm]",
      "FormBox[TemplateBox[{RowBox[{(, RowBox[{a, +, b}], )}]}, Conjugate, \
       SyntaxForm -> SuperscriptBox], TraditionalForm]",
    );
    assert_case(
      "ToBoxes[Transpose[m, {2, 1}], TraditionalForm]",
      "FormBox[TemplateBox[{m, RowBox[{{, RowBox[{2, ,, 1}], }}]}, \
       Transpose2, SyntaxForm -> SuperscriptBox], TraditionalForm]",
    );
  }

  /// A `Dot` boxes as the infix `.` (bracketed as a power base), and a call
  /// with a compound head boxes its head like any other expression.
  #[test]
  fn dot_and_curried_call_boxes() {
    assert_case("ToBoxes[a . b . c]", "RowBox[{a, ., b, ., c}]");
    assert_case(
      "ToBoxes[(a b) . c]",
      "RowBox[{RowBox[{(, RowBox[{a,  , b}], )}], ., c}]",
    );
    assert_case(
      "ToBoxes[(a . b)^2]",
      "SuperscriptBox[RowBox[{(, RowBox[{a, ., b}], )}], 2]",
    );
    assert_case(
      "ToBoxes[(a && b)^2]",
      "SuperscriptBox[RowBox[{(, RowBox[{a, &&, b}], )}], 2]",
    );
    assert_case(
      "ToBoxes[f[a][b, c]]",
      "RowBox[{RowBox[{f, [, a, ]}], [, RowBox[{b, ,, c}], ]}]",
    );
    assert_case("ToBoxes[f[a][]]", "RowBox[{RowBox[{f, [, a, ]}], [, ]}]");
    assert_case(
      "ToBoxes[(a + b)[c]]",
      "RowBox[{RowBox[{(, RowBox[{a, +, b}], )}], [, c, ]}]",
    );
  }

  /// `Transpose` of something that is not an array stays unevaluated
  /// without a message, whatever the permutation.
  #[test]
  fn transpose_of_a_non_array_is_silent() {
    for input in [
      "Transpose[m, {2, 1}]",
      "Transpose[m, {0}]",
      "Transpose[m, {1}]",
      "Transpose[5, {2, 1}]",
    ] {
      woxi::clear_state();
      let result = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(result.result, input);
      assert!(result.warnings.is_empty(), "{input}: {:?}", result.warnings);
    }
  }

  /// The operand of a postfix template is bracketed unless it boxes as an
  /// atom, a square root, a call or a part, and a transpose is bracketed as
  /// a power base.
  #[test]
  fn standard_form_postfix_marks_bracket_compound_bases() {
    let t = |inner: &str| {
      format!(
        "TemplateBox[{{{inner}}}, Transpose, SyntaxForm -> SuperscriptBox]"
      )
    };
    assert_case(
      "ToBoxes[Transpose[a + b]]",
      &t("RowBox[{(, RowBox[{a, +, b}], )}]"),
    );
    assert_case(
      "ToBoxes[Transpose[a b]]",
      &t("RowBox[{(, RowBox[{a,  , b}], )}]"),
    );
    assert_case(
      "ToBoxes[Transpose[a^2]]",
      &t("RowBox[{(, SuperscriptBox[a, 2], )}]"),
    );
    assert_case(
      "ToBoxes[Transpose[-a]]",
      &t("RowBox[{(, RowBox[{-, a}], )}]"),
    );
    assert_case(
      "ToBoxes[Transpose[a!]]",
      &t("RowBox[{(, RowBox[{a, !}], )}]"),
    );
    assert_case(
      "ToBoxes[Transpose[1/a]]",
      &t("RowBox[{(, FractionBox[1, a], )}]"),
    );
    assert_case(
      "ToBoxes[Transpose[Subscript[a, 1]]]",
      &t("RowBox[{(, SubscriptBox[a, 1], )}]"),
    );
    assert_case("ToBoxes[Transpose[Sqrt[a]]]", &t("SqrtBox[a]"));
    assert_case(
      "ToBoxes[Transpose[f[a][b]]]",
      &t("RowBox[{RowBox[{f, [, a, ]}], [, b, ]}]"),
    );
    assert_case(
      "ToBoxes[Transpose[a]^2]",
      &format!("SuperscriptBox[RowBox[{{(, {}, )}}], 2]", t("a")),
    );
    assert_case(
      "ToBoxes[ConjugateTranspose[Transpose[a]]]",
      &format!(
        "TemplateBox[{{RowBox[{{(, {}, )}}]}}, ConjugateTranspose, \
         SyntaxForm -> SuperscriptBox]",
        t("a")
      ),
    );
  }

  /// A held product keeps the literal coefficient `1` it was written with
  /// in TraditionalForm, as in StandardForm (e.g. a `With` substituting
  /// `1` into a held formula), while `-1` still sets as a bare minus and a
  /// `1` next to a fraction bar still vanishes.
  #[test]
  fn held_unit_coefficient_is_kept_in_traditional_form() {
    assert_case(
      r#"ToBoxes[HoldForm[1 g[n]], TraditionalForm]"#,
      r#"FormBox[TagBox[RowBox[{1,  , RowBox[{g, (, n, )}]}], HoldForm], TraditionalForm]"#,
    );
    assert_case(
      r#"ToBoxes[With[{b = 1}, HoldForm[n - b g[n - 1]]], TraditionalForm]"#,
      r#"FormBox[TagBox[RowBox[{n, -, RowBox[{1,  , RowBox[{g, (, RowBox[{n, -, 1}], )}]}]}], HoldForm], TraditionalForm]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[1 a b], TraditionalForm]"#,
      r#"FormBox[TagBox[RowBox[{1,  , a,  , b}], HoldForm], TraditionalForm]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[-1 g[n]], TraditionalForm]"#,
      r#"FormBox[TagBox[RowBox[{-, RowBox[{g, (, n, )}]}], HoldForm], TraditionalForm]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[a/b 1/c], TraditionalForm]"#,
      r#"FormBox[TagBox[FractionBox[a, RowBox[{b,  , c}]], HoldForm], TraditionalForm]"#,
    );
  }

  /// `HoldForm` draws as its content, so a held sum, product or power used
  /// as a power base or a factor is parenthesized like the bare expression:
  /// `HoldForm[a b/c]^2` sets as `(a b/c)²`, not as `a b/c` with only the
  /// last part squared.
  #[test]
  fn held_compound_base_and_factor_are_parenthesized() {
    assert_case(
      r#"ToBoxes[HoldForm[a b/c]^2, TraditionalForm]"#,
      r#"FormBox[SuperscriptBox[RowBox[{(, TagBox[FractionBox[RowBox[{a,  , b}], c], HoldForm], )}], 2], TraditionalForm]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[x^2]^3, TraditionalForm]"#,
      r#"FormBox[SuperscriptBox[RowBox[{(, TagBox[SuperscriptBox[x, 2], HoldForm], )}], 3], TraditionalForm]"#,
    );
    assert_case(
      r#"ToBoxes[c HoldForm[a + b], TraditionalForm]"#,
      r#"FormBox[RowBox[{c,  , RowBox[{(, TagBox[RowBox[{a, +, b}], HoldForm], )}]}], TraditionalForm]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[x]^2, TraditionalForm]"#,
      r#"FormBox[SuperscriptBox[TagBox[x, HoldForm], 2], TraditionalForm]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[a + b]^2]"#,
      r#"SuperscriptBox[RowBox[{(, TagBox[RowBox[{a, +, b}], HoldForm], )}], 2]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[a b]^2]"#,
      r#"SuperscriptBox[RowBox[{(, TagBox[RowBox[{a,  , b}], HoldForm], )}], 2]"#,
    );
    assert_case(
      r#"ToBoxes[c HoldForm[a + b]]"#,
      r#"RowBox[{c,  , RowBox[{(, TagBox[RowBox[{a, +, b}], HoldForm], )}]}]"#,
    );
  }

  /// A product held unevaluated inside another product (`Times[2 Pi, f,
  /// t]` under `HoldForm`) is bracketed as a factor, `(2 π) f t`, as
  /// Wolfram sets it — also in a quotient's numerator, which keeps it as
  /// one factor: `((2 π) x)/k`. A held negation (`-x y`) stays
  /// unbracketed, and a flat product is unchanged.
  #[test]
  fn held_inner_product_factor_is_parenthesized() {
    assert_case(
      r#"ToBoxes[HoldForm[Times[Times[a, b], c]]]"#,
      r#"TagBox[RowBox[{RowBox[{(, RowBox[{a,  , b}], )}],  , c}], HoldForm]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[Times[2 Pi, f, t]]]"#,
      r#"TagBox[RowBox[{RowBox[{(, RowBox[{2,  , π}], )}],  , f,  , t}], HoldForm]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[Times[2 Pi, x]/k]]"#,
      r#"TagBox[FractionBox[RowBox[{RowBox[{(, RowBox[{2,  , π}], )}],  , x}], k], HoldForm]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[a - Times[2 Pi, x]/k]]"#,
      r#"TagBox[RowBox[{a, -, FractionBox[RowBox[{RowBox[{(, RowBox[{2,  , π}], )}],  , x}], k]}], HoldForm]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[-x y]]"#,
      r#"TagBox[RowBox[{RowBox[{-, x}],  , y}], HoldForm]"#,
    );
    assert_case(
      r#"ToBoxes[HoldForm[a b c]]"#,
      r#"TagBox[RowBox[{a,  , b,  , c}], HoldForm]"#,
    );
  }

  /// An indexed variable `Subscript[k, 1]` is ordered among a product's
  /// factors as its base symbol `k` is: ahead of later symbols and of
  /// function applications (`k₁ x`, `k₂ sin(k₁ x + ϕ)`), while a held
  /// product keeps the order it was written in.
  #[test]
  fn traditional_form_orders_indexed_variables_by_their_base() {
    assert_case(
      r#"ToBoxes[TraditionalForm[x Subscript[k, 1]]]"#,
      r#"TagBox[FormBox[RowBox[{SubscriptBox[k, 1],  , x}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[y Subscript[k, 1] x]]"#,
      r#"TagBox[FormBox[RowBox[{SubscriptBox[k, 1],  , x,  , y}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[a Subscript[x, 1]]]"#,
      r#"TagBox[FormBox[RowBox[{a,  , SubscriptBox[x, 1]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[Subscript[k, 2] Sin[Subscript[k, 1] x + \[Phi]]]]"#,
      r#"TagBox[FormBox[RowBox[{SubscriptBox[k, 2],  , RowBox[{sin, (, RowBox[{RowBox[{SubscriptBox[k, 1],  , x}], +, ϕ}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[HoldForm[x Subscript[k, 1]]]]"#,
      r#"TagBox[FormBox[TagBox[RowBox[{x,  , SubscriptBox[k, 1]}], HoldForm], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// A subscripted variable `Subscript[x, n]` has degree 1 like a bare
  /// symbol, so the terms of a sum in it go by descending power:
  /// `x_n^2` ahead of `x_n` (as Wolfram sets a recurrence's right-hand side).
  #[test]
  fn traditional_form_sum_orders_subscripted_powers_by_degree() {
    assert_case(
      r#"ToBoxes[TraditionalForm[1 + Subscript[x, n] + Subscript[x, n]^2 + Subscript[x, n]^3]]"#,
      r#"TagBox[FormBox[RowBox[{SubsuperscriptBox[x, n, 3], +, SubsuperscriptBox[x, n, 2], +, SubscriptBox[x, n], +, 1}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[-0.35 - 0.48 Subscript[x, n] + 0.28 Subscript[y, n] + 1. Subscript[x, n]^2 - 0.04 Subscript[y, n]^2 + 0.63 Subscript[x, n] Subscript[y, n]]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{0.63`,  , SubscriptBox[x, n],  , SubscriptBox[y, n]}], +, RowBox[{1.`,  , SubsuperscriptBox[x, n, 2]}], -, RowBox[{0.48`,  , SubscriptBox[x, n]}], -, RowBox[{0.04`,  , SubsuperscriptBox[y, n, 2]}], +, RowBox[{0.28`,  , SubscriptBox[y, n]}], -, 0.35`}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// The exponent of a parenthesized sum is no power of the variables in
  /// it when TraditionalForm orders a sum's terms: `t^2` ranks ahead of
  /// `(t - π)^3`, as in Wolfram's `-t^2/2 + (t - π)^3 + π^3`.
  #[test]
  fn traditional_form_sum_ignores_exponents_of_parenthesized_sums() {
    assert_case(
      r#"ToBoxes[TraditionalForm[Pi^3 - t^2/2 + (t - Pi)^3]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{-, RowBox[{FractionBox[SuperscriptBox[t, 2], 2]}]}], +, SuperscriptBox[RowBox[{(, RowBox[{t, -, π}], )}], 3], +, SuperscriptBox[π, 3]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[(x - 1)^3 + x^2]]"#,
      r#"TagBox[FormBox[RowBox[{SuperscriptBox[x, 2], +, SuperscriptBox[RowBox[{(, RowBox[{x, -, 1}], )}], 3]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    // Terms the rule leaves tied keep their order by degree.
    assert_case(
      r#"ToBoxes[TraditionalForm[(x - 1)^2 + x]]"#,
      r#"TagBox[FormBox[RowBox[{SuperscriptBox[RowBox[{(, RowBox[{x, -, 1}], )}], 2], +, x}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// TraditionalForm orders the factors of a product by the letters their
  /// boxes show: a factor without any (a call on numbers, a `NumberForm` of
  /// a number) leads, a one-letter factor goes ahead of a sum or a function
  /// application, a string ranks by its text and a Greek letter as the
  /// Latin one it corresponds to. Factors that tie keep canonical order.
  #[test]
  fn traditional_form_orders_factors_by_their_letters() {
    assert_case(
      r#"ToBoxes[TraditionalForm[f[1] "m"]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{f, (, 1, )}],  , "m"}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm["m" a]]"#,
      r#"TagBox[FormBox[RowBox[{a,  , "m"}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm["m" x]]"#,
      r#"TagBox[FormBox[RowBox[{"m",  , x}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm["m" m]]"#,
      r#"TagBox[FormBox[RowBox[{"m",  , m}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm["m" Sin[x]]]"#,
      r#"TagBox[FormBox[RowBox[{"m",  , RowBox[{sin, (, x, )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[(a + b) c]]"#,
      r#"TagBox[FormBox[RowBox[{c,  , RowBox[{(, RowBox[{a, +, b}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[z (a + b)^2]]"#,
      r#"TagBox[FormBox[RowBox[{z,  , SuperscriptBox[RowBox[{(, RowBox[{a, +, b}], )}], 2]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[Cos[x] Sin[x]]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{sin, (, x, )}],  , RowBox[{cos, (, x, )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[\[Theta] r]]"#,
      r#"TagBox[FormBox[RowBox[{θ,  , r}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[\[Omega] t]]"#,
      r#"TagBox[FormBox[RowBox[{t,  , ω}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[P V \[Beta] Subscript[c, v]/Subscript[c, p]]]"#,
      r#"TagBox[FormBox[FractionBox[RowBox[{β,  , P,  , V,  , SubscriptBox[c, v]}], SubscriptBox[c, p]], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[1/(x f[1] "m")]]"#,
      r#"TagBox[FormBox[FractionBox[1, RowBox[{RowBox[{f, (, 1, )}],  , "m",  , x}]], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[GoldenRatio x]]"#,
      r#"TagBox[FormBox[RowBox[{x,  , ϕ}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[HoldForm[x a "m" f[1]]]]"#,
      r#"TagBox[FormBox[TagBox[RowBox[{x,  , a,  , "m",  , RowBox[{f, (, 1, )}]}], HoldForm], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// A `NumberForm` of a number has no letters, so it leads a string or a
  /// symbol it multiplies in TraditionalForm (`9.1 m`), while a
  /// `NumberForm` of a symbol ranks by that symbol.
  #[test]
  fn traditional_form_sets_a_number_form_factor_first() {
    assert_case(
      r#"ToBoxes[NumberForm[9.1, 2] "m", TraditionalForm]"#,
      r#"FormBox[RowBox[{TagBox[InterpretationBox[StyleBox["9.1", ShowStringCharacters -> False], 9.1, AutoDelete -> True], NumberForm[#1, 2] & ],  , "m"}], TraditionalForm]"#,
    );
    assert_case(
      r#"ToBoxes[NumberForm[0.7712, 2] x "m", TraditionalForm]"#,
      r#"FormBox[RowBox[{TagBox[InterpretationBox[StyleBox["0.77", ShowStringCharacters -> False], 0.7712, AutoDelete -> True], NumberForm[#1, 2] & ],  , "m",  , x}], TraditionalForm]"#,
    );
    assert_case(
      r#"ToBoxes["m" NumberForm[x, 2], TraditionalForm]"#,
      r#"FormBox[RowBox[{"m",  , TagBox[x, NumberForm[#1, 2] & ]}], TraditionalForm]"#,
    );
  }

  /// The minus sign of a product is written on the factor that leads it in
  /// canonical order; when TraditionalForm's order of factors moves that
  /// factor back, it takes the sign along in parentheses.
  #[test]
  fn traditional_form_keeps_a_product_minus_on_its_factor() {
    assert_case(
      r#"ToBoxes[TraditionalForm[-x f[1]]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{f, (, 1, )}],  , RowBox[{(, RowBox[{-, x}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[-x f[1] g[2]]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{f, (, 1, )}],  , RowBox[{g, (, 2, )}],  , RowBox[{(, RowBox[{-, x}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[-2 x f[1]]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{-, 2}],  , RowBox[{f, (, 1, )}],  , x}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[-Sin[x] k]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{-, k}],  , RowBox[{sin, (, x, )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[-x f[1]/y]]"#,
      r#"TagBox[FormBox[RowBox[{-, FractionBox[RowBox[{RowBox[{f, (, 1, )}],  , x}], y]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// A minus in front of a product led by a sum negates the whole
  /// parenthesized product, as in StandardForm: `-((x - 4) (x - 1)^2)`,
  /// not `-(x - 4) (x - 1)^2`, which would read as a negated first factor.
  #[test]
  fn traditional_form_negates_a_product_led_by_a_sum_as_a_whole() {
    assert_case(
      r#"ToBoxes[TraditionalForm[Times[-1, x - 4, (x - 1)^2]]]"#,
      r#"TagBox[FormBox[RowBox[{-, RowBox[{(, RowBox[{RowBox[{(, RowBox[{x, -, 4}], )}],  , SuperscriptBox[RowBox[{(, RowBox[{x, -, 1}], )}], 2]}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"s = -1; ToBoxes[TraditionalForm[s (x - 4) (x + 2)]]"#,
      r#"TagBox[FormBox[RowBox[{-, RowBox[{(, RowBox[{RowBox[{(, RowBox[{x, -, 4}], )}],  , RowBox[{(, RowBox[{x, +, 2}], )}]}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    // A product led by a power or a number keeps the minus on that factor.
    assert_case(
      r#"ToBoxes[TraditionalForm[-x^2 (x + 1)]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{-, SuperscriptBox[x, 2]}],  , RowBox[{(, RowBox[{x, +, 1}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[Times[-3, x - 4, x + 2]]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{-, 3}],  , RowBox[{(, RowBox[{x, -, 4}], )}],  , RowBox[{(, RowBox[{x, +, 2}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// A negative rational sets its minus sign before the fraction bar in
  /// TraditionalForm, as in StandardForm, not in the numerator.
  /// `¬` parenthesizes an operand that binds looser than it — an `∨`, an
  /// `⇒` or an `⊻` — but not a literal it binds tighter than.
  #[test]
  fn traditional_form_not_parenthesizes_looser_operands() {
    assert_case(
      r#"ToBoxes[TraditionalForm[!(a || b)]]"#,
      r#"TagBox[FormBox[RowBox[{¬, RowBox[{(, RowBox[{a, ∨, b}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[!Xor[a, b]]]"#,
      r#"TagBox[FormBox[RowBox[{¬, RowBox[{(, RowBox[{a, ⊻, b}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[!Implies[a, b]]]"#,
      "TagBox[FormBox[RowBox[{¬, RowBox[{(, RowBox[{a, \u{F523}, b}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]",
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[!a && b]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{¬, a}], ∧, b}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// A string subscript (`Subscript[S, "B"]`) ranks a sum's term by the
  /// letter it shows, not by the quote its box string starts with, so
  /// `a …` still leads a term in `S_B` and `S_C`.
  #[test]
  fn traditional_form_sum_orders_string_subscripts_by_their_letters() {
    assert_case(
      r#"ToBoxes[TraditionalForm[S (Subscript[S, w] - 4 R^2) a + 2 R Subscript[S, "B"] Subscript[S, "C"]]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{a,  , S,  , RowBox[{(, RowBox[{SubscriptBox[S, w], -, RowBox[{4,  , SuperscriptBox[R, 2]}]}], )}]}], +, RowBox[{2,  , R,  , SubscriptBox[S, "B"],  , SubscriptBox[S, "C"]}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    // A quoted subscript still sorts with its letter case: `A` before `b`.
    assert_case(
      r#"ToBoxes[TraditionalForm[x Subscript[y, "A"] + b z]]"#,
      r#"TagBox[FormBox[RowBox[{RowBox[{x,  , SubscriptBox[y, "A"]}], +, RowBox[{b,  , z}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// A rational coefficient of a lightly boxed sum folds into one stacked
  /// fraction in TraditionalForm, as in TeXForm; a heavily boxed sum keeps
  /// the coefficient in front.
  #[test]
  fn traditional_form_light_sum_over_number_is_one_fraction() {
    assert_case(
      r#"ToBoxes[TraditionalForm[(n - 1)/3]]"#,
      r#"TagBox[FormBox[FractionBox[RowBox[{n, -, 1}], 3], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[(a + b)/2]]"#,
      r#"TagBox[FormBox[FractionBox[RowBox[{a, +, b}], 2], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[(p^2 - r^2)/2]]"#,
      r#"TagBox[FormBox[RowBox[{FractionBox[1, 2],  , RowBox[{(, RowBox[{SuperscriptBox[p, 2], -, SuperscriptBox[r, 2]}], )}]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  #[test]
  fn traditional_form_negative_rational_sign_precedes_the_bar() {
    assert_case(
      r#"ToBoxes[TraditionalForm[-5/2]]"#,
      r#"TagBox[FormBox[RowBox[{-, FractionBox[5, 2]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[{-1/3, 2/7}]]"#,
      r#"TagBox[FormBox[RowBox[{{, RowBox[{RowBox[{-, FractionBox[1, 3]}], ,, FractionBox[2, 7]}], }}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[-123456789012345678901234567891/7]]"#,
      r#"TagBox[FormBox[RowBox[{-, FractionBox[123456789012345678901234567891, 7]}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// `Mod[m, n]` is the infix `m mod n` in TraditionalForm, with a product
  /// or sum operand in parentheses, and reads back as the `Mod` call.
  #[test]
  fn traditional_form_mod_is_infix() {
    assert_case(
      r#"ToBoxes[TraditionalForm[Mod[x, 7]]]"#,
      r#"TagBox[FormBox[TemplateBox[{x, 7}, Mod], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[Mod[2 x, m]]]"#,
      r#"TagBox[FormBox[TemplateBox[{RowBox[{(, RowBox[{2,  , x}], )}], m}, Mod], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[Mod[x, a + b]]]"#,
      r#"TagBox[FormBox[TemplateBox[{x, RowBox[{(, RowBox[{a, +, b}], )}]}, Mod], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToExpression["\!\(\*FormBox[RowBox[{RowBox[{\"(\", RowBox[{\"2\", \" \", \"x\"}], \")\"}], \"mod\", \"7\"}], TraditionalForm]\)"]"#,
      r#"Mod[2*x, 7]"#,
    );
  }

  /// A held `Exp[…]` raised to a power is `exp^n(x)` in TraditionalForm,
  /// like `sin^n(x)`.
  #[test]
  fn traditional_form_power_of_exp_is_parenthesized() {
    assert_case(
      r#"ToBoxes[TraditionalForm[HoldForm[Exp[x]^n]]]"#,
      r#"TagBox[FormBox[TagBox[RowBox[{SuperscriptBox[exp, n], (, x, )}], HoldForm], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
    assert_case(
      r#"ToBoxes[TraditionalForm[HoldForm[Sin[x]^n]]]"#,
      r#"TagBox[FormBox[TagBox[RowBox[{SuperscriptBox[sin, n], (, x, )}], HoldForm], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// A large operator's operand, base or neighbor is parenthesized the way
  /// WL does, so the typeset formula reads as the expression it came from:
  /// a sum of terms under `∑`/`∏`, a `∑` raised to a power or followed by
  /// another factor, and an integral as an outer integral's integrand.
  #[test]
  fn traditional_form_parenthesizes_large_operators() {
    let boxes = |code: &str| {
      woxi::interpret(&format!(
        "ToString[ToBoxes[TraditionalForm[HoldForm[{code}]]], InputForm]"
      ))
      .unwrap()
    };
    assert!(boxes("Sum[a[n] + b[n], {n, 0, Infinity}]").contains(
      r#""∞"], RowBox[{"(", RowBox[{RowBox[{"a", "(", "n", ")"}], "+""#
    ));
    assert!(
      boxes("Product[1 + 1/k^2, {k, 1, Infinity}]")
        .contains(r#""∞"], RowBox[{"(", RowBox[{"1", "+", FractionBox"#)
    );
    assert!(boxes("Sum[a[k], {k, 1, n}]^2").contains(
      r#"SuperscriptBox[RowBox[{"(", RowBox[{UnderoverscriptBox["∑""#
    ));
    // Only the first of two summed factors needs the parentheses.
    let product = boxes("Sum[a[k], {k, 1, n}] Sum[b[k], {k, 1, n}]");
    assert!(product.starts_with(
      r#"TagBox[FormBox[TagBox[RowBox[{RowBox[{"(", RowBox[{UnderoverscriptBox["∑""#
    ));
    assert_eq!(
      product
        .matches(r#""(", RowBox[{UnderoverscriptBox"#)
        .count(),
      1
    );
    assert!(
      boxes("Integrate[Integrate[f[x, y], {y, 0, 1}], {x, 0, 1}]")
        .contains(r#""1"], " ", RowBox[{"(", RowBox[{SubsuperscriptBox["∫""#)
    );
  }

  /// A held `-a x` sets its sign in front of the product, not as a
  /// parenthesized `(-a)` factor.
  #[test]
  fn traditional_form_leading_negated_factor() {
    assert_case(
      r#"ToBoxes[TraditionalForm[HoldForm[Exp[-a x]]]]"#,
      r#"TagBox[FormBox[TagBox[RowBox[{exp, (, RowBox[{RowBox[{-, a}],  , x}], )}], HoldForm], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// Box text of `TraditionalForm[HoldForm[code]]`, as wolframscript writes
  /// it with `ToString[ToBoxes[…], InputForm]`.
  fn held_traditional_boxes(code: &str) -> String {
    let full = woxi::interpret(&format!(
      "ToString[ToBoxes[TraditionalForm[HoldForm[{code}]]], InputForm]"
    ))
    .unwrap();
    let prefix = "TagBox[FormBox[TagBox[";
    let suffix =
      ", HoldForm], TraditionalForm], TraditionalForm, Editable -> True]";
    assert!(
      full.starts_with(prefix) && full.ends_with(suffix),
      "unexpected wrapper: {full}"
    );
    full[prefix.len()..full.len() - suffix.len()].to_string()
  }

  /// A product whose factors are themselves quotients sets as one fraction:
  /// what the inner products have under their bars joins the outer
  /// denominator, and an inner numerator of several factors stays grouped
  /// in parentheses (the Einstein field equations' `(8 π G) T(μ, ν)/c⁴`).
  #[test]
  fn traditional_form_merges_nested_quotients_into_one_fraction() {
    assert_eq!(
      held_traditional_boxes("(8 Pi G/c^4) T[m, n]"),
      r#"FractionBox[RowBox[{RowBox[{"(", RowBox[{"8", " ", "π", " ", "G"}], ")"}], " ", RowBox[{"T", "(", RowBox[{"m", ",", "n"}], ")"}]}], SuperscriptBox["c", "4"]]"#
    );
    assert_eq!(
      held_traditional_boxes("(a/b) (c/d)"),
      r#"FractionBox[RowBox[{"a", " ", "c"}], RowBox[{"b", " ", "d"}]]"#
    );
    assert_eq!(
      held_traditional_boxes("(a/(b c)) (d/(e f))"),
      r#"FractionBox[RowBox[{"a", " ", "d"}], RowBox[{RowBox[{"(", RowBox[{"b", " ", "c"}], ")"}], " ", RowBox[{"(", RowBox[{"e", " ", "f"}], ")"}]}]]"#
    );
    // The sign of a leading quotient goes in front of the whole fraction.
    assert_eq!(
      held_traditional_boxes("-(h^2/(2 m)) d"),
      r#"RowBox[{"-", FractionBox[RowBox[{SuperscriptBox["h", "2"], " ", "d"}], RowBox[{"2", " ", "m"}]]}]"#
    );
    assert_eq!(
      held_traditional_boxes("-a/b"),
      r#"RowBox[{"-", FractionBox["a", "b"]}]"#
    );
    // `1/b` is `Power[b, -1]`: no `1` is left over as a factor.
    assert_eq!(
      held_traditional_boxes("(1/b) c"),
      r#"FractionBox["c", "b"]"#
    );
    assert_eq!(
      held_traditional_boxes("(a/b)/c"),
      r#"FractionBox["a", RowBox[{"b", " ", "c"}]]"#
    );
    // A nested product without a denominator keeps its parentheses.
    assert_eq!(
      held_traditional_boxes("a (b c)"),
      r#"RowBox[{"a", " ", RowBox[{"(", RowBox[{"b", " ", "c"}], ")"}]}]"#
    );
  }

  /// `±x` and `∓x` typeset as their sign glyph in front of the operand (a
  /// sum operand parenthesized), and `PlusMinus[a, b]` as the infix `a ± b`,
  /// bracketed as a factor of a product.
  #[test]
  fn traditional_form_plus_minus_uses_its_glyph() {
    assert_eq!(
      held_traditional_boxes("±2 Sin[x]"),
      r#"RowBox[{RowBox[{"±", "2"}], " ", RowBox[{"sin", "(", "x", ")"}]}]"#
    );
    assert_eq!(
      held_traditional_boxes("MinusPlus[a + b]"),
      r#"RowBox[{"∓", RowBox[{"(", RowBox[{"a", "+", "b"}], ")"}]}]"#
    );
    assert_eq!(
      held_traditional_boxes("PlusMinus[a, b] c"),
      r#"RowBox[{RowBox[{"(", RowBox[{"a", "±", "b"}], ")"}], " ", "c"}]"#
    );
  }

  /// `DisplayForm[boxes]` inside a TraditionalForm layout draws its boxes,
  /// not the `RowBox[…]` call that spells them.
  #[test]
  fn traditional_form_grid_draws_display_form_boxes() {
    let svg = woxi::interpret(
      r#"ExportString[TraditionalForm[Grid[{{"L = ", DisplayForm[RowBox[{"(", FractionBox["a", "2"], ")"}]]}}]], "SVG"]"#,
    )
    .unwrap();
    assert!(!svg.contains("RowBox"), "{svg}");
    assert!(!svg.contains("FractionBox"), "{svg}");
  }

  /// A derivative sets the differentiated expression over the bar,
  /// `∂ψ(x, t)/∂t`, and only falls back to the operator form `∂/∂x (…)`
  /// for a derivand that is itself two-dimensional.
  #[test]
  fn traditional_form_derivative_puts_the_derivand_on_top() {
    assert_eq!(
      held_traditional_boxes("D[f[x, t], t]"),
      r#"FractionBox[RowBox[{"∂", RowBox[{"f", "(", RowBox[{"x", ",", "t"}], ")"}]}], RowBox[{"∂", "t"}], MultilineFunction -> None]"#
    );
    assert_eq!(
      held_traditional_boxes("D[a b, x]"),
      r#"FractionBox[RowBox[{"∂", RowBox[{"(", RowBox[{"a", " ", "b"}], ")"}]}], RowBox[{"∂", "x"}], MultilineFunction -> None]"#
    );
    assert_eq!(
      held_traditional_boxes("D[f[x, y], {x, 2}, y]"),
      "FractionBox[RowBox[{SuperscriptBox[\"∂\", \"3\"], RowBox[{\"f\", \"(\", RowBox[{\"x\", \",\", \"y\"}], \")\"}]}], RowBox[{RowBox[{\"∂\", SuperscriptBox[\"x\", \"2\"]}], \"\u{2009}\", RowBox[{\"∂\", \"y\"}]}], MultilineFunction -> None]"
    );
    assert_eq!(
      held_traditional_boxes("D[1/x, x]"),
      r#"TagBox[RowBox[{FractionBox["∂", RowBox[{"∂", "x"}]], FractionBox["1", "x"]}], D]"#
    );
    assert_eq!(
      held_traditional_boxes("D[Exp[x] + 1, x]"),
      r#"TagBox[RowBox[{FractionBox["∂", RowBox[{"∂", "x"}]], RowBox[{"(", RowBox[{RowBox[{"exp", "(", "x", ")"}], "+", "1"}], ")"}]}], D]"#
    );
  }

  /// A built-in that is no mathematical function keeps its StandardForm
  /// brackets in TraditionalForm, and a constant used as a head typesets
  /// as its glyph.
  #[test]
  fn traditional_form_heads_of_unknown_calls() {
    assert_eq!(
      held_traditional_boxes("FractionalD[f[t], {t, 1/2}]"),
      r#"RowBox[{"FractionalD", "[", RowBox[{RowBox[{"f", "(", "t", ")"}], ",", RowBox[{"{", RowBox[{"t", ",", FractionBox["1", "2"]}], "}"}]}], "]"}]"#
    );
    assert_eq!(
      held_traditional_boxes("Length[x]"),
      r#"RowBox[{"Length", "[", "x", "]"}]"#
    );
    assert_eq!(
      held_traditional_boxes("f[x]"),
      r#"RowBox[{"f", "(", "x", ")"}]"#
    );
    assert_eq!(
      held_traditional_boxes("E[x]"),
      "RowBox[{\"\u{F74D}\", \"(\", \"x\", \")\"}]"
    );
  }

  /// TraditionalForm orders the terms of a sum as wolframscript's
  /// `TraditionalFormDump`ordplus` does: by the variables of each term and
  /// their powers, known functions (sin, cos, tan, log, …) in a fixed order
  /// after plain variables, numbers last, and a two-term sum not leading
  /// with its negative term. (Demonstration NewtonsMethod looks its
  /// functions up by their `ToString[f, TraditionalForm]` text.)
  #[test]
  fn traditional_form_sum_order() {
    let boxes = |code: &str| {
      woxi::interpret(&format!(
        "ToString[ToBoxes[{code}, TraditionalForm], InputForm]"
      ))
      .unwrap()
    };
    let cases = [
      (
        "3 Cos[x] + Sin[x]",
        r#"FormBox[RowBox[{RowBox[{"sin", "(", "x", ")"}], "+", RowBox[{"3", " ", RowBox[{"cos", "(", "x", ")"}]}]}], TraditionalForm]"#,
      ),
      (
        "Cos[9 x] + 5 x - 2",
        r#"FormBox[RowBox[{RowBox[{"5", " ", "x"}], "+", RowBox[{"cos", "(", RowBox[{"9", " ", "x"}], ")"}], "-", "2"}], TraditionalForm]"#,
      ),
      (
        "Cos[x] - x^4",
        r#"FormBox[RowBox[{RowBox[{"cos", "(", "x", ")"}], "-", SuperscriptBox["x", "4"]}], TraditionalForm]"#,
      ),
      (
        "Sin[12 x] - x^2 + 3",
        r#"FormBox[RowBox[{RowBox[{"-", RowBox[{SuperscriptBox["x", "2"]}]}], "+", RowBox[{"sin", "(", RowBox[{"12", " ", "x"}], ")"}], "+", "3"}], TraditionalForm]"#,
      ),
      (
        "1 + x + x^2 + x^3",
        r#"FormBox[RowBox[{SuperscriptBox["x", "3"], "+", SuperscriptBox["x", "2"], "+", "x", "+", "1"}], TraditionalForm]"#,
      ),
      (
        "Sin[x] + Cos[x] + Tan[x]",
        r#"FormBox[RowBox[{RowBox[{"sin", "(", "x", ")"}], "+", RowBox[{"cos", "(", "x", ")"}], "+", RowBox[{"tan", "(", "x", ")"}]}], TraditionalForm]"#,
      ),
      (
        "x^(1/2) + x^2 + 1",
        r#"FormBox[RowBox[{SuperscriptBox["x", "2"], "+", SqrtBox["x"], "+", "1"}], TraditionalForm]"#,
      ),
      (
        "x^n + x^2",
        r#"FormBox[RowBox[{SuperscriptBox["x", "n"], "+", SuperscriptBox["x", "2"]}], TraditionalForm]"#,
      ),
      // Powers of a parenthesized (shifted) variable rank by their
      // exponent too, as a Taylor expansion about a point is written.
      (
        "3 + 12 (x - 1) + 14 (x - 1)^2 + 2 (x - 1)^4",
        r#"FormBox[RowBox[{RowBox[{"2", " ", SuperscriptBox[RowBox[{"(", RowBox[{"x", "-", "1"}], ")"}], "4"]}], "+", RowBox[{"14", " ", SuperscriptBox[RowBox[{"(", RowBox[{"x", "-", "1"}], ")"}], "2"]}], "+", RowBox[{"12", " ", RowBox[{"(", RowBox[{"x", "-", "1"}], ")"}]}], "+", "3"}], TraditionalForm]"#,
      ),
      (
        "1 - x",
        r#"FormBox[RowBox[{"1", "-", "x"}], TraditionalForm]"#,
      ),
      // Terms that tie on their variables go by the value of their
      // numerals, not their text: t₈ before t₅₇ before t₂₃₉.
      (
        "6 Subscript[t, 8] + 2 Subscript[t, 57] + Subscript[t, 239]",
        r#"FormBox[RowBox[{RowBox[{"6", " ", SubscriptBox["t", "8"]}], "+", RowBox[{"2", " ", SubscriptBox["t", "57"]}], "+", SubscriptBox["t", "239"]}], TraditionalForm]"#,
      ),
      (
        "12 Subscript[t, 18] + 8 Subscript[t, 57] - 5 Subscript[t, 239]",
        r#"FormBox[RowBox[{RowBox[{"12", " ", SubscriptBox["t", "18"]}], "+", RowBox[{"8", " ", SubscriptBox["t", "57"]}], "-", RowBox[{"5", " ", SubscriptBox["t", "239"]}]}], TraditionalForm]"#,
      ),
      (
        "-1 - x",
        r#"FormBox[RowBox[{RowBox[{"-", RowBox[{"x"}]}], "-", "1"}], TraditionalForm]"#,
      ),
      (
        "-2 x - 1",
        r#"FormBox[RowBox[{RowBox[{"-", RowBox[{RowBox[{"2"}], " ", "x"}]}], "-", "1"}], TraditionalForm]"#,
      ),
      (
        "1 - x - y",
        r#"FormBox[RowBox[{RowBox[{"-", RowBox[{"x"}]}], "-", "y", "+", "1"}], TraditionalForm]"#,
      ),
      (
        "1 + I x",
        "FormBox[RowBox[{\"1\", \"+\", RowBox[{\"\u{F74E}\", \" \", \"x\"}]}], TraditionalForm]",
      ),
      // A held sum keeps the order it was written in.
      (
        "HoldForm[1 + x + x^2]",
        r#"FormBox[TagBox[RowBox[{"1", "+", "x", "+", SuperscriptBox["x", "2"]}], HoldForm], TraditionalForm]"#,
      ),
      (
        "HoldForm[-2 x + 1]",
        r#"FormBox[TagBox[RowBox[{RowBox[{RowBox[{"-", "2"}], " ", "x"}], "+", "1"}], HoldForm], TraditionalForm]"#,
      ),
      // The minus of a product goes on its first factor.
      (
        "-x Sin[x]",
        r#"FormBox[RowBox[{RowBox[{"-", "x"}], " ", RowBox[{"sin", "(", "x", ")"}]}], TraditionalForm]"#,
      ),
      (
        "-2/3 x",
        r#"FormBox[RowBox[{"-", FractionBox[RowBox[{"2", " ", "x"}], "3"]}], TraditionalForm]"#,
      ),
    ];
    for (code, expected) in cases {
      assert_eq!(boxes(code), expected, "{code}");
    }
    assert_eq!(
      woxi::interpret("MakeBoxes[x^2 - 1, TraditionalForm]").unwrap(),
      "RowBox[{SuperscriptBox[x, 2], -, 1}]"
    );
    assert_eq!(
      woxi::interpret(
        "ToString[3 Cos[x] + Sin[x], TraditionalForm] === \
         \"\\!\\(\\*FormBox[RowBox[{RowBox[{\\\"sin\\\", \\\"(\\\", \
         \\\"x\\\", \\\")\\\"}], \\\"+\\\", RowBox[{\\\"3\\\", \\\" \\\", \
         RowBox[{\\\"cos\\\", \\\"(\\\", \\\"x\\\", \\\")\\\"}]}]}], \
         TraditionalForm]\\)\""
      )
      .unwrap(),
      "True"
    );
  }

  /// Terms that `ordplus` cannot tell apart (the same variable to the same
  /// power) go by their boxes less the numeric coefficient, and a
  /// reciprocal of a sum counts as a negative power: partial fractions read
  /// `1/x`, `1/(x + 2)`, `1/(x - 1)` whatever their numerators are.
  #[test]
  fn traditional_form_orders_partial_fractions_by_denominator() {
    let order = |code: &str| {
      let boxes = woxi::interpret(&format!(
        "ToString[ToBoxes[{code}, TraditionalForm], InputForm]"
      ))
      .unwrap();
      // The denominators, in the order they are set.
      let mut found: Vec<(usize, &str)> = Vec::new();
      for (name, needle) in [
        ("x^2", r#"SuperscriptBox["x", "2"]"#),
        ("x", r#"" ", "x"}]"#),
        ("x+2", r#"RowBox[{"x", "+", "2"}]"#),
        ("x-1", r#"RowBox[{"x", "-", "1"}]"#),
        ("x+3", r#"RowBox[{"x", "+", "3"}]"#),
      ] {
        if let Some(at) = boxes.find(needle) {
          found.push((at, name));
        }
      }
      found.sort_unstable();
      found.into_iter().map(|(_, n)| n).collect::<Vec<_>>()
    };
    assert_eq!(order("2/(x - 1) + 3/(x + 2)"), ["x+2", "x-1"]);
    assert_eq!(
      order("-1/(2 x) + 2/(x - 1) - 3/(2 (x + 2))"),
      ["x", "x+2", "x-1"]
    );
    assert_eq!(
      order("-1/(2 x^2) - 11/(4 x) + 2/(x - 1) + 3/(4 (x + 2))"),
      ["x^2", "x", "x+2", "x-1"]
    );
    assert_eq!(order("2/(x - 1) + 3/(x + 3) + 4"), ["x+3", "x-1"]);
    assert_eq!(
      order("1/(x - 1) + 1/(x + 2) + 1/(x + 3)"),
      ["x+2", "x+3", "x-1"]
    );
    // The numerators play no part.
    assert_eq!(order("7/(x - 1) + 1/(5 (x + 3))"), ["x+3", "x-1"]);
    assert_eq!(
      woxi::interpret(
        "ToString[ToBoxes[Apart[(5 x + 1)/((x - 1) (x + 2))], \
         TraditionalForm], InputForm]"
      )
      .unwrap(),
      r#"FormBox[RowBox[{FractionBox["3", RowBox[{"x", "+", "2"}]], "+", FractionBox["2", RowBox[{"x", "-", "1"}]]}], TraditionalForm]"#
    );
  }

  /// A `Piecewise` operand of a relation or sum is parenthesized.
  #[test]
  fn traditional_form_parenthesizes_piecewise_operand() {
    let boxes =
      held_traditional_boxes("Abs[x] == Piecewise[{{-x, x < 0}, {x, x >= 0}}]");
    assert!(
      boxes.contains(r#""=", RowBox[{"(", TagBox[GridBox"#),
      "{boxes}"
    );
    let boxes = held_traditional_boxes("y + Piecewise[{{1, x > 0}}, 0]");
    assert!(
      boxes.contains(r#""+", RowBox[{"(", TagBox[GridBox"#),
      "{boxes}"
    );
  }

  /// Binomials stack their arguments, hypergeometric functions are written
  /// `ₚF_q(a…; b…; z)`, and the vector-calculus operators keep their
  /// coordinate list as the subscript of `∇`.
  #[test]
  fn traditional_form_special_function_notation() {
    assert_eq!(
      held_traditional_boxes("Binomial[n, k]"),
      r#"RowBox[{"(", GridBox[{{"n"}, {"k"}}], ")"}]"#
    );
    assert_eq!(
      held_traditional_boxes("HypergeometricPFQ[{a, b}, {c, d}, x]"),
      r#"RowBox[{RowBox[{SubscriptBox["", "2"], SubscriptBox["F", "2"]}], "(", RowBox[{"a", ",", "b", ";", "c", ",", "d", ";", "x"}], ")"}]"#
    );
    assert_eq!(
      held_traditional_boxes("Hypergeometric0F1[a, x]"),
      r#"RowBox[{RowBox[{SubscriptBox["", "0"], SubscriptBox["F", "1"]}], "(", RowBox[{";", "a", ";", "x"}], ")"}]"#
    );
    assert_eq!(
      held_traditional_boxes("Div[g, {x, y}]"),
      r#"RowBox[{SubscriptBox["∇", RowBox[{"{", RowBox[{"x", ",", "y"}], "}"}]], "⋅", "g"}]"#
    );
    assert_eq!(
      held_traditional_boxes("Laplacian[a + b, {x, y}]"),
      r#"RowBox[{SubsuperscriptBox["∇", RowBox[{"{", RowBox[{"x", ",", "y"}], "}"}], "2"], RowBox[{"(", RowBox[{"a", "+", "b"}], ")"}]}]"#
    );
  }

  /// The angular-momentum coupling symbols have their own notation: a
  /// Clebsch–Gordan coefficient is the bracket `⟨j₁ j₂ m₁ m₂ | j₁ j₂ j m⟩`,
  /// a 3-j symbol stacks momenta over projections in parentheses and a 6-j
  /// symbol its two triples in braces.
  #[test]
  fn traditional_form_angular_momentum_coupling_notation() {
    assert_eq!(
      held_traditional_boxes("ClebschGordan[{a, b}, {c, d}, {e, f}]"),
      "RowBox[{\"\u{2329}\", RowBox[{\"a\", \" \", \"c\", \" \", \"b\", \" \", \"d\"}], \
       \"\u{F432}\", RowBox[{\"a\", \" \", \"c\", \" \", \"e\", \" \", \"f\"}], \
       \"\u{232A}\"}]"
    );
    assert_eq!(
      held_traditional_boxes("ClebschGordan[{2, 1}, {3/2, 1/2}, {5/2, 3/2}]"),
      "RowBox[{\"\u{2329}\", RowBox[{\"2\", \" \", FractionBox[\"3\", \"2\"], \" \", \
       \"1\", \" \", FractionBox[\"1\", \"2\"]}], \"\u{F432}\", RowBox[{\"2\", \" \", \
       FractionBox[\"3\", \"2\"], \" \", FractionBox[\"5\", \"2\"], \" \", \
       FractionBox[\"3\", \"2\"]}], \"\u{232A}\"}]"
    );
    assert_eq!(
      held_traditional_boxes("ThreeJSymbol[{a, b}, {c, d}, {e, f}]"),
      r#"RowBox[{"(", GridBox[{{"a", "c", "e"}, {"b", "d", "f"}}], ")"}]"#
    );
    assert_eq!(
      held_traditional_boxes("SixJSymbol[{a, b, c}, {d, e, f}]"),
      r#"RowBox[{"{", GridBox[{{"a", "b", "c"}, {"d", "e", "f"}}], "}"}]"#
    );
    // Any other argument shape is not that notation.
    assert!(
      held_traditional_boxes("ClebschGordan[a, b, c]")
        .contains("ClebschGordan")
    );
  }

  /// `InputForm[expr]` keeps its one-line text inside TraditionalForm: the
  /// fraction stays `1/2` and no `InputForm[…]` call is typeset.
  #[test]
  fn traditional_form_keeps_input_form_text() {
    assert_eq!(
      held_traditional_boxes("InputForm[1/2]"),
      r#"InterpretationBox[StyleBox["1/2", ShowStringCharacters -> True, NumberMarks -> True], InputForm[1/2], Editable -> True, AutoDelete -> True]"#
    );
    assert_eq!(
      held_traditional_boxes("Row[{a, InputForm[x^2]}]"),
      r#"TemplateBox[{"a", InterpretationBox[StyleBox["x^2", ShowStringCharacters -> True, NumberMarks -> True], InputForm[x^2], Editable -> True, AutoDelete -> True]}, "RowDefault"]"#
    );
  }

  /// `a ≈ b` is typeset infix in TraditionalForm, not as `TildeTilde[a, b]`
  /// (the Gregory Series demo labels its plot with a held `π/4 ≈ Sum[…]`).
  #[test]
  fn traditional_form_tilde_tilde_is_infix() {
    assert_case(
      r#"ToBoxes[TraditionalForm[a ≈ b]]"#,
      r#"TagBox[FormBox[RowBox[{a, ≈, b}], TraditionalForm], TraditionalForm, Editable -> True]"#,
    );
  }

  /// A `Plus` term with a negative coefficient boxes as `- <positive>`, the
  /// way wolframscript does (`RowBox[{a, -, RowBox[{2.5, " ", b}]}]`), not as
  /// `+ -2.5 b`.
  #[test]
  fn boxes_join_negative_coefficients_with_a_minus() {
    assert_case(
      "ToString[TraditionalForm[a - 2.5 b]]",
      r#"DisplayForm[FormBox[RowBox[{a, -, RowBox[{2.5, , b}]}], TraditionalForm]]"#,
    );
    assert_case(
      "ToString[TraditionalForm[x - y]]",
      "DisplayForm[FormBox[RowBox[{x, -, y}], TraditionalForm]]",
    );
    // A positive term still joins with `+`.
    assert_case(
      "ToString[TraditionalForm[x + 3 y]]",
      r#"DisplayForm[FormBox[RowBox[{x, +, RowBox[{3, , y}]}], TraditionalForm]]"#,
    );
  }

  /// `ToString[real, TraditionalForm]` keeps every digit of a machine real
  /// in its box, as wolframscript does; only a typeset display rounds it.
  #[test]
  fn to_string_traditional_form_keeps_machine_real_digits() {
    assert_case(
      "ToString[0.7967806891350713, TraditionalForm]",
      "DisplayForm[FormBox[0.7967806891350713`, TraditionalForm]]",
    );
    assert_case(
      "ToString[{15.840646417884168, 1/2}, TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{{, RowBox[{15.840646417884168`, ,, FractionBox[1, 2]}], }}], TraditionalForm]]",
    );
  }

  /// A label built from such a string is typeset the way a front end shows
  /// it: a machine real at 6 significant digits, an arbitrary-precision one
  /// at its precision.
  #[test]
  fn traditional_form_string_label_draws_rounded_numbers() {
    let svg = woxi::interpret(
      "ExportString[Graphics[Text[Row[{\"green area = \", \
       ToString[0.7967806891350713, TraditionalForm]}]]], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("green area = 0.796781<"), "{svg}");
    let svg = woxi::interpret(
      "ExportString[Graphics[Text[ToString[5.9`4 t^2 - 0.2`4 t, \
       TraditionalForm]]], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains(">5.900 <"), "{svg}");
    assert!(svg.contains("- 0.2000 <"), "{svg}");
  }

  /// `ToString[TraditionalForm[real]]` keeps the same digits as
  /// `ToString[real, TraditionalForm]`.
  #[test]
  fn to_string_of_traditional_form_keeps_machine_real_digits() {
    assert_case(
      "ToString[TraditionalForm[14.63251179826539]]",
      "DisplayForm[FormBox[14.63251179826539`, TraditionalForm]]",
    );
    assert_case(
      "ToString[TraditionalForm[{0.7967806891350713, x}]]",
      "DisplayForm[FormBox[RowBox[{{, RowBox[{0.7967806891350713`, ,, x}], }}], TraditionalForm]]",
    );
  }

  /// A number-display form fixes its own digits.
  #[test]
  fn to_string_traditional_form_keeps_number_form_digits() {
    for code in [
      "ToString[NumberForm[1.23456789, 9], TraditionalForm]",
      "ToString[TraditionalForm[NumberForm[1.23456789, 9]]]",
    ] {
      let out = woxi::interpret(code).unwrap();
      assert!(out.contains("1.23456789"), "{code}: {out}");
    }
  }

  /// A sum whose later term has a negative rational coefficient sets that
  /// term with a minus sign, not as `+ (-1 π)/4`.
  #[test]
  fn traditional_form_sum_with_negative_rational_term() {
    assert_case(
      "ToString[1 - Pi/4, TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{1, -, FractionBox[π, 4]}], TraditionalForm]]",
    );
    assert_case(
      "ToString[a - 2 b/3, TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{a, -, FractionBox[RowBox[{2,  , b}], 3]}], TraditionalForm]]",
    );
  }

  /// Numeric constants such as `π` and `√3` are not explicit numbers in
  /// TraditionalForm's term order: they rank by their box among the other
  /// terms of power 0, so a plot label of `6 π/(8 π + 3 √3)` reads as
  /// Wolfram sets it. In a sum of constants alone an explicit number ranks
  /// by its box too and stays first: `(4 + √3)^2` in a stored Demonstration
  /// output.
  #[test]
  fn traditional_form_sum_orders_numeric_constants_before_numbers() {
    assert_case(
      "ToString[3 Sqrt[3] + 8 Pi, TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{RowBox[{8,  , π}], +, RowBox[{3,  , SqrtBox[3]}]}], TraditionalForm]]",
    );
    assert_case(
      "ToString[6 Pi/(3 Sqrt[3] + 8 Pi), TraditionalForm]",
      "DisplayForm[FormBox[FractionBox[RowBox[{6,  , π}], RowBox[{RowBox[{8,  , π}], +, RowBox[{3,  , SqrtBox[3]}]}]], TraditionalForm]]",
    );
    assert_case(
      "ToString[1 + Pi, TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{1, +, π}], TraditionalForm]]",
    );
    assert_case(
      "ToString[1 + Sqrt[2], TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{1, +, SqrtBox[2]}], TraditionalForm]]",
    );
  }

  /// A complex number in a larger sum is one parenthesized term, subtracted
  /// when its real part is negative, like a complex coefficient: `x + (2 +
  /// 3 i)`, `x - (2 - 3 i)`. A sum that is only a complex number is not.
  #[test]
  fn traditional_form_sum_with_complex_constant_term() {
    assert_case(
      "ToString[x + (2 + 3 I), TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{x, +, RowBox[{(, RowBox[{2, +, RowBox[{3,  , \u{F74E}}]}], )}]}], TraditionalForm]]",
    );
    assert_case(
      "ToString[z^3 + (-1 + I) z + (-1 + I), TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{SuperscriptBox[z, 3], -, RowBox[{RowBox[{(, RowBox[{1, -, \u{F74E}}], )}],  , z}], -, RowBox[{(, RowBox[{1, -, \u{F74E}}], )}]}], TraditionalForm]]",
    );
    assert_case(
      "ToString[x^2 + (-2.5 + 3 I), TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{SuperscriptBox[x, 2], -, RowBox[{(, RowBox[{2.5`, -, RowBox[{3.`,  , \u{F74E}}]}], )}]}], TraditionalForm]]",
    );
    assert_case(
      "ToString[2 + 3 I, TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{2, +, RowBox[{3,  , \u{F74E}}]}], TraditionalForm]]",
    );
    assert_case(
      "ToString[x - 2 I, TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{x, -, RowBox[{2,  , \u{F74E}}]}], TraditionalForm]]",
    );
  }

  /// A machine complex number keeps its `0.` real part, so in a larger sum
  /// it is one parenthesized term too, subtracted when its imaginary part
  /// is negative: `z - (0. + 0.2 i)`, not `z + 0. - 0.2 i`. A negated one
  /// with a nonzero real part stays parenthesized as well. (Seen in a
  /// Demonstration's stored TraditionalForm snapshots.)
  #[test]
  fn traditional_form_sum_with_machine_complex_zero_real_part() {
    assert_case(
      "ToString[z + Complex[0., -0.2], TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{z, -, RowBox[{(, RowBox[{0.`, +, RowBox[{0.2`,  , \u{F74E}}]}], )}]}], TraditionalForm]]",
    );
    assert_case(
      "ToString[z + Complex[0., 0.2], TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{z, +, RowBox[{(, RowBox[{0.`, +, RowBox[{0.2`,  , \u{F74E}}]}], )}]}], TraditionalForm]]",
    );
    assert_case(
      "ToString[z + Complex[-0.04, -0.1], TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{z, -, RowBox[{(, RowBox[{0.04`, +, RowBox[{0.1`,  , \u{F74E}}]}], )}]}], TraditionalForm]]",
    );
    assert_case(
      "ToString[z + Complex[0.04, 0.], TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{z, +, RowBox[{(, RowBox[{0.04`, +, RowBox[{0.`,  , \u{F74E}}]}], )}]}], TraditionalForm]]",
    );
    assert_case(
      "ToString[(z - Complex[0., 0.2])^3, TraditionalForm]",
      "DisplayForm[FormBox[SuperscriptBox[RowBox[{(, RowBox[{z, -, RowBox[{(, RowBox[{0.`, +, RowBox[{0.2`,  , \u{F74E}}]}], )}]}], )}], 3], TraditionalForm]]",
    );
    // A lone machine complex number is not parenthesized.
    assert_case(
      "ToString[Complex[0., -0.2], TraditionalForm]",
      "DisplayForm[FormBox[RowBox[{0.`, -, RowBox[{0.2`,  , \u{F74E}}]}], TraditionalForm]]",
    );
  }

  // A balanced `(...)` group inside box-notation is taken as a
  // single unit by the surrounding operator. wolframscript:
  // `\(x \/ (y + z)\)` → `FractionBox["x", RowBox[{"(", RowBox[{"y",
  // "+", "z"}], ")"}]]`. Regression for mathics
  // makeboxes_tests.yaml `FractionBox bracket` row.
  #[test]
  fn box_form_fraction_with_paren_group() {
    assert_case(
      r#"\(x \/ (y + z)\)"#,
      r#"FractionBox["x", RowBox[{"(", RowBox[{"y", "+", "z"}], ")"}]]"#,
    );
  }
  #[test]
  fn span_inside_parens_then_span() {
    // wolframscript: (a;;b);;c -> Span[Span[a, b], c] (OutputForm keeps head)
    assert_case(r#"(a;;b);;c"#, r#"Span[Span[a, b], c]"#);
    assert_case(r#"(a;;b)"#, r#"Span[a, b]"#);
  }
  #[test]
  fn function_arrow_named_char() {
    // \[Function] is wolfram's binary function-arrow operator. Right
    // operand absorbs +, ==, ->, /; (precedence below all of these).
    assert_case(r#"x \[Function] y"#, r#"Function[x, y]"#);
    assert_case(r#"x \[Function] y + 1"#, r#"Function[x, y + 1]"#);
    assert_case(r#"x \[Function] y == 1"#, r#"Function[x, y == 1]"#);
    assert_case(r#"x \[Function] y -> 1"#, r#"Function[x, y -> 1]"#);
    assert_case(r#"(x \[Function] x^2)[5]"#, r#"25"#);
  }
  #[test]
  fn function_arrow_versus_assignment() {
    // Set binds looser than \[Function] on its left, so `f = x ↦ body`
    // assigns the function; the body still absorbs an assignment.
    assert_case(
      r#"FullForm[Hold[f = x \[Function] {Sin[x], Cos[x]}]]"#,
      r#"FullForm[Hold[f = Function[x, {Sin[x], Cos[x]}]]]"#,
    );
    assert_case(
      r#"FullForm[Hold[a = x \[Function] y = 1]]"#,
      r#"FullForm[Hold[a = Function[x, y = 1]]]"#,
    );
    assert_case(
      r#"FullForm[Hold[a -> x \[Function] y]]"#,
      r#"FullForm[Hold[Function[a -> x, y]]]"#,
    );
    assert_case(
      r#"FullForm[Hold[a \[Function] b \[Function] c]]"#,
      r#"FullForm[Hold[Function[a, Function[b, c]]]]"#,
    );
    assert_case(r#"f = x |-> x + 1; f[2]"#, r#"3"#);
  }
  #[test]
  fn function_arrow_ascii() {
    // `|->` is the ASCII spelling of the \[Function] operator.
    assert_case(r#"x |-> x^2"#, r#"Function[x, x^2]"#);
    assert_case(r#"{x, y} |-> x + y"#, r#"Function[{x, y}, x + y]"#);
    assert_case(r#"(x |-> x^2)[5]"#, r#"25"#);
    assert_case(r#"({x, y} |-> x + y)[3, 4]"#, r#"7"#);
    assert_case(r#"Map[x |-> x + 1, {1, 2, 3}]"#, r#"{2, 3, 4}"#);
    // The right operand absorbs lower-precedence operators, like \[Function].
    assert_case(r#"x |-> y + 1"#, r#"Function[x, y + 1]"#);
  }
  #[test]
  fn ranked_max() {
    assert_case(r#"RankedMax[{482, 17, 181, -12}, 2]"#, r#"181"#);
  }
  #[test]
  fn ranked_min() {
    assert_case(r#"RankedMin[{482, 17, 181, -12}, 2]"#, r#"17"#);
  }
  #[test]
  fn take_largest() {
    assert_case(r#"TakeLargest[{100, -1, 50, 10}, 2]"#, r#"{100, 50}"#);
  }
  #[test]
  fn take_smallest() {
    assert_case(r#"TakeSmallest[{100, -1, 50, 10}, 2]"#, r#"{-1, 10}"#);
  }
  #[test]
  fn take_largest_smallest_upto() {
    // UpTo[n] takes min(n, available) elements without erroring.
    assert_case(r#"TakeLargest[{1, 2, 3}, UpTo[5]]"#, r#"{3, 2, 1}"#);
    assert_case(r#"TakeLargest[{5, 2, 8, 1, 9}, UpTo[3]]"#, r#"{9, 8, 5}"#);
    assert_case(r#"TakeSmallest[{5, 2, 8, 1}, UpTo[2]]"#, r#"{1, 2}"#);
    // UpTo within range behaves like the plain count.
    assert_case(r#"TakeLargest[{1, 2, 3}, UpTo[2]]"#, r#"{3, 2}"#);
    // The By variants honor UpTo too.
    assert_case(r#"TakeLargestBy[{1, 2, 3}, # &, UpTo[5]]"#, r#"{3, 2, 1}"#);
    assert_case(r#"TakeSmallestBy[{5, 2, 8, 1}, # &, UpTo[2]]"#, r#"{1, 2}"#);
  }
  #[test]
  fn take_largest_smallest_association() {
    // On an association, rank by value; the result is an association sorted
    // by value (descending for largest, ascending for smallest).
    assert_case(
      r#"TakeSmallest[<|"a" -> 3, "b" -> 1, "c" -> 2|>, 2]"#,
      r#"<|b -> 1, c -> 2|>"#,
    );
    assert_case(
      r#"TakeLargest[<|"a" -> 3, "b" -> 1, "c" -> 2|>, 2]"#,
      r#"<|a -> 3, c -> 2|>"#,
    );
    // Ties keep their original order.
    assert_case(
      r#"TakeLargest[<|"a" -> 3, "b" -> 1, "c" -> 3|>, 2]"#,
      r#"<|a -> 3, c -> 3|>"#,
    );
    // UpTo clamps to the number of entries.
    assert_case(
      r#"TakeSmallest[<|"a" -> 3, "b" -> 1, "c" -> 2|>, UpTo[5]]"#,
      r#"<|b -> 1, c -> 2, a -> 3|>"#,
    );
  }
  #[test]
  fn a() {
    assert_case(r#"a[b] ^:= x; x = 2; a[b]"#, r#"2"#);
  }
  #[test]
  fn set_1() {
    assert_case(r#"a + b ^= 2"#, r#"2"#);
  }
  #[test]
  fn coefficient_arrays_1() {
    assert_case(
      r#"CoefficientArrays[1 + x^3, x]"#,
      r#"{1, SparseArray[Automatic, {1}, 0, {1, {{0, 0}, {}}, {}}], SparseArray[Automatic, {1, 1}, 0, {1, {{0, 0}, {}}, {}}], SparseArray[Automatic, {1, 1, 1}, 0, {1, {{0, 1}, {{1, 1}}}, {1}}]}"#,
    );
  }
  #[test]
  fn coefficient_arrays_2() {
    assert_case(
      r#"CoefficientArrays[1 + x^3, x]; CoefficientArrays[1 + x y+ x^3, {x, y}]"#,
      r#"{1, SparseArray[Automatic, {2}, 0, {1, {{0, 0}, {}}, {}}], SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 1}, {{2}}}, {1}}], SparseArray[Automatic, {2, 2, 2}, 0, {1, {{0, 1, 1}, {{1, 1}}}, {1}}]}"#,
    );
  }
  #[test]
  fn coefficient_arrays_3() {
    assert_case(
      r#"CoefficientArrays[1 + x^3, x]; CoefficientArrays[1 + x y+ x^3, {x, y}]; CoefficientArrays[{1 + x^2, x y}, {x, y}]"#,
      r#"{SparseArray[Automatic, {2}, 0, {1, {{0, 1}, {{1}}}, {0 + 1}}], SparseArray[Automatic, {2, 2}, 0, {1, {{0, 0, 0}, {}}, {}}], SparseArray[Automatic, {2, 2, 2}, 0, {1, {{0, 1, 2}, {{1, 1}, {1, 2}}}, {1, 1}}]}"#,
    );
  }
  // An equation `lhs == rhs` contributes the coefficients of `lhs - rhs`, so a
  // linear system yields the constant vector and the coefficient matrix.
  #[test]
  fn coefficient_arrays_equations() {
    assert_case(
      r#"Normal[CoefficientArrays[{x + y == 1, x - y == 0}, {x, y}]]"#,
      r#"{{-1, 0}, {{1, 1}, {1, -1}}}"#,
    );
  }
  // A linear system in 1600 generalized unknowns: the variables are
  // abstracted in one walk and each monomial is read against a table of
  // them (asking every term about every variable took minutes).
  #[test]
  fn coefficient_arrays_large_generalized_system() {
    assert_case(
      r#"vars = Flatten[Table[u[i, j], {i, 40}, {j, 40}]]; eqs = Flatten[Table[u[i, j] - (u[Mod[i, 40] + 1, j] + u[i, Mod[j, 40] + 1])/4 == i - j, {i, 40}, {j, 40}]]; ca = CoefficientArrays[eqs, vars]; {Dimensions /@ ca, ca[[1, 2]], ca[[2, 1, 1]], ca[[2, 1, 2]], ca[[2, 1, 41]], ca[[2, 1, 3]], Total[ca[[2]], 2]}"#,
      r#"{{{1600}, {1600, 1600}}, 1, 1, -1/4, -1/4, 0, 800}"#,
    );
  }
  #[test]
  fn coefficient_arrays_single_equation() {
    assert_case(
      r#"Normal[CoefficientArrays[x^2 + 2 x == 3, x]]"#,
      r#"{-3, {2}, {{1}}}"#,
    );
  }
  #[test]
  fn coefficient_arrays_equation_rhs_variable() {
    // x == y becomes x - y: constant 0, coefficients {1, -1}.
    assert_case(
      r#"Normal[CoefficientArrays[{2 x + 3 y == 5, x == y}, {x, y}]]"#,
      r#"{{-5, 0}, {{2, 3}, {1, -1}}}"#,
    );
  }
  // A linear system stores its constants plainly; only a nonlinear one wraps
  // them as `0 + c`.
  #[test]
  fn coefficient_arrays_linear_system_constants() {
    assert_case(
      r#"First[CoefficientArrays[{x + y == 1, 2 x - y == 3}, {x, y}]]"#,
      r#"SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {-1, -3}}]"#,
    );
    assert_case(
      r#"First[CoefficientArrays[{1 + x, 2 + x^2}, {x}]]"#,
      r#"SparseArray[Automatic, {2}, 0, {1, {{0, 2}, {{1}, {2}}}, {0 + 1, 0 + 2}}]"#,
    );
  }
  // Non-symbol forms such as f[x] are variables in their own right (#1564).
  #[test]
  fn coefficient_arrays_generalized_variables() {
    assert_case(
      r#"CoefficientArrays[f[x], {f[x]}]"#,
      r#"{0, SparseArray[Automatic, {1}, 0, {1, {{0, 1}, {{1}}}, {1}}]}"#,
    );
    for (input, expected) in [
      ("CoefficientArrays[f[x] + y f[x], f[x]]", "{0, {1 + y}}"),
      (
        "CoefficientArrays[a f[x]^2 + b f[x] g[y] + c, {f[x], g[y]}]",
        "{c, {0, 0}, {{a, b}, {0, 0}}}",
      ),
      (
        "CoefficientArrays[{f[x] + 2 g[x], 3 f[x] - 1}, {f[x], g[x]}]",
        "{{0, -1}, {{1, 2}, {3, 0}}}",
      ),
      (
        "CoefficientArrays[x^2 + Sin[x]^2 + 2 Sin[x], {Sin[x]}]",
        "{x^2, {2}, {{1}}}",
      ),
      ("CoefficientArrays[(f[x] + 1)^2, {f[x]}]", "{1, {2}, {{1}}}"),
      ("CoefficientArrays[x + f[x], {x, f[x]}]", "{0, {1, 1}}"),
      (
        "CoefficientArrays[f[g[x]] + 2 g[x]^2 + 3, {f[g[x]], g[x]}]",
        "{3, {1, 0}, {{0, 0}, {0, 2}}}",
      ),
      ("CoefficientArrays[x + f[1], {f[1]}]", "{x, {1}}"),
      ("CoefficientArrays[x == 1, f[x]]", "{-1 + x}"),
      // Forms are taken literally: patterns match nothing.
      (
        "CoefficientArrays[a f[x]^2 + b g[y] + c, {f[_], g[_]}]",
        "{c + a*f[x]^2 + b*g[y]}",
      ),
      ("CoefficientArrays[x + y^2, {x, _}]", "{y^2, {1, 0}}"),
    ] {
      assert_case(&format!("Normal[{input}]"), expected);
    }
  }
  #[test]
  fn coefficient_arrays_default_variables() {
    assert_case(
      "Normal[CoefficientArrays[x + 2 y^2]]",
      "{0, {1, 0}, {{0, 0}, {0, 2}}}",
    );
    assert_case("Normal[CoefficientArrays[x + y, {}]]", "{0, {1, 1}}");
    assert_case("CoefficientArrays[{}, {x}]", "{{}}");
  }
  // An equation's side may hold an unexpanded product of a sum: `(a + b)/2`.
  #[test]
  fn coefficient_arrays_equation_with_scaled_sum() {
    assert_case(
      "Normal[CoefficientArrays[{(-a - b)/2 + c == 0, a == 1}, {a, b, c}]]",
      "{{0, -1}, {{-1/2, -1/2, 1}, {1, 0, 0}}}",
    );
  }
  // A linear system with an inexact coefficient is numericized as a whole;
  // a `== 0.` constant drops out and c_0's background becomes `0.`.
  #[test]
  fn coefficient_arrays_inexact_linear_system() {
    assert_case(
      "CoefficientArrays[{a + 2 b == 1., a - b}, {a, b}]",
      "{SparseArray[Automatic, {2}, 0., {1, {{0, 1}, {{1}}}, {-1.}}], \
       SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 4}, \
       {{1}, {2}, {1}, {2}}}, {1., 2., 1., -1.}}]}",
    );
    assert_case(
      "CoefficientArrays[{a + b + 0.}, {a, b}]",
      "{SparseArray[Automatic, {1}, 0., {1, {{0, 0}, {}}, {}}], \
       SparseArray[Automatic, {1, 2}, 0, {1, {{0, 2}, {{1}, {2}}}, \
       {1., 1.}}]}",
    );
  }
  #[test]
  fn coefficient_arrays_not_a_polynomial() {
    for (input, poly) in [
      ("CoefficientArrays[x + f[x], {x}]", "x + f[x]"),
      ("CoefficientArrays[Sqrt[x] + x, {x}]", "Sqrt[x] + x"),
      ("CoefficientArrays[1/x + x, {x}]", "x^(-1) + x"),
      (
        "CoefficientArrays[Sqrt[f[x]] + f[x]^2, {f[x]}]",
        "Sqrt[f[x]] + f[x]^2",
      ),
      (
        "CoefficientArrays[x + Sin[x]^2, {x, Sin[_]}]",
        "x + Sin[x]^2",
      ),
      ("CoefficientArrays[{x, 1/x}, {x}]", "x^(-1)"),
    ] {
      woxi::clear_state();
      let result = woxi::interpret(input).unwrap();
      assert!(
        result.starts_with("CoefficientArrays["),
        "for {input}: {result}"
      );
      let expected =
        format!("CoefficientArrays::poly: {poly} is not a polynomial.");
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?} for {input}, got {msgs:?}"
      );
    }
  }
  #[test]
  fn coefficient_arrays_invalid_variables() {
    for (input, bad) in [
      ("CoefficientArrays[x + y, 2]", "2"),
      ("CoefficientArrays[x + Pi, {Pi}]", "Pi"),
      ("CoefficientArrays[x + Sin[2], {Sin[2]}]", "Sin[2]"),
      ("CoefficientArrays[x + I, {I}]", "I"),
      ("CoefficientArrays[x^2 + y, {x^2}]", "x^2"),
      ("CoefficientArrays[(x + 1)^2 + y, {x + 1}]", "1 + x"),
      ("CoefficientArrays[x + Sqrt[y], {Sqrt[y]}]", "Sqrt[y]"),
      ("CoefficientArrays[x + y, {{x}}]", "{x}"),
      ("CoefficientArrays[x + y, {x, Infinity}]", "Infinity"),
    ] {
      woxi::clear_state();
      let result = woxi::interpret(input).unwrap();
      assert!(
        result.starts_with("CoefficientArrays["),
        "for {input}: {result}"
      );
      let expected =
        format!("CoefficientArrays::ivar: {bad} is not a valid variable.");
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?} for {input}, got {msgs:?}"
      );
    }
    woxi::clear_state();
    assert_eq!(
      woxi::interpret("CoefficientArrays[x + y, {x, x}]").unwrap(),
      "CoefficientArrays[x + y, {x, x}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CoefficientArrays::dupv: Duplicate variable x found in CoefficientArrays[x + y, {x, x}]."
      )),
      "got {msgs:?}"
    );
  }
  #[test]
  fn expand_all() {
    assert_case(
      r#"ExpandAll[(a + b) ^ 2 / (c + d)^2]"#,
      r#"a^2/(c^2 + 2*c*d + d^2) + (2*a*b)/(c^2 + 2*c*d + d^2) + b^2/(c^2 + 2*c*d + d^2)"#,
    );
  }
  #[test]
  fn expand_denominator() {
    assert_case(
      r#"ExpandDenominator[(a + b) ^ 2 / ((c + d)^2 (e + f))]"#,
      r#"(a + b)^2/(c^2*e + 2*c*d*e + d^2*e + c^2*f + 2*c*d*f + d^2*f)"#,
    );
  }
  #[test]
  fn factor_terms_list_1() {
    assert_case(r#"FactorTermsList[2 x^2 - 2]"#, r#"{2, -1 + x ^ 2}"#);
  }
  #[test]
  fn factor_terms_list_2() {
    assert_case(
      r#"FactorTermsList[2 x^2 - 2]; FactorTermsList[x^2 - 2 x + 1]"#,
      r#"{1, 1 - 2*x + x^2}"#,
    );
  }
  #[test]
  fn set_2() {
    assert_case(
      r#"FactorTermsList[2 x^2 - 2]; FactorTermsList[x^2 - 2 x + 1]; f = 3 (-1 + 2 x) (-1 + y) (1 - a)"#,
      r#"3*(1 - a)*(-1 + 2*x)*(-1 + y)"#,
    );
  }
  #[test]
  fn factor_terms_list_3() {
    assert_case(
      r#"FactorTermsList[2 x^2 - 2]; FactorTermsList[x^2 - 2 x + 1]; f = 3 (-1 + 2 x) (-1 + y) (1 - a); FactorTermsList[f]"#,
      r#"{-3, -1 + a + 2*x - 2*a*x + y - a*y - 2*x*y + 2*a*x*y}"#,
    );
  }
  #[test]
  fn factor_terms_list_4() {
    assert_case(
      r#"FactorTermsList[2 x^2 - 2]; FactorTermsList[x^2 - 2 x + 1]; f = 3 (-1 + 2 x) (-1 + y) (1 - a); FactorTermsList[f]; FactorTermsList[f, x]"#,
      r#"{-3, 1 - a - y + a*y, -1 + 2*x}"#,
    );
  }
  #[test]
  fn power_expand_1() {
    assert_case(r#"PowerExpand[(a ^ b) ^ c]"#, r#"a^(b*c)"#);
  }
  #[test]
  fn power_expand_2() {
    assert_case(
      r#"PowerExpand[(a ^ b) ^ c]; PowerExpand[(a * b) ^ c]"#,
      r#"a^c*b^c"#,
    );
  }
  #[test]
  fn power_expand_3() {
    assert_case(
      r#"PowerExpand[(a ^ b) ^ c]; PowerExpand[(a * b) ^ c]; PowerExpand[(x ^ 2) ^ (1/2)]"#,
      r#"x"#,
    );
  }
  #[test]
  fn variables_1() {
    assert_case(r#"Variables[a x^2 + b x + c]"#, r#"{c, b, x, a}"#);
  }
  #[test]
  fn variables_2() {
    assert_case(
      r#"Variables[a x^2 + b x + c]; Variables[{a + b x, c y^2 + x/2}]"#,
      r#"{a, b, c, x, y}"#,
    );
  }
  #[test]
  fn variables_of_non_polynomial_is_empty() {
    // Relational and logical expressions are not polynomials, so Variables
    // returns {} (rather than wrapping the whole expression as one variable).
    assert_case(r#"Variables[2 x == 6]"#, r#"{}"#);
    assert_case(r#"Variables[x > 2]"#, r#"{}"#);
    assert_case(r#"Variables[x != 2]"#, r#"{}"#);
    assert_case(r#"Variables[x^2 + 1 == 0 && y < 3]"#, r#"{}"#);
    // Polynomials and transcendental kernels are unaffected.
    assert_case(r#"Variables[x^2 + 1]"#, r#"{x}"#);
    assert_case(r#"Variables[Sin[x] + y]"#, r#"{y, Sin[x]}"#);
  }
  #[test]
  fn divide_3() {
    assert_case(r#"1 / Overflow[]"#, r#"Underflow[]"#);
  }
  #[test]
  fn times_1() {
    assert_case(r#"1 / Overflow[]; 5 * Underflow[]"#, r#"Underflow[]"#);
  }
  #[test]
  fn divide_4() {
    assert_case(r#"1 / Overflow[]; 5 * Underflow[]; % // N"#, r#"Out[0]"#);
  }
  #[test]
  fn minus_1() {
    assert_case(
      r#"1 / Overflow[]; 5 * Underflow[]; % // N; 1 - Underflow[]"#,
      r#"Underflow[] + 1"#,
    );
  }
  #[test]
  fn divide_5() {
    assert_case(
      r#"1 / Overflow[]; 5 * Underflow[]; % // N; 1 - Underflow[]; % // N"#,
      r#"Out[0]"#,
    );
  }
  #[test]
  fn discrete_limit_1() {
    assert_case(r#"DiscreteLimit[n/(n + 1), n -> Infinity]"#, r#"1"#);
  }
  #[test]
  fn discrete_limit_2() {
    assert_case(
      r#"DiscreteLimit[n/(n + 1), n -> Infinity]; DiscreteLimit[f[n], n -> Infinity]"#,
      r#"DiscreteLimit[f[n], n -> Infinity]"#,
    );
  }
  #[test]
  fn complex_expand() {
    assert_case(
      r#"ComplexExpand[3^(I x)]"#,
      r#"Cos[x*Log[3]] + I*Sin[x*Log[3]]"#,
    );
  }
  #[test]
  fn mantissa_exponent_1() {
    assert_case(r#"MantissaExponent[2.5*10^20]"#, r#"{0.25, 21}"#);
  }
  #[test]
  fn mantissa_exponent_2() {
    assert_case(
      r#"MantissaExponent[2.5*10^20]; MantissaExponent[125.24]"#,
      r#"{0.12524, 3}"#,
    );
  }
  #[test]
  fn mantissa_exponent_3() {
    assert_case(
      r#"MantissaExponent[2.5*10^20]; MantissaExponent[125.24]; MantissaExponent[125., 2]"#,
      r#"{0.9765625, 7}"#,
    );
  }
  #[test]
  fn mantissa_exponent_4() {
    assert_case(
      r#"MantissaExponent[2.5*10^20]; MantissaExponent[125.24]; MantissaExponent[125., 2]; MantissaExponent[10, b]"#,
      r#"MantissaExponent[10, b]"#,
    );
  }
  #[test]
  fn standard_form_1() {
    // mathics rendered the contents to box-syntax RowBox markup;
    // wolframscript -code returns the unevaluated wrapper
    // `StandardForm[a + b*c]` verbatim. Woxi matches wolframscript.
    assert_case(r#"StandardForm[a + b * c]"#, r#"StandardForm[a + b*c]"#);
  }
  #[test]
  fn standard_form_2() {
    // mathics rendered the contents to box-syntax markup; wolframscript -code
    // returns the unevaluated wrapper `StandardForm[A string]` verbatim
    // (strings print without quotes in OutputForm). Woxi matches.
    assert_case(
      r#"StandardForm[a + b * c]; StandardForm["A string"]"#,
      r#"StandardForm[A string]"#,
    );
  }
  #[test]
  fn expr() {
    assert_case(
      r#"StandardForm[a + b * c]; StandardForm["A string"]; f'[x]"#,
      r#"Derivative[1][f][x]"#,
    );
  }
  #[test]
  fn greater_2() {
    assert_case(r#"a + b + c /. a + b -> t"#, r#"c + t"#);
  }
  #[test]
  fn greater_3() {
    assert_case(
      r#"a + b + c /. a + b -> t; a + 2 + b + c + x * y /. n_Integer + s__Symbol + rest_ -> {n, s, rest}"#,
      r#"{2, a, b, c, x*y}"#,
    );
  }
  #[test]
  fn f_1() {
    assert_case(
      r#"a + b + c /. a + b -> t; a + 2 + b + c + x * y /. n_Integer + s__Symbol + rest_ -> {n, s, rest}; f[a, b, c, d] /. f[first_, rest___] -> {first, {rest}}"#,
      r#"{a, {b, c, d}}"#,
    );
  }
  #[test]
  fn greater_4() {
    assert_case(r#"a+b+c /. c->d"#, r#"a + b + d"#);
  }
  #[test]
  fn g() {
    assert_case(
      r#"a+b+c /. c->d; g[a+b+c,a]/.g[x_+y_,x_]->{x,y}"#,
      r#"{a, b + c}"#,
    );
  }
  #[test]
  fn list_literal_1() {
    assert_case(
      r#"a+b+c /. c->d; g[a+b+c,a]/.g[x_+y_,x_]->{x,y}; {a, b} /. {{a->x, b->y}, {a->u, b->v}}"#,
      r#"{{x, y}, {u, v}}"#,
    );
  }
  #[test]
  fn list_literal_2() {
    assert_case(
      r#"a+b+c /. c->d; g[a+b+c,a]/.g[x_+y_,x_]->{x,y}; {a, b} /. {{a->x, b->y}, {a->u, b->v}}; {a, b} /. {{{a->x, b->y}, {a->w, b->z}}, {a->u, b->v}}"#,
      r#"{{{x, y}, {w, z}}, {u, v}}"#,
    );
  }
  #[test]
  fn greater_5() {
    assert_case(r#"a+b+c //. c->d"#, r#"a + b + d"#);
  }
  #[test]
  fn list_literal_3() {
    assert_case(r#"a+b+c /. c->d; {x,x^2,y} /. x->3"#, r#"{3, 9, y}"#);
  }
  #[test]
  fn greater_6() {
    assert_case(r#"a+b+c+d/.(a|b)->t"#, r#"c + d + 2*t"#);
  }
  #[test]
  fn divide_6() {
    assert_case(r#"a_Integer.. // FullForm"#, r#"FullForm[(a_Integer)..]"#);
  }
  #[test]
  fn divide_7() {
    assert_case(
      r#"a_Integer.. // FullForm; 0..1 // FullForm"#,
      r#"FullForm[(0)..]"#,
    );
  }
  #[test]
  fn divide_8() {
    assert_case(
      r#"a___Integer... // FullForm"#,
      r#"FullForm[(a___Integer)...]"#,
    );
  }
  #[test]
  fn f_2() {
    assert_case(
      r#"a___Integer... // FullForm; f[x] /. f[x, 0...] -> t"#,
      r#"t"#,
    );
  }
  #[test]
  fn divide_9() {
    assert_case(
      r#"f[x_, y_:1] := {x, y}; f[x_, y_: 1] := {x, y}; f[a, 2]; f[a]; y : 1 // FullForm"#,
      r#"FullForm[y:1]"#,
    );
  }
  #[test]
  fn divide_10() {
    assert_case(
      r#"f[x_, y_:1] := {x, y}; f[x_, y_: 1] := {x, y}; f[a, 2]; f[a]; y : 1 // FullForm; y_ : 1 // FullForm"#,
      r#"FullForm[y_:1]"#,
    );
  }
  #[test]
  fn greater_7() {
    assert_case(r#"f[3] /. f[x_] /; x>0 -> t"#, r#"t"#);
  }
  #[test]
  fn greater_8() {
    assert_case(
      r#"f[3] /. f[x_] /; x>0 -> t; f[-3] /. f[x_] /; x>0 -> t"#,
      r#"f[-3]"#,
    );
  }
  #[test]
  fn f_3() {
    assert_case(
      r#"f[3] /. f[x_] /; x>0 -> t; f[-3] /. f[x_] /; x>0 -> t; f[x_] := p[x] /; x>0; f[3]"#,
      r#"p[3]"#,
    );
  }
  #[test]
  fn f_4() {
    assert_case(
      r#"f[3] /. f[x_] /; x>0 -> t; f[-3] /. f[x_] /; x>0 -> t; f[x_] := p[x] /; x>0; f[3]; f[-3]"#,
      r#"f[-3]"#,
    );
  }
  #[test]
  fn bray_curtis_distance_1() {
    assert_case(r#"BrayCurtisDistance[-7, 5]"#, r#"6"#);
  }
  #[test]
  fn bray_curtis_distance_2() {
    assert_case(
      r#"BrayCurtisDistance[-7, 5]; BrayCurtisDistance[{-1, -1}, {10, 10}]"#,
      r#"11 / 9"#,
    );
  }
  #[test]
  fn canberra_distance_1() {
    assert_case(r#"CanberraDistance[-7, 5]"#, r#"1"#);
  }
  #[test]
  fn canberra_distance_2() {
    assert_case(
      r#"CanberraDistance[-7, 5]; CanberraDistance[{-1, -1}, {1, 1}]"#,
      r#"2"#,
    );
  }
  #[test]
  fn chessboard_distance_1() {
    assert_case(r#"ChessboardDistance[-7, 5]"#, r#"12"#);
  }
  #[test]
  fn chessboard_distance_2() {
    assert_case(
      r#"ChessboardDistance[-7, 5]; ChessboardDistance[{-1, -1}, {1, 1}]"#,
      r#"2"#,
    );
  }
  #[test]
  fn euclidean_distance_1() {
    assert_case(r#"EuclideanDistance[-7, 5]"#, r#"12"#);
  }
  #[test]
  fn euclidean_distance_2() {
    assert_case(
      r#"EuclideanDistance[-7, 5]; EuclideanDistance[{-1, -1}, {1, 1}]"#,
      r#"2*Sqrt[2]"#,
    );
  }
  #[test]
  fn euclidean_distance_3() {
    assert_case(
      r#"EuclideanDistance[-7, 5]; EuclideanDistance[{-1, -1}, {1, 1}]; EuclideanDistance[{a, b}, {c, d}]"#,
      r#"Sqrt[Abs[a - c] ^ 2 + Abs[b - d] ^ 2]"#,
    );
  }
  #[test]
  fn manhattan_distance_1() {
    assert_case(r#"ManhattanDistance[-7, 5]"#, r#"12"#);
  }
  #[test]
  fn manhattan_distance_2() {
    assert_case(
      r#"ManhattanDistance[-7, 5]; ManhattanDistance[{-1, -1}, {1, 1}]"#,
      r#"4"#,
    );
  }
  #[test]
  fn squared_euclidean_distance_1() {
    assert_case(r#"SquaredEuclideanDistance[-7, 5]"#, r#"144"#);
  }
  #[test]
  fn squared_euclidean_distance_2() {
    assert_case(
      r#"SquaredEuclideanDistance[-7, 5]; SquaredEuclideanDistance[{-1, -1}, {1, 1}]"#,
      r#"8"#,
    );
  }
  #[test]
  fn file_type_1() {
    assert_case(r#"FileType["ExampleData/sunflowers.jpg"]"#, r#"None"#);
  }
  #[test]
  fn file_type_2() {
    assert_case(
      r#"FileType["ExampleData/sunflowers.jpg"]; FileType["ExampleData"]"#,
      r#"None"#,
    );
  }
  #[test]
  fn file_type_3() {
    assert_case(
      r#"FileType["ExampleData/sunflowers.jpg"]; FileType["ExampleData"]; FileType["ExampleData/nonexistent"]"#,
      r#"None"#,
    );
  }
  #[test]
  fn curl() {
    assert_case(r#"Curl[{y, -x}, {x, y}]"#, r#"-2"#);
  }
  #[test]
  fn curl_2d_scalar() {
    // Curl[s, {x, y}] for a scalar s returns {-D[s, y], D[s, x]}
    // (perpendicular gradient). Wolframscript:
    //   {-Derivative[0, 1][v][x, y], Derivative[1, 0][v][x, y]}
    assert_case(
      r#"Curl[v[x, y], {x, y}]"#,
      r#"{-Derivative[0, 1][v][x, y], Derivative[1, 0][v][x, y]}"#,
    );
    // Closed-form scalar: Curl[x*y, {x, y}] = {-x, y}.
    assert_case(r#"Curl[x*y, {x, y}]"#, r#"{-x, y}"#);
  }
  #[test]
  fn symbol_name() {
    assert_case(r#"SymbolName[x] // InputForm"#, r#"InputForm["x"]"#);
  }
  #[test]
  fn divide_11() {
    assert_case(r#"30 / 5"#, r#"6"#);
  }
  #[test]
  fn divide_12() {
    assert_case(r#"30 / 5; 1 / 8"#, r#"1 / 8"#);
  }
  #[test]
  fn minus_2() {
    assert_case(r#"-a // FullForm"#, r#"FullForm[-a]"#);
  }
  #[test]
  fn minus_3() {
    assert_case(r#"-a // FullForm; -(x - 2/3)"#, r#"2 / 3 - x"#);
  }
  #[test]
  fn plus_3() {
    assert_case(r#"1 + 2"#, r#"3"#);
  }
  #[test]
  fn plus_4() {
    assert_case(r#"1 + 2; a + b + a"#, r#"2*a + b"#);
  }
  #[test]
  fn plus_5() {
    assert_case(r#"1 + 2; a + b + a; a + a + 3 * a"#, r#"5*a"#);
  }
  #[test]
  fn plus_6() {
    assert_case(
      r#"1 + 2; a + b + a; a + a + 3 * a; a + b + 4.5 + a + b + a + 2 + 1.5 b"#,
      r#"6.5 + 3*a + 3.5*b"#,
    );
  }
  #[test]
  fn divide_13() {
    assert_case(r#"4 ^ (1/2)"#, r#"2"#);
  }
  #[test]
  fn divide_14() {
    assert_case(r#"4 ^ (1/2); 4 ^ (1/3)"#, r#"2 ^ (2 / 3)"#);
  }
  #[test]
  fn power_3() {
    assert_case(
      r#"4 ^ (1/2); 4 ^ (1/3); 3^123"#,
      r#"48519278097689642681155855396759336072749841943521979872827"#,
    );
  }
  #[test]
  fn divide_15() {
    assert_case(
      r#"4 ^ (1/2); 4 ^ (1/3); 3^123; (y ^ 2) ^ (1/2)"#,
      r#"Sqrt[y ^ 2]"#,
    );
  }
  #[test]
  fn power_4() {
    assert_case(
      r#"4 ^ (1/2); 4 ^ (1/3); 3^123; (y ^ 2) ^ (1/2); (y ^ 2) ^ 3"#,
      r#"y ^ 6"#,
    );
  }
  #[test]
  fn minus_4() {
    assert_case(r#"5 - 3"#, r#"2"#);
  }
  #[test]
  fn minus_5() {
    assert_case(r#"5 - 3; a - b // FullForm"#, r#"FullForm[a - b]"#);
  }
  #[test]
  fn minus_6() {
    assert_case(r#"5 - 3; a - b // FullForm; a - b - c"#, r#"a - b - c"#);
  }
  #[test]
  fn minus_7() {
    assert_case(
      r#"5 - 3; a - b // FullForm; a - b - c; a - (b - c)"#,
      r#"a - b + c"#,
    );
  }
  #[test]
  fn times_2() {
    assert_case(r#"10 * 2"#, r#"20"#);
  }
  #[test]
  fn expression_2() {
    assert_case(r#"10 * 2; 10 2"#, r#"20"#);
  }
  #[test]
  fn times_3() {
    assert_case(r#"10 * 2; 10 2; a * a"#, r#"a ^ 2"#);
  }
  #[test]
  fn minus_8() {
    assert_case(r#"10 * 2; 10 2; a * a; x ^ 10 * x ^ -2"#, r#"x ^ 8"#);
  }
  #[test]
  fn list_literal_4() {
    assert_case(
      r#"10 * 2; 10 2; a * a; x ^ 10 * x ^ -2; {1, 2, 3} * 4"#,
      r#"{4, 8, 12}"#,
    );
  }
  #[test]
  fn leaf_count_1() {
    assert_case(r#"LeafCount[1 + x + y^a]"#, r#"6"#);
  }
  // A complex number is the atom-like Complex[re, im], and a sum holds
  // its numeric part as one complex number.
  #[test]
  fn leaf_count_and_full_form_of_complex_numbers() {
    assert_eq!(
      woxi::interpret(
        "{LeafCount[I], LeafCount[2 + 3 I], LeafCount[1 + 2 I, Heads -> False], \
          LeafCount[x + I], LeafCount[x + 2 + 3 I], LeafCount[f[I]]}"
      )
      .unwrap(),
      "{3, 3, 2, 5, 5, 4}"
    );
    assert_eq!(
      woxi::interpret("ToString[FullForm[{x + 2 + 3 I, x + 1/2 + I/3}]]")
        .unwrap(),
      "List[Plus[Complex[2, 3], x], Plus[Complex[Rational[1, 2], Rational[1, 3]], x]]"
    );
  }
  #[test]
  fn leaf_count_2() {
    assert_case(r#"LeafCount[1 + x + y^a]; LeafCount[f[x, y]]"#, r#"3"#);
  }
  #[test]
  fn leaf_count_3() {
    assert_case(
      r#"LeafCount[1 + x + y^a]; LeafCount[f[x, y]]; LeafCount[{1 / 3, 1 + I}]"#,
      r#"7"#,
    );
  }
  #[test]
  fn level_1() {
    assert_case(
      r#"Level[a + b ^ 3 * f[2 x ^ 2], {-1}]"#,
      r#"{a, b, 3, 2, x, 2}"#,
    );
  }
  #[test]
  fn level_2() {
    assert_case(
      r#"Level[a + b ^ 3 * f[2 x ^ 2], {-1}]; Level[{{{{a}}}}, 3]"#,
      r#"{{a}, {{a}}, {{{a}}}}"#,
    );
  }
  #[test]
  fn level_3() {
    assert_case(
      r#"Level[a + b ^ 3 * f[2 x ^ 2], {-1}]; Level[{{{{a}}}}, 3]; Level[{{{{a}}}}, -4]"#,
      r#"{{{{a}}}}"#,
    );
  }
  #[test]
  fn level_4() {
    assert_case(
      r#"Level[a + b ^ 3 * f[2 x ^ 2], {-1}]; Level[{{{{a}}}}, 3]; Level[{{{{a}}}}, -4]; Level[{{{{a}}}}, -5]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn level_5() {
    assert_case(
      r#"Level[a + b ^ 3 * f[2 x ^ 2], {-1}]; Level[{{{{a}}}}, 3]; Level[{{{{a}}}}, -4]; Level[{{{{a}}}}, -5]; Level[h0[h1[h2[h3[a]]]], {0, -1}]"#,
      r#"{a, h3[a], h2[h3[a]], h1[h2[h3[a]]], h0[h1[h2[h3[a]]]]}"#,
    );
  }
  #[test]
  fn lighter() {
    assert_case(r#"Lighter[Orange, 1/4]"#, r#"RGBColor[1, 0.625, 1/4]"#);
  }
  #[test]
  fn lighter_darker_thread_over_lists() {
    assert_case(
      r#"Lighter@{Red, Green}"#,
      r#"{RGBColor[1, 1/3, 1/3], RGBColor[1/3, 1, 1/3]}"#,
    );
    assert_case(
      r#"Darker[{Red, Blue}, 0.2]"#,
      r#"{RGBColor[0.8, 0., 0.], RGBColor[0., 0., 0.8]}"#,
    );
  }
  #[test]
  fn take_largest_by_1() {
    assert_case(
      r#"TakeLargestBy[{{1, -1}, {10, 100}, {23, 7, 8}, {5, 1}}, Total, 2]"#,
      r#"{{10, 100}, {23, 7, 8}}"#,
    );
  }
  #[test]
  fn take_largest_by_2() {
    assert_case(
      r#"TakeLargestBy[{{1, -1}, {10, 100}, {23, 7, 8}, {5, 1}}, Total, 2]; TakeLargestBy[{"abc", "ab", "x"}, StringLength, 1]"#,
      r#"{"abc"}"#,
    );
  }
  #[test]
  fn take_smallest_by_1() {
    assert_case(
      r#"TakeSmallestBy[{{1, -1}, {10, 100}, {23, 7, 8}, {5, 1}}, Total, 2]"#,
      r#"{{1, -1}, {5, 1}}"#,
    );
  }
  #[test]
  fn take_smallest_by_2() {
    assert_case(
      r#"TakeSmallestBy[{{1, -1}, {10, 100}, {23, 7, 8}, {5, 1}}, Total, 2]; TakeSmallestBy[{"abc", "ab", "x"}, StringLength, 1]"#,
      r#"{"x"}"#,
    );
  }
  #[test]
  fn extract_1() {
    assert_case(r#"Extract[a + b + c, {2}]"#, r#"b"#);
  }
  #[test]
  fn extract_2() {
    assert_case(
      r#"Extract[a + b + c, {2}]; Extract[{{a, b}, {c, d}}, {{1}, {2, 2}}]"#,
      r#"{{a, b}, d}"#,
    );
  }
  #[test]
  fn extract_association_key() {
    // Key[k] and a bare string key extract the value at that key.
    assert_case(r#"Extract[<|"a" -> 1, "b" -> 2|>, Key["a"]]"#, r#"1"#);
    assert_case(r#"Extract[<|"a" -> 1, "b" -> 2|>, "b"]"#, r#"2"#);
    assert_case(r#"Extract[<|a -> 1, b -> 2|>, Key[b]]"#, r#"2"#);
  }
  #[test]
  fn extract_walks_nested_parts_without_copying() {
    // Every kind of step a path can take: list, call, curried call,
    // operator node, association value, head, and an index from the end.
    assert_case(
      r#"Extract[{{1, f[x, g[y][z, w]]}, <|k -> {a + b, c}|>}, {{1, 2, 2, 2}, {1, 2, 2, 0}, {2, 1, 1, -1}, {1, -1, 0}, {2, Key[k], 2}}]"#,
      r#"{w, g[y], b, f, c}"#,
    );
    // An index of zero inside a matrix names the row's head, and a negative
    // one counts from the end, so summing looked-up cells stays symbolic.
    assert_case(
      r#"Total[(Extract[{{1, 2}, {3, 4}}, #] &) /@ {{1, 0}, {1, 1}, {2, 0}, {2, -1}}]"#,
      r#"5 + 2*List"#,
    );
  }
  #[test]
  fn extract_cost_does_not_grow_with_the_matrix() {
    // Regression: each lookup used to copy the element list of every level
    // it passed, so sampling cells of a wide matrix one by one took time
    // proportional to its size per cell.
    let lookups = |rows: usize, cols: usize| {
      woxi::interpret(&format!(
        "m = Table[Mod[i j, 17], {{i, {rows}}}, {{j, {cols}}}]; \
         pos = Table[{{1 + Mod[k, 19], 1 + Mod[7 k, 19]}}, {{k, 20000}}];"
      ))
      .unwrap();
      let seconds = (0..3)
        .map(|_| {
          woxi::interpret(
            "First[AbsoluteTiming[s = Total[(Extract[m, #] &) /@ pos];]]",
          )
          .unwrap()
          .parse::<f64>()
          .unwrap()
        })
        .fold(f64::INFINITY, f64::min);
      // The cells sampled lie in the corner both matrices share.
      assert_eq!(
        woxi::interpret("s == Total[(m[[#[[1]], #[[2]]]] &) /@ pos]").unwrap(),
        "True"
      );
      seconds
    };
    let small = lookups(20, 20);
    let big = lookups(300, 2000);
    assert!(
      big < 5.0 * small + 0.05,
      "20000 lookups took {big}s in a 300x2000 matrix, {small}s in a 20x20 one"
    );
  }
  #[test]
  fn spaced_semicolons_before_newline_are_not_span() {
    // `; ;` is a statement plus an empty one, not the `;;` Span operator,
    // so the next line stays its own statement.
    assert_case("v = {1, 2, 3}; ;\nHead[v]", "List");
    assert_case("a = 3; ;\na", "3");
    // Adjacent semicolons still form a Span.
    assert_case("v = {1, 2, 3};;\nHead[v]", "Span");
  }
  #[test]
  fn divide_16() {
    assert_case(r#";; // FullForm"#, r#"FullForm[Span[1, All]]"#);
  }
  #[test]
  fn divide_17() {
    assert_case(
      r#";; // FullForm; 1;;4;;2 // FullForm"#,
      r#"FullForm[Span[1, 4, 2]]"#,
    );
  }
  #[test]
  fn minus_9() {
    assert_case(
      r#";; // FullForm; 1;;4;;2 // FullForm; 2;;-2 // FullForm"#,
      r#"FullForm[Span[2, -2]]"#,
    );
  }
  #[test]
  fn divide_18() {
    // mathics rendered the FullForm as `1 ;; 3` (using the Span shorthand);
    // wolframscript -code returns the explicit head `Span[1, 3]`, which is
    // what Woxi also produces.
    assert_case(
      r#";; // FullForm; 1;;4;;2 // FullForm; 2;;-2 // FullForm; ;;3 // FullForm"#,
      r#"FullForm[Span[1, 3]]"#,
    );
  }
  #[test]
  fn file_name_depth_1() {
    assert_case(r#"FileNameDepth["a/b/c"]"#, r#"3"#);
  }
  #[test]
  fn file_name_depth_2() {
    assert_case(r#"FileNameDepth["a/b/c"]; FileNameDepth["a/b/c/"]"#, r#"3"#);
  }
  #[test]
  fn file_name_split() {
    assert_case(
      r#"FileNameSplit["example/path/file.txt"]"#,
      r#"{"example", "path", "file.txt"}"#,
    );
  }
  #[test]
  fn string_literal_1() {
    assert_case(r#""a" ~~ "b" // FullForm"#, r#"FullForm["ab"]"#);
  }
  #[test]
  fn file_information() {
    assert_case(r#"FileInformation["ExampleData/sunflowers.jpg"]"#, r#"{}"#);
  }
  #[test]
  fn find_file() {
    assert_case(r#"FindFile["ExampleData/sunflowers.jpg"]"#, r#"$Failed"#);
  }
  #[test]
  fn integer_literal_2() {
    assert_case(r#"1"#, r#"1"#);
  }
  #[test]
  fn integer_literal_3() {
    assert_case(r#"1"#, r#"1"#);
  }
  #[test]
  fn divide_19() {
    assert_case(r#"1; 2/9"#, r#"2/9"#);
  }
  #[test]
  fn integer_literal_4() {
    assert_case(r#"1"#, r#"1"#);
  }
  #[test]
  fn list_literal_5() {
    assert_case(
      r#"1; {1, 1.}; {1.000123`6, 1.0001`4, 2/9}"#,
      r#"{1.000123`6., 1.0001`4., 2/9}"#,
    );
  }
  #[test]
  fn integer_literal_5() {
    assert_case(r#"2"#, r#"2"#);
  }
  #[test]
  fn plus_7() {
    assert_case(r#"2; 3+2 I"#, r#"3 + 2*I"#);
  }
  #[test]
  fn divide_20() {
    assert_case(r#"2; 3+2 I; 2/9"#, r#"2/9"#);
  }
  #[test]
  fn string_literal_2() {
    assert_case(r#"2; 3+2 I; 2/9;  "hi!""#, r#""hi!""#);
  }
  #[test]
  fn infinity() {
    assert_case(r#"2; 3+2 I; 2/9;  "hi!"; Infinity"#, r#"Infinity"#);
  }
  #[test]
  fn plus_8() {
    assert_case(
      r#"\(c (1 + x)\)"#,
      r#"RowBox[{"c", RowBox[{"(", RowBox[{"1", "+", "x"}], ")"}]}]"#,
    );
  }
  #[test]
  fn power_5() {
    assert_case(r#"\(c (1 + x)\); \!\(x \^ 2\)"#, r#"x ^ 2"#);
  }
  #[test]
  fn divide_21() {
    assert_case(
      r#""Hola"; "Hola
qué tal?"; a/b//MakeBoxes"#,
      r#"FractionBox["a", "b"]"#,
    );
  }
  #[test]
  fn integer_literal_6() {
    assert_case(r#"1"#, r#"1"#);
  }
  #[test]
  fn times_4() {
    assert_case(r#"1; x; 2*x"#, r#"2*x"#);
  }
  #[test]
  fn plus_9() {
    assert_case(r#"1; x; 2*x; 1+x"#, r#"1 + x"#);
  }
  #[test]
  fn plus_10() {
    assert_case(r#"1; x; 2*x; 1+x; 1+2*x"#, r#"1 + 2*x"#);
  }
  #[test]
  fn integer_literal_7() {
    assert_case(r#"1; x; 2*x; 1+x; 1+2*x; 1"#, r#"1"#);
  }
  #[test]
  fn symbol_literal_1() {
    assert_case(r#"1; x; 2*x; 1+x; 1+2*x; 1; x"#, r#"x"#);
  }
  #[test]
  fn power_6() {
    assert_case(r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1"#, r#"x"#);
  }
  #[test]
  fn power_7() {
    assert_case(r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2"#, r#"x^2"#);
  }
  #[test]
  fn integer_literal_8() {
    assert_case(r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2; 1"#, r#"1"#);
  }
  #[test]
  fn symbol_literal_2() {
    assert_case(r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2; 1; x"#, r#"x"#);
  }
  #[test]
  fn power_8() {
    assert_case(
      r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2; 1; x; x^1"#,
      r#"x"#,
    );
  }
  #[test]
  fn power_9() {
    assert_case(
      r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2; 1; x; x^1; x^2"#,
      r#"x^2"#,
    );
  }
  #[test]
  fn integer_literal_9() {
    assert_case(
      r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2; 1; x; x^1; x^2; 1"#,
      r#"1"#,
    );
  }
  #[test]
  fn symbol_literal_3() {
    assert_case(
      r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2; 1; x; x^1; x^2; 1; x"#,
      r#"x"#,
    );
  }
  #[test]
  fn plus_11() {
    assert_case(
      r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2; 1; x; x^1; x^2; 1; x; 1+x"#,
      r#"1 + x"#,
    );
  }
  #[test]
  fn plus_12() {
    assert_case(
      r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2; 1; x; x^1; x^2; 1; x; 1+x; 1+2*x"#,
      r#"1 + 2*x"#,
    );
  }
  #[test]
  fn integer_literal_10() {
    assert_case(
      r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2; 1; x; x^1; x^2; 1; x; 1+x; 1+2*x; 1"#,
      r#"1"#,
    );
  }
  #[test]
  fn symbol_literal_4() {
    assert_case(
      r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2; 1; x; x^1; x^2; 1; x; 1+x; 1+2*x; 1; x"#,
      r#"x"#,
    );
  }
  #[test]
  fn times_5() {
    assert_case(
      r#"1; x; 2*x; 1+x; 1+2*x; 1; x; x^1; x^2; 1; x; x^1; x^2; 1; x; 1+x; 1+2*x; 1; x; 2*x"#,
      r#"2*x"#,
    );
  }
  #[test]
  fn greater_9() {
    assert_case(r#"a + b /. x_ + y_ -> {x, y}"#, r#"{a, b}"#);
  }
  #[test]
  fn integer_literal_11() {
    assert_case(r#"0"#, r#"0"#);
  }
  #[test]
  fn minus_10() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2"#,
      r#"0."#,
    );
  }
  #[test]
  fn minus_11() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20"#,
      r#"0."#,
    );
  }
  #[test]
  fn minus_12() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2"#,
      r#"0``2."#,
    );
  }
  #[test]
  fn minus_13() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20"#,
      r#"0``20."#,
    );
  }
  #[test]
  fn integer_literal_12() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10"#,
      r#"10"#,
    );
  }
  #[test]
  fn real_literal_1() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10."#,
      r#"10."#,
    );
  }
  #[test]
  fn real_literal_2() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00"#,
      r#"10."#,
    );
  }
  #[test]
  fn expression_3() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`"#,
      r#"10."#,
    );
  }
  #[test]
  fn expression_4() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2"#,
      r#"10.`2."#,
    );
  }
  #[test]
  fn expression_5() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20"#,
      r#"10.`20."#,
    );
  }
  #[test]
  fn real_literal_3() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000"#,
      r#"10.`21."#,
    );
  }
  #[test]
  fn expression_6() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000; 10.``2"#,
      r#"10.`3."#,
    );
  }
  #[test]
  fn expression_7() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000; 10.``2; 10.``20"#,
      r#"10.`21."#,
    );
  }
  #[test]
  fn expression_8() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000; 10.``2; 10.``20; 1. I"#,
      r#"0. + 1.*I"#,
    );
  }
  #[test]
  fn plus_13() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000; 10.``2; 10.``20; 1. I;  0.4 + 2.4 I"#,
      r#"0.4 + 2.4*I"#,
    );
  }
  #[test]
  fn plus_14() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000; 10.``2; 10.``20; 1. I;  0.4 + 2.4 I; 2 + 3 I"#,
      r#"2 + 3*I"#,
    );
  }
  #[test]
  fn string_literal_3() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000; 10.``2; 10.``20; 1. I;  0.4 + 2.4 I; 2 + 3 I; "abc""#,
      r#""abc""#,
    );
  }
  #[test]
  fn integer_literal_13() {
    assert_case(r#"0"#, r#"0"#);
  }
  #[test]
  fn minus_14() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2"#,
      r#"0."#,
    );
  }
  #[test]
  fn minus_15() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20"#,
      r#"0."#,
    );
  }
  #[test]
  fn minus_16() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2"#,
      r#"0``2."#,
    );
  }
  #[test]
  fn minus_17() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20"#,
      r#"0``20."#,
    );
  }
  #[test]
  fn integer_literal_14() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10"#,
      r#"10"#,
    );
  }
  #[test]
  fn real_literal_4() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10."#,
      r#"10."#,
    );
  }
  #[test]
  fn real_literal_5() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00"#,
      r#"10."#,
    );
  }
  #[test]
  fn expression_9() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`"#,
      r#"10."#,
    );
  }
  #[test]
  fn expression_10() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2"#,
      r#"10.`2."#,
    );
  }
  #[test]
  fn expression_11() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20"#,
      r#"10.`20."#,
    );
  }
  #[test]
  fn real_literal_6() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000"#,
      r#"10.`21."#,
    );
  }
  #[test]
  fn expression_12() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000; 10.``2"#,
      r#"10.`3."#,
    );
  }
  #[test]
  fn expression_13() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000; 10.``2; 10.``20"#,
      r#"10.`21."#,
    );
  }
  #[test]
  fn plus_15() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000; 10.``2; 10.``20;  0.4 + 2.4 I"#,
      r#"0.4 + 2.4*I"#,
    );
  }
  #[test]
  fn plus_16() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000; 10.``2; 10.``20;  0.4 + 2.4 I; 2 + 3 I"#,
      r#"2 + 3*I"#,
    );
  }
  #[test]
  fn string_literal_4() {
    assert_case(
      r#"0; 0.; 0.00; 0.00`; 0.00`2; 0.00`20; 0.00000000000000000000; 0.``2; 0.``20; -0.`2; -0.`20; -0.``2; -0.``20; 10; 10.; 10.00; 10.00`; 10.00`2; 10.00`20; 10.00000000000000000000; 10.``2; 10.``20;  0.4 + 2.4 I; 2 + 3 I; "abc""#,
      r#""abc""#,
    );
  }
  #[test]
  fn plus_17() {
    assert_case(r#"1. + 2. + 3."#, r#"6."#);
  }
  #[test]
  fn plus_18() {
    assert_case(r#"1. + 2. + 3.; 1 + 2/3 + 3/5"#, r#"34 / 15"#);
  }
  #[test]
  fn plus_19() {
    assert_case(
      r#"1. + 2. + 3.; 1 + 2/3 + 3/5; 1 - 2/3 + 3/5"#,
      r#"14 / 15"#,
    );
  }
  #[test]
  fn plus_20() {
    assert_case(
      r#"1. + 2. + 3.; 1 + 2/3 + 3/5; 1 - 2/3 + 3/5; 1. - 2/3 + 3/5"#,
      r#"0.9333333333333333"#,
    );
  }
  #[test]
  fn plus_21() {
    assert_case(
      r#"1. + 2. + 3.; 1 + 2/3 + 3/5; 1 - 2/3 + 3/5; 1. - 2/3 + 3/5; 1 - 2/3 + 2 I"#,
      r#"1/3 + 2*I"#,
    );
  }
  #[test]
  fn plus_22() {
    assert_case(
      r#"1. + 2. + 3.; 1 + 2/3 + 3/5; 1 - 2/3 + 3/5; 1. - 2/3 + 3/5; 1 - 2/3 + 2 I; 1. - 2/3 + 2 I"#,
      r#"0.33333333333333337 + 2.*I"#,
    );
  }
  #[test]
  fn plus_23() {
    assert_case(
      r#"1. + 2. + 3.; 1 + 2/3 + 3/5; 1 - 2/3 + 3/5; 1. - 2/3 + 3/5; 1 - 2/3 + 2 I; 1. - 2/3 + 2 I; a + 2 a + 3 a q"#,
      r#"3*a + 3*a*q"#,
    );
  }
  #[test]
  fn plus_24() {
    assert_case(
      r#"1. + 2. + 3.; 1 + 2/3 + 3/5; 1 - 2/3 + 3/5; 1. - 2/3 + 3/5; 1 - 2/3 + 2 I; 1. - 2/3 + 2 I; a + 2 a + 3 a q; a - 2 a + 3 a q"#,
      r#"-a + 3*a*q"#,
    );
  }
  #[test]
  fn plus_25() {
    assert_case(
      r#"1. + 2. + 3.; 1 + 2/3 + 3/5; 1 - 2/3 + 3/5; 1. - 2/3 + 3/5; 1 - 2/3 + 2 I; 1. - 2/3 + 2 I; a + 2 a + 3 a q; a - 2 a + 3 a q; a - (5+ a+ 2 b) + 3 a q"#,
      r#"-5 - 2*b + 3*a*q"#,
    );
  }
  #[test]
  fn plus_26() {
    assert_case(
      r#"1. + 2. + 3.; 1 + 2/3 + 3/5; 1 - 2/3 + 3/5; 1. - 2/3 + 3/5; 1 - 2/3 + 2 I; 1. - 2/3 + 2 I; a + 2 a + 3 a q; a - 2 a + 3 a q; a - (5+ a+ 2 b) + 3 a q; a - 2 (5+ a+ 2 b) + 3 a q"#,
      r#"a - 2*(5 + a + 2*b) + 3*a*q"#,
    );
  }
  #[test]
  fn times_6() {
    assert_case(r#"1.  2.  3.; 1 * 2/3 * 3/5"#, r#"2 / 5"#);
  }
  #[test]
  fn minus_18() {
    assert_case(
      r#"1.  2.  3.; 1 * 2/3 * 3/5; 1 (- 2/3) ( 3/5)"#,
      r#"-2 / 5"#,
    );
  }
  #[test]
  fn minus_19() {
    assert_case(
      r#"1.  2.  3.; 1 * 2/3 * 3/5; 1 (- 2/3) ( 3/5); 1. (- 2/3) ( 3 / 5)"#,
      r#"-0.39999999999999997"#,
    );
  }
  #[test]
  fn minus_20() {
    assert_case(
      r#"1.  2.  3.; 1 * 2/3 * 3/5; 1 (- 2/3) ( 3/5); 1. (- 2/3) ( 3 / 5); 1 (- 2/3) (2 I)"#,
      r#"(-4*I)/3"#,
    );
  }
  #[test]
  fn minus_21() {
    assert_case(
      r#"1.  2.  3.; 1 * 2/3 * 3/5; 1 (- 2/3) ( 3/5); 1. (- 2/3) ( 3 / 5); 1 (- 2/3) (2 I); 1. (- 2/3) (2 I)"#,
      r#"0. - 1.3333333333333333*I"#,
    );
  }
  #[test]
  fn expression_14() {
    assert_case(
      r#"1.  2.  3.; 1 * 2/3 * 3/5; 1 (- 2/3) ( 3/5); 1. (- 2/3) ( 3 / 5); 1 (- 2/3) (2 I); 1. (- 2/3) (2 I); a ( 2 a) ( 3 a q)"#,
      r#"6*a^3*q"#,
    );
  }
  #[test]
  fn power_10() {
    assert_case(r#"2^0"#, r#"1"#);
  }
  #[test]
  fn divide_22() {
    assert_case(r#"2^0; (2/3)^0"#, r#"1"#);
  }
  #[test]
  fn power_11() {
    assert_case(r#"2^0; (2/3)^0; 2.^0"#, r#"1."#);
  }
  #[test]
  fn power_12() {
    assert_case(r#"2^0; (2/3)^0; 2.^0; 2^1"#, r#"2"#);
  }
  #[test]
  fn divide_23() {
    assert_case(r#"2^0; (2/3)^0; 2.^0; 2^1; (2/3)^1"#, r#"2 / 3"#);
  }
  #[test]
  fn power_13() {
    assert_case(r#"2^0; (2/3)^0; 2.^0; 2^1; (2/3)^1; 2.^1"#, r#"2."#);
  }
  #[test]
  fn power_14() {
    assert_case(r#"2^0; (2/3)^0; 2.^0; 2^1; (2/3)^1; 2.^1; 2^(3)"#, r#"8"#);
  }
  #[test]
  fn divide_24() {
    assert_case(
      r#"2^0; (2/3)^0; 2.^0; 2^1; (2/3)^1; 2.^1; 2^(3); (1/2)^3"#,
      r#"1 / 8"#,
    );
  }
  #[test]
  fn minus_22() {
    assert_case(
      r#"2^0; (2/3)^0; 2.^0; 2^1; (2/3)^1; 2.^1; 2^(3); (1/2)^3; 2^(-3)"#,
      r#"1 / 8"#,
    );
  }
  #[test]
  fn minus_23() {
    assert_case(
      r#"2^0; (2/3)^0; 2.^0; 2^1; (2/3)^1; 2.^1; 2^(3); (1/2)^3; 2^(-3); (1/2)^(-3)"#,
      r#"8"#,
    );
  }
  #[test]
  fn minus_24() {
    assert_case(r#"(-I)^(2/3)"#, r#"-(-1)^(2/3)"#);
  }
  // I^(p/q) = (-1)^(p/(2q)), Wolfram's canonical form for the imaginary unit.
  #[test]
  fn imaginary_unit_rational_power() {
    assert_case(r#"I^(1/2)"#, r#"(-1)^(1/4)"#);
    assert_case(r#"I^(1/3)"#, r#"(-1)^(1/6)"#);
    assert_case(r#"I^(2/3)"#, r#"(-1)^(1/3)"#);
    assert_case(r#"I^(3/2)"#, r#"(-1)^(3/4)"#);
    assert_case(r#"I^(5/2)"#, r#"-(-1)^(1/4)"#);
    assert_case(r#"I^(-1/2)"#, r#"-(-1)^(3/4)"#);
  }
  #[test]
  fn sqrt_of_imaginary_unit() {
    assert_case(r#"Sqrt[I]"#, r#"(-1)^(1/4)"#);
    assert_case(r#"Sqrt[-I]"#, r#"-(-1)^(3/4)"#);
    // Round-trips: (Sqrt[I])^2 = I.
    assert_case(r#"Sqrt[I]^2"#, r#"I"#);
  }
  #[test]
  fn power_15() {
    assert_case(r#"(a^"w")^2"#, r#"a^(2*"w")"#);
  }
  #[test]
  fn divide_25() {
    assert_case(r#"(a^(1/2))^3."#, r#"a ^ 1.5"#);
  }
  #[test]
  fn power_16() {
    assert_case(r#"(a^(.3))^3."#, r#"a^0.8999999999999999"#);
  }
  #[test]
  fn harmonic_number() {
    assert_case(r#"HarmonicNumber[-1.5]"#, r#"0.6137056388801093"#);
  }
  #[test]
  fn integer_literal_15() {
    assert_case(r#"1234567890"#, r#"1234567890"#);
  }
  #[test]
  fn integer_literal_16() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890"#,
      r#"-1234567890"#,
    );
  }
  #[test]
  fn integer_literal_17() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890"#,
      r#"-1234567890"#,
    );
  }
  #[test]
  fn integer_literal_18() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890"#,
      r#"-1234567890"#,
    );
  }
  #[test]
  fn integer_literal_19() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890"#,
      r#"-1234567890"#,
    );
  }
  #[test]
  fn integer_literal_20() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890"#,
      r#"-1234567890"#,
    );
  }
  #[test]
  fn integer_literal_21() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890"#,
      r#"-9934567890"#,
    );
  }
  #[test]
  fn integer_literal_22() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321"#,
      r#"12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_23() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890"#,
      r#"-1234567890"#,
    );
  }
  #[test]
  fn integer_literal_24() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321"#,
      r#"12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_25() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321"#,
      r#"12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_26() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329"#,
      r#"92345678900987654329"#,
    );
  }
  #[test]
  fn integer_literal_27() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321"#,
      r#"12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_28() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321"#,
      r#"12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_29() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321"#,
      r#"12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_30() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321; 12345678900987654321"#,
      r#"12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_31() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321; 12345678900987654321; -12345678900987654321"#,
      r#"-12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_32() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321; 12345678900987654321; -12345678900987654321; -12345678900987654321"#,
      r#"-12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_33() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321; 12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321"#,
      r#"-12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_34() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321; 12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321"#,
      r#"-12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_35() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321; 12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321"#,
      r#"-12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_36() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321; 12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321"#,
      r#"-12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_37() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321; 12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -99345678900987654321"#,
      r#"-99345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_38() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321; 12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -99345678900987654321; -12345678900987654321"#,
      r#"-12345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_39() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321; 12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -99345678900987654321; -12345678900987654321; -99345678900987654321"#,
      r#"-99345678900987654321"#,
    );
  }
  #[test]
  fn integer_literal_40() {
    assert_case(
      r#"1234567890; 1234567890; 1234567890; 1234567890; 9934567890; 1234567890; 1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -1234567890; -9934567890; 12345678900987654321; -1234567890; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 92345678900987654329; 12345678900987654321; 12345678900987654321; 12345678900987654321; 12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -12345678900987654321; -99345678900987654321; -12345678900987654321; -99345678900987654321; -12345678900987654321"#,
      r#"-12345678900987654321"#,
    );
  }
}

/// wolframscript's largest representable number is `$MaxNumber`, about
/// `1.605*10^1355718576299609`. A power past it answers `Overflow[]` (or
/// `Underflow[]` on the way to zero) with a `General::ovfl`/`General::unfl`
/// message. Woxi used to leave `2^(10^18/3)` symbolic and to *hang* on
/// `2^(10^20)`, trying to materialize a number with 3*10^19 digits.
mod power_overflow {
  use woxi::interpret;

  // A subnormal machine number keeps its value in arbitrary-precision
  // arithmetic (astro-float read it as half of it).
  #[test]
  fn subnormal_times_promoted_number() {
    assert_eq!(
      interpret(
        "{Round[10^6 (8.^(-345.) * 10.^310)], \
          Round[10^14 (4.9*^-320 * 10.^310)]}"
      )
      .unwrap(),
      "{27162, 49001}"
    );
  }

  // A promoted integer power is taken by repeated squaring and a
  // non-integer one through a cached logarithm of its base; both keep the
  // values exact to their precision.
  #[test]
  fn promoted_powers_keep_their_values() {
    assert_eq!(
      interpret(
        "{Precision[2.^2000], 2.^2000 == 2^2000, \
          Round[10^10 ((2.^1000)^2.5/2^2500)], \
          Round[10^10 (1.5^2000.5/1.5^2000)/Sqrt[1.5]], \
          Round[10^10 (1.5^2000.5 + 1.5^2000.5)/1.5^2000.5]}"
      )
      .unwrap(),
      "{15.653559774527023, True, 10000000000, 10000000000, 20000000000}"
    );
  }

  // A machine zero times a number promoted past the machine range is the
  // machine zero (wolframscript), not an arbitrary-precision zero.
  #[test]
  fn machine_zero_times_promoted_number() {
    assert_eq!(
      interpret("ToString[4.^-3000. * 4.^3000., InputForm]").unwrap(),
      "0."
    );
    assert_eq!(
      interpret("ToString[0. * 10.^400 * 3, InputForm]").unwrap(),
      "0."
    );
  }

  #[test]
  fn a_power_past_max_number_overflows() {
    assert_eq!(interpret("2^(10^18/3)").unwrap(), "Overflow[]");
    assert_eq!(interpret("2^(10^20)").unwrap(), "Overflow[]");
    assert_eq!(interpret("3^(10^18/7)").unwrap(), "Overflow[]");
    assert_eq!(interpret("10^(10^18)").unwrap(), "Overflow[]");
    // A machine-real base is sized the same way.
    assert_eq!(interpret("2.0^(10^18)").unwrap(), "Overflow[]");
  }

  #[test]
  fn a_power_past_min_number_underflows() {
    assert_eq!(interpret("2^(-10^18/3)").unwrap(), "Underflow[]");
    assert_eq!(interpret("2^(-10^20)").unwrap(), "Underflow[]");
  }

  // The guard sizes the *value*, so a base of magnitude 1 and a tiny
  // exponent are untouched however large the other operand is.
  #[test]
  fn magnitude_one_bases_and_tiny_exponents_are_untouched() {
    assert_eq!(interpret("1^(10^20)").unwrap(), "1");
    assert_eq!(interpret("(-1)^(10^20)").unwrap(), "1");
    assert_eq!(interpret("0^(10^20)").unwrap(), "0");
    assert_eq!(
      interpret("2^(1/(10^20))").unwrap(),
      "2^(1/100000000000000000000)"
    );
    // Large but representable stays exact.
    assert_eq!(
      interpret("Length[IntegerDigits[2^100000]]").unwrap(),
      "30103"
    );
  }
}

mod set_precision {
  use woxi::interpret;

  // A number written with fewer digits than it holds is the binary value on
  // its limb grid; a higher precision shows the binary digits past the
  // decimal ones it was written with.
  #[test]
  fn raising_a_literal_shows_its_binary_value() {
    assert_eq!(
      interpret("SetPrecision[3.7`20, 40]").unwrap(),
      "3.699999999999999999999999999999999999999412252824588856246`40."
    );
    assert_eq!(
      interpret("SetAccuracy[3.7`20, 40]").unwrap(),
      "3.699999999999999999999999999999999999999412252824588856246`40.568201724066995"
    );
    assert_eq!(
      interpret("SetPrecision[0.001`10, 40]").unwrap(),
      "0.0009999999999999999999999999999999999986599364400625922409`40."
    );
    assert_eq!(interpret("SetPrecision[1.5`20, 40]").unwrap(), "1.5`40.");
  }

  // Like N, SetPrecision leaves an exact rational exponent of a symbolic
  // power exact, at any precision.
  #[test]
  fn keeps_exact_exponents() {
    assert_eq!(
      interpret("SetPrecision[x^2 - 1/y + Sqrt[z], 10]").unwrap(),
      "x^2 - 1.`10./y + Sqrt[z]"
    );
    assert_eq!(
      interpret("SetPrecision[x^3 + 2 x, MachinePrecision]").unwrap(),
      "2.*x + x^3"
    );
  }

  // Infinite precision is the exact value: a machine real's binary value
  // (LorenzAttractor runs NDSolve on SetPrecision[eqns, Infinity])
  #[test]
  fn infinity_gives_exact_values() {
    assert_eq!(
      interpret(
        "{SetPrecision[1., Infinity], SetPrecision[0.1, Infinity], SetPrecision[-0.25, Infinity], SetPrecision[1.5`30, Infinity], SetPrecision[1. + 2. I, Infinity], SetPrecision[{x == 1.5, f[2.5]}, Infinity], SetPrecision[x, Infinity]}"
      )
      .unwrap(),
      "{1, 3602879701896397/36028797018963968, -1/4, 3/2, 1 + 2*I, {x == 3/2, f[5/2]}, x}"
    );
    assert_eq!(
      interpret("SetPrecision[1.*^-20, Infinity]").unwrap(),
      "6646139978924579/664613997892457936451903530140172288"
    );
  }

  // Comparisons and rules have their numbers set too
  #[test]
  fn reaches_inside_comparisons_and_rules() {
    assert_eq!(
      interpret("{SetPrecision[{x == 1.5, a -> 2.5}, 20], SetPrecision[x == 1.5, MachinePrecision]}")
        .unwrap(),
      "{{x == 1.5`20., a -> 2.5`20.}, x == 1.5}"
    );
  }

  // Derivative is NHoldAll: the order and the function stay exact, only
  // the point gets the new precision
  #[test]
  fn keeps_derivative_order_exact() {
    assert_eq!(
      interpret(
        "{SetPrecision[Derivative[1][x][2], 8], SetPrecision[Derivative[2][f], 8], SetPrecision[Derivative[2][f][3], MachinePrecision], SetPrecision[x'[t] == -y[t], 8]}"
      )
      .unwrap(),
      "{Derivative[1][x][2.`8.], Derivative[2][f], Derivative[2][f][3.], Derivative[1][x][t] == -1.`8.*y[t]}"
    );
  }

  #[test]
  fn derivative_attributes_and_n() {
    assert_eq!(
      interpret(
        "{Attributes[Derivative], N[Derivative[2][f]], N[Derivative[2][f][x], 8], N[Derivative[3][f][1/2], 10]}"
      )
      .unwrap(),
      "{{NHoldAll}, Derivative[2][f], Derivative[2][f][x], Derivative[3][f][0.5`10.]}"
    );
  }

  #[test]
  fn set_accuracy_keeps_derivative_order_exact() {
    assert_eq!(
      interpret("SetAccuracy[Derivative[1][f][2], 5]").unwrap(),
      "Derivative[1][f][2.`5.301029995663981]"
    );
  }

  // A user-set NHoldFirst attribute is honored as well
  #[test]
  fn honors_user_nhold_attributes() {
    assert_eq!(
      interpret("SetAttributes[g, NHoldFirst]; SetPrecision[g[1, 2], 5]")
        .unwrap(),
      "g[1, 2.`5.]"
    );
  }

  // NDSolve still sees differential equations after SetPrecision
  #[test]
  fn ndsolve_on_set_precision_equations() {
    assert_eq!(
      interpret(
        "sol = NDSolve[SetPrecision[{x'[t] == -x[t], x[0] == 1}, 8], x, {t, 0, 1}, WorkingPrecision -> 8]; Round[100 x[1] /. sol[[1]]]"
      )
      .unwrap(),
      "37"
    );
  }

  #[test]
  fn integer_to_bigfloat() {
    assert_eq!(interpret("SetPrecision[3, 20]").unwrap(), "3.`20.");
  }

  #[test]
  fn rational_to_bigfloat() {
    assert_eq!(interpret("SetPrecision[3/4, 20]").unwrap(), "0.75`20.");
  }

  #[test]
  fn real_expands_to_binary_form() {
    // 2.1 in IEEE 754 double is 2.10000000000000008881784197001252323389...
    // wolframscript emits 38 fractional digits at precision 20.
    assert_eq!(
      interpret("SetPrecision[2.1, 20]").unwrap(),
      "2.10000000000000008881784197001252323389`20."
    );
  }

  #[test]
  fn list_maps_elementwise() {
    assert_eq!(
      interpret("SetPrecision[{1, 2, 3}, 20]").unwrap(),
      "{1.`20., 2.`20., 3.`20.}"
    );
  }

  #[test]
  fn symbolic_sum_converts_only_numeric_leaves() {
    // a + 2*b + 3*c → a + 2.`20.*b + 3.`20.*c
    assert_eq!(
      interpret("SetPrecision[a + 2*b + 3*c, 20]").unwrap(),
      "a + 2.`20.*b + 3.`20.*c"
    );
  }

  // A symbolic real constant numericizes to the requested precision (like
  // N[c, p]) rather than passing through unchanged. A bare symbol still
  // passes through. Verified against wolframscript.
  #[test]
  fn symbolic_constant_numericizes() {
    assert_eq!(
      interpret("SetPrecision[Pi, 5]").unwrap(),
      "3.1415926535897932385`5."
    );
    assert_eq!(
      interpret("SetPrecision[GoldenRatio, 10]").unwrap(),
      "1.61803398874989484820458683436563811772`10."
    );
    // A bare symbol is unaffected.
    assert_eq!(interpret("SetPrecision[x, 10]").unwrap(), "x");
  }

  #[test]
  fn machine_precision_demotes_numbers() {
    // SetPrecision[a + 2*b + 3*c, MachinePrecision] → a + 2.*b + 3.*c
    assert_eq!(
      interpret("SetPrecision[a + 2*b + 3*c, MachinePrecision]").unwrap(),
      "a + 2.*b + 3.*c"
    );
  }

  #[test]
  fn machine_precision_integer() {
    assert_eq!(
      interpret("SetPrecision[3, MachinePrecision]").unwrap(),
      "3."
    );
  }

  // The rewritten expression is evaluated again: setting the precision of
  // `Tanh[1]`'s only leaf makes the argument inexact, which is exactly what
  // lets `Tanh` evaluate. Woxi used to stop after the walk and answer with
  // the literal `Tanh[1.`3.]`.
  #[test]
  fn the_rewritten_expression_is_evaluated_again() {
    assert_eq!(
      interpret("ToString[SetPrecision[Tanh[1], 3]]").unwrap(),
      "0.762"
    );
    assert_eq!(
      interpret("SetPrecision[Tanh[1], 3]").unwrap(),
      "0.7615941559557648881`3.2585008449265427"
    );
    // A head with no numeric behavior keeps its converted leaf.
    assert_eq!(interpret("SetPrecision[f[1], 3]").unwrap(), "f[1.`3.]");
    // Nothing numeric to convert: no re-evaluation, no loop.
    assert_eq!(interpret("SetPrecision[x, 10]").unwrap(), "x");
  }
}

/// Arbitrary-precision arguments used to fall through every case of the
/// hyperbolic, inverse-circular/hyperbolic and Gamma/Erf functions, coming
/// back unevaluated — `Tanh[1.`20.]` rather than a number. Both halves were
/// missing: `N`'s arbitrary-precision evaluator had no entry for the
/// reciprocal functions at all, and the `_ast` functions had no `BigFloat`
/// branch. Values verified against wolframscript.
mod arbitrary_precision_transcendentals {
  use woxi::interpret;

  #[test]
  fn hyperbolic_family() {
    assert_eq!(
      interpret("Sinh[N[1/2, 20]]").unwrap(),
      "0.52109530549374736162242562641149155911`19.965782088755336"
    );
    assert_eq!(
      interpret("Cosh[N[1/2, 20]]").unwrap(),
      "1.12762596520638078522622516140267201255`20.636277902572626"
    );
    // A function and its reciprocal share one condition number, so the
    // precision markers of these three pairs have to agree exactly.
    assert_eq!(
      interpret("Precision[Csch[N[1/2, 20]]] == Precision[Sinh[N[1/2, 20]]]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Precision[Sech[N[1/2, 20]]] == Precision[Cosh[N[1/2, 20]]]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Precision[Coth[N[1/2, 20]]] == Precision[Tanh[N[1/2, 20]]]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Csch[N[1/2, 20]]").unwrap(),
      "1.91903475133494371949220287872700615959`19.965782088755336"
    );
    assert_eq!(
      interpret("Coth[N[1/2, 20]]").unwrap(),
      "2.16395341373865284877000401021802311709`19.881723602858166"
    );
  }

  #[test]
  fn inverse_circular_and_hyperbolic_family() {
    assert_eq!(
      interpret("ArcTan[N[1/2, 20]]").unwrap(),
      "0.46364760900080611621425623146121440203`20.064128033169684"
    );
    assert_eq!(
      interpret("ArcCot[N[1/2, 20]]").unwrap(),
      "1.10714871779409050301706546017853704007`20.442145970092128"
    );
    assert_eq!(
      interpret("ArcSinh[N[1/2, 20]]").unwrap(),
      "0.48121182505960344749775891342436842313`20.031821293103135"
    );
    assert_eq!(
      interpret("ArcTanh[N[1/2, 20]]").unwrap(),
      "0.54930614433405484569762261846126285232`19.91590571596062"
    );
    assert_eq!(
      interpret("ArcCsch[N[1/2, 20]]").unwrap(),
      "1.44363547517881034249327674027310526941`20.207912552158817"
    );
  }

  #[test]
  fn gamma_and_error_functions() {
    assert_eq!(
      interpret("Gamma[N[1/2, 20]]").unwrap(),
      "1.7724538509055160272981674833411451828`20.007996872469224"
    );
    assert_eq!(
      interpret("LogGamma[N[1/2, 20]]").unwrap(),
      "0.57236494292470008707171367567652935582`19.76566989804507"
    );
    assert_eq!(
      interpret("Erf[N[1/2, 20]]").unwrap(),
      "0.52049987781304653768274665389196452874`20.073569188719144"
    );
  }

  // The same functions through `N[…, p]` on an *exact* argument, which the
  // arbitrary-precision evaluator could not reach either.
  #[test]
  fn n_reaches_the_reciprocal_functions() {
    assert_eq!(
      interpret("N[Sech[1], 20]").unwrap(),
      "0.64805427366388539957497735322615032311`20."
    );
    assert_eq!(
      interpret("N[Csch[1], 20]").unwrap(),
      "0.85091812823932154513384276328717528418`20."
    );
    // `Coth`/`Cot` go through cosh/sinh and cos/sin rather than `1/Tanh`
    // and `1/Tan`, which would cost a unit in the last displayed digit.
    assert_eq!(
      interpret("N[Coth[1], 20]").unwrap(),
      "1.31303528549933130363616124693084783291`20."
    );
    assert_eq!(
      interpret("N[ArcCot[1/2], 20]").unwrap(),
      "1.10714871779409050301706546017853704007`20."
    );
    assert_eq!(
      interpret("N[LogGamma[1/2], 20]").unwrap(),
      "0.57236494292470008707171367567652935582`20."
    );
  }

  // An argument outside the real branch is left to the function's own
  // handling rather than becoming an evaluation error.
  #[test]
  fn an_argument_off_the_real_branch_falls_through() {
    assert_eq!(
      interpret("ArcCosh[0.000000000000000000000000000000000000000]").unwrap(),
      "1.5707963267948966192313216916397514420985846996875529104875`39.*I"
    );
  }
}

mod set_accuracy {
  use woxi::interpret;

  // The numericized expression evaluates, as with SetPrecision: it used to
  // stay `Sin[2.`20.30…]`.
  #[test]
  fn evaluates_the_numericized_expression() {
    assert_eq!(
      interpret(
        "{Head[SetAccuracy[Sin[2], 20]], Round[10^9 Accuracy[SetAccuracy[Tanh[7/3], 40]]], \
          Head[SetAccuracy[Log10[Log[2]], 20]]}"
      )
      .unwrap(),
      "{Real, 41432777257, Real}"
    );
    assert_eq!(
      interpret("SetAccuracy[x + Sin[2], 20] - x // Head").unwrap(),
      "Real"
    );
  }

  // Like N, SetAccuracy leaves an exact rational exponent of a symbolic power
  // exact, so the result is still a polynomial in its variables; only a
  // non-rational exponent is numericized.
  #[test]
  fn keeps_exact_exponents() {
    assert_eq!(
      interpret("SetAccuracy[x^2 + 3 y^(1/2) - 2/z, 4]").unwrap(),
      "x^2 + 3.`4.477121254719663*Sqrt[y] - 2.`4.301029995663981/z"
    );
    assert_eq!(
      interpret("SetAccuracy[x^Pi, 4]").unwrap(),
      "x^3.1415926535897932385`4.497149872694134"
    );
  }

  // SetAccuracy[x, a] gives x at precision a + Log10[|x|]. An integer power of
  // ten makes the precision tag exact: 100 -> precision 3 + 2 = 5.
  #[test]
  fn integer_power_of_ten() {
    assert_eq!(interpret("SetAccuracy[100, 3]").unwrap(), "100.`5.");
  }

  // x = 1 has Log10 = 0, so accuracy and precision coincide.
  #[test]
  fn unit_value_precision_equals_accuracy() {
    assert_eq!(interpret("SetAccuracy[1.0, 20]").unwrap(), "1.`20.");
  }

  // A machine real keeps its full binary expansion at the derived precision.
  #[test]
  fn real_value() {
    assert_eq!(
      interpret("SetAccuracy[123.456, 2]").unwrap(),
      "123.4560000000000030695`4.091512201627772"
    );
  }

  // Zero carries the accuracy directly in the `0``a` form.
  #[test]
  fn zero_uses_accuracy_form() {
    assert_eq!(interpret("SetAccuracy[0, 5]").unwrap(), "0``5.");
  }

  // Maps elementwise; each element's precision reflects its own magnitude.
  #[test]
  fn list_maps_elementwise() {
    assert_eq!(
      interpret("SetAccuracy[{1, 2, 3}, 4]").unwrap(),
      "{1.`4., 2.`4.301029995663981, 3.`4.477121254719663}"
    );
  }

  // Numeric leaves convert; bare symbols pass through.
  #[test]
  fn symbolic_sum_converts_only_numeric_leaves() {
    assert_eq!(
      interpret("SetAccuracy[a + 100*b, 3]").unwrap(),
      "a + 100.`5.*b"
    );
  }
}

mod number_digit_extended {
  use super::*;

  #[test]
  fn exact_rationals_and_constants() {
    // Previously unevaluated: rationals and symbolic numeric constants
    assert_eq!(interpret("NumberDigit[5/7, -2]").unwrap(), "1");
    assert_eq!(interpret("NumberDigit[1/3, -10]").unwrap(), "3");
    assert_eq!(interpret("NumberDigit[1/7, -7]").unwrap(), "1");
    assert_eq!(interpret("NumberDigit[-5/7, -1]").unwrap(), "7");
    assert_eq!(interpret("NumberDigit[Pi, -3]").unwrap(), "1");
    assert_eq!(interpret("NumberDigit[Pi, 0]").unwrap(), "3");
    assert_eq!(interpret("NumberDigit[E, -4]").unwrap(), "2");
    assert_eq!(interpret("NumberDigit[Sqrt[2], -5]").unwrap(), "1");
    // Deep digits via arbitrary precision
    assert_eq!(interpret("NumberDigit[Pi, -50]").unwrap(), "0");
  }

  #[test]
  fn base_form() {
    assert_eq!(interpret("NumberDigit[255, 1, 16]").unwrap(), "15");
    assert_eq!(interpret("NumberDigit[255, 0, 16]").unwrap(), "15");
    assert_eq!(interpret("NumberDigit[10, 2, 2]").unwrap(), "0");
    assert_eq!(interpret("NumberDigit[2^200, 60, 2]").unwrap(), "0");
    assert_eq!(
      interpret("NumberDigit[100, 1, 1]").unwrap(),
      "NumberDigit[100, 1, 1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "NumberDigit::rbase: Base 1 is not a real number greater than 1."
      )),
      "expected rbase message, got {msgs:?}"
    );
  }

  #[test]
  fn list_positions() {
    assert_eq!(
      interpret("NumberDigit[123.456, {2, 1, 0, -1}]").unwrap(),
      "{1, 2, 3, 4}"
    );
    assert_eq!(
      interpret("NumberDigit[2/3, {-1, -2, -3}]").unwrap(),
      "{6, 6, 6}"
    );
  }

  #[test]
  fn machine_precision_indeterminate() {
    // Digits finer than one ulp of the machine real are Indeterminate
    assert_eq!(interpret("NumberDigit[123.456, -13]").unwrap(), "0");
    assert_eq!(
      interpret("NumberDigit[123.456, -14]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(interpret("NumberDigit[0.1, -17]").unwrap(), "Indeterminate");
    assert_eq!(
      interpret("NumberDigit[1000000.0, -10]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(interpret("NumberDigit[1000000.0, -9]").unwrap(), "0");
  }

  #[test]
  fn messages() {
    // Non-integer position: badspec (previously a hard error)
    assert_eq!(
      interpret("NumberDigit[123.456, 1.5]").unwrap(),
      "NumberDigit[123.456, 1.5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "NumberDigit::badspec: Argument 1.5 at position 2 should be an integer or a list of integers."
      )),
      "expected badspec message, got {msgs:?}"
    );
    assert_eq!(interpret("NumberDigit[x, 1]").unwrap(), "NumberDigit[x, 1]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m
          .contains("NumberDigit::num: Argument x should be a number.")),
      "expected num message, got {msgs:?}"
    );
  }
}

// Mod[m, n] with exact real (but non-rational) operands must stay exact,
// following Mod[m, n] = m - n*Floor[m/n], rather than collapsing to a
// machine-precision real. Regression for `Mod[GoldenRatio, 1]` returning
// 0.618... instead of `-1 + GoldenRatio`.
mod mod_exact_symbolic {
  use super::*;

  #[test]
  fn golden_ratio_mod_one() {
    assert_eq!(
      interpret("Mod[GoldenRatio, 1]").unwrap(),
      "-1 + GoldenRatio"
    );
  }

  #[test]
  fn pi_mod_integer() {
    assert_eq!(interpret("Mod[Pi, 1]").unwrap(), "-3 + Pi");
    assert_eq!(interpret("Mod[Pi, 2]").unwrap(), "-2 + Pi");
  }

  #[test]
  fn e_mod_one() {
    assert_eq!(interpret("Mod[E, 1]").unwrap(), "-2 + E");
    assert_eq!(interpret("Mod[2 E, 1]").unwrap(), "-5 + 2*E");
  }

  #[test]
  fn sqrt_mod_one() {
    assert_eq!(interpret("Mod[Sqrt[2], 1]").unwrap(), "-1 + Sqrt[2]");
    assert_eq!(interpret("Mod[Sqrt[10], 2]").unwrap(), "-2 + Sqrt[10]");
  }

  #[test]
  fn integer_mod_irrational() {
    assert_eq!(interpret("Mod[5, Pi]").unwrap(), "5 - Pi");
  }

  #[test]
  fn negative_irrational_dividend() {
    assert_eq!(interpret("Mod[-Pi, 2]").unwrap(), "4 - Pi");
    assert_eq!(interpret("Mod[-E, 1]").unwrap(), "3 - E");
  }

  // Exact cancellation: the floor is taken after the symbolic quotient
  // simplifies, so multiples of the modulus reduce to exact zero / fraction.
  #[test]
  fn commensurate_irrationals_cancel() {
    assert_eq!(interpret("Mod[2 Pi, Pi]").unwrap(), "0");
    assert_eq!(interpret("Mod[3 Pi/2, Pi]").unwrap(), "Pi/2");
    assert_eq!(interpret("Mod[5 Pi, 2 Pi]").unwrap(), "Pi");
    assert_eq!(interpret("Mod[10 E, E]").unwrap(), "0");
  }

  // Modulus larger than the dividend leaves it unchanged (Floor = 0).
  #[test]
  fn dividend_below_modulus() {
    assert_eq!(interpret("Mod[GoldenRatio, 2]").unwrap(), "GoldenRatio");
    assert_eq!(interpret("Mod[EulerGamma, 1]").unwrap(), "EulerGamma");
  }

  // Machine-real operands keep the numeric (inexact) result.
  #[test]
  fn machine_real_stays_numeric() {
    assert_eq!(interpret("Mod[10.5, 3]").unwrap(), "1.5");
    assert_eq!(interpret("Mod[Pi, 2.0]").unwrap(), "1.1415926535897931");
  }

  // Purely symbolic (non-numeric) arguments stay unevaluated.
  #[test]
  fn non_numeric_symbol_unevaluated() {
    assert_eq!(interpret("Mod[a, 1]").unwrap(), "Mod[a, 1]");
    assert_eq!(interpret("Mod[x, 2]").unwrap(), "Mod[x, 2]");
  }

  // Three-argument offset form also stays exact.
  #[test]
  fn three_arg_exact() {
    assert_eq!(interpret("Mod[Pi, 2, -1]").unwrap(), "-4 + Pi");
    assert_eq!(interpret("Mod[Pi, 1, 1]").unwrap(), "-2 + Pi");
    assert_eq!(interpret("Mod[7 Pi/2, Pi, 1]").unwrap(), "Pi/2");
  }

  // Gaussian Mod also applies when the complex operand has machine-real
  // parts (it used to stay unevaluated, which blanked ComplexPlot of Mod).
  #[test]
  fn gaussian_mod_machine_reals() {
    assert_eq!(interpret("Mod[3.5 + 4.5 I, 2]").unwrap(), "-0.5 + 0.5*I");
    assert_eq!(interpret("Mod[2.5 I, 2]").unwrap(), "0. + 0.5*I");
    assert_eq!(interpret("Mod[1.5 + 0.5 I, 1]").unwrap(), "-0.5 + 0.5*I");
  }
}

// Division-by-zero behavior for Mod / Quotient / QuotientRemainder.
// Verified against wolframscript (InputForm).
mod zero_divisor {
  use super::*;

  #[test]
  fn infinite_dividends_do_not_treat_zero_as_negative() {
    for (code, expected, reciprocal_message) in [
      ("Divide[Infinity, 0]", "ComplexInfinity", true),
      ("Divide[-Infinity, 0]", "ComplexInfinity", true),
      ("Divide[ComplexInfinity, 0]", "ComplexInfinity", true),
      ("Divide[Indeterminate, 0]", "Indeterminate", false),
      ("Indeterminate/0", "Indeterminate", true),
      ("ComplexInfinity/0", "ComplexInfinity", true),
      ("Infinity/0.", "ComplexInfinity", true),
      (
        "Divide[Divide[-77, Divide[0, 6]], Times[Divide[0, 3], -8]]",
        "ComplexInfinity",
        true,
      ),
      ("Divide[Divide[0, 0], 0]", "Indeterminate", false),
    ] {
      let output = interpret_with_stdout(code).unwrap();
      assert_eq!(output.result, expected, "{code}");
      assert_eq!(
        output
          .warnings
          .iter()
          .any(|warning| warning.contains("Power::infy:")),
        reciprocal_message,
        "{code}: {:?}",
        output.warnings
      );
    }
    for divisor in ["-2", "-2.5", "-3/2"] {
      assert_eq!(
        interpret(&format!("ComplexInfinity/({divisor})")).unwrap(),
        "ComplexInfinity"
      );
      assert_eq!(
        interpret(&format!("Infinity/({divisor})")).unwrap(),
        "-Infinity"
      );
    }
  }

  #[test]
  fn real_division_by_zero_does_not_error() {
    // Regression: real / 0 used to raise a hard "Division by zero" error
    // instead of returning ComplexInfinity (or Indeterminate for 0./0) with
    // the Power::infy message, matching wolframscript's `/`-operator behavior.
    assert_eq!(interpret("1.5/0").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("Divide[1.5, 0]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("0./0").unwrap(), "Indeterminate");
    // Integer forms keep working.
    assert_eq!(interpret("5/0").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("0/0").unwrap(), "Indeterminate");
    assert_eq!(interpret("a/0").unwrap(), "ComplexInfinity");
    // The Power::infy reciprocal message is emitted (not a thrown error).
    let r = interpret_with_stdout("1.5/0").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("Power::infy: Infinite expression")),
      "expected Power::infy message, got: {:?}",
      r.warnings
    );
    // 0./0 names the real dividend in the indeterminate message.
    let r = interpret_with_stdout("0./0").unwrap();
    assert_eq!(r.result, "Indeterminate");
    assert!(r.warnings.iter().any(|w| w.contains(
      "Infinity::indet: Indeterminate expression 0. ComplexInfinity encountered."
    )));
  }

  #[test]
  fn explicit_divide_machine_numerator_message_layout() {
    let prefix = "Divide::infy: Infinite expression ";
    let lead = " ".repeat(prefix.len());
    for (input, shown) in [
      ("-1.", "-1."),
      ("1.", "1."),
      ("-12.", "-12."),
      ("123456.", "123456."),
      ("123456.789", "123457."),
      ("1.0000001", "1."),
      ("0.99999999", "1."),
    ] {
      let r = interpret_with_stdout(&format!("Divide[{input},0]")).unwrap();
      assert_eq!(r.result, "ComplexInfinity");
      let width = shown.len();
      let expected = format!(
        "{lead}{shown}\n{prefix}{} encountered.\n{}0",
        "-".repeat(width),
        " ".repeat(prefix.len() + (width - 1) / 2)
      );
      assert!(r.warnings.contains(&expected), "{input}: {:?}", r.warnings);
    }
    for input in ["1.*^6", "999999.9"] {
      let r = interpret_with_stdout(&format!("Divide[{input},0]")).unwrap();
      let expected = format!(
        "{lead}     6\n{lead}1. 10\n{prefix}------ encountered.\n{lead}  0"
      );
      assert!(r.warnings.contains(&expected), "{input}: {:?}", r.warnings);
    }
    let r = interpret_with_stdout("Divide[-1.2345678*^-8,0]").unwrap();
    let expected = format!(
      "{lead}           -8\n{lead}-1.23457 10\n{prefix}------------- encountered.\n{lead}      0"
    );
    assert!(r.warnings.contains(&expected), "{:?}", r.warnings);
  }

  #[test]
  fn explicit_divide_head_uses_divide_infy_message() {
    // wolframscript distinguishes the explicit `Divide[]` head from the `/`
    // operator when a *numeric* numerator is divided by zero: the head reports
    // `Divide::infy` (and keeps the literal numerator in the 2D fraction),
    // whereas `/` desugars to `n*(1/0)` and reports `Power::infy` with a `1/0`
    // box. Verified against wolframscript.
    let pfx = "Divide::infy: Infinite expression ";
    let lead = " ".repeat(pfx.len());

    let r = interpret_with_stdout("Divide[5, 0]").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    let expected = format!("{lead}5\n{pfx}- encountered.\n{lead}0");
    assert!(
      r.warnings.contains(&expected),
      "Divide[5,0] message mismatch, got: {:?}",
      r.warnings
    );

    // Negative / real numerators widen the dash run to the numerator width.
    let r = interpret_with_stdout("Divide[-3, 0]").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    let expected = format!("{lead}-3\n{pfx}-- encountered.\n{lead}0");
    assert!(
      r.warnings.contains(&expected),
      "Divide[-3,0] message mismatch, got: {:?}",
      r.warnings
    );

    // 0/0 via the head is the indeterminate form with the Divide::indet tag.
    let r = interpret_with_stdout("Divide[0, 0]").unwrap();
    assert_eq!(r.result, "Indeterminate");
    let ipfx = "Divide::indet: Indeterminate expression ";
    let ilead = " ".repeat(ipfx.len());
    let expected = format!("{ilead}0\n{ipfx}- encountered.\n{ilead}0");
    assert!(
      r.warnings.contains(&expected),
      "Divide[0,0] message mismatch, got: {:?}",
      r.warnings
    );

    // Message bodies show machine Reals in wolframscript's 6-significant-
    // digit OutputForm — not the full-precision result form. Values that
    // round to integers retain their decimal point.
    let r = interpret_with_stdout("Divide[Plus[-7.9, Pi], 0]").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    let expected = format!(
      "{lead}-4.75841
{pfx}-------- encountered.
{lead}   0"
    );
    assert!(
      r.warnings.contains(&expected),
      "real-numerator message mismatch, got: {:?}",
      r.warnings
    );
    let r = interpret_with_stdout("Divide[123456.789, 0]").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "123457.
"
      )),
      "rounded-integral message mismatch, got: {:?}",
      r.warnings
    );

    // A symbolic numerator decays to `x*(1/0)` and keeps the Power::infy form.
    let r = interpret_with_stdout("Divide[x, 0]").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("Power::infy: Infinite expression")),
      "Divide[x,0] should fall through to Power::infy, got: {:?}",
      r.warnings
    );
    assert!(
      !r.warnings.iter().any(|w| w.contains("Divide::infy")),
      "Divide[x,0] should not emit Divide::infy, got: {:?}",
      r.warnings
    );

    // The `/` operator stays Power::infy even with a numeric numerator.
    let r = interpret_with_stdout("5/0").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("Power::infy: Infinite expression")),
      "5/0 operator should emit Power::infy, got: {:?}",
      r.warnings
    );
    assert!(
      !r.warnings.iter().any(|w| w.contains("Divide::infy")),
      "5/0 operator should not emit Divide::infy, got: {:?}",
      r.warnings
    );
  }

  // A rational numerator renders as a nested stacked fraction inside the
  // Divide::infy box, wrapped in -(…) when negative
  // (wolframscript-verified; found by the differential fuzzer, seed
  // 42607726).
  #[test]
  fn divide_infy_stacked_rational_numerator() {
    let pfx = "Divide::infy: Infinite expression ";
    let lead = " ".repeat(pfx.len());

    let r = interpret_with_stdout("Divide[-13/2, 0]").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    let expected = format!(
      "{lead}  13\n{lead}-(--)\n{lead}  2\n{pfx}----- encountered.\n{lead}  0"
    );
    assert!(
      r.warnings.contains(&expected),
      "Divide[-13/2,0] message mismatch, got: {:?}",
      r.warnings
    );

    let r = interpret_with_stdout("Divide[3/4, 0]").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    let expected =
      format!("{lead}3\n{lead}-\n{lead}4\n{pfx}- encountered.\n{lead}0");
    assert!(
      r.warnings.contains(&expected),
      "Divide[3/4,0] message mismatch, got: {:?}",
      r.warnings
    );

    // A wider denominator sets the inner box width; the numerator centers.
    let r = interpret_with_stdout("Divide[1/22, 0]").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    let expected =
      format!("{lead}1\n{lead}--\n{lead}22\n{pfx}-- encountered.\n{lead}0");
    assert!(
      r.warnings.contains(&expected),
      "Divide[1/22,0] message mismatch, got: {:?}",
      r.warnings
    );
  }

  #[test]
  fn power_zero_negative_renders_full_box() {
    // Regression: `Power[0, -1]` previously printed the `1` numerator with a
    // mis-indented box and dropped the `0` denominator. It must render the full
    // `1/0` fraction, and `Power[0, -n]` (n != 1) must render `0` with the
    // exponent as a superscript. Verified against wolframscript.
    let pfx = "Power::infy: Infinite expression ";
    let lead = " ".repeat(pfx.len());

    let r = interpret_with_stdout("Power[0, -1]").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    let expected = format!("{lead}1\n{pfx}- encountered.\n{lead}0");
    assert!(
      r.warnings.contains(&expected),
      "Power[0,-1] message mismatch, got: {:?}",
      r.warnings
    );

    // 0^-2 → superscript `-2` above the base `0`, a two-line box (no fraction
    // denominator line).
    let r = interpret_with_stdout("Power[0, -2]").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    let sup_lead = " ".repeat(pfx.len() + 1);
    let expected = format!("{sup_lead}-2\n{pfx}0   encountered.");
    assert!(
      r.warnings.contains(&expected),
      "Power[0,-2] superscript box mismatch, got: {:?}",
      r.warnings
    );
  }

  #[test]
  fn infinity_indeterminate_forms_emit_message() {
    // Indeterminate forms involving Infinity return Indeterminate AND emit the
    // Infinity::indet message (Woxi previously returned Indeterminate silently).
    let plus_cases = ["Infinity - Infinity", "2 Infinity - Infinity"];
    for input in plus_cases {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, "Indeterminate", "result for {input}");
      assert!(
        r.warnings.iter().any(|w| w.contains(
          "Infinity::indet: Indeterminate expression -Infinity + Infinity \
           encountered."
        )),
        "missing -Infinity + Infinity message for {input}: {:?}",
        r.warnings
      );
    }
    let times_cases = ["0 * Infinity", "Infinity / Infinity", "Infinity*0"];
    for input in times_cases {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, "Indeterminate", "result for {input}");
      assert!(
        r.warnings.iter().any(|w| w.contains(
          "Infinity::indet: Indeterminate expression 0 Infinity encountered."
        )),
        "missing 0 Infinity message for {input}: {:?}",
        r.warnings
      );
    }
    // ComplexInfinity names itself in the message.
    let r = interpret_with_stdout("0 * ComplexInfinity").unwrap();
    assert_eq!(r.result, "Indeterminate");
    assert!(r.warnings.iter().any(|w| w.contains(
      "Infinity::indet: Indeterminate expression 0 ComplexInfinity encountered."
    )));
    // A machine zero is as indeterminate as an exact one, and the message
    // lists the other factors in canonical order before the infinity.
    for (input, product) in [
      ("0. * ComplexInfinity", "0. ComplexInfinity"),
      ("0. * Infinity", "0. Infinity"),
      ("0 * (-Infinity)", "0 (-Infinity)"),
      ("Times[0, x, Infinity]", "0 x Infinity"),
      ("Times[y, 0., Infinity, x]", "0. x y Infinity"),
      ("0. * DirectedInfinity[I]", "0. (I Infinity)"),
    ] {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, "Indeterminate", "result for {input}");
      let expected = format!(
        "Infinity::indet: Indeterminate expression {product} encountered."
      );
      assert!(
        r.warnings.iter().any(|w| w.contains(&expected)),
        "expected {expected:?} for {input}: {:?}",
        r.warnings
      );
    }
    // Indeterminate propagation (already-Indeterminate operand) does NOT
    // re-emit the message.
    let r = interpret_with_stdout("Indeterminate + 1").unwrap();
    assert_eq!(r.result, "Indeterminate");
    assert!(!r.warnings.iter().any(|w| w.contains("Infinity::indet")));
  }

  #[test]
  fn mod_by_zero_is_indeterminate() {
    assert_eq!(interpret("Mod[3, 0]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Mod[0, 0]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Mod[3.5, 0]").unwrap(), "Indeterminate");
    // Symbolic dividend is still Indeterminate, not left as Mod[a, 0].
    assert_eq!(interpret("Mod[a, 0]").unwrap(), "Indeterminate");
  }

  #[test]
  fn mod3_by_zero_is_indeterminate() {
    assert_eq!(interpret("Mod[3, 0, 2]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Mod[a, 0, 2]").unwrap(), "Indeterminate");
  }

  #[test]
  fn quotient_by_zero_is_complex_infinity() {
    assert_eq!(interpret("Quotient[3, 0]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("Quotient[-5, 0]").unwrap(), "ComplexInfinity");
    // Symbolic dividend is treated as non-zero -> ComplexInfinity.
    assert_eq!(interpret("Quotient[a, 0]").unwrap(), "ComplexInfinity");
  }

  #[test]
  fn quotient_zero_over_zero_is_indeterminate() {
    assert_eq!(interpret("Quotient[0, 0]").unwrap(), "Indeterminate");
  }

  #[test]
  fn quotient3_by_zero() {
    // Effective numerator (n - d): non-zero -> ComplexInfinity, zero -> Indeterminate.
    assert_eq!(interpret("Quotient[3, 0, 1]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("Quotient[5, 0, 1]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("Quotient[1, 0, 1]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Quotient[0, 0, 0]").unwrap(), "Indeterminate");
  }

  #[test]
  fn quotient_remainder_by_zero_stays_symbolic() {
    assert_eq!(
      interpret("QuotientRemainder[3, 0]").unwrap(),
      "QuotientRemainder[3, 0]"
    );
    assert_eq!(
      interpret("QuotientRemainder[0, 0]").unwrap(),
      "QuotientRemainder[0, 0]"
    );
    assert_eq!(
      interpret("QuotientRemainder[a, 0]").unwrap(),
      "QuotientRemainder[a, 0]"
    );
  }
}

// Binomial[k, k] = 1 (any k) and LCM[] identity, verified against wolframscript.
// The factorial of a non-integer evaluates at arbitrary precision as
// Gamma[z + 1], although it stays unevaluated when exact.
mod factorial_arbitrary_precision {
  use super::*;

  #[test]
  fn n_of_a_non_integer_factorial() {
    for (code, expected) in [
      ("(7/3)!", "(7/3)!"),
      (
        "Round[10^29 N[(7/3)!, 30]]",
        "277815848043766421267997786471",
      ),
      ("Precision[N[(7/3)!, 30]]", "30."),
      ("N[(7/3)!, 30] == N[Gamma[10/3], 30]", "True"),
      ("N[(-7/3)!, 30] == N[Gamma[-4/3], 30]", "True"),
      ("N[Pi!, 30] == N[Gamma[Pi + 1], 30]", "True"),
      ("N[x + (7/3)!, 30] == x + N[Gamma[10/3], 30]", "True"),
      ("N[(1/3 + I)!, 30] == N[Gamma[4/3 + I], 30]", "True"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

// Powers of a reduced fraction are reduced: no GCD of the huge powers.
mod large_rational_powers {
  use super::*;

  #[test]
  fn stay_in_lowest_terms() {
    for (code, expected) in [
      ("(-2/3)^3", "-8/27"),
      ("(-2/3)^-3", "-27/8"),
      ("(1/3)^-4", "81"),
      ("(-1/3)^-3", "-27"),
      (
        "With[{r = (194/77)^5999}, \
         {Numerator[r] == 194^5999, Denominator[r] == 77^5999}]",
        "{True, True}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // Took 36 s when the powers were reduced again.
  #[test]
  fn n_of_a_huge_power_is_fast() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret("Floor[Log10[N[(194/77)^59999, 30]]] > 24000").unwrap(),
      "True"
    );
    assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());
  }
}

// Binomial and Multinomial of non-integer arguments evaluate at arbitrary
// precision, under N[…, p] and with arbitrary-precision arguments (#3783).
mod binomial_arbitrary_precision {
  use super::*;

  #[test]
  fn n_keeps_the_requested_precision() {
    for (code, expected) in [
      (
        "Precision /@ {N[Binomial[13/10, 7/10], 30], \
         N[Multinomial[13/10, 7/10], 30], N[Binomial[Sqrt[2], 1/3], 30]}",
        "{30., 30., 30.}",
      ),
      (
        "Round[10^29 {N[Binomial[13/10, 7/10], 30], \
         N[Multinomial[13/10, 7/10], 30], N[Binomial[Sqrt[2], 1/3], 30]}]",
        "{143704499456336093629002791729, \
         188657954139371379123540330247, \
         135406795275865642453758163867}",
      ),
      (
        "Round[10^28 N[Multinomial[13/10, 7/10, 21/10], 30]]",
        "119892129855570511433009879872",
      ),
      // The symmetry Binomial[n, k] == Binomial[n, n - k] holds at 30 digits.
      (
        "N[Binomial[13/10, 7/10], 30] == N[Binomial[13/10, 3/5], 30]",
        "True",
      ),
      // A pole of the denominator alone gives 0.
      (
        "N[{Binomial[-3/2, 5/2], Binomial[13/10, -2]}, 30]",
        "{0, 0}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn arbitrary_precision_arguments() {
    for (code, expected) in [
      (
        "Round[10^29 Binomial[1.3`30, 0.7`30]]",
        "143704499456336093629002791729",
      ),
      (
        "Round[10^28 Multinomial[1.3`30, 0.7`30]]",
        "18865795413937137912354033025",
      ),
      ("Binomial[5.`30, 2.`30]", "10.`30."),
      ("Binomial[1.3`30, x]", "Binomial[1.3`30., x]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod binomial_diagonal_and_lcm_empty {
  use super::*;

  #[test]
  fn binomial_diagonal_symbolic() {
    assert_eq!(interpret("Binomial[n, n]").unwrap(), "1");
    assert_eq!(interpret("Binomial[n + 1, n + 1]").unwrap(), "1");
    assert_eq!(interpret("Binomial[2 n, 2 n]").unwrap(), "1");
    assert_eq!(interpret("Binomial[a, a]").unwrap(), "1");
    assert_eq!(interpret("Binomial[Pi, Pi]").unwrap(), "1");
  }

  #[test]
  fn binomial_diagonal_exact_numeric() {
    assert_eq!(interpret("Binomial[5, 5]").unwrap(), "1");
    assert_eq!(interpret("Binomial[1/2, 1/2]").unwrap(), "1");
    assert_eq!(interpret("Binomial[-3, -3]").unwrap(), "1");
  }

  #[test]
  fn binomial_diagonal_inexact() {
    // Machine reals yield 1. (Real), not the exact integer.
    assert_eq!(interpret("Binomial[0.5, 0.5]").unwrap(), "1.");
    assert_eq!(interpret("Binomial[2.5, 2.5]").unwrap(), "1.");
  }

  #[test]
  fn binomial_offdiagonal_unaffected() {
    assert_eq!(interpret("Binomial[10, 3]").unwrap(), "120");
    assert_eq!(interpret("Binomial[n, 2]").unwrap(), "((-1 + n)*n)/2");
    assert_eq!(interpret("Binomial[n, 0]").unwrap(), "1");
  }

  #[test]
  fn lcm_empty_stays_symbolic() {
    // LCM[] is left unevaluated (unlike GCD[], which is 0).
    assert_eq!(interpret("LCM[]").unwrap(), "LCM[]");
    assert_eq!(interpret("GCD[]").unwrap(), "0");
    assert_eq!(interpret("LCM[4, 6]").unwrap(), "12");
  }
}

// Abs pulls real-constant factors out of a product (as their magnitude),
// drops |I| = 1, and is idempotent. All verified against wolframscript.
mod abs_simplifications {
  use super::*;

  #[test]
  fn abs_negative_real_constant_stays_exact() {
    // Regression: Abs[-Pi] used to numericize to 3.14159...
    assert_eq!(interpret("Abs[-Pi]").unwrap(), "Pi");
    assert_eq!(interpret("Abs[-Sqrt[2]]").unwrap(), "Sqrt[2]");
  }

  #[test]
  fn abs_pulls_real_coefficient() {
    assert_eq!(interpret("Abs[2 x]").unwrap(), "2*Abs[x]");
    assert_eq!(interpret("Abs[-2 x]").unwrap(), "2*Abs[x]");
    assert_eq!(interpret("Abs[-3 x y]").unwrap(), "3*Abs[x*y]");
    assert_eq!(interpret("Abs[-Pi x]").unwrap(), "Pi*Abs[x]");
    assert_eq!(interpret("Abs[x/2]").unwrap(), "Abs[x]/2");
  }

  #[test]
  fn abs_negation_removed() {
    assert_eq!(interpret("Abs[-x]").unwrap(), "Abs[x]");
    assert_eq!(interpret("Abs[-a]").unwrap(), "Abs[a]");
  }

  #[test]
  fn abs_imaginary_unit_dropped() {
    assert_eq!(interpret("Abs[I x]").unwrap(), "Abs[x]");
    assert_eq!(interpret("Abs[-I x]").unwrap(), "Abs[x]");
  }

  #[test]
  fn abs_idempotent() {
    assert_eq!(interpret("Abs[Abs[x]]").unwrap(), "Abs[x]");
  }

  // Abs[base^exp] = Abs[base]^exp for a real numeric exponent.
  #[test]
  fn abs_of_power() {
    assert_eq!(interpret("Abs[x^2]").unwrap(), "Abs[x]^2");
    assert_eq!(interpret("Abs[x^3]").unwrap(), "Abs[x]^3");
    assert_eq!(interpret("Abs[x^(1/2)]").unwrap(), "Sqrt[Abs[x]]");
    assert_eq!(interpret("Abs[x^-1]").unwrap(), "Abs[x]^(-1)");
    // Composes with the negation pull: Abs[-x^2] = Abs[x]^2.
    assert_eq!(interpret("Abs[-x^2]").unwrap(), "Abs[x]^2");
    // A symbolic exponent stays unevaluated.
    assert_eq!(interpret("Abs[x^n]").unwrap(), "Abs[x^n]");
  }

  // Fully symbolic products and genuine complex values are unchanged.
  #[test]
  fn abs_unaffected_cases() {
    assert_eq!(interpret("Abs[a x]").unwrap(), "Abs[a*x]");
    assert_eq!(interpret("Abs[x]").unwrap(), "Abs[x]");
    assert_eq!(interpret("Abs[3 + 4 I]").unwrap(), "5");
    assert_eq!(interpret("Abs[2 Pi]").unwrap(), "2*Pi");
  }

  // Abs of a real-valued numeric sum stays exact: a negative value is negated,
  // a non-negative value is returned unchanged (previously floatified).
  #[test]
  fn abs_real_sum_stays_exact() {
    assert_eq!(interpret("Abs[Sqrt[2] - 3]").unwrap(), "3 - Sqrt[2]");
    assert_eq!(interpret("Abs[Pi - 3]").unwrap(), "-3 + Pi");
    assert_eq!(interpret("Abs[E - 3]").unwrap(), "3 - E");
    assert_eq!(interpret("Abs[2 Pi - 7]").unwrap(), "7 - 2*Pi");
    assert_eq!(interpret("Abs[Sqrt[2] + 1]").unwrap(), "1 + Sqrt[2]");
    assert_eq!(interpret("Abs[-3 - Sqrt[2]]").unwrap(), "3 + Sqrt[2]");
    // A Real-leaf argument still collapses to a Real.
    assert_eq!(interpret("Abs[2.0 - Pi]").unwrap(), "1.1415926535897931");
  }

  // The Sqrt of a complex modulus must pull out perfect-square factors rather
  // than leaving e.g. Sqrt[8]; wolframscript returns 2 Sqrt[2].
  #[test]
  fn abs_complex_modulus_simplifies_sqrt() {
    assert_eq!(interpret("Abs[2 + 2 I]").unwrap(), "2*Sqrt[2]");
    assert_eq!(interpret("Abs[2 + 4 I]").unwrap(), "2*Sqrt[5]");
    assert_eq!(interpret("Abs[-3 - 6 I]").unwrap(), "3*Sqrt[5]");
    // A non-square modulus stays under the radical.
    assert_eq!(interpret("Abs[3 + I]").unwrap(), "Sqrt[10]");
    // Rational components.
    assert_eq!(interpret("Abs[1/2 + 1/2 I]").unwrap(), "1/Sqrt[2]");
  }

  // Exact complex numbers with radical or constant parts keep an exact
  // modulus Sqrt[Re^2 + Im^2] instead of collapsing to a machine real.
  #[test]
  fn abs_exact_complex_with_radicals() {
    assert_eq!(interpret("Abs[1 + I Sqrt[3]]").unwrap(), "2");
    assert_eq!(interpret("Abs[-1/2 - I Sqrt[3]]").unwrap(), "Sqrt[13]/2");
    assert_eq!(interpret("Abs[-1/2 - I Sqrt[3]/2]").unwrap(), "1");
    assert_eq!(interpret("Abs[Sqrt[2] + I Sqrt[3]]").unwrap(), "Sqrt[5]");
    assert_eq!(interpret("Abs[1 + Sqrt[2] I]").unwrap(), "Sqrt[3]");
    assert_eq!(interpret("Abs[1 + I Pi]").unwrap(), "Sqrt[1 + Pi^2]");
    assert_eq!(
      interpret("Abs[2 + b (1/2 - 1 + I Sqrt[3])] /. b -> -1").unwrap(),
      "Sqrt[37]/2"
    );
    // A Mod of the exact modulus stays exact.
    assert_eq!(
      interpret("Mod[Abs[-1 - (-1/2 + I Sqrt[3])], 1]").unwrap(),
      "-1 + Sqrt[13]/2"
    );
  }

  // Machine-precision complex numbers: `a. + b. I` stays Complex in Wolfram
  // (Head Complex), so Abs is a machine real — including when the imaginary
  // part is exactly 0. (`5. + 0. I`), and when the magnitude lands on a whole
  // number (`5.`, not `5`).
  #[test]
  fn abs_machine_complex() {
    // Nonzero imaginary part: result is a machine real, even on whole numbers.
    assert_eq!(interpret("Abs[3. + 4. I]").unwrap(), "5.");
    assert_eq!(interpret("Abs[3.0 + I]").unwrap(), "3.1622776601683795");
    // Zero imaginary part (regression: previously stayed unevaluated).
    assert_eq!(interpret("Abs[5. + 0. I]").unwrap(), "5.");
    assert_eq!(interpret("Abs[-2. + 0. I]").unwrap(), "2.");
    assert_eq!(interpret("Abs[0. + 0. I]").unwrap(), "0.");
    assert_eq!(interpret("Abs[1.5 + 0. I]").unwrap(), "1.5");
    // The now-evaluated magnitude flows into further computation.
    assert_eq!(
      interpret("Sqrt[Abs[5. + 0. I]]").unwrap(),
      "2.23606797749979"
    );
  }
}

// Sign is multiplicative: it pulls the sign of each real-constant factor out
// of a product (positive → 1, negative → -1) and Sign[I] = I, keeping the rest
// under a single Sign. All verified against wolframscript.
mod sign_simplifications {
  use super::*;

  #[test]
  fn sign_negation() {
    assert_eq!(interpret("Sign[-x]").unwrap(), "-Sign[x]");
    assert_eq!(interpret("Sign[-a]").unwrap(), "-Sign[a]");
  }

  #[test]
  fn sign_pulls_real_coefficient() {
    assert_eq!(interpret("Sign[2 x]").unwrap(), "Sign[x]");
    assert_eq!(interpret("Sign[-2 x]").unwrap(), "-Sign[x]");
    assert_eq!(interpret("Sign[-3 x y]").unwrap(), "-Sign[x*y]");
    assert_eq!(interpret("Sign[-Pi x]").unwrap(), "-Sign[x]");
    assert_eq!(interpret("Sign[x/2]").unwrap(), "Sign[x]");
  }

  #[test]
  fn sign_imaginary_factor() {
    assert_eq!(interpret("Sign[I x]").unwrap(), "I*Sign[x]");
    assert_eq!(interpret("Sign[-I x]").unwrap(), "-I*Sign[x]");
  }

  #[test]
  fn sign_idempotent() {
    assert_eq!(interpret("Sign[Sign[x]]").unwrap(), "Sign[x]");
  }

  // Sign[base^exp] = Sign[base]^exp for a real numeric exponent.
  #[test]
  fn sign_of_power() {
    assert_eq!(interpret("Sign[x^2]").unwrap(), "Sign[x]^2");
    assert_eq!(interpret("Sign[x^3]").unwrap(), "Sign[x]^3");
    assert_eq!(interpret("Sign[x^(1/2)]").unwrap(), "Sqrt[Sign[x]]");
    assert_eq!(interpret("Sign[x^n]").unwrap(), "Sign[x^n]");
  }

  // Fully symbolic products and genuine complex values are unchanged.
  #[test]
  fn sign_unaffected_cases() {
    assert_eq!(interpret("Sign[a b]").unwrap(), "Sign[a*b]");
    assert_eq!(interpret("Sign[a]").unwrap(), "Sign[a]");
    assert_eq!(interpret("Sign[-Pi]").unwrap(), "-1");
    assert_eq!(interpret("Sign[2 I]").unwrap(), "I");
  }
}

mod non_negative_non_positive {
  use super::*;

  // Real-valued numeric expressions are decided by sign, matching
  // Positive/Negative (previously NonNegative/NonPositive stayed unevaluated).
  #[test]
  fn non_negative_numeric_expressions() {
    assert_eq!(interpret("NonNegative[Pi - 3]").unwrap(), "True");
    assert_eq!(interpret("NonNegative[3 - Pi]").unwrap(), "False");
    assert_eq!(interpret("NonNegative[Sqrt[2] - 2]").unwrap(), "False");
    assert_eq!(interpret("NonNegative[Sin[1]]").unwrap(), "True");
  }

  #[test]
  fn non_positive_numeric_expressions() {
    assert_eq!(interpret("NonPositive[Pi - 3]").unwrap(), "False");
    assert_eq!(interpret("NonPositive[3 - Pi]").unwrap(), "True");
    assert_eq!(interpret("NonPositive[Sqrt[2] - 2]").unwrap(), "True");
    assert_eq!(interpret("NonPositive[Cos[3]]").unwrap(), "True");
  }

  #[test]
  fn complex_is_neither() {
    assert_eq!(interpret("NonNegative[2 + 3 I]").unwrap(), "False");
    assert_eq!(interpret("NonPositive[2 + 3 I]").unwrap(), "False");
    assert_eq!(interpret("NonNegative[I]").unwrap(), "False");
  }

  // Abs[z] (and a positive multiple) is always >= 0, so NonNegative is True
  // and Negative is False. Positive/NonPositive stay unevaluated because
  // Abs[z] can be 0. wolframscript does not extend this to compound forms.
  #[test]
  fn abs_is_nonnegative() {
    assert_eq!(interpret("NonNegative[Abs[x]]").unwrap(), "True");
    assert_eq!(interpret("Negative[Abs[x]]").unwrap(), "False");
    assert_eq!(interpret("NonNegative[2 Abs[x]]").unwrap(), "True");
    // Could be zero, so these stay unevaluated.
    assert_eq!(interpret("Positive[Abs[x]]").unwrap(), "Positive[Abs[x]]");
    assert_eq!(
      interpret("NonPositive[Abs[x]]").unwrap(),
      "NonPositive[Abs[x]]"
    );
    // Compound forms and negated Abs are not simplified.
    assert_eq!(
      interpret("NonNegative[Abs[x]^2]").unwrap(),
      "NonNegative[Abs[x]^2]"
    );
    assert_eq!(
      interpret("NonNegative[-Abs[x]]").unwrap(),
      "NonNegative[-Abs[x]]"
    );
  }

  #[test]
  fn exact_and_symbolic_unchanged() {
    assert_eq!(interpret("NonNegative[0]").unwrap(), "True");
    assert_eq!(interpret("NonNegative[1/3]").unwrap(), "True");
    assert_eq!(interpret("NonNegative[-1/3]").unwrap(), "False");
    assert_eq!(interpret("NonNegative[x]").unwrap(), "NonNegative[x]");
    assert_eq!(interpret("NonPositive[x]").unwrap(), "NonPositive[x]");
  }
}

// Trig/hyperbolic of an imaginary argument I*z reduce to the counterpart
// function (Cos[I z] = Cosh[z], Sin[I z] = I Sinh[z], …). Verified against
// wolframscript.
mod trig_of_inverse_trig {
  use super::*;

  // Diagonal inverse identities.
  #[test]
  fn same_function_collapses() {
    assert_eq!(interpret("Sin[ArcSin[x]]").unwrap(), "x");
    assert_eq!(interpret("Cos[ArcCos[x]]").unwrap(), "x");
    assert_eq!(interpret("Tan[ArcTan[x]]").unwrap(), "x");
  }

  // Diagonal inverse identities for the reciprocal functions.
  #[test]
  fn reciprocal_same_function_collapses() {
    assert_eq!(interpret("Sec[ArcSec[x]]").unwrap(), "x");
    assert_eq!(interpret("Csc[ArcCsc[x]]").unwrap(), "x");
    assert_eq!(interpret("Cot[ArcCot[x]]").unwrap(), "x");
    // Also holds for explicit numeric arguments.
    assert_eq!(interpret("Cot[ArcCot[5]]").unwrap(), "5");
  }

  // Cross combinations auto-simplify to algebraic forms.
  #[test]
  fn sin_of_arccos_arctan() {
    assert_eq!(interpret("Sin[ArcCos[x]]").unwrap(), "Sqrt[1 - x^2]");
    assert_eq!(interpret("Sin[ArcTan[x]]").unwrap(), "x/Sqrt[1 + x^2]");
  }

  #[test]
  fn cos_of_arcsin_arctan() {
    assert_eq!(interpret("Cos[ArcSin[x]]").unwrap(), "Sqrt[1 - x^2]");
    assert_eq!(interpret("Cos[ArcTan[x]]").unwrap(), "1/Sqrt[1 + x^2]");
  }

  #[test]
  fn tan_of_arcsin_arccos() {
    assert_eq!(interpret("Tan[ArcSin[x]]").unwrap(), "x/Sqrt[1 - x^2]");
    assert_eq!(interpret("Tan[ArcCos[x]]").unwrap(), "Sqrt[1 - x^2]/x");
  }

  // With a rational argument the algebraic form collapses to a number:
  // the radicand (Sqrt[16/25]) and the resulting quotient are evaluated.
  #[test]
  fn rational_argument_collapses() {
    assert_eq!(interpret("Cos[ArcSin[3/5]]").unwrap(), "4/5");
    assert_eq!(interpret("Sin[ArcCos[4/5]]").unwrap(), "3/5");
    assert_eq!(interpret("Cos[ArcSin[5/13]]").unwrap(), "12/13");
    assert_eq!(interpret("Tan[ArcSin[3/5]]").unwrap(), "3/4");
    assert_eq!(interpret("Tan[ArcCos[3/5]]").unwrap(), "4/3");
    assert_eq!(interpret("Sin[ArcTan[3/4]]").unwrap(), "3/5");
    assert_eq!(interpret("Sec[ArcTan[3/4]]").unwrap(), "5/4");
  }

  // Compound arguments expand the inner square: (3 x)^2 -> 9 x^2.
  #[test]
  fn compound_argument_expands() {
    assert_eq!(
      interpret("Sin[ArcTan[3 x]]").unwrap(),
      "(3*x)/Sqrt[1 + 9*x^2]"
    );
    assert_eq!(interpret("Cos[ArcTan[2 y]]").unwrap(), "1/Sqrt[1 + 4*y^2]");
  }

  // Reciprocal trig (Sec/Csc/Cot) of inverse trig.
  #[test]
  fn sec_of_inverse() {
    assert_eq!(interpret("Sec[ArcSin[x]]").unwrap(), "1/Sqrt[1 - x^2]");
    assert_eq!(interpret("Sec[ArcCos[x]]").unwrap(), "x^(-1)");
    assert_eq!(interpret("Sec[ArcTan[x]]").unwrap(), "Sqrt[1 + x^2]");
  }

  #[test]
  fn csc_of_inverse() {
    assert_eq!(interpret("Csc[ArcSin[x]]").unwrap(), "x^(-1)");
    assert_eq!(interpret("Csc[ArcCos[x]]").unwrap(), "1/Sqrt[1 - x^2]");
    assert_eq!(interpret("Csc[ArcTan[x]]").unwrap(), "Sqrt[1 + x^2]/x");
  }

  #[test]
  fn cot_of_inverse() {
    assert_eq!(interpret("Cot[ArcSin[x]]").unwrap(), "Sqrt[1 - x^2]/x");
    assert_eq!(interpret("Cot[ArcCos[x]]").unwrap(), "x/Sqrt[1 - x^2]");
    assert_eq!(interpret("Cot[ArcTan[x]]").unwrap(), "x^(-1)");
  }

  // The bare reciprocal canonicalizes like wolframscript: x^(-1) for an
  // atom, 1/(2 x) for a product, x^(-2) for x^2.
  #[test]
  fn reciprocal_compound_forms() {
    assert_eq!(interpret("Csc[ArcSin[2 x]]").unwrap(), "1/(2*x)");
    assert_eq!(interpret("Csc[ArcSin[x^2]]").unwrap(), "x^(-2)");
    assert_eq!(interpret("Cot[ArcTan[2 x]]").unwrap(), "1/(2*x)");
  }
}

mod hyperbolic_of_inverse_hyperbolic {
  use super::*;

  #[test]
  fn same_function_collapses() {
    assert_eq!(interpret("Sinh[ArcSinh[x]]").unwrap(), "x");
    assert_eq!(interpret("Cosh[ArcCosh[x]]").unwrap(), "x");
    assert_eq!(interpret("Tanh[ArcTanh[x]]").unwrap(), "x");
  }

  // Diagonal inverse identities for the reciprocal hyperbolic functions.
  #[test]
  fn reciprocal_same_function_collapses() {
    assert_eq!(interpret("Coth[ArcCoth[x]]").unwrap(), "x");
    assert_eq!(interpret("Sech[ArcSech[x]]").unwrap(), "x");
    assert_eq!(interpret("Csch[ArcCsch[x]]").unwrap(), "x");
    assert_eq!(interpret("Coth[ArcCoth[3]]").unwrap(), "3");
  }

  #[test]
  fn clean_sqrt_forms() {
    assert_eq!(interpret("Sinh[ArcTanh[x]]").unwrap(), "x/Sqrt[1 - x^2]");
    assert_eq!(interpret("Cosh[ArcSinh[x]]").unwrap(), "Sqrt[1 + x^2]");
    assert_eq!(interpret("Cosh[ArcTanh[x]]").unwrap(), "1/Sqrt[1 - x^2]");
    assert_eq!(interpret("Tanh[ArcSinh[x]]").unwrap(), "x/Sqrt[1 + x^2]");
  }

  // ArcCosh uses wolframscript's branch-cut form Sqrt[(-1+x)/(1+x)] (1+x).
  #[test]
  fn arccosh_branch_form() {
    assert_eq!(
      interpret("Sinh[ArcCosh[x]]").unwrap(),
      "Sqrt[(-1 + x)/(1 + x)]*(1 + x)"
    );
    assert_eq!(
      interpret("Tanh[ArcCosh[x]]").unwrap(),
      "(Sqrt[(-1 + x)/(1 + x)]*(1 + x))/x"
    );
  }

  #[test]
  fn compound_argument_expands() {
    assert_eq!(
      interpret("Tanh[ArcSinh[2 x]]").unwrap(),
      "(2*x)/Sqrt[1 + 4*x^2]"
    );
  }
}

mod imaginary_argument_trig {
  use super::*;

  #[test]
  fn trig_of_imaginary() {
    assert_eq!(interpret("Cos[I x]").unwrap(), "Cosh[x]");
    assert_eq!(interpret("Sin[I x]").unwrap(), "I*Sinh[x]");
    assert_eq!(interpret("Tan[I x]").unwrap(), "I*Tanh[x]");
    assert_eq!(interpret("Cot[I x]").unwrap(), "-I*Coth[x]");
    assert_eq!(interpret("Sec[I x]").unwrap(), "Sech[x]");
    assert_eq!(interpret("Csc[I x]").unwrap(), "-I*Csch[x]");
  }

  #[test]
  fn hyperbolic_of_imaginary() {
    assert_eq!(interpret("Cosh[I x]").unwrap(), "Cos[x]");
    assert_eq!(interpret("Sinh[I x]").unwrap(), "I*Sin[x]");
    assert_eq!(interpret("Tanh[I x]").unwrap(), "I*Tan[x]");
  }

  // Hyperbolic functions are periodic in the imaginary direction: Cosh/Sinh/
  // Sech/Csch have period 2*Pi*I (an odd multiple flips the sign), Tanh/Coth
  // have period Pi*I.
  #[test]
  fn hyperbolic_imaginary_period() {
    assert_eq!(interpret("Cosh[x + 2 Pi I]").unwrap(), "Cosh[x]");
    assert_eq!(interpret("Cosh[x + Pi I]").unwrap(), "-Cosh[x]");
    assert_eq!(interpret("Cosh[x - Pi I]").unwrap(), "-Cosh[x]");
    assert_eq!(interpret("Cosh[x + 3 Pi I]").unwrap(), "-Cosh[x]");
    assert_eq!(interpret("Sinh[x + Pi I]").unwrap(), "-Sinh[x]");
    assert_eq!(interpret("Sinh[x + 2 Pi I]").unwrap(), "Sinh[x]");
    assert_eq!(interpret("Sech[x + Pi I]").unwrap(), "-Sech[x]");
    assert_eq!(interpret("Csch[x + 2 Pi I]").unwrap(), "Csch[x]");
    // Tanh/Coth are Pi*I-periodic, so any integer multiple reduces cleanly.
    assert_eq!(interpret("Tanh[x + Pi I]").unwrap(), "Tanh[x]");
    assert_eq!(interpret("Coth[x + Pi I]").unwrap(), "Coth[x]");
    // A non-imaginary Pi shift is not a period and stays put.
    assert_eq!(interpret("Cosh[x + Pi]").unwrap(), "Cosh[Pi + x]");
    // Exp is NOT reduced by 2*Pi*I in wolframscript. The imaginary literal is
    // a coefficient like any other, so the Pi term leads the exponent's sum.
    assert_eq!(interpret("Exp[x + 2 Pi I]").unwrap(), "E^((2*I)*Pi + x)");
  }

  // Quarter turns of Pi*I swap Cosh<->Sinh (with a phase factor) and
  // Tanh<->Coth, matching wolframscript.
  #[test]
  fn hyperbolic_quarter_period() {
    assert_eq!(interpret("Cosh[x + Pi I/2]").unwrap(), "I*Sinh[x]");
    assert_eq!(interpret("Sinh[x + Pi I/2]").unwrap(), "I*Cosh[x]");
    assert_eq!(interpret("Cosh[x + 3 Pi I/2]").unwrap(), "-I*Sinh[x]");
    assert_eq!(interpret("Sinh[x + 3 Pi I/2]").unwrap(), "-I*Cosh[x]");
    assert_eq!(interpret("Cosh[x + 5 Pi I/2]").unwrap(), "I*Sinh[x]");
    assert_eq!(interpret("Sech[x + Pi I/2]").unwrap(), "-I*Csch[x]");
    assert_eq!(interpret("Csch[x + Pi I/2]").unwrap(), "-I*Sech[x]");
    assert_eq!(interpret("Sech[x + 3 Pi I/2]").unwrap(), "I*Csch[x]");
    assert_eq!(interpret("Tanh[x + Pi I/2]").unwrap(), "Coth[x]");
    assert_eq!(interpret("Coth[x + Pi I/2]").unwrap(), "Tanh[x]");
    assert_eq!(interpret("Tanh[x + 3 Pi I/2]").unwrap(), "Coth[x]");
    // An eighth turn (Pi I/4) is not a period point; wolframscript rewrites it
    // as the circular counterpart of `c Pi - I x` instead.
    assert_eq!(interpret("Cosh[x + Pi I/4]").unwrap(), "Cos[Pi/4 - I*x]");
  }

  // A rational (non-half-integer) multiple of Pi*I turns the hyperbolic
  // function into its circular counterpart, since Cosh[z] = Cos[I z]:
  // Cosh[x + c Pi I] = Cos[c Pi - I x], and likewise for the whole family.
  #[test]
  fn hyperbolic_rational_pi_shift() {
    assert_eq!(interpret("Cosh[x + Pi I/4]").unwrap(), "Cos[Pi/4 - I*x]");
    assert_eq!(interpret("Sinh[x + Pi I/4]").unwrap(), "I*Sin[Pi/4 - I*x]");
    assert_eq!(interpret("Tanh[x + Pi I/4]").unwrap(), "I*Tan[Pi/4 - I*x]");
    assert_eq!(interpret("Coth[x + Pi I/4]").unwrap(), "-I*Cot[Pi/4 - I*x]");
    assert_eq!(interpret("Sech[x + Pi I/4]").unwrap(), "Sec[Pi/4 - I*x]");
    assert_eq!(interpret("Csch[x + Pi I/4]").unwrap(), "-I*Csc[Pi/4 - I*x]");
    // The circular result then gets the usual Pi-phase canonicalization.
    assert_eq!(interpret("Cosh[x + Pi I/3]").unwrap(), "Sin[Pi/6 + I*x]");
    assert_eq!(interpret("Cosh[x - Pi I/4]").unwrap(), "Cos[Pi/4 + I*x]");
    assert_eq!(interpret("Cosh[x + Pi I/6]").unwrap(), "Cos[Pi/6 - I*x]");
    assert_eq!(interpret("Cosh[x + 2 Pi I/3]").unwrap(), "-Sin[Pi/6 - I*x]");
    assert_eq!(interpret("Cosh[x + 5 Pi I/4]").unwrap(), "-Cos[Pi/4 - I*x]");
    assert_eq!(
      interpret("Cosh[2 x + Pi I/4]").unwrap(),
      "Cos[Pi/4 - (2*I)*x]"
    );
    // A symbolic imaginary part is not a rational multiple of Pi: no rewrite.
    assert_eq!(interpret("Cosh[x + I y]").unwrap(), "Cosh[x + I*y]");
  }

  #[test]
  fn imaginary_with_coefficient() {
    assert_eq!(interpret("Cos[2 I x]").unwrap(), "Cosh[2*x]");
    assert_eq!(interpret("Sin[3 I x]").unwrap(), "I*Sinh[3*x]");
    assert_eq!(interpret("Sin[-I x]").unwrap(), "-I*Sinh[x]");
    assert_eq!(interpret("Cos[I a b]").unwrap(), "Cosh[a*b]");
    // Bare I → z = 1.
    assert_eq!(interpret("Cos[I]").unwrap(), "Cosh[1]");
    assert_eq!(interpret("Sin[I]").unwrap(), "I*Sinh[1]");
  }

  // Real / even-odd arguments are unaffected by the reduction.
  #[test]
  fn real_arguments_unaffected() {
    assert_eq!(interpret("Cos[-x]").unwrap(), "Cos[x]");
    assert_eq!(interpret("Sin[-x]").unwrap(), "-Sin[x]");
    assert_eq!(interpret("Cos[x]").unwrap(), "Cos[x]");
    assert_eq!(interpret("Cos[Pi/3]").unwrap(), "1/2");
  }
}

// Times[Rational[-1, d], Plus[...]] renders by negating each summand, matching
// wolframscript: (-1/2)(a + b) → (-a - b)/2 (not the prior buggy -1/2*a + b).
mod negative_half_times_sum_display {
  use super::*;

  #[test]
  fn negates_each_summand() {
    assert_eq!(interpret("(-1/2)*(a + b)").unwrap(), "(-a - b)/2");
    assert_eq!(interpret("(-1/2)*(a + b + c)").unwrap(), "(-a - b - c)/2");
    assert_eq!(interpret("-1*((a + b)/2)").unwrap(), "(-a - b)/2");
  }

  // Already-negative summands collapse the double negation.
  #[test]
  fn collapses_double_negation() {
    assert_eq!(interpret("(-1/2)*(2 - x)").unwrap(), "(-2 + x)/2");
    assert_eq!(interpret("(-1/3)*(2 - x)").unwrap(), "(-2 + x)/3");
    assert_eq!(interpret("(-1/2)*(a - b)").unwrap(), "(-a + b)/2");
    assert_eq!(interpret("(-1/2)*(2 + x)").unwrap(), "(-2 - x)/2");
  }

  // A non-sum factor or a numerator other than -1 are unaffected.
  #[test]
  fn other_cases_unchanged() {
    assert_eq!(interpret("Times[Rational[-1, 2], x]").unwrap(), "-1/2*x");
    assert_eq!(interpret("(-3/2)*(a + b)").unwrap(), "(-3*(a + b))/2");
    assert_eq!(interpret("(1/2)*(a + b)").unwrap(), "(a + b)/2");
  }

  // Threaded[...] broadcasts against the trailing axes of the other operand.
  mod threaded {
    use super::*;

    // A bare Threaded stays symbolic.
    #[test]
    fn bare_is_symbolic() {
      assert_eq!(
        interpret("Threaded[{1, 2, 3}]").unwrap(),
        "Threaded[{1, 2, 3}]"
      );
    }

    // A matrix plus a Threaded vector adds the vector to every row.
    #[test]
    fn matrix_plus_vector() {
      assert_eq!(
        interpret("{{1, 2, 3}, {4, 5, 6}} + Threaded[{10, 20, 30}]").unwrap(),
        "{{11, 22, 33}, {14, 25, 36}}"
      );
    }

    // The same broadcasting applies to multiplication.
    #[test]
    fn matrix_times_vector() {
      assert_eq!(
        interpret("{{1, 2}, {3, 4}} * Threaded[{10, 100}]").unwrap(),
        "{{10, 200}, {30, 400}}"
      );
    }

    // Subtraction works through the additive path.
    #[test]
    fn matrix_minus_vector() {
      assert_eq!(
        interpret("{{1, 2, 3}, {4, 5, 6}} - Threaded[{1, 1, 1}]").unwrap(),
        "{{0, 1, 2}, {3, 4, 5}}"
      );
    }

    // A same-rank list combines element-wise and drops the wrapper.
    #[test]
    fn vector_same_rank() {
      assert_eq!(
        interpret("{1, 2, 3} + Threaded[{10, 20, 30}]").unwrap(),
        "{11, 22, 33}"
      );
    }

    // A scalar keeps the wrapper: Threaded[scalar op inner].
    #[test]
    fn scalar_keeps_wrapper() {
      assert_eq!(
        interpret("Threaded[{1, 2}] + 5").unwrap(),
        "Threaded[{6, 7}]"
      );
      assert_eq!(
        interpret("Threaded[{1, 2}] * 3").unwrap(),
        "Threaded[{3, 6}]"
      );
    }

    // Two Threaded operands combine their contents and keep the wrapper.
    #[test]
    fn both_threaded() {
      assert_eq!(
        interpret("Threaded[{1, 2}] + Threaded[{3, 4}]").unwrap(),
        "Threaded[{4, 6}]"
      );
    }

    // A three-way mix of matrix, Threaded vector, and scalar.
    #[test]
    fn three_way_mix() {
      assert_eq!(
        interpret("{{1, 2}, {3, 4}} + Threaded[{10, 20}] + 100").unwrap(),
        "{{111, 122}, {113, 124}}"
      );
    }

    // When the non-Threaded operand is shallower than the Threaded content,
    // WL reports Threaded::thrdts and leaves the expression unevaluated.
    #[test]
    fn too_shallow_is_unevaluated() {
      assert_eq!(
        interpret("Head[{1, 2} + Threaded[{{10, 20}, {30, 40}}]]").unwrap(),
        "Plus"
      );
    }
  }
}

/// Regression tests for issue #136: the canonical Times ordering of a
/// factor against a Plus factor must follow Wolfram's top-term rule for
/// function calls and powers, not just bare identifiers.
mod times_factor_vs_sum_ordering {
  use super::*;

  // A top term with a negative numeric coefficient and the factor's base:
  // the sum leads when that term's exponent is at most 1, whatever the
  // factor's exponent (wolframscript-verified, diff fuzzer seed 50505).
  #[test]
  fn negated_top_term_decides_by_its_exponent() {
    for (code, expected) in [
      ("Sqrt[y] (x - 2 y)", "(x - 2*y)*Sqrt[y]"),
      ("Sqrt[x] (a - x)", "(a - x)*Sqrt[x]"),
      ("Sqrt[x] (a - x/2)", "(a - x/2)*Sqrt[x]"),
      ("Sqrt[x] (a + b - x)", "(a + b - x)*Sqrt[x]"),
      ("x^(1/3) (a - Sqrt[x])", "(a - Sqrt[x])*x^(1/3)"),
      ("x^3 (a - x^(4/5))", "(a - x^(4/5))*x^3"),
      ("Sqrt[f[x]] (a - f[x])", "(a - f[x])*Sqrt[f[x]]"),
      ("x^3 (a - x^2)", "x^3*(a - x^2)"),
      ("x^(5/2) (a - x^2)", "x^(5/2)*(a - x^2)"),
      ("x^4 (a - x^3)", "x^4*(a - x^3)"),
      ("x^(1/4) (a - x^(5/4))", "x^(1/4)*(a - x^(5/4))"),
      ("Sqrt[x] (a - b x)", "Sqrt[x]*(a - b*x)"),
      ("38 Sqrt[y] (x - y)", "38*(x - y)*Sqrt[y]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // Rational radicals split their primes by exponent; a negative base no
  // longer recurses (stack overflow on (-4/5)^(1/3); differential fuzzer,
  // seed 20261011; wolframscript-verified).
  #[test]
  fn rational_base_radicals() {
    for (input, expected) in [
      ("(4/5)^(1/3)", "2^(2/3)/5^(1/3)"),
      ("(12/5)^(1/3)", "(3/5)^(1/3)*2^(2/3)"),
      ("(2/3)^(1/3)", "(2/3)^(1/3)"),
      ("(4/9)^(1/3)", "(2/3)^(2/3)"),
      ("(3/4)^(2/3)", "3^(2/3)/(2*2^(1/3))"),
      ("(2/3)^(5/3)", "(2*(2/3)^(2/3))/3"),
      ("(4/5)^(-1/3)", "5^(1/3)/2^(2/3)"),
      ("CubeRoot[-4/5]", "-(2^(2/3)/5^(1/3))"),
      ("(-4/5)^(1/3)", "(-1/5)^(1/3)*2^(2/3)"),
      ("(-6/5)^(1/3)", "(-6/5)^(1/3)"),
      ("(-2/3)^(1/3)", "(-2/3)^(1/3)"),
      ("(-9/2)^(1/3)", "(-1/2)^(1/3)*3^(2/3)"),
      ("(-12/5)^(1/3)", "(-3/5)^(1/3)*2^(2/3)"),
      ("(-4/5)^(1/5)", "(-1/5)^(1/5)*2^(2/5)"),
      ("(-4/5)^(2/3)", "(2*(-1)^(2/3)*2^(1/3))/5^(2/3)"),
      ("(-8/5)^(2/3)", "4*(-1/5)^(2/3)"),
      ("(-4/5)^(-1/3)", "-(((-1)^(2/3)*5^(1/3))/2^(2/3))"),
      ("CubeRoot[-1/5]", "-5^(-1/3)"),
      ("-2^(-1/3)", "-2^(-1/3)"),
      ("-1/Sqrt[5]", "-(1/Sqrt[5])"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // A positive power of a sum orders against a bare sum by the two sums.
  // Verified against wolframscript.
  #[test]
  fn power_of_sum_vs_sum() {
    assert_eq!(
      interpret("(1 + x)^2 (-1 + x)").unwrap(),
      "(-1 + x)*(1 + x)^2"
    );
    assert_eq!(interpret("(2 + x)^2 (1 + x)").unwrap(), "(1 + x)*(2 + x)^2");
    assert_eq!(
      interpret("(1 + x)^3 (-2 + x)").unwrap(),
      "(-2 + x)*(1 + x)^3"
    );
    assert_eq!(
      interpret("(x - 1)^2 (x + 1)").unwrap(),
      "(-1 + x)^2*(1 + x)"
    );
    assert_eq!(interpret("(b + x) (a + x)^2").unwrap(), "(a + x)^2*(b + x)");
  }

  // Two sum factors order by the Sort comparator, which compares sums
  // termwise from the greatest term (InterpolatingPolynomial's Newton form).
  #[test]
  fn nested_sum_factor_first() {
    assert_eq!(
      interpret("(-1 + x)*(1 + (-2 + x)/2)").unwrap(),
      "(1 + (-2 + x)/2)*(-1 + x)"
    );
  }

  #[test]
  fn powered_sum_factors_compare_coefficients_structurally() {
    for (code, expected) in [
      ("1/((a+2*b)*(a+10*b))", "1/((a + 2*b)*(a + 10*b))"),
      ("(a+10*b)^2*(a+2*b)^3", "(a + 2*b)^3*(a + 10*b)^2"),
      (
        "TrigToExp[Tan[x]*Tan[3*x]]",
        "-(((E^(-I*x) - E^(I*x))*(E^((-3*I)*x) - E^((3*I)*x)))/((E^(-I*x) + E^(I*x))*(E^((-3*I)*x) + E^((3*I)*x))))",
      ),
      (
        "TrigToExp[Tan[x]*Tan[2*x]]",
        "-(((E^(-I*x) - E^(I*x))*(E^((-2*I)*x) - E^((2*I)*x)))/((E^(-I*x) + E^(I*x))*(E^((-2*I)*x) + E^((2*I)*x))))",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn complex_linear_sums_order_by_their_leading_coefficients() {
    for (code, expected) in [
      (
        "Table[Order[c*x+c*y,c*x*y],{c,{1,2,-1,I,-I,2I,1+I,1-I,2+3I}}]",
        "{-1, -1, 1, 1, 1, 1, -1, -1, -1}",
      ),
      (
        "Table[Order[x+c*y,y],{c,{I,1/2+I,1+I,2+I,-1+I}}]",
        "{1, 1, -1, -1, 1}",
      ),
      ("Sort[{I*x*y,I*x+I*y}]", "{I*x + I*y, I*x*y}"),
      (
        "TrigToExp[Tan[x+y]*Tan[x*y]*Tan[3*x]^3]",
        "(I*(E^((-3*I)*x) - E^((3*I)*x))^3*(E^(-I*x - I*y) - E^(I*x + I*y))*(E^(-I*x*y) - E^(I*x*y)))/((E^((-3*I)*x) + E^((3*I)*x))^3*(E^(-I*x - I*y) + E^(I*x + I*y))*(E^(-I*x*y) + E^(I*x*y)))",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // A power of a product orders canonically against the symbol its base
  // ends with: the symbol first.
  #[test]
  fn symbol_vs_power_of_product() {
    assert_eq!(
      interpret("{w (m w/h)^(1/4), w (m w)^(1/4), z (m w)^(1/4), v (m/h)^(1/4), x (h m)^(1/4)}")
        .unwrap(),
      "{w*((m*w)/h)^(1/4), w*(m*w)^(1/4), (m*w)^(1/4)*z, (m/h)^(1/4)*v, (h*m)^(1/4)*x}"
    );
  }

  // A power of a sum orders against a monomial by the sum's top term, the
  // same way a bare sum does: `x*Sqrt[1 + x]` but `Sqrt[1 - x]*x`.
  #[test]
  fn monomial_vs_power_of_sum() {
    assert_eq!(interpret("x*Sqrt[1+x]").unwrap(), "x*Sqrt[1 + x]");
    assert_eq!(interpret("x*Sqrt[1-x]").unwrap(), "Sqrt[1 - x]*x");
    assert_eq!(interpret("x*(1+x)^2").unwrap(), "x*(1 + x)^2");
    assert_eq!(interpret("x*(x-1)^2").unwrap(), "(-1 + x)^2*x");
    assert_eq!(interpret("y*(1+x)^2").unwrap(), "(1 + x)^2*y");
    assert_eq!(interpret("a*(1+x)^2").unwrap(), "a*(1 + x)^2");
    assert_eq!(interpret("z*Sqrt[1+x]").unwrap(), "Sqrt[1 + x]*z");
    assert_eq!(interpret("x*Sqrt[2+y]").unwrap(), "x*Sqrt[2 + y]");
    assert_eq!(interpret("x*Sqrt[1+x^2]").unwrap(), "x*Sqrt[1 + x^2]");
    assert_eq!(
      interpret("2*Sqrt[1-x]*x*Sqrt[1+x]").unwrap(),
      "2*Sqrt[1 - x]*x*Sqrt[1 + x]"
    );
  }

  // A factor sorts before `1 + factor` regardless of its head.
  #[test]
  fn factor_before_shifted_sum() {
    assert_eq!(interpret("n(n+1)").unwrap(), "n*(1 + n)");
    assert_eq!(interpret("f[x](f[x]+1)").unwrap(), "f[x]*(1 + f[x])");
    assert_eq!(
      interpret("f[x,y](1+f[x,y])").unwrap(),
      "f[x, y]*(1 + f[x, y])"
    );
    assert_eq!(
      interpret("Sin[x](Cos[x]+Sin[x])").unwrap(),
      "Sin[x]*(Cos[x] + Sin[x])"
    );
    assert_eq!(
      interpret("Cos[x](1+Cos[x])(2+Cos[x])").unwrap(),
      "Cos[x]*(1 + Cos[x])*(2 + Cos[x])"
    );
    assert_eq!(
      interpret("f'[x](1+f'[x])").unwrap(),
      "Derivative[1][f][x]*(1 + Derivative[1][f][x])"
    );
  }

  // The sum's highest term decides the order across different heads.
  #[test]
  fn sum_top_term_decides() {
    assert_eq!(interpret("g[x](f[x]+1)").unwrap(), "(1 + f[x])*g[x]");
    assert_eq!(interpret("f[x](g[x]+1)").unwrap(), "f[x]*(1 + g[x])");
    assert_eq!(interpret("f[y](1+f[x])").unwrap(), "(1 + f[x])*f[y]");
    assert_eq!(
      interpret("Sin[x](1+Cos[x])").unwrap(),
      "(1 + Cos[x])*Sin[x]"
    );
    assert_eq!(
      interpret("Log[x](1+Sin[x])").unwrap(),
      "Log[x]*(1 + Sin[x])"
    );
    assert_eq!(interpret("h[x](1+Sin[x])").unwrap(), "h[x]*(1 + Sin[x])");
  }

  // An atom sorts before a sum whose top term is a function call.
  #[test]
  fn atom_before_function_call_sum() {
    assert_eq!(interpret("x(1+f[x])").unwrap(), "x*(1 + f[x])");
    assert_eq!(interpret("x(1-f[x])").unwrap(), "x*(1 - f[x])");
    assert_eq!(interpret("x(f[x]-x)").unwrap(), "x*(-x + f[x])");
    assert_eq!(interpret("f[x](x+1)").unwrap(), "(1 + x)*f[x]");
  }

  // Negated top terms and `Plus[negative, base]` pull the sum forward.
  #[test]
  fn negated_forms_put_sum_first() {
    assert_eq!(interpret("f[x](f[x]-1)").unwrap(), "(-1 + f[x])*f[x]");
    assert_eq!(interpret("f[x](2-f[x])").unwrap(), "(2 - f[x])*f[x]");
    assert_eq!(interpret("g[x](f[x]-g[x])").unwrap(), "(f[x] - g[x])*g[x]");
    assert_eq!(interpret("x^2(x-1)").unwrap(), "(-1 + x)*x^2");
    assert_eq!(interpret("f[x]^2(f[x]-1)").unwrap(), "(-1 + f[x])*f[x]^2");
    // ...but not with a coefficient on the top term, extra terms, or a
    // lower power of the shared base.
    assert_eq!(interpret("x(11x-4)").unwrap(), "x*(-4 + 11*x)");
    assert_eq!(interpret("b(-1+a+b)").unwrap(), "b*(-1 + a + b)");
    assert_eq!(interpret("x(x^2-3)").unwrap(), "x*(-3 + x^2)");
  }

  // Powers compare by base; exponents only matter on a tie.
  #[test]
  fn powers_compare_by_base() {
    assert_eq!(interpret("f[x]^2(1+f[x])").unwrap(), "f[x]^2*(1 + f[x])");
    assert_eq!(interpret("f[x](1+f[x]^2)").unwrap(), "f[x]*(1 + f[x]^2)");
    assert_eq!(interpret("f[x](2-f[x]^2)").unwrap(), "f[x]*(2 - f[x]^2)");
    assert_eq!(interpret("x^3(1+x^2)").unwrap(), "x^3*(1 + x^2)");
    assert_eq!(interpret("y(1+x^2)").unwrap(), "(1 + x^2)*y");
    assert_eq!(interpret("y(x-y^2)").unwrap(), "y*(x - y^2)");
  }

  // Same-head factors compare by their arguments: a sum argument whose
  // highest term is the negated atom sorts before the atom (`a - s < s`),
  // while a plain shift keeps the atom first (`s < 2 + s`).
  #[test]
  fn same_head_sum_argument_ordering() {
    assert_eq!(
      interpret("Gamma[s] Gamma[a - s]").unwrap(),
      "Gamma[a - s]*Gamma[s]"
    );
    assert_eq!(
      interpret("Gamma[s] Gamma[2 - s]").unwrap(),
      "Gamma[2 - s]*Gamma[s]"
    );
    assert_eq!(
      interpret("Gamma[1 - s] Gamma[s]").unwrap(),
      "Gamma[1 - s]*Gamma[s]"
    );
    assert_eq!(
      interpret("Gamma[s] Gamma[x - s]").unwrap(),
      "Gamma[s]*Gamma[-s + x]"
    );
    assert_eq!(interpret("f[s] f[2 + s]").unwrap(), "f[s]*f[2 + s]");
    assert_eq!(interpret("f[y] f[x + y]").unwrap(), "f[y]*f[x + y]");
    assert_eq!(interpret("f[s] f[s^2 - s]").unwrap(), "f[s]*f[-s + s^2]");
    assert_eq!(
      interpret("f[a - s] f[b - s] f[s]").unwrap(),
      "f[a - s]*f[b - s]*f[s]"
    );
  }

  // A negative RATIONAL or REAL constant in a `Plus[c, x]` denominator
  // factor pulls the sum before the bare symbol, exactly like a negative
  // integer (wolframscript-verified; found by the differential fuzzer,
  // seed 60707261). Positive constants keep the symbol first.
  #[test]
  fn negative_rational_constant_sum_sorts_first() {
    assert_eq!(
      interpret("Times[Power[x, -1], Power[Plus[-67/2, x], -1]]").unwrap(),
      "1/((-67/2 + x)*x)"
    );
    assert_eq!(
      interpret("Times[Power[x, -1], Power[Plus[-17.5, x], -1]]").unwrap(),
      "1/((-17.5 + x)*x)"
    );
    assert_eq!(
      interpret("Times[Power[x, -1], Power[Plus[67/2, x], -1]]").unwrap(),
      "1/(x*(67/2 + x))"
    );
    assert_eq!(
      interpret("Divide[Divide[1, Pi], Plus[-67/2, Pi]]").unwrap(),
      "1/((-67/2 + Pi)*Pi)"
    );
    // The original fuzzer expression.
    assert_eq!(
      interpret(
        "Times[Divide[Divide[Divide[56, -1], Pi], Plus[Divide[1, 2], Plus[Pi, -34]]], -72]"
      )
      .unwrap(),
      "4032/((-67/2 + Pi)*Pi)"
    );
  }
}

mod mandelbrot_set_member_q_tests {
  use woxi::interpret;

  // Points decided by the exact main-cardioid / period-2-bulb tests
  // (no iteration, no ::maxiter message).
  #[test]
  fn exact_region_members() {
    assert_eq!(interpret("MandelbrotSetMemberQ[0]").unwrap(), "True");
    assert_eq!(interpret("MandelbrotSetMemberQ[-1]").unwrap(), "True");
    assert_eq!(interpret("MandelbrotSetMemberQ[1/4]").unwrap(), "True");
    assert_eq!(interpret("MandelbrotSetMemberQ[0.25]").unwrap(), "True");
    assert_eq!(interpret("MandelbrotSetMemberQ[-5/4]").unwrap(), "True");
    assert_eq!(interpret("MandelbrotSetMemberQ[1/8]").unwrap(), "True");
    assert_eq!(interpret("MandelbrotSetMemberQ[0.5 I]").unwrap(), "True");
    assert_eq!(interpret("MandelbrotSetMemberQ[-0.7499]").unwrap(), "True");
  }

  #[test]
  fn escaping_points_are_false() {
    assert_eq!(interpret("MandelbrotSetMemberQ[2]").unwrap(), "False");
    assert_eq!(interpret("MandelbrotSetMemberQ[0.2501]").unwrap(), "False");
    assert_eq!(interpret("MandelbrotSetMemberQ[Pi]").unwrap(), "False");
    assert_eq!(interpret("MandelbrotSetMemberQ[3/2 I]").unwrap(), "False");
    assert_eq!(
      interpret("MandelbrotSetMemberQ[-0.75 + 0.1 I]").unwrap(),
      "False"
    );
  }

  // Bounded orbits outside the exact regions run to MaxIterations and
  // report True (wolframscript adds a ::maxiter warning).
  #[test]
  fn bounded_orbit_members() {
    assert_eq!(interpret("MandelbrotSetMemberQ[I]").unwrap(), "True");
    assert_eq!(interpret("MandelbrotSetMemberQ[-2]").unwrap(), "True");
    assert_eq!(
      interpret("MandelbrotSetMemberQ[0.3 + 0.5 I]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MandelbrotSetMemberQ[-1.401155]").unwrap(),
      "True"
    );
  }

  // 0.2501 escapes only after ~316 iterations, so a lower cap flips the
  // verdict to (indeterminate) True. MaxIterations also has an undocumented
  // positional form.
  #[test]
  fn max_iterations_option() {
    assert_eq!(
      interpret("MandelbrotSetMemberQ[0.2501, MaxIterations -> 250]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MandelbrotSetMemberQ[0.2501, 250]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MandelbrotSetMemberQ[0.2501, 500]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("MandelbrotSetMemberQ[0, MaxIterations -> 5]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("MandelbrotSetMemberQ[0, WorkingPrecision -> 20]").unwrap(),
      "True"
    );
  }

  #[test]
  fn threads_over_numeric_lists() {
    assert_eq!(
      interpret("MandelbrotSetMemberQ[{0, 1, -1}]").unwrap(),
      "{True, False, True}"
    );
    assert_eq!(
      interpret("MandelbrotSetMemberQ[{{0, 2}, {-1}}]").unwrap(),
      "{{True, False}, {True}}"
    );
  }

  // Symbolic input — including a list with any non-numeric leaf — leaves the
  // whole call unevaluated, matching wolframscript.
  #[test]
  fn non_numeric_stays_unevaluated() {
    assert_eq!(
      interpret("MandelbrotSetMemberQ[x]").unwrap(),
      "MandelbrotSetMemberQ[x]"
    );
    assert_eq!(
      interpret("MandelbrotSetMemberQ[{0, x}]").unwrap(),
      "MandelbrotSetMemberQ[{0, x}]"
    );
    assert_eq!(
      interpret("MandelbrotSetMemberQ[Infinity]").unwrap(),
      "MandelbrotSetMemberQ[Infinity]"
    );
    assert_eq!(
      interpret("MandelbrotSetMemberQ[]").unwrap(),
      "MandelbrotSetMemberQ[]"
    );
  }

  #[test]
  fn invalid_options_stay_unevaluated() {
    assert_eq!(
      interpret("MandelbrotSetMemberQ[0, Foo -> 1]").unwrap(),
      "MandelbrotSetMemberQ[0, Foo -> 1]"
    );
    assert_eq!(
      interpret("MandelbrotSetMemberQ[0, 1, 2]").unwrap(),
      "MandelbrotSetMemberQ[0, 1, 2]"
    );
  }
}

mod dirac_comb_tests {
  use woxi::interpret;

  // Definite non-integers (rationals, reals with a fractional part) give 0;
  // integers, integer-valued reals, symbols, and even Pi stay unevaluated,
  // exactly like wolframscript.
  #[test]
  fn scalar_values() {
    assert_eq!(interpret("DiracComb[1/2]").unwrap(), "0");
    assert_eq!(interpret("DiracComb[-5/2]").unwrap(), "0");
    assert_eq!(interpret("DiracComb[0.3]").unwrap(), "0");
    assert_eq!(interpret("DiracComb[3]").unwrap(), "DiracComb[3]");
    assert_eq!(interpret("DiracComb[0]").unwrap(), "DiracComb[0]");
    assert_eq!(interpret("DiracComb[1.]").unwrap(), "DiracComb[1.]");
    assert_eq!(interpret("DiracComb[Pi]").unwrap(), "DiracComb[Pi]");
    assert_eq!(interpret("DiracComb[x]").unwrap(), "DiracComb[x]");
  }

  // Multidimensional combs are 0 as soon as any coordinate is a definite
  // non-integer, even with symbolic coordinates present.
  #[test]
  fn multi_argument() {
    assert_eq!(interpret("DiracComb[1/2, 1/3]").unwrap(), "0");
    assert_eq!(interpret("DiracComb[1/2, x]").unwrap(), "0");
    assert_eq!(interpret("DiracComb[1, 1/2]").unwrap(), "0");
    assert_eq!(interpret("DiracComb[x, y]").unwrap(), "DiracComb[x, y]");
  }

  #[test]
  fn list_threading_and_arity() {
    assert_eq!(interpret("DiracComb[{1/2, 1/3}]").unwrap(), "{0, 0}");
    assert_eq!(interpret("DiracComb[]").unwrap(), "DiracComb[]");
  }
}

// The four cosine-sum windows (all-plus coefficients on [-1/2, 1/2], zero
// outside; negative lobes come from coefficient magnitudes).
mod cosine_sum_window_tests {
  use woxi::interpret;

  #[test]
  fn blackman_harris() {
    assert_eq!(interpret("BlackmanHarrisWindow[0]").unwrap(), "1");
    assert_eq!(
      interpret("BlackmanHarrisWindow[1/4]").unwrap(),
      "21747/100000"
    );
    assert_eq!(interpret("BlackmanHarrisWindow[1/2]").unwrap(), "3/50000");
    assert_eq!(
      interpret("BlackmanHarrisWindow[1/6]").unwrap(),
      "20823/40000"
    );
    assert_eq!(
      interpret("BlackmanHarrisWindow[0.2]").unwrap(),
      "0.3858926687237511"
    );
    assert_eq!(interpret("BlackmanHarrisWindow[3/4]").unwrap(), "0");
    // Symbolic arguments stay unevaluated, like wolframscript.
    assert_eq!(
      interpret("BlackmanHarrisWindow[x]").unwrap(),
      "BlackmanHarrisWindow[x]"
    );
    assert_eq!(
      interpret("BlackmanHarrisWindow[1, 2]").unwrap(),
      "BlackmanHarrisWindow[1, 2]"
    );
  }

  #[test]
  fn nuttall() {
    assert_eq!(interpret("NuttallWindow[0]").unwrap(), "1");
    assert_eq!(interpret("NuttallWindow[1/4]").unwrap(), "13221/62500");
    // The Nuttall coefficients alternate to exactly zero at the edge.
    assert_eq!(interpret("NuttallWindow[1/2]").unwrap(), "0");
    assert_eq!(interpret("NuttallWindow[-3/4]").unwrap(), "0");
    assert_eq!(
      interpret("NuttallWindow[0.2]").unwrap(),
      "0.3794986576605826"
    );
  }

  #[test]
  fn blackman_nuttall() {
    assert_eq!(interpret("BlackmanNuttallWindow[0]").unwrap(), "1");
    assert_eq!(
      interpret("BlackmanNuttallWindow[1/4]").unwrap(),
      "17733/78125"
    );
    assert_eq!(
      interpret("BlackmanNuttallWindow[1/2]").unwrap(),
      "907/2500000"
    );
    assert_eq!(
      interpret("BlackmanNuttallWindow[0.2]").unwrap(),
      "0.39562591310388695"
    );
  }

  #[test]
  fn flat_top() {
    assert_eq!(interpret("FlatTopWindow[0]").unwrap(), "1");
    // The flat-top window dips negative near the edges.
    assert_eq!(
      interpret("FlatTopWindow[1/4]").unwrap(),
      "-54736843/1000000000"
    );
    assert_eq!(
      interpret("FlatTopWindow[1/2]").unwrap(),
      "-210527/500000000"
    );
    assert_eq!(
      interpret("FlatTopWindow[0.1]").unwrap(),
      "0.6068721495762119"
    );
    assert_eq!(interpret("FlatTopWindow[-0.7]").unwrap(), "0.");
  }
}

// The elementary windows on [-1/2, 1/2] (zero outside). Exact arguments
// evaluate through the defining expression, so rational points give
// rationals and the trig grid points give radicals.
mod elementary_window_tests {
  use woxi::interpret;

  #[test]
  fn exact_blackman_uses_blackmans_exact_coefficients() {
    // w(x) = (7938 + 9240 Cos[2 Pi x] + 1430 Cos[4 Pi x]) / 18608 — the
    // rationals BlackmanWindow rounds to 0.42, 0.5 and 0.08.
    assert_eq!(interpret("ExactBlackmanWindow[0]").unwrap(), "1");
    assert_eq!(
      interpret("ExactBlackmanWindow[1/6]").unwrap(),
      "11843/18608"
    );
    assert_eq!(interpret("ExactBlackmanWindow[1/4]").unwrap(), "1627/4652");
    assert_eq!(interpret("ExactBlackmanWindow[1/3]").unwrap(), "2603/18608");
    // The window is positive at the edge, unlike the rounded Blackman.
    assert_eq!(interpret("ExactBlackmanWindow[1/2]").unwrap(), "8/1163");
    assert_eq!(interpret("ExactBlackmanWindow[-1/4]").unwrap(), "1627/4652");
    assert_eq!(interpret("ExactBlackmanWindow[3/4]").unwrap(), "0");
    assert_eq!(
      interpret("ExactBlackmanWindow[0.1]").unwrap(),
      "0.8520642374237258"
    );
    assert_eq!(
      interpret("ExactBlackmanWindow[0.5]").unwrap(),
      "0.006878761822871883"
    );
    assert_eq!(interpret("ExactBlackmanWindow[0.75]").unwrap(), "0.");
    assert_eq!(
      interpret("ExactBlackmanWindow[x]").unwrap(),
      "ExactBlackmanWindow[x]"
    );
  }

  #[test]
  fn blackman_is_exact_at_the_endpoints() {
    // Summing integer numerators and dividing once keeps w(0) = 1 and
    // w(1/2) = 0 exact in floating point.
    assert_eq!(interpret("BlackmanWindow[0.]").unwrap(), "1.");
    assert_eq!(interpret("BlackmanWindow[0.5]").unwrap(), "0.");
    assert_eq!(
      interpret("BlackmanWindow[0.1]").unwrap(),
      "0.8492298567374695"
    );
    assert_eq!(
      interpret("BlackmanWindow[-0.3]").unwrap(),
      "0.20077014326253054"
    );
    assert_eq!(interpret("BlackmanWindow[1/4]").unwrap(), "17/50");
    assert_eq!(interpret("BlackmanWindow[1/3]").unwrap(), "13/100");
  }

  #[test]
  fn cosine_and_lanczos_stay_symbolic_on_exact_arguments() {
    // Cos[Pi x] and Sinc[2 Pi x] at exact x, not a float rounded back to a
    // nearby fraction.
    assert_eq!(interpret("CosineWindow[1/6]").unwrap(), "Sqrt[3]/2");
    assert_eq!(interpret("CosineWindow[1/4]").unwrap(), "1/Sqrt[2]");
    assert_eq!(interpret("CosineWindow[-1/4]").unwrap(), "1/Sqrt[2]");
    assert_eq!(interpret("CosineWindow[1/8]").unwrap(), "Cos[Pi/8]");
    assert_eq!(interpret("CosineWindow[1/2]").unwrap(), "0");
    assert_eq!(interpret("LanczosWindow[0]").unwrap(), "1");
    assert_eq!(interpret("LanczosWindow[1/4]").unwrap(), "2/Pi");
    assert_eq!(
      interpret("LanczosWindow[1/6]").unwrap(),
      "(3*Sqrt[3])/(2*Pi)"
    );
    assert_eq!(
      interpret("LanczosWindow[1/3]").unwrap(),
      "(3*Sqrt[3])/(4*Pi)"
    );
    assert_eq!(interpret("LanczosWindow[1/8]").unwrap(), "(2*Sqrt[2])/Pi");
    assert_eq!(interpret("LanczosWindow[1/2]").unwrap(), "0");
  }

  #[test]
  fn remaining_windows_on_exact_arguments() {
    assert_eq!(
      interpret("HammingWindow[1/8]").unwrap(),
      "25/46 + 21/(46*Sqrt[2])"
    );
    assert_eq!(interpret("HammingWindow[1/6]").unwrap(), "71/92");
    assert_eq!(interpret("HammingWindow[1/2]").unwrap(), "2/23");
    assert_eq!(interpret("HannWindow[1/8]").unwrap(), "1/2 + 1/(2*Sqrt[2])");
    assert_eq!(interpret("HannWindow[1/6]").unwrap(), "3/4");
    assert_eq!(interpret("ConnesWindow[1/6]").unwrap(), "64/81");
    assert_eq!(interpret("WelchWindow[1/8]").unwrap(), "15/16");
    assert_eq!(interpret("BartlettWindow[-1/4]").unwrap(), "1/2");
    // Dirichlet is flat inside the window, including at the edge.
    assert_eq!(interpret("DirichletWindow[1/2]").unwrap(), "1");
    assert_eq!(interpret("DirichletWindow[3/4]").unwrap(), "0");
  }
}

mod champernowne_number_tests {
  use woxi::interpret;

  // The constant stays symbolic until numericized; it is numeric for
  // predicates and comparisons.
  #[test]
  fn symbolic_and_numeric_status() {
    // `MachinePrecision` carries a number too (about 15.95), so the
    // numeric predicates answer for it — a distribution written by hand
    // tests its precision argument with `?Positive`.
    assert_eq!(interpret("NumericQ[MachinePrecision]").unwrap(), "True");
    assert_eq!(interpret("Positive[MachinePrecision]").unwrap(), "True");
    assert_eq!(
      interpret("N[MachinePrecision]").unwrap(),
      "15.954589770191003"
    );
    // Infinity still is not numeric.
    assert_eq!(interpret("NumericQ[Infinity]").unwrap(), "False");
    assert_eq!(
      interpret("ChampernowneNumber[]").unwrap(),
      "ChampernowneNumber[]"
    );
    assert_eq!(
      interpret("ChampernowneNumber[10]").unwrap(),
      "ChampernowneNumber[10]"
    );
    assert_eq!(interpret("NumericQ[ChampernowneNumber[]]").unwrap(), "True");
    assert_eq!(interpret("0 < ChampernowneNumber[] < 1").unwrap(), "True");
  }

  // Machine-precision values match wolframscript exactly (the digit
  // strings are computed with exact big-integer arithmetic).
  #[test]
  fn machine_values() {
    assert_eq!(
      interpret("N[ChampernowneNumber[]]").unwrap(),
      "0.12345678910111213"
    );
    assert_eq!(
      interpret("N[ChampernowneNumber[2]]").unwrap(),
      "0.8622401258680545"
    );
    assert_eq!(
      interpret("N[ChampernowneNumber[3]]").unwrap(),
      "0.598958167538434"
    );
    assert_eq!(
      interpret("N[ChampernowneNumber[16]]").unwrap(),
      "0.07111111111111111"
    );
  }

  // Invalid numeric bases emit ::ibase; symbolic bases echo silently.
  #[test]
  fn base_validation() {
    assert_eq!(
      interpret("ChampernowneNumber[1]").unwrap(),
      "ChampernowneNumber[1]"
    );
    assert_eq!(
      interpret("ChampernowneNumber[2.5]").unwrap(),
      "ChampernowneNumber[2.5]"
    );
    assert_eq!(
      interpret("ChampernowneNumber[x]").unwrap(),
      "ChampernowneNumber[x]"
    );
  }
}

mod mandelbrot_set_iteration_count_tests {
  use woxi::interpret;

  // The count is how many iterates z_k of z -> z^2 + c keep |z| <= 2,
  // capped at MaxIterations (default 1000). Points inside the exactly
  // decided cardioid/bulb report cap + 1; bounded orbits outside them
  // report the cap itself.
  #[test]
  fn counting_convention() {
    assert_eq!(
      interpret("MandelbrotSetIterationCount[0.2501]").unwrap(),
      "311"
    );
    // z1 = 2 counts (|z| = 2 inclusive), z2 = 6 escapes.
    assert_eq!(interpret("MandelbrotSetIterationCount[2]").unwrap(), "1");
    // |c| > 2 immediately: nothing to count.
    assert_eq!(
      interpret("MandelbrotSetIterationCount[3 + 4 I]").unwrap(),
      "0"
    );
    // Cardioid/bulb points short-circuit to cap + 1…
    assert_eq!(interpret("MandelbrotSetIterationCount[0]").unwrap(), "1001");
    assert_eq!(
      interpret("MandelbrotSetIterationCount[-1]").unwrap(),
      "1001"
    );
    assert_eq!(
      interpret("MandelbrotSetIterationCount[1/4]").unwrap(),
      "1001"
    );
    // …while other bounded orbits report exactly the cap.
    assert_eq!(interpret("MandelbrotSetIterationCount[I]").unwrap(), "1000");
    assert_eq!(
      interpret("MandelbrotSetIterationCount[0.3 + 0.5 I]").unwrap(),
      "1000"
    );
  }

  #[test]
  fn max_iterations_and_threading() {
    assert_eq!(
      interpret("MandelbrotSetIterationCount[0.2501, MaxIterations -> 250]")
        .unwrap(),
      "250"
    );
    assert_eq!(
      interpret("MandelbrotSetIterationCount[0.2501, 250]").unwrap(),
      "250"
    );
    assert_eq!(
      interpret("MandelbrotSetIterationCount[I, MaxIterations -> 50]").unwrap(),
      "50"
    );
    assert_eq!(
      interpret("MandelbrotSetIterationCount[{0, 1, 2}]").unwrap(),
      "{1001, 2, 1}"
    );
  }

  // Symbolic input echoes; unknown options emit ::optx and echo.
  #[test]
  fn unevaluated_forms() {
    assert_eq!(
      interpret("MandelbrotSetIterationCount[x]").unwrap(),
      "MandelbrotSetIterationCount[x]"
    );
    assert_eq!(
      interpret("MandelbrotSetIterationCount[]").unwrap(),
      "MandelbrotSetIterationCount[]"
    );
    assert_eq!(
      interpret("MandelbrotSetIterationCount[0, Foo -> 1]").unwrap(),
      "MandelbrotSetIterationCount[0, Foo -> 1]"
    );
    assert_eq!(
      interpret("MandelbrotSetIterationCount[2, EscapeRadius -> 10]").unwrap(),
      "MandelbrotSetIterationCount[2, EscapeRadius -> 10]"
    );
  }
}

mod list_z_transform_tests {
  use woxi::interpret;

  #[test]
  fn basic_transforms() {
    assert_eq!(
      interpret("ListZTransform[{1, 2, 3}, z]").unwrap(),
      "1 + 3/z^2 + 2/z"
    );
    assert_eq!(
      interpret("ListZTransform[{a, b, c}, z]").unwrap(),
      "a + c/z^2 + b/z"
    );
    // Numeric z evaluates the sum.
    assert_eq!(interpret("ListZTransform[{1, 2, 3}, 2]").unwrap(), "11/4");
  }

  // The third argument shifts the starting index; an empty list gives {}.
  #[test]
  fn shift_and_edge_cases() {
    assert_eq!(
      interpret("ListZTransform[{1, 2}, z, 3]").unwrap(),
      "2/z^4 + z^(-3)"
    );
    assert_eq!(interpret("ListZTransform[{}, z]").unwrap(), "{}");
    assert_eq!(
      interpret("ListZTransform[x, z]").unwrap(),
      "ListZTransform[x, z]"
    );
  }
}

mod discrete_hadamard_transform_tests {
  use woxi::interpret;

  // Sequency-ordered Walsh–Hadamard transform with 1/Sqrt[N] scaling;
  // inputs zero-pad to the next power of two.
  #[test]
  fn exact_transforms() {
    assert_eq!(
      interpret("DiscreteHadamardTransform[{1, 2, 3, 4}]").unwrap(),
      "{5, -2, 0, -1}"
    );
    assert_eq!(
      interpret("DiscreteHadamardTransform[{1, 0}]").unwrap(),
      "{1/Sqrt[2], 1/Sqrt[2]}"
    );
    // Zero-padding: length 3 transforms as {1, 2, 3, 0}.
    assert_eq!(
      interpret("DiscreteHadamardTransform[{1, 2, 3}]").unwrap(),
      "{3, 0, -2, 1}"
    );
    assert_eq!(
      interpret("DiscreteHadamardTransform[{1, 2, 3, 4, 5}]").unwrap(),
      "{15/(2*Sqrt[2]), 5/(2*Sqrt[2]), -9/(2*Sqrt[2]), 1/(2*Sqrt[2]), 5/(2*Sqrt[2]), -5/(2*Sqrt[2]), -7/(2*Sqrt[2]), 3/(2*Sqrt[2])}"
    );
  }

  #[test]
  fn real_and_invalid() {
    assert_eq!(
      interpret("DiscreteHadamardTransform[{1., 2., 3., 4.}]").unwrap(),
      "{5., -2., 0., -1.}"
    );
    assert_eq!(
      interpret("DiscreteHadamardTransform[{a, b}]").unwrap(),
      "DiscreteHadamardTransform[{a, b}]"
    );
    assert_eq!(
      interpret("DiscreteHadamardTransform[x]").unwrap(),
      "DiscreteHadamardTransform[x]"
    );
  }
}

mod parametric_window_tests {
  use woxi::interpret;

  // CauchyWindow[x, α] = 1/(1 + (2αx)²) with default α = 3.
  #[test]
  fn cauchy_window() {
    assert_eq!(interpret("CauchyWindow[1/4]").unwrap(), "4/13");
    assert_eq!(interpret("CauchyWindow[0]").unwrap(), "1");
    assert_eq!(interpret("CauchyWindow[1/6]").unwrap(), "1/2");
    assert_eq!(interpret("CauchyWindow[1/4, 5]").unwrap(), "4/29");
    assert_eq!(interpret("CauchyWindow[1/4, 5/2]").unwrap(), "16/41");
    assert_eq!(interpret("CauchyWindow[-1/4]").unwrap(), "4/13");
    assert_eq!(interpret("CauchyWindow[3/4]").unwrap(), "0");
    assert_eq!(
      interpret("CauchyWindow[0.2]").unwrap(),
      "0.40983606557377045"
    );
    assert_eq!(interpret("CauchyWindow[x]").unwrap(), "CauchyWindow[x]");
  }

  // PoissonWindow[x, α] = E^(-2α|x|); exact results keep the unfolded
  // E^(-3/2) form.
  #[test]
  fn poisson_window() {
    assert_eq!(interpret("PoissonWindow[1/4]").unwrap(), "E^(-3/2)");
    assert_eq!(interpret("PoissonWindow[1/4, 5]").unwrap(), "E^(-5/2)");
    assert_eq!(interpret("PoissonWindow[-1/3]").unwrap(), "E^(-2)");
    assert_eq!(interpret("PoissonWindow[0]").unwrap(), "1");
    assert_eq!(
      interpret("PoissonWindow[0.2]").unwrap(),
      "0.301194211912202"
    );
  }

  // BartlettHannWindow[x] = 31/50 - (12/25)|x| + (19/50)Cos[2πx].
  #[test]
  fn bartlett_hann_window() {
    assert_eq!(interpret("BartlettHannWindow[1/4]").unwrap(), "1/2");
    assert_eq!(interpret("BartlettHannWindow[0]").unwrap(), "1");
    assert_eq!(interpret("BartlettHannWindow[1/6]").unwrap(), "73/100");
    assert_eq!(interpret("BartlettHannWindow[1/3]").unwrap(), "27/100");
    assert_eq!(interpret("BartlettHannWindow[-1/4]").unwrap(), "1/2");
    assert_eq!(
      interpret("BartlettHannWindow[0.2]").unwrap(),
      "0.6414264578624801"
    );
  }

  // wolframscript's KaiserBesselWindow is a rational 4-term cosine sum
  // with coefficients {402, 498, 99, 1}/1000 (fitted exactly).
  #[test]
  fn kaiser_bessel_window() {
    assert_eq!(interpret("KaiserBesselWindow[1/4]").unwrap(), "303/1000");
    assert_eq!(interpret("KaiserBesselWindow[0]").unwrap(), "1");
    assert_eq!(interpret("KaiserBesselWindow[1/2]").unwrap(), "1/500");
    assert_eq!(interpret("KaiserBesselWindow[1/6]").unwrap(), "1201/2000");
    assert_eq!(
      interpret("KaiserBesselWindow[0.2]").unwrap(),
      "0.47498876376122917"
    );
    // One argument only (::argx for more).
    assert_eq!(
      interpret("KaiserBesselWindow[1/4, 3]").unwrap(),
      "KaiserBesselWindow[1/4, 3]"
    );
  }
}

mod annuity_due_tests {
  use woxi::interpret;

  // An annuity-due pays at the start of each interval:
  // TimeValue[AnnuityDue[...]] = (1+i)^q · TimeValue[Annuity[...]].
  // Exact rates give exact rationals matching wolframscript byte-for-byte
  // (real rates inherit the existing Annuity real path).
  #[test]
  fn exact_values() {
    assert_eq!(
      interpret("TimeValue[AnnuityDue[100, 5], 1/20, 0]").unwrap(),
      "88410100/194481"
    );
    // Future value at t = 5.
    assert_eq!(
      interpret("TimeValue[AnnuityDue[100, 5], 1/20, 5]").unwrap(),
      "18566121/32000"
    );
    assert_eq!(
      interpret("TimeValue[AnnuityDue[50, 3], 1/10, 3]").unwrap(),
      "3641/20"
    );
    // The defining relationship against the ordinary annuity.
    assert_eq!(
      interpret(
        "TimeValue[AnnuityDue[100, 5], 1/20, 0] == (21/20) TimeValue[Annuity[100, 5], 1/20, 0]"
      )
      .unwrap(),
      "True"
    );
  }

  // The bare object is a symbolic container, like Annuity.
  #[test]
  fn passthrough() {
    assert_eq!(
      interpret("AnnuityDue[100, 5]").unwrap(),
      "AnnuityDue[100, 5]"
    );
  }
}

mod fresnel_fg_tests {
  use woxi::interpret;

  // The auxiliary Fresnel moduli: exact at 0 and Infinity, symbolic for
  // other exact arguments, threading over lists.
  #[test]
  fn structural_cases() {
    assert_eq!(interpret("FresnelF[0]").unwrap(), "1/2");
    assert_eq!(interpret("FresnelG[0]").unwrap(), "1/2");
    assert_eq!(interpret("FresnelF[Infinity]").unwrap(), "0");
    assert_eq!(interpret("FresnelG[Infinity]").unwrap(), "0");
    assert_eq!(interpret("FresnelF[1/2]").unwrap(), "FresnelF[1/2]");
    assert_eq!(interpret("FresnelF[x]").unwrap(), "FresnelF[x]");
    assert_eq!(
      interpret("FresnelF[-Infinity]").unwrap(),
      "FresnelF[-Infinity]"
    );
  }

  // A wolframscript-byte-exact machine point (the general real path can
  // differ in the last digits; see the implementation note).
  #[test]
  fn machine_value() {
    assert_eq!(interpret("FresnelF[0.75]").unwrap(), "0.3342840193756982");
  }
}

mod bigfloat_power {
  use super::*;

  // Power/Sqrt on an arbitrary-precision (BigFloat) base used to be left
  // unevaluated (e.g. `2.`30.^2`). Integer-exponent results with few
  // significant digits match wolframscript byte-for-byte.
  #[test]
  fn integer_exponent_matches_ws() {
    assert_eq!(interpret("N[2, 30]^2").unwrap(), "4.`29.69897000433602");
    assert_eq!(interpret("N[2, 30]^3").unwrap(), "8.`29.522878745280337");
    assert_eq!(interpret("N[10, 50]^2").unwrap(), "100.`49.69897000433602");
    assert_eq!(interpret("N[5, 40]^2").unwrap(), "25.`39.69897000433602");
  }

  #[test]
  fn negative_exponent_matches_ws() {
    assert_eq!(interpret("N[2, 30]^(-1)").unwrap(), "0.5`30.");
  }

  #[test]
  fn sqrt_of_bigfloat_evaluates() {
    // Previously returned Sqrt[2.`30.] unevaluated. Now computes the value
    // with the correct precision tag (30 - log10(1/2)); the leading digits
    // match sqrt(2) exactly (trailing guard digits, like the rest of Woxi's
    // BigFloat display, are not asserted).
    let r = interpret("Sqrt[N[2, 30]]").unwrap();
    assert!(
      r.starts_with("1.41421356237309504880168872420969807856967187537"),
      "unexpected Sqrt value: {r}"
    );
    assert!(r.contains("`30.30102999566398"), "wrong precision tag: {r}");
  }

  #[test]
  fn fractional_exponent_evaluates() {
    let r = interpret("N[2, 30]^(1/2)").unwrap();
    assert!(
      r.starts_with("1.41421356237309504880168872420969807856967187537"),
      "unexpected value: {r}"
    );
    assert!(r.contains("`30.30102999566398"), "wrong precision tag: {r}");
  }
}

mod bigfloat_exp_log {
  use super::*;

  // Exp/Log on a BigFloat argument used to be left unevaluated (E^1.`30.,
  // Log[2.`30.]). Cases whose result has few significant digits match
  // wolframscript byte-for-byte.
  #[test]
  fn exp_of_one_matches_ws() {
    assert_eq!(
      interpret("Exp[N[1, 30]]").unwrap(),
      "2.718281828459045235360287471352662497757247093699959574967`30."
    );
  }

  #[test]
  fn e_power_bigfloat_routes_to_exp() {
    // E^N[1,30] must reduce like Exp[N[1,30]] rather than staying E^1.`30.
    assert_eq!(
      interpret("E^N[1, 30]").unwrap(),
      interpret("Exp[N[1, 30]]").unwrap()
    );
  }

  #[test]
  fn log_of_two_matches_ws() {
    assert_eq!(
      interpret("Log[N[2, 30]]").unwrap(),
      "0.6931471805599453094172321214581765680755001343602552541208`29.84082546104514"
    );
  }

  // An argument past the machine range read as Infinity when the result's
  // precision was computed, and the digit count overflowed (a panic).
  #[test]
  fn log_past_the_machine_range() {
    assert_eq!(
      interpret("Round[Log[1.*^308 * 10.], 10^-6]").unwrap(),
      "355749397/500000"
    );
    assert_eq!(
      interpret("Round[Log[2, 1.*^308 * 10.], 10^-6]").unwrap(),
      "1026475781/1000000"
    );
  }

  // An argument below the machine range underflowed to 0. when its sign
  // was checked, so the Log stayed unevaluated (Log[4.7`20.*^-400]).
  #[test]
  fn log_below_the_machine_range() {
    let r = interpret("Log[4.7`20*^-400]").unwrap();
    assert!(
      r.starts_with("-919.4864746889022607")
        && r.ends_with("`22.963545345307455"),
      "unexpected value: {r}"
    );
    assert_eq!(
      interpret("Round[Log[10, 4.7`20*^-400], 10^-6]").unwrap(),
      "-199663951/500000"
    );
    let neg = interpret("Log[-4.7`20*^-400]").unwrap();
    assert!(
      neg.starts_with("-919.4864746889022607") && neg.ends_with("*I"),
      "unexpected value: {neg}"
    );
    // The floor of the decimal logarithm of a tiny high-precision difference.
    assert_eq!(
      interpret(
        "Floor[Abs[Log[10, N[Pi - 314159265358979/10^14, 20] * 10^-400]]]"
      )
      .unwrap(),
      "414"
    );
  }

  // An arbitrary-precision argument below the machine range (1.*^-330)
  // read as `0.` as an f64 and was treated as zero, leaving Log unevaluated.
  #[test]
  fn log_of_bigfloat_below_the_machine_range() {
    assert_eq!(interpret("Floor[Log[N[10^-330/3, 20]]]").unwrap(), "-761");
    assert_eq!(
      interpret("Floor[Abs[Log[10, N[10^-1433/7, 40]]]]").unwrap(),
      "1433"
    );
    assert_eq!(
      interpret("Round[Log[2, N[10^-500, 30]], 10^-6]").unwrap(),
      "-1660964047/1000000"
    );
    assert_eq!(
      interpret("Round[Re[Log[N[-10^-400, 20]]], 10^-6]").unwrap(),
      "-921034037/1000000"
    );
    // Precision rises to 20 + log10(|ln x|).
    assert_eq!(
      interpret("Round[Precision[Log[N[10^-330/3, 20]]], 10^-6]").unwrap(),
      "22881357/1000000"
    );
  }

  // `Log[1.`p]` is the zero `0``p`; a value that merely rounds to 1. as an
  // f64 must still get its own (tiny) logarithm.
  #[test]
  fn log_of_bigfloat_one() {
    assert_eq!(interpret("Log[N[1, 20]]").unwrap(), "0``20.");
    // A zero known to accuracy 20, as for Log[N[1, 20]].
    assert_eq!(interpret("Re[Log[N[-1, 20]]]").unwrap(), "0``20.");
    assert_eq!(
      interpret("Round[Log[1.0000000000000000001`30] 10^19, 10^-6]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Round[Precision[Log[1.0000000000000000001`30]]]").unwrap(),
      "11"
    );
    assert_eq!(
      interpret("Log[N[10, 20]]").unwrap(),
      "2.3025850929940456840179914546843642076`20.362215688699465"
    );
  }

  #[test]
  fn exp_tracks_precision() {
    // Exp[N[10,30]] precision drops to 30 - log10(10) = 29.
    let r = interpret("Exp[N[10, 30]]").unwrap();
    assert!(
      r.starts_with("22026.4657948067165169579006452842443663535"),
      "value: {r}"
    );
    assert!(r.ends_with("`29."), "precision tag: {r}");
  }

  #[test]
  fn log_tracks_precision() {
    // Log[N[100,30]] precision rises to 30 + log10(Log[100]).
    let r = interpret("Log[N[100, 30]]").unwrap();
    assert!(
      r.starts_with("4.60517018598809136803598290936872841520220297725"),
      "value: {r}"
    );
    assert!(r.contains("`30.6632456843634"), "precision tag: {r}");
  }
}

mod bigfloat_subtract {
  use super::*;

  // A machine factor makes a product machine precision.
  #[test]
  fn machine_factor_demotes_product() {
    assert_eq!(interpret("2.5`50 * 0.5").unwrap(), "1.25");
    assert_eq!(interpret("Times[0.5, x, 2.5`50]").unwrap(), "1.25*x");
    assert_eq!(
      interpret("NestList[2`50 # (1 - #) &, 0.5, 2]").unwrap(),
      "{0.5, 0.5, 0.5}"
    );
  }

  // A machine literal past the machine range is an arbitrary-precision
  // number of machine precision; one below it underflows to zero.
  #[test]
  fn overflowing_scientific_literal() {
    assert_eq!(
      interpret("{Precision[1.*^400], 1.*^400 > 10^399, 1.*^-400}").unwrap(),
      "{15.954589770191005, True, 0.}"
    );
  }

  // Machine arithmetic that leaves the machine range keeps the mantissa's
  // 53 bits (one fewer for an exact integer power); an inexact exponent
  // loses the digits it amplifies.
  #[test]
  fn overflowing_machine_arithmetic_precision() {
    assert_eq!(
      interpret("Precision[1.*^200 * 1.*^200]").unwrap(),
      "15.954589770191005"
    );
    assert_eq!(
      interpret("Precision[10.^400]").unwrap(),
      "15.653559774527023"
    );
    assert_eq!(
      interpret("Precision[1.5^3000]").unwrap(),
      "15.653559774527023"
    );
    assert_eq!(
      interpret("Precision[10.^400.]").unwrap(),
      "12.990314090163578"
    );
  }

  // Numbers beyond the machine range still order correctly, and a tiny
  // arbitrary-precision literal is no zero.
  #[test]
  fn out_of_range_comparisons() {
    assert_eq!(
      interpret(
        "{Exp[1000.] > 10^400, 1.5`20*^400 > 2.5`20*^399, \
         1.5`20*^-400 > 0, Positive[1.5`20*^-400], Negative[-1.*^400]}"
      )
      .unwrap(),
      "{True, True, True, True, True}"
    );
    assert_eq!(
      interpret("InputForm[{1.5`20*^-400, 1.5``20*^-400}]").unwrap(),
      "InputForm[{1.5`20.*^-400, 0``20.}]"
    );
  }

  // An exact numeric term joins an arbitrary-precision sum as a number; the
  // precision follows from the inexact term's absolute error alone.
  #[test]
  fn exact_irrational_term() {
    assert_eq!(
      interpret("3.5`50 + Sqrt[5]").unwrap(),
      "5.7360679774997896964091736687312762354406183596115257242708972454105209256378`50.21454624511528"
    );
    assert_eq!(
      interpret(
        "InputForm[1 + Sqrt[5] - \
         3.4985616993277015199989453819445392678868790365444268365728236385235`50.]"
      )
      .unwrap(),
      "InputForm[-0.26249372182791182358977171321326303244626067693290111230192639311297907436219`48.87522938329249]"
    );
    assert_eq!(interpret("3.5`50 + x").unwrap(), "3.5`50. + x");
  }

  // The `-` operator on a BigFloat used to collapse to a 16-digit machine Real
  // (N[Pi,30] - 3 gave 0.14159265358979312). It must stay precision-tracked
  // like Subtract[] and Plus.
  #[test]
  fn minus_operator_keeps_precision() {
    let r = interpret("N[Pi, 30] - 3").unwrap();
    // Correct to far more than machine-double's 16 digits, with the WS
    // precision tag (30 minus the lost leading digit).
    assert!(
      r.starts_with("0.14159265358979323846264338327950288419716939937510"),
      "value lost precision: {r}"
    );
    assert!(
      r.contains("`28.653890848257205"),
      "wrong precision tag: {r}"
    );
  }

  #[test]
  fn minus_matches_subtract_function() {
    assert_eq!(
      interpret("N[Pi, 30] - 3").unwrap(),
      interpret("Subtract[N[Pi, 30], 3]").unwrap()
    );
  }

  #[test]
  fn clean_bigfloat_sums_match_ws() {
    assert_eq!(interpret("N[10, 30] + N[5, 30]").unwrap(), "15.`30.");
    assert_eq!(interpret("N[2, 20] + N[3, 20]").unwrap(), "5.`20.");
  }

  #[test]
  fn bigfloat_sum_value_is_arbitrary_precision() {
    // N[Pi,30] + 1 must carry Pi's digits past the machine-double limit.
    let r = interpret("N[Pi, 30] + 1").unwrap();
    assert!(
      r.starts_with("4.14159265358979323846264338327950288419716939937510"),
      "sum lost precision: {r}"
    );
  }
}

mod bigfloat_trig {
  use super::*;

  // Tan/Cot/Sec/Csc on a BigFloat used to be left unevaluated (Tan[1.`30.]).
  // They reduce to Sin/Cos ratios; the precision tag matches wolframscript.
  #[test]
  fn tan_of_bigfloat_evaluates() {
    let r = interpret("Tan[N[1, 30]]").unwrap();
    assert!(
      r.starts_with("1.5574077246549022305069748074583601730872507723815"),
      "value: {r}"
    );
    assert!(r.contains("`29.65767596643728"), "precision tag: {r}");
  }

  #[test]
  fn cot_of_bigfloat_evaluates() {
    let r = interpret("Cot[N[1, 30]]").unwrap();
    assert!(
      r.starts_with("0.6420926159343307030064199865942656202302781139181"),
      "value: {r}"
    );
    assert!(r.contains("`29.65767596643728"), "precision tag: {r}");
  }

  #[test]
  fn sec_of_bigfloat_evaluates() {
    let r = interpret("Sec[N[1, 30]]").unwrap();
    assert!(
      r.starts_with("1.8508157176809256179117532413986501934703966550940"),
      "value: {r}"
    );
    assert!(r.contains("`29.807597675558274"), "precision tag: {r}");
  }

  #[test]
  fn csc_of_bigfloat_evaluates() {
    let r = interpret("Csc[N[1, 30]]").unwrap();
    assert!(
      r.starts_with("1.1883951057781212162615994523745510035278298340979"),
      "value: {r}"
    );
    assert!(r.contains("`30.192402324441726"), "precision tag: {r}");
  }

  // Machine-real base with an exact Integer exponent: wolframscript computes
  // these by multiplication chains, not libm pow, and the two can differ in
  // the last ULP. Every expected value below is wolframscript's exact output.
  mod real_integer_power_chains {
    use super::*;

    // An exact half-integer exponent: x^(n + 1/2) = x^n Sqrt[x] and
    // x^-(n + 1/2) = (1/x^n)(1/Sqrt[x]), for machine reals and for N of
    // exact radicals alike.
    #[test]
    fn half_integer_exponent_is_power_times_square_root() {
      assert_eq!(
        interpret(
          "InputForm[{3.^(-1/2), 3.^(-5/2), 2.^(-1/2), 1.5^(-1/2), \
           N[3^(-1/2)], N[3/Sqrt[2]], N[3^(-5/2)], (-2.)^(-1/2), 7.^(-1/3)}]"
        )
        .unwrap(),
        "InputForm[{0.5773502691896258, 0.06415002990995843, \
         0.7071067811865475, 0.8164965809277261, 0.5773502691896258, \
         2.1213203435596424, 0.06415002990995843, 0. - 0.7071067811865475*I, \
         0.5227579585747102}]"
      );
    }

    #[test]
    fn negative_exponent_uses_reciprocal_of_positive_power() {
      // libm pow gives 0.017834349827242368 — one ULP off. Found by
      // differential fuzzing (make fuzz-diff).
      assert_eq!(
        interpret("7.488095238095239^-2").unwrap(),
        "0.01783434982724237"
      );
      assert_eq!(
        interpret(
          "Power[Plus[Times[Divide[-5, 4], Times[-13, Divide[1, 7]]], \
           Subtract[Divide[7, 6], -4.0]], -2]"
        )
        .unwrap(),
        "0.01783434982724237"
      );
    }

    #[test]
    fn small_exponent_chain_table() {
      // n < 16 uses a fixed chain table (x^6 = ((x·x²))² here, not pow).
      assert_eq!(
        interpret("12.23936521647462^6").unwrap(),
        "3.3616567340954533*^6"
      );
      assert_eq!(
        interpret("8.6806365087523^6").unwrap(),
        "427867.62481567793"
      );
      assert_eq!(interpret("1.855199^14").unwrap(), "5720.935105931365");
      assert_eq!(interpret("1.855199^15").unwrap(), "10613.473087588762");
    }

    #[test]
    fn real_typed_exponent_still_uses_libm_pow() {
      // A Real exponent (even integer-valued) goes through libm pow in
      // wolframscript — note the different last digit vs the `^6` case.
      assert_eq!(
        interpret("12.23936521647462^6.").unwrap(),
        "3.3616567340954538*^6"
      );
    }

    #[test]
    fn medium_exponent_radix4_digit_peeling() {
      // 16 <= |n| < 32 peels base-4 digits (x^-13 = 1/(x·(x²·x⁴)²)).
      assert_eq!(
        interpret("23.138004741^-13").unwrap(),
        "1.8355373479186956*^-18"
      );
    }

    #[test]
    fn large_exponent_alternating_binary_and_radix4() {
      assert_eq!(interpret("1.0346322539^122").unwrap(), "63.66395247925368");
      assert_eq!(
        interpret("1.0609804891^2127").unwrap(),
        "4.782274689686765*^54"
      );
      assert_eq!(
        interpret("0.96602143336^-2127").unwrap(),
        "8.573468150695504*^31"
      );
    }

    #[test]
    fn negative_base_keeps_chain_semantics() {
      assert_eq!(
        interpret("(-7.488095238095239)^-2").unwrap(),
        "0.01783434982724237"
      );
      assert_eq!(
        interpret("(-7.488095238095239)^3").unwrap(),
        "-419.869258516899"
      );
    }

    #[test]
    fn complex_float_integer_powers_use_chains() {
      // Complex machine bases use the same chains, with a scaled fused
      // reciprocal for negative exponents (the log/exp path is a ULP off,
      // and so was the Smith-style division this used to do).
      assert_eq!(
        interpret("(1.5 + 2.5 I)^-2").unwrap(),
        "-0.05536332179930796 - 0.10380622837370242*I"
      );
      assert_eq!(
        interpret("(1.5 + 2.5 I)^-1").unwrap(),
        "0.17647058823529413 - 0.29411764705882354*I"
      );
      assert_eq!(
        interpret("(-0.46872406 + 2.28458072 I)^9").unwrap(),
        "-1977.3101018669993 - 505.83083638499534*I"
      );
      assert_eq!(
        interpret("(-2.914 - 3.775221291 I)^-10").unwrap(),
        "-1.57443249348989*^-7 - 4.704549167242218*^-8*I"
      );
      // Regression: Smith's algorithm was a ULP off here, and lost bits
      // outright once the squares reached the denormal range.
      assert_eq!(
        interpret("(6.037379 - 17.102549 I)^-1").unwrap(),
        "0.018353645602933035 + 0.05199178704083292*I"
      );
      assert_eq!(
        interpret("(-17.680043 + 0.297429 I)^-1").unwrap(),
        "-0.056544945690458245 - 0.0009512480626753738*I"
      );
      assert_eq!(
        interpret("(1.5*^-160 + 2.5*^-160 I)^-1").unwrap(),
        "1.7647058823529415*^159 - 2.941176470588236*^159*I"
      );
      assert_eq!(
        interpret("(1.5*^155 + 2.5*^155 I)^-1").unwrap(),
        "1.7647058823529413*^-156 - 2.9411764705882355*^-156*I"
      );
    }
  }

  // N-ary numeric Times/Plus fold as a balanced machine tree over the
  // arguments in input order (left half takes ceil(n/2)); exact subtrees
  // combine exactly, and mixed nodes convert the exact side to f64. Every
  // expected value below is wolframscript's exact output.
  mod nary_machine_fold {
    use super::*;

    #[test]
    fn times_folds_input_order_not_exact_first() {
      // (68*63.6)*57, one ulp away from the coalesced (68*57)*63.6.
      // Found by differential fuzzing (make fuzz-diff).
      assert_eq!(
        interpret("Times[68, 63.599999999999994, 57]").unwrap(),
        "246513.59999999995"
      );
      assert_eq!(
        interpret("Times[68, 63.599999999999994, 54]").unwrap(),
        "233539.19999999995"
      );
      // Same product with the real last coalesces the exact pair first.
      assert_eq!(
        interpret("Times[68, 54, 63.599999999999994]").unwrap(),
        "233539.19999999998"
      );
    }

    #[test]
    fn times_balanced_tree_with_exact_subtrees() {
      // 4 args: (0.7*3)*(0.9*N[1/7]).
      assert_eq!(
        interpret("Times[0.7, 3, 0.9, 1/7]").unwrap(),
        "0.2699999999999999"
      );
      // The right pair 1/3*3 combines exactly to 1.
      assert_eq!(
        interpret("Times[0.1, 1/3, 1/3, 3]").unwrap(),
        "0.03333333333333333"
      );
      assert_eq!(
        interpret("Times[3, 1/7, 0.1, 0.2, 0.3]").unwrap(),
        "0.0025714285714285713"
      );
      assert_eq!(
        interpret("Times[0.1, 0.2, 3, 1/7, 0.3]").unwrap(),
        "0.0025714285714285717"
      );
    }

    #[test]
    fn plus_balanced_tree_with_exact_subtrees() {
      // The adjacent rationals 19/27 + 49/3 combine exactly; converting
      // each to f64 first would be one ulp lower.
      assert_eq!(
        interpret("Plus[19/27, 49/3, 0.1, 0.2]").unwrap(),
        "17.33703703703704"
      );
      // The rational tail sums exactly to 1.
      assert_eq!(interpret("Plus[0.1, 1/3, 1/3, 1/3]").unwrap(), "1.1");
      // But exact terms in separate subtrees still convert individually.
      assert_eq!(
        interpret("Plus[22, -59, 34, 14.6]").unwrap(),
        "11.600000000000001"
      );
      assert_eq!(interpret("Plus[2^60, 1, -2^60, 0.5]").unwrap(), "0.");
    }
  }
}

// Powers with an infinite base or exponent follow the direction and the
// modulus, not just the sign: a unit-modulus base never settles, a base
// outside the unit circle diverges (to Infinity only when it is a positive
// real), and one inside it vanishes.
mod infinite_power_rules {
  use super::*;

  #[test]
  fn infinite_exponent_uses_the_modulus() {
    // |z| > 1 diverges; only a positive real base keeps a direction.
    assert_eq!(interpret("2^Infinity").unwrap(), "Infinity");
    assert_eq!(interpret("(-2)^Infinity").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("(2 + I)^Infinity").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("(1 + I)^Infinity").unwrap(), "ComplexInfinity");
    // |z| < 1 vanishes, whatever the direction. Regression: a negative base
    // used to give ComplexInfinity here.
    assert_eq!(interpret("(1/2)^Infinity").unwrap(), "0");
    assert_eq!(interpret("(-1/2)^Infinity").unwrap(), "0");
    assert_eq!(interpret("(1/2 + I/2)^Infinity").unwrap(), "0");
    // A negative exponent direction swaps the two divergent cases.
    assert_eq!(interpret("(-2)^(-Infinity)").unwrap(), "0");
    assert_eq!(interpret("(2 + I)^(-Infinity)").unwrap(), "0");
    assert_eq!(interpret("(1/2)^(-Infinity)").unwrap(), "Infinity");
    assert_eq!(interpret("(-1/2)^(-Infinity)").unwrap(), "ComplexInfinity");
    assert_eq!(
      interpret("(1/2 + I/2)^(-Infinity)").unwrap(),
      "ComplexInfinity"
    );
  }

  #[test]
  fn unit_modulus_bases_are_indeterminate() {
    clear_state();
    assert_eq!(interpret("(-1)^Infinity").unwrap(), "Indeterminate");
    assert_eq!(interpret("(-1)^(-Infinity)").unwrap(), "Indeterminate");
    assert_eq!(interpret("I^Infinity").unwrap(), "Indeterminate");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("Infinity::indet")),
      "got {msgs:?}"
    );
  }

  #[test]
  fn infinite_base_raises_its_direction() {
    // DirectedInfinity[d]^p is DirectedInfinity[d^p] for a positive real p.
    assert_eq!(interpret("Infinity^2").unwrap(), "Infinity");
    assert_eq!(interpret("(-Infinity)^2").unwrap(), "Infinity");
    assert_eq!(interpret("(-Infinity)^3").unwrap(), "-Infinity");
    assert_eq!(
      interpret("(-Infinity)^(1/2)").unwrap(),
      "DirectedInfinity[I]"
    );
    assert_eq!(interpret("DirectedInfinity[I]^2").unwrap(), "-Infinity");
    // Negative exponents vanish, whatever the direction.
    assert_eq!(interpret("Infinity^(-2)").unwrap(), "0");
    assert_eq!(interpret("DirectedInfinity[I]^(-1)").unwrap(), "0");
    assert_eq!(interpret("ComplexInfinity^(-1)").unwrap(), "0");
    // ComplexInfinity keeps its unknown direction.
    assert_eq!(interpret("ComplexInfinity^2").unwrap(), "ComplexInfinity");
    assert_eq!(
      interpret("ComplexInfinity^(1/2)").unwrap(),
      "ComplexInfinity"
    );
  }

  #[test]
  fn complex_exponents_on_an_infinite_base() {
    // A purely imaginary exponent never settles; otherwise the real part
    // decides between divergence and vanishing.
    assert_eq!(interpret("Infinity^I").unwrap(), "Indeterminate");
    assert_eq!(interpret("Infinity^(2*I)").unwrap(), "Indeterminate");
    assert_eq!(interpret("(-Infinity)^I").unwrap(), "Indeterminate");
    assert_eq!(interpret("ComplexInfinity^I").unwrap(), "Indeterminate");
    assert_eq!(interpret("Infinity^(1 + I)").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("Infinity^(-1 - I)").unwrap(), "0");
  }

  #[test]
  fn both_sides_infinite() {
    // Only the exponent's direction matters — an infinite base is never a
    // positive real, so a diverging power is ComplexInfinity.
    assert_eq!(interpret("Infinity^Infinity").unwrap(), "ComplexInfinity");
    assert_eq!(
      interpret("(-Infinity)^Infinity").unwrap(),
      "ComplexInfinity"
    );
    assert_eq!(
      interpret("ComplexInfinity^Infinity").unwrap(),
      "ComplexInfinity"
    );
    assert_eq!(interpret("Infinity^(-Infinity)").unwrap(), "0");
    assert_eq!(interpret("(-Infinity)^(-Infinity)").unwrap(), "0");
    assert_eq!(interpret("ComplexInfinity^(-Infinity)").unwrap(), "0");
  }
}

// Indeterminate is not a symbol that happens to be called Indeterminate: it
// absorbs arithmetic and refuses to be compared, even with itself.
mod indeterminate_propagation {
  use super::*;

  #[test]
  fn powers_absorb_it() {
    // Regression: Indeterminate^0 and 1^Indeterminate used to be 1.
    assert_eq!(interpret("Indeterminate^0").unwrap(), "Indeterminate");
    assert_eq!(interpret("1^Indeterminate").unwrap(), "Indeterminate");
    assert_eq!(interpret("Indeterminate^2").unwrap(), "Indeterminate");
    assert_eq!(interpret("2^Indeterminate").unwrap(), "Indeterminate");
    assert_eq!(interpret("0^Indeterminate").unwrap(), "Indeterminate");
    // The ordinary shortcuts still hold.
    assert_eq!(interpret("1^2").unwrap(), "1");
    assert_eq!(interpret("5^0").unwrap(), "1");
  }

  #[test]
  fn it_does_not_cancel_against_itself() {
    // Regression: Indeterminate/Indeterminate collapsed to 1.
    assert_eq!(
      interpret("Indeterminate/Indeterminate").unwrap(),
      "Indeterminate"
    );
    assert_eq!(interpret("Indeterminate/2").unwrap(), "Indeterminate");
    assert_eq!(interpret("2/Indeterminate").unwrap(), "Indeterminate");
    // Identical symbolic expressions still cancel.
    assert_eq!(interpret("x/x").unwrap(), "1");
  }

  #[test]
  fn abs_and_extrema() {
    assert_eq!(interpret("Abs[Indeterminate]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Max[Indeterminate, 1]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Min[Indeterminate, 1]").unwrap(), "Indeterminate");
    // Lists are flattened first, so a nested Indeterminate counts too.
    assert_eq!(
      interpret("Max[{Indeterminate, 2}]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(interpret("Max[{1, 2}, {3}]").unwrap(), "3");
    assert_eq!(interpret("Abs[-3]").unwrap(), "3");
  }

  #[test]
  fn comparisons_stay_unevaluated() {
    // Regression: these decided structurally, so `x == Indeterminate` silently
    // took a branch.
    assert_eq!(
      interpret("Indeterminate == Indeterminate").unwrap(),
      "Indeterminate == Indeterminate"
    );
    assert_eq!(
      interpret("Indeterminate == 1").unwrap(),
      "Indeterminate == 1"
    );
    assert_eq!(
      interpret("Indeterminate != Indeterminate").unwrap(),
      "Indeterminate != Indeterminate"
    );
    assert_eq!(
      interpret("Infinity == Indeterminate").unwrap(),
      "Infinity == Indeterminate"
    );
    assert_eq!(
      interpret("Equal[Indeterminate, 1, 2]").unwrap(),
      "Indeterminate == 1 == 2"
    );
    assert_eq!(
      interpret("Unequal[Indeterminate, 1]").unwrap(),
      "Indeterminate != 1"
    );
    // SameQ is structural and still decides.
    assert_eq!(
      interpret("Indeterminate === Indeterminate").unwrap(),
      "True"
    );
    assert_eq!(interpret("Indeterminate =!= 1").unwrap(), "True");
    // Ordinary comparisons are untouched.
    assert_eq!(interpret("1 == 1").unwrap(), "True");
    assert_eq!(interpret("1 != 2").unwrap(), "True");
    assert_eq!(interpret("1 == 1 == 1").unwrap(), "True");
  }
}

// Sums and products of infinities follow their directions.
mod directed_infinity_algebra {
  use super::*;

  #[test]
  fn sums_of_infinities() {
    // Same direction absorbs, finite terms are swallowed.
    assert_eq!(interpret("Infinity + 1").unwrap(), "Infinity");
    assert_eq!(interpret("-Infinity + 1").unwrap(), "-Infinity");
    assert_eq!(
      interpret("Infinity + Infinity + Infinity").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("DirectedInfinity[I] + DirectedInfinity[I]").unwrap(),
      "DirectedInfinity[I]"
    );
    assert_eq!(
      interpret("DirectedInfinity[I] + 1").unwrap(),
      "DirectedInfinity[I]"
    );
    // Opposite directions are Indeterminate.
    clear_state();
    assert_eq!(interpret("Infinity - Infinity").unwrap(), "Indeterminate");
    assert_eq!(
      interpret("DirectedInfinity[I] + DirectedInfinity[-I]").unwrap(),
      "Indeterminate"
    );
    // Regression: this used to drop one of the two infinities and give 0.
    assert_eq!(
      interpret("DirectedInfinity[I] - DirectedInfinity[I]").unwrap(),
      "Indeterminate"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("Infinity::indet")),
      "got {msgs:?}"
    );
  }

  #[test]
  fn unrelated_directions_stay_unevaluated() {
    // Regression: the sum used to collapse to Infinity, silently dropping the
    // other direction.
    assert_eq!(
      interpret("DirectedInfinity[I] + Infinity").unwrap(),
      "DirectedInfinity[I] + Infinity"
    );
  }

  #[test]
  fn complex_infinity_in_sums() {
    // With finite terms it keeps its unknown direction, but meeting another
    // infinity leaves nothing determined.
    assert_eq!(interpret("ComplexInfinity + 1").unwrap(), "ComplexInfinity");
    clear_state();
    assert_eq!(
      interpret("ComplexInfinity + Infinity").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("ComplexInfinity + ComplexInfinity").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("ComplexInfinity - ComplexInfinity").unwrap(),
      "Indeterminate"
    );
  }

  #[test]
  fn products_multiply_directions() {
    assert_eq!(
      interpret("DirectedInfinity[I]*2").unwrap(),
      "DirectedInfinity[I]"
    );
    assert_eq!(
      interpret("DirectedInfinity[I]*(-1)").unwrap(),
      "DirectedInfinity[-I]"
    );
    assert_eq!(interpret("DirectedInfinity[I]*I").unwrap(), "-Infinity");
    assert_eq!(
      interpret("DirectedInfinity[I]*Infinity").unwrap(),
      "DirectedInfinity[I]"
    );
    // The plain real cases are unchanged.
    assert_eq!(interpret("2*Infinity").unwrap(), "Infinity");
    assert_eq!(interpret("-2.5*Infinity").unwrap(), "-Infinity");
    assert_eq!(interpret("Pi*Infinity").unwrap(), "Infinity");
    assert_eq!(
      interpret("(-1 + 2*I)*Infinity").unwrap(),
      "DirectedInfinity[(-1 + 2*I)/Sqrt[5]]"
    );
  }
}

// Mod and Quotient with an infinite operand.
mod mod_quotient_infinity {
  use super::*;

  #[test]
  fn infinite_dividend() {
    clear_state();
    assert_eq!(interpret("Mod[Infinity, 2]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Mod[-Infinity, 2]").unwrap(), "Indeterminate");
    assert_eq!(
      interpret("Mod[ComplexInfinity, 2]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Mod[Infinity, Infinity]").unwrap(),
      "Indeterminate"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("Infinity::indet")),
      "got {msgs:?}"
    );
    // Quotient diverges in the direction of the dividend instead.
    assert_eq!(interpret("Quotient[Infinity, 2]").unwrap(), "Infinity");
    assert_eq!(interpret("Quotient[-Infinity, 2]").unwrap(), "-Infinity");
    assert_eq!(interpret("Quotient[Infinity, -2]").unwrap(), "-Infinity");
    assert_eq!(
      interpret("Quotient[Infinity, Infinity]").unwrap(),
      "Indeterminate"
    );
  }

  #[test]
  fn infinite_divisor_takes_nothing_away() {
    assert_eq!(interpret("Mod[2, Infinity]").unwrap(), "2");
    assert_eq!(interpret("Mod[-2, Infinity]").unwrap(), "-2");
    assert_eq!(interpret("Mod[2.5, Infinity]").unwrap(), "2.5");
    assert_eq!(interpret("Mod[2, -Infinity]").unwrap(), "2");
    assert_eq!(interpret("Quotient[2, Infinity]").unwrap(), "0");
    assert_eq!(interpret("Quotient[-2, Infinity]").unwrap(), "0");
    // Finite operands are unaffected.
    assert_eq!(interpret("Mod[7, 3]").unwrap(), "1");
    assert_eq!(interpret("Quotient[7, 3]").unwrap(), "2");
  }
}

// Two plain function-call factors are ordered by their heads, the way
// canonical order does.
mod times_function_head_order {
  use super::*;

  #[test]
  fn heads_decide_the_order() {
    // Regression: heads outside the transcendental list sorted first however
    // late their name, so Zeta and PolyGamma jumped in front of everything.
    assert_eq!(
      interpret("Gamma[x] PolyGamma[0, x]").unwrap(),
      "Gamma[x]*PolyGamma[0, x]"
    );
    assert_eq!(interpret("Gamma[x] Zeta[x]").unwrap(), "Gamma[x]*Zeta[x]");
    assert_eq!(interpret("Zeta[x] Sin[x]").unwrap(), "Sin[x]*Zeta[x]");
    assert_eq!(interpret("Zeta[x] Log[x]").unwrap(), "Log[x]*Zeta[x]");
    assert_eq!(
      interpret("Erf[x] LogGamma[x]").unwrap(),
      "Erf[x]*LogGamma[x]"
    );
    assert_eq!(
      interpret("PolyGamma[0, x] Erf[x]").unwrap(),
      "Erf[x]*PolyGamma[0, x]"
    );
    // The order does not depend on how the product was written.
    assert_eq!(
      interpret("PolyGamma[0, x] Gamma[x]").unwrap(),
      "Gamma[x]*PolyGamma[0, x]"
    );
  }

  #[test]
  fn head_comparison_ignores_case() {
    assert_eq!(interpret("Sin[x] f[x]").unwrap(), "f[x]*Sin[x]");
    assert_eq!(interpret("Zeta[x] f[x]").unwrap(), "f[x]*Zeta[x]");
    assert_eq!(interpret("Zeta[x] aa[x]").unwrap(), "aa[x]*Zeta[x]");
    assert_eq!(interpret("Sin[x] G[x]").unwrap(), "G[x]*Sin[x]");
    assert_eq!(interpret("g[x] Sin[x]").unwrap(), "g[x]*Sin[x]");
  }

  #[test]
  fn the_established_orders_are_unchanged() {
    assert_eq!(interpret("Sin[x] Cos[x]").unwrap(), "Cos[x]*Sin[x]");
    assert_eq!(interpret("Gamma[x] Sin[x]").unwrap(), "Gamma[x]*Sin[x]");
    assert_eq!(
      interpret("BesselJ[0, x] Gamma[x]").unwrap(),
      "BesselJ[0, x]*Gamma[x]"
    );
    assert_eq!(interpret("f[x] g[x, y]").unwrap(), "f[x]*g[x, y]");
    // Same head: the arguments decide.
    assert_eq!(interpret("h[1, 2] h[1]").unwrap(), "h[1]*h[1, 2]");
    assert_eq!(interpret("Gamma[x] Gamma[y]").unwrap(), "Gamma[x]*Gamma[y]");
    // A symbol still comes before a function call.
    assert_eq!(interpret("Sin[x] x").unwrap(), "x*Sin[x]");
    // Derivative is stored flat but stands for a compound head, which orders
    // after a symbol-headed call.
    assert_eq!(
      interpret("g[w] Derivative[1][f][0]").unwrap(),
      "g[w]*Derivative[1][f][0]"
    );
  }

  #[test]
  fn the_gamma_derivative_reads_in_order() {
    assert_eq!(
      interpret("D[Gamma[x], x]").unwrap(),
      "Gamma[x]*PolyGamma[0, x]"
    );
  }
}

mod negative_base_rational_powers {
  use super::*;

  // A negative base with a rational exponent splits the sign off as
  // (-1)^(p/q) and the equal-exponent radical merge folds it back in, so
  // only the part that cannot be extracted keeps the sign.
  #[test]
  fn sign_merges_back_into_the_radicand() {
    assert_eq!(interpret("(-2)^(1/3)").unwrap(), "(-2)^(1/3)");
    assert_eq!(interpret("(-2)^(2/3)").unwrap(), "(-2)^(2/3)");
    assert_eq!(interpret("(-2)^(1/4)").unwrap(), "(-2)^(1/4)");
    assert_eq!(interpret("(-2)^(1/6)").unwrap(), "(-2)^(1/6)");
    assert_eq!(interpret("(-2)^(5/3)").unwrap(), "-2*(-2)^(2/3)");
  }

  #[test]
  fn exact_positive_part_leaves_the_sign_behind() {
    assert_eq!(interpret("(-8)^(1/3)").unwrap(), "2*(-1)^(1/3)");
    assert_eq!(interpret("(-8)^(2/3)").unwrap(), "4*(-1)^(2/3)");
    assert_eq!(interpret("(-27)^(1/3)").unwrap(), "3*(-1)^(1/3)");
    assert_eq!(interpret("(-32)^(1/5)").unwrap(), "2*(-1)^(1/5)");
    assert_eq!(interpret("(-1/8)^(1/3)").unwrap(), "(-1)^(1/3)/2");
  }

  #[test]
  fn partial_extraction_attaches_the_sign_to_the_leftover_root() {
    assert_eq!(interpret("(-24)^(1/3)").unwrap(), "2*(-3)^(1/3)");
    assert_eq!(interpret("(-12)^(1/3)").unwrap(), "(-3)^(1/3)*2^(2/3)");
  }

  #[test]
  fn half_integer_exponents_collapse_to_i() {
    assert_eq!(interpret("(-1)^(3/2)").unwrap(), "-I");
    assert_eq!(interpret("(-1)^(5/2)").unwrap(), "I");
    assert_eq!(interpret("(-2)^(1/2)").unwrap(), "I*Sqrt[2]");
    assert_eq!(interpret("(-2)^(3/2)").unwrap(), "(-2*I)*Sqrt[2]");
    assert_eq!(interpret("(-4)^(3/2)").unwrap(), "-8*I");
  }

  #[test]
  fn negative_exponents_keep_the_exact_form() {
    assert_eq!(interpret("(-2)^(-1/3)").unwrap(), "-((-1)^(2/3)/2^(1/3))");
  }

  // b^r b^s = b^(r + s) holds for a fixed base whatever its sign.
  #[test]
  fn same_base_exponents_add() {
    assert_eq!(interpret("(-1)^(1/3)*(-1)^(1/3)").unwrap(), "(-1)^(2/3)");
    assert_eq!(interpret("(-1)^(1/3)*(-1)^(2/3)").unwrap(), "-1");
    assert_eq!(interpret("(-1)^(2/3)*(-1)^(2/3)").unwrap(), "-(-1)^(1/3)");
    assert_eq!(interpret("(-1)^(1/5)*(-1)^(1/5)").unwrap(), "(-1)^(2/5)");
    assert_eq!(interpret("2^(1/3)*2^(1/2)").unwrap(), "2^(5/6)");
  }

  // Different bases merge under a shared exponent only while the principal
  // values still line up, which allows at most one negative base.
  #[test]
  fn shared_exponent_merges_at_most_one_negative_base() {
    assert_eq!(interpret("(-1)^(1/3)*2^(1/3)").unwrap(), "(-2)^(1/3)");
    assert_eq!(interpret("2^(1/3)*(-1)^(1/3)").unwrap(), "(-2)^(1/3)");
    assert_eq!(interpret("(-1)^(1/3)*3^(1/3)").unwrap(), "(-3)^(1/3)");
    assert_eq!(
      interpret("(-2)^(1/3)*(-1)^(1/3)").unwrap(),
      "(-2)^(1/3)*(-1)^(1/3)"
    );
    assert_eq!(
      interpret("(-1)^(2/3)*2^(1/3)").unwrap(),
      "(-1)^(2/3)*2^(1/3)"
    );
  }

  // I is (-1)^(1/2) when it meets another power of -1, but I I^n stays a
  // power of I.
  #[test]
  fn imaginary_unit_folds_into_powers_of_minus_one() {
    assert_eq!(interpret("I*(-1)^(1/4)").unwrap(), "(-1)^(3/4)");
    assert_eq!(interpret("-I*(-1)^(1/4)").unwrap(), "-(-1)^(3/4)");
    assert_eq!(interpret("I*(-1)^(1/3)").unwrap(), "(-1)^(5/6)");
    assert_eq!(interpret("I*Sqrt[2]").unwrap(), "I*Sqrt[2]");
    assert_eq!(interpret("I*I^n").unwrap(), "I^(1 + n)");
    assert_eq!(interpret("I^n*I^m").unwrap(), "I^(m + n)");
  }

  // An imaginary coefficient orders like the number it is, between the
  // negative and the positive real coefficients.
  #[test]
  fn imaginary_coefficients_sort_like_numbers() {
    assert_eq!(
      interpret("Sort[{-x, -I*x, I*x, x}]").unwrap(),
      "{-x, -I*x, I*x, x}"
    );
    assert_eq!(
      interpret("Sort[{-2^(1/4), I*2^(1/4), 2^(1/4), -I*2^(1/4)}]").unwrap(),
      "{-2^(1/4), -I*2^(1/4), I*2^(1/4), 2^(1/4)}"
    );
    assert_eq!(interpret("Sort[{-1, -I, I, 1}]").unwrap(), "{-1, -I, I, 1}");
  }

  // Radicals of integer bases order by base and then by exponent, which
  // decides the factor order when one of the bases is negative.
  #[test]
  fn signed_radicals_order_by_base() {
    assert_eq!(
      interpret("Sort[{(-1)^(2/3), (-2)^(1/3)}]").unwrap(),
      "{(-2)^(1/3), (-1)^(2/3)}"
    );
    assert_eq!(
      interpret("(-2)^(1/3)*(-1)^(2/3)").unwrap(),
      "(-2)^(1/3)*(-1)^(2/3)"
    );
  }
}

mod unary_minus_binds_looser_than_power {
  use super::*;

  #[test]
  fn a_spaced_caret_still_binds_tighter_than_the_sign() {
    clear_state();
    // `-2 ^ 2` is -(2^2). Woxi got this right without spaces but read the
    // spaced form as (-2)^2, which only shows up for even exponents.
    assert_eq!(interpret("-2 ^ 2").unwrap(), "-4");
    assert_eq!(interpret("-2^2").unwrap(), "-4");
    assert_eq!(interpret("- 2 ^ 2").unwrap(), "-4");
    assert_eq!(interpret("-2 ^ 2 + 1").unwrap(), "-3");
    assert_eq!(interpret("3 * -2 ^ 2").unwrap(), "-12");
    assert_eq!(interpret("-2 ^ -2").unwrap(), "-1/4");
    // An odd exponent hides the bug, since (-2)^3 and -(2^3) agree.
    assert_eq!(interpret("-2 ^ 3").unwrap(), "-8");
    // A real base went complex under the wrong reading.
    assert_eq!(interpret("-4 ^ 0.5").unwrap(), "-2.");
    assert_eq!(interpret("-2.5 ^ 2").unwrap(), "-6.25");
  }

  #[test]
  fn explicit_grouping_and_ordinary_arithmetic_are_unchanged() {
    clear_state();
    assert_eq!(interpret("(-2) ^ 2").unwrap(), "4");
    assert_eq!(interpret("-(2 ^ 2)").unwrap(), "-4");
    assert_eq!(interpret("a - 2 ^ 2").unwrap(), "-4 + a");
    assert_eq!(interpret("2 - 3 ^ 2").unwrap(), "-7");
    assert_eq!(interpret("1 - 2").unwrap(), "-1");
    assert_eq!(interpret("{1, -2}").unwrap(), "{1, -2}");
    assert_eq!(interpret("-x ^ 2").unwrap(), "-x^2");
    clear_state();
    assert_eq!(interpret("n = 5; n - 1").unwrap(), "4");
  }
}

mod equal_needs_comparable_operands {
  use super::*;

  #[test]
  fn a_boolean_is_not_comparable_with_anything_else() {
    clear_state();
    // These used to answer False, which is wrong: nothing is known about
    // whether 1 equals True, so the comparison has no value.
    assert_eq!(interpret("1 == True").unwrap(), "1 == True");
    assert_eq!(interpret("1 == False").unwrap(), "1 == False");
    assert_eq!(interpret("0 == False").unwrap(), "0 == False");
    assert_eq!(interpret("True == 1").unwrap(), "True == 1");
    assert_eq!(interpret("True == 1.").unwrap(), "True == 1.");
    assert_eq!(interpret(r#"True == "a""#).unwrap(), "True == a");
    assert_eq!(interpret("True == {1}").unwrap(), "True == {1}");
    assert_eq!(interpret("1 != True").unwrap(), "1 != True");
  }

  #[test]
  fn null_is_its_own_kind_too() {
    clear_state();
    assert_eq!(interpret("1 == Null").unwrap(), "1 == Null");
    assert_eq!(interpret("Null == 1.5").unwrap(), "Null == 1.5");
    assert_eq!(interpret(r#""a" == Null"#).unwrap(), "a == Null");
    assert_eq!(interpret("Null != 1").unwrap(), "Null != 1");
    // Booleans and Null are separate kinds, so they do not compare either.
    assert_eq!(interpret("True == Null").unwrap(), "True == Null");
    assert_eq!(interpret("False == Null").unwrap(), "False == Null");
  }

  #[test]
  fn comparisons_within_one_kind_still_resolve() {
    clear_state();
    assert_eq!(interpret("True == True").unwrap(), "True");
    assert_eq!(interpret("True == False").unwrap(), "False");
    assert_eq!(interpret("True != False").unwrap(), "True");
    assert_eq!(interpret("Null == Null").unwrap(), "True");
    // Numbers, strings and symbols are unaffected.
    assert_eq!(interpret("1 == 1").unwrap(), "True");
    assert_eq!(interpret("1 == 2").unwrap(), "False");
    assert_eq!(interpret(r#""a" == 1"#).unwrap(), "False");
    assert_eq!(interpret("1 == Infinity").unwrap(), "False");
    assert_eq!(interpret("1 == a").unwrap(), "1 == a");
  }

  #[test]
  fn a_chain_keeps_only_the_undecidable_remainder() {
    clear_state();
    // `2 > 1` holds, so only the part that cannot be decided comes back.
    assert_eq!(interpret("2 > 1 == True").unwrap(), "1 == True");
    assert_eq!(interpret("1 < 2 == True").unwrap(), "2 == True");
    // A segment that fails still short-circuits the whole chain.
    assert_eq!(interpret("2 > 3 == True").unwrap(), "False");
    assert_eq!(interpret("3 > 2 > 1").unwrap(), "True");
  }
}

/// `Equal`/`Unequal` can decide a structural shape mismatch — different
/// list lengths, or a `List` lined up against a `Rule` — without knowing
/// what any free symbol nested inside is bound to. `Which[sol == {{}} ||
/// sol == {}, …]` from the "A Geometrical Theorem of Leibniz" Demonstration
/// relies on this: `sol` is a `Module`-local `NSolve` result like
/// `{{x$1 -> -0.36}}`, and comparing it against `{{}}`/`{}` must resolve to
/// `False` even though `x$1` is never bound, so `Which` can pick a branch.
mod equal_leaves_list_against_non_list_undecided {
  use super::*;

  // A list against a number, string or another shape, and any rule that is
  // not identical, cannot be decided: wolframscript leaves them unevaluated
  // rather than calling them False (or True for `!=`)
  #[test]
  fn list_against_a_non_list() {
    clear_state();
    assert_eq!(
      interpret(r#"{{1, 2} == 0, 0 == {1, 2}, {} == 0, {1, 2} == "s", {1} == {{1}}, {{1, 2}} == {0}}"#)
        .unwrap(),
      "{{1, 2} == 0, 0 == {1, 2}, {} == 0, {1, 2} == s, {1} == {{1}}, {{1, 2}} == {0}}"
    );
    assert_eq!(
      interpret(
        "{{1, 2} != 0, {1} != {{1}}, Equal[{1}, 1, 1], Unequal[{1}, 2, 3]}"
      )
      .unwrap(),
      "{{1, 2} != 0, {1} != {{1}}, {1} == 1 == 1, {1} != 2 != 3}"
    );
  }

  #[test]
  fn a_definite_element_difference_still_decides() {
    clear_state();
    assert_eq!(
      interpret("{{{1, 2}, 3} == {0, 4}, {{1, 2}, 3} != {0, 4}, {1, 2} == {{1, 2}}, {1 -> 2, 3} == {1 -> 2, 4}}")
        .unwrap(),
      "{False, True, False, False}"
    );
  }

  #[test]
  fn rules_are_not_compared_part_by_part() {
    clear_state();
    assert_eq!(
      interpret("{(1 -> 1) == (1 -> 2), (1 -> 1) == 0, {x -> 1} == {x -> 2}, (1 :> 2) == (1 :> 2), (1 -> 1) != (1 -> 2)}")
        .unwrap(),
      "{(1 -> 1) == (1 -> 2), (1 -> 1) == 0, {x -> 1} == {x -> 2}, True, (1 -> 1) != (1 -> 2)}"
    );
  }

  #[test]
  fn position_with_an_unequal_test_skips_sublists() {
    // PricingABermudanOptionWithTheLongstaffSchwartzAlgorithm
    clear_state();
    assert_eq!(
      interpret("Position[{{0, 1.2}, {3, 0}}, x_ /; x != 0]").unwrap(),
      "{{1, 2}, {2, 1}}"
    );
  }
}

mod equal_decides_structural_shape_mismatches {
  use super::*;

  #[test]
  fn a_list_of_rules_never_equals_a_list_of_empty_lists() {
    clear_state();
    assert_eq!(interpret("{{x -> 1}} == {{}}").unwrap(), "False");
    assert_eq!(interpret("{{x -> 1}} != {{}}").unwrap(), "True");
    assert_eq!(
      interpret("sol = {{x -> -0.36}}; sol == {}").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("sol = {{x -> -0.36}}; sol == {{}} || sol == {}").unwrap(),
      "False"
    );
  }

  #[test]
  fn different_list_lengths_never_equal_however_deeply_nested() {
    clear_state();
    assert_eq!(interpret("{1, 2} == {1, 2, 3}").unwrap(), "False");
    assert_eq!(interpret("{x, {}} == {x, {1}}").unwrap(), "False");
    assert_eq!(interpret("{x, {}} != {x, {1}}").unwrap(), "True");
  }

  #[test]
  fn a_which_branch_selects_once_the_guard_resolves() {
    clear_state();
    assert_eq!(
      interpret(
        "sol = {{x -> -0.36}}; \
         Which[sol == {{}} || sol == {}, \"empty\", True, \"full\"]"
      )
      .unwrap(),
      "full"
    );
  }

  #[test]
  fn genuinely_undecidable_comparisons_still_stay_symbolic() {
    clear_state();
    // A bare symbol could still be bound to anything, so nothing here is
    // decided structurally.
    assert_eq!(interpret("x == y").unwrap(), "x == y");
    assert_eq!(interpret("{x} == {y}").unwrap(), "{x} == {y}");
    assert_eq!(interpret("f[x] == g[x]").unwrap(), "f[x] == g[x]");
    // `Rule[…]` and the `->` operator are the same expression, not a
    // structural mismatch.
    assert_eq!(interpret("Rule[1, 2] == (1 -> 2)").unwrap(), "True");
    // Solve relies on a scalar-vs-list comparison staying unevaluated so it
    // can thread the scalar across the list itself.
    assert_eq!(
      interpret("Solve[{x^2 - 1} == 0, x]").unwrap(),
      "{{x -> -1}, {x -> 1}}"
    );
  }
}

mod integer_to_a_negative_power_stays_exact {
  use super::*;

  #[test]
  fn the_reciprocal_is_a_rational_however_large() {
    clear_state();
    // Woxi was exact only while the denominator fitted in an i128: 10^-50
    // came back as the machine real 1.*^-50, and 10^-400 underflowed to the
    // integer 0.
    assert_eq!(interpret("Head[10^-10]").unwrap(), "Rational");
    assert_eq!(interpret("Head[10^-50]").unwrap(), "Rational");
    assert_eq!(interpret("Head[10^-400]").unwrap(), "Rational");
    assert_eq!(interpret("Head[2^-400]").unwrap(), "Rational");
    assert_eq!(interpret("2^-10").unwrap(), "1/1024");
    assert_eq!(interpret("(-2)^-10").unwrap(), "1/1024");
    assert_eq!(interpret("3^-30").unwrap(), "1/205891132094649");
    // The exponent path and the division path agree.
    assert_eq!(interpret("10^-50 == 1/10^50").unwrap(), "True");
  }

  #[test]
  fn a_value_below_the_double_range_is_still_positive() {
    clear_state();
    // Comparing through an f64 underflowed to 0.0, so a positive number
    // compared equal to zero.
    assert_eq!(interpret("10^-400 == 0").unwrap(), "False");
    assert_eq!(interpret("10^-400 > 0").unwrap(), "True");
    assert_eq!(interpret("Rational[1, 10^400] == 0").unwrap(), "False");
  }

  #[test]
  fn ordinary_rational_comparisons_are_unaffected() {
    clear_state();
    assert_eq!(interpret("1/3 < 1/2").unwrap(), "True");
    assert_eq!(interpret("1/3 > 1/4").unwrap(), "True");
    assert_eq!(interpret("2/4 == 1/2").unwrap(), "True");
    assert_eq!(interpret("1/2 == 0.5").unwrap(), "True");
    assert_eq!(interpret("1/2 > 1").unwrap(), "False");
  }
}

/// A numeric factor whose numerator is exactly `-1` carries its sign into the
/// sum it multiplies. Any other negative coefficient stays where it is.
mod unit_negative_coefficient_moves_into_the_sum {
  use super::*;

  #[test]
  fn a_unit_negative_rational_negates_the_sum() {
    clear_state();
    assert_eq!(
      interpret("ToString[FullForm[-((1 - 2*x)/3)]]").unwrap(),
      "Times[Rational[1, 3], Plus[-1, Times[2, x]]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[-(1/5)*(1 - 2*x)]]").unwrap(),
      "Times[Rational[1, 5], Plus[-1, Times[2, x]]]"
    );
    // -1 itself leaves nothing behind but the negated sum.
    assert_eq!(
      interpret("ToString[FullForm[-(1 - 2*x)]]").unwrap(),
      "Plus[-1, Times[2, x]]"
    );
  }

  #[test]
  fn any_other_negative_coefficient_stays_put() {
    clear_state();
    assert_eq!(
      interpret("ToString[FullForm[-3*(1 - 2*x)]]").unwrap(),
      "Times[-3, Plus[1, Times[-2, x]]]"
    );
    assert_eq!(
      interpret("ToString[FullForm[-(3/5)*(1 - 2*x)]]").unwrap(),
      "Times[Rational[-3, 5], Plus[1, Times[-2, x]]]"
    );
    // A sum inside a Power is not a factor of the product, so the
    // coefficient of a normal distribution's PDF keeps its sign.
    assert_eq!(
      interpret("ToString[FullForm[-(1/2)*(a + b)^2*c]]").unwrap(),
      "Times[Rational[-1, 2], Power[Plus[a, b], 2], c]"
    );
  }

  // The shape reached `Coefficient` and came back 0, which is how a
  // rule-based integration lost whole terms.
  #[test]
  fn the_normalized_shape_keeps_its_coefficients() {
    clear_state();
    assert_eq!(interpret("Coefficient[-((1 - 2*x)/3), x]").unwrap(), "2/3");
    assert_eq!(interpret("-((1 - 2*x)/3)").unwrap(), "(-1 + 2*x)/3");
  }
}

/// Canonical ordering compares two numbers by value, whatever type each is
/// written as — a `Plus` of `Log`s ascends in the argument, not its spelling.
mod plus_orders_numeric_arguments_by_value {
  use super::*;

  #[test]
  fn logs_of_rationals_and_integers_interleave() {
    clear_state();
    assert_eq!(
      interpret("Log[2] + Log[3/2] + Log[5/4]").unwrap(),
      "Log[5/4] + Log[3/2] + Log[2]"
    );
    assert_eq!(interpret("f[2] + f[3/2]").unwrap(), "f[3/2] + f[2]");
    assert_eq!(interpret("Order[f[2], f[3/2]]").unwrap(), "-1");
  }
}

/// `Together` and friends assemble a quotient as a `/` node rather than the
/// canonical `Times[a, Power[b, -1]]`, and a reader that only understands the
/// canonical spelling reported the whole polynomial as zero.
mod coefficient_reads_a_quotient_node {
  use super::*;

  #[test]
  fn coefficient_of_a_together_result_is_not_zero() {
    clear_state();
    assert_eq!(
      interpret("w = -((1 - 2*x)/Sqrt[3]); Coefficient[Together[w], x, 1]")
        .unwrap(),
      "2/Sqrt[3]"
    );
    clear_state();
    assert_eq!(
      interpret("Coefficient[Together[-((1 - 2*x)/3)], x, 0]").unwrap(),
      "-1/3"
    );
    clear_state();
    assert_eq!(
      interpret("Coefficient[Identity[Together[-((1 - 2*x)/3)]], x, 1]")
        .unwrap(),
      "2/3"
    );
  }
}

/// Merging like bases inside an n-ary `Times` can hand back a product:
/// `(2 Pi)^(-1/2) (2 Pi)^(-1/2)` merges to `(2 Pi)^-1`, which distributes
/// into `1/2 · Pi^-1`. Those new factors have bases the grouping has already
/// seen, so it has to run again — otherwise a third factor sharing one of
/// them is left unmerged and the product stays unreduced.
///
/// Only the flat `Times[…]` spelling reached this: `a*b*c` parses as nested
/// binary products and so folds pairwise, which re-enters the grouping for
/// free. `Convolve` of two normal PDFs builds the flat form, which is how
/// this was found.
mod an_n_ary_times_regroups_after_a_product_base_splits {
  use super::*;

  #[test]
  fn a_third_factor_merges_with_the_split_parts() {
    clear_state();
    assert_eq!(
      interpret("Times[1/Sqrt[2*Pi], 1/Sqrt[2*Pi], Sqrt[Pi]]").unwrap(),
      "1/(2*Sqrt[Pi])"
    );
    // The pairwise spelling always agreed; the two must not drift apart.
    assert_eq!(
      interpret("1/Sqrt[2*Pi]*1/Sqrt[2*Pi]*Sqrt[Pi]").unwrap(),
      "1/(2*Sqrt[Pi])"
    );
  }

  #[test]
  fn the_leftover_base_cancels_completely() {
    clear_state();
    // Left unregrouped this printed the unreduced `Pi/(2*Pi)`.
    assert_eq!(
      interpret(
        "Times[Power[2*Pi, -1/2], Power[2*Pi, -1/2], Power[Pi, 1/2], \
         Power[Pi, 1/2]]"
      )
      .unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("Times[(x*y)^(1/2), (x*y)^(1/2), x]").unwrap(),
      "x^2*y"
    );
  }

  #[test]
  fn a_plain_base_is_not_split_apart() {
    clear_state();
    // `2^(3/2)` comes back as `2 Sqrt[2]`. Splicing that back in would
    // regroup straight into `2^(3/2)` again and never terminate, so only a
    // product base is spliced.
    assert_eq!(
      interpret("Times[Sqrt[2], Sqrt[2], Sqrt[2]]").unwrap(),
      "2*Sqrt[2]"
    );
    assert_eq!(interpret("Times[Sqrt[2], Sqrt[2]]").unwrap(), "2");
  }

  #[test]
  fn convolving_two_normal_pdfs_rationalizes_the_denominator() {
    clear_state();
    // The convolution is the PDF of NormalDistribution[0, Sqrt[2]], whose
    // constant is 1/(2 Sqrt[Pi]) — not the unrationalized Sqrt[Pi]/(2 Pi).
    assert_eq!(
      interpret(
        "Convolve[PDF[NormalDistribution[0, 1], x], \
         PDF[NormalDistribution[0, 1], x], x, y]"
      )
      .unwrap(),
      "1/(2*E^(y^2/4)*Sqrt[Pi])"
    );
    clear_state();
    assert_eq!(
      interpret(
        "Convolve[PDF[NormalDistribution[0, 1], x - 2], \
         PDF[NormalDistribution[0, 1], x - 1], x, y]"
      )
      .unwrap(),
      "1/(2*E^((-3 + y)^2/4)*Sqrt[Pi])"
    );
  }
}

mod sum_non_integer_step {
  use super::*;

  #[test]
  fn real_step() {
    assert_eq!(interpret("Sum[k, {k, 1, 2, 0.5}]").unwrap(), "4.5");
  }

  #[test]
  fn real_bounds_and_step() {
    assert_eq!(interpret("Sum[k, {k, 1.5, 3.5, 0.5}]").unwrap(), "12.5");
  }

  #[test]
  fn rational_step() {
    assert_eq!(interpret("Sum[k^2, {k, 0, 1, 1/4}]").unwrap(), "15/8");
  }

  #[test]
  fn matches_total_of_table() {
    assert_eq!(
      interpret(
        "Sum[Exp[-2 (k - 3)^2], {k, 2, 4, 0.5}] == \
         Total[Table[Exp[-2 (k - 3)^2], {k, 2, 4, 0.5}]]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod plus_machine_complex {
  use super::*;

  #[test]
  fn sums_machine_complex_numbers() {
    assert_eq!(
      interpret("(0.5 + 0.25 I) + (0.25 - 0.75 I)").unwrap(),
      "0.75 - 0.5*I"
    );
  }

  #[test]
  fn complex_square_plus_constant_iteration() {
    // Escape-time iteration of z^2 + c, as used for Mandelbrot sets.
    assert_eq!(
      interpret("Length@NestWhileList[#^2 + 1. &, 0, Abs[#] < 2 &, 1, 100]")
        .unwrap(),
      "3"
    );
    assert_eq!(
      interpret(
        "Length@NestWhileList[#^2 + (0.25 + 0.5 I) &, 0, Abs[#] < 2 &, 1, 30]"
      )
      .unwrap(),
      "31"
    );
  }

  /// Machine-complex arithmetic (the escape-time loop of a Julia set) takes
  /// a direct numeric path; its results must match the symbolic one.
  #[test]
  fn machine_complex_arithmetic_through_a_stored_variable() {
    assert_eq!(
      interpret(
        "z = 0.3 + 0.2 I; ToString[{z^3, 0.001/z^3, z^3 + 0.001/z^3 - I, \
         z z, z - I, z + 2, 3 z, (0.001 + 0. I)/z, z^-2}, InputForm]"
      )
      .unwrap(),
      "{-0.009000000000000005 + 0.046*I, \
       -0.004096495220755578 - 0.020937642239417388*I, \
       -0.013096495220755584 - 0.9749376422394174*I, \
       0.04999999999999999 + 0.12*I, 0.3 - 0.8*I, 2.3 + 0.2*I, \
       0.8999999999999999 + 0.6000000000000001*I, \
       0.0023076923076923075 - 0.0015384615384615387*I, \
       2.9585798816568043 - 7.100591715976332*I}"
    );
    assert_eq!(
      interpret("z = 0.3 + 0.2 I; w = z; {w, Head[w], Re[w], Im[w]}").unwrap(),
      "{0.3 + 0.2*I, Complex, 0.3, 0.2}"
    );
  }

  #[test]
  fn machine_complex_fixed_point_escape_count() {
    assert_eq!(
      interpret(
        "Length[FixedPointList[#^3 + (0.001 + 0. I)/#^3 - I &, 0.3 + 0.2 I, \
         75, SameTest -> (Abs[#] > 2.0 &)]]"
      )
      .unwrap(),
      "5"
    );
    assert_eq!(
      interpret(
        "Length[FixedPointList[#^3 + (0.001 + 0. I)/#^3 - I &, 0.05 + 0.1 I, \
         75, SameTest -> (Abs[#] > 2.0 &)]]"
      )
      .unwrap(),
      "4"
    );
  }
}

mod sum_collects_terms_in_one_plus {
  use super::*;

  #[test]
  fn nested_symbolic_quadratic_form() {
    assert_eq!(
      interpret("Sum[Subscript[a, i] Subscript[a, j], {i, 1, 2}, {j, 1, 2}]")
        .unwrap(),
      "Subscript[a, 1]^2 + 2*Subscript[a, 1]*Subscript[a, 2] + Subscript[a, 2]^2"
    );
  }

  #[test]
  fn large_nested_symbolic_sum_has_all_distinct_terms() {
    assert_eq!(
      interpret(
        "Length[Sum[Sum[Subscript[a, j] Subscript[a, k], {k, 1, 40}], \
         {j, 1, 40}]]"
      )
      .unwrap(),
      "820"
    );
  }

  #[test]
  fn empty_range_is_zero() {
    assert_eq!(interpret("Sum[x^k, {k, 1, 0}]").unwrap(), "0");
  }

  #[test]
  fn sums_vector_valued_terms() {
    assert_eq!(interpret("Sum[{i, 2 i}, {i, 1, 3}]").unwrap(), "{6, 12}");
    assert_eq!(
      interpret("Sum[{i, 2 i}/{1, 2, 3}[[i]], {i, 1, 3}]").unwrap(),
      "{3, 6}"
    );
    assert_eq!(
      interpret("Sum[{a, b} k, {k, {1, 2, 3}}]").unwrap(),
      "{6*a, 6*b}"
    );
  }

  #[test]
  fn plus_of_several_lists_and_scalars() {
    assert_eq!(
      interpret("Plus[{1, 2}, 3, {4, 5}, {6, 7}]").unwrap(),
      "{14, 17}"
    );
  }

  #[test]
  fn sqrt_of_exact_square_bigfloat_terminates() {
    // The generic pow routine never terminated when the root was exact.
    assert_eq!(interpret("Sqrt[4.`3.]").unwrap(), "2.`3.3010299956639813");
    assert_eq!(
      interpret("Sqrt[2.25`3.]").unwrap(),
      "1.5`3.3010299956639813"
    );
    assert_eq!(
      interpret("Sqrt[Abs[2.75`3. - 5]]").unwrap(),
      "1.5`3.213879819945081"
    );
  }

  #[test]
  fn plus_single_list_argument_is_unchanged() {
    assert_eq!(interpret("Plus[{1, 2}]").unwrap(), "{1, 2}");
    assert_eq!(
      interpret("Sum[{a[i], b[i]}, {i, 1}]").unwrap(),
      "{a[1], b[1]}"
    );
    assert_eq!(interpret("Sum[{i, 2 i}, {i, 3, 3}]").unwrap(), "{3, 6}");
  }
}

mod big_exact_complex {
  use super::*;

  #[test]
  fn product_and_power() {
    assert_eq!(
      interpret("(1 + 10^40 I)(1 - 10^40 I)").unwrap(),
      "100000000000000000000000000000000000000000000000000000000000000000000000000000001"
    );
    assert_eq!(
      interpret("(1 + 10^40 I)^2").unwrap(),
      "-99999999999999999999999999999999999999999999999999999999999999999999999999999999 + 20000000000000000000000000000000000000000*I"
    );
    assert_eq!(
      interpret("(1 + 10^40 I)^-1").unwrap(),
      "1/100000000000000000000000000000000000000000000000000000000000000000000000000000001 - (10000000000000000000000000000000000000000*I)/100000000000000000000000000000000000000000000000000000000000000000000000000000001"
    );
    assert_eq!(interpret("(2/3 + I/2)^3").unwrap(), "-11/54 + (13*I)/24");
  }

  #[test]
  fn display_and_structure() {
    assert_eq!(
      interpret("(10^40/7) I").unwrap(),
      "(10000000000000000000000000000000000000000*I)/7"
    );
    assert_eq!(
      interpret("2 - (10^40/3) I").unwrap(),
      "2 - (10000000000000000000000000000000000000000*I)/3"
    );
    // A negative numerator past i128 still prints as a subtraction.
    assert_eq!(
      interpret("ToString[2 - (10^40/3) I, InputForm]").unwrap(),
      "2 - (10000000000000000000000000000000000000000*I)/3"
    );
    assert_eq!(
      interpret("ToString[x - (10^40/3) y, InputForm]").unwrap(),
      "x - (10000000000000000000000000000000000000000*y)/3"
    );
    assert_eq!(
      interpret("ToString[FullForm[(10^40/7) I]]").unwrap(),
      "Complex[0, Rational[10000000000000000000000000000000000000000, 7]]"
    );
    assert_eq!(interpret("Head[2 + (10^40/7) I]").unwrap(), "Complex");
    assert_eq!(interpret("ExactNumberQ[10^40 I + 1]").unwrap(), "True");
  }

  #[test]
  fn abs() {
    assert_eq!(
      interpret("Abs[3 + 10^40 I]").unwrap(),
      "Sqrt[100000000000000000000000000000000000000000000000000000000000000000000000000000009]"
    );
    assert_eq!(
      interpret("Abs[(3*10^40 + 4*10^40 I)/7]").unwrap(),
      "50000000000000000000000000000000000000000/7"
    );
  }

  #[test]
  fn big_rational_coefficients_fold_and_display() {
    assert_eq!(
      interpret("y - (10^40/3) x").unwrap(),
      "(-10000000000000000000000000000000000000000*x)/3 + y"
    );
    assert_eq!(interpret("(10^40/3) (3/10^40) x").unwrap(), "x");
  }
}

mod arccosh_complex {
  use super::*;

  // ArcCosh of a complex machine number on the principal branch
  // Log[z + Sqrt[z + 1] Sqrt[z - 1]] (SpheroidalProtrusionInAUniformElectricField).
  // Rounded because the last digit of libm's results differs per platform.
  #[test]
  fn principal_branch() {
    assert_eq!(
      interpret(
        "Round[10^12 ArcCosh[3.0618621784789726 + 1.5309310892394863*I]]"
      )
      .unwrap(),
      "1911165211674 + 481379937605*I"
    );
    assert_eq!(
      interpret("Round[10^12 ArcCosh[0.5 - 2. I]]").unwrap(),
      "1465715351947 - 1349777691172*I"
    );
    assert_eq!(
      interpret("Round[10^12 ArcCosh[-2. + 0.5 I]]").unwrap(),
      "1361800900858 + 2863838397032*I"
    );
  }

  mod sqrt_gaussian_rational {
    use super::*;

    #[test]
    fn pure_imaginary_with_gaussian_root() {
      assert_eq!(interpret("Sqrt[2 I]").unwrap(), "1 + I");
      assert_eq!(interpret("Sqrt[-2 I]").unwrap(), "1 - I");
      assert_eq!(interpret("Sqrt[18 I]").unwrap(), "3 + 3*I");
    }

    #[test]
    fn gaussian_rational_root() {
      assert_eq!(interpret("Sqrt[(2 I)/9]").unwrap(), "1/3 + I/3");
      assert_eq!(interpret("Sqrt[(3 + 4 I)/4]").unwrap(), "1 + I/2");
    }

    #[test]
    fn no_gaussian_root_stays_symbolic() {
      assert_eq!(interpret("Sqrt[3 I]").unwrap(), "(-1)^(1/4)*Sqrt[3]");
    }
  }

  mod machine_real_arrays {
    use super::*;

    #[test]
    fn elementwise_on_nested_lists() {
      assert_eq!(
        interpret("{{1., 2.}, {3., 4.}} + {{0.5, 0.5}, {0.5, 0.5}}").unwrap(),
        "{{1.5, 2.5}, {3.5, 4.5}}"
      );
      assert_eq!(
        interpret("{{1., 2.}, {3., 4.}} - {{0.5, 0.5}, {0.5, 0.5}}").unwrap(),
        "{{0.5, 1.5}, {2.5, 3.5}}"
      );
      assert_eq!(
        interpret("{{1., 2.}, {3., 4.}} * {{2., 2.}, {2., 2.}}").unwrap(),
        "{{2., 4.}, {6., 8.}}"
      );
      assert_eq!(
        interpret("{{1., 2.}, {3., 4.}} / 2.").unwrap(),
        "{{0.5, 1.}, {1.5, 2.}}"
      );
    }

    #[test]
    fn scalar_broadcast() {
      assert_eq!(interpret("{1., 2.} + 1").unwrap(), "{2., 3.}");
      assert_eq!(interpret("3 * {1., 2.}").unwrap(), "{3., 6.}");
      assert_eq!(interpret("1.5 - {1., 2.}").unwrap(), "{0.5, -0.5}");
    }

    #[test]
    fn exact_elements_stay_exact() {
      assert_eq!(interpret("{1., 2} + {1., 2}").unwrap(), "{2., 4}");
      assert_eq!(interpret("{1, 2} * {3, 4}").unwrap(), "{3, 8}");
      assert_eq!(interpret("{1/2, 0.5} + 1").unwrap(), "{3/2, 1.5}");
    }

    #[test]
    fn mismatched_shapes_are_not_combined() {
      assert_eq!(
        interpret("Quiet[{1., 2.} + {1., 2., 3.}]").unwrap(),
        "{1., 2.} + {1., 2., 3.}"
      );
    }

    #[test]
    fn trig_over_real_arrays_matches_scalars() {
      assert_eq!(
        interpret("Sin[{{0.3, 1.2}, {-2.5, 0.}}] == Map[Sin, {{0.3, 1.2}, {-2.5, 0.}}, {2}]")
          .unwrap(),
        "True"
      );
      assert_eq!(
        interpret("Cos[{0.3, 1.2}] == {Cos[0.3], Cos[1.2]}").unwrap(),
        "True"
      );
      assert_eq!(interpret("Tan[{0., 0.}]").unwrap(), "{0., 0.}");
      assert_eq!(interpret("Sin[{0, 0.}]").unwrap(), "{0, 0.}");
    }

    #[test]
    fn sums_of_three_arrays_and_scalars() {
      assert_eq!(
        interpret("{{1., 2.}, {3., 4.}} - {{0.5, 0.5}, {0.5, 0.5}} - 0.25")
          .unwrap(),
        "{{0.25, 1.25}, {2.25, 3.25}}"
      );
      assert_eq!(
        interpret("{1., 2.} + {0.5, 0.5} + {1., 1.} == {2.5, 3.5}").unwrap(),
        "True"
      );
    }

    #[test]
    fn symbolic_elements_are_left_alone() {
      assert_eq!(interpret("{1., x} + 1.").unwrap(), "{2., 1. + x}");
    }
  }
}

mod log_base_of_zero {
  use super::*;

  #[test]
  fn log_of_zero_in_other_bases_is_negative_infinity() {
    assert_eq!(interpret("Log10[0]").unwrap(), "-Infinity");
    assert_eq!(interpret("Log2[0]").unwrap(), "-Infinity");
    assert_eq!(interpret("Log[2, 0]").unwrap(), "-Infinity");
    assert_eq!(interpret("N[Log10[0], 7]").unwrap(), "-Infinity");
  }

  #[test]
  fn reciprocal_log_times_infinity_keeps_sign() {
    assert_eq!(interpret("Log[3]^(-1) * Infinity").unwrap(), "Infinity");
    assert_eq!(interpret("-Log10[0]").unwrap(), "Infinity");
  }
}

// Deciding the sign of an exact numeric expression whose machine value is
// lost to cancellation takes extra precision, as in Wolfram (up to
// $MaxExtraPrecision = 50 digits).
mod sign_under_cancellation {
  use super::*;

  // A number below machine range keeps its sign and precision: they come
  // from its digits, not from the machine value it underflows to.
  // Overflow[] against numbers stays Overflow[] (Underflow[] for a
  // negative power, 1. for b^Underflow[]): a power tower leaving machine
  // range collapses instead of growing symbolically (Demonstration
  // TheRepeatedPowerFunction's Plot took over a minute).
  #[test]
  fn overflow_algebra() {
    assert_eq!(
      interpret(
        "{1.5^Overflow[], 0.5^Overflow[], Overflow[]^2, Overflow[] + 1, \
         1/Overflow[], Overflow[]^-2, Exp[Overflow[]], 1.5^Underflow[], \
         Underflow[] + 1}"
      )
      .unwrap(),
      "{Overflow[], Overflow[], Overflow[], Overflow[], Underflow[], \
       Underflow[], Overflow[], 1., Underflow[] + 1}"
    );
    assert_eq!(
      interpret("Quiet[Block[{x = 1.5}, Nest[x^#1 &, x, 100]]]").unwrap(),
      "Overflow[]"
    );
  }

  // The reciprocal of an arbitrary-precision zero (what a cancellation of
  // huge numbers leaves, Demonstration PayThePoints) is ComplexInfinity
  // with Power::infy; it stopped the evaluation ("N: format error").
  #[test]
  fn reciprocal_of_arbitrary_precision_zero() {
    assert_eq!(
      interpret("Quiet[{2/0``15, 1.5`20/0``15, 0``15^(-2)}]").unwrap(),
      "{ComplexInfinity, ComplexInfinity, ComplexInfinity}"
    );
  }

  #[test]
  fn tiny_arbitrary_precision_number() {
    assert_eq!(
      interpret(
        "{Sign[N[10^-400, 20]], Sign[-N[10^-400, 20]], \
         Precision[N[10^-400, 16]], N[10^-400, 20] > 0, Precision[0.`20]}"
      )
      .unwrap(),
      "{1, -1, 16., True, MachinePrecision}"
    );
  }

  #[test]
  fn sign_abs_positive_use_extra_precision() {
    assert_eq!(
      interpret("Sign[Sqrt[2] + Sqrt[3] - Sqrt[5 + 2 Sqrt[6]] - 10^-30]")
        .unwrap(),
      "-1"
    );
    assert_eq!(
      interpret("Abs[Sqrt[2] + Sqrt[3] - Sqrt[5 + 2 Sqrt[6]] - 10^-30]")
        .unwrap(),
      "1/1000000000000000000000000000000 - Sqrt[2] - Sqrt[3] + Sqrt[5 + 2*Sqrt[6]]"
    );
    assert_eq!(
      interpret("Positive[Pi - 314159265358979323846/10^20]").unwrap(),
      "True"
    );
    // A continued-fraction convergent agreeing with Log[87/5, 21/5] to 16
    // digits (Demonstration ApproximatingTheLogarithmOfAnyBase…).
    assert_eq!(
      interpret(
        "c = 4456315661/8870092800; l = Log[87/5, 21/5]; \
         {Sign[1 - c/l], N[Log[10, Abs[1 - c/l]], 10]}"
      )
      .unwrap(),
      "{-1, -16.0880367830905095532`10.}"
    );
  }

  // Indistinguishable from 0 within the extra precision: unevaluated.
  #[test]
  fn undecidable_sign_stays_unevaluated() {
    assert_eq!(
      interpret(
        "{Sign[Sqrt[2] + Sqrt[3] - Sqrt[5 + 2 Sqrt[6]]], \
          Positive[Sqrt[2] + Sqrt[3] - Sqrt[5 + 2 Sqrt[6]]]}"
      )
      .unwrap(),
      "{Sign[Sqrt[2] + Sqrt[3] - Sqrt[5 + 2*Sqrt[6]]], \
       Positive[Sqrt[2] + Sqrt[3] - Sqrt[5 + 2*Sqrt[6]]]}"
    );
  }

  #[test]
  fn exact_zero_and_plain_values() {
    assert_eq!(
      interpret("{Sign[0], Sign[-3/7 + Sqrt[2]], Abs[Sqrt[2] - 3]}").unwrap(),
      "{0, 1, 3 - Sqrt[2]}"
    );
  }
}

// Arbitrary-precision values off a real function's domain are complex.
mod arbitrary_precision_complex_values {
  use super::*;

  #[test]
  fn negative_base_powers() {
    assert_eq!(
      interpret("(-2.5`20)^(1/2)").unwrap(),
      "1.58113883008418966599944677221635926686`20.30102999566398*I"
    );
    assert_eq!(
      interpret("Sqrt[-2.5`20]").unwrap(),
      "1.58113883008418966599944677221635926686`20.30102999566398*I"
    );
    assert_eq!(
      interpret("(-2.5`20)^(-1/2)").unwrap(),
      "-0.63245553203367586639977870888654370674`20.30102999566398*I"
    );
    assert_eq!(
      interpret("(-2.5`20)^(3/2)").unwrap(),
      "-3.95284707521047416499861693054089816715`19.82390874094432*I"
    );
    assert_eq!(
      interpret("Round[10^12 ReIm[(-2.5`20)^(1/3)]]").unwrap(),
      "{678604404149, 1175377306226}"
    );
  }

  #[test]
  fn log_of_negative_values() {
    assert_eq!(
      interpret("z = Log[-2.5`20]; {Round[10^15 Re[z]], Im[z] == N[Pi, 20]}")
        .unwrap(),
      "{916290731874155, True}"
    );
    // A negative sum whose value N only reaches after cancellation.
    assert_eq!(
      interpret(
        "z = N[Log[1 - (4456315661/8870092800)/Log[87/5, 21/5]], 10]; \
         Round[10^6 ReIm[z]]"
      )
      .unwrap(),
      "{-37044074, 3141593}"
    );
  }

  // Principal values beyond the real domain, through Log and Sqrt.
  #[test]
  fn inverse_trig_off_the_real_domain() {
    assert_eq!(
      interpret("Round[10^15 ReIm[N[{ArcSin[3], ArcSin[-3], ArcCos[3], ArcCosh[1/2]}, 20]]]")
        .unwrap(),
      "{{1570796326794897, -1762747174039086}, {-1570796326794897, 1762747174039086}, {0, 1762747174039086}, {0, 1047197551196598}}"
    );
    // An exactly imaginary result has no rounding-noise real part.
    assert_eq!(
      interpret("{Head[N[ArcCosh[1/2], 20]], Re[N[ArcCosh[1/2], 20]]}")
        .unwrap(),
      "{Complex, 0}"
    );
  }

  // `n`p` with a nonzero integer n is a real of precision p.
  #[test]
  fn integer_precision_literals() {
    assert_eq!(
      interpret("{Head[3`20], Head[0`2], 3`20, -1`20, 1`20*^3}").unwrap(),
      "{Real, Integer, 3.`20., -1.`20., 1000.`20.}"
    );
  }
}

// Random array generators accept whole-valued real dimensions, as in
// Wolfram (`n = 50.; RandomReal[1, {n, n}]` in Demonstration
// KolkataPaiseRestaurantKPRProblem); a fractional one is still rejected.
mod random_real_dimensions {
  use super::*;

  #[test]
  fn whole_valued_real_dimensions() {
    assert_eq!(
      interpret(
        "Dimensions /@ {RandomReal[1, {5., 4.}], RandomInteger[5, {2., 2}], \
          RandomVariate[NormalDistribution[], 3.], RandomChoice[{a, b}, 3.], \
          RandomSample[Range[5], 3.], RandomComplex[1, 3.], RandomPoint[Disk[], 3.]}"
      )
      .unwrap(),
      "{{5, 4}, {2, 2}, {3}, {3}, {3}, {3}, {3, 2}}"
    );
    assert_eq!(
      interpret("Quiet[Head[RandomReal[1, 2.5]]]").unwrap(),
      "RandomReal"
    );
  }
}

// Sign, Abs, Floor, Ceiling and Round of a machine-real array are applied
// element by element directly.
mod machine_real_elementwise {
  use super::*;

  #[test]
  fn exact_elementwise_functions() {
    assert_eq!(
      interpret(
        "{Sign[{-2., 0., 3.5, {-0., 1.}}], Abs[{-2.5, 3.}], Floor[{-2.5, 2.5}], \
          Ceiling[{-2.5, 2.5}], Round[{-2.5, 2.5, 3.5, 0.5, -0.5}], Round[{1.*^20}], \
          Sign[{1., x}]}"
      )
      .unwrap(),
      "{{-1, 0, 1, {0, 1}}, {2.5, 3.}, {-3, 2}, {-2, 3}, {-2, 2, 4, 0, 0}, \
       {100000000000000000000}, {1, Sign[x]}}"
    );
  }
}

// Exact coefficients past i128 times a radical: like terms combine, and the
// coefficient is merged into the radical without factoring its square
// (Demonstration FlowsnakeQFunction memoizes a 500-step recurrence over
// Sqrt[3]).
mod big_rational_radical_coefficients {
  use super::*;

  #[test]
  fn long_exact_recurrence_over_a_radical() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "im[1] = -Sqrt[3]/14; im[2] = -5 Sqrt[3]/98; \
         im[n_] := (im[n] = 5/7 im[n - 1] - 1/7 im[n - 2]); im /@ Range[500]; \
         {LeafCount[im[500]], im[48]}"
      )
      .unwrap(),
      "{9, (32555117278250218080*Sqrt[3])/36703368217294125441230211032033660188801}"
    );
    assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
  }

  #[test]
  fn coefficient_merges_into_radical() {
    assert_eq!(
      interpret(
        "{30*Sqrt[23/15], 2/Sqrt[30], 6*Sqrt[5/3], (1/3)*Sqrt[15/11], (2/5)/Sqrt[14], \
          (13/35)*Sqrt[35/6], 12 Sqrt[2/9], (10/3) Sqrt[3/8], 3^20/2^70 Sqrt[6/35]}"
      )
      .unwrap(),
      "{2*Sqrt[345], Sqrt[2/15], 2*Sqrt[15], Sqrt[5/33], Sqrt[2/7]/5, 13/Sqrt[210], \
       4*Sqrt[2], 5/Sqrt[6], (3486784401*Sqrt[3/70])/590295810358705651712}"
    );
  }
}

// The complex-number test rules out anything not shaped like a small
// arithmetic tree before scanning it, and still recognizes every complex
// number spelling.
mod complex_number_shape {
  use super::*;

  #[test]
  fn heads_of_complex_and_other_sums() {
    assert_eq!(
      interpret(
        "Head /@ {2 + 3 I, 1.5 + 2. I, (1 + I)/2, 2.5 I, x + I, h[{1. + I}], {2 + 3 I}}"
      )
      .unwrap(),
      "{Complex, Complex, Complex, Complex, Plus, h, List}"
    );
  }
}

mod exact_base_bigfloat_exponent {
  use super::*;

  // An exact base under an arbitrary-precision exponent is a number whose
  // precision drops by Log10[|y Log[x]|] (plus |y| for an irrational base,
  // numericized at the exponent's precision).
  #[test]
  fn evaluates_with_tracked_precision() {
    assert_eq!(
      interpret("10^0.5`20").unwrap(),
      "3.16227766016837933199889354443271853372`19.938814306964517"
    );
    assert_eq!(
      interpret("10^-0.5`20").unwrap(),
      "0.31622776601683793319988935444327185337`19.938814306964517"
    );
    assert_eq!(
      interpret("Round[Precision[Sqrt[2]^1.5`20], 0.0001]").unwrap(),
      "19.6947"
    );
    assert_eq!(interpret("RealDigits[10^0.5`20][[2]]").unwrap(), "1");
  }

  mod infinite_sum_with_step {
    use super::*;

    #[test]
    fn unit_step_matches_plain_infinite_sum() {
      assert_eq!(
        interpret("Sum[x^n/n!, {n, 1, Infinity, 1}]").unwrap(),
        "-1 + E^x"
      );
      assert_eq!(
        interpret("Sum[1/n^2, {n, 1, Infinity, 1}]").unwrap(),
        "Pi^2/6"
      );
    }

    #[test]
    fn step_two_reindexes() {
      assert_eq!(
        interpret("Sum[x^n/n!, {n, 0, Infinity, 2}]").unwrap(),
        "Cosh[x]"
      );
      assert_eq!(
        interpret("Sum[x^n/n!, {n, 1, Infinity, 2}]").unwrap(),
        "Sinh[x]"
      );
    }

    #[test]
    fn step_dividing_the_lower_bound_reads_as_series_in_step_multiples() {
      assert_eq!(
        interpret("Sum[x^n/n, {n, 2, Infinity, 2}]").unwrap(),
        "-1/2*Log[1 - x^2]"
      );
    }

    #[test]
    fn unsolvable_stays_unevaluated_without_range_message() {
      assert_eq!(
        interpret("Sum[f[n], {n, 2, Infinity, 2}]").unwrap(),
        "Sum[f[n], {n, 2, Infinity, 2}]"
      );
    }

    #[test]
    fn user_defined_term_function_in_infinite_sum() {
      assert_eq!(
        interpret("c[2, n_] := 1/n!; Sum[c[2, n] x^n, {n, 1, Infinity}]")
          .unwrap(),
        "-1 + E^x"
      );
      assert_eq!(
        interpret(
          "c[2, n_] := 1/n!; Normal[Series[Sum[c[2, n] xx^n, {n, 1, Infinity, 2}], {xx, 0, 5}]]"
        )
        .unwrap(),
        "xx + xx^3/6 + xx^5/120"
      );
    }

    #[test]
    fn geometric_series_over_odd_indices() {
      assert_eq!(
        interpret("Sum[x^n, {n, 1, Infinity, 2}]").unwrap(),
        "x/(1 - x^2)"
      );
      assert_eq!(
        interpret("Sum[(I x)^n, {n, 1, Infinity, 2}]").unwrap(),
        "(I*x)/(1 + x^2)"
      );
      assert_eq!(
        interpret("Sum[x^(2 n + 1), {n, 0, Infinity}]").unwrap(),
        "x/(1 - x^2)"
      );
    }

    #[test]
    fn logarithmic_series_over_odd_indices_is_arctanh() {
      assert_eq!(
        interpret("Sum[x^n/n, {n, 1, Infinity, 2}]").unwrap(),
        "ArcTanh[x]"
      );
      assert_eq!(
        interpret("Sum[(I x)^n/n, {n, 1, Infinity, 2}]").unwrap(),
        "I*ArcTan[x]"
      );
    }

    #[test]
    fn arithmetico_geometric_series_with_step() {
      assert_eq!(
        interpret("Sum[n x^n, {n, 1, Infinity, 2}]").unwrap(),
        "(x*(1 + x^2))/(-1 + x^2)^2"
      );
      assert_eq!(
        interpret("Sum[n x^n, {n, 2, Infinity, 2}]").unwrap(),
        "(2*x^2)/(-1 + x^2)^2"
      );
    }

    #[test]
    fn bessel_series_sections() {
      assert_eq!(
        interpret("Sum[x^n/n!^2, {n, 0, Infinity, 2}]").unwrap(),
        "(BesselI[0, 2*Sqrt[x]] + BesselJ[0, 2*Sqrt[x]])/2"
      );
      assert_eq!(
        interpret("Sum[x^n/n!^2, {n, 1, Infinity, 2}]").unwrap(),
        "(BesselI[0, 2*Sqrt[x]] - BesselJ[0, 2*Sqrt[x]])/2"
      );
    }

    #[test]
    fn rational_times_geometric_over_even_or_odd_indices() {
      assert_eq!(
        interpret("Sum[x^n/(n (n + 1)), {n, 2, Infinity, 2}]").unwrap(),
        "(2*x - 2*ArcTanh[x] - x*Log[1 - x^2])/(2*x)"
      );
      assert_eq!(
        interpret("Sum[x^n/(n (n + 1)), {n, 1, Infinity, 2}]").unwrap(),
        "(2*x*ArcTanh[x] + Log[1 - x^2])/(2*x)"
      );
    }
  }

  mod infinite_power_series {
    use super::*;

    #[test]
    fn reciprocal_squared_factorial_is_bessel() {
      assert_eq!(
        interpret("Sum[x^n/n!^2, {n, 0, Infinity}]").unwrap(),
        "BesselI[0, 2*Sqrt[x]]"
      );
      assert_eq!(
        interpret("Sum[x^n/n!^2, {n, 1, Infinity}]").unwrap(),
        "-1 + BesselI[0, 2*Sqrt[x]]"
      );
      assert_eq!(
        interpret("Sum[(-x)^n/n!^2, {n, 0, Infinity}]").unwrap(),
        "BesselJ[0, 2*Sqrt[x]]"
      );
      assert_eq!(
        interpret("Sum[(I x)^n/n!^2, {n, 0, Infinity}]").unwrap(),
        "BesselI[0, 2*(-1)^(1/4)*Sqrt[x]]"
      );
      assert_eq!(
        interpret("Sum[(-I x)^n/n!^2, {n, 0, Infinity}]").unwrap(),
        "BesselJ[0, 2*(-1)^(1/4)*Sqrt[x]]"
      );
      assert_eq!(
        interpret("Sum[(2 x)^n/n!^2, {n, 0, Infinity}]").unwrap(),
        "BesselI[0, 2*Sqrt[2]*Sqrt[x]]"
      );
      assert_eq!(
        interpret("Sum[a x^n/n!^2, {n, 0, Infinity}]").unwrap(),
        "a*BesselI[0, 2*Sqrt[x]]"
      );
    }

    #[test]
    fn rational_times_geometric_by_partial_fractions() {
      assert_eq!(
        interpret("Sum[x^n/(n (n + 1)), {n, 1, Infinity}]").unwrap(),
        "(x + Log[1 - x] - x*Log[1 - x])/x"
      );
      assert_eq!(
        interpret("Sum[x^n/(n (n + 2)), {n, 1, Infinity}]").unwrap(),
        "(2*x + x^2 + 2*Log[1 - x] - 2*x^2*Log[1 - x])/(4*x^2)"
      );
      assert_eq!(
        interpret("Sum[x^n/(n + 1), {n, 0, Infinity}]").unwrap(),
        "-(Log[1 - x]/x)"
      );
    }

    #[test]
    fn bilateral_sum_is_not_the_sum_from_one() {
      assert_eq!(
        interpret("Sum[2^k 3^(m - k), {k, -Infinity, Infinity}]").unwrap(),
        "Sum[2^k*3^(-k + m), {k, -Infinity, Infinity}]"
      );
    }

    #[test]
    fn several_geometric_factors_combine() {
      assert_eq!(
        interpret("Sum[2^n x^n, {n, 0, Infinity}]").unwrap(),
        "(1 - 2*x)^(-1)"
      );
    }
  }
}

mod machine_real_over_exact {
  use super::*;

  #[test]
  fn slash_multiplies_by_the_rounded_reciprocal() {
    // `x/10` is `Times[x, 1/10]`: 7. * 0.1, one ULP above 0.7.
    assert_eq!(
      interpret("x = 7.; z = 10; ToString[InputForm[{x/z, 7./10}]]").unwrap(),
      "{0.7000000000000001, 0.7000000000000001}"
    );
    assert_eq!(
      interpret("d = 0.4330127018922194; ToString[InputForm[{2 d/49, d/49}]]")
        .unwrap(),
      "{0.017673987832335484, 0.008836993916167742}"
    );
    assert_eq!(
      interpret("x = 7.; ToString[InputForm[x/(3/7)]]").unwrap(),
      "16.333333333333336"
    );
  }

  #[test]
  fn divide_head_divides_directly() {
    assert_eq!(
      interpret(
        "ToString[InputForm[{Divide[7., 10], Divide[0.4330127018922194, 49], \
         Divide[7., 3/7]}]]"
      )
      .unwrap(),
      "{0.7, 0.008836993916167744, 16.333333333333336}"
    );
  }
}

// Terms over a power of a sum order as `Order` does: from the last factor
// back, so the power decides and then the rest (wolframscript).
mod plus_order_over_power_of_sum {
  use super::*;

  #[test]
  fn power_first_then_numerator() {
    assert_eq!(
      interpret(
        "{z/(1 + c) + a/(2 + c), x/(1 + c) - a/(1 + c), x/(b - a) - a/(b - a), \
         (x + y)/(1 + c) + a/(1 + c), z/(1 + c)^2 + a/(2 + c)^2, \
         z Sqrt[1 + c] + a Sqrt[2 + c]}"
      )
      .unwrap(),
      "{a/(2 + c) + z/(1 + c), -(a/(1 + c)) + x/(1 + c), \
       -(a/(-a + b)) + x/(-a + b), a/(1 + c) + (x + y)/(1 + c), \
       a/(2 + c)^2 + z/(1 + c)^2, a*Sqrt[2 + c] + Sqrt[1 + c]*z}"
    );
    // Rescale's line form is written in that order.
    assert_eq!(
      interpret("{Rescale[x, {a, b}], Rescale[x, {a, b}, {c, d}]}").unwrap(),
      "{-(a/(-a + b)) + x/(-a + b), \
       -((-(b*c) + a*d)/(-a + b)) + ((-c + d)*x)/(-a + b)}"
    );
  }
}

mod machine_real_ordering_tolerance {
  use super::*;

  #[test]
  fn ordering_uses_equal_tolerance() {
    // Reals that are `Equal` are neither less nor greater than each other.
    assert_eq!(
      interpret(
        "a = 0.14062500000000006; b = 0.140625; \
         {a > b, a >= b, a < b, a <= b, b < a, Greater[a, b, 0]}"
      )
      .unwrap(),
      "{False, True, False, True, False, False}"
    );
  }

  #[test]
  fn tolerance_is_seven_bits() {
    assert_eq!(
      interpret("{1 + 2^-44. > 1, 1 + 2^-45. > 1, 1 + 2^-46. > 1}").unwrap(),
      "{True, True, False}"
    );
  }

  #[test]
  fn exact_operands_compare_exactly() {
    assert_eq!(interpret("1 + 10^-17 > 1").unwrap(), "True");
    // The long form as well, though the machine values coincide.
    assert_eq!(interpret("Equal[1, 1 + 10^-17]").unwrap(), "False");
  }

  // The machine values of exact sums that cancel heavily are off by far
  // more than a few ulps; the comparison must not reject on them.
  #[test]
  fn exact_operands_survive_machine_cancellation() {
    assert_eq!(
      interpret(
        "e = (10^4 + Cos[Pi/7])^2 - 10^8 - 2 10^4 Cos[Pi/7]; \
         {e == Cos[Pi/7]^2, e != Cos[Pi/7]^2, e == Cos[Pi/7]^2 + 10^-30}"
      )
      .unwrap(),
      "{True, False, False}"
    );
  }

  #[test]
  fn inequality_shares_the_tolerance() {
    assert_eq!(
      interpret(
        "a = 0.14062500000000006; b = 0.140625; \
         {Inequality[a, Greater, b], Inequality[a, LessEqual, b, Less, 1], \
         Inequality[a, Equal, b], Inequality[1, Equal, 1 + 10^-17]}"
      )
      .unwrap(),
      "{False, True, True, False}"
    );
  }
}

mod part_expressions_order_as_calls {
  use super::*;

  // `a[[i]]` orders as the call `Part[a, i]`: after symbols and calls
  // with an earlier head.
  #[test]
  fn sort_order_and_times() {
    assert_eq!(
      interpret(
        "Quiet[{Sort[{a[[1]], b, z, f[a], Cos[a]}], Order[a[[1]], f[a]], \
         z a[[1]], b Sqrt[a[[1]]], a[[1]]^2 b, a[[1]] Cos[a[[2]]], \
         a[[2]] f[x], b + a[[1]]}]"
      )
      .unwrap(),
      "{{b, z, Cos[a], f[a], a[[1]]}, -1, z*a[[1]], b*Sqrt[a[[1]]], \
       b*a[[1]]^2, Cos[a[[2]]]*a[[1]], f[x]*a[[2]], b + a[[1]]}"
    );
  }
}

mod machine_zero_divisor_message {
  #[test]
  fn shows_the_machine_zero() {
    let out = woxi::interpret_with_stdout("1/0.").unwrap();
    assert_eq!(out.result, "ComplexInfinity");
    assert!(
      out
        .warnings
        .iter()
        .any(|w| w.contains("--") && w.ends_with("0.")),
      "{:?}",
      out.warnings
    );
  }
}

mod complex_coefficients_combine {
  use super::*;

  #[test]
  fn like_terms_with_complex_coefficients() {
    assert_eq!(
      interpret(
        "ToString[{1/Sqrt[2] - I/Sqrt[2], 2/Sqrt[3] + I/Sqrt[3], \
         3 Sqrt[2] + 2 I Sqrt[2], x + I x, Pi + I Pi, x + I x - I x, \
         2 x + I y, 1 + I + x + I x}, InputForm]"
      )
      .unwrap(),
      "{(1 - I)/Sqrt[2], (2 + I)/Sqrt[3], (3 + 2*I)*Sqrt[2], (1 + I)*x, \
       (1 + I)*Pi, x, 2*x + I*y, (1 + I) + (1 + I)*x}"
    );
  }
}

mod complex_coefficient_folding {
  use super::*;

  #[test]
  fn numeric_factors_fold_into_the_complex_coefficient() {
    assert_eq!(
      interpret(
        "ToString[{2 (1 + I) x, (1 + I) x/2, 2 I x, I x/2, (1 + I) (1 - I) x, \
         2.5 (1 + I) x, 1/2 (1 - I)/Sqrt[2], 3 (1 - I)/Sqrt[2]}, InputForm]"
      )
      .unwrap(),
      "{(2 + 2*I)*x, (1/2 + I/2)*x, (2*I)*x, (I/2)*x, 2*x, (2.5 + 2.5*I)*x, \
       (1/2 - I/2)/Sqrt[2], (3 - 3*I)/Sqrt[2]}"
    );
  }

  #[test]
  fn negative_real_part_terms_print_subtracted() {
    assert_eq!(
      interpret(
        "ToString[{x + (-1 - 2 I) y, x + (-1 + 2 I) y, x + (1 - 2 I) y, \
         x + (-1.5 - 2 I) y, 1 - (1 + 2 I)/Sqrt[5]}, InputForm]"
      )
      .unwrap(),
      "{x - (1 + 2*I)*y, x - (1 - 2*I)*y, x + (1 - 2*I)*y, \
       x - (1.5 + 2.*I)*y, 1 - (1 + 2*I)/Sqrt[5]}"
    );
    assert_eq!(
      interpret("ToString[x + (-1 - 2 I) y]").unwrap(),
      "x - (1 + 2 I) y"
    );
  }
}

mod sums_ordered_by_complex_constant {
  use super::*;

  // A complex constant is one number: sums differing only in it order by
  // its real part, then its imaginary part.
  #[test]
  fn factors_of_a_product() {
    assert_eq!(
      interpret(
        "ToString[{(1 + I + s) (1 - I + s) (2 - I + s), \
         ((0.092 + 0.038 I) + s) ((0.038 - 0.092 I) + s) ((0.092 - 0.038 I) + s) \
         ((0.038 + 0.092 I) + s)}, InputForm]"
      )
      .unwrap(),
      "{((1 - I) + s)*((1 + I) + s)*((2 - I) + s), \
       ((0.038 - 0.092*I) + s)*((0.038 + 0.092*I) + s)*((0.092 - 0.038*I) + s)*\
       ((0.092 + 0.038*I) + s)}"
    );
  }
}

mod n_of_pure_function {
  use super::*;

  #[test]
  fn n_reaches_the_numbers_in_the_body() {
    assert_eq!(
      interpret("{N[FoldList[Plus, 0, #] &], N[f[1, #] &]}").unwrap(),
      "{FoldList[Plus, 0., #1] & , f[1., #1] & }"
    );
  }
}

/// Exact numbers past machine size inside sums, products and powers
/// (the exact Cardano roots of a cubic with many-digit coefficients).
mod big_exact_numbers_with_other_terms {
  use super::*;

  // An integer constant past i64 no longer stops the other terms from
  // combining and ordering.
  #[test]
  fn sum_with_a_big_constant_combines_like_terms() {
    assert_eq!(
      interpret("8*10^20 + 16 Sqrt[30] + 3 Sqrt[30]").unwrap(),
      "800000000000000000000 + 19*Sqrt[30]"
    );
    assert_eq!(
      interpret("8*10^20 + 16*10^20 y + 3*10^20 y").unwrap(),
      "800000000000000000000 + 1900000000000000000000*y"
    );
    assert_eq!(
      interpret("y + 8*10^20 + x").unwrap(),
      "800000000000000000000 + x + y"
    );
    assert_eq!(
      interpret("10^30 + x - x").unwrap(),
      "1000000000000000000000000000000"
    );
  }

  #[test]
  fn big_integer_times_machine_complex() {
    assert_eq!(interpret("10^69 (2. + 1. I)").unwrap(), "2.*^69 + 1.*^69*I");
    assert_eq!(
      interpret("10^69 (2. + 1. I)^-1").unwrap(),
      "4.0000000000000003*^68 - 2.0000000000000001*^68*I"
    );
  }

  // The parts of a machine complex power are kept relative to its size.
  #[test]
  fn complex_power_of_a_huge_base() {
    assert_eq!(
      interpret("(-2.3*^102 + 6.4*^101 I)^(-1/3)").unwrap(),
      "4.31116271357176*^-35 - 6.115253273584332*^-35*I"
    );
    assert_eq!(
      interpret("(-2.3*^200 + 6.4*^199 I)^(-1/3)").unwrap(),
      "9.288118504490939*^-68 - 1.317491379094105*^-67*I"
    );
  }

  // Halves of opposite sums of a constant cancel exactly: the sign is 0
  // with no N::meprec message.
  #[test]
  fn sign_of_exactly_zero_constant_halves_is_zero() {
    for c in ["GoldenRatio", "Pi", "E", "Sqrt[2]"] {
      let e = format!("(-2 - 2*{c})/2 + (2 + 2*{c})/2");
      assert_eq!(interpret(&format!("Sign[{e}]")).unwrap(), "0");
      assert_eq!(interpret(&format!("Positive[{e}]")).unwrap(), "False");
      assert!(
        woxi::get_captured_warnings()
          .iter()
          .all(|w| !w.contains("meprec")),
        "unexpected N::meprec for {c}"
      );
    }
  }

  #[test]
  fn sign_of_exactly_zero_nested_radical_sum_is_zero() {
    // Terms in Sqrt[3] cancel exactly; the sign must be 0 with no N::meprec.
    let setup = "P = (-16840*(304 + 1064*Sqrt[3]) - 2888*(544 + 1064*Sqrt[3]) \
                   + 23744*(1140 + 1064*Sqrt[3]))/(2128*(1064 + 1988*Sqrt[3])); \
                 e = -7 + (7*(1444 + (28 - P)^2 - (10 + P)^2) \
                   + 7*(1444 - (28 - P)^2 + (10 + P)^2))/2888";
    assert_eq!(interpret(&format!("{setup}; Sign[e]")).unwrap(), "0");
    assert_eq!(
      interpret(&format!("{setup}; Positive[e]")).unwrap(),
      "False"
    );
    assert_eq!(interpret(&format!("{setup}; e > 0")).unwrap(), "False");
  }
}

// `Pi`, `E` and `Degree` have one canonical node after evaluation, and the
// Plus order places a power of a constant among the symbols by its base.
mod constant_power_plus_order {
  use super::*;

  #[test]
  fn constant_spelled_as_symbol_orders_as_constant() {
    // `Pi k` parses Pi as a symbol node.
    assert_eq!(interpret("x = Pi k; x/k + k").unwrap(), "k + Pi");
    assert_eq!(interpret("Pi k + k^2").unwrap(), "k^2 + k*Pi");
  }

  #[test]
  fn symbolic_power_of_constant_sorts_by_base() {
    assert_eq!(interpret("a + E^t").unwrap(), "a + E^t");
    assert_eq!(interpret("e + E^t").unwrap(), "e + E^t");
    assert_eq!(interpret("f + E^t").unwrap(), "E^t + f");
    assert_eq!(interpret("p + Pi^t").unwrap(), "p + Pi^t");
    assert_eq!(interpret("q + Pi^t").unwrap(), "Pi^t + q");
    assert_eq!(interpret("a^2 + E^t").unwrap(), "a^2 + E^t");
    assert_eq!(interpret("a b + E^t").unwrap(), "a*b + E^t");
    assert_eq!(interpret("E^a + a").unwrap(), "a + E^a");
    assert_eq!(interpret("x^2 + E^x").unwrap(), "E^x + x^2");
    assert_eq!(interpret("1 + x + E^x").unwrap(), "1 + E^x + x");
  }

  #[test]
  fn products_with_exponentials_compare_from_last_factor() {
    assert_eq!(
      interpret("a E^(b x) + c E^(b x) + a E^(d x) + c E^(d x)").unwrap(),
      "a*E^(b*x) + c*E^(b*x) + a*E^(d*x) + c*E^(d*x)"
    );
    assert_eq!(
      interpret("k^2 + E^t k^2 + 4 Pi^2 + 4 E^t Pi^2").unwrap(),
      "k^2 + E^t*k^2 + 4*Pi^2 + 4*E^t*Pi^2"
    );
  }

  #[test]
  fn numeric_exponent_before_symbolic_exponent() {
    assert_eq!(interpret("E^(-2) - E^(-y)").unwrap(), "E^(-2) - E^(-y)");
    assert_eq!(interpret("Pi^2 + Pi^y").unwrap(), "Pi^2 + Pi^y");
    assert_eq!(interpret("Sqrt[3] + 3^y").unwrap(), "Sqrt[3] + 3^y");
    assert_eq!(interpret("Gamma[1, 2, y]").unwrap(), "E^(-2) - E^(-y)");
  }

  #[test]
  fn negated_negative_integer_power_keeps_power_form() {
    assert_eq!(interpret("-E^(-3)").unwrap(), "-E^(-3)");
    assert_eq!(
      interpret("-(1 + Sqrt[2])^(-2)").unwrap(),
      "-(1 + Sqrt[2])^(-2)"
    );
    assert_eq!(interpret("-1/(x + y)^2").unwrap(), "-(x + y)^(-2)");
    assert_eq!(interpret("-1/Sqrt[Pi]").unwrap(), "-(1/Sqrt[Pi])");
  }
}

// Sums against symbols in canonical order, and call-led Plus terms by
// their calls' arguments, then the rest, in canonical order.
mod canonical_sum_and_call_led_order {
  use super::*;

  #[test]
  fn sum_led_by_another_symbol_or_with_symbolic_lower_terms() {
    assert_eq!(interpret("Sort[{-2/b + q, q}]").unwrap(), "{q, -2/b + q}");
    assert_eq!(interpret("Sort[{q - b, q}]").unwrap(), "{q, -b + q}");
    assert_eq!(
      interpret("Sort[{q, -3 + b + q}]").unwrap(),
      "{q, -3 + b + q}"
    );
    assert_eq!(
      interpret("Sort[{1/q, -b + q}]").unwrap(),
      "{q^(-1), -b + q}"
    );
    assert_eq!(interpret("Sort[{x, -3 + x}]").unwrap(), "{-3 + x, x}");
    assert_eq!(interpret("Sort[{a, a - 2/c}]").unwrap(), "{a, a - 2/c}");
    assert_eq!(interpret("Sort[{y, 1 + x}]").unwrap(), "{1 + x, y}");
    assert_eq!(
      interpret("Gamma[a] Gamma[a - 2/c] - Gamma[a - 1/c]^2").unwrap(),
      "Gamma[a]*Gamma[a - 2/c] - Gamma[a - c^(-1)]^2"
    );
  }

  #[test]
  fn call_led_terms() {
    assert_eq!(
      interpret("a f[1 - n] + b f[-n]").unwrap(),
      "a*f[1 - n] + b*f[-n]"
    );
    assert_eq!(
      interpret("n^2 f[x] + i n f[x] + i^2 f[x]").unwrap(),
      "i^2*f[x] + i*n*f[x] + n^2*f[x]"
    );
  }
}

// A number sharing a prime with q splits (q s)^k for a symbolic k, so the
// prime's powers combine.
mod scaled_power_prime_split {
  use super::*;

  #[test]
  fn coefficient_sharing_a_prime() {
    assert_eq!(
      interpret("1/2 ((-1 + Sqrt[5])/2)^(-1 - n)").unwrap(),
      "2^n*(-1 + Sqrt[5])^(-1 - n)"
    );
    assert_eq!(
      interpret("2 ((1 + Sqrt[5])/2)^n").unwrap(),
      "2^(1 - n)*(1 + Sqrt[5])^n"
    );
    assert_eq!(
      interpret("3 ((-1 + Sqrt[5])/2)^(-1 - n)").unwrap(),
      "3*((-1 + Sqrt[5])/2)^(-1 - n)"
    );
    assert_eq!(
      interpret("4*Sqrt[2*(5 + Sqrt[5])]").unwrap(),
      "4*Sqrt[2*(5 + Sqrt[5])]"
    );
  }

  #[test]
  fn numerator_of_a_negated_quotient() {
    assert_eq!(
      interpret("Numerator[Together[E^z/(1 - 2 z)]]").unwrap(),
      "-E^z"
    );
    assert_eq!(
      interpret("Denominator[Together[E^z/(1 - 2 z)]]").unwrap(),
      "-1 + 2*z"
    );
  }

  #[test]
  fn empty_rational_series_starts_at_the_leading_power() {
    assert_eq!(
      interpret("Series[x^3/(1 - x), {x, 0, 1}]").unwrap(),
      "SeriesData[x, 0, {}, 3, 3, 1]"
    );
    assert_eq!(
      interpret("Series[x^5/(2 + x), {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {}, 5, 5, 1]"
    );
  }
}

#[test]
fn xor_invalid_comparison_messages_are_emitted_once() {
  for (head, inverse) in [("Less", "GreaterEqual"), ("Greater", "LessEqual")] {
    let r = woxi::interpret_with_stdout(&format!(
      "Xor[{head}[16, ComplexInfinity], True]"
    ))
    .unwrap();
    assert_eq!(
      r.warnings,
      vec![
        format!(
          "{head}::nord: Invalid comparison with ComplexInfinity attempted."
        ),
        format!(
          "{inverse}::nord: Invalid comparison with ComplexInfinity attempted."
        ),
      ]
    );
  }
}

#[test]
fn negative_cosecant_poles_are_directionless() {
  for n in -6..=6 {
    assert_eq!(
      interpret(&format!("Csc[{n} Pi]")).unwrap(),
      "ComplexInfinity"
    );
  }
}

#[test]
fn full_simplify_quotient_polynomial_parts() {
  for code in [
    "SameQ[FullSimplify[1/(5x^2-5x^3)], 1/(5x^2-5x^3)]",
    "SameQ[FullSimplify[1/(x^2+2x y+y^2)], (x+y)^(-2)]",
    "SameQ[FullSimplify[1/(x^2-y^2)], (x^2-y^2)^(-1)]",
    "SameQ[FullSimplify[-1/(-2+x)], 1/(2-x)]",
    "SameQ[FullSimplify[-1/(-7+z)], 1/(7-z)]",
  ] {
    assert_eq!(interpret(code).unwrap(), "True", "{code}");
  }

  assert_eq!(
    interpret("FullSimplify[(4+4x-5x^2)/(5-5x+5x^2-5x^3)]").unwrap(),
    "(-4 + x*(-4 + 5*x))/(5*(-1 + x)*(1 + x^2))"
  );
  assert_eq!(
    interpret("FullSimplify[(3+4x-x^2-x^3)/(-4+x)]").unwrap(),
    "(3 - x*(-4 + x + x^2))/(-4 + x)"
  );
}

#[test]
fn full_simplify_shorter_polynomial_quotient_and_remainder() {
  for (code, expected) in [
    ("FullSimplify[(3+4x)/(x-3)]", "4 + 15/(-3 + x)"),
    ("FullSimplify[(2+3x)/(x-5)]", "3 + 17/(-5 + x)"),
    ("FullSimplify[(4+6y)/(y-7)]", "6 + 46/(-7 + y)"),
    ("FullSimplify[(x^2+1)/(x-1)]", "1 + 2/(-1 + x) + x"),
    ("FullSimplify[(x^2+2)/(x-2)]", "2 + 6/(-2 + x) + x"),
    (
      "FullSimplify[(3+2x+4x^2+x^3)/(-1-4x-x^2)]",
      "-x - (3 + x)/(1 + x*(4 + x))",
    ),
    (
      "FullSimplify[(5+x+4x^2+3x^3)/(3x)]",
      "1/3 + 5/(3*x) + (4*x)/3 + x^2",
    ),
    (
      "FullSimplify[(1+x+2x^2+3x^3)/(3x)]",
      "(1 + x^(-1) + 2*x + 3*x^2)/3",
    ),
    ("FullSimplify[x/(-1-4x+x^2)]", "x/(-1 + (-4 + x)*x)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn full_simplify_numeric_radical_sum_candidates() {
  for (code, expected) in [
    (
      "FullSimplify[-Sqrt[24]-Sqrt[25]-(Sqrt[22]+Sqrt[22])]",
      "-5 - 4*Sqrt[7 + Sqrt[33]]",
    ),
    ("FullSimplify[2Sqrt[6]+2Sqrt[22]]", "4*Sqrt[7 + Sqrt[33]]"),
    (
      "FullSimplify[5+2Sqrt[6]+2Sqrt[22]]",
      "5 + 4*Sqrt[7 + Sqrt[33]]",
    ),
    ("FullSimplify[Sqrt[24]-22]", "2*(-11 + Sqrt[6])"),
    ("FullSimplify[Sqrt[2]+Sqrt[3]]", "Sqrt[2] + Sqrt[3]"),
    ("FullSimplify[Sqrt[6]+Sqrt[22]]", "Sqrt[6] + Sqrt[22]"),
    ("FullSimplify[2Sqrt[6]-2Sqrt[22]]", "2*(Sqrt[6] - Sqrt[22])"),
    ("FullSimplify[2Sqrt[10]+2Sqrt[26]]", "4*Sqrt[9 + Sqrt[65]]"),
    (
      "FullSimplify[-7-3Sqrt[2]-3Sqrt[14]]",
      "-7 - 6*Sqrt[4 + Sqrt[7]]",
    ),
    ("FullSimplify[Sqrt[40]-26]", "2*(-13 + Sqrt[10])"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn full_simplify_radical_quotient_candidates() {
  for (code, expected) in [
    (
      "FullSimplify[(Sqrt[18]-Sqrt[20])/(Sqrt[2]+Sqrt[26])]",
      "(3 - Sqrt[10])/(1 + Sqrt[13])",
    ),
    (
      "FullSimplify[(2Sqrt[3]-Sqrt[6])/(Sqrt[3]+Sqrt[15])]",
      "(2 - Sqrt[2])/(1 + Sqrt[5])",
    ),
    (
      "FullSimplify[-(Sqrt[3]*(-2+Sqrt[2]))/(Sqrt[3]+Sqrt[15])]",
      "(2 - Sqrt[2])/(1 + Sqrt[5])",
    ),
    (
      "FullSimplify[(3*Sqrt[5]-Sqrt[35])/(Sqrt[5]+Sqrt[15])]",
      "(3 - Sqrt[7])/(1 + Sqrt[3])",
    ),
    ("FullSimplify[18/(2+Sqrt[13])]", "2*(-2 + Sqrt[13])"),
    ("FullSimplify[12/(1+Sqrt[7])]", "2*(-1 + Sqrt[7])"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn divide_real_by_exact_symbolic_quotient_rounds_once() {
  for (code, expected) in [
    (
      "Divide[Divide[81,Divide[Divide[-11,2],Times[15.4,-18]]],Divide[66,Subtract[Divide[-19,4],Plus[Pi,Divide[13,3]]]]]",
      "-756.1672401365905",
    ),
    ("Divide[7.,66/(-109/12-Pi)]", "-1.2965830592191196"),
    ("Divide[7.,3/(2+Pi)]", "11.997049525042849"),
    ("Divide[19.6,(145 (63+Pi))/86]", "0.17575669287388962"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn polynomial_times_tangent_uses_polylogarithms() {
  assert_eq!(interpret("SameQ[Integrate[x Tan[a x],x], I x^2/2-x Log[1+Exp[2 I a x]]/a+I PolyLog[2,-Exp[2 I a x]]/(2a^2)]").unwrap(), "True");

  assert_eq!(
    interpret("Integrate[x Tan[x],x]").unwrap(),
    "I/2*x^2 - x*Log[1 + E^((2*I)*x)] + I/2*PolyLog[2, -E^((2*I)*x)]"
  );
  assert_eq!(
    interpret("Integrate[x^2 Tan[2x],x]").unwrap(),
    "I/3*x^3 - (x^2*Log[1 + E^((4*I)*x)])/2 + I/4*x*PolyLog[2, -E^((4*I)*x)] - PolyLog[3, -E^((4*I)*x)]/16"
  );
  assert_eq!(
    interpret("Integrate[x^3 Tan[2x],x]").unwrap(),
    "I/4*x^4 - (x^3*Log[1 + E^((4*I)*x)])/2 + (3*I)/8*x^2*PolyLog[2, -E^((4*I)*x)] - (3*x*PolyLog[3, -E^((4*I)*x)])/16 - (3*I)/64*PolyLog[4, -E^((4*I)*x)]"
  );
}
#[test]
fn function_factors_and_compound_sum_terms_use_canonical_order() {
  for (code, expected) in [
    ("Sin[x*y] Sin[x]^2", "Sin[x]^2*Sin[x*y]"),
    ("Sin[x*y] Sin[y]^2", "Sin[y]^2*Sin[x*y]"),
    ("f[x*y] f[x]^2", "f[x]^2*f[x*y]"),
    ("Gamma[x*y] Gamma[x]^2", "Gamma[x]^2*Gamma[x*y]"),
    (
      "D[x(Tan[2x]-Cos[x]),x]",
      "-Cos[x] + x*(2*Sec[2*x]^2 + Sin[x]) + Tan[2*x]",
    ),
    (
      "D[(Sin[2x]^3+Sin[x+y]^3)(Tan[2x]^2-Cos[x]),x]",
      "(Sin[2*x]^3 + Sin[x + y]^3)*(Sin[x] + 4*Sec[2*x]^2*Tan[2*x]) + (6*Cos[2*x]*Sin[2*x]^2 + 3*Cos[x + y]*Sin[x + y]^2)*(-Cos[x] + Tan[2*x]^2)",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn complex_square_roots_extract_positive_rational_square_content() {
  for (code, expected) in [
    ("Sqrt[4-4I]", "2*Sqrt[1 - I]"),
    ("(4-4I)^(1/2)", "2*Sqrt[1 - I]"),
    ("Sqrt[-4I]", "-2*(-1)^(3/4)"),
    ("Sqrt[8+8I]", "2*Sqrt[2 + 2*I]"),
    ("Sqrt[9+18I]", "3*Sqrt[1 + 2*I]"),
    ("Sqrt[10^40-10^40 I]", "100000000000000000000*Sqrt[1 - I]"),
    ("Sqrt[1/4-I/4]", "Sqrt[1 - I]/2"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn division_by_infinity_preserves_inexact_zero_contagion() {
  for (code, expected) in [
    ("4.6/ComplexInfinity", "0."),
    ("4.6/Infinity", "0."),
    ("4.6/(-Infinity)", "0."),
    ("(1.2+I)/ComplexInfinity", "0. + 0.*I"),
    ("(1+2I)/ComplexInfinity", "0"),
    ("Sin[0.2]/ComplexInfinity", "0."),
    ("0./ComplexInfinity", "0."),
    ("4.6/ComplexInfinity+44-Pi", "40.8584073464102"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn explicit_divide_folds_external_exact_numeric_content() {
  for (code, expected) in [
    (
      "Divide[Divide[Pi,3],Times[73,-10.7]]",
      "-0.0013406702742242962",
    ),
    ("Divide[Pi/3,-781.1]", "-0.001340670274224296"),
    ("Divide[E/3,-781.1]", "-0.0011600229712196667"),
    ("Divide[Sqrt[2]/3,-781.1]", "-0.0006035136612354777"),
    ("Divide[(Pi+1)/3,-781.1]", "-0.001767418876622623"),
    ("Divide[Pi^2/3,-781.1]", "-0.004211839884389262"),
    ("Divide[2Pi/7,-781.1]", "-0.0011491459493351108"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn exponential_integral_zero_order_pole_uses_divide_diagnostics() {
  for code in [
    "ExpIntegralE[0,0]",
    "ExpIntegralE[0,0.]",
    "ExpIntegralE[0.,0]",
  ] {
    let output = interpret_with_stdout(code).unwrap();
    assert_eq!(output.result, "ComplexInfinity", "{code}");
    assert!(
      output
        .warnings
        .iter()
        .any(|warning| warning.contains("Divide::infy:")),
      "{code}: {:?}",
      output.warnings
    );
    assert!(
      !output
        .warnings
        .iter()
        .any(|warning| warning.contains("Power::infy:")),
      "{code}"
    );
  }
}

#[test]
fn products_display_negative_complex_exponents_in_denominators() {
  for (code, expected) in [
    ("TrigToExp[Cos[2]]", "1/(2*E^(2*I)) + E^(2*I)/2"),
    ("E^(-2I)/2", "1/(2*E^(2*I))"),
    ("a^(-1+2I)/2", "1/(2*a^(1 - 2*I))"),
    ("a^(-1-2I)/2", "1/(2*a^(1 + 2*I))"),
    ("a^(1-2I)/2", "a^(1 - 2*I)/2"),
    ("E^(-2I)", "E^(-2*I)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn constant_powers_order_against_polynomials_in_the_same_constant() {
  for (code, expected) in [
    ("(1+E/2)*E^E", "(1 + E/2)*E^E"),
    ("(1+E/2)*E^Pi", "(1 + E/2)*E^Pi"),
    ("(1+E/2)*E^x", "(1 + E/2)*E^x"),
    ("(1+Pi/3)*Pi^Pi", "(1 + Pi/3)*Pi^Pi"),
    ("(1+E)*E^E", "E^E*(1 + E)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn explicit_divide_folds_exact_sums_and_unit_numerators() {
  for (code, expected) in [
    ("Divide[7+1344/Pi,Divide[-78,-1.4]]", "7.8042548954284685"),
    ("Divide[1/Pi,-1.4]", "-0.22736420441699334"),
    ("Divide[1/E,1.7]", "0.21639967127731902"),
    ("Divide[1+1/Pi,1.4]", "0.9416499187027076"),
    ("Divide[Pi^2,1.4]", "7.049717429349542"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn complex_order_uses_imaginary_magnitude_before_sign() {
  for (code, expected) in [
    ("Sort[{-3I,-I,I,3I}]", "{-I, I, -3*I, 3*I}"),
    ("Order[-3I,-I]", "-1"),
    (
      "Sort[{(1-3I)x,(1-I)x,(1+I)x,(1+3I)x}]",
      "{(1 - I)*x, (1 + I)*x, (1 - 3*I)*x, (1 + 3*I)*x}",
    ),
    (
      "Sort[{-3 I x-3 I y,-I x-I y,I x+I y,3 I x+3 I y}]",
      "{-I*x - I*y, I*x + I*y, (-3*I)*x - (3*I)*y, (3*I)*x + (3*I)*y}",
    ),
    (
      "E^(-3I*x-3I*y)+E^(-I*x-I*y)+E^(I*x+I*y)+E^(3I*x+3I*y)",
      "E^(-I*x - I*y) + E^(I*x + I*y) + E^((-3*I)*x - (3*I)*y) + E^((3*I)*x + (3*I)*y)",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn explicit_divide_folds_named_constants_with_machine_reciprocals() {
  for (code, expected) in [
    ("Divide[Pi,17.2]", "0.18265073567382517"),
    ("Divide[E,17.2]", "0.15803964118947936"),
    ("Divide[EulerGamma,17.2]", "0.033559050284972844"),
    ("Divide[Catalan,17.2]", "0.05325381361495459"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn explicit_divide_combines_exact_coefficients_before_symbolic_rounding() {
  for (code, expected) in [
    (
      "Divide[57*Pi/160,430.2845056908104]",
      "0.0026010520203243897",
    ),
    ("Divide[7*E/13,17.2]", "0.08509826833279657"),
    ("Divide[3*Sqrt[2]/7,1.8]", "0.3367175148507369"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn order_compares_lists_and_calls_by_their_heads() {
  for (code, expected) in [
    ("Order[{57,-60},Log[8]]", "1"),
    ("Order[Log[8],{57,-60}]", "-1"),
    ("Order[{},Log[2]]", "1"),
    ("Order[{},Sin[2]]", "1"),
    ("Order[{},Gamma[1/3]]", "-1"),
    ("Order[{},Sqrt[2]]", "-1"),
    (
      "Sort[{Log[2],{},Sin[2],Gamma[1/3]}]",
      "{Gamma[1/3], {}, Log[2], Sin[2]}",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn nested_division_inverts_the_whole_denominator_before_combining_content() {
  for (code, expected) in [
    (
      "Divide[-9603,Divide[-62,Divide[62+Pi,90]]]",
      "(-1067*(-62 - Pi))/620",
    ),
    ("Divide[-6,-8/(a+b)]", "(-3*(-a - b))/4"),
    ("Divide[-5,-8/(a+b)]", "(-5*(-a - b))/8"),
    ("Divide[-2,-6/(a+b)]", "(a + b)/3"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn sorting_negative_product_leading_sums_uses_total_degree() {
  for coefficient in [-2, -1, 1, 2] {
    let sum = format!("2*x+2*y+({coefficient})*x*y");
    for wrap in ["", "f", "Sin"] {
      let a = if wrap.is_empty() {
        "x*y".to_string()
      } else {
        format!("{wrap}[x*y]")
      };
      let b = if wrap.is_empty() {
        sum.clone()
      } else {
        format!("{wrap}[{sum}]")
      };
      let expected = interpret(&format!("{{{a},{b}}}")).unwrap();
      assert_eq!(interpret(&format!("Sort[{{{b},{a}}}]")).unwrap(), expected);
    }
  }
}

#[test]
fn sum_factors_use_structural_reciprocal_order() {
  for (code, expected) in [
    ("(1+Pi)*(1+59/(10-Pi))", "(1 + 59/(10 - Pi))*(1 + Pi)"),
    ("(1+x)*(1+2/(3-x))", "(1 + 2/(3 - x))*(1 + x)"),
    ("(1+x)*(1+2/(3+x))", "(1 + x)*(1 + 2/(3 + x))"),
    ("(1+Pi)*(1+2/(3+Pi))", "(1 + Pi)*(1 + 2/(3 + Pi))"),
    (
      "(603+(91-Pi)/2+Pi)*(-61+59/(10-Pi))",
      "(-61 + 59/(10 - Pi))*(603 + (91 - Pi)/2 + Pi)",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn machine_mod_preserves_remainders_already_in_range() {
  for (code, expected) in [
    ("Mod[.1,9]", "0.1"),
    ("Mod[.1,2.]", "0.1"),
    ("Mod[-.1,-9]", "-0.1"),
    ("Mod[-.1,9]", "8.9"),
    ("Mod[.1,-9]", "-8.9"),
    ("Mod[1.*^-20,9]", "1.*^-20"),
    ("Mod[-1.*^-20,-9]", "-1.*^-20"),
    ("Mod[-1.*^-20,9]", "0."),
    ("Mod[6.,-3]", "0."),
    ("Mod[-6.,3]", "0."),
    (
      "Mod[(-644/9)*((8.7/-59)/(-88*-17.2)),9]",
      "0.006971070579663405",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn real_digits_extends_recurring_blocks_into_the_integer_prefix() {
  for (code, expected) in [
    ("RealDigits[10/3]", "{{{3}}, 1}"),
    ("RealDigits[100/3]", "{{{3}}, 2}"),
    ("RealDigits[100/7]", "{{{1, 4, 2, 8, 5, 7}}, 2}"),
    ("RealDigits[100/11]", "{{{9, 0}}, 1}"),
    ("RealDigits[22/7]", "{{3, {1, 4, 2, 8, 5, 7}}, 1}"),
    ("RealDigits[10/3,2]", "{{1, {1, 0}}, 2}"),
    ("RealDigits[100/3,2]", "{{1, 0, 0, 0, {0, 1}}, 6}"),
    ("RealDigits[1/6]", "{{1, {6}}, 0}"),
    ("RealDigits[5/6]", "{{8, {3}}, 0}"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn order_products_independently_of_stored_denominator_position() {
  for (left, right) in [
    ("Cos[x]", "Sin[x]"),
    ("Cosh[x]", "Sinh[x]"),
    ("f[x]", "g[x]"),
  ] {
    for exponent in 1..=4 {
      let denominator = format!("({left}^2 - {right}^2)^{exponent}");
      let plain = format!("{right}^2/{denominator}");
      let product = format!("({left}^4*{right}^2)/{denominator}");
      let expected_denominator = if exponent == 1 {
        format!("({left}^2 - {right}^2)")
      } else {
        denominator.clone()
      };
      let plain_display = format!("{right}^2/{expected_denominator}");
      let product_display =
        format!("({left}^4*{right}^2)/{expected_denominator}");
      for (code, expected) in [
        (
          format!("{product}+{plain}"),
          format!("{plain_display} + {product_display}"),
        ),
        (
          format!("Sort[{{{product},{plain}}}]"),
          format!("{{{plain_display}, {product_display}}}"),
        ),
        (format!("Order[{plain},{product}]"), "1".to_string()),
        (format!("Order[{product},{plain}]"), "-1".to_string()),
      ] {
        assert_eq!(interpret(&code).unwrap(), expected, "{code}");
      }
    }
  }
}

mod rationalize_large_reals {
  use super::*;

  // With the default tolerance a machine real beyond 2^38 stays a real.
  #[test]
  fn reals_beyond_two_to_the_38_stay_reals() {
    assert_eq!(
      interpret(
        "{Rationalize[2.5*^11], Rationalize[2.^38], Rationalize[3.*^11], \
          Rationalize[-2.75*^11], Rationalize[4.7*^19], Rationalize[4.7*^19, 0]}"
      )
      .unwrap(),
      "{250000000000, 274877906944, 3.*^11, -2.75*^11, 4.7*^19, \
       47000000000000000000}"
    );
  }
}

// Exact-arithmetic edge cases found by differential fuzzing.
mod exact_arithmetic_fuzz_edge_cases {
  use super::*;

  // A numeric function of Indeterminate is Indeterminate, whatever the arity.
  #[test]
  fn numeric_functions_of_indeterminate() {
    assert_eq!(
      interpret(
        "{Re[Indeterminate], Gamma[Indeterminate], Mod[Indeterminate, 2], \
          Quotient[1, Indeterminate], Arg[Indeterminate], Surd[Indeterminate, 3], \
          RealSign[Indeterminate], UnitStep[Indeterminate], Sin[Indeterminate, 2], \
          Sin[{Indeterminate}], AbsArg[Indeterminate], f[Indeterminate]}"
      )
      .unwrap(),
      "{Indeterminate, Indeterminate, Indeterminate, Indeterminate, Indeterminate, \
       Indeterminate, Indeterminate, Indeterminate, Indeterminate, {Indeterminate}, \
       {Indeterminate, Indeterminate}, f[Indeterminate]}"
    );
  }

  // The parts, argument and square root of an infinity follow its direction.
  #[test]
  fn parts_of_infinities() {
    assert_eq!(
      interpret(
        "{Re[-Infinity], Re[I Infinity], Im[-Infinity], Im[I Infinity], \
          Im[(1 + I) Infinity], Re[ComplexInfinity], AbsArg[-Infinity], \
          Sqrt[-Infinity], Sqrt[-I Infinity]}"
      )
      .unwrap(),
      "{-Infinity, 0, 0, Infinity, Infinity, Indeterminate, {Infinity, Pi}, \
       DirectedInfinity[I], DirectedInfinity[-(-1)^(3/4)]}"
    );
    let r = woxi::interpret_with_stdout("Arg[ComplexInfinity]").unwrap();
    assert_eq!(r.result, "Interval[{-Pi, Pi}]");
    assert_eq!(
      r.warnings,
      vec![
        "Arg::indet: Indeterminate expression Arg[ComplexInfinity] encountered."
      ]
    );
  }

  // Divide with a machine denominator lands on the canonical complex form.
  #[test]
  fn divide_complex_by_machine_real() {
    assert_eq!(
      interpret(
        "{ToString[Divide[I, -2.5], InputForm], Divide[I, -2.5] === I/-2.5}"
      )
      .unwrap(),
      "{0. - 0.4*I, True}"
    );
  }

  // An exact complex-valued factor beside a machine number is numericized.
  #[test]
  fn machine_times_exact_complex_value() {
    assert_eq!(
      interpret(
        "{Head[2.5 Log[1 + I]], Head[Log[1 + I, -2.5]], 2.5 x Log[1 + I]}"
      )
      .unwrap(),
      "{Complex, Complex, (0.8664339756999317 + 1.9634954084936207*I)*x}"
    );
    assert_eq!(
      interpret(
        "{2.5 x E^I, 2.5 x Sqrt[1 + I], 2.5 x Log[-2], 2 x Log[1 + I]}"
      )
      .unwrap(),
      "{(1.3507557646703494 + 2.1036774620197414*I)*x, \
       (2.7467102836695245 + 1.1377246514055683*I)*x, \
       (1.7328679513998633 + 7.853981633974483*I)*x, 2*x*Log[1 + I]}"
    );
  }

  // The real part of a machine complex logarithm is Log of the modulus.
  #[test]
  fn machine_complex_log_real_part() {
    assert_eq!(
      interpret("InputForm[Log[1. + I]]").unwrap(),
      "InputForm[0.3465735902799727 + 0.7853981633974483*I]"
    );
    assert_eq!(
      interpret("Log[1.*^200 + 1.*^200 I]").unwrap(),
      "460.8635921890891 + 0.7853981633974483*I"
    );
  }

  // A complex quotient rounds by an explicit number and floors by a divisor
  // such as Sqrt[2]; Mod follows Quotient.
  #[test]
  fn complex_quotient_and_mod() {
    assert_eq!(
      interpret(
        "{Quotient[3 + 2 I, 2], Quotient[1 + I, 2], Quotient[1 + I, 1.4], \
          Quotient[1 + I, Sqrt[2]], Quotient[1 + I, 2^(1/3)], Mod[1 + I, Sqrt[2]], \
          Mod[3 + 2 I, 2], Mod[7 + 3 I, 2]}"
      )
      .unwrap(),
      "{2 + I, 0, 1 + I, 0, 0, 1 + I, -1, -1 - I}"
    );
    let r = woxi::interpret_with_stdout("Mod[Sqrt[2], 0.]").unwrap();
    assert_eq!(
      r.warnings,
      vec![
        "Mod::indet: Indeterminate expression Mod[Sqrt[2], 0.] encountered."
      ]
    );
  }

  // Sign of an exact complex number with an irrational modulus is the
  // primitive Gaussian integer along it over its norm's root.
  #[test]
  fn sign_of_exact_complex_numbers() {
    assert_eq!(
      interpret(
        "{Sign[1/2 + I/3], Sign[2 + 2 I], Sign[-1/2 - I/3], Sign[2 - 6 I], Sign[3 + 4 I]}"
      )
      .unwrap(),
      "{(3 + 2*I)/Sqrt[13], (1 + I)/Sqrt[2], (-3 - 2*I)/Sqrt[13], (1 - 3*I)/Sqrt[10], \
       3/5 + (4*I)/5}"
    );
  }

  // Machine zeros and complex numbers.
  #[test]
  fn machine_zero_and_complex_numbers() {
    assert_eq!(
      interpret(
        "{Times[2 - 3 I, 0.], 0. I, 0. x, Power[0, 1/2 + I/3], Power[0., 1/2 + I/3], \
          Power[0, 1. + I]}"
      )
      .unwrap(),
      "{0. + 0.*I, 0. + 0.*I, 0., 0, 0. + 0.*I, 0. + 0.*I}"
    );
    let r = woxi::interpret_with_stdout("Power[0, -1 + I]").unwrap();
    assert_eq!(r.result, "ComplexInfinity");
    assert_eq!(r.warnings.len(), 1);
  }

  #[test]
  fn real_sign_of_infinities_and_symbolic_quotient() {
    assert_eq!(
      interpret(
        "{RealSign[Infinity], RealSign[-Infinity], Quotient[Sqrt[2], 1.5 + 2. I], \
          Mod[Sqrt[2], 1.5 + 2. I]}"
      )
      .unwrap(),
      "{1, -1, -I, -0.5857864376269049 + 1.5*I}"
    );
  }
}

/// Powers of one base order by exponent, whatever the base: the bases are
/// compared structurally rather than by their rendered text.
mod power_base_ordering {
  use super::*;

  #[test]
  fn same_base_powers_order_by_exponent() {
    assert_eq!(
      interpret(
        "{Sort[{(a + b)^3, Sqrt[a + b], a + b, 1/(a + b)}], \
         Sort[{x, Sqrt[x], x^2, 2 x, 3/x, -x, x^(-2)}], \
         Sort[{Pi, 1/Pi, Pi^2}], Sort[{(-p)^(3/2), p, Sqrt[-p]}], \
         f[y]^2 f[y]^(1/3) g[y], -3 x^2 Sqrt[y] + 2 x Sqrt[y]^3 - I y^(5/2)}"
      )
      .unwrap(),
      "{{(a + b)^(-1), Sqrt[a + b], a + b, (a + b)^3}, \
       {x^(-2), 3/x, Sqrt[x], -x, x, 2*x, x^2}, {Pi^(-1), Pi, Pi^2}, \
       {Sqrt[-p], (-p)^(3/2), p}, f[y]^(7/3)*g[y], \
       -3*x^2*Sqrt[y] + 2*x*y^(3/2) - I*y^(5/2)}"
    );
  }

  /// Substituting into a large symbolic product (a third derivative of a
  /// sum of Gaussians) one symbol at a time re-sorts many products of
  /// exponentials; this took seconds while each comparison cloned or
  /// rendered the factors' bases.
  #[test]
  fn partial_substitution_into_a_large_product_is_fast() {
    clear_state();
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "d = t^2 + s^4; \
         w = (E^(-(x - t)^2 s^2/d) + E^(-(x + t)^2 s^2/d) + \
           2 E^(-(x^2 + t^2) s^2/d) Cos[2 x t/d])/Sqrt[d]; \
         h = D[Sqrt[w], {x, 3}]/Sqrt[w] /. t -> 3/10; \
         Max[Abs[Table[(h /. x -> k/10. /. s -> 5/8) - \
           (h /. {x -> k/10., s -> 5/8}), {k, 1, 4}]]] < 10^-10"
      )
      .unwrap(),
      "True"
    );
    assert!(
      start.elapsed() < std::time::Duration::from_secs(60),
      "took {:?}",
      start.elapsed()
    );
  }
}

mod precision_bounds {
  use woxi::interpret;

  // `Block[{$MinPrecision = p, $MaxPrecision = p}, …]` fixes the working
  // precision of arbitrary-precision arithmetic: an iteration keeps all `p`
  // digits instead of losing some at every subtraction.
  #[test]
  fn fixed_precision_iteration_keeps_all_digits() {
    assert_eq!(
      interpret(
        "Block[{$MinPrecision = 30, $MaxPrecision = 30}, ToString /@ NestList[(# + 3/#)/2 &, SetPrecision[3, 30], 4]]"
      )
      .unwrap(),
      "{3.00000000000000000000000000000, 2.00000000000000000000000000000, 1.75000000000000000000000000000, 1.73214285714285714285714285714, 1.73205081001472754050073637703}"
    );
    assert_eq!(
      interpret(
        "Block[{$MinPrecision = 50, $MaxPrecision = 50}, Precision /@ NestList[# - (#^2 - 5)/(2 #) &, SetPrecision[5, 50], 6]]"
      )
      .unwrap(),
      "{50., 50., 50., 50., 50., 50., 50.}"
    );
  }

  #[test]
  fn min_precision_raises_canceling_sums_and_powers() {
    assert_eq!(
      interpret("Block[{$MinPrecision = 40}, Precision[N[Pi, 30] - 3]]")
        .unwrap(),
      "40."
    );
    assert_eq!(
      interpret("Block[{$MinPrecision = 29}, Precision[N[E, 30]^1000]]")
        .unwrap(),
      "29."
    );
    // Already above the bound: unchanged.
    assert_eq!(
      interpret("Block[{$MinPrecision = 25}, Precision[N[E, 30]^1000]]")
        .unwrap(),
      "27."
    );
  }

  #[test]
  fn max_precision_caps_arithmetic_results() {
    assert_eq!(
      interpret(
        "Block[{$MaxPrecision = 20}, Precision /@ {N[Pi, 30] + 1, N[Pi, 30] * 2, N[Pi, 30]^2}]"
      )
      .unwrap(),
      "{20., 20., 19.69897000433602}"
    );
    assert_eq!(
      interpret("Block[{$MaxPrecision = 20}, ToString[N[Pi, 30]^2]]").unwrap(),
      "9.869604401089358619"
    );
    let r = woxi::interpret_with_stdout(
      "Block[{$MaxPrecision = 20}, Precision[N[Pi, 30]]]",
    )
    .unwrap();
    assert_eq!(r.result, "20.");
    assert_eq!(
      r.warnings,
      vec![
        "N::preclg: Requested precision 30 is larger than $MaxPrecision. \
         Using current $MaxPrecision of 20. instead. $MaxPrecision = \
         Infinity specifies that any precision should be allowed."
      ]
    );
  }

  // The digits shown are Ceiling[precision - Log10[mantissa]].
  #[test]
  fn shown_digits_of_fractional_precision() {
    assert_eq!(
      interpret(
        "ToString /@ {9.9`19.6, 1.1`19.4, N[Pi, 19.4], 1.`20, N[Pi, 30]^2}"
      )
      .unwrap(),
      "{9.900000000000000000, 1.1000000000000000000, 3.141592653589793238, \
       1.0000000000000000000, 9.8696044010893586188344909999}"
    );
  }

  #[test]
  fn bounds_leave_machine_numbers_and_defaults_alone() {
    assert_eq!(
      interpret("Block[{$MinPrecision = 40}, Precision[1.5 + 2.5]]").unwrap(),
      "MachinePrecision"
    );
    assert_eq!(
      interpret("Block[{$MinPrecision = 40}, 1]; Precision[N[Pi, 30] - 3]")
        .unwrap(),
      "28.653890848257205"
    );
  }
}

// `x/y/z` is Times[Times[x, y^-1], z^-1]: the inner two-factor product is
// evaluated first, which distributes a sign (`(a + b)/(-2)` is
// `(-a - b)/2`). Found by the differential fuzzer.
#[test]
fn quotient_of_quotient_evaluates_inner_product_first() {
  assert_eq!(
    interpret("ToString[FullForm[(a + b)/(-2)/c]]").unwrap(),
    "Times[Rational[1, 2], Plus[Times[-1, a], Times[-1, b]], Power[c, -1]]"
  );
  assert_eq!(
    interpret("((1 + y)/(-16)/y)^2").unwrap(),
    "(-1 - y)^2/(256*y^2)"
  );
  assert_eq!(interpret("(a + b)/(-2)/c/d").unwrap(), "(-a - b)/(2*c*d)");
  // Numeric chains still fold operator by operator.
  assert_eq!(interpret("N[Pi]/2/3").unwrap(), "0.5235987755982988");
  assert_eq!(interpret("6/2/3").unwrap(), "1");
  assert_eq!(interpret("x/2/3").unwrap(), "x/6");
}

// Wolfram reduces a multiple of Pi/12 in Sec and Csc modulo 2 Pi before
// using a symmetry, and writes Sec[11 Pi/12] as Sqrt[2]*(1 - Sqrt[3]).
#[test]
fn sec_csc_at_twelfths_of_pi() {
  for (input, expected) in [
    ("Sec[Pi/12]", "Sqrt[2]*(-1 + Sqrt[3])"),
    ("Sec[11 Pi/12]", "Sqrt[2]*(1 - Sqrt[3])"),
    ("Sec[13 Pi/12]", "-(Sqrt[2]*(-1 + Sqrt[3]))"),
    ("Sec[23 Pi/12]", "-(Sqrt[2]*(1 - Sqrt[3]))"),
    ("Sec[-Pi/12]", "-(Sqrt[2]*(1 - Sqrt[3]))"),
    ("Sec[-11 Pi/12]", "-(Sqrt[2]*(-1 + Sqrt[3]))"),
    ("Sec[-23 Pi/12]", "Sqrt[2]*(-1 + Sqrt[3])"),
    ("Csc[7 Pi/12]", "-(Sqrt[2]*(1 - Sqrt[3]))"),
    ("Csc[-5 Pi/12]", "Sqrt[2]*(1 - Sqrt[3])"),
    ("Csc[-7 Pi/12]", "-(Sqrt[2]*(-1 + Sqrt[3]))"),
    ("Csc[-Pi/12]", "-(Sqrt[2]*(1 + Sqrt[3]))"),
    ("Sec[-Pi/8]", "Sec[Pi/8]"),
  ] {
    assert_eq!(interpret(input).unwrap(), expected, "{input}");
  }
}

// An arbitrary-precision exponential is promoted to a number with a large
// decimal exponent instead of `Infinity`, and a power past Woxi's own
// arbitrary-precision range is Overflow[]/Underflow[] — it used to be a hard
// "N: format error" or a silent 0. (found by the interpret fuzzer).
mod arbitrary_precision_range {
  use super::*;

  #[test]
  fn exp_of_a_large_bigfloat_is_promoted() {
    assert_eq!(
      interpret("Exp[10.`30^5]").unwrap(),
      "2.806663360426123179318385818571742708536366`24.30102999566398*^43429"
    );
    assert_eq!(
      interpret("Exp[-10.`30^5]").unwrap(),
      "3.5629495653093731210711744187486524`24.30102999566398*^-43430"
    );
  }

  #[test]
  fn powers_past_the_range_overflow_with_a_message() {
    for (code, head, message) in [
      (
        "10^1100329811.`30",
        "Overflow[]",
        "General::ovfl: Overflow occurred in computation.",
      ),
      (
        "10^-1100329811.`30",
        "Underflow[]",
        "General::unfl: Underflow occurred in computation.",
      ),
      (
        "2.`30^(4*10^9)",
        "Overflow[]",
        "General::ovfl: Overflow occurred in computation.",
      ),
    ] {
      clear_state();
      let r = interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, head, "{code}");
      assert_eq!(r.warnings, vec![message.to_string()], "{code}");
    }
  }
}

// A signed precision-tagged or scientific literal releases its `-` before an
// operator that binds tighter than unary minus, like a plain real:
// `-10.`30^2` is `-(10.`30^2)`, not `(-10.`30)^2`. A precision-tagged real
// can head a call. All wolframscript-verified.
#[test]
fn signed_precision_literals_release_the_minus() {
  for (code, expected) in [
    ("-10.`30^10", "-1.`29.*^10"),
    ("Hold[-10.`30^2]", "Hold[-10.`30.^2]"),
    ("Hold[-10``5^2]", "Hold[-10.`6.^2]"),
    ("Hold[-2*^3^2]", "Hold[-2000^2]"),
    ("Hold[-2.`30[x]]", "Hold[-2.`30.[x]]"),
    ("{-1.5`20, a -2.`10}", "{-1.5`20., -2.`10. + a}"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

// A huge integer is assigned and multiplied by a real without a decimal
// round trip of all its digits (quadratic: seconds for 10^8092733, found by
// the interpret fuzzer); the conversion keeps only the leading bits.
#[test]
fn huge_integer_times_real_keeps_its_leading_digits() {
  for (code, expected) in [
    ("x = 10^80000; x * 2.5", "2.5`15.954589770191005*^80000"),
    (
      "(3^5000 + 1) * 1.5`30",
      "6.058496444680733009551295114722627167591747250163964562`30.*^2385",
    ),
    ("(10^500 + 7) * 1.`60", "1.`60.*^500"),
    ("2^100 * 1.5", "1.901475900342344*^30"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

/// Products, quotients, powers and absolute values of arbitrary-precision
/// complex numbers fell back to machine numbers or stayed unevaluated
/// (`(1.`30 + 2.`30 I) (2.1`30 + 0.3`30 I)` was left as a product).
mod complex_arbitrary_precision_arithmetic {
  use super::*;

  #[test]
  fn results_keep_their_precision() {
    for (code, machine) in [
      (
        "(1.`30 + 2.`30 I) (2.1`30 + 0.3`30 I)",
        "(1. + 2. I) (2.1 + 0.3 I)",
      ),
      (
        "(1.`30 + 2.`30 I)/(2.1`30 + 0.3`30 I)",
        "(1. + 2. I)/(2.1 + 0.3 I)",
      ),
      ("(2.1`30 + 0.3`30 I)^-1", "(2.1 + 0.3 I)^-1"),
      ("Sqrt[6] (0.5`30 + 0.5`30 I)", "Sqrt[6] (0.5 + 0.5 I)"),
      ("Abs[0.1`30 + 0.2`30 I]", "Abs[0.1 + 0.2 I]"),
    ] {
      let check = format!(
        "v = {code}; {{NumberQ[v], Precision[v] >= 29, \
         Abs[v - ({machine})] < 10^-12}}"
      );
      assert_eq!(interpret(&check).unwrap(), "{True, True, True}", "{check}");
    }
  }

  #[test]
  fn imaginary_monomials() {
    assert_eq!(
      interpret("(0.5`30 I)^2").unwrap(),
      "-0.25`29.69897000433602"
    );
    assert_eq!(
      interpret("{(0.5`30 I)^3, (0.5`30 I)^-2}").unwrap(),
      "{-0.125`29.522878745280337*I, -4.`29.69897000433602}"
    );
    assert_eq!(interpret("2.5`20 I").unwrap(), "2.5`20.*I");
    assert_eq!(interpret("x (0.5`30 + I)").unwrap(), "(0.5`30. + I)*x");
  }
}

/// `PolynomialForm[p, TraditionalOrder -> False]` typesets the sums of `p`
/// in standard, ascending order; `TraditionalOrder -> True` in the
/// descending one; the default `Automatic` follows the form (ascending in
/// StandardForm, descending in TraditionalForm). The boxes are tagged with
/// the wrapper and its options.
mod polynomial_form_typesetting {
  use super::*;

  #[test]
  fn traditional_order_option() {
    assert_eq!(
      interpret("ToString[TraditionalForm[PolynomialForm[1 + 3 x + x^2, TraditionalOrder -> False]]]").unwrap(),
      "DisplayForm[FormBox[TagBox[RowBox[{1, +, RowBox[{3,  , x}], +, SuperscriptBox[x, 2]}], PolynomialForm[#1, TraditionalOrder -> False] & ], TraditionalForm]]"
    );
    assert_eq!(
      interpret("ToString[TraditionalForm[PolynomialForm[1 + 3 x + x^2]]]")
        .unwrap(),
      "DisplayForm[FormBox[TagBox[RowBox[{SuperscriptBox[x, 2], +, RowBox[{3,  , x}], +, 1}], PolynomialForm], TraditionalForm]]"
    );
    assert_eq!(
      interpret("ToBoxes[PolynomialForm[1 + 3 x + x^2, TraditionalOrder -> True], TraditionalForm]").unwrap(),
      "FormBox[TagBox[RowBox[{SuperscriptBox[x, 2], +, RowBox[{3,  , x}], +, 1}], PolynomialForm[#1, TraditionalOrder -> True] & ], TraditionalForm]"
    );
  }

  /// The box text of the string is FullForm (the tag function as
  /// `Function[PolynomialForm[Slot[1], …]]`), as wolframscript writes it.
  #[test]
  fn traditional_form_string_box_text_is_full_form() {
    assert_eq!(
      interpret("ToString[ToString[TraditionalForm[PolynomialForm[1 + 3 x + x^2, TraditionalOrder -> False]]], InputForm]").unwrap(),
      "\"\\!\\(\\*FormBox[TagBox[RowBox[{\\\"1\\\", \\\"+\\\", RowBox[{\\\"3\\\", \\\" \\\", \\\"x\\\"}], \\\"+\\\", SuperscriptBox[\\\"x\\\", \\\"2\\\"]}], Function[PolynomialForm[Slot[1], Rule[TraditionalOrder, False]]]], TraditionalForm]\\)\""
    );
    assert_eq!(
      interpret(
        "ToString[ToString[TraditionalForm[NumberForm[1.5, 3]]], InputForm]"
      )
      .unwrap(),
      "\"\\!\\(\\*FormBox[TagBox[InterpretationBox[StyleBox[\\\"\\\\\\\"1.5\\\\\\\"\\\", Rule[ShowStringCharacters, False]], 1.5`, Rule[AutoDelete, True]], Function[NumberForm[Slot[1], 3]]], TraditionalForm]\\)\""
    );
    // Displayed, the box expression reads back in OutputForm.
    assert_eq!(
      interpret("ToString[TraditionalForm[NumberForm[1.5, 3]]]").unwrap(),
      "DisplayForm[FormBox[TagBox[InterpretationBox[StyleBox[\"1.5\", ShowStringCharacters -> False], 1.5, AutoDelete -> True], NumberForm[#1, 3] & ], TraditionalForm]]"
    );
  }

  #[test]
  fn standard_form_boxes() {
    assert_eq!(
      interpret("ToBoxes[PolynomialForm[1 + 3 x + x^2]]").unwrap(),
      "TagBox[RowBox[{1, +, RowBox[{3,  , x}], +, SuperscriptBox[x, 2]}], PolynomialForm]"
    );
    assert_eq!(
      interpret(
        "ToBoxes[PolynomialForm[1 + 3 x - x^2, TraditionalOrder -> True]]"
      )
      .unwrap(),
      "TagBox[RowBox[{RowBox[{-, SuperscriptBox[x, 2]}], +, RowBox[{3,  , x}], +, 1}], PolynomialForm[#1, TraditionalOrder -> True] & ]"
    );
    assert_eq!(
      interpret("PolynomialForm[1 + 3 x + x^2]").unwrap(),
      "PolynomialForm[1 + 3*x + x^2]"
    );
  }
}

/// A bracketed product or sum on the right of an operator is a nested
/// `Times`/`Plus` that is evaluated before the outer one, so a machine
/// quotient rounds on its own first (found by the differential fuzzer:
/// `-12*(Pi/-3.7)` gave the flat `-12*Pi/-3.7`'s last digit).
mod bracketed_chain_operand {
  use super::*;

  #[test]
  fn bracketed_right_operand_is_evaluated_first() {
    for (input, expected) in [
      ("-12*(Pi/-3.7)", "10.188949146777706"),
      ("-12*Pi/-3.7", "10.188949146777706"),
      ("Times[-12, Pi, Power[-3.7, -1]]", "10.188949146777707"),
      ("7*(Pi/3.3)", "6.663984416705622"),
      ("Times[7, Times[Pi, Power[3.3, -1]]]", "6.663984416705622"),
      ("x = -12; x*(Pi/-3.7)", "10.188949146777706"),
      ("0.1 + (0.2 + Pi)", "3.4415926535897934"),
      ("a - (b - c)", "a - b + c"),
      ("x/(y/z)", "(x*z)/y"),
      ("10/(4/3.)", "7.5"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}

mod power_of_sum_against_symbol_order {
  use super::*;

  #[test]
  fn fractional_and_negative_exponents_order_by_the_base() {
    for (code, expected) in [
      ("y - Sqrt[x - y]", "-Sqrt[x - y] + y"),
      ("y + Sqrt[x - y]", "Sqrt[x - y] + y"),
      ("y - (x - y)^(3/2)", "-(x - y)^(3/2) + y"),
      ("y - 1/(x - y)", "-(x - y)^(-1) + y"),
      ("y + Sqrt[x - 2 y]", "Sqrt[x - 2*y] + y"),
      ("y + Sqrt[x + y]", "y + Sqrt[x + y]"),
      ("y + Sqrt[x - y + z]", "y + Sqrt[x - y + z]"),
      ("b - Sqrt[a + b]", "b - Sqrt[a + b]"),
      ("z + Sqrt[1 - z^2]", "z + Sqrt[1 - z^2]"),
      ("x + 1/(1 + x)", "x + (1 + x)^(-1)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod listable_scalar_numbers_fold_first {
  use super::*;

  #[test]
  fn numbers_outside_the_lists_combine_before_threading() {
    for (code, expected) in [
      (
        "Plus[-3.4, {6, -1}, 159/49]",
        "{5.844897959183673, -1.1551020408163266}",
      ),
      (
        "Plus[{6, -1}, -3.4, 159/49, {1/3, 2.1}]",
        "{6.178231292517006, 0.9448979591836735}",
      ),
      ("Plus[{0.1}, 0.2, 0.3]", "{0.6}"),
      ("Plus[{{0.1}}, 0.2, 0.3]", "{{0.6}}"),
      ("Plus[0.1, {0.2}, 0.3]", "{0.6000000000000001}"),
      ("Times[0.1, {3.}, 0.7]", "{0.20999999999999996}"),
      ("Plus[1, {a}, 2, b]", "{3 + a + b}"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn unequal_lengths_report_the_folded_numbers() {
    clear_state();
    let result = interpret_with_stdout("Plus[{1, 2}, {3}, 1, 2]").unwrap();
    assert_eq!(result.result, "3 + {3} + {1, 2}");
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "Thread::tdlen: Objects of unequal length in 3 + {1, 2} + {3} \
         cannot be combined."
      )),
      "{:?}",
      result.warnings
    );
  }
}

mod machine_times_arbitrary_precision_complex {
  use super::*;

  #[test]
  fn machine_factor_makes_the_product_machine_precision() {
    for (code, expected) in [
      ("2.*(0.5`30 + 1.1`30*^-7*I)", "1. + 2.2*^-7*I"),
      (
        "(1.5 - 2.*I)*(0.5`30 + 1.1`30*^-7*I)",
        "0.75000022 - 0.999999835*I",
      ),
      ("x*(0.5`30 + 0.25`30*I)*2.", "(1. + 0.5*I)*x"),
      (
        "(1.5 - 2.*I)/(0.5`30 + 0.25`30*I)",
        "0.8000000000000003 - 4.4*I",
      ),
      // Without a machine factor the product keeps its precision, with
      // the parts' errors propagated.
      (
        "(0.5`30 + 0.25`30*I)*(0.5`30 + 0.25`30*I)",
        "0.1875`29.477121254719663 + 0.25`29.69897000433602*I",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

/// A sum, or a power of one, meets a symbol through its greatest term:
/// `E^y` and `a b` order before `x`, and a named constant orders like a
/// symbol (`Pi` before `q`, after `a`).
mod sum_against_symbol_by_greatest_term {
  use super::*;

  #[test]
  fn sort() {
    for (code, expected) in [
      ("Sort[{x, 1 + E^x}]", "{1 + E^x, x}"),
      ("Sort[{x, -1 + E^x}]", "{-1 + E^x, x}"),
      ("Sort[{z, 1 + y^x}]", "{1 + y^x, z}"),
      ("Sort[{y, 1 + y^x}]", "{y, 1 + y^x}"),
      ("Sort[{E^x, 1 + E^x}]", "{E^x, 1 + E^x}"),
      ("Sort[{x, 1 + a b}]", "{1 + a*b, x}"),
      ("Sort[{x^2, 1 + a b}]", "{1 + a*b, x^2}"),
      ("Sort[{b, 1 + a b}]", "{b, 1 + a*b}"),
      ("Sort[{x, 1 + x y}]", "{x, 1 + x*y}"),
      ("Sort[{x, 1 + Sin[x]}]", "{x, 1 + Sin[x]}"),
      ("Sort[{q, 1 + Pi}]", "{1 + Pi, q}"),
      ("Sort[{a, 1 + Pi}]", "{a, 1 + Pi}"),
      ("Sort[{x, (1 + Pi)^2}]", "{(1 + Pi)^2, x}"),
      ("Sort[{x, (1 + E^x)^2}]", "{(1 + E^x)^2, x}"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn plus() {
    for (code, expected) in [
      ("x + (1 + E^y)^2", "(1 + E^y)^2 + x"),
      ("x + (1 + Pi)^2", "(1 + Pi)^2 + x"),
      ("x + a (1 + E^y)^2", "a*(1 + E^y)^2 + x"),
      ("x - (1 + E^y)^2/(2 + E^y)", "-((1 + E^y)^2/(2 + E^y)) + x"),
      ("x + a (1 + y)^2", "x + a*(1 + y)^2"),
      ("z - (1 + y)^2/(2 + y)", "-((1 + y)^2/(2 + y)) + z"),
      (
        "TrigToExp[Tan[x]^2 + x]",
        "-((E^(-I*x) - E^(I*x))^2/(E^(-I*x) + E^(I*x))^2) + x",
      ),
      // Two terms ending in sums, one in a power of a sum.
      (
        "a (c + E^(3 y)) + (b + E^y)^2",
        "(b + E^y)^2 + a*(c + E^(3*y))",
      ),
      ("a (1 + x) + (1 + x)^2", "a*(1 + x) + (1 + x)^2"),
      ("a (2 + x) + (1 + x)^2", "(1 + x)^2 + a*(2 + x)"),
      (
        "TrigToExp[Tan[x]^2 - Sin[3 x]]",
        "-((E^(-I*x) - E^(I*x))^2/(E^(-I*x) + E^(I*x))^2) - \
         I/2*(E^((-3*I)*x) - E^((3*I)*x))",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

/// Two reciprocal powers in a product, one of a sum and one of a symbol,
/// order by their bases as Sort does: the sum's greatest term `y^-1` puts
/// `(1 + y^-1)^-1` first.
mod reciprocal_sum_power_against_reciprocal_symbol {
  use super::*;

  #[test]
  fn times_order() {
    for (code, expected) in [
      ("2/(y*(1 + 1/y))", "2/((1 + y^(-1))*y)"),
      ("1/(y^2 (1 + 1/y)^2)", "1/((1 + y^(-1))^2*y^2)"),
      ("1/(y (1 + a/y))", "1/((1 + a/y)*y)"),
      ("1/(x Sqrt[1 + 1/x])", "1/(Sqrt[1 + x^(-1)]*x)"),
      (
        "4.4/(y*(1 + Pi^2 + 10/(21*y)))",
        "4.4/((1 + Pi^2 + 10/(21*y))*y)",
      ),
      ("1/(y (1 + y))", "1/(y*(1 + y))"),
      ("1/(x (-1 + x))", "1/((-1 + x)*x)"),
      ("1/(x (y + 1/x))", "1/(x*(x^(-1) + y))"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  /// A product holding a sum has no polynomial degree, so a sum led by
  /// one is no early-class sum.
  #[test]
  fn sort_product_with_sum_factor() {
    for (code, expected) in [
      ("Sort[{x, -2 + x (3 + x)}]", "{x, -2 + x*(3 + x)}"),
      ("Sort[{x, -2 + x (3 + y)}]", "{x, -2 + x*(3 + y)}"),
      ("Sort[{y, -2 + x (3 + x)}]", "{-2 + x*(3 + x), y}"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

/// A symbol against a power of a sum holding its negation orders by the
/// sum's top term too: `x*(-1 - x + x^2)^2`, but `(1 - x)^2*x`.
#[test]
fn symbol_against_power_of_sum_with_negated_symbol() {
  for (code, expected) in [
    ("x*(-1 - x + x^2)^2", "x*(-1 - x + x^2)^2"),
    ("x^2 (2 - 3x + x^2)^3", "x^2*(2 - 3*x + x^2)^3"),
    ("x (a - x + x^2)^2", "x*(a - x + x^2)^2"),
    ("x*(1 - x)^2", "(1 - x)^2*x"),
    ("y (x - y)^2", "(x - y)^2*y"),
    ("x Sqrt[1 - x]", "Sqrt[1 - x]*x"),
    ("(x - y)^-1/y", "1/((x - y)*y)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

/// A sum of an arbitrary-precision number and an integer past the machine
/// range overflowed (the integer's f64 value is infinite) and panicked. The
/// precision is that of the absolute error of the small summand relative to
/// the huge one.
mod bigfloat_plus_huge_exact {
  use super::*;

  #[test]
  fn compares_without_panicking() {
    assert_eq!(
      interpret("{N[1/2, 30] + 2^2000 > 0, N[1/2, 30] - 2^2000 < 0}").unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn precision_counts_the_exact_magnitude() {
    // Exact: 632.36102132362637…, 506.57718667531216…
    for (code, exact) in [
      ("Precision[N[1/2, 30] + 2^2000]", 632.361_021_323_626_4),
      ("Precision[N[1/2, 30] - 2^2000]", 632.361_021_323_626_4),
      ("Precision[N[1/2, 30] + 3^1000/7]", 506.577_186_675_312_2),
    ] {
      let got: f64 = interpret(code).unwrap().parse().unwrap();
      assert!((got - exact).abs() < 1e-11, "{code}: {got}");
    }
  }

  #[test]
  fn digits_of_the_sum() {
    assert_eq!(
      interpret("IntegerPart[N[1/2, 30] + 2^2000] == 2^2000").unwrap(),
      "True"
    );
  }

  // The small summand's error and the small result were flushed to 0 at the
  // scale of the huge one.
  #[test]
  fn small_result_of_a_huge_cancellation() {
    assert_eq!(
      interpret(
        "{N[1/2, 30] + 2^2000 - 2^2000, N[1/2, 30] + 10^50 - 10^50, \
         N[10^-400, 30] + 1 - 1}"
      )
      .unwrap(),
      "{0.5`30., 0.5`30., 1.`30.*^-400}"
    );
    assert_eq!(interpret("Precision[N[10^-400, 30] + 1]").unwrap(), "430.");
  }
}

/// Floor, Ceiling and IntegerPart of an arbitrary-precision number past the
/// machine range saturated at the largest i128.
mod rounding_past_machine_range {
  use super::*;

  #[test]
  fn floor_ceiling_integer_part() {
    assert_eq!(
      interpret(
        "x = N[10^400 + 1/2, 450]; {Floor[x] - 10^400, Ceiling[x] - 10^400, \
         IntegerPart[x] - 10^400, Floor[-x] + 10^400, IntegerPart[-x] + \
         10^400, Round[N[10^400 + 1/3, 450]] - 10^400}"
      )
      .unwrap(),
      "{0, 1, 0, -1, 0, 0}"
    );
  }
}

// Curried calls (`g[1][x]`, `f'[x]`) are factors like any call.
mod curried_call_factors {
  use super::*;

  #[test]
  fn equal_curried_factors_merge() {
    assert_eq!(
      interpret(
        "{g[1][x] g[1][x], g[1][x]/g[1][x], g[1][x]^2 g[1][x], \
          f'[x]/(f[x] f'[x]), g[1][x]/(y g[1][x])}"
      )
      .unwrap(),
      "{g[1][x]^2, 1, g[1][x]^3, f[x]^(-1), y^(-1)}"
    );
  }

  // A call against a sum orders by the sum's top term, whatever kind of
  // function either is.
  #[test]
  fn call_against_a_sum_orders_by_its_top_term() {
    assert_eq!(
      interpret(
        "{Cos[x] (1 + g[x]), Log[x] (1 + g[x]), Cos[x] (1 + x), \
          Sin[x] (Cos[x] + Sin[x]), Cos[x y] (y + x q[y]), \
          g[x] (1 + f[x]), Gamma[x] (x + y)}"
      )
      .unwrap(),
      "{Cos[x]*(1 + g[x]), (1 + g[x])*Log[x], (1 + x)*Cos[x], \
       Sin[x]*(Cos[x] + Sin[x]), Cos[x*y]*(y + x*q[y]), \
       (1 + f[x])*g[x], (x + y)*Gamma[x]}"
    );
  }
}

mod i128_min_and_machine_imaginary_powers {
  use super::*;

  // -2^127 is i128::MIN; printing its sign negated it and overflowed.
  #[test]
  fn minimum_integer_prints() {
    assert_eq!(
      interpret("3 - 2^127 I").unwrap(),
      "3 - 170141183460469231731687303715884105728*I"
    );
    assert_eq!(
      interpret("(1 + I)^255").unwrap(),
      "170141183460469231731687303715884105728 - 170141183460469231731687303715884105728*I"
    );
  }

  // A machine imaginary number is complex: its integer powers keep a
  // `0.` part (wolframscript-verified).
  #[test]
  fn machine_imaginary_powers_stay_complex() {
    for (code, expected) in [
      ("(1.5 I)^2", "-2.25 + 0.*I"),
      ("(1.5 I)^3", "0. - 3.375*I"),
      ("2 (1.5 I)^2", "-4.5 + 0.*I"),
      ("(1.5 I)^-2", "-0.4444444444444444 + 0.*I"),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{code}, InputForm]")).unwrap(),
        expected,
        "{code}"
      );
    }
  }
}

mod zero_to_numeric_powers {
  use super::*;

  // wolframscript-verified: the sign of the exponent's real part decides,
  // and the messages show the exponent at machine precision.
  #[test]
  fn values() {
    for (code, expected) in [
      ("0^Pi", "0"),
      ("Power[0, E]", "0"),
      ("0.^Pi", "0."),
      ("0^(Sqrt[2] - 1)", "0"),
      ("0^-Pi", "ComplexInfinity"),
      ("0^(I - Pi)", "ComplexInfinity"),
      ("0^(I + Pi)", "0"),
      ("0^(Pi I)", "Indeterminate"),
      ("0^x", "0^x"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn messages() {
    let result = interpret_with_stdout("0^(1 - Sqrt[2])").unwrap();
    assert_eq!(
      result.warnings,
      vec![
        "                                  -0.4142135623730950\n\
         Power::infy: Infinite expression 0                    encountered."
      ]
    );
    let result = interpret_with_stdout("0^(Pi I)").unwrap();
    assert_eq!(
      result.warnings,
      vec![
        "                                        3.141592653589793 I\n\
         Power::indet: Indeterminate expression 0                    encountered."
      ]
    );
  }

  // `I - Pi` is Plus[I, Times[-1, Pi]]: its real part is -Pi, not 1.
  #[test]
  fn complex_parts_of_a_sum_led_by_i() {
    assert_eq!(
      interpret("Sort[{I - Pi, 1, I + 2}]").unwrap(),
      "{1, 2 + I, I - Pi}"
    );
  }

  #[test]
  fn complex_n_keeps_fractional_precision() {
    assert_eq!(
      interpret("Precision[N[Sqrt[2] + I, $MachinePrecision]]").unwrap(),
      "15.954589770191003"
    );
    assert_eq!(interpret("Precision[N[I + 1/3, 30.5]]").unwrap(), "30.5");
    assert_eq!(
      interpret("ToString[N[I - Pi, $MachinePrecision]]").unwrap(),
      "-3.141592653589793 + 1.000000000000000 I"
    );
  }
}

mod equal_compares_lists_element_by_element {
  use super::*;

  #[test]
  fn one_differing_pair_decides_false_despite_symbolic_elements() {
    clear_state();
    assert_eq!(
      interpret("{15 Degree, -30 Degree} == {Infinity, Infinity}").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("{15 Degree, -30 Degree} != {Infinity, Infinity}").unwrap(),
      "True"
    );
    assert_eq!(interpret("{Degree, x} == {Infinity, y}").unwrap(), "False");
    assert_eq!(
      interpret("Equal[{2 Pi, x}, {Infinity, y}]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("Unequal[{2 Pi, x}, {Infinity, y}]").unwrap(),
      "True"
    );
    assert_eq!(interpret("{x, 1} != {y, 2}").unwrap(), "True");
    assert_eq!(interpret("{{1, x}} == {{2, y}}").unwrap(), "False");
  }

  #[test]
  fn every_pair_equal_decides_true() {
    clear_state();
    assert_eq!(interpret("{x, 1} == {x, 1.}").unwrap(), "True");
    assert_eq!(interpret("{x, 1} != {x, 1.}").unwrap(), "False");
  }

  #[test]
  fn undecided_pairs_without_a_difference_stay_symbolic() {
    clear_state();
    assert_eq!(interpret("{x, 1} == {y, 1}").unwrap(), "{x, 1} == {y, 1}");
    assert_eq!(interpret("{a, b} != {c, d}").unwrap(), "{a, b} != {c, d}");
  }

  #[test]
  fn a_guard_on_symbolic_angles_selects_its_branch() {
    clear_state();
    assert_eq!(
      interpret(
        "g[p : {_, _}] := If[Nor[p == {Infinity, Infinity}, \
         p == {0, Infinity}], \"finite\", \"pole\"]; \
         g[{15 Degree, -30 Degree}]"
      )
      .unwrap(),
      "finite"
    );
  }
}
/// A sum of numeric constants alone (`4 + Sqrt[3]`, `1 + Pi`) has no
/// variable to rank its terms by, so TraditionalForm and TeXForm keep its
/// canonical order instead of moving the number behind the radical; a
/// two-term sum still does not lead with its negative term.
mod constant_sum_order {
  use crate::interpreter_tests::case_helpers::assert_case;

  #[test]
  fn traditional_form_keeps_constant_sum_order() {
    assert_case(
      "ToBoxes[4 + Sqrt[3], TraditionalForm]",
      "FormBox[RowBox[{4, +, SqrtBox[3]}], TraditionalForm]",
    );
    assert_case(
      "ToBoxes[1 + Pi, TraditionalForm]",
      "FormBox[RowBox[{1, +, π}], TraditionalForm]",
    );
    assert_case(
      "ToBoxes[-1 + Sqrt[2], TraditionalForm]",
      "FormBox[RowBox[{SqrtBox[2], -, 1}], TraditionalForm]",
    );
    // A variable term still leads and the number still trails it.
    assert_case(
      "ToBoxes[x + 1 + Sqrt[2], TraditionalForm]",
      "FormBox[RowBox[{x, +, SqrtBox[2], +, 1}], TraditionalForm]",
    );
  }

  #[test]
  fn tex_form_keeps_constant_sum_order() {
    assert_case("ToString[4 + Sqrt[3], TeXForm]", "4+\\sqrt{3}");
    assert_case(
      "ToString[5 Sqrt[3] Pi/(4 + Sqrt[3])^2, TeXForm]",
      "\\frac{5 \\sqrt{3} \\pi }{\\left(4+\\sqrt{3}\\right)^2}",
    );
    assert_case("ToString[-1 + Sqrt[2], TeXForm]", "\\sqrt{2}-1");
    assert_case("ToString[1 - Sqrt[2], TeXForm]", "1-\\sqrt{2}");
    assert_case("ToString[2 + 3 I, TeXForm]", "2+3 i");
  }
}

mod plus_order_scaled_sum_against_product {
  use super::*;

  // A numeric multiple of a sum against a product holding a call orders
  // as `Sort` does. Regression: the sum's terms were compared with the
  // product's factors from the back, putting `(-x + ArcTan[x])/2` first.
  #[test]
  fn as_sort_orders_them() {
    assert_eq!(
      interpret("(-x + ArcTan[x])/2 + x^2 ArcTan[x]").unwrap(),
      "x^2*ArcTan[x] + (-x + ArcTan[x])/2"
    );
    assert_eq!(
      interpret("C[2] Sin[x] + (a + Sin[x])/4").unwrap(),
      "C[2]*Sin[x] + (a + Sin[x])/4"
    );
  }
}

mod plus_order_algebraic_terms_canonical {
  use super::*;

  // Plus is Orderless: purely algebraic terms stand in `Sort` order.
  #[test]
  fn as_sort_orders_them() {
    for (code, expected) in [
      ("Sqrt[-y] - y", "Sqrt[-y] - y"),
      ("Sqrt[1 - y] + a y", "Sqrt[1 - y] + a*y"),
      ("Sqrt[1 - y] + y^2", "Sqrt[1 - y] + y^2"),
      ("(-x + b)/2 + x^2 b", "(b - x)/2 + b*x^2"),
      ("Sqrt[3 - y] + (9 - x) x y^2", "Sqrt[3 - y] + (9 - x)*x*y^2"),
      ("(a + b) E^z + (c + d)/E^z", "(c + d)/E^z + (a + b)*E^z"),
      ("I^n/2 + (-I)^n/2", "(-I)^n/2 + I^n/2"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod times_coefficient_against_power_of_itself {
  use super::*;

  // A coefficient equal to a rational base is one more factor of it.
  #[test]
  fn rational_base() {
    for (code, expected) in [
      ("3/2 (3/2)^n", "(3/2)^(1 + n)"),
      ("5/3 (5/3)^(n^2)", "(5/3)^(1 + n^2)"),
      ("9/4 (3/2)^n", "(2/3)^(-2 - n)"),
      ("2/3 (3/2)^n", "(2/3)^(1 - n)"),
      ("-3/2 (3/2)^n", "-(2/3)^(-1 - n)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // `I` alone folds into a power of `I`; as part of a complex coefficient
  // it does not.
  #[test]
  fn imaginary_unit_base() {
    for (code, expected) in [
      ("I I^n", "I^(1 + n)"),
      ("I x I^n", "I^(1 + n)*x"),
      ("I/2 I^n", "I/2*I^n"),
      ("-I I^n", "-I*I^n"),
      ("2 I I^n", "(2*I)*I^n"),
      ("-I/2 I^n", "(-1/2*I)*I^n"),
      ("2 I^m I^n", "2*I^(m + n)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod times_gaussian_power_split {
  use super::*;

  // A power of a Gaussian rational g u splits off the part of its content
  // g the other number factors share a prime with, as in wolframscript.
  #[test]
  fn shared_prime_part_splits_off() {
    for (code, expected) in [
      ("2 (2 I)^n", "I^n*2^(1 + n)"),
      ("x (2 I)^n/2", "I^n*2^(-1 + n)*x"),
      ("2 (4 I)^n", "I^n*2^(1 + 2*n)"),
      ("(4 I)^n/2", "I^n*2^(-1 + 2*n)"),
      ("(6 I)^n/4", "(3*I)^n*2^(-2 + n)"),
      ("(6 + 6 I)^n/4", "2^(-2 + n)*(3 + 3*I)^n"),
      ("2 (-6 I)^n", "(-3*I)^n*2^(1 + n)"),
      ("(3/2 I)^n 3", "(I/2)^n*3^(1 + n)"),
      ("(3/2 I)^n 2", "(3*I)^n*2^(1 - n)"),
      ("(1/2 + I)^n/2", "(1 + 2*I)^n*2^(-1 - n)"),
      ("(2 + 4 I)^n/4", "(1 + 2*I)^n*2^(-2 + n)"),
      ("(2 I)^n 2^m", "I^n*2^(m + n)"),
      ("I/2 (2 I)^n", "I^(1 + n)*2^(-1 + n)"),
      ("-I/2 (2 I)^n", "-I*I^n*2^(-1 + n)"),
      ("I/2 (-2 I)^n", "I*(-I)^n*2^(-1 + n)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // A coefficient equal to the base, or to its primitive part, is one
  // more factor of it.
  #[test]
  fn coefficient_equal_to_base() {
    for (code, expected) in [
      ("-I (-I)^n", "(-I)^(1 + n)"),
      ("2 I (2 I)^n", "(2*I)^(1 + n)"),
      ("I (2 I)^n", "I^(1 + n)*2^n"),
      ("(1 + I) (2 + 2 I)^n", "(1 + I)^(1 + n)*2^n"),
      ("-I/2 (-2 I)^n", "(-I)^(1 + n)*2^(-1 + n)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn stays_without_a_shared_prime() {
    for (code, expected) in [
      ("3 (2 I)^n", "3*(2*I)^n"),
      ("2 (3 + 4 I)^n", "2*(3 + 4*I)^n"),
      ("-I/2 (-3 I)^n", "(-1/2*I)*(-3*I)^n"),
      ("I (-I)^n", "I*(-I)^n"),
      ("-I I^n", "-I*I^n"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod subtracted_product_is_flat {
  use super::*;

  // `a - b c` is `Plus[a, Times[-1, b, c]]`: the -1 joins the factors.
  #[test]
  fn minus_joins_the_factors() {
    for (code, expected) in [
      ("x - I/2 (2 I)^n", "-I*I^n*2^(-1 + n) + x"),
      (
        "I/2 (-2 I)^n - I/2 (2 I)^n",
        "I*(-I)^n*2^(-1 + n) - I*I^n*2^(-1 + n)",
      ),
      ("1 - 2 3", "-5"),
      ("1 - 2 E^0", "-1"),
      ("1.5 - 2 I", "1.5 - 2.*I"),
      ("a - b c", "a - b*c"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod gaussian_power_canonical_forms {
  use super::*;

  // Powers of different Gaussian bases split by shared primes and
  // primitive parts so that like powers combine.
  #[test]
  fn products_of_gaussian_powers() {
    for (code, expected) in [
      ("(2 I)^n (2 I)^m", "(2*I)^(m + n)"),
      ("(-2 I)^n (-2 I)^m", "(-2*I)^(m + n)"),
      ("(2 I)^n (2 I)", "(2*I)^(1 + n)"),
      ("(2 I)^n (-2 I)^n", "(-I)^n*I^n*2^(2*n)"),
      ("(2 I)^n (3 I)^m", "I^(m + n)*2^n*3^m"),
      ("(2 I)^n (6 I)^m", "(2*I)^(m + n)*3^m"),
      ("(6 I)^n (10 I)^m", "(2*I)^(m + n)*3^n*5^m"),
      ("(1 + I)^n (2 + 2 I)^m", "(1 + I)^(m + n)*2^m"),
      ("(3 I)^n (3 + 3 I)^m", "I^n*(1 + I)^m*3^(m + n)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn imaginary_base_fractional_power() {
    for (code, expected) in [
      ("(2 I)^(1/3)", "(-1)^(1/6)*2^(1/3)"),
      ("2 (2 I)^(1/3)", "2*(-1)^(1/6)*2^(1/3)"),
      ("(-2 I)^(1/3)", "-((-1)^(5/6)*2^(1/3))"),
      ("(I/2)^(1/3)", "(-1)^(1/6)/2^(1/3)"),
      ("(-3 I)^(-2/3)", "(-1)^(1/3)/3^(2/3)"),
      ("(3 I)^(1/2)", "(-1)^(1/4)*Sqrt[3]"),
      ("(3 I)^(-1/2)", "-((-1)^(3/4)/Sqrt[3])"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // Sqrt[w/D] is Sqrt[w]/Sqrt[D], exact when w or its primitive part is
  // a Gaussian square.
  #[test]
  fn gaussian_square_roots() {
    for (code, expected) in [
      ("Sqrt[2 I]", "1 + I"),
      ("Sqrt[2/9 I]", "1/3 + I/3"),
      ("Sqrt[2/3 I]", "(1 + I)/Sqrt[3]"),
      ("Sqrt[-2/3 I]", "(1 - I)/Sqrt[3]"),
      ("Sqrt[I/8]", "(-1)^(1/4)/(2*Sqrt[2])"),
      ("Sqrt[I/2]", "(-1)^(1/4)/Sqrt[2]"),
      ("Sqrt[(3 + 4 I)/2]", "(2 + I)/Sqrt[2]"),
      ("Sqrt[(3 + 4 I)/8]", "(1 + I/2)/Sqrt[2]"),
      ("Sqrt[(5 + 12 I)/3]", "(3 + 2*I)/Sqrt[3]"),
      ("Sqrt[6 + 8 I]", "(2 + I)*Sqrt[2]"),
      ("Sqrt[-3/4 + I]", "1/2 + I"),
      ("Sqrt[1/2 + I/3]", "Sqrt[1/2 + I/3]"),
      ("(2 I)^(3/2)", "-2 + 2*I"),
      ("(2/3 I)^(3/2)", "(-2/3 + (2*I)/3)/Sqrt[3]"),
      ("(6 + 8 I)^(3/2)", "(4 + 22*I)*Sqrt[2]"),
      ("(3 + 4 I)^(-1/2)", "2/5 - I/5"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // Beyond 1 in magnitude a fractional power splits off the base's
  // rational content.
  #[test]
  fn content_splits_off_beyond_one() {
    for (code, expected) in [
      ("(6 + 2 I)^(3/2)", "2*Sqrt[2]*(3 + I)^(3/2)"),
      ("(6 + 2 I)^(1/2)", "Sqrt[6 + 2*I]"),
      ("(2 + 2 I)^(4/3)", "2*(1 + I)^(4/3)*2^(1/3)"),
      ("(6 + 2 I)^(-4/3)", "1/(2*2^(1/3)*(3 + I)^(4/3))"),
      ("(1/2 + I/3)^(4/3)", "(3 + 2*I)^(4/3)/(6*6^(1/3))"),
      ("(1/2 + I/3)^(-3/2)", "(6*Sqrt[6])/(3 + 2*I)^(3/2)"),
      ("(-6 - 2 I)^(3/2)", "2*(-3 - I)^(3/2)*Sqrt[2]"),
      ("(3 + I)^(4/3)", "(3 + I)^(4/3)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod machine_power_rounding {
  use super::*;

  // A power of E is the exponential function, correctly rounded, not a
  // power of E's machine value.
  #[test]
  fn powers_of_e_are_exponentials() {
    for (code, expected) in [
      ("InputForm[N[E^2]]", "InputForm[7.38905609893065]"),
      ("InputForm[N[E^3]]", "InputForm[20.085536923187668]"),
      ("InputForm[N[E^10]]", "InputForm[22026.465794806718]"),
      ("InputForm[N[E^Pi]]", "InputForm[23.140692632779267]"),
      ("InputForm[N[E^E]]", "InputForm[15.154262241479262]"),
      ("InputForm[N[2 E^2]]", "InputForm[14.7781121978613]"),
      ("InputForm[13.9 E^2]", "InputForm[102.70787977513605]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // An inexact real base makes an exact numeric exponent inexact.
  #[test]
  fn inexact_base_numericizes_the_exponent() {
    for (code, expected) in [
      ("InputForm[2.^Pi]", "InputForm[8.824977827076287]"),
      ("InputForm[2.^E]", "InputForm[6.5808859910179205]"),
      ("InputForm[2.5^Sqrt[2]]", "InputForm[3.654030409216537]"),
      ("InputForm[2.^Log[3]]", "InputForm[2.141486063903278]"),
      ("InputForm[2.^(Pi x)]", "InputForm[2.^(Pi*x)]"),
      (
        "InputForm[2.`30^Pi]",
        "InputForm[8.8249778270762876238564296042080015817`29.201820131641885]",
      ),
      ("InputForm[1.`30^Pi]", "InputForm[1.`29.502850127305866]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // A negative machine base: magnitude Exp[b Log[|a|]] for an inexact
  // exponent, the cosine's rounding noise kept, and a unit imaginary
  // part still inexact.
  #[test]
  fn negative_base_principal_value() {
    for (code, expected) in [
      (
        "InputForm[(-2.)^0.5]",
        "InputForm[8.659560562354932*^-17 + 1.414213562373095*I]",
      ),
      (
        "InputForm[(-2.)^Pi]",
        "InputForm[-7.966178303885689 - 3.797398698989752*I]",
      ),
      (
        "InputForm[(-5.)^(-1.3)]",
        "InputForm[-0.07253668093437604 + 0.09983817620906123*I]",
      ),
      (
        "InputForm[(-8.)^(1/3)]",
        "InputForm[1.0000000000000002 + 1.7320508075688772*I]",
      ),
      (
        "InputForm[(-1.)^0.5]",
        "InputForm[6.123233995736766*^-17 + 1.*I]",
      ),
      ("InputForm[(-1.)^(1/2)]", "InputForm[0. + 1.*I]"),
      (
        "InputForm[Sqrt[-2.]]",
        "InputForm[0. + 1.4142135623730951*I]",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // Exp of an accuracy-form zero is 1 at that precision; it used to
  // recurse between Exp and Power until the stack overflowed.
  #[test]
  fn exp_of_accuracy_zero() {
    for (code, expected) in [
      ("InputForm[Exp[0``30]]", "InputForm[1.`30.]"),
      ("InputForm[E^0``30]", "InputForm[1.`30.]"),
      ("InputForm[Exp[0``0.5]]", "InputForm[1.`0.5]"),
      ("InputForm[Exp[0``-3]]", "InputForm[0``-3.]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod power_infy_rational_exponent {
  use super::*;

  fn message(code: &str) -> String {
    let result = interpret_with_stdout(code).unwrap();
    assert_eq!(result.result, "ComplexInfinity", "{code}");
    result.warnings.join("\n")
  }

  // A negative fraction in the superscript is parenthesized, -1/2 is the
  // reciprocal square root, and only an exact -1 is the fraction 1/0.
  #[test]
  fn typesetting() {
    let m = message("0^(-7/5)");
    assert!(m.contains("-(7/5)"), "{m}");
    let m = message("0.^(-3/2)");
    assert!(m.contains("-(3/2)") && m.contains("0. "), "{m}");
    let m = message("0^(-1/2)");
    assert!(m.contains("Sqrt[0]") && m.contains("-------"), "{m}");
    let m = message("0.^(-1.)");
    assert!(m.contains("-1.") && !m.contains("--"), "{m}");
    let m = message("0^(-1)");
    assert!(m.contains(" - encountered"), "{m}");
  }
}

mod factor_vs_sum_topped_by_a_root {
  use super::*;

  // A sum whose top term is a root (exponent between 0 and 1) of the
  // factor's base sorts before the factor.
  #[test]
  fn sum_leads() {
    for (code, expected) in [
      ("y (Sqrt[y] - x)", "(-x + Sqrt[y])*y"),
      ("y (Sqrt[y] + 1)", "(1 + Sqrt[y])*y"),
      ("y^2 (a + Sqrt[y])", "(a + Sqrt[y])*y^2"),
      ("Sqrt[y] (a + Sqrt[y])", "(a + Sqrt[y])*Sqrt[y]"),
      ("y^(1/3) (a + y^(1/4))", "(a + y^(1/4))*y^(1/3)"),
      ("Sqrt[y] (a + b y^(1/3))", "(a + b*y^(1/3))*Sqrt[y]"),
      ("y (a + I Sqrt[y])", "(a + I*Sqrt[y])*y"),
      ("y * -2 * (Sqrt[y] - (x - 42))", "-2*(42 - x + Sqrt[y])*y"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn factor_leads() {
    for (code, expected) in [
      ("y^2 (a + y)", "y^2*(a + y)"),
      ("Sqrt[y] (a + y)", "Sqrt[y]*(a + y)"),
      ("y^(3/2) (a + y)", "y^(3/2)*(a + y)"),
      ("y^2 (a + y^(3/2))", "y^2*(a + y^(3/2))"),
      ("y (z + Sqrt[y])", "y*(Sqrt[y] + z)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod divide_head_and_nested_constant_products {
  use super::*;

  // Divide[a, r] for an exact symbolic a and a machine real r is the
  // operator's Times[a, Power[r, -1]], rounded the same way.
  #[test]
  fn divide_head_matches_the_operator() {
    for (code, expected) in [
      (
        "InputForm[Divide[-46/Pi, 11.7]]",
        "InputForm[-1.2514747661926815]",
      ),
      (
        "InputForm[Divide[1/Pi, 11.7]]",
        "InputForm[0.027205973178101767]",
      ),
      (
        "InputForm[Divide[(42 + Pi)/(Pi - 10), 1.1]]",
        "InputForm[-5.983577444513157]",
      ),
      // Machine numbers still divide once.
      ("InputForm[Divide[7., 10]]", "InputForm[0.7]"),
      ("InputForm[Divide[5, 3.]]", "InputForm[1.6666666666666667]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // A nested product of constants folds its factors in canonical order
  // after the machine real.
  #[test]
  fn nested_constant_product_folds_in_canonical_order() {
    for (code, expected) in [
      (
        "InputForm[Times[Pi/Sqrt[2], 0.1]]",
        "InputForm[0.2221441469079183]",
      ),
      (
        "InputForm[(Pi/Sqrt[2])/10.]",
        "InputForm[0.2221441469079183]",
      ),
      (
        "InputForm[(42 + Pi)/(Pi - 10)/0.7]",
        "InputForm[-9.402764555663532]",
      ),
      (
        "InputForm[((1 + E)/Pi)*0.1]",
        "InputForm[0.11835658656160558]",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // A power of a named constant against a sum of constants orders by the
  // sum's top term.
  #[test]
  fn constant_power_against_constant_sum() {
    for (code, expected) in [
      ("List @@ ((1 + E)/Pi)", "{1 + E, Pi^(-1)}"),
      ("List @@ ((1 + E) Sqrt[Pi])", "{1 + E, Sqrt[Pi]}"),
      ("List @@ ((1 + Sqrt[2])/Pi)", "{1 + Sqrt[2], Pi^(-1)}"),
      ("List @@ ((1 + E)/Catalan)", "{Catalan^(-1), 1 + E}"),
      ("List @@ ((1 + Pi)/Pi)", "{Pi^(-1), 1 + Pi}"),
      ("List @@ ((1 + x)/Pi)", "{Pi^(-1), 1 + x}"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

/// Arbitrary-precision numbers with more than 308 digits: error estimates
/// in powers of ten underflowed in machine arithmetic, and the series for
/// Log and Exp took minutes at hundreds of thousands of digits.
mod precision_past_machine_range {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn propagated_precision() {
    assert_eq!(eval("Precision[1.5`400 * 2.5`400]"), "399.69897000433605");
    assert_eq!(eval("Precision[1.5`400 2.5`400 x]"), "399.69897000433605");
    assert_eq!(eval("Precision[1.5`400 - 1.4`400]"), "398.53760200210104");
    assert_eq!(eval("Accuracy[1.5`400 + 2.5`400 I]"), "399.5352905371428");
    assert_eq!(eval("Precision[1.5`400^1.3`400]"), "399.73823657935355");
    // Below the machine range the estimates are what they were.
    assert_eq!(eval("Precision[1.5`30 * 2.5`30]"), "29.69897000433602");
  }

  #[test]
  fn power_of_two_high_precision_reals() {
    // The result's precision read as infinite, and formatting failed.
    assert_eq!(
      eval("StringTake[ToString[3.7`2000^2.2`2000], 30]"),
      "17.784587354193258550134868680"
    );
    assert_eq!(eval("Head[1.5`400^1.3`400]"), "Real");
  }

  #[test]
  fn fast_log_exp_and_power_agree_with_exact_values() {
    for code in [
      "Log[1.5`3000] - N[Log[3/2], 3000]",
      "Exp[2.25`5000] - N[Exp[9/4], 5000]",
      "Exp[-1234.5`5000] - N[Exp[-2469/2], 5000]",
      "Log[1.0000000001`5000] - N[Log[1 + 10^-10], 5000]",
      "3.7`5000^2.2`5000 - N[(37/10)^(11/5), 5000]",
      "10^1.25`5000 - N[10^(5/4), 5000]",
    ] {
      let r = eval(code);
      assert!(r.starts_with("0``"), "{code}: {r}");
    }
  }

  #[test]
  fn high_precision_log_and_exp_are_fast() {
    let start = std::time::Instant::now();
    assert_eq!(eval("Head[Log[1.5`80000]]"), "Real");
    assert_eq!(eval("Head[Exp[1.5`80000]]"), "Real");
    assert_eq!(eval("Head[10^-15.954589770191003298111`80000]"), "Real");
    assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
  }
}

/// Machine numbers make a power a machine number, and exact-valued powers
/// of arbitrary-precision numbers terminate.
mod mixed_precision_powers {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn a_machine_side_gives_a_machine_power() {
    assert_eq!(eval("1.5`30^1.3"), "1.6940204031852832");
    assert_eq!(eval("1.3^1.5`30"), "1.4822280526288794");
    assert_eq!(eval("1.5`30^2."), "2.25");
    assert_eq!(eval("2.`30^-1."), "0.5");
    assert_eq!(
      eval("(-1.5`30)^1.3"),
      "-0.995720210074859 - 1.3704912949947943*I"
    );
  }

  #[test]
  fn exact_valued_powers_terminate() {
    // astro-float's pow never decided the rounding of an exact result.
    assert_eq!(eval("Head[1.5`30^2.`30]"), "Real");
    assert_eq!(eval("Head[4.`20^1.5`20]"), "Real");
    assert_eq!(eval("Precision[1.5`20^-3.`20]"), "19.375058676940707");
  }

  #[test]
  fn negative_base_with_inexact_exponent() {
    // Exp[y Log[-a]]: an integer-valued exponent is real up to a zero
    // imaginary part, not imaginary.
    assert_eq!(
      eval("(-2.`20)^3.`20"),
      "-8.`19.29418403352299 + 0``18.12263888559426*I"
    );
    assert_eq!(
      eval("{Precision[Re[#]], Precision[Im[#]]} &[(-2.`30)^0.3`20]"),
      "{19.822419191837625, 20.049297211623884}"
    );
    assert_eq!(
      eval("{Precision[Re[#]], Precision[Im[#]]} &[(-2.5`25)^-1.25`20]"),
      "{19.29478935452452, 19.29478935452452}"
    );
  }

  // (-b)^w is b^w (Cos[Pi w] + I Sin[Pi w]), the phase in real arithmetic:
  // the imaginary part of (-2)^0.5`20 carries the error of both factors.
  #[test]
  fn negative_base_phase_in_real_arithmetic() {
    assert_eq!(
      eval("(-2)^0.5`20"),
      "0``19.653365125137856 + 1.41421356237309504880168872420969807857`19.717294090853787*I"
    );
    assert_eq!(
      eval("(-1)^0.5`20"),
      "0``19.803880122969847 + 1.`19.803880122969847*I"
    );
    assert_eq!(
      eval("(-1/2)^0.25`20"),
      "0.59460355750136053335874998528023795764`20.01832408651777 + \
       0.59460355750136053335874998528023795764`20.01832408651777*I"
    );
  }
}

/// Analytic functions of an arbitrary-precision complex number keep its
/// precision, part by part, instead of dropping to machine numbers.
mod arbitrary_precision_complex_functions {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  fn tags(f: &str) -> Vec<f64> {
    let out = eval(&format!(
      "z = {f}[N[3,20] + N[4,25] I]; {{Precision[Re[z]], Precision[Im[z]]}}"
    ));
    out
      .trim_matches(|c| c == '{' || c == '}')
      .split(", ")
      .map(|t| t.parse().unwrap())
      .collect()
  }

  #[test]
  fn part_precisions_follow_wolfram() {
    // wolframscript's tags; it is not correctly rounded in the last bits.
    for (f, want) in [
      ("Exp", [19.52287204086017, 19.52287374402511]),
      ("Sin", [18.676834610013522, 20.36888140783806]),
      ("Cos", [20.368881462342255, 18.67683460890592]),
      ("Sinh", [19.520719052820713, 19.525026740364105]),
      ("Cosh", [19.52502502873486, 19.520720747563193]),
      ("Log", [20.579037974900864, 20.339581767571378]),
    ] {
      let got = tags(f);
      for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-12, "{f}: {got:?} vs {want:?}");
      }
    }
  }

  #[test]
  fn digits_and_zero_parts() {
    assert_eq!(
      eval("Log[N[3,20] + N[4,25] I]"),
      "1.60943791243410037460075933322618763952`20.579037974900864 + \
       0.92729521800161223242851246292242880406`20.33958176757137*I"
    );
    // A part below its own error is a zero of that accuracy.
    assert_eq!(
      eval("Re[Exp[N[1,20] + N[Pi/2,20] I]]"),
      "0``19.369585641066596"
    );
    // A machine part makes the whole computation a machine one.
    assert_eq!(
      eval("Exp[1.`20 + 1.5 I]"),
      "0.19228364988935967 + 2.7114724960648*I"
    );
  }

  #[test]
  fn precision_of_a_complex_number() {
    // log10(|z| / √(e_x² + e_y²)).
    assert_eq!(eval("Precision[N[1,20] + N[2,20] I]"), "20.");
    assert_eq!(eval("Precision[N[3,20] + N[4,25] I]"), "20.221848749577752");
    assert_eq!(eval("Precision[N[1,20] + 2 I]"), "20.34948500216801");
    assert_eq!(eval("Precision[0``20 + N[2,20] I]"), "19.951544993495972");
  }
}

/// Sums, products and powers of arbitrary-precision complex numbers carry
/// each part's error as wolframscript's significance arithmetic does,
/// instead of tagging both parts with the least input precision.
mod arbitrary_precision_complex_arithmetic {
  use super::*;

  fn tags(code: &str) -> Vec<f64> {
    clear_state();
    let out = interpret(&format!(
      "z = {code}; {{Precision[Re[z]], Precision[Im[z]]}}"
    ))
    .unwrap();
    out
      .trim_matches(|c| c == '{' || c == '}')
      .split(", ")
      .map(|t| {
        if t == "Infinity" {
          f64::INFINITY
        } else {
          t.parse().unwrap()
        }
      })
      .collect()
  }

  #[test]
  fn part_precisions_follow_wolfram() {
    let z1 = "(N[1,20] + N[2,20] I)";
    let z2 = "(N[3,20] + N[4,25] I)";
    // wolframscript's tags.
    for (code, want) in [
      (
        format!("{z1} (N[3,20] + N[1,20] I)"),
        [19.0, 19.698970004336026],
      ),
      (
        format!("{z1} 3.`25"),
        [19.999995657076894, 19.999995657076894],
      ),
      (format!("{z1} (3 + I)"), [19.301029995663985, 20.0]),
      (
        format!("{z1}/(N[3,20] + N[1,20] I)"),
        [19.397940008672037, 19.2518119729938],
      ),
      (format!("1/{z1}"), [19.522878745280337, 19.522878745280337]),
      // A square is (a + b)(a - b) + 2 a b I, not z z.
      (format!("{z1}^2"), [19.397940008672045, 19.69897000433602]),
      (
        format!("{z1} {z1}"),
        [19.477121254719663, 19.698970004336026],
      ),
      (format!("{z2}^7"), [19.08566019768895, 18.394014794540386]),
      (format!("{z2}^-3"), [19.236751062328796, 19.016067278350544]),
      (
        format!("{z1}^(1/2)"),
        [20.30102999566398, 19.82390874094432],
      ),
      (
        format!("{z2}^(5/2)"),
        [19.658611318011737, 19.665835776911898],
      ),
      (
        format!("{z1}^N[1/3,20]"),
        [20.132036701552185, 19.68454675526288],
      ),
    ] {
      let got = tags(&code);
      for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-12, "{code}: {got:?} vs {want:?}");
      }
    }
  }

  #[test]
  fn absolute_values_exact_factors_and_complex_exponents() {
    for (code, want) in [
      // |z| is off by (|a| e_a + |b| e_b) / |z|.
      ("Abs[2.`30 - 2.`35 I]", [30.301025652740876, f64::INFINITY]),
      // An exact factor has no error.
      (
        "(3.`30 + 4.`30 I)/(3.`25 - 2.`25 I)/Cosh[3/2]",
        [23.292428376256197, 24.522877297634473],
      ),
      // Complex and inexact exponents are Exp[y Log[z]], with the real
      // logarithm for a real base.
      (
        "0.3`25^(2.`40 + 1.`45 I)",
        [24.336985359604807, 24.62265489256877],
      ),
      (
        "(-0.3`25)^(2.`40 + 1.`45 I)",
        [24.336985359604807, 24.62265489256877],
      ),
      (
        "(0.3`40 (3.`40 + 4.`45 I))^I",
        [39.836373725937676, 39.46908425363374],
      ),
      (
        "2^(1.`20 + 1.`20 I)",
        [19.896571383107794, 19.815984683096833],
      ),
      (
        "E^(1.`20 + 1.`20 I)",
        [19.592200027369927, 19.784602351811653],
      ),
      // An irrational base is numericized at the exponent's precision.
      ("Pi^(0.5`30 I)", [30.160562398238913, 29.778752386035368]),
      (
        "Sqrt[2]^(1.`20 + 2.`25 I)",
        [19.813399397774052, 19.728022037947735],
      ),
    ] {
      let got = tags(code);
      for (g, w) in got.iter().zip(want) {
        assert!(
          (g - w).abs() < 1e-12 || (g.is_infinite() && w.is_infinite()),
          "{code}: {got:?} vs {want:?}"
        );
      }
    }
  }

  #[test]
  fn cancelled_parts_are_zeros_with_an_accuracy() {
    assert_eq!(
      interpret("(1.`20 + 1.`20 I)^2").unwrap(),
      "0``19.397940008672037 + 2.`19.69897000433602*I"
    );
    assert_eq!(
      interpret("(1.`20 + 1.`20 I)(1.`20 - 1.`20 I)").unwrap(),
      "2.`19.69897000433602 + 0``19.397940008672037*I"
    );
  }
}

/// Exact numeric terms join an arbitrary-precision sum as numbers, also
/// beside complex numbers and symbolic terms.
mod arbitrary_precision_sums_with_exact_terms {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn numericized_beside_symbols() {
    assert_eq!(
      eval("x + 3.`30 + Sqrt[2]"),
      "4.4142135623730950488016887242096980785696718753769480731767`30.167732086049 + x"
    );
    assert_eq!(
      eval("x 2.5 + 3.`30 + Pi"),
      "6.1415926535897932384626433832795028841971693993751058209749`30.3111597533879 + 2.5*x"
    );
  }

  #[test]
  fn numericized_beside_complex_numbers() {
    assert_eq!(
      eval("(3.`30 + 1.`30 I) + Cosh[1]"),
      "4.5430806348152437784779056207570616826015291123658637047374`30.18022919042526 + 1.`30.*I"
    );
    // Alone in its part the exact term shows its numericized accuracy:
    // the sum's least plus $MachinePrecision + Log10[2].
    assert_eq!(
      eval("1.`30 I + Pi"),
      "3.1415926535897932384626433832795028841971693993751058209749`46.75276963854912 + 1.`30.*I"
    );
    assert_eq!(
      eval("x + 1.`30 I + Pi"),
      "(3.1415926535897932384626433832795028841971693993751058209749`46.75276963854912 + 1.`30.*I) + x"
    );
    assert_eq!(
      eval("x + y + 3.`30 + Pi + 2.`20 I"),
      "(6.1415926535897932384626433832795028841971693993751058209749`30.311159592666687 + 2.`20.*I) + x + y"
    );
  }

  #[test]
  fn sums_keep_whole_words_below_the_binary_point() {
    // One digit was lost to the integer bits.
    assert_eq!(
      eval(
        "3.`30 + 1.5430806348152437784779056207570616826015291123658637047374`46"
      ),
      "4.5430806348152437784779056207570616826015291123658637047374`30.18022919042526"
    );
    // A lone arbitrary-precision number beside symbols is not re-rounded.
    assert_eq!(
      eval("Plus[3.`30, N[Pi, 50]] + x"),
      "6.1415926535897932384626433832795028841971693993751058209749`30.3111597533879 + x"
    );
  }
}

/// Log of a negative arbitrary-precision real: Pi joins Log[|x|] as an
/// exact term numericized at its accuracy plus $MachinePrecision +
/// Log10[2].
mod log_of_negative_bigfloat {
  use super::*;

  #[test]
  fn imaginary_part_precision() {
    clear_state();
    assert_eq!(
      interpret("Precision[Im[Log[-2.5`20]]]").unwrap(),
      "36.75276963854912"
    );
    assert_eq!(
      interpret("Accuracy[Im[Log[-1000.`30]]]").unwrap(),
      "46.25561976585499"
    );
    assert_eq!(
      interpret("Precision[Sqrt[Log[-2.`400]] + 3.7`30]").unwrap(),
      "30.149515964563506"
    );
  }

  #[test]
  fn minus_one_has_a_zero_real_part() {
    clear_state();
    assert_eq!(
      interpret("Log[-1.`20]").unwrap(),
      "0``20. + 3.1415926535897932384626433832795028841971693993751058209749`36.75276963854912*I"
    );
  }
}

/// `N`, `SetPrecision` and `SetAccuracy` of a complex value share its
/// error evenly between the parts, as wolframscript does.
mod complex_values_at_a_precision {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn n_shares_the_error_between_the_parts() {
    assert_eq!(
      eval("N[1 + 2 I, 20]"),
      "1.`19.80102999566398 + 2.`20.102059991327963*I"
    );
    assert_eq!(
      eval("N[Log[-10^-17 + I/10^40], 10]"),
      "-39.1439465808987766283`10.149120782419166 + 3.1415926535897932385`9.053606045035563*I"
    );
    // A part below the shared error is a zero as accurate as it is small.
    assert_eq!(eval("N[I + 10^-30, 20]"), "0``30. + 1.`20.15051499783199*I");
    assert_eq!(
      eval("N[10^30 + I, 20]"),
      "1.`20.15051499783199*^30 + 0``0*I"
    );
    // An exactly imaginary value keeps the requested precision.
    assert_eq!(
      eval("N[Sqrt[-2], 20]"),
      "1.41421356237309504880168872420969807857`20.*I"
    );
  }

  #[test]
  fn n_takes_a_complex_subexpression_as_one_unit() {
    // wolframscript: 20.10395574252491 and 19.79327702094135 (Woxi's
    // last digit of a tag may differ).
    assert_eq!(
      eval("Round[10^6 Precision /@ ReIm[N[x + Sin[1 + I], 20] - x]]"),
      "{20103956, 19793277}"
    );
  }

  #[test]
  fn n_keeps_exact_gaussian_exponents() {
    assert_eq!(eval("N[x^(1/2 + I), 20]"), "x^(1/2 + I)");
    assert_eq!(eval("N[x^(2 I)]"), "x^(2*I)");
    assert_eq!(eval("SetPrecision[x^(1 + I), 20]"), "x^(1 + I)");
    assert_eq!(eval("N[x^(Sqrt[2] I)]"), "x^(0. + 1.4142135623730951*I)");
  }

  #[test]
  fn set_precision_of_complex_numbers_and_zeros() {
    assert_eq!(
      eval("SetPrecision[f[1 + 2 I], 20]"),
      "f[1.`19.80102999566398 + 2.`20.102059991327963*I]"
    );
    // The machine 2.5 I has an inexact zero real part sharing the error.
    assert_eq!(eval("SetPrecision[2.5 I, 20]"), "2.5`20.15051499783199*I");
    assert_eq!(eval("SetPrecision[2 I, 20]"), "2.`20.*I");
    assert_eq!(
      eval("SetPrecision[{0, 0., 0``5, 1/2}, 20]"),
      "{0, 0, 0, 0.5`20.}"
    );
  }

  #[test]
  fn set_accuracy_of_complex_numbers() {
    assert_eq!(
      eval("SetAccuracy[1 + 2 I, 20]"),
      "1.`20.15051499783199 + 2.`20.451544993495972*I"
    );
    assert_eq!(
      eval("SetAccuracy[2 I, 20]"),
      "0``20.15051499783199 + 2.`20.451544993495972*I"
    );
  }
}

/// Mod of arbitrary-precision reals carries the error through
/// m - n Floor[m/n] instead of falling back to machine numbers.
mod mod_of_arbitrary_precision_reals {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn keeps_arbitrary_precision() {
    assert_eq!(eval("Mod[6.7`20, 2]"), "0.7`19.01902323731343");
    assert_eq!(eval("Mod[-6.7`20, 2]"), "1.3`19.28786854960601");
    assert_eq!(eval("Mod[6.7`20, 2, 1]"), "2.7`19.60528896145816");
    assert_eq!(
      eval("Mod[3.7`20 + E, 2]"),
      "0.41828182845904523536028747135266249776`19.053267273740065"
    );
    // Only the integer part is known: a zero of negative accuracy.
    assert_eq!(eval("Mod[1.`20*^30, 7]"), "0``-10.");
    // A machine number still makes the result machine.
    assert_eq!(eval("Mod[6.7`20, 2.]"), "0.7000000000000002");
  }

  #[test]
  fn gaussian_operands() {
    assert_eq!(eval("Mod[6.7`20 + 2 I, 2]"), "0.7`19.01902323731343");
  }
}

/// An exact Gaussian rational stays exact beside an arbitrary-precision
/// real (regression: `6.7`20 + 2 I` numericized the `2 I`).
mod exact_imaginary_beside_arbitrary_precision {
  use super::*;

  #[test]
  fn stays_exact() {
    clear_state();
    assert_eq!(
      interpret("FullForm[6.7`20 + 2 I]").unwrap(),
      "FullForm[6.7`20. + 2*I]"
    );
    assert_eq!(
      interpret("FullForm[6.7`20 + 1/2 I]").unwrap(),
      "FullForm[6.7`20. + I/2]"
    );
    assert_eq!(interpret("(6.7`20 + 2 I) - 3 I").unwrap(), "6.7`20. - I");
    assert_eq!(
      interpret("(1.5`20 + 2 I) + (1.5`20 - 2 I)").unwrap(),
      "3.`20."
    );
  }
}

/// Inverse trigonometric and hyperbolic functions of arbitrary-precision
/// reals: inside the real domain, at its ends, and off it.
mod inverse_functions_of_arbitrary_precision_reals {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn inside_the_domain() {
    // Regression: ArcSin[0.5`20] was the exact Pi/6 and ArcSin[0.25`20]
    // stayed unevaluated.
    assert_eq!(
      eval("ArcSin[0.5`20]"),
      "0.52359877559829887307710723054658381403`19.95755924967032"
    );
    assert_eq!(eval("Round[10^6 Precision[ArcSin[0.25`20]]]"), "19990617");
    assert_eq!(eval("Round[10^6 Precision[ArcCos[0.25`20]]]"), "20707999");
    // A negative argument loses Log10[1 + 2 Abs[x]] more digits.
    assert_eq!(eval("Round[10^6 Precision[ArcTanh[-0.5`20]]]"), "19614876");
    assert_eq!(eval("Round[10^6 Precision[ArcCoth[-3`20]]]"), "19743915");
  }

  #[test]
  fn at_the_ends_of_the_domain() {
    assert_eq!(eval("ArcCos[1.`20]"), "0``9.84948500216801");
    assert_eq!(eval("Round[10^6 Precision[ArcCos[-1.`20]]]"), "10346635");
    assert_eq!(eval("Round[10^6 Precision[ArcSin[1.`20]]]"), "20196120");
    assert_eq!(eval("Head[ArcCosh[-1.`20] / I]"), "Real");
    assert_eq!(eval("ArcTanh[1.`20]"), "Indeterminate");
  }

  #[test]
  fn off_the_domain() {
    assert_eq!(
      eval("ArcSin[-2.`30]"),
      "-1.5707963267948966192313216916397514420985846996875529104875`46.38927027458099 + 1.3169578969248167086250463473079684440269819714675164797685`30.057102522507666*I"
    );
    assert_eq!(
      eval("ArcCos[3`20]"),
      "1.76274717403908605046521864995958461806`20.2206137658836*I"
    );
    assert_eq!(
      eval("Round[10^6 Precision /@ ReIm[ArcTanh[3`20]]]"),
      "{19965764, 36877708}"
    );
    assert_eq!(
      eval("Round[10^6 Precision /@ ReIm[ArcSech[-0.7`30]]]"),
      "{29805893, 46606555}"
    );
    // Next to 1 the cancellation in 1 - x^2 is resolved.
    assert_eq!(
      eval("Round[10^6 Precision[ArcCosh[0.99999999999999999999`30] / I]]"),
      "10301030"
    );
  }
}

/// A quotient of equal inexact numbers is an inexact 1, not the exact 1 of
/// `x/x` for symbolic `x`.
mod quotient_of_equal_inexact_numbers {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn arbitrary_precision() {
    assert_eq!(eval("(-0.75`10)/(-0.75`10)"), "1.`9.698970004336019");
    assert_eq!(eval("x = 0.75`10; x/x"), "1.`9.698970004336019");
    assert_eq!(
      eval("Round[10^6 Precision[Sin[0.75`10]/Sin[0.75`10]]]"),
      "9793137"
    );
    // Symbolic quotients still cancel exactly.
    assert_eq!(eval("(y + 0.5`10)/(y + 0.5`10)"), "1");
    assert_eq!(eval("x/x"), "1");
  }

  #[test]
  fn machine_coefficients_that_multiply_to_one() {
    // Regression: the empty product `Times[]` was returned.
    assert_eq!(eval("(1.5 y)/(1.5 y)"), "1.");
    assert_eq!(eval("Times[1.5, 0.6666666666666666, y, 1/y]"), "1.");
    assert_eq!(eval("(2.5 x y)/(2.5 x y)"), "1.");
  }

  #[test]
  fn row_reduction_keeps_exact_pivots() {
    assert_eq!(
      eval("RowReduce[{{0.1`20, 0.2`20}, {0.2`20, 0.4`20}}]"),
      "{{1, 2.`20.}, {0, 0}}"
    );
    assert_eq!(
      eval("NullSpace[{{0.1`20, 0.2`20}, {0.2`20, 0.4`20}}]"),
      "{{-0.89442719099991587856366946749251049418`20., 0.44721359549995793928183473374625524709`20.}}"
    );
  }
}

/// Norm and Normalize of real arbitrary-precision vectors and matrices:
/// the exact values' norm at precision Log10[Max[Abs[v]] / Max[error]].
mod norms_of_arbitrary_precision_arrays {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn vector_and_matrix_norms() {
    // Regression: these were machine numbers.
    assert_eq!(
      eval("Norm[{-2.`20, 1}]"),
      "2.23606797749978969640917366873127623544`20."
    );
    assert_eq!(
      eval("Round[10^6 Precision[Norm[{3.`20, 4.`30}]]]"),
      "20124939"
    );
    assert_eq!(eval("Norm[{3.`20, 4.`30}, Infinity] == 4"), "True");
    assert_eq!(
      eval(
        "Round[10^6 Precision /@ {Norm[{{1.`20, 2}, {3, 4.`25}}, 1], Norm[{{1.`20, 2}, {3, 4.`25}}, \"Frobenius\"]}]"
      ),
      "{20602060, 20602060}"
    );
    assert_eq!(eval("Norm[{0``20, 1}]"), "1.`20.");
  }

  #[test]
  fn normalize() {
    assert_eq!(
      eval("Normalize[{-2.`20, 1}]"),
      "{-0.89442719099991587856366946749251049418`20., 0.44721359549995793928183473374625524709`20.}"
    );
    assert_eq!(
      eval("Round[10^6 Precision /@ Normalize[{3.`20, 4.`30}]]"),
      "{20124939, 20124939}"
    );
  }
}

/// `N[expr, p]` of a complex value with a machine number in it is a machine
/// complex number, as N leaves machine reals machine (regression: the
/// machine parts were lifted to precision p with their binary tails).
mod n_of_machine_complex_values {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn stays_machine() {
    assert_eq!(eval("N[1.5 + 2.5 I, 60]"), "1.5 + 2.5*I");
    assert_eq!(
      eval("N[ArcSin[2.], 60]"),
      "1.5707963267948966 - 1.3169578969248166*I"
    );
    assert_eq!(eval("N[Sqrt[-2.], 30]"), "0. + 1.4142135623730951*I");
    assert_eq!(
      eval("N[{1.5 + I, x + 2.5 I}, 30]"),
      "{1.5 + 1.*I, (0. + 2.5*I) + x}"
    );
    assert_eq!(eval("N[(1.5 + 2.5 I) x, 30]"), "(1.5 + 2.5*I)*x");
    assert_eq!(eval("N[1.5`40 + 2.5 I, 30]"), "1.5 + 2.5*I");
    // Exact complex values still go to precision p.
    assert_eq!(
      eval("N[Sqrt[-2], 30]"),
      "1.4142135623730950488016887242096980785696718753769480731767`30.*I"
    );
  }
}

/// Tanh and Coth of an arbitrary-precision real below |x| = 1 lose
/// Log10[2x/Tanh[2x]] digits, as wolframscript computes them; from |x| = 1
/// on, the condition number 2x/Sinh[2x] (regression: Tanh[-0.75`50] had
/// precision 50.15, wolframscript 49.78).
mod tanh_precision_below_one {
  use super::*;

  #[test]
  fn precision() {
    clear_state();
    assert_eq!(
      interpret(
        "Round[10^6 Precision /@ {Tanh[-0.75`50], Tanh[0.5`30], Coth[-0.25`30], Tanh[1.`30], Tanh[1.5`30]}]"
      )
      .unwrap(),
      "{49780628, 29881724, 29965782, 30258501, 30523654}"
    );
  }
}

/// SetPrecision gives the imaginary unit its precision too, and a power of
/// an inexact base to an exact Gaussian-rational exponent keeps the exponent
/// exact (regression: `2.`10^I` numericized `I` and doubled the error).
mod imaginary_unit_and_exact_complex_exponents {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn set_precision_of_i() {
    assert_eq!(eval("SetPrecision[I, 10]"), "1.`10.*I");
    assert_eq!(
      eval("SetPrecision[Pi I, 10]"),
      "3.1415926535897932385`9.698970004336019*I"
    );
    assert_eq!(
      eval("SetPrecision[Log[-5], 10]"),
      "1.60943791243410037460075933322618763952`10.206674227491119 + 3.1415926535897932385`9.698970004336019*I"
    );
    assert_eq!(eval("SetPrecision[{I, -I}, 20]"), "{1.`20.*I, -1.`20.*I}");
  }

  #[test]
  fn exact_complex_exponent() {
    assert_eq!(
      eval("Round[10^6 Precision /@ ReIm[2.`10^I]]"),
      "{10080587, 9919413}"
    );
    assert_eq!(
      eval("Round[10^6 Precision /@ ReIm[SetPrecision[E^(2 I), 10]]]"),
      "{9359511, 10038429}"
    );
    assert_eq!(
      eval("Round[10^6 Precision /@ ReIm[2.`10^(1/2 + I)]]"),
      "{9875939, 9768559}"
    );
    assert_eq!(eval("2.^I"), "0.7692389013639721 + 0.6389612763136348*I");
  }

  #[test]
  fn arbitrary_precision_imaginary_coefficient_display() {
    assert_eq!(eval("SetPrecision[I x, 10]"), "(1.`10.*I)*x");
    assert_eq!(eval("(-2.`10 I) x"), "(-2.`10.*I)*x");
    assert_eq!(eval("(2.`10 I) x/y"), "((2.`10.*I)*x)/y");
    assert_eq!(eval("y + (2.`10 I) x"), "(2.`10.*I)*x + y");
    assert_eq!(eval("(2.`10 I)/x"), "(2.`10.*I)/x");
  }
}

mod arbitrary_precision_numeric_factors {
  use super::*;

  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  // The numeric factors of a product with symbolic ones are multiplied on
  // their own, and an exact factor that is complex without showing I is
  // numericized beside arbitrary-precision numbers.
  #[test]
  fn combine_beside_symbols() {
    assert_eq!(
      eval("InputForm[{Pi 1.`20 x, Sqrt[2] 1.`20 x, (1 + I) 1.`20 x}]"),
      "InputForm[{3.1415926535897932384626433832795028842`20.*x, \
       1.41421356237309504880168872420969807857`20.*x, \
       (1.`20. + 1.`20.*I)*x}]"
    );
    assert_eq!(
      eval("InputForm[{ArcSin[2] 1.`20, (-8)^(1/3) 1.`20}]"),
      "InputForm[{1.5707963267948966192313216916397514421`20. - \
       1.31695789692481670862504634730796844403`20.*I, \
       1.`20. + 1.73205080756887729352744634150587236694`20.*I}]"
    );
  }

  // A precision within a relative 2^-37 of a whole number is written as
  // that number.
  #[test]
  fn near_whole_precision_tags() {
    assert_eq!(
      eval(
        "InputForm[{1.5`10/1.0000001`20, SetPrecision[1.5, 9.999999999928], \
            SetPrecision[1.5, 9.999999999927], 0``19.99999999986971}]"
      ),
      "InputForm[{1.499999850000014999998500000149999985`10., 1.5`10., \
       1.5`9.999999999927, 0``20.}]"
    );
  }

  // A machine complex number built of operator nodes has machine precision.
  #[test]
  fn precision_of_machine_complex() {
    assert_eq!(
      eval("{Precision[(1.7 + 4. I)/2], Precision[1.*^-20/(2.`20 + 4.`25 I)]}"),
      "{MachinePrecision, MachinePrecision}"
    );
  }
}

mod from_digits_symbolic_bases {
  use super::*;

  // Least significant digits first, split at the largest power of two
  // below the count: F(low) + b^h F(high).
  #[test]
  fn symbol_base_splits() {
    clear_state();
    assert_eq!(
      interpret("{FromDigits[{0, -2, 3, 4, 1}, x], FromDigits[{1, 1, 0, 1}, x], FromDigits[Range[8], x], FromDigits[{a, b, c, d, e}, Pi]}").unwrap(),
      "{1 + 4*x + (3 - 2*x)*x^2, 1 + x^2*(1 + x), 8 + 7*x + x^2*(6 + 5*x) + x^4*(4 + 3*x + x^2*(2 + x)), e + d*Pi + a*Pi^4 + Pi^2*(c + b*Pi)}"
    );
  }

  // A number base b with 1 <= |b| and |b|^n < 2^64 nests by Horner's
  // scheme; machine integers always do, larger integers split.
  #[test]
  fn number_bases() {
    clear_state();
    assert_eq!(
      interpret("{FromDigits[{a, b, c}, 3/2], FromDigits[{a, b, c}, 2 + I], FromDigits[{a, b, c}, I], FromDigits[{a, b, c}, 2.5], FromDigits[{a, b, c}, 1/2], FromDigits[{a, b, c}, 2^63], FromDigits[{a, b, c}, 2^21 + 1/2], FromDigits[{a, b, c}, 3*2^20 + 1/2]}").unwrap(),
      "{(3*((3*a)/2 + b))/2 + c, (2 + I)*((2 + I)*a + b) + c, I*(I*a + b) + c, 2.5*(2.5*(0. + a) + b) + c, a/4 + b/2 + c, 85070591730234615865843651857942052864*a + 9223372036854775808*b + c, (4194305*((4194305*a)/2 + b))/2 + c, (39582431182849*a)/4 + (6291457*b)/2 + c}"
    );
    clear_state();
    assert_eq!(
      interpret(
        "{FromDigits[{a, b, c, d}, 0.5], FromDigits[{1, 2, 3, 4, 5}, 1/2]}"
      )
      .unwrap(),
      "{0. + 0.25*(0. + 0.5*(0. + a) + b) + 0.5*(0. + c) + d, 129/16}"
    );
  }
}

mod named_constants_order_like_symbols {
  use super::*;

  #[test]
  fn sum_against_power_of_constant() {
    clear_state();
    assert_eq!(
      interpret("{Sort[{Pi^4, c + b Pi}], Sort[{a E^4, c + b E}], a Pi^4 + Pi^2 (c + b Pi)}").unwrap(),
      "{{Pi^4, c + b*Pi}, {a*E^4, c + b*E}, a*Pi^4 + Pi^2*(c + b*Pi)}"
    );
  }
}

mod complex_signs_and_angles {
  use super::*;

  // Odd and even functions take a canonical sign for a complex coefficient.
  // Terms that merge when the argument is turned leave it as it is.
  #[test]
  fn sign_of_a_complex_argument() {
    clear_state();
    for (input, expected) in [
      (r#"Sin[4 - 3 I]"#, r#"(-I)*Sinh[3 + 4*I]"#),
      (r#"Sin[I (a + b) - z]"#, r#"I*Sinh[a + b + I*z]"#),
      (r#"Sin[I a - 2 b]"#, r#"I*Sinh[a + (2*I)*b]"#),
      (r#"Cos[-I x - 2 y]"#, r#"Cosh[x - (2*I)*y]"#),
      (r#"SinIntegral[4 - 3 I]"#, r#"-SinIntegral[-4 + 3*I]"#),
      (
        r#"Sin[-2 (1 - t) + I (-2 (1 - t) - 2 t)]"#,
        r#"Sin[I*(-2*(1 - t) - 2*t) - 2*(1 - t)]"#,
      ),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{input}, InputForm]")).unwrap(),
        expected,
        "{input}"
      );
    }
  }

  // An angle quantity is its radians; a turn is not an angle here.
  #[test]
  fn trigonometric_functions_of_angle_quantities() {
    clear_state();
    for (input, expected) in [
      (r#"Sin[Quantity[30, "AngularDegrees"]]"#, r#"1/2"#),
      (r#"Cos[Quantity[Pi/3, "Radians"]]"#, r#"1/2"#),
      (r#"Sin[Quantity[2, "HoursOfRightAscension"]]"#, r#"1/2"#),
      (
        r#"Tan[Quantity[45., "AngularDegrees"]]"#,
        r#"0.9999999999999999"#,
      ),
      (
        r#"Sin[Quantity[x, "AngularDegrees"]]"#,
        r#"Sin[(Pi*x)/180]"#,
      ),
      (
        r#"Sin[Quantity[1/4, "Revolutions"]]"#,
        r#"Sin[Quantity[1/4, "Revolutions"]]"#,
      ),
      (
        r#"Sin[Quantity[2, "Meters"]]"#,
        r#"Sin[Quantity[2, "Meters"]]"#,
      ),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{input}, InputForm]")).unwrap(),
        expected,
        "{input}"
      );
    }
  }

  // `Divide` divides once, `/` multiplies by the reciprocal.
  #[test]
  fn quotients_past_the_machine_range() {
    clear_state();
    for (input, expected) in [
      (
        r#"Divide[3.*^200, 7.*^-150]"#,
        r#"4.28571428571428580677365139081064808405085`15.954589770191005*^349"#,
      ),
      (
        r#"3.*^200/7.*^-150"#,
        r#"4.28571428571428589181525252242255170943177`15.954589770191005*^349"#,
      ),
      (
        r#"Divide[2., 1.*^-310]"#,
        r#"2.000000000000006110134499420480272999685`15.954589770191005*^310"#,
      ),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{input}, InputForm]")).unwrap(),
        expected,
        "{input}"
      );
    }
  }
}
