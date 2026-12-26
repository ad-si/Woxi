use super::*;

mod factor_integer {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("FactorInteger[12]").unwrap(), "{{2, 2}, {3, 1}}");
    assert_eq!(
      interpret("FactorInteger[360]").unwrap(),
      "{{2, 3}, {3, 2}, {5, 1}}"
    );
  }

  #[test]
  fn one() {
    // Regression: FactorInteger[1] was returning {} instead of {{1, 1}}
    assert_eq!(interpret("FactorInteger[1]").unwrap(), "{{1, 1}}");
  }

  #[test]
  fn partial_two_arg() {
    // FactorInteger[n, k]: partial factorization pulling out at most k
    // distinct factors — keep the k-1 largest prime powers, combine the rest
    // into one cofactor. Verified against wolframscript.
    // k = 1 never factors.
    assert_eq!(interpret("FactorInteger[60, 1]").unwrap(), "{{60, 1}}");
    // Fewer distinct primes than k → full factorization.
    assert_eq!(
      interpret("FactorInteger[60, 3]").unwrap(),
      "{{2, 2}, {3, 1}, {5, 1}}"
    );
    assert_eq!(
      interpret("FactorInteger[100, 2]").unwrap(),
      "{{2, 2}, {5, 2}}"
    );
    // More distinct primes than k → keep the largest, combine the rest.
    assert_eq!(
      interpret("FactorInteger[60, 2]").unwrap(),
      "{{5, 1}, {12, 1}}"
    );
    assert_eq!(
      interpret("FactorInteger[2*3*5*7, 2]").unwrap(),
      "{{7, 1}, {30, 1}}"
    );
    assert_eq!(
      interpret("FactorInteger[2*3*5*7, 3]").unwrap(),
      "{{5, 1}, {6, 1}, {7, 1}}"
    );
    // Combined exponents are preserved in the kept factor and the cofactor.
    assert_eq!(
      interpret("FactorInteger[2*9*25, 2]").unwrap(),
      "{{5, 2}, {18, 1}}"
    );
    assert_eq!(
      interpret("FactorInteger[2^3*5*7*11, 3]").unwrap(),
      "{{7, 1}, {11, 1}, {40, 1}}"
    );
    // Edge inputs.
    assert_eq!(interpret("FactorInteger[1, 2]").unwrap(), "{{1, 1}}");
    assert_eq!(interpret("FactorInteger[7, 2]").unwrap(), "{{7, 1}}");
    // k = 0 stays unevaluated like wolframscript.
    assert_eq!(
      interpret("FactorInteger[12, 0]").unwrap(),
      "FactorInteger[12, 0]"
    );
  }

  // wolframscript: FactorInteger[0] = {{0, 1}} (0 treated as 0^1) rather
  // than raising an error.
  #[test]
  fn zero() {
    assert_eq!(interpret("FactorInteger[0]").unwrap(), "{{0, 1}}");
  }

  // Unit-numerator rationals must not carry a spurious {1, 1} factor.
  #[test]
  fn unit_numerator_rational() {
    assert_eq!(
      interpret("FactorInteger[1/6]").unwrap(),
      "{{2, -1}, {3, -1}}"
    );
    assert_eq!(interpret("FactorInteger[1/2]").unwrap(), "{{2, -1}}");
    assert_eq!(
      interpret("FactorInteger[1/12]").unwrap(),
      "{{2, -2}, {3, -1}}"
    );
  }

  #[test]
  fn negative() {
    assert_eq!(
      interpret("FactorInteger[-12]").unwrap(),
      "{{-1, 1}, {2, 2}, {3, 1}}"
    );
    assert_eq!(interpret("FactorInteger[-1]").unwrap(), "{{-1, 1}}");
  }

  #[test]
  fn prime() {
    assert_eq!(interpret("FactorInteger[7]").unwrap(), "{{7, 1}}");
    assert_eq!(interpret("FactorInteger[97]").unwrap(), "{{97, 1}}");
  }

  #[test]
  fn prime_power() {
    assert_eq!(interpret("FactorInteger[8]").unwrap(), "{{2, 3}}");
    assert_eq!(interpret("FactorInteger[27]").unwrap(), "{{3, 3}}");
  }

  #[test]
  fn rational() {
    assert_eq!(
      interpret("FactorInteger[2010 / 2011]").unwrap(),
      "{{2, 1}, {3, 1}, {5, 1}, {67, 1}, {2011, -1}}"
    );
    assert_eq!(
      interpret("FactorInteger[12/35]").unwrap(),
      "{{2, 2}, {3, 1}, {5, -1}, {7, -1}}"
    );
    assert_eq!(
      interpret("FactorInteger[-12/35]").unwrap(),
      "{{-1, 1}, {2, 2}, {3, 1}, {5, -1}, {7, -1}}"
    );
  }

  // FactorInteger[n, GaussianIntegers -> True] factors over the Gaussian
  // integers. The leading unit (±1, ±I) appears only when it is not 1, and
  // primes are ordered by real part then imaginary part.
  #[test]
  fn gaussian() {
    // 2 ramifies: 2 = -I (1 + I)^2.
    assert_eq!(
      interpret("FactorInteger[2, GaussianIntegers -> True]").unwrap(),
      "{{-I, 1}, {1 + I, 2}}"
    );
    // p ≡ 1 (mod 4) splits into conjugate primes.
    assert_eq!(
      interpret("FactorInteger[5, GaussianIntegers -> True]").unwrap(),
      "{{-I, 1}, {1 + 2*I, 1}, {2 + I, 1}}"
    );
    // p ≡ 3 (mod 4) is inert (and carries no unit factor).
    assert_eq!(
      interpret("FactorInteger[3, GaussianIntegers -> True]").unwrap(),
      "{{3, 1}}"
    );
    assert_eq!(
      interpret("FactorInteger[7, GaussianIntegers -> True]").unwrap(),
      "{{7, 1}}"
    );
    // Composite: 12 = -1 (1 + I)^4 · 3.
    assert_eq!(
      interpret("FactorInteger[12, GaussianIntegers -> True]").unwrap(),
      "{{-1, 1}, {1 + I, 4}, {3, 1}}"
    );
    // Units accumulate to I for 50 = 2 · 5^2.
    assert_eq!(
      interpret("FactorInteger[50, GaussianIntegers -> True]").unwrap(),
      "{{I, 1}, {1 + I, 2}, {1 + 2*I, 2}, {2 + I, 2}}"
    );
    // An inert prime sorts by real part among split primes:
    // 39 = 3 · 13 gives 2 + 3 I, 3, 3 + 2 I.
    assert_eq!(
      interpret("FactorInteger[39, GaussianIntegers -> True]").unwrap(),
      "{{-I, 1}, {2 + 3*I, 1}, {3, 1}, {3 + 2*I, 1}}"
    );
    // Negative input contributes -1 to the unit (here canceling to 1).
    assert_eq!(
      interpret("FactorInteger[-12, GaussianIntegers -> True]").unwrap(),
      "{{1 + I, 4}, {3, 1}}"
    );
    // GaussianIntegers -> False behaves like the ordinary factorization.
    assert_eq!(
      interpret("FactorInteger[100, GaussianIntegers -> False]").unwrap(),
      "{{2, 2}, {5, 2}}"
    );
  }

  // Regression: inputs beyond 2^53 used to stay unevaluated. Large split
  // primes need a fast sum-of-two-squares decomposition (Cornacchia).
  #[test]
  fn gaussian_big() {
    for (input, expected) in [
      // 10^89 + 81 is a prime ≡ 1 (mod 4).
      (
        "FactorInteger[10^89 + 81, GaussianIntegers -> True]",
        "{{-I, 1}, {132030265880273952462448610462422176060076884 + \
         287346496222912326279069848536662728000002975*I, 1}, \
         {287346496222912326279069848536662728000002975 + \
         132030265880273952462448610462422176060076884*I, 1}}",
      ),
      // Large ramified exponents: 10^30 = 2^30 5^30.
      (
        "FactorInteger[10^30, GaussianIntegers -> True]",
        "{{1 + I, 60}, {1 + 2*I, 30}, {2 + I, 30}}",
      ),
      // Large inert primes (2^61 - 1 and 2^31 - 1 are ≡ 3 (mod 4)).
      (
        "FactorInteger[(2^61 - 1) (2^31 - 1), GaussianIntegers -> True]",
        "{{2147483647, 1}, {2305843009213693951, 1}}",
      ),
      // Negative input with several large split primes.
      (
        "FactorInteger[-(10^40 + 1), GaussianIntegers -> True]",
        "{{-1, 1}, {1 + 4*I, 1}, {4 + I, 1}, {240 + 2239*I, 1}, \
         {588 + 2353*I, 1}, {2239 + 240*I, 1}, {2353 + 588*I, 1}, \
         {472863913440 + 4415592925759*I, 1}, \
         {4415592925759 + 472863913440*I, 1}}",
      ),
      // A Gaussian integer whose norm exceeds 2^53.
      (
        "FactorInteger[(10^12 + 3) + (10^13 + 7) I]",
        "{{-I, 1}, {1 + I, 1}, {799 + 2776*I, 1}, \
         {1398812666 + 2023649611*I, 1}}",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    // The factors multiply back to the input.
    assert_eq!(
      interpret(
        "Table[Times @@ (#[[1]]^#[[2]] & /@ \
         FactorInteger[n, GaussianIntegers -> True]) == n, \
         {n, {10^89 + 81, -2^70 3^5, 12345678901234567890}}]"
      )
      .unwrap(),
      "{True, True, True}"
    );
  }

  // A Gaussian integer argument factors over ℤ[i] directly, without the
  // GaussianIntegers option.
  #[test]
  fn gaussian_integer_arguments() {
    for (input, expected) in [
      // Already a Gaussian prime
      ("FactorInteger[2 + I]", "{{2 + I, 1}}"),
      // 10 + 5 I = -I (1 + 2 I) (2 + I)^2
      (
        "FactorInteger[10 + 5*I]",
        "{{-I, 1}, {1 + 2*I, 1}, {2 + I, 2}}",
      ),
      // A pure prime power with unit 1: (2 + I)^4
      ("FactorInteger[-7 + 24*I]", "{{2 + I, 4}}"),
      // The ramified prime and a split prime
      (
        "FactorInteger[4 + 2*I]",
        "{{-I, 1}, {1 + I, 2}, {2 + I, 1}}",
      ),
      // ... plus an inert prime
      (
        "FactorInteger[9 + 3*I]",
        "{{-I, 1}, {1 + I, 1}, {1 + 2*I, 1}, {3, 1}}",
      ),
      // Units factor as themselves
      ("FactorInteger[I]", "{{I, 1}}"),
      ("FactorInteger[-I]", "{{-I, 1}}"),
      ("FactorInteger[-1 - I]", "{{-1, 1}, {1 + I, 1}}"),
      // A real-valued complex input reduces to ordinary factorization
      ("FactorInteger[100 + 0*I]", "{{2, 2}, {5, 2}}"),
      ("FactorInteger[3 + 0*I]", "{{3, 1}}"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // Unknown options on the Factor family emit `optx` and stay
  // unevaluated instead of raising an argument error.
  #[test]
  fn factor_unknown_option_emits_optx() {
    let result = woxi::interpret_with_stdout("Factor[x, Foo -> 1]").unwrap();
    assert_eq!(result.result, "Factor[x, Foo -> 1]");
    assert!(
      result.warnings.iter().any(|w| w
        .contains("Factor::optx: Unknown option Foo in Factor[x, Foo -> 1].")),
      "expected optx, got {:?}",
      result.warnings
    );
  }
}

mod divisible {
  use super::*;

  #[test]
  fn divisible_true() {
    assert_eq!(interpret("Divisible[10, 2]").unwrap(), "True");
    assert_eq!(interpret("Divisible[15, 3]").unwrap(), "True");
    assert_eq!(interpret("Divisible[15, 5]").unwrap(), "True");
    assert_eq!(interpret("Divisible[100, 10]").unwrap(), "True");
  }

  #[test]
  fn divisible_false() {
    assert_eq!(interpret("Divisible[10, 3]").unwrap(), "False");
    assert_eq!(interpret("Divisible[7, 2]").unwrap(), "False");
    assert_eq!(interpret("Divisible[11, 5]").unwrap(), "False");
  }

  #[test]
  fn divisible_by_one() {
    assert_eq!(interpret("Divisible[5, 1]").unwrap(), "True");
    assert_eq!(interpret("Divisible[0, 1]").unwrap(), "True");
  }

  #[test]
  fn divisible_zero() {
    assert_eq!(interpret("Divisible[0, 5]").unwrap(), "True");
  }

  #[test]
  fn divisible_non_integer() {
    // Wolfram returns unevaluated for non-exact numbers
    assert_eq!(interpret("Divisible[5.5, 2]").unwrap(), "Divisible[5.5, 2]");
    assert_eq!(
      interpret("Divisible[10, 2.5]").unwrap(),
      "Divisible[10, 2.5]"
    );
  }

  #[test]
  fn divisible_division_by_zero() {
    let r = woxi::interpret_with_stdout("Divisible[5, 0]").unwrap();
    assert_eq!(r.result, "Divisible[5, 0]");
    assert_eq!(
      r.warnings,
      vec![
        "Divisible::divz: The argument 0 in Divisible[5, 0] should be nonzero."
      ]
    );
  }

  // Divisible is Listable: it threads over list arguments (and nested lists),
  // broadcasting a scalar argument.
  #[test]
  fn divisible_listable() {
    assert_eq!(
      interpret("Divisible[{6, 7, 8}, 2]").unwrap(),
      "{True, False, True}"
    );
    assert_eq!(
      interpret("Divisible[12, {2, 3, 5}]").unwrap(),
      "{True, True, False}"
    );
    assert_eq!(
      interpret("Divisible[{6, 12}, {2, 4}]").unwrap(),
      "{True, True}"
    );
    assert_eq!(
      interpret("Divisible[{{1, 2}, {3, 4}}, 2]").unwrap(),
      "{{False, True}, {False, True}}"
    );
  }

  // Divisible accepts exact rationals: a/b need only be an integer.
  #[test]
  fn divisible_rationals() {
    assert_eq!(interpret("Divisible[3/2, 1/2]").unwrap(), "True");
    assert_eq!(interpret("Divisible[5/2, 1/2]").unwrap(), "True");
    assert_eq!(interpret("Divisible[1/3, 1/2]").unwrap(), "False");
  }

  #[test]
  fn divisible_attributes() {
    assert_eq!(
      interpret("Attributes[Divisible]").unwrap(),
      "{Listable, Protected, ReadProtected}"
    );
  }

  // A non-exact (Real) argument stays unevaluated and emits Divisible::exact.
  #[test]
  fn divisible_exact_message() {
    assert_eq!(
      interpret("Divisible[12.0, 4]").unwrap(),
      "Divisible[12., 4]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Divisible::exact: Argument 12. in Divisible[12., 4] is not an exact number."
      )),
      "expected exact message, got {msgs:?}"
    );
  }
}

mod fibonacci_builtin {
  use super::*;

  #[test]
  fn fibonacci_zero() {
    assert_eq!(interpret("Fibonacci[0]").unwrap(), "0");
  }

  #[test]
  fn fibonacci_one() {
    assert_eq!(interpret("Fibonacci[1]").unwrap(), "1");
  }

  #[test]
  fn fibonacci_small() {
    assert_eq!(interpret("Fibonacci[9]").unwrap(), "34");
    assert_eq!(interpret("Fibonacci[10]").unwrap(), "55");
  }

  #[test]
  fn fibonacci_negative() {
    assert_eq!(interpret("Fibonacci[-1]").unwrap(), "1");
    assert_eq!(interpret("Fibonacci[-2]").unwrap(), "-1");
    assert_eq!(interpret("Fibonacci[-3]").unwrap(), "2");
    assert_eq!(interpret("Fibonacci[-4]").unwrap(), "-3");
  }

  #[test]
  fn fibonacci_symbolic() {
    assert_eq!(interpret("Fibonacci[x]").unwrap(), "Fibonacci[x]");
  }

  // Real arguments use the analytic continuation
  // Fibonacci[x] = (phi^x - Cos[pi x] phi^-x)/Sqrt[5].
  #[test]
  fn fibonacci_real_argument() {
    assert_eq!(interpret("Fibonacci[2.0]").unwrap(), "1.");
    assert_eq!(interpret("Fibonacci[3.0]").unwrap(), "2.");
    assert_eq!(interpret("Fibonacci[2.5]").unwrap(), "1.4893065462657091");
    assert_eq!(interpret("Fibonacci[0.5]").unwrap(), "0.5688644810057831");
    assert_eq!(interpret("Fibonacci[-0.5]").unwrap(), "0.35157758425414287");
    // N[Fibonacci[1/2]] numericizes the index, then evaluates.
    assert_eq!(
      interpret("N[Fibonacci[1/2]]").unwrap(),
      "0.5688644810057831"
    );
  }

  // LucasL[x] = phi^x + Cos[pi x] phi^-x for real arguments.
  #[test]
  fn lucas_l_real_argument() {
    assert_eq!(interpret("LucasL[0.5]").unwrap(), "1.272019649514069");
    assert_eq!(interpret("N[LucasL[1/2]]").unwrap(), "1.272019649514069");
  }

  #[test]
  fn fibonacci_polynomial_n_one() {
    // F_1(x) = 1
    assert_eq!(interpret("Fibonacci[1, x]").unwrap(), "1");
  }

  #[test]
  fn fibonacci_polynomial_n_zero() {
    // F_0(x) = 0
    assert_eq!(interpret("Fibonacci[0, x]").unwrap(), "0");
  }

  #[test]
  fn fibonacci_polynomial_small() {
    // F_2(x) = x; F_3(x) = 1 + x^2; F_4(x) = 2 x + x^3
    assert_eq!(interpret("Fibonacci[2, x]").unwrap(), "x");
    assert_eq!(interpret("Fibonacci[3, x]").unwrap(), "1 + x^2");
    assert_eq!(interpret("Fibonacci[4, x]").unwrap(), "2*x + x^3");
  }

  #[test]
  fn fibonacci_polynomial_six() {
    // F_6(x) = 3 x + 4 x^3 + x^5
    assert_eq!(interpret("Fibonacci[6, x]").unwrap(), "3*x + 4*x^3 + x^5");
  }

  #[test]
  fn fibonacci_polynomial_ten() {
    // F_10(x) = 5 x + 20 x^3 + 21 x^5 + 8 x^7 + x^9
    assert_eq!(
      interpret("Fibonacci[10, x]").unwrap(),
      "5*x + 20*x^3 + 21*x^5 + 8*x^7 + x^9"
    );
  }

  #[test]
  fn fibonacci_polynomial_at_one_matches_fibonacci() {
    // Fibonacci[n, 1] == Fibonacci[n]
    assert_eq!(interpret("Fibonacci[10, 1]").unwrap(), "55");
  }

  #[test]
  fn fibonacci_polynomial_at_two() {
    // Fibonacci[5, 2] = 29 (Pell numbers)
    assert_eq!(interpret("Fibonacci[5, 2]").unwrap(), "29");
  }

  #[test]
  fn fibonacci_polynomial_negative_index() {
    // F_{-n}(x) = (-1)^{n+1} F_n(x)
    // F_{-3}(x) = F_3(x) = 1 + x^2
    assert_eq!(interpret("Fibonacci[-3, x]").unwrap(), "1 + x^2");
  }
}

mod lucas_l_builtin {
  use super::*;

  #[test]
  fn lucas_small() {
    assert_eq!(interpret("LucasL[0]").unwrap(), "2");
    assert_eq!(interpret("LucasL[1]").unwrap(), "1");
    assert_eq!(interpret("LucasL[10]").unwrap(), "123");
  }

  // L_{-n} = (-1)^n L_n.
  #[test]
  fn lucas_negative_index() {
    assert_eq!(interpret("LucasL[-1]").unwrap(), "-1");
    assert_eq!(interpret("LucasL[-2]").unwrap(), "3");
    assert_eq!(interpret("LucasL[-3]").unwrap(), "-4");
    assert_eq!(interpret("LucasL[-4]").unwrap(), "7");
    assert_eq!(interpret("LucasL[-10]").unwrap(), "123");
  }

  #[test]
  fn lucas_negative_index_table() {
    assert_eq!(
      interpret("Table[LucasL[-n], {n, 1, 8}]").unwrap(),
      "{-1, 3, -4, 7, -11, 18, -29, 47}"
    );
  }

  // Large negative index still uses big-integer arithmetic.
  #[test]
  fn lucas_large_negative_index() {
    assert_eq!(interpret("LucasL[-100]").unwrap(), "792070839848372253127");
  }

  #[test]
  fn lucas_polynomial_small() {
    assert_eq!(interpret("LucasL[0, x]").unwrap(), "2");
    assert_eq!(interpret("LucasL[1, x]").unwrap(), "x");
    assert_eq!(interpret("LucasL[5, 3]").unwrap(), "393");
  }

  // L_{-n}(x) = (-1)^n L_n(x).
  #[test]
  fn lucas_polynomial_negative_index() {
    assert_eq!(interpret("LucasL[-1, x]").unwrap(), "-x");
    assert_eq!(interpret("LucasL[-2, x]").unwrap(), "2 + x^2");
    assert_eq!(interpret("LucasL[-3, x]").unwrap(), "-3*x - x^3");
    assert_eq!(interpret("LucasL[-5, 3]").unwrap(), "-393");
  }

  #[test]
  fn lucas_symbolic_unevaluated() {
    assert_eq!(interpret("LucasL[n]").unwrap(), "LucasL[n]");
  }

  // Regression: a rational argument left the polynomial terms un-summed
  // (LucasL[4, 1/3] -> 20/9 + 19/81); the value must fold to a single
  // rational matching wolframscript.
  #[test]
  fn lucas_polynomial_rational_argument() {
    assert_eq!(interpret("LucasL[4, 1/3]").unwrap(), "199/81");
    assert_eq!(interpret("LucasL[5, 1/2]").unwrap(), "101/32");
    assert_eq!(interpret("LucasL[6, 1/2]").unwrap(), "297/64");
    assert_eq!(interpret("LucasL[-3, 1/2]").unwrap(), "-13/8");
  }
}

mod catalan_number_builtin {
  use super::*;

  #[test]
  fn non_negative() {
    assert_eq!(interpret("CatalanNumber[0]").unwrap(), "1");
    assert_eq!(interpret("CatalanNumber[1]").unwrap(), "1");
    assert_eq!(interpret("CatalanNumber[5]").unwrap(), "42");
    assert_eq!(interpret("CatalanNumber[10]").unwrap(), "16796");
  }

  #[test]
  fn large_result_uses_bigint_no_overflow() {
    // Regression: CatalanNumber[100] (57 digits) used to panic with i128
    // overflow. Exact value matches wolframscript.
    assert_eq!(
      interpret("CatalanNumber[100]").unwrap(),
      "896519947090131496687170070074100632420837521538745909320"
    );
    assert_eq!(
      interpret("IntegerLength[CatalanNumber[200]]").unwrap(),
      "117"
    );
  }

  // The analytic continuation collapses at negative integers:
  // CatalanNumber[-1] = -1 and CatalanNumber[-n] = 0 for n >= 2.
  #[test]
  fn negative_index() {
    assert_eq!(interpret("CatalanNumber[-1]").unwrap(), "-1");
    assert_eq!(interpret("CatalanNumber[-2]").unwrap(), "0");
    assert_eq!(interpret("CatalanNumber[-3]").unwrap(), "0");
    assert_eq!(interpret("CatalanNumber[-100]").unwrap(), "0");
  }

  #[test]
  fn negative_index_table() {
    assert_eq!(
      interpret("Table[CatalanNumber[-n], {n, 1, 6}]").unwrap(),
      "{-1, 0, 0, 0, 0, 0}"
    );
  }

  #[test]
  fn symbolic_unevaluated() {
    assert_eq!(interpret("CatalanNumber[n]").unwrap(), "CatalanNumber[n]");
  }

  // A real index evaluates numerically. An integer-valued real gives the
  // exact integer rounded to a machine real (not the unevaluated form);
  // negative integer-valued reals follow the same collapse as exact ones.
  // Verified against wolframscript.
  #[test]
  fn integer_valued_real_index() {
    assert_eq!(interpret("CatalanNumber[3.0]").unwrap(), "5.");
    assert_eq!(interpret("CatalanNumber[5.0]").unwrap(), "42.");
    assert_eq!(interpret("CatalanNumber[0.0]").unwrap(), "1.");
    assert_eq!(interpret("CatalanNumber[10.0]").unwrap(), "16796.");
    assert_eq!(interpret("CatalanNumber[-1.0]").unwrap(), "-1.");
    assert_eq!(interpret("CatalanNumber[-2.0]").unwrap(), "0.");
  }
}

mod euler_phi {
  use super::*;

  #[test]
  fn basic_values() {
    assert_eq!(interpret("EulerPhi[1]").unwrap(), "1");
    assert_eq!(interpret("EulerPhi[10]").unwrap(), "4");
    assert_eq!(interpret("EulerPhi[12]").unwrap(), "4");
    assert_eq!(interpret("EulerPhi[100]").unwrap(), "40");
  }

  #[test]
  fn prime_argument() {
    // EulerPhi[p] = p - 1 for prime p
    assert_eq!(interpret("EulerPhi[7]").unwrap(), "6");
  }

  #[test]
  fn zero() {
    assert_eq!(interpret("EulerPhi[0]").unwrap(), "0");
  }

  #[test]
  fn negative_integers() {
    // EulerPhi[-n] == EulerPhi[n]
    assert_eq!(interpret("EulerPhi[-1]").unwrap(), "1");
    assert_eq!(interpret("EulerPhi[-12]").unwrap(), "4");
    assert_eq!(interpret("EulerPhi[-11] == EulerPhi[11]").unwrap(), "True");
  }

  // Concrete non-integer arguments emit ::int like wolframscript;
  // symbolic arguments stay silent.
  #[test]
  fn non_integer_emits_int_message() {
    clear_state();
    assert_eq!(interpret("EulerPhi[1/2]").unwrap(), "EulerPhi[1/2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "EulerPhi::int: Integer expected at position 1 in EulerPhi[1/2]."
      )),
      "got {msgs:?}"
    );
    clear_state();
    assert_eq!(interpret("EulerPhi[x]").unwrap(), "EulerPhi[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "symbolic arg should stay silent: {msgs:?}");
  }

  // StirlingS1/StirlingS2 emit position-specific ::intnm for concrete
  // arguments that are not non-negative machine integers, matching
  // wolframscript; symbolic arguments stay silent.
  #[test]
  fn stirling_intnm_messages() {
    for (call, pos) in [
      ("StirlingS1[-1, 2]", 1),
      ("StirlingS1[2, -1]", 2),
      ("StirlingS2[-1, 2]", 1),
      ("StirlingS2[2, -1]", 2),
      ("StirlingS1[1/2, 2]", 1),
    ] {
      let fname = &call[..10];
      let msg = format!(
        "{fname}::intnm: Non-negative machine-sized integer expected at position {pos} in {call}."
      );
      clear_state();
      assert_eq!(interpret(call).unwrap(), call);
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(&msg)),
        "expected {msg:?} for {call}, got {msgs:?}"
      );
    }
    // Symbolic arguments stay silent and the values still compute
    clear_state();
    assert_eq!(interpret("StirlingS1[n, 2]").unwrap(), "StirlingS1[n, 2]");
    assert_eq!(
      woxi::get_captured_messages_raw(),
      [] as [std::string::String; 0]
    );
    assert_eq!(interpret("StirlingS1[5, 2]").unwrap(), "-50");
    assert_eq!(interpret("StirlingS2[5, 2]").unwrap(), "15");
  }

  #[test]
  fn list_argument() {
    assert_eq!(
      interpret("EulerPhi[{1, 2, 3, 4, 5}]").unwrap(),
      "{1, 1, 2, 2, 4}"
    );
  }

  #[test]
  fn big_integer_argument() {
    // EulerPhi[40!] exceeds i128 and requires BigInt arithmetic.
    assert_eq!(
      interpret("EulerPhi[40!]").unwrap(),
      "121343746763281707274905415180804423680000000000"
    );
  }
}

mod integer_exponent {
  use super::*;

  #[test]
  fn default_base_is_10() {
    // Regression: IntegerExponent[n] used to use base 2 instead of 10.
    assert_eq!(interpret("IntegerExponent[100]").unwrap(), "2");
    assert_eq!(interpret("IntegerExponent[1000]").unwrap(), "3");
  }

  #[test]
  fn with_base() {
    assert_eq!(interpret("IntegerExponent[40, 2]").unwrap(), "3");
    assert_eq!(interpret("IntegerExponent[125, 5]").unwrap(), "3");
  }

  #[test]
  fn big_integer() {
    // Regression: IntegerExponent[100!, 10] used to return unevaluated
    // because the factorial overflows i128.
    assert_eq!(interpret("IntegerExponent[100!, 10]").unwrap(), "24");
  }

  #[test]
  fn zero_gives_infinity() {
    assert_eq!(interpret("IntegerExponent[0, 2]").unwrap(), "Infinity");
  }

  // A base that is not an integer greater than 1 emits IntegerExponent::ibase
  // and stays unevaluated (matching wolframscript).
  #[test]
  fn invalid_base_stays_unevaluated() {
    assert_eq!(
      interpret("IntegerExponent[12, 1]").unwrap(),
      "IntegerExponent[12, 1]"
    );
    assert_eq!(
      interpret("IntegerExponent[12, 0]").unwrap(),
      "IntegerExponent[12, 0]"
    );
    assert_eq!(
      interpret("IntegerExponent[12, -2]").unwrap(),
      "IntegerExponent[12, -2]"
    );
    assert_eq!(
      interpret("IntegerExponent[12, 3/2]").unwrap(),
      "IntegerExponent[12, 3/2]"
    );
  }

  // The invalid-base check runs before the n == 0 short-circuit, so this is
  // ibase rather than Infinity.
  #[test]
  fn invalid_base_beats_zero() {
    assert_eq!(
      interpret("IntegerExponent[0, 1]").unwrap(),
      "IntegerExponent[0, 1]"
    );
  }
}

mod integer_length {
  use super::*;

  #[test]
  fn integer_length_basic() {
    assert_eq!(interpret("IntegerLength[12345]").unwrap(), "5");
    assert_eq!(interpret("IntegerLength[0]").unwrap(), "0");
    assert_eq!(interpret("IntegerLength[1]").unwrap(), "1");
    assert_eq!(interpret("IntegerLength[-99]").unwrap(), "2");
  }

  #[test]
  fn integer_length_base() {
    assert_eq!(interpret("IntegerLength[255, 16]").unwrap(), "2");
    assert_eq!(interpret("IntegerLength[100, 10]").unwrap(), "3");
    assert_eq!(interpret("IntegerLength[255, 2]").unwrap(), "8");
    assert_eq!(interpret("IntegerLength[12345, 2]").unwrap(), "14");
  }

  // IntegerLength[n, MixedRadix[{...}]] is the number of mixed-radix digits,
  // i.e. the length of IntegerDigits with the same base.
  #[test]
  fn integer_length_mixed_radix() {
    assert_eq!(
      interpret("IntegerLength[3723, MixedRadix[{60, 60, 1}]]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("IntegerLength[65, MixedRadix[{60, 60, 1}]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("IntegerLength[3661, MixedRadix[{24, 60, 60}]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("IntegerLength[100, MixedRadix[{7, 24, 60, 60}]]").unwrap(),
      "2"
    );
    // Zero is a single digit; a negative subject uses its absolute value.
    assert_eq!(
      interpret("IntegerLength[0, MixedRadix[{60, 60, 1}]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("IntegerLength[-65, MixedRadix[{60, 60, 1}]]").unwrap(),
      "3"
    );
    // Equals the length of the corresponding IntegerDigits list.
    assert_eq!(
      interpret(
        "IntegerLength[100000, MixedRadix[{60, 60, 1}]] == Length[IntegerDigits[100000, MixedRadix[{60, 60, 1}]]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn integer_length_big_integer() {
    assert_eq!(interpret("IntegerLength[10^10000]").unwrap(), "10001");
    assert_eq!(interpret("IntegerLength[-10^1000]").unwrap(), "1001");
    assert_eq!(interpret("IntegerLength[10^100]").unwrap(), "101");
  }

  #[test]
  fn integer_length_mapped_over_big_powers() {
    // Regression: `10 ^ Range[100]` used to thread Power via f64::powf,
    // collapsing 10^40, 10^41, ... to lossy Reals so IntegerLength couldn't
    // evaluate them.
    assert_eq!(
      interpret("IntegerLength /@ (10 ^ Range[100]) == Range[2, 101]").unwrap(),
      "True"
    );
  }
}

mod integer_reverse {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("IntegerReverse[1234]").unwrap(), "4321");
  }

  #[test]
  fn base_2() {
    assert_eq!(interpret("IntegerReverse[1022, 2]").unwrap(), "511");
  }

  #[test]
  fn negative() {
    assert_eq!(interpret("IntegerReverse[-123]").unwrap(), "321");
  }

  #[test]
  fn zero() {
    assert_eq!(interpret("IntegerReverse[0]").unwrap(), "0");
  }

  // IntegerReverse[n, b, len] reverses exactly the `len` least-significant
  // base-b digits, padding shorter numbers with leading zeros and dropping
  // digits beyond `len` for longer ones.
  #[test]
  fn fixed_length() {
    // 123 padded to 5 digits (00123) reversed is 32100.
    assert_eq!(interpret("IntegerReverse[123, 10, 5]").unwrap(), "32100");
    // Only the low 2 digits of 1234 (34) participate: reversed to 43.
    assert_eq!(interpret("IntegerReverse[1234, 10, 2]").unwrap(), "43");
    // Base 2: 5 = 0101 reversed to 1010 = 10.
    assert_eq!(interpret("IntegerReverse[5, 2, 4]").unwrap(), "10");
    // Base 16: 255 = 00FF reversed to FF00 = 65280.
    assert_eq!(interpret("IntegerReverse[255, 16, 4]").unwrap(), "65280");
    // Length 0 gives 0; the sign of n is ignored.
    assert_eq!(interpret("IntegerReverse[123, 10, 0]").unwrap(), "0");
    assert_eq!(interpret("IntegerReverse[-123, 10, 5]").unwrap(), "32100");
    // Listable over the first argument.
    assert_eq!(
      interpret("IntegerReverse[{12, 340}, 10, 3]").unwrap(),
      "{210, 43}"
    );
  }

  // A negative digit count is rejected with intpm and stays unevaluated.
  #[test]
  fn fixed_length_negative_rejected() {
    let r = woxi::interpret_with_stdout("IntegerReverse[123, 10, -2]").unwrap();
    assert_eq!(r.result, "IntegerReverse[123, 10, -2]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("IntegerReverse::intpm")),
      "expected intpm message, got {:?}",
      r.warnings
    );
  }
}

// All expected values verified against wolframscript 15.0.
mod alternating_harmonic_number {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("AlternatingHarmonicNumber[5]").unwrap(), "47/60");
    assert_eq!(
      interpret("AlternatingHarmonicNumber[7]").unwrap(),
      "319/420"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[10]").unwrap(),
      "1627/2520"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[100]").unwrap(),
      "47979622564155786918478609039662898122617/\
       69720375229712477164533808935312303556800"
    );
  }

  #[test]
  fn edge_cases() {
    assert_eq!(interpret("AlternatingHarmonicNumber[0]").unwrap(), "0");
    assert_eq!(interpret("AlternatingHarmonicNumber[1]").unwrap(), "1");
    // Negative integers and exact non-integers stay unevaluated,
    // matching wolframscript.
    assert_eq!(
      interpret("AlternatingHarmonicNumber[-3]").unwrap(),
      "AlternatingHarmonicNumber[-3]"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[1/2]").unwrap(),
      "AlternatingHarmonicNumber[1/2]"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[n]").unwrap(),
      "AlternatingHarmonicNumber[n]"
    );
  }

  #[test]
  fn generalized() {
    assert_eq!(interpret("AlternatingHarmonicNumber[2, 3]").unwrap(), "7/8");
    assert_eq!(
      interpret("AlternatingHarmonicNumber[4, 2]").unwrap(),
      "115/144"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[2, 10]").unwrap(),
      "1023/1024"
    );
    // Order 0 is an alternating sum of ones.
    assert_eq!(interpret("AlternatingHarmonicNumber[5, 0]").unwrap(), "1");
    // Negative order: alternating power sum, always an integer.
    assert_eq!(interpret("AlternatingHarmonicNumber[5, -1]").unwrap(), "3");
    assert_eq!(
      interpret("AlternatingHarmonicNumber[4, -2]").unwrap(),
      "-10"
    );
  }

  #[test]
  fn generalized_symbolic_and_rational_order() {
    // The empty and single-term sums collapse for any order.
    assert_eq!(interpret("AlternatingHarmonicNumber[0, x]").unwrap(), "0");
    assert_eq!(interpret("AlternatingHarmonicNumber[1, x]").unwrap(), "1");
    // Longer sums with a symbolic order stay unevaluated.
    assert_eq!(
      interpret("AlternatingHarmonicNumber[5, x]").unwrap(),
      "AlternatingHarmonicNumber[5, x]"
    );
    // Rational order gives the exact radical sum in term order.
    assert_eq!(
      interpret("AlternatingHarmonicNumber[3, 1/2]").unwrap(),
      "1 - 1/Sqrt[2] + 1/Sqrt[3]"
    );
  }

  #[test]
  fn at_infinity() {
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity]").unwrap(),
      "Log[2]"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, 1]").unwrap(),
      "Log[2]"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, 2]").unwrap(),
      "Pi^2/12"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, 3]").unwrap(),
      "(3*Zeta[3])/4"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, 4]").unwrap(),
      "(7*Pi^4)/720"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, 5]").unwrap(),
      "(15*Zeta[5])/16"
    );
    // Dirichlet eta at zero and negative integers.
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, 0]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, -1]").unwrap(),
      "1/4"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, -2]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, -3]").unwrap(),
      "-1/8"
    );
    // Symbolic and exact non-integer orders give the eta closed form.
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, s]").unwrap(),
      "((-2 + 2^s)*Zeta[s])/2^s"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, 1/2]").unwrap(),
      "((-2 + Sqrt[2])*Zeta[1/2])/Sqrt[2]"
    );
  }

  #[test]
  fn three_argument_form() {
    // AlternatingHarmonicNumber[n, r, x] = Sum[(-1)^(k+1) x^k/k^r, {k,1,n}]
    assert_eq!(
      interpret("AlternatingHarmonicNumber[3, 1, 2]").unwrap(),
      "8/3"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[5, 2, 3]").unwrap(),
      "3363/400"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[3, 1, 1/2]").unwrap(),
      "5/12"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[4, 2, -2]").unwrap(),
      "-44/9"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[0, 2, 3]").unwrap(),
      "0"
    );
    // Complex and Real x sum through ordinary arithmetic.
    assert_eq!(
      interpret("AlternatingHarmonicNumber[3, 1, I]").unwrap(),
      "1/2 + (2*I)/3"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[2, 1, 1.5 + 2.5*I]").unwrap(),
      "3.5 - 1.25*I"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[3, 1, 2.5]").unwrap(),
      "4.583333333333333"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[4, 2, 0.3]").unwrap(),
      "0.27999375"
    );
    // Rational order with concrete x.
    assert_eq!(
      interpret("AlternatingHarmonicNumber[3, 1/2, 2]").unwrap(),
      "2 - 2*Sqrt[2] + 8/Sqrt[3]"
    );
    // Symbolic x keeps the whole form unevaluated — even for n = 0 and 1.
    assert_eq!(
      interpret("AlternatingHarmonicNumber[5, 2, x]").unwrap(),
      "AlternatingHarmonicNumber[5, 2, x]"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[1, r, x]").unwrap(),
      "AlternatingHarmonicNumber[1, r, x]"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[0, r, x]").unwrap(),
      "AlternatingHarmonicNumber[0, r, x]"
    );
  }

  #[test]
  fn three_argument_infinity_polylog() {
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, 1, 1/2]").unwrap(),
      "Log[3/2]"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, 2, 1/3]").unwrap(),
      "-PolyLog[2, -1/3]"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, 2, 2]").unwrap(),
      "-PolyLog[2, -2]"
    );
    assert_eq!(
      interpret("AlternatingHarmonicNumber[Infinity, s, x]").unwrap(),
      "-PolyLog[s, -x]"
    );
  }

  #[test]
  fn listable() {
    assert_eq!(
      interpret("AlternatingHarmonicNumber[{1, 2, 3}]").unwrap(),
      "{1, 1/2, 5/6}"
    );
  }
}

// Complex Times/Power results (internally Complex[re, im]) must fold with
// other summands in Plus. Regression: `(1.5 + 2.5 I) + Complex[2., -3.75]`
// and Plus over complex-valued products stayed uncombined.
mod complex_plus_folding {
  use super::*;

  #[test]
  fn complex_heads_fold_in_plus() {
    assert_eq!(
      interpret("Plus[Complex[1.5, 2.5], Complex[2., -3.75]]").unwrap(),
      "3.5 - 1.25*I"
    );
    assert_eq!(
      interpret("Complex[1, 2] + Complex[3, 4]").unwrap(),
      "4 + 6*I"
    );
    assert_eq!(
      interpret("Plus[(1.5 + 2.5*I)^1, Times[-1, (1.5 + 2.5*I)^2, 2^(-1)]]")
        .unwrap(),
      "3.5 - 1.25*I"
    );
    assert_eq!(
      interpret("Plus[1.5, Times[-1, (1.5 + 2.5*I)^2, 2^(-1)]]").unwrap(),
      "3.5 - 3.75*I"
    );
  }

  #[test]
  fn complex_display_forms_unchanged() {
    assert_eq!(interpret("Complex[2., -3.75]").unwrap(), "2. - 3.75*I");
    assert_eq!(interpret("Complex[0., 1.]").unwrap(), "0. + 1.*I");
    assert_eq!(interpret("Complex[1, -2]").unwrap(), "1 - 2*I");
    assert_eq!(interpret("Complex[0, 5]").unwrap(), "5*I");
    // The integral real part keeps its Real head, matching wolframscript.
    assert_eq!(interpret("(1.5 + 2.5*I)^2").unwrap(), "-4. + 7.5*I");
  }
}

// All expected values verified against wolframscript 15.0. NOTE the argument
// order: the ORDER r comes first, so HyperHarmonicNumber[1, n] equals
// HarmonicNumber[n].
mod hyper_harmonic_number {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("HyperHarmonicNumber[5, 2]").unwrap(), "11/2");
    assert_eq!(interpret("HyperHarmonicNumber[1, 3]").unwrap(), "11/6");
    assert_eq!(interpret("HyperHarmonicNumber[3, 4]").unwrap(), "57/4");
    assert_eq!(interpret("HyperHarmonicNumber[10, 4]").unwrap(), "3013/12");
    assert_eq!(
      interpret("HyperHarmonicNumber[2, 100]").unwrap(),
      "1182248763312705558524238086612268061991611/\
       2788815009188499086581352357412492142272"
    );
  }

  #[test]
  fn edge_cases() {
    // The empty sum is 0; a single term is 1 for any order.
    assert_eq!(interpret("HyperHarmonicNumber[5, 0]").unwrap(), "0");
    assert_eq!(interpret("HyperHarmonicNumber[7, 1]").unwrap(), "1");
    // Order 0 is the plain base term 1/n.
    assert_eq!(interpret("HyperHarmonicNumber[0, 2]").unwrap(), "1/2");
    assert_eq!(interpret("HyperHarmonicNumber[0, 5]").unwrap(), "1/5");
    // Negative, rational, symbolic, and Infinity arguments stay unevaluated,
    // matching wolframscript (Reals are a documented divergence: wolframscript
    // computes them via digamma closed forms).
    assert_eq!(
      interpret("HyperHarmonicNumber[5, -1]").unwrap(),
      "HyperHarmonicNumber[5, -1]"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[-3, 2]").unwrap(),
      "HyperHarmonicNumber[-3, 2]"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[1/2, 3]").unwrap(),
      "HyperHarmonicNumber[1/2, 3]"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[2, n]").unwrap(),
      "HyperHarmonicNumber[2, n]"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[r, 5]").unwrap(),
      "HyperHarmonicNumber[r, 5]"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[2, Infinity]").unwrap(),
      "HyperHarmonicNumber[2, Infinity]"
    );
  }

  #[test]
  fn generalized_exponent() {
    assert_eq!(
      interpret("HyperHarmonicNumber[1, 5, 2]").unwrap(),
      "5269/3600"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[4, 6, 2]").unwrap(),
      "13557/200"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[2, 5, 3]").unwrap(),
      "203413/36000"
    );
    // Zero and negative exponents give integer power sums.
    assert_eq!(interpret("HyperHarmonicNumber[2, 5, 0]").unwrap(), "15");
    assert_eq!(interpret("HyperHarmonicNumber[2, 5, -1]").unwrap(), "35");
    // Rational exponent: exact radical sum.
    assert_eq!(
      interpret("HyperHarmonicNumber[2, 5, 1/2]").unwrap(),
      "6 + 2*Sqrt[2] + Sqrt[3] + 1/Sqrt[5]"
    );
    // Order 0 evaluates even for a symbolic exponent.
    assert_eq!(interpret("HyperHarmonicNumber[0, 5, 2]").unwrap(), "1/25");
    assert_eq!(interpret("HyperHarmonicNumber[0, 5, s]").unwrap(), "5^(-s)");
    assert_eq!(interpret("HyperHarmonicNumber[2, 0, s]").unwrap(), "0");
    // A symbolic exponent with r >= 1, n >= 1 stays unevaluated (wolframscript
    // leaks its internal HarmonicNumberDump`MQHN symbol here — a WL bug).
    assert_eq!(
      interpret("HyperHarmonicNumber[2, 3, s]").unwrap(),
      "HyperHarmonicNumber[2, 3, s]"
    );
  }

  #[test]
  fn four_argument_form() {
    // HyperHarmonicNumber[r, n, s, x]: iterated sums over the base x^k/k^s.
    assert_eq!(
      interpret("HyperHarmonicNumber[2, 5, 3, 4]").unwrap(),
      "57716/1125"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[2, 3, 1, 1/2]").unwrap(),
      "43/24"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[2, 3, 1, I]").unwrap(),
      "-1 + (8*I)/3"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[3, 2, 1/2, 1/2]").unwrap(),
      "3/2 + 1/(4*Sqrt[2])"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[2, 2, 1, Pi]").unwrap(),
      "2*Pi + Pi^2/2"
    );
    // Order 0 is x^n/n^s, evaluated even for symbolic x.
    assert_eq!(
      interpret("HyperHarmonicNumber[0, 4, 2, 3]").unwrap(),
      "81/16"
    );
    assert_eq!(
      interpret("HyperHarmonicNumber[0, 5, 1, x]").unwrap(),
      "x^5/5"
    );
    assert_eq!(interpret("HyperHarmonicNumber[2, 0, 1, x]").unwrap(), "0");
    // Symbolic x with r >= 1 stays unevaluated.
    assert_eq!(
      interpret("HyperHarmonicNumber[2, 3, 1, x]").unwrap(),
      "HyperHarmonicNumber[2, 3, 1, x]"
    );
  }

  #[test]
  fn listable() {
    assert_eq!(
      interpret("HyperHarmonicNumber[{1, 2}, 3]").unwrap(),
      "{11/6, 13/3}"
    );
  }
}

mod harmonic_number {
  use super::*;

  #[test]
  fn machine_real() {
    assert_eq!(
      interpret("HarmonicNumber[2.5]").unwrap(),
      "1.680372305546776"
    );
    assert_eq!(
      interpret("HarmonicNumber[0.9]").unwrap(),
      "0.9333998260655925"
    );
    // The negative integers are poles.
    assert_eq!(interpret("HarmonicNumber[-2.]").unwrap(), "ComplexInfinity");
  }

  #[test]
  fn basic() {
    assert_eq!(interpret("HarmonicNumber[5]").unwrap(), "137/60");
    assert_eq!(interpret("HarmonicNumber[10]").unwrap(), "7381/2520");
  }

  #[test]
  fn edge_cases() {
    assert_eq!(interpret("HarmonicNumber[0]").unwrap(), "0");
    assert_eq!(interpret("HarmonicNumber[1]").unwrap(), "1");
  }

  // HarmonicNumber has poles at the negative integers (it equals
  // Zeta[r] - HurwitzZeta[r, n+1], whose Hurwitz term diverges there for a
  // positive order r). It is ComplexInfinity, not unevaluated. HarmonicNumber
  // [0] = 0 is not a pole. Per wolframscript.
  #[test]
  fn negative_integer_pole() {
    assert_eq!(interpret("HarmonicNumber[-1]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("HarmonicNumber[-2]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("HarmonicNumber[-3]").unwrap(), "ComplexInfinity");
    // The generalized form with a positive integer order also diverges.
    assert_eq!(
      interpret("HarmonicNumber[-1, 2]").unwrap(),
      "ComplexInfinity"
    );
    assert_eq!(
      interpret("HarmonicNumber[-3, 2]").unwrap(),
      "ComplexInfinity"
    );
  }

  #[test]
  fn generalized() {
    assert_eq!(interpret("HarmonicNumber[5, 2]").unwrap(), "5269/3600");
  }

  #[test]
  fn negative_order() {
    // HarmonicNumber[n, -r] = Sum[k^r, {k, 1, n}]
    assert_eq!(interpret("HarmonicNumber[3, -1]").unwrap(), "6");
    assert_eq!(interpret("HarmonicNumber[3, -2]").unwrap(), "14");
    assert_eq!(interpret("HarmonicNumber[4, -1]").unwrap(), "10");
    assert_eq!(interpret("HarmonicNumber[5, -2]").unwrap(), "55");
    assert_eq!(interpret("HarmonicNumber[0, -1]").unwrap(), "0");
  }

  // A symbolic first argument with a negative integer order is the expanded
  // Faulhaber power-sum polynomial, matching wolframscript.
  #[test]
  fn negative_order_symbolic() {
    assert_eq!(interpret("HarmonicNumber[n, -1]").unwrap(), "n/2 + n^2/2");
    assert_eq!(
      interpret("HarmonicNumber[n, -2]").unwrap(),
      "n/6 + n^2/2 + n^3/3"
    );
    assert_eq!(
      interpret("HarmonicNumber[n, -3]").unwrap(),
      "n^2/4 + n^3/2 + n^4/4"
    );
    // A compound argument is substituted and expanded.
    assert_eq!(
      interpret("HarmonicNumber[m + 1, -2]").unwrap(),
      "1 + (13*m)/6 + (3*m^2)/2 + m^3/3"
    );
  }

  // A small integer n (<= 4) with a symbolic order expands to the finite sum
  // Sum_{i=1}^n i^(-r) = 1 + 2^(-r) + ... + n^(-r), matching wolframscript.
  #[test]
  fn symbolic_order_expands_for_small_n() {
    assert_eq!(
      interpret("HarmonicNumber[3, r]").unwrap(),
      "1 + 2^(-r) + 3^(-r)"
    );
    assert_eq!(
      interpret("HarmonicNumber[4, s]").unwrap(),
      "1 + 2^(-s) + 3^(-s) + 4^(-s)"
    );
    assert_eq!(interpret("HarmonicNumber[2, r]").unwrap(), "1 + 2^(-r)");
    assert_eq!(interpret("HarmonicNumber[1, r]").unwrap(), "1");
    assert_eq!(interpret("HarmonicNumber[0, r]").unwrap(), "0");
    assert_eq!(
      interpret("HarmonicNumber[3, Pi]").unwrap(),
      "1 + 2^(-Pi) + 3^(-Pi)"
    );
    assert_eq!(
      interpret("HarmonicNumber[4, 2 s]").unwrap(),
      "1 + 2^(-2*s) + 3^(-2*s) + 4^(-2*s)"
    );
  }

  // For n >= 5 wolframscript keeps a symbolic order unevaluated.
  #[test]
  fn symbolic_order_stays_unevaluated_for_large_n() {
    assert_eq!(
      interpret("HarmonicNumber[5, r]").unwrap(),
      "HarmonicNumber[5, r]"
    );
    assert_eq!(
      interpret("HarmonicNumber[5, 1/2]").unwrap(),
      "HarmonicNumber[5, 1/2]"
    );
  }

  // An exact non-integer order expands with the terms evaluated exactly.
  #[test]
  fn exact_non_integer_order() {
    assert_eq!(
      interpret("HarmonicNumber[3, 1/2]").unwrap(),
      "1 + 1/Sqrt[2] + 1/Sqrt[3]"
    );
    assert_eq!(
      interpret("HarmonicNumber[3, -1/2]").unwrap(),
      "1 + Sqrt[2] + Sqrt[3]"
    );
  }

  // An inexact (machine-real) order numericizes the finite sum for any n.
  #[test]
  fn inexact_order_numericizes() {
    let v: f64 = interpret("HarmonicNumber[3, 1.5]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((v - 1.5460034803231488).abs() < 1e-12, "got {v}");
    let w: f64 = interpret("HarmonicNumber[5, 1.5]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((w - 1.7604461994231404).abs() < 1e-12, "got {w}");
  }

  // The limiting value of the (generalized) harmonic series at Infinity.
  #[test]
  fn at_infinity() {
    assert_eq!(interpret("HarmonicNumber[Infinity, 2]").unwrap(), "Pi^2/6");
    assert_eq!(interpret("HarmonicNumber[Infinity, 3]").unwrap(), "Zeta[3]");
    assert_eq!(interpret("HarmonicNumber[Infinity]").unwrap(), "Infinity");
    assert_eq!(
      interpret("HarmonicNumber[Infinity, 1]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("HarmonicNumber[Infinity, 1/2]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("HarmonicNumber[Infinity, -1]").unwrap(),
      "Indeterminate"
    );
  }

  #[test]
  fn real_argument() {
    assert_eq!(
      interpret("HarmonicNumber[3.8]").unwrap(),
      "2.0380634056306492"
    );
  }
}

// MultipleHarmonicNumber[n, {s1,…,sk}] is the finite multiple harmonic sum
// over strictly decreasing indices n ≥ i1 > … > ik ≥ 1 of ∏ 1/ij^sj.
// All expected values verified against wolframscript 15.0.
mod multiple_harmonic_number {
  use super::*;

  #[test]
  fn depth_two() {
    assert_eq!(
      interpret("MultipleHarmonicNumber[3, {2, 1}]").unwrap(),
      "5/12"
    );
    assert_eq!(
      interpret("MultipleHarmonicNumber[5, {2, 1}]").unwrap(),
      "59/96"
    );
    assert_eq!(
      interpret("MultipleHarmonicNumber[4, {1, 1}]").unwrap(),
      "35/24"
    );
    assert_eq!(
      interpret("MultipleHarmonicNumber[10, {2, 1}]").unwrap(),
      "2152309/2592000"
    );
  }

  #[test]
  fn depth_one_matches_harmonic_number() {
    // A single weight reduces to the (generalized) harmonic number.
    assert_eq!(
      interpret("MultipleHarmonicNumber[6, {1}]").unwrap(),
      "49/20"
    );
    assert_eq!(
      interpret("MultipleHarmonicNumber[5, {3}]").unwrap(),
      "256103/216000"
    );
    // The one-argument form defaults to weight {1}, i.e. H_n.
    assert_eq!(interpret("MultipleHarmonicNumber[5]").unwrap(), "137/60");
  }

  #[test]
  fn depth_three() {
    assert_eq!(
      interpret("MultipleHarmonicNumber[4, {2, 1, 1}]").unwrap(),
      "17/144"
    );
  }

  #[test]
  fn empty_sums_are_zero() {
    // Fewer available indices than the depth gives an empty sum.
    assert_eq!(interpret("MultipleHarmonicNumber[1, {2, 1}]").unwrap(), "0");
    assert_eq!(interpret("MultipleHarmonicNumber[0, {2}]").unwrap(), "0");
    assert_eq!(
      interpret("MultipleHarmonicNumber[3, {2, 1, 1, 1}]").unwrap(),
      "0"
    );
    // Partial sum: only i1=2,i2=1 contributes 1/(2^2 · 1).
    assert_eq!(
      interpret("MultipleHarmonicNumber[2, {2, 1}]").unwrap(),
      "1/4"
    );
  }

  #[test]
  fn unevaluated_forms() {
    // Symbolic n stays unevaluated.
    assert_eq!(
      interpret("MultipleHarmonicNumber[n, {2, 1}]").unwrap(),
      "MultipleHarmonicNumber[n, {2, 1}]"
    );
    // A non-list weight argument is a usage error and stays unevaluated.
    assert_eq!(
      interpret("MultipleHarmonicNumber[5, 3]").unwrap(),
      "MultipleHarmonicNumber[5, 3]"
    );
  }
}

mod integer_name {
  use super::*;

  #[test]
  fn zero() {
    assert_eq!(interpret("IntegerName[0]").unwrap(), "zero");
  }

  #[test]
  fn small_numbers() {
    assert_eq!(interpret("IntegerName[1]").unwrap(), "one");
    assert_eq!(interpret("IntegerName[10]").unwrap(), "ten");
    assert_eq!(interpret("IntegerName[11]").unwrap(), "eleven");
    assert_eq!(interpret("IntegerName[15]").unwrap(), "fifteen");
    assert_eq!(interpret("IntegerName[19]").unwrap(), "nineteen");
  }

  #[test]
  fn tens() {
    assert_eq!(interpret("IntegerName[20]").unwrap(), "twenty");
    assert_eq!(interpret("IntegerName[21]").unwrap(), "twenty\u{2010}one");
    assert_eq!(interpret("IntegerName[50]").unwrap(), "fifty");
    assert_eq!(interpret("IntegerName[99]").unwrap(), "ninety\u{2010}nine");
  }

  #[test]
  fn hundreds() {
    assert_eq!(interpret("IntegerName[100]").unwrap(), "one hundred");
    assert_eq!(interpret("IntegerName[101]").unwrap(), "one hundred one");
    assert_eq!(
      interpret("IntegerName[123]").unwrap(),
      "one hundred twenty\u{2010}three"
    );
    assert_eq!(
      interpret("IntegerName[999]").unwrap(),
      "nine hundred ninety\u{2010}nine"
    );
  }

  #[test]
  fn thousands() {
    assert_eq!(interpret("IntegerName[1000]").unwrap(), "1 thousand");
    assert_eq!(interpret("IntegerName[1001]").unwrap(), "1 thousand 1");
    assert_eq!(interpret("IntegerName[1100]").unwrap(), "1 thousand 100");
    assert_eq!(interpret("IntegerName[2500]").unwrap(), "2 thousand 500");
    assert_eq!(interpret("IntegerName[10000]").unwrap(), "10 thousand");
    assert_eq!(
      interpret("IntegerName[123456]").unwrap(),
      "123 thousand 456"
    );
  }

  #[test]
  fn millions_and_above() {
    assert_eq!(interpret("IntegerName[1000000]").unwrap(), "1 million");
    assert_eq!(
      interpret("IntegerName[987654321]").unwrap(),
      "987 million 654 thousand 321"
    );
    assert_eq!(
      interpret("IntegerName[1000000000000]").unwrap(),
      "1 trillion"
    );
    assert_eq!(
      interpret("IntegerName[1000000000000000]").unwrap(),
      "1 quadrillion"
    );
    assert_eq!(
      interpret("IntegerName[1000000000000000000]").unwrap(),
      "1 quintillion"
    );
  }

  #[test]
  fn negative() {
    assert_eq!(interpret("IntegerName[-5]").unwrap(), "negative five");
    assert_eq!(
      interpret("IntegerName[-999]").unwrap(),
      "negative nine hundred ninety\u{2010}nine"
    );
    assert_eq!(
      interpret("IntegerName[-1000]").unwrap(),
      "negative 1 thousand"
    );
  }

  #[test]
  fn non_integer_returns_symbolic() {
    assert_eq!(interpret("IntegerName[x]").unwrap(), "IntegerName[x]");
  }

  #[test]
  fn two_arg_form() {
    // IntegerName[n, "Words"] is accepted (second arg is a format hint)
    assert_eq!(
      interpret(r#"IntegerName[42, "Words"]"#).unwrap(),
      "forty\u{2010}two"
    );
  }

  // IntegerName[n, "Ordinal"] gives the ordinal name (regular hyphen).
  #[test]
  fn ordinal_units() {
    assert_eq!(interpret(r#"IntegerName[1, "Ordinal"]"#).unwrap(), "first");
    assert_eq!(interpret(r#"IntegerName[3, "Ordinal"]"#).unwrap(), "third");
    assert_eq!(interpret(r#"IntegerName[8, "Ordinal"]"#).unwrap(), "eighth");
    assert_eq!(interpret(r#"IntegerName[9, "Ordinal"]"#).unwrap(), "ninth");
    assert_eq!(
      interpret(r#"IntegerName[12, "Ordinal"]"#).unwrap(),
      "twelfth"
    );
  }

  #[test]
  fn ordinal_tens() {
    assert_eq!(
      interpret(r#"IntegerName[20, "Ordinal"]"#).unwrap(),
      "twentieth"
    );
    assert_eq!(
      interpret(r#"IntegerName[42, "Ordinal"]"#).unwrap(),
      "forty-second"
    );
    assert_eq!(
      interpret(r#"IntegerName[99, "Ordinal"]"#).unwrap(),
      "ninety-ninth"
    );
  }

  #[test]
  fn ordinal_hundreds() {
    assert_eq!(
      interpret(r#"IntegerName[100, "Ordinal"]"#).unwrap(),
      "one hundredth"
    );
    assert_eq!(
      interpret(r#"IntegerName[142, "Ordinal"]"#).unwrap(),
      "one hundred forty-second"
    );
  }

  #[test]
  fn ordinal_list() {
    assert_eq!(
      interpret(r#"IntegerName[{1, 2, 3}, "Ordinal"]"#).unwrap(),
      "{first, second, third}"
    );
  }
}

mod roman_numeral {
  use super::*;

  #[test]
  fn zero() {
    assert_eq!(interpret("RomanNumeral[0]").unwrap(), "N");
  }

  #[test]
  fn basic_values() {
    assert_eq!(interpret("RomanNumeral[1]").unwrap(), "I");
    assert_eq!(interpret("RomanNumeral[5]").unwrap(), "V");
    assert_eq!(interpret("RomanNumeral[10]").unwrap(), "X");
    assert_eq!(interpret("RomanNumeral[50]").unwrap(), "L");
    assert_eq!(interpret("RomanNumeral[100]").unwrap(), "C");
    assert_eq!(interpret("RomanNumeral[500]").unwrap(), "D");
    assert_eq!(interpret("RomanNumeral[1000]").unwrap(), "M");
  }

  #[test]
  fn subtractive_forms() {
    assert_eq!(interpret("RomanNumeral[4]").unwrap(), "IV");
    assert_eq!(interpret("RomanNumeral[9]").unwrap(), "IX");
    assert_eq!(interpret("RomanNumeral[40]").unwrap(), "XL");
    assert_eq!(interpret("RomanNumeral[90]").unwrap(), "XC");
    assert_eq!(interpret("RomanNumeral[400]").unwrap(), "CD");
    assert_eq!(interpret("RomanNumeral[900]").unwrap(), "CM");
  }

  #[test]
  fn complex_numbers() {
    assert_eq!(interpret("RomanNumeral[14]").unwrap(), "XIV");
    assert_eq!(interpret("RomanNumeral[49]").unwrap(), "XLIX");
    assert_eq!(interpret("RomanNumeral[99]").unwrap(), "XCIX");
    assert_eq!(interpret("RomanNumeral[444]").unwrap(), "CDXLIV");
    assert_eq!(interpret("RomanNumeral[1999]").unwrap(), "MCMXCIX");
    assert_eq!(interpret("RomanNumeral[2025]").unwrap(), "MMXXV");
    assert_eq!(interpret("RomanNumeral[3999]").unwrap(), "MMMCMXCIX");
  }

  #[test]
  fn extended_range() {
    assert_eq!(interpret("RomanNumeral[4000]").unwrap(), "MMMM");
    assert_eq!(interpret("RomanNumeral[4999]").unwrap(), "MMMMCMXCIX");
  }

  #[test]
  fn negative_integers() {
    assert_eq!(interpret("RomanNumeral[-1]").unwrap(), "I");
    assert_eq!(interpret("RomanNumeral[-5]").unwrap(), "V");
    assert_eq!(interpret("RomanNumeral[-2025]").unwrap(), "MMXXV");
  }

  #[test]
  fn non_integer_returns_unevaluated() {
    assert_eq!(interpret("RomanNumeral[x]").unwrap(), "RomanNumeral[x]");
    assert_eq!(interpret("RomanNumeral[1.5]").unwrap(), "RomanNumeral[1.5]");
  }
}

mod from_digits {
  use super::*;

  // A final sublist of {digits, e} recurs; any other sublist is a digit.
  #[test]
  fn recurring_digits() {
    assert_eq!(
      interpret(
        "{FromDigits[{{5, 4, {8, 5, 7, 1, 4, 2}}, 0}], FromDigits[{{1, {3}}, 1}], \
         FromDigits[{{{0}}, 0}], FromDigits[{{{0}, 9, 1, 2, {0}}, 0}], \
         FromDigits[RealDigits[1/7, 2], 2], FromDigits[{{{1, 2}}, -2}]}"
      )
      .unwrap(),
      "{96/175, 4/3, 0, {57/625}, 1/7, 1/825}"
    );
  }

  #[test]
  fn base_10() {
    assert_eq!(interpret("FromDigits[{1, 2, 3}]").unwrap(), "123");
  }

  #[test]
  fn base_2() {
    assert_eq!(interpret("FromDigits[{1, 0, 1}, 2]").unwrap(), "5");
  }

  #[test]
  fn base_16() {
    assert_eq!(interpret("FromDigits[{1, 0}, 16]").unwrap(), "16");
  }

  #[test]
  fn single_digit() {
    assert_eq!(interpret("FromDigits[{7}]").unwrap(), "7");
  }

  #[test]
  fn empty_list() {
    assert_eq!(interpret("FromDigits[{}]").unwrap(), "0");
  }

  #[test]
  fn symbolic_base_numeric_digits() {
    assert_eq!(
      interpret("FromDigits[{1, 2, 3}, x]").unwrap(),
      "3 + 2*x + x^2"
    );
  }

  #[test]
  fn symbolic_base_with_zero_digit() {
    assert_eq!(interpret("FromDigits[{1, 0, 1}, x]").unwrap(), "1 + x^2");
  }

  #[test]
  fn symbolic_base_symbolic_digits() {
    assert_eq!(
      interpret("FromDigits[{a, b, c}, x]").unwrap(),
      "c + b*x + a*x^2"
    );
  }

  #[test]
  fn symbolic_base_single_digit() {
    assert_eq!(interpret("FromDigits[{3}, x]").unwrap(), "3");
  }

  #[test]
  fn string_with_overflow_digits() {
    // "a" = 10, "0" = 0, so 10*10 + 0 = 100
    assert_eq!(interpret(r#"FromDigits["a0"]"#).unwrap(), "100");
  }

  #[test]
  fn string_numeric() {
    assert_eq!(interpret(r#"FromDigits["1234"]"#).unwrap(), "1234");
  }

  // FromDigits with a MixedRadix base: each digit is weighted by the running
  // product of radices consumed from the right (rightmost digit weight 1).
  #[test]
  fn mixed_radix_base() {
    assert_eq!(
      interpret("FromDigits[{1, 2, 3}, MixedRadix[{10, 10, 10}]]").unwrap(),
      "123"
    );
    assert_eq!(
      interpret("FromDigits[{1, 2, 3}, MixedRadix[{2, 3}]]").unwrap(),
      "15"
    );
    // Days/hours/minutes/seconds style radix.
    assert_eq!(
      interpret("FromDigits[{1, 30, 30}, MixedRadix[{24, 60, 60}]]").unwrap(),
      "5430"
    );
    assert_eq!(
      interpret("FromDigits[{2, 5, 30}, MixedRadix[{60, 60}]]").unwrap(),
      "7530"
    );
  }

  #[test]
  fn mixed_radix_fewer_radices_than_digits() {
    // With k radices only the last k+1 digits carry weight; leading digits drop.
    assert_eq!(
      interpret("FromDigits[{1, 2, 3, 4}, MixedRadix[{60, 60}]]").unwrap(),
      "7384"
    );
  }

  #[test]
  fn mixed_radix_symbolic_digits() {
    assert_eq!(
      interpret("FromDigits[{a, b, c}, MixedRadix[{10, 10}]]").unwrap(),
      "100*a + 10*b + c"
    );
  }

  #[test]
  fn mixed_radix_empty() {
    assert_eq!(interpret("FromDigits[{}, MixedRadix[{10}]]").unwrap(), "0");
  }

  // The digit list is a polynomial in the base, so every base works. Bases 0
  // and 1 used to be refused with a hard error even though a rational, a real
  // and a symbol were all accepted.
  #[test]
  fn any_base_is_a_polynomial_in_the_base() {
    // Base 1 sums the digits; base 0 leaves the last one.
    assert_eq!(interpret("FromDigits[{1, 2}, 1]").unwrap(), "3");
    assert_eq!(interpret("FromDigits[{1, 2, 3}, 1]").unwrap(), "6");
    assert_eq!(interpret("FromDigits[{1, 2}, 0]").unwrap(), "2");
    // The string form takes the same route.
    assert_eq!(interpret("FromDigits[\"12\", 1]").unwrap(), "3");
    // The bases that already worked still do: negative, rational, real,
    // symbolic.
    assert_eq!(interpret("FromDigits[{1, 2}, -2]").unwrap(), "0");
    assert_eq!(interpret("FromDigits[{1, 2}, -10]").unwrap(), "-8");
    assert_eq!(interpret("FromDigits[{1, 2}, 1/2]").unwrap(), "5/2");
    assert_eq!(interpret("FromDigits[{1, 2}, 2.5]").unwrap(), "4.5");
    assert_eq!(interpret("FromDigits[{1, 2}, b]").unwrap(), "2 + b");
    assert_eq!(
      interpret("FromDigits[{1, 2, 3}, x]").unwrap(),
      "3 + 2*x + x^2"
    );
    // And a digit may exceed the base.
    assert_eq!(interpret("FromDigits[{15, 15}, 16]").unwrap(), "255");
  }
}

mod integer_string {
  use super::*;

  #[test]
  fn base_10() {
    assert_eq!(interpret("IntegerString[42]").unwrap(), "42");
  }

  #[test]
  fn base_16() {
    assert_eq!(interpret("IntegerString[255, 16]").unwrap(), "ff");
  }

  #[test]
  fn base_2() {
    assert_eq!(interpret("IntegerString[255, 2]").unwrap(), "11111111");
  }

  #[test]
  fn with_padding() {
    assert_eq!(interpret("IntegerString[255, 16, 4]").unwrap(), "00ff");
  }

  #[test]
  fn zero() {
    assert_eq!(interpret("IntegerString[0]").unwrap(), "0");
  }

  #[test]
  fn zero_base_2() {
    assert_eq!(interpret("IntegerString[0, 2]").unwrap(), "0");
  }
}

mod binomial {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("Binomial[10, 3]").unwrap(), "120");
  }

  #[test]
  fn zero_k() {
    assert_eq!(interpret("Binomial[5, 0]").unwrap(), "1");
  }

  #[test]
  fn k_equals_n() {
    assert_eq!(interpret("Binomial[5, 5]").unwrap(), "1");
  }

  #[test]
  fn k_greater_than_n() {
    assert_eq!(interpret("Binomial[3, 5]").unwrap(), "0");
  }

  #[test]
  fn negative_n() {
    assert_eq!(interpret("Binomial[-3, 2]").unwrap(), "6");
  }

  // A negative integer n given as a machine real with a non-negative integer
  // k is finite via the falling-factorial definition. Previously the Real
  // path used a Gamma ratio whose numerator and denominator were both poles,
  // giving Infinity/Indeterminate. Per wolframscript.
  #[test]
  fn negative_real_n_integer_k() {
    assert_eq!(interpret("Binomial[-1.0, 2.0]").unwrap(), "1.");
    assert_eq!(interpret("Binomial[-2.0, 3.0]").unwrap(), "-4.");
    assert_eq!(interpret("Binomial[-1.0, 0.0]").unwrap(), "1.");
    assert_eq!(interpret("Binomial[-3.0, 2.0]").unwrap(), "6.");
    assert_eq!(interpret("Binomial[-5.0, 3.0]").unwrap(), "-35.");
  }

  // Negative k is zero when n >= 0.
  #[test]
  fn negative_k_nonneg_n() {
    assert_eq!(interpret("Binomial[2, -1]").unwrap(), "0");
    assert_eq!(interpret("Binomial[5, -3]").unwrap(), "0");
  }

  // Both arguments negative: Binomial[n, k] = (-1)^(n+k) Binomial[-k-1, -n-1].
  #[test]
  fn negative_n_negative_k() {
    assert_eq!(interpret("Binomial[-3, -3]").unwrap(), "1");
    assert_eq!(interpret("Binomial[-1, -1]").unwrap(), "1");
    assert_eq!(interpret("Binomial[-3, -5]").unwrap(), "6");
    assert_eq!(interpret("Binomial[-1, -3]").unwrap(), "1");
    // Zero when -k-1 < -n-1 (i.e. k > n).
    assert_eq!(interpret("Binomial[-2, -1]").unwrap(), "0");
    assert_eq!(interpret("Binomial[-5, -2]").unwrap(), "0");
  }

  #[test]
  fn zero_zero() {
    assert_eq!(interpret("Binomial[0, 0]").unwrap(), "1");
  }

  #[test]
  fn choose_one() {
    assert_eq!(interpret("Binomial[7, 1]").unwrap(), "7");
  }

  #[test]
  fn large_n() {
    assert_eq!(interpret("Binomial[20, 10]").unwrap(), "184756");
  }

  #[test]
  fn rational_first_arg() {
    assert_eq!(interpret("Binomial[1/2, 3]").unwrap(), "1/16");
    assert_eq!(interpret("Binomial[1/2, 4]").unwrap(), "-5/128");
    assert_eq!(interpret("Binomial[3/2, 2]").unwrap(), "3/8");
  }

  #[test]
  fn symbolic_first_arg() {
    assert_eq!(
      interpret("Binomial[n, 3]").unwrap(),
      "((-2 + n)*(-1 + n)*n)/6"
    );
  }
}

mod pascal_binomial {
  use super::*;

  #[test]
  fn agrees_with_binomial_for_nonnegative_k() {
    // For k >= 0, PascalBinomial matches Binomial exactly.
    assert_eq!(interpret("PascalBinomial[5, 2]").unwrap(), "10");
    assert_eq!(interpret("PascalBinomial[7, 3]").unwrap(), "35");
    assert_eq!(interpret("PascalBinomial[10, 0]").unwrap(), "1");
    assert_eq!(interpret("PascalBinomial[-3, 2]").unwrap(), "6");
    assert_eq!(interpret("PascalBinomial[-2, 3]").unwrap(), "-4");
  }

  #[test]
  fn negative_integer_k_is_zero() {
    // A negative integer k gives 0 — even where Binomial is nonzero on the
    // negative diagonal (Binomial[-1, -1] == 1, Binomial[-4, -4] == 1).
    assert_eq!(interpret("PascalBinomial[-1, -1]").unwrap(), "0");
    assert_eq!(interpret("PascalBinomial[-4, -4]").unwrap(), "0");
    assert_eq!(interpret("PascalBinomial[4, -1]").unwrap(), "0");
    assert_eq!(interpret("PascalBinomial[n, -2]").unwrap(), "0");
    // Inexact n makes the zero inexact, matching Binomial.
    assert_eq!(interpret("PascalBinomial[6.0, -2]").unwrap(), "0.");
  }

  #[test]
  fn symbolic_stays_unevaluated() {
    assert_eq!(
      interpret("PascalBinomial[n, k]").unwrap(),
      "PascalBinomial[n, k]"
    );
    assert_eq!(interpret("PascalBinomial[n, 2]").unwrap(), "((-1 + n)*n)/2");
  }

  #[test]
  fn listable() {
    assert_eq!(interpret("PascalBinomial[{5, 6}, 2]").unwrap(), "{10, 15}");
    assert_eq!(
      interpret("PascalBinomial[5, {0, 1, 2}]").unwrap(),
      "{1, 5, 10}"
    );
  }

  #[test]
  fn complex_argument() {
    assert_eq!(interpret("PascalBinomial[I, 2]").unwrap(), "-1/2 - I/2");
  }
}

mod bernstein_basis {
  use super::*;

  #[test]
  fn numeric_half() {
    // BernsteinBasis[4, 3, 0.5] = Binomial[4,3]*0.5^3*0.5^1 = 4*1/16 = 0.25
    assert_eq!(interpret("BernsteinBasis[4, 3, 0.5]").unwrap(), "0.25");
  }

  #[test]
  fn n_equals_zero() {
    // BernsteinBasis[4, 0, x] = (1-x)^4 — but we only evaluate numerically.
    assert_eq!(interpret("BernsteinBasis[4, 0, 0.5]").unwrap(), "0.0625");
  }

  #[test]
  fn out_of_range_stays_unevaluated() {
    // n < 0 or n > d → Wolfram emits a message and keeps the expression
    // unevaluated.
    assert_eq!(
      interpret("BernsteinBasis[3, 4, 0.5]").unwrap(),
      "BernsteinBasis[3, 4, 0.5]"
    );
    assert_eq!(
      interpret("BernsteinBasis[3, -1, 2]").unwrap(),
      "BernsteinBasis[3, -1, 2]"
    );
  }

  #[test]
  fn symbolic_stays_unevaluated() {
    // With symbolic x, we leave unevaluated (matches wolframscript).
    assert_eq!(
      interpret("BernsteinBasis[3, 1, x]").unwrap(),
      "BernsteinBasis[3, 1, x]"
    );
  }
}

mod multinomial {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("Multinomial[2, 3, 4]").unwrap(), "1260");
  }

  #[test]
  fn two_args() {
    // Multinomial[a, b] = Binomial[a+b, a]
    assert_eq!(interpret("Multinomial[3, 4]").unwrap(), "35");
  }

  #[test]
  fn single_arg() {
    assert_eq!(interpret("Multinomial[5]").unwrap(), "1");
  }

  #[test]
  fn empty() {
    assert_eq!(interpret("Multinomial[]").unwrap(), "1");
  }

  #[test]
  fn all_ones() {
    // Multinomial[1,1,1] = 3! / (1!*1!*1!) = 6
    assert_eq!(interpret("Multinomial[1, 1, 1]").unwrap(), "6");
  }

  // Negative integer arguments are handled by the cumulative binomial
  // product rather than erroring; e.g. a (-1)! pole in the denominator
  // sends the result to 0, but other cases stay finite.
  #[test]
  fn negative_integer_args() {
    assert_eq!(interpret("Multinomial[1, 2, -1]").unwrap(), "0");
    assert_eq!(interpret("Multinomial[-1, 1]").unwrap(), "0");
    assert_eq!(interpret("Multinomial[-2, 5]").unwrap(), "0");
    assert_eq!(interpret("Multinomial[-3, 1]").unwrap(), "-2");
    assert_eq!(interpret("Multinomial[1, 1, -5]").unwrap(), "12");
    assert_eq!(interpret("Multinomial[0, -1]").unwrap(), "1");
  }

  #[test]
  fn two_symbolic_args() {
    // Multinomial[a, b] = Binomial[a + b, b]
    assert_eq!(
      interpret("Multinomial[a, b]").unwrap(),
      "Binomial[a + b, b]"
    );
  }

  #[test]
  fn two_args_one_numeric() {
    // Multinomial[3, x] = Binomial[3 + x, 3]
    assert_eq!(
      interpret("Multinomial[3, x]").unwrap(),
      "((1 + x)*(2 + x)*(3 + x))/6"
    );
  }

  #[test]
  fn three_symbolic_args_stay_unevaluated() {
    // Higher-arity symbolic forms stay as Multinomial (matches wolframscript).
    assert_eq!(
      interpret("Multinomial[a, b, c]").unwrap(),
      "Multinomial[a, b, c]"
    );
  }

  #[test]
  fn rational_two_args_exact() {
    // Multinomial[3, 1/2] = Binomial[7/2, 3] = 35/16 (exact, not 2.1875).
    assert_eq!(interpret("Multinomial[3, 1/2]").unwrap(), "35/16");
  }

  #[test]
  fn one_symbolic_two_integers() {
    // Multinomial[3, 4, c] = Binomial[c+7, c] * Multinomial[3, 4]
    //                     = Binomial[7+c, c] * 35
    assert_eq!(
      interpret("Multinomial[3, 4, c]").unwrap(),
      "35*Binomial[7 + c, c]"
    );
  }

  #[test]
  fn one_symbolic_with_rational() {
    // Multinomial[x, 3, 1/2] = Binomial[x+7/2, x] * Multinomial[3, 1/2]
    //                       = Binomial[x+7/2, x] * 35/16
    assert_eq!(
      interpret("Multinomial[x, 3, 1/2]").unwrap(),
      "(35*Binomial[7/2 + x, x])/16"
    );
  }

  #[test]
  fn two_symbolic_with_integer_stays_unevaluated() {
    // Orderless: args are canonically sorted (integers before symbols).
    assert_eq!(
      interpret("Multinomial[a, 3, b]").unwrap(),
      "Multinomial[3, a, b]"
    );
  }
}

mod power_mod {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("PowerMod[2, 10, 1000]").unwrap(), "24");
  }

  #[test]
  fn modular_inverse() {
    assert_eq!(interpret("PowerMod[3, -1, 7]").unwrap(), "5");
  }

  #[test]
  fn large_exponent() {
    assert_eq!(interpret("PowerMod[2, 100, 13]").unwrap(), "3");
  }

  #[test]
  fn base_zero() {
    assert_eq!(interpret("PowerMod[0, 5, 7]").unwrap(), "0");
  }

  #[test]
  fn exponent_zero() {
    assert_eq!(interpret("PowerMod[5, 0, 7]").unwrap(), "1");
  }

  #[test]
  fn negative_base() {
    assert_eq!(interpret("PowerMod[-2, 3, 7]").unwrap(), "6");
  }

  #[test]
  fn large_modulus() {
    // 2^127 - 1 is a Mersenne prime; by Fermat's little theorem, 2^(p-1) ≡ 1 (mod p)
    // so 2^p ≡ 2 (mod p), meaning PowerMod[2, 2^127-1, 2^127-1] = 2
    assert_eq!(interpret("PowerMod[2, 2^127 - 1, 2^127 - 1]").unwrap(), "2");
  }

  // PowerMod[a, 1/2, m] is the smallest nonnegative modular square root.
  #[test]
  fn sqrt_prime_modulus() {
    assert_eq!(interpret("PowerMod[3, 1/2, 11]").unwrap(), "5");
    assert_eq!(interpret("PowerMod[2, 1/2, 7]").unwrap(), "3");
    assert_eq!(interpret("PowerMod[5, 1/2, 11]").unwrap(), "4");
    assert_eq!(interpret("PowerMod[2, 1/2, 17]").unwrap(), "6");
  }

  #[test]
  fn sqrt_composite_modulus() {
    // 4 distinct roots {2, 5, 16, 19}; the smallest is returned.
    assert_eq!(interpret("PowerMod[4, 1/2, 21]").unwrap(), "2");
    assert_eq!(interpret("PowerMod[9, 1/2, 16]").unwrap(), "3");
    assert_eq!(interpret("PowerMod[1, 1/2, 24]").unwrap(), "1");
  }

  #[test]
  fn sqrt_reduces_base_mod_m() {
    // 16 ≡ 2 (mod 7); -1 ≡ 4 (mod 5).
    assert_eq!(interpret("PowerMod[16, 1/2, 7]").unwrap(), "3");
    assert_eq!(interpret("PowerMod[-1, 1/2, 5]").unwrap(), "2");
  }

  #[test]
  fn sqrt_base_zero() {
    assert_eq!(interpret("PowerMod[0, 1/2, 12]").unwrap(), "0");
  }

  #[test]
  fn sqrt_no_solution_stays_unevaluated() {
    // 3 is a quadratic non-residue mod 7.
    assert_eq!(
      interpret("PowerMod[3, 1/2, 7]").unwrap(),
      "PowerMod[3, 1/2, 7]"
    );
  }

  // PowerMod[a, 1/n, m] for n >= 3: when a is a unit and gcd(n, λ(m)) = 1 the
  // n-th root is unique and given by a^(n^-1 mod λ(m)), matching wolframscript.
  #[test]
  fn nth_root_unique_unit() {
    assert_eq!(interpret("PowerMod[5, 1/3, 11]").unwrap(), "3");
    assert_eq!(interpret("PowerMod[2, 1/3, 5]").unwrap(), "3");
    assert_eq!(interpret("PowerMod[3, 1/3, 5]").unwrap(), "2");
    assert_eq!(interpret("PowerMod[2, 1/5, 9]").unwrap(), "5");
    assert_eq!(interpret("PowerMod[10, 1/7, 13]").unwrap(), "10");
  }

  #[test]
  fn nth_root_unit_composite_modulus() {
    // gcd(3, λ(15) = 4) = 1, so the cube root of 8 mod 15 is unique.
    assert_eq!(interpret("PowerMod[8, 1/3, 15]").unwrap(), "2");
  }

  // No n-th root exists: wolframscript emits PowerMod::root and returns the
  // call unevaluated.
  #[test]
  fn nth_root_no_solution_stays_unevaluated() {
    assert_eq!(
      interpret("PowerMod[2, 1/3, 7]").unwrap(),
      "PowerMod[2, 1/3, 7]"
    );
    assert_eq!(
      interpret("PowerMod[5, 1/3, 7]").unwrap(),
      "PowerMod[5, 1/3, 7]"
    );
    assert_eq!(
      interpret("PowerMod[2, 1/5, 11]").unwrap(),
      "PowerMod[2, 1/5, 11]"
    );
  }
}

mod prime_pi {
  use super::*;

  #[test]
  fn small_values() {
    assert_eq!(interpret("PrimePi[1]").unwrap(), "0");
    assert_eq!(interpret("PrimePi[2]").unwrap(), "1");
    assert_eq!(interpret("PrimePi[10]").unwrap(), "4");
    assert_eq!(interpret("PrimePi[100]").unwrap(), "25");
  }

  #[test]
  fn zero() {
    assert_eq!(interpret("PrimePi[0]").unwrap(), "0");
  }

  #[test]
  fn negative() {
    assert_eq!(interpret("PrimePi[-5]").unwrap(), "0");
  }

  #[test]
  fn at_prime() {
    // PrimePi[7] = 4 (primes: 2, 3, 5, 7)
    assert_eq!(interpret("PrimePi[7]").unwrap(), "4");
  }

  #[test]
  fn symbolic_constants() {
    // PrimePi[E] = 1 (only prime 2 <= E ≈ 2.718)
    assert_eq!(interpret("PrimePi[E]").unwrap(), "1");
    // PrimePi[Pi] = 2 (primes 2, 3 <= Pi ≈ 3.14159)
    assert_eq!(interpret("PrimePi[Pi]").unwrap(), "2");
  }
}

mod next_prime {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("NextPrime[7]").unwrap(), "11");
  }

  #[test]
  fn from_composite() {
    assert_eq!(interpret("NextPrime[10]").unwrap(), "11");
  }

  #[test]
  fn from_one() {
    assert_eq!(interpret("NextPrime[1]").unwrap(), "2");
  }

  #[test]
  fn from_two() {
    assert_eq!(interpret("NextPrime[2]").unwrap(), "3");
  }

  #[test]
  fn from_zero() {
    assert_eq!(interpret("NextPrime[0]").unwrap(), "2");
  }

  #[test]
  fn from_negative() {
    assert_eq!(interpret("NextPrime[-5]").unwrap(), "-3");
  }

  #[test]
  fn big_integer_10_pow_100() {
    assert_eq!(
      interpret("NextPrime[10^100]").unwrap(),
      "10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000267"
    );
  }

  #[test]
  fn big_integer_10_pow_50() {
    assert_eq!(
      interpret("NextPrime[10^50]").unwrap(),
      "100000000000000000000000000000000000000000000000151"
    );
  }

  #[test]
  fn big_integer_result_is_prime() {
    assert_eq!(interpret("PrimeQ[NextPrime[10^100]]").unwrap(), "True");
  }

  #[test]
  fn prime_q_big_integer() {
    assert_eq!(interpret("PrimeQ[10^100]").unwrap(), "False");
  }

  #[test]
  fn prime_q_big_prime() {
    assert_eq!(
        interpret("PrimeQ[10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000267]").unwrap(),
        "True"
      );
  }

  #[test]
  fn prime_q_large_integer_mersenne() {
    // 2^127 - 1 fits in i128 but is too large for trial division
    assert_eq!(interpret("PrimeQ[2^127 - 1]").unwrap(), "True");
  }

  #[test]
  fn prime_q_large_integer_composite() {
    // 2^67 - 1 = 193707721 * 761838257287 — fits in i128 but is composite
    assert_eq!(interpret("PrimeQ[2^67 - 1]").unwrap(), "False");
  }

  #[test]
  fn prime_q_negative_integers() {
    // In Wolfram Language, PrimeQ tests the absolute value
    assert_eq!(interpret("PrimeQ[-7]").unwrap(), "True");
    assert_eq!(interpret("PrimeQ[-2]").unwrap(), "True");
    assert_eq!(interpret("PrimeQ[-1]").unwrap(), "False");
    assert_eq!(interpret("PrimeQ[-4]").unwrap(), "False");
    assert_eq!(interpret("PrimeQ[-100]").unwrap(), "False");
    assert_eq!(interpret("PrimeQ[0]").unwrap(), "False");
  }

  // A complex argument is tested for Gaussian primality: a+b*I (both nonzero)
  // is prime iff a^2+b^2 is a rational prime.
  #[test]
  fn prime_q_gaussian_complex() {
    assert_eq!(interpret("PrimeQ[1 + I]").unwrap(), "True");
    assert_eq!(interpret("PrimeQ[2 + I]").unwrap(), "True");
    assert_eq!(interpret("PrimeQ[2 + 3 I]").unwrap(), "True");
    assert_eq!(interpret("PrimeQ[3 + 3 I]").unwrap(), "False");
    // The GaussianIntegers option is moot for a genuinely complex argument.
    assert_eq!(
      interpret("PrimeQ[1 + I, GaussianIntegers -> False]").unwrap(),
      "True"
    );
  }

  // GaussianIntegers -> True tests Gaussian primality of a real integer: a
  // rational prime p stays prime in Z[i] iff p % 4 == 3 (so 2 and primes
  // p % 4 == 1 are composite).
  #[test]
  fn prime_q_gaussian_option_on_reals() {
    assert_eq!(
      interpret("PrimeQ[2, GaussianIntegers -> True]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PrimeQ[3, GaussianIntegers -> True]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("PrimeQ[5, GaussianIntegers -> True]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PrimeQ[7, GaussianIntegers -> True]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("PrimeQ[13, GaussianIntegers -> True]").unwrap(),
      "False"
    );
  }

  #[test]
  fn two_arg_positive_k() {
    assert_eq!(interpret("NextPrime[10, 2]").unwrap(), "13");
    assert_eq!(interpret("NextPrime[7, 1]").unwrap(), "11");
    assert_eq!(interpret("NextPrime[1, 1]").unwrap(), "2");
  }

  #[test]
  fn two_arg_negative_k() {
    assert_eq!(interpret("NextPrime[10, -1]").unwrap(), "7");
    assert_eq!(interpret("NextPrime[10, -2]").unwrap(), "5");
    assert_eq!(interpret("NextPrime[3, -1]").unwrap(), "2");
  }

  #[test]
  fn two_arg_crossing_zero() {
    assert_eq!(interpret("NextPrime[2, -1]").unwrap(), "-2");
    assert_eq!(interpret("NextPrime[1, -1]").unwrap(), "-2");
    assert_eq!(interpret("NextPrime[-2, 1]").unwrap(), "2");
    assert_eq!(interpret("NextPrime[-2, -1]").unwrap(), "-3");
    assert_eq!(interpret("NextPrime[-3, -1]").unwrap(), "-5");
  }
}

mod modular_inverse {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("ModularInverse[3, 7]").unwrap(), "5");
  }

  #[test]
  fn negative_base() {
    assert_eq!(interpret("ModularInverse[-3, 7]").unwrap(), "2");
  }

  #[test]
  fn not_invertible() {
    assert_eq!(
      interpret("ModularInverse[2, 10]").unwrap(),
      "ModularInverse[2, 10]"
    );
    assert_eq!(
      interpret("ModularInverse[0, 5]").unwrap(),
      "ModularInverse[0, 5]"
    );
  }

  #[test]
  fn various() {
    assert_eq!(interpret("ModularInverse[2, 7]").unwrap(), "4");
    assert_eq!(interpret("ModularInverse[1, 100]").unwrap(), "1");
    assert_eq!(interpret("ModularInverse[17, 19]").unwrap(), "9");
  }

  #[test]
  fn negative_modulus_uses_negative_representative() {
    // For a negative modulus n the result is the representative in (n, 0]:
    // ModularInverse[3, -7] = 5 - 7 = -2.
    assert_eq!(interpret("ModularInverse[3, -7]").unwrap(), "-2");
    assert_eq!(interpret("ModularInverse[2, -11]").unwrap(), "-5");
    assert_eq!(interpret("ModularInverse[10, -7]").unwrap(), "-2");
  }

  #[test]
  fn modulus_one_is_zero() {
    // Everything is congruent modulo (+/-)1, so the inverse is 0.
    assert_eq!(interpret("ModularInverse[5, 1]").unwrap(), "0");
    assert_eq!(interpret("ModularInverse[5, -1]").unwrap(), "0");
  }

  #[test]
  fn reduces_base_before_inverting() {
    assert_eq!(interpret("ModularInverse[100, 3]").unwrap(), "1");
    assert_eq!(interpret("ModularInverse[10, 7]").unwrap(), "5");
  }

  #[test]
  fn zero_modulus_stays_unevaluated() {
    // A zero modulus is invalid (ModularInverse::intnz).
    assert_eq!(
      interpret("ModularInverse[1, 0]").unwrap(),
      "ModularInverse[1, 0]"
    );
  }

  #[test]
  fn non_integer_arguments_stay_unevaluated() {
    // Symbolic or inexact arguments are rejected (ModularInverse::minv).
    assert_eq!(
      interpret("ModularInverse[k, n]").unwrap(),
      "ModularInverse[k, n]"
    );
    assert_eq!(
      interpret("ModularInverse[3.5, 7]").unwrap(),
      "ModularInverse[3.5, 7]"
    );
  }
}

mod multiplicative_order {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("MultiplicativeOrder[2, 7]").unwrap(), "3");
    assert_eq!(interpret("MultiplicativeOrder[3, 10]").unwrap(), "4");
    assert_eq!(interpret("MultiplicativeOrder[2, 9]").unwrap(), "6");
  }

  // Modulo 1 the ring is trivial, so the order is 1 for any a.
  #[test]
  fn modulus_one() {
    assert_eq!(interpret("MultiplicativeOrder[3, 1]").unwrap(), "1");
    assert_eq!(interpret("MultiplicativeOrder[1, 1]").unwrap(), "1");
    assert_eq!(interpret("MultiplicativeOrder[0, 1]").unwrap(), "1");
    assert_eq!(interpret("MultiplicativeOrder[-3, 1]").unwrap(), "1");
    assert_eq!(interpret("MultiplicativeOrder[100, 1]").unwrap(), "1");
  }

  // Not coprime / zero base → no order exists, stays unevaluated.
  #[test]
  fn non_coprime_unevaluated() {
    assert_eq!(
      interpret("MultiplicativeOrder[4, 6]").unwrap(),
      "MultiplicativeOrder[4, 6]"
    );
    assert_eq!(
      interpret("MultiplicativeOrder[0, 5]").unwrap(),
      "MultiplicativeOrder[0, 5]"
    );
  }

  #[test]
  fn negative_base() {
    assert_eq!(interpret("MultiplicativeOrder[-1, 5]").unwrap(), "2");
  }
}

mod bit_length {
  use super::*;

  #[test]
  fn basic_values() {
    assert_eq!(interpret("BitLength[0]").unwrap(), "0");
    assert_eq!(interpret("BitLength[1]").unwrap(), "1");
    assert_eq!(interpret("BitLength[2]").unwrap(), "2");
    assert_eq!(interpret("BitLength[7]").unwrap(), "3");
    assert_eq!(interpret("BitLength[8]").unwrap(), "4");
    assert_eq!(interpret("BitLength[255]").unwrap(), "8");
    assert_eq!(interpret("BitLength[256]").unwrap(), "9");
  }

  #[test]
  fn negative() {
    assert_eq!(interpret("BitLength[-1]").unwrap(), "0");
    assert_eq!(interpret("BitLength[-255]").unwrap(), "8");
  }
}

mod bitwise_ops {
  use super::*;

  #[test]
  fn bit_and() {
    assert_eq!(interpret("BitAnd[5, 3]").unwrap(), "1");
    assert_eq!(interpret("BitAnd[15, 6, 3]").unwrap(), "2");
  }

  #[test]
  fn bit_or() {
    assert_eq!(interpret("BitOr[5, 3]").unwrap(), "7");
    assert_eq!(interpret("BitOr[1, 2, 4]").unwrap(), "7");
  }

  #[test]
  fn bit_xor() {
    assert_eq!(interpret("BitXor[5, 3]").unwrap(), "6");
    assert_eq!(interpret("BitXor[7, 3]").unwrap(), "4");
  }

  #[test]
  fn empty_returns_identity_element() {
    // BitAnd[]/BitOr[]/BitXor[] return their identity element.
    assert_eq!(interpret("BitAnd[]").unwrap(), "-1");
    assert_eq!(interpret("BitOr[]").unwrap(), "0");
    assert_eq!(interpret("BitXor[]").unwrap(), "0");
  }

  #[test]
  fn single_argument_is_one_identity() {
    // OneIdentity: a single argument returns itself, numeric or symbolic.
    assert_eq!(interpret("BitAnd[12]").unwrap(), "12");
    assert_eq!(interpret("BitAnd[x]").unwrap(), "x");
    assert_eq!(interpret("BitOr[x]").unwrap(), "x");
    assert_eq!(interpret("BitXor[a + b]").unwrap(), "a + b");
  }

  #[test]
  fn bit_not() {
    assert_eq!(interpret("BitNot[5]").unwrap(), "-6");
    assert_eq!(interpret("BitNot[0]").unwrap(), "-1");
  }

  #[test]
  fn bit_shift_right() {
    assert_eq!(interpret("BitShiftRight[8, 2]").unwrap(), "2");
    assert_eq!(interpret("BitShiftRight[255, 4]").unwrap(), "15");
    assert_eq!(interpret("BitShiftRight[1024]").unwrap(), "512");
    assert_eq!(interpret("BitShiftRight[-8, 2]").unwrap(), "-2");
    assert_eq!(
      interpret("BitShiftRight[x, 2]").unwrap(),
      "BitShiftRight[x, 2]"
    );
  }

  // Wolfram's right shift truncates toward zero, unlike the arithmetic
  // (flooring) >> operator: BitShiftRight[-7, 1] is -3, not -4. Negative
  // shift counts swap direction with the same truncation. All outputs
  // verified against wolframscript 15.0.
  #[test]
  fn bit_shift_negative_operand_truncates() {
    assert_eq!(interpret("BitShiftRight[-7, 1]").unwrap(), "-3");
    assert_eq!(interpret("BitShiftRight[-1, 1]").unwrap(), "0");
    assert_eq!(interpret("BitShiftRight[-3, 1]").unwrap(), "-1");
    assert_eq!(interpret("BitShiftRight[-9, 2]").unwrap(), "-2");
    assert_eq!(interpret("BitShiftRight[-7]").unwrap(), "-3");
    assert_eq!(interpret("BitShiftRight[-7, -2]").unwrap(), "-28");
    assert_eq!(interpret("BitShiftLeft[-7, -1]").unwrap(), "-3");
    // BigInt operands truncate the same way
    assert_eq!(
      interpret("BitShiftRight[-2^100 - 1, 3]").unwrap(),
      "-158456325028528675187087900672"
    );
  }

  #[test]
  fn bit_shift_left() {
    assert_eq!(interpret("BitShiftLeft[1, 4]").unwrap(), "16");
    assert_eq!(interpret("BitShiftLeft[3]").unwrap(), "6");
    assert_eq!(interpret("BitShiftLeft[5, 0]").unwrap(), "5");
  }

  #[test]
  fn bit_ops_thread_over_lists() {
    // Bit{And,Or,Xor,Not,ShiftRight,ShiftLeft,Length} are all Listable.
    assert_eq!(
      interpret("BitShiftRight[{8, 16, 32}, 2]").unwrap(),
      "{2, 4, 8}"
    );
    assert_eq!(
      interpret("BitAnd[{1, 5, 12}, {3, 6, 9}]").unwrap(),
      "{1, 4, 8}"
    );
    assert_eq!(interpret("BitNot[{0, 1, 2}]").unwrap(), "{-1, -2, -3}");
  }
}

mod gcd {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("GCD[12, 8]").unwrap(), "4");
  }

  #[test]
  fn coprime() {
    assert_eq!(interpret("GCD[17, 19]").unwrap(), "1");
  }

  #[test]
  fn with_zero() {
    assert_eq!(interpret("GCD[0, 5]").unwrap(), "5");
  }

  #[test]
  fn negative() {
    assert_eq!(interpret("GCD[-12, 8]").unwrap(), "4");
  }

  #[test]
  fn multiple_args() {
    assert_eq!(interpret("GCD[24, 36, 60]").unwrap(), "12");
  }

  #[test]
  fn empty() {
    assert_eq!(interpret("GCD[]").unwrap(), "0");
  }

  #[test]
  fn big_integer() {
    assert_eq!(interpret("GCD[2^200, 123436216212]").unwrap(), "4");
  }

  #[test]
  fn big_integer_both() {
    assert_eq!(
      interpret("GCD[2^100, 2^150]").unwrap(),
      interpret("2^100").unwrap()
    );
  }

  #[test]
  fn symbolic() {
    assert_eq!(interpret("GCD[x, 5]").unwrap(), "GCD[5, x]");
  }

  // GCD of Gaussian integers via the Euclidean algorithm over Z[i], returning
  // the canonical associate (Re > 0, Im >= 0).
  #[test]
  fn gaussian_integers() {
    assert_eq!(interpret("GCD[7 + 3 I, 2]").unwrap(), "1 + I");
    assert_eq!(interpret("GCD[5 + 3 I, 2 - 8 I]").unwrap(), "1 + I");
    assert_eq!(interpret("GCD[1 + 2 I, 1 - 2 I]").unwrap(), "1");
    assert_eq!(interpret("GCD[2 + 2 I, 4]").unwrap(), "2 + 2*I");
    assert_eq!(interpret("GCD[3 + 4 I, 5]").unwrap(), "2 + I");
    assert_eq!(interpret("GCD[4 + 2 I, 6 + 4 I]").unwrap(), "2");
  }

  #[test]
  fn rationals() {
    // GCD[a/b, c/d] = GCD[a, c] / LCM[b, d]
    assert_eq!(interpret("GCD[1/2, 1/3]").unwrap(), "1/6");
    assert_eq!(interpret("GCD[2/3, 4/9]").unwrap(), "2/9");
  }

  #[test]
  fn three_rationals() {
    assert_eq!(interpret("GCD[3/4, 5/6, 1/2]").unwrap(), "1/12");
  }

  #[test]
  fn mixed_integer_and_rational() {
    // 2 = 2/1, so GCD[2, 1/3] = GCD[2, 1] / LCM[1, 3] = 1/3
    assert_eq!(interpret("GCD[2, 1/3]").unwrap(), "1/3");
  }

  #[test]
  fn lcm_no_args_warns_argm() {
    use woxi::interpret_with_stdout;
    // LCM requires at least one argument: wolframscript emits LCM::argm and
    // returns unevaluated. GCD[] is the identity 0 and warns nothing.
    let l = interpret_with_stdout("LCM[]").unwrap();
    assert_eq!(l.result, "LCM[]");
    assert!(l.warnings[0].contains(
      "LCM::argm: LCM called with 0 arguments; 1 or more arguments are expected."
    ));
    let g = interpret_with_stdout("GCD[]").unwrap();
    assert_eq!(g.result, "0");
    assert_eq!(g.warnings, [] as [std::string::String; 0]);
  }

  #[test]
  fn inexact_argument_warns() {
    use woxi::interpret_with_stdout;
    // A Real argument keeps GCD unevaluated and warns ::exact, naming the
    // first inexact argument in the Orderless-sorted form.
    let r = interpret_with_stdout("GCD[12.0, 8]").unwrap();
    assert_eq!(r.result, "GCD[8, 12.]");
    assert!(r.warnings[0].contains(
      "GCD::exact: Argument 12. in GCD[8, 12.] is not an exact number."
    ));
    // LCM behaves the same way.
    let l = interpret_with_stdout("LCM[2.5, 5]").unwrap();
    assert_eq!(l.result, "LCM[2.5, 5]");
    assert!(l.warnings[0].contains(
      "LCM::exact: Argument 2.5 in LCM[2.5, 5] is not an exact number."
    ));
    // A purely symbolic argument stays unevaluated WITHOUT a warning.
    let s = interpret_with_stdout("GCD[Pi, 2]").unwrap();
    assert_eq!(s.result, "GCD[2, Pi]");
    assert_eq!(s.warnings, [] as [std::string::String; 0]);
  }
}

mod extended_gcd {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("ExtendedGCD[6, 10]").unwrap(), "{2, {2, -1}}");
  }

  #[test]
  fn coprime() {
    assert_eq!(interpret("ExtendedGCD[2, 3]").unwrap(), "{1, {-1, 1}}");
  }

  #[test]
  fn same_divisor() {
    assert_eq!(interpret("ExtendedGCD[12, 8]").unwrap(), "{4, {1, -1}}");
  }

  #[test]
  fn with_zero() {
    assert_eq!(interpret("ExtendedGCD[0, 5]").unwrap(), "{5, {0, 1}}");
  }

  #[test]
  fn both_zero() {
    assert_eq!(interpret("ExtendedGCD[0, 0]").unwrap(), "{0, {0, 0}}");
  }

  #[test]
  fn negative() {
    assert_eq!(interpret("ExtendedGCD[-6, 10]").unwrap(), "{2, {-2, -1}}");
  }

  #[test]
  fn three_args() {
    // Verify: 6*(-14) + 10*7 + 15*1 = -84 + 70 + 15 = 1
    let result = interpret("ExtendedGCD[6, 10, 15]").unwrap();
    assert!(result.starts_with("{1, {"));
  }

  #[test]
  fn bezout_identity() {
    // Verify a*s + b*t == gcd
    assert_eq!(
      interpret("Module[{r = ExtendedGCD[6, 10]}, 6*r[[2, 1]] + 10*r[[2, 2]]]")
        .unwrap(),
      "2"
    );
  }

  #[test]
  fn symbolic() {
    assert_eq!(interpret("ExtendedGCD[x, 5]").unwrap(), "ExtendedGCD[x, 5]");
  }
}

mod lcm {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(interpret("LCM[4, 6]").unwrap(), "12");
  }

  #[test]
  fn with_zero() {
    assert_eq!(interpret("LCM[0, 5]").unwrap(), "0");
  }

  #[test]
  fn multiple_args() {
    assert_eq!(interpret("LCM[2, 3, 5]").unwrap(), "30");
  }

  #[test]
  fn big_integer() {
    assert_eq!(
      interpret("LCM[2^200, 123436216212]").unwrap(),
      "49588587967610287244150772077232914068094816317781627045866288529276928"
    );
  }

  #[test]
  fn negative() {
    assert_eq!(interpret("LCM[-4, 6]").unwrap(), "12");
  }

  #[test]
  fn symbolic() {
    assert_eq!(interpret("LCM[x, 5]").unwrap(), "LCM[5, x]");
  }

  // LCM of Gaussian integers: (a/gcd)*b over Z[i], canonical associate.
  #[test]
  fn gaussian_integers() {
    assert_eq!(interpret("LCM[2 + 2 I, 4]").unwrap(), "4");
    assert_eq!(interpret("LCM[1 + I, 1 - I]").unwrap(), "1 + I");
    assert_eq!(interpret("LCM[1 + 2 I, 2 + I]").unwrap(), "5");
  }

  #[test]
  fn rationals() {
    // LCM[a/b, c/d] = LCM[a, c] / GCD[b, d]
    assert_eq!(interpret("LCM[1/2, 1/3]").unwrap(), "1");
    assert_eq!(interpret("LCM[2/3, 4/9]").unwrap(), "4/3");
  }

  #[test]
  fn mixed_integer_and_rational() {
    // 6 = 6/1, LCM[6, 2/3] = LCM[6, 2] / GCD[1, 3] = 6/1 = 6
    assert_eq!(interpret("LCM[6, 2/3]").unwrap(), "6");
  }
}

mod jacobi_symbol {
  use super::*;

  #[test]
  fn basic_legendre() {
    assert_eq!(interpret("JacobiSymbol[1, 5]").unwrap(), "1");
    assert_eq!(interpret("JacobiSymbol[2, 5]").unwrap(), "-1");
    assert_eq!(interpret("JacobiSymbol[3, 5]").unwrap(), "-1");
    assert_eq!(interpret("JacobiSymbol[4, 5]").unwrap(), "1");
  }

  #[test]
  fn zero_numerator() {
    assert_eq!(interpret("JacobiSymbol[0, 5]").unwrap(), "0");
    assert_eq!(interpret("JacobiSymbol[0, 1]").unwrap(), "1");
  }

  #[test]
  fn denominator_one() {
    assert_eq!(interpret("JacobiSymbol[7, 1]").unwrap(), "1");
    assert_eq!(interpret("JacobiSymbol[0, 1]").unwrap(), "1");
  }

  #[test]
  fn negative_numerator() {
    // (-1/p) = (-1)^((p-1)/2)
    assert_eq!(interpret("JacobiSymbol[-1, 3]").unwrap(), "-1");
    assert_eq!(interpret("JacobiSymbol[-1, 5]").unwrap(), "1");
    assert_eq!(interpret("JacobiSymbol[-1, 7]").unwrap(), "-1");
  }

  #[test]
  fn composite_denominator() {
    assert_eq!(interpret("JacobiSymbol[2, 15]").unwrap(), "1");
    assert_eq!(interpret("JacobiSymbol[7, 15]").unwrap(), "-1");
  }

  #[test]
  fn large_values() {
    assert_eq!(interpret("JacobiSymbol[1001, 9907]").unwrap(), "-1");
  }

  #[test]
  fn table_mod_5() {
    // Complete table of Jacobi symbols for (n/5), n=0..4
    assert_eq!(
      interpret("Table[JacobiSymbol[n, 5], {n, 0, 4}]").unwrap(),
      "{0, 1, -1, -1, 1}"
    );
  }

  #[test]
  fn symbolic() {
    assert_eq!(
      interpret("JacobiSymbol[x, 5]").unwrap(),
      "JacobiSymbol[x, 5]"
    );
  }

  #[test]
  fn even_denominator_kronecker_extension() {
    // wolframscript extends JacobiSymbol[a, n] to even n via the Kronecker
    // symbol: (a/2) = 0 for even a, +1 for a ≡ ±1 (mod 8), -1 for a ≡ ±3.
    assert_eq!(interpret("JacobiSymbol[3, 4]").unwrap(), "1");
    assert_eq!(interpret("JacobiSymbol[5, 8]").unwrap(), "-1");
    assert_eq!(interpret("JacobiSymbol[7, 12]").unwrap(), "1");
    assert_eq!(interpret("JacobiSymbol[3, 2]").unwrap(), "-1");
    assert_eq!(interpret("JacobiSymbol[2, 6]").unwrap(), "0");
  }

  #[test]
  fn zero_and_negative_denominator() {
    // (a/0) = 1 iff a = ±1, else 0; negative n factors out (a/-1).
    assert_eq!(interpret("JacobiSymbol[1, 0]").unwrap(), "1");
    assert_eq!(interpret("JacobiSymbol[2, 0]").unwrap(), "0");
    assert_eq!(interpret("JacobiSymbol[-1, 0]").unwrap(), "1");
    assert_eq!(interpret("JacobiSymbol[15, -4]").unwrap(), "1");
    assert_eq!(interpret("JacobiSymbol[-3, 4]").unwrap(), "1");
  }

  #[test]
  fn matches_kronecker_symbol() {
    // For every integer pair JacobiSymbol coincides with KroneckerSymbol.
    assert_eq!(
      interpret("Table[JacobiSymbol[a, n], {a, -6, 6}, {n, -6, 6}]").unwrap(),
      interpret("Table[KroneckerSymbol[a, n], {a, -6, 6}, {n, -6, 6}]")
        .unwrap()
    );
  }
}

mod real_digits {
  use super::*;

  // A non-integer real base expands greedily; exact finite expansions end
  // in exact zeros.
  #[test]
  fn irrational_base() {
    assert_eq!(
      interpret(
        "{RealDigits[3, GoldenRatio, 8], RealDigits[10, GoldenRatio, 12], \
          RealDigits[3, Pi, 4], RealDigits[1/2, GoldenRatio, 8], \
          RealDigits[Sqrt[2], E, 8], RealDigits[GoldenRatio^3, GoldenRatio, 6]}"
      )
      .unwrap(),
      "{{{1, 0, 0, 0, 1, 0, 0, 0}, 3}, {{1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0}, 5}, \
       {{3, 0, 0, 0}, 1}, {{1, 0, 0, 1, 0, 0, 1, 0}, -1}, \
       {{1, 1, 0, 0, 2, 1, 1, 0}, 1}, {{1, 0, 0, 0, 0, 0}, 4}}"
    );
  }

  // A pure fraction's digits start at its first nonzero digit, the leading
  // zeros going into the exponent, and its period is counted from there.
  #[test]
  fn rational_leading_zeros_in_exponent() {
    assert_eq!(
      interpret(
        "{RealDigits[1/7, 2], RealDigits[1/12], RealDigits[1/300], RealDigits[1/70], \
         RealDigits[1/6, 2], RealDigits[3/1000]}"
      )
      .unwrap(),
      "{{{{1, 0, 0}}, -2}, {{8, {3}}, -1}, {{{3}}, -2}, \
       {{{1, 4, 2, 8, 5, 7}}, -1}, {{{1, 0}}, -2}, {{3}, -2}}"
    );
  }

  // An inexact zero sits where the smallest machine number would, and has
  // no digits to report; from a given position a zero is all zeros.
  #[test]
  fn inexact_zero() {
    for (input, expected) in [
      ("RealDigits[0.]", "{{0}, -323}"),
      ("RealDigits[0., 2]", "{{0}, -1075}"),
      (
        "RealDigits[0., 10, 3]",
        "{{Indeterminate, Indeterminate, Indeterminate}, -323}",
      ),
      ("RealDigits[0, 10, 3, -2]", "{{0, 0, 0}, -1}"),
      ("RealDigits[0., 10, 3, 2]", "{{0, 0, 0}, 3}"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // An exact irrational has no natural digit count; a complex number is not
  // real (wolframscript-verified).
  #[test]
  fn exact_irrational_reports_ndig() {
    for input in [
      "RealDigits[Pi]",
      "RealDigits[Sqrt[2], 2]",
      "RealDigits[1 + Pi]",
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), input);
      assert!(woxi::get_captured_messages_raw().iter().any(|m| m.contains(
        "RealDigits::ndig: The number of digits to return cannot be determined."
      )));
    }
    assert_eq!(
      interpret("RealDigits[Pi, 10, 5]").unwrap(),
      "{{3, 1, 4, 1, 5}, 1}"
    );
    clear_state();
    assert_eq!(interpret("RealDigits[1 + I]").unwrap(), "RealDigits[1 + I]");
    assert!(woxi::get_captured_messages_raw().iter().any(|m| {
      m.contains("RealDigits::realx: The value 1 + I is not a real number.")
    }));
  }

  // An arbitrary-precision number lists as many digits as it carries, in
  // the target base.
  #[test]
  fn bigfloat_digit_count_follows_precision() {
    assert_eq!(
      interpret("RealDigits[N[Pi, 20]]").unwrap(),
      "{{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4}, 1}"
    );
    assert_eq!(
      interpret("Length[First[RealDigits[N[E, 25], 2]]]").unwrap(),
      "83"
    );
    assert_eq!(
      interpret("Length[First[RealDigits[N[E, 25], 16]]]").unwrap(),
      "21"
    );
  }

  #[test]
  fn pi_20_digits() {
    assert_eq!(
      interpret("RealDigits[Pi, 10, 20]").unwrap(),
      "{{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4}, 1}"
    );
  }

  #[test]
  fn pi_base_260_5_digits() {
    // Regression for mathics test_realdigits (atomic/test_numbers.py:70).
    // Non-decimal base on Pi must route through the arbitrary-base path.
    assert_eq!(
      interpret("RealDigits[Pi, 260, 5]").unwrap(),
      "{{3, 36, 211, 172, 124}, 1}"
    );
  }

  #[test]
  fn pi_base_2_and_16() {
    assert_eq!(
      interpret("RealDigits[Pi, 2, 10]").unwrap(),
      "{{1, 1, 0, 0, 1, 0, 0, 1, 0, 0}, 2}"
    );
    assert_eq!(
      interpret("RealDigits[Pi, 16, 8]").unwrap(),
      "{{3, 2, 4, 3, 15, 6, 10, 8}, 1}"
    );
  }

  #[test]
  fn non_numeric_symbol_stays_unevaluated() {
    // Bare symbols can't be converted to digits; return unevaluated
    // (matches wolframscript).
    assert_eq!(interpret("RealDigits[abc]").unwrap(), "RealDigits[abc]");
  }

  #[test]
  fn real_in_non_decimal_base_is_padded() {
    // RealDigits[123.45, 40] should produce ~10 base-40 digits of 123.45,
    // matching wolframscript byte-for-byte.
    assert_eq!(
      interpret("RealDigits[123.45, 40]").unwrap(),
      "{{3, 3, 18, 0, 0, 0, 0, 0, 0, 0}, 2}"
    );
  }

  #[test]
  fn real_base_10_uses_decimal_literal() {
    // RealDigits[123.55555] must reflect the decimal the user typed and pad
    // with zeros, not expose the f64 rounding tail (…5,4,9,9,9,…). Regression
    // for mathics atomic/numbers.py:359.
    assert_eq!(
      interpret("RealDigits[123.55555]").unwrap(),
      "{{1, 2, 3, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0}, 3}"
    );
  }

  #[test]
  fn four_argument_start_position() {
    // RealDigits[Pi, 10, 11, -3] returns 11 digits starting at the 10^-3
    // place. Regression for mathics atomic/numbers.py:371.
    assert_eq!(
      interpret("RealDigits[Pi, 10, 11, -3]").unwrap(),
      "{{1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7}, -2}"
    );
  }

  #[test]
  fn four_argument_deep_position() {
    // The 500th decimal digit of Pi is 2.
    assert_eq!(
      interpret("RealDigits[Pi, 10, 1, -500]").unwrap(),
      "{{2}, -499}"
    );
  }

  #[test]
  fn real_digits_beyond_machine_precision_are_indeterminate() {
    // A machine-precision Real carries ~16 decimal digits; anything past that
    // is unknowable and must be reported as Indeterminate. Regression for
    // mathics atomic/numbers.py:375.
    assert_eq!(
      interpret("RealDigits[123.45, 10, 18]").unwrap(),
      "{{1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, Indeterminate, \
       Indeterminate}, 3}"
    );
  }

  #[test]
  fn real_digits_of_big_integer_lists_every_digit() {
    // Regression: integers beyond i128 fell through to a machine-precision
    // path and came back cut to 16 digits.
    assert_eq!(
      interpret("Length[First[RealDigits[3*10^56 + 7]]]").unwrap(),
      "57"
    );
    assert_eq!(
      interpret("Last[First[RealDigits[3*10^56 + 7]]]").unwrap(),
      "7"
    );
    assert_eq!(
      interpret("RealDigits[-(10^40 + 1)]").unwrap(),
      "{{1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, \
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}, 41}"
    );
    assert_eq!(
      interpret("RealDigits[2^130, 16]").unwrap(),
      "{{4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, \
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 33}"
    );
  }

  #[test]
  fn real_digits_of_big_integer_with_length_and_start() {
    assert_eq!(
      interpret("RealDigits[3*10^56 + 7, 10, 5]").unwrap(),
      "{{3, 0, 0, 0, 0}, 57}"
    );
    assert_eq!(
      interpret("Take[First[RealDigits[3*10^56 + 7, 10, 60]], -4]").unwrap(),
      "{7, 0, 0, 0}"
    );
    assert_eq!(
      interpret(
        "RealDigits[12345678901234567890123456789012345678901, 10, 4, 38]"
      )
      .unwrap(),
      "{{3, 4, 5, 6}, 39}"
    );
  }

  #[test]
  fn real_digits_of_big_rational_finds_recurring_block() {
    assert_eq!(
      interpret("RealDigits[(10^40 + 1)/7]").unwrap(),
      "{{1, 4, 2, 8, 5, 7, 1, 4, 2, 8, 5, 7, 1, 4, 2, 8, 5, 7, 1, 4, 2, 8, \
       5, 7, 1, 4, 2, 8, 5, 7, 1, 4, 2, 8, 5, 7, 1, 4, 2, 8, {7, 1, 4, 2, 8, \
       5}}, 40}"
    );
    assert_eq!(
      interpret("RealDigits[1/(2^130), 10, 3]").unwrap(),
      "{{7, 3, 4}, -39}"
    );
  }

  #[test]
  fn real_digits_base2_exact_dyadic_pads_with_zero() {
    // A machine Real carries ~53 bits, i.e. 53 base-2 digits. 23.34375 is an
    // exact dyadic (10111.01011), so the remaining digits are genuinely 0
    // (not Indeterminate), and the point sits after 5 digits. Regression for
    // RealDigits padding exact values with Indeterminate in non-decimal bases.
    assert_eq!(
      interpret("RealDigits[23.34375, 2]").unwrap(),
      "{{1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, \
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, \
       0, 0, 0, 0, 0, 0, 0}, 5}"
    );
  }

  #[test]
  fn integer_ten() {
    // RealDigits[10] yields digits {1, 0} with exponent 2.
    assert_eq!(interpret("RealDigits[10]").unwrap(), "{{1, 0}, 2}");
  }

  #[test]
  fn one_over_197_base_260_5_digits() {
    // First 5 base-260 digits of 1/197 with zero integer exponent.
    assert_eq!(
      interpret("RealDigits[1/197, 260, 5]").unwrap(),
      "{{1, 83, 38, 71, 69}, 0}"
    );
  }

  // Regression (mathics test_numbers.py:102): `RealDigits[x, b, len, p]`
  // returns digits at positions p, p-1, …, p-len+1 (exp = p + 1). The
  // rational long-division path previously ignored the `p` argument.
  #[test]
  fn one_over_197_base_260_5_digits_start_pos_neg_6() {
    assert_eq!(
      interpret("RealDigits[1/197, 260, 5, -6]").unwrap(),
      "{{246, 208, 137, 67, 80}, -5}"
    );
  }

  #[test]
  fn one_over_197_base_260_3_digits_start_pos_neg_2() {
    assert_eq!(
      interpret("RealDigits[1/197, 260, 3, -2]").unwrap(),
      "{{83, 38, 71}, -1}"
    );
  }

  #[test]
  fn one_over_197_base_260_start_pos_zero_pads_msd() {
    // start_pos = 0 includes the (zero) integer-part digit at the front.
    assert_eq!(
      interpret("RealDigits[1/197, 260, 3, 0]").unwrap(),
      "{{0, 1, 83}, 1}"
    );
  }

  #[test]
  fn one_over_197_base_260_start_pos_above_msd_zeros() {
    // start_pos = 2 is two positions above the MSD; all returned digits
    // are zero.
    assert_eq!(
      interpret("RealDigits[1/197, 260, 3, 2]").unwrap(),
      "{{0, 0, 0}, 3}"
    );
  }

  #[test]
  fn pi_part_extraction() {
    assert_eq!(
      interpret("RealDigits[Pi, 10, 10][[1]]").unwrap(),
      "{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}"
    );
  }

  #[test]
  fn pi_exponent() {
    assert_eq!(interpret("RealDigits[Pi, 10, 5][[2]]").unwrap(), "1");
  }

  #[test]
  fn e_constant() {
    assert_eq!(
      interpret("RealDigits[E, 10, 10]").unwrap(),
      "{{2, 7, 1, 8, 2, 8, 1, 8, 2, 8}, 1}"
    );
  }

  #[test]
  fn integer_value() {
    assert_eq!(
      interpret("RealDigits[42, 10, 5]").unwrap(),
      "{{4, 2, 0, 0, 0}, 2}"
    );
  }

  #[test]
  fn round_integer() {
    assert_eq!(
      interpret("RealDigits[100, 10, 5]").unwrap(),
      "{{1, 0, 0, 0, 0}, 3}"
    );
  }

  #[test]
  fn rational() {
    assert_eq!(
      interpret("RealDigits[1/7, 10, 12]").unwrap(),
      "{{1, 4, 2, 8, 5, 7, 1, 4, 2, 8, 5, 7}, 0}"
    );
  }

  #[test]
  fn one_third() {
    assert_eq!(
      interpret("RealDigits[1/3, 10, 10]").unwrap(),
      "{{3, 3, 3, 3, 3, 3, 3, 3, 3, 3}, 0}"
    );
  }

  #[test]
  fn zero() {
    assert_eq!(
      interpret("RealDigits[0, 10, 5]").unwrap(),
      "{{0, 0, 0, 0, 0}, 0}"
    );
  }

  #[test]
  fn negative_number() {
    // RealDigits uses absolute value for digits
    assert_eq!(
      interpret("RealDigits[-Pi, 10, 5]").unwrap(),
      "{{3, 1, 4, 1, 5}, 1}"
    );
  }

  #[test]
  fn small_number() {
    assert_eq!(
      interpret("RealDigits[345/100000, 10, 5]").unwrap(),
      "{{3, 4, 5, 0, 0}, -2}"
    );
  }

  #[test]
  fn large_precision() {
    // Test 1000 digits of Pi - verify first and last few digits
    assert_eq!(
      interpret("Take[RealDigits[Pi, 10, 1000][[1]], 5]").unwrap(),
      "{3, 1, 4, 1, 5}"
    );
    assert_eq!(
      interpret("Take[RealDigits[Pi, 10, 1000][[1]], -5]").unwrap(),
      "{2, 0, 1, 9, 8}"
    );
  }

  #[test]
  fn rational_repeating_one_seventh() {
    // 1/7 = 0.142857142857... (all repeating)
    assert_eq!(
      interpret("RealDigits[1/7]").unwrap(),
      "{{{1, 4, 2, 8, 5, 7}}, 0}"
    );
  }

  #[test]
  fn rational_repeating_one_third() {
    // 1/3 = 0.333... (single repeating digit)
    assert_eq!(interpret("RealDigits[1/3]").unwrap(), "{{{3}}, 0}");
  }

  #[test]
  fn rational_mixed_repeating() {
    // 7/12 = 0.58333... (non-repeating "58" then repeating "3")
    assert_eq!(interpret("RealDigits[7/12]").unwrap(), "{{5, 8, {3}}, 0}");
  }

  #[test]
  fn rational_mixed_repeating_one_sixth() {
    // 1/6 = 0.1666... (non-repeating "1" then repeating "6")
    assert_eq!(interpret("RealDigits[1/6]").unwrap(), "{{1, {6}}, 0}");
  }

  #[test]
  fn rational_terminating() {
    // 1/4 = 0.25 (terminating decimal)
    assert_eq!(interpret("RealDigits[1/4]").unwrap(), "{{2, 5}, 0}");
  }

  #[test]
  fn rational_greater_than_one() {
    // 22/7 = 3.142857142857... (integer part 3, then repeating)
    assert_eq!(
      interpret("RealDigits[22/7]").unwrap(),
      "{{3, {1, 4, 2, 8, 5, 7}}, 1}"
    );
  }

  #[test]
  fn rational_with_explicit_digits_no_repeat() {
    // With explicit num_digits, repeating pattern should NOT be detected
    assert_eq!(
      interpret("RealDigits[1/7, 10, 12]").unwrap(),
      "{{1, 4, 2, 8, 5, 7, 1, 4, 2, 8, 5, 7}, 0}"
    );
  }
}

mod coprime_q {
  use super::*;

  #[test]
  fn three_coprime() {
    assert_eq!(interpret("CoprimeQ[2, 3, 5]").unwrap(), "True");
  }

  #[test]
  fn three_not_coprime() {
    assert_eq!(interpret("CoprimeQ[2, 4, 5]").unwrap(), "False");
  }

  // GCD[0, n] = |n|, so CoprimeQ with a zero argument is True only when the
  // other value is a unit. A zero must not be coerced to 1.
  #[test]
  fn zero_argument() {
    assert_eq!(interpret("CoprimeQ[0, 0]").unwrap(), "False");
    assert_eq!(interpret("CoprimeQ[0, 5]").unwrap(), "False");
    assert_eq!(interpret("CoprimeQ[0, 1]").unwrap(), "True");
    assert_eq!(interpret("CoprimeQ[0, -1]").unwrap(), "True");
    // A zero in a triple makes the whole set non-coprime with any non-unit.
    assert_eq!(interpret("CoprimeQ[0, 5, 7]").unwrap(), "False");
  }

  // Gaussian integers are coprime iff their gcd over Z[i] is a unit.
  #[test]
  fn gaussian_integers() {
    assert_eq!(interpret("CoprimeQ[1 + 2 I, 2 + I]").unwrap(), "True");
    assert_eq!(interpret("CoprimeQ[2 + 2 I, 4]").unwrap(), "False");
    assert_eq!(interpret("CoprimeQ[1 + I, 1 - I]").unwrap(), "False");
  }

  // Single argument tests whether n is a unit (|n| == 1).
  #[test]
  fn single_argument() {
    assert_eq!(interpret("CoprimeQ[1]").unwrap(), "True");
    assert_eq!(interpret("CoprimeQ[-1]").unwrap(), "True");
    assert_eq!(interpret("CoprimeQ[5]").unwrap(), "False");
    assert_eq!(interpret("CoprimeQ[0]").unwrap(), "False");
    assert_eq!(interpret("CoprimeQ[x]").unwrap(), "False");
  }

  // CoprimeQ[] (no arguments) is False in wolframscript.
  #[test]
  fn no_arguments() {
    assert_eq!(interpret("CoprimeQ[]").unwrap(), "False");
  }

  // CoprimeQ is Listable: it threads element-wise over list arguments.
  #[test]
  fn listable_single_list() {
    assert_eq!(interpret("CoprimeQ[{6, 35}]").unwrap(), "{False, False}");
    assert_eq!(
      interpret("CoprimeQ[{1, 2, 3}]").unwrap(),
      "{True, False, False}"
    );
  }

  #[test]
  fn listable_multiple_lists() {
    // Threads pairwise: {CoprimeQ[2,4], CoprimeQ[3,9]}.
    assert_eq!(
      interpret("CoprimeQ[{2, 3}, {4, 9}]").unwrap(),
      "{False, False}"
    );
    // Scalar broadcasts: {CoprimeQ[2,5], CoprimeQ[3,5]}.
    assert_eq!(interpret("CoprimeQ[{2, 3}, 5]").unwrap(), "{True, True}");
    assert_eq!(
      interpret("CoprimeQ[{2, 4}, {3, 9}, {5, 25}]").unwrap(),
      "{True, True}"
    );
  }
}

mod prime_power_q {
  use super::*;

  #[test]
  fn prime_power_9() {
    assert_eq!(interpret("PrimePowerQ[9]").unwrap(), "True");
  }

  #[test]
  fn prime_power_52142() {
    assert_eq!(interpret("PrimePowerQ[52142]").unwrap(), "False");
  }

  #[test]
  fn prime_power_neg8() {
    assert_eq!(interpret("PrimePowerQ[-8]").unwrap(), "True");
  }

  #[test]
  fn prime_power_371293() {
    assert_eq!(interpret("PrimePowerQ[371293]").unwrap(), "True");
  }
}

mod factorial {
  use super::*;

  #[test]
  fn factorial_small() {
    assert_eq!(interpret("Factorial[0]").unwrap(), "1");
    assert_eq!(interpret("Factorial[1]").unwrap(), "1");
    assert_eq!(interpret("Factorial[2]").unwrap(), "2");
    assert_eq!(interpret("Factorial[3]").unwrap(), "6");
    assert_eq!(interpret("Factorial[4]").unwrap(), "24");
    assert_eq!(interpret("Factorial[5]").unwrap(), "120");
  }

  #[test]
  fn factorial_medium() {
    assert_eq!(interpret("Factorial[10]").unwrap(), "3628800");
    assert_eq!(interpret("Factorial[12]").unwrap(), "479001600");
    assert_eq!(interpret("Factorial[20]").unwrap(), "2432902008176640000");
  }

  #[test]
  fn factorial_big() {
    assert_eq!(
      interpret("Factorial[50]").unwrap(),
      "30414093201713378043612608166064768844377641568960512000000000000"
    );
  }

  #[test]
  fn factorial_100() {
    assert_eq!(
      interpret("Factorial[100]").unwrap(),
      "93326215443944152681699238856266700490715968264381621468592963895217599993229915608941463976156518286253697920827223758251185210916864000000000000000000000000"
    );
  }

  #[test]
  fn factorial_500_string_length() {
    // 500! has 1135 decimal digits.
    assert_eq!(
      interpret("500! // ToString // StringLength").unwrap(),
      "1135"
    );
  }

  #[test]
  fn factorial_symbolic() {
    assert_eq!(interpret("Factorial[n]").unwrap(), "n!");
  }

  #[test]
  fn factorial_of_plus_parenthesizes() {
    // `n!` binds only to the immediately preceding atom, so when Factorial's
    // argument is a Plus/Times the whole expression needs parentheses.
    assert_eq!(interpret("(a + b)!").unwrap(), "(a + b)!");
    assert_eq!(interpret("(-1 + z)!").unwrap(), "(-1 + z)!");
  }

  #[test]
  fn factorial_of_times_parenthesizes() {
    assert_eq!(interpret("(a * b)!").unwrap(), "(a*b)!");
  }

  #[test]
  fn factorial_of_unary_minus_parenthesizes() {
    assert_eq!(interpret("(-a)!").unwrap(), "(-a)!");
  }

  #[test]
  fn factorial_negative_integers() {
    // Factorial of negative integers is ComplexInfinity
    assert_eq!(interpret("Factorial[-1]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("Factorial[-2]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("Factorial[-5]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("(-1)!").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("(-3)!").unwrap(), "ComplexInfinity");
  }

  // The poles at the negative integers are ComplexInfinity for an inexact
  // (Real) argument too. Previously only -1. was caught (Gamma[0.] diverges);
  // -2., -3., ... fell through to the numeric gamma_fn, which returns a large
  // finite garbage value at the poles. Per wolframscript.
  #[test]
  fn factorial_negative_integer_reals() {
    assert_eq!(interpret("Factorial[-1.0]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("Factorial[-2.0]").unwrap(), "ComplexInfinity");
    assert_eq!(interpret("Factorial[-3.0]").unwrap(), "ComplexInfinity");
    // A negative non-integer real stays finite (Factorial[-1.5] = Gamma[-0.5]).
    let result = interpret("Factorial[-1.5]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - (-3.5449077018110318)).abs() < 1e-12);
  }

  #[test]
  fn factorial_half_integer_rational() {
    // Factorial[1/2] = Gamma[3/2] = Sqrt[Pi]/2
    assert_eq!(interpret("Factorial[1/2]").unwrap(), "Sqrt[Pi]/2");
    // Factorial[3/2] = Gamma[5/2] = (3*Sqrt[Pi])/4
    assert_eq!(interpret("Factorial[3/2]").unwrap(), "(3*Sqrt[Pi])/4");
    // Factorial[-1/2] = Gamma[1/2] = Sqrt[Pi]
    assert_eq!(interpret("Factorial[-1/2]").unwrap(), "Sqrt[Pi]");
    // Factorial[-3/2] = Gamma[-1/2] = -2*Sqrt[Pi]
    assert_eq!(interpret("Factorial[-3/2]").unwrap(), "-2*Sqrt[Pi]");
  }

  #[test]
  fn factorial_float() {
    // Factorial[0.5] = Gamma[1.5] ≈ 0.886...
    let result = interpret("Factorial[0.5]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.886226925452758).abs() < 1e-12);
    // Factorial[1.5] = Gamma[2.5] ≈ 1.329...
    let result = interpret("Factorial[1.5]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1.329340388179137).abs() < 1e-12);
    // Factorial[-0.5] = Gamma[0.5] = Sqrt[Pi] ≈ 1.7724...
    let result = interpret("Factorial[-0.5]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1.772453850905516).abs() < 1e-12);
  }

  // Prefix Not binds looser than postfix Factorial, so `!a!` must parse as
  // Not[Factorial[a]] rather than Factorial[Not[a]]. wolframscript's REPL
  // preserves the FullForm wrapper for Not, printing `FullForm[ !a!]`
  // (with the leading space disambiguating the postfix Factorial). The
  // bare head form is reachable via `ToString[FullForm[…]]`.
  #[test]
  fn not_binds_looser_than_factorial() {
    assert_eq!(interpret("!a! // FullForm").unwrap(), "FullForm[ !a!]");
    assert_eq!(
      interpret("ToString[FullForm[!a!]]").unwrap(),
      "Not[Factorial[a]]"
    );
  }

  #[test]
  fn series_at_zero_order_0() {
    // x! = 1 + O(x).
    assert_eq!(
      interpret("Series[x!, {x, 0, 0}]").unwrap(),
      "SeriesData[x, 0, {1}, 0, 1, 1]"
    );
  }

  #[test]
  fn series_at_zero_order_1() {
    // x! = 1 - EulerGamma x + O(x^2).
    assert_eq!(
      interpret("Series[x!, {x, 0, 1}]").unwrap(),
      "SeriesData[x, 0, {1, -EulerGamma}, 0, 2, 1]"
    );
  }

  #[test]
  fn series_at_zero_order_2() {
    // Matches wolframscript: named constants sort alphabetically, so the
    // third-order coefficient reads (6*EulerGamma^2 + Pi^2)/12.
    assert_eq!(
      interpret("Series[x!, {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1, -EulerGamma, (6*EulerGamma^2 + Pi^2)/12}, 0, 3, 1]"
    );
  }
}

mod factorial2 {
  use super::*;

  #[test]
  fn series_at_zero_order_0() {
    // x!! = 1 + O(x).
    assert_eq!(
      interpret("Series[x!!, {x, 0, 0}]").unwrap(),
      "SeriesData[x, 0, {1}, 0, 1, 1]"
    );
  }

  #[test]
  fn series_at_zero_order_1() {
    // x!! = 1 + (-EulerGamma + Log[2])/2 * x + O(x^2).
    assert_eq!(
      interpret("Series[x!!, {x, 0, 1}]").unwrap(),
      "SeriesData[x, 0, {1, (-EulerGamma + Log[2])/2}, 0, 2, 1]"
    );
  }

  #[test]
  fn series_at_zero_order_2() {
    // wolframscript:
    //   SeriesData[x, 0, {1, (-EulerGamma + Log[2])/2,
    //                     (6 (EulerGamma - Log[2])^2 + Pi^2 (1 + Log[64] - 6 Log[Pi]))/48}, 0, 3, 1]
    assert_eq!(
      interpret("Series[x!!, {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1, (-EulerGamma + Log[2])/2, \
       (6*(EulerGamma - Log[2])^2 + Pi^2*(1 + Log[64] - 6*Log[Pi]))/48}, 0, 3, 1]"
    );
  }

  #[test]
  fn double_factorial_odd() {
    assert_eq!(interpret("Factorial2[5]").unwrap(), "15");
    assert_eq!(interpret("Factorial2[7]").unwrap(), "105");
  }

  #[test]
  fn double_factorial_postfix_syntax() {
    // 5!! is postfix sugar for Factorial2[5].
    assert_eq!(interpret("5!!").unwrap(), "15");
  }

  #[test]
  fn double_factorial_even() {
    assert_eq!(interpret("Factorial2[6]").unwrap(), "48");
    assert_eq!(interpret("Factorial2[10]").unwrap(), "3840");
  }

  #[test]
  fn double_factorial_edge() {
    assert_eq!(interpret("Factorial2[0]").unwrap(), "1");
    assert_eq!(interpret("Factorial2[-1]").unwrap(), "1");
    assert_eq!(interpret("Factorial2[1]").unwrap(), "1");
  }
}

mod subfactorial {
  use super::*;

  #[test]
  fn subfactorial_basic() {
    assert_eq!(interpret("Subfactorial[0]").unwrap(), "1");
    assert_eq!(interpret("Subfactorial[1]").unwrap(), "0");
    assert_eq!(interpret("Subfactorial[2]").unwrap(), "1");
    assert_eq!(interpret("Subfactorial[3]").unwrap(), "2");
    assert_eq!(interpret("Subfactorial[5]").unwrap(), "44");
  }
}

mod pochhammer {
  use super::*;

  #[test]
  fn pochhammer_basic() {
    assert_eq!(interpret("Pochhammer[4, 8]").unwrap(), "6652800");
    assert_eq!(interpret("Pochhammer[1, 5]").unwrap(), "120");
    assert_eq!(interpret("Pochhammer[3, 0]").unwrap(), "1");
  }

  #[test]
  fn pochhammer_symbolic_zero() {
    // Pochhammer[a, 0] = 1 for any a, even symbolic
    assert_eq!(interpret("Pochhammer[a, 0]").unwrap(), "1");
    assert_eq!(interpret("Pochhammer[x + y, 0]").unwrap(), "1");
  }

  #[test]
  fn pochhammer_symbolic_positive_n() {
    // Pochhammer[a, n] expands for positive integer n
    assert_eq!(interpret("Pochhammer[a, 1]").unwrap(), "a");
    assert_eq!(interpret("Pochhammer[a, 3]").unwrap(), "a*(1 + a)*(2 + a)");
    assert_eq!(
      interpret("Pochhammer[a, 4]").unwrap(),
      "a*(1 + a)*(2 + a)*(3 + a)"
    );
  }

  #[test]
  fn pochhammer_symbolic_negative_n() {
    // Pochhammer[a, -n] = 1/((a-1)(a-2)...(a-n))
    assert_eq!(interpret("Pochhammer[a, -1]").unwrap(), "(-1 + a)^(-1)");
    assert_eq!(
      interpret("Pochhammer[a, -2]").unwrap(),
      "1/((-2 + a)*(-1 + a))"
    );
  }

  #[test]
  fn pochhammer_numeric_negative_n() {
    // Pochhammer[5, -2] = 1/(4*3) = 1/12
    assert_eq!(interpret("Pochhammer[5, -2]").unwrap(), "1/12");
  }

  #[test]
  fn pochhammer_symbolic_n_unevaluated() {
    // When n is also symbolic, stay unevaluated
    assert_eq!(interpret("Pochhammer[a, n]").unwrap(), "Pochhammer[a, n]");
  }

  #[test]
  fn pochhammer_half_series_order_1() {
    // Pochhammer[x, 1/2] = Sqrt[Pi] * x + O(x^2).
    assert_eq!(
      interpret("Series[Pochhammer[x, 1/2], {x, 0, 1}]").unwrap(),
      "SeriesData[x, 0, {Sqrt[Pi]}, 1, 2, 1]"
    );
  }

  #[test]
  fn pochhammer_half_series_order_2() {
    // wolframscript: SeriesData[x, 0, {Sqrt[Pi], -(Sqrt[Pi]*Log[4])}, 1, 3, 1].
    assert_eq!(
      interpret("Series[Pochhammer[x, 1/2], {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {Sqrt[Pi], -(Sqrt[Pi]*Log[4])}, 1, 3, 1]"
    );
  }

  // Exact numeric a with a non-integer rational b reduces to the closed-form
  // Gamma[a + b]/Gamma[a], matching wolframscript.
  #[test]
  fn pochhammer_rational_second_arg() {
    assert_eq!(interpret("Pochhammer[2, 1/2]").unwrap(), "(3*Sqrt[Pi])/4");
    assert_eq!(interpret("Pochhammer[3, 1/2]").unwrap(), "(15*Sqrt[Pi])/16");
    assert_eq!(interpret("Pochhammer[1/2, 1/2]").unwrap(), "1/Sqrt[Pi]");
    assert_eq!(interpret("Pochhammer[5/2, 3/2]").unwrap(), "8/Sqrt[Pi]");
  }

  #[test]
  fn pochhammer_rational_negative_second_arg() {
    // Pochhammer[2, -1/2] = Gamma[3/2]/Gamma[2] = Sqrt[Pi]/2.
    assert_eq!(interpret("Pochhammer[2, -1/2]").unwrap(), "Sqrt[Pi]/2");
  }

  #[test]
  fn pochhammer_rational_no_closed_form_stays_gamma() {
    // When the Gamma ratio has no elementary closed form it collapses to a
    // single Gamma, as in wolframscript: Pochhammer[2, 1/3] = Gamma[7/3].
    assert_eq!(interpret("Pochhammer[2, 1/3]").unwrap(), "Gamma[7/3]");
  }

  #[test]
  fn pochhammer_rational_at_gamma_pole_is_zero() {
    // a a non-positive integer makes 1/Gamma[a] vanish, so the result is 0.
    assert_eq!(interpret("Pochhammer[0, 1/2]").unwrap(), "0");
    assert_eq!(interpret("Pochhammer[-2, 1/2]").unwrap(), "0");
  }

  #[test]
  fn pochhammer_symbolic_a_rational_b_unevaluated() {
    // Symbolic a keeps Pochhammer[a, 1/2] unevaluated (matches wolframscript).
    assert_eq!(
      interpret("Pochhammer[m, 1/2]").unwrap(),
      "Pochhammer[m, 1/2]"
    );
  }
}

mod bell_b {
  use super::*;

  #[test]
  fn bell_10() {
    assert_eq!(interpret("BellB[10]").unwrap(), "115975");
  }

  #[test]
  fn bell_0() {
    assert_eq!(interpret("BellB[0]").unwrap(), "1");
  }

  #[test]
  fn bell_1() {
    assert_eq!(interpret("BellB[1]").unwrap(), "1");
  }

  #[test]
  fn bell_large_no_overflow() {
    // Regression: BellB[50] (48 digits) used to panic with i128 overflow in
    // the Bell triangle. Exact value matches wolframscript.
    assert_eq!(
      interpret("BellB[50]").unwrap(),
      "185724268771078270438257767181908917499221852770"
    );
    // The Bell polynomial path (BellB[n, x]) also accumulated Stirling
    // numbers in i128; evaluating at 1 recovers the Bell number.
    assert_eq!(
      interpret("BellB[50, 1]").unwrap(),
      "185724268771078270438257767181908917499221852770"
    );
  }

  // A concrete first argument that isn't a non-negative integer emits
  // BellB::intnm and stays unevaluated (negative integer or non-integer).
  #[test]
  fn negative_index_emits_intnm() {
    assert_eq!(interpret("BellB[-2]").unwrap(), "BellB[-2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "BellB::intnm: Non-negative machine-sized integer expected at position 1 in BellB[-2]."
      )),
      "expected BellB::intnm, got {msgs:?}"
    );
  }

  #[test]
  fn real_index_emits_intnm() {
    assert_eq!(interpret("BellB[2.5]").unwrap(), "BellB[2.5]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "BellB::intnm: Non-negative machine-sized integer expected at position 1 in BellB[2.5]."
      )),
      "expected BellB::intnm, got {msgs:?}"
    );
  }

  // A symbolic argument stays silent, and the Bell polynomial form never
  // emits the message.
  #[test]
  fn symbolic_and_polynomial_forms_stay_silent() {
    assert_eq!(interpret("BellB[x]").unwrap(), "BellB[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("BellB::intnm")),
      "unexpected intnm for symbolic arg, got {msgs:?}"
    );
    assert_eq!(interpret("BellB[-2, x]").unwrap(), "BellB[-2, x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("BellB::intnm")),
      "unexpected intnm for polynomial form, got {msgs:?}"
    );
  }
}

mod bernoulli_b {
  use super::*;

  #[test]
  fn small_values() {
    assert_eq!(interpret("BernoulliB[0]").unwrap(), "1");
    assert_eq!(interpret("BernoulliB[1]").unwrap(), "-1/2");
    assert_eq!(interpret("BernoulliB[2]").unwrap(), "1/6");
    assert_eq!(interpret("BernoulliB[6]").unwrap(), "1/42");
    assert_eq!(interpret("BernoulliB[10]").unwrap(), "5/66");
    assert_eq!(interpret("BernoulliB[3]").unwrap(), "0");
  }

  #[test]
  fn large_no_overflow() {
    // Regression: BernoulliB[60] has a huge numerator and used to panic with
    // i128 overflow in the rational recurrence. Exact value matches
    // wolframscript.
    assert_eq!(
      interpret("BernoulliB[60]").unwrap(),
      "-1215233140483755572040304994079820246041491/56786730"
    );
  }

  // A concrete first argument that isn't a non-negative integer (a negative
  // integer or a non-integer) emits BernoulliB::intnm and stays unevaluated.
  #[test]
  fn negative_index_emits_intnm() {
    assert_eq!(interpret("BernoulliB[-2]").unwrap(), "BernoulliB[-2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "BernoulliB::intnm: Non-negative machine-sized integer expected at position 1 in BernoulliB[-2]."
      )),
      "expected BernoulliB::intnm, got {msgs:?}"
    );
  }

  #[test]
  fn real_index_emits_intnm() {
    assert_eq!(interpret("BernoulliB[2.5]").unwrap(), "BernoulliB[2.5]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "BernoulliB::intnm: Non-negative machine-sized integer expected at position 1 in BernoulliB[2.5]."
      )),
      "expected BernoulliB::intnm, got {msgs:?}"
    );
  }

  // A symbolic argument stays unevaluated silently, and the two-argument
  // polynomial form never emits the message.
  #[test]
  fn symbolic_and_polynomial_forms_stay_silent() {
    assert_eq!(interpret("BernoulliB[x]").unwrap(), "BernoulliB[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("BernoulliB::intnm")),
      "unexpected intnm for symbolic arg, got {msgs:?}"
    );
    assert_eq!(interpret("BernoulliB[-2, x]").unwrap(), "BernoulliB[-2, x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("BernoulliB::intnm")),
      "unexpected intnm for polynomial form, got {msgs:?}"
    );
  }
}

mod euler_e_intnm {
  use super::*;

  // EulerE shares the intnm rule: a negative index emits EulerE::intnm and
  // stays unevaluated.
  #[test]
  fn negative_index_emits_intnm() {
    assert_eq!(interpret("EulerE[-2]").unwrap(), "EulerE[-2]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "EulerE::intnm: Non-negative machine-sized integer expected at position 1 in EulerE[-2]."
      )),
      "expected EulerE::intnm, got {msgs:?}"
    );
  }

  #[test]
  fn valid_values_unaffected() {
    assert_eq!(interpret("EulerE[4]").unwrap(), "5");
    assert_eq!(interpret("EulerE[0]").unwrap(), "1");
  }
}

mod partitions_p {
  use super::*;

  #[test]
  fn zero() {
    assert_eq!(interpret("PartitionsP[0]").unwrap(), "1");
  }

  #[test]
  fn one() {
    assert_eq!(interpret("PartitionsP[1]").unwrap(), "1");
  }

  #[test]
  fn small_values() {
    assert_eq!(
      interpret("Table[PartitionsP[k], {k, 0, 12}]").unwrap(),
      "{1, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42, 56, 77}"
    );
  }

  #[test]
  fn fifty() {
    assert_eq!(interpret("PartitionsP[50]").unwrap(), "204226");
  }

  #[test]
  fn hundred() {
    assert_eq!(interpret("PartitionsP[100]").unwrap(), "190569292");
  }

  #[test]
  fn two_hundred() {
    assert_eq!(interpret("PartitionsP[200]").unwrap(), "3972999029388");
  }

  #[test]
  fn negative() {
    assert_eq!(interpret("PartitionsP[-1]").unwrap(), "0");
  }

  #[test]
  fn symbolic() {
    assert_eq!(interpret("PartitionsP[x]").unwrap(), "PartitionsP[x]");
  }

  #[test]
  fn non_integer() {
    assert_eq!(interpret("PartitionsP[1.5]").unwrap(), "PartitionsP[1.5]");
  }
}

mod partitions_q {
  use super::*;

  #[test]
  fn base_cases() {
    assert_eq!(interpret("PartitionsQ[0]").unwrap(), "1");
    assert_eq!(interpret("PartitionsQ[1]").unwrap(), "1");
    assert_eq!(interpret("PartitionsQ[2]").unwrap(), "1");
  }

  #[test]
  fn small_values() {
    assert_eq!(interpret("PartitionsQ[3]").unwrap(), "2");
    assert_eq!(interpret("PartitionsQ[4]").unwrap(), "2");
    assert_eq!(interpret("PartitionsQ[5]").unwrap(), "3");
  }

  #[test]
  fn medium_values() {
    assert_eq!(interpret("PartitionsQ[10]").unwrap(), "10");
    assert_eq!(interpret("PartitionsQ[20]").unwrap(), "64");
    assert_eq!(interpret("PartitionsQ[50]").unwrap(), "3658");
  }

  #[test]
  fn large_value() {
    assert_eq!(interpret("PartitionsQ[100]").unwrap(), "444793");
  }

  #[test]
  fn negative() {
    assert_eq!(interpret("PartitionsQ[-1]").unwrap(), "0");
    assert_eq!(interpret("PartitionsQ[-10]").unwrap(), "0");
  }

  #[test]
  fn symbolic() {
    assert_eq!(interpret("PartitionsQ[x]").unwrap(), "PartitionsQ[x]");
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[PartitionsQ]").unwrap(),
      "{Listable, Protected}"
    );
  }
}

mod arithmetic_geometric_mean {
  use super::*;

  #[test]
  fn numeric() {
    let result = interpret("ArithmeticGeometricMean[1., 2.]")
      .unwrap()
      .parse::<f64>()
      .unwrap();
    assert!((result - 1.4567910310469068).abs() < 1e-10);
  }

  #[test]
  fn zero_arg() {
    assert_eq!(interpret("ArithmeticGeometricMean[0, 5]").unwrap(), "0");
    assert_eq!(interpret("ArithmeticGeometricMean[5, 0]").unwrap(), "0");
  }

  #[test]
  fn equal_args() {
    assert_eq!(interpret("ArithmeticGeometricMean[3, 3]").unwrap(), "3");
  }

  // AGM[a, a] = a for equal atomic arguments (bare symbols and constants);
  // compound equal arguments stay unevaluated. Verified against wolframscript.
  #[test]
  fn equal_symbolic_atoms() {
    assert_eq!(interpret("ArithmeticGeometricMean[a, a]").unwrap(), "a");
    assert_eq!(interpret("ArithmeticGeometricMean[Pi, Pi]").unwrap(), "Pi");
  }

  #[test]
  fn equal_compound_stays_unevaluated() {
    assert_eq!(
      interpret("ArithmeticGeometricMean[x + 1, x + 1]").unwrap(),
      "ArithmeticGeometricMean[1 + x, 1 + x]"
    );
    assert_eq!(
      interpret("ArithmeticGeometricMean[Sqrt[2], Sqrt[2]]").unwrap(),
      "ArithmeticGeometricMean[Sqrt[2], Sqrt[2]]"
    );
  }

  #[test]
  fn symbolic() {
    assert_eq!(
      interpret("ArithmeticGeometricMean[a, b]").unwrap(),
      "ArithmeticGeometricMean[a, b]"
    );
  }

  #[test]
  fn exact_stays_unevaluated() {
    assert_eq!(
      interpret("ArithmeticGeometricMean[1, 2]").unwrap(),
      "ArithmeticGeometricMean[1, 2]"
    );
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[ArithmeticGeometricMean]").unwrap(),
      "{Listable, NumericFunction, Orderless, Protected, ReadProtected}"
    );
  }

  #[test]
  fn zero_arg_preserves_type() {
    // A machine-real zero yields a machine-real zero; an exact zero yields 0.
    assert_eq!(interpret("ArithmeticGeometricMean[0., 5.]").unwrap(), "0.");
    assert_eq!(interpret("ArithmeticGeometricMean[3, 0.]").unwrap(), "0.");
    assert_eq!(interpret("ArithmeticGeometricMean[5., 0]").unwrap(), "0");
    assert_eq!(interpret("ArithmeticGeometricMean[0., 0.]").unwrap(), "0.");
  }

  #[test]
  fn equal_args_with_real_is_real() {
    assert_eq!(interpret("ArithmeticGeometricMean[1, 1.]").unwrap(), "1.");
    assert_eq!(
      interpret("ArithmeticGeometricMean[2.0, 2.0]").unwrap(),
      "2."
    );
  }

  #[test]
  fn negative_real_args() {
    // AGM[-a, -b] = -AGM[a, b] for same-sign reals.
    assert_eq!(
      interpret("ArithmeticGeometricMean[-2., -8.]").unwrap(),
      "-4.486057160575205"
    );
    assert_eq!(
      interpret("ArithmeticGeometricMean[-1., -1.]").unwrap(),
      "-1."
    );
  }

  // AGM[a, -a] = 0: negatives-of-each-other collapse the sequence to zero.
  // Holds for exact integers, machine reals, and symbolic negations, and
  // preserves exactness (a machine-real argument yields 0.). Verified against
  // wolframscript. Note the Orderless attribute reorders e.g. {2, -2} first,
  // which does not affect the result.
  #[test]
  fn opposite_args_are_zero() {
    assert_eq!(interpret("ArithmeticGeometricMean[-1, 1]").unwrap(), "0");
    assert_eq!(interpret("ArithmeticGeometricMean[-3, 3]").unwrap(), "0");
    assert_eq!(interpret("ArithmeticGeometricMean[2, -2]").unwrap(), "0");
    assert_eq!(interpret("ArithmeticGeometricMean[-1., 1.]").unwrap(), "0.");
    assert_eq!(interpret("ArithmeticGeometricMean[x, -x]").unwrap(), "0");
    assert_eq!(interpret("ArithmeticGeometricMean[a, -a]").unwrap(), "0");
  }

  #[test]
  fn orderless_sorts_arguments() {
    // The Orderless attribute canonicalizes the argument order.
    assert_eq!(
      interpret("ArithmeticGeometricMean[24, 6]").unwrap(),
      "ArithmeticGeometricMean[6, 24]"
    );
    assert_eq!(
      interpret("ArithmeticGeometricMean[b, a]").unwrap(),
      "ArithmeticGeometricMean[a, b]"
    );
    assert_eq!(
      interpret("ArithmeticGeometricMean[x, 2]").unwrap(),
      "ArithmeticGeometricMean[2, x]"
    );
    assert_eq!(
      interpret("ArithmeticGeometricMean[1/2, 1/8]").unwrap(),
      "ArithmeticGeometricMean[1/8, 1/2]"
    );
    assert_eq!(
      interpret("ArithmeticGeometricMean[-2, -8]").unwrap(),
      "ArithmeticGeometricMean[-8, -2]"
    );
  }

  // Machine AGM is plain double iteration, as in wolframscript — including
  // where that is an ulp off the correctly rounded value.
  #[test]
  fn machine_real_values() {
    assert_eq!(
      interpret(
        "ToString[{ArithmeticGeometricMean[1.8, 1.2], \
          ArithmeticGeometricMean[3.0, 7.0], ArithmeticGeometricMean[12, 3.9], \
          ArithmeticGeometricMean[3.9, 9/5], ArithmeticGeometricMean[-2.5, -7.25]}, \
          InputForm]"
      )
      .unwrap(),
      "{1.4848082617417828, 4.789013583140951, 7.385115155519321, \
       2.7488502874981866, -4.560944047677555}"
    );
  }

  #[test]
  fn an_underflowing_product_gives_zero() {
    assert_eq!(
      interpret("ArithmeticGeometricMean[1.*^-200, 2.*^-200]").unwrap(),
      "0."
    );
  }

  #[test]
  fn an_overflowing_product_is_rescaled() {
    assert_eq!(
      interpret(
        "ToString[{ArithmeticGeometricMean[1.*^200, 3.*^200], \
          ArithmeticGeometricMean[1.*^300, 1.*^308]}, InputForm]"
      )
      .unwrap(),
      "{1.8636167832448965*^200, 7.93052103343453*^306}"
    );
  }
}

mod random_prime {
  use super::*;
  use woxi::functions::math_ast::is_prime_i128;

  #[test]
  fn with_max() {
    // Seed for determinism
    interpret("SeedRandom[42]").unwrap();
    let result: i128 = interpret("RandomPrime[100]").unwrap().parse().unwrap();
    assert!((2..=100).contains(&result));
    assert!(is_prime_i128(result));
  }

  #[test]
  fn with_range() {
    interpret("SeedRandom[42]").unwrap();
    let result: i128 =
      interpret("RandomPrime[{10, 30}]").unwrap().parse().unwrap();
    assert!((10..=30).contains(&result));
    assert!(is_prime_i128(result));
  }

  #[test]
  fn list_of_primes() {
    interpret("SeedRandom[42]").unwrap();
    assert_eq!(interpret("Length[RandomPrime[100, 10]]").unwrap(), "10");
  }

  #[test]
  fn all_results_are_prime() {
    interpret("SeedRandom[42]").unwrap();
    assert_eq!(
      interpret("AllTrue[RandomPrime[100, 20], PrimeQ]").unwrap(),
      "True"
    );
  }

  #[test]
  fn dim_list_produces_matrix() {
    // RandomPrime[range, {2, 5}] yields a 2x5 matrix of primes (matches
    // wolframscript). Previously we rejected the dim-list with
    // "second argument must be a positive integer".
    interpret("SeedRandom[42]").unwrap();
    let result =
      interpret("Dimensions[RandomPrime[{10, 30}, {2, 5}]]").unwrap();
    assert_eq!(result, "{2, 5}");
    interpret("SeedRandom[42]").unwrap();
    let all_prime =
      interpret("AllTrue[Flatten[RandomPrime[{10, 30}, {2, 5}]], PrimeQ]")
        .unwrap();
    assert_eq!(all_prime, "True");
  }

  #[test]
  fn all_results_in_range() {
    interpret("SeedRandom[42]").unwrap();
    assert_eq!(
      interpret(
        "AllTrue[RandomPrime[{10, 50}, 20], Function[x, 10 <= x <= 50]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn range_with_single_prime() {
    interpret("SeedRandom[42]").unwrap();
    // Only prime in {14, 17} is 17
    assert_eq!(interpret("RandomPrime[{14, 17}]").unwrap(), "17");
  }

  #[test]
  fn no_primes_in_range() {
    // wolframscript emits RandomPrime::noprime and returns the expression
    // unevaluated (it does not raise an error).
    use woxi::interpret_with_stdout;
    let r = interpret_with_stdout("RandomPrime[{14, 16}]").unwrap();
    assert_eq!(r.result, "RandomPrime[{14, 16}]");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "RandomPrime::noprime: There are no primes in the specified interval."
      )),
      "missing noprime message, got: {:?}",
      r.warnings
    );
  }

  #[test]
  fn max_less_than_2() {
    // 1 is a positive integer but the interval [2, 1] has no primes, so this is
    // the noprime case (not intp). Returns unevaluated.
    use woxi::interpret_with_stdout;
    let r = interpret_with_stdout("RandomPrime[1]").unwrap();
    assert_eq!(r.result, "RandomPrime[1]");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "RandomPrime::noprime: There are no primes in the specified interval."
      )),
      "missing noprime message, got: {:?}",
      r.warnings
    );
  }

  #[test]
  fn non_positive_integer_bound_is_intp() {
    // A bound that is not a positive integer emits RandomPrime::intp (naming the
    // offending value) and returns unevaluated.
    use woxi::interpret_with_stdout;
    for (input, bad, unevaluated) in [
      ("RandomPrime[0]", "0", "RandomPrime[0]"),
      ("RandomPrime[-3]", "-3", "RandomPrime[-3]"),
      ("RandomPrime[{0, 1}]", "0", "RandomPrime[{0, 1}]"),
      ("RandomPrime[{2, 0}]", "0", "RandomPrime[{2, 0}]"),
      ("RandomPrime[{-5, -1}]", "-5", "RandomPrime[{-5, -1}]"),
    ] {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, unevaluated, "result for {input}");
      let expected =
        format!("RandomPrime::intp: {bad} is not a positive integer.");
      assert!(
        r.warnings.iter().any(|w| w.contains(&expected)),
        "missing intp message for {input}, got: {:?}",
        r.warnings
      );
    }
  }

  #[test]
  fn ordered_bounds_sample_from_sorted_range() {
    interpret("SeedRandom[42]").unwrap();
    // wolframscript orders the bounds, so {5, 2} samples primes from [2, 5].
    let result: i128 =
      interpret("RandomPrime[{5, 2}]").unwrap().parse().unwrap();
    assert!(
      [2, 3, 5].contains(&result),
      "expected a prime in [2,5], got {result}"
    );
  }

  #[test]
  fn symbolic_stays_unevaluated() {
    assert_eq!(interpret("RandomPrime[x]").unwrap(), "RandomPrime[x]");
  }

  #[test]
  fn ten_digit_prime() {
    interpret("SeedRandom[42]").unwrap();
    let result: i128 = interpret("RandomPrime[{10^9, 10^10}]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((1_000_000_000..=10_000_000_000).contains(&result));
  }
}

mod divisors_tests {
  use super::*;

  #[test]
  fn positive_integer() {
    assert_eq!(interpret("Divisors[12]").unwrap(), "{1, 2, 3, 4, 6, 12}");
  }

  #[test]
  fn negative_integer_same_as_positive() {
    assert_eq!(interpret("Divisors[-12]").unwrap(), "{1, 2, 3, 4, 6, 12}");
  }

  #[test]
  fn zero_stays_unevaluated() {
    // Divisors[0] is mathematically undefined; Wolfram leaves it
    // unevaluated.
    assert_eq!(interpret("Divisors[0]").unwrap(), "Divisors[0]");
  }

  #[test]
  fn symbolic_stays_unevaluated() {
    assert_eq!(interpret("Divisors[x]").unwrap(), "Divisors[x]");
  }

  #[test]
  fn listable_threads_over_list() {
    assert_eq!(
      interpret("Divisors[{6, 12}]").unwrap(),
      "{{1, 2, 3, 6}, {1, 2, 3, 4, 6, 12}}"
    );
  }

  #[test]
  fn listable_multiple_elements() {
    assert_eq!(
      interpret("Divisors[{1, 2, 3, 4, 5}]").unwrap(),
      "{{1}, {1, 2}, {1, 3}, {1, 2, 4}, {1, 5}}"
    );
  }

  #[test]
  fn divisors_one() {
    assert_eq!(interpret("Divisors[1]").unwrap(), "{1}");
  }

  #[test]
  fn divisors_prime() {
    assert_eq!(interpret("Divisors[7]").unwrap(), "{1, 7}");
  }
}

mod gaussian_divisors {
  use super::*;

  // Divisors over ℤ[i]: one first-quadrant representative per associate
  // class, sorted by real then imaginary part.
  #[test]
  fn gaussian_integer_arguments() {
    for (input, expected) in [
      ("Divisors[2 + I]", "{1, 2 + I}"),
      (
        "Divisors[10 + 5*I]",
        "{1, 1 + 2*I, 2 + I, 3 + 4*I, 5, 10 + 5*I}",
      ),
      // Units have only the trivial divisor class
      ("Divisors[I]", "{1}"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn gaussian_integers_option() {
    for (input, expected) in [
      // Inert prime
      ("Divisors[3, GaussianIntegers -> True]", "{1, 3}"),
      // Split prime
      (
        "Divisors[5, GaussianIntegers -> True]",
        "{1, 1 + 2*I, 2 + I, 5}",
      ),
      // Ramified and inert together
      (
        "Divisors[6, GaussianIntegers -> True]",
        "{1, 1 + I, 2, 3, 3 + 3*I, 6}",
      ),
      (
        "Divisors[4, GaussianIntegers -> True]",
        "{1, 1 + I, 2, 2 + 2*I, 4}",
      ),
      // The sign is a unit
      (
        "Divisors[-5, GaussianIntegers -> True]",
        "{1, 1 + 2*I, 2 + I, 5}",
      ),
      ("Divisors[5, GaussianIntegers -> False]", "{1, 5}"),
      // Divisors[0] stays unevaluated over ℤ[i] too
      (
        "Divisors[0, GaussianIntegers -> True]",
        "Divisors[0, GaussianIntegers -> True]",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // DivisorSigma over ℤ[i] uses the multiplicative formula over the
  // canonical primes (NOT the sum of the canonical divisor list — for 5
  // that sum would be 9 + 3 I, but wolframscript gives 4 + 8 I).
  #[test]
  fn gaussian_divisor_sigma() {
    for (input, expected) in [
      ("DivisorSigma[1, 3, GaussianIntegers -> True]", "4"),
      ("DivisorSigma[1, 5, GaussianIntegers -> True]", "4 + 8*I"),
      // Order 0 counts the associate classes
      ("DivisorSigma[0, 5, GaussianIntegers -> True]", "4"),
      // Gaussian-integer second argument without the option
      ("DivisorSigma[1, 2 + I]", "3 + I"),
      ("DivisorSigma[2, 2 + I]", "4 + 4*I"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}

mod divisor_sigma {
  use super::*;

  #[test]
  fn sum_of_divisors() {
    assert_eq!(interpret("DivisorSigma[1, 12]").unwrap(), "28");
    assert_eq!(interpret("DivisorSigma[0, 12]").unwrap(), "6");
    assert_eq!(interpret("DivisorSigma[2, 10]").unwrap(), "130");
  }

  // Sigma uses |n|, so it is defined on negatives.
  #[test]
  fn negative_uses_absolute_value() {
    assert_eq!(interpret("DivisorSigma[1, -12]").unwrap(), "28");
  }

  // 0 has no finite divisor sum; wolframscript leaves it unevaluated
  // rather than raising an error.
  #[test]
  fn zero_unevaluated() {
    assert_eq!(
      interpret("DivisorSigma[1, 0]").unwrap(),
      "DivisorSigma[1, 0]"
    );
    assert_eq!(
      interpret("DivisorSigma[0, 0]").unwrap(),
      "DivisorSigma[0, 0]"
    );
    assert_eq!(
      interpret("DivisorSigma[2, 0]").unwrap(),
      "DivisorSigma[2, 0]"
    );
  }

  #[test]
  fn symbolic_modulus_unevaluated() {
    assert_eq!(
      interpret("DivisorSigma[0, x]").unwrap(),
      "DivisorSigma[0, x]"
    );
  }

  // Negative order: DivisorSigma[-p, n] = sigma_p(n)/n^p, an exact rational.
  #[test]
  fn negative_order() {
    assert_eq!(interpret("DivisorSigma[-1, 12]").unwrap(), "7/3");
    assert_eq!(interpret("DivisorSigma[-1, 6]").unwrap(), "2");
    assert_eq!(interpret("DivisorSigma[-2, 12]").unwrap(), "35/24");
    assert_eq!(interpret("DivisorSigma[-3, 4]").unwrap(), "73/64");
    assert_eq!(interpret("DivisorSigma[-1, 7]").unwrap(), "8/7");
    assert_eq!(interpret("DivisorSigma[-1, 1]").unwrap(), "1");
  }

  // Negative order uses |n| as well.
  #[test]
  fn negative_order_negative_modulus() {
    assert_eq!(interpret("DivisorSigma[-1, -12]").unwrap(), "7/3");
  }

  // Negative order at 0 still has no divisor sum → unevaluated.
  #[test]
  fn negative_order_zero_modulus() {
    assert_eq!(
      interpret("DivisorSigma[-1, 0]").unwrap(),
      "DivisorSigma[-1, 0]"
    );
  }
}

mod carmichael_lambda {
  use super::*;

  #[test]
  fn small_values() {
    assert_eq!(
      interpret("Table[CarmichaelLambda[n], {n, 1, 20}]").unwrap(),
      "{1, 1, 2, 2, 4, 2, 6, 2, 6, 4, 10, 2, 12, 6, 4, 4, 16, 6, 18, 4}"
    );
  }

  #[test]
  fn one() {
    assert_eq!(interpret("CarmichaelLambda[1]").unwrap(), "1");
  }

  #[test]
  fn prime() {
    // For a prime p, CarmichaelLambda[p] = p - 1
    assert_eq!(interpret("CarmichaelLambda[7]").unwrap(), "6");
    assert_eq!(interpret("CarmichaelLambda[13]").unwrap(), "12");
  }

  #[test]
  fn prime_power() {
    // CarmichaelLambda[p^k] = p^(k-1)(p-1) for odd prime p
    assert_eq!(interpret("CarmichaelLambda[9]").unwrap(), "6"); // 3^2
    assert_eq!(interpret("CarmichaelLambda[27]").unwrap(), "18"); // 3^3
  }

  #[test]
  fn power_of_two() {
    assert_eq!(interpret("CarmichaelLambda[2]").unwrap(), "1");
    assert_eq!(interpret("CarmichaelLambda[4]").unwrap(), "2");
    assert_eq!(interpret("CarmichaelLambda[8]").unwrap(), "2");
    assert_eq!(interpret("CarmichaelLambda[16]").unwrap(), "4");
    assert_eq!(interpret("CarmichaelLambda[32]").unwrap(), "8");
  }

  #[test]
  fn composite() {
    assert_eq!(interpret("CarmichaelLambda[100]").unwrap(), "20");
    assert_eq!(interpret("CarmichaelLambda[12]").unwrap(), "2");
  }

  #[test]
  fn zero() {
    assert_eq!(interpret("CarmichaelLambda[0]").unwrap(), "0");
  }

  #[test]
  fn negative() {
    // CarmichaelLambda[-n] = CarmichaelLambda[n]
    assert_eq!(interpret("CarmichaelLambda[-5]").unwrap(), "4");
    assert_eq!(interpret("CarmichaelLambda[-12]").unwrap(), "2");
  }

  #[test]
  fn listable() {
    assert_eq!(
      interpret("CarmichaelLambda[{6, 12, 100}]").unwrap(),
      "{2, 2, 20}"
    );
  }
}

mod mersenne_prime_exponent {
  use super::*;

  #[test]
  fn first_ten() {
    assert_eq!(
      interpret("Table[MersennePrimeExponent[n], {n, 10}]").unwrap(),
      "{2, 3, 5, 7, 13, 17, 19, 31, 61, 89}"
    );
  }

  #[test]
  fn single_values() {
    assert_eq!(interpret("MersennePrimeExponent[1]").unwrap(), "2");
    assert_eq!(interpret("MersennePrimeExponent[5]").unwrap(), "13");
    assert_eq!(interpret("MersennePrimeExponent[20]").unwrap(), "4423");
  }

  #[test]
  fn large_index() {
    assert_eq!(interpret("MersennePrimeExponent[51]").unwrap(), "82589933");
  }
}

mod mersenne_prime_exponent_q {
  use super::*;

  // n with 2^n - 1 prime (known Mersenne prime exponents).
  #[test]
  fn exponents_are_true() {
    assert_eq!(interpret("MersennePrimeExponentQ[2]").unwrap(), "True");
    assert_eq!(interpret("MersennePrimeExponentQ[7]").unwrap(), "True");
    assert_eq!(interpret("MersennePrimeExponentQ[13]").unwrap(), "True");
    assert_eq!(interpret("MersennePrimeExponentQ[127]").unwrap(), "True");
    assert_eq!(interpret("MersennePrimeExponentQ[521]").unwrap(), "True");
  }

  // Primes whose Mersenne number is composite, and non-primes.
  #[test]
  fn non_exponents_are_false() {
    assert_eq!(interpret("MersennePrimeExponentQ[11]").unwrap(), "False");
    assert_eq!(interpret("MersennePrimeExponentQ[23]").unwrap(), "False");
    assert_eq!(interpret("MersennePrimeExponentQ[1]").unwrap(), "False");
    assert_eq!(interpret("MersennePrimeExponentQ[4]").unwrap(), "False");
    assert_eq!(interpret("MersennePrimeExponentQ[0]").unwrap(), "False");
  }

  // Non-integers and symbols are False (not unevaluated), matching
  // wolframscript.
  #[test]
  fn non_integer_is_false() {
    assert_eq!(interpret("MersennePrimeExponentQ[x]").unwrap(), "False");
    assert_eq!(interpret("MersennePrimeExponentQ[-3]").unwrap(), "False");
    assert_eq!(interpret("MersennePrimeExponentQ[7/2]").unwrap(), "False");
    assert_eq!(interpret("MersennePrimeExponentQ[5.0]").unwrap(), "False");
  }
}

mod cases {
  use super::super::super::case_helpers::assert_case;

  #[test]
  fn bit_length_1() {
    assert_case(r#"BitLength[1023]"#, r#"10"#);
  }
  #[test]
  fn bit_length_2() {
    assert_case(r#"BitLength[1023]; BitLength[100]"#, r#"7"#);
  }
  #[test]
  fn bit_length_3() {
    assert_case(r#"BitLength[1023]; BitLength[100]; BitLength[-5]"#, r#"3"#);
  }
  #[test]
  fn bit_length_4() {
    assert_case(
      r#"BitLength[1023]; BitLength[100]; BitLength[-5]; BitLength[0]"#,
      r#"0"#,
    );
  }
  #[test]
  fn digit_count_1() {
    assert_case(r#"DigitCount[1022]"#, r#"{1, 2, 0, 0, 0, 0, 0, 0, 0, 1}"#);
  }
  #[test]
  fn digit_count_2() {
    assert_case(
      r#"DigitCount[1022]; DigitCount[Floor[Pi * 10^100]]"#,
      r#"{8, 12, 12, 10, 8, 9, 8, 12, 14, 8}"#,
    );
  }
  #[test]
  fn digit_count_3() {
    assert_case(
      r#"DigitCount[1022]; DigitCount[Floor[Pi * 10^100]]; DigitCount[1022, 2]"#,
      r#"{9, 1}"#,
    );
  }
  #[test]
  fn digit_count_4() {
    assert_case(
      r#"DigitCount[1022]; DigitCount[Floor[Pi * 10^100]]; DigitCount[1022, 2]; DigitCount[1022, 2, 1]"#,
      r#"9"#,
    );
  }
  #[test]
  fn from_digits_1() {
    assert_case(r#"FromDigits["123"]"#, r#"123"#);
  }
  #[test]
  fn from_digits_2() {
    assert_case(r#"FromDigits["123"]; FromDigits[{1, 2, 3}]"#, r#"123"#);
  }
  #[test]
  fn from_digits_3() {
    assert_case(
      r#"FromDigits["123"]; FromDigits[{1, 2, 3}]; FromDigits[{1, 0, 1}, 1000]"#,
      r#"1000001"#,
    );
  }
  #[test]
  fn from_digits_4() {
    assert_case(
      r#"FromDigits["123"]; FromDigits[{1, 2, 3}]; FromDigits[{1, 0, 1}, 1000]; FromDigits[{a, b, c}, 5]"#,
      r#"5*(5*a + b) + c"#,
    );
  }
  #[test]
  fn from_digits_5() {
    assert_case(
      r#"FromDigits["123"]; FromDigits[{1, 2, 3}]; FromDigits[{1, 0, 1}, 1000]; FromDigits[{a, b, c}, 5]; FromDigits["a0"]"#,
      r#"100"#,
    );
  }
  #[test]
  fn from_digits_6() {
    assert_case(
      r#"FromDigits["123"]; FromDigits[{1, 2, 3}]; FromDigits[{1, 0, 1}, 1000]; FromDigits[{a, b, c}, 5]; FromDigits["a0"]; FromDigits["a0", 16]"#,
      r#"160"#,
    );
  }
  #[test]
  fn from_digits_7() {
    assert_case(
      r#"FromDigits["123"]; FromDigits[{1, 2, 3}]; FromDigits[{1, 0, 1}, 1000]; FromDigits[{a, b, c}, 5]; FromDigits["a0"]; FromDigits["a0", 16]; FromDigits[{}]"#,
      r#"0"#,
    );
  }
  #[test]
  fn from_digits_8() {
    assert_case(
      r#"FromDigits["123"]; FromDigits[{1, 2, 3}]; FromDigits[{1, 0, 1}, 1000]; FromDigits[{a, b, c}, 5]; FromDigits["a0"]; FromDigits["a0", 16]; FromDigits[{}]; FromDigits[""]"#,
      r#"0"#,
    );
  }
  // FromDigits[{digits, {p1, p2, ...}}] threads the decimal-point position over
  // the list, returning one value per position.
  #[test]
  fn from_digits_position_list() {
    use woxi::interpret;
    assert_eq!(
      interpret("FromDigits[{{1, 0, 1}, {-1}}]").unwrap(),
      "{101/10000}"
    );
    assert_eq!(
      interpret("FromDigits[{{1, 0, 1}, {-1, 2, 5}}]").unwrap(),
      "{101/10000, 101/10, 10100}"
    );
    // With an explicit base.
    assert_eq!(
      interpret("FromDigits[{{1, 0, 1}, {2}}, 2]").unwrap(),
      "{5/2}"
    );
    // An empty position list yields an empty list.
    assert_eq!(interpret("FromDigits[{{1, 0, 1}, {}}]").unwrap(), "{}");
    // Both elements being lists is the same threaded form.
    assert_eq!(
      interpret("FromDigits[{{1, 2}, {3, 4}}]").unwrap(),
      "{120, 1200}"
    );
    // The scalar-position form is unchanged.
    assert_eq!(
      interpret("FromDigits[{{1, 0, 1}, -1}]").unwrap(),
      "101/10000"
    );
  }
  #[test]
  fn integer_digits_1() {
    assert_case(r#"IntegerDigits[76543]"#, r#"{7, 6, 5, 4, 3}"#);
  }
  #[test]
  fn integer_digits_2() {
    assert_case(
      r#"IntegerDigits[76543]; IntegerDigits[76543, 10]"#,
      r#"{7, 6, 5, 4, 3}"#,
    );
  }
  #[test]
  fn integer_digits_3() {
    assert_case(
      r#"IntegerDigits[76543]; IntegerDigits[76543, 10]; IntegerDigits[-76543]"#,
      r#"{7, 6, 5, 4, 3}"#,
    );
  }
  #[test]
  fn integer_digits_4() {
    assert_case(
      r#"IntegerDigits[76543]; IntegerDigits[76543, 10]; IntegerDigits[-76543]; IntegerDigits[76543, 10, 3]"#,
      r#"{5, 4, 3}"#,
    );
  }
  #[test]
  fn integer_digits_5() {
    assert_case(
      r#"IntegerDigits[76543]; IntegerDigits[76543, 10]; IntegerDigits[-76543]; IntegerDigits[76543, 10, 3]; IntegerDigits[25, 8]"#,
      r#"{3, 1}"#,
    );
  }
  #[test]
  fn integer_digits_mixed_radix() {
    // IntegerDigits[n, MixedRadix[{...}]] — the inverse of FromDigits with a
    // MixedRadix base. Leading zeros are stripped.
    assert_case(
      r#"IntegerDigits[3723, MixedRadix[{60, 60, 1}]]"#,
      r#"{1, 2, 3, 0}"#,
    );
    assert_case(
      r#"IntegerDigits[65, MixedRadix[{60, 60, 1}]]"#,
      r#"{1, 5, 0}"#,
    );
    assert_case(
      r#"IntegerDigits[3661, MixedRadix[{24, 60, 60}]]"#,
      r#"{1, 1, 1}"#,
    );
    assert_case(
      r#"IntegerDigits[100, MixedRadix[{7, 24, 60, 60}]]"#,
      r#"{1, 40}"#,
    );
  }
  #[test]
  fn integer_digits_mixed_radix_overflow_and_zero() {
    // The implicit leading place absorbs whatever exceeds the radix range.
    assert_case(
      r#"IntegerDigits[100000, MixedRadix[{60, 60, 1}]]"#,
      r#"{27, 46, 40, 0}"#,
    );
    // Zero stays a single-digit list.
    assert_case(r#"IntegerDigits[0, MixedRadix[{60, 60, 1}]]"#, r#"{0}"#);
    // A negative subject uses its absolute value.
    assert_case(
      r#"IntegerDigits[-65, MixedRadix[{60, 60, 1}]]"#,
      r#"{1, 5, 0}"#,
    );
  }
  #[test]
  fn integer_digits_mixed_radix_length() {
    // The optional length pads with leading zeros or keeps the last n digits.
    assert_case(
      r#"IntegerDigits[3723, MixedRadix[{60, 60, 1}], 6]"#,
      r#"{0, 0, 1, 2, 3, 0}"#,
    );
    assert_case(
      r#"IntegerDigits[3723, MixedRadix[{60, 60, 1}], 2]"#,
      r#"{3, 0}"#,
    );
  }
  #[test]
  fn integer_digits_mixed_radix_roundtrips_fromdigits() {
    // IntegerDigits and FromDigits are inverse over a MixedRadix base.
    assert_case(
      r#"FromDigits[IntegerDigits[100000, MixedRadix[{60, 60, 1}]], MixedRadix[{60, 60, 1}]]"#,
      r#"100000"#,
    );
  }
  #[test]
  fn integer_reverse_1() {
    assert_case(r#"IntegerReverse[1234]"#, r#"4321"#);
  }
  #[test]
  fn integer_reverse_2() {
    assert_case(r#"IntegerReverse[1234]; IntegerReverse[1022, 2]"#, r#"511"#);
  }
  #[test]
  fn integer_reverse_3() {
    assert_case(
      r#"IntegerReverse[1234]; IntegerReverse[1022, 2]; IntegerReverse[-123]"#,
      r#"321"#,
    );
  }
  #[test]
  fn continued_fraction_1() {
    assert_case(
      r#"ContinuedFraction[Pi, 10]"#,
      r#"{3, 7, 15, 1, 292, 1, 1, 1, 2, 1}"#,
    );
  }
  #[test]
  fn continued_fraction_large_term_counts_are_fast() {
    // Regression: 10000 terms of Pi used to take minutes (exact big-rational
    // series with a gcd per step), which hung notebooks that call it.
    assert_case(r#"Length[ContinuedFraction[Pi, 10000]]"#, "10000");
    assert_case(r#"Length[ContinuedFraction[E, 10000]]"#, "10000");
  }
  #[test]
  fn continued_fraction_constant_prefix_is_stable() {
    assert_case(
      r#"ContinuedFraction[Pi, 6000][[1 ;; 5000]] === ContinuedFraction[Pi, 12000][[1 ;; 5000]]"#,
      "True",
    );
    assert_case(
      r#"ContinuedFraction[E, 3000][[1 ;; 2900]] === ContinuedFraction[E, 6000][[1 ;; 2900]]"#,
      "True",
    );
  }
  #[test]
  fn continued_fraction_e_pattern() {
    assert_case(
      r#"ContinuedFraction[E, 12]"#,
      r#"{2, 1, 2, 1, 1, 4, 1, 1, 6, 1, 1, 8}"#,
    );
    assert_case(r#"Take[ContinuedFraction[E, 1000], -3]"#, r#"{1, 666, 1}"#);
  }
  #[test]
  fn continued_fraction_negative_pi() {
    assert_case(r#"ContinuedFraction[-Pi, 6]"#, r#"{-4, 1, 6, 15, 1, 292}"#);
  }
  #[test]
  fn continued_fraction_2() {
    assert_case(
      r#"ContinuedFraction[Pi, 10]; ContinuedFraction[(1 + 2 Sqrt[3])/5]"#,
      r#"{0, 1, {8, 3, 34, 3}}"#,
    );
  }
  #[test]
  fn continued_fraction_3() {
    assert_case(
      r#"ContinuedFraction[Pi, 10]; ContinuedFraction[(1 + 2 Sqrt[3])/5]; ContinuedFraction[Sqrt[70]]"#,
      r#"{8, {2, 1, 2, 1, 2, 16}}"#,
    );
  }
  #[test]
  fn continued_fraction_real_1() {
    // Machine reals return only precision-justified terms.
    assert_case(r#"ContinuedFraction[3.245]"#, r#"{3, 4, 12}"#);
  }
  // A real with no nearby simple fraction (Rationalize keeps it Real) used
  // to recurse until the stack overflowed.
  #[test]
  fn continued_fraction_real_without_simple_fraction() {
    assert_case(
      r#"ContinuedFraction[Cos[0.3]]"#,
      r#"{0, 1, 21, 2, 1, 1, 3, 3, 1, 4, 1, 1, 1, 3, 1, 5, 11, 2}"#,
    );
  }
  #[test]
  fn continued_fraction_real_2() {
    assert_case(r#"ContinuedFraction[2.5]"#, r#"{2}"#);
  }
  #[test]
  fn continued_fraction_real_3() {
    assert_case(
      r#"ContinuedFraction[0.1]; ContinuedFraction[-3.245]"#,
      r#"{-3, -4, -12}"#,
    );
  }
  #[test]
  fn continued_fraction_real_4() {
    assert_case(
      r#"ContinuedFraction[3.14159]"#,
      r#"{3, 7, 15, 1, 25, 1, 7}"#,
    );
  }
  #[test]
  fn continued_fraction_real_with_count() {
    // The count caps the precision-justified terms (3.245 has only 3).
    assert_case(r#"ContinuedFraction[3.245, 2]"#, r#"{3, 4}"#);
    assert_case(r#"ContinuedFraction[3.245, 4]"#, r#"{3, 4, 12}"#);
    assert_case(r#"ContinuedFraction[2.5, 3]"#, r#"{2}"#);
  }
  #[test]
  fn continued_fraction_whole_real_unevaluated() {
    // A whole-number Real has no fractional CF terms; Wolfram leaves it as is.
    assert_case(r#"ContinuedFraction[3.]"#, r#"ContinuedFraction[3.]"#);
  }
  #[test]
  fn divisors_1() {
    assert_case(r#"Divisors[20]"#, r#"{1, 2, 4, 5, 10, 20}"#);
  }
  #[test]
  fn divisors_2() {
    assert_case(r#"Divisors[20]"#, r#"{1, 2, 4, 5, 10, 20}"#);
  }
  #[test]
  fn divisors_3() {
    assert_case(
      r#"Divisors[20]; Divisors[704]"#,
      r#"{1, 2, 4, 8, 11, 16, 22, 32, 44, 64, 88, 176, 352, 704}"#,
    );
  }
  #[test]
  fn divisors_4() {
    assert_case(
      r#"Divisors[20]; Divisors[704]; Divisors[{87, 106, 202, 305}]"#,
      r#"{{1, 3, 29, 87}, {1, 2, 53, 106}, {1, 2, 101, 202}, {1, 5, 61, 305}}"#,
    );
  }
  #[test]
  fn from_continued_fraction() {
    assert_case(
      r#"FromContinuedFraction[{3, 7, 15, 1, 292, 1, 1, 1, 2, 1}]"#,
      r#"1146408 / 364913"#,
    );
  }
  #[test]
  fn continued_fraction_of_a_quadratic_surd_stays_exact() {
    // A quadratic irrational expands periodically, so `n` terms come from the
    // exact integer recurrence. Reading them off an f64 drifts after ~20
    // terms — Project Euler 57 walks 1000 of them.
    assert_case(r#"Union[ContinuedFraction[Sqrt[2], 200]]"#, r#"{1, 2}"#);
    assert_case(
      r#"ContinuedFraction[Sqrt[13], 12]"#,
      r#"{3, 1, 1, 1, 1, 6, 1, 1, 1, 1, 6, 1}"#,
    );
    assert_case(
      r#"ContinuedFraction[GoldenRatio, 8]"#,
      r#"{1, 1, 1, 1, 1, 1, 1, 1}"#,
    );
    assert_case(
      r#"ContinuedFraction[(1 + Sqrt[5])/4, 9]"#,
      r#"{0, 1, 4, 4, 4, 4, 4, 4, 4}"#,
    );
    // The 1- and 2-argument forms keep agreeing with each other.
    assert_case(r#"ContinuedFraction[Sqrt[2]]"#, r#"{1, {2}}"#);
    assert_case(
      r#"ContinuedFraction[Pi, 10]"#,
      r#"{3, 7, 15, 1, 292, 1, 1, 1, 2, 1}"#,
    );
  }

  /// A quadratic irrational whose radical sits in a denominator
  /// (`a/b + c/(d Sqrt[s])`), or which is written as a quotient, product or
  /// power of surds, still has an eventually periodic expansion.
  #[test]
  fn continued_fraction_quadratic_irrational_any_shape() {
    assert_case(
      r#"ContinuedFraction[4/7 + 1/Sqrt[5]]"#,
      "{1, 53, {1, 1, 1, 3, 1, 4, 5, 7, 2, 1, 2, 1, 10, 4, 2, 1, 1, 1, 3, 2, \
       1, 4, 3, 1, 1, 218, 1, 1, 3, 4, 1, 2, 3, 1, 1, 1, 2, 4, 10, 1, 2, 1, 2, \
       7, 5, 4, 1, 3, 1, 1, 1, 54, 7, 19, 1, 3, 1, 1, 10, 1, 42, 1, 10, 1, 1, \
       3, 1, 19, 7, 54}}",
    );
    assert_case(
      r#"ContinuedFraction[29/5 + 11/(5 Sqrt[5])]"#,
      r#"{6, {1, 3, 1, 1, 1, 2, 8, 9, 1, 2, 1, 1, 3, 2, 5, 1}}"#,
    );
    assert_case(r#"ContinuedFraction[1/(1 + Sqrt[2])]"#, r#"{0, {2}}"#);
    assert_case(r#"ContinuedFraction[Sqrt[2/3]]"#, r#"{0, 1, {4, 2}}"#);
    assert_case(r#"ContinuedFraction[GoldenRatio^2]"#, r#"{2, {1}}"#);
    assert_case(r#"ContinuedFraction[-1/Sqrt[2]]"#, r#"{0, -1, {-2}}"#);
    // The n-term form reads its terms off the same periodic expansion.
    assert_case(
      r#"ContinuedFraction[2 + 3/(2 Sqrt[2]), 5]"#,
      r#"{3, 16, 2, 16, 2}"#,
    );
    // Two different radicands are not a quadratic irrational.
    assert_case(
      r#"ContinuedFraction[Sqrt[2] + Sqrt[3]]"#,
      r#"ContinuedFraction[Sqrt[2] + Sqrt[3]]"#,
    );
  }

  #[test]
  fn from_continued_fraction_big_convergent() {
    // The convergents of a long continued fraction outgrow i128 well before
    // the last term, so the running numerator/denominator must be BigInts
    // (Project Euler 65 sums the digits of this numerator).
    assert_case(
      r#"FromContinuedFraction[ContinuedFraction[E, 100]]"#,
      r#"6963524437876961749120273824619538346438023188214475670667 / 2561737478789858711161539537921323010415623148113041714756"#,
    );
    assert_case(
      r#"Total[IntegerDigits[Numerator[FromContinuedFraction[ContinuedFraction[E, 100]]]]]"#,
      r#"272"#,
    );
  }
  #[test]
  fn from_continued_fraction_periodic() {
    // A trailing sublist denotes the repeating block; the value is an exact
    // quadratic surd in wolframscript's canonical (P + S Sqrt[D])/Q form.
    assert_case(r#"FromContinuedFraction[{1, {2}}]"#, r#"Sqrt[2]"#);
    assert_case(r#"FromContinuedFraction[{{1}}]"#, r#"(1 + Sqrt[5])/2"#);
    assert_case(r#"FromContinuedFraction[{{2}}]"#, r#"1 + Sqrt[2]"#);
    assert_case(
      r#"FromContinuedFraction[{1, 2, {3, 4}}]"#,
      r#"(4 + Sqrt[3])/4"#,
    );
    assert_case(r#"FromContinuedFraction[{0, {1}}]"#, r#"(-1 + Sqrt[5])/2"#);
    assert_case(r#"FromContinuedFraction[{-1, {2}}]"#, r#"-2 + Sqrt[2]"#);
    assert_case(r#"FromContinuedFraction[{{2, 3}}]"#, r#"(3 + Sqrt[15])/3"#);
  }
  #[test]
  fn from_continued_fraction_periodic_invalid() {
    // The repeating block must be the last element; otherwise unevaluated.
    assert_case(
      r#"FromContinuedFraction[{1, {2}, 3}]"#,
      r#"FromContinuedFraction[{1, {2}, 3}]"#,
    );
  }
  #[test]
  fn next_prime_1() {
    assert_case(r#"NextPrime[100]"#, r#"101"#);
  }
  #[test]
  fn next_prime_2() {
    assert_case(r#"NextPrime[100]; NextPrime[100.5, 2]"#, r#"103"#);
  }
  #[test]
  fn next_prime_3() {
    assert_case(
      r#"NextPrime[100]; NextPrime[100.5, 2]; NextPrime[100, 2.5]"#,
      r#"NextPrime[100, 2.5]"#,
    );
  }
  #[test]
  fn next_prime_4() {
    assert_case(
      r#"NextPrime[100]; NextPrime[100.5, 2]; NextPrime[100, 2.5]; NextPrime[100, -1]"#,
      r#"97"#,
    );
  }
  #[test]
  fn powers_representations_1() {
    assert_case(
      r#"PowersRepresentations[1729, 2, 3]"#,
      r#"{{1, 12}, {9, 10}}"#,
    );
  }
  #[test]
  fn powers_representations_2() {
    assert_case(
      r#"PowersRepresentations[1729, 2, 3]; PowersRepresentations[25, 2, 2]"#,
      r#"{{0, 5}, {3, 4}}"#,
    );
  }
  #[test]
  fn powers_representations_3() {
    assert_case(
      r#"PowersRepresentations[1729, 2, 3]; PowersRepresentations[25, 2, 2]; PowersRepresentations[25, 3, 2]"#,
      r#"{{0, 0, 5}, {0, 3, 4}}"#,
    );
  }
  #[test]
  fn prime_1() {
    assert_case(r#"Prime[1]"#, r#"2"#);
  }
  #[test]
  fn prime_2() {
    assert_case(r#"Prime[1]; Prime[167]"#, r#"991"#);
  }
  #[test]
  fn prime_3() {
    assert_case(
      r#"Prime[1]; Prime[167]; Prime[{5, 10, 15}]"#,
      r#"{11, 29, 47}"#,
    );
  }
  // Prime requires an exact positive integer; wolframscript rejects any Real
  // index (even integer-valued like 3.0), leaving the call unevaluated rather
  // than computing Prime[3] == 5.
  #[test]
  fn prime_real_index_unevaluated() {
    assert_case(r#"Prime[3.0]"#, r#"Prime[3.]"#);
    assert_case(r#"Prime[2.5]"#, r#"Prime[2.5]"#);
  }
  #[test]
  fn prime_pi_1() {
    assert_case(r#"PrimePi[2]"#, r#"1"#);
  }
  #[test]
  fn prime_pi_2() {
    assert_case(r#"PrimePi[2]; PrimePi[100]"#, r#"25"#);
  }
  #[test]
  fn prime_pi_3() {
    assert_case(r#"PrimePi[2]; PrimePi[100]; PrimePi[-1]"#, r#"0"#);
  }
  #[test]
  fn prime_pi_4() {
    assert_case(
      r#"PrimePi[2]; PrimePi[100]; PrimePi[-1]; PrimePi[3.5]"#,
      r#"2"#,
    );
  }
  #[test]
  fn prime_pi_5() {
    assert_case(
      r#"PrimePi[2]; PrimePi[100]; PrimePi[-1]; PrimePi[3.5]; PrimePi[E]"#,
      r#"1"#,
    );
  }
  #[test]
  fn integer_length_1() {
    assert_case(
      r#"Mod[$RandomState, 10^100]; IntegerLength[$RandomState]"#,
      r#"578"#,
    );
  }
  #[test]
  fn integer_exponent_1() {
    assert_case(r#"IntegerExponent[16, 2]"#, r#"4"#);
  }
  #[test]
  fn integer_exponent_2() {
    assert_case(
      r#"IntegerExponent[16, 2]; IntegerExponent[-510000]"#,
      r#"4"#,
    );
  }
  #[test]
  fn integer_exponent_3() {
    assert_case(
      r#"IntegerExponent[16, 2]; IntegerExponent[-510000]; IntegerExponent[10, b]"#,
      r#"IntegerExponent[10, b]"#,
    );
  }
  #[test]
  fn integer_length_2() {
    assert_case(r#"IntegerLength[123456]"#, r#"6"#);
  }
  #[test]
  fn integer_length_3() {
    assert_case(
      r#"IntegerLength[123456]; IntegerLength[10^10000]"#,
      r#"10001"#,
    );
  }
  #[test]
  fn integer_length_4() {
    assert_case(
      r#"IntegerLength[123456]; IntegerLength[10^10000]; IntegerLength[-10^1000]"#,
      r#"1001"#,
    );
  }
  #[test]
  fn integer_length_5() {
    assert_case(
      r#"IntegerLength[123456]; IntegerLength[10^10000]; IntegerLength[-10^1000]; IntegerLength[8, 2]"#,
      r#"4"#,
    );
  }
  #[test]
  fn number_digit_1() {
    assert_case(r#"NumberDigit[210.345, 2]"#, r#"2"#);
  }
  #[test]
  fn number_digit_2() {
    assert_case(
      r#"NumberDigit[210.345, 2]; NumberDigit[210.345, -1]"#,
      r#"3"#,
    );
  }
  #[test]
  fn real_digits_1() {
    assert_case(
      r#"RealDigits[123.55555]"#,
      r#"{{1, 2, 3, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0}, 3}"#,
    );
  }
  #[test]
  fn real_digits_2() {
    assert_case(
      r#"RealDigits[123.55555]; RealDigits[19 / 7]"#,
      r#"{{2, {7, 1, 4, 2, 8, 5}}, 1}"#,
    );
  }
  #[test]
  fn real_digits_3() {
    assert_case(
      r#"RealDigits[123.55555]; RealDigits[19 / 7]; RealDigits[Pi, 10, 1, -500]; RealDigits[Pi, 10, 11, -3]"#,
      r#"{{1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7}, -2}"#,
    );
  }
  #[test]
  fn real_digits_4() {
    assert_case(
      r#"RealDigits[123.55555]; RealDigits[19 / 7]; RealDigits[Pi, 10, 1, -500]; RealDigits[Pi, 10, 11, -3]; RealDigits[123.45, 10, 18]"#,
      r#"{{1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, Indeterminate, Indeterminate}, 3}"#,
    );
  }
  #[test]
  fn real_digits_5() {
    assert_case(
      r#"RealDigits[123.55555]; RealDigits[19 / 7]; RealDigits[Pi, 10, 1, -500]; RealDigits[Pi, 10, 11, -3]; RealDigits[123.45, 10, 18]; RealDigits[Pi, 10, 25]"#,
      r#"{{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3}, 1}"#,
    );
  }
  #[test]
  fn real_digits_6() {
    assert_case(
      r#"RealDigits[123.55555]; RealDigits[19 / 7]; RealDigits[Pi, 10, 1, -500]; RealDigits[Pi, 10, 11, -3]; RealDigits[123.45, 10, 18]; RealDigits[Pi, 10, 25]; RealDigits[10]"#,
      r#"{{1, 0}, 2}"#,
    );
  }
  #[test]
  fn factorial2() {
    assert_case(r#"5!!; Factorial2[-3]"#, r#"-1"#);
  }
  #[test]
  fn plus() {
    assert_case(r#"5!!; Factorial2[-3]; I!! + 1"#, r#"1 + I!!"#);
  }
  #[test]
  fn pochhammer_1() {
    assert_case(r#"Pochhammer[1, 3]"#, r#"6"#);
  }
  #[test]
  fn pochhammer_2() {
    assert_case(
      r#"Pochhammer[1, 3]; Pochhammer[1, 3] == Pochhammer[2, 2]"#,
      r#"True"#,
    );
  }
  #[test]
  fn subfactorial_1() {
    assert_case(r#"Subfactorial[{0, 1, 2, 3}]"#, r#"{1, 0, 1, 2}"#);
  }
  #[test]
  fn subfactorial_2() {
    assert_case(
      r#"Subfactorial[{0, 1, 2, 3}]; Subfactorial[6.0]"#,
      r#"265."#,
    );
  }
  #[test]
  fn bell_b_1() {
    assert_case(r#"BellB[10]"#, r#"115975"#);
  }
  #[test]
  fn bell_b_2() {
    assert_case(
      r#"BellB[10]; BellB[5, x]"#,
      r#"x + 15*x^2 + 25*x^3 + 10*x^4 + x^5"#,
    );
  }
  #[test]
  fn binomial_1() {
    assert_case(r#"Binomial[5, 3]"#, r#"10"#);
  }
  #[test]
  fn binomial_2() {
    assert_case(
      r#"Binomial[5, 3]; Binomial[10.5,3.2]"#,
      r#"165.28610936725698"#,
    );
  }
  #[test]
  fn binomial_3() {
    assert_case(
      r#"Binomial[5, 3]; Binomial[10.5,3.2]; Binomial[10, -2]"#,
      r#"0"#,
    );
  }
  #[test]
  fn binomial_4() {
    assert_case(
      r#"Binomial[5, 3]; Binomial[10.5,3.2]; Binomial[10, -2]; Binomial[-10.5, -3.5]"#,
      r#"0"#,
    );
  }
  #[test]
  fn multinomial_1() {
    assert_case(r#"Multinomial[2, 3, 4, 5]"#, r#"2522520"#);
  }
  #[test]
  fn multinomial_2() {
    assert_case(r#"Multinomial[2, 3, 4, 5]; Multinomial[]"#, r#"1"#);
  }
  #[test]
  fn multinomial_3() {
    assert_case(
      r#"Multinomial[2, 3, 4, 5]; Multinomial[]; Multinomial[a, b, c]"#,
      r#"Multinomial[a, b, c]"#,
    );
  }
  #[test]
  fn multinomial_4() {
    assert_case(
      r#"Multinomial[2, 3, 4, 5]; Multinomial[]; Multinomial[a, b, c]; Multinomial[2, 3]"#,
      r#"10"#,
    );
  }
  #[test]
  fn bernoulli_b() {
    assert_case(r#"BernoulliB[42]"#, r#"1520097643918070802691 / 1806"#);
  }
  #[test]
  fn fibonacci_1() {
    assert_case(r#"Fibonacci[0]"#, r#"0"#);
  }
  #[test]
  fn fibonacci_2() {
    assert_case(r#"Fibonacci[0]; Fibonacci[1]"#, r#"1"#);
  }
  #[test]
  fn fibonacci_3() {
    assert_case(r#"Fibonacci[0]; Fibonacci[1]; Fibonacci[10]"#, r#"55"#);
  }
  #[test]
  fn fibonacci_4() {
    assert_case(
      r#"Fibonacci[0]; Fibonacci[1]; Fibonacci[10]; Fibonacci[200]"#,
      r#"280571172992510140037611932413038677189525"#,
    );
  }
  #[test]
  fn fibonacci_5() {
    assert_case(
      r#"Fibonacci[0]; Fibonacci[1]; Fibonacci[10]; Fibonacci[200]; Fibonacci[7, x]"#,
      r#"1 + 6*x^2 + 5*x^4 + x^6"#,
    );
  }
  #[test]
  fn linear_recurrence_1() {
    assert_case(
      r#"LinearRecurrence[{1, 1}, {1, 1}, 10]"#,
      r#"{1, 1, 2, 3, 5, 8, 13, 21, 34, 55}"#,
    );
  }
  #[test]
  fn linear_recurrence_2() {
    assert_case(
      r#"LinearRecurrence[{1, 1}, {1, 1}, 10]; LinearRecurrence[{1, 1}, {1, 1}, {3, 5}]"#,
      r#"{2, 3, 5}"#,
    );
  }
  #[test]
  fn linear_recurrence_3() {
    assert_case(
      r#"LinearRecurrence[{1, 1}, {1, 1}, 10]; LinearRecurrence[{1, 1}, {1, 1}, {3, 5}]; LinearRecurrence[{1, 1}, {1, 1}, {6}]"#,
      r#"{8}"#,
    );
  }
  #[test]
  fn divisible_1() {
    assert_case(r#"Divisible[10, 2]"#, r#"True"#);
  }
  #[test]
  fn divisible_2() {
    assert_case(r#"Divisible[10, 2]; Divisible[2, 10]"#, r#"False"#);
  }
  #[test]
  fn gcd_1() {
    assert_case(r#"GCD[20, 30]"#, r#"10"#);
  }
  #[test]
  fn gcd_2() {
    assert_case(r#"GCD[20, 30]; GCD[10, y]"#, r#"GCD[10, y]"#);
  }
  #[test]
  fn gcd_3() {
    assert_case(
      r#"GCD[20, 30]; GCD[10, y]; GCD[4, {10, 11, 12, 13, 14}]"#,
      r#"{2, 1, 4, 1, 2}"#,
    );
  }
  #[test]
  fn lcm_1() {
    assert_case(r#"LCM[15, 20]"#, r#"60"#);
  }
  #[test]
  fn lcm_2() {
    assert_case(r#"LCM[15, 20]; LCM[20, 30, 40, 50]"#, r#"600"#);
  }
  #[test]
  fn modular_inverse() {
    assert_case(r#"ModularInverse[2, 3]"#, r#"2"#);
  }
  #[test]
  fn power_mod() {
    assert_case(r#"PowerMod[7, 2, 5]"#, r#"4"#);
  }
  #[test]
  fn divisors_5() {
    assert_case(r#"Divisors[0]"#, r#"Divisors[0]"#);
  }
  #[test]
  fn divisors_6() {
    assert_case(
      r#"Divisors[0]; Divisors[{-206, -502, -1702, 9}]"#,
      r#"{{1, 2, 103, 206}, {1, 2, 251, 502}, {1, 2, 23, 37, 46, 74, 851, 1702}, {1, 3, 9}}"#,
    );
  }
  #[test]
  fn binomial_5() {
    assert_case(r#"Binomial[-10, -3.5]"#, r#"ComplexInfinity"#);
  }
  // Regression: the generalized-binomial branch (non-integer/symbolic n with
  // a non-negative integer k) used to accumulate k! in an i128, which
  // overflows and panics once k >= 34. It now accumulates in a BigInt.
  #[test]
  fn binomial_6_large_k_no_overflow() {
    assert_case(
      r#"Binomial[1/2, 40]"#,
      r#"-340212685864987900195 / 302231454903657293676544"#,
    );
  }
  #[test]
  fn binomial_7_large_k_negative_integer_real_no_overflow() {
    // Binomial[r, rr] with r a whole-number machine real (so it stays in the
    // generalized branch instead of the exact-integer one) and rr >= 34 is
    // exactly what a `Sum[Binomial[r, rr] x^rr, {rr, 1, 39}]` with r = -1.
    // evaluates, as seen in the "Convergence of the Binomial Series"
    // Demonstration.
    assert_case(r#"Binomial[-1., 34]"#, r#"0.9999999999999999"#);
  }
}

mod farey_sequence {
  use super::super::super::case_helpers::assert_case;

  #[test]
  fn full_sequences() {
    assert_case(
      r#"FareySequence[5]"#,
      r#"{0, 1/5, 1/4, 1/3, 2/5, 1/2, 3/5, 2/3, 3/4, 4/5, 1}"#,
    );
    assert_case(r#"FareySequence[1]"#, r#"{0, 1}"#);
    assert_case(
      r#"FareySequence[8]"#,
      r#"{0, 1/8, 1/7, 1/6, 1/5, 1/4, 2/7, 1/3, 3/8, 2/5, 3/7, 1/2, 4/7, 3/5, 5/8, 2/3, 5/7, 3/4, 4/5, 5/6, 6/7, 7/8, 1}"#,
    );
  }

  #[test]
  fn indexed_elements() {
    assert_case(r#"FareySequence[6, 3]"#, r#"1/5"#);
    assert_case(r#"FareySequence[5, 11]"#, r#"1"#);
    assert_case(r#"FareySequence[2, 3]"#, r#"1"#);
  }

  #[test]
  fn non_positive_order_messages_null() {
    // FareySequence::intpm message, result Null (1-argument form only)
    assert_case(r#"FareySequence[0]"#, r#"Null"#);
    assert_case(r#"FareySequence[-1]"#, r#"Null"#);
  }

  #[test]
  fn silently_unevaluated_forms() {
    // Out-of-range positive rank messages FareySequence::rank
    assert_case(r#"FareySequence[5, 100]"#, r#"FareySequence[5, 100]"#);
    // Rank 0, non-positive order in rank form, and symbolic/rational
    // arguments all stay quiet
    assert_case(r#"FareySequence[5, 0]"#, r#"FareySequence[5, 0]"#);
    assert_case(r#"FareySequence[0, 1]"#, r#"FareySequence[0, 1]"#);
    assert_case(r#"FareySequence[n]"#, r#"FareySequence[n]"#);
    assert_case(r#"FareySequence[5/2]"#, r#"FareySequence[5/2]"#);
    assert_case(r#"FareySequence[3, x]"#, r#"FareySequence[3, x]"#);
  }
}

mod number_expand {
  use super::super::super::case_helpers::assert_case;

  #[test]
  fn decimal_place_values() {
    assert_case(r#"NumberExpand[325]"#, r#"{300, 20, 5}"#);
    assert_case(r#"NumberExpand[12345]"#, r#"{10000, 2000, 300, 40, 5}"#);
    // Zero digits stay in the list
    assert_case(r#"NumberExpand[305]"#, r#"{300, 0, 5}"#);
    assert_case(r#"NumberExpand[1000]"#, r#"{1000, 0, 0, 0}"#);
    assert_case(r#"NumberExpand[0]"#, r#"{0}"#);
    // Each term carries the sign
    assert_case(r#"NumberExpand[-325]"#, r#"{-300, -20, -5}"#);
  }

  #[test]
  fn other_bases() {
    assert_case(
      r#"NumberExpand[325, 2]"#,
      r#"{256, 0, 64, 0, 0, 0, 4, 0, 1}"#,
    );
    assert_case(r#"NumberExpand[7, 2]"#, r#"{4, 2, 1}"#);
    assert_case(r#"NumberExpand[-7, 2]"#, r#"{-4, -2, -1}"#);
    assert_case(r#"NumberExpand[325, 16]"#, r#"{256, 64, 5}"#);
    assert_case(r#"NumberExpand[0, 2]"#, r#"{0}"#);
  }

  #[test]
  fn rationals_stay_whole() {
    // No positional expansion for exact non-integers, base ignored
    assert_case(r#"NumberExpand[1/3]"#, r#"{1/3}"#);
    assert_case(r#"NumberExpand[-1/3]"#, r#"{-1/3}"#);
    assert_case(r#"NumberExpand[1/3, 2]"#, r#"{1/3}"#);
    assert_case(r#"NumberExpand[5/2]"#, r#"{5/2}"#);
  }

  // NumberExpand[x, b, len] gives exactly len elements: shorter than the digit
  // count sums the low terms into the last, longer pads with trailing zeros.
  #[test]
  fn explicit_length() {
    assert_case(r#"NumberExpand[12345, 10, 2]"#, r#"{10000, 2345}"#);
    assert_case(r#"NumberExpand[12345, 10, 3]"#, r#"{10000, 2000, 345}"#);
    assert_case(
      r#"NumberExpand[12345, 10, 5]"#,
      r#"{10000, 2000, 300, 40, 5}"#,
    );
    assert_case(r#"NumberExpand[12345, 10, 1]"#, r#"{12345}"#);
    assert_case(r#"NumberExpand[255, 2, 3]"#, r#"{128, 64, 63}"#);
    // len exceeding the digit count pads with trailing zeros.
    assert_case(r#"NumberExpand[7, 10, 3]"#, r#"{7, 0, 0}"#);
    assert_case(r#"NumberExpand[0, 10, 3]"#, r#"{0, 0, 0}"#);
    // Sign is carried into the summed tail.
    assert_case(r#"NumberExpand[-157, 10, 2]"#, r#"{-100, -57}"#);
  }

  #[test]
  fn invalid_input_handling() {
    // Integer base below 2 messages NumberExpand::rbase (even when the
    // value itself would not expand)
    assert_case(r#"NumberExpand[325, 1]"#, r#"NumberExpand[325, 1]"#);
    assert_case(r#"NumberExpand[1/3, 1]"#, r#"NumberExpand[1/3, 1]"#);
    // Symbolic value or base stays silently unevaluated
    assert_case(r#"NumberExpand[x]"#, r#"NumberExpand[x]"#);
    assert_case(r#"NumberExpand[325, x]"#, r#"NumberExpand[325, x]"#);
  }
}

mod number_decompose {
  use super::super::super::case_helpers::assert_case;

  #[test]
  fn greedy_decomposition() {
    assert_case(r#"NumberDecompose[325, {100, 10, 1}]"#, r#"{3, 2, 5}"#);
    assert_case(
      r#"NumberDecompose[327/100, {1, 1/10, 1/100}]"#,
      r#"{3, 2, 7}"#,
    );
    // Greedy, not optimal: 17 = 3*5 + 1*2 + 0*1
    assert_case(r#"NumberDecompose[17, {5, 2, 1}]"#, r#"{3, 1, 0}"#);
    assert_case(r#"NumberDecompose[0, {100, 10, 1}]"#, r#"{0, 0, 0}"#);
    // Quotients truncate toward zero, so signs carry through
    assert_case(r#"NumberDecompose[-325, {100, 10, 1}]"#, r#"{-3, -2, -5}"#);
    // Equal adjacent units are allowed (nonincreasing)
    assert_case(r#"NumberDecompose[25, {10, 10, 1}]"#, r#"{2, 0, 5}"#);
  }

  #[test]
  fn last_entry_is_remainder_quotient() {
    // The final element is rem/unit, not floored
    assert_case(r#"NumberDecompose[7/2, {1}]"#, r#"{7/2}"#);
    // ...and becomes a machine real when any input is real
    assert_case(r#"NumberDecompose[10.25, {10, 1, 0.25}]"#, r#"{1, 0, 1.}"#);
    assert_case(r#"NumberDecompose[10, {3, 1.}]"#, r#"{3, 1.}"#);
  }

  #[test]
  fn unit_validation() {
    // Non-positive, increasing, or symbolic units message
    // NumberDecompose::psv and stay unevaluated
    assert_case(
      r#"NumberDecompose[325, {10, 100, 1}]"#,
      r#"NumberDecompose[325, {10, 100, 1}]"#,
    );
    assert_case(
      r#"NumberDecompose[325, {0, 10}]"#,
      r#"NumberDecompose[325, {0, 10}]"#,
    );
    assert_case(
      r#"NumberDecompose[325, {-10, 1}]"#,
      r#"NumberDecompose[325, {-10, 1}]"#,
    );
    assert_case(
      r#"NumberDecompose[325, {100, y}]"#,
      r#"NumberDecompose[325, {100, y}]"#,
    );
  }

  #[test]
  fn symbolic_value_skips_unit_validation() {
    // No psv message when the value is not numeric
    assert_case(
      r#"NumberDecompose[x, {2, 3}]"#,
      r#"NumberDecompose[x, {2, 3}]"#,
    );
    assert_case(
      r#"NumberDecompose[x, {100, 10}]"#,
      r#"NumberDecompose[x, {100, 10}]"#,
    );
    assert_case(r#"NumberDecompose[325, x]"#, r#"NumberDecompose[325, x]"#);
  }
}

mod number_compose {
  use super::super::super::case_helpers::assert_case;

  #[test]
  fn reconstructs_from_coefficients_and_units() {
    assert_case(r#"NumberCompose[{1, 2, 3}, {100, 10, 1}]"#, r#"123"#);
    assert_case(
      r#"NumberCompose[{1, 2, 3, 4}, {100, 10, 1, 0.1}]"#,
      r#"123.4"#,
    );
    // Exact rational arithmetic.
    assert_case(r#"NumberCompose[{2, 5, 3}, {12, 1, 1/12}]"#, r#"117/4"#);
    // Equal adjacent units are allowed (nonincreasing).
    assert_case(r#"NumberCompose[{1, 2}, {10, 10}]"#, r#"30"#);
    // Negative coefficients carry through.
    assert_case(r#"NumberCompose[{1, -2, 3}, {100, 10, 1}]"#, r#"83"#);
  }

  #[test]
  fn round_trips_with_number_decompose() {
    assert_case(
      r#"NumberCompose[NumberDecompose[123.456, {100, 10, 1, 0.1}], {100, 10, 1, 0.1}]"#,
      r#"123.456"#,
    );
  }

  #[test]
  fn shorter_coefficients_align_to_the_trailing_units() {
    // {1, 2} pairs with the last two units {10, 1}: 1*10 + 2*1 = 12.
    assert_case(r#"NumberCompose[{1, 2}, {100, 10, 1}]"#, r#"12"#);
    assert_case(r#"NumberCompose[{3}, {100, 10, 1}]"#, r#"3"#);
    assert_case(r#"NumberCompose[{}, {10, 1}]"#, r#"0"#);
  }

  #[test]
  fn symbolic_coefficients() {
    assert_case(
      r#"NumberCompose[{a, b, c}, {100, 10, 1}]"#,
      r#"100*a + 10*b + c"#,
    );
  }

  #[test]
  fn too_many_coefficients_stays_unevaluated() {
    // The coefficient list cannot be longer than the unit list (ulen),
    // checked before unit validation.
    assert_case(
      r#"NumberCompose[{1, 2, 3, 4}, {100, 10, 1}]"#,
      r#"NumberCompose[{1, 2, 3, 4}, {100, 10, 1}]"#,
    );
    assert_case(
      r#"NumberCompose[{1, 2, 3}, {1, 10}]"#,
      r#"NumberCompose[{1, 2, 3}, {1, 10}]"#,
    );
  }

  #[test]
  fn invalid_units_stay_unevaluated() {
    // Units must be nonincreasing positive numbers (psv).
    assert_case(
      r#"NumberCompose[{1, 2}, {1, 10}]"#,
      r#"NumberCompose[{1, 2}, {1, 10}]"#,
    );
    assert_case(
      r#"NumberCompose[{1, 2}, {10, 0}]"#,
      r#"NumberCompose[{1, 2}, {10, 0}]"#,
    );
    assert_case(
      r#"NumberCompose[{1, 2}, {10, -1}]"#,
      r#"NumberCompose[{1, 2}, {10, -1}]"#,
    );
    assert_case(
      r#"NumberCompose[{1, 2}, {10, y}]"#,
      r#"NumberCompose[{1, 2}, {10, y}]"#,
    );
  }
}

mod fibonorial {
  use super::super::super::case_helpers::assert_case;

  #[test]
  fn small_values() {
    assert_case(
      r#"Fibonorial /@ Range[0, 10]"#,
      r#"{1, 1, 1, 2, 6, 30, 240, 3120, 65520, 2227680, 122522400}"#,
    );
  }

  #[test]
  fn big_integer_values() {
    assert_case(
      r#"Fibonorial[20]"#,
      r#"9692987370815489224102512784450560000"#,
    );
  }

  #[test]
  fn negative_integers_are_complex_infinity() {
    assert_case(r#"Fibonorial[-1]"#, r#"ComplexInfinity"#);
    assert_case(r#"Fibonorial[-4]"#, r#"ComplexInfinity"#);
  }

  #[test]
  fn non_integer_input() {
    // Rationals and reals emit Fibonorial::intnm and stay unevaluated;
    // symbols stay quiet
    assert_case(r#"Fibonorial[5/2]"#, r#"Fibonorial[5/2]"#);
    assert_case(r#"Fibonorial[2.5]"#, r#"Fibonorial[2.5]"#);
    assert_case(r#"Fibonorial[x]"#, r#"Fibonorial[x]"#);
  }
}

mod dirichlet_character {
  use super::super::super::case_helpers::assert_case;

  #[test]
  fn cyclic_moduli() {
    assert_case(
      r#"Table[DirichletCharacter[5, j, n], {j, 4}, {n, 5}]"#,
      r#"{{1, 1, 1, 1, 0}, {1, I, -I, -1, 0}, {1, -1, -1, 1, 0}, {1, -I, I, -1, 0}}"#,
    );
    // Order-6 values keep their exponential print forms
    assert_case(
      r#"Table[DirichletCharacter[9, j, 2], {j, 6}]"#,
      r#"{1, E^(I/3*Pi), E^((2*I)/3*Pi), -1, E^((-2*I)/3*Pi), E^((-1/3*I)*Pi)}"#,
    );
    assert_case(r#"DirichletCharacter[7, 2, 5]"#, r#"E^((-1/3*I)*Pi)"#);
  }

  #[test]
  fn two_power_moduli() {
    // (Z/8)* = <-1> x <5>: the 5-part index runs fastest
    assert_case(
      r#"Table[DirichletCharacter[8, j, n], {j, 4}, {n, 8}]"#,
      r#"{{1, 0, 1, 0, 1, 0, 1, 0}, {1, 0, -1, 0, -1, 0, 1, 0}, {1, 0, -1, 0, 1, 0, -1, 0}, {1, 0, 1, 0, -1, 0, -1, 0}}"#,
    );
    assert_case(
      r#"Table[DirichletCharacter[16, j, 3], {j, 8}]"#,
      r#"{1, -I, -1, I, -1, I, 1, -I}"#,
    );
  }

  #[test]
  fn composite_moduli() {
    // CRT factors in ascending prime order, last factor fastest
    assert_case(
      r#"Table[DirichletCharacter[12, j, n], {j, 4}, {n, 12}]"#,
      r#"{{1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0}, {1, 0, 0, 0, -1, 0, 1, 0, 0, 0, -1, 0}, {1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0}, {1, 0, 0, 0, -1, 0, -1, 0, 0, 0, 1, 0}}"#,
    );
    assert_case(
      r#"Table[DirichletCharacter[15, j, 2], {j, 8}]"#,
      r#"{1, I, -1, -I, -1, -I, 1, I}"#,
    );
    // Coefficient stays outside the exponential: -1 * e^(2 i pi/3)
    assert_case(
      r#"Table[DirichletCharacter[21, j, 2], {j, 12}]"#,
      r#"{1, E^((2*I)/3*Pi), E^((-2*I)/3*Pi), 1, E^((2*I)/3*Pi), E^((-2*I)/3*Pi), -1, -E^((2*I)/3*Pi), -E^((-2*I)/3*Pi), -1, -E^((2*I)/3*Pi), -E^((-2*I)/3*Pi)}"#,
    );
    // +-I coefficients multiply positive exponentials but divide
    // negative ones (Times with a negative power prints as division)
    assert_case(
      r#"Table[DirichletCharacter[45, j, 2], {j, 24}]"#,
      r#"{1, I, -1, -I, E^(I/3*Pi), I*E^(I/3*Pi), -E^(I/3*Pi), -I*E^(I/3*Pi), E^((2*I)/3*Pi), I*E^((2*I)/3*Pi), -E^((2*I)/3*Pi), -I*E^((2*I)/3*Pi), -1, -I, 1, I, E^((-2*I)/3*Pi), I/E^((2*I)/3*Pi), -E^((-2*I)/3*Pi), -I/E^((2*I)/3*Pi), E^((-1/3*I)*Pi), I/E^(I/3*Pi), -E^((-1/3*I)*Pi), -I/E^(I/3*Pi)}"#,
    );
  }

  #[test]
  fn trivial_moduli_and_periodicity() {
    // k = 1: identically 1, even at n = 0
    assert_case(
      r#"Table[DirichletCharacter[1, 1, n], {n, 0, 4}]"#,
      r#"{1, 1, 1, 1, 1}"#,
    );
    assert_case(
      r#"Table[DirichletCharacter[2, 1, n], {n, 0, 4}]"#,
      r#"{0, 1, 0, 1, 0}"#,
    );
    // chi is periodic: -3 == 2 mod 5
    assert_case(r#"DirichletCharacter[5, 2, -3]"#, r#"I"#);
    assert_case(r#"DirichletCharacter[5, 2, 0]"#, r#"0"#);
  }

  #[test]
  fn invalid_index_handling() {
    // j > EulerPhi[k] messages DirichletCharacter::invl; j <= 0
    // messages DirichletCharacter::intp; symbolic n stays quiet
    assert_case(
      r#"DirichletCharacter[5, 5, 2]"#,
      r#"DirichletCharacter[5, 5, 2]"#,
    );
    assert_case(
      r#"DirichletCharacter[5, 0, 2]"#,
      r#"DirichletCharacter[5, 0, 2]"#,
    );
    assert_case(
      r#"DirichletCharacter[5, 2, x]"#,
      r#"DirichletCharacter[5, 2, x]"#,
    );
  }
}

mod minkowski_question_mark {
  use super::super::super::case_helpers::assert_case;

  #[test]
  fn positive_rationals() {
    assert_case(
      r#"MinkowskiQuestionMark /@ {0, 1, 1/2, 1/3, 2/3, 3/7, 5/8}"#,
      r#"{0, 1, 1/2, 1/4, 3/4, 7/16, 11/16}"#,
    );
    // ?(x + 1) = ?(x) + 1 on the positive side
    assert_case(r#"MinkowskiQuestionMark[7/3]"#, r#"9/4"#);
  }

  #[test]
  fn negative_rationals_use_wolframs_expansion() {
    // Wolfram feeds its termwise-negated ContinuedFraction into the
    // dyadic formula, so negative quotients become positive exponents:
    // ?(-1/2) = 2/2^(-2) = 8
    assert_case(
      r#"MinkowskiQuestionMark /@ {-1/2, -1/3, -2/3, -1, -2, -5/8, -7/3}"#,
      r#"{8, 16, -12, -1, -2, -52, 14}"#,
    );
    assert_case(r#"MinkowskiQuestionMark[-3/7]"#, r#"-56"#);
  }

  #[test]
  fn quadratic_irrationals() {
    // Periodic tails sum as geometric series
    assert_case(r#"MinkowskiQuestionMark[Sqrt[2]]"#, r#"7/5"#);
    assert_case(r#"MinkowskiQuestionMark[GoldenRatio]"#, r#"5/3"#);
    assert_case(r#"MinkowskiQuestionMark[1 + Sqrt[2]]"#, r#"12/5"#);
    assert_case(r#"MinkowskiQuestionMark[Sqrt[2]/2]"#, r#"4/5"#);
    // ...even formally divergent ones (ratio -4 here)
    assert_case(r#"MinkowskiQuestionMark[-Sqrt[2]]"#, r#"3/5"#);
  }

  #[test]
  fn unevaluated_forms() {
    assert_case(r#"MinkowskiQuestionMark[x]"#, r#"MinkowskiQuestionMark[x]"#);
    // Machine reals use a limited-precision expansion in wolframscript
    // whose noise is not reproduced; stay symbolic instead
    assert_case(
      r#"MinkowskiQuestionMark[0.3]"#,
      r#"MinkowskiQuestionMark[0.3]"#,
    );
  }
}

mod continued_fraction_negative_convention {
  use super::super::super::case_helpers::assert_case;

  #[test]
  fn negative_rationals_negate_termwise() {
    // Regression: floor-based expansion {-1, 2} is wrong; Wolfram
    // negates the expansion of |x| termwise
    assert_case(r#"ContinuedFraction[-1/2]"#, r#"{0, -2}"#);
    assert_case(r#"ContinuedFraction[-2/3]"#, r#"{0, -1, -2}"#);
    assert_case(r#"ContinuedFraction[-7/3]"#, r#"{-2, -3}"#);
    assert_case(r#"ContinuedFraction[-151/77]"#, r#"{-1, -1, -24, -1, -2}"#);
  }

  #[test]
  fn golden_ratio_and_reciprocal_sqrt() {
    // Regression: both stayed unevaluated before
    assert_case(r#"ContinuedFraction[GoldenRatio]"#, r#"{1, {1}}"#);
    assert_case(r#"ContinuedFraction[Sqrt[2]/2]"#, r#"{0, 1, {2}}"#);
  }
}

mod from_roman_numeral {
  use super::super::super::case_helpers::assert_case;

  #[test]
  fn standard_numerals() {
    assert_case(r#"FromRomanNumeral["MCMXCIV"]"#, r#"1994"#);
    // Case-insensitive
    assert_case(r#"FromRomanNumeral["mcmxciv"]"#, r#"1994"#);
    assert_case(r#"FromRomanNumeral["McM"]"#, r#"1900"#);
    // N denotes zero (RomanNumeral[0] is "N"), alone or repeated
    assert_case(r#"FromRomanNumeral["N"]"#, r#"0"#);
    assert_case(r#"FromRomanNumeral["NN"]"#, r#"0"#);
    assert_case(r#"FromRomanNumeral[""]"#, r#"0"#);
  }

  #[test]
  fn non_canonical_forms() {
    // Generic pairwise subtractive rule, not strict syntax
    assert_case(r#"FromRomanNumeral["IIII"]"#, r#"4"#);
    assert_case(r#"FromRomanNumeral["XIIX"]"#, r#"20"#);
    assert_case(r#"FromRomanNumeral["VX"]"#, r#"5"#);
    assert_case(r#"FromRomanNumeral["IM"]"#, r#"999"#);
    assert_case(r#"FromRomanNumeral["MMMMM"]"#, r#"5000"#);
  }

  #[test]
  fn listability_and_round_trip() {
    assert_case(r#"FromRomanNumeral[{"III", "IX"}]"#, r#"{3, 9}"#);
    assert_case(
      r#"FromRomanNumeral[RomanNumeral[Range[0, 30]]] == Range[0, 30]"#,
      r#"True"#,
    );
  }

  #[test]
  fn invalid_input() {
    // Invalid characters emit FromRomanNumeral::nrom; non-strings emit
    // FromRomanNumeral::string
    assert_case(r#"FromRomanNumeral["ABC"]"#, r#"FromRomanNumeral[ABC]"#);
    assert_case(r#"FromRomanNumeral["I I"]"#, r#"FromRomanNumeral[I I]"#);
    assert_case(r#"FromRomanNumeral[5]"#, r#"FromRomanNumeral[5]"#);
    assert_case(r#"FromRomanNumeral[x]"#, r#"FromRomanNumeral[x]"#);
  }
}

mod dirichlet_l {
  use super::super::super::case_helpers::assert_case;

  #[test]
  fn modulus_one_is_zeta() {
    assert_case(r#"DirichletL[1, 1, 2]"#, r#"Pi^2/6"#);
    assert_case(r#"DirichletL[1, 1, 4]"#, r#"Pi^4/90"#);
    assert_case(r#"DirichletL[1, 1, 3]"#, r#"Zeta[3]"#);
    assert_case(r#"DirichletL[1, 1, 1]"#, r#"ComplexInfinity"#);
    // ...but symbolic s stays unevaluated even for k = 1
    assert_case(r#"DirichletL[1, 1, s]"#, r#"DirichletL[1, 1, s]"#);
  }

  #[test]
  fn classic_values_at_one() {
    // Leibniz series and its mod-3 sibling
    assert_case(r#"DirichletL[4, 2, 1]"#, r#"Pi/4"#);
    assert_case(r#"DirichletL[3, 2, 1]"#, r#"Pi/(3*Sqrt[3])"#);
  }

  #[test]
  fn non_positive_integers_via_generalized_bernoulli() {
    // Real characters give rationals: L(1-n, chi) = -B_{n,chi}/n
    assert_case(r#"DirichletL[4, 2, 0]"#, r#"1/2"#);
    assert_case(r#"DirichletL[4, 2, -1]"#, r#"0"#);
    assert_case(r#"DirichletL[4, 2, -2]"#, r#"-1/2"#);
    assert_case(r#"DirichletL[3, 2, 0]"#, r#"1/3"#);
    assert_case(r#"DirichletL[3, 2, -2]"#, r#"-2/9"#);
    assert_case(r#"DirichletL[8, 3, 0]"#, r#"1/2"#);
    assert_case(r#"DirichletL[12, 4, 0]"#, r#"0"#);
    // Quartic characters give Gaussian rationals
    assert_case(r#"DirichletL[5, 2, 0]"#, r#"3/5 + I/5"#);
    assert_case(r#"DirichletL[5, 2, -2]"#, r#"-4/5 - (2*I)/5"#);
    assert_case(r#"DirichletL[5, 2, -4]"#, r#"148/25 + (86*I)/25"#);
    assert_case(r#"DirichletL[5, 3, 0]"#, r#"0"#);
  }

  #[test]
  fn unevaluated_cases() {
    // Principal characters never evaluate (s = 1 diverges, the rest
    // stays symbolic in wolframscript too)
    assert_case(r#"DirichletL[4, 1, 1]"#, r#"DirichletL[4, 1, 1]"#);
    assert_case(r#"DirichletL[4, 1, 2]"#, r#"DirichletL[4, 1, 2]"#);
    // s >= 2 stays symbolic for k > 1 (wolframscript leaves even the
    // Catalan value DirichletL[4, 2, 2] unevaluated)
    assert_case(r#"DirichletL[4, 2, 2]"#, r#"DirichletL[4, 2, 2]"#);
    // Symbolic and non-integer s
    assert_case(r#"DirichletL[4, 2, s]"#, r#"DirichletL[4, 2, s]"#);
    assert_case(r#"DirichletL[5, 2, 3/2]"#, r#"DirichletL[5, 2, 3/2]"#);
  }

  #[test]
  fn inexact_arguments_evaluate_numerically() {
    // Real characters at real s give machine reals (Catalan's constant,
    // Pi/4 at the s = 1 cancellation of the Hurwitz poles, Pi/(3 Sqrt[3]))
    assert_case(r#"DirichletL[4, 2, 2.]"#, r#"0.9159655941772189"#);
    assert_case(r#"DirichletL[4, 2, 1.]"#, r#"0.7853981633974483"#);
    assert_case(r#"DirichletL[3, 2, 1.]"#, r#"0.6045997880780727"#);
    assert_case(r#"DirichletL[1, 1, 2.]"#, r#"1.6449340668482264"#);
    // Complex s on the critical line, for real and quartic characters
    assert_case(
      r#"DirichletL[4, 2, 0.5 + 3. I]"#,
      r#"1.4685105834601209 + 0.1916989196845299*I"#,
    );
    assert_case(
      r#"DirichletL[5, 2, 0.5]"#,
      r#"0.7637478801172866 + 0.2169647675188619*I"#,
    );
    // N numericizes the character index but it still names a character
    assert_case(
      r#"N[DirichletL[4, 2, 1/2 + 3 I]]"#,
      r#"1.4685105834601209 + 0.1916989196845299*I"#,
    );
    // Listable over the s argument
    assert_case(
      r#"DirichletL[7, 4, {0.5, 2.}]"#,
      r#"{1.1465856669037053, 1.1519254705444912}"#,
    );
    // The first zero of L(s, chi_4) on the critical line
    assert_case(
      r#"Abs[DirichletL[4, 2, 0.5 + 6.020948904697597 I]] < 10^-12"#,
      r#"True"#,
    );
    // A principal character's pole at s = 1 stays unevaluated
    assert_case(r#"DirichletL[5, 1, 1.]"#, r#"DirichletL[5, 1, 1.]"#);
  }

  #[test]
  fn invalid_index_messages() {
    // DirichletL::invl / DirichletL::intp, mirroring DirichletCharacter
    assert_case(r#"DirichletL[5, 9, 1]"#, r#"DirichletL[5, 9, 1]"#);
    assert_case(r#"DirichletL[5, 0, 1]"#, r#"DirichletL[5, 0, 1]"#);
  }
}

mod dirichlet_convolve {
  use super::*;

  #[test]
  fn numeric_modulus_expands_divisor_sum() {
    // Sum over divisors d of m of f(d) g(m/d)
    assert_eq!(interpret("DirichletConvolve[n, n, n, 6]").unwrap(), "24");
    assert_eq!(interpret("DirichletConvolve[1, 1, n, 12]").unwrap(), "6");
    assert_eq!(interpret("DirichletConvolve[n, 1, n, 12]").unwrap(), "28");
    assert_eq!(
      interpret("DirichletConvolve[MoebiusMu[n], n, n, 12]").unwrap(),
      "4"
    );
  }

  #[test]
  fn numeric_modulus_with_unknown_functions() {
    assert_eq!(
      interpret("DirichletConvolve[f[n], g[n], n, 4]").unwrap(),
      "f[4]*g[1] + f[2]*g[2] + f[1]*g[4]"
    );
    assert_eq!(
      interpret("DirichletConvolve[f[n], g[n], n, 1]").unwrap(),
      "f[1]*g[1]"
    );
  }

  #[test]
  fn symbolic_power_identities() {
    // n^j * n^k -> m^min(j,k) DivisorSigma[|j-k|, m]
    assert_eq!(
      interpret("DirichletConvolve[1, 1, n, m]").unwrap(),
      "DivisorSigma[0, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[n, 1, n, m]").unwrap(),
      "DivisorSigma[1, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[n^2, 1, n, m]").unwrap(),
      "DivisorSigma[2, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[n, n, n, m]").unwrap(),
      "m*DivisorSigma[0, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[n^2, n, n, m]").unwrap(),
      "m*DivisorSigma[1, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[n^3, n, n, m]").unwrap(),
      "m*DivisorSigma[2, m]"
    );
  }

  #[test]
  fn symbolic_moebius_and_totient_identities() {
    assert_eq!(
      interpret("DirichletConvolve[MoebiusMu[n], n, n, m]").unwrap(),
      "EulerPhi[m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[MoebiusMu[n], 1, n, m]").unwrap(),
      "KroneckerDelta[1 - m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[1, MoebiusMu[n], n, m]").unwrap(),
      "KroneckerDelta[1 - m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[EulerPhi[n], 1, n, m]").unwrap(),
      "m"
    );
  }

  #[test]
  fn linearity_and_coefficients() {
    assert_eq!(
      interpret("DirichletConvolve[n + 1, 1, n, m]").unwrap(),
      "DivisorSigma[0, m] + DivisorSigma[1, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[2, 3, n, m]").unwrap(),
      "6*DivisorSigma[0, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[2 n, 1, n, m]").unwrap(),
      "2*DivisorSigma[1, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[a n, 1, n, m]").unwrap(),
      "a*DivisorSigma[1, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[2 MoebiusMu[n], 1, n, m]").unwrap(),
      "2*KroneckerDelta[1 - m]"
    );
    // Variable not appearing in f, g: both are constants
    assert_eq!(
      interpret("DirichletConvolve[n, n, k, m]").unwrap(),
      "n^2*DivisorSigma[0, m]"
    );
  }

  #[test]
  fn unit_second_argument_rewrites_to_divisor_sum() {
    // g == 1 with irreducible f: whole f becomes a DivisorSum body
    assert_eq!(
      interpret("DirichletConvolve[f[n], 1, n, m]").unwrap(),
      "DivisorSum[m, f[#1] & ]"
    );
    assert_eq!(
      interpret("DirichletConvolve[f[n] + n, 1, n, m]").unwrap(),
      "DivisorSum[m, f[#1] + #1 & ]"
    );
    assert_eq!(
      interpret("DirichletConvolve[n f[n], 1, n, m]").unwrap(),
      "DivisorSum[m, f[#1]*#1 & ]"
    );
    assert_eq!(
      interpret("DirichletConvolve[f[n] + g[n], 1, n, m]").unwrap(),
      "DivisorSum[m, f[#1] + g[#1] & ]"
    );
  }

  #[test]
  fn unit_first_argument_splits_linearly() {
    // f == 1 splits g term-by-term (asymmetric with the g == 1 path)
    assert_eq!(
      interpret("DirichletConvolve[1, f[n], n, m]").unwrap(),
      "DivisorSum[m, f[#1] & ]"
    );
    assert_eq!(
      interpret("DirichletConvolve[1, f[n] + n, n, m]").unwrap(),
      "DivisorSigma[1, m] + DivisorSum[m, f[#1] & ]"
    );
  }

  #[test]
  fn partial_reduction_keeps_inert_pairs() {
    assert_eq!(
      interpret("DirichletConvolve[n + MoebiusMu[n], MoebiusMu[n], n, m]")
        .unwrap(),
      "DirichletConvolve[MoebiusMu[n], MoebiusMu[n], n, m] + EulerPhi[m]"
    );
    // A sum in f commutes to the second position before splitting
    assert_eq!(
      interpret("DirichletConvolve[f[n] + n, MoebiusMu[n], n, m]").unwrap(),
      "DirichletConvolve[MoebiusMu[n], f[n], n, m] + EulerPhi[m]"
    );
  }

  #[test]
  fn irreducible_cases_stay_unevaluated() {
    assert_eq!(
      interpret("DirichletConvolve[f[n], g[n], n, m]").unwrap(),
      "DirichletConvolve[f[n], g[n], n, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[MoebiusMu[n], MoebiusMu[n], n, m]").unwrap(),
      "DirichletConvolve[MoebiusMu[n], MoebiusMu[n], n, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[MoebiusMu[n], n^2, n, m]").unwrap(),
      "DirichletConvolve[MoebiusMu[n], n^2, n, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[f[n], EulerPhi[n], n, m]").unwrap(),
      "DirichletConvolve[f[n], EulerPhi[n], n, m]"
    );
    assert_eq!(
      interpret("DirichletConvolve[1, 1, n, 2.5]").unwrap(),
      "DirichletConvolve[1, 1, n, 2.5]"
    );
  }

  #[test]
  fn symbolic_compound_modulus() {
    assert_eq!(
      interpret("DirichletConvolve[1, 1, n, 2 m]").unwrap(),
      "DivisorSigma[0, 2*m]"
    );
  }

  #[test]
  fn wrong_arg_count_emits_argrx() {
    assert_eq!(
      interpret("DirichletConvolve[1, 1, n]").unwrap(),
      "DirichletConvolve[1, 1, n]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "DirichletConvolve::argrx: DirichletConvolve called with 3 arguments; 4 arguments are expected."
      )),
      "expected argrx message, got {msgs:?}"
    );
  }

  #[test]
  fn moebius_mu_table_via_convolution() {
    assert_eq!(
      interpret("Table[DirichletConvolve[MoebiusMu[n], 1, n, m], {m, 1, 8}]")
        .unwrap(),
      "{1, 0, 0, 0, 0, 0, 0, 0}"
    );
  }
}

mod moebius_mu_symbolic {
  use super::*;

  #[test]
  fn symbolic_argument_stays_unevaluated() {
    // Regression: this used to be a hard evaluation error
    assert_eq!(interpret("MoebiusMu[n]").unwrap(), "MoebiusMu[n]");
    assert_eq!(interpret("MoebiusMu[2.5]").unwrap(), "MoebiusMu[2.5]");
  }

  #[test]
  fn zero_and_negative_arguments() {
    assert_eq!(interpret("MoebiusMu[0]").unwrap(), "0");
    // Negative arguments use the absolute value
    assert_eq!(interpret("MoebiusMu[-6]").unwrap(), "1");
    assert_eq!(interpret("MoebiusMu[-4]").unwrap(), "0");
    assert_eq!(interpret("MoebiusMu[-5]").unwrap(), "-1");
  }
}

mod cyclic_group_and_cycle_index {
  use super::*;

  #[test]
  fn cyclic_group_is_inert_and_consumed() {
    assert_eq!(interpret("CyclicGroup[4]").unwrap(), "CyclicGroup[4]");
    assert_eq!(interpret("GroupOrder[CyclicGroup[6]]").unwrap(), "6");
    assert_eq!(
      interpret("GroupGenerators[CyclicGroup[4]]").unwrap(),
      "{Cycles[{{1, 2, 3, 4}}]}"
    );
    assert_eq!(interpret("GroupGenerators[CyclicGroup[1]]").unwrap(), "{}");
  }

  #[test]
  fn cyclic_group_elements() {
    assert_eq!(
      interpret("GroupElements[CyclicGroup[4]]").unwrap(),
      "{Cycles[{}], Cycles[{{1, 2, 3, 4}}], Cycles[{{1, 3}, {2, 4}}], Cycles[{{1, 4, 3, 2}}]}"
    );
    assert_eq!(
      interpret("GroupElements[CyclicGroup[1]]").unwrap(),
      "{Cycles[{}]}"
    );
    assert_eq!(
      interpret("GroupElements[CyclicGroup[0]]").unwrap(),
      "{Cycles[{}]}"
    );
  }

  #[test]
  fn symmetric_group_elements() {
    // Lexicographic image-list order, matching wolframscript
    assert_eq!(
      interpret("GroupElements[SymmetricGroup[3]]").unwrap(),
      "{Cycles[{}], Cycles[{{2, 3}}], Cycles[{{1, 2}}], Cycles[{{1, 2, 3}}], Cycles[{{1, 3, 2}}], Cycles[{{1, 3}}]}"
    );
    assert_eq!(
      interpret("GroupElements[SymmetricGroup[0]]").unwrap(),
      "{Cycles[{}]}"
    );
  }

  #[test]
  fn cycle_index_named_groups() {
    assert_eq!(
      interpret(
        "CycleIndexPolynomial[CyclicGroup[4], {x[1], x[2], x[3], x[4]}]"
      )
      .unwrap(),
      "x[1]^4/4 + x[2]^2/4 + x[4]/2"
    );
    assert_eq!(
      interpret("CycleIndexPolynomial[SymmetricGroup[3], {a, b, c}]").unwrap(),
      "a^3/6 + (a*b)/2 + c/3"
    );
    assert_eq!(
      interpret("CycleIndexPolynomial[DihedralGroup[4], {a, b, c, d}]")
        .unwrap(),
      "a^4/8 + (a^2*b)/4 + (3*b^2)/8 + d/4"
    );
    assert_eq!(
      interpret("CycleIndexPolynomial[AlternatingGroup[4], {a, b, c, d}]")
        .unwrap(),
      "a^4/12 + b^2/4 + (2*a*c)/3"
    );
    assert_eq!(
      interpret("CycleIndexPolynomial[SymmetricGroup[4], {a, b, c, d}]")
        .unwrap(),
      "a^4/24 + (a^2*b)/4 + b^2/8 + (a*c)/3 + d/4"
    );
    assert_eq!(
      interpret("CycleIndexPolynomial[AbelianGroup[{2, 2}], {a, b}]").unwrap(),
      "a^4/4 + (a^2*b)/2 + b^2/4"
    );
  }

  #[test]
  fn cycle_index_permutation_group_closure() {
    assert_eq!(
      interpret(
        "CycleIndexPolynomial[PermutationGroup[{Cycles[{{1, 2}}]}], {a, b}]"
      )
      .unwrap(),
      "a^2/2 + b/2"
    );
    // Generators of S3
    assert_eq!(
      interpret(
        "CycleIndexPolynomial[PermutationGroup[{Cycles[{{1, 2, 3}}], Cycles[{{1, 2}}]}], {a, b, c}]"
      )
      .unwrap(),
      "a^3/6 + (a*b)/2 + c/3"
    );
  }

  #[test]
  fn cycle_index_short_vars_become_one() {
    assert_eq!(
      interpret("CycleIndexPolynomial[SymmetricGroup[3], {a, b}]").unwrap(),
      "1/3 + a^3/6 + (a*b)/2"
    );
  }

  #[test]
  fn cycle_index_indexed_variable_ordering() {
    // Regression: products of indexed variables previously sorted after
    // single powers in Plus (x[1]^2*x[2]^2 came after x[3]^2)
    assert_eq!(
      interpret(
        "CycleIndexPolynomial[DihedralGroup[6], {x[1], x[2], x[3], x[4], x[5], x[6]}]"
      )
      .unwrap(),
      "x[1]^6/12 + (x[1]^2*x[2]^2)/4 + x[2]^3/3 + x[3]^2/6 + x[6]/6"
    );
    // Indexed-variable arguments compare numerically: x[5] before x[10]
    assert_eq!(
      interpret("CycleIndexPolynomial[CyclicGroup[10], Array[x, 10]]").unwrap(),
      "x[1]^10/10 + x[2]^5/10 + (2*x[5]^2)/5 + (2*x[10])/5"
    );
    assert_eq!(
      interpret("x[1]^6 + x[2]^3 + x[1]^2 x[2]^2").unwrap(),
      "x[1]^6 + x[1]^2*x[2]^2 + x[2]^3"
    );
    // Plain symbol names stay lexicographic (x10 before x2)
    assert_eq!(interpret("x2 + x10").unwrap(), "x10 + x2");
  }

  #[test]
  fn cycle_index_error_messages() {
    assert_eq!(
      interpret("CycleIndexPolynomial[x, {a, b}]").unwrap(),
      "CycleIndexPolynomial[x, {a, b}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(
        |m| m.contains("CycleIndexPolynomial::grp: x is not a valid group.")
      ),
      "expected grp message, got {msgs:?}"
    );
    assert_eq!(
      interpret("CycleIndexPolynomial[CyclicGroup[3], x]").unwrap(),
      "CycleIndexPolynomial[CyclicGroup[3], x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CycleIndexPolynomial::list: List expected at position 2 in CycleIndexPolynomial[CyclicGroup[3], x]."
      )),
      "expected list message, got {msgs:?}"
    );
    assert_eq!(
      interpret("CycleIndexPolynomial[CyclicGroup[3]]").unwrap(),
      "CycleIndexPolynomial[CyclicGroup[3]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CycleIndexPolynomial::argtu: CycleIndexPolynomial called with 1 argument; 2 or 3 arguments are expected."
      )),
      "expected argtu message, got {msgs:?}"
    );
  }
}

mod group_stabilizer_and_table {
  use super::*;

  #[test]
  fn symmetric_group_stabilizers() {
    // Canonical generators on the remaining points: a transposition of
    // the first two plus the full cycle
    assert_eq!(
      interpret("GroupStabilizer[SymmetricGroup[4], {1}]").unwrap(),
      "PermutationGroup[{Cycles[{{2, 3}}], Cycles[{{2, 3, 4}}]}]"
    );
    assert_eq!(
      interpret("GroupStabilizer[SymmetricGroup[4], {2}]").unwrap(),
      "PermutationGroup[{Cycles[{{1, 3}}], Cycles[{{1, 3, 4}}]}]"
    );
    assert_eq!(
      interpret("GroupStabilizer[SymmetricGroup[4], {1, 2}]").unwrap(),
      "PermutationGroup[{Cycles[{{3, 4}}]}]"
    );
    assert_eq!(
      interpret("GroupStabilizer[SymmetricGroup[5], {1}]").unwrap(),
      "PermutationGroup[{Cycles[{{2, 3}}], Cycles[{{2, 3, 4, 5}}]}]"
    );
    assert_eq!(
      interpret("GroupStabilizer[SymmetricGroup[3], {1, 2, 3}]").unwrap(),
      "PermutationGroup[{}]"
    );
  }

  #[test]
  fn alternating_group_stabilizers() {
    // Consecutive 3-cycles on the remaining points
    assert_eq!(
      interpret("GroupStabilizer[AlternatingGroup[4], {1}]").unwrap(),
      "PermutationGroup[{Cycles[{{2, 3, 4}}]}]"
    );
    assert_eq!(
      interpret("GroupStabilizer[AlternatingGroup[5], {1}]").unwrap(),
      "PermutationGroup[{Cycles[{{2, 3, 4}}], Cycles[{{3, 4, 5}}]}]"
    );
  }

  #[test]
  fn cyclic_and_dihedral_stabilizers() {
    assert_eq!(
      interpret("GroupStabilizer[CyclicGroup[6], {2}]").unwrap(),
      "PermutationGroup[{}]"
    );
    // The reflection through the fixed vertex
    assert_eq!(
      interpret("GroupStabilizer[DihedralGroup[4], {1}]").unwrap(),
      "PermutationGroup[{Cycles[{{2, 4}}]}]"
    );
    assert_eq!(
      interpret("GroupStabilizer[DihedralGroup[6], {1}]").unwrap(),
      "PermutationGroup[{Cycles[{{2, 6}, {3, 5}}]}]"
    );
    assert_eq!(
      interpret("GroupStabilizer[DihedralGroup[4], {1, 3}]").unwrap(),
      "PermutationGroup[{Cycles[{{2, 4}}]}]"
    );
    assert_eq!(
      interpret("GroupStabilizer[DihedralGroup[4], {1, 2}]").unwrap(),
      "PermutationGroup[{}]"
    );
  }

  #[test]
  fn stabilizer_edge_cases() {
    // Empty point list: the whole group
    assert_eq!(
      interpret("GroupStabilizer[SymmetricGroup[4], {}]").unwrap(),
      "SymmetricGroup[4]"
    );
    // Forced (at most one nontrivial element) PermutationGroup stabilizers
    assert_eq!(
      interpret(
        "GroupStabilizer[PermutationGroup[{Cycles[{{1, 2, 3}}], Cycles[{{1, 2}}]}], {3}]"
      )
      .unwrap(),
      "PermutationGroup[{Cycles[{{1, 2}}]}]"
    );
    assert_eq!(
      interpret(
        "GroupStabilizer[PermutationGroup[{Cycles[{{1, 2, 3}}]}], {1}]"
      )
      .unwrap(),
      "PermutationGroup[{}]"
    );
    assert_eq!(
      interpret("GroupStabilizer[x, {1}]").unwrap(),
      "GroupStabilizer[x, {1}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.contains("GroupStabilizer::grp: x is not a valid group.")),
      "expected grp message, got {msgs:?}"
    );
  }

  #[test]
  fn multiplication_tables() {
    assert_eq!(
      interpret("GroupMultiplicationTable[CyclicGroup[4]]").unwrap(),
      "{{1, 2, 3, 4}, {2, 3, 4, 1}, {3, 4, 1, 2}, {4, 1, 2, 3}}"
    );
    assert_eq!(
      interpret("GroupMultiplicationTable[SymmetricGroup[3]]").unwrap(),
      "{{1, 2, 3, 4, 5, 6}, {2, 1, 4, 3, 6, 5}, {3, 5, 1, 6, 2, 4}, {4, 6, 2, 5, 1, 3}, {5, 3, 6, 1, 4, 2}, {6, 4, 5, 2, 3, 1}}"
    );
    // DihedralGroup[3] is isomorphic to S3 with the same element order
    assert_eq!(
      interpret("GroupMultiplicationTable[DihedralGroup[3]]").unwrap(),
      "{{1, 2, 3, 4, 5, 6}, {2, 1, 4, 3, 6, 5}, {3, 5, 1, 6, 2, 4}, {4, 6, 2, 5, 1, 3}, {5, 3, 6, 1, 4, 2}, {6, 4, 5, 2, 3, 1}}"
    );
    assert_eq!(
      interpret(
        "GroupMultiplicationTable[PermutationGroup[{Cycles[{{1, 2}}]}]]"
      )
      .unwrap(),
      "{{1, 2}, {2, 1}}"
    );
    assert_eq!(
      interpret("GroupMultiplicationTable[CyclicGroup[1]]").unwrap(),
      "{{1}}"
    );
    // An abelian group's table follows its GroupElements order: in
    // Z2 x Z3 the 3-cycle generator is element 2 and the swap element 4.
    assert_eq!(
      interpret("GroupMultiplicationTable[AbelianGroup[{2, 3}]]").unwrap(),
      "{{1, 2, 3, 4, 5, 6}, {2, 3, 1, 5, 6, 4}, {3, 1, 2, 6, 4, 5}, \
       {4, 5, 6, 1, 2, 3}, {5, 6, 4, 2, 3, 1}, {6, 4, 5, 3, 1, 2}}"
    );
    assert_eq!(
      interpret(
        "t = GroupMultiplicationTable[AbelianGroup[{4, 3, 3}]]; \
         {Dimensions[t], t == Transpose[t], Sort /@ t == ConstantArray[Range[36], 36]}"
      )
      .unwrap(),
      "{{36, 36}, True, True}"
    );
    assert_eq!(
      interpret("GroupMultiplicationTable[x]").unwrap(),
      "GroupMultiplicationTable[x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m
        .contains("GroupMultiplicationTable::grp: x is not a valid group.")),
      "expected grp message, got {msgs:?}"
    );
  }
}

mod integer_digits_string_messages {
  use super::*;

  #[test]
  fn invalid_bases_emit_ibase() {
    // Regression: bases below 2 raised hard errors
    assert_eq!(
      interpret("IntegerDigits[10, 1]").unwrap(),
      "IntegerDigits[10, 1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "IntegerDigits::ibase: Base 1 is not an integer greater than 1."
      )),
      "expected ibase message, got {msgs:?}"
    );
    assert_eq!(
      interpret("IntegerDigits[10, 0]").unwrap(),
      "IntegerDigits[10, 0]"
    );
    assert_eq!(
      interpret("IntegerDigits[10, 2.5]").unwrap(),
      "IntegerDigits[10, 2.5]"
    );
    // Symbolic bases stay silently unevaluated
    assert_eq!(
      interpret("IntegerDigits[10, x]").unwrap(),
      "IntegerDigits[10, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.is_empty(),
      "symbolic base must stay silent, got {msgs:?}"
    );
  }

  #[test]
  fn non_integer_subjects_emit_int() {
    // Regression: silent unevaluated return without the ::int message
    assert_eq!(
      interpret("IntegerDigits[2.5]").unwrap(),
      "IntegerDigits[2.5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "IntegerDigits::int: Integer expected at position 1 in IntegerDigits[2.5]."
      )),
      "expected int message, got {msgs:?}"
    );
    // Integral reals are still not integers
    assert_eq!(
      interpret("IntegerDigits[2.0]").unwrap(),
      "IntegerDigits[2.]"
    );
    assert_eq!(
      interpret("IntegerString[2.0]").unwrap(),
      "IntegerString[2.]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "IntegerString::int: Integer expected at position 1 in IntegerString[2.]."
      )),
      "expected int message, got {msgs:?}"
    );
  }

  #[test]
  fn invalid_lengths_emit_intnm() {
    // Regression: negative lengths raised hard errors
    assert_eq!(
      interpret("IntegerDigits[5, 2, -1]").unwrap(),
      "IntegerDigits[5, 2, -1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "IntegerDigits::intnm: Non-negative machine-sized integer expected at position 3 in IntegerDigits[5, 2, -1]."
      )),
      "expected intnm message, got {msgs:?}"
    );
    assert_eq!(
      interpret("IntegerDigits[5, 2, 2.5]").unwrap(),
      "IntegerDigits[5, 2, 2.5]"
    );
    // Symbolic lengths stay silently unevaluated
    assert_eq!(
      interpret("IntegerDigits[5, 2, m]").unwrap(),
      "IntegerDigits[5, 2, m]"
    );
  }

  #[test]
  fn integer_string_invalid_bases_emit_basf() {
    // Regression: bases outside 2..36 raised hard errors
    assert_eq!(
      interpret("IntegerString[255, 1]").unwrap(),
      "IntegerString[255, 1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "IntegerString::basf: Requested base 1 should be an integer between 2 and 36."
      )),
      "expected basf message, got {msgs:?}"
    );
    assert_eq!(
      interpret("IntegerString[255, 40]").unwrap(),
      "IntegerString[255, 40]"
    );
    // Symbolic arguments stay silently unevaluated
    assert_eq!(
      interpret("IntegerString[255, x]").unwrap(),
      "IntegerString[255, x]"
    );
    assert_eq!(interpret("IntegerString[n]").unwrap(), "IntegerString[n]");
    // Valid forms still work
    assert_eq!(interpret("IntegerString[255, 16]").unwrap(), "ff");
    assert_eq!(interpret("IntegerDigits[255, 16]").unwrap(), "{15, 15}");
  }
}

// NumberFieldDiscriminant — discriminants of algebraic number fields.
// All outputs verified against wolframscript.
mod number_field_discriminant {
  use super::*;

  #[test]
  fn quadratic_fields() {
    // Fundamental discriminants: 4d for d == 2, 3 (mod 4), d otherwise.
    assert_eq!(interpret("NumberFieldDiscriminant[Sqrt[2]]").unwrap(), "8");
    assert_eq!(interpret("NumberFieldDiscriminant[Sqrt[5]]").unwrap(), "5");
    assert_eq!(interpret("NumberFieldDiscriminant[I]").unwrap(), "-4");
    assert_eq!(
      interpret("NumberFieldDiscriminant[Sqrt[-5]]").unwrap(),
      "-20"
    );
    assert_eq!(
      interpret("NumberFieldDiscriminant[GoldenRatio]").unwrap(),
      "5"
    );
    // Non-squarefree radicands reduce to their field.
    assert_eq!(
      interpret("NumberFieldDiscriminant[Sqrt[12]]").unwrap(),
      "12"
    );
    assert_eq!(
      interpret("NumberFieldDiscriminant[(1 + Sqrt[13])/2]").unwrap(),
      "13"
    );
  }

  #[test]
  fn rationals_and_cubics() {
    // Rational numbers generate Q itself.
    assert_eq!(interpret("NumberFieldDiscriminant[3]").unwrap(), "1");
    assert_eq!(interpret("NumberFieldDiscriminant[1/2]").unwrap(), "1");
    // Pure cubics whose equation order is maximal (Dedekind's criterion
    // at every squared prime, including the derivative-vanishes-mod-p
    // branch for p = 3).
    assert_eq!(
      interpret("NumberFieldDiscriminant[2^(1/3)]").unwrap(),
      "-108"
    );
    assert_eq!(
      interpret("NumberFieldDiscriminant[5^(1/3)]").unwrap(),
      "-675"
    );
  }

  #[test]
  fn non_algebraic_input() {
    clear_state();
    let r = interpret_with_stdout("NumberFieldDiscriminant[x]").unwrap();
    assert_eq!(r.result, "NumberFieldDiscriminant[x]");
    assert!(r.warnings[0].contains(
      "NumberFieldDiscriminant::nalg: x is not an explicit algebraic \
       number."
    ));
  }
}

// Exact Bessel calls numericize under Real contagion, matching
// wolframscript (BesselK/BesselY bit-exact; BesselI/BesselJ have a
// pre-existing 1-2 ULP backend divergence so only K/Y assert values).
mod bessel_real_contagion {
  use super::*;

  #[test]
  fn bessel_values_fold_in_real_products() {
    clear_state();
    assert_eq!(
      interpret("{2. + BesselK[1, 2], 2. + BesselY[1, 2]}").unwrap(),
      "{2.1398658818165224, 1.8929675684590626}"
    );
    // BesselI/BesselJ numericize too (values within ULPs of WS).
    clear_state();
    let r = interpret("2.*BesselI[0, 3]").unwrap();
    assert!(r.starts_with("9.7615851717300"), "got {r}");
  }
}

// The fundamental unit of a real quadratic field (Pell, with the cube-root
// step for d = 1 mod 4), against the root with +Sqrt[d] and an integral
// generator; imaginary fields and Q have none.
mod number_field_fundamental_units {
  use super::*;

  #[test]
  fn quadratic_fields() {
    assert_eq!(
      interpret(
        "NumberFieldFundamentalUnits /@ {Sqrt[13], Sqrt[2], Sqrt[7], \
         Sqrt[94], Sqrt[-3], Sqrt[12], 3 + 2 Sqrt[5], Sqrt[1621], \
         (1 - Sqrt[21])/3, 5}"
      )
      .unwrap(),
      "{{AlgebraicNumber[Sqrt[13], {3/2, 1/2}]}, {AlgebraicNumber[Sqrt[2], {1, 1}]}, \
       {AlgebraicNumber[Sqrt[7], {8, 3}]}, {AlgebraicNumber[Sqrt[94], {2143295, 221064}]}, \
       {}, {AlgebraicNumber[2*Sqrt[3], {2, 1/2}]}, \
       {AlgebraicNumber[3 + 2*Sqrt[5], {-1/4, 1/4}]}, \
       {AlgebraicNumber[Sqrt[1621], {4823622127875/2, 119806883557/2}]}, \
       {AlgebraicNumber[1 - Sqrt[21], {2, 1/2}]}, {}}"
    );
  }

  #[test]
  fn algebraic_number_values() {
    assert_eq!(
      interpret(
        "u = AlgebraicNumber[Sqrt[13], {3/2, 1/2}]; \
         {RootReduce[{u}], N[u], ToRadicals[u], RootReduce[1/RootReduce[u]], \
          RootReduce[f[3/2 + Sqrt[13]/2]]}"
      )
      .unwrap(),
      "{{(3 + Sqrt[13])/2}, 3.302775637731995, 3/2 + Sqrt[13]/2, \
       (-3 + Sqrt[13])/2, f[(3 + Sqrt[13])/2]}"
    );
  }
}

mod number_field_class_number {
  use super::*;

  #[test]
  fn imaginary_quadratic_fields() {
    assert_eq!(
      interpret(
        "NumberFieldClassNumber /@ {I Sqrt[3], Sqrt[-5], Sqrt[-14], \
         Sqrt[-23], (1 + Sqrt[-163])/2}"
      )
      .unwrap(),
      "{1, 2, 4, 3, 1}"
    );
  }

  // Wide class numbers, including fields whose fundamental unit has norm +1
  // (Sqrt[3], Sqrt[79]) where the narrow count is halved.
  #[test]
  fn real_quadratic_fields() {
    assert_eq!(
      interpret(
        "NumberFieldClassNumber /@ Sqrt[{2, 3, 10, 79, 82, 226, 730, 1155, 4559}]"
      )
      .unwrap(),
      "{1, 1, 2, 3, 4, 8, 12, 8, 4}"
    );
  }

  #[test]
  fn rationals_have_class_number_one() {
    assert_eq!(interpret("NumberFieldClassNumber[3]").unwrap(), "1");
  }
}

// ContinuedFraction of an arbitrary-precision number gives the terms its
// precision determines (it stayed unevaluated), and Convergents carries
// them in big integers (it overflowed i128 and panicked) — FundamentalUnit.
mod continued_fraction_big_float {
  use super::*;

  #[test]
  fn terms_justified_by_precision() {
    assert_eq!(
      interpret("ContinuedFraction[N[Pi, 30]]").unwrap(),
      "{3, 7, 15, 1, 292, 1, 1, 1, 2, 1, 3, 1, 14, 2, 1, 1, 2, 2, 2, 2, 1, 84, 2, 1, 1, 15, 3}"
    );
    assert_eq!(
      interpret("Take[ContinuedFraction[N[Sqrt[13], 80]], 12]").unwrap(),
      "{3, 1, 1, 1, 1, 6, 1, 1, 1, 1, 6, 1}"
    );
  }

  #[test]
  fn long_convergents() {
    assert_eq!(
      interpret(
        "c = Convergents[ContinuedFraction[N[Sqrt[13], 80]]]; \
         {Take[c, 3], Abs[N[Last[c] - Sqrt[13], 20]] < 10^-70}"
      )
      .unwrap(),
      "{{3, 4, 7/2}, True}"
    );
  }
}

mod polylog_real_below_unit_disk {
  use super::*;

  fn approx(code: &str, expected: f64) {
    let out = interpret(code).unwrap();
    let v: f64 = out.parse().unwrap_or_else(|_| panic!("{code} -> {out}"));
    assert!(
      (v - expected).abs() < 1e-9 * expected.abs().max(1.0),
      "{code} -> {out}, expected {expected}"
    );
  }

  #[test]
  fn integer_order_matches_inversion_formula() {
    // Li2(-x) = -Pi^2/6 - Log[x]^2/2 - Li2(-1/x)
    approx("PolyLog[2, -4.]", -2.369939796998366);
    // Li3(-x) = Li3(-1/x) - Pi^2/6 Log[x] - Log[x]^3/6
    approx("PolyLog[3, -100.]", -23.862617597794994);
    approx("PolyLog[3, -1000.]", -66.30012385080926);
  }

  #[test]
  fn fractional_order_is_real_and_continuous_at_minus_one() {
    // Li_s(-1) = -(1 - 2^(1-s)) Zeta[s]
    approx("PolyLog[1.5, -1.]", -0.7651470246254077);
    approx("PolyLog[3/2, -2.]", -1.2813803831603274);
  }

  #[test]
  fn nonpositive_integer_order_uses_rational_function() {
    // Li_{-2}(z) = z (1 + z) / (1 - z)^3
    approx("PolyLog[-2, -3.]", 0.09375);
    approx("PolyLog[0, -3.]", -0.75);
  }
}

// Quadratic irrationals with rational parts, negative roots and negative
// values have periodic expansions; a negative value negates every term.
mod continued_fraction_quadratic_irrationals {
  use super::*;

  #[test]
  fn periodic_expansions() {
    for (input, expected) in [
      ("ContinuedFraction[1/2 + Sqrt[5]]", "{2, {1, 2, 1, 3}}"),
      ("ContinuedFraction[-Sqrt[2]]", "{-1, {-2}}"),
      ("ContinuedFraction[3 - Sqrt[2]]", "{1, 1, 1, {2}}"),
      ("ContinuedFraction[-3/2 - Sqrt[3]/2]", "{-2, {-2, -1}}"),
      ("ContinuedFraction[2/3 Sqrt[5]]", "{1, {2, 26, 2, 2}}"),
      (
        "ContinuedFraction[(5 - Sqrt[13])/3]",
        "{0, 2, {6, 1, 1, 1, 1}}",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}

#[test]
fn agm_evaluates_exact_numeric_arguments_with_a_machine_partner() {
  for (code, expected) in [
    ("ArithmeticGeometricMean[Pi,0.2]", "1.1909309446160772"),
    ("ArithmeticGeometricMean[E,0.5]", "1.3785569400825801"),
    ("ArithmeticGeometricMean[Sqrt[2],0.5]", "0.8980614914641647"),
    ("ArithmeticGeometricMean[Log[2],0.5]", "0.5926327711448846"),
    (
      "ArithmeticGeometricMean[Pi,1/2]",
      "ArithmeticGeometricMean[1/2, Pi]",
    ),
    ("ArithmeticGeometricMean[0.,Pi]", "0."),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn agm_rounds_after_convergence_without_intermediate_overflow() {
  for (code, expected) in [
    ("ArithmeticGeometricMean[3.9,9/5]", "2.7488502874981866"),
    ("ArithmeticGeometricMean[3.9,1.8]", "2.7488502874981866"),
    ("ArithmeticGeometricMean[-3.9,-1.8]", "-2.7488502874981866"),
    // The product underflows in double iteration, as in wolframscript.
    ("ArithmeticGeometricMean[1.*^-200,2.*^-200]", "0."),
    (
      "ArithmeticGeometricMean[1.*^-100,2.*^-100]",
      "1.456791031046907*^-100",
    ),
    // The product overflows, so the iteration is rescaled.
    (
      "ArithmeticGeometricMean[1.*^200,2.*^200]",
      "1.4567910310469068*^200",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

mod big_fibonacci_and_integer_length {
  use super::*;

  // Fibonacci and LucasL use fast doubling: F(10^6) used to take 14 s.
  #[test]
  fn large_fibonacci_and_lucas_numbers_are_fast() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "{Mod[Fibonacci[123457], 1000000007], Mod[LucasL[123457], 1000000007], \
          IntegerLength[Fibonacci[200000]], Fibonacci[-7], LucasL[-7]}"
      )
      .unwrap(),
      "{121341177, 82023885, 41798, 13, -29}"
    );
    assert!(start.elapsed() < std::time::Duration::from_secs(10));
  }

  #[test]
  fn an_unreachable_index_overflows() {
    assert_eq!(interpret("Fibonacci[10^20 + 1]").unwrap(), "Overflow[]");
  }

  // IntegerLength counts digits from the bit length rather than dividing
  // once per digit (43 s for 3^1000000).
  #[test]
  fn integer_length_of_huge_numbers() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "{IntegerLength[3^1000000], IntegerLength[10^100], IntegerLength[10^100 - 1], \
          IntegerLength[2^64, 2], IntegerLength[2^64 - 1, 2], IntegerLength[256, 16]}"
      )
      .unwrap(),
      "{477122, 101, 100, 65, 64, 3}"
    );
    assert!(start.elapsed() < std::time::Duration::from_secs(10));
  }
}

// Number-theory edge cases found by differential fuzzing.
mod number_theory_fuzz_edge_cases {
  use super::*;

  fn warnings(code: &str) -> (String, Vec<String>) {
    let r = woxi::interpret_with_stdout(code).unwrap();
    (r.result, r.warnings)
  }

  // A negative modulus leaves every power but b^0 unevaluated; b^0 is
  // Mod[1, m].
  #[test]
  fn power_mod_with_a_negative_modulus() {
    assert_eq!(
      interpret(
        "{PowerMod[3, 97, -7], PowerMod[3, -1, -7], PowerMod[3, 0, -7], \
          PowerMod[3, 5, 1], PowerMod[3, -1, 1], PowerMod[2, -1, -1]}"
      )
      .unwrap(),
      "{PowerMod[3, 97, -7], PowerMod[3, -1, -7], -6, 0, 0, PowerMod[2, -1, -1]}"
    );
  }

  #[test]
  fn power_mod_negative_exponent_with_a_big_modulus() {
    assert_eq!(
      interpret("PowerMod[3, -5, 10^40 + 3]").unwrap(),
      "82304526748971193415637860082304526749"
    );
  }

  // The ninv message names the base reduced modulo m.
  #[test]
  fn power_mod_ninv_names_the_reduced_base() {
    let (result, w) = warnings("PowerMod[36, -4096, 12]");
    assert_eq!(result, "PowerMod[36, -4096, 12]");
    assert_eq!(w, vec!["PowerMod::ninv: 0 is not invertible modulo 12."]);
    let (_, w) = warnings("PowerMod[-4, -1, 6]");
    assert_eq!(w, vec!["PowerMod::ninv: 2 is not invertible modulo 6."]);
  }

  #[test]
  fn power_mod_root_with_a_negative_modulus_has_no_solution() {
    let (result, w) = warnings("PowerMod[2, 1/2, -7]");
    assert_eq!(result, "PowerMod[2, 1/2, -7]");
    assert_eq!(
      w,
      vec![
        "PowerMod::root: The equation x^2 = 2 (mod -7) has no integer solutions."
      ]
    );
  }

  // Any number other than a positive integer gets Prime::intpp; non-number
  // arguments stay unevaluated silently.
  #[test]
  fn prime_rejects_every_non_positive_integer_number() {
    let (result, w) = warnings("Prime[1/2]");
    assert_eq!(result, "Prime[1/2]");
    assert_eq!(
      w,
      vec![
        "                                                          1\n\
         Prime::intpp: Positive integer argument expected in Prime[-].\n\
         \x20                                                         2"
      ]
    );
    let (_, w) = warnings("Prime[2.5 + I]");
    assert_eq!(
      w,
      vec![
        "Prime::intpp: Positive integer argument expected in Prime[2.5 + 1. I]."
      ]
    );
    let (result, w) = warnings("{Prime[Pi], Prime[Sqrt[2]], Prime[x]}");
    assert_eq!(result, "{Prime[Pi], Prime[Sqrt[2]], Prime[x]}");
    assert!(w.is_empty(), "{w:?}");
  }

  // A non-real n with a negative integer k: Gamma[k + 1] has a pole in the
  // denominator, so the coefficient is 0.
  #[test]
  fn binomial_of_a_complex_number_and_a_negative_integer() {
    assert_eq!(
      interpret(
        "{Binomial[3 + 2 I, -1], Binomial[3 + 2 I, -2], Binomial[2.5 + I, -1], \
          Binomial[I, -1.], Binomial[x, -1], Binomial[3 + 2 I, 2]}"
      )
      .unwrap(),
      "{0, 0, 0, 0, Binomial[x, -1], 1 + 5*I}"
    );
  }

  // NextPrime[n, 0] is n for a prime n and unevaluated otherwise.
  #[test]
  fn next_prime_with_a_zero_step() {
    assert_eq!(
      interpret(
        "{NextPrime[2, 0], NextPrime[-3, 0], NextPrime[97, 0], NextPrime[10, 0], \
          NextPrime[1, 0], NextPrime[2.5, 0], NextPrime[x, 0]}"
      )
      .unwrap(),
      "{2, -3, 97, NextPrime[10, 0], NextPrime[1, 0], NextPrime[2.5, 0], NextPrime[x, 0]}"
    );
  }

  #[test]
  fn binomial_with_k_zero_keeps_inexactness() {
    assert_eq!(
      interpret(
        "{Binomial[-2.5, 0], Binomial[2.5 + I, 0], Binomial[x, 0], Binomial[1/2, 0], \
          Binomial[3, 0.], Binomial[x, 0.]}"
      )
      .unwrap(),
      "{1., 1., 1, 1, 1., 1.}"
    );
  }

  // A numeric dividend with a zero divisor gets QuotientRemainder::divz.
  #[test]
  fn quotient_remainder_by_zero() {
    let (result, w) = warnings("QuotientRemainder[3, 0.]");
    assert_eq!(result, "QuotientRemainder[3, 0.]");
    assert_eq!(
      w,
      vec![
        "QuotientRemainder::divz: The argument 0. in QuotientRemainder[3, 0.] should be nonzero."
      ]
    );
    let (result, w) = warnings("QuotientRemainder[x, 0]");
    assert_eq!(result, "QuotientRemainder[x, 0]");
    assert!(w.is_empty(), "{w:?}");
  }
}

mod integer_name_ranges {
  use super::*;

  // wolframscript-verified.
  #[test]
  fn reals_and_rationals() {
    for (code, name) in [
      ("IntegerName[3.25]", "three point two five"),
      ("IntegerName[-2.5]", "minus two point five"),
      ("IntegerName[12.05]", "twelve point zero five"),
      ("IntegerName[1/2]", "zero point five"),
      ("IntegerName[-1/8]", "minus zero point one two five"),
      (
        "IntegerName[1234.5]",
        "one thousand two hundred thirty-four point five",
      ),
      ("IntegerName[2.0]", "two"),
      ("IntegerName[1.5, \"Words\"]", "one point five"),
      ("IntegerName[1.*^-30]", "zero point zero"),
      (
        "IntegerName[1.23456789012*^-12]",
        "zero point zero zero zero zero zero zero zero zero zero zero zero \
         one two three four five six seven eight nine",
      ),
      (
        "IntegerName[1.*^14 + 0.5]",
        "one hundred trillion point five",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), name, "{code}");
    }
    let r = interpret_with_stdout("IntegerName[1.5*^16]").unwrap();
    assert_eq!(r.result, "IntegerName[1.5*^16]");
    assert_eq!(r.warnings.len(), 1);
    assert!(r.warnings[0].contains("IntegerName::outrange: Number 1.5 10"));
  }

  #[test]
  fn large_integers() {
    for (code, name) in [
      ("IntegerName[10^20]", "100 quintillion"),
      (
        "IntegerName[123456789012345678901]",
        "123 quintillion 456 quadrillion 789 trillion 12 billion 345 million \
         678 thousand 901",
      ),
      ("IntegerName[-10^20]", "negative 100 quintillion"),
      ("IntegerName[10^66]", "1 unvigintillion"),
      ("IntegerName[10^70]", "10 duovigintillion"),
      ("IntegerName[10^192]", "1 tresexagintillion"),
      ("IntegerName[10^303]", "1 centillion"),
      ("IntegerName[10^25, \"Words\"]", "ten septillion"),
      (
        "IntegerName[10^200, \"Words\"]",
        "one hundred quinsexagintillion",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), name, "{code}");
    }
    assert_eq!(
      interpret("IntegerName[10^309]").unwrap(),
      format!("1 thousand {}", vec!["billion"; 34].join(" "))
    );
  }

  #[test]
  fn ordinals_are_spelled() {
    for (code, name) in [
      (
        "IntegerName[1234, \"Ordinal\"]",
        "one thousand two hundred thirty-fourth",
      ),
      (
        "IntegerName[1001000, \"Ordinal\"]",
        "one million one thousandth",
      ),
      ("IntegerName[-3, \"Ordinal\"]", "minus third"),
      ("IntegerName[0, \"Ordinal\"]", "zeroth"),
    ] {
      assert_eq!(interpret(code).unwrap(), name, "{code}");
    }
    assert!(
      interpret("IntegerName[9007199254740992, \"Ordinal\"]")
        .unwrap()
        .ends_with("ninety-second")
    );
    let r = interpret_with_stdout("IntegerName[9007199254740993, \"Ordinal\"]")
      .unwrap();
    assert_eq!(r.result, "IntegerName[9007199254740993, Ordinal]");
    assert_eq!(
      r.warnings,
      vec![
        "IntegerName::outrange: Number 9007199254740993 is too large for the algorithms available for English."
      ]
    );
  }
}
