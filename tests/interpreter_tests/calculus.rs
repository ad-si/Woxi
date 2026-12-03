use super::*;

mod integrate_symbolic_bounds {
  use super::*;

  #[test]
  fn unknown_integrand_with_symbolic_bounds_stays_unevaluated() {
    assert_eq!(
      interpret("Integrate[F[x], {x, a, g[b]}]").unwrap(),
      "Integrate[F[x], {x, a, g[b]}]"
    );
  }
}

// Integrating a signed-Infinity constant over a non-empty range returns
// that same signed Infinity. The antiderivative-then-substitute path ran
// into `(-Infinity) * 0 == Indeterminate` at the lower bound; these cases
// now short-circuit before substitution.
mod integrate_infinite_constant {
  use super::*;

  #[test]
  fn neg_infinity_over_0_to_infinity_is_neg_infinity() {
    assert_eq!(
      interpret("Integrate[-Infinity, {x, 0, Infinity}]").unwrap(),
      "-Infinity"
    );
  }

  #[test]
  fn pos_infinity_over_finite_range_is_infinity() {
    assert_eq!(
      interpret("Integrate[Infinity, {x, 0, 1}]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn neg_infinity_over_finite_range_is_neg_infinity() {
    assert_eq!(
      interpret("Integrate[-Infinity, {x, 0, 1}]").unwrap(),
      "-Infinity"
    );
  }

  // Empty range (lo == hi) leaves the integral as Indeterminate because
  // the general short-circuit doesn't fire — the value of the integrand
  // never factors into a definite answer.
  #[test]
  fn neg_infinity_over_empty_range_is_indeterminate() {
    assert_eq!(
      interpret("Integrate[-Infinity, {x, 0, 0}]").unwrap(),
      "Indeterminate"
    );
  }
}

mod integrate_with_sum {
  use super::*;

  #[test]
  fn integrate_constant_wrt_other_var() {
    assert_eq!(interpret("Integrate[x*x, y]").unwrap(), "x^2*y");
    assert_eq!(interpret("Integrate[Sin[x], y]").unwrap(), "y*Sin[x]");
    assert_eq!(interpret("Integrate[Log[x], y]").unwrap(), "y*Log[x]");
    assert_eq!(interpret("Integrate[x^2 + y, y]").unwrap(), "x^2*y + y^2/2");
  }

  #[test]
  fn integrate_polynomial() {
    assert_eq!(interpret("Integrate[x^2, x]").unwrap(), "x^3/3");
  }

  #[test]
  fn integrate_sin() {
    assert_eq!(interpret("Integrate[Sin[x], x]").unwrap(), "-Cos[x]");
  }

  #[test]
  fn integrate_sum_of_terms() {
    // The ordering may differ from Mathematica but the result is correct
    let result = interpret("Integrate[x^2 + Sin[x], x]").unwrap();
    // Accept either ordering
    assert!(
      result == "x^3/3 - Cos[x]" || result == "-Cos[x] + x^3/3",
      "Got: {result}"
    );
  }

  #[test]
  fn integrate_cos() {
    assert_eq!(interpret("Integrate[Cos[x], x]").unwrap(), "Sin[x]");
  }

  #[test]
  fn integrate_arccos_indefinite() {
    // ∫ ArcCos[x] dx = x ArcCos[x] - Sqrt[1 - x^2]
    assert_eq!(
      interpret("Integrate[ArcCos[x], x]").unwrap(),
      "-Sqrt[1 - x^2] + x*ArcCos[x]"
    );
  }

  #[test]
  fn integrate_arccos_definite_pi() {
    // ∫_{-1}^{1} ArcCos[x] dx = Pi
    assert_eq!(interpret("Integrate[ArcCos[x], {x, -1, 1}]").unwrap(), "Pi");
  }

  // u-substitution power law: ∫ c x (a + b x^2)^p dx =
  //   c (a + b x^2)^(p+1) / (2 b (p+1)), for non-integer p.
  // (Integer powers are handled by a separate path; Wolfram expands those.)
  #[test]
  fn integrate_x_times_sqrt_quadratic() {
    assert_eq!(
      interpret("Integrate[x Sqrt[1 - x^2], x]").unwrap(),
      "-1/3*(1 - x^2)^(3/2)"
    );
    assert_eq!(
      interpret("Integrate[x Sqrt[a - x^2], x]").unwrap(),
      "-1/3*(a - x^2)^(3/2)"
    );
    assert_eq!(
      interpret("Integrate[x Sqrt[x^2 - 1], x]").unwrap(),
      "(-1 + x^2)^(3/2)/3"
    );
    assert_eq!(
      interpret("Integrate[x Sqrt[3 x^2 + 2], x]").unwrap(),
      "(2 + 3*x^2)^(3/2)/9"
    );
    // Leading numeric coefficient on the x factor.
    assert_eq!(
      interpret("Integrate[2 x Sqrt[1 - x^2], x]").unwrap(),
      "(-2*(1 - x^2)^(3/2))/3"
    );
  }

  #[test]
  fn integrate_x_times_negative_half_power() {
    // ∫ x / Sqrt[1 - x^2] dx = -Sqrt[1 - x^2]
    assert_eq!(
      interpret("Integrate[x / Sqrt[1 - x^2], x]").unwrap(),
      "-Sqrt[1 - x^2]"
    );
    // ∫ x (1 - x^2)^(3/2) dx = -(1 - x^2)^(5/2) / 5
    assert_eq!(
      interpret("Integrate[x (1 - x^2)^(3/2), x]").unwrap(),
      "-1/5*(1 - x^2)^(5/2)"
    );
  }

  #[test]
  fn integrate_x_sqrt_quadratic_definite() {
    // ∫_0^1 x Sqrt[1 - x^2] dx = 1/3
    assert_eq!(
      interpret("Integrate[x Sqrt[1 - x^2], {x, 0, 1}]").unwrap(),
      "1/3"
    );
    // ∫_0^1 x / Sqrt[1 - x^2] dx = 1
    assert_eq!(
      interpret("Integrate[x / Sqrt[1 - x^2], {x, 0, 1}]").unwrap(),
      "1"
    );
  }

  // The same u = h(x) power law applies when h is trigonometric:
  // ∫ Sin[x] Cos[x]^(1/2) dx = -2/3 Cos[x]^(3/2)  (u = Cos[x]).
  #[test]
  fn integrate_sin_times_sqrt_cos() {
    assert_eq!(
      interpret("Integrate[Sin[x] Cos[x]^(1/2), x]").unwrap(),
      "(-2*Cos[x]^(3/2))/3"
    );
  }

  #[test]
  fn integrate_arcsin_indefinite() {
    // ∫ ArcSin[x] dx = x ArcSin[x] + Sqrt[1 - x^2]
    assert_eq!(
      interpret("Integrate[ArcSin[x], x]").unwrap(),
      "Sqrt[1 - x^2] + x*ArcSin[x]"
    );
  }

  #[test]
  fn integrate_arctan_indefinite() {
    // ∫ ArcTan[x] dx = x ArcTan[x] - Log[1 + x^2] / 2
    assert_eq!(
      interpret("Integrate[ArcTan[x], x]").unwrap(),
      "x*ArcTan[x] - Log[1 + x^2]/2"
    );
  }

  // Integration by parts of the exponential/trig integral functions.
  #[test]
  fn integrate_exp_trig_integral_functions() {
    assert_eq!(
      interpret("Integrate[SinIntegral[x], x]").unwrap(),
      "Cos[x] + x*SinIntegral[x]"
    );
    assert_eq!(
      interpret("Integrate[CosIntegral[x], x]").unwrap(),
      "x*CosIntegral[x] - Sin[x]"
    );
    assert_eq!(
      interpret("Integrate[SinhIntegral[x], x]").unwrap(),
      "-Cosh[x] + x*SinhIntegral[x]"
    );
    assert_eq!(
      interpret("Integrate[CoshIntegral[x], x]").unwrap(),
      "x*CoshIntegral[x] - Sinh[x]"
    );
    assert_eq!(
      interpret("Integrate[ExpIntegralEi[x], x]").unwrap(),
      "-E^x + x*ExpIntegralEi[x]"
    );
    // ExpIntegralEi round-trips (its correction -E^x cancels cleanly).
    assert_eq!(
      interpret("D[Integrate[ExpIntegralEi[x], x], x]").unwrap(),
      "ExpIntegralEi[x]"
    );
  }

  // Integration by parts of the inverse hyperbolic functions.
  #[test]
  fn integrate_inverse_hyperbolic() {
    assert_eq!(
      interpret("Integrate[ArcSinh[x], x]").unwrap(),
      "-Sqrt[1 + x^2] + x*ArcSinh[x]"
    );
    assert_eq!(
      interpret("Integrate[ArcCosh[x], x]").unwrap(),
      "-(Sqrt[-1 + x]*Sqrt[1 + x]) + x*ArcCosh[x]"
    );
    assert_eq!(
      interpret("Integrate[ArcTanh[x], x]").unwrap(),
      "x*ArcTanh[x] + Log[1 - x^2]/2"
    );
    assert_eq!(
      interpret("Integrate[ArcCoth[x], x]").unwrap(),
      "x*ArcCoth[x] + Log[1 - x^2]/2"
    );
    // Round-trips back to the integrand.
    assert_eq!(
      interpret("D[Integrate[ArcSinh[x], x], x]").unwrap(),
      "ArcSinh[x]"
    );
    assert_eq!(
      interpret("D[Integrate[ArcTanh[x], x], x]").unwrap(),
      "ArcTanh[x]"
    );
  }

  // Integration by parts of the error / Fresnel functions.
  #[test]
  fn integrate_erf_fresnel_family() {
    assert_eq!(
      interpret("Integrate[Erf[x], x]").unwrap(),
      "1/(E^x^2*Sqrt[Pi]) + x*Erf[x]"
    );
    assert_eq!(
      interpret("Integrate[Erfc[x], x]").unwrap(),
      "-(1/(E^x^2*Sqrt[Pi])) + x*Erfc[x]"
    );
    assert_eq!(
      interpret("Integrate[Erfi[x], x]").unwrap(),
      "-(E^x^2/Sqrt[Pi]) + x*Erfi[x]"
    );
    assert_eq!(
      interpret("Integrate[FresnelS[x], x]").unwrap(),
      "Cos[(Pi*x^2)/2]/Pi + x*FresnelS[x]"
    );
    assert_eq!(
      interpret("Integrate[FresnelC[x], x]").unwrap(),
      "x*FresnelC[x] - Sin[(Pi*x^2)/2]/Pi"
    );
    // Round-trips back to the integrand.
    assert_eq!(interpret("D[Integrate[Erf[x], x], x]").unwrap(), "Erf[x]");
  }

  #[test]
  fn integrate_arcsin_linear_reciprocal_integer() {
    // ∫ ArcSin[x/3] dx = Sqrt[9 - x^2] + x*ArcSin[x/3]
    // Coefficient a = 1/q: `q^2` moves into the Sqrt as the constant term.
    assert_eq!(
      interpret("Integrate[ArcSin[x/3], x]").unwrap(),
      "Sqrt[9 - x^2] + x*ArcSin[x/3]"
    );
    assert_eq!(
      interpret("Integrate[ArcSin[x/5], x]").unwrap(),
      "Sqrt[25 - x^2] + x*ArcSin[x/5]"
    );
  }

  #[test]
  fn integrate_arcsin_linear_integer() {
    // ∫ ArcSin[n x] dx = Sqrt[1 - n^2 x^2]/n + x*ArcSin[n x]
    assert_eq!(
      interpret("Integrate[ArcSin[2*x], x]").unwrap(),
      "Sqrt[1 - 4*x^2]/2 + x*ArcSin[2*x]"
    );
    assert_eq!(
      interpret("Integrate[ArcSin[3*x], x]").unwrap(),
      "Sqrt[1 - 9*x^2]/3 + x*ArcSin[3*x]"
    );
  }

  #[test]
  fn integrate_arcsin_linear_rational() {
    // ∫ ArcSin[(p/q) x] dx = Sqrt[q^2 - p^2 x^2]/p + x*ArcSin[(p/q) x]
    assert_eq!(
      interpret("Integrate[ArcSin[2*x/3], x]").unwrap(),
      "Sqrt[9 - 4*x^2]/2 + x*ArcSin[(2*x)/3]"
    );
  }

  #[test]
  fn integrate_arccos_linear_reciprocal_integer() {
    // ∫ ArcCos[x/3] dx = -Sqrt[9 - x^2] + x*ArcCos[x/3]
    assert_eq!(
      interpret("Integrate[ArcCos[x/3], x]").unwrap(),
      "-Sqrt[9 - x^2] + x*ArcCos[x/3]"
    );
  }

  #[test]
  fn integrate_sin_linear_arg() {
    // ∫ sin(2x) dx = -1/2*cos(2x)
    assert_eq!(
      interpret("Integrate[Sin[2*x], x]").unwrap(),
      "-1/2*Cos[2*x]"
    );
  }

  #[test]
  fn integrate_cos_linear_arg() {
    // ∫ cos(3x) dx = sin(3x)/3
    assert_eq!(interpret("Integrate[Cos[3*x], x]").unwrap(), "Sin[3*x]/3");
  }

  #[test]
  fn integrate_sin_squared() {
    // ∫ sin²(x) dx = x/2 - sin(2x)/4
    assert_eq!(
      interpret("Integrate[Sin[x]^2, x]").unwrap(),
      "x/2 - Sin[2*x]/4"
    );
  }

  #[test]
  fn integrate_cos_squared() {
    // ∫ cos²(x) dx = x/2 + sin(2x)/4
    assert_eq!(
      interpret("Integrate[Cos[x]^2, x]").unwrap(),
      "x/2 + Sin[2*x]/4"
    );
  }

  /// Powers whose binomial coefficients overflow machine integers used to be
  /// left unevaluated.
  #[test]
  fn integrate_large_trig_powers() {
    assert_eq!(
      interpret("Integrate[Sin[x]^100, x][[1]]").unwrap(),
      "(12611418068195524166851562157*x)/158456325028528675187087900672"
    );
    assert_eq!(
      interpret("Integrate[Cos[x]^101, x][[-1]]").unwrap(),
      "Sin[x]^101/101"
    );
    for f in ["Sin[x]^100", "Sin[3*x]^101", "Cos[x]^200"] {
      assert_eq!(
        interpret(&format!("TrigReduce[D[Integrate[{f}, x], x] - {f}]"))
          .unwrap(),
        "0",
        "{f}"
      );
    }
  }

  // ∫ sinh²(a x) dx = sinh(2 a x)/(4 a) - x/2;
  // ∫ cosh²(a x) dx = sinh(2 a x)/(4 a) + x/2.
  #[test]
  fn integrate_hyperbolic_squared() {
    assert_eq!(
      interpret("Integrate[Sinh[x]^2, x]").unwrap(),
      "-1/2*x + Sinh[2*x]/4"
    );
    assert_eq!(
      interpret("Integrate[Cosh[x]^2, x]").unwrap(),
      "x/2 + Sinh[2*x]/4"
    );
    // Linear argument carries the 1/a factor.
    assert_eq!(
      interpret("Integrate[Cosh[3 x]^2, x]").unwrap(),
      "x/2 + Sinh[6*x]/12"
    );
    // Symbolic coefficient.
    assert_eq!(
      interpret("Integrate[Sinh[a x]^2, x]").unwrap(),
      "-1/2*x + Sinh[2*a*x]/(4*a)"
    );
  }

  // ∫ tan²/cot²/tanh²/coth² — wolframscript keeps the linear term as
  // ArcTan[Tan[u]] / ArcTanh[Tanh[u]] rather than simplifying it back to x.
  #[test]
  fn integrate_tangent_squared_family() {
    assert_eq!(
      interpret("Integrate[Tan[x]^2, x]").unwrap(),
      "-ArcTan[Tan[x]] + Tan[x]"
    );
    assert_eq!(
      interpret("Integrate[Cot[x]^2, x]").unwrap(),
      "-ArcTan[Tan[x]] - Cot[x]"
    );
    assert_eq!(
      interpret("Integrate[Tanh[x]^2, x]").unwrap(),
      "ArcTanh[Tanh[x]] - Tanh[x]"
    );
    assert_eq!(
      interpret("Integrate[Coth[x]^2, x]").unwrap(),
      "ArcTanh[Tanh[x]] - Coth[x]"
    );
    // Linear argument carries the 1/a factor.
    assert_eq!(
      interpret("Integrate[Tan[3 x]^2, x]").unwrap(),
      "-1/3*ArcTan[Tan[3*x]] + Tan[3*x]/3"
    );
  }

  #[test]
  fn integrate_log_power_over_x() {
    // ∫ Log[x]^n/x dx = Log[x]^(n+1)/(n+1) via u = Log[x].
    assert_eq!(interpret("Integrate[Log[x]^2/x, x]").unwrap(), "Log[x]^3/3");
    assert_eq!(interpret("Integrate[Log[x]^3/x, x]").unwrap(), "Log[x]^4/4");
    // Negative powers.
    assert_eq!(
      interpret("Integrate[1/(x Log[x]^2), x]").unwrap(),
      "-Log[x]^(-1)"
    );
    assert_eq!(
      interpret("Integrate[1/(x Log[x]^3), x]").unwrap(),
      "-1/2*1/Log[x]^2"
    );
    // Constant coefficient is carried through.
    assert_eq!(
      interpret("Integrate[5 Log[x]^2/x, x]").unwrap(),
      "(5*Log[x]^3)/3"
    );
    // n = 1 and n = -1 keep their existing closed forms.
    assert_eq!(interpret("Integrate[Log[x]/x, x]").unwrap(), "Log[x]^2/2");
    assert_eq!(
      interpret("Integrate[1/(x Log[x]), x]").unwrap(),
      "Log[Log[x]]"
    );
  }

  #[test]
  fn integrate_sin_squared_definite() {
    // ∫_0^Pi sin²(x) dx = Pi/2
    assert_eq!(
      interpret("Integrate[Sin[x]^2, {x, 0, Pi}]").unwrap(),
      "Pi/2"
    );
  }

  #[test]
  fn integrate_tan() {
    // ∫ tan(x) dx = -Log[Cos[x]]
    assert_eq!(interpret("Integrate[Tan[x], x]").unwrap(), "-Log[Cos[x]]");
  }

  #[test]
  fn integrate_cot() {
    // ∫ cot(x) dx = Log[Sin[x]]
    assert_eq!(interpret("Integrate[Cot[x], x]").unwrap(), "Log[Sin[x]]");
  }

  // Products of trig functions of one argument reducing to Sin^p/Cos or
  // Cos^p/Sin. All expected strings verified against wolframscript.
  #[test]
  fn integrate_trig_quotients() {
    // Even sin power over cos: ArcTanh[Sin] minus odd sin powers.
    assert_eq!(
      interpret("Integrate[Sin[x]*Tan[x], x]").unwrap(),
      "ArcTanh[Sin[x]] - Sin[x]"
    );
    assert_eq!(
      interpret("Integrate[Sin[x]^2/Cos[x], x]").unwrap(),
      "ArcTanh[Sin[x]] - Sin[x]"
    );
    assert_eq!(
      interpret("Integrate[Sin[x]^3*Tan[x], x]").unwrap(),
      "ArcTanh[Sin[x]] - Sin[x] - Sin[x]^3/3"
    );
    assert_eq!(
      interpret("Integrate[Sin[x]^5*Tan[x], x]").unwrap(),
      "ArcTanh[Sin[x]] - Sin[x] - Sin[x]^3/3 - Sin[x]^5/5"
    );
    // Linear argument coefficient is divided through.
    assert_eq!(
      interpret("Integrate[Sin[2*x]*Tan[2*x], x]").unwrap(),
      "ArcTanh[Sin[2*x]]/2 - Sin[2*x]/2"
    );
    // Odd sin power over cos: -Log[Cos] plus even cos powers.
    assert_eq!(
      interpret("Integrate[Sin[x]^2*Tan[x], x]").unwrap(),
      "Cos[x]^2/2 - Log[Cos[x]]"
    );
    assert_eq!(
      interpret("Integrate[Sin[x]^4*Tan[x], x]").unwrap(),
      "Cos[x]^2 - Cos[x]^4/4 - Log[Cos[x]]"
    );
    assert_eq!(
      interpret("Integrate[Sin[2*x]^2*Tan[2*x], x]").unwrap(),
      "Cos[2*x]^2/4 - Log[Cos[2*x]]/2"
    );
    // Cos powers over sin.
    assert_eq!(
      interpret("Integrate[Cos[x]*Cot[x], x]").unwrap(),
      "Cos[x] + Log[Tan[x/2]]"
    );
    assert_eq!(
      interpret("Integrate[Cos[3*x]*Cot[3*x], x]").unwrap(),
      "Cos[3*x]/3 + Log[Tan[(3*x)/2]]/3"
    );
    assert_eq!(
      interpret("Integrate[Cos[x]^2*Cot[x], x]").unwrap(),
      "Log[Sin[x]] - Sin[x]^2/2"
    );
    assert_eq!(
      interpret("Integrate[Cos[x]^4*Cot[x], x]").unwrap(),
      "Log[Sin[x]] - Sin[x]^2 + Sin[x]^4/4"
    );
    // Sec/Csc spellings of the same quotients. Regression: Sin[x]*Sec[x]
    // used to reach integration by parts and gain a spurious constant
    // (-1 - Log[Cos[x]]); Cos[x]*Csc[x] hit the log-derivative rule with an
    // uncanonical base (Log[1 - Cos[x]^2]/2).
    assert_eq!(
      interpret("Integrate[Sin[x]*Sec[x], x]").unwrap(),
      "-Log[Cos[x]]"
    );
    assert_eq!(
      interpret("Integrate[Cos[x]*Csc[x], x]").unwrap(),
      "Log[Sin[x]]"
    );
  }

  // ∫ g'/g dx = Log[g] for a transcendental g (logarithmic-derivative rule).
  #[test]
  fn integrate_one_over_x_log_x() {
    assert_eq!(
      interpret("Integrate[1/(x Log[x]), x]").unwrap(),
      "Log[Log[x]]"
    );
  }

  #[test]
  fn integrate_cos_over_sin() {
    assert_eq!(
      interpret("Integrate[Cos[x]/Sin[x], x]").unwrap(),
      "Log[Sin[x]]"
    );
  }

  #[test]
  fn integrate_exp_over_one_plus_exp() {
    assert_eq!(
      interpret("Integrate[E^x/(1 + E^x), x]").unwrap(),
      "Log[1 + E^x]"
    );
  }

  #[test]
  fn integrate_exp_times_sin() {
    assert_eq!(
      interpret("Integrate[E^x Sin[x], x]").unwrap(),
      "(E^x*(-Cos[x] + Sin[x]))/2"
    );
  }

  #[test]
  fn integrate_exp_times_cos() {
    assert_eq!(
      interpret("Integrate[E^x Cos[x], x]").unwrap(),
      "(E^x*(Cos[x] + Sin[x]))/2"
    );
  }

  #[test]
  fn integrate_exp_times_trig_scaled() {
    // Scaled exponent and trig argument: a = 2, b = 3, a^2 + b^2 = 13.
    assert_eq!(
      interpret("Integrate[E^(2 x) Sin[3 x], x]").unwrap(),
      "(E^(2*x)*(-3*Cos[3*x] + 2*Sin[3*x]))/13"
    );
    // Negative exponent coefficient.
    assert_eq!(
      interpret("Integrate[E^(-x) Cos[x], x]").unwrap(),
      "(-Cos[x] + Sin[x])/(2*E^x)"
    );
  }

  #[test]
  fn integrate_exp_times_trig_symbolic() {
    assert_eq!(
      interpret("Integrate[E^(a x) Sin[b x], x]").unwrap(),
      "(E^(a*x)*(-(b*Cos[b*x]) + a*Sin[b*x]))/(a^2 + b^2)"
    );
  }

  #[test]
  fn integrate_const_times_exp_trig() {
    assert_eq!(
      interpret("Integrate[3 E^x Sin[x], x]").unwrap(),
      "(3*E^x*(-Cos[x] + Sin[x]))/2"
    );
  }

  #[test]
  fn integrate_reciprocal_trig_squared() {
    // 1/Cos[x]^2 = Sec[x]^2 etc. — integrate via the reciprocal-trig rewrite.
    assert_eq!(interpret("Integrate[1/Cos[x]^2, x]").unwrap(), "Tan[x]");
    assert_eq!(interpret("Integrate[1/Sin[x]^2, x]").unwrap(), "-Cot[x]");
    assert_eq!(interpret("Integrate[1/Cosh[x]^2, x]").unwrap(), "Tanh[x]");
    assert_eq!(interpret("Integrate[1/Sinh[x]^2, x]").unwrap(), "-Coth[x]");
    // A linear argument scales the result.
    assert_eq!(
      interpret("Integrate[1/Cos[2 x]^2, x]").unwrap(),
      "Tan[2*x]/2"
    );
  }

  #[test]
  fn integrate_reciprocal_trig_first_power() {
    assert_eq!(
      interpret("Integrate[1/Cos[x], x]").unwrap(),
      "ArcCoth[Sin[x]]"
    );
    assert_eq!(
      interpret("Integrate[1/Sin[x], x]").unwrap(),
      "-ArcTanh[Cos[x]]"
    );
  }

  #[test]
  fn integrate_deriv_over_power() {
    // ∫ g'(x)/g(x)^n dx = g^(1-n)/(1-n) (u = g(x) substitution, n >= 2).
    assert_eq!(
      interpret("Integrate[x/(x^2 + 1)^2, x]").unwrap(),
      "-1/2*1/(1 + x^2)"
    );
    assert_eq!(
      interpret("Integrate[x/(x^2 + 1)^3, x]").unwrap(),
      "-1/4*1/(1 + x^2)^2"
    );
    assert_eq!(
      interpret("Integrate[x/(x^2 + 4)^2, x]").unwrap(),
      "-1/2*1/(4 + x^2)"
    );
    // Numerator that is exactly g'(x).
    assert_eq!(
      interpret("Integrate[(2 x + 1)/(x^2 + x + 1)^2, x]").unwrap(),
      "-(1 + x + x^2)^(-1)"
    );
    // Higher-degree base.
    assert_eq!(
      interpret("Integrate[x^2/(x^3 + 1)^2, x]").unwrap(),
      "-1/3*1/(1 + x^3)"
    );
  }

  #[test]
  fn integrate_deriv_over_power_definite() {
    assert_eq!(
      interpret("Integrate[x/(x^2 + 1)^2, {x, 0, 1}]").unwrap(),
      "1/4"
    );
  }

  #[test]
  fn integrate_one_over_x_one_plus_log() {
    assert_eq!(
      interpret("Integrate[1/(x (1 + Log[x])), x]").unwrap(),
      "Log[1 + Log[x]]"
    );
  }

  #[test]
  fn integrate_scaled_log_derivative() {
    assert_eq!(
      interpret("Integrate[1/(2 x Log[x]), x]").unwrap(),
      "Log[Log[x]]/2"
    );
  }

  // Not a logarithmic derivative (the ratio isn't constant): must NOT collapse
  // to Log, but integrate to Log[x]^2/2 via the existing path.
  #[test]
  fn integrate_log_over_x_not_log_derivative() {
    assert_eq!(interpret("Integrate[Log[x]/x, x]").unwrap(), "Log[x]^2/2");
  }

  // Elementary hyperbolic / reciprocal-trig antiderivatives (wolframscript's
  // ArcCoth/ArcTanh forms for Sec/Csc).
  #[test]
  fn integrate_tanh_coth() {
    assert_eq!(interpret("Integrate[Tanh[x], x]").unwrap(), "Log[Cosh[x]]");
    assert_eq!(
      interpret("Integrate[Tanh[2 x], x]").unwrap(),
      "Log[Cosh[2*x]]/2"
    );
    assert_eq!(interpret("Integrate[Coth[x], x]").unwrap(), "Log[Sinh[x]]");
    assert_eq!(
      interpret("Integrate[Coth[3 x], x]").unwrap(),
      "Log[Sinh[3*x]]/3"
    );
  }

  #[test]
  fn integrate_sec_csc() {
    assert_eq!(
      interpret("Integrate[Sec[x], x]").unwrap(),
      "ArcCoth[Sin[x]]"
    );
    assert_eq!(
      interpret("Integrate[Sec[2 x], x]").unwrap(),
      "ArcCoth[Sin[2*x]]/2"
    );
    assert_eq!(
      interpret("Integrate[Csc[x], x]").unwrap(),
      "-ArcTanh[Cos[x]]"
    );
    assert_eq!(
      interpret("Integrate[Csc[5 x], x]").unwrap(),
      "-1/5*ArcTanh[Cos[5*x]]"
    );
  }

  #[test]
  fn integrate_sin_cos_product() {
    // ∫ Sin[x]*Cos[x] dx = -1/2*Cos[x]^2
    assert_eq!(
      interpret("Integrate[Sin[x] * Cos[x], x]").unwrap(),
      "-1/2*Cos[x]^2"
    );
  }

  // Products that are exact derivatives of an elementary function.
  #[test]
  fn integrate_derivative_products() {
    assert_eq!(interpret("Integrate[Sec[x] Tan[x], x]").unwrap(), "Sec[x]");
    assert_eq!(interpret("Integrate[Csc[x] Cot[x], x]").unwrap(), "-Csc[x]");
    assert_eq!(
      interpret("Integrate[Sech[x] Tanh[x], x]").unwrap(),
      "-Sech[x]"
    );
    assert_eq!(
      interpret("Integrate[Csch[x] Coth[x], x]").unwrap(),
      "-Csch[x]"
    );
  }

  #[test]
  fn integrate_derivative_product_with_factors() {
    // Linear argument carries a 1/a factor; constant factors pass through.
    assert_eq!(
      interpret("Integrate[Sec[2 x] Tan[2 x], x]").unwrap(),
      "Sec[2*x]/2"
    );
    assert_eq!(
      interpret("Integrate[2 Sec[x] Tan[x], x]").unwrap(),
      "2*Sec[x]"
    );
  }

  #[test]
  fn integrate_hyperbolic_squares() {
    assert_eq!(interpret("Integrate[Sech[x]^2, x]").unwrap(), "Tanh[x]");
    assert_eq!(interpret("Integrate[Csch[x]^2, x]").unwrap(), "-Coth[x]");
    assert_eq!(
      interpret("Integrate[Sech[3 x]^2, x]").unwrap(),
      "Tanh[3*x]/3"
    );
  }

  // ∫ sech = -ArcCot[Sinh], ∫ csch = -ArcTanh[Cosh] (wolframscript's forms).
  #[test]
  fn integrate_sech_csch() {
    assert_eq!(
      interpret("Integrate[Sech[x], x]").unwrap(),
      "-ArcCot[Sinh[x]]"
    );
    assert_eq!(
      interpret("Integrate[Sech[2 x], x]").unwrap(),
      "-1/2*ArcCot[Sinh[2*x]]"
    );
    assert_eq!(
      interpret("Integrate[Csch[x], x]").unwrap(),
      "-ArcTanh[Cosh[x]]"
    );
    assert_eq!(
      interpret("Integrate[Csch[3 x], x]").unwrap(),
      "-1/3*ArcTanh[Cosh[3*x]]"
    );
  }

  #[test]
  fn integrate_four_sin_cos_product() {
    // ∫ 4 Sin[x] Cos[x] dx = -2 Cos[x]^2 (up to an additive constant;
    // matches wolframscript's canonical branch).
    assert_eq!(
      interpret("Integrate[4 Sin[x] Cos[x], x]").unwrap(),
      "-2*Cos[x]^2"
    );
  }

  #[test]
  fn integrate_derivative_of_undefined_function_stays_unevaluated() {
    // Integrate[f'[x], {x, a, b}] — without the Fundamental Theorem rule,
    // both Woxi and wolframscript leave this unevaluated.
    assert_eq!(
      interpret("Integrate[f'[x], {x, a, b}]").unwrap(),
      "Integrate[Derivative[1][f][x], {x, a, b}]"
    );
  }

  #[test]
  fn integrate_sin_cos_squared() {
    // ∫ Sin[x]*Cos[x]^2 dx = -1/3*Cos[x]^3
    assert_eq!(
      interpret("Integrate[Sin[x] * Cos[x]^2, x]").unwrap(),
      "-1/3*Cos[x]^3"
    );
  }

  #[test]
  fn integrate_sin_squared_cos() {
    // ∫ Sin[x]^2*Cos[x] dx = Sin[x]^3/3
    assert_eq!(
      interpret("Integrate[Sin[x]^2 * Cos[x], x]").unwrap(),
      "Sin[x]^3/3"
    );
  }

  #[test]
  fn integrate_sin_cos_product_linear_arg() {
    // ∫ Sin[2x]*Cos[2x] dx = -Cos[4x]/8 via the double-angle identity,
    // matching wolframscript (which uses this form when |a| > 1).
    assert_eq!(
      interpret("Integrate[Sin[2*x] * Cos[2*x], x]").unwrap(),
      "-1/8*Cos[4*x]"
    );
  }

  #[test]
  fn integrate_sin_cubed_cos() {
    // ∫ Sin[x]^3*Cos[x] dx = Sin[x]^4/4
    assert_eq!(
      interpret("Integrate[Sin[x]^3 * Cos[x], x]").unwrap(),
      "Sin[x]^4/4"
    );
  }

  /// `Sin[a x] Sin[b x]` with `a != b` is the same-argument product's
  /// same-argument neighbor: the double-angle identity above only applies
  /// when both factors share one argument, so a genuinely different pair
  /// of frequencies needs the product-to-sum identity
  /// `Sin[A] Sin[B] = (Cos[A-B] - Cos[A+B]) / 2` instead. This is the
  /// orthogonality integral a Fourier series relies on.
  #[test]
  fn integrate_sin_sin_product_different_frequencies() {
    assert_eq!(
      interpret("Integrate[Sin[x] * Sin[2*x], x]").unwrap(),
      "Sin[x]/2 - Sin[3*x]/6"
    );
  }

  #[test]
  fn integrate_cos_cos_product_different_frequencies() {
    // Cos[A] Cos[B] = (Cos[A-B] + Cos[A+B]) / 2
    assert_eq!(
      interpret("Integrate[Cos[x] * Cos[3*x], x]").unwrap(),
      "Sin[2*x]/4 + Sin[4*x]/8"
    );
  }

  #[test]
  fn integrate_sin_cos_product_different_frequencies() {
    // Sin[A] Cos[B] = (Sin[A+B] + Sin[A-B]) / 2
    assert_eq!(
      interpret("Integrate[Sin[2*x] * Cos[3*x], x]").unwrap(),
      "Cos[x]/2 - Cos[5*x]/10"
    );
  }

  /// The orthogonality relations a Fourier series is built on: sines and
  /// cosines of different integer multiples of `Pi` over a symmetric
  /// period integrate to exactly zero, while a matching pair of
  /// frequencies integrates to a nonzero constant. Regression test for a
  /// bug where `Integrate[Sin[m Pi x] Sin[n Pi x], {x, -1, 1}]` (m != n)
  /// was left unevaluated instead of reducing to `0`, because the
  /// same-argument product handler bails out on differing arguments and
  /// nothing else picked up the product-to-sum identity.
  #[test]
  fn orthogonality_of_sines_and_cosines_over_symmetric_period() {
    assert_eq!(
      interpret("Integrate[Sin[1*Pi*x] * Sin[2*Pi*x], {x, -1, 1}]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Integrate[Cos[1*Pi*x] * Cos[2*Pi*x], {x, -1, 1}]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Integrate[Sin[2*Pi*x] * Sin[3*Pi*x], {x, -1, 1}]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Integrate[Sin[2*Pi*x] * Cos[3*Pi*x], {x, -1, 1}]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Integrate[Sin[2*Pi*x] * Sin[2*Pi*x], {x, -1, 1}]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Integrate[Cos[3*Pi*x] * Cos[3*Pi*x], {x, -1, 1}]").unwrap(),
      "1"
    );
  }

  #[test]
  fn integrate_sin_cos_cubed() {
    // ∫ Sin[x]*Cos[x]^3 dx = -1/4*Cos[x]^4
    assert_eq!(
      interpret("Integrate[Sin[x] * Cos[x]^3, x]").unwrap(),
      "-1/4*Cos[x]^4"
    );
  }

  #[test]
  fn integrate_sec_squared() {
    // ∫ sec²(x) dx = Tan[x]
    assert_eq!(interpret("Integrate[Sec[x]^2, x]").unwrap(), "Tan[x]");
  }

  #[test]
  fn integrate_csc_squared() {
    // ∫ csc²(x) dx = -Cot[x]
    assert_eq!(interpret("Integrate[Csc[x]^2, x]").unwrap(), "-Cot[x]");
  }

  #[test]
  fn integrate_tan_linear_arg() {
    // ∫ tan(2x) dx = -Log[Cos[2x]]/2
    assert_eq!(
      interpret("Integrate[Tan[2*x], x]").unwrap(),
      "-1/2*Log[Cos[2*x]]"
    );
  }

  #[test]
  fn integrate_sec_squared_linear_arg() {
    // ∫ sec²(3x) dx = Tan[3x]/3
    assert_eq!(interpret("Integrate[Sec[3*x]^2, x]").unwrap(), "Tan[3*x]/3");
  }

  #[test]
  fn integrate_inverse_sqrt_one_minus_x2() {
    // ∫ 1/Sqrt[1 - x^2] dx = ArcSin[x]
    assert_eq!(
      interpret("Integrate[1/Sqrt[1 - x^2], x]").unwrap(),
      "ArcSin[x]"
    );
  }

  #[test]
  fn integrate_inverse_sqrt_one_plus_x2() {
    // ∫ 1/Sqrt[1 + x^2] dx = ArcSinh[x]
    assert_eq!(
      interpret("Integrate[1/Sqrt[1 + x^2], x]").unwrap(),
      "ArcSinh[x]"
    );
  }
}

mod definite_integrals {
  use super::*;

  // Definite integral of Abs of a linear argument, via the continuous
  // antiderivative u*Abs[u]/(2 u').
  #[test]
  fn abs_linear() {
    // Interval straddling the sign change at 0.
    assert_eq!(interpret("Integrate[Abs[x], {x, -1, 1}]").unwrap(), "1");
    assert_eq!(interpret("Integrate[Abs[x], {x, -2, 3}]").unwrap(), "13/2");
    // Wholly positive / wholly negative sub-intervals.
    assert_eq!(interpret("Integrate[Abs[x], {x, 0, 2}]").unwrap(), "2");
    assert_eq!(interpret("Integrate[Abs[x], {x, 1, 3}]").unwrap(), "4");
    assert_eq!(interpret("Integrate[Abs[x], {x, -3, -1}]").unwrap(), "4");
    assert_eq!(interpret("Integrate[Abs[x], {x, 1/2, 2}]").unwrap(), "15/8");
    // Shifted and scaled arguments.
    assert_eq!(
      interpret("Integrate[Abs[x - 1], {x, 0, 3}]").unwrap(),
      "5/2"
    );
    assert_eq!(
      interpret("Integrate[Abs[2 x + 1], {x, -2, 2}]").unwrap(),
      "17/2"
    );
  }

  #[test]
  fn log_sin_over_half_period() {
    // Euler: ∫_0^{π/2} Log[Sin[x]] dx = -(π Log[2])/2
    assert_eq!(
      interpret("Integrate[Log[Sin[x]], {x, 0, Pi/2}]").unwrap(),
      "-1/2*(Pi*Log[2])"
    );
  }

  #[test]
  fn log_cos_over_half_period() {
    assert_eq!(
      interpret("Integrate[Log[Cos[x]], {x, 0, Pi/2}]").unwrap(),
      "-1/2*(Pi*Log[2])"
    );
  }

  #[test]
  fn log_tan_and_log_cot_over_half_period() {
    // Tan and Cot swap under x -> Pi/2 - x, so both integrals vanish.
    assert_eq!(
      interpret("Integrate[Log[Tan[x]], {x, 0, Pi/2}]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Integrate[Log[Cot[x]], {x, 0, Pi/2}]").unwrap(),
      "0"
    );
  }

  #[test]
  fn log_sin_over_full_period() {
    // ∫_0^π Log[Sin[x]] dx = -π Log[2]
    assert_eq!(
      interpret("Integrate[Log[Sin[x]], {x, 0, Pi}]").unwrap(),
      "-(Pi*Log[2])"
    );
  }

  #[test]
  fn log_sin_other_variable_name() {
    assert_eq!(
      interpret("Integrate[Log[Sin[y]], {y, 0, Pi/2}]").unwrap(),
      "-1/2*(Pi*Log[2])"
    );
  }

  #[test]
  fn log_sin_wrong_bounds_stays_unevaluated() {
    // The table entry must not misfire on other bounds. (wolframscript
    // returns a PolyLog closed form here, which woxi doesn't support yet —
    // falling through unevaluated is the safe behavior.)
    assert_eq!(
      interpret("Integrate[Log[Sin[x]], {x, 0, 1}]").unwrap(),
      "Integrate[Log[Sin[x]], {x, 0, 1}]"
    );
  }

  #[test]
  fn definite_integral_constant_factor_linearity() {
    // Constant factors are pulled out of known definite integrals.
    assert_eq!(
      interpret("Integrate[3 Log[Sin[x]], {x, 0, Pi/2}]").unwrap(),
      "(-3*Pi*Log[2])/2"
    );
    assert_eq!(
      interpret("Integrate[Log[Sin[x]]/2, {x, 0, Pi/2}]").unwrap(),
      "-1/4*(Pi*Log[2])"
    );
    assert_eq!(
      interpret("Integrate[-Log[Sin[x]], {x, 0, Pi/2}]").unwrap(),
      "(Pi*Log[2])/2"
    );
    // Symbolic constant factor times the Bessel integral representation.
    assert_eq!(
      interpret("Integrate[Pi Cos[Sin[x]], {x, 0, Pi}]").unwrap(),
      "Pi^2*BesselJ[0, 1]"
    );
  }

  #[test]
  fn bose_integral_exact() {
    assert_eq!(
      interpret("Integrate[x^2/(Exp[x] - 1), {x, 0, Infinity}]").unwrap(),
      "2*Zeta[3]"
    );
    assert_eq!(
      interpret("Integrate[Sqrt[x]/(Exp[x] - 1), {x, 0, Infinity}]").unwrap(),
      "(Sqrt[Pi]*Zeta[3/2])/2"
    );
    assert_eq!(
      interpret("Integrate[x/(Exp[x] - 1), {x, 0, Infinity}]").unwrap(),
      "Pi^2/6"
    );
  }

  #[test]
  fn bose_integral_with_fugacity_factor() {
    // ∫_0^∞ Sqrt[x]/(a E^x - 1) dx = (Sqrt[Pi]/2) PolyLog[3/2, 1/a]
    assert_eq!(
      interpret("Integrate[Sqrt[x]/(1.2 Exp[x] - 1), {x, 0, Infinity}]")
        .unwrap(),
      interpret("N[Sqrt[Pi]/2 PolyLog[3/2, 1/1.2]]").unwrap()
    );
    assert_eq!(
      interpret("Integrate[x/(3 Exp[x] - 1), {x, 0, Infinity}]").unwrap(),
      "PolyLog[2, 1/3]"
    );
  }

  #[test]
  fn divergent_bose_integral_stays_unevaluated() {
    assert_eq!(
      interpret("Integrate[1/(Exp[x] - 1), {x, 0, Infinity}]").unwrap(),
      "Integrate[(-1 + E^x)^(-1), {x, 0, Infinity}]"
    );
  }

  #[test]
  fn gaussian_integral_full() {
    // ∫_{-∞}^{∞} E^(-x^2) dx = Sqrt[Pi]
    assert_eq!(
      interpret("Integrate[E^(-x^2), {x, -Infinity, Infinity}]").unwrap(),
      "Sqrt[Pi]"
    );
  }

  #[test]
  fn gaussian_integral_with_coefficient() {
    // ∫_{-∞}^{∞} E^(-2x^2) dx = Sqrt[Pi/2]
    assert_eq!(
      interpret("Integrate[E^(-2*x^2), {x, -Infinity, Infinity}]").unwrap(),
      "Sqrt[Pi/2]"
    );
  }

  #[test]
  fn half_gaussian_integral() {
    // ∫_0^{∞} E^(-x^2) dx = Sqrt[Pi]/2
    assert_eq!(
      interpret("Integrate[E^(-x^2), {x, 0, Infinity}]").unwrap(),
      "Sqrt[Pi]/2"
    );
  }

  #[test]
  fn gaussian_moment_full_range() {
    // ∫_{-∞}^{∞} x^(2m) E^(-x^2) dx = (2m-1)!! Sqrt[Pi] / 2^m
    assert_eq!(
      interpret("Integrate[x^2 Exp[-x^2], {x, -Infinity, Infinity}]").unwrap(),
      "Sqrt[Pi]/2"
    );
    assert_eq!(
      interpret("Integrate[x^4 Exp[-x^2], {x, -Infinity, Infinity}]").unwrap(),
      "(3*Sqrt[Pi])/4"
    );
    assert_eq!(
      interpret("Integrate[x^6 Exp[-x^2], {x, -Infinity, Infinity}]").unwrap(),
      "(15*Sqrt[Pi])/8"
    );
    // Odd powers integrate to zero by symmetry.
    assert_eq!(
      interpret("Integrate[x^3 Exp[-x^2], {x, -Infinity, Infinity}]").unwrap(),
      "0"
    );
  }

  #[test]
  fn gaussian_moment_with_coefficient_and_constant() {
    // Coefficient a in the exponent: ∫_{-∞}^{∞} x^2 E^(-2 x^2) dx = Sqrt[Pi/2]/4
    assert_eq!(
      interpret("Integrate[x^2 Exp[-2 x^2], {x, -Infinity, Infinity}]")
        .unwrap(),
      "Sqrt[Pi/2]/4"
    );
    // A constant factor multiplies through.
    assert_eq!(
      interpret("Integrate[3 x^2 Exp[-x^2], {x, -Infinity, Infinity}]")
        .unwrap(),
      "(3*Sqrt[Pi])/2"
    );
  }

  #[test]
  fn gaussian_moment_half_range() {
    // ∫_0^{∞} x^(2m) E^(-x^2) dx is half the full-range even moment.
    assert_eq!(
      interpret("Integrate[x^2 Exp[-x^2], {x, 0, Infinity}]").unwrap(),
      "Sqrt[Pi]/4"
    );
    assert_eq!(
      interpret("Integrate[x^4 Exp[-x^2], {x, 0, Infinity}]").unwrap(),
      "(3*Sqrt[Pi])/8"
    );
    // Odd powers over (0, ∞): ∫_0^∞ x^(2k+1) E^(-a x^2) dx = k!/(2 a^(k+1)).
    assert_eq!(
      interpret("Integrate[x Exp[-x^2], {x, 0, Infinity}]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("Integrate[x^3 Exp[-x^2], {x, 0, Infinity}]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("Integrate[x^3 Exp[-2 x^2], {x, 0, Infinity}]").unwrap(),
      "1/8"
    );
  }

  #[test]
  fn dirac_delta_sifting() {
    // ∫ g(x) DiracDelta[x - x0] dx = g(x0) when x0 is inside the bounds.
    assert_eq!(
      interpret("Integrate[DiracDelta[x - 2] x^2, {x, 0, 5}]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("Integrate[DiracDelta[x] Exp[x], {x, -1, 1}]").unwrap(),
      "1"
    );
    // No weight factor → just 1.
    assert_eq!(
      interpret("Integrate[DiracDelta[x - 3], {x, 0, 5}]").unwrap(),
      "1"
    );
    // Infinite bounds.
    assert_eq!(
      interpret("Integrate[DiracDelta[x] Cos[x], {x, -Infinity, Infinity}]")
        .unwrap(),
      "1"
    );
    // Negative shift inside the interval.
    assert_eq!(
      interpret("Integrate[DiracDelta[x + 1] x^2, {x, -3, 3}]").unwrap(),
      "1"
    );
    // Rational root with a transcendental weight.
    assert_eq!(
      interpret("Integrate[DiracDelta[x - 1/2] Sin[Pi x], {x, 0, 1}]").unwrap(),
      "1"
    );
  }

  #[test]
  fn dirac_delta_scaled_argument_and_outside() {
    // DiracDelta[c x + d] scales by 1/|c|: DiracDelta[2x-4] = DiracDelta[x-2]/2.
    assert_eq!(
      interpret("Integrate[DiracDelta[2 x - 4] x, {x, 0, 5}]").unwrap(),
      "1"
    );
    // Root strictly outside the bounds → integral is 0.
    assert_eq!(
      interpret("Integrate[DiracDelta[x - 2] x^2, {x, 0, 1}]").unwrap(),
      "0"
    );
  }

  #[test]
  fn dirac_delta_symbolic_and_boundary_roots() {
    // Symbolic root over the whole real line → ConditionalExpression.
    assert_eq!(
      interpret("Integrate[f[x] DiracDelta[x - a], {x, -Infinity, Infinity}]")
        .unwrap(),
      "ConditionalExpression[f[a], Element[a, Reals]]"
    );
    // Root landing on a boundary → g(x0) * HeavisideTheta[0].
    assert_eq!(
      interpret("Integrate[DiracDelta[x - 5] x, {x, 0, 5}]").unwrap(),
      "5*HeavisideTheta[0]"
    );
    assert_eq!(
      interpret("Integrate[DiracDelta[x] (x + 1), {x, 0, 5}]").unwrap(),
      "HeavisideTheta[0]"
    );
    assert_eq!(
      interpret("Integrate[DiracDelta[x - 5] (x + 1), {x, 0, 5}]").unwrap(),
      "6*HeavisideTheta[0]"
    );
  }

  #[test]
  fn divergent_integral_returns_unevaluated() {
    // Improper integrals that diverge at an infinite bound stay unevaluated,
    // matching wolframscript's Integrate::idiv behavior. Regression for
    // mathics calculus.py:1006.
    assert_eq!(
      interpret("Integrate[1, {x, Infinity, 0}]").unwrap(),
      "Integrate[1, {x, Infinity, 0}]"
    );
    assert_eq!(
      interpret("Integrate[x, {x, 0, Infinity}]").unwrap(),
      "Integrate[x, {x, 0, Infinity}]"
    );
    assert_eq!(
      interpret("Integrate[x^2, {x, 0, Infinity}]").unwrap(),
      "Integrate[x^2, {x, 0, Infinity}]"
    );
  }

  #[test]
  fn definite_integral_polynomial() {
    // ∫_0^1 x^2 dx = 1/3
    assert_eq!(interpret("Integrate[x^2, {x, 0, 1}]").unwrap(), "1/3");
  }

  #[test]
  fn definite_integral_constant() {
    // ∫_0^3 5 dx = 15
    assert_eq!(interpret("Integrate[5, {x, 0, 3}]").unwrap(), "15");
  }

  // An `Assumptions -> cond` option (and other option rules) must be treated as
  // an option, not as an extra integration variable. Previously the option was
  // swallowed by the multivariate path, yielding a nested `Integrate[Integrate[
  // …, Assumptions -> …], …]`. The Assumptions option is honored via the same
  // mechanism as `Assuming[…]`.
  #[test]
  fn definite_integral_with_assumptions_option() {
    assert_eq!(
      interpret("Integrate[x^2, {x, 0, b}, Assumptions -> b > 0]").unwrap(),
      "b^3/3"
    );
    assert_eq!(
      interpret("Integrate[Cos[x], {x, 0, t}, Assumptions -> t > 0]").unwrap(),
      "Sin[t]"
    );
    // An irrelevant assumption is simply stripped — no nested Integrate.
    assert_eq!(
      interpret("Integrate[x^2, {x, 0, 1}, Assumptions -> x > 0]").unwrap(),
      "1/3"
    );
    // A non-Assumptions option is accepted and ignored.
    assert_eq!(
      interpret("Integrate[x, {x, 0, 1}, GenerateConditions -> False]")
        .unwrap(),
      "1/2"
    );
  }

  #[test]
  fn definite_integral_reciprocal_square() {
    // ∫_1^2 1/x^2 dx = 1/2
    assert_eq!(interpret("Integrate[1/x^2, {x, 1, 2}]").unwrap(), "1/2");
  }

  #[test]
  fn definite_integral_reciprocal_square_plus_one() {
    // ∫_1^2 (1/x^2 + 1) dx = 3/2
    assert_eq!(interpret("Integrate[1/x^2 + 1, {x, 1, 2}]").unwrap(), "3/2");
  }

  #[test]
  fn definite_integral_user_defined_function() {
    // f[x_] := 1/x^2 + 1; ∫_1^2 f[x] dx = 3/2
    assert_eq!(
      interpret("f[x_] := 1/x^2 + 1; Integrate[f[x], {x, 1, 2}]").unwrap(),
      "3/2"
    );
  }

  #[test]
  fn definite_integral_reciprocal_cube() {
    // ∫_1^2 1/x^3 dx = 3/8
    assert_eq!(interpret("Integrate[1/x^3, {x, 1, 2}]").unwrap(), "3/8");
  }

  #[test]
  fn multi_variable_definite_integral_polynomial() {
    // ∫_0^1 ∫_0^1 x*y dy dx = 1/4
    assert_eq!(
      interpret("Integrate[x*y, {x, 0, 1}, {y, 0, 1}]").unwrap(),
      "1/4"
    );
  }

  #[test]
  fn multi_variable_matches_nested_integrate() {
    // Integrate[f, {x, a, b}, {y, c, d}] == Integrate[Integrate[f, {y, c, d}], {x, a, b}]
    let multi =
      interpret("Integrate[x^2 + y^2, {x, 0, 1}, {y, 0, 1}]").unwrap();
    let nested =
      interpret("Integrate[Integrate[x^2 + y^2, {y, 0, 1}], {x, 0, 1}]")
        .unwrap();
    assert_eq!(multi, nested);
  }

  #[test]
  fn multi_variable_dependent_bounds() {
    // ∫_{-1}^{1} ∫_{-2}^{x} (x^3 Sin[y] + y^2 Cos[x^2]) dy dx
    let multi =
      interpret("Integrate[x^3 Sin[y] + y^2 Cos[x^2], {x, -1, 1}, {y, -2, x}]")
        .unwrap();
    let nested = interpret(
      "Integrate[Integrate[x^3 Sin[y] + y^2 Cos[x^2], {y, -2, x}], {x, -1, 1}]",
    )
    .unwrap();
    assert_eq!(multi, nested);
  }

  #[test]
  fn multi_variable_simple_polynomial() {
    // ∫_0^2 ∫_0^3 x + y dy dx = 15
    assert_eq!(
      interpret("Integrate[x + y, {x, 0, 2}, {y, 0, 3}]").unwrap(),
      "15"
    );
  }

  #[test]
  fn definite_integral_poly_times_exp_horner_form() {
    // Definite integral of x^2*E^x should produce Horner form for the
    // polynomial factor and correct factor ordering (polynomial before E^var).
    assert_eq!(
      interpret("Integrate[x^2 E^x, {x, a, b}]").unwrap(),
      "-((2 + (-2 + a)*a)*E^a) + (2 + (-2 + b)*b)*E^b"
    );
  }

  #[test]
  fn definite_integral_poly_times_exp_x4() {
    assert_eq!(
      interpret("Integrate[x^4 E^x, {x, a, b}]").unwrap(),
      "-((24 + a*(-24 + a*(12 + (-4 + a)*a)))*E^a) + (24 + b*(-24 + b*(12 + (-4 + b)*b)))*E^b"
    );
  }

  #[test]
  fn definite_integral_poly_times_exp_linear() {
    // Linear case: no Horner form needed (degree 1)
    assert_eq!(
      interpret("Integrate[x E^x, {x, a, b}]").unwrap(),
      "-((-1 + a)*E^a) + (-1 + b)*E^b"
    );
  }

  #[test]
  fn factor_ordering_poly_times_const_power() {
    // Polynomial before E^a when variable 'a' < 'E' alphabetically
    assert_eq!(
      interpret("E^a*(2 - 2*a + a^2)").unwrap(),
      "(2 - 2*a + a^2)*E^a"
    );
    // E^x before polynomial when variable 'x' > 'E'
    assert_eq!(
      interpret("E^x*(2 - 2*x + x^2)").unwrap(),
      "E^x*(2 - 2*x + x^2)"
    );
  }

  // ∫ Sqrt[a - x^2] / Sqrt[a + x^2] over an interval. Uses the continuous
  // ArcSin/ArcSinh antiderivative so the closed form is exact. Verified
  // against `wolframscript -code 'InputForm[Integrate[…]]'`.

  #[test]
  fn definite_sqrt_unit_semicircle() {
    // ∫_{-1}^{1} Sqrt[1 - x^2] dx = Pi/2 (area of the unit semicircle).
    assert_eq!(
      interpret("Integrate[Sqrt[1 - x^2], {x, -1, 1}]").unwrap(),
      "Pi/2"
    );
  }

  #[test]
  fn definite_sqrt_unit_quarter_circle() {
    // ∫_0^1 Sqrt[1 - x^2] dx = Pi/4.
    assert_eq!(
      interpret("Integrate[Sqrt[1 - x^2], {x, 0, 1}]").unwrap(),
      "Pi/4"
    );
  }

  #[test]
  fn definite_sqrt_radius_two_semicircle() {
    // ∫_{-2}^{2} Sqrt[4 - x^2] dx = 2*Pi (semicircle of radius 2).
    assert_eq!(
      interpret("Integrate[Sqrt[4 - x^2], {x, -2, 2}]").unwrap(),
      "2*Pi"
    );
  }

  #[test]
  fn definite_sqrt_radius_two_quarter_circle() {
    // ∫_0^2 Sqrt[4 - x^2] dx = Pi (quarter circle of radius 2).
    assert_eq!(
      interpret("Integrate[Sqrt[4 - x^2], {x, 0, 2}]").unwrap(),
      "Pi"
    );
  }

  #[test]
  fn definite_sqrt_radius_three_quarter_circle() {
    // ∫_0^3 Sqrt[9 - x^2] dx = (9*Pi)/4.
    assert_eq!(
      interpret("Integrate[Sqrt[9 - x^2], {x, 0, 3}]").unwrap(),
      "(9*Pi)/4"
    );
  }

  #[test]
  fn definite_sqrt_quadratic_with_linear_term_half_disk() {
    // 3 - 2x - x^2 = 4 - (x + 1)^2, so [-1, 1] covers a half disk of
    // radius 2 shifted to the left, whose area minus the left quarter is Pi.
    assert_eq!(
      interpret("Integrate[Sqrt[3 - 2x - x^2], {x, -1, 1}]").unwrap(),
      "Pi"
    );
  }

  #[test]
  fn definite_sqrt_quadratic_with_linear_term_hyperbolic() {
    // x^2 + 2x + 2 = (x + 1)^2 + 1; the exact form must agree with the
    // numeric integral 1.8100921403928758.
    assert_eq!(
      interpret("N[Integrate[Sqrt[x^2 + 2x + 2], {x, 0, 1}]]").unwrap(),
      "1.810092140392876"
    );
  }

  #[test]
  fn definite_sqrt_quadratic_with_linear_term_real_coefficients() {
    assert_eq!(
      interpret(
        "Chop[Integrate[Sqrt[6.5 - 0.18*h + 0.002*h^2], {h, 0, 40}] - 78.81253032630696]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn definite_sqrt_partial_interval() {
    // ∫_{-1/2}^{1/2} Sqrt[1 - x^2] dx = Sqrt[3]/4 + Pi/6.
    assert_eq!(
      interpret("Integrate[Sqrt[1 - x^2], {x, -1/2, 1/2}]").unwrap(),
      "Sqrt[3]/4 + Pi/6"
    );
  }

  #[test]
  fn definite_sqrt_non_monic_half_ellipse() {
    // Non-monic radicand: ∫_{-1/2}^{1/2} Sqrt[1 - 4 x^2] dx = Pi/4
    // (substitution u = 2x maps it to a unit quarter circle).
    assert_eq!(
      interpret("Integrate[Sqrt[1 - 4*x^2], {x, -1/2, 1/2}]").unwrap(),
      "Pi/4"
    );
  }

  #[test]
  fn definite_sqrt_out_of_domain_splits_at_the_branch_point() {
    // The radicand 1 - x^2 is negative for |x| > 1, so over [0, 2] the
    // integrand turns imaginary past 1. The range is split there and each
    // side uses its own one-sided limit. The value is wolframscript's
    // ((2*I)*Sqrt[3] + ArcSin[2])/2, in another form (conformance_gaps.md).
    assert_eq!(
      interpret("Integrate[Sqrt[1 - x^2], {x, 0, 2}]").unwrap(),
      "I*Sqrt[3] + (Pi - I*ArcTanh[2/Sqrt[3]])/2"
    );
    assert_eq!(
      interpret(
        "Chop[N[Integrate[Sqrt[1 - x^2], {x, 0, 2}] - \
         ((2*I)*Sqrt[3] + ArcSin[2])/2]]"
      )
      .unwrap(),
      "0"
    );
  }
}

/// Gaps left after the singular-point check of #3462 (see also
/// `integrate_interior_singularity`).
mod definite_integral_singular_points {
  use super::*;

  #[test]
  fn idiv_lays_out_its_arguments_in_2d() {
    // As wolframscript prints them: the exponent above the line.
    clear_state();
    let result = interpret_with_stdout("Integrate[1/x^2, {x, -1, 2}]").unwrap();
    assert_eq!(result.result, "Integrate[x^(-2), {x, -1, 2}]");
    assert_eq!(
      result.warnings,
      vec![
        "                              -2\n\
         Integrate::idiv: Integral of x   does not converge on {-1, 2}."
          .to_string()
      ]
    );
  }

  #[test]
  fn pole_at_a_bound_diverges() {
    for code in [
      "Integrate[1/x^2, {x, 0, 1}]",
      "Integrate[1/(x^2 - 1), {x, 0, 1}]",
    ] {
      clear_state();
      let result = interpret_with_stdout(code).unwrap();
      assert!(result.result.starts_with("Integrate["), "{code}");
      assert!(
        result
          .warnings
          .iter()
          .any(|w| w.contains("Integrate::idiv: Integral of")),
        "{code}: {:?}",
        result.warnings
      );
    }
  }

  #[test]
  fn branch_cut_step_of_arccoth_is_taken_out() {
    // ∫ Sec[x] dx = ArcCoth[Sin[x]] steps by -I Pi at 0, inside the range
    // and at its lower end (where ArcCoth[0] = I Pi/2 is not the value
    // from above). wolframscript prints 2*ArcTanh[Sin[1]] and
    // ArcTanh[Sin[1]] (conformance_gaps.md); the values agree.
    assert_eq!(
      interpret("Integrate[Sec[x], {x, -1, 1}]").unwrap(),
      "I*Pi + 2*ArcCoth[Sin[1]]"
    );
    assert_eq!(
      interpret("Chop[N[Integrate[Sec[x], {x, -1, 1}] - 2*ArcTanh[Sin[1]]]]")
        .unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Chop[N[Integrate[Sec[x], {x, 0, 1}] - ArcTanh[Sin[1]]]]")
        .unwrap(),
      "0"
    );
  }

  #[test]
  fn sum_antiderivative_at_a_singular_bound() {
    // F = x (2 - 2 Log[x] + Log[x]^2) is Indeterminate at 0; its limit is 0.
    assert_eq!(interpret("Integrate[Log[x]^2, {x, 0, 1}]").unwrap(), "2");
  }
}

mod integrate_split_power_derivative {
  use super::*;

  // ∫ u' f1^a f2^a dx with u = f1 f2 keeps the powers apart.
  #[test]
  fn shared_fractional_exponent() {
    assert_eq!(
      interpret("Integrate[x (x - 1)^(1/8) (x + 1)^(1/8), x]").unwrap(),
      "(4*(-1 + x)^(9/8)*(1 + x)^(9/8))/9"
    );
    assert_eq!(
      interpret("Integrate[(2 x + 1) x^(1/3) (x + 1)^(1/3), x]").unwrap(),
      "(3*x^(4/3)*(1 + x)^(4/3))/4"
    );
  }

  #[test]
  fn linear_ode_with_split_integrating_factor() {
    assert_eq!(
      interpret(
        "DSolve[z[x]/(2 (x - 1)) + z[x]/(2 (x + 1)) + 4 z'[x] == x, z[x], x]"
      )
      .unwrap(),
      "{{z[x] -> ((-1 + x)*(1 + x))/9 + C[1]/((-1 + x)^(1/8)*(1 + x)^(1/8))}}"
    );
  }
}

mod integrate_reciprocal_powers {
  use super::*;

  #[test]
  fn integrate_one_over_x_squared() {
    // ∫ 1/x^2 dx = -x^(-1)
    assert_eq!(interpret("Integrate[1/x^2, x]").unwrap(), "-x^(-1)");
  }

  #[test]
  fn integrate_one_over_x_cubed() {
    // ∫ 1/x^3 dx = -x^(-2)/2
    assert_eq!(interpret("Integrate[1/x^3, x]").unwrap(), "-1/2*1/x^2");
  }

  #[test]
  fn integrate_one_over_x_fourth() {
    // ∫ 1/x^4 dx = -x^(-3)/3
    assert_eq!(interpret("Integrate[1/x^4, x]").unwrap(), "-1/3*1/x^3");
  }

  #[test]
  fn integrate_const_over_x_squared() {
    // ∫ 3/x^2 dx = -3*x^(-1) = -3/x
    assert_eq!(interpret("Integrate[3/x^2, x]").unwrap(), "-3/x");
  }

  #[test]
  fn integrate_reciprocal_plus_polynomial() {
    // ∫ (1/x^2 + 1) dx = -x^(-1) + x
    let result = interpret("Integrate[1/x^2 + 1, x]").unwrap();
    assert!(
      result == "-x^(-1) + x" || result == "x - x^(-1)",
      "Got: {result}"
    );
  }
}

mod differentiate_arctan2 {
  use super::*;

  // Two-argument arctangent: d/dx ArcTan[u, v] = u v'/(u^2+v^2) - v u'/(u^2+v^2).
  #[test]
  fn d_arctan2_first_arg() {
    assert_eq!(interpret("D[ArcTan[x, y], x]").unwrap(), "-(y/(x^2 + y^2))");
  }

  #[test]
  fn d_arctan2_second_arg() {
    assert_eq!(interpret("D[ArcTan[x, y], y]").unwrap(), "x/(x^2 + y^2)");
  }

  #[test]
  fn d_arctan2_unrelated_var() {
    assert_eq!(interpret("D[ArcTan[x, y], z]").unwrap(), "0");
  }

  #[test]
  fn d_arctan2_scaled_first() {
    assert_eq!(
      interpret("D[ArcTan[2 x, y], x]").unwrap(),
      "(-2*y)/(4*x^2 + y^2)"
    );
  }

  #[test]
  fn d_arctan2_squared_args() {
    assert_eq!(
      interpret("D[ArcTan[x^2, y^2], y]").unwrap(),
      "(2*x^2*y)/(x^4 + y^4)"
    );
  }

  #[test]
  fn d_arctan2_const_first() {
    assert_eq!(interpret("D[ArcTan[a, t], t]").unwrap(), "a/(a^2 + t^2)");
  }

  #[test]
  fn d_arctan2_literal_const_first() {
    assert_eq!(interpret("D[ArcTan[1, y], y]").unwrap(), "(1 + y^2)^(-1)");
  }

  // Both arguments depend on the variable (unit-circle parametrization): the
  // chain rule keeps the sum of partials, matching Wolfram's unsimplified form.
  #[test]
  fn d_arctan2_unit_circle() {
    assert_eq!(
      interpret("D[ArcTan[Cos[t], Sin[t]], t]").unwrap(),
      "Cos[t]^2/(Cos[t]^2 + Sin[t]^2) + Sin[t]^2/(Cos[t]^2 + Sin[t]^2)"
    );
  }

  #[test]
  fn d_arctan2_equal_args_cancels() {
    assert_eq!(interpret("D[ArcTan[x, x], x]").unwrap(), "0");
  }

  #[test]
  fn d_arctan2_second_derivative() {
    assert_eq!(
      interpret("D[ArcTan[x, y], {x, 2}]").unwrap(),
      "(2*x*y)/(x^2 + y^2)^2"
    );
  }

  #[test]
  fn d_arctan2_product_rule() {
    assert_eq!(
      interpret("D[x ArcTan[x, y], x]").unwrap(),
      "-((x*y)/(x^2 + y^2)) + ArcTan[x, y]"
    );
  }

  // Single-argument ArcTan derivative is unchanged.
  #[test]
  fn d_arctan_single_arg_unchanged() {
    assert_eq!(interpret("D[ArcTan[x], x]").unwrap(), "(1 + x^2)^(-1)");
  }
}

mod differentiate_plus_times {
  use super::*;

  #[test]
  fn d_x_plus_one() {
    assert_eq!(interpret("D[x + 1, x]").unwrap(), "1");
  }

  // The term derivatives of a sum are collected together.
  #[test]
  fn d_sum_collects_term_derivatives() {
    assert_eq!(
      interpret("D[x^3/3 + Sin[x] + x Cos[x], x]").unwrap(),
      "x^2 + 2*Cos[x] - x*Sin[x]"
    );
  }

  // Summing the term derivatives pairwise re-collected the growing partial
  // sum each time: quadratic, ~2 s here and minutes for FindMinimum's
  // gradient of an option-pricing formula (Demonstration
  // ACanonicalOptimalStoppingProblemForAmericanOptions).
  #[test]
  fn d_of_a_long_sum_is_linear() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "e = Sum[Exp[k x] Erfc[x + k], {k, 400}]; d = D[e, x]; \
         {Length[d], d === Sum[D[Exp[k x] Erfc[x + k], x], {k, 400}]}"
      )
      .unwrap(),
      "{800, True}"
    );
    assert!(start.elapsed().as_secs() < 5, "took {:?}", start.elapsed());
  }

  // The quotient-rule sum orders the squared-denominator term first
  // (shared denominator base, ascending exponent), and D does NOT
  // canonicalize the quotient signs — both wolframscript-verified
  // (found by the differential fuzzer).
  #[test]
  fn d_rational_quotient_term_order_and_sign() {
    assert_eq!(
      interpret("D[(4 - x - 5 x^2)/(3 - 2 x - x^2 - 2 x^3), x]").unwrap(),
      "-(((-2 - 2*x - 6*x^2)*(4 - x - 5*x^2))/(3 - 2*x - x^2 - 2*x^3)^2) + \
       (-1 - 10*x)/(3 - 2*x - x^2 - 2*x^3)"
    );
    assert_eq!(interpret("D[ArcCoth[x^2], x]").unwrap(), "(2*x)/(1 - x^4)");
  }

  // Shared sum-denominator terms whose single-sum numerators contain the
  // base variable compare by NUMERATOR polynomial order, not by exponent:
  // the u'/v term of the quotient rule leads when its numerator's top
  // monomial is smaller. A bare power (numerator-less) term instead
  // orders by ascending exponent against a product term. All
  // wolframscript-verified (differential fuzzer, seed 1783515124284605000).
  #[test]
  fn d_quotient_rule_numerator_term_order() {
    assert_eq!(
      interpret("D[(5 + 2 x + 2 x^2 - 5 x^3)/(3 + x), x]").unwrap(),
      "(2 + 4*x - 15*x^2)/(3 + x) - (5 + 2*x + 2*x^2 - 5*x^3)/(3 + x)^2"
    );
    assert_eq!(
      interpret("D[x/(1 + x), x]").unwrap(),
      "-(x/(1 + x)^2) + (1 + x)^(-1)"
    );
  }

  // A numeric-only term against a sharing product follows the
  // numerator-vs-base rule: the numeric side leads when the sharing
  // numerator sorts above the base ((1+4x) > (5-4x) by top-coefficient
  // order), ascending exponent otherwise. And D's keep-sign Cancel must
  // not re-factor an uncancellable quotient (2/(1-2x)^2 stays, while
  // Cancel itself canonicalizes to 2/(-1+2x)^2). All wolframscript-
  // verified (differential fuzzer, seed 1783515124284605000 re-run).
  #[test]
  fn d_quotient_negative_leading_base() {
    assert_eq!(
      interpret("D[(1 + 4 x)/(5 - 4 x), x]").unwrap(),
      "4/(5 - 4*x) + (4*(1 + 4*x))/(5 - 4*x)^2"
    );
    assert_eq!(interpret("D[1/(1 - 2 x), x]").unwrap(), "2/(1 - 2*x)^2");
    assert_eq!(interpret("Cancel[2/(1-2 x)^2]").unwrap(), "2/(-1 + 2*x)^2");
    assert_eq!(
      interpret("Plus[Power[Plus[5, Times[-4, x]], -1], Times[Plus[1, Times[4, x]], Power[Plus[5, Times[-4, x]], -2]]]").unwrap(),
      "(5 - 4*x)^(-1) + (1 + 4*x)/(5 - 4*x)^2"
    );
    assert_eq!(
      interpret("Plus[Times[4, Power[Plus[3, x], -1]], Times[Plus[2, x], Power[Plus[3, x], -2]]]").unwrap(),
      "(2 + x)/(3 + x)^2 + 4/(3 + x)"
    );
    assert_eq!(
      interpret("Plus[Power[Plus[1, Times[-2, x]], -1], Times[x, Power[Plus[1, Times[-2, x]], -2]]]").unwrap(),
      "(1 - 2*x)^(-1) + x/(1 - 2*x)^2"
    );
  }

  // Direct Plus canonicalization probes for the shared-denominator rules
  // (both input orders give the same canonical form in wolframscript).
  #[test]
  fn shared_denominator_plus_term_order() {
    // Sharing numerators: numerator polynomial order decides.
    assert_eq!(
      interpret("Plus[Times[Plus[2, x], Power[Plus[3, x], -1]], Times[Plus[5, x], Power[Plus[3, x], -2]]]").unwrap(),
      "(2 + x)/(3 + x) + (5 + x)/(3 + x)^2"
    );
    assert_eq!(
      interpret("Plus[Times[Plus[5, x], Power[Plus[3, x], -1]], Times[Plus[2, x], Power[Plus[3, x], -2]]]").unwrap(),
      "(2 + x)/(3 + x)^2 + (5 + x)/(3 + x)"
    );
    // Equal monomials tie-break by ascending coefficient.
    assert_eq!(
      interpret("Plus[Times[Plus[2, Times[4, x]], Power[Plus[3, x], -1]], Times[Plus[5, Times[2, x]], Power[Plus[3, x], -2]]]").unwrap(),
      "(5 + 2*x)/(3 + x)^2 + (2 + 4*x)/(3 + x)"
    );
    // Sharing beats non-sharing regardless of exponent.
    assert_eq!(
      interpret("Plus[Times[Plus[2, x], Power[Plus[3, x], -1]], Times[Plus[5, y], Power[Plus[3, x], -2]]]").unwrap(),
      "(2 + x)/(3 + x) + (5 + y)/(3 + x)^2"
    );
    assert_eq!(
      interpret("Plus[Times[Plus[a, b], Power[Plus[1, x], -1]], Times[x, Power[Plus[1, x], -2]]]").unwrap(),
      "x/(1 + x)^2 + (a + b)/(1 + x)"
    );
    // Neither shares: ascending exponent.
    assert_eq!(
      interpret("Plus[Times[Plus[a, b], Power[Plus[1, x], -1]], Times[Plus[c, d], Power[Plus[1, x], -2]]]").unwrap(),
      "(c + d)/(1 + x)^2 + (a + b)/(1 + x)"
    );
    // Cross-shape (bare power vs product): ascending exponent, both
    // directions.
    assert_eq!(
      interpret(
        "Plus[Power[Plus[3, x], -1], Times[Plus[2, x], Power[Plus[3, x], -2]]]"
      )
      .unwrap(),
      "(2 + x)/(3 + x)^2 + (3 + x)^(-1)"
    );
    assert_eq!(
      interpret(
        "Plus[Power[Plus[3, x], -2], Times[Plus[2, x], Power[Plus[3, x], -1]]]"
      )
      .unwrap(),
      "(3 + x)^(-2) + (2 + x)/(3 + x)"
    );
  }

  #[test]
  fn high_order_derivative_of_x_x_does_not_panic() {
    // Previously D[x^x, {x, 10}] aborted with a "comparison function does
    // not correctly implement a total order" panic during Plus sorting.
    // Now it produces a (long) symbolic result without panicking.
    let result = interpret("D[x^x, {x, 10}]").unwrap();
    // Result is a non-empty symbolic expression containing the variable.
    assert!(
      result.contains('x') && !result.is_empty(),
      "expected non-trivial derivative, got {} chars",
      result.len()
    );
  }

  #[test]
  fn high_order_derivative_of_x_x_order_8() {
    let result = interpret("D[x^x, {x, 8}]").unwrap();
    assert!(result.contains('x'));
  }

  #[test]
  fn d_x_squared_plus_x() {
    assert_eq!(interpret("D[x^2 + x, x]").unwrap(), "1 + 2*x");
  }

  #[test]
  fn d_log_one_plus_t() {
    assert_eq!(interpret("D[Log[1 + t], t]").unwrap(), "(1 + t)^(-1)");
  }

  #[test]
  fn d_x_to_the_x() {
    // Logarithmic differentiation: d/dx[x^x] = x^x*(1 + Log[x])
    assert_eq!(interpret("D[x^x, x]").unwrap(), "x^x*(1 + Log[x])");
  }

  #[test]
  fn d_general_power_f_to_g() {
    // d/dx[x^(2*x)] where both base and exponent depend on x
    assert_eq!(
      interpret("D[x^(2*x), x]").unwrap(),
      "x^(2*x)*(2 + 2*Log[x])"
    );
  }

  // Regression: D builds the Cos derivative as a UnaryOp minus (-Sin[t]).
  // Raising that to an integer power must distribute the sign correctly:
  // (-Sin[t])^2 = Sin[t]^2, not -Sin[t]^2.
  #[test]
  fn power_of_cos_derivative_signs_correctly() {
    assert_eq!(interpret("D[Cos[t], t]^2").unwrap(), "Sin[t]^2");
    assert_eq!(interpret("D[Cos[t], t]^3").unwrap(), "-Sin[t]^3");
    assert_eq!(interpret("Power[D[Cos[t], t], 4]").unwrap(), "Sin[t]^4");
    // The Pythagorean speed of a unit circle: Cos^2 + Sin^2 (then 1).
    assert_eq!(
      interpret("D[Cos[x], x]^2 + D[Sin[x], x]^2").unwrap(),
      "Cos[x]^2 + Sin[x]^2"
    );
  }

  #[test]
  fn d_times_three_factors() {
    // D[4*(3 + 2*x)*x, x] should work with 3-factor Times
    assert_eq!(
      interpret("D[4*(3 + 2*x)*x, x]").unwrap(),
      "8*x + 4*(3 + 2*x)"
    );
  }

  #[test]
  fn d_gradient_form() {
    // D[expr, {{x, y}}] — gradient form differentiates wrt each variable.
    // Matches wolframscript.
    assert_eq!(
      interpret("D[x^3 * Cos[y], {{x, y}}]").unwrap(),
      "{3*x^2*Cos[y], -(x^3*Sin[y])}"
    );
  }

  // D[expr, var] requires var to be a symbol. A compound term like `2x`
  // (Times with a numeric coefficient) is not a valid variable — Wolfram
  // emits `D::ivar` and returns the call unevaluated.
  #[test]
  fn derivative_wrt_numeric_times_is_unevaluated() {
    assert_eq!(interpret("D[2x, 2x]").unwrap(), "D[2*x, 2*x]");
  }

  // A bare number in the variable slot is not a valid variable: emit D::ivar
  // and stay unevaluated, rather than treating the number as an absent
  // variable and returning 0.
  #[test]
  fn derivative_wrt_number_emits_ivar() {
    for (input, call, bad) in [
      ("D[x^2, 3]", "D[x^2, 3]", "3"),
      ("D[x^2 + y, 2]", "D[x^2 + y, 2]", "2"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call, "for {input}");
      let expected = format!("D::ivar: {bad} is not a valid variable.");
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?} for {input}, got {msgs:?}"
      );
    }
  }

  // A sum or a product of symbols is likewise not a valid variable — the old
  // behavior returned 0 (sum) or 1 (self-equal product).
  #[test]
  fn derivative_wrt_compound_emits_ivar() {
    clear_state();
    assert_eq!(interpret("D[x^2, x + 1]").unwrap(), "D[x^2, 1 + x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.contains("D::ivar: 1 + x is not a valid variable.")),
      "expected D::ivar for 1 + x, got {msgs:?}"
    );

    clear_state();
    assert_eq!(interpret("D[a b, a b]").unwrap(), "D[a*b, a*b]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.contains("D::ivar: a b is not a valid variable.")),
      "expected D::ivar for a b, got {msgs:?}"
    );
  }

  // A power or fraction variable also stays unevaluated (the message renders
  // the 2D form in wolframscript, so only the result is asserted here).
  #[test]
  fn derivative_wrt_power_or_fraction_unevaluated() {
    assert_eq!(interpret("D[y, x^2]").unwrap(), "D[y, x^2]");
    assert_eq!(interpret("D[y, x/2]").unwrap(), "D[y, x/2]");
  }

  // A symbol-headed variable (an indexed symbol or a function application)
  // remains valid and is unaffected.
  #[test]
  fn derivative_wrt_symbol_headed_var_unaffected() {
    assert_eq!(interpret("D[f[x[i]], x[k]]").unwrap(), "0");
    assert_eq!(interpret("D[y, Sin[x]]").unwrap(), "0");
  }

  // Regression: differentiating with respect to a non-symbol target like
  // `x[k]` used to go through a separate, partial rule set (only Plus and
  // Times) that silently fell to "treat as constant → 0" for anything else
  // — a power, a quotient, a unary minus, or a call to Log/Exp/Sqrt/...
  // wrapped around the target. `D[(a*x[k])^2, x[k]]` was `0` instead of
  // `2 a^2 x[k]`. Fixed by routing through the same fresh-symbol
  // substitution the `Slot[k]` case already uses, so the ordinary
  // `differentiate` (which has every rule) does the work.
  #[test]
  fn derivative_wrt_indexed_var_power_rule() {
    // The result is in canonical order: `x[k]` sorts after `a^2`.
    assert_eq!(interpret("D[(a*x[k])^2, x[k]]").unwrap(), "2*a^2*x[k]");
    assert_eq!(interpret("D[(a*#)^2, #]").unwrap(), "2*a^2*#1");
    assert_eq!(interpret("D[(a*#)^2, {#, 1}]").unwrap(), "2*a^2*#1");
  }

  #[test]
  fn derivative_wrt_indexed_var_minus_and_divide() {
    assert_eq!(
      interpret("D[x[k]^3 - 2*x[k], x[k]]").unwrap(),
      "-2 + 3*x[k]^2"
    );
    assert_eq!(interpret("D[1/x[k], x[k]]").unwrap(), "-x[k]^(-2)");
  }

  #[test]
  fn derivative_wrt_indexed_var_transcendental_chain_rule() {
    assert_eq!(
      interpret("D[Log[x[k]], x[k]]").unwrap(),
      interpret("D[Log[q], q] /. q -> x[k]").unwrap()
    );
    assert_eq!(
      interpret("D[Exp[x[k]], x[k]]").unwrap(),
      interpret("D[Exp[q], q] /. q -> x[k]").unwrap()
    );
  }

  #[test]
  fn derivative_wrt_indexed_var_higher_order() {
    assert_eq!(interpret("D[x[k]^3, {x[k], 2}]").unwrap(), "6*x[k]");
  }
}

mod differentiate_if {
  use super::*;

  // D[If[c, a, b], x] differentiates the branches and keeps the condition.
  // Regression: this used to emit Derivative[…][If] terms that later made
  // FindRoot fail with D::ivar.
  #[test]
  fn branches() {
    assert_eq!(
      interpret("D[If[x < 1, x^2, x^3], x]").unwrap(),
      "If[x < 1, 2*x, 3*x^2]"
    );
  }

  #[test]
  fn two_argument_form() {
    assert_eq!(interpret("D[If[x < 1, x^2], x]").unwrap(), "If[x < 1, 2*x]");
  }

  // An If free of the variable is a constant (wolframscript: 0), while one
  // whose condition alone mentions it keeps its zero branches.
  #[test]
  fn constant_if() {
    assert_eq!(interpret("D[If[t <= 100, 10, 12], u]").unwrap(), "0");
    assert_eq!(
      interpret("D[If[x <= 100, 10, 12], x]").unwrap(),
      "If[x <= 100, 0, 0]"
    );
    assert_eq!(
      interpret("D[If[t <= 100, x, x], x]").unwrap(),
      "If[t <= 100, 1, 1]"
    );
  }

  #[test]
  fn delayed_derivative_then_find_root() {
    assert_eq!(
      interpret(
        "dy[t_] = D[If[t <= 0, 0, t^2 - 4], t]; Round[t /. FindRoot[dy[t] == 1, {t, 3}], 0.1]"
      )
      .unwrap(),
      "0.5"
    );
  }
}

// The regularized incomplete gamma and beta functions differentiate in
// their integration limits; they used to stay Derivative[0, 0, 1][…] forms,
// which a PDF built from a CDF (D[CDF[GammaDistribution[…]]]) then fed to
// NIntegrate as a non-numerical integrand.
mod differentiate_regularized_incomplete_functions {
  use super::*;

  #[test]
  fn limits() {
    for (input, expected) in [
      (
        "D[GammaRegularized[a, 0, z], z]",
        "z^(-1 + a)/(E^z*Gamma[a])",
      ),
      (
        "D[GammaRegularized[a, z], z]",
        "-(z^(-1 + a)/(E^z*Gamma[a]))",
      ),
      ("D[GammaRegularized[2, 0, x/5], x]", "x/(25*E^(x/5))"),
      (
        "D[BetaRegularized[z, a, b], z]",
        "((1 - z)^(-1 + b)*z^(-1 + a))/Beta[a, b]",
      ),
      (
        "D[BetaRegularized[z0, z1, a, b], z1]",
        "((1 - z1)^(-1 + b)*z1^(-1 + a))/Beta[a, b]",
      ),
      ("D[BetaRegularized[x^2, 2, 3], x]", "24*x^3*(1 - x^2)^2"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}

mod differentiate_piecewise {
  use super::*;

  // D[Max[…]] and D[Min[…]] differentiate the piecewise form, as
  // wolframscript does; they used to leave Derivative[1, 0][Max][…] terms.
  #[test]
  fn max_and_min() {
    for (input, expected) in [
      (
        "D[Max[x, 1 - x], x]",
        "Piecewise[{{-1, x < 1/2}, {1, x > 1/2}}, Indeterminate]",
      ),
      (
        "D[Max[x, x^2], x]",
        "Piecewise[{{2*x, x < 0}, {1, Inequality[0, Less, x, Less, 1]}, \
         {2*x, x > 1}}, Indeterminate]",
      ),
      ("D[Max[a, x], x]", "Piecewise[{{0, a - x >= 0}}, 1]"),
      (
        "D[Min[x, 2 - x, x/3], x]",
        "Piecewise[{{1, x < 0}, {1/3, Inequality[0, Less, x, Less, 3/2]}, \
         {-1, x > 3/2}}, Indeterminate]",
      ),
      (
        "D[Max[(10 - q)/2, (18 - q)/5, (28 - q)/7], q]",
        "Piecewise[{{-1/2, q < 14/5}, {-1/7, q > 14/5}}, Indeterminate]",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // D[Piecewise[...]] differentiates each piece value, keeps the condition, and
  // sets the default to Indeterminate (the derivative is undefined at the piece
  // boundaries). Regression: this used to emit a Derivative[1, 0][Piecewise]
  // mess from the generic chain rule.
  #[test]
  fn multi_piece_covering() {
    assert_eq!(
      interpret("D[Piecewise[{{x^2, x < 0}, {x, x > 0}}], x]").unwrap(),
      "Piecewise[{{2*x, x < 0}, {1, x > 0}}, Indeterminate]"
    );
  }

  #[test]
  fn explicit_default_ignored() {
    assert_eq!(
      interpret("D[Piecewise[{{x^2, x < 0}, {Sin[x], x > 0}}, x^3], x]")
        .unwrap(),
      "Piecewise[{{2*x, x < 0}, {Cos[x], x > 0}}, Indeterminate]"
    );
  }

  #[test]
  fn symbolic_coefficients() {
    assert_eq!(
      interpret("D[Piecewise[{{a x^2, x < 0}, {b x, x > 0}}], x]").unwrap(),
      "Piecewise[{{2*a*x, x < 0}, {b, x > 0}}, Indeterminate]"
    );
  }

  // Inclusive boundaries (<=, >=) tighten to strict (<, >) since the boundary
  // point falls to the Indeterminate default.
  #[test]
  fn inclusive_boundary_tightened() {
    assert_eq!(
      interpret("D[Piecewise[{{Cos[x], x < 0}, {x^3, x >= 0}}], x]").unwrap(),
      "Piecewise[{{-Sin[x], x < 0}, {3*x^2, x > 0}}, Indeterminate]"
    );
    assert_eq!(
      interpret("D[Piecewise[{{x^2, x <= 0}, {x, x > 0}}], x]").unwrap(),
      "Piecewise[{{2*x, x < 0}, {1, x > 0}}, Indeterminate]"
    );
  }

  // PiecewiseExpand makes the conditions disjoint, takes 0 or else the
  // greatest value as the default and sorts the other pieces by value.
  #[test]
  fn piecewise_expand_canonical_form() {
    assert_eq!(
      interpret(
        "PiecewiseExpand[Piecewise[{{2 x, y < 1}, {3 x^2, y > 3}}, 3]]"
      )
      .unwrap(),
      "Piecewise[{{3, Inequality[1, LessEqual, y, LessEqual, 3]}, {2*x, y < 1}}, 3*x^2]"
    );
    assert_eq!(
      interpret("PiecewiseExpand[Piecewise[{{x^2, a < 1}, {x, b < 1}}, 1]]")
        .unwrap(),
      "Piecewise[{{1, a >= 1 && b >= 1}, {x, a >= 1 && b < 1}}, x^2]"
    );
    assert_eq!(
      interpret("PiecewiseExpand[Piecewise[{{x, x > 0}}, -x]]").unwrap(),
      "Piecewise[{{-x, x <= 0}}, x]"
    );
    assert_eq!(
      interpret("PiecewiseExpand[Piecewise[{{x, a < 1}, {x^2, b < 1}}, 0]]")
        .unwrap(),
      "Piecewise[{{x, a < 1}, {x^2, a >= 1 && b < 1}}, 0]"
    );
  }

  // Conditions independent of the differentiation variable have no boundary
  // points, so the default is differentiated too.
  #[test]
  fn conditions_free_of_variable() {
    assert_eq!(
      interpret("D[Piecewise[{{x^2, y < 1}}, 3 x], x]").unwrap(),
      "Piecewise[{{3, y >= 1}}, 2*x]"
    );
    assert_eq!(
      interpret("D[Piecewise[{{x^2, y < 1}, {x^3, y < 2}}, 3 x], x]").unwrap(),
      "Piecewise[{{3, y >= 2}, {2*x, y < 1}}, 3*x^2]"
    );
    assert_eq!(
      interpret("D[Piecewise[{{a x, y < 1}}], x]").unwrap(),
      "Piecewise[{{a, y < 1}}, 0]"
    );
  }

  #[test]
  fn second_derivative() {
    assert_eq!(
      interpret("D[Piecewise[{{x^2, x < 0}, {x, x > 0}}], {x, 2}]").unwrap(),
      "Piecewise[{{2, x < 0}, {0, x > 0}}, Indeterminate]"
    );
  }
}

mod differentiate_equations {
  use super::*;

  // D threads over both sides of an equation: D[lhs == rhs, x] is
  // D[lhs, x] == D[rhs, x].
  #[test]
  fn threads_over_equal() {
    assert_eq!(interpret("D[x^2 == 3 x, x]").unwrap(), "2*x == 3");
    assert_eq!(
      interpret("D[f[u] == g[u]^2, u]").unwrap(),
      "Derivative[1][f][u] == 2*g[u]*Derivative[1][g][u]"
    );
    assert_eq!(
      interpret("D[y[u] == 2 u, {u, 2}]").unwrap(),
      "Derivative[2][y][u] == 0"
    );
  }
}

mod differentiate_nonconstants {
  use super::*;

  // A trailing `NonConstants -> {…}` option must not be consumed as an extra
  // differentiation variable. When the option's variables do not occur in the
  // expression the derivative is the plain one.
  #[test]
  fn option_not_treated_as_variable() {
    assert_eq!(interpret("D[x^2, x, NonConstants -> {a}]").unwrap(), "2*x");
    assert_eq!(
      interpret("D[x^3, x, NonConstants -> {a, b}]").unwrap(),
      "3*x^2"
    );
    assert_eq!(
      interpret("D[Sin[x], x, NonConstants -> {a}]").unwrap(),
      "Cos[x]"
    );
    // The {var, n} spec still works alongside the option.
    assert_eq!(
      interpret("D[x^2, {x, 2}, NonConstants -> {a}]").unwrap(),
      "2"
    );
    // Another symbol in the expression is still treated as constant.
    assert_eq!(
      interpret("D[x^2 y, x, NonConstants -> {a}]").unwrap(),
      "2*x*y"
    );
  }

  // NonConstants is D's only option; any other option is unknown, so the call
  // is left unevaluated (wolframscript emits D::optx).
  #[test]
  fn unknown_option_stays_unevaluated() {
    assert_eq!(
      interpret("D[x^2, x, Assumptions -> x > 0]").unwrap(),
      "D[x^2, x, Assumptions -> x > 0]"
    );
  }

  // When a NonConstants variable actually occurs, the derivative carries
  // symbolic `D[a, x, NonConstants -> {…}]` terms via the product rule.
  #[test]
  fn nonconstant_variable_present_carries_derivative() {
    assert_eq!(
      interpret("D[a x^2, x, NonConstants -> {a}]").unwrap(),
      "2*a*x + x^2*D[a, x, NonConstants -> {a}]"
    );
    // The bare NonConstants symbol differentiates to its carried derivative.
    assert_eq!(
      interpret("D[a, x, NonConstants -> {a}]").unwrap(),
      "D[a, x, NonConstants -> {a}]"
    );
  }
}

mod derivative_prime_notation {
  use super::*;

  // A head that depends on the variable contributes the derivative of the
  // head applied to the same arguments.
  #[test]
  fn curried_head_depending_on_variable() {
    assert_eq!(
      interpret(
        "{D[f[a][x], a], D[f[a, b][x], a], D[f[a^2][x], a], \
          D[f[a][b][c], a], D[f[a][x], {a, 2}], D[(a f)[x], a]}"
      )
      .unwrap(),
      "{Derivative[1][f][a][x], Derivative[1, 0][f][a, b][x], \
       (2*a*Derivative[1][f][a^2])[x], Derivative[1][f][a][b][c], \
       Derivative[2][f][a][x], f[x]}"
    );
    assert_eq!(
      interpret("D[f[a][a], a]").unwrap(),
      "Derivative[1][f[a]][a] + Derivative[1][f][a][a]"
    );
    assert_eq!(
      interpret("D[f[a][g[a]], a]").unwrap(),
      "Derivative[1][g][a]*Derivative[1][f[a]][g[a]] + \
       Derivative[1][f][a][g[a]]"
    );
  }

  // Applying an applied derivative is a new call, not more arguments.
  #[test]
  fn applied_derivative_applied_again() {
    assert_eq!(
      interpret(
        "{Derivative[1][f][a][x], f'[a][x], Derivative[2][f][a][x][y]}"
      )
      .unwrap(),
      "{Derivative[1][f][a][x], Derivative[1][f][a][x], \
       Derivative[2][f][a][x][y]}"
    );
    assert_eq!(
      interpret("Derivative[1][f][a][x] /. a -> 1.5").unwrap(),
      "Derivative[1][f][1.5][x]"
    );
  }

  // A `_?NumericQ` function has no symbolic derivative; at an inexact
  // point (or under N) it is differentiated numerically.
  #[test]
  fn numeric_derivative_of_a_numeric_only_function() {
    assert_eq!(
      interpret(
        "q[x_?NumericQ] := x^3; \
         {Round[10^10 Derivative[1][q][2.]], Round[10^8 N[q''[2]]], \
          q'[2], Round[10^8 y /. FindRoot[q'[y] == 12, {y, 1}]]}"
      )
      .unwrap(),
      "{120000000000, 1200000000, Derivative[1][q][2], 200000000}"
    );
  }

  // `Derivative[n][f]` differentiates what `f[x]` evaluates to, so a body
  // like `InterpolatingPolynomial[data, x]` is computed before it is
  // differentiated, and `f'` of a user function is a pure function.
  #[test]
  fn derivative_of_a_user_function_differentiates_its_value() {
    assert_eq!(
      interpret(
        "f[x_] := InterpolatingPolynomial[{{-1., 1.}, {1., 1.}, {0, 0.2}}, \
         x]; {Derivative[1][f], Derivative[1][f][x[t]]}"
      )
      .unwrap(),
      "{0. + 0.8*(-1. + #1) + 0.8*(1. + #1) & , \
       0. + 0.8*(-1. + x[t]) + 0.8*(1. + x[t])}"
    );
    assert_eq!(
      interpret(
        "g[x_] := Sin[x]^2; {Derivative[1][g], Derivative[1][g][x[t]]}"
      )
      .unwrap(),
      "{2*Cos[#1]*Sin[#1] & , 2*Cos[x[t]]*Sin[x[t]]}"
    );
    assert_eq!(
      interpret("h[x_?NumericQ] := x^2; {h'[u], h'[2]}").unwrap(),
      "{Derivative[1][h][u], Derivative[1][h][2]}"
    );
  }

  #[test]
  fn derivative_simple_polynomial() {
    assert_eq!(interpret("f[x_] := x^2; f'[x]").unwrap(), "2*x");
  }

  #[test]
  fn derivative_second_order() {
    assert_eq!(interpret("f[x_] := x^3; f''[x]").unwrap(), "6*x");
  }

  #[test]
  fn derivative_third_order() {
    assert_eq!(interpret("f[x_] := x^3; f'''[x]").unwrap(), "6");
  }

  #[test]
  fn derivative_fourth_order_vanishes() {
    assert_eq!(interpret("f[x_] := x^3; f''''[x]").unwrap(), "0");
  }

  #[test]
  fn derivative_sin() {
    assert_eq!(interpret("g[x_] := Sin[x]; g'[x]").unwrap(), "Cos[x]");
  }

  #[test]
  fn derivative_sin_at_zero() {
    assert_eq!(interpret("g[x_] := Sin[x]; g'[0]").unwrap(), "1");
  }

  #[test]
  fn derivative_cos_second() {
    assert_eq!(interpret("h[x_] := Cos[x]; h''[x]").unwrap(), "-Cos[x]");
  }

  #[test]
  fn standalone_derivative_symbolic() {
    // f' without brackets returns Derivative[1][f]
    assert_eq!(interpret("f'").unwrap(), "Derivative[1][f]");
  }

  #[test]
  fn standalone_derivative_double() {
    assert_eq!(interpret("f''").unwrap(), "Derivative[2][f]");
  }

  #[test]
  fn derivative_in_list() {
    // {f'[x], f''[x]} with f defined
    assert_eq!(
      interpret("f[x_] := x^2; {f'[x], f''[x]}").unwrap(),
      "{2*x, 2}"
    );
  }

  #[test]
  fn derivative_undefined_function() {
    // Derivative of an undefined function stays symbolic
    assert_eq!(interpret("h'[x]").unwrap(), "Derivative[1][h][x]");
  }

  #[test]
  fn derivative_indexed_call_undefined() {
    // `h[10]'[t]` differentiates the indexed function `h[10]` and applies
    // the result to `t`: `Derivative[1][h[10]][t]`, not a bare `Derivative`
    // wrapper around the whole call (which would drop the `[t]` argument).
    assert_eq!(interpret("h[10]'[t]").unwrap(), "Derivative[1][h[10]][t]");
  }

  #[test]
  fn derivative_indexed_call_as_implicit_times_factor() {
    // Regression: `h[10]'[t]` used to fail to parse when it wasn't the
    // first factor of an implicit-multiplication chain, because the
    // `FunctionCall` grammar rule allowed only a single trailing prime with
    // no further bracket calls after it — so the second `[t]` was left
    // dangling. Real-world Wolfram Demonstrations write coefficients like
    // `10 h[10]'[t]` on the left of an indexed derivative call routinely.
    assert_eq!(
      interpret("2 h[10]'[t]").unwrap(),
      "2*Derivative[1][h[10]][t]"
    );
    assert_eq!(
      interpret("x h[10]'[t]").unwrap(),
      "x*Derivative[1][h[10]][t]"
    );
  }

  // `Derivative[n][List]` and `Derivative[n1, ..., nk][List]` — Wolfram
  // treats `List` as a varargs identity function, so its derivative is
  // a Function returning a list of zeros and ones at the differentiated
  // positions. The chain `D[List[var]] = {1}`, `D[{1}] = {0}`, etc.
  #[test]
  fn derivative_on_list_first_order() {
    assert_eq!(interpret("Derivative[1][List]").unwrap(), "{1} & ");
  }

  #[test]
  fn derivative_on_list_higher_order_vanishes() {
    // Each list slot is linear in its argument, so any second or
    // higher derivative is the zero list of the same length.
    assert_eq!(interpret("Derivative[2][List]").unwrap(), "{0} & ");
    assert_eq!(interpret("Derivative[3][List]").unwrap(), "{0} & ");
  }

  #[test]
  fn derivative_multi_index_on_list() {
    // `Derivative[0, 0, 1][List]` differentiates the third slot —
    // result has a 1 at position 3, zeros elsewhere.
    assert_eq!(
      interpret("Derivative[0, 0, 1][List]").unwrap(),
      "{0, 0, 1} & "
    );
    assert_eq!(
      interpret("Derivative[1, 0, 0][List]").unwrap(),
      "{1, 0, 0} & "
    );
    // Mixed first-order indices collapse to zeros (each slot is linear
    // in only its own variable).
    assert_eq!(interpret("Derivative[1, 1][List]").unwrap(), "{0, 0} & ");
  }

  #[test]
  fn derivative_prime_on_paren_anonymous_function() {
    // `(#^4&)'` — derivative on a parenthesized anonymous function.
    // Previously rejected by the parser; ParenExtended now accepts an
    // optional DerivativePrime suffix.
    assert_eq!(interpret("(#^4&)'").unwrap(), "4*#1^3 & ");
  }

  #[test]
  fn derivative_double_prime_on_paren_anonymous_function() {
    // Wolframscript prints the chain unsimplified rather than `12*#1^2 & `.
    assert_eq!(interpret("(#^4&)''").unwrap(), "4*(3*#1^2) & ");
  }

  #[test]
  fn derivative_prime_on_paren_then_apply() {
    // `(#^3&)'[x]` — the prime suffix can still be followed by [args].
    assert_eq!(interpret("(#^3&)'[x]").unwrap(), "3*x^2");
  }

  #[test]
  fn derivative_symbolic_via_inputform() {
    // `f'[x] // InputForm` keeps the symbolic Derivative wrapped in
    // unevaluated InputForm (matches wolframscript).
    assert_eq!(
      interpret("f'[x] // InputForm").unwrap(),
      "InputForm[Derivative[1][f][x]]"
    );
  }

  /// `Derivative[n1, n2][f][x, y]` on a user-defined two-argument function
  /// differentiates its definition per parameter (a Demonstration idiom for
  /// envelope curves) instead of staying inert.
  #[test]
  fn derivative_multi_index_applied_to_defined_function() {
    assert_eq!(
      interpret(
        "g[a_, b_] := a^3 b^2; {Derivative[1, 0][g][x, y], \
         Derivative[0, 1][g][2, 3], Derivative[1, 1][g][2, 3], \
         Derivative[1, 0][undefinedFn][x, y]}"
      )
      .unwrap(),
      "{3*x^2*y^2, 48, 72, Derivative[1, 0][undefinedFn][x, y]}"
    );
  }

  #[test]
  fn derivative_multi_index_inputform() {
    // InputForm[Derivative[1, 0][f][x]] stays wrapped (matches wolframscript).
    assert_eq!(
      interpret("InputForm[Derivative[1, 0][f][x]]").unwrap(),
      "InputForm[Derivative[1, 0][f][x]]"
    );
  }

  #[test]
  fn plus_function_call_inputform_postfix() {
    // `2 + F[x] // InputForm` — InputForm wraps the Plus expression with
    // its canonical 2 first.
    assert_eq!(
      interpret("2+F[x] // InputForm").unwrap(),
      "InputForm[2 + F[x]]"
    );
  }

  #[test]
  fn derivative_multi_index_symbolic() {
    // Derivative[2, 1][h] — mixed partial derivatives of unknown h
    // stays symbolic in curried form.
    assert_eq!(
      interpret("Derivative[2, 1][h]").unwrap(),
      "Derivative[2, 1][h]"
    );
  }

  #[test]
  fn derivative_multi_index_applied_symbolic() {
    // Derivative[2, 0, 1, 0][h[g]] — applied multi-index derivative stays
    // symbolic in curried form.
    assert_eq!(
      interpret("Derivative[2, 0, 1, 0][h[g]]").unwrap(),
      "Derivative[2, 0, 1, 0][h[g]]"
    );
  }

  #[test]
  fn derivative_builtin_sin_prime() {
    assert_eq!(interpret("Sin'[x]").unwrap(), "Cos[x]");
  }

  #[test]
  fn derivative_builtin_cos_prime() {
    assert_eq!(interpret("Cos'[x]").unwrap(), "-Sin[x]");
  }

  #[test]
  fn derivative_builtin_tan_prime() {
    assert_eq!(interpret("Tan'[x]").unwrap(), "Sec[x]^2");
  }

  #[test]
  fn derivative_builtin_exp_prime() {
    assert_eq!(interpret("Exp'[x]").unwrap(), "E^x");
  }

  #[test]
  fn derivative_builtin_log_prime() {
    assert_eq!(interpret("Log'[x]").unwrap(), "x^(-1)");
  }

  #[test]
  fn derivative_builtin_sin_double_prime() {
    assert_eq!(interpret("Sin''[x]").unwrap(), "-Sin[x]");
  }

  #[test]
  fn derivative_builtin_sin_prime_at_zero() {
    assert_eq!(interpret("Sin'[0]").unwrap(), "1");
  }

  #[test]
  fn derivative_builtin_cos_prime_at_pi() {
    assert_eq!(interpret("Cos'[Pi]").unwrap(), "0");
  }

  #[test]
  fn derivative_product_sin_cos() {
    assert_eq!(
      interpret("D[Sin[x]*Cos[x], x]").unwrap(),
      "Cos[x]^2 - Sin[x]^2"
    );
  }

  #[test]
  fn derivative_product_x_squared_cos() {
    assert_eq!(
      interpret("D[x^2*Cos[x], x]").unwrap(),
      "2*x*Cos[x] - x^2*Sin[x]"
    );
  }

  #[test]
  fn derivative_product_exp_sin() {
    assert_eq!(
      interpret("D[Exp[x]*Sin[x], x]").unwrap(),
      "E^x*Cos[x] + E^x*Sin[x]"
    );
  }

  // Derivative[n][f] returning pure functions
  #[test]
  fn derivative_n_sin() {
    assert_eq!(interpret("Derivative[1][Sin]").unwrap(), "Cos[#1] & ");
  }

  #[test]
  fn derivative_n_cos() {
    assert_eq!(interpret("Derivative[1][Cos]").unwrap(), "-Sin[#1] & ");
  }

  #[test]
  fn derivative_n_exp() {
    assert_eq!(interpret("Derivative[1][Exp]").unwrap(), "E^#1 & ");
  }

  #[test]
  fn derivative_n_log() {
    assert_eq!(interpret("Derivative[1][Log]").unwrap(), "#1^(-1) & ");
  }

  #[test]
  fn derivative_n_sin_second() {
    assert_eq!(interpret("Derivative[2][Sin]").unwrap(), "-Sin[#1] & ");
  }

  #[test]
  fn derivative_n_sin_third() {
    assert_eq!(interpret("Derivative[3][Sin]").unwrap(), "-Cos[#1] & ");
  }

  #[test]
  fn derivative_n_sin_fourth() {
    assert_eq!(interpret("Derivative[4][Sin]").unwrap(), "Sin[#1] & ");
  }

  #[test]
  fn derivative_n_pure_function_cubic() {
    assert_eq!(interpret("Derivative[1][#^3&]").unwrap(), "3*#1^2 & ");
  }

  #[test]
  fn derivative_n_pure_function_cubic_second() {
    // Wolframscript prints `3*(2*#1) & ` instead of the folded `6*#1 & `.
    assert_eq!(interpret("Derivative[2][#^3&]").unwrap(), "3*(2*#1) & ");
  }

  #[test]
  fn derivative_n_pure_function_cubic_third() {
    // Chain runs all the way down to the residual `1` factor.
    assert_eq!(interpret("Derivative[3][#^3&]").unwrap(), "3*(2*1) & ");
  }

  #[test]
  fn derivative_n_applied() {
    // Derivative[1][Sin][x] should evaluate like Sin'[x]
    assert_eq!(interpret("Derivative[1][Sin][x]").unwrap(), "Cos[x]");
  }

  #[test]
  fn derivative_n_applied_numeric() {
    assert_eq!(interpret("Derivative[1][Sin][0]").unwrap(), "1");
  }

  #[test]
  fn derivative_n_undefined_function() {
    // Derivative of undefined function stays symbolic
    assert_eq!(interpret("Derivative[1][g]").unwrap(), "Derivative[1][g]");
  }

  // Derivative[0, 0, ..., 0][f][x, ...] is the identity — applying it to an
  // expression returns the expression unchanged.
  #[test]
  fn derivative_all_zero_is_identity() {
    assert_eq!(interpret("Derivative[0,0,0][a+b+c]").unwrap(), "a + b + c");
  }

  #[test]
  fn derivative_zero_on_symbol_returns_symbol() {
    assert_eq!(interpret("Derivative[0, 0][f]").unwrap(), "f");
  }

  // A non-zero component is still preserved — only all-zero vectors collapse.
  #[test]
  fn derivative_with_nonzero_stays_symbolic() {
    assert_eq!(
      interpret("Derivative[1, 0][f]").unwrap(),
      "Derivative[1, 0][f]"
    );
  }

  #[test]
  fn derivative_applied_to_several_arguments_keeps_all_of_them() {
    assert_eq!(interpret("f'[t, {a}]").unwrap(), "Derivative[1][f][t, {a}]");
    assert_eq!(
      interpret("Derivative[2][g][x, y, z]").unwrap(),
      "Derivative[2][g][x, y, z]"
    );
  }

  #[test]
  fn output_form_renders_derivative_as_prime() {
    // OutputForm[f'[x]] should render as `f'[x]` (prime notation), matching
    // wolframscript. Default output keeps Derivative[1][f][x].
    assert_eq!(interpret("ToString[OutputForm[f'[x]]]").unwrap(), "f'[x]");
  }

  #[test]
  fn output_form_renders_higher_derivative_as_primes() {
    assert_eq!(
      interpret("ToString[OutputForm[Derivative[3][g][y]]]").unwrap(),
      "g'''[y]"
    );
  }

  #[test]
  fn output_form_renders_fourth_derivative_as_superscript() {
    // n >= 4 uses f^(n)[args] notation.
    assert_eq!(
      interpret("ToString[OutputForm[Derivative[4][f][x]]]").unwrap(),
      "f^(4)[x]"
    );
  }

  #[test]
  fn output_form_unapplied_derivative() {
    // Derivative[1][f] without arguments renders as f'.
    assert_eq!(
      interpret("ToString[OutputForm[Derivative[1][f]]]").unwrap(),
      "f'"
    );
  }
}

mod series {
  use super::*;

  #[test]
  fn series_exp() {
    assert_eq!(
      interpret("Series[Exp[x], {x, 0, 3}]").unwrap(),
      "SeriesData[x, 0, {1, 1, 1/2, 1/6}, 0, 4, 1]"
    );
  }

  // Regression test: the Taylor-coefficient loop divided by k! computed with
  // a fixed-width i128 accumulator, which overflows once k reaches the mid
  // 30s (34! already exceeds i128::MAX). A high-order `Series` call used to
  // panic with "attempt to multiply with overflow" instead of returning the
  // (arbitrary-precision) rational coefficient.
  #[test]
  fn series_high_order_no_overflow_integer_value() {
    assert_eq!(
      interpret("SeriesCoefficient[Series[Exp[x], {x, 0, 40}], 40]").unwrap(),
      "1/815915283247897734345611269596115894272000000000"
    );
  }

  #[test]
  fn series_high_order_no_overflow_rational_value() {
    assert_eq!(
      interpret("SeriesCoefficient[Series[Sqrt[1+x], {x, 0, 40}], 40]")
        .unwrap(),
      "-340212685864987900195/302231454903657293676544"
    );
  }

  // A sum containing a term with a pole at x0 (a Laurent series) is expanded
  // by linearity — each summand on its own, then added — so it no longer
  // chokes on the pole. (Series of a single `1/x` already worked.)
  #[test]
  fn series_laurent_sum() {
    assert_eq!(
      interpret("Series[1/x + 1 + x, {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1, 1, 1}, -1, 3, 1]"
    );
    assert_eq!(
      interpret("Series[1/x^2 + x, {x, 0, 3}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 0, 1}, -2, 4, 1]"
    );
    // Mixing a transcendental analytic part with a pole part.
    assert_eq!(
      interpret("Series[Exp[x] + 1/x, {x, 0, 3}]").unwrap(),
      "SeriesData[x, 0, {1, 1, 1, 1/2, 1/6}, -1, 4, 1]"
    );
    // Subtraction (a - b) is handled too.
    assert_eq!(
      interpret("Series[1/x - 3 + 2 x, {x, 0, 3}]").unwrap(),
      "SeriesData[x, 0, {1, -3, 2}, -1, 4, 1]"
    );
    // Nonzero expansion center.
    assert_eq!(
      interpret("Series[1/(x - 1) + x, {x, 2, 2}]").unwrap(),
      "SeriesData[x, 2, {3, 0, 1}, 0, 3, 1]"
    );
  }

  // Gamma[x] has a simple pole at x = 0. The direct coefficient path samples
  // Gamma[0] = ComplexInfinity and used to return a bogus all-ComplexInfinity
  // series; expand via Gamma[x] = x!/x instead (the analytic factorial series
  // one order higher, shifted down one integer power). Orders 0 and 1 match
  // wolframscript's SeriesData exactly. (Order >= 2 is value-correct but the
  // interior coefficients inherit the factorial series' form divergence, e.g.
  // (EulerGamma^2 + Pi^2/6)/2 vs WL's (6*EulerGamma^2 + Pi^2)/12.)
  #[test]
  fn series_gamma_pole_at_zero() {
    assert_eq!(
      interpret("Series[Gamma[x], {x, 0, 0}]").unwrap(),
      "SeriesData[x, 0, {1, -EulerGamma}, -1, 1, 1]"
    );
    assert_eq!(
      interpret("Series[Gamma[x], {x, 0, 1}]").unwrap(),
      "SeriesData[x, 0, {1, -EulerGamma, (6*EulerGamma^2 + Pi^2)/12}, -1, 2, 1]"
    );
    // Works with any expansion variable, not just x.
    assert_eq!(
      interpret("Series[Gamma[y], {y, 0, 0}]").unwrap(),
      "SeriesData[y, 0, {1, -EulerGamma}, -1, 1, 1]"
    );
  }

  // Zeta[x] has a simple pole at x = 1: Laurent series 1/(x-1) + Sum_{n>=0}
  // (-1)^n StieltjesGamma[n]/n! (x-1)^n, with StieltjesGamma[0] = EulerGamma.
  #[test]
  fn series_zeta_pole_at_one() {
    assert_eq!(
      interpret("Series[Zeta[x], {x, 1, 0}]").unwrap(),
      "SeriesData[x, 1, {1, EulerGamma}, -1, 1, 1]"
    );
    assert_eq!(
      interpret("Series[Zeta[x], {x, 1, 1}]").unwrap(),
      "SeriesData[x, 1, {1, EulerGamma, -StieltjesGamma[1]}, -1, 2, 1]"
    );
    assert_eq!(
      interpret("Series[Zeta[x], {x, 1, 2}]").unwrap(),
      "SeriesData[x, 1, {1, EulerGamma, -StieltjesGamma[1], StieltjesGamma[2]/2}, -1, 3, 1]"
    );
    assert_eq!(
      interpret("Series[Zeta[x], {x, 1, 3}]").unwrap(),
      "SeriesData[x, 1, {1, EulerGamma, -StieltjesGamma[1], StieltjesGamma[2]/2, -1/6*StieltjesGamma[3]}, -1, 4, 1]"
    );
    // Any expansion variable.
    assert_eq!(
      interpret("Series[Zeta[s], {s, 1, 0}]").unwrap(),
      "SeriesData[s, 1, {1, EulerGamma}, -1, 1, 1]"
    );
  }

  // Puiseux (fractional-power) expansion: f = x^(p/q) g(x) expands with den = q,
  // the cofactor g's coefficients interleaved with q-1 zeros. nmax follows the
  // rule max(order*q, nmin) + 1.
  #[test]
  fn series_fractional_power() {
    assert_eq!(
      interpret("Series[Sqrt[x], {x, 0, 3}]").unwrap(),
      "SeriesData[x, 0, {1}, 1, 7, 2]"
    );
    assert_eq!(
      interpret("Series[x^(3/2), {x, 0, 4}]").unwrap(),
      "SeriesData[x, 0, {1}, 3, 9, 2]"
    );
    // Cube-root power gives den = 3.
    assert_eq!(
      interpret("Series[x^(1/3), {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1}, 1, 7, 3]"
    );
    // Analytic cofactor (Exp) interleaves with a zero at the integer power.
    assert_eq!(
      interpret("Series[Sqrt[x] Exp[x], {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 1}, 1, 5, 2]"
    );
    // A Sqrt cofactor is itself analytic at 0.
    assert_eq!(
      interpret("Series[Sqrt[x] Sqrt[1 + x], {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 1/2}, 1, 5, 2]"
    );
    // Negative fractional power (leading exponent below zero).
    assert_eq!(
      interpret("Series[1/Sqrt[x], {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1}, -1, 5, 2]"
    );
    // Order 0 still emits the leading fractional term.
    assert_eq!(
      interpret("Series[Sqrt[x], {x, 0, 0}]").unwrap(),
      "SeriesData[x, 0, {1}, 1, 2, 2]"
    );
    // A constant multiple keeps the coefficient.
    assert_eq!(
      interpret("Series[2 Sqrt[x], {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {2}, 1, 5, 2]"
    );
  }

  // A sum containing a fractional-power term is expanded by linearity, so
  // mixed-denominator summands recombine (SeriesData addition handles the
  // common denominator).
  #[test]
  fn series_fractional_sum() {
    assert_eq!(
      interpret("Series[x^(1/2) + x, {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1, 1}, 1, 5, 2]"
    );
    assert_eq!(
      interpret("Series[Sqrt[x] + x^2, {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 0, 1}, 1, 5, 2]"
    );
    // Different fractional denominators combine via their lcm (2 and 3 -> 6).
    assert_eq!(
      interpret("Series[x^(1/3) + x^(1/2), {x, 0, 1}]").unwrap(),
      "SeriesData[x, 0, {1, 1}, 2, 8, 6]"
    );
    // An integer constant/term mixes with the fractional part.
    assert_eq!(
      interpret("Series[1 + Sqrt[x] + x, {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1, 1, 1}, 0, 5, 2]"
    );
    // A fractional term plus a pole term.
    assert_eq!(
      interpret("Series[Sqrt[x] + 1/x, {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 0, 1}, -2, 5, 2]"
    );
  }

  // Puiseux expansion about a nonzero center: a fractional power of (x - x0).
  // (Sqrt[x] about x0 = 1 is analytic and uses the ordinary path; the genuine
  // fractional case is a power of the shift (x - 1).)
  #[test]
  fn series_fractional_nonzero_center() {
    assert_eq!(
      interpret("Series[Sqrt[x - 1], {x, 1, 3}]").unwrap(),
      "SeriesData[x, 1, {1}, 1, 7, 2]"
    );
    assert_eq!(
      interpret("Series[(x - 2)^(1/2), {x, 2, 2}]").unwrap(),
      "SeriesData[x, 2, {1}, 1, 5, 2]"
    );
    // Product with an analytic cofactor about the same center.
    assert_eq!(
      interpret("Series[Sqrt[x - 1] Exp[x], {x, 1, 2}]").unwrap(),
      "SeriesData[x, 1, {E, 0, E}, 1, 5, 2]"
    );
    // Negative fractional power of the shift.
    assert_eq!(
      interpret("Series[1/Sqrt[x - 1], {x, 1, 2}]").unwrap(),
      "SeriesData[x, 1, {1}, -1, 5, 2]"
    );
    // A fractional sum about a nonzero center.
    assert_eq!(
      interpret("Series[Sqrt[x - 1] + (x - 1)^2, {x, 1, 2}]").unwrap(),
      "SeriesData[x, 1, {1, 0, 0, 1}, 1, 5, 2]"
    );
  }

  // Integrating a fractional-power SeriesData works via the den != 1 path.
  #[test]
  fn integrate_series_fractional() {
    assert_eq!(
      interpret("Integrate[Series[Sqrt[x], {x, 0, 3}], x]").unwrap(),
      "SeriesData[x, 0, {2/3}, 3, 9, 2]"
    );
  }

  // A purely analytic sum is unaffected by the linearity path.
  #[test]
  fn series_analytic_sum_unchanged() {
    assert_eq!(
      interpret("Series[Exp[x] + Sin[x], {x, 0, 3}]").unwrap(),
      "SeriesData[x, 0, {1, 2, 1/2}, 0, 4, 1]"
    );
  }

  // Integrating a SeriesData (w.r.t. the series variable) integrates the
  // truncated power series term-by-term: nmin/nmax rise by den and each
  // coefficient c_k is scaled by den/(nmin+k+den). Matches wolframscript.
  #[test]
  fn integrate_series_exp() {
    assert_eq!(
      interpret("Integrate[Series[Exp[x], {x, 0, 3}], x]").unwrap(),
      "SeriesData[x, 0, {1, 1/2, 1/6, 1/24}, 1, 5, 1]"
    );
  }

  #[test]
  fn integrate_series_geometric() {
    assert_eq!(
      interpret("Integrate[Series[1/(1 - x), {x, 0, 4}], x]").unwrap(),
      "SeriesData[x, 0, {1, 1/2, 1/3, 1/4, 1/5}, 1, 6, 1]"
    );
  }

  #[test]
  fn integrate_series_sin_shifts_nmin() {
    // Sin starts at x^1, so the integrated series starts at x^2.
    assert_eq!(
      interpret("Integrate[Series[Sin[x], {x, 0, 6}], x]").unwrap(),
      "SeriesData[x, 0, {1/2, 0, -1/24, 0, 1/720}, 2, 8, 1]"
    );
  }

  #[test]
  fn integrate_series_nonzero_center() {
    assert_eq!(
      interpret("Integrate[Series[Exp[x], {x, 1, 3}], x]").unwrap(),
      "SeriesData[x, 1, {E, E/2, E/6, E/24}, 1, 5, 1]"
    );
  }

  #[test]
  fn integrate_series_then_normal() {
    assert_eq!(
      interpret("Normal[Integrate[Series[Exp[x], {x, 0, 4}], x]]").unwrap(),
      "x + x^2/2 + x^3/6 + x^4/24 + x^5/120"
    );
  }

  // Integrating a Laurent SeriesData: negative-power terms integrate fine as
  // long as no term has exponent -1 (which would produce a logarithm). The
  // exponent -1 slot is allowed when its coefficient is zero.
  #[test]
  fn integrate_series_laurent() {
    assert_eq!(
      interpret("Integrate[Series[1/x^2 + x, {x, 0, 3}], x]").unwrap(),
      "SeriesData[x, 0, {-1, 0, 0, 1/2}, -1, 5, 1]"
    );
    assert_eq!(
      interpret("Integrate[Series[1/x^3, {x, 0, 2}], x]").unwrap(),
      "SeriesData[x, 0, {-1/2}, -2, 4, 1]"
    );
    // A genuine 1/x term integrates to a logarithm, which has no SeriesData
    // form, so Woxi leaves it unevaluated.
    assert_eq!(
      interpret("Integrate[Series[1/x + x, {x, 0, 3}], x]").unwrap(),
      "Integrate[SeriesData[x, 0, {1, 0, 1}, -1, 4, 1], x]"
    );
  }

  #[test]
  fn series_at_infinity_rational() {
    // Series[f, {x, Infinity, n}] for rational f: substitute x -> 1/t, expand
    // at t = 0, relabel to base Infinity. Verified against wolframscript.
    assert_eq!(
      interpret("Series[1/(1 + x), {x, Infinity, 3}]").unwrap(),
      "SeriesData[x, Infinity, {1, -1, 1}, 1, 4, 1]"
    );
    assert_eq!(
      interpret("Series[(x + 1)/(x - 1), {x, Infinity, 2}]").unwrap(),
      "SeriesData[x, Infinity, {1, 2, 2}, 0, 3, 1]"
    );
    assert_eq!(
      interpret("Series[1/x, {x, Infinity, 2}]").unwrap(),
      "SeriesData[x, Infinity, {1}, 1, 3, 1]"
    );
    // A function that grows at infinity gives negative-index terms.
    assert_eq!(
      interpret("Series[x^2 + x, {x, Infinity, 2}]").unwrap(),
      "SeriesData[x, Infinity, {1, 1}, -2, 3, 1]"
    );
  }

  #[test]
  fn series_at_infinity_normal() {
    // Normal of an Infinity series yields powers of 1/x in canonical order
    // (most-negative exponent first), matching wolframscript.
    assert_eq!(
      interpret("Normal[Series[1/(1 + x), {x, Infinity, 3}]]").unwrap(),
      "x^(-3) - x^(-2) + x^(-1)"
    );
    assert_eq!(
      interpret("Normal[Series[(x + 1)/(x - 1), {x, Infinity, 2}]]").unwrap(),
      "1 + 2/x^2 + 2/x"
    );
  }

  // Regression: Simplify/Expand on a bare SeriesData head with x0 == 0 used
  // to recurse infinitely through `try_series_data_plus` (a single-arg call
  // re-entered the same single-SeriesData lifting branch).
  #[test]
  fn simplify_series_data_no_stack_overflow() {
    assert_eq!(
      interpret("Simplify[SeriesData[x, 0, {a, b, c, d}, 0, 4, 1]]").unwrap(),
      "SeriesData[x, 0, {a, b, c, d}, 0, 4, 1]"
    );
  }

  #[test]
  fn full_simplify_series_data_no_stack_overflow() {
    assert_eq!(
      interpret("FullSimplify[SeriesData[x, 0, {a, b, c, d}, 0, 4, 1]]")
        .unwrap(),
      "SeriesData[x, 0, {a, b, c, d}, 0, 4, 1]"
    );
  }

  #[test]
  fn expand_series_data_no_stack_overflow() {
    assert_eq!(
      interpret("Expand[SeriesData[x, 0, {a, b, c, d}, 0, 4, 1]]").unwrap(),
      "SeriesData[x, 0, {a, b, c, d}, 0, 4, 1]"
    );
  }

  #[test]
  fn factor_series_data_no_stack_overflow() {
    assert_eq!(
      interpret("Factor[SeriesData[x, 0, {a, b, c, d}, 0, 4, 1]]").unwrap(),
      "SeriesData[x, 0, {a, b, c, d}, 0, 4, 1]"
    );
  }

  #[test]
  fn series_exp_two_vars_nested_series_data() {
    assert_eq!(
      interpret("Series[Exp[x-y], {x, 0, 2}, {y, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {SeriesData[y, 0, {1, -1, 1/2}, 0, 3, 1], SeriesData[y, 0, {1, -1, 1/2}, 0, 3, 1], SeriesData[y, 0, {1/2, -1/2, 1/4}, 0, 3, 1]}, 0, 3, 1]"
    );
  }

  #[test]
  fn series_exp_sin_order5() {
    assert_eq!(
      interpret("Series[Exp[Sin[x]], {x, 0, 5}]").unwrap(),
      "SeriesData[x, 0, {1, 1, 1/2, 0, -1/8, -1/15}, 0, 6, 1]"
    );
  }

  #[test]
  fn series_exp_order4() {
    assert_eq!(
      interpret("Series[Exp[x], {x, 0, 4}]").unwrap(),
      "SeriesData[x, 0, {1, 1, 1/2, 1/6, 1/24}, 0, 5, 1]"
    );
  }

  #[test]
  fn series_sin_strips_leading_zero() {
    assert_eq!(
      interpret("Series[Sin[x], {x, 0, 5}]").unwrap(),
      "SeriesData[x, 0, {1, 0, -1/6, 0, 1/120}, 1, 6, 1]"
    );
  }

  // Removable-singularity quotients (Sin[x]/x, etc.) expand via power-series
  // long division. The internal probe at x0 hits a 0/0, which must be evaluated
  // quietly so no spurious Power::infy / Infinity::indet messages leak out.
  // wolframscript emits no such message.
  #[test]
  fn series_removable_singularity_no_warnings() {
    clear_state();
    let result = interpret_with_stdout("Series[Sin[x]/x, {x, 0, 4}]").unwrap();
    assert_eq!(
      result.result,
      "SeriesData[x, 0, {1, 0, -1/6, 0, 1/120}, 0, 5, 1]"
    );
    assert!(
      result.warnings.is_empty(),
      "Expected no warnings but got: {:?}",
      result.warnings
    );
  }

  #[test]
  fn series_one_minus_cos_over_x2() {
    clear_state();
    let result =
      interpret_with_stdout("Series[(1 - Cos[x])/x^2, {x, 0, 4}]").unwrap();
    assert_eq!(
      result.result,
      "SeriesData[x, 0, {1/2, 0, -1/24, 0, 1/720}, 0, 5, 1]"
    );
    assert!(
      result.warnings.is_empty(),
      "Expected no warnings but got: {:?}",
      result.warnings
    );
  }

  #[test]
  fn series_exp_minus_one_over_x() {
    clear_state();
    let result =
      interpret_with_stdout("Series[(Exp[x] - 1)/x, {x, 0, 3}]").unwrap();
    assert_eq!(
      result.result,
      "SeriesData[x, 0, {1, 1/2, 1/6, 1/24}, 0, 4, 1]"
    );
    assert!(
      result.warnings.is_empty(),
      "Expected no warnings but got: {:?}",
      result.warnings
    );
  }

  #[test]
  fn series_cos_no_leading_zero() {
    assert_eq!(
      interpret("Series[Cos[x], {x, 0, 6}]").unwrap(),
      "SeriesData[x, 0, {1, 0, -1/2, 0, 1/24, 0, -1/720}, 0, 7, 1]"
    );
  }

  #[test]
  fn series_log_around_1() {
    assert_eq!(
      interpret("Series[Log[x], {x, 1, 3}]").unwrap(),
      "SeriesData[x, 1, {1, -1/2, 1/3}, 1, 4, 1]"
    );
  }

  #[test]
  fn series_geometric() {
    assert_eq!(
      interpret("Series[1/(1 - x), {x, 0, 3}]").unwrap(),
      "SeriesData[x, 0, {1, 1, 1, 1}, 0, 4, 1]"
    );
  }

  #[test]
  fn series_zero_returns_zero() {
    assert_eq!(interpret("Series[0, {x, 0, 3}]").unwrap(), "0");
  }

  // Quotients with a removable singularity at the expansion point: the direct
  // Taylor evaluation hits 0/0, so Series falls back to power-series long
  // division of numerator by denominator.
  #[test]
  fn series_sinc_removable() {
    assert_eq!(
      interpret("Series[Sin[x]/x, {x, 0, 4}]").unwrap(),
      "SeriesData[x, 0, {1, 0, -1/6, 0, 1/120}, 0, 5, 1]"
    );
  }

  #[test]
  fn series_x_over_exp_minus_one() {
    // Bernoulli generating function: 1 - x/2 + x^2/12 - x^4/720.
    assert_eq!(
      interpret("Series[x/(E^x - 1), {x, 0, 4}]").unwrap(),
      "SeriesData[x, 0, {1, -1/2, 1/12, 0, -1/720}, 0, 5, 1]"
    );
  }

  #[test]
  fn series_one_minus_cos_over_x_squared() {
    assert_eq!(
      interpret("Series[(1 - Cos[x])/x^2, {x, 0, 4}]").unwrap(),
      "SeriesData[x, 0, {1/2, 0, -1/24, 0, 1/720}, 0, 5, 1]"
    );
  }

  #[test]
  fn series_x_minus_sin_over_x_cubed() {
    assert_eq!(
      interpret("Series[(x - Sin[x])/x^3, {x, 0, 4}]").unwrap(),
      "SeriesData[x, 0, {1/6, 0, -1/120, 0, 1/5040}, 0, 5, 1]"
    );
  }

  // Genuine poles: the quotient has a negative leading power (Laurent series).
  #[test]
  fn series_reciprocal_sin_pole() {
    assert_eq!(
      interpret("Series[1/Sin[x], {x, 0, 3}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 1/6, 0, 7/360}, -1, 4, 1]"
    );
  }

  #[test]
  fn series_reciprocal_x_squared_pole() {
    assert_eq!(
      interpret("Series[1/x^2, {x, 0, 3}]").unwrap(),
      "SeriesData[x, 0, {1}, -2, 4, 1]"
    );
  }

  // Removable singularity away from 0: expansion about x0 = 1.
  #[test]
  fn series_sinc_shifted_center() {
    assert_eq!(
      interpret("Normal[Series[Sin[x - 1]/(x - 1), {x, 1, 3}]]").unwrap(),
      "1 - (-1 + x)^2/6"
    );
  }

  // Sinc[u] is expanded as Sin[u]/u where u vanishes, instead of sampling
  // its derivatives at the removable singularity (Power::infy).
  #[test]
  fn series_sinc_at_zero() {
    assert_eq!(
      interpret("Series[Sinc[x], {x, 0, 6}]").unwrap(),
      "SeriesData[x, 0, {1, 0, -1/6, 0, 1/120, 0, -1/5040}, 0, 7, 1]"
    );
    assert_eq!(
      interpret("Normal[Series[Sinc[2 x], {x, 0, 4}]]").unwrap(),
      "1 - (2*x^2)/3 + (2*x^4)/15"
    );
    assert_eq!(
      interpret("Normal[Series[x Sinc[x^2], {x, 0, 9}]]").unwrap(),
      "x - x^5/6 + x^9/120"
    );
  }

  #[test]
  fn series_sinc_shifted_argument() {
    assert_eq!(
      interpret("Normal[Series[Sinc[x - 2], {x, 2, 4}]]").unwrap(),
      "1 - (-2 + x)^2/6 + (-2 + x)^4/120"
    );
  }

  #[test]
  fn series_sinc_high_order_has_no_messages() {
    let r =
      interpret_with_stdout("Normal[Series[Sinc[x], {x, 0, 30}]][[{1, -1}]]")
        .unwrap();
    assert_eq!(r.result, "1 - x^30/8222838654177922817725562880000000");
    assert!(
      r.warnings.is_empty(),
      "unexpected messages: {:?}",
      r.warnings
    );
  }

  // Normal of a series is one flat Plus, so Part addresses its terms
  // directly instead of the two operands of a nested binary sum.
  #[test]
  fn normal_series_parts_address_terms() {
    assert_eq!(
      interpret("Normal[Series[Cos[x], {x, 0, 6}]][[2 ;; 3]]").unwrap(),
      "-1/2*x^2 + x^4/24"
    );
    assert_eq!(
      interpret("Length[Normal[Series[Cos[x], {x, 0, 6}]]]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("Normal[Series[Exp[x], {x, 1, 2}]][[2]]").unwrap(),
      "E*(-1 + x)"
    );
    assert_eq!(
      interpret("Normal[Series[a + b + x, {x, 0, 2}]][[3]]").unwrap(),
      "x"
    );
  }

  #[test]
  fn series_tan_order5() {
    assert_eq!(
      interpret("Series[Tan[x], {x, 0, 5}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 1/3, 0, 2/15}, 1, 6, 1]"
    );
  }

  #[test]
  fn series_tan_order15() {
    assert_eq!(
      interpret("Series[Tan[x], {x, 0, 15}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 1/3, 0, 2/15, 0, 17/315, 0, 62/2835, 0, 1382/155925, 0, 21844/6081075, 0, 929569/638512875}, 1, 16, 1]"
    );
  }

  #[test]
  fn series_sec_order6() {
    assert_eq!(
      interpret("Series[Sec[x], {x, 0, 6}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 1/2, 0, 5/24, 0, 61/720}, 0, 7, 1]"
    );
  }

  #[test]
  fn series_cot_order6() {
    assert_eq!(
      interpret("Series[Cot[x], {x, 0, 6}]").unwrap(),
      "SeriesData[x, 0, {1, 0, -1/3, 0, -1/45, 0, -2/945}, -1, 7, 1]"
    );
  }

  #[test]
  fn series_csc_order6() {
    assert_eq!(
      interpret("Series[Csc[x], {x, 0, 6}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 1/6, 0, 7/360, 0, 31/15120}, -1, 7, 1]"
    );
  }

  #[test]
  fn series_exp_neg_x_sin_2x() {
    assert_eq!(
      interpret("Series[Exp[-x] Sin[2x], {x, 0, 6}]").unwrap(),
      "SeriesData[x, 0, {2, -2, -1/3, 1, -19/60, -11/180}, 1, 7, 1]"
    );
  }

  #[test]
  fn series_log_1_plus_x() {
    assert_eq!(
      interpret("Series[Log[1 + x], {x, 0, 5}]").unwrap(),
      "SeriesData[x, 0, {1, -1/2, 1/3, -1/4, 1/5}, 1, 6, 1]"
    );
  }

  // A top-order cancellation in series addition/multiplication trims the
  // trailing zero coefficient (keeping nmax). Verified against wolframscript.
  #[test]
  fn series_sum_trims_trailing_zero() {
    // Exp + Sin: the x^3 terms (1/6 and -1/6) cancel.
    assert_eq!(
      interpret("Series[Exp[x], {x, 0, 3}] + Series[Sin[x], {x, 0, 3}]")
        .unwrap(),
      "SeriesData[x, 0, {1, 2, 1/2}, 0, 4, 1]"
    );
  }

  #[test]
  fn series_product_trims_trailing_zero() {
    // Cos * Sin: the x^4 coefficient is zero.
    assert_eq!(
      interpret("Series[Cos[x], {x, 0, 4}] * Series[Sin[x], {x, 0, 4}]")
        .unwrap(),
      "SeriesData[x, 0, {1, 0, -2/3}, 1, 5, 1]"
    );
    // Exp[x] * Exp[-x] = 1: all higher coefficients cancel.
    assert_eq!(
      interpret("Series[Exp[x], {x, 0, 4}] * Series[Exp[-x], {x, 0, 4}]")
        .unwrap(),
      "SeriesData[x, 0, {1}, 0, 5, 1]"
    );
  }

  // A directly-constructed SeriesData is normalized: leading zeros advance
  // nmin, trailing zeros are dropped (nmax kept). Verified against wolframscript.
  #[test]
  fn series_data_normalizes_zeros() {
    assert_eq!(
      interpret("SeriesData[x, 0, {1, 2, 0}, 0, 3, 1]").unwrap(),
      "SeriesData[x, 0, {1, 2}, 0, 3, 1]"
    );
    assert_eq!(
      interpret("SeriesData[x, 0, {0, 1, 0}, 1, 3, 1]").unwrap(),
      "SeriesData[x, 0, {1}, 2, 3, 1]"
    );
    assert_eq!(
      interpret("SeriesData[x, 0, {0, 0, 5}, 0, 4, 1]").unwrap(),
      "SeriesData[x, 0, {5}, 2, 4, 1]"
    );
    // Already-normal SeriesData is unchanged.
    assert_eq!(
      interpret("SeriesData[x, 0, {1, 2, 3}, 0, 3, 1]").unwrap(),
      "SeriesData[x, 0, {1, 2, 3}, 0, 3, 1]"
    );
  }

  // SeriesData^n: O[x]^n scales the order; a real series is squared/cubed.
  #[test]
  fn series_data_power() {
    assert_eq!(
      interpret("O[x]^3").unwrap(),
      "SeriesData[x, 0, {}, 3, 3, 1]"
    );
    assert_eq!(
      interpret("Series[Exp[x], {x, 0, 2}]^2").unwrap(),
      "SeriesData[x, 0, {1, 2, 2}, 0, 3, 1]"
    );
  }

  #[test]
  fn series_sin_around_pi() {
    assert_eq!(
      interpret("Series[Sin[x], {x, Pi, 5}]").unwrap(),
      "SeriesData[x, Pi, {-1, 0, 1/6, 0, -1/120}, 1, 6, 1]"
    );
  }

  #[test]
  fn normal_series_sin() {
    assert_eq!(
      interpret("Normal[Series[Sin[x], {x, 0, 7}]]").unwrap(),
      "x - x^3/6 + x^5/120 - x^7/5040"
    );
  }

  #[test]
  fn normal_series_exp() {
    assert_eq!(
      interpret("Normal[Series[Exp[x], {x, 0, 5}]]").unwrap(),
      "1 + x + x^2/2 + x^3/6 + x^4/24 + x^5/120"
    );
  }

  #[test]
  fn normal_series_cos() {
    assert_eq!(
      interpret("Normal[Series[Cos[x], {x, 0, 6}]]").unwrap(),
      "1 - x^2/2 + x^4/24 - x^6/720"
    );
  }

  #[test]
  fn normal_series_log() {
    assert_eq!(
      interpret("Normal[Series[Log[1 + x], {x, 0, 5}]]").unwrap(),
      "x - x^2/2 + x^3/3 - x^4/4 + x^5/5"
    );
  }

  #[test]
  fn normal_series_exp_neg_x_sin_2x() {
    assert_eq!(
      interpret("Normal[Series[Exp[-x] Sin[2x], {x, 0, 6}]]").unwrap(),
      "2*x - 2*x^2 - x^3/3 + x^4 - (19*x^5)/60 - (11*x^6)/180"
    );
  }

  #[test]
  fn normal_series_around_pi() {
    assert_eq!(
      interpret("Normal[Series[Sin[x], {x, Pi, 5}]]").unwrap(),
      "Pi - x + (-Pi + x)^3/6 - (-Pi + x)^5/120"
    );
  }

  #[test]
  fn normal_series_geometric() {
    assert_eq!(
      interpret("Normal[Series[1/(1 - x), {x, 0, 5}]]").unwrap(),
      "1 + x + x^2 + x^3 + x^4 + x^5"
    );
  }

  #[test]
  fn series_head_is_series_data() {
    // A Series result has head SeriesData, matching wolframscript.
    assert_eq!(
      interpret("series = Series[Cosh[x], {x, 0, 2}]; Head[series]").unwrap(),
      "SeriesData"
    );
  }

  #[test]
  fn series_full_form_structure() {
    // FullForm of Series[Cosh[x], {x, 0, 2}] reveals the underlying
    // SeriesData with coefficient list and order bounds. Wolfram keeps the
    // FullForm wrapper in place and renders the coefficient List with `{}`
    // and any Rational with `n/d` notation, so the output reads
    // `FullForm[SeriesData[x, 0, {1, 0, 1/2}, 0, 3, 1]]`.
    assert_eq!(
      interpret("series = Series[Cosh[x], {x, 0, 2}]; series // FullForm")
        .unwrap(),
      "FullForm[SeriesData[x, 0, {1, 0, 1/2}, 0, 3, 1]]"
    );
  }

  #[test]
  fn series_cosh_raw_output() {
    // Default output of Series uses the raw SeriesData form —
    // matches wolframscript; mathics renders it prettied as
    // 1 + x^2/2 + O[x]^3 instead.
    assert_eq!(
      interpret("Series[Cosh[x], {x, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 1/2}, 0, 3, 1]"
    );
  }

  // Differentiating a SeriesData with respect to its own expansion variable
  // applies the term-by-term power rule (it previously returned 0 because the
  // coefficients — all constants — were differentiated as a parameter).
  #[test]
  fn derivative_of_seriesdata_power_rule() {
    assert_eq!(
      interpret("D[SeriesData[x, 0, {1, 1, 1}, 0, 3, 1], x]").unwrap(),
      "SeriesData[x, 0, {1, 2}, 0, 2, 1]"
    );
  }

  #[test]
  fn derivative_of_exp_series_is_exp_series() {
    assert_eq!(
      interpret("D[Series[Exp[x], {x, 0, 4}], x]").unwrap(),
      "SeriesData[x, 0, {1, 1, 1/2, 1/6}, 0, 4, 1]"
    );
  }

  #[test]
  fn derivative_of_sin_series() {
    assert_eq!(
      interpret("D[Series[Sin[x], {x, 0, 6}], x]").unwrap(),
      "SeriesData[x, 0, {1, 0, -1/2, 0, 1/24}, 0, 6, 1]"
    );
  }

  #[test]
  fn derivative_of_seriesdata_with_offset_nmin() {
    assert_eq!(
      interpret("D[SeriesData[x, 0, {1, 2, 3}, 1, 4, 1], x]").unwrap(),
      "SeriesData[x, 0, {1, 4, 9}, 0, 3, 1]"
    );
  }

  #[test]
  fn derivative_of_shifted_center_series() {
    assert_eq!(
      interpret("D[Series[Sqrt[x], {x, 1, 3}], x]").unwrap(),
      "SeriesData[x, 1, {1/2, -1/4, 3/16}, 0, 3, 1]"
    );
  }

  #[test]
  fn derivative_of_fractional_power_series() {
    // den = 2 (half-integer powers): exponents shift down by one integer
    // power, so nmin and nmax each drop by den.
    assert_eq!(
      interpret("D[SeriesData[x, 0, {1, 0, 1}, 1, 5, 2], x]").unwrap(),
      "SeriesData[x, 0, {1/2, 0, 3/2}, -1, 3, 2]"
    );
  }

  // wolframscript drops trailing zero coefficients from the SeriesData list
  // while keeping the truncation order (nmax).
  #[test]
  fn trailing_zeros_trimmed_linear() {
    assert_eq!(
      interpret("Series[1 + x, {x, 0, 3}]").unwrap(),
      "SeriesData[x, 0, {1, 1}, 0, 4, 1]"
    );
  }

  #[test]
  fn trailing_zeros_trimmed_monomial() {
    assert_eq!(
      interpret("Series[x^2, {x, 0, 5}]").unwrap(),
      "SeriesData[x, 0, {1}, 2, 6, 1]"
    );
  }

  #[test]
  fn trailing_zeros_trimmed_keeps_internal_zeros() {
    assert_eq!(
      interpret("Series[x^2 + x^4, {x, 0, 7}]").unwrap(),
      "SeriesData[x, 0, {1, 0, 1}, 2, 8, 1]"
    );
  }

  // A constant (or any expression free of the expansion variable) has no
  // SeriesData wrapper — the series is the expression itself.
  #[test]
  fn constant_returns_bare_value() {
    assert_eq!(interpret("Series[3, {x, 0, 3}]").unwrap(), "3");
  }

  #[test]
  fn variable_free_symbol_returns_bare() {
    assert_eq!(interpret("Series[a, {x, 0, 3}]").unwrap(), "a");
  }

  #[test]
  fn variable_free_expression_returns_bare() {
    assert_eq!(interpret("Series[a + b, {x, 0, 3}]").unwrap(), "a + b");
  }

  #[test]
  fn series_in_unrelated_variable_returns_bare() {
    assert_eq!(interpret("Series[Sin[y], {x, 0, 3}]").unwrap(), "Sin[y]");
  }

  // The constant coefficient inside a multivariate expansion likewise stays
  // bare rather than being wrapped in a degenerate SeriesData.
  #[test]
  fn multivariate_constant_coefficient_stays_bare() {
    assert_eq!(
      interpret("Series[x + y, {x, 0, 2}, {y, 0, 2}]").unwrap(),
      "SeriesData[x, 0, {SeriesData[y, 0, {1}, 1, 3, 1], 1}, 0, 3, 1]"
    );
  }
}

mod limit {
  use super::*;

  #[test]
  fn one_sided_limit_at_a_jump_is_an_exact_multiple_of_pi() {
    // Was the machine number -1.5707963267938967.
    assert_eq!(
      interpret("Limit[ArcCot[x], x -> 0, Direction -> \"FromBelow\"]")
        .unwrap(),
      "-1/2*Pi"
    );
    assert_eq!(
      interpret("Limit[-ArcCot[Sinh[x]], x -> 0, Direction -> \"FromBelow\"]")
        .unwrap(),
      "Pi/2"
    );
    assert_eq!(
      interpret("Limit[ArcTan[1/x], x -> 0, Direction -> \"FromBelow\"]")
        .unwrap(),
      "-1/2*Pi"
    );
  }

  #[test]
  fn limit_of_a_sum_of_finite_limits() {
    // Each term has a finite limit, though the sum fits no other strategy.
    assert_eq!(
      interpret("Limit[x - x*Log[x], x -> 0, Direction -> \"FromAbove\"]")
        .unwrap(),
      "0"
    );
    assert_eq!(interpret("Limit[x - x*Log[x], x -> 0]").unwrap(), "0");
    assert_eq!(
      interpret(
        "Limit[x*(2 - 2*Log[x] + Log[x]^2), x -> 0, Direction -> \"FromAbove\"]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn limit_sin_x_over_x() {
    assert_eq!(interpret("Limit[Sin[x]/x, x -> 0]").unwrap(), "1");
  }

  #[test]
  fn limit_direct_substitution() {
    assert_eq!(interpret("Limit[x^2, x -> 3]").unwrap(), "9");
  }

  // An unknown function of the limit variable can be discontinuous at the
  // point, so wolframscript keeps the limit unevaluated rather than
  // substituting f[0]. A var-free argument (f[0]) is a constant and still
  // substitutes.
  #[test]
  fn limit_unknown_function_stays_unevaluated() {
    assert_eq!(
      interpret("Limit[f[x], x -> 0]").unwrap(),
      "Limit[f[x], x -> 0]"
    );
    assert_eq!(
      interpret("Limit[f[x] + 1, x -> 0]").unwrap(),
      "Limit[1 + f[x], x -> 0]"
    );
    assert_eq!(
      interpret("Limit[g[x] h[x], x -> 0]").unwrap(),
      "Limit[g[x]*h[x], x -> 0]"
    );
    assert_eq!(
      interpret("Limit[Sin[f[x]], x -> 0]").unwrap(),
      "Limit[Sin[f[x]], x -> 0]"
    );
    // f[0] is a var-free constant, so only the `+ x` term is substituted.
    assert_eq!(interpret("Limit[f[0] + x, x -> 0]").unwrap(), "f[0]");
  }

  #[test]
  fn limit_free_of_variable() {
    // The limit of an expression not involving the limit variable is itself.
    assert_eq!(interpret("Limit[Log[a], x -> 0]").unwrap(), "Log[a]");
    assert_eq!(interpret("Limit[a, x -> 0]").unwrap(), "a");
    assert_eq!(interpret("Limit[a + b, x -> 5]").unwrap(), "a + b");
    assert_eq!(interpret("Limit[Sin[a], x -> 0]").unwrap(), "Sin[a]");
  }

  #[test]
  fn limit_symbolic_substitution_value() {
    // Direct substitution at a point of continuity yields a symbolic value.
    assert_eq!(interpret("Limit[a x, x -> 2]").unwrap(), "2*a");
    assert_eq!(interpret("Limit[a x^2 + b, x -> 3]").unwrap(), "9*a + b");
    assert_eq!(interpret("Limit[a Sin[x], x -> Pi/2]").unwrap(), "a");
  }

  #[test]
  fn limit_symbolic_base_exponential_ratio() {
    // L'Hopital finishing with a constant-w.r.t.-x value: (a^x-1)/x -> Log[a].
    assert_eq!(interpret("Limit[(a^x - 1)/x, x -> 0]").unwrap(), "Log[a]");
  }

  // One-sided limits at jump discontinuities must use the value approached
  // from the given side, not the value AT the point.
  #[test]
  fn one_sided_floor_from_below() {
    assert_eq!(
      interpret("Limit[Floor[x], x -> 2, Direction -> \"FromBelow\"]").unwrap(),
      "1"
    );
  }

  #[test]
  fn one_sided_floor_from_above() {
    assert_eq!(
      interpret("Limit[Floor[x], x -> 2, Direction -> \"FromAbove\"]").unwrap(),
      "2"
    );
  }

  #[test]
  fn one_sided_ceiling_from_above() {
    assert_eq!(
      interpret("Limit[Ceiling[x], x -> 2, Direction -> \"FromAbove\"]")
        .unwrap(),
      "3"
    );
  }

  #[test]
  fn one_sided_sign_from_above() {
    assert_eq!(
      interpret("Limit[Sign[x], x -> 0, Direction -> \"FromAbove\"]").unwrap(),
      "1"
    );
  }

  #[test]
  fn one_sided_sign_from_below() {
    assert_eq!(
      interpret("Limit[Sign[x], x -> 0, Direction -> \"FromBelow\"]").unwrap(),
      "-1"
    );
  }

  // A two-sided (default) limit at a jump discontinuity does NOT exist:
  // direct substitution returns Floor[2] = 2, but the left limit is 1 and the
  // right limit is 2, so Wolfram returns Indeterminate.
  #[test]
  fn two_sided_jump_is_indeterminate() {
    assert_eq!(
      interpret("Limit[Floor[x], x -> 2]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Limit[Ceiling[x], x -> 2]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Limit[Sign[x], x -> 0]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Limit[UnitStep[x], x -> 0]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Limit[FractionalPart[x], x -> 2]").unwrap(),
      "Indeterminate"
    );
    // Round and Mod step at half-integers / multiples of the modulus.
    assert_eq!(
      interpret("Limit[Round[x], x -> 5/2]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Limit[Mod[x, 3], x -> 3]").unwrap(),
      "Indeterminate"
    );
  }

  // ... but where the step function is continuous AT the point, the two-sided
  // limit is the ordinary value (no spurious Indeterminate).
  #[test]
  fn two_sided_continuous_step_point() {
    // Floor is continuous at non-integers.
    assert_eq!(interpret("Limit[Floor[x], x -> 5/2]").unwrap(), "2");
    // Round is continuous at integers (it jumps at half-integers).
    assert_eq!(interpret("Limit[Round[x], x -> 2]").unwrap(), "2");
    // x^2 + 1 approaches 1 from above on both sides, so Floor -> 1.
    assert_eq!(interpret("Limit[Floor[x^2 + 1], x -> 0]").unwrap(), "1");
  }

  #[test]
  fn one_sided_unit_step_from_below() {
    assert_eq!(
      interpret("Limit[UnitStep[x], x -> 0, Direction -> \"FromBelow\"]")
        .unwrap(),
      "0"
    );
  }

  // Abs[x]/x reduces via L'Hopital to Sign[x]; the Direction must propagate.
  #[test]
  fn one_sided_abs_over_x_from_below() {
    assert_eq!(
      interpret("Limit[Abs[x]/x, x -> 0, Direction -> \"FromBelow\"]").unwrap(),
      "-1"
    );
  }

  // A continuous point keeps its exact (symbolic) value — the cross-check must
  // not force a numerical approximation here.
  #[test]
  fn one_sided_continuous_stays_exact() {
    assert_eq!(
      interpret("Limit[Floor[x] + Pi, x -> 5/2, Direction -> \"FromBelow\"]")
        .unwrap(),
      "2 + Pi"
    );
  }

  // Indeterminate power forms f^g, resolved via Exp[Limit[g Log[f]]].
  // 0^0 forms:
  #[test]
  fn limit_x_pow_x() {
    assert_eq!(interpret("Limit[x^x, x -> 0]").unwrap(), "1");
  }

  #[test]
  fn limit_x_pow_sin_x() {
    assert_eq!(interpret("Limit[x^Sin[x], x -> 0]").unwrap(), "1");
  }

  #[test]
  fn limit_sin_x_pow_x() {
    assert_eq!(interpret("Limit[Sin[x]^x, x -> 0]").unwrap(), "1");
  }

  // 1^Infinity forms:
  #[test]
  fn limit_one_plus_x_pow_recip_x() {
    assert_eq!(interpret("Limit[(1 + x)^(1/x), x -> 0]").unwrap(), "E");
  }

  #[test]
  fn limit_cos_pow_recip_x_squared() {
    // (Cos[x])^(1/x^2) -> Exp[-1/2] = 1/Sqrt[E]; the numerical fallback would
    // wrongly give 1.
    assert_eq!(
      interpret("Limit[(Cos[x])^(1/x^2), x -> 0]").unwrap(),
      "1/Sqrt[E]"
    );
  }

  // Infinity^0 form:
  #[test]
  fn limit_recip_x_pow_x() {
    assert_eq!(interpret("Limit[(1/x)^x, x -> 0]").unwrap(), "1");
  }

  // Factorial / Gamma diverge to +Infinity, as do Log[n!] and Sqrt[n!].
  #[test]
  fn limit_factorial_diverges() {
    assert_eq!(interpret("Limit[n!, n -> Infinity]").unwrap(), "Infinity");
    assert_eq!(
      interpret("Limit[Log[n!], n -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Limit[Gamma[n], n -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Limit[Sqrt[n!], n -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(interpret("Limit[n!!, n -> Infinity]").unwrap(), "Infinity");
  }

  // The reciprocal still decays to 0.
  #[test]
  fn limit_recip_factorial_decays() {
    assert_eq!(interpret("Limit[1/n!, n -> Infinity]").unwrap(), "0");
  }

  // Gamma ratios collapse via FunctionExpand before the limit is taken, so
  // Gamma[x+1]/Gamma[x] = x diverges and Gamma[x]/Gamma[x+1] = 1/x decays.
  #[test]
  fn limit_gamma_ratio() {
    assert_eq!(
      interpret("Limit[Gamma[x + 1]/Gamma[x], x -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Limit[Gamma[x + 2]/Gamma[x], x -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Limit[Gamma[x]/Gamma[x + 1], x -> Infinity]").unwrap(),
      "0"
    );
  }

  // HarmonicNumber[n] at +Infinity is replaced by its asymptotic expansion
  // (Log[n] + EulerGamma + 1/(2n) - 1/(12 n^2) + …) so the limit resolves
  // symbolically. This also prevents a hang: the numeric fallback would
  // otherwise sum HarmonicNumber at a probe of n = 10^6 (astronomically slow).
  #[test]
  fn limit_harmonic_number_asymptotic() {
    // H_n - Log[n] -> EulerGamma.
    assert_eq!(
      interpret("Limit[HarmonicNumber[n] - Log[n], n -> Infinity]").unwrap(),
      "EulerGamma"
    );
    // The 1/(2n) term gives n (H_n - Log[n] - EulerGamma) -> 1/2.
    assert_eq!(
      interpret(
        "Limit[n (HarmonicNumber[n] - Log[n] - EulerGamma), n -> Infinity]"
      )
      .unwrap(),
      "1/2"
    );
    // The -1/(12 n^2) term gives the next order -> -1/12.
    assert_eq!(
      interpret(
        "Limit[n^2 (HarmonicNumber[n] - Log[n] - EulerGamma - 1/(2 n)), \
         n -> Infinity]"
      )
      .unwrap(),
      "-1/12"
    );
    // H_n itself still diverges, and its reciprocal decays.
    assert_eq!(
      interpret("Limit[HarmonicNumber[n], n -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Limit[1/HarmonicNumber[n], n -> Infinity]").unwrap(),
      "0"
    );
    // The exact value at a finite integer is unaffected.
    assert_eq!(interpret("HarmonicNumber[10]").unwrap(), "7381/2520");
  }

  // Regression: an exact non-integer argument must stay symbolic (only a
  // machine-precision real numericizes). wolframscript keeps HarmonicNumber[1/2]
  // unevaluated but HarmonicNumber[0.5] is a float.
  #[test]
  fn harmonic_number_exact_non_integer_stays_symbolic() {
    assert_eq!(
      interpret("HarmonicNumber[1/2]").unwrap(),
      "HarmonicNumber[1/2]"
    );
    assert_eq!(
      interpret("HarmonicNumber[3/2]").unwrap(),
      "HarmonicNumber[3/2]"
    );
    assert_eq!(
      interpret("HarmonicNumber[Sqrt[2]]").unwrap(),
      "HarmonicNumber[Sqrt[2]]"
    );
    // A machine real still numericizes.
    assert_eq!(
      interpret("HarmonicNumber[3.0]").unwrap(),
      "1.8333333333333335"
    );
  }

  // Product 0 * Infinity at a finite point: the L'Hopital rewrite must use the
  // 0/0 orientation (Log[2-x]/Cot[Pi x/2]) — the Infinity/Infinity orientation
  // differentiates Tan into ever-larger expressions that never resolve. This
  // case previously did not terminate; with `1/Tan` canonicalized to `Cot`
  // the 0/0 orientation resolves exactly, as in wolframscript.
  #[test]
  fn limit_tan_times_log_product_terminates() {
    assert_eq!(
      interpret("Limit[Tan[Pi x/2] Log[2 - x], x -> 1]").unwrap(),
      "2/Pi"
    );
  }

  // Direct substitution to a real, directed +/-Infinity (e.g. Log[0]) is
  // the limit. ComplexInfinity poles (1/x at 0) stay Indeterminate.
  #[test]
  fn limit_log_at_zero() {
    assert_eq!(interpret("Limit[Log[x], x -> 0]").unwrap(), "-Infinity");
  }

  #[test]
  fn limit_negative_log_at_zero() {
    assert_eq!(interpret("Limit[-Log[x], x -> 0]").unwrap(), "Infinity");
  }

  #[test]
  fn limit_scaled_log_at_zero() {
    assert_eq!(interpret("Limit[3 Log[x], x -> 0]").unwrap(), "-Infinity");
  }

  #[test]
  fn limit_shifted_log_at_zero() {
    assert_eq!(interpret("Limit[Log[x] + 5, x -> 0]").unwrap(), "-Infinity");
    assert_eq!(
      interpret("Limit[2 Log[x] - 1, x -> 0]").unwrap(),
      "-Infinity"
    );
  }

  // Slowly-growing monotonic forms diverging at +Infinity, detected
  // structurally (they never reach the numeric |f| > 1e5 fast-path).
  #[test]
  fn limit_log_at_infinity() {
    assert_eq!(
      interpret("Limit[Log[x], x -> Infinity]").unwrap(),
      "Infinity"
    );
  }

  // Limits of expressions that are rational in E^x (and Sinh/Cosh) at
  // infinity: the standard large-x probe overflows E^x, so a moderate-point
  // probe recovers the finite value.
  #[test]
  fn limit_exponential_ratio_at_infinity() {
    assert_eq!(
      interpret("Limit[(1 + Sinh[x])/Exp[x], x -> Infinity]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("Limit[Sinh[x]/Exp[x], x -> Infinity]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("Limit[E^x/(E^x + 1), x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Limit[(2 E^x + 3)/(E^x + 1), x -> Infinity]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Limit[Sinh[x]/Cosh[x], x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(interpret("Limit[1/(E^x + 1), x -> Infinity]").unwrap(), "0");
    // Negative infinity: E^x -> 0.
    assert_eq!(
      interpret("Limit[(E^x + 1)/(E^x - 1), x -> -Infinity]").unwrap(),
      "-1"
    );
    // General bases c^x: the larger base dominates (and the giant exact
    // integer 3^1000000 is avoided so this no longer hangs).
    assert_eq!(
      interpret("Limit[(3^x + 2^x)/3^x, x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(interpret("Limit[2^x/3^x, x -> Infinity]").unwrap(), "0");
    assert_eq!(
      interpret("Limit[3^x/2^x, x -> Infinity]").unwrap(),
      "Infinity"
    );
  }

  // Rational-function limits at infinity whose value is a non-integer rational
  // (the ratio of leading coefficients) are now recognized.
  #[test]
  fn limit_rational_function_at_infinity() {
    assert_eq!(
      interpret("Limit[(x^2 + 1)/(2 x^2 - 3), x -> Infinity]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("Limit[(3 x + 1)/(2 x - 5), x -> Infinity]").unwrap(),
      "3/2"
    );
    assert_eq!(
      interpret("Limit[(5 x^2 - x)/(3 x^2 + 2), x -> Infinity]").unwrap(),
      "5/3"
    );
    assert_eq!(
      interpret("Limit[(2 x^3)/(3 x^3 + x), x -> Infinity]").unwrap(),
      "2/3"
    );
    // An irrational limit must not be mis-rounded to a rational.
    assert_eq!(
      interpret("Limit[ArcTan[x], x -> Infinity]").unwrap(),
      "Pi/2"
    );
  }

  #[test]
  fn limit_sqrt_at_infinity() {
    assert_eq!(
      interpret("Limit[Sqrt[x], x -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Limit[Sqrt[x] + 1, x -> Infinity]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn limit_fractional_power_at_infinity() {
    assert_eq!(
      interpret("Limit[x^(1/3), x -> Infinity]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn limit_nested_and_scaled_log_at_infinity() {
    assert_eq!(
      interpret("Limit[Log[Log[x]], x -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Limit[Log[2 x], x -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Limit[Log[x]^2, x -> Infinity]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn limit_log_over_power_decays() {
    // A power of x dominates any logarithm: Log[x]/x^p -> 0 for p > 0.
    assert_eq!(
      interpret("Limit[Log[x]/Sqrt[x], x -> Infinity]").unwrap(),
      "0"
    );
    assert_eq!(interpret("Limit[Log[x]^3/x, x -> Infinity]").unwrap(), "0");
    assert_eq!(
      interpret("Limit[Log[x]^2/Sqrt[x], x -> Infinity]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Limit[Log[x]/x^(1/3), x -> Infinity]").unwrap(),
      "0"
    );
  }

  #[test]
  fn limit_conjugate_difference() {
    // Sqrt[A] - Sqrt[B] (a polynomial term counting as Sqrt[p^2]) at infinity.
    assert_eq!(
      interpret("Limit[Sqrt[x^2 + x] - x, x -> Infinity]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("Limit[Sqrt[x^2 + 3 x] - x, x -> Infinity]").unwrap(),
      "3/2"
    );
    assert_eq!(
      interpret("Limit[x - Sqrt[x^2 - x], x -> Infinity]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("Limit[Sqrt[4 x^2 + x] - 2 x, x -> Infinity]").unwrap(),
      "1/4"
    );
    // Degree-1 radicands: the difference decays to 0.
    assert_eq!(
      interpret("Limit[Sqrt[n + 1] - Sqrt[n], n -> Infinity]").unwrap(),
      "0"
    );
  }

  #[test]
  fn limit_power_over_log_diverges() {
    // Dually, x^p / Log[x] -> Infinity.
    assert_eq!(
      interpret("Limit[x/Log[x], x -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Limit[Sqrt[x]/Log[x], x -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Limit[-x/Log[x], x -> Infinity]").unwrap(),
      "-Infinity"
    );
  }

  #[test]
  fn limit_negated_log_at_infinity() {
    assert_eq!(
      interpret("Limit[-Log[x], x -> Infinity]").unwrap(),
      "-Infinity"
    );
  }

  #[test]
  fn limit_mixed_growth_defers_to_numeric() {
    // Indeterminate Infinity - Infinity forms are left to the numeric path,
    // which resolves them by the dominant term.
    assert_eq!(
      interpret("Limit[Log[x] - x, x -> Infinity]").unwrap(),
      "-Infinity"
    );
    assert_eq!(
      interpret("Limit[x - Log[x], x -> Infinity]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn limit_simple_pole_stays_indeterminate() {
    // ComplexInfinity, not a signed Infinity: the two sides disagree.
    assert_eq!(interpret("Limit[1/x, x -> 0]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Limit[1/x^3, x -> 0]").unwrap(), "Indeterminate");
  }

  // Functions that stay symbolic at an exact integer argument (ArcCot,
  // ArcCoth) but evaluate under N[...]; the numeric limit heuristic now
  // falls back to N so these resolve.
  #[test]
  fn limit_arccot_at_infinity() {
    assert_eq!(interpret("Limit[ArcCot[x], x -> Infinity]").unwrap(), "0");
    assert_eq!(interpret("Limit[ArcCot[x], x -> -Infinity]").unwrap(), "0");
  }

  #[test]
  fn limit_arccoth_at_infinity() {
    assert_eq!(interpret("Limit[ArcCoth[x], x -> Infinity]").unwrap(), "0");
  }

  // A function with a known finite value at Infinity is resolved by direct
  // substitution. Regression: Limit[HarmonicNumber[n, 2], n -> Infinity] used
  // to fall into the numeric fallback and hang summing ~10^7 exact terms;
  // it now resolves to Zeta[2] = Pi^2/6 immediately.
  #[test]
  fn limit_harmonic_number_at_infinity() {
    assert_eq!(
      interpret("Limit[HarmonicNumber[n, 2], n -> Infinity]").unwrap(),
      "Pi^2/6"
    );
    assert_eq!(
      interpret("Limit[HarmonicNumber[n], n -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("DiscreteLimit[Sum[1/k^2, {k, 1, n}], n -> Infinity]").unwrap(),
      "Pi^2/6"
    );
  }

  // Reciprocals of slowly-diverging forms decay to 0 (and sums of those with
  // constants tend to the constant part) — detected structurally because the
  // numeric path's threshold misses the slow decay.
  #[test]
  fn limit_reciprocal_log_decays_to_zero() {
    assert_eq!(interpret("Limit[1/Log[x], x -> Infinity]").unwrap(), "0");
    assert_eq!(interpret("Limit[1/Log[x]^2, x -> Infinity]").unwrap(), "0");
    assert_eq!(
      interpret("Limit[1/Log[Log[x]], x -> Infinity]").unwrap(),
      "0"
    );
  }

  #[test]
  fn limit_reciprocal_sqrt_decays_to_zero() {
    assert_eq!(interpret("Limit[1/Sqrt[x], x -> Infinity]").unwrap(), "0");
    assert_eq!(interpret("Limit[1/x^(1/3), x -> Infinity]").unwrap(), "0");
  }

  #[test]
  fn limit_scaled_reciprocal_decays_to_zero() {
    assert_eq!(interpret("Limit[2/Log[x], x -> Infinity]").unwrap(), "0");
  }

  #[test]
  fn limit_constant_plus_decaying_term() {
    assert_eq!(
      interpret("Limit[1 + 1/Log[x], x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Limit[5 - 3/Sqrt[x], x -> Infinity]").unwrap(),
      "5"
    );
  }

  #[test]
  fn limit_divergent_plus_decaying_still_diverges() {
    // The divergent term dominates; decay detection must not hijack this.
    assert_eq!(
      interpret("Limit[x + 1/Log[x], x -> Infinity]").unwrap(),
      "Infinity"
    );
  }

  // 0 * Infinity indeterminate products at a finite point, resolved by
  // rewriting as an Infinity/Infinity quotient and applying L'Hopital.
  #[test]
  fn limit_x_log_x() {
    assert_eq!(interpret("Limit[x Log[x], x -> 0]").unwrap(), "0");
  }

  #[test]
  fn limit_x_squared_log_x() {
    assert_eq!(interpret("Limit[x^2 Log[x], x -> 0]").unwrap(), "0");
  }

  #[test]
  fn limit_sqrt_x_log_x() {
    assert_eq!(interpret("Limit[Sqrt[x] Log[x], x -> 0]").unwrap(), "0");
  }

  #[test]
  fn limit_x_log_x_squared() {
    // Iterated logarithm power: requires recursive L'Hopital.
    assert_eq!(interpret("Limit[x Log[x]^2, x -> 0]").unwrap(), "0");
  }

  #[test]
  fn limit_sin_x_log_x() {
    assert_eq!(interpret("Limit[Sin[x] Log[x], x -> 0]").unwrap(), "0");
  }

  #[test]
  fn limit_x_cot_x() {
    // x -> 0, Cot[x] -> Infinity; the product tends to 1.
    assert_eq!(interpret("Limit[x Cot[x], x -> 0]").unwrap(), "1");
  }

  #[test]
  fn limit_product_zero_times_zero_unaffected() {
    // Both factors -> 0 (not a 0*Infinity form): stays 0.
    assert_eq!(interpret("Limit[x Sin[x], x -> 0]").unwrap(), "0");
  }

  #[test]
  fn limit_compound_interest() {
    assert_eq!(interpret("Limit[(1 + 1/n)^n, n -> Infinity]").unwrap(), "E");
  }

  // The generalized e-limit holds with a symbolic rate: (1 + a/n)^n -> E^a.
  #[test]
  fn limit_compound_interest_symbolic_rate() {
    assert_eq!(
      interpret("Limit[(1 + a/n)^n, n -> Infinity]").unwrap(),
      "E^a"
    );
    assert_eq!(
      interpret("Limit[(1 + x/n)^n, n -> Infinity]").unwrap(),
      "E^x"
    );
    // Numeric rates still resolve.
    assert_eq!(
      interpret("Limit[(1 + 2/n)^n, n -> Infinity]").unwrap(),
      "E^2"
    );
  }

  #[test]
  fn limit_compound_interest_general() {
    assert_eq!(
      interpret("Limit[(1 + 2/n)^n, n -> Infinity]").unwrap(),
      "E^2"
    );
  }

  #[test]
  fn limit_one_over_n() {
    assert_eq!(interpret("Limit[1/n, n -> Infinity]").unwrap(), "0");
  }

  #[test]
  fn limit_n_to_infinity() {
    assert_eq!(interpret("Limit[n, n -> Infinity]").unwrap(), "Infinity");
  }

  #[test]
  fn limit_one_over_x_at_zero_from_above() {
    assert_eq!(
      interpret(r#"Limit[1/x, x -> 0, Direction -> "FromAbove"]"#).unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn limit_one_over_x_at_zero_from_below() {
    assert_eq!(
      interpret(r#"Limit[1/x, x -> 0, Direction -> "FromBelow"]"#).unwrap(),
      "-Infinity"
    );
  }

  #[test]
  fn limit_one_over_x_at_zero_no_direction() {
    // Without direction, 1/x at 0 is indeterminate (different from left and right)
    assert_eq!(interpret("Limit[1/x, x -> 0]").unwrap(), "Indeterminate");
  }

  #[test]
  fn limit_sin_x_over_x_no_warnings() {
    clear_state();
    // Limit[Sin[x]/x, x -> 0] should not emit Power::infy warnings
    // during its internal trial substitution
    let result = interpret_with_stdout("Limit[Sin[x]/x, x -> 0]").unwrap();
    assert_eq!(result.result, "1");
    assert!(
      result.warnings.is_empty(),
      "Expected no warnings but got: {:?}",
      result.warnings
    );
  }

  #[test]
  fn limit_lhopital_x2_minus_1_over_x_minus_1() {
    assert_eq!(interpret("Limit[(x^2 - 1)/(x - 1), x -> 1]").unwrap(), "2");
  }

  #[test]
  fn limit_one_over_x_squared_at_zero() {
    // 1/x^2 -> Infinity from both sides, so no direction needed
    assert_eq!(interpret("Limit[1/x^2, x -> 0]").unwrap(), "Infinity");
  }

  #[test]
  fn limit_one_over_x_squared_from_above() {
    assert_eq!(
      interpret(r#"Limit[1/x^2, x -> 0, Direction -> "FromAbove"]"#).unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn limit_sqrt_x_at_zero_from_above() {
    assert_eq!(
      interpret(r#"Limit[Sqrt[x], x -> 0, Direction -> "FromAbove"]"#).unwrap(),
      "0"
    );
  }

  #[test]
  fn limit_log_x_at_zero_from_above() {
    assert_eq!(
      interpret(r#"Limit[Log[x], x -> 0, Direction -> "FromAbove"]"#).unwrap(),
      "-Infinity"
    );
  }

  #[test]
  fn limit_exp_neg_one_over_x_from_above() {
    assert_eq!(
      interpret(r#"Limit[Exp[-1/x], x -> 0, Direction -> "FromAbove"]"#)
        .unwrap(),
      "0"
    );
  }

  #[test]
  fn limit_exp_neg_one_over_x_from_below() {
    assert_eq!(
      interpret(r#"Limit[Exp[-1/x], x -> 0, Direction -> "FromBelow"]"#)
        .unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn limit_direction_numeric_from_below() {
    // Direction -> 1 means from below (from the left)
    assert_eq!(
      interpret("Limit[1/x, x -> 0, Direction -> 1]").unwrap(),
      "-Infinity"
    );
  }

  #[test]
  fn limit_direction_numeric_from_above() {
    // Direction -> -1 means from above (from the right)
    assert_eq!(
      interpret("Limit[1/x, x -> 0, Direction -> -1]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn limit_piecewise_from_below() {
    assert_eq!(
      interpret(
        "f[x_] := Piecewise[{{x, x < -1}, {x^2, x >= -1}}]; \
         Limit[f[x], x -> -1, Direction -> 1]"
      )
      .unwrap(),
      "-1"
    );
  }

  #[test]
  fn limit_piecewise_from_above() {
    assert_eq!(
      interpret(
        "f[x_] := Piecewise[{{x, x < -1}, {x^2, x >= -1}}]; \
         Limit[f[x], x -> -1, Direction -> -1]"
      )
      .unwrap(),
      "1"
    );
  }

  #[test]
  fn limit_piecewise_two_sided_indeterminate() {
    // Two-sided limit at a discontinuity should be Indeterminate
    assert_eq!(
      interpret(
        "f[x_] := Piecewise[{{x, x < -1}, {x^2, x >= -1}}]; \
         Limit[f[x], x -> -1]"
      )
      .unwrap(),
      "Indeterminate"
    );
  }

  #[test]
  fn limit_piecewise_continuous_point() {
    // At a point where both branches agree, the limit should exist
    assert_eq!(
      interpret(
        "g[x_] := Piecewise[{{x^2, x < 0}, {x, x >= 0}}]; \
         Limit[g[x], x -> 0]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn limit_arctan_at_infinity() {
    assert_eq!(
      interpret("Limit[ArcTan[x], x -> Infinity]").unwrap(),
      "Pi/2"
    );
  }

  #[test]
  fn limit_arctan_at_negative_infinity() {
    assert_eq!(
      interpret("Limit[ArcTan[x], x -> -Infinity]").unwrap(),
      "-1/2*Pi"
    );
  }

  #[test]
  fn limit_negative_infinity_convergence() {
    // Limit[1/x, x -> -Infinity] = 0
    assert_eq!(interpret("Limit[1/x, x -> -Infinity]").unwrap(), "0");
  }

  #[test]
  fn limit_exp_minus_1_over_x() {
    // L'Hôpital for 0/0 form in canonical Times[Power[x,-1],...] form
    assert_eq!(interpret("Limit[(E^x - 1)/x, x -> 0]").unwrap(), "1");
  }

  #[test]
  fn limit_log_1_plus_x_over_x() {
    assert_eq!(interpret("Limit[Log[1 + x]/x, x -> 0]").unwrap(), "1");
  }

  #[test]
  fn limit_1_minus_cos_over_x_squared() {
    // Requires two applications of L'Hôpital's rule
    assert_eq!(interpret("Limit[(1 - Cos[x])/x^2, x -> 0]").unwrap(), "1/2");
  }

  #[test]
  fn limit_exp_minus_1_minus_x_over_x_squared() {
    assert_eq!(
      interpret("Limit[(E^x - 1 - x)/x^2, x -> 0]").unwrap(),
      "1/2"
    );
  }

  #[test]
  fn discrete_limit_symbolic_stays_unevaluated() {
    // DiscreteLimit on a symbolic `f[n]` has no obvious closed form, so both
    // Woxi and wolframscript leave it unevaluated (mathics returns
    // f[Infinity] — a mathics-specific simplification we deliberately do
    // NOT apply).
    assert_eq!(
      interpret("DiscreteLimit[f[n], n -> Infinity]").unwrap(),
      "DiscreteLimit[f[n], n -> Infinity]"
    );
  }

  #[test]
  fn discrete_limit_rational_at_infinity() {
    // For rational sequences where Limit succeeds, DiscreteLimit returns
    // the same value (matches wolframscript).
    assert_eq!(
      interpret("DiscreteLimit[n/(n + 1), n -> Infinity]").unwrap(),
      "1"
    );
  }
  #[test]
  fn limit_factors_out_constants_at_infinity() {
    // Limit[a*f(n), n -> Infinity] should pull `a` (free of n) out of
    // the limit. wolframscript reduces this to `a` (since n/(n+2) -> 1).
    assert_eq!(interpret("Limit[a*n/(n + 2), n -> Infinity]").unwrap(), "a");
  }
  #[test]
  fn discrete_limit_multivar_at_infinity() {
    // DiscreteLimit applied to a 2-variable expression with iterated
    // substitutions {m -> Inf, n -> Inf} should reduce to E^(-1).
    // The outer limit pulls n/(n+2) -> 1; the inner pulls
    // E^(-m/(m+1)) -> E^(-1).
    assert_eq!(
      interpret(
        "DiscreteLimit[(n/(n + 2)) E^(-m/(m + 1)), {m -> Infinity, n -> Infinity}]"
      )
      .unwrap(),
      "E^(-1)"
    );
  }

  // ─── Bounded oscillating sums at infinity → Interval ────────────────
  //
  // When the limit at infinity is undefined but the expression is a sum
  // of trig terms whose polynomial arguments have *different* degrees
  // in the limit variable, the accumulation set densely fills
  // [-bound, bound] where `bound` = Σ|coefficients|. wolframscript
  // returns the closed Interval; sums of trig terms whose arguments all
  // have the same polynomial degree stay Indeterminate.

  #[test]
  fn osc_sum_sin_x_plus_sin_x2() {
    // Audit case.
    assert_eq!(
      interpret("Limit[Sin[x] + Sin[x^2], x -> Infinity]").unwrap(),
      "Interval[{-2, 2}]"
    );
  }

  #[test]
  fn osc_sum_cos_x_plus_cos_x2() {
    assert_eq!(
      interpret("Limit[Cos[x] + Cos[x^2], x -> Infinity]").unwrap(),
      "Interval[{-2, 2}]"
    );
  }

  #[test]
  fn osc_sum_mixed_sin_cos() {
    assert_eq!(
      interpret("Limit[Sin[x] + Cos[x^2], x -> Infinity]").unwrap(),
      "Interval[{-2, 2}]"
    );
  }

  #[test]
  fn osc_sum_three_terms_distinct_degrees() {
    assert_eq!(
      interpret("Limit[Sin[x] + Sin[x^2] + Sin[x^3], x -> Infinity]").unwrap(),
      "Interval[{-3, 3}]"
    );
  }

  #[test]
  fn osc_sum_three_terms_same_degree_pair_then_distinct() {
    // Two same-degree terms get "broken" by a third at a different degree;
    // the bound is the literal count of trig summands.
    assert_eq!(
      interpret("Limit[Sin[x] + Cos[x] + Sin[x^2], x -> Infinity]").unwrap(),
      "Interval[{-3, 3}]"
    );
  }

  #[test]
  fn osc_sum_with_coefficients() {
    assert_eq!(
      interpret("Limit[2*Sin[x] + Sin[x^2], x -> Infinity]").unwrap(),
      "Interval[{-3, 3}]"
    );
    assert_eq!(
      interpret("Limit[3*Sin[x] + Sin[x^2], x -> Infinity]").unwrap(),
      "Interval[{-4, 4}]"
    );
  }

  // Counterexample: all trig args at the same polynomial degree → stays
  // Indeterminate (matches wolframscript).
  #[test]
  fn osc_sum_same_degree_stays_indeterminate() {
    assert_eq!(
      interpret("Limit[Sin[x] + Cos[x], x -> Infinity]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Limit[Sin[x] + Sin[2*x], x -> Infinity]").unwrap(),
      "Indeterminate"
    );
  }

  // Limit[-f] peels to -Limit[f] so the exact quotient paths apply
  // instead of the low-accuracy numeric fallback
  // (wolframscript-verified).
  #[test]
  fn minus_wrapper_peels() {
    assert_eq!(
      interpret("Limit[-((Pi - z)/Sin[z]), z -> Pi]").unwrap(),
      "-1"
    );
  }

  // Zeta at 1 and Gamma at nonpositive integers cross their poles via
  // truncated Laurent models; the 0*Infinity strategies previously
  // returned a wrong 0 for the Zeta product (wolframscript-verified).
  #[test]
  fn known_pole_products() {
    assert_eq!(interpret("Limit[(z - 1)*Zeta[z], z -> 1]").unwrap(), "1");
    assert_eq!(
      interpret("Limit[(z + 3)*Gamma[z], z -> -3]").unwrap(),
      "-1/6"
    );
    assert_eq!(
      interpret("Limit[Zeta[z], z -> 1]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Limit[Gamma[z], z -> 0]").unwrap(),
      "Indeterminate"
    );
  }

  // Reciprocal trig heads rewrite to Sin/Cos quotients before a strategy
  // is picked (wolframscript-verified).
  #[test]
  fn reciprocal_trig_limits() {
    assert_eq!(interpret("Limit[x*Cot[x], x -> 0]").unwrap(), "1");
    assert_eq!(interpret("Limit[Cot[x], x -> 0]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Limit[(z + Pi)*Csc[z], z -> -Pi]").unwrap(), "-1");
  }
}

mod residue {
  use super::*;

  #[test]
  fn simple_pole_at_zero() {
    assert_eq!(interpret("Residue[1/z, {z, 0}]").unwrap(), "1");
  }

  #[test]
  fn simple_pole_shifted() {
    assert_eq!(interpret("Residue[1/(z - 2), {z, 2}]").unwrap(), "1");
  }

  #[test]
  fn simple_pole_of_rational() {
    // 1/(z^2-1) has simple poles at ±1, residue 1/2 at z = 1.
    assert_eq!(interpret("Residue[1/(z^2 - 1), {z, 1}]").unwrap(), "1/2");
  }

  #[test]
  fn removable_singularity_is_simple_pole() {
    // Sin[z]/z^2 = 1/z - z/6 + ... — a simple pole with residue 1.
    assert_eq!(interpret("Residue[Sin[z]/z^2, {z, 0}]").unwrap(), "1");
  }

  #[test]
  fn double_pole_residue_zero() {
    // 1/z^2 has no 1/z term, so the residue is 0.
    assert_eq!(interpret("Residue[1/z^2, {z, 0}]").unwrap(), "0");
  }

  #[test]
  fn higher_order_pole() {
    // Exp[z]/z^3 = (1 + z + z^2/2 + ...)/z^3, coefficient of 1/z is 1/2.
    assert_eq!(interpret("Residue[Exp[z]/z^3, {z, 0}]").unwrap(), "1/2");
  }

  #[test]
  fn second_order_pole_with_numerator() {
    assert_eq!(
      interpret("Residue[(z + 1)/(z - 1)^2, {z, 1}]").unwrap(),
      "1"
    );
  }

  #[test]
  fn regular_point_residue_zero() {
    // No singularity at z = 0, so the residue is 0.
    assert_eq!(interpret("Residue[z^2, {z, 0}]").unwrap(), "0");
  }

  #[test]
  fn cotangent_residue() {
    assert_eq!(interpret("Residue[Cot[z], {z, 0}]").unwrap(), "1");
  }

  #[test]
  fn complex_pole() {
    // 1/(z^2+1) has poles at ±I; residue at z = I is -I/2.
    assert_eq!(interpret("Residue[1/(z^2 + 1), {z, I}]").unwrap(), "-1/2*I");
  }

  #[test]
  fn symbolic_pole_location() {
    assert_eq!(interpret("Residue[1/(z - a), {z, a}]").unwrap(), "1");
  }

  #[test]
  fn symbolic_double_pole_residue_zero() {
    assert_eq!(interpret("Residue[b/(z - a)^2, {z, a}]").unwrap(), "0");
  }

  #[test]
  fn quartic_simple_pole() {
    assert_eq!(interpret("Residue[1/(z^4 - 1), {z, 1}]").unwrap(), "1/4");
  }

  #[test]
  fn complex_pole_with_numerator() {
    assert_eq!(interpret("Residue[z/(z^2 + 1), {z, I}]").unwrap(), "1/2");
  }

  // Essential singularities: the pole-order limit loop is invalid there
  // (z*Sin[1/z] -> 0 is a bounded-oscillation limit, not the residue);
  // the Laurent coefficient comes from the z -> z0 + 1/w substitution
  // (all wolframscript-verified).
  #[test]
  fn essential_singularity_residues() {
    assert_eq!(interpret("Residue[Exp[1/z], {z, 0}]").unwrap(), "1");
    assert_eq!(interpret("Residue[Exp[2/z], {z, 0}]").unwrap(), "2");
    assert_eq!(interpret("Residue[z*Exp[1/z], {z, 0}]").unwrap(), "1/2");
    assert_eq!(interpret("Residue[Sin[1/z], {z, 0}]").unwrap(), "1");
    assert_eq!(interpret("Residue[Exp[1/z^2], {z, 0}]").unwrap(), "0");
    assert_eq!(interpret("Residue[Cos[1/z]/z, {z, 0}]").unwrap(), "1");
    assert_eq!(interpret("Residue[z^2*Sin[1/z], {z, 0}]").unwrap(), "-1/6");
    assert_eq!(interpret("Residue[Exp[1/z] + 1/z, {z, 0}]").unwrap(), "2");
    assert_eq!(interpret("Residue[Cosh[1/z]*z, {z, 0}]").unwrap(), "1/2");
  }

  // Gamma has simple poles at nonpositive integers with residue
  // (-1)^n/n!, handled via a truncated Laurent model
  // (wolframscript-verified).
  #[test]
  fn gamma_pole_residues() {
    assert_eq!(interpret("Residue[Gamma[z], {z, 0}]").unwrap(), "1");
    assert_eq!(interpret("Residue[Gamma[z], {z, -1}]").unwrap(), "-1");
    assert_eq!(interpret("Residue[Gamma[z], {z, -3}]").unwrap(), "-1/6");
    assert_eq!(interpret("Residue[Gamma[z], {z, -4}]").unwrap(), "1/24");
    assert_eq!(
      interpret("Residue[Gamma[z]/z, {z, 0}]").unwrap(),
      "-EulerGamma"
    );
    assert_eq!(
      interpret("Residue[Gamma[z]/z^2, {z, 0}]").unwrap(),
      "(6*EulerGamma^2 + Pi^2)/12"
    );
    // A Gamma model times another pole at a NONZERO point hits a
    // pathologically slow Simplify blowup (PolyGamma constants over
    // non-monomial pole quotients), so it stays unevaluated for now
    // (wolframscript: -1 + EulerGamma).
    assert_eq!(
      interpret("Residue[Gamma[z]/(z + 1), {z, -1}]").unwrap(),
      "Residue[Gamma[z]/(1 + z), {z, -1}]"
    );
  }

  // Zeta has a simple pole at 1 with residue 1; the wrong value 0 came
  // from Limit mishandling the 0*Infinity product (regression:
  // differential audit 2026-07-10, wolframscript-verified).
  #[test]
  fn zeta_pole_residues() {
    assert_eq!(interpret("Residue[Zeta[z], {z, 1}]").unwrap(), "1");
    assert_eq!(interpret("Residue[Zeta[z]/z, {z, 1}]").unwrap(), "1");
    assert_eq!(interpret("Residue[2*Zeta[z], {z, 1}]").unwrap(), "2");
    assert_eq!(
      interpret("Residue[Zeta[z]/(z - 1), {z, 1}]").unwrap(),
      "EulerGamma"
    );
    assert_eq!(
      interpret("Residue[Zeta[z]/(z - 1)^2, {z, 1}]").unwrap(),
      "-StieltjesGamma[1]"
    );
  }

  // Reciprocal trig at shifted poles: Simplify turns (z-Pi)/Sin[z] into
  // Csc forms that the limit only resolved numerically
  // (wolframscript-verified).
  #[test]
  fn reciprocal_trig_shifted_poles() {
    assert_eq!(interpret("Residue[1/Sin[z], {z, 0}]").unwrap(), "1");
    assert_eq!(interpret("Residue[1/Sin[z], {z, Pi}]").unwrap(), "-1");
    assert_eq!(interpret("Residue[1/Sin[z], {z, -Pi}]").unwrap(), "-1");
    assert_eq!(interpret("Residue[1/Sin[z], {z, 2*Pi}]").unwrap(), "1");
    assert_eq!(interpret("Residue[Csc[z], {z, Pi}]").unwrap(), "-1");
    assert_eq!(interpret("Residue[Tan[z], {z, Pi/2}]").unwrap(), "-1");
    assert_eq!(interpret("Residue[Sec[z], {z, Pi/2}]").unwrap(), "-1");
    assert_eq!(interpret("Residue[Cot[z], {z, Pi}]").unwrap(), "1");
    assert_eq!(interpret("Residue[1/Sin[z]^2, {z, 0}]").unwrap(), "0");
  }

  // Analytic-function residue via the Laurent picture: f[z]/z at 0.
  #[test]
  fn function_over_z_gives_value_at_zero() {
    assert_eq!(interpret("Residue[f[z]/z, {z, 0}]").unwrap(), "f[0]");
  }
}

mod inverse_series {
  use super::*;

  #[test]
  fn arcsin_from_sin() {
    // Reversion of Sin gives the ArcSin series x + x^3/6 + 3 x^5/40.
    assert_eq!(
      interpret("InverseSeries[Series[Sin[x], {x, 0, 5}]]").unwrap(),
      "SeriesData[x, 0, {1, 0, 1/6, 0, 3/40}, 1, 6, 1]"
    );
  }

  #[test]
  fn log1p_from_expm1() {
    // Reversion of Exp[x]-1 gives Log[1+x] = x - x^2/2 + x^3/3 - x^4/4.
    assert_eq!(
      interpret("InverseSeries[Series[Exp[x] - 1, {x, 0, 4}]]").unwrap(),
      "SeriesData[x, 0, {1, -1/2, 1/3, -1/4}, 1, 5, 1]"
    );
  }

  #[test]
  fn arctan_from_tan_trims_trailing_zero() {
    // Reversion of Tan gives ArcTan; the order-6 term is 0 and is dropped
    // while the truncation order (nmax = 7) is preserved.
    assert_eq!(
      interpret("InverseSeries[Series[Tan[x], {x, 0, 6}]]").unwrap(),
      "SeriesData[x, 0, {1, 0, -1/3, 0, 1/5}, 1, 7, 1]"
    );
  }

  #[test]
  fn polynomial_reversion_catalan() {
    assert_eq!(
      interpret("InverseSeries[Series[x + x^2, {x, 0, 5}]]").unwrap(),
      "SeriesData[x, 0, {1, -1, 2, -5, 14}, 1, 6, 1]"
    );
  }

  #[test]
  fn leading_coefficient_not_one() {
    assert_eq!(
      interpret("InverseSeries[Series[2 x + 3 x^2, {x, 0, 4}]]").unwrap(),
      "SeriesData[x, 0, {1/2, -3/8, 9/16, -135/128}, 1, 5, 1]"
    );
  }

  #[test]
  fn two_arg_form_renames_variable() {
    assert_eq!(
      interpret("InverseSeries[Series[Sin[x], {x, 0, 5}], y]").unwrap(),
      "SeriesData[y, 0, {1, 0, 1/6, 0, 3/40}, 1, 6, 1]"
    );
  }

  #[test]
  fn normal_of_inverse_series() {
    assert_eq!(
      interpret("Normal[InverseSeries[Series[Sin[x], {x, 0, 5}]]]").unwrap(),
      "x + x^3/6 + (3*x^5)/40"
    );
  }
}

mod compose_series {
  use super::*;

  #[test]
  fn exp_of_sin() {
    assert_eq!(
      interpret(
        "ComposeSeries[Series[Exp[x], {x, 0, 3}], Series[Sin[x], {x, 0, 3}]]"
      )
      .unwrap(),
      "SeriesData[x, 0, {1, 1, 1/2}, 0, 4, 1]"
    );
  }

  #[test]
  fn exp_of_polynomial() {
    assert_eq!(
      interpret(
        "ComposeSeries[Series[Exp[y], {y, 0, 4}], Series[x + x^2, {x, 0, 4}]]"
      )
      .unwrap(),
      "SeriesData[x, 0, {1, 1, 3/2, 7/6, 25/24}, 0, 5, 1]"
    );
  }

  #[test]
  fn geometric_of_square_truncates_by_outer() {
    // Inner has nmin = 2; result order M = nmin2 + nmax1 - 1 = 2 + 3 - 1 = 4.
    assert_eq!(
      interpret(
        "ComposeSeries[Series[1/(1-y), {y, 0, 2}], Series[x^2, {x, 0, 5}]]"
      )
      .unwrap(),
      "SeriesData[x, 0, {1, 0, 1}, 0, 4, 1]"
    );
  }

  #[test]
  fn truncation_capped_by_inner_accuracy() {
    // Outer is known to high order but the inner Sin is only known to order 2,
    // so the result is capped at the inner truncation (nmax2 = 3).
    assert_eq!(
      interpret(
        "ComposeSeries[Series[1/(1-y), {y, 0, 5}], Series[Sin[x], {x, 0, 2}]]"
      )
      .unwrap(),
      "SeriesData[x, 0, {1, 1, 1}, 0, 3, 1]"
    );
  }

  #[test]
  fn outer_with_no_constant_term() {
    assert_eq!(
      interpret(
        "ComposeSeries[Series[Log[1+y], {y, 0, 4}], Series[x + x^3, {x, 0, 4}]]"
      )
      .unwrap(),
      "SeriesData[x, 0, {1, -1/2, 4/3, -5/4}, 1, 5, 1]"
    );
  }

  #[test]
  fn nary_composition() {
    assert_eq!(
      interpret(
        "ComposeSeries[Series[Exp[x], {x, 0, 3}], \
         Series[Sin[y], {y, 0, 3}], Series[z^1, {z, 0, 3}]]"
      )
      .unwrap(),
      "SeriesData[z, 0, {1, 1, 1/2}, 0, 4, 1]"
    );
  }

  #[test]
  fn symbolic_outer_coefficients() {
    assert_eq!(
      interpret(
        "ComposeSeries[Series[f[y], {y, 0, 3}], Series[x + x^2, {x, 0, 3}]]"
      )
      .unwrap(),
      "SeriesData[x, 0, {f[0], Derivative[1][f][0], \
       Derivative[1][f][0] + Derivative[2][f][0]/2, \
       Derivative[2][f][0] + Derivative[3][f][0]/6}, 0, 4, 1]"
    );
  }
}

mod pade_approximant {
  use super::*;

  #[test]
  fn exp_two_two() {
    assert_eq!(
      interpret("PadeApproximant[Exp[x], {x, 0, {2, 2}}]").unwrap(),
      "(1 + x/2 + x^2/12)/(1 - x/2 + x^2/12)"
    );
  }

  #[test]
  fn exp_one_one() {
    assert_eq!(
      interpret("PadeApproximant[Exp[x], {x, 0, {1, 1}}]").unwrap(),
      "(1 + x/2)/(1 - x/2)"
    );
  }

  #[test]
  fn single_order_spec_is_diagonal() {
    // PadeApproximant[f, {x, x0, n}] is the diagonal [n/n] approximant,
    // equivalent to PadeApproximant[f, {x, x0, {n, n}}].
    assert_eq!(
      interpret("PadeApproximant[Exp[x], {x, 0, 2}]").unwrap(),
      "(1 + x/2 + x^2/12)/(1 - x/2 + x^2/12)"
    );
    assert_eq!(
      interpret("PadeApproximant[Sin[x], {x, 0, 4}]").unwrap(),
      "(x - (31*x^3)/294)/(1 + (3*x^2)/49 + (11*x^4)/5880)"
    );
  }

  #[test]
  fn exp_three_two_unequal_degrees() {
    assert_eq!(
      interpret("PadeApproximant[Exp[x], {x, 0, {3, 2}}]").unwrap(),
      "(1 + (3*x)/5 + (3*x^2)/20 + x^3/60)/(1 - (2*x)/5 + x^2/20)"
    );
  }

  #[test]
  fn cosine_even_function() {
    assert_eq!(
      interpret("PadeApproximant[Cos[x], {x, 0, {2, 2}}]").unwrap(),
      "(1 - (5*x^2)/12)/(1 + x^2/12)"
    );
  }

  #[test]
  fn log_with_zero_constant_term() {
    assert_eq!(
      interpret("PadeApproximant[Log[1 + x], {x, 0, {2, 2}}]").unwrap(),
      "(x + x^2/2)/(1 + x + x^2/6)"
    );
  }

  #[test]
  fn sqrt_rational_coefficients() {
    assert_eq!(
      interpret("PadeApproximant[Sqrt[1 + x], {x, 0, {1, 1}}]").unwrap(),
      "(1 + (3*x)/4)/(1 + x/4)"
    );
  }

  #[test]
  fn arctan_three_two() {
    assert_eq!(
      interpret("PadeApproximant[ArcTan[x], {x, 0, {3, 2}}]").unwrap(),
      "(x + (4*x^3)/15)/(1 + (3*x^2)/5)"
    );
  }

  #[test]
  fn zero_denominator_degree_is_taylor_polynomial() {
    assert_eq!(
      interpret("PadeApproximant[Exp[x], {x, 0, {2, 0}}]").unwrap(),
      "1 + x + x^2/2"
    );
  }

  #[test]
  fn degenerate_rational_input_stays_unevaluated() {
    // The denominator system is singular for an already-rational function;
    // Woxi leaves it unevaluated rather than guessing the minimal-degree form.
    assert_eq!(
      interpret("PadeApproximant[1/(1 - x), {x, 0, {2, 2}}]").unwrap(),
      "PadeApproximant[(1 - x)^(-1), {x, 0, {2, 2}}]"
    );
  }
}

mod nintegrate {
  use super::*;

  // A symmetric range is folded onto its right half (even-odd
  // subdivision). The first wide panel over {-20, 20} only sampled the
  // zero at the center of these peaks and accepted 0 as converged.
  #[test]
  fn symmetric_range_with_zero_at_center() {
    assert_eq!(
      interpret(
        "Round[NIntegrate[x^2 Exp[-x^2], {x, -20, 20}] - Sqrt[Pi]/2, 10^-8]"
      )
      .unwrap(),
      "0"
    );
    assert_eq!(
      interpret(
        "Round[NIntegrate[x^2 (1 + x) Exp[-x^2], {x, -20, 20}] - \
         Sqrt[Pi]/2, 10^-8]"
      )
      .unwrap(),
      "0"
    );
    // Mixed harmonic-oscillator states: <x^2> = (1 - c^2) 5/2 + c^2 7/2.
    assert_eq!(
      interpret(
        "phi[x_, n_] := Pi^(-1/4)/Sqrt[2^n n!] HermiteH[n, x] Exp[-x^2/2]; \
         psi[x_] := Sqrt[1 - 0.36] phi[x, 2] + 0.6 Exp[0.6 I] phi[x, 3]; \
         Round[Chop[NIntegrate[x^2 psi[x] Conjugate[psi[x]], {x, -20, 20}]] \
         - 2.86, 10^-8]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn odd_integrand_over_symmetric_range() {
    assert_eq!(
      interpret("NIntegrate[x^3 Exp[-x^2], {x, -20, 20}]").unwrap(),
      "0."
    );
    assert_eq!(interpret("NIntegrate[Sin[x], {x, -1, 1}]").unwrap(), "0.");
  }

  // A complex constant factor with a zero imaginary part still makes
  // every sample complex, so the parts are integrated separately.
  #[test]
  fn complex_samples_with_zero_imaginary_part() {
    assert_eq!(
      interpret(
        "Round[NIntegrate[x^2 Exp[-x^2] (1 + 0. I), {x, -20, 20}] - \
         Sqrt[Pi]/2, 10^-8]"
      )
      .unwrap(),
      "0"
    );
  }

  // Infinite ranges are integrated with adaptive Gauss-Kronrod on the
  // mapped interval. Adaptive Simpson accepted oscillating integrands
  // (Hermite polynomials under a Gaussian) too early, e.g. giving 0.0011
  // instead of E^-2 2^8/8! = 0.00086 for a displaced-oscillator overlap.
  #[test]
  fn oscillating_integrand_over_infinite_range() {
    assert_eq!(
      interpret(
        "Table[Round[NIntegrate[E^(-x^2) HermiteH[n, x]^2, \
         {x, -Infinity, Infinity}]/(Sqrt[Pi] 2^n n!), 10^-6], {n, 0, 10}]"
      )
      .unwrap(),
      "{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}"
    );
    assert_eq!(
      interpret(
        "Table[Round[NIntegrate[E^(-(x^2 + (x - 2)^2)/2) HermiteH[m, x - 2], \
         {x, -Infinity, Infinity}]^2/(Pi 2^m m!) - E^-2 2^m/m!, 10^-8], \
         {m, 0, 10}]"
      )
      .unwrap(),
      "{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}"
    );
    // Overlap of the n = 2 and m = 7 states: (2!/7!) E^-2 2^5 L_2^5(2)^2.
    assert_eq!(
      interpret(
        "Round[NIntegrate[E^(-(x^2 + (x - 2)^2)/2) HermiteH[7, x - 2] \
         HermiteH[2, x], {x, -Infinity, Infinity}]^2/(Pi 2^9 7! 2!) - \
         2!/7! E^-2 2^5 LaguerreL[2, 5, 2]^2, 10^-8]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn oscillating_integrand_over_half_infinite_ranges() {
    assert_eq!(
      interpret(
        "Table[Round[NIntegrate[E^-x LaguerreL[n, x]^2, {x, 0, Infinity}], \
         10^-6], {n, 0, 10}]"
      )
      .unwrap(),
      "{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}"
    );
    assert_eq!(
      interpret(
        "Table[Round[NIntegrate[E^x LaguerreL[n, -x]^2, {x, -Infinity, 0}], \
         10^-6], {n, 0, 10}]"
      )
      .unwrap(),
      "{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}"
    );
  }

  // A tail where E^(huge) meets an underflowed factor: the compiled
  // integrand retries the overflow with an unbounded exponent (0, not
  // Infinity times 0), and Gamma far off the real axis underflows instead
  // of turning NaN (Demonstration FittingTheMeixnerDistributionToSP500Returns).
  #[test]
  fn overflowing_factor_times_underflowing_one() {
    assert_eq!(
      interpret("Table[Abs[Gamma[0.414 + I v]]^2, {v, {1000., 1.*^10}}]")
        .unwrap(),
      "{0., 0.}"
    );
    assert_eq!(
      interpret(
        "f[x_] := (2 Cos[-0.0829/2])^(2 0.414) E^((-0.0829 (x - 0.0006))/0.0204) \
         Abs[Gamma[0.414 + (I (x - 0.0006))/0.0204]]^2/(2 Pi 0.0204 Gamma[2 0.414]); \
         Round[NIntegrate[f[x], {x, -Infinity, Infinity}], 10^-8]"
      )
      .unwrap(),
      "1"
    );
  }

  // A second argument that is no range gets NIntegrate::ilim (or ::itraw
  // for a number in the variable slot) and stays unevaluated; it used to
  // stop the evaluation.
  #[test]
  fn invalid_range_messages() {
    for (code, message) in [
      (
        "NIntegrate[x, foo]",
        "NIntegrate::ilim: Invalid integration variable or limit(s) in foo.",
      ),
      (
        "NIntegrate[x, {x, a}]",
        "NIntegrate::ilim: Invalid integration variable or limit(s) in {x, a}.",
      ),
      (
        "NIntegrate[x, {2, 0, 1}]",
        "NIntegrate::itraw: Raw object 2 cannot be used as an iterator.",
      ),
    ] {
      clear_state();
      let r = woxi::interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, code);
      assert_eq!(r.warnings, vec![message.to_string()]);
    }
  }

  // An integrand of plain arithmetic is compiled once to float operations
  // instead of being evaluated as an expression (exact coefficients and all)
  // at every sample; a ParametricPlot of this endpoint-singular integral
  // (Demonstration FisherKolmogoroffEquation) samples it hundreds of times.
  #[test]
  fn compiled_integrand_with_endpoint_singularity() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "Lval[U1_?NumericQ] := 2 NIntegrate[1/Sqrt[U1^2 - U^2 + 2/3 (U^3 - U1^3)], {U, 0, U1}]; \
         Round[10^5 Table[Lval[u], {u, 0.1, 0.9, 0.2}]]"
      )
      .unwrap(),
      "{328426, 364183, 415647, 500595, 702267}"
    );
    assert!(start.elapsed().as_secs() < 5, "took {:?}", start.elapsed());
  }

  #[test]
  fn gauss_rule_data() {
    assert_eq!(
      interpret("NIntegrate`GaussRuleData[2, MachinePrecision]").unwrap(),
      "{{0.21132486540518713, 0.7886751345948129}, \
{0.5000000000000001, 0.5000000000000001}, {}}"
    );
    // The 3-point rule on [0, 1]: (1 -+ Sqrt[3/5])/2 and 1/2, weighted
    // 5/18, 4/9, 5/18.
    assert_eq!(
      interpret(
        "{x, w, e} = NIntegrate`GaussRuleData[3, MachinePrecision]; \
         {Max[Abs[x - {(1 - Sqrt[3/5])/2, 1/2, (1 + Sqrt[3/5])/2}]] < 10^-14, \
         Max[Abs[w - {5/18, 4/9, 5/18}]] < 10^-14, e}"
      )
      .unwrap(),
      "{True, True, {}}"
    );
    assert_eq!(
      interpret(
        "Total[#2 Exp[#1]] & @@ Most[NIntegrate`GaussRuleData[12, \
         MachinePrecision]] - (E - 1) // Abs // # < 10^-14 &"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn gauss_rule_data_needs_a_positive_integer() {
    clear_state();
    assert_eq!(
      interpret("NIntegrate`GaussRuleData[x, MachinePrecision]").unwrap(),
      "$Failed"
    );
    assert!(woxi::get_captured_warnings().iter().any(|w| w
      == "NIntegrate`GaussRuleData::intpm: Positive machine-sized integer \
          expected at position 1 in NIntegrate`GaussRuleData[x, \
          MachinePrecision]."));
  }

  // A non-numeric integrand is reported and left unevaluated, not
  // integrated as zero.
  #[test]
  fn non_numeric_integrand() {
    let result =
      interpret_with_stdout("NIntegrate[Abs[g[x] - 1], {x, -10, 10}]").unwrap();
    assert_eq!(result.result, "NIntegrate[Abs[-1 + g[x]], {x, -10, 10}]");
    assert_eq!(
      result.warnings,
      vec![
        "NIntegrate::inumr: The integrand Abs[-1 + g[x]] has evaluated to \
         non-numerical values for all sampling points in the region with \
         boundaries {{-10, 10}}."
      ]
    );
  }

  // A multi-dimensional integrand with a free symbol is reported once for
  // the whole region and left unevaluated: every inner integral used to
  // fail on its own and the failures were integrated as 0.
  #[test]
  fn non_numeric_multidimensional_integrand() {
    clear_state();
    let result =
      interpret_with_stdout("NIntegrate[x + X + Y, {X, 0, 1}, {Y, 0, 1}]")
        .unwrap();
    assert_eq!(result.result, "NIntegrate[x + X + Y, {X, 0, 1}, {Y, 0, 1}]");
    assert_eq!(
      result.warnings,
      vec![
        "NIntegrate::inumr: The integrand x + X + Y has evaluated to \
         non-numerical values for all sampling points in the region with \
         boundaries {{0, 1}, {0, 1}}."
      ]
    );
    // Substituting numbers afterwards integrates it.
    assert_eq!(
      interpret(
        "Abs[(Quiet[NIntegrate[x + X + Y + Z, {X, 0, 1}, {Y, 0, 1}, \
         {Z, 0, 1}]] /. x -> 1) - 5/2] < 10^-8"
      )
      .unwrap(),
      "True"
    );
    // Numeric triple integrals, also with dependent bounds, still work.
    assert_eq!(
      interpret("NIntegrate[X + Y, {X, 0, 1}, {Y, 0, X}]").unwrap(),
      "0.5"
    );
  }

  // An inner Integrate without a closed form is a number under N, so it is
  // integrated as an iterated integral — it was reported as non-numeric,
  // and before that silently integrated as 0.
  // An iterated integral of a smooth integrand gets enough evaluations for
  // every inner integral: the shared budget used to run out partway, and
  // the remaining inner integrals came back short.
  // The range is split where an Abs/Sign/step argument linear in the
  // variable changes sign, so a singularity there is an endpoint.
  #[test]
  fn splits_at_zeros_of_abs_arguments() {
    assert_eq!(
      interpret(
        "{Abs[NIntegrate[1/Sqrt[Abs[0.3 - y]], {y, 0, 1}] - (2 Sqrt[0.3] + 2 Sqrt[0.7])] < 10^-7, \
          Abs[NIntegrate[1/Sqrt[Abs[x - y]], {x, 0, 1}, {y, 0, 1}] - 8/3] < 10^-6}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn iterated_smooth_integrals_are_accurate() {
    assert_eq!(
      interpret(
        "{Abs[NIntegrate[Sin[u]^2, {s, 0, 1}, {u, 0, Pi}] - Pi/2] < 10^-8, \
          Abs[NIntegrate[Exp[-1.5 (Cos[s]^2 + 0.3 Sin[t]^2)], {s, 0, 2 Pi}, {t, 0, 2 Pi}] - \
            17.27637411634429] < 10^-6, \
          Abs[NIntegrate[Cos[s]^2 + Sin[t]^2, {s, 0, 2 Pi}, {t, 0, 2 Pi}] - 4 Pi^2] < 10^-8}"
      )
      .unwrap(),
      "{True, True, True}"
    );
  }

  #[test]
  fn inner_integrate_without_closed_form() {
    let result = interpret_with_stdout(
      "Abs[NIntegrate[Integrate[2 - 2 Sin[x^2 + y^2], {y, -1, 1}], \
       {x, -1, 1}] - 3.50968] < 10^-4",
    )
    .unwrap();
    assert_eq!(result.result, "True");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
  }

  // The range is split where a Piecewise switches pieces (also one hidden
  // behind a definition), so the quadrature does not refine to its point
  // limit at the kink — a Plot of such integrals timed out.
  #[test]
  fn splits_at_piecewise_breakpoints() {
    assert_eq!(
      interpret(
        "f[x_] := Piecewise[{{Sqrt[1 - x^2], x < 3/10}, {x - 1, True}}]; \
         TimeConstrained[Abs[NIntegrate[f[x], {x, -1, 1}] - \
         N[(3/10 Sqrt[91/100] + ArcSin[3/10])/2 + Pi/4 - 49/200]] < 10^-10, 2]"
      )
      .unwrap(),
      "True"
    );
  }

  // `MaxPoints` caps the samples of each dimension (the d-th root of the
  // total for a d-dimensional integral) and keeps the best estimate so far,
  // so a coarse request stays bounded yet close to the converged value.
  #[test]
  fn max_points_bounds_iterated_integral() {
    assert_eq!(
      interpret(
        "Abs[NIntegrate[x y Exp[x + y], {x, 0, 1}, {y, 0, 1}, MaxPoints -> 50] - 1] < 0.2"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Abs[NIntegrate[x y Exp[x + y], {x, 0, 1}, {y, 0, 1}, MaxPoints -> 1000] - 1] < 10^-3"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Abs[NIntegrate[Sin[x]^2 Exp[x], {x, 0, 3}, MaxPoints -> 20] - 8.83666] < 10^-3"
      )
      .unwrap(),
      "True"
    );
  }

  // A complex-valued integrand over a real range used to integrate to 0.:
  // every complex sample was read as missing.
  #[test]
  fn complex_valued_integrand() {
    assert_eq!(
      interpret("NIntegrate[I x, {x, 0, 1}]").unwrap(),
      "0. + 0.5*I"
    );
    for (code, re, im) in [
      ("NIntegrate[Exp[I x], {x, 0, Pi}]", 0.0, 2.0),
      ("NIntegrate[x + I x^2, {x, 0, 1}]", 0.5, 1.0 / 3.0),
      (
        "NIntegrate[Exp[I x], {x, 0, 1}]",
        0.8414709848078965,
        0.45969769413186023,
      ),
    ] {
      let num = |e: String| -> f64 { e.replace("*^", "e").parse().unwrap() };
      let got_re = num(interpret(&format!("Re[{code}]")).unwrap());
      let got_im = num(interpret(&format!("Im[{code}]")).unwrap());
      assert!(
        (got_re - re).abs() < 1e-9 && (got_im - im).abs() < 1e-9,
        "{code}: {got_re} {got_im}"
      );
    }
  }

  fn assert_approx(code: &str, expected: f64, tol: f64) {
    let result = interpret(code).unwrap();
    let val: f64 = result.parse().unwrap_or_else(|_| {
      panic!("NIntegrate result should be a number, got: {result}")
    });
    assert!(
      (val - expected).abs() < tol,
      "NIntegrate mismatch for {}: got {}, expected {} (diff {})",
      code,
      val,
      expected,
      (val - expected).abs()
    );
  }

  // A loose AccuracyGoal / PrecisionGoal is honored (it used to be ignored
  // and the strict default tolerance forced thousands of evaluations).
  #[test]
  fn nintegrate_accuracy_and_precision_goal() {
    assert_approx(
      "NIntegrate[Abs[x - 0.3] + x, {x, -1, 1}, AccuracyGoal -> 3]",
      1.09,
      1e-2,
    );
    assert_approx(
      "NIntegrate[Exp[-x^2], {x, 0, 1}, PrecisionGoal -> 4]",
      0.7468241328124271,
      1e-3,
    );
  }

  // An integrand whose value is the real part (or modulus) of a complex
  // expression is compiled to complex machine arithmetic rather than
  // evaluated symbolically at each sample — the characteristic-function
  // inversion of a stable distribution samples it thousands of times.
  // A contour integral samples its integrand in compiled complex arithmetic.
  #[test]
  fn nintegrate_complex_path_is_compiled() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "Round[Table[NIntegrate[Exp[z/k]/z, {z, 1, I, -1, -I, 1}], {k, 1, 40}][[{1, 40}]], 10.^-6]"
      )
      .unwrap(),
      "{0. + 6.283185*I, 0. + 6.283185*I}"
    );
    assert!(start.elapsed().as_secs() < 20);
  }

  #[test]
  fn nintegrate_real_part_of_complex_integrand() {
    assert_eq!(
      interpret(
        "{Abs[NIntegrate[Re[E^(-I t) E^(-t^2)], {t, 0, Infinity}] - \
            Sqrt[Pi]/2 E^(-1/4)] < 10^-7, \
          Abs[NIntegrate[Abs[Sqrt[t - 2]], {t, 0, 1}] - 1.2189514164974613] < 10^-9}"
      )
      .unwrap(),
      "{True, True}"
    );
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "Round[Table[NIntegrate[Re[(-I t)^k E^(-I t x - Abs[t]^1.5 \
           (1 - 0.5 I Sign[t] Tan[0.75 Pi]))], {t, 0, Infinity}]/Pi, \
           {x, {-2., 0., 1.5}}, {k, 0, 2}], 10.^-6]"
      )
      .unwrap(),
      "{{0.13330699999999998, 0.142335, 0.066231}, {0.254113, \
       -0.09464499999999999, -0.10185899999999999}, {0.095832, -0.077258, \
       0.056233}}"
    );
    assert!(start.elapsed().as_secs() < 20);
  }

  #[test]
  fn nintegrate_polynomial() {
    // ∫₀¹ x² dx = 1/3
    assert_approx("NIntegrate[x^2, {x, 0, 1}]", 1.0 / 3.0, 1e-10);
  }

  // Integration rules such as "GaussKronrodRule" are valid `Method` names
  // (they previously raised NIntegrate::bdmtd and stayed unevaluated).
  #[test]
  fn nintegrate_integration_rule_method_names() {
    for rule in [
      "GaussKronrodRule",
      "TrapezoidalRule",
      "NewtonCotesRule",
      "ClenshawCurtisRule",
      "LobattoKronrodRule",
      "GaussBerntsenEspelidRule",
    ] {
      assert_approx(
        &format!(
          "NIntegrate[x^2, {{x, 0, 1}}, Method -> \"{rule}\", PrecisionGoal -> 2]"
        ),
        1.0 / 3.0,
        1e-2,
      );
    }
  }

  // The oscillatory strategies and the symbolic preprocessors are valid
  // `Method` names too ("ExtrapolatingOscillatory" raised
  // NIntegrate::bdmtd, issue #3403).
  #[test]
  fn nintegrate_oscillatory_and_preprocessor_method_names() {
    for method in [
      "ExtrapolatingOscillatory",
      "DoubleExponentialOscillatory",
      "LevinRule",
      "OscillatorySelection",
      "SymbolicPiecewiseSubdivision",
      "SymbolicPreprocessing",
      "DuffyCoordinates",
      "UnitCubeRescaling",
      "EvenOddSubdivision",
    ] {
      assert_approx(
        &format!(
          "NIntegrate[Sin[x]/x, {{x, 0, Infinity}}, Method -> \"{method}\"]"
        ),
        std::f64::consts::FRAC_PI_2,
        1e-9,
      );
    }
  }

  // A list-valued integrand is integrated component-wise (previously it
  // collapsed to `0.`).
  #[test]
  fn nintegrate_list_integrand() {
    let result = interpret("NIntegrate[{x, 2 x, 3}, {x, 0, 1}]").unwrap();
    let parts: Vec<f64> = result
      .trim_matches(|c| c == '{' || c == '}')
      .split(',')
      .map(|p| p.trim().parse().unwrap())
      .collect();
    assert_eq!(parts.len(), 3);
    for (got, want) in parts.iter().zip([0.5, 1.0, 3.0]) {
      assert!((got - want).abs() < 1e-8, "{result}");
    }
    assert_eq!(
      interpret("Length[NIntegrate[{x, x^2}, {x, 0, 1}]]").unwrap(),
      "2"
    );
  }

  // Iterated (multi-dimensional) integration: additional ranges are inner
  // integration variables, not ignored. Verified against wolframscript.
  #[test]
  fn nintegrate_iterated_constant_bounds() {
    // ∫₀¹∫₀³ 1 dy dx = 3 (previously ignored the y range and gave 1).
    assert_approx("NIntegrate[1, {x, 0, 1}, {y, 0, 3}]", 3.0, 1e-8);
    // ∫₀¹∫₀² x y dy dx = (1/2)(4/2) = 1.
    assert_approx("NIntegrate[x y, {x, 0, 1}, {y, 0, 2}]", 1.0, 1e-8);
    // ∫₀¹∫₀¹ x² dy dx = 1/3.
    assert_approx("NIntegrate[x^2, {x, 0, 1}, {y, 0, 1}]", 1.0 / 3.0, 1e-8);
  }

  #[test]
  fn nintegrate_iterated_dependent_bounds() {
    // ∫₀¹∫₀ˣ x y dy dx = ∫₀¹ x³/2 dx = 1/8.
    assert_approx("NIntegrate[x y, {x, 0, 1}, {y, 0, x}]", 0.125, 1e-8);
    // Area of the triangle {0<=y<=x<=1} = 1/2.
    assert_approx("NIntegrate[1, {x, 0, 1}, {y, 0, x}]", 0.5, 1e-8);
    // Volume of the simplex {0<=z<=y<=x<=1} = 1/6.
    assert_approx(
      "NIntegrate[1, {x, 0, 1}, {y, 0, x}, {z, 0, y}]",
      1.0 / 6.0,
      1e-7,
    );
  }
  #[test]
  fn nintegrate_boole_indicator_is_exact_region_length() {
    // Boole[cond] is a 0/1 indicator: its integral is exactly the length
    // of the sub-interval where cond holds, not a quantity a smoothness-
    // assuming quadrature rule should have to approximate. ∫₀¹ Boole[x>0.5]
    // dx = 0.5 exactly (the interval (0.5, 1]).
    assert_approx("NIntegrate[Boole[x > 0.5], {x, 0, 1}]", 0.5, 1e-12);
    // A compound condition carves out a sub-interval on both sides:
    // ∫₀¹₀ Boole[3<x<7] dx = 4.
    assert_approx("NIntegrate[Boole[3 < x < 7], {x, 0, 10}]", 4.0, 1e-10);
    // Always-false and always-true conditions are the degenerate cases.
    assert_approx("NIntegrate[Boole[x > 10], {x, 0, 1}]", 0.0, 1e-12);
    assert_approx("NIntegrate[Boole[x < 10], {x, 0, 1}]", 1.0, 1e-12);
  }

  // Regression: an iterated (2D) `NIntegrate` whose inner dimension is a
  // `Boole[…]` region indicator — the standard way to compute an area or
  // volume numerically — used to hang for minutes instead of returning:
  // each of the (potentially thousands of) outer sample points re-ran a
  // whole separate inner integration, and a discontinuous integrand made
  // that inner integration exhaust its own full evaluation budget at
  // nearly every single one of them, multiplying instead of sharing a
  // bound. Independently written (not from any specific source): an
  // off-center disk cut by a horizontal line through its own center, so
  // the answer is exactly half the disk's area — π·radius²/2.
  #[test]
  fn nintegrate_iterated_boole_region_area_is_fast_and_exact() {
    let start = std::time::Instant::now();
    // Disk of radius 2 centered at (0, 3) in the (p, q) plane, cut at
    // q < 3 (through its own center): area = π·2²/2 = 2π.
    assert_approx(
      "NIntegrate[Boole[p^2 + (q - 3)^2 < 4 && q < 3], {p, -2, 2}, {q, 1, 5}]",
      2.0 * std::f64::consts::PI,
      1e-4,
    );
    assert!(
      start.elapsed().as_secs() < 30,
      "an iterated NIntegrate over a Boole region indicator must not \
       re-exhaust a full evaluation budget at every outer sample point"
    );
  }

  // Regression: the same shape, but cut off-center (not through the
  // disk's own center), so the inner region's measure touches exactly
  // zero partway across the outer range — a genuine kink in the outer
  // integrand's derivative at an interior point, not just at its own
  // endpoints, which neither tanh-sinh nor plain adaptive Simpson locates
  // without help. Verified against the closed-form circular-segment area
  // (r²·acos(d/r) − d·√(r²−d²), with d the offset from the center).
  #[test]
  fn nintegrate_iterated_boole_off_center_region_is_fast_and_exact() {
    let start = std::time::Instant::now();
    let r = 2.0_f64;
    let d = 1.0_f64; // cut at q < 2, disk centered at q = 3.
    let segment = r * r * (d / r).acos() - d * (r * r - d * d).sqrt();
    assert_approx(
      "NIntegrate[Boole[p^2 + (q - 3)^2 < 4 && q < 2], {p, -2, 2}, {q, 1, 5}]",
      segment,
      1e-3,
    );
    assert!(
      start.elapsed().as_secs() < 30,
      "an off-center Boole region cut must still resolve its interior \
       kink (the point where the region's cross-section vanishes) \
       without exhausting the shared evaluation budget"
    );
  }

  #[test]
  fn n_falls_back_to_nintegrate_for_unevaluated_integrate() {
    // Integrate[Abs[Sin[phi]], {phi, 0, 2 Pi}] doesn't reduce
    // symbolically in Woxi. With // N, wolframscript returns 4.; we
    // should match by routing to NIntegrate.
    assert_approx("Integrate[Abs[Sin[phi]], {phi, 0, 2Pi}] // N", 4.0, 1e-6);
  }

  #[test]
  fn nintegrate_sin() {
    // ∫₀^π sin(x) dx = 2
    assert_approx("NIntegrate[Sin[x], {x, 0, Pi}]", 2.0, 1e-10);
  }

  #[test]
  fn nintegrate_multi_segment_with_interior_waypoint() {
    // `{x, -1, 0, 1}` breaks the interval at the x = 0 singularity of
    // 1/Sqrt[|x|]; ∫₋₁¹ |x|^(-1/2) dx = 4.
    assert_approx("NIntegrate[1/Abs[Sqrt[x]], {x, -1, 0, 1}]", 4.0, 1e-3);
  }

  // An integrand that blows up at an endpoint is integrated by tanh-sinh
  // quadrature, whose nodes crowd toward the endpoints and whose weights
  // vanish there, so the endpoint itself is never sampled. Adaptive Simpson
  // needs an endpoint value and used to substitute one from just inside the
  // interval, which made that one sample enormous: these were off by anything
  // from 1e-6 to a factor of 54.
  #[test]
  fn endpoint_singularities_reach_machine_precision() {
    // Was 2.0000177257751255.
    assert_approx("NIntegrate[1/Sqrt[x], {x, 0, 1}]", 2.0, 1e-13);
    // Was 1.9999988610188073 — the singularity at the upper end.
    assert_approx("NIntegrate[1/Sqrt[1 - x], {x, 0, 1}]", 2.0, 1e-7);
    // Was 1.499999999972582.
    assert_approx("NIntegrate[1/x^(1/3), {x, 0, 1}]", 1.5, 1e-13);
    // A logarithmic singularity on top of an algebraic one; was -4.00010178590504.
    assert_approx("NIntegrate[Log[x]/Sqrt[x], {x, 0, 1}]", -4.0, 1e-13);
    // Was 1.5708147178026441.
    assert_approx(
      "NIntegrate[1/(Sqrt[x] (1 + x)), {x, 0, 1}]",
      std::f64::consts::FRAC_PI_2,
      1e-13,
    );
    // Was 1.5731199744528073 — wrong in the third digit.
    assert_approx(
      "NIntegrate[1/Sqrt[1 - x^2], {x, 0, 1}]",
      std::f64::consts::FRAC_PI_2,
      1e-7,
    );
    // Was 9.751074177483138 for an integral of 10 — 2.5% out.
    assert_approx("NIntegrate[x^(-0.9), {x, 0, 1}]", 10.0, 1e-8);
    // Was 121.33668114667366 for an integral of 2.22 — a factor of 54.
    assert_approx(
      "NIntegrate[Sqrt[Tan[x]], {x, 0, Pi/2}]",
      2.221441469079183,
      1e-7,
    );
  }

  // Over an interval wide enough that tanh-sinh's endpoint-crowded nodes
  // never resolve the interesting region near a removable singularity, it
  // gives up and falls back to adaptive Simpson — which, unlike tanh-sinh,
  // samples the literal endpoint. That endpoint evaluation (Sin[0.]^2 /
  // 0.^2) is discarded and replaced by a nearby perturbed value, exactly
  // like the small-interval case above, but it used to also print a
  // spurious `Power::infy` for the discarded sample before being thrown
  // away — a message wolframscript never shows for this integral.
  #[test]
  fn wide_interval_removable_singularity_prints_no_spurious_message() {
    clear_state();
    let result = interpret("NIntegrate[Sin[x]^2/x^2, {x, 0, 15000}]").unwrap();
    let val: f64 = result.parse().unwrap();
    // ∫₀^∞ Sin[x]^2/x^2 dx = Pi/2; truncating at 15000 drops a tail bounded
    // by 1/15000 (Sin^2 <= 1), on the order of 1e-4. The adaptive-Simpson
    // fallback used for this wide, highly oscillatory interval is not itself
    // fully accurate — that inaccuracy is a separate, pre-existing limitation
    // — so this checks against the true value with a tolerance loose enough
    // to not pin the fallback's current error as correct, while still
    // catching a grossly wrong (e.g. zero or divergent) result.
    let true_value = std::f64::consts::FRAC_PI_2 - 1.0 / 30000.0;
    assert!(
      (val - true_value).abs() < 2e-3,
      "got {val}, expected ~{true_value}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("Power::infy")),
      "spurious message for a discarded endpoint sample: {msgs:?}"
    );
  }

  // Smooth integrands keep their accuracy, including the oscillatory ones that
  // fall back to the adaptive rule because tanh-sinh does not settle on them.
  #[test]
  fn smooth_and_oscillatory_integrands_keep_working() {
    assert_approx("NIntegrate[x^2, {x, 0, 1}]", 1.0 / 3.0, 1e-13);
    assert_approx("NIntegrate[Sin[x], {x, 0, Pi}]", 2.0, 1e-13);
    assert_approx("NIntegrate[1/x, {x, 1, E}]", 1.0, 1e-13);
    assert_approx("NIntegrate[Sin[x]/x, {x, 0, 10}]", 1.658347594218876, 1e-8);
    assert_approx("NIntegrate[Sin[x^2], {x, 0, 10}]", 0.583670880639779, 1e-6);
    assert_approx(
      "NIntegrate[Exp[-x^2], {x, 0, Infinity}]",
      0.886226925452758,
      1e-8,
    );
  }

  #[test]
  fn nintegrate_evaluation_monitor_sows_abscissae() {
    // EvaluationMonitor :> Sow[x] fires at every sampled point, so Reap
    // collects a non-empty list of abscissae, all inside [0, 1].
    clear_state();
    let r = interpret(
      "Module[{pts}, pts = Reap[NIntegrate[x^2, {x, 0, 1}, \
       EvaluationMonitor :> Sow[x]]][[2, 1]]; \
       {Length[pts] > 0, Min[pts] >= 0, Max[pts] <= 1}]",
    )
    .unwrap();
    assert_eq!(r, "{True, True, True}");
  }

  #[test]
  fn parametric_plot_evaluation_monitor_sows_parameter_values() {
    // EvaluationMonitor :> Sow[t] fires with the parameter bound to each
    // sampled value, so Reap collects numbers inside the parameter range.
    clear_state();
    let r = interpret(
      "Module[{pts}, pts = Reap[ParametricPlot[{Cos[t], Sin[t]}, \
       {t, 0, Pi}, EvaluationMonitor :> Sow[t]]][[2, 1]]; \
       {Length[pts] > 10, VectorQ[pts, NumberQ], Min[pts] >= 0, \
       Max[pts] <= Pi}]",
    )
    .unwrap();
    assert_eq!(r, "{True, True, True, True}");
  }

  #[test]
  fn nintegrate_exp_neg_x_squared() {
    // ∫₀¹ e^(-x²) dx ≈ 0.7468241328124271
    assert_approx(
      "NIntegrate[Exp[-x^2], {x, 0, 1}]",
      0.7468241328124271,
      1e-10,
    );
  }

  #[test]
  fn nintegrate_one_over_x() {
    // ∫₁^e 1/x dx = 1
    assert_approx("NIntegrate[1/x, {x, 1, E}]", 1.0, 1e-10);
  }

  // The integrand has a removable singularity at the lower bound (Sin[0]/0
  // is 0/0 but the limit is 1); quadrature should use the limit, not abort.
  #[test]
  fn nintegrate_removable_singularity_at_endpoint() {
    // ∫₀¹⁰ sin(x)/x dx ≈ 1.6583475942188...
    assert_approx("NIntegrate[Sin[x]/x, {x, 0, 10}]", 1.658347594218876, 1e-8);
  }

  // ─── Narrow-Gaussian fast path ────────────────────────────────────
  //
  // Adaptive Simpson can't find the peak of `Exp[-α x²]` once α is
  // large enough that the spike is much narrower than the initial
  // sample spacing. NIntegrate detects the Gaussian shape and uses
  // the closed form
  //
  //   ∫_lo^hi Exp[α x²] dx = Sqrt[π/(-α)]·(Erf[hi·Sqrt[-α]] − Erf[lo·Sqrt[-α]])/2
  //
  // with `α < 0`. This restores the audit case
  // `NIntegrate[Exp[(-10^8) x²], {x, -1, 1}, WorkingPrecision -> 20,
  // MaxRecursion -> 20]` from a timeout to its analytic value.
  #[test]
  fn nintegrate_narrow_gaussian_f64() {
    // The Gaussian's width is ~10⁻⁴ vs an interval [-1, 1]; the spike
    // would be missed by ordinary adaptive Simpson without the closed
    // form. Answer ≈ Sqrt[π]/10⁴ ≈ 1.7724538509e-4.
    assert_approx(
      "NIntegrate[Exp[(-10^8)*x^2], {x, -1, 1}]",
      0.000_177_245_385_090_551_6,
      1e-15,
    );
  }

  #[test]
  fn nintegrate_narrow_gaussian_with_working_precision() {
    // Audit case: with WorkingPrecision -> 20 the result is returned
    // as a 20-digit BigFloat. Woxi's closed form is exact:
    //   Sqrt[π/10^8]·Erf[10^4] = Sqrt[π/10^8]·1 to ~10^-43.
    let result = interpret(
      "NIntegrate[Exp[(-10^8)*x^2], {x, -1, 1}, WorkingPrecision -> 20, MaxRecursion -> 20]",
    )
    .unwrap();
    // Result starts with the canonical Sqrt[Pi/10^8] prefix.
    assert!(
      result.starts_with("0.000177245385090551602"),
      "expected Sqrt[Pi/10^8] prefix, got `{result}`"
    );
    // 20-digit backtick precision marker.
    assert!(
      result.contains("`20."),
      "expected `20. precision marker, got `{result}`"
    );
  }

  #[test]
  fn nintegrate_oscillatory() {
    // ∫₀¹⁰ sin(x²) dx ≈ 0.5836708999296233
    assert_approx(
      "NIntegrate[Sin[x^2], {x, 0, 10}]",
      0.5836708999296233,
      1e-10,
    );
  }

  #[test]
  fn nintegrate_constant() {
    // ∫₀⁵ 3 dx = 15
    assert_approx("NIntegrate[3, {x, 0, 5}]", 15.0, 1e-10);
  }

  #[test]
  fn nintegrate_cos() {
    // ∫₀^(π/2) cos(x) dx = 1
    assert_approx("NIntegrate[Cos[x], {x, 0, Pi/2}]", 1.0, 1e-10);
  }

  #[test]
  fn nintegrate_error_no_range() {
    // NIntegrate requires {var, lo, hi}: NIntegrate::ilim, unevaluated.
    assert_eq!(
      interpret("NIntegrate[x^2, x]").unwrap(),
      "NIntegrate[x^2, x]"
    );
  }

  #[test]
  fn nintegrate_semi_infinite() {
    // ∫₀^∞ e^(-x²) dx = √π/2 ≈ 0.8862269254527580
    assert_approx(
      "NIntegrate[Exp[-x^2], {x, 0, Infinity}]",
      0.886226925452758,
      1e-6,
    );
  }

  #[test]
  fn nintegrate_fully_infinite() {
    // ∫_{-∞}^∞ e^(-x²) dx = √π ≈ 1.7724538509055159
    assert_approx(
      "NIntegrate[Exp[-x^2], {x, -Infinity, Infinity}]",
      1.7724538509055159,
      1e-6,
    );
  }

  // A convergent oscillatory integral over a semi-infinite domain.
  // ∫₀^∞ e^(-x) sin(x) dx = 1/2.
  #[test]
  fn nintegrate_oscillatory_semi_infinite() {
    assert_approx("NIntegrate[Exp[-x] Sin[x], {x, 0, Infinity}]", 0.5, 1e-6);
  }

  // A non-converging oscillatory integrand (Sin[x]/x over [0, ∞) transformed
  // onto a finite interval) must not hang: the adaptive quadrature is bounded
  // by a node budget, so N[...] terminates and returns a real number.
  #[test]
  fn nintegrate_non_converging_terminates() {
    assert_eq!(
      interpret("NumberQ[N[Integrate[Sin[x]/x, {x, 0, Infinity}]]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn nintegrate_infinite_rational() {
    // ∫_{-∞}^∞ 1/(1+x²) dx = π
    assert_approx(
      "NIntegrate[1/(1 + x^2), {x, -Infinity, Infinity}]",
      std::f64::consts::PI,
      1e-6,
    );
  }

  #[test]
  fn nintegrate_with_options() {
    // NIntegrate should accept and use options like Tolerance and Method
    assert_approx(
      "NIntegrate[Exp[-x],{x,0,Infinity},Tolerance->1*^-6, Method->\"GaussLegendre\"]",
      1.0,
      1e-5,
    );
  }

  #[test]
  fn nintegrate_neg_infinity_with_options() {
    assert_approx(
      "NIntegrate[Exp[x],{x,-Infinity, 0},Tolerance->1*^-6, Method->\"GaussLegendre\"]",
      1.0,
      1e-5,
    );
  }

  #[test]
  fn nintegrate_gaussian_with_options() {
    // ∫_{-∞}^∞ e^(-x²/2) dx = √(2π) ≈ 2.5066
    assert_approx(
      "NIntegrate[Exp[-x^2/2.],{x,-Infinity, Infinity},Tolerance->1*^-6, Method->\"GaussLegendre\"]",
      2.5066282746310002,
      1e-3,
    );
  }

  // Helper to extract (re, im) from a "k.kkk", "k.kkk*I" or
  // "k.kkk + k.kkk*I" NIntegrate result string.
  fn parse_complex(s: &str) -> (f64, f64) {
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

  fn assert_approx_complex(
    code: &str,
    expected_re: f64,
    expected_im: f64,
    tol: f64,
  ) {
    let result = interpret(code).unwrap();
    let (re, im) = parse_complex(&result);
    assert!(
      (re - expected_re).abs() < tol && (im - expected_im).abs() < tol,
      "NIntegrate mismatch for {code}: got {re} + {im}*I, expected {expected_re} + {expected_im}*I"
    );
  }

  // Complex waypoints turn NIntegrate into a contour integral along the
  // piecewise-linear path through them (the form the argument principle is
  // stated with). ∮ 1/z dz around the diamond through 1, I, -1, -I winds
  // once around the origin, so it equals 2*Pi*I by Cauchy's integral formula.
  #[test]
  fn nintegrate_contour_cauchy_integral_formula() {
    assert_approx_complex(
      "NIntegrate[1/z, {z, 1, I, -1, -I, 1}]",
      0.0,
      2.0 * std::f64::consts::PI,
      1e-6,
    );
  }

  // A single complex-to-complex segment: ∫ z dz from 0 to I, parametrized
  // z(t) = i t, dz = i dt, gives i^2 * ∫₀¹ t dt = -1/2.
  #[test]
  fn nintegrate_contour_single_segment() {
    assert_approx_complex("NIntegrate[z, {z, 0, I}]", -0.5, 0.0, 1e-10);
  }

  // A path that starts on the real axis still takes the complex route: z is
  // entire, so its line integral is path-independent and equals the
  // antiderivative difference (b^2 - a^2)/2 = ((2I)^2 - 2^2)/2 = -4.
  #[test]
  fn nintegrate_contour_starts_real() {
    assert_approx_complex("NIntegrate[z, {z, 2, 2 I}]", -4.0, 0.0, 1e-8);
  }

  // The argument principle: (1/(2 Pi I)) times the contour integral of
  // f'[z]/f[z] around a closed curve counts the zeros of f minus its poles
  // inside it. f[z] = z^2 - 1 has simple zeros at +-1 and no poles, and the
  // square through +-2, +-2I encloses both, so the count is 2.
  #[test]
  fn nintegrate_contour_argument_principle() {
    assert_approx(
      "Chop[NIntegrate[(2 z)/(z^2 - 1), {z, 2, 2 I, -2, -2 I, 2}]/(2 Pi I)]",
      2.0,
      1e-6,
    );
  }

  /// `code` evaluates to a real within `tol` of `expected`, reporting no
  /// message.
  pub(super) fn assert_quiet_approx(code: &str, expected: f64, tol: f64) {
    let result = woxi::interpret_with_stdout(code).unwrap();
    assert!(
      result.warnings.is_empty(),
      "{code} reported {:?}",
      result.warnings
    );
    let val: f64 =
      result
        .result
        .replace("*^", "e")
        .parse()
        .unwrap_or_else(|_| {
          panic!("{code} should be a number, got: {}", result.result)
        });
    assert!(
      (val - expected).abs() < tol,
      "{code}: got {val}, expected {expected}"
    );
  }

  // Oscillatory integrands on an infinite range are summed half-period by
  // half-period and the series extrapolated. The tangent mapping they used
  // to go through swings ever faster with growing amplitude near the
  // mapped endpoint and came back as e.g. -8.9*^6 for `Sin[x]/x`, silently
  // (issue #3403).
  #[test]
  fn oscillatory_infinite_range() {
    let pi = std::f64::consts::PI;
    assert_quiet_approx(
      "NIntegrate[Sin[x]/x, {x, 0, Infinity}]",
      pi / 2.0,
      1e-9,
    );
    assert_quiet_approx(
      "NIntegrate[Sin[x]/x, {x, -Infinity, Infinity}]",
      pi,
      1e-9,
    );
    assert_quiet_approx(
      "NIntegrate[Sin[x]/x, {x, -Infinity, 0}]",
      pi / 2.0,
      1e-9,
    );
    assert_quiet_approx(
      "NIntegrate[Sin[x]/x, {x, 1, Infinity}] + SinIntegral[1.]",
      pi / 2.0,
      1e-9,
    );
    assert_quiet_approx(
      "NIntegrate[BesselJ[0, x], {x, 0, Infinity}]",
      1.0,
      1e-9,
    );
    assert_quiet_approx(
      "NIntegrate[BesselJ[1, 2 x]/x, {x, 0, Infinity}]",
      1.0,
      1e-9,
    );
    // A polynomial phase: the half-periods shrink as the phase speeds up.
    assert_quiet_approx(
      "NIntegrate[Cos[x^2], {x, 0, Infinity}]",
      (pi / 8.0).sqrt(),
      1e-9,
    );
    assert_quiet_approx(
      "NIntegrate[Sin[x^2], {x, -Infinity, Infinity}]",
      (pi / 2.0).sqrt(),
      1e-9,
    );
    // Non-alternating pieces (a squared oscillation) converge
    // logarithmically; the Levin transformation extrapolates them.
    assert_quiet_approx(
      "NIntegrate[Sin[x]^2/x^2, {x, 0, Infinity}]",
      pi / 2.0,
      1e-9,
    );
    assert_quiet_approx(
      "NIntegrate[(1 - Cos[x])/x^2, {x, 0, Infinity}]",
      pi / 2.0,
      1e-9,
    );
    assert_quiet_approx(
      "NIntegrate[Sin[x]^3/x^3, {x, 0, Infinity}]",
      3.0 * pi / 8.0,
      1e-9,
    );
    assert_quiet_approx(
      "NIntegrate[Cos[x]/(1 + x^2), {x, 0, Infinity}]",
      pi / (2.0 * std::f64::consts::E),
      1e-9,
    );
    // Commensurate frequencies share the lowest one; a phase offset and an
    // integrable endpoint singularity are kept.
    assert_quiet_approx(
      "NIntegrate[Sin[x] Cos[x]/x, {x, 0, Infinity}]",
      pi / 4.0,
      1e-9,
    );
    assert_quiet_approx(
      "NIntegrate[Sin[2 x + 1]/(x + 1), {x, 0, Infinity}] - \
       (Cos[1] (Pi/2 - SinIntegral[2.]) + Sin[1] CosIntegral[2.])",
      0.0,
      1e-9,
    );
    assert_quiet_approx(
      "NIntegrate[Sin[x]/Sqrt[x], {x, 0, Infinity}]",
      (pi / 2.0).sqrt(),
      1e-9,
    );
    // A periodic factor that is not symmetric: whole periods are summed.
    assert_quiet_approx(
      "NIntegrate[1/(2 + Sin[x])/(1 + x^2), {x, 0, Infinity}]",
      0.697405422,
      2e-9,
    );
    // An already-damped oscillation still comes out right.
    assert_quiet_approx(
      "NIntegrate[Sin[x] Exp[-x/10], {x, 0, Infinity}]",
      100.0 / 101.0,
      1e-9,
    );
  }

  // `E^(I x)` oscillates with phase x; the complex integrand is split into
  // its real and imaginary parts, each of which is summed the same way.
  // (wolframscript's own estimate is 2e-9 off, so the bound is looser.)
  #[test]
  fn oscillatory_complex_exponential() {
    assert_eq!(
      interpret(
        "Abs[NIntegrate[Exp[I x]/(1 + x^2), {x, -Infinity, Infinity}] - Pi/E] \
         < 10^-7"
      )
      .unwrap(),
      "True"
    );
  }

  // An oscillation that does not decay has only an Abel mean; it is
  // returned with the message wolframscript gives.
  #[test]
  fn bounded_divergent_oscillation() {
    let result =
      woxi::interpret_with_stdout("NIntegrate[Sin[x], {x, 0, Infinity}]")
        .unwrap();
    assert_eq!(result.result, "1.");
    assert_eq!(
      result.warnings,
      vec![
        "NIntegrate::deodiv: DoubleExponentialOscillatory returns a finite \
         integral estimate, but the integral might be divergent."
          .to_string()
      ]
    );
  }

  // When the quadrature runs out of evaluations before meeting its
  // tolerance, the estimate is reported with NIntegrate::ncvb instead of
  // being passed off as converged, so `Check` can catch it. A converged
  // estimate passes through (wolframscript's is 2e-8 off Pi/2).
  #[test]
  fn unconverged_estimate_reports_ncvb() {
    assert_eq!(
      interpret(
        "Check[NIntegrate[Sin[x]^2, {x, 0, Infinity}], failed, \
         NIntegrate::ncvb]"
      )
      .unwrap(),
      "failed"
    );
    assert_eq!(
      interpret(
        "Abs[Check[NIntegrate[Sin[x]/x, {x, 0, Infinity}], failed, \
         NIntegrate::ncvb] - Pi/2] < 10^-7"
      )
      .unwrap(),
      "True"
    );
  }

  // A long finite range of an oscillatory integrand.
  #[test]
  fn long_finite_oscillatory_range() {
    assert_quiet_approx(
      "NIntegrate[Sin[x]/x, {x, 0, 1000}] - SinIntegral[1000.]",
      0.0,
      1e-12,
    );
  }
}

mod trig_sec_csc_cot {
  use super::*;

  #[test]
  fn sec_zero() {
    assert_eq!(interpret("Sec[0]").unwrap(), "1");
  }

  #[test]
  fn sec_one_point_zero_machine_real() {
    // Sec[1.] = 1/Cos[1.] ≈ 1.8508157176809255. The last ULP is platform-
    // dependent (system libm differs across OSes; Linux CI gives ...257), so
    // compare numerically rather than by exact string.
    let val: f64 = interpret("Sec[1.]").unwrap().parse().unwrap();
    assert!((val - 1.8508157176809255).abs() < 1e-12);
  }

  #[test]
  fn csc_one_point_zero_machine_real() {
    // Csc[1.] = 1/Sin[1.] ≈ 1.1883951057781212 (matches wolframscript).
    assert_eq!(interpret("Csc[1.]").unwrap(), "1.1883951057781212");
  }

  #[test]
  fn sec_pi_third() {
    assert_eq!(interpret("Sec[Pi/3]").unwrap(), "2");
  }

  #[test]
  fn sec_pi_fourth() {
    assert_eq!(interpret("Sec[Pi/4]").unwrap(), "Sqrt[2]");
  }

  #[test]
  fn sec_pi_sixth() {
    assert_eq!(interpret("Sec[Pi/6]").unwrap(), "2/Sqrt[3]");
  }

  #[test]
  fn sec_pi_half() {
    assert_eq!(interpret("Sec[Pi/2]").unwrap(), "ComplexInfinity");
  }

  #[test]
  fn sec_pi() {
    assert_eq!(interpret("Sec[Pi]").unwrap(), "-1");
  }

  #[test]
  fn csc_pi_half() {
    assert_eq!(interpret("Csc[Pi/2]").unwrap(), "1");
  }

  #[test]
  fn csc_pi_sixth() {
    assert_eq!(interpret("Csc[Pi/6]").unwrap(), "2");
  }

  #[test]
  fn csc_pi_fourth() {
    assert_eq!(interpret("Csc[Pi/4]").unwrap(), "Sqrt[2]");
  }

  #[test]
  fn csc_pi_third() {
    assert_eq!(interpret("Csc[Pi/3]").unwrap(), "2/Sqrt[3]");
  }

  #[test]
  fn cot_pi_fourth() {
    assert_eq!(interpret("Cot[Pi/4]").unwrap(), "1");
  }

  #[test]
  fn cot_pi_third() {
    assert_eq!(interpret("Cot[Pi/3]").unwrap(), "1/Sqrt[3]");
  }

  #[test]
  fn cot_pi_sixth() {
    assert_eq!(interpret("Cot[Pi/6]").unwrap(), "Sqrt[3]");
  }

  #[test]
  fn cot_pi_half() {
    assert_eq!(interpret("Cot[Pi/2]").unwrap(), "0");
  }

  #[test]
  fn d_sec() {
    assert_eq!(interpret("D[Sec[x], x]").unwrap(), "Sec[x]*Tan[x]");
  }

  #[test]
  fn d_csc() {
    assert_eq!(interpret("D[Csc[x], x]").unwrap(), "-(Cot[x]*Csc[x])");
  }

  #[test]
  fn d_cot() {
    assert_eq!(interpret("D[Cot[x], x]").unwrap(), "-Csc[x]^2");
  }

  #[test]
  fn sec_negative_angle() {
    // Sec[-Pi/3] = Sec[Pi/3] = 2
    assert_eq!(interpret("Sec[-Pi/3]").unwrap(), "2");
  }

  #[test]
  fn csc_negative_angle() {
    // Csc[-Pi/6] = -Csc[Pi/6] = -2
    assert_eq!(interpret("Csc[-Pi/6]").unwrap(), "-2");
  }

  #[test]
  fn cot_zero() {
    assert_eq!(interpret("Cot[0]").unwrap(), "ComplexInfinity");
  }
}

mod erf {
  use super::*;

  // Machine complex arguments used to stay unevaluated. The values are
  // wolframscript's; the last digit or two may differ.
  #[test]
  fn complex_machine_arguments() {
    for (code, expected) in [
      (
        "Erf[1. + 0.5 I]",
        "0.9507097283189574 + 0.18797346722338326 I",
      ),
      (
        "Erfc[1. + 0.5 I]",
        "0.049290271681042636 - 0.18797346722338326 I",
      ),
      (
        "Erfi[1. + 0.5 I]",
        "1.0244008816084458 + 1.2048475583142182 I",
      ),
      (
        "Erf[3. + 4. I]",
        "-120.18699139507939 - 27.750337293623677 I",
      ),
      (
        "Erf[-2.5 + 0.3 I]",
        "-1.000015377425339 + 0.00044277444763273947 I",
      ),
      (
        "Erf[2.1 + 3. I]",
        "-7.826126944244235 + 12.524131379112822 I",
      ),
    ] {
      assert_eq!(
        interpret(&format!("Abs[{code} - ({expected})] < 1*^-12 Abs[{code}]"))
          .unwrap(),
        "True",
        "{code}"
      );
    }
    assert_eq!(interpret("Erf[1 + I]").unwrap(), "Erf[1 + I]");
  }

  #[test]
  fn erf_zero() {
    assert_eq!(interpret("Erf[0]").unwrap(), "0");
  }

  #[test]
  fn erf_symbolic() {
    assert_eq!(interpret("Erf[x]").unwrap(), "Erf[x]");
  }

  #[test]
  fn erf_negative_arg() {
    // Erf[-x] = -Erf[x] (odd function)
    assert_eq!(interpret("Erf[-x]").unwrap(), "-Erf[x]");
  }

  #[test]
  fn erf_negative_rational_coefficient() {
    // The odd-function fold also handles negative rational coefficients.
    assert_eq!(interpret("Erf[-1/2 x]").unwrap(), "-Erf[x/2]");
    assert_eq!(interpret("Erf[-2/3 x]").unwrap(), "-Erf[(2*x)/3]");
    assert_eq!(interpret("Erf[-1/2]").unwrap(), "-Erf[1/2]");
    assert_eq!(interpret("Erfi[-1/2 x]").unwrap(), "-Erfi[x/2]");
    assert_eq!(interpret("FresnelS[-1/2 x]").unwrap(), "-FresnelS[x/2]");
    assert_eq!(interpret("FresnelC[-1/2 x]").unwrap(), "-FresnelC[x/2]");
  }

  #[test]
  fn erf_infinity() {
    assert_eq!(interpret("Erf[Infinity]").unwrap(), "1");
    assert_eq!(interpret("Erf[-Infinity]").unwrap(), "-1");
  }

  #[test]
  fn erfc_zero() {
    assert_eq!(interpret("Erfc[0]").unwrap(), "1");
  }

  #[test]
  fn erfc_infinity() {
    assert_eq!(interpret("Erfc[Infinity]").unwrap(), "0");
    assert_eq!(interpret("Erfc[-Infinity]").unwrap(), "2");
  }

  #[test]
  fn erfc_symbolic() {
    assert_eq!(interpret("Erfc[x]").unwrap(), "Erfc[x]");
  }

  #[test]
  fn erf_two_arg() {
    assert_eq!(
      interpret("{Erf[0, x], Erf[x, 0]}").unwrap(),
      "{Erf[x], -Erf[x]}"
    );
  }

  // Numeric Erf[a, b] uses the complementary identity Erfc[a] - Erfc[b] for
  // same-signed arguments, avoiding the catastrophic cancellation of the naive
  // Erf[b] - Erf[a] (both near +/-1 for large |a|, |b|). Compared via an
  // integer projection so the result matches wolframscript to full precision
  // (the naive form lost ~4 digits: Round[10^14 Erf[2.,3.]] was 465564448402).
  #[test]
  fn erf_two_arg_numeric_precision() {
    assert_eq!(
      interpret("Round[10^14 Erf[2., 3.]]").unwrap(),
      "465564448405"
    );
    assert_eq!(
      interpret("Round[10^15 Erf[3., 4.]]").unwrap(),
      "22075079741"
    );
    // Negative same-signed arguments use the mirrored identity.
    assert_eq!(
      interpret("Round[10^14 Erf[-3., -2.]]").unwrap(),
      "465564448405"
    );
    // Straddling zero keeps the direct Erf form (no cancellation there).
    assert_eq!(
      interpret("Round[10^14 Erf[0.1, 0.2]]").unwrap(),
      "11023967319219"
    );
  }

  // A single inexact argument numericizes the whole two-argument form, even
  // when the other argument is an exact integer (Erf[1, 2.] = Erf[2.] -
  // Erf[1.]). Projected to an integer for a full-precision match.
  #[test]
  fn erf_two_arg_mixed_exactness_numeric() {
    assert_eq!(
      interpret("Round[10^13 Erf[1, 2.]]").unwrap(),
      "1526214720692"
    );
    assert_eq!(
      interpret("Round[10^13 Erf[1., 2]]").unwrap(),
      "1526214720692"
    );
    assert_eq!(
      interpret("Round[10^13 Erf[2., 1]]").unwrap(),
      "-1526214720692"
    );
  }

  // Wolfram keeps the generalized two-argument Erf symbolic instead of
  // rewriting it to a difference of one-argument Erfs.
  #[test]
  fn erf_two_arg_symbolic() {
    assert_eq!(interpret("Erf[1, 2]").unwrap(), "Erf[1, 2]");
    assert_eq!(interpret("Erf[a, b]").unwrap(), "Erf[a, b]");
    // Erf[z, z] = 0.
    assert_eq!(interpret("Erf[x, x]").unwrap(), "0");
  }

  // D[Erf[z0, z1], x] = 2/(Sqrt[Pi] E^(z1^2)) z1' - 2/(Sqrt[Pi] E^(z0^2)) z0'.
  #[test]
  fn d_erf_two_arg() {
    assert_eq!(interpret("D[Erf[a, x], x]").unwrap(), "2/(E^x^2*Sqrt[Pi])");
    assert_eq!(interpret("D[Erf[x, b], x]").unwrap(), "-2/(E^x^2*Sqrt[Pi])");
  }

  #[test]
  fn erfc_negative_arg() {
    // Wolfram keeps Erfc[-x] unevaluated (no symbolic 2 - Erfc[x] rewrite).
    assert_eq!(interpret("Erfc[-x] / 2").unwrap(), "Erfc[-x]/2");
  }

  #[test]
  fn inverse_erfc_special_values() {
    assert_eq!(
      interpret("InverseErfc /@ {0, 1, 2}").unwrap(),
      "{Infinity, 0, -Infinity}"
    );
  }

  #[test]
  fn d_erf_x() {
    // D[Erf[x], x] = 2/(E^(x^2)*Sqrt[Pi]) — tests denominator formatting
    assert_eq!(interpret("D[Erf[x],x]").unwrap(), "2/(E^x^2*Sqrt[Pi])");
  }

  // Fresnel integrals: D[FresnelS[z]] = Sin[(Pi z^2)/2], etc.
  #[test]
  fn d_fresnel() {
    assert_eq!(interpret("D[FresnelS[x], x]").unwrap(), "Sin[(Pi*x^2)/2]");
    assert_eq!(interpret("D[FresnelC[x], x]").unwrap(), "Cos[(Pi*x^2)/2]");
    assert_eq!(interpret("D[FresnelS[2 x], x]").unwrap(), "2*Sin[2*Pi*x^2]");
    assert_eq!(
      interpret("D[FresnelS[x^2], x]").unwrap(),
      "2*x*Sin[(Pi*x^4)/2]"
    );
  }

  #[test]
  fn d_log_gamma_and_log_integral() {
    assert_eq!(interpret("D[LogGamma[x], x]").unwrap(), "PolyGamma[0, x]");
    assert_eq!(
      interpret("D[LogGamma[x^2], x]").unwrap(),
      "2*x*PolyGamma[0, x^2]"
    );
    assert_eq!(interpret("D[LogIntegral[x], x]").unwrap(), "Log[x]^(-1)");
    assert_eq!(interpret("D[LogIntegral[2 x], x]").unwrap(), "2/Log[2*x]");
  }

  // The trig/hyperbolic exponential integrals. D[SinIntegral] prints with the
  // named Sinc; the others give f[z]/z. Verified against wolframscript.
  #[test]
  fn d_si_ci_shi_chi() {
    assert_eq!(interpret("D[SinIntegral[x], x]").unwrap(), "Sinc[x]");
    assert_eq!(interpret("D[CosIntegral[x], x]").unwrap(), "Cos[x]/x");
    assert_eq!(interpret("D[SinhIntegral[x], x]").unwrap(), "Sinh[x]/x");
    assert_eq!(interpret("D[CoshIntegral[x], x]").unwrap(), "Cosh[x]/x");
    // Chain rule.
    assert_eq!(
      interpret("D[SinIntegral[x^2], x]").unwrap(),
      "2*x*Sinc[x^2]"
    );
    assert_eq!(interpret("D[CosIntegral[2 x], x]").unwrap(), "Cos[2*x]/x");
    assert_eq!(
      interpret("D[CoshIntegral[x^2], x]").unwrap(),
      "(2*Cosh[x^2])/x"
    );
    // A constant argument differentiates to 0.
    assert_eq!(interpret("D[SinIntegral[a], x]").unwrap(), "0");
  }

  // Factorial[z] = Gamma[1 + z], so D[z!, z] = Gamma[1 + z] PolyGamma[0, 1 + z].
  // The bare product's factor order is the long-standing Times-ordering
  // divergence (Woxi emits PolyGamma·Gamma, wolframscript Gamma·PolyGamma), so
  // these assertions use order-independent forms that match wolframscript
  // exactly: the structural difference (→ 0), and evaluation at integer points.
  #[test]
  fn d_factorial() {
    // Structural correctness, independent of factor ordering.
    assert_eq!(
      interpret("Simplify[D[x!, x] - Gamma[1 + x] PolyGamma[0, 1 + x]]")
        .unwrap(),
      "0"
    );
    // At x = 0: Gamma[1] PolyGamma[0, 1] = -EulerGamma.
    assert_eq!(interpret("D[x!, x] /. x -> 0").unwrap(), "-EulerGamma");
    // At x = 3: Gamma[4] PolyGamma[0, 4] = 6 (11/6 - EulerGamma).
    assert_eq!(
      interpret("D[x!, x] /. x -> 3").unwrap(),
      "6*(11/6 - EulerGamma)"
    );
    // Chain rule through a constant multiple: D[(2 n)!, n] at n = 0
    // = 2 Gamma[1] PolyGamma[0, 1] = -2 EulerGamma.
    assert_eq!(
      interpret("D[(2 n)!, n] /. n -> 0").unwrap(),
      "-2*EulerGamma"
    );
    // A constant factorial differentiates to 0.
    assert_eq!(interpret("D[3!, x]").unwrap(), "0");
  }

  // PolyGamma[n, z]:  D[PolyGamma[n, z], z] = PolyGamma[n+1, z].
  // PolyGamma[z] is the digamma PolyGamma[0, z], so its derivative is
  // PolyGamma[1, z].  Differentiating w.r.t. the order n has no elementary
  // form and must stay an unevaluated Derivative.
  #[test]
  fn d_polygamma() {
    assert_eq!(interpret("D[PolyGamma[x], x]").unwrap(), "PolyGamma[1, x]");
    assert_eq!(
      interpret("D[PolyGamma[2, x], x]").unwrap(),
      "PolyGamma[3, x]"
    );
    assert_eq!(
      interpret("D[PolyGamma[n, x], x]").unwrap(),
      "PolyGamma[1 + n, x]"
    );
    // Chain rule.
    assert_eq!(
      interpret("D[PolyGamma[x^2], x]").unwrap(),
      "2*x*PolyGamma[1, x^2]"
    );
    assert_eq!(
      interpret("D[PolyGamma[3, x^2], x]").unwrap(),
      "2*x*PolyGamma[4, x^2]"
    );
    // Derivative w.r.t. the order stays unevaluated.
    assert_eq!(
      interpret("D[PolyGamma[a, x], a]").unwrap(),
      "Derivative[1, 0][PolyGamma][a, x]"
    );
  }

  // Incomplete Beta: D[Beta[z, a, b], z] = z^(a-1) (1-z)^(b-1).
  #[test]
  fn d_incomplete_beta() {
    assert_eq!(
      interpret("D[Beta[x, a, b], x]").unwrap(),
      "(1 - x)^(-1 + b)*x^(-1 + a)"
    );
  }

  // Hypergeometric derivatives:
  //   D[Hypergeometric1F1[a, b, z], z] = (a/b) Hypergeometric1F1[a+1, b+1, z]
  //   D[Hypergeometric2F1[a, b, c, z], z] =
  //     (a b / c) Hypergeometric2F1[a+1, b+1, c+1, z]
  #[test]
  fn d_hypergeometric() {
    assert_eq!(
      interpret("D[Hypergeometric1F1[a, b, x], x]").unwrap(),
      "(a*Hypergeometric1F1[1 + a, 1 + b, x])/b"
    );
    assert_eq!(
      interpret("D[Hypergeometric2F1[a, b, c, x], x]").unwrap(),
      "(a*b*Hypergeometric2F1[1 + a, 1 + b, 1 + c, x])/c"
    );
    // Chain rule through a linear inner argument.
    assert_eq!(
      interpret("D[Hypergeometric1F1[a, b, x^2], x]").unwrap(),
      "(2*a*x*Hypergeometric1F1[1 + a, 1 + b, x^2])/b"
    );
  }

  #[test]
  fn d_airy() {
    assert_eq!(interpret("D[AiryAi[x], x]").unwrap(), "AiryAiPrime[x]");
    assert_eq!(interpret("D[AiryBi[x], x]").unwrap(), "AiryBiPrime[x]");
    assert_eq!(
      interpret("D[AiryAi[2 x], x]").unwrap(),
      "2*AiryAiPrime[2*x]"
    );
  }

  // AiryAiPrime/AiryBiPrime satisfy the Airy ODE y'' = z y.
  #[test]
  fn d_airy_prime() {
    assert_eq!(interpret("D[AiryAiPrime[x], x]").unwrap(), "x*AiryAi[x]");
    assert_eq!(interpret("D[AiryBiPrime[x], x]").unwrap(), "x*AiryBi[x]");
    assert_eq!(
      interpret("D[AiryAiPrime[2 x], x]").unwrap(),
      "4*x*AiryAi[2*x]"
    );
  }

  // Incomplete elliptic integrals differentiated w.r.t. the amplitude:
  //   D[EllipticF[phi, m], phi] = 1/Sqrt[1 - m Sin[phi]^2]
  //   D[EllipticE[phi, m], phi] = Sqrt[1 - m Sin[phi]^2]
  #[test]
  fn d_elliptic_incomplete() {
    assert_eq!(
      interpret("D[EllipticF[phi, m], phi]").unwrap(),
      "1/Sqrt[1 - m*Sin[phi]^2]"
    );
    assert_eq!(
      interpret("D[EllipticE[phi, m], phi]").unwrap(),
      "Sqrt[1 - m*Sin[phi]^2]"
    );
    // Chain rule through the amplitude.
    assert_eq!(
      interpret("D[EllipticF[2 x, m], x]").unwrap(),
      "2/Sqrt[1 - m*Sin[2*x]^2]"
    );
    assert_eq!(
      interpret("D[EllipticE[2 x, m], x]").unwrap(),
      "2*Sqrt[1 - m*Sin[2*x]^2]"
    );
    // A variable that appears in neither argument gives 0.
    assert_eq!(interpret("D[EllipticF[phi, m], a]").unwrap(), "0");
  }

  // Elliptic integrals differentiated w.r.t. the parameter m (closed forms
  // as returned by wolframscript).
  #[test]
  fn d_elliptic_parameter() {
    assert_eq!(
      interpret("D[EllipticK[m], m]").unwrap(),
      "(EllipticE[m] - (1 - m)*EllipticK[m])/(2*(1 - m)*m)"
    );
    assert_eq!(
      interpret("D[EllipticE[m], m]").unwrap(),
      "(EllipticE[m] - EllipticK[m])/(2*m)"
    );
    assert_eq!(
      interpret("D[EllipticE[p, m], m]").unwrap(),
      "(EllipticE[p, m] - EllipticF[p, m])/(2*m)"
    );
    assert_eq!(
      interpret("D[EllipticF[p, m], m]").unwrap(),
      "-1/2*EllipticE[p, m]/((-1 + m)*m) - EllipticF[p, m]/(2*m) + \
       Sin[2*p]/(4*(-1 + m)*Sqrt[1 - m*Sin[p]^2])"
    );
    assert_eq!(
      interpret("D[EllipticPi[n, m], m]").unwrap(),
      "(EllipticE[m]/(-1 + m) + EllipticPi[n, m])/(2*(-m + n))"
    );
    assert_eq!(
      interpret("D[EllipticK[x^2], x]").unwrap(),
      "(EllipticE[x^2] - (1 - x^2)*EllipticK[x^2])/(x*(1 - x^2))"
    );
    assert_eq!(
      interpret("Derivative[1][EllipticK]").unwrap(),
      "(EllipticE[#1] - (1 - #1)*EllipticK[#1])/(2*(1 - #1)*#1) & "
    );
  }

  // Regression: FindRoot near the m -> 1 singularity of EllipticK/EllipticE
  // needs the symbolic parameter derivative; without it the start point was
  // reported as non-numeric (FindRoot::nlnum).
  #[test]
  fn find_root_elliptic_near_singularity() {
    assert_eq!(
      interpret(
        "Abs[(e /. FindRoot[(EllipticE[e]/(1 - e^2) - EllipticK[e])/\
         (EllipticK[e] - EllipticE[e]) == 4.2333333333333325, \
         {e, 99999999/100000000}, MaxIterations -> 1000]) - \
         0.9489881646873574] < 10^-12"
      )
      .unwrap(),
      "True"
    );
  }

  // PolyLog[n, z]' = PolyLog[n-1, z]/z; ExpIntegralE[n, z]' = -ExpIntegralE[n-1, z].
  #[test]
  fn d_polylog_and_exp_integral_e() {
    assert_eq!(interpret("D[PolyLog[2, x], x]").unwrap(), "-(Log[1 - x]/x)");
    assert_eq!(interpret("D[PolyLog[3, x], x]").unwrap(), "PolyLog[2, x]/x");
    assert_eq!(
      interpret("D[PolyLog[n, x], x]").unwrap(),
      "PolyLog[-1 + n, x]/x"
    );
    assert_eq!(
      interpret("D[ExpIntegralE[n, x], x]").unwrap(),
      "-ExpIntegralE[-1 + n, x]"
    );
    assert_eq!(
      interpret("D[ExpIntegralE[2, x], x]").unwrap(),
      "-ExpIntegralE[1, x]"
    );
  }

  // Ramp[z] is flat below 0 and the identity above, with a corner at 0, so
  // D[Ramp[z], z] = Piecewise[{{0, z < 0}, {1, z > 0}}, Indeterminate].
  // (A composite argument keeps the chain-rule factor; Woxi does not yet
  // simplify the Piecewise conditions the way wolframscript does, so only the
  // direct form is asserted here.)
  #[test]
  fn d_ramp() {
    assert_eq!(
      interpret("D[Ramp[x], x]").unwrap(),
      "Piecewise[{{0, x < 0}, {1, x > 0}}, Indeterminate]"
    );
    // A constant argument differentiates to 0.
    assert_eq!(interpret("D[Ramp[5], x]").unwrap(), "0");
  }

  // wolframscript keeps the derivative of Sign as the unevaluated Sign'
  // (Derivative[1][Sign]), not the equivalent Abs'' (Derivative[2][Abs]).
  #[test]
  fn d_sign() {
    assert_eq!(
      interpret("D[Sign[x], x]").unwrap(),
      "Derivative[1][Sign][x]"
    );
    // Sign[2 x] simplifies to Sign[x] (positive scaling), so the result matches.
    assert_eq!(
      interpret("D[Sign[2 x], x]").unwrap(),
      "Derivative[1][Sign][x]"
    );
    // Composite argument keeps the chain-rule factor.
    assert_eq!(
      interpret("D[Sign[x^2], x]").unwrap(),
      "2*Sign[x]*Derivative[1][Sign][x]"
    );
    // Product rule.
    assert_eq!(
      interpret("D[x Sign[x], x]").unwrap(),
      "Sign[x] + x*Derivative[1][Sign][x]"
    );
    // Second derivative differentiates Sign' to Sign''.
    assert_eq!(
      interpret("D[Sign[x], {x, 2}]").unwrap(),
      "Derivative[2][Sign][x]"
    );
    // A constant argument differentiates to 0.
    assert_eq!(interpret("D[Sign[7], x]").unwrap(), "0");
  }

  // wolframscript keeps the derivative of Abs as the unevaluated Abs'
  // (Derivative[1][Abs]) because Abs is non-analytic, rather than Sign[x].
  #[test]
  fn d_abs() {
    assert_eq!(interpret("D[Abs[x], x]").unwrap(), "Derivative[1][Abs][x]");
    // Composite argument keeps the chain-rule factor (with positive scaling
    // 3x simplified to x, mirroring D[Abs[3 x], x] = 3 Abs'[x]).
    assert_eq!(
      interpret("D[Abs[3 x], x]").unwrap(),
      "3*Derivative[1][Abs][x]"
    );
    // Product rule.
    assert_eq!(
      interpret("D[x Abs[x], x]").unwrap(),
      "Abs[x] + x*Derivative[1][Abs][x]"
    );
    // Second derivative differentiates Abs' to Abs''.
    assert_eq!(
      interpret("D[Abs[x], {x, 2}]").unwrap(),
      "Derivative[2][Abs][x]"
    );
    // A constant argument differentiates to 0.
    assert_eq!(interpret("D[Abs[7], x]").unwrap(), "0");
    // Limits over the reals still resolve Abs'/Sign internally (regression):
    // Abs[x]/x -> -1 from below, +1 from above.
    assert_eq!(
      interpret("Limit[Abs[x]/x, x -> 0, Direction -> \"FromBelow\"]").unwrap(),
      "-1"
    );
  }

  // D[HeavisideTheta[z], z] = DiracDelta[z], with the chain rule for a
  // composite argument. Regression: this used to emit a garbage
  // Derivative[1][HeavisideTheta] from the generic chain rule.
  #[test]
  fn d_heaviside_theta() {
    assert_eq!(
      interpret("D[HeavisideTheta[x], x]").unwrap(),
      "DiracDelta[x]"
    );
    // A pure-scaling argument folds via the DiracDelta scaling law:
    // 2 DiracDelta[2 x] = 2 (DiracDelta[x]/2) = DiracDelta[x].
    assert_eq!(
      interpret("D[HeavisideTheta[2 x], x]").unwrap(),
      "DiracDelta[x]"
    );
    // Chain rule with a linear shift.
    assert_eq!(
      interpret("D[HeavisideTheta[x - 2], x]").unwrap(),
      "DiracDelta[-2 + x]"
    );
    // Chain rule with a nonlinear argument keeps the derivative factor.
    assert_eq!(
      interpret("D[HeavisideTheta[x^2 - 1], x]").unwrap(),
      "2*x*DiracDelta[-1 + x^2]"
    );
    // Constant multiple carries through.
    assert_eq!(
      interpret("D[3 HeavisideTheta[x], x]").unwrap(),
      "3*DiracDelta[x]"
    );
    // A constant argument differentiates to 0.
    assert_eq!(interpret("D[HeavisideTheta[a], x]").unwrap(), "0");
  }

  // KroneckerDelta is piecewise-constant, so its derivative is 0 for any
  // argument list. Regression: this used to emit Derivative[1][KroneckerDelta].
  #[test]
  fn d_kronecker_delta() {
    assert_eq!(interpret("D[KroneckerDelta[x], x]").unwrap(), "0");
    assert_eq!(interpret("D[KroneckerDelta[x, 2], x]").unwrap(), "0");
    assert_eq!(interpret("D[KroneckerDelta[x^2], x]").unwrap(), "0");
  }

  // Floor/Ceiling are locally constant with jumps at the integers:
  //   D[Floor[u], x]   = D[u, x] Piecewise[{{0, u > Floor[u]}},   Indeterminate]
  //   D[Ceiling[u], x] = D[u, x] Piecewise[{{0, u < Ceiling[u]}}, Indeterminate]
  // Regression: these used to emit Derivative[1][Floor]/[Ceiling].
  #[test]
  fn d_floor_ceiling() {
    assert_eq!(
      interpret("D[Floor[x], x]").unwrap(),
      "Piecewise[{{0, x > Floor[x]}}, Indeterminate]"
    );
    assert_eq!(
      interpret("D[Ceiling[x], x]").unwrap(),
      "Piecewise[{{0, x < Ceiling[x]}}, Indeterminate]"
    );
    // Chain-rule factor from a linear argument.
    assert_eq!(
      interpret("D[Floor[2 x], x]").unwrap(),
      "2*Piecewise[{{0, 2*x > Floor[2*x]}}, Indeterminate]"
    );
    // Chain-rule factor from a nonlinear argument.
    assert_eq!(
      interpret("D[Floor[x^2], x]").unwrap(),
      "2*x*Piecewise[{{0, x^2 > Floor[x^2]}}, Indeterminate]"
    );
    // A constant argument differentiates to 0.
    assert_eq!(interpret("D[Floor[5], x]").unwrap(), "0");
  }

  // The generic chain rule for an unknown function with a list-valued argument
  // must give a single Derivative[…][f][…] (with a structurally-matching list
  // of zero indices for the constant list argument), not a malformed list of
  // repeated terms.
  #[test]
  fn d_unknown_function_with_list_argument() {
    assert_eq!(
      interpret("D[f[x, {1, 2, 3}], x]").unwrap(),
      "Derivative[1, {0, 0, 0}][f][x, {1, 2, 3}]"
    );
    assert_eq!(
      interpret("D[g[{1, 2}, x], x]").unwrap(),
      "Derivative[{0, 0}, 1][g][{1, 2}, x]"
    );
    assert_eq!(
      interpret("D[f[x, {a, b}], x]").unwrap(),
      "Derivative[1, {0, 0}][f][x, {a, b}]"
    );
    // Scalar-only arguments are unaffected.
    assert_eq!(
      interpret("D[f[x, y], x]").unwrap(),
      "Derivative[1, 0][f][x, y]"
    );
  }

  // The same chain rule for an unknown function applied to N arguments must
  // also work when the function's head is itself a compound expression
  // (`Subscript[c, A]`, an `InterpolatingFunction[…]`) rather than a plain
  // symbol — a shape a PDE's dependent-variable list commonly takes
  // (`NDSolve[…, {Subscript[c, A], Subscript[c, B]}, …]`). Previously only
  // a compound head applied to exactly one argument differentiated; two or
  // more left the whole `D[…]` call unevaluated, which then produced
  // corrupted results downstream when a `ReplaceAll` following it
  // substituted through the still-unevaluated call's own arguments (both
  // the differentiation variable's slot and the function's own argument).
  #[test]
  fn d_unknown_compound_head_function_with_multiple_arguments() {
    assert_eq!(
      interpret("D[Subscript[c, A][x, y], x]").unwrap(),
      "Derivative[1, 0][Subscript[c, A]][x, y]"
    );
    assert_eq!(
      interpret("D[Subscript[c, A][x, y], y]").unwrap(),
      "Derivative[0, 1][Subscript[c, A]][x, y]"
    );
    // A single argument still works (the previously-supported case).
    assert_eq!(
      interpret("D[Subscript[c, A][x], x]").unwrap(),
      "Derivative[1][Subscript[c, A]][x]"
    );
    // Differentiating then substituting must differentiate first: the
    // regression this fixes had `x` in `D[…, x] /. x -> 1` get replaced
    // inside the still-unevaluated `D[…]` before it could differentiate,
    // corrupting both the function's argument and the derivative order.
    assert_eq!(
      interpret("D[Subscript[c, A][x, y], x] /. x -> 1").unwrap(),
      "Derivative[1, 0][Subscript[c, A]][1, y]"
    );
  }

  // Inverse error functions: D[InverseErf[z]] = (Sqrt[Pi]/2) E^(InverseErf[z]^2).
  #[test]
  fn d_inverse_erf() {
    assert_eq!(
      interpret("D[InverseErf[x], x]").unwrap(),
      "(E^InverseErf[x]^2*Sqrt[Pi])/2"
    );
    assert_eq!(
      interpret("D[InverseErf[x^2], x]").unwrap(),
      "E^InverseErf[x^2]^2*Sqrt[Pi]*x"
    );
  }

  #[test]
  fn d_inverse_erfc() {
    assert_eq!(
      interpret("D[InverseErfc[x], x]").unwrap(),
      "-1/2*(E^InverseErfc[x]^2*Sqrt[Pi])"
    );
    assert_eq!(
      interpret("D[InverseErfc[2 x], x]").unwrap(),
      "-(E^InverseErfc[2*x]^2*Sqrt[Pi])"
    );
  }

  #[test]
  fn n_erf_1() {
    // N[Erf[1], 20] — small argument, Taylor series path
    let result = interpret("N[Erf[1], 20]").unwrap();
    assert!(
      result.starts_with("0.84270079294971486934"),
      "N[Erf[1], 20] = {result}"
    );
  }

  #[test]
  fn n_erf_5() {
    // N[Erf[5], 20] — large argument, continued fraction path
    let result = interpret("N[Erf[5], 20]").unwrap();
    assert!(
      result.starts_with("0.99999999999846254020"),
      "N[Erf[5], 20] = {result}"
    );
  }

  #[test]
  fn n_erf_10() {
    // N[Erf[10], 20] — very large argument, result is 1 to 20 digits
    assert_eq!(interpret("N[Erf[10], 20]").unwrap(), "1.`20.");
  }

  #[test]
  fn n_erf_neg_10() {
    // Erf is odd: N[Erf[-10], 20] = -1
    assert_eq!(interpret("N[Erf[-10], 20]").unwrap(), "-1.`20.");
  }

  #[test]
  fn n_erfc_5() {
    // N[Erfc[5], 20] — continued fraction path
    let result = interpret("N[Erfc[5], 20]").unwrap();
    assert!(
      result.starts_with("1.53745979442803485018"),
      "N[Erfc[5], 20] = {result}"
    );
  }

  #[test]
  fn n_erfc_10() {
    // N[Erfc[10], 20] — very small result
    let result = interpret("N[Erfc[10], 20]").unwrap();
    assert!(
      result.starts_with("2.08848758376254475700"),
      "N[Erfc[10], 20] = {result}"
    );
  }

  #[test]
  fn n_erf_3() {
    // N[Erf[3], 20] — moderate argument, Taylor series path
    let result = interpret("N[Erf[3], 20]").unwrap();
    assert!(
      result.starts_with("0.99997790950300141455"),
      "N[Erf[3], 20] = {result}"
    );
  }
}

mod integrate_gaussian {
  use super::*;

  #[test]
  fn integrate_exp_neg_x_squared() {
    // ∫ Exp[-x^2] dx = (Sqrt[Pi]*Erf[x])/2
    assert_eq!(
      interpret("Integrate[Exp[-x^2], x]").unwrap(),
      "(Sqrt[Pi]*Erf[x])/2"
    );
  }

  #[test]
  fn integrate_exp_neg_3_x_squared() {
    // ∫ Exp[-3*x^2] dx = (Sqrt[Pi/3]*Erf[Sqrt[3]*x])/2
    assert_eq!(
      interpret("Integrate[Exp[-3*x^2], x]").unwrap(),
      "(Sqrt[Pi/3]*Erf[Sqrt[3]*x])/2"
    );
  }

  #[test]
  fn integrate_exp_neg_a_x_squared() {
    // ∫ Exp[-a*x^2] dx = (Sqrt[Pi/a]*Erf[Sqrt[a]*x])/2
    assert_eq!(
      interpret("Integrate[Exp[-a*x^2], x]").unwrap(),
      "(Sqrt[Pi]*Erf[Sqrt[a]*x])/(2*Sqrt[a])"
    );
  }

  // A positive x^2 coefficient gives the Erfi branch. Verified against
  // wolframscript.
  #[test]
  fn integrate_exp_pos_x_squared_gives_erfi() {
    assert_eq!(
      interpret("Integrate[Exp[x^2], x]").unwrap(),
      "(Sqrt[Pi]*Erfi[x])/2"
    );
    assert_eq!(
      interpret("Integrate[Exp[2 x^2], x]").unwrap(),
      "(Sqrt[Pi/2]*Erfi[Sqrt[2]*x])/2"
    );
    assert_eq!(
      interpret("Integrate[Exp[a x^2], x]").unwrap(),
      "(Sqrt[Pi]*Erfi[Sqrt[a]*x])/(2*Sqrt[a])"
    );
  }
}

// ∫ 1/Log[x] dx = LogIntegral[x], the reverse of D[LogIntegral[x]] = 1/Log[x].
// Verified against wolframscript.
mod integrate_log_integral {
  use super::*;

  #[test]
  fn one_over_log() {
    assert_eq!(
      interpret("Integrate[1/Log[x], x]").unwrap(),
      "LogIntegral[x]"
    );
    assert_eq!(
      interpret("Integrate[Log[x]^(-1), x]").unwrap(),
      "LogIntegral[x]"
    );
  }
}

// ∫ Sin[a x^2] dx = Sqrt[Pi/2]/Sqrt[a] FresnelS[Sqrt[a] Sqrt[2/Pi] x]
// (and FresnelC for Cos). Verified against wolframscript.
mod integrate_fresnel {
  use super::*;

  #[test]
  fn unit_coefficient() {
    assert_eq!(
      interpret("Integrate[Sin[x^2], x]").unwrap(),
      "Sqrt[Pi/2]*FresnelS[Sqrt[2/Pi]*x]"
    );
    assert_eq!(
      interpret("Integrate[Cos[x^2], x]").unwrap(),
      "Sqrt[Pi/2]*FresnelC[Sqrt[2/Pi]*x]"
    );
  }

  #[test]
  fn integer_coefficient() {
    assert_eq!(
      interpret("Integrate[Cos[3 x^2], x]").unwrap(),
      "Sqrt[Pi/6]*FresnelC[Sqrt[6/Pi]*x]"
    );
    // A perfect-square 2a collapses the radicals into Wolfram's mixed form.
    assert_eq!(
      interpret("Integrate[Sin[2 x^2], x]").unwrap(),
      "(Sqrt[Pi]*FresnelS[(2*x)/Sqrt[Pi]])/2"
    );
  }

  #[test]
  fn canonical_argument() {
    // The Fresnel convention: ∫ Sin[Pi x^2/2] dx = FresnelS[x].
    assert_eq!(
      interpret("Integrate[Sin[Pi x^2/2], x]").unwrap(),
      "FresnelS[x]"
    );
    assert_eq!(
      interpret("Integrate[Cos[Pi x^2/2], x]").unwrap(),
      "FresnelC[x]"
    );
  }

  #[test]
  fn symbolic_coefficient() {
    assert_eq!(
      interpret("Integrate[Sin[a x^2], x]").unwrap(),
      "(Sqrt[Pi/2]*FresnelS[Sqrt[a]*Sqrt[2/Pi]*x])/Sqrt[a]"
    );
  }
}

mod erfi {
  use super::*;

  #[test]
  fn erfi_zero() {
    assert_eq!(interpret("Erfi[0]").unwrap(), "0");
  }

  #[test]
  fn erfi_symbolic() {
    assert_eq!(interpret("Erfi[x]").unwrap(), "Erfi[x]");
  }

  #[test]
  fn erfi_negative_arg() {
    // Erfi[-x] = -Erfi[x] (odd function)
    assert_eq!(interpret("Erfi[-x]").unwrap(), "-Erfi[x]");
  }

  #[test]
  fn erfi_negative_integer() {
    // Erfi[-1] = -Erfi[1]
    assert_eq!(interpret("Erfi[-1]").unwrap(), "-Erfi[1]");
  }

  #[test]
  fn erfi_infinity() {
    assert_eq!(interpret("Erfi[Infinity]").unwrap(), "Infinity");
  }

  #[test]
  fn erfi_neg_infinity() {
    assert_eq!(interpret("Erfi[-Infinity]").unwrap(), "-Infinity");
  }

  #[test]
  fn erfi_real() {
    // Erfi[1.0] ≈ 1.6504257587975429
    let result = interpret("Erfi[1.0]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!(
      (val - 1.6504257587975429).abs() < 1e-10,
      "Erfi[1.0] = {result}"
    );
  }

  #[test]
  fn erfi_real_negative() {
    // Erfi[-1.0] = -Erfi[1.0]
    let result = interpret("Erfi[-1.0]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!(
      (val + 1.6504257587975429).abs() < 1e-10,
      "Erfi[-1.0] = {result}"
    );
  }

  #[test]
  fn erfi_listable() {
    assert_eq!(interpret("Erfi[{0, x}]").unwrap(), "{0, Erfi[x]}");
  }

  #[test]
  fn d_erfi_x() {
    // D[Erfi[x], x] = 2*E^(x^2)/Sqrt[Pi]
    assert_eq!(interpret("D[Erfi[x],x]").unwrap(), "(2*E^x^2)/Sqrt[Pi]");
  }

  #[test]
  fn n_erfi_1() {
    // N[Erfi[1], 20] — small argument, Taylor series
    let result = interpret("N[Erfi[1], 20]").unwrap();
    assert!(
      result.starts_with("1.65042575879754287602"),
      "N[Erfi[1], 20] = {result}"
    );
  }

  #[test]
  fn n_erfi_0() {
    let result = interpret("N[Erfi[0], 20]").unwrap();
    assert!(result.starts_with('0'), "N[Erfi[0], 20] = {result}");
  }

  #[test]
  fn n_erfi_half() {
    // N[Erfi[1/2], 20] ≈ 0.61427...
    let result = interpret("N[Erfi[1/2], 20]").unwrap();
    assert!(
      result.starts_with("0.61495209469651"),
      "N[Erfi[1/2], 20] = {result}"
    );
  }
}

mod big_o {
  use super::*;

  // Any term in the variable is expanded to the order of the O-term it is
  // added to (Demonstration TheNumberOfDistinctRealRootsOfARealPolynomial's
  // `Normal[(x + 1)^s (f /. x -> …) + O[x]^(s + 1)]` stayed unexpanded and
  // its recursion never ended).
  #[test]
  fn terms_expand_against_an_o_term() {
    assert_eq!(
      interpret(
        "{(1 + x)^2/(1 - x) + O[x]^3, Sin[x] + O[x]^4, Exp[x] + O[x, 1]^3}"
      )
      .unwrap(),
      "{SeriesData[x, 0, {1, 3, 4}, 0, 3, 1], SeriesData[x, 0, {1, 0, -1/6}, 1, 4, 1], \
       SeriesData[x, 1, {E, E, E/2}, 0, 3, 1]}"
    );
  }

  #[test]
  fn o_basic() {
    assert_eq!(interpret("O[x]").unwrap(), "SeriesData[x, 0, {}, 1, 1, 1]");
  }

  #[test]
  fn o_with_center() {
    assert_eq!(
      interpret("O[x, 1]").unwrap(),
      "SeriesData[x, 1, {}, 1, 1, 1]"
    );
  }

  // D threading over lists
  #[test]
  fn d_list_simple() {
    assert_eq!(interpret("D[{x^2, x^3}, x]").unwrap(), "{2*x, 3*x^2}");
  }

  #[test]
  fn d_list_trig() {
    assert_eq!(
      interpret("D[{Cos[x] + Sin[x], Sin[x]}, x]").unwrap(),
      "{Cos[x] - Sin[x], Cos[x]}"
    );
  }

  #[test]
  fn d_list_single_element() {
    assert_eq!(interpret("D[{x^2}, x]").unwrap(), "{2*x}");
  }

  #[test]
  fn d_list_higher_order() {
    assert_eq!(interpret("D[{x^3, x^4}, {x, 2}]").unwrap(), "{6*x, 12*x^2}");
  }

  #[test]
  fn d_list_nested() {
    // D should thread over the outer list
    assert_eq!(interpret("D[{x, x^2, x^3}, x]").unwrap(), "{1, 2*x, 3*x^2}");
  }
}

mod mixed_partial_derivatives {
  use super::*;

  #[test]
  fn d_two_variables() {
    assert_eq!(interpret("D[x^2 y, x, y]").unwrap(), "2*x");
  }

  #[test]
  fn d_two_variables_higher() {
    assert_eq!(interpret("D[x^2 y^3, x, y]").unwrap(), "6*x*y^2");
  }

  #[test]
  fn d_same_variable_twice() {
    assert_eq!(interpret("D[x^3, x, x]").unwrap(), "6*x");
  }

  #[test]
  fn d_three_variables() {
    assert_eq!(interpret("D[x^2 y^3, x, x, y]").unwrap(), "6*y^2");
  }

  #[test]
  fn d_mixed_with_list_spec() {
    assert_eq!(interpret("D[x^2 y^3, {x, 2}, y]").unwrap(), "6*y^2");
  }

  #[test]
  fn d_mixed_trig() {
    let result = interpret("D[Sin[x] Cos[y], x, y]").unwrap();
    assert!(
      result == "-(Cos[x]*Sin[y])" || result == "-Sin[y]*Cos[x]",
      "Got: {result}"
    );
  }
}

mod find_minimum {
  use super::*;

  // `Sqrt[t - Pi] Sqrt[1/(t - Pi)]` is a machine complex with a zero
  // imaginary part below Pi; Wolfram treats such a value as real
  // (OffsetSliderCrankMechanism).
  #[test]
  fn zero_imaginary_part_counts_as_real() {
    assert_eq!(
      interpret(
        "f[t_] := Sqrt[2.9375 + 0.5 Cos[t] + 2. Sin[t]^2 + Sqrt[t - Pi] \
         Sqrt[1/(t - Pi)] Sqrt[2.] Sqrt[-(-6.875 - Cos[t] + Cos[2 t]) Sin[t]^2]]; \
         {f[1.], Round[10^8 FindMinValue[f[t], {t, 1.}]]}"
      )
      .unwrap(),
      "{1.1373479991336972 + 0.*I, 96824584}"
    );
  }

  // Many variables with a coupling constraint: the starting points and the
  // sampling grid stay bounded instead of growing exponentially
  // (MethodOfSupportVectorRegression reached 14 GB).
  #[test]
  fn many_variables_stay_bounded() {
    assert_eq!(
      interpret(
        "x = Array[a, 8]; Round[10^4 First[NMinimize[{Total[x^2], Total[x] == 1}, x]]]"
      )
      .unwrap(),
      "1250"
    );
  }

  // Variables may be listed bare, indexed, or through a symbol holding the
  // list (OptimalTransportScheduling).
  #[test]
  fn variable_lists() {
    assert_eq!(
      interpret(
        "FindMinimum[{c[1] + 2 c[2], c[1] + c[2] == 1, c[1] >= 0, c[2] >= 0}, {c[1], c[2]}]"
      )
      .unwrap(),
      "{1., {c[1] -> 1., c[2] -> 0.}}"
    );
    assert_eq!(
      interpret(
        "vars = {c[1, 1], c[1, 2]}; FindMinimum[{3 c[1, 1] + 2 c[1, 2], \
         c[1, 1] + c[1, 2] == 1, Thread[vars >= 0]}, vars]"
      )
      .unwrap(),
      "{2., {c[1, 1] -> 0., c[1, 2] -> 1.}}"
    );
    assert_eq!(
      interpret("vv = {x, y}; FindMinimum[(x - 1)^2 + (y - 2)^2, vv]").unwrap(),
      "{0., {x -> 1., y -> 2.}}"
    );
  }

  // A trial point where the objective is not real ends the search with
  // FindMaximum::nrnum and the last point reached, instead of aborting.
  #[test]
  fn non_real_trial_point_is_nrnum() {
    clear_state();
    let r =
      woxi::interpret_with_stdout("FindMaximum[Log[x] - x, {x, 3}]").unwrap();
    assert!(r.result.starts_with("{-1."), "{}", r.result);
    assert!(
      r.warnings
        .iter()
        .any(|w| w.starts_with("FindMaximum::nrnum: The function value")
          && w.contains("is not a real number at {x} = ")),
      "{:?}",
      r.warnings
    );
  }

  #[test]
  fn quadratic_minimum() {
    clear_state();
    let result = interpret("FindMinimum[x^2 - 4 x + 5, {x, 0}]").unwrap();
    assert_eq!(result, "{1., {x -> 2.}}");
  }

  // The Newton iteration used to keep going once it sat at the rounding
  // floor of a large-magnitude root (the line search could no longer move,
  // so every remaining iteration repeated the last one), which made
  // squared-residual objectives built from `CDF` terms take minutes.
  #[test]
  fn stops_when_line_search_cannot_move() {
    clear_state();
    let result = interpret(
      "d1[z_, t_] = (Log[x/z] + (0.005 - 0.06 + 0.26^2/2) t)/(Sqrt[t]*0.26); \
       d2[z_, t_] = d1[z, t] - Sqrt[t]*0.26; \
       gk[z_, t_] = -0.005 Exp[-0.005 t] CDF[NormalDistribution[], d2[z, t]]*50 \
         + 0.06 Exp[-0.06 t] CDF[NormalDistribution[], d1[z, t]]*x; \
       vs[x_] = Exp[-0.03] CDF[NormalDistribution[], d1[50., 0.5]] x \
         - Exp[-0.0025] CDF[NormalDistribution[], d2[50., 0.5]]*50 \
         + 0.125 (gk[x, 0.0001] + gk[60.7, 0.25])/2 \
         + 0.125 (gk[60.7, 0.125] + gk[58.4, 0.375])/2; \
       cnt = 0; \
       sol = FindMinimum[(vs[x] - x + 50.)^2, {x, 60.7}, \
         MaxIterations -> 1000, StepMonitor :> (cnt++)]; \
       {cnt < 30, Abs[vs[x] - x + 50.] < 10^-6 /. sol[[2]]}",
    )
    .unwrap();
    assert_eq!(result, "{True, True}");
  }

  #[test]
  fn large_root_uses_relative_step_tolerance() {
    clear_state();
    let result = interpret(
      "sol = FindMinimum[(x*Erfc[-Log[0.02*x]/2.5] - 30)^2, {x, 60.}]; \
       Abs[x*Erfc[-Log[0.02*x]/2.5] - 30] < 10^-6 /. sol[[2]]",
    )
    .unwrap();
    assert_eq!(result, "True");
  }

  #[test]
  fn sin_minimum() {
    clear_state();
    let result = interpret("FindMinimum[Sin[x], {x, 5}]").unwrap();
    // Minimum of Sin near x=5 is at x = 3*Pi/2 ≈ 4.7124
    assert!(result.starts_with("{-1., {x -> 4.71238"));
  }

  #[test]
  fn x_cos_x_minimum() {
    clear_state();
    let result = interpret("FindMinimum[x Cos[x], {x, 2}]").unwrap();
    // Should find local minimum near x ≈ 3.4256
    assert!(result.starts_with("{-3.28837"));
  }

  #[test]
  fn quartic_minimum() {
    clear_state();
    let result = interpret("FindMinimum[x^4 - 3 x^2 + 2, {x, 2}]").unwrap();
    // Minimum near x ≈ 1.2247
    assert!(result.starts_with("{-0.25"));
    assert!(result.contains("x -> 1.224"));
  }

  #[test]
  fn multivariable_minimum() {
    clear_state();
    let result =
      interpret("FindMinimum[(x - 3)^2 + (y - 2)^2, {{x, 0}, {y, 0}}]")
        .unwrap();
    assert_eq!(result, "{0., {x -> 3., y -> 2.}}");
  }

  #[test]
  fn find_maximum_sin() {
    clear_state();
    let result = interpret("FindMaximum[Sin[x], {x, 1}]").unwrap();
    // Maximum of Sin near x=1 is at x = Pi/2 ≈ 1.5708
    assert!(result.starts_with("{1., {x -> 1.5707"));
  }

  #[test]
  fn find_minimum_bare_symbol_default_start() {
    // FindMinimum[f, x] uses Wolfram's automatic starting point x = 1
    clear_state();
    let result = interpret("FindMinimum[(x - 3)^2, x]").unwrap();
    assert_eq!(result, "{0., {x -> 3.}}");
  }

  #[test]
  fn find_max_value_univariate() {
    clear_state();
    let result = interpret("FindMaxValue[-2*x^2 - 3*x + 5, x]").unwrap();
    assert_eq!(result, "6.125");
  }

  #[test]
  fn find_max_value_with_start() {
    clear_state();
    let result = interpret("FindMaxValue[Sin[x], {x, 2}]").unwrap();
    assert_eq!(result, "1.");
  }

  #[test]
  fn find_max_value_multivariate_bare_symbols() {
    // {x, y} is a list of variables with automatic starting points,
    // not a {var, start} pair
    clear_state();
    let result = interpret("FindMaxValue[Sin[x]*Sin[2*y], {x, y}]").unwrap();
    assert_eq!(result, "1.");
  }

  #[test]
  fn find_min_value_univariate() {
    clear_state();
    let result = interpret("FindMinValue[x^2 - 3 x + 2, x]").unwrap();
    assert_eq!(result, "-0.25");
  }

  #[test]
  fn find_min_value_with_start() {
    clear_state();
    let result = interpret("FindMinValue[Cos[x], {x, 3}]").unwrap();
    assert_eq!(result, "-1.");
  }

  #[test]
  fn find_min_value_bare_symbol() {
    clear_state();
    let result = interpret("FindMinValue[Sin[x], x]").unwrap();
    assert_eq!(result, "-1.");
  }

  #[test]
  fn find_min_value_multivariate() {
    clear_state();
    let result =
      interpret("FindMinValue[(x - 3)^2 + (y - 2)^2, {{x, 0}, {y, 0}}]")
        .unwrap();
    assert_eq!(result, "0.");
  }

  #[test]
  fn find_maximum_multivariate_newton_convergence() {
    // Regression: plain gradient descent stalled at ~0.9967 within the
    // iteration budget; the damped-Newton step converges to the exact
    // maximum value 1.
    clear_state();
    let result =
      interpret("FindMaximum[Sin[x]*Sin[2*y], {{x, 2}, {y, 1}}]").unwrap();
    assert!(result.starts_with("{1., {x -> 1.5707"));
  }

  #[test]
  fn find_maximum_negative_quadratic() {
    clear_state();
    let result = interpret("FindMaximum[-(x - 5)^2 + 10, {x, 0}]").unwrap();
    assert!(result.starts_with("{10., {x -> 5."));
  }

  #[test]
  fn quadratic_with_tiny_coefficient() {
    // Regression: a quadratic scaled by 10^-30 has gradient ~10^-30
    // and Hessian ~10^-30, so the Newton step (-grad/Hess) is still
    // O(1) and reaches the exact minimum in one iteration. The earlier
    // implementation declared convergence on |grad| < 1e-15 *before*
    // even attempting the step and froze at the starting point.
    clear_state();
    let result = interpret("FindMinimum[10*^-30 *(x-3)^2+2., {x, 1}]").unwrap();
    assert_eq!(result, "{2., {x -> 3.}}");
  }

  #[test]
  fn maximum_with_tiny_coefficient() {
    clear_state();
    let result =
      interpret("FindMaximum[-10*^-30 *(x-3)^2+2., {x, 1}]").unwrap();
    assert_eq!(result, "{2., {x -> 3.}}");
  }

  #[test]
  fn constrained_maximum_reports_that_it_cannot_monitor_steps() {
    // A constrained FindMaximum (the `{f, cons}` form) is solved by a
    // global sampler with a local refinement, not by an iterative method
    // whose steps mean anything to the caller. Wolfram reports `noopmon`
    // for a `StepMonitor :> Sow[...]` on such a call and fires no monitor
    // at all, so Reap comes back with no tag groups.
    clear_state();
    let r = woxi::interpret_with_stdout(
      "p = Reap[FindMaximum[{-((x - 2)^2 + (y - 3)^2), \
       0 < x < 10 && 0 < y < 10}, {{x, 5}, {y, 5}}, \
       StepMonitor :> Sow[{x, y}]]]; Length[p[[2]]]",
    )
    .unwrap();
    assert_eq!(r.result, "0");
    assert!(r.warnings[0].contains(
      "FindMaximum::noopmon: The optimization was solved by an algorithm \
       that does not provide monitoring information."
    ));
  }

  #[test]
  fn unconstrained_find_minimum_fires_step_monitor() {
    // A quadratic converges in a single Newton step, so the monitor fires
    // once, at the minimum.
    clear_state();
    assert_eq!(
      interpret(
        "Reap[FindMinimum[(x - 2)^2, {x, 5}, StepMonitor :> Sow[x]]][[2]]"
      )
      .unwrap(),
      "{{2.}}"
    );
  }

  #[test]
  fn unconstrained_find_maximum_fires_evaluation_monitor() {
    clear_state();
    assert_eq!(
      interpret(
        "{r, {l}} = Reap[FindMaximum[-(x - 1)^2, {x, 0}, \
         EvaluationMonitor :> Sow[x]]]; Length[l] > 0"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn find_minimum_honors_max_iterations() {
    clear_state();
    assert_eq!(
      interpret(
        "Reap[FindMinimum[(x - 3)^4, {x, 0}, MaxIterations -> 2, \
         StepMonitor :> Sow[x]]][[2, 1]] // Length"
      )
      .unwrap(),
      "2"
    );
  }

  #[test]
  fn find_root_fires_step_monitor_per_iteration() {
    // One firing per Newton step; the last step is the reported root.
    clear_state();
    assert_eq!(
      interpret(
        "r = Reap[FindRoot[Cos[x] - x, {x, 1}, StepMonitor :> Sow[x]]]; \
         {Length[r[[2, 1]]] > 1, Last[r[[2, 1]]] == (x /. r[[1]])}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn find_root_settled_iteration_matches_monitored_run() {
    // A residual whose rounding error exceeds the tolerance never reaches
    // |f| < tol; the settled iteration is skipped ahead, which must land on
    // the same root as the full run that a StepMonitor forces.
    clear_state();
    assert_eq!(
      interpret(
        "f[T_] := Exp[31.233 - 1090.44/T - 3.30115 Log[T] + 4.05692*10^-5 T^2]; \
         a = T /. FindRoot[f[T] == 101.325, {T, 90}]; \
         b = T /. FindRoot[f[T] == 101.325, {T, 90}, StepMonitor :> Null]; \
         {a == b, Abs[f[a] - 101.325] < 10^-10}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn multivariate_find_root_step_monitor_sees_variables_through_a_list() {
    // The monitor reaches the variables via `vars`; each firing sees the
    // iterate as a point, and the last one is the solution.
    clear_state();
    assert_eq!(
      interpret(
        "vars = {x, y}; r = Reap[FindRoot[{Sin[x] == y, x^2 + y^2 == 1}, \
         Transpose[{vars, {3.7, 5.7}}], StepMonitor :> Sow[vars]]]; \
         {Length[r[[2, 1]]] > 1, Last[r[[2, 1]]] == (vars /. r[[1]])}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn find_minimum_step_monitor_sees_variables_through_a_list() {
    // The monitor reaches the variables indirectly via `vars`; they must be
    // bound to the current point while it runs.
    clear_state();
    assert_eq!(
      interpret(
        "vars = {x, y}; Reap[FindMinimum[(x - 1)^2 + (y + 2)^2, \
         Transpose[{vars, {3., 3.}}], StepMonitor :> Sow[vars]]][[2]]"
      )
      .unwrap(),
      "{{{1., -2.}}}"
    );
  }

  #[test]
  fn constrained_maximum_without_step_monitor_unaffected() {
    // The StepMonitor plumbing must not change the plain constrained
    // FindMaximum result when the option isn't supplied. Rounded because
    // Woxi lands exactly on the optimum where wolframscript's interior
    // point method stops a few nanometres short of it.
    clear_state();
    let result = interpret(
      "sol = FindMaximum[{-((x - 2)^2 + (y - 3)^2), \
       0 < x < 10 && 0 < y < 10}, {{x, 5}, {y, 5}}]; \
       {Round[sol[[1]], 10^-6], Round[x /. sol[[2]], 10^-6], \
       Round[y /. sol[[2]], 10^-6]}",
    )
    .unwrap();
    assert_eq!(result, "{0, 2, 3}");
  }

  #[test]
  fn constrained_maximum_over_black_box_function() {
    // Regression: an objective built on a function Woxi can only evaluate
    // numerically (no symbolic derivative rule, here a distribution's CDF)
    // must not be mistaken for one with a valid symbolic gradient — that
    // silently broke optimization, converging on a fixed grid-search sample
    // instead of refining it. The maximum of CDF[NormalDistribution[],x-c]
    // over a bounded x range is at the upper bound.
    clear_state();
    let result = interpret(
      "s = FindMaximum[{CDF[NormalDistribution[], x - 3], 0 < x < 5}, \
       {x, 1}]; {Round[s[[1]], 10^-4], Round[x /. s[[2]], 10^-4]}",
    )
    .unwrap();
    assert_eq!(result, "{2443/2500, 5}");
  }

  #[test]
  fn bounded_spec_leaves_an_interior_optimum_untouched() {
    // FindMinimum[f, {x, x0, xmin, xmax}] constrains x to [xmin, xmax]
    // throughout the search, but when the unconstrained optimum already
    // lies inside that range it must be found exactly, same as the plain
    // {x, x0} form.
    clear_state();
    let result =
      interpret("FindMinimum[(x - 3)^2 + 2., {x, 0, -10, 10}]").unwrap();
    assert_eq!(result, "{2., {x -> 3.}}");
  }

  #[test]
  fn bounded_spec_clamps_an_optimum_outside_the_range() {
    // The unconstrained minimum of (x-3)^2 is at x = 3, outside [0, 2];
    // the constrained search must stop at the boundary x = 2 instead.
    clear_state();
    let result = interpret("FindMinimum[(x - 3)^2, {x, 1, 0, 2}]").unwrap();
    assert_eq!(result, "{1., {x -> 2.}}");
  }

  #[test]
  fn bounded_spec_clamps_a_maximum_outside_the_range() {
    // FindMaximum with the same bounded spec: the unconstrained maximum
    // of -(x-3)^2 is at x = 3, outside [-5, 1], so the search must stop
    // at the boundary x = 1.
    clear_state();
    let result = interpret("FindMaximum[-(x - 3)^2, {x, 0, -5, 1}]").unwrap();
    assert_eq!(result, "{-4., {x -> 1.}}");
  }

  #[test]
  fn bounded_spec_multivariable_clamps_each_variable_independently() {
    // Each {var, x0, xmin, xmax} triple in the multivariable form bounds
    // only its own variable. The unconstrained minimum of
    // (x-3)^2+(y-2)^2 is at {3, 2}; with x bounded to [0, 1] and y left
    // free (still inside its own wide bounds), only x should clamp, to
    // x = 1, leaving y = 2 and a value of (1-3)^2 + (2-2)^2 = 4.
    clear_state();
    let result = interpret(
      "FindMinimum[(x - 3)^2 + (y - 2)^2, {{x, 0, 0, 1}, {y, 0, -10, 10}}]",
    )
    .unwrap();
    assert_eq!(result, "{4., {x -> 1., y -> 2.}}");
  }

  #[test]
  fn each_variable_spec_as_its_own_trailing_argument() {
    // Wolfram accepts `FindMinimum[f, {x, x0}, {y, y0}]` as an alternate
    // spelling of the combined-list form `FindMinimum[f, {{x, x0}, {y,
    // y0}}]`; each variable spec is its own positional argument instead
    // of being wrapped together. Previously only `args[1]` was read for
    // variable specs, so `y` stayed completely unbound here and the
    // trailing spec was silently treated as an (unrecognized) option.
    clear_state();
    let result =
      interpret("FindMinimum[(x - 1)^2 + (y - 2)^2, {x, 0}, {y, 0}]").unwrap();
    assert_eq!(result, "{0., {x -> 1., y -> 2.}}");
  }

  #[test]
  fn each_variable_spec_as_its_own_trailing_argument_with_options() {
    // Trailing options after every variable spec argument still parse
    // as options rather than being mistaken for one more variable spec.
    clear_state();
    let result = interpret(
      "FindMinimum[(x - 1)^2 + (y - 2)^2, {x, 0}, {y, 0}, MaxIterations -> 50]",
    )
    .unwrap();
    assert_eq!(result, "{0., {x -> 1., y -> 2.}}");
  }

  #[test]
  fn maximize_with_each_variable_spec_as_its_own_trailing_argument() {
    clear_state();
    let result =
      interpret("FindMaximum[-((x - 1)^2 + (y - 2)^2), {x, 0}, {y, 0}]")
        .unwrap();
    assert_eq!(result, "{0., {x -> 1., y -> 2.}}");
  }

  #[test]
  fn numeric_only_objective_falls_back_to_derivative_free_search() {
    // `f[k_?NumericQ, a_?NumericQ] := …` is the standard idiom for an
    // objective that must not be differentiated symbolically (e.g. one
    // built from `NDSolve`/`ReplaceAll`, as in a least-squares fit).
    // `differentiate_expr` then falls back to an unevaluated
    // `Derivative[…][…]` form that never reduces to a real number, which
    // used to make the whole search abort with
    // "Cannot evaluate expression numerically" instead of falling back to
    // a derivative-free method the way Wolfram does.
    clear_state();
    let result = interpret(
      "myFindMinObjective[k_?NumericQ, a_?NumericQ] := (k - 2)^2 + (a - 3)^2; \
       Round[{#[[1]], {k, a} /. #[[2]]} &[\
         FindMinimum[myFindMinObjective[k, a], {k, 0}, {a, 0}]], 10^-6]",
    )
    .unwrap();
    assert_eq!(result, "{0, {2, 3}}");
  }

  #[test]
  fn numeric_only_objective_from_either_side_converges() {
    // A simplex straddling the optimum symmetrically has equal values at
    // both vertices; that alone must not stop the search.
    clear_state();
    assert_eq!(
      interpret(
        "f[k_?NumericQ] := -((k - 4)^2); {FindMaximum[f[k], {k, 0}], \
         FindMinimum[-f[k], {k, 0}], FindMaximum[f[k], {k, 0.5}]}"
      )
      .unwrap(),
      "{{0., {k -> 4.}}, {0., {k -> 4.}}, {0., {k -> 4.}}}"
    );
  }

  #[test]
  fn numeric_only_objective_single_variable_falls_back_too() {
    clear_state();
    let result = interpret(
      "myFindMaxObjective[k_?NumericQ] := -((k - 4)^2); \
       FindMaximum[myFindMaxObjective[k], {k, 0}]",
    )
    .unwrap();
    assert_eq!(result, "{0., {k -> 4.}}");
  }

  #[test]
  fn numeric_only_objective_with_list_argument_falls_back_too() {
    // As part of a scheduled QA routine, Woxi Studio was tested against a
    // randomly sampled Wolfram Demonstration notebook whose Manipulate fit
    // a model by maximizing a `_?NumberQ`-guarded log-likelihood function
    // that also took the (fixed, already-evaluated) dataset as its own
    // List-valued argument — e.g. `loglik[data_List, a_?NumberQ,
    // b_?NumberQ] := …`. Differentiating that opaque call twice (building
    // the Hessian) represents "no dependence on `a`/`b` here" for the
    // constant `data` argument with a matching-shape list of zero
    // derivative orders (as Wolfram's own `Derivative` does for vector
    // arguments), but re-differentiating an already list-shaped first
    // derivative that way isn't implemented for every case and used to
    // hard-error with "Binary operation expects 2 arguments" instead of
    // falling back to the same derivative-free search the plain
    // `_?NumericQ` case above already falls back to. This is a
    // self-authored, construct-equivalent example (an invented objective
    // over a made-up dataset, not the specific Demonstration's code or
    // data, which is copyrighted).
    clear_state();
    let result = interpret(
      "loglik[data_List, a_?NumberQ, b_?NumberQ] := \
         -((Total[data] - a)^2 + (Length[data] - b)^2); \
       Round[{#[[1]], {a, b} /. #[[2]]} &[\
         FindMaximum[loglik[Table[1., {50}], a, b], {{a, 0}, {b, 0}}]], 10^-6]",
    )
    .unwrap();
    assert_eq!(result, "{0, {50, 50}}");
  }
}

mod dt {
  use super::*;

  // Dt with a variable threads over an equation, like the one-argument form.
  #[test]
  fn threads_over_equations() {
    assert_eq!(
      interpret("Dt[x^2 + y == 1, x]").unwrap(),
      "2*x + Dt[y, x] == 0"
    );
    assert_eq!(
      interpret("Dt[x^3 == y, {x, 2}]").unwrap(),
      "6*x == Dt[y, {x, 2}]"
    );
    assert_eq!(
      interpret("Solve[Dt[z^2*(1 + z^2) == 0, z], z]").unwrap(),
      "{{z -> 0}, {z -> -I/Sqrt[2]}, {z -> I/Sqrt[2]}}"
    );
  }

  #[test]
  fn constant() {
    assert_eq!(interpret("Dt[5, x]").unwrap(), "0");
  }

  #[test]
  fn same_variable() {
    assert_eq!(interpret("Dt[x, x]").unwrap(), "1");
  }

  #[test]
  fn other_variable() {
    assert_eq!(interpret("Dt[y, x]").unwrap(), "Dt[y, x]");
  }

  #[test]
  fn polynomial() {
    assert_eq!(interpret("Dt[x^2, x]").unwrap(), "2*x");
  }

  #[test]
  fn threads_over_equation() {
    assert_eq!(
      interpret("Dt[x^2 + y^2 == 1]").unwrap(),
      "2*x*Dt[x] + 2*y*Dt[y] == 0"
    );
    assert_eq!(interpret("Dt[y == x^2]").unwrap(), "Dt[y] == 2*x*Dt[x]");
  }

  #[test]
  fn product_with_dependent_var() {
    assert_eq!(interpret("Dt[x*y, x]").unwrap(), "y + x*Dt[y, x]");
  }

  #[test]
  fn sum_with_dependent_var() {
    assert_eq!(interpret("Dt[x^2 + y^2, x]").unwrap(), "2*x + 2*y*Dt[y, x]");
  }

  #[test]
  fn sin_of_same_var() {
    assert_eq!(interpret("Dt[Sin[x], x]").unwrap(), "Cos[x]");
  }

  #[test]
  fn log_of_same_var() {
    assert_eq!(interpret("Dt[Log[x], x]").unwrap(), "x^(-1)");
  }

  #[test]
  fn cubic_polynomial() {
    assert_eq!(interpret("Dt[x^3 + 2*x, x]").unwrap(), "2 + 3*x^2");
  }

  // One-argument Dt is the total differential: sum of D[expr, v] * Dt[v] over
  // the free variables v.
  #[test]
  fn total_differential_monomial() {
    assert_eq!(interpret("Dt[x^2]").unwrap(), "2*x*Dt[x]");
    assert_eq!(interpret("Dt[x y]").unwrap(), "y*Dt[x] + x*Dt[y]");
    assert_eq!(
      interpret("Dt[x y z]").unwrap(),
      "y*z*Dt[x] + x*z*Dt[y] + x*y*Dt[z]"
    );
    assert_eq!(interpret("Dt[a x^2]").unwrap(), "x^2*Dt[a] + 2*a*x*Dt[x]");
  }

  #[test]
  fn total_differential_sum_and_quotient() {
    assert_eq!(interpret("Dt[x + y]").unwrap(), "Dt[x] + Dt[y]");
    assert_eq!(interpret("Dt[x^2 + y^2]").unwrap(), "2*x*Dt[x] + 2*y*Dt[y]");
    assert_eq!(interpret("Dt[x/y]").unwrap(), "Dt[x]/y - (x*Dt[y])/y^2");
    assert_eq!(interpret("Dt[Log[x]]").unwrap(), "Dt[x]/x");
    assert_eq!(interpret("Dt[E^x]").unwrap(), "E^x*Dt[x]");
  }

  #[test]
  fn total_differential_constants_and_bare() {
    assert_eq!(interpret("Dt[5]").unwrap(), "0");
    assert_eq!(interpret("Dt[Pi]").unwrap(), "0");
    assert_eq!(interpret("Dt[x]").unwrap(), "Dt[x]");
    assert_eq!(interpret("Dt[c]").unwrap(), "Dt[c]");
  }

  // `Dt[f, {x, n}]` is the n-fold total derivative. Rodrigues's formulas
  // (Demonstrations on the special functions of quantum mechanics are
  // written with them) use exactly this spelling.
  #[test]
  fn higher_order_with_integer_count() {
    assert_eq!(interpret("Dt[x^3, {x, 0}]").unwrap(), "x^3");
    assert_eq!(interpret("Dt[x^3, {x, 1}]").unwrap(), "3*x^2");
    assert_eq!(interpret("Dt[x^2, {x, 2}]").unwrap(), "2");
    assert_eq!(interpret("Dt[x^4, {x, 3}]").unwrap(), "24*x");
    assert_eq!(interpret("Dt[Sin[x], {x, 2}]").unwrap(), "-Sin[x]");
  }

  // A dependent variable's own derivative grows another argument instead of
  // nesting, and the arguments come back in canonical shape: repeats fold
  // into `{x, n}` and the variables are sorted.
  #[test]
  fn higher_order_carries_dependent_variables() {
    assert_eq!(
      interpret("Dt[x y, {x, 2}]").unwrap(),
      "2*Dt[y, x] + x*Dt[y, {x, 2}]"
    );
    assert_eq!(interpret("Dt[Dt[y, x], x]").unwrap(), "Dt[y, {x, 2}]");
    assert_eq!(interpret("Dt[y, x, x, x]").unwrap(), "Dt[y, {x, 3}]");
    assert_eq!(interpret("Dt[Dt[y, x], w]").unwrap(), "Dt[y, w, x]");
    assert_eq!(interpret("Dt[y, x, z, x]").unwrap(), "Dt[y, {x, 2}, z]");
  }

  // A held total derivative does not depend on the symbol it differentiates,
  // so differentiating it by that symbol again gives 0.
  #[test]
  fn held_derivative_of_its_own_symbol_is_zero() {
    assert_eq!(interpret("Dt[Dt[y, x], y]").unwrap(), "0");
    assert_eq!(interpret("Dt[Dt[x, y], x]").unwrap(), "0");
    assert_eq!(interpret("Dt[Dt[z, x], y]").unwrap(), "Dt[z, x, y]");
  }

  // A symbolic order cannot be carried out, so the call is held.
  #[test]
  fn higher_order_with_symbolic_count_is_held() {
    assert_eq!(
      interpret("Dt[E^(-x^2), {x, n}]").unwrap(),
      "Dt[E^(-x^2), {x, n}]"
    );
    assert_eq!(
      interpret("Dt[(x^2 - 1)^n, {x, n}]").unwrap(),
      "Dt[(-1 + x^2)^n, {x, n}]"
    );
  }

  // Dt[f, x1, x2, …] differentiates against each variable in turn.
  #[test]
  fn multiple_variables() {
    assert_eq!(interpret("Dt[x^3, x, x]").unwrap(), "6*x");
    assert_eq!(interpret("Dt[x y, x, y]").unwrap(), "1 + Dt[x, y]*Dt[y, x]");
  }
}

mod minimize {
  use super::*;

  // Constraints that are not plain bounds are reduced to the interval they
  // describe first.
  #[test]
  fn nonlinear_constraint_in_one_variable() {
    assert_eq!(
      interpret(
        "{Maximize[{x, x^2 <= 4}, x], Minimize[{x, x^2 <= 4}, x], \
          Maximize[{x^3 - x, x^2 <= 4}, x], Maximize[{x, x^2 + 2 x <= 3}, x], \
          Maximize[{Sin[x], x^2 <= 4}, x]}"
      )
      .unwrap(),
      "{{2, {x -> 2}}, {-2, {x -> -2}}, {6, {x -> 2}}, {1, {x -> 1}}, \
       {1, {x -> Pi/2}}}"
    );
  }

  // An optimum on an excluded boundary comes with ::wksol.
  #[test]
  fn optimum_on_a_strict_boundary_warns() {
    let r =
      woxi::interpret_with_stdout("Maximize[{x, -2 < x < 2}, x]").unwrap();
    assert_eq!(r.result, "{2, {x -> 2}}");
    assert_eq!(
      r.warnings,
      vec![
        "Maximize::wksol: Warning: there is no maximum in the region in which \
         the objective function is defined and the constraints are satisfied; \
         a result on the boundary will be returned."
      ]
    );
    let r =
      woxi::interpret_with_stdout("Minimize[{x^2, 1 < x < 2}, x]").unwrap();
    assert_eq!(r.result, "{1, {x -> 1}}");
    assert_eq!(
      r.warnings,
      vec![
        "Minimize::wksol: Warning: there is no minimum in the region in which \
         the objective function is defined and the constraints are satisfied; \
         returning a result on the boundary."
      ]
    );
    let r =
      woxi::interpret_with_stdout("Maximize[{-x^2, -1 < x < 2}, x]").unwrap();
    assert_eq!(r.result, "{0, {x -> 0}}");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }

  // A coupled convex quadratic is minimized at the joint critical point;
  // Sqrt of it at the same point.
  #[test]
  fn coupled_convex_quadratic() {
    assert_eq!(
      interpret("Minimize[(x - 1)^2 + (y - 2)^2 + (x + y + 2)^2, {x, y}]")
        .unwrap(),
      "{25/3, {x -> -2/3, y -> 1/3}}"
    );
    assert_eq!(
      interpret(
        "Minimize[Sqrt[(x - 1)^2 + (y - 2)^2 + (x + y + 2)^2], {x, y}]"
      )
      .unwrap(),
      "{5/Sqrt[3], {x -> -2/3, y -> 1/3}}"
    );
    assert_eq!(
      interpret("Maximize[-(x - 1)^2 - (y - 2)^2 - (x + y + 2)^2 + 1, {x, y}]")
        .unwrap(),
      "{-22/3, {x -> -2/3, y -> 1/3}}"
    );
    assert_eq!(interpret("MinValue[(x y - 3)^2 + 1, {x, y}]").unwrap(), "1");
  }

  // Equation constraints are eliminated; even powers of Abs of a real
  // expression drop the Abs (EuclideanDistance).
  #[test]
  fn equation_constraints_eliminated() {
    assert_eq!(
      interpret(
        "Minimize[{x^2 + y^2 + z^2, x + y == 1, y + z == 2}, {x, y, z}]"
      )
      .unwrap(),
      "{2, {x -> 0, y -> 1, z -> 1}}"
    );
    assert_eq!(
      interpret(
        "Minimize[{EuclideanDistance[{x, y, z}, {1, 2, 3}], {1, x, y, z} . {-1, 1, 1, 1} == 0}, {x, y, z}]"
      )
      .unwrap(),
      "{5/Sqrt[3], {x -> -2/3, y -> 1/3, z -> 4/3}}"
    );
    assert_eq!(
      interpret("Minimize[Abs[x - 1]^2 + 3, x]").unwrap(),
      "{3, {x -> 1}}"
    );
    assert_eq!(
      interpret("Maximize[{x y, x + y == 1}, {x, y}]").unwrap(),
      "{1/4, {x -> 1/2, y -> 1/2}}"
    );
  }

  // --- Unconstrained single-variable ---

  #[test]
  fn quadratic_exact() {
    // x^2 - 4x + 5 has minimum 1 at x=2
    assert_eq!(
      interpret("Minimize[x^2 - 4*x + 5, x]").unwrap(),
      "{1, {x -> 2}}"
    );
  }

  #[test]
  fn quadratic_list_var() {
    // Same, but var given as {x}
    assert_eq!(
      interpret("Minimize[x^2 - 4*x + 5, {x}]").unwrap(),
      "{1, {x -> 2}}"
    );
  }

  #[test]
  fn cubic_unbounded() {
    // x^3 has no lower bound
    assert_eq!(
      interpret("Minimize[x^3, x]").unwrap(),
      "{-Infinity, {x -> -Infinity}}"
    );
  }

  // The kink of Abs[g(x)] (where g == 0) is the minimizer of a convex objective.
  #[test]
  fn abs_kink_minimum() {
    assert_eq!(
      interpret("Minimize[Abs[x - 3], x]").unwrap(),
      "{0, {x -> 3}}"
    );
    assert_eq!(interpret("Minimize[Abs[x], x]").unwrap(), "{0, {x -> 0}}");
    assert_eq!(
      interpret("Minimize[Abs[x + 2] + 1, x]").unwrap(),
      "{1, {x -> -2}}"
    );
    assert_eq!(
      interpret("Minimize[Abs[2*x - 4], x]").unwrap(),
      "{0, {x -> 2}}"
    );
    assert_eq!(
      interpret("Minimize[3*Abs[x - 1], x]").unwrap(),
      "{0, {x -> 1}}"
    );
  }

  #[test]
  fn abs_kink_maximum() {
    assert_eq!(
      interpret("Maximize[-Abs[x - 5], x]").unwrap(),
      "{0, {x -> 5}}"
    );
    assert_eq!(
      interpret("Maximize[10 - Abs[x], x]").unwrap(),
      "{10, {x -> 0}}"
    );
  }

  // A concave Abs kink is a maximum, not a minimum: the objective runs off to
  // -Infinity, so Minimize reports the unbounded result rather than mistaking
  // the kink for a minimum.
  #[test]
  fn concave_abs_not_reported_as_minimum() {
    assert_eq!(
      interpret("Minimize[-Abs[x], x]").unwrap(),
      "{-Infinity, {x -> -Infinity}}"
    );
    assert_eq!(
      interpret("Minimize[-Abs[x - 5], x]").unwrap(),
      "{-Infinity, {x -> -Infinity}}"
    );
  }

  // Objectives with negative powers (Laurent/rational) must not overflow when
  // extracting polynomial coefficients. x^2 + 1/x^2 has minimum 2 at x = +/-1;
  // the complex roots (+/-I) of the critical equation must be ignored.
  #[test]
  fn rational_objective_ignores_complex_critical_points() {
    assert_eq!(
      interpret("Minimize[x^2 + 1/x^2, x]").unwrap(),
      "{2, {x -> -1}}"
    );
    assert_eq!(
      interpret("Minimize[x^2/(1 + x^2), x]").unwrap(),
      "{0, {x -> 0}}"
    );
  }

  // A non-symbol in the variable slot (a constraint, equation, or literal)
  // emits <func>::ivar and stays unevaluated, rather than raising a hard
  // error.
  #[test]
  fn invalid_variable_emits_ivar() {
    for (input, call, bad) in [
      ("Minimize[x^2, x >= 1]", "Minimize[x^2, x >= 1]", "x >= 1"),
      ("Maximize[x^2, x < 5]", "Maximize[x^2, x < 5]", "x < 5"),
      ("Minimize[x^2, x == 2]", "Minimize[x^2, x == 2]", "x == 2"),
      ("Minimize[x^2, 3]", "Minimize[x^2, 3]", "3"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), call, "for {input}");
      let func = if input.starts_with("Maximize") {
        "Maximize"
      } else {
        "Minimize"
      };
      let expected = format!("{func}::ivar: {bad} is not a valid variable.");
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(&expected)),
        "expected {expected:?} for {input}, got {msgs:?}"
      );
    }
  }

  #[test]
  fn invalid_variable_in_list_emits_ivar() {
    clear_state();
    assert_eq!(
      interpret("Minimize[x^2, {x, y >= 1}]").unwrap(),
      "Minimize[x^2, {x, y >= 1}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.contains("Minimize::ivar: y >= 1 is not a valid variable.")),
      "expected Minimize::ivar for y >= 1, got {msgs:?}"
    );
  }

  #[test]
  fn quartic_sqrt_minimum() {
    // x^4 - 4x^2 has minimum -4 at x = ±Sqrt[2]
    assert_eq!(
      interpret("Minimize[x^4 - 4*x^2, x]").unwrap(),
      "{-4, {x -> -Sqrt[2]}}"
    );
  }

  #[test]
  fn quartic_rational_minimum() {
    // x^4 - 3x^2 + 1 has minimum -5/4 at x = ±Sqrt[3/2]
    assert_eq!(
      interpret("Minimize[x^4 - 3*x^2 + 1, x]").unwrap(),
      "{-5/4, {x -> -Sqrt[3/2]}}"
    );
  }

  #[test]
  fn exponential_minus_x() {
    // E^x - x has minimum 1 at x=0. Regression test: solving the critical
    // point E^x - 1 == 0 returns the periodic family
    // ConditionalExpression[2*I*Pi*C[1], C[1] in Integers] (every other
    // member is genuinely complex), and substituting C[1] -> 0 into that
    // n-ary `Times[2, I, Pi, C[1]]` used to leave the literal `Times[2, I,
    // Pi, 0]` unsimplified — the lightweight algebraic simplifier only folds
    // a zero factor out of a two-argument product, not an n-ary `Times`
    // call. The unfolded `I` factor then made the complex-critical-point
    // filter reject the (actually real, zero) candidate along with the
    // rest, leaving no usable critical point and `Minimize` unevaluated.
    assert_eq!(interpret("Minimize[E^x - x, x]").unwrap(), "{1, {x -> 0}}");
  }

  #[test]
  fn exponential_base_two_minus_linear() {
    // 2^x - x*Log[2] has derivative Log[2]*(2^x - 1), zero at x=0, with
    // minimum value 1: same periodic-root-instantiation path as
    // `exponential_minus_x`, but through the general (non-E) base branch
    // that divides the periodic term by Log[2] instead of dropping it.
    assert_eq!(
      interpret("Minimize[2^x - x*Log[2], x]").unwrap(),
      "{1, {x -> 0}}"
    );
  }

  // --- Unconstrained multi-variable ---

  #[test]
  fn two_var_paraboloid() {
    // (x-3)^2 + (y-2)^2 has minimum 0 at (3,2)
    assert_eq!(
      interpret("Minimize[(x - 3)^2 + (y - 2)^2, {x, y}]").unwrap(),
      "{0, {x -> 3, y -> 2}}"
    );
  }

  #[test]
  fn three_var_origin() {
    assert_eq!(
      interpret("Minimize[x^2 + y^2 + z^2, {x, y, z}]").unwrap(),
      "{0, {x -> 0, y -> 0, z -> 0}}"
    );
  }

  // --- Constrained ---

  #[test]
  fn constrained_1d_bound() {
    // x >= 1: minimum of x is 1 at x=1
    assert_eq!(
      interpret("Minimize[{x, x >= 1}, x]").unwrap(),
      "{1, {x -> 1}}"
    );
  }

  #[test]
  fn constrained_2d_quadratic() {
    // x^2 + y^2 subject to x + y >= 1: minimum 1/2 at (1/2, 1/2)
    assert_eq!(
      interpret("Minimize[{x^2 + y^2, x + y >= 1}, {x, y}]").unwrap(),
      "{1/2, {x -> 1/2, y -> 1/2}}"
    );
  }

  #[test]
  fn constrained_2d_lp() {
    // 2x + 3y subject to x + y >= 1, x >= 0, y >= 0: minimum 2 at (1,0)
    assert_eq!(
      interpret("Minimize[{2*x + 3*y, x + y >= 1, x >= 0, y >= 0}, {x, y}]")
        .unwrap(),
      "{2, {x -> 1, y -> 0}}"
    );
  }

  #[test]
  fn ilp_integers_domain_simple() {
    // Minimize[{x + y, {2*x + 3*y == 6, x >= 0, y >= 0}}, {x, y}, Integers]
    // Solutions: (0,2)=2, (3,0)=3 → minimum is 2 at (0,2)
    assert_eq!(
      interpret(
        "Minimize[{x + y, {2*x + 3*y == 6, x >= 0, y >= 0}}, {x, y}, Integers]"
      )
      .unwrap(),
      "{2, {x -> 0, y -> 2}}"
    );
  }

  #[test]
  fn ilp_funccall_vars() {
    // Minimize with Array-style variables n[1], n[2]
    // 3*n[1] + 5*n[2] == 10, n[i] >= 0, minimize n[1]+n[2]
    // Solutions: (0,2)=2 coins → minimum 2
    assert_eq!(
      interpret(
        "vars = Array[n, 2]; Minimize[{Total[vars], {vars . {3, 5} == 10, vars[[1]] >= 0, vars[[2]] >= 0}}, vars, Integers]"
      )
      .unwrap(),
      "{2, {n[1] -> 0, n[2] -> 2}}"
    );
  }

  // Regression: with 3+ variables, the ILP path previously bailed because
  // `minimize_try_ilp` only recognized `Element[Identifier, Integers]` —
  // not the post-evaluation shapes `Element[{v1, …, vn}, Integers]` or
  // `Element[v1 | v2 | … | vn, Integers]` (BinaryOp Alternatives chain).
  // The fallback dropped into `minimize_lp_2d`, which called
  // `minimize_try_f64` on the third symbol, which re-dispatched `N[c]`
  // back into `n_eval` forever — exhausting WASM's 1 MB stack before the
  // RECURSION_LIMIT guard tripped.
  #[test]
  fn ilp_3var_list_domain() {
    // The objective is fully constrained to 5, but the minimizer is
    // non-unique (any feasible integer point with x+y+z==5 is optimal), so
    // the reported {x->…} differs harmlessly between engines. Assert the
    // unique optimal value via First[…], which both engines agree on.
    assert_eq!(
      interpret(
        "First[Minimize[{x + y + z, x + y + z == 5, x >= 0, y >= 0, z >= 0, Element[{x, y, z}, Integers]}, {x, y, z}]]"
      )
      .unwrap(),
      "5"
    );
  }

  #[test]
  fn ilp_3var_alternatives_domain() {
    // `Element[x | y | z, Integers]` parses to a BinaryOp Alternatives
    // chain — different shape from the FunctionCall Alternatives variant.
    // As above, the minimizer is non-unique; assert the unique optimal value.
    assert_eq!(
      interpret(
        "First[Minimize[{x + y + z, x + y + z == 5, x >= 0, y >= 0, z >= 0, Element[x | y | z, Integers]}, {x, y, z}]]"
      )
      .unwrap(),
      "5"
    );
  }

  #[test]
  fn ilp_euro_coins_8var() {
    // The original report: 8 Array-style variables, dot-product equality,
    // and `Element[vars, Integers]`. Must match wolframscript:
    // 10 × 2€ (85.0 g) + 2 × 1€ (15.0 g) = 100.0 g in 12 coins.
    assert_eq!(
      interpret(
        "coins = {\"a\" -> 8.50, \"b\" -> 7.50, \"c\" -> 7.80, \"d\" -> 5.74, \"e\" -> 4.10, \"f\" -> 3.92, \"g\" -> 3.06, \"h\" -> 2.30}; \
         vars = Array[n, 8]; \
         constraints = Join[{Round[Values[coins]*100] . vars == 10000}, Thread[vars >= 0]]; \
         Minimize[{Total[vars], And @@ constraints, Element[vars, Integers]}, vars]"
      ).unwrap(),
      "{12, {n[1] -> 10, n[2] -> 2, n[3] -> 0, n[4] -> 0, n[5] -> 0, n[6] -> 0, n[7] -> 0, n[8] -> 0}}"
    );
  }

  // --- Maximize ---

  #[test]
  fn maximize_parabola() {
    // -(x-5)^2 + 10 has maximum 10 at x=5
    assert_eq!(
      interpret("Maximize[-(x - 5)^2 + 10, x]").unwrap(),
      "{10, {x -> 5}}"
    );
  }

  #[test]
  fn maximize_unbounded() {
    // x^2 - 4x + 5 has no upper bound
    assert_eq!(
      interpret("Maximize[x^2 - 4*x + 5, x]").unwrap(),
      "{Infinity, {x -> -Infinity}}"
    );
  }

  // The maximum of `-2 x^2 - 3 x + 5` is the rational `49/8` at `-3/4`.
  // The negate-back step inside `minimize_single_var` produced
  // `Times[-1, Rational[-49, 8]]` which surfaced as `--49/8`; pin the
  // rational-output branch so a regression in negate_expr is caught
  // directly rather than via the long compound-statement case_499.
  #[test]
  fn maximize_rational_value() {
    assert_eq!(
      interpret("Maximize[-2 x^2 - 3 x + 5, x]").unwrap(),
      "{49/8, {x -> -3/4}}"
    );
  }

  #[test]
  fn constrained_chained_comparison() {
    // Chained comparison 0 <= x <= 30 should be split into two constraints
    assert_eq!(
      interpret("Minimize[{x, 0 <= x <= 30}, {x}]").unwrap(),
      "{0, {x -> 0}}"
    );
  }

  #[test]
  fn ilp_with_element_constraints() {
    // ILP with inline Element[x, Integers] constraints
    // 2x + 3y = 12, x,y >= 0: (0,4)=4, (3,2)=5, (6,0)=6 → min is 4
    assert_eq!(
      interpret(
        "Minimize[{x + y, 2*x + 3*y == 12, x >= 0, y >= 0, Element[x, Integers], Element[y, Integers]}, {x, y}]"
      )
      .unwrap(),
      "{4, {x -> 0, y -> 4}}"
    );
  }

  #[test]
  fn ilp_decimal_coefficients() {
    // ILP with decimal (non-integer) coefficients that need scaling
    assert_eq!(
      interpret(
        "Minimize[{x + y, 8.5*x + 7.5*y == 100, x >= 0, y >= 0, Element[x, Integers], Element[y, Integers]}, {x, y}]"
      )
      .unwrap(),
      "{12., {x -> 10, y -> 2}}"
    );
  }

  #[test]
  fn ilp_with_upper_bounds() {
    // ILP with upper bound constraints
    // 2x + 3y = 12, 0<=x<=30, 0<=y<=30: (0,4)=4, (3,2)=5, (6,0)=6 → min is 4
    assert_eq!(
      interpret(
        "Minimize[{x + y, 2*x + 3*y == 12, 0 <= x <= 30, 0 <= y <= 30, Element[x, Integers], Element[y, Integers]}, {x, y}]"
      )
      .unwrap(),
      "{4, {x -> 0, y -> 4}}"
    );
  }

  #[test]
  fn ilp_coin_change_problem() {
    // Full coin-change style problem similar to the euro coins problem
    assert_eq!(
      interpret(
        "coins = {\"2\\[Euro]\" -> 8.50, \"1\\[Euro]\" -> 7.50, \"50c\" -> 7.80, \"20c\" -> 5.74, \"10c\" -> 4.10, \"5c\" -> 3.92, \"2c\" -> 3.06, \"1c\" -> 2.30}; weights = coins[[All, 2]]; nTypes = Length[weights]; result = Minimize[{Total[Array[n, nTypes]], Total[Array[n, nTypes] * weights] == 100 && And @@ Table[0 <= n[i] <= 30, {i, nTypes}] && And @@ Table[n[i] \\[Element] Integers, {i, nTypes}]}, Array[n, nTypes]]; result"
      )
      .unwrap(),
      "{12., {n[1] -> 10, n[2] -> 2, n[3] -> 0, n[4] -> 0, n[5] -> 0, n[6] -> 0, n[7] -> 0, n[8] -> 0}}"
    );
  }

  // Reals is the optimization family's default domain, so naming it explicitly
  // must change nothing. It used to send the call down a slower path that could
  // not solve the problem at all, leaving it unevaluated.
  #[test]
  fn explicit_reals_domain_matches_the_default() {
    assert_eq!(
      interpret("MaxValue[{x + y, x^2 + y^2 <= 1}, {x, y}, Reals]").unwrap(),
      "Sqrt[2]"
    );
    assert_eq!(
      interpret("MinValue[{x + y, x^2 + y^2 <= 1}, {x, y}, Reals]").unwrap(),
      "-Sqrt[2]"
    );
    assert_eq!(
      interpret("Maximize[-x^2 + 4 x, x, Reals]").unwrap(),
      "{4, {x -> 2}}"
    );
    assert_eq!(
      interpret("Minimize[{x^2 + y^2, x + y == 1}, {x, y}, Reals]").unwrap(),
      "{1/2, {x -> 1/2, y -> 1/2}}"
    );
  }

  // An Integers domain whose real optimum is already an integer is optimal over
  // the integers too, so the answer carries over. Every one of these was
  // unevaluated before.
  #[test]
  fn integers_domain_when_the_real_optimum_is_integral() {
    assert_eq!(
      interpret("Minimize[x^2, x, Integers]").unwrap(),
      "{0, {x -> 0}}"
    );
    assert_eq!(
      interpret("Minimize[x^2 - 4 x, x, Integers]").unwrap(),
      "{-4, {x -> 2}}"
    );
    assert_eq!(interpret("MinValue[x^2 + 1, x, Integers]").unwrap(), "1");
    assert_eq!(
      interpret("MaxValue[x (10 - x), x, Integers]").unwrap(),
      "25"
    );
    assert_eq!(
      interpret("ArgMax[{x (10 - x), 0 <= x <= 10}, x, Integers]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("ArgMin[{x^2, x >= 1}, x, Integers]").unwrap(),
      "1"
    );
    // An unbounded real problem is unbounded over the integers as well.
    assert_eq!(
      interpret("Maximize[x^2, x, Integers]").unwrap(),
      "{Infinity, {x -> -Infinity}}"
    );
    // The bounded-constraint path still handles what it always did.
    assert_eq!(
      interpret("Maximize[{x y, x + y == 10}, {x, y}, Integers]").unwrap(),
      "{25, {x -> 5, y -> 5}}"
    );
  }

  // A real optimum sitting on an excluded boundary is not a solution over the
  // integers — Maximize[{x, x < 3}, x] reports the boundary point {3, {x -> 3}},
  // which x < 3 rules out — so the search steps inward to the nearest feasible
  // integer point.
  #[test]
  fn integers_domain_steps_in_from_an_infeasible_boundary_optimum() {
    assert_eq!(
      interpret("Maximize[{x, x < 3}, x, Integers]").unwrap(),
      "{2, {x -> 2}}"
    );
    assert_eq!(
      interpret("Minimize[{x, x > 3}, x, Integers]").unwrap(),
      "{4, {x -> 4}}"
    );
    assert_eq!(
      interpret("Maximize[{x + y, x < 3 && y < 2}, {x, y}, Integers]").unwrap(),
      "{3, {x -> 2, y -> 1}}"
    );
    // Without the domain the boundary point is what wolframscript reports too.
    assert_eq!(
      interpret("Maximize[{x, x < 3}, x]").unwrap(),
      "{3, {x -> 3}}"
    );
  }
}

mod integrate_rational {
  use super::*;

  #[test]
  fn integrate_1_over_x() {
    assert_eq!(interpret("Integrate[1/x, x]").unwrap(), "Log[x]");
  }

  #[test]
  fn integrate_x_pow_neg1() {
    // x^-1 is the same as 1/x, should give Log[x]
    assert_eq!(interpret("Integrate[x^-1, x]").unwrap(), "Log[x]");
  }

  #[test]
  fn integrate_x_pow_neg1_parens() {
    assert_eq!(interpret("Integrate[x^(-1), x]").unwrap(), "Log[x]");
  }

  #[test]
  fn integrate_x4_over_x2_minus_1() {
    // Polynomial long division + partial fractions with linear factors
    assert_eq!(
      interpret("Integrate[x^4/(x^2-1), x]").unwrap(),
      "x + x^3/3 + Log[1 - x]/2 - Log[1 + x]/2"
    );
  }

  #[test]
  fn integrate_1_over_x2_minus_1() {
    // Partial fractions with linear factors only
    assert_eq!(
      interpret("Integrate[1/(x^2-1), x]").unwrap(),
      "Log[1 - x]/2 - Log[1 + x]/2"
    );
  }

  #[test]
  fn integrate_1_over_x2_plus_1() {
    // Irreducible quadratic denominator
    assert_eq!(interpret("Integrate[1/(x^2+1), x]").unwrap(), "ArcTan[x]");
  }

  #[test]
  fn integrate_1_over_x2_plus_c_simplifies_arctan() {
    // Regression: ArcTan argument and coefficient must be fully simplified
    // by extracting perfect square factors from the discriminant.
    // e.g. 1/(x^2+50): neg_disc=200=100*2, so sqrt(200)=10*sqrt(2),
    // and the factor of 2 cancels: 2x/(10*sqrt(2)) -> x/(5*sqrt(2))
    assert_eq!(
      interpret("Integrate[1/(x^2+50), x]").unwrap(),
      "ArcTan[x/(5*Sqrt[2])]/(5*Sqrt[2])"
    );
    assert_eq!(
      interpret("Integrate[1/(x^2+3), x]").unwrap(),
      "ArcTan[x/Sqrt[3]]/Sqrt[3]"
    );
    assert_eq!(
      interpret("Integrate[1/(x^2+2*x+5), x]").unwrap(),
      "ArcTan[(1 + x)/2]/2"
    );
  }

  #[test]
  fn integrate_x_over_1_minus_x3() {
    // Mixed linear + irreducible quadratic factors
    assert_eq!(
      interpret("Integrate[x/(1-x^3), x]").unwrap(),
      "-(ArcTan[(1 + 2*x)/Sqrt[3]]/Sqrt[3]) - Log[1 - x]/3 + Log[1 + x + x^2]/6"
    );
  }

  #[test]
  fn integrate_quadratic_only() {
    // Pure irreducible quadratic: (2x+3)/(x^2+x+1)
    assert_eq!(
      interpret("Integrate[(2*x+3)/(x^2+x+1), x]").unwrap(),
      "(4*ArcTan[(1 + 2*x)/Sqrt[3]])/Sqrt[3] + Log[1 + x + x^2]"
    );
  }

  #[test]
  fn integrate_x_plus_1_over_x2_plus_1() {
    // Quadratic with both Log and ArcTan parts
    assert_eq!(
      interpret("Integrate[(x+1)/(x^2+1), x]").unwrap(),
      "ArcTan[x] + Log[1 + x^2]/2"
    );
  }

  // Regression (#3395): a linear factor left over after the integer roots
  // are divided out (non-integer rational root) lost its logarithm.
  #[test]
  fn leftover_linear_factor_keeps_its_log() {
    assert_eq!(
      interpret("Integrate[1/(x*(1 + x)*(3 + 2*x)), x]").unwrap(),
      "Log[x]/3 - Log[1 + x] + (2*Log[3 + 2*x])/3"
    );
    assert_eq!(
      interpret("Integrate[1/(x^2*(1 + x)*(3 + 2*x)), x]").unwrap(),
      "-1/3*1/x - (5*Log[x])/9 + Log[1 + x] - (4*Log[3 + 2*x])/9"
    );
    assert_eq!(
      interpret("Integrate[1/((x + 1)*(x + 2)*(2*x + 3)*(x^2 + 1)), x]")
        .unwrap(),
      "(-3*ArcTan[x])/130 + Log[1 + x]/2 + Log[2 + x]/5 - \
       (8*Log[3 + 2*x])/13 - (11*Log[1 + x^2])/260"
    );
  }

  // The leftover linear factor's logarithm is written positive at x = 0.
  #[test]
  fn leftover_linear_factor_log_positive_at_zero() {
    assert_eq!(
      interpret("Integrate[(-1 + 2*x + x^2)/(-2*x + 3*x^2 + 2*x^3), x]")
        .unwrap(),
      "Log[1 - 2*x]/10 + Log[x]/2 - Log[2 + x]/10"
    );
    assert_eq!(
      interpret("Integrate[1/((x - 1)*(2*x - 1)*x), x]").unwrap(),
      "-2*Log[1 - 2*x] + Log[1 - x] + Log[x]"
    );
  }
}

// Regression (#3395): a rational function times 1/Sqrt[a + b x^2] whose
// rational part is not a polynomial was integrated to 0.
mod integrate_rational_over_sqrt_quadratic {
  use super::*;

  #[test]
  fn non_polynomial_factor_is_not_zero() {
    for f in [
      "1/(x^2*Sqrt[4 + x^2])",
      "1/(x*Sqrt[3 + x^2])",
      "1/((x^2 + 4)*Sqrt[1 - x^2])",
      "x/((3 - x^2)*Sqrt[5 - x^2])",
      "1/(Sqrt[1 - x^2]*Sqrt[2 + 2*x^2])",
      "Log[x]/(x^2*Sqrt[1 - x^2])",
      "ArcSin[x]/x^2",
    ] {
      let out = interpret(&format!("Integrate[{f}, x]")).unwrap();
      assert_ne!(out, "0", "{f}");
      // Whatever is returned must differentiate back to the integrand.
      let check = interpret(&format!(
        "r = Integrate[{f}, x]; Chop[N[(D[r, x] - ({f})) /. x -> 1/3]]"
      ))
      .unwrap();
      assert_eq!(check, "0", "{f} gave {out}");
    }
  }

  #[test]
  fn definite_integral_is_not_zero() {
    assert_ne!(
      interpret("Integrate[1/(x^2*Sqrt[4 + x^2]), {x, 1, 2}]").unwrap(),
      "0"
    );
  }

  // The polynomial-numerator case still integrates in closed form.
  #[test]
  fn polynomial_numerator() {
    assert_eq!(
      interpret(
        "r = Integrate[x^2/Sqrt[1 + x^2], x]; \
         {FreeQ[r, Integrate], Simplify[D[r, x] - x^2/Sqrt[1 + x^2]]}"
      )
      .unwrap(),
      "{True, 0}"
    );
  }
}

// Integral of 1/(p x^2 + q) for constant p, q (numeric or symbolic):
//   q > 0:        ArcTan[Sqrt[p/q] x] / Sqrt[p q]
//   q = -a^2:     -ArcTanh[x/a] / a
mod integrate_reciprocal_quadratic {
  use super::*;

  #[test]
  fn symbolic_a_squared_arctan() {
    assert_eq!(
      interpret("Integrate[1/(x^2 + a^2), x]").unwrap(),
      "ArcTan[x/a]/a"
    );
  }

  #[test]
  fn symbolic_a_squared_order_independent() {
    assert_eq!(
      interpret("Integrate[1/(a^2 + x^2), x]").unwrap(),
      "ArcTan[x/a]/a"
    );
  }

  #[test]
  fn symbolic_difference_arctanh() {
    assert_eq!(
      interpret("Integrate[1/(x^2 - a^2), x]").unwrap(),
      "-(ArcTanh[x/a]/a)"
    );
  }

  #[test]
  fn bare_symbol_constant() {
    assert_eq!(
      interpret("Integrate[1/(b + x^2), x]").unwrap(),
      "ArcTan[x/Sqrt[b]]/Sqrt[b]"
    );
  }

  #[test]
  fn leading_coefficient() {
    assert_eq!(
      interpret("Integrate[1/(9 x^2 + 1), x]").unwrap(),
      "ArcTan[3*x]/3"
    );
  }

  #[test]
  fn numeric_constant_unchanged() {
    assert_eq!(
      interpret("Integrate[1/(x^2 + 4), x]").unwrap(),
      "ArcTan[x/2]/2"
    );
  }

  // A rational-root difference stays in partial-fraction Log form; only the
  // irrational-root case becomes ArcTanh (see `quadratic_denominator` below).
  #[test]
  fn numeric_difference_stays_log() {
    assert_eq!(
      interpret("Integrate[1/(x^2 - 4), x]").unwrap(),
      "Log[2 - x]/4 - Log[2 + x]/4"
    );
  }
}

/// ∫(B x + C)/(a x² + b x + c) dx, which has one closed form per
/// discriminant sign. Before this, only monic denominators with a
/// negative discriminant worked; the irrational-root case answered with
/// `Log`s where wolframscript uses `ArcTanh`, and several rational-root
/// cases *silently dropped a term*. Found by the differential fuzzer on
/// `Integrate[1/(3 - 5*x^2), x]`.
mod quadratic_denominator {
  use super::*;

  /// disc < 0 — ArcTan, now for any leading coefficient.
  #[test]
  fn negative_discriminant_gives_arctan() {
    for (code, expected) in [
      (
        "Integrate[1/(2*x^2 + 3*x + 5), x]",
        "(2*ArcTan[(3 + 4*x)/Sqrt[31]])/Sqrt[31]",
      ),
      ("Integrate[1/(-x^2 - 1), x]", "-ArcTan[x]"),
      (
        "Integrate[(x + 1)/(2*x^2 + 3*x + 5), x]",
        "ArcTan[(3 + 4*x)/Sqrt[31]]/(2*Sqrt[31]) + Log[5 + 3*x + 2*x^2]/4",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "for {code}");
    }
  }

  /// disc > 0 and not a perfect square — irrational roots, so ArcTanh.
  #[test]
  fn irrational_roots_give_arctanh() {
    for (code, expected) in [
      ("Integrate[1/(x^2 - 2), x]", "-(ArcTanh[x/Sqrt[2]]/Sqrt[2])"),
      (
        "Integrate[1/(x^2 - 4*x + 1), x]",
        "-(ArcTanh[(-2 + x)/Sqrt[3]]/Sqrt[3])",
      ),
      (
        "Integrate[1/(x^2 + x - 1), x]",
        "(-2*ArcTanh[(1 + 2*x)/Sqrt[5]])/Sqrt[5]",
      ),
      // With no linear term the coefficient folds into one radical.
      (
        "Integrate[1/(3 - 5*x^2), x]",
        "ArcTanh[Sqrt[5/3]*x]/Sqrt[15]",
      ),
      (
        "Integrate[1/(5*x^2 - 3), x]",
        "-(ArcTanh[Sqrt[5/3]*x]/Sqrt[15])",
      ),
      (
        "Integrate[1/(3 + 3*x - 5*x^2), x]",
        "(2*ArcTanh[(-3 + 10*x)/Sqrt[69]])/Sqrt[69]",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "for {code}");
    }
  }

  /// disc > 0 and a perfect square — rational roots, so partial fractions.
  /// The non-integer-root cases used to lose a term entirely.
  #[test]
  fn rational_roots_give_partial_fraction_logs() {
    for (code, expected) in [
      (
        "Integrate[1/(6*x^2 + 5*x + 1), x]",
        "-Log[1 + 2*x] + Log[1 + 3*x]",
      ),
      (
        "Integrate[1/(2*x^2 - x - 1), x]",
        "Log[1 - x]/3 - Log[1 + 2*x]/3",
      ),
      (
        "Integrate[1/(2*x^2 + 3*x + 1), x]",
        "-Log[1 + x] + Log[1 + 2*x]",
      ),
      (
        "Integrate[1/(3*x^2 + 4*x + 1), x]",
        "-1/2*Log[1 + x] + Log[1 + 3*x]/2",
      ),
      (
        "Integrate[1/(9*x^2 - 4), x]",
        "Log[2 - 3*x]/12 - Log[2 + 3*x]/12",
      ),
      ("Integrate[1/(2*x^2 - 8), x]", "Log[2 - x]/8 - Log[2 + x]/8"),
      (
        "Integrate[(x + 1)/(6*x^2 + 5*x + 1), x]",
        "-1/2*Log[1 + 2*x] + (2*Log[1 + 3*x])/3",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "for {code}");
    }
  }

  /// disc == 0 — a repeated root, so a rational function rather than a
  /// transcendental one. The content of the linear factor comes out front.
  #[test]
  fn repeated_root_gives_a_rational_function() {
    assert_eq!(
      interpret("Integrate[1/(x^2 + 2*x + 1), x]").unwrap(),
      "-(1 + x)^(-1)"
    );
    assert_eq!(
      interpret("Integrate[1/(2*x^2 + 4*x + 2), x]").unwrap(),
      "-1/2*1/(1 + x)"
    );
  }

  /// A numerator proportional to the derivative stays a pure Log.
  #[test]
  fn derivative_numerator_stays_log() {
    assert_eq!(
      interpret("Integrate[(3*x)/(2*x^2 - 5), x]").unwrap(),
      "(3*Log[-5 + 2*x^2])/4"
    );
  }
}

mod dsolve {
  use super::*;

  /// `a x y' + b y + c y^2 == d x^k` is a Riccati equation that the
  /// substitution `y = (a/c) x u'/u` turns into a Bessel equation; it used
  /// to stay unevaluated. The general solution must satisfy the equation
  /// for every value of the constant, including when `c d` has the sign
  /// that makes the Bessel argument imaginary and for a negative power.
  #[test]
  fn power_coefficient_riccati_equation() {
    for (a, b, c, d, k) in [
      ("-3", "4", "3", "-2", "5"),
      ("2", "1", "1", "3", "2"),
      ("1", "-2", "1", "1", "3"),
      ("1", "1", "1", "-1", "-1"),
      ("2", "0", "1", "1/2", "4"),
    ] {
      let code = format!(
        "sol = DSolve[{a} x y'[x] + {b} y[x] + {c} y[x]^2 == {d} x^{k}, \
         y[x], x]; f = y[x] /. First[sol]; \
         r = {a} x D[f, x] + {b} f + {c} f^2 - {d} x^{k}; \
         {{Length[sol], Max[Abs[N[r /. {{{{x -> 0.7, C[1] -> 0.3}}, \
         {{x -> 1.4, C[1] -> -2}}, {{x -> 1.1, C[1] -> 0}}}}]]] < 10^-8}}"
      );
      assert_eq!(interpret(&code).unwrap(), "{1, True}", "{code}");
    }
  }

  #[test]
  fn power_coefficient_riccati_equation_solution_form() {
    assert_eq!(
      interpret("DSolve[x y'[x] + y[x]^2 == -x^2, y[x], x]").unwrap(),
      "{{y[x] -> (x*(-BesselY[1, x] - BesselJ[1, x]*C[1]))/\
       (BesselY[0, x] + BesselJ[0, x]*C[1])}}"
    );
    // An integer order pairs `Y + C[1] J`.
    assert_eq!(
      interpret("DSolve[x y'[x] - y[x]^2 == x^2, y[x], x]").unwrap(),
      "{{y[x] -> -((x*(-BesselY[1, x] - BesselJ[1, x]*C[1]))/\
       (BesselY[0, x] + BesselJ[0, x]*C[1]))}}"
    );
  }

  /// An equation that is not of that shape (a `y y'` term) is not taken
  /// for one.
  #[test]
  fn riccati_solver_rejects_other_shapes() {
    assert!(
      !interpret("DSolve[x y[x] y'[x] + y[x]^2 == x^2, y[x], x]")
        .unwrap()
        .starts_with("{{y[x] -> (x*(BesselJ")
    );
  }

  /// Fewer conditions than constants fix the last constants the conditions
  /// involve and leave the others free, as in wolframscript; the
  /// conditions used to be dropped altogether.
  #[test]
  fn fewer_conditions_than_constants() {
    assert_eq!(
      interpret("DSolve[{y''[x] + y[x] == 0, y'[0] == 0}, y[x], x]").unwrap(),
      "{{y[x] -> C[1]*Cos[x]}}"
    );
    assert_eq!(
      interpret("DSolve[{y''[x] + l y[x] == 0, y[0] == 0}, y[x], x]").unwrap(),
      "{{y[x] -> C[2]*Sin[Sqrt[l]*x]}}"
    );
    assert_eq!(
      interpret("DSolve[{y''[x] + y[x] == 0, y'[0] == 2}, y[x], x]").unwrap(),
      "{{y[x] -> C[1]*Cos[x] + 2*Sin[x]}}"
    );
    // Both exponentials enter `y[0] == 1`; the last constant is solved for.
    assert_eq!(
      interpret(
        "Simplify[(y[x] /. DSolve[{y''[x] - y[x] == 0, y[0] == 1}, y[x], \
         x][[1]]) - (1 - C[1] + E^(2 x) C[1])/E^x]"
      )
      .unwrap(),
      "0"
    );
  }

  // y'' + (α + β Cos[ω x + φ]) y == 0 is Mathieu's equation in
  // z = (ω x + φ)/2; machine numbers make the parameters machine numbers.
  #[test]
  fn mathieu_equation() {
    assert_eq!(
      interpret("DSolve[y''[x] + (2 + 3 Cos[2 x]) y[x] == 0, y, x]").unwrap(),
      "{{y -> Function[{x}, C[1]*MathieuC[2, -3/2, x] + C[2]*MathieuS[2, -3/2, x]]}}"
    );
    assert_eq!(
      interpret("DSolve[y''[x] + (a - 2 q Cos[2 x]) y[x] == 0, y[x], x]")
        .unwrap(),
      "{{y[x] -> C[1]*MathieuC[a, q, x] + C[2]*MathieuS[a, q, x]}}"
    );
    assert_eq!(
      interpret("DSolve[y''[x] + (1 + Cos[x]) y[x] == 0, y[x], x]").unwrap(),
      "{{y[x] -> C[1]*MathieuC[4, -2, x/2] + C[2]*MathieuS[4, -2, x/2]}}"
    );
    assert_eq!(
      interpret(
        "InputForm[DSolve[(Pi^2*y[x]*(1 + 0.21*Cos[70 + 2*Pi*x]))/(19600*l^2) + \
         y''[x]/19600 == 0, y, x]]"
      )
      .unwrap(),
      "InputForm[{{y -> Function[{x}, C[1]*MathieuC[1./l^2, -0.105/l^2, \
       (70. + 6.283185307179586*x)/2] + C[2]*MathieuS[1./l^2, -0.105/l^2, \
       (70. + 6.283185307179586*x)/2]]}}]"
    );
  }

  // Second-order constant coefficients that are symbols: wolframscript's
  // forms (trigonometric for a pair ±I s, exponentials otherwise). These
  // stopped the evaluation with "cannot convert k to a numeric value"
  // (Demonstration OpticalFilterWithSinusoidallyVaryingPermittivity…).
  #[test]
  fn symbolic_constant_coefficients() {
    for (code, out) in [
      (
        "DSolve[y''[x] + k^2 y[x] == 0, y, x]",
        "{{y -> Function[{x}, C[1]*Cos[k*x] + C[2]*Sin[k*x]]}}",
      ),
      (
        "DSolve[y''[x] - a y[x] == 0, y, x]",
        "{{y -> Function[{x}, E^(Sqrt[a]*x)*C[1] + C[2]/E^(Sqrt[a]*x)]}}",
      ),
      (
        "DSolve[m y''[x] + k y[x] == 0, y, x]",
        "{{y -> Function[{x}, C[1]*Cos[(Sqrt[k]*x)/Sqrt[m]] + C[2]*Sin[(Sqrt[k]*x)/Sqrt[m]]]}}",
      ),
      (
        "DSolve[y''[x] + 2 b y'[x] + (b^2 + w^2) y[x] == 0, y, x]",
        "{{y -> Function[{x}, E^((-b - I*w)*x)*C[1] + E^((-b + I*w)*x)*C[2]]}}",
      ),
      (
        "DSolve[y''[x] + b y'[x] + c y[x] == 0, y, x]",
        "{{y -> Function[{x}, E^(((-b - Sqrt[b^2 - 4*c])*x)/2)*C[1] + E^(((-b + Sqrt[b^2 - 4*c])*x)/2)*C[2]]}}",
      ),
      (
        "DSolve[y''[x] + 2 b y'[x] + b^2 y[x] == 0, y, x]",
        "{{y -> Function[{x}, C[1]/E^(b*x) + (x*C[2])/E^(b*x)]}}",
      ),
      (
        "DSolve[y''[x] + k^2 y[x] == 1, y, x]",
        "{{y -> Function[{x}, k^(-2) + C[1]*Cos[k*x] + C[2]*Sin[k*x]]}}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), out, "{code}");
    }
  }

  // `{{eqns…}, {conditions…}}` is one system of equations.
  #[test]
  fn nested_equation_lists() {
    assert_eq!(
      interpret(
        "DSolve[{{a'[t] == b[t], b'[t] == -a[t]}, {a[0] == 1, b[0] == 0}}, \
         {a[t], b[t]}, t]"
      )
      .unwrap(),
      "{{a[t] -> Cos[t], b[t] -> -Sin[t]}}"
    );
    assert_eq!(
      interpret("DSolve[{{y'[t] == y[t]}, {y[0] == 1}}, y[t], t]").unwrap(),
      "{{y[t] -> E^t}}"
    );
  }

  // A list naming a single function goes to the single-equation solver;
  // the linear-system solver it went to left these unevaluated.
  #[test]
  fn single_function_in_a_list() {
    assert_eq!(
      interpret("DSolve[{y'[t] == -y[t], y[0] == 1}, {y[t]}, t]").unwrap(),
      "{{y[t] -> E^(-t)}}"
    );
    assert_eq!(
      interpret(
        "DSolve[{-0.00023 T[s] == 0.0048618 T'[s], T[0] == 100}, {T[s]}, s]"
      )
      .unwrap(),
      "{{T[s] -> 100./E^(0.047307581554156895*s)}}"
    );
    assert_eq!(
      interpret("DSolve[{y'[t] == t y[t]}, {y}, t]").unwrap(),
      interpret("DSolve[{y'[t] == t y[t]}, y, t]").unwrap()
    );
  }

  #[test]
  fn first_order_constant_rhs() {
    // y'[x] == 0 → y[x] -> C[1]
    assert_eq!(
      interpret("DSolve[y'[x] == 0, y[x], x]").unwrap(),
      "{{y[x] -> C[1]}}"
    );
  }

  // Regression: a constant factor in front of a parenthesized sum, as in
  // `y'[t] == k (a - y[t] + f[t])` (Newton's law of cooling with a driven
  // ambient temperature), made the term classifier give up, so DSolve
  // returned unevaluated. Checked by substituting the solution back.
  #[test]
  fn first_order_linear_factored_rhs() {
    assert_eq!(
      interpret(
        "sol = y[t] /. First[DSolve[{y'[t] == 2 (3 - y[t] + Sin[t]), y[0] == 1}, y[t], t]]; {sol /. t -> 0, Abs[N[(D[sol, t] - 2 (3 - sol + Sin[t])) /. t -> 7/10]] < 10^-9}"
      )
      .unwrap(),
      "{1, True}"
    );
    assert_eq!(
      interpret(
        "sol = y[t] /. First[DSolve[{y'[t] == k (60 - y[t] + 15 Sin[2 Pi t]), y[0] == 50}, y[t], t]]; {sol /. {t -> 0, k -> 3/2}, N[(D[sol, t] - k (60 - sol + 15 Sin[2 Pi t])) /. {t -> 7/10, k -> 3/2}] < 10^-9}"
      )
      .unwrap(),
      "{(5*(45/2 + 40*Pi^2))/(9/4 + 4*Pi^2), True}"
    );
  }

  // First-order linear inhomogeneous ODEs: the integrating factor is
  // distributed over the particular and homogeneous parts, matching
  // wolframscript, while a grouped particular (e.g. a trig combination) stays
  // grouped. Verified against wolframscript.
  #[test]
  fn first_order_linear_inhomogeneous_distributes() {
    assert_eq!(
      interpret("DSolve[y'[x] + 2 y[x] == Exp[x], y[x], x]").unwrap(),
      "{{y[x] -> E^x/3 + C[1]/E^(2*x)}}"
    );
    assert_eq!(
      interpret("DSolve[y'[x] + y[x] == x, y[x], x]").unwrap(),
      "{{y[x] -> -1 + x + C[1]/E^x}}"
    );
    assert_eq!(
      interpret("DSolve[y'[x] - y[x] == Exp[2 x], y[x], x]").unwrap(),
      "{{y[x] -> E^(2*x) + E^x*C[1]}}"
    );
    // The trig particular solution is kept grouped, not split into terms.
    assert_eq!(
      interpret("DSolve[y'[x] + 3 y[x] == Sin[x], y[x], x]").unwrap(),
      "{{y[x] -> C[1]/E^(3*x) + (-Cos[x] + 3*Sin[x])/10}}"
    );
  }

  // An equation with no derivative of the dependent function is purely
  // algebraic: DSolve reduces to Solve for the dependent function, matching
  // wolframscript.
  #[test]
  fn algebraic_no_derivative_linear() {
    assert_eq!(
      interpret("DSolve[y[x] + 2 == 5, y[x], x]").unwrap(),
      "{{y[x] -> 3}}"
    );
    assert_eq!(
      interpret("DSolve[2 y[x] == x, y[x], x]").unwrap(),
      "{{y[x] -> x/2}}"
    );
  }

  #[test]
  fn algebraic_no_derivative_quadratic() {
    assert_eq!(
      interpret("DSolve[y[x]^2 == 4, y[x], x]").unwrap(),
      "{{y[x] -> -2}, {y[x] -> 2}}"
    );
  }

  #[test]
  fn algebraic_no_derivative_system() {
    assert_eq!(
      interpret(
        "DSolve[{y[x] + z[x] == 1, y[x] - z[x] == 3}, {y[x], z[x]}, x]"
      )
      .unwrap(),
      "{{y[x] -> 2, z[x] -> -1}}"
    );
  }

  // Regression: a purely-biquadratic characteristic quartic (no cubic or
  // linear term — the common shape for a real coupled linear ODE system,
  // and for any fourth-order ODE symmetric enough to have one) sent the
  // general resolvent-cubic quartic solver through a numerically
  // degenerate resolvent cubic (itself repeated-root, since the quartic
  // has no odd-power terms), which then picked the wrong real/complex
  // branch and returned four spuriously *real* roots instead of two
  // purely-imaginary conjugate pairs. `y'''' + 2.04 y'' + y == 0`'s
  // characteristic polynomial is `r^4 + 2.04 r^2 + 1`, whose roots by the
  // quadratic formula on `u = r^2` are both negative (`u = -0.819,
  // -1.221`), so `r` must be purely imaginary (`±0.905 I`, `±1.105 I`) —
  // not the real `±0.905`, `±1.105` the buggy path produced.
  #[test]
  fn fourth_order_biquadratic_has_purely_imaginary_roots() {
    assert_eq!(
      interpret("DSolve[y''''[t] + 2.04*y''[t] + y[t] == 0, y[t], t]").unwrap(),
      "{{y[t] -> C[1]*Cos[0.9049875621120891*t] + \
C[3]*Cos[1.104987562112089*t] + C[2]*Sin[0.9049875621120891*t] + \
C[4]*Sin[1.104987562112089*t]}}"
    );
    // The same assertion in a form wolframscript agrees with term for term.
    // Which arbitrary constant pairs with which frequency is not canonical
    // (wolframscript labels the 1.105 pair C[1]/C[2] and multiplies every
    // term by an inexact `1.`), but the two frequencies and the absence of
    // any real exponential are — a real root would produce `E^(r*t)` terms
    // and no oscillation at all.
    clear_state();
    assert_eq!(
      interpret(
        "sol = y[t] /. First[DSolve[y''''[t] + 2.04*y''[t] + y[t] == 0, \
y[t], t]]; \
{Union[Cases[sol, (Cos[a_] | Sin[a_]) :> Coefficient[a, t], Infinity]], \
FreeQ[sol, E]}"
      )
      .unwrap(),
      "{{0.9049875621120891, 1.104987562112089}, True}"
    );
  }

  // `DSolve[{eq1, eq2, ic1, …}, {y1[t], y2[t], …}, t]` — a linear,
  // constant-coefficient *coupled* system, solved via operator-determinant
  // elimination (each y_i satisfies the same characteristic polynomial;
  // the amplitude ratio between variables at each root comes from the
  // null space of the system evaluated there). Found while checking
  // whether Woxi Studio could open a real Wolfram Demonstration whose
  // Manipulate solves a Foucault-pendulum-style coupled ODE system —
  // previously DSolve only recognized one dependent function and left any
  // `{y1[t], y2[t], …}` system unevaluated.
  mod coupled_linear_ode_system {
    use super::*;

    // A charged particle in crossed fields: the characteristic determinant
    // s^4 (9 s^2 + 100) has the root 0 four times, M(0) is singular, so the
    // constant forcing needs a polynomial particular solution.
    #[test]
    fn function_form_of_a_system() {
      assert_eq!(
        interpret(
          "DSolve[{x'[t] == y[t], y'[t] == x[t], x[0] == 1, y[0] == 0}, \
           {x, y}, t]"
        )
        .unwrap(),
        "{{x -> Function[{t}, (1 + E^(2*t))/(2*E^t)], \
         y -> Function[{t}, (-1 + E^(2*t))/(2*E^t)]}}"
      );
    }

    #[test]
    fn repeated_zero_root_and_polynomial_particular_solution() {
      assert_eq!(
        interpret(
          "Simplify[{3 x''[t] + 10 + 10 y'[t], 3 y''[t] - 10 - 10 x'[t], \
           3 z''[t] + 4, x'[0], x[0], y'[0], y[0], z'[0], z[0]} /. \
           First[DSolve[{3 x''[t] == -10 - 10 y'[t], \
           3 y''[t] == 10 + 10 x'[t], 3 z''[t] == -4, x'[0] == 5, \
           x[0] == 0, y'[0] == 5, y[0] == 0, z'[0] == 3, z[0] == 0}, \
           {x, y, z}, t]]]"
        )
        .unwrap(),
        "{0, 0, 0, 5, 0, 5, 0, 3, 0}"
      );
      assert_eq!(
        interpret(
          "DSolve[{x''[t] == -y'[t], y''[t] == x'[t]}, {x[t], y[t]}, t] // \
           Length"
        )
        .unwrap(),
        "1"
      );
    }

    // x' == y, y' == x has real characteristic roots ±1: x = Cosh[t],
    // y = Sinh[t], written out as exponentials over a common denominator.
    #[test]
    fn real_roots_with_initial_conditions() {
      assert_eq!(
        interpret(
          "DSolve[{x'[t] == y[t], y'[t] == x[t], x[0] == 1, y[0] == 0}, \
{x[t], y[t]}, t]"
        )
        .unwrap(),
        "{{x[t] -> (1 + E^(2*t))/(2*E^t), y[t] -> (-1 + E^(2*t))/(2*E^t)}}"
      );
    }

    // Without initial conditions the same system's constants are the
    // initial values themselves: the solution is MatrixExp[A*t] . C, which
    // is the basis wolframscript reports (and the only canonical one — an
    // eigenvector basis is arbitrary up to scaling and ordering).
    #[test]
    fn real_roots_general_solution_uses_initial_value_constants() {
      assert_eq!(
        interpret("DSolve[{x'[t] == y[t], y'[t] == x[t]}, {x[t], y[t]}, t]")
          .unwrap(),
        "{{x[t] -> ((1 + E^(2*t))*C[1])/(2*E^t) + \
((-1 + E^(2*t))*C[2])/(2*E^t), y[t] -> ((-1 + E^(2*t))*C[1])/(2*E^t) + \
((1 + E^(2*t))*C[2])/(2*E^t)}}"
      );
    }

    // x' == y, y' == -x is a pure rotation (eigenvalues ±I): the general
    // solution (no initial conditions given) comes back in terms of the
    // two shared arbitrary constants, not decoupled per-variable ones.
    #[test]
    fn complex_roots_general_solution_shares_constants() {
      assert_eq!(
        interpret("DSolve[{x'[t] == y[t], y'[t] == -x[t]}, {x[t], y[t]}, t]")
          .unwrap(),
        "{{x[t] -> C[1]*Cos[t] + C[2]*Sin[t], y[t] -> C[2]*Cos[t] - \
C[1]*Sin[t]}}"
      );
    }

    // Coefficients written as a product of a sum, and a solution fixed by
    // its initial conditions coming back over one denominator
    // (OscillationOfTwoMassesConnectedBySprings)
    #[test]
    fn unexpanded_coefficients_and_determined_solution_form() {
      assert_eq!(
        interpret(
          "DSolve[{(4*(q1[t] - q2[t]) + 4*q1[t])/2 + q1''[t] == 0, (-4*(q1[t] - q2[t]) + 4*q2[t])/2 + q2''[t] == 0, q1[0] == 1, q2[0] == 0, q1'[0] == 0, q2'[0] == 0}, {q1, q2}, t]"
        )
        .unwrap(),
        "{{q1 -> Function[{t}, (Cos[Sqrt[2]*t] + Cos[Sqrt[6]*t])/2], q2 -> Function[{t}, (Cos[Sqrt[2]*t] - Cos[Sqrt[6]*t])/2]}}"
      );
      assert_eq!(
        interpret(
          "DSolve[{x'[t] == x[t] + 2 y[t], y'[t] == 2 x[t] + y[t], x[0] == 1, y[0] == 3}, {x, y}, t]"
        )
        .unwrap(),
        "{{x -> Function[{t}, (-1 + 2*E^(4*t))/E^t], y -> Function[{t}, (1 + 2*E^(4*t))/E^t]}}"
      );
    }

    // Two coupled second-order equations (rotational coupling, as a
    // Foucault pendulum's x/y equations of motion have) — the shape that
    // motivated this solver. The closed form must match independent
    // numeric integration (`NDSolve` on the same system) to high
    // precision, since there is no simpler exact form to compare against
    // directly.
    #[test]
    fn coupled_second_order_matches_ndsolve() {
      // Independent numeric integration and the closed form agree to
      // 10^-6 at t = 6 — they can't be expected to agree bit-for-bit,
      // since one is exact trig evaluation and the other an interpolated
      // numeric integration.
      assert_eq!(
        interpret(
          "closed = ({x[t], y[t]} /. First[DSolve[{x''[t] - 2*0.1*y'[t] + \
x[t] == 0, y''[t] + 2*0.1*x'[t] + y[t] == 0, x[0] == 1, x'[0] == 0, \
y[0] == 0, y'[0] == 1}, {x[t], y[t]}, t]]) /. t -> 6; \
numeric = {x[6], y[6]} /. First[NDSolve[{x''[t] - 2*0.1*y'[t] + x[t] == 0, \
y''[t] + 2*0.1*x'[t] + y[t] == 0, x[0] == 1, x'[0] == 0, y[0] == 0, \
y'[0] == 1}, {x, y}, {t, 0, 10}]]; \
Round[N[closed] - N[numeric], 10^-6]"
        )
        .unwrap(),
        "{0, 0}"
      );
    }

    // A defective system (repeated eigenvalue 1, only one independent
    // eigenvector) needs the secular `t*E^t` term of the second solution;
    // dropping it would lose a degree of freedom.
    #[test]
    fn repeated_root_gets_a_secular_term() {
      assert_eq!(
        interpret(
          "DSolve[{x'[t] == x[t], y'[t] == x[t] + y[t]}, {x[t], y[t]}, t]"
        )
        .unwrap(),
        "{{x[t] -> E^t*C[1], y[t] -> E^t*t*C[1] + E^t*C[2]}}"
      );
      assert_eq!(
        interpret(
          "DSolve[{x'[t] == 2*x[t] + y[t], y'[t] == 2*y[t]}, {x[t], y[t]}, t]"
        )
        .unwrap(),
        "{{x[t] -> E^(2*t)*C[1] + E^(2*t)*t*C[2], y[t] -> E^(2*t)*C[2]}}"
      );
    }

    // A repeated root that is *not* defective (the identity matrix has a
    // double eigenvalue with two independent eigenvectors) must not grow a
    // secular term.
    #[test]
    fn repeated_root_without_defect_has_no_secular_term() {
      assert_eq!(
        interpret("DSolve[{x'[t] == x[t], y'[t] == y[t]}, {x[t], y[t]}, t]")
          .unwrap(),
        "{{x[t] -> E^t*C[1], y[t] -> E^t*C[2]}}"
      );
    }
  }

  #[test]
  fn unsolvable_ode_stays_unevaluated() {
    // A nonlinear ODE Woxi can't classify must return the unevaluated DSolve
    // (like wolframscript for genuinely unsolvable equations), not leak an
    // internal "DSolve: cannot classify…" error.
    assert_eq!(
      interpret("DSolve[y'[x] == y[x]^2, y[x], x]").unwrap(),
      "DSolve[Derivative[1][y][x] == y[x]^2, y[x], x]"
    );
    assert_eq!(
      interpret("DSolve[y'[x] == Sin[y[x]], y[x], x]").unwrap(),
      "DSolve[Derivative[1][y][x] == Sin[y[x]], y[x], x]"
    );
  }

  // Regression: a separable nonlinear ODE whose right-hand side is a PRODUCT
  // of an x-factor and a nonlinear y-factor (e.g. x*y[x]^2) used to be
  // misclassified — the x*y^2 term was treated as a y-free forcing term and
  // "integrated", yielding the bogus circular C[1] + Integrate[x*y[x]^2, x].
  // Without an initial condition to pin the constant it must stay
  // unevaluated, like the bare y[x]^2 case.
  #[test]
  fn separable_nonlinear_product_stays_unevaluated() {
    assert_eq!(
      interpret("DSolve[y'[x] == x y[x]^2, y[x], x]").unwrap(),
      "DSolve[Derivative[1][y][x] == x*y[x]^2, y[x], x]"
    );
    assert_eq!(
      interpret("DSolve[y'[x] == x^2 y[x]^2, y[x], x]").unwrap(),
      "DSolve[Derivative[1][y][x] == x^2*y[x]^2, y[x], x]"
    );
  }

  // An initial condition pins the constant of a separable equation, so the
  // implicit relation ∫dy/h(y) == ∫g(x)dx + C can be solved outright — the
  // nonlinear right-hand sides above are the ones the linear term classifier
  // rejects.
  #[test]
  fn separable_nonlinear_initial_value_problem() {
    assert_eq!(
      interpret("DSolve[{y'[x] == x y[x]^2, y[0] == 2}, y[x], x]").unwrap(),
      "{{y[x] -> -2/(-1 + x^2)}}"
    );
    assert_eq!(
      interpret("DSolve[{y'[x] == y[x]^2, y[0] == 1}, y[x], x]").unwrap(),
      "{{y[x] -> (1 - x)^(-1)}}"
    );
    assert_eq!(
      interpret("DSolve[{y'[x] == y[x]^3, y[0] == 1}, y[x], x]").unwrap(),
      "{{y[x] -> 1/Sqrt[1 - 2*x]}}"
    );
    // The x-factor may be any closed-form function of x, not just a monomial.
    assert_eq!(
      interpret("DSolve[{y'[x] == Cos[x] y[x]^2, y[0] == 1}, y[x], x]")
        .unwrap(),
      "{{y[x] -> (1 - Sin[x])^(-1)}}"
    );
    // A quotient separates too: y' == x/y.
    assert_eq!(
      interpret("DSolve[{y'[x] == x/y[x], y[0] == 1}, y[x], x]").unwrap(),
      "{{y[x] -> Sqrt[1 + x^2]}}"
    );
    // `DSolve[…, y, x]` asks for the Function form.
    assert_eq!(
      interpret("DSolve[{y'[t] == -t y[t]^2, y[0] == 1}, y, t]").unwrap(),
      "{{y -> Function[{t}, 2/(2 + t^2)]}}"
    );
    assert_eq!(
      interpret("DSolve[{y'[t] == (t - t^3) y[t]^2, y[0] == 1}, y, t]")
        .unwrap(),
      "{{y -> Function[{t}, 4/(4 - 2*t^2 + t^4)]}}"
    );
  }

  // Squaring away the square root when solving for y loses the branch, so the
  // root that does not meet the initial condition has to be dropped: with
  // y[0] == -1 the answer is the negative branch, not the positive one.
  #[test]
  fn separable_solution_picks_the_branch_the_condition_selects() {
    assert_eq!(
      interpret("DSolve[{y'[x] == x/y[x], y[0] == -1}, y[x], x]").unwrap(),
      "{{y[x] -> -Sqrt[1 + x^2]}}"
    );
  }

  // Initial conditions pin the constant: the ODE must not be misread as an
  // initial condition (its point is the variable x, not a number).
  #[test]
  fn first_order_initial_condition() {
    assert_eq!(
      interpret("DSolve[{y'[x] == y[x], y[0] == 1}, y[x], x]").unwrap(),
      "{{y[x] -> E^x}}"
    );
    assert_eq!(
      interpret("DSolve[{y'[x] == y[x], y[0] == 2}, y[x], x]").unwrap(),
      "{{y[x] -> 2*E^x}}"
    );
    assert_eq!(
      interpret("DSolve[{y'[x] == -y[x], y[0] == 3}, y[x], x]").unwrap(),
      "{{y[x] -> 3/E^x}}"
    );
  }

  #[test]
  fn first_order_forcing_with_ic() {
    assert_eq!(
      interpret("DSolve[{y'[x] == 2 x, y[0] == 0}, y[x], x]").unwrap(),
      "{{y[x] -> x^2}}"
    );
    assert_eq!(
      interpret("DSolve[{y'[x] == 2 x, y[0] == 1}, y[x], x]").unwrap(),
      "{{y[x] -> 1 + x^2}}"
    );
    assert_eq!(
      interpret("DSolve[{y'[x] == Cos[x], y[0] == 0}, y[x], x]").unwrap(),
      "{{y[x] -> Sin[x]}}"
    );
  }

  #[test]
  fn second_order_initial_conditions() {
    assert_eq!(
      interpret("DSolve[{y''[x] == -y[x], y[0] == 0, y'[0] == 1}, y[x], x]")
        .unwrap(),
      "{{y[x] -> Sin[x]}}"
    );
    assert_eq!(
      interpret("DSolve[{y''[x] == -y[x], y[0] == 1, y'[0] == 0}, y[x], x]")
        .unwrap(),
      "{{y[x] -> Cos[x]}}"
    );
  }

  #[test]
  fn second_order_zero_rhs() {
    // y''[x] == 0 → y[x] -> C[1] + x*C[2]
    let result = interpret("DSolve[y''[x] == 0, y[x], x]").unwrap();
    assert!(
      result == "{{y[x] -> C[1] + x*C[2]}}"
        || result == "{{y[x] -> x*C[2] + C[1]}}",
      "Got: {result}"
    );
  }

  #[test]
  fn harmonic_oscillator() {
    // y''[x] + y[x] == 0 → y[x] -> C[1]*Cos[x] + C[2]*Sin[x]
    let result = interpret("DSolve[y''[x] + y[x] == 0, y[x], x]").unwrap();
    assert!(
      result == "{{y[x] -> C[1]*Cos[x] + C[2]*Sin[x]}}"
        || result == "{{y[x] -> C[2]*Sin[x] + C[1]*Cos[x]}}",
      "Got: {result}"
    );
  }

  #[test]
  fn exponential_pair_general_solution() {
    // y''[x] == y[x] has general solution C[1]*E^x + C[2]*E^(-x).
    assert_eq!(
      interpret("DSolve[y''[x] == y[x], y[x], x]").unwrap(),
      "{{y[x] -> E^x*C[1] + C[2]/E^x}}"
    );
  }

  #[test]
  fn second_order_nonconstant_forcing_variation_of_parameters() {
    // Non-constant forcing on a constant-coefficient second-order ODE is
    // solved by variation of parameters. Regression: the forcing term used to
    // be silently dropped, returning only the homogeneous solution.
    // wolframscript: {{y[x] -> -(ArcTanh[Sin[x]]*Cos[x]) + C[1]*Cos[x] + C[2]*Sin[x]}}
    assert_eq!(
      interpret("DSolve[y''[x] + y[x] == Tan[x], y[x], x]").unwrap(),
      "{{y[x] -> -(ArcTanh[Sin[x]]*Cos[x]) + C[1]*Cos[x] + C[2]*Sin[x]}}"
    );
    // wolframscript: {{y[x] -> x + C[1]*Cos[x] + C[2]*Sin[x]}}
    assert_eq!(
      interpret("DSolve[y''[x] + y[x] == x, y[x], x]").unwrap(),
      "{{y[x] -> x + C[1]*Cos[x] + C[2]*Sin[x]}}"
    );
    // wolframscript: {{y[x] -> C[1]*Cos[x] + Cos[x]*Log[Cos[x]] + x*Sin[x] + C[2]*Sin[x]}}
    assert_eq!(
      interpret("DSolve[y''[x] + y[x] == Sec[x], y[x], x]").unwrap(),
      "{{y[x] -> C[1]*Cos[x] + Cos[x]*Log[Cos[x]] + x*Sin[x] + C[2]*Sin[x]}}"
    );
    // Distinct real roots with exponential forcing. The fundamental pair is
    // ordered by ascending root, so C[1] attaches to E^x (r=1) and C[2] to
    // E^(2*x) (r=2), matching wolframscript.
    assert_eq!(
      interpret("DSolve[y''[x] - 3*y'[x] + 2*y[x] == E^(3*x), y[x], x]")
        .unwrap(),
      "{{y[x] -> E^(3*x)/2 + E^x*C[1] + E^(2*x)*C[2]}}"
    );
    // Roots symmetric about zero (±1) are the exception: the positive root
    // leads, so C[1] attaches to E^x and C[2] to E^(-x).
    assert_eq!(
      interpret("DSolve[y''[x] - y[x] == 0, y[x], x]").unwrap(),
      "{{y[x] -> E^x*C[1] + C[2]/E^x}}"
    );
  }

  #[test]
  fn harmonic_oscillator_with_ic() {
    // y''[x] + y[x] == 0, y[0]==1, y'[0]==0 → y[x] -> Cos[x]
    assert_eq!(
      interpret("DSolve[{y''[x] + y[x] == 0, y[0] == 1, y'[0] == 0}, y[x], x]")
        .unwrap(),
      "{{y[x] -> Cos[x]}}"
    );
  }

  #[test]
  fn exponential_growth() {
    // y'[x] == y[x] → y[x] -> C[1]*E^x
    assert_eq!(
      interpret("DSolve[y'[x] == y[x], y[x], x]").unwrap(),
      "{{y[x] -> E^x*C[1]}}"
    );
  }

  #[test]
  fn exponential_growth_with_coeff() {
    // y'[x] == 2*y[x] → y[x] -> C[1]*E^(2*x)
    assert_eq!(
      interpret("DSolve[y'[x] == 2*y[x], y[x], x]").unwrap(),
      "{{y[x] -> E^(2*x)*C[1]}}"
    );
  }

  #[test]
  fn direct_integration() {
    // y'[x] == 2*x → y[x] -> x^2 + C[1]
    let result = interpret("DSolve[y'[x] == 2*x, y[x], x]").unwrap();
    assert!(
      result == "{{y[x] -> x^2 + C[1]}}" || result == "{{y[x] -> C[1] + x^2}}",
      "Got: {result}"
    );
  }

  #[test]
  fn damped_oscillator_underdamped() {
    // y'' + 2y' + 10y == 0, y(0)==1, y'(0)==0
    // Roots: -1 ± 3i → E^(-x)(Cos[3x] + Sin[3x]/3)
    let result = interpret(
      "DSolve[{y''[x] + 2*y'[x] + 10*y[x] == 0, y[0] == 1, y'[0] == 0}, y[x], x]",
    )
    .unwrap();
    assert!(
      result.contains("Cos[3*x]") && result.contains("Sin[3*x]"),
      "Got: {result}"
    );
  }

  #[test]
  fn real_distinct_roots() {
    // y'' - 3y' + 2y == 0 → roots r=1, r=2
    let result =
      interpret("DSolve[y''[x] - 3*y'[x] + 2*y[x] == 0, y[x], x]").unwrap();
    assert!(
      result.contains("E^x") && result.contains("E^(2*x)"),
      "Got: {result}"
    );
  }

  #[test]
  fn repeated_root() {
    // y'' - 2y' + y == 0 → double root r=1
    let result =
      interpret("DSolve[y''[x] - 2*y'[x] + y[x] == 0, y[x], x]").unwrap();
    // Should contain x*E^x for the repeated root part
    assert!(result.contains("E^x"), "Got: {result}");
  }

  #[test]
  fn function_form() {
    // y'' + y == 0, returning Function form
    let result = interpret("DSolve[y''[x] + y[x] == 0, y, x]").unwrap();
    assert!(result.contains("Function["), "Got: {result}");
  }

  #[test]
  fn spring_damper_system() {
    // Full spring-damper test matching the test script
    let result = interpret(
      "m = 1; k = 10; c = 2; sol = DSolve[{m*x''[t] + c*x'[t] + k*x[t] == 0, x[0] == 1, x'[0] == 0}, x[t], t][[1]]; x[t] /. sol",
    )
    .unwrap();
    assert!(
      result.contains("Cos") && result.contains("Sin"),
      "Got: {result}"
    );
  }

  // All expectations below are wolframscript's output.
  fn euler(a: &str, b: &str, c: &str) -> String {
    interpret(&format!(
      "DSolve[({a}) x^2 y''[x] + ({b}) x y'[x] + ({c}) y[x] == 0, y[x], x]"
    ))
    .unwrap()
  }

  #[test]
  fn cauchy_euler_real_roots() {
    assert_eq!(euler("1", "0", "-2"), "{{y[x] -> C[1]/x + x^2*C[2]}}");
    assert_eq!(euler("2", "1", "-1"), "{{y[x] -> C[1]/Sqrt[x] + x*C[2]}}");
    assert_eq!(
      euler("1", "1", "-2"),
      "{{y[x] -> C[1]/x^Sqrt[2] + x^Sqrt[2]*C[2]}}"
    );
    assert_eq!(
      euler("1", "0", "-3/4"),
      "{{y[x] -> C[1]/Sqrt[x] + x^(3/2)*C[2]}}"
    );
  }

  #[test]
  fn cauchy_euler_double_root_scales_the_log_by_the_root() {
    assert_eq!(euler("1", "3", "1"), "{{y[x] -> C[1]/x + (C[2]*Log[x])/x}}");
    assert_eq!(
      euler("1", "5", "4"),
      "{{y[x] -> C[1]/x^2 + (2*C[2]*Log[x])/x^2}}"
    );
    assert_eq!(
      euler("4", "0", "1"),
      "{{y[x] -> Sqrt[x]*C[1] + (Sqrt[x]*C[2]*Log[x])/2}}"
    );
    assert_eq!(euler("1", "-1", "1"), "{{y[x] -> x*C[1] + x*C[2]*Log[x]}}");
  }

  #[test]
  fn cauchy_euler_complex_roots() {
    assert_eq!(
      euler("1", "1", "5"),
      "{{y[x] -> C[1]*Cos[Sqrt[5]*Log[x]] + C[2]*Sin[Sqrt[5]*Log[x]]}}"
    );
    assert_eq!(
      euler("1", "3", "5"),
      "{{y[x] -> (C[2]*Cos[2*Log[x]])/x + (C[1]*Sin[2*Log[x]])/x}}"
    );
    assert_eq!(
      euler("1", "0", "3"),
      "{{y[x] -> Sqrt[x]*C[2]*Cos[(Sqrt[11]*Log[x])/2] + \
       Sqrt[x]*C[1]*Sin[(Sqrt[11]*Log[x])/2]}}"
    );
    // r^2 - r + 1: the one damped pair whose constants are not swapped.
    assert_eq!(
      euler("1", "0", "1"),
      "{{y[x] -> Sqrt[x]*C[1]*Cos[(Sqrt[3]*Log[x])/2] + \
       Sqrt[x]*C[2]*Sin[(Sqrt[3]*Log[x])/2]}}"
    );
  }

  #[test]
  fn cauchy_euler_symbolic_coefficients() {
    assert_eq!(
      euler("1", "1", "2 + l"),
      "{{y[x] -> C[1]*Cos[Sqrt[2 + l]*Log[x]] + \
       C[2]*Sin[Sqrt[2 + l]*Log[x]]}}"
    );
    assert_eq!(
      euler("1", "1", "-k^2"),
      "{{y[x] -> C[1]*Cosh[k*Log[x]] + I*C[2]*Sinh[k*Log[x]]}}"
    );
    assert_eq!(
      euler("2", "2", "k"),
      "{{y[x] -> C[1]*Cos[(Sqrt[k]*Log[x])/Sqrt[2]] + \
       C[2]*Sin[(Sqrt[k]*Log[x])/Sqrt[2]]}}"
    );
    assert_eq!(
      euler("1", "a", "1"),
      "{{y[x] -> x^((1 - a - Sqrt[-3 - 2*a + a^2])/2)*C[1] + \
       x^((1 - a + Sqrt[-3 - 2*a + a^2])/2)*C[2]}}"
    );
    assert_eq!(
      euler("1", "3", "k"),
      "{{y[x] -> x^((-(1/Sqrt[k]) - Sqrt[1 - k]/Sqrt[k])*Sqrt[k])*C[1] + \
       x^((-(1/Sqrt[k]) + Sqrt[1 - k]/Sqrt[k])*Sqrt[k])*C[2]}}"
    );
    assert_eq!(
      euler("1", "4", "k"),
      "{{y[x] -> x^(((-3/Sqrt[k] - Sqrt[9 - 4*k]/Sqrt[k])*Sqrt[k])/2)*C[1] + \
       x^(((-3/Sqrt[k] + Sqrt[9 - 4*k]/Sqrt[k])*Sqrt[k])/2)*C[2]}}"
    );
    assert_eq!(
      euler("1", "a", "b"),
      "{{y[x] -> x^(((-((-1 + a)/Sqrt[b]) - Sqrt[1 - 2*a + a^2 - 4*b]/Sqrt[b])\
       *Sqrt[b])/2)*C[1] + x^(((-((-1 + a)/Sqrt[b]) + \
       Sqrt[1 - 2*a + a^2 - 4*b]/Sqrt[b])*Sqrt[b])/2)*C[2]}}"
    );
  }

  #[test]
  fn cauchy_euler_divided_form_forcing_and_conditions() {
    assert_eq!(
      interpret("DSolve[y''[x] + y'[x]/x - 4 y[x]/x^2 == 0, y[x], x]").unwrap(),
      "{{y[x] -> C[1]/x^2 + x^2*C[2]}}"
    );
    assert_eq!(
      interpret("DSolve[x^2 y''[x] + x y'[x] - y[x] == 4, y[x], x]").unwrap(),
      "{{y[x] -> -4 + C[1]/x + x*C[2]}}"
    );
    assert_eq!(
      interpret("DSolve[x^2 y''[x] - 2 y[x] == x, y[x], x]").unwrap(),
      "{{y[x] -> -1/2*x + C[1]/x + x^2*C[2]}}"
    );
    assert_eq!(
      interpret("DSolve[x^2 y''[x] + x y'[x] - 4 y[x] == x^3 + 1, y[x], x]")
        .unwrap(),
      "{{y[x] -> (-5 + 4*x^3)/20 + C[1]/x^2 + x^2*C[2]}}"
    );
    assert_eq!(
      interpret(
        "DSolve[{x^2 y''[x] + 3 x y'[x] + y[x] == 0, y[1] == 2, y'[1] == 1}, \
         y[x], x]"
      )
      .unwrap(),
      "{{y[x] -> (2 + 3*Log[x])/x}}"
    );
    assert_eq!(
      interpret(
        "DSolve[{x^2 y''[x] - 2 y[x] == 0, y[1] == 1, y[2] == 3}, y[x], x]"
      )
      .unwrap(),
      "{{y[x] -> (2 + 5*x^3)/(7*x)}}"
    );
    assert_eq!(
      interpret("DSolve[x^2 y''[x] + x y'[x] + 4 y[x] == 0, y, x]").unwrap(),
      "{{y -> Function[{x}, C[1]*Cos[2*Log[x]] + C[2]*Sin[2*Log[x]]]}}"
    );
  }

  #[test]
  fn damped_constant_coefficient_pair_is_written_term_by_term() {
    assert_eq!(
      interpret("DSolve[y''[t] + 2 y'[t] + 5 y[t] == 0, y[t], t]").unwrap(),
      "{{y[t] -> (C[2]*Cos[2*t])/E^t + (C[1]*Sin[2*t])/E^t}}"
    );
    assert_eq!(
      interpret("DSolve[y''[t] - y'[t] + 3 y[t] == 0, y[t], t]").unwrap(),
      "{{y[t] -> E^(t/2)*C[2]*Cos[(Sqrt[11]*t)/2] + \
       E^(t/2)*C[1]*Sin[(Sqrt[11]*t)/2]}}"
    );
    assert_eq!(
      interpret("DSolve[2 y''[t] - 2 y'[t] + 2 y[t] == 0, y[t], t]").unwrap(),
      "{{y[t] -> E^(t/2)*C[1]*Cos[(Sqrt[3]*t)/2] + \
       E^(t/2)*C[2]*Sin[(Sqrt[3]*t)/2]}}"
    );
    assert_eq!(
      interpret("DSolve[y''[t] + y'[t] + y[t] == 0, y[t], t]").unwrap(),
      "{{y[t] -> (C[2]*Cos[(Sqrt[3]*t)/2])/E^(t/2) + \
       (C[1]*Sin[(Sqrt[3]*t)/2])/E^(t/2)}}"
    );
    assert_eq!(
      interpret("DSolve[y''[t] + 2 y'[t] + 5 y[t] == 3, y[t], t]").unwrap(),
      "{{y[t] -> 3/5 + (C[2]*Cos[2*t])/E^t + (C[1]*Sin[2*t])/E^t}}"
    );
  }

  #[test]
  fn equations_without_the_unknown_itself() {
    assert_eq!(
      interpret("DSolve[x^2 y''[x] + x y'[x] == 0, y[x], x]").unwrap(),
      "{{y[x] -> C[2] + C[1]*Log[x]}}"
    );
    assert_eq!(
      interpret("DSolve[x^2 y''[x] == 0, y[x], x]").unwrap(),
      "{{y[x] -> C[1] + x*C[2]}}"
    );
    assert_eq!(
      interpret("DSolve[x^2 y''[x] == 1, y[x], x]").unwrap(),
      "{{y[x] -> C[1] + x*C[2] - Log[x]}}"
    );
  }

  #[test]
  fn first_order_integrating_factor_of_a_power_quotient() {
    // x/x^2 is 1/x: the integrating factor is x, not Sqrt[x^2].
    assert_eq!(
      interpret("DSolve[x^2 v'[x] + x v[x] == 0, v[x], x]").unwrap(),
      "{{v[x] -> C[1]/x}}"
    );
    assert_eq!(
      interpret("DSolve[x^2 v'[x] + x v[x] == x, v[x], x]").unwrap(),
      "{{v[x] -> 1 + C[1]/x}}"
    );
  }

  #[test]
  fn conditions_joined_with_and() {
    assert_eq!(
      interpret("DSolve[y''[x] + y[x] == 0 && y[0] == 1, y[x], x]").unwrap(),
      "{{y[x] -> Cos[x] + C[2]*Sin[x]}}"
    );
  }
}

mod ndsolve {
  use super::*;

  // A plot re-evaluates its held expression at every sample point; an
  // NDSolve call in it is solved once per plot (Demonstration
  // ReactionPathsOfWeiPraterComplexReactionNetworks plots 18 of them).
  #[test]
  fn solved_once_per_plot() {
    assert_eq!(
      interpret(
        "g[t_?NumericQ] := (calls++; t); \
         calls = 0; NDSolve[{y'[t] == g[t], y[0] == 0}, y, {t, 0, 1}]; \
         single = calls; calls = 0; \
         Plot[(y /. First[NDSolve[{y'[t] == g[t], y[0] == 0}, y, {t, 0, 1}]])[x], \
         {x, 0, 1}]; {single > 0, calls == single}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  // A short pulse of the right-hand side, switched on and off at fixed
  // times by a `Piecewise` or `UnitStep`, is not stepped over on a long
  // domain whose quiet start lets the adaptive steps grow far past the
  // pulse's width (HeartElectrophysiology).
  #[test]
  fn short_time_pulse_is_not_stepped_over() {
    // Exactly (1 - E^-0.01) E^-0.01 / 0.01 = 0.98511... at t = 52.
    assert_eq!(
      interpret(
        "f[t_] := Piecewise[{{0, t < 50}, {1, 50 <= t <= 51}, {0, t > 51}}]; \
         s = NDSolve[{x'[t] == f[t] - 0.01 x[t], x[0] == 0}, x, {t, 0, 800}]; \
         Round[10^3 {x[49], x[52], x[800]} /. s[[1]]]"
      )
      .unwrap(),
      "{0, 985, 1}"
    );
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == UnitStep[t - 50] - UnitStep[t - 51] - \
         0.01 x[t], x[0] == 0}, x, {t, 0, 800}]; \
         Round[10^3 x[52] /. s[[1]]]"
      )
      .unwrap(),
      "985"
    );
    // A pulse in a system of equations, given as `If`. Exactly, x[151] is
    // 0.8738...; wolframscript steps over this pulse (see "NDSolve steps
    // over a short If pulse" in conformance_gaps.md).
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == If[300 < 2 t < 302, 1, 0] - y[t], \
         y'[t] == x[t] - y[t], x[0] == 0, y[0] == 0}, {x, y}, {t, 0, 1000}]; \
         x[151] > 0.5 /. s[[1]]"
      )
      .unwrap(),
      "True"
    );
    // The interpolation of the quiet stretch before the switch does not
    // reach across into the pulse: it stays (close to) 0 there instead of
    // undershooting.
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == UnitStep[t - 50] - UnitStep[t - 51] - \
         0.01 x[t], x[0] == 0}, x, {t, 0, 800}]; \
         Max[Abs[Table[x[t], {t, 45, 50, 0.01}] /. s[[1]]]] < 10^-9"
      )
      .unwrap(),
      "True"
    );
    // Woxi achieves that by keeping each switch in the grid twice (one
    // node per side). wolframscript's grid is laid out differently, so
    // this is not compared with it (see "NDSolve grid nodes at a
    // discontinuity" in conformance_gaps.md).
    assert_eq!(
      interpret(
        "g = Flatten[x[\"Grid\"] /. s[[1]]]; {Count[g, 50.], Count[g, 51.]}"
      )
      .unwrap(),
      "{2, 2}"
    );
  }

  // Unknowns that stand for lists of component functions, with equations
  // between such lists, solve componentwise and report one rule per list
  // (ActionPotentialPropagationAlongMyelinatedAxons).
  #[test]
  fn lists_of_component_functions() {
    assert_eq!(
      interpret(
        "u[t_] := {u1[t], u2[t]}; w[t_] := {w1[t]}; \
         sol = NDSolve[{D[u[t], t] == {u2[t], -u1[t]}, u[0] == {0, 1}, \
         D[w[t], t] == {-w1[t]}, w[0] == {1}}, {u[t], w[t]}, {t, 0, 1}]; \
         {Dimensions[sol], sol[[1, 1, 1]], \
          Round[10^6 (u[t] /. sol[[1]] /. t -> 1.)], \
          Round[10^6 (w[t] /. sol[[1]] /. t -> 1.)]}"
      )
      .unwrap(),
      "{{1, 2}, {u1[t], u2[t]}, {841471, 540302}, {367879}}"
    );
  }

  // A rate that is huge only while the state is still tiny needs minute
  // steps right at a start of 0, however long the whole domain is. The
  // shortest step used to be measured at the domain's far end, so over a
  // long domain the adaptive steps gave up at once and the fixed grid
  // stepped straight across the switch (y(1000) came out as 3.84 instead
  // of 1 - 0.999 E^-10), or no solution was found at all. As part of a
  // scheduled QA routine, Woxi Studio was tested against a randomly sampled
  // Wolfram Demonstration notebook whose rate law switched branches this
  // way; this is a self-authored, construct-equivalent example.
  #[test]
  fn fast_transient_at_zero_on_a_long_domain() {
    assert_eq!(
      interpret(
        "sol = First[NDSolve[{y'[t] == If[y[t] < 10^-3, 10^6, \
         (1 - y[t])/100], y[0] == 0}, y, {t, 0, 2000}]]; \
         {(y /. sol)[\"Domain\"], Round[10^6 y[1000] /. sol], \
          Round[10^6 (1 - 999/1000 E^-10)]}"
      )
      .unwrap(),
      "{{{0., 2000.}}, 999955, 999955}"
    );
  }

  // A zero-length domain keeps the slope at its one point
  // (SpecularAndDiffuseReflection restarts a bounce at the domain's end).
  #[test]
  fn zero_length_domain_keeps_derivatives() {
    assert_eq!(
      interpret(
        "sol = First[NDSolve[{x'[t] == 5., x[100] == 3, y''[t] == -2., \
         y[100] == 1, y'[100] == 4}, {x, y}, {t, 100, 100}]]; \
         {{x[100], x'[100], y[100], y'[100], y''[100]} /. sol, \
          (x /. sol)[\"Domain\"]}"
      )
      .unwrap(),
      "{{3., 5., 1., 4., -2.}, {{100., 100.}}}"
    );
  }

  // A parameter inside a held `If` branch of a numerically eliminated
  // constraint takes its value from the enclosing Block, rather than making
  // the constraint uncompilable (Demonstration
  // DistillationOfATernaryIdealMixture's reflux step `R[t]`).
  #[test]
  fn block_parameter_in_implicit_constraint() {
    assert_eq!(
      interpret(
        "Block[{d = 2.}, Round[10^4 ({x[2], y[2]} /. First[NDSolve[{x'[t] == -y[t], \
         y[t]^3 + y[t] == If[t < 1, x[t], d x[t]], x[0] == 1}, {x, y}, {t, 0, 2}]])]]"
      )
      .unwrap(),
      "{815, 1590}"
    );
  }

  // A Newton solve started on the root itself (the guess carried over from
  // the previous step, residual a few ulps) converges at once instead of
  // failing — that truncated the solution at t = 83.8 here.
  #[test]
  fn implicit_constraint_guess_already_the_root() {
    assert_eq!(
      interpret(
        "s = First[NDSolve[{x'[t] == -(x[t] - z[t]), z[t] + Exp[z[t]] == 2 + \
         Sin[t/10], x[0] == 0}, {x, z}, {t, 0, 200}]]; \
         {(x /. s)[[1]], Round[10^6 {x[100], z[100], x[200]} /. s]}"
      )
      .unwrap(),
      "{{{0., 200.}}, {254108, 215499, 748757}}"
    );
  }

  // A stiff system whose right-hand side solves an implicit constraint by
  // Newton iteration is integrated with Rosenbrock steps once RK4 diverges
  // (the distillation-column models of SolventSwapDistillation).
  #[test]
  fn stiff_system_with_implicit_constraint() {
    assert_eq!(
      interpret(
        "s = First[NDSolve[{x'[t] == -1000 (x[t] - z[t]), z[t] + Exp[z[t]] == \
         2 + Sin[t/10], x[0] == 0}, {x, z}, {t, 0, 200}]]; \
         {(x /. s)[[1]], Round[10^6 {x[50], z[50], x[200]} /. s]}"
      )
      .unwrap(),
      "{{{0., 200.}}, {20419, 20433, 764654}}"
    );
  }

  // A closed-form eliminated unknown next to a numerically eliminated one
  // keeps its values on the whole grid when its solution reads no highest
  // derivative (the solve for those is skipped at the grid points).
  #[test]
  fn eliminated_and_implicit_unknowns_share_the_grid() {
    assert_eq!(
      interpret(
        "sol = First[NDSolve[{x'[t] == -x[t] + a[t], a[t] == 2 x[t], \
         y[t]^3 + y[t] == x[t], x[0] == 1}, {x, a, y}, {t, 0, 1}]]; \
         Round[10^4 {x[1.], a[1.], y[1.], y[0.5]} /. sol]"
      )
      .unwrap(),
      "{27183, 54366, 11595, 9057}"
    );
  }

  // A complex-valued system is solved as the real system of its parts
  // (HarmonicElectricFieldAppliedToAParticleInAnInfiniteSquareWell).
  #[test]
  fn complex_valued_system() {
    assert_eq!(
      interpret(
        "Round[10^6 (c1[1] /. First[NDSolve[{c1'[t] == -I c1[t], c1[0] == 1}, \
         {c1}, {t, 0, 1}]])]"
      )
      .unwrap(),
      "540302 - 841471*I"
    );
    assert_eq!(
      interpret(
        "Round[10^4 (Abs[{a[2.], b[2.]}]^2 /. First[NDSolve[{a'[t] == -I b[t], \
         b'[t] == -I a[t], a[0] == 1, b[0] == 0}, {a, b}, {t, 0, 3}]])]"
      )
      .unwrap(),
      "{1732, 8268}"
    );
    assert_eq!(
      interpret(
        "Round[10^6 (Subscript[c, 1][1] /. First[NDSolve[{Subscript[c, 1]'[t] == \
         -I Subscript[c, 1][t], Subscript[c, 1][0] == 1}, {Subscript[c, 1]}, \
         {t, 0, 1}]])]"
      )
      .unwrap(),
      "540302 - 841471*I"
    );
    // A right-hand side whose parts need expanding (BohmTrajectories).
    assert_eq!(
      interpret(
        "Round[10^4 (q[1] /. First[NDSolve[{q'[t] == E^(I t) Csc[q[t]], \
         q[0] == 2}, q, {t, 0, 1}]])]"
      )
      .unwrap(),
      "26648 + 8826*I"
    );
  }

  // A WhenEvent whose event is a real-valued expression rather than a
  // logical condition fires where that expression crosses zero, and a
  // `Throw[…, "StopIntegration"]` action ends the integration there.
  #[test]
  fn when_event_on_real_valued_expression() {
    assert_eq!(
      interpret(
        "tt = 0; s = NDSolve[{x''[t] == -x[t], x[0] == 1, x'[0] == 0, \
         WhenEvent[x[t] + 1/2, Throw[tt = t, \"StopIntegration\"]]}, x, \
         {t, 0, 10}]; {Round[10^6 tt], \
         Round[10^6 (x[\"Domain\"] /. First[s])]}"
      )
      .unwrap(),
      "{2094395, {{0, 2094395}}}"
    );
    // A falling crossing of a product, with a plain "StopIntegration".
    assert_eq!(
      interpret(
        "tt = 0; NDSolve[{x'[t] == -x[t], x[0] == 1, \
         WhenEvent[2 (x[t] - 1/4), tt = t; \"StopIntegration\"]}, x, \
         {t, 0, 10}]; Round[10^6 tt]"
      )
      .unwrap(),
      "1386294"
    );
  }

  // On a solution much faster than the fixed grid the steps are refined;
  // an event is looked for on every refined sub-interval (here x first
  // reaches -1/2 and turns back within one nominal step) and located from
  // the refined point before it, so the event time and the state the
  // solution stops in are accurate: x = Cos[w t] stops at t = 2 Pi/(3 w)
  // with x' = -w Sin[2 Pi/3].
  #[test]
  fn when_event_located_inside_refined_steps() {
    assert_eq!(
      interpret(
        "Table[tt = 0; s = NDSolve[{x''[t] == -w^2 x[t], x[0] == 1, \
         x'[0] == 0, WhenEvent[x[t] + 1/2, tt = t; \"StopIntegration\"]}, \
         x, {t, 0, 100}]; {Round[10^5 (tt - 2 Pi/(3 w))], \
         Round[10 ((x'[tt] /. First[s]) / w + Sin[2 Pi/3])]}, \
         {w, {20, 50, 100, 300}}]"
      )
      .unwrap(),
      "{{0, 0}, {0, 0}, {0, 0}, {0, 0}}"
    );
  }

  // A WhenEvent on an implicit curve stops it where the condition turns
  // True, located within the step, and runs its action there
  // (TheFrankKamenetskiiProblemUsingArcLengthContinuation).
  #[test]
  fn implicit_curve_when_event_stops() {
    assert_eq!(
      interpret(
        "r = Reap[NDSolve[{y[s] == Sqrt[1 - x[s]^2], x'[s]^2 + y'[s]^2 == 1, \
         x[0] == 0, y[0] == 1, x'[0] == 1, \
         WhenEvent[y[s] < 0.5, {Sow[s], \"StopIntegration\"}]}, {x, y}, \
         {s, -1000, 1000}]]; {Round[100 x[\"Domain\"] /. First[r[[1]]]], \
         Round[10^6 r[[2]]]}"
      )
      .unwrap(),
      "{{{-105, 105}}, {{-1047198, 1047198}}}"
    );
  }

  // A WhenEvent on a derivative of a traced curve (`y'[s] == 0`, the top of
  // the parabola; the azeotrope of the arc-length VLE Demonstration) reads
  // it from the tangent. wolframscript: {1.4789431775150794,
  // 1.813460669219897*^-7, 0.9999999976104572}.
  #[test]
  fn implicit_curve_event_on_a_derivative() {
    assert_eq!(
      interpret(
        "r = Reap[NDSolve[{y[s] == 1 - x[s]^2, x'[s]^2 + y'[s]^2 == 1, \
         x[0] == -1, y[0] == 0, x'[0] == 1/Sqrt[5.], y'[0] == 2/Sqrt[5.], \
         WhenEvent[y'[s] == 0, Sow[{s, x[s], y[s]}]]}, {x, y}, {s, 0, 3}]]; \
         Max[Abs[r[[2, 1, 1]] - {1.4789431775150794, 0, 1}]] < 10^-5"
      )
      .unwrap(),
      "True"
    );
  }

  // An arclength-parameterized curve that ends well inside a wide domain
  // (the quarter circle y == Sqrt[1 - x^2] ends at x == ±1) is traced with
  // steps that shrink near the end instead of failing at the first nominal
  // step (the arc-length continuation Demonstrations integrate over
  // {s, -20000, 20000}).
  #[test]
  fn implicit_curve_ends_inside_a_wide_domain() {
    assert_eq!(
      interpret(
        "sol = Quiet[NDSolve[{y[s] == Sqrt[1 - x[s]^2], x'[s]^2 + y'[s]^2 == 1, \
         x[0] == 0, y[0] == 1, x'[0] == 1, y'[0] == 0}, {x, y}, \
         {s, -1000, 1000}]]; {Round[100 x[\"Domain\"] /. First[sol]], \
         Round[1000 {x[1.], y[1.]} /. First[sol]]}"
      )
      .unwrap(),
      "{{{-157, 157}}, {841, 540}}"
    );
  }

  // Dry friction that sticks at the belt speed puts a jump of the right-hand
  // side inside every step; refinement stops once halving no longer pays
  // instead of bisecting to the limit (DryFriction: 717185 grid points).
  #[test]
  fn sticking_friction_keeps_a_small_grid() {
    assert_eq!(
      interpret(
        "f = x /. First[NDSolve[{x''[t] + x[t] == Sign[0.5 - x'[t]], \
         x[0] == 0., x'[0] == 0.5}, x, {t, 0, 30.}]]; \
         {Length[f[\"Grid\"]] < 20000, Round[100 {f[30.], f'[30.]}]}"
      )
      .unwrap(),
      "{True, {114, -48}}"
    );
  }

  // A highly eccentric Kepler orbit passes close to the center once per
  // period; the integration must stay accurate there, so that the orbit
  // closes again after exactly one period.
  #[test]
  fn eccentric_orbit_closes_after_one_period() {
    assert_eq!(
      interpret(
        "T0 = 2 Pi (1/(2 (1 - 0.09/2)))^(3/2); \
         s = NDSolve[{x''[t] == -x[t]/(x[t]^2 + y[t]^2)^(3/2), \
         y''[t] == -y[t]/(x[t]^2 + y[t]^2)^(3/2), \
         x[0] == 1, y[0] == 0, x'[0] == 0, y'[0] == 0.3}, {x, y}, {t, 0, T0}]; \
         Round[{x[T0], y[T0]} /. First[s], 0.0001]"
      )
      .unwrap(),
      "{1., 0.}"
    );
  }

  // Derivatives can be asked for as unknowns; each gets its own rule.
  #[test]
  fn derivative_unknowns() {
    assert_eq!(
      interpret(
        "s = NDSolve[{y''[t] == -y[t], y'[0] == 0, y[0] == 1}, \
         {y''[t], y'[t], y[t]}, {t, 0, 1}]; Map[First, s, {2}]"
      )
      .unwrap(),
      "{{Derivative[2][y][t], Derivative[1][y][t], y[t]}}"
    );
    assert_eq!(
      interpret("Round[{y''[t], y'[t], y[t]} /. First[s] /. t -> 1., 0.0001]")
        .unwrap(),
      "{-0.5403, -0.8415, 0.5403}"
    );
  }

  // Total derivatives `Dt[x[t], {t, n}]` of a function of the independent
  // variable stand for its ordinary derivatives, including the
  // `Dt[x[t], t] /. t -> 0` form of an initial velocity.
  #[test]
  fn total_derivative_equations() {
    assert_eq!(
      interpret(
        "s = NDSolve[{Dt[x[t], {t, 2}] == -x[t], x[0] == 1, \
         (Dt[x[t], t] /. t -> 0) == 0}, {x[t]}, {t, 0, 1}]; \
         Round[(x[t] /. First[s]) /. t -> 1., 0.0001]"
      )
      .unwrap(),
      "0.5403"
    );
  }

  // Algebraic equations that leave one degree of freedom, closed by a
  // unit-speed condition on the derivatives, trace an implicit curve; the
  // stated slope at the start picks the orientation.
  #[test]
  fn implicit_curve_with_unit_speed() {
    assert_eq!(
      interpret(
        "s = NDSolve[{x[u]^2 + y[u]^2 == 1, x'[u]^2 + y'[u]^2 == 1, \
         x[0] == 1, y[0] == 0, x'[0] == 0, y'[0] == 1}, {x, y}, {u, -1, 2}]; \
         Round[{x[1.], y[1.], x[-1.], y[2.]} /. First[s], 0.0001]"
      )
      .unwrap(),
      "{0.5403, 0.8415, 0.5403, 0.9093}"
    );
    assert_eq!(
      interpret(
        "s = NDSolve[{x[u]^2 + y[u]^2 == 1, x'[u]^2 + y'[u]^2 == 1, \
         x[0] == 1, y[0] == 0, x'[0] == 0, y'[0] == -1}, {x, y}, {u, 0, 1}]; \
         Round[{x[1.], y[1.]} /. First[s], 0.0001]"
      )
      .unwrap(),
      "{0.5403, -0.8415}"
    );
  }

  // Three unknowns: a curve on a cylinder whose height is tied to the
  // other two by a second algebraic equation.
  #[test]
  fn implicit_curve_in_three_unknowns() {
    assert_eq!(
      interpret(
        "s = NDSolve[{x[u]^2 + y[u]^2 == 4, z[u] == x[u] y[u], \
         x'[u]^2 + y'[u]^2 + z'[u]^2 == 1, x[0] == 2, y[0] == 0, z[0] == 0, \
         x'[0] == 0, y'[0] == 0.5, z'[0] == 0.5}, {x, y, z}, {u, 0, 0.5}]; \
         Round[(x[u]^2 + y[u]^2 /. u -> 0.4 /. First[s]), 0.0001]"
      )
      .unwrap(),
      "4."
    );
  }

  // An unknown no equation mentions comes back as itself, in the requested
  // position.
  #[test]
  fn unknown_absent_from_equations() {
    assert_eq!(
      interpret(
        "Map[First, NDSolve[{x'[t] == -x[t], x[0] == 1}, {w, x}, {t, 0, 1}], {2}]"
      )
      .unwrap(),
      "{{w, x}}"
    );
    assert_eq!(
      interpret(
        "{w, Round[x[1.], 0.001]} /. First[NDSolve[{x'[t] == -x[t], x[0] == 1}, \
         {x, w}, {t, 0, 1}]]"
      )
      .unwrap(),
      "{w, 0.368}"
    );
  }

  /// An equation already solved for an unknown (`F0[t] == … - τd h'[t]`)
  /// is substituted even though its right side holds a derivative, so no
  /// DAE (and no `NDSolve::pdord`) is involved; the unknown's values read
  /// h' from the solve ("PID Control of a Tank Level").
  /// wolframscript: h(5) = 2.0485836…, F0(5) = 1.3411121….
  #[test]
  fn explicit_unknown_with_a_derivative_is_substituted() {
    let result = interpret_with_stdout(
      "sol = NDSolve[{h'[t] == F0[t] - F1[t], F1[t] == Sqrt[h[t]], \
       F0[t] == 1 + (2 - h[t]) + Int[t] + 0.1 D[2 - h[t], t], \
       Int'[t] == 2 - h[t], h[0] == 0.1, Int[0] == 0}, \
       {h[t], F1[t], F0[t], Int[t]}, {t, 0, 100}]; \
       Round[10^4 {h[t], F0[t]} /. First[sol] /. t -> 5.]",
    )
    .unwrap();
    assert_eq!(result.result, "{20486, 13411}");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
  }

  /// A constant mass matrix whose factorization interchanges rows after the
  /// first column ("Task Partitioning in Insect Societies"): every row
  /// interchange applies to the right-hand side before the forward
  /// substitution. wolframscript: WF(5) = 0.1325799…, CS(5) = 0.0171385….
  #[test]
  fn constant_mass_matrix_with_late_row_interchanges() {
    assert_eq!(
      interpret(
        "eqs = {CS''[t] == 5 (0.1 P''[t] - 0.1 WF''[t] - CS[t]/14 - CS'[t]) \
           + Abs[WF[t] - 0.1] + P[t], \
         P''[t] == 5 (0.1 CS''[t] + 0.1 Br''[t] - P[t]/40 - P[t]) + CS[t] \
           + Br[t], \
         WF''[t] == -0.1 CS''[t] - WF[t]/3. - WF'[t] + 0.05 - CS'[t], \
         Br''[t] == 10 (0.1 P''[t] - Br[t]/18 - Br'[t]) + P[t], \
         CS[0] == 0, CS'[0] == 0, Br[0] == 0, Br'[0] == 0, WF[0] == 0.1, \
         WF'[0] == 0, P[0] == 0, P'[0] == 0}; \
         Round[10^5 {WF[5], CS[5]} /. First[NDSolve[eqs, {CS, Br, P, WF}, \
         {t, 0, 5}]]]"
      )
      .unwrap(),
      "{13258, 1714}"
    );
  }

  /// An algebraic unknown coupled with the highest derivatives (a Lagrange
  /// multiplier, "Sliding Along a Curved Track") is solved for with them at
  /// every step, after `NDSolve::pdord`. Left out of the unknowns it is
  /// still solved for, and only the listed functions are reported.
  /// wolframscript: x(1) = 0.5711855246097466, l(1) = -x(1).
  #[test]
  fn algebraic_unknown_coupled_with_highest_derivatives() {
    let system = "{l[t] x[t] == x''[t], l[t] + y''[t] == 0, y''[t] == x[t], \
       x[0] == 1, x'[0] == 0, y[0] == 0, y'[0] == 0}";
    let result = interpret_with_stdout(&format!(
      "Round[10^5 {{x[1], l[1]}} /. First[NDSolve[{system}, {{x, y, l}}, \
       {{t, 0, 1}}]]]"
    ))
    .unwrap();
    assert_eq!(result.result, "{57119, -57119}");
    assert_eq!(
      result.warnings,
      vec![
        "NDSolve::pdord: Some of the functions have zero differential \
         order, so the equations will be solved as a system of \
         differential-algebraic equations."
      ]
    );
    assert_eq!(
      interpret(&format!(
        "Quiet[Keys[First[NDSolve[{system}, {{x, y}}, {{t, 0, 1}}]]]]"
      ))
      .unwrap(),
      "{x, y}"
    );
  }

  /// Many constraints among many unknowns: which unknowns are differentiated
  /// is read off every equation once (it was asked per equation, unknown
  /// and equation again). x'[t] == -x + 1 from x(0) = 0 gives 1 - 2/E for
  /// the second unknown at 1.
  #[test]
  fn many_algebraic_constraints() {
    assert_eq!(
      interpret(
        "n = 120; eqs = Join[Table[x[i]'[t] == -x[i][t] + y[i][t], {i, n}], \
         Table[y[i][t] == If[i > 1, x[i - 1][t], 1], {i, n}]]; \
         ics = Table[x[i][0] == 0, {i, n}]; \
         sol = NDSolve[Join[eqs, ics], Join[Table[x[i], {i, n}], Table[y[i], {i, n}]], {t, 0, 1}]; \
         Round[x[2][1] /. sol[[1]], 10.^-6]"
      )
      .unwrap(),
      "0.264241"
    );
  }

  /// An algebraic constraint that determines one unknown explicitly is
  /// eliminated — the constraint is solved for it, substituted into the
  /// remaining equations, and the unknown rebuilt from the solution
  /// afterwards. This is the index-1 DAE a Lagrangian model writes when a
  /// rigid link ties two coordinates together ("Dynamics of a Spring-
  /// Pendulum System"). Values checked against wolframscript.
  #[test]
  fn algebraic_constraint_is_eliminated() {
    let code = "sol = NDSolve[{x''[t] == -x[t] - v[t], v[t] == x[t]/2, \
       x[0] == 1, x'[0] == 0}, {x, v}, {t, 0, 4}]; \
       {Length[sol[[1]]], N[Round[x[3] /. sol[[1]], 0.0001]], \
        N[Round[v[3] /. sol[[1]], 0.0001]]}";
    // x'' = -3x/2 with x(0)=1, x'(0)=0 → x(3) = Cos[Sqrt[3/2] 3], v = x/2.
    let expected = (1.5f64.sqrt() * 3.0).cos();
    let result = interpret(code).unwrap();
    let nums: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split(", ")
      .map(|s| s.parse().unwrap())
      .collect();
    assert_eq!(nums[0], 2.0, "both functions come back: {result}");
    assert!((nums[1] - expected).abs() < 1e-3, "{result} vs {expected}");
    assert!(
      (nums[2] - expected / 2.0).abs() < 1e-3,
      "the eliminated function is rebuilt from its constraint: {result}"
    );
  }

  /// Algebraic equations that no closed form solves for — here two cubic
  /// equations coupling `u` and `v` — are solved together by Newton
  /// iteration at every step, alongside a constraint (`a + u == 2 X`) that
  /// is eliminated explicitly and rebuilt from them afterwards. Both
  /// unknowns equal the state, so the state follows `X' = -0.9 X`.
  #[test]
  fn coupled_numeric_constraints_with_explicit_elimination() {
    let code = "sol = NDSolve[{X'[t] == -X[t] + u[t]/10, \
       u[t]^3 + v[t] == X[t]^3 + X[t], u[t] + v[t]^3 == X[t] + X[t]^3, \
       a[t] + u[t] == 2 X[t], X[0] == 0.4, u[0] == 0.4, v[0] == 0.4}, \
       {X, u, v, a}, {t, 0, 1}][[1]]; \
       {X[t], u[t], v[t], a[t]} /. sol /. t -> 1.";
    let expected = 0.4 * (-0.9f64).exp();
    let result = interpret(code).unwrap();
    let nums: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split(", ")
      .map(|s| s.parse().unwrap())
      .collect();
    assert_eq!(nums.len(), 4, "all four functions come back: {result}");
    for n in nums {
      assert!((n - expected).abs() < 1e-6, "{result} vs {expected}");
    }
  }

  /// A constraint already written as `f[x] == rhs` (or the mirror image) is
  /// its own solution — no need to hand it to the general `Solve[]`. A
  /// second constraint in a form `Solve[]` genuinely has to work for
  /// (`z[t] + y[t] == 1`, not a bare call on either side) checks that the
  /// fallback still runs correctly alongside the fast path, in the same
  /// elimination chain. Independently written, not from any Demonstration.
  #[test]
  fn explicit_algebraic_constraints_take_the_fast_path() {
    // y = x/3 substituted into x' = -x + y gives x' = -2x/3, so
    // x(t) = 3 Exp[-2t/3]; y = x/3; z = 1 - y.
    let code = "sol = NDSolve[{x'[t] == -x[t] + y[t], y[t] == x[t]/3, \
       z[t] + y[t] == 1, x[0] == 3}, {x, y, z}, {t, 0, 2}][[1]]; \
       {x[1], y[1], z[1]} /. sol /. t -> 1.0";
    let result = interpret(code).unwrap();
    let nums: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split(", ")
      .map(|s| s.parse().unwrap())
      .collect();
    let x1 = 3.0 * (-2.0 / 3.0f64).exp();
    let expected = [x1, x1 / 3.0, 1.0 - x1 / 3.0];
    for (got, want) in nums.iter().zip(expected) {
      assert!((got - want).abs() < 1e-3, "{result}: {got} vs {want}");
    }
  }

  /// The mass/energy-balance systems a chemical-engineering or circuit
  /// Demonstration writes have highest-derivative coefficients that are
  /// plain holdup/capacitance numerals, not expressions of the state —
  /// `2 x1'[t] == …`, not `x1[t] x1'[t] == …`. `NDSolve` can then build the
  /// mass matrix once instead of at every stage of every step; this checks
  /// the *result* stays exact when it does, against the closed form for two
  /// tanks (unequal constant holdups) relaxing to a shared level.
  /// Independently written, not from any Demonstration.
  #[test]
  fn constant_mass_matrix_system_matches_closed_form() {
    // 2 x1' = -(x1 - x2), 3 x2' = (x1 - x2); y = x1 - x2 decays as
    // Exp[-5t/6] (from 1/2 + 1/3), and 2 x1 + 3 x2 is conserved at 2.
    let code = "sol = NDSolve[{2 x1'[t] == -(x1[t] - x2[t]), \
       3 x2'[t] == x1[t] - x2[t], x1[0] == 1, x2[0] == 0}, \
       {x1, x2}, {t, 0, 3}][[1]]; \
       {x1[1], x2[1]} /. sol /. t -> 1.0";
    let result = interpret(code).unwrap();
    let nums: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split(", ")
      .map(|s| s.parse().unwrap())
      .collect();
    let y1 = (-5.0 / 6.0f64).exp();
    let expected = [(2.0 + 3.0 * y1) / 5.0, (2.0 - 2.0 * y1) / 5.0];
    for (got, want) in nums.iter().zip(expected) {
      assert!((got - want).abs() < 1e-3, "{result}: {got} vs {want}");
    }
  }

  /// Unknowns need not be bare symbols: a transport equation discretized in
  /// space is written with `Subscript[c, i]` for each cell, so the whole
  /// system is `NDSolve[…, Table[Subscript[c, i], {i, 1, n}], …]`. Each
  /// compound head is keyed by a fresh symbol while integrating and restored
  /// in the solution rules.
  #[test]
  fn subscripted_unknowns_are_solved_and_restored() {
    // Two well-mixed tanks exchanging content: c1' = c2 - c1, c2' = c1 - c2,
    // so c1 + c2 is conserved and both relax to 1/2 as exp(-2t).
    let system = "sol = NDSolve[{Subscript[c, 1]'[t] == Subscript[c, 2][t] \
       - Subscript[c, 1][t], Subscript[c, 2]'[t] == Subscript[c, 1][t] \
       - Subscript[c, 2][t], Subscript[c, 1][0] == 1, \
       Subscript[c, 2][0] == 0}, {Subscript[c, 1], Subscript[c, 2]}, \
       {t, 0, 5}]; ";
    assert_eq!(
      interpret(&format!("{system}sol[[1]][[All, 1]]")).unwrap(),
      "{Subscript[c, 1], Subscript[c, 2]}",
      "the compound heads come back verbatim"
    );
    let value: f64 = interpret(&format!(
      "{system}First[Subscript[c, 1][t] /. sol] /. t -> 1.0"
    ))
    .unwrap()
    .parse()
    .expect("should be a number");
    let expected = f64::midpoint(1.0, (-2.0f64).exp());
    assert!(
      (value - expected).abs() < 1e-6,
      "expected {expected}, got {value}"
    );
  }

  /// Unknowns are also written as a single function of two arguments —
  /// `x[i, t]` rather than `Subscript[x, i][t]` — the idiom a discretized
  /// PDE or a staged process model (a chain of tanks, a distillation
  /// column's per-tray composition) uses: `Table[x[i, t], {i, 1, n}]` as
  /// the dependent-variable spec, with the equations themselves generated
  /// the same way (`Join[{eq[1]}, Table[eq[i], {i, 2, n - 1}], {eq[n]}]`).
  /// Each `x[k, t]` is keyed by a fresh single-argument symbol while
  /// integrating and restored in the solution rules.
  #[test]
  fn two_argument_indexed_unknowns_are_solved_and_restored() {
    // Three well-mixed tanks in a row, each exchanging with its neighbors:
    // x[1]' = x[2]-x[1], x[2]' = x[1]-2x[2]+x[3], x[3]' = x[2]-x[3]. Total
    // mass x[1]+x[2]+x[3] is conserved, so all three relax to 1/3.
    let system = "eq[1] = D[x[1, t], {t, 1}] == x[2, t] - x[1, t]; \
       eq[i_] := D[x[i, t], {t, 1}] == x[i - 1, t] - 2 x[i, t] + x[i + 1, t]; \
       eq[3] = D[x[3, t], {t, 1}] == x[2, t] - x[3, t]; \
       sol = NDSolve[Join[{eq[1]}, Table[eq[i], {i, 2, 2}], {eq[3]}, \
       Table[x[i, 0] == If[i == 1, 1, 0], {i, 1, 3}]], \
       Table[x[i, t], {i, 1, 3}], {t, 0, 20}]; ";
    assert_eq!(
      interpret(&format!("{system}sol[[1]][[All, 1]]")).unwrap(),
      "{x[1, t], x[2, t], x[3, t]}",
      "the indexed unknowns come back verbatim, not the fresh solver symbol"
    );
    for i in 1..=3 {
      let value: f64 =
        interpret(&format!("{system}First[x[{i}, t] /. sol] /. t -> 20.0"))
          .unwrap()
          .parse()
          .expect("should be a number");
      assert!(
        (value - 1.0 / 3.0).abs() < 1e-3,
        "x[{i}] should have relaxed to 1/3 by t=20, got {value}"
      );
    }
  }

  /// A forcing term that is nonzero only on a very narrow interval — an
  /// injected tracer pulse — must not be integrated as though it lasted a
  /// whole grid step, which would inflate the solution by the ratio of the
  /// two widths. The step is bisected until the pulse is resolved.
  #[test]
  fn a_narrow_pulse_is_resolved() {
    // y' = -y + 1000 * Boole[t <= 1/1000] over [0, 5]: the pulse injects
    // exactly 1 unit, so y(t) = Exp[-t] to within the pulse width.
    let code = "s = NDSolve[{y'[t] == -y[t] \
       + 1000 If[0 <= t <= 1/1000, 1, 0], y[0] == 0}, y, {t, 0, 5}]; \
       {(y /. s[[1]])[1.0], (y /. s[[1]])[3.0]}";
    let result = interpret(code).unwrap();
    let nums: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split(", ")
      .map(|s| s.parse().unwrap())
      .collect();
    for (value, t) in nums.iter().zip([1.0f64, 3.0]) {
      let expected = (-t).exp();
      assert!(
        (value - expected).abs() < 1e-3 * expected,
        "y({t}) should be about {expected}, got {value} (in {result})"
      );
    }
  }

  /// A smooth problem must not be refined at all: the fixed 1000-step grid
  /// is already far more accurate than the refinement tolerance, so the
  /// interpolating solution keeps exactly the points it always had.
  #[test]
  fn a_smooth_problem_keeps_the_nominal_grid() {
    let result = interpret(
      "s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 5}]; \
       Length[(y /. s[[1]])[[2]]]",
    )
    .unwrap();
    assert_eq!(result, "1001");
  }

  /// The solution rules come back in the order the functions were asked
  /// for, even though an eliminated one is solved last.
  #[test]
  fn constraint_solution_keeps_the_requested_order() {
    let result = interpret(
      "sol = NDSolve[{x'[t] == 1, w[t] == 2 x[t], x[0] == 0}, {w, x}, \
       {t, 0, 1}]; sol[[1]][[All, 1]]",
    )
    .unwrap();
    assert_eq!(result, "{w, x}");
  }

  /// Substituting the solution rules into a derivative — `y'[t] /. sol`, how
  /// a Demonstration plots a phase portrait — leaves
  /// `Derivative[1][InterpolatingFunction[…]][t]`, which has to evaluate to
  /// the slope, not stay a symbolic `Derivative[…]` echo.
  #[test]
  fn a_substituted_derivative_evaluates_numerically() {
    // y' = y, y(0) = 1 → y(t) = y'(t) = E^t.
    let result = interpret(
      "sol = NDSolve[{y'[t] == y[t], y[0] == 1}, y, {t, 0, 1}]; \
       {y[0.5], y'[0.5]} /. sol[[1]]",
    )
    .unwrap();
    let nums: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split(", ")
      .map(|s| s.parse().expect("both entries are numbers"))
      .collect();
    let expected = std::f64::consts::E.powf(0.5);
    for value in &nums {
      assert!(
        (value - expected).abs() < 1e-3,
        "expected about {expected}, got {result}"
      );
    }
  }

  /// The same for a second derivative, and for the whole solution list
  /// (`/. sol` rather than `/. sol[[1]]`).
  #[test]
  fn a_substituted_second_derivative_evaluates_numerically() {
    // y'' = -y with y(0) = 0, y'(0) = 1 → y = Sin[t], y'' = -Sin[t].
    let result = interpret(
      "sol = NDSolve[{y''[t] == -y[t], y[0] == 0, y'[0] == 1}, y, \
       {t, 0, 3}]; y''[1.0] /. sol",
    )
    .unwrap();
    let value: f64 = result
      .trim_matches(['{', '}'])
      .parse()
      .expect("a single numeric solution");
    let expected = -1.0f64.sin();
    assert!(
      (value - expected).abs() < 1e-3,
      "expected about {expected}, got {result}"
    );
  }

  /// `Interpolation` of vector- or matrix-valued data interpolates every
  /// component: `{{x1, {a, b}}, …}` gives a function returning `{a, b}`.
  #[test]
  fn interpolation_of_tensor_valued_data_interpolates_componentwise() {
    clear_state();
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, {0, 10}}, {1, {2, 20}}, {2, {4, 30}}}, \
         InterpolationOrder -> 1]; {f[0], f[1/2], f[3/2]}"
      )
      .unwrap(),
      "{{0, 10}, {1, 15}, {3, 25}}"
    );
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, {{0, 1}, {2, 3}}}, {1, {{4, 5}, {6, 7}}}}, \
         InterpolationOrder -> 1]; f[1/2]"
      )
      .unwrap(),
      "{{2, 3}, {4, 5}}"
    );
  }

  /// `PeriodicInterpolation -> True` treats the data as one period: a point
  /// outside it is wrapped into the period without `dmval`, and the pieces
  /// next to either end take their neighbors from across the seam.
  #[test]
  fn periodic_interpolation_wraps_into_the_period() {
    clear_state();
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 1}, {1, 2}, {2, 0}, {3, 1}}, \
         PeriodicInterpolation -> True]; \
         {f[0.5], f[3.5], f[-2.5], f[1/2], f[-5/2], f[{0.5, 6.5}]}"
      )
      .unwrap(),
      "{1.6875, 1.6875, 1.6875, 27/16, 27/16, {1.6875, 1.6875}}"
    );
    assert!(
      !woxi::get_captured_messages_raw()
        .iter()
        .any(|m| m.contains("dmval"))
    );
    // The derivative is periodic as well, and the function still prints
    // with its data hidden.
    assert_eq!(
      interpret("{f'[0.5] == f'[3.5] == f'[-5.5], f}").unwrap(),
      "{True, InterpolatingFunction[{{0., 3.}}, <>]}"
    );
    // A list of values is a period over 1, 2, …, n, and a lower order
    // works the same way.
    assert_eq!(
      interpret(
        "g = Interpolation[{{0, 0}, {1, 1}, {2, -1}, {3, 0}}, \
         PeriodicInterpolation -> True, InterpolationOrder -> 1]; \
         {g[-0.5], g[3.5], Interpolation[{1, 2, 3, 1}, \
         PeriodicInterpolation -> True][{1.5, 4.5, -1.5}]}"
      )
      .unwrap(),
      "{-0.5, 0.5, {1.3125, 1.3125, 1.3125}}"
    );
    // A sampled sine interpolated periodically follows the sine beyond
    // the sampled period.
    assert_eq!(
      interpret(
        "h = Interpolation[Table[{t, Sin[t]}, {t, 0, 2 Pi, Pi/8}], \
         PeriodicInterpolation -> True]; \
         Abs[h[10.] - Sin[10.]] < 10^-3"
      )
      .unwrap(),
      "True"
    );
  }

  /// Nodes spaced far below 1 are still told apart: a query between two
  /// nodes is interpolated instead of snapping to the nearest node, at any
  /// interpolation order (the grid-point match used to have a fixed
  /// absolute tolerance of 10^-15).
  #[test]
  fn interpolation_on_a_tiny_scale_grid() {
    clear_state();
    assert_eq!(
      interpret(
        "data = Table[{k 10^-17, k^2}, {k, 0, 6}]; \
         f = Interpolation[data]; g = Interpolation[data, \
         InterpolationOrder -> 1]; \
         {Abs[f[2.5*^-17] - 6.25] < 10^-12, g[1.5*^-17], f[3*^-17], \
         g[3.*^-17]}"
      )
      .unwrap(),
      "{True, 2.5, 9, 9.}"
    );
  }

  /// A time range shorter than 10^-9 keeps its end instead of collapsing
  /// onto its start, and the solution over a femtosecond span follows the
  /// exact solution between its steps, not only at them.
  #[test]
  fn ndsolve_solution_on_a_tiny_time_scale_is_smooth() {
    clear_state();
    assert_eq!(
      interpret(
        "Table[(x /. First[NDSolve[{x'[t] == -x[t], x[0] == 1}, x, \
         {t, 0, r}]])[\"Domain\"], {r, {10^-9, 5.*^-15}}]"
      )
      .unwrap(),
      "{{{0., 1.*^-9}}, {{0., 5.*^-15}}}"
    );
    assert_eq!(
      interpret(
        "w = 3*^15; s = NDSolve[{x'[t] == u[t], u'[t] == -w^2 x[t], \
         x[0] == 1, u[0] == 0}, {x, u}, {t, 0, 5*^-15}]; \
         Max[Table[Abs[(x[t] /. s[[1]]) - Cos[w t]], \
         {t, 0, 5*^-15, 1.3*^-17}]] < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  /// `Interpolation[data, x]` interpolates `data` and evaluates the result
  /// at `x`; trailing options still apply, and a symbolic `x` leaves the
  /// `InterpolatingFunction` applied to it.
  #[test]
  fn interpolation_with_evaluation_point() {
    clear_state();
    assert_eq!(
      interpret(
        "{Interpolation[{1, 4, 9, 16}, 2.5], \
         Interpolation[{{0, 1}, {1, 3}, {2, 2}}, 1/2, \
         InterpolationOrder -> 1], \
         Interpolation[{{0, 0}, {1, 1}, {2, 4}, {3, 9}}, 1.5] == \
         Interpolation[{{0, 0}, {1, 1}, {2, 4}, {3, 9}}][1.5]}"
      )
      .unwrap(),
      "{6.25, 2, True}"
    );
    assert_eq!(
      interpret("Interpolation[{1, 4, 9, 16}, y]").unwrap(),
      "InterpolatingFunction[{{1., 4.}}, <>][y]"
    );
  }

  /// `InterpolationOrder -> 0` gives a piecewise-constant step function:
  /// between two nodes it holds the value of the right node, at a node the
  /// node's own value (the first node takes the second's), and its
  /// derivative is zero. Exact data gives exact values at any query point.
  #[test]
  fn interpolation_order_zero_is_a_step_function() {
    clear_state();
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 0}, {1, 1}, {2, 4}, {3, 9}}, \
         InterpolationOrder -> 0]; \
         {f[0], f[1/2], f[1], f[1.5], f[2.9], f[3], f'[1.5]}"
      )
      .unwrap(),
      "{1, 1, 1, 4, 9, 9, 0}"
    );
    assert_eq!(
      interpret("Interpolation[{2, 3, 5, 7}, InterpolationOrder -> 0][2.5]")
        .unwrap(),
      "5"
    );
    assert_eq!(
      interpret(
        "h = Interpolation[{{0, 0}, {1, 1.5}, {2, 4}}, \
         InterpolationOrder -> 0]; {h[0.5], h[1.5], h[1/2]}"
      )
      .unwrap(),
      "{1.5, 4., 1.5}"
    );
    assert_eq!(
      interpret(
        "Interpolation[{{0, 1}, {1, 2}}, InterpolationOrder -> 0]\
         [\"InterpolationOrder\"]"
      )
      .unwrap(),
      "{0}"
    );
    // Irregularly spaced, unsorted nodes: a counting process with jumps at
    // the nodes.
    assert_eq!(
      interpret(
        "g = Interpolation[{{0.7, 2}, {0, 0}, {0.2, 0}, {1, 3}, {0.4, 1}}, \
         InterpolationOrder -> 0]; Map[g, {0.1, 0.3, 0.5, 0.75, 0.95}]"
      )
      .unwrap(),
      "{0., 1., 2., 3., 3.}"
    );
  }

  /// A multivariate grid interpolant at an exact numeric argument that is
  /// not rational (`Pi/2`, `Sqrt[2]`) evaluates its local polynomial
  /// exactly, in Newton's nested form with the nearest nodes first, as
  /// wolframscript does; a symbol keeps the call unevaluated.
  #[test]
  fn interpolation_2d_at_exact_irrational_point() {
    clear_state();
    assert_eq!(
      interpret(
        "g = Interpolation[Flatten[Table[{{x, y}, x^2 + y}, \
         {x, 0, 3}, {y, 0, 3}], 1]]; {g[Pi/2, 2], g[{Pi/2, 2}], \
         g[N[Pi/2], 2], g[3/2, 2]}"
      )
      .unwrap(),
      "{6 + (-2 + Pi/2)*(2 + Pi/2), 6 + (-2 + Pi/2)*(2 + Pi/2), \
       4.4674011002723395, 17/4}"
    );
    assert_eq!(
      interpret("{MatchQ[g[a, 1], _InterpolatingFunction[a, 1]], Simplify[g[Sqrt[2], 1/2] - 5/2]}")
        .unwrap(),
      "{True, 0}"
    );
  }

  /// A flat `{x, y, z}` list with complex `z` is a complex-valued 2-D grid:
  /// the real and imaginary parts interpolate independently, and the partial
  /// derivatives `Derivative[a, b][f]` act on the local polynomial exactly.
  #[test]
  fn interpolation_2d_complex_values_and_partial_derivatives() {
    clear_state();
    assert_eq!(
      interpret(
        "f = Interpolation[Flatten[Table[{i, j, i*j + I*(i - j)}, \
         {i, 1, 4}, {j, 1, 4}], 1]]; {f[2.5, 3.5], f[2, 3]}"
      )
      .unwrap(),
      "{8.75 - 1.*I, 6 - I}"
    );
    // Exact complex data interpolates exactly at an exact point.
    assert_eq!(
      interpret(
        "f = Interpolation[Flatten[Table[{i, j, i*j + I*(i - j)}, \
         {i, 1, 4}, {j, 1, 4}], 1]]; {f[2., 3], f[5/2, 7/2]}"
      )
      .unwrap(),
      "{6. - 1.*I, 35/4 - I}"
    );
    assert_eq!(
      interpret(
        "f = Interpolation[{{1, 2}, {2, 3 + I}, {3, 2}}]; {f[2], f[2.], f[3/2]}"
      )
      .unwrap(),
      "{3 + I, 3. + 1.*I, 11/4 + (3*I)/4}"
    );
    // Polynomial data is reproduced exactly by the order-3 local fit, so the
    // partial derivatives match the analytic ones.
    assert_eq!(
      interpret(
        "g = Interpolation[Flatten[Table[{i, j, i^2*j^3}, {i, 1, 6}, \
         {j, 1, 6}], 1]]; {Derivative[1, 0][g][2.5, 3.5], \
         Derivative[0, 2][g][2.5, 3.5], Derivative[1, 1][g][2.5, 3.5]}"
      )
      .unwrap(),
      "{214.375, 131.25, 183.75}"
    );
    assert_eq!(
      interpret(
        "h = Interpolation[Flatten[Table[{i, j, Exp[I*(i + 2 j)]}, \
         {i, 1, 5}, {j, 1, 5}], 1]]; \
         Round[Im[D[h[x, y], x]/h[x, y]] /. {x -> 2., y -> 3.}]"
      )
      .unwrap(),
      "1"
    );
  }

  /// Applying a stored `InterpolatingFunction` looks the interval up by
  /// binary search and returns grid values exactly, at both ends of the data
  /// and in the interior (sampling a large NDSolve result used to scan and
  /// re-evaluate every tabulated point per call).
  #[test]
  fn stored_interpolating_function_exact_grid_and_interior_values() {
    clear_state();
    assert_eq!(
      interpret(
        "g = Interpolation[Table[{k, k^2}, {k, 0, 50}]]; \
         {g[0], g[7], g[50], g[3.5], g[1/2]}"
      )
      .unwrap(),
      "{0, 49, 2500, 12.25, 1/4}"
    );
  }

  /// `f'`/`f''` on machine-precision interpolation data takes a fast
  /// numeric path (Newton divided differences expanded to monomial
  /// coefficients) rather than building and simplifying a symbolic
  /// Lagrange polynomial through the general evaluator — the latter turned
  /// every sample in an adaptively-plotted phase portrait into a
  /// multi-millisecond symbolic evaluation. The data here is exactly `x^2`
  /// (`f = x^2`, `f' = 2x`, `f'' = 2`), including a query exactly at a grid
  /// node — the classic singularity for a naive log-derivative Lagrange
  /// formula — to guard the replacement algorithm's correctness there too.
  #[test]
  fn interpolation_derivative_numeric_path_matches_analytic_derivative() {
    let result = interpret(
      "f = Interpolation[{{0., 0.}, {1., 1.}, {2., 4.}, {3., 9.}}]; \
       {f[1.5], f'[1.5], f''[1.5], f[1.0], f'[1.0], f''[1.0]}",
    )
    .unwrap();
    let nums: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split(", ")
      .map(|s| s.parse().expect("all entries are numbers"))
      .collect();
    let expected = [2.25, 3.0, 2.0, 1.0, 2.0, 2.0];
    for (got, want) in nums.iter().zip(expected.iter()) {
      assert!(
        (got - want).abs() < 1e-9,
        "expected {expected:?}, got {result}"
      );
    }
  }

  /// A derivative order at or beyond the local interpolating polynomial's
  /// degree is exactly zero, not a numerical artifact from over-differentiating
  /// the expanded monomial coefficients.
  #[test]
  fn interpolation_derivative_beyond_polynomial_degree_is_zero() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{0., 0.}, {1., 1.}, {2., 4.}, {3., 9.}}]; \
         Derivative[3][f][1.5]"
      )
      .unwrap(),
      "0."
    );
  }

  /// The derivative path shares the value path's extrapolation window, so a
  /// query outside the data range still differentiates the boundary piece
  /// instead of panicking or returning nonsense.
  #[test]
  fn interpolation_derivative_extrapolates_past_data_range() {
    let result = interpret(
      "f = Interpolation[{{0., 0.}, {1., 1.}, {2., 4.}, {3., 9.}}]; f'[5.0]",
    )
    .unwrap();
    let value: f64 = result.parse().expect("a number");
    assert!((value - 10.0).abs() < 1e-9, "expected 10., got {result}");
  }

  #[test]
  fn exponential_growth() {
    // NDSolve y'=y, y(0)=1, check y(0.5) ≈ E^0.5
    let result = interpret(
      "sol = NDSolve[{y'[x] == y[x], y[0] == 1}, y, {x, 0, 1}]; y[0.5] /. sol[[1]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected = std::f64::consts::E.powf(0.5);
    assert!(
      (val - expected).abs() < 0.001,
      "Expected {expected}, got {val}"
    );
  }

  // Replacing into thousands of calls copied the whole solution grid into
  // each one (quadratic time, gigabytes of memory).
  #[test]
  fn replacing_into_many_calls_shares_the_solution() {
    assert_eq!(
      interpret(
        "sol = NDSolve[{y'[x] == 1, y[0] == 0}, y, {x, 0, 500}, \
         StartingStepSize -> 0.1, Method -> {\"FixedStep\", Method -> \
         {\"ExplicitRungeKutta\", \"DifferenceOrder\" -> 4}}]; \
         TimeConstrained[Round[Total[Flatten[(y[#] & /@ Range[0, 500, 0.1]) \
         /. sol]]], 3]"
      )
      .unwrap(),
      "1250250"
    );
  }

  #[test]
  fn linear_growth() {
    // NDSolve y'=1, y(0)=0, check y(0.5) ≈ 0.5
    let result = interpret(
      "sol = NDSolve[{y'[x] == 1, y[0] == 0}, y, {x, 0, 1}]; y[0.5] /. sol[[1]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 0.5).abs() < 0.001, "Expected 0.5, got {val}");
  }

  #[test]
  fn quadratic_growth() {
    // NDSolve y'=x, y(0)=0, check y(1) ≈ 0.5
    let result = interpret(
      "sol = NDSolve[{y'[x] == x, y[0] == 0}, y, {x, 0, 1}]; y[1] /. sol[[1]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 0.5).abs() < 0.001, "Expected 0.5, got {val}");
  }

  #[test]
  fn interpolating_function_display() {
    // InterpolatingFunction should display with <> for data
    let result =
      interpret("NDSolve[{y'[x] == y[x], y[0] == 1}, y, {x, 0, 1}]").unwrap();
    assert!(
      result.contains("InterpolatingFunction") && result.contains("<>"),
      "Got: {result}"
    );
  }

  // A derivative of an interpolating function displays like the function,
  // its data hidden (wolframscript: ToString of it is 40 characters).
  #[test]
  fn derivative_displays_with_hidden_data() {
    assert_eq!(
      interpret(
        "s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 1}]; ToString[D[y[t] /. s[[1]], t]]"
      )
      .unwrap(),
      "InterpolatingFunction[{{0., 1.}}, <>][t]"
    );
    // Differentiating a quotient of interpolating functions keeps both
    // apart and evaluates to the right number.
    assert_eq!(
      interpret(
        "s = NDSolve[{y'[t] == -y[t], z'[t] == z[t], y[0] == 1, z[0] == 1}, {y, z}, {t, 0, 1}]; Round[1000 (D[Log[10, y[t]/z[t]] /. s[[1]], t] /. t -> 0.5)]"
      )
      .unwrap(),
      "-869"
    );
  }

  #[test]
  fn dependent_variable_form_keeps_the_argument() {
    // `NDSolve[…, y[x], …]` solves for y[x], so both sides of the rule carry
    // the argument; only the `y` form returns the bare function.
    assert_eq!(
      interpret("NDSolve[{y'[x] == y[x], y[0] == 1}, y[x], {x, 0, 1}]")
        .unwrap(),
      "{{y[x] -> InterpolatingFunction[{{0., 1.}}, <>][x]}}"
    );
    assert_eq!(
      interpret("NDSolve[{y'[x] == y[x], y[0] == 1}, y, {x, 0, 1}]").unwrap(),
      "{{y -> InterpolatingFunction[{{0., 1.}}, <>]}}"
    );
  }

  #[test]
  fn second_order_harmonic() {
    // NDSolve y'' + y = 0, y(0)=1, y'(0)=0, check y(Pi) ≈ -1
    let result = interpret(
      "sol = NDSolve[{y''[x] + y[x] == 0, y[0] == 1, y'[0] == 0}, y, {x, 0, 4}]; y[N[Pi]] /. sol[[1]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - (-1.0)).abs() < 0.01, "Expected -1.0, got {val}");
  }

  #[test]
  fn ndsolve_two_point_boundary_value_problem() {
    // A two-point (Dirichlet-Dirichlet) boundary value problem: the two
    // conditions are given at the domain's own endpoints rather than at a
    // shared point, so `NDSolve` can't integrate this as a plain initial
    // value problem — it has to shoot for the initial slope that lands on
    // the far condition. y'' + y == 0, y(0) = 0, y(Pi/2) = 1 → y = Sin[x].
    let result = interpret(
      "sol = NDSolve[{y''[x] + y[x] == 0, y[0] == 0, y[Pi/2] == 1}, y, \
       {x, 0, Pi/2}]; y[Pi/4] /. sol[[1]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected = std::f64::consts::FRAC_PI_4.sin();
    assert!(
      (val - expected).abs() < 1e-4,
      "Expected {expected}, got {val}"
    );
  }

  #[test]
  fn ndsolve_boundary_value_problem_with_variable_coefficient_forcing() {
    // A non-homogeneous boundary value problem with an x-dependent forcing
    // term, matching the shape of a 1D Helmholtz finite-difference
    // Demonstration: -k^2 y - y'' == f(x), y(0) == 0, y(1) == 0. With
    // k == 0 the equation reduces to -y'' == f(x) == 6x, whose solution
    // satisfying both endpoint conditions is y(x) = x - x^3 (y(0) = 0,
    // y(1) = 0, y'' = -6x).
    let result = interpret(
      "sol = NDSolve[{-y''[x] == 6*x, y[0] == 0, y[1] == 0}, y, {x, 0, 1}]; \
       y[0.5] /. sol[[1]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected = 0.5 - 0.5_f64.powi(3);
    assert!(
      (val - expected).abs() < 1e-4,
      "Expected {expected}, got {val}"
    );
  }

  // `Method -> {"Shooting", "StartingInitialConditions" -> …}` starts the
  // shooting from the stated state rather than from zeros, from which this
  // meniscus equation blows up. Its first integral ties the slope at the
  // wall to the heights at both ends.
  #[test]
  fn ndsolve_shooting_starting_initial_conditions() {
    clear_state();
    let result = interpret_with_stdout(
      "s = First[NDSolve[{h''[x] == h[x] (1 + h'[x]^2)^(3/2)/16, \
       h'[0] == -1, h[12] == 0}, h, {x, 0, 12}, Method -> {\"Shooting\", \
       \"StartingInitialConditions\" -> {h[0] == 2.94, h'[0] == -1}}]]; \
       first = -1/Sqrt[1 + h'[#]^2] - h[#]^2/32 &; \
       {Abs[h[12] /. s] < 10^-6, Abs[(first[0] - first[12]) /. s] < 10^-4, \
       2.9 < (h[0] /. s) < 3.07}",
    )
    .unwrap();
    assert_eq!(result.result, "{True, True, True}");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
  }

  // A Newton step from the default zero guess overshoots into initial
  // values whose solution blows up before x = 12; the step is halved until
  // the shot lands, quietly.
  #[test]
  fn ndsolve_shooting_damps_a_step_into_a_blow_up() {
    clear_state();
    let result = interpret_with_stdout(
      "s = First[NDSolve[{h''[x] == h[x] (1 + h'[x]^2)^(3/2)/16, \
       h'[0] == -1, h[12] == 0}, h, {x, 0, 12}]]; \
       first = -1/Sqrt[1 + h'[#]^2] - h[#]^2/32 &; \
       {Abs[h[12] /. s] < 10^-6, Abs[(first[0] - first[12]) /. s] < 10^-4}",
    )
    .unwrap();
    assert_eq!(result.result, "{True, True}");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
  }

  // A costate with its condition at the far end blows up when shot from
  // t = 0 for any guess not within 1e-4 of the answer: the shot is taken
  // from t = 300 instead, quietly. Exactly λ = 1 - 4/(304 - t) and
  // x = 2 ((304 - t)/304)^2 (MaximizingProfitInOreMining).
  #[test]
  fn ndsolve_boundary_value_problem_shot_from_the_other_end() {
    clear_state();
    let result = interpret_with_stdout(
      "s = NDSolve[{l'[t] == -(1 - l[t])^2/4, x'[t] == -x[t] (1 - l[t])/2, \
       l[300] == 0, x[0] == 2.}, {l, x}, {t, 0, 300}]; \
       Max[Abs[({l[150], x[150]} /. First[s]) - \
       {1 - 4/154., 2 (154/304.)^2}]] < 10^-6",
    )
    .unwrap();
    assert_eq!(result.result, "True");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
  }

  #[test]
  fn ndsolve_coupled_first_order_boundary_value_problem() {
    // A counterflow heat exchanger: two coupled first-order equations with
    // one condition at each end of the domain. Both temperatures change by
    // the same amount per length, so th - tc is the constant D with
    // th(0) = 400, tc(15) = 300, tc(0) = 300 + 15 D and D = 400 - tc(0),
    // i.e. D = 6.25.
    let result = interpret(
      "sol = NDSolve[{th'[z] == -(th[z] - tc[z]), \
       tc'[z] == -(th[z] - tc[z]), th[0] == 400, tc[15] == 300}, \
       {th, tc}, {z, 0, 15}][[1]]; \
       {th[15], tc[0]} /. sol /. {th -> th, tc -> tc}",
    )
    .unwrap();
    let vals: Vec<f64> = result
      .trim_matches(|c| c == '{' || c == '}')
      .split(", ")
      .map(|v| v.parse().expect("should be a number"))
      .collect();
    assert!((vals[0] - 306.25).abs() < 1e-4, "got {result}");
    assert!((vals[1] - 393.75).abs() < 1e-4, "got {result}");
  }

  #[test]
  fn ndsolve_boundary_conditions_inside_the_domain() {
    // Conditions need not sit at the domain's ends: y = Sin[x]/Sin[1]
    let num = |code: &str| -> f64 { interpret(code).unwrap().parse().unwrap() };
    let at = |x: f64| {
      num(&format!(
        "y[{x}] /. First[NDSolve[{{y''[x] + y[x] == 0, y[0] == 0, y[1] == 1}}, y, {{x, 0, N[Pi]/2}}]]"
      ))
    };
    for x in [0.3, 1.0, 1.5] {
      assert!((at(x) - x.sin() / 1f64.sin()).abs() < 1e-6, "x = {x}");
    }
    // Two interior points of a wider domain (the quantized-oscillator
    // Demonstration): y = Exp[(1 - x^2)/2]
    let y0 = num(
      "y[0.] /. First[NDSolve[{-0.5*y[x] + 0.5*x^2*y[x] - 0.5*y''[x] == 0, y[1.] == 1., y[-1.] == 1.}, y, {x, -5.9, 5.9}]]",
    );
    assert!((y0 - 0.5f64.exp()).abs() < 1e-6, "{y0}");
  }

  #[test]
  fn ndsolve_boundary_conditions_relating_several_values() {
    // A Robin condition `1 == f[0] - f'[0]` with `f'[1] == 0`: f'' = f'
    // gives f = 1 (NumericalSolutionOfTheDispersionEquation...)
    let v: f64 = interpret(
      "f[z] /. First[NDSolve[{f''[z] == f'[z], f'[1] == 0, 1. == f[0] - f'[0]}, {f[z]}, {z, 0, 1}]] /. z -> 0.5",
    )
    .unwrap()
    .parse()
    .unwrap();
    assert!((v - 1.0).abs() < 1e-6, "{v}");
    // Nonlinear, with a mixed condition at the far end
    let w: f64 = interpret(
      "y[0.5] /. First[NDSolve[{y''[x] == y[x]^2, y[0] == 1, y'[1] + y[1] == 2}, y, {x, 0, 1}]]",
    )
    .unwrap()
    .parse()
    .unwrap();
    assert!((w - 0.9828333528123083).abs() < 1e-6, "{w}");
  }

  #[test]
  fn finish_dynamic_stays_unevaluated() {
    // `FinishDynamic[]` forces a front-end redraw of pending `Dynamic`
    // content. It is a front-end operation with no kernel-side value:
    // wolframscript's kernel returns it unevaluated (it carries no
    // attributes at all), rather than `Null`.
    assert_eq!(interpret("FinishDynamic[]").unwrap(), "FinishDynamic[]");
  }

  #[test]
  fn coupled_first_order_system() {
    // x' = y, y' = -x with x(0)=1, y(0)=0 → x = cos t.
    let result = interpret(
      "s = NDSolve[{x'[t] == y[t], y'[t] == -x[t], x[0] == 1, y[0] == 0}, \
       {x, y}, {t, 0, 4}]; (x /. s[[1]])[N[Pi]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - (-1.0)).abs() < 0.01, "Expected -1.0, got {val}");
  }

  #[test]
  fn implicit_second_order_system() {
    // Equations coupled in the highest derivatives (a mass-matrix
    // system, like the trebuchet demonstration's Lagrangian equations):
    // u'' + v'' == -(u+v), u'' - v'' == -(u-v) decouples to u'' = -u,
    // v'' = -v, so with u(0)=1, u'(0)=0 the solution is u(t) = cos t.
    let result = interpret(
      "s = NDSolve[{u''[t] + v''[t] == -(u[t] + v[t]), \
       u''[t] - v''[t] == -(u[t] - v[t]), \
       u[0] == 1, u'[0] == 0, v[0] == 0, v'[0] == 0}, {u, v}, {t, 0, 3}]; \
       (u /. s[[1]])[1.0]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected = 1.0_f64.cos();
    assert!(
      (val - expected).abs() < 0.01,
      "Expected {expected}, got {val}"
    );
  }

  #[test]
  fn ndsolve_second_argument_requests_a_derivative_alongside_its_function() {
    // Regression: `NDSolve[…, {y, y'}, …]` used to bail out unevaluated —
    // `Derivative[1][y]` in the second argument wasn't recognized as a
    // request for y's derivative and was instead treated as an opaque
    // "compound head" to rename away. It should return both `y` and
    // `Derivative[1][y]` as separate InterpolatingFunction rules, sparing
    // the caller from differentiating the interpolant themselves.
    // y'' + y == 0, y(0) = 1, y'(0) = 0 → y = Cos[t], y' = -Sin[t].
    let result = interpret(
      "sol = NDSolve[{y''[t] + y[t] == 0, y[0] == 1, y'[0] == 0}, {y, y'}, \
       {t, 0, 4}]; y'[N[Pi/2]] /. sol[[1,2]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected = -(std::f64::consts::FRAC_PI_2.sin());
    assert!(
      (val - expected).abs() < 0.01,
      "Expected {expected}, got {val}"
    );
  }

  #[test]
  fn ndsolve_requested_derivative_keeps_its_own_rule_and_function_intact() {
    // The `y -> …` rule must still come back too, and unaffected by the
    // extra `Derivative[1][y] -> …` rule alongside it.
    let result = interpret(
      "sol = NDSolve[{y''[t] + y[t] == 0, y[0] == 1, y'[0] == 0}, {y, y'}, \
       {t, 0, 4}]; y[N[Pi]] /. sol[[1,1]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - (-1.0)).abs() < 0.01, "Expected -1.0, got {val}");
  }

  #[test]
  fn ndsolve_flattens_a_nested_initial_condition_list() {
    // Regression: an equations argument that groups one function's initial
    // conditions into their own sublist — `{ode, {ic1, ic2}}`, a common
    // Demonstrations idiom — used to be counted as a second, bogus equation
    // (a List isn't itself an equation) rather than flattened, so the
    // equation/function count mismatched and NDSolve bailed out unevaluated.
    // Same system as `second_order_harmonic`: y'' + y = 0, y(0)=1, y'(0)=0,
    // so y(Pi) ≈ -1.
    let result = interpret(
      "sol = NDSolve[{y''[x] + y[x] == 0, {y[0] == 1, y'[0] == 0}}, y, \
       {x, 0, 4}]; y[N[Pi]] /. sol[[1]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - (-1.0)).abs() < 0.01, "Expected -1.0, got {val}");
  }

  #[test]
  fn ndsolve_flattens_a_chained_equality_across_several_functions() {
    // Regression: a coupled system's initial conditions are commonly stated
    // as one chained equality shared by every function — `x[0] == y[0] ==
    // z[0] == 0` — rather than three separate equations. `Equal` with more
    // than two operands parses to one `Comparison` node, which NDSolve's
    // per-equation initial-condition matcher only ever recognized in its
    // two-operand form, so the whole system was left as a single bogus
    // equation and NDSolve bailed out unevaluated (already handled for a
    // PDE's boundary conditions; this system's initial conditions took the
    // separate ODE path, which never expanded the chain the same way).
    // x' = 1, y' = 2, z' = 3, all starting at 0, so at t = 5: 5, 10, 15.
    let result = interpret(
      "sol = NDSolve[{x'[t] == 1, y'[t] == 2, z'[t] == 3, \
       x[0] == y[0] == z[0] == 0}, {x, y, z}, {t, 0, 5}]; \
       Round[{x[5], y[5], z[5]} /. sol[[1]], 10^-6]",
    )
    .unwrap();
    assert_eq!(result, "{5, 10, 15}");
  }

  #[test]
  fn ndsolve_domain_extends_to_an_initial_condition_outside_it() {
    // Regression: a Demonstration commonly states its initial condition at
    // the natural reference point (`y[0] == n0`) but requests the solution
    // from a tiny epsilon onward (`{t, 0.00001, 200}`) to dodge a
    // singularity — a fractional power of `y`, a `LogPlot` — sitting right
    // at that point. NDSolve used to require the initial condition to fall
    // within the given domain and bailed out unevaluated otherwise, even
    // though the integrator has to start at the initial condition regardless
    // — it must extend the solved range to include it, exactly like the
    // `{x, xmax}` shorthand already does.
    // y' = -y, y(0) = 1 → y(t) = E^-t, so y(10) ≈ E^-10.
    let result = interpret(
      "sol = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0.00001, 200}]; \
       y[10.] /. sol[[1]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected = (-10.0_f64).exp();
    assert!(
      (val - expected).abs() < 1e-3 * expected,
      "Expected {expected}, got {val}"
    );
  }

  #[test]
  fn ndsolve_keeps_the_steps_of_a_fast_initial_layer() {
    // y' = -10^10 y decays within 1e-10 of the start, far inside the
    // tolerance that keeps a clipped domain bound off its neighbors; the
    // adaptive steps taken there must stay in the solution rather than be
    // dropped, leaving the decay to be interpolated from t == 0 to a point
    // far beyond it.
    for (t, expected) in
      [("10^-10", (-1.0_f64).exp()), ("3*10^-10", (-3.0_f64).exp())]
    {
      let val: f64 = interpret(&format!(
        "sol = NDSolve[{{y'[t] == -10^10 y[t], y[0] == 1}}, y, {{t, 0, 1}}]; \
         y[{t}] /. sol[[1]]"
      ))
      .unwrap()
      .parse()
      .expect("should be a number");
      assert!(
        (val - expected).abs() < 1e-4,
        "y[{t}]: expected {expected}, got {val}"
      );
    }
  }

  #[test]
  fn ndsolve_tiny_derivative_coefficient_from_a_singular_start() {
    // q[t]^2 y'[t] starts with a coefficient of 1e-20 next to y[t] == 1,
    // which a finite-difference mass matrix rounded to an exactly zero
    // column, so the system was left unevaluated.
    let result = interpret(
      "sol = NDSolve[{q[t]^2 y'[t] == -y[t], q'[t] == 1, y[0] == 1, \
       q[0] == 1.*^-10}, {y, q}, {t, 0, 1}]; {y[0.5], q[0.5]} /. sol[[1]]",
    )
    .unwrap();
    let nums: Vec<f64> = result
      .trim_matches(|c| c == '{' || c == '}')
      .split(", ")
      .map(|s| s.parse().expect("should be a number"))
      .collect();
    assert!(
      nums[0].abs() < 1e-12,
      "y[0.5] should have decayed: {result}"
    );
    assert!((nums[1] - 0.5).abs() < 1e-8, "q[0.5] == 0.5: {result}");
  }

  #[test]
  fn ndsolve_reports_the_requested_domain_not_the_integrated_one() {
    // Same as above, but with the initial condition well outside the
    // requested domain on either side (not just by a tiny epsilon) — the
    // extension isn't a special case for "close" gaps. What comes back is
    // still a solution over the range that was *asked* for: integrating had
    // to start at the initial condition, but the run-up to the requested
    // range is not part of the answer (wolframscript reports the same
    // domain, and warns `ifun::dmval` for a query inside the run-up).
    // Checked via the InterpolatingFunction's own reported `"Domain"`
    // rather than by sampling near the far edge, which an adaptive step
    // size can overshoot slightly and trigger an extrapolation warning for.
    let below = interpret(
      "sol = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 50, 200}]; \
       (y /. sol[[1]])[\"Domain\"]",
    )
    .unwrap();
    let above = interpret(
      "sol = NDSolve[{y'[t] == -y[t], y[10] == 1}, y, {t, -5, 5}]; \
       (y /. sol[[1]])[\"Domain\"]",
    )
    .unwrap();
    assert_eq!(below, "{{50., 200.}}", "the IC at 0 is only the run-up");
    assert_eq!(above, "{{-5., 5.}}", "the IC at 10 is only the run-up");
    // The solution over the requested range is still the right one: the
    // integration did reach it from the initial condition.
    let sampled = interpret(
      "sol = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 2, 5}]; \
       (y /. sol[[1]])[3.]",
    )
    .unwrap()
    .parse::<f64>()
    .expect("should be a number");
    let expected = (-3.0_f64).exp();
    assert!(
      (sampled - expected).abs() < 1e-6 * expected,
      "expected {expected}, got {sampled}"
    );
  }

  #[test]
  fn interpolating_function_input_form_has_no_placeholder() {
    // Regression: InterpolatingFunction's `<>` data placeholder — meant
    // only to keep display output short — was also applied under
    // InputForm, where it isn't valid syntax at all. Manipulate relies on
    // InputForm to round-trip a variable's value back through the parser
    // between frames (`ManipulateState::reevaluate`), so a body that binds
    // a Demonstration's NDSolve solution to a variable would throw a parse
    // error on the very next frame. InputForm must print the literal data.
    let result = interpret(
      "ToString[NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 5}], InputForm]",
    )
    .unwrap();
    assert!(
      result.contains("InterpolatingFunction") && !result.contains("<>"),
      "Got: {result}"
    );
    // OutputForm (the default) is unaffected — it should still abbreviate.
    let output =
      interpret("NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 5}]").unwrap();
    assert!(output.contains("<>"), "Got: {output}");
  }

  #[test]
  fn ndsolve_implicit_coefficient_times_indexed_double_derivative() {
    // Regression: a coefficient placed via implicit multiplication directly
    // before an indexed function's double derivative (`mu pos[1]''[t]`, no
    // `*`) used to fail to parse — this is exactly the shape of the
    // equations of motion in a lattice/chain ODE (e.g. coupled oscillators),
    // where each particle's acceleration is written as `mass x[k]''[t]`.
    // With mass canceling out, `mu pos[1]''[t] == -2 mu pos[1][t]` reduces
    // to `pos1'' = -2 pos1`, so with pos1(0) = 1, pos1'(0) = 0 the solution
    // is `pos1(t) = Cos[Sqrt[2] t]`.
    let result = interpret(
      "mu = 2; \
       sol = NDSolve[{mu pos[1]''[t] == -2 mu pos[1][t], \
       pos[1][0] == 1, pos[1]'[0] == 0}, pos[1], {t, 0, 2}]; \
       (pos[1] /. sol[[1]])[1.0]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected = (2.0_f64.sqrt()).cos();
    assert!(
      (val - expected).abs() < 0.01,
      "Expected {expected}, got {val}"
    );
  }

  #[test]
  fn ndsolve_rhs_calling_an_interpolating_function_stays_fast() {
    // Regression: a right-hand side that looks a value up in a table built
    // with `Interpolation[…]` (`xy = Interpolation[…]; y'[t] == -xy[y[t]]`,
    // a common way to drive an ODE off precomputed data, e.g. a physical
    // property curve) used to fall out of the residual compiler's
    // closed-form arithmetic subset entirely: every RK4 stage re-resolved
    // the call through the full generic evaluator instead of the compiled
    // numeric tree, turning a solve that should take well under a second
    // into one that took minutes. With the table set to the identity
    // function, `y' = -y` from `y(0) = 1` has the closed form `y = e^-t`.
    let start = std::time::Instant::now();
    let result = interpret(
      "xy = Interpolation[Table[{i, N[i]}, {i, -50, 50}], \
       InterpolationOrder -> 1]; \
       sol = NDSolve[{y'[t] == -xy[y[t]], y[0] == 1}, y, {t, 0, 5}]; \
       y[3.0] /. sol[[1]]",
    )
    .unwrap();
    assert!(
      start.elapsed().as_secs() < 5,
      "an Interpolation-driven residual must use the compiled numeric \
       path, not fall back to the full evaluator on every RK4 stage"
    );
    let val: f64 = result.parse().expect("should be a number");
    let expected = (-3.0_f64).exp();
    assert!(
      (val - expected).abs() < 1e-4,
      "Expected {expected}, got {val}"
    );
  }

  #[test]
  fn ndsolve_holds_its_iterator_variable_against_an_outer_block_binding() {
    // Regression: NDSolve's independent-variable spec `{t, tmin, tmax}`
    // used to be evaluated eagerly like any other argument, so a `Block`
    // (or a Manipulate control) binding a variable of the same name —
    // `Block[{t = 5}, NDSolve[{y'[t] == 1, y[0] == 0}, {y}, {t, 0, 10}]]`,
    // the shape `sol[t_] = First[NDSolve[…, {t, 0, tMax}]]` takes inside a
    // Demonstration's Manipulate — substituted 5 for every `t` in the
    // equations and the iterator spec before NDSolve ever ran, turning the
    // ODE `y'[5] == 1` (undifferentiable) into nonsense and leaving NDSolve
    // unevaluated. NDSolve now holds its arguments (matching Wolfram) so
    // the outer binding never reaches the iterator symbol; `y' == 1` from
    // `y(0) = 0` is `y = t`, so `y(7) = 7`.
    let result = interpret(
      "Block[{t = 5}, sol = First[NDSolve[{y'[t] == 1, y[0] == 0}, {y}, \
       {t, 0, 10}]]]; y[7] /. sol",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 7.0).abs() < 1e-6, "Expected 7.0, got {val}");
  }

  #[test]
  fn blow_up_before_domain_end_returns_a_truncated_interpolating_function() {
    // Regression: a solution that diverges to infinity partway through the
    // requested domain (y' = y^2, y(0) = 1 has the closed form
    // y = 1/(1-t), a vertical asymptote at t = 1) used to discard every
    // point integrated up to the blow-up and return NDSolve unevaluated —
    // a shooting-method boundary-value search routinely guesses initial
    // slopes whose trajectory blows up before reaching the requested
    // endpoint, so failing outright on any such guess broke every solve
    // downstream in the search. NDSolve should hand back an
    // InterpolatingFunction truncated to the domain it actually covered,
    // as wolframscript does (matching its `NDSolve::ndsz` behavior of
    // returning a partial solution rather than none at all).
    let result = interpret(
      "sol = NDSolve[{y[t]^2 == y'[t], y[0] == 1}, y, {t, 0, 2}]; \
       Head[sol[[1, 1, 2]]]",
    )
    .unwrap();
    assert_eq!(result, "InterpolatingFunction");

    let domain_end = interpret(
      "sol = NDSolve[{y[t]^2 == y'[t], y[0] == 1}, y, {t, 0, 2}]; \
       sol[[1, 1, 2, 1, 1, 2]]",
    )
    .unwrap();
    let end: f64 = domain_end.parse().expect("should be a number");
    assert!(
      end > 0.9 && end < 1.5,
      "expected the domain to be truncated near the t = 1 asymptote \
       (well short of the requested t = 2), got {end}"
    );
  }

  // wolframscript prints `NDSolve::ndsz` alongside the truncated
  // InterpolatingFunction whenever integration stalls before the requested
  // endpoint — the truncation above must not go silent about it.
  #[test]
  fn blow_up_before_domain_end_emits_ndsz() {
    clear_state();
    let result = interpret_with_stdout(
      "sol = NDSolve[{y[t]^2 == y'[t], y[0] == 1}, y, {t, 0, 2}]; \
       Head[sol[[1, 1, 2]]]",
    )
    .unwrap();
    assert_eq!(result.result, "InterpolatingFunction");
    assert!(
      result.warnings.iter().any(|w| w.contains("NDSolve::ndsz")),
      "expected an NDSolve::ndsz message but got: {:?}",
      result.warnings
    );
  }

  #[test]
  fn interior_initial_point_integrates_both_directions() {
    // The initial condition sits inside the domain: y' = y, y(1) = 1 on
    // {t, 0, 2} → y(t) = E^(t-1) on both sides of t = 1.
    let result = interpret(
      "s = NDSolve[{w'[t] == w[t], w[1] == 1}, w, {t, 0, 2}]; \
       f = w /. s[[1]]; {f[0.0], f[2.0]}",
    )
    .unwrap();
    let expected_lo = (-1.0_f64).exp();
    let expected_hi = std::f64::consts::E;
    let vals: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split(',')
      .map(|p| p.trim().parse().expect("should be numbers"))
      .collect();
    assert!(
      (vals[0] - expected_lo).abs() < 0.01
        && (vals[1] - expected_hi).abs() < 0.01,
      "Expected {{{expected_lo}, {expected_hi}}}, got {result}"
    );
  }

  // `lhs == rhs && cond` is a crossing of the equation taken only where the
  // rest holds (as a plain condition it was true at no sampled point and
  // never fired).
  #[test]
  fn when_event_guarded_crossing() {
    assert_eq!(
      interpret(
        "{Round[Reap[NDSolve[{y'[t] == z[t], z'[t] == -y[t], y[0] == 1, z[0] == 0, \
         WhenEvent[z[t] == 0 && t > 2, Sow[t]]}, {y, z}, {t, 0, 7}]][[2]], 0.001], \
         Round[Reap[NDSolve[{y'[t] == z[t], z'[t] == -y[t], y[0] == 1, z[0] == 0, \
         WhenEvent[z[t] == 0 && t > 4, Sow[t]]}, {y, z}, {t, 0, 7}]][[2]], 0.001], \
         Round[Reap[NDSolve[{x[1]'[t] == x[2][t], x[2]'[t] == -x[1][t], x[1][0] == 1, \
         x[2][0] == 0, WhenEvent[x[1]'[t] == 0 && t > 2, Sow[t]]}, {x[1][t], x[2][t]}, \
         {t, 0, 4}]][[2]], 0.001]}"
      )
      .unwrap(),
      "{{{3.142, 6.283}}, {{6.283}}, {{3.142}}}"
    );
  }

  // A stiff system the fixed RK4 steps cannot take goes on with adaptive
  // steps, its state events located on their points — also after an event
  // already fired on the fixed steps.
  #[test]
  fn when_event_on_a_stiff_system() {
    assert_eq!(
      interpret(
        "r = Reap[NDSolve[{y'[t] == -100000 (y[t] - Cos[t]), y[0] == 1, \
         WhenEvent[y[t] == 0.5, Sow[t]]}, y, {t, 0, 3}]]; \
         {Round[r[[2]], 0.001], Round[y[2] /. r[[1, 1]], 0.0001]}"
      )
      .unwrap(),
      "{{{1.047}}, -0.4161}"
    );
  }

  #[test]
  fn when_event_periodic_action_samples_state() {
    // `WhenEvent[Mod[t, p] == 0, Sow[…]]` fires at every multiple of `p`
    // with the state at that time (a stroboscopic / Poincaré section).
    let result = interpret(
      "Reap[NDSolve[{x'[t] == 1, x[0] == 0, \
       WhenEvent[Mod[t, 2] == 0, Sow[{t, x[t]}]]}, x, {t, 0, 7}]][[2]]",
    )
    .unwrap();
    assert_eq!(result, "{{{2., 2.}, {4., 4.}, {6., 6.}}}");
  }

  #[test]
  fn when_event_periodic_action_coupled_system() {
    // Three firings over {t, 0, 7} for period 2 Pi / 2: just count them.
    let result = interpret(
      "Length[Reap[NDSolve[{x'[t] == Cos[y[t]], y'[t] == Sin[x[t]], \
       x[0] == 1, y[0] == 2, \
       WhenEvent[Mod[t, Pi] == 0, Sow[{x[t], y[t]}]]}, {x, y}, \
       {t, 0, 10}]][[2, 1]]]",
    )
    .unwrap();
    assert_eq!(result, "3");
  }

  // A condition as the event fires where its sides cross, and the method's
  // option names may be symbols as well as strings.
  #[test]
  fn event_locator_condition_and_symbol_names() {
    for method in [
      "{\"EventLocator\", \"Event\" :> y[t] < 0.5, \"EventAction\" :> Throw[stopT = t, \"StopIntegration\"]}",
      "{EventLocator, Event :> y[t] < 0.5, EventAction :> Throw[stopT = t, \"StopIntegration\"]}",
    ] {
      clear_state();
      let result = interpret(&format!(
        "NDSolve[{{y'[t] == -y[t], y[0] == 1}}, y, {{t, 0, 10}}, \
         Method -> {method}]; Round[1000 stopT]"
      ))
      .unwrap();
      assert_eq!(result, "693", "{method}");
    }
  }

  #[test]
  fn event_locator_stops_integration() {
    // Method -> {"EventLocator", …} stops at the event crossing and runs
    // the (held) EventAction: y' = -y from y(0)=1 crosses 0.5 at ln 2.
    let result = interpret(
      "s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 10}, \
       Method -> {\"EventLocator\", \"Event\" -> y[t] - 0.5, \
       \"EventAction\" :> Throw[stopT = t, \"StopIntegration\"]}]; \
       {stopT, (y /. s[[1]])[stopT]}",
    )
    .unwrap();
    let vals: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split(',')
      .map(|p| p.trim().parse().expect("should be numbers"))
      .collect();
    assert!(
      (vals[0] - std::f64::consts::LN_2).abs() < 0.001,
      "Expected event at ln 2 ≈ 0.6931, got {}",
      vals[0]
    );
    assert!(
      (vals[1] - 0.5).abs() < 0.001,
      "Expected y at event ≈ 0.5, got {}",
      vals[1]
    );
  }

  #[test]
  fn event_locator_follows_indexed_unknowns() {
    // Unknowns written as indexed heads (`x[1]`, `x[2]`) are renamed while
    // integrating; the event must be renamed with them, or it never fires.
    // Both free particles pass 3 once the slower one does, at t = 3.
    assert_eq!(
      interpret(
        "stopT = None; \
         sol = NDSolve[{x[1]''[t] == 0, x[2]''[t] == 0, x[1][0] == 0, \
         x[2][0] == 0, x[1]'[0] == 1, x[2]'[0] == 2}, {x[1], x[2]}, \
         {t, 0, 10}, Method -> {\"EventLocator\", \
         \"Event\" -> And @@ Table[x[i][t] > 3, {i, 2}], \
         \"EventAction\" :> Throw[stopT = t, \"StopIntegration\"]}]; \
         {Round[stopT, 0.001], Round[(x[2] /. sol[[1]])[[1, 1, 2]], 0.001]}"
      )
      .unwrap(),
      "{3., 3.}"
    );
  }

  #[test]
  fn event_locator_follows_compound_head_unknowns() {
    // The same for an unknown with a compound head such as a Subscript.
    assert_eq!(
      interpret(
        "sol = NDSolve[{Subscript[c, 1]'[t] == 1, Subscript[c, 1][0] == 0}, \
         Subscript[c, 1], {t, 0, 10}, Method -> {\"EventLocator\", \
         \"Event\" -> Subscript[c, 1][t] - 2.5}]; \
         Round[(Subscript[c, 1] /. sol[[1]])[[1, 1, 2]], 0.001]"
      )
      .unwrap(),
      "2.5"
    );
  }

  #[test]
  fn event_locator_keeps_close_encounter_accuracy() {
    // A restricted three-body orbit swinging close past a primary makes
    // the fixed-step grid diverge. An `EventLocator` that never fires must
    // not change the solution: the whole leg is integrated again with
    // adaptive steps, as without the event, instead of going on from
    // where the grid diverged (whose error the chaotic orbit amplified
    // into an escape to x ≈ -2·10^5).
    let eqs = "m = 0.4; r1 = (x[t] + 1 - m)^2 + y[t]^2; \
       r2 = (x[t] - m)^2 + y[t]^2; \
       eqs = {x''[t] == 2 y'[t] + x[t] - m (x[t] + 1 - m)/r1^(3/2) - \
       (1 - m) (x[t] - m)/r2^(3/2), \
       y''[t] == -2 x'[t] + y[t] - m y[t]/r1^(3/2) - (1 - m) y[t]/r2^(3/2), \
       x[0] == -0.8, y[0] == -0.35, x'[0] == -0.5, y'[0] == 0.3};";
    for method in [
      "",
      ", Method -> {\"EventLocator\", \"Event\" :> x[t]^2 + y[t]^2 - 10^4}",
      ", Method -> {EventLocator, Event :> Abs[x[t]] > 100 || Abs[y[t]] > 100}",
    ] {
      clear_state();
      let result = interpret(&format!(
        "{eqs} s = NDSolve[eqs, {{x[t], y[t]}}, {{t, 0, 40}}{method}]; \
         Round[1000 ({{x[t], y[t]}} /. First[s] /. t -> 40)]"
      ))
      .unwrap();
      assert_eq!(result, "{-223, -124}", "{method}");
    }
  }

  #[test]
  fn event_locator_action_without_stop_continues() {
    // An `EventAction` that does not throw "StopIntegration" runs at each
    // event and the integration goes on to the end of the domain.
    let result = interpret(
      "r = Reap[NDSolve[{y''[t] == -y[t], y[0] == 1, y'[0] == 0}, y, \
       {t, 0, 10}, Method -> {\"EventLocator\", \"Event\" -> y[t], \
       \"EventAction\" :> Sow[t]}]]; \
       {Round[1000 r[[2, 1]]], y[\"Domain\"] /. r[[1, 1]]}",
    )
    .unwrap();
    assert_eq!(result, "{{1571, 4712, 7854}, {{0., 10.}}}");
  }

  #[test]
  fn event_locator_logical_event_stops_where_it_turns_true() {
    // A logical event (here a disjunction) fires where it turns True and,
    // with no `EventAction`, stops the integration there.
    let result = interpret(
      "s = NDSolve[{x''[t] == 1, x[0] == 0, x'[0] == 0}, x, {t, 0, 10}, \
       Method -> {\"EventLocator\", \"Event\" :> x[t] > 2 || x[t] < -1}]; \
       Round[1000 x[\"Domain\"] /. First[s]]",
    )
    .unwrap();
    assert_eq!(result, "{{0, 2000}}");
  }

  #[test]
  fn interpolating_function_domain_matches_domain_property() {
    // `InterpolatingFunctionDomain[if]`, from the
    // `DifferentialEquations`InterpolatingFunctionAnatomy`` package, reports
    // the same domain as `if["Domain"]`.
    let sol = "s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 3}]; \
       if = y /. s[[1]];";
    assert_eq!(
      interpret(&format!("{sol} InterpolatingFunctionDomain[if]")).unwrap(),
      interpret(&format!("{sol} if[\"Domain\"]")).unwrap()
    );
    assert_eq!(
      interpret(&format!("{sol} InterpolatingFunctionDomain[if]")).unwrap(),
      "{{0., 3.}}"
    );
  }

  #[test]
  fn interpolating_function_domain_accepts_package_context() {
    // Spelling out the package context, as notebooks saved from the
    // Demonstrations project do, is the same call.
    let sol = "s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 3}]; \
       if = y /. s[[1]];";
    assert_eq!(
      interpret(&format!(
        "{sol} DifferentialEquations`InterpolatingFunctionAnatomy`\
         InterpolatingFunctionDomain[if][[1, -1]]"
      ))
      .unwrap(),
      "3."
    );
  }

  #[test]
  fn interpolating_function_domain_reports_event_stop_time() {
    // Chained with an `EventLocator` stop (as the Demonstrations-project
    // "stroboscopic bounce" pattern does): the reported domain's upper end
    // is the time the event fired at, not the requested integration limit.
    let result = interpret(
      "s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 10}, \
       Method -> {\"EventLocator\", \"Event\" -> y[t] - 0.5}]; \
       InterpolatingFunctionDomain[y /. s[[1]]][[1, -1]]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!(
      (val - std::f64::consts::LN_2).abs() < 0.001,
      "Expected the event time ln 2 ≈ 0.6931, got {val}"
    );
  }

  #[test]
  fn interpolating_function_domain_of_plain_interpolation() {
    // Also works on an `Interpolation`/`ListInterpolation` result, not just
    // one produced by `NDSolve`.
    //
    // Spelled the way wolframscript needs it: the head lives in the
    // `DifferentialEquations`InterpolatingFunctionAnatomy`` package, which a
    // fresh kernel does not autoload, so without the `Needs` it answers with
    // the whole `InterpolatingFunction` echoed back unevaluated. Woxi keeps
    // every built-in in one namespace and so does not need the load — the
    // `Needs` is a no-op there — but writing it makes the two agree.
    assert_eq!(
      interpret(
        "Needs[\"DifferentialEquations`InterpolatingFunctionAnatomy`\"]; \
         InterpolatingFunctionDomain[Interpolation[{1, 4, 9, 16}]]"
      )
      .unwrap(),
      "{{1, 4}}"
    );
  }

  #[test]
  fn interpolation_of_one_element_rows_is_scalar_valued() {
    // `{v}` rows (as produced by `Accumulate[{f[#]} & /@ ...]`) are values.
    assert_eq!(
      interpret("Interpolation[{{1}, {4}, {9}, {16}}][3]").unwrap(),
      "9"
    );
    assert_eq!(
      interpret("InterpolatingFunctionDomain[Interpolation[{{1}, {4}, {9}}]]")
        .unwrap(),
      "{{1, 3}}"
    );
  }

  #[test]
  fn interpolating_function_domain_of_non_interpolating_function() {
    // An argument that isn't an `InterpolatingFunction` is left unevaluated,
    // like a pattern-mismatched built-in.
    assert_eq!(
      interpret("InterpolatingFunctionDomain[foo]").unwrap(),
      "InterpolatingFunctionDomain[foo]"
    );
  }

  #[test]
  fn interpolating_function_anatomy_grid_accessors() {
    // The package's other accessors report the matching properties.
    let load = "Needs[\"DifferentialEquations`InterpolatingFunctionAnatomy`\"]; \
                f = Interpolation[{1, 4, 9, 16}];";
    assert_eq!(
      interpret(&format!("{load} InterpolatingFunctionValuesOnGrid[f]"))
        .unwrap(),
      "{1, 4, 9, 16}"
    );
    assert_eq!(
      interpret(&format!("{load} InterpolatingFunctionGrid[f]")).unwrap(),
      "{{1}, {2}, {3}, {4}}"
    );
    assert_eq!(
      interpret(&format!("{load} InterpolatingFunctionCoordinates[f]"))
        .unwrap(),
      "{{1, 2, 3, 4}}"
    );
    // Same answer as the property, for every accessor.
    assert_eq!(
      interpret(&format!(
        "{load} {{InterpolatingFunctionValuesOnGrid[f] === f[\"ValuesOnGrid\"], \
         InterpolatingFunctionGrid[f] === f[\"Grid\"], \
         InterpolatingFunctionCoordinates[f] === f[\"Coordinates\"]}}"
      ))
      .unwrap(),
      "{True, True, True}"
    );
    // Anything else stays unevaluated.
    assert_eq!(
      interpret("InterpolatingFunctionValuesOnGrid[foo]").unwrap(),
      "InterpolatingFunctionValuesOnGrid[foo]"
    );
  }

  #[test]
  fn interpolating_function_values_on_grid_of_vector_solution() {
    // A vector-valued NDSolve solution has one row of components per grid
    // point; the context-qualified name (as a notebook that loaded the
    // package spells it) resolves to the same function. Both accessors are
    // qualified so a `Global` symbol of the same name cannot shadow them.
    assert_eq!(
      interpret(
        "Needs[\"DifferentialEquations`InterpolatingFunctionAnatomy`\"]; \
         f = NDSolve[{X'[t] == -X[t], X[0] == {1., 2., 3.}}, X, {t, 0, 1}]\
           [[1, 1, 2]]; \
         v = DifferentialEquations`InterpolatingFunctionAnatomy`\
         InterpolatingFunctionValuesOnGrid[f]; \
         {Length[v] == Length[DifferentialEquations`\
         InterpolatingFunctionAnatomy`InterpolatingFunctionGrid[f]], \
          Dimensions[v][[2]], First[v], MatrixQ[v, NumericQ]}"
      )
      .unwrap(),
      "{True, 3, {1., 2., 3.}, True}"
    );
  }

  #[test]
  fn symbolic_initial_condition_value() {
    // An exact symbolic IC value (like the trebuchet's
    // `θ[0] == -ArcCos[(143 - L4)/L1]`) must numericize.
    let result = interpret(
      "s = NDSolve[{y'[t] == 0, y[0] == -ArcCos[31/40]}, y, {t, 0, 1}]; \
       (y /. s[[1]])[1.0]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected = -(31.0_f64 / 40.0).acos();
    assert!(
      (val - expected).abs() < 0.001,
      "Expected {expected}, got {val}"
    );
  }

  #[test]
  fn nonlinear_pendulum_equation() {
    // Nothing about integrating an ODE numerically needs it to be linear
    // in the dependent variable. The damped driven pendulum,
    // `θ'' == -(g/l) Sin[θ] - γ θ' + a Cos[ω t]`, is the classic
    // counter-example — `Sin[θ[t]]` used to make NDSolve give up with
    // "DSolve: cannot classify term involving θ".
    let result = interpret(
      "s = NDSolve[{th''[t] == -4.905 Sin[th[t]] - 1.11 th'[t] \
         + 5.73 Cos[1.48 t], th[0] == -0.075, th'[0] == -0.075}, \
       th, {t, 0, 25}]; (th /. s[[1]])[10.0]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    // Reference: the same initial-value problem integrated with RK4 at
    // 200x this step size.
    assert!(
      (val - -0.6704006).abs() < 1e-4,
      "Expected -0.6704006, got {val}"
    );
  }

  #[test]
  fn nonlinear_first_order_equation() {
    // y' = y², y(0) = 1 has the closed form 1/(1 - t).
    let result = interpret(
      "s = NDSolve[{y'[t] == y[t]^2, y[0] == 1}, y, {t, 0, 0.5}]; \
       (y /. s[[1]])[0.4]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 1.0 / 0.6).abs() < 1e-6, "Expected 1.6667, got {val}");
  }

  #[test]
  fn domain_ends_exactly_where_asked() {
    // Stepping by adding `h` a thousand times drifts off the end of the
    // domain; the reported domain must still be the one asked for.
    assert_eq!(
      interpret("NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 5}]").unwrap(),
      "{{y -> InterpolatingFunction[{{0., 5.}}, <>]}}"
    );
    assert_eq!(
      interpret("NDSolve[{y'[t] == -y[t], y[1] == 1}, y, {t, 1, 3.5}]")
        .unwrap(),
      "{{y -> InterpolatingFunction[{{1., 3.5}}, <>]}}"
    );
  }

  #[test]
  fn solution_interpolates_between_grid_points() {
    // NDSolve's InterpolatingFunction interpolates to third order, as the
    // Wolfram Language's does, so reading the solution back off the grid
    // keeps the accuracy the integration had. Linear interpolation would
    // be out by ~1e-5 here, and its derivative by ~1e-3.
    let value = interpret(
      "s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 5}]; \
       (y /. s[[1]])[2.0023]",
    )
    .unwrap()
    .parse::<f64>()
    .expect("should be a number");
    assert!(
      (value - (-2.0023_f64).exp()).abs() < 1e-9,
      "Expected {}, got {value}",
      (-2.0023_f64).exp()
    );
    let slope = interpret(
      "s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 5}]; \
       (y /. s[[1]])'[2.0023]",
    )
    .unwrap()
    .parse::<f64>()
    .expect("should be a number");
    assert!(
      (slope - -(-2.0023_f64).exp()).abs() < 1e-7,
      "Expected {}, got {slope}",
      -(-2.0023_f64).exp()
    );
  }

  #[test]
  fn derivative_of_a_part_extracted_solution() {
    // `solutions[[i]][[2]]'[t]` — the prime differentiates the
    // InterpolatingFunction the rule was carrying. It used to be a parse
    // error (the parser demanded a `;;` after the part index).
    let result = interpret(
      "s = Flatten[NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 5}]]; \
       s[[1]][[2]]'[2.0]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!(
      (val - -(-2.0_f64).exp()).abs() < 1e-6,
      "Expected {}, got {val}",
      -(-2.0_f64).exp()
    );
  }

  /// An orthogonal-collocation scheme (used in Demonstrations of nonlinear
  /// heat conduction) pins one member of an indexed family of functions to
  /// a fixed boundary value via `n = N; Y[n][t_] := c`, after the *other*
  /// equations were already captured with a literal, still-unresolved
  /// `Y[N][t]` call inside them. That leftover call is outside the system's
  /// own dependent variables, so the residual can't be reduced to
  /// closed-form arithmetic at compile time — it used to force the *whole*
  /// right-hand side through per-step symbolic re-evaluation for every one
  /// of the fixed grid's 1000 steps, which was slow enough to look like a
  /// hang on a system of even a handful of equations. Only that one
  /// unresolved call should pay the symbolic-evaluation cost now.
  #[test]
  fn a_pinned_external_function_does_not_blow_up_the_solve() {
    // Y3' = 2 - Y3, Y2' = Y3 - Y2, Y1' = Y2 - Y1, all zero initial
    // conditions: a linear cascade with a closed-form solution via
    // repeated convolution with Exp[-t].
    let result = interpret(
      "eq1 = Y[1]'[t] == Y[2][t] - Y[1][t]; \
       eq2 = Y[2]'[t] == Y[3][t] - Y[2][t]; \
       eq3 = Y[3]'[t] == Y[4][t] - Y[3][t]; \
       n = 4; Y[n][t_] := 2; \
       sol = NDSolve[{eq1, eq2, eq3, Y[1][0] == 0, Y[2][0] == 0, \
         Y[3][0] == 0}, {Y[1], Y[2], Y[3]}, {t, 0, 1}]; \
       {Y[1][1.], Y[2][1.], Y[3][1.]} /. sol[[1]]",
    )
    .unwrap();
    let nums: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split(", ")
      .map(|s| s.parse().expect("all three solutions are numbers"))
      .collect();
    let y3 = 2.0 * (1.0 - (-1.0_f64).exp());
    let y2 = 2.0 - 2.0 * (-1.0_f64).exp() * 2.0;
    let y1 = 2.0 - (-1.0_f64).exp() * 5.0;
    for (value, expected, name) in [
      (nums[0], y1, "Y[1]"),
      (nums[1], y2, "Y[2]"),
      (nums[2], y3, "Y[3]"),
    ] {
      assert!(
        (value - expected).abs() < 1e-3,
        "{name}(1) should be about {expected}, got {value} (in {result})"
      );
    }
  }

  /// `{t, tmax}` (no explicit `tmin`) integrates from the initial
  /// conditions' t-value out to `tmax` — the shorthand used throughout the
  /// Wolfram Demonstrations Project for time-only integration. It must
  /// match the explicit three-argument form exactly, and it must also work
  /// backward when `tmax` is on the other side of the initial point.
  #[test]
  fn two_argument_domain_matches_explicit_bounds() {
    let explicit =
      interpret("s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 2}]; (y /. s[[1]])[2]")
        .unwrap();
    let shorthand = interpret(
      "s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 2}]; (y /. s[[1]])[2]",
    )
    .unwrap();
    assert_eq!(explicit, shorthand);

    // Backward: tmax below the initial point integrates the other way.
    let backward = interpret(
      "s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, -2}]; (y /. s[[1]])[-2]",
    )
    .unwrap();
    let val: f64 = backward.parse().expect("should be a number");
    let expected = 2.0_f64.exp();
    assert!(
      (val - expected).abs() < 1e-3,
      "y(-2) should be about {expected}, got {val}"
    );
  }

  /// A coupled linear system whose coefficients are astronomically larger
  /// than the state (an oscillator with a huge angular frequency, as in
  /// models working in natural units far from 1) used to come back
  /// unevaluated: the Jacobian used to advance each step was recovered by
  /// perturbing the highest-derivative slot by a fixed `1.0` and
  /// subtracting the unperturbed residual, and when that residual is
  /// already of order `1e16` the `+1.0` rounds away in `f64`, so every
  /// entry of that column reads as exactly zero — a falsely singular
  /// pivot. Scaling the perturbation to the residual's own magnitude fixes
  /// it. `x'' = -omega^2 x` with `omega = 10^9` has the closed form
  /// `x(t) = A Cos[omega t]`.
  #[test]
  fn coupled_system_survives_a_huge_coefficient() {
    let result = interpret(
      "s = NDSolve[{x'[t] == v[t], v'[t] == -(10^9)^2 x[t], \
       x[0] == 1, v[0] == 0}, {x, v}, {t, 10^-9}]; (x /. s[[1]])[10^-9]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected = 1.0_f64.cos(); // Cos[omega * t] at t = 1/omega.
    assert!(
      (val - expected).abs() < 1e-3,
      "x(1/omega) should be about {expected}, got {val}"
    );
  }

  /// `NDSolve[eqns, u, {t, t0, t1}, {x, x0, x1}]` — four positional
  /// arguments rather than three — solves a scalar parabolic PDE (a
  /// heat/diffusion-equation shape) by the method of lines. A linear
  /// (harmonic) initial profile with boundary conditions consistent with
  /// it is a steady state of the heat equation (`D[x, {x, 2}] == 0`), so
  /// the solution must stay exactly on that line for every `t`.
  #[test]
  fn pde_heat_equation_preserves_a_harmonic_steady_state() {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t] == D[u[t, x], {x, 2}], u[0, x] == x, \
       u[t, 0] == 0, u[t, 1] == 1}, u, {t, 0, 1}, {x, 0, 1}]; \
       (u[t, x] /. sol[[1]]) /. {t -> 0.7, x -> 0.4}",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 0.4).abs() < 1e-6, "Expected 0.4, got {val}");
  }

  /// `Sin[Pi x] Exp[-Pi^2 t]` is the textbook separated solution of the
  /// heat equation `u_t == u_xx` with `u(0, x) = Sin[Pi x]` and Dirichlet
  /// zero at both ends — a check independent of the solver's own
  /// discretization.
  #[test]
  fn pde_heat_equation_matches_sinusoidal_decay() {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t] == D[u[t, x], {x, 2}], \
       u[0, x] == Sin[Pi x], u[t, 0] == 0, u[t, 1] == 0}, u, {t, 0, 0.1}, \
       {x, 0, 1}]; (u[t, x] /. sol[[1]]) /. {t -> 0.05, x -> 0.5}",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected = (std::f64::consts::PI / 2.0).sin()
      * (-std::f64::consts::PI.powi(2) * 0.05).exp();
    assert!(
      (val - expected).abs() < 1e-2,
      "Expected about {expected}, got {val}"
    );
  }

  /// A system mixing an unknown group with only an `x` derivative (so `y`
  /// is a mere parameter: plain ODEs in `x`) and a diffusive group with
  /// second `y` derivatives and Neumann ends. The ODE group has the exact
  /// solution `a[x, y] == E^-x`, `b[x, y] == 300 + 1 - E^-x`, independent
  /// of `y`; the diffusive group stays at its uniform profile.
  #[test]
  fn pde_system_mixing_parameter_ode_and_diffusive_groups() {
    let result = interpret(
      "f = NDSolveValue[{D[a[x, y], x] == -a[x, y], \
       D[b[x, y], x] == a[x, y], a[0, y] == 1, b[0, y] == 300, \
       D[d[x, y], x] == 0.01 D[d[x, y], y, y] - d[x, y], d[0, y] == 1, \
       (D[d[x, y], y] /. y -> -0.5) == 0, (D[d[x, y], y] /. y -> 0.5) == 0}, \
       {b, a, d}, {x, 0, 1}, {y, -0.5, 0.5}]; \
       {f[[1]][1., 0.2], f[[2]][0.5, -0.3], f[[3]][1., 0.]}",
    )
    .unwrap();
    let vals: Vec<f64> = result
      .trim_matches(|c| c == '{' || c == '}')
      .split(", ")
      .map(|v| v.parse().expect("number"))
      .collect();
    assert!((vals[0] - (301.0 - (-1.0f64).exp())).abs() < 1e-6);
    assert!((vals[1] - (-0.5f64).exp()).abs() < 1e-6);
    assert!((vals[2] - (-1.0f64).exp()).abs() < 1e-3);
  }

  #[test]
  fn pde_heat_equation_returns_named_interpolating_function() {
    let result = interpret(
      "NDSolve[{D[u[t, x], t] == D[u[t, x], {x, 2}], u[0, x] == x, \
       u[t, 0] == 0, u[t, 1] == 1}, u, {t, 0, 1}, {x, 0, 1}]",
    )
    .unwrap();
    assert!(
      result.starts_with("{{u -> InterpolatingFunction[")
        && result.contains("{3, 3}"),
      "Got: {result}"
    );
  }

  /// The domain declared as `{x, ...}, {t, ...}` (space before time) forces
  /// the solver to retry the space/time roles swapped. Before matching the
  /// swapped roles, it first tries the unswapped ones and calls the initial
  /// condition matcher on `Sin[Pi x]` — a one-argument call — as a candidate
  /// `u[t0, x]` shape. The matcher used to index that call's second argument
  /// before checking its arity, panicking instead of rejecting the shape and
  /// falling through to the swapped attempt that actually matches.
  #[test]
  fn pde_initial_condition_matcher_rejects_a_one_argument_call_without_panicking()
   {
    let result = interpret(
      "NDSolve[{D[u[x, t], t] == D[u[x, t], {x, 2}], u[x, 0] == Sin[Pi x], \
       u[0, t] == 0, u[1, t] == 0}, u, {x, 0, 1}, {t, 0, 1}]",
    )
    .unwrap();
    assert!(
      result.starts_with("{{u -> InterpolatingFunction["),
      "Got: {result}"
    );
  }

  /// A PDE unknown written with its arguments (`u[x, t]`) is solved like the
  /// bare `u`, and the rule is keyed by the applied form with an
  /// `InterpolatingFunction[...][x, t]` value.
  #[test]
  fn ndsolve_pde_unknown_given_as_applied_function() {
    let result = interpret(
      "sol = NDSolve[{D[u[x, t], t] == D[u[x, t], {x, 2}], \
       u[x, 0] == Sin[Pi x], u[0, t] == 0, u[1, t] == 0}, u[x, t], \
       {x, 0, 1}, {t, 0, 1}]; \
       {Length[sol], sol[[1, 1, 1]], \
       Round[u[x, t] /. sol /. {x -> 0.5, t -> 0.1}, 0.01]}",
    )
    .unwrap();
    assert_eq!(result, "{1, u[x, t], {0.37}}");
  }

  /// A piecewise (`If`) diffusion coefficient next to a `NeumannValue`
  /// boundary term still lowers to a flux condition: the unit-source bar
  /// with insulated ends gains heat at the source rate whichever region the
  /// coefficient switches on.
  #[test]
  fn ndsolve_neumann_value_piecewise_coefficient() {
    for (a, b) in [("1/10", "1"), ("1", "1/10"), ("1/2", "1/2")] {
      let code = format!(
        "u = NDSolveValue[{{D[w[x, t], t] - If[x <= 0.4, {a}, {b}] \
         D[w[x, t], x, x] - 1 == NeumannValue[0, x == 0] + \
         NeumannValue[0, x == 1], w[x, 0] == 0}}, w, {{x, 0, 1}}, \
         {{t, 0, 1}}]; Head[u] === InterpolatingFunction && \
         Round[10 NIntegrate[u[x, 1.], {{x, 0, 1}}]] == 10"
      );
      assert_eq!(interpret(&code).unwrap(), "True", "a={a}, b={b}");
    }
  }

  /// A stationary radial operator `-(1/r) ∂r(r ∂r u)` on a range symmetric
  /// about the axis puts a grid point on `r == 0`, where the row is `0/0`;
  /// it takes its limit there (`u_r / r → u_rr`), so the quadratic exact
  /// solution `1/4 - r^2 + x` is reproduced, whichever variable is first.
  #[test]
  fn ndsolve_stationary_removable_axis_singularity() {
    for doms in ["{x, 0, 1}, {r, -1/2, 1/2}", "{r, -1/2, 1/2}, {x, 0, 1}"] {
      let code = format!(
        "f = NDSolveValue[{{-(1/r) D[r D[u[x, r], r], r] - \
         D[u[x, r], x, x] == 4 + NeumannValue[1, x == 1] + \
         DirichletCondition[u[x, r] == x, r == -1/2] + \
         DirichletCondition[u[x, r] == x, r == 1/2] + \
         DirichletCondition[u[x, r] == 1/4 - r^2, x == 0]}}, u, {doms}]; \
         Max[Abs[Flatten[Table[f[x, r] - (1/4 - r^2 + x), \
         {{x, {{0.3, 0.7, 1.}}}}, {{r, {{-0.2, 0., 0.35}}}}]]]] < 10^-6"
      );
      assert_eq!(interpret(&code).unwrap(), "True", "{doms}");
    }
  }

  /// `NeumannValue[g, x == x0]` on the right-hand side is the natural
  /// boundary condition `n·(c ∇u) = g` (outward normal `n`), so a constant
  /// inflow `g` at one end of a diffusing bar with an insulated other end
  /// raises the total heat by exactly `g` per unit time, for any diffusion
  /// coefficient `c`. The solution takes the space variable first.
  #[test]
  fn ndsolve_neumann_value_conserves_total_heat() {
    for (c, g) in [("1", "1"), ("2", "3"), ("1/2", "1")] {
      let code = format!(
        "u = NDSolveValue[{{D[w[x, t], t] - {c} D[w[x, t], x, x] == \
         NeumannValue[{g}, x == 0] + NeumannValue[0, x == 1], \
         w[x, 0] == 0}}, w, {{t, 0, 1}}, {{x, 0, 1}}]; \
         Round[100 NIntegrate[u[x, 1.], {{x, 0, 1}}] / {g}]"
      );
      assert_eq!(interpret(&code).unwrap(), "100", "c = {c}, g = {g}");
    }
  }

  /// A `NeumannValue` flux can depend on the unknown itself and on a
  /// second unknown that only evolves in time (no space derivative), the
  /// coupled bar/reservoir shape: the heat the bar gains is the heat the
  /// reservoir loses, `∫Θ dx + β Θr = β` for `Θ(x, 0) = 0`, `Θr(0) = 1`.
  #[test]
  fn ndsolve_neumann_value_couples_a_time_only_unknown() {
    let result = interpret(
      "sol = NDSolveValue[{D[a[x, t], t] - D[a[x, t], x, x] == \
       NeumannValue[-(a[x, t] - b[x, t]), x == 0] + NeumannValue[0, x == 1], \
       a[x, 0] == 0, 2 D[b[x, t], t] == -(b[x, t] - a[x, t]), b[x, 0] == 1}, \
       {a, b}, {t, 0, 2}, {x, 0, 1}]; \
       Round[100 (NIntegrate[sol[[1]][x, 1.5], {x, 0, 1}] + \
       2 sol[[2]][0, 1.5])]",
    )
    .unwrap();
    assert_eq!(result, "200");
  }

  /// A PDE missing the boundary condition at one end is still solved, as
  /// in wolframscript: the end without a condition keeps the PDE itself,
  /// discretized one-sidedly, and `NDSolve::bcart` warns about it. The
  /// linear initial profile is then a steady state, as it is in
  /// wolframscript (`u[1, 1.]` is `0.99999988…` there).
  #[test]
  fn pde_heat_equation_with_one_boundary_condition_warns_and_solves() {
    let result = interpret_with_stdout(
      "sol = NDSolve[{D[u[t, x], t] == D[u[t, x], {x, 2}], u[0, x] == x, \
       u[t, 0] == 0}, u, {t, 0, 1}, {x, 0, 1}]; \
       Round[{u[1, 0.5], u[1, 1.]} /. sol[[1]], 10^-5]",
    )
    .unwrap();
    assert_eq!(result.result, "{1/2, 1}");
    assert!(
      result.warnings.iter().any(|w| w.starts_with(
        "NDSolve::bcart: Warning: an insufficient number of boundary \
         conditions have been specified for the direction of independent \
         variable x."
      )),
      "{:?}",
      result.warnings
    );
  }

  /// The PDE branch's `InterpolatingFunction` must be usable exactly like
  /// any other two-argument one — in particular as the function
  /// `ContourPlot` samples over its `{t, x}` grid, the shape a
  /// `Manipulate`-driven heat-equation plot depends on.
  #[test]
  fn pde_heat_equation_feeds_a_contour_plot() {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t] == D[u[t, x], {x, 2}], u[0, x] == x, \
       u[t, 0] == 0, u[t, 1] == 1}, u, {t, 0, 1}, {x, 0, 1}]; \
       ExportString[ContourPlot[Evaluate[u[t, x] /. sol[[1]]], {t, 0, 1}, \
       {x, 0, 1}, PlotPoints -> 10, Contours -> {0.5}], \"SVG\"]",
    )
    .unwrap();
    assert!(result.contains("<svg"), "Got: {result}");
  }

  /// The Neumann analog of `pde_heat_equation_preserves_a_harmonic_steady_state`:
  /// a linear ramp `u = x` is a steady state of `u_t == u_xx` (its second
  /// derivative is zero) whose own slope is `1` everywhere, so it's also
  /// consistent with a zero-flux Dirichlet start (`u(t, 0) == 0`) and a
  /// unit-flux Neumann end (`∂u/∂x(t, 1) == 1`, the parsed form of
  /// `D[u[t, x], x] /. x -> 1`). The solution must stay exactly on that
  /// line for every `t`.
  #[test]
  fn pde_neumann_boundary_preserves_a_harmonic_steady_state() {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t] == D[u[t, x], {x, 2}], u[0, x] == x, \
       u[t, 0] == 0, (D[u[t, x], x] /. x -> 1) == 1}, u, {t, 0, 1}, \
       {x, 0, 1}]; (u[t, x] /. sol[[1]]) /. {t -> 0.7, x -> 0.4}",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 0.4).abs() < 1e-6, "Expected 0.4, got {val}");
  }

  /// A coefficient (here a Nusselt-style parabolic velocity profile,
  /// `Vmax (1 - (x/L)^2)`) multiplying the evolution equation's time
  /// derivative — the shape a convection-diffusion-reaction transport
  /// equation across a falling liquid film takes — must be recognized and
  /// divided out. The velocity profile vanishes exactly at the channel
  /// wall (`x == L`), which is also where the zero-flux Neumann condition
  /// sits, so this doubles as a regression test for that degenerate
  /// coefficient: dividing by it must not blow up into `Indeterminate`.
  /// With no closed form to check against, the assertion instead pins down
  /// the two invariants any positive diffusion process with these boundary
  /// values must satisfy: the concentration stays within the range set by
  /// its Dirichlet source (`(0, 1]`), and it's monotonically decreasing
  /// away from that source.
  #[test]
  fn pde_evolution_coefficient_vanishing_at_a_neumann_wall_stays_bounded() {
    let result = interpret(
      "sol = NDSolve[{5 (1 - (x/0.99)^2) D[c[z, x], z] == \
       D[c[z, x], x, x], c[0, x] == 0, c[z, 0] == 1, \
       (D[c[z, x], x] /. x -> 0.99) == 0}, c, {z, 0, 5}, {x, 0, 0.99}]; \
       {c[z, x] /. sol[[1]] /. {z -> 3, x -> 0.2}, \
       c[z, x] /. sol[[1]] /. {z -> 3, x -> 0.9}}",
    )
    .unwrap();
    let vals: Vec<f64> = result
      .trim_start_matches('{')
      .trim_end_matches('}')
      .split(',')
      .map(|s| s.trim().parse().expect("should be a number"))
      .collect();
    let [near, far] = vals[..] else {
      panic!("expected two values, got: {result}");
    };
    assert!(
      (0.0..=1.0).contains(&near) && (0.0..=1.0).contains(&far),
      "Both points should stay within the Dirichlet source's range, got near={near} far={far}"
    );
    assert!(
      near > far,
      "Concentration should decrease with distance from the source: near={near} far={far}"
    );
  }

  /// A coupled reaction pair — `A` decaying into `B` — where the second
  /// unknown's evolution equation references the first unknown's plain
  /// value (not a derivative) for the reaction term. Since `A`'s own
  /// equation doesn't depend on `B`, solving it standalone through the
  /// single-unknown PDE branch and reading it back out of the two-unknown
  /// coupled solve must agree to the integration tolerance (the coupled
  /// solve's adaptive steps also follow `B`): coupling other unknowns in
  /// must never perturb an unknown whose own equation doesn't reference
  /// them.
  #[test]
  fn pde_coupled_system_matches_a_standalone_solve_of_the_uncoupled_unknown() {
    let coupled = interpret(
      "sol = NDSolve[{D[Subscript[c, 1][x, z], z] == \
       D[Subscript[c, 1][x, z], x, x] - 0.5 Subscript[c, 1][x, z], \
       Subscript[c, 1][x, 0] == 0, Subscript[c, 1][0, z] == 1, \
       Subscript[c, 1][1, z] == 0, D[Subscript[c, 2][x, z], z] == \
       D[Subscript[c, 2][x, z], x, x] + 0.5 Subscript[c, 1][x, z], \
       Subscript[c, 2][x, 0] == 0, Subscript[c, 2][0, z] == 0, \
       Subscript[c, 2][1, z] == 0}, {Subscript[c, 1], Subscript[c, 2]}, \
       {x, 0, 1}, {z, 0, 1}]; \
       N[Subscript[c, 1][x, z] /. sol[[1]] /. {x -> 0.5, z -> 0.5}]",
    )
    .unwrap();
    let alone = interpret(
      "sol = NDSolve[{D[u[x, z], z] == D[u[x, z], x, x] - 0.5 u[x, z], \
       u[x, 0] == 0, u[0, z] == 1, u[1, z] == 0}, u, {x, 0, 1}, {z, 0, 1}]; \
       N[u[x, z] /. sol[[1]] /. {x -> 0.5, z -> 0.5}]",
    )
    .unwrap();
    let coupled_val: f64 = coupled.parse().expect("should be a number");
    let alone_val: f64 = alone.parse().expect("should be a number");
    assert!(
      (coupled_val - alone_val).abs() < 1e-6,
      "Coupling in Subscript[c, 2] shouldn't change Subscript[c, 1]'s own \
       solution: coupled={coupled_val}, standalone={alone_val}"
    );
  }

  /// A chained equality `u[0, x] == u[t, 1] == c` — the shorthand a
  /// `NDSolve` demonstration commonly uses to state an initial condition
  /// and a same-valued Dirichlet boundary condition in one equation —
  /// must expand into both conditions rather than leaving the whole
  /// system unrecognized (three equation items don't fit any single
  /// unknown's required four). With a zero-flux wall at the other end,
  /// a uniform initial profile matching the shared boundary value is a
  /// fixed point of the heat equation, so it must stay exactly at that
  /// value everywhere.
  #[test]
  fn pde_chained_equality_states_initial_and_dirichlet_boundary_together() {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t] == D[u[t, x], {x, 2}], \
       u[0, x] == u[t, 1] == 1, \
       (D[u[t, x], x] /. x -> 0) == 0}, u, {t, 0, 1}, {x, 0, 1}]; \
       (u[t, x] /. sol[[1]]) /. {t -> 0.5, x -> 0}",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 1.0).abs() < 1e-6, "Expected 1., got {val}");
  }

  /// A Neumann boundary condition whose flux is a Robin-type formula
  /// referencing the unknown's own plain value at that same boundary
  /// (`u[t, 0]`, not just `t`) — the shape a convective or reaction-rate
  /// boundary condition takes (`flux ∝ u - u_target`). A uniform initial
  /// profile at the Dirichlet value doubles as the Robin condition's own
  /// target, so the flux term vanishes identically and the whole system
  /// is already a steady state: it must stay exactly there.
  #[test]
  fn pde_neumann_flux_references_the_unknowns_own_boundary_value() {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t] == D[u[t, x], {x, 2}], \
       u[0, x] == u[t, 1] == 2, \
       (D[u[t, x], x] /. x -> 0) == 3 (u[t, 0] - 2)}, \
       u, {t, 0, 1}, {x, 0, 1}]; \
       (u[t, x] /. sol[[1]]) /. {t -> 0.6, x -> 0.3}",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 2.0).abs() < 1e-6, "Expected 2., got {val}");
  }

  /// The same Robin-type flux away from its fixed point: with the
  /// boundary relaxing toward a target above its uniform start, the
  /// unknown's value at that wall must climb monotonically toward the
  /// target over time, while staying inside the physical range the
  /// target and the far Dirichlet value bound it to, and a point deep in
  /// the domain — not yet reached by diffusion from the wall — must
  /// still read far closer to its own (lower) initial value.
  #[test]
  fn pde_neumann_flux_drives_the_boundary_toward_its_target_over_time() {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t] == D[u[t, x], {x, 2}], \
       u[0, x] == u[t, 1] == 0, \
       (D[u[t, x], x] /. x -> 0) == 2 (u[t, 0] - 1)}, \
       u, {t, 0, 0.3}, {x, 0, 1}]; \
       N[{u[t, x] /. sol[[1]] /. {t -> 0.1, x -> 0}, \
          u[t, x] /. sol[[1]] /. {t -> 0.3, x -> 0}, \
          u[t, x] /. sol[[1]] /. {t -> 0.3, x -> 0.9}}]",
    )
    .unwrap();
    let vals: Vec<f64> = result
      .trim_start_matches('{')
      .trim_end_matches('}')
      .split(',')
      .map(|s| s.trim().parse().expect("should be a number"))
      .collect();
    let [early_wall, late_wall, late_far] = vals[..] else {
      panic!("expected three values, got: {result}");
    };
    assert!(
      (0.0..=1.0).contains(&early_wall) && (0.0..=1.0).contains(&late_wall),
      "the wall's value must stay within the range set by its target and \
       its own start: early={early_wall}, late={late_wall}"
    );
    assert!(
      late_wall > early_wall,
      "the wall should keep climbing toward its Robin target over time: \
       early={early_wall}, late={late_wall}"
    );
    assert!(
      late_far < early_wall,
      "a point far from the wall shouldn't yet have caught up to where \
       the wall itself was earlier: late_far={late_far}, early_wall={early_wall}"
    );
  }

  /// Two coupled unknowns whose boundary condition at one end isn't
  /// either one's own — it's a shared flux-conservation law spanning
  /// both, `(D[p, x] + D[q, x]) /. x -> 0 == 0` (no net accumulation at
  /// a reacting interface), alongside `p`'s own Robin condition that
  /// consumes `q`'s boundary value. With equal diffusivities and
  /// boundary/initial values for `p` and `q` that sum to the same
  /// constant at every one of the *other* three conditions (the shared
  /// interface's own flux being conserved, not fixed, contributes
  /// nothing extra), `p + q` itself satisfies the heat equation with a
  /// uniform initial profile, a zero-flux wall, and a Dirichlet value
  /// all equal to that constant — so it must stay exactly there
  /// everywhere, for both ends of the domain.
  #[test]
  fn pde_coupled_flux_conservation_boundary_splits_a_conserved_total() {
    let result = interpret(
      "sol = NDSolve[{D[p[t, x], t] == D[p[t, x], {x, 2}], \
       p[0, x] == p[t, 1] == 1, \
       (D[p[t, x], x] /. x -> 0) == 0.5 (p[t, 0] - q[t, 0]), \
       D[q[t, x], t] == D[q[t, x], {x, 2}], \
       q[0, x] == q[t, 1] == 0, \
       ((D[p[t, x], x] + D[q[t, x], x]) /. x -> 0) == 0}, \
       {p, q}, {t, 0, 0.3}, {x, 0, 1}]; \
       N[{p[t, x] /. sol[[1]] /. {t -> 0.3, x -> 0}, \
          q[t, x] /. sol[[1]] /. {t -> 0.3, x -> 0}, \
          p[t, x] /. sol[[1]] /. {t -> 0.3, x -> 0.6}, \
          q[t, x] /. sol[[1]] /. {t -> 0.3, x -> 0.6}}]",
    )
    .unwrap();
    let vals: Vec<f64> = result
      .trim_start_matches('{')
      .trim_end_matches('}')
      .split(',')
      .map(|s| s.trim().parse().expect("should be a number"))
      .collect();
    let [p_wall, q_wall, p_mid, q_mid] = vals[..] else {
      panic!("expected four values, got: {result}");
    };
    assert!(
      (p_wall + q_wall - 1.0).abs() < 1e-6,
      "p + q must stay conserved at the shared wall: p={p_wall}, q={q_wall}"
    );
    assert!(
      (p_mid + q_mid - 1.0).abs() < 1e-6,
      "p + q must stay conserved away from the wall too: p={p_mid}, q={q_mid}"
    );
  }

  /// A laminar tubular reactor: the evolution variable `z` multiplies its
  /// derivative by the velocity profile `1 - r^2` (nearly zero at the
  /// wall), the radial diffusion carries the cylindrical `1/r` term, the
  /// Arrhenius rate couples both unknowns, and `T` has no condition at
  /// `r == 10^-6` (one-sided equation there, with `NDSolveValue::bcart`).
  /// The reference values are wolframscript's (converged with
  /// `"MinPoints" -> 101`: 0.14940 and 0.025090).
  #[test]
  fn pde_laminar_tubular_reactor_matches_wolframscript() {
    let result = interpret_with_stdout(
      "eqns = {(1 - r^2) D[c[z, r], z] == 0.001 D[r D[c[z, r], r], r]/r - \
       2*10^13 Exp[-30.7/(T[z, r] + 1)] c[z, r], (1 - r^2) D[T[z, r], z] == \
       D[r D[T[z, r], r], r]/r + 5*10^12 Exp[-30.7/(T[z, r] + 1)] c[z, r], \
       T[0, r] == 0, c[0, r] == 1., T[z, 0.999] == 0, \
       (D[c[z, r], r] /. r -> 10^-6) == 0, \
       (D[c[z, r], r] /. r -> 0.999) == 0}; \
       {u, v} = NDSolveValue[eqns, {T, c}, {z, 0, 1}, {r, 10^-6, 0.999}]; \
       {Abs[u[0.25, 0.25] - 0.14940] < 10^-3, \
        Abs[v[0.5, 0.9] - 0.025090] < 5 10^-4}",
    )
    .unwrap();
    assert_eq!(result.result, "{True, True}");
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.starts_with("NDSolveValue::bcart:")),
      "{:?}",
      result.warnings
    );
  }

  /// An unknown evolving without any space derivative (`Tx`, a coolant
  /// temperature at every radius) next to diffusing ones, a Robin wall
  /// condition coupling it in, and an unknown the equations never mention
  /// (`cc`), which comes back as itself. Reference: wolframscript with
  /// `"MinPoints" -> 51` gives `T[0.405, 0.015] == 385.463`.
  #[test]
  fn pde_reactor_with_coolant_ode_and_unused_unknown() {
    let result = interpret(
      "eqns = {50 (1 - 100 r^2) D[ca[z, r], z] == \
       D[r D[ca[z, r], r], r]/(10^9 r) - 2500 Exp[-721.674/T[z, r]] ca[z, r], \
       50 (1 - 100 r^2) D[cb[z, r], z] == D[r D[cb[z, r], r], r]/(10^9 r) + \
       2500 Exp[-721.674/T[z, r]] ca[z, r] - 2500 Exp[-1202.79/T[z, r]] cb[z, r], \
       3.75 (1 - 100 r^2) D[T[z, r], z] == 0.1 D[r D[T[z, r], r], r]/r + \
       25000 Exp[-721.674/T[z, r]] ca[z, r] + 25000 Exp[-1202.79/T[z, r]] cb[z, r], \
       D[Tx[z, r], z] == -5 (Tx[z, r] - T[z, r]), T[0, r] == 350., \
       Tx[0, r] == 350., ca[0, r] == 1, cb[0, r] == 0., \
       (D[ca[z, r], r] /. r -> 10^-6) == 0, (D[ca[z, r], r] /. r -> 0.1) == 0, \
       (D[cb[z, r], r] /. r -> 10^-6) == 0, (D[cb[z, r], r] /. r -> 0.1) == 0, \
       (D[T[z, r], r] /. r -> 10^-6) == 0, \
       0.1 (D[T[z, r], r] /. r -> 0.1) == -5 (T[z, 0.1] - Tx[z, 0.1])}; \
       {tr, tx, a, b, cc0} = NDSolveValue[eqns, {T, Tx, ca, cb, cc}, {z, 0, 1}, \
       {r, 10^-6, 0.1}]; {Abs[tr[0.405, 0.015] - 385.463] < 0.05, cc0}",
    )
    .unwrap();
    assert_eq!(result, "{True, cc}");
  }

  /// Coupled time derivatives (`T_t - 1.44 U_t` in one equation) with
  /// `NeumannValue` flux conditions at both ends, the one of the second
  /// equation involving both unknowns' radial derivatives. Reference
  /// values from wolframscript's finite element solution:
  /// `T[0.5, 10] == 24.3738`, `U[0.9, 100] == 23.9427`.
  #[test]
  fn pde_coupled_time_derivatives_with_neumann_values() {
    let result = interpret(
      "{temp, mass} = NDSolveValue[{D[T[r, t], t] - \
       0.005 D[r D[T[r, t], r], r]/r - 1.44 D[U[r, t], t] == \
       NeumannValue[0, r == 10^-6] + NeumannValue[-34.6154 (T[r, t] - 110) - \
       0.00323077 (U[r, t] - 8), r == 1], T[r, 0] == 10, D[U[r, t], t] - \
       0.0005 D[r D[U[r, t], r], r]/r - 5.94595*^-9 D[r D[T[r, t], r], r]/r == \
       NeumannValue[0, r == 10^-6] + NeumannValue[-2 (-34.6154 (T[r, t] - 110) - \
       0.00323077 (U[r, t] - 8)) - 113.636 (U[r, t] - 8), r == 1], \
       U[r, 0] == 86}, {T, U}, {r, 10^-6, 1}, {t, 0, 1000}]; \
       {Abs[temp[0.5, 10] - 24.3738] < 0.01, Abs[mass[0.9, 100] - 23.9427] < 0.01}",
    )
    .unwrap();
    assert_eq!(result, "{True, True}");
  }

  /// The Kuramoto–Sivashinsky equation: fourth order in space, nonlinear,
  /// on a periodic domain (`u[t, -25] == u[t, 25]`). wolframscript gives
  /// `u[1, 0] == 1.71008` and `u[5, -3] == -6.94246`.
  #[test]
  fn pde_kuramoto_sivashinsky_periodic_fourth_order() {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t] + D[u[t, x], {x, 4}] + \
       2.5 D[u[t, x], {x, 2}] + u[t, x] D[u[t, x], x] == 0, \
       u[0, x] == Exp[-(x - 1)^2] + Exp[-(x + 1)^2], u[t, -25] == u[t, 25]}, \
       u, {t, 0, 5}, {x, -25, 25}]; f = u /. sol[[1]]; \
       {Abs[f[1, 0] - 1.71008] < 0.005, Abs[f[5, -3] + 6.94246] < 0.01, \
        f[2, -25] == f[2, 25]}",
    )
    .unwrap();
    assert_eq!(result, "{True, True, True}");
  }

  /// `DirichletCondition`s added into the equation itself (the finite
  /// element shorthand next to `NeumannValue` terms) are conditions of
  /// their own: the heat equation with zero ends decays as
  /// `Exp[-Pi^2 t] Sin[Pi x]`.
  #[test]
  fn pde_summed_dirichlet_conditions_are_split_out() {
    let result = interpret(
      "u = NDSolveValue[{D[w[t, x], t] == D[w[t, x], x, x] + \
       DirichletCondition[w[t, x] == 0, x == 0] + \
       DirichletCondition[w[t, x] == 0, x == 1], w[0, x] == Sin[Pi x]}, \
       w, {t, 0, 0.1}, {x, 0, 1}]; \
       Round[{u[0.1, 0.5], u[0.1, 0.25]}, 10^-3] == \
       Round[Exp[-Pi^2 0.1] {1, Sin[Pi/4]}, 10^-3]",
    )
    .unwrap();
    assert_eq!(result, "True");
  }

  /// A `DirichletCondition` on the start of the evolution variable is the
  /// initial condition, and the solution takes its arguments in the order
  /// of the unknown's own calls (`w[t, x]`), not with the `NeumannValue`
  /// variable first.
  #[test]
  fn pde_dirichlet_condition_at_start_is_initial_condition() {
    let result = interpret(
      "u = NDSolveValue[{D[w[t, x], t] == D[w[t, x], x, x] + \
       NeumannValue[0, x == 0] + NeumannValue[0, x == 1] + \
       DirichletCondition[w[t, x] == Cos[Pi x], t == 0]}, w, {t, 0, 0.1}, \
       {x, 0, 1}]; {u[\"Domain\"], Round[u[0.1, 0.25], 10^-3] == \
       Round[Exp[-Pi^2 0.1] Cos[Pi/4], 10^-3]}",
    )
    .unwrap();
    assert_eq!(result, "{{{0., 0.1}, {0., 1.}}, True}");
  }

  /// A radial Laplacian `(1/r) D[r D[w, r], r]` on a grid through `r == 0`:
  /// the removable singularity takes its limit `2 w_rr` there, so the
  /// Bessel mode `BesselJ[0, j r]` decays as `Exp[-j^2 t]`.
  #[test]
  fn pde_radial_laplacian_through_axis() {
    let result = interpret(
      "j = N[BesselJZero[0, 1]]; u = NDSolveValue[{D[w[t, r], t] == \
       1/r D[r D[w[t, r], r], r], w[0, r] == BesselJ[0, j r], \
       w[t, -1] == 0, w[t, 1] == 0}, w, {t, 0, 0.1}, {r, -1, 1}]; \
       Round[{u[0.1, 0], u[0.1, 0.5]}, 10^-3] == \
       Round[Exp[-j^2 0.1] {1, BesselJ[0, j/2]}, 10^-3]",
    )
    .unwrap();
    assert_eq!(result, "True");
  }

  /// In a finite element problem (here written with `DirichletCondition`)
  /// a piecewise diffusion coefficient reads as `D[c D[w, x], x]` (`D` of
  /// a piecewise constant vanishing): the flux stays continuous across the
  /// jump, so the steady profile between `w == 0` and `w == 1` bends at
  /// `x == 1/2` to `w == 9/10` there for `c` jumping from 1 to 9.
  #[test]
  fn pde_piecewise_coefficient_keeps_flux_continuous() {
    let result = interpret(
      "u = NDSolveValue[{D[w[t, x], t] == If[x <= 0.5, 1, 9] \
       D[w[t, x], x, x], w[0, x] == x, \
       DirichletCondition[w[t, x] == 0, x == 0], \
       DirichletCondition[w[t, x] == 1, x == 1]}, w, \
       {t, 0, 5}, {x, 0, 1}]; Round[{u[5, 0.25], u[5, 0.5], u[5, 0.75]}, \
       10^-3]",
    )
    .unwrap();
    assert_eq!(result, "{9/20, 9/10, 19/20}");
  }

  /// The method of lines takes `c u_xx` as it is written: the steady
  /// state has `u_xx == 0` on both sides of the jump, a straight line.
  #[test]
  fn pde_piecewise_coefficient_in_method_of_lines() {
    let result = interpret(
      "u = NDSolveValue[{D[w[t, x], t] == If[x <= 0.5, 1, 9] \
       D[w[t, x], x, x], w[0, x] == x, w[t, 0] == 0, w[t, 1] == 1}, w, \
       {t, 0, 5}, {x, 0, 1}]; Round[{u[5, 0.25], u[5, 0.5], u[5, 0.75]}, \
       10^-3]",
    )
    .unwrap();
    assert_eq!(result, "{1/4, 1/2, 3/4}");
  }

  /// A counter-current pair: `p` carried from `x == 0`, `q` from `x == 1`
  /// (conditions at both ends of the first variable), so no variable is an
  /// evolution variable and the system is solved as a stationary problem.
  /// `p - q` is constant along `x`, which gives the exact solution
  /// `p == 1 - x/2`, `q == 1/2 - x/2`.
  #[test]
  fn pde_stationary_countercurrent_pair_matches_exact_solution() {
    let result = interpret(
      "{a, b} = NDSolveValue[{D[p[x, y], x] - 0.01 D[p[x, y], y, y] == \
       -(p[x, y] - q[x, y]) + NeumannValue[0, y == 0] + \
       NeumannValue[0, y == 1], p[0, y] == 1, \
       -D[q[x, y], x] == p[x, y] - q[x, y], q[1, y] == 0}, {p, q}, \
       {x, 0, 1}, {y, 0, 1}]; \
       Round[{a[0.5, 0.3], b[0.5, 0.3], a[1, 0.9], b[0, 0.1]}, 10^-6]",
    )
    .unwrap();
    assert_eq!(result, "{3/4, 1/4, 1/2, 1/2}");
  }

  /// An elliptic system (second derivatives in both variables) with
  /// `NeumannValue` Robin coupling on two edges, a zero flux on a third,
  /// and Dirichlet inlets (the ParallelPlateHeatExchanger Demonstration).
  /// wolframscript's finite element solution gives `Tc[0.5, 0.] ==
  /// 315.218` and `Th[0.1, 0.03] == 343.056`.
  #[test]
  fn pde_stationary_elliptic_heat_exchanger_matches_wolframscript() {
    let result = interpret(
      "{tc, th} = NDSolveValue[{(1/3) (1 - 625 y^2) D[Tc[x, y], x] == \
       0.0015 (D[Tc[x, y], x, x] + D[Tc[x, y], y, y]) + \
       NeumannValue[-0.012 (Tc[x, y] - Th[x, y]), y == -0.04] + \
       NeumannValue[-0.012 (Tc[x, y] - Th[x, y]), y == 0.04] + \
       NeumannValue[0, x == 1], Tc[0, y] == 300., \
       (1/3) (1 - 625 y^2) D[Th[x, y], x] == \
       0.0015 (D[Th[x, y], x, x] + D[Th[x, y], y, y]) + \
       NeumannValue[0.012 (Tc[x, y] - Th[x, y]), y == -0.04] + \
       NeumannValue[0.012 (Tc[x, y] - Th[x, y]), y == 0.04] + \
       NeumannValue[0, x == 0], Th[0, y] == 350.}, {Tc, Th}, {x, 0, 1}, \
       {y, -0.04, 0.04}]; \
       {Abs[tc[0.5, 0.] - 315.218] < 0.1, Abs[th[0.1, 0.03] - 343.056] < 0.1}",
    )
    .unwrap();
    assert_eq!(result, "{True, True}");
  }

  /// `DensityPlot` of a PDE solution samples a large grid
  /// `InterpolatingFunction` thousands of times; written as the
  /// one-element list `u[t, x] /. sol` leaves, it must still go through
  /// the compiled sampler instead of rebuilding the whole data array for
  /// every sample (which took about a minute for this grid).
  #[test]
  fn density_plot_of_a_large_grid_interpolation_is_fast() {
    let start = std::time::Instant::now();
    let result = interpret(
      "f = ListInterpolation[Table[Sin[i j/5000.], {i, 300}, {j, 300}]]; \
       Head[DensityPlot[{Abs[f[x, y]]}, {x, 1, 300}, {y, 1, 300}]]",
    )
    .unwrap();
    assert_eq!(result, "Graphics");
    assert!(start.elapsed().as_secs() < 20, "took {:?}", start.elapsed());
  }

  /// `NDSolve[eqns, u, {t, …}, {x, …}]` where the evolution equation is
  /// *second*-order in time, `Derivative[2, 0][u][t, x] == rhs` — a
  /// hyperbolic (wave-type) PDE — needs an extra initial condition (the
  /// initial velocity `Derivative[1, 0][u][t0, x] == g[x]`, alongside the
  /// ordinary initial value) and is solved by reducing to the first-order
  /// system `D[u, t] == v`, `D[v, t] == w` (see
  /// `ndsolve_pde_hyperbolic`/`try_solve_hyperbolic_pde` in
  /// `ode_ast.rs`). `Sin[Pi x] Cos[Pi t]` is the textbook standing-wave
  /// solution of `u_tt == u_xx` with `u(0, x) = Sin[Pi x]`, zero initial
  /// velocity, and Dirichlet zero at both ends — a check independent of
  /// the solver's own discretization.
  #[test]
  fn pde_hyperbolic_wave_equation_matches_dalembert_standing_wave() {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t, t] == D[u[t, x], {x, 2}], \
       u[0, x] == Sin[Pi x], Derivative[1, 0][u][0, x] == 0, \
       u[t, 0] == 0, u[t, 1] == 0}, u, {t, 0, 1}, {x, 0, 1}]; \
       (u[t, x] /. sol[[1]]) /. {t -> 0.3, x -> 0.5}",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected =
      (std::f64::consts::PI / 2.0).sin() * (0.3 * std::f64::consts::PI).cos();
    assert!(
      (val - expected).abs() < 3e-3,
      "Expected about {expected}, got {val}"
    );
  }

  /// The same standing wave, but with insulated (Neumann zero) ends
  /// instead of Dirichlet: `Cos[Pi x] Cos[Pi t]` satisfies `u_tt == u_xx`
  /// with `D[u, x] == 0` at both `x == 0` and `x == 1` (its space
  /// derivative is `-Pi Sin[Pi x]`, zero at both integer multiples of
  /// `1`), exercising the ghost-point boundary handling
  /// `try_solve_hyperbolic_pde` shares with the parabolic branch.
  #[test]
  fn pde_hyperbolic_wave_equation_with_neumann_boundaries_matches_standing_wave()
   {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t, t] == D[u[t, x], {x, 2}], \
       u[0, x] == Cos[Pi x], Derivative[1, 0][u][0, x] == 0, \
       Derivative[0, 1][u][t, 0] == 0, Derivative[0, 1][u][t, 1] == 0}, \
       u, {t, 0, 1}, {x, 0, 1}]; \
       (u[t, x] /. sol[[1]]) /. {t -> 0.3, x -> 0.7}",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected =
      (0.7 * std::f64::consts::PI).cos() * (0.3 * std::f64::consts::PI).cos();
    assert!(
      (val - expected).abs() < 3e-3,
      "Expected about {expected}, got {val}"
    );
  }

  /// A periodic domain — `u[t, x_min] == u[t, x_max]`, tying both ends
  /// together in a single equation instead of fixing each one separately
  /// — used to make `NDSolve` silently return unevaluated with no error
  /// message. The boundary-matching loop tried this equation as an
  /// ordinary one-sided condition first: `u[t, x_min] == u[t, x_max]`
  /// reads as "`u` equals the *unevaluated call* `u[t, x_max]`" at
  /// `x_min`, which satisfies `try_pde_boundary_condition`'s shape and
  /// gets consumed as a bogus Dirichlet condition, leaving the other end
  /// unmatched and the whole equation list one boundary equation short.
  /// `Cos[2 Pi x] Cos[2 Pi t]` is the standing-wave solution of `u_tt ==
  /// u_xx` with `u(0, x) = Cos[2 Pi x]`, zero initial velocity, and a
  /// domain exactly one period wide (`x` in `{0, 1}`), so the periodic
  /// condition holds identically without narrowing which solution comes
  /// out — a check independent of the solver's own discretization.
  #[test]
  fn pde_hyperbolic_wave_equation_with_periodic_boundary_matches_standing_wave()
  {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t, t] == D[u[t, x], {x, 2}], \
       u[0, x] == Cos[2 Pi x], Derivative[1, 0][u][0, x] == 0, \
       u[t, 0] == u[t, 1]}, u, {t, 0, 1}, {x, 0, 1}]; \
       (u[t, x] /. sol[[1]]) /. {t -> 0.3, x -> 0.7}",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let expected = (2.0 * std::f64::consts::PI * 0.7).cos()
      * (2.0 * std::f64::consts::PI * 0.3).cos();
    assert!(
      (val - expected).abs() < 3e-3,
      "Expected about {expected}, got {val}"
    );
  }

  /// A nonlinear right-hand side combined with a periodic boundary — the
  /// general shape (a nonlinear Klein-Gordon-type PDE) a randomly-sampled
  /// Wolfram Demonstrations Project notebook ("Nonlinear Wave Equations")
  /// uses, independently reproduced here with a different domain, initial
  /// condition and nonlinearity (a cubic restoring term, rather than the
  /// Demonstration's own choice) and, unlike the linear case above,
  /// exercising `Method -> {"MethodOfLines", …}` explicitly the way a
  /// Demonstration's own `Manipulate` body does. No closed form exists
  /// for a nonlinear PDE, so this checks the invariants the
  /// periodic-boundary fix must preserve instead of an exact value: the
  /// solve actually succeeds (rather than `NDSolve` returning
  /// unevaluated), the two ends of the domain stay tied together, and the
  /// solution stays finite and — mirroring the equation's own symmetry
  /// under `x -> -x` — symmetric.
  #[test]
  fn pde_hyperbolic_nonlinear_wave_equation_with_periodic_boundary_stays_finite_and_symmetric()
   {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t, t] == \
       D[u[t, x], {x, 2}] - u[t, x] + u[t, x]^3/6, \
       u[0, x] == Cos[Pi x], Derivative[1, 0][u][0, x] == 0, \
       u[t, -1] == u[t, 1]}, u, {t, 0, 1}, {x, -1, 1}, \
       Method -> {\"MethodOfLines\", \
       \"SpatialDiscretization\" -> {\"TensorProductGrid\", \
       \"DifferenceOrder\" -> \"Pseudospectral\", \"MinStepSize\" -> 0.2}}]; \
       uf = u /. sol[[1]]; \
       N[{Abs[uf[0.6, -1] - uf[0.6, 1]], Abs[uf[0.6, 0.4] - uf[0.6, -0.4]], \
          Boole[NumberQ[uf[0.6, 0.2]]]}]",
    )
    .unwrap();
    let vals: Vec<f64> = result
      .trim_start_matches('{')
      .trim_end_matches('}')
      .split(',')
      .map(|s| {
        s.trim()
          .replace("*^", "e")
          .parse()
          .expect("should be a number")
      })
      .collect();
    let [periodicity_gap, symmetry_gap, is_number] = vals[..] else {
      panic!("expected three values, got: {result}");
    };
    assert_eq!(
      is_number, 1.0,
      "u[0.6, 0.2] must evaluate to a plain number"
    );
    assert!(
      periodicity_gap < 1e-6,
      "the two ends of a periodic domain must stay tied together: \
       gap={periodicity_gap}"
    );
    assert!(
      symmetry_gap < 1e-2,
      "an equation and initial data symmetric under x -> -x must keep a \
       symmetric solution: gap={symmetry_gap}"
    );
  }

  /// The right-hand side may itself carry the acceleration field's own
  /// space derivatives — `Derivative[2, 0][u]`'s second `x`-derivative,
  /// via the mixed term `D[u[t, x], {x, 2}, t, t]` — the shape a
  /// second-order-in-time PDE with mixed space/time derivatives on the
  /// right takes (e.g. a Wolfram Demonstration modeling a physical medium
  /// whose restoring force has both an elastic and a "regularizing"
  /// term). `try_solve_hyperbolic_pde` eliminates the implicit
  /// acceleration field via a tridiagonal solve each step rather than
  /// evaluating an explicit formula. For
  /// `u_tt == u_xx + c u_xxtt` on `[0, 1]` with Dirichlet zero ends,
  /// `Sin[Pi x] Cos[omega t]` (`omega = Pi / Sqrt[1 + c Pi^2]`) is an
  /// exact separated solution — substituting it turns the PDE into the
  /// ODE `omega^2 = Pi^2 / (1 + c Pi^2)` for `omega`, independent of the
  /// solver's own discretization.
  #[test]
  fn pde_hyperbolic_implicit_acceleration_term_matches_regularized_wave_solution()
   {
    let result = interpret(
      "sol = NDSolve[{D[u[t, x], t, t] == \
       D[u[t, x], {x, 2}] + (1/10) D[u[t, x], {x, 2}, t, t], \
       u[0, x] == Sin[Pi x], Derivative[1, 0][u][0, x] == 0, \
       u[t, 0] == 0, u[t, 1] == 0}, u, {t, 0, 1}, {x, 0, 1}]; \
       (u[t, x] /. sol[[1]]) /. {t -> 0.4, x -> 0.5}",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    let omega =
      std::f64::consts::PI / (1.0 + 0.1 * std::f64::consts::PI.powi(2)).sqrt();
    let expected = (std::f64::consts::PI / 2.0).sin() * (omega * 0.4).cos();
    assert!(
      (val - expected).abs() < 3e-3,
      "Expected about {expected}, got {val}"
    );
  }

  #[test]
  fn pde_hyperbolic_returns_named_interpolating_function() {
    let result = interpret(
      "NDSolve[{D[u[t, x], t, t] == D[u[t, x], {x, 2}], \
       u[0, x] == Sin[Pi x], Derivative[1, 0][u][0, x] == 0, \
       u[t, 0] == 0, u[t, 1] == 0}, u, {t, 0, 1}, {x, 0, 1}]",
    )
    .unwrap();
    assert!(
      result.starts_with("{{u -> InterpolatingFunction[")
        && result.contains("{1, 1}"),
      "Got: {result}"
    );
  }

  /// A second-order-in-time evolution equation without its extra initial
  /// *velocity* condition is only four equations, the parabolic branch's
  /// own exact count — but that branch's `Derivative[1, 0]` evolution
  /// matcher doesn't match a bare `Derivative[2, 0]` term, so neither
  /// branch recognizes the shape and the call is left unevaluated rather
  /// than panicking or guessing a velocity.
  #[test]
  fn pde_hyperbolic_missing_velocity_initial_condition_stays_unevaluated() {
    let result = interpret(
      "NDSolve[{D[u[t, x], t, t] == D[u[t, x], {x, 2}], \
       u[0, x] == Sin[Pi x], u[t, 0] == 0, u[t, 1] == 0}, \
       u, {t, 0, 1}, {x, 0, 1}]",
    )
    .unwrap();
    assert!(
      result.starts_with("NDSolve["),
      "Expected an unevaluated NDSolve, got: {result}"
    );
  }

  /// The acceleration field must appear *linearly* on the right-hand
  /// side — `try_solve_hyperbolic_pde` extracts its coefficients by
  /// symbolically differentiating the (placeholder-substituted) right
  /// side and rejects the match unless the result has lost every trace of
  /// the placeholder differentiated against. Squaring
  /// `Derivative[2, 0][u]` breaks that, so the call stays unevaluated
  /// instead of silently solving the wrong (linearized) equation.
  #[test]
  fn pde_hyperbolic_nonlinear_in_acceleration_stays_unevaluated() {
    let result = interpret(
      "NDSolve[{D[u[t, x], t, t] == D[u[t, x], t, t]^2 + D[u[t, x], {x, 2}], \
       u[0, x] == Sin[Pi x], Derivative[1, 0][u][0, x] == 0, \
       u[t, 0] == 0, u[t, 1] == 0}, u, {t, 0, 1}, {x, 0, 1}]",
    )
    .unwrap();
    assert!(
      result.starts_with("NDSolve["),
      "Expected an unevaluated NDSolve, got: {result}"
    );
  }

  /// The solution takes its arguments in the order of the unknown's own
  /// calls, whatever order the domains are declared in: `c[x, t]` solved
  /// over `{t, …}, {x, …}` is still evaluated as `c[x0, t0]`.
  #[test]
  fn ndsolve_pde_solution_follows_the_unknowns_argument_order() {
    for doms in ["{t, 0, 2}, {x, 0, 1}", "{x, 0, 1}, {t, 0, 2}"] {
      let code = format!(
        "sol = NDSolveValue[{{D[c[x, t], t] == D[c[x, t], x, x], \
         c[x, 0] == Sin[Pi x], c[0, t] == 0, c[1, t] == 0}}, c, {doms}]; \
         {{sol[\"Domain\"], Round[1000 sol[0.5, 0.1]], \
         Round[1000 Exp[-Pi^2 0.1]]}}"
      );
      assert_eq!(
        interpret(&code).unwrap(),
        "{{{0., 1.}, {0., 2.}}, 373, 373}",
        "{doms}"
      );
    }
  }

  /// A second variable that is never differentiated is a parameter: an
  /// ODE for each of its values, which may enter the equation and the
  /// initial condition. The solution is a function of both variables.
  #[test]
  fn ndsolve_ode_family_over_a_parameter() {
    assert_eq!(
      interpret(
        "f = NDSolveValue[{D[u[t, a], t] == -a u[t, a], u[0, a] == 1 + a}, \
         u, {t, 0, 2}, {a, 0, 3}]; \
         {Head[f], f[\"Domain\"], Last[Dimensions[f[\"ValuesOnGrid\"]]], \
         Abs[f[1.5, 2.] - 3 Exp[-3.]] < 10^-6, \
         Abs[f[0.7, 0.33] - 1.33 Exp[-0.231]] < 10^-6}"
      )
      .unwrap(),
      "{InterpolatingFunction, {{0., 2.}, {0., 3.}}, 51, True, True}"
    );
  }

  /// The parameter may be the unknown's first argument, and the domains
  /// may come in either order.
  #[test]
  fn ndsolve_ode_family_follows_the_unknowns_argument_order() {
    for doms in ["{a, 0, 3}, {t, 0, 2}", "{t, 0, 2}, {a, 0, 3}"] {
      let code = format!(
        "g = NDSolveValue[{{D[u[a, t], t] == -a u[a, t], \
         u[a, 0] == 1 + a}}, u, {doms}]; \
         {{g[\"Domain\"], Abs[g[2., 1.5] - 3 Exp[-3.]] < 10^-6}}"
      );
      assert_eq!(
        interpret(&code).unwrap(),
        "{{{0., 3.}, {0., 2.}}, True}",
        "{doms}"
      );
    }
  }

  /// Higher time derivatives with an initial velocity, and coupled
  /// unknowns, are families too.
  #[test]
  fn ndsolve_ode_family_second_order_and_coupled() {
    assert_eq!(
      interpret(
        "sol = NDSolve[{D[x[t, k], t, t] == -k^2 x[t, k], x[0, k] == 1, \
         Derivative[1, 0][x][0, k] == 0}, x, {t, 0, 3}, {k, 1, 2}]; \
         Abs[(x[2., 1.5] /. sol[[1]]) - Cos[3.]] < 10^-6"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "sol = NDSolve[{D[x[t, k], t] == y[t, k], \
         D[y[t, k], t] == -k^2 x[t, k], x[0, k] == 1, y[0, k] == 0}, \
         {x, y}, {t, 0, 3}, {k, 1, 2}]; \
         Max[Abs[({x[2., 1.5], y[2., 1.5]} /. sol[[1]]) - \
         {Cos[3.], -1.5 Sin[3.]}]] < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  /// The parameter grid resolves a steep initial profile and honors
  /// `"MinPoints"`.
  #[test]
  fn ndsolve_ode_family_parameter_grid() {
    assert_eq!(
      interpret(
        "h = NDSolveValue[{D[u[t, a], t] == -u[t, a], \
         u[0, a] == Exp[-200 (a - 1)^2]}, u, {t, 0, 1}, {a, 0, 2}]; \
         {Last[Dimensions[h[\"ValuesOnGrid\"]]], \
         Abs[h[1., 1.03] - Exp[-1. - 200 0.03^2]] < 10^-4}"
      )
      .unwrap(),
      "{401, True}"
    );
    assert_eq!(
      interpret(
        "h = NDSolveValue[{D[u[t, a], t] == -a u[t, a], u[0, a] == 1}, \
         u, {t, 0, 1}, {a, 0, 2}, \"MinPoints\" -> 101]; \
         Last[Dimensions[h[\"ValuesOnGrid\"]]]"
      )
      .unwrap(),
      "101"
    );
  }

  /// Partial derivatives of a grid solution are read off the same local
  /// stencil as its values (they used to convert the whole grid on every
  /// call), in either variable and at the domain's ends.
  #[test]
  fn ndsolve_ode_family_partial_derivatives() {
    assert_eq!(
      interpret(
        "f = NDSolveValue[{D[u[t, a], t] == -a u[t, a], u[0, a] == 1 + a}, \
         u, {t, 0, 2}, {a, 0, 3}]; \
         {Abs[Derivative[1, 0][f][1.5, 2.] + 6 Exp[-3.]] < 10^-5, \
         Abs[Derivative[0, 1][f][1.5, 2.] + 3.5 Exp[-3.]] < 10^-5, \
         Abs[Derivative[1, 0][f][0., 3.] + 12.] < 10^-2, \
         Abs[Derivative[1, 0][f][2., 0.] - 0.] < 10^-4}"
      )
      .unwrap(),
      "{True, True, True, True}"
    );
  }

  /// The same holds with `NeumannValue` boundary terms on the variable
  /// that is not the unknown's first argument (`c[x, r]` with the flux on
  /// `r`): no extrapolation, and values at the inflow `x = 0` are the
  /// initial ones.
  #[test]
  fn ndsolve_neumann_value_solution_follows_the_unknowns_argument_order() {
    let result = interpret(
      "sol = NDSolveValue[{D[c[x, r], x] - D[c[x, r], r, r] == \
       NeumannValue[-c[x, r], r == 0] + NeumannValue[-c[x, r], r == 1], \
       c[0, r] == 1}, c, {x, 0, 1}, {r, 0, 1}]; \
       {sol[\"Domain\"], Round[100 sol[0, 0.5]], \
       0 < sol[1, 0.5] < sol[0.5, 0.5] < 1}",
    )
    .unwrap();
    assert_eq!(result, "{{{0., 1.}, {0., 1.}}, 100, True}");
  }

  /// A radial operator written on a symmetric domain with a regularized
  /// pole, `1/(r + eps) D[r D[c, r], r]`, puts a grid point right on the
  /// near-singularity. The coefficients there are averaged over the
  /// point's cell (as a finite element quadrature would), so the solution
  /// stays bounded by its inflow value and decays along the flow, instead
  /// of blowing up at the center line.
  #[test]
  fn ndsolve_regularized_radial_pole_on_a_grid_point() {
    let result = interpret(
      "R = 1/80; sol = NDSolveValue[{2 (1 - (r/R)^2) D[c[x, r], x] - \
       5*10^-6/(r + 10^-6) D[r D[c[x, r], r], r] == \
       NeumannValue[-c[x, r]/100, r == -R] + \
       NeumannValue[-c[x, r]/100, r == R], c[0, r] == 1}, c, \
       {x, 0, 25}, {r, -R, R}]; \
       v = Table[sol[x, r], {x, {1, 5, 25}}, {r, {-R/2, 0, R/2}}]; \
       {Max[v] <= 1, v[[1, 2]] > v[[2, 2]] > v[[3, 2]] > 0, \
       Abs[v[[3, 1]] - v[[3, 3]]] < 10^-3}",
    )
    .unwrap();
    assert_eq!(result, "{True, True, True}");
  }

  /// The same near-singular radial operator in a countercurrent system
  /// (the second unknown carries its condition at the far end, making it a
  /// stationary problem over both variables) stays bounded too.
  #[test]
  fn ndsolve_stationary_regularized_radial_pole_on_a_grid_point() {
    let result = interpret(
      "R = 1/80; {b, d} = NDSolveValue[{2 (1 - (r/R)^2) D[cb[x, r], x] - \
       5*10^-6/(r + 10^-6) D[r D[cb[x, r], r], r] == \
       NeumannValue[-(cb[x, r] - cd[x, r])/100, r == -R] + \
       NeumannValue[-(cb[x, r] - cd[x, r])/100, r == R], cb[0, r] == 1, \
       -D[cd[x, r], x] == (cb[x, r] - cd[x, r])/10, cd[25, r] == 0}, \
       {cb, cd}, {x, 0, 25}, {r, -R, R}]; \
       v = Table[b[x, r], {x, {1, 5, 25}}, {r, {-R/2, 0, R/2}}]; \
       {Max[v] <= 1, v[[1, 2]] > v[[2, 2]] > v[[3, 2]] > 0, \
       0 < d[0, 0] < 1}",
    )
    .unwrap();
    assert_eq!(result, "{True, True, True}");
  }

  /// Two space variables and time: the separable mode
  /// `Sin[Pi x] Sin[Pi y]` of the heat equation on the unit square with
  /// zero Dirichlet edges decays as `Exp[-2 Pi^2 t]`.
  #[test]
  fn pde_2d_dirichlet_mode_decays_exactly() {
    let result = interpret(
      "u = NDSolveValue[{D[w[x, y, t], t] == D[w[x, y, t], x, x] + \
       D[w[x, y, t], y, y], w[x, y, 0] == Sin[Pi x] Sin[Pi y], \
       DirichletCondition[w[x, y, t] == 0, \
       x == 0 || x == 1 || y == 0 || y == 1]}, w, {x, 0, 1}, {y, 0, 1}, \
       {t, 0, 0.2}]; {Head[u], Round[1000 u[0.5, 0.5, 0.1]], \
       Round[1000 Exp[-2 Pi^2 0.1]], Round[10^4 u[0.25, 0.5, 0.2]], \
       Round[10^4 Exp[-2 Pi^2 0.2] Sin[Pi/4]]}",
    )
    .unwrap();
    assert_eq!(result, "{InterpolatingFunction, 139, 139, 137, 136}");
  }

  /// Dirichlet edges may be written as plain equations, the unknown may
  /// take time in any argument slot and the domains may be listed in any
  /// order: the solution takes its arguments in the unknown's own order.
  #[test]
  fn pde_2d_argument_order_and_plain_boundary_equations() {
    let result = interpret(
      "u = NDSolveValue[{D[w[t, x, y], t] == D[w[t, x, y], x, x] + \
       D[w[t, x, y], y, y], w[0, x, y] == Sin[Pi x] Sin[Pi y], \
       w[t, 0, y] == 0, w[t, 1, y] == 0, w[t, x, 0] == 0, \
       w[t, x, 1] == 0}, w, {x, 0, 1}, {t, 0, 0.2}, {y, 0, 1}]; \
       {u[\"Domain\"], Round[1000 u[0.1, 0.5, 0.5]]}",
    )
    .unwrap();
    assert_eq!(result, "{{{0., 0.2}, {0., 1.}, {0., 1.}}, 139}");
  }

  /// In finite element notation (a `NeumannValue` term) an edge without a
  /// condition keeps the zero natural flux: the total heat stays what it
  /// was.
  #[test]
  fn pde_2d_insulated_rectangle_conserves_heat() {
    let result = interpret(
      "u = NDSolveValue[{D[w[x, y, t], t] == 2 D[w[x, y, t], x, x] + \
       D[w[x, y, t], y, y] + NeumannValue[0, x == 0], \
       w[x, y, 0] == x^2 + y}, w, {x, 0, 1}, \
       {y, 0, 2}, {t, 0, 1}]; {Round[u[0, 1, 0], 10^-6], \
       Round[1000 NIntegrate[u[x, y, 1], {x, 0, 1}, {y, 0, 2}]]}",
    )
    .unwrap();
    assert_eq!(result, "{1, 2667}");
  }

  /// Without any condition and without finite element notation the method
  /// of lines extrapolates beyond the edges, so the quadratic solution
  /// `x^2 + y + 4 t` comes out exactly, with a warning per direction.
  #[test]
  fn pde_2d_without_conditions_extrapolates() {
    let r = woxi::interpret_with_stdout(
      "u = NDSolveValue[{D[w[x, y, t], t] == 2 D[w[x, y, t], x, x] + \
       D[w[x, y, t], y, y], w[x, y, 0] == x^2 + y}, w, {x, 0, 1}, \
       {y, 0, 2}, {t, 0, 1}]; {u[0, 1, 0], \
       Round[1000 NIntegrate[u[x, y, 1], {x, 0, 1}, {y, 0, 2}]]}",
    )
    .unwrap();
    assert_eq!(r.result, "{1., 10667}");
    assert_eq!(
      r.warnings,
      ["x", "y"]
        .iter()
        .map(|v| format!(
          "NDSolveValue::bcart: Warning: an insufficient number of boundary \
           conditions have been specified for the direction of independent \
           variable {v}. Artificial boundary effects may be present in the \
           solution."
        ))
        .collect::<Vec<_>>()
    );
  }

  /// `NeumannValue[g, y == 0]` is an inflow `g` per unit length of that
  /// edge: on a 2 × 1 rectangle the total heat grows by `2 g` per unit
  /// time.
  #[test]
  fn pde_2d_neumann_value_inflow() {
    let result = interpret(
      "u = NDSolveValue[{D[w[x, y, t], t] - D[w[x, y, t], x, x] - \
       D[w[x, y, t], y, y] == NeumannValue[3, y == 0], w[x, y, 0] == 0}, \
       w, {x, 0, 2}, {y, 0, 1}, {t, 0, 1}]; \
       Round[1000 NIntegrate[u[x, y, 1], {x, 0, 2}, {y, 0, 1}]]",
    )
    .unwrap();
    assert_eq!(result, "6000");
  }

  /// Convective cooling of a finite cylinder (radial Laplacian with its
  /// `1/r` coefficient on a domain starting at the axis, Robin
  /// `NeumannValue`s on the other edges) matches the exact product of the
  /// infinite-cylinder and slab series: the center temperature at
  /// `t == 0.15` is 0.6927, a point on the end face 0.4923.
  #[test]
  fn pde_2d_cylinder_convective_cooling() {
    let result = interpret(
      "bi = 3/2; u = NDSolveValue[{D[f[r, z, t], t] - \
       D[r D[f[r, z, t], r], r]/r - D[f[r, z, t], z, z] == \
       NeumannValue[0, r == 10^-6] + NeumannValue[-bi f[r, z, t], r == 1] + \
       NeumannValue[-bi f[r, z, t], z == 0 || z == 1], f[r, z, 0] == 1}, \
       f, {r, 10^-6, 1}, {z, 0, 1}, {t, 0, 1}]; \
       {Round[1000 u[10^-6, 1/2, 0.15]], Round[1000 u[0.15, 0, 0.15]], \
       Round[1000 u[0.5, 0.5, 0.5]]}",
    )
    .unwrap();
    assert_eq!(result, "{693, 492, 129}");
  }
}

mod sinh_cosh {
  use super::*;

  #[test]
  fn d_sinh() {
    assert_eq!(interpret("D[Sinh[x], x]").unwrap(), "Cosh[x]");
  }

  #[test]
  fn d_cosh() {
    assert_eq!(interpret("D[Cosh[x], x]").unwrap(), "Sinh[x]");
  }

  #[test]
  fn d_sinh_chain_rule() {
    assert_eq!(interpret("D[Sinh[2*x], x]").unwrap(), "2*Cosh[2*x]");
  }

  #[test]
  fn d_cosh_chain_rule() {
    assert_eq!(interpret("D[Cosh[3*x], x]").unwrap(), "3*Sinh[3*x]");
  }

  #[test]
  fn integrate_sinh() {
    assert_eq!(interpret("Integrate[Sinh[x], x]").unwrap(), "Cosh[x]");
  }

  #[test]
  fn integrate_cosh() {
    assert_eq!(interpret("Integrate[Cosh[x], x]").unwrap(), "Sinh[x]");
  }

  #[test]
  fn integrate_sinh_linear_arg() {
    assert_eq!(interpret("Integrate[Sinh[2*x], x]").unwrap(), "Cosh[2*x]/2");
  }

  #[test]
  fn integrate_cosh_linear_arg() {
    assert_eq!(interpret("Integrate[Cosh[3*x], x]").unwrap(), "Sinh[3*x]/3");
  }
}

mod tanh_sech_csch_coth {
  use super::*;

  #[test]
  fn d_tanh() {
    assert_eq!(interpret("D[Tanh[x], x]").unwrap(), "Sech[x]^2");
  }

  #[test]
  fn d_sech() {
    assert_eq!(interpret("D[Sech[x], x]").unwrap(), "-(Sech[x]*Tanh[x])");
  }

  #[test]
  fn d_csch() {
    assert_eq!(interpret("D[Csch[x], x]").unwrap(), "-(Coth[x]*Csch[x])");
  }

  #[test]
  fn d_coth() {
    assert_eq!(interpret("D[Coth[x], x]").unwrap(), "-Csch[x]^2");
  }

  #[test]
  fn d_tanh_chain_rule() {
    assert_eq!(interpret("D[Tanh[2*x], x]").unwrap(), "2*Sech[2*x]^2");
  }

  // Gudermannian / InverseGudermannian / Haversine derivatives.
  #[test]
  fn d_gudermannian() {
    assert_eq!(interpret("D[Gudermannian[x], x]").unwrap(), "Sech[x]");
    assert_eq!(
      interpret("D[Gudermannian[x^2], x]").unwrap(),
      "2*x*Sech[x^2]"
    );
  }

  #[test]
  fn d_inverse_gudermannian() {
    assert_eq!(interpret("D[InverseGudermannian[x], x]").unwrap(), "Sec[x]");
    assert_eq!(
      interpret("D[InverseGudermannian[3*x], x]").unwrap(),
      "3*Sec[3*x]"
    );
  }

  #[test]
  fn d_haversine() {
    assert_eq!(interpret("D[Haversine[x], x]").unwrap(), "Sin[x]/2");
    assert_eq!(interpret("D[Haversine[3*x], x]").unwrap(), "(3*Sin[3*x])/2");
    assert_eq!(interpret("D[Haversine[x^2], x]").unwrap(), "x*Sin[x^2]");
  }
}

mod inverse_trig_derivatives {
  use super::*;

  #[test]
  fn d_arcsin() {
    assert_eq!(interpret("D[ArcSin[x], x]").unwrap(), "1/Sqrt[1 - x^2]");
  }

  #[test]
  fn d_arccos() {
    assert_eq!(interpret("D[ArcCos[x], x]").unwrap(), "-(1/Sqrt[1 - x^2])");
  }

  #[test]
  fn d_arctan() {
    assert_eq!(interpret("D[ArcTan[x], x]").unwrap(), "(1 + x^2)^(-1)");
  }

  #[test]
  fn d_arccot() {
    assert_eq!(interpret("D[ArcCot[x], x]").unwrap(), "-(1 + x^2)^(-1)");
  }

  #[test]
  fn d_arctan_chain_rule() {
    assert_eq!(interpret("D[ArcTan[2*x], x]").unwrap(), "2/(1 + 4*x^2)");
  }

  #[test]
  fn d_arctan_quotient_no_panic() {
    // Regression test: D[ArcTan[x/y], x] used to panic with integer overflow
    let result = interpret("D[ArcTan[x/y], x]").unwrap();
    assert!(!result.is_empty(), "Should return a result, not panic");
  }

  #[test]
  fn d_arcsin_chain_rule() {
    assert_eq!(interpret("D[ArcSin[3*x], x]").unwrap(), "3/Sqrt[1 - 9*x^2]");
  }
}

mod inverse_hyperbolic_derivatives {
  use super::*;

  #[test]
  fn d_arcsinh() {
    assert_eq!(interpret("D[ArcSinh[x], x]").unwrap(), "1/Sqrt[1 + x^2]");
  }

  #[test]
  fn d_arccosh() {
    assert_eq!(
      interpret("D[ArcCosh[x], x]").unwrap(),
      "1/(Sqrt[-1 + x]*Sqrt[1 + x])"
    );
  }

  #[test]
  fn d_arctanh() {
    assert_eq!(interpret("D[ArcTanh[x], x]").unwrap(), "(1 - x^2)^(-1)");
  }

  // ArcCoth shares ArcTanh's derivative 1/(1 - x^2).
  #[test]
  fn d_arccoth() {
    assert_eq!(interpret("D[ArcCoth[x], x]").unwrap(), "(1 - x^2)^(-1)");
  }

  #[test]
  fn d_arccoth_chain_rule() {
    assert_eq!(interpret("D[ArcCoth[x^2], x]").unwrap(), "(2*x)/(1 - x^4)");
    assert_eq!(interpret("D[ArcCoth[3*x], x]").unwrap(), "3/(1 - 9*x^2)");
    assert_eq!(
      interpret("D[ArcCoth[Sin[x]], x]").unwrap(),
      "Cos[x]/(1 - Sin[x]^2)"
    );
  }

  #[test]
  fn d_arcsinh_chain_rule() {
    assert_eq!(
      interpret("D[ArcSinh[2*x], x]").unwrap(),
      "2/Sqrt[1 + 4*x^2]"
    );
  }
}

mod integrate_log {
  use super::*;

  #[test]
  fn integrate_log_x() {
    assert_eq!(
      interpret("Integrate[Log[x], x]").unwrap(),
      "x*(-1 + Log[x])"
    );
  }

  // ∫ Log[x]^n dx = x Σ (-1)^(n-k) (n!/k!) Log[x]^k.
  #[test]
  fn integrate_log_squared() {
    assert_eq!(
      interpret("Integrate[Log[x]^2, x]").unwrap(),
      "x*(2 - 2*Log[x] + Log[x]^2)"
    );
  }

  #[test]
  fn integrate_log_cubed() {
    assert_eq!(
      interpret("Integrate[Log[x]^3, x]").unwrap(),
      "x*(-6 + 6*Log[x] - 3*Log[x]^2 + Log[x]^3)"
    );
  }

  #[test]
  fn integrate_log_power_other_variable() {
    assert_eq!(
      interpret("Integrate[Log[y]^2, y]").unwrap(),
      "y*(2 - 2*Log[y] + Log[y]^2)"
    );
  }

  // Definite ∫_1^E Log[x]^2 dx = E - 2.
  #[test]
  fn integrate_log_squared_definite() {
    assert_eq!(
      interpret("Integrate[Log[x]^2, {x, 1, E}]").unwrap(),
      "-2 + E"
    );
  }

  // ∫ Log[Log[u]] dx = (u Log[Log[u]])/a - LogIntegral[u]/a for u = a x + b.
  #[test]
  fn integrate_log_log_x() {
    assert_eq!(
      interpret("Integrate[Log[Log[x]], x]").unwrap(),
      "x*Log[Log[x]] - LogIntegral[x]"
    );
  }

  #[test]
  fn integrate_log_log_scaled() {
    assert_eq!(
      interpret("Integrate[Log[Log[2*x]], x]").unwrap(),
      "x*Log[Log[2*x]] - LogIntegral[2*x]/2"
    );
  }

  #[test]
  fn integrate_log_log_symbolic_coefficient() {
    assert_eq!(
      interpret("Integrate[Log[Log[a*x]], x]").unwrap(),
      "x*Log[Log[a*x]] - LogIntegral[a*x]/a"
    );
  }

  #[test]
  fn integrate_log_log_shifted() {
    assert_eq!(
      interpret("Integrate[Log[Log[x + 1]], x]").unwrap(),
      "(1 + x)*Log[Log[1 + x]] - LogIntegral[1 + x]"
    );
  }

  #[test]
  fn integrate_log_log_linear() {
    assert_eq!(
      interpret("Integrate[Log[Log[2*x + 3]], x]").unwrap(),
      "((3 + 2*x)*Log[Log[3 + 2*x]])/2 - LogIntegral[3 + 2*x]/2"
    );
  }

  // Regression: LogIntegral (and friends) sort as transcendental terms in
  // a Plus, after polynomial-like terms and alphabetically among function
  // calls — `Log[x] + LogIntegral[x]`, not `LogIntegral[x] + Log[x]`.
  #[test]
  fn log_integral_plus_ordering() {
    assert_eq!(
      interpret("Log[x] + LogIntegral[x]").unwrap(),
      "Log[x] + LogIntegral[x]"
    );
    assert_eq!(
      interpret("x + LogIntegral[x]").unwrap(),
      "x + LogIntegral[x]"
    );
    assert_eq!(
      interpret("Sin[x] + SinIntegral[x]").unwrap(),
      "Sin[x] + SinIntegral[x]"
    );
    assert_eq!(interpret("Erf[x] + Erfi[x]").unwrap(), "Erf[x] + Erfi[x]");
  }
}

mod integrate_by_parts {
  use super::*;

  #[test]
  fn x_sin_x() {
    assert_eq!(
      interpret("Integrate[x*Sin[x], x]").unwrap(),
      "-(x*Cos[x]) + Sin[x]"
    );
  }

  #[test]
  fn x_exp_x() {
    assert_eq!(interpret("Integrate[x*Exp[x], x]").unwrap(), "E^x*(-1 + x)");
  }

  #[test]
  fn x_squared_exp_x() {
    assert_eq!(
      interpret("Integrate[x^2*Exp[x], x]").unwrap(),
      "E^x*(2 - 2*x + x^2)"
    );
  }

  #[test]
  fn x_cos_x() {
    assert_eq!(
      interpret("Integrate[x*Cos[x], x]").unwrap(),
      "Cos[x] + x*Sin[x]"
    );
  }

  #[test]
  fn x_sinh_x() {
    assert_eq!(
      interpret("Integrate[x*Sinh[x], x]").unwrap(),
      "x*Cosh[x] - Sinh[x]"
    );
  }

  #[test]
  fn x_cosh_x() {
    assert_eq!(
      interpret("Integrate[x*Cosh[x], x]").unwrap(),
      "-Cosh[x] + x*Sinh[x]"
    );
  }

  #[test]
  fn x_log_x() {
    assert_eq!(
      interpret("Integrate[x*Log[x], x]").unwrap(),
      "(x^2*(-1 + 2*Log[x]))/4"
    );
  }

  // General constant-base exponential (lowercase e is a symbol, not Euler's E)
  #[test]
  fn general_exp_basic() {
    assert_eq!(interpret("Integrate[e^x, x]").unwrap(), "e^x/Log[e]");
  }

  #[test]
  fn exp_real_overflow_returns_overflow_object() {
    // Wolfram emits General::ovfl and returns Overflow[] when a real
    // Exp argument blows past the f64 range. Woxi was returning bare
    // Infinity (the f64 saturate value).
    assert_eq!(interpret("Exp[10.*^20]").unwrap(), "Overflow[]");
  }

  #[test]
  fn x_general_exp() {
    assert_eq!(
      interpret("Integrate[x * e^x, x]").unwrap(),
      "(e^x*(-1 + x*Log[e]))/Log[e]^2"
    );
  }

  #[test]
  fn x_squared_general_exp() {
    assert_eq!(
      interpret("Integrate[x^2 * e^x, x]").unwrap(),
      "(e^x*(2 - 2*x*Log[e] + x^2*Log[e]^2))/Log[e]^3"
    );
  }

  #[test]
  fn general_exp_differentiation() {
    assert_eq!(interpret("D[e^x, x]").unwrap(), "e^x*Log[e]");
  }

  #[test]
  fn x4_exp_x_half() {
    // ∫ x^4 * E^(x/2) dx using closed-form poly × E^(cx) integration
    assert_eq!(
      interpret("Integrate[x^4 * E^(x/2), x]").unwrap(),
      "E^(x/2)*(768 - 384*x + 96*x^2 - 16*x^3 + 2*x^4)"
    );
  }

  #[test]
  fn exp_x_half() {
    // ∫ E^(x/2) dx = 2*E^(x/2)
    assert_eq!(interpret("Integrate[E^(x/2), x]").unwrap(), "2*E^(x/2)");
  }

  #[test]
  fn exp_x_third() {
    // ∫ E^(x/3) dx = 3*E^(x/3)
    assert_eq!(interpret("Integrate[E^(x/3), x]").unwrap(), "3*E^(x/3)");
  }

  #[test]
  fn x_exp_x_half() {
    // ∫ x * E^(x/2) dx
    assert_eq!(
      interpret("Integrate[x * E^(x/2), x]").unwrap(),
      "E^(x/2)*(-4 + 2*x)"
    );
  }
}

mod integrate_u_substitution {
  use super::*;

  #[test]
  fn x_exp_neg_x_squared() {
    assert_eq!(
      interpret("Integrate[x Exp[-x^2], x]").unwrap(),
      "-1/2*1/E^x^2"
    );
  }

  #[test]
  fn x_exp_x_squared() {
    assert_eq!(interpret("Integrate[x Exp[x^2], x]").unwrap(), "E^x^2/2");
  }

  #[test]
  fn x_squared_exp_x_cubed() {
    assert_eq!(interpret("Integrate[x^2 Exp[x^3], x]").unwrap(), "E^x^3/3");
  }

  #[test]
  fn cos_x_exp_sin_x() {
    assert_eq!(
      interpret("Integrate[Cos[x] Exp[Sin[x]], x]").unwrap(),
      "E^Sin[x]"
    );
  }

  #[test]
  fn x_sin_x_squared() {
    assert_eq!(
      interpret("Integrate[x Sin[x^2], x]").unwrap(),
      "-1/2*Cos[x^2]"
    );
  }

  #[test]
  fn x_cos_x_squared() {
    assert_eq!(interpret("Integrate[x Cos[x^2], x]").unwrap(), "Sin[x^2]/2");
  }

  #[test]
  fn log_x_over_x() {
    // ∫ Log[x]/x dx = Log[x]^2/2 via u = Log[x]
    assert_eq!(interpret("Integrate[Log[x]/x, x]").unwrap(), "Log[x]^2/2");
  }

  #[test]
  fn sin_cos_product_u_sub() {
    // ∫ Sin[x]*Cos[x] dx = -Cos[x]^2/2 via u = Cos[x]
    assert_eq!(
      interpret("Integrate[Sin[x] Cos[x], x]").unwrap(),
      "-1/2*Cos[x]^2"
    );
  }
}

mod integrate_polynomial_power {
  use super::*;

  #[test]
  fn x_plus_1_squared() {
    // ∫ (x+1)^2 dx — expand then integrate term-by-term
    assert_eq!(
      interpret("Integrate[(x + 1)^2, x]").unwrap(),
      "x + x^2 + x^3/3"
    );
  }

  #[test]
  fn x_plus_1_cubed() {
    // ∫ (x+1)^3 dx — substitution form for n >= 3
    let result = interpret("Integrate[(x + 1)^3, x]").unwrap();
    assert_eq!(result, "(1 + x)^4/4");
  }

  #[test]
  fn two_x_minus_1_squared() {
    // ∫ (2x-1)^2 dx — expand then integrate term-by-term
    assert_eq!(
      interpret("Integrate[(2*x - 1)^2, x]").unwrap(),
      "x - 2*x^2 + (4*x^3)/3"
    );
  }

  #[test]
  fn nested_definite_with_exp_bound_to_log13() {
    // Area under y = e^x over [0, Log[13]] equals 13 - 1 = 12.
    assert_eq!(
      interpret("Integrate[Integrate[1,{y,0,E^x}],{x,0,Log[13]}]").unwrap(),
      "12"
    );
  }
}

mod integrate_exp_integral_ei {
  use super::*;

  #[test]
  fn exp_2x_over_2x() {
    // ∫ E^(2x) / (2*x) dx = ExpIntegralEi[2*x] / 2
    assert_eq!(
      interpret("Integrate[E^(2x) / (2*x), x]").unwrap(),
      "ExpIntegralEi[2*x]/2"
    );
  }

  #[test]
  fn exp_x_over_x() {
    // ∫ E^x / x dx = ExpIntegralEi[x]
    assert_eq!(
      interpret("Integrate[E^x / x, x]").unwrap(),
      "ExpIntegralEi[x]"
    );
  }

  #[test]
  fn exp_3x_over_x() {
    // ∫ E^(3x) / x dx = ExpIntegralEi[3*x]
    assert_eq!(
      interpret("Integrate[E^(3x) / x, x]").unwrap(),
      "ExpIntegralEi[3*x]"
    );
  }

  #[test]
  fn exp_x_over_3x() {
    // ∫ E^x / (3*x) dx = ExpIntegralEi[x] / 3
    assert_eq!(
      interpret("Integrate[E^x / (3*x), x]").unwrap(),
      "ExpIntegralEi[x]/3"
    );
  }
}

// ∫ f(a x)/(c x) dx for the trig/hyperbolic exponential-integral family.
// Verified against wolframscript.
mod integrate_si_ci {
  use super::*;

  #[test]
  fn sin_and_cos() {
    assert_eq!(
      interpret("Integrate[Sin[x]/x, x]").unwrap(),
      "SinIntegral[x]"
    );
    assert_eq!(
      interpret("Integrate[Cos[x]/x, x]").unwrap(),
      "CosIntegral[x]"
    );
    // Linear coefficient carries into the argument.
    assert_eq!(
      interpret("Integrate[Sin[2 x]/x, x]").unwrap(),
      "SinIntegral[2*x]"
    );
    assert_eq!(
      interpret("Integrate[Cos[3 x]/x, x]").unwrap(),
      "CosIntegral[3*x]"
    );
    // A constant denominator factor divides the result.
    assert_eq!(
      interpret("Integrate[Sin[x]/(2 x), x]").unwrap(),
      "SinIntegral[x]/2"
    );
  }

  #[test]
  fn hyperbolic() {
    assert_eq!(
      interpret("Integrate[Sinh[x]/x, x]").unwrap(),
      "SinhIntegral[x]"
    );
    assert_eq!(
      interpret("Integrate[Cosh[x]/x, x]").unwrap(),
      "CoshIntegral[x]"
    );
  }

  #[test]
  fn nonmatching_forms_stay_unevaluated() {
    // Tan is not part of the family.
    assert_eq!(
      interpret("Integrate[Tan[x]/x, x]").unwrap(),
      "Integrate[Tan[x]/x, x]"
    );
  }

  // ∫ f[x^n]/x dx = FIntegral[x^n]/n via the substitution u = x^n.
  #[test]
  fn power_argument_over_x() {
    assert_eq!(
      interpret("Integrate[Sin[x^2]/x, x]").unwrap(),
      "SinIntegral[x^2]/2"
    );
    assert_eq!(
      interpret("Integrate[Cos[x^2]/x, x]").unwrap(),
      "CosIntegral[x^2]/2"
    );
    assert_eq!(
      interpret("Integrate[Sin[x^3]/x, x]").unwrap(),
      "SinIntegral[x^3]/3"
    );
    assert_eq!(
      interpret("Integrate[Sinh[x^2]/x, x]").unwrap(),
      "SinhIntegral[x^2]/2"
    );
  }
}

mod sqrt_differentiation {
  use super::*;

  #[test]
  fn d_sqrt_x() {
    assert_eq!(interpret("D[Sqrt[x], x]").unwrap(), "1/(2*Sqrt[x])");
  }

  #[test]
  fn d_sqrt_chain_rule() {
    // D[Sqrt[1 + x^2], x] = x/Sqrt[1 + x^2]
    assert_eq!(interpret("D[Sqrt[1 + x^2], x]").unwrap(), "x/Sqrt[1 + x^2]");
  }

  #[test]
  fn d_sqrt_constant() {
    assert_eq!(interpret("D[Sqrt[5], x]").unwrap(), "0");
  }
}

mod nmaximize {
  use super::*;

  // An objective that is not a number at some points (it overflows for a
  // large argument, or only evaluates for reals) must not draw the search
  // there: for NMaximize a failed point used to count as -Infinity after
  // the sign flip, i.e. as the best one, and the search ended at the
  // bound and failed.
  #[test]
  fn objective_failing_far_away() {
    for (input, expected) in [
      (
        "g[l_Real] := -(l - 1)^2 + If[l > 700, Overflow[], 0]; \
         {Round[First[#], 10^-6], x /. Last[#]} &[NMaximize[g[x], x]]",
        "{0, 1.}",
      ),
      (
        "g[l_Real] := (l - 1)^2 + If[l > 700, Overflow[], 0]; \
         {Round[First[#], 10^-6], x /. Last[#]} &[NMinimize[g[x], x]]",
        "{0, 1.}",
      ),
      (
        "f[l_Real] := -Log[Total[(({1., 2., 3.}^l - 1)/l - 1)^2]]; \
         Round[x /. Last[NMaximize[f[x], x]], 10^-5]",
        "637/20000",
      ),
    ] {
      woxi::clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn nmaximize_sin() {
    // NMaximize[{Sin[x], 0 < x < 2*Pi}, x] finds the max at Pi/2. The Newton
    // polish on the gradient converges the objective to an exact 1. (it used
    // to stall at 0.99999… on the objective's float plateau).
    // wolframscript: {1., {x -> 1.5707963268033855}} (x is solver noise
    // around Pi/2; woxi converges to Pi/2 at machine precision).
    assert_eq!(
      interpret("NMaximize[{Sin[x], 0 < x < 2*Pi}, x]").unwrap(),
      "{1., {x -> 1.5707963267948966}}"
    );
  }

  /// Bounds written as an explicit `Inequality[…]` (the FullForm of
  /// `0 <= k < 30`, as a notebook's input form holds them) constrain the
  /// search exactly like the parsed chain. Regression: the optimizers
  /// ignored them and reported points at `$MaxMachineNumber`.
  #[test]
  fn explicit_inequality_bounds_constrain_the_search() {
    let bounds = "Inequality[0, LessEqual, k, Less, 30], \
                  Inequality[0, LessEqual, l, Less, 30]";
    assert_eq!(
      interpret(&format!("NMaximize[{{k, k + l == 7, {bounds}}}, {{k, l}}]"))
        .unwrap(),
      "{7., {k -> 7., l -> 0.}}"
    );
    assert_eq!(
      interpret(&format!("NMinimize[{{k, k + l == 7, {bounds}}}, {{k, l}}]"))
        .unwrap(),
      "{0., {k -> 0., l -> 7.}}"
    );
    assert_eq!(
      interpret(&format!("Maximize[{{k, k + l == 7, {bounds}}}, {{k, l}}]"))
        .unwrap(),
      "{7, {k -> 7, l -> 0}}"
    );
    // A uniform chain stays an `Inequality` head (it is not `0 < k < 30`),
    // but bounds the search all the same.
    assert_eq!(
      interpret(
        "NMaximize[{k, k + l == 7, Inequality[0, Less, k, Less, 30], \
          Inequality[0, Less, l, Less, 30]}, {k, l}]"
      )
      .unwrap(),
      "{7., {k -> 7., l -> 0.}}"
    );
  }

  /// A variable bounded on one side only (`s > 0`) is searched from the end
  /// of its half-line: a maximum near it is not lost between the samples of
  /// the whole default range, whichever side the bound is on.
  #[test]
  fn nmaximize_searches_a_half_line_from_its_end() {
    for (input, expected) in [
      (
        "NMaximize[{-10 Log[s] - 800/s^2, s > 0}, s]",
        "{-30.37586907616913, {s -> 12.649110640673518}}",
      ),
      (
        "NMinimize[{10 Log[-s] + 800/s^2, s < 0}, s]",
        "{30.37586907616913, {s -> -12.649110640673518}}",
      ),
      (
        "NMinimize[{10 Log[s] + 800/s^2, s > 2}, s]",
        "{30.37586907616913, {s -> 12.649110640673518}}",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  /// An objective that is singular at the first point tried (the
  /// exponential underflows there, so its logarithm is `Indeterminate`) is
  /// still optimized from the points where it is a number.
  #[test]
  fn nmaximize_objective_singular_at_the_first_probe() {
    assert_eq!(
      interpret("NMaximize[{Log[Exp[-900/s^2]/s], s > 0}, s]").unwrap(),
      "{-4.247770971942128, {s -> 42.42640687119285}}"
    );
    // One that is a number nowhere stays unevaluated.
    assert_eq!(
      interpret("NMinimize[Log[0. x], x]").unwrap(),
      "NMinimize[Indeterminate, x]"
    );
  }

  #[test]
  fn nminimize_quadratic() {
    // NMinimize[{x^2 - 4*x + 5, -10 < x < 10}, x] should find min at x=2
    let result =
      interpret("NMinimize[{x^2 - 4*x + 5, -10 < x < 10}, x]").unwrap();
    assert!(
      result.starts_with('{'),
      "Expected list result, got: {result}"
    );
    assert!(result.contains("1."), "Min should be ~1, got: {result}");
  }

  #[test]
  fn nminimize_open_bounds_at_singular_endpoints_emits_no_messages() {
    // The search probes the excluded endpoints (x -> 1 here), where the
    // objective is singular; wolframscript prints no Power::infy there.
    let result =
      interpret("f[x_] := 3/x + 5/(1 - x); NMinimize[{f[x], 1 > x > 0.1}, x]")
        .unwrap();
    assert!(result.starts_with('{'), "got: {result}");
    assert_eq!(
      woxi::get_captured_messages_raw(),
      [] as [std::string::String; 0]
    );
  }

  #[test]
  fn nminimize_quartic_saddle_point() {
    // x^4 - 3x^2 + 2 has a local max at x=0 (value 2) and
    // global minima at x=±sqrt(3/2) (value -0.25).
    // Must not get stuck at the saddle point x=0.
    let result = interpret("NMinimize[x^4 - 3 x^2 + 2, x]").unwrap();
    assert!(
      result.starts_with("{-0.25"),
      "Min should be ~-0.25, got: {result}"
    );
  }

  #[test]
  fn nminimize_unconstrained_quadratic() {
    let result = interpret("NMinimize[x^2, x]").unwrap();
    assert!(result.starts_with("{0."), "Min should be ~0, got: {result}");
  }

  #[test]
  fn nminimize_takes_trailing_options() {
    // Options follow the two positional arguments; an unhandled one is
    // accepted silently rather than rejected on arity. Rounded because the
    // two solvers stop at slightly different points.
    clear_state();
    assert_eq!(
      interpret(
        "r = NMinimize[{(x - 2)^2, 0 < x < 10}, {x}, MaxIterations -> 50]; \
         {Round[r[[1]], 10^-6], Round[x /. r[[2]], 10^-6]}"
      )
      .unwrap(),
      "{0, 2}"
    );
    // A monitor, though, is reported as unsupported: the constrained solver
    // is not an iterative method whose steps are meaningful, so nothing is
    // sown (see `constrained_maximum_reports_that_it_cannot_monitor_steps`).
    clear_state();
    let r = woxi::interpret_with_stdout(
      "Length[Reap[NMinimize[{(x - 2)^2, 0 < x < 10}, {x}, \
       StepMonitor :> Sow[x]]][[2]]]",
    )
    .unwrap();
    assert_eq!(r.result, "0");
    assert!(r.warnings[0].contains(
      "NMinimize::noopmon: The optimization was solved by an algorithm \
       that does not provide monitoring information."
    ));
  }

  #[test]
  fn nminimize_periodic_prefers_near_origin_optimum() {
    // A periodic objective has infinitely many equally good minima across
    // the default ±10^6 box; wolframscript starts its search near the origin
    // and reports the minimum there with the objective converged to an exact
    // -1. Regression for `{-0.9999999999999998, {x -> 960000.0291023118}}`
    // (a distant sample won the grid scan and the descent stalled on the
    // objective's float plateau).
    // wolframscript: {-1., {x -> -1.5707963267952805}} (x is solver noise
    // around -Pi/2; woxi converges to -Pi/2 at machine precision).
    assert_eq!(
      interpret("NMinimize[Sin[x], x]").unwrap(),
      "{-1., {x -> -1.5707963267948966}}"
    );
  }

  #[test]
  fn nminimize_equality_coupling_constraint() {
    // A constraint coupling two variables (x + y == 1) can't be reduced to
    // per-variable box bounds; the numeric solver must respect it rather than
    // ignore it. Minimum of x^2+y^2 on x+y==1 is at x=y=1/2, value 1/2.
    let result =
      interpret("NMinimize[{x^2 + y^2, x + y == 1}, {x, y}]").unwrap();
    assert_eq!(result, "{0.5, {x -> 0.5, y -> 0.5}}");
  }

  #[test]
  fn nminimize_equality_coupling_constraint_2() {
    // Minimum of x^2+y^2 on x+y==2 is at x=y=1, value 2.
    let result =
      interpret("NMinimize[{x^2 + y^2, x + y == 2}, {x, y}]").unwrap();
    assert_eq!(result, "{2., {x -> 1., y -> 1.}}");
  }

  #[test]
  fn nminimize_equality_coupling_weighted() {
    // Minimum of 2x^2+y^2 on x+y==3 is at x=1, y=2, value 6.
    let result =
      interpret("NMinimize[{2 x^2 + y^2, x + y == 3}, {x, y}]").unwrap();
    assert_eq!(result, "{6., {x -> 1., y -> 2.}}");
  }

  // A multi-variable problem with per-variable box bounds whose ranges are
  // empty (x in [5, 2]) is infeasible. Each conjunct mentions only one
  // variable, so it must go through the box sampler (which detects the empty
  // range) rather than the coupling path — and report NMinimize::nsol with
  // {Infinity, {x -> Indeterminate, y -> Indeterminate}}, matching
  // wolframscript.
  #[test]
  fn nminimize_infeasible_box_multivariable() {
    let result =
      interpret("NMinimize[{x + y, x >= 5 && x <= 2 && y >= 0}, {x, y}]")
        .unwrap();
    assert_eq!(
      result,
      "{Infinity, {x -> Indeterminate, y -> Indeterminate}}"
    );
  }
}

mod findroot_symbolic_start {
  use super::*;

  #[test]
  fn findroot_pi_over_4() {
    // FindRoot should accept Pi/4 as starting point
    let result = interpret("FindRoot[Sin[x] - 0.5, {x, Pi/4}]").unwrap();
    assert!(
      result.contains("x ->"),
      "Expected rule result, got: {result}"
    );
  }

  #[test]
  fn findroot_sin_x_equals_x_at_origin() {
    assert_eq!(
      interpret("FindRoot[Sin[x] == x, {x, 0}]").unwrap(),
      "{x -> 0.}"
    );
  }

  // A residual that comes out as a one-element list (e.g. from a derivative
  // of a replacement by a list of solution rules) is the residual itself.
  #[test]
  fn findroot_single_element_list_residual() {
    assert_eq!(
      interpret("FindRoot[{2 x} == 1, {x, 1}]").unwrap(),
      "{x -> 0.5}"
    );
    assert_eq!(
      interpret("g[s_?NumericQ] := {2 s}; FindRoot[g[s] == 3, {s, 1}]")
        .unwrap(),
      "{s -> 1.5}"
    );
  }

  // Multivariate FindRoot: a system of equations with one {var, start} per
  // variable, solved by multidimensional Newton iteration.
  #[test]
  fn findroot_multivariate_linear() {
    assert_eq!(
      interpret("FindRoot[{x + y == 3, x - y == 1}, {{x, 0}, {y, 0}}]")
        .unwrap(),
      "{x -> 2., y -> 1.}"
    );
  }

  #[test]
  fn findroot_multivariate_nonlinear() {
    assert_eq!(
      interpret("FindRoot[{x^2 + y^2 == 1, x == y}, {{x, 0.5}, {y, 0.5}}]")
        .unwrap(),
      "{x -> 0.7071067811865476, y -> 0.7071067811865476}"
    );
  }

  // A per-variable {var, x0, x1} secant/two-point spec, not just {var, x0},
  // is also valid in the documented trailing-argument multivariate form and
  // in the nested-list form — this is what a shooting-method Demonstration's
  // `FindRoot[{eqn1, eqn2}, {a, a0, a1}, {b, b0, b1}]` uses. Regression test
  // for a bug where a two-point spec fell out of multivariate detection
  // entirely (which requires every spec to have exactly 2 elements),
  // silently dropped the second variable, and searched only the first as if
  // it were a single-variable secant problem.
  //
  // The root is read back through `{x, y} /. …` (so a dropped variable still
  // shows up, as a leftover symbol) and rounded: which iterate a secant run
  // stops on differs by an ULP or two between implementations, and the point
  // under test is the search, not the last bit of the answer.
  #[test]
  fn findroot_multivariate_two_point_trailing_args() {
    assert_eq!(
      interpret(
        "Round[{x, y} /. FindRoot[{x + y - 1 == 0, x - y - 0.5 == 0}, \
         {x, 0.1, 0.2}, {y, 0.1, 0.2}], 10^-12]"
      )
      .unwrap(),
      "{3/4, 1/4}"
    );
  }

  #[test]
  fn findroot_multivariate_two_point_nested_list() {
    assert_eq!(
      interpret(
        "Round[{x, y} /. FindRoot[{x + y - 1 == 0, x - y - 0.5 == 0}, \
         {{x, 0.1, 0.2}, {y, 0.1, 0.2}}], 10^-12]"
      )
      .unwrap(),
      "{3/4, 1/4}"
    );
  }

  #[test]
  fn findroot_multivariate_two_point_with_max_iterations() {
    assert_eq!(
      interpret(
        "Round[{x, y} /. FindRoot[{x + y - 1 == 0, x - y - 0.5 == 0}, \
         {x, 0.1, 0.2}, {y, 0.1, 0.2}, MaxIterations -> 500], 10^-12]"
      )
      .unwrap(),
      "{3/4, 1/4}"
    );
  }

  // A multivariate system built from opaque (non-symbolically-differentiable)
  // user functions has no symbolic Jacobian entry, so the solver falls back
  // to Broyden's method (a finite-difference Jacobian seeded once, then
  // cheaply rank-1 updated) rather than recomputing a finite-difference
  // Jacobian every iteration. Regression test for that fallback converging
  // to the correct root rather than stopping early on a spuriously "small"
  // backtracked step.
  #[test]
  fn findroot_multivariate_opaque_function_broyden() {
    assert_eq!(
      interpret(
        "f[a_?NumericQ] := a^2 - 2; g[a_?NumericQ, b_?NumericQ] := a + b - 3; \
         Round[{x, y} /. FindRoot[{f[x] == 0, g[x, y] == 0}, \
         {x, 1, 1.2}, {y, 1, 1.2}], 10^-12]"
      )
      .unwrap(),
      "{1414213562373/1000000000000, 1585786437627/1000000000000}"
    );
  }

  // Regression: a search variable that never appears literally in the
  // equations themselves — only inside a separately-defined helper
  // function's own body, parameterized by an index substituted during
  // evaluation (a common way to write a stage-by-stage/discretized model:
  // `eqs = Table[stageBalance[i] == 0, {i, ...}]` where `stageBalance`
  // internally references `x[i]`) — used to make the renaming pass that
  // turns every indexed search variable into a plain symbol miss those
  // occurrences entirely, because it walked the equation source *before*
  // evaluation ever expanded `h[i]`'s body into one containing a literal
  // `x[i]`. The built residual then still carried an unrenamed, unbound
  // `x[0]`/`x[1]`, which could not be substituted with the search point's
  // numeric value and failed with `FindRoot::nlnum` ("not a number at the
  // starting point") rather than solving. Renaming after the equations are
  // evaluated (so every occurrence, wherever it came from, is a literal
  // indexed reference by then) fixes this.
  #[test]
  fn findroot_multivariate_var_only_inside_helper_function_body() {
    clear_state();
    assert_eq!(
      interpret(
        "h[n_] := x[n]^2; \
         FindRoot[{h[0] - 1 == 0, h[1] - 4 == 0}, {{x[0], 0.9}, {x[1], 1.9}}]"
      )
      .unwrap(),
      "{x[0] -> 1., x[1] -> 2.}"
    );
  }

  // Regression test: `MaxIterations` was accepted syntactically for the
  // multivariate form (it parses as an ordinary trailing option) but was
  // never actually threaded into the solver, which always ran up to a
  // hardcoded 100 iterations regardless. A tight cap must now visibly limit
  // how many Newton steps run, rather than silently converging anyway.
  //
  // This also guards a second, related bug: the multivariate loop tracked
  // its best-seen point only at the *top* of each iteration (before taking
  // that iteration's step), so the very last step of a run that stopped
  // because it hit `MaxIterations` was computed and then discarded — with
  // `MaxIterations -> 1` this used to return the untouched starting point
  // instead of the one real Newton step taken.
  #[test]
  fn findroot_multivariate_max_iterations_caps_steps() {
    // One Newton step from x0 = y0 = 10 lands at exactly x - (x^2-2)/(2x) =
    // 5.1 and y - (y^2-3)/(2y) = 5.15 — nowhere near the converged
    // sqrt(2), sqrt(3) — so `MaxIterations -> 1` must stop there.
    assert_eq!(
      interpret(
        "FindRoot[{x^2 - 2 == 0, y^2 - 3 == 0}, {x, 10}, {y, 10}, MaxIterations -> 1]"
      )
      .unwrap(),
      "{x -> 5.1, y -> 5.15}"
    );
  }

  // Regression test for the Broyden-fallback (opaque-function) branch's own
  // `FindRoot::cvmit` emission, a code path distinct from the pre-existing
  // single-variable one: a tight `MaxIterations` must still report failure
  // to converge, and the (deliberately unconverged) best point reached so
  // far, rather than either silently succeeding or panicking.
  #[test]
  fn findroot_multivariate_opaque_function_max_iterations_reports_cvmit() {
    clear_state();
    let result = interpret_with_stdout(
      "f[a_?NumericQ] := a^2 - 2; g[a_?NumericQ, b_?NumericQ] := a + b - 3; \
       FindRoot[{f[x] == 0, g[x, y] == 0}, {x, 1, 1.2}, {y, 1, 1.2}, MaxIterations -> 1]",
    )
    .unwrap();
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.contains("FindRoot::cvmit")),
      "expected a cvmit message but got: {:?}",
      result.warnings
    );
    assert_eq!(result.result, "{x -> 1.5, y -> 1.4999999999999993}");
  }

  #[test]
  fn findroot_multivariate_invalid_max_iterations_reports_ioppfa() {
    clear_state();
    let result = interpret_with_stdout(
      "FindRoot[{x + y - 1 == 0, x - y == 0}, {x, 0.1}, {y, 0.1}, MaxIterations -> \"bogus\"]",
    )
    .unwrap();
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.contains("FindRoot::ioppfa")),
      "expected an ioppfa message but got: {:?}",
      result.warnings
    );
  }

  // Regression: a system built from per-index equations (a discretized
  // process model, a PDE stencil, ...) has a Jacobian that is mostly zero —
  // equation `i` only involves a handful of the `n` search variables. The
  // symbolic Jacobian build used to call `differentiate` (which allocates
  // and simplifies a new expression) for every one of the n*n pairs
  // regardless of whether the variable actually appeared, so the runtime
  // scaled with n² even though the true (non-zero) Jacobian is sparse. A
  // cheap `is_constant_wrt` presence check before differentiating turns
  // that into an effectively linear cost. With n = 200 (40 000 pairs, ~99%
  // of them structurally zero) the unoptimized build was slow enough to be
  // impractical in a Manipulate's initialization; this must now complete
  // well within a normal test's budget.
  //
  // The system is constructed so `x[i] = 1` for every `i` is an exact root
  // regardless of `n` (each interior equation reduces to 1+0+1+1-3 == 0 at
  // that point), which both lets correctness be checked without a symbolic
  // solve and keeps the residual well away from the fractional-power/Log
  // domain edge (`x[i] > 0` throughout the search).
  #[test]
  fn findroot_multivariate_sparse_jacobian_scales_to_many_variables() {
    clear_state();
    let start = std::time::Instant::now();
    let result = interpret(
      "n = 200; \
       x[0] = 1.0; x[n + 1] = 1.0; \
       eqs = Table[\
         x[i]^2 + Log[x[i - 1]] + Sqrt[x[i + 1]] + Exp[x[i] - 1] - 3 == 0, \
         {i, 1, n}\
       ]; \
       vars = Table[{x[i], 1.3}, {i, 1, n}]; \
       sol = FindRoot[eqs, vars]; \
       Max[Abs[Table[x[i] /. sol, {i, 1, n}] - 1]]",
    )
    .unwrap();
    assert!(
      start.elapsed().as_secs() < 20,
      "a sparse n=200 FindRoot system must not pay the old O(n²) \
       symbolic-Jacobian cost"
    );
    let max_dev: f64 = result
      .replace("*^", "e")
      .parse()
      .expect("should be a number");
    assert!(
      max_dev < 1e-6,
      "expected every x[i] to converge to 1, max deviation {max_dev}"
    );
  }
}

// A two-point `{var, x0, x1}` spec runs the secant method. Its raw step can
// overshoot into a region where the residual isn't a real number — e.g. a
// fractional power's base going negative — which used to abort the whole
// solve with `FindRoot::nlnum` even though a root exists inside the given
// bracket. The secant loop now backtracks (halves the step toward the
// current point) the same way the damped single-point Newton path already
// does, instead of failing on the first bad iterate.
mod findroot_secant_domain_backtracking {
  use super::*;

  #[test]
  fn secant_recovers_from_fractional_power_going_negative() {
    // With coefficient 50, an unguarded secant step from {0.001, 0.9}
    // lands on a negative x on its third iterate, where x^0.6 is complex —
    // this used to report FindRoot::nlnum instead of the real root.
    // Rounded: which iterate the secant run stops on differs by an ULP or
    // two between implementations, and what is under test is that a root is
    // found at all.
    let result =
      interpret("Round[x /. FindRoot[5 == 50*x^0.6, {x, 0.001, 0.9}], 10^-12]")
        .unwrap();
    assert_eq!(result, "215443469/10000000000");
  }

  #[test]
  fn secant_recovered_root_actually_solves_the_equation() {
    let root =
      interpret("x /. FindRoot[5 == 50*x^0.6, {x, 0.001, 0.9}]").unwrap();
    let residual = interpret(&format!("N[50*({root})^0.6]")).unwrap();
    assert_eq!(residual, "5.");
  }

  #[test]
  fn secant_still_works_for_a_larger_coefficient() {
    let result = interpret(
      "Round[x /. FindRoot[5 == 100*x^0.6, {x, 0.001, 0.9}], 10^-12]",
    )
    .unwrap();
    assert_eq!(result, "6786044041/1000000000000");
  }

  // Two starting values that bracket the root are refined by Brent's
  // method, as in wolframscript (same iterates), so the search stays inside
  // the bracket: a secant step from {0.001, 0.15} would ask the
  // interpolating function for its value at a negative t.
  #[test]
  fn bracketing_start_uses_brent_and_stays_inside() {
    clear_state();
    let result = interpret_with_stdout(
      "f = Interpolation[Table[{x, Sqrt[x]}, {x, 0, 1, 0.01}]]; \
       Abs[(t /. FindRoot[f[t] == 0.07, {t, 0.001, 0.15}]) - \
       0.006025597385479556] < 10^-15",
    )
    .unwrap();
    assert_eq!(result.result, "True");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
    assert_eq!(
      interpret(
        "InputForm[Reap[FindRoot[x^2 - 2, {x, 0, 3}, StepMonitor :> Sow[x]]]]"
      )
      .unwrap(),
      "InputForm[{{x -> 1.4142135623730951}, {{0., 0.6666666666666667, \
       1.8333333333333333, 1.288888888888889, 1.3973902728351126, \
       1.414407073393098, 1.4142124045756022, 1.414213562293888}}}]"
    );
  }

  // A coefficient small enough that the unguarded secant path never left
  // the real domain in the first place — guards against a regression that
  // only shows up once backtracking is removed again.
  #[test]
  fn secant_regression_case_still_converges_directly() {
    let result =
      interpret("FindRoot[5 == 0.41*x^0.6, {x, 0.001, 0.9}]").unwrap();
    assert_eq!(result, "{x -> 64.61156284605313}");
  }
}

mod laplace_transform {
  use super::*;

  // The transform of a differential equation: it threads over the equation
  // (and over lists of them), an unknown function stays as its transform,
  // and its derivatives bring in their values at 0.
  #[test]
  fn differential_equations() {
    for (input, expected) in [
      (
        "LaplaceTransform[x''[t] + x[t] == 0, t, s]",
        "LaplaceTransform[x[t], t, s] + s^2*LaplaceTransform[x[t], t, s] - s*x[0] - Derivative[1][x][0] == 0",
      ),
      (
        "LaplaceTransform[x'[t], t, s]",
        "s*LaplaceTransform[x[t], t, s] - x[0]",
      ),
      (
        "LaplaceTransform[{x'[t] == y[t], y'[t] == -x[t]}, t, s]",
        "{s*LaplaceTransform[x[t], t, s] - x[0] == LaplaceTransform[y[t], t, s], \
         s*LaplaceTransform[y[t], t, s] - y[0] == -LaplaceTransform[x[t], t, s]}",
      ),
      (
        "LaplaceTransform[x[t], t, s]",
        "LaplaceTransform[x[t], t, s]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn constant() {
    assert_eq!(interpret("LaplaceTransform[1, t, s]").unwrap(), "s^(-1)");
  }

  // L[UnitStep[c t + b]] with a positive numeric slope c: the step sits at
  // t0 = -b/c. t0 <= 0 gives 1/s; t0 > 0 gives Exp[-t0 s]/s. HeavisideTheta
  // behaves the same. Verified against wolframscript.
  #[test]
  fn unit_step() {
    assert_eq!(
      interpret("LaplaceTransform[UnitStep[t], t, s]").unwrap(),
      "s^(-1)"
    );
    assert_eq!(
      interpret("LaplaceTransform[UnitStep[t - 1], t, s]").unwrap(),
      "1/(E^s*s)"
    );
    assert_eq!(
      interpret("LaplaceTransform[UnitStep[t - 2], t, s]").unwrap(),
      "1/(E^(2*s)*s)"
    );
    // A slope other than 1 shifts the delay to t0 = 1/2.
    assert_eq!(
      interpret("LaplaceTransform[UnitStep[2 t - 1], t, s]").unwrap(),
      "1/(E^(s/2)*s)"
    );
    // A step located at t0 <= 0 is 1 over all of [0, inf).
    assert_eq!(
      interpret("LaplaceTransform[UnitStep[t + 1], t, s]").unwrap(),
      "s^(-1)"
    );
    // HeavisideTheta transforms identically.
    assert_eq!(
      interpret("LaplaceTransform[HeavisideTheta[t - 1], t, s]").unwrap(),
      "1/(E^s*s)"
    );
    // Linearity: a constant multiple and an added term are handled.
    assert_eq!(
      interpret("LaplaceTransform[3 UnitStep[t - 1], t, s]").unwrap(),
      "3/(E^s*s)"
    );
    assert_eq!(
      interpret("LaplaceTransform[UnitStep[t - 1] + t, t, s]").unwrap(),
      "s^(-2) + 1/(E^s*s)"
    );
  }

  #[test]
  fn variable_t() {
    assert_eq!(interpret("LaplaceTransform[t, t, s]").unwrap(), "s^(-2)");
  }

  #[test]
  fn t_squared() {
    assert_eq!(interpret("LaplaceTransform[t^2, t, s]").unwrap(), "2/s^3");
  }

  #[test]
  fn t_cubed() {
    assert_eq!(interpret("LaplaceTransform[t^3, t, s]").unwrap(), "6/s^4");
  }

  #[test]
  fn sin_t() {
    assert_eq!(
      interpret("LaplaceTransform[Sin[t], t, s]").unwrap(),
      "(1 + s^2)^(-1)"
    );
  }

  #[test]
  fn cos_t() {
    assert_eq!(
      interpret("LaplaceTransform[Cos[t], t, s]").unwrap(),
      "s/(1 + s^2)"
    );
  }

  #[test]
  fn sin_3t() {
    assert_eq!(
      interpret("LaplaceTransform[Sin[3*t], t, s]").unwrap(),
      "3/(9 + s^2)"
    );
  }

  #[test]
  fn exp_neg_at() {
    assert_eq!(
      interpret("LaplaceTransform[Exp[-a*t], t, s]").unwrap(),
      "(a + s)^(-1)"
    );
  }

  #[test]
  fn exp_at() {
    assert_eq!(
      interpret("LaplaceTransform[Exp[a*t], t, s]").unwrap(),
      "(-a + s)^(-1)"
    );
  }

  #[test]
  fn linearity_sum() {
    assert_eq!(
      interpret("LaplaceTransform[3*t^2 + 2*Sin[t], t, s]").unwrap(),
      "6/s^3 + 2/(1 + s^2)"
    );
  }

  // s-shifting theorem: L[E^(c t) g(t), t, s] = (L[g])(s - c).
  #[test]
  fn s_shift_exponential_times_trig() {
    assert_eq!(
      interpret("LaplaceTransform[E^(-a t) Cos[b t], t, s]").unwrap(),
      "(a + s)/(b^2 + (a + s)^2)"
    );
    assert_eq!(
      interpret("LaplaceTransform[E^(-a t) Sin[b t], t, s]").unwrap(),
      "b/(b^2 + (a + s)^2)"
    );
    // Exponential times a power of t.
    assert_eq!(
      interpret("LaplaceTransform[E^(2 t) t, t, s]").unwrap(),
      "(-2 + s)^(-2)"
    );
    assert_eq!(
      interpret("LaplaceTransform[E^(-t) t^2, t, s]").unwrap(),
      "2/(1 + s)^3"
    );
    // The shift threads through linearity and a leading constant.
    assert_eq!(
      interpret("LaplaceTransform[E^(-t) (t + Sin[t]), t, s]").unwrap(),
      "(1 + s)^(-2) + (1 + (1 + s)^2)^(-1)"
    );
    assert_eq!(
      interpret("LaplaceTransform[3 E^(-t) Cos[t], t, s]").unwrap(),
      "(3*(1 + s))/(1 + (1 + s)^2)"
    );
  }

  #[test]
  fn constant_multiple() {
    assert_eq!(interpret("LaplaceTransform[5*t, t, s]").unwrap(), "5/s^2");
  }

  // Hyperbolic functions: L[Cosh[a t]] = s/(s^2 - a^2), L[Sinh[a t]] = a/(s^2 - a^2).
  #[test]
  fn cosh_t() {
    assert_eq!(
      interpret("LaplaceTransform[Cosh[t], t, s]").unwrap(),
      "s/(-1 + s^2)"
    );
  }

  #[test]
  fn sinh_t() {
    assert_eq!(
      interpret("LaplaceTransform[Sinh[t], t, s]").unwrap(),
      "(-1 + s^2)^(-1)"
    );
  }

  #[test]
  fn cosh_at() {
    assert_eq!(
      interpret("LaplaceTransform[Cosh[a*t], t, s]").unwrap(),
      "s/(-a^2 + s^2)"
    );
  }

  #[test]
  fn sinh_at() {
    assert_eq!(
      interpret("LaplaceTransform[Sinh[a*t], t, s]").unwrap(),
      "a/(-a^2 + s^2)"
    );
  }

  #[test]
  fn cosh_3t() {
    assert_eq!(
      interpret("LaplaceTransform[Cosh[3*t], t, s]").unwrap(),
      "s/(-9 + s^2)"
    );
  }

  // L[DiracDelta[t]] = 1.
  #[test]
  fn dirac_delta() {
    assert_eq!(
      interpret("LaplaceTransform[DiracDelta[t], t, s]").unwrap(),
      "1"
    );
  }

  #[test]
  fn bessel_j0() {
    assert_eq!(
      interpret("LaplaceTransform[BesselJ[0, t], t, s]").unwrap(),
      "1/Sqrt[1 + s^2]"
    );
  }

  #[test]
  fn bessel_j1() {
    assert_eq!(
      interpret("LaplaceTransform[BesselJ[1, t], t, s]").unwrap(),
      "1/(Sqrt[1 + s^2]*(s + Sqrt[1 + s^2]))"
    );
  }
}

mod grad {
  use super::*;

  #[test]
  fn basic_2d() {
    assert_eq!(
      interpret("Grad[x^2 + y^3, {x, y}]").unwrap(),
      "{2*x, 3*y^2}"
    );
  }

  #[test]
  fn basic_3d() {
    assert_eq!(
      interpret("Grad[x^2*y + y^2*z, {x, y, z}]").unwrap(),
      "{2*x*y, x^2 + 2*y*z, y^2}"
    );
  }

  #[test]
  fn trig() {
    assert_eq!(
      interpret("Grad[Sin[x]*Cos[y], {x, y}]").unwrap(),
      "{Cos[x]*Cos[y], -(Sin[x]*Sin[y])}"
    );
  }

  #[test]
  fn constant() {
    assert_eq!(interpret("Grad[5, {x, y}]").unwrap(), "{0, 0}");
  }

  #[test]
  fn single_variable() {
    assert_eq!(interpret("Grad[x^3, {x}]").unwrap(), "{3*x^2}");
  }

  // Grad[f, vars, "Coordinates"] applies orthogonal-curvilinear scale factors:
  // component i = (1/h_i) ∂f/∂x_i.
  #[test]
  fn polar() {
    assert_eq!(
      interpret(r#"Grad[r^2, {r, t}, "Polar"]"#).unwrap(),
      "{2*r, 0}"
    );
    // The 1/r factor on the angular component shows up here.
    assert_eq!(
      interpret(r#"Grad[r Cos[t], {r, t}, "Polar"]"#).unwrap(),
      "{Cos[t], -Sin[t]}"
    );
  }

  #[test]
  fn cylindrical() {
    assert_eq!(
      interpret(r#"Grad[r^2 z, {r, t, z}, "Cylindrical"]"#).unwrap(),
      "{2*r*z, 0, r^2}"
    );
  }

  #[test]
  fn spherical() {
    // r and theta components; the phi component is 0 here (f independent of p).
    assert_eq!(
      interpret(r#"Grad[r^2, {r, t, p}, "Spherical"]"#).unwrap(),
      "{2*r, 0, 0}"
    );
  }

  #[test]
  fn cartesian_named() {
    assert_eq!(
      interpret(r#"Grad[x^2, {x, y}, "Cartesian"]"#).unwrap(),
      "{2*x, 0}"
    );
  }

  // An unknown coordinate system stays unevaluated.
  #[test]
  fn unknown_coordinates_unevaluated() {
    assert_eq!(
      interpret(r#"Grad[r^2, {r, t}, "Bogus"]"#).unwrap(),
      "Grad[r^2, {r, t}, Bogus]"
    );
  }

  // For a vector field the derivative is the LAST index, so the result is the
  // Jacobian with row i = gradient of f_i: result[[i, j]] = D[f_i, x_j].
  #[test]
  fn vector_field_jacobian() {
    assert_eq!(
      interpret("Grad[{x y, x + y}, {x, y}]").unwrap(),
      "{{y, x}, {1, 1}}"
    );
    assert_eq!(
      interpret("Grad[{x^2 y, y^3}, {x, y}]").unwrap(),
      "{{2*x*y, x^2}, {0, 3*y^2}}"
    );
  }

  // A non-square Jacobian: a 2-component field over 3 variables is 2x3.
  #[test]
  fn vector_field_nonsquare() {
    assert_eq!(
      interpret("Grad[{x y z, x + y}, {x, y, z}]").unwrap(),
      "{{y*z, x*z, x*y}, {1, 1, 0}}"
    );
  }

  // A rank-2 field gains the derivative axis as the innermost dimension.
  #[test]
  fn rank_two_field() {
    assert_eq!(
      interpret("Grad[{{x y, x}, {y, x^2}}, {x, y}]").unwrap(),
      "{{{y, x}, {1, 0}}, {{0, 1}, {2*x, 0}}}"
    );
  }
}

mod recurrence_table {
  use super::*;

  // The equations may be joined with && instead of listed.
  #[test]
  fn conjunction_of_equations() {
    assert_eq!(
      interpret(
        "RecurrenceTable[(n + 1) (n - 2) y[n + 1] == n (n^2 - n - 1) y[n] - \
         (n - 1)^3 y[n - 1] && y[2] == 1 && y[3] == 1, y, {n, 2, 10}]"
      )
      .unwrap(),
      "{1, 1, 7/4, 5, 121/6, 103, 5041/8, 40321/9, 362881/10}"
    );
  }

  #[test]
  fn geometric() {
    assert_eq!(
      interpret(
        "RecurrenceTable[{a[n+1] == 2*a[n], a[1] == 1}, a, {n, 1, 10}]"
      )
      .unwrap(),
      "{1, 2, 4, 8, 16, 32, 64, 128, 256, 512}"
    );
  }

  #[test]
  fn fibonacci() {
    assert_eq!(
      interpret("RecurrenceTable[{a[n+1] == a[n] + a[n-1], a[1] == 1, a[2] == 1}, a, {n, 1, 8}]")
        .unwrap(),
      "{1, 1, 2, 3, 5, 8, 13, 21}"
    );
  }

  // An initial value given by another one (`r[1] == r[0]`) takes its
  // value. Left as the symbol `r[0.]`, every step nested the previous
  // expressions, and a 3000-step table never finished (Demonstration
  // ANonlinearModelForTheRingsOfSaturn).
  #[test]
  fn initial_value_referring_to_another() {
    assert_eq!(
      interpret(
        "{RecurrenceTable[{a[n+1] == a[n] + a[n-1], a[1] == 1, a[2] == a[1] + 1}, a, {n, 1, 6}], \
          RecurrenceTable[{a[n+1] == a[n] + b[n], b[n+1] == b[n], a[1] == b[1], b[1] == 2}, {a, b}, {n, 1, 4}]}"
      )
      .unwrap(),
      "{{1, 2, 3, 5, 8, 13}, {{2, 2}, {4, 2}, {6, 2}, {8, 2}}}"
    );
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "rt = RecurrenceTable[{r[n + 1] == 2 r[n] - r[n - 1] - 20 Cos[t[n]]/(r[n] - 185.7)^2, \
           t[n + 1] == t[n] + 2 Pi (185.7/r[n])^(3/2), r[0] == 70, r[1] == r[0], t[0] == 0}, \
           {r, t}, {n, 1, 3000}]; {Dimensions[rt], Round[rt[[2]], 10^-6]}"
      )
      .unwrap(),
      "{{3000, 2}, {70000643/1000000, 54297603/1000000}}"
    );
    assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
  }

  #[test]
  fn affine() {
    assert_eq!(
      interpret(
        "RecurrenceTable[{a[n] == 3*a[n-1] + 1, a[0] == 0}, a, {n, 0, 5}]"
      )
      .unwrap(),
      "{0, 1, 4, 13, 40, 121}"
    );
  }

  /// A coupled system: each function has its own recurrence, and the table
  /// lists one tuple per step. A Demonstration iterates a two-variable
  /// orbit-fractal this way; the whole form used to come back unevaluated.
  #[test]
  fn coupled_system() {
    assert_eq!(
      interpret(
        "RecurrenceTable[{a[i + 1] == a[i] + b[i], b[i + 1] == a[i], \
         a[1] == 1, b[1] == 1}, {a, b}, {i, 1, 8}]"
      )
      .unwrap(),
      "{{1, 1}, {2, 1}, {3, 2}, {5, 3}, {8, 5}, {13, 8}, {21, 13}, {34, 21}}"
    );
    // Both sides of `b[i + 1] == a[i]` look like a step of some function,
    // so the equation belongs to the side that steps furthest forward.
    assert_eq!(
      interpret(
        "RecurrenceTable[{u[k + 1] == 2 u[k] - v[k], v[k + 1] == u[k], \
         u[1] == 3, v[1] == 1}, {u, v}, {k, 1, 5}]"
      )
      .unwrap(),
      "{{3, 1}, {5, 3}, {7, 5}, {9, 7}, {11, 9}}"
    );
    // A single function named in a list still tabulates as tuples.
    assert_eq!(
      interpret(
        "RecurrenceTable[{p[i + 1] == p[i]/2, p[1] == 1.}, {p}, {i, 1, 4}]"
      )
      .unwrap(),
      "{{1.}, {0.5}, {0.25}, {0.125}}"
    );
  }

  /// A window that starts after the initial conditions is reached by
  /// stepping through the values in between: they carry the recurrence.
  #[test]
  fn window_after_the_initial_conditions() {
    assert_eq!(
      interpret(
        "RecurrenceTable[{q[i + 1] == q[i] + 1, q[1] == 0}, q, {i, 3, 6}]"
      )
      .unwrap(),
      "{2, 3, 4, 5}"
    );
    assert_eq!(
      interpret(
        "RecurrenceTable[{a[i + 1] == a[i] + b[i], b[i + 1] == a[i], \
         a[1] == 1, b[1] == 1}, {a, b}, {i, 3, 6}]"
      )
      .unwrap(),
      "{{3, 2}, {5, 3}, {8, 5}, {13, 8}}"
    );
  }

  #[test]
  fn unevaluated_bad_args() {
    assert_eq!(
      interpret("RecurrenceTable[x, y]").unwrap(),
      "RecurrenceTable[x, y]"
    );
  }

  // The two-element range spec {n, nmax} defaults nmin to 1.
  #[test]
  fn two_element_range_fibonacci() {
    assert_eq!(
      interpret(
        "RecurrenceTable[{a[n] == a[n-1] + a[n-2], a[1] == 1, a[2] == 1}, a, {n, 10}]"
      )
      .unwrap(),
      "{1, 1, 2, 3, 5, 8, 13, 21, 34, 55}"
    );
  }

  #[test]
  fn two_element_range_geometric() {
    assert_eq!(
      interpret("RecurrenceTable[{a[n] == 2*a[n-1], a[1] == 1}, a, {n, 6}]")
        .unwrap(),
      "{1, 2, 4, 8, 16, 32}"
    );
  }
}

mod inverse_laplace_transform {
  use super::*;

  /// Machine-precision complex poles (as a product of `1./(s - pole)`
  /// factors) used to stay unevaluated; they invert numerically now.
  #[test]
  fn machine_complex_pole_product() {
    let f = "InverseLaplaceTransform[1.*(1./(s - -1. - I*1.))*\
      (1./(s - -1. - I*(-1.)))*(1./(s - -2. - I*0.)), s, t]";
    assert_eq!(
      interpret(&format!("FreeQ[{f}, InverseLaplaceTransform]")).unwrap(),
      "True"
    );
    // (E^(-2 t) - E^(-t) Cos[t] + E^(-t) Sin[t])/2 at t = 1.3
    assert_eq!(
      interpret(&format!("Round[10^8 Re[{f} /. t -> 1.3]]")).unwrap(),
      "13198594"
    );
  }

  #[test]
  fn machine_poles_and_zeros_with_step_and_sine_inputs() {
    let f = "Times @@ (1./(s - {-1 + I, -1 - I, -2, -0.74 + 0.3 I, \
      -0.74 - 0.3 I})) * Times @@ (s - {0.41 + 0.5 I, 0.41 - 0.5 I, -0.16})";
    assert_eq!(
      interpret(&format!(
        "Table[Round[10^8 Re[InverseLaplaceTransform[in {f}, s, t] \
          /. t -> 1.3]], {{in, {{1., 1./s, 1./(s^2 + 1.)}}}}]"
      ))
      .unwrap(),
      "{-9439865, 906229, 3030957}"
    );
  }

  #[test]
  fn shifted_inverse_square_root() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/Sqrt[s + b], s, t]").unwrap(),
      "1/(E^(b*t)*Sqrt[Pi]*Sqrt[t])"
    );
  }

  #[test]
  fn fractional_power_of_s() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/s^(3/2), s, t]").unwrap(),
      "(2*Sqrt[t])/Sqrt[Pi]"
    );
  }

  #[test]
  fn log_over_s() {
    assert_eq!(
      interpret("InverseLaplaceTransform[Log[s]/s, s, t]").unwrap(),
      "-EulerGamma - Log[t]"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[a Log[b s]/s, s, t]").unwrap(),
      "a*(-EulerGamma + Log[b] - Log[t])"
    );
  }

  #[test]
  fn constant_one_over_s() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/s, s, t]").unwrap(),
      "1"
    );
  }

  #[test]
  fn one_over_s_squared() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/s^2, s, t]").unwrap(),
      "t"
    );
  }

  #[test]
  fn two_over_s_cubed() {
    assert_eq!(
      interpret("InverseLaplaceTransform[2/s^3, s, t]").unwrap(),
      "t^2"
    );
  }

  #[test]
  fn six_over_s_fourth() {
    assert_eq!(
      interpret("InverseLaplaceTransform[6/s^4, s, t]").unwrap(),
      "t^3"
    );
  }

  #[test]
  fn sin_t() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s^2 + 1), s, t]").unwrap(),
      "Sin[t]"
    );
  }

  #[test]
  fn cos_t() {
    assert_eq!(
      interpret("InverseLaplaceTransform[s/(s^2 + 1), s, t]").unwrap(),
      "Cos[t]"
    );
  }

  #[test]
  fn sin_at() {
    assert_eq!(
      interpret("InverseLaplaceTransform[a/(s^2 + a^2), s, t]").unwrap(),
      "Sin[a*t]"
    );
  }

  #[test]
  fn cos_at() {
    assert_eq!(
      interpret("InverseLaplaceTransform[s/(s^2 + a^2), s, t]").unwrap(),
      "Cos[a*t]"
    );
  }

  #[test]
  fn exp_at() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s - a), s, t]").unwrap(),
      "E^(a*t)"
    );
  }

  // Negative constant term gives the hyperbolic forms:
  //   1/(s^2 - a^2) -> Sinh[a t]/a,  s/(s^2 - a^2) -> Cosh[a t].
  // (Previously 1/(s^2 - 1) produced a malformed `--1*Sinh[t]`.)
  #[test]
  fn sinh_t() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s^2 - 1), s, t]").unwrap(),
      "Sinh[t]"
    );
  }

  #[test]
  fn cosh_t() {
    assert_eq!(
      interpret("InverseLaplaceTransform[s/(s^2 - 1), s, t]").unwrap(),
      "Cosh[t]"
    );
  }

  #[test]
  fn sinh_3t() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s^2 - 9), s, t]").unwrap(),
      "Sinh[3*t]/3"
    );
  }

  #[test]
  fn cosh_3t() {
    assert_eq!(
      interpret("InverseLaplaceTransform[s/(s^2 - 9), s, t]").unwrap(),
      "Cosh[3*t]"
    );
  }

  #[test]
  fn sinh_at_symbolic() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s^2 - a^2), s, t]").unwrap(),
      "Sinh[a*t]/a"
    );
  }

  #[test]
  fn cosh_at_symbolic() {
    assert_eq!(
      interpret("InverseLaplaceTransform[s/(s^2 - a^2), s, t]").unwrap(),
      "Cosh[a*t]"
    );
  }

  #[test]
  fn sinh_irrational() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s^2 - 2), s, t]").unwrap(),
      "Sinh[Sqrt[2]*t]/Sqrt[2]"
    );
  }

  #[test]
  fn exp_neg_at() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s + a), s, t]").unwrap(),
      "E^(-(a*t))"
    );
  }

  #[test]
  fn unevaluated_unknown() {
    assert_eq!(
      interpret("InverseLaplaceTransform[Log[s], s, t]").unwrap(),
      "InverseLaplaceTransform[Log[s], s, t]"
    );
  }

  // L^-1[c] = c DiracDelta[t] for an s-independent constant.
  #[test]
  fn constant_one_dirac() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1, s, t]").unwrap(),
      "DiracDelta[t]"
    );
  }

  #[test]
  fn constant_scaled_dirac() {
    assert_eq!(
      interpret("InverseLaplaceTransform[5, s, t]").unwrap(),
      "5*DiracDelta[t]"
    );
  }

  #[test]
  fn constant_symbol_dirac() {
    assert_eq!(
      interpret("InverseLaplaceTransform[a, s, t]").unwrap(),
      "a*DiracDelta[t]"
    );
  }

  // L^-1[E^(-c s)] = DiracDelta[t - c] (time shift).
  #[test]
  fn exp_shift_dirac() {
    assert_eq!(
      interpret("InverseLaplaceTransform[E^(-s), s, t]").unwrap(),
      "DiracDelta[-1 + t]"
    );
  }

  #[test]
  fn exp_shift_two_dirac() {
    assert_eq!(
      interpret("InverseLaplaceTransform[E^(-2 s), s, t]").unwrap(),
      "DiracDelta[-2 + t]"
    );
  }

  #[test]
  fn exp_shift_symbolic_dirac() {
    assert_eq!(
      interpret("InverseLaplaceTransform[E^(-a s), s, t]").unwrap(),
      "DiracDelta[-a + t]"
    );
  }

  #[test]
  fn exp_shift_scaled_dirac() {
    assert_eq!(
      interpret("InverseLaplaceTransform[3 E^(-2 s), s, t]").unwrap(),
      "3*DiracDelta[-2 + t]"
    );
  }

  // ─── Rational transfer functions ─────────────────────────────────────
  // A proper rational function with exact coefficients is inverted
  // exactly, off its partial-fraction decomposition; float coefficients
  // (a Manipulate slider's value substituted into a control-system
  // transfer function) keep the numeric residue sum.

  // Three distinct real poles: the textbook partial-fraction expansion of
  // 1/((s+1)(s+2)(s+3)) is (1/2)E^-t - E^-2t + (1/2)E^-3t, which regroups
  // into a factored polynomial in E^t — the form wolframscript prints.
  #[test]
  fn partial_fractions_three_real_poles() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/((s + 1)(s + 2)(s + 3)), s, t]")
        .unwrap(),
      "(-1 + E^t)^2/(2*E^(3*t))"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[1/((s + 1)(s + 2)), s, t]").unwrap(),
      "(-1 + E^t)/E^(2*t)"
    );
    assert_eq!(
      interpret(
        "InverseLaplaceTransform[1/((s + 1)(s + 2)(s + 3)(s + 4)), s, t]"
      )
      .unwrap(),
      "(-1 + E^t)^3/(6*E^(4*t))"
    );
    // A numerator of its own (a zero at s = -3/2, not just a gain).
    assert_eq!(
      interpret("InverseLaplaceTransform[(2 s + 3)/((s + 1)(s + 4)), s, t]")
        .unwrap(),
      "(5 + E^(3*t))/(3*E^(4*t))"
    );
  }

  // Float coefficients stay on the numeric residue path.
  #[test]
  fn partial_fractions_machine_number_poles() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/((s + 1.5)(s + 2.5)), s, t]")
        .unwrap(),
      "-1./E^(2.5*t) + 1./E^(1.5*t)"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[s/(s + 1.5), s, t]").unwrap(),
      "-1.5/E^(1.5*t) + 1.*DiracDelta[t]"
    );
  }

  // An improper fraction keeps a polynomial part, and `L^-1[s^k]` is the
  // k-th derivative of DiracDelta. (The `Plus` order of a `Derivative`
  // term differs from wolframscript's — see conformance_gaps.md.)
  #[test]
  fn improper_fraction_gives_dirac_delta_derivatives() {
    assert_eq!(
      interpret("InverseLaplaceTransform[s, s, t]").unwrap(),
      "Derivative[1][DiracDelta][t]"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[s^2, s, t]").unwrap(),
      "Derivative[2][DiracDelta][t]"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[s/(s + 1), s, t]").unwrap(),
      "-E^(-t) + DiracDelta[t]"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[(s + 1)/(s + 1), s, t]").unwrap(),
      "DiracDelta[t]"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[s^2/(s + 1), s, t]").unwrap(),
      "E^(-t) - DiracDelta[t] + Derivative[1][DiracDelta][t]"
    );
  }

  // A real pole at s = 0 plus a complex-conjugate pair (-1 ± 2 I) from
  // s^2 + 2 s + 5: the real pole contributes a constant, the pair an
  // exponentially damped oscillation. (wolframscript prints the same
  // function as a sum of complex exponentials — see
  // tests/cli/comparison/mathematica/conformance_gaps.md.)
  #[test]
  fn partial_fractions_real_and_complex_poles() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s^3 + 2 s^2 + 5 s), s, t]")
        .unwrap(),
      "(2*E^t - 2*Cos[2*t] - Sin[2*t])/(10*E^t)"
    );
  }

  // An irreducible quadratic with irrational real roots inverts to the
  // hyperbolic counterpart of the oscillating case.
  #[test]
  fn partial_fractions_irrational_real_poles() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s^2 - 2), s, t]").unwrap(),
      "Sinh[Sqrt[2]*t]/Sqrt[2]"
    );
  }

  // A repeated pole contributes the `t^(k-1) E^(r t)/(k-1)!` terms a
  // simple-pole residue sum doesn't produce.
  #[test]
  fn partial_fractions_repeated_pole() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s + 1)^3, s, t]").unwrap(),
      "t^2/(2*E^t)"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[1/((s + 1)^2 (s + 2)), s, t]")
        .unwrap(),
      "(1 + E^t*(-1 + t))/E^(2*t)"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s^2 (s + 1)), s, t]").unwrap(),
      "-1 + E^(-t) + t"
    );
  }

  // At t = 0 the three-real-pole case above must reproduce the exact
  // partial-fraction coefficients (1/2 - 1 + 1/2 = 0), a quick numeric
  // sanity check independent of the exact printed form.
  #[test]
  fn partial_fractions_value_at_zero() {
    assert_eq!(
      interpret(
        "Chop[InverseLaplaceTransform[1/((s + 1)(s + 2)(s + 3)), s, t] \
         /. t -> 0]"
      )
      .unwrap(),
      "0"
    );
  }

  // ─── Two-variable InverseLaplaceTransform ───────────────────────────
  // wolframscript:
  //   InverseLaplaceTransform[1/(p*q), {p, q}, {x, y}]      -> 1
  //   InverseLaplaceTransform[1/(p + q), {p, q}, {x, y}]    -> DiracDelta[-x + y]
  //   InverseLaplaceTransform[1/(1 + p*q), {p, q}, {x, y}]  -> BesselJ[0, 2*Sqrt[x]*Sqrt[y]]
  //   InverseLaplaceTransform[1/Sqrt[1 + p*q], {p, q}, {x, y}]
  //     -> Cosh[2*Sqrt[-(x*y)]]/(Pi*Sqrt[x]*Sqrt[y])
  //
  // These follow Efros's theorem: L^-1_{p,q}[F(p*q)] involves f(τ) (the
  // 1-var inverse transform of F) convolved with J_0(2*Sqrt[x*y*τ])
  // over τ. We pattern-match the specific F(p*q) shapes Wolfram lists
  // as canonical examples.

  #[test]
  fn two_var_product_reciprocal() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(p*q), {p, q}, {x, y}]").unwrap(),
      "1"
    );
  }

  #[test]
  fn two_var_sum_reciprocal() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(p + q), {p, q}, {x, y}]").unwrap(),
      "DiracDelta[-x + y]"
    );
  }

  #[test]
  fn two_var_one_plus_pq_reciprocal() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(1 + p*q), {p, q}, {x, y}]")
        .unwrap(),
      "BesselJ[0, 2*Sqrt[x]*Sqrt[y]]"
    );
  }

  #[test]
  fn two_var_sqrt_one_plus_pq_reciprocal() {
    // Audit case: previously returned unevaluated.
    assert_eq!(
      interpret("InverseLaplaceTransform[1/Sqrt[1 + p*q], {p, q}, {x, y}]")
        .unwrap(),
      "Cosh[2*Sqrt[-(x*y)]]/(Pi*Sqrt[x]*Sqrt[y])"
    );
  }

  // Unknown 2-var input stays unevaluated.
  #[test]
  fn two_var_unevaluated_unknown() {
    assert_eq!(
      interpret("InverseLaplaceTransform[Log[1 + p*q], {p, q}, {x, y}]")
        .unwrap(),
      "InverseLaplaceTransform[Log[1 + p*q], {p, q}, {x, y}]"
    );
  }

  // L^-1[1/Sqrt[s^2 + a^2]] = BesselJ[0, a*t] and its hyperbolic counterpart
  // L^-1[1/Sqrt[s^2 - a^2]] = BesselI[0, a*t].
  #[test]
  fn bessel_j_at_symbolic() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/Sqrt[s^2 + a^2], s, t]").unwrap(),
      "BesselJ[0, a*t]"
    );
  }

  #[test]
  fn bessel_j_at_numeric_constant() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/Sqrt[s^2 + 4], s, t]").unwrap(),
      "BesselJ[0, 2*t]"
    );
  }

  #[test]
  fn bessel_j_irrational() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/Sqrt[s^2 + 2], s, t]").unwrap(),
      "BesselJ[0, Sqrt[2]*t]"
    );
  }

  #[test]
  fn bessel_i_at_symbolic() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/Sqrt[s^2 - a^2], s, t]").unwrap(),
      "BesselI[0, a*t]"
    );
  }

  // A third argument that is not a plain symbol names the point the inverse
  // transform is taken at, so the result comes back evaluated there.
  #[test]
  fn third_argument_number() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s + 1), s, 2.]").unwrap(),
      interpret("E^-2.").unwrap()
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[1/Sqrt[s^2 + 1], s, 1.5]").unwrap(),
      interpret("BesselJ[0, 1.5]").unwrap()
    );
  }

  #[test]
  fn third_argument_expression() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s + 1), s, 2 u]").unwrap(),
      "E^(-2*u)"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s^2 + 1), s, 2 u]").unwrap(),
      "Sin[2*u]"
    );
  }

  // An unrecognized transform stays unevaluated with the original third
  // argument rather than leaking the internal placeholder variable.
  #[test]
  fn third_argument_expression_unevaluated() {
    assert_eq!(
      interpret("InverseLaplaceTransform[Sqrt[s], s, 1.]").unwrap(),
      "InverseLaplaceTransform[Sqrt[s], s, 1.]"
    );
  }

  // A rational function with symbolic coefficients is split with Apart and
  // inverted term by term.
  #[test]
  fn symbolic_coefficients_via_apart() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s (s^2 + a^2)), s, t]").unwrap(),
      "(1 - Cos[a*t])/a^2"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s (s^2 + Pi^2)), s, t]").unwrap(),
      "(1 - Cos[Pi*t])/Pi^2"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s (s + Pi)), s, t]").unwrap(),
      "(1 - E^(-(Pi*t)))/Pi"
    );
    // The common symbolic factor comes out at its lowest power; a numeric
    // one stays in the terms.
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s^2 (s^2 + a^2)), s, t]").unwrap(),
      "(a*t - Sin[a*t])/a^3"
    );
    assert_eq!(
      interpret("InverseLaplaceTransform[1/(s (s + 2)), s, t]").unwrap(),
      "1/2 - 1/(2*E^(2*t))"
    );
  }

  // The second shift theorem applies to a symbolic-coefficient rational
  // factor as well.
  #[test]
  fn time_shift_with_symbolic_coefficients() {
    assert_eq!(
      interpret(
        "InverseLaplaceTransform[Exp[-2 s]/(s (s^2 + a^2)), s, t] /. \
         {a -> 3, t -> 5} // Simplify"
      )
      .unwrap(),
      "(1 - Cos[9])/9"
    );
  }

  // Linearity over a sum whose terms carry different time shifts:
  // a finite square wave built from step functions.
  #[test]
  fn sum_of_time_shifted_terms() {
    assert_eq!(
      interpret("InverseLaplaceTransform[1/s - Exp[-2 s]/s, s, t]").unwrap(),
      "1 - HeavisideTheta[-2 + t]"
    );
    assert_eq!(
      interpret(
        "InverseLaplaceTransform[Sum[(-1)^i Exp[-i s]/s, {i, 0, 3}], s, t]"
      )
      .unwrap(),
      "1 - HeavisideTheta[-3 + t] + HeavisideTheta[-2 + t] - \
       HeavisideTheta[-1 + t]"
    );
    // Value check of the response to that square wave at t = 5/2.
    assert_eq!(
      interpret(
        "InverseLaplaceTransform[Sum[(-1)^i Exp[-i s]/(s (s^2 + Pi^2)), \
         {i, 0, 3}], s, t] /. t -> 5/2 // Simplify"
      )
      .unwrap(),
      "Pi^(-2)"
    );
  }
}

mod laplacian {
  use super::*;

  #[test]
  fn laplacian_2d() {
    assert_eq!(interpret("Laplacian[x^2 + y^2, {x, y}]").unwrap(), "4");
  }

  #[test]
  fn laplacian_3d() {
    assert_eq!(
      interpret("Laplacian[x^2*y + z^3, {x, y, z}]").unwrap(),
      "2*y + 6*z"
    );
  }

  #[test]
  fn laplacian_harmonic() {
    // x^2 - y^2 is harmonic (Laplacian = 0)
    assert_eq!(interpret("Laplacian[x^2 - y^2, {x, y}]").unwrap(), "0");
  }

  #[test]
  fn laplacian_single_var() {
    assert_eq!(interpret("Laplacian[x^3, {x}]").unwrap(), "6*x");
  }

  // Laplacian[f, vars, "Coordinates"] uses orthogonal-curvilinear scale
  // factors: Lap f = (1/J) Σ ∂/∂x_i((J/h_i²) ∂f/∂x_i).
  #[test]
  fn laplacian_polar() {
    assert_eq!(
      interpret(r#"Laplacian[r^2, {r, t}, "Polar"]"#).unwrap(),
      "4"
    );
    // Log[r] is harmonic in 2D.
    assert_eq!(
      interpret(r#"Laplacian[Log[r], {r, t}, "Polar"]"#).unwrap(),
      "0"
    );
  }

  #[test]
  fn laplacian_cylindrical() {
    assert_eq!(
      interpret(r#"Laplacian[r^2, {r, t, z}, "Cylindrical"]"#).unwrap(),
      "4"
    );
  }

  #[test]
  fn laplacian_spherical() {
    // 1/r is harmonic in 3D.
    assert_eq!(
      interpret(r#"Laplacian[1/r, {r, t, p}, "Spherical"]"#).unwrap(),
      "0"
    );
    assert_eq!(
      interpret(r#"Laplacian[r^3, {r, t, p}, "Spherical"]"#).unwrap(),
      "12*r"
    );
  }

  #[test]
  fn laplacian_unknown_coordinates_unevaluated() {
    assert_eq!(
      interpret(r#"Laplacian[r^2, {r, t}, "Bogus"]"#).unwrap(),
      "Laplacian[r^2, {r, t}, Bogus]"
    );
  }
}

mod div {
  use super::*;

  #[test]
  fn div_3d() {
    assert_eq!(
      interpret("Div[{x^2, y^2, z^2}, {x, y, z}]").unwrap(),
      "2*x + 2*y + 2*z"
    );
  }

  #[test]
  fn div_2d() {
    assert_eq!(interpret("Div[{x*y, x + y}, {x, y}]").unwrap(), "1 + y");
  }

  #[test]
  fn div_constant_field() {
    assert_eq!(interpret("Div[{1, 2, 3}, {x, y, z}]").unwrap(), "0");
  }

  // Div[F, vars, "Coordinates"] uses orthogonal-curvilinear scale factors:
  // Div F = (1/J) Σ ∂/∂x_i((J/h_i) F_i).
  #[test]
  fn div_polar() {
    assert_eq!(interpret(r#"Div[{r, 0}, {r, t}, "Polar"]"#).unwrap(), "2");
    assert_eq!(interpret(r#"Div[{1/r, 0}, {r, t}, "Polar"]"#).unwrap(), "0");
  }

  #[test]
  fn div_cylindrical() {
    assert_eq!(
      interpret(r#"Div[{r, 0, z}, {r, t, z}, "Cylindrical"]"#).unwrap(),
      "3"
    );
  }

  #[test]
  fn div_spherical() {
    assert_eq!(
      interpret(r#"Div[{r, 0, 0}, {r, t, p}, "Spherical"]"#).unwrap(),
      "3"
    );
  }

  #[test]
  fn div_unknown_coordinates_unevaluated() {
    assert_eq!(
      interpret(r#"Div[{r, 0}, {r, t}, "Bogus"]"#).unwrap(),
      "Div[{r, 0}, {r, t}, Bogus]"
    );
  }

  // Div contracts the LAST index, so for a rank-2 tensor T the result is the
  // vector result[[i]] = Sum_j D[T[[i, j]], x_j] (divergence of each row).
  #[test]
  fn rank_two_tensor() {
    assert_eq!(
      interpret("Div[{{x, y}, {z, w}}, {x, y}]").unwrap(),
      "{2, 0}"
    );
  }

  // A non-square tensor: a 3x2 field over 2 variables yields a length-3 vector.
  #[test]
  fn nonsquare_tensor() {
    assert_eq!(
      interpret("Div[{{x, y}, {z, w}, {a, b}}, {x, y}]").unwrap(),
      "{2, 0, 0}"
    );
  }

  // Rank-3 tensor: the divergence is taken over the innermost index.
  #[test]
  fn rank_three_tensor() {
    assert_eq!(
      interpret("Div[{{{x, y}, {z, x}}, {{y, z}, {x, y}}}, {x, y}]").unwrap(),
      "{{2, 0}, {0, 2}}"
    );
  }
}

mod curl {
  use super::*;

  // The well-defined low-rank forms: scalar in 2D, vector in 2D (scalar
  // result), and vector in 3D (vector result).
  #[test]
  fn scalar_2d() {
    assert_eq!(interpret("Curl[x^2, {x, y}]").unwrap(), "{0, 2*x}");
  }

  #[test]
  fn vector_2d() {
    assert_eq!(interpret("Curl[{-y, x}, {x, y}]").unwrap(), "2");
    assert_eq!(interpret("Curl[{x, y}, {x, y}]").unwrap(), "0");
  }

  #[test]
  fn vector_3d() {
    assert_eq!(
      interpret("Curl[{x^2 y, y^2 z, z^2 x}, {x, y, z}]").unwrap(),
      "{-y^2, -z^2, -x^2}"
    );
  }

  // A rank-2 tensor in dimension 2 has no curl (rank >= dimension): Curl stays
  // unevaluated (wolframscript emits Curl::hrank). Previously Woxi treated the
  // rows as scalars and returned a bogus {0, -1}.
  #[test]
  fn rank_too_high_unevaluated() {
    assert_eq!(
      interpret("Curl[{{x, y}, {z, w}}, {x, y}]").unwrap(),
      "Curl[{{x, y}, {z, w}}, {x, y}]"
    );
  }

  // A vector whose length differs from the variable count has no curl
  // (wolframscript emits Curl::ndimv).
  #[test]
  fn vector_dimension_mismatch_unevaluated() {
    assert_eq!(
      interpret("Curl[{x, y, z}, {x, y}]").unwrap(),
      "Curl[{x, y, z}, {x, y}]"
    );
    assert_eq!(
      interpret("Curl[{a, b}, {x, y, z}]").unwrap(),
      "Curl[{a, b}, {x, y, z}]"
    );
  }

  // A tensor whose dimensions do not match the space dimension has no curl
  // (wolframscript emits Curl::ndimt).
  #[test]
  fn tensor_dimension_mismatch_unevaluated() {
    assert_eq!(
      interpret("Curl[{{x, y}, {z, w}}, {x, y, z}]").unwrap(),
      "Curl[{{x, y}, {z, w}}, {x, y, z}]"
    );
  }
}

mod dsolve_value {
  use super::*;

  #[test]
  fn simple_ode() {
    assert_eq!(
      interpret("DSolveValue[y'[x] == y[x], y[x], x]").unwrap(),
      "E^x*C[1]"
    );
  }

  #[test]
  fn second_order() {
    assert_eq!(
      interpret("DSolveValue[y''[x] + y[x] == 0, y[x], x]").unwrap(),
      "C[1]*Cos[x] + C[2]*Sin[x]"
    );
  }
}

mod ndsolve_value {
  use super::*;

  #[test]
  fn returns_interpolating_function() {
    let result =
      interpret("NDSolveValue[{y'[x] == -y[x], y[0] == 1}, y, {x, 0, 10}]")
        .unwrap();
    assert!(
      result.contains("InterpolatingFunction"),
      "Expected InterpolatingFunction, got: {result}"
    );
  }

  #[test]
  fn can_evaluate() {
    let result = interpret(
      "f = NDSolveValue[{y'[x] == -y[x], y[0] == 1}, y, {x, 0, 10}]; f[0]",
    )
    .unwrap();
    assert_eq!(result, "1.");
  }

  /// An equation the numeric solver can't handle (here one with no initial
  /// condition to start from) stays unevaluated under its own head — it used
  /// to come back as the `NDSolve` that `NDSolveValue` delegates to.
  #[test]
  fn unsolvable_keeps_its_own_head() {
    assert_eq!(
      interpret("NDSolveValue[{y'[x] == Sin[y[x]^2 + x]}, y, {x, 0, 1}]")
        .unwrap(),
      "NDSolveValue[{Derivative[1][y][x] == Sin[x + y[x]^2]}, y, {x, 0, 1}]"
    );
  }
}

mod dsolve_value_unevaluated {
  use super::*;

  /// Same for the symbolic solver: `DSolveValue` must not report itself as
  /// `DSolve` when it leaves an equation unsolved.
  #[test]
  fn unsolvable_keeps_its_own_head() {
    assert_eq!(
      interpret("DSolveValue[y'[x] == Sin[y[x]^2 + x], y, x]").unwrap(),
      "DSolveValue[Derivative[1][y][x] == Sin[x + y[x]^2], y, x]"
    );
  }
}

/// A homogeneous second-order PDE with constant coefficients has one
/// arbitrary function per characteristic slope — the roots of
/// `a λ² + b λ + c`, in the order their reciprocals take canonically.
mod second_order_constant_pde {
  use super::*;

  #[test]
  fn laplace_equation() {
    assert_eq!(
      interpret(
        "DSolveValue[D[u[x, y], x, x] + D[u[x, y], y, y] == 0, u, {x, y}]"
      )
      .unwrap(),
      "Function[{x, y}, C[1][I*x + y] + C[2][-I*x + y]]"
    );
    // The rule forms report the same body.
    assert_eq!(
      interpret(
        "DSolve[D[u[x, y], x, x] + D[u[x, y], y, y] == 0, u[x, y], {x, y}]"
      )
      .unwrap(),
      "{{u[x, y] -> C[1][I*x + y] + C[2][-I*x + y]}}"
    );
  }

  #[test]
  fn real_and_rational_slopes() {
    assert_eq!(
      interpret(
        "DSolveValue[D[u[x, y], x, x] - D[u[x, y], y, y] == 0, u, {x, y}]"
      )
      .unwrap(),
      "Function[{x, y}, C[1][-x + y] + C[2][x + y]]"
    );
    assert_eq!(
      interpret(
        "DSolveValue[D[u[x, y], x, x] - 5*D[D[u[x, y], x], y] + \
         6*D[u[x, y], y, y] == 0, u, {x, y}]"
      )
      .unwrap(),
      "Function[{x, y}, C[1][3*x + y] + C[2][2*x + y]]"
    );
    assert_eq!(
      interpret(
        "DSolveValue[4*D[u[x, y], x, x] - D[u[x, y], y, y] == 0, u, {x, y}]"
      )
      .unwrap(),
      "Function[{x, y}, C[1][-1/2*x + y] + C[2][x/2 + y]]"
    );
  }

  /// A repeated slope: the second solution picks up a factor of `x`.
  #[test]
  fn repeated_root() {
    assert_eq!(
      interpret(
        "DSolveValue[D[u[x, y], x, x] + 4*D[D[u[x, y], x], y] + \
         4*D[u[x, y], y, y] == 0, u, {x, y}]"
      )
      .unwrap(),
      "Function[{x, y}, C[1][-2*x + y] + x*C[2][-2*x + y]]"
    );
  }

  /// The coefficients have to be constants for the characteristic slopes to
  /// be constants; a variable one leaves the equation unsolved, as it does
  /// in wolframscript.
  #[test]
  fn a_variable_coefficient_is_not_handled() {
    assert_eq!(
      interpret(
        "DSolveValue[x*D[u[x, y], x, x] + D[u[x, y], y, y] == 0, u, {x, y}]"
      )
      .unwrap(),
      "DSolveValue[Derivative[0, 2][u][x, y] + x*Derivative[2, 0][u][x, y] \
       == 0, u, {x, y}]"
    );
  }
}

mod wronskian {
  use super::*;

  #[test]
  fn sin_cos() {
    assert_eq!(interpret("Wronskian[{Sin[x], Cos[x]}, x]").unwrap(), "-1");
  }

  #[test]
  fn polynomials() {
    assert_eq!(interpret("Wronskian[{1, x, x^2}, x]").unwrap(), "2");
  }

  #[test]
  fn exponentials() {
    assert_eq!(
      interpret("Wronskian[{E^x, E^(2*x)}, x]").unwrap(),
      "E^(3*x)"
    );
  }
}

// Series[f, {x, Infinity, n}] expands in powers of 1/x. All values verified
// against wolframscript.
mod series_at_infinity {
  use super::*;

  #[test]
  fn rational_functions() {
    assert_eq!(
      interpret("Series[1/(1 + x), {x, Infinity, 3}]").unwrap(),
      "SeriesData[x, Infinity, {1, -1, 1}, 1, 4, 1]"
    );
    assert_eq!(
      interpret("Series[1/x, {x, Infinity, 1}]").unwrap(),
      "SeriesData[x, Infinity, {1}, 1, 2, 1]"
    );
    assert_eq!(
      interpret("Series[x/(x + 1), {x, Infinity, 2}]").unwrap(),
      "SeriesData[x, Infinity, {1, -1, 1}, 0, 3, 1]"
    );
    // A nested reciprocal has to be cleared before expanding.
    assert_eq!(
      interpret("Series[(x + 1)/x, {x, Infinity, 2}]").unwrap(),
      "SeriesData[x, Infinity, {1, 1}, 0, 3, 1]"
    );
    assert_eq!(
      interpret("Series[1/(x^2 + 1), {x, Infinity, 4}]").unwrap(),
      "SeriesData[x, Infinity, {1, 0, -1}, 2, 5, 1]"
    );
  }

  // A term of positive degree keeps its place, so nmin goes negative.
  #[test]
  fn positive_powers() {
    assert_eq!(
      interpret("Series[x^2, {x, Infinity, 2}]").unwrap(),
      "SeriesData[x, Infinity, {1}, -2, 3, 1]"
    );
  }

  // Algebraic (non-rational) expressions previously failed here with an
  // Infinity::indet error; the reciprocal substitution handles them.
  #[test]
  fn algebraic_expressions() {
    assert_eq!(
      interpret("Series[Sqrt[x^2 + 1], {x, Infinity, 2}]").unwrap(),
      "SeriesData[x, Infinity, {1, 0, 1/2}, -1, 3, 1]"
    );
    assert_eq!(
      interpret("Series[Sqrt[x^2 - 1], {x, Infinity, 3}]").unwrap(),
      "SeriesData[x, Infinity, {1, 0, -1/2, 0, -1/8}, -1, 4, 1]"
    );
    assert_eq!(
      interpret("Series[(x^3 + 1)^(1/3), {x, Infinity, 2}]").unwrap(),
      "SeriesData[x, Infinity, {1, 0, 0, 1/3}, -1, 3, 1]"
    );
    // Half-integer powers give a fractional step, recorded as the denominator.
    assert_eq!(
      interpret("Series[Sqrt[x + 1], {x, Infinity, 2}]").unwrap(),
      "SeriesData[x, Infinity, {1, 0, 1/2, 0, -1/8}, -1, 5, 2]"
    );
    assert_eq!(
      interpret("Series[1/Sqrt[x], {x, Infinity, 2}]").unwrap(),
      "SeriesData[x, Infinity, {1}, 1, 5, 2]"
    );
  }

  #[test]
  fn normal_gives_the_polynomial_in_one_over_x() {
    assert_eq!(
      interpret("Normal[Series[1/(1 + x), {x, Infinity, 3}]]").unwrap(),
      "x^(-3) - x^(-2) + x^(-1)"
    );
    assert_eq!(
      interpret("Normal[Series[x/(x + 1), {x, Infinity, 2}]]").unwrap(),
      "1 + x^(-2) - x^(-1)"
    );
    assert_eq!(
      interpret("Normal[Series[(2 x + 1)/(x - 1), {x, Infinity, 2}]]").unwrap(),
      "2 + 3/x^2 + 3/x"
    );
    assert_eq!(
      interpret("Normal[Series[Sqrt[x^2 + 1], {x, Infinity, 2}]]").unwrap(),
      "1/(2*x) + x"
    );
  }

  // The special-cased asymptotic expansions still take precedence.
  #[test]
  fn asymptotic_special_cases_still_apply() {
    assert!(
      interpret("Series[ExpIntegralEi[x], {x, Infinity, 6}]")
        .unwrap()
        .starts_with("E^x*("),
      "the ExpIntegralEi asymptotic expansion should still be used"
    );
  }
}

mod series_coefficient {
  use super::*;

  #[test]
  fn geometric_series() {
    assert_eq!(
      interpret("SeriesCoefficient[1/(1-x), {x, 0, 5}]").unwrap(),
      "1"
    );
  }

  #[test]
  fn exp_coefficient() {
    assert_eq!(
      interpret("SeriesCoefficient[Exp[x], {x, 0, 3}]").unwrap(),
      "1/6"
    );
  }

  #[test]
  fn sin_coefficient() {
    assert_eq!(
      interpret("SeriesCoefficient[Sin[x], {x, 0, 5}]").unwrap(),
      "1/120"
    );
  }

  #[test]
  fn log_coefficient() {
    assert_eq!(
      interpret("SeriesCoefficient[Log[1+x], {x, 0, 4}]").unwrap(),
      "-1/4"
    );
  }

  #[test]
  fn zero_coefficient() {
    // Sin has no even-order terms
    assert_eq!(
      interpret("SeriesCoefficient[Sin[x], {x, 0, 4}]").unwrap(),
      "0"
    );
  }

  #[test]
  fn linear_polynomial_degree_two() {
    // 2x is a polynomial of degree 1; the degree-2 coefficient is 0.
    assert_eq!(interpret("SeriesCoefficient[2x, {x, 0, 2}]").unwrap(), "0");
  }

  #[test]
  fn exp_sin_fourth_coefficient() {
    // Exp[Sin[x]] = 1 + x + x^2/2 - x^4/8 - ... — degree-4 coefficient is -1/8.
    assert_eq!(
      interpret("SeriesCoefficient[Exp[Sin[x]], {x, 0, 4}]").unwrap(),
      "-1/8"
    );
  }

  // SeriesCoefficient[SeriesData[...], q] — query a SeriesData directly
  // with an integer or rational exponent. `q * den` indexes into the
  // stored coefficient list after subtracting nmin. Regression for the
  // mathics calculus.py SeriesCoefficient doctests.
  #[test]
  fn seriesdata_rational_exponent_in_range() {
    // Table[i^2, {i, 10}] = {1, 4, 9, ..., 100}. 14/3 * 3 = 14; idx =
    // 14 - 7 = 7; coeffs[7] = 64.
    assert_eq!(
      interpret(
        "SeriesCoefficient[\
         SeriesData[x, c, Table[i^2, {i, 10}], 7, 17, 3], \
         14/3]"
      )
      .unwrap(),
      "64"
    );
  }

  #[test]
  fn seriesdata_rational_exponent_below_range() {
    // 6/3 * 3 = 6 < nmin (7), so the series has no term there.
    assert_eq!(
      interpret(
        "SeriesCoefficient[\
         SeriesData[x, c, Table[i^2, {i, 10}], 7, 17, 3], \
         6/3]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn seriesdata_rational_exponent_beyond_tracked_range() {
    // 17/3 * 3 = 17; idx = 17 - 7 = 10, but coeffs only has 10 entries
    // (indices 0..9). The coefficient is past the tracked range so we
    // don't know it → Indeterminate, not 0.
    assert_eq!(
      interpret(
        "SeriesCoefficient[\
         SeriesData[x, c, Table[i^2, {i, 10}], 7, 17, 3], \
         17/3]"
      )
      .unwrap(),
      "Indeterminate"
    );
  }

  // SeriesCoefficient[series, {x, x0, n}] — the {x, x0, n} spec also works
  // when the first argument is an already-computed SeriesData, using n as
  // the exponent.
  #[test]
  fn seriesdata_with_spec_form() {
    assert_eq!(
      interpret("SeriesCoefficient[Series[Exp[x], {x, 0, 10}], {x, 0, 5}]")
        .unwrap(),
      "1/120"
    );
    assert_eq!(
      interpret("SeriesCoefficient[Series[Sin[x], {x, 0, 10}], {x, 0, 3}]")
        .unwrap(),
      "-1/6"
    );
    // Even-order Sine coefficient is 0.
    assert_eq!(
      interpret("SeriesCoefficient[Series[Sin[x], {x, 0, 10}], {x, 0, 2}]")
        .unwrap(),
      "0"
    );
    assert_eq!(
      interpret("SeriesCoefficient[Series[Exp[x], {x, 0, 10}], {x, 0, 0}]")
        .unwrap(),
      "1"
    );
  }

  // A symbolic index returns the general term as a Piecewise for the
  // recognized standard Maclaurin series.
  #[test]
  fn symbolic_index_exp() {
    assert_eq!(
      interpret("SeriesCoefficient[Exp[x], {x, 0, n}]").unwrap(),
      "Piecewise[{{n!^(-1), n >= 0}}, 0]"
    );
    assert_eq!(
      interpret("SeriesCoefficient[Exp[2 x], {x, 0, n}]").unwrap(),
      "Piecewise[{{2^n/n!, n >= 0}}, 0]"
    );
    assert_eq!(
      interpret("SeriesCoefficient[Exp[-x], {x, 0, n}]").unwrap(),
      "Piecewise[{{(-1)^n/n!, n >= 0}}, 0]"
    );
    assert_eq!(
      interpret("SeriesCoefficient[Exp[a x], {x, 0, n}]").unwrap(),
      "Piecewise[{{a^n/n!, n >= 0}}, 0]"
    );
  }

  #[test]
  fn symbolic_index_geometric() {
    assert_eq!(
      interpret("SeriesCoefficient[1/(1 - x), {x, 0, n}]").unwrap(),
      "Piecewise[{{1, n >= 0}}, 0]"
    );
    assert_eq!(
      interpret("SeriesCoefficient[1/(1 - 2 x), {x, 0, n}]").unwrap(),
      "Piecewise[{{2^n, n >= 0}}, 0]"
    );
    // Higher powers give the polynomial binomial term over a common denominator.
    assert_eq!(
      interpret("SeriesCoefficient[1/(1 - x)^2, {x, 0, n}]").unwrap(),
      "Piecewise[{{1 + n, n >= 0}}, 0]"
    );
    assert_eq!(
      interpret("SeriesCoefficient[1/(1 - x)^3, {x, 0, n}]").unwrap(),
      "Piecewise[{{(2 + 3*n + n^2)/2, n >= 0}}, 0]"
    );
    assert_eq!(
      interpret("SeriesCoefficient[1/(1 - 2 x)^2, {x, 0, n}]").unwrap(),
      "Piecewise[{{2^n*(1 + n), n >= 0}}, 0]"
    );
  }

  #[test]
  fn symbolic_index_hyperbolic() {
    assert_eq!(
      interpret("SeriesCoefficient[Cosh[x], {x, 0, n}]").unwrap(),
      "Piecewise[{{n!^(-1), Mod[n, 2] == 0 && n >= 0}}, 0]"
    );
    assert_eq!(
      interpret("SeriesCoefficient[Sinh[x], {x, 0, n}]").unwrap(),
      "Piecewise[{{n!^(-1), Mod[n, 2] == 1 && n >= 0}}, 0]"
    );
  }

  // An unrecognized form is left unevaluated (not crashed).
  #[test]
  fn symbolic_index_unrecognized_unevaluated() {
    assert_eq!(
      interpret("SeriesCoefficient[Exp[x^2], {x, 0, n}]").unwrap(),
      "SeriesCoefficient[E^x^2, {x, 0, n}]"
    );
  }

  // (a + b x)^p: the binomial series. A positive integer exponent bounds the
  // index; a non-unit constant term keeps the a^(p-n) factor.
  #[test]
  fn symbolic_index_binomial() {
    assert_eq!(
      interpret("SeriesCoefficient[(1 + x)^5, {x, 0, n}]").unwrap(),
      "Piecewise[{{Binomial[5, n], Inequality[0, LessEqual, n, LessEqual, 5]}}, 0]"
    );
    assert_eq!(
      interpret("SeriesCoefficient[(1 + 2 x)^3, {x, 0, n}]").unwrap(),
      "Piecewise[{{2^n*Binomial[3, n], Inequality[0, LessEqual, n, LessEqual, 3]}}, 0]"
    );
    assert_eq!(
      interpret("SeriesCoefficient[(x + 2)^3, {x, 0, n}]").unwrap(),
      "Piecewise[{{2^(3 - n)*Binomial[3, n], Inequality[0, LessEqual, n, LessEqual, 3]}}, 0]"
    );
    // A fractional exponent runs for all n >= 0.
    assert_eq!(
      interpret("SeriesCoefficient[Sqrt[1 + x], {x, 0, n}]").unwrap(),
      "Piecewise[{{Binomial[1/2, n], n >= 0}}, 0]"
    );
  }

  #[test]
  fn symbolic_index_log() {
    assert_eq!(
      interpret("SeriesCoefficient[Log[1 + x], {x, 0, n}]").unwrap(),
      "Piecewise[{{-((-1)^n/n), n >= 1}}, 0]"
    );
    assert_eq!(
      interpret("SeriesCoefficient[Log[1 + 2 x], {x, 0, n}]").unwrap(),
      "Piecewise[{{-((-2)^n/n), n >= 1}}, 0]"
    );
  }
}

mod exp_to_trig {
  use super::*;

  #[test]
  fn exp_ix() {
    assert_eq!(
      interpret("ExpToTrig[Exp[I x]]").unwrap(),
      "Cos[x] + I*Sin[x]"
    );
  }

  #[test]
  fn exp_real() {
    assert_eq!(interpret("ExpToTrig[Exp[x]]").unwrap(), "Cosh[x] + Sinh[x]");
  }

  #[test]
  fn exp_2ix() {
    assert_eq!(
      interpret("ExpToTrig[Exp[2 I x]]").unwrap(),
      "Cos[2*x] + I*Sin[2*x]"
    );
  }

  #[test]
  fn exp_3x() {
    assert_eq!(
      interpret("ExpToTrig[Exp[3 x]]").unwrap(),
      "Cosh[3*x] + Sinh[3*x]"
    );
  }

  #[test]
  fn in_sum() {
    assert_eq!(
      interpret("ExpToTrig[x + Exp[I y]]").unwrap(),
      "x + Cos[y] + I*Sin[y]"
    );
  }

  #[test]
  fn conjugate_exponentials_cancel() {
    assert_eq!(
      interpret("ExpToTrig[a E^(I x) + a E^(-I x)]").unwrap(),
      "2*a*Cos[x]"
    );
    assert_eq!(
      interpret("ExpToTrig[(a E^(I x) - a E^(-I x))/(Sqrt[2] I)]").unwrap(),
      "Sqrt[2]*a*Sin[x]"
    );
  }

  #[test]
  fn coefficients_distribute_over_rewritten_sum() {
    assert_eq!(
      interpret("ExpToTrig[E^(I x) a + E^(-I x) b]").unwrap(),
      "a*Cos[x] + b*Cos[x] + I*a*Sin[x] - I*b*Sin[x]"
    );
    assert_eq!(
      interpret("ExpToTrig[(1 + y)^2 E^(I x)]").unwrap(),
      "(1 + y)^2*(Cos[x] + I*Sin[x])"
    );
    // A sum factor stays a factor; other factors distribute.
    assert_eq!(
      interpret("ExpToTrig[a (1 + y) E^(I x)]").unwrap(),
      "a*(1 + y)*(Cos[x] + I*Sin[x])"
    );
    assert_eq!(
      interpret("ExpToTrig[E^(I x)/(1 + y)^2]").unwrap(),
      "Cos[x]/(1 + y)^2 + (I*Sin[x])/(1 + y)^2"
    );
    assert_eq!(
      interpret("ExpToTrig[2 E^x]").unwrap(),
      "2*Cosh[x] + 2*Sinh[x]"
    );
  }

  /// Real combinations of complex spherical harmonics come out real, so
  /// their numeric values carry no `0. I` part that breaks comparisons.
  #[test]
  fn real_spherical_harmonic_combination() {
    assert_eq!(
      interpret(
        "ExpToTrig[(SphericalHarmonicY[1, -1, t, f] - \
         SphericalHarmonicY[1, 1, t, f])/Sqrt[2]]"
      )
      .unwrap(),
      "(Sqrt[3/Pi]*Cos[f]*Sin[t])/2"
    );
    assert_eq!(
      interpret(
        "y = ExpToTrig[(SphericalHarmonicY[2, -1, t, f] + \
         SphericalHarmonicY[2, 1, t, f])/(Sqrt[2] I)]; \
         Head[y /. {t -> 0.7, f -> 0.3}]"
      )
      .unwrap(),
      "Real"
    );
  }
}

mod trig_to_exp {
  use super::*;

  #[test]
  fn cos_to_exp() {
    let result = interpret("TrigToExp[Cos[x]]").unwrap();
    // Should contain exponential terms with I
    assert!(
      result.contains("E^") && result.contains('I'),
      "Expected exponential form, got: {result}"
    );
  }

  #[test]
  fn cosh_to_exp() {
    assert_eq!(
      interpret("TrigToExp[Cosh[x]]").unwrap(),
      "1/(2*E^x) + E^x/2"
    );
  }

  #[test]
  fn sinh_to_exp() {
    assert_eq!(
      interpret("TrigToExp[Sinh[x]]").unwrap(),
      "-1/2*1/E^x + E^x/2"
    );
  }

  #[test]
  fn sec_to_exp() {
    assert_eq!(
      interpret("TrigToExp[Sec[x]]").unwrap(),
      "2/(E^(-I*x) + E^(I*x))"
    );
  }

  #[test]
  fn cot_to_exp() {
    assert_eq!(
      interpret("TrigToExp[Cot[x]]").unwrap(),
      "(-I*(E^(-I*x) + E^(I*x)))/(E^(-I*x) - E^(I*x))"
    );
  }

  #[test]
  fn tan_to_exp() {
    // Tan[x] = I*(E^(-I*x) - E^(I*x))/(E^(-I*x) + E^(I*x)); the E^(-I*x) term
    // comes first so the negated term keeps a positive exponent, matching
    // wolframscript's form exactly.
    assert_eq!(
      interpret("TrigToExp[Tan[x]]").unwrap(),
      "(I*(E^(-I*x) - E^(I*x)))/(E^(-I*x) + E^(I*x))"
    );
  }

  #[test]
  fn tan_to_exp_double_angle() {
    assert_eq!(
      interpret("TrigToExp[Tan[2 y]]").unwrap(),
      "(I*(E^((-2*I)*y) - E^((2*I)*y)))/(E^((-2*I)*y) + E^((2*I)*y))"
    );
  }

  #[test]
  fn csc_to_exp() {
    // Csc[x] = -2*I/(E^(-I*x) - E^(I*x)); the imaginary-exponent denominator
    // renders identically to wolframscript.
    assert_eq!(
      interpret("TrigToExp[Csc[x]]").unwrap(),
      "(-2*I)/(E^(-I*x) - E^(I*x))"
    );
  }

  #[test]
  fn csc_to_exp_double_angle() {
    assert_eq!(
      interpret("TrigToExp[Csc[2 y]]").unwrap(),
      "(-2*I)/(E^((-2*I)*y) - E^((2*I)*y))"
    );
  }

  // Csc composed with its reciprocal collapses to 1 after conversion.
  #[test]
  fn csc_times_sin_to_exp() {
    assert_eq!(interpret("TrigToExp[Sin[x] Csc[x]]").unwrap(), "1");
  }

  #[test]
  fn csc_to_exp_input_form() {
    assert_eq!(
      interpret("ToString[TrigToExp[Csc[x]], InputForm]").unwrap(),
      "(-2*I)/(E^((-I)*x) - E^(I*x))"
    );
  }

  #[test]
  fn sech_to_exp() {
    assert_eq!(interpret("TrigToExp[Sech[x]]").unwrap(), "2/(E^(-x) + E^x)");
  }

  // InputForm parenthesizes imaginary coefficients: `(-I)*x`, `(I/2)*x`.
  // OutputForm (the bare echo above) keeps the bare `-I*x` / `I/2*x` form.
  #[test]
  fn imaginary_coefficient_input_form() {
    assert_eq!(
      interpret("ToString[TrigToExp[Sec[x]], InputForm]").unwrap(),
      "2/(E^((-I)*x) + E^(I*x))"
    );
    assert_eq!(
      interpret("ToString[TrigToExp[Cot[x]], InputForm]").unwrap(),
      "((-I)*(E^((-I)*x) + E^(I*x)))/(E^((-I)*x) - E^(I*x))"
    );
    assert_eq!(
      interpret("ToString[TrigToExp[ArcTan[x]], InputForm]").unwrap(),
      "(I/2)*Log[1 - I*x] - (I/2)*Log[1 + I*x]"
    );
    assert_eq!(
      interpret("ToString[2^(-I*x), InputForm]").unwrap(),
      "2^((-I)*x)"
    );
    // OutputForm bare echo keeps the bare form (no extra parens).
    assert_eq!(interpret("E^(I Pi/4)").unwrap(), "E^(I/4*Pi)");
    assert_eq!(
      interpret("CharacteristicFunction[UniformDistribution[{a, b}], t]")
        .unwrap(),
      "(-I*(-E^(I*a*t) + E^(I*b*t)))/((-a + b)*t)"
    );
  }

  #[test]
  fn tanh_to_exp() {
    assert_eq!(
      interpret("TrigToExp[Tanh[x]]").unwrap(),
      "-(1/(E^x*(E^(-x) + E^x))) + E^x/(E^(-x) + E^x)"
    );
  }

  #[test]
  fn tanh_to_exp_double_angle() {
    assert_eq!(
      interpret("TrigToExp[Tanh[2 x]]").unwrap(),
      "-(1/(E^(2*x)*(E^(-2*x) + E^(2*x)))) + E^(2*x)/(E^(-2*x) + E^(2*x))"
    );
  }

  #[test]
  fn tanh_to_exp_sum_argument() {
    assert_eq!(
      interpret("TrigToExp[Tanh[a + b]]").unwrap(),
      "-(E^(-a - b)/(E^(-a - b) + E^(a + b))) + E^(a + b)/(E^(-a - b) + E^(a + b))"
    );
  }

  #[test]
  fn sec_double_angle() {
    assert_eq!(
      interpret("TrigToExp[Sec[2 x]]").unwrap(),
      "2/(E^((-2*I)*x) + E^((2*I)*x))"
    );
  }

  #[test]
  fn symbolic() {
    // TrigToExp should not affect non-trig expressions
    assert_eq!(interpret("TrigToExp[x + 1]").unwrap(), "1 + x");
  }

  // Inverse trigonometric and hyperbolic functions expand to logarithmic
  // forms. (ArcSin/ArcCos/ArcCsch/ArcSech are intentionally not expanded:
  // their Log argument is a Plus whose term order Woxi canonicalizes
  // differently from wolframscript.)
  #[test]
  fn arctan_to_log() {
    assert_eq!(
      interpret("TrigToExp[ArcTan[x]]").unwrap(),
      "I/2*Log[1 - I*x] - I/2*Log[1 + I*x]"
    );
  }

  #[test]
  fn arctan_double_angle() {
    assert_eq!(
      interpret("TrigToExp[ArcTan[2 x]]").unwrap(),
      "I/2*Log[1 - (2*I)*x] - I/2*Log[1 + (2*I)*x]"
    );
  }

  #[test]
  fn arccot_to_log() {
    assert_eq!(
      interpret("TrigToExp[ArcCot[x]]").unwrap(),
      "I/2*Log[1 - I/x] - I/2*Log[1 + I/x]"
    );
  }

  #[test]
  fn arcsec_to_log() {
    assert_eq!(
      interpret("TrigToExp[ArcSec[x]]").unwrap(),
      "Pi/2 + I*Log[Sqrt[1 - x^(-2)] + I/x]"
    );
  }

  #[test]
  fn arccsc_to_log() {
    assert_eq!(
      interpret("TrigToExp[ArcCsc[x]]").unwrap(),
      "-I*Log[Sqrt[1 - x^(-2)] + I/x]"
    );
  }

  #[test]
  fn arcsinh_to_log() {
    assert_eq!(
      interpret("TrigToExp[ArcSinh[x]]").unwrap(),
      "Log[x + Sqrt[1 + x^2]]"
    );
  }

  #[test]
  fn arccosh_to_log() {
    assert_eq!(
      interpret("TrigToExp[ArcCosh[x]]").unwrap(),
      "Log[x + Sqrt[-1 + x]*Sqrt[1 + x]]"
    );
  }

  #[test]
  fn arctanh_to_log() {
    assert_eq!(
      interpret("TrigToExp[ArcTanh[x]]").unwrap(),
      "-1/2*Log[1 - x] + Log[1 + x]/2"
    );
  }

  #[test]
  fn arccoth_to_log() {
    assert_eq!(
      interpret("TrigToExp[ArcCoth[x]]").unwrap(),
      "-1/2*Log[1 - x^(-1)] + Log[1 + x^(-1)]/2"
    );
  }
}

mod interpolation {
  use super::*;

  // Complex values interpolate their real and imaginary parts (a wave
  // function in RadioactiveDecayInTheCausalInterpretation...), derivatives
  // included; a spline falls back to the default method
  #[test]
  fn complex_values() {
    clear_state();
    let result = interpret_with_stdout(
      "d = {{1, 1. + 0. I}, {2, 2. + I}, {3, 3.}, {4, 1. - I}}; {Interpolation[d, Method -> \"Spline\"][1.5], Interpolation[d][2.5], Interpolation[d, InterpolationOrder -> 1][2.5], Interpolation[{1., 2. + I, 3.}][1.5]}",
    )
    .unwrap();
    assert_eq!(
      result.result,
      "{1.3125 + 0.875*I, 2.6875 + 0.625*I, 2.5 + 0.5*I, 1.5 + 0.75*I}"
    );
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.starts_with("Interpolation::mspl")),
      "{:?}",
      result.warnings
    );
    let d: String = interpret(
      "d = {{1, 1. + 0. I}, {2, 2. + I}, {3, 3.}, {4, 1. - I}}; Round[10^9 {Re[#], Im[#]}] &[Interpolation[d]'[2.5]]",
    )
    .unwrap();
    assert_eq!(d, "{1125000000, -1083333333}");
    // A real first value does not hide the complex ones after it
    assert_eq!(
      interpret("f = Interpolation[{{1, 1.}, {2, 2. + I}, {3, 3.}}, InterpolationOrder -> 1]; {f[1.5], f[2.5]}")
        .unwrap(),
      "{1.5 + 0.5*I, 2.5 + 0.5*I}"
    );
  }

  #[test]
  fn basic_list_of_values() {
    // Interpolation[{y1, y2, ...}] — x values are 1, 2, 3, ...
    let result =
      interpret("f = Interpolation[{1, 2, 3, 5, 8, 5}]; f[1]").unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 1.0).abs() < 0.001, "Expected 1.0, got {val}");
  }

  #[test]
  fn values_at_data_points() {
    // Interpolation should return exact values at data points
    let result =
      interpret("f = Interpolation[{1, 2, 3, 5, 8, 5}]; f[4]").unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 5.0).abs() < 0.001, "Expected 5.0, got {val}");
  }

  #[test]
  fn last_data_point() {
    let result =
      interpret("f = Interpolation[{1, 2, 3, 5, 8, 5}]; f[6]").unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 5.0).abs() < 0.001, "Expected 5.0, got {val}");
  }

  #[test]
  fn explicit_xy_pairs() {
    // Interpolation[{{x1, y1}, {x2, y2}, ...}]
    let result =
      interpret("f = Interpolation[{{0, 0}, {1, 1}, {2, 4}, {3, 9}}]; f[2]")
        .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 4.0).abs() < 0.001, "Expected 4.0, got {val}");
  }

  // Exact symbolic data values (e.g. Sin[1], Sin[2]) are numericized via N,
  // matching wolframscript. Previously these raised a hard "cannot convert
  // ... to numeric value" error. Values verified against wolframscript.
  #[test]
  fn symbolic_values_are_numericized() {
    // Table[{x, Sin[x]}, ...] yields exact Sin[k] y-values.
    let result =
      interpret("Interpolation[Table[{x, Sin[x]}, {x, 0, 10}]][5.5]").unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!(
      (val - (-0.69032762869809)).abs() < 1e-9,
      "expected -0.69032762869809, got {val}"
    );
  }

  #[test]
  fn symbolic_value_list_is_numericized() {
    // A bare list of exact symbolic values (x = 1, 2, 3, ...).
    let result =
      interpret("Interpolation[{Sin[1], Sin[2], Sin[3], Sin[4]}][2.5]")
        .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!(
      (val - 0.5855680265293732).abs() < 1e-9,
      "expected 0.5855680265293732, got {val}"
    );
  }

  // A single data point is a constant interpolation (order reduced to 0):
  // the function returns that value for any input.
  #[test]
  fn single_point_is_constant() {
    assert_eq!(interpret("Interpolation[{5}][1]").unwrap(), "5");
    assert_eq!(interpret("Interpolation[{5}][100]").unwrap(), "5");
    assert_eq!(
      interpret("Head[Interpolation[{7}]]").unwrap(),
      "InterpolatingFunction"
    );
  }

  // An empty data list emits innd and stays unevaluated (not a hard error).
  #[test]
  fn empty_data_emits_innd() {
    let r = woxi::interpret_with_stdout("Interpolation[{}]").unwrap();
    assert_eq!(r.result, "Interpolation[{}]");
    assert!(
      r.warnings.iter().any(|w| w.contains("Interpolation::innd")),
      "expected innd, got {:?}",
      r.warnings
    );
  }

  #[test]
  fn interpolation_between_points() {
    // Test interpolation at a point between data values
    let result =
      interpret("f = Interpolation[{{0, 0}, {1, 1}, {2, 4}, {3, 9}}]; f[1.5]")
        .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    // Cubic interpolation of x^2 data should approximate 1.5^2 = 2.25
    assert!((val - 2.25).abs() < 0.5, "Expected ~2.25, got {val}");
  }

  #[test]
  fn returns_interpolating_function() {
    let result = interpret("Interpolation[{1, 2, 3, 4}]").unwrap();
    assert!(
      result.contains("InterpolatingFunction"),
      "Expected InterpolatingFunction, got: {result}"
    );
    assert!(
      result.contains("<>"),
      "Expected <> in display, got: {result}"
    );
  }

  #[test]
  fn interpolation_order_1() {
    // Linear interpolation
    let result = interpret(
      "f = Interpolation[{{0, 0}, {1, 1}, {2, 4}}, InterpolationOrder -> 1]; f[0.5]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    // Linear interpolation between (0,0) and (1,1): 0.5
    assert!((val - 0.5).abs() < 0.001, "Expected 0.5, got {val}");
  }

  #[test]
  fn interpolation_order_1_second_interval() {
    let result = interpret(
      "f = Interpolation[{{0, 0}, {1, 1}, {2, 4}}, InterpolationOrder -> 1]; f[1.5]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    // Linear interpolation between (1,1) and (2,4): 1 + 0.5*3 = 2.5
    assert!((val - 2.5).abs() < 0.001, "Expected 2.5, got {val}");
  }

  #[test]
  fn domain_display() {
    let result =
      interpret("Interpolation[{{0, 1}, {1, 2}, {2, 3}, {3, 4}}]").unwrap();
    assert!(
      result.contains("{{0., 3.}}"),
      "Expected domain {{0., 3.}}, got: {result}"
    );
  }

  // InterpolatingFunction[…]["property"] returns grid metadata. The implicit
  // grid coordinates are reported as integers.
  #[test]
  fn property_domain() {
    assert_eq!(
      interpret(r#"Interpolation[{1, 4, 9, 16}]["Domain"]"#).unwrap(),
      "{{1, 4}}"
    );
  }

  #[test]
  fn property_grid_and_values() {
    assert_eq!(
      interpret(r#"Interpolation[{1, 4, 9, 16}]["Grid"]"#).unwrap(),
      "{{1}, {2}, {3}, {4}}"
    );
    assert_eq!(
      interpret(r#"Interpolation[{1, 4, 9, 16}]["ValuesOnGrid"]"#).unwrap(),
      "{1, 4, 9, 16}"
    );
    assert_eq!(
      interpret(r#"Interpolation[{1, 4, 9, 16}]["Coordinates"]"#).unwrap(),
      "{{1, 2, 3, 4}}"
    );
  }

  #[test]
  fn property_orders() {
    assert_eq!(
      interpret(r#"Interpolation[{1, 4, 9, 16}]["InterpolationOrder"]"#)
        .unwrap(),
      "{3}"
    );
    assert_eq!(
      interpret(r#"Interpolation[{1, 4, 9, 16}]["DerivativeOrder"]"#).unwrap(),
      "0"
    );
  }

  // Explicit {x, y} pairs report their own grid.
  #[test]
  fn property_explicit_pairs() {
    assert_eq!(
      interpret(
        r#"Interpolation[{{0, 0}, {2, 4}, {4, 16}, {6, 36}}]["Domain"]"#
      )
      .unwrap(),
      "{{0, 6}}"
    );
    assert_eq!(
      interpret(
        r#"Interpolation[{{0, 0}, {2, 4}, {4, 16}, {6, 36}}]["ValuesOnGrid"]"#
      )
      .unwrap(),
      "{0, 4, 16, 36}"
    );
  }

  #[test]
  fn symbolic_argument_returns_unevaluated() {
    let result = interpret("f = Interpolation[{1, 2, 3, 4}]; f[x]").unwrap();
    assert!(
      result.contains("InterpolatingFunction"),
      "Expected unevaluated form with symbolic arg, got: {result}"
    );
  }

  #[test]
  fn order_reduced_when_too_few_points() {
    // Default order 3 with only 3 points should reduce to order 2
    let result =
      interpret("f = Interpolation[{{1, 3}, {2, 5}, {3, 11}}]; f[1.5]")
        .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 3.5).abs() < 0.001, "Expected 3.5, got {val}");
  }

  #[test]
  fn quadratic_interpolation() {
    // Quadratic interpolation of x^2 data: 1.5^2 = 2.25
    let result = interpret(
      "f = Interpolation[{{0, 0}, {1, 1}, {2, 4}, {3, 9}, {4, 16}}, InterpolationOrder -> 2]; f[1.5]",
    )
    .unwrap();
    let val: f64 = result.parse().expect("should be a number");
    assert!((val - 2.25).abs() < 0.001, "Expected 2.25, got {val}");
  }

  // Default order-3 interpolation must reproduce a degree-<=3 polynomial
  // EXACTLY. wolframscript uses local (divided-difference) polynomial
  // interpolation, not a natural cubic spline whose zero-curvature boundary
  // conditions would distort the fit. These check the exact values a spline
  // got wrong (e.g. 6.2 instead of 6.25).
  #[test]
  fn cubic_reproduces_quadratic_exactly() {
    // {1,4,9,16} is x^2 at x=1..4; cubic through 4 points → exact 2.5^2.
    assert_eq!(interpret("Interpolation[{1,4,9,16}][2.5]").unwrap(), "6.25");
    assert_eq!(
      interpret("Interpolation[{1,4,9,16}][3.5]").unwrap(),
      "12.25"
    );
    // Five-point x^2 data still exact under the local cubic stencil.
    assert_eq!(
      interpret("Interpolation[{1,4,9,16,25}][2.5]").unwrap(),
      "6.25"
    );
  }

  #[test]
  fn cubic_reproduces_cubic_exactly() {
    // {0,1,8,27,64} is x^3 at x=1..5; default cubic must be exact: 2.5^3.
    assert_eq!(
      interpret("Interpolation[{0,1,8,27,64}][2.5]").unwrap(),
      "3.375"
    );
  }

  #[test]
  fn cubic_local_lagrange_nonpolynomial() {
    // Non-polynomial data: local cubic Lagrange through the nearest 4 points.
    // Verified against wolframscript (2.3125 / 3.9375).
    assert_eq!(
      interpret("Interpolation[{2,3,5,7,11}][1.5]").unwrap(),
      "2.3125"
    );
    assert_eq!(
      interpret("Interpolation[{2,3,5,7,11}][2.5]").unwrap(),
      "3.9375"
    );
  }

  // Regression: the cubic stencil for x in [x_i, x_i+1] must be the centered
  // {i-1, i, i+1, i+2} window (clamped at the ends). The old window trailed
  // behind the interval — for x in [4, 5] it used the points at x = 1..4,
  // extrapolating past the window instead of interpolating (8.625 came out
  // as 7.6875).
  #[test]
  fn cubic_stencil_centered_on_interval() {
    // Window {2, 3, 4, 5}: 3, 5, 7, 11 at x = 3.5 and 4.5.
    assert_eq!(
      interpret("Interpolation[{2,3,5,7,11}][3.5]").unwrap(),
      "5.875"
    );
    assert_eq!(
      interpret("Interpolation[{2,3,5,7,11}][4.5]").unwrap(),
      "8.625"
    );
  }
}

mod list_interpolation {
  use super::*;

  #[test]
  fn basic_evaluation() {
    // ListInterpolation is an alias for Interpolation
    let result =
      interpret("f = ListInterpolation[{1, 4, 9, 16}]; f[1]").unwrap();
    assert_eq!(result, "1");
  }

  #[test]
  fn endpoint() {
    let result =
      interpret("f = ListInterpolation[{1, 4, 9, 16}]; Round[f[4]]").unwrap();
    assert_eq!(result, "16");
  }

  #[test]
  fn returns_interpolating_function() {
    let result = interpret("Head[ListInterpolation[{1, 4, 9, 16}]]").unwrap();
    assert_eq!(result, "InterpolatingFunction");
  }

  // A {{xmin, xmax}} domain spec spaces the values uniformly across the
  // interval instead of over the default 1, 2, 3, … grid.
  #[test]
  fn domain_spec_maps_grid() {
    // {1, 4, 9} over [0, 2] sits at x = 0, 1, 2.
    assert_eq!(
      interpret("ListInterpolation[{1, 4, 9}, {{0, 2}}][1]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("ListInterpolation[{1, 4, 9}, {{0, 2}}][2]").unwrap(),
      "9"
    );
    // A shifted domain: {1, 4, 9} over [10, 20] has its midpoint at 15.
    assert_eq!(
      interpret("ListInterpolation[{1, 4, 9}, {{10, 20}}][15]").unwrap(),
      "4"
    );
    // Linear interpolation across a domain.
    assert_eq!(
      interpret(
        "ListInterpolation[{1, 4, 9, 16}, {{0, 3}}, \
         InterpolationOrder -> 1][1.5]"
      )
      .unwrap(),
      "6.5"
    );
  }

  #[test]
  fn order_reduction_uses_listinterpolation_tag() {
    // The order-reduction warning must be tagged with the actual head
    // (ListInterpolation), not Interpolation.
    woxi::clear_state();
    assert_eq!(interpret("ListInterpolation[{1, 4, 9}][2]").unwrap(), "4");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "ListInterpolation::inhr: Requested order is too high; order has been reduced to {2}."
      )),
      "expected ListInterpolation::inhr, got {msgs:?}"
    );
  }

  #[test]
  fn interpolation_order_reduction_keeps_interpolation_tag() {
    woxi::clear_state();
    assert_eq!(interpret("Interpolation[{1, 4, 9}][2]").unwrap(), "4");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Interpolation::inhr: Requested order is too high; order has been reduced to {2}."
      )),
      "expected Interpolation::inhr, got {msgs:?}"
    );
  }

  #[test]
  fn non_list_first_argument_emits_innd_and_keeps_head() {
    // A non-list first argument keeps the call unevaluated with its own head
    // and emits the Interpolation::innd message (always tagged Interpolation).
    woxi::clear_state();
    assert_eq!(
      interpret("ListInterpolation[foo]").unwrap(),
      "ListInterpolation[foo]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Interpolation::innd: First argument in foo does not contain a list of data and coordinates."
      )),
      "expected Interpolation::innd, got {msgs:?}"
    );
  }

  // A numeric matrix is a 2-D grid (values on the integer grid), evaluated by
  // tensor-product Lagrange interpolation.
  #[test]
  fn grid_bilinear() {
    // Order 1 = bilinear interpolation within a cell.
    assert_eq!(
      interpret(
        "ListInterpolation[{{1, 4, 9}, {16, 25, 36}, {49, 64, 81}}, InterpolationOrder -> 1][1.5, 2.5]"
      )
      .unwrap(),
      "18.5"
    );
  }

  #[test]
  fn grid_simple_cell() {
    assert_eq!(
      interpret("ListInterpolation[{{1, 2, 3}, {4, 5, 6}}][1.5, 2]").unwrap(),
      "3.5"
    );
  }

  #[test]
  fn grid_default_order() {
    // Default order reduces per dimension to {2, 2} for a 3x3 grid.
    assert_eq!(
      interpret(
        "ListInterpolation[{{1, 4, 9}, {16, 25, 36}, {49, 64, 81}}][1.5, 2.5]"
      )
      .unwrap(),
      "16."
    );
  }

  #[test]
  fn grid_exact_point_integer_coords_keep_type() {
    // Integer coordinates at a grid point return the stored entry's type.
    assert_eq!(
      interpret(
        "ListInterpolation[{{1, 4, 9}, {16, 25, 36}, {49, 64, 81}}][1, 3]"
      )
      .unwrap(),
      "9"
    );
    // Real coordinates force a real result.
    assert_eq!(
      interpret(
        "ListInterpolation[{{1, 4, 9}, {16, 25, 36}, {49, 64, 81}}, InterpolationOrder -> 1][1., 3.]"
      )
      .unwrap(),
      "9."
    );
  }

  #[test]
  fn grid_order_reduction_message() {
    woxi::clear_state();
    interpret("ListInterpolation[{{1, 2, 3}, {4, 5, 6}}][1.5, 2.5]").unwrap();
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "ListInterpolation::inhr: Requested order is too high; order has been reduced to {1, 2}."
      )),
      "expected 2-D inhr {{1, 2}}, got {msgs:?}"
    );
  }
}

// `Interpolation` (not `ListInterpolation`, whose 3-wide rows are raw grid
// values, not `{x, y, z}` coordinates) of a flat `{x, y, z}` triple list —
// the shape `Flatten[Table[Table[{x, y, f[x, y]}, {y, ys}], {x, xs}], 1]`
// (or the equivalent built with `Join`) produces. Regression: this used to
// raise "cannot convert {1., 1., 2.} to a numeric value" because the triple
// format wasn't recognized at all; the distinct x/y coordinates now recover
// the grid so it interpolates the same way `ListInterpolation`'s implicit
// integer grid does.
mod interpolation_2d_scattered {
  use super::*;

  // f(x, y) = x + 2y is exactly linear, so both an exact grid point and an
  // interpolated point reproduce it exactly.
  #[test]
  fn exact_grid_point_keeps_integer_type() {
    assert_eq!(
      interpret(
        "Interpolation[Flatten[Table[{x, y, x + 2 y}, {x, 0, 3}, {y, 0, 3}], 1], \
         InterpolationOrder -> 1][1, 1]"
      )
      .unwrap(),
      "3"
    );
  }

  #[test]
  fn bilinear_of_a_linear_function_is_exact() {
    assert_eq!(
      interpret(
        "Interpolation[Flatten[Table[{x, y, x + 2 y}, {x, 0, 3}, {y, 0, 3}], 1], \
         InterpolationOrder -> 1][2.5, 1.5]"
      )
      .unwrap(),
      "5.5"
    );
  }

  // f(x, y) = x^2 doesn't depend on y, so bilinear interpolation reduces to
  // plain 1-D linear interpolation in x between the bracketing grid columns:
  // at x = 2.5 that's (4 + 9)/2 = 6.5, the same at every y.
  #[test]
  fn bilinear_interpolates_within_a_cell() {
    assert_eq!(
      interpret(
        "f = Interpolation[Flatten[Table[{x, y, x^2}, {x, 0, 4}, {y, 0, 4}], 1], \
         InterpolationOrder -> 1]; f[2.5, 1]"
      )
      .unwrap(),
      "6.5"
    );
    assert_eq!(
      interpret(
        "f = Interpolation[Flatten[Table[{x, y, x^2}, {x, 0, 4}, {y, 0, 4}], 1], \
         InterpolationOrder -> 1]; f[2.5, 3]"
      )
      .unwrap(),
      "6.5"
    );
  }

  // Default order 3, clamped per axis to the 3x3 grid's `dim - 1 = 2` (the
  // same reduction `grid_default_order` exercises for `ListInterpolation`),
  // interpolates the quadratic x^2 + y^2 exactly at the midpoint.
  #[test]
  fn default_order_is_reduced_and_still_exact_for_a_quadratic() {
    woxi::clear_state();
    assert_eq!(
      interpret(
        "Interpolation[Flatten[Table[{x, y, x^2 + y^2}, {x, 0, 2}, {y, 0, 2}], 1]][1.5, 1.5]"
      )
      .unwrap(),
      "4.5"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Interpolation::inhr: Requested order is too high; order has been reduced to {2, 2}."
      )),
      "expected 2-D inhr {{2, 2}}, got {msgs:?}"
    );
  }

  #[test]
  fn property_domain() {
    assert_eq!(
      interpret(
        "Interpolation[Flatten[Table[{x, y, x + y}, {x, 0, 3}, {y, 0, 3}], 1]][\"Domain\"]"
      )
      .unwrap(),
      "{{0, 3}, {0, 3}}"
    );
  }

  // A per-axis `InterpolationOrder -> {orderX, orderY}` is honored
  // separately for each dimension.
  #[test]
  fn per_axis_interpolation_order() {
    assert_eq!(
      interpret(
        "Interpolation[Flatten[Table[{x, y, x + 2 y}, {x, 0, 3}, {y, 0, 3}], 1], \
         InterpolationOrder -> {1, 1}][2, 3]"
      )
      .unwrap(),
      "8"
    );
  }

  // Fewer than four points, or a triple list whose coordinates don't tile a
  // complete rectangular grid, isn't a shape this path supports (and isn't
  // the `Flatten[Table[Table[…]]]` idiom that reaches it in practice); it
  // falls back to the ordinary (non-grid) handling rather than being
  // silently misread as one, and no longer names the wrong caller in its
  // error when that fallback also can't make sense of it.
  #[test]
  fn incomplete_grid_does_not_crash_or_blame_ndsolve() {
    let err = interpret("Interpolation[{{1, 1, 2}, {1, 2, 3}, {2, 1, 4}}]")
      .unwrap_err()
      .to_string();
    assert!(
      !err.contains("NDSolve"),
      "a numeric-conversion failure reached from Interpolation must not \
       blame NDSolve: {err}"
    );
  }

  // The documented multidimensional scattered-data form is a list of
  // `{coords, value}` pairs — `{{{x1, y1}, f1}, {{x2, y2}, f2}, ...}` —
  // rather than the flat `{x, y, z}` triples `Flatten[Table[Table[…]]]`
  // produces. Both shapes describe the same grid and must interpolate
  // identically.
  mod coordinate_value_pairs {
    use super::*;

    #[test]
    fn exact_grid_point_matches_flat_triple_form() {
      assert_eq!(
        interpret(
          "Interpolation[Flatten[Table[{{x, y}, x + 2 y}, {x, 0, 3}, {y, 0, 3}], 1], \
           InterpolationOrder -> 1][1, 1]"
        )
        .unwrap(),
        "3"
      );
    }

    #[test]
    fn interpolated_point_matches_flat_triple_form() {
      assert_eq!(
        interpret(
          "Interpolation[Flatten[Table[{{x, y}, x + 2 y}, {x, 0, 3}, {y, 0, 3}], 1], \
           InterpolationOrder -> 1][2.5, 1.5]"
        )
        .unwrap(),
        "5.5"
      );
    }

    #[test]
    fn per_axis_interpolation_order() {
      assert_eq!(
        interpret(
          "Interpolation[Flatten[Table[{{x, y}, x + 2 y}, {x, 0, 3}, {y, 0, 3}], 1], \
           InterpolationOrder -> {1, 1}][2, 3]"
        )
        .unwrap(),
        "8"
      );
    }

    #[test]
    fn property_domain() {
      assert_eq!(
        interpret(
          "Interpolation[Flatten[Table[{{x, y}, x + y}, {x, 0, 3}, {y, 0, 3}], 1]][\"Domain\"]"
        )
        .unwrap(),
        "{{0, 3}, {0, 3}}"
      );
    }

    // Scattered (non-rectangular) `{coords, value}` data falls back to the
    // ordinary handling exactly like the flat-triple form does, rather than
    // being misread as a partial grid.
    #[test]
    fn incomplete_grid_does_not_crash_or_blame_ndsolve() {
      let err =
        interpret("Interpolation[{{{1, 1}, 2}, {{1, 2}, 3}, {{2, 1}, 4}}]")
          .unwrap_err()
          .to_string();
      assert!(
        !err.contains("NDSolve"),
        "a numeric-conversion failure reached from Interpolation must not \
         blame NDSolve: {err}"
      );
    }
  }
}

mod trig_expand {
  use super::*;

  #[test]
  fn half_angle_identities_preserve_squared_denominators() {
    for (code, expected) in [
      ("TrigExpand[1/(1+Cos[2*x])]", "Sec[x]^2/2"),
      ("TrigExpand[(1-Cos[2*x])^-2]", "Csc[x]^4/4"),
      ("TrigExpand[1/(Cosh[2*x]-1)]", "Csch[x]^2/2"),
      ("TrigExpand[1/(1-Cosh[2*x])]", "-1/2*Csch[x]^2"),
      (
        "TrigExpand[1/(1+Cos[3*x])]",
        "(1 + Cos[x]^3 - 3*Cos[x]*Sin[x]^2)^(-1)",
      ),
      (
        "TrigExpand[Tan[2*x]^2]",
        "1/(2*(Cos[x]^2 - Sin[x]^2)^2) - Cos[x]^4/(2*(Cos[x]^2 - Sin[x]^2)^2) + (3*Cos[x]^2*Sin[x]^2)/(Cos[x]^2 - Sin[x]^2)^2 - Sin[x]^4/(2*(Cos[x]^2 - Sin[x]^2)^2)",
      ),
      (
        "TrigExpand[Tan[3*x]^2]",
        "1/(2*(Cos[x]^3 - 3*Cos[x]*Sin[x]^2)^2) - Cos[x]^6/(2*(Cos[x]^3 - 3*Cos[x]*Sin[x]^2)^2) + (15*Cos[x]^4*Sin[x]^2)/(2*(Cos[x]^3 - 3*Cos[x]*Sin[x]^2)^2) - (15*Cos[x]^2*Sin[x]^4)/(2*(Cos[x]^3 - 3*Cos[x]*Sin[x]^2)^2) + Sin[x]^6/(2*(Cos[x]^3 - 3*Cos[x]*Sin[x]^2)^2)",
      ),
      (
        "TrigExpand[Tan[x+y]^2]",
        "1/(2*(Cos[x]*Cos[y] - Sin[x]*Sin[y])^2) - (Cos[x]^2*Cos[y]^2)/(2*(Cos[x]*Cos[y] - Sin[x]*Sin[y])^2) + (Cos[y]^2*Sin[x]^2)/(2*(Cos[x]*Cos[y] - Sin[x]*Sin[y])^2) + (2*Cos[x]*Cos[y]*Sin[x]*Sin[y])/(Cos[x]*Cos[y] - Sin[x]*Sin[y])^2 + (Cos[x]^2*Sin[y]^2)/(2*(Cos[x]*Cos[y] - Sin[x]*Sin[y])^2) - (Sin[x]^2*Sin[y]^2)/(2*(Cos[x]*Cos[y] - Sin[x]*Sin[y])^2)",
      ),
      (
        "TrigExpand[Tanh[2*x]^2]",
        "-1/2*1/(Cosh[x]^2 + Sinh[x]^2)^2 + Cosh[x]^4/(2*(Cosh[x]^2 + Sinh[x]^2)^2) + (3*Cosh[x]^2*Sinh[x]^2)/(Cosh[x]^2 + Sinh[x]^2)^2 + Sinh[x]^4/(2*(Cosh[x]^2 + Sinh[x]^2)^2)",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn integer_multiples_of_products() {
    for (code, expected) in [
      ("TrigExpand[Sin[2 x y]]", "2*Cos[x*y]*Sin[x*y]"),
      (
        "TrigExpand[Cos[3 x y z]]",
        "Cos[x*y*z]^3 - 3*Cos[x*y*z]*Sin[x*y*z]^2",
      ),
      ("TrigExpand[Sinh[2 x y]]", "2*Cosh[x*y]*Sinh[x*y]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn combined_trig_terms_are_linearized_before_expansion() {
    for (code, expected) in [
      (
        "TrigExpand[Tan[x]+Cos[x*y]^2+Sin[x*y] Cos[x+y]^2]",
        "1/2 + Cos[x*y]^2/2 + Sin[x*y]/2 + (Cos[x]^2*Cos[y]^2*Sin[x*y])/2 - (Cos[y]^2*Sin[x]^2*Sin[x*y])/2 - 2*Cos[x]*Cos[y]*Sin[x]*Sin[y]*Sin[x*y] - (Cos[x]^2*Sin[y]^2*Sin[x*y])/2 + (Sin[x]^2*Sin[y]^2*Sin[x*y])/2 - Sin[x*y]^2/2 + Tan[x]",
      ),
      (
        "TrigExpand[Cos[x] Cos[2x]]",
        "Cos[x]/2 + Cos[x]^3/2 - (3*Cos[x]*Sin[x]^2)/2",
      ),
      (
        "TrigExpand[Cos[x*y]^2 Cos[2x]]",
        "Cos[x]^2/2 + (Cos[x]^2*Cos[x*y]^2)/2 - Sin[x]^2/2 - (Cos[x*y]^2*Sin[x]^2)/2 - (Cos[x]^2*Sin[x*y]^2)/2 + (Sin[x]^2*Sin[x*y]^2)/2",
      ),
      (
        "TrigExpand[Sin[x]+Sin[x]^3]",
        "(7*Sin[x])/4 - (3*Cos[x]^2*Sin[x])/4 + Sin[x]^3/4",
      ),
      ("TrigExpand[Sin[x]^3]", "Sin[x]^3"),
      ("TrigExpand[1+Sin[x]^3]", "1 + Sin[x]^3"),
      ("TrigExpand[{Sin[x]^3,Cos[y]}]", "{Sin[x]^3, Cos[y]}"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn powered_compound_angles_are_linearized_before_expansion() {
    for (code, expected) in [
      (
        "TrigExpand[Cos[x+y]^2]",
        "1/2 + (Cos[x]^2*Cos[y]^2)/2 - (Cos[y]^2*Sin[x]^2)/2 - 2*Cos[x]*Cos[y]*Sin[x]*Sin[y] - (Cos[x]^2*Sin[y]^2)/2 + (Sin[x]^2*Sin[y]^2)/2",
      ),
      (
        "TrigExpand[Sin[x+y]^2]",
        "1/2 - (Cos[x]^2*Cos[y]^2)/2 + (Cos[y]^2*Sin[x]^2)/2 + 2*Cos[x]*Cos[y]*Sin[x]*Sin[y] + (Cos[x]^2*Sin[y]^2)/2 - (Sin[x]^2*Sin[y]^2)/2",
      ),
      (
        "TrigExpand[Cos[2x]^2]",
        "1/2 + Cos[x]^4/2 - 3*Cos[x]^2*Sin[x]^2 + Sin[x]^4/2",
      ),
      (
        "TrigExpand[Sinh[x+y]^2]",
        "-1/2 + (Cosh[x]^2*Cosh[y]^2)/2 + (Cosh[y]^2*Sinh[x]^2)/2 + 2*Cosh[x]*Cosh[y]*Sinh[x]*Sinh[y] + (Cosh[x]^2*Sinh[y]^2)/2 + (Sinh[x]^2*Sinh[y]^2)/2",
      ),
      ("TrigExpand[Cos[x*y]^2]", "Cos[x*y]^2"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn sin_double_angle() {
    assert_eq!(interpret("TrigExpand[Sin[2x]]").unwrap(), "2*Cos[x]*Sin[x]");
  }

  #[test]
  fn cos_double_angle() {
    assert_eq!(
      interpret("TrigExpand[Cos[2x]]").unwrap(),
      "Cos[x]^2 - Sin[x]^2"
    );
  }

  #[test]
  fn sin_triple_angle() {
    assert_eq!(
      interpret("TrigExpand[Sin[3x]]").unwrap(),
      "3*Cos[x]^2*Sin[x] - Sin[x]^3"
    );
  }

  #[test]
  fn cos_triple_angle() {
    assert_eq!(
      interpret("TrigExpand[Cos[3x]]").unwrap(),
      "Cos[x]^3 - 3*Cos[x]*Sin[x]^2"
    );
  }

  #[test]
  fn sin_sum() {
    assert_eq!(
      interpret("TrigExpand[Sin[a + b]]").unwrap(),
      "Cos[b]*Sin[a] + Cos[a]*Sin[b]"
    );
  }

  #[test]
  fn cos_sum() {
    assert_eq!(
      interpret("TrigExpand[Cos[a + b]]").unwrap(),
      "Cos[a]*Cos[b] - Sin[a]*Sin[b]"
    );
  }

  #[test]
  fn tan_double_angle() {
    assert_eq!(
      interpret("TrigExpand[Tan[2x]]").unwrap(),
      "(2*Cos[x]*Sin[x])/(Cos[x]^2 - Sin[x]^2)"
    );
  }

  #[test]
  fn sinh_double_angle() {
    assert_eq!(
      interpret("TrigExpand[Sinh[2x]]").unwrap(),
      "2*Cosh[x]*Sinh[x]"
    );
  }

  #[test]
  fn cosh_double_angle() {
    assert_eq!(
      interpret("TrigExpand[Cosh[2x]]").unwrap(),
      "Cosh[x]^2 + Sinh[x]^2"
    );
  }

  #[test]
  fn sin_no_expand() {
    // Sin[x] alone should not be expanded
    assert_eq!(interpret("TrigExpand[Sin[x]]").unwrap(), "Sin[x]");
  }

  #[test]
  fn non_trig_passthrough() {
    // Non-trig expressions should pass through
    assert_eq!(
      interpret("TrigExpand[x + Sin[2y]]").unwrap(),
      "x + 2*Cos[y]*Sin[y]"
    );
  }

  #[test]
  fn sin_quadruple_angle() {
    assert_eq!(
      interpret("TrigExpand[Sin[4x]]").unwrap(),
      "4*Cos[x]^3*Sin[x] - 4*Cos[x]*Sin[x]^3"
    );
  }

  #[test]
  fn distributes_product_over_sum() {
    // Regression: TrigExpand should distribute Times over Plus.
    assert_eq!(
      interpret("TrigExpand[Sin[x^2] * Cos[2 x]]").unwrap(),
      "Cos[x]^2*Sin[x^2] - Sin[x]^2*Sin[x^2]"
    );
  }

  #[test]
  fn distributes_sum_times_cos_sum() {
    assert_eq!(
      interpret("TrigExpand[(a + b) Cos[x + y]]").unwrap(),
      "a*Cos[x]*Cos[y] + b*Cos[x]*Cos[y] - a*Sin[x]*Sin[y] - b*Sin[x]*Sin[y]"
    );
  }

  #[test]
  fn expands_squared_sum_alongside_sin() {
    assert_eq!(
      interpret("TrigExpand[Sin[2 x] + (a + b)^2]").unwrap(),
      "a^2 + 2*a*b + b^2 + 2*Cos[x]*Sin[x]"
    );
  }
}

mod fourier_transform {
  use super::*;

  #[test]
  fn gaussian() {
    assert_eq!(
      interpret("FourierTransform[Exp[-t^2], t, w]").unwrap(),
      "1/(Sqrt[2]*E^(w^2/4))"
    );
  }

  #[test]
  fn exp_neg_abs_t() {
    assert_eq!(
      interpret("FourierTransform[Exp[-Abs[t]], t, w]").unwrap(),
      "Sqrt[2/Pi]/(1 + w^2)"
    );
  }

  // F[1/(p + q t^2)] = Sqrt[Pi/2]/Sqrt[p q] * Exp[-Sqrt[p/q] Abs[w]].
  // Verified against wolframscript.
  #[test]
  fn lorentzian() {
    assert_eq!(
      interpret("FourierTransform[1/(1 + t^2), t, w]").unwrap(),
      "Sqrt[Pi/2]/E^Abs[w]"
    );
    assert_eq!(
      interpret("FourierTransform[1/(4 + t^2), t, w]").unwrap(),
      "Sqrt[Pi/2]/(2*E^(2*Abs[w]))"
    );
    // A non-unit t^2 coefficient: p = 3, q = 2, so b = Sqrt[3/2].
    assert_eq!(
      interpret("FourierTransform[1/(3 + 2 t^2), t, w]").unwrap(),
      "Sqrt[Pi/3]/(2*E^(Sqrt[3/2]*Abs[w]))"
    );
    // A numerator constant is pulled out by linearity.
    assert_eq!(
      interpret("FourierTransform[2/(4 + t^2), t, w]").unwrap(),
      "Sqrt[Pi/2]/E^(2*Abs[w])"
    );
  }

  #[test]
  fn dirac_delta() {
    assert_eq!(
      interpret("FourierTransform[DiracDelta[t], t, w]").unwrap(),
      "1/Sqrt[2*Pi]"
    );
  }

  #[test]
  fn constant_one() {
    assert_eq!(
      interpret("FourierTransform[1, t, w]").unwrap(),
      "Sqrt[2*Pi]*DiracDelta[w]"
    );
  }

  #[test]
  fn cos_3t() {
    assert_eq!(
      interpret("FourierTransform[Cos[3 t], t, w]").unwrap(),
      "Sqrt[Pi/2]*DiracDelta[-3 + w] + Sqrt[Pi/2]*DiracDelta[3 + w]"
    );
  }

  #[test]
  fn sin_t() {
    assert_eq!(
      interpret("FourierTransform[Sin[t], t, w]").unwrap(),
      "I*Sqrt[Pi/2]*DiracDelta[-1 + w] - I*Sqrt[Pi/2]*DiracDelta[1 + w]"
    );
  }

  #[test]
  fn reciprocal_t() {
    assert_eq!(
      interpret("FourierTransform[1/t, t, w]").unwrap(),
      "(I*Pi*Sign[w])/Sqrt[2*Pi]"
    );
  }

  #[test]
  fn linearity_constant_factor() {
    assert_eq!(
      interpret("FourierTransform[3*Exp[-t^2], t, w]").unwrap(),
      "3/(Sqrt[2]*E^(w^2/4))"
    );
  }

  #[test]
  fn linearity_sum() {
    assert_eq!(
      interpret("FourierTransform[Sin[t] + Cos[t], t, w]").unwrap(),
      "(1 + I)*Sqrt[Pi/2]*DiracDelta[-1 + w] + (1 - I)*Sqrt[Pi/2]*DiracDelta[1 + w]"
    );
  }

  #[test]
  fn unevaluated_for_unknown() {
    let result = interpret("FourierTransform[f[t], t, w]").unwrap();
    assert!(
      result.contains("FourierTransform"),
      "Should return unevaluated: {result}"
    );
  }

  #[test]
  fn unit_box_half_width() {
    // FourierTransform[UnitBox[t/2], t, w] = Sqrt[2/Pi] * Sinc[w]
    assert_eq!(
      interpret("FourierTransform[UnitBox[t/2], t, w]").unwrap(),
      "Sqrt[2/Pi]*Sinc[w]"
    );
  }

  #[test]
  fn radial_inverse_sqrt_2d() {
    // FourierTransform[1/Sqrt[x^2 + y^2], {x, y}, {u, v}] = 1/Sqrt[u^2 + v^2]
    assert_eq!(
      interpret("FourierTransform[1/Sqrt[x^2 + y^2], {x, y}, {u, v}]").unwrap(),
      "1/Sqrt[u^2 + v^2]"
    );
  }
}

mod inverse_fourier_transform {
  use super::*;

  #[test]
  fn gaussian() {
    assert_eq!(
      interpret("InverseFourierTransform[Exp[-w^2], w, t]").unwrap(),
      "1/(Sqrt[2]*E^(t^2/4))"
    );
  }

  #[test]
  fn dirac_delta() {
    assert_eq!(
      interpret("InverseFourierTransform[DiracDelta[w], w, t]").unwrap(),
      "1/Sqrt[2*Pi]"
    );
  }

  #[test]
  fn constant() {
    assert_eq!(
      interpret("InverseFourierTransform[1, w, t]").unwrap(),
      "Sqrt[2*Pi]*DiracDelta[t]"
    );
  }

  // F^-1[1/(p + q w^2)] = Sqrt[Pi/2]/Sqrt[p q] * Exp[-Sqrt[p/q] Abs[t]].
  // Verified against wolframscript.
  #[test]
  fn lorentzian() {
    assert_eq!(
      interpret("InverseFourierTransform[1/(1 + w^2), w, t]").unwrap(),
      "Sqrt[Pi/2]/E^Abs[t]"
    );
    assert_eq!(
      interpret("InverseFourierTransform[1/(9 + w^2), w, t]").unwrap(),
      "Sqrt[Pi/2]/(3*E^(3*Abs[t]))"
    );
  }

  #[test]
  fn unevaluated_for_unknown() {
    let result = interpret("InverseFourierTransform[g[w], w, t]").unwrap();
    assert!(
      result.contains("InverseFourierTransform"),
      "Should return unevaluated: {result}"
    );
  }

  #[test]
  fn sinc_inverts_to_signs_audit_case() {
    // Audit case:
    //   InverseFourierTransform[Sinc[w], w, t]
    //     = (Sqrt[Pi/2]*(Sign[1 - t] + Sign[1 + t]))/2
    assert_eq!(
      interpret("InverseFourierTransform[Sinc[w], w, t]").unwrap(),
      "(Sqrt[Pi/2]*(Sign[1 - t] + Sign[1 + t]))/2"
    );
  }
}

mod trig_reduce {
  use super::*;

  #[test]
  fn rational_multiples_of_sum_arguments_are_distributed() {
    for (code, expected) in [
      ("TrigReduce[Sin[x+y]^2]", "(1 - Cos[2*x + 2*y])/2"),
      (
        "TrigReduce[Cos[x+y]^3]",
        "(3*Cos[x + y] + Cos[3*x + 3*y])/4",
      ),
      ("TrigReduce[Sinh[x+y]^2]", "(-1 + Cosh[2*x + 2*y])/2"),
      ("TrigReduce[Sin[2(x+y)+z]]", "Sin[2*x + 2*y + z]"),
      ("TrigReduce[Sin[(x+y)/3]]", "Sin[x/3 + y/3]"),
      ("TrigReduce[Tan[2(x+y)]]", "Tan[2*x + 2*y]"),
      ("TrigReduce[Sin[(x+y)^2]^2]", "(1 - Cos[2*(x + y)^2])/2"),
      ("TrigReduce[Sin[(a+b)(x+y)]]", "Sin[(a + b)*(x + y)]"),
      ("TrigReduce[Sin[2a(x+y)]]", "Sin[2*a*(x + y)]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn quotient_products_use_product_to_sum() {
    let mut mismatches = Vec::new();
    for (code, expected) in [
      (
        "TrigReduce[Cos[x] Tan[y]]",
        "-1/2*(Sec[y]*(Sin[x - y] - Sin[x + y]))",
      ),
      (
        "TrigReduce[Sin[x] Tan[y]]",
        "((Cos[x - y] - Cos[x + y])*Sec[y])/2",
      ),
      (
        "TrigReduce[Cos[x] Cot[y]]",
        "((Cos[x - y] + Cos[x + y])*Csc[y])/2",
      ),
      (
        "TrigReduce[Sin[x] Cot[y]]",
        "(Csc[y]*(Sin[x - y] + Sin[x + y]))/2",
      ),
      (
        "TrigReduce[Tan[x] Tan[y]]",
        "(Cos[x - y] - Cos[x + y])/(Cos[x - y] + Cos[x + y])",
      ),
      (
        "TrigReduce[Cot[x] Cot[y]]",
        "(Cos[x - y] + Cos[x + y])/(Cos[x - y] - Cos[x + y])",
      ),
      (
        "TrigReduce[Tan[x] Cot[y]]",
        "(-Sin[x - y] - Sin[x + y])/(Sin[x - y] - Sin[x + y])",
      ),
      (
        "TrigReduce[Sinh[x] Tanh[y]]",
        "-1/2*((Cosh[x - y] - Cosh[x + y])*Sech[y])",
      ),
      (
        "TrigReduce[Cosh[x] Tanh[y]]",
        "-1/2*(Sech[y]*(Sinh[x - y] - Sinh[x + y]))",
      ),
      (
        "TrigReduce[Sinh[x] Coth[y]]",
        "(Csch[y]*(Sinh[x - y] + Sinh[x + y]))/2",
      ),
      (
        "TrigReduce[Tanh[x] Tanh[y]]",
        "(-Cosh[x - y] + Cosh[x + y])/(Cosh[x - y] + Cosh[x + y])",
      ),
      ("TrigReduce[Cos[x] Tan[x]]", "Sin[x]"),
      ("TrigReduce[Sin[x] Tan[x]]", "-1/2*((-1 + Cos[2*x])*Sec[x])"),
      (
        "TrigReduce[Cos[x]^3 Tan[x y]]",
        "-1/8*(Sec[x*y]*(3*Sin[x - x*y] + Sin[3*x - x*y] - 3*Sin[x + x*y] - Sin[3*x + x*y]))",
      ),
    ] {
      let actual = interpret(code).unwrap();
      if actual != expected {
        mismatches
          .push(format!("{code}:\n  got: {actual}\n  expected: {expected}"));
      }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
  }

  #[test]
  fn hyperbolic_sum_arguments_have_canonical_signs() {
    assert_eq!(
      interpret("{Sinh[-x+y], Cosh[-x+y], Tanh[-x+y], Coth[-x+y], Sech[-x+y], Csch[-x+y], Sinh[-1+x]}").unwrap(),
      "{-Sinh[x - y], Cosh[x - y], -Tanh[x - y], -Coth[x - y], Sech[x - y], -Csch[x - y], -Sinh[1 - x]}"
    );
  }

  #[test]
  fn sin_squared() {
    assert_eq!(
      interpret("TrigReduce[Sin[x]^2]").unwrap(),
      "(1 - Cos[2*x])/2"
    );
  }

  #[test]
  fn cos_squared() {
    assert_eq!(
      interpret("TrigReduce[Cos[x]^2]").unwrap(),
      "(1 + Cos[2*x])/2"
    );
  }

  #[test]
  fn sum_of_terms_is_combined() {
    // After reducing each term, like terms are collected.
    assert_eq!(interpret("TrigReduce[Sin[x]^2 + Cos[x]^2]").unwrap(), "1");
    assert_eq!(
      interpret("TrigReduce[Sin[x]^2 - Cos[x]^2]").unwrap(),
      "-Cos[2*x]"
    );
    assert_eq!(
      interpret("TrigReduce[Sin[x]^2 + Cos[x]^2 + 1]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("TrigReduce[3 Sin[x]^2 + 3 Cos[x]^2]").unwrap(),
      "3"
    );
  }

  #[test]
  fn sin_cos_product() {
    assert_eq!(
      interpret("TrigReduce[Sin[x] Cos[x]]").unwrap(),
      "Sin[2*x]/2"
    );
  }

  // Mixed powers and products must be fully linearized: reducing one power
  // leaves a residual product (Cos[2x] Sin[x]) that a second pass reduces.
  // Verified against wolframscript.
  #[test]
  fn mixed_power_product_fully_linearizes() {
    assert_eq!(
      interpret("TrigReduce[Cos[x]^2 Sin[x]]").unwrap(),
      "(Sin[x] + Sin[3*x])/4"
    );
    assert_eq!(
      interpret("TrigReduce[Sin[x]^2 Cos[x]]").unwrap(),
      "(Cos[x] - Cos[3*x])/4"
    );
    assert_eq!(
      interpret("TrigReduce[Cos[x]^2 Sin[x]^2]").unwrap(),
      "(1 - Cos[4*x])/8"
    );
    assert_eq!(
      interpret("TrigReduce[Sin[x]^3 Cos[x]^2]").unwrap(),
      "(2*Sin[x] + Sin[3*x] - Sin[5*x])/16"
    );
    // A triple product collapses all the way to a single sine.
    assert_eq!(
      interpret("TrigReduce[Sin[x] Cos[x] Cos[2 x]]").unwrap(),
      "Sin[4*x]/4"
    );
  }

  // Hyperbolic powers and products reduce with the cosh/sinh identities.
  // Verified against wolframscript.
  #[test]
  fn hyperbolic_powers() {
    assert_eq!(
      interpret("TrigReduce[Sinh[x]^2]").unwrap(),
      "(-1 + Cosh[2*x])/2"
    );
    assert_eq!(
      interpret("TrigReduce[Cosh[x]^2]").unwrap(),
      "(1 + Cosh[2*x])/2"
    );
    assert_eq!(
      interpret("TrigReduce[Sinh[x]^3]").unwrap(),
      "(-3*Sinh[x] + Sinh[3*x])/4"
    );
    assert_eq!(
      interpret("TrigReduce[Cosh[x]^3]").unwrap(),
      "(3*Cosh[x] + Cosh[3*x])/4"
    );
    assert_eq!(
      interpret("TrigReduce[Sinh[x]^4]").unwrap(),
      "(3 - 4*Cosh[2*x] + Cosh[4*x])/8"
    );
    assert_eq!(
      interpret("TrigReduce[Sinh[x]^2 + Cosh[x]^2]").unwrap(),
      "Cosh[2*x]"
    );
  }

  #[test]
  fn hyperbolic_products() {
    assert_eq!(
      interpret("TrigReduce[Sinh[x] Cosh[x]]").unwrap(),
      "Sinh[2*x]/2"
    );
    assert_eq!(
      interpret("TrigReduce[Sinh[a] Sinh[b]]").unwrap(),
      "(-Cosh[a - b] + Cosh[a + b])/2"
    );
    assert_eq!(
      interpret("TrigReduce[Cosh[a] Cosh[b]]").unwrap(),
      "(Cosh[a - b] + Cosh[a + b])/2"
    );
    assert_eq!(
      interpret("TrigReduce[Sinh[x] Cosh[y]]").unwrap(),
      "(Sinh[x - y] + Sinh[x + y])/2"
    );
    // Mixed power/product linearizes across the fixed-point iteration.
    assert_eq!(
      interpret("TrigReduce[Cosh[x]^2 Sinh[x]]").unwrap(),
      "(Sinh[x] + Sinh[3*x])/4"
    );
  }

  #[test]
  fn sin_cubed() {
    assert_eq!(
      interpret("TrigReduce[Sin[x]^3]").unwrap(),
      "(3*Sin[x] - Sin[3*x])/4"
    );
  }

  #[test]
  fn cos_cubed() {
    assert_eq!(
      interpret("TrigReduce[Cos[x]^3]").unwrap(),
      "(3*Cos[x] + Cos[3*x])/4"
    );
  }

  #[test]
  fn sin_a_cos_b() {
    assert_eq!(
      interpret("TrigReduce[Sin[a] Cos[b]]").unwrap(),
      "(Sin[a - b] + Sin[a + b])/2"
    );
  }

  #[test]
  fn cos_a_cos_b() {
    assert_eq!(
      interpret("TrigReduce[Cos[a] Cos[b]]").unwrap(),
      "(Cos[a - b] + Cos[a + b])/2"
    );
  }

  #[test]
  fn sin_a_sin_b() {
    assert_eq!(
      interpret("TrigReduce[Sin[a] Sin[b]]").unwrap(),
      "(Cos[a - b] - Cos[a + b])/2"
    );
  }

  #[test]
  fn unevaluated_wrong_args() {
    assert_eq!(interpret("TrigReduce[]").unwrap(), "TrigReduce[]");
  }
}

mod function_domain {
  use super::*;

  #[test]
  fn reciprocal() {
    // FunctionDomain[1/x, x] = x < 0 || x > 0
    assert_eq!(
      interpret("FunctionDomain[1/x, x]").unwrap(),
      "x < 0 || x > 0"
    );
  }

  #[test]
  fn sqrt_x() {
    assert_eq!(interpret("FunctionDomain[Sqrt[x], x]").unwrap(), "x >= 0");
  }

  #[test]
  fn log_x() {
    assert_eq!(interpret("FunctionDomain[Log[x], x]").unwrap(), "x > 0");
  }

  #[test]
  fn polynomial() {
    // No domain restrictions for a polynomial
    assert_eq!(interpret("FunctionDomain[x^2 + 1, x]").unwrap(), "True");
  }

  #[test]
  fn sqrt_x_minus_1() {
    assert_eq!(
      interpret("FunctionDomain[Sqrt[x - 1], x]").unwrap(),
      "x >= 1"
    );
  }

  #[test]
  fn reciprocal_square() {
    // 1/(x^2 - 1) → interval complement of {-1, 1}
    assert_eq!(
      interpret("FunctionDomain[1/(x^2 - 1), x]").unwrap(),
      "x < -1 || Inequality[-1, Less, x, Less, 1] || x > 1"
    );
  }

  #[test]
  fn constant_function() {
    assert_eq!(interpret("FunctionDomain[5, x]").unwrap(), "True");
  }

  #[test]
  fn log_of_sqrt() {
    // Log[Sqrt[x]] → x > 0 && x >= 0 → simplifies to x > 0
    let result = interpret("FunctionDomain[Log[Sqrt[x]], x]").unwrap();
    assert!(
      result.contains('x') && result.contains('0'),
      "Should contain domain constraint: {result}"
    );
  }
}

mod exponential_generating_function {
  use super::*;

  #[test]
  fn egf_constant() {
    clear_state();
    assert_eq!(
      interpret("ExponentialGeneratingFunction[1, n, x]").unwrap(),
      "E^x"
    );
  }

  #[test]
  fn egf_constant_c() {
    clear_state();
    assert_eq!(
      interpret("ExponentialGeneratingFunction[5, n, x]").unwrap(),
      "5*E^x"
    );
  }

  #[test]
  fn egf_variable_n() {
    clear_state();
    assert_eq!(
      interpret("ExponentialGeneratingFunction[n, n, x]").unwrap(),
      "E^x*x"
    );
  }

  #[test]
  fn egf_n_squared() {
    clear_state();
    assert_eq!(
      interpret("ExponentialGeneratingFunction[n^2, n, x]").unwrap(),
      "E^x*x*(1 + x)"
    );
  }

  #[test]
  fn egf_exponential_2n() {
    clear_state();
    assert_eq!(
      interpret("ExponentialGeneratingFunction[2^n, n, x]").unwrap(),
      "E^(2*x)"
    );
  }

  #[test]
  fn egf_exponential_neg1() {
    clear_state();
    assert_eq!(
      interpret("ExponentialGeneratingFunction[(-1)^n, n, x]").unwrap(),
      "E^(-x)"
    );
  }

  #[test]
  fn egf_factorial() {
    clear_state();
    assert_eq!(
      interpret("ExponentialGeneratingFunction[Factorial[n], n, x]").unwrap(),
      "(1 - x)^(-1)"
    );
  }

  #[test]
  fn egf_n_plus_1() {
    clear_state();
    // n + 1 → E^x*(1 + x)
    assert_eq!(
      interpret("ExponentialGeneratingFunction[n + 1, n, x]").unwrap(),
      "E^x*(1 + x)"
    );
  }

  #[test]
  fn egf_constant_times_n() {
    clear_state();
    assert_eq!(
      interpret("ExponentialGeneratingFunction[3*n, n, x]").unwrap(),
      "3*E^x*x"
    );
  }

  #[test]
  fn egf_3_to_n() {
    clear_state();
    assert_eq!(
      interpret("ExponentialGeneratingFunction[3^n, n, x]").unwrap(),
      "E^(3*x)"
    );
  }

  #[test]
  fn egf_n_cubed() {
    clear_state();
    // S(3,1)=1, S(3,2)=3, S(3,3)=1 → x*(1 + 3*x + x^2)
    assert_eq!(
      interpret("ExponentialGeneratingFunction[n^3, n, x]").unwrap(),
      "E^x*x*(1 + 3*x + x^2)"
    );
  }

  #[test]
  fn egf_sin_n() {
    clear_state();
    // EGF[Sin[n], n, x] = Sin[x*Sin[1]] * (Cosh[x*Cos[1]] + Sinh[x*Cos[1]])
    // which equals E^(x*Cos[1]) * Sin[x*Sin[1]]
    assert_eq!(
      interpret("ExponentialGeneratingFunction[Sin[n], n, x]").unwrap(),
      "Sin[x*Sin[1]]*(Cosh[x*Cos[1]] + Sinh[x*Cos[1]])"
    );
  }

  #[test]
  fn egf_unevaluated_unknown() {
    clear_state();
    // Unknown pattern returns unevaluated
    assert_eq!(
      interpret("ExponentialGeneratingFunction[Log[n], n, x]").unwrap(),
      "ExponentialGeneratingFunction[Log[n], n, x]"
    );
  }

  #[test]
  fn egf_zero_power() {
    clear_state();
    // n^0 = 1, so EGF[1, n, x] = E^x
    assert_eq!(
      interpret("ExponentialGeneratingFunction[n^0, n, x]").unwrap(),
      "E^x"
    );
  }
}

// Asymptotic[f, x->x0] = leading series term; Asymptotic[f, {x,x0,n}] = series.
mod asymptotic {
  use super::*;

  #[test]
  fn leading_term_at_zero() {
    assert_eq!(interpret("Asymptotic[Sin[x], x -> 0]").unwrap(), "x");
    assert_eq!(interpret("Asymptotic[Cos[x], x -> 0]").unwrap(), "1");
    assert_eq!(interpret("Asymptotic[Exp[x], x -> 0]").unwrap(), "1");
    assert_eq!(interpret("Asymptotic[Log[1 + x], x -> 0]").unwrap(), "x");
    assert_eq!(
      interpret("Asymptotic[Cos[x] - 1, x -> 0]").unwrap(),
      "-1/2*x^2"
    );
  }

  #[test]
  fn leading_term_of_polynomial() {
    assert_eq!(interpret("Asymptotic[x^2 + x^3, x -> 0]").unwrap(), "x^2");
    assert_eq!(interpret("Asymptotic[1 + x^2, x -> 0]").unwrap(), "1");
    assert_eq!(interpret("Asymptotic[2 + 3 x, x -> 0]").unwrap(), "2");
    assert_eq!(interpret("Asymptotic[x + x^2 + x^3, x -> 0]").unwrap(), "x");
  }

  #[test]
  fn removable_singularity_is_quiet() {
    // Sin[x]/x has a removable singularity at 0; leading term is 1 with no
    // Power::infy / Infinity::indet messages leaking out.
    let r = interpret_with_stdout("Asymptotic[Sin[x]/x, x -> 0]").unwrap();
    assert_eq!(r.result, "1");
    assert!(
      r.warnings.is_empty(),
      "expected no messages, got: {:?}",
      r.warnings
    );
    assert_eq!(interpret("Asymptotic[E^x - 1, x -> 0]").unwrap(), "x");
  }

  #[test]
  fn nonzero_expansion_point() {
    assert_eq!(interpret("Asymptotic[Sin[x], x -> 1]").unwrap(), "Sin[1]");
    assert_eq!(interpret("Asymptotic[1/x, x -> 1]").unwrap(), "1");
  }

  #[test]
  fn constant_is_returned() {
    assert_eq!(interpret("Asymptotic[5, x -> 0]").unwrap(), "5");
  }

  #[test]
  fn order_n_list_form_is_series() {
    assert_eq!(
      interpret("Asymptotic[Sin[x], {x, 0, 5}]").unwrap(),
      "x - x^3/6 + x^5/120"
    );
    assert_eq!(
      interpret("Asymptotic[Log[1 + x], {x, 0, 3}]").unwrap(),
      "x - x^2/2 + x^3/3"
    );
  }
}

mod asymptotic_solve {
  use super::*;

  #[test]
  fn integer_third_arg_unevaluated() {
    clear_state();
    // A plain integer 3rd arg is invalid; Wolfram returns unevaluated
    let result = interpret("AsymptoticSolve[x - 1 == 0, x -> 0, 3]").unwrap();
    assert!(
      result.starts_with("AsymptoticSolve["),
      "expected unevaluated for integer 3rd arg, got {result}"
    );
  }

  #[test]
  fn symbolic_unevaluated() {
    clear_state();
    // With wrong number of args
    let result = interpret("AsymptoticSolve[x^2 - 1]").unwrap();
    assert!(
      result.starts_with("AsymptoticSolve["),
      "expected unevaluated, got {result}"
    );
  }
}

mod fourier_sin_transform {
  use super::*;

  #[test]
  fn exp_decay() {
    clear_state();
    // FourierSinTransform[E^(-a*t), t, w] = Sqrt[2/Pi] * w / (a^2 + w^2)
    let result = interpret("FourierSinTransform[E^(-a*t), t, w]").unwrap();
    assert!(
      result.contains('w') && !result.contains("FourierSinTransform"),
      "expected evaluated result, got {result}"
    );
  }

  #[test]
  fn linearity() {
    clear_state();
    let result = interpret("FourierSinTransform[3*E^(-t), t, w]").unwrap();
    assert!(
      !result.contains("FourierSinTransform"),
      "expected evaluated result, got {result}"
    );
  }

  #[test]
  fn symbolic_unevaluated() {
    clear_state();
    let result = interpret("FourierSinTransform[f[t], t, w]").unwrap();
    assert!(
      result.contains("FourierSinTransform"),
      "expected unevaluated, got {result}"
    );
  }

  #[test]
  fn cos_over_t_symbolic() {
    // FourierSinTransform[Cos[t]/t, t, w] = (Pi - Pi*Sign[1-w])/(2*Sqrt[2*Pi]).
    clear_state();
    assert_eq!(
      interpret("FourierSinTransform[Cos[t]/t, t, w]").unwrap(),
      "(Pi - Pi*Sign[1 - w])/(2*Sqrt[2*Pi])"
    );
  }

  #[test]
  fn cos_over_t_real_w_above_one_audit_case() {
    // Audit case: numeric Real w > 1.
    assert_eq!(
      interpret("FourierSinTransform[Cos[t]/t, t, 1.2]").unwrap(),
      "1.2533141373155003 + 0.*I"
    );
  }

  #[test]
  fn cos_over_t_real_w_below_one() {
    // Numeric Real w < 1 → 0. + 0.*I (matches wolframscript).
    assert_eq!(
      interpret("FourierSinTransform[Cos[t]/t, t, 0.5]").unwrap(),
      "0. + 0.*I"
    );
  }

  #[test]
  fn cos_over_t_integer_w_above_one() {
    // Integer w > 1 → symbolic Pi/Sqrt[2*Pi].
    assert_eq!(
      interpret("FourierSinTransform[Cos[t]/t, t, 2]").unwrap(),
      "Pi/Sqrt[2*Pi]"
    );
  }

  #[test]
  fn cos_over_t_integer_w_equals_one() {
    // w = 1 boundary: Pi/(2*Sqrt[2*Pi]).
    assert_eq!(
      interpret("FourierSinTransform[Cos[t]/t, t, 1]").unwrap(),
      "Pi/(2*Sqrt[2*Pi])"
    );
  }
}

mod fourier_cos_transform {
  use super::*;

  #[test]
  fn exp_decay() {
    clear_state();
    let result = interpret("FourierCosTransform[E^(-a*t), t, w]").unwrap();
    assert!(
      result.contains('a') && !result.contains("FourierCosTransform"),
      "expected evaluated result, got {result}"
    );
  }

  #[test]
  fn symbolic_unevaluated() {
    clear_state();
    let result = interpret("FourierCosTransform[g[t], t, w]").unwrap();
    assert!(
      result.contains("FourierCosTransform"),
      "expected unevaluated, got {result}"
    );
  }

  #[test]
  fn inverse_sqrt() {
    // FourierCosTransform[1/Sqrt[t], t, w] = 1/Sqrt[w]
    clear_state();
    assert_eq!(
      interpret("FourierCosTransform[1/Sqrt[t], t, w]").unwrap(),
      "1/Sqrt[w]"
    );
  }

  #[test]
  fn gaussian() {
    // FourierCosTransform[E^(-t^2), t, w] = 1/(Sqrt[2]*E^(w^2/4))
    clear_state();
    assert_eq!(
      interpret("FourierCosTransform[E^(-t^2), t, w]").unwrap(),
      "1/(Sqrt[2]*E^(w^2/4))"
    );
  }

  #[test]
  fn gaussian_scaled() {
    // FourierCosTransform[E^(-a*t^2), t, w] = E^(-w^2/(4 a))/Sqrt[2 a].
    clear_state();
    let result = interpret("FourierCosTransform[E^(-2*t^2), t, w]").unwrap();
    assert_eq!(result, "1/(2*E^(w^2/8))");
  }

  #[test]
  fn radial_inverse_distance_2d() {
    // 2-D radial FCT: 1/Sqrt[x^2 + y^2] → 1/Sqrt[u^2 + v^2].
    clear_state();
    assert_eq!(
      interpret("FourierCosTransform[1/Sqrt[x^2 + y^2], {x, y}, {u, v}]")
        .unwrap(),
      "1/Sqrt[u^2 + v^2]"
    );
    // Symmetric in the order of {t1, t2}.
    assert_eq!(
      interpret("FourierCosTransform[1/Sqrt[y^2 + x^2], {x, y}, {u, v}]")
        .unwrap(),
      "1/Sqrt[u^2 + v^2]"
    );
  }
}

mod fourier_sin_cos_sqrt {
  use super::*;

  #[test]
  fn fst_inverse_sqrt() {
    // FourierSinTransform[1/Sqrt[t], t, w] = 1/Sqrt[w]
    clear_state();
    assert_eq!(
      interpret("FourierSinTransform[1/Sqrt[t], t, w]").unwrap(),
      "1/Sqrt[w]"
    );
  }
}

mod discrete_convolve {
  use super::*;

  #[test]
  fn finite_sum_case() {
    clear_state();
    // DiscreteConvolve with Piecewise-like expressions
    // Use UnitStep to create finite support:
    // f[n] = UnitStep[n] * UnitStep[2-n] (nonzero for n=0,1,2)
    // DiscreteConvolve on simple expressions
    // For now just test that the function runs and returns something
    let result =
      interpret("DiscreteConvolve[KroneckerDelta[n], KroneckerDelta[m], n, m]")
        .unwrap();
    // The Sum may not simplify the infinite sum, but it should return something
    assert!(!result.is_empty(), "expected non-empty result");
  }

  #[test]
  fn symbolic_unevaluated() {
    clear_state();
    assert_eq!(
      interpret("DiscreteConvolve[f, g, n]").unwrap(),
      "DiscreteConvolve[f, g, n]"
    );
  }

  #[test]
  fn divergent_stays_symbolic_no_leak() {
    // A convolution whose defining sum does not reduce to a closed form must
    // stay symbolic, not leak the internal `Sum[…, {k$dc, -Infinity,
    // Infinity}]`. Matches wolframscript, which also leaves these unevaluated.
    clear_state();
    assert_eq!(
      interpret("DiscreteConvolve[1, 1, n, m]").unwrap(),
      "DiscreteConvolve[1, 1, n, m]"
    );
    let r = interpret("DiscreteConvolve[2^n, 3^n, n, m]").unwrap();
    assert_eq!(r, "DiscreteConvolve[2^n, 3^n, n, m]");
    // No internal summation variable or raw Sum leaks through.
    assert!(!r.contains("$k"), "internal sum variable leaked: {r}");
    assert!(!r.contains("Sum["), "raw Sum leaked: {r}");
  }

  // Convolving with KroneckerDelta[n] leaves the other sequence unchanged (at m).
  #[test]
  fn kronecker_delta_identity() {
    clear_state();
    assert_eq!(
      interpret("DiscreteConvolve[a^n, KroneckerDelta[n], n, m]").unwrap(),
      "a^m"
    );
    assert_eq!(
      interpret("DiscreteConvolve[1, KroneckerDelta[n], n, m]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("DiscreteConvolve[n^2, KroneckerDelta[n], n, m]").unwrap(),
      "m^2"
    );
    assert_eq!(
      interpret("DiscreteConvolve[Sin[n], KroneckerDelta[n], n, m]").unwrap(),
      "Sin[m]"
    );
    assert_eq!(
      interpret("DiscreteConvolve[KroneckerDelta[n], KroneckerDelta[n], n, m]")
        .unwrap(),
      "KroneckerDelta[m]"
    );
  }

  // A shifted delta KroneckerDelta[n - c] shifts the sequence by c.
  #[test]
  fn kronecker_delta_shift() {
    clear_state();
    assert_eq!(
      interpret("DiscreteConvolve[a^n, KroneckerDelta[n - 2], n, m]").unwrap(),
      "a^(-2 + m)"
    );
    // The delta may be either operand (convolution is commutative).
    assert_eq!(
      interpret("DiscreteConvolve[KroneckerDelta[n - 2], a^n, n, m]").unwrap(),
      "a^(-2 + m)"
    );
    assert_eq!(
      interpret("DiscreteConvolve[1, KroneckerDelta[n - 2], n, m]").unwrap(),
      "1"
    );
  }

  // An opaque undefined function of n is left symbolic, matching wolframscript.
  #[test]
  fn kronecker_delta_opaque_unevaluated() {
    clear_state();
    assert_eq!(
      interpret("DiscreteConvolve[g[n], KroneckerDelta[n], n, m]").unwrap(),
      "DiscreteConvolve[g[n], KroneckerDelta[n], n, m]"
    );
  }
}

mod list_fourier_sequence_transform {
  use super::*;

  #[test]
  fn single_element() {
    clear_state();
    assert_eq!(
      interpret("ListFourierSequenceTransform[{5}, omega]").unwrap(),
      "5"
    );
  }

  #[test]
  fn two_elements_symbolic() {
    clear_state();
    let result =
      interpret("ListFourierSequenceTransform[{1, 1}, omega]").unwrap();
    assert!(
      result.contains('E'),
      "expected expression with E, got {result}"
    );
  }

  #[test]
  fn numeric_at_zero() {
    clear_state();
    // At omega = 0, E^0 = 1 for all terms, so sum = 1 + 2 + 3 = 6
    assert_eq!(
      interpret("ListFourierSequenceTransform[{1, 2, 3}, 0]").unwrap(),
      "6"
    );
  }

  #[test]
  fn numeric_at_pi() {
    clear_state();
    // {1.0, 1.0} at omega = 1.0: should produce a complex number
    let result =
      interpret("ListFourierSequenceTransform[{1.0, 1.0}, 1.0]").unwrap();
    // Should contain numeric values (possibly complex)
    assert!(
      !result.contains("ListFourierSequenceTransform"),
      "expected evaluated, got {result}"
    );
  }

  #[test]
  fn symbolic_unevaluated() {
    clear_state();
    assert_eq!(
      interpret("ListFourierSequenceTransform[x]").unwrap(),
      "ListFourierSequenceTransform[x]"
    );
  }

  #[test]
  fn empty_list() {
    clear_state();
    assert_eq!(
      interpret("ListFourierSequenceTransform[{}, omega]").unwrap(),
      "{}"
    );
  }
}

mod frenet_serret_system {
  use super::*;

  #[test]
  fn two_d_parabola() {
    assert_eq!(
      interpret("FrenetSerretSystem[{t, t^2}, t]").unwrap(),
      "{{2/(1 + 4*t^2)^(3/2)}, {{1/Sqrt[1 + 4*t^2], (2*t)/Sqrt[1 + 4*t^2]}, {(-2*t)/Sqrt[1 + 4*t^2], 1/Sqrt[1 + 4*t^2]}}}"
    );
  }

  #[test]
  fn two_d_straight_line() {
    assert_eq!(
      interpret("FrenetSerretSystem[{3*t, 4*t}, t]").unwrap(),
      "{{0}, {{3/5, 4/5}, {-4/5, 3/5}}}"
    );
  }

  #[test]
  fn two_d_symbolic_coefficients() {
    assert_eq!(
      interpret("FrenetSerretSystem[{a*t, b*t^2}, t]").unwrap(),
      "{{(2*a*b)/(a^2 + 4*b^2*t^2)^(3/2)}, {{a/Sqrt[a^2 + 4*b^2*t^2], (2*b*t)/Sqrt[a^2 + 4*b^2*t^2]}, {(-2*b*t)/Sqrt[a^2 + 4*b^2*t^2], a/Sqrt[a^2 + 4*b^2*t^2]}}}"
    );
  }

  #[test]
  fn three_d_straight_line() {
    assert_eq!(
      interpret("FrenetSerretSystem[{t, 0, 0}, t]").unwrap(),
      "{{0, 0}, {{1, 0, 0}, {0, 0, 0}, {0, 0, 0}}}"
    );
  }

  #[test]
  fn three_d_polynomial_curve() {
    // FrenetSerretSystem[{t, t^2, t^3}, t] - tangent vector
    let result =
      interpret("FrenetSerretSystem[{t, t^2, t^3}, t][[2, 1]]").unwrap();
    assert_eq!(
      result,
      "{1/Sqrt[1 + 4*t^2 + 9*t^4], (2*t)/Sqrt[1 + 4*t^2 + 9*t^4], (3*t^2)/Sqrt[1 + 4*t^2 + 9*t^4]}"
    );
  }

  #[test]
  fn scalar_function_treated_as_2d_curve() {
    // FrenetSerretSystem[f[t], t] treats scalar f[t] as the 2D curve {t, f[t]}
    assert_eq!(
      interpret("FrenetSerretSystem[f[t], t]").unwrap(),
      "{{Derivative[2][f][t]/(1 + Derivative[1][f][t]^2)^(3/2)}, {{1/Sqrt[1 + Derivative[1][f][t]^2], Derivative[1][f][t]/Sqrt[1 + Derivative[1][f][t]^2]}, {-(Derivative[1][f][t]/Sqrt[1 + Derivative[1][f][t]^2]), 1/Sqrt[1 + Derivative[1][f][t]^2]}}}"
    );
  }
}

mod asymptotic_integrate {
  use super::*;

  #[test]
  fn exp_neg_x_squared() {
    assert_eq!(
      interpret("AsymptoticIntegrate[Exp[-x^2], x, {x, 0, 5}]").unwrap(),
      "x - x^3/3 + x^5/10"
    );
  }

  #[test]
  fn reciprocal_1_plus_x() {
    assert_eq!(
      interpret("AsymptoticIntegrate[1/(1+x), x, {x, 0, 4}]").unwrap(),
      "x - x^2/2 + x^3/3 - x^4/4"
    );
  }

  #[test]
  fn sin_x() {
    assert_eq!(
      interpret("AsymptoticIntegrate[Sin[x], x, {x, 0, 6}]").unwrap(),
      "-1 + x^2/2 - x^4/24 + x^6/720"
    );
  }

  #[test]
  fn cos_x() {
    assert_eq!(
      interpret("AsymptoticIntegrate[Cos[x], x, {x, 0, 5}]").unwrap(),
      "x - x^3/6 + x^5/120"
    );
  }

  #[test]
  fn polynomial() {
    assert_eq!(
      interpret("AsymptoticIntegrate[x^2, x, {x, 0, 4}]").unwrap(),
      "x^3/3"
    );
  }

  #[test]
  fn definite_sin_tx_rule_form() {
    assert_eq!(
      interpret("AsymptoticIntegrate[Sin[t*x], {t, 0, 1}, x -> 0]").unwrap(),
      "x/2"
    );
  }

  #[test]
  fn definite_sin_tx_list_form_order_5() {
    assert_eq!(
      interpret("AsymptoticIntegrate[Sin[t*x], {t, 0, 1}, {x, 0, 5}]").unwrap(),
      "x/2 - x^3/24 + x^5/720"
    );
  }

  #[test]
  fn definite_cos_tx_rule_form() {
    assert_eq!(
      interpret("AsymptoticIntegrate[Cos[t*x], {t, 0, 1}, x -> 0]").unwrap(),
      "1"
    );
  }

  #[test]
  fn definite_exp_tx_rule_form() {
    assert_eq!(
      interpret("AsymptoticIntegrate[Exp[t*x], {t, 0, 1}, x -> 0]").unwrap(),
      "1"
    );
  }

  #[test]
  fn definite_rule_form_expands_until_nonzero() {
    assert_eq!(
      interpret("AsymptoticIntegrate[(t*x)^2, {t, 0, 1}, x -> 0]").unwrap(),
      "x^2/3"
    );
    assert_eq!(
      interpret("AsymptoticIntegrate[(t*x)^5, {t, 0, 1}, x -> 0]").unwrap(),
      "x^5/6"
    );
  }
}

mod max_limit {
  use super::*;

  #[test]
  fn one_over_x_at_zero() {
    assert_eq!(interpret("MaxLimit[1/x, x -> 0]").unwrap(), "Infinity");
  }

  #[test]
  fn sin_x_over_x_at_zero() {
    assert_eq!(interpret("MaxLimit[Sin[x]/x, x -> 0]").unwrap(), "1");
  }

  #[test]
  fn polynomial_at_infinity() {
    assert_eq!(
      interpret("MaxLimit[x^2, x -> Infinity]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn constant() {
    assert_eq!(interpret("MaxLimit[5, x -> 0]").unwrap(), "5");
  }

  // A bounded trig oscillation has limit superior 1 once its argument grows
  // without bound.
  #[test]
  fn bounded_trig_oscillation() {
    assert_eq!(interpret("MaxLimit[Sin[x], x -> Infinity]").unwrap(), "1");
    assert_eq!(interpret("MaxLimit[Cos[x], x -> Infinity]").unwrap(), "1");
    assert_eq!(interpret("MaxLimit[Sin[x^2], x -> Infinity]").unwrap(), "1");
    assert_eq!(interpret("MaxLimit[Cos[3 x], x -> Infinity]").unwrap(), "1");
    // Argument diverges as x -> 0.
    assert_eq!(interpret("MaxLimit[Sin[1/x], x -> 0]").unwrap(), "1");
    // At a finite point the trig is continuous, so the ordinary value stands.
    assert_eq!(interpret("MaxLimit[Sin[x], x -> 5]").unwrap(), "Sin[5]");
  }
}

mod min_limit {
  use super::*;

  #[test]
  fn one_over_x_at_zero() {
    assert_eq!(interpret("MinLimit[1/x, x -> 0]").unwrap(), "-Infinity");
  }

  #[test]
  fn sin_x_over_x_at_zero() {
    assert_eq!(interpret("MinLimit[Sin[x]/x, x -> 0]").unwrap(), "1");
  }

  #[test]
  fn constant() {
    assert_eq!(interpret("MinLimit[5, x -> 0]").unwrap(), "5");
  }

  // A bounded trig oscillation has limit inferior -1.
  #[test]
  fn bounded_trig_oscillation() {
    assert_eq!(interpret("MinLimit[Sin[x], x -> Infinity]").unwrap(), "-1");
    assert_eq!(interpret("MinLimit[Cos[x], x -> Infinity]").unwrap(), "-1");
    assert_eq!(interpret("MinLimit[Sin[1/x], x -> 0]").unwrap(), "-1");
  }
}

mod arc_curvature {
  use super::*;

  #[test]
  fn parabola_2d() {
    assert_eq!(
      interpret("ArcCurvature[{t, t^2}, t]").unwrap(),
      "2/(1 + 4*t^2)^(3/2)"
    );
  }

  // The result is simplified, so the unit circle has constant curvature 1
  // (1/Sqrt[Cos^2 + Sin^2] reduces to 1).
  #[test]
  fn unit_circle() {
    assert_eq!(interpret("ArcCurvature[{Cos[t], Sin[t]}, t]").unwrap(), "1");
  }

  // A circle of radius 2 has curvature 1/2.
  #[test]
  fn radius_two_circle() {
    assert_eq!(
      interpret("ArcCurvature[{2*Cos[t], 2*Sin[t]}, t]").unwrap(),
      "1/2"
    );
  }

  #[test]
  fn scalar_function() {
    // Scalar treated as {t, f(t)}
    assert_eq!(
      interpret("ArcCurvature[t^2, t]").unwrap(),
      "2/(1 + 4*t^2)^(3/2)"
    );
  }

  #[test]
  fn space_curve_3d() {
    // 3D curve {t, t^2, t^3}
    assert_eq!(
      interpret("ArcCurvature[{t, t^2, t^3}, t]").unwrap(),
      "(2*Sqrt[1 + 9*t^2 + 9*t^4])/(1 + 4*t^2 + 9*t^4)^(3/2)"
    );
  }

  #[test]
  fn straight_line() {
    assert_eq!(interpret("ArcCurvature[{t, 2*t}, t]").unwrap(), "0");
  }

  #[test]
  fn straight_line_3d() {
    assert_eq!(interpret("ArcCurvature[{t, 0, 0}, t]").unwrap(), "0");
  }
}

mod difference_delta {
  use super::*;

  #[test]
  fn constant() {
    assert_eq!(interpret("DifferenceDelta[5, x]").unwrap(), "0");
  }

  #[test]
  fn linear() {
    assert_eq!(interpret("DifferenceDelta[x, x]").unwrap(), "1");
  }

  #[test]
  fn linear_with_coefficients() {
    assert_eq!(interpret("DifferenceDelta[a*x + b, x]").unwrap(), "a");
  }

  #[test]
  fn quadratic() {
    assert_eq!(interpret("DifferenceDelta[x^2, x]").unwrap(), "1 + 2*x");
  }

  #[test]
  fn cubic() {
    assert_eq!(
      interpret("DifferenceDelta[x^3, x]").unwrap(),
      "1 + 3*x + 3*x^2"
    );
  }

  #[test]
  fn symbolic_function() {
    assert_eq!(
      interpret("DifferenceDelta[f[x], x]").unwrap(),
      "-f[x] + f[1 + x]"
    );
  }

  #[test]
  fn sin_function() {
    // Wolfram simplifies to: 2*Sin[1/2]*Sin[(1 + Pi)/2 + x]
    assert_eq!(
      interpret("DifferenceDelta[Sin[x], x]").unwrap(),
      "2*Sin[1/2]*Sin[(1 + Pi)/2 + x]"
    );
  }

  #[test]
  fn cos_function() {
    // Δ Cos[x] = Cos[1 + x] - Cos[x] = -2 Sin[1/2] Sin[1/2 + x], which
    // wolframscript writes with the quarter turn kept inside the argument as
    // one fraction — `2 Sin[d] Cos[(2d + Pi)/2 + f]` — the same shape as the
    // sine's difference.
    assert_eq!(
      interpret("DifferenceDelta[Cos[x], x]").unwrap(),
      "2*Cos[(1 + Pi)/2 + x]*Sin[1/2]"
    );
    assert_eq!(
      interpret("DifferenceDelta[Cos[2*x], x]").unwrap(),
      "2*Cos[(2 + Pi)/2 + 2*x]*Sin[1]"
    );
    assert_eq!(
      interpret("DifferenceDelta[Cos[x], {x, 1, h}]").unwrap(),
      "2*Cos[(h + Pi)/2 + x]*Sin[h/2]"
    );
    // The derivative it defines has to come out as the cosine's own.
    assert_eq!(
      interpret("Limit[DifferenceQuotient[Cos[x], {x, h}], h -> 0]").unwrap(),
      "-Sin[x]"
    );
  }

  #[test]
  fn second_order() {
    // Second-order difference of x^2 is 2
    assert_eq!(interpret("DifferenceDelta[x^2, {x, 2}]").unwrap(), "2");
  }

  #[test]
  fn zeroth_order() {
    // Zeroth-order difference returns the expression itself
    assert_eq!(interpret("DifferenceDelta[x^2, {x, 0}]").unwrap(), "x^2");
  }

  #[test]
  fn with_step_h() {
    // DifferenceDelta[x^2, {x, 1, h}] = (x+h)^2 - x^2 = 2*h*x + h^2
    assert_eq!(
      interpret("DifferenceDelta[x^2, {x, 1, h}]").unwrap(),
      "h^2 + 2*h*x"
    );
  }

  #[test]
  fn independent_variable() {
    // DifferenceDelta[y, x] = 0 when y doesn't depend on x
    assert_eq!(interpret("DifferenceDelta[y, x]").unwrap(), "0");
  }

  #[test]
  fn exponential() {
    // DifferenceDelta[2^x, x] = 2^(x+1) - 2^x = 2^x
    assert_eq!(interpret("DifferenceDelta[2^x, x]").unwrap(), "2^x");
  }

  // A rational summand combines over a common denominator (previously it left
  // an unsimplified `1 + 2 + 2 n` and two separate fractions).
  #[test]
  fn rational_summand() {
    assert_eq!(
      interpret("DifferenceDelta[1/(2 n + 1), n]").unwrap(),
      "-2/((1 + 2*n)*(3 + 2*n))"
    );
    assert_eq!(
      interpret("DifferenceDelta[1/n, n]").unwrap(),
      "-(1/(n*(1 + n)))"
    );
  }

  // With a numeric step wolframscript factors the polynomial result.
  #[test]
  fn numeric_step_factors() {
    assert_eq!(
      interpret("DifferenceDelta[x^2 + x, x]").unwrap(),
      "2*(1 + x)"
    );
    assert_eq!(
      interpret("DifferenceDelta[a*x^2, x]").unwrap(),
      "a*(1 + 2*x)"
    );
    assert_eq!(
      interpret("DifferenceDelta[x^2, {x, 1, 2}]").unwrap(),
      "4*(1 + x)"
    );
    // An irreducible polynomial stays expanded.
    assert_eq!(
      interpret("DifferenceDelta[x^3, x]").unwrap(),
      "1 + 3*x + 3*x^2"
    );
  }

  // With a symbolic step the result stays expanded (not factored).
  #[test]
  fn symbolic_step_stays_expanded() {
    assert_eq!(
      interpret("DifferenceDelta[x^2 + x, {x, 1, h}]").unwrap(),
      "h + h^2 + 2*h*x"
    );
  }
}

// DiscreteShift[f, n] substitutes n -> n+1 in f.
mod discrete_shift {
  use super::*;

  #[test]
  fn basic_shift() {
    assert_eq!(interpret("DiscreteShift[f[n], n]").unwrap(), "f[1 + n]");
    assert_eq!(interpret("DiscreteShift[n^2, n]").unwrap(), "(1 + n)^2");
    assert_eq!(interpret("DiscreteShift[2^n, n]").unwrap(), "2^(1 + n)");
    assert_eq!(interpret("DiscreteShift[Sin[n], n]").unwrap(), "Sin[1 + n]");
    assert_eq!(interpret("DiscreteShift[c, n]").unwrap(), "c");
  }

  #[test]
  fn polynomial_sum_is_expanded() {
    // A top-level Plus result is expanded; a single power/product is not.
    assert_eq!(
      interpret("DiscreteShift[n^2 + 3 n + 1, n]").unwrap(),
      "5 + 5*n + n^2"
    );
    assert_eq!(
      interpret("DiscreteShift[a n^2 + b n, n]").unwrap(),
      "a + b + 2*a*n + b*n + a*n^2"
    );
    assert_eq!(interpret("DiscreteShift[2 n^2, n]").unwrap(), "2*(1 + n)^2");
  }

  #[test]
  fn shift_by_k_via_list() {
    assert_eq!(
      interpret("DiscreteShift[f[n], {n, 2}]").unwrap(),
      "f[2 + n]"
    );
    assert_eq!(
      interpret("DiscreteShift[f[n], {n, -1}]").unwrap(),
      "f[-1 + n]"
    );
  }

  #[test]
  fn multiple_variables() {
    assert_eq!(
      interpret("DiscreteShift[f[n, m], n, m]").unwrap(),
      "f[1 + n, 1 + m]"
    );
  }

  #[test]
  fn threads_over_lists() {
    assert_eq!(
      interpret("DiscreteShift[{n, n^2}, n]").unwrap(),
      "{1 + n, (1 + n)^2}"
    );
  }

  #[test]
  fn one_argument_is_identity() {
    assert_eq!(interpret("DiscreteShift[f[n]]").unwrap(), "f[n]");
  }

  #[test]
  fn non_variable_specifier_emits_ivar() {
    let r = interpret_with_stdout("DiscreteShift[f[n], n, 2]").unwrap();
    assert_eq!(r.result, "DiscreteShift[f[n], n, 2]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("General::ivar: 2 is not a valid variable.")),
      "expected ivar message, got: {:?}",
      r.warnings
    );
  }

  // A rational summand is combined over a common denominator for an integer
  // shift (previously it left the unsimplified `(1 + 2 (1 + n))^-1`).
  #[test]
  fn rational_summand_integer_shift() {
    assert_eq!(
      interpret("DiscreteShift[1/(2 n + 1), n]").unwrap(),
      "(3 + 2*n)^(-1)"
    );
    assert_eq!(
      interpret("DiscreteShift[1/(3 n - 2), n]").unwrap(),
      "(1 + 3*n)^(-1)"
    );
    assert_eq!(
      interpret("DiscreteShift[1/(2 n + 1), {n, 2}]").unwrap(),
      "(5 + 2*n)^(-1)"
    );
    // A mixed sum combines into a single fraction.
    assert_eq!(
      interpret("DiscreteShift[1/(2 n + 1) + n, n]").unwrap(),
      "(4 + 5*n + 2*n^2)/(3 + 2*n)"
    );
  }

  // A symbolic shift is left unfolded (folding would distribute the step).
  #[test]
  fn rational_symbolic_shift_unfolded() {
    assert_eq!(
      interpret("DiscreteShift[1/(2 n + 1), {n, k}]").unwrap(),
      "(1 + 2*(k + n))^(-1)"
    );
  }
}

// DiscreteRatio[f, n] = f(n+1)/f(n), the multiplicative analog of
// DifferenceDelta.
mod discrete_ratio {
  use super::*;

  #[test]
  fn basic_ratio() {
    assert_eq!(
      interpret("DiscreteRatio[f[n], n]").unwrap(),
      "f[1 + n]/f[n]"
    );
    assert_eq!(interpret("DiscreteRatio[2^n, n]").unwrap(), "2");
    assert_eq!(interpret("DiscreteRatio[a^n, n]").unwrap(), "a");
    assert_eq!(interpret("DiscreteRatio[n^2, n]").unwrap(), "(1 + n)^2/n^2");
    assert_eq!(interpret("DiscreteRatio[c, n]").unwrap(), "1");
  }

  #[test]
  fn cancels_common_factors() {
    assert_eq!(interpret("DiscreteRatio[n^2 + n, n]").unwrap(), "(2 + n)/n");
    assert_eq!(interpret("DiscreteRatio[2^n 3^n, n]").unwrap(), "6");
  }

  #[test]
  fn higher_order_applies_operator_repeatedly() {
    assert_eq!(
      interpret("DiscreteRatio[f[n], {n, 3}]").unwrap(),
      "(f[1 + n]^3*f[3 + n])/(f[n]*f[2 + n]^3)"
    );
    // Order 0 is the identity.
    assert_eq!(interpret("DiscreteRatio[f[n], {n, 0}]").unwrap(), "f[n]");
  }

  #[test]
  fn step_in_three_element_spec() {
    assert_eq!(
      interpret("DiscreteRatio[f[n], {n, 1, 2}]").unwrap(),
      "f[2 + n]/f[n]"
    );
    assert_eq!(
      interpret("DiscreteRatio[f[n], {n, 2, 3}]").unwrap(),
      "(f[n]*f[6 + n])/f[3 + n]^2"
    );
  }

  #[test]
  fn multiple_variables_compose() {
    assert_eq!(
      interpret("DiscreteRatio[f[n, m], n, m]").unwrap(),
      "(f[n, m]*f[1 + n, 1 + m])/(f[n, 1 + m]*f[1 + n, m])"
    );
    assert_eq!(interpret("DiscreteRatio[n m, n, m]").unwrap(), "1");
  }

  #[test]
  fn threads_over_lists() {
    assert_eq!(
      interpret("DiscreteRatio[{n, n^2}, n]").unwrap(),
      "{(1 + n)/n, (1 + n)^2/n^2}"
    );
  }

  #[test]
  fn one_argument_is_identity() {
    assert_eq!(interpret("DiscreteRatio[f[n]]").unwrap(), "f[n]");
  }

  #[test]
  fn symbolic_order_stays_unevaluated() {
    assert_eq!(
      interpret("DiscreteRatio[f[n], {n, h}]").unwrap(),
      "DiscreteRatio[f[n], {n, h}]"
    );
  }

  #[test]
  fn bad_specifiers_emit_messages() {
    // A non-variable specifier is an ivar error.
    let r = interpret_with_stdout("DiscreteRatio[f[n], n, 2]").unwrap();
    assert_eq!(r.result, "DiscreteRatio[f[n], n, 2]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("General::ivar: 2 is not a valid variable.")),
      "expected ivar message, got: {:?}",
      r.warnings
    );
    // A non-integer order is a dvar error.
    let r = interpret_with_stdout("DiscreteRatio[f[n], {n, 2.5}]").unwrap();
    assert_eq!(r.result, "DiscreteRatio[f[n], {n, 2.5}]");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "DiscreteRatio::dvar: Ratio specifier {n, 2.5} does not have the form"
      )),
      "expected dvar message, got: {:?}",
      r.warnings
    );
  }

  // Factorial/Gamma/Pochhammer ratios collapse the same way wolframscript
  // reduces them: (n+1)!/n! = n+1, Gamma[n+1]/Gamma[n] = n, etc. Cancel alone
  // leaves these untouched, so DiscreteRatio applies FunctionExpand.
  #[test]
  fn factorial_and_gamma_ratios_reduce() {
    assert_eq!(interpret("DiscreteRatio[n!, n]").unwrap(), "1 + n");
    assert_eq!(interpret("DiscreteRatio[Gamma[n], n]").unwrap(), "n");
    assert_eq!(
      interpret("DiscreteRatio[Pochhammer[n, 3], n]").unwrap(),
      "(3 + n)/n"
    );
    assert_eq!(
      interpret("DiscreteRatio[Binomial[n, 2], n]").unwrap(),
      "(1 + n)/(-1 + n)"
    );
  }
}

mod difference_quotient {
  use super::*;

  #[test]
  fn bare_var_unevaluated() {
    // DifferenceQuotient[f, x] returns unevaluated (only {x, h} form evaluates)
    assert_eq!(
      interpret("DifferenceQuotient[x, x]").unwrap(),
      "DifferenceQuotient[x, x]"
    );
  }

  #[test]
  fn bare_var_quadratic_unevaluated() {
    assert_eq!(
      interpret("DifferenceQuotient[x^2, x]").unwrap(),
      "DifferenceQuotient[x^2, x]"
    );
  }

  #[test]
  fn quadratic_step_h() {
    assert_eq!(
      interpret("DifferenceQuotient[x^2, {x, h}]").unwrap(),
      "h + 2*x"
    );
  }

  #[test]
  fn cubic_step_h() {
    assert_eq!(
      interpret("DifferenceQuotient[x^3, {x, h}]").unwrap(),
      "h^2 + 3*h*x + 3*x^2"
    );
  }

  #[test]
  fn symbolic_function() {
    assert_eq!(
      interpret("DifferenceQuotient[f[x], {x, h}]").unwrap(),
      "(-f[x] + f[h + x])/h"
    );
  }

  #[test]
  fn constant() {
    assert_eq!(interpret("DifferenceQuotient[5, {x, h}]").unwrap(), "0");
  }
}

mod differentiate_integrate_leibniz {
  use woxi::interpret;

  // Full Leibniz rule: the integrand depends on `x` through both the
  // bound variable `u` and `x` directly. Result must include the inner
  // partial-derivative integral.
  #[test]
  fn integrand_depends_on_x_and_variable_bounds() {
    assert_eq!(
      interpret("D[Integrate[f[u, x], {u, a[x], b[x]}], x]").unwrap(),
      "Integrate[Derivative[0, 1][f][u, x], {u, a[x], b[x]}] - \
        f[a[x], x]*Derivative[1][a][x] + f[b[x], x]*Derivative[1][b][x]"
    );
  }

  // Integrand independent of `x`: only the boundary terms should appear,
  // so no `Integrate[...]` term is emitted.
  #[test]
  fn integrand_independent_of_x_with_variable_bounds() {
    assert_eq!(
      interpret("D[Integrate[f[u], {u, a[x], b[x]}], x]").unwrap(),
      "-(f[a[x]]*Derivative[1][a][x]) + f[b[x]]*Derivative[1][b][x]"
    );
  }

  // Fundamental theorem for an indefinite integral: differentiating by the
  // integration variable recovers the integrand.
  #[test]
  fn indefinite_integral_fundamental_theorem() {
    assert_eq!(interpret("D[Integrate[f[x], x], x]").unwrap(), "f[x]");
    assert_eq!(
      interpret("D[Integrate[Sin[x^2], x], x]").unwrap(),
      "Sin[x^2]"
    );
    assert_eq!(
      interpret("D[Integrate[h[x] + f[x], x], x]").unwrap(),
      "f[x] + h[x]"
    );
  }

  // Differentiating an indefinite integral by another variable applies
  // differentiation under the integral sign.
  #[test]
  fn indefinite_integral_other_variable() {
    assert_eq!(interpret("D[Integrate[f[x], x], y]").unwrap(), "0");
    assert_eq!(interpret("D[Integrate[x y, x], y]").unwrap(), "x^2/2");
    assert_eq!(
      interpret("D[Integrate[f[x, y], x], y]").unwrap(),
      "Integrate[Derivative[0, 1][f][x, y], x]"
    );
  }
}

mod integrate_piecewise_definite {
  use super::*;

  // A bounded-support condition (0 < x < 1) integrates only over its support,
  // not to 0 (which the discontinuous default-0 antiderivative produced).
  #[test]
  fn bounded_support() {
    assert_eq!(
      interpret("Integrate[Piecewise[{{1, 0 < x < 1}}], {x, -2, 2}]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Integrate[Piecewise[{{x, 0 < x < 1}}], {x, 0, 1}]").unwrap(),
      "1/2"
    );
    // Integration bounds narrower than the support.
    assert_eq!(
      interpret("Integrate[Piecewise[{{1, 0 < x < 10}}], {x, 2, 5}]").unwrap(),
      "3"
    );
  }

  #[test]
  fn multiple_bounded_pieces() {
    assert_eq!(
      interpret(
        "Integrate[Piecewise[{{1, 0 < x < 1}, {2, 1 < x < 2}}], {x, 0, 2}]"
      )
      .unwrap(),
      "3"
    );
  }

  #[test]
  fn abs_condition() {
    assert_eq!(
      interpret("Integrate[Piecewise[{{1, Abs[x] < 1}}], {x, -2, 2}]").unwrap(),
      "2"
    );
  }

  #[test]
  fn nonconstant_value_over_support() {
    assert_eq!(
      interpret("Integrate[Piecewise[{{x^2, 0 < x < 2}}], {x, -5, 5}]")
        .unwrap(),
      "8/3"
    );
    assert_eq!(
      interpret("Integrate[Piecewise[{{Sin[x], 0 < x < Pi}}], {x, -1, 4}]")
        .unwrap(),
      "2"
    );
  }

  // One-sided and complementary conditions keep working.
  #[test]
  fn one_sided_and_complementary() {
    assert_eq!(
      interpret("Integrate[Piecewise[{{1, x > 0}}], {x, -1, 3}]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret(
        "Integrate[Piecewise[{{x^2, x < 0}, {x, x >= 0}}], {x, -1, 1}]"
      )
      .unwrap(),
      "5/6"
    );
  }

  // A non-zero default holds on the complement of the cases; subtracting the
  // discontinuous piecewise antiderivative gave 2 and 1/2 here.
  #[test]
  fn nonzero_default() {
    assert_eq!(
      interpret("Integrate[Piecewise[{{4 x, x < 1/2}}, 4 - 4 x], {x, 0, 1}]")
        .unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Integrate[Piecewise[{{0, x < 1/2}}, x], {x, 0, 1}]").unwrap(),
      "3/8"
    );
    assert_eq!(
      interpret("Integrate[x Piecewise[{{4 x, x < 1/2}}, 4 - 4 x], {x, 0, 1}]")
        .unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("Integrate[Piecewise[{{1, x < 0}}, E^-x], {x, -1, Infinity}]")
        .unwrap(),
      "2"
    );
  }

  // The first case whose condition holds wins, so overlapping conditions
  // must not add up.
  #[test]
  fn overlapping_conditions() {
    assert_eq!(
      interpret("Integrate[Piecewise[{{1, x < 1}, {2, x < 2}}], {x, 0, 3}]")
        .unwrap(),
      "3"
    );
  }

  #[test]
  fn if_integrand() {
    assert_eq!(
      interpret("Integrate[If[x < 1/2, 4 x, 4 - 4 x], {x, 0, 1}]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Integrate[If[x > 0, x, -x], {x, -1, 1}]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Integrate[If[x < 1/2, 4 x, 4 - 4 x], {x, 1, 0}]").unwrap(),
      "-1"
    );
    // A pure function with an `If` body, as `Derivative` gives it.
    assert_eq!(
      interpret(
        "f = If[# < 1/2, 2 #^2, 4 # - 2 #^2 - 1] &; \
         Integrate[x f'[x], {x, 0, 1}]"
      )
      .unwrap(),
      "1/2"
    );
  }

  #[test]
  fn products_of_switches() {
    assert_eq!(
      interpret(
        "Integrate[If[x < 1/2, 1, 2] Piecewise[{{3, x < 1/4}}, 5], {x, 0, 1}]"
      )
      .unwrap(),
      "7"
    );
    // Mean of the larger of two draws from the tent density.
    assert_eq!(
      interpret(
        "F = If[x < 1/2, 2 x^2, 4 x - 2 x^2 - 1]; \
         Integrate[2 x F If[x < 1/2, 4 x, 4 - 4 x], {x, 0, 1}]"
      )
      .unwrap(),
      "37/60"
    );
  }
}

mod cases {
  use super::super::case_helpers::assert_case;
  use super::*;

  #[test]
  fn integrate_1() {
    assert_case(
      r#"Piecewise[{{0, x <= 0}}, 1]; Integrate[Piecewise[{{1, x <= 0}, {-1, x > 0}}], x]"#,
      r#"Piecewise[{{x, x <= 0}}, -x]"#,
    );
  }
  #[test]
  fn integrate_2() {
    assert_case(
      r#"Piecewise[{{0, x <= 0}}, 1]; Integrate[Piecewise[{{1, x <= 0}, {-1, x > 0}}], x]; Integrate[Piecewise[{{1, x <= 0}, {-1, x > 0}}], {x, -1, 2}]"#,
      r#"-1"#,
    );
  }
  #[test]
  fn piecewise() {
    assert_case(
      r#"Piecewise[{{0, x <= 0}}, 1]; Integrate[Piecewise[{{1, x <= 0}, {-1, x > 0}}], x]; Integrate[Piecewise[{{1, x <= 0}, {-1, x > 0}}], {x, -1, 2}]; Piecewise[{{1, False}}]"#,
      r#"0"#,
    );
  }
  #[test]
  fn d_1() {
    assert_case(
      r#"RealAbs[-3.]; RealAbs[2. + 3. I]; D[RealAbs[x ^ 2], x]"#,
      r#"(2*x^3)/RealAbs[x^2]"#,
    );
  }
  #[test]
  fn integrate_real_abs() {
    // Indefinite integral of RealAbs[x]: (x*RealAbs[x])/2.
    // Derivative recovers RealAbs[x] (away from 0):
    //   d/dx[(x*RealAbs[x])/2] = (RealAbs[x] + x^2/RealAbs[x]) / 2
    //                         = RealAbs[x]  (since x^2/RealAbs[x] = RealAbs[x]).
    assert_case(r#"Integrate[RealAbs[x], x]"#, r#"(x*RealAbs[x])/2"#);
  }
  #[test]
  fn integrate_real_abs_definite() {
    // Definite integrals over symmetric and one-sided intervals.
    assert_case(r#"Integrate[RealAbs[x], {x, 0, 2}]"#, r#"2"#);
    assert_case(r#"Integrate[RealAbs[x], {x, -1, 1}]"#, r#"1"#);
  }
  #[test]
  fn d_2() {
    assert_case(
      r#"RealSign[-3.]; RealSign[2. + 3. I]; D[RealSign[x^2],x]"#,
      r#"2*x*Piecewise[{{0, x^2 != 0}}, Indeterminate]"#,
    );
  }
  #[test]
  fn integrate_3() {
    assert_case(
      r#"RealSign[-3.]; RealSign[2. + 3. I]; D[RealSign[x^2],x]; Integrate[RealSign[u],{u,0,x}]"#,
      r#"Abs[x]"#,
    );
  }
  #[test]
  fn integrate_4() {
    assert_case(
      r#"ArcCos[1]; ArcCos[0]; Integrate[ArcCos[x], {x, -1, 1}]"#,
      r#"Pi"#,
    );
  }
  #[test]
  fn coefficient_list_1() {
    assert_case(
      r#"CoefficientList[(x + 3)^5, x]; CoefficientList[(x + y)^4, x]; CoefficientList[a x^2 + b y^3 + c x + d y + 5, x]; CoefficientList[(x + 2)/(y - 3) + x/(y - 2), x]; CoefficientList[(x + y)^3, z]; CoefficientList[a x^2 + b y^3 + c x + d y + 5, {x, y}]; CoefficientList[(x - 2 y + 3 z)^3, {x, y, z}]; CoefficientList[Series[Log[1-x], {x, 0, 9}], x]"#,
      r#"{0, -1, -1 / 2, -1 / 3, -1 / 4, -1 / 5, -1 / 6, -1 / 7, -1 / 8, -1 / 9}"#,
    );
  }
  #[test]
  fn coefficient_list_2() {
    assert_case(
      r#"CoefficientList[(x + 3)^5, x]; CoefficientList[(x + y)^4, x]; CoefficientList[a x^2 + b y^3 + c x + d y + 5, x]; CoefficientList[(x + 2)/(y - 3) + x/(y - 2), x]; CoefficientList[(x + y)^3, z]; CoefficientList[a x^2 + b y^3 + c x + d y + 5, {x, y}]; CoefficientList[(x - 2 y + 3 z)^3, {x, y, z}]; CoefficientList[Series[Log[1-x], {x, 0, 9}], x]; CoefficientList[Series[2x, {x, 0, 9}], x]"#,
      r#"{0, 2}"#,
    );
  }
  #[test]
  fn limit_1() {
    assert_case(
      r#"Precision[1]; 1 / Infinity; Infinity + 100; Sum[1/x^2, {x, 1, Infinity}]; Limit[1/x, x->0]"#,
      r#"Indeterminate"#,
    );
  }
  #[test]
  fn full_form() {
    assert_case(
      r#"Precision[1]; 1 / Infinity; Infinity + 100; Sum[1/x^2, {x, 1, Infinity}]; Limit[1/x, x->0]; FullForm[Infinity]"#,
      r#"FullForm[Infinity]"#,
    );
  }
  #[test]
  fn d_3() {
    assert_case(r#"D[x^3 + x^2, x]"#, r#"2*x + 3*x^2"#);
  }
  #[test]
  fn d_4() {
    assert_case(r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]"#, r#"2 + 6*x"#);
  }
  #[test]
  fn d_5() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]"#,
      r#"-(Cos[Cos[x]]*Sin[x])"#,
    );
  }
  #[test]
  fn d_6() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]"#,
      r#"-Sin[x]"#,
    );
  }
  #[test]
  fn d_7() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]; D[Cos[t], {t, 2}]"#,
      r#"-Cos[t]"#,
    );
  }
  #[test]
  fn d_8() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]; D[Cos[t], {t, 2}]; D[y, x]"#,
      r#"0"#,
    );
  }
  #[test]
  fn d_9() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]; D[Cos[t], {t, 2}]; D[y, x]; D[x, x]"#,
      r#"1"#,
    );
  }
  #[test]
  fn d_10() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]; D[Cos[t], {t, 2}]; D[y, x]; D[x, x]; D[x + y, x]"#,
      r#"1"#,
    );
  }
  #[test]
  fn d_11() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]; D[Cos[t], {t, 2}]; D[y, x]; D[x, x]; D[x + y, x]; D[f[x], x]"#,
      r#"Derivative[1][f][x]"#,
    );
  }
  #[test]
  fn d_12() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]; D[Cos[t], {t, 2}]; D[y, x]; D[x, x]; D[x + y, x]; D[f[x], x]; D[f[x, x], x]"#,
      r#"Derivative[0, 1][f][x, x] + Derivative[1, 0][f][x, x]"#,
    );
  }
  #[test]
  fn d_13() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]; D[Cos[t], {t, 2}]; D[y, x]; D[x, x]; D[x + y, x]; D[f[x], x]; D[f[x, x], x]; D[f[x, x], x] // InputForm"#,
      r#"InputForm[Derivative[0, 1][f][x, x] + Derivative[1, 0][f][x, x]]"#,
    );
  }
  #[test]
  fn d_14() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]; D[Cos[t], {t, 2}]; D[y, x]; D[x, x]; D[x + y, x]; D[f[x], x]; D[f[x, x], x]; D[f[x, x], x] // InputForm; D[f[2x+1, 2y, x+y], x]"#,
      r#"Derivative[0, 0, 1][f][1 + 2*x, 2*y, x + y] + 2*Derivative[1, 0, 0][f][1 + 2*x, 2*y, x + y]"#,
    );
  }
  #[test]
  fn d_15() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]; D[Cos[t], {t, 2}]; D[y, x]; D[x, x]; D[x + y, x]; D[f[x], x]; D[f[x, x], x]; D[f[x, x], x] // InputForm; D[f[2x+1, 2y, x+y], x]; D[f[x^2, x, 2y], {x,2}, y] // Expand"#,
      r#"2*Derivative[0, 2, 1][f][x^2, x, 2*y] + 4*Derivative[1, 0, 1][f][x^2, x, 2*y] + 8*x*Derivative[1, 1, 1][f][x^2, x, 2*y] + 8*x^2*Derivative[2, 0, 1][f][x^2, x, 2*y]"#,
    );
  }
  #[test]
  fn d_16() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]; D[Cos[t], {t, 2}]; D[y, x]; D[x, x]; D[x + y, x]; D[f[x], x]; D[f[x, x], x]; D[f[x, x], x] // InputForm; D[f[2x+1, 2y, x+y], x]; D[f[x^2, x, 2y], {x,2}, y] // Expand; D[x ^ 3 * Cos[y], {{x, y}}]"#,
      r#"{3*x^2*Cos[y], -(x^3*Sin[y])}"#,
    );
  }
  #[test]
  fn d_17() {
    assert_case(
      r#"D[x^3 + x^2, x]; D[x^3 + x^2, {x, 2}]; D[Sin[Cos[x]], x]; D[Sin[x], {x, 2}]; D[Cos[t], {t, 2}]; D[y, x]; D[x, x]; D[x + y, x]; D[f[x], x]; D[f[x, x], x]; D[f[x, x], x] // InputForm; D[f[2x+1, 2y, x+y], x]; D[f[x^2, x, 2y], {x,2}, y] // Expand; D[x ^ 3 * Cos[y], {{x, y}}]; D[Sin[x] * Cos[y], {{x,y}, 2}]"#,
      r#"{{-(Cos[y]*Sin[x]), -(Cos[x]*Sin[y])}, {-(Cos[x]*Sin[y]), -(Cos[y]*Sin[x])}}"#,
    );
  }
  #[test]
  fn derivative_1() {
    assert_case(r#"Derivative[1][Sin]"#, r#"Cos[#1]&"#);
  }
  #[test]
  fn derivative_2() {
    assert_case(r#"Derivative[1][Sin]; Derivative[3][Sin]"#, r#"-Cos[#1]&"#);
  }
  #[test]
  fn derivative_3() {
    assert_case(
      r#"Derivative[1][Sin]; Derivative[3][Sin]; Derivative[2][# ^ 3&]"#,
      r#"3*(2*#1) & "#,
    );
  }
  #[test]
  fn expr_1() {
    assert_case(
      r#"Derivative[1][Sin]; Derivative[3][Sin]; Derivative[2][# ^ 3&]; Sin'[x]"#,
      r#"Cos[x]"#,
    );
  }
  #[test]
  fn anonymous_function() {
    assert_case(
      r#"Derivative[1][Sin]; Derivative[3][Sin]; Derivative[2][# ^ 3&]; Sin'[x]; (# ^ 4&)''"#,
      r#"4*(3*#1^2) & "#,
    );
  }
  #[test]
  fn divide_1() {
    assert_case(
      r#"Derivative[1][Sin]; Derivative[3][Sin]; Derivative[2][# ^ 3&]; Sin'[x]; (# ^ 4&)''; f'[x] // InputForm"#,
      r#"InputForm[Derivative[1][f][x]]"#,
    );
  }
  #[test]
  fn derivative_4() {
    assert_case(
      r#"Derivative[1][Sin]; Derivative[3][Sin]; Derivative[2][# ^ 3&]; Sin'[x]; (# ^ 4&)''; f'[x] // InputForm; Derivative[1][#2 Sin[#1]+Cos[#2]&]"#,
      r#"#2*Cos[#1] & "#,
    );
  }
  #[test]
  fn derivative_5() {
    assert_case(
      r#"Derivative[1][Sin]; Derivative[3][Sin]; Derivative[2][# ^ 3&]; Sin'[x]; (# ^ 4&)''; f'[x] // InputForm; Derivative[1][#2 Sin[#1]+Cos[#2]&]; Derivative[1,2][#2^3 Sin[#1]+Cos[#2]&]"#,
      r#"Cos[#1]*(3*(2*#2)) & "#,
    );
  }
  #[test]
  fn derivative_6() {
    // `Derivative[m1, …, mk][body &]` returns `0 &` whenever any
    // non-zero `mi` corresponds to a slot beyond the maximum slot index
    // referenced by the body. Here the body uses `#1` and `#2`; the
    // third index `1` differentiates with respect to the absent `#3`,
    // collapsing the whole derivative to `0 &`.
    assert_case(
      r#"Derivative[1][Sin]; Derivative[3][Sin]; Derivative[2][# ^ 3&]; Sin'[x]; (# ^ 4&)''; f'[x] // InputForm; Derivative[1][#2 Sin[#1]+Cos[#2]&]; Derivative[1,2][#2^3 Sin[#1]+Cos[#2]&]; Derivative[1,2,1][#2^3 Sin[#1]+Cos[#2]&]"#,
      r#"0&"#,
    );
  }
  #[test]
  fn derivative_7() {
    assert_case(
      r#"Derivative[1][Sin]; Derivative[3][Sin]; Derivative[2][# ^ 3&]; Sin'[x]; (# ^ 4&)''; f'[x] // InputForm; Derivative[1][#2 Sin[#1]+Cos[#2]&]; Derivative[1,2][#2^3 Sin[#1]+Cos[#2]&]; Derivative[1,2,1][#2^3 Sin[#1]+Cos[#2]&]; Derivative[0,0,0][a+b+c]"#,
      r#"a + b + c"#,
    );
  }
  #[test]
  fn expr_2() {
    assert_case(
      r#"Derivative[1][Sin]; Derivative[3][Sin]; Derivative[2][# ^ 3&]; Sin'[x]; (# ^ 4&)''; f'[x] // InputForm; Derivative[1][#2 Sin[#1]+Cos[#2]&]; Derivative[1,2][#2^3 Sin[#1]+Cos[#2]&]; Derivative[1,2,1][#2^3 Sin[#1]+Cos[#2]&]; Derivative[0,0,0][a+b+c]; f[x_] := x ^ 2; f'[x]"#,
      r#"2*x"#,
    );
  }
  #[test]
  fn derivative_8() {
    assert_case(
      r#"Derivative[1][Sin]; Derivative[3][Sin]; Derivative[2][# ^ 3&]; Sin'[x]; (# ^ 4&)''; f'[x] // InputForm; Derivative[1][#2 Sin[#1]+Cos[#2]&]; Derivative[1,2][#2^3 Sin[#1]+Cos[#2]&]; Derivative[1,2,1][#2^3 Sin[#1]+Cos[#2]&]; Derivative[0,0,0][a+b+c]; f[x_] := x ^ 2; f'[x]; Derivative[2, 1][h]"#,
      r#"Derivative[2, 1][h]"#,
    );
  }
  #[test]
  fn derivative_9() {
    assert_case(
      r#"Derivative[1][Sin]; Derivative[3][Sin]; Derivative[2][# ^ 3&]; Sin'[x]; (# ^ 4&)''; f'[x] // InputForm; Derivative[1][#2 Sin[#1]+Cos[#2]&]; Derivative[1,2][#2^3 Sin[#1]+Cos[#2]&]; Derivative[1,2,1][#2^3 Sin[#1]+Cos[#2]&]; Derivative[0,0,0][a+b+c]; f[x_] := x ^ 2; f'[x]; Derivative[2, 1][h]; Derivative[2, 0, 1, 0][h[g]]"#,
      r#"Derivative[2, 0, 1, 0][h[g]]"#,
    );
  }
  #[test]
  fn derivative_multi_index_named_function() {
    // Regression: `Derivative[n1, ..., nk]` applied directly to a
    // *named-parameter* pure function (`Function[{x, y}, body]`) previously
    // stayed an unevaluated `CurriedCall` — only the slot-based form
    // (`# ^ 2 &`) and a symbol's own `DownValues` were handled. This shows
    // up whenever a Demonstration picks between differently-shaped pure
    // functions (e.g. via `Switch`) and differentiates whichever one comes
    // back, since `Switch`'s branches are themselves `Function[{...}, ...]`
    // literals rather than named symbols.
    assert_eq!(
      interpret("Derivative[1, 0][Function[{a, b}, a^2 + b]]").unwrap(),
      "Function[{a, b}, 2*a]"
    );
  }
  #[test]
  fn derivative_multi_index_named_function_second_arg() {
    assert_eq!(
      interpret("Derivative[0, 1][Function[{a, b}, a^2 + b]]").unwrap(),
      "Function[{a, b}, 1]"
    );
  }
  #[test]
  fn derivative_multi_index_named_function_applied() {
    assert_eq!(
      interpret("Derivative[1, 0][Function[{a, b}, a^2 + b]][3, 4]").unwrap(),
      "6"
    );
  }
  #[test]
  fn derivative_multi_index_named_function_second_order() {
    assert_eq!(
      interpret("Derivative[1, 1][Function[{a, b}, a^2*b^3]][3, 4]").unwrap(),
      "288"
    );
  }
  #[test]
  fn derivative_multi_index_named_function_via_switch() {
    // The realistic shape: a helper returns one of several named-parameter
    // pure functions depending on a string argument, and the caller
    // differentiates whichever one it got back — exactly what a
    // Demonstration's reflective-optics Epilog does when it picks a mirror
    // profile and traces a ray off its slope.
    assert_eq!(
      interpret(concat!(
        "curveShape[kind_] := Switch[kind, ",
        "\"line\", Function[{u, k}, k*u], ",
        "\"quad\", Function[{u, k}, k*u^2]]; ",
        "N[ArcTan[Derivative[1, 0][curveShape[\"quad\"]][2, 3]]]"
      ))
      .unwrap(),
      "1.4876550949064553"
    );
  }
  #[test]
  fn integrate_5() {
    assert_case(
      r#"Integrate[6 x ^ 2 + 3 x ^ 2 - 4 x + 10, x]"#,
      r#"10*x - 2*x^2 + 3*x^3"#,
    );
  }
  #[test]
  fn integrate_6() {
    assert_case(
      r#"Integrate[6 x ^ 2 + 3 x ^ 2 - 4 x + 10, x]; Integrate[Sin[x] ^ 5, x]"#,
      r#"(-5*Cos[x])/8 + (5*Cos[3*x])/48 - Cos[5*x]/80"#,
    );
  }
  #[test]
  fn integrate_7() {
    assert_case(
      r#"Integrate[6 x ^ 2 + 3 x ^ 2 - 4 x + 10, x]; Integrate[Sin[x] ^ 5, x]; Integrate[x ^ 2 + x, {x, 1, 3}]"#,
      r#"38 / 3"#,
    );
  }
  #[test]
  fn integrate_8() {
    assert_case(
      r#"Integrate[6 x ^ 2 + 3 x ^ 2 - 4 x + 10, x]; Integrate[Sin[x] ^ 5, x]; Integrate[x ^ 2 + x, {x, 1, 3}]; Integrate[Sin[x], {x, 0, Pi/2}]"#,
      r#"1"#,
    );
  }
  #[test]
  fn integrate_9() {
    assert_case(
      r#"Integrate[6 x ^ 2 + 3 x ^ 2 - 4 x + 10, x]; Integrate[Sin[x] ^ 5, x]; Integrate[x ^ 2 + x, {x, 1, 3}]; Integrate[Sin[x], {x, 0, Pi/2}]; Integrate[1 / (1 - 4 x + x^2), x]"#,
      // wolframscript answers the irrational-real-root case with ArcTanh,
      // not with the two-Log form this used to assert.
      r#"-(ArcTanh[(-2 + x)/Sqrt[3]]/Sqrt[3])"#,
    );
  }
  #[test]
  fn integrate_10() {
    assert_case(
      r#"Integrate[6 x ^ 2 + 3 x ^ 2 - 4 x + 10, x]; Integrate[Sin[x] ^ 5, x]; Integrate[x ^ 2 + x, {x, 1, 3}]; Integrate[Sin[x], {x, 0, Pi/2}]; Integrate[1 / (1 - 4 x + x^2), x]; Integrate[4 Sin[x] Cos[x], x]"#,
      r#"-2*Cos[x]^2"#,
    );
  }
  #[test]
  fn limit_2() {
    assert_case(r#"Limit[x, x->2]"#, r#"2"#);
  }
  #[test]
  fn limit_3() {
    assert_case(r#"Limit[x, x->2]; Limit[Sin[x] / x, x->0]"#, r#"1"#);
  }
  #[test]
  fn series_1() {
    assert_case(
      r#"Series[1/(1-x),{x,0,2}]"#,
      r#"SeriesData[x, 0, {1, 1, 1}, 0, 3, 1]"#,
    );
  }
  #[test]
  fn o() {
    assert_case(
      r#"Series[1/(1-x),{x,0,2}]; O[x] // FullForm"#,
      r#"FullForm[SeriesData[x, 0, {}, 1, 1, 1]]"#,
    );
  }
  #[test]
  fn integrate_11() {
    assert_case(
      r#"Integrate[1/(x^5 + 11 x + 1), {x, 1, 3}]"#,
      r#"-RootSum[1 + 11*#1 + #1^5 & , Log[1 - #1]/(11 + 5*#1^4) & ] + RootSum[1 + 11*#1 + #1^5 & , Log[3 - #1]/(11 + 5*#1^4) & ]"#,
    );
  }
  #[test]
  fn n() {
    assert_case(
      r#"Integrate[1/(x^5 + 11 x + 1), {x, 1, 3}]; N[%, 50]"#,
      r#"Out[0]"#,
    );
  }
  #[test]
  fn root_sum_1() {
    assert_case(
      r#"Integrate[1/(x^5 + 11 x + 1), {x, 1, 3}]; N[%, 50]; RootSum[#^5 - 11 # + 1 &, (#^2 - 1)/(#^3 - 2 # + c) &]; RootSum[#^5 - 3 # - 7 &, Sin] //N//Chop"#,
      r#"0.2921876302209532"#,
    );
  }
  #[test]
  fn root_sum_2() {
    assert_case(
      r#"Integrate[1/(x^5 + 11 x + 1), {x, 1, 3}]; N[%, 50]; RootSum[#^5 - 11 # + 1 &, (#^2 - 1)/(#^3 - 2 # + c) &]; RootSum[#^5 - 3 # - 7 &, Sin] //N//Chop; RootSum[1+#+#^2+#^3+#^4 &, Log[x + #] &]"#,
      r#"RootSum[1 + #1 + #1^2 + #1^3 + #1^4 & , Log[x + #1] & ]"#,
    );
  }
  #[test]
  fn divide_2() {
    assert_case(
      r#"Integrate[1/(x^5 + 11 x + 1), {x, 1, 3}]; N[%, 50]; RootSum[#^5 - 11 # + 1 &, (#^2 - 1)/(#^3 - 2 # + c) &]; RootSum[#^5 - 3 # - 7 &, Sin] //N//Chop; RootSum[1+#+#^2+#^3+#^4 &, Log[x + #] &]; %//Normal"#,
      r#"Out[0]"#,
    );
  }
  #[test]
  fn set_1() {
    assert_case(
      r#"series = Series[Exp[x^2], {x,0,2}]"#,
      r#"SeriesData[x, 0, {1, 0, 1}, 0, 3, 1]"#,
    );
  }
  #[test]
  fn divide_3() {
    assert_case(
      r#"series = Series[Exp[x^2], {x,0,2}]; series // FullForm"#,
      r#"FullForm[SeriesData[x, 0, {1, 0, 1}, 0, 3, 1]]"#,
    );
  }
  #[test]
  fn series_2() {
    assert_case(
      r#"Series[Exp[Sin[x]], {x, 0, 5}]"#,
      r#"SeriesData[x, 0, {1, 1, 1/2, 0, -1/8, -1/15}, 0, 6, 1]"#,
    );
  }
  #[test]
  fn series_coefficient_1() {
    assert_case(
      r#"Series[Exp[Sin[x]], {x, 0, 5}]; SeriesCoefficient[%, 4]"#,
      r#"SeriesCoefficient[Out[0], 4]"#,
    );
  }
  #[test]
  fn series_coefficient_2() {
    assert_case(
      r#"Series[Exp[Sin[x]], {x, 0, 5}]; SeriesCoefficient[%, 4]; SeriesCoefficient[Exp[Sin[x]], {x, 0, 4}]"#,
      r#"-1 / 8"#,
    );
  }
  #[test]
  fn series_coefficient_3() {
    assert_case(
      r#"Series[Exp[Sin[x]], {x, 0, 5}]; SeriesCoefficient[%, 4]; SeriesCoefficient[Exp[Sin[x]], {x, 0, 4}]; SeriesCoefficient[2x, {x, 0, 2}]"#,
      r#"0"#,
    );
  }
  #[test]
  fn series_coefficient_4() {
    assert_case(
      r#"Series[Exp[Sin[x]], {x, 0, 5}]; SeriesCoefficient[%, 4]; SeriesCoefficient[Exp[Sin[x]], {x, 0, 4}]; SeriesCoefficient[2x, {x, 0, 2}]; SeriesCoefficient[SeriesData[x, c, Table[i^2, {i, 10}], 7, 17, 3], 14/3]"#,
      r#"64"#,
    );
  }
  #[test]
  fn series_coefficient_5() {
    assert_case(
      r#"Series[Exp[Sin[x]], {x, 0, 5}]; SeriesCoefficient[%, 4]; SeriesCoefficient[Exp[Sin[x]], {x, 0, 4}]; SeriesCoefficient[2x, {x, 0, 2}]; SeriesCoefficient[SeriesData[x, c, Table[i^2, {i, 10}], 7, 17, 3], 14/3]; SeriesCoefficient[SeriesData[x, c, Table[i^2, {i, 10}], 7, 17, 3], 6/3]"#,
      r#"0"#,
    );
  }
  #[test]
  fn series_coefficient_6() {
    assert_case(
      r#"Series[Exp[Sin[x]], {x, 0, 5}]; SeriesCoefficient[%, 4]; SeriesCoefficient[Exp[Sin[x]], {x, 0, 4}]; SeriesCoefficient[2x, {x, 0, 2}]; SeriesCoefficient[SeriesData[x, c, Table[i^2, {i, 10}], 7, 17, 3], 14/3]; SeriesCoefficient[SeriesData[x, c, Table[i^2, {i, 10}], 7, 17, 3], 6/3]; SeriesCoefficient[SeriesData[x, c, Table[i^2, {i, 10}], 7, 17, 3], 17/3]"#,
      r#"Indeterminate"#,
    );
  }
  #[test]
  fn set_2() {
    assert_case(
      r#"series = Series[Cosh[x],{x,0,2}]"#,
      r#"SeriesData[x, 0, {1, 0, 1/2}, 0, 3, 1]"#,
    );
  }
  #[test]
  fn head_1() {
    assert_case(
      r#"series = Series[Cosh[x],{x,0,2}]; Head[series]"#,
      r#"SeriesData"#,
    );
  }
  #[test]
  fn divide_4() {
    assert_case(
      r#"series = Series[Cosh[x],{x,0,2}]; Head[series]; series // FullForm"#,
      r#"FullForm[SeriesData[x, 0, {1, 0, 1/2}, 0, 3, 1]]"#,
    );
  }
  #[test]
  fn plus_1() {
    assert_case(
      r#"series = Series[Cosh[x],{x,0,2}]; Head[series]; series // FullForm; series + Series[Sinh[x],{x, 0, 3}]"#,
      r#"SeriesData[x, 0, {1, 1, 1/2}, 0, 3, 1]"#,
    );
  }
  #[test]
  fn series_3() {
    assert_case(
      r#"series = Series[Cosh[x],{x,0,2}]; Head[series]; series // FullForm; series + Series[Sinh[x],{x, 0, 3}]; Series[f[x],{x,0,2}] * g[w]"#,
      r#"SeriesData[x, 0, {f[0]*g[w], g[w]*Derivative[1][f][0], (g[w]*Derivative[2][f][0])/2}, 0, 3, 1]"#,
    );
  }
  #[test]
  fn series_4() {
    assert_case(
      r#"series = Series[Cosh[x],{x,0,2}]; Head[series]; series // FullForm; series + Series[Sinh[x],{x, 0, 3}]; Series[f[x],{x,0,2}] * g[w]; Series[Exp[-a x],{x,0,2}] * Series[Exp[-b x],{x,0,2}]"#,
      r#"SeriesData[x, 0, {1, -a - b, a^2/2 + a*b + b^2/2}, 0, 3, 1]"#,
    );
  }
  #[test]
  fn d_18() {
    assert_case(
      r#"series = Series[Cosh[x],{x,0,2}]; Head[series]; series // FullForm; series + Series[Sinh[x],{x, 0, 3}]; Series[f[x],{x,0,2}] * g[w]; Series[Exp[-a x],{x,0,2}] * Series[Exp[-b x],{x,0,2}]; D[Series[Exp[-a x],{x,0,2}],a]"#,
      r#"SeriesData[x, 0, {-1, a}, 1, 3, 1]"#,
    );
  }
  #[test]
  fn d_solve_1() {
    assert_case(
      r#"DSolve[y''[x] == 0, y[x], x]"#,
      r#"{{y[x] -> C[1] + x*C[2]}}"#,
    );
  }
  #[test]
  fn d_solve_2() {
    assert_case(
      r#"DSolve[y''[x] == 0, y[x], x]; DSolve[y''[x] == y[x], y[x], x]"#,
      r#"{{y[x] -> E^x*C[1] + C[2]/E^x}}"#,
    );
  }
  #[test]
  fn d_solve_3() {
    assert_case(
      r#"DSolve[y''[x] == 0, y[x], x]; DSolve[y''[x] == y[x], y[x], x]; DSolve[y''[x] == y[x], y, x]"#,
      r#"{{y -> Function[{x}, E^x*C[1] + C[2]/E^x]}}"#,
    );
  }
  #[test]
  fn d_solve_4() {
    assert_case(
      r#"DSolve[y''[x] == 0, y[x], x]; DSolve[y''[x] == y[x], y[x], x]; DSolve[y''[x] == y[x], y, x]; DSolve[D[f[x, y], x] / f[x, y] + 3 D[f[x, y], y] / f[x, y] == 2, f, {x, y}]"#,
      r#"{{f -> Function[{x, y}, E^(2*x)*C[1][-3*x + y]]}}"#,
    );
  }
  #[test]
  fn d_solve_5() {
    assert_case(
      r#"DSolve[y''[x] == 0, y[x], x]; DSolve[y''[x] == y[x], y[x], x]; DSolve[y''[x] == y[x], y, x]; DSolve[D[f[x, y], x] / f[x, y] + 3 D[f[x, y], y] / f[x, y] == 2, f, {x, y}]; DSolve[D[f[x, y], x] x + D[f[x, y], y] y == 2, f[x, y], {x, y}]"#,
      r#"{{f[x, y] -> 2*Log[x] + C[1][y/x]}}"#,
    );
  }
  #[test]
  fn d_solve_euler_pde_zero_rhs() {
    // Regression: the `c == 0` case used to leak an unfolded `0*Log[x]` term.
    assert_case(
      r#"DSolve[x D[f[x, y], x] + y D[f[x, y], y] == 0, f, {x, y}]"#,
      r#"{{f -> Function[{x, y}, C[1][y/x]]}}"#,
    );
  }
  #[test]
  fn d_solve_6() {
    assert_case(
      r#"DSolve[y''[x] == 0, y[x], x]; DSolve[y''[x] == y[x], y[x], x]; DSolve[y''[x] == y[x], y, x]; DSolve[D[f[x, y], x] / f[x, y] + 3 D[f[x, y], y] / f[x, y] == 2, f, {x, y}]; DSolve[D[f[x, y], x] x + D[f[x, y], y] y == 2, f[x, y], {x, y}]; DSolve[D[y[x, t], t] + 2 D[y[x, t], x] == 0, y[x, t], {x, t}]"#,
      r#"{{y[x, t] -> C[1][t - x/2]}}"#,
    );
  }
  #[test]
  fn input_form() {
    assert_case(
      r#"InputForm["A string"]; InputForm[f'[x]]; InputForm[Derivative[1, 0][f][x]]"#,
      r#"InputForm[Derivative[1, 0][f][x]]"#,
    );
  }
  #[test]
  fn plus_2() {
    assert_case(
      r#"InputForm["A string"]; InputForm[f'[x]]; InputForm[Derivative[1, 0][f][x]]; 2+F[x] // InputForm"#,
      r#"InputForm[2 + F[x]]"#,
    );
  }
  #[test]
  fn plus_3() {
    assert_case(
      r#"InputForm["A string"]; InputForm[f'[x]]; InputForm[Derivative[1, 0][f][x]]; 2+F[x] // InputForm; 2+F[x] // FullForm"#,
      r#"FullForm[2 + F[x]]"#,
    );
  }
  #[test]
  fn foo_1() {
    // Wolframscript-matched expectation. mathics expected
    // \`InputForm[Bar]\` — the user-defined Format rule rewriting
    // Foo[x] to Bar — but wolframscript -code (and Woxi) keep
    // \`InputForm[Foo[x]]\` because the Format rule only fires inside
    // the front-end's display pipeline, not at top-level OutputForm.
    assert_case(
      r#"InputForm["A string"]; InputForm[f'[x]]; InputForm[Derivative[1, 0][f][x]]; 2+F[x] // InputForm; 2+F[x] // FullForm; Format[Foo[x], InputForm] := Bar; Foo[x] // InputForm"#,
      r#"InputForm[Foo[x]]"#,
    );
  }
  #[test]
  fn foo_2() {
    // mathics applied the user `Format` rule and printed `Baz`, but
    // wolframscript only fires `Format` rules in the front-end display
    // pipeline — at top-level it keeps the bare `Foo[x]` inside the
    // FullForm wrapper. Woxi matches wolframscript.
    assert_case(
      r#"InputForm["A string"]; InputForm[f'[x]]; InputForm[Derivative[1, 0][f][x]]; 2+F[x] // InputForm; 2+F[x] // FullForm; Format[Foo[x], InputForm] := Bar; Foo[x] // InputForm; Format[Foo[x], InputForm] := Baz; Foo[x] // FullForm"#,
      r#"FullForm[Foo[x]]"#,
    );
  }
  #[test]
  fn output_form_1() {
    // mathics rendered the partial-derivative as 2D ASCII art `(1,0)\nf [x]`;
    // wolframscript -code returns the unevaluated wrapper
    // `OutputForm[Derivative[1, 0][f][x]]` verbatim. Woxi matches.
    assert_case(
      r#"OutputForm[f'[x]]; OutputForm[Derivative[1, 0][f][x]]"#,
      r#"OutputForm[Derivative[1, 0][f][x]]"#,
    );
  }
  #[test]
  fn output_form_2() {
    // OutputForm keeps its wrapper to match wolframscript:
    // `OutputForm[{"A string", a + b}]` → `OutputForm[{A string, a + b}]`
    // (strings unquoted inside the OutputForm rendering).
    assert_case(
      r#"OutputForm[f'[x]]; OutputForm[Derivative[1, 0][f][x]]; OutputForm[{"A string", a + b}]"#,
      r#"OutputForm[{A string, a + b}]"#,
    );
  }
  #[test]
  fn list_literal() {
    assert_case(
      r#"OutputForm[f'[x]]; OutputForm[Derivative[1, 0][f][x]]; OutputForm[{"A string", a + b}]; {"A string", a + b}"#,
      r#"{"A string", a + b}"#,
    );
  }
  #[test]
  fn output_form_3() {
    // OutputForm wrapper is now preserved (commit f8941596), so
    // `OutputForm[StringForm[…]]` round-trips through Woxi to the
    // wolframscript-matching string.
    assert_case(
      r#"StringForm["`1` bla `2` blub `3` bla `2`", a, b, c]; StringForm["`2` bla `1` blub `` bla `3`", a, b, c]; StringForm["`-1` bla", a]; StringForm["`2` bla", a]; StringForm["`` is Global`a", a]; StringForm["`` is Global\\`a", a]; OutputForm[StringForm["Integral of f: ``", Integrate[F[x],x]]]"#,
      r#"OutputForm[StringForm[Integral of f: ``, Integrate[F[x], x]]]"#,
    );
  }
  #[test]
  fn standard_form() {
    // mathics rendered StandardForm contents to box-syntax markup;
    // wolframscript -code returns the unevaluated wrapper
    // `StandardForm[StringForm[Integral of f: \`\`, Integrate[F[x], x]]]`
    // verbatim. Woxi matches.
    assert_case(
      r#"StringForm["`1` bla `2` blub `3` bla `2`", a, b, c]; StringForm["`2` bla `1` blub `` bla `3`", a, b, c]; StringForm["`-1` bla", a]; StringForm["`2` bla", a]; StringForm["`` is Global`a", a]; StringForm["`` is Global\\`a", a]; OutputForm[StringForm["Integral of f: ``", Integrate[F[x],x]]]; StandardForm[StringForm["Integral of f: ``", Integrate[F[x],x]]]"#,
      r#"StandardForm[StringForm[Integral of f: ``, Integrate[F[x], x]]]"#,
    );
  }
  #[test]
  fn my_d_1() {
    assert_case(r#"MyD[Sin[f_],x_?NotListQ] := D[f,x]*Cos[f]"#, r#"Null"#);
  }
  #[test]
  fn my_d_2() {
    assert_case(
      r#"MyD[Sin[f_],x_?NotListQ] := D[f,x]*Cos[f]; MyD[Sin[2 x], x]"#,
      r#"MyD[Sin[2*x], x]"#,
    );
  }
  #[test]
  fn d_19() {
    assert_case(
      r#"MyD[Sin[f_],x_?NotListQ] := D[f,x]*Cos[f]; MyD[Sin[2 x], x]; D[Sin[2 x], x]"#,
      r#"2*Cos[2*x]"#,
    );
  }
  #[test]
  fn my_d_3() {
    assert_case(
      r#"MyD[Sin[f_],x_?NotListQ] := D[f,x]*Cos[f]; MyD[Sin[2 x], x]; D[Sin[2 x], x]; MyD[{Sin[2], Sin[4]}, {1, 2}]"#,
      r#"MyD[{Sin[2], Sin[4]}, {1, 2}]"#,
    );
  }
  #[test]
  fn series_5() {
    assert_case(
      r#"Normal[Pi]; Series[Exp[x], {x, 0, 5}]"#,
      r#"SeriesData[x, 0, {1, 1, 1/2, 1/6, 1/24, 1/120}, 0, 6, 1]"#,
    );
  }
  #[test]
  fn normal() {
    assert_case(
      r#"Normal[Pi]; Series[Exp[x], {x, 0, 5}]; Normal[%]"#,
      r#"Out[0]"#,
    );
  }
  #[test]
  fn integrate_12() {
    assert_case(
      r#"FresnelC[{0, Infinity}]; Integrate[Cos[x^2 Pi/2], {x, 0, z}]"#,
      r#"FresnelC[z]"#,
    );
  }
  #[test]
  fn integrate_13() {
    assert_case(
      r#"FresnelS[{0, Infinity}]; Integrate[Sin[x^2 Pi/2], {x, 0, z}]"#,
      r#"FresnelS[z]"#,
    );
  }
  #[test]
  fn d_20() {
    assert_case(
      r#"BesselJ[0, 5.2]; D[BesselJ[n, z], z]"#,
      r#"(BesselJ[-1 + n, z] - BesselJ[1 + n, z])/2"#,
    );
  }
  #[test]
  fn bessel_j() {
    assert_case(
      r#"BesselJ[0, 5.2]; D[BesselJ[n, z], z]; BesselJ[0., 0.]"#,
      r#"1."#,
    );
  }
  // Derivatives of the other cylinder functions: Y/HankelH like J (subtract),
  // I adds the neighbors, K adds and negates.
  #[test]
  fn d_bessel_y_i_k_hankel() {
    assert_case(r#"D[BesselY[0, x], x]"#, r#"-BesselY[1, x]"#);
    assert_case(
      r#"D[BesselY[n, x], x]"#,
      r#"(BesselY[-1 + n, x] - BesselY[1 + n, x])/2"#,
    );
    assert_case(r#"D[BesselI[0, x], x]"#, r#"BesselI[1, x]"#);
    assert_case(
      r#"D[BesselI[n, x], x]"#,
      r#"(BesselI[-1 + n, x] + BesselI[1 + n, x])/2"#,
    );
    assert_case(r#"D[BesselK[0, x], x]"#, r#"-BesselK[1, x]"#);
    assert_case(
      r#"D[BesselK[n, x], x]"#,
      r#"(-BesselK[-1 + n, x] - BesselK[1 + n, x])/2"#,
    );
    assert_case(
      r#"D[HankelH1[n, x], x]"#,
      r#"(HankelH1[-1 + n, x] - HankelH1[1 + n, x])/2"#,
    );
    // Chain rule.
    assert_case(r#"D[BesselK[0, 2 x], x]"#, r#"-2*BesselK[1, 2*x]"#);
  }
  #[test]
  fn series_6() {
    assert_case(
      r#"Table[LucasL[n], {n, 1, 5}]; Series[LucasL[1/2, x], {x, 0, 5}]"#,
      r#"SeriesData[x, 0, {1, 1/4, 1/32, -1/128, -5/2048, 7/8192}, 0, 6, 1]"#,
    );
  }
  #[test]
  fn expr_3() {
    assert_case(
      r#"System`Convert`B64Dump`B64Encode["Hello world"]; System`Convert`B64Dump`B64Decode[%]; System`Convert`B64Dump`B64Encode[Integrate[f[x],{x,0,2}]]"#,
      r#"System`Convert`B64Dump`B64Encode[Integrate[f[x], {x, 0, 2}]]"#,
    );
  }
  #[test]
  fn expr_4() {
    assert_case(
      r#"System`Convert`B64Dump`B64Encode["Hello world"]; System`Convert`B64Dump`B64Decode[%]; System`Convert`B64Dump`B64Encode[Integrate[f[x],{x,0,2}]]; System`Convert`B64Dump`B64Decode[%]"#,
      r#"System`Convert`B64Dump`B64Decode[Out[0]]"#,
    );
  }
  #[test]
  fn series_7() {
    assert_case(
      r#"Series[F[x,z],{x, g[y], 2}, {z, a, 2}]//FullForm"#,
      r#"FullForm[SeriesData[x, g[y], {SeriesData[z, a, {F[g[y], a], Derivative[0, 1][F][g[y], a], Derivative[0, 2][F][g[y], a]/2}, 0, 3, 1], SeriesData[z, a, {Derivative[1, 0][F][g[y], a], Derivative[1, 1][F][g[y], a], Derivative[1, 2][F][g[y], a]/2}, 0, 3, 1], SeriesData[z, a, {Derivative[2, 0][F][g[y], a]/2, Derivative[2, 1][F][g[y], a]/2, Derivative[2, 2][F][g[y], a]/4}, 0, 3, 1]}, 0, 3, 1]]"#,
    );
  }
  #[test]
  fn d_21() {
    assert_case(
      r#"D[Series[F[x,z],{x, g[y], 2}, {z, a, 2}], y]//FullForm"#,
      r#"FullForm[SeriesData[x, g[y], {}, 2, 2, 1]]"#,
    );
  }
  #[test]
  fn series_8() {
    assert_case(
      r#"D[Series[F[x,z],{x, g[y], 2}, {z, a, 2}], y]//FullForm; Series[Exp[x], {x, 0, 2}] * (x ^ (1 / 3))"#,
      r#"SeriesData[x, 0, {1, 0, 0, 1}, 1, 7, 3]"#,
    );
  }
  #[test]
  fn series_9() {
    assert_case(
      r#"D[Series[F[x,z],{x, g[y], 2}, {z, a, 2}], y]//FullForm; Series[Exp[x], {x, 0, 2}] * (x ^ (1 / 3)); Series[Exp[x],{x, 0, 2}]Series[Exp[-y],{y, 0,2}]"#,
      r#"SeriesData[x, 0, {SeriesData[y, 0, {1, -1, 1/2}, 0, 3, 1], SeriesData[y, 0, {1, -1, 1/2}, 0, 3, 1], SeriesData[y, 0, {1/2, -1/2, 1/4}, 0, 3, 1]}, 0, 3, 1]"#,
    );
  }
  #[test]
  fn series_10() {
    assert_case(
      r#"D[Series[F[x,z],{x, g[y], 2}, {z, a, 2}], y]//FullForm; Series[Exp[x], {x, 0, 2}] * (x ^ (1 / 3)); Series[Exp[x],{x, 0, 2}]Series[Exp[-y],{y, 0,2}]; Series[Exp[x],{x, 0, 2}]Series[Exp[-y],{y, 0,2}]//Normal"#,
      r#"1 - y + y^2/2 + x^2*(1/2 - y/2 + y^2/4) + x*(1 - y + y^2/2)"#,
    );
  }
  #[test]
  fn series_11() {
    assert_case(
      r#"D[Series[F[x,z],{x, g[y], 2}, {z, a, 2}], y]//FullForm; Series[Exp[x], {x, 0, 2}] * (x ^ (1 / 3)); Series[Exp[x],{x, 0, 2}]Series[Exp[-y],{y, 0,2}]; Series[Exp[x],{x, 0, 2}]Series[Exp[-y],{y, 0,2}]//Normal; Series[Exp[x],{x,0,3}]-1-x-x^2"#,
      r#"SeriesData[x, 0, {-1/2, 1/6}, 2, 4, 1]"#,
    );
  }
  #[test]
  fn minus_1() {
    assert_case(
      r#"D[Series[F[x,z],{x, g[y], 2}, {z, a, 2}], y]//FullForm; Series[Exp[x], {x, 0, 2}] * (x ^ (1 / 3)); Series[Exp[x],{x, 0, 2}]Series[Exp[-y],{y, 0,2}]; Series[Exp[x],{x, 0, 2}]Series[Exp[-y],{y, 0,2}]//Normal; Series[Exp[x],{x,0,3}]-1-x-x^2; (Series[Exp[x-y],{x, 0, 2},{y, 0 , 2}]//Normal)-(1-(x-y))// ExpandAll"#,
      r#"2*x + x^2/2 - 2*y - x*y - (x^2*y)/2 + y^2/2 + (x*y^2)/2 + (x^2*y^2)/4"#,
    );
  }
  #[test]
  fn time_constrained_1() {
    assert_case(
      r#"TimeConstrained[Integrate[Sin[x]^1000, x];,.001]"#,
      r#"$Aborted"#,
    );
  }
  #[test]
  fn time_constrained_2() {
    assert_case(
      r#"TimeConstrained[Integrate[Sin[x]^1000, x];,.001]; TimeConstrained[Integrate[Cos[x]^1000,x];,.001, Integrate[Cos[x],x]]"#,
      r#"Sin[x]"#,
    );
  }
  // MemoryConstrained: returns the evaluated result if the evaluation
  // stays within the budget; otherwise $Aborted (2-arg form) or the
  // supplied fallback (3-arg form).
  #[test]
  fn memory_constrained_small_result() {
    assert_case(r#"MemoryConstrained[1 + 2, 1000]"#, r#"3"#);
  }
  #[test]
  fn memory_constrained_large_result_aborts() {
    // Range[1000] is a 1000-element list — well over 100 bytes.
    assert_case(r#"MemoryConstrained[Range[1000], 100]"#, r#"$Aborted"#);
  }
  #[test]
  fn memory_constrained_fallback_form() {
    assert_case(
      r#"MemoryConstrained[Range[1000], 100, $Failed]"#,
      r#"$Failed"#,
    );
  }
  // Body that fits returns the result even with the fallback form.
  #[test]
  fn memory_constrained_fallback_unused_when_fits() {
    assert_case(r#"MemoryConstrained[1 + 2, 1000, $Failed]"#, r#"3"#);
  }
  #[test]
  fn d_22() {
    assert_case(r#"D[{y, -x}[2], {x, y}]"#, r#"D[{y, -x}[2], {x, y}]"#);
  }
  #[test]
  fn d_23() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand"#,
      r#"(-2*Sin[x])/3 - (2*x*Cos[x]^2*Sin[x])/3 - (Cos[x]*Sin[x]^2)/3 + (x*Sin[x]^3)/3"#,
    );
  }
  #[test]
  fn d_24() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]"#,
      r#"Derivative[2][f][#1]"#,
    );
  }
  #[test]
  fn d_25() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]"#,
      r#"0"#,
    );
  }
  #[test]
  fn apart_1() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]"#,
      r#"Derivative[2][f][2*x]"#,
    );
  }
  #[test]
  fn apart_2() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]"#,
      r#"Derivative[2][f][2*x]"#,
    );
  }
  #[test]
  fn d_26() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]"#,
      r#"{2*#1}"#,
    );
  }
  #[test]
  fn find_root() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]"#,
      r#"{x -> 2.5}"#,
    );
  }
  #[test]
  fn head_2() {
    // wolframscript dumps the internal `Integrate` package's
    // private-context rules (`Integrate`ImproperDump`f_` etc.) which
    // are wolframscript-installation-specific and not part of
    // Woxi's symbolic-Integrate implementation. Verify the
    // documented contract: `DownValues[Integrate]` returns a List
    // (empty when no user-defined rules exist, matching Woxi).
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; Head[DownValues[Integrate]] === List"#,
      r#"True"#,
    );
  }
  #[test]
  fn definition() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]"#,
      r#"Attributes[Integrate] = {Protected, ReadProtected}

Options[Integrate] := {Assumptions :> $Assumptions, GenerateConditions -> Automatic, GeneratedParameters -> None, PrincipalValue -> False}"#,
    );
  }
  #[test]
  fn integrate_14() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]"#,
      r#"Integrate[Hold[x + x], {x, a, b}]"#,
    );
  }
  #[test]
  fn integrate_15() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]"#,
      r#"Integrate[sin[x], x]"#,
    );
  }
  #[test]
  fn integrate_16() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]"#,
      r#"x^2/2 + 0.2222222222222222*x^(9/2)"#,
    );
  }
  #[test]
  fn integrate_17() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]"#,
      r#"(-"p" + "q")*F[a, "x"]"#,
    );
  }
  #[test]
  fn integrate_18() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]"#,
      r#"(ArcTan*x^2)/2"#,
    );
  }
  #[test]
  fn integrate_19() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]; Integrate[E[x], x]"#,
      r#"Integrate[E[x], x]"#,
    );
  }
  #[test]
  fn integrate_20() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]; Integrate[E[x], x]; Integrate[Exp[-(x/2)^2],{x,-Infinity,+Infinity}]"#,
      r#"2*Sqrt[Pi]"#,
    );
  }
  #[test]
  fn integrate_21() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]; Integrate[E[x], x]; Integrate[Exp[-(x/2)^2],{x,-Infinity,+Infinity}]; Integrate[Exp[-1/(x^2)], x]"#,
      r#"x/E^x^(-2) + Sqrt[Pi]*Erf[x^(-1)]"#,
    );
  }
  #[test]
  fn expression_1() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]; Integrate[E[x], x]; Integrate[Exp[-(x/2)^2],{x,-Infinity,+Infinity}]; Integrate[Exp[-1/(x^2)], x]; True'"#,
      r#"Derivative[1][True]"#,
    );
  }
  #[test]
  fn expression_2() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]; Integrate[E[x], x]; Integrate[Exp[-(x/2)^2],{x,-Infinity,+Infinity}]; Integrate[Exp[-1/(x^2)], x]; True'; False'"#,
      r#"Derivative[1][False]"#,
    );
  }
  #[test]
  fn expression_3() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]; Integrate[E[x], x]; Integrate[Exp[-(x/2)^2],{x,-Infinity,+Infinity}]; Integrate[Exp[-1/(x^2)], x]; True'; False'; List'"#,
      r#"{1}&"#,
    );
  }
  #[test]
  fn expression_4() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]; Integrate[E[x], x]; Integrate[Exp[-(x/2)^2],{x,-Infinity,+Infinity}]; Integrate[Exp[-1/(x^2)], x]; True'; False'; List'; 1'"#,
      r#"0&"#,
    );
  }
  #[test]
  fn minus_2() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]; Integrate[E[x], x]; Integrate[Exp[-(x/2)^2],{x,-Infinity,+Infinity}]; Integrate[Exp[-1/(x^2)], x]; True'; False'; List'; 1'; -1.4'"#,
      r#"-(0&)"#,
    );
  }
  #[test]
  fn divide_5() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]; Integrate[E[x], x]; Integrate[Exp[-(x/2)^2],{x,-Infinity,+Infinity}]; Integrate[Exp[-1/(x^2)], x]; True'; False'; List'; 1'; -1.4'; (2/3)'"#,
      r#"0&"#,
    );
  }
  #[test]
  fn expression_5() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]; Integrate[E[x], x]; Integrate[Exp[-(x/2)^2],{x,-Infinity,+Infinity}]; Integrate[Exp[-1/(x^2)], x]; True'; False'; List'; 1'; -1.4'; (2/3)'; I'"#,
      r#"0&"#,
    );
  }
  #[test]
  fn derivative_10() {
    assert_case(
      r#"D[2/3 Cos[x] - 1/3 x Cos[x] Sin[x] ^ 2,x]//Expand; D[f[#1], {#1,2}]; D[(#1&)[t],{t,4}]; Attributes[f] ={HoldAll}; Apart[f''[x + x]]; Attributes[f] = {}; Apart[f''[x + x]]; D[{#^2}, #]; FindRoot[2.5==x,{x,0}]; DownValues[Integrate]; Definition[Integrate]; Integrate[Hold[x + x], {x, a, b}]; Integrate[sin[x], x]; Integrate[x ^ 3.5 + x, x]; Integrate[F[a, "x"],{x,"p","q"}]; Integrate[ArcTan(x), x]; Integrate[E[x], x]; Integrate[Exp[-(x/2)^2],{x,-Infinity,+Infinity}]; Integrate[Exp[-1/(x^2)], x]; True'; False'; List'; 1'; -1.4'; (2/3)'; I'; Derivative[0,0,1][List]"#,
      r#"{0, 0, 1}&"#,
    );
  }
  #[test]
  fn d_solve_7() {
    assert_case(
      r#"DSolve[f'[x] == f[x], f, x] // FullForm"#,
      r#"FullForm[{{f -> Function[{x}, E^x*C[1]]}}]"#,
    );
  }
  #[test]
  fn d_solve_8() {
    // ReplaceAll on the DSolve result must descend into the
    // `Function[{x}, …]` body so the C[1] → 1 rule fires there.
    assert_case(
      r#"DSolve[f'[x] == f[x], f, x] // FullForm; DSolve[f'[x] == f[x], f, x] /. {C[1] -> 1}"#,
      r#"{{f -> Function[{x}, E^x*1]}}"#,
    );
  }
  #[test]
  fn d_solve_9() {
    assert_case(
      r#"DSolve[f'[x] == f[x], f, x] // FullForm; DSolve[f'[x] == f[x], f, x] /. {C[1] -> 1}; DSolve[f'[x] == f[x], f, x] /. {C -> D}"#,
      r#"{{f -> Function[{x}, E^x*D[1]]}}"#,
    );
  }
  #[test]
  fn d_solve_10() {
    assert_case(
      r#"DSolve[f'[x] == f[x], f, x] // FullForm; DSolve[f'[x] == f[x], f, x] /. {C[1] -> 1}; DSolve[f'[x] == f[x], f, x] /. {C -> D}; DSolve[f'[x] == f[x], f, x] /. {C[1] -> C[0]}"#,
      r#"{{f -> Function[{x}, E^x*C[0]]}}"#,
    );
  }
  #[test]
  fn limit_4() {
    assert_case(r#"Limit[Tan[x], x->Pi/2]"#, r#"Indeterminate"#);
  }
  #[test]
  fn limit_5() {
    assert_case(
      r#"Limit[Tan[x], x->Pi/2]; Limit[Cot[x], x->0]"#,
      r#"Indeterminate"#,
    );
  }
  #[test]
  fn limit_6() {
    assert_case(
      r#"Limit[Tan[x], x->Pi/2]; Limit[Cot[x], x->0]; Limit[Cot[x], x->Infinity]"#,
      r#"Indeterminate"#,
    );
  }
  #[test]
  fn limit_7() {
    assert_case(
      r#"Limit[Tan[x], x->Pi/2]; Limit[Cot[x], x->0]; Limit[Cot[x], x->Infinity]; Limit[Cot[x], x->-Infinity]"#,
      r#"Indeterminate"#,
    );
  }
}

mod ndeigenvalues_diffusion_line {
  use super::*;

  // For 1D Laplacian (DiffusionPDETerm) on Line[{{a}, {b}}] with the
  // default Neumann boundary condition, the eigenvalues are (kπ/L)²
  // for k = 0, 1, 2, … where L = b - a. Both Wolfram's finite elements and
  // Woxi's finite differences return them with small discretization
  // errors.

  fn parse_list(s: &str) -> Vec<f64> {
    s.trim()
      .trim_start_matches('{')
      .trim_end_matches('}')
      .split(',')
      // A numerically found zero mode prints as e.g. `7.3*^-26`.
      .map(|p| p.trim().replace("*^", "e").parse().unwrap())
      .collect()
  }

  fn assert_close(got: f64, expected: f64, msg: &str) {
    let tol = (expected.abs() * 1e-3).max(1e-9);
    assert!(
      (got - expected).abs() < tol,
      "{msg}: got {got}, expected {expected}"
    );
  }

  #[test]
  fn unit_interval_three_modes() {
    let result = interpret(
      "NDEigenvalues[DiffusionPDETerm[{u[x], {x}}], u, \
       Element[{x}, Line[{{0}, {1}}]], 3]",
    )
    .unwrap();
    let xs = parse_list(&result);
    assert_eq!(xs.len(), 3);
    let pi_sq = std::f64::consts::PI.powi(2);
    assert_close(xs[0], 0.0, "λ_0");
    assert_close(xs[1], pi_sq, "λ_1 = π²");
    assert_close(xs[2], 4.0 * pi_sq, "λ_2 = 4π²");
  }

  #[test]
  fn double_interval_three_modes() {
    let result = interpret(
      "NDEigenvalues[DiffusionPDETerm[{u[x], {x}}], u, \
       Element[{x}, Line[{{0}, {2}}]], 3]",
    )
    .unwrap();
    let xs = parse_list(&result);
    let pi = std::f64::consts::PI;
    assert_close(xs[0], 0.0, "λ_0");
    assert_close(xs[1], (pi / 2.0).powi(2), "λ_1 = (π/2)²");
    assert_close(xs[2], pi.powi(2), "λ_2 = π²");
  }

  #[test]
  fn pi_interval_four_modes() {
    let result = interpret(
      "NDEigenvalues[DiffusionPDETerm[{u[x], {x}}], u, \
       Element[{x}, Line[{{0}, {Pi}}]], 4]",
    )
    .unwrap();
    let xs = parse_list(&result);
    assert_close(xs[0], 0.0, "λ_0");
    assert_close(xs[1], 1.0, "λ_1 = 1");
    assert_close(xs[2], 4.0, "λ_2 = 4");
    assert_close(xs[3], 9.0, "λ_3 = 9");
  }
}

mod z_transform {
  use super::*;

  #[test]
  fn polynomial_monomials() {
    assert_eq!(interpret("ZTransform[1, n, z]").unwrap(), "z/(-1 + z)");
    assert_eq!(interpret("ZTransform[n, n, z]").unwrap(), "z/(-1 + z)^2");
    assert_eq!(
      interpret("ZTransform[n^2, n, z]").unwrap(),
      "(z*(1 + z))/(-1 + z)^3"
    );
    assert_eq!(
      interpret("ZTransform[n^3, n, z]").unwrap(),
      "(z*(1 + 4*z + z^2))/(-1 + z)^4"
    );
    assert_eq!(
      interpret("ZTransform[n^4, n, z]").unwrap(),
      "(z*(1 + 11*z + 11*z^2 + z^3))/(-1 + z)^5"
    );
  }

  #[test]
  fn constant_multiples() {
    assert_eq!(interpret("ZTransform[2, n, z]").unwrap(), "(2*z)/(-1 + z)");
    assert_eq!(
      interpret("ZTransform[2 n, n, z]").unwrap(),
      "(2*z)/(-1 + z)^2"
    );
    assert_eq!(
      interpret("ZTransform[2 n^2, n, z]").unwrap(),
      "(2*z*(1 + z))/(-1 + z)^3"
    );
    // Symbols free of n act as constants
    assert_eq!(interpret("ZTransform[x, n, z]").unwrap(), "(x*z)/(-1 + z)");
  }

  #[test]
  fn geometric_sequences() {
    // Symbolic base keeps the (a - z) denominator with a sign wrapper
    assert_eq!(interpret("ZTransform[a^n, n, z]").unwrap(), "-(z/(a - z))");
    // Numeric bases use the canonical (-a + z) order
    assert_eq!(interpret("ZTransform[2^n, n, z]").unwrap(), "z/(-2 + z)");
    // Rational bases clear denominators
    assert_eq!(
      interpret("ZTransform[(1/3)^n, n, z]").unwrap(),
      "(3*z)/(-1 + 3*z)"
    );
  }

  #[test]
  fn polynomial_times_geometric() {
    assert_eq!(
      interpret("ZTransform[n a^n, n, z]").unwrap(),
      "(a*z)/(a - z)^2"
    );
    assert_eq!(
      interpret("ZTransform[n 2^n, n, z]").unwrap(),
      "(2*z)/(-2 + z)^2"
    );
    // Even denominator powers of a rational base flip to a positive
    // constant term: (1 - 3*z)^2, not (-1 + 3*z)^2
    assert_eq!(
      interpret("ZTransform[n/3^n, n, z]").unwrap(),
      "(3*z)/(1 - 3*z)^2"
    );
    assert_eq!(
      interpret("ZTransform[n^2 a^n, n, z]").unwrap(),
      "-((a*z*(a + z))/(a - z)^3)"
    );
    assert_eq!(
      interpret("ZTransform[n^2 2^n, n, z]").unwrap(),
      "(2*z*(2 + z))/(-2 + z)^3"
    );
    // The documentation example
    assert_eq!(
      interpret("ZTransform[n^2/2^n, n, z]").unwrap(),
      "(2*z*(1 + 2*z))/(-1 + 2*z)^3"
    );
  }

  #[test]
  fn inverse_factorial() {
    assert_eq!(interpret("ZTransform[1/n!, n, z]").unwrap(), "E^z^(-1)");
    assert_eq!(interpret("ZTransform[3^n/n!, n, z]").unwrap(), "E^(3/z)");
  }

  // Z{Sin[a n]} = (z Sin[a])/(1 + z^2 - 2 z Cos[a]),
  // Z{Cos[a n]} = (z (z - Cos[a]))/(1 + z^2 - 2 z Cos[a]).
  #[test]
  fn trig_z_transforms() {
    assert_eq!(
      interpret("ZTransform[Sin[n], n, z]").unwrap(),
      "(z*Sin[1])/(1 + z^2 - 2*z*Cos[1])"
    );
    assert_eq!(
      interpret("ZTransform[Cos[n], n, z]").unwrap(),
      "(z*(z - Cos[1]))/(1 + z^2 - 2*z*Cos[1])"
    );
    assert_eq!(
      interpret("ZTransform[Sin[a n], n, z]").unwrap(),
      "(z*Sin[a])/(1 + z^2 - 2*z*Cos[a])"
    );
    assert_eq!(
      interpret("ZTransform[Cos[a n], n, z]").unwrap(),
      "(z*(z - Cos[a]))/(1 + z^2 - 2*z*Cos[a])"
    );
    // Numeric and fractional coefficients.
    assert_eq!(
      interpret("ZTransform[Sin[2 n], n, z]").unwrap(),
      "(z*Sin[2])/(1 + z^2 - 2*z*Cos[2])"
    );
    assert_eq!(
      interpret("ZTransform[Sin[n/2], n, z]").unwrap(),
      "(z*Sin[1/2])/(1 + z^2 - 2*z*Cos[1/2])"
    );
  }

  // UnitStep[n] = 1 for n >= 0, so its Z-transform is z/(z - 1).
  #[test]
  fn unit_step_z_transform() {
    assert_eq!(
      interpret("ZTransform[UnitStep[n], n, z]").unwrap(),
      "z/(-1 + z)"
    );
  }

  #[test]
  fn unsupported_forms_stay_unevaluated() {
    // Sin[n^2] is not a linear a*n argument, so (like wolframscript) there is
    // no closed form. (Sin[a*n] IS supported — see trig_z_transforms below.)
    assert_eq!(
      interpret("ZTransform[Sin[n^2], n, z]").unwrap(),
      "ZTransform[Sin[n^2], n, z]"
    );
    assert_eq!(
      interpret("ZTransform[n^2 + n + 1, n, z]").unwrap(),
      "ZTransform[1 + n + n^2, n, z]"
    );
  }
}

mod inverse_z_transform {
  use super::*;

  #[test]
  fn geometric() {
    assert_eq!(
      interpret("InverseZTransform[z/(z - a), z, n]").unwrap(),
      "a^n"
    );
    assert_eq!(
      interpret("InverseZTransform[z/(z - 1), z, n]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("InverseZTransform[z/(z - 2), z, n]").unwrap(),
      "2^n"
    );
    assert_eq!(
      interpret("InverseZTransform[(3*z)/(-1 + 3*z), z, n]").unwrap(),
      "3^(-n)"
    );
    // Sign-wrapped spelling of the same transform
    assert_eq!(
      interpret("InverseZTransform[-(z/(a - z)), z, n]").unwrap(),
      "a^n"
    );
  }

  #[test]
  fn polynomial_sequences() {
    assert_eq!(
      interpret("InverseZTransform[z/(z - 1)^2, z, n]").unwrap(),
      "n"
    );
    assert_eq!(
      interpret("InverseZTransform[(z*(1 + z))/(-1 + z)^3, z, n]").unwrap(),
      "n^2"
    );
  }

  #[test]
  fn binomial_sequences() {
    assert_eq!(
      interpret("InverseZTransform[z/(z - 1)^3, z, n]").unwrap(),
      "((-1 + n)*n)/2"
    );
    assert_eq!(
      interpret("InverseZTransform[z/(z - 1)^4, z, n]").unwrap(),
      "((-2 + n)*(-1 + n)*n)/6"
    );
  }

  #[test]
  fn polynomial_times_geometric() {
    assert_eq!(
      interpret("InverseZTransform[(a*z)/(a - z)^2, z, n]").unwrap(),
      "a^n*n"
    );
    assert_eq!(
      interpret("InverseZTransform[(2*z)/(-2 + z)^2, z, n]").unwrap(),
      "2^n*n"
    );
    assert_eq!(
      interpret("InverseZTransform[(3*z)/(1 - 3*z)^2, z, n]").unwrap(),
      "n/3^n"
    );
    assert_eq!(
      interpret("InverseZTransform[(2*z*(2 + z))/(-2 + z)^3, z, n]").unwrap(),
      "2^n*n^2"
    );
    assert_eq!(
      interpret("InverseZTransform[-((a*z*(a + z))/(a - z)^3), z, n]").unwrap(),
      "a^n*n^2"
    );
    assert_eq!(
      interpret("InverseZTransform[(2*z*(1 + 2*z))/(-1 + 2*z)^3, z, n]")
        .unwrap(),
      "n^2/2^n"
    );
  }

  #[test]
  fn exponential_forms() {
    assert_eq!(
      interpret("InverseZTransform[E^(1/z), z, n]").unwrap(),
      "n!^(-1)"
    );
    assert_eq!(
      interpret("InverseZTransform[E^(3/z), z, n]").unwrap(),
      "3^n/n!"
    );
  }

  #[test]
  fn constants() {
    assert_eq!(
      interpret("InverseZTransform[(2*z)/(-1 + z), z, n]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("InverseZTransform[(x*z)/(-1 + z), z, n]").unwrap(),
      "x"
    );
    // z-free input is a DiscreteDelta impulse
    assert_eq!(
      interpret("InverseZTransform[1, z, n]").unwrap(),
      "DiscreteDelta[n]"
    );
    assert_eq!(
      interpret("InverseZTransform[5, z, n]").unwrap(),
      "5*DiscreteDelta[n]"
    );
  }

  #[test]
  fn round_trip_with_z_transform() {
    assert_eq!(
      interpret("InverseZTransform[ZTransform[n^2/2^n, n, z], z, n]").unwrap(),
      "n^2/2^n"
    );
    assert_eq!(
      interpret("ZTransform[InverseZTransform[z/(z - 2), z, n], n, z]")
        .unwrap(),
      "z/(-2 + z)"
    );
  }

  #[test]
  fn unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("InverseZTransform[Sin[z], z, n]").unwrap(),
      "InverseZTransform[Sin[z], z, n]"
    );
  }

  /// Regression: a rational function with machine-number coefficients
  /// stayed unevaluated, so sequences tabulated from it never became
  /// numbers. It is inverted through its numeric poles.
  #[test]
  fn machine_coefficients_real_pole() {
    // The closed form is written differently than Wolfram's (which keeps
    // `UnitStep` terms), so it is checked through its values.
    assert_eq!(
      interpret(
        "FreeQ[InverseZTransform[-(0.25 + 1/z)/(1 + 0.25/z), z, m], \
         InverseZTransform]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Table[Evaluate[InverseZTransform[-(0.25 + 1/z)/(1 + 0.25/z), z, m]], \
         {m, 0, 4}]"
      )
      .unwrap(),
      "{-0.25, -0.9375, 0.234375, -0.05859375, 0.0146484375}"
    );
  }

  /// The sequence is the series of the function in 1/z, whatever the
  /// poles: complex-conjugate pairs, and poles at the origin (delays).
  #[test]
  fn machine_coefficients_match_the_series_in_inverse_z() {
    for f in [
      "(2. z^2 + z)/(z^2 - 0.5 z + 0.3)/z^2",
      "(1.5 z^3 - z + 0.2)/((z - 0.5) (z + 0.25) (z^2 + 0.1 z + 0.6))",
      "0.5/z^3 + 2./z",
      "(0.7 z)/(z - 1.5)",
    ] {
      assert_eq!(
        interpret(&format!(
          "Max[Abs[Table[Evaluate[InverseZTransform[{f}, z, m]], {{m, 0, 7}}] - \
           CoefficientList[Normal[Series[{f} /. z -> 1/w, {{w, 0, 7}}]], w, 8]]] \
           < 10^-9"
        ))
        .unwrap(),
        "True",
        "{f}"
      );
    }
  }

  #[test]
  fn machine_coefficients_unsupported_stay_unevaluated() {
    // Not causal (more zeros than poles), a repeated nonzero pole, and a
    // symbolic coefficient.
    for (input, expected) in [
      (
        "InverseZTransform[2.5*z^2, z, m]",
        "InverseZTransform[2.5*z^2, z, m]",
      ),
      (
        "InverseZTransform[1./(z - 0.5)^2, z, m]",
        "InverseZTransform[1./(-0.5 + z)^2, z, m]",
      ),
      (
        "InverseZTransform[(a*z)/(z - 1.5), z, m]",
        "InverseZTransform[(a*z)/(-1.5 + z), z, m]",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected);
    }
  }
}

mod convolve {
  use super::*;

  #[test]
  fn gaussian_pairs() {
    assert_eq!(
      interpret("Convolve[E^(-x^2), E^(-x^2), x, y]").unwrap(),
      "Sqrt[Pi/2]/E^(y^2/2)"
    );
    assert_eq!(
      interpret("Convolve[E^(-x^2), E^(-2*x^2), x, y]").unwrap(),
      "Sqrt[Pi/3]/E^((2*y^2)/3)"
    );
  }

  #[test]
  fn gaussian_pairs_shifted() {
    // A translated Gaussian still matches: the shift carries straight
    // through to the result's argument (regression test for the
    // "Convolutions of Shifted Densities" Demonstration, whose whole point
    // is convolving densities translated by arbitrary amounts).
    assert_eq!(
      interpret("Convolve[E^(-(x-2)^2), E^(-(x-1)^2), x, y]").unwrap(),
      "Sqrt[Pi/2]/E^((-3 + y)^2/2)"
    );
    assert_eq!(
      interpret("Convolve[E^(-(x-2)^2), E^(-2*(x-1)^2), x, y]").unwrap(),
      "Sqrt[Pi/3]/E^((2*(-3 + y)^2)/3)"
    );
  }

  #[test]
  fn gaussian_pairs_from_pdf() {
    // PDF[NormalDistribution[...], x] expands to a reciprocal-of-product
    // form (1/(E^(...)*Sqrt[2 Pi])), not the bare `E^(-a x^2)` shape — this
    // is the form Manipulate demonstrations actually produce, so it must be
    // recognized too, with or without an added shift.
    // The constant folds all the way to 1/(2 Sqrt[Pi]): the two
    // `(2 Pi)^(-1/2)` factors merge into `(2 Pi)^-1`, whose `Pi^-1` then
    // cancels against the `Sqrt[Pi]` of the combined width. The
    // unrationalized `Sqrt[Pi]/(2 Pi)` is what an n-ary `Times` produced
    // before it regrouped after that split.
    assert_eq!(
      interpret("Convolve[PDF[NormalDistribution[0, 1], x], PDF[NormalDistribution[0, 1], x], x, y]").unwrap(),
      "1/(2*E^(y^2/4)*Sqrt[Pi])"
    );
    assert_eq!(
      interpret("Convolve[PDF[NormalDistribution[0, 1], x - 2], PDF[NormalDistribution[0, 1], x - 1], x, y]").unwrap(),
      "1/(2*E^((-3 + y)^2/4)*Sqrt[Pi])"
    );
    // Symbolic shifts (the actual shape used by the Demonstration, where the
    // shift is a Manipulate slider variable rather than a literal number).
    // The square is sign-blind, and wolframscript prints whichever sign of
    // its base is the simpler expression: `s + t - y` (6 nodes) rather than
    // `-s - t + y` (8, each negated term costing a `Times[-1, …]`).
    assert_eq!(
      interpret("Convolve[PDF[NormalDistribution[0, 1], x - t], PDF[NormalDistribution[0, 1], x - s], x, y]").unwrap(),
      "1/(2*E^((s + t - y)^2/4)*Sqrt[Pi])"
    );
    // One symbolic shift: the two signs cost the same five nodes, and the
    // one that does not open with a minus wins.
    assert_eq!(
      interpret("Convolve[PDF[NormalDistribution[0, 1], x - t], PDF[NormalDistribution[0, 1], x], x, y]").unwrap(),
      "1/(2*E^((t - y)^2/4)*Sqrt[Pi])"
    );
    // A shift that is already negative needs no flip — `t + y` is cheaper
    // than `-t - y` either way.
    assert_eq!(
      interpret("Convolve[PDF[NormalDistribution[0, 1], x + t], PDF[NormalDistribution[0, 1], x], x, y]").unwrap(),
      "1/(2*E^((t + y)^2/4)*Sqrt[Pi])"
    );
    // Shifts of opposite sign: `-s + t + y` (6 nodes) beats `s - t - y` (8),
    // so the leading minus stays.
    assert_eq!(
      interpret("Convolve[PDF[NormalDistribution[0, 1], x + t], PDF[NormalDistribution[0, 1], x - s], x, y]").unwrap(),
      "1/(2*E^((-s + t + y)^2/4)*Sqrt[Pi])"
    );
    // The same rule reached through the distribution's mean rather than a
    // shifted argument.
    assert_eq!(
      interpret("Convolve[PDF[NormalDistribution[a, 1], x], PDF[NormalDistribution[b, 1], x], x, y]").unwrap(),
      "1/(2*E^((a + b - y)^2/4)*Sqrt[Pi])"
    );
    // A numeric shift keeps `-1 + y`: its flip `1 - y` costs two nodes more.
    assert_eq!(
      interpret("Convolve[PDF[NormalDistribution[1, 1], x], PDF[NormalDistribution[0, 1], x], x, y]").unwrap(),
      "1/(2*E^((-1 + y)^2/4)*Sqrt[Pi])"
    );
  }

  #[test]
  fn arity_is_four_or_more() {
    use woxi::interpret_with_stdout;
    // Convolve takes 4 or more arguments. Fewer than 4 emits the `argm`
    // (minimum-count) message — not `argrx` — and stays unevaluated,
    // matching wolframscript.
    let r = interpret_with_stdout("Convolve[a, b, c]").unwrap();
    assert_eq!(r.result, "Convolve[a, b, c]");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "Convolve::argm: Convolve called with 3 arguments; 4 or more arguments are expected."
      )),
      "expected argm message, got {:?}",
      r.warnings
    );
    // More than four arguments is a valid arity and stays unevaluated with
    // no message when it cannot be computed symbolically.
    let r5 = interpret_with_stdout("Convolve[a, b, c, d, e]").unwrap();
    assert_eq!(r5.result, "Convolve[a, b, c, d, e]");
    assert!(
      !r5.warnings.iter().any(|w| w.contains("Convolve::")),
      "five arguments should not warn, got {:?}",
      r5.warnings
    );
  }

  #[test]
  fn unit_functions() {
    assert_eq!(
      interpret("Convolve[UnitBox[x], UnitBox[x], x, y]").unwrap(),
      "UnitTriangle[y]"
    );
    assert_eq!(
      interpret("Convolve[UnitStep[x], UnitStep[x], x, y]").unwrap(),
      "y*UnitStep[y]"
    );
  }

  #[test]
  fn exponential_step() {
    assert_eq!(
      interpret("Convolve[Exp[-x]*UnitStep[x], Exp[-x]*UnitStep[x], x, y]")
        .unwrap(),
      "(y*UnitStep[y])/E^y"
    );
    assert_eq!(
      interpret("Convolve[Exp[-2 x]*UnitStep[x], Exp[-2 x]*UnitStep[x], x, y]")
        .unwrap(),
      "(y*UnitStep[y])/E^(2*y)"
    );
  }

  #[test]
  fn dirac_delta_identity() {
    // DiracDelta is the convolution identity
    assert_eq!(
      interpret("Convolve[DiracDelta[x], Sin[x], x, y]").unwrap(),
      "Sin[y]"
    );
    assert_eq!(
      interpret("Convolve[DiracDelta[x], x^2 + 1, x, y]").unwrap(),
      "1 + y^2"
    );
    // Commuted argument order works too
    assert_eq!(
      interpret("Convolve[Sin[x], DiracDelta[x], x, y]").unwrap(),
      "Sin[y]"
    );
  }

  #[test]
  fn unsupported_stays_unevaluated() {
    // Divergent convolution: wolframscript also leaves it unevaluated
    assert_eq!(
      interpret("Convolve[Sin[x], Cos[x], x, y]").unwrap(),
      "Convolve[Sin[x], Cos[x], x, y]"
    );
  }
}

mod function_range {
  use super::*;

  #[test]
  fn polynomials() {
    assert_eq!(interpret("FunctionRange[x^2, x, y]").unwrap(), "y >= 0");
    assert_eq!(
      interpret("FunctionRange[x^2 + 2 x + 3, x, y]").unwrap(),
      "y >= 2"
    );
    // Negative leading coefficient bounds from above
    assert_eq!(
      interpret("FunctionRange[-2 x^2 + 4, x, y]").unwrap(),
      "y <= 4"
    );
    // Non-constant linear and odd powers cover the reals
    assert_eq!(interpret("FunctionRange[2 x + 1, x, y]").unwrap(), "True");
    assert_eq!(interpret("FunctionRange[x^3, x, y]").unwrap(), "True");
    assert_eq!(interpret("FunctionRange[x^4, x, y]").unwrap(), "y >= 0");
  }

  #[test]
  fn trigonometric_and_hyperbolic() {
    assert_eq!(
      interpret("FunctionRange[Sin[x], x, y]").unwrap(),
      "-1 <= y <= 1"
    );
    assert_eq!(interpret("FunctionRange[Tan[x], x, y]").unwrap(), "True");
    // wolframscript prints the constant first for Cosh
    assert_eq!(interpret("FunctionRange[Cosh[x], x, y]").unwrap(), "1 <= y");
    assert_eq!(
      interpret("FunctionRange[Tanh[x], x, y]").unwrap(),
      "-1 < y < 1"
    );
  }

  #[test]
  fn exponential_and_friends() {
    assert_eq!(interpret("FunctionRange[E^x, x, y]").unwrap(), "y > 0");
    assert_eq!(interpret("FunctionRange[Log[x], x, y]").unwrap(), "True");
    assert_eq!(interpret("FunctionRange[Sqrt[x], x, y]").unwrap(), "y >= 0");
    assert_eq!(interpret("FunctionRange[Abs[x], x, y]").unwrap(), "y >= 0");
  }

  #[test]
  fn unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("FunctionRange[Gamma[x], x, y]").unwrap(),
      "FunctionRange[Gamma[x], x, y]"
    );
  }
}

mod fourier_coefficient {
  use super::*;

  #[test]
  fn monomials_symbolic_order() {
    assert_eq!(
      interpret("FourierCoefficient[t, t, n]").unwrap(),
      "Piecewise[{{0, n == 0}}, (I*(-1)^n)/n]"
    );
    assert_eq!(
      interpret("FourierCoefficient[t^2, t, n]").unwrap(),
      "Piecewise[{{Pi^2/3, n == 0}}, (2*(-1)^n)/n^2]"
    );
    assert_eq!(
      interpret("FourierCoefficient[t^3, t, n]").unwrap(),
      "Piecewise[{{0, n == 0}}, (I*(-1)^n*(-6 + n^2*Pi^2))/n^3]"
    );
  }

  #[test]
  fn constants_are_discrete_delta() {
    assert_eq!(
      interpret("FourierCoefficient[1, t, n]").unwrap(),
      "DiscreteDelta[n]"
    );
  }

  #[test]
  fn linear_combination() {
    // The constant only contributes to the n == 0 piece; the coefficient
    // groups with I as (2*I)
    assert_eq!(
      interpret("FourierCoefficient[2 t + 1, t, n]").unwrap(),
      "Piecewise[{{1, n == 0}}, ((2*I)*(-1)^n)/n]"
    );
  }

  #[test]
  fn numeric_orders() {
    assert_eq!(interpret("FourierCoefficient[t, t, 2]").unwrap(), "I/2");
    assert_eq!(
      interpret("FourierCoefficient[t^2, t, 0]").unwrap(),
      "Pi^2/3"
    );
    assert_eq!(interpret("FourierCoefficient[t^2, t, 3]").unwrap(), "-2/9");
    assert_eq!(
      interpret("FourierCoefficient[t^3, t, 1]").unwrap(),
      "-I*(-6 + Pi^2)"
    );
  }

  #[test]
  fn unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("FourierCoefficient[Sin[t], t, n]").unwrap(),
      "FourierCoefficient[Sin[t], t, n]"
    );
  }
}

mod fourier_sin_cos_coefficient {
  use super::*;

  #[test]
  fn sine_monomials() {
    assert_eq!(
      interpret("FourierSinCoefficient[t, t, n]").unwrap(),
      "(-2*(-1)^n)/n"
    );
    assert_eq!(
      interpret("FourierSinCoefficient[t^2, t, n]").unwrap(),
      "(-2*(2 - 2*(-1)^n + (-1)^n*n^2*Pi^2))/(n^3*Pi)"
    );
    assert_eq!(
      interpret("FourierSinCoefficient[t^3, t, n]").unwrap(),
      "(-2*(-1)^n*(-6 + n^2*Pi^2))/n^3"
    );
    assert_eq!(
      interpret("FourierSinCoefficient[1, t, n]").unwrap(),
      "(-2*(-1 + (-1)^n))/(n*Pi)"
    );
    // Scaled monomial
    assert_eq!(
      interpret("FourierSinCoefficient[2 t, t, n]").unwrap(),
      "(-4*(-1)^n)/n"
    );
  }

  #[test]
  fn cosine_monomials() {
    assert_eq!(
      interpret("FourierCosCoefficient[t, t, n]").unwrap(),
      "(2*(-1 + (-1)^n))/(n^2*Pi)"
    );
    assert_eq!(
      interpret("FourierCosCoefficient[t^2, t, n]").unwrap(),
      "(4*(-1)^n)/n^2"
    );
    assert_eq!(
      interpret("FourierCosCoefficient[t^3, t, n]").unwrap(),
      "(6*(2 - 2*(-1)^n + (-1)^n*n^2*Pi^2))/(n^4*Pi)"
    );
    assert_eq!(
      interpret("FourierCosCoefficient[1, t, n]").unwrap(),
      "2*DiscreteDelta[n]"
    );
  }

  #[test]
  fn cosine_zero_order_means() {
    assert_eq!(interpret("FourierCosCoefficient[t, t, 0]").unwrap(), "Pi");
    assert_eq!(
      interpret("FourierCosCoefficient[t^2, t, 0]").unwrap(),
      "(2*Pi^2)/3"
    );
    assert_eq!(
      interpret("FourierCosCoefficient[t^3, t, 0]").unwrap(),
      "Pi^3/2"
    );
  }

  #[test]
  fn numeric_orders() {
    assert_eq!(interpret("FourierSinCoefficient[t, t, 3]").unwrap(), "2/3");
    assert_eq!(
      interpret("FourierCosCoefficient[t^2, t, 4]").unwrap(),
      "1/4"
    );
  }

  #[test]
  fn unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("FourierSinCoefficient[Sin[t], t, n]").unwrap(),
      "FourierSinCoefficient[Sin[t], t, n]"
    );
  }
}

mod binomial_theorem_sum {
  use super::*;

  // Sum[Binomial[N, k] r^k, {k, 0, N}] = (1 + r)^N.
  #[test]
  fn row_sum_is_two_pow_n() {
    assert_eq!(interpret("Sum[Binomial[n, k], {k, 0, n}]").unwrap(), "2^n");
  }

  #[test]
  fn binomial_theorem_symbolic_base() {
    assert_eq!(
      interpret("Sum[Binomial[n, k] x^k, {k, 0, n}]").unwrap(),
      "(1 + x)^n"
    );
  }

  #[test]
  fn binomial_theorem_numeric_base() {
    assert_eq!(
      interpret("Sum[Binomial[n, k] 2^k, {k, 0, n}]").unwrap(),
      "3^n"
    );
  }

  #[test]
  fn binomial_theorem_combined_base() {
    // (-1)^k 2^k = (-2)^k -> (1 - 2)^n = (-1)^n
    assert_eq!(
      interpret("Sum[Binomial[n, k] (-2)^k, {k, 0, n}]").unwrap(),
      "(-1)^n"
    );
  }

  #[test]
  fn alternating_row_sum_is_kronecker_delta() {
    assert_eq!(
      interpret("Sum[(-1)^k Binomial[n, k], {k, 0, n}]").unwrap(),
      "KroneckerDelta[n]"
    );
  }

  // Must NOT fire when the upper limit differs from the Binomial's first
  // argument, or for a different identity; those stay unevaluated.
  #[test]
  fn partial_row_sum_stays_unevaluated() {
    assert_eq!(
      interpret("Sum[Binomial[n, k], {k, 1, n}]").unwrap(),
      "Sum[Binomial[n, k], {k, 1, n}]"
    );
  }

  #[test]
  fn k_weighted_sum_stays_unevaluated() {
    assert_eq!(
      interpret("Sum[k Binomial[n, k], {k, 0, n}]").unwrap(),
      "Sum[k*Binomial[n, k], {k, 0, n}]"
    );
  }

  // Concrete bounds are unaffected (computed directly, not via the identity).
  #[test]
  fn concrete_bounds_unaffected() {
    assert_eq!(interpret("Sum[Binomial[5, k], {k, 0, 5}]").unwrap(), "32");
  }
}

mod harmonic_number_sum {
  use super::*;

  // Sum[HarmonicNumber[k], {k, 1, n}] = HyperHarmonicNumber[2, n]; the
  // generalized order carries through as the third argument.
  #[test]
  fn cumulative_harmonic() {
    assert_eq!(
      interpret("Sum[HarmonicNumber[k], {k, 1, n}]").unwrap(),
      "HyperHarmonicNumber[2, n]"
    );
    assert_eq!(
      interpret("Sum[HarmonicNumber[k, 2], {k, 1, n}]").unwrap(),
      "HyperHarmonicNumber[2, n, 2]"
    );
    assert_eq!(
      interpret("Sum[HarmonicNumber[k, r], {k, 1, n}]").unwrap(),
      "HyperHarmonicNumber[2, n, r]"
    );
    // A different expansion variable works, and numeric bounds still fold.
    assert_eq!(
      interpret("Sum[HarmonicNumber[k], {k, 1, m}]").unwrap(),
      "HyperHarmonicNumber[2, m]"
    );
    assert_eq!(
      interpret("Sum[HarmonicNumber[k], {k, 1, 5}]").unwrap(),
      "87/10"
    );
    assert_eq!(
      interpret("Sum[HarmonicNumber[k, 2], {k, 1, 5}]").unwrap(),
      "3899/600"
    );
  }
}

mod symbolic_sum_constant_factor {
  use super::*;

  // Sum pulls a constant factor out of a monomial: Sum[c k^p] = c Sum[k^p].
  #[test]
  fn integer_coefficient_times_var() {
    assert_eq!(interpret("Sum[2 k, {k, 1, n}]").unwrap(), "n*(1 + n)");
  }

  #[test]
  fn integer_coefficient_times_square() {
    assert_eq!(
      interpret("Sum[3 k^2, {k, 1, n}]").unwrap(),
      "(n*(1 + n)*(1 + 2*n))/2"
    );
  }

  #[test]
  fn symbolic_coefficient() {
    assert_eq!(interpret("Sum[a k, {k, 1, n}]").unwrap(), "(a*n*(1 + n))/2");
    assert_eq!(
      interpret("Sum[a k^2, {k, 1, n}]").unwrap(),
      "(a*n*(1 + n)*(1 + 2*n))/6"
    );
  }

  #[test]
  fn divided_by_constant() {
    assert_eq!(interpret("Sum[k/2, {k, 1, n}]").unwrap(), "(n*(1 + n))/4");
    assert_eq!(
      interpret("Sum[k^2/3, {k, 1, n}]").unwrap(),
      "(n*(1 + n)*(1 + 2*n))/18"
    );
  }

  #[test]
  fn divided_by_constant_symbol() {
    // n is constant w.r.t. the summation index k.
    assert_eq!(interpret("Sum[k/n, {k, 1, n}]").unwrap(), "(1 + n)/2");
  }
}

// Closed form of the Mercator series Sum[r^k/k, {k, 1, Infinity}] = -Log[1-r],
// which converges on the real interval [-1, 1). The boundary base r = -1 is the
// (conditionally convergent) alternating harmonic series.
mod infinite_log_series {
  use super::*;

  #[test]
  fn alternating_harmonic() {
    assert_eq!(
      interpret("Sum[(-1)^n/n, {n, 1, Infinity}]").unwrap(),
      "-Log[2]"
    );
  }

  // Alternating p-series Sum[(-1)^(n+c)/n^s, {n, 1, Infinity}] = +/-DirichletEta[s].
  // Covers the (-1)^(n+1) sign convention and s >= 2 that the Mercator log
  // series above does not.
  #[test]
  fn alternating_p_series_dirichlet_eta() {
    // s = 1: +/- Log[2].
    assert_eq!(
      interpret("Sum[(-1)^(n+1)/n, {n, 1, Infinity}]").unwrap(),
      "Log[2]"
    );
    assert_eq!(
      interpret("Sum[(-1)^(n-1)/n, {n, 1, Infinity}]").unwrap(),
      "Log[2]"
    );
    // s = 2: +/- Pi^2/12.
    assert_eq!(
      interpret("Sum[(-1)^(n+1)/n^2, {n, 1, Infinity}]").unwrap(),
      "Pi^2/12"
    );
    assert_eq!(
      interpret("Sum[(-1)^n/n^2, {n, 1, Infinity}]").unwrap(),
      "-1/12*Pi^2"
    );
    // s = 3: (3/4) Zeta[3]; s = 4: 7 Pi^4/720.
    assert_eq!(
      interpret("Sum[(-1)^(n+1)/n^3, {n, 1, Infinity}]").unwrap(),
      "(3*Zeta[3])/4"
    );
    assert_eq!(
      interpret("Sum[(-1)^n/n^4, {n, 1, Infinity}]").unwrap(),
      "(-7*Pi^4)/720"
    );
  }

  // Sums over the odd positive integers: Sum[1/(2n-1)^s] = DirichletLambda[s]
  // and Sum[(-1)^(n+1)/(2n-1)^s] = DirichletBeta[s]. (Previously the shifted
  // Leibniz Sum[(-1)^(n+1)/(2n-1)] hung.)
  #[test]
  fn odd_integer_reciprocal_sums() {
    // Dirichlet beta (alternating): Pi/4, Catalan, Pi^3/32.
    assert_eq!(
      interpret("Sum[(-1)^(n+1)/(2 n - 1), {n, 1, Infinity}]").unwrap(),
      "Pi/4"
    );
    assert_eq!(
      interpret("Sum[(-1)^(n+1)/(2 n - 1)^2, {n, 1, Infinity}]").unwrap(),
      "Catalan"
    );
    assert_eq!(
      interpret("Sum[(-1)^(n+1)/(2 n - 1)^3, {n, 1, Infinity}]").unwrap(),
      "Pi^3/32"
    );
    // Dirichlet lambda (non-alternating, s >= 2): Pi^2/8, Pi^4/96.
    assert_eq!(
      interpret("Sum[1/(2 n - 1)^2, {n, 1, Infinity}]").unwrap(),
      "Pi^2/8"
    );
    assert_eq!(
      interpret("Sum[1/(2 n - 1)^4, {n, 1, Infinity}]").unwrap(),
      "Pi^4/96"
    );
    // The (2n+1), {n, 0, …} spelling of the same odd integers.
    assert_eq!(
      interpret("Sum[1/(2 n + 1)^2, {n, 0, Infinity}]").unwrap(),
      "Pi^2/8"
    );
    // The divergent harmonic-over-odds (s = 1, non-alternating) is left alone.
    assert_eq!(
      interpret("Sum[1/(2 n - 1), {n, 1, Infinity}]").unwrap(),
      "Sum[(-1 + 2*n)^(-1), {n, 1, Infinity}]"
    );
  }

  // Sum[1/(a n)^s, {n, 1, Infinity}] = Zeta[s]/a^s for a pure multiple a*n of
  // the index (a numeric or symbolic, s >= 2).
  #[test]
  fn scaled_reciprocal_power_sums() {
    assert_eq!(
      interpret("Sum[1/(2 n)^2, {n, 1, Infinity}]").unwrap(),
      "Pi^2/24"
    );
    assert_eq!(
      interpret("Sum[1/(2 n)^4, {n, 1, Infinity}]").unwrap(),
      "Pi^4/1440"
    );
    assert_eq!(
      interpret("Sum[1/(3 n)^2, {n, 1, Infinity}]").unwrap(),
      "Pi^2/54"
    );
    assert_eq!(
      interpret("Sum[1/(2 n)^3, {n, 1, Infinity}]").unwrap(),
      "Zeta[3]/8"
    );
    // A symbolic coefficient is carried through.
    assert_eq!(
      interpret("Sum[1/(a n)^2, {n, 1, Infinity}]").unwrap(),
      "Pi^2/(6*a^2)"
    );
    // The divergent s = 1 case is left unevaluated.
    assert_eq!(
      interpret("Sum[1/(2 n), {n, 1, Infinity}]").unwrap(),
      "Sum[1/(2*n), {n, 1, Infinity}]"
    );
  }

  // Sum[1/n^s, {n, 1, Infinity}] = Zeta[s] for a symbolic exponent, matching the
  // Riemann-zeta definition. More generally Sum[n^e] = Zeta[-e].
  #[test]
  fn symbolic_exponent_zeta_sums() {
    assert_eq!(
      interpret("Sum[1/n^s, {n, 1, Infinity}]").unwrap(),
      "Zeta[s]"
    );
    assert_eq!(
      interpret("Sum[n^(-s), {n, 1, Infinity}]").unwrap(),
      "Zeta[s]"
    );
    assert_eq!(interpret("Sum[n^s, {n, 1, Infinity}]").unwrap(), "Zeta[-s]");
    assert_eq!(
      interpret("Sum[1/n^(s + 1), {n, 1, Infinity}]").unwrap(),
      "Zeta[1 + s]"
    );
    // Numeric exponents keep their closed forms / divergence behavior.
    assert_eq!(interpret("Sum[1/n^2, {n, 1, Infinity}]").unwrap(), "Pi^2/6");
    assert_eq!(
      interpret("Sum[1/n^3, {n, 1, Infinity}]").unwrap(),
      "Zeta[3]"
    );
  }

  // Sum[Fibonacci[k], {k, a, n}] = Fibonacci[n+2] - Fibonacci[a+1].
  #[test]
  fn fibonacci_partial_sum() {
    assert_eq!(
      interpret("Sum[Fibonacci[k], {k, 1, n}]").unwrap(),
      "-1 + Fibonacci[2 + n]"
    );
    assert_eq!(
      interpret("Sum[Fibonacci[k], {k, 0, n}]").unwrap(),
      "-1 + Fibonacci[2 + n]"
    );
    assert_eq!(
      interpret("Sum[Fibonacci[k], {k, 2, n}]").unwrap(),
      "-2 + Fibonacci[2 + n]"
    );
    // Constant-factor linearity composes with the identity.
    assert_eq!(
      interpret("Sum[2 Fibonacci[k], {k, 1, n}]").unwrap(),
      "2*(-1 + Fibonacci[2 + n])"
    );
    // A concrete upper bound folds to the integer value (Fib[12] - 1 = 143).
    assert_eq!(interpret("Sum[Fibonacci[k], {k, 1, 10}]").unwrap(), "143");
  }

  // Sum[Fibonacci[k]^2, {k, a, n}] = Fibonacci[n] Fibonacci[n+1]
  //                                  - Fibonacci[a-1] Fibonacci[a].
  #[test]
  fn fibonacci_square_partial_sum() {
    assert_eq!(
      interpret("Sum[Fibonacci[k]^2, {k, 1, n}]").unwrap(),
      "Fibonacci[n]*Fibonacci[1 + n]"
    );
    assert_eq!(
      interpret("Sum[Fibonacci[k]^2, {k, 2, n}]").unwrap(),
      "-1 + Fibonacci[n]*Fibonacci[1 + n]"
    );
    // Fib[6] Fib[7] = 8*13 = 104.
    assert_eq!(interpret("Sum[Fibonacci[k]^2, {k, 1, 6}]").unwrap(), "104");
  }

  // Vandermonde: Sum[Binomial[N, k]^2, {k, 0, N}] = Binomial[2 N, N].
  #[test]
  fn binomial_square_sum_vandermonde() {
    assert_eq!(
      interpret("Sum[Binomial[n, k]^2, {k, 0, n}]").unwrap(),
      "Binomial[2*n, n]"
    );
    assert_eq!(
      interpret("Sum[Binomial[m, k]^2, {k, 0, m}]").unwrap(),
      "Binomial[2*m, m]"
    );
    // Binomial[10, 5] = 252.
    assert_eq!(
      interpret("Sum[Binomial[5, k]^2, {k, 0, 5}]").unwrap(),
      "252"
    );
  }

  #[test]
  fn negative_fractional_base() {
    assert_eq!(
      interpret("Sum[(-1/2)^n/n, {n, 1, Infinity}]").unwrap(),
      "-Log[3/2]"
    );
  }

  #[test]
  fn positive_fractional_base() {
    assert_eq!(
      interpret("Sum[(1/2)^n/n, {n, 1, Infinity}]").unwrap(),
      "Log[2]"
    );
  }

  #[test]
  fn symbolic_base_unchanged() {
    assert_eq!(
      interpret("Sum[x^n/n, {n, 1, Infinity}]").unwrap(),
      "-Log[1 - x]"
    );
  }

  // Divergent bases (harmonic r = 1, and |r| > 1) stay unevaluated.
  #[test]
  fn divergent_bases_stay_unevaluated() {
    assert_eq!(
      interpret("Sum[2^n/n, {n, 1, Infinity}]").unwrap(),
      "Sum[2^n/n, {n, 1, Infinity}]"
    );
    assert_eq!(
      interpret("Sum[1/n, {n, 1, Infinity}]").unwrap(),
      "Sum[n^(-1), {n, 1, Infinity}]"
    );
  }

  // Infinite products with provable tail behavior: |term| -> Infinity
  // emits Product::div (n, n^2, Sqrt[n], n/2, 2^n all message), and
  // |term| -> 0 gives 0 (Product[1/n], Product[2/n], Product[2^-n]).
  // Convergent products and symbolic constants are unaffected. All
  // verified against wolframscript 15.0.
  #[test]
  fn product_tail_behavior() {
    for call in [
      "Product[n, {n, 1, Infinity}]",
      "Product[n^2, {n, 1, Infinity}]",
      "Product[Sqrt[n], {n, 1, Infinity}]",
      "Product[n/2, {n, 1, Infinity}]",
      "Product[-n, {n, 1, Infinity}]",
      "Product[2^n, {n, 1, Infinity}]",
    ] {
      clear_state();
      interpret(call).unwrap();
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs
          .iter()
          .any(|m| m.contains("Product::div: Product does not converge.")),
        "expected Product::div for {call}, got {msgs:?}"
      );
    }
    assert_eq!(interpret("Product[1/n, {n, 1, Infinity}]").unwrap(), "0");
    assert_eq!(interpret("Product[2/n, {n, 1, Infinity}]").unwrap(), "0");
    assert_eq!(interpret("Product[1/n^2, {n, 1, Infinity}]").unwrap(), "0");
    assert_eq!(interpret("Product[2^(-n), {n, 1, Infinity}]").unwrap(), "0");
    // Convergent and undecidable cases are untouched
    assert_eq!(
      interpret("Product[1 + 1/n^2, {n, 1, Infinity}]").unwrap(),
      "Sinh[Pi]/Pi"
    );
    clear_state();
    assert_eq!(
      interpret("Product[c, {n, 1, Infinity}]").unwrap(),
      "Product[c, {n, 1, Infinity}]"
    );
    assert_eq!(
      woxi::get_captured_messages_raw(),
      [] as [std::string::String; 0]
    );
  }

  // Provably divergent infinite sums emit Sum::div before staying
  // unevaluated: p-series with p <= 1, polynomial growth, constants
  // (including symbolic ones — wolframscript treats them as generically
  // nonzero), and rational functions at the divergence boundary.
  // Exponentials, oscillating terms and Log-mixed terms stay silent,
  // matching wolframscript's own behavior (2^n and Log[n]/n are silent
  // there too). All verified against wolframscript 15.0.
  #[test]
  fn divergent_sums_emit_div_message() {
    for call in [
      "Sum[1/n, {n, 1, Infinity}]",
      "Sum[1, {n, 1, Infinity}]",
      "Sum[n, {n, 1, Infinity}]",
      "Sum[1/Sqrt[n], {n, 1, Infinity}]",
      "Sum[(n + 1)/n, {n, 1, Infinity}]",
      "Sum[n/(n^2 + 1), {n, 1, Infinity}]",
      "Sum[c, {n, 1, Infinity}]",
      "Sum[5/n, {n, 1, Infinity}]",
      "Sum[Log[n], {n, 1, Infinity}]",
      "Sum[n^(3/2), {n, 1, Infinity}]",
      "Sum[1/n, {n, 5, Infinity}]",
      "Sum[1/n + 1/(n + 1), {n, 1, Infinity}]",
    ] {
      clear_state();
      interpret(call).unwrap();
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs
          .iter()
          .any(|m| m.contains("Sum::div: Sum does not converge.")),
        "expected Sum::div for {call}, got {msgs:?}"
      );
    }
    // Silent classes: exponential/oscillating/Log-mixed terms, plus the
    // telescoping sum whose combined form is convergent
    for call in [
      "Sum[2^n, {n, 1, Infinity}]",
      "Sum[(-1)^n, {n, 1, Infinity}]",
      "Sum[Log[n]/n, {n, 1, Infinity}]",
      "Sum[1/n - 1/(n + 1), {n, 1, Infinity}]",
    ] {
      clear_state();
      interpret(call).unwrap();
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        !msgs.iter().any(|m| m.contains("Sum::div")),
        "no Sum::div expected for {call}, got {msgs:?}"
      );
    }
    // The zero term sums to 0 exactly
    assert_eq!(interpret("Sum[0, {n, 1, Infinity}]").unwrap(), "0");
    // Convergent sums are unaffected
    assert_eq!(interpret("Sum[1/n^2, {n, 1, Infinity}]").unwrap(), "Pi^2/6");
  }
}

// Taylor series of the circular / hyperbolic functions:
// Sum[(-1)^n x^(2n+1)/(2n+1)!] = Sin[x] and the Cos / Sinh / Cosh variants,
// including sign, coefficient, index-shift, and exponent-offset spellings.
// All verified against wolframscript 15.0.
mod infinite_factorial_trig_series {
  use super::*;

  #[test]
  fn sin_series() {
    assert_eq!(
      interpret("Sum[(-1)^n / Factorial[2n+1] * x^(2n+1), {n, 0, Infinity}]")
        .unwrap(),
      "Sin[x]"
    );
    assert_eq!(
      interpret("Sum[(-1)^n x^(2n+1)/Factorial[2n+1], {n, 0, Infinity}]")
        .unwrap(),
      "Sin[x]"
    );
  }

  #[test]
  fn cos_sinh_cosh_series() {
    assert_eq!(
      interpret("Sum[(-1)^n x^(2n)/Factorial[2n], {n, 0, Infinity}]").unwrap(),
      "Cos[x]"
    );
    assert_eq!(
      interpret("Sum[x^(2n+1)/Factorial[2n+1], {n, 0, Infinity}]").unwrap(),
      "Sinh[x]"
    );
    assert_eq!(
      interpret("Sum[x^(2n)/Factorial[2n], {n, 0, Infinity}]").unwrap(),
      "Cosh[x]"
    );
  }

  // A (-1)^(n+d) factor with odd d flips the overall sign; a constant
  // coefficient (numeric or symbolic) is carried through outside.
  #[test]
  fn sign_and_coefficient() {
    assert_eq!(
      interpret("Sum[(-1)^(n+1) x^(2n+1)/Factorial[2n+1], {n, 0, Infinity}]")
        .unwrap(),
      "-Sin[x]"
    );
    assert_eq!(
      interpret("Sum[2 (-1)^n x^(2n+1)/Factorial[2n+1], {n, 0, Infinity}]")
        .unwrap(),
      "2*Sin[x]"
    );
    assert_eq!(
      interpret("Sum[(-1)^n x^(2n+1)/(Factorial[2n+1] y), {n, 0, Infinity}]")
        .unwrap(),
      "Sin[x]/y"
    );
  }

  // Without a base power the series is evaluated at 1; a numeric base is
  // kept inside the function (Sin[3], not a decimal).
  #[test]
  fn numeric_base() {
    assert_eq!(
      interpret("Sum[(-1)^n/Factorial[2n+1], {n, 0, Infinity}]").unwrap(),
      "Sin[1]"
    );
    assert_eq!(
      interpret("Sum[(-1)^n 3^(2n+1)/Factorial[2n+1], {n, 0, Infinity}]")
        .unwrap(),
      "Sin[3]"
    );
  }

  // Starting at n = 1, or an offset factorial argument, subtracts the head
  // term; the s^j prefactor sign from re-indexing is distributed into the
  // corrected sum while other coefficients stay factored outside.
  #[test]
  fn shifted_series() {
    assert_eq!(
      interpret("Sum[(-1)^n x^(2n+1)/Factorial[2n+1], {n, 1, Infinity}]")
        .unwrap(),
      "-x + Sin[x]"
    );
    assert_eq!(
      interpret("Sum[(-1)^n x^(2n+3)/Factorial[2n+3], {n, 0, Infinity}]")
        .unwrap(),
      "x - Sin[x]"
    );
    assert_eq!(
      interpret("Sum[x^(2n+2)/Factorial[2n+2], {n, 0, Infinity}]").unwrap(),
      "-1 + Cosh[x]"
    );
    assert_eq!(
      interpret("Sum[(-1)^n x^(2n+2)/Factorial[2n+2], {n, 0, Infinity}]")
        .unwrap(),
      "1 - Cos[x]"
    );
    assert_eq!(
      interpret("Sum[(-1)^n x^(2n)/Factorial[2n], {n, 1, Infinity}]").unwrap(),
      "-1 + Cos[x]"
    );
    assert_eq!(
      interpret("Sum[2 (-1)^n x^(2n+1)/Factorial[2n+1], {n, 1, Infinity}]")
        .unwrap(),
      "2*(-x + Sin[x])"
    );
    assert_eq!(
      interpret("Sum[(-1)^(n+1) x^(2n+1)/Factorial[2n+1], {n, 1, Infinity}]")
        .unwrap(),
      "x - Sin[x]"
    );
  }

  // An exponent offset b' /= b in the base power contributes a plain
  // x^(b'-b) factor.
  #[test]
  fn exponent_offset() {
    assert_eq!(
      interpret("Sum[(-1)^n x^(2n)/Factorial[2n+1], {n, 0, Infinity}]")
        .unwrap(),
      "Sin[x]/x"
    );
    assert_eq!(
      interpret("Sum[(-1)^n x^(2n)/Factorial[2n+1], {n, 1, Infinity}]")
        .unwrap(),
      "(-x + Sin[x])/x"
    );
    assert_eq!(
      interpret("Sum[(-1)^n x^(2n+1)/Factorial[2n], {n, 0, Infinity}]")
        .unwrap(),
      "x*Cos[x]"
    );
  }

  // Head corrections longer than one term are combined over a common
  // denominator, the way wolframscript prints them. The plain exponential
  // series is unaffected.
  #[test]
  fn longer_head_corrections() {
    assert_eq!(
      interpret("Sum[(-1)^n x^(2n+1)/Factorial[2n+1], {n, 2, Infinity}]")
        .unwrap(),
      "(-6*x + x^3 + 6*Sin[x])/6"
    );
    assert_eq!(
      interpret("Sum[x^n/Factorial[n], {n, 0, Infinity}]").unwrap(),
      "E^x"
    );
  }
}

// Geometric series from k = 1: Sum[c r^k, {k, 1, Infinity}] = c r/(1 - r),
// for a numeric ratio r with |r| < 1.
mod infinite_geometric_from_one {
  use super::*;

  #[test]
  fn rational_ratio() {
    assert_eq!(interpret("Sum[(1/2)^k, {k, 1, Infinity}]").unwrap(), "1");
    assert_eq!(interpret("Sum[(1/3)^k, {k, 1, Infinity}]").unwrap(), "1/2");
    assert_eq!(interpret("Sum[(2/3)^k, {k, 1, Infinity}]").unwrap(), "2");
  }

  #[test]
  fn negative_ratio() {
    assert_eq!(
      interpret("Sum[(-1/2)^k, {k, 1, Infinity}]").unwrap(),
      "-1/3"
    );
  }

  #[test]
  fn with_coefficient() {
    assert_eq!(interpret("Sum[3 (1/2)^k, {k, 1, Infinity}]").unwrap(), "3");
  }

  // Divergent (|r| >= 1) numeric ratios stay unevaluated.
  #[test]
  fn divergent_unevaluated() {
    assert_eq!(
      interpret("Sum[(3/2)^k, {k, 1, Infinity}]").unwrap(),
      "Sum[(3/2)^k, {k, 1, Infinity}]"
    );
  }

  // A symbolic ratio yields the formal closed form -(c r^m)/(-1 + r),
  // matching wolframscript.
  #[test]
  fn symbolic_geometric_closed_form() {
    assert_eq!(
      interpret("Sum[x^k, {k, 1, Infinity}]").unwrap(),
      "-(x/(-1 + x))"
    );
    assert_eq!(
      interpret("Sum[2 x^k, {k, 1, Infinity}]").unwrap(),
      "(-2*x)/(-1 + x)"
    );
    assert_eq!(
      interpret("Sum[c x^k, {k, 1, Infinity}]").unwrap(),
      "-((c*x)/(-1 + x))"
    );
    // Lower bound > 1 multiplies the numerator by r^m.
    assert_eq!(
      interpret("Sum[x^k, {k, 3, Infinity}]").unwrap(),
      "-(x^3/(-1 + x))"
    );
  }
}

// Geometric series whose term has an integer-multiple exponent:
// Sum[x^(c n), {n, 0, Infinity}] = 1/(1 - x^c) (ratio x^c, symbolic base).
mod infinite_geometric_exponent_multiple {
  use super::*;

  #[test]
  fn square_and_cube() {
    assert_eq!(
      interpret("Sum[x^(2 n), {n, 0, Infinity}]").unwrap(),
      "(1 - x^2)^(-1)"
    );
    assert_eq!(
      interpret("Sum[x^(3 n), {n, 0, Infinity}]").unwrap(),
      "(1 - x^3)^(-1)"
    );
  }

  #[test]
  fn with_coefficient() {
    assert_eq!(
      interpret("Sum[3 x^(2 n), {n, 0, Infinity}]").unwrap(),
      "3/(1 - x^2)"
    );
  }

  // A symbolic exponent coefficient (a^(k n)) gives ratio a^k; wolframscript
  // renders the closed form with the negated `-1 + a^k` denominator.
  #[test]
  fn symbolic_exponent_coefficient() {
    assert_eq!(
      interpret("Sum[a^(k n), {n, 0, Infinity}]").unwrap(),
      "-(-1 + a^k)^(-1)"
    );
  }
}

// Arithmetico-geometric series Sum[k^p r^k, {k, 1, Infinity}] = PolyLog[-p, r],
// folded to a number for an exact numeric ratio r with |r| < 1.
mod infinite_arith_geometric {
  use super::*;

  #[test]
  fn first_order() {
    // k/2^k (division form) and k (1/2)^k (explicit ratio) both = 2.
    assert_eq!(interpret("Sum[k/2^k, {k, 1, Infinity}]").unwrap(), "2");
    assert_eq!(interpret("Sum[k (1/2)^k, {k, 1, Infinity}]").unwrap(), "2");
    assert_eq!(
      interpret("Sum[k (1/3)^k, {k, 1, Infinity}]").unwrap(),
      "3/4"
    );
  }

  #[test]
  fn higher_order() {
    assert_eq!(interpret("Sum[k^2/3^k, {k, 1, Infinity}]").unwrap(), "3/2");
    assert_eq!(interpret("Sum[k^3/2^k, {k, 1, Infinity}]").unwrap(), "26");
  }

  #[test]
  fn negative_ratio() {
    assert_eq!(
      interpret("Sum[k (-1/2)^k, {k, 1, Infinity}]").unwrap(),
      "-2/9"
    );
  }

  // The lower bound 0 just adds the (zero) k=0 term.
  #[test]
  fn from_zero() {
    assert_eq!(interpret("Sum[k/2^k, {k, 0, Infinity}]").unwrap(), "2");
  }

  // A first-order symbolic ratio gives r/(-1 + r)^2; a divergent ratio
  // (|r| >= 1) has no value and stays unevaluated.
  #[test]
  fn symbolic_and_divergent() {
    assert_eq!(
      interpret("Sum[k x^k, {k, 1, Infinity}]").unwrap(),
      "x/(-1 + x)^2"
    );
    assert_eq!(
      interpret("Sum[k 2^k, {k, 1, Infinity}]").unwrap(),
      "Sum[2^k*k, {k, 1, Infinity}]"
    );
  }
}

mod sum_convergence {
  use super::*;

  #[test]
  fn p_series() {
    assert_eq!(interpret("SumConvergence[1/n^2, n]").unwrap(), "True");
    assert_eq!(interpret("SumConvergence[1/n^3, n]").unwrap(), "True");
    // The harmonic series diverges
    assert_eq!(interpret("SumConvergence[1/n, n]").unwrap(), "False");
    assert_eq!(interpret("SumConvergence[n, n]").unwrap(), "False");
    // Symbolic exponent: condition on the real part
    assert_eq!(interpret("SumConvergence[1/n^p, n]").unwrap(), "Re[p] > 1");
  }

  #[test]
  fn rational_functions() {
    // Converges iff deg(denominator) - deg(numerator) >= 2
    assert_eq!(interpret("SumConvergence[1/(n^2 + 1), n]").unwrap(), "True");
    assert_eq!(interpret("SumConvergence[n/(n^3 + 1), n]").unwrap(), "True");
    assert_eq!(
      interpret("SumConvergence[n/(n^2 + 1), n]").unwrap(),
      "False"
    );
  }

  #[test]
  fn geometric() {
    assert_eq!(interpret("SumConvergence[1/2^n, n]").unwrap(), "True");
    assert_eq!(interpret("SumConvergence[(2/3)^n, n]").unwrap(), "True");
    assert_eq!(interpret("SumConvergence[2^n, n]").unwrap(), "False");
    // Geometric decay dominates polynomial growth
    assert_eq!(interpret("SumConvergence[n/2^n, n]").unwrap(), "True");
    assert_eq!(interpret("SumConvergence[(-3)^n/n, n]").unwrap(), "False");
    // Symbolic base: condition on the absolute value
    assert_eq!(interpret("SumConvergence[x^n, n]").unwrap(), "Abs[x] < 1");
  }

  #[test]
  fn alternating() {
    assert_eq!(interpret("SumConvergence[(-1)^n/n, n]").unwrap(), "True");
    assert_eq!(interpret("SumConvergence[(-1)^n, n]").unwrap(), "False");
  }

  #[test]
  fn factorial_decay() {
    assert_eq!(interpret("SumConvergence[1/n!, n]").unwrap(), "True");
    assert_eq!(interpret("SumConvergence[n^2/n!, n]").unwrap(), "True");
  }

  #[test]
  fn unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("SumConvergence[Sin[n], n]").unwrap(),
      "SumConvergence[Sin[n], n]"
    );
  }
}

mod mellin_transform_tests {
  use woxi::interpret;

  // Classical Mellin table entries, all verified against wolframscript.
  #[test]
  fn exponential_entries() {
    assert_eq!(
      interpret("MellinTransform[E^(-x), x, s]").unwrap(),
      "Gamma[s]"
    );
    assert_eq!(
      interpret("MellinTransform[E^(-a x), x, s]").unwrap(),
      "Gamma[s]/a^s"
    );
    assert_eq!(
      interpret("MellinTransform[E^(-3 x), x, s]").unwrap(),
      "Gamma[s]/3^s"
    );
    assert_eq!(
      interpret("MellinTransform[E^(-x^2), x, s]").unwrap(),
      "Gamma[s/2]/2"
    );
    assert_eq!(
      interpret("MellinTransform[E^(-x^3), x, s]").unwrap(),
      "Gamma[s/3]/3"
    );
    assert_eq!(
      interpret("MellinTransform[E^(-a x^2), x, s]").unwrap(),
      "Gamma[s/2]/(2*a^(s/2))"
    );
    // The x^p factor shifts s; constants factor out.
    assert_eq!(
      interpret("MellinTransform[x^2 E^(-x), x, s]").unwrap(),
      "Gamma[2 + s]"
    );
    assert_eq!(
      interpret("MellinTransform[x E^(-2 x), x, s]").unwrap(),
      "2^(-1 - s)*Gamma[1 + s]"
    );
    assert_eq!(
      interpret("MellinTransform[Sqrt[x] E^(-x), x, s]").unwrap(),
      "Gamma[1/2 + s]"
    );
    assert_eq!(
      interpret("MellinTransform[x^a E^(-b x), x, s]").unwrap(),
      "b^(-a - s)*Gamma[a + s]"
    );
    assert_eq!(
      interpret("MellinTransform[2 E^(-x), x, s]").unwrap(),
      "2*Gamma[s]"
    );
    // Divergent integrand stays unevaluated.
    assert_eq!(
      interpret("MellinTransform[E^x, x, s]").unwrap(),
      "MellinTransform[E^x, x, s]"
    );
  }

  #[test]
  fn algebraic_and_special_entries() {
    assert_eq!(
      interpret("MellinTransform[1/(1 + x), x, s]").unwrap(),
      "Pi*Csc[Pi*s]"
    );
    assert_eq!(
      interpret("MellinTransform[1/(a + x), x, s]").unwrap(),
      "a^(-1 + s)*Pi*Csc[Pi*s]"
    );
    assert_eq!(
      interpret("MellinTransform[1/(1 + x^2), x, s]").unwrap(),
      "(Pi*Csc[(Pi*s)/2])/2"
    );
    assert_eq!(
      interpret("MellinTransform[(1 + x)^(-a), x, s]").unwrap(),
      "(Gamma[a - s]*Gamma[s])/Gamma[a]"
    );
    assert_eq!(
      interpret("MellinTransform[1/(1 + x)^2, x, s]").unwrap(),
      "Gamma[2 - s]*Gamma[s]"
    );
    assert_eq!(
      interpret("MellinTransform[Sin[x], x, s]").unwrap(),
      "Gamma[s]*Sin[(Pi*s)/2]"
    );
    assert_eq!(
      interpret("MellinTransform[Cos[x], x, s]").unwrap(),
      "Cos[(Pi*s)/2]*Gamma[s]"
    );
    assert_eq!(
      interpret("MellinTransform[Sin[a x], x, s]").unwrap(),
      "(Gamma[s]*Sin[(Pi*s)/2])/a^s"
    );
    assert_eq!(
      interpret("MellinTransform[Cos[a x], x, s]").unwrap(),
      "(Cos[(Pi*s)/2]*Gamma[s])/a^s"
    );
    assert_eq!(
      interpret("MellinTransform[Log[1 + x], x, s]").unwrap(),
      "(Pi*Csc[Pi*s])/s"
    );
    assert_eq!(
      interpret("MellinTransform[UnitStep[1 - x], x, s]").unwrap(),
      "s^(-1)"
    );
    assert_eq!(
      interpret("MellinTransform[HeavisideTheta[1 - x], x, s]").unwrap(),
      "s^(-1)"
    );
    assert_eq!(
      interpret("MellinTransform[DiracDelta[x - a], x, s]").unwrap(),
      "a^(-1 + s)"
    );
    assert_eq!(
      interpret("MellinTransform[Erfc[x], x, s]").unwrap(),
      "Gamma[1/2 + s/2]/(Sqrt[Pi]*s)"
    );
    assert_eq!(
      interpret("MellinTransform[BesselJ[0, x], x, s]").unwrap(),
      "(2^(-1 + s)*Gamma[s/2])/Gamma[1 - s/2]"
    );
  }

  // Powers of x alone give DiracDelta distributions; expressions free of
  // the variable use the constant rule; unknown integrands stay
  // unevaluated; short calls emit argm/argmu.
  #[test]
  fn distributional_and_edge_cases() {
    assert_eq!(
      interpret("MellinTransform[1, x, s]").unwrap(),
      "2*Pi*DiracDelta[I*s]"
    );
    assert_eq!(
      interpret("MellinTransform[x, x, s]").unwrap(),
      "2*Pi*DiracDelta[I*(1 + s)]"
    );
    assert_eq!(
      interpret("MellinTransform[E^(-x), 5, s]").unwrap(),
      "(2*Pi*DiracDelta[I*s])/E^x"
    );
    assert_eq!(
      interpret("MellinTransform[f[x], x, s]").unwrap(),
      "MellinTransform[f[x], x, s]"
    );

    let r = woxi::interpret_with_stdout("MellinTransform[E^(-x), x]").unwrap();
    assert_eq!(r.result, "MellinTransform[E^(-x), x]");
    assert!(r.warnings.iter().any(|w| w.contains(
      "MellinTransform::argm: MellinTransform called with 2 arguments; 3 or more arguments are expected."
    )));

    let r = woxi::interpret_with_stdout("MellinTransform[E^(-x)]").unwrap();
    assert_eq!(r.result, "MellinTransform[E^(-x)]");
    assert!(r.warnings.iter().any(|w| w.contains(
      "MellinTransform::argmu: MellinTransform called with 1 argument; 3 or more arguments are expected."
    )));
  }
}

mod inverse_fourier_sin_cos_tests {
  use woxi::interpret;

  // With default parameters the sine/cosine transforms are involutions,
  // so the inverse is the same operator. All verified against
  // wolframscript.
  #[test]
  fn inverse_transforms() {
    assert_eq!(
      interpret("InverseFourierSinTransform[E^(-w), w, t]").unwrap(),
      "(Sqrt[2/Pi]*t)/(1 + t^2)"
    );
    assert_eq!(
      interpret("InverseFourierCosTransform[E^(-w), w, t]").unwrap(),
      "Sqrt[2/Pi]/(1 + t^2)"
    );
    assert_eq!(
      interpret("InverseFourierSinTransform[1/w, w, t]").unwrap(),
      "Sqrt[Pi/2]*Sign[t]"
    );
    assert_eq!(
      interpret("InverseFourierCosTransform[1/(1 + w^2), w, t]").unwrap(),
      "Sqrt[Pi/2]/E^t"
    );
    assert_eq!(
      interpret("InverseFourierSinTransform[w E^(-w^2), w, t]").unwrap(),
      "t/(2*Sqrt[2]*E^(t^2/4))"
    );
    assert_eq!(
      interpret("InverseFourierCosTransform[E^(-w^2), w, t]").unwrap(),
      "1/(Sqrt[2]*E^(t^2/4))"
    );
    // Unknown integrands echo the Inverse head, not the forward one.
    assert_eq!(
      interpret("InverseFourierSinTransform[f[w], w, t]").unwrap(),
      "InverseFourierSinTransform[f[w], w, t]"
    );
  }

  // Forward-table entries added alongside (and one regression: 1/t was
  // missing the Sign[w] factor).
  #[test]
  fn forward_table_additions() {
    assert_eq!(
      interpret("FourierSinTransform[1/t, t, w]").unwrap(),
      "Sqrt[Pi/2]*Sign[w]"
    );
    assert_eq!(
      interpret("FourierSinTransform[1/t, t, 2]").unwrap(),
      "Sqrt[Pi/2]"
    );
    assert_eq!(
      interpret("FourierSinTransform[1/t, t, -2]").unwrap(),
      "-Sqrt[Pi/2]"
    );
    assert_eq!(
      interpret("FourierCosTransform[1/(1 + t^2), t, w]").unwrap(),
      "Sqrt[Pi/2]/E^w"
    );
    assert_eq!(
      interpret("FourierCosTransform[1/(a^2 + t^2), t, w]").unwrap(),
      "(Sqrt[a^(-2)]*Sqrt[Pi/2])/E^(w/Sqrt[a^(-2)])"
    );
    assert_eq!(
      interpret("FourierSinTransform[t/(1 + t^2), t, w]").unwrap(),
      "Sqrt[Pi/2]/E^w"
    );
    assert_eq!(
      interpret("FourierSinTransform[t/(a^2 + t^2), t, w]").unwrap(),
      "Sqrt[Pi/2]/E^(w/Sqrt[a^(-2)])"
    );
    assert_eq!(
      interpret("FourierSinTransform[t E^(-t^2), t, w]").unwrap(),
      "w/(2*Sqrt[2]*E^(w^2/4))"
    );
    assert_eq!(
      interpret("FourierSinTransform[t E^(-a t^2), t, w]").unwrap(),
      "w/(2*Sqrt[2]*a^(3/2)*E^(w^2/(4*a)))"
    );
    // Radical coefficients still fold through the linearity rule.
    assert_eq!(
      interpret("FourierSinTransform[Sqrt[3] t/(1 + t^2), t, w]").unwrap(),
      "Sqrt[(3*Pi)/2]/E^w"
    );
  }

  #[test]
  fn argument_counts() {
    let r = woxi::interpret_with_stdout("InverseFourierSinTransform[E^(-w)]")
      .unwrap();
    assert_eq!(r.result, "InverseFourierSinTransform[E^(-w)]");
    assert!(r.warnings.iter().any(|w| w.contains(
      "InverseFourierSinTransform::argmu: InverseFourierSinTransform called with 1 argument; 3 or more arguments are expected."
    )));
  }
}

mod inverse_mellin_transform_tests {
  use woxi::interpret;

  // The reverse Mellin table, matching wolframscript's result forms
  // (including deliberately unsimplified ones like Pi/(Pi + Pi*x)).
  #[test]
  fn reverse_table() {
    assert_eq!(
      interpret("InverseMellinTransform[Gamma[s], s, x]").unwrap(),
      "E^(-x)"
    );
    assert_eq!(
      interpret("InverseMellinTransform[Gamma[s]/a^s, s, x]").unwrap(),
      "E^(-(a*x))"
    );
    assert_eq!(
      interpret("InverseMellinTransform[2 Gamma[s], s, x]").unwrap(),
      "2/E^x"
    );
    assert_eq!(
      interpret("InverseMellinTransform[Gamma[s + 2], s, x]").unwrap(),
      "x^2/E^x"
    );
    assert_eq!(
      interpret("InverseMellinTransform[Gamma[s/2]/2, s, x]").unwrap(),
      "E^(-x^2)"
    );
    assert_eq!(
      interpret("InverseMellinTransform[Gamma[s] Sin[Pi s/2], s, x]").unwrap(),
      "Sin[x]"
    );
    assert_eq!(
      interpret("InverseMellinTransform[Gamma[s] Cos[Pi s/2], s, x]").unwrap(),
      "Cos[x]"
    );
    assert_eq!(
      interpret("InverseMellinTransform[Pi Csc[Pi s], s, x]").unwrap(),
      "Pi/(Pi + Pi*x)"
    );
    assert_eq!(
      interpret("InverseMellinTransform[Pi Csc[Pi s]/s, s, x]").unwrap(),
      "Log[1 + x^(-1)]"
    );
    assert_eq!(
      interpret("InverseMellinTransform[1/s, s, x]").unwrap(),
      "HeavisideTheta[1 - x]"
    );
    assert_eq!(
      interpret("InverseMellinTransform[Gamma[s]^2, s, x]").unwrap(),
      "2*BesselK[0, 2*Sqrt[x]]"
    );
    assert_eq!(
      interpret("InverseMellinTransform[Gamma[a - s] Gamma[s]/Gamma[a], s, x]")
        .unwrap(),
      "(1 + x)^(-a)"
    );
  }

  // Unknown transforms stay unevaluated; short calls emit argmu.
  #[test]
  fn edge_cases() {
    assert_eq!(
      interpret("InverseMellinTransform[f[s], s, x]").unwrap(),
      "InverseMellinTransform[f[s], s, x]"
    );
    let r =
      woxi::interpret_with_stdout("InverseMellinTransform[Gamma[s]]").unwrap();
    assert_eq!(r.result, "InverseMellinTransform[Gamma[s]]");
    assert!(r.warnings.iter().any(|w| w.contains(
      "InverseMellinTransform::argmu: InverseMellinTransform called with 1 argument; 3 or more arguments are expected."
    )));
  }
}

mod interpolation_exact_and_derivative {
  use super::*;

  // An exact query point over exact data interpolates exactly rather than
  // dropping to machine precision or staying unevaluated.
  #[test]
  fn exact_points_give_exact_values() {
    assert_eq!(interpret("Interpolation[{1, 4, 9}][5/2]").unwrap(), "25/4");
    assert_eq!(
      interpret("Interpolation[{{0, 0}, {1, 1}, {2, 4}}][3/2]").unwrap(),
      "9/4"
    );
    assert_eq!(
      interpret("Interpolation[{1, 4, 9, 16}][7/2]").unwrap(),
      "49/4"
    );
    assert_eq!(
      interpret("Interpolation[{0, 1, 8, 27}][5/2]").unwrap(),
      "27/8"
    );
  }

  // Rational data stays rational.
  #[test]
  fn rational_data_stays_rational() {
    assert_eq!(
      interpret("Interpolation[{1/2, 3/2, 7/2}][3/2]").unwrap(),
      "7/8"
    );
    assert_eq!(
      interpret("Interpolation[{{0, 1/2}, {1, 3/2}, {2, 7/2}}][1/2]").unwrap(),
      "7/8"
    );
  }

  // Machine data keeps giving machine values, whatever the query point.
  #[test]
  fn machine_data_gives_machine_values() {
    assert_eq!(
      interpret("Interpolation[{1., 4., 9.}][3/2]").unwrap(),
      "2.25"
    );
    assert_eq!(interpret("Interpolation[{1, 4., 9}][3/2]").unwrap(), "2.25");
    assert_eq!(
      interpret("Interpolation[{{0, 0}, {1, 1}, {2, 4}}][1.5]").unwrap(),
      "2.25"
    );
  }

  // The interpolation order picks the stencil, so a lower order gives the
  // straight-line value between the neighboring points.
  #[test]
  fn interpolation_order_selects_the_stencil() {
    assert_eq!(
      interpret("Interpolation[{1, 4, 9}, InterpolationOrder -> 1][3/2]")
        .unwrap(),
      "5/2"
    );
    assert_eq!(
      interpret("Interpolation[{0, 1, 0, 1, 0}, InterpolationOrder -> 2][3/2]")
        .unwrap(),
      "3/4"
    );
    assert_eq!(
      interpret("Interpolation[{0, 1, 0, 1, 0}][3/2]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Interpolation[{0, 1, 0, 1, 0}][7/2]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("Interpolation[{0, 1, 0, 1, 0}][9/2]").unwrap(),
      "1"
    );
  }

  // Outside the data range the boundary polynomial is extended rather than
  // the value being clamped to the last data point.
  #[test]
  fn outside_the_range_extrapolates() {
    assert_eq!(
      interpret("Interpolation[{{0, 0}, {1, 1}, {2, 4}}][3]").unwrap(),
      "9"
    );
    assert_eq!(
      interpret("Interpolation[{{0, 0}, {1, 1}, {2, 4}}][5]").unwrap(),
      "25"
    );
    assert_eq!(
      interpret("Interpolation[{{0, 0}, {1, 1}, {2, 4}}][-1]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Interpolation[{{0, 0}, {1, 1}, {2, 4}}][3.]").unwrap(),
      "9."
    );
    assert_eq!(interpret("Interpolation[{1, 4, 9}][1/2]").unwrap(), "1/4");
  }

  #[test]
  fn extrapolation_warns() {
    let r = woxi::interpret_with_stdout("Interpolation[{1, 4, 9}][5]").unwrap();
    assert_eq!(r.result, "25");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "InterpolatingFunction::dmval: Input value {5} lies outside the range of data in the interpolating function. Extrapolation will be used."
      )),
      "expected dmval, got {:?}",
      r.warnings
    );
  }

  // f' differentiates the local polynomial piece and stays an interpolating
  // function.
  #[test]
  fn derivative_of_an_interpolating_function() {
    assert_eq!(
      interpret("f = Interpolation[{{0, 0}, {1, 1}, {2, 4}}]; f'[1]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("f = Interpolation[{{0, 0}, {1, 1}, {2, 4}}]; f'[3/2]")
        .unwrap(),
      "3"
    );
    assert_eq!(
      interpret("f = Interpolation[{{0, 0}, {1, 1}, {2, 4}}]; f''[1]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("f = Interpolation[{{0, 0}, {1, 1}, {2, 4}}]; f'[1.]").unwrap(),
      "2."
    );
    assert_eq!(
      interpret("f = Interpolation[{{0, 0}, {1, 1}, {2, 4}}]; Head[f']")
        .unwrap(),
      "InterpolatingFunction"
    );
    assert_eq!(interpret("Interpolation[{5}]'[2]").unwrap(), "0");
  }

  #[test]
  fn higher_derivatives_run_out_of_polynomial() {
    assert_eq!(
      interpret("Interpolation[{1, 4, 9, 16}]'[5/2]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("Interpolation[{1, 4, 9, 16}]''[5/2]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Interpolation[{1, 4, 9, 16}]'''[5/2]").unwrap(),
      "0"
    );
  }

  // The derivative order shows up as the Derivative operator itself, and the
  // grid metadata carries over.
  #[test]
  fn derivative_order_property() {
    assert_eq!(
      interpret(r#"Interpolation[{1, 4, 9, 16}]["DerivativeOrder"]"#).unwrap(),
      "0"
    );
    assert_eq!(
      interpret(r#"Interpolation[{1, 4, 9, 16}]'["DerivativeOrder"]"#).unwrap(),
      "Derivative[1]"
    );
    assert_eq!(
      interpret(r#"Interpolation[{1, 4, 9, 16}]'["Domain"]"#).unwrap(),
      "{{1, 4}}"
    );
  }

  // D differentiates through a compound head the same way it does through a
  // symbol head.
  #[test]
  fn d_through_a_compound_head() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 0}, {1, 1}, {2, 4}}]; D[f[x], x] /. x -> 1"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(
      interpret("D[g[1][x], x]").unwrap(),
      "Derivative[1][g[1]][x]"
    );
  }

  // A prime may follow a bracketed call and be applied to arguments.
  #[test]
  fn prime_after_a_bracketed_call() {
    assert_eq!(
      interpret("Interpolation[{{0, 0}, {1, 1}, {2, 4}}]'[1]").unwrap(),
      "2"
    );
    assert_eq!(interpret("Interpolation[{1, 4, 9}]''[2]").unwrap(), "2");
    assert_eq!(interpret("g[1]'[2]").unwrap(), "Derivative[1][g[1]][2]");
    assert_eq!(interpret("Sin[x]'").unwrap(), "Derivative[1][Sin[x]]");
  }

  // The 2-D grid form takes its coordinates either as two arguments or as
  // one list, and interpolates exactly over an exact grid.
  #[test]
  fn two_dimensional_grid() {
    assert_eq!(
      interpret("ListInterpolation[{{1, 2}, {3, 4}}][{3/2, 3/2}]").unwrap(),
      "5/2"
    );
    assert_eq!(
      interpret("ListInterpolation[{{1, 2}, {3, 4}}][3/2, 3/2]").unwrap(),
      "5/2"
    );
    assert_eq!(
      interpret("ListInterpolation[{{1, 2}, {3, 4}}][{1.5, 1.5}]").unwrap(),
      "2.5"
    );
    assert_eq!(
      interpret("ListInterpolation[{{1, 2}, {3, 4}}][{2, 1}]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret(
        "ListInterpolation[{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}}][{3/2, 5/2}]"
      )
      .unwrap(),
      "253/64"
    );
  }

  // Arrays of depth three and more interpolate on the grid of their
  // indices (or an explicit domain), with partial derivatives; the domain
  // is in machine numbers when the data is. These used to stop the
  // evaluation with "cannot convert … to a numeric value".
  #[test]
  fn multidimensional_list_interpolation() {
    assert_eq!(
      interpret(
        "f = ListInterpolation[Table[x^2 + y + z, {x, 1, 5}, {y, 1, 5}, \
         {z, 1, 5}]]; {f[2.5, 3., 2.], D[f[a, b, c], a] /. {a -> 2.5, \
         b -> 3., c -> 2.}, f[\"Domain\"]}"
      )
      .unwrap(),
      "{11.25, 5., {{1, 5}, {1, 5}, {1, 5}}}"
    );
    assert_eq!(
      interpret(
        "g = ListInterpolation[Table[Sin[x] + y^2 z, {x, 0, 1, 0.25}, \
         {y, 0, 2, 0.5}, {z, 1, 2, 0.25}], {{0, 1}, {0, 2}, {1, 2}}]; \
         {Round[g[0.3, 1.1, 1.7], 10^-9], g[\"Domain\"]}"
      )
      .unwrap(),
      "{2352500497/1000000000, {{0., 1.}, {0., 2.}, {1., 2.}}}"
    );
    assert_eq!(
      interpret(
        "ListInterpolation[N[Table[x^2 + y, {x, 1, 5}, {y, 1, 5}]]][\"Domain\"]"
      )
      .unwrap(),
      "{{1., 5.}, {1., 5.}}"
    );
    // An axis with a single point is interpolated with order 0.
    assert_eq!(
      interpret("Quiet[ListInterpolation[{{1, 2, 3}}][1, 5/2]]").unwrap(),
      "5/2"
    );
  }
}

/// `∫ Log[a x] dx` and the negative-exponent rendering that shows up in
/// antiderivatives.
mod integrate_log_scaled {
  use super::*;

  #[test]
  fn a_scaled_logarithm_integrates() {
    clear_state();
    // The scale does not factor out the way the plain logarithm's x does.
    assert_eq!(
      interpret("ToString[Integrate[Log[2 x], x], InputForm]").unwrap(),
      "-x + x*Log[2*x]"
    );
    assert_eq!(
      interpret("ToString[Simplify[D[Integrate[Log[2 x], x], x]], InputForm]")
        .unwrap(),
      "Log[2*x]"
    );
  }

  #[test]
  fn a_negative_exponent_keeps_its_power_form_after_a_minus() {
    clear_state();
    for (code, expected) in [
      ("ToString[Integrate[E^(-x), x], InputForm]", "-E^(-x)"),
      ("ToString[-E^(-x), InputForm]", "-E^(-x)"),
      ("ToString[-2^(-x), InputForm]", "-2^(-x)"),
      ("ToString[-a^(-x), InputForm]", "-a^(-x)"),
      ("ToString[-x^(-y), InputForm]", "-x^(-y)"),
      // More than the -1 coefficient, and the reciprocal form is the one
      // wolframscript writes.
      ("ToString[-2 E^(-x), InputForm]", "-2/E^x"),
      ("ToString[a E^(-x), InputForm]", "a/E^x"),
      ("ToString[-E^(-x) y, InputForm]", "-(y/E^x)"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn a_logarithmic_antiderivative_keeps_its_common_factor() {
    clear_state();
    for (code, expected) in [
      ("Integrate[x*Log[x], x]", "(x^2*(-1 + 2*Log[x]))/4"),
      ("Integrate[x^2*Log[x], x]", "(x^3*(-1 + 3*Log[x]))/9"),
      // A sum with nothing logarithmic in it stays as it was.
      ("Integrate[x^3 + 2 x, x]", "x^2 + x^4/4"),
      ("Integrate[x/(x + 1), x]", "x - Log[1 + x]"),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{code}, InputForm]")).unwrap(),
        expected,
        "{code}"
      );
    }
  }
}

// CaputoD — the Caputo fractional differintegral. For a power the answer is a
// single Gamma ratio, and the operator is linear, so a polynomial goes term by
// term. Values verified against wolframscript.
mod caputo_d {
  use super::*;

  /// The result of `code`, written the way `InputForm` writes it.
  fn form(code: &str) -> String {
    interpret(&format!("ToString[{code}, InputForm]")).unwrap()
  }

  #[test]
  fn a_power_gives_a_gamma_ratio() {
    clear_state();
    for (code, expected) in [
      ("CaputoD[t^2, {t, 1/2}]", "(8*t^(3/2))/(3*Sqrt[Pi])"),
      ("CaputoD[t^3, {t, 1/2}]", "(16*t^(5/2))/(5*Sqrt[Pi])"),
      ("CaputoD[t, {t, 1/2}]", "(2*Sqrt[t])/Sqrt[Pi]"),
      ("CaputoD[t^4, {t, 1/2}]", "(128*t^(7/2))/(35*Sqrt[Pi])"),
      (
        "CaputoD[t^10, {t, 1/2}]",
        "(262144*t^(19/2))/(46189*Sqrt[Pi])",
      ),
      // An order past one differentiates further before integrating back.
      ("CaputoD[t^2, {t, 3/2}]", "(4*Sqrt[t])/Sqrt[Pi]"),
      ("CaputoD[t^5, {t, 5/2}]", "(64*t^(5/2))/Sqrt[Pi]"),
      // A Gamma that does not reduce is left standing.
      ("CaputoD[t^2, {t, 1/3}]", "(2*t^(5/3))/Gamma[8/3]"),
      (
        "CaputoD[t^(2/3), {t, 1/2}]",
        "(t^(1/6)*Gamma[5/3])/Gamma[7/6]",
      ),
      // The power need not be whole.
      ("CaputoD[t^(1/2), {t, 1/2}]", "Sqrt[Pi]/2"),
      ("CaputoD[t^(3/2), {t, 1/2}]", "(3*Sqrt[Pi]*t)/4"),
      // A whole order is the ordinary derivative.
      ("CaputoD[t^2, {t, 1}]", "2*t"),
      ("CaputoD[t^2, {t, 2}]", "2"),
      ("CaputoD[t^3, {t, 3}]", "6"),
      // Order zero asks for nothing.
      ("CaputoD[t^2, {t, 0}]", "t^2"),
      // A negative order integrates instead.
      ("CaputoD[t^2, {t, -1}]", "t^3/3"),
      ("CaputoD[t^2, {t, -2}]", "t^4/12"),
      ("CaputoD[t^2, {t, -1/2}]", "(16*t^(5/2))/(15*Sqrt[Pi])"),
      ("CaputoD[1, {t, -1/2}]", "(2*Sqrt[t])/Sqrt[Pi]"),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }

  // The property Caputo is chosen for: a constant differentiates away, where
  // Riemann–Liouville would leave a `t^(-α)` behind.
  #[test]
  fn a_constant_vanishes_under_a_positive_order() {
    clear_state();
    for code in [
      "CaputoD[1, {t, 1/2}]",
      "CaputoD[2, {t, 1/2}]",
      "CaputoD[c, {t, 1/2}]",
      "CaputoD[1, {t, 1}]",
      "CaputoD[0, {t, 1/2}]",
      // Nothing in the expression depends on the variable asked about.
      "CaputoD[t^2, {s, 1/2}]",
    ] {
      assert_eq!(interpret(code).unwrap(), "0", "{code}");
    }
  }

  #[test]
  fn the_operator_is_linear_over_the_expanded_input() {
    clear_state();
    for (code, expected) in [
      (
        "CaputoD[t^2 + t, {t, 1/2}]",
        "(2*Sqrt[t])/Sqrt[Pi] + (8*t^(3/2))/(3*Sqrt[Pi])",
      ),
      ("CaputoD[3 t^2, {t, 1/2}]", "(8*t^(3/2))/Sqrt[Pi]"),
      ("CaputoD[t^2/3, {t, 1/2}]", "(8*t^(3/2))/(9*Sqrt[Pi])"),
      ("CaputoD[-t^2, {t, 1/2}]", "(-8*t^(3/2))/(3*Sqrt[Pi])"),
      // A symbolic factor rides along as a coefficient.
      ("CaputoD[c t^2, {t, 1/2}]", "(8*c*t^(3/2))/(3*Sqrt[Pi])"),
      ("CaputoD[t^2 u, {t, 1/2}]", "(8*t^(3/2)*u)/(3*Sqrt[Pi])"),
      (
        "CaputoD[a t^2 + b t + c, {t, 1/2}]",
        "(2*b*Sqrt[t])/Sqrt[Pi] + (8*a*t^(3/2))/(3*Sqrt[Pi])",
      ),
      // The input is expanded first.
      (
        "CaputoD[(t + 1)^2, {t, 1/2}]",
        "(4*Sqrt[t])/Sqrt[Pi] + (8*t^(3/2))/(3*Sqrt[Pi])",
      ),
      (
        "CaputoD[5 t^3 + 2 t, {t, 1/2}]",
        "(4*Sqrt[t])/Sqrt[Pi] + (16*t^(5/2))/Sqrt[Pi]",
      ),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }

  // A symbolic order stands for the plain Gamma ratio only for a whole power
  // of at least two; below that wolframscript splits on the order's sign,
  // which is left unevaluated here.
  #[test]
  fn a_symbolic_order_covers_the_whole_powers() {
    clear_state();
    for (code, expected) in [
      (
        "CaputoD[t^2, {t, alpha}]",
        "(2*t^(2 - alpha))/Gamma[3 - alpha]",
      ),
      (
        "CaputoD[t^3, {t, alpha}]",
        "(6*t^(3 - alpha))/Gamma[4 - alpha]",
      ),
      (
        "CaputoD[t^5, {t, alpha}]",
        "(120*t^(5 - alpha))/Gamma[6 - alpha]",
      ),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }

  // A power the integration step cannot reach reports ::sing; one the
  // differentiation step already flattens is left standing, as wolframscript
  // leaves it.
  #[test]
  fn orders_the_integral_cannot_reach_are_reported() {
    clear_state();
    for code in [
      "CaputoD[t^(-1/2), {t, 1/2}]",
      "CaputoD[t^(-1/4), {t, 1/2}]",
      "CaputoD[t^(1/2), {t, 3/2}]",
      "CaputoD[t^(1/2), {t, 2}]",
      "CaputoD[t^(3/2), {t, 5/2}]",
      "CaputoD[t^(1/4), {t, 3/2}]",
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert!(
        result.warnings.iter().any(|w| w.contains("CaputoD::sing")),
        "expected ::sing for {code}, got {:?}",
        result.warnings
      );
    }
    // A whole power below the order, and a specification that is not one.
    for (code, expected) in [
      ("CaputoD[t^2, {t, 3}]", "CaputoD[t^2, {t, 3}]"),
      ("CaputoD[t, {t, 2}]", "CaputoD[t, {t, 2}]"),
      ("CaputoD[t^2, {t, 5/2}]", "CaputoD[t^2, {t, 5/2}]"),
      ("CaputoD[t, {t, 3/2}]", "CaputoD[t, {t, 3/2}]"),
      ("CaputoD[f[t], {t, 1/2}]", "CaputoD[f[t], {t, 1/2}]"),
      ("CaputoD[t^2, {t}]", "CaputoD[t^2, {t}]"),
      ("CaputoD[t^2, t]", "CaputoD[t^2, t]"),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }

  // A power that stays exact where the integral converges, including below
  // the axis when the order integrates rather than differentiates.
  #[test]
  fn a_negative_order_reaches_powers_a_positive_one_cannot() {
    clear_state();
    for (code, expected) in [
      ("CaputoD[t^(-1/2), {t, -1/2}]", "Sqrt[Pi]"),
      ("CaputoD[t^(-1/2), {t, -1}]", "2*Sqrt[t]"),
      ("CaputoD[t^(-3/2), {t, -1/2}]", "0"),
      ("CaputoD[t, {t, -1/2}]", "(4*t^(3/2))/(3*Sqrt[Pi])"),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }
}

mod bounded_oscillation_extrema {
  use super::*;

  #[test]
  fn abs_of_a_bounded_oscillation_sweeps_zero_to_one() {
    // |Sin[x]| oscillates over [0, 1], so its liminf is 0 rather than the -1
    // of the unwrapped Sin.
    assert_eq!(
      interpret("MaxLimit[Abs[Sin[x]], x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("MinLimit[Abs[Sin[x]], x -> Infinity]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("MaxLimit[Abs[Cos[x]], x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("MinLimit[Abs[Cos[x]], x -> Infinity]").unwrap(),
      "0"
    );
  }

  #[test]
  fn reciprocal_of_a_bounded_oscillation_is_unbounded_above() {
    // 1/|Sin[x]| comes arbitrarily close to 1 and grows without bound.
    assert_eq!(
      interpret("MaxLimit[1/Abs[Sin[x]], x -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("MinLimit[1/Abs[Sin[x]], x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("MaxLimit[Abs[1/Sin[x]], x -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("MaxLimit[1/Abs[Cos[x]], x -> Infinity]").unwrap(),
      "Infinity"
    );
  }
}

mod canceling_poles {
  use super::*;

  // Two terms that each diverge at the point but cancel: the sum is combined
  // over a common denominator before any numerical probe, which would lose
  // the cancellation between two ~1/h terms (wolframscript-verified).
  #[test]
  fn sum_of_canceling_poles() {
    assert_eq!(
      interpret("Limit[1/(z - 1) - 1/(z^2 - z), z -> 1]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Limit[1/(z - 1) + 1/(z^2 - z), z -> 1]").unwrap(),
      "Indeterminate"
    );
  }

  // The Laurent model of Zeta at 1 carries StieltjesGamma[1] as a
  // coefficient; the cancellation of the pole factor must survive it.
  #[test]
  fn zeta_pole_models_with_call_coefficients() {
    assert_eq!(
      interpret("Limit[Zeta[z] - Zeta[z]/z, z -> 1]").unwrap(),
      "1"
    );
    assert_eq!(interpret("Limit[(z - 1) Zeta[z]/z, z -> 1]").unwrap(), "1");
  }

  // `1/Sin[x]` evaluates to `Csc[x]`; the oscillation analysis must see
  // through the reciprocal head (wolframscript-verified).
  #[test]
  fn reciprocal_trig_extrema() {
    assert_eq!(
      interpret("MaxLimit[Abs[Csc[x]], x -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("MinLimit[Abs[Csc[x]], x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("MinLimit[Csc[x], x -> Infinity]").unwrap(),
      "-Infinity"
    );
    assert_eq!(
      interpret("MaxLimit[Sec[x], x -> Infinity]").unwrap(),
      "Infinity"
    );
  }
}

mod asymptotic_comparisons {
  use super::*;

  #[test]
  fn little_o_ordering_of_powers() {
    assert_eq!(
      interpret("AsymptoticLess[x, x^2, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLess[x^2, x, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticLess[x^2, x^3, x -> Infinity]").unwrap(),
      "True"
    );
    // Near 0 the ordering flips: the higher power is the smaller one.
    assert_eq!(
      interpret("AsymptoticLess[x, x^2, x -> 0]").unwrap(),
      "False"
    );
    assert_eq!(interpret("AsymptoticLess[x^2, x, x -> 0]").unwrap(), "True");
    assert_eq!(
      interpret("AsymptoticLess[1/x, 1/x^2, x -> 0]").unwrap(),
      "True"
    );
    // A function is never little-o of itself.
    assert_eq!(
      interpret("AsymptoticLess[x, x, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticGreater[x, x, x -> Infinity]").unwrap(),
      "False"
    );
  }

  #[test]
  fn little_o_across_growth_classes() {
    assert_eq!(
      interpret("AsymptoticLess[Log[x], x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLess[x, Exp[x], x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLess[Exp[-x], 1/x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLess[1, x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLess[1/x, 1, x -> Infinity]").unwrap(),
      "True"
    );
    // Two constants are the same order, so neither is little-o of the other.
    assert_eq!(
      interpret("AsymptoticLess[2, 3, x -> Infinity]").unwrap(),
      "False"
    );
    // A limit point other than infinity is honored.
    assert_eq!(
      interpret("AsymptoticLess[x, x^2, x -> 1]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticLess[x, x^2, x -> -Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLess[Sin[x], x, x -> 0]").unwrap(),
      "False"
    );
  }

  #[test]
  fn greater_is_less_with_the_arguments_swapped() {
    assert_eq!(
      interpret("AsymptoticGreater[x^2, x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticGreater[x, x^2, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticGreater[x, Log[x], x -> Infinity]").unwrap(),
      "True"
    );
  }

  #[test]
  fn big_o_allows_the_same_order() {
    assert_eq!(
      interpret("AsymptoticLessEqual[x, x^2, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLessEqual[x, x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLessEqual[x^2, x, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticLessEqual[2, 3, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticGreaterEqual[x, x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticGreaterEqual[x, x^2, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticGreaterEqual[x^2, x, x -> Infinity]").unwrap(),
      "True"
    );
  }

  #[test]
  fn big_o_tolerates_bounded_oscillation() {
    // Sin[x] has no limit, but it stays bounded, so it is O(1) without being
    // o(1) — and x Sin[x] is O(x) without being Theta[x].
    assert_eq!(
      interpret("AsymptoticLess[Sin[x], 1, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticLessEqual[Sin[x], 1, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLessEqual[Cos[x], 1, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEqual[Sin[x], 1, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticLessEqual[x*Sin[x], x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLess[x*Sin[x], x^2, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEqual[x*Sin[x], x, x -> Infinity]").unwrap(),
      "False"
    );
  }

  #[test]
  fn theta_ignores_constant_factors_and_lower_order_terms() {
    assert_eq!(
      interpret("AsymptoticEqual[x, x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEqual[2 x, x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEqual[3 x + 1, x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEqual[x^2 + x, x^2, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEqual[x, x^2, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticEqual[2, 3, x -> Infinity]").unwrap(),
      "True"
    );
  }

  #[test]
  fn equivalence_needs_the_ratio_to_reach_one() {
    // Unlike Theta, a constant factor breaks asymptotic equivalence.
    assert_eq!(
      interpret("AsymptoticEquivalent[x, x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEquivalent[2 x, x, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticEquivalent[2, 3, x -> Infinity]").unwrap(),
      "False"
    );
    // A lower-order additive term does not.
    assert_eq!(
      interpret("AsymptoticEquivalent[x + 1, x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEquivalent[x^2 + x, x^2, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEquivalent[Sin[x], x, x -> 0]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEquivalent[Sin[x], x, x -> Infinity]").unwrap(),
      "False"
    );
  }

  #[test]
  fn zero_arguments() {
    // 0/0 satisfies every comparison; a zero divisor satisfies none of the
    // "at most" ones.
    assert_eq!(
      interpret("AsymptoticLess[0, 0, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEqual[0, 0, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticEquivalent[0, 0, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLess[0, x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLessEqual[0, x, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticLess[x, 0, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticLessEqual[x, 0, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticEqual[x, 0, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticEquivalent[x, 0, x -> Infinity]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("AsymptoticGreater[x, 0, x -> Infinity]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AsymptoticGreaterEqual[x, 0, x -> Infinity]").unwrap(),
      "True"
    );
  }

  #[test]
  fn options_are_accepted_as_a_fourth_argument() {
    assert_eq!(
      interpret("AsymptoticLess[x, x^2, x -> Infinity, Assumptions -> True]")
        .unwrap(),
      "True"
    );
    // A fourth argument that is not an option leaves the call alone.
    assert_eq!(
      interpret("AsymptoticLess[x, x^2, x -> Infinity, 5]").unwrap(),
      "AsymptoticLess[x, x^2, x -> Infinity, 5]"
    );
  }

  #[test]
  fn bad_limit_specification_and_argument_count() {
    assert_eq!(
      interpret("AsymptoticLess[x, x^2, x]").unwrap(),
      "AsymptoticLess[x, x^2, x]"
    );
    assert_eq!(
      interpret("AsymptoticLess[x, x^2, {x -> Infinity}]").unwrap(),
      "AsymptoticLess[x, x^2, {x -> Infinity}]"
    );
    assert_eq!(
      interpret("AsymptoticLess[x, x^2]").unwrap(),
      "AsymptoticLess[x, x^2]"
    );
  }

  #[test]
  fn undecided_forms_stay_unevaluated() {
    // The multivariate form and parametric answers (which wolframscript
    // reports as a ConditionalExpression) are out of scope, and so is any
    // comparison whose underlying limit does not resolve.
    assert_eq!(
      interpret(
        "AsymptoticLess[x + y, x^2 + y^2, {x, y} -> {Infinity, Infinity}]"
      )
      .unwrap(),
      "AsymptoticLess[x + y, x^2 + y^2, {x, y} -> {Infinity, Infinity}]"
    );
    assert_eq!(
      interpret("AsymptoticLess[x^a, x^2, x -> Infinity]").unwrap(),
      "AsymptoticLess[x^a, x^2, x -> Infinity]"
    );
  }
}

mod limits_of_power_sums_at_infinity {
  use super::*;

  #[test]
  fn fractional_powers_in_a_sum() {
    // The approach to these limits is only O(x^(-1/2)) or O(x^(-1/3)), far too
    // slow for a numeric probe at x = 10^7 to recognize; they are decided from
    // the leading exponent instead.
    assert_eq!(
      interpret("Limit[x/(x + Sqrt[x]), x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Limit[(x + Sqrt[x])/x, x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Limit[x/(x + x^(2/3)), x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Limit[Sqrt[x]/(Sqrt[x] + 1), x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Limit[(Sqrt[x] + 1)/(Sqrt[x] + 2), x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Limit[(x + Sqrt[x])/(x - Sqrt[x]), x -> Infinity]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret(
        "Limit[(x^(1/2) + x^(1/3))/(x^(1/2) - x^(1/3)), x -> Infinity]"
      )
      .unwrap(),
      "1"
    );
  }

  #[test]
  fn leading_coefficient_ratio() {
    assert_eq!(
      interpret("Limit[(2 x + 3)/(x + Sqrt[x]), x -> Infinity]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Limit[(3 x^(3/2) + x)/(2 x^(3/2) - 1), x -> Infinity]")
        .unwrap(),
      "3/2"
    );
    assert_eq!(
      interpret("Limit[(2 x + 1)/(3 x - 1), x -> Infinity]").unwrap(),
      "2/3"
    );
    assert_eq!(
      interpret("Limit[(x^2 + 1)/(2 x^2 - 3), x -> Infinity]").unwrap(),
      "1/2"
    );
  }

  #[test]
  fn unequal_orders_give_zero_or_infinity() {
    assert_eq!(
      interpret("Limit[Sqrt[x]/(x + 1), x -> Infinity]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Limit[(x + 1)/(x^2 + Sqrt[x]), x -> Infinity]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Limit[1/(Sqrt[x] + 1), x -> Infinity]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Limit[(x^2 + Sqrt[x])/(x + 1), x -> Infinity]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Limit[Sqrt[x] + 1, x -> Infinity]").unwrap(),
      "Infinity"
    );
    // The sign comes from the leading coefficient, not from the lower terms.
    assert_eq!(
      interpret("Limit[(-x^2 + x)/(x + 1), x -> Infinity]").unwrap(),
      "-Infinity"
    );
    assert_eq!(
      interpret("Limit[(1 - x)/Sqrt[x], x -> Infinity]").unwrap(),
      "-Infinity"
    );
    assert_eq!(
      interpret("Limit[(2 - x^3)/(x^2 + 1), x -> Infinity]").unwrap(),
      "-Infinity"
    );
  }

  #[test]
  fn symbolic_leading_coefficients() {
    // A symbolic coefficient survives into the answer instead of being
    // silently dropped.
    assert_eq!(
      interpret("Limit[(a x + 1)/(x + 1), x -> Infinity]").unwrap(),
      "a"
    );
    assert_eq!(interpret("Limit[(a x + 5)/x, x -> Infinity]").unwrap(), "a");
    assert_eq!(
      interpret("Limit[(a x + b)/(c x + d), x -> Infinity]").unwrap(),
      "a/c"
    );
    // With an unknown sign the divergence stays symbolic.
    assert_eq!(
      interpret("Limit[(a x^2 + 1)/(x + 1), x -> Infinity]").unwrap(),
      "a*Infinity"
    );
    assert_eq!(
      interpret("Limit[a Sqrt[x], x -> Infinity]").unwrap(),
      "a*Infinity"
    );
    // A lower-order symbolic term does not change a zero limit.
    assert_eq!(
      interpret("Limit[(a x + 1)/(x^2 + 1), x -> Infinity]").unwrap(),
      "0"
    );
  }

  #[test]
  fn canceling_leading_terms_defer_to_the_other_paths() {
    // Sqrt[x^2 + x] - x has both leading terms of order 1 with coefficients
    // that cancel, so the leading-order analysis declines and the
    // conjugate-difference path answers.
    assert_eq!(
      interpret("Limit[Sqrt[x^2 + x] - x, x -> Infinity]").unwrap(),
      "1/2"
    );
    // Logarithms and exponentials are outside the analysis entirely.
    assert_eq!(interpret("Limit[Log[x]/x, x -> Infinity]").unwrap(), "0");
    assert_eq!(interpret("Limit[(1 + 1/n)^n, n -> Infinity]").unwrap(), "E");
    assert_eq!(interpret("Limit[x/Exp[x], x -> Infinity]").unwrap(), "0");
  }
}

mod limits_of_power_sums_at_zero {
  use super::*;

  #[test]
  fn lowest_order_terms_decide_the_ratio() {
    // As x -> 0 the smallest exponent dominates, so these are the ratio of
    // the two lowest-order coefficients. L'Hopital cannot settle them: each
    // step just produces another fractional-power quotient of the same shape.
    assert_eq!(
      interpret("Limit[(x + Sqrt[x])/(x - Sqrt[x]), x -> 0]").unwrap(),
      "-1"
    );
    assert_eq!(
      interpret("Limit[(Sqrt[x] + x)/(Sqrt[x] - x), x -> 0]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Limit[Sqrt[x]/(Sqrt[x] + x), x -> 0]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Limit[(x + x^(1/3))/(x - x^(1/3)), x -> 0]").unwrap(),
      "-1"
    );
    assert_eq!(
      interpret("Limit[(2 Sqrt[x] + x)/(3 Sqrt[x] - x), x -> 0]").unwrap(),
      "2/3"
    );
    assert_eq!(
      interpret("Limit[(x^2 + Sqrt[x])/(x + Sqrt[x]), x -> 0]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Limit[(x + x^2)/(x - x^3), x -> 0]").unwrap(),
      "1"
    );
  }

  #[test]
  fn a_higher_order_numerator_vanishes() {
    assert_eq!(interpret("Limit[x/Sqrt[x], x -> 0]").unwrap(), "0");
    assert_eq!(
      interpret("Limit[(x^(3/2) + x)/(x^(1/2) + x), x -> 0]").unwrap(),
      "0"
    );
    assert_eq!(interpret("Limit[x^2/x, x -> 0]").unwrap(), "0");
  }

  #[test]
  fn divergence_needs_the_two_sides_to_agree() {
    // 1/x^k only keeps its sign across the origin when k is an even integer.
    assert_eq!(interpret("Limit[1/x^2, x -> 0]").unwrap(), "Infinity");
    assert_eq!(interpret("Limit[1/x^4, x -> 0]").unwrap(), "Infinity");
    assert_eq!(interpret("Limit[5/x^6, x -> 0]").unwrap(), "Infinity");
    assert_eq!(interpret("Limit[-3/x^4, x -> 0]").unwrap(), "-Infinity");
    assert_eq!(interpret("Limit[(x + 1)/x^2, x -> 0]").unwrap(), "Infinity");
    assert_eq!(
      interpret("Limit[(x - 2)/x^2, x -> 0]").unwrap(),
      "-Infinity"
    );
    // An odd integer power flips sign, and a fractional one is not real to
    // the left of 0; both leave the two-sided limit undefined.
    assert_eq!(interpret("Limit[1/x, x -> 0]").unwrap(), "Indeterminate");
    assert_eq!(interpret("Limit[1/x^3, x -> 0]").unwrap(), "Indeterminate");
    assert_eq!(
      interpret("Limit[1/Sqrt[x], x -> 0]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Limit[1/x^(2/3), x -> 0]").unwrap(),
      "Indeterminate"
    );
  }

  #[test]
  fn a_direction_reinstates_the_one_sided_answer() {
    // The two-sided Indeterminate above is not allowed to swallow the
    // one-sided limits.
    assert_eq!(
      interpret(r#"Limit[1/x, x -> 0, Direction -> "FromAbove"]"#).unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret(r#"Limit[1/x, x -> 0, Direction -> "FromBelow"]"#).unwrap(),
      "-Infinity"
    );
  }

  #[test]
  fn transcendental_limits_keep_their_own_paths() {
    assert_eq!(interpret("Limit[Sin[x]/x, x -> 0]").unwrap(), "1");
    assert_eq!(interpret("Limit[Tan[x]/x, x -> 0]").unwrap(), "1");
    assert_eq!(interpret("Limit[(1 - Cos[x])/x^2, x -> 0]").unwrap(), "1/2");
    assert_eq!(
      interpret("Limit[(Sin[x] - x)/x^3, x -> 0]").unwrap(),
      "-1/6"
    );
    assert_eq!(interpret("Limit[x Log[x], x -> 0]").unwrap(), "0");
  }
}

mod unevaluated_limit_echoes_the_original {
  use super::*;

  #[test]
  fn an_unresolved_limit_does_not_leak_a_rewritten_expression() {
    // Several strategies recurse on a rewritten form (a L'Hopital derivative
    // ratio, an asymptotic expansion). When none resolves, the echo has to be
    // the caller's own input, not the internal rewrite.
    let out = interpret("Limit[f[x]/g[x], x -> 0]").unwrap();
    assert_eq!(out, "Limit[f[x]/g[x], x -> 0]");
    // Whatever a Gamma quotient at infinity does internally, an unresolved
    // result still echoes what was asked.
    let out = interpret("Limit[h[x], x -> Infinity]").unwrap();
    assert_eq!(out, "Limit[h[x], x -> Infinity]");
  }
}

mod differential_notation {
  use super::*;

  /// `ⅆx` is the differential of `x`, the notation the "Linear
  /// Approximations" chapter states its error estimates in. It has no value
  /// of its own, so an equation between differentials stays symbolic and a
  /// rule can replace a whole differential.
  #[test]
  fn a_differential_is_a_symbolic_factor() {
    assert_eq!(
      interpret(r"\[DifferentialD]area == 2 \[Pi] r \[DifferentialD]r")
        .unwrap(),
      "DifferentialD[area] == 2*Pi*r*DifferentialD[r]"
    );
    assert_eq!(
      interpret(
        r"sol = \[DifferentialD]area == 2 \[Pi] r \[DifferentialD]r; \
          sol /. {r -> 50, \[DifferentialD]r -> 0.1}"
      )
      .unwrap(),
      "DifferentialD[area] == 31.41592653589793"
    );
  }

  /// The bare character a notebook stores it as parses the same way, even
  /// though Unicode files it under *letters* — `ⅆarea` is a differential,
  /// not a symbol named "ⅆarea".
  #[test]
  fn the_differential_character_is_not_part_of_the_name() {
    assert_eq!(interpret("\u{2146}area").unwrap(), "DifferentialD[area]");
    assert_eq!(interpret("\u{F74C}x").unwrap(), "DifferentialD[x]");
  }
}

/// ∫f(a·x + b) dx = F(a·x + b)/a. The per-function rules only ever covered a
/// zero offset, so a shifted argument did not integrate at all — not even
/// `Exp[x + y]`. Found by the differential fuzzer on `Integrate[Tan[x + y], x]`.
mod integrate_shifted_argument {
  use super::*;

  #[test]
  fn shifted_trig() {
    for (code, expected) in [
      ("Integrate[Tan[x + y], x]", "-Log[Cos[x + y]]"),
      ("Integrate[Tan[x + 1], x]", "-Log[Cos[1 + x]]"),
      ("Integrate[Tan[2*x + y], x]", "-1/2*Log[Cos[2*x + y]]"),
      ("Integrate[Cot[x + y], x]", "Log[Sin[x + y]]"),
      ("Integrate[Sec[x + y], x]", "ArcCoth[Sin[x + y]]"),
      ("Integrate[Sin[2*x + 1], x]", "-1/2*Cos[1 + 2*x]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "for {code}");
    }
  }

  #[test]
  fn shifted_exponential() {
    assert_eq!(interpret("Integrate[Exp[x + y], x]").unwrap(), "E^(x + y)");
    assert_eq!(
      interpret("Integrate[E^(2*x + 1), x]").unwrap(),
      "E^(1 + 2*x)/2"
    );
  }

  /// A zero offset must stay with the per-function rules, which have their
  /// own output shapes: substituting instead gave `x*(-1 + Log[2*x])` where
  /// wolframscript writes `-x + x*Log[2*x]`.
  #[test]
  fn unshifted_arguments_keep_their_own_shape() {
    assert_eq!(
      interpret("Integrate[Log[2*x], x]").unwrap(),
      "-x + x*Log[2*x]"
    );
    assert_eq!(
      interpret("Integrate[ArcSin[2*x], x]").unwrap(),
      "Sqrt[1 - 4*x^2]/2 + x*ArcSin[2*x]"
    );
    assert_eq!(interpret("Integrate[E^(2*x), x]").unwrap(), "E^(2*x)/2");
    assert_eq!(interpret("Integrate[Tan[x], x]").unwrap(), "-Log[Cos[x]]");
  }
}

/// Integer polynomial long division needs a leading divisor coefficient of
/// ±1, so an improper fraction over a non-monic denominator did not
/// integrate at all. Pseudo-division scales the numerator first.
mod integrate_improper_non_monic {
  use super::*;

  #[test]
  fn improper_fractions_over_non_monic_denominators() {
    for (code, expected) in [
      (
        "Integrate[x^2/(2*x^2 + 1), x]",
        "(x - ArcTan[Sqrt[2]*x]/Sqrt[2])/2",
      ),
      (
        "Integrate[(x^2 + 1)/(2*x^2 + 1), x]",
        "(x + ArcTan[Sqrt[2]*x]/Sqrt[2])/2",
      ),
      (
        "Integrate[(1 + x^3)/(2*x^2 + 1), x]",
        "(x^2 + 2*Sqrt[2]*ArcTan[Sqrt[2]*x] - Log[1 + 2*x^2]/2)/4",
      ),
      (
        "Integrate[x^2/(2*x^2 - 8), x]",
        "(x + Log[2 - x] - Log[2 + x])/2",
      ),
      (
        "Integrate[x^4/(3*x^2 + 1), x]",
        "(-3*x + 3*x^3 + Sqrt[3]*ArcTan[Sqrt[3]*x])/27",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "for {code}");
    }
  }

  /// Monic denominators keep the shape they already had.
  #[test]
  fn monic_denominators_are_unchanged() {
    assert_eq!(
      interpret("Integrate[(1 + x^3)/(1 + x^2), x]").unwrap(),
      "x^2/2 + ArcTan[x] - Log[1 + x^2]/2"
    );
    assert_eq!(
      interpret("Integrate[(5*x^3)/(1 + x^2), x]").unwrap(),
      "5*(x^2/2 - Log[1 + x^2]/2)"
    );
  }
}

/// ∫Tan[u]^n and ∫Cot[u]^n for n ≥ 3, which did not evaluate at all — only
/// the squared case was covered. wolframscript answers even powers in the
/// Tan/Cot basis with an `ArcTan[Tan[u]]` linear term and odd powers in the
/// Sec/Csc basis with a `Log`, which is what the `s = Sec[u]` substitution
/// produces. Found by the differential fuzzer.
mod integrate_tangent_powers {
  use super::*;

  #[test]
  fn odd_powers_use_the_secant_basis() {
    for (code, expected) in [
      ("Integrate[Tan[x]^3, x]", "Log[Cos[x]] + Sec[x]^2/2"),
      (
        "Integrate[Tan[x]^5, x]",
        "-Log[Cos[x]] - Sec[x]^2 + Sec[x]^4/4",
      ),
      ("Integrate[Cot[x]^3, x]", "-1/2*Csc[x]^2 - Log[Sin[x]]"),
      ("Integrate[Tan[2*x]^3, x]", "Log[Cos[2*x]]/2 + Sec[2*x]^2/4"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "for {code}");
    }
  }

  #[test]
  fn even_powers_use_the_tangent_basis() {
    for (code, expected) in [
      ("Integrate[Tan[x]^2, x]", "-ArcTan[Tan[x]] + Tan[x]"),
      (
        "Integrate[Tan[x]^4, x]",
        "ArcTan[Tan[x]] - Tan[x] + Tan[x]^3/3",
      ),
      ("Integrate[Cot[x]^2, x]", "-ArcTan[Tan[x]] - Cot[x]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "for {code}");
    }
  }

  /// A power of a shifted argument reaches the same rules through the
  /// linear substitution.
  #[test]
  fn powers_of_a_shifted_argument() {
    assert_eq!(
      interpret("Integrate[Tan[x + y]^3, x]").unwrap(),
      "Log[Cos[x + y]] + Sec[x + y]^2/2"
    );
    assert_eq!(
      interpret("Integrate[Sin[x + y]^2, x]").unwrap(),
      "(x + y)/2 - Sin[2*(x + y)]/4"
    );
  }
}

mod extremum_partial_derivatives {
  use super::*;

  #[test]
  fn partial_derivative_picks_the_extremal_slot() {
    for (code, expected) in [
      ("Derivative[0, 1][Max][0.5, 2.25]", "1"),
      ("Derivative[1, 0][Max][0.5, 2.25]", "0"),
      ("Derivative[1, 0, 0][Min][1, 2, 3]", "1"),
      ("Derivative[0, 0, 1][Min][1, 2, 3]", "0"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "for {code}");
    }
  }

  #[test]
  fn higher_order_partials_vanish_away_from_ties() {
    for (code, expected) in [
      ("Derivative[0, 2][Max][0.5, 2.25]", "0"),
      ("Derivative[0, 3][Min][0.5, 2.25]", "0"),
      // wolframscript gives the exact 0 for the flat branch via a
      // Piecewise derivative (see conformance_gaps.md); compare by value.
      (
        "g[t_] := Min[2.25, Max[1.25, t^3]]; \
         {Derivative[2][g][0.5] == 0, Derivative[2][g][1.2]}",
        "{True, 7.199999999999999}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "for {code}");
    }
  }

  #[test]
  fn high_interpolation_order_is_global_polynomial() {
    assert_eq!(
      interpret(
        "pts = {{0, 0}, {1, 1}, {2, 0}, {3, 2}, {4, 1}}; \
         f = Interpolation[pts, InterpolationOrder -> 4]; \
         {f[\"InterpolationOrder\"], Chop[f[0.5] - InterpolatingPolynomial[pts, x] /. x -> 0.5], \
          Round[Derivative[2][f][0.5], 0.001]}"
      )
      .unwrap(),
      "{{4}, 0, -7.708}"
    );
  }

  // The partial is 1 where its slot holds the first extremal argument, so a
  // tie goes to the earlier slot; symbolic arguments give the Piecewise
  // form wolframscript writes.
  #[test]
  fn tie_goes_to_the_first_slot() {
    assert_eq!(interpret("Derivative[0, 1][Max][2, 2]").unwrap(), "0");
    assert_eq!(interpret("Derivative[1, 0][Max][2, 2]").unwrap(), "1");
  }

  #[test]
  fn symbolic_partials_of_max_and_min() {
    assert_eq!(
      interpret("Derivative[0, 1][Max][x, y]").unwrap(),
      "Piecewise[{{0, x - y >= 0}}, 1]"
    );
    assert_eq!(
      interpret("Derivative[0, 1, 0][Max][x, y, z]").unwrap(),
      "Piecewise[{{0, x - y >= 0 && x - z >= 0}, {1, x - y < 0 && y - z >= 0}}, 0]"
    );
    assert_eq!(
      interpret("Derivative[0, 0, 1][Min][x, y, z]").unwrap(),
      "Piecewise[{{0, (x - y <= 0 && x - z <= 0) || (x - y > 0 && y - z <= 0)}}, 1]"
    );
    assert_eq!(interpret("Derivative[1, 1][Max][x, y]").unwrap(), "0");
  }

  #[test]
  fn derivative_of_clamped_user_function() {
    assert_eq!(
      interpret("g[t_] := Max[0.5, Min[2, t^2]]; g'[1.2]").unwrap(),
      "2.4"
    );
  }
}

mod parametric_ndsolve {
  use super::*;

  #[test]
  fn parametric_function_applies_once_parameters_are_numeric() {
    assert_eq!(
      interpret(
        "pf = y /. ParametricNDSolve[{y'[t] == -k y[t]^n, y[0] == 1}, y, \
         {t, 0, 10}, {k, n}]; Round[pf[1., 2.][2.], 0.001]"
      )
      .unwrap(),
      "0.333"
    );
  }

  #[test]
  fn parametric_function_is_inert_with_symbolic_parameters() {
    assert_eq!(
      interpret(
        "pf = y /. ParametricNDSolve[{y'[t] == -k y[t]^n, y[0] == 1}, y, \
         {t, 0, 10}, {k, n}]; pf[a, b][2.]"
      )
      .unwrap(),
      "ParametricFunction[<>][a, b][2.]"
    );
  }

  #[test]
  fn parametric_function_displays_opaquely() {
    assert_eq!(
      interpret(
        "y /. ParametricNDSolve[{y'[t] == -k y[t], y[0] == 1}, y, \
         {t, 0, 1}, {k}]"
      )
      .unwrap(),
      "ParametricFunction[<>]"
    );
  }

  #[test]
  fn parametric_ndsolve_value() {
    assert_eq!(
      interpret(
        "f = ParametricNDSolveValue[{y'[t] == -k y[t], y[0] == 1}, y, \
         {t, 0, 5}, {k}]; Round[f[0.5][2.], 0.001]"
      )
      .unwrap(),
      "0.368"
    );
  }

  #[test]
  fn find_fit_through_a_parametric_solution() {
    // Data from y' = -k y^n with k = 0.8, n = 2 (y = 1/(1 + 0.8 t)).
    assert_eq!(
      interpret(
        "pf = y /. ParametricNDSolve[{y'[t] == -k y[t]^n, y[0] == 1}, y, \
         {t, 0, 10}, {k, n}]; \
         data = Table[{i, 1/(1 + 0.8 i)}, {i, 0, 4, 0.5}]; \
         fit = FindFit[data, pf[k, n][t], {{k, 1.0, 2.0}, {n, 1.5, 2.0}}, t]; \
         Round[{k, n} /. fit, 0.001]"
      )
      .unwrap(),
      "{0.8, 2.}"
    );
  }

  /// Regression: the functions `ParametricNDSolve` returns for the unknowns
  /// of one system each integrated the whole system again, so reading all
  /// the unknowns at one set of parameter values cost one solve apiece.
  /// They share a single solve per set of values (`g` counts its calls:
  /// reading another unknown, or another time, adds none), and each still
  /// picks out its own unknown. (How many calls one solve makes is each
  /// system's own: one in Woxi, one per step in Wolfram.)
  #[test]
  fn unknowns_of_one_system_share_a_solve() {
    clear_state();
    assert_eq!(
      interpret(
        "count = 0; g[a_?NumericQ] := (count++; a); \
         pf = ParametricNDSolve[{y'[t] == -g[a] y[t], y[0] == 1, \
           z'[t] == y[t], z[0] == 0}, {y, z}, {t, 0, 1}, {a}]; \
         {py, pz} = {y, z} /. pf; \
         v1 = py[2.][0.5]; c1 = count; \
         v2 = pz[2.][0.5]; v3 = py[2.][1.]; c2 = count; \
         v4 = pz[3.][0.5]; c3 = count; v5 = py[3.][0.5]; c4 = count; \
         {c1 > 0, c2 == c1, c3 > c2, c4 == c3, \
          Round[10000 {v1, v2, v3}], Round[10000 {v5, v4}]}"
      )
      .unwrap(),
      "{True, True, True, True, {3679, 3161, 1353}, {2231, 2590}}"
    );
  }
}

mod sums_over_interpolation_data {
  use super::*;

  /// A term carrying an `InterpolatingFunction`'s table is grouped by its
  /// structure, not by its printed form — and when it is the only such
  /// term of a sum it is not keyed at all. Like terms still collect, and
  /// the sum still evaluates once its variable is given.
  #[test]
  fn terms_holding_a_solution_collect_and_evaluate() {
    clear_state();
    assert_eq!(
      interpret(
        "f = y /. First[NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 2}]]; \
         g = f[t]; \
         {g + g === 2 g, g - g, Head[0.3 - g], Head[g + 2 f[u]], \
          Length[g + 2 f[u] + g], \
          Round[1000 ((0.3 - g + 2 g) /. t -> 1.)], \
          Round[1000 ((1 - g)^2 /. t -> 0.5)]}"
      )
      .unwrap(),
      "{True, 0, Plus, Plus, 2, 668, 155}"
    );
  }
}

mod integrate_polynomial_over_sqrt_quadratic {
  use super::*;

  #[test]
  fn definite_integrals_over_unit_semicircle_radical() {
    for (input, expected) in [
      ("Integrate[z^2/Sqrt[1 - z^2], {z, 0, 1}]", "Pi/4"),
      ("Integrate[z^3/Sqrt[1 - z^2], {z, 0, 1}]", "2/3"),
      ("Integrate[z^4/Sqrt[1 - z^2], {z, 0, 1}]", "(3*Pi)/16"),
      (
        "Integrate[(1 + a z^2)/Sqrt[1 - z^2], {z, 0, 1}]",
        "Pi/2 + (a*Pi)/4",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn indefinite_integrals_differentiate_back() {
    for integrand in [
      "z^2/Sqrt[1 - z^2]",
      "z^5/Sqrt[3 - 2 z^2]",
      "(1 + z)^2/Sqrt[4 + z^2]",
    ] {
      let code = format!(
        "Abs[(D[Integrate[{integrand}, z], z] - {integrand}) /. z -> 0.3] < 10^-9"
      );
      assert_eq!(interpret(&code).unwrap(), "True", "{integrand}");
    }
    assert_eq!(
      interpret("Integrate[z/Sqrt[4 + z^2], z]").unwrap(),
      "Sqrt[4 + z^2]"
    );
  }

  #[test]
  fn numeric_series_coefficients_evaluate() {
    assert_eq!(
      interpret("N[Integrate[(1 + 0.5 z^2)/Sqrt[1 - z^2], {z, 0, 1}]]")
        .unwrap(),
      "1.9634954084936207"
    );
  }
}

mod infinity_stored_in_variable {
  use super::*;

  #[test]
  fn assigned_infinity_keeps_its_head() {
    assert_eq!(
      interpret("x = Infinity; Head[x]").unwrap(),
      "DirectedInfinity"
    );
    assert_eq!(interpret("x = -Infinity; x").unwrap(), "-Infinity");
  }

  #[test]
  fn symbols_named_like_float_words_stay_symbols() {
    assert_eq!(
      interpret("inf = 3; {inf, Head[nan]}").unwrap(),
      "{3, Symbol}"
    );
  }

  #[test]
  fn improper_integral_with_limit_held_in_variable_is_exact() {
    assert_eq!(
      interpret("b = Infinity; Integrate[1/x^2, {x, 1, b}]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret(
        "Module[{par = {1, Infinity}, a, b}, a = par[[1]]; b = par[[2]]; \
         Integrate[x^(-3), {x, a, b}]]"
      )
      .unwrap(),
      "1/2"
    );
  }
}

mod ndsolve_complex_rhs_real_valued {
  use super::*;

  #[test]
  fn real_valued_rhs_built_from_complex_pieces_is_solved() {
    // |2 + I x| = Sqrt[4 + x^2] is real along the trajectory, so
    // x' = Sqrt[4 + x^2], x[0] = 0 has the solution 2 Sinh[t].
    assert_eq!(
      interpret(
        "sol = NDSolve[{x'[t] == Sqrt[2 + I x[t]] Sqrt[2 - I x[t]], \
         x[0] == 0}, x[t], {t, 0, 1}]; \
         Abs[(x[t] /. First[sol] /. t -> 1) - 2 Sinh[1]] < 10^-3"
      )
      .unwrap(),
      "True"
    );
  }

  // A genuinely complex right-hand side is integrated as the real system of
  // its parts, as wolframscript integrates it.
  #[test]
  fn genuinely_complex_rhs_is_integrated() {
    assert_eq!(
      interpret(
        "sol = NDSolve[{x'[t] == I x[t], x[0] == 1}, x[t], {t, 0, 1}]; \
         Round[10^6 (x[t] /. First[sol] /. t -> 1)]"
      )
      .unwrap(),
      "540302 + 841471*I"
    );
  }
}

mod ndsolve_step_forcing {
  use super::*;

  // RK4 stages land exactly on the jump of a step function, where
  // `HeavisideTheta[0.]` stays symbolic. Previously the solve stalled at
  // the jump and returned a truncated solution.
  #[test]
  fn heaviside_forcing_solves_across_the_jump() {
    assert_eq!(
      interpret(
        "sol = NDSolve[{y[0] == 0, y'[0] == 0, \
         y''[t] + y'[t] == HeavisideTheta[t - 1]}, y, {t, 0, 5}]; \
         Abs[First[y[5] /. sol] - (3 + Exp[-4])] < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn unit_step_forcing_matches_heaviside() {
    assert_eq!(
      interpret(
        "a = y[5] /. NDSolve[{y[0] == 0, y'[0] == 0, \
         y''[t] + y'[t] == UnitStep[t - 1]}, y, {t, 0, 5}]; \
         b = y[5] /. NDSolve[{y[0] == 0, y'[0] == 0, \
         y''[t] + y'[t] == HeavisideTheta[t - 1]}, y, {t, 0, 5}]; \
         Abs[First[a] - First[b]] < 0.01"
      )
      .unwrap(),
      "True"
    );
  }

  // A forcing that is on only over a window `[a, b]` inside the domain:
  // written with a compound condition (`&&`, `||`, `!`, a chained
  // comparison, `Inequality`) in `If`, `Boole` or `Piecewise`. Such a
  // right-hand side used to fall back to the interpreter, whose adaptive
  // steps grew over the zero stretch before the window and jumped it, so
  // the solution stayed 0. The integral of the window is `b - a`.
  #[test]
  fn compound_condition_window_forcing_is_integrated() {
    for (a, b) in [("2", "3"), ("0.5", "0.75"), ("6", "8")] {
      for rhs in [
        format!("If[t >= {a} && t <= {b}, 1, 0]"),
        format!("If[{a} <= t <= {b}, 1, 0]"),
        format!("If[t < {a} || t > {b}, 0, 1]"),
        format!("If[!(t < {a} || t > {b}), 1, 0]"),
        format!("If[Inequality[{a}, LessEqual, t, Less, {b}], 1, 0]"),
        format!("Boole[{a} <= t <= {b}]"),
        format!("Piecewise[{{{{1, t >= {a} && t <= {b}}}}}]"),
        format!("Piecewise[{{{{0, t < {a}}}, {{1, t <= {b}}}}}, 0]"),
      ] {
        let code = format!(
          "Abs[(x[10] /. First[NDSolve[{{x'[t] == {rhs}, x[0] == 0}}, x, \
           {{t, 0, 10}}]]) - ({b} - {a})] < 0.01"
        );
        assert_eq!(interpret(&code).unwrap(), "True", "{code}");
      }
    }
  }

  // A half-sine bump through a compound condition drives a damped
  // oscillator, which stays at rest before the bump and moves after it.
  #[test]
  fn compound_condition_bump_drives_second_order_system() {
    assert_eq!(
      interpret(
        "s = First[NDSolve[{x''[t] + x'[t] + 4 x[t] == \
         If[t >= 2 && t <= 3, Sin[Pi (t - 2)], 0], x[0] == 0, x'[0] == 0}, \
         x, {t, 0, 10}]]; {x[1.9] /. s, Abs[x[3] /. s] > 0.05}"
      )
      .unwrap(),
      "{0., True}"
    );
  }

  // `Pi`, `E`, `Degree`, … in a right-hand side are numeric constants, not
  // calls for the interpreter to evaluate at every step.
  #[test]
  fn builtin_constants_in_rhs_are_numeric() {
    assert_eq!(
      interpret(
        "Abs[(x[1] /. First[NDSolve[{x'[t] == Pi + E t + Degree + \
         EulerGamma, x[0] == 0}, x, {t, 0, 1}]]) - \
         N[Pi + E/2 + Degree + EulerGamma]] < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn derivative_of_defined_function_with_list_product_body() {
    // The body `x/2 {…}` is a scalar times a list: it must be differentiated
    // element-wise, not with the scalar product rule applied to the list.
    assert_eq!(
      interpret("h[x_] := x/2 {x, x^2}; Derivative[1][h][t]").unwrap(),
      "{t, (3*t^2)/2}"
    );
    assert_eq!(
      interpret("h[x_] := x/2 {x, x^2}; h'[t]").unwrap(),
      "{t, (3*t^2)/2}"
    );
    assert_eq!(
      interpret("g[x_] := x/Pi {Sin[x], Cos[x]}; Derivative[1][g][t]").unwrap(),
      interpret("D[t/Pi {Sin[t], Cos[t]}, t]").unwrap()
    );
  }

  // A zero-length domain `{t, t0, t0}` (an animation clock sitting at its
  // start) is solved from the initial conditions instead of being left
  // unevaluated, for scalar equations and coupled systems alike.
  #[test]
  fn ndsolve_zero_length_domain() {
    assert_eq!(
      interpret(
        "NDSolve[{y'[t] + y[t] == 0, y[0] == 1}, y, {t, 0, 0}] /. \
         InterpolatingFunction[d_, __] :> Domain[d]"
      )
      .unwrap(),
      "{{y -> Domain[{{0., 0.}}]}}"
    );
    assert_eq!(
      interpret(
        "y[0] /. First[NDSolve[{y'[t] + y[t] == 0, y[0] == 3}, y, {t, 0, 0}]]"
      )
      .unwrap(),
      "3."
    );
    assert_eq!(
      interpret(
        "{x[2], x[2]} /. First[NDSolve[{x''[t] + x[t] == 0, x[2] == 1, x'[2] == 4}, x, {t, 2, 2}]]"
      )
      .unwrap(),
      "{1., 1.}"
    );
  }
}

mod ndsolve_delay_equations {
  use super::*;

  /// `x'[t] == -x[t - 1]` with constant history 1 has the piecewise
  /// polynomial solution 1 - t, (t-2)^2/2 - 1/2, ... (method of steps).
  #[test]
  fn single_delay_matches_method_of_steps() {
    let code = "s = NDSolve[{x'[t] == -x[t - 1], x[t /; t <= 0] == 1}, x, \
       {t, 0, 3}]; Round[{x[1/2], x[1], x[2], x[3]} /. First[s], 10^-4]";
    assert_eq!(interpret(code).unwrap(), "{1/2, 0, -1/2, -1667/10000}");
  }

  /// A zero delay is an ordinary ODE; the history condition just supplies
  /// the initial value.
  #[test]
  fn history_condition_with_zero_delay() {
    let code = "s = NDSolve[{y'[t] == -y[t] + 0.5*y[t - 0], \
       y[t /; t <= 0] == 2}, y, {t, 0, 2}]; \
       Round[y[2] /. First[s], 10^-3]";
    assert_eq!(interpret(code).unwrap(), "92/125");
  }

  /// A history condition may use any constant, and a parameterized
  /// delay inside a coupled system works as well.
  #[test]
  fn coupled_system_with_delay_and_history() {
    let code = "s = NDSolve[{u'[t] == -v[t - 2], v'[t] == u[t], \
       u[t /; t <= 0] == 1, v[t /; t <= 0] == 0}, {u, v}, {t, 0, 2}]; \
       Round[{u[2], v[2]} /. First[s], 10^-3]";
    assert_eq!(interpret(code).unwrap(), "{1, 2}");
  }

  /// A history reaching past the domain's start is the solution up to its
  /// end, and the equation takes over from there; the domain is still the
  /// one asked for (DiffusionThroughAMembrane).
  #[test]
  fn history_past_the_start() {
    let code = "s = First[NDSolve[{x'[t] == -x[t - 1], \
       x[t /; t <= 1/2] == 1 + t}, x, {t, 0, 5}]]; \
       {x[\"Domain\"] /. s, Round[x[{0, 1/4, 1/2, 3/2, 5/2}] /. s, 10^-4]}";
    assert_eq!(
      interpret(code).unwrap(),
      "{{{0., 5.}}, {1, 5/4, 3/2, 1/2, -5833/10000}}"
    );
  }

  /// A chaotic delay equation (the delayed logistic map, Mackey–Glass
  /// type) amplifies every error in the delayed values it reads, so the
  /// history has to be interpolated to the integrator's accuracy and the
  /// steps must not straddle the derivative jumps at t == 1, 2, ….
  /// Reference values from a fine-step method-of-steps RK4 solve.
  #[test]
  fn chaotic_delayed_logistic_equation_stays_accurate() {
    let code = "s = NDSolve[{0.2 x'[t] + x[t] == 4 x[t - 1] (1 - x[t - 1]),        x[t /; t < 0] == 0.8}, x, {t, 0, 30}];        {x[2], x[10], x[20], x[30]} /. First[s]";
    let result = interpret(code).unwrap();
    let nums: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split(", ")
      .map(|s| s.parse().unwrap())
      .collect();
    let expected = [0.9129873, 0.4099981, 0.8287493, 0.954719];
    for (got, want) in nums.iter().zip(expected) {
      assert!((got - want).abs() < 2e-5, "{result}");
    }
  }

  /// A lag that is no multiple of the grid's step still lands steps on
  /// the breakpoints t == τ, 2τ, …: `x'[t] == -x[t - 37/100]` with history
  /// 1 has the method-of-steps solution 1 - t + (t-τ)^2/2 - (t-2τ)^3/6 on
  /// [2τ, 3τ].
  #[test]
  fn delay_off_the_grid_matches_method_of_steps() {
    let code = "s = NDSolve[{x'[t] == -x[t - 37/100], x[t /; t <= 0] == 1},        x, {t, 0, 2}]; Round[{x[0.7], x[1.]} /. First[s], 10^-7]";
    assert_eq!(interpret(code).unwrap(), "{7089/20000, 1955207/10000000}");
  }
}

mod integrate_piecewise_disjunction {
  use super::*;

  // Regression: an `Or` of interval conditions used to integrate to garbage
  // (e.g. 7/2 instead of 3/2) because the generic antiderivative path ran.
  #[test]
  fn or_of_half_lines() {
    assert_eq!(
      interpret("Integrate[Piecewise[{{1/2, x < 3 || x > 7}}, 0], {x, 2, 9}]")
        .unwrap(),
      "3/2"
    );
  }

  #[test]
  fn or_of_ranges_with_polynomial_factor() {
    assert_eq!(
      interpret(
        "Integrate[x^2 Piecewise[{{1/2, 2 <= x <= 3 || 7 <= x <= 9}}, 0], {x, 2, 9}]"
      )
      .unwrap(),
      "135/2"
    );
  }
}

mod ndsolve_delay {
  use super::*;

  /// `NDSolve` integrates delay differential equations: the history
  /// `f[t /; t <= 0] == v` seeds the solution and `f[t - c]` looks up
  /// earlier values (method of steps). For `z'[t] == -z[t - 1]` with
  /// history 1 the exact solution is piecewise polynomial:
  /// z(2) == -1/2 and z(3) == -1/6.
  #[test]
  fn ndsolve_delay_differential_equation() {
    let code = "sol = NDSolve[{z'[t] == -z[t - 1], z[t /; t <= 0] == 1}, \
       {z[t]}, {t, 0, 3}]; \
       {z[t] /. sol /. t -> 2., z[t] /. sol /. t -> 3.}";
    let result = interpret(code).unwrap();
    let nums: Vec<f64> = result
      .trim_matches(['{', '}'])
      .split("}, {")
      .map(|s| s.parse().unwrap())
      .collect();
    assert!((nums[0] + 0.5).abs() < 1e-3, "{result}");
    assert!((nums[1] + 1.0 / 6.0).abs() < 1e-3, "{result}");
  }

  /// The history condition's variable has to be the independent variable —
  /// wolframscript leaves `z[s /; s <= 0] == 1` unevaluated — but the
  /// condition can arrive through a variable holding it, as a Module local
  /// initialized to `t /; t <= 0`.
  #[test]
  fn ndsolve_delay_history_condition_variable() {
    clear_state();
    assert_eq!(
      interpret(
        "Head[NDSolve[{z'[t] == -z[t - 1], z[s /; s <= 0] == 1}, z, {t, 0, 2}]]"
      )
      .unwrap(),
      "NDSolve"
    );
    let result = interpret(
      "Module[{c = If[PossibleZeroQ[1.], 0, t /; t <= 0]}, \
       Round[First[z /. NDSolve[{z'[t] == -z[t - 1], z[c] == 1}, z, \
       {t, 0, 2}]][2.], 0.001]]",
    )
    .unwrap();
    assert_eq!(result, "-0.5");
  }

  /// A delayed unknown can be mixed with an ordinary one that states its
  /// initial value as `w[0] == v`, and a zero delay is no delay at all.
  #[test]
  fn ndsolve_delay_system_mixes_plain_initial_values() {
    let code = "sol = NDSolve[{z'[t] == -z[t - 0] + w[t - 1], \
       z[t /; t <= 0] == 1, w'[t] == -w[t], w[0] == 2}, \
       {z[t], w[t]}, {t, 0, 2}]; \
       {Round[w[t] /. sol /. t -> 1., 0.0001], \
        Round[z[t] /. sol /. t -> 0.5, 0.0001]}";
    // w = 2 E^-t, so w(1) = 2/E = 0.7358.
    let result = interpret(code).unwrap();
    assert!(result.contains("0.7358"), "{result}");
  }

  /// A rule that names a symbol cannot match anything in an
  /// `InterpolatingFunction`'s tabulated data, so an NDSolve result is
  /// sampled through `/.` without walking (and copying) every data point;
  /// a rule that can match a number reaches the data, as in wolframscript.
  #[test]
  fn replace_all_and_interpolating_function_data() {
    assert_eq!(
      interpret(
        "f = Interpolation[{1, 4, 9, 16}]; \
         {(f /. 4 -> 5) === f, (h[f, t] /. t -> 2) === h[f, 2], \
          f[2], (g[t] /. g -> f /. t -> 2)}"
      )
      .unwrap(),
      "{False, True, 4, 4}"
    );
    // Applying a substituted function leaves no placeholder behind.
    assert_eq!(
      interpret(
        "s = NDSolve[{u'[x] == -u[x], u[0] == 1}, u, {x, 0, 2}]; \
         Round[(0.5 + u[x]) /. s /. x -> 1., 0.01]"
      )
      .unwrap(),
      "{0.87}"
    );
  }
}

mod integrate_linear_power {
  use super::*;

  #[test]
  fn fractional_power_of_linear_argument() {
    assert_eq!(
      interpret("Integrate[(1 - 3 x)^(-3/8), x]").unwrap(),
      "(-8*(1 - 3*x)^(5/8))/15"
    );
    assert_eq!(
      interpret("Integrate[Sqrt[2 + 3 x], x]").unwrap(),
      "(2*(2 + 3*x)^(3/2))/9"
    );
  }

  #[test]
  fn reciprocal_of_linear_argument_is_log() {
    assert_eq!(
      interpret("Integrate[1/(2 + 3 x), x]").unwrap(),
      "Log[2 + 3*x]/3"
    );
  }

  #[test]
  fn definite_integral_with_symbolic_upper_bound() {
    assert_eq!(
      interpret("Integrate[(1 + x)^(-1/3), {x, 0, 7}]").unwrap(),
      "9/2"
    );
    // wolframscript wraps this one in a ConditionalExpression on t (see
    // conformance_gaps.md); the values agree.
    assert_eq!(
      interpret("Integrate[2 (1 + 3 x)^(-1/2), {x, 0, t}] /. t -> 5").unwrap(),
      "4"
    );
  }

  // A symbolic exponent gets the generic antiderivative, without a p != -1
  // condition, like x^n.
  #[test]
  fn symbolic_exponent() {
    assert_eq!(
      interpret("Integrate[(a + b x)^n, x]").unwrap(),
      "(a + b*x)^(1 + n)/(b*(1 + n))"
    );
    assert_eq!(
      interpret("Integrate[(a + b x)^(n - 1), x]").unwrap(),
      "(a + b*x)^n/(b*n)"
    );
    assert_eq!(
      interpret("Integrate[(3 - x)^k, x]").unwrap(),
      "(3 - x)^(1 + k)/(-1 - k)"
    );
    assert_eq!(
      interpret("Integrate[(a x)^n, x] /. {a -> 2, n -> 3}").unwrap(),
      "2*x^4"
    );
  }
}

mod ndsolve_descending_and_compound_domain {
  use super::*;

  /// A descending range `{t, 0, -2}` integrates backwards and is reported
  /// over the ascending interval, like wolframscript.
  #[test]
  fn descending_range_integrates_backwards() {
    assert_eq!(
      interpret(
        "First[NDSolve[{x'[t] == -x[t], x[0] == 1}, {x[t]}, {t, 0, -2}]] /. \
         InterpolatingFunction[d_, __] :> Domain[d]"
      )
      .unwrap(),
      "{x[t] -> Domain[{{-2., 0.}}][t]}"
    );
    assert_eq!(
      interpret(
        "Round[x[t] /. First[NDSolve[{x'[t] == -x[t], x[0] == 1}, \
         {x[t]}, {t, 0, -2}]] /. t -> -2, 0.001]"
      )
      .unwrap(),
      "7.389"
    );
  }

  /// The independent variable may itself be a compound expression such as
  /// `Subscript[A, m]`.
  #[test]
  fn compound_independent_variable() {
    assert_eq!(
      interpret(
        "First[NDSolve[{x'[Subscript[A, m]] == -x[Subscript[A, m]], \
         x[0] == 1}, {x[Subscript[A, m]]}, {Subscript[A, m], 0, 2}]] /. \
         InterpolatingFunction[d_, __] :> Domain[d]"
      )
      .unwrap(),
      "{x[Subscript[A, m]] -> Domain[{{0., 2.}}][Subscript[A, m]]}"
    );
    assert_eq!(
      interpret(
        "Round[x[Subscript[A, m]] /. First[NDSolve[\
         {x'[Subscript[A, m]] == -x[Subscript[A, m]], x[0] == 1}, \
         {x[Subscript[A, m]]}, {Subscript[A, m], 0, 2}]] \
         /. Subscript[A, m] -> 2, 0.001]"
      )
      .unwrap(),
      "0.135"
    );
  }

  /// A right-hand side that switches branch at the start point
  /// (`If[s == 0, limit, general]`) never evaluates the singular branch
  /// there, in either direction.
  #[test]
  fn branch_on_independent_variable() {
    for (end, expected) in [(2, "1.605"), (-2, "-1.605")] {
      assert_eq!(
        interpret(&format!(
          "Round[u[s] /. First[NDSolve[{{u'[s] == If[s == 0, 1, Sin[s]/s], \
           u[0] == 0}}, {{u[s]}}, {{s, 0, {end}}}]] /. s -> {end}, 0.001]"
        ))
        .unwrap(),
        expected
      );
    }
  }

  /// An algebraic constraint that is transcendental in its unknown has no
  /// closed-form solution; the unknown is found numerically at every step,
  /// so the returned solution satisfies the constraint along the whole
  /// domain.
  #[test]
  fn transcendental_algebraic_constraint() {
    assert_eq!(
      interpret(
        "sol = First[NDSolve[{x'[t] == -x[t] + T[t]/10, \
         Exp[T[t]/5] + T[t] + x[t] == 5, T[0] == 2.4, x[0] == 1}, \
         {x, T}, {t, 0, 2}]]; \
         Table[Abs[Exp[T[s]/5] + T[s] + x[s] - 5] < 10^-6 /. sol, \
         {s, {0.5, 1., 2.}}]"
      )
      .unwrap(),
      "{True, True, True}"
    );
  }

  /// The constraint-defined unknown is returned like any other dependent
  /// function, and its value agrees with the root of the constraint.
  #[test]
  fn transcendental_constraint_unknown_value() {
    assert_eq!(
      interpret(
        "sol = First[NDSolve[{x'[t] == -x[t], x[t] + Log[y[t]] == 2, \
         y[0] == E, x[0] == 1}, {x, y}, {t, 0, 1}]]; \
         Round[y[1.] /. sol, 0.001]"
      )
      .unwrap(),
      "5.115"
    );
  }
}

mod stored_multi_derivative {
  use super::*;

  // A multi-index derivative operator stored in a variable applies to
  // arguments just like the inline `Derivative[1, 0][f][x, y]` form.
  #[test]
  fn variable_holding_partial_derivative() {
    assert_eq!(
      interpret("f[x_, y_] := x^2 y; g = Derivative[1, 0][f]; g[3, 4]")
        .unwrap(),
      "24"
    );
    assert_eq!(
      interpret("f[x_, y_] := x^2 y; g = Derivative[0, 1][f]; g[a, b]")
        .unwrap(),
      "a^2"
    );
  }

  #[test]
  fn partial_derivative_of_piecewise_definition() {
    assert_eq!(
      interpret(
        "f[s_, t_] := Piecewise[{{s^2 t, t < 5}}, 3]; g = Derivative[1, 0][f]; {g[2, 1], g[2, 7]}"
      )
      .unwrap(),
      "{4, 0}"
    );
  }
}

mod kernel_format_interpolating_function {
  use super::*;

  // NDSolve stores each point's derivatives after its value (here y, y',
  // y''); only the value used to be skipped for the packed form, which then
  // had three times too many entries and failed to apply.
  #[test]
  fn values_with_stored_derivatives() {
    assert_eq!(
      interpret(
        "InterpolatingFunction[{{0., 0.3}}, {5, 7, 2, {4}, {4}, 0, 0, 0, 0, Automatic, {}, {}, False}, \
         {{0., 0.1, 0.2, 0.3}}, {Developer`PackedArrayForm, {0, 3, 6, 9, 12}, \
         {1., 0., -1., 0.995004, -0.0998334, -0.995004, 0.980067, -0.198669, -0.980067, \
         0.955336, -0.29552, -0.955336}}, {Automatic}][0.2]"
      )
      .unwrap(),
      "0.980067"
    );
    // Unpacked per-point lists: {value} for Interpolation, {value, value'}
    // for a vector NDSolve solution.
    assert_eq!(
      interpret(
        "InterpolatingFunction[{{1, 5}}, {5, 3, 0, {5}, {4}, 0, 0, 0, 0, Automatic, {}, {}, False}, \
         {{1, 2, 3, 4, 5}}, {{1}, {4}, {9}, {16}, {25}}, {Automatic}][5/2]"
      )
      .unwrap(),
      "25/4"
    );
    assert_eq!(
      interpret(
        "InterpolatingFunction[{{0., 0.3}}, {5, 3, 1, {3}, {4}, 0, 0, 0, 0, Automatic, {}, {}, False}, \
         {{0., 0.15, 0.3}}, {{{1., 0.}, {0., -1.}}, {{0.988, -0.149}, {-0.149, -0.988}}, \
         {{0.955, -0.296}, {-0.296, -0.955}}}, {Automatic}][0.15]"
      )
      .unwrap(),
      "{0.988, -0.149}"
    );
  }

  #[test]
  fn linear_stored_form_is_applied() {
    // The five-argument form a saved notebook holds (packed values,
    // `{order + 1}` in the info list) evaluates like `Interpolation` does.
    assert_eq!(
      interpret(
        "InterpolatingFunction[{{0., 4.}}, {3, 3, 0, {4}, {2}, 0, 0, 0, 0}, \
         {{0., 1., 2., 4.}}, {Developer`PackedArrayForm, {0, 1, 2, 3, 4}, \
         {1., 3., 2., 6.}}, {Automatic}][3]"
      )
      .unwrap(),
      "4."
    );
  }

  #[test]
  fn zero_imaginary_values_read_as_real() {
    // Data fitted as complex is saved as `x + 0. I`, and its values stay
    // complex, as in wolframscript.
    assert_eq!(
      interpret(
        "InterpolatingFunction[{{0., 4.}}, {3, 3, 0, {4}, {2}, 0, 0, 0, 0}, \
         {{0., 1., 2., 4.}}, {Developer`PackedArrayForm, {0, 1, 2, 3, 4}, \
         {1. + 0. I, 3. + 0. I, 2. + 0. I, 6. + 0. I}}, {Automatic}][3]"
      )
      .unwrap(),
      "4. + 0.*I"
    );
  }

  #[test]
  fn compressed_grid_applies_when_called_inline() {
    // The grid and the packed offsets are stored as `CompressedData[…]`; a
    // call on the literal function (not one held in a symbol) must decode
    // them first, and a symbolic argument leaves the call unevaluated.
    let f = "InterpolatingFunction[{{0., 4.}}, {3, 3, 0, {4}, {2}, 0, 0, 0, 0}, \
             CompressedData[\"1:eJxTTMoPSmViYGBgBGIWBnTwwR7KcIBQAg4AZn8DcA==\"], \
             {Developer`PackedArrayForm, \
             CompressedData[\"1:eJxTTMoPymNkYGBgZYAAEJsJiJmBmAWIATUJAcM=\"], \
             {1., 3., 2., 6.}}, {Automatic}]";
    assert_eq!(interpret(&format!("{f}[3]")).unwrap(), "4.");
    assert_eq!(interpret(&format!("g[t_] = {f}[t]; g[3]")).unwrap(), "4.");
  }

  #[test]
  fn stored_form_matches_interpolation() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 1.}, {1, 3.}, {2, 2.}}, InterpolationOrder -> 1]; \
         g = InterpolatingFunction[{{0, 2}}, {3, 3, 0, {3}, {2}, 0, 0, 0, 0}, \
         {{0, 1, 2}}, {Developer`PackedArrayForm, {0, 1, 2, 3}, {1., 3., 2.}}, \
         {Automatic}]; g[0.25] == f[0.25] && g[1.5] == f[1.5]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod ndsolve_complex_periodic_pde {
  use super::*;

  /// A plane wave `Exp[I k x]` of the free Schrödinger equation on a
  /// periodic interval keeps its shape and only picks up the phase
  /// `Exp[-I k^2 t]`.
  #[test]
  fn free_schroedinger_plane_wave_matches_exact_solution() {
    assert_eq!(
      interpret(
        "k = 2 Pi/10.; \
         s = NDSolve[{I D[u[t, x], t] + D[u[t, x], x, x] == 0, \
           u[0, x] == E^(I k x), u[t, -5.] == u[t, 5.]}, \
           u, {t, 0, 2}, {x, -5., 5.}]; \
         (Abs[u[1.5, 0.7] - E^(I (k 0.7 - k^2 1.5))] /. First[s]) < 10^-4"
      )
      .unwrap(),
      "True"
    );
  }

  /// A nonlinear, forced equation with a complex coefficient on the time
  /// derivative: the solution is complex, and without forcing the
  /// discrete mass `Sum[Abs[u]^2]` is conserved.
  #[test]
  fn nonlinear_schroedinger_conserves_mass() {
    assert_eq!(
      interpret(
        "s = NDSolve[{I D[u[t, x], t] + D[u[t, x], x, x] + 2 Abs[u[t, x]]^2 u[t, x] == 0, \
           u[0, x] == E^(-(x - 1.)^2) + E^(-(x + 1.)^2), u[t, -5.] == u[t, 5.]}, \
           u, {t, 0, 2}, {x, -5., 5.}]; \
         m[t_] := Total[Table[Abs[u[t, x]]^2, {x, -5., 4.9, 0.1}]] /. First[s]; \
         Abs[m[2.] - m[0.]]/m[0.] < 10^-2"
      )
      .unwrap(),
      "True"
    );
  }

  /// A complex Ginzburg–Landau equation started from the uniform state
  /// settles on a plane wave `E^(-2 I t)` of modulus 1. Its phase turns
  /// about 2 radians per default output row spacing, so the stored time
  /// rows must follow the rotation: otherwise `Abs` of the interpolated
  /// solution dips between rows.
  #[test]
  fn rotating_phase_keeps_modulus_between_time_rows() {
    assert_eq!(
      interpret(
        "s = NDSolve[{D[u[t, x], t] == u[t, x] - (1 + 2 I) Abs[u[t, x]]^2 u[t, x] \
           + D[u[t, x], x, x], u[0, x] == 1, u[t, -10] == u[t, 10]}, \
           u, {t, 0, 60}, {x, -10, 10}]; \
         Min[Table[Abs[u[t, 3.]], {t, 0, 60, 0.37}] /. First[s]] > 0.999"
      )
      .unwrap(),
      "True"
    );
  }

  /// `Abs` of a complex PDE solution, substituted into a plot body with
  /// `Evaluate`, samples to a density plot (the solution's tables are
  /// carried through every sample point unchanged).
  #[test]
  fn density_plot_of_complex_pde_solution() {
    assert_eq!(
      interpret(
        "s = NDSolve[{D[u[t, x], t] == u[t, x] - (1 + 2 I) Abs[u[t, x]]^2 u[t, x] \
           + D[u[t, x], x, x], u[0, x] == E^(-x^2), u[t, -10] == u[t, 10]}, \
           u, {t, 0, 20}, {x, -10, 10}]; \
         Head[DensityPlot[Evaluate[Abs[u[t, x]] /. s], {t, 0, 20}, {x, -10, 10}, \
           PlotPoints -> 10, MaxRecursion -> 1]]"
      )
      .unwrap(),
      "Graphics"
    );
  }

  /// The forcing term and initial profile may be complex expressions of
  /// `x`, and the result is complex (not just its absolute value).
  #[test]
  fn complex_initial_profile_gives_complex_solution() {
    assert_eq!(
      interpret(
        "s = NDSolve[{I D[u[t, x], t] + D[u[t, x], x, x] == 0, \
           u[0, x] == E^(-x^2) E^(2 I x), u[t, -5.] == u[t, 5.]}, \
           u, {t, 0, 1}, {x, -5., 5.}]; \
         (Im[u[0.5, 0.3]] != 0 && Abs[u[0, 0.] - 1.] < 10^-6) /. First[s]"
      )
      .unwrap(),
      "True"
    );
  }

  /// With the space variable declared first, the solution takes its
  /// arguments in that order.
  #[test]
  fn space_variable_declared_first() {
    assert_eq!(
      interpret(
        "k = 2 Pi/10.; \
         s = NDSolve[{I D[u[x, t], t] + D[u[x, t], x, x] == 0, \
           u[x, 0] == E^(I k x), u[-5., t] == u[5., t]}, \
           u, {x, -5., 5.}, {t, 0, 2}]; \
         (Abs[u[0.7, 1.5] - E^(I (k 0.7 - k^2 1.5))] /. First[s]) < 10^-4"
      )
      .unwrap(),
      "True"
    );
  }

  /// A real periodic diffusion problem keeps a real solution.
  #[test]
  fn real_periodic_diffusion_stays_real() {
    assert_eq!(
      interpret(
        "k = 2 Pi/10.; \
         s = NDSolve[{D[u[t, x], t] == D[u[t, x], x, x], \
           u[0, x] == Cos[k x], u[t, -5.] == u[t, 5.]}, \
           u, {t, 0, 1}, {x, -5., 5.}]; \
         v = u[0.5, 1.2] /. First[s]; \
         {Head[v], Abs[v - E^(-k^2 0.5) Cos[k 1.2]] < 10^-4}"
      )
      .unwrap(),
      "{Real, True}"
    );
  }
}

mod integrate_negative_scaled_power {
  use super::*;

  #[test]
  fn fractional_power_of_negative_multiple() {
    assert_eq!(
      interpret("Integrate[(-2 p)^(3/2), p]").unwrap(),
      "(4*Sqrt[2]*(-p)^(3/2)*p)/5"
    );
  }

  #[test]
  fn monomial_times_fractional_power_of_negative_multiple() {
    assert_eq!(
      interpret("Integrate[p^2 (-2 p)^(3/2), p]").unwrap(),
      "(4*Sqrt[2]*(-p)^(7/2)*p)/9"
    );
  }

  // `(-x)^r` integrates to `x (-x)^r/(r + 1)`; an odd power of x in front
  // merges into the standard form, an even one into the `x` form.
  #[test]
  fn powers_of_the_negated_variable() {
    assert_eq!(
      interpret("Integrate[(-p)^(3/2), p]").unwrap(),
      "(2*(-p)^(3/2)*p)/5"
    );
    assert_eq!(
      interpret("Integrate[p (-p)^(3/2), p]").unwrap(),
      "(2*(-p)^(7/2))/7"
    );
    assert_eq!(
      interpret("Integrate[p^4 (-p)^(3/2), p]").unwrap(),
      "(2*(-p)^(11/2)*p)/13"
    );
    assert_eq!(
      interpret("Integrate[p (-p)^n, p]").unwrap(),
      "((-p)^n*p^2)/(2 + n)"
    );
    assert_eq!(
      interpret("Integrate[p^2 (-p)^n, p]").unwrap(),
      "((-p)^(2 + n)*p)/(3 + n)"
    );
  }

  #[test]
  fn linear_factor_times_power_of_negative_multiple() {
    assert_eq!(
      interpret("Integrate[p (-3 p)^(5/2), p]").unwrap(),
      "2*Sqrt[3]*(-p)^(9/2)"
    );
  }

  #[test]
  fn ndsolve_vector_valued_unknown() {
    // Projectile with linear drag: y'' = -1 - k y', x'' = -k x'.
    assert_eq!(
      interpret(
        "sol = NDSolve[{X''[t] == {0, -1} - 1/2 X'[t], X[0] == {0, 0}, \
         X'[0] == {2, 0}}, X, {t, 0, 1}]; \
         Head[X /. First[sol]]"
      )
      .unwrap(),
      "InterpolatingFunction"
    );
    assert_eq!(
      interpret(
        "sol = NDSolve[{X''[t] == {0, -1} - 1/2 X'[t], X[0] == {0, 0}, \
         X'[0] == {2, 0}}, X, {t, 0, 1}]; \
         Round[1000 (X[1] /. First[sol])]"
      )
      .unwrap(),
      "{1574, -426}"
    );
  }

  #[test]
  fn ndsolve_vector_unknown_with_opaque_right_hand_side() {
    // The right-hand side is a user function that only accepts numeric
    // vectors, so it is evaluated per step rather than symbolically.
    assert_eq!(
      interpret(
        "F[X_List, V_List, nf_NearestFunction] := {0, 0} - V + (nf[X][[1]] - X); \
         nf = Nearest[{{0., 0.}, {5., 0.}}]; \
         sol = NDSolve[{X''[t] == F[X[t], X'[t], nf], X[0] == {1., 0.}, \
         X'[0] == {0., 0.}}, X, {t, 0, 4}]; \
         Round[100 (X[4] /. First[sol])]"
      )
      .unwrap(),
      "{-15, 0}"
    );
  }

  #[test]
  fn ndsolve_vector_unknown_event_locator() {
    // The event is expressed on a component of the vector unknown.
    assert_eq!(
      interpret(
        "sol = NDSolve[{X''[t] == {0, -1}, X[0] == {0, 1}, X'[0] == {1, 0}}, \
         X, {t, 0, 10}, Method :> {EventLocator, \"Event\" :> X[t][[2]]}]; \
         Round[1000 sol[[1, 1, 2, 1, 1, 2]]]"
      )
      .unwrap(),
      "1414"
    );
  }

  #[test]
  fn ndsolve_vector_unknown_asked_for_applied() {
    // `swan[t]` as the unknown: the rule comes back applied
    // (FlyingToTheMoon).
    assert_eq!(
      interpret(
        "M[(t_)?NumericQ] := {Cos[2 Pi t/27.3], Sin[2 Pi t/27.3]}; \
         sol = NDSolve[{swan'[t] == 0.15 (M[t] - swan[t])/Norm[M[t] - swan[t]], \
         swan[0] == {0.0167, 0}}, swan[t], {t, 0, 18.}]; \
         {Head[sol[[1, 1, 1]]], Round[1000 (swan[t] /. First[sol] /. t -> 5.)]}"
      )
      .unwrap(),
      "{swan, {486, 458}}"
    );
  }
}

mod linear_programs_in_minimize {
  use super::*;

  #[test]
  fn nminimize_integer_program_keeps_integer_values() {
    assert_eq!(
      interpret(
        "NMinimize[{x + 2 y, x + y >= 3/2, x >= 0, y >= 0, Element[x | y, Integers]}, {x, y}]"
      )
      .unwrap(),
      "{2., {x -> 2, y -> 0}}"
    );
    assert_eq!(
      interpret(
        "NMinimize[{x[1] + 2 x[2], x[1] + x[2] == 1, 0 <= x[1] <= 1, 0 <= x[2] <= 1, Element[x[1] | x[2], Integers]}, {x[1], x[2]}]"
      )
      .unwrap(),
      "{1., {x[1] -> 1, x[2] -> 0}}"
    );
  }

  #[test]
  fn continuous_linear_programs() {
    assert_eq!(
      interpret("NMinimize[{x + 2 y, x + y >= 1, x >= 0, y >= 0}, {x, y}]")
        .unwrap(),
      "{1., {x -> 1., y -> 0.}}"
    );
    assert_eq!(
      interpret(
        "NMaximize[{3 x + 2 y, x + y <= 4, x + 3 y <= 6, x >= 0, y >= 0}, {x, y}]"
      )
      .unwrap(),
      "{12., {x -> 4., y -> 0.}}"
    );
    assert_eq!(
      interpret(
        "Maximize[{3 x + 2 y, x + y <= 4, x + 3 y <= 6, x >= 0, y >= 0}, {x, y}]"
      )
      .unwrap(),
      "{12, {x -> 4, y -> 0}}"
    );
  }

  #[test]
  fn facility_location_assignment() {
    // Each point is served by an open facility; two of four corners open.
    assert_eq!(
      interpret(
        "pts = {{0., 0.}, {1., 0.}, {0., 1.}, {1., 1.}}; n = 4; var = Flatten@Join[Table[x[i, j], {i, n}, {j, n}], Table[y[j], {j, n}]]; obj = Sum[EuclideanDistance[pts[[i]], pts[[j]]] x[i, j], {i, n}, {j, n}]; First[NMinimize[{obj, Flatten@{Thread[0 <= var <= 1], Element[var, Integers], Table[x[i, j] <= y[j], {i, n}, {j, n}], Sum[y[j], {j, n}] <= 2, Table[Sum[x[i, j], {j, n}] == 1, {i, n}]}}, var]]"
      )
      .unwrap(),
      "2."
    );
  }
}

mod interpolation_with_derivatives {
  use super::*;

  #[test]
  fn first_derivatives_give_cubic_hermite_pieces() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{{0}, 1, 0}, {{1}, 3, 1}, {{2}, 2, 0}, {{3}, 5, 2}}]; {f[0.5], f'[0.5], f''[0.5], f[3], f'[3]}"
      )
      .unwrap(),
      "{1.875, 2.75, 1., 5, 2}"
    );
    // Derivative data overrides a lower InterpolationOrder.
    assert_eq!(
      interpret(
        "h = Interpolation[{{{0}, 1, 0}, {{1}, 3, 1}, {{2}, 2, 0}}, InterpolationOrder -> 1]; {h[0.5], h[1.5]}"
      )
      .unwrap(),
      "{1.875, 2.625}"
    );
  }

  #[test]
  fn exact_queries_stay_exact() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{{0}, 1, 0}, {{1}, 3, 1}, {{2}, 2, 0}}]; {f[1/2], f[1], f'[1/2]}"
      )
      .unwrap(),
      "{15/8, 3, 11/4}"
    );
  }

  #[test]
  fn higher_derivatives_and_missing_ones() {
    assert_eq!(
      interpret(
        "g = Interpolation[{{{0}, 1, 0, 2}, {{1}, 3, 1, 0}, {{2}, 2, 0, 1}}]; {g[0.5], g'[0.5], g[1.5]}"
      )
      .unwrap(),
      "{1.875, 3.25, 2.671875}"
    );
    assert_eq!(
      interpret("m = Interpolation[{{{0}, 1, 0}, {{1}, 3}, {{2}, 2, 0}}]; {m[0.5], m[1.5]}")
        .unwrap(),
      "{2., 2.6875}"
    );
  }

  #[test]
  fn higher_order_draws_in_neighbors_right_first() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{{0}, 1, 0}, {{1}, 3, 1}, {{2}, 2, 0}, {{3}, 5, 2}, {{4}, 4, -1}}, InterpolationOrder -> 5]; {f[1.5], f[0.5], f[3.5], f[2.5]}"
      )
      .unwrap(),
      "{2.6328125, 1.9296875, 5.0234375, 3.3203125}"
    );
  }

  #[test]
  fn values_only_rows_and_properties() {
    assert_eq!(
      interpret("v = Interpolation[{{{0}, 1}, {{1}, 3}, {{2}, 2}, {{3}, 5}}]; {v[0.5], v[1.5]}")
        .unwrap(),
      "{2.8125, 2.4375}"
    );
    assert_eq!(
      interpret(
        "f = Interpolation[{{{0}, 1, 0}, {{1}, 3, 1}, {{2}, 2, 0}}]; {f[\"Domain\"], f[\"InterpolationOrder\"], f[\"Grid\"], f[\"ValuesOnGrid\"]}"
      )
      .unwrap(),
      "{{{0, 2}}, {3}, {{0}, {1}, {2}}, {1, 3, 2}}"
    );
  }

  #[test]
  fn stored_kernel_form_uses_its_derivatives() {
    // An NDSolve result as wolframscript stores it: each point keeps the
    // value and two derivatives (flag 2), packed.
    let ifn = "InterpolatingFunction[{{0., 1.}}, {5, 7, 1, {3}, {4}, 0, 0, 0, 0, Automatic, {}, {}, False}, {{0., 0.5, 1.}}, {Developer`PackedArrayForm, {0, 2, 4, 6}, {1., 0., 1.25, 1., 2., 2.}}, {Automatic}]";
    // The cubic Hermite pieces of f = 1 + t^2 (f' = 2 t).
    assert_eq!(
      interpret(&format!("s = {ifn}; {{s[0.25], s'[0.75], s[1.]}}")).unwrap(),
      "{1.0625, 1.5, 2.}"
    );
  }
}

mod interpolation_n_dimensional {
  use super::*;

  #[test]
  fn three_dimensional_grid() {
    assert_eq!(
      interpret(
        "f = Interpolation[Flatten[Table[{x, y, z, x + y z}, {x, 0, 2}, {y, 0, 2}, {z, 0, 2}], 2]]; {f[0.5, 0.5, 0.5], f[1, 2, 1.5], f[1, 1, 1]}"
      )
      .unwrap(),
      "{0.75, 4., 2}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Interpolation::inhr: Requested order is too high; order has been reduced to {2, 2, 2}."
      )),
      "{msgs:?}"
    );
  }

  #[test]
  fn coordinate_value_pairs_and_partial_derivatives() {
    assert_eq!(
      interpret(
        "g = Interpolation[Flatten[Table[{{x, y, z}, x^2 y + z}, {x, 0, 3}, {y, 0, 3}, {z, 0, 3}], 2]]; Chop[{g[1.5, 2.5, 0.5], Derivative[1, 0, 0][g][1.5, 2.5, 0.5], Derivative[0, 1, 0][g][1.5, 2.5, 0.5]} - {6.125, 7.5, 2.25}, 10^-12]"
      )
      .unwrap(),
      "{0, 0, 0}"
    );
  }

  #[test]
  fn vector_values() {
    assert_eq!(
      interpret(
        "v = Interpolation[Flatten[Table[{{x, y}, {x + y, x y}}, {x, 0, 3}, {y, 0, 3}], 1]]; {v[1.5, 2.5], v[1, 2]}"
      )
      .unwrap(),
      "{{4., 3.75}, {3, 2}}"
    );
  }

  #[test]
  fn four_dimensions_and_per_axis_orders() {
    assert_eq!(
      interpret(
        "h = Interpolation[Flatten[Table[{x, y, z, w, x + y + z w}, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, {w, 0, 1}], 3]]; {h[0.5, 0.5, 0.5, 0.5], h[\"Domain\"], h[\"InterpolationOrder\"]}"
      )
      .unwrap(),
      "{1.25, {{0, 1}, {0, 1}, {0, 1}, {0, 1}}, {1, 1, 1, 1}}"
    );
    assert_eq!(
      interpret(
        "k = Interpolation[Flatten[Table[{x, y, x^3 + y}, {x, 0, 6}, {y, 0, 3}], 1], InterpolationOrder -> {4, 1}]; {k[2.5, 1.5], k[\"InterpolationOrder\"]}"
      )
      .unwrap(),
      "{17.125, {4, 1}}"
    );
  }

  #[test]
  fn grid_property_is_an_array_of_points() {
    assert_eq!(
      interpret(
        "f = Interpolation[Flatten[Table[{x, y, x + 2 y}, {x, 0, 2}, {y, 0, 1}], 1], InterpolationOrder -> 1]; {f[\"Grid\"], f[\"ValuesOnGrid\"], f[\"Coordinates\"]}"
      )
      .unwrap(),
      "{{{{0, 0}, {0, 1}}, {{1, 0}, {1, 1}}, {{2, 0}, {2, 1}}}, {{0, 2}, {1, 3}, {2, 4}}, {{0, 1, 2}, {0, 1}}}"
    );
  }

  #[test]
  fn stored_kernel_layout_in_three_dimensions() {
    assert_eq!(
      interpret(
        "k = InterpolatingFunction[{{0, 2}, {0, 1}, {0, 1}}, {5, 3, 0, {3, 2, 2}, {2, 2, 2}, 0, 0, 0, 0, Automatic, {}, {}, False}, {{0, 1, 2}, {0, 1}, {0, 1}}, {{{{0}, {0}}, {{0}, {1}}}, {{{1}, {1}}, {{1}, {2}}}, {{{2}, {2}}, {{2}, {3}}}}, {Automatic, Automatic, Automatic}]; {k[0.5, 0.5, 0.5], k[1.5, 1, 0.25], k[\"Domain\"]}"
      )
      .unwrap(),
      "{0.75, 1.75, {{0, 2}, {0, 1}, {0, 1}}}"
    );
  }
}

mod interpolation_spline_method {
  use super::*;

  #[test]
  fn spline_of_each_degree_interpolates_with_averaged_knots() {
    // Values from wolframscript; compared to 10^-12 since the last bits of a
    // banded solve can differ.
    for (k, expected) in [
      (
        1,
        "{2.4, 4.866666666666666, -0.6666666666666665, 1.8000000000000007}",
      ),
      (
        2,
        "{2.8634293193717277, 5.78564281559046, 2.9730657358929595, 1.5948429319371742}",
      ),
      (
        3,
        "{3.5748433301677576, 5.988886542506966, 4.1240520668008545, 1.5575792310717553}",
      ),
      (
        4,
        "{4.2738219041770735, 5.965172823716989, 4.075462059086599, 1.8052867078015604}",
      ),
    ] {
      assert_eq!(
        interpret(&format!(
          "d = {{{{0,1}},{{1,3}},{{2.5,2}},{{3,5}},{{4.5,4}},{{6,0}},{{7,2}}}}; f = Interpolation[d, Method -> \"Spline\", InterpolationOrder -> {k}]; Max[Abs[{{f[0.7], f[3.2], f'[3.2], f[6.9]}} - {expected}]] < 10^-12"
        ))
        .unwrap(),
        "True",
        "degree {k}"
      );
    }
  }

  #[test]
  fn spline_passes_through_the_data() {
    assert_eq!(
      interpret(
        "d = {{0, 1}, {1, 3}, {2.5, 2}, {3, 5}, {4.5, 4}, {6, 0}, {7, 2}}; f = Interpolation[d, Method -> \"Spline\"]; {Max[Abs[(f /@ d[[All, 1]]) - d[[All, 2]]]] < 10^-12, f[\"InterpolationOrder\"]}"
      )
      .unwrap(),
      "{True, {3}}"
    );
  }

  #[test]
  fn stored_kernel_spline_in_two_variables() {
    let knots = "{{0., 0., 1., 1.}, {0., 0., 1., 1.}}";
    let ifn = |controls: &str| {
      format!(
        "InterpolatingFunction[{{{{0., 1.}}, {{0., 1.}}}}, {{5, 39, 0, {{2, 2}}, {{2, 2}}, 0, 0, 0, 0, Automatic, {{}}, {{}}, False}}, {{{{0., 1.}}, {{0., 1.}}}}, {{BSplineFunction[2, {{{{0., 1.}}, {{0., 1.}}}}, {{1, 1}}, {{False, False}}, {{{controls}, {{}}}}, {knots}, {{0, 0}}, MachinePrecision, Unevaluated], {{}}}}, {{Automatic, Automatic}}]"
      )
    };
    // f(x, y) = 2 x + y as a bilinear tensor-product spline.
    for controls in [
      "{{0., 1.}, {2., 3.}}",
      "CompressedData[\"1:eJxeJyrrjbQ01Ew1KvVUag20tNRMNarrQUAN30FSw==\"]",
    ] {
      assert_eq!(
        interpret(&format!(
          "s = {}; {{s[0.25, 0.5], s[1., 1.], s[0.5, 0.]}}",
          ifn(controls)
        ))
        .unwrap(),
        "{1., 3., 1.}"
      );
    }
  }

  #[test]
  fn stored_kernel_spline() {
    let ifn = "InterpolatingFunction[{{0, 3}}, {5, 39, 0, {4}, {4}, 0, 0, 0, 0, Automatic, {}, {}, False}, {{0, 1, 2, 3}}, {BSplineFunction[1, {{0., 3.}}, {3}, {False}, {{1., 6.833333333333334, -2.333333333333333, 5.}, {}}, {{0., 0., 0., 0., 3., 3., 3., 3.}}, {0}, MachinePrecision, Unevaluated], {}}, {Automatic}]";
    assert_eq!(
      interpret(&format!(
        "s = {ifn}; Max[Abs[{{s[0.5], s[2.5], s'[1.5]}} - {{2.8124999999999996, 2.5624999999999996, -1.291666666666667}}]] < 10^-12"
      ))
      .unwrap(),
      "True"
    );
  }
}

mod ndsolve_state_events {
  use super::*;
  // A `DiracDelta[a t + b]` term is an impulse: the next-lower derivative
  // jumps by the coefficient over |a| where the root lies strictly inside
  // the domain; roots on its ends are ignored.
  #[test]
  fn dirac_delta_impulses() {
    assert_eq!(
      interpret(
        "f[eq_, r_] := NDSolve[{eq, z[r[[1]]] == 0}, z, {t, r[[1]], r[[2]]}][[1, 1, 2]][r[[2]]]; \
         Round[{f[z'[t] == DiracDelta[t - 1], {-1, 2}], f[z'[t] == DiracDelta[2 t - 2], {0, 2}], \
         f[z'[t] == DiracDelta[1 - t], {0, 2}], f[z'[t] == DiracDelta[t - 2], {0, 2}], \
         f[z'[t] == DiracDelta[t], {0, 2}], f[z'[t] == 3 DiracDelta[t - 1] Sin[t], {0, 2}], \
         f[2 z'[t] + DiracDelta[t - 1] == 0, {0, 2}]}, 10.^-6]"
      )
      .unwrap(),
      "{1., 0.5, 1., 0., 0., 2.524413, -0.5}"
    );
    // The jump reads the state just before the impulse; a second-order
    // equation jumps in its first derivative.
    assert_eq!(
      interpret(
        "{NDSolve[{z'[t] == DiracDelta[t - 1] z[t], z[0] == 1}, z, {t, 0, 2}][[1, 1, 2]][{0.5, 1.5}], \
         NDSolve[{z''[t] == DiracDelta[t - 1], z[0] == 0, z'[0] == 0}, z, {t, 0, 2}][[1, 1, 2]][{0.5, 1.5}]}"
      )
      .unwrap(),
      "{{1., 2.}, {0., 0.5}}"
    );
    // Impulses in a system at one time all read the state before it.
    // wolframscript: {225.37641106153808, 538.8304282696442}
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == -DiracDelta[t - 1] y[t] - 0.01 t (x[t] - y[t]/5), \
         y'[t] == DiracDelta[t - 1] x[t] + 0.01 t (x[t] - y[t]/5), x[0] == 325, \
         y[0] == 1}, {x, y}, {t, 0, 35}]; Round[{x[10], y[35]} /. First[s], 0.001]"
      )
      .unwrap(),
      "{225.376, 538.83}"
    );
  }

  // An event on the highest derivative reads it from an equation that
  // holds it only implicitly. wolframscript: {3.3867047933779557,
  // 9.92978013087389}.
  #[test]
  fn event_on_implicit_highest_derivative() {
    assert_eq!(
      interpret(
        "Round[Reap[NDSolve[{5 Piecewise[{{-Sin[0.5], t <= 1}}, \
         -Sin[0.5 + y[t]]] + 7 y''[t] == 0, y[0] == 0, y'[0] == 0, \
         WhenEvent[y''[t] == 0, Sow[t]]}, y, {t, 0, 10}]][[-1, 1]], 0.001]"
      )
      .unwrap(),
      "{3.387, 9.93}"
    );
  }

  #[test]
  fn stop_integration_with_side_effect() {
    // The integration ends where the condition turns true; the action's
    // assignment sees the event time.
    assert_eq!(
      interpret(
        "s = NDSolve[{x''[t] == -x[t], x[0] == 0, x'[0] == 1, \
         WhenEvent[x[t] > 0.5, tm = t; \"StopIntegration\"]}, x, {t, 0, 3}]; \
         {Chop[tm - Pi/6, 10^-6], Chop[(x[\"Domain\"] /. s[[1]]) - {{0, Pi/6}}, 10^-6]}"
      )
      .unwrap(),
      "{0, {{0, 0}}}"
    );
  }

  #[test]
  fn condition_built_with_apply_and_pure_functions() {
    assert_eq!(
      interpret(
        "NDSolve[{x''[t] == -x[t], x[0] == 0, x'[0] == 1, \
         WhenEvent[Or @@ (x[t] > # &) /@ {0.5, 2}, tm = t; \"StopIntegration\"]}, \
         x, {t, 0, 3}]; Chop[tm - Pi/6, 10^-6]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn bouncing_ball_resets_velocity() {
    // y'' = -9.81 from rest at height 1, bouncing with restitution 0.9
    // (values from wolframscript).
    assert_eq!(
      interpret(
        "s = NDSolve[{y''[t] == -9.81, y[0] == 1, y'[0] == 0, \
         WhenEvent[y[t] == 0, y'[t] -> -0.9 y'[t]]}, y, {t, 0, 2}]; \
         Chop[(y /. s[[1]])[{0.4, 0.5, 1., 1.5}] - \
         {0.2152, 0.181725, 0.710949, 0.573205}, 10^-5]"
      )
      .unwrap(),
      "{0, 0, 0, 0}"
    );
  }

  #[test]
  fn list_initial_conditions_thread() {
    assert_eq!(
      interpret(
        "s = NDSolve[{x''[t] == -x[t], y''[t] == -y[t], {x[0], y[0]} == {0, 1}, \
         {x'[0], y'[0]} == {1, 0}}, {x[t], y[t]}, {t, 0, 1}]; \
         Chop[({x[t], y[t]} /. s[[1]] /. t -> 1) - {Sin[1], Cos[1]}, 10^-6]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }

  #[test]
  fn infinite_domain_stops_at_event() {
    assert_eq!(
      interpret(
        "NDSolve[{x'[t] == 1, x[0] == 0, WhenEvent[x[t] == 5, \
         te = t; \"StopIntegration\"]}, x, {t, 0, Infinity}]; Chop[te - 5, 10^-6]"
      )
      .unwrap(),
      "0"
    );
  }
}

mod interpolating_function_threads_over_lists {
  use super::*;

  #[test]
  fn one_dimensional_function_maps_list_arguments() {
    assert_eq!(
      interpret(
        "f = Interpolation[{1, 4, 9, 16}]; {f[{1.5, 2.5}], f[{{1, 2}, {3, 4}}]}"
      )
      .unwrap(),
      "{{2.25, 6.25}, {{1, 4}, {9, 16}}}"
    );
  }
}

mod nintegrate_symbolic_limits {
  use super::*;

  #[test]
  fn symbolic_limit_stays_unevaluated() {
    assert_eq!(
      interpret("Quiet[NIntegrate[x, {x, 0, a}]]").unwrap(),
      "NIntegrate[x, {x, 0, a}]"
    );
    assert_eq!(
      interpret("Quiet[NIntegrate[x y, {x, 0, 1}, {y, 0, c}]]").unwrap(),
      "NIntegrate[x*y, {x, 0, 1}, {y, 0, c}]"
    );
  }

  #[test]
  fn limit_depending_on_outer_variable_is_valid() {
    assert_eq!(
      // (wolframscript gives 0.12499999999999996: the last digits are
      // quadrature noise.)
      interpret("Abs[NIntegrate[x y, {x, 0, 1}, {y, 0, x}] - 1/8] < 10^-12")
        .unwrap(),
      "True"
    );
  }
}

mod find_fit_variable_lists_and_damping {
  use super::*;

  #[test]
  fn variable_list_forms() {
    assert_eq!(
      interpret(
        "Chop[(a /. FindFit[{{1, 2.1}, {2, 3.9}, {3, 6.2}}, a x, {a}, {x}]) - \
         2.035714285714286, 10^-10]"
      )
      .unwrap(),
      "0"
    );
    // Rows {x, y, f} for two variables (values from wolframscript).
    assert_eq!(
      interpret(
        "Chop[({a, b} /. FindFit[{{1, 1, 3.1}, {2, 1, 5.0}, {1, 2, 4.2}, \
         {3, 3, 10.1}}, a x + b y, {a, b}, {x, y}]) - \
         {2.0275862068965513, 1.2275862068965522}, 10^-10]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }

  // A full Gauss-Newton step from a = b = 1 overshoots the exponential's
  // rate; the damped iteration reaches wolframscript's fit.
  #[test]
  fn exponential_fit_from_default_start() {
    assert_eq!(
      interpret(
        "Chop[({a, b} /. FindFit[Table[{x, 3 Exp[-0.5 x] + 0.01 Sin[7 x]}, \
         {x, 0, 5, 0.5}], a Exp[-b x], {a, b}, x]) - \
         {2.999689681865526, 0.5000572368744901}, 10^-8]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }
}

mod fit_options_and_variable_lists {
  use super::*;

  #[test]
  fn trailing_options_are_not_counted_as_arguments() {
    assert_eq!(
      interpret(
        "Chop[(Fit[{{1, 2}, {2, 3}, {3, 5}}, {1, x}, x, WorkingPrecision -> 20] \
         /. x -> 0) - 1/3, 10^-10]"
      )
      .unwrap(),
      "0"
    );
  }

  // Values from wolframscript.
  #[test]
  fn include_constant_basis_false() {
    assert_eq!(
      interpret(
        "lm = LinearModelFit[{{1, 2}, {2, 3}, {3, 5}}, x, x, \
         IncludeConstantBasis -> False]; Chop[lm[\"BestFitParameters\"] - \
         {1.6428571428571428}, 10^-10]"
      )
      .unwrap(),
      "{0}"
    );
  }

  #[test]
  fn fit_with_variable_lists() {
    assert_eq!(
      interpret(
        "Chop[{Fit[{{1, 2}, {2, 3}, {3, 5}}, {1, x}, {x}] - (1/3 + 3/2 x), \
         Fit[{{1, 1, 2}, {2, 1, 3}, {3, 2, 5}, {1, 3, 3}}, {1, x, y}, {x, y}] - \
         (0.1 + 1.2333333333333338 x + 0.5666666666666663 y)} // Expand, 10^-10]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }
}

mod ndsolve_option_lists_and_nested_equations {
  use super::*;

  // A domain with more points spans the smallest to the largest of them
  // (KuramotoModelForPhaseLockingOfCoupledOscillators).
  #[test]
  fn domain_with_more_points() {
    assert_eq!(
      interpret(
        "s = First[NDSolve[{x'[t] == -x[t], x[0] == 1}, x, {t, 1, 0, 3}]]; \
         {x[\"Domain\"] /. s, Round[10^4 x[1.5] /. s]}"
      )
      .unwrap(),
      "{{{0., 3.}}, 2231}"
    );
  }

  #[test]
  fn options_given_as_a_list() {
    assert_eq!(
      interpret(
        "Head[NDSolve[{y'[t] == 1, y[0] == 1}, y, {t, 0, 1}, {MaxSteps -> 100}]]"
      )
      .unwrap(),
      "List"
    );
    // A symbol holding the list, as `Sequence @ opts` leaves it
    // (ChaoticMotionOfADampedDrivenPendulum).
    assert_eq!(
      interpret(
        "opts = {MaxSteps -> Infinity, AccuracyGoal -> 4}; \
         Head[NDSolve[{y'[t] == 1, y[0] == 1}, y, {t, 0, 1}, Sequence @ opts]]"
      )
      .unwrap(),
      "List"
    );
  }

  #[test]
  fn pde_equations_nested_in_lists() {
    assert_eq!(
      interpret(
        "Head[NDSolve[{{D[a[x, t], t] == D[a[x, t], x, x], a[x, 0] == 1, \
         a[5, t] == 1}, {Derivative[1, 0][a][0, t] == a[0, t]}}, a, {x, 0, 5}, \
         {t, 0, 1}]]"
      )
      .unwrap(),
      "List"
    );
  }
}

mod lambert_w_solutions {
  use super::*;

  // Exact forms from wolframscript.
  #[test]
  fn product_times_exponential() {
    assert_eq!(
      interpret("Quiet[Solve[x Exp[-x] == 18/100, x]]").unwrap(),
      "{{x -> -ProductLog[-9/50]}, {x -> -ProductLog[-1, -9/50]}}"
    );
    assert_eq!(
      interpret("Quiet[Solve[x^2 Exp[x] == 1, x]]").unwrap(),
      "{{x -> 2*ProductLog[-1/2]}, {x -> 2*ProductLog[1/2]}}"
    );
    assert_eq!(
      interpret("Quiet[Solve[x Exp[2 x + 1] == 3, x]]").unwrap(),
      "{{x -> ProductLog[6/E]/2}}"
    );
  }

  #[test]
  fn exponential_against_linear() {
    assert_eq!(
      interpret("Quiet[Solve[Exp[x] == 3 x + 2, x]]").unwrap(),
      "{{x -> (-2 - 3*ProductLog[-1/3*1/E^(2/3)])/3}, \
       {x -> (-2 - 3*ProductLog[-1, -1/3*1/E^(2/3)])/3}}"
    );
    assert_eq!(
      interpret("Quiet[Solve[Exp[-x/2] == x, x]]").unwrap(),
      "{{x -> 2*ProductLog[1/2]}}"
    );
  }

  #[test]
  fn machine_input_gives_numbers() {
    assert_eq!(
      interpret(
        "Chop[(x /. Quiet[Solve[-4 x Exp[-x] == -0.72, x]]) - \
         {0.22553980315892086, 2.712767911179645}, 10^-12]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }

  #[test]
  fn product_log_branches_numerically() {
    assert_eq!(
      interpret(
        "Chop[{N[ProductLog[-1, -9/50]] + 2.712767911179645, \
         ProductLog[1, 2.] - (-0.8343103666311101 + 4.5302659985550084 I)}, 10^-12]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }
}

mod dsolve_unknown_in_denominator {
  use super::*;

  #[test]
  fn solved_for_the_derivative_first() {
    assert_eq!(
      interpret("DSolve[u'[x]/u[x] == x, u[x], x]").unwrap(),
      "{{u[x] -> E^(x^2/2)*C[1]}}"
    );
  }
}

mod ndsolve_initial_point_just_inside_domain {
  use super::*;

  #[test]
  fn short_backward_leg_reaches_the_domain_start() {
    assert_eq!(
      interpret(
        "s = NDSolve[{y'[t] == -y[t], y[1/10000] == 1.25}, y, {t, 0, 100}]; \
         {y[\"Domain\"] /. s[[1]], Chop[(y[0] /. s[[1]]) - 1.25 Exp[1/10000], 10^-8]}"
      )
      .unwrap(),
      "{{{0., 100.}}, 0}"
    );
  }
}

mod numeric_searches_with_valued_variables {
  use super::*;

  // The search variable is free during the search even when it has a value;
  // the Find* rules name it by that value (wolframscript).
  #[test]
  fn integration_and_optimization() {
    assert_eq!(
      interpret("th = 0.3; NIntegrate[th^2, {th, 0, 1}]").unwrap(),
      "0.3333333333333333"
    );
    assert_eq!(
      interpret("th = 0.3; FindMinimum[(th - 1)^2, {th, 0}]").unwrap(),
      "{0., {0.3 -> 1.}}"
    );
    assert_eq!(
      interpret("th = 0.3; FindRoot[th^2 - 2, {th, 1}]").unwrap(),
      "{0.3 -> 1.4142135623730951}"
    );
  }
}

mod ndsolve_initial_conditions_referring_to_others {
  use super::*;

  // Value from wolframscript.
  #[test]
  fn condition_uses_another_initial_value() {
    assert_eq!(
      interpret(
        "s = NDSolve[{PB'[t] == -2 PB[t] + PD[t], PD'[t] == PB[t] - 2 PD[t], \
         PB[0] == 0.5, PD[0] == 1 - PB[0]}, {PB, PD}, {t, 0, 10}]; \
         Chop[({PB[1], PD[1]} /. s[[1]]) - {0.18393972058572117, \
         0.18393972058572117}, 10^-6]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }
}

mod when_event_on_highest_derivative {
  use super::*;

  #[test]
  fn derivative_condition_reads_the_equation() {
    assert_eq!(
      interpret(
        "Chop[First[Reap[NDSolve[{x'[t] == Cos[t], x[0] == 0, \
         WhenEvent[x'[t] == 0, Sow[t]]}, x, {t, 0, 10}]][[2]]] - \
         {Pi/2, 3 Pi/2, 5 Pi/2}, 10^-8]"
      )
      .unwrap(),
      "{0, 0, 0}"
    );
  }
}

mod pde_time_grid_ends_on_the_domain {
  use super::*;

  #[test]
  fn last_time_row_is_the_domain_end() {
    assert_eq!(
      interpret(
        "s = NDSolve[{D[u[x, t], t] == D[u[x, t], x, x], u[x, 0] == 0, \
         u[0, t] == Sin[t], u[1, t] == 0}, u, {x, 0, 1}, {t, 0, 60}]; \
         Last[Last[u[\"Coordinates\"] /. s[[1]]]]"
      )
      .unwrap(),
      "60."
    );
  }
}

mod find_fit_numeric_only_model {
  use super::*;

  #[test]
  fn a_model_defined_for_numbers_only_is_differenced_numerically() {
    // EstimatingKineticParametersFromABatchReactorExperiment fits a
    // ParametricNDSolve function: D cannot differentiate it symbolically,
    // and substituting values into the unevaluated D made D::ivar.
    assert_eq!(
      interpret(
        "data = Table[{t, Exp[-1.3 t^1.2]}, {t, 0, 3, 0.25}]; \
         f[a_?NumericQ, b_?NumericQ][t_?NumericQ] := Exp[-a t^b]; \
         {a, b} /. FindFit[data, f[a, b][t], {{a, 1.0, 2.0}, {b, 1.5, 2.0}}, t] \
         // Chop[# - {1.3, 1.2}, 10^-6] &"
      )
      .unwrap(),
      "{0, 0}"
    );
    assert_eq!(woxi::get_captured_messages_raw(), Vec::<String>::new());
  }
}

mod ndsolve_constant_mass_matrix {
  use super::*;

  #[test]
  fn coupled_derivatives_with_a_constant_mass_matrix() {
    // The mass matrix is factored once and reused at every stage.
    assert_eq!(
      interpret(
        "n = 40; eqs = Table[2 u[i]'[t] + u[Mod[i, n] + 1]'[t] == -u[i][t] + Sin[t], {i, n}]; \
         ics = Table[u[i][0] == 0, {i, n}]; \
         s = NDSolve[Join[eqs, ics], Table[u[i], {i, n}], {t, 0, 5}]; \
         Abs[(u[1][5] /. First[s]) + 0.124328389] < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }
}

mod interpolation_symbolic_values {
  use super::*;

  #[test]
  fn values_need_not_be_numbers() {
    // Interpolation is linear in the values: each value times the
    // interpolant of its unit data (wolframscript writes the same
    // polynomial in Newton form).
    assert_eq!(
      interpret(
        "Interpolation[{{1, a}, {2, b}, {3, c}, {5, d}}, \
         InterpolationOrder -> 1][2.5]"
      )
      .unwrap(),
      "0.5*(b - c) + c"
    );
    assert_eq!(
      interpret(
        "Interpolation[{{1, a}, {2, b}, {3, c}, {5, d}}, \
         InterpolationOrder -> 1][5/2]"
      )
      .unwrap(),
      "(b - c)/2 + c"
    );
    assert_eq!(
      interpret(
        "Interpolation[{a, b, c, d}][2.5] /. {a -> 1, b -> 2, c -> 3, d -> 5}"
      )
      .unwrap(),
      "2.4375"
    );
    assert_eq!(
      interpret(
        "f = Interpolation[{{-0.8, PlusMinus[0.5, 0.05]}, \
         {-0.5, PlusMinus[-0.5, 0.05]}, {0.25, PlusMinus[-0.25, 0.05]}, \
         {0.75, PlusMinus[0.75, 0.05]}}]; \
         {Head[f], Round[f[0.1] /. PlusMinus[v_, _] :> v, 10^-9]}"
      )
      .unwrap(),
      "{InterpolatingFunction, -250737327/500000000}"
    );
  }
}

mod interpolation_domain_slack {
  use super::*;

  #[test]
  fn a_query_a_hair_past_the_end_is_silent() {
    let r = interpret_with_stdout(
      "f = Interpolation[{{0., 0.}, {1., 1.}}, InterpolationOrder -> 1]; f[1.000001]",
    )
    .unwrap();
    assert_eq!(r.result, "1.000001");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
    let r = interpret_with_stdout(
      "f = Interpolation[{{0., 0.}, {1., 1.}}, InterpolationOrder -> 1]; f[1.00002]",
    )
    .unwrap();
    assert_eq!(r.warnings.len(), 1, "{:?}", r.warnings);
  }
}

mod event_locator_start_on_the_surface {
  use super::*;

  #[test]
  fn an_event_that_starts_at_zero_does_not_fire_at_once() {
    assert_eq!(
      interpret(
        "x[\"Domain\"] /. First[NDSolve[{x'[t] == 1., x[1] == 0., y'[t] == 1., \
         y[1] == -1.*^-9}, {x, y}, {t, 1, 5}, \
         Method -> {\"EventLocator\", \"Event\" :> y[t] - 0.5 x[t]}]]"
      )
      .unwrap(),
      "{{1., 5.}}"
    );
    assert_eq!(
      interpret(
        "x[\"Domain\"] /. First[NDSolve[{x'[t] == 1., x[1] == 0., y'[t] == 1., \
         y[1] == -1.*^-4}, {x, y}, {t, 1, 5}, \
         Method -> {\"EventLocator\", \"Event\" :> y[t] - 0.5 x[t]}]]"
      )
      .unwrap(),
      "{{1., 1.0002}}"
    );
  }
}

mod inverse_function_of_a_definition {
  use super::*;

  #[test]
  fn a_single_rule_definition_inverts() {
    assert_eq!(
      interpret("g[x_] := 3 x + 1; InverseFunction[g]").unwrap(),
      "(-1 + #1)/3 & "
    );
    assert_eq!(
      interpret("f[r_] := 3/8 - r/2; Simplify[f[InverseFunction[f][r]]]")
        .unwrap(),
      "r"
    );
    // A value for one argument does not hide the general rule.
    assert_eq!(
      interpret("h[0] = 1; h[x_] := 2 x; InverseFunction[h]").unwrap(),
      "#1/2 & "
    );
    // A rule for a restricted pattern is passed over too.
    assert_eq!(
      interpret("k[x_Integer] := 2 x; k[x_] := 3 x; InverseFunction[k]")
        .unwrap(),
      "#1/3 & "
    );
  }
}

mod recurrence_table_scaled_leading_term {
  use super::*;

  #[test]
  fn the_equation_is_solved_for_its_leading_term() {
    assert_eq!(
      interpret(
        "RecurrenceTable[{3 a[k] == a[k - 1] + 1, a[0] == 1}, a, {k, 0, 4}]"
      )
      .unwrap(),
      "{1, 2/3, 5/9, 14/27, 41/81}"
    );
    assert_eq!(
      interpret(
        "RecurrenceTable[{2 y[n + 1] == y[n - 1] + 3 y[n], y[1] == 1, y[2] == 2}, y, {n, 1, 5}]"
      )
      .unwrap(),
      "{1, 2, 7/2, 25/4, 89/8}"
    );
  }
}

mod ndsolve_for_a_function_named_null {
  use super::*;

  #[test]
  fn applied_null_stays_symbolic_in_an_equation() {
    assert_eq!(interpret("Null[0] == 1").unwrap(), "Null[0] == 1");
    assert_eq!(interpret("True[0] == 1").unwrap(), "True[0] == 1");
  }

  #[test]
  fn initial_condition_on_null_function_is_kept() {
    assert_eq!(
      interpret(
        "f = NDSolveValue[{Null''[t] + Null[t] == 0, Null[0] == 1, \
         Null'[0] == 0}, Null, {t, 0, 2}]; Head[f]"
      )
      .unwrap(),
      "InterpolatingFunction"
    );
  }
}

mod ndsolve_derivative_unknowns_of_indexed_functions {
  use super::*;

  #[test]
  fn derivatives_of_indexed_functions_as_unknowns() {
    assert_eq!(
      interpret(
        "s = NDSolve[{a[1]'[t] == 1 + 0.5 Sin[a[2][t] - a[1][t]], \
         a[2]'[t] == 2 - 0.5 Sin[a[2][t] - a[1][t]], a[1][0] == 0, \
         a[2][0] == 0}, {a[1]'[t], a[2]'[t]}, {t, 0, 2}]; \
         Length[s[[1]]]"
      )
      .unwrap(),
      "2"
    );
  }

  #[test]
  fn derivative_values_follow_the_equations() {
    assert_eq!(
      interpret(
        "s = NDSolve[{a[1]'[t] == 3, a[2]'[t] == 2 t, a[1][0] == 0, \
         a[2][0] == 0}, {a[1]'[t], a[2]'[t]}, {t, 0, 2}]; \
         Chop[({a[1]'[t], a[2]'[t]} /. s[[1]] /. t -> 1.5) - {3., 3.}, 10^-4]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }
}

mod asymptotic_special_series {
  use super::*;

  #[test]
  fn stirling_and_relatives_at_infinity() {
    assert_eq!(
      interpret("ToString[Series[Gamma[x], {x, Infinity, 4}], InputForm]")
        .unwrap(),
      "E^SeriesData[x, Infinity, {-1 + Log[x]}, -1, 5, 1]*SeriesData[x, Infinity, \
       {Sqrt[2*Pi], 0, Sqrt[Pi/2]/6, 0, Sqrt[Pi/2]/144, 0, (-139*Sqrt[Pi/2])/25920}, 1, 9, 2]"
    );
    assert_eq!(
      interpret("ToString[Series[Erfc[x], {x, Infinity, 6}], InputForm]")
        .unwrap(),
      "SeriesData[x, Infinity, {1/Sqrt[Pi], 0, -1/2*1/Sqrt[Pi], 0, 3/(4*Sqrt[Pi])}, 1, 7, 1]/E^x^2"
    );
    assert_eq!(
      interpret(
        "ToString[Series[PolyGamma[0, x], {x, Infinity, 5}], InputForm]"
      )
      .unwrap(),
      "SeriesData[x, Infinity, {Log[x], -1/2, -1/12, 0, 1/120}, 0, 6, 1]"
    );
    assert_eq!(
      interpret("ToString[Series[LogGamma[x], {x, Infinity, 3}], InputForm]")
        .unwrap(),
      "SeriesData[x, Infinity, {-1 + Log[x], (Log[2*Pi] - Log[x])/2, 1/12, 0, -1/360}, -1, 4, 1]"
    );
  }

  #[test]
  fn normal_handles_half_powers_and_nested_series() {
    assert_eq!(
      interpret("Normal[Series[Gamma[x], {x, Infinity, 2}]]").unwrap(),
      "E^(x*(-1 + Log[x]))*(Sqrt[Pi/2]/(6*x^(3/2)) + Sqrt[2*Pi]/Sqrt[x])"
    );
    assert_eq!(
      interpret("Normal[SeriesData[x, 0, {a, b, c}, 1, 5, 2]]").unwrap(),
      "a*Sqrt[x] + b*x + c*x^(3/2)"
    );
  }
}

mod ndsolve_starting_step_size {
  use super::*;

  #[test]
  fn a_requested_step_size_refines_the_grid() {
    // NeuronalBursting: {t, 0, 1000} with the default 1000 steps (h = 1)
    // diverges; StartingStepSize -> 0.1 keeps the bursting model stable.
    assert_eq!(
      interpret(
        "i = 0.5; tauC = 116.; soln = NDSolve[{v'[t] == -(17.81 + 47.58*v[t] + 33.8*v[t]^2)*(v[t] - 0.48) \
         - 26*r[t]*(v[t] + 0.95) - 1.93*x[t]*(1 - 0.5*c[t])*(v[t] - 1.4) - 3.25*c[t]*(v[t] + 0.95) + i, \
         r'[t] == 1/5.6*(-r[t] + 1.29*v[t] + 0.79 + 3.3*(v[t] + 0.38)^2), \
         x'[t] == 1/30*(-x[t] + 7.33*(v[t] + 0.86)*(v[t] + 0.84)), c'[t] == 1/tauC*(-c[t] + 3*x[t]), \
         v[0] == 0, r[0] == 0, x[0] == 0, c[0] == 1.5}, {v, r, x, c}, {t, 0, 1000}, \
         MaxSteps -> Infinity, StartingStepSize -> 0.1, \
         Method -> {\"FixedStep\", Method -> {\"ExplicitRungeKutta\", \"DifferenceOrder\" -> 4}}]; \
         Round[1000 (v[{100, 500, 1000}] /. soln[[1]])]"
      )
      .unwrap(),
      "{-733, -739, -742}"
    );
  }
}

mod integrate_product_with_sum_factor {
  use super::*;

  #[test]
  fn distributes_trig_over_sum() {
    assert_eq!(
      interpret("Integrate[Sin[x] (Cos[x] + Sin[x]), x]").unwrap(),
      "x/2 - Cos[x]^2/2 - Sin[2*x]/4"
    );
  }

  #[test]
  fn distributes_exp_over_sum() {
    assert_eq!(
      interpret("D[Integrate[E^x (Cos[2 x] + Sin[2 x]), x], x] - E^x (Cos[2 x] + Sin[2 x]) // Simplify")
        .unwrap(),
      "0"
    );
  }
}

mod dsolve_sinusoidal_forcing_sum {
  use super::*;

  #[test]
  fn first_order_part_missing() {
    assert_eq!(
      interpret("DSolve[y''[x] + y'[x] == Cos[x] + Sin[x], y[x], x]").unwrap(),
      "{{y[x] -> -(C[1]/E^x) + C[2] - Cos[x]}}"
    );
  }

  #[test]
  fn resonant_sum() {
    assert_eq!(
      interpret("DSolve[y''[x] + y[x] == Cos[x] + Sin[x], y[x], x]").unwrap(),
      "{{y[x] -> C[1]*Cos[x] + C[2]*Sin[x] + (-2*x*Cos[x] + 2*Cos[x]^3 + 2*x*Sin[x] - 2*Cos[x]^2*Sin[x] + Cos[x]*Sin[2*x] + Sin[x]*Sin[2*x])/4}}"
    );
  }

  #[test]
  fn nonresonant_sum() {
    assert_eq!(
      interpret("DSolve[y''[x] + y[x] == 3 Sin[2 x] + Cos[2 x], y[x], x]")
        .unwrap(),
      "{{y[x] -> C[1]*Cos[x] + C[2]*Sin[x] + (-3*Cos[x]^2 + Cos[x]*Cos[3*x] - 18*Cos[x]*Sin[x] - 3*Cos[3*x]*Sin[x] + 3*Sin[x]^2 + 3*Cos[x]*Sin[3*x] + Sin[x]*Sin[3*x])/6}}"
    );
  }
}

mod ndsolve_vector_unknown_with_matrix_product {
  use super::*;

  /// `y'[t] == A . y[t]` for a many-component `y` evaluates the product
  /// once rather than once per component, so a 40-component system
  /// finishes instantly.
  #[test]
  fn matrix_times_vector_right_hand_side() {
    assert_eq!(
      interpret(
        "n = 40; A = SparseArray[{{1, 2} -> 1}, {n, n}]; \
         sol = NDSolve[{y'[t] == A . y[t], y[0] == Table[1, {n}]}, y, {t, 0, 1}, \
         StartingStepSize -> 0.1, MaxStepSize -> 0.1, \
         Method -> {\"FixedStep\", Method -> \"ExplicitEuler\"}]; \
         Round[10^6 (y[1] /. First[sol])[[{1, 40}]]]"
      )
      .unwrap(),
      "{2000000, 1000000}"
    );
  }
}

mod integrate_interpolating_function {
  use super::*;

  // Exact data between exact limits integrates exactly, piece by piece.
  #[test]
  fn definite_integral_of_exact_data_is_exact() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 0}, {1, 2}, {2, 2}}, InterpolationOrder -> 1]; \
         Integrate[f[x], {x, 0, 2}]"
      )
      .unwrap(),
      "3"
    );
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 0}, {1, 2}, {2, 2}, {3, 5}}]; Integrate[f[x], {x, 0, 3}]"
      )
      .unwrap(),
      "51/8"
    );
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 0}, {1, 2}, {2, 2}, {3, 5}}]; Integrate[f[x], {x, 3, 0}]"
      )
      .unwrap(),
      "-51/8"
    );
  }

  #[test]
  fn definite_integral_is_numeric_for_inexact_input() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 0}, {1, 2}, {2, 2}}, InterpolationOrder -> 1]; \
         Integrate[f[x], {x, 0, 0.5}]"
      )
      .unwrap(),
      "0.25"
    );
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 0.}, {1, 2}, {2, 2}}, InterpolationOrder -> 1]; \
         Integrate[f[x], {x, 0, 2}]"
      )
      .unwrap(),
      "3."
    );
  }

  #[test]
  fn sum_of_piecewise_integrals_is_exact() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 0}, {1, 2}, {2, 2}}, InterpolationOrder -> 1]; \
         Integrate[f[x], {x, 0, 1}] + Integrate[f[x], {x, 1, 2}]"
      )
      .unwrap(),
      "3"
    );
  }

  #[test]
  fn dsolve_second_order_without_unknown_reduces_order() {
    assert_eq!(
      interpret("DSolve[y''[x] == -y'[x]/x, y[x], x]").unwrap(),
      "{{y[x] -> C[2] + C[1]*Log[x]}}"
    );
    assert_eq!(
      interpret("DSolve[y''[x] == x, y[x], x]").unwrap(),
      "{{y[x] -> x^3/6 + C[1] + x*C[2]}}"
    );
    assert!(
      interpret(
        "u /. First[DSolve[{u[1] == 1, u[2] == 2, -3 u'[x]/u''[x] == x}, u, x]]"
      )
      .unwrap()
      .contains("Function")
    );
    assert_eq!(
      interpret(
        "f = u /. First@First@FullSimplify[DSolve[{u[1] == 1, u[2] == 2, -2 u'[x]/u''[x] == x}, u, x]]; f[x]"
      )
      .unwrap(),
      "(-2 + 3*x)/x"
    );
  }
}

mod nintegrate_limits_numeric_after_n {
  use super::*;

  #[test]
  fn limit_that_is_numeric_only_after_n() {
    assert_eq!(
      interpret("NIntegrate[x^2, {x, 0, Re[EllipticTheta[4, I/4*Pi, E^(-5*Pi/2)]]}] == NIntegrate[x^2, {x, 0, N[Re[EllipticTheta[4, I/4*Pi, E^(-5*Pi/2)]]]}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn nested_limit_that_is_numeric_only_after_n() {
    assert_eq!(
      interpret("Abs[NIntegrate[x*y, {x, 0, Re[EllipticTheta[4, I/4*Pi, E^(-5*Pi/2)]]}, {y, 0, 1}] - N[Re[EllipticTheta[4, I/4*Pi, E^(-5*Pi/2)]]^2/4]] < 10^-6").unwrap(),
      "True"
    );
  }
}

mod ndsolve_stiff_system {
  use super::*;

  // Regression: a radical intermediate consumed at a rate ~10^7 times its
  // formation made every bisection of the fixed RK4 step equally unstable.
  // The refinement gave up as if the right-hand side jumped and kept the
  // diverged step, so the solution grew to ~10^8 instead of the slow
  // manifold y ≈ 10^-10 x (x + y + z). The leg now goes to the stiff method.
  #[test]
  fn stalled_unstable_refinement_goes_to_the_stiff_method() {
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == -10^3 x[t] y[t]/(x[t] + y[t] + z[t]), \
         y'[t] == 10^-3 x[t] - 10^7 y[t]/(x[t] + y[t] + z[t]), \
         z'[t] == 10^7 y[t]/(x[t] + y[t] + z[t]), \
         x[0] == 1, y[0] == 0, z[0] == 0}, {x, y, z}, {t, 0, 100}]; \
         Round[{10^5 x[100], 10^12 y[100], 10^5 z[100]} /. First[s]]"
      )
      .unwrap(),
      "{99999, 110, 10000}"
    );
  }

  // A right-hand side with I in it but real values compiles with complex
  // arithmetic, its tangents and reciprocal functions included, instead of
  // being split into real and imaginary parts symbolically.
  #[test]
  fn complex_written_real_right_hand_side_compiles() {
    assert_eq!(
      interpret(
        "Round[10^6 (x[1.] /. First[NDSolve[{x'[t] == \
         (Exp[I 0.5] Tanh[x[t]] + Exp[-I 0.5] Tanh[x[t]])/2 + \
         Sech[x[t]] Exp[I 0.3] - Sech[x[t]] Exp[I 0.3] + \
         Cot[1 + x[t]^2] Sec[x[t]] (1 + 0 I), x[0] == 0.5}, x, {t, 0, 1}]])]"
      )
      .unwrap(),
      "941078"
    );
  }

  // A ParametricNDSolveValue function evaluated at alternating parameter
  // values (a fit's finite differences) answers from its recent solves.
  #[test]
  fn parametric_solution_at_alternating_parameters() {
    assert_eq!(
      interpret(
        "pf = ParametricNDSolveValue[{y'[t] == -a y[t], y[0] == 1}, y, \
         {t, 0, 1}, {a}]; \
         Round[10^6 Table[pf[k][1.], {k, {1., 2., 1., 2.}}]]"
      )
      .unwrap(),
      "{367879, 135335, 367879, 135335}"
    );
  }

  // A right-hand side that runs the interpreter at every evaluation is
  // integrated with adaptive steps, each piece ending where a state event
  // fires: the event stops the leg before the singularity at t = 1/2, in a
  // few hundred evaluations instead of the fixed grid's thousands
  // (wolframscript: 180).
  #[test]
  fn interpreted_right_hand_side_steps_adaptively_to_an_event() {
    clear_state();
    assert_eq!(
      interpret(
        "cnt = 0; g[y_?NumericQ] := (cnt++; 1/(1 - y)); \
         s = NDSolve[{y'[t] == g[y[t]], y[0] == 0, \
         WhenEvent[y[t] > 0.9, \"StopIntegration\"]}, y, {t, 0, 1}]; \
         {cnt < 1000, Round[10^5 (y[\"Domain\"] /. First[s])], \
          Round[10^5 (y[0.3] /. First[s])]}"
      )
      .unwrap(),
      "{True, {{0, 49500}}, 36754}"
    );
  }

  // An algebraic equation among differentiated unknowns (y == x^2 next to
  // 2 x' + y' == -x) is differentiated into y' == 2 x x' (index
  // reduction), and an initial value for an algebraic unknown is accepted.
  // wolframscript: {0.7662486027219241, 0.5871369211279744} and
  // {2.7182820111027923, 5.436564022205585}.
  #[test]
  fn dae_index_reduction_and_algebraic_initial_values() {
    assert_eq!(
      interpret(
        "s = NDSolve[{2 x'[t] + y'[t] == -x[t], y[t] == x[t]^2, x[0] == 1, \
         y[0] == 1}, {x, y}, {t, 0, 1}]; \
         Max[Abs[({x[1], y[1]} /. s[[1]]) - \
         {0.7662486027219241, 0.5871369211279744}]] < 10^-6"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == -x[t] + z[t], z[t] == 2 x[t], x[0] == 1, \
         z[0] == 2}, {x, z}, {t, 0, 1}]; \
         Max[Abs[({x[1], z[1]} /. s[[1]]) - \
         {2.7182820111027923, 5.436564022205585}]] < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  // A constraint among differentiated unknowns with no closed form
  // (`Exp[y] == 1 + x`, a bubble point fixing a stage temperature) keeps
  // holding exactly: `y` is solved from it at every step while its
  // differentiated form determines `y'` (dummy derivatives), and the
  // index-2 system is integrated without `NDSolve::pdord`.
  // wolframscript: {0.5306020766072884, 0.4256611578353689,
  // 0.2961549648061113, 0.2594021623916216}.
  #[test]
  fn dae_index_reduction_keeps_transcendental_constraint() {
    clear_state();
    let result = interpret_with_stdout(
      "s = NDSolve[{Exp[y[t]] == 1 + x[t], x'[t] + y'[t] == -x[t], \
       x[0] == 1, y[0] == Log[2.]}, {x, y}, {t, 0, 2}]; \
       v = {x[1], y[1], x[2], y[2]} /. First[s]; \
       {Max[Abs[v - {0.5306020766072884, 0.4256611578353689, \
       0.2961549648061113, 0.2594021623916216}]] < 10^-6, \
       Abs[Exp[v[[4]]] - 1 - v[[3]]] < 10^-12}",
    )
    .unwrap();
    assert_eq!(result.result, "{True, True}");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
  }

  // A constraint whose unknowns are all differentiated only once another
  // unknown is eliminated (`Exp[T/10] == 1 + y` with `y == 2 x`) is reduced
  // too. wolframscript: {0.88180299538977, 10.165363463582576,
  // 1.7636059907795427, 0.7020522826271448, 8.771775120889345}.
  #[test]
  fn dae_index_reduction_after_elimination() {
    assert_eq!(
      interpret(
        "s = NDSolve[{y[t] == 2 x[t], Exp[T[t]/10] == 1 + y[t], \
         T'[t] + x'[t] == -x[t], x[0] == 1, T[0] == 10 Log[3.], \
         y[0] == 2}, {x, T, y}, {t, 0, 3}]; \
         Max[Abs[({x[1], T[1], y[1], x[3], T[3]} /. First[s]) - \
         {0.88180299538977, 10.165363463582576, 1.7636059907795427, \
         0.7020522826271448, 8.771775120889345}]] < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  // Constraints that share no unknown are solved block by block, each again
  // only when what it reads changes. wolframscript: {0.2446458436321119,
  // 0.06455312193062662, 0.5358114796118462, 1.2252339740267393}.
  #[test]
  fn dae_with_independent_newton_blocks() {
    assert_eq!(
      interpret(
        "s = NDSolve[{x1'[t] == -x1[t] + 0.1 z2[t], \
         x2'[t] == -2 x2[t] + 0.1 z1[t], z1[t] + Exp[z1[t]] == 2 + x1[t], \
         z2[t]^3 + z2[t] == 3 + x2[t], x1[0] == 1, x2[0] == 2}, \
         {x1, x2, z1, z2}, {t, 0, 2}]; \
         Max[Abs[({x1[2], x2[2], z1[2], z2[2]} /. First[s]) - \
         {0.2446458436321119, 0.06455312193062662, 0.5358114796118462, \
         1.2252339740267393}]] < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  // An algebraic unknown that multiplies a derivative (`y[t] q'[t]`) makes
  // the residuals non-affine in the unknowns solved for at each step, and
  // at `q' == 0` the linear system for them is singular. Exact solution:
  // y = 1 + 2 t/3, q = y^(-3/2).
  #[test]
  fn dae_with_algebraic_unknown_times_derivative() {
    assert_eq!(
      interpret(
        "s = NDSolve[{y[t] q'[t] + q[t] == 0, \
         y[t] (q'[t] + 3 q[t]) == 2 (1 + t) q[t], q[0] == 1}, \
         {q, y}, {t, 0, 3}]; \
         Max[Abs[({q[3], y[3], q[3/2], y[3/2]} /. First[s]) - \
         {3^(-3/2), 3, 2^(-3/2), 2}]] < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  // A cross-flow permeation balance: the permeate fraction `y` solves a
  // quadratic with a second root above 1, and the Newton solve follows the
  // branch the given `y[0]` starts on. Reference values from an independent
  // RK4 integration of the reduced ODE.
  #[test]
  fn dae_nonaffine_follows_initial_branch() {
    assert_eq!(
      interpret(
        "s = NDSolve[{y[a] q'[a] == D[q[a] x[a], a], \
         -y[a] q'[a] == 5 x[a] - y[a], \
         -(1 - y[a]) q'[a] == (5 (1 - x[a]) - (1 - y[a]))/4, \
         x[0] == 0.3, y[0] == 0.5535, q[0] == 10}, {x, y, q}, {a, 0, 1}]; \
         Max[Abs[({x[0], y[0], x[1], y[1], q[1]} /. First[s]) - \
         {0.3, 0.5535366874428483, 0.2556102083813546, \
         0.49380165410556864, 8.350938930071806}]] < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  // Fewer nonlinear constraints than unknowns they mention: each is paired
  // with an unknown it holds nonlinearly (the bubble point with the still
  // temperature `T`), and the energy balance, affine in `V` and `D1` once
  // `T` is known, is left to the linear solve — whatever order the
  // equations come in. wolframscript: {0.7446580168539092,
  // 1.8162800187354102, 5.565585575677391, 1.6260953211815086,
  // 0.3751475793460154}.
  #[test]
  fn dae_pairs_each_constraint_with_a_nonlinear_unknown() {
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == 1 - V[t] x[t] - D1[t]/10, \
         y'[t] + V[t] == 2 + D1[t], x'[t] + y'[t] == V[t] - 3 D1[t], \
         V[t] T[t]^2 + D1[t] == 50 + x[t], Exp[T[t]/10] == 1 + x[t], \
         x[0] == 1, y[0] == 0}, {x, y, T, V, D1}, {t, 0, 2}]; \
         Max[Abs[({x[2], y[2], T[2], V[2], D1[2]} /. First[s]) - \
         {0.7446580168539092, 1.8162800187354102, 5.565585575677391, \
         1.6260953211815086, 0.3751475793460154}]] < 10^-5"
      )
      .unwrap(),
      "True"
    );
  }

  // AccuracyGoal and PrecisionGoal set the adaptive steps' tolerances:
  // tighter goals take more steps, looser ones stay within theirs
  // (NonadiabaticTubularReactorWithNegligibleMassDispersion asks for
  // AccuracyGoal -> 3 on a stiff collocation system).
  #[test]
  fn accuracy_and_precision_goals_set_the_step_tolerances() {
    assert_eq!(
      interpret(
        "e = {x1'[t] == -x1[t] + 0.1 z2[t], \
         x2'[t] == -2 x2[t] + 0.1 z1[t], z1[t] + Exp[z1[t]] == 2 + x1[t], \
         z2[t]^3 + z2[t] == 3 + x2[t], x1[0] == 1, x2[0] == 2}; \
         s1 = NDSolve[e, {x1, x2, z1, z2}, {t, 0, 2}, AccuracyGoal -> 12, \
         PrecisionGoal -> 12]; \
         s2 = NDSolve[e, {x1, x2, z1, z2}, {t, 0, 2}, AccuracyGoal -> 3, \
         PrecisionGoal -> 3]; \
         {Length[(x1 /. s2[[1]])[[2]]] < Length[(x1 /. s1[[1]])[[2]]] / 2, \
         Abs[(x1[2] /. s2[[1]]) - 0.2446458436321119] < 10^-3, \
         Abs[(x1[2] /. s1[[1]]) - 0.2446458436321119] < 10^-7}"
      )
      .unwrap(),
      "{True, True, True}"
    );
  }

  // A linear constraint is solved for the unknown no nonlinear constraint
  // holds (`w`, not `u` under `(1 - u)^1.5`), and Newton iteration for an
  // unknown with no initial value tries more starts than 1, where that
  // power has no derivative. wolframscript: {0.4899212327677134,
  // 0.34055710629697045, 0.4865156617047437}.
  #[test]
  fn dae_keeps_a_nonlinearly_held_unknown_for_newton() {
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == -x[t] + w[t], u[t] + 100 (w[t] - x[t]) == 0, \
         (1 - u[t])^1.5 == w[t] + x[t]/10, x[0] == 0.5}, {x, u, w}, \
         {t, 0, 3}]; Max[Abs[({x[3], u[3], w[3]} /. First[s]) - \
         {0.4899212327677134, 0.34055710629697045, 0.4865156617047437}]] \
         < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  // A stiff solution is accurate between the accepted points too: on the
  // slow manifold the error estimate would let the step grow to 0.16, over
  // which the values in between were off by 1e-4 (y'[t] == -10^5 (y[t] -
  // Cos[t]) settles to Cos[t] + Sin[t]/10^5).
  #[test]
  fn stiff_solution_between_steps() {
    assert_eq!(
      interpret(
        "s = NDSolve[{y'[t] == -100000 (y[t] - Cos[t]), y[0] == 1}, y, \
         {t, 0, 3}]; f = y /. First[s]; \
         Max[Table[Abs[f[t] - Cos[t] - Sin[t]/100000], {t, 0.5, 3, 0.01}]] \
         < 10^-5"
      )
      .unwrap(),
      "True"
    );
  }

  // A flow written with another tank's accumulation (`L == 1 + N2'`) is not
  // substituted into the weir relation that holds it under a power: it
  // stays an algebraic unknown solved from that relation.
  // wolframscript: {1.5851612136698356, 2.414838786330165,
  // 1.9957684644319393}.
  #[test]
  fn dae_keeps_a_flow_with_a_derivative_out_of_a_power() {
    assert_eq!(
      interpret(
        "s = NDSolve[{N1'[t] == 2 - L[t], L[t] == 1 + N2'[t], \
         N1[t] == L[t]^(2/3), N1[0] == 1, N2[0] == 0}, {N1, N2, L}, \
         {t, 0, 3}]; Max[Abs[({N1[3], N2[3], L[3]} /. First[s]) - \
         {1.5851612136698356, 2.414838786330165, 1.9957684644319393}]] \
         < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  // A DAE with a Newton-solved constraint goes to the stiff method, which
  // crosses a steady stretch in a few long steps; where a step change in
  // the input then shortens them abruptly, the long steps are filled in
  // from the method's continuous extension so that the interpolating
  // function does not swing away from the data next to the change.
  #[test]
  fn stiff_dae_solution_is_accurate_between_long_steps() {
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == -x[t] + If[t < 5, 0, 1] + 0 z[t], \
         z[t] + Exp[z[t]] == x[t] + 1, x[0] == 1, z[0] == 0.5}, {x, z}, \
         {t, 0, 10}]; xs = x /. First[s]; \
         ex[t_] := If[t < 5, Exp[-t], 1 + (Exp[-5] - 1) Exp[-(t - 5)]]; \
         Max[Table[Abs[xs[t] - ex[t]], {t, 0, 10, 0.01}]] < 10^-5"
      )
      .unwrap(),
      "True"
    );
  }

  // NDSolve::ndsz names the independent variable where stepping stalled.
  #[test]
  fn ndsz_names_the_independent_variable() {
    clear_state();
    interpret("NDSolve[{y'[t] == y[t]^2, y[0] == 1}, y, {t, 0, 2}]").unwrap();
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs
        .iter()
        .any(|m| m.starts_with("NDSolve::ndsz: At t == ")),
      "{msgs:?}"
    );
  }

  // Without a WhenEvent nothing needs the highest derivative of an implicit
  // equation solved for: solving this geodesic equation for `u''[s]` (from
  // the Conjugate Locus Demonstration) took minutes.
  #[test]
  fn implicit_equation_without_events_is_not_solved() {
    assert_eq!(
      interpret(
        "s = NDSolve[{T''[s] == -T[s], T[0] == 1, T'[0] == 0, P''[s] == 0, \
         P[0] == 0.1, P'[0] == 0.2, \
         -(((0. + (3.9999999999999996*Cos[P[s]]^2)/(8.454545454545455 + \
         1.*Cos[2*P[s]] - 0.5*Cos[2*(P[s] - T[s])] - \
         2.6363636363636362*Cos[2*T[s]] - 0.5*Cos[2*(P[s] + T[s])]) + \
         0.9999999999999993*Cot[T[s]]^2 - 0.9999999999999997*Csc[T[s]]^2 - \
         (3.9999999999999996*Sin[P[s]]^2)/(8.454545454545455 + 1.*Cos[2*P[s]] \
         - 0.5*Cos[2*(P[s] - T[s])] - 2.6363636363636362*Cos[2*T[s]] - \
         0.5*Cos[2*(P[s] + T[s])]) - \
         (0.9999999999999997*Cos[T[s]]^2*(0.9062499999999999 + \
         0.34374999999999983*Cos[P[s]]^2 - \
         0.34374999999999983*Sin[P[s]]^2))/(1.453125 + 0.171875*Cos[2*P[s]] - \
         0.0859375*Cos[2*(P[s] - T[s])] - 0.453125*Cos[2*T[s]] - \
         0.0859375*Cos[2*(P[s] + T[s])]) - \
         (15.999999999999996*Cos[P[s]]^2*Sin[P[s]]^2*Sin[T[s]]^2)/(8.454545454545455 \
         + 1.*Cos[2*P[s]] - 0.5*Cos[2*(P[s] - T[s])] - \
         2.6363636363636362*Cos[2*T[s]] - 0.5*Cos[2*(P[s] + T[s])])^2 - \
         (3.9999999999999996*Cos[P[s]]*Sin[P[s]]*(-2.*Sin[2*P[s]] + \
         1.*Sin[2*(P[s] - T[s])] + 1.*Sin[2*(P[s] + \
         T[s])]))/(8.454545454545455 + 1.*Cos[2*P[s]] - 0.5*Cos[2*(P[s] - \
         T[s])] - 2.6363636363636362*Cos[2*T[s]] - 0.5*Cos[2*(P[s] + \
         T[s])])^2)*u[s])/(Cos[P[s]]^2*Cos[T[s]]^2 + \
         1.44*Cos[T[s]]^2*Sin[P[s]]^2 + 2.25*Sin[T[s]]^2)) + \
         Derivative[2][u][s] == 0, \
         u[0] == 0, u'[0] == 1}, {T, P, u}, {s, 0, 1}]; \
         NumericQ[u[1] /. First[s]]"
      )
      .unwrap(),
      "True"
    );
  }

  // Robertson's chemical kinetics: the adaptive explicit steps detect the
  // stiffness and hand the leg to the Rosenbrock method instead of crawling
  // through millions of steps. wolframscript: y1[40] = 0.7158270453506574.
  #[test]
  fn robertson_problem_switches_to_stiff_method() {
    assert_eq!(
      interpret(
        "s = NDSolve[{y1'[t] == -0.04 y1[t] + 10^4 y2[t] y3[t], \
         y2'[t] == 0.04 y1[t] - 10^4 y2[t] y3[t] - 3*10^7 y2[t]^2, \
         y3'[t] == 3*10^7 y2[t]^2, y1[0] == 1, y2[0] == 0, y3[0] == 0}, \
         {y1, y2, y3}, {t, 0, 40}]; \
         Abs[(y1[40] /. First[s]) - 0.7158270453506574] < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  // The Chay–Keizer beta-cell model spikes faster than the nominal grid
  // follows; the leg falls back to adaptive Dormand–Prince steps.
  // wolframscript: V[5000] = -58.01807302788192.
  #[test]
  fn spiking_model_falls_back_to_adaptive_steps() {
    assert_eq!(
      interpret(
        "s = NDSolve[{V'[t] == (0.09*Ca[t]*(-75 - V[t]))/(1 + Ca[t]) + \
         13.*hca[t]*mca[t]^3*(100 - V[t]) + 12*n[t]^4*(-75 - V[t]) + \
         0.04*(-40 - V[t]), V[0] == -54.774, Ca'[t] == 0.004*(-0.04*Ca[t] + \
         0.22707838734286032*hca[t]*mca[t]^3*(100 - V[t])), Ca[0] == 0.10749, \
         mca'[t] == 4.504598822453431*((-0.1*(1 - mca[t])*(25 + V[t]))/\
         (-1 + E^((-25 - V[t])/10)) - 4*E^((-50 - V[t])/18)*mca[t]), \
         mca[0] == 0.02753, hca'[t] == 4.504598822453431*(0.07*\
         E^((-50 - V[t])/20)*(1 - hca[t]) - hca[t]/(1 + E^((-20 - V[t])/10))), \
         hca[0] == 0.08632, n'[t] == 4.504598822453431*((-0.01*(1 - n[t])*\
         (20 + V[t]))/(-1 + E^((-20 - V[t])/10)) - 0.125*E^((-30 - V[t])/80)*\
         n[t]), n[0] == 0.00044035}, {V, Ca, mca, hca, n}, {t, 0, 5000}]; \
         Abs[(V[5000] /. First[s]) + 58.01807302788192] < 10^-4"
      )
      .unwrap(),
      "True"
    );
  }

  // A Piecewise branch with an exact non-rational value (`-Sin[2]`) is a
  // number like any other. Exact: Sin[2] (1.87^2/2 + 1.87 (3 - 1.87)).
  #[test]
  fn piecewise_with_exact_numeric_branch() {
    assert_eq!(
      interpret(
        "v = y[3] /. First[NDSolve[{Piecewise[{{-Sin[2], t <= 1.87}}, 0] + \
         y''[t] == 0, y[0] == 0, y'[0] == 0}, y, {t, 0, 20}]]; \
         Abs[v - Sin[2] (1.87^2/2 + 1.87 (3 - 1.87))] < 10^-3"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn oregonator_is_integrated_with_a_stiff_method() {
    // The Belousov–Zhabotinsky Oregonator: rate constants 2500 apart make
    // RK4 diverge, so the leg falls back to a Rosenbrock method.
    // wolframscript (StiffnessSwitching) gives
    // {0.0015164491772817774, 2.062699017831478, 0.0019126537680043626}.
    clear_state();
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t]/25 == (1 - x[t]) x[t] + y[t]/1250 - x[t] y[t], \
         y'[t]/2500 == -y[t]/1250 - x[t] y[t] + 2.2 z[t], \
         z'[t] == x[t] - z[t], x[0] == 1, y[0] == 1, z[0] == 1}, \
         {x[t], y[t], z[t]}, {t, 0, 100}]; \
         v = First[{x[t], y[t], z[t]} /. s /. t -> 50]; \
         Max[Abs[v/{0.0015164491772817774, 2.062699017831478, \
         0.0019126537680043626} - 1]] < 10^-4"
      )
      .unwrap(),
      "True"
    );
    assert!(
      !woxi::get_captured_warnings()
        .iter()
        .any(|w| w.contains("NDSolve::"))
    );
  }

  #[test]
  fn stiff_linear_decay() {
    // y' = -10^5 (y - Cos[t]) tracks Cos[t] once the transient dies out.
    assert_eq!(
      interpret(
        "s = NDSolve[{y'[t] == -10^5 (y[t] - Cos[t]), y[0] == 0}, y, \
         {t, 0, 10}]; Abs[y[10] /. First[s]] - Abs[Cos[10.]] // Abs // \
         # < 10^-4 &"
      )
      .unwrap(),
      "True"
    );
  }

  // A stiff differential equation coupled to an algebraic unknown that has
  // no closed form (solved by Newton iteration at every evaluation) is
  // handed to the stiff method too, instead of stalling for good.
  #[test]
  fn stiff_dae_with_implicit_algebraic_unknown() {
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == -100000 (x[t] - y[t]), \
         y[t] + Sin[y[t]] + y[t]^3 == 2 + Cos[x[t]], x[0] == 1}, \
         {x, y}, {t, 0, 50}]; \
         {s[[1, 1, 2]][\"Domain\"], Abs[(x[50] - y[50]) /. First[s]] < 10^-3}"
      )
      .unwrap(),
      "{{{0., 50.}}, True}"
    );
  }
}

mod differentiate_wrt_derivative {
  use super::*;

  // Differentiating with respect to a velocity `D[q[t], t]` must find the
  // `q'[t]` written literally in the expression (Euler-Lagrange equations).
  #[test]
  fn velocity_variable_matches_literal_derivative() {
    assert_eq!(interpret("D[a'[t] a[t], D[a[t], t]]").unwrap(), "a[t]");
    assert_eq!(interpret("D[a[t] a'[t], D[a[t], t]]").unwrap(), "a[t]");
    assert_eq!(
      interpret("D[m a'[t]^2/2 + a[t]^2, a'[t]]").unwrap(),
      "m*Derivative[1][a][t]"
    );
  }

  // A coupled spring-pendulum Lagrangian with radial and angular unknowns
  // solves numerically from its Euler-Lagrange equations.
  #[test]
  fn euler_lagrange_system_solves_with_ndsolve() {
    assert_eq!(
      interpret(
        "lag = m/2 (D[l[t] Sin[a[t]], t]^2 + D[-l[t] Cos[a[t]], t]^2) + m g l[t] Cos[a[t]] - k/2 (1 - l[t])^2; eqs = Table[D[D[lag, D[q[t], t]], t] - D[lag, q[t]], {q, {l, a}}] /. {m -> 1, g -> 1, k -> 2}; sol = NDSolve[Join[Thread[eqs == 0], {a[0] == 1, a'[0] == 0, l[0] == 1, l'[0] == 0}], {a, l}, {t, 0, 2}]; Head[a /. First[sol]]"
      )
      .unwrap(),
      "InterpolatingFunction"
    );
  }

  // The derivative of an indexed helper function (`g[i_][t_] := …`) in an
  // NDSolve equation is the derivative of its defined value.
  #[test]
  fn ndsolve_derivative_of_defined_indexed_function() {
    assert_eq!(
      interpret(
        "g[i_][t_] := 2 x[i][t]; sol = NDSolve[{Derivative[1][g[1]][t] == -x[1][t], x[1][0] == 1}, x[1], {t, 0, 1}]; Round[10^4 (x[1][1] /. First[sol])]"
      )
      .unwrap(),
      "6065"
    );
  }

  // A DAE takes a full-order initial derivative as a guess: consistent it
  // is silent, inconsistent it is replaced with NDSolve::ivres (as WL).
  #[test]
  fn ndsolve_dae_full_order_initial_derivative() {
    assert_eq!(
      interpret(
        "Round[10^6 (y[1.] /. First[NDSolve[{y'[t] == x[t], x[t] == y[t], \
         y[0] == 1, y'[0] == 1}, {x, y}, {t, 0, 1}]])]"
      )
      .unwrap(),
      "2718282"
    );
    let r = woxi::interpret_with_stdout(
      "Round[10^6 (y[1.] /. First[NDSolve[{y'[t] == x[t], x[t] == y[t], \
       y[0] == 1, y'[0] == 5}, {x, y}, {t, 0, 1}]])]",
    )
    .unwrap();
    assert_eq!(r.result, "2718282");
    assert!(
      r.warnings.iter().any(|w| w.starts_with("NDSolve::ivres")),
      "{:?}",
      r.warnings
    );
  }

  // Requested derivatives: the highest one, and the derivatives of
  // indexed-family unknowns (`Derivative[0, 1][u][i, t]`).
  #[test]
  fn ndsolve_requested_derivatives() {
    assert_eq!(
      interpret(
        "s = NDSolve[{y'[t] == x[t], x'[t] == -y[t], y[0] == 1, x[0] == 0}, \
         {y[t], x[t], y'[t]}, {t, 0, 1}]; \
         Round[10^6 ({y[t], y'[t]} /. First[s] /. t -> 0.5)]"
      )
      .unwrap(),
      "{877583, -479426}"
    );
    assert_eq!(
      interpret(
        "s = NDSolve[{Derivative[0, 1][u][1, t] == u[2, t], \
         Derivative[0, 1][u][2, t] == -u[1, t], u[1, 0] == 1, u[2, 0] == 0}, \
         {u[1, t], u[2, t], Derivative[0, 1][u][1, t]}, {t, 0, 1}]; \
         Round[10^6 (Derivative[0, 1][u][1, t] /. First[s] /. t -> 0.5)]"
      )
      .unwrap(),
      "-479426"
    );
  }
}

mod fourier_sequence_transform {
  use super::*;

  #[test]
  fn moving_average_window() {
    clear_state();
    assert_eq!(
      interpret("FourierSequenceTransform[If[Abs[n] <= 1, 1, 0]/3, n, w]")
        .unwrap(),
      "(1 + E^(I*w) + E^((2*I)*w))/(3*E^(I*w))"
    );
  }

  #[test]
  fn shifted_delta() {
    clear_state();
    assert_eq!(
      interpret("FourierSequenceTransform[KroneckerDelta[n - 2], n, w]")
        .unwrap(),
      "E^((-2*I)*w)"
    );
    assert_eq!(
      interpret(
        "FourierSequenceTransform[KroneckerDelta[n - 2], n, w, FourierParameters -> {1, -1}]"
      )
      .unwrap(),
      "E^((2*I)*w)"
    );
  }

  #[test]
  fn fourier_parameters() {
    clear_state();
    assert_eq!(
      interpret(
        "FourierSequenceTransform[Boole[0 <= n <= 2], n, w, FourierParameters -> {0, 1}]"
      )
      .unwrap(),
      "(1 + E^(I*w) + E^((2*I)*w))/(E^((2*I)*w)*Sqrt[2*Pi])"
    );
  }

  #[test]
  fn infinite_support_stays_unevaluated() {
    clear_state();
    assert_eq!(
      interpret("FourierSequenceTransform[a^n, n, w]").unwrap(),
      "FourierSequenceTransform[a^n, n, w]"
    );
  }
}

mod nd_eigensystem {
  use super::*;

  // DiffusionPDETerm is the inactive operator -Div[c Grad[u]].
  #[test]
  fn diffusion_term() {
    for (input, expected) in [
      (
        "DiffusionPDETerm[{u[x], {x}}, 2]",
        "Inactive[Div][{{-2}} . Inactive[Grad][u[x], {x}], {x}]",
      ),
      (
        "DiffusionPDETerm[{u[x, y], {x, y}}, k]",
        "Inactive[Div][{{-k, 0}, {0, -k}} . Inactive[Grad][u[x, y], {x, y}], {x, y}]",
      ),
      ("DiffusionPDETerm[{u, x}, c]", "0"),
      (
        "Round[NDEigenvalues[DiffusionPDETerm[{u[x], {x}}, 2], u, \
         Element[{x}, Line[{{0}, {1}}]], 2], 10.^-4]",
        "{0., 19.7392}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  // Dirichlet ends: the sine modes, L²-normalized and positive inside the
  // left end.
  #[test]
  fn dirichlet() {
    clear_state();
    assert_eq!(
      interpret(
        "{v, f} = NDEigensystem[{-Derivative[2][u][x], \
         DirichletCondition[u[x] == 0, True]}, u[x], {x, 0, Pi}, 3]; \
         {Round[v, 10.^-4], Round[Table[g /. x -> 0.3, {g, f}], 10.^-3]}"
      )
      .unwrap(),
      "{{1., 4., 9.}, {0.23600000000000002, 0.451, 0.625}}"
    );
  }

  // Natural ends by default; a function head gives functions.
  #[test]
  fn natural_ends_and_function_head() {
    clear_state();
    assert_eq!(
      interpret(
        "{v, f} = NDEigensystem[{-Derivative[2][w][y]}, w, {y, 0, Pi}, 2]; \
         {Round[v, 10.^-4], Round[f[[1]][0.3], 10.^-4]}"
      )
      .unwrap(),
      "{{0., 1.}, 0.5642}"
    );
    // Smallest in magnitude first; NDEigenvalues gives them alone.
    clear_state();
    assert_eq!(
      interpret(
        "Round[NDEigenvalues[(0.9*x^2 + 0.5*x^4)*u[x] - Derivative[2][u][x]/2, \
         u[x], {x, -3.5, 3.5}, 3], 10.^-3]"
      )
      .unwrap(),
      "{0.812, 2.632, 4.777}"
    );
  }
}

mod derivative_definitions {
  use super::*;

  // A value given to a derivative (`w' = …` stores it for Derivative[1] of
  // w's value) is used before the built-in derivative rules.
  #[test]
  fn assigned_derivative_values() {
    for (input, expected) in [
      ("w = q^2; w' = 7; w'", "7"),
      ("w = q^2; Derivative[1][w] = 7; Derivative[1][q^2]", "7"),
      ("Derivative[1][g] = Cos; g'[0]", "1"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}

mod d_with_symbolic_exponents {
  use super::*;

  #[test]
  fn quotient_with_symbolic_powers_is_not_canceled() {
    // Regression: Cancel over powers like ((x - c)/b)^(a - 1) blew up in
    // the polynomial GCD search (20 s). wolframscript's D leaves the
    // chain-rule quotient as it is.
    let start = std::time::Instant::now();
    let result = interpret(
      "p = PDF[WeibullDistribution[a, b, c], x][[1, 1, 1]]; \
       Chop[(D[Log[p], b] - (a*(-1 + ((-c + x)/b)^a))/b) /. \
       {a -> 1.7, b -> 2.3, c -> 0.4, x -> 3.1}]",
    )
    .unwrap();
    assert_eq!(result, "0");
    assert!(start.elapsed().as_secs() < 5, "took {:?}", start.elapsed());
  }
}

mod sums_over_interpolating_functions {
  use super::*;

  #[test]
  fn like_terms_with_large_data_collect_quickly() {
    // Regression: like terms were grouped by printed form, so every term
    // printed the function's whole data table.
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "f = Interpolation[Table[{i, N[i^2]}, {i, 400}]]; \
         s = Sum[k*f[t] + 0.5*k^2*f[t], {k, 300}]; \
         {Length[s] == 2, s /. t -> 2}"
      )
      .unwrap(),
      "{True, 1.82707*^7}"
    );
    assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
  }
}

mod ndsolve_with_interpolated_coupling {
  use super::*;

  // A chain of stages coupled through a piecewise-linear lookup table: each
  // residual mentions only its neighbors' derivatives, and the table is
  // queried far outside its data while the iteration settles.
  #[test]
  fn chain_of_stages_matches_closed_form_for_linear_table() {
    clear_state();
    // `g` is linear, so the chain is the linear system u' = -u + ... whose
    // first stage decays as Exp[-t] and the second is (1 + t) Exp[-t].
    assert_eq!(
      interpret(
        "g = Interpolation[Table[{x, 2 x}, {x, -1, 3, 1/2}], \
           InterpolationOrder -> 1]; \
         sol = NDSolve[{u1'[t] == -g[u1[t]]/2, u1[0] == 1, \
           2 u2'[t] == g[u1[t]] - g[u2[t]], u2[0] == 1}, \
           {u1, u2}, {t, 0, 1}]; \
         Round[1000 {u1[1], u2[1]} /. First[sol]]"
      )
      .unwrap(),
      "{368, 736}"
    );
  }

  #[test]
  fn extrapolating_a_table_reports_the_message_at_most_three_times() {
    clear_state();
    // Three of the message plus the `General::stop` notice.
    assert_eq!(
      interpret(
        "g = Interpolation[{{0, 0}, {1, 1}}, InterpolationOrder -> 1]; \\
         Do[g[5. + i], {i, 20}]; Length[$MessageList]"
      )
      .unwrap(),
      "4"
    );
  }
}

mod equality_of_atoms_and_data_calls {
  use super::*;

  #[test]
  fn atom_against_a_curried_call_is_decided_without_rendering() {
    // Regression: comparing InterpolatingFunction[…][t] with 0 rendered the
    // whole table for each comparison.
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "f = Interpolation[Table[{i, N[i^2]}, {i, 3000}]]; \
         {Count[Table[f[t] === 0, {200}], False], {1, 2} === 1, g[1][2] === x}"
      )
      .unwrap(),
      "{200, False, False}"
    );
    assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
  }
}

mod plot_body_cache_compares_operator_nodes_by_head {
  use super::*;

  #[test]
  fn contour_plot_of_a_complex_modulus_is_quick() {
    // Regression: comparing a power node with a product while checking the
    // compiled-body cache rendered both, per sample point.
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "f[kx_, ky_] := Exp[I kx] + 2 Exp[-I kx/2] Cos[ky]; \
         w[kx_, ky_] := Sqrt[Conjugate[f[kx, ky]] f[kx, ky]]; \
         Head[ContourPlot[w[kx, ky], {kx, -1.5, 1.5}, {ky, -1.5, 1.5}, \
         PlotPoints -> 25]]"
      )
      .unwrap(),
      "Graphics"
    );
    assert!(start.elapsed().as_secs() < 30, "took {:?}", start.elapsed());
  }
}

// `printed_order` must order expressions exactly as comparing their
// printed forms does, while printing only what it needs.
mod printed_order_matches_string_order {
  use woxi::syntax::{Expr, data_to_string, expr_to_string, printed_order};

  /// A small deterministic generator of nested lists and calls of
  /// numbers and symbols, many of them sharing long prefixes.
  fn generate(seed: &mut u64, depth: u32) -> Expr {
    *seed = seed
      .wrapping_mul(6364136223846793005)
      .wrapping_add(1442695040888963407);
    let r = (*seed >> 33) % 10;
    if depth == 0 || r < 4 {
      return match r % 5 {
        0 => Expr::Integer(((*seed >> 20) % 12) as i128 - 3),
        1 => Expr::Real(((*seed >> 20) % 7) as f64 * 0.5),
        2 => Expr::Real(1.0 + ((*seed >> 20) % 3) as f64 * 0.25),
        3 => Expr::Identifier(
          ["a", "b", "ab", "x"][((*seed >> 20) % 4) as usize].to_string(),
        ),
        _ => Expr::Real(10.0),
      };
    }
    let n = ((*seed >> 25) % 4) as usize;
    let items: Vec<Expr> = (0..n).map(|_| generate(seed, depth - 1)).collect();
    match r % 3 {
      0 => Expr::List(items.into()),
      1 => Expr::FunctionCall {
        name: "f".to_string(),
        args: items.into(),
      },
      _ => Expr::CurriedCall {
        func: Box::new(Expr::FunctionCall {
          name: "g".to_string(),
          args: vec![Expr::Integer(1)].into(),
        }),
        args: items,
      },
    }
  }

  #[test]
  fn agrees_with_comparing_the_printed_strings() {
    let mut seed = 7u64;
    for _ in 0..20000 {
      let a = generate(&mut seed, 3);
      // Pair with a near copy half of the time, so prefixes are shared.
      let b = if seed.is_multiple_of(2) {
        let mut s2 = seed;
        let tail = generate(&mut s2, 2);
        match &a {
          Expr::List(items) if !items.is_empty() => {
            let mut v = items.to_vec();
            let last = v.len() - 1;
            v[last] = tail;
            Expr::List(v.into())
          }
          _ => tail,
        }
      } else {
        generate(&mut seed, 3)
      };
      if let Some(direct) = data_to_string(&a) {
        assert_eq!(direct, expr_to_string(&a));
      }
      let expected = expr_to_string(&a).cmp(&expr_to_string(&b));
      assert_eq!(
        printed_order(&a, &b),
        expected,
        "{} vs {}",
        expr_to_string(&a),
        expr_to_string(&b)
      );
    }
  }
}

mod sub_values_holding_tables {
  use super::*;

  #[test]
  fn a_sub_value_body_with_an_interpolating_function_is_not_copied_per_call() {
    // Regression: each call copied the stored rules, tables included.
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "f = Interpolation[Table[{i, N[Sin[i/50]]}, {i, 4000}]]; \
         q[k_][x_] = 2 f[x]; \
         Round[Total[Table[q[1][x], {x, 1., 3000., 1.}]], 10^-6] == \
         Round[2 Total[Table[f[x], {x, 1., 3000., 1.}]], 10^-6]"
      )
      .unwrap(),
      "True"
    );
    assert!(start.elapsed().as_secs() < 20, "took {:?}", start.elapsed());
  }
}

// Series at Infinity: Log[x] rides in the coefficients, constants join a
// series about any center, elementary functions of a series are series,
// and Gamma over its Stirling approximation expands through LogGamma
// (Demonstration AsymptoticExpansionsForSomeSpecialFunctions hung here).
mod series_asymptotic_products {
  use super::*;

  #[test]
  fn log_in_coefficients_and_constants() {
    assert_eq!(
      interpret(
        "{Series[x Log[x] + 1/x, {x, Infinity, 2}], Series[Log[x]/(1 + x), {x, Infinity, 2}], \
          Log[2] + SeriesData[x, Infinity, {1, 2}, 1, 3, 1], a + SeriesData[x, 1, {1, 2}, 0, 2, 1], \
          Series[LogGamma[x] + x - (x - 1/2) Log[x] - Log[2 Pi]/2, {x, Infinity, 3}]}"
      )
      .unwrap(),
      "{SeriesData[x, Infinity, {Log[x], 0, 1}, -1, 3, 1], \
       SeriesData[x, Infinity, {Log[x], -Log[x]}, 1, 3, 1], \
       SeriesData[x, Infinity, {Log[2], 1, 2}, 0, 3, 1], SeriesData[x, 1, {1 + a, 2}, 0, 2, 1], \
       SeriesData[x, Infinity, {1/12, 0, -1/360}, 1, 4, 1]}"
    );
  }

  #[test]
  fn functions_of_series() {
    assert_eq!(
      interpret(
        "{Exp[SeriesData[x, Infinity, {2, 1/12}, 0, 3, 1]], E^SeriesData[x, 0, {1, 1}, 1, 3, 1], \
          Sin[SeriesData[x, 0, {1, 1}, 1, 3, 1]], Log[SeriesData[x, 0, {1, 1}, 0, 3, 1]]}"
      )
      .unwrap(),
      "{SeriesData[x, Infinity, {E^2, E^2/12, E^2/288}, 0, 3, 1], \
       SeriesData[x, 0, {1, 1, 3/2}, 0, 3, 1], SeriesData[x, 0, {1, 1}, 1, 3, 1], \
       SeriesData[x, 0, {1, -1/2}, 1, 3, 1]}"
    );
  }

  #[test]
  fn gamma_over_stirling() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "{Series[Gamma[x]/(E^-x x^(x - 1/2) Sqrt[2 Pi]), {x, Infinity, 2}], \
          Normal[Series[Gamma[x]/(E^-x x^(x - 1/2)), {x, Infinity, 1}]]}"
      )
      .unwrap(),
      "{SeriesData[x, Infinity, {1, 0, 1/12, 0, 1/288}, 0, 6, 2], Sqrt[2*Pi] + Sqrt[Pi/2]/(6*x)}"
    );
    assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
  }
}

// Series of sums and products singular at the point, by their parts'
// (Laurent) series; empty series that keep their order; Expand combining
// radicals of one integer (Demonstration FlowsnakeQFunction).
mod series_by_parts_and_empty_series {
  use super::*;

  #[test]
  fn singular_sums_products_and_powers() {
    assert_eq!(
      interpret(
        "{Series[x^2 (1 + 3/x + 2/x^2)/(1 - x^2), {x, 0, 3}], \
          Series[x (3 + 1/x)/(1 - x^3) + x^3 (2 + 5/x), {x, 0, 4}], \
          Series[x (1 + 1/x)^2, {x, 0, 2}], Series[(1 + 1/x)^3, {x, 0, 1}], \
          Coefficient[Series[x^2 (1 + 3/x + 2/x^2)/(1 - x^2), {x, 0, 3}], x, 2]}"
      )
      .unwrap(),
      "{SeriesData[x, 0, {2, 3, 3, 3}, 0, 4, 1], SeriesData[x, 0, {1, 3, 5, 3, 3}, 0, 5, 1], \
       SeriesData[x, 0, {1, 2, 1}, -1, 3, 1], SeriesData[x, 0, {1, 3, 3, 1}, -3, 2, 1], 3}"
    );
  }

  #[test]
  fn empty_series_keep_their_order() {
    assert_eq!(
      interpret(
        "{Series[x^3/(1 - x), {x, 0, 1}], Series[Sin[x]^3, {x, 0, 2}], Series[0, {x, 0, 2}], \
          Series[1/x, {x, 0, -2}], Series[3 + x^(-1), {x, 0, -2}], \
          Series[(3 + x^(-1))*x^2 + x^3/(1 - x), {x, 0, 0}], \
          SeriesData[x, 0, {1}, -1, 0, 1] SeriesData[x, 0, {}, 2, 2, 1], \
          3 + SeriesData[x, 0, {}, -1, -1, 1]}"
      )
      .unwrap(),
      "{SeriesData[x, 0, {}, 3, 3, 1], SeriesData[x, 0, {}, 3, 3, 1], 0, \
       SeriesData[x, 0, {}, -1, -1, 1], SeriesData[x, 0, {}, -1, -1, 1], \
       SeriesData[x, 0, {}, 1, 1, 1], SeriesData[x, 0, {}, 1, 1, 1], \
       SeriesData[x, 0, {}, -1, -1, 1]}"
    );
  }

  #[test]
  fn expand_combines_radicals_of_one_integer() {
    assert_eq!(
      interpret(
        "{Expand[Sqrt[3] + 2/Sqrt[3]], Expand[x Sqrt[3] + y/Sqrt[3]], \
          Expand[2^(1/3) + 2^(-2/3)], Expand[a 3^(1/3) + a 3^(-2/3)], \
          Expand[I/Sqrt[3] - (5 I)/98 Sqrt[3] + (13 I)/(196 Sqrt[3])], \
          2/Sqrt[3] + Sqrt[3]}"
      )
      .unwrap(),
      "{5/Sqrt[3], Sqrt[3]*x + y/Sqrt[3], 3/2^(2/3), (4*a)/3^(2/3), (179*I)/196/Sqrt[3], \
       2/Sqrt[3] + Sqrt[3]}"
    );
  }
}

mod dsolve_single_variable_pde {
  use super::*;

  // Differentiated in one variable only, a PDE is an ODE in it: the
  // constants become functions of the other variables.
  #[test]
  fn reduces_to_an_ode() {
    assert_eq!(
      interpret("DSolve[D[u[x, y], x] == x y, u, {x, y}]").unwrap(),
      "{{u -> Function[{x, y}, (x^2*y)/2 + C[1][y]]}}"
    );
    assert_eq!(
      interpret("DSolve[D[u[x, y], x, x] == y, u[x, y], {x, y}]").unwrap(),
      "{{u[x, y] -> (x^2*y)/2 + C[1][y] + x*C[2][y]}}"
    );
    assert_eq!(
      interpret("DSolve[D[u[x, y], y] == Sin[x], u[x, y], {x, y}]").unwrap(),
      "{{u[x, y] -> y*Sin[x] + C[1][x]}}"
    );
  }

  // Variables may come with their ranges, one argument each.
  #[test]
  fn variables_with_ranges() {
    assert_eq!(
      interpret(
        "DSolveValue[{x y == -D[pot[x, y], x]}, pot, {x, -20, 20}, {y, -3, 3}]"
      )
      .unwrap(),
      "Function[{x, y}, -1/2*(x^2*y) + C[1][y]]"
    );
  }
}

mod ndsolve_one_component_vector_unknowns {
  use super::*;

  // An initial value written as a one-element list (`v[0] == (v /. sol)`
  // with `sol` a list of rule lists) makes `v` a vector-valued unknown with
  // one component, as in wolframscript: its values are one-element lists.
  #[test]
  fn singleton_list_initial_value_gives_vector_solution() {
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == -x[t], x[0] == {1.}}, x, {t, 0, 1}]; Round[x[0.5] /. s, 0.0001]"
      )
      .unwrap(),
      "{{0.6065}}"
    );
  }

  // `First[x[t]]` in an event condition picks the component.
  #[test]
  fn event_condition_on_component() {
    assert_eq!(
      interpret(
        "s = NDSolve[{x'[t] == -x[t], x[0] == {1.}, WhenEvent[First[x[t]] == 0.5, {Sow[tm = t], \"StopIntegration\"}]}, x, {t, 0, 1}]; Round[{tm, x[\"Domain\"] /. s}, 0.0001]"
      )
      .unwrap(),
      "{0.6931, {{{0., 0.6931}}}}"
    );
  }

  // A scalar algebraic unknown next to a one-component vector: `V[t] + M[t]`
  // is threaded over `M`'s component, `-V[t]` broadcast to it.
  #[test]
  fn mixed_with_scalar_algebraic_unknown() {
    assert_eq!(
      interpret(
        "s = NDSolve[{M'[t] == -V[t], V[t] + M[t] == 2, M[0] == {1.}, V[0] == 1.}, {M, V}, {t, 0, 1}]; Round[{M[0.2], V[0.2]} /. s, 0.0001]"
      )
      .unwrap(),
      "{{{0.7786000000000001}, 1.2214}}"
    );
  }

  // The curried `Derivative[1][M][t]` that an evaluated product rule leaves
  // is split into components too.
  #[test]
  fn evaluated_product_rule_derivative() {
    assert_eq!(
      interpret(
        "s = NDSolve[{D[M[t] x[t], t] == 0, M'[t] == -x[t] M[t], M[0] == {2.}, x[0] == {1.}}, {M, x}, {t, 0, 1}]; Round[x[0.5] /. s, 0.0001]"
      )
      .unwrap(),
      "{{2.}}"
    );
  }
}

mod ndsolve_event_before_singularity {
  use super::*;

  // `Sqrt[M[t]]` stops being real once `M` crosses zero; the event at
  // `M == 0.0001` just before that point must still fire, rather than a
  // step jumping over it and the integration ending short of it.
  #[test]
  fn event_fires_before_the_state_turns_singular() {
    assert_eq!(
      interpret(
        "NDSolve[{M'[t] == -V[t], V[t] + Sqrt[M[t]] == 2, M[0] == 1., V[0] == 1., WhenEvent[M[t] == 0.0001, {tm = t, \"StopIntegration\"}]}, {M, V}, {t, 0, 5}]; Round[tm, 0.0001]"
      )
      .unwrap(),
      "0.7725000000000001"
    );
  }
}

mod ndsolve_pde_early_transient {
  use super::*;

  // A fast-decaying mode is sampled densely in time, so values early on are
  // not linear interpolations across a coarse row spacing
  // (exact: Exp[-4 Pi^2 t]; wolframscript 0.6741 at t = 0.01).
  #[test]
  fn decaying_mode_is_resolved() {
    assert_eq!(
      interpret(
        "v2 = NDSolveValue[{D[v[x, t], t] == D[v[x, t], x, x], v[x, 0] == Sin[2 Pi x], \
         v[0, t] == 0, v[1, t] == 0}, v, {x, 0, 1}, {t, 0, 1}]; \
         Abs[v2[0.25, #] - Exp[-4 Pi^2 #]] < 0.002 & /@ {0.001, 0.005, 0.01, 0.02}"
      )
      .unwrap(),
      "{True, True, True, True}"
    );
  }
}

mod spline_extrapolation_is_silent {
  #[test]
  fn no_dmval_outside_the_data() {
    let out = woxi::interpret_with_stdout(
      "f = Interpolation[{{0.1, 0.07}, {0.3, 0.24}, {0.5, 0.5}, {0.7, 0.76}, \
       {0.9, 0.93}}, Method -> \"Spline\"]; Round[{f[0.95], f[0.05]}, 10.^-12]",
    )
    .unwrap();
    assert_eq!(out.result, "{0.947890625, 0.052109375}");
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
  }
}

mod ndsolve_events_on_both_legs {
  use super::*;

  // An interior initial point integrates backward first, then forward;
  // both legs locate their events.
  #[test]
  fn state_and_time_events_backward_then_forward() {
    assert_eq!(
      interpret(
        "r = Reap[NDSolve[{x''[s] == -x[s], x[0] == 1, x'[0] == 0, \
         WhenEvent[x'[s] == 0, Sow[s]]}, x, {s, -7, 7}]]; Round[r[[2, 1]], 10.^-6]"
      )
      .unwrap(),
      "{-3.141593, -6.283185, 3.141593, 6.283185}"
    );
    assert_eq!(
      interpret(
        "r = Reap[NDSolve[{x'[t] == 1, x[0] == 0, WhenEvent[Mod[t, 1] == 0, \
         Sow[{t, x[t]}]]}, x, {t, -2.5, 2.5}]]; r[[2, 1]]"
      )
      .unwrap(),
      "{{-1., -1.}, {-2., -2.}, {1., 1.}, {2., 2.}}"
    );
    assert_eq!(
      interpret(
        "s = NDSolve[{x''[s] == -x[s], x[0] == 1, x'[0] == 0, \
         WhenEvent[x'[s] == 0, \"StopIntegration\"]}, x, {s, -7, 7}]; \
         Round[(x /. First[s])[\"Domain\"], 10.^-6]"
      )
      .unwrap(),
      "{{-3.141593, 3.141593}}"
    );
  }
}

mod piecewise_arithmetic_folding {
  use super::*;

  #[test]
  fn piecewise_expand_folds_interval_pieces() {
    assert_eq!(
      interpret(
        "ToString[{PiecewiseExpand[x Piecewise[{{1, x > 0}}, 0]], \
         PiecewiseExpand[x Piecewise[{{1, x > 0}}, 0] + Piecewise[{{2, x < 0}}, 0]], \
         PiecewiseExpand[Piecewise[{{1, x < 1}}, 2] + Piecewise[{{3, x > 2}}, 5]], \
         PiecewiseExpand[Piecewise[{{x, 0 < x <= 1}}, 0]^2], \
         PiecewiseExpand[Piecewise[{{1, x == 1}}, 0] + Piecewise[{{1, x >= 1}}, 0]]}, \
         InputForm]"
      )
      .unwrap(),
      "{Piecewise[{{x, x > 0}}, 0], Piecewise[{{2, x < 0}, {x, x > 0}}, 0], \
       Piecewise[{{5, x > 2}, {6, x < 1}}, 7], \
       Piecewise[{{x^2, Inequality[0, Less, x, LessEqual, 1]}}, 0], \
       Piecewise[{{1, x > 1}, {2, x == 1}}, 0]}"
    );
  }

  #[test]
  fn simplify_folds_and_simplifies_each_piece() {
    assert_eq!(
      interpret(
        "ToString[Simplify[u^2 Piecewise[{{1, 0 <= u < 1}}, 0] + \
         4 Piecewise[{{1, 1 <= u < 2}}, 0] - 4 u Piecewise[{{1, 1 <= u < 2}}, 0] + \
         u^2 Piecewise[{{1, 1 <= u < 2}}, 0]], InputForm]"
      )
      .unwrap(),
      "Piecewise[{{(-2 + u)^2, Inequality[1, LessEqual, u, Less, 2]}, \
       {u^2, Inequality[0, LessEqual, u, Less, 1]}}, 0]"
    );
    assert_eq!(
      interpret(
        "ToString[Simplify[-((-1 + u) Piecewise[{{1, 0 <= u < 1}}, 0])], InputForm]"
      )
      .unwrap(),
      "Piecewise[{{1 - u, Inequality[0, LessEqual, u, Less, 1]}}, 0]"
    );
  }
}

mod maximize_probes_are_quiet {
  use super::*;

  #[test]
  fn a_singular_endpoint_raises_no_message() {
    // The critical-point search probed x = 0, where Log[1/x] is infinite,
    // and printed Power::infy and Infinity::indet.
    // wolframscript's optimizer stops at x -> 0.3178444329467181.
    let r = interpret_with_stdout(
      "Round[10^8 {First[#], x /. Last[#]}] &[\
       Maximize[{(1 - x)/(Log[x^(-1)] + 1.), 0 <= x <= 1}, x]]",
    )
    .unwrap();
    assert_eq!(r.result, "{31784443, 31784443}");
    assert!(
      r.warnings.is_empty(),
      "unexpected messages: {:?}",
      r.warnings
    );
  }
}

mod find_minimum_two_starting_values {
  use super::*;

  #[test]
  fn a_non_differentiable_start_is_left_behind() {
    // `{x, x0, x1}` searched from x0 alone, where `Abs[BesselJ[1, x]]` is
    // 0 and flat, and reported the maximum 0. there.
    assert_eq!(
      interpret(
        "Round[10^6 {First[#], x /. Last[#]}] &[\
         FindMaximum[Abs[BesselJ[1, x]], {x, 0, 3.8317}]]"
      )
      .unwrap(),
      "{581865, 1841184}"
    );
    assert_eq!(
      interpret("FindMinimum[Abs[x - 0.3], {x, 0, 1}]").unwrap(),
      "{0., {x -> 0.3}}"
    );
  }
}

mod find_root_complex_newton_settles {
  use super::*;

  #[test]
  fn a_settled_complex_iterate_is_no_convergence_failure() {
    // The start is outside the real domain of Sqrt, so the search runs
    // complex; its residual noise never got under 1e-15 and it reported
    // FindRoot::cvmit at the root.
    let r = interpret_with_stdout(
      "Round[10^10 Re[qa /. FindRoot[-qa Cot[qa/2] == Sqrt[20. - qa^2], \
       {qa, 1.9 Pi}]]]",
    )
    .unwrap();
    assert_eq!(r.result, "40341412373");
    assert!(
      r.warnings.is_empty(),
      "unexpected messages: {:?}",
      r.warnings
    );
  }
}

mod series_of_unknown_functions {
  use super::*;

  #[test]
  fn a_series_times_an_x_dependent_factor_expands_the_factor() {
    // It stayed `SeriesData[…]*Derivative[2][f][x]`.
    assert_eq!(
      interpret("Series[f[x], {x, 0, 1}] Derivative[2][f][x]").unwrap(),
      "SeriesData[x, 0, {f[0]*Derivative[2][f][0], \
       Derivative[1][f][0]*Derivative[2][f][0] + f[0]*Derivative[3][f][0]}, 0, 2, 1]"
    );
    assert_eq!(
      interpret("Series[f[x], {x, 0, 3}] Sin[x]").unwrap(),
      "SeriesData[x, 0, {f[0], Derivative[1][f][0], -1/6*f[0] + Derivative[2][f][0]/2, \
       -1/6*Derivative[1][f][0] + Derivative[3][f][0]/6}, 1, 5, 1]"
    );
  }

  #[test]
  fn series_threads_over_a_list() {
    assert_eq!(
      interpret("Series[{Sin[x], Cos[x]}, {x, 0, 2}]").unwrap(),
      "{SeriesData[x, 0, {1}, 1, 3, 1], SeriesData[x, 0, {1, 0, -1/2}, 0, 3, 1]}"
    );
  }

  #[test]
  fn logical_expand_splits_a_series_equation_into_coefficients() {
    assert_eq!(
      interpret(
        "{LogicalExpand[Series[f[x], {x, 0, 2}] == 0], \
         LogicalExpand[Series[Sin[x], {x, 0, 4}] == x]}"
      )
      .unwrap(),
      "{f[0] == 0 && Derivative[1][f][0] == 0 && Derivative[2][f][0]/2 == 0, False}"
    );
  }

  #[test]
  fn derivative_values_are_unknowns_of_solve_and_nsolve() {
    assert_eq!(
      interpret(
        "Solve[12 + 2 Derivative[2][f][0] == 0 && \
         Derivative[2][f][0] + 2 Derivative[3][f][0] == 0]"
      )
      .unwrap(),
      "{{Derivative[2][f][0] -> -6, Derivative[3][f][0] -> 3}}"
    );
    assert_eq!(
      interpret(
        "NSolve[12. + 2. Derivative[2][f][0] == 0 && \
         Derivative[2][f][0] + 2. Derivative[3][f][0] == 0]"
      )
      .unwrap(),
      "{{Derivative[2][f][0] -> -6., Derivative[3][f][0] -> 3.}}"
    );
  }

  #[test]
  fn normal_of_a_machine_series_folds_its_zero_terms() {
    assert_eq!(
      interpret("Normal[SeriesData[x, 0, {2., 0., -3., 0.5}, 0, 4, 1]]")
        .unwrap(),
      "2. - 3.*x^2 + 0.5*x^3"
    );
  }
}

mod when_event_condition_list {
  use super::*;

  #[test]
  fn any_condition_of_a_list_fires_the_action() {
    // The list form was ignored, so the ball fell through the floor.
    assert_eq!(
      interpret(
        "s = NDSolveValue[{y[0] == 0, y'[0] == 0, y''[t] == -9.81, \
         WhenEvent[{y[t] == -20, y[t] == 10}, y'[t] -> -y'[t]]}, y, {t, 0, 5}]; \
         Round[10^4 {s[2.5], s[4.]}]"
      )
      .unwrap(),
      "{-116108, -73}"
    );
  }
}

mod inverse_laplace_time_shift {
  use super::*;

  #[test]
  fn a_delay_factor_shifts_and_switches_on_the_original() {
    assert_eq!(
      interpret(
        "{InverseLaplaceTransform[(s^(-1)*Exp[-(1.2*s)])/(2.2*s + 1), s, t], \
         InverseLaplaceTransform[Exp[-2 s]/(s (3 s + 1)), s, t], \
         InverseLaplaceTransform[Exp[-2 s]/s, s, t], \
         InverseLaplaceTransform[Exp[-s]/(s^2 + 1), s, t]}"
      )
      .unwrap(),
      "{(1. - 1.7253924734665358/E^(0.45454545454545453*t))*HeavisideTheta[-1.2 + t], \
       (1 - E^(2/3 - t/3))*HeavisideTheta[-2 + t], HeavisideTheta[-2 + t], \
       -(HeavisideTheta[-1 + t]*Sin[1 - t])}"
    );
  }
}

mod sum_reads_index_dependent_symbols {
  use super::*;

  #[test]
  fn a_symbol_whose_value_mentions_the_index() {
    // The symbol was left as a constant: Sum[r, {n, 1, 3}] gave 3*n^2.
    assert_eq!(
      interpret(
        "r = n^2; {Sum[r, {n, 1, 3}], Product[r, {n, 1, 3}], Sum[r, {n, 1, k}]}"
      )
      .unwrap(),
      "{14, 36, (k*(1 + k)*(1 + 2*k))/6}"
    );
  }

  #[test]
  fn a_symbol_mentioning_the_indices_of_a_multiple_sum() {
    // The symbols are replaced once for the whole call, not again for
    // every term of the enumerated grid.
    assert_eq!(
      interpret(
        "r = n^2 + m; {Sum[r, {n, 3}, {m, 2}], Product[r, {n, 3}, {m, 2}], \
         Sum[r, {n, 3}, {m, n}]}"
      )
      .unwrap(),
      "{37, 19800, 46}"
    );
  }

  #[test]
  fn a_multiple_sum_over_the_parts_of_a_matrix() {
    assert_eq!(
      interpret(
        "am = Table[Boole[Mod[i + j, 5] < 2], {i, 30}, {j, 30}]; \
         {Sum[am[[i, 3]]*am[[i, j]]*am[[3, j]], {i, 30}, {j, 30}], \
          Product[1 + am[[i, j]], {i, 4}, {j, 4}]}"
      )
      .unwrap(),
      "{108, 128}"
    );
  }
}

/// Piecewise integrands whose intervals end at parameters: each binding
/// pair of bounds gives one piece of the answer (wolframscript-verified).
mod integrate_piecewise_parametric_bounds {
  use super::*;

  #[test]
  fn interval_ends_at_parameters() {
    for (input, expected) in [
      (
        "Integrate[Piecewise[{{1, w - 2 <= u <= w - 1}}, 0], {u, -Infinity, Infinity}]",
        "1",
      ),
      (
        "Integrate[Piecewise[{{1, 0 <= u <= w}}, 0], {u, -Infinity, Infinity}]",
        "Piecewise[{{w, w > 0}}, 0]",
      ),
      (
        "Integrate[Piecewise[{{1, 0 <= u <= 1 && u <= w}}, 0], {u, -Infinity, Infinity}]",
        "Piecewise[{{1, w > 1}, {w, Inequality[0, Less, w, LessEqual, 1]}}, 0]",
      ),
      (
        "Integrate[Piecewise[{{1, 0 <= u <= 1 && w - 2 <= u <= w - 1}}, 0], {u, -Infinity, Infinity}]",
        "Piecewise[{{3 - w, Inequality[2, Less, w, Less, 3]}, {-1 + w, Inequality[1, Less, w, LessEqual, 2]}}, 0]",
      ),
      (
        "Integrate[Piecewise[{{u, 0 <= u <= w}}, 0], {u, -Infinity, Infinity}]",
        "Piecewise[{{w^2/2, w > 0}}, 0]",
      ),
      // The variable appearing linearly in a condition.
      (
        "Integrate[Piecewise[{{1, 0 <= -1 - u + w <= 1}}, 0], {u, -Infinity, Infinity}]",
        "1",
      ),
      (
        "Integrate[Piecewise[{{1, 2 u <= w}}, 0], {u, 0, 1}]",
        "Piecewise[{{1, w >= 2}, {w/2, Inequality[0, Less, w, Less, 2]}}, 0]",
      ),
      (
        "Integrate[Piecewise[{{1, w <= u}}, 0], {u, 0, 1}]",
        "Piecewise[{{1, w <= 0}, {1 - w, Inequality[0, Less, w, Less, 1]}}, 0]",
      ),
      (
        "Integrate[Piecewise[{{u, w <= u <= 2 w}}, 0], {u, 0, 1}]",
        "Piecewise[{{(3*w^2)/2, Inequality[0, Less, w, Less, 1/2]}, {(1 - w^2)/2, Inequality[1/2, LessEqual, w, Less, 1]}}, 0]",
      ),
    ] {
      assert_eq!(
        interpret(&format!("InputForm[{input}]")).unwrap(),
        format!("InputForm[{expected}]"),
        "{input}"
      );
    }
  }

  // A symbolic integration limit may be complex: the integral stays.
  #[test]
  fn symbolic_limit_stays_unevaluated() {
    let r = interpret_with_stdout(
      "Integrate[Piecewise[{{1, 0 <= u <= 1}}, 0], {u, 0, w}]",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "Integrate[Piecewise[{{1, 0 <= u <= 1}}, 0], {u, 0, w}]"
    );
    assert!(r.warnings.iter().any(|w| w.starts_with(
      "Integrate::pwrl: Unable to prove that integration limits {0, w} are real."
    )));
  }
}

/// Sum and Product bind their index dynamically, like Block: a nested
/// construct iterating over the same name keeps its own variable
/// (KuramotoModelForPhaseLockingOfCoupledOscillators).
mod sum_index_inside_nested_iterators {
  use super::*;

  #[test]
  fn inner_iterator_keeps_its_variable() {
    for (input, expected) in [
      ("Sum[Table[f[i], {i, 1, 2}][[i]], {i, 1, 2}]", "f[1] + f[2]"),
      (
        "Sum[Evaluate[Table[f[i], {i, 1, 2}]][[i]], {i, 1, 2}]",
        "f[1] + f[2]",
      ),
      (
        "Product[Table[f[i], {i, 1, 2}][[i]], {i, 1, 2}]",
        "f[1]*f[2]",
      ),
      ("Sum[Sum[i, {i, 1, 3}], {i, 1, 2}]", "12"),
      // The inner bound still reads the outer index.
      ("Sum[Sum[i, {i, 1, i}], {i, 1, 3}]", "10"),
      ("Sum[Sum[j, {j, 1, i}], {i, 1, 3}]", "10"),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}

mod d_piecewise {
  use super::*;

  // Polynomial inequalities in the variable alone cut the line into open
  // intervals, each with the derivative of its piece; the boundaries fall
  // to Indeterminate. All wolframscript-verified.
  #[test]
  fn univariate_conditions_split_into_intervals() {
    assert_eq!(
      interpret(
        "ToString[D[Piecewise[{{x, 0 <= x <= 1}}, x^2], x], InputForm]"
      )
      .unwrap(),
      "Piecewise[{{2*x, x < 0}, {1, Inequality[0, Less, x, Less, 1]}, {2*x, x > 1}}, Indeterminate]"
    );
    assert_eq!(
      interpret("ToString[D[Piecewise[{{x, x > 0}}, 0], x], InputForm]")
        .unwrap(),
      "Piecewise[{{0, x < 0}, {1, x > 0}}, Indeterminate]"
    );
    assert_eq!(
      interpret(
        "ToString[D[Piecewise[{{x, x > 2}, {x^3, x > 0}}, 1], x], InputForm]"
      )
      .unwrap(),
      "Piecewise[{{0, x < 0}, {3*x^2, Inequality[0, Less, x, Less, 2]}, {1, x > 2}}, Indeterminate]"
    );
    assert_eq!(
      interpret("ToString[D[Piecewise[{{x, x^2 < 2}}, 0], x], InputForm]")
        .unwrap(),
      "Piecewise[{{0, x < -Sqrt[2]}, {1, Inequality[-Sqrt[2], Less, x, Less, Sqrt[2]]}, {0, x > Sqrt[2]}}, Indeterminate]"
    );
    assert_eq!(interpret("D[Piecewise[{{1, x > 0}}, 1], x]").unwrap(), "0");
  }

  // Other conditions stay, as a difference against 0 led by a positive
  // term, and the default is differentiated too.
  #[test]
  fn other_conditions_are_kept() {
    assert_eq!(
      interpret("ToString[D[Piecewise[{{x, Sin[x] > 0}}, 0], x], InputForm]")
        .unwrap(),
      "Piecewise[{{1, Sin[x] > 0}}, 0]"
    );
    assert_eq!(
      interpret("ToString[D[Piecewise[{{x, E^x <= 2}}, x^2], x], InputForm]")
        .unwrap(),
      "Piecewise[{{1, E^x <= 2}}, 2*x]"
    );
    assert_eq!(
      interpret("ToString[D[Piecewise[{{x^2, x > a}}, 0], x], InputForm]")
        .unwrap(),
      "Piecewise[{{2*x, a - x < 0}}, 0]"
    );
    assert_eq!(
      interpret(
        "ToString[D[Piecewise[{{x^2, x >= a && x < b}}, 1], x], InputForm]"
      )
      .unwrap(),
      "Piecewise[{{2*x, a - x <= 0 && b - x > 0}}, 0]"
    );
    assert_eq!(
      interpret("ToString[D[Piecewise[{{x, x != 1}}, 0], x], InputForm]")
        .unwrap(),
      "Piecewise[{{1, x != 1}}, 0]"
    );
  }
}

// The series of a rational function about 0 divides the coefficient lists;
// the derivative path swelled exponentially with the order (a Molien series
// to x^40 never finished).
mod series_rational_function {
  use super::*;

  #[test]
  fn power_series_division() {
    for (input, expected) in [
      (
        "Normal[Series[(1 + x)/(1 - x - x^2), {x, 0, 6}]]",
        "1 + 2*x + 3*x^2 + 5*x^3 + 8*x^4 + 13*x^5 + 21*x^6",
      ),
      (
        "Normal[Series[1/(x (1 - x)), {x, 0, 2}]]",
        "1 + x^(-1) + x + x^2",
      ),
      (
        "CoefficientList[Normal[Series[(1 + x^30)/((1 - x^12) (1 - x^20)), \
         {x, 0, 40}]], x][[{1, 13, 21, 25, 31, 33, 37, 41}]]",
        "{1, 1, 1, 1, 1, 1, 1, 1}",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}

// D keeps the signs of the factors it produced: a rational coefficient is
// not canceled into the denominator (`(-1 + z)` for `(1 - z)`).
mod d_keeps_factor_signs {
  use super::*;

  #[test]
  fn numeric_denominator() {
    assert_eq!(interpret("D[(1 - z)^3/6, z]").unwrap(), "-1/2*(1 - z)^2");
    assert_eq!(
      interpret("D[x (1 - z)^3/6, z]").unwrap(),
      "-1/2*(x*(1 - z)^2)"
    );
  }

  #[test]
  fn nothing_to_cancel() {
    assert_eq!(interpret("D[Log[1 - z]/6, z]").unwrap(), "-1/6*1/(1 - z)");
    assert_eq!(
      interpret("D[Log[1 - z]^3/7, z]").unwrap(),
      "(-3*Log[1 - z]^2)/(7*(1 - z))"
    );
    assert_eq!(
      interpret("D[-Log[1 - z]^3/6, z]").unwrap(),
      "Log[1 - z]^2/(2*(1 - z))"
    );
  }
}

mod integrate_constant_multiples_and_odd_cosines {
  use super::*;

  // A constant multiple of a non-polynomial sum is integrated with the
  // constant distributed; a polynomial keeps it outside.
  #[test]
  fn constant_multiple_of_sum() {
    assert_eq!(
      interpret("Integrate[(3 Sin[x] - Cos[x])/10, x]").unwrap(),
      "(-3*Cos[x])/10 - Sin[x]/10"
    );
    assert_eq!(
      interpret("Integrate[2 (x + Sin[x]), x]").unwrap(),
      "x^2 - 2*Cos[x]"
    );
    assert_eq!(
      interpret("Integrate[a (Sin[x] + Cos[x]), x]").unwrap(),
      "-(a*Cos[x]) + a*Sin[x]"
    );
    assert_eq!(
      interpret("Integrate[C[1]/E^(3 x) + (-Cos[x] + 3 Sin[x])/10, x]")
        .unwrap(),
      "-1/3*C[1]/E^(3*x) - (3*Cos[x])/10 - Sin[x]/10"
    );
    assert_eq!(
      interpret("Integrate[(x + x^2)/2, x]").unwrap(),
      "(x^2/2 + x^3/3)/2"
    );
  }

  #[test]
  fn odd_cosine_power_is_polynomial_in_sine() {
    assert_eq!(
      interpret("Integrate[Cos[x]^5, x]").unwrap(),
      "Sin[x] - (2*Sin[x]^3)/3 + Sin[x]^5/5"
    );
    assert_eq!(
      interpret("Integrate[Cos[2 x]^3, x]").unwrap(),
      "Sin[2*x]/2 - Sin[2*x]^3/6"
    );
    assert_eq!(
      interpret("Integrate[Cos[b x]^3, x]").unwrap(),
      "Sin[b*x]/b - Sin[b*x]^3/(3*b)"
    );
    assert_eq!(
      interpret("Integrate[a Cos[x]^3, x]").unwrap(),
      "a*(Sin[x] - Sin[x]^3/3)"
    );
    // Odd sine powers keep the multiple-angle form.
    assert_eq!(
      interpret("Integrate[Sin[x]^3, x]").unwrap(),
      "(-3*Cos[x])/4 + Cos[3*x]/12"
    );
  }

  #[test]
  fn exponential_antiderivative_is_factored() {
    assert_eq!(
      interpret("Integrate[E^x (x^2 + 1), x]").unwrap(),
      "E^x*(3 - 2*x + x^2)"
    );
    assert_eq!(
      interpret("Integrate[E^(2 x) (x + 3), x]").unwrap(),
      "E^(2*x)*(5/4 + x/2)"
    );
  }

  // An exponent sum with negative terms puts them in the denominator.
  #[test]
  fn together_splits_exponent_with_negative_terms() {
    assert_eq!(
      interpret("Together[E^(1 - x) + 1]").unwrap(),
      "(E + E^x)/E^x"
    );
    assert_eq!(
      interpret("Together[E^(x - y) + 1]").unwrap(),
      "(E^x + E^y)/E^y"
    );
    assert_eq!(
      interpret("Together[2^(1 - x) + 1]").unwrap(),
      "(2 + 2^x)/2^x"
    );
    assert_eq!(
      interpret("Together[x^(a - 2 b) + 1]").unwrap(),
      "(x^a + x^(2*b))/x^(2*b)"
    );
    assert_eq!(
      interpret("Together[E^(x/2 - 1/2) + 1]").unwrap(),
      "(Sqrt[E] + E^(x/2))/Sqrt[E]"
    );
    assert_eq!(
      interpret("Together[5 c^(-1 + n) + d]").unwrap(),
      "(5*c^n + c*d)/c"
    );
  }

  #[test]
  fn together_pulls_out_common_exponential() {
    assert_eq!(
      interpret("Together[E^x/(1 + x) + E^x x]").unwrap(),
      "(E^x*(1 + x + x^2))/(1 + x)"
    );
    assert_eq!(
      interpret("Together[a E^(2 x) + b E^(2 x)/x]").unwrap(),
      "(E^(2*x)*(b + a*x))/x"
    );
  }
}

mod dsolve_wolfram_forms {
  use super::*;

  // Exact systems whose matrix has irrational eigenvalues are solved
  // exactly (they used to come out in machine numbers).
  #[test]
  fn irrational_eigenvalue_systems_stay_exact() {
    assert_eq!(
      interpret(
        "DSolve[{y'[x] == y[x] + 2 z[x], z'[x] == 3 y[x] + z[x]}, {y[x], z[x]}, x]"
      )
      .unwrap(),
      "{{y[x] -> (E^(x - Sqrt[6]*x)*(1 + E^(2*Sqrt[6]*x))*C[1])/2 + \
       (E^(x - Sqrt[6]*x)*(-1 + E^(2*Sqrt[6]*x))*C[2])/Sqrt[6], \
       z[x] -> (Sqrt[3/2]*E^(x - Sqrt[6]*x)*(-1 + E^(2*Sqrt[6]*x))*C[1])/2 + \
       (E^(x - Sqrt[6]*x)*(1 + E^(2*Sqrt[6]*x))*C[2])/2}}"
    );
    assert_eq!(
      interpret(
        "DSolveValue[{y'[x] == y[x] + z[x], z'[x] == y[x]}, {y[x], z[x]}, x]"
      )
      .unwrap(),
      "{(E^(x/2 - (Sqrt[5]*x)/2)*(5 - Sqrt[5] + 5*E^(Sqrt[5]*x) + \
       Sqrt[5]*E^(Sqrt[5]*x))*C[1])/10 + (E^(x/2 - (Sqrt[5]*x)/2)*\
       (-1 + E^(Sqrt[5]*x))*C[2])/Sqrt[5], (E^(x/2 - (Sqrt[5]*x)/2)*\
       (-1 + E^(Sqrt[5]*x))*C[1])/Sqrt[5] - (E^(x/2 - (Sqrt[5]*x)/2)*\
       (-5 - Sqrt[5] - 5*E^(Sqrt[5]*x) + Sqrt[5]*E^(Sqrt[5]*x))*C[2])/10}"
    );
  }

  // Without a y term the equation is first order in y'.
  #[test]
  fn reduction_of_order_without_unknown() {
    assert_eq!(
      interpret("DSolveValue[y''[x] + y'[x] == x^2, y[x], x]").unwrap(),
      "2*x - x^2 + x^3/3 - C[1]/E^x + C[2]"
    );
    assert_eq!(
      interpret("DSolveValue[y''[x] + 3 y'[x] == Sin[x], y[x], x]").unwrap(),
      "-1/3*C[1]/E^(3*x) + C[2] - (3*Cos[x])/10 - Sin[x]/10"
    );
  }

  // An exact equation a2 y'' + a1 y' + a0 y == 0 (a0 - a1' + a2'' == 0)
  // integrates once to a first-order one.
  #[test]
  fn exact_second_order_equation() {
    assert_eq!(
      interpret("DSolveValue[z''[x] == x z'[x] + z[x], z[x], x]").unwrap(),
      "E^(x^2/2)*C[2] + E^(x^2/2)*Sqrt[Pi/2]*C[1]*Erf[x/Sqrt[2]]"
    );
  }

  // Complex characteristic roots with a non-polynomial forcing keep the raw
  // variation-of-parameters form.
  #[test]
  fn variation_of_parameters_forms() {
    assert_eq!(
      interpret("DSolveValue[y''[x] + y[x] == Tan[x], y[x], x]").unwrap(),
      "-(ArcTanh[Sin[x]]*Cos[x]) + C[1]*Cos[x] + C[2]*Sin[x]"
    );
    assert_eq!(
      interpret("DSolveValue[y''[x] + y[x] == E^x, y[x], x]").unwrap(),
      "C[1]*Cos[x] + C[2]*Sin[x] + (E^x*(Cos[x]^2 + Sin[x]^2))/2"
    );
  }

  // A solution fixed by conditions, of any order, comes out as one
  // quotient.
  #[test]
  fn conditioned_solution_single_quotient() {
    assert_eq!(
      interpret("DSolve[{u[1] == 1, u[2] == 2, -2 u'[x]/u''[x] == x}, u, x]")
        .unwrap(),
      "{{u -> Function[{x}, (-2 + 3*x)/x]}}"
    );
    assert_eq!(
      interpret("DSolve[{u[1] == 1, u[2] == 2, -3 u'[x]/u''[x] == x}, u, x]")
        .unwrap(),
      "{{u -> Function[{x}, (-4 + 7*x^2)/(3*x^2)]}}"
    );
    assert_eq!(
      interpret(
        "DSolveValue[{y''[x] == y[x], y[0] == 1, y'[0] == 0}, y[x], x]"
      )
      .unwrap(),
      "(1 + E^(2*x))/(2*E^x)"
    );
    assert_eq!(
      interpret(
        "DSolveValue[{y''[x] == -y'[x]/x, y[1] == 1, y[2] == 3}, y[x], x]"
      )
      .unwrap(),
      "(Log[2] + 2*Log[x])/Log[2]"
    );
    assert_eq!(
      interpret(
        "DSolveValue[{y''[x] + 3 y'[x] + 2 y[x] == 0, y[0] == 1, y'[0] == 0}, y[x], x]"
      )
      .unwrap(),
      "(-1 + 2*E^x)/E^(2*x)"
    );
    assert_eq!(
      interpret("DSolve[{u[1] == 1, u[2] == 3, u''[x] == 2}, u, x]").unwrap(),
      "{{u -> Function[{x}, 1 - x + x^2]}}"
    );
  }

  // A first-order initial value problem comes out as one quotient.
  #[test]
  fn first_order_ivp_single_quotient() {
    assert_eq!(
      interpret(
        "DSolveValue[{y'[t] == 2 (3 - y[t] + Sin[t]), y[0] == 1}, y[t], t]"
      )
      .unwrap(),
      "-1/5*(8 - 15*E^(2*t) + 2*E^(2*t)*Cos[t] - 4*E^(2*t)*Sin[t])/E^(2*t)"
    );
    assert_eq!(
      interpret(
        "DSolveValue[{y'[t] == k (60 - y[t] + 15 Sin[2 Pi t]), y[0] == 50}, y[t], t]"
      )
      .unwrap(),
      "(5*(-2*k^2 + 12*E^(k*t)*k^2 + 6*k*Pi - 8*Pi^2 + 48*E^(k*t)*Pi^2 - \
       6*E^(k*t)*k*Pi*Cos[2*Pi*t] + 3*E^(k*t)*k^2*Sin[2*Pi*t]))/\
       (E^(k*t)*(k^2 + 4*Pi^2))"
    );
    assert_eq!(
      interpret("DSolveValue[{y'[t] == -y[t] + t, y[0] == a}, y[t], t]")
        .unwrap(),
      "(1 + a - E^t + E^t*t)/E^t"
    );
  }
}
#[test]
fn rational_integrals_with_square_free_cubic_and_quartic_denominators() {
  for (code, expected) in [
    (
      "Integrate[(2-4x)/(-1-4x-2x^2-2x^3),x]",
      "RootSum[1 + 4*#1 + 2*#1^2 + 2*#1^3 & , (-Log[x - #1] + 2*Log[x - #1]*#1)/(2 + 2*#1 + 3*#1^2) & ]",
    ),
    (
      "Integrate[1/(-4-2x^2-2x^3),x]",
      "-1/2*RootSum[2 + #1^2 + #1^3 & , Log[x - #1]/(2*#1 + 3*#1^2) & ]",
    ),
    (
      "Integrate[1/(1+x+x^3),x]",
      "RootSum[1 + #1 + #1^3 & , Log[x - #1]/(1 + 3*#1^2) & ]",
    ),
    (
      "Integrate[y/(1+y+y^3),y]",
      "RootSum[1 + #1 + #1^3 & , (Log[y - #1]*#1)/(1 + 3*#1^2) & ]",
    ),
    (
      "Integrate[1/(2+x+x^4),x]",
      "RootSum[2 + #1 + #1^4 & , Log[x - #1]/(1 + 4*#1^3) & ]",
    ),
    (
      "Integrate[(1+x^3)/(1+x+x^3),x]",
      "x - RootSum[1 + #1 + #1^3 & , (Log[x - #1]*#1)/(1 + 3*#1^2) & ]",
    ),
    ("Integrate[(1+3x^2)/(1+x+x^3),x]", "Log[1 + x + x^3]"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn rational_integrals_use_linear_denominator_substitution() {
  for (code, expected) in [
    (
      "Integrate[(-2x+4x^2)/(-1+4x),x]",
      "2*((-1 + 4*x)^2/64 - Log[-1 + 4*x]/32)",
    ),
    (
      "Integrate[(3x^2-2x)/(3x-1),x]",
      "(-1 + 3*x)^2/18 - Log[-1 + 3*x]/9",
    ),
    (
      "Integrate[(1+x^2)/(1+2x),x]",
      "(-3 - 4*x + 4*x^2 + 10*Log[1 + 2*x])/16",
    ),
    ("Integrate[x/(2x-1),x]", "(-1 + 2*x + Log[-1 + 2*x])/4"),
    (
      "Integrate[x^2/(2x-1),x]",
      "(-3 + 4*x + 4*x^2 + 2*Log[-1 + 2*x])/16",
    ),
    (
      "Integrate[x^3/(1+x),x]",
      "(11 + 6*x - 3*x^2 + 2*x^3 - 6*Log[1 + x])/6",
    ),
    ("Integrate[-2/(2x-1),x]", "-Log[1 - 2*x]"),
    ("Integrate[-3/(3x-2),x]", "-Log[2 - 3*x]"),
    ("Integrate[1/(2x-1),x]", "Log[-1 + 2*x]/2"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_reduce_quotient_powers_use_shared_power_identities() {
  for (code, expected) in [
    ("TrigReduce[Tan[x]^2]", "(1 - Cos[2*x])/(1 + Cos[2*x])"),
    (
      "TrigReduce[Tan[x]^3]",
      "(3*Sin[x] - Sin[3*x])/(3*Cos[x] + Cos[3*x])",
    ),
    ("TrigReduce[Cot[x]^2]", "(-1 - Cos[2*x])/(-1 + Cos[2*x])"),
    ("TrigReduce[Tanh[x]^2]", "(-1 + Cosh[2*x])/(1 + Cosh[2*x])"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn quadratic_integrals_normalize_shifted_radical_arguments() {
  for (code, expected) in [
    (
      "Integrate[1/(1+4x+2x^2),x]",
      "-(ArcTanh[Sqrt[2]*(1 + x)]/Sqrt[2])",
    ),
    (
      "Integrate[1/(3+4x+2x^2),x]",
      "ArcTan[Sqrt[2]*(1 + x)]/Sqrt[2]",
    ),
    (
      "Integrate[1/(1+6x+3x^2),x]",
      "-(ArcTanh[Sqrt[3/2]*(1 + x)]/Sqrt[6])",
    ),
    (
      "Integrate[1/(4+6x+3x^2),x]",
      "ArcTan[Sqrt[3]*(1 + x)]/Sqrt[3]",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_to_exp_expands_shifted_phases_and_transformed_sums() {
  for (code, expected) in [
    (
      "TrigToExp[Sin[x+y]]",
      "I/2*E^(-I*x - I*y) - I/2*E^(I*x + I*y)",
    ),
    ("TrigToExp[Cos[x+y]]", "E^(-I*x - I*y)/2 + E^(I*x + I*y)/2"),
    (
      "TrigToExp[Tan[x+y]]",
      "(I*(E^(-I*x - I*y) - E^(I*x + I*y)))/(E^(-I*x - I*y) + E^(I*x + I*y))",
    ),
    (
      "TrigToExp[Cot[x+y]]",
      "(-I*(E^(-I*x - I*y) + E^(I*x + I*y)))/(E^(-I*x - I*y) - E^(I*x + I*y))",
    ),
    ("TrigToExp[Sec[x+y]]", "2/(E^(-I*x - I*y) + E^(I*x + I*y))"),
    (
      "TrigToExp[Csc[x+y]]",
      "(-2*I)/(E^(-I*x - I*y) - E^(I*x + I*y))",
    ),
    (
      "TrigToExp[Cos[2x]+Tan[x+y]]",
      "1/(2*E^((2*I)*x)) + E^((2*I)*x)/2 + (I*E^(-I*x - I*y))/(E^(-I*x - I*y) + E^(I*x + I*y)) - (I*E^(I*x + I*y))/(E^(-I*x - I*y) + E^(I*x + I*y))",
    ),
    (
      "TrigToExp[Tan[x]+z]",
      "I/(E^(I*x)*(E^(-I*x) + E^(I*x))) - (I*E^(I*x))/(E^(-I*x) + E^(I*x)) + z",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn rational_integrals_cancel_polynomial_content_and_expand_residue_denominators()
 {
  for (code, expected) in [
    ("Integrate[x^3/(4x^2-x^3),x]", "-x - 4*Log[4 - x]"),
    ("Integrate[x^4/(6x^3-x^4),x]", "-x - 6*Log[6 - x]"),
    ("Integrate[(x+1)^2/((x+1)*(x+2)),x]", "x - Log[2 + x]"),
    (
      "Integrate[(-3-2x+4x^2-5x^3)/(1+4x^2-x^3),x]",
      "5*x + 2*RootSum[-1 - 4*#1^2 + #1^3 & , (4*Log[x - #1] + Log[x - #1]*#1 + 8*Log[x - #1]*#1^2)/(-8*#1 + 3*#1^2) & ]",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn polynomial_products_integrate_collected_coefficients() {
  for (code, expected) in [
    ("Integrate[x*(x+y),x]", "x^3/3 + (x^2*y)/2"),
    ("Integrate[x*(x+2),x]", "x^2 + x^3/3"),
    ("Integrate[(x+y)*x^2,x]", "x^4/4 + (x^3*y)/3"),
    (
      "Integrate[(x+y)*(x+z),x]",
      "x^3/3 + x*y*z + (x^2*(y + z))/2",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn rational_integrals_share_nonmonic_quadratic_partial_fractions() {
  for (code, expected) in [
    (
      "Integrate[(2+5x)/((x-1)*(3x^2+2x+4)),x]",
      "(17*ArcTan[(1 + 3*x)/Sqrt[11]])/(9*Sqrt[11]) + (7*Log[1 - x])/9 - (7*Log[4 + 2*x + 3*x^2])/18",
    ),
    (
      "Integrate[(4+3x)/(5x+4x^2+2x^3),x]",
      "(7*ArcTan[Sqrt[2/3]*(1 + x)])/(5*Sqrt[6]) + (4*Log[x])/5 - (2*Log[5 + 4*x + 2*x^2])/5",
    ),
    (
      "Integrate[1/(x+4x^2+2x^3),x]",
      "Sqrt[2]*ArcTanh[Sqrt[2]*(1 + x)] + Log[x] - Log[1 + 4*x + 2*x^2]/2",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn rational_integrals_normalize_polynomial_log_arguments() {
  for (code, expected) in [
    ("Integrate[x/(4+4x^2),x]", "Log[1 + x^2]/8"),
    ("Integrate[x/(6+4x^2),x]", "Log[3 + 2*x^2]/8"),
    ("Integrate[x/(-6+4x^2),x]", "Log[-3 + 2*x^2]/8"),
    ("Integrate[x^2/(3+3x^3),x]", "Log[1 + x^3]/9"),
    (
      "Integrate[(1+x)/(-5+x+x^2),x]",
      "-(ArcTanh[(1 + 2*x)/Sqrt[21]]/Sqrt[21]) + Log[5 - x - x^2]/2",
    ),
    (
      "Integrate[(1+2x)/(-5+4x+4x^2),x]",
      "Log[-5 + 4*x + 4*x^2]/4",
    ),
    ("Integrate[1/(4+2x),x]", "Log[4 + 2*x]/2"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn linear_rational_integrals_preserve_logarithm_sign_conventions() {
  for (code, expected) in [
    (
      "Integrate[a*x/(2x-3),x]",
      "(a*(-3 + 2*x + 3*Log[-3 + 2*x]))/4",
    ),
    (
      "Integrate[(-5+3x-x^2)/(-2+5x),x]",
      "(-48 + 130*x - 25*x^2 - 198*Log[2 - 5*x])/250",
    ),
    (
      "Integrate[(5-3x+x^2)/(-2+5x),x]",
      "(48 - 130*x + 25*x^2 + 198*Log[-2 + 5*x])/250",
    ),
    ("Integrate[-x/(2x-3),x]", "(3 - 2*x - 3*Log[3 - 2*x])/4"),
    (
      "Integrate[-x^2/(2x-3),x]",
      "(27 - 12*x - 4*x^2 - 18*Log[3 - 2*x])/16",
    ),
    (
      "Integrate[-x^3/(2x-3),x]",
      "(297 - 108*x - 36*x^2 - 16*x^3 - 162*Log[3 - 2*x])/96",
    ),
    (
      "Integrate[(10-x^2)/(2x-3),x]",
      "(27 - 12*x - 4*x^2 + 62*Log[-3 + 2*x])/16",
    ),
    ("Integrate[-x/(x-2),x]", "-x - 2*Log[-2 + x]"),
    ("Integrate[x/(x-3),x]", "x + 3*Log[-3 + x]"),
    ("Integrate[(1-x)/(x-2),x]", "-x - Log[-2 + x]"),
    ("Integrate[x/(2-x),x]", "-x - 2*Log[2 - x]"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn polynomial_product_integrals_preserve_external_constants() {
  for (code, expected) in [
    ("Integrate[y*x*(x+y),x]", "y*(x^3/3 + (x^2*y)/2)"),
    ("Integrate[2*x*(x+y),x]", "2*(x^3/3 + (x^2*y)/2)"),
    ("Integrate[a*b*x*(x+a),x]", "a*b*((a*x^2)/2 + x^3/3)"),
    ("Integrate[-2*x*(x+y),x]", "-2*(x^3/3 + (x^2*y)/2)"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn tangent_products_use_rational_substitution_for_commensurate_frequencies() {
  for (code, expected) in [
    ("Integrate[Tan[x]*Tan[2*x],x]", "-x + ArcTanh[Tan[x]]"),
    (
      "Integrate[Tan[x]*Tan[3*x],x]",
      "-x + (2*ArcTanh[Sqrt[3]*Tan[x]])/(3*Sqrt[3]) + Tan[x]/3",
    ),
    (
      "Integrate[Tan[2*x]*Tan[6*x],x]",
      "-x + ArcTanh[Sqrt[3]*Tan[2*x]]/(3*Sqrt[3]) + Tan[2*x]/6",
    ),
    (
      "Integrate[Tan[x/2]*Tan[3*x/2],x]",
      "-x + (4*ArcTanh[Sqrt[3]*Tan[x/2]])/(3*Sqrt[3]) + (2*Tan[x/2])/3",
    ),
    (
      "Integrate[Tan[a*x]*Tan[3*a*x],x]",
      "-x + (2*ArcTanh[Sqrt[3]*Tan[a*x]])/(3*Sqrt[3]*a) + Tan[a*x]/(3*a)",
    ),
    (
      "Integrate[Tan[3*x]*Tan[9*x],x]",
      "-x + (2*ArcTanh[Sqrt[3]*Tan[3*x]])/(9*Sqrt[3]) + Tan[3*x]/9",
    ),
    ("Integrate[Tan[2*x]*Tan[4*x],x]", "-x + ArcTanh[Tan[2*x]]/2"),
    (
      "Integrate[Tan[2*x]*Tan[3*x],x]",
      "-x - ArcTanh[Tan[x]] + (2*ArcTanh[Sqrt[3]*Tan[x]])/Sqrt[3]",
    ),
    (
      "Integrate[Cos[3*x]-Cos[x*y]+Tan[x]*Tan[3*x],x]",
      "-x + (2*ArcTanh[Sqrt[3]*Tan[x]])/(3*Sqrt[3]) + Sin[3*x]/3 - Sin[x*y]/y + Tan[x]/3",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_to_exp_expands_isolated_trigonometric_squares() {
  for (code, expected) in [
    (
      "TrigToExp[Sin[x*y]^2]",
      "1/2 - 1/(4*E^((2*I)*x*y)) - E^((2*I)*x*y)/4",
    ),
    (
      "TrigToExp[Cos[x+y]^2]",
      "1/2 + E^((-2*I)*x - (2*I)*y)/4 + E^((2*I)*x + (2*I)*y)/4",
    ),
    (
      "TrigToExp[a*Sin[x]^2]",
      "a/2 - a/(4*E^((2*I)*x)) - (a*E^((2*I)*x))/4",
    ),
    ("TrigToExp[Sinh[x]^2]", "-1/2 + 1/(4*E^(2*x)) + E^(2*x)/4"),
    ("TrigToExp[Cosh[x]^2]", "1/2 + 1/(4*E^(2*x)) + E^(2*x)/4"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_to_exp_preserves_opaque_function_arguments() {
  for (code, expected) in [
    ("TrigToExp[f[Sin[x]^2]]", "f[Sin[x]^2]"),
    ("TrigToExp[g[Sin[x],Cos[x]]]", "g[Sin[x], Cos[x]]"),
    (
      "TrigToExp[f[Sin[x]]+Cos[y]]",
      "1/(2*E^(I*y)) + E^(I*y)/2 + f[Sin[x]]",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_to_exp_extracts_coefficients_from_higher_powers() {
  for (code, expected) in [
    ("TrigToExp[Cos[x]^3]", "(E^(-I*x) + E^(I*x))^3/8"),
    ("TrigToExp[Cos[x]^4]", "(E^(-I*x) + E^(I*x))^4/16"),
    ("TrigToExp[Sin[x]^3]", "(-1/8*I)*(E^(-I*x) - E^(I*x))^3"),
    ("TrigToExp[Sin[x]^5]", "I/32*(E^(-I*x) - E^(I*x))^5"),
    ("TrigToExp[Sinh[x]^3]", "(-E^(-x) + E^x)^3/8"),
    ("TrigToExp[Cosh[x]^3]", "(E^(-x) + E^x)^3/8"),
    (
      "TrigToExp[-Cos[x+y]-Cos[x+y]^3]",
      "(-7*E^(-I*x - I*y))/8 - (7*E^(I*x + I*y))/8 - E^((-3*I)*x - (3*I)*y)/8 - E^((3*I)*x + (3*I)*y)/8",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_to_exp_distributes_scalar_single_function_products() {
  for (code, expected) in [
    ("TrigToExp[x*Cos[x]]", "x/(2*E^(I*x)) + (E^(I*x)*x)/2"),
    ("TrigToExp[a*Sin[x]]", "(I/2*a)/E^(I*x) - I/2*a*E^(I*x)"),
    ("TrigToExp[a*Sinh[x]]", "-1/2*a/E^x + (a*E^x)/2"),
    ("TrigToExp[a*Cosh[x]]", "a/(2*E^x) + (a*E^x)/2"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn integrate_powered_and_multiple_sine_cosine_factors() {
  for (code, expected) in [
    (
      "Integrate[Sin[x]*Cos[2*x]^2,x]",
      "-1/2*Cos[x] + Cos[3*x]/12 - Cos[5*x]/20",
    ),
    (
      "Integrate[Cos[x]*Cos[2*x]^2,x]",
      "Sin[x]/2 + Sin[3*x]/12 + Sin[5*x]/20",
    ),
    (
      "Integrate[Sin[2*x]^2*Cos[3*x],x]",
      "-1/4*Sin[x] + Sin[3*x]/6 - Sin[7*x]/28",
    ),
    (
      "Integrate[Cos[x]*Cos[2*x]*Cos[3*x],x]",
      "x/4 + Sin[2*x]/8 + Sin[4*x]/16 + Sin[6*x]/24",
    ),
    (
      "Integrate[Cos[x]^2*Cos[2*x],x]",
      "x/4 + Sin[2*x]/4 + Sin[4*x]/16",
    ),
    (
      "Simplify[TrigReduce[D[Integrate[Cos[x+y]*Cos[x*y]^2,x],x]-Cos[x+y]*Cos[x*y]^2]]",
      "0",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_to_exp_preserves_grouped_products_and_powered_quotients() {
  for (code, expected) in [
    (
      "TrigToExp[1-Tan[x]^3]",
      "1 + (I*(E^(-I*x) - E^(I*x))^3)/(E^(-I*x) + E^(I*x))^3",
    ),
    (
      "TrigToExp[Tan[3*x]-Tan[x*y]^3]",
      "(I*(E^((-3*I)*x) - E^((3*I)*x)))/(E^((-3*I)*x) + E^((3*I)*x)) + (I*(E^(-I*x*y) - E^(I*x*y))^3)/(E^(-I*x*y) + E^(I*x*y))^3",
    ),
    (
      "TrigToExp[Cos[x]+Tan[y]^2]",
      "(E^(-I*x) + E^(I*x))/2 - (E^(-I*y) - E^(I*y))^2/(E^(-I*y) + E^(I*y))^2",
    ),
    (
      "TrigToExp[Cos[x]+Sin[y]*Tan[z]]",
      "(E^(-I*x) + E^(I*x))/2 - ((E^(-I*y) - E^(I*y))*(E^(-I*z) - E^(I*z)))/(2*(E^(-I*z) + E^(I*z)))",
    ),
    (
      "TrigToExp[Sin[x]^2*Cos[y]]",
      "-1/8*((E^(-I*x) - E^(I*x))^2*(E^(-I*y) + E^(I*y)))",
    ),
    (
      "TrigToExp[Cos[x]+Sin[y]*Cos[z]]",
      "(E^(-I*x) + E^(I*x))/2 + I/4*(E^(-I*y) - E^(I*y))*(E^(-I*z) + E^(I*z))",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_to_exp_nested_power_product_matches_oracle_symbolically() {
  assert_eq!(interpret("Expand[TrigToExp[(Sin[x]^3-Tan[x+y]^2)*Sin[2*x]^2*Tan[x*y]]-((-I/4)*(E^(-2I*x)-E^(2I*x))^2*(E^(-I*x*y)-E^(I*x*y))*((-I/8)*(E^(-I*x)-E^(I*x))^3+(E^(-I*x-I*y)-E^(I*x+I*y))^2/(E^(-I*x-I*y)+E^(I*x+I*y))^2)/(E^(-I*x*y)+E^(I*x*y)))]").unwrap(), "0");
}

#[test]
fn log_derivative_integrals_normalize_negative_polynomial_content() {
  for (code, expected) in [
    ("Integrate[x/(-5-5*x^2),x]", "-1/10*Log[1 + x^2]"),
    ("Integrate[x/(-1-x^2),x]", "-1/2*Log[1 + x^2]"),
    ("Integrate[x/(-3-2*x^2),x]", "-1/4*Log[3 + 2*x^2]"),
    ("Integrate[(1-2*x)/(-1+x-x^2),x]", "Log[1 - x + x^2]"),
    ("Integrate[x^2/(-1-x^3),x]", "-1/3*Log[1 + x^3]"),
    ("Integrate[x^3/(-1-x^4),x]", "-1/4*Log[1 + x^4]"),
    ("Integrate[x/(1-x^2),x]", "-1/2*Log[1 - x^2]"),
    ("Integrate[x/(-1+x^2),x]", "Log[-1 + x^2]/2"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_to_exp_keeps_higher_powers_grouped_in_sums() {
  for (code, expected) in [
    ("TrigToExp[1-Sin[x]^3]", "1 + I/8*(E^(-I*x) - E^(I*x))^3"),
    ("TrigToExp[Sinh[x]^3+1]", "1 + (-E^(-x) + E^x)^3/8"),
    (
      "TrigToExp[Cosh[x]^4+Sin[y]]",
      "(E^(-x) + E^x)^4/16 + I/2*(E^(-I*y) - E^(I*y))",
    ),
    (
      "TrigToExp[Sin[x]^2+Cos[y]^3]",
      "-1/4*(E^(-I*x) - E^(I*x))^2 + (E^(-I*y) + E^(I*y))^3/8",
    ),
    (
      "TrigToExp[Sin[x]^4+Cos[y]]",
      "(E^(-I*x) - E^(I*x))^4/16 + (E^(-I*y) + E^(I*y))/2",
    ),
    (
      "TrigToExp[Tan[2*x]-Sin[x]^3]",
      "I/8*(E^(-I*x) - E^(I*x))^3 + (I*(E^((-2*I)*x) - E^((2*I)*x)))/(E^((-2*I)*x) + E^((2*I)*x))",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_to_exp_combines_overlapping_harmonics_of_small_powers() {
  for (code, expected) in [
    (
      "TrigToExp[Cos[x]+Cos[x]^3]",
      "7/(8*E^(I*x)) + (7*E^(I*x))/8 + 1/(8*E^((3*I)*x)) + E^((3*I)*x)/8",
    ),
    (
      "TrigToExp[Sin[x]^4+Cos[x]^2]",
      "7/8 + 1/(16*E^((4*I)*x)) + E^((4*I)*x)/16",
    ),
    (
      "TrigToExp[Cos[2*x]+Sin[x]^4]",
      "3/8 + 1/(4*E^((2*I)*x)) + E^((2*I)*x)/4 + 1/(16*E^((4*I)*x)) + E^((4*I)*x)/16",
    ),
    (
      "TrigToExp[Cos[x]+Sin[x]^5]",
      "I/32*(E^(-I*x) - E^(I*x))^5 + (E^(-I*x) + E^(I*x))/2",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_reduce_extracts_numeric_content_from_reduced_numerators() {
  for (code, expected) in [
    (
      "TrigReduce[2*Tan[2]^3]",
      "(2*(3*Sin[2] - Sin[6]))/(3*Cos[2] + Cos[6])",
    ),
    (
      "TrigReduce[-3*Tan[x]^3]",
      "(-3*(3*Sin[x] - Sin[3*x]))/(3*Cos[x] + Cos[3*x])",
    ),
    (
      "TrigReduce[(2/3)*Tan[x]^3]",
      "(2*(3*Sin[x] - Sin[3*x]))/(3*(3*Cos[x] + Cos[3*x]))",
    ),
    (
      "TrigReduce[2*Tan[x]^2]",
      "(-2*(-1 + Cos[2*x]))/(1 + Cos[2*x])",
    ),
    (
      "TrigReduce[2*Cot[x]^3]",
      "(2*(3*Cos[x] + Cos[3*x]))/(3*Sin[x] - Sin[3*x])",
    ),
    (
      "TrigReduce[2*Tanh[x]^3]",
      "(-2*(3*Sinh[x] - Sinh[3*x]))/(3*Cosh[x] + Cosh[3*x])",
    ),
    ("TrigReduce[2*Sin[x]^3]", "(3*Sin[x] - Sin[3*x])/2"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

/// Regression: powers whose 2^n or binomial coefficients overflow machine
/// integers panicked.
#[test]
fn trig_reduce_large_powers() {
  assert_eq!(
    interpret("Denominator[TrigReduce[Cos[x]^73]]").unwrap(),
    "4722366482869645213696"
  );
  for f in ["Cos[x]^200", "Sin[x]^131", "Sinh[x]^130"] {
    assert_eq!(
      interpret(&format!("Expand[TrigToExp[TrigReduce[{f}] - {f}]]")).unwrap(),
      "0",
      "{f}"
    );
  }
}

#[test]
fn trig_reduce_normalizes_cotangent_power_denominator_signs() {
  for (code, expected) in [
    (
      "TrigReduce[Cot[x]^3]",
      "(3*Cos[x] + Cos[3*x])/(3*Sin[x] - Sin[3*x])",
    ),
    (
      "TrigReduce[Coth[x]^3]",
      "(-3*Cosh[x] - Cosh[3*x])/(3*Sinh[x] - Sinh[3*x])",
    ),
    (
      "TrigReduce[2*Coth[x]^3]",
      "(-2*(3*Cosh[x] + Cosh[3*x]))/(3*Sinh[x] - Sinh[3*x])",
    ),
    (
      "TrigReduce[2*Coth[x]^2]",
      "(2*(1 + Cosh[2*x]))/(-1 + Cosh[2*x])",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn linear_rational_substitution_orients_content_and_logarithms() {
  for (code, expected) in [
    (
      "Integrate[(4+4*x)/(4-5*x),x]",
      "(-4*(-4 + 5*x + 9*Log[4 - 5*x]))/25",
    ),
    (
      "Integrate[(2+2*x)/(4-5*x),x]",
      "(-2*(-4 + 5*x + 9*Log[4 - 5*x]))/25",
    ),
    (
      "Integrate[(-2-2*x)/(4-5*x),x]",
      "(2*(-4 + 5*x + 9*Log[-4 + 5*x]))/25",
    ),
    (
      "Integrate[(2+2*x)/(-4-5*x),x]",
      "(-2*(4 + 5*x + Log[4 + 5*x]))/25",
    ),
    (
      "Integrate[(-2-2*x)/(-4-5*x),x]",
      "(2*(4 + 5*x + Log[4 + 5*x]))/25",
    ),
    (
      "Integrate[(1+x)/(-4-5*x),x]",
      "(-4 - 5*x - Log[4 + 5*x])/25",
    ),
    (
      "Integrate[(2+2*x)/(4+5*x),x]",
      "(2*(4 + 5*x + Log[4 + 5*x]))/25",
    ),
    (
      "Integrate[(2+2*x)/(-4+5*x),x]",
      "(2*(-4 + 5*x + 9*Log[-4 + 5*x]))/25",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_expand_reduces_powers_with_shared_variable_terms() {
  for (code, expected) in [
    (
      "TrigExpand[x+Sin[x]^3]",
      "x + (3*Sin[x])/4 - (3*Cos[x]^2*Sin[x])/4 + Sin[x]^3/4",
    ),
    (
      "TrigExpand[x^2+Sin[x]^3]",
      "x^2 + (3*Sin[x])/4 - (3*Cos[x]^2*Sin[x])/4 + Sin[x]^3/4",
    ),
    (
      "TrigExpand[f[x]+Sin[x]^3]",
      "f[x] + (3*Sin[x])/4 - (3*Cos[x]^2*Sin[x])/4 + Sin[x]^3/4",
    ),
    (
      "TrigExpand[x*Sin[x]^3]",
      "(3*x*Sin[x])/4 - (3*x*Cos[x]^2*Sin[x])/4 + (x*Sin[x]^3)/4",
    ),
    (
      "TrigExpand[x+Sin[x]^2]",
      "1/2 + x - Cos[x]^2/2 + Sin[x]^2/2",
    ),
    (
      "TrigExpand[x*Tan[x]^2]",
      "-1/2*x + (x*Sec[x]^2)/2 + (x*Tan[x]^2)/2",
    ),
    ("TrigExpand[y+Sin[x]^3]", "y + Sin[x]^3"),
    ("TrigExpand[2+Sin[x]^3]", "2 + Sin[x]^3"),
    ("TrigExpand[Sin[x]^3]", "Sin[x]^3"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn scaled_linear_poles_choose_wolfram_logarithm_signs() {
  for offset in [1, 3, 7] {
    for coefficient in [-3, -1, 1, 2, 5] {
      let code = format!("Integrate[{coefficient}/({offset}-x),x]");
      let expected = if coefficient == 1 {
        format!("-Log[{offset} - x]")
      } else if coefficient == -1 {
        format!("Log[-{offset} + x]")
      } else {
        format!("{}*Log[-{offset} + x]", -coefficient)
      };
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }
}

#[test]
fn trig_reduce_orders_multivariate_angles_with_negative_product_terms() {
  assert_eq!(
    interpret("TrigReduce[Sin[x*y]*Tan[x]^2]").unwrap(),
    "(2*Sin[x*y] + Sin[2*x - x*y] - Sin[2*x + x*y])/(2*(1 + Cos[2*x]))"
  );
}

#[test]
fn trig_to_exp_expands_monomials_times_one_transformed_sum() {
  for (code, expected) in [
    (
      "TrigToExp[x*y*(x+Sin[x])]",
      "(I/2*x*y)/E^(I*x) - I/2*E^(I*x)*x*y + x^2*y",
    ),
    (
      "TrigToExp[x*(y+Sin[x])]",
      "(I/2*x)/E^(I*x) - I/2*E^(I*x)*x + x*y",
    ),
    (
      "TrigToExp[x*(y+Cos[x])]",
      "x/(2*E^(I*x)) + (E^(I*x)*x)/2 + x*y",
    ),
    (
      "TrigToExp[x*(y+Sin[x]^2)]",
      "x/2 - x/(4*E^((2*I)*x)) - (E^((2*I)*x)*x)/4 + x*y",
    ),
    (
      "TrigToExp[x*(y+Sin[x]^3)]",
      "x*((-1/8*I)*(E^(-I*x) - E^(I*x))^3 + y)",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_expand_preserves_denominator_powers_from_quotients() {
  for (code, expected) in [
    (
      "TrigExpand[Tan[2*x]^3]",
      "(3*Cos[x]*Sin[x])/(2*(Cos[x]^2 - Sin[x]^2)^3) - (3*Cos[x]^5*Sin[x])/(2*(Cos[x]^2 - Sin[x]^2)^3) + (5*Cos[x]^3*Sin[x]^3)/(Cos[x]^2 - Sin[x]^2)^3 - (3*Cos[x]*Sin[x]^5)/(2*(Cos[x]^2 - Sin[x]^2)^3)",
    ),
    (
      "TrigExpand[Tanh[2*x]^3]",
      "(-3*Cosh[x]*Sinh[x])/(2*(Cosh[x]^2 + Sinh[x]^2)^3) + (3*Cosh[x]^5*Sinh[x])/(2*(Cosh[x]^2 + Sinh[x]^2)^3) + (5*Cosh[x]^3*Sinh[x]^3)/(Cosh[x]^2 + Sinh[x]^2)^3 + (3*Cosh[x]*Sinh[x]^5)/(2*(Cosh[x]^2 + Sinh[x]^2)^3)",
    ),
    (
      "TrigExpand[Cot[2*x]^3]",
      "(-15*Cot[x])/32 + Cot[x]^3/32 + (3*Csc[x]^3*Sec[x])/32 - (3*Csc[x]*Sec[x]^3)/32 + (15*Tan[x])/32 - Tan[x]^3/32",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
  for degree in [3, 4, 5] {
    for angle in ["2*x", "3*x", "x+y"] {
      let code = format!("TrigExpand[Tan[{angle}]^{degree}]");
      let result = interpret(&code).unwrap();
      let denominator =
        interpret(&format!("TrigExpand[Cos[{angle}]]")).unwrap();
      assert!(
        result.contains(&format!("({denominator})^{degree}")),
        "{code}: {result}"
      );
    }
  }
  // Explicit harmonic sums must not acquire an input quotient's power.
  let direct = interpret("TrigExpand[1/(3*Cos[2*x]+Cos[6*x])]").unwrap();
  assert!(!direct.contains("(Cos[x]^2 - Sin[x]^2)^3"));
}

#[test]
fn simplify_combines_distinct_trig_harmonics_before_square_reduction() {
  for function in ["Simplify", "FullSimplify"] {
    for (body, expected) in [
      ("Cos[2*x]+Sin[x]^2", "Cos[x]^2"),
      ("Cos[4*x]+Sin[2*x]^2", "Cos[2*x]^2"),
      ("Cos[2*(x+y)]+Sin[x+y]^2", "Cos[x + y]^2"),
      ("Cos[2*x]-Cos[x]^2", "-Sin[x]^2"),
    ] {
      let code = format!("{function}[{body}]");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }
}

#[test]
fn trig_to_exp_combines_harmonics_beside_separate_tangent_terms() {
  for (code, expected) in [
    (
      "TrigToExp[Cos[x+y]^3+Tan[x*y]-Sin[x+y]^3]",
      "(3/8 - (3*I)/8)*E^(-I*x - I*y) + (3/8 + (3*I)/8)*E^(I*x + I*y) + (1/8 + I/8)*E^((-3*I)*x - (3*I)*y) + (1/8 - I/8)*E^((3*I)*x + (3*I)*y) + I/(E^(I*x*y)*(E^(-I*x*y) + E^(I*x*y))) - (I*E^(I*x*y))/(E^(-I*x*y) + E^(I*x*y))",
    ),
    (
      "TrigToExp[Sin[x]^3+Cos[x]^3+Tan[y]]",
      "(3/8 + (3*I)/8)/E^(I*x) + (3/8 - (3*I)/8)*E^(I*x) + (1/8 - I/8)/E^((3*I)*x) + (1/8 + I/8)*E^((3*I)*x) + I/(E^(I*y)*(E^(-I*y) + E^(I*y))) - (I*E^(I*y))/(E^(-I*y) + E^(I*y))",
    ),
    (
      "TrigToExp[Sin[x]^3+Tan[y]]",
      "(-1/8*I)*(E^(-I*x) - E^(I*x))^3 + (I*(E^(-I*y) - E^(I*y)))/(E^(-I*y) + E^(I*y))",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn monomial_denominator_integrals_use_canonical_simple_pole_logs() {
  assert_eq!(
    interpret("Integrate[(-5+x-5*x^2)/(-4*x^2),x]").unwrap(),
    "(-5/x + 5*x - Log[x])/4"
  );
  assert_eq!(
    interpret("Integrate[(1+x+x^2)/x^2,x]").unwrap(),
    "-x^(-1) + x + Log[x]"
  );
  for degree in [2, 3, 4, 7] {
    for coefficient in [-5, 1, 3] {
      let body = format!(
        "(1+2*x^{}+x^{})/({coefficient}*x^{degree})",
        degree - 1,
        degree + 1
      );
      let primitive = interpret(&format!("Integrate[{body},x]")).unwrap();
      assert!(primitive.contains("Log[x]"), "{body}: {primitive}");
      assert!(!primitive.contains("Log[x^"), "{body}: {primitive}");
      assert_eq!(
        interpret(&format!("Simplify[D[{primitive},x]-({body})]")).unwrap(),
        "0",
        "{body}"
      );
    }
  }
}

#[test]
fn trig_to_exp_combines_matching_harmonics_in_distributed_products() {
  for (code, expected) in [
    (
      "TrigToExp[(Sin[3*x]^2+Cos[x]^2)*Cos[x]]",
      "5/(8*E^(I*x)) + (5*E^(I*x))/8 + 1/(8*E^((3*I)*x)) + E^((3*I)*x)/8 - 1/(8*E^((5*I)*x)) - E^((5*I)*x)/8 - 1/(8*E^((7*I)*x)) - E^((7*I)*x)/8",
    ),
    (
      "TrigToExp[(Sin[x]+Cos[x])*Cos[x]]",
      "1/2 + (1/4 + I/4)/E^((2*I)*x) + (1/4 - I/4)*E^((2*I)*x)",
    ),
    (
      "TrigToExp[(1+x)*Cos[x]]",
      "((E^(-I*x) + E^(I*x))*(1 + x))/2",
    ),
    (
      "TrigToExp[(Sin[3*x]^2+Cos[y]^2)*Cos[x]]",
      "((E^(-I*x) + E^(I*x))*(-1/4*(E^((-3*I)*x) - E^((3*I)*x))^2 + (E^(-I*y) + E^(I*y))^2/4))/2",
    ),
    (
      "TrigToExp[(Sin[3*x]+Cos[7*x])*Cos[x]]",
      "((E^(-I*x) + E^(I*x))*(I/2*(E^((-3*I)*x) - E^((3*I)*x)) + (E^((-7*I)*x) + E^((7*I)*x))/2))/2",
    ),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

#[test]
fn trig_to_exp_expands_low_degree_products_of_shared_angles() {
  for (body, expected) in [
    (
      "Cos[x]*Cos[2*x]",
      "1/(4*E^(I*x)) + E^(I*x)/4 + 1/(4*E^((3*I)*x)) + E^((3*I)*x)/4",
    ),
    (
      "Cos[x/2]*Cos[3*x/2]",
      "1/(4*E^(I*x)) + E^(I*x)/4 + 1/(4*E^((2*I)*x)) + E^((2*I)*x)/4",
    ),
    (
      "Cos[x*y]*Cos[2*x*y]",
      "1/(4*E^(I*x*y)) + E^(I*x*y)/4 + 1/(4*E^((3*I)*x*y)) + E^((3*I)*x*y)/4",
    ),
    (
      "Cos[x]^2*Cos[2*x]",
      "1/4 + 1/(4*E^((2*I)*x)) + E^((2*I)*x)/4 + 1/(8*E^((4*I)*x)) + E^((4*I)*x)/8",
    ),
    (
      "Cosh[x]*Cosh[2*x]",
      "1/(4*E^(3*x)) + 1/(4*E^x) + E^x/4 + E^(3*x)/4",
    ),
    (
      "Cos[x]*Cos[2*x]*Cos[3*x]",
      "1/4 + 1/(8*E^((2*I)*x)) + E^((2*I)*x)/8 + 1/(8*E^((4*I)*x)) + E^((4*I)*x)/8 + 1/(8*E^((6*I)*x)) + E^((6*I)*x)/8",
    ),
    (
      "Sin[x]+Tan[x*y]+Cos[x]*Cos[2*x]",
      "(1/4 + I/2)/E^(I*x) + (1/4 - I/2)*E^(I*x) + 1/(4*E^((3*I)*x)) + E^((3*I)*x)/4 + I/(E^(I*x*y)*(E^(-I*x*y) + E^(I*x*y))) - (I*E^(I*x*y))/(E^(-I*x*y) + E^(I*x*y))",
    ),
    (
      "Cos[x]*Cos[y]",
      "((E^(-I*x) + E^(I*x))*(E^(-I*y) + E^(I*y)))/4",
    ),
    (
      "Cos[x]^3*Cos[2*x]",
      "((E^(-I*x) + E^(I*x))^3*(E^((-2*I)*x) + E^((2*I)*x)))/16",
    ),
    (
      "Sin[x]*Cosh[2*x]",
      "I/4*(E^(-I*x) - E^(I*x))*(E^(-2*x) + E^(2*x))",
    ),
    (
      "Cos[x]*Cos[2*x]+Cos[y]*Cos[z]",
      "((E^(-I*x) + E^(I*x))*(E^((-2*I)*x) + E^((2*I)*x)))/4 + ((E^(-I*y) + E^(I*y))*(E^(-I*z) + E^(I*z)))/4",
    ),
  ] {
    let code = format!("TrigToExp[{body}]");
    assert_eq!(interpret(&code).unwrap(), expected, "{code}");
  }
}

mod integrate_substitution_fallbacks {
  use super::*;

  // x only occurs through E^(k x): substitute u = E^(g x).
  #[test]
  fn rational_function_of_exponentials() {
    for (code, expected) in [
      ("Integrate[E^(2x)/(1 + E^x), x]", "E^x - Log[1 + E^x]"),
      ("Integrate[-(E^(2x)/(1 + E^x)), x]", "-E^x + Log[1 + E^x]"),
      ("Integrate[E^x/(1 + E^(2x)), x]", "ArcTan[E^x]"),
      ("Integrate[E^(x/2)/(1 + E^x), x]", "2*ArcTan[E^(x/2)]"),
      ("Integrate[1/(1 + E^x), x]", "x - Log[1 + E^x]"),
      (
        "Integrate[E^(-x)/(1 + E^x), x]",
        "-E^(-x) - x + Log[1 + E^x]",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // x outside an exponential keeps the integral unevaluated.
  #[test]
  fn variable_outside_exponential_is_not_substituted() {
    assert_eq!(
      interpret("Integrate[x E^x/(1 + E^x), x]").unwrap(),
      "Integrate[(E^x*x)/(1 + E^x), x]"
    );
  }

  // A rational function the direct rules miss goes through Apart.
  #[test]
  fn rational_function_via_partial_fractions() {
    assert_eq!(
      interpret("Integrate[1/(u^2 (1 + u)), u]").unwrap(),
      "-u^(-1) - Log[u] + Log[1 + u]"
    );
  }

  // Multiple angles are expanded into Sin[x] and Cos[x] first.
  #[test]
  fn multiple_angle_trig() {
    for (code, expected) in [
      ("Integrate[Cos[2x] Tan[x], x]", "-Cos[x]^2 + Log[Cos[x]]"),
      ("Integrate[-(Cos[2x] Tan[x]), x]", "Cos[x]^2 - Log[Cos[x]]"),
      ("Integrate[Sin[2x] Csc[x]^2, x]", "2*Log[Sin[x]]"),
      ("Integrate[Sin[2x] Sec[x], x]", "-2*Cos[x]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod series_unusable_order {
  use super::*;

  #[test]
  fn an_order_that_is_not_a_machine_integer_is_reported() {
    clear_state();
    let result = interpret_with_stdout("Series[x, {x, 0, !10}]").unwrap();
    assert_eq!(result.result, "Series[x, {x, 0,  !10}]");
    assert_eq!(
      result.warnings,
      vec![
        "Series::serlim: Series order specification !10 is not a \
         machine-sized integer."
          .to_string()
      ]
    );
    clear_state();
    assert_eq!(
      interpret_with_stdout("Series[x, {x, 0, 2.5}]")
        .unwrap()
        .warnings,
      vec![
        "Series::serlim: Series order specification 2.5 is not a \
         machine-sized integer."
          .to_string()
      ]
    );
  }

  // A Series left unevaluated inside another one in the same variable is
  // expanded as the function it is a series of. Treating it as an unknown
  // function of x made the chain rule run through its iterator, growing
  // exponentially with the order: this took minutes (found by fuzzing).
  #[test]
  fn a_nested_unevaluated_series_expands_as_its_function() {
    clear_state();
    assert_eq!(
      interpret("Quiet[Series[h[Series[Cos[x], {x, 0, a}], x], {x, 0, 1}]]")
        .unwrap(),
      "SeriesData[x, 0, {h[1, 0], Derivative[0, 1][h][1, 0]}, 0, 2, 1]"
    );
    clear_state();
    let start = std::time::Instant::now();
    let result = interpret(
      "Quiet[Series[Sin[x], {x, 0, 8}] g[Series[Cos[x], {x, 0, !10}], x]]",
    )
    .unwrap();
    assert!(
      result.starts_with("SeriesData[x, 0, {g[1, 0], "),
      "{result}"
    );
    assert!(start.elapsed() < std::time::Duration::from_secs(20));
  }
}

// A rational integrand is cancelled the way Wolfram's `Cancel` does it —
// common polynomial factor and integer content — before it is integrated.
mod integrate_cancels_rational_integrands {
  use super::*;

  // Regression: the factor `x` cancelled, but the rest went back through
  // the rational integrator only, which cannot do `1/(1 - 2 x)`, and
  // integration by parts produced a non-canonical primitive.
  #[test]
  fn common_factor_with_non_monic_remainder() {
    assert_eq!(
      interpret("Integrate[x/(x - 2 x^2), x]").unwrap(),
      "-1/2*Log[1 - 2*x]"
    );
    assert_eq!(
      interpret("Integrate[(2 x)/(2 x - 4 x^2), x]").unwrap(),
      "-1/2*Log[1 - 2*x]"
    );
    assert_eq!(
      interpret("Integrate[(-2 x)/(2 x - 4 x^2), x]").unwrap(),
      "Log[-1 + 2*x]/2"
    );
    assert_eq!(
      interpret("Integrate[x/(4 x - 2 x^2), x]").unwrap(),
      "-1/2*Log[4 - 2*x]"
    );
  }

  #[test]
  fn shared_integer_content() {
    assert_eq!(
      interpret("Integrate[(2 x)/(-2 + 2 x), x]").unwrap(),
      "x + Log[-1 + x]"
    );
    assert_eq!(
      interpret("Integrate[(4 x)/(2 x^2 + 6 x - 2), x]").unwrap(),
      "2*((3*ArcTanh[(3 + 2*x)/Sqrt[13]])/Sqrt[13] + Log[1 - 3*x - x^2]/2)"
    );
    assert_eq!(
      interpret("Integrate[2/(4 x + 6), x]").unwrap(),
      "Log[3 + 2*x]/2"
    );
    // No shared content: nothing cancels.
    assert_eq!(
      interpret("Integrate[1/(2 - 4 x), x]").unwrap(),
      "-1/4*Log[2 - 4*x]"
    );
  }

  // A negative constant over a non-monic linear term with an offset moves
  // its sign into the denominator.
  #[test]
  fn negative_constant_over_non_monic_linear() {
    assert_eq!(
      interpret("Integrate[-1/(3 + 2 x), x]").unwrap(),
      "-1/2*Log[-3 - 2*x]"
    );
    assert_eq!(
      interpret("Integrate[-1/(2 - 4 x), x]").unwrap(),
      "Log[-2 + 4*x]/4"
    );
    assert_eq!(
      interpret("Integrate[-3/(2 + x), x]").unwrap(),
      "-3*Log[2 + x]"
    );
    assert_eq!(
      interpret("Integrate[-2/(3 x), x]").unwrap(),
      "(-2*Log[x])/3"
    );
  }
}

// A denominator whose linear factors have rational, non-integer roots
// splits through Apart instead of falling back to RootSum. Found by the
// differential fuzzer.
mod integrate_rational_roots {
  use super::*;

  #[test]
  fn factors_over_the_rationals() {
    for (input, expected) in [
      (
        "Integrate[1/(-1 - 2 x - x^2 - 2 x^3), x]",
        "-1/5*ArcTan[x] - (2*Log[1 + 2*x])/5 + Log[1 + x^2]/5",
      ),
      (
        "Integrate[1/((1 + 2 x) (1 + x^2)), x]",
        "ArcTan[x]/5 + (2*Log[1 + 2*x])/5 - Log[1 + x^2]/5",
      ),
      (
        "Integrate[1/((3 x + 1) (x^2 + x + 1)), x]",
        "-1/7*ArcTan[(1 + 2*x)/Sqrt[3]]/Sqrt[3] + (3*Log[1 + 3*x])/7 - \
         (3*Log[1 + x + x^2])/14",
      ),
      (
        "Integrate[x^2/(6 x^3 + 11 x^2 + 6 x + 1), x]",
        "Log[1 + x]/2 - Log[1 + 2*x]/2 + Log[1 + 3*x]/6",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
    // An irreducible quartic keeps its RootSum.
    assert!(
      interpret("Integrate[1/(1 + x + x^2 + x^3 + x^4), x]")
        .unwrap()
        .starts_with("RootSum[")
    );
  }
}

// D[f] is f (no variables, derivative of order zero), and a variable D
// rejects stops the whole chain unevaluated instead of differentiating its
// own unevaluated form against the rest (wolframscript-verified).
mod d_variable_list_edges {
  use super::*;

  #[test]
  fn no_variables() {
    assert_eq!(interpret("D[a]").unwrap(), "a");
    assert_eq!(interpret("D[{a, b}]").unwrap(), "{a, b}");
    assert_eq!(interpret("D[f, NonConstants -> {x}]").unwrap(), "f");
    clear_state();
    let r = interpret_with_stdout("D[]").unwrap();
    assert_eq!(r.result, "D[]");
    assert_eq!(
      r.warnings,
      vec![
        "D::argm: D called with 0 arguments; 1 or more arguments are expected."
      ]
    );
  }

  #[test]
  fn invalid_variable_stops_the_chain() {
    clear_state();
    let r = interpret_with_stdout("D[x^2, 2, x]").unwrap();
    assert_eq!(r.result, "D[x^2, 2, x]");
    assert_eq!(r.warnings, vec!["D::ivar: 2 is not a valid variable."]);
    clear_state();
    let r = interpret_with_stdout("D[m a'[] a'[t], D[a]^2, a'[t]]").unwrap();
    assert_eq!(
      r.result,
      "D[m*Derivative[1][a][]*Derivative[1][a][t], a^2, Derivative[1][a][t]]"
    );
  }
}

// A constrained FindMinimum whose objective carries a free parameter stays
// unevaluated with its arguments as written; it used to search over the
// parameter too (8 s and a wrong answer, found by the interpret fuzzer). The
// FindMinimum family is HoldAll, and a non-numeric starting value reports
// nrnum three times before General::stop, with FindMaximum showing the
// negated objective. wolframscript-verified.
mod find_minimum_free_parameters {
  use super::*;

  #[test]
  fn constrained_free_parameter_stays_unevaluated() {
    for code in [
      "FindMinimum[{3*x + 2*p*y, x + y == 1, 1 + 1 > 0}, {x, y}]",
      "vars = {c[1, 1], c[1, 2]}; FindMinimum[{3 c[1, 1] + 2 pp c[1, 2], c[1, 1] + c[1, 2] == 1, Thread[vars >= 0]}, vars]",
    ] {
      clear_state();
      let r = interpret_with_stdout(code).unwrap();
      let shown = code
        .rsplit("; ")
        .next()
        .unwrap()
        .replace("3 c", "3*c")
        .replace("2 pp c", "2*pp*c");
      assert_eq!(r.result, shown, "{code}");
      assert!(r.warnings.is_empty(), "{code}");
    }
    assert_eq!(
      interpret("FindMinimum[{x + 2 y, x + y == 1, x >= 0, y >= 0}, {x, y}]")
        .unwrap(),
      "{1., {x -> 1., y -> 0.}}"
    );
    assert_eq!(
      interpret("Attributes[FindArgMax]").unwrap(),
      "{HoldAll, Protected}"
    );
  }

  #[test]
  fn nonnumeric_start_reports_nrnum_thrice() {
    clear_state();
    let r = interpret_with_stdout("FindMaximum[Sin[x] q, {x, 1}]").unwrap();
    assert_eq!(r.result, "FindMaximum[Sin[x]*q, {x, 1}]");
    let nrnum = "FindMaximum::nrnum: The function value -0.841471 q is not a real number at {x} = {1.}.";
    assert_eq!(
      r.warnings,
      vec![
        nrnum,
        nrnum,
        nrnum,
        "General::stop: Further output of FindMaximum::nrnum will be suppressed during this calculation."
      ]
    );
  }
}

// Series validates its variable (Series::ivar, twice, as wolframscript
// evaluates the call twice), expands in a non-symbol variable such as f[x]
// as an atom, and gives the leading term for a rule spec. All
// wolframscript-verified; the invalid variable used to produce pages of
// Derivative[…][Series] terms (found by the interpret fuzzer).
mod series_variable_forms {
  use super::*;

  #[test]
  fn invalid_variable_is_ivar() {
    clear_state();
    let r = interpret_with_stdout("Series[Cos[x], {q x, 0, 4}]").unwrap();
    assert_eq!(r.result, "Series[Cos[x], {q*x, 0, 4}]");
    let ivar = "Series::ivar: q x is not a valid variable.";
    assert_eq!(r.warnings, vec![ivar, ivar]);
    clear_state();
    let r = interpret_with_stdout("Series[x, {x, 0, 2}, {2 y, 0, 2}]").unwrap();
    assert_eq!(r.result, "Series[x, {x, 0, 2}, {2*y, 0, 2}]");
  }

  #[test]
  fn non_symbol_variables_are_atoms() {
    for (code, expected) in [
      (
        "Series[Sin[f[x]], {f[x], 0, 3}]",
        "SeriesData[f[x], 0, {1, 0, -1/6}, 1, 4, 1]",
      ),
      (
        "Series[Exp[Sin[x]], {Sin[x], 0, 2}]",
        "SeriesData[Sin[x], 0, {1, 1, 1/2}, 0, 3, 1]",
      ),
      ("Series[Cos[x], {Sin[x], 0, 2}]", "Cos[x]"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn rule_spec_gives_the_leading_term() {
    for (code, expected) in [
      ("Series[Sin[y], y -> 0]", "SeriesData[y, 0, {1}, 1, 2, 1]"),
      ("Series[1/y + 1, y -> 0]", "SeriesData[y, 0, {1}, -1, 0, 1]"),
      (
        "Series[1 - Cos[y], y -> 0]",
        "SeriesData[y, 0, {1/2}, 2, 3, 1]",
      ),
      ("Series[Exp[y], y -> 1]", "SeriesData[y, 1, {E}, 0, 1, 1]"),
      ("Series[Sqrt[y], y -> 0]", "SeriesData[y, 0, {1}, 1, 3, 2]"),
      ("Series[Log[y], y -> 1]", "SeriesData[y, 1, {1}, 1, 2, 1]"),
      (
        "Series[Sin[x[1]], x[1] -> 0]",
        "SeriesData[x[1], 0, {1}, 1, 2, 1]",
      ),
      ("Series[a, y -> 0]", "a"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

// An NMinimize objective that is symbolic at a probe point can never become
// a number: NMinimize::nnum comes right away instead of after a whole search
// (25 s for an interpret-fuzzer input). wolframscript-verified shape.
#[test]
fn nminimize_symbolic_objective_reports_nnum_quickly() {
  clear_state();
  let start = std::time::Instant::now();
  let r =
    interpret_with_stdout("NMinimize[Total[q /@ {1, 2}] + a + b, {a, b}]")
      .unwrap();
  assert!(start.elapsed().as_secs() < 5, "took {:?}", start.elapsed());
  assert_eq!(r.result, "NMinimize[a + b + q[1] + q[2], {a, b}]");
  assert!(r.warnings.iter().any(|w| w.starts_with("NMinimize::nnum")));
  assert_eq!(
    interpret("NMinimize[(a - 1)^2 + 1, a]").unwrap(),
    "{1., {a -> 1.}}"
  );
}

/// Interpolating constant data returns the constant exactly: the Lagrange
/// basis polynomials sum to 1 only up to rounding, so the value has to be
/// formed relative to a node, not as a plain weighted sum.
mod interpolation_of_constant_data_is_exact {
  use super::*;

  #[test]
  fn interpolation_between_nodes() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 2.5}, {1, 2.5}, {3, 2.5}, {4, 2.5}, {7, 2.5}}]; \
         Union[Table[f[t] - 2.5, {t, 0, 7, 0.013}]]"
      )
      .unwrap(),
      "{0.}"
    );
  }

  #[test]
  fn ndsolve_with_zero_derivative() {
    assert_eq!(
      interpret(
        "s = First[x /. NDSolve[{x'[t] == 0, x[0] == 0.1}, x, {t, 0, 100}]]; \
         Union[Table[s[t] - 0.1, {t, 0, 100, 0.37}]]"
      )
      .unwrap(),
      "{0.}"
    );
  }

  #[test]
  fn delay_ndsolve_with_constant_solution() {
    assert_eq!(
      interpret(
        "s = First[x /. NDSolve[{x'[t] == 0 x[t] (1 - x[t - 1/2]), \
         x[t /; t <= 0] == 0.1}, x, {t, 0, 100}]]; \
         Union[Table[s[t] - 0.1, {t, 0, 100, 0.37}]]"
      )
      .unwrap(),
      "{0.}"
    );
  }

  /// Non-constant data still interpolates through every node and between
  /// them by the same cubic.
  #[test]
  fn nonconstant_data_unchanged() {
    assert_eq!(
      interpret(
        "f = Interpolation[{{0, 0.}, {1, 1.}, {2, 8.}, {3, 27.}, {4, 64.}}]; \
         {f[2], f[2.5], f[0.5]}"
      )
      .unwrap(),
      "{8., 15.625, 0.125}"
    );
  }

  /// A flat curve of an interpolating function plots with the range of a
  /// constant (0 to twice its value), not a range spanning rounding noise.
  #[test]
  fn plot_of_constant_solution_has_constant_range() {
    let svg = interpret(
      "s = First[x /. NDSolve[{x'[t] == 0, x[0] == 0.1}, x, {t, 0, 100}]]; \
       ExportString[Plot[s[t], {t, 0, 100}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains(">0.15</text>"), "{svg}");
    assert!(!svg.contains("10<tspan"), "{svg}");
  }
}

// The step-wise NDSolve framework: ProcessEquations sets up a state,
// Reinitialize restarts it from new initial conditions, Iterate integrates
// it (in place) and ProcessSolutions reads the solution rules back.
mod ndsolve_state_data {
  use super::*;

  #[test]
  fn process_equations_gives_state_data() {
    clear_state();
    assert_eq!(
      interpret(
        "Map[Head, NDSolve`ProcessEquations[{x'[t] == y[t], \
         y'[t] == -x[t], x[0] == 1, y[0] == 0}, {x, y}, t]]"
      )
      .unwrap(),
      "{NDSolve`StateData}"
    );
  }

  #[test]
  fn iterate_forward_and_read_solutions() {
    clear_state();
    assert_eq!(
      interpret(
        "s = First[NDSolve`ProcessEquations[{x'[t] == y[t], \
         y'[t] == -x[t], x[0] == 1, y[0] == 0}, {x, y}, t]]; \
         NDSolve`Iterate[s, 2]; \
         Chop[({x[2], y[2]} /. NDSolve`ProcessSolutions[s]) - \
         {Cos[2.], -Sin[2.]}, 10^-5]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }

  #[test]
  fn reinitialize_and_iterate_backward() {
    clear_state();
    // x = Sin[t - 1], y = Cos[t - 1] through {0, 1} at t == 1.
    assert_eq!(
      interpret(
        "s = First[NDSolve`ProcessEquations[{x'[t] == y[t], \
         y'[t] == -x[t], x[0] == 1, y[0] == 0}, {x, y}, t]]; \
         s2 = First[NDSolve`Reinitialize[s, {x[1] == 0, y[1] == 1}]]; \
         NDSolve`Iterate[s2, -2]; \
         sol = {x, y} /. NDSolve`ProcessSolutions[s2]; \
         Chop[Through[sol[-2]] - {Sin[-3.], Cos[-3.]}, 10^-5]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }

  #[test]
  fn iterate_changes_the_shared_state() {
    clear_state();
    assert_eq!(
      interpret(
        "s = First[NDSolve`ProcessEquations[{x'[t] == x[t], x[0] == 1}, \
         {x}, t]]; s2 = s; NDSolve`Iterate[s2, 1]; \
         Chop[(x[1] /. NDSolve`ProcessSolutions[s]) - E, 10^-5]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn iterate_returns_null() {
    clear_state();
    assert_eq!(
      interpret(
        "s = First[NDSolve`ProcessEquations[{x'[t] == x[t], x[0] == 1}, \
         {x}, t]]; NDSolve`Iterate[s, 1] === Null"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn part_three_of_interpolating_function_is_its_grid() {
    clear_state();
    assert_eq!(
      interpret("Interpolation[{1, 4, 9, 16}][[3]]").unwrap(),
      "{{1, 2, 3, 4}}"
    );
    assert_eq!(
      interpret(
        "f = x /. First[NDSolve[{x'[t] == x[t], x[0] == 1}, x, \
         {t, 0, 1}]]; g = f[[3, 1]]; \
         {First[g], Last[g], Length[g] > 3, \
         Chop[Last[f[g]] - E, 10^-5]}"
      )
      .unwrap(),
      "{0., 1., True, 0}"
    );
  }
}

mod ndsolve_keeps_derivatives_at_its_steps {
  use super::*;

  // A rotating-frame orbit integrated over a long time on a coarse grid of
  // steps: `x'[0]` used to come from differentiating the cubic through four
  // neighboring values, off by about 2*10^-5 from the initial velocity, so
  // an energy drift measured against it never started at zero.
  #[test]
  fn first_derivative_at_the_start_is_the_initial_slope() {
    clear_state();
    assert_eq!(
      interpret(
        "s = First[NDSolve[{x''[t] == 0.2 y'[t] + 0.01 x[t] - \
         x[t]/(x[t]^2 + y[t]^2)^(3/2), y''[t] == -0.2 x'[t] + 0.01 y[t] - \
         y[t]/(x[t]^2 + y[t]^2)^(3/2), x[0] == 1.5, x'[0] == 1, \
         y[0] == 0, y'[0] == 0.3}, {x, y}, {t, 0, 30}]]; \
         {x'[0], y'[0]} /. s"
      )
      .unwrap(),
      "{1., 0.3}"
    );
  }

  #[test]
  fn first_order_solution_keeps_its_slope() {
    clear_state();
    assert_eq!(
      interpret(
        "s = First[NDSolve[{y'[t] == Cos[t] y[t], y[0] == 1}, y, \
         {t, 0, 40}]]; {y'[0] /. s, Abs[y'[20.3] - Cos[20.3] y[20.3] /. s] \
         < 10^-7}"
      )
      .unwrap(),
      "{1., True}"
    );
  }

  // The second derivative of a second-order solution reads the equation
  // at each step too, instead of differentiating a cubic twice.
  #[test]
  fn second_derivative_between_steps() {
    clear_state();
    assert_eq!(
      interpret(
        "s = First[NDSolve[{x''[t] == -x[t], x[0] == 0, x'[0] == 1}, x, \
         {t, 0, 1}]]; Abs[x''[0.5] + Sin[0.5] /. s] < 10^-12"
      )
      .unwrap(),
      "True"
    );
  }

  // The energy of a conservative system does not ripple between the
  // steps: the pieces between them are Hermite interpolants of the
  // position, velocity and acceleration. Through four neighboring values
  // the energy halfway between two steps was off by about 3*10^-5 from
  // the mean of its values at them.
  #[test]
  fn energy_does_not_ripple_between_steps() {
    clear_state();
    assert_eq!(
      interpret(
        "s = First[NDSolve[{x''[t] == -x[t]/(x[t]^2 + y[t]^2)^(3/2), \
         y''[t] == -y[t]/(x[t]^2 + y[t]^2)^(3/2), x[0] == 1, x'[0] == 0, \
         y[0] == 0, y'[0] == 1.2}, {x, y}, {t, 0, 60}]]; \
         en[t_] := (x'[t]^2 + y'[t]^2)/2 - 1/Sqrt[x[t]^2 + y[t]^2]; \
         g = First[(x /. s)[\"Coordinates\"]]; \
         Max[Table[Abs[en[(g[[i]] + g[[i + 1]])/2] - \
         (en[g[[i]]] + en[g[[i + 1]]])/2] /. s, {i, Length[g] - 1}]] < \
         5*10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  // A vector-valued unknown is still merged from its components.
  #[test]
  fn vector_unknown_values() {
    clear_state();
    assert_eq!(
      interpret(
        "s = First[NDSolve[{X''[t] == {0, -1}, X[0] == {0, 0}, \
         X'[0] == {2, 0}}, X, {t, 0, 1}]]; \
         Chop[(X /. s)[1.] - {2., -0.5}, 10^-8]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }

  // A machine point inside Hermite data reads only the rows around it,
  // and agrees with the exact evaluation.
  #[test]
  fn hermite_machine_point_matches_exact_value() {
    clear_state();
    assert_eq!(
      interpret(
        "f = Interpolation[{{{0}, 0, 1}, {{1}, 1, 0}, {{2}, 0, -1}, \
         {{3}, -1, 0}}]; \
         {Chop[f[1.5] - N[f[3/2]]], Chop[f'[2.25] - N[f'[9/4]]], f'[2.]}"
      )
      .unwrap(),
      "{0, 0, -1.}"
    );
  }
}

/// Stationary linear PDE systems on planar regions, solved by finite
/// elements: `NDSolve[{eqns, DirichletCondition[…]…}, unknowns,
/// Element[{x, y}, region]]`.
mod ndsolve_finite_element_region {
  use super::*;

  fn values(code: &str) -> Vec<f64> {
    clear_state();
    let out = interpret(code).unwrap();
    out
      .trim()
      .trim_start_matches('{')
      .trim_end_matches('}')
      .split(',')
      .map(|p| {
        p.trim()
          .replace("*^", "e")
          .parse()
          .unwrap_or_else(|_| panic!("not a number in {out}"))
      })
      .collect()
  }

  fn assert_near(got: f64, expected: f64, tol: f64, what: &str) {
    assert!(
      (got - expected).abs() <= tol,
      "{what}: got {got}, expected {expected} (±{tol})"
    );
  }

  /// `-Δu == 1` on the unit disk with `u == 0` on its edge has the
  /// solution `(1 - r²)/4`.
  #[test]
  fn poisson_on_disk() {
    let v = values(
      "f = NDSolveValue[{-Laplacian[u[x, y], {x, y}] == 1, \
       DirichletCondition[u[x, y] == 0, True]}, u, \
       Element[{x, y}, Disk[]]]; {f[0, 0], f[0.5, 0], f[0.3, -0.4]}",
    );
    assert_near(v[0], 0.25, 2e-3, "center");
    assert_near(v[1], 0.1875, 2e-3, "r = 1/2");
    assert_near(v[2], 0.1875, 2e-3, "r = 1/2");
  }

  /// Quadratic elements (the default order) reproduce a quadratic
  /// harmonic function exactly; linear ones only reproduce a linear one.
  #[test]
  fn interpolation_orders() {
    let v = values(
      "f = NDSolveValue[{Laplacian[u[x, y], {x, y}] == 0, \
       DirichletCondition[u[x, y] == x^2 - y^2, True]}, u, \
       Element[{x, y}, Rectangle[{0, 0}, {2, 1}]]]; {f[1.3, 0.2], f[0.7, 0.9]}",
    );
    assert_near(v[0], 1.3f64.powi(2) - 0.04, 1e-9, "quadratic at (1.3, 0.2)");
    assert_near(v[1], 0.49 - 0.81, 1e-9, "quadratic at (0.7, 0.9)");
    let v = values(
      "f = NDSolveValue[{Laplacian[u[x, y], {x, y}] == 0, \
       DirichletCondition[u[x, y] == 2 x - y, True]}, u, \
       Element[{x, y}, Rectangle[{0, 0}, {2, 1}]], \
       Method -> {\"FiniteElement\", \"InterpolationOrder\" -> {u -> 1}}]; \
       {f[1.3, 0.2], f[0.7, 0.9]}",
    );
    assert_near(v[0], 2.4, 1e-9, "linear at (1.3, 0.2)");
    assert_near(v[1], 0.5, 1e-9, "linear at (0.7, 0.9)");
  }

  /// A coefficient that varies over the region, in the expanded form
  /// `(1 + x) u_xx + u_x + …`: with `u` fixed on the sides `x == 0` and
  /// `x == 1` and the zero natural flux on the others, the solution is the
  /// one-dimensional `Log[1 + x]/Log[2]`.
  #[test]
  fn variable_coefficient_and_natural_flux() {
    let v = values(
      "f = NDSolveValue[{D[(1 + x) D[u[x, y], x], x] + \
       D[(1 + x) D[u[x, y], y], y] == 0, \
       DirichletCondition[u[x, y] == 0, x == 0], \
       DirichletCondition[u[x, y] == 1, x == 1]}, u, \
       Element[{x, y}, Rectangle[]], \
       Method -> {\"FiniteElement\", \"MeshOptions\" -> \
       {\"MaxCellMeasure\" -> 0.005}}]; {f[0.5, 0.3], f[0.25, 0.9]}",
    );
    assert_near(v[0], 1.5f64.ln() / 2f64.ln(), 1e-3, "at x = 1/2");
    assert_near(v[1], 1.25f64.ln() / 2f64.ln(), 1e-3, "at x = 1/4");
  }

  /// A reaction term and a source varying over the region:
  /// `u - Δu == 3 Sin[x] Sin[y]` is solved by `Sin[x] Sin[y]`.
  #[test]
  fn reaction_term_with_source() {
    let v = values(
      "f = NDSolveValue[{u[x, y] - Laplacian[u[x, y], {x, y}] == \
       3 Sin[x] Sin[y], DirichletCondition[u[x, y] == Sin[x] Sin[y], \
       True]}, u, Element[{x, y}, Rectangle[{0, 0}, {2, 2}]]]; \
       {f[1, 1], f[0.4, 1.7]}",
    );
    assert_near(v[0], 1f64.sin().powi(2), 1e-3, "at (1, 1)");
    assert_near(v[1], 0.4f64.sin() * 1.7f64.sin(), 1e-3, "at (0.4, 1.7)");
  }

  /// A region given as a `RegionDifference` (a `BooleanRegion`), with
  /// Dirichlet conditions on its two curved edges: the potential between
  /// circles of radius 1/2 and 1 is `Log[r]/Log[1/2]`.
  #[test]
  fn region_difference_with_curved_boundaries() {
    let v = values(
      "f = NDSolveValue[{Laplacian[u[x, y], {x, y}] == 0, \
       DirichletCondition[u[x, y] == 0, x^2 + y^2 == 1], \
       DirichletCondition[u[x, y] == 1, x^2 + y^2 == 1/4]}, u, \
       Element[{x, y}, RegionDifference[Disk[], Disk[{0, 0}, 1/2]]]]; \
       {f[0.75, 0], f[0, -0.6], f[0.5, 0.5]}",
    );
    let exact = |r: f64| r.ln() / 0.5f64.ln();
    assert_near(v[0], exact(0.75), 5e-3, "r = 0.75");
    assert_near(v[1], exact(0.6), 5e-3, "r = 0.6");
    assert_near(v[2], exact(0.5f64.hypot(0.5)), 5e-3, "r = 0.707");
  }

  /// The Stokes flow in a lid-driven square cavity, in the inactive
  /// operator notation, with Taylor–Hood elements: a single vortex turning
  /// against the lid, symmetric about the vertical center line.
  #[test]
  fn stokes_lid_driven_cavity() {
    let v = values(
      "ops = {Inactive[Div][-Inactive[Grad][u[x, y], {x, y}], {x, y}] + \
       D[p[x, y], x], Inactive[Div][-Inactive[Grad][v[x, y], {x, y}], \
       {x, y}] + D[p[x, y], y], D[u[x, y], x] + D[v[x, y], y]}; \
       bcs = {DirichletCondition[{u[x, y] == 0, v[x, y] == 0}, y < 1], \
       DirichletCondition[{u[x, y] == 1, v[x, y] == 0}, y == 1], \
       DirichletCondition[p[x, y] == 0, x == 0 && y == 0]}; \
       {uf, vf, pf} = NDSolveValue[{ops == {0, 0, 0}, bcs}, {u, v, p}, \
       Element[{x, y}, Rectangle[]], Method -> {\"FiniteElement\", \
       \"InterpolationOrder\" -> {u -> 2, v -> 2, p -> 1}}]; \
       {uf[0.5, 0.5], vf[0.5, 0.5], vf[0.2, 0.6], vf[0.8, 0.6], \
       uf[0.5, 0.99]}",
    );
    assert_near(v[0], -0.2, 0.02, "u at the center");
    assert_near(v[1], 0.0, 5e-3, "v at the center");
    assert!(v[2] > 0.1, "upward flow on the left: {}", v[2]);
    assert_near(v[3], -v[2], 5e-3, "mirrored downward flow on the right");
    assert!(v[4] > 0.8, "dragged along under the lid: {}", v[4]);
  }

  /// Unknowns given applied to the variables give rules for the applied
  /// forms, as for any other `NDSolve`.
  #[test]
  fn applied_unknowns() {
    let v = values(
      "sol = NDSolve[{-Laplacian[w[s, t], {s, t}] == 1, \
       DirichletCondition[w[s, t] == 0, True]}, w[s, t], \
       Element[{s, t}, Disk[]]]; {w[s, t] /. First[sol] /. {s -> 0, t -> 0}}",
    );
    assert_near(v[0], 0.25, 2e-3, "center");
  }

  /// A problem outside that class (nonlinear here) stays unevaluated.
  #[test]
  fn nonlinear_stays_unevaluated() {
    clear_state();
    let out = interpret(
      "Head[NDSolveValue[{-Laplacian[u[x, y], {x, y}] + u[x, y]^2 == 1, \
       DirichletCondition[u[x, y] == 0, True]}, u, Element[{x, y}, Disk[]]]]",
    )
    .unwrap();
    assert_eq!(out, "NDSolveValue");
  }
}

// Sampling one unknown of a large NDSolve system through `x[i][t] /. sol`
// is the idiom a Demonstration repeats for every unknown, so the rules'
// replacement values (the interpolations) are never walked.
#[test]
fn replace_all_samples_many_ndsolve_unknowns() {
  assert_eq!(
    interpret(
      "sol = NDSolve[Flatten[Table[{x[i]'[t] == -i x[i][t], x[i][0] == 1}, \
       {i, 1, 40}]], Table[x[i], {i, 40}], {t, 0, 1}]; \
       Table[Round[10^4 First[x[i][t] /. sol] /. t -> 0.5], {i, 3}]"
    )
    .unwrap(),
    "{6065, 3679, 2231}"
  );
}

// Rules that substitute an interpolation still see a held `a - b` as
// `Plus[a, Times[-1, b]]`, and still rewrite their patterns.
#[test]
fn replace_all_with_interpolation_rules_keeps_canonical_forms() {
  for (input, expected) in [
    (
      "Hold[x - y] /. {y -> 2, f -> Interpolation[{1, 4, 9, 16}]}",
      "Hold[x - 2]",
    ),
    (
      "Hold[x - y] /. {-y -> q, f -> Interpolation[{1, 4, 9, 16}]}",
      "Hold[x + q]",
    ),
    (
      "Hold[x - y, f] /. {HoldPattern[y] -> 2, f -> g}",
      "Hold[x - 2, g]",
    ),
    (
      "{1, 2} /. {HoldPattern[2] -> 7, f -> Interpolation[{1, 4, 9, 16}]}",
      "{1, 7}",
    ),
    (
      "ToString[FullForm[z /. {f -> Interpolation[{1, 4, 9, 16}], \
       z :> Hold[a - b]}]]",
      "Hold[Plus[a, Times[-1, b]]]",
    ),
    (
      "({f, 3} /. {f -> Interpolation[{1, 4, 9, 16}], 3 -> 5})[[1]][2.5]",
      "6.25",
    ),
  ] {
    assert_eq!(interpret(input).unwrap(), expected, "{input}");
  }
}

// Integrals through quadratic radicals (#3395). Exact forms are
// wolframscript-verified; where Woxi's closed form differs from
// wolframscript's, the result is checked by differentiation.
mod integrate_through_sqrt_quadratic {
  use super::*;

  /// `Integrate[f, x]` is evaluated and differentiates back to `f`.
  fn assert_antiderivative(f: &str) {
    let out = interpret(&format!(
      "r = Integrate[{f}, x]; \
       {{FreeQ[r, Integrate], Chop[N[(D[r, x] - ({f})) /. x -> 1/3]], \
       Chop[N[(D[r, x] - ({f})) /. x -> 7/10]]}}"
    ))
    .unwrap();
    assert_eq!(out, "{True, 0, 0}", "{f}");
  }

  #[test]
  fn laurent_numerator() {
    assert_eq!(
      interpret("Integrate[1/(x^2*Sqrt[4 + x^2]), x]").unwrap(),
      "-1/4*Sqrt[4 + x^2]/x"
    );
    assert_eq!(
      interpret("Integrate[1/(x*Sqrt[3 + x^2]), x]").unwrap(),
      "-(ArcTanh[Sqrt[3 + x^2]/Sqrt[3]]/Sqrt[3])"
    );
    assert_eq!(
      interpret("Integrate[1/(x^6*Sqrt[x^2 + 2]), x]").unwrap(),
      "(Sqrt[2 + x^2]*(-3 + 2*x^2 - 2*x^4))/(30*x^5)"
    );
    assert_eq!(
      interpret("Integrate[1/(x^2*Sqrt[9 + 4*x^2]), x]").unwrap(),
      "-1/9*Sqrt[9 + 4*x^2]/x"
    );
    assert_antiderivative("(1 + x)^2/(x^3*Sqrt[1 - x^2])");
  }

  #[test]
  fn radical_over_monomial() {
    assert_eq!(
      interpret("Integrate[Sqrt[4 + x^2]/x^3, x]").unwrap(),
      "-1/2*Sqrt[4 + x^2]/x^2 - ArcTanh[Sqrt[4 + x^2]/2]/4"
    );
    assert_eq!(
      interpret("Integrate[Sqrt[1 + x^2]/x, x]").unwrap(),
      "Sqrt[1 + x^2] - ArcTanh[Sqrt[1 + x^2]]"
    );
  }

  #[test]
  fn integration_by_parts_onto_a_radical() {
    assert_eq!(
      interpret("Integrate[ArcSin[x]/x^2, x]").unwrap(),
      "-(ArcSin[x]/x) - ArcTanh[Sqrt[1 - x^2]]"
    );
    assert_eq!(
      interpret("Integrate[ArcSin[x]/(x^2*Sqrt[1 - x^2]), x]").unwrap(),
      "-((Sqrt[1 - x^2]*ArcSin[x])/x) + Log[x]"
    );
    for f in [
      "Log[x]/(x^2*Sqrt[1 - x^2])",
      "Log[x]/(x^2*Sqrt[1 + x^2])",
      "ArcTan[x]/(x^2*Sqrt[1 - x^2])",
      "ArcTan[x]/(x^2*Sqrt[1 + x^2])",
      "ArcCos[x]/(x^4*Sqrt[1 - x^2])",
    ] {
      assert_antiderivative(f);
    }
  }

  #[test]
  fn odd_part_by_radical_substitution() {
    assert_eq!(
      interpret("Integrate[x/((3 - x^2)*Sqrt[5 - x^2]), x]").unwrap(),
      "ArcTanh[Sqrt[5 - x^2]/Sqrt[2]]/Sqrt[2]"
    );
    assert_eq!(
      interpret("Integrate[x/((5 - x^2)*Sqrt[3 - x^2]), x]").unwrap(),
      "-(ArcTan[Sqrt[3 - x^2]/Sqrt[2]]/Sqrt[2])"
    );
  }

  #[test]
  fn even_part_by_quotient_substitution() {
    assert_eq!(
      interpret("Integrate[(x^2 + 5)/((1 + x^2)^2*Sqrt[1 - x^2]), x]").unwrap(),
      "(x*Sqrt[1 - x^2])/(1 + x^2) + 2*Sqrt[2]*ArcTan[(Sqrt[2]*x)/Sqrt[1 - x^2]]"
    );
    for f in [
      "1/((x^2 + 4)*Sqrt[1 - x^2])",
      "1/((x^2 + 4)*Sqrt[4*x^2 + 1])",
      "1/((x^4 - 1)*Sqrt[x^2 + 2])",
      "1/((2 + x^2)^2*Sqrt[1 + x^2])",
    ] {
      assert_antiderivative(f);
    }
  }

  #[test]
  fn non_even_rational_factor() {
    assert_antiderivative("(1 + x)/((1 - x)^2*Sqrt[1 + x^2])");
    assert_antiderivative("(5 - x)/((3 + 2*x)^5*Sqrt[2 + 3*x^2])");
  }

  #[test]
  fn transcendental_function_of_the_radical() {
    assert_antiderivative("x*Log[1 + Sqrt[1 - x^2]]/Sqrt[1 - x^2]");
  }

  // Derivative-pattern rules keep their forms.
  #[test]
  fn power_derivative_forms_kept() {
    assert_eq!(
      interpret("Integrate[x Sqrt[1 - x^2], x]").unwrap(),
      "-1/3*(1 - x^2)^(3/2)"
    );
  }

  // A primitive built through Sqrt[q] is not used across a zero of q: the
  // range is split there, and each piece takes the one-sided limit at the
  // zero (substituting it directly divided by Sqrt[0], Indeterminate).
  #[test]
  fn definite_integral_across_a_branch_point_is_split_there() {
    assert_eq!(
      interpret("Integrate[1/((x^2 + 4)*Sqrt[1 - x^2]), {x, 0, 2}]").unwrap(),
      "(Pi - I*ArcTanh[Sqrt[5/3]])/(2*Sqrt[5])"
    );
    assert_eq!(
      interpret("Integrate[1/((x^2 + 4)*Sqrt[1 - x^2]), {x, 0, 1}]").unwrap(),
      "Pi/(4*Sqrt[5])"
    );
    assert_eq!(
      interpret("Integrate[1/((x^2 + 4)*Sqrt[1 - x^2]), {x, -1, 1}]").unwrap(),
      "Pi/(2*Sqrt[5])"
    );
  }

  #[test]
  fn definite_integral_inside_the_domain() {
    assert_eq!(
      interpret(
        "Simplify[Integrate[1/(x^2*Sqrt[4 + x^2]), {x, 1, 2}] - \
         (-Sqrt[2] + Sqrt[5])/4]"
      )
      .unwrap(),
      "0"
    );
  }
}

// ∫ (c x^m)^r f(x) dx with the piecewise-constant (c x^m)^r/x^(m r) outside
// (wolframscript-verified).
mod integrate_monomial_radical {
  use super::*;

  #[test]
  fn constant_factor_outside() {
    assert_eq!(
      interpret("Integrate[Sqrt[x^2]*Sin[x], x]").unwrap(),
      "(Sqrt[x^2]*(-(x*Cos[x]) + Sin[x]))/x"
    );
    assert_eq!(
      interpret("Integrate[(4*x^6)^(1/3)*x, x]").unwrap(),
      "(x^2*(x^6)^(1/3))/(2*2^(1/3))"
    );
    assert_eq!(interpret("Integrate[Sqrt[x^2]/x, x]").unwrap(), "Sqrt[x^2]");
  }

  #[test]
  fn symbolic_coefficient() {
    assert_eq!(
      interpret(
        "r = Integrate[Sqrt[a*x^4]/Sqrt[1 + x^2], x]; \
         Chop[N[(D[r, x] - Sqrt[a*x^4]/Sqrt[1 + x^2]) /. {x -> 1/3, a -> 2}]]"
      )
      .unwrap(),
      "0"
    );
  }
}

// Products of two different quadratic radicals as elliptic integrals
// (wolframscript-verified).
mod integrate_elliptic_radical_pair {
  use super::*;

  #[test]
  fn elliptic_f() {
    assert_eq!(
      interpret("Integrate[1/(Sqrt[1 - x^2]*Sqrt[2 + 2*x^2]), x]").unwrap(),
      "EllipticF[ArcSin[x], -1]/Sqrt[2]"
    );
    assert_eq!(
      interpret("Integrate[1/(Sqrt[-1 + x^2]*Sqrt[2 - 4*x^2]), x]").unwrap(),
      "(Sqrt[1 - x^2]*EllipticF[ArcSin[Sqrt[2]*x], 1/2])/(2*Sqrt[-1 + x^2])"
    );
  }

  #[test]
  fn elliptic_e() {
    assert_eq!(
      interpret("Integrate[Sqrt[4 + x^2]/Sqrt[2 + 3*x^2], x]").unwrap(),
      "((-2*I)*EllipticE[I*ArcSinh[Sqrt[3/2]*x], 1/6])/Sqrt[3]"
    );
    assert_eq!(
      interpret("Integrate[Sqrt[-1 + 3*x^2]/Sqrt[2 - 3*x^2], x]").unwrap(),
      "(Sqrt[-1 + 3*x^2]*EllipticE[ArcSin[Sqrt[3/2]*x], 2])/Sqrt[3 - 9*x^2]"
    );
  }

  #[test]
  fn x_squared_numerator() {
    assert_eq!(
      interpret("Integrate[x^2/(Sqrt[4 - x^2]*Sqrt[2 + 3*x^2]), x]").unwrap(),
      "((2*I)*(EllipticE[I*ArcSinh[Sqrt[3/2]*x], -1/6] - \
       EllipticF[I*ArcSinh[Sqrt[3/2]*x], -1/6]))/Sqrt[3]"
    );
  }
}

// Rational functions with repeated irreducible factors by Hermite reduction
// (wolframscript-verified).
mod integrate_rational_hermite {
  use super::*;

  #[test]
  fn repeated_quadratic_factor() {
    assert_eq!(
      interpret("Integrate[(5 + 6*t^2)/(1 + 2*t^2)^2, t]").unwrap(),
      "t/(1 + 2*t^2) + 2*Sqrt[2]*ArcTan[Sqrt[2]*t]"
    );
    assert_eq!(
      interpret("Integrate[(1 - t^2)/(2 - t^2)^2, t]").unwrap(),
      "t/(4*(-2 + t^2)) + (3*ArcTanh[t/Sqrt[2]])/(4*Sqrt[2])"
    );
    assert_eq!(
      interpret("Integrate[1/(t^2 - 2)^2, t]").unwrap(),
      "-1/4*t/(-2 + t^2) + ArcTanh[t/Sqrt[2]]/(4*Sqrt[2])"
    );
  }

  #[test]
  fn with_polynomial_part() {
    assert_eq!(
      interpret("Integrate[t^5/(t^2 + 1)^2, t]").unwrap(),
      "t^2/2 - 1/(2*(1 + t^2)) - Log[1 + t^2]"
    );
  }

  #[test]
  fn higher_multiplicity() {
    assert_eq!(
      interpret(
        "r = Integrate[1/(1 + t^2)^3, t]; {FreeQ[r, Integrate], \
         Together[D[r, t] - 1/(1 + t^2)^3]}"
      )
      .unwrap(),
      "{True, 0}"
    );
  }
}

// A definite integral whose antiderivative has a pole or a jump inside the
// range is not `F(b) - F(a)`. Regression for issue #3462.
mod integrate_interior_singularity {
  use super::*;

  // The antiderivative `-ArcCot[Sinh[x]]` of `1/Cosh[x]` jumps by `Pi` at 0.
  #[test]
  fn antiderivative_jump_is_added() {
    assert_eq!(
      interpret("Integrate[1/Cosh[x], {x, -1, 1}]").unwrap(),
      "Pi - 2*ArcCot[Sinh[1]]"
    );
    assert_eq!(
      interpret("Integrate[1/Cosh[x], {x, -Infinity, Infinity}]").unwrap(),
      "Pi"
    );
    assert_eq!(
      interpret("Integrate[1/Cosh[x], {x, 0, Infinity}]").unwrap(),
      "Pi/2"
    );
    // The jump at an end point of the range counts too.
    assert_eq!(
      interpret("Integrate[1/Cosh[x], {x, -1, 0}]").unwrap(),
      "(Pi - 2*ArcCot[Sinh[1]])/2"
    );
    // A reversed range gives the negated value.
    assert_eq!(
      interpret("Integrate[1/Cosh[x], {x, 1, -1}]").unwrap(),
      "-Pi + 2*ArcCot[Sinh[1]]"
    );
    assert_eq!(
      interpret(
        "Abs[N[Integrate[1/Cosh[x], {x, -1, 1}] - 2 ArcTan[Sinh[1]]]] < 10^-12"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn pole_inside_range_diverges() {
    for (integrand, range) in [
      ("1/x^2", "{x, -1, 1}"),
      ("1/x^2", "{x, -1, 2}"),
      ("1/x^4", "{x, -1, 2}"),
      ("1/Cos[x]^2", "{x, 0, 2}"),
      ("1/x^3", "{x, -1, 1}"),
      ("1/x", "{x, -1, 1}"),
      ("1/x", "{x, -1, 2}"),
      ("1/(x^2 - 1)", "{x, 0, 3}"),
      ("Tan[x]", "{x, 0, 2}"),
      ("1/Sin[x]", "{x, 1, 4}"),
      ("1/x", "{x, 0, 1}"),
      ("1/x", "{x, 1, Infinity}"),
    ] {
      let code = format!("Integrate[{integrand}, {range}]");
      clear_state();
      let result = interpret(&code).unwrap();
      assert!(result.starts_with("Integrate["), "{code} gave {result}");
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs
          .iter()
          .any(|m| m.contains("Integrate::idiv: Integral of ")),
        "expected Integrate::idiv for {code}, got {msgs:?}"
      );
    }
    clear_state();
    assert_eq!(
      interpret("Integrate[1/x^2, {x, -1, 2}]").unwrap(),
      "Integrate[x^(-2), {x, -1, 2}]"
    );
    assert_eq!(
      woxi::get_captured_messages_raw(),
      vec![
        "                              -2\n\
         Integrate::idiv: Integral of x   does not converge on {-1, 2}."
          .to_string()
      ]
    );
  }

  // Integrable singularities and continuous antiderivatives are unchanged.
  #[test]
  fn symbolic_parameter_is_not_examined() {
    assert_eq!(
      interpret("Integrate[(1 + a z^2)/Sqrt[1 - z^2], {z, 0, 1}]").unwrap(),
      "Pi/2 + (a*Pi)/4"
    );
  }

  #[test]
  fn convergent_integrals_are_kept() {
    assert_eq!(interpret("Integrate[1/Sqrt[x], {x, 0, 1}]").unwrap(), "2");
    assert_eq!(
      interpret("Integrate[Sin[x]/x, {x, -1, 1}]").unwrap(),
      "2*SinIntegral[1]"
    );
    assert_eq!(
      interpret("Integrate[Tan[x], {x, 0, 1}]").unwrap(),
      "-Log[Cos[1]]"
    );
    assert_eq!(
      interpret("Integrate[1/(1 + x^2), {x, -Infinity, Infinity}]").unwrap(),
      "Pi"
    );
  }
}

// NIntegrate reports a divergent integral instead of returning a cut-off
// value silently. Regression for issue #3463.
mod nintegrate_divergence {
  use super::nintegrate::assert_quiet_approx;
  use super::*;

  #[test]
  fn divergent_infinite_range_reports_ncvb() {
    for code in [
      "NIntegrate[x, {x, 0, Infinity}]",
      "NIntegrate[1/x, {x, 1, Infinity}]",
      "NIntegrate[x, {x, -Infinity, Infinity}]",
      "NIntegrate[1/Sqrt[x + 1], {x, 1, Infinity}]",
      "NIntegrate[1/x, {x, -Infinity, -1}]",
    ] {
      assert_eq!(
        interpret(&format!("Check[{code}, failed, NIntegrate::ncvb]")).unwrap(),
        "failed",
        "{code}"
      );
    }
  }

  #[test]
  fn pole_inside_range_reports_ncvb() {
    for code in [
      "NIntegrate[1/x, {x, -1, 1}]",
      "NIntegrate[1/x^3, {x, -1, 1}]",
      "NIntegrate[1/x^2, {x, -1, 2}]",
      "NIntegrate[1/x^3, {x, 0, 1}]",
      "NIntegrate[Tan[x], {x, 0, 2}]",
      "NIntegrate[Tan[x], {x, 0, Pi/2}]",
    ] {
      assert_eq!(
        interpret(&format!("Check[{code}, failed, NIntegrate::ncvb]")).unwrap(),
        "failed",
        "{code}"
      );
    }
  }

  #[test]
  fn convergent_integrals_stay_quiet() {
    for (code, expected) in [
      ("NIntegrate[1/x^2, {x, 1, Infinity}]", 1.0),
      (
        "NIntegrate[Exp[-x^2], {x, -Infinity, Infinity}]",
        1.772453850905516,
      ),
      ("NIntegrate[1/Sqrt[x], {x, 0, 1}]", 2.0),
      ("NIntegrate[Log[x], {x, 0, 1}]", -1.0),
      ("NIntegrate[Sin[x]/x, {x, -1, 1}]", 1.892166140734366),
      ("NIntegrate[1/Sqrt[Abs[x]], {x, -1, 1}]", 4.0),
    ] {
      assert_quiet_approx(code, expected, 1e-8);
    }
  }

  // An odd integrand over a range symmetric about 0 is 0 by symmetry. Only
  // the right half is integrated: when it diverges, its `::ncvb` is followed
  // by `::oidiv`, and the result is still `0.`, as in Wolfram.
  #[test]
  fn divergent_odd_integrand_reports_oidiv() {
    for code in [
      "NIntegrate[1/x, {x, -1, 1}]",
      "NIntegrate[1/x, {x, 1, -1}]",
      "NIntegrate[1/x^3, {x, -1, 1}]",
      "NIntegrate[Sin[x]/x^2, {x, -1, 1}]",
      "NIntegrate[x Sin[x]^2/(x^2 - 1)^2, {x, -2, 2}]",
      "NIntegrate[x, {x, -Infinity, Infinity}]",
      "NIntegrate[x/(1 + x^2), {x, -Infinity, Infinity}]",
      "NIntegrate[x^3/(1 + x^2), {x, -Infinity, Infinity}]",
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), "0.", "{code}");
      let msgs = woxi::get_captured_messages_raw();
      let ncvb = msgs.iter().position(|m| m.contains("NIntegrate::ncvb:"));
      let oidiv = msgs.iter().position(|m| {
        m.contains("NIntegrate::oidiv: The odd integrand ")
          && m.contains(
            " is being considered as zero over the specified region but may \
           actually be divergent.",
          )
      });
      assert!(
        matches!((ncvb, oidiv), (Some(a), Some(b)) if a < b),
        "{code}: {msgs:?}"
      );
      assert_eq!(
        interpret(&format!("Check[{code}, failed, NIntegrate::oidiv]"))
          .unwrap(),
        "failed",
        "{code}"
      );
    }
  }

  #[test]
  fn oidiv_shows_the_integrand_as_written() {
    clear_state();
    assert_eq!(
      interpret(
        "Quiet[NIntegrate[x, {x, -Infinity, Infinity}], NIntegrate::ncvb]"
      )
      .unwrap(),
      "0."
    );
    assert_eq!(
      woxi::get_captured_messages_raw(),
      vec![
        "NIntegrate::oidiv: The odd integrand x is being considered as zero \
         over the specified region but may actually be divergent."
      ]
    );
    // A symbol holding the integrand is shown by name.
    clear_state();
    interpret("g = 1/x^3").unwrap();
    assert_eq!(
      interpret("Quiet[NIntegrate[g, {x, -1, 1}], NIntegrate::ncvb]").unwrap(),
      "0."
    );
    assert_eq!(
      woxi::get_captured_messages_raw(),
      vec![
        "NIntegrate::oidiv: The odd integrand g is being considered as zero \
         over the specified region but may actually be divergent."
      ]
    );
    // `1/x^3` as written, not the evaluated `x^-3`.
    clear_state();
    interpret("Quiet[NIntegrate[1/x^3, {x, -1, 1}], NIntegrate::ncvb]")
      .unwrap();
    let msgs = woxi::get_captured_messages_raw();
    assert_eq!(msgs.len(), 1, "{msgs:?}");
    assert!(
      msgs[0].contains("integrand -- is") && !msgs[0].contains("-3"),
      "{msgs:?}"
    );
  }

  #[test]
  fn convergent_odd_integrand_is_quietly_zero() {
    for code in [
      "NIntegrate[x, {x, -1, 1}]",
      "NIntegrate[x^3, {x, -2, 2}]",
      "NIntegrate[Tan[x], {x, -1.5, 1.5}]",
      "NIntegrate[x Exp[-x^2], {x, -Infinity, Infinity}]",
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), "0.", "{code}");
      assert_eq!(
        woxi::get_captured_messages_raw(),
        Vec::<String>::new(),
        "{code}"
      );
    }
  }

  // With `Exclusions`, Wolfram reports the half range's `::ncvb` but no
  // `::oidiv`.
  #[test]
  fn odd_integrand_with_exclusions_reports_only_ncvb() {
    clear_state();
    assert_eq!(
      interpret("NIntegrate[1/x, {x, -1, 1}, Exclusions -> {x == 0}]").unwrap(),
      "0."
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("NIntegrate::ncvb:")),
      "{msgs:?}"
    );
    assert!(
      !msgs.iter().any(|m| m.contains("NIntegrate::oidiv:")),
      "{msgs:?}"
    );
  }

  // A range that is not symmetric about 0 is integrated as a whole.
  #[test]
  fn asymmetric_range_has_no_oidiv() {
    for code in [
      "NIntegrate[1/x, {x, -1, 2}]",
      "NIntegrate[1/x, {x, -1, 0, 1}]",
    ] {
      clear_state();
      assert_eq!(
        interpret(&format!("Check[{code}, failed, NIntegrate::ncvb]")).unwrap(),
        "failed",
        "{code}"
      );
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        !msgs.iter().any(|m| m.contains("NIntegrate::oidiv:")),
        "{msgs:?}"
      );
    }
  }

  #[test]
  fn nintegrate_is_hold_all() {
    assert_eq!(
      interpret("Attributes[NIntegrate]").unwrap(),
      "{HoldAll, Protected}"
    );
    // The variable is local even when it has a value outside.
    assert_eq!(
      interpret("x = 5; r = NIntegrate[x^2, {x, 0, 3}]; Clear[x]; Round[r]")
        .unwrap(),
      "9"
    );
  }
}

// An antiderivative with no value at a finite bound (`x Log[x]` at 0 is
// `0 (-Infinity)`) takes its one-sided limit from inside the range.
mod integrate_bound_limit {
  use super::*;

  #[test]
  fn log_integral_from_zero() {
    clear_state();
    assert_eq!(interpret("Integrate[Log[x], {x, 0, 1}]").unwrap(), "-1");
    assert_eq!(woxi::get_captured_messages_raw(), Vec::<String>::new());
    assert_eq!(interpret("Integrate[x Log[x], {x, 0, 1}]").unwrap(), "-1/4");
    assert_eq!(interpret("Integrate[Log[x], {x, 1, 0}]").unwrap(), "1");
  }
}
