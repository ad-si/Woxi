use super::*;

mod cauchy_distribution {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("CauchyDistribution[0, 1]").unwrap(),
      "CauchyDistribution[0, 1]"
    );
  }

  #[test]
  fn pdf_at_zero() {
    assert_eq!(
      interpret("PDF[CauchyDistribution[0, 1], 0]").unwrap(),
      "Pi^(-1)"
    );
  }

  #[test]
  fn cdf_at_zero() {
    assert_eq!(
      interpret("CDF[CauchyDistribution[0, 1], 0]").unwrap(),
      "1/2"
    );
  }

  #[test]
  fn cdf_at_one_numeric() {
    let result = interpret("N[CDF[CauchyDistribution[0, 1], 1]]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.75).abs() < 1e-10);
  }

  #[test]
  fn mean_indeterminate() {
    assert_eq!(
      interpret("Mean[CauchyDistribution[0, 1]]").unwrap(),
      "Indeterminate"
    );
  }

  #[test]
  fn variance_indeterminate() {
    assert_eq!(
      interpret("Variance[CauchyDistribution[0, 1]]").unwrap(),
      "Indeterminate"
    );
  }

  #[test]
  fn pdf_with_params_numeric() {
    let result = interpret("N[PDF[CauchyDistribution[2, 3], 0]]").unwrap();
    let val: f64 = result.parse().unwrap();
    let expected = 3.0 / (13.0 * std::f64::consts::PI);
    assert!((val - expected).abs() < 1e-10);
  }

  // Quantile[CauchyDistribution[a, b], q] = a + b Tan[Pi (q - 1/2)].
  #[test]
  fn quantile_standard() {
    assert_eq!(
      interpret("Quantile[CauchyDistribution[0, 1], 1/2]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[CauchyDistribution[0, 1], 1/4]").unwrap(),
      "-1"
    );
    assert_eq!(
      interpret("Quantile[CauchyDistribution[0, 1], 3/4]").unwrap(),
      "1"
    );
    // A non-special probability keeps the exact Tan value.
    assert_eq!(
      interpret("Quantile[CauchyDistribution[0, 1], 1/3]").unwrap(),
      "-(1/Sqrt[3])"
    );
  }

  #[test]
  fn quantile_with_params() {
    // a + b Tan[-Pi/4] = 2 - 3 = -1.
    assert_eq!(
      interpret("Quantile[CauchyDistribution[2, 3], 1/4]").unwrap(),
      "-1"
    );
    assert_eq!(
      interpret("Quantile[CauchyDistribution[5, 2], 1/2]").unwrap(),
      "5"
    );
  }

  // The boundaries map to the infinite tails.
  #[test]
  fn quantile_boundaries() {
    assert_eq!(
      interpret("Quantile[CauchyDistribution[0, 1], 0]").unwrap(),
      "-Infinity"
    );
    assert_eq!(
      interpret("Quantile[CauchyDistribution[0, 1], 1]").unwrap(),
      "Infinity"
    );
  }
}

mod distribution_list_threading {
  use super::*;

  // CDF of a univariate distribution at a list of points threads, rather than
  // leaking the list into a Piecewise condition (the discrete-distribution
  // bug).
  #[test]
  fn cdf_threads_over_value_list() {
    assert_eq!(
      interpret("CDF[PoissonDistribution[3], {1, 2, 3}]").unwrap(),
      "{4/E^3, 17/(2*E^3), 13/E^3}"
    );
    // Scalar form unchanged.
    assert_eq!(
      interpret("CDF[PoissonDistribution[3], 2]").unwrap(),
      "17/(2*E^3)"
    );
  }

  // Quantile of a distribution at a list of probabilities threads.
  #[test]
  fn quantile_threads_over_probability_list() {
    assert_eq!(
      interpret("Quantile[ExponentialDistribution[1], {1/2, 3/4}]").unwrap(),
      "{Log[2], Log[4]}"
    );
    // Scalar form unchanged.
    assert_eq!(
      interpret("Quantile[ExponentialDistribution[1], 1/2]").unwrap(),
      "Log[2]"
    );
  }

  // PDF of a univariate (discrete) distribution at a list of points threads,
  // rather than leaking the list into a Piecewise condition.
  #[test]
  fn pdf_threads_over_value_list() {
    assert_eq!(
      interpret("PDF[PoissonDistribution[3], {1, 2, 3}]").unwrap(),
      "{3/E^3, 9/(2*E^3), 9/(2*E^3)}"
    );
    // Scalar form unchanged.
    assert_eq!(
      interpret("PDF[PoissonDistribution[3], 2]").unwrap(),
      "9/(2*E^3)"
    );
  }

  // InverseCDF threads over a list of probabilities.
  #[test]
  fn inverse_cdf_threads_over_probability_list() {
    assert_eq!(
      interpret("InverseCDF[NormalDistribution[], {1/4, 1/2}]").unwrap(),
      "{-(Sqrt[2]*InverseErfc[1/2]), 0}"
    );
  }

  // Operator (curried) forms: f[dist][x] == f[dist, x].
  #[test]
  fn operator_forms() {
    assert_eq!(
      interpret("CDF[PoissonDistribution[3]][2]").unwrap(),
      "17/(2*E^3)"
    );
    assert_eq!(
      interpret("PDF[NormalDistribution[]][0]").unwrap(),
      "1/Sqrt[2*Pi]"
    );
    assert_eq!(
      interpret("Quantile[NormalDistribution[]][1/2]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("SurvivalFunction[ExponentialDistribution[1]][2]").unwrap(),
      "E^(-2)"
    );
    // The operator form composes with value-list threading.
    assert_eq!(
      interpret("CDF[PoissonDistribution[3]][{1, 2, 3}]").unwrap(),
      "{4/E^3, 17/(2*E^3), 13/E^3}"
    );
  }
}

mod hypoexponential_distribution {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("HypoexponentialDistribution[{1, 2, 3}]").unwrap(),
      "HypoexponentialDistribution[{1, 2, 3}]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(
      interpret("Head[HypoexponentialDistribution]").unwrap(),
      "Symbol"
    );
  }

  #[test]
  fn median_single_rate_collapses_to_exponential() {
    // HypoexponentialDistribution[{lambda}] = ExponentialDistribution[lambda].
    assert_eq!(
      interpret("Median[HypoexponentialDistribution[{2}]]").unwrap(),
      "Log[2]/2"
    );
  }

  #[test]
  fn median_two_rates_log2() {
    // For rates {2, 3}, F(Log[2]) = 1/2 exactly, so Median = Log[2].
    assert_eq!(
      interpret("Median[HypoexponentialDistribution[{2, 3}]]").unwrap(),
      "Log[2]"
    );
  }

  #[test]
  fn median_three_rates_log2() {
    // For rates {3, 4, 5}, the CDF at Log[2] is exactly 1/2.
    assert_eq!(
      interpret("Median[HypoexponentialDistribution[{3, 4, 5}]]").unwrap(),
      "Log[2]"
    );
  }

  #[test]
  fn median_rates_without_log2_root_stays_symbolic() {
    // For {3, 4} the CDF at Log[2] is 5/16 ≠ 1/2, so we don't have a
    // closed form here; Woxi leaves it unevaluated.
    let result =
      interpret("Median[HypoexponentialDistribution[{3, 4}]]").unwrap();
    assert!(
      result.contains("Median"),
      "expected unevaluated, got {result}"
    );
  }
}

mod geometric_distribution {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("GeometricDistribution[1/3]").unwrap(),
      "GeometricDistribution[1/3]"
    );
  }

  #[test]
  fn mean() {
    assert_eq!(interpret("Mean[GeometricDistribution[1/3]]").unwrap(), "2");
  }

  // wolframscript returns the mean in the expanded Apart form, not (1-p)/p.
  #[test]
  fn mean_symbolic() {
    assert_eq!(
      interpret("Mean[GeometricDistribution[p]]").unwrap(),
      "-1 + p^(-1)"
    );
  }

  #[test]
  fn variance() {
    assert_eq!(
      interpret("Variance[GeometricDistribution[1/3]]").unwrap(),
      "6"
    );
  }

  // The variance keeps the combined-fraction form (unlike the mean).
  #[test]
  fn variance_symbolic() {
    assert_eq!(
      interpret("Variance[GeometricDistribution[p]]").unwrap(),
      "(1 - p)/p^2"
    );
  }

  #[test]
  fn pdf_at_5() {
    assert_eq!(
      interpret("PDF[GeometricDistribution[1/3], 5]").unwrap(),
      "32/729"
    );
  }

  #[test]
  fn cdf_at_5() {
    assert_eq!(
      interpret("CDF[GeometricDistribution[1/3], 5]").unwrap(),
      "665/729"
    );
  }

  #[test]
  fn pdf_at_0() {
    assert_eq!(
      interpret("PDF[GeometricDistribution[1/3], 0]").unwrap(),
      "1/3"
    );
  }

  #[test]
  fn cdf_at_0() {
    assert_eq!(
      interpret("CDF[GeometricDistribution[1/3], 0]").unwrap(),
      "1/3"
    );
  }

  #[test]
  fn standard_deviation() {
    assert_eq!(
      interpret("StandardDeviation[GeometricDistribution[1/3]]").unwrap(),
      "Sqrt[6]"
    );
  }

  // Skewness = (2 - p)/Sqrt[1 - p].
  #[test]
  fn skewness() {
    assert_eq!(
      interpret("Skewness[GeometricDistribution[p]]").unwrap(),
      "(2 - p)/Sqrt[1 - p]"
    );
    assert_eq!(
      interpret("Skewness[GeometricDistribution[1/2]]").unwrap(),
      "3/Sqrt[2]"
    );
    assert_eq!(
      interpret("Skewness[GeometricDistribution[1/3]]").unwrap(),
      "5/Sqrt[6]"
    );
  }

  // Kurtosis = 3 + (6 - 6 p + p^2)/(1 - p).
  #[test]
  fn kurtosis() {
    assert_eq!(
      interpret("Kurtosis[GeometricDistribution[p]]").unwrap(),
      "3 + (6 - 6*p + p^2)/(1 - p)"
    );
    assert_eq!(
      interpret("Kurtosis[GeometricDistribution[1/2]]").unwrap(),
      "19/2"
    );
    assert_eq!(
      interpret("Kurtosis[GeometricDistribution[1/3]]").unwrap(),
      "55/6"
    );
  }
}

mod log_series_distribution {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("LogSeriesDistribution[1/2]").unwrap(),
      "LogSeriesDistribution[1/2]"
    );
  }

  // PDF[LogSeriesDistribution[t], k] =
  //   Piecewise[{{-(t^k/(k Log[1 - t])), k >= 1}}, 0]
  #[test]
  fn pdf_symbolic() {
    assert_eq!(
      interpret("PDF[LogSeriesDistribution[t], k]").unwrap(),
      "Piecewise[{{-(t^k/(k*Log[1 - t])), k >= 1}}, 0]"
    );
  }

  #[test]
  fn pdf_numeric() {
    assert_eq!(
      interpret("PDF[LogSeriesDistribution[1/2], 1]").unwrap(),
      "1/(2*Log[2])"
    );
    assert_eq!(
      interpret("PDF[LogSeriesDistribution[1/2], 3]").unwrap(),
      "1/(24*Log[2])"
    );
  }

  // Outside the support (k < 1) the PMF is 0, with no spurious Power::infy
  // message from the k-in-the-denominator density.
  #[test]
  fn pdf_below_support() {
    assert_eq!(
      interpret("PDF[LogSeriesDistribution[1/2], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("PDF[LogSeriesDistribution[1/2], -2]").unwrap(),
      "0"
    );
  }

  // CDF[LogSeriesDistribution[t], k] =
  //   Piecewise[{{1 + Beta[t, 1 + Floor[k], 0]/Log[1 - t], k >= 1}}, 0]
  #[test]
  fn cdf_symbolic() {
    assert_eq!(
      interpret("CDF[LogSeriesDistribution[t], k]").unwrap(),
      "Piecewise[{{1 + Beta[t, 1 + Floor[k], 0]/Log[1 - t], k >= 1}}, 0]"
    );
  }

  #[test]
  fn cdf_below_support() {
    assert_eq!(
      interpret("CDF[LogSeriesDistribution[1/2], 0]").unwrap(),
      "0"
    );
  }

  // Mean = -(t/((1 - t) Log[1 - t])).
  #[test]
  fn mean_symbolic() {
    assert_eq!(
      interpret("Mean[LogSeriesDistribution[t]]").unwrap(),
      "-(t/((1 - t)*Log[1 - t]))"
    );
  }

  #[test]
  fn mean_numeric() {
    assert_eq!(
      interpret("Mean[LogSeriesDistribution[1/2]]").unwrap(),
      "Log[2]^(-1)"
    );
  }

  // Variance = -((t (t + Log[1 - t]))/((-1 + t)^2 Log[1 - t]^2)).
  #[test]
  fn variance_symbolic() {
    assert_eq!(
      interpret("Variance[LogSeriesDistribution[t]]").unwrap(),
      "-((t*(t + Log[1 - t]))/((-1 + t)^2*Log[1 - t]^2))"
    );
  }

  // theta must lie in (0, 1); otherwise the distribution is invalid.
  #[test]
  fn distribution_parameter_q() {
    assert_eq!(
      interpret("DistributionParameterQ[LogSeriesDistribution[1/2]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("DistributionParameterQ[LogSeriesDistribution[2]]").unwrap(),
      "False"
    );
  }
}

mod nakagami_distribution {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("NakagamiDistribution[2, 3]").unwrap(),
      "NakagamiDistribution[2, 3]"
    );
  }

  // PDF[NakagamiDistribution[m, w], x] = Piecewise[{{
  //   (2 (m/w)^m x^(-1 + 2 m))/(E^((m x^2)/w) Gamma[m]), x > 0}}, 0]
  #[test]
  fn pdf_symbolic() {
    assert_eq!(
      interpret("PDF[NakagamiDistribution[m, w], x]").unwrap(),
      "Piecewise[{{(2*(m/w)^m*x^(-1 + 2*m))/(E^((m*x^2)/w)*Gamma[m]), \
       x > 0}}, 0]"
    );
  }

  #[test]
  fn pdf_numeric() {
    assert_eq!(
      interpret("PDF[NakagamiDistribution[2, 3], 1]").unwrap(),
      "8/(9*E^(2/3))"
    );
  }

  // Outside the support (x <= 0) the density is 0.
  #[test]
  fn pdf_below_support() {
    assert_eq!(
      interpret("PDF[NakagamiDistribution[2, 3], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("PDF[NakagamiDistribution[2, 3], -1]").unwrap(),
      "0"
    );
  }

  // CDF[NakagamiDistribution[m, w], x] =
  //   Piecewise[{{GammaRegularized[m, 0, (m x^2)/w], x > 0}}, 0]
  #[test]
  fn cdf_symbolic() {
    assert_eq!(
      interpret("CDF[NakagamiDistribution[m, w], x]").unwrap(),
      "Piecewise[{{GammaRegularized[m, 0, (m*x^2)/w], x > 0}}, 0]"
    );
  }

  #[test]
  fn cdf_numeric() {
    assert_eq!(
      interpret("CDF[NakagamiDistribution[2, 3], 1]").unwrap(),
      "GammaRegularized[2, 0, 2/3]"
    );
  }

  // Mean = (Sqrt[w] Pochhammer[m, 1/2])/Sqrt[m].
  #[test]
  fn mean_symbolic() {
    assert_eq!(
      interpret("Mean[NakagamiDistribution[m, w]]").unwrap(),
      "(Sqrt[w]*Pochhammer[m, 1/2])/Sqrt[m]"
    );
  }

  // Variance = w - (w Pochhammer[m, 1/2]^2)/m.
  #[test]
  fn variance_symbolic() {
    assert_eq!(
      interpret("Variance[NakagamiDistribution[m, w]]").unwrap(),
      "w - (w*Pochhammer[m, 1/2]^2)/m"
    );
  }

  #[test]
  fn variance_numeric() {
    assert_eq!(
      interpret("Variance[NakagamiDistribution[2, 3]]").unwrap(),
      "3 - (27*Pi)/32"
    );
  }

  // m and w must both be positive.
  #[test]
  fn distribution_parameter_q() {
    assert_eq!(
      interpret("DistributionParameterQ[NakagamiDistribution[2, 3]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("DistributionParameterQ[NakagamiDistribution[-1, 3]]").unwrap(),
      "False"
    );
  }
}

mod log_logistic_distribution {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("LogLogisticDistribution[2, 3]").unwrap(),
      "LogLogisticDistribution[2, 3]"
    );
  }

  // PDF[LogLogisticDistribution[g, s], x] = Piecewise[{{
  //   (g x^(-1 + g))/(s^g (1 + (x/s)^g)^2), x > 0}}, 0]
  #[test]
  fn pdf_symbolic() {
    assert_eq!(
      interpret("PDF[LogLogisticDistribution[g, s], x]").unwrap(),
      "Piecewise[{{(g*x^(-1 + g))/(s^g*(1 + (x/s)^g)^2), x > 0}}, 0]"
    );
  }

  #[test]
  fn pdf_numeric() {
    assert_eq!(
      interpret("PDF[LogLogisticDistribution[2, 3], 1]").unwrap(),
      "9/50"
    );
  }

  // Outside the support (x <= 0) the density is 0.
  #[test]
  fn pdf_below_support() {
    assert_eq!(
      interpret("PDF[LogLogisticDistribution[2, 3], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("PDF[LogLogisticDistribution[2, 3], -1]").unwrap(),
      "0"
    );
  }

  // CDF[LogLogisticDistribution[g, s], x] =
  //   Piecewise[{{(1 + (x/s)^(-g))^(-1), x > 0}}, 0]
  #[test]
  fn cdf_symbolic() {
    assert_eq!(
      interpret("CDF[LogLogisticDistribution[g, s], x]").unwrap(),
      "Piecewise[{{(1 + (x/s)^(-g))^(-1), x > 0}}, 0]"
    );
  }

  #[test]
  fn cdf_numeric() {
    assert_eq!(
      interpret("CDF[LogLogisticDistribution[2, 3], 1]").unwrap(),
      "1/10"
    );
  }

  #[test]
  fn cdf_below_support() {
    assert_eq!(
      interpret("CDF[LogLogisticDistribution[2, 3], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("CDF[LogLogisticDistribution[2, 3], -1]").unwrap(),
      "0"
    );
  }

  // Mean = Piecewise[{{(Pi s Csc[Pi/g])/g, g > 1}}, Indeterminate].
  #[test]
  fn mean_symbolic() {
    assert_eq!(
      interpret("Mean[LogLogisticDistribution[g, s]]").unwrap(),
      "Piecewise[{{(Pi*s*Csc[Pi/g])/g, g > 1}}, Indeterminate]"
    );
  }

  #[test]
  fn mean_numeric() {
    assert_eq!(
      interpret("Mean[LogLogisticDistribution[2, 3]]").unwrap(),
      "(3*Pi)/2"
    );
  }

  // Variance = Piecewise[{{(Pi s^2 (-(Pi Csc[Pi/g]^2) + 2 g Csc[(2 Pi)/g]))/g^2,
  //   g > 2}}, Indeterminate]. Woxi's Times canonicalizer orders the inner Plus
  // terms differently from WL (2 g Csc[...] first); value-correct, form only.
  #[test]
  fn variance_symbolic() {
    assert_eq!(
      interpret("Variance[LogLogisticDistribution[g, s]]").unwrap(),
      "Piecewise[{{(Pi*s^2*(-(Pi*Csc[Pi/g]^2) + 2*g*Csc[(2*Pi)/g]))/g^2, \
       g > 2}}, Indeterminate]"
    );
  }

  // Numeric variance: WL prints 4 (...) Pi, Woxi 4 Pi (...); value-correct.
  #[test]
  fn variance_numeric() {
    assert_eq!(
      interpret("Variance[LogLogisticDistribution[3, 2]]").unwrap(),
      "(4*(4*Sqrt[3] - (4*Pi)/3)*Pi)/9"
    );
  }

  // g and s must both be positive.
  #[test]
  fn distribution_parameter_q() {
    assert_eq!(
      interpret("DistributionParameterQ[LogLogisticDistribution[2, 3]]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("DistributionParameterQ[LogLogisticDistribution[-1, 3]]")
        .unwrap(),
      "False"
    );
  }
}

mod standard_deviation_symbolic_distributions {
  use super::*;

  // Variance is sigma^2; the standard deviation must simplify Sqrt[sigma^2]
  // to sigma (distribution parameters are positive, so no Abs).
  #[test]
  fn normal_symbolic_sigma() {
    assert_eq!(
      interpret("StandardDeviation[NormalDistribution[mu, sigma]]").unwrap(),
      "sigma"
    );
  }

  // Variance is a bare symbol (lambda); the standard deviation is Sqrt[lambda].
  #[test]
  fn poisson_symbolic_lambda() {
    assert_eq!(
      interpret("StandardDeviation[PoissonDistribution[lambda]]").unwrap(),
      "Sqrt[lambda]"
    );
  }

  // Variance is (1-p)/p^2; the p^2 in the denominator comes out as 1/p.
  #[test]
  fn geometric_symbolic_p() {
    assert_eq!(
      interpret("StandardDeviation[GeometricDistribution[p]]").unwrap(),
      "Sqrt[1 - p]/p"
    );
  }

  // Variance is n*p*(1-p); nothing is a perfect square, so it stays under Sqrt.
  #[test]
  fn binomial_symbolic() {
    assert_eq!(
      interpret("StandardDeviation[BinomialDistribution[n, p]]").unwrap(),
      "Sqrt[n*(1 - p)*p]"
    );
  }
}

mod censored_distribution {
  use super::*;

  #[test]
  fn with_normal() {
    assert_eq!(
      interpret("CensoredDistribution[{1, 5}, NormalDistribution[]]").unwrap(),
      "CensoredDistribution[{1, 5}, NormalDistribution[0, 1]]"
    );
  }

  #[test]
  fn with_explicit_normal() {
    assert_eq!(
      interpret("CensoredDistribution[{-2, 2}, NormalDistribution[0, 1]]")
        .unwrap(),
      "CensoredDistribution[{-2, 2}, NormalDistribution[0, 1]]"
    );
  }

  #[test]
  fn with_exponential() {
    assert_eq!(
      interpret("CensoredDistribution[{0, 10}, ExponentialDistribution[1]]")
        .unwrap(),
      "CensoredDistribution[{0, 10}, ExponentialDistribution[1]]"
    );
  }

  #[test]
  fn with_infinity_bounds() {
    assert_eq!(
      interpret("CensoredDistribution[{-Infinity, 5}, NormalDistribution[]]")
        .unwrap(),
      "CensoredDistribution[{-Infinity, 5}, NormalDistribution[0, 1]]"
    );
  }
}

mod out_of_range_parameters {
  use super::*;

  /// A distribution whose scale or shape is not strictly positive is
  /// refused where it would be *used*: Wolfram reports `<Dist>::posprm`
  /// naming the first offending parameter and leaves the call unevaluated.
  /// Woxi used to compute with it — `PDF[NormalDistribution[0, -1], 0.3]`
  /// came back as a negative probability density.
  #[test]
  fn using_one_reports_posprm_and_stays_unevaluated() {
    for (code, dist, value, position) in [
      (
        "PDF[NormalDistribution[0, -1], 0.3]",
        "NormalDistribution[0, -1]",
        "-1",
        2,
      ),
      (
        "CDF[GammaDistribution[-1, 2], 0.3]",
        "GammaDistribution[-1, 2]",
        "-1",
        1,
      ),
      (
        "Quantile[BetaDistribution[4, -1], 0.5]",
        "BetaDistribution[4, -1]",
        "-1",
        2,
      ),
      (
        "Mean[WeibullDistribution[1, -2]]",
        "WeibullDistribution[1, -2]",
        "-2",
        2,
      ),
      (
        "Variance[ChiSquareDistribution[-1]]",
        "ChiSquareDistribution[-1]",
        "-1",
        1,
      ),
      // Zero is not positive either.
      (
        "PDF[ExponentialDistribution[0], 1]",
        "ExponentialDistribution[0]",
        "0",
        1,
      ),
    ] {
      let result = woxi::interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, code, "{code} must stay unevaluated");
      let head = dist.split('[').next().unwrap();
      let expected = format!(
        "{head}::posprm: Parameter {value} at position {position} in {dist} \
         is expected to be positive."
      );
      assert!(
        result.warnings.iter().any(|w| w.contains(&expected)),
        "{code}: expected {expected:?}, got {:?}",
        result.warnings
      );
    }
  }

  /// Valid parameters are untouched, and a symbolic one says nothing either
  /// way — only a value known to be non-positive is refused.
  #[test]
  fn valid_and_symbolic_parameters_are_left_alone() {
    assert_eq!(interpret("Mean[NormalDistribution[3, 2]]").unwrap(), "3");
    assert_eq!(
      interpret("PDF[ExponentialDistribution[2], 0]").unwrap(),
      "2"
    );
    let symbolic =
      woxi::interpret_with_stdout("Mean[NormalDistribution[0, s]]").unwrap();
    assert!(
      !symbolic.warnings.iter().any(|w| w.contains("posprm")),
      "a symbolic parameter must not be refused: {:?}",
      symbolic.warnings
    );
  }
}

mod distribution_parameter_q {
  use super::*;

  #[test]
  fn normal_valid() {
    assert_eq!(
      interpret("DistributionParameterQ[NormalDistribution[0, 1]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn normal_invalid() {
    assert_eq!(
      interpret("DistributionParameterQ[NormalDistribution[0, -1]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn exponential_valid() {
    assert_eq!(
      interpret("DistributionParameterQ[ExponentialDistribution[1]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn exponential_invalid() {
    assert_eq!(
      interpret("DistributionParameterQ[ExponentialDistribution[-1]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn poisson_valid() {
    assert_eq!(
      interpret("DistributionParameterQ[PoissonDistribution[5]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn bernoulli_valid() {
    assert_eq!(
      interpret("DistributionParameterQ[BernoulliDistribution[0.5]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn bernoulli_invalid() {
    assert_eq!(
      interpret("DistributionParameterQ[BernoulliDistribution[2]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn uniform_valid() {
    assert_eq!(
      interpret("DistributionParameterQ[UniformDistribution[{0, 1}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn non_distribution() {
    assert_eq!(
      interpret("DistributionParameterQ[42]").unwrap(),
      "DistributionParameterQ[42]"
    );
  }

  #[test]
  fn binomial_valid() {
    assert_eq!(
      interpret("DistributionParameterQ[BinomialDistribution[10, 0.6]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn normal_defaults() {
    assert_eq!(
      interpret("DistributionParameterQ[NormalDistribution[]]").unwrap(),
      "True"
    );
  }
}

mod moving_average {
  use super::*;

  #[test]
  fn basic_integers() {
    assert_eq!(
      interpret("MovingAverage[{1, 2, 3, 4, 5}, 3]").unwrap(),
      "{2, 3, 4}"
    );
  }

  #[test]
  fn window_two() {
    assert_eq!(
      interpret("MovingAverage[{1, 2, 3, 4, 5, 6}, 2]").unwrap(),
      "{3/2, 5/2, 7/2, 9/2, 11/2}"
    );
  }

  #[test]
  fn symbolic() {
    assert_eq!(
      interpret("MovingAverage[{a, b, c, d}, 2]").unwrap(),
      "{(a + b)/2, (b + c)/2, (c + d)/2}"
    );
  }

  #[test]
  fn window_equals_length() {
    assert_eq!(interpret("MovingAverage[{1, 2, 3}, 3]").unwrap(), "{2}");
  }

  #[test]
  fn weighted_symbolic() {
    // MovingAverage[list, {w1, w2}] = weighted average over a sliding
    // window of width 2; denominator is Sum[wi].
    assert_eq!(
      interpret("MovingAverage[{a, b, c, d, e}, {1, 2}]").unwrap(),
      "{(a + 2*b)/3, (b + 2*c)/3, (c + 2*d)/3, (d + 2*e)/3}"
    );
  }

  #[test]
  fn weighted_numeric() {
    // Concrete weights and values.
    assert_eq!(
      interpret("MovingAverage[{1, 2, 3, 4}, {1, 2}]").unwrap(),
      "{5/3, 8/3, 11/3}"
    );
  }

  #[test]
  fn weighted_three_taps() {
    // Three-tap weights {1, 1, 1} matches the unweighted window-3 case.
    assert_eq!(
      interpret("MovingAverage[{1, 2, 3, 4, 5}, {1, 1, 1}]").unwrap(),
      "{2, 3, 4}"
    );
  }
}

mod moving_median {
  use super::*;

  #[test]
  fn basic_integers() {
    assert_eq!(
      interpret("MovingMedian[{1, 2, 3, 4, 5}, 3]").unwrap(),
      "{2, 3, 4}"
    );
  }

  #[test]
  fn window_two() {
    assert_eq!(
      interpret("MovingMedian[{1, 2, 3, 4, 5, 6}, 2]").unwrap(),
      "{3/2, 5/2, 7/2, 9/2, 11/2}"
    );
  }

  #[test]
  fn window_equals_length() {
    assert_eq!(interpret("MovingMedian[{1, 2, 3}, 3]").unwrap(), "{2}");
  }
}

mod mean_deviation {
  use super::*;

  #[test]
  fn basic_list() {
    assert_eq!(interpret("MeanDeviation[{1, 2, 3, 4, 5}]").unwrap(), "6/5");
  }

  #[test]
  fn even_list() {
    assert_eq!(interpret("MeanDeviation[{2, 4, 6, 8}]").unwrap(), "2");
  }

  #[test]
  fn identical_values() {
    assert_eq!(interpret("MeanDeviation[{5, 5, 5}]").unwrap(), "0");
  }
}

mod median_deviation {
  use super::*;

  #[test]
  fn basic_list() {
    assert_eq!(interpret("MedianDeviation[{1, 2, 3, 4, 5}]").unwrap(), "1");
  }

  #[test]
  fn even_list() {
    assert_eq!(interpret("MedianDeviation[{2, 4, 6, 8}]").unwrap(), "2");
  }

  #[test]
  fn identical_values() {
    assert_eq!(interpret("MedianDeviation[{5, 5, 5}]").unwrap(), "0");
  }

  #[test]
  fn odd_data() {
    assert_eq!(
      interpret("MedianDeviation[{1, 1, 2, 2, 4, 6, 9}]").unwrap(),
      "1"
    );
  }

  #[test]
  fn symbolic_returns_unevaluated() {
    assert_eq!(
      interpret("MedianDeviation[x]").unwrap(),
      "MedianDeviation[x]"
    );
  }
}

mod quartiles {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("Quartiles[Range[25]]").unwrap(),
      "{27/4, 13, 77/4}"
    );
  }

  #[test]
  fn small_list() {
    assert_eq!(
      interpret("Quartiles[{1, 2, 3, 4, 5}]").unwrap(),
      "{7/4, 3, 17/4}"
    );
  }

  #[test]
  fn exponential_distribution_symbolic() {
    // Quartiles[ExponentialDistribution[λ]] uses the closed-form quantile
    // -Log[1-p]/λ. For p ∈ {1/4, 1/2, 3/4} this collapses to
    // {Log[4/3]/λ, Log[2]/λ, Log[4]/λ}.
    assert_eq!(
      interpret("Quartiles[ExponentialDistribution[a]]").unwrap(),
      "{Log[4/3]/a, Log[2]/a, Log[4]/a}"
    );
  }

  #[test]
  fn iqr_exponential_distribution_symbolic() {
    // InterquartileRange[ExponentialDistribution[λ]] = Log[3]/λ. Naive
    // subtraction Log[4]/λ - Log[4/3]/λ doesn't collapse symbolically in
    // Woxi, so this routes through a distribution-aware closed form.
    assert_eq!(
      interpret("InterquartileRange[ExponentialDistribution[a]]").unwrap(),
      "Log[3]/a"
    );
  }

  #[test]
  fn iqr_exponential_distribution_numeric() {
    // Numerical λ continues to use the Q3 - Q1 path.
    let result =
      interpret("InterquartileRange[ExponentialDistribution[2.]]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.5493061443340549).abs() < 1e-12, "got {val}");
  }

  #[test]
  fn quantile_exponential_distribution_symbolic() {
    // Direct Quantile calls should produce the same closed form.
    assert_eq!(
      interpret("Quantile[ExponentialDistribution[a], 1/4]").unwrap(),
      "Log[4/3]/a"
    );
    assert_eq!(
      interpret("Quantile[ExponentialDistribution[a], 1/2]").unwrap(),
      "Log[2]/a"
    );
    assert_eq!(
      interpret("Quantile[ExponentialDistribution[a], 3/4]").unwrap(),
      "Log[4]/a"
    );
  }
}

mod probability_distribution {
  use super::*;

  #[test]
  fn expectation_univariate() {
    // E[x, x ~ PD[2/y^3, {y, 1, ∞}]] = ∫ x * 2/x^3 dx from 1 to ∞ = 2.
    assert_eq!(
      interpret(
        "Expectation[x, x \\[Distributed] ProbabilityDistribution[2/y^3, {y, 1, Infinity}]]"
      )
      .unwrap(),
      "2"
    );
  }

  // A non-polynomial integrand over a uniform distribution is computed by exact
  // symbolic integration, E[g(x)] = Integrate[g, {x, a, b}]/(b-a), rather than a
  // numerical surrogate. Verified against wolframscript.
  #[test]
  fn expectation_uniform_symbolic() {
    assert_eq!(
      interpret(
        "Expectation[Sin[x], x \\[Distributed] UniformDistribution[{0, Pi}]]"
      )
      .unwrap(),
      "2/Pi"
    );
    assert_eq!(
      interpret(
        "Expectation[Exp[x], x \\[Distributed] UniformDistribution[{0, 1}]]"
      )
      .unwrap(),
      "-1 + E"
    );
    assert_eq!(
      interpret(
        "Expectation[1/x, x \\[Distributed] UniformDistribution[{1, 2}]]"
      )
      .unwrap(),
      "Log[2]"
    );
    assert_eq!(
      interpret(
        "Expectation[Sin[x]^2, x \\[Distributed] UniformDistribution[{0, 2 Pi}]]"
      )
      .unwrap(),
      "1/2"
    );
    // The polynomial fast path is unchanged.
    assert_eq!(
      interpret(
        "Expectation[x^2, x \\[Distributed] UniformDistribution[{0, 1}]]"
      )
      .unwrap(),
      "1/3"
    );
  }

  // Expectation over a data list is the empirical (sample) mean of the
  // expression with the variable replaced by each data point.
  #[test]
  fn expectation_data_list() {
    // Plain mean of the data.
    assert_eq!(
      interpret("Expectation[x, x \\[Distributed] {1, 2, 3}]").unwrap(),
      "2"
    );
    // Mean of a transformed value.
    assert_eq!(
      interpret("Expectation[x^2, x \\[Distributed] {1, 2, 3, 4}]").unwrap(),
      "15/2"
    );
    // Linear expression.
    assert_eq!(
      interpret("Expectation[2 x + 1, x \\[Distributed] {1, 2, 3}]").unwrap(),
      "5"
    );
    // A non-polynomial expression.
    assert_eq!(
      interpret("Expectation[Sin[x], x \\[Distributed] {0, Pi/2}]").unwrap(),
      "1/2"
    );
    // Real-valued data.
    assert_eq!(
      interpret("Expectation[x, x \\[Distributed] {1.5, 2.5, 3.5}]").unwrap(),
      "2.5"
    );
    // Free symbols other than the distribution variable are kept.
    assert_eq!(
      interpret("Expectation[x^2 + y, x \\[Distributed] {1, 2, 3}]").unwrap(),
      "(14 + 3*y)/3"
    );
    // Single-element data list.
    assert_eq!(
      interpret("Expectation[x, x \\[Distributed] {5}]").unwrap(),
      "5"
    );
  }

  // E[Boole[cond]] = Probability[cond], computed exactly rather than via the
  // (inaccurate) numerical integration fallback — E[Boole[x > 0]] over a
  // standard normal used to return 0.4976... instead of 1/2.
  #[test]
  fn expectation_boole_is_probability() {
    assert_eq!(
      interpret(
        "Expectation[Boole[x > 0], x \\[Distributed] NormalDistribution[0, 1]]"
      )
      .unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret(
        "Expectation[Boole[x < 0], x \\[Distributed] NormalDistribution[0, 1]]"
      )
      .unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret(
        "Expectation[Boole[x > 2], x \\[Distributed] ExponentialDistribution[1]]"
      )
      .unwrap(),
      "E^(-2)"
    );
    assert_eq!(
      interpret(
        "Expectation[Boole[1 < x < 3], x \\[Distributed] UniformDistribution[{0, 4}]]"
      )
      .unwrap(),
      "1/2"
    );
    // Discrete: E[Boole[x == 2]] = PDF[Poisson[3], 2] = 9/(2 E^3).
    assert_eq!(
      interpret(
        "Expectation[Boole[x == 2], x \\[Distributed] PoissonDistribution[3]]"
      )
      .unwrap(),
      "9/(2*E^3)"
    );
  }

  // NExpectation[f, x ~ dist] is the numerical wrapper N[Expectation[…]].
  // The expected strings below were verified to match wolframscript exactly.
  #[test]
  fn n_expectation_numeric() {
    // Discrete mean: E[x] for Poisson[3.5] = 3.5.
    assert_eq!(
      interpret("NExpectation[x, x \\[Distributed] PoissonDistribution[3.5]]")
        .unwrap(),
      "3.5"
    );
    // Second moment of a standard normal = 1.
    assert_eq!(
      interpret(
        "Round[NExpectation[x^2, x \\[Distributed] NormalDistribution[0, 1]], 0.0001]"
      )
      .unwrap(),
      "1."
    );
    // Mean of ExponentialDistribution[2] = 1/2.
    assert_eq!(
      interpret(
        "Round[NExpectation[x, x \\[Distributed] ExponentialDistribution[2]], 0.0001]"
      )
      .unwrap(),
      "0.5"
    );
    // Second moment of Uniform[{0, 1}] = 1/3.
    assert_eq!(
      interpret(
        "Round[NExpectation[x^2, x \\[Distributed] UniformDistribution[{0, 1}]], 0.0001]"
      )
      .unwrap(),
      "0.33330000000000004"
    );
    // Discrete mean: E[x] for Binomial[10, 1/3] = 10/3.
    assert_eq!(
      interpret(
        "NExpectation[x, x \\[Distributed] BinomialDistribution[10, 1/3]]"
      )
      .unwrap(),
      "3.3333333333333335"
    );
    // E[Boole[x > 1]] over a standard normal = P(x > 1) ≈ 0.1587.
    assert_eq!(
      interpret(
        "Round[NExpectation[Boole[x > 1], x \\[Distributed] NormalDistribution[0, 1]], 0.0001]"
      )
      .unwrap(),
      "0.1587"
    );
  }

  #[test]
  fn expectation_multivariate() {
    // E[x, {x,y} ~ PD[(10-x*y^2)/64, {x,2,10}, {y,0,1}]] = 52/9.
    // From the actuarial example notebook (cell #2).
    assert_eq!(
      interpret(
        "Expectation[x, {x, y} \\[Distributed] ProbabilityDistribution[(10 - x*y^2)/64, {x, 2, 10}, {y, 0, 1}]]"
      )
      .unwrap(),
      "52/9"
    );
  }

  #[test]
  fn pdf_with_renamed_variable() {
    // PD's iterator is `y`; PDF[..., 2] substitutes y → 2 and gates by domain.
    let result =
      interpret("PDF[ProbabilityDistribution[3/(1+y)^4, {y, 0, Infinity}], 2]")
        .unwrap();
    // (3/(1+2)^4) on the support → 3/81 → 1/27.
    assert!(result.contains("1/27"), "got {result}");
  }

  #[test]
  fn cdf_at_endpoint() {
    // CDF[..., 2] = ∫₀² 3/(1+y)^4 dy = 1 - 1/27 = 26/27.
    assert_eq!(
      interpret("CDF[ProbabilityDistribution[3/(1+y)^4, {y, 0, Infinity}], 2]")
        .unwrap(),
      "26/27"
    );
  }

  #[test]
  fn survival_function() {
    // S(t) = 1 - CDF.
    assert_eq!(
      interpret(
        "SurvivalFunction[ProbabilityDistribution[3/(1+y)^4, {y, 0, Infinity}], 2]"
      )
      .unwrap(),
      "1/27"
    );
  }

  #[test]
  fn probability_greater_than() {
    // P[x > 2] for the same PD = SurvivalFunction at 2.
    assert_eq!(
      interpret(
        "Probability[x > 2, x \\[Distributed] ProbabilityDistribution[3/(1+y)^4, {y, 0, Infinity}]]"
      )
      .unwrap(),
      "1/27"
    );
  }

  #[test]
  fn probability_less_than() {
    assert_eq!(
      interpret(
        "Probability[x < 2, x \\[Distributed] ProbabilityDistribution[3/(1+y)^4, {y, 0, Infinity}]]"
      )
      .unwrap(),
      "26/27"
    );
  }

  #[test]
  fn probability_bounded() {
    // P[1 < x < 3] = CDF[3] - CDF[1] = (1 - 1/64) - (1 - 1/8) = 1/8 - 1/64 = 7/64.
    assert_eq!(
      interpret(
        "Probability[1 < x < 3, x \\[Distributed] ProbabilityDistribution[3/(1+y)^4, {y, 0, Infinity}]]"
      )
      .unwrap(),
      "7/64"
    );
  }

  // Probability over a data list is the fraction of data points satisfying
  // the (comparison) event.
  #[test]
  fn probability_data_list() {
    assert_eq!(
      interpret("Probability[x > 1, x \\[Distributed] {1, 2, 3}]").unwrap(),
      "2/3"
    );
    // Non-strict inequality includes the boundary value (distinct from the
    // strict case for discrete data).
    assert_eq!(
      interpret("Probability[x >= 2, x \\[Distributed] {1, 2, 3, 4}]").unwrap(),
      "3/4"
    );
    assert_eq!(
      interpret("Probability[x < 3, x \\[Distributed] {1, 2, 3, 4, 5}]")
        .unwrap(),
      "2/5"
    );
    // Equality counts repeated data points.
    assert_eq!(
      interpret("Probability[x == 2, x \\[Distributed] {1, 2, 2, 3}]").unwrap(),
      "1/2"
    );
    // Chained inequality.
    assert_eq!(
      interpret("Probability[2 < x < 5, x \\[Distributed] {1, 2, 3, 4, 5, 6}]")
        .unwrap(),
      "1/3"
    );
    // Logical combinations of comparisons.
    assert_eq!(
      interpret(
        "Probability[x > 1 && x < 4, x \\[Distributed] {1, 2, 3, 4, 5}]"
      )
      .unwrap(),
      "2/5"
    );
    // Certain / impossible events collapse to 1 / 0.
    assert_eq!(
      interpret("Probability[x > 0, x \\[Distributed] {1, 2, 3}]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Probability[x > 10, x \\[Distributed] {1, 2, 3}]").unwrap(),
      "0"
    );
  }

  // A literal True / False event has probability 1 / 0 under any distribution.
  #[test]
  fn probability_literal_boolean_event() {
    assert_eq!(
      interpret("Probability[True, x \\[Distributed] {1, 2, 3, 4}]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Probability[False, x \\[Distributed] {1, 2, 3, 4}]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret(
        "Probability[False, x \\[Distributed] NormalDistribution[0, 1]]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn n_expectation_routes_through_n() {
    // `NExpectation` should wrap `Expectation`'s result with `N`. For a
    // closed-form result like 2 (from the 2/y^3 distribution) the numeric
    // output is `2.`.
    let result = interpret(
      "NExpectation[x, x \\[Distributed] ProbabilityDistribution[2/y^3, {y, 1, Infinity}]]",
    )
    .unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 2.0).abs() < 1e-12, "got {val}");
  }

  #[test]
  fn n_probability_numeric() {
    let result = interpret(
      "NProbability[x > 10, x \\[Distributed] ProbabilityDistribution[3/(1+y)^4, {y, 0, Infinity}]]",
    )
    .unwrap();
    let val: f64 = result.parse().unwrap();
    // P[x > 10] = (1/11)^3 = 1/1331 ≈ 0.000751…
    assert!((val - 1.0 / 1331.0).abs() < 1e-12, "got {val}");
  }

  #[test]
  fn quantile_numeric() {
    // Quantile is the inverse CDF — for a continuous PD we bisect.
    let result = interpret(
      "Quantile[ProbabilityDistribution[3/(1+y)^4, {y, 0, Infinity}], 0.95]",
    )
    .unwrap();
    let val: f64 = result.parse().unwrap();
    // CDF(t) = 1 - 1/(1+t)^3 = 0.95 → 1+t = 20^(1/3) → t ≈ 1.71441...
    assert!((val - 1.7144176165949045).abs() < 1e-9, "got {val}");
  }
}

mod censored_distribution_expectation {
  use super::*;

  #[test]
  fn pareto_censored_at_10() {
    // From actuarial example notebook (cell #8):
    // lossDist = PD[2/y^3, {y, 1, ∞}]; censoredLoss = CensoredDistribution[{1, 10}, lossDist];
    // E[x ~ censoredLoss] = ∫₁¹⁰ x · 2/x³ dx + 10 · P(Y > 10) = 9/5 + 10·1/100 = 19/10.
    assert_eq!(
      interpret(
        "Expectation[x, x \\[Distributed] CensoredDistribution[{1, 10}, ProbabilityDistribution[2/y^3, {y, 1, Infinity}]]]"
      )
      .unwrap(),
      "19/10"
    );
  }

  #[test]
  fn n_expectation_matches_floating_point() {
    let result = interpret(
      "NExpectation[x, x \\[Distributed] CensoredDistribution[{1, 10}, ProbabilityDistribution[2/y^3, {y, 1, Infinity}]]]",
    )
    .unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1.9).abs() < 1e-9, "got {val}");
  }
}

mod conditioned_operator {
  use super::*;

  #[test]
  fn parses_as_conditioned_function_call() {
    // `\[Conditioned]` is the typeset name for the conditional-probability operator.
    assert_eq!(
      interpret("a \\[Conditioned] b").unwrap(),
      "Conditioned[a, b]"
    );
  }

  #[test]
  fn binds_looser_than_comparison() {
    // m > 40000 \[Conditioned] m > 10000 → Conditioned[m > 40000, m > 10000]
    // (the comparisons bind tighter than the conditional operator).
    assert_eq!(
      interpret("m > 40000 \\[Conditioned] m > 10000").unwrap(),
      "Conditioned[m > 40000, m > 10000]"
    );
  }

  #[test]
  fn probability_conditional() {
    // P[a > 1/2 | a > 1/4] over PD with uniform-like pdf 1 on [0,1].
    // = P[a > 1/2 ∧ a > 1/4] / P[a > 1/4] = (1/2) / (3/4) = 2/3.
    let result = interpret(
      "Probability[a > 1/2 \\[Conditioned] a > 1/4, a \\[Distributed] ProbabilityDistribution[1, {y, 0, 1}]]",
    )
    .unwrap();
    assert_eq!(result, "2/3");
  }
}

mod solve_values {
  use super::*;

  #[test]
  fn single_variable_quadratic() {
    // SolveValues drops the rule wrapping that Solve produces.
    assert_eq!(interpret("SolveValues[m^2 == 4, m]").unwrap(), "{-2, 2}");
  }

  #[test]
  fn with_domain_restriction() {
    assert_eq!(
      interpret("SolveValues[m^2 == 4 && m > 0, m]").unwrap(),
      "{2}"
    );
  }

  #[test]
  fn first_of_solve_values() {
    // Common pattern from the actuarial example notebook: pluck the
    // positive root with `First @ SolveValues[…]`.
    assert_eq!(
      interpret("First @ SolveValues[m^2 == 4 && m > 0, m]").unwrap(),
      "2"
    );
  }
}

mod integrate_linear_power {
  use super::*;

  #[test]
  fn negative_integer_exponent_indefinite() {
    // ∫ 1/(1+x)^4 dx = -1/(3*(1+x)^3) — Wolfram keeps this factored.
    // We accept any equivalent factored shape.
    let result = interpret("Integrate[1/(1+x)^4, x]").unwrap();
    assert!(
      result.contains("(1 + x)^3") || result.contains("(1 + x)^(-3)"),
      "expected a factored (1+x)^3 form, got: {result}"
    );
  }

  #[test]
  fn negative_integer_exponent_definite() {
    // The case that motivated the change: PD with `1/(1+y)^4` integrand
    // for SurvivalFunction / NProbability needs to be evaluable.
    assert_eq!(
      interpret("Integrate[3/(1+x)^4, {x, 10, Infinity}]").unwrap(),
      "1/1331"
    );
  }

  #[test]
  fn small_positive_integer_still_expands() {
    // Regression: my new linear-power case must not steal the
    // `(2x-1)^2` path away from the Expand-then-integrate fallback,
    // because Wolfram emits the expanded form for small `n`.
    assert_eq!(
      interpret("Integrate[(2*x - 1)^2, x]").unwrap(),
      "x - 2*x^2 + (4*x^3)/3"
    );
  }
}

mod find_distribution_parameters {
  use super::*;

  const DATA: &str = "{1.2, 2.3, 1.9, 3.1, 2.2, 4.0, 1.4}";

  #[test]
  fn closed_forms_match_wolframscript() {
    assert_eq!(
      interpret(&format!(
        "{{FindDistributionParameters[{DATA}, LogNormalDistribution[a, b]], \
         FindDistributionParameters[Round[{DATA}], PoissonDistribution[m]], \
         FindDistributionParameters[{DATA}, NormalDistribution[a, 1]]}}"
      ))
      .unwrap(),
      "{{a -> 0.7571015193568468, b -> 0.3897430587188327}, \
       {m -> 2.142857142857143}, {a -> 2.3}}"
    );
    // Starting values and ParameterEstimator are accepted.
    assert_eq!(
      interpret(
        "FindDistributionParameters[{1.2, 2.3, 1.9, 3.1, 2.2}, \
         LogNormalDistribution[x, y], {{x, 2.5}, {y, 1}}, \
         ParameterEstimator -> \"MaximumLikelihood\"]"
      )
      .unwrap(),
      "{x -> 0.7153888075513647, y -> 0.3104142991181933}"
    );
  }

  #[test]
  fn numeric_maximum_likelihood() {
    // The score vanishes at the estimate (wolframscript stops ~1e-8 short
    // for the Weibull: {2.741731603271059, 2.5933610456170526}).
    assert_eq!(
      interpret(&format!(
        "{{Round[{{a, b}} /. FindDistributionParameters[{DATA}, \
         WeibullDistribution[a, b]], 10^-6], \
         Round[{{a, b}} /. FindDistributionParameters[{DATA}, \
         GammaDistribution[a, b]], 10^-9]}}"
      ))
      .unwrap(),
      "{{685433/250000, 2593361/1000000}, \
       {3378977807/500000000, 340339613/1000000000}}"
    );
  }

  #[test]
  fn estimated_distribution() {
    assert_eq!(
      interpret(&format!(
        "{{EstimatedDistribution[{DATA}, LogNormalDistribution[a, b]], \
         EstimatedDistribution[{DATA}, NormalDistribution[a, 1]]}}"
      ))
      .unwrap(),
      "{LogNormalDistribution[0.7571015193568468, 0.3897430587188327], \
       NormalDistribution[2.3, 1]}"
    );
  }

  #[test]
  fn laplace_mle() {
    // μ = median = (1.5 + 2.8)/2 = 2.15
    // σ = mean(|x_i - μ|) = (1.65 + 0.65 + 0.65 + 2.15)/4 = 1.275
    assert_eq!(
      interpret(
        "FindDistributionParameters[{1.5, 2.8, 4.3, 0.5}, \
         LaplaceDistribution[mu, sigma]]"
      )
      .unwrap(),
      "{mu -> 2.15, sigma -> 1.275}"
    );
  }

  #[test]
  fn normal_mle() {
    // μ = mean = 2.275
    // σ = sqrt(variance) with denominator n
    assert_eq!(
      interpret(
        "FindDistributionParameters[{1.5, 2.8, 4.3, 0.5}, \
         NormalDistribution[mu, sigma]]"
      )
      .unwrap(),
      "{mu -> 2.275, sigma -> 1.4254385290148432}"
    );
  }

  #[test]
  fn laplace_odd_count() {
    // Median of {1, 2, 3, 4, 5} is 3.
    // |1-3|+|2-3|+|3-3|+|4-3|+|5-3| = 6. b = 6/5 = 1.2.
    // wolframscript coerces integer-data results to Real, so check 3.
    assert_eq!(
      interpret(
        "FindDistributionParameters[{1, 2, 3, 4, 5}, \
         LaplaceDistribution[m, b]]"
      )
      .unwrap(),
      "{m -> 3., b -> 1.2}"
    );
  }

  #[test]
  fn unknown_distribution_stays_symbolic() {
    assert_eq!(
      interpret("FindDistributionParameters[{1, 2, 3}, FooDistribution[a, b]]")
        .unwrap(),
      "FindDistributionParameters[{1, 2, 3}, FooDistribution[a, b]]"
    );
  }

  #[test]
  fn exponential_mle() {
    // λ̂ = 1/mean = 1/2.275
    assert_eq!(
      interpret(
        "FindDistributionParameters[{1.5, 2.8, 4.3, 0.5}, \
         ExponentialDistribution[lambda]]"
      )
      .unwrap(),
      "{lambda -> 0.43956043956043955}"
    );
  }
}

mod mixture_distribution {
  use super::*;

  // Mean of a mixture is the weight-normalized average of the component means.
  #[test]
  fn mean_is_weighted_average() {
    assert_eq!(
      interpret(
        "Mean[MixtureDistribution[{1, 1}, \
         {NormalDistribution[0, 1], NormalDistribution[5, 1]}]]"
      )
      .unwrap(),
      "5/2"
    );
    assert_eq!(
      interpret(
        "Mean[MixtureDistribution[{1, 3}, \
         {NormalDistribution[0, 1], NormalDistribution[8, 1]}]]"
      )
      .unwrap(),
      "6"
    );
    assert_eq!(
      interpret(
        "Mean[MixtureDistribution[{2, 1}, \
         {PoissonDistribution[3], PoissonDistribution[9]}]]"
      )
      .unwrap(),
      "5"
    );
  }

  // Variance via the law of total variance.
  #[test]
  fn variance_law_of_total_variance() {
    assert_eq!(
      interpret(
        "Variance[MixtureDistribution[{1, 1}, \
         {NormalDistribution[0, 1], NormalDistribution[0, 2]}]]"
      )
      .unwrap(),
      "5/2"
    );
    assert_eq!(
      interpret(
        "Variance[MixtureDistribution[{1, 1}, \
         {NormalDistribution[0, 1], NormalDistribution[6, 1]}]]"
      )
      .unwrap(),
      "10"
    );
    assert_eq!(
      interpret(
        "Variance[MixtureDistribution[{1, 1}, \
         {PoissonDistribution[2], PoissonDistribution[4]}]]"
      )
      .unwrap(),
      "4"
    );
  }

  // PDF of a mixture is the weight-normalized sum of the component PDFs, with
  // the weight distributed into each term (matching wolframscript's form).
  #[test]
  fn pdf_is_weighted_sum() {
    assert_eq!(
      interpret(
        "PDF[MixtureDistribution[{1, 1}, \
         {NormalDistribution[0, 1], NormalDistribution[3, 1]}], 0]"
      )
      .unwrap(),
      "1/(2*Sqrt[2*Pi]) + 1/(2*E^(9/2)*Sqrt[2*Pi])"
    );
    // Discrete components with unequal weights.
    assert_eq!(
      interpret(
        "PDF[MixtureDistribution[{1, 1}, \
         {PoissonDistribution[2], PoissonDistribution[5]}], 3]"
      )
      .unwrap(),
      "125/(12*E^5) + 2/(3*E^2)"
    );
    assert_eq!(
      interpret(
        "PDF[MixtureDistribution[{1, 3}, \
         {UniformDistribution[{0, 1}], UniformDistribution[{0, 2}]}], 1/2]"
      )
      .unwrap(),
      "5/8"
    );
  }

  // CDF of a mixture is the weight-normalized sum of the component CDFs.
  #[test]
  fn cdf_is_weighted_sum() {
    assert_eq!(
      interpret(
        "CDF[MixtureDistribution[{1, 1}, \
         {NormalDistribution[0, 1], NormalDistribution[3, 1]}], 0]"
      )
      .unwrap(),
      "1/4 + Erfc[3/Sqrt[2]]/4"
    );
    assert_eq!(
      interpret(
        "CDF[MixtureDistribution[{1, 1}, \
         {BernoulliDistribution[1/2], BernoulliDistribution[1/3]}], 0]"
      )
      .unwrap(),
      "7/12"
    );
  }
}

mod parameter_mixture_distribution {
  use super::*;

  #[test]
  fn binomial_beta_reduces_to_beta_binomial() {
    assert_eq!(
      interpret(
        "ParameterMixtureDistribution[BinomialDistribution[n, p], \
         Distributed[p, BetaDistribution[a, b]]]"
      )
      .unwrap(),
      "BetaBinomialDistribution[a, b, n]"
    );
  }

  #[test]
  fn binomial_beta_with_symbolic_n() {
    assert_eq!(
      interpret(
        "ParameterMixtureDistribution[BinomialDistribution[5, p], \
         Distributed[p, BetaDistribution[alpha, beta]]]"
      )
      .unwrap(),
      "BetaBinomialDistribution[alpha, beta, 5]"
    );
  }

  #[test]
  fn unknown_mixture_stays_symbolic() {
    assert_eq!(
      interpret(
        "ParameterMixtureDistribution[NormalDistribution[mu, sigma], \
         Distributed[mu, UniformDistribution[{0, 1}]]]"
      )
      .unwrap(),
      "ParameterMixtureDistribution[NormalDistribution[mu, sigma], \
       Distributed[mu, UniformDistribution[{0, 1}]]]"
    );
  }
}

mod survival_function_symbolic {
  use super::*;

  #[test]
  fn exponential_piecewise() {
    // Regression: used to print the unsimplified 1 - Piecewise[...] form
    assert_eq!(
      interpret("SurvivalFunction[ExponentialDistribution[a], x]").unwrap(),
      "Piecewise[{{E^(-(a*x)), x >= 0}}, 1]"
    );
  }

  #[test]
  fn uniform_piecewise() {
    assert_eq!(
      interpret("SurvivalFunction[UniformDistribution[{0, 1}], x]").unwrap(),
      "Piecewise[{{1 - x, 0 <= x <= 1}, {0, x > 1}}, 1]"
    );
  }

  #[test]
  fn geometric_piecewise() {
    assert_eq!(
      interpret("SurvivalFunction[GeometricDistribution[1/3], x]").unwrap(),
      "Piecewise[{{(2/3)^(1 + Floor[x]), x >= 0}}, 1]"
    );
  }

  #[test]
  fn normal_erfc_reflection() {
    // 1 - Erfc[z]/2 folds to Erfc[-z]/2 with the argument normalized
    assert_eq!(
      interpret("SurvivalFunction[NormalDistribution[], x]").unwrap(),
      "Erfc[x/Sqrt[2]]/2"
    );
    assert_eq!(
      interpret("SurvivalFunction[NormalDistribution[m, s], x]").unwrap(),
      "Erfc[(-m + x)/(Sqrt[2]*s)]/2"
    );
  }

  #[test]
  fn numeric_argument_still_folds() {
    assert_eq!(
      interpret("SurvivalFunction[ExponentialDistribution[2], 3]").unwrap(),
      "E^(-6)"
    );
  }
}

mod hazard_function {
  use super::*;

  #[test]
  fn exponential_constant_hazard() {
    assert_eq!(
      interpret("HazardFunction[ExponentialDistribution[a], x]").unwrap(),
      "Piecewise[{{a, x >= 0}}, 0]"
    );
  }

  #[test]
  fn pareto() {
    assert_eq!(
      interpret("HazardFunction[ParetoDistribution[k, a], x]").unwrap(),
      "Piecewise[{{a/x, x >= k}}, 0]"
    );
  }

  #[test]
  fn standard_normal() {
    assert_eq!(
      interpret("HazardFunction[NormalDistribution[], x]").unwrap(),
      "Sqrt[2/Pi]/(E^(x^2/2)*Erfc[x/Sqrt[2]])"
    );
  }

  #[test]
  fn numeric_argument() {
    assert_eq!(
      interpret("HazardFunction[ExponentialDistribution[2], 3]").unwrap(),
      "2"
    );
  }

  #[test]
  fn unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("HazardFunction[BatesDistribution[n], x]").unwrap(),
      "HazardFunction[BatesDistribution[n], x]"
    );
  }
}

mod inverse_cdf {
  use super::*;

  #[test]
  fn exponential() {
    assert_eq!(
      interpret("InverseCDF[ExponentialDistribution[2], 1/2]").unwrap(),
      "Log[2]/2"
    );
    assert_eq!(
      interpret("InverseCDF[ExponentialDistribution[a], 1/4]").unwrap(),
      "Log[4/3]/a"
    );
  }

  #[test]
  fn exponential_edges() {
    assert_eq!(
      interpret("InverseCDF[ExponentialDistribution[a], 1]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("InverseCDF[ExponentialDistribution[a], 0]").unwrap(),
      "0"
    );
  }

  #[test]
  fn uniform() {
    assert_eq!(
      interpret("InverseCDF[UniformDistribution[{0, 10}], 1/4]").unwrap(),
      "5/2"
    );
    assert_eq!(
      interpret("InverseCDF[UniformDistribution[{a, b}], 1/4]").unwrap(),
      "(3*a)/4 + b/4"
    );
  }

  #[test]
  fn normal_median() {
    assert_eq!(
      interpret("InverseCDF[NormalDistribution[0, 1], 1/2]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("InverseCDF[NormalDistribution[m, s], 1/2]").unwrap(),
      "m"
    );
  }

  #[test]
  fn normal_symbolic_quartile() {
    assert_eq!(
      interpret("InverseCDF[NormalDistribution[0, 1], 1/4]").unwrap(),
      "-(Sqrt[2]*InverseErfc[1/2])"
    );
    assert_eq!(
      interpret("InverseCDF[NormalDistribution[m, s], 1/4]").unwrap(),
      "m - Sqrt[2]*s*InverseErfc[1/2]"
    );
  }

  #[test]
  fn unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("InverseCDF[x, 1/2]").unwrap(),
      "InverseCDF[x, 1/2]"
    );
  }
}

mod quantile_distribution_extended {
  use super::*;

  #[test]
  fn quantile_lognormal_machine_precision() {
    assert_eq!(
      interpret("Quantile[LogNormalDistribution[0, 1], 0.5]").unwrap(),
      "1."
    );
    assert_eq!(
      interpret("Round[Quantile[LogNormalDistribution[2, 1/2], 0.95], 0.001]")
        .unwrap(),
      "16.818"
    );
  }

  // Parameters that are numeric expressions (Log[5], Sqrt[2]) are
  // numericized; they used to leave a machine quantile unevaluated.
  #[test]
  fn quantile_numeric_expression_parameters() {
    assert_eq!(
      interpret(
        "Round[Quantile[LogNormalDistribution[(-Log[5] + 2 Log[4000])/2, \
         Sqrt[Log[5]]], 0.7], 0.001]"
      )
      .unwrap(),
      "3479.362"
    );
    assert_eq!(
      interpret(
        "Round[Quantile[NormalDistribution[Log[2], Sqrt[2]], 0.7], 0.001]"
      )
      .unwrap(),
      "1.435"
    );
  }

  // An exact probability gives the exponential of the normal quantile.
  #[test]
  fn quantile_lognormal_exact() {
    assert_eq!(
      interpret("Quantile[LogNormalDistribution[1, 2], 1/2]").unwrap(),
      "E"
    );
    assert_eq!(
      interpret("Quantile[LogNormalDistribution[m, s], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret(
        "N[Quantile[LogNormalDistribution[1, 2], 7/10]] - \
         Quantile[LogNormalDistribution[1, 2], 0.7] < 10^-12"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn quantile_matches_inverse_cdf() {
    // Quantile gained the same closed forms
    assert_eq!(
      interpret("Quantile[NormalDistribution[0, 1], 1/2]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[UniformDistribution[{a, b}], 1/4]").unwrap(),
      "(3*a)/4 + b/4"
    );
    assert_eq!(
      interpret("Quantile[NormalDistribution[m, s], 1/4]").unwrap(),
      "m - Sqrt[2]*s*InverseErfc[1/2]"
    );
    // Upper quantile (q > 1/2): InverseErfc[2q] reflects so the result uses
    // +InverseErfc[2-2q] rather than the unreduced InverseErfc[2q].
    assert_eq!(
      interpret("Quantile[NormalDistribution[0, 1], 3/4]").unwrap(),
      "Sqrt[2]*InverseErfc[1/2]"
    );
    assert_eq!(
      interpret("Quantile[NormalDistribution[m, s], 3/4]").unwrap(),
      "m + Sqrt[2]*s*InverseErfc[1/2]"
    );
    assert_eq!(
      interpret("Quartiles[NormalDistribution[0, 1]]").unwrap(),
      "{-(Sqrt[2]*InverseErfc[1/2]), 0, Sqrt[2]*InverseErfc[1/2]}"
    );
    assert_eq!(
      interpret("InverseSurvivalFunction[NormalDistribution[0, 1], 3/4]")
        .unwrap(),
      "-(Sqrt[2]*InverseErfc[1/2])"
    );
  }

  #[test]
  fn exponential_at_one_is_infinity() {
    // Regression: used to produce the unreduced Infinity/a
    assert_eq!(
      interpret("Quantile[ExponentialDistribution[a], 1]").unwrap(),
      "Infinity"
    );
  }
}

mod gamma_family_quantile {
  use super::*;

  // Quantile[GammaDistribution[a, b], q] = b InverseGammaRegularized[a, 0, q].
  #[test]
  fn gamma_closed_form() {
    assert_eq!(
      interpret("Quantile[GammaDistribution[2, 3], 1/2]").unwrap(),
      "3*InverseGammaRegularized[2, 0, 1/2]"
    );
    // Scale b == 1 drops the leading factor.
    assert_eq!(
      interpret("Quantile[GammaDistribution[2, 1], 1/2]").unwrap(),
      "InverseGammaRegularized[2, 0, 1/2]"
    );
    // InverseCDF shares the same closed form.
    assert_eq!(
      interpret("InverseCDF[GammaDistribution[2, 3], 1/2]").unwrap(),
      "3*InverseGammaRegularized[2, 0, 1/2]"
    );
  }

  #[test]
  fn gamma_edges() {
    assert_eq!(
      interpret("Quantile[GammaDistribution[2, 3], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[GammaDistribution[2, 3], 1]").unwrap(),
      "Infinity"
    );
  }

  // ChiSquareDistribution[v] = GammaDistribution[v/2, 2], quantile is
  // 2 InverseGammaRegularized[v/2, 0, q].
  #[test]
  fn chi_square_closed_form() {
    assert_eq!(
      interpret("Quantile[ChiSquareDistribution[4], 1/2]").unwrap(),
      "2*InverseGammaRegularized[2, 0, 1/2]"
    );
    assert_eq!(
      interpret("InverseCDF[ChiSquareDistribution[3], 1/2]").unwrap(),
      "2*InverseGammaRegularized[3/2, 0, 1/2]"
    );
  }

  // Median[dist] = Quantile[dist, 1/2].
  #[test]
  fn gamma_family_median() {
    assert_eq!(
      interpret("Median[GammaDistribution[2, 3]]").unwrap(),
      "3*InverseGammaRegularized[2, 0, 1/2]"
    );
    assert_eq!(
      interpret("Median[ChiSquareDistribution[3]]").unwrap(),
      "2*InverseGammaRegularized[3/2, 0, 1/2]"
    );
  }

  // Median of a discrete distribution is the smallest m with CDF(m) >= 1/2,
  // i.e. Quantile[dist, 1/2]; these previously stayed unevaluated.
  #[test]
  fn discrete_median() {
    assert_eq!(
      interpret("Median[BinomialDistribution[10, 1/2]]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("Median[BinomialDistribution[9, 1/3]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Median[BinomialDistribution[20, 3/10]]").unwrap(),
      "6"
    );
    assert_eq!(interpret("Median[PoissonDistribution[3]]").unwrap(), "3");
    assert_eq!(interpret("Median[PoissonDistribution[10]]").unwrap(), "10");
    assert_eq!(
      interpret("Median[GeometricDistribution[1/2]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Median[GeometricDistribution[1/3]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Median[BernoulliDistribution[3/4]]").unwrap(),
      "1"
    );
  }

  // Continuous distributions that lacked a dedicated Median arm now delegate to
  // the closed-form 1/2 quantile too.
  #[test]
  fn quantile_fallback_median() {
    assert_eq!(
      interpret("Median[GumbelDistribution[1, 2]]").unwrap(),
      "1 + 2*Log[Log[2]]"
    );
    assert_eq!(
      interpret("Median[FRatioDistribution[3, 5]]").unwrap(),
      "(5*(-1 + InverseBetaRegularized[1, -1/2, 5/2, 3/2]^(-1)))/3"
    );
  }

  // Beta edges are exact; the interior exact case stays unevaluated (a Root in
  // wolframscript), but the numeric path evaluates.
  #[test]
  fn beta_edges() {
    assert_eq!(
      interpret("Quantile[BetaDistribution[2, 3], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[BetaDistribution[2, 3], 1]").unwrap(),
      "1"
    );
  }

  #[test]
  fn numeric_quantiles() {
    let g: f64 = interpret("N[Quantile[GammaDistribution[2, 3], 1/2]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((g - 5.035040970049984).abs() < 1e-8, "got {g}");

    let c: f64 = interpret("N[InverseCDF[ChiSquareDistribution[3], 1/2]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((c - 2.3659738843753386).abs() < 1e-8, "got {c}");

    let b: f64 = interpret("N[Quantile[BetaDistribution[2, 3], 1/2]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((b - 0.38572756813238956).abs() < 1e-8, "got {b}");

    let m: f64 = interpret("N[Median[GammaDistribution[2, 3]]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((m - 5.035040970049984).abs() < 1e-8, "got {m}");
  }
}

mod student_t_quantile {
  use super::*;

  // Quantile[StudentTDistribution[nu], q] =
  //   Sqrt[nu (1/InverseBetaRegularized[2(1-q), nu/2, 1/2] - 1)] for q > 1/2.
  #[test]
  fn closed_form_upper() {
    assert_eq!(
      interpret("Quantile[StudentTDistribution[5], 3/4]").unwrap(),
      "Sqrt[5*(-1 + InverseBetaRegularized[1/2, 5/2, 1/2]^(-1))]"
    );
    assert_eq!(
      interpret("Quantile[StudentTDistribution[3], 9/10]").unwrap(),
      "Sqrt[3*(-1 + InverseBetaRegularized[1/5, 3/2, 1/2]^(-1))]"
    );
    // InverseCDF shares the closed form.
    assert_eq!(
      interpret("InverseCDF[StudentTDistribution[5], 3/4]").unwrap(),
      "Sqrt[5*(-1 + InverseBetaRegularized[1/2, 5/2, 1/2]^(-1))]"
    );
  }

  // Below the median the result is negated (the distribution is symmetric).
  #[test]
  fn closed_form_lower() {
    assert_eq!(
      interpret("Quantile[StudentTDistribution[5], 1/4]").unwrap(),
      "-Sqrt[5*(-1 + InverseBetaRegularized[1/2, 5/2, 1/2]^(-1))]"
    );
  }

  #[test]
  fn median_and_edges() {
    assert_eq!(
      interpret("Quantile[StudentTDistribution[5], 1/2]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[StudentTDistribution[5], 0]").unwrap(),
      "-Infinity"
    );
    assert_eq!(
      interpret("Quantile[StudentTDistribution[5], 1]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn numeric_values() {
    let u: f64 = interpret("N[Quantile[StudentTDistribution[5], 3/4]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((u - 0.7266868438004223).abs() < 1e-8, "got {u}");

    let l: f64 = interpret("N[Quantile[StudentTDistribution[5], 1/4]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((l + 0.7266868438004223).abs() < 1e-8, "got {l}");

    let h: f64 = interpret("N[Quantile[StudentTDistribution[3], 9/10]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((h - 1.6377443536962104).abs() < 1e-8, "got {h}");
  }
}

mod f_ratio_quantile {
  use super::*;

  // Quantile[FRatioDistribution[n, m], q] =
  //   (m/n) (1/InverseBetaRegularized[1, -q, m/2, n/2] - 1).
  #[test]
  fn closed_form() {
    assert_eq!(
      interpret("Quantile[FRatioDistribution[3, 5], 1/2]").unwrap(),
      "(5*(-1 + InverseBetaRegularized[1, -1/2, 5/2, 3/2]^(-1)))/3"
    );
    assert_eq!(
      interpret("Quantile[FRatioDistribution[3, 5], 1/4]").unwrap(),
      "(5*(-1 + InverseBetaRegularized[1, -1/4, 5/2, 3/2]^(-1)))/3"
    );
    // InverseCDF shares the closed form.
    assert_eq!(
      interpret("InverseCDF[FRatioDistribution[3, 5], 1/2]").unwrap(),
      "(5*(-1 + InverseBetaRegularized[1, -1/2, 5/2, 3/2]^(-1)))/3"
    );
  }

  #[test]
  fn edges() {
    assert_eq!(
      interpret("Quantile[FRatioDistribution[3, 5], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[FRatioDistribution[3, 5], 1]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn numeric_values() {
    let h: f64 = interpret("N[Quantile[FRatioDistribution[3, 5], 1/2]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((h - 0.9071462198190188).abs() < 1e-8, "got {h}");

    let l: f64 = interpret("N[Quantile[FRatioDistribution[3, 5], 1/4]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((l - 0.41502457605411).abs() < 1e-8, "got {l}");
  }
}

mod f_ratio_pdf_cdf {
  use super::*;

  // PDF[FRatioDistribution[n, m], x] =
  //   n^(n/2) m^(m/2) x^(n/2-1) / ((m + n x)^((n+m)/2) Beta[n/2, m/2]) for x > 0.
  #[test]
  fn pdf_symbolic() {
    assert_eq!(
      interpret("PDF[FRatioDistribution[3, 5], x]").unwrap(),
      "Piecewise[{{(1200*Sqrt[15]*Sqrt[x])/(Pi*(5 + 3*x)^4), x > 0}}, 0]"
    );
    // Even degrees of freedom give a rational density (no Sqrt, no Pi).
    assert_eq!(
      interpret("PDF[FRatioDistribution[2, 4], x]").unwrap(),
      "Piecewise[{{64/(4 + 2*x)^3, x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[FRatioDistribution[4, 6], x]").unwrap(),
      "Piecewise[{{(41472*x)/(6 + 4*x)^5, x > 0}}, 0]"
    );
    // Half-integer total degrees of freedom keep a half-integer exponent.
    assert_eq!(
      interpret("PDF[FRatioDistribution[3, 4], x]").unwrap(),
      "Piecewise[{{(180*Sqrt[3]*Sqrt[x])/(4 + 3*x)^(7/2), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[FRatioDistribution[1, 1], x]").unwrap(),
      "Piecewise[{{1/(Pi*Sqrt[x]*(1 + x)), x > 0}}, 0]"
    );
  }

  #[test]
  fn pdf_numeric() {
    assert_eq!(
      interpret("PDF[FRatioDistribution[3, 5], 1]").unwrap(),
      "(75*Sqrt[15])/(256*Pi)"
    );
    assert_eq!(
      interpret("PDF[FRatioDistribution[3, 5], 2]").unwrap(),
      "(1200*Sqrt[30])/(14641*Pi)"
    );
    // Outside the support the density is zero.
    assert_eq!(interpret("PDF[FRatioDistribution[3, 5], 0]").unwrap(), "0");
    assert_eq!(interpret("PDF[FRatioDistribution[3, 5], -1]").unwrap(), "0");
  }

  // CDF[FRatioDistribution[n, m], x] =
  //   BetaRegularized[n x / (n x + m), n/2, m/2] for x > 0.
  #[test]
  fn cdf() {
    assert_eq!(
      interpret("CDF[FRatioDistribution[3, 5], x]").unwrap(),
      "Piecewise[{{BetaRegularized[(3*x)/(5 + 3*x), 3/2, 5/2], x > 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[FRatioDistribution[3, 5], 1]").unwrap(),
      "BetaRegularized[3/8, 3/2, 5/2]"
    );
    assert_eq!(interpret("CDF[FRatioDistribution[3, 5], 0]").unwrap(), "0");
  }
}

mod waring_yule_distribution {
  use super::*;

  // PDF[WaringYuleDistribution[a, b], k] =
  //   a Pochhammer[b, k] / Pochhammer[a + b, 1 + k] for k >= 0.
  #[test]
  fn pdf_symbolic() {
    assert_eq!(
      interpret("PDF[WaringYuleDistribution[a, b], k]").unwrap(),
      "Piecewise[{{(a*Pochhammer[b, k])/Pochhammer[a + b, 1 + k], k >= 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[WaringYuleDistribution[3, 2], k]").unwrap(),
      "Piecewise[{{(3*Pochhammer[2, k])/Pochhammer[5, 1 + k], k >= 0}}, 0]"
    );
  }

  #[test]
  fn pdf_numeric() {
    assert_eq!(
      interpret("PDF[WaringYuleDistribution[3, 2], 0]").unwrap(),
      "3/5"
    );
    assert_eq!(
      interpret("PDF[WaringYuleDistribution[3, 2], 1]").unwrap(),
      "1/5"
    );
    assert_eq!(
      interpret("PDF[WaringYuleDistribution[3, 2], 2]").unwrap(),
      "3/35"
    );
    // Different parameters.
    assert_eq!(
      interpret("PDF[WaringYuleDistribution[4, 3], 1]").unwrap(),
      "3/14"
    );
  }

  // CDF[WaringYuleDistribution[a, b], k] =
  //   1 - Pochhammer[b, 1 + Floor[k]] / Pochhammer[a + b, 1 + Floor[k]] for k >= 0.
  #[test]
  fn cdf() {
    assert_eq!(
      interpret("CDF[WaringYuleDistribution[3, 2], k]").unwrap(),
      "Piecewise[{{1 - Pochhammer[2, 1 + Floor[k]]/Pochhammer[5, 1 + Floor[k]], k >= 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[WaringYuleDistribution[3, 2], 0]").unwrap(),
      "3/5"
    );
    assert_eq!(
      interpret("CDF[WaringYuleDistribution[3, 2], 2]").unwrap(),
      "31/35"
    );
  }

  // The one-argument Yule form: PDF = a Beta[1 + a, 1 + k] for k >= 0.
  #[test]
  fn one_arg_pdf() {
    assert_eq!(
      interpret("PDF[WaringYuleDistribution[a], k]").unwrap(),
      "Piecewise[{{a*Beta[1 + a, 1 + k], k >= 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[WaringYuleDistribution[2], 3]").unwrap(),
      "1/30"
    );
    assert_eq!(
      interpret("PDF[WaringYuleDistribution[2], 1]").unwrap(),
      "1/6"
    );
    // A negative integer point sits left of the support {0, 1, 2, ...}; unlike a
    // non-integer point (which gives 0), wolframscript leaves it unevaluated.
    assert_eq!(
      interpret("PDF[WaringYuleDistribution[2], -1]").unwrap(),
      "PDF[WaringYuleDistribution[2], -1]"
    );
  }

  // The one-argument CDF = 1 - a Beta[a, 2 + Floor[k]] for k >= 0.
  #[test]
  fn one_arg_cdf() {
    assert_eq!(
      interpret("CDF[WaringYuleDistribution[a], k]").unwrap(),
      "Piecewise[{{1 - a*Beta[a, 2 + Floor[k]], k >= 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[WaringYuleDistribution[2], 3]").unwrap(),
      "14/15"
    );
  }

  // Quantile is the smallest k >= 0 with CDF(k) >= q; Median is the 1/2 quantile.
  #[test]
  fn one_arg_quantile() {
    assert_eq!(
      interpret("Quantile[WaringYuleDistribution[2], 1/2]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[WaringYuleDistribution[2], 9/10]").unwrap(),
      "2"
    );
    assert_eq!(interpret("Median[WaringYuleDistribution[2]]").unwrap(), "0");
    assert_eq!(
      interpret("Quantile[WaringYuleDistribution[3], 3/4]").unwrap(),
      "0"
    );
  }

  // Mean = b/(a - 1) for a > 1 (b = 1 in the one-parameter form), else
  // Indeterminate. Variance stays unevaluated (Hypergeometric2F1 closed form).
  #[test]
  fn mean() {
    assert_eq!(
      interpret("Mean[WaringYuleDistribution[a]]").unwrap(),
      "Piecewise[{{(-1 + a)^(-1), a > 1}}, Indeterminate]"
    );
    assert_eq!(interpret("Mean[WaringYuleDistribution[3]]").unwrap(), "1/2");
    assert_eq!(
      interpret("Mean[WaringYuleDistribution[a, b]]").unwrap(),
      "Piecewise[{{b/(-1 + a), a > 1}}, Indeterminate]"
    );
    assert_eq!(
      interpret("Mean[WaringYuleDistribution[3, 2]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Mean[WaringYuleDistribution[5, 3]]").unwrap(),
      "3/4"
    );
    // a <= 1: the mean does not exist.
    assert_eq!(
      interpret("Mean[WaringYuleDistribution[1]]").unwrap(),
      "Indeterminate"
    );
  }
}

mod polynomial_expectation {
  use super::*;

  #[test]
  fn exponential_moments() {
    // Regression: the numerical fallback truncated the domain at 10/lambda
    // and returned 0.7422479289 instead of 3/4
    assert_eq!(
      interpret(
        "Expectation[x^3, x \\[Distributed] ExponentialDistribution[2]]"
      )
      .unwrap(),
      "3/4"
    );
    assert_eq!(
      interpret(
        "Expectation[x^4, x \\[Distributed] ExponentialDistribution[a]]"
      )
      .unwrap(),
      "24/a^4"
    );
    assert_eq!(
      interpret(
        "Expectation[x^5, x \\[Distributed] ExponentialDistribution[2]]"
      )
      .unwrap(),
      "15/4"
    );
  }

  #[test]
  fn normal_moments() {
    assert_eq!(
      interpret("Expectation[x^3, x \\[Distributed] NormalDistribution[m, s]]")
        .unwrap(),
      "m*(m^2 + 3*s^2)"
    );
    assert_eq!(
      interpret("Expectation[x^4, x \\[Distributed] NormalDistribution[m, s]]")
        .unwrap(),
      "m^4 + 6*m^2*s^2 + 3*s^4"
    );
    assert_eq!(
      interpret("Expectation[x^4, x \\[Distributed] NormalDistribution[0, 1]]")
        .unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Expectation[x^6, x \\[Distributed] NormalDistribution[0, 1]]")
        .unwrap(),
      "15"
    );
  }

  #[test]
  fn uniform_moments() {
    assert_eq!(
      interpret(
        "Expectation[x^3, x \\[Distributed] UniformDistribution[{0, 1}]]"
      )
      .unwrap(),
      "1/4"
    );
    assert_eq!(
      interpret(
        "Expectation[x^3, x \\[Distributed] UniformDistribution[{a, b}]]"
      )
      .unwrap(),
      "(a^3 + a^2*b + a*b^2 + b^3)/4"
    );
  }

  #[test]
  fn gamma_and_poisson_moments() {
    assert_eq!(
      interpret("Expectation[x^3, x \\[Distributed] GammaDistribution[a, b]]")
        .unwrap(),
      "a*(1 + a)*(2 + a)*b^3"
    );
    assert_eq!(
      interpret("Expectation[x^3, x \\[Distributed] PoissonDistribution[m]]")
        .unwrap(),
      "m + 3*m^2 + m^3"
    );
    assert_eq!(
      interpret("Expectation[x^4, x \\[Distributed] PoissonDistribution[m]]")
        .unwrap(),
      "m + 7*m^2 + 6*m^3 + m^4"
    );
  }

  #[test]
  fn bernoulli_moments() {
    // The support is {0, 1}, so x^k = x and every raw moment equals p.
    // Previously E[x^k] for k >= 3 fell through to numerical integration and
    // returned the call unevaluated for a symbolic parameter.
    assert_eq!(
      interpret("Expectation[x^3, x \\[Distributed] BernoulliDistribution[p]]")
        .unwrap(),
      "p"
    );
    assert_eq!(
      interpret("Moment[BernoulliDistribution[p], 3]").unwrap(),
      "p"
    );
    assert_eq!(
      interpret("Moment[BernoulliDistribution[p], 5]").unwrap(),
      "p"
    );
    assert_eq!(
      interpret("Moment[BernoulliDistribution[1/3], 4]").unwrap(),
      "1/3"
    );
  }

  #[test]
  fn polynomial_combination() {
    assert_eq!(
      interpret(
        "Expectation[2 x^3 + x - 5, x \\[Distributed] ExponentialDistribution[2]]"
      )
      .unwrap(),
      "-3"
    );
    assert_eq!(
      interpret(
        "N[Expectation[x^3 + x, x \\[Distributed] ExponentialDistribution[2]]]"
      )
      .unwrap(),
      "1.25"
    );
  }
}

mod transformed_distribution {
  use super::*;

  #[test]
  fn normal_linear() {
    assert_eq!(
      interpret(
        "TransformedDistribution[2 x, x \\[Distributed] NormalDistribution[0, 1]]"
      )
      .unwrap(),
      "NormalDistribution[0, 2]"
    );
    assert_eq!(
      interpret(
        "TransformedDistribution[x + 3, x \\[Distributed] NormalDistribution[m, s]]"
      )
      .unwrap(),
      "NormalDistribution[3 + m, s]"
    );
    assert_eq!(
      interpret(
        "TransformedDistribution[2 x + 1, x \\[Distributed] NormalDistribution[m, s]]"
      )
      .unwrap(),
      "NormalDistribution[1 + 2*m, 2*s]"
    );
    // Negative scale: the deviation stays positive
    assert_eq!(
      interpret(
        "TransformedDistribution[-x, x \\[Distributed] NormalDistribution[m, s]]"
      )
      .unwrap(),
      "NormalDistribution[-m, s]"
    );
  }

  #[test]
  fn uniform_linear() {
    assert_eq!(
      interpret(
        "TransformedDistribution[x + 2, x \\[Distributed] UniformDistribution[{0, 1}]]"
      )
      .unwrap(),
      "UniformDistribution[{2, 3}]"
    );
    assert_eq!(
      interpret(
        "TransformedDistribution[2 x, x \\[Distributed] UniformDistribution[{0, 1}]]"
      )
      .unwrap(),
      "UniformDistribution[{0, 2}]"
    );
    // Negative scale sorts the bounds
    assert_eq!(
      interpret(
        "TransformedDistribution[-2 x, x \\[Distributed] UniformDistribution[{0, 1}]]"
      )
      .unwrap(),
      "UniformDistribution[{-2, 0}]"
    );
  }

  #[test]
  fn exponential_and_gamma_scaling() {
    assert_eq!(
      interpret(
        "TransformedDistribution[3 x, x \\[Distributed] ExponentialDistribution[a]]"
      )
      .unwrap(),
      "ExponentialDistribution[a/3]"
    );
    assert_eq!(
      interpret(
        "TransformedDistribution[2 x, x \\[Distributed] GammaDistribution[a, b]]"
      )
      .unwrap(),
      "GammaDistribution[a, 2*b]"
    );
  }

  #[test]
  fn composes_with_mean() {
    assert_eq!(
      interpret(
        "Mean[TransformedDistribution[2 x + 1, x \\[Distributed] NormalDistribution[m, s]]]"
      )
      .unwrap(),
      "1 + 2*m"
    );
  }
}

mod multinormal_distribution {
  use super::*;

  #[test]
  fn pdf_identity_covariance() {
    assert_eq!(
      interpret(
        "PDF[MultinormalDistribution[{0, 0}, {{1, 0}, {0, 1}}], {x, y}]"
      )
      .unwrap(),
      "E^((-x^2 - y^2)/2)/(2*Pi)"
    );
    assert_eq!(
      interpret(
        "PDF[MultinormalDistribution[{0, 0, 0}, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}], {x, y, z}]"
      )
      .unwrap(),
      "E^((-x^2 - y^2 - z^2)/2)/(2*Sqrt[2]*Pi^(3/2))"
    );
  }

  #[test]
  fn pdf_diagonal_covariance() {
    // wolframscript's term styles are position-dependent: the first
    // scaled term prints -1/q*v^2, later ones -v^2/q
    assert_eq!(
      interpret(
        "PDF[MultinormalDistribution[{0, 0}, {{2, 0}, {0, 3}}], {x, y}]"
      )
      .unwrap(),
      "E^((-1/2*x^2 - y^2/3)/2)/(2*Sqrt[6]*Pi)"
    );
    assert_eq!(
      interpret(
        "PDF[MultinormalDistribution[{0, 0}, {{3, 0}, {0, 2}}], {x, y}]"
      )
      .unwrap(),
      "E^((-1/3*x^2 - y^2/2)/2)/(2*Sqrt[6]*Pi)"
    );
  }

  #[test]
  fn pdf_shifted_mean() {
    assert_eq!(
      interpret(
        "PDF[MultinormalDistribution[{1, 2}, {{1, 0}, {0, 1}}], {x, y}]"
      )
      .unwrap(),
      "E^((-(-1 + x)^2 - (-2 + y)^2)/2)/(2*Pi)"
    );
  }

  // At a fully numeric point the PDF must reduce to a closed value rather than
  // leaving pieces like 0^2 or 1^2 unevaluated in the exponent.
  #[test]
  fn pdf_numeric_point_reduces() {
    // Standard bivariate normal at the origin.
    assert_eq!(
      interpret(
        "PDF[MultinormalDistribution[{0, 0}, {{1, 0}, {0, 1}}], {0, 0}]"
      )
      .unwrap(),
      "1/(2*Pi)"
    );
    // Off the mean.
    assert_eq!(
      interpret(
        "PDF[MultinormalDistribution[{0, 0}, {{1, 0}, {0, 1}}], {1, 1}]"
      )
      .unwrap(),
      "1/(2*E*Pi)"
    );
    // Scaled diagonal variances, evaluated at the mean.
    assert_eq!(
      interpret(
        "PDF[MultinormalDistribution[{1, 2}, {{2, 0}, {0, 3}}], {1, 2}]"
      )
      .unwrap(),
      "1/(2*Sqrt[6]*Pi)"
    );
    // Rational point.
    assert_eq!(
      interpret(
        "PDF[MultinormalDistribution[{0, 0}, {{1, 0}, {0, 1}}], {1/2, 1/2}]"
      )
      .unwrap(),
      "1/(2*E^(1/4)*Pi)"
    );
    // Trivariate at the origin.
    assert_eq!(
      interpret(
        "PDF[MultinormalDistribution[{0, 0, 0}, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}], {0, 0, 0}]"
      )
      .unwrap(),
      "1/(2*Sqrt[2]*Pi^(3/2))"
    );
  }

  #[test]
  fn statistics() {
    assert_eq!(
      interpret("Mean[MultinormalDistribution[{a, b}, {{1, 0}, {0, 1}}]]")
        .unwrap(),
      "{a, b}"
    );
    assert_eq!(
      interpret(
        "Covariance[MultinormalDistribution[{0, 0}, {{2, 1}, {1, 3}}]]"
      )
      .unwrap(),
      "{{2, 1}, {1, 3}}"
    );
    assert_eq!(
      interpret("Variance[MultinormalDistribution[{0, 0}, {{2, 1}, {1, 3}}]]")
        .unwrap(),
      "{2, 3}"
    );
  }

  #[test]
  fn non_diagonal_pdf_stays_unevaluated() {
    assert_eq!(
      interpret(
        "PDF[MultinormalDistribution[{0, 0}, {{2, 1}, {1, 3}}], {x, y}]"
      )
      .unwrap(),
      "PDF[MultinormalDistribution[{0, 0}, {{2, 1}, {1, 3}}], {x, y}]"
    );
  }

  // A diagonal covariance makes the components independent, so the joint
  // CDF is the product of the marginals — a closed form in Erfc, which
  // wolframscript returns for exact and symbolic arguments alike.
  #[test]
  fn cdf_independent_is_a_product_of_erfc_marginals() {
    assert_eq!(
      interpret(
        "CDF[MultinormalDistribution[{0, 0}, {{1, 0}, {0, 1}}], {1, 1}]"
      )
      .unwrap(),
      "Erfc[-(1/Sqrt[2])]^2/4"
    );
    assert_eq!(
      interpret(
        "CDF[MultinormalDistribution[{0, 0}, {{1, 0}, {0, 1}}], {x, y}]"
      )
      .unwrap(),
      "(Erfc[-(x/Sqrt[2])]*Erfc[-(y/Sqrt[2])])/4"
    );
    // Any dimension, any mean, any (even symbolic) variances.
    assert_eq!(
      interpret(
        "CDF[MultinormalDistribution[{0, 0, 0}, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}], {x, y, z}]"
      )
      .unwrap(),
      "(Erfc[-(x/Sqrt[2])]*Erfc[-(y/Sqrt[2])]*Erfc[-(z/Sqrt[2])])/8"
    );
    assert_eq!(
      interpret(
        "CDF[MultinormalDistribution[{1, 2}, {{4, 0}, {0, 9}}], {x, y}]"
      )
      .unwrap(),
      "(Erfc[(1 - x)/(2*Sqrt[2])]*Erfc[(2 - y)/(3*Sqrt[2])])/4"
    );
    assert_eq!(
      interpret(
        "CDF[MultinormalDistribution[{0, 0}, {{s1, 0}, {0, s2}}], {x, y}]"
      )
      .unwrap(),
      "(Erfc[-(x/(Sqrt[2]*Sqrt[s1]))]*Erfc[-(y/(Sqrt[2]*Sqrt[s2]))])/4"
    );
  }

  // Correlated components have no elementary closed form: wolframscript
  // only produces a value when an argument is inexact, and leaves an exact
  // call alone.
  #[test]
  fn cdf_correlated_needs_an_inexact_argument() {
    assert_eq!(
      interpret(
        "CDF[MultinormalDistribution[{1, 2}, {{4, -2}, {-2, 9}}], {3, 5}]"
      )
      .unwrap(),
      "CDF[MultinormalDistribution[{1, 2}, {{4, -2}, {-2, 9}}], {3, 5}]"
    );
    // Rounded so the assertion tracks the value rather than the last bits
    // of Woxi's and wolframscript's differing bivariate quadratures.
    assert_eq!(
      interpret(
        "Round[CDF[MultinormalDistribution[{1, 2}, {{4, -2}, {-2, 9}}], \
         {3., 5.}], 10^-11]"
      )
      .unwrap(),
      "13834243399/20000000000"
    );
    // An inexact covariance is enough on its own.
    assert_eq!(
      interpret(
        "Round[CDF[MultinormalDistribution[{0, 0}, {{1, 0.5}, {0.5, 1}}], \
         {1, 1}], 10^-11]"
      )
      .unwrap(),
      "14904071737/20000000000"
    );
  }

  #[test]
  fn cdf_rejects_a_covariance_that_is_not_positive_definite() {
    // Perfect (anti-)correlation is singular, so the distribution does not
    // exist and no consumer of it evaluates.
    for sigma in ["{{1, 1}, {1, 1}}", "{{1, -1}, {-1, 1}}"] {
      let src = format!(
        "CDF[MultinormalDistribution[{{0, 0}}, {sigma}], {{0.5, 1.0}}]"
      );
      let r = woxi::interpret_with_stdout(&src).unwrap();
      assert_eq!(
        r.result,
        format!("CDF[MultinormalDistribution[{{0, 0}}, {sigma}], {{0.5, 1.}}]")
      );
      assert!(r.warnings[0].contains(&format!(
        "MultinormalDistribution::posdefprm: The value {sigma} at position 2 \
         in MultinormalDistribution[{{0, 0}}, {sigma}] is expected to be a \
         symmetric positive definite matrix."
      )));
    }
  }
}

mod empirical_distribution {
  use super::*;

  #[test]
  fn constructor_normalizes() {
    // Values sort and tally into weights regardless of input order
    assert_eq!(
      interpret("EmpiricalDistribution[{1, 2, 2, 3}]").unwrap(),
      "DataDistribution[Empirical, {{1/4, 1/2, 1/4}, {1, 2, 3}, False}, 1, 4]"
    );
    assert_eq!(
      interpret("EmpiricalDistribution[{3, 1, 2, 2}]").unwrap(),
      "DataDistribution[Empirical, {{1/4, 1/2, 1/4}, {1, 2, 3}, False}, 1, 4]"
    );
  }

  #[test]
  fn exact_statistics() {
    assert_eq!(
      interpret("Mean[EmpiricalDistribution[{1, 2, 2, 3}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Mean[EmpiricalDistribution[{1, 1, 2}]]").unwrap(),
      "4/3"
    );
    assert_eq!(
      interpret("Variance[EmpiricalDistribution[{1, 2, 2, 3}]]").unwrap(),
      "1/2"
    );
  }

  #[test]
  fn pdf_point_masses() {
    assert_eq!(
      interpret("PDF[EmpiricalDistribution[{1, 2, 2, 3}], 2]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("PDF[EmpiricalDistribution[{1, 2, 2, 3}], 4]").unwrap(),
      "0"
    );
  }

  // Machine-number data or points sum the matching weights to a machine
  // number.
  #[test]
  fn pdf_cdf_of_machine_numbers() {
    assert_eq!(
      interpret("CDF[EmpiricalDistribution[{30., 40., 50.}], 40.]").unwrap(),
      "0.6666666666666666"
    );
    assert_eq!(
      interpret("CDF[EmpiricalDistribution[{30., 40., 50.}], 39]").unwrap(),
      "0.3333333333333333"
    );
    assert_eq!(
      interpret("PDF[EmpiricalDistribution[{1.5, 2.5, 2.5}], 2.5]").unwrap(),
      "0.6666666666666666"
    );
    assert_eq!(
      interpret(
        "Map[CDF[EmpiricalDistribution[{3., 1., 2., 2.}], #] &, {1., 2., 3.}]"
      )
      .unwrap(),
      "{0.25, 0.75, 1}"
    );
    // No mass is the exact 0; exact data stays exact at a machine point.
    assert_eq!(
      interpret(
        "{CDF[EmpiricalDistribution[{3., 1.}], 0.5], \
          PDF[EmpiricalDistribution[{3., 1.}], 2], \
          CDF[EmpiricalDistribution[{3, 1, 2, 2}], 2.5]}"
      )
      .unwrap(),
      "{0, 0, 3/4}"
    );
  }

  #[test]
  fn cdf_steps() {
    assert_eq!(
      interpret("CDF[EmpiricalDistribution[{1, 2, 2, 3}], 2]").unwrap(),
      "3/4"
    );
    assert_eq!(
      interpret("CDF[EmpiricalDistribution[{1, 2, 2, 3}], 3/2]").unwrap(),
      "1/4"
    );
    assert_eq!(
      interpret("CDF[EmpiricalDistribution[{1, 2, 2, 3}], 0]").unwrap(),
      "0"
    );
  }

  #[test]
  fn symbolic_data() {
    assert_eq!(
      interpret("EmpiricalDistribution[{x, y}]").unwrap(),
      "DataDistribution[Empirical, {{1/2, 1/2}, {x, y}, False}, 1, 2]"
    );
  }

  #[test]
  fn standard_deviation_from_moments() {
    // StandardDeviation = Sqrt[Variance] for a DataDistribution (regression:
    // used to stay unevaluated).
    assert_eq!(
      interpret("StandardDeviation[EmpiricalDistribution[{1, 2, 2, 3}]]")
        .unwrap(),
      "1/Sqrt[2]"
    );
  }
}

mod histogram_distribution {
  use super::*;

  #[test]
  fn automatic_binning_uses_machine_reals() {
    // Automatic bins center on the (integer) data with the nice width 1;
    // densities and edges are machine reals: count/(n·w).
    assert_eq!(
      interpret("HistogramDistribution[{1, 2, 2, 3, 4}]").unwrap(),
      "DataDistribution[Histogram, \
       {{0.2, 0.4, 0.2, 0.2}, {0.5, 1.5, 2.5, 3.5, 4.5}}, 1, 5]"
    );
  }

  #[test]
  fn explicit_exact_width_stays_exact() {
    // An explicit exact width anchored at multiples of w keeps exact
    // rational densities and integer edges.
    assert_eq!(
      interpret("HistogramDistribution[{1, 2, 2, 3, 4}, {2}]").unwrap(),
      "DataDistribution[Histogram, {{1/10, 3/10, 1/10}, {0, 2, 4, 6}}, 1, 5]"
    );
  }

  #[test]
  fn explicit_width_centered_layout_uses_machine_reals() {
    // Data commensurate with the width centers the bins on the values, which
    // wolframscript reports in machine reals (like HistogramList).
    assert_eq!(
      interpret("HistogramDistribution[{2, 4, 4, 6}, {2}]").unwrap(),
      "DataDistribution[Histogram, {{0.125, 0.25, 0.125}, {1., 3., 5., 7.}}, 1, 4]"
    );
  }

  #[test]
  fn pdf_symbolic_is_boole_sum() {
    assert_eq!(
      interpret("PDF[HistogramDistribution[{1, 2, 2, 3, 4}], x]").unwrap(),
      "0.2*Boole[Inequality[0.5, LessEqual, x, Less, 1.5]] + \
       0.4*Boole[Inequality[1.5, LessEqual, x, Less, 2.5]] + \
       0.2*Boole[Inequality[2.5, LessEqual, x, Less, 3.5]] + \
       0.2*Boole[Inequality[3.5, LessEqual, x, Less, 4.5]]"
    );
    assert_eq!(
      interpret("PDF[HistogramDistribution[{1, 2, 2, 3, 4}, {2}], x]").unwrap(),
      "Boole[Inequality[0, LessEqual, x, Less, 2]]/10 + \
       (3*Boole[Inequality[2, LessEqual, x, Less, 4]])/10 + \
       Boole[Inequality[4, LessEqual, x, Less, 6]]/10"
    );
  }

  #[test]
  fn pdf_at_numeric_points() {
    // Inside a bin the stored density is returned directly; outside the
    // support the PDF is the exact integer 0 (even at a real point).
    assert_eq!(
      interpret("PDF[HistogramDistribution[{1, 2, 2, 3, 4}], 2.2]").unwrap(),
      "0.4"
    );
    assert_eq!(
      interpret("PDF[HistogramDistribution[{1, 2, 2, 3, 4}, {2}], 3]").unwrap(),
      "3/10"
    );
    assert_eq!(
      interpret("PDF[HistogramDistribution[{1, 2, 2, 3, 4}], 100]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("PDF[HistogramDistribution[{1, 2, 2, 3, 4}], 100.]").unwrap(),
      "0"
    );
  }

  #[test]
  fn cdf_symbolic_is_ramp_sum() {
    // The CDF leads with Boole[x >= last edge] and ramps through each bin
    // with the accumulated mass (0.2 + 0.4 accumulates to 0.6000000000000001
    // in machine arithmetic, as in wolframscript).
    assert_eq!(
      interpret("CDF[HistogramDistribution[{1, 2, 2, 3, 4}], x]").unwrap(),
      "Boole[x >= 4.5] + \
       0.2*(-0.5 + x)*Boole[Inequality[0.5, LessEqual, x, Less, 1.5]] + \
       (0.2 + 0.4*(-1.5 + x))*Boole[Inequality[1.5, LessEqual, x, Less, 2.5]] + \
       (0.6000000000000001 + 0.2*(-2.5 + x))*Boole[Inequality[2.5, LessEqual, x, Less, 3.5]] + \
       (0.8 + 0.2*(-3.5 + x))*Boole[Inequality[3.5, LessEqual, x, Less, 4.5]]"
    );
    assert_eq!(
      interpret("CDF[HistogramDistribution[{1, 2, 2, 3, 4}, {2}], x]").unwrap(),
      "Boole[x >= 6] + \
       (x*Boole[Inequality[0, LessEqual, x, Less, 2]])/10 + \
       (1/5 + (3*(-2 + x))/10)*Boole[Inequality[2, LessEqual, x, Less, 4]] + \
       (4/5 + (-4 + x)/10)*Boole[Inequality[4, LessEqual, x, Less, 6]]"
    );
  }

  #[test]
  fn cdf_at_numeric_points() {
    assert_eq!(
      interpret("CDF[HistogramDistribution[{1, 2, 2, 3, 4}], 2.0]").unwrap(),
      "0.4"
    );
    assert_eq!(
      interpret("CDF[HistogramDistribution[{1, 2, 2, 3, 4}], 100]").unwrap(),
      "1."
    );
    assert_eq!(
      interpret("CDF[HistogramDistribution[{1, 2, 2, 3, 4}, {2}], 3]").unwrap(),
      "1/2"
    );
    // Below the support the machine-real CDF collapses to 0. (float, like
    // wolframscript).
    assert_eq!(
      interpret("CDF[HistogramDistribution[{1, 2, 2, 3, 4}], -5]").unwrap(),
      "0."
    );
  }

  #[test]
  fn moments() {
    // Continuous per-bin moments: machine-real results match wolframscript
    // bit-for-bit; exact-width results stay rational.
    assert_eq!(
      interpret("Mean[HistogramDistribution[{1, 2, 2, 3, 4}]]").unwrap(),
      "2.4000000000000004"
    );
    assert_eq!(
      interpret("Mean[HistogramDistribution[{1, 2, 2, 3, 4}, {2}]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Variance[HistogramDistribution[{1, 2, 2, 3, 4}]]").unwrap(),
      "1.1233333333333322"
    );
    assert_eq!(
      interpret("Variance[HistogramDistribution[{1, 2, 2, 3, 4}, {2}]]")
        .unwrap(),
      "29/15"
    );
    assert_eq!(
      interpret("StandardDeviation[HistogramDistribution[{1, 2, 2, 3, 4}]]")
        .unwrap(),
      "1.0598742063723092"
    );
    assert_eq!(
      interpret(
        "StandardDeviation[HistogramDistribution[{1, 2, 2, 3, 4}, {2}]]"
      )
      .unwrap(),
      "Sqrt[29/15]"
    );
  }

  #[test]
  fn symbolic_data_warns_and_stays_unevaluated() {
    clear_state();
    let r =
      woxi::interpret_with_stdout("HistogramDistribution[{x, y}]").unwrap();
    assert_eq!(r.result, "HistogramDistribution[{x, y}]");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "HistogramDistribution::invldd: The input data \
         HistogramDistribution[{x, y}] should be a vector or a matrix of \
         real numbers or a valid TemporalData object."
      )),
      "expected HistogramDistribution::invldd, got {:?}",
      r.warnings
    );
  }
}

mod empirical_quantiles {
  use super::*;

  #[test]
  fn quantile_is_inclusive_step() {
    // Smallest support value whose cumulative weight reaches q
    assert_eq!(
      interpret("Quantile[EmpiricalDistribution[{1, 2, 2, 3}], 1/2]").unwrap(),
      "2"
    );
    // CDF(1) = 1/4 reaches q = 1/4 inclusively
    assert_eq!(
      interpret("Quantile[EmpiricalDistribution[{1, 2, 2, 3}], 1/4]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Quantile[EmpiricalDistribution[{1, 2, 2, 3}], 9/10]").unwrap(),
      "3"
    );
  }

  #[test]
  fn quantile_boundaries() {
    assert_eq!(
      interpret("Quantile[EmpiricalDistribution[{1, 2, 2, 3}], 0]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Quantile[EmpiricalDistribution[{1, 2, 2, 3}], 1]").unwrap(),
      "3"
    );
  }

  #[test]
  fn median_inverse_cdf_survival() {
    assert_eq!(
      interpret("Median[EmpiricalDistribution[{1, 2, 2, 3}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("InverseCDF[EmpiricalDistribution[{1, 2, 2, 3}], 1/2]")
        .unwrap(),
      "2"
    );
    assert_eq!(
      interpret("SurvivalFunction[EmpiricalDistribution[{1, 2, 2, 3}], 2]")
        .unwrap(),
      "1/4"
    );
  }
}

mod product_distribution {
  use super::*;

  #[test]
  fn pdf_normal_pair() {
    assert_eq!(
      interpret(
        "PDF[ProductDistribution[NormalDistribution[], NormalDistribution[]], {x, y}]"
      )
      .unwrap(),
      "E^(-1/2*x^2 - y^2/2)/(2*Pi)"
    );
  }

  #[test]
  fn pdf_normal_exponential_coefficients() {
    // lambda = 2 folds 2/Sqrt[2*Pi] into the postfix Sqrt[2/Pi]
    assert_eq!(
      interpret(
        "PDF[ProductDistribution[NormalDistribution[], ExponentialDistribution[2]], {x, y}]"
      )
      .unwrap(),
      "Piecewise[{{E^(-1/2*x^2 - 2*y)*Sqrt[2/Pi], y >= 0}}, 0]"
    );
    assert_eq!(
      interpret(
        "PDF[ProductDistribution[NormalDistribution[], ExponentialDistribution[1]], {x, y}]"
      )
      .unwrap(),
      "Piecewise[{{E^(-1/2*x^2 - y)/Sqrt[2*Pi], y >= 0}}, 0]"
    );
    assert_eq!(
      interpret(
        "PDF[ProductDistribution[NormalDistribution[], ExponentialDistribution[3]], {x, y}]"
      )
      .unwrap(),
      "Piecewise[{{(3*E^(-1/2*x^2 - 3*y))/Sqrt[2*Pi], y >= 0}}, 0]"
    );
  }

  #[test]
  fn pdf_exponential_pair() {
    assert_eq!(
      interpret(
        "PDF[ProductDistribution[ExponentialDistribution[1], ExponentialDistribution[1]], {x, y}]"
      )
      .unwrap(),
      "Piecewise[{{E^(-x - y), x >= 0 && y >= 0}}, 0]"
    );
    assert_eq!(
      interpret(
        "PDF[ProductDistribution[ExponentialDistribution[2], ExponentialDistribution[3]], {x, y}]"
      )
      .unwrap(),
      "Piecewise[{{6*E^(-2*x - 3*y), x >= 0 && y >= 0}}, 0]"
    );
  }

  #[test]
  fn component_statistics() {
    assert_eq!(
      interpret(
        "Mean[ProductDistribution[NormalDistribution[m, s], ExponentialDistribution[2]]]"
      )
      .unwrap(),
      "{m, 1/2}"
    );
    assert_eq!(
      interpret(
        "Variance[ProductDistribution[NormalDistribution[m, s], ExponentialDistribution[2]]]"
      )
      .unwrap(),
      "{s^2, 1/4}"
    );
    assert_eq!(
      interpret(
        "Mean[ProductDistribution[ExponentialDistribution[1], ExponentialDistribution[2]]]"
      )
      .unwrap(),
      "{1, 1/2}"
    );
  }
}

mod uniform_sum_distribution {
  use super::*;

  #[test]
  fn mean_and_variance() {
    assert_eq!(interpret("Mean[UniformSumDistribution[3]]").unwrap(), "3/2");
    assert_eq!(
      interpret("Variance[UniformSumDistribution[3]]").unwrap(),
      "1/4"
    );
    // Symbolic n and the {min, max} range variant
    assert_eq!(interpret("Mean[UniformSumDistribution[n]]").unwrap(), "n/2");
    assert_eq!(
      interpret("Variance[UniformSumDistribution[n]]").unwrap(),
      "n/12"
    );
    assert_eq!(
      interpret("Mean[UniformSumDistribution[3, {-1, 1}]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Variance[UniformSumDistribution[3, {-1, 1}]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Mean[UniformSumDistribution[n, {a, b}]]").unwrap(),
      "((a + b)*n)/2"
    );
    assert_eq!(
      interpret("Variance[UniformSumDistribution[n, {a, b}]]").unwrap(),
      "((-a + b)^2*n)/12"
    );
  }

  #[test]
  fn pdf_piecewise_forms() {
    // n = 1 has no leading zero piece
    assert_eq!(
      interpret("PDF[UniformSumDistribution[1], x]").unwrap(),
      "Piecewise[{{1, 0 <= x <= 1}}, 0]"
    );
    assert_eq!(
      interpret("PDF[UniformSumDistribution[2], x]").unwrap(),
      "Piecewise[{{0, x < 0}, {x, Inequality[0, LessEqual, x, Less, 1]}, {2 - x, 1 <= x <= 2}}, 0]"
    );
    // Ascending inclusion-exclusion up to the midpoint, x -> n-x
    // reflections past it
    assert_eq!(
      interpret("PDF[UniformSumDistribution[3], x]").unwrap(),
      "Piecewise[{{0, x < 0}, {x^2/2, Inequality[0, LessEqual, x, Less, 1]}, {(-3*(-1 + x)^2 + x^2)/2, Inequality[1, LessEqual, x, Less, 2]}, {(3 - x)^2/2, 2 <= x <= 3}}, 0]"
    );
    assert_eq!(
      interpret("PDF[UniformSumDistribution[5], x]").unwrap(),
      "Piecewise[{{0, x < 0}, {x^4/24, Inequality[0, LessEqual, x, Less, 1]}, {(-5*(-1 + x)^4 + x^4)/24, Inequality[1, LessEqual, x, Less, 2]}, {(10*(-2 + x)^4 - 5*(-1 + x)^4 + x^4)/24, Inequality[2, LessEqual, x, Less, 3]}, {(-5*(4 - x)^4 + (5 - x)^4)/24, Inequality[3, LessEqual, x, Less, 4]}, {(5 - x)^4/24, 4 <= x <= 5}}, 0]"
    );
  }

  #[test]
  fn cdf_piecewise_forms() {
    assert_eq!(
      interpret("CDF[UniformSumDistribution[1], x]").unwrap(),
      "Piecewise[{{0, x < 0}, {x, 0 <= x <= 1}}, 1]"
    );
    assert_eq!(
      interpret("CDF[UniformSumDistribution[2], x]").unwrap(),
      "Piecewise[{{0, x < 0}, {x^2/2, Inequality[0, LessEqual, x, Less, 1]}, {1 - (2 - x)^2/2, 1 <= x <= 2}}, 1]"
    );
    // Middle pieces print expanded; past the midpoint they expand in
    // powers of (n - x)
    assert_eq!(
      interpret("CDF[UniformSumDistribution[3], x]").unwrap(),
      "Piecewise[{{0, x < 0}, {x^3/6, Inequality[0, LessEqual, x, Less, 1]}, {1/2 - (3*x)/2 + (3*x^2)/2 - x^3/3, Inequality[1, LessEqual, x, Less, 2]}, {1 - (3 - x)^3/6, 2 <= x <= 3}}, 1]"
    );
    assert_eq!(
      interpret("CDF[UniformSumDistribution[4], x]").unwrap(),
      "Piecewise[{{0, x < 0}, {x^4/24, Inequality[0, LessEqual, x, Less, 1]}, {-1/6 + (2*x)/3 - x^2 + (2*x^3)/3 - x^4/8, Inequality[1, LessEqual, x, Less, 2]}, {7/6 - (2*(4 - x))/3 + (4 - x)^2 - (2*(4 - x)^3)/3 + (4 - x)^4/8, Inequality[2, LessEqual, x, Less, 3]}, {1 - (4 - x)^4/24, 3 <= x <= 4}}, 1]"
    );
  }

  #[test]
  fn point_evaluation() {
    assert_eq!(
      interpret("PDF[UniformSumDistribution[3], 3/2]").unwrap(),
      "3/4"
    );
    assert_eq!(
      interpret("PDF[UniformSumDistribution[3], 1.5]").unwrap(),
      "0.75"
    );
    assert_eq!(
      interpret("CDF[UniformSumDistribution[3], 1/2]").unwrap(),
      "1/48"
    );
  }
}

mod beta_binomial_distribution {
  use super::*;

  #[test]
  fn moments() {
    assert_eq!(
      interpret("Mean[BetaBinomialDistribution[2, 3, 10]]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("Variance[BetaBinomialDistribution[2, 3, 10]]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("Mean[BetaBinomialDistribution[1/2, 3/2, 6]]").unwrap(),
      "3/2"
    );
    // Fully symbolic closed forms
    assert_eq!(
      interpret("Mean[BetaBinomialDistribution[a, b, n]]").unwrap(),
      "(a*n)/(a + b)"
    );
    assert_eq!(
      interpret("Variance[BetaBinomialDistribution[a, b, n]]").unwrap(),
      "(a*b*n*(a + b + n))/((a + b)^2*(1 + a + b))"
    );
  }

  #[test]
  fn pdf_values() {
    assert_eq!(
      interpret("PDF[BetaBinomialDistribution[2, 3, 10], 4]").unwrap(),
      "20/143"
    );
    assert_eq!(
      interpret("PDF[BetaBinomialDistribution[1/2, 3/2, 4], 2]").unwrap(),
      "9/64"
    );
    // Out of range or non-integer points vanish
    assert_eq!(
      interpret("PDF[BetaBinomialDistribution[2, 3, 10], -1]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("PDF[BetaBinomialDistribution[2, 3, 10], 11]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("PDF[BetaBinomialDistribution[2, 3, 10], 1/2]").unwrap(),
      "0"
    );
  }

  #[test]
  fn pdf_symbolic_forms() {
    // Numeric n evaluates the Pochhammer denominator and prints 10 - k
    assert_eq!(
      interpret("PDF[BetaBinomialDistribution[2, 3, 10], k]").unwrap(),
      "Piecewise[{{(Binomial[10, k]*Pochhammer[2, k]*Pochhammer[3, 10 - k])/3632428800, 0 <= k <= 10}}, 0]"
    );
    // Symbolic parameters keep everything unevaluated and print -k + n
    assert_eq!(
      interpret("PDF[BetaBinomialDistribution[a, b, n], k]").unwrap(),
      "Piecewise[{{(Binomial[n, k]*Pochhammer[a, k]*Pochhammer[b, -k + n])/Pochhammer[a + b, n], 0 <= k <= n}}, 0]"
    );
  }

  #[test]
  fn cdf_values() {
    assert_eq!(
      interpret("CDF[BetaBinomialDistribution[2, 3, 4], 2]").unwrap(),
      "53/70"
    );
    assert_eq!(
      interpret("CDF[BetaBinomialDistribution[2, 3, 10], -1]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("CDF[BetaBinomialDistribution[2, 3, 10], 15]").unwrap(),
      "1"
    );
  }

  // Quantile is the smallest k in 0..n with CDF(k) >= q; Median is the 1/2
  // quantile. Support is finite, so q = 1 gives n (not Infinity).
  #[test]
  fn quantile_and_median() {
    assert_eq!(
      interpret("Quantile[BetaBinomialDistribution[1, 2, 10], 1/2]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Quantile[BetaBinomialDistribution[1, 2, 10], 9/10]").unwrap(),
      "7"
    );
    assert_eq!(
      interpret("Quantile[BetaBinomialDistribution[2, 3, 8], 1/4]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Median[BetaBinomialDistribution[1, 2, 10]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn quantile_edges() {
    assert_eq!(
      interpret("Quantile[BetaBinomialDistribution[1, 2, 10], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[BetaBinomialDistribution[1, 2, 10], 1]").unwrap(),
      "10"
    );
  }
}

mod beta_prime_distribution {
  use super::*;

  #[test]
  fn moments() {
    assert_eq!(
      interpret("Mean[BetaPrimeDistribution[3, 5]]").unwrap(),
      "3/4"
    );
    assert_eq!(
      interpret("Variance[BetaPrimeDistribution[3, 5]]").unwrap(),
      "7/16"
    );
    // Existence conditions: mean needs q > 1, variance q > 2 — and the
    // dead branch must not evaluate (no Power::infy message)
    assert_eq!(
      interpret("Mean[BetaPrimeDistribution[3, 1]]").unwrap(),
      "Infinity"
    );
    assert_eq!(interpret("Mean[BetaPrimeDistribution[3, 2]]").unwrap(), "3");
    assert_eq!(
      interpret("Variance[BetaPrimeDistribution[3, 2]]").unwrap(),
      "Indeterminate"
    );
    // Symbolic parameters keep the conditions as Piecewise
    assert_eq!(
      interpret("Mean[BetaPrimeDistribution[p, q]]").unwrap(),
      "Piecewise[{{p/(-1 + q), q > 1}}, Infinity]"
    );
    assert_eq!(
      interpret("Variance[BetaPrimeDistribution[p, q]]").unwrap(),
      "Piecewise[{{(p*(-1 + p + q))/((-2 + q)*(-1 + q)^2), q > 2}}, Indeterminate]"
    );
  }

  #[test]
  fn pdf_forms() {
    assert_eq!(
      interpret("PDF[BetaPrimeDistribution[3, 5], x]").unwrap(),
      "Piecewise[{{(105*x^2)/(1 + x)^8, x > 0}}, 0]"
    );
    // Half-integer parameters hoist the Beta rational into the numerator
    assert_eq!(
      interpret("PDF[BetaPrimeDistribution[1/2, 3/2], x]").unwrap(),
      "Piecewise[{{2/(Pi*Sqrt[x]*(1 + x)^2), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[BetaPrimeDistribution[p, q], x]").unwrap(),
      "Piecewise[{{(x^(-1 + p)*(1 + x)^(-p - q))/Beta[p, q], x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[BetaPrimeDistribution[3, 5], 2]").unwrap(),
      "140/2187"
    );
    assert_eq!(
      interpret("PDF[BetaPrimeDistribution[3, 5], -1]").unwrap(),
      "0"
    );
  }

  #[test]
  fn cdf_forms() {
    assert_eq!(
      interpret("CDF[BetaPrimeDistribution[3, 5], x]").unwrap(),
      "Piecewise[{{BetaRegularized[x/(1 + x), 3, 5], x > 0}}, 0]"
    );
    // Exact through the new BetaRegularized integer path
    assert_eq!(
      interpret("CDF[BetaPrimeDistribution[3, 5], 2]").unwrap(),
      "232/243"
    );
  }

  // The 3-argument BetaPrimeDistribution[p, q, s] adds a scale s (power 1); the
  // 4-argument BetaPrimeDistribution[p, q, b, a] adds a power b and scale a.
  // Verified against wolframscript.
  #[test]
  fn three_arg_scale_forms() {
    assert_eq!(
      interpret("PDF[BetaPrimeDistribution[p, q, s], x]").unwrap(),
      "Piecewise[{{((x/s)^(-1 + p)*(1 + x/s)^(-p - q))/(s*Beta[p, q]), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[BetaPrimeDistribution[p, q, s], x]").unwrap(),
      "Piecewise[{{BetaRegularized[x/(s + x), p, q], x > 0}}, 0]"
    );
    assert_eq!(
      interpret("Mean[BetaPrimeDistribution[p, q, s]]").unwrap(),
      "Piecewise[{{(p*s)/(-1 + q), q > 1}}, Infinity]"
    );
    assert_eq!(
      interpret("Variance[BetaPrimeDistribution[p, q, s]]").unwrap(),
      "Piecewise[{{(p*(-1 + p + q)*s^2)/((-2 + q)*(-1 + q)^2), q > 2}}, Indeterminate]"
    );
    assert_eq!(
      interpret("Variance[BetaPrimeDistribution[3, 5, 2]]").unwrap(),
      "7/4"
    );
  }

  #[test]
  fn four_arg_power_scale_forms() {
    assert_eq!(
      interpret("PDF[BetaPrimeDistribution[p, q, b, a], x]").unwrap(),
      "Piecewise[{{(b*(x/a)^(-1 + b*p)*(1 + (x/a)^b)^(-p - q))/(a*Beta[p, q]), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[BetaPrimeDistribution[p, q, b, a], x]").unwrap(),
      "Piecewise[{{BetaRegularized[x^b/(a^b + x^b), p, q], x > 0}}, 0]"
    );
    assert_eq!(
      interpret("Mean[BetaPrimeDistribution[p, q, b, a]]").unwrap(),
      "Piecewise[{{(a*Gamma[b^(-1) + p]*Gamma[-b^(-1) + q])/(Gamma[p]*Gamma[q]), 1 < b*q}}, Infinity]"
    );
    assert_eq!(
      interpret("Variance[BetaPrimeDistribution[p, q, b, a]]").unwrap(),
      "Piecewise[{{(a^2*(Gamma[p]*Gamma[2/b + p]*Gamma[q]*Gamma[-2/b + q] - Gamma[b^(-1) + p]^2*Gamma[-b^(-1) + q]^2))/(Gamma[p]^2*Gamma[q]^2), b*q > 2}}, Indeterminate]"
    );
  }

  #[test]
  fn generalized_at_points() {
    assert_eq!(
      interpret("PDF[BetaPrimeDistribution[2, 3, 1, 2], 1]").unwrap(),
      "32/81"
    );
    assert_eq!(
      interpret("CDF[BetaPrimeDistribution[2, 3, 1, 2], 2]").unwrap(),
      "11/16"
    );
    assert_eq!(
      interpret("Mean[BetaPrimeDistribution[2, 3, 2, 1]]").unwrap(),
      "(9*Pi)/32"
    );
    // The value-correct variance matches even where the symbolic form is heavy.
    assert_eq!(
      interpret("Round[N[Variance[BetaPrimeDistribution[2, 5, 3, 1]]], 10^-6]")
        .unwrap(),
      "47893/1000000"
    );
  }
}

mod beta_regularized_exact {
  use super::*;

  #[test]
  fn integer_parameters_evaluate_exactly() {
    // Regression: stayed unevaluated before; I_z(a,b) is polynomial in
    // z for integer a, b
    assert_eq!(interpret("BetaRegularized[2/3, 3, 5]").unwrap(), "232/243");
    assert_eq!(interpret("BetaRegularized[1/2, 2, 2]").unwrap(), "1/2");
  }
}

mod noncentral_chi_square_distribution {
  use super::*;

  #[test]
  fn moments() {
    assert_eq!(
      interpret("Mean[NoncentralChiSquareDistribution[3, 2]]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("Variance[NoncentralChiSquareDistribution[3, 2]]").unwrap(),
      "14"
    );
    assert_eq!(
      interpret("Mean[NoncentralChiSquareDistribution[v, l]]").unwrap(),
      "l + v"
    );
    assert_eq!(
      interpret("Variance[NoncentralChiSquareDistribution[v, l]]").unwrap(),
      "4*l + 2*v"
    );
  }

  #[test]
  fn pdf_odd_degrees_collapse_to_hyperbolics() {
    // v = 3: Sinh with the Sqrt[2 l Pi] denominator canonicalizing
    // per lambda (extracted square, merged radical, dropped unit)
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[3, 2], x]").unwrap(),
      "Piecewise[{{(E^((-2 - x)/2)*Sinh[Sqrt[2]*Sqrt[x]])/(2*Sqrt[Pi]), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[3, 3], x]").unwrap(),
      "Piecewise[{{(E^((-3 - x)/2)*Sinh[Sqrt[3]*Sqrt[x]])/Sqrt[6*Pi], x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[3, 1/2], x]").unwrap(),
      "Piecewise[{{(E^((-1/2 - x)/2)*Sinh[Sqrt[x]/Sqrt[2]])/Sqrt[Pi], x > 0}}, 0]"
    );
    // v = 1: Cosh form
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[1, 2], x]").unwrap(),
      "Piecewise[{{(E^((-2 - x)/2)*Cosh[Sqrt[2]*Sqrt[x]])/(Sqrt[2*Pi]*Sqrt[x]), x > 0}}, 0]"
    );
  }

  #[test]
  fn pdf_even_degrees_keep_hypergeometric() {
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[2, 2], x]").unwrap(),
      "Piecewise[{{(E^((-2 - x)/2)*Hypergeometric0F1Regularized[1, x/2])/2, x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[4, 3], x]").unwrap(),
      "Piecewise[{{(E^((-3 - x)/2)*x*Hypergeometric0F1Regularized[2, (3*x)/4])/4, x > 0}}, 0]"
    );
    // Fully symbolic skeleton
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[v, l], x]").unwrap(),
      "Piecewise[{{(E^((-l - x)/2)*x^(-1 + v/2)*Hypergeometric0F1Regularized[v/2, (l*x)/4])/2^(v/2), x > 0}}, 0]"
    );
    // Points evaluate for even v
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[2, 2], 3]").unwrap(),
      "Hypergeometric0F1Regularized[1, 3/2]/(2*E^(5/2))"
    );
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[3, 2], -1]").unwrap(),
      "0"
    );
  }

  #[test]
  fn zero_noncentrality_is_chi_square() {
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[1, 0], x]").unwrap(),
      "Piecewise[{{1/(E^(x/2)*Sqrt[2*Pi]*Sqrt[x]), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[2, 0], x]").unwrap(),
      "Piecewise[{{1/(2*E^(x/2)), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[3, 0], x]").unwrap(),
      "Piecewise[{{Sqrt[x]/(E^(x/2)*Sqrt[2*Pi]), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[4, 0], x]").unwrap(),
      "Piecewise[{{x/(4*E^(x/2)), x > 0}}, 0]"
    );
    // (v-2)!! coefficient appears from v = 5
    assert_eq!(
      interpret("PDF[NoncentralChiSquareDistribution[5, 0], x]").unwrap(),
      "Piecewise[{{x^(3/2)/(3*E^(x/2)*Sqrt[2*Pi]), x > 0}}, 0]"
    );
  }
}

mod noncentral_chi_square_cdf {
  use super::*;

  #[test]
  fn marcum_q_forms() {
    assert_eq!(
      interpret("CDF[NoncentralChiSquareDistribution[3, 2], x]").unwrap(),
      "Piecewise[{{MarcumQ[3/2, Sqrt[2], 0, Sqrt[x]], x > 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[NoncentralChiSquareDistribution[v, l], x]").unwrap(),
      "Piecewise[{{MarcumQ[v/2, Sqrt[l], 0, Sqrt[x]], x > 0}}, 0]"
    );
    // Exact points stay symbolic, just like wolframscript
    assert_eq!(
      interpret("CDF[NoncentralChiSquareDistribution[3, 2], 2]").unwrap(),
      "MarcumQ[3/2, Sqrt[2], 0, Sqrt[2]]"
    );
    assert_eq!(
      interpret("CDF[NoncentralChiSquareDistribution[3, 2], -1]").unwrap(),
      "0"
    );
    // Real points evaluate through the MarcumQ series
    assert_eq!(
      interpret("Round[10^10 CDF[NoncentralChiSquareDistribution[3, 2], 2.5]]")
        .unwrap(),
      "2899007987"
    );
  }
}

mod exponential_power_distribution {
  use super::*;

  #[test]
  fn moments() {
    assert_eq!(
      interpret("Mean[ExponentialPowerDistribution[2, 0, 1]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Variance[ExponentialPowerDistribution[2, 0, 1]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Variance[ExponentialPowerDistribution[1, 0, 1]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Variance[ExponentialPowerDistribution[3, 2, 5]]").unwrap(),
      "(25*3^(2/3))/Gamma[1/3]"
    );
    assert_eq!(
      interpret("Mean[ExponentialPowerDistribution[k, m, s]]").unwrap(),
      "m"
    );
    assert_eq!(
      interpret("Variance[ExponentialPowerDistribution[k, m, s]]").unwrap(),
      "(k^(2/k)*s^2*Gamma[3/k])/Gamma[k^(-1)]"
    );
  }

  #[test]
  fn pdf_forms() {
    // k = 2, m = 0: both branches canonicalize identically and the
    // Piecewise collapses to the plain normal density
    assert_eq!(
      interpret("PDF[ExponentialPowerDistribution[2, 0, 1], x]").unwrap(),
      "1/(E^(x^2/2)*Sqrt[2*Pi])"
    );
    // Nonzero location keeps the mirrored branches
    assert_eq!(
      interpret("PDF[ExponentialPowerDistribution[2, 1, 2], x]").unwrap(),
      "Piecewise[{{1/(2*E^((-1 + x)^2/8)*Sqrt[2*Pi]), x >= 1}}, 1/(2*E^((1 - x)^2/8)*Sqrt[2*Pi])]"
    );
    // k = 1 is Laplace
    assert_eq!(
      interpret("PDF[ExponentialPowerDistribution[1, 0, 1], x]").unwrap(),
      "Piecewise[{{1/(2*E^x), x >= 0}}, E^x/2]"
    );
    // Odd k flips the lower branch's exponent into the numerator
    assert_eq!(
      interpret("PDF[ExponentialPowerDistribution[3, 0, 1], x]").unwrap(),
      "Piecewise[{{1/(2*3^(1/3)*E^(x^3/3)*Gamma[4/3]), x >= 0}}, E^(x^3/3)/(2*3^(1/3)*Gamma[4/3])]"
    );
    assert_eq!(
      interpret("PDF[ExponentialPowerDistribution[k, m, s], x]").unwrap(),
      "Piecewise[{{1/(2*E^(((-m + x)/s)^k/k)*k^k^(-1)*s*Gamma[1 + k^(-1)]), x >= m}}, 1/(2*E^(((m - x)/s)^k/k)*k^k^(-1)*s*Gamma[1 + k^(-1)])]"
    );
  }

  #[test]
  fn cdf_forms() {
    assert_eq!(
      interpret("CDF[ExponentialPowerDistribution[2, 0, 1], x]").unwrap(),
      "Piecewise[{{GammaRegularized[1/2, x^2/2]/2, x < 0}}, 1 - GammaRegularized[1/2, x^2/2]/2]"
    );
    // k = 1 evaluates through GammaRegularized[1, z] = E^(-z)
    assert_eq!(
      interpret("CDF[ExponentialPowerDistribution[1, 0, 1], x]").unwrap(),
      "Piecewise[{{E^x/2, x < 0}}, 1 - 1/(2*E^x)]"
    );
    assert_eq!(
      interpret("CDF[ExponentialPowerDistribution[k, m, s], x]").unwrap(),
      "Piecewise[{{GammaRegularized[k^(-1), ((m - x)/s)^k/k]/2, x < m}}, 1 - GammaRegularized[k^(-1), ((-m + x)/s)^k/k]/2]"
    );
  }
}

mod gamma_regularized_order_one {
  use super::*;

  #[test]
  fn evaluates_symbolically() {
    // Wolfram auto-evaluates order one even for symbolic z
    assert_eq!(interpret("GammaRegularized[1, x]").unwrap(), "E^(-x)");
    // ...but not higher integer orders
    assert_eq!(
      interpret("GammaRegularized[4, x]").unwrap(),
      "GammaRegularized[4, x]"
    );
  }
}

mod rice_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    assert_eq!(
      interpret("PDF[RiceDistribution[2, 1], x]").unwrap(),
      "Piecewise[{{E^((-4 - x^2)/2)*x*BesselI[0, 2*x], x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[RiceDistribution[a, b], x]").unwrap(),
      "Piecewise[{{(E^((-a^2 - x^2)/(2*b^2))*x*BesselI[0, (a*x)/b^2])/b^2, x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[RiceDistribution[2, 1], 1]").unwrap(),
      "BesselI[0, 2]/E^(5/2)"
    );
    assert_eq!(interpret("PDF[RiceDistribution[2, 1], -1]").unwrap(), "0");
  }

  #[test]
  fn moments_factor_bessel_sums() {
    assert_eq!(
      interpret("Mean[RiceDistribution[2, 1]]").unwrap(),
      "(Sqrt[Pi/2]*(3*BesselI[0, 1] + 2*BesselI[1, 1]))/E"
    );
    // Rational k pulls the common denominator out of the sum
    assert_eq!(
      interpret("Mean[RiceDistribution[1, 1]]").unwrap(),
      "(Sqrt[Pi/2]*(3*BesselI[0, 1/4] + BesselI[1, 1/4]))/(2*E^(1/4))"
    );
    assert_eq!(
      interpret("Mean[RiceDistribution[1, 2]]").unwrap(),
      "(Sqrt[Pi/2]*(9*BesselI[0, 1/16] + BesselI[1, 1/16]))/(4*E^(1/16))"
    );
    // b/q can cancel completely
    assert_eq!(
      interpret("Mean[RiceDistribution[2, 2]]").unwrap(),
      "(Sqrt[Pi/2]*(3*BesselI[0, 1/4] + BesselI[1, 1/4]))/E^(1/4)"
    );
    // Rayleigh special case
    assert_eq!(
      interpret("Mean[RiceDistribution[0, 1]]").unwrap(),
      "Sqrt[Pi/2]"
    );
    assert_eq!(
      interpret("Variance[RiceDistribution[2, 1]]").unwrap(),
      "6 - (Pi*(3*BesselI[0, 1] + 2*BesselI[1, 1])^2)/(2*E^2)"
    );
    assert_eq!(
      interpret("Variance[RiceDistribution[1, 1]]").unwrap(),
      "3 - (Pi*(3*BesselI[0, 1/4] + BesselI[1, 1/4])^2)/(8*Sqrt[E])"
    );
    assert_eq!(
      interpret("Variance[RiceDistribution[0, 1]]").unwrap(),
      "2 - Pi/2"
    );
    // Symbolic parameters keep the LaguerreL forms
    assert_eq!(
      interpret("Mean[RiceDistribution[a, b]]").unwrap(),
      "b*Sqrt[Pi/2]*LaguerreL[1/2, -1/2*a^2/b^2]"
    );
    assert_eq!(
      interpret("Variance[RiceDistribution[a, b]]").unwrap(),
      "a^2 + 2*b^2 - (b^2*Pi*LaguerreL[1/2, -1/2*a^2/b^2]^2)/2"
    );
  }

  #[test]
  fn cdf_uses_marcum_q() {
    assert_eq!(
      interpret("CDF[RiceDistribution[2, 1], x]").unwrap(),
      "Piecewise[{{MarcumQ[1, 2, 0, x], x > 0}}, 0]"
    );
    // Real points evaluate through the MarcumQ series
    assert_eq!(
      interpret("Round[10^10 CDF[RiceDistribution[2, 1], 2.5]]").unwrap(),
      "6058960755"
    );
  }
}

mod min_stable_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    // g = 0 is the Gumbel-min branch with full real support
    assert_eq!(
      interpret("PDF[MinStableDistribution[0, 1, 0], x]").unwrap(),
      "E^(-E^x + x)"
    );
    assert_eq!(
      interpret("PDF[MinStableDistribution[2, 3, 0], x]").unwrap(),
      "E^(-E^((-2 + x)/3) + (-2 + x)/3)/3"
    );
    assert_eq!(
      interpret("PDF[MinStableDistribution[0, 1, 1], x]").unwrap(),
      "Piecewise[{{1/(E^(1 - x)^(-1)*(1 - x)^2), 1 - x > 0}}, 0]"
    );
    // Negative shape folds the sign into the difference
    assert_eq!(
      interpret("PDF[MinStableDistribution[0, 1, -1], x]").unwrap(),
      "Piecewise[{{E^(-1 - x), 1 + x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[MinStableDistribution[a, b, g], x]").unwrap(),
      "Piecewise[{{E^(-E^((-a + x)/b) - (a - x)/b)/b, g == 0}, {(1 + (g*(a - x))/b)^(-1 - g^(-1))/(b*E^(1 + (g*(a - x))/b)^(-g^(-1))), g != 0 && 1 + (g*(a - x))/b > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[MinStableDistribution[0, 1, 1], 1/2]").unwrap(),
      "4/E^2"
    );
    assert_eq!(
      interpret("PDF[MinStableDistribution[0, 1, 1], 2]").unwrap(),
      "0"
    );
  }

  #[test]
  fn cdf_forms() {
    assert_eq!(
      interpret("CDF[MinStableDistribution[0, 1, 0], x]").unwrap(),
      "1 - E^(-E^x)"
    );
    // Default is 1 above the support for g > 0, 0 below it for g < 0
    assert_eq!(
      interpret("CDF[MinStableDistribution[0, 1, 1], x]").unwrap(),
      "Piecewise[{{1 - E^(-(1 - x)^(-1)), 1 - x > 0}}, 1]"
    );
    assert_eq!(
      interpret("CDF[MinStableDistribution[0, 1, -1], x]").unwrap(),
      "Piecewise[{{1 - E^(-1 - x), 1 + x > 0}}, 0]"
    );
    // The symbolic form keeps three pieces
    assert_eq!(
      interpret("CDF[MinStableDistribution[a, b, g], x]").unwrap(),
      "Piecewise[{{1 - E^(-E^((-a + x)/b)), g == 0}, {1 - E^(-(1 + (g*(a - x))/b)^(-g^(-1))), g != 0 && 1 + (g*(a - x))/b > 0}, {1, g > 0 && 1 + (g*(a - x))/b <= 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[MinStableDistribution[0, 1, 1], 1/2]").unwrap(),
      "1 - E^(-2)"
    );
  }

  #[test]
  fn moments_with_existence_conditions() {
    assert_eq!(
      interpret("Mean[MinStableDistribution[0, 1, 0]]").unwrap(),
      "-EulerGamma"
    );
    assert_eq!(
      interpret("Mean[MinStableDistribution[2, 3, 0]]").unwrap(),
      "2 - 3*EulerGamma"
    );
    assert_eq!(
      interpret("Mean[MinStableDistribution[2, 3, 1/2]]").unwrap(),
      "2*(4 - 3*Sqrt[Pi])"
    );
    // The mean needs g < 1, the variance 2 g < 1
    assert_eq!(
      interpret("Mean[MinStableDistribution[0, 1, 1]]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Variance[MinStableDistribution[0, 1, 1/2]]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Variance[MinStableDistribution[2, 3, 0]]").unwrap(),
      "(3*Pi^2)/2"
    );
    assert_eq!(
      interpret("Variance[MinStableDistribution[0, 1, 1/4]]").unwrap(),
      "16*(Sqrt[Pi] - Gamma[3/4]^2)"
    );
    assert_eq!(
      interpret("Mean[MinStableDistribution[a, b, g]]").unwrap(),
      "Piecewise[{{a - b*EulerGamma, g == 0}, {(b + a*g - b*Gamma[1 - g])/g, g != 0 && g < 1}}, Indeterminate]"
    );
    assert_eq!(
      interpret("Variance[MinStableDistribution[a, b, g]]").unwrap(),
      "Piecewise[{{(b^2*Pi^2)/6, g == 0}, {(b^2*(Gamma[1 - 2*g] - Gamma[1 - g]^2))/g^2, g != 0 && 2*g < 1}}, Indeterminate]"
    );
  }
}

mod max_stable_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    assert_eq!(
      interpret("PDF[MaxStableDistribution[0, 1, 0], x]").unwrap(),
      "E^(-E^(-x) - x)"
    );
    // The second exponent term reuses the (a - x)/b argument
    assert_eq!(
      interpret("PDF[MaxStableDistribution[2, 3, 0], x]").unwrap(),
      "E^(-E^((2 - x)/3) + (2 - x)/3)/3"
    );
    assert_eq!(
      interpret("PDF[MaxStableDistribution[0, 1, 1], x]").unwrap(),
      "Piecewise[{{1/(E^(1 + x)^(-1)*(1 + x)^2), 1 + x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[MaxStableDistribution[a, b, g], x]").unwrap(),
      "Piecewise[{{E^(-E^((a - x)/b) - (-a + x)/b)/b, g == 0}, {(1 + (g*(-a + x))/b)^(-1 - g^(-1))/(b*E^(1 + (g*(-a + x))/b)^(-g^(-1))), g != 0 && 1 + (g*(-a + x))/b > 0}}, 0]"
    );
    // Negative shape folds the sign into (a - x)
    assert_eq!(
      interpret("PDF[MaxStableDistribution[1, 2, -1/2], x]").unwrap(),
      "Piecewise[{{(1 + (1 - x)/4)/(2*E^(1 + (1 - x)/4)^2), 1 + (1 - x)/4 > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[MaxStableDistribution[0, 1, 1], -1/2]").unwrap(),
      "4/E^2"
    );
  }

  #[test]
  fn cdf_forms() {
    assert_eq!(
      interpret("CDF[MaxStableDistribution[0, 1, 0], x]").unwrap(),
      "E^(-E^(-x))"
    );
    // Defaults mirror MinStable: 0 below the support for g > 0,
    // 1 above it for g < 0
    assert_eq!(
      interpret("CDF[MaxStableDistribution[0, 1, 1], x]").unwrap(),
      "Piecewise[{{E^(-(1 + x)^(-1)), 1 + x > 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[MaxStableDistribution[0, 1, -1], x]").unwrap(),
      "Piecewise[{{E^(-1 + x), 1 - x > 0}}, 1]"
    );
    assert_eq!(
      interpret("CDF[MaxStableDistribution[a, b, g], x]").unwrap(),
      "Piecewise[{{E^(-E^((a - x)/b)), g == 0}, {E^(-(1 + (g*(-a + x))/b)^(-g^(-1))), g != 0 && 1 + (g*(-a + x))/b > 0}, {0, g > 0 && 1 + (g*(-a + x))/b <= 0}}, 1]"
    );
    assert_eq!(
      interpret("CDF[MaxStableDistribution[0, 1, 1], -2]").unwrap(),
      "0"
    );
  }

  #[test]
  fn moments() {
    assert_eq!(
      interpret("Mean[MaxStableDistribution[0, 1, 0]]").unwrap(),
      "EulerGamma"
    );
    assert_eq!(
      interpret("Mean[MaxStableDistribution[2, 3, 1/2]]").unwrap(),
      "2*(-2 + 3*Sqrt[Pi])"
    );
    assert_eq!(
      interpret("Mean[MaxStableDistribution[0, 1, 1]]").unwrap(),
      "Indeterminate"
    );
    assert_eq!(
      interpret("Mean[MaxStableDistribution[a, b, g]]").unwrap(),
      "Piecewise[{{a + b*EulerGamma, g == 0}, {(-b + a*g + b*Gamma[1 - g])/g, g != 0 && g < 1}}, Indeterminate]"
    );
    // Variance is identical to MinStableDistribution's
    assert_eq!(
      interpret("Variance[MaxStableDistribution[0, 1, 1/4]]").unwrap(),
      "16*(Sqrt[Pi] - Gamma[3/4]^2)"
    );
    assert_eq!(
      interpret("Variance[MaxStableDistribution[a, b, g]]").unwrap(),
      "Piecewise[{{(b^2*Pi^2)/6, g == 0}, {(b^2*(Gamma[1 - 2*g] - Gamma[1 - g]^2))/g^2, g != 0 && 2*g < 1}}, Indeterminate]"
    );
  }
}

mod triangular_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    assert_eq!(
      interpret("PDF[TriangularDistribution[{0, 2}], x]").unwrap(),
      "Piecewise[{{x, 0 <= x <= 1}, {2 - x, Inequality[1, Less, x, LessEqual, 2]}}, 0]"
    );
    assert_eq!(
      interpret("PDF[TriangularDistribution[{0, 4}, 1], x]").unwrap(),
      "Piecewise[{{x/2, 0 <= x <= 1}, {(4 - x)/6, Inequality[1, Less, x, LessEqual, 4]}}, 0]"
    );
    // No arguments defaults to {0, 1} with mode 1/2; the falling piece
    // keeps its factored 4*(1 - x) form
    assert_eq!(
      interpret("PDF[TriangularDistribution[], x]").unwrap(),
      "Piecewise[{{4*x, 0 <= x <= 1/2}, {4*(1 - x), Inequality[1/2, Less, x, LessEqual, 1]}}, 0]"
    );
    assert_eq!(
      interpret("PDF[TriangularDistribution[{1, 5}], x]").unwrap(),
      "Piecewise[{{(-1 + x)/4, 1 <= x <= 3}, {(5 - x)/4, Inequality[3, Less, x, LessEqual, 5]}}, 0]"
    );
    assert_eq!(
      interpret("PDF[TriangularDistribution[{a, b}, c], x]").unwrap(),
      "Piecewise[{{(2*(-a + x))/((-a + b)*(-a + c)), a <= x <= c}, {(2*(b - x))/((-a + b)*(b - c)), Inequality[c, Less, x, LessEqual, b]}}, 0]"
    );
    assert_eq!(
      interpret("PDF[TriangularDistribution[{0, 2}], 1/2]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("PDF[TriangularDistribution[{0, 2}], 3]").unwrap(),
      "0"
    );
  }

  #[test]
  fn cdf_forms() {
    assert_eq!(
      interpret("CDF[TriangularDistribution[{0, 2}], x]").unwrap(),
      "Piecewise[{{x^2/2, 0 <= x <= 1}, {1 - (2 - x)^2/2, Inequality[1, Less, x, LessEqual, 2]}, {1, x > 2}}, 0]"
    );
    assert_eq!(
      interpret("CDF[TriangularDistribution[], x]").unwrap(),
      "Piecewise[{{2*x^2, 0 <= x <= 1/2}, {1 - 2*(1 - x)^2, Inequality[1/2, Less, x, LessEqual, 1]}, {1, x > 1}}, 0]"
    );
    assert_eq!(
      interpret("CDF[TriangularDistribution[{a, b}, c], x]").unwrap(),
      "Piecewise[{{(-a + x)^2/((-a + b)*(-a + c)), a <= x <= c}, {1 - (b - x)^2/((-a + b)*(b - c)), Inequality[c, Less, x, LessEqual, b]}, {1, x > b}}, 0]"
    );
    assert_eq!(
      interpret("CDF[TriangularDistribution[{0, 4}, 1], 2]").unwrap(),
      "2/3"
    );
    assert_eq!(
      interpret("CDF[TriangularDistribution[{0, 2}], -1]").unwrap(),
      "0"
    );
  }

  #[test]
  fn moments() {
    assert_eq!(
      interpret("Mean[TriangularDistribution[{0, 4}, 1]]").unwrap(),
      "5/3"
    );
    assert_eq!(
      interpret("Mean[TriangularDistribution[{0, 2}]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Mean[TriangularDistribution[{a, b}, c]]").unwrap(),
      "(a + b + c)/3"
    );
    assert_eq!(
      interpret("Variance[TriangularDistribution[{0, 4}, 1]]").unwrap(),
      "13/18"
    );
    assert_eq!(
      interpret("Variance[TriangularDistribution[{a, b}, c]]").unwrap(),
      "(a^2 - a*b + b^2 - a*c - b*c + c^2)/18"
    );
  }

  // The symmetric 2-argument form TriangularDistribution[{a, b}] (mode at the
  // midpoint) must collapse to the simple symmetric moments, not the
  // unsimplified 3-parameter formula with c = (a+b)/2 substituted.
  #[test]
  fn symmetric_two_arg_moments() {
    assert_eq!(
      interpret("Mean[TriangularDistribution[{a, b}]]").unwrap(),
      "(a + b)/2"
    );
    assert_eq!(
      interpret("Variance[TriangularDistribution[{a, b}]]").unwrap(),
      "(-a + b)^2/24"
    );
    assert_eq!(
      interpret("StandardDeviation[TriangularDistribution[{a, b}]]").unwrap(),
      "(-a + b)/(2*Sqrt[6])"
    );
    // Numeric symmetric form.
    assert_eq!(
      interpret("Variance[TriangularDistribution[{0, 6}]]").unwrap(),
      "3/2"
    );
  }
}

mod maxwell_distribution {
  use super::*;

  #[test]
  fn pdf_radical_canonicalization() {
    assert_eq!(
      interpret("PDF[MaxwellDistribution[1], x]").unwrap(),
      "Piecewise[{{(Sqrt[2/Pi]*x^2)/E^(x^2/2), x > 0}}, 0]"
    );
    // Powers of two in the scale's cube merge into Sqrt[2*Pi]...
    assert_eq!(
      interpret("PDF[MaxwellDistribution[2], x]").unwrap(),
      "Piecewise[{{x^2/(4*E^(x^2/8)*Sqrt[2*Pi]), x > 0}}, 0]"
    );
    // ...while odd factors and numerators keep Sqrt[2/Pi]
    assert_eq!(
      interpret("PDF[MaxwellDistribution[3], x]").unwrap(),
      "Piecewise[{{(Sqrt[2/Pi]*x^2)/(27*E^(x^2/18)), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[MaxwellDistribution[1/2], x]").unwrap(),
      "Piecewise[{{(8*Sqrt[2/Pi]*x^2)/E^(2*x^2), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[MaxwellDistribution[s], x]").unwrap(),
      "Piecewise[{{(Sqrt[2/Pi]*x^2)/(E^(x^2/(2*s^2))*s^3), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[MaxwellDistribution[1], 2]").unwrap(),
      "(4*Sqrt[2/Pi])/E^2"
    );
    assert_eq!(interpret("PDF[MaxwellDistribution[1], -1]").unwrap(), "0");
  }

  #[test]
  fn cdf_forms() {
    assert_eq!(
      interpret("CDF[MaxwellDistribution[1], x]").unwrap(),
      "Piecewise[{{-((Sqrt[2/Pi]*x)/E^(x^2/2)) + Erf[x/Sqrt[2]], x > 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[MaxwellDistribution[2], x]").unwrap(),
      "Piecewise[{{-(x/(E^(x^2/8)*Sqrt[2*Pi])) + Erf[x/(2*Sqrt[2])], x > 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[MaxwellDistribution[s], x]").unwrap(),
      "Piecewise[{{-((Sqrt[2/Pi]*x)/(E^(x^2/(2*s^2))*s)) + Erf[x/(Sqrt[2]*s)], x > 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[MaxwellDistribution[1], 2]").unwrap(),
      "(-2*Sqrt[2/Pi])/E^2 + Erf[Sqrt[2]]"
    );
    assert_eq!(
      interpret("Round[10^10 CDF[MaxwellDistribution[1.], 2.]]").unwrap(),
      "7385358701"
    );
    assert_eq!(interpret("CDF[MaxwellDistribution[1], -1]").unwrap(), "0");
  }

  #[test]
  fn moments() {
    assert_eq!(
      interpret("Mean[MaxwellDistribution[s]]").unwrap(),
      "2*Sqrt[2/Pi]*s"
    );
    assert_eq!(
      interpret("Mean[MaxwellDistribution[2]]").unwrap(),
      "4*Sqrt[2/Pi]"
    );
    // The Pi-sum factor prints first for symbolic s
    assert_eq!(
      interpret("Variance[MaxwellDistribution[s]]").unwrap(),
      "((-8 + 3*Pi)*s^2)/Pi"
    );
    assert_eq!(
      interpret("Variance[MaxwellDistribution[2]]").unwrap(),
      "(4*(-8 + 3*Pi))/Pi"
    );
  }
}

mod wigner_semicircle_distribution {
  use super::*;

  #[test]
  fn marchenko_pastur_pdf() {
    assert_eq!(
      interpret("PDF[MarchenkoPasturDistribution[1/4], x]").unwrap(),
      "Piecewise[{{(2*Sqrt[1 - (-5/4 + x)^2])/(Pi*x), 1/4 <= x <= 9/4}}, 0]"
    );
    // A scale is applied as PDF[…[l], x/s^2]/s^2, left in that shape.
    assert_eq!(
      interpret("PDF[MarchenkoPasturDistribution[1/9, 3], x]").unwrap(),
      "Piecewise[{{(81*Sqrt[4/9 - (-10/9 + x/9)^2])/(2*Pi*x), \
       4/9 <= x/9 <= 16/9}}, 0]/9"
    );
    assert_eq!(
      interpret("PDF[MarchenkoPasturDistribution[1/4, 2], 3]").unwrap(),
      "1/(Sqrt[3]*Pi)"
    );
    // Outside the support
    assert_eq!(
      interpret("PDF[MarchenkoPasturDistribution[1/4, 2], 100]").unwrap(),
      "0"
    );
    // Numeric point inside the support, scale defaults to 1
    assert_eq!(
      interpret(
        "Abs[PDF[MarchenkoPasturDistribution[1/10, 1], 1.] - 0.99392] < 0.001"
      )
      .unwrap(),
      "True"
    );
    // Ratios above 1 (atom at 0) stay unevaluated
    assert_eq!(
      interpret("PDF[MarchenkoPasturDistribution[2, 1], x]").unwrap(),
      "PDF[MarchenkoPasturDistribution[2, 1], x]"
    );
  }

  // The scale defaults to 1 and is written out; mean s^2, variance l s^4.
  #[test]
  fn marchenko_pastur_moments() {
    assert_eq!(
      interpret(
        "{MarchenkoPasturDistribution[l], Mean[MarchenkoPasturDistribution[l]], \
          Variance[MarchenkoPasturDistribution[l, s]], \
          StandardDeviation[MarchenkoPasturDistribution[1/4, 2]]}"
      )
      .unwrap(),
      "{MarchenkoPasturDistribution[l, 1], 1, l*s^4, 2}"
    );
  }

  #[test]
  fn pdf_forms() {
    assert_eq!(
      interpret("PDF[WignerSemicircleDistribution[1], x]").unwrap(),
      "Piecewise[{{(2*Sqrt[1 - x^2])/Pi, -1 < x < 1}}, 0]"
    );
    // The 2/(Pi r) coefficient merges for r = 2
    assert_eq!(
      interpret("PDF[WignerSemicircleDistribution[2], x]").unwrap(),
      "Piecewise[{{Sqrt[1 - x^2/4]/Pi, -2 < x < 2}}, 0]"
    );
    assert_eq!(
      interpret("PDF[WignerSemicircleDistribution[a, r], x]").unwrap(),
      "Piecewise[{{(2*Sqrt[1 - (-a + x)^2/r^2])/(Pi*r), a - r < x < a + r}}, 0]"
    );
    assert_eq!(
      interpret("PDF[WignerSemicircleDistribution[2], 1]").unwrap(),
      "Sqrt[3]/(2*Pi)"
    );
    assert_eq!(
      interpret("PDF[WignerSemicircleDistribution[1], 3]").unwrap(),
      "0"
    );
  }

  #[test]
  fn cdf_forms() {
    assert_eq!(
      interpret("CDF[WignerSemicircleDistribution[1], x]").unwrap(),
      "Piecewise[{{1/2 + (x*Sqrt[1 - x^2])/Pi + ArcSin[x]/Pi, -1 < x < 1}, {1, x >= 1}}, 0]"
    );
    // Sqrt factor order flips when the shifted variable leads with a
    // number
    assert_eq!(
      interpret("CDF[WignerSemicircleDistribution[3, 2], x]").unwrap(),
      "Piecewise[{{1/2 + (Sqrt[1 - (-3 + x)^2/4]*(-3 + x))/(2*Pi) + ArcSin[(-3 + x)/2]/Pi, 1 < x < 5}, {1, x >= 5}}, 0]"
    );
    assert_eq!(
      interpret("CDF[WignerSemicircleDistribution[a, r], x]").unwrap(),
      "Piecewise[{{1/2 + ((-a + x)*Sqrt[1 - (-a + x)^2/r^2])/(Pi*r) + ArcSin[(-a + x)/r]/Pi, a - r < x < a + r}, {1, x >= a + r}}, 0]"
    );
    assert_eq!(
      interpret("CDF[WignerSemicircleDistribution[1], 1/2]").unwrap(),
      "2/3 + Sqrt[3]/(4*Pi)"
    );
    assert_eq!(
      interpret("CDF[WignerSemicircleDistribution[1], -2]").unwrap(),
      "0"
    );
  }

  #[test]
  fn moments() {
    assert_eq!(
      interpret("Mean[WignerSemicircleDistribution[r]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Mean[WignerSemicircleDistribution[a, r]]").unwrap(),
      "a"
    );
    assert_eq!(
      interpret("Variance[WignerSemicircleDistribution[r]]").unwrap(),
      "r^2/4"
    );
    assert_eq!(
      interpret("Variance[WignerSemicircleDistribution[a, r]]").unwrap(),
      "r^2/4"
    );
  }
}

mod sech_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    assert_eq!(
      interpret("PDF[SechDistribution[], x]").unwrap(),
      "Sech[(Pi*x)/2]/2"
    );
    assert_eq!(
      interpret("PDF[SechDistribution[0, 1], x]").unwrap(),
      "Sech[(Pi*x)/2]/2"
    );
    assert_eq!(
      interpret("PDF[SechDistribution[m, s], x]").unwrap(),
      "Sech[(Pi*(-m + x))/(2*s)]/(2*s)"
    );
    assert_eq!(
      interpret("PDF[SechDistribution[1, 2], x]").unwrap(),
      "Sech[(Pi*(-1 + x))/4]/4"
    );
    // Points: Sech[0] collapses, others stay closed-form
    assert_eq!(interpret("PDF[SechDistribution[0, 1], 0]").unwrap(), "1/2");
    assert_eq!(
      interpret("PDF[SechDistribution[0, 1], 1]").unwrap(),
      "Sech[Pi/2]/2"
    );
  }

  #[test]
  fn cdf_forms() {
    assert_eq!(
      interpret("CDF[SechDistribution[m, s], x]").unwrap(),
      "(2*ArcTan[E^((Pi*(-m + x))/(2*s))])/Pi"
    );
    assert_eq!(
      interpret("CDF[SechDistribution[0, 1], x]").unwrap(),
      "(2*ArcTan[E^((Pi*x)/2)])/Pi"
    );
    // ArcTan[1] collapses to Pi/4 at the median
    assert_eq!(interpret("CDF[SechDistribution[0, 1], 0]").unwrap(), "1/2");
    assert_eq!(
      interpret("CDF[SechDistribution[1, 2], 3]").unwrap(),
      "(2*ArcTan[E^(Pi/2)])/Pi"
    );
  }

  #[test]
  fn moments() {
    assert_eq!(interpret("Mean[SechDistribution[m, s]]").unwrap(), "m");
    assert_eq!(
      interpret("Variance[SechDistribution[m, s]]").unwrap(),
      "s^2"
    );
    assert_eq!(interpret("Variance[SechDistribution[0, 2]]").unwrap(), "4");
  }
}

mod moyal_distribution {
  use super::*;

  #[test]
  fn pdf_sign_folding() {
    // Symbolic and zero locations use the reciprocal exponent form
    assert_eq!(
      interpret("PDF[MoyalDistribution[m, s], x]").unwrap(),
      "E^(-1/2*1/E^((-m + x)/s) - (-m + x)/(2*s))/(Sqrt[2*Pi]*s)"
    );
    assert_eq!(
      interpret("PDF[MoyalDistribution[0, 1], x]").unwrap(),
      "E^(-1/2*1/E^x - x/2)/Sqrt[2*Pi]"
    );
    assert_eq!(
      interpret("PDF[MoyalDistribution[], x]").unwrap(),
      "E^(-1/2*1/E^x - x/2)/Sqrt[2*Pi]"
    );
    // Numeric nonzero locations fold the sign into (m - x)/s
    assert_eq!(
      interpret("PDF[MoyalDistribution[1, 2], x]").unwrap(),
      "E^(-1/2*E^((1 - x)/2) + (1 - x)/4)/(2*Sqrt[2*Pi])"
    );
    assert_eq!(
      interpret("PDF[MoyalDistribution[-1, 2], x]").unwrap(),
      "E^(-1/2*E^((-1 - x)/2) + (-1 - x)/4)/(2*Sqrt[2*Pi])"
    );
    // The mode collapses to 1/Sqrt[2 E Pi]
    assert_eq!(
      interpret("PDF[MoyalDistribution[0, 1], 0]").unwrap(),
      "1/Sqrt[2*E*Pi]"
    );
  }

  #[test]
  fn cdf_forms() {
    assert_eq!(
      interpret("CDF[MoyalDistribution[m, s], x]").unwrap(),
      "Erfc[1/(Sqrt[2]*E^((-m + x)/(2*s)))]"
    );
    assert_eq!(
      interpret("CDF[MoyalDistribution[0, 1], x]").unwrap(),
      "Erfc[1/(Sqrt[2]*E^(x/2))]"
    );
    assert_eq!(
      interpret("CDF[MoyalDistribution[0, 1], 0]").unwrap(),
      "Erfc[1/Sqrt[2]]"
    );
  }

  #[test]
  fn moments() {
    // s prints before the EulerGamma sum
    assert_eq!(
      interpret("Mean[MoyalDistribution[m, s]]").unwrap(),
      "m + s*(EulerGamma + Log[2])"
    );
    assert_eq!(
      interpret("Mean[MoyalDistribution[2, 3]]").unwrap(),
      "2 + 3*(EulerGamma + Log[2])"
    );
    assert_eq!(
      interpret("Mean[MoyalDistribution[]]").unwrap(),
      "EulerGamma + Log[2]"
    );
    assert_eq!(
      interpret("Variance[MoyalDistribution[m, s]]").unwrap(),
      "(Pi^2*s^2)/2"
    );
    assert_eq!(
      interpret("Variance[MoyalDistribution[2, 3]]").unwrap(),
      "(9*Pi^2)/2"
    );
  }
}

mod borel_tanner_distribution {
  use super::*;

  #[test]
  fn pdf_prime_power_merging() {
    assert_eq!(
      interpret("PDF[BorelTannerDistribution[a, n], x]").unwrap(),
      "Piecewise[{{(a^(-n + x)*n*x^(-1 - n + x))/(E^(a*x)*(-n + x)!), x >= n}}, 0]"
    );
    assert_eq!(
      interpret("PDF[BorelTannerDistribution[a, 2], x]").unwrap(),
      "Piecewise[{{(2*a^(-2 + x)*x^(-3 + x))/(E^(a*x)*(-2 + x)!), x >= 2}}, 0]"
    );
    // n = 2 merges into the q = 2 base: 2*2^(2-x) -> 2^(3-x)
    assert_eq!(
      interpret("PDF[BorelTannerDistribution[1/2, 2], x]").unwrap(),
      "Piecewise[{{(2^(3 - x)*x^(-3 + x))/(E^(x/2)*(-2 + x)!), x >= 2}}, 0]"
    );
    // ...but stays separate when no base matches
    assert_eq!(
      interpret("PDF[BorelTannerDistribution[1/3, 2], x]").unwrap(),
      "Piecewise[{{(2*3^(2 - x)*x^(-3 + x))/(E^(x/3)*(-2 + x)!), x >= 2}}, 0]"
    );
    assert_eq!(
      interpret("PDF[BorelTannerDistribution[1/2, 3], x]").unwrap(),
      "Piecewise[{{(3*2^(3 - x)*x^(-4 + x))/(E^(x/2)*(-3 + x)!), x >= 3}}, 0]"
    );
    // Rational a splits into p- and q-power factors, n merging into p
    assert_eq!(
      interpret("PDF[BorelTannerDistribution[2/3, 2], x]").unwrap(),
      "Piecewise[{{(2^(-1 + x)*3^(2 - x)*x^(-3 + x))/(E^((2*x)/3)*(-2 + x)!), x >= 2}}, 0]"
    );
  }

  #[test]
  fn pdf_points() {
    assert_eq!(
      interpret("PDF[BorelTannerDistribution[1/2, 2], 5]").unwrap(),
      "25/(24*E^(5/2))"
    );
    // Below the support and non-integers vanish
    assert_eq!(
      interpret("PDF[BorelTannerDistribution[1/2, 2], 1]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("PDF[BorelTannerDistribution[1/2, 2], 7/2]").unwrap(),
      "0"
    );
  }

  #[test]
  fn moments_and_unevaluated_cdf() {
    assert_eq!(
      interpret("Mean[BorelTannerDistribution[a, n]]").unwrap(),
      "n/(1 - a)"
    );
    assert_eq!(
      interpret("Mean[BorelTannerDistribution[1/2, 2]]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("Variance[BorelTannerDistribution[a, n]]").unwrap(),
      "(a*n)/(1 - a)^3"
    );
    assert_eq!(
      interpret("Variance[BorelTannerDistribution[a, 2]]").unwrap(),
      "(2*a)/(1 - a)^3"
    );
    assert_eq!(
      interpret("Variance[BorelTannerDistribution[1/2, 2]]").unwrap(),
      "8"
    );
    // wolframscript leaves the CDF symbolic too
    assert_eq!(
      interpret("CDF[BorelTannerDistribution[1/2, 2], x]").unwrap(),
      "CDF[BorelTannerDistribution[1/2, 2], x]"
    );
  }
}

mod meixner_distribution {
  use super::*;

  // Meixner distribution: elementary Mean/Variance and a complex-Gamma PDF.
  // Numeric PDF is tested via Round[Chop[N[...]]] to drop the residual zero
  // imaginary part and sidestep last-digit complex-Gamma float noise.
  #[test]
  fn mean_and_variance() {
    assert_eq!(
      interpret("Mean[MeixnerDistribution[a, b, m, d]]").unwrap(),
      "m + a*d*Tan[b/2]"
    );
    assert_eq!(
      interpret("Variance[MeixnerDistribution[a, b, m, d]]").unwrap(),
      "(a^2*d*Sec[b/2]^2)/2"
    );
    // Numeric mean: Tan[Pi/4] = 1 so mean = 0 + 2*3*1 = 6.
    assert_eq!(
      interpret("Mean[MeixnerDistribution[2, Pi/2, 0, 3]]").unwrap(),
      "6"
    );
  }

  #[test]
  fn pdf_numeric_points() {
    assert_eq!(
      interpret(
        "Round[Chop[N[PDF[MeixnerDistribution[1, 0, 0, 1], 2]]], 10^-8]"
      )
      .unwrap(),
      "1493959/100000000"
    );
    assert_eq!(
      interpret(
        "Round[Chop[N[PDF[MeixnerDistribution[2, 1, 0, 1], 3]]], 10^-8]"
      )
      .unwrap(),
      "930271/10000000"
    );
    assert_eq!(
      interpret(
        "Round[Chop[N[PDF[MeixnerDistribution[1, 1/2, 1, 2], 0]]], 10^-8]"
      )
      .unwrap(),
      "6171561/50000000"
    );
  }

  #[test]
  fn cdf_has_no_closed_form() {
    assert_eq!(
      interpret("CDF[MeixnerDistribution[a, b, m, d], x]").unwrap(),
      "CDF[MeixnerDistribution[a, b, m, d], x]"
    );
  }
}

mod suzuki_distribution {
  use super::*;

  // Suzuki (Rayleigh-lognormal compound) distribution. It has no closed-form
  // PDF/CDF; Mean and Variance are exact. The fully-symbolic Variance differs
  // from wolframscript only in Plus term order, so it is tested at concrete
  // parameters where the forms agree.
  #[test]
  fn mean() {
    assert_eq!(
      interpret("Mean[SuzukiDistribution[m, n]]").unwrap(),
      "E^(m + n^2/2)*Sqrt[Pi/2]"
    );
    assert_eq!(
      interpret("Mean[SuzukiDistribution[0, 1]]").unwrap(),
      "Sqrt[(E*Pi)/2]"
    );
  }

  #[test]
  fn variance() {
    assert_eq!(
      interpret("Variance[SuzukiDistribution[0, 1]]").unwrap(),
      "E*(2*E - Pi/2)"
    );
  }

  #[test]
  fn numeric_moments() {
    assert_eq!(
      interpret("Mean[SuzukiDistribution[0., 1.]]").unwrap(),
      "2.0663656770612464"
    );
    assert_eq!(
      interpret("Variance[SuzukiDistribution[0., 1.]]").unwrap(),
      "10.508245086524516"
    );
  }

  #[test]
  fn pdf_and_cdf_have_no_closed_form() {
    assert_eq!(
      interpret("PDF[SuzukiDistribution[m, n], x]").unwrap(),
      "PDF[SuzukiDistribution[m, n], x]"
    );
    assert_eq!(
      interpret("CDF[SuzukiDistribution[m, n], x]").unwrap(),
      "CDF[SuzukiDistribution[m, n], x]"
    );
  }
}

mod poisson_consul_distribution {
  use super::*;

  // The generalized (Consul) Poisson distribution. PMF, Mean, and Variance
  // are exact; the symbolic PDF factor order and StandardDeviation sqrt
  // factoring differ from wolframscript only in form (value-correct).
  #[test]
  fn pdf_numeric_points() {
    assert_eq!(
      interpret("PDF[PoissonConsulDistribution[2, 1/3], 0]").unwrap(),
      "E^(-2)"
    );
    assert_eq!(
      interpret("PDF[PoissonConsulDistribution[2, 1/3], 1]").unwrap(),
      "2/E^(7/3)"
    );
    assert_eq!(
      interpret("PDF[PoissonConsulDistribution[2, 1/3], 2]").unwrap(),
      "8/(3*E^(8/3))"
    );
    assert_eq!(
      interpret("PDF[PoissonConsulDistribution[2, 1/3], 3]").unwrap(),
      "3/E^3"
    );
    // Support is the non-negative integers.
    assert_eq!(
      interpret("PDF[PoissonConsulDistribution[2, 1/3], -1]").unwrap(),
      "0"
    );
  }

  #[test]
  fn mean_and_variance() {
    assert_eq!(
      interpret("Mean[PoissonConsulDistribution[m, lam]]").unwrap(),
      "m/(1 - lam)"
    );
    assert_eq!(
      interpret("Variance[PoissonConsulDistribution[m, lam]]").unwrap(),
      "m/(1 - lam)^3"
    );
  }

  #[test]
  fn cdf_has_no_closed_form() {
    // wolframscript leaves the symbolic CDF unevaluated as well.
    assert_eq!(
      interpret("CDF[PoissonConsulDistribution[m, lam], k]").unwrap(),
      "CDF[PoissonConsulDistribution[m, lam], k]"
    );
  }
}

mod benktander_gibrat_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    // Symbolic keeps x^(-2 - a) in the numerator with the f1*f2 order
    assert_eq!(
      interpret("PDF[BenktanderGibratDistribution[a, b], x]").unwrap(),
      "Piecewise[{{(x^(-2 - a)*((-2*b)/a + (1 + a + 2*b*Log[x])*(1 + (2*b*Log[x])/a)))/E^(b*Log[x]^2), x >= 1}}, 0]"
    );
    // Numeric parameters hoist the x power and swap the factor order
    assert_eq!(
      interpret("PDF[BenktanderGibratDistribution[1, 1/2], x]").unwrap(),
      "Piecewise[{{(-1 + (1 + Log[x])*(2 + Log[x]))/(E^(Log[x]^2/2)*x^3), x >= 1}}, 0]"
    );
    assert_eq!(
      interpret("PDF[BenktanderGibratDistribution[2, 1/2], x]").unwrap(),
      "Piecewise[{{(-1/2 + (1 + Log[x]/2)*(3 + Log[x]))/(E^(Log[x]^2/2)*x^4), x >= 1}}, 0]"
    );
    assert_eq!(
      interpret("PDF[BenktanderGibratDistribution[1, 1/2], 2]").unwrap(),
      "(-1 + (1 + Log[2])*(2 + Log[2]))/(8*E^(Log[2]^2/2))"
    );
    assert_eq!(
      interpret("PDF[BenktanderGibratDistribution[1, 1/2], 1/2]").unwrap(),
      "0"
    );
  }

  #[test]
  fn cdf_forms() {
    assert_eq!(
      interpret("CDF[BenktanderGibratDistribution[a, b], x]").unwrap(),
      "Piecewise[{{1 - (x^(-1 - a)*(1 + (2*b*Log[x])/a))/E^(b*Log[x]^2), x >= 1}}, 0]"
    );
    assert_eq!(
      interpret("CDF[BenktanderGibratDistribution[1, 1/2], x]").unwrap(),
      "Piecewise[{{1 - (1 + Log[x])/(E^(Log[x]^2/2)*x^2), x >= 1}}, 0]"
    );
    assert_eq!(
      interpret("CDF[BenktanderGibratDistribution[1, 1/2], 2]").unwrap(),
      "1 - (1 + Log[2])/(4*E^(Log[2]^2/2))"
    );
  }

  #[test]
  fn moments_and_validation() {
    assert_eq!(
      interpret("Mean[BenktanderGibratDistribution[a, b]]").unwrap(),
      "1 + a^(-1)"
    );
    assert_eq!(
      interpret("Mean[BenktanderGibratDistribution[1, 1/2]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Variance[BenktanderGibratDistribution[a, b]]").unwrap(),
      "(-1 + (a*E^((-1 + a)^2/(4*b))*Sqrt[Pi]*Erfc[(-1 + a)/(2*Sqrt[b])])/Sqrt[b])/a^2"
    );
    // Numeric b merges Sqrt[Pi/b]
    assert_eq!(
      interpret("Variance[BenktanderGibratDistribution[1, 1/2]]").unwrap(),
      "-1 + Sqrt[2*Pi]"
    );
    assert_eq!(
      interpret("Variance[BenktanderGibratDistribution[2, 1/2]]").unwrap(),
      "(-1 + 2*Sqrt[2*E*Pi]*Erfc[1/Sqrt[2]])/4"
    );
    // b > a (a + 1)/2 emits BenktanderGibratDistribution::lsseq
    assert_eq!(
      interpret("PDF[BenktanderGibratDistribution[1, 2], x]").unwrap(),
      "PDF[BenktanderGibratDistribution[1, 2], x]"
    );
  }

  // Invalid parameters must leave Mean/Variance unevaluated (after the
  // ::lsseq message), like PDF — not surface as an evaluation error.
  #[test]
  fn mean_variance_invalid_params_unevaluated() {
    assert_eq!(
      interpret("Mean[BenktanderGibratDistribution[1, 2]]").unwrap(),
      "Mean[BenktanderGibratDistribution[1, 2]]"
    );
    assert_eq!(
      interpret("Variance[BenktanderGibratDistribution[1, 2]]").unwrap(),
      "Variance[BenktanderGibratDistribution[1, 2]]"
    );
  }
}

mod gumbel_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    assert_eq!(
      interpret("PDF[GumbelDistribution[a, b], x]").unwrap(),
      "E^(-E^((-a + x)/b) + (-a + x)/b)/b"
    );
    assert_eq!(
      interpret("PDF[GumbelDistribution[0, 1], x]").unwrap(),
      "E^(-E^x + x)"
    );
    assert_eq!(
      interpret("PDF[GumbelDistribution[], x]").unwrap(),
      "E^(-E^x + x)"
    );
    assert_eq!(
      interpret("PDF[GumbelDistribution[2, 3], x]").unwrap(),
      "E^(-E^((-2 + x)/3) + (-2 + x)/3)/3"
    );
    assert_eq!(
      interpret("PDF[GumbelDistribution[0, 1], 1]").unwrap(),
      "E^(1 - E)"
    );
  }

  #[test]
  fn cdf_forms() {
    assert_eq!(
      interpret("CDF[GumbelDistribution[a, b], x]").unwrap(),
      "1 - E^(-E^((-a + x)/b))"
    );
    assert_eq!(
      interpret("CDF[GumbelDistribution[0, 1], x]").unwrap(),
      "1 - E^(-E^x)"
    );
    assert_eq!(
      interpret("CDF[GumbelDistribution[2, 3], x]").unwrap(),
      "1 - E^(-E^((-2 + x)/3))"
    );
    assert_eq!(
      interpret("CDF[GumbelDistribution[0, 1], 0]").unwrap(),
      "1 - E^(-1)"
    );
  }

  #[test]
  fn moments() {
    assert_eq!(
      interpret("Mean[GumbelDistribution[a, b]]").unwrap(),
      "a - b*EulerGamma"
    );
    assert_eq!(
      interpret("Mean[GumbelDistribution[2, 3]]").unwrap(),
      "2 - 3*EulerGamma"
    );
    assert_eq!(
      interpret("Variance[GumbelDistribution[a, b]]").unwrap(),
      "(b^2*Pi^2)/6"
    );
    assert_eq!(
      interpret("Variance[GumbelDistribution[2, 3]]").unwrap(),
      "(3*Pi^2)/2"
    );
  }
}

mod skew_normal_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    assert_eq!(
      interpret("PDF[SkewNormalDistribution[m, s, a], x]").unwrap(),
      "Erfc[-((a*(-m + x))/(Sqrt[2]*s))]/\
       (E^((-m + x)^2/(2*s^2))*Sqrt[2*Pi]*s)"
    );
    assert_eq!(
      interpret("PDF[SkewNormalDistribution[0, 1, 1], x]").unwrap(),
      "Erfc[-(x/Sqrt[2])]/(E^(x^2/2)*Sqrt[2*Pi])"
    );
    assert_eq!(
      interpret("PDF[SkewNormalDistribution[0, 1, 2], x]").unwrap(),
      "Erfc[-(Sqrt[2]*x)]/(E^(x^2/2)*Sqrt[2*Pi])"
    );
    // a = 0 reduces to the Normal PDF because Erfc[0] = 1.
    assert_eq!(
      interpret("PDF[SkewNormalDistribution[0, 1, 0], x]").unwrap(),
      "1/(E^(x^2/2)*Sqrt[2*Pi])"
    );
    assert_eq!(
      interpret("PDF[SkewNormalDistribution[0, 1, 1], 0]").unwrap(),
      "1/Sqrt[2*Pi]"
    );
  }

  #[test]
  fn moments() {
    assert_eq!(
      interpret("Mean[SkewNormalDistribution[m, s, a]]").unwrap(),
      "m + (a*Sqrt[2/Pi]*s)/Sqrt[1 + a^2]"
    );
    assert_eq!(
      interpret("Variance[SkewNormalDistribution[m, s, a]]").unwrap(),
      "(1 - (2*a^2)/((1 + a^2)*Pi))*s^2"
    );
    assert_eq!(
      interpret("StandardDeviation[SkewNormalDistribution[m, s, a]]").unwrap(),
      "Sqrt[1 - (2*a^2)/((1 + a^2)*Pi)]*s"
    );
    // a = 0 reduces to Normal[m, s]: mean m, variance s^2.
    assert_eq!(
      interpret("Mean[SkewNormalDistribution[0, 2, 0]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Variance[SkewNormalDistribution[0, 1, 0]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("StandardDeviation[SkewNormalDistribution[0, 1, 1]]").unwrap(),
      "Sqrt[1 - Pi^(-1)]"
    );
  }

  #[test]
  fn numeric_values() {
    // CDF via Owen's T: exact rational after rounding to 1e-6.
    assert_eq!(
      interpret("Round[N[CDF[SkewNormalDistribution[1, 2, 3], 3/2]], 10^-6]")
        .unwrap(),
      "114603/500000"
    );
    assert_eq!(
      interpret("Round[N[PDF[SkewNormalDistribution[0, 1, 2], 1/2]], 10^-6]")
        .unwrap(),
      "592417/1000000"
    );
  }
}

mod zipf_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    assert_eq!(
      interpret("PDF[ZipfDistribution[r], x]").unwrap(),
      "Piecewise[{{x^(-1 - r)/Zeta[1 + r], x >= 1}}, 0]"
    );
    // Zeta[2] collapses with the rational hoisted
    assert_eq!(
      interpret("PDF[ZipfDistribution[1], x]").unwrap(),
      "Piecewise[{{6/(Pi^2*x^2), x >= 1}}, 0]"
    );
    assert_eq!(
      interpret("PDF[ZipfDistribution[1], 3]").unwrap(),
      "2/(3*Pi^2)"
    );
    // Non-integer points vanish
    assert_eq!(interpret("PDF[ZipfDistribution[1], 1/2]").unwrap(), "0");
    assert_eq!(interpret("PDF[ZipfDistribution[1], 5/2]").unwrap(), "0");
    // The bounded form normalizes by HarmonicNumber
    assert_eq!(
      interpret("PDF[ZipfDistribution[n, r], x]").unwrap(),
      "Piecewise[{{x^(-1 - r)/HarmonicNumber[n, 1 + r], 1 <= x <= n}}, 0]"
    );
    assert_eq!(
      interpret("PDF[ZipfDistribution[5, 1], x]").unwrap(),
      "Piecewise[{{3600/(5269*x^2), 1 <= x <= 5}}, 0]"
    );
  }

  #[test]
  fn cdf_forms() {
    // One-parameter form: HarmonicNumber[Floor[k], 1 + r]/Zeta[1 + r] on k >= 1.
    assert_eq!(
      interpret("CDF[ZipfDistribution[s], k]").unwrap(),
      "Piecewise[{{HarmonicNumber[Floor[k], 1 + s]/Zeta[1 + s], k >= 1}}, 0]"
    );
    assert_eq!(
      interpret("CDF[ZipfDistribution[2], 3]").unwrap(),
      "251/(216*Zeta[3])"
    );
    assert_eq!(
      interpret("CDF[ZipfDistribution[2], 1]").unwrap(),
      "Zeta[3]^(-1)"
    );
    // Below the support (k < 1) the CDF is 0.
    assert_eq!(interpret("CDF[ZipfDistribution[2], 0]").unwrap(), "0");

    // Two-parameter (bounded) form normalizes by HarmonicNumber[n, 1 + r] and
    // saturates to 1 for k > n.
    assert_eq!(
      interpret("CDF[ZipfDistribution[n, r], k]").unwrap(),
      "Piecewise[{{HarmonicNumber[Floor[k], 1 + r]/HarmonicNumber[n, 1 + r], \
       1 <= k <= n}, {1, k > n}}, 0]"
    );
    assert_eq!(
      interpret("CDF[ZipfDistribution[5, 1], 3]").unwrap(),
      "4900/5269"
    );
    assert_eq!(
      interpret("CDF[ZipfDistribution[3, 2], 2]").unwrap(),
      "243/251"
    );
    // At and beyond the top of the support the CDF is 1.
    assert_eq!(interpret("CDF[ZipfDistribution[3, 2], 3]").unwrap(), "1");
  }

  #[test]
  fn moments_with_existence_thresholds() {
    // Mean needs r > 1, variance r > 2
    assert_eq!(
      interpret("Mean[ZipfDistribution[r]]").unwrap(),
      "Piecewise[{{Zeta[r]/Zeta[1 + r], r > 1}}, Infinity]"
    );
    assert_eq!(
      interpret("Mean[ZipfDistribution[2]]").unwrap(),
      "Pi^2/(6*Zeta[3])"
    );
    assert_eq!(interpret("Mean[ZipfDistribution[1]]").unwrap(), "Infinity");
    assert_eq!(
      interpret("Variance[ZipfDistribution[r]]").unwrap(),
      "Piecewise[{{-(Zeta[r]^2/Zeta[1 + r]^2) + Zeta[-1 + r]/Zeta[1 + r], r > 2}}, Infinity]"
    );
    assert_eq!(
      interpret("Variance[ZipfDistribution[2]]").unwrap(),
      "Infinity"
    );
    // Bounded form gives exact rationals
    assert_eq!(
      interpret("Mean[ZipfDistribution[5, 1]]").unwrap(),
      "8220/5269"
    );
    assert_eq!(
      interpret("Variance[ZipfDistribution[5, 1]]").unwrap(),
      "27273600/27762361"
    );
  }
}

// BenfordDistribution[b] follows Benford's law in base b: the leading digit d
// has probability Log[1 + 1/d]/Log[b] for d = 1 … b-1. Verified against
// wolframscript.
mod benford_distribution {
  use super::*;

  #[test]
  fn pdf_at_digits() {
    assert_eq!(
      interpret("PDF[BenfordDistribution[10], 1]").unwrap(),
      "Log[2]/Log[10]"
    );
    assert_eq!(
      interpret("PDF[BenfordDistribution[10], 3]").unwrap(),
      "Log[4/3]/Log[10]"
    );
    assert_eq!(
      interpret("PDF[BenfordDistribution[10], 9]").unwrap(),
      "Log[10/9]/Log[10]"
    );
    // Base 16.
    assert_eq!(
      interpret("PDF[BenfordDistribution[16], 15]").unwrap(),
      "Log[16/15]/Log[16]"
    );
  }

  #[test]
  fn pdf_outside_support_is_zero() {
    assert_eq!(interpret("PDF[BenfordDistribution[10], 0]").unwrap(), "0");
    assert_eq!(interpret("PDF[BenfordDistribution[10], 10]").unwrap(), "0");
    // A non-integer point is not in the discrete support.
    assert_eq!(interpret("PDF[BenfordDistribution[10], 2.5]").unwrap(), "0");
  }

  #[test]
  fn cdf_telescopes() {
    assert_eq!(
      interpret("CDF[BenfordDistribution[10], 1]").unwrap(),
      "Log[2]/Log[10]"
    );
    assert_eq!(
      interpret("CDF[BenfordDistribution[10], 3]").unwrap(),
      "Log[4]/Log[10]"
    );
    // Floors to the containing digit.
    assert_eq!(
      interpret("CDF[BenfordDistribution[10], 3.5]").unwrap(),
      "Log[4]/Log[10]"
    );
    // Below the support the CDF is 0; at or past the top digit it is 1.
    assert_eq!(interpret("CDF[BenfordDistribution[10], 0.5]").unwrap(), "0");
    assert_eq!(interpret("CDF[BenfordDistribution[10], 9]").unwrap(), "1");
    assert_eq!(interpret("CDF[BenfordDistribution[10], 12]").unwrap(), "1");
  }

  #[test]
  fn mean_closed_form() {
    // Mean = b - Log[b!]/Log[b]; 10! = 3628800, 16! = 20922789888000.
    assert_eq!(
      interpret("Mean[BenfordDistribution[10]]").unwrap(),
      "10 - Log[3628800]/Log[10]"
    );
    assert_eq!(
      interpret("Mean[BenfordDistribution[16]]").unwrap(),
      "16 - Log[20922789888000]/Log[16]"
    );
  }

  // Quantile is the smallest leading digit k with CDF(k) >= q; Median is the
  // 1/2 quantile. Support is the finite range 1..b-1.
  #[test]
  fn quantile_and_median() {
    assert_eq!(
      interpret("Quantile[BenfordDistribution[10], 1/2]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Quantile[BenfordDistribution[10], 1/4]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Quantile[BenfordDistribution[10], 99/100]").unwrap(),
      "9"
    );
    assert_eq!(interpret("Median[BenfordDistribution[10]]").unwrap(), "3");
    assert_eq!(
      interpret("Quantile[BenfordDistribution[16], 1/2]").unwrap(),
      "3"
    );
    // q = 0 gives the support minimum 1; q = 1 gives the top digit b - 1.
    assert_eq!(
      interpret("Quantile[BenfordDistribution[10], 0]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Quantile[BenfordDistribution[10], 1]").unwrap(),
      "9"
    );
  }

  #[test]
  fn distribution_object_stays_symbolic() {
    assert_eq!(
      interpret("BenfordDistribution[10]").unwrap(),
      "BenfordDistribution[10]"
    );
  }
}

// BenktanderWeibullDistribution[a, b] is a heavy-tailed distribution on x >= 1
// with parameters a > 0, 0 < b <= 1. Verified against wolframscript.
mod benktander_weibull_distribution {
  use super::*;

  #[test]
  fn pdf_symbolic() {
    assert_eq!(
      interpret("PDF[BenktanderWeibullDistribution[a, b], x]").unwrap(),
      "Piecewise[{{E^((a*(1 - x^b))/b)*x^(-2 + b)*(1 - b + a*x^b), x >= 1}}, 0]"
    );
  }

  #[test]
  fn cdf_symbolic() {
    assert_eq!(
      interpret("CDF[BenktanderWeibullDistribution[a, b], x]").unwrap(),
      "Piecewise[{{1 - E^((a*(1 - x^b))/b)*x^(-1 + b), x >= 1}}, 0]"
    );
  }

  #[test]
  fn pdf_cdf_at_points() {
    // Below the support the density and distribution are 0.
    assert_eq!(
      interpret("PDF[BenktanderWeibullDistribution[1, 1/2], 1/2]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("CDF[BenktanderWeibullDistribution[1, 1/2], 1/2]").unwrap(),
      "0"
    );
    // A point in the support (x^(1/2) is exact at x = 4).
    assert_eq!(
      interpret("PDF[BenktanderWeibullDistribution[1, 1/2], 4]").unwrap(),
      "5/(16*E^2)"
    );
    assert_eq!(
      interpret("CDF[BenktanderWeibullDistribution[1, 1/2], 4]").unwrap(),
      "1 - 1/(2*E^2)"
    );
  }

  #[test]
  fn mean_and_variance() {
    assert_eq!(
      interpret("Mean[BenktanderWeibullDistribution[a, b]]").unwrap(),
      "1 + a^(-1)"
    );
    assert_eq!(
      interpret("Mean[BenktanderWeibullDistribution[2, 1/2]]").unwrap(),
      "3/2"
    );
    assert_eq!(
      interpret("Variance[BenktanderWeibullDistribution[a, b]]").unwrap(),
      "(-1 + (2*a*E^(a/b)*ExpIntegralE[1 - b^(-1), a/b])/b)/a^2"
    );
  }

  #[test]
  fn parameter_validity() {
    // b must be <= 1.
    assert_eq!(
      interpret("DistributionParameterQ[BenktanderWeibullDistribution[1, 2]]")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret(
        "DistributionParameterQ[BenktanderWeibullDistribution[1, 1/2]]"
      )
      .unwrap(),
      "True"
    );
  }
}

// SinghMaddalaDistribution[q, a, b] is the Burr XII distribution on x > 0. Its
// moments exist only above a threshold (a q > 1 for the mean, a q > 2 for the
// variance). Verified against wolframscript.
mod singh_maddala_distribution {
  use super::*;

  #[test]
  fn pdf_symbolic() {
    assert_eq!(
      interpret("PDF[SinghMaddalaDistribution[q, a, b], x]").unwrap(),
      "Piecewise[{{(a*q*x^(-1 + a)*(1 + (x/b)^a)^(-1 - q))/b^a, x > 0}}, 0]"
    );
  }

  #[test]
  fn cdf_symbolic() {
    assert_eq!(
      interpret("CDF[SinghMaddalaDistribution[q, a, b], x]").unwrap(),
      "Piecewise[{{1 - (1 + (x/b)^a)^(-q), x > 0}}, 0]"
    );
  }

  #[test]
  fn mean_symbolic_with_threshold() {
    assert_eq!(
      interpret("Mean[SinghMaddalaDistribution[q, a, b]]").unwrap(),
      "Piecewise[{{(b*Gamma[1 + a^(-1)]*Gamma[-a^(-1) + q])/Gamma[q], a*q > 1}}, Indeterminate]"
    );
    // Below the threshold (a q = 1) the mean is Indeterminate.
    assert_eq!(
      interpret("Mean[SinghMaddalaDistribution[1, 1, 1]]").unwrap(),
      "Indeterminate"
    );
  }

  #[test]
  fn pdf_and_mean_at_points() {
    assert_eq!(
      interpret("PDF[SinghMaddalaDistribution[2, 3, 1], 2]").unwrap(),
      "8/243"
    );
    assert_eq!(
      interpret("PDF[SinghMaddalaDistribution[2, 3, 1], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Mean[SinghMaddalaDistribution[2, 3, 1]]").unwrap(),
      "Gamma[4/3]*Gamma[5/3]"
    );
  }

  #[test]
  fn variance_value() {
    // The symbolic variance form differs from wolframscript only by Times
    // ordering of two squared Gamma factors, so check the value.
    assert_eq!(
      interpret("Round[N[Variance[SinghMaddalaDistribution[3, 3, 1]]], 10^-6]")
        .unwrap(),
      "86137/1000000"
    );
  }

  #[test]
  fn parameter_validity_and_symbolic_object() {
    assert_eq!(
      interpret("SinghMaddalaDistribution[2, 3, 1]").unwrap(),
      "SinghMaddalaDistribution[2, 3, 1]"
    );
    assert_eq!(
      interpret("DistributionParameterQ[SinghMaddalaDistribution[2, 3, 1]]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("DistributionParameterQ[SinghMaddalaDistribution[2, 3, -1]]")
        .unwrap(),
      "False"
    );
  }
}

// ParetoDistribution's 3-argument form [k, a, m] is the Type II / Lomax
// (scale k, location m); the 4-argument form [k, a, g, m] adds a shape g.
// Verified against wolframscript.
mod pareto_generalized {
  use super::*;

  #[test]
  fn three_arg_lomax_forms() {
    assert_eq!(
      interpret("PDF[ParetoDistribution[k, a, m], x]").unwrap(),
      "Piecewise[{{(a*((k - m + x)/k)^(-1 - a))/k, x >= m}}, 0]"
    );
    assert_eq!(
      interpret("CDF[ParetoDistribution[k, a, m], x]").unwrap(),
      "Piecewise[{{1 - (1 + (-m + x)/k)^(-a), x >= m}}, 0]"
    );
    assert_eq!(
      interpret("Mean[ParetoDistribution[k, a, m]]").unwrap(),
      "Piecewise[{{k/(-1 + a) + m, a > 1}}, Indeterminate]"
    );
    assert_eq!(
      interpret("Variance[ParetoDistribution[k, a, m]]").unwrap(),
      "Piecewise[{{(a*k^2)/((-2 + a)*(-1 + a)^2), a > 2}}, Indeterminate]"
    );
    assert_eq!(
      interpret("Mean[ParetoDistribution[3, 5, 1]]").unwrap(),
      "7/4"
    );
    assert_eq!(
      interpret("PDF[ParetoDistribution[1, 2, 0], 1]").unwrap(),
      "1/4"
    );
  }

  #[test]
  fn four_arg_forms() {
    assert_eq!(
      interpret("PDF[ParetoDistribution[k, a, g, m], x]").unwrap(),
      "Piecewise[{{(a*(-m + x)^(-1 + g^(-1))*(1 + (k/(-m + x))^(-g^(-1)))^(-1 - a))/(g*k^g^(-1)), x >= m}}, 0]"
    );
    assert_eq!(
      interpret("CDF[ParetoDistribution[k, a, g, m], x]").unwrap(),
      "Piecewise[{{1 - (1 + ((-m + x)/k)^g^(-1))^(-a), x >= m}}, 0]"
    );
    assert_eq!(
      interpret("CDF[ParetoDistribution[1, 2, 3, 0], 4]").unwrap(),
      "1 - (1 + 2^(2/3))^(-2)"
    );
    // The 4-arg Mean/Variance forms are value-correct; check the values.
    assert_eq!(
      interpret("Round[N[Mean[ParetoDistribution[2, 5, 2, 1]]], 10^-6]")
        .unwrap(),
      "1333333/1000000"
    );
    assert_eq!(
      interpret("Round[N[Variance[ParetoDistribution[3, 7, 2, 1]]], 10^-6]")
        .unwrap(),
      "14/25"
    );
  }
}

mod distribution_moments {
  use super::*;

  // Moment[dist, n] is the raw moment E[x^n].
  #[test]
  fn raw_moments() {
    assert_eq!(
      interpret("Moment[NormalDistribution[0, 1], 4]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Moment[ExponentialDistribution[2], 3]").unwrap(),
      "3/4"
    );
    assert_eq!(
      interpret("Moment[UniformDistribution[{0, 1}], 3]").unwrap(),
      "1/4"
    );
    assert_eq!(
      interpret("Moment[PoissonDistribution[m], 3]").unwrap(),
      "m + 3*m^2 + m^3"
    );
  }

  // CentralMoment[dist, n] = E[(x - mean)^n].
  #[test]
  fn central_moments_numeric() {
    assert_eq!(
      interpret("CentralMoment[NormalDistribution[0, 1], 4]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("CentralMoment[ExponentialDistribution[2], 3]").unwrap(),
      "1/4"
    );
    assert_eq!(
      interpret("CentralMoment[ExponentialDistribution[1], 4]").unwrap(),
      "9"
    );
    assert_eq!(
      interpret("CentralMoment[UniformDistribution[{0, 1}], 4]").unwrap(),
      "1/80"
    );
    assert_eq!(
      interpret("CentralMoment[GammaDistribution[2, 3], 2]").unwrap(),
      "18"
    );
  }

  #[test]
  fn central_moments_symbolic_parameters() {
    assert_eq!(
      interpret("CentralMoment[PoissonDistribution[m], 2]").unwrap(),
      "m"
    );
    assert_eq!(
      interpret("CentralMoment[PoissonDistribution[m], 3]").unwrap(),
      "m"
    );
    assert_eq!(
      interpret("CentralMoment[NormalDistribution[mu, sigma], 4]").unwrap(),
      "3*sigma^4"
    );
    assert_eq!(
      interpret("CentralMoment[ExponentialDistribution[a], 3]").unwrap(),
      "2/a^3"
    );
  }

  // Regression: symbolic Normal raw moments of order >= 5 previously returned 0
  // (only orders 1..4 were templated). wolframscript factors out m for odd
  // orders and leaves even orders expanded.
  #[test]
  fn normal_high_order_raw_moments() {
    assert_eq!(
      interpret("Moment[NormalDistribution[m, s], 5]").unwrap(),
      "m*(m^4 + 10*m^2*s^2 + 15*s^4)"
    );
    assert_eq!(
      interpret("Moment[NormalDistribution[m, s], 6]").unwrap(),
      "m^6 + 15*m^4*s^2 + 45*m^2*s^4 + 15*s^6"
    );
    assert_eq!(
      interpret("Moment[NormalDistribution[m, s], 7]").unwrap(),
      "m*(m^6 + 21*m^4*s^2 + 105*m^2*s^4 + 105*s^6)"
    );
    assert_eq!(
      interpret("Moment[NormalDistribution[m, s], 8]").unwrap(),
      "m^8 + 28*m^6*s^2 + 210*m^4*s^4 + 420*m^2*s^6 + 105*s^8"
    );
  }

  // The central moments (mean-independent) of order >= 6 were consequently
  // wrong (0 for a zero mean); they are (n-1)!! s^n for even n.
  #[test]
  fn normal_high_order_central_moments() {
    assert_eq!(
      interpret("CentralMoment[NormalDistribution[m, s], 6]").unwrap(),
      "15*s^6"
    );
    assert_eq!(
      interpret("CentralMoment[NormalDistribution[0, s], 6]").unwrap(),
      "15*s^6"
    );
    assert_eq!(
      interpret("CentralMoment[NormalDistribution[m, s], 8]").unwrap(),
      "105*s^8"
    );
    // Odd central moments vanish.
    assert_eq!(
      interpret("CentralMoment[NormalDistribution[m, s], 5]").unwrap(),
      "0"
    );
  }

  // Skewness = m3 / m2^(3/2).
  #[test]
  fn skewness() {
    assert_eq!(
      interpret("Skewness[ExponentialDistribution[2]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Skewness[PoissonDistribution[m]]").unwrap(),
      "1/Sqrt[m]"
    );
    assert_eq!(
      interpret("Skewness[NormalDistribution[mu, sigma]]").unwrap(),
      "0"
    );
  }

  // Kurtosis = m4 / m2^2.
  #[test]
  fn kurtosis() {
    assert_eq!(
      interpret("Kurtosis[NormalDistribution[0, 1]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Kurtosis[NormalDistribution[mu, sigma]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Kurtosis[ExponentialDistribution[1]]").unwrap(),
      "9"
    );
    assert_eq!(
      interpret("Kurtosis[PoissonDistribution[m]]").unwrap(),
      "3 + m^(-1)"
    );
  }
}

mod distribution_cumulants {
  use super::*;

  // First cumulant is the mean, second is the variance.
  #[test]
  fn low_order() {
    assert_eq!(
      interpret("Cumulant[PoissonDistribution[m], 1]").unwrap(),
      "m"
    );
    assert_eq!(
      interpret("Cumulant[PoissonDistribution[m], 2]").unwrap(),
      "m"
    );
    assert_eq!(
      interpret("Cumulant[NormalDistribution[mu, sigma], 1]").unwrap(),
      "mu"
    );
    assert_eq!(
      interpret("Cumulant[NormalDistribution[mu, sigma], 2]").unwrap(),
      "sigma^2"
    );
    assert_eq!(
      interpret("Cumulant[UniformDistribution[{0, 1}], 2]").unwrap(),
      "1/12"
    );
  }

  // All Poisson cumulants equal the rate; Normal cumulants vanish past order 2.
  #[test]
  fn higher_order_symbolic() {
    assert_eq!(
      interpret("Cumulant[PoissonDistribution[m], 3]").unwrap(),
      "m"
    );
    assert_eq!(
      interpret("Cumulant[PoissonDistribution[m], 4]").unwrap(),
      "m"
    );
    assert_eq!(
      interpret("Cumulant[NormalDistribution[0, 1], 3]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Cumulant[NormalDistribution[mu, sigma], 4]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Cumulant[ExponentialDistribution[a], 2]").unwrap(),
      "a^(-2)"
    );
  }

  // Exponential cumulants: kappa_n = (n-1)! / lambda^n.
  #[test]
  fn exponential_numeric() {
    assert_eq!(
      interpret("Cumulant[ExponentialDistribution[1], 3]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Cumulant[ExponentialDistribution[1], 4]").unwrap(),
      "6"
    );
  }
}

mod binomial_distribution_pdf {
  use super::*;

  #[test]
  fn binomial_pdf_with_all_mass_on_one_point() {
    // p = 0 or 1: 0^0 is 1, so the mass point has probability 1; a k
    // outside the support has none, without dividing by zero.
    let r = interpret_with_stdout(
      "{PDF[BinomialDistribution[12, 0], 0], PDF[BinomialDistribution[12, 0.], 0], \
        PDF[BinomialDistribution[12, 1], 12], PDF[BinomialDistribution[12, 0.], 3], \
        PDF[BinomialDistribution[12, 1.], 11], PDF[BinomialDistribution[12, 0.], -1], \
        PDF[BinomialDistribution[12, 0], k], PDF[BinomialDistribution[12, 1/2], 2.5]}",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "{1, 1, 1, 0, 0, 0., Piecewise[{{1, k == 0}}, 0], 0}"
    );
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }

  #[test]
  fn exact_values() {
    assert_eq!(
      interpret("PDF[BinomialDistribution[10, 1/2], 5]").unwrap(),
      "63/256"
    );
    assert_eq!(
      interpret("PDF[BinomialDistribution[10, 1/3], 4]").unwrap(),
      "4480/19683"
    );
    assert_eq!(
      interpret("PDF[BinomialDistribution[5, 1/4], 2]").unwrap(),
      "135/512"
    );
  }

  #[test]
  fn boundaries() {
    assert_eq!(
      interpret("PDF[BinomialDistribution[10, 1/2], 0]").unwrap(),
      "1/1024"
    );
    assert_eq!(
      interpret("PDF[BinomialDistribution[10, 1/2], 10]").unwrap(),
      "1/1024"
    );
  }

  // Outside the support 0 <= k <= n the density is zero.
  #[test]
  fn out_of_support_is_zero() {
    assert_eq!(
      interpret("PDF[BinomialDistribution[10, 1/2], 11]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("PDF[BinomialDistribution[10, 1/2], -1]").unwrap(),
      "0"
    );
  }

  #[test]
  fn symbolic_piecewise() {
    assert_eq!(
      interpret("PDF[BinomialDistribution[n, p], k]").unwrap(),
      "Piecewise[{{(1 - p)^(-k + n)*p^k*Binomial[n, k], 0 <= k <= n}}, 0]"
    );
    assert_eq!(
      interpret("PDF[BinomialDistribution[10, 1/2], x]").unwrap(),
      "Piecewise[{{Binomial[10, x]/1024, 0 <= x <= 10}}, 0]"
    );
  }
}

mod binomial_distribution_cdf {
  use super::*;

  #[test]
  fn exact_values() {
    assert_eq!(
      interpret("CDF[BinomialDistribution[10, 1/2], 5]").unwrap(),
      "319/512"
    );
    assert_eq!(
      interpret("CDF[BinomialDistribution[10, 1/3], 4]").unwrap(),
      "15488/19683"
    );
    assert_eq!(
      interpret("CDF[BinomialDistribution[5, 1/4], 2]").unwrap(),
      "459/512"
    );
    assert_eq!(
      interpret("CDF[BinomialDistribution[10, 1/2], 0]").unwrap(),
      "1/1024"
    );
  }

  // At and beyond the top of the support the CDF saturates at 1; below 0 it is 0.
  #[test]
  fn saturation() {
    assert_eq!(
      interpret("CDF[BinomialDistribution[10, 1/2], 10]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("CDF[BinomialDistribution[10, 1/2], 11]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("CDF[BinomialDistribution[10, 1/2], -1]").unwrap(),
      "0"
    );
  }

  // CDF and PDF are consistent: F(k) - F(k-1) = f(k).
  #[test]
  fn consistent_with_pdf() {
    assert_eq!(
      interpret(
        "CDF[BinomialDistribution[10, 1/3], 4] \
         - CDF[BinomialDistribution[10, 1/3], 3] \
         == PDF[BinomialDistribution[10, 1/3], 4]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod negative_binomial_distribution_cdf {
  use super::*;

  // CDF[NegativeBinomialDistribution[n, p], k] = BetaRegularized[p, n, 1+Floor[k]].
  #[test]
  fn exact_values() {
    assert_eq!(
      interpret("CDF[NegativeBinomialDistribution[3, 1/2], 2]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("CDF[NegativeBinomialDistribution[3, 1/2], 1]").unwrap(),
      "5/16"
    );
    // Non-integer k floors first.
    assert_eq!(
      interpret("CDF[NegativeBinomialDistribution[3, 1/2], 5/2]").unwrap(),
      "1/2"
    );
  }

  // Below 0 the CDF is 0; the symbolic form is the regularized-beta piecewise.
  #[test]
  fn below_support_and_symbolic() {
    assert_eq!(
      interpret("CDF[NegativeBinomialDistribution[3, 1/2], -1]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("CDF[NegativeBinomialDistribution[n, p], k]").unwrap(),
      "Piecewise[{{BetaRegularized[p, n, 1 + Floor[k]], k >= 0}}, 0]"
    );
  }

  // CDF and PDF are consistent: F(k) - F(k-1) = f(k).
  #[test]
  fn consistent_with_pdf() {
    assert_eq!(
      interpret(
        "CDF[NegativeBinomialDistribution[5, 2/3], 3] \
         - CDF[NegativeBinomialDistribution[5, 2/3], 2] \
         == PDF[NegativeBinomialDistribution[5, 2/3], 3]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod negative_binomial_distribution_quantile {
  use super::*;

  // Quantile is the smallest k with CDF(k) >= q; Median is the 1/2 quantile.
  #[test]
  fn quantile_and_median() {
    assert_eq!(
      interpret("Quantile[NegativeBinomialDistribution[3, 1/2], 1/2]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Quantile[NegativeBinomialDistribution[3, 1/2], 9/10]")
        .unwrap(),
      "6"
    );
    assert_eq!(
      interpret("Quantile[NegativeBinomialDistribution[5, 2/3], 1/4]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Quantile[NegativeBinomialDistribution[5, 2/3], 3/4]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("Median[NegativeBinomialDistribution[3, 1/2]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Median[NegativeBinomialDistribution[10, 3/10]]").unwrap(),
      "22"
    );
  }

  // q = 0 gives the support minimum; q = 1 gives Infinity (unbounded support).
  #[test]
  fn edges() {
    assert_eq!(
      interpret("Quantile[NegativeBinomialDistribution[3, 1/2], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[NegativeBinomialDistribution[3, 1/2], 1]").unwrap(),
      "Infinity"
    );
  }
}

mod pascal_distribution_cdf {
  use super::*;

  // CDF[PascalDistribution[n, p], k] = BetaRegularized[p, n, 1 - n + Floor[k]]
  // for k >= n (the support starts at n, the number of successes).
  #[test]
  fn exact_values() {
    // Below the support k = n, the CDF is 0.
    assert_eq!(
      interpret("CDF[PascalDistribution[3, 1/2], 2]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("CDF[PascalDistribution[3, 1/2], 3]").unwrap(),
      "1/8"
    );
    assert_eq!(
      interpret("CDF[PascalDistribution[3, 1/2], 5]").unwrap(),
      "1/2"
    );
  }

  // CDF and PDF are consistent: F(k) - F(k-1) = f(k).
  #[test]
  fn consistent_with_pdf() {
    assert_eq!(
      interpret(
        "CDF[PascalDistribution[3, 1/2], 5] \
         - CDF[PascalDistribution[3, 1/2], 4] \
         == PDF[PascalDistribution[3, 1/2], 5]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod pascal_distribution_quantile {
  use super::*;

  // Quantile is the smallest k >= n with CDF(k) >= q; Median is the 1/2 quantile.
  #[test]
  fn quantile_and_median() {
    assert_eq!(
      interpret("Quantile[PascalDistribution[3, 1/2], 1/2]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("Quantile[PascalDistribution[3, 1/2], 9/10]").unwrap(),
      "9"
    );
    assert_eq!(
      interpret("Median[PascalDistribution[3, 1/2]]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("Median[PascalDistribution[10, 3/10]]").unwrap(),
      "32"
    );
  }

  // q = 0 gives the support minimum n; q = 1 gives Infinity.
  #[test]
  fn edges() {
    assert_eq!(
      interpret("Quantile[PascalDistribution[3, 1/2], 0]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Quantile[PascalDistribution[3, 1/2], 1]").unwrap(),
      "Infinity"
    );
  }
}

mod discrete_quantile {
  use super::*;

  // Quantile[dist, q] is the smallest integer k with CDF[k] >= q.
  #[test]
  fn binomial() {
    assert_eq!(
      interpret("Quantile[BinomialDistribution[10, 1/2], 1/2]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("Quantile[BinomialDistribution[10, 1/2], 3/4]").unwrap(),
      "6"
    );
    // The least positive probability still lands on the support minimum.
    assert_eq!(
      interpret("Quantile[BinomialDistribution[10, 1/2], 1/1024]").unwrap(),
      "0"
    );
  }

  #[test]
  fn poisson_and_geometric() {
    assert_eq!(
      interpret("Quantile[PoissonDistribution[3], 1/2]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Quantile[PoissonDistribution[3], 99/100]").unwrap(),
      "8"
    );
    assert_eq!(
      interpret("Quantile[GeometricDistribution[1/3], 1/2]").unwrap(),
      "1"
    );
  }

  #[test]
  fn bernoulli_and_discrete_uniform() {
    assert_eq!(
      interpret("Quantile[BernoulliDistribution[1/4], 3/4]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[DiscreteUniformDistribution[{1, 6}], 1/2]").unwrap(),
      "3"
    );
  }

  // q = 0 gives the support minimum, q = 1 the maximum (Infinity if unbounded).
  #[test]
  fn boundary_probabilities() {
    assert_eq!(
      interpret("Quantile[BinomialDistribution[10, 1/2], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[BinomialDistribution[10, 1/2], 1]").unwrap(),
      "10"
    );
    assert_eq!(
      interpret("Quantile[DiscreteUniformDistribution[{1, 6}], 0]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Quantile[DiscreteUniformDistribution[{1, 6}], 1]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("Quantile[PoissonDistribution[3], 1]").unwrap(),
      "Infinity"
    );
  }

  // InverseCDF coincides with Quantile for discrete distributions.
  #[test]
  fn inverse_cdf_matches_quantile() {
    assert_eq!(
      interpret("InverseCDF[BinomialDistribution[10, 1/2], 1/2]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("InverseCDF[PoissonDistribution[3], 0.9]").unwrap(),
      "5"
    );
  }
}

// Closed-form Quantile (inverse CDF) of location-scale distributions with
// elementary quantile functions, for exact probabilities.
mod distribution_quantile_closed_forms {
  use super::*;

  #[test]
  fn weibull() {
    assert_eq!(
      interpret("Quantile[WeibullDistribution[2, 1], 1/2]").unwrap(),
      "Sqrt[Log[2]]"
    );
    // Lists of probabilities thread.
    assert_eq!(
      interpret("Quantile[WeibullDistribution[2, 1], {1/4, 3/4}]").unwrap(),
      "{Sqrt[Log[4/3]], Sqrt[Log[4]]}"
    );
    assert_eq!(
      interpret("Quantile[WeibullDistribution[2, 3], 1]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn pareto() {
    assert_eq!(
      interpret("Quantile[ParetoDistribution[1, 2], 1/2]").unwrap(),
      "Sqrt[2]"
    );
    // The lower bound is the minimum k.
    assert_eq!(
      interpret("Quantile[ParetoDistribution[1, 2], 0]").unwrap(),
      "1"
    );
  }

  #[test]
  fn rayleigh() {
    assert_eq!(
      interpret("Quantile[RayleighDistribution[1], 1/2]").unwrap(),
      "Sqrt[Log[4]]"
    );
  }

  #[test]
  fn triangular() {
    // Symmetric default mode: the median is exactly zero, not a bisection
    // residue like -2.2*^-16.
    assert_eq!(
      interpret("Quantile[TriangularDistribution[{-3, 3}], 0.5]").unwrap(),
      "0."
    );
    assert_eq!(
      interpret("Quantile[TriangularDistribution[{-3, 3}], 1/2]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[TriangularDistribution[{0, 2}, 1], 1/4]").unwrap(),
      "1/Sqrt[2]"
    );
    // Falling branch with an explicit mode.
    assert_eq!(
      interpret("Quantile[TriangularDistribution[{0, 4}, 1], 3/4]").unwrap(),
      "4 - Sqrt[3]"
    );
    assert_eq!(
      interpret("Quantile[TriangularDistribution[{0, 4}, 1], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("Quantile[TriangularDistribution[{0, 4}, 1], 1]").unwrap(),
      "4"
    );
  }

  #[test]
  fn laplace() {
    // Piecewise about q = 1/2.
    assert_eq!(
      interpret("Quantile[LaplaceDistribution[0, 1], 1/4]").unwrap(),
      "-Log[2]"
    );
    assert_eq!(
      interpret("Quantile[LaplaceDistribution[0, 1], 3/4]").unwrap(),
      "Log[2]"
    );
    assert_eq!(
      interpret("Quantile[LaplaceDistribution[0, 1], 0]").unwrap(),
      "-Infinity"
    );
  }

  #[test]
  fn logistic() {
    assert_eq!(
      interpret("Quantile[LogisticDistribution[0, 1], 1/4]").unwrap(),
      "-Log[3]"
    );
  }

  #[test]
  fn gumbel() {
    assert_eq!(
      interpret("Quantile[GumbelDistribution[0, 1], 1/2]").unwrap(),
      "Log[Log[2]]"
    );
  }
}

mod inverse_survival_function {
  use super::*;

  // InverseSurvivalFunction[dist, q] is the x with SurvivalFunction == q,
  // i.e. InverseCDF[dist, 1 - q]. The gamma/normal family uses the native
  // survival parametrization.
  #[test]
  fn normal_native_form() {
    assert_eq!(
      interpret("InverseSurvivalFunction[NormalDistribution[0, 1], 1/4]")
        .unwrap(),
      "Sqrt[2]*InverseErfc[1/2]"
    );
    assert_eq!(
      interpret("InverseSurvivalFunction[NormalDistribution[m, s], 1/4]")
        .unwrap(),
      "m + Sqrt[2]*s*InverseErfc[1/2]"
    );
    // The median survival point is the mean.
    assert_eq!(
      interpret("InverseSurvivalFunction[NormalDistribution[0, 1], 1/2]")
        .unwrap(),
      "0"
    );
  }

  #[test]
  fn normal_boundaries() {
    assert_eq!(
      interpret("InverseSurvivalFunction[NormalDistribution[0, 1], 0]")
        .unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("InverseSurvivalFunction[NormalDistribution[0, 1], 1]")
        .unwrap(),
      "-Infinity"
    );
  }

  // GammaDistribution uses the 2-arg upper InverseGammaRegularized directly.
  #[test]
  fn gamma_family_native_form() {
    assert_eq!(
      interpret("InverseSurvivalFunction[GammaDistribution[2, 3], 1/4]")
        .unwrap(),
      "3*InverseGammaRegularized[2, 1/4]"
    );
    assert_eq!(
      interpret("InverseSurvivalFunction[GammaDistribution[2, 3], 0]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("InverseSurvivalFunction[GammaDistribution[2, 3], 1]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("InverseSurvivalFunction[ChiSquareDistribution[3], 1/4]")
        .unwrap(),
      "2*InverseGammaRegularized[3/2, 1/4]"
    );
  }

  // Distributions whose survival inverse equals InverseCDF[dist, 1 - q] in form.
  #[test]
  fn elementary_delegation() {
    assert_eq!(
      interpret("InverseSurvivalFunction[ExponentialDistribution[2], 1/4]")
        .unwrap(),
      "Log[4]/2"
    );
    assert_eq!(
      interpret("InverseSurvivalFunction[WeibullDistribution[2, 3], 1/4]")
        .unwrap(),
      "3*Sqrt[Log[4]]"
    );
    assert_eq!(
      interpret("InverseSurvivalFunction[CauchyDistribution[0, 1], 1/4]")
        .unwrap(),
      "1"
    );
  }

  #[test]
  fn numeric_values() {
    let g: f64 =
      interpret("N[InverseSurvivalFunction[GammaDistribution[2, 3], 1/4]]")
        .unwrap()
        .parse()
        .unwrap();
    assert!((g - 8.077903586669088).abs() < 1e-8, "got {g}");

    let n: f64 =
      interpret("N[InverseSurvivalFunction[NormalDistribution[0, 1], 1/4]]")
        .unwrap()
        .parse()
        .unwrap();
    assert!((n - 0.6744897501960817).abs() < 1e-8, "got {n}");
  }

  #[test]
  fn symbolic_beta_distribution() {
    assert_eq!(
      interpret("InverseSurvivalFunction[BetaDistribution[a, b], 1/2]")
        .unwrap(),
      "InverseBetaRegularized[1, -1/2, a, b]"
    );
  }

  // A non-distribution stays unevaluated.
  #[test]
  fn unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("InverseSurvivalFunction[x, 1/4]").unwrap(),
      "InverseSurvivalFunction[x, 1/4]"
    );
  }
}

// ErlangDistribution[k, λ] is identical to GammaDistribution[k, 1/λ]
// (Erlang parameterizes by rate, Gamma by scale). Every property reuses the
// Gamma machinery; the bare head stays unevaluated like wolframscript.
mod erlang_distribution {
  use super::*;

  #[test]
  fn head_stays_unevaluated() {
    assert_eq!(
      interpret("ErlangDistribution[3, 2]").unwrap(),
      "ErlangDistribution[3, 2]"
    );
  }

  #[test]
  fn mean() {
    assert_eq!(interpret("Mean[ErlangDistribution[3, 2]]").unwrap(), "3/2");
    assert_eq!(interpret("Mean[ErlangDistribution[k, l]]").unwrap(), "k/l");
  }

  #[test]
  fn variance() {
    assert_eq!(
      interpret("Variance[ErlangDistribution[3, 2]]").unwrap(),
      "3/4"
    );
    assert_eq!(
      interpret("Variance[ErlangDistribution[k, l]]").unwrap(),
      "k/l^2"
    );
  }

  #[test]
  fn standard_deviation() {
    assert_eq!(
      interpret("StandardDeviation[ErlangDistribution[3, 2]]").unwrap(),
      "Sqrt[3]/2"
    );
    assert_eq!(
      interpret("StandardDeviation[ErlangDistribution[k, lambda]]").unwrap(),
      "Sqrt[k]/lambda"
    );
  }

  #[test]
  fn pdf() {
    assert_eq!(
      interpret("PDF[ErlangDistribution[2, 1], x]").unwrap(),
      "Piecewise[{{x/E^x, x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[ErlangDistribution[3, 2], 1]").unwrap(),
      "4/E^2"
    );
  }

  #[test]
  fn cdf() {
    assert_eq!(
      interpret("CDF[ErlangDistribution[2, 1], 1]").unwrap(),
      "GammaRegularized[2, 0, 1]"
    );
    assert_eq!(
      interpret("CDF[ErlangDistribution[3, 2], x]").unwrap(),
      "Piecewise[{{GammaRegularized[3, 0, 2*x], x > 0}}, 0]"
    );
  }

  #[test]
  fn quantile() {
    assert_eq!(
      interpret("Quantile[ErlangDistribution[2, 1], 1/2]").unwrap(),
      "InverseGammaRegularized[2, 0, 1/2]"
    );
    assert_eq!(
      interpret("Quantile[ErlangDistribution[3, 2], 1/3]").unwrap(),
      "InverseGammaRegularized[3, 0, 1/3]/2"
    );
  }
}

// SkellamDistribution[a, b] is the difference of two Poisson variables:
// Mean = a-b, Variance = a+b. The bare head stays unevaluated.
mod skellam_distribution {
  use super::*;

  #[test]
  fn head_stays_unevaluated() {
    assert_eq!(
      interpret("SkellamDistribution[1, 2]").unwrap(),
      "SkellamDistribution[1, 2]"
    );
  }

  #[test]
  fn mean_variance_sd() {
    assert_eq!(
      interpret("Mean[SkellamDistribution[a, b]]").unwrap(),
      "a - b"
    );
    assert_eq!(
      interpret("Variance[SkellamDistribution[a, b]]").unwrap(),
      "a + b"
    );
    assert_eq!(
      interpret("StandardDeviation[SkellamDistribution[a, b]]").unwrap(),
      "Sqrt[a + b]"
    );
    assert_eq!(interpret("Mean[SkellamDistribution[1, 2]]").unwrap(), "-1");
    assert_eq!(
      interpret("Variance[SkellamDistribution[1, 2]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn skewness_kurtosis() {
    assert_eq!(
      interpret("Skewness[SkellamDistribution[a, b]]").unwrap(),
      "(a - b)/(a + b)^(3/2)"
    );
    assert_eq!(
      interpret("Kurtosis[SkellamDistribution[a, b]]").unwrap(),
      "3 + (a + b)^(-1)"
    );
    assert_eq!(
      interpret("Kurtosis[SkellamDistribution[1, 2]]").unwrap(),
      "10/3"
    );
  }

  #[test]
  fn central_moments() {
    assert_eq!(
      interpret("CentralMoment[SkellamDistribution[a, b], 2]").unwrap(),
      "a + b"
    );
    assert_eq!(
      interpret("CentralMoment[SkellamDistribution[a, b], 3]").unwrap(),
      "a - b"
    );
    assert_eq!(
      interpret("CentralMoment[SkellamDistribution[a, b], 4]").unwrap(),
      "a + b + 3*(a + b)^2"
    );
  }

  #[test]
  fn pdf() {
    assert_eq!(
      interpret("PDF[SkellamDistribution[a, b], k]").unwrap(),
      "(a/b)^(k/2)*E^(-a - b)*BesselI[k, 2*Sqrt[a*b]]"
    );
    assert_eq!(
      interpret("PDF[SkellamDistribution[1, 2], 0]").unwrap(),
      "BesselI[0, 2*Sqrt[2]]/E^3"
    );
    // Negative k uses the integer-order symmetry BesselI[-1, z] = BesselI[1, z].
    assert_eq!(
      interpret("PDF[SkellamDistribution[2, 3], -1]").unwrap(),
      "(Sqrt[3/2]*BesselI[1, 2*Sqrt[6]])/E^5"
    );
  }

  #[test]
  fn cdf() {
    assert_eq!(
      interpret("CDF[SkellamDistribution[a, b], k]").unwrap(),
      "1 - MarcumQ[-Floor[k], Sqrt[2]*Sqrt[a], Sqrt[2]*Sqrt[b]]"
    );
    assert_eq!(
      interpret("CDF[SkellamDistribution[1, 2], 0]").unwrap(),
      "1 - MarcumQ[0, Sqrt[2], 2]"
    );
  }
}

// PolyaAeppliDistribution[t, p] (geometric-Poisson): Mean = t/(1-p),
// Variance = (1+p) t/(1-p)^2. Moment properties match wolframscript; PDF/CDF
// (Hypergeometric1F1 / factor-order forms) are left unevaluated.
mod polya_aeppli_distribution {
  use super::*;

  #[test]
  fn head_stays_unevaluated() {
    assert_eq!(
      interpret("PolyaAeppliDistribution[2, 1/2]").unwrap(),
      "PolyaAeppliDistribution[2, 1/2]"
    );
  }

  #[test]
  fn mean_variance_sd() {
    assert_eq!(
      interpret("Mean[PolyaAeppliDistribution[t, p]]").unwrap(),
      "t/(1 - p)"
    );
    assert_eq!(
      interpret("Variance[PolyaAeppliDistribution[t, p]]").unwrap(),
      "((1 + p)*t)/(1 - p)^2"
    );
    assert_eq!(
      interpret("StandardDeviation[PolyaAeppliDistribution[t, p]]").unwrap(),
      "Sqrt[(1 + p)*t]/(1 - p)"
    );
    assert_eq!(
      interpret("Mean[PolyaAeppliDistribution[2, 1/2]]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("Variance[PolyaAeppliDistribution[2, 1/2]]").unwrap(),
      "12"
    );
  }

  #[test]
  fn skewness_kurtosis() {
    assert_eq!(
      interpret("Skewness[PolyaAeppliDistribution[t, p]]").unwrap(),
      "(1 + 4*p + p^2)/((1 + p)*Sqrt[(1 + p)*t])"
    );
    assert_eq!(
      interpret("Kurtosis[PolyaAeppliDistribution[t, p]]").unwrap(),
      "3 + (1 + 10*p + p^2)/((1 + p)*t)"
    );
    assert_eq!(
      interpret("Skewness[PolyaAeppliDistribution[2, 1/2]]").unwrap(),
      "13/(6*Sqrt[3])"
    );
    assert_eq!(
      interpret("Kurtosis[PolyaAeppliDistribution[2, 1/2]]").unwrap(),
      "61/12"
    );
  }
}

// ChiDistribution[k]: Mean = Sqrt[2] Gamma[(1+k)/2]/Gamma[k/2],
// Variance = k - 2 Gamma[(1+k)/2]^2/Gamma[k/2]^2. The half-integer Gammas are
// re-combined via Simplify so the Sqrt forms match wolframscript.
mod chi_distribution {
  use super::*;

  #[test]
  fn mean_symbolic_and_numeric() {
    assert_eq!(
      interpret("Mean[ChiDistribution[k]]").unwrap(),
      "(Sqrt[2]*Gamma[(1 + k)/2])/Gamma[k/2]"
    );
    assert_eq!(interpret("Mean[ChiDistribution[1]]").unwrap(), "Sqrt[2/Pi]");
    assert_eq!(interpret("Mean[ChiDistribution[2]]").unwrap(), "Sqrt[Pi/2]");
    assert_eq!(
      interpret("Mean[ChiDistribution[3]]").unwrap(),
      "2*Sqrt[2/Pi]"
    );
    assert_eq!(
      interpret("Mean[ChiDistribution[4]]").unwrap(),
      "(3*Sqrt[Pi/2])/2"
    );
  }

  #[test]
  fn variance_and_standard_deviation() {
    assert_eq!(
      interpret("Variance[ChiDistribution[k]]").unwrap(),
      "k - (2*Gamma[(1 + k)/2]^2)/Gamma[k/2]^2"
    );
    assert_eq!(
      interpret("Variance[ChiDistribution[3]]").unwrap(),
      "3 - 8/Pi"
    );
    assert_eq!(
      interpret("StandardDeviation[ChiDistribution[3]]").unwrap(),
      "Sqrt[3 - 8/Pi]"
    );
  }

  #[test]
  fn pdf_and_cdf_symbolic() {
    assert_eq!(
      interpret("PDF[ChiDistribution[k], x]").unwrap(),
      "Piecewise[{{(2^(1 - k/2)*x^(-1 + k))/(E^(x^2/2)*Gamma[k/2]), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[ChiDistribution[k], x]").unwrap(),
      "Piecewise[{{GammaRegularized[k/2, 0, x^2/2], x > 0}}, 0]"
    );
    assert_eq!(
      interpret("PDF[ChiDistribution[2], x]").unwrap(),
      "Piecewise[{{x/E^(x^2/2), x > 0}}, 0]"
    );
    assert_eq!(
      interpret("CDF[ChiDistribution[2], 1]").unwrap(),
      "1 - 1/Sqrt[E]"
    );
  }
}

// BetaNegativeBinomialDistribution[a, b, n]: Mean and Variance are Piecewise
// (finite only for a > 1 / a > 2, else Infinity).
mod beta_negative_binomial_distribution {
  use super::*;

  #[test]
  fn mean() {
    assert_eq!(
      interpret("Mean[BetaNegativeBinomialDistribution[a, b, n]]").unwrap(),
      "Piecewise[{{(b*n)/(-1 + a), a > 1}}, Infinity]"
    );
    assert_eq!(
      interpret("Mean[BetaNegativeBinomialDistribution[3, 2, 5]]").unwrap(),
      "5"
    );
  }

  #[test]
  fn variance() {
    assert_eq!(
      interpret("Variance[BetaNegativeBinomialDistribution[a, b, n]]").unwrap(),
      "Piecewise[{{(b*(-1 + a + b)*n*(-1 + a + n))/((-2 + a)*(-1 + a)^2), a > 2}}, Infinity]"
    );
    assert_eq!(
      interpret("Variance[BetaNegativeBinomialDistribution[5, 2, 3]]").unwrap(),
      "21/4"
    );
  }

  #[test]
  fn head_stays_unevaluated() {
    assert_eq!(
      interpret("BetaNegativeBinomialDistribution[a, b, n]").unwrap(),
      "BetaNegativeBinomialDistribution[a, b, n]"
    );
  }
}

// KumaraswamyDistribution[a, b] — a continuous distribution on (0, 1).
mod kumaraswamy_distribution {
  use super::*;

  #[test]
  fn mean_variance() {
    assert_eq!(
      interpret("Mean[KumaraswamyDistribution[a, b]]").unwrap(),
      "b*Beta[b, 1 + a^(-1)]"
    );
    assert_eq!(
      interpret("Variance[KumaraswamyDistribution[a, b]]").unwrap(),
      "-(b^2*Beta[b, 1 + a^(-1)]^2) + b*Beta[b, 1 + 2/a]"
    );
    assert_eq!(
      interpret("Mean[KumaraswamyDistribution[2, 3]]").unwrap(),
      "16/35"
    );
    assert_eq!(
      interpret("Variance[KumaraswamyDistribution[2, 3]]").unwrap(),
      "201/4900"
    );
  }

  #[test]
  fn pdf_and_cdf() {
    assert_eq!(
      interpret("PDF[KumaraswamyDistribution[a, b], x]").unwrap(),
      "Piecewise[{{a*b*x^(-1 + a)*(1 - x^a)^(-1 + b), 0 < x < 1}}, 0]"
    );
    assert_eq!(
      interpret("CDF[KumaraswamyDistribution[a, b], x]").unwrap(),
      "Piecewise[{{1 - (1 - x^a)^b, 0 < x < 1}, {1, x >= 1}}, 0]"
    );
    assert_eq!(
      interpret("CDF[KumaraswamyDistribution[2, 3], 1/2]").unwrap(),
      "37/64"
    );
  }

  #[test]
  fn head_stays_unevaluated() {
    assert_eq!(
      interpret("KumaraswamyDistribution[a, b]").unwrap(),
      "KumaraswamyDistribution[a, b]"
    );
  }
}

// ExpGammaDistribution[k, t, m] — the distribution of m + t Log[GammaVariate].
mod exp_gamma_distribution {
  use super::*;

  #[test]
  fn mean_variance_sd() {
    assert_eq!(
      interpret("Mean[ExpGammaDistribution[k, t, m]]").unwrap(),
      "m + t*PolyGamma[0, k]"
    );
    assert_eq!(
      interpret("Variance[ExpGammaDistribution[k, t, m]]").unwrap(),
      "t^2*PolyGamma[1, k]"
    );
    assert_eq!(
      interpret("StandardDeviation[ExpGammaDistribution[k, t, m]]").unwrap(),
      "Sqrt[t^2*PolyGamma[1, k]]"
    );
    assert_eq!(
      interpret("Mean[ExpGammaDistribution[2, 3, 1]]").unwrap(),
      "1 + 3*(1 - EulerGamma)"
    );
    assert_eq!(
      interpret("Variance[ExpGammaDistribution[2, 1, 0]]").unwrap(),
      "-1 + Pi^2/6"
    );
  }

  #[test]
  fn cdf() {
    assert_eq!(
      interpret("CDF[ExpGammaDistribution[k, t, m], x]").unwrap(),
      "GammaRegularized[k, 0, E^((-m + x)/t)]"
    );
  }

  #[test]
  fn head_stays_unevaluated() {
    assert_eq!(
      interpret("ExpGammaDistribution[k, t, m]").unwrap(),
      "ExpGammaDistribution[k, t, m]"
    );
  }
}

// LogGammaDistribution[a, b, m] — Mean/Variance are Piecewise (finite for
// small enough b); PDF/CDF use Log[1 - m + x].
mod log_gamma_distribution {
  use super::*;

  #[test]
  fn mean_variance_sd() {
    assert_eq!(
      interpret("Mean[LogGammaDistribution[a, b, m]]").unwrap(),
      "Piecewise[{{-1 + (1 - b)^(-a) + m, b < 1}}, Infinity]"
    );
    assert_eq!(
      interpret("Variance[LogGammaDistribution[a, b, m]]").unwrap(),
      "Piecewise[{{(1 - 2*b)^(-a) - (1 - b)^(-2*a), b < 1/2}}, Infinity]"
    );
    assert_eq!(
      interpret("StandardDeviation[LogGammaDistribution[a, b, m]]").unwrap(),
      "Piecewise[{{Sqrt[(1 - 2*b)^(-a) - (1 - b)^(-2*a)], b < 1/2}}, Infinity]"
    );
    assert_eq!(
      interpret("Mean[LogGammaDistribution[2, 1/3, 1]]").unwrap(),
      "9/4"
    );
    assert_eq!(
      interpret("Variance[LogGammaDistribution[2, 1/4, 0]]").unwrap(),
      "68/81"
    );
  }

  #[test]
  fn pdf_and_cdf() {
    assert_eq!(
      interpret("PDF[LogGammaDistribution[a, b, m], x]").unwrap(),
      "Piecewise[{{Log[1 - m + x]^(-1 + a)/(b^a*(1 - m + x)^((1 + b)/b)*Gamma[a]), x >= m}}, 0]"
    );
    assert_eq!(
      interpret("CDF[LogGammaDistribution[a, b, m], x]").unwrap(),
      "Piecewise[{{GammaRegularized[a, 0, Log[1 - m + x]/b], x >= m}}, 0]"
    );
  }

  #[test]
  fn head_stays_unevaluated() {
    assert_eq!(
      interpret("LogGammaDistribution[a, b, m]").unwrap(),
      "LogGammaDistribution[a, b, m]"
    );
  }
}

mod birnbaum_saunders_distribution {
  use super::*;

  #[test]
  fn mean() {
    assert_eq!(
      interpret("Mean[BirnbaumSaundersDistribution[a, l]]").unwrap(),
      "(2 + a^2)/(2*l)"
    );
  }

  #[test]
  fn variance() {
    assert_eq!(
      interpret("Variance[BirnbaumSaundersDistribution[a, l]]").unwrap(),
      "(a^2*(4 + 5*a^2))/(4*l^2)"
    );
  }

  #[test]
  fn pdf_symbolic() {
    assert_eq!(
      interpret("PDF[BirnbaumSaundersDistribution[a, l], x]").unwrap(),
      "Piecewise[{{(1 + l*x)/(2*a*E^((-1 + l*x)^2/(2*a^2*l*x))*Sqrt[2*Pi]\
       *Sqrt[l*x^3]), x > 0}}, 0]"
    );
  }

  #[test]
  fn pdf_numeric() {
    assert_eq!(
      interpret("PDF[BirnbaumSaundersDistribution[1/2, 2], 1]").unwrap(),
      "3/(2*E*Sqrt[Pi])"
    );
    assert_eq!(
      interpret("PDF[BirnbaumSaundersDistribution[1, 1], 1]").unwrap(),
      "1/Sqrt[2*Pi]"
    );
    assert_eq!(
      interpret("PDF[BirnbaumSaundersDistribution[1, 1], -1]").unwrap(),
      "0"
    );
  }

  #[test]
  fn cdf_symbolic() {
    assert_eq!(
      interpret("CDF[BirnbaumSaundersDistribution[a, l], x]").unwrap(),
      "Piecewise[{{(1 + Erf[(-1 + l*x)/(Sqrt[2]*a*Sqrt[l*x])])/2, x > 0}}, 0]"
    );
  }

  #[test]
  fn cdf_numeric() {
    assert_eq!(
      interpret("CDF[BirnbaumSaundersDistribution[1/2, 2], 1]").unwrap(),
      "(1 + Erf[1])/2"
    );
    assert_eq!(
      interpret("CDF[BirnbaumSaundersDistribution[1, 1], -1]").unwrap(),
      "0"
    );
  }
}

mod levy_distribution {
  use super::*;

  #[test]
  fn mean_variance_sd_diverge() {
    // Heavy-tailed: all three moments are infinite.
    assert_eq!(
      interpret("Mean[LevyDistribution[m, s]]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Variance[LevyDistribution[m, s]]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("StandardDeviation[LevyDistribution[m, s]]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn pdf_symbolic() {
    assert_eq!(
      interpret("PDF[LevyDistribution[m, s], x]").unwrap(),
      "Piecewise[{{(s/(-m + x))^(3/2)/(E^(s/(2*(-m + x)))*Sqrt[2*Pi]*s), \
       -m + x > 0}}, 0]"
    );
  }

  #[test]
  fn pdf_numeric() {
    assert_eq!(
      interpret("PDF[LevyDistribution[0, 1], 1]").unwrap(),
      "1/Sqrt[2*E*Pi]"
    );
    assert_eq!(
      interpret("PDF[LevyDistribution[0, 1], 3]").unwrap(),
      "1/(3*E^(1/6)*Sqrt[6*Pi])"
    );
    assert_eq!(
      interpret("PDF[LevyDistribution[1, 2], 3]").unwrap(),
      "1/(2*Sqrt[2*E*Pi])"
    );
    // Below the location parameter the density is 0.
    assert_eq!(interpret("PDF[LevyDistribution[1, 1], 0]").unwrap(), "0");
  }

  #[test]
  fn cdf_symbolic() {
    assert_eq!(
      interpret("CDF[LevyDistribution[m, s], x]").unwrap(),
      "Piecewise[{{Erfc[Sqrt[s/(-m + x)]/Sqrt[2]], -m + x > 0}}, 0]"
    );
  }

  #[test]
  fn cdf_numeric() {
    assert_eq!(
      interpret("CDF[LevyDistribution[0, 1], 2]").unwrap(),
      "Erfc[1/2]"
    );
    assert_eq!(interpret("CDF[LevyDistribution[1, 1], 0]").unwrap(), "0");
  }
}

mod lindley_distribution {
  use super::*;

  #[test]
  fn mean_variance_sd() {
    assert_eq!(
      interpret("Mean[LindleyDistribution[d]]").unwrap(),
      "(2 + d)/(d*(1 + d))"
    );
    assert_eq!(
      interpret("Variance[LindleyDistribution[d]]").unwrap(),
      "2/d^2 - (1 + d)^(-2)"
    );
    assert_eq!(
      interpret("StandardDeviation[LindleyDistribution[d]]").unwrap(),
      "Sqrt[2/d^2 - (1 + d)^(-2)]"
    );
  }

  #[test]
  fn pdf_symbolic() {
    assert_eq!(
      interpret("PDF[LindleyDistribution[d], x]").unwrap(),
      "Piecewise[{{(d^2*(1 + x))/((1 + d)*E^(d*x)), x > 0}}, 0]"
    );
  }

  #[test]
  fn pdf_numeric() {
    assert_eq!(
      interpret("PDF[LindleyDistribution[2], 1]").unwrap(),
      "8/(3*E^2)"
    );
    assert_eq!(interpret("PDF[LindleyDistribution[1], 0]").unwrap(), "0");
  }

  #[test]
  fn cdf_symbolic() {
    assert_eq!(
      interpret("CDF[LindleyDistribution[d], x]").unwrap(),
      "Piecewise[{{1 - (1 + d + d*x)/((1 + d)*E^(d*x)), x > 0}}, 0]"
    );
  }

  #[test]
  fn cdf_numeric() {
    assert_eq!(
      interpret("CDF[LindleyDistribution[2], 1]").unwrap(),
      "1 - 5/(3*E^2)"
    );
    assert_eq!(interpret("CDF[LindleyDistribution[1], 0]").unwrap(), "0");
  }
}

// CoxianDistribution semantics decoded from wolframscript probes: a
// mixture of hypoexponential prefixes weighted by exit probabilities
// w_k = a1...a_{k-1}(1-a_k). PDF/CDF cover exact all-distinct and
// all-equal rates (mixed repetition shares the hypoexponential Erlang
// gap and stays unevaluated); the all-equal CDF reproduces WS's
// Piecewise default of 1. Constructors echo silently; consumers emit
// the validation messages.
mod coxian_distribution {
  use super::*;

  #[test]
  fn pdf_and_cdf_distinct_rates() {
    clear_state();
    assert_eq!(
      interpret("PDF[CoxianDistribution[{1/2}, {2, 3}], x]").unwrap(),
      "Piecewise[{{-3/E^(3*x) + 4/E^(2*x), x >= 0}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("CDF[CoxianDistribution[{1/2}, {2, 3}], x]").unwrap(),
      "Piecewise[{{1 + E^(-3*x) - 2/E^(2*x), x >= 0}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[CoxianDistribution[{1/3, 1/4}, {2, 3, 5}], x]").unwrap(),
      "Piecewise[{{5/(12*E^(5*x)) - 11/(4*E^(3*x)) + 11/(3*E^(2*x)), \
        x >= 0}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret(
        "{PDF[CoxianDistribution[{1/2}, {2, 3}], 1], \
          CDF[CoxianDistribution[{1/2}, {2, 3}], 2], \
          CDF[CoxianDistribution[{1/2}, {2, 3}], -1]}"
      )
      .unwrap(),
      "{-3/E^3 + 4/E^2, 1 + E^(-6) - 2/E^4, 0}"
    );
  }

  #[test]
  fn equal_rates_use_erlang_terms() {
    clear_state();
    assert_eq!(
      interpret("PDF[CoxianDistribution[{1/2}, {2, 2}], x]").unwrap(),
      "Piecewise[{{E^(-2*x) + (2*x)/E^(2*x), x >= 0}}, 0]"
    );
    // The all-equal CDF carries wolframscript's quirky default 1, so
    // CDF at negative arguments is 1.
    clear_state();
    assert_eq!(
      interpret("CDF[CoxianDistribution[{1/2}, {2, 2}], x]").unwrap(),
      "Piecewise[{{1 - E^(-2*x) - x/E^(2*x), x >= 0}}, 1]"
    );
    clear_state();
    assert_eq!(
      interpret(
        "{CDF[CoxianDistribution[{1/2}, {2, 2}], -1], \
          PDF[CoxianDistribution[{1/2}, {2, 2}], -1], \
          CDF[CoxianDistribution[{1/2}, {2, 2}], 1]}"
      )
      .unwrap(),
      "{1, 0, 1 - 2/E^2}"
    );
    // Mixed repeated/distinct rates stay unevaluated (hypoexponential
    // Erlang-form gap).
    clear_state();
    assert_eq!(
      interpret("PDF[CoxianDistribution[{1/2, 1/3}, {2, 2, 3}], x]").unwrap(),
      "PDF[CoxianDistribution[{1/2, 1/3}, {2, 2, 3}], x]"
    );
  }

  #[test]
  fn moments() {
    clear_state();
    assert_eq!(
      interpret(
        "{Mean[CoxianDistribution[{1/2}, {2, 3}]], \
          Variance[CoxianDistribution[{1/2}, {2, 3}]], \
          StandardDeviation[CoxianDistribution[{1/2}, {2, 3}]]}"
      )
      .unwrap(),
      "{2/3, 1/3, 1/Sqrt[3]}"
    );
    clear_state();
    assert_eq!(
      interpret(
        "{Mean[CoxianDistribution[{1/3, 1/4}, {2, 3, 5}]], \
          Variance[CoxianDistribution[{1/3, 1/4}, {2, 3, 5}]], \
          StandardDeviation[CoxianDistribution[{1/2, 1/3}, {2, 3, 5}]], \
          Mean[CoxianDistribution[{1/2}, {2, 2}]], \
          Variance[CoxianDistribution[{1/2}, {2, 2}]]}"
      )
      .unwrap(),
      "{113/180, 10547/32400, Sqrt[107/3]/10, 3/4, 7/16}"
    );
    clear_state();
    assert_eq!(
      interpret("Mean[CoxianDistribution[{0.5}, {2., 3.}]]").unwrap(),
      "0.6666666666666666"
    );
    // Symbolic parameters keep wolframscript's unexpanded shapes.
    clear_state();
    assert_eq!(
      interpret("Mean[CoxianDistribution[{a}, {l1, l2}]]").unwrap(),
      "(1 - a)/l1 + a*(l1^(-1) + l2^(-1))"
    );
    clear_state();
    assert_eq!(
      interpret("Mean[CoxianDistribution[{a1, a2}, {l1, l2, l3}]]").unwrap(),
      "(1 - a1)/l1 + a1*(1 - a2)*(l1^(-1) + l2^(-1)) + \
       a1*a2*(l1^(-1) + l2^(-1) + l3^(-1))"
    );
  }

  #[test]
  fn constructors_echo_and_consumers_validate() {
    // Invalid constructors echo silently; consuming functions emit the
    // validation messages.
    clear_state();
    let r = interpret_with_stdout("CoxianDistribution[{2}, {2, 3}]").unwrap();
    assert_eq!(r.result, "CoxianDistribution[{2}, {2, 3}]");
    assert_eq!(r.warnings, [] as [std::string::String; 0]);

    clear_state();
    let r =
      interpret_with_stdout("PDF[CoxianDistribution[{2}, {2, 3}], x]").unwrap();
    assert_eq!(r.result, "PDF[CoxianDistribution[{2}, {2, 3}], x]");
    assert!(r.warnings[0].contains(
      "CoxianDistribution::vprobprm2: The value {2} at position 1 in \
       CoxianDistribution[{2}, {2, 3}] is expected to be a list of numbers \
       between 0 and 1, inclusive."
    ));

    clear_state();
    let r =
      interpret_with_stdout("PDF[CoxianDistribution[{1/2}, {2, 3, 4}], x]")
        .unwrap();
    assert_eq!(
      r.warnings[0].lines().nth(1).unwrap(),
      "CoxianDistribution::eqln2: The length of {2, 3, 4} at position 2 \
       should be 1 more than the length of {-} at position 1 in \
       CoxianDistribution[{-}, {2, 3, 4}]."
    );

    clear_state();
    let r = interpret_with_stdout("Mean[CoxianDistribution[{1/2}, {-2, 3}]]")
      .unwrap();
    assert_eq!(
      r.warnings[0].lines().nth(1).unwrap(),
      "CoxianDistribution::vrpos: The value {-2, 3} at position 2 in \
       CoxianDistribution[{-}, {-2, 3}] is expected to be a list of \
       positive numbers."
    );
  }
}

// HyperexponentialDistribution: a plain mixture of exponentials
// (PDF = Σ p_i λ_i E^(-λ_i x)); numeric rates merge duplicates and sort
// descending, symbolic parameters keep wolframscript's (λ p) term
// shapes. All outputs verified against wolframscript.
mod hyperexponential_distribution {
  use super::*;

  #[test]
  fn pdf_and_cdf() {
    clear_state();
    assert_eq!(
      interpret("PDF[HyperexponentialDistribution[{1/3, 2/3}, {2, 5}], x]")
        .unwrap(),
      "Piecewise[{{10/(3*E^(5*x)) + 2/(3*E^(2*x)), x >= 0}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("CDF[HyperexponentialDistribution[{1/3, 2/3}, {2, 5}], x]")
        .unwrap(),
      "Piecewise[{{1 - 2/(3*E^(5*x)) - 1/(3*E^(2*x)), x >= 0}}, 0]"
    );
    // Repeated rates merge their coefficients.
    clear_state();
    assert_eq!(
      interpret("PDF[HyperexponentialDistribution[{1/2, 1/2}, {2, 2}], x]")
        .unwrap(),
      "Piecewise[{{2/E^(2*x), x >= 0}}, 0]"
    );
    // Float parameters keep wolframscript's denominator rendering.
    clear_state();
    assert_eq!(
      interpret("PDF[HyperexponentialDistribution[{0.3, 0.7}, {2., 5.}], x]")
        .unwrap(),
      "Piecewise[{{3.5/E^(5.*x) + 0.6/E^(2.*x), x >= 0}}, 0]"
    );
    // Symbolic parameters evaluate too.
    clear_state();
    assert_eq!(
      interpret("PDF[HyperexponentialDistribution[{p1, p2}, {l1, l2}], x]")
        .unwrap(),
      "Piecewise[{{(l1*p1)/E^(l1*x) + (l2*p2)/E^(l2*x), x >= 0}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret(
        "{PDF[HyperexponentialDistribution[{1/3, 2/3}, {2, 5}], 1], \
          CDF[HyperexponentialDistribution[{1/3, 2/3}, {2, 5}], -1]}"
      )
      .unwrap(),
      "{10/(3*E^5) + 2/(3*E^2), 0}"
    );
  }

  #[test]
  fn moments() {
    clear_state();
    assert_eq!(
      interpret(
        "d = HyperexponentialDistribution[{1/3, 2/3}, {2, 5}]; \
         {Mean[d], Variance[d], StandardDeviation[d]}"
      )
      .unwrap(),
      "{3/10, 13/100, Sqrt[13]/10}"
    );
    clear_state();
    assert_eq!(
      interpret("Mean[HyperexponentialDistribution[{p1, p2}, {l1, l2}]]")
        .unwrap(),
      "p1/l1 + p2/l2"
    );
    // The 1-ULP float sum 0.3 + 0.7 is accepted as summing to 1.
    clear_state();
    assert_eq!(
      interpret("Mean[HyperexponentialDistribution[{0.3, 0.7}, {2., 5.}]]")
        .unwrap(),
      "0.29"
    );
  }

  #[test]
  fn validation_messages() {
    clear_state();
    let r = interpret_with_stdout(
      "PDF[HyperexponentialDistribution[{1/3, 1/3}, {2, 5}], x]",
    )
    .unwrap();
    assert!(r.warnings[0].contains(
      "HyperexponentialDistribution::vprobprm: The value {-, -} at \
       position 1 in HyperexponentialDistribution[{-, -}, {2, 5}] is \
       expected to be a list of non-negative numbers summing to 1.\n"
    ));

    // A numeric negative weight fires even next to symbolic ones.
    clear_state();
    let r = interpret_with_stdout(
      "PDF[HyperexponentialDistribution[{-1, p}, {2, 5}], x]",
    )
    .unwrap();
    assert!(r.warnings[0].contains("HyperexponentialDistribution::vprobprm"));

    clear_state();
    let r = interpret_with_stdout(
      "PDF[HyperexponentialDistribution[{1/2, 1/2}, {2, -5}], x]",
    )
    .unwrap();
    assert!(r.warnings[0].contains(
      "HyperexponentialDistribution::vrpos: The value {2, -5} at position 2"
    ));

    // Length mismatch fires before the rate check.
    clear_state();
    let r = interpret_with_stdout(
      "PDF[HyperexponentialDistribution[{1/2}, {2, -5}], x]",
    )
    .unwrap();
    assert!(r.warnings[0].contains(
      "HyperexponentialDistribution::eqln: The values {-} and {2, -5} at \
       positions 1 and 2 in HyperexponentialDistribution[{-}, {2, -5}] are"
    ));

    // Invalid constructors echo silently.
    clear_state();
    let r =
      interpret_with_stdout("HyperexponentialDistribution[{2, -1}, {2, 5}]")
        .unwrap();
    assert_eq!(r.warnings, [] as [std::string::String; 0]);
  }
}

// VonMisesDistribution: only the PDF and Mean have closed forms in
// wolframscript — CDF, Variance, and StandardDeviation stay unevaluated
// even for numeric parameters. Verified against wolframscript.
mod von_mises_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    clear_state();
    assert_eq!(
      interpret("PDF[VonMisesDistribution[2, 3], x]").unwrap(),
      "Piecewise[{{E^(3*Cos[2 - x])/(2*Pi*BesselI[0, 3]), \
        2 - Pi <= x <= 2 + Pi}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[VonMisesDistribution[m, k], x]").unwrap(),
      "Piecewise[{{E^(k*Cos[m - x])/(2*Pi*BesselI[0, k]), \
        m - Pi <= x <= m + Pi}}, 0]"
    );
    // Float parameters fold the normalizing constant and the support
    // bounds numerically.
    clear_state();
    assert_eq!(
      interpret("PDF[VonMisesDistribution[0.5, 2.], x]").unwrap(),
      "Piecewise[{{0.06981749835322985*E^(2.*Cos[0.5 - x]), \
        -2.641592653589793 <= x <= 3.641592653589793}}, 0]"
    );
    // Outside the support the density is 0.
    clear_state();
    assert_eq!(
      interpret("PDF[VonMisesDistribution[2, 3], 8]").unwrap(),
      "0"
    );
  }

  #[test]
  fn only_mean_has_a_closed_form() {
    clear_state();
    assert_eq!(
      interpret(
        "{Mean[VonMisesDistribution[m, k]], Mean[VonMisesDistribution[0.5, 2.]]}"
      )
      .unwrap(),
      "{m, 0.5}"
    );
    clear_state();
    assert_eq!(
      interpret("CDF[VonMisesDistribution[m, k], x]").unwrap(),
      "CDF[VonMisesDistribution[m, k], x]"
    );
    clear_state();
    assert_eq!(
      interpret("Variance[VonMisesDistribution[2, 3]]").unwrap(),
      "Variance[VonMisesDistribution[2, 3]]"
    );
    clear_state();
    assert_eq!(
      interpret("StandardDeviation[VonMisesDistribution[2, 3]]").unwrap(),
      "StandardDeviation[VonMisesDistribution[2, 3]]"
    );
  }

  #[test]
  fn validation_messages() {
    clear_state();
    let r =
      interpret_with_stdout("PDF[VonMisesDistribution[2, -1], x]").unwrap();
    assert_eq!(r.result, "PDF[VonMisesDistribution[2, -1], x]");
    assert!(r.warnings[0].contains(
      "VonMisesDistribution::nnegprm: Parameter -1 at position 2 in \
       VonMisesDistribution[2, -1] is expected to be non-negative."
    ));

    clear_state();
    let r = interpret_with_stdout("PDF[VonMisesDistribution[2], x]").unwrap();
    assert!(r.warnings[0].contains(
      "VonMisesDistribution::argr: VonMisesDistribution called with 1 \
       argument; 2 arguments are expected."
    ));

    clear_state();
    let r = interpret_with_stdout("VonMisesDistribution[2, -1]").unwrap();
    assert_eq!(r.warnings, [] as [std::string::String; 0]);
  }
}

// BeniniDistribution: log-quadratic hazard on [σ, ∞). Numeric α uses
// the split σ^α x^(-α) form, symbolic α keeps the full exponential;
// moments follow wolframscript's Erfc templates. Verified against
// wolframscript.
mod benini_distribution {
  use super::*;

  #[test]
  fn pdf_and_cdf() {
    clear_state();
    assert_eq!(
      interpret("PDF[BeniniDistribution[3, 2, 7], x]").unwrap(),
      "Piecewise[{{(343*(3/x + (4*Log[x/7])/x))/(E^(2*Log[x/7]^2)*x^3), \
        x >= 7}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("CDF[BeniniDistribution[3, 2, 7], x]").unwrap(),
      "Piecewise[{{1 - 343/(E^(2*Log[x/7]^2)*x^3), x >= 7}}, 0]"
    );
    // Fractional α: σ^α and x^(-α) render as radicals.
    clear_state();
    assert_eq!(
      interpret("PDF[BeniniDistribution[1/2, 1, 2], x]").unwrap(),
      "Piecewise[{{(Sqrt[2]*(1/(2*x) + (2*Log[x/2])/x))/(E^Log[x/2]^2*\
Sqrt[x]), x >= 2}}, 0]"
    );
    // Symbolic parameters keep the unsplit exponential form.
    clear_state();
    assert_eq!(
      interpret("PDF[BeniniDistribution[a, b, s], x]").unwrap(),
      "Piecewise[{{E^(-(a*Log[x/s]) - b*Log[x/s]^2)*\
(a/x + (2*b*Log[x/s])/x), x >= s}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("CDF[BeniniDistribution[a, b, s], x]").unwrap(),
      "Piecewise[{{1 - E^(-(a*Log[x/s]) - b*Log[x/s]^2), x >= s}}, 0]"
    );
    // Float parameters fold; below the support the density is 0.
    clear_state();
    assert_eq!(
      interpret("PDF[BeniniDistribution[0.5, 1., 2.], x]").unwrap(),
      "Piecewise[{{(1.4142135623730951*(0.5/x + (2.*Log[0.5*x])/x))/\
(E^(1.*Log[0.5*x]^2)*x^0.5), x >= 2.}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[BeniniDistribution[3, 2, 7], 5]").unwrap(),
      "0"
    );
  }

  #[test]
  fn moments() {
    clear_state();
    assert_eq!(
      interpret("Mean[BeniniDistribution[3, 2, 7]]").unwrap(),
      "7 + (7*Sqrt[(E*Pi)/2]*Erfc[1/Sqrt[2]])/2"
    );
    clear_state();
    assert_eq!(
      interpret("Mean[BeniniDistribution[1, 2, 3]]").unwrap(),
      "3 + (3*Sqrt[Pi/2])/2"
    );
    clear_state();
    assert_eq!(
      interpret("Variance[BeniniDistribution[2, 3, 5]]").unwrap(),
      "(25*Sqrt[Pi]*(4*Sqrt[3] - 4*Sqrt[3]*E^(1/12)*Erfc[1/(2*Sqrt[3])] - \
        E^(1/6)*Sqrt[Pi]*Erfc[1/(2*Sqrt[3])]^2))/12"
    );
    // The general symbolic templates.
    clear_state();
    assert_eq!(
      interpret("Mean[BeniniDistribution[a, b, s]]").unwrap(),
      "s + (E^((-1 + a)^2/(4*b))*Sqrt[Pi]*s*Erfc[(-1 + a)/(2*Sqrt[b])])/\
(2*Sqrt[b])"
    );
    clear_state();
    assert_eq!(
      interpret("Variance[BeniniDistribution[a, b, s]]").unwrap(),
      "(Sqrt[Pi]*s^2*(4*Sqrt[b]*E^((-2 + a)^2/(4*b))*Erfc[(-2 + a)/\
(2*Sqrt[b])] - 4*Sqrt[b]*E^((-1 + a)^2/(4*b))*Erfc[(-1 + a)/(2*Sqrt[b])] - \
E^((-1 + a)^2/(2*b))*Sqrt[Pi]*Erfc[(-1 + a)/(2*Sqrt[b])]^2))/(4*b)"
    );
    clear_state();
    assert_eq!(
      interpret("Mean[BeniniDistribution[0.5, 1., 2.]]").unwrap(),
      "4.408130900895511"
    );
  }

  #[test]
  fn validation_messages() {
    clear_state();
    let r =
      interpret_with_stdout("PDF[BeniniDistribution[-1, 2, 3], x]").unwrap();
    assert!(r.warnings[0].contains(
      "BeniniDistribution::nnegprm: Parameter -1 at position 1 in \
       BeniniDistribution[-1, 2, 3] is expected to be non-negative."
    ));

    clear_state();
    let r =
      interpret_with_stdout("PDF[BeniniDistribution[2, 1, -3], x]").unwrap();
    assert!(r.warnings[0].contains(
      "BeniniDistribution::posprm: Parameter -3 at position 3 in \
       BeniniDistribution[2, 1, -3] is expected to be positive."
    ));

    clear_state();
    let r = interpret_with_stdout("PDF[BeniniDistribution[2, 1], x]").unwrap();
    assert!(r.warnings[0].contains(
      "BeniniDistribution::argrx: BeniniDistribution called with 2 \
       arguments; 3 arguments are expected."
    ));
  }
}

// HotellingTSquareDistribution: scaled F distribution. Numeric
// parameters collapse to wolframscript's rational/radical forms
// (nested ((m+x)^-1)^(k/2) powers for odd p); moments are conditional
// with Indeterminate outside the existence region. Verified against
// wolframscript.
mod hotelling_t_square_distribution {
  use super::*;

  #[test]
  fn pdf_and_cdf() {
    clear_state();
    assert_eq!(
      interpret("PDF[HotellingTSquareDistribution[2, 5], x]").unwrap(),
      "Piecewise[{{50/(5 + x)^3, x > 0}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("CDF[HotellingTSquareDistribution[2, 5], x]").unwrap(),
      "Piecewise[{{1 - (1 - (4*x)/(5*(4 + (4*x)/5)))^2, x > 0}}, 0]"
    );
    // Odd p keeps the nested half-integer power.
    clear_state();
    assert_eq!(
      interpret("PDF[HotellingTSquareDistribution[3, 4], x]").unwrap(),
      "Piecewise[{{6*Sqrt[x]*((4 + x)^(-1))^(5/2), x > 0}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("CDF[HotellingTSquareDistribution[3, 4], x]").unwrap(),
      "Piecewise[{{(x/(2 + x/2))^(3/2)/(2*Sqrt[2]), x > 0}}, 0]"
    );
    // Symbolic parameters keep the Beta / BetaRegularized templates.
    clear_state();
    assert_eq!(
      interpret("PDF[HotellingTSquareDistribution[p, m], x]").unwrap(),
      "Piecewise[{{((x/m)^(p/2)*(m/(m + x))^((1 + m)/2))/\
(x*Beta[p/2, (1 + m - p)/2]), x > 0}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("CDF[HotellingTSquareDistribution[p, m], x]").unwrap(),
      "Piecewise[{{BetaRegularized[((1 + m - p)*x)/(m*(1 + m - p + \
((1 + m - p)*x)/m)), p/2, (1 + m - p)/2], x > 0}}, 0]"
    );
    // Integer-valued float parameters keep an exact-valued coefficient.
    clear_state();
    assert_eq!(
      interpret("PDF[HotellingTSquareDistribution[2., 5.], x]").unwrap(),
      "Piecewise[{{50.*((5. + x)^(-1))^3., x > 0}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("CDF[HotellingTSquareDistribution[2., 5.], x]").unwrap(),
      "Piecewise[{{1. - (1 - (0.8*x)/(4. + 0.8*x))^2., x > 0}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[HotellingTSquareDistribution[2, 5], 3]").unwrap(),
      "25/256"
    );
  }

  #[test]
  fn conditional_moments() {
    // No spurious Power::infy at existence boundaries.
    clear_state();
    let r = interpret_with_stdout(
      "{Mean[HotellingTSquareDistribution[2, 5]], \
        Variance[HotellingTSquareDistribution[2, 5]], \
        Mean[HotellingTSquareDistribution[3, 4]], \
        Variance[HotellingTSquareDistribution[2, 9]]}",
    )
    .unwrap();
    assert_eq!(r.result, "{5, Indeterminate, Indeterminate, 18}");
    assert_eq!(r.warnings, [] as [std::string::String; 0]);

    clear_state();
    assert_eq!(
      interpret("Mean[HotellingTSquareDistribution[p, m]]").unwrap(),
      "Piecewise[{{(m*p)/(-1 + m - p), -1 + m - p > 0}}, Indeterminate]"
    );
    clear_state();
    assert_eq!(
      interpret("Variance[HotellingTSquareDistribution[p, m]]").unwrap(),
      "Piecewise[{{(2*(-1 + m)*m^2*p)/((-3 + m - p)*(1 - m + p)^2), \
        m > 3 + p}}, Indeterminate]"
    );
  }

  #[test]
  fn validation_messages() {
    clear_state();
    let r =
      interpret_with_stdout("PDF[HotellingTSquareDistribution[-1, 5], x]")
        .unwrap();
    assert!(r.warnings[0].contains(
      "HotellingTSquareDistribution::posprm: Parameter -1 at position 1 in \
       HotellingTSquareDistribution[-1, 5] is expected to be positive."
    ));

    clear_state();
    let r =
      interpret_with_stdout("PDF[HotellingTSquareDistribution[2], x]").unwrap();
    assert!(r.warnings[0].contains(
      "HotellingTSquareDistribution::argr: HotellingTSquareDistribution \
       called with 1 argument; 2 arguments are expected."
    ));
  }
}

// BetaRegularized expands for float a == 1. / b == 1. like exact
// (wolframscript: 1. - (1 - z)^2.).
mod beta_regularized_float_expansion {
  use super::*;

  #[test]
  fn float_unit_parameters_expand() {
    clear_state();
    assert_eq!(
      interpret("BetaRegularized[z, 1., 2.]").unwrap(),
      "1. - (1 - z)^2."
    );
    // Exact non-unit parameters stay unevaluated, like wolframscript.
    clear_state();
    assert_eq!(
      interpret("BetaRegularized[z, 2., 3.]").unwrap(),
      "BetaRegularized[z, 2., 3.]"
    );
  }
}

// TukeyLambdaDistribution: quantile-defined; wolframscript has closed
// forms only for λ in {0, 1/2, 1, 2, -1} (exact or float) and this
// implementation mirrors exactly that set (λ = 3 gives Root objects in
// WS and stays unevaluated here; other λ are unevaluated in both).
mod tukey_lambda_distribution {
  use super::*;

  #[test]
  fn special_lambda_pdfs() {
    clear_state();
    assert_eq!(
      interpret("PDF[TukeyLambdaDistribution[0], x]").unwrap(),
      "1/(E^x*(1 + E^(-x))^2)"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[TukeyLambdaDistribution[1/2], x]").unwrap(),
      "Piecewise[{{(1 - x^2/4)/(2*Sqrt[2 - x^2/4]), -2 <= x <= 2}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret(
        "{PDF[TukeyLambdaDistribution[1], x], \
          PDF[TukeyLambdaDistribution[2], x]}"
      )
      .unwrap(),
      "{Piecewise[{{1/2, -1 <= x <= 1}}, 0], \
        Piecewise[{{1, -1/2 <= x <= 1/2}}, 0]}"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[TukeyLambdaDistribution[-1], x]").unwrap(),
      "Piecewise[{{(1 - 1/Sqrt[1 + x^2/4])/x^2, x != 0}}, 1/8]"
    );
    // Float λ folds coefficients but keeps exact support bounds.
    clear_state();
    assert_eq!(
      interpret("PDF[TukeyLambdaDistribution[0.5], x]").unwrap(),
      "Piecewise[{{(1 - 0.25*x^2)/(2*Sqrt[2 - 0.25*x^2]), -2 <= x <= 2}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret(
        "{PDF[TukeyLambdaDistribution[1.], x], \
          PDF[TukeyLambdaDistribution[2.], x]}"
      )
      .unwrap(),
      "{Piecewise[{{0.5, -1 <= x <= 1}}, 0], \
        Piecewise[{{1., -1/2 <= x <= 1/2}}, 0]}"
    );
    // Other λ stay unevaluated (λ = 3 is Root-valued in wolframscript).
    clear_state();
    assert_eq!(
      interpret("PDF[TukeyLambdaDistribution[1/3], x]").unwrap(),
      "PDF[TukeyLambdaDistribution[1/3], x]"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[TukeyLambdaDistribution[1/2], 1]").unwrap(),
      "3/(4*Sqrt[7])"
    );
  }

  #[test]
  fn cdfs_and_location_scale() {
    clear_state();
    assert_eq!(
      interpret("CDF[TukeyLambdaDistribution[0], x]").unwrap(),
      "(1 + E^(-x))^(-1)"
    );
    clear_state();
    assert_eq!(
      interpret(
        "{CDF[TukeyLambdaDistribution[1], x], \
          CDF[TukeyLambdaDistribution[-1], x]}"
      )
      .unwrap(),
      "{Piecewise[{{(1 + x)/2, -1 <= x <= 1}, {0, x < -1}}, 1], \
        Piecewise[{{(-2 + x + Sqrt[4 + x^2])/(2*x), x != 0}}, 1/2]}"
    );
    // Location-scale: values substitute (x-μ)/σ, the PDF Piecewise is
    // divided by σ, and conditions keep the raw substituted variable.
    clear_state();
    assert_eq!(
      interpret("PDF[TukeyLambdaDistribution[1/2, 3, 2], x]").unwrap(),
      "Piecewise[{{(1 - (-3 + x)^2/16)/(2*Sqrt[2 - (-3 + x)^2/16]), \
        -2 <= (-3 + x)/2 <= 2}}, 0]/2"
    );
    clear_state();
    assert_eq!(
      interpret("CDF[TukeyLambdaDistribution[1/2, 3, 2], x]").unwrap(),
      "Piecewise[{{(4 + (Sqrt[8 - (-3 + x)^2/4]*(-3 + x))/2)/8, \
        -2 <= (-3 + x)/2 <= 2}, {0, (-3 + x)/2 < -2}}, 1]"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[TukeyLambdaDistribution[0, 3, 2], x]").unwrap(),
      "E^((3 - x)/2)/(2*(1 + E^((3 - x)/2))^2)"
    );
  }

  #[test]
  fn moments() {
    clear_state();
    assert_eq!(
      interpret(
        "{Mean[TukeyLambdaDistribution[1/2]], \
          Variance[TukeyLambdaDistribution[1/2]], \
          Variance[TukeyLambdaDistribution[0]], \
          Variance[TukeyLambdaDistribution[3]], \
          Mean[TukeyLambdaDistribution[1/2, 3, 2]]}"
      )
      .unwrap(),
      "{0, 2*(2 - Pi/2), Pi^2/3, 19/630, 3}"
    );
    clear_state();
    assert_eq!(
      interpret("Mean[TukeyLambdaDistribution[l]]").unwrap(),
      "Piecewise[{{0, l > -1}}, Indeterminate]"
    );
  }

  #[test]
  fn arity_message() {
    clear_state();
    let r =
      interpret_with_stdout("PDF[TukeyLambdaDistribution[1, 2], x]").unwrap();
    assert_eq!(r.result, "PDF[TukeyLambdaDistribution[1, 2], x]");
    assert!(r.warnings[0].contains(
      "TukeyLambdaDistribution::argt: TukeyLambdaDistribution called with \
       2 arguments; 1 or 3 arguments are expected."
    ));
  }
}

// TsallisQGaussianDistribution: numeric exact q selects its branch
// (Gaussian at q == 1, full-support power law for 1 < q < 3, compact
// support for q < 1); the numeric collapses match wolframscript
// byte-exact (including 1/(2 Pi ...) radical extraction). Float
// parameters and numeric CDFs with q != 1 are deliberately unevaluated
// (WS float artifacts / per-q 2F1 collapses are not reproduced).
mod tsallis_q_gaussian_distribution {
  use super::*;

  #[test]
  fn pdf_branches() {
    clear_state();
    assert_eq!(
      interpret("PDF[TsallisQGaussianDistribution[0, 2, 1], x]").unwrap(),
      "1/(2*E^(x^2/8)*Sqrt[2*Pi])"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[TsallisQGaussianDistribution[0, 2, 3/2], x]").unwrap(),
      "1/(2*Pi*(1 + x^2/16)^2)"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[TsallisQGaussianDistribution[1, 3, 1/2], x]").unwrap(),
      "Piecewise[{{(5*(1 - (1 - x)^2/36)^2)/32, -1 <= (-1 + x)/6 <= 1}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[TsallisQGaussianDistribution[0, 1, 0], x]").unwrap(),
      "Piecewise[{{(3*(1 - x^2/2))/(4*Sqrt[2]), -1 <= x/Sqrt[2] <= 1}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[TsallisQGaussianDistribution[0, 2, 3/2], 4]").unwrap(),
      "1/(8*Pi)"
    );
  }

  #[test]
  fn cdf_gaussian_case_only() {
    clear_state();
    assert_eq!(
      interpret("CDF[TsallisQGaussianDistribution[0, 2, 1], x]").unwrap(),
      "(1 + Erf[x/(2*Sqrt[2])])/2"
    );
    // Other numeric q have per-q hypergeometric collapses in WS and stay
    // unevaluated here.
    clear_state();
    assert_eq!(
      interpret("CDF[TsallisQGaussianDistribution[0, 2, 3/2], x]").unwrap(),
      "CDF[TsallisQGaussianDistribution[0, 2, 3/2], x]"
    );
  }

  #[test]
  fn moments() {
    clear_state();
    assert_eq!(
      interpret(
        "{Mean[TsallisQGaussianDistribution[0, 2, 3/2]], \
          Variance[TsallisQGaussianDistribution[0, 2, 3/2]], \
          Variance[TsallisQGaussianDistribution[0, 2, 17/10]], \
          Variance[TsallisQGaussianDistribution[0, 2, 5/3]], \
          Mean[TsallisQGaussianDistribution[0, 2, 5/2]], \
          Variance[TsallisQGaussianDistribution[0, 2, 5/2]]}"
      )
      .unwrap(),
      "{0, 16, Infinity, Infinity, Indeterminate, Indeterminate}"
    );
    clear_state();
    assert_eq!(
      interpret("Mean[TsallisQGaussianDistribution[m, b, q]]").unwrap(),
      "Piecewise[{{m, q < 2}}, Indeterminate]"
    );
    // The Infinity band renders as an Inequality chain.
    clear_state();
    assert_eq!(
      interpret("Variance[TsallisQGaussianDistribution[m, b, q]]").unwrap(),
      "Piecewise[{{(2*b^2)/(5 - 3*q), q < 5/3}, \
        {Infinity, Inequality[5/3, LessEqual, q, Less, 2]}}, Indeterminate]"
    );
  }

  #[test]
  fn validation_messages() {
    clear_state();
    let r =
      interpret_with_stdout("PDF[TsallisQGaussianDistribution[0, 2, 3], x]")
        .unwrap();
    assert!(r.warnings[0].contains(
      "TsallisQGaussianDistribution::lss: Parameter 3 at position 3 in \
       TsallisQGaussianDistribution[0, 2, 3] is expected to be less than 3."
    ));

    clear_state();
    let r =
      interpret_with_stdout("PDF[TsallisQGaussianDistribution[0, -2, 3/2], x]")
        .unwrap();
    assert!(r.warnings[0].contains(
      "TsallisQGaussianDistribution::posprm: Parameter -2 at position 2"
    ));

    clear_state();
    let r =
      interpret_with_stdout("PDF[TsallisQGaussianDistribution[2, 3/2], x]")
        .unwrap();
    assert!(r.warnings[0].contains(
      "TsallisQGaussianDistribution::argrx: TsallisQGaussianDistribution \
       called with 2 arguments; 3 arguments are expected."
    ));
  }
}

// Denominator radical products of named constants merge and extract
// perfect squares: 1/(Sqrt[Pi] Sqrt[4 Pi]) is 1/(2 Pi) in wolframscript.
// Numerator products keep the coefficient-folding route (Sqrt[2/Pi]).
mod denominator_radical_extraction {
  use super::*;

  #[test]
  fn reciprocal_radicals_merge() {
    clear_state();
    assert_eq!(interpret("1/(Sqrt[Pi]*Sqrt[4*Pi])").unwrap(), "1/(2*Pi)");
    clear_state();
    assert_eq!(interpret("Sqrt[2]*Sqrt[2*Pi]").unwrap(), "2*Sqrt[Pi]");
  }
}

// VarianceGammaDistribution: Bessel-type distribution with a
// three-branch PDF (default Infinity — the x == μ density diverges for
// λ <= 1/2). Integer λ collapses the half-integer BesselK for x > μ;
// exact-numeric-argument BesselK calls stay unevaluated like
// wolframscript. (The x < μ integer-λ branch is value-correct but
// form-diverges via the known Sqrt-product-split gap.)
mod variance_gamma_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    // The symbolic template matches wolframscript byte-exact.
    clear_state();
    assert_eq!(
      interpret("PDF[VarianceGammaDistribution[l, a, b, m], x]").unwrap(),
      "Piecewise[{{(2^(1/2 - l)*a^(1/2 - l)*((a - b)*(a + b))^l*\
E^(b*(-m + x))*(-m + x)^(-1/2 + l)*BesselK[-1/2 + l, a*(-m + x)])/\
(Sqrt[Pi]*Gamma[l]), x > m}, {(2^(1/2 - l)*a^(1/2 - l)*\
((a - b)*(a + b))^l*E^(b*(-m + x))*(m - x)^(-1/2 + l)*\
BesselK[-1/2 + l, a*(m - x)])/(Sqrt[Pi]*Gamma[l]), x < m}, \
{(a^(1 - 2*l)*((a - b)*(a + b))^l*Gamma[-1/2 + l])/(2*Sqrt[Pi]*Gamma[l]), \
x == m && l > 1/2}}, Infinity]"
    );
    // λ = 1 collapses the upper branch to an elementary form; the point
    // value becomes the Piecewise default.
    clear_state();
    assert_eq!(
      interpret("PDF[VarianceGammaDistribution[1, 3, 1, 0], x]")
        .unwrap()
        .split(", x > 0")
        .next()
        .unwrap(),
      "Piecewise[{{4/(3*E^(2*x))"
    );
    // λ = 1/2 keeps BesselK[0, ...] and the default is Infinity.
    clear_state();
    assert_eq!(
      interpret("PDF[VarianceGammaDistribution[1/2, 3, 1, 0], x]").unwrap(),
      "Piecewise[{{(2*Sqrt[2]*E^x*BesselK[0, 3*x])/Pi, x > 0}, \
        {(2*Sqrt[2]*E^x*BesselK[0, -3*x])/Pi, x < 0}}, Infinity]"
    );
    // Exact numeric points keep half-integer BesselK unevaluated.
    clear_state();
    assert_eq!(
      interpret(
        "{PDF[VarianceGammaDistribution[2, 3, 1, 0], 2], \
          PDF[VarianceGammaDistribution[1, 3, 1, 0], -2]}"
      )
      .unwrap(),
      "{(64*E^2*BesselK[3/2, 6])/(3*Sqrt[3*Pi]), \
        (8*BesselK[1/2, 6])/(E^2*Sqrt[3*Pi])}"
    );
  }

  #[test]
  fn moments() {
    clear_state();
    assert_eq!(
      interpret(
        "{Mean[VarianceGammaDistribution[l, a, b, m]], \
          Variance[VarianceGammaDistribution[l, a, b, m]]}"
      )
      .unwrap(),
      "{(2*b*l)/((a - b)*(a + b)) + m, \
        (2*(a^2 + b^2)*l)/((a - b)^2*(a + b)^2)}"
    );
    clear_state();
    assert_eq!(
      interpret(
        "{Mean[VarianceGammaDistribution[2, 3, 1, 0]], \
          Variance[VarianceGammaDistribution[2, 3, 1, 0]], \
          Mean[VarianceGammaDistribution[2, 3, 1, 5]]}"
      )
      .unwrap(),
      "{1/2, 5/8, 11/2}"
    );
  }

  #[test]
  fn validation_messages() {
    // |β| >= α is rejected by the joint parameter check.
    clear_state();
    let r =
      interpret_with_stdout("PDF[VarianceGammaDistribution[2, 1, 3, 0], x]")
        .unwrap();
    assert!(r.warnings[0].contains(
      "VarianceGammaDistribution::bprm: The parameters of distribution \
       VarianceGammaDistribution[2, 1, 3, 0] are not valid. Use \
       DistributionParameterAssumptions to obtain the parameter assumptions."
    ));

    clear_state();
    let r =
      interpret_with_stdout("PDF[VarianceGammaDistribution[-2, 3, 1, 0], x]")
        .unwrap();
    assert!(r.warnings[0].contains(
      "VarianceGammaDistribution::posprm: Parameter -2 at position 1"
    ));

    clear_state();
    let r = interpret_with_stdout("PDF[VarianceGammaDistribution[2, 3, 1], x]")
      .unwrap();
    assert!(r.warnings[0].contains(
      "VarianceGammaDistribution::argrx: VarianceGammaDistribution called \
       with 3 arguments; 4 arguments are expected."
    ));
  }
}

// Half-integer Bessel functions expand only for arguments containing
// free symbols; exact numeric arguments (including Pi) stay unevaluated
// as in wolframscript.
mod bessel_half_integer_numeric_args {
  use super::*;

  #[test]
  fn exact_numeric_arguments_stay_unevaluated() {
    clear_state();
    assert_eq!(
      interpret(
        "{BesselK[3/2, 6], BesselI[3/2, 6], BesselJ[3/2, 6], \
          BesselY[3/2, 6], BesselK[1/2, Pi], BesselK[3/2, 2/3]}"
      )
      .unwrap(),
      "{BesselK[3/2, 6], BesselI[3/2, 6], BesselJ[3/2, 6], \
        BesselY[3/2, 6], BesselK[1/2, Pi], BesselK[3/2, 2/3]}"
    );
    // Symbolic arguments still expand.
    clear_state();
    assert_eq!(
      interpret("BesselK[3/2, 3*x]").unwrap(),
      "(Sqrt[Pi/6]*(1 + 1/(3*x)))/(E^(3*x)*Sqrt[x])"
    );
  }
}

// HoytDistribution: Nakagami-q fading distribution with BesselI PDF and
// EllipticE moments. CDF needs MarcumQ and stays unevaluated. Verified
// against wolframscript.
mod hoyt_distribution {
  use super::*;

  #[test]
  fn pdf_forms() {
    clear_state();
    assert_eq!(
      interpret("PDF[HoytDistribution[q, w], x]").unwrap(),
      "Piecewise[{{((1 + q^2)*x*BesselI[0, ((1 - q^4)*x^2)/(4*q^2*w)])/\
(E^(((1 + q^2)^2*x^2)/(4*q^2*w))*q*w), x > 0}}, 0]"
    );
    clear_state();
    assert_eq!(
      interpret("PDF[HoytDistribution[1/2, 2], x]").unwrap(),
      "Piecewise[{{(5*x*BesselI[0, (15*x^2)/32])/(4*E^((25*x^2)/32)), \
        x > 0}}, 0]"
    );
    // q = 1 collapses to the Rayleigh form.
    clear_state();
    assert_eq!(
      interpret("PDF[HoytDistribution[1, 2], x]").unwrap(),
      "Piecewise[{{x/E^(x^2/2), x > 0}}, 0]"
    );
    // Exact points keep BesselI unevaluated.
    clear_state();
    assert_eq!(
      interpret("PDF[HoytDistribution[1/2, 2], 1]").unwrap(),
      "(5*BesselI[0, 15/32])/(4*E^(25/32))"
    );
  }

  #[test]
  fn moments_and_cdf() {
    clear_state();
    assert_eq!(
      interpret("Mean[HoytDistribution[q, w]]").unwrap(),
      "Sqrt[2/Pi]*Sqrt[w/(1 + q^2)]*EllipticE[1 - q^2]"
    );
    clear_state();
    assert_eq!(
      interpret("Variance[HoytDistribution[q, w]]").unwrap(),
      "w*(1 - (2*EllipticE[1 - q^2]^2)/(Pi*(1 + q^2)))"
    );
    clear_state();
    assert_eq!(
      interpret("Variance[HoytDistribution[1/2, 2]]").unwrap(),
      "2*(1 - (8*EllipticE[3/4]^2)/(5*Pi))"
    );
    // CDF needs MarcumQ and stays unevaluated in Woxi.
    clear_state();
    assert_eq!(
      interpret("CDF[HoytDistribution[q, w], x]").unwrap(),
      "CDF[HoytDistribution[q, w], x]"
    );
  }

  #[test]
  fn validation_messages() {
    clear_state();
    let r = interpret_with_stdout("PDF[HoytDistribution[2, 2], x]").unwrap();
    assert!(r.warnings[0].contains(
      "HoytDistribution::pprobprm: Parameter 2 at position 1 in \
       HoytDistribution[2, 2] is expected to be positive and less than or \
       equal to 1."
    ));

    clear_state();
    let r = interpret_with_stdout("PDF[HoytDistribution[1/2, -2], x]").unwrap();
    assert!(
      r.warnings[0]
        .contains("HoytDistribution::posprm: Parameter -2 at position 2")
    );

    clear_state();
    let r = interpret_with_stdout("PDF[HoytDistribution[1/2], x]").unwrap();
    assert!(r.warnings[0].contains(
      "HoytDistribution::argr: HoytDistribution called with 1 argument; \
       2 arguments are expected."
    ));
  }
}

// CompoundPoissonDistribution[λ, dist]: Mean = λ E[X] and
// Variance = λ E[X²], delegating to the inner distribution's moments;
// the PDF stays unevaluated even in wolframscript. The univ message for
// non-distribution inner arguments replicates wolframscript's literal
// missing-template fallback.
mod compound_poisson_distribution {
  use super::*;

  #[test]
  fn moments_delegate() {
    clear_state();
    assert_eq!(
      interpret(
        "{Mean[CompoundPoissonDistribution[l, ExponentialDistribution[a]]], \
          Variance[CompoundPoissonDistribution[l, ExponentialDistribution[a]]]}"
      )
      .unwrap(),
      "{l/a, (2*l)/a^2}"
    );
    clear_state();
    assert_eq!(
      interpret(
        "{Mean[CompoundPoissonDistribution[2, GammaDistribution[3, 4]]], \
          Variance[CompoundPoissonDistribution[2, GammaDistribution[3, 4]]], \
          Mean[CompoundPoissonDistribution[2.5, PoissonDistribution[3]]]}"
      )
      .unwrap(),
      "{24, 384, 7.5}"
    );
    // Discrete and location-scale inner distributions.
    clear_state();
    assert_eq!(
      interpret(
        "{Variance[CompoundPoissonDistribution[l, PoissonDistribution[m]]], \
          Variance[CompoundPoissonDistribution[l, NormalDistribution[m, s]]]}"
      )
      .unwrap(),
      "{l*(m + m^2), l*(m^2 + s^2)}"
    );
    // No closed-form PDF.
    clear_state();
    assert_eq!(
      interpret(
        "PDF[CompoundPoissonDistribution[2, ExponentialDistribution[3]], x]"
      )
      .unwrap(),
      "PDF[CompoundPoissonDistribution[2, ExponentialDistribution[3]], x]"
    );
  }

  #[test]
  fn validation_messages() {
    clear_state();
    let r = interpret_with_stdout(
      "Mean[CompoundPoissonDistribution[-2, ExponentialDistribution[3]]]",
    )
    .unwrap();
    assert!(r.warnings[0].contains(
      "CompoundPoissonDistribution::posprm: Parameter -2 at position 1"
    ));

    // wolframscript's own message template is missing; the literal
    // fallback text matches.
    clear_state();
    let r =
      interpret_with_stdout("Mean[CompoundPoissonDistribution[2, 5]]").unwrap();
    assert!(r.warnings[0].contains(
      "CompoundPoissonDistribution::univ: -- Message text not found -- \
       (5) (2) (CompoundPoissonDistribution[2, 5])"
    ));

    clear_state();
    let r =
      interpret_with_stdout("Mean[CompoundPoissonDistribution[2]]").unwrap();
    assert!(r.warnings[0].contains(
      "CompoundPoissonDistribution::argr: CompoundPoissonDistribution \
       called with 1 argument; 2 arguments are expected."
    ));

    // Constructors echo silently.
    clear_state();
    let r = interpret_with_stdout(
      "CompoundPoissonDistribution[-2, ExponentialDistribution[3]]",
    )
    .unwrap();
    assert_eq!(r.warnings, [] as [std::string::String; 0]);
  }
}

// WakebyDistribution: quantile-defined 5-parameter distribution. The
// symbolic Quantile keeps wolframscript's ConditionalExpression +
// Piecewise wrapper; PDF/CDF stay unevaluated in both engines. (The
// symbolic Mean/Variance term ORDER diverges — known Plus-ordering gap
// — so tests pin the numeric forms.)
mod wakeby_distribution {
  use super::*;

  #[test]
  fn quantile_forms() {
    clear_state();
    assert_eq!(
      interpret("Quantile[WakebyDistribution[a, b, g, d, m], q]").unwrap(),
      "ConditionalExpression[Piecewise[{{m + (a*(1 - (1 - q)^b))/b - \
(g*(1 - (1 - q)^(-d)))/d, 0 < q < 1}, {m, q <= 0}}, Infinity], \
0 <= q <= 1]"
    );
    clear_state();
    assert_eq!(
      interpret(
        "{Quantile[WakebyDistribution[1, 2, 3, 1/2, 0], 1/2], \
          Quantile[WakebyDistribution[1, 2, 3, 1/2, 0], 0], \
          Quantile[WakebyDistribution[1, 2, 3, 1/2, 0], 1]}"
      )
      .unwrap(),
      "{3/8 - 6*(1 - Sqrt[2]), 0, Infinity}"
    );
    // No closed-form PDF/CDF.
    clear_state();
    assert_eq!(
      interpret("PDF[WakebyDistribution[a, b, g, d, m], x]").unwrap(),
      "PDF[WakebyDistribution[a, b, g, d, m], x]"
    );
  }

  #[test]
  fn moments() {
    clear_state();
    assert_eq!(
      interpret(
        "{Mean[WakebyDistribution[1, 2, 3, 1/2, 0]], \
          Variance[WakebyDistribution[1, 2, 3, 1/2, 0]], \
          Mean[WakebyDistribution[1, 2, 3, 2, 0]], \
          Mean[WakebyDistribution[0.5, 2., 3., 0.25, 1.]]}"
      )
      .unwrap(),
      "{19/3, Indeterminate, Indeterminate, 5.166666666666667}"
    );
  }

  #[test]
  fn validation_messages() {
    clear_state();
    let r = interpret_with_stdout(
      "Quantile[WakebyDistribution[-1, 2, 3, 1/2, 0], q]",
    )
    .unwrap();
    assert!(r.warnings[0].contains(
      "WakebyDistribution::posprm: Parameter -1 at position 1 in \
       WakebyDistribution[-1, 2, 3, -, 0] is expected to be positive."
    ));

    clear_state();
    let r = interpret_with_stdout(
      "Quantile[WakebyDistribution[1, 2, -3, 1/2, 0], q]",
    )
    .unwrap();
    assert!(
      r.warnings[0]
        .contains("WakebyDistribution::posprm: Parameter -3 at position 3")
    );

    clear_state();
    let r =
      interpret_with_stdout("Quantile[WakebyDistribution[1, 2, 3, 1/2], q]")
        .unwrap();
    assert!(r.warnings[0].contains(
      "WakebyDistribution::argrx: WakebyDistribution called with 4 \
       arguments; 5 arguments are expected."
    ));
  }
}

// TruncatedDistribution[{lo, hi}, dist] restricts a distribution to an
// interval and renormalizes. All values verified against wolframscript.
mod truncated_distribution {
  use super::*;

  const U: &str = "TruncatedDistribution[{1, 3}, UniformDistribution[{0, 4}]]";
  const HALF: &str =
    "TruncatedDistribution[{0, 2}, UniformDistribution[{0, 4}]]";

  #[test]
  fn pdf_renormalizes_inside_and_vanishes_outside() {
    // The base density 1/4 over a kept mass of 1/2 gives 1/2.
    assert_eq!(interpret(&format!("PDF[{U}, 2]")).unwrap(), "1/2");
    assert_eq!(interpret(&format!("PDF[{U}, 0]")).unwrap(), "0");
    assert_eq!(
      interpret("PDF[TruncatedDistribution[{0, 1}, NormalDistribution[]], 2]")
        .unwrap(),
      "0"
    );
  }

  #[test]
  fn cdf_runs_from_zero_to_one_across_the_interval() {
    assert_eq!(interpret(&format!("CDF[{U}, 2]")).unwrap(), "1/2");
    assert_eq!(interpret(&format!("CDF[{U}, 0]")).unwrap(), "0");
    assert_eq!(interpret(&format!("CDF[{U}, 5]")).unwrap(), "1");
  }

  #[test]
  fn quantile_maps_onto_the_base_scale() {
    assert_eq!(interpret(&format!("Quantile[{U}, 1/2]")).unwrap(), "2");
    assert_eq!(interpret(&format!("Quantile[{U}, 0]")).unwrap(), "1");
    assert_eq!(interpret(&format!("Quantile[{U}, 1]")).unwrap(), "3");
  }

  #[test]
  fn moments_come_from_the_renormalized_density() {
    // Uniform{0,4} kept on [0,2] is uniform on [0,2].
    assert_eq!(interpret(&format!("Mean[{HALF}]")).unwrap(), "1");
    assert_eq!(interpret(&format!("Variance[{HALF}]")).unwrap(), "1/3");
    assert_eq!(
      interpret(&format!("StandardDeviation[{HALF}]")).unwrap(),
      "1/Sqrt[3]"
    );
  }

  // A half-normal: the mean of a standard normal kept on [0, Infinity).
  #[test]
  fn a_continuous_base_integrates() {
    assert_eq!(
      interpret(
        "N[Mean[TruncatedDistribution[{0, Infinity}, NormalDistribution[]]]]"
      )
      .unwrap(),
      "0.7978845608028654"
    );
  }

  // Regression: `Expectation`/`NExpectation` used to abort with "unsupported
  // distribution TruncatedDistribution" whenever the base distribution had
  // no closed-form Mean/Variance registered (e.g. a Wolfram Demonstration's
  // `NExpectation[z, z \[Distributed] TruncatedDistribution[{x0, Infinity},
  // GompertzMakehamDistribution[...]]]`), because the lookup error aborted
  // the whole computation instead of falling through to the generic
  // symbolic/numerical paths. `Expectation[x, x ~ dist]` must always agree
  // with the already-tested `Mean[dist]` path.
  #[test]
  fn expectation_of_the_identity_matches_mean() {
    assert_eq!(
      interpret(&format!("Expectation[x, x \\[Distributed] {HALF}]")).unwrap(),
      interpret(&format!("Mean[{HALF}]")).unwrap()
    );
  }

  #[test]
  fn nexpectation_over_an_infinite_truncation_falls_through_to_quadrature() {
    // Same distribution as `a_continuous_base_integrates` (mean of a
    // standard normal kept on [0, Infinity)), but reached through
    // `NExpectation` instead of `Mean` — exercising the generic numerical
    // fallback rather than the closed-form truncated-moment path.
    let got = interpret(
      "NExpectation[x, x \\[Distributed] TruncatedDistribution[{0, Infinity}, \
       NormalDistribution[]]]",
    )
    .unwrap()
    .parse::<f64>()
    .unwrap();
    assert!((got - 0.7978845608028654).abs() < 1e-3, "got {got}");
  }

  // Rounded to dodge last-digit float noise in the normal CDF.
  #[test]
  fn a_normal_base_renormalizes_numerically() {
    assert_eq!(
      interpret(
        "Round[PDF[TruncatedDistribution[{0, 1}, NormalDistribution[]], 0.5], \
         10^-9]"
      )
      .unwrap(),
      "1031406901/1000000000"
    );
    assert_eq!(
      interpret(
        "Round[CDF[TruncatedDistribution[{0, 1}, NormalDistribution[]], 0.5], \
         10^-9]"
      )
      .unwrap(),
      "22436257/40000000"
    );
  }
}

// CensoredDistribution[{lo, hi}, dist] clamps values to an interval instead of
// discarding them, so the mass outside piles up on the endpoints. All values
// verified against wolframscript.
mod censored_distribution_values {
  use super::*;

  const C: &str = "CensoredDistribution[{1, 3}, UniformDistribution[{0, 4}]]";

  #[test]
  fn cdf_is_the_base_cdf_held_at_the_ends() {
    assert_eq!(interpret(&format!("CDF[{C}, 0]")).unwrap(), "0");
    // Inside the range nothing changes.
    assert_eq!(interpret(&format!("CDF[{C}, 1]")).unwrap(), "1/4");
    assert_eq!(interpret(&format!("CDF[{C}, 2]")).unwrap(), "1/2");
    // From the top of the range on, everything has accumulated.
    assert_eq!(interpret(&format!("CDF[{C}, 3]")).unwrap(), "1");
    assert_eq!(interpret(&format!("CDF[{C}, 5]")).unwrap(), "1");
    assert_eq!(
      interpret(
        "CDF[CensoredDistribution[{0, 2}, ExponentialDistribution[1]], 1]"
      )
      .unwrap(),
      "1 - E^(-1)"
    );
  }

  // The clamped variable has atoms at the endpoints, so it has no ordinary
  // density — wolframscript leaves PDF unevaluated too.
  #[test]
  fn pdf_stays_unevaluated() {
    assert_eq!(
      interpret(&format!("PDF[{C}, 2]")).unwrap(),
      "PDF[CensoredDistribution[{1, 3}, UniformDistribution[{0, 4}]], 2]"
    );
  }

  #[test]
  fn quantile_clamps_the_base_quantile() {
    assert_eq!(interpret(&format!("Quantile[{C}, 1/2]")).unwrap(), "2");
    // Below the range the base quantile clamps up to lo, and above it to hi.
    assert_eq!(interpret(&format!("Quantile[{C}, 1/8]")).unwrap(), "1");
    assert_eq!(interpret(&format!("Quantile[{C}, 7/8]")).unwrap(), "3");
    assert_eq!(interpret(&format!("Quantile[{C}, 0]")).unwrap(), "1");
    assert_eq!(interpret(&format!("Quantile[{C}, 1]")).unwrap(), "3");
  }

  // Each moment is the two endpoint atoms plus the base integral between them.
  #[test]
  fn moments_include_the_endpoint_atoms() {
    assert_eq!(interpret(&format!("Mean[{C}]")).unwrap(), "2");
    assert_eq!(interpret(&format!("Variance[{C}]")).unwrap(), "2/3");
    assert_eq!(
      interpret(&format!("StandardDeviation[{C}]")).unwrap(),
      "Sqrt[2/3]"
    );
    // One-sided censoring keeps the other end untouched.
    assert_eq!(
      interpret(
        "Mean[CensoredDistribution[{0, 2}, UniformDistribution[{0, 4}]]]"
      )
      .unwrap(),
      "3/2"
    );
    assert_eq!(
      interpret(
        "Variance[CensoredDistribution[{0, 2}, UniformDistribution[{0, 4}]]]"
      )
      .unwrap(),
      "5/12"
    );
  }
}

mod reliability_distribution {
  use super::*;

  const SETUP: &str = "ser = ReliabilityDistribution[x && y, {{x, \
    ExponentialDistribution[1]}, {y, ExponentialDistribution[2]}}]; \
    par = ReliabilityDistribution[x || y, {{x, ExponentialDistribution[1]}, \
    {y, ExponentialDistribution[2]}}];";

  fn with_setup(code: &str) -> String {
    interpret(&format!("{SETUP} ToString[{code}, InputForm]")).unwrap()
  }

  // The density is `-S'` off the breakpoints and 0 at them; it used to be
  // the `Indeterminate` that the derivative of a piecewise `S` has there.
  #[test]
  fn pdf_is_zero_at_the_origin() {
    assert_eq!(
      with_setup(
        "PDF[ReliabilityDistribution[x, {{x, ExponentialDistribution[1]}}], 0]"
      ),
      "0"
    );
    assert_eq!(with_setup("PDF[ser, 0]"), "0");
    assert_eq!(with_setup("PDF[ser, 0.]"), "0");
    assert_eq!(with_setup("PDF[par, 0]"), "0");
    assert_eq!(
      with_setup(
        "PDF[ReliabilityDistribution[x && y, {{x, WeibullDistribution[2, 1]}, \
         {y, ExponentialDistribution[1]}}], 0]"
      ),
      "0"
    );
    assert_eq!(with_setup("PDF[ser, 1/2]"), "3/E^(3/2)");
  }

  #[test]
  fn pdf_symbolic_forms() {
    assert_eq!(
      with_setup("PDF[ser, t]"),
      "Piecewise[{{3/E^(3*t), t > 0}}, 0]"
    );
    assert_eq!(
      with_setup("PDF[par, t]"),
      "Piecewise[{{(1 - E^(-2*t))/E^t + (2*(1 - E^(-t)))/E^(2*t), t > 0}}, 0]"
    );
    assert_eq!(
      with_setup(
        "PDF[ReliabilityDistribution[x && y, {{x, WeibullDistribution[2, 1]}, \
         {y, ExponentialDistribution[1]}}], t]"
      ),
      "Piecewise[{{-(E^(-t - t^2)*(-1 - 2*t)), t > 0}}, 0]"
    );
  }

  // The hazard is taken on each piece of the survival function, so at the
  // origin it is the value of the piece that holds there.
  #[test]
  fn hazard_function_at_and_from_the_origin() {
    assert_eq!(with_setup("HazardFunction[ser, 0]"), "3");
    assert_eq!(with_setup("HazardFunction[par, 0]"), "0");
    assert_eq!(
      with_setup("HazardFunction[ser, t]"),
      "Piecewise[{{3, t >= 0}}, 0]"
    );
    assert_eq!(
      with_setup(
        "HazardFunction[ReliabilityDistribution[x && y, {{x, \
         ExponentialDistribution[0.0004]}, {y, \
         ExponentialDistribution[0.0004]}}], t]"
      ),
      "Piecewise[{{0.0008, t >= 0}}, 0]"
    );
    let weibull = "ReliabilityDistribution[x && y, {{x, \
      WeibullDistribution[2, 1]}, {y, ExponentialDistribution[1]}}]";
    assert_eq!(with_setup(&format!("HazardFunction[{weibull}, 0]")), "1");
    assert_eq!(
      with_setup(&format!("HazardFunction[{weibull}, t]")),
      "Piecewise[{{1, t == 0}, {1 + 2*t, t > 0}}, 0]"
    );
  }

  #[test]
  fn series_system_survival_function() {
    // Two components in series (both must work): the system survives past
    // t exactly when both do, so S(t) is the product of their own survival
    // functions.
    assert_eq!(
      interpret(concat!(
        "SurvivalFunction[ReliabilityDistribution[",
        "Subscript[c, 1] && Subscript[c, 2], ",
        "{{Subscript[c, 1], ExponentialDistribution[a]}, ",
        "{Subscript[c, 2], ExponentialDistribution[b]}}], t]"
      ))
      .unwrap(),
      "Piecewise[{{E^(-(a*t)), t >= 0}}, 1]*Piecewise[{{E^(-(b*t)), t >= 0}}, 1]"
    );
  }

  #[test]
  fn series_system_mean_is_min_of_rates() {
    // The lifetime of a series system of two independent exponential
    // components is exponential with the summed rate, so its mean is
    // 1/(a+b).
    assert_eq!(
      interpret(concat!(
        "Mean[ReliabilityDistribution[",
        "Subscript[c, 1] && Subscript[c, 2], ",
        "{{Subscript[c, 1], ExponentialDistribution[a]}, ",
        "{Subscript[c, 2], ExponentialDistribution[b]}}]]"
      ))
      .unwrap(),
      "(a + b)^(-1)"
    );
  }

  #[test]
  fn parallel_system_mean_by_inclusion_exclusion() {
    // Two components in parallel (either can keep the system up): by
    // inclusion-exclusion, E[T] = 1/a + 1/b - 1/(a+b).
    assert_eq!(
      interpret(concat!(
        "Mean[ReliabilityDistribution[",
        "Subscript[c, 1] || Subscript[c, 2], ",
        "{{Subscript[c, 1], ExponentialDistribution[a]}, ",
        "{Subscript[c, 2], ExponentialDistribution[b]}}]]"
      ))
      .unwrap(),
      "a^(-1) + b^(-1) - (a + b)^(-1)"
    );
  }

  #[test]
  fn parallel_system_mean_numeric() {
    let result = interpret(concat!(
      "N[Mean[ReliabilityDistribution[",
      "Subscript[c, 1] || Subscript[c, 2], ",
      "{{Subscript[c, 1], ExponentialDistribution[1/2]}, ",
      "{Subscript[c, 2], ExponentialDistribution[1/3]}}]]]"
    ))
    .unwrap();
    let val: f64 = result.parse().unwrap();
    // 1/0.5 + 1/(1/3) - 1/(0.5+1/3) = 2 + 3 - 1.2 = 3.8
    assert!((val - 3.8).abs() < 1e-9);
  }

  #[test]
  fn single_component_matches_its_own_distribution() {
    // A one-component system is just that component's own distribution.
    assert_eq!(
      interpret(concat!(
        "SurvivalFunction[ReliabilityDistribution[Subscript[c, 1], ",
        "{{Subscript[c, 1], ExponentialDistribution[a]}}], t]"
      ))
      .unwrap(),
      "Piecewise[{{E^(-(a*t)), t >= 0}}, 1]"
    );
    assert_eq!(
      interpret(concat!(
        "CDF[ReliabilityDistribution[Subscript[c, 1], ",
        "{{Subscript[c, 1], ExponentialDistribution[a]}}], t]"
      ))
      .unwrap(),
      "1 - Piecewise[{{E^(-(a*t)), t >= 0}}, 1]"
    );
    assert_eq!(
      interpret(concat!(
        "Mean[ReliabilityDistribution[Subscript[c, 1], ",
        "{{Subscript[c, 1], ExponentialDistribution[a]}}]]"
      ))
      .unwrap(),
      "a^(-1)"
    );
  }

  #[test]
  fn hazard_function_numeric_matches_pdf_over_survival() {
    let result = interpret(concat!(
      "N[HazardFunction[ReliabilityDistribution[",
      "Subscript[c, 1] || Subscript[c, 2], ",
      "{{Subscript[c, 1], ExponentialDistribution[1/2]}, ",
      "{Subscript[c, 2], ExponentialDistribution[1/3]}}], 1]]"
    ))
    .unwrap();
    let val: f64 = result.parse().unwrap();
    // f(1)/S(1) worked out by hand from a e^-a + b e^-b - (a+b) e^-(a+b)
    // over e^-a + e^-b - e^-(a+b), a = 1/2, b = 1/3.
    assert!((val - 0.2025338).abs() < 1e-6);
  }

  #[test]
  fn two_out_of_three_majority_system_mean() {
    // A 2-out-of-3 system of identical-rate components: the classic
    // k-out-of-n result gives E[T] = (1/a)*(1/2 + 1/3) = 5/(6a).
    assert_eq!(
      interpret(concat!(
        "Mean[ReliabilityDistribution[",
        "(Subscript[c, 1] && Subscript[c, 2]) || ",
        "(Subscript[c, 1] && Subscript[c, 3]) || ",
        "(Subscript[c, 2] && Subscript[c, 3]), ",
        "{{Subscript[c, 1], ExponentialDistribution[a]}, ",
        "{Subscript[c, 2], ExponentialDistribution[a]}, ",
        "{Subscript[c, 3], ExponentialDistribution[a]}}]]"
      ))
      .unwrap(),
      "5/(6*a)"
    );
  }

  #[test]
  fn stays_symbolic_when_unapplied() {
    // The distribution object itself is inert, like every other
    // distribution constructor, and is not flagged as unimplemented.
    assert_eq!(
      interpret(concat!(
        "ReliabilityDistribution[Subscript[c, 1], ",
        "{{Subscript[c, 1], ExponentialDistribution[a]}}]"
      ))
      .unwrap(),
      "ReliabilityDistribution[Subscript[c, 1], \
       {{Subscript[c, 1], ExponentialDistribution[a]}}]"
    );
  }
}

mod noncentral_student_t_distribution {
  use super::*;

  fn real(code: &str) -> f64 {
    interpret(code).unwrap().parse().unwrap()
  }

  #[test]
  fn cdf_numeric() {
    assert!(
      (real("CDF[NoncentralStudentTDistribution[8, 3], 2.3]") - 0.25020).abs()
        < 1e-4
    );
    // Negative arguments use the reflected series.
    assert!(
      (real("CDF[NoncentralStudentTDistribution[5, 1.5], -1.]") - 0.00938)
        .abs()
        < 1e-4
    );
  }

  #[test]
  fn zero_noncentrality_is_student_t() {
    let a = real("CDF[NoncentralStudentTDistribution[3, 0], 1.]");
    let b = real("CDF[StudentTDistribution[3], 1.]");
    assert!((a - b).abs() < 1e-12);
  }

  #[test]
  fn pdf_numeric() {
    assert!(
      (real("PDF[NoncentralStudentTDistribution[8, 3], 2.3]")
        - 0.28774068556795)
        .abs()
        < 1e-9
    );
    assert!(
      (real("PDF[NoncentralStudentTDistribution[4, 1.2], 0]")
        - 0.18253209598498)
        .abs()
        < 1e-9
    );
  }

  #[test]
  fn symbolic_stays_unevaluated() {
    assert_eq!(
      interpret("CDF[NoncentralStudentTDistribution[n, d], x]").unwrap(),
      "CDF[NoncentralStudentTDistribution[n, d], x]"
    );
  }
}

mod custom_probability_distribution_moments {
  use super::*;

  #[test]
  fn continuous_mean_and_variance() {
    assert_eq!(
      interpret("Mean[ProbabilityDistribution[2 x, {x, 0, 1}]]").unwrap(),
      "2/3"
    );
    assert_eq!(
      interpret("Variance[ProbabilityDistribution[2 x, {x, 0, 1}]]").unwrap(),
      "1/18"
    );
    assert_eq!(
      interpret("StandardDeviation[ProbabilityDistribution[2 x, {x, 0, 1}]]")
        .unwrap(),
      "1/(3*Sqrt[2])"
    );
  }

  #[test]
  fn discrete_mean_and_variance() {
    assert_eq!(
      interpret(
        "Mean[ProbabilityDistribution[Piecewise[{{1/2, x == 1 || x == 2}}], {x, 1, 2, 1}]]"
      )
      .unwrap(),
      "3/2"
    );
  }

  #[test]
  fn disjoint_support_mean() {
    assert_eq!(
      interpret(
        "Mean[ProbabilityDistribution[Piecewise[{{1/2, 0 <= x <= 1 || 3 <= x <= 4}}, 0], {x, 0, 4}]]"
      )
      .unwrap(),
      "2"
    );
  }
}

mod weibull_gamma_random_variate {
  use super::*;

  #[test]
  fn dimension_list_and_positive_support() {
    assert_eq!(
      interpret(
        "s = RandomVariate[WeibullDistribution[2.3, 5.6], {4, 3}]; {Dimensions[s], Min[s] > 0}"
      )
      .unwrap(),
      "{{4, 3}, True}"
    );
    assert_eq!(
      interpret(
        "s = RandomReal[GammaDistribution[1.5, 2.0], {5, 2}]; {Dimensions[s], Min[s] > 0}"
      )
      .unwrap(),
      "{{5, 2}, True}"
    );
  }

  #[test]
  fn sample_means_match_distribution_means() {
    assert_eq!(
      interpret("Round[Mean[RandomVariate[GammaDistribution[2, 3], 20000]]]")
        .unwrap(),
      "6"
    );
    assert_eq!(
      interpret("Round[Mean[RandomVariate[WeibullDistribution[2, 3], 20000]]]")
        .unwrap(),
      "3"
    );
  }

  #[test]
  fn invalid_parameters_stay_unevaluated() {
    assert_eq!(
      interpret("RandomVariate[WeibullDistribution[-1, 2], 3]").unwrap(),
      "RandomVariate[WeibullDistribution[-1, 2], 3]"
    );
  }

  #[test]
  fn geometric_samples_are_non_negative_integers_with_right_mean() {
    assert_eq!(
      interpret(
        "s = RandomVariate[GeometricDistribution[0.25], 20000]; \
         {Min[s] >= 0, Round[Mean[s]]}"
      )
      .unwrap(),
      "{True, 3}"
    );
  }

  #[test]
  fn truncated_distribution_samples_stay_inside_bounds() {
    assert_eq!(
      interpret(
        "s = RandomVariate[TruncatedDistribution[{1, Infinity}, \
         GeometricDistribution[0.25]], 2000]; {Length[s], Min[s] >= 1}"
      )
      .unwrap(),
      "{2000, True}"
    );
    assert_eq!(
      interpret(
        "s = RandomVariate[TruncatedDistribution[{-1, 2}, \
         NormalDistribution[0, 1]], 500]; {Min[s] >= -1, Max[s] <= 2}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn overflowing_dimension_list_does_not_panic() {
    assert!(
      interpret("RandomVariate[NormalDistribution[], Range[40]]")
        .unwrap()
        .starts_with("RandomVariate[")
    );
  }
}

mod custom_probability_distribution_random_variate {
  use super::*;

  #[test]
  fn dimension_list_and_range() {
    assert_eq!(
      interpret(
        "d = ProbabilityDistribution[x^2, {x, 2, 9}]; s = RandomVariate[d, {3, 4}]; {Dimensions[s], Min[s] >= 2, Max[s] <= 9}"
      )
      .unwrap(),
      "{{3, 4}, True, True}"
    );
  }

  #[test]
  fn respects_disjoint_support() {
    assert_eq!(
      interpret(
        "s = RandomVariate[ProbabilityDistribution[Piecewise[{{1, 0 <= x <= 1 || 3 <= x <= 4}}, 0], {x, 0, 4}], 300]; AllTrue[s, 0 <= # <= 1 || 3 <= # <= 4 &]"
      )
      .unwrap(),
      "True"
    );
  }

  // A discrete support on an exact grid gives exact values.
  #[test]
  fn discrete_values() {
    assert_eq!(
      interpret(
        "Union[RandomVariate[ProbabilityDistribution[If[x == 1 || x == 3, 1/2, 0], {x, 1, 3, 2}], 200]]"
      )
      .unwrap(),
      "{1, 3}"
    );
    assert_eq!(
      interpret(
        "Head[RandomVariate[ProbabilityDistribution[1/3, {x, 1, 3, 1}]]]"
      )
      .unwrap(),
      "Integer"
    );
  }

  // wolframscript cannot sample a discrete mass given as a Piecewise of point
  // conditions (RandomVariate::noimp) and leaves the call.
  #[test]
  fn discrete_piecewise_of_points_is_not_sampled() {
    assert_eq!(
      interpret(
        "Quiet[Head[RandomVariate[ProbabilityDistribution[Piecewise[{{1/2, x == 1 || x == 3}}], {x, 1, 3, 2}]]]]"
      )
      .unwrap(),
      "RandomVariate"
    );
  }
}

mod mixture_distribution_random_variate {
  use super::*;

  #[test]
  fn count_and_support() {
    assert_eq!(
      interpret(
        "s = RandomVariate[MixtureDistribution[{1, 3}, {UniformDistribution[{0, 1}], UniformDistribution[{5, 6}]}], 500]; {Length[s], AllTrue[s, 0 <= # <= 1 || 5 <= # <= 6 &], Count[s, _?(# > 4 &)] > 250}"
      )
      .unwrap(),
      "{500, True, True}"
    );
  }

  #[test]
  fn single_draw_is_real() {
    assert_eq!(
      interpret(
        "Head[RandomVariate[MixtureDistribution[{1, 1}, {NormalDistribution[0, 1], UniformDistribution[]}]]]"
      )
      .unwrap(),
      "Real"
    );
  }
}

mod multidimensional_fourier {
  use super::*;

  /// The twiddle factors of a list whose length is no power of two are
  /// the roots of unity taken from the reduced angle, so the transform of
  /// real data is exactly conjugate-symmetric, as in Wolfram.
  #[test]
  fn fourier_of_real_odd_length_is_conjugate_symmetric() {
    assert_eq!(
      interpret("Fourier[{1, 2, 3, 4, 5}][[{2, 5}]]").unwrap(),
      "{-1.118033988749895 - 1.5388417685876266*I, \
       -1.118033988749895 + 1.5388417685876266*I}"
    );
    assert_eq!(
      interpret(
        "f = Fourier[{1., 4., 2., 8., 5., 7., 3.}]; \
         Table[f[[k]] === Conjugate[f[[9 - k]]], {k, 2, 7}]"
      )
      .unwrap(),
      "{True, True, True, True, True, True}"
    );
  }

  #[test]
  fn fourier_matrix() {
    assert_eq!(
      interpret("Fourier[{{1, 2}, {3, 4}}]").unwrap(),
      "{{5., -1.}, {-2., 0.}}"
    );
  }

  #[test]
  fn inverse_roundtrip_non_square() {
    assert_eq!(
      interpret("InverseFourier[Fourier[{{1, 2, 3}, {3, 4, 7}}]]").unwrap(),
      "{{1., 2., 3.}, {3., 4., 7.}}"
    );
  }

  #[test]
  fn ragged_array_is_rejected() {
    assert_eq!(
      interpret("Fourier[{{1, 2}, {3}}]").unwrap(),
      "Fourier[{{1, 2}, {3}}]"
    );
  }
}

mod log_normal_distribution_random_variate {
  use super::*;

  #[test]
  fn count_and_positive_support() {
    assert_eq!(
      interpret(
        "s = RandomVariate[LogNormalDistribution[0.5, 0.2], 50]; {Length[s], AllTrue[s, # > 0 &]}"
      )
      .unwrap(),
      "{50, True}"
    );
  }

  #[test]
  fn random_real_delegates_and_dimension_list() {
    assert_eq!(
      interpret("Dimensions[RandomReal[LogNormalDistribution[0, 1], {3, 4}]]")
        .unwrap(),
      "{3, 4}"
    );
  }

  #[test]
  fn single_sample_is_positive_real() {
    assert_eq!(
      interpret(
        "x = RandomVariate[LogNormalDistribution[1, 0.5]]; {Head[x], x > 0}"
      )
      .unwrap(),
      "{Real, True}"
    );
  }

  #[test]
  fn mean_of_samples_is_near_theory() {
    assert_eq!(
      interpret(
        "Abs[Mean[RandomVariate[LogNormalDistribution[0, 0.3], 4000]] - Exp[0.045]] < 0.05"
      )
      .unwrap(),
      "True"
    );
  }
}

mod skew_normal_distribution_random_variate {
  use super::*;

  #[test]
  fn single_sample_is_real() {
    assert_eq!(
      interpret("Head[RandomVariate[SkewNormalDistribution[2, 3, -1]]]")
        .unwrap(),
      "Real"
    );
  }

  #[test]
  fn random_real_delegates_and_dimension_list() {
    assert_eq!(
      interpret(
        "Dimensions[RandomReal[SkewNormalDistribution[0, 1, 8], {3, 4}]]"
      )
      .unwrap(),
      "{3, 4}"
    );
  }

  #[test]
  fn sample_moments_match_theory() {
    // Mean, variance and skewness of 40000 draws agree with the
    // distribution's own moments.
    assert_eq!(
      interpret(
        "d = SkewNormalDistribution[1, 2, 4]; s = RandomVariate[d, 40000]; \
         {Abs[Mean[s] - N[Mean[d]]] < 0.05, \
          Abs[Variance[s]/N[Variance[d]] - 1] < 0.05, \
          Skewness[s] > 0.5}"
      )
      .unwrap(),
      "{True, True, True}"
    );
  }

  #[test]
  fn negative_shape_skews_left() {
    assert_eq!(
      interpret(
        "Skewness[RandomVariate[SkewNormalDistribution[0, 1, -6], 20000]] < -0.5"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn zero_shape_is_normal() {
    assert_eq!(
      interpret(
        "s = RandomVariate[SkewNormalDistribution[3, 2, 0], 20000]; \
         {Abs[Mean[s] - 3] < 0.1, Abs[StandardDeviation[s] - 2] < 0.1}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn symbolic_parameter_stays_unevaluated() {
    assert_eq!(
      interpret("RandomVariate[SkewNormalDistribution[0, 1, a]]").unwrap(),
      "RandomVariate[SkewNormalDistribution[0, 1, a]]"
    );
  }
}

mod distribution_parameter_assumptions {
  use super::*;

  #[test]
  fn normal() {
    assert_eq!(
      interpret("DistributionParameterAssumptions[NormalDistribution[m, s]]")
        .unwrap(),
      "Element[m, Reals] && s > 0"
    );
  }

  #[test]
  fn positive_parameters() {
    assert_eq!(
      interpret("DistributionParameterAssumptions[GammaDistribution[a, b]]")
        .unwrap(),
      "a > 0 && b > 0"
    );
  }

  #[test]
  fn single_parameter() {
    assert_eq!(
      interpret("DistributionParameterAssumptions[ExponentialDistribution[l]]")
        .unwrap(),
      "l > 0"
    );
  }

  #[test]
  fn list_bounded_and_dependent_parameters() {
    for (dist, expected) in [
      (
        "NegativeMultinomialDistribution[n, {p, q}]",
        "n > 0 && p >= 0 && q >= 0 && p + q < 1",
      ),
      (
        "MultivariateHypergeometricDistribution[n, {a, b, c}]",
        "Element[n, Integers] && n > 0 && Element[a | b | c, Integers] && a >= 0 && b >= 0 && c >= 0 && a + b + c >= n",
      ),
      ("BernoulliDistribution[p]", "0 <= p <= 1"),
      (
        "BinomialDistribution[n, p]",
        "Element[n, Integers] && n >= 0 && 0 <= p <= 1",
      ),
      (
        "ParetoDistribution[k, a, m]",
        "k > 0 && a > 0 && Element[m, Reals]",
      ),
      (
        "UniformDistribution[{a, b}]",
        "Element[a, Reals] && Element[b, Reals] && a < b",
      ),
      (
        "TriangularDistribution[{a, b}, c]",
        "Element[a, Reals] && Element[b, Reals] && b >= c && a <= c && b > a",
      ),
      ("DirichletDistribution[{a, b}]", "a > 0 && b > 0"),
      (
        "BinormalDistribution[{a, b}, r]",
        "a > 0 && b > 0 && -1 < r < 1",
      ),
      (
        "HyperbolicDistribution[a, b, d, m]",
        "a > 0 && Element[b, Reals] && -a < b < a && d > 0 && Element[m, Reals]",
      ),
      (
        "HypergeometricDistribution[n, k, t]",
        "Element[n, Integers] && n >= 0 && Element[k, Integers] && k >= 0 && Element[t, Integers] && t > 0 && t >= n && t >= k",
      ),
      ("NormalDistribution[]", "True"),
      ("PERTDistribution[{0, 1}, 2]", "False"),
      (
        "MultinormalDistribution[{0, 0}, {{1, 1/2}, {1/2, 1}}]",
        "True",
      ),
      ("MultinormalDistribution[{0, 0}, {{1, 2}, {2, 1}}]", "False"),
    ] {
      assert_eq!(
        interpret(&format!("DistributionParameterAssumptions[{dist}]"))
          .unwrap(),
        expected,
        "{dist}"
      );
    }
  }

  #[test]
  fn parameter_q_rejects_a_violated_condition() {
    for (dist, expected) in [
      ("RayleighDistribution[-1]", "False"),
      ("RayleighDistribution[2]", "True"),
      ("TriangularDistribution[{0, 1}, 3]", "False"),
      ("DirichletDistribution[{1, -2}]", "False"),
    ] {
      assert_eq!(
        interpret(&format!("DistributionParameterQ[{dist}]")).unwrap(),
        expected,
        "{dist}"
      );
    }
  }

  #[test]
  fn fisher_hypergeometric_pdf() {
    for (code, expected) in [
      // With even odds it is the hypergeometric distribution.
      (
        "PDF[FisherHypergeometricDistribution[3, 4, 10, 1], 2]",
        "3/10",
      ),
      (
        "PDF[FisherHypergeometricDistribution[3, 4, 10, 2], 2]",
        "36/79",
      ),
      ("PDF[FisherHypergeometricDistribution[3, 4, 10, 2], 4]", "0"),
      (
        "Sum[PDF[FisherHypergeometricDistribution[5, 4, 7, 3], k], {k, 0, 5}]",
        "1",
      ),
      (
        "PDF[FisherHypergeometricDistribution[n, a, b, w], k]",
        "PDF[FisherHypergeometricDistribution[n, a, b, w], k]",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn unknown_distribution_stays_unevaluated() {
    assert_eq!(
      interpret("DistributionParameterAssumptions[FooDistribution[l]]")
        .unwrap(),
      "DistributionParameterAssumptions[FooDistribution[l]]"
    );
  }

  #[test]
  fn inverse_gaussian_outside_support_without_division_by_zero() {
    // Regression: the closed form was evaluated at x = 0 before the
    // support test, so sampling by Quantile reported Power::infy.
    assert_eq!(
      interpret(
        "{PDF[InverseGaussianDistribution[3, 5], 0.], \
         PDF[InverseGaussianDistribution[3, 5], 0], \
         PDF[InverseGaussianDistribution[0.3, 5], -1.], \
         CDF[InverseGaussianDistribution[3, 5], 0.]}"
      )
      .unwrap(),
      "{0., 0, 0., 0}"
    );
    clear_state();
    interpret(
      "SeedRandom[1]; RandomReal[InverseGaussianDistribution[0.3, 5], 5]",
    )
    .unwrap();
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "unexpected messages: {msgs:?}");
  }

  #[test]
  fn extended_parameter_forms_are_accepted() {
    assert_eq!(
      interpret("GammaDistribution[a, b, c, d]").unwrap(),
      "GammaDistribution[a, b, c, d]"
    );
    assert_eq!(
      interpret("InverseGaussianDistribution[m, l, t]").unwrap(),
      "InverseGaussianDistribution[m, l, t]"
    );
    assert_eq!(
      interpret("InverseChiSquareDistribution[n, x]").unwrap(),
      "InverseChiSquareDistribution[n, x]"
    );
  }
}

mod gamma_weibull_sampling {
  use super::*;

  // RandomReal/RandomVariate draw from Gamma and Weibull distributions;
  // the sample mean approaches the exact one (6 and 3 Gamma[3/2]).
  #[test]
  fn samples_have_the_right_size_and_mean() {
    assert_eq!(
      interpret("Length[RandomReal[GammaDistribution[2., 3.], 7]]").unwrap(),
      "7"
    );
    assert_eq!(
      interpret("Length[RandomVariate[WeibullDistribution[2., 3.], 7]]")
        .unwrap(),
      "7"
    );
    assert_eq!(
      interpret(
        "Abs[Mean[RandomReal[GammaDistribution[2., 3.], 20000]] - 6] < 0.3"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Abs[Mean[RandomReal[WeibullDistribution[2., 3.], 20000]] \
         - 3 Sqrt[Pi]/2] < 0.1"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn single_sample_is_a_positive_real() {
    assert_eq!(
      interpret("{Head[#], # > 0} &[RandomReal[WeibullDistribution[2., 3.]]]")
        .unwrap(),
      "{Real, True}"
    );
  }

  #[test]
  fn symbolic_parameters_stay_unevaluated() {
    assert_eq!(
      interpret("RandomVariate[GammaDistribution[a, 3.], 2]").unwrap(),
      "RandomVariate[GammaDistribution[a, 3.], 2]"
    );
  }
}

mod quantile_by_cdf_bisection {
  use super::*;

  // Continuous distributions without a closed-form inverse invert their
  // numeric CDF at machine-real probabilities (values from wolframscript).
  #[test]
  fn machine_real_probability() {
    assert_eq!(
      interpret(
        "Chop[Map[Quantile[#, 0.3] &, {TriangularDistribution[{0, 1}], \
         KumaraswamyDistribution[2, 3], LogLogisticDistribution[2, 1], \
         WignerSemicircleDistribution[1]}] - {0.3872983346207417, \
         0.33480740472307263, 0.6546536707079771, -0.31969150979050387}, \
         10^-12]"
      )
      .unwrap(),
      "{0, 0, 0, 0}"
    );
    assert_eq!(
      interpret("Quantile[HistogramDistribution[{1, 2, 3, 4}], 0.95]").unwrap(),
      "5.6"
    );
  }
}

mod random_variate_parameter_messages {
  use super::*;

  // A parameter that is no number is reported, under RandomVariate or the
  // distribution's own name as wolframscript does, and the call stays
  // unevaluated; these used to stop the evaluation outright.
  #[test]
  fn symbolic_parameters() {
    for (code, message) in [
      (
        "RandomVariate[NormalDistribution[m, 1]]",
        "RandomVariate::realprm: Parameter m at position 1 in NormalDistribution[m, 1] is expected to be real.",
      ),
      (
        "RandomVariate[NormalDistribution[m, s]]",
        "RandomVariate::posprm: Parameter s at position 2 in NormalDistribution[m, s] is expected to be positive.",
      ),
      (
        "RandomVariate[PoissonDistribution[x]]",
        "RandomVariate::posprm: Parameter x at position 1 in PoissonDistribution[x] is expected to be positive.",
      ),
      (
        "RandomVariate[GammaDistribution[a, 2]]",
        "GammaDistribution::posprm: Parameter a at position 1 in GammaDistribution[a, 2] is expected to be positive.",
      ),
      (
        "RandomVariate[BinomialDistribution[n, 0.3]]",
        "BinomialDistribution::nnintprm: Parameter n at position 1 in BinomialDistribution[n, 0.3] is expected to be a non-negative integer.",
      ),
      (
        "RandomVariate[BernoulliDistribution[p]]",
        "BernoulliDistribution::probprm: Parameter p at position 1 in BernoulliDistribution[p] is expected to be between 0 and 1 inclusive.",
      ),
      (
        "RandomVariate[UniformDistribution[{a, 1}]]",
        "RandomVariate::unifr: -- Message text not found -- (UniformDistribution[{a, 1}])",
      ),
    ] {
      clear_state();
      let r = woxi::interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, code);
      assert_eq!(r.warnings, vec![message.to_string()], "{code}");
    }
  }
}

mod random_variate_infinite_support {
  use super::*;

  // A density on an infinite range is sampled over where its tail is not
  // negligible (TheMeixnerProcess).
  #[test]
  fn samples_match_the_moments() {
    assert_eq!(
      interpret(
        "SeedRandom[1]; s = RandomVariate[ProbabilityDistribution[\
         Exp[-x^2/2]/Sqrt[2 Pi], {x, -Infinity, Infinity}], 20000]; \
         {Abs[Mean[s]] < 0.05, Abs[Variance[s] - 1] < 0.05}"
      )
      .unwrap(),
      "{True, True}"
    );
    assert_eq!(
      interpret(
        "SeedRandom[2]; s = RandomVariate[ProbabilityDistribution[\
         Exp[-x], {x, 0, Infinity}], 20000]; \
         {Min[s] >= 0, Abs[Mean[s] - 1] < 0.05}"
      )
      .unwrap(),
      "{True, True}"
    );
  }
}

mod empirical_distribution_weighted {
  use super::*;

  // Weighted data merges equal values and normalizes the weights; inexact
  // data gives machine weights.
  #[test]
  fn construction() {
    assert_eq!(
      interpret("EmpiricalDistribution[{2, 1, 1} -> {3, 1, 3}]").unwrap(),
      "DataDistribution[Empirical, {{1/4, 3/4}, {1, 3}, False}, 1, 3]"
    );
    assert_eq!(
      interpret("EmpiricalDistribution[{1.5, 2, 1.5}]").unwrap(),
      "DataDistribution[Empirical, {{0.6666666666666666, 0.3333333333333333}, {1.5, 2}, False}, 1, 3]"
    );
    assert_eq!(
      interpret("Mean[EmpiricalDistribution[{0.9, 0.04, 0.06} -> {1, 2, 3}]]")
        .unwrap(),
      "1.16"
    );
    assert_eq!(
      interpret("Variance[EmpiricalDistribution[{2, 1, 1} -> {3, 1, 3}]]")
        .unwrap(),
      "3/4"
    );
  }

  // Expectation weighs the expression at each value (Subrogation).
  #[test]
  fn expectation() {
    assert_eq!(
      interpret(
        "Expectation[Switch[s, 1, c, 2, 2 c], Distributed[s, \
         EmpiricalDistribution[{0.5, 0.5} -> {1, 2}]]]"
      )
      .unwrap(),
      "1.5*c"
    );
    assert_eq!(
      interpret(
        "Expectation[s^2, Distributed[s, EmpiricalDistribution[{1, 2, 3}]]]"
      )
      .unwrap(),
      "14/3"
    );
  }
}

mod weibull_location_sampling {
  use super::*;

  // WeibullDistribution[α, β, μ] samples are shifted by the location μ.
  #[test]
  fn three_parameter_weibull() {
    assert_eq!(
      interpret(
        "SeedRandom[3]; s = RandomVariate[WeibullDistribution[2., 2., 1.], {20000}]; \
         {Length[s], Min[s] >= 1, Abs[Mean[s] - 2.7725] < 0.05}"
      )
      .unwrap(),
      "{20000, True, True}"
    );
  }
}

mod zipf_quantile {
  use super::*;

  // A machine-real probability gives the smallest k whose cumulative mass
  // reaches it; an exact one stays unevaluated, as in wolframscript.
  #[test]
  fn inverse_cdf() {
    assert_eq!(
      interpret("InverseCDF[ZipfDistribution[1.5], 0.99]").unwrap(),
      "14"
    );
    assert_eq!(
      interpret("InverseCDF[ZipfDistribution[10, 1.2], 0.9]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("InverseCDF[ZipfDistribution[2], 1/2]").unwrap(),
      "InverseCDF[ZipfDistribution[2], 1/2]"
    );
    assert_eq!(
      interpret(
        "InverseCDF[EmpiricalDistribution[{0.9, 0.04, 0.06} -> {1, 2, 3}], 0.95]"
      )
      .unwrap(),
      "3"
    );
  }
}

mod gaussian_matrix_ensembles {
  use super::*;

  #[test]
  fn constructors_stay_inert() {
    assert_eq!(
      interpret("GaussianOrthogonalMatrixDistribution[3]").unwrap(),
      "GaussianOrthogonalMatrixDistribution[1, 3]"
    );
    assert_eq!(
      interpret("GaussianUnitaryMatrixDistribution[n]").unwrap(),
      "GaussianUnitaryMatrixDistribution[1, n]"
    );
    assert_eq!(
      interpret("GaussianUnitaryMatrixDistribution[2, 3]").unwrap(),
      "GaussianUnitaryMatrixDistribution[2, 3]"
    );
  }

  #[test]
  fn orthogonal_sample_is_real_symmetric() {
    assert_eq!(
      interpret(
        "m = RandomVariate[GaussianOrthogonalMatrixDistribution[5]]; \
         {Dimensions[m], m == Transpose[m]}"
      )
      .unwrap(),
      "{{5, 5}, True}"
    );
  }

  #[test]
  fn unitary_sample_is_hermitian_with_real_eigenvalues() {
    assert_eq!(
      interpret(
        "m = RandomVariate[GaussianUnitaryMatrixDistribution[4]]; \
         {Dimensions[m], m == ConjugateTranspose[m], \
         VectorQ[Eigenvalues[m], Element[#, Reals] &]}"
      )
      .unwrap(),
      "{{4, 4}, True, True}"
    );
  }

  #[test]
  fn matrix_property_samples_the_property() {
    // Each draw is the sorted spectrum of a 6x6 matrix, trimmed to 3 values.
    assert_eq!(
      interpret(
        "d = RandomVariate[MatrixPropertyDistribution[\
         Take[Sort[Eigenvalues[x]], {2, 4}], \
         Distributed[x, GaussianOrthogonalMatrixDistribution[6]]], 5]; \
         Dimensions[d]"
      )
      .unwrap(),
      "{5, 3}"
    );
  }

  #[test]
  fn matrix_property_resolves_ensemble_size_from_variables() {
    assert_eq!(
      interpret(
        "dim = 8; Length[RandomVariate[MatrixPropertyDistribution[\
         Eigenvalues[x], \
         Distributed[x, GaussianUnitaryMatrixDistribution[dim]]]]]"
      )
      .unwrap(),
      "8"
    );
  }

  #[test]
  fn spectrum_stays_within_the_semicircle() {
    // Off-diagonal variance sigma^2/2 puts the edge at Sqrt[2 n].
    assert_eq!(
      interpret(
        "Max[Abs[RandomVariate[MatrixPropertyDistribution[Eigenvalues[x], \
         Distributed[x, GaussianOrthogonalMatrixDistribution[50]]]]]] < 14"
      )
      .unwrap(),
      "True"
    );
  }
}

mod event_series_temporal_data {
  use super::*;

  #[test]
  fn internal_form_exposes_values_and_times() {
    assert_eq!(
      interpret(
        "z = TemporalData[EventSeries, {{{3.5, 4.5, 6.}}, {{0, 2, 1}}, 1}]; \
         {z[\"Values\"], z[\"Times\"]}"
      )
      .unwrap(),
      "{{3.5, 4.5, 6.}, {0, 1, 2}}"
    );
  }

  #[test]
  fn step_sets_the_time_spacing() {
    assert_eq!(
      interpret(
        "TemporalData[EventSeries, {{{1, 2, 3}}, {{10, 14, 2}}, 1}][\"Times\"]"
      )
      .unwrap(),
      "{10, 12, 14}"
    );
  }
}

// One-argument moments are formal symbols; MomentEvaluate gives them the
// values of data or a distribution.
mod formal_moments {
  use super::*;

  #[test]
  fn formal_moments_stay_symbolic() {
    assert_eq!(interpret("CentralMoment[3]").unwrap(), "CentralMoment[3]");
    assert_eq!(interpret("Moment[x]").unwrap(), "Moment[x]");
    assert_eq!(interpret("Cumulant[{1, 2}]").unwrap(), "Cumulant[{1, 2}]");
    assert_eq!(
      interpret("Attributes[MomentEvaluate]").unwrap(),
      "{Protected, ReadProtected}"
    );
  }

  #[test]
  fn moment_evaluate_data_and_distributions() {
    assert_eq!(
      interpret("MomentEvaluate[CentralMoment[2] + Moment[1]^2, {1, 2, 4}]")
        .unwrap(),
      "7"
    );
    assert_eq!(
      interpret("MomentEvaluate[Cumulant[2], {1, 2, 4}]").unwrap(),
      "14/9"
    );
    assert_eq!(
      interpret("MomentEvaluate[FactorialMoment[2], {1, 2, 4}]").unwrap(),
      "14/3"
    );
    assert_eq!(
      interpret("MomentEvaluate[CentralMoment[2] x, NormalDistribution[m, s]]")
        .unwrap(),
      "s^2*x"
    );
    assert_eq!(
      interpret("MomentEvaluate[CentralMoment[2], {{1, 2}, {3, 5}}]").unwrap(),
      "{1, 9/4}"
    );
    // A distribution parameter named like the pattern variable stays put.
    assert_eq!(
      interpret("MomentEvaluate[Moment[1], NormalDistribution[r, 1]]").unwrap(),
      "r"
    );
  }
}

mod kernel_mixture_distribution {
  use super::*;

  #[test]
  fn container_and_silverman_bandwidth() {
    assert_eq!(
      interpret("ToString[KernelMixtureDistribution[{4, 1, 2}], InputForm]")
        .unwrap(),
      "DataDistribution[\"KernelMixture\", {1/3, \"Gaussian\", {1, 2, 4}, \
       (3*3^(3/10)*Sqrt[7])/10}, 1, 3]"
    );
    // The interquartile spread when it is the smaller one.
    assert_eq!(
      interpret("KernelMixtureDistribution[{1, 2, 3, 4, 5}][[2, 4]]").unwrap(),
      "(18*5^(4/5))/67"
    );
    // Never below half the smallest gap between distinct values.
    assert_eq!(
      interpret(
        "KernelMixtureDistribution[#][[2, 4]] & /@ \
         {{54, 55, 55, 54, 53}, {10, 20, 20, 30, 30, 30}, {1., 1., 1., 2.}}"
      )
      .unwrap(),
      "{1/2, 5, 0.5}"
    );
    // Machine data gets a machine bandwidth; an explicit one is kept.
    assert_eq!(
      interpret(
        "{KernelMixtureDistribution[{1.5, 2, 3, 4, 10}][[2, 4]], \
         KernelMixtureDistribution[{1, 2, 4}, 1/2][[2, 4]]}"
      )
      .unwrap(),
      "{0.973584622850636, 1/2}"
    );
  }

  #[test]
  fn pdf_and_cdf() {
    assert_eq!(
      interpret(
        "ToString[PDF[KernelMixtureDistribution[{54, 55, 55, 54, 53}], x], \
         InputForm]"
      )
      .unwrap(),
      "(2*(Sqrt[2/Pi]/E^(2*(-55 + x)^2) + Sqrt[2/Pi]/E^(2*(-54 + x)^2) + \
       1/(E^(2*(-53 + x)^2)*Sqrt[2*Pi])))/5"
    );
    assert_eq!(
      interpret(
        "ToString[CDF[KernelMixtureDistribution[{54, 55, 55, 54, 55, 53, 54, \
         55, 55, 53}], 54], InputForm]"
      )
      .unwrap(),
      "(3/2 + Erfc[-Sqrt[2]] + (5*Erfc[Sqrt[2]])/2)/10"
    );
  }

  #[test]
  fn quantile_and_moments() {
    assert_eq!(
      interpret(
        "k = KernelMixtureDistribution[{54, 55, 55, 54, 55, 53, 54, 55, 55, \
         53}]; {InverseCDF[k, 0.25], Quantile[k, 0.25]}"
      )
      .unwrap(),
      "{53.63127441429717, 53.63127441429717}"
    );
    assert_eq!(
      interpret(
        "{Mean[KernelMixtureDistribution[{1, 2, 4}]], \
         Variance[KernelMixtureDistribution[{54, 55, 55, 54, 53}]], \
         Variance[KernelMixtureDistribution[{1, 2, 3, 4, 5}, 1/3]], \
         Mean[KernelMixtureDistribution[{1., 2, 4}]]}"
      )
      .unwrap(),
      "{7/3, 81/100, 19/9, 2.3333333333333335}"
    );
  }
}

// Bates, K, Davis and Fisher z distributions in wolframscript's forms.
mod bates_k_davis_fisher_z {
  use super::*;

  #[test]
  fn bates_pieces() {
    clear_state();
    assert_eq!(
      interpret("{Mean[BatesDistribution[n, {a, c}]], Variance[BatesDistribution[n]], PDF[BatesDistribution[3], x]}")
        .unwrap(),
      "{(a + c)/2, 1/(12*n), Piecewise[{{0, x < 0}, {(27*x^2)/2, Inequality[0, LessEqual, x, Less, 1/3]}, \
{(27*(-3*(-1/3 + x)^2 + x^2))/2, Inequality[1/3, LessEqual, x, Less, 2/3]}, {(27*(1 - x)^2)/2, 2/3 <= x <= 1}}, 0]}"
    );
    assert_eq!(
      interpret("{CDF[BatesDistribution[3], x], PDF[BatesDistribution[1, {-1, 2}], x], CDF[BatesDistribution[3], 1/3]}")
        .unwrap(),
      "{Piecewise[{{0, x < 0}, {(9*x^3)/2, Inequality[0, LessEqual, x, Less, 1/3]}, \
{1/2 - (9*x)/2 + (27*x^2)/2 - 9*x^3, Inequality[1/3, LessEqual, x, Less, 2/3]}, \
{1 - (9*(1 - x)^3)/2, 2/3 <= x <= 1}}, 1], Piecewise[{{1/3, -1 <= x <= 2}}, 0], 1/6}"
    );
  }

  #[test]
  fn k_davis_fisher_z() {
    clear_state();
    assert_eq!(
      interpret("{Mean[KDistribution[v, w]], PDF[KDistribution[v, w], x], Mean[DavisDistribution[b, n, m]], CDF[FisherZDistribution[n, m], x]}")
        .unwrap(),
      "{(Sqrt[Pi]*Sqrt[w/v]*Pochhammer[v, 1/2])/2, \
Piecewise[{{(4*(v/w)^((1 + v)/2)*x^v*BesselK[-1 + v, 2*Sqrt[v/w]*x])/Gamma[v], x > 0}}, 0], \
Piecewise[{{m + (b*Zeta[-1 + n])/((-1 + n)*Zeta[n]), n > 2}}, Indeterminate], \
BetaRegularized[(E^(2*x)*n)/(m + E^(2*x)*n), n/2, m/2]}"
    );
    assert_eq!(
      interpret("Round[10^10 N[{Mean[FisherZDistribution[2, 1]], Variance[FisherZDistribution[2, 1]]}]]").unwrap(),
      "{3465735903, 16449340668}"
    );
  }
}

mod extreme_value_quantiles {
  use super::*;

  #[test]
  fn max_and_min_stable_quantiles() {
    assert_eq!(
      interpret(
        "{InverseCDF[MinStableDistribution[1, 1, 0.5], 0.01], \
         InverseCDF[MaxStableDistribution[1, 1, 0.5], 0.3], \
         InverseCDF[MaxStableDistribution[1, 2, 1/2], 1/3], \
         InverseCDF[MinStableDistribution[1, 2, 0], 0.3], \
         Quantile[MaxStableDistribution[1, 2, 1/2], 0], \
         Quantile[MinStableDistribution[1, 2, 1/2], 1], \
         Quantile[MaxStableDistribution[1, 2, 0], 1]}"
      )
      .unwrap(),
      "{-16.949853380255412, 0.8227271272272625, 1 - 4*(1 - 1/Sqrt[Log[3]]), \
       -1.0618608663174456, -3, 5, Infinity}"
    );
  }
}

mod order_distribution_sampling {
  use super::*;

  #[test]
  fn draws_the_kth_smallest_of_n_samples() {
    // RandomVariate stayed unevaluated.
    assert_eq!(
      interpret(
        "r = RandomVariate[OrderDistribution[{NormalDistribution[0, 1], 50}, 50], 500]; \
         {Length[r], 1.5 < Mean[r] < 3.5, \
          0 <= RandomVariate[OrderDistribution[{UniformDistribution[], 5}, 1]] <= 1}"
      )
      .unwrap(),
      "{500, True, True}"
    );
  }
}

mod student_t_location_scale {
  use super::*;

  #[test]
  fn quantile_and_parameter_checks() {
    // The location was checked as if it were the degrees of freedom, and
    // the three-argument quantile stayed unevaluated.
    assert_eq!(
      interpret(
        "{Quantile[StudentTDistribution[0, 1, 3], 0.5], \
         Round[10^6 InverseCDF[StudentTDistribution[1, 2, 4], 0.01]]}"
      )
      .unwrap(),
      "{0, -6493895}"
    );
  }
}

mod numeric_only_distributions {
  use super::*;

  /// Evaluates `code` to a list of machine reals and compares each with
  /// `expected` to a relative tolerance.
  fn assert_rel(code: &str, expected: &[f64], tol: f64) {
    let out = interpret(code).unwrap();
    let values: Vec<f64> = out
      .trim_matches(|c| c == '{' || c == '}')
      .split(", ")
      .map(|s| s.replace("*^", "e").parse::<f64>().unwrap())
      .collect();
    assert_eq!(values.len(), expected.len(), "{out}");
    for (v, e) in values.iter().zip(expected) {
      assert!(((v - e) / e).abs() < tol, "{code}: {v} vs {e}");
    }
  }

  #[test]
  fn heads_stay_inert() {
    assert_eq!(
      interpret(
        "{BeckmannDistribution[1, 2, 0.1, 0.2], LandauDistribution[], \
         NoncentralBetaDistribution[2, 3, 2], \
         PearsonDistribution[4, 45, -85, 37, 26, 58]}"
      )
      .unwrap(),
      "{BeckmannDistribution[1, 2, 0.1, 0.2], LandauDistribution[0, 1], \
       NoncentralBetaDistribution[2, 3, 2], \
       PearsonDistribution[4, 45, -85, 37, 26, 58]}"
    );
  }

  #[test]
  fn exact_arguments_stay_unevaluated() {
    assert_eq!(
      interpret(
        "{PDF[LandauDistribution[1, 2], 1/2], \
         PDF[BeckmannDistribution[1, 2, 1, 2], 1], \
         CDF[NoncentralBetaDistribution[2, 3, 2], 1/2], \
         Quantile[LandauDistribution[1, 2], 1/2]}"
      )
      .unwrap(),
      "{PDF[LandauDistribution[1, 2], 1/2], \
       PDF[BeckmannDistribution[1, 2, 1, 2], 1], \
       CDF[NoncentralBetaDistribution[2, 3, 2], 1/2], \
       Quantile[LandauDistribution[1, 2], 1/2]}"
    );
  }

  #[test]
  fn noncentral_beta_pdf_closed_form() {
    assert_eq!(
      interpret("PDF[NoncentralBetaDistribution[a, b, d], x]").unwrap(),
      "Piecewise[{{((1 - x)^(-1 + b)*x^(-1 + a)*Hypergeometric1F1[a + b, a, \
       (d*x)/2])/(E^(d/2)*Beta[a, b]), 0 < x < 1}}, 0]"
    );
  }

  #[test]
  fn quantile_support_ends() {
    assert_eq!(
      interpret(
        "Table[{Quantile[d, 0], Quantile[d, 1]}, {d, \
         {BeckmannDistribution[1, 2, 0.1, 0.2], LandauDistribution[1, 2], \
         NoncentralBetaDistribution[2, 3, 2], \
         PearsonDistribution[4, 45, -85, 37, 26, 58]}}]"
      )
      .unwrap(),
      "{{0, Infinity}, {-Infinity, Infinity}, {0, 1}, {-Infinity, Infinity}}"
    );
  }

  // Reference values from wolframscript.
  #[test]
  fn beckmann() {
    let d = "BeckmannDistribution[1, 2, 0.1, 0.2]";
    assert_rel(
      &format!("{{PDF[{d}, 0.7], CDF[{d}, 0.7], Quantile[{d}, 0.6]}}"),
      &[
        3.2445834067623414e-18,
        5.231397689626818e-20,
        2.285418168006352,
      ],
      1e-7,
    );
  }

  #[test]
  fn landau() {
    // wolframscript's own Landau density is only good to about 1e-7.
    let d = "LandauDistribution[1, 2]";
    assert_rel(
      &format!(
        "{{PDF[{d}, 0.7], CDF[{d}, 0.7], Quantile[{d}, 0.6], \
         CDF[{d}, -3.], CDF[{d}, 30.], PDF[{d}, -3.], \
         PDF[LandauDistribution[], 0.3]}}"
      ),
      &[
        0.13970433832290594,
        0.20099454270014636,
        4.16369373454482,
        2.2878292522503916e-6,
        0.9501998063338581,
        0.00002031186527694191,
        0.2331987474204136,
      ],
      1e-5,
    );
  }

  #[test]
  fn noncentral_beta() {
    let d = "NoncentralBetaDistribution[2, 3, 2]";
    assert_rel(
      &format!(
        "{{PDF[{d}, 0.7], CDF[{d}, 0.7], CDF[{d}, 0.5], Quantile[{d}, 0.6]}}"
      ),
      &[
        1.2933385997125493,
        0.8316532764014963,
        0.5164987649115393,
        0.548967296331308,
      ],
      1e-12,
    );
  }

  #[test]
  fn pearson_types() {
    assert_rel(
      "{PDF[PearsonDistribution[4, 45, -85, 37, 26, 58], 0.7], \
       CDF[PearsonDistribution[4, 45, -85, 37, 26, 58], 0.7], \
       Quantile[PearsonDistribution[4, 45, -85, 37, 26, 58], 0.6], \
       PDF[PearsonDistribution[1, -1, -1, 0, 1], 0.3], \
       CDF[PearsonDistribution[1, -1, -1, 0, 1], 0.3], \
       PDF[PearsonDistribution[2., 1, 0, 1, 1], 0.5], \
       CDF[PearsonDistribution[2., 1, 0, 1, 1], 0.5], \
       PDF[PearsonDistribution[3, 1, 0, 0, 0.5], 0.2], \
       PDF[PearsonDistribution[1, 0, 0, 1, 1], 2.], \
       PDF[PearsonDistribution[1, 0, 0, 0, 1], 2.]}",
      &[
        0.02388789154457143,
        0.020610340014558755,
        272.2283306778623,
        0.65,
        0.4225,
        0.29872241020718365,
        0.8008517265285442,
        0.416282096511456,
        0.14936120510359185,
        0.053990966513188056,
      ],
      1e-12,
    );
  }
}

// Deep upper tails come from the upper-tail closed form, not 1 - CDF, and
// lower-tail CDFs from the lower incomplete gamma series (issue #3554).
// Values are wolframscript's; the last digits depend on the special-function
// rounding, so they are compared relatively.
mod deep_tail_accuracy {
  use super::*;

  fn assert_close(code: &str, expected: f64) {
    let result: f64 = interpret(code)
      .unwrap()
      .replace("*^", "e")
      .parse()
      .unwrap_or_else(|_| panic!("{code}: not a number"));
    assert!(
      ((result - expected) / expected).abs() < 1e-12,
      "{code}: {result} vs {expected}"
    );
  }

  #[test]
  fn survival_function_tails() {
    for (code, expected) in [
      (
        "SurvivalFunction[NormalDistribution[], 12.]",
        1.7764821120777016e-33,
      ),
      (
        "SurvivalFunction[GammaDistribution[3., 1.], 60.]",
        1.6295866529378224e-23,
      ),
      (
        "SurvivalFunction[ChiSquareDistribution[10], 150.]",
        3.72748505506251e-27,
      ),
      (
        "SurvivalFunction[WeibullDistribution[2., 1.], 7.]",
        5.242885663363464e-22,
      ),
      (
        "SurvivalFunction[PoissonDistribution[2.], 25]",
        2.4316301144751416e-20,
      ),
      (
        "SurvivalFunction[BinomialDistribution[200, 0.1], 60]",
        9.364116851875269e-16,
      ),
    ] {
      assert_close(code, expected);
    }
  }

  #[test]
  fn lower_tail_cdfs() {
    for (code, expected) in [
      (
        "CDF[GammaDistribution[25., 1.], 2.]",
        3.1707866758024866e-19,
      ),
      ("CDF[ChiSquareDistribution[80], 2.]", 4.621445840379844e-49),
      ("CDF[ErlangDistribution[30, 1.], 2.]", 5.855318609378621e-25),
      ("GammaRegularized[25., 0, 3.]", 3.0724118736993524e-15),
    ] {
      assert_close(code, expected);
    }
  }

  #[test]
  fn normal_quantile_small_probability() {
    assert_close(
      "Quantile[NormalDistribution[], 1.*^-16]",
      -8.222082216130435,
    );
    assert_close(
      "Quantile[NormalDistribution[], 1.*^-20]",
      -9.262340089798407,
    );
  }

  // Gamma[a] < 0 on (-3, -2): the regularized incomplete gamma keeps its
  // sign.
  #[test]
  fn gamma_regularized_negative_gamma_sign() {
    assert_close("GammaRegularized[-2.5, 1.]", -0.10214297883758605);
  }

  #[test]
  fn three_argument_gamma_regularized_forms() {
    assert_eq!(
      interpret("SurvivalFunction[PoissonDistribution[2.], x]").unwrap(),
      "Piecewise[{{GammaRegularized[1 + Floor[x], 0, 2.], x >= 0}}, 1]"
    );
    assert_eq!(
      interpret("GammaRegularized[a, 0, 2.]").unwrap(),
      "GammaRegularized[a, 0, 2.]"
    );
    assert_eq!(
      interpret("GammaRegularized[2., 1., Infinity]").unwrap(),
      "0.7357588823428847"
    );
  }
}

mod event_data_survival {
  use super::*;

  /// A right-censored time (indicator 1) contributes the survival
  /// probability past it; an event time contributes the density.
  #[test]
  fn likelihood_of_censored_event_data() {
    assert_eq!(
      interpret(
        "Likelihood[ExponentialDistribution[l], EventData[{1, 2}, {0, 1}]]"
      )
      .unwrap(),
      "l/E^(3*l)"
    );
    assert_eq!(
      interpret("Likelihood[ExponentialDistribution[l], EventData[{1, 2}]]")
        .unwrap(),
      interpret("Likelihood[ExponentialDistribution[l], {1, 2}]").unwrap()
    );
  }

  /// The censored exponential MLE is (number of events) / (total time).
  #[test]
  fn find_distribution_parameters_censored_exponential() {
    let result = interpret(
      "l /. FindDistributionParameters[EventData[{1., 2., 4., 5.}, \
       {0, 1, 0, 1}], ExponentialDistribution[l]]",
    )
    .unwrap();
    let value: f64 = result.parse().unwrap();
    assert!((value - 2.0 / 12.0).abs() < 1e-8, "{result}");
  }

  /// Weibull scale parameters in the hundreds underflow at the default unit
  /// start; the fit restarts at the data's scale. Cross-checked against
  /// the profile-likelihood optimum (shape 2.53034, scale 605.834).
  #[test]
  fn find_distribution_parameters_censored_weibull() {
    let result = interpret(
      "{a, b} /. FindDistributionParameters[EventData[{143.9, 242.1, \
       243.1, 245.1, 290.1, 384.7, 502.9, 576.1, 606.1, 640.7, 670.9, \
       686.5, 864.5, 163.6, 168.9, 367.4, 375.1, 390.8, 654.2, 655.4}, \
       Join[Table[0, 13], Table[1, 7]]], WeibullDistribution[a, b], \
       ParameterEstimator -> \"MaximumLikelihood\", MaxIterations -> 5000]",
    )
    .unwrap();
    let values: Vec<f64> = result
      .trim_matches(|c| c == '{' || c == '}')
      .split(", ")
      .map(|v| v.parse().unwrap())
      .collect();
    assert!((values[0] - 2.530_336_7).abs() < 1e-6, "{result}");
    assert!((values[1] - 605.833_62).abs() < 1e-4, "{result}");
  }

  /// The Kaplan–Meier estimate steps down at each event time by the
  /// fraction of those at risk that fail; censored times only shrink the
  /// risk set.
  #[test]
  fn survival_model_fit_kaplan_meier() {
    assert_eq!(
      interpret(
        "s = SurvivalModelFit[EventData[{2., 3., 3., 5., 8., 10., 12.}, \
         {0, 0, 1, 0, 1, 0, 0}]]; {s[1.], s[2.5], s[4.], s[9.], s[20.]}"
      )
      .unwrap(),
      "{1, 0.8571428571428572, 0.7142857142857144, 0.5357142857142858, 0}"
    );
  }

  /// Integer times at an exact point give an exact product.
  #[test]
  fn survival_model_fit_exact() {
    assert_eq!(
      interpret("s = SurvivalModelFit[{1, 2, 2, 4}]; {s[0], s[2], s[3.]}")
        .unwrap(),
      "{1, 0.25, 0.25}"
    );
  }

  /// Pointwise bands use Greenwood's variance on the log-log scale.
  #[test]
  fn survival_model_pointwise_bands() {
    let result = interpret(
      "s = SurvivalModelFit[EventData[{2., 3., 3., 5., 8., 10., 12.}, \
       {0, 0, 1, 0, 1, 0, 0}], ConfidenceLevel -> 0.95]; \
       {s[\"PointwiseBands\"][4.], s[\"PointwiseBands\"][1.]}",
    )
    .unwrap();
    // S = 5/7, Greenwood sum 1/42 + 1/30, z = 1.95996.
    let s: f64 = 5.0 / 7.0;
    let v: f64 = 1.0 / 42.0 + 1.0 / 30.0;
    let spread = (1.959_963_984_540_054 * v.sqrt() / s.ln()).exp();
    let (lo, hi) = (s.powf(1.0 / spread), s.powf(spread));
    let parts: Vec<f64> = result
      .replace(['{', '}'], "")
      .split(", ")
      .map(|v| v.parse().unwrap())
      .collect();
    assert!((parts[0] - lo).abs() < 1e-12, "{result}");
    assert!((parts[1] - hi).abs() < 1e-12, "{result}");
    assert_eq!(&parts[2..], &[1.0, 1.0], "{result}");
  }

  #[test]
  fn survival_model_event_matrix_plot() {
    assert_eq!(
      interpret(
        "Head[SurvivalModelFit[EventData[{1., 2.}, {0, 1}]][\
         \"EventMatrixPlot\"]]"
      )
      .unwrap(),
      "Graphics"
    );
  }

  #[test]
  fn survival_model_symbolic_time_is_piecewise() {
    assert_eq!(
      interpret("SurvivalModelFit[{1, 2}][t] /. SurvivalModel[_] -> m")
        .unwrap(),
      "Piecewise[{{0. + 0.5*Boole[t < 1] + 0.5*Boole[t < 2], t <= 2}}, 0]"
    );
  }
}
