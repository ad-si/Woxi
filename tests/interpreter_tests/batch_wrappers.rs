use super::*;

mod batch_unevaluated_wrappers {
  use super::*;

  #[test]
  fn tilde_tilde() {
    assert_eq!(interpret("TildeTilde[x]").unwrap(), "TildeTilde[x]");
  }
  #[test]
  fn notebook_close() {
    assert_eq!(interpret("NotebookClose[x]").unwrap(), "NotebookClose[x]");
  }
  #[test]
  fn failure() {
    assert_eq!(interpret("Failure[x]").unwrap(), "Failure[x]");
  }
  #[test]
  fn time_value() {
    assert_eq!(interpret("TimeValue[x]").unwrap(), "TimeValue[x]");
  }
  #[test]
  fn time_value_future_value() {
    // TimeValue[s, i, t] = s * (1 + i)^t. Future value of $1000 at 5%
    // for 3 periods is 1157.625.
    let result = interpret("TimeValue[1000, 0.05, 3]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1157.6250000000002).abs() < 1e-9, "got {val}");
  }
  // `s (1 + i)^t` holds symbolically too, so a growth curve can be
  // plotted or solved. Regression: any non-numeric part left the whole
  // call unevaluated, and a Demonstration plotting an investment against
  // time got a blank picture.
  #[test]
  fn time_value_is_symbolic_in_every_argument() {
    assert_eq!(interpret("TimeValue[s, i, t]").unwrap(), "(1 + i)^t*s");
    assert_eq!(
      interpret("TimeValue[1000, 0.05, t]").unwrap(),
      "1000*1.05^t"
    );
    assert_eq!(
      interpret("TimeValue[1000, i, 5]").unwrap(),
      "1000*(1 + i)^5"
    );
    assert_eq!(
      interpret("TimeValue[s, 0.05, 3]").unwrap(),
      "1.1576250000000001*s"
    );
    // An annuity keeps its own formula rather than being grown as a sum.
    assert_eq!(
      interpret("Round[TimeValue[Annuity[100, 10], 0.05, 0], 10^-4]").unwrap(),
      "1544347/2000"
    );
  }

  #[test]
  fn time_value_present_value() {
    // Negative t for present value: 1000 / 1.05^3.
    let result = interpret("TimeValue[1000, 0.05, -3]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 863.837598531476).abs() < 1e-9, "got {val}");
  }
  #[test]
  fn time_value_exact_rational() {
    // Exact rational inputs preserve rational arithmetic.
    assert_eq!(interpret("TimeValue[100, 1/10, 2]").unwrap(), "121");
  }
  #[test]
  fn time_value_list_of_rates_exact_match() {
    // Five rates over five periods: 1000 * Prod(1 + r_i).
    let result =
      interpret("TimeValue[1000, {0.04, 0.05, 0.06, 0.07, 0.08}, 5]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1337.6301120000003).abs() < 1e-9, "got {val}");
  }
  #[test]
  fn time_value_list_of_rates_extends_with_last() {
    // Fewer rates than periods: the last rate is repeated.
    // 1000 * 1.04 * 1.05 * 1.05 * 1.05 * 1.05 = 1264.1265.
    let result = interpret("TimeValue[1000, {0.04, 0.05}, 5]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1264.1265).abs() < 1e-9, "got {val}");
  }
  #[test]
  fn time_value_list_of_rates_truncates() {
    // More rates than periods: only the first t are used.
    let result = interpret("TimeValue[1000, {0.04, 0.05, 0.06}, 2]").unwrap();
    let val: f64 = result.parse().unwrap();
    // 1000 * 1.04 * 1.05 = 1092.
    assert!((val - 1092.0).abs() < 1e-9, "got {val}");
  }
  #[test]
  fn time_value_list_of_rates_zero_t() {
    // t = 0 → original principal unchanged.
    assert_eq!(
      interpret("TimeValue[1000, {0.04, 0.05}, 0]").unwrap(),
      "1000"
    );
  }

  #[test]
  fn time_value_annuity_pv() {
    // Audit case: PV of an annuity that pays 100 for 12 periods at 6%.
    // PMT * (1 - (1+r)^-n) / r = 100 * (1 - 1.06^-12)/0.06 ≈ 838.384...
    let result = interpret("TimeValue[Annuity[100, 12], 0.06, 0]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 838.384394038332).abs() < 1e-9, "got {val}");
  }

  #[test]
  fn time_value_annuity_fv() {
    // FV at end of term (t=n): PMT * ((1+r)^n - 1) / r.
    let result = interpret("TimeValue[Annuity[100, 12], 0.06, 12]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1686.994119725919).abs() < 1e-9, "got {val}");
  }

  #[test]
  fn time_value_cashflow_at_future() {
    // Audit case: Cashflow {0,100,200,450,300,580} valued at t=7 at 6%.
    let result =
      interpret("TimeValue[Cashflow[{0, 100, 200, 450, 300, 580}], 0.06, 7]")
        .unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1986.6044587456004).abs() < 1e-7, "got {val}");
  }

  #[test]
  fn time_value_date_list() {
    // Audit case: 1000 from 2010 to 2013 at 7.5% → 1000 * 1.075^3.
    let result =
      interpret("TimeValue[1000, 0.075, {{2013, 1, 1}, {2010, 1, 1}}]")
        .unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1242.2968749999998).abs() < 1e-9, "got {val}");
  }

  #[test]
  fn time_value_term_pairs_audit_case() {
    // Audit case: period-rate pairs with t = -4.
    // Result = 1000 / ((1+0.04)*(1+0.05)*(1+0.06)*(1+0.07)) = 807.398...
    let result = interpret(
      "TimeValue[1000, {{-4, 0.04}, {-3, 0.05}, {-2, 0.06}, {-1, 0.07}}, -4]",
    )
    .unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 807.3980918276454).abs() < 1e-7, "got {val}");
  }

  #[test]
  fn time_value_term_pairs_partial() {
    // Same pairs, t = -2: only the two rates for k >= -2 are applied.
    // 1000 / (1.06 * 1.07).
    let result = interpret(
      "TimeValue[1000, {{-4, 0.04}, {-3, 0.05}, {-2, 0.06}, {-1, 0.07}}, -2]",
    )
    .unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 881.6787162757889).abs() < 1e-7, "got {val}");
  }

  #[test]
  fn time_value_yield_curve_at_exact_node() {
    // Audit case: rule list as yield curve, {0, 10} discounts by (1+r_10)^10.
    let result = interpret(
      "TimeValue[1000, {1 -> 0.02, 2 -> 0.025, 5 -> 0.04, 10 -> 0.055}, {0, 10}]",
    )
    .unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 585.4305794276072).abs() < 1e-7, "got {val}");
  }

  #[test]
  fn time_value_yield_curve_interpolated() {
    // T=3 isn't a node: linearly interpolate between t=2 and t=5.
    // r(3) = 0.025 + 1/3*(0.04 - 0.025) = 0.030; result = 1000/1.030^3.
    let result = interpret(
      "TimeValue[1000, {1 -> 0.02, 2 -> 0.025, 5 -> 0.04, 10 -> 0.055}, {0, 3}]",
    )
    .unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 915.1416593531594).abs() < 1e-7, "got {val}");
  }

  #[test]
  fn time_value_via_effective_interest() {
    // TimeValue[1000, EffectiveInterest[0.05, 1/4], 10]
    // = 1000 * (1 + (1 + 0.05*0.25)^4 - 1)^10
    // = 1000 * 1.0125^40 ≈ 1643.6194634870124.
    let result =
      interpret("TimeValue[1000, EffectiveInterest[0.05, 1/4], 10]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1643.6194634870124).abs() < 1e-9, "got {val}");
  }
  #[test]
  fn effective_interest_quarterly() {
    // Compounded 4 times per year (period = 1/4).
    let result = interpret("EffectiveInterest[0.05, 1/4]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.050945336914062445).abs() < 1e-12, "got {val}");
  }
  #[test]
  fn effective_interest_monthly() {
    // 12 compounding periods per year → period = 1/12.
    let result = interpret("EffectiveInterest[0.05, 1/12]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.0511618978817332).abs() < 1e-12, "got {val}");
  }
  #[test]
  fn effective_interest_annual() {
    // Annual compounding leaves the rate unchanged.
    let result = interpret("EffectiveInterest[0.05, 1]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.05).abs() < 1e-12, "got {val}");
  }
  #[test]
  fn effective_interest_continuous() {
    // Period 0 → continuous compounding: e^r - 1.
    let result = interpret("EffectiveInterest[0.05, 0]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.05127109637602412).abs() < 1e-12, "got {val}");
  }
  #[test]
  fn effective_interest_symbolic() {
    // Symbolic form: -1 + (1 + p*r)^(1/p).
    assert_eq!(
      interpret("EffectiveInterest[r, p]").unwrap(),
      "-1 + (1 + p*r)^p^(-1)"
    );
  }
  #[test]
  fn effective_interest_zero_symbolic() {
    // Period 0 with symbolic rate: e^r - 1.
    assert_eq!(interpret("EffectiveInterest[r, 0]").unwrap(), "-1 + E^r");
  }
  #[test]
  fn effective_interest_listable_rate() {
    // First argument threads over a list of rates.
    let result =
      interpret("EffectiveInterest[{0.04, 0.05, 0.06}, 1/2]").unwrap();
    assert!(result.starts_with('{'), "got {result}");
    let stripped = result.trim_start_matches('{').trim_end_matches('}');
    let vals: Vec<f64> = stripped
      .split(',')
      .map(|s| s.trim().parse().unwrap())
      .collect();
    assert!((vals[0] - 0.0404).abs() < 1e-6);
    assert!((vals[1] - 0.050625).abs() < 1e-6);
    assert!((vals[2] - 0.0609).abs() < 1e-6);
  }
  #[test]
  fn line_indent() {
    assert_eq!(interpret("LineIndent[x]").unwrap(), "LineIndent[x]");
  }
  #[test]
  fn layered_graph_plot() {
    assert_eq!(
      interpret("LayeredGraphPlot[x]").unwrap(),
      "LayeredGraphPlot[x]"
    );
  }
  #[test]
  fn word_character() {
    assert_eq!(interpret("WordCharacter[x]").unwrap(), "WordCharacter[x]");
  }
  #[test]
  fn reflection_transform() {
    assert_eq!(
      interpret("ReflectionTransform[x]").unwrap(),
      "ReflectionTransform[x]"
    );
  }
  #[test]
  fn bspline_basis() {
    assert_eq!(
      interpret("BSplineBasis[x, y]").unwrap(),
      "BSplineBasis[x, y]"
    );
  }

  #[test]
  fn bspline_basis_explicit_knots() {
    // Quadratic Bezier knots give the Bernstein polynomials.
    assert_eq!(
      interpret("BSplineBasis[{2, {0, 0, 0, 1, 1, 1}}, 1, 1/4]").unwrap(),
      "3/8"
    );
    assert_eq!(
      interpret("BSplineBasis[{2, {0, 0, 0, 1, 1, 1}}, 0, 1/2]").unwrap(),
      "1/4"
    );
    // The final span is closed on the right.
    assert_eq!(
      interpret("BSplineBasis[{2, {0, 0, 0, 1, 1, 1}}, 2, 1]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("BSplineBasis[{2, {0, 0, 0, 1, 1, 1}}, 2, 2]").unwrap(),
      "0"
    );
    // Partition of unity on non-uniform interior knots.
    assert_eq!(
      interpret(
        "Sum[BSplineBasis[{3, {0, 0, 0, 0, 1/5, 2/5, 3/5, 4/5, 1, 1, 1, 1}}, j, 3/10], {j, 0, 7}]"
      )
      .unwrap(),
      "1"
    );
    // Symbolic parameter stays unevaluated.
    assert_eq!(
      interpret("BSplineBasis[{2, {0, 0, 0, 1, 1, 1}}, 1, x]").unwrap(),
      "BSplineBasis[{2, {0, 0, 0, 1, 1, 1}}, 1, x]"
    );
  }

  #[test]
  fn bspline_basis_cubic_at_half() {
    // BSplineBasis[d, x] evaluates the zeroth uniform B-spline of
    // degree d at x ∈ [0, 1]. For d = 3 the peak is at x = 1/2 with
    // value 2/3 ≈ 0.6666666666666666 (matches wolframscript).
    let result = interpret("BSplineBasis[3, 0.5]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 2.0 / 3.0).abs() < 1e-12, "got {val}");
  }

  #[test]
  fn bspline_basis_quadratic_at_half() {
    // BSplineBasis[2, 0.5] = 3/4 = 0.75.
    let result = interpret("BSplineBasis[2, 0.5]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.75).abs() < 1e-12, "got {val}");
  }

  #[test]
  fn bspline_basis_linear() {
    // d = 1: triangle peaked at 1/2 with value 1.
    let result = interpret("BSplineBasis[1, 0.5]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1.0).abs() < 1e-12, "got {val}");
    let result = interpret("BSplineBasis[1, 0.25]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.5).abs() < 1e-12, "got {val}");
  }

  #[test]
  fn bspline_basis_zero_degree() {
    // d = 0: indicator of [0, 1).
    let result = interpret("BSplineBasis[0, 0.5]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1.0).abs() < 1e-12, "got {val}");
  }

  #[test]
  fn bspline_basis_outside_support() {
    // x outside [0, 1] gives 0.
    assert_eq!(interpret("BSplineBasis[3, -0.5]").unwrap(), "0");
    assert_eq!(interpret("BSplineBasis[3, 1.5]").unwrap(), "0");
  }

  // BSplineBasis[d, i, x] — the i-th uniform B-spline basis function of degree
  // d, equal to CardinalBSplineBasis[d, (d+1)(x-1/2) - i]. Values verified
  // against wolframscript.
  #[test]
  fn bspline_basis_indexed_real() {
    let cases = [
      ("BSplineBasis[3, 0, 0.5]", 2.0 / 3.0),
      ("BSplineBasis[3, 1, 0.5]", 1.0 / 6.0),
      ("BSplineBasis[1, 0, 0.25]", 0.5),
      ("BSplineBasis[1, 1, 0.75]", 0.5),
    ];
    for (input, want) in cases {
      let val: f64 = interpret(input).unwrap().parse().unwrap();
      assert!((val - want).abs() < 1e-12, "{input}: got {val}");
    }
  }

  #[test]
  fn bspline_basis_indexed_exact() {
    // Exact x gives an exact rational.
    assert_eq!(interpret("BSplineBasis[3, 0, 1/2]").unwrap(), "2/3");
    assert_eq!(interpret("BSplineBasis[2, 1, 7/10]").unwrap(), "59/100");
  }

  #[test]
  fn bspline_basis_indexed_edges() {
    // i > d gives 0 (the shifted spline is off-support). The support-edge value
    // for a machine real is 0., strictly-outside is an exact 0.
    assert_eq!(interpret("BSplineBasis[3, 2, 0.5]").unwrap(), "0.");
    assert_eq!(interpret("BSplineBasis[3, 3, 0.5]").unwrap(), "0");
    assert_eq!(interpret("BSplineBasis[3, 5, 0.5]").unwrap(), "0");
    assert_eq!(interpret("BSplineBasis[2, 1, 0.3]").unwrap(), "0");
    // Outside the unit interval.
    assert_eq!(interpret("BSplineBasis[3, 0, 1.5]").unwrap(), "0");
  }

  #[test]
  fn bspline_basis_indexed_invalid() {
    // A negative index emits invidx and stays unevaluated.
    assert_eq!(
      interpret("BSplineBasis[3, -1, 0.5]").unwrap(),
      "BSplineBasis[3, -1, 0.5]"
    );
    // Symbolic coordinate stays unevaluated.
    assert_eq!(
      interpret("BSplineBasis[3, 0, x]").unwrap(),
      "BSplineBasis[3, 0, x]"
    );
  }
  #[test]
  fn parameter_mixture_distribution() {
    assert_eq!(
      interpret("ParameterMixtureDistribution[x, y]").unwrap(),
      "ParameterMixtureDistribution[x, y]"
    );
  }
  #[test]
  fn binary_read_list() {
    assert_eq!(
      interpret("BinaryReadList[x, y]").unwrap(),
      "BinaryReadList[x, y]"
    );
  }
  #[test]
  fn total_layer() {
    assert_eq!(interpret("TotalLayer[x]").unwrap(), "$Failed");
  }
  #[test]
  fn find_distribution_parameters() {
    assert_eq!(
      interpret("FindDistributionParameters[x, y]").unwrap(),
      "FindDistributionParameters[x, y]"
    );
  }
  #[test]
  fn find_path() {
    assert_eq!(interpret("FindPath[x, y, z]").unwrap(), "FindPath[x, y, z]");
  }
  #[test]
  fn find_peaks() {
    assert_eq!(interpret("FindPeaks[x]").unwrap(), "FindPeaks[x]");
  }
  #[test]
  fn nprobability() {
    assert_eq!(
      interpret("NProbability[x, y]").unwrap(),
      "NProbability[x, y]"
    );
  }
  #[test]
  fn net_encoder() {
    assert_eq!(interpret("NetEncoder[x]").unwrap(), "$Failed");
  }
  #[test]
  fn permutation_product() {
    assert_eq!(interpret("PermutationProduct[x]").unwrap(), "x");
  }
  #[test]
  fn syntax_information() {
    assert_eq!(interpret("SyntaxInformation[x]").unwrap(), "{}");
  }
}

mod batch_unevaluated_wrappers_2 {
  use super::*;

  #[test]
  fn dedekind_eta() {
    assert_eq!(interpret("DedekindEta[x]").unwrap(), "DedekindEta[x]");
  }
  #[test]
  fn pixel_value_positions() {
    assert_eq!(
      interpret("PixelValuePositions[x, y]").unwrap(),
      "PixelValuePositions[x, y]"
    );
  }
  #[test]
  fn weights() {
    assert_eq!(interpret("Weights[x]").unwrap(), "Weights[x]");
  }
  #[test]
  fn whitespace_character() {
    assert_eq!(
      interpret("WhitespaceCharacter[x]").unwrap(),
      "WhitespaceCharacter[x]"
    );
  }
  #[test]
  fn bar_chart_3d() {
    assert_eq!(interpret("BarChart3D[x]").unwrap(), "BarChart3D[x]");
  }
  #[test]
  fn vertical_slider() {
    assert_eq!(interpret("VerticalSlider[x]").unwrap(), "VerticalSlider[x]");
  }
  #[test]
  fn cycle_graph() {
    assert_eq!(interpret("CycleGraph[x]").unwrap(), "CycleGraph[x]");
  }
  #[test]
  fn over_dot() {
    assert_eq!(interpret("OverDot[x]").unwrap(), "OverDot[x]");
  }
  #[test]
  fn max_plot_points() {
    assert_eq!(interpret("MaxPlotPoints[x]").unwrap(), "MaxPlotPoints[x]");
  }
  #[test]
  fn launch_kernels() {
    assert_eq!(interpret("LaunchKernels[x]").unwrap(), "{}");
  }
  #[test]
  fn permutation_cycles() {
    assert_eq!(
      interpret("PermutationCycles[x]").unwrap(),
      "PermutationCycles[x]"
    );
  }
  #[test]
  fn animation_repetitions() {
    assert_eq!(
      interpret("AnimationRepetitions[x]").unwrap(),
      "AnimationRepetitions[x]"
    );
  }
  #[test]
  fn arma_process() {
    assert_eq!(interpret("ARMAProcess[x]").unwrap(), "ARMAProcess[x]");
  }
  #[test]
  fn file_name_take() {
    assert_eq!(interpret("FileNameTake[x]").unwrap(), "FileNameTake[x]");
  }
  #[test]
  fn undo_tracked_variables() {
    assert_eq!(
      interpret("UndoTrackedVariables[x]").unwrap(),
      "UndoTrackedVariables[x]"
    );
  }
  #[test]
  fn vector_color_function() {
    assert_eq!(
      interpret("VectorColorFunction[x]").unwrap(),
      "VectorColorFunction[x]"
    );
  }
  #[test]
  fn notebook_get() {
    assert_eq!(interpret("NotebookGet[x]").unwrap(), "NotebookGet[x]");
  }
  #[test]
  fn visible() {
    assert_eq!(interpret("Visible[x]").unwrap(), "Visible[x]");
  }
  #[test]
  fn truncated_distribution() {
    assert_eq!(
      interpret("TruncatedDistribution[x, y]").unwrap(),
      "TruncatedDistribution[x, y]"
    );
  }

  // ─── DiscreteUniformDistribution ───────────────────────────────────
  #[test]
  fn discrete_uniform_distribution_pdf() {
    assert_eq!(
      interpret("PDF[DiscreteUniformDistribution[{1, 10}], 5]").unwrap(),
      "1/10"
    );
  }
  #[test]
  fn discrete_uniform_distribution_pdf_outside() {
    assert_eq!(
      interpret("PDF[DiscreteUniformDistribution[{1, 10}], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("PDF[DiscreteUniformDistribution[{1, 10}], 11]").unwrap(),
      "0"
    );
  }
  #[test]
  fn discrete_uniform_distribution_cdf() {
    assert_eq!(
      interpret("CDF[DiscreteUniformDistribution[{1, 10}], 5]").unwrap(),
      "1/2"
    );
  }
  #[test]
  fn discrete_uniform_distribution_cdf_edges() {
    assert_eq!(
      interpret("CDF[DiscreteUniformDistribution[{1, 10}], 0]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("CDF[DiscreteUniformDistribution[{1, 10}], 10]").unwrap(),
      "1"
    );
  }
  #[test]
  fn discrete_uniform_distribution_mean() {
    assert_eq!(
      interpret("Mean[DiscreteUniformDistribution[{1, 10}]]").unwrap(),
      "11/2"
    );
  }
  #[test]
  fn discrete_uniform_distribution_variance() {
    assert_eq!(
      interpret("Variance[DiscreteUniformDistribution[{1, 10}]]").unwrap(),
      "33/4"
    );
  }
  // Symbolic variance is (n^2 - 1)/12 for n = imax - imin + 1 equally-likely
  // values, matching wolframscript's ((1 - a + b)^2 - 1)/12 form.
  #[test]
  fn discrete_uniform_distribution_variance_symbolic() {
    assert_eq!(
      interpret("Variance[DiscreteUniformDistribution[{a, b}]]").unwrap(),
      "(-1 + (1 - a + b)^2)/12"
    );
  }

  // ─── PositiveDefiniteMatrixQ ───────────────────────────────────────
  #[test]
  fn positive_definite_matrix_q_true() {
    assert_eq!(
      interpret("PositiveDefiniteMatrixQ[{{2, -1}, {-1, 2}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn positive_definite_matrix_q_false() {
    assert_eq!(
      interpret("PositiveDefiniteMatrixQ[{{1, 2}, {2, 1}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn positive_definite_matrix_q_identity() {
    assert_eq!(
      interpret("PositiveDefiniteMatrixQ[IdentityMatrix[3]]").unwrap(),
      "True"
    );
  }
  #[test]
  fn positive_definite_matrix_q_zero() {
    assert_eq!(
      interpret("PositiveDefiniteMatrixQ[{{0}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn positive_definite_matrix_q_scalar() {
    assert_eq!(interpret("PositiveDefiniteMatrixQ[{{5}}]").unwrap(), "True");
  }
  #[test]
  fn positive_definite_matrix_q_diagonal() {
    assert_eq!(
      interpret("PositiveDefiniteMatrixQ[{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}]")
        .unwrap(),
      "True"
    );
  }
  // Definiteness predicates answer False (no error, not unevaluated) for a
  // scalar, vector, or non-square matrix, matching wolframscript.
  #[test]
  fn positive_definite_matrix_q_non_matrix() {
    assert_eq!(interpret("PositiveDefiniteMatrixQ[5]").unwrap(), "False");
    assert_eq!(
      interpret("PositiveDefiniteMatrixQ[{1, 2, 3}]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PositiveDefiniteMatrixQ[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn positive_semidefinite_matrix_q_non_matrix() {
    assert_eq!(
      interpret("PositiveSemidefiniteMatrixQ[5]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PositiveSemidefiniteMatrixQ[{1, 2}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn negative_definite_matrix_q_non_matrix() {
    assert_eq!(interpret("NegativeDefiniteMatrixQ[5]").unwrap(), "False");
    assert_eq!(
      interpret("NegativeDefiniteMatrixQ[{{-2, 0}, {0, -3}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn negative_semidefinite_matrix_q_non_matrix() {
    assert_eq!(
      interpret("NegativeSemidefiniteMatrixQ[5]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("NegativeSemidefiniteMatrixQ[{1, 2, 3}]").unwrap(),
      "False"
    );
  }

  // ─── IndefiniteMatrixQ ─────────────────────────────────────────────
  #[test]
  fn indefinite_matrix_q_true_diag() {
    // Eigenvalues -1 and 1: both signs present.
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{-1, 0}, {0, 1}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn indefinite_matrix_q_positive_definite() {
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{2, 0}, {0, 1}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn indefinite_matrix_q_negative_definite() {
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{-2, 0}, {0, -1}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn indefinite_matrix_q_semidefinite_zero_eigenvalue() {
    // Eigenvalues 1 and 0: positive + zero is not indefinite.
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{1, 0}, {0, 0}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn indefinite_matrix_q_offdiagonal() {
    // Eigenvalues 1 and -1.
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{0, 1}, {1, 0}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn indefinite_matrix_q_nonsymmetric_real_eigenvalues() {
    // [[1,2],[3,4]] -> Hermitian part eigenvalues straddle zero.
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{1, 2}, {3, 4}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn indefinite_matrix_q_uses_hermitian_part_not_eigenvalues() {
    // Nilpotent matrix: eigenvalues are both 0, but the Hermitian part
    // {{0,1},{1,0}} has eigenvalues -1 and 1, so WL reports True.
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{0, 2}, {0, 0}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn indefinite_matrix_q_complex_eigenvalues_false() {
    // Rotation matrix has purely imaginary eigenvalues; Hermitian part is
    // all zeros, so it is not indefinite.
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{0, -1}, {1, 0}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn indefinite_matrix_q_three_by_three() {
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{1, 2, 0}, {0, 3, 0}, {0, 0, -1}}]")
        .unwrap(),
      "True"
    );
  }
  #[test]
  fn indefinite_matrix_q_real_valued() {
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{1.5, 0}, {0, -2.5}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn indefinite_matrix_q_scalar_matrix() {
    assert_eq!(interpret("IndefiniteMatrixQ[{{-3}}]").unwrap(), "False");
  }
  #[test]
  fn indefinite_matrix_q_nonsquare() {
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn indefinite_matrix_q_vector() {
    assert_eq!(interpret("IndefiniteMatrixQ[{1, 2, 3}]").unwrap(), "False");
  }
  #[test]
  fn indefinite_matrix_q_symbolic_unknown_sign() {
    // The sign of `a` is unknown, so it is not *explicitly* indefinite.
    assert_eq!(
      interpret("IndefiniteMatrixQ[{{a, 0}, {0, 1}}]").unwrap(),
      "False"
    );
  }

  // ─── MovingMap ─────────────────────────────────────────────────────
  #[test]
  fn moving_map_total() {
    assert_eq!(
      interpret("MovingMap[Total, {1, 2, 3, 4, 5}, 2]").unwrap(),
      "{6, 9, 12}"
    );
  }
  #[test]
  fn moving_map_mean() {
    assert_eq!(
      interpret("MovingMap[Mean, {1, 2, 3, 4, 5}, 3]").unwrap(),
      "{5/2, 7/2}"
    );
  }
  // Regression: MovingMap must apply pure functions to each window, not just
  // named symbols.
  #[test]
  fn moving_map_pure_function() {
    assert_eq!(
      interpret("MovingMap[(#[[1]]*#[[2]]) &, {1, 2, 3, 4}, 1]").unwrap(),
      "{2, 6, 12}"
    );
    assert_eq!(
      interpret("MovingMap[Total[#]^2 &, {1, 2, 3, 4}, 1]").unwrap(),
      "{9, 25, 49}"
    );
  }
  // A single-element window spec {r} matches the scalar r for a 1-D list.
  #[test]
  fn moving_map_single_element_window_spec() {
    assert_eq!(
      interpret("MovingMap[Total, {1, 2, 3, 4, 5, 6}, {1}]").unwrap(),
      "{3, 5, 7, 9, 11}"
    );
    assert_eq!(
      interpret("MovingMap[Total, {1, 2, 3, 4, 5, 6}, {2}]").unwrap(),
      "{6, 9, 12, 15}"
    );
  }

  // MovingMap[f, list, n, padding] extends the data n elements to the left,
  // so every input position gets a window and the result keeps the input's
  // length. Identity shows the windows themselves; values verified against
  // wolframscript.
  #[test]
  fn moving_map_padding_modes() {
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3}, 1, \"Fixed\"]").unwrap(),
      "{{1, 1}, {1, 2}, {2, 3}}"
    );
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3}, 1, \"Periodic\"]").unwrap(),
      "{{3, 1}, {1, 2}, {2, 3}}"
    );
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3}, 1, \"Reflected\"]").unwrap(),
      "{{2, 1}, {1, 2}, {2, 3}}"
    );
    // Anything that is not a named mode is a constant fill.
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3}, 1, 0]").unwrap(),
      "{{0, 1}, {1, 2}, {2, 3}}"
    );
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3, 4, 5}, 2, x]").unwrap(),
      "{{x, x, 1}, {x, 1, 2}, {1, 2, 3}, {2, 3, 4}, {3, 4, 5}}"
    );
    // A bare symbol names the mode just as the string does.
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3}, 1, Fixed]").unwrap(),
      "{{1, 1}, {1, 2}, {2, 3}}"
    );
  }

  #[test]
  fn moving_map_padding_over_a_wider_window() {
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3, 4, 5}, 2, \"Fixed\"]").unwrap(),
      "{{1, 1, 1}, {1, 1, 2}, {1, 2, 3}, {2, 3, 4}, {3, 4, 5}}"
    );
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3, 4, 5}, 2, \"Periodic\"]")
        .unwrap(),
      "{{4, 5, 1}, {5, 1, 2}, {1, 2, 3}, {2, 3, 4}, {3, 4, 5}}"
    );
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3, 4, 5}, 2, \"Reflected\"]")
        .unwrap(),
      "{{3, 2, 1}, {2, 1, 2}, {1, 2, 3}, {2, 3, 4}, {3, 4, 5}}"
    );
  }

  // A window wider than the data keeps wrapping / mirroring.
  #[test]
  fn moving_map_padding_wider_than_the_data() {
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3}, 5, \"Fixed\"]").unwrap(),
      "{{1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 2, 3}}"
    );
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3}, 4, \"Periodic\"]").unwrap(),
      "{{3, 1, 2, 3, 1}, {1, 2, 3, 1, 2}, {2, 3, 1, 2, 3}}"
    );
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3}, 4, \"Reflected\"]").unwrap(),
      "{{1, 2, 3, 2, 1}, {2, 3, 2, 1, 2}, {3, 2, 1, 2, 3}}"
    );
  }

  // `None` adds no elements, so the leading windows are simply shorter.
  #[test]
  fn moving_map_padding_none_leaves_short_windows() {
    assert_eq!(
      interpret("MovingMap[Identity, {1, 2, 3}, 1, None]").unwrap(),
      "{{1}, {1, 2}, {2, 3}}"
    );
  }

  #[test]
  fn moving_map_padding_applies_the_function() {
    assert_eq!(
      interpret("MovingMap[Total, {1, 2, 3, 4, 5}, 1, \"Fixed\"]").unwrap(),
      "{2, 3, 5, 7, 9}"
    );
    assert_eq!(
      interpret("MovingMap[Total, {1, 2, 3, 4, 5}, 1, \"Periodic\"]").unwrap(),
      "{6, 3, 5, 7, 9}"
    );
    assert_eq!(
      interpret("MovingMap[Total, {1, 2, 3, 4, 5}, 1, \"Reflected\"]").unwrap(),
      "{3, 3, 5, 7, 9}"
    );
    assert_eq!(
      interpret("MovingMap[Total, {1, 2, 3, 4, 5}, 1, 0]").unwrap(),
      "{1, 3, 5, 7, 9}"
    );
    // The window spec may still be given as a one-element list.
    assert_eq!(
      interpret("MovingMap[Total, {1, 2, 3}, {1}, \"Fixed\"]").unwrap(),
      "{2, 3, 5}"
    );
  }

  // ─── Unevaluated batch ────────────────────────────────────────────
  #[test]
  fn notebook_find() {
    assert_eq!(interpret("NotebookFind[x]").unwrap(), "NotebookFind[x]");
  }
  #[test]
  fn classifier_measurements() {
    assert_eq!(
      interpret("ClassifierMeasurements[x, y]").unwrap(),
      "ClassifierMeasurements[x, y]"
    );
  }
  #[test]
  fn estimated_process() {
    assert_eq!(
      interpret("EstimatedProcess[x]").unwrap(),
      "EstimatedProcess[x]"
    );
  }
  #[test]
  fn highlight_mesh() {
    assert_eq!(interpret("HighlightMesh[x]").unwrap(), "HighlightMesh[x]");
  }
  #[test]
  fn animator() {
    assert_eq!(interpret("Animator[x]").unwrap(), "Animator[x]");
  }
  #[test]
  fn auto_scroll() {
    assert_eq!(interpret("AutoScroll[x]").unwrap(), "AutoScroll[x]");
  }
  #[test]
  fn confidence_level() {
    assert_eq!(
      interpret("ConfidenceLevel[x]").unwrap(),
      "ConfidenceLevel[x]"
    );
  }
  // A list of polynomials gives a rule list for each, and a monomial order
  // can be named.
  #[test]
  fn coefficient_rules_lists_and_orders() {
    assert_eq!(
      interpret("CoefficientRules[{1 - x^2, 2 x + 3}, x]").unwrap(),
      "{{{2} -> -1, {0} -> 1}, {{1} -> 2, {0} -> 3}}"
    );
    assert_eq!(interpret("CoefficientRules[{}, x]").unwrap(), "{}");
    assert_eq!(
      interpret(
        "CoefficientRules[x^2 y + x y^2 + y^3 + x, {x, y}, \
         \"DegreeReverseLexicographic\"]"
      )
      .unwrap(),
      "{{2, 1} -> 1, {1, 2} -> 1, {0, 3} -> 1, {1, 0} -> 1}"
    );
    assert_eq!(
      interpret(
        "CoefficientRules[x^2 y + x y^2 + x^3, {x, y}, \"NegativeLexicographic\"]"
      )
      .unwrap(),
      "{{1, 2} -> 1, {2, 1} -> 1, {3, 0} -> 1}"
    );
    let r = woxi::interpret_with_stdout("CoefficientRules[x + 1, x, \"Foo\"]")
      .unwrap();
    assert_eq!(r.result, "CoefficientRules[1 + x, x, Foo]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("CoefficientRules::mnmord1")),
      "{:?}",
      r.warnings
    );
  }

  #[test]
  fn coefficient_rules() {
    // Single variable, single term
    assert_eq!(interpret("CoefficientRules[x, x]").unwrap(), "{{1} -> 1}");
    // Single variable polynomial
    assert_eq!(
      interpret("CoefficientRules[x^2 + 3*x + 5, x]").unwrap(),
      "{{2} -> 1, {1} -> 3, {0} -> 5}"
    );
    // Symbolic coefficients
    assert_eq!(
      interpret("CoefficientRules[a*x^2 + b*x + c, x]").unwrap(),
      "{{2} -> a, {1} -> b, {0} -> c}"
    );
    // Multivariate
    assert_eq!(
      interpret("CoefficientRules[(x + y)^3, {x, y}]").unwrap(),
      "{{3, 0} -> 1, {2, 1} -> 3, {1, 2} -> 3, {0, 3} -> 1}"
    );
    // Constant polynomial
    assert_eq!(interpret("CoefficientRules[5, x]").unwrap(), "{{0} -> 5}");
    // Zero polynomial
    assert_eq!(interpret("CoefficientRules[0, x]").unwrap(), "{}");
    // Variable list form, single variable
    assert_eq!(
      interpret("CoefficientRules[x^2 + 3*x + 5, {x}]").unwrap(),
      "{{2} -> 1, {1} -> 3, {0} -> 5}"
    );
    // Mixed multivariate
    assert_eq!(
      interpret("CoefficientRules[x^2 + y^2 + 1, {x, y}]").unwrap(),
      "{{2, 0} -> 1, {0, 2} -> 1, {0, 0} -> 1}"
    );
    // Multivariate with symbolic coefficients
    assert_eq!(
      interpret("CoefficientRules[a*x^2*y + b*x + c*y^3, {x, y}]").unwrap(),
      "{{2, 1} -> a, {1, 0} -> b, {0, 3} -> c}"
    );
    // Non-variable second arg returns unevaluated
    assert_eq!(
      interpret("CoefficientRules[x, 5]").unwrap(),
      "CoefficientRules[x, 5]"
    );
  }
  #[test]
  fn from_coefficient_rules() {
    // Inverse of CoefficientRules: build a polynomial from exponent-vector rules.
    assert_eq!(
      interpret("FromCoefficientRules[{{2, 0} -> 1, {1, 1} -> 1}, {x, y}]")
        .unwrap(),
      "x^2 + x*y"
    );
    assert_eq!(
      interpret(
        "FromCoefficientRules[{{0, 0} -> 3, {1, 0} -> 2, {0, 2} -> 5}, {x, y}]"
      )
      .unwrap(),
      "3 + 2*x + 5*y^2"
    );
    // Single variable.
    assert_eq!(
      interpret("FromCoefficientRules[{{2} -> 1, {0} -> 4}, {x}]").unwrap(),
      "4 + x^2"
    );
    // Symbolic coefficients.
    assert_eq!(
      interpret(
        "FromCoefficientRules[{{2, 0} -> a, {1, 1} -> b, {0, 2} -> c}, {x, y}]"
      )
      .unwrap(),
      "a*x^2 + b*x*y + c*y^2"
    );
    // Round-trips with CoefficientRules.
    assert_eq!(
      interpret(
        "FromCoefficientRules[CoefficientRules[x^3 + 2*x*y^2 + 7, {x, y}], \
         {x, y}]"
      )
      .unwrap(),
      "7 + x^3 + 2*x*y^2"
    );
    // Empty rule list is the zero polynomial.
    assert_eq!(interpret("FromCoefficientRules[{}, {x, y}]").unwrap(), "0");
    // Alternate variable names.
    assert_eq!(
      interpret("FromCoefficientRules[{{3, 1} -> 1}, {u, v}]").unwrap(),
      "u^3*v"
    );
  }
  #[test]
  fn coefficient_rules_one_arg() {
    // One-argument form auto-detects variables via Variables[poly].
    assert_eq!(
      interpret("CoefficientRules[(x + y)^3]").unwrap(),
      "{{3, 0} -> 1, {2, 1} -> 3, {1, 2} -> 3, {0, 3} -> 1}"
    );
    assert_eq!(
      interpret("CoefficientRules[x^2 + 2*x + 1]").unwrap(),
      "{{2} -> 1, {1} -> 2, {0} -> 1}"
    );
    // Variable order follows Variables[]: Variables[a*x^2 + b] == {b, a, x}.
    assert_eq!(
      interpret("CoefficientRules[a*x^2 + b]").unwrap(),
      "{{1, 0, 0} -> 1, {0, 1, 2} -> 1}"
    );
    // Variables[3*x^2*y + 2*y] == {y, x}.
    assert_eq!(
      interpret("CoefficientRules[3*x^2*y + 2*y]").unwrap(),
      "{{1, 2} -> 3, {1, 0} -> 2}"
    );
    // Constant polynomial: empty exponent vector.
    assert_eq!(interpret("CoefficientRules[5]").unwrap(), "{{} -> 5}");
    // Zero polynomial.
    assert_eq!(interpret("CoefficientRules[0]").unwrap(), "{}");
  }
  #[test]
  fn thinning() {
    assert_eq!(interpret("Thinning[x]").unwrap(), "Thinning[x]");
  }
  #[test]
  fn erosion() {
    assert_eq!(interpret("Erosion[x]").unwrap(), "Erosion[x]");
  }
  #[test]
  fn tolerance() {
    assert_eq!(interpret("Tolerance[x]").unwrap(), "Tolerance[x]");
  }
  #[test]
  fn net_initialize() {
    assert_eq!(interpret("NetInitialize[x]").unwrap(), "NetInitialize[x]");
  }
  #[test]
  fn boundary_mesh_region() {
    assert_eq!(
      interpret("BoundaryMeshRegion[x]").unwrap(),
      "BoundaryMeshRegion[x]"
    );
  }
  #[test]
  fn geometric_brownian_motion_process() {
    assert_eq!(
      interpret("GeometricBrownianMotionProcess[x]").unwrap(),
      "GeometricBrownianMotionProcess[x]"
    );
  }
  #[test]
  fn boolean_convert() {
    // Simple pass-through
    assert_eq!(interpret("BooleanConvert[x]").unwrap(), "x");
    assert_eq!(interpret("BooleanConvert[a || b]").unwrap(), "a || b");
    assert_eq!(interpret("BooleanConvert[a && b]").unwrap(), "a && b");
    // Default (DNF): eliminate compound connectives
    assert_eq!(
      interpret("BooleanConvert[Implies[a, b]]").unwrap(),
      " !a || b"
    );
    assert_eq!(
      interpret("BooleanConvert[Nand[a, b]]").unwrap(),
      " !a ||  !b"
    );
    assert_eq!(
      interpret("BooleanConvert[Nor[a, b]]").unwrap(),
      " !a &&  !b"
    );
    // CNF form
    assert_eq!(
      interpret("BooleanConvert[Implies[a, b], \"CNF\"]").unwrap(),
      " !a || b"
    );
    assert_eq!(
      interpret("BooleanConvert[a && b, \"CNF\"]").unwrap(),
      "a && b"
    );
    // CNF with Or subterms must display with parens
    assert_eq!(
      interpret(r#"BooleanConvert[a || (b && c), "CNF"]"#).unwrap(),
      "(a || b) && (a || c)"
    );
    assert_eq!(
      interpret(r#"BooleanConvert[(a && b) || (c && d), "CNF"]"#).unwrap(),
      "(a || c) && (a || d) && (b || c) && (b || d)"
    );
  }
  // The "AND"/"OR" forms express the result with only And+Not or Or+Not,
  // eliminating the other connective by De Morgan.
  #[test]
  fn boolean_convert_and_or_forms() {
    // AND form: no Or connective may appear.
    assert_eq!(
      interpret(r#"BooleanConvert[Implies[a, b], "AND"]"#).unwrap(),
      " !(a &&  !b)"
    );
    assert_eq!(
      interpret(r#"BooleanConvert[a || b, "AND"]"#).unwrap(),
      " !( !a &&  !b)"
    );
    assert_eq!(
      interpret(r#"BooleanConvert[a && b, "AND"]"#).unwrap(),
      "a && b"
    );
    assert_eq!(
      interpret(r#"BooleanConvert[a && b || c, "AND"]"#).unwrap(),
      " !( !a &&  !c) &&  !( !b &&  !c)"
    );
    assert_eq!(
      interpret(r#"BooleanConvert[Xor[a, b], "AND"]"#).unwrap(),
      " !(a && b) &&  !( !a &&  !b)"
    );
    // OR form: no And connective may appear.
    assert_eq!(
      interpret(r#"BooleanConvert[a && b, "OR"]"#).unwrap(),
      " !( !a ||  !b)"
    );
    assert_eq!(
      interpret(r#"BooleanConvert[a || b, "OR"]"#).unwrap(),
      "a || b"
    );
    assert_eq!(
      interpret(r#"BooleanConvert[a && b || c, "OR"]"#).unwrap(),
      " !( !a ||  !b) || c"
    );
    assert_eq!(
      interpret(r#"BooleanConvert[Xor[a, b], "OR"]"#).unwrap(),
      " !( !a || b) ||  !(a ||  !b)"
    );
  }
  #[test]
  fn boolean_counting_function_exactly_k() {
    // {k} → exactly k vars true. Natural DNF of size-k minterms, in lex
    // order over which variables are true.
    assert_eq!(
      interpret("BooleanCountingFunction[{2}, {a, b, c}]").unwrap(),
      "(a && b &&  !c) || (a &&  !b && c) || ( !a && b && c)"
    );
    assert_eq!(
      interpret("BooleanCountingFunction[{0}, {a, b, c}]").unwrap(),
      " !a &&  !b &&  !c"
    );
    assert_eq!(
      interpret("BooleanCountingFunction[{3}, {a, b, c}]").unwrap(),
      "a && b && c"
    );
    assert_eq!(
      interpret("BooleanCountingFunction[{1}, {a, b}]").unwrap(),
      "(a &&  !b) || ( !a && b)"
    );
    assert_eq!(
      interpret("BooleanCountingFunction[{2}, {a, b, c, d}]").unwrap(),
      "(a && b &&  !c &&  !d) || (a &&  !b && c &&  !d) || (a &&  !b &&  !c && d) || ( !a && b && c &&  !d) || ( !a && b &&  !c && d) || ( !a &&  !b && c && d)"
    );
  }

  #[test]
  fn boolean_counting_function_at_most_k() {
    // Plain integer k_max → at most k_max true. Equivalent to "at least
    // (n - k_max) false"; emit as Or of (n - k_max)-subsets of negated
    // variables (in lex order over the subset's variables).
    assert_eq!(
      interpret("BooleanCountingFunction[2, {a, b, c}]").unwrap(),
      " !a ||  !b ||  !c"
    );
    assert_eq!(
      interpret("BooleanCountingFunction[1, {a, b, c}]").unwrap(),
      "( !a &&  !b) || ( !a &&  !c) || ( !b &&  !c)"
    );
    assert_eq!(
      interpret("BooleanCountingFunction[0, {a, b, c}]").unwrap(),
      " !a &&  !b &&  !c"
    );
  }

  #[test]
  fn boolean_counting_function_between() {
    // {k_min, k_max} with k_min == 0 collapses to the "at most k_max"
    // pattern, so its output coincides with wolframscript's.
    assert_eq!(
      interpret("BooleanCountingFunction[{0, 2}, {a, b, c}]").unwrap(),
      " !a ||  !b ||  !c"
    );
  }

  #[test]
  fn boolean_counting_function_huge_counts() {
    // Found by fuzzing: the spec check enumerated every count up to the
    // number of variables (capacity overflow for 10^20), and a stepped
    // spec looped up to k_max even past the variables.
    assert_eq!(
      interpret("BooleanCountingFunction[10^20, 10^20]").unwrap(),
      "BooleanCountingFunction[100000000000000000000, 100000000000000000000]"
    );
    assert_eq!(
      interpret("BooleanCountingFunction[{0, 10^18, 1}, {a, b}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("BooleanCountingFunction[{1, 10^20}, 3][True, False, True]")
        .unwrap(),
      "True"
    );
    // Counts entirely past the variables never match (the lower bound used
    // to be clamped down to the variable count, matching "exactly n").
    assert_eq!(
      interpret("BooleanCountingFunction[{5, 7}, {a, b, c}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn boolean_counting_function_audit_case_evaluates() {
    // Audit regression: previously returned unevaluated. Now produces a
    // minimized DNF that is logically equivalent to "between 2 and 3 of
    // {a, b, c, d}". The exact term selection differs from
    // wolframscript (whose BooleanCountingFunction emits a non-minimal
    // 7-term cover); Woxi runs the input through its full Quine-McCluskey
    // minimizer instead.
    let result =
      interpret("BooleanCountingFunction[{2, 3}, {a, b, c, d}]").unwrap();
    // Output is an Or of And terms — not unevaluated.
    assert!(
      result.contains("||"),
      "expected Or-form DNF, got `{result}`"
    );
    assert!(
      !result.starts_with("BooleanCountingFunction"),
      "still unevaluated: {result}"
    );
  }

  #[test]
  fn select_components() {
    assert_eq!(
      interpret("SelectComponents[x]").unwrap(),
      "SelectComponents[x]"
    );
  }
  #[test]
  fn mesh_cell_style() {
    assert_eq!(interpret("MeshCellStyle[x]").unwrap(), "MeshCellStyle[x]");
  }
  #[test]
  fn notebook_put() {
    assert_eq!(interpret("NotebookPut[x]").unwrap(), "NotebookPut[x]");
  }
  #[test]
  fn text_sentences() {
    assert_eq!(interpret("TextSentences[x]").unwrap(), "TextSentences[x]");
  }
  #[test]
  fn polynomial_reduce() {
    assert_eq!(interpret("PolynomialReduce[x, y]").unwrap(), "{{0}, x}");
  }
  #[test]
  fn cumulant_unevaluated() {
    assert_eq!(interpret("Cumulant[x]").unwrap(), "Cumulant[x]");
  }
  #[test]
  fn three_j_symbol() {
    assert_eq!(
      interpret("ThreeJSymbol[x, y]").unwrap(),
      "ThreeJSymbol[x, y]"
    );
  }
  #[test]
  fn copy_file() {
    assert_eq!(interpret("CopyFile[x]").unwrap(), "CopyFile[x]");
  }
  #[test]
  fn create_directory() {
    assert_eq!(interpret("CreateDirectory[x]").unwrap(), "$Failed");
  }

  // ─── DiscreteDelta ─────────────────────────────────────────────────
  #[test]
  fn discrete_delta_zero() {
    assert_eq!(interpret("DiscreteDelta[0]").unwrap(), "1");
  }
  #[test]
  fn discrete_delta_nonzero() {
    assert_eq!(interpret("DiscreteDelta[1]").unwrap(), "0");
  }
  #[test]
  fn discrete_delta_multiple_zeros() {
    assert_eq!(interpret("DiscreteDelta[0, 0]").unwrap(), "1");
  }
  #[test]
  fn discrete_delta_mixed() {
    assert_eq!(interpret("DiscreteDelta[0, 1]").unwrap(), "0");
  }
  #[test]
  fn discrete_delta_no_args() {
    assert_eq!(interpret("DiscreteDelta[]").unwrap(), "1");
  }
  #[test]
  fn discrete_delta_symbolic() {
    assert_eq!(interpret("DiscreteDelta[x]").unwrap(), "DiscreteDelta[x]");
  }

  // ─── Unevaluated batch 5 ──────────────────────────────────────────
  #[test]
  fn magnify() {
    assert_eq!(interpret("Magnify[x]").unwrap(), "Magnify[x]");
  }
  #[test]
  fn script_baseline_shifts() {
    assert_eq!(
      interpret("ScriptBaselineShifts[x]").unwrap(),
      "ScriptBaselineShifts[x]"
    );
  }
  #[test]
  fn line_spacing() {
    assert_eq!(interpret("LineSpacing[x]").unwrap(), "LineSpacing[x]");
  }
  #[test]
  fn function_range() {
    assert_eq!(
      interpret("FunctionRange[x, y]").unwrap(),
      "FunctionRange[x, y]"
    );
  }
  #[test]
  fn sector_origin() {
    assert_eq!(interpret("SectorOrigin[x]").unwrap(), "SectorOrigin[x]");
  }
  #[test]
  fn max_training_rounds() {
    assert_eq!(
      interpret("MaxTrainingRounds[x]").unwrap(),
      "MaxTrainingRounds[x]"
    );
  }
  #[test]
  fn polar_axes() {
    assert_eq!(interpret("PolarAxes[x]").unwrap(), "PolarAxes[x]");
  }
  #[test]
  fn polynomial_gcd() {
    // Coprime polynomials in different variables
    assert_eq!(interpret("PolynomialGCD[x, y]").unwrap(), "1");
    // Basic GCD: (x-1) is common factor
    assert_eq!(
      interpret("PolynomialGCD[x^2 - 1, x - 1]").unwrap(),
      "-1 + x"
    );
    // GCD of x^2-1 = (x-1)(x+1) and x^2-2x+1 = (x-1)^2
    assert_eq!(
      interpret("PolynomialGCD[x^2 - 1, x^2 - 2x + 1]").unwrap(),
      "-1 + x"
    );
    // GCD with numeric content: 6x^2+3x=3x(2x+1), 4x^2+2x=2x(2x+1)
    assert_eq!(
      interpret("PolynomialGCD[6*x^2 + 3*x, 4*x^2 + 2*x]").unwrap(),
      "x + 2*x^2"
    );
    // Integer GCD
    assert_eq!(interpret("PolynomialGCD[12, 8]").unwrap(), "4");
    // x^3-1 = (x-1)(x^2+x+1), x^2-1 = (x-1)(x+1)
    assert_eq!(
      interpret("PolynomialGCD[x^3 - 1, x^2 - 1]").unwrap(),
      "-1 + x"
    );
    // (x+1)^2 and (x+1)(x+2)
    assert_eq!(
      interpret("PolynomialGCD[x^2 + 2*x + 1, x^2 + 3*x + 2]").unwrap(),
      "1 + x"
    );
    // 2(x+1) and (x-1)(x+1)
    assert_eq!(
      interpret("PolynomialGCD[2*x + 2, x^2 - 1]").unwrap(),
      "1 + x"
    );
    // Power GCD
    assert_eq!(interpret("PolynomialGCD[x^2, x^3]").unwrap(), "x^2");
    // Zero case
    assert_eq!(interpret("PolynomialGCD[0, x^2 + 1]").unwrap(), "1 + x^2");
    // GCD with itself
    assert_eq!(interpret("PolynomialGCD[x + 1, x + 1]").unwrap(), "1 + x");
    // Coprime polynomials
    assert_eq!(interpret("PolynomialGCD[x + 1, x + 2]").unwrap(), "1");
  }
  #[test]
  fn polynomial_gcd_modulus() {
    // Over GF(2), x^2-1 = (x+1)^2 and x-1 = x+1, so the GCD is x+1.
    assert_eq!(
      interpret("PolynomialGCD[x^2 - 1, x - 1, Modulus -> 2]").unwrap(),
      "1 + x"
    );
    // x^3+x = x(x^2+1) and x^2+1 = (x+1)^2 over GF(2); GCD x^2+1.
    assert_eq!(
      interpret("PolynomialGCD[x^3 + x, x^2 + 1, Modulus -> 2]").unwrap(),
      "1 + x^2"
    );
    // Over GF(3), x^4-1 and x^2-1 share x^2-1 == x^2+2.
    assert_eq!(
      interpret("PolynomialGCD[x^4 - 1, x^2 - 1, Modulus -> 3]").unwrap(),
      "2 + x^2"
    );
    // The result is monic: 2x^2+2 has its leading coefficient normalized.
    assert_eq!(
      interpret("PolynomialGCD[2x^2 + 2, x + 1, Modulus -> 5]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("PolynomialGCD[x^3 - 1, x^2 - 1, Modulus -> 7]").unwrap(),
      "6 + x"
    );
    // Coprime over GF(2) gives 1.
    assert_eq!(
      interpret("PolynomialGCD[x^2 + 1, x, Modulus -> 2]").unwrap(),
      "1"
    );
    // The modulus folds across three or more polynomials.
    assert_eq!(
      interpret("PolynomialGCD[x^2 - 1, x^3 - 1, x^4 - 1, Modulus -> 2]")
        .unwrap(),
      "1 + x"
    );
    // Without a modulus the ordinary integer-content GCD is unaffected.
    assert_eq!(
      interpret("PolynomialGCD[x^2 - 1, x - 1]").unwrap(),
      "-1 + x"
    );
  }
  #[test]
  fn system_dialog_input() {
    assert_eq!(
      interpret("SystemDialogInput[x]").unwrap(),
      "SystemDialogInput[x]"
    );
  }
  #[test]
  fn ar_process() {
    assert_eq!(interpret("ARProcess[x]").unwrap(), "ARProcess[x]");
  }
  #[test]
  fn discrete_wavelet_transform() {
    assert_eq!(
      interpret("DiscreteWaveletTransform[x]").unwrap(),
      "DiscreteWaveletTransform[x]"
    );
  }
  #[test]
  fn relation_graph() {
    assert_eq!(interpret("RelationGraph[x]").unwrap(), "RelationGraph[x]");
  }
  #[test]
  fn image_partition() {
    assert_eq!(interpret("ImagePartition[x]").unwrap(), "ImagePartition[x]");
  }
  #[test]
  fn petersen_graph() {
    assert_eq!(interpret("PetersenGraph[x]").unwrap(), "PetersenGraph[x]");
  }
  #[test]
  fn petersen_graph_classic() {
    // The classic Petersen graph has 10 vertices and 15 edges.
    assert_eq!(interpret("Head[PetersenGraph[]]").unwrap(), "Graph");
    assert_eq!(
      interpret("Length[VertexList[PetersenGraph[]]]").unwrap(),
      "10"
    );
    assert_eq!(
      interpret("Length[EdgeList[PetersenGraph[]]]").unwrap(),
      "15"
    );
  }
  #[test]
  fn petersen_graph_with_options() {
    // Audit case: PetersenGraph[5, 2, VertexSize -> {1 -> Medium}].
    assert_eq!(
      interpret("Head[PetersenGraph[5, 2, VertexSize -> {1 -> Medium}]]")
        .unwrap(),
      "Graph"
    );
  }
  #[test]
  fn graph_plot_honors_plot_range_with_vertex_coordinates() {
    // With an explicit PlotRange the vertices keep their place in the
    // window instead of being stretched to fill it (the 359 px drawing
    // area a bare picture leaves, a point short on its right and bottom).
    let svg = interpret(
      "ExportString[GraphPlot[{1 -> 2}, VertexCoordinates -> {{0, 0}, {1, 0}}, PlotRange -> {{-1, 1}, {-1, 1}}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("cx=\"179.50\" cy=\"179.50\""), "{svg}");
    let full = interpret(
      "ExportString[GraphPlot[{1 -> 2}, VertexCoordinates -> {{0, 0}, {1, 0}}], \"SVG\"]",
    )
    .unwrap();
    assert!(!full.contains("cx=\"179.50\" cy=\"179.50\""), "{full}");
  }
  #[test]
  fn graph_plot_edge_rendering_arrow_setback_uses_caller_units() {
    // The first edge is only 2 units long in the caller's coordinates, so
    // an absolute `Arrow` setback of 0.5 must not swallow it.
    let svg = interpret(
      "ExportString[GraphPlot[{1 -> 2, 2 -> 3, 3 -> 1}, VertexCoordinateRules -> {3 -> {20, 0}, 1 -> {0, 0}, 2 -> {2, 0}}, EdgeRenderingFunction -> ({Blue, Arrow[#1, 0.5]} &)], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("<polyline").count(), 3, "{svg}");
  }
  #[test]
  fn graph_plot_forwards_to_graph() {
    assert_eq!(
      interpret(
        "GraphPlot[{1 -> 4, 1 -> 5, 2 -> 3, 2 -> 5, 3 -> 5, 4 -> 5, 5 -> 5}]"
      )
      .unwrap(),
      "-Graphics-"
    );
  }
  /// Regression: an edge list that comes out empty (e.g. after
  /// `DeleteCases[…, Null]`) still gives a picture, not a `Graph`.
  #[test]
  fn graph_plot_of_an_empty_edge_list_is_graphics() {
    for code in [
      "GraphPlot[{}]",
      "GraphPlot[{}, VertexLabeling -> True]",
      "GraphPlot[DeleteCases[{Null, Null}, Null]]",
      "GraphPlot[Graph[{}]]",
      "LayeredGraphPlot[{}]",
      "TreePlot[{}]",
    ] {
      assert_eq!(interpret(code).unwrap(), "-Graphics-", "{code}");
    }
  }
  #[test]
  fn layered_graph_plot_forwards() {
    assert_eq!(
      interpret("LayeredGraphPlot[PetersenGraph[]]").unwrap(),
      "-Graphics-"
    );
    assert_eq!(
      interpret(
        "LayeredGraphPlot[{1 -> 2, 1 -> 3, 2 -> 3, 1 -> 4, 2 -> 4, 1 -> 5}, Left]"
      )
      .unwrap(),
      "-Graphics-"
    );
  }
  #[test]
  fn r_solve_value() {
    assert_eq!(
      interpret("RSolveValue[x, y, z]").unwrap(),
      "RSolveValue[x, y, z]"
    );
  }
  #[test]
  fn feature_extraction() {
    assert_eq!(
      interpret("FeatureExtraction[x]").unwrap(),
      "FeatureExtraction[x]"
    );
  }
  #[test]
  fn graph_distance() {
    assert_eq!(
      interpret("GraphDistance[x, y]").unwrap(),
      "GraphDistance[x, y]"
    );
  }
  #[test]
  fn cell_style() {
    assert_eq!(interpret("CellStyle[x]").unwrap(), "CellStyle[x]");
  }
  #[test]
  fn directory_q() {
    assert_eq!(interpret("DirectoryQ[x]").unwrap(), "False");
  }

  #[test]
  fn directory_q_true() {
    let tmp = temp_dir();
    assert_eq!(
      interpret(&format!(r#"DirectoryQ["{tmp}"]"#)).unwrap(),
      "True"
    );
  }

  #[test]
  fn directory_q_nonexistent() {
    assert_eq!(
      interpret(r#"DirectoryQ["/nonexistent_dir_xyz"]"#).unwrap(),
      "False"
    );
  }

  #[test]
  fn directory_q_file() {
    let file = temp_file("woxi_test_directoryq_file.txt");
    std::fs::write(&file, "test").unwrap();
    assert_eq!(
      interpret(&format!(r#"DirectoryQ["{file}"]"#)).unwrap(),
      "False"
    );
    std::fs::remove_file(&file).unwrap();
  }

  #[test]
  fn file_type_directory() {
    let tmp = temp_dir();
    assert_eq!(
      interpret(&format!(r#"FileType["{tmp}"]"#)).unwrap(),
      "Directory"
    );
  }

  #[test]
  fn file_type_file() {
    let file = temp_file("woxi_test_filetype.txt");
    std::fs::write(&file, "test").unwrap();
    assert_eq!(
      interpret(&format!(r#"FileType["{file}"]"#)).unwrap(),
      "File"
    );
    std::fs::remove_file(&file).unwrap();
  }

  #[test]
  fn file_type_nonexistent() {
    assert_eq!(
      interpret(r#"FileType["/nonexistent_xyz"]"#).unwrap(),
      "None"
    );
  }

  #[test]
  fn file_type_non_string() {
    assert_eq!(interpret("FileType[x]").unwrap(), "FileType[x]");
  }

  #[test]
  fn file_print_basic() {
    let file = temp_file("woxi_test_fileprint.txt");
    std::fs::write(&file, "Hello World\nLine 2\nLine 3").unwrap();
    let result =
      interpret_with_stdout(&format!(r#"FilePrint["{file}"]"#)).unwrap();
    assert_eq!(result.stdout, "Hello World\nLine 2\nLine 3\n");
    assert_eq!(result.result, "\0");
    std::fs::remove_file(&file).unwrap();
  }

  #[test]
  fn file_print_nonexistent() {
    let result = interpret(r#"FilePrint["/nonexistent_xyz"]"#).unwrap();
    assert_eq!(result, "FilePrint[/nonexistent_xyz]");
  }

  #[test]
  fn file_print_non_string() {
    assert_eq!(interpret("FilePrint[x]").unwrap(), "FilePrint[x]");
  }

  #[test]
  fn image_identify() {
    assert_eq!(interpret("ImageIdentify[x]").unwrap(), "ImageIdentify[x]");
  }
  #[test]
  fn asymptotic() {
    assert_eq!(interpret("Asymptotic[x, y]").unwrap(), "Asymptotic[x, y]");
  }
  #[test]
  fn coordinate_transform() {
    assert_eq!(
      interpret("CoordinateTransform[x, y]").unwrap(),
      "CoordinateTransform[x, y]"
    );
  }
  #[test]
  fn window_margins() {
    assert_eq!(interpret("WindowMargins[x]").unwrap(), "WindowMargins[x]");
  }
  #[test]
  fn affine_transform() {
    assert_eq!(
      interpret("AffineTransform[x]").unwrap(),
      "AffineTransform[x]"
    );
  }
  #[test]
  fn radio_button() {
    assert_eq!(interpret("RadioButton[x]").unwrap(), "RadioButton[x]");
  }
  #[test]
  fn legend_markers() {
    assert_eq!(interpret("LegendMarkers[x]").unwrap(), "LegendMarkers[x]");
  }
  #[test]
  fn powers_representations() {
    assert_eq!(
      interpret("PowersRepresentations[x, y, z]").unwrap(),
      "PowersRepresentations[x, y, z]"
    );
  }
  #[test]
  fn show_string_characters() {
    assert_eq!(
      interpret("ShowStringCharacters[x]").unwrap(),
      "ShowStringCharacters[x]"
    );
  }

  // ─── FlattenAt ─────────────────────────────────────────────────────
  #[test]
  fn flatten_at_single() {
    assert_eq!(
      interpret("FlattenAt[{a, {b, c}, d}, 2]").unwrap(),
      "{a, b, c, d}"
    );
  }
  #[test]
  fn flatten_at_negative() {
    assert_eq!(
      interpret("FlattenAt[{a, {b, c}, d}, -2]").unwrap(),
      "{a, b, c, d}"
    );
  }
  #[test]
  fn flatten_at_first() {
    assert_eq!(
      interpret("FlattenAt[{{a, b}, {c, d}, {e, f}}, 2]").unwrap(),
      "{{a, b}, c, d, {e, f}}"
    );
  }

  // ─── InversePermutation ────────────────────────────────────────────
  #[test]
  fn inverse_permutation_basic() {
    assert_eq!(
      interpret("InversePermutation[{3, 1, 2}]").unwrap(),
      "{2, 3, 1}"
    );
  }
  #[test]
  fn inverse_permutation_4() {
    assert_eq!(
      interpret("InversePermutation[{2, 4, 1, 3}]").unwrap(),
      "{3, 1, 4, 2}"
    );
  }

  // ─── Unevaluated batch 6 ──────────────────────────────────────────
  #[test]
  fn nd_eigensystem() {
    assert_eq!(
      interpret("NDEigensystem[x, y]").unwrap(),
      "NDEigensystem[x, y]"
    );
  }
  #[test]
  fn texture_coordinate_function() {
    assert_eq!(
      interpret("TextureCoordinateFunction[x]").unwrap(),
      "TextureCoordinateFunction[x]"
    );
  }
  #[test]
  fn find_distribution() {
    assert_eq!(
      interpret("FindDistribution[x]").unwrap(),
      "FindDistribution[x]"
    );
  }
  #[test]
  fn text_cases() {
    assert_eq!(interpret("TextCases[x, y]").unwrap(), "TextCases[x, y]");
  }
  #[test]
  fn multicolumn() {
    assert_eq!(interpret("Multicolumn[x]").unwrap(), "Multicolumn[x]");
  }
  #[test]
  fn record() {
    assert_eq!(interpret("Record[x]").unwrap(), "Record[x]");
  }
  #[test]
  fn whittaker_m() {
    assert_eq!(
      interpret("WhittakerM[x, y, z]").unwrap(),
      "WhittakerM[x, y, z]"
    );
  }
  #[test]
  fn interpretation_box() {
    assert_eq!(
      interpret("InterpretationBox[x]").unwrap(),
      "InterpretationBox[x]"
    );
  }
  #[test]
  fn include_pods() {
    assert_eq!(interpret("IncludePods[x]").unwrap(), "IncludePods[x]");
  }
  #[test]
  fn rule_plot() {
    // Only a system (CellularAutomaton[…], SubstitutionSystem[…], …) is
    // plotted; anything else stays unevaluated.
    assert_eq!(interpret("RulePlot[x]").unwrap(), "RulePlot[x]");
    assert_eq!(interpret("RulePlot[30]").unwrap(), "RulePlot[30]");
    assert_eq!(
      interpret("Head[RulePlot[SubstitutionSystem[{\"A\" -> \"AB\"}]]]")
        .unwrap(),
      "Graphics"
    );
  }
  #[test]
  fn mathieu_group_m11() {
    assert_eq!(
      interpret("MathieuGroupM11[x]").unwrap(),
      "MathieuGroupM11[x]"
    );
  }
  #[test]
  fn trig() {
    assert_eq!(interpret("Trig[x]").unwrap(), "Trig[x]");
  }
  #[test]
  fn overlaps() {
    assert_eq!(interpret("Overlaps[x]").unwrap(), "Overlaps[x]");
  }
  #[test]
  fn ito_process() {
    assert_eq!(interpret("ItoProcess[x]").unwrap(), "ItoProcess[x]");
  }
  #[test]
  fn rotation_action() {
    assert_eq!(interpret("RotationAction[x]").unwrap(), "RotationAction[x]");
  }
  #[test]
  fn ket() {
    assert_eq!(interpret("Ket[x]").unwrap(), "Ket[x]");
  }
  #[test]
  fn discrete_markov_process() {
    assert_eq!(
      interpret("DiscreteMarkovProcess[x, y]").unwrap(),
      "DiscreteMarkovProcess[x, y]"
    );
  }
  #[test]
  fn boundary_discretize_graphics() {
    assert_eq!(
      interpret("BoundaryDiscretizeGraphics[x]").unwrap(),
      "BoundaryDiscretizeGraphics[x]"
    );
  }
  #[test]
  fn trading_chart() {
    assert_eq!(interpret("TradingChart[x]").unwrap(), "TradingChart[x]");
  }
  #[test]
  fn find_max_value() {
    assert_eq!(
      interpret("FindMaxValue[x, y]").unwrap(),
      "FindMaxValue[x, y]"
    );
  }
  #[test]
  fn form_page() {
    assert_eq!(interpret("FormPage[x]").unwrap(), "FormPage[x]");
  }
  #[test]
  fn nearest_neighbor_graph() {
    assert_eq!(
      interpret("NearestNeighborGraph[x]").unwrap(),
      "NearestNeighborGraph[x]"
    );
  }
  #[test]
  fn file_print() {
    assert_eq!(interpret("FilePrint[x]").unwrap(), "FilePrint[x]");
  }
  #[test]
  fn riemann_siegel_z() {
    assert_eq!(interpret("RiemannSiegelZ[x]").unwrap(), "RiemannSiegelZ[x]");
  }
  #[test]
  fn chart_base_style() {
    assert_eq!(interpret("ChartBaseStyle[x]").unwrap(), "ChartBaseStyle[x]");
  }

  // ─── Unevaluated batch 7 ──────────────────────────────────────────
  #[test]
  fn moon_phase() {
    assert_eq!(interpret("MoonPhase[x]").unwrap(), "MoonPhase[x]");
  }
  #[test]
  fn hazard_function() {
    assert_eq!(
      interpret("HazardFunction[x, y]").unwrap(),
      "HazardFunction[x, y]"
    );
  }
  #[test]
  fn content_size() {
    assert_eq!(interpret("ContentSize[x]").unwrap(), "ContentSize[x]");
  }
  #[test]
  fn horner_form() {
    assert_eq!(interpret("HornerForm[x]").unwrap(), "x");
  }
  #[test]
  fn word_boundary() {
    assert_eq!(interpret("WordBoundary[x]").unwrap(), "WordBoundary[x]");
  }
  #[test]
  fn n_expectation() {
    assert_eq!(
      interpret("NExpectation[x, y]").unwrap(),
      "NExpectation[x, y]"
    );
  }
  #[test]
  fn mouseover() {
    assert_eq!(interpret("Mouseover[x, y]").unwrap(), "Mouseover[x, y]");
  }
  #[test]
  fn rectangle_chart() {
    assert_eq!(interpret("RectangleChart[x]").unwrap(), "RectangleChart[x]");
  }
  #[test]
  fn affine_state_space_model() {
    assert_eq!(
      interpret("AffineStateSpaceModel[x]").unwrap(),
      "AffineStateSpaceModel[x]"
    );
  }
  #[test]
  fn log_likelihood() {
    assert_eq!(
      interpret("LogLikelihood[x, y]").unwrap(),
      "LogLikelihood[x, y]"
    );
  }
  #[test]
  fn span_from_above() {
    assert_eq!(interpret("SpanFromAbove[x]").unwrap(), "SpanFromAbove[x]");
  }
  #[test]
  fn min_value() {
    assert_eq!(interpret("MinValue[x, y]").unwrap(), "x");
  }
  #[test]
  fn sub_plus() {
    assert_eq!(interpret("SubPlus[x]").unwrap(), "SubPlus[x]");
  }
  #[test]
  fn extension() {
    assert_eq!(interpret("Extension[x]").unwrap(), "Extension[x]");
  }
  #[test]
  fn weighted_adjacency_graph() {
    assert_eq!(
      interpret("WeightedAdjacencyGraph[x]").unwrap(),
      "WeightedAdjacencyGraph[x]"
    );
  }
  #[test]
  fn cell_frame() {
    assert_eq!(interpret("CellFrame[x]").unwrap(), "CellFrame[x]");
  }
  #[test]
  fn compiled() {
    assert_eq!(interpret("Compiled[x]").unwrap(), "Compiled[x]");
  }
  #[test]
  fn audio_generator() {
    assert_eq!(interpret("AudioGenerator[x]").unwrap(), "AudioGenerator[x]");
  }
  #[test]
  fn underlined() {
    assert_eq!(interpret("Underlined[x]").unwrap(), "Underlined[x]");
  }
  #[test]
  fn fourier_coefficient() {
    assert_eq!(
      interpret("FourierCoefficient[x, y, z]").unwrap(),
      "FourierCoefficient[x, y, z]"
    );
  }
  #[test]
  fn overscript() {
    assert_eq!(interpret("Overscript[x, y]").unwrap(), "Overscript[x, y]");
  }
  #[test]
  fn primes() {
    assert_eq!(interpret("Primes[x]").unwrap(), "Primes[x]");
  }
  #[test]
  fn community_graph_plot() {
    assert_eq!(
      interpret("CommunityGraphPlot[x]").unwrap(),
      "CommunityGraphPlot[x]"
    );
  }
  #[test]
  fn random_prime() {
    assert_eq!(interpret("RandomPrime[x]").unwrap(), "RandomPrime[x]");
  }
  #[test]
  fn super_dagger() {
    assert_eq!(interpret("SuperDagger[x]").unwrap(), "SuperDagger[x]");
  }
  #[test]
  fn re_im_plot() {
    assert_eq!(interpret("ReImPlot[x, y]").unwrap(), "ReImPlot[x, y]");
  }
  #[test]
  fn exponent_function() {
    assert_eq!(
      interpret("ExponentFunction[x]").unwrap(),
      "ExponentFunction[x]"
    );
  }
  #[test]
  fn product_distribution() {
    assert_eq!(
      interpret("ProductDistribution[x]").unwrap(),
      "ProductDistribution[x]"
    );
  }
  #[test]
  fn toggler_bar() {
    assert_eq!(interpret("TogglerBar[x]").unwrap(), "TogglerBar[x]");
  }

  // ─── TakeList ──────────────────────────────────────────────────────
  #[test]
  fn take_list_basic() {
    assert_eq!(
      interpret("TakeList[{a, b, c, d, e, f}, {2, 3, 1}]").unwrap(),
      "{{a, b}, {c, d, e}, {f}}"
    );
  }
  #[test]
  fn take_list_equal_parts() {
    assert_eq!(
      interpret("TakeList[{1, 2, 3, 4}, {2, 2}]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }

  // ─── MultiplicativeOrder ───────────────────────────────────────────
  #[test]
  fn multiplicative_order_basic() {
    assert_eq!(interpret("MultiplicativeOrder[2, 7]").unwrap(), "3");
  }
  #[test]
  fn multiplicative_order_3_10() {
    assert_eq!(interpret("MultiplicativeOrder[3, 10]").unwrap(), "4");
  }
  #[test]
  fn multiplicative_order_10_7() {
    assert_eq!(interpret("MultiplicativeOrder[10, 7]").unwrap(), "6");
  }
  // Generalized form: smallest m with k^m congruent to some residue mod n.
  #[test]
  fn multiplicative_order_generalized() {
    assert_eq!(
      interpret("MultiplicativeOrder[2, 7, {1, -1}]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("MultiplicativeOrder[7, 11, {1, 3, 9}]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("MultiplicativeOrder[3, 10, {1, -1}]").unwrap(),
      "2"
    );
    assert_eq!(interpret("MultiplicativeOrder[2, 7, {2}]").unwrap(), "1");
  }
  // No power of k reaches any residue: stays unevaluated.
  #[test]
  fn multiplicative_order_generalized_unevaluated() {
    assert_eq!(
      interpret("MultiplicativeOrder[2, 7, {3}]").unwrap(),
      "MultiplicativeOrder[2, 7, {3}]"
    );
    assert_eq!(
      interpret("MultiplicativeOrder[6, 9, {1}]").unwrap(),
      "MultiplicativeOrder[6, 9, {1}]"
    );
  }

  // ─── Unevaluated batch 8 ──────────────────────────────────────────
  #[test]
  fn region_dimension() {
    assert_eq!(
      interpret("RegionDimension[x]").unwrap(),
      "RegionDimension[x]"
    );
  }
  #[test]
  fn feature_extractor() {
    assert_eq!(
      interpret("FeatureExtractor[x]").unwrap(),
      "FeatureExtractor[x]"
    );
  }
  #[test]
  fn arg_max() {
    assert_eq!(interpret("ArgMax[x, y]").unwrap(), "-12/5");
  }
  #[test]
  fn vertex_normals() {
    assert_eq!(interpret("VertexNormals[x]").unwrap(), "VertexNormals[x]");
  }
  #[test]
  fn correlation_function() {
    assert_eq!(
      interpret("CorrelationFunction[x, y]").unwrap(),
      "CorrelationFunction[x, y]"
    );
  }
  #[test]
  fn bell_y() {
    assert_eq!(interpret("BellY[x, y, z]").unwrap(), "BellY[x, y, z]");
  }
  #[test]
  fn barnes_g() {
    assert_eq!(interpret("BarnesG[x]").unwrap(), "BarnesG[x]");
  }
  #[test]
  fn url() {
    assert_eq!(interpret("URL[x]").unwrap(), "URL[x]");
  }
  #[test]
  fn find_geometric_transform() {
    assert_eq!(
      interpret("FindGeometricTransform[x, y]").unwrap(),
      "FindGeometricTransform[x, y]"
    );
  }
  #[test]
  fn deployed() {
    assert_eq!(interpret("Deployed[x]").unwrap(), "Deployed[x]");
  }
  #[test]
  fn dirichlet_distribution() {
    assert_eq!(
      interpret("DirichletDistribution[x]").unwrap(),
      "DirichletDistribution[x]"
    );
  }
  #[test]
  fn riemann_siegel_theta() {
    assert_eq!(
      interpret("RiemannSiegelTheta[x]").unwrap(),
      "RiemannSiegelTheta[x]"
    );
  }
  #[test]
  fn random_instance() {
    assert_eq!(interpret("RandomInstance[x]").unwrap(), "RandomInstance[x]");
  }
  #[test]
  fn notebook_delete() {
    assert_eq!(interpret("NotebookDelete[x]").unwrap(), "NotebookDelete[x]");
  }
  #[test]
  fn find_formula() {
    assert_eq!(interpret("FindFormula[x, y]").unwrap(), "FindFormula[x, y]");
  }
  #[test]
  fn graph_3d() {
    assert_eq!(interpret("Graph3D[x]").unwrap(), "Graph3D[x]");
  }
  #[test]
  fn whittaker_w() {
    assert_eq!(
      interpret("WhittakerW[x, y, z]").unwrap(),
      "WhittakerW[x, y, z]"
    );
  }
  #[test]
  fn max_detect() {
    assert_eq!(interpret("MaxDetect[x]").unwrap(), "MaxDetect[x]");
  }
  #[test]
  fn geometric_scene() {
    assert_eq!(interpret("GeometricScene[x]").unwrap(), "GeometricScene[x]");
  }
  #[test]
  fn clustering_components() {
    assert_eq!(
      interpret("ClusteringComponents[x]").unwrap(),
      "ClusteringComponents[x]"
    );
  }
  #[test]
  fn bernoulli_graph_distribution() {
    assert_eq!(
      interpret("BernoulliGraphDistribution[x, y]").unwrap(),
      "BernoulliGraphDistribution[x, y]"
    );
  }
  #[test]
  fn mandelbrot_set_plot() {
    assert_eq!(
      interpret("MandelbrotSetPlot[x]").unwrap(),
      "MandelbrotSetPlot[x]"
    );
  }
  #[test]
  fn language() {
    assert_eq!(interpret("Language[x]").unwrap(), "Language[x]");
  }
  #[test]
  fn sequence_cases() {
    assert_eq!(
      interpret("SequenceCases[x, y]").unwrap(),
      "SequenceCases[x, y]"
    );
  }
  #[test]
  fn time_constraint() {
    assert_eq!(interpret("TimeConstraint[x]").unwrap(), "TimeConstraint[x]");
  }
  #[test]
  fn double_right_tee() {
    assert_eq!(interpret("DoubleRightTee[x]").unwrap(), "DoubleRightTee[x]");
  }
  #[test]
  fn matrices() {
    assert_eq!(interpret("Matrices[x]").unwrap(), "Matrices[x]");
  }
  #[test]
  fn joined_curve() {
    assert_eq!(interpret("JoinedCurve[x]").unwrap(), "JoinedCurve[x]");
  }
  #[test]
  fn run_process() {
    assert_eq!(interpret("RunProcess[x]").unwrap(), "RunProcess[x]");
  }
  #[test]
  fn starting_step_size() {
    assert_eq!(
      interpret("StartingStepSize[x]").unwrap(),
      "StartingStepSize[x]"
    );
  }
  #[test]
  fn default_button() {
    assert_eq!(interpret("DefaultButton[x]").unwrap(), "DefaultButton[x]");
  }
  #[test]
  fn trigger() {
    assert_eq!(interpret("Trigger[x]").unwrap(), "Trigger[x]");
  }
  #[test]
  fn geo_marker() {
    assert_eq!(interpret("GeoMarker[x]").unwrap(), "GeoMarker[x]");
  }
  #[test]
  fn content_selectable() {
    assert_eq!(
      interpret("ContentSelectable[x]").unwrap(),
      "ContentSelectable[x]"
    );
  }

  // ─── LaplaceDistribution ──────────────────────────────────────────
  #[test]
  fn laplace_distribution_pdf() {
    assert_eq!(
      interpret("PDF[LaplaceDistribution[0, 1], 0]").unwrap(),
      "1/2"
    );
  }
  #[test]
  fn laplace_distribution_cdf() {
    assert_eq!(
      interpret("CDF[LaplaceDistribution[0, 1], 0]").unwrap(),
      "1/2"
    );
  }
  #[test]
  fn laplace_distribution_mean() {
    assert_eq!(interpret("Mean[LaplaceDistribution[2, 3]]").unwrap(), "2");
  }
  #[test]
  fn laplace_distribution_variance() {
    assert_eq!(
      interpret("Variance[LaplaceDistribution[2, 3]]").unwrap(),
      "18"
    );
  }

  // ─── RayleighDistribution ─────────────────────────────────────────
  #[test]
  fn rayleigh_distribution_pdf() {
    assert_eq!(
      interpret("N[PDF[RayleighDistribution[1], 1]]").unwrap(),
      interpret("N[1/Sqrt[E]]").unwrap()
    );
  }
  #[test]
  fn rayleigh_distribution_cdf() {
    assert_eq!(
      interpret("N[CDF[RayleighDistribution[1], 1]]").unwrap(),
      interpret("N[1 - 1/Sqrt[E]]").unwrap()
    );
  }
  #[test]
  fn rayleigh_distribution_mean() {
    assert_eq!(
      interpret("Mean[RayleighDistribution[s]]").unwrap(),
      "Sqrt[Pi/2]*s"
    );
  }
  #[test]
  fn rayleigh_distribution_variance() {
    assert_eq!(
      interpret("Variance[RayleighDistribution[s]]").unwrap(),
      "(2 - Pi/2)*s^2"
    );
  }

  // ─── Unevaluated batch 9 ──────────────────────────────────────────
  #[test]
  fn export_form() {
    assert_eq!(interpret("ExportForm[x, y]").unwrap(), "ExportForm[x, y]");
  }
  #[test]
  fn parallel_submit() {
    assert_eq!(interpret("ParallelSubmit[x]").unwrap(), "ParallelSubmit[x]");
  }
  #[test]
  fn application() {
    assert_eq!(interpret("Application[x]").unwrap(), "Application[x]");
  }
  #[test]
  fn find_file() {
    assert_eq!(interpret("FindFile[x]").unwrap(), "FindFile[x]");
  }
  #[test]
  fn distance_transform() {
    assert_eq!(
      interpret("DistanceTransform[x]").unwrap(),
      "DistanceTransform[x]"
    );
  }
  #[test]
  fn timeline_plot() {
    // Data without dates gives an empty timeline.
    assert_eq!(interpret("TimelinePlot[x]").unwrap(), "-Graphics-");
  }
  #[test]
  fn pass_events_down() {
    assert_eq!(interpret("PassEventsDown[x]").unwrap(), "PassEventsDown[x]");
  }
  #[test]
  fn circle_dot() {
    assert_eq!(interpret("CircleDot[x]").unwrap(), "CircleDot[x]");
  }
  #[test]
  fn vector_scaling() {
    assert_eq!(interpret("VectorScaling[x]").unwrap(), "VectorScaling[x]");
  }
  #[test]
  fn find_generating_function() {
    assert_eq!(
      interpret("FindGeneratingFunction[x, y]").unwrap(),
      "FindGeneratingFunction[x, y]"
    );
  }
  #[test]
  fn associate_to() {
    assert_eq!(interpret("AssociateTo[x, y]").unwrap(), "AssociateTo[x, y]");
  }
  #[test]
  fn histogram_distribution() {
    assert_eq!(
      interpret("HistogramDistribution[x]").unwrap(),
      "HistogramDistribution[x]"
    );
  }
  #[test]
  fn gaussian_matrix() {
    assert_eq!(interpret("GaussianMatrix[x]").unwrap(), "GaussianMatrix[x]");
  }
  #[test]
  fn text_recognize() {
    assert_eq!(interpret("TextRecognize[x]").unwrap(), "TextRecognize[x]");
  }
  #[test]
  fn text_recognize_image_returns_empty_string() {
    // Woxi has no OCR backend. For ordinary images wolframscript falls
    // back to an empty string when no text is recognized; Woxi mirrors
    // that fallback so the call doesn't stay unevaluated.
    assert_eq!(interpret("TextRecognize[Image[{{0.5, 0.6}}]]").unwrap(), "");
  }
  #[test]
  fn text_recognize_image_level_returns_empty_list() {
    // Two-arg form with a level (Line / Word / Character) returns an
    // empty list when no text is found.
    assert_eq!(
      interpret("TextRecognize[Image[{{0.5, 0.6}}], \"Line\"]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("TextRecognize[Image[{{0.5, 0.6}}], \"Word\"]").unwrap(),
      "{}"
    );
  }
  #[test]
  fn number_signs() {
    assert_eq!(interpret("NumberSigns[x]").unwrap(), "NumberSigns[x]");
  }
  #[test]
  fn weierstrass_zeta() {
    assert_eq!(
      interpret("WeierstrassZeta[x, y]").unwrap(),
      "WeierstrassZeta[x, y]"
    );
  }
  #[test]
  fn list_surface_plot_3d() {
    assert_eq!(
      interpret("ListSurfacePlot3D[x]").unwrap(),
      "ListSurfacePlot3D[x]"
    );
  }
  #[test]
  fn f_ratio_distribution() {
    assert_eq!(
      interpret("FRatioDistribution[x, y]").unwrap(),
      "FRatioDistribution[x, y]"
    );
  }
  #[test]
  fn date_value() {
    assert_eq!(interpret("DateValue[x]").unwrap(), "DateValue[x]");
  }
  #[test]
  fn density_plot_3d() {
    assert_eq!(
      interpret("DensityPlot3D[x, y]").unwrap(),
      "DensityPlot3D[x, y]"
    );
  }
  #[test]
  fn geo_region_value_plot() {
    assert_eq!(
      interpret("GeoRegionValuePlot[x]").unwrap(),
      "GeoRegionValuePlot[x]"
    );
  }
  #[test]
  fn max_extra_conditions() {
    assert_eq!(
      interpret("MaxExtraConditions[x]").unwrap(),
      "MaxExtraConditions[x]"
    );
  }
  #[test]
  fn time_series_model_fit() {
    assert_eq!(
      interpret("TimeSeriesModelFit[x]").unwrap(),
      "TimeSeriesModelFit[x]"
    );
  }
  #[test]
  fn pane_selector() {
    assert_eq!(interpret("PaneSelector[x]").unwrap(), "PaneSelector[x]");
  }
  #[test]
  fn url_execute() {
    assert_eq!(interpret("URLExecute[x]").unwrap(), "URLExecute[x]");
  }
  #[test]
  fn sequence_position() {
    assert_eq!(
      interpret("SequencePosition[x, y]").unwrap(),
      "SequencePosition[x, y]"
    );
  }
  #[test]
  fn file_base_name() {
    assert_eq!(interpret("FileBaseName[x]").unwrap(), "FileBaseName[x]");
  }
  #[test]
  fn coordinates_tool_options() {
    assert_eq!(
      interpret("CoordinatesToolOptions[x]").unwrap(),
      "CoordinatesToolOptions[x]"
    );
  }
  #[test]
  fn color_combine() {
    assert_eq!(interpret("ColorCombine[x]").unwrap(), "ColorCombine[x]");
  }
  #[test]
  fn highlighted() {
    assert_eq!(interpret("Highlighted[x]").unwrap(), "Highlighted[x]");
  }
  #[test]
  fn text_grid() {
    assert_eq!(interpret("TextGrid[x]").unwrap(), "TextGrid[x]");
  }
  #[test]
  fn numeric_function() {
    assert_eq!(
      interpret("NumericFunction[x]").unwrap(),
      "NumericFunction[x]"
    );
  }
  #[test]
  fn scrollbars() {
    assert_eq!(interpret("Scrollbars[x]").unwrap(), "Scrollbars[x]");
  }
  #[test]
  fn color_setter() {
    assert_eq!(interpret("ColorSetter[x]").unwrap(), "ColorSetter[x]");
  }
  #[test]
  fn distance_matrix() {
    assert_eq!(interpret("DistanceMatrix[x]").unwrap(), "DistanceMatrix[x]");
  }
  #[test]
  fn inverse_wavelet_transform() {
    assert_eq!(
      interpret("InverseWaveletTransform[x]").unwrap(),
      "InverseWaveletTransform[x]"
    );
  }
  #[test]
  fn tree_graph() {
    assert_eq!(interpret("TreeGraph[x]").unwrap(), "TreeGraph[x]");
  }
  #[test]
  fn tree_graph_edges_renders() {
    let result = interpret("TreeGraph[{1  2, 1  3}]").unwrap();
    assert!(
      result.contains("-Graphics-"),
      "TreeGraph should render as Graphics, got: {result}"
    );
  }

  // ─── DuplicateFreeQ ───────────────────────────────────────────────
  #[test]
  fn duplicate_free_q_true() {
    assert_eq!(interpret("DuplicateFreeQ[{1, 2, 3}]").unwrap(), "True");
  }
  #[test]
  fn duplicate_free_q_false() {
    assert_eq!(interpret("DuplicateFreeQ[{1, 2, 1}]").unwrap(), "False");
  }
  #[test]
  fn duplicate_free_q_empty() {
    assert_eq!(interpret("DuplicateFreeQ[{}]").unwrap(), "True");
  }
  // DuplicateFreeQ[list, test]: True iff no pair i<j has test[e_i, e_j] True.
  #[test]
  fn duplicate_free_q_with_test() {
    assert_eq!(
      interpret("DuplicateFreeQ[{1, 2, 3}, Greater]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("DuplicateFreeQ[{3, 2, 1}, Greater]").unwrap(),
      "False"
    );
    // Custom equivalence: 1 and -1 collide under Abs.
    assert_eq!(
      interpret("DuplicateFreeQ[{1, -1, 2}, Abs[#1] == Abs[#2] &]").unwrap(),
      "False"
    );
    // Parity equivalence: 1 and 3 collide.
    assert_eq!(
      interpret("DuplicateFreeQ[{1, 3, 5}, Mod[#1, 2] == Mod[#2, 2] &]")
        .unwrap(),
      "False"
    );
    assert_eq!(interpret("DuplicateFreeQ[{5}, Greater]").unwrap(), "True");
  }

  // ─── Unevaluated batch 10 ─────────────────────────────────────────
  #[test]
  fn pade_approximant() {
    assert_eq!(
      interpret("PadeApproximant[x, y]").unwrap(),
      "PadeApproximant[x, y]"
    );
  }
  #[test]
  fn filling_transform() {
    assert_eq!(
      interpret("FillingTransform[x]").unwrap(),
      "FillingTransform[x]"
    );
  }
  #[test]
  fn sampling_period() {
    assert_eq!(interpret("SamplingPeriod[x]").unwrap(), "SamplingPeriod[x]");
  }
  #[test]
  fn find_cycle() {
    assert_eq!(interpret("FindCycle[x]").unwrap(), "FindCycle[x]");
  }
  #[test]
  fn time_series_forecast() {
    assert_eq!(
      interpret("TimeSeriesForecast[x]").unwrap(),
      "TimeSeriesForecast[x]"
    );
  }
  #[test]
  fn cube() {
    assert_eq!(interpret("Cube[x]").unwrap(), "Cube[x]");
  }
  #[test]
  fn characteristic_function() {
    assert_eq!(
      interpret("CharacteristicFunction[x]").unwrap(),
      "CharacteristicFunction[x]"
    );
  }
  #[test]
  fn permutation_replace() {
    assert_eq!(
      interpret("PermutationReplace[x, y]").unwrap(),
      "PermutationReplace[x, y]"
    );
  }
  #[test]
  fn discrete_variables() {
    assert_eq!(
      interpret("DiscreteVariables[x]").unwrap(),
      "DiscreteVariables[x]"
    );
  }
  #[test]
  fn strip_on_input() {
    assert_eq!(interpret("StripOnInput[x]").unwrap(), "StripOnInput[x]");
  }
  #[test]
  fn standardize() {
    assert_eq!(interpret("Standardize[x]").unwrap(), "Standardize[x]");
  }
  #[test]
  fn sub_minus() {
    assert_eq!(interpret("SubMinus[x]").unwrap(), "SubMinus[x]");
  }
  #[test]
  fn corner_neighbors() {
    assert_eq!(
      interpret("CornerNeighbors[x]").unwrap(),
      "CornerNeighbors[x]"
    );
  }
  #[test]
  fn triangular_distribution() {
    assert_eq!(
      interpret("TriangularDistribution[x]").unwrap(),
      "TriangularDistribution[x]"
    );
  }
  #[test]
  fn real_exponent() {
    assert_eq!(interpret("RealExponent[x]").unwrap(), "RealExponent[x]");
  }
  #[test]
  fn color_quantize() {
    assert_eq!(interpret("ColorQuantize[x]").unwrap(), "ColorQuantize[x]");
  }
  #[test]
  fn binary_write() {
    assert_eq!(interpret("BinaryWrite[x]").unwrap(), "BinaryWrite[x]");
  }
  #[test]
  fn checkbox_bar() {
    assert_eq!(interpret("CheckboxBar[x]").unwrap(), "CheckboxBar[x]");
  }
  #[test]
  fn tooltip_delay() {
    assert_eq!(interpret("TooltipDelay[x]").unwrap(), "TooltipDelay[x]");
  }
  #[test]
  fn random_permutation() {
    assert_eq!(
      interpret("RandomPermutation[x]").unwrap(),
      "RandomPermutation[x]"
    );
  }
  #[test]
  fn watershed_components() {
    assert_eq!(
      interpret("WatershedComponents[x]").unwrap(),
      "WatershedComponents[x]"
    );
  }
  #[test]
  fn factorial_moment() {
    assert_eq!(
      interpret("FactorialMoment[x]").unwrap(),
      "FactorialMoment[x]"
    );
  }
  #[test]
  fn view_center() {
    assert_eq!(interpret("ViewCenter[x]").unwrap(), "ViewCenter[x]");
  }
  #[test]
  fn quantile_plot() {
    assert_eq!(interpret("QuantilePlot[x]").unwrap(), "QuantilePlot[x]");
  }
  #[test]
  fn fourier_sin_series() {
    assert_eq!(
      interpret("FourierSinSeries[x, y, z]").unwrap(),
      "FourierSinSeries[x, y, z]"
    );
  }
  #[test]
  fn mathieu_characteristic_a() {
    assert_eq!(
      interpret("MathieuCharacteristicA[x, y]").unwrap(),
      "MathieuCharacteristicA[x, y]"
    );
  }
  #[test]
  fn mathieu_characteristic_values() {
    // Tabulated values at q = 1 (Abramowitz & Stegun 20.1).
    for (code, expected) in [
      ("MathieuCharacteristicA[0, 1.]", -0.4551386041),
      ("MathieuCharacteristicA[1, 1.]", 1.8591080725),
      ("MathieuCharacteristicA[2, 1.]", 4.3713009827),
      ("MathieuCharacteristicB[1, 1.]", -0.1102488170),
      ("MathieuCharacteristicB[2, 1.]", 3.9170247730),
      // a_r(-q) = a_r(q) for even r, and swaps a_r with b_r for odd r.
      ("MathieuCharacteristicA[1, -1.]", -0.1102488170),
    ] {
      let got: f64 = interpret(code).unwrap().parse().unwrap();
      assert!((got - expected).abs() < 1e-8, "{code}: {got}");
    }
    assert_eq!(interpret("MathieuCharacteristicA[4, 0]").unwrap(), "16");
    assert_eq!(interpret("MathieuCharacteristicB[3, 0]").unwrap(), "9");
    assert_eq!(
      interpret("MathieuCharacteristicB[0, 1.]").unwrap(),
      "MathieuCharacteristicB[0, 1.]"
    );
  }
  #[test]
  fn mathieu_functions_of_imaginary_argument() {
    // At q = 0, MathieuC[a, 0, I t] = Cosh[Sqrt[a] t] and
    // MathieuS[a, 0, I t] = I Sinh[Sqrt[a] t].
    let c: f64 = interpret("MathieuC[2., 0., 0.5 I]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((c - (2f64.sqrt() * 0.5).cosh()).abs() < 1e-9);
    assert_eq!(interpret("Chop[Re[MathieuS[2., 0., 0.5 I]]]").unwrap(), "0");
    let s: f64 = interpret("Im[MathieuS[2., 0., 0.5 I]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((s - (2f64.sqrt() * 0.5).sinh()).abs() < 1e-9);
  }
  #[test]
  fn file_type() {
    assert_eq!(interpret("FileType[x]").unwrap(), "FileType[x]");
  }
  #[test]
  fn stieltjes_gamma() {
    assert_eq!(interpret("StieltjesGamma[x]").unwrap(), "StieltjesGamma[x]");
  }
  #[test]
  fn polar_ticks() {
    assert_eq!(interpret("PolarTicks[x]").unwrap(), "PolarTicks[x]");
  }
  #[test]
  fn beckmann_distribution() {
    assert_eq!(
      interpret("BeckmannDistribution[x]").unwrap(),
      "BeckmannDistribution[x]"
    );
  }
  #[test]
  fn first_case() {
    assert_eq!(interpret("FirstCase[x, y]").unwrap(), "Missing[NotFound]");
  }
  #[test]
  fn first_case_with_pattern() {
    assert_eq!(
      interpret(r#"FirstCase[{1, "hello", 2}, _String]"#).unwrap(),
      "hello"
    );
  }
  #[test]
  fn first_case_integer() {
    assert_eq!(interpret("FirstCase[{a, 1, b, 2}, _Integer]").unwrap(), "1");
  }
  #[test]
  fn first_case_no_match() {
    assert_eq!(
      interpret("FirstCase[{1, 2, 3}, _String]").unwrap(),
      "Missing[NotFound]"
    );
  }
  #[test]
  fn first_case_with_default() {
    assert_eq!(
      interpret(r#"FirstCase[{1, 2, 3}, _String, "none"]"#).unwrap(),
      "none"
    );
  }
  #[test]
  fn first_case_with_condition() {
    assert_eq!(
      interpret("FirstCase[{1, 2, 3, 4}, x_ /; x > 2]").unwrap(),
      "3"
    );
  }
  #[test]
  fn first_case_with_rule_delayed() {
    assert_eq!(
      interpret("FirstCase[{1, 2, 3, 4}, x_ /; x > 2 :> x^2]").unwrap(),
      "9"
    );
  }
  #[test]
  fn first_case_with_levelspec() {
    // 4-arg form FirstCase[expr, patt, default, levelspec].
    assert_eq!(
      interpret("FirstCase[{1, 2, 3, 4}, _?EvenQ, x, Infinity]").unwrap(),
      "2"
    );
    // Level {2}: search one level deeper, inside the sublist.
    assert_eq!(
      interpret("FirstCase[{1, {2, 3}, 4}, _?EvenQ, x, {2}]").unwrap(),
      "2"
    );
    // Level 2 means levels 1..2; the first integer in traversal order.
    assert_eq!(
      interpret("FirstCase[{{1, 2}, {3, 4}}, _Integer, x, 2]").unwrap(),
      "1"
    );
    // No match at the requested level returns the default.
    assert_eq!(
      interpret("FirstCase[{1, 3, 5}, _?EvenQ, missing, {1}]").unwrap(),
      "missing"
    );
  }
  // On an association, FirstCase tests the values and returns the first match.
  #[test]
  fn first_case_association() {
    assert_eq!(
      interpret("FirstCase[<|a -> 1, b -> 2, c -> 4|>, _?EvenQ]").unwrap(),
      "2"
    );
  }
  #[test]
  fn first_case_association_no_match_default() {
    assert_eq!(
      interpret(r#"FirstCase[<|a -> 1, b -> 3|>, _?EvenQ, "none"]"#).unwrap(),
      "none"
    );
  }
  #[test]
  fn first_case_association_condition() {
    assert_eq!(
      interpret("FirstCase[<|a -> 1, b -> 2|>, x_ /; x > 1]").unwrap(),
      "2"
    );
  }
  // The rule (pattern -> rhs) form applies on associations too.
  #[test]
  fn first_case_association_rule() {
    assert_eq!(
      interpret(r#"FirstCase[<|a -> 1, b -> 2|>, _?EvenQ -> "found"]"#)
        .unwrap(),
      "found"
    );
  }
  #[test]
  fn weierstrass_sigma() {
    assert_eq!(
      interpret("WeierstrassSigma[x, y]").unwrap(),
      "WeierstrassSigma[x, y]"
    );
  }
  #[test]
  fn mathieu_c() {
    assert_eq!(interpret("MathieuC[x, y, z]").unwrap(), "MathieuC[x, y, z]");
  }
  #[test]
  fn string_replace_part() {
    // Basic single range replacement
    assert_eq!(
      interpret("StringReplacePart[\"abcdefghijk\", \"XY\", {2, 5}]").unwrap(),
      "aXYfghijk"
    );
    // Replace with empty string (deletion)
    assert_eq!(
      interpret("StringReplacePart[\"abcdef\", \"\", {3, 4}]").unwrap(),
      "abef"
    );
    // Multiple ranges with same replacement
    assert_eq!(
      interpret(
        "StringReplacePart[\"abcdefghijk\", \"XY\", {{1, 1}, {3, 5}, {-3, -1}}]"
      )
      .unwrap(),
      "XYbXYfghXY"
    );
    // Different replacements for each range
    assert_eq!(
      interpret(
        "StringReplacePart[\"abcdef\", {\"X\", \"Y\"}, {{1, 2}, {5, 6}}]"
      )
      .unwrap(),
      "XcdY"
    );
    // Negative indices
    assert_eq!(
      interpret("StringReplacePart[\"abcdef\", \"XY\", {-3, -1}]").unwrap(),
      "abcXY"
    );
    // Non-string first arg returns unevaluated
    assert_eq!(
      interpret("StringReplacePart[x, y, z]").unwrap(),
      "StringReplacePart[x, y, z]"
    );
  }
  #[test]
  fn meta_information() {
    assert_eq!(
      interpret("MetaInformation[x]").unwrap(),
      "MetaInformation[x]"
    );
  }
  #[test]
  fn notebook_save() {
    assert_eq!(interpret("NotebookSave[x]").unwrap(), "NotebookSave[x]");
  }
  #[test]
  fn list_contour_plot_3d() {
    assert_eq!(
      interpret("ListContourPlot3D[x]").unwrap(),
      "ListContourPlot3D[x]"
    );
  }

  // ─── Haversine ─────────────────────────────────────────────────────
  #[test]
  fn haversine_zero() {
    assert_eq!(interpret("Haversine[0]").unwrap(), "0");
  }
  #[test]
  fn haversine_pi() {
    assert_eq!(interpret("Haversine[Pi]").unwrap(), "1");
  }
  #[test]
  fn haversine_half_pi() {
    assert_eq!(interpret("Haversine[Pi/2]").unwrap(), "1/2");
  }
  #[test]
  fn haversine_symbolic_stays_held() {
    // wolframscript keeps Haversine[x] held; only FunctionExpand rewrites it.
    assert_eq!(interpret("Haversine[x]").unwrap(), "Haversine[x]");
  }
  // Haversine is even: Haversine[-x] = Haversine[x].
  #[test]
  fn haversine_even_parity() {
    assert_eq!(interpret("Haversine[-x]").unwrap(), "Haversine[x]");
    assert_eq!(interpret("Haversine[-2 x]").unwrap(), "Haversine[2*x]");
    assert_eq!(interpret("Haversine[-1/2 x]").unwrap(), "Haversine[x/2]");
  }
  #[test]
  fn haversine_exact_rational_angles() {
    // Nice-angle arguments where (1 - Cos[x])/2 reduces to a rational are
    // evaluated eagerly, matching wolframscript.
    assert_eq!(interpret("Haversine[Pi/3]").unwrap(), "1/4");
    assert_eq!(interpret("Haversine[2 Pi/3]").unwrap(), "3/4");
    assert_eq!(interpret("Haversine[2 Pi]").unwrap(), "0");
    assert_eq!(interpret("Haversine[3 Pi/2]").unwrap(), "1/2");
    assert_eq!(interpret("Haversine[-Pi/3]").unwrap(), "1/4");
    // An exact integer argument has no rational Haversine, so it stays held
    // (Cos[1] does not simplify).
    assert_eq!(interpret("Haversine[1]").unwrap(), "Haversine[1]");
  }
  #[test]
  fn haversine_radical_angles() {
    // Rational multiples of Pi whose Cos has a closed form become
    // (1 - Cos[x])/2 with the radical kept unsimplified, like wolframscript
    // (differential fuzzer, seed 20261010).
    assert_eq!(interpret("Haversine[Pi/6]").unwrap(), "(1 - Sqrt[3]/2)/2");
    assert_eq!(
      interpret("Haversine[-2 Pi/12]").unwrap(),
      "(1 - Sqrt[3]/2)/2"
    );
    assert_eq!(interpret("Haversine[Pi/4]").unwrap(), "(1 - 1/Sqrt[2])/2");
    assert_eq!(
      interpret("Haversine[Pi/5]").unwrap(),
      "(1 + (-1 - Sqrt[5])/4)/2"
    );
    assert_eq!(interpret("Haversine[7 Pi/6]").unwrap(), "(1 + Sqrt[3]/2)/2");
  }
  #[test]
  fn haversine_without_closed_form_stays_held() {
    assert_eq!(interpret("Haversine[Pi/8]").unwrap(), "Haversine[Pi/8]");
    assert_eq!(
      interpret("Haversine[7 Pi/8]").unwrap(),
      "Haversine[(7*Pi)/8]"
    );
    // Cos evaluates, but the argument is not a rational multiple of Pi.
    assert_eq!(
      interpret("Haversine[ArcCos[1/3]]").unwrap(),
      "Haversine[ArcCos[1/3]]"
    );
    assert_eq!(interpret("Haversine[I Pi/3]").unwrap(), "Haversine[I/3*Pi]");
  }
  #[test]
  fn haversine_real_matches_wolframscript() {
    // Haversine[1.5] = Sin[1.5/2]^2 ≈ 0.4646313991661485. The exact last ULP
    // is platform-dependent (system libm differs across OSes; Linux CI gives
    // ...854), so compare numerically rather than by exact string.
    let val: f64 = interpret("Haversine[1.5]").unwrap().parse().unwrap();
    assert!((val - 0.4646313991661485).abs() < 1e-12);
  }
  #[test]
  fn inverse_haversine_zero() {
    assert_eq!(interpret("InverseHaversine[0]").unwrap(), "0");
  }
  #[test]
  fn inverse_haversine_one() {
    assert_eq!(interpret("InverseHaversine[1]").unwrap(), "Pi");
  }
  // InverseHaversine rewrites to 2*ArcSin[Sqrt[z]] only when that yields a
  // clean closed form; otherwise it stays symbolic (wolframscript keeps the
  // wrapper rather than emitting a bare ArcSin form).
  #[test]
  fn inverse_haversine_clean_closed_forms() {
    assert_eq!(interpret("InverseHaversine[1/2]").unwrap(), "Pi/2");
    assert_eq!(interpret("InverseHaversine[3/4]").unwrap(), "(2*Pi)/3");
  }
  #[test]
  fn inverse_haversine_stays_symbolic() {
    assert_eq!(
      interpret("InverseHaversine[1/3]").unwrap(),
      "InverseHaversine[1/3]"
    );
    assert_eq!(
      interpret("InverseHaversine[x]").unwrap(),
      "InverseHaversine[x]"
    );
  }

  // ─── Unevaluated batch 11 ─────────────────────────────────────────
  #[test]
  fn resampling_method() {
    assert_eq!(
      interpret("ResamplingMethod[x]").unwrap(),
      "ResamplingMethod[x]"
    );
  }
  #[test]
  fn angular_gauge() {
    // The `{min, max}` argument is optional — a bare value gauges against
    // `{0, 1}` and renders, symbolic or not (see the HorizontalGauge test).
    assert_eq!(interpret("AngularGauge[x]").unwrap(), "-Graphics-");
  }
  #[test]
  fn angular_gauge_with_range_renders_graphics() {
    assert_eq!(
      interpret("AngularGauge[5.5, {0, 10}]").unwrap(),
      "-Graphics-"
    );
    assert_eq!(
      interpret("Head[AngularGauge[5.5, {0, 10}]]").unwrap(),
      "Graphics"
    );
  }
  #[test]
  fn angular_gauge_accepts_options() {
    // Audit case: ScaleDivisions option on AngularGauge.
    assert_eq!(
      interpret("AngularGauge[5.5, {0, 10}, ScaleDivisions -> Automatic]")
        .unwrap(),
      "-Graphics-"
    );
    assert_eq!(
      interpret("AngularGauge[5.5, {0, 10}, ScaleDivisions -> {10, 2}]")
        .unwrap(),
      "-Graphics-"
    );
  }
  /// Regression: `AngularGauge` ignored `GaugeFaceStyle`, `GaugeFrameStyle`
  /// and a sector marker placed at the division intervals: WL draws a ring
  /// of 20 sectors, those the value has filled lit, instead of the needle.
  #[test]
  fn angular_gauge_face_style_and_interval_sectors() {
    clear_state();
    let svg = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    let styled = svg(
      "AngularGauge[3, {0, 10}, GaugeFaceStyle -> RGBColor[1, 1, 0], \
       GaugeFrameStyle -> RGBColor[0, 1, 0]]",
    );
    assert!(styled.contains("rgb(255,255,0)"), "{styled}");
    assert!(styled.contains("rgb(0,255,0)"), "{styled}");

    let ring = |value: &str, marker: &str| {
      svg(&format!(
        "AngularGauge[{value}, {{0, 10}}, GaugeStyle -> RGBColor[0, 0, 1], \
         GaugeMarkers -> Placed[{marker}, \"DivisionInterval\"]]"
      ))
    };
    let lit = |s: &str| s.matches("fill=\"rgb(0,0,255)\"").count();
    for marker in [
      "ChartElementData[\"Sector\"]",
      "ChartElementDataFunction[\"Sector\"]",
    ] {
      assert_eq!(lit(&ring("0", marker)), 0);
      // 3.4 of 10 fills six intervals of a half and part of the seventh.
      assert_eq!(lit(&ring("3.4", marker)), 6);
      assert_eq!(lit(&ring("3.5", marker)), 7);
      assert_eq!(lit(&ring("10", marker)), 20);
      assert_eq!(lit(&ring("12", marker)), 20);
    }
  }

  /// Regression: `ThermometerGauge` dropped its `GaugeLabels`, which WL
  /// writes above the tube.
  #[test]
  fn thermometer_gauge_labels() {
    clear_state();
    let y_of = |code: &str, text: &str| -> f64 {
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      let line = svg
        .lines()
        .find(|l| l.contains(&format!(">{text}<")))
        .unwrap_or_else(|| panic!("no {text} in {svg}"));
      let y = line.split(" y=\"").nth(1).unwrap();
      y.split('"').next().unwrap().parse().unwrap()
    };
    let top = "ThermometerGauge[40, {0, 100}, GaugeLabels -> \"warmth\"]";
    assert!(y_of(top, "warmth") < y_of(top, "100"));
    let bottom = "ThermometerGauge[40, {0, 100}, \
                  GaugeLabels -> Placed[\"warmth\", Bottom]]";
    assert!(y_of(bottom, "warmth") > y_of(bottom, "0"));
  }

  /// Regression: `ThermometerGauge[v, range, GaugeLabels -> "Value"]`
  /// printed the raw value above the gauge. WL tags the top of the column
  /// with the value rounded to the scale's minor ticks, white on a gray
  /// box right of the tube.
  #[test]
  fn thermometer_gauge_value_tag() {
    clear_state();
    let svg = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    let attr = |line: &str, key: &str| -> f64 {
      let v = line.split(&format!(" {key}=\"")).nth(1).unwrap();
      v.split('"').next().unwrap().parse().unwrap()
    };
    let line_of = |s: &str, text: &str| -> String {
      s.lines()
        .find(|l| l.contains(&format!(">{text}<")))
        .unwrap_or_else(|| panic!("no {text} in {s}"))
        .to_string()
    };
    let tagged =
      svg("ThermometerGauge[4.06133, {0, 10}, GaugeLabels -> \"Value\"]");
    assert!(!tagged.contains(">4.06133<"), "{tagged}");
    let tag = line_of(&tagged, "4.1");
    assert!(tag.contains("fill=\"rgb(255,255,255)\""), "{tag}");
    assert!(tag.contains("fill=\"rgb(153,153,153)\""), "{tag}");
    // The boxed tag is an inset picture placed by the `<svg x=… y=…>` line
    // before it: right of the scale, between the ticks labeled 4 and 6
    // (nearer 4).
    let lines: Vec<&str> = tagged.lines().collect();
    let at = lines.iter().position(|l| l.contains(">4.1<")).unwrap();
    let inset: &str = lines[..at]
      .iter()
      .rev()
      .find(|l| l.starts_with("<svg x="))
      .unwrap();
    let center_y = attr(inset, "y") + attr(inset, "height") / 2.0;
    let (four, six) = (line_of(&tagged, "4"), line_of(&tagged, "6"));
    assert!(attr(inset, "x") > attr(&four, "x"), "{inset}");
    assert!(center_y < attr(&four, "y"), "{inset}");
    assert!(
      center_y > f64::midpoint(attr(&four, "y"), attr(&six, "y")),
      "{inset}"
    );
    // Whole values keep the scale's decimal; coarse scales round to units.
    let whole = svg("ThermometerGauge[5, {0, 10}, GaugeLabels -> \"Value\"]");
    assert!(whole.contains(">5.0<"), "{whole}");
    let coarse =
      svg("ThermometerGauge[41.3, {0, 100}, GaugeLabels -> \"Value\"]");
    assert!(coarse.contains(">41<"), "{coarse}");
  }

  /// Regression: a `Framed` graphics label with `FrameStyle -> None` and a
  /// `Background` dropped its `FrameMargins` and `RoundingRadius`, so its
  /// panel hugged the glyphs with square corners.
  #[test]
  fn borderless_framed_label_keeps_margins_and_rounding() {
    let svg = interpret(
      "ExportString[Graphics[{Text[Framed[\"abc\", Background -> Gray, \
       FrameStyle -> None, FrameMargins -> 6, RoundingRadius -> 3], \
       {0, 0}], Point[{1, 1}]}], \"SVG\"]",
    )
    .unwrap();
    let panel = svg
      .split("<rect")
      .find(|r| r.contains("fill=\"rgb(128,128,128)\""))
      .unwrap_or_else(|| panic!("no panel in {svg}"));
    assert!(panel.contains("rx=\"3.00\""), "{panel}");
    assert!(!panel.contains("stroke="), "{panel}");
    let height: f64 = panel
      .split(" height=\"")
      .nth(1)
      .unwrap()
      .split('"')
      .next()
      .unwrap()
      .parse()
      .unwrap();
    assert!(height >= 24.0, "{panel}");
  }

  /// Regression: `AngularGauge` ignored `GaugeLabels`. WL writes the
  /// label across the dial below the hub, and `"Value"` shows the value.
  #[test]
  fn angular_gauge_draws_gauge_labels() {
    let svg = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    let labeled =
      svg("AngularGauge[3, {0, 10}, GaugeLabels -> \"Half Production Time\"]");
    assert!(
      labeled.contains(">Half Production Time</text>"),
      "{labeled}"
    );
    let value = svg("AngularGauge[7.25, {0, 10}, GaugeLabels -> \"Value\"]");
    assert!(value.contains(">7.25</text>"), "{value}");
    let none = svg("AngularGauge[7.25, {0, 10}, GaugeLabels -> None]");
    assert!(!none.contains(">7.25</text>"), "{none}");
    // The label sits below the hub, at the center of the dial's width.
    let placed =
      svg("AngularGauge[3, {0, 10}, GaugeLabels -> Placed[\"lbl\", Top]]");
    let y_of = |s: &str| -> f64 {
      let tag = s.split(">lbl</text>").next().unwrap();
      let tag = &tag[tag.rfind("<text").unwrap()..];
      tag
        .split("y=\"")
        .nth(1)
        .and_then(|v| v.split('"').next())
        .and_then(|v| v.parse().ok())
        .unwrap()
    };
    let below = svg("AngularGauge[3, {0, 10}, GaugeLabels -> \"lbl\"]");
    assert!(y_of(&placed) < y_of(&below), "{placed}\n{below}");
  }
  #[test]
  fn clock_gauge_styles_face_frame_and_hands() {
    let svg = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    let fill = |c: &str| format!("fill=\"{c}\"");
    // The default face is white, the bezel light gray, the hands red.
    let plain = svg("ClockGauge[{3, 0, 0}]");
    assert!(!plain.contains(&fill("rgb(0,0,0)")), "{plain}");
    assert!(plain.contains(&fill("rgb(204,0,0)")), "{plain}");

    let face = svg("ClockGauge[{3, 0, 0}, GaugeFaceStyle -> Black]");
    assert!(face.contains(&fill("rgb(0,0,0)")), "{face}");

    let frame = svg("ClockGauge[{3, 0, 0}, GaugeFrameStyle -> Green]");
    assert!(frame.contains(&fill("rgb(0,255,0)")), "{frame}");
    assert!(!frame.contains(&fill("rgb(204,204,204)")), "{frame}");

    // One style for every hand, or one per hour, minute and second hand.
    let all = svg("ClockGauge[{3, 0, 0}, GaugeStyle -> Blue]");
    assert!(all.contains(&fill("rgb(0,0,255)")), "{all}");
    assert!(!all.contains(&fill("rgb(204,0,0)")), "{all}");
    let each = svg(
      "ClockGauge[{3, 0, 0}, GaugeStyle -> {Directive[EdgeForm[Black], Yellow], Automatic, Cyan}]",
    );
    assert!(each.contains(&fill("rgb(255,255,0)")), "{each}");
    assert!(each.contains(&fill("rgb(0,255,255)")), "{each}");
    // The minute hand keeps its default red.
    assert!(each.contains(&fill("rgb(204,0,0)")), "{each}");
    assert!(each.contains("stroke=\"rgb(0,0,0)\""), "{each}");
  }
  #[test]
  fn clock_gauge_scale_ranges_and_divisions() {
    let svg = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    let fill = |c: &str| format!("fill=\"{c}\"");
    let has_label = |s: &str, l: &str| s.contains(&format!(">{l}</text>"));
    // Styled bands over hours with radial extents (in either order), a
    // full sector reaching the center, and an unstyled band at the rim.
    let ranges = svg(
      "ClockGauge[{3, 0, 0}, ScaleRanges -> {{{0, 3}, {0.1, 0.3}} -> Cyan, {{3, 12}, {1, 0.4}} -> Magenta, {{6, 9}, {0, 0.05}} -> Orange, {9, 10}}]",
    );
    for c in ["rgb(0,255,255)", "rgb(255,0,255)", "rgb(255,128,0)"] {
      assert!(ranges.contains(&fill(c)), "{c}: {ranges}");
    }
    assert!(ranges.contains(&fill("rgb(255,217,217)")), "{ranges}");
    // A single range spec on its own.
    let single =
      svg("ClockGauge[{3, 0, 0}, ScaleRanges -> {{1, 2}, {0, 0.1}} -> Red]");
    assert!(single.contains(&fill("rgb(255,0,0)")), "{single}");
    // Rational hours as given by a computed time.
    let rational = svg(
      "ClockGauge[{3, 0, 0}, ScaleRanges -> {{{0, 13/5}, {0, 0.05}} -> Red}]",
    );
    assert!(rational.contains(&fill("rgb(255,0,0)")), "{rational}");

    // Six majors of two steps each: labels every two hours.
    let six = svg("ClockGauge[{3, 0, 0}, ScaleDivisions -> {6, 2}]");
    for l in ["2", "4", "6", "8", "10", "12"] {
      assert!(has_label(&six, l), "{l}: {six}");
    }
    for l in ["1", "3", "11"] {
      assert!(!has_label(&six, l), "{l}: {six}");
    }
    let none = svg("ClockGauge[{3, 0, 0}, ScaleDivisions -> None]");
    assert!(!has_label(&none, "12"), "{none}");
    let default = svg("ClockGauge[{3, 0, 0}, ScaleDivisions -> {12, 5}]");
    assert_eq!(default, svg("ClockGauge[{3, 0, 0}]"));
  }
  #[test]
  fn clock_gauge_renders_graphics() {
    assert_eq!(interpret("ClockGauge[{10, 10, 25}]").unwrap(), "-Graphics-");
    assert_eq!(
      interpret("Head[ClockGauge[{17, 13, 103.1}, ScaleRanges -> {}]]")
        .unwrap(),
      "Graphics"
    );
    // The hands follow the time.
    assert_eq!(
      interpret(
        "ExportString[ClockGauge[{3, 0, 0}], \"SVG\"] != ExportString[ClockGauge[{9, 30, 0}], \"SVG\"]"
      )
      .unwrap(),
      "True"
    );
  }
  #[test]
  fn thermometer_gauge_renders_graphics() {
    assert_eq!(
      interpret("ThermometerGauge[5.5, {0, 10}]").unwrap(),
      "-Graphics-"
    );
    assert_eq!(interpret("ThermometerGauge[x]").unwrap(), "-Graphics-");
    assert_eq!(
      interpret("Head[ThermometerGauge[4, {0, 10}, GaugeLabels -> \"Value\"]]")
        .unwrap(),
      "Graphics"
    );
    // The mercury column grows with the value.
    assert_eq!(
      interpret(
        "ExportString[ThermometerGauge[2, {0, 10}], \"SVG\"] != ExportString[ThermometerGauge[8, {0, 10}], \"SVG\"]"
      )
      .unwrap(),
      "True"
    );
  }
  #[test]
  fn gauge_style_colors_the_filled_part() {
    // GaugeStyle colors the thermometer column and the bar gauges' fill.
    for f in ["ThermometerGauge", "VerticalGauge", "HorizontalGauge"] {
      let svg = interpret(&format!(
        "ExportString[{f}[3, {{0, 10}}, GaugeStyle -> Red], \"SVG\"]"
      ))
      .unwrap();
      assert!(svg.contains("rgb(255,0,0)"), "{f}: {svg}");
    }
  }
  #[test]
  fn bar_gauge_fill_follows_value_and_range() {
    assert_eq!(
      interpret(
        "ExportString[VerticalGauge[1, {0, 65}], \"SVG\"] != ExportString[VerticalGauge[40, {0, 65}], \"SVG\"]"
      )
      .unwrap(),
      "True"
    );
  }
  #[test]
  fn horizontal_gauge_without_range_gauges_against_zero_to_one() {
    // The `{min, max}` argument is optional: wolframscript gauges a bare
    // value against `{0, 1}` and still returns a Graphics, even when the
    // value is symbolic (the track is drawn, the marker is not).
    assert_eq!(interpret("HorizontalGauge[x]").unwrap(), "-Graphics-");
    assert_eq!(interpret("HorizontalGauge[0.5]").unwrap(), "-Graphics-");
    assert_eq!(interpret("AngularGauge[x]").unwrap(), "-Graphics-");
    assert_eq!(interpret("AngularGauge[0.5]").unwrap(), "-Graphics-");
    // An option may take the range argument's place.
    assert_eq!(
      interpret("HorizontalGauge[0.5, GaugeMarkers -> \"BarMarker\"]").unwrap(),
      "-Graphics-"
    );
  }
  #[test]
  fn horizontal_gauge_with_range_renders_graphics() {
    assert_eq!(
      interpret("HorizontalGauge[5.5, {0, 10}]").unwrap(),
      "-Graphics-"
    );
    assert_eq!(
      interpret("Head[HorizontalGauge[5.5, {0, 10}]]").unwrap(),
      "Graphics"
    );
  }
  // VerticalGauge is the same gauge stood upright: a single value 0.3 on
  // {0, 1} fills the track up to height 0.3, and each of several values
  // gets a marker at its height.
  #[test]
  fn vertical_gauge_renders_upright() {
    assert_eq!(
      interpret(
        "VerticalGauge[0.3, {0, 1}, GaugeStyle -> Red, ScaleDivisions -> None]"
      )
      .unwrap(),
      "-Graphics-"
    );
    // The scale runs upwards: the picture is taller than it is wide.
    let svg =
      interpret("ExportString[VerticalGauge[0.3, {0, 1}], \"SVG\"]").unwrap();
    let dim = |key: &str| -> f64 {
      svg
        .split(&format!("{key}=\""))
        .nth(1)
        .and_then(|s| s.split('"').next())
        .and_then(|s| s.parse().ok())
        .unwrap()
    };
    assert!(dim("height") > dim("width"), "{svg}");
  }

  /// Regression: the gauges rendered as black placeholders (a bare circle
  /// and line, a filled bar). WL draws a gray bezel, a labeled scale and
  /// a red needle or pointer.
  #[test]
  fn gauges_draw_wl_default_look() {
    let svg = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    let has_label = |s: &str, l: &str| s.contains(&format!(">{l}</text>"));
    let red = "rgb(186,62,50)";

    let angular = svg("AngularGauge[35, {0, 100}]");
    assert!(angular.contains(red), "red needle: {angular}");
    assert!(angular.contains("rgb(204,204,204)"), "bezel: {angular}");
    for l in ["0", "20", "40", "60", "80", "100"] {
      assert!(has_label(&angular, l), "{l}: {angular}");
    }

    let clock = svg("ClockGauge[{10, 15, 0}]");
    for l in 1..=12 {
      assert!(has_label(&clock, &l.to_string()), "{l}: {clock}");
    }

    let horizontal = svg("HorizontalGauge[0.6]");
    assert!(horizontal.contains(red), "{horizontal}");
    for l in ["0", "0.2", "0.4", "0.6", "0.8", "1.0"] {
      assert!(has_label(&horizontal, l), "{l}: {horizontal}");
    }

    let vertical = svg("VerticalGauge[7, {0, 10}]");
    assert!(vertical.contains(red), "{vertical}");
    assert!(has_label(&vertical, "10"), "{vertical}");

    let thermometer = svg("ThermometerGauge[37, {30, 45}]");
    for l in ["30", "35", "40", "45"] {
      assert!(has_label(&thermometer, l), "{l}: {thermometer}");
    }
  }
  #[test]
  fn horizontal_gauge_accepts_multiple_values() {
    // Multiple values (e.g. potential/total/kinetic energy) each render as
    // their own marker on the same scale.
    assert_eq!(
      interpret("HorizontalGauge[{1, 5, 9}, {0, 10}]").unwrap(),
      "-Graphics-"
    );
  }
  #[test]
  fn horizontal_gauge_accepts_options() {
    assert_eq!(
      interpret(
        "HorizontalGauge[5.5, {0, 10}, GaugeMarkers -> \"BarMarker\", ScaleDivisions -> {10, 10}]"
      )
      .unwrap(),
      "-Graphics-"
    );
  }
  /// Regression: a reversed range `{max, min}` drew no ticks or labels.
  #[test]
  fn horizontal_gauge_reversed_range_draws_its_scale() {
    let svg = interpret(
      "ExportString[HorizontalGauge[-300, {500, -1000}, ScaleDivisions -> {10, 10}], \"SVG\"]",
    )
    .unwrap();
    for l in ["-1000", "-600", "-200", "0", "400"] {
      assert!(svg.contains(&format!(">{l}</text>")), "{l}: {svg}");
    }
    // The scale runs from 500 on the left to -1000 on the right.
    let x_of = |l: &str| -> f64 {
      let i = svg.find(&format!(">{l}</text>")).unwrap();
      let tag = &svg[svg[..i].rfind("<text").unwrap()..i];
      tag
        .split("x=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .and_then(|s| s.parse().ok())
        .unwrap()
    };
    assert!(x_of("400") < x_of("-1000"), "{svg}");
  }

  /// Regression: values that came out of `/. sol` as one-element lists
  /// (`{x}`) were dropped instead of getting a marker.
  #[test]
  fn horizontal_gauge_flattens_nested_values() {
    let svg = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    assert_eq!(
      svg("HorizontalGauge[{2, {5}, {8}}, {0, 10}]"),
      svg("HorizontalGauge[{2, 5, 8}, {0, 10}]")
    );
  }

  /// `GaugeLabels` shows its label beside a linear gauge's scale: below by
  /// default, above with `Placed[…, Top]`.
  #[test]
  fn linear_gauge_labels() {
    let svg = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    let y_of = |svg: &str, l: &str| -> f64 {
      let i = svg.find(&format!(">{l}</text>")).unwrap();
      let tag = &svg[svg[..i].rfind("<text").unwrap()..i];
      tag
        .split(" y=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .and_then(|s| s.parse().ok())
        .unwrap()
    };
    let below = svg("HorizontalGauge[4, {0, 10}, GaugeLabels -> \"speed\"]");
    let above =
      svg("HorizontalGauge[4, {0, 10}, GaugeLabels -> Placed[\"speed\", Top]]");
    assert!(y_of(&below, "speed") > y_of(&below, "10"), "{below}");
    assert!(y_of(&above, "speed") < y_of(&above, "10"), "{above}");
    // Styled pieces keep their colors.
    let styled = svg(
      "HorizontalGauge[4, {0, 10}, GaugeLabels -> Placed[Row[{Style[\"a\", Red], Style[\"b\", Blue]}], Top]]",
    );
    assert!(styled.contains("rgb(255,0,0)"), "{styled}");
    assert!(styled.contains("rgb(0,0,255)"), "{styled}");
    // `None` shows nothing; `"Value"` shows the value.
    assert_eq!(
      svg("HorizontalGauge[4, {0, 10}, GaugeLabels -> None]"),
      svg("HorizontalGauge[4, {0, 10}]")
    );
    let value = svg("VerticalGauge[4.5, {0, 10}, GaugeLabels -> \"Value\"]");
    assert!(value.contains(">4.5</text>"), "{value}");
  }

  /// `GaugeMarkers -> "BarMarker"` draws a thin bar instead of the
  /// triangular pointer, `GaugeFaceStyle` fills a rounded face panel behind
  /// the scale and `GaugeLabels -> Placed[label, Top]` titles the gauge.
  #[test]
  fn linear_gauge_bar_marker_face_and_label() {
    let svg = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    let blue_rect = |s: &str| {
      s.split("<rect").skip(1).any(|r| {
        r.split('>')
          .next()
          .unwrap()
          .contains("fill=\"rgb(0,0,255)\"")
      })
    };
    let gauge = svg(
      "HorizontalGauge[{0.3, 0.7}, {0, 1}, GaugeMarkers -> \"BarMarker\", \
       GaugeFaceStyle -> \"GlassRectangle\", GaugeStyle -> Blue, \
       GaugeLabels -> Placed[\"speeds\", Top]]",
    );
    assert!(blue_rect(&gauge), "bar markers: {gauge}");
    assert!(!gauge.contains("<polygon"), "no triangles: {gauge}");
    assert!(gauge.contains("fill=\"rgb(217,217,217)\""), "face: {gauge}");
    assert!(gauge.contains(">speeds</text>"), "label: {gauge}");

    // A color face fills the panel with that color; a plain label sits on
    // a vertical gauge too, and the default markers stay triangles.
    let vertical = svg(
      "VerticalGauge[7, {0, 10}, GaugeFaceStyle -> RGBColor[1, 0, 0], \
       GaugeLabels -> \"level\"]",
    );
    assert!(vertical.contains("fill=\"rgb(255,0,0)\""), "{vertical}");
    assert!(vertical.contains(">level</text>"), "{vertical}");

    // Without the options there is no face and no label.
    let plain = svg("HorizontalGauge[0.3, {0, 1}, GaugeStyle -> Blue]");
    assert!(!blue_rect(&plain), "{plain}");
    assert!(!plain.contains("rgb(217,217,217)"), "{plain}");
  }
  #[test]
  fn linear_gauge_frame_style_and_size() {
    let svg = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    // The rounded rectangles of the panel, as (fill, width) pairs.
    let panels = |s: &str| -> Vec<(String, f64)> {
      s.split("<rect")
        .skip(1)
        .map(|r| r.split('>').next().unwrap().to_string())
        .filter(|r| r.contains(" rx="))
        .map(|r| {
          let attr = |name: &str| {
            r.split(&format!(" {name}=\""))
              .nth(1)
              .and_then(|v| v.split('"').next())
              .unwrap_or_default()
              .to_string()
          };
          (attr("fill"), attr("width").parse().unwrap())
        })
        .collect()
    };
    // `GaugeFrameStyle` fills a bezel band around the face, and
    // `GaugeFrameSize` widens it.
    let thin = svg(
      "HorizontalGauge[0.3, {0, 1}, GaugeFrameStyle -> Red, \
       GaugeFrameSize -> 0.01, GaugeFaceStyle -> Yellow, ImageSize -> 400]",
    );
    let thin = panels(&thin);
    assert_eq!(thin.len(), 2, "{thin:?}");
    assert_eq!(thin[0].0, "rgb(255,0,0)");
    assert_eq!(thin[1].0, "rgb(255,255,0)");
    assert!(thin[1].1 < thin[0].1, "face inside bezel: {thin:?}");

    let thick = panels(&svg(
      "HorizontalGauge[0.3, {0, 1}, GaugeFrameStyle -> Red, \
       GaugeFrameSize -> 0.05, GaugeFaceStyle -> Yellow, ImageSize -> 400]",
    ));
    assert!(
      thick[0].1 - thick[1].1 > thin[0].1 - thin[1].1 + 10.0,
      "wider band: {thick:?} vs {thin:?}"
    );

    // A frame style alone gives the gauge a white face inside its bezel.
    let framed =
      panels(&svg("VerticalGauge[3, {0, 10}, GaugeFrameStyle -> Blue]"));
    assert_eq!(framed.len(), 2, "{framed:?}");
    assert_eq!(framed[0].0, "rgb(0,0,255)");

    // `None` draws no bezel, only the face.
    let none = panels(&svg(
      "HorizontalGauge[0.3, {0, 1}, GaugeFrameStyle -> None, \
       GaugeFaceStyle -> Yellow]",
    ));
    assert_eq!(none.len(), 1, "{none:?}");
    assert_eq!(none[0].0, "rgb(255,255,0)");
  }
  #[test]
  fn color_replace() {
    assert_eq!(interpret("ColorReplace[x]").unwrap(), "ColorReplace[x]");
  }
  #[test]
  fn graph_plot_3d() {
    assert_eq!(interpret("GraphPlot3D[x]").unwrap(), "GraphPlot3D[x]");
  }
  #[test]
  fn button_function() {
    assert_eq!(interpret("ButtonFunction[x]").unwrap(), "ButtonFunction[x]");
  }
  #[test]
  fn sunday() {
    assert_eq!(interpret("Sunday[x]").unwrap(), "Sunday[x]");
  }
  #[test]
  fn frobenius_solve() {
    assert_eq!(
      interpret("FrobeniusSolve[x, y]").unwrap(),
      "FrobeniusSolve[x, y]"
    );
  }
  #[test]
  fn image_value() {
    assert_eq!(interpret("ImageValue[x]").unwrap(), "ImageValue[x]");
  }
  #[test]
  fn generated_parameters() {
    assert_eq!(
      interpret("GeneratedParameters[x]").unwrap(),
      "GeneratedParameters[x]"
    );
  }
  #[test]
  fn plot_region() {
    assert_eq!(interpret("PlotRegion[x]").unwrap(), "PlotRegion[x]");
  }
  #[test]
  fn matrix_log() {
    assert_eq!(interpret("MatrixLog[x]").unwrap(), "MatrixLog[x]");
  }
  #[test]
  fn density_histogram() {
    assert_eq!(
      interpret("DensityHistogram[x]").unwrap(),
      "DensityHistogram[x]"
    );
  }
  #[test]
  fn distribution_chart() {
    assert_eq!(
      interpret("DistributionChart[x]").unwrap(),
      "DistributionChart[x]"
    );
  }
  #[test]
  fn inverse_z_transform() {
    // x is constant with respect to y: x*DiscreteDelta[z], verified
    // against wolframscript (this previously asserted the
    // unimplemented-stub behavior InverseZTransform[x, y, z])
    assert_eq!(
      interpret("InverseZTransform[x, y, z]").unwrap(),
      "x*DiscreteDelta[z]"
    );
  }
  #[test]
  fn incidence_matrix() {
    assert_eq!(
      interpret("IncidenceMatrix[x]").unwrap(),
      "IncidenceMatrix[x]"
    );
  }
  #[test]
  fn notebooks() {
    assert_eq!(interpret("Notebooks[x]").unwrap(), "Notebooks[x]");
  }
  #[test]
  fn z_transform() {
    // x is constant with respect to y: Z{x} = (x*z)/(-1 + z), verified
    // against wolframscript (this previously asserted the
    // unimplemented-stub behavior ZTransform[x, y, z])
    assert_eq!(interpret("ZTransform[x, y, z]").unwrap(), "(x*z)/(-1 + z)");
  }
  #[test]
  fn least_squares() {
    assert_eq!(
      interpret("LeastSquares[x, y]").unwrap(),
      "LeastSquares[x, y]"
    );
  }
  #[test]
  fn feature_types() {
    assert_eq!(interpret("FeatureTypes[x]").unwrap(), "FeatureTypes[x]");
  }
  #[test]
  fn covariance_function() {
    assert_eq!(
      interpret("CovarianceFunction[x, y]").unwrap(),
      "CovarianceFunction[x, y]"
    );
  }
  #[test]
  fn xyz_color() {
    assert_eq!(interpret("XYZColor[x]").unwrap(), "XYZColor[x]");
  }
  #[test]
  fn graph_highlight_style() {
    assert_eq!(
      interpret("GraphHighlightStyle[x]").unwrap(),
      "GraphHighlightStyle[x]"
    );
  }
  #[test]
  fn image_trim() {
    assert_eq!(interpret("ImageTrim[x]").unwrap(), "ImageTrim[x]");
  }
  #[test]
  fn b_spline_surface() {
    assert_eq!(interpret("BSplineSurface[x]").unwrap(), "BSplineSurface[x]");
  }
  #[test]
  fn singular_value_list() {
    assert_eq!(
      interpret("SingularValueList[x]").unwrap(),
      "SingularValueList[x]"
    );
  }
  #[test]
  fn morphological_binarize() {
    assert_eq!(
      interpret("MorphologicalBinarize[x]").unwrap(),
      "MorphologicalBinarize[x]"
    );
  }
  #[test]
  fn vertex_weight() {
    assert_eq!(interpret("VertexWeight[x]").unwrap(), "VertexWeight[x]");
  }
  #[test]
  fn single_letter_italics() {
    assert_eq!(
      interpret("SingleLetterItalics[x]").unwrap(),
      "SingleLetterItalics[x]"
    );
  }
  #[test]
  fn polar_grid_lines() {
    assert_eq!(interpret("PolarGridLines[x]").unwrap(), "PolarGridLines[x]");
  }
  #[test]
  fn root_approximant() {
    assert_eq!(
      interpret("RootApproximant[x]").unwrap(),
      "RootApproximant[x]"
    );
  }
  #[test]
  fn interpretation() {
    assert_eq!(interpret("Interpretation[x]").unwrap(), "Interpretation[x]");
  }
  #[test]
  fn symmetric_group() {
    assert_eq!(interpret("SymmetricGroup[x]").unwrap(), "SymmetricGroup[x]");
  }
  #[test]
  fn databin() {
    assert_eq!(interpret("Databin[x]").unwrap(), "Databin[x]");
  }
  #[test]
  fn inverse_erf() {
    // InverseErf[0] = 0
    assert_eq!(interpret("InverseErf[0]").unwrap(), "0");
    // InverseErf[1] = Infinity
    assert_eq!(interpret("InverseErf[1]").unwrap(), "Infinity");
    // InverseErf[-1] = -Infinity
    assert_eq!(interpret("InverseErf[-1]").unwrap(), "-Infinity");
    // Symbolic — returns unevaluated (Wolfram does not simplify symbolically)
    assert_eq!(interpret("InverseErf[x]").unwrap(), "InverseErf[x]");
    assert_eq!(interpret("InverseErf[-x]").unwrap(), "InverseErf[-x]");
    // Out of range returns unevaluated
    assert_eq!(interpret("InverseErf[2]").unwrap(), "InverseErf[2]");
    assert_eq!(interpret("InverseErf[-2]").unwrap(), "InverseErf[-2]");
    // Numeric evaluation
    let result = interpret("InverseErf[0.5]").unwrap();
    assert!(result.starts_with("0.476936"), "InverseErf[0.5] = {result}");
    let result = interpret("InverseErf[-0.5]").unwrap();
    assert!(
      result.starts_with("-0.476936"),
      "InverseErf[-0.5] = {result}"
    );
    let result = interpret("InverseErf[0.9]").unwrap();
    assert!(result.starts_with("1.16308"), "InverseErf[0.9] = {result}");
    // Real-valued boundaries: 1.0 / -1.0 also yield ±Infinity.
    assert_eq!(interpret("InverseErf[1.0]").unwrap(), "Infinity");
    assert_eq!(interpret("InverseErf[-1.0]").unwrap(), "-Infinity");
    // InverseErfc analogs: 0 / 2 (and their Real forms) → ±Infinity.
    assert_eq!(interpret("InverseErfc[0]").unwrap(), "Infinity");
    assert_eq!(interpret("InverseErfc[0.0]").unwrap(), "Infinity");
    assert_eq!(interpret("InverseErfc[2]").unwrap(), "-Infinity");
    assert_eq!(interpret("InverseErfc[2.0]").unwrap(), "-Infinity");
    // Reflection for an exact rational z in (1, 2): InverseErfc[z] =
    // -InverseErfc[2 - z], keeping the argument in (0, 1).
    assert_eq!(interpret("InverseErfc[3/2]").unwrap(), "-InverseErfc[1/2]");
    assert_eq!(interpret("InverseErfc[7/4]").unwrap(), "-InverseErfc[1/4]");
    assert_eq!(interpret("InverseErfc[5/4]").unwrap(), "-InverseErfc[3/4]");
    // z in (0, 1) is left as-is.
    assert_eq!(interpret("InverseErfc[1/2]").unwrap(), "InverseErfc[1/2]");
  }
  #[test]
  fn smooth_density_histogram() {
    assert_eq!(
      interpret("SmoothDensityHistogram[x]").unwrap(),
      "SmoothDensityHistogram[x]"
    );
  }
  #[test]
  fn net_extract() {
    assert_eq!(interpret("NetExtract[x]").unwrap(), "NetExtract[x]");
  }
  #[test]
  fn hankel_h1() {
    assert_eq!(interpret("HankelH1[x, y]").unwrap(), "HankelH1[x, y]");
  }
  #[test]
  fn friday() {
    assert_eq!(interpret("Friday[x]").unwrap(), "Friday[x]");
  }
  #[test]
  fn cloud_import() {
    assert_eq!(interpret("CloudImport[x]").unwrap(), "CloudImport[x]");
  }
  #[test]
  fn temporary() {
    assert_eq!(interpret("Temporary[x]").unwrap(), "Temporary[x]");
  }
  #[test]
  fn service_connect() {
    assert_eq!(interpret("ServiceConnect[x]").unwrap(), "ServiceConnect[x]");
  }
  #[test]
  fn nonlinear_state_space_model() {
    assert_eq!(
      interpret("NonlinearStateSpaceModel[x]").unwrap(),
      "NonlinearStateSpaceModel[x]"
    );
  }
  #[test]
  fn closing() {
    assert_eq!(interpret("Closing[x]").unwrap(), "Closing[x]");
  }
  #[test]
  fn default_duration() {
    assert_eq!(
      interpret("DefaultDuration[x]").unwrap(),
      "DefaultDuration[x]"
    );
  }
  #[test]
  fn from_polar_coordinates_symbolic() {
    assert_eq!(
      interpret("FromPolarCoordinates[{r, theta}]").unwrap(),
      "{r*Cos[theta], r*Sin[theta]}"
    );
  }
  #[test]
  fn from_polar_coordinates_numeric() {
    assert_eq!(
      interpret("FromPolarCoordinates[{2, Pi/4}]").unwrap(),
      "{Sqrt[2], Sqrt[2]}"
    );
  }

  #[test]
  fn from_polar_coordinates_3d() {
    // Hyperspherical {r, t, p}: x1 = r Cos[t], x2 = r Sin[t] Cos[p],
    // x3 = r Sin[t] Sin[p]. (Woxi's Times canonicalization orders the
    // two Sin factors by argument, so Sin[p] precedes Sin[t]; the
    // expression is identical to wolframscript's r*Sin[t]*Sin[p].)
    assert_eq!(
      interpret("FromPolarCoordinates[{r, t, p}]").unwrap(),
      "{r*Cos[t], r*Cos[p]*Sin[t], r*Sin[p]*Sin[t]}"
    );
  }

  #[test]
  fn to_polar_coordinates_3d() {
    // ToPolarCoordinates[{x, y, z}] -> {Sqrt[x^2+y^2+z^2],
    // ArcCos[x/Sqrt[x^2+y^2+z^2]], ArcTan[y, z]}.
    assert_eq!(
      interpret("ToPolarCoordinates[{x, y, z}]").unwrap(),
      "{Sqrt[x^2 + y^2 + z^2], ArcCos[x/Sqrt[x^2 + y^2 + z^2]], ArcTan[y, z]}"
    );
  }

  // A list of points is converted point by point (along the last
  // dimension), even a list holding a single point.
  #[test]
  fn coordinate_conversions_of_point_lists() {
    for (code, expected) in [
      ("ToPolarCoordinates[{{1, 1}}]", "{{Sqrt[2], Pi/4}}"),
      (
        "ToPolarCoordinates[{{1, 1}, {0, 2}, {-3, 0}}]",
        "{{Sqrt[2], Pi/4}, {2, Pi/2}, {3, Pi}}",
      ),
      (
        "ToPolarCoordinates[{{{1, 1}}, {{0, 2}}}]",
        "{{{Sqrt[2], Pi/4}}, {{2, Pi/2}}}",
      ),
      (
        "FromPolarCoordinates[{{1, 0}, {2, Pi}}]",
        "{{1, 0}, {-2, 0}}",
      ),
      (
        "ToSphericalCoordinates[{{1, 0, 0}, {0, 3, 0}}]",
        "{{1, Pi/2, 0}, {3, Pi/2, Pi/2}}",
      ),
      ("FromSphericalCoordinates[{{2, Pi/2, 0}}]", "{{2, 0, 0}}"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn to_polar_coordinates_4d() {
    // 4-D hyperspherical: r, ArcCos[x/r], ArcCos[y/Sqrt[y²+z²+w²]],
    // ArcTan[z, w]. Inner radical drops the leading coordinates.
    assert_eq!(
      interpret("ToPolarCoordinates[{x, y, z, w}]").unwrap(),
      "{Sqrt[w^2 + x^2 + y^2 + z^2], ArcCos[x/Sqrt[w^2 + x^2 + y^2 + z^2]], ArcCos[y/Sqrt[w^2 + y^2 + z^2]], ArcTan[z, w]}"
    );
  }

  #[test]
  fn from_polar_coordinates_4d() {
    // 4-dim hyperspherical: extra Sin[p] Cos[q] / Sin[p] Sin[q] factors.
    assert_eq!(
      interpret("FromPolarCoordinates[{r, t, p, q}]").unwrap(),
      "{r*Cos[t], r*Cos[p]*Sin[t], r*Cos[q]*Sin[p]*Sin[t], r*Sin[p]*Sin[q]*Sin[t]}"
    );
  }
  #[test]
  fn to_polar_coordinates_symbolic() {
    assert_eq!(
      interpret("ToPolarCoordinates[{x, y}]").unwrap(),
      "{Sqrt[x^2 + y^2], ArcTan[x, y]}"
    );
  }
  #[test]
  fn to_polar_coordinates_numeric() {
    assert_eq!(
      interpret("ToPolarCoordinates[{1, 1}]").unwrap(),
      "{Sqrt[2], Pi/4}"
    );
  }
  #[test]
  fn from_spherical_coordinates() {
    assert_eq!(
      interpret("FromSphericalCoordinates[{r, theta, phi}]").unwrap(),
      "{r*Cos[phi]*Sin[theta], r*Sin[phi]*Sin[theta], r*Cos[theta]}"
    );
  }
  #[test]
  fn to_spherical_coordinates() {
    assert_eq!(
      interpret("ToSphericalCoordinates[{x, y, z}]").unwrap(),
      "{Sqrt[x^2 + y^2 + z^2], ArcTan[z, Sqrt[x^2 + y^2]], ArcTan[x, y]}"
    );
  }
  #[test]
  fn qr_decomposition_identity() {
    assert_eq!(
      interpret("QRDecomposition[{{1, 0}, {0, 1}}]").unwrap(),
      "{{{1, 0}, {0, 1}}, {{1, 0}, {0, 1}}}"
    );
  }
  #[test]
  fn qr_decomposition_3x3() {
    assert_eq!(
      interpret(
        "QRDecomposition[{{12, -51, 4}, {6, 167, -68}, {-4, 24, -41}}]"
      )
      .unwrap(),
      "{{{6/7, 3/7, -2/7}, {-69/175, 158/175, 6/35}, {-58/175, 6/175, -33/35}}, {{14, 21, -14}, {0, 175, -70}, {0, 0, 35}}}"
    );
  }
  #[test]
  fn continued_fraction_k_basic() {
    assert_eq!(
      interpret("ContinuedFractionK[k, {k, 1, 3}]").unwrap(),
      "7/10"
    );
  }
  #[test]
  fn continued_fraction_k_constant() {
    assert_eq!(
      interpret("ContinuedFractionK[1, {i, 1, 10}]").unwrap(),
      "55/89"
    );
  }
  #[test]
  fn continued_fraction_k_five() {
    assert_eq!(
      interpret("ContinuedFractionK[k, {k, 1, 5}]").unwrap(),
      "157/225"
    );
  }
  #[test]
  fn continued_fraction_k_three_arg() {
    // Three-argument form: K[f, g, {n, nmin, nmax}] uses f as the numerators
    // and g as the denominators.
    assert_eq!(
      interpret("ContinuedFractionK[1, n, {n, 1, 5}]").unwrap(),
      "157/225"
    );
    assert_eq!(
      interpret("ContinuedFractionK[2 n - 1, n^2, {n, 1, 4}]").unwrap(),
      "228/379"
    );
    assert_eq!(
      interpret("ContinuedFractionK[1, n, {n, 1, 1}]").unwrap(),
      "1"
    );
    // Symbolic numerator/denominator.
    assert_eq!(
      interpret("ContinuedFractionK[a, b, {n, 1, 2}]").unwrap(),
      "a/(a/b + b)"
    );
  }
  #[test]
  fn continued_fraction_k_infinity_constant_one() {
    // K_n=1^∞ 1/1 = 1/(1+1/(1+1/(1+...))) is the fixed point of x = 1/(1+x),
    // which equals -1 + GoldenRatio.
    assert_eq!(
      interpret("ContinuedFractionK[1, {n, 1, Infinity}]").unwrap(),
      "-1 + GoldenRatio"
    );
  }
  #[test]
  fn continued_fraction_k_two_element_iterator() {
    // The iterator {k, kmax} defaults kmin to 1, matching Table. Same value as
    // the explicit {k, 1, kmax} form.
    assert_eq!(interpret("ContinuedFractionK[k, {k, 3}]").unwrap(), "7/10");
    assert_eq!(
      interpret("ContinuedFractionK[k, {k, 5}]").unwrap(),
      "157/225"
    );
    // Three-argument (numerator, denominator) form with a two-element iterator.
    assert_eq!(
      interpret("ContinuedFractionK[1, n, {n, 3}]").unwrap(),
      "7/10"
    );
    assert_eq!(
      interpret("ContinuedFractionK[2 n - 1, n^2, {n, 4}]").unwrap(),
      "228/379"
    );
  }
  #[test]
  fn counts_by_odd_q() {
    assert_eq!(
      interpret("CountsBy[{1, 2, 3, 4, 5}, OddQ]").unwrap(),
      "<|True -> 3, False -> 2|>"
    );
  }
  #[test]
  fn counts_by_string_length() {
    assert_eq!(
      interpret(
        "CountsBy[{\"a\", \"bb\", \"c\", \"dd\", \"eee\"}, StringLength]"
      )
      .unwrap(),
      "<|1 -> 2, 2 -> 2, 3 -> 1|>"
    );
  }
  #[test]
  fn counts_by_lambda() {
    assert_eq!(
      interpret(
        r#"CountsBy[{"apple", "ant", "banana", "berry"}, StringTake[#, 1] &]"#
      )
      .unwrap(),
      "<|a -> 2, b -> 2|>"
    );
  }
  #[test]
  fn find_linear_recurrence_fibonacci() {
    assert_eq!(
      interpret("FindLinearRecurrence[{1, 1, 2, 3, 5, 8, 13}]").unwrap(),
      "{1, 1}"
    );
  }
  #[test]
  fn find_linear_recurrence_powers_of_2() {
    assert_eq!(
      interpret("FindLinearRecurrence[{1, 2, 4, 8, 16, 32}]").unwrap(),
      "{2}"
    );
  }
  #[test]
  fn sss_triangle_345() {
    assert_eq!(
      interpret("SSSTriangle[3, 4, 5]").unwrap(),
      "Triangle[{{0, 0}, {5, 0}, {16/5, 12/5}}]"
    );
  }
  #[test]
  fn sss_triangle_equilateral() {
    assert_eq!(
      interpret("SSSTriangle[1, 1, 1]").unwrap(),
      "Triangle[{{0, 0}, {1, 0}, {1/2, Sqrt[3]/2}}]"
    );
  }
  #[test]
  fn fold_pair_list_add_mul() {
    assert_eq!(
      interpret("FoldPairList[{#1 + #2, #1*#2}&, 1, {1, 2, 3}]").unwrap(),
      "{2, 3, 5}"
    );
  }
  #[test]
  fn fold_pair_list_sub() {
    assert_eq!(
      interpret("FoldPairList[{#1 + #2, #1 - #2}&, 0, {1, 2, 3}]").unwrap(),
      "{1, 1, 0}"
    );
  }
  // FoldPairList[f, x, list, g] emits g applied to the whole {emit, newState}
  // pair instead of just the first element.
  #[test]
  fn fold_pair_list_four_arg_identity() {
    assert_eq!(
      interpret(
        "FoldPairList[QuotientRemainder, 498, {100, 50, 20, 5, 1}, Identity]"
      )
      .unwrap(),
      "{{4, 98}, {1, 48}, {2, 8}, {1, 3}, {3, 0}}"
    );
  }
  #[test]
  fn fold_pair_list_four_arg_pure_function() {
    assert_eq!(
      interpret("FoldPairList[{#1 + #2, #1*#2}&, 2, {3, 4}, # + 100 &]")
        .unwrap(),
      "{{105, 106}, {110, 124}}"
    );
  }
  #[test]
  fn fold_pair_list_four_arg_symbolic() {
    assert_eq!(
      interpret("FoldPairList[{#1 + #2, #1*#2}&, 2, {3, 4}, f]").unwrap(),
      "{f[{5, 6}], f[{10, 24}]}"
    );
  }
  // FoldPair folds f[state, e] -> {emit, newState} and returns the last emit.
  #[test]
  fn fold_pair_add_mul() {
    assert_eq!(
      interpret("FoldPair[{#1 + #2, #1*#2}&, 1, {2, 3}]").unwrap(),
      "5"
    );
  }
  #[test]
  fn fold_pair_list_head_function() {
    // f = List makes each step emit the state and carry the element forward.
    assert_eq!(interpret("FoldPair[List, 1, {2, 3, 4}]").unwrap(), "3");
  }
  #[test]
  fn fold_pair_constant_state() {
    assert_eq!(
      interpret("FoldPair[{#1 - #2, #2}&, 100, {10, 20, 30}]").unwrap(),
      "-10"
    );
  }
  // The 4-argument form returns g applied to the final {emit, state} pair.
  #[test]
  fn fold_pair_post_function() {
    assert_eq!(
      interpret("FoldPair[{2 #1, #1 + #2}&, 1, {10, 20}, g]").unwrap(),
      "g[{22, 31}]"
    );
  }
  // FoldPair on an empty list stays unevaluated.
  #[test]
  fn fold_pair_empty_list() {
    assert_eq!(
      interpret("FoldPair[{#1, #2}&, x, {}]").unwrap(),
      "FoldPair[{#1, #2} & , x, {}]"
    );
  }
  // Two-argument form: FoldPairList[f, {a0, a1, ...}] seeds the state with the
  // first list element, i.e. FoldPairList[f, a0, {a1, ...}].
  #[test]
  fn fold_pair_list_two_arg() {
    assert_eq!(
      interpret("FoldPairList[{#1, #2}&, {1, 2, 3}]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("FoldPairList[{#1, #1 + #2}&, {10, 1, 2, 3}]").unwrap(),
      "{10, 11, 13}"
    );
  }
  #[test]
  fn fold_pair_two_arg() {
    assert_eq!(interpret("FoldPair[{#1, #2}&, {1, 2, 3}]").unwrap(), "2");
  }
  // The two-argument form needs at least two elements (a0 and a1); a zero- or
  // one-element list leaves it unevaluated, matching wolframscript.
  #[test]
  fn fold_pair_list_two_arg_too_short() {
    assert_eq!(
      interpret("FoldPairList[{#1, #2}&, {42}]").unwrap(),
      "FoldPairList[{#1, #2} & , {42}]"
    );
    assert_eq!(
      interpret("FoldPairList[{#1, #2}&, {}]").unwrap(),
      "FoldPairList[{#1, #2} & , {}]"
    );
    assert_eq!(
      interpret("FoldPair[{#1, #2}&, {42}]").unwrap(),
      "FoldPair[{#1, #2} & , {42}]"
    );
  }
  // When the step function doesn't return a two-element list, FoldPair emits
  // FoldPair::pair and stays unevaluated (matching wolframscript) rather than
  // failing silently.
  #[test]
  fn fold_pair_non_pair_result_stays_unevaluated() {
    assert_eq!(
      interpret("FoldPair[f, 1, {2, 3}]").unwrap(),
      "FoldPair[f, 1, {2, 3}]"
    );
    assert_eq!(
      interpret("FoldPair[g, 0, {1, 2, 3}]").unwrap(),
      "FoldPair[g, 0, {1, 2, 3}]"
    );
  }
  #[test]
  fn join_across_basic() {
    assert_eq!(
      interpret(
        "JoinAcross[{<|\"a\" -> 1, \"b\" -> 2|>}, {<|\"a\" -> 1, \"c\" -> 3|>}, \"a\"]"
      )
      .unwrap(),
      "{<|a -> 1, b -> 2, c -> 3|>}"
    );
  }
  #[test]
  fn join_across_multi() {
    assert_eq!(
      interpret(
        "JoinAcross[{<|\"a\" -> 1, \"b\" -> 2|>, <|\"a\" -> 2, \"b\" -> 3|>}, {<|\"a\" -> 1, \"c\" -> 10|>, <|\"a\" -> 2, \"c\" -> 20|>}, \"a\"]"
      )
      .unwrap(),
      "{<|a -> 1, b -> 2, c -> 10|>, <|a -> 2, b -> 3, c -> 20|>}"
    );
  }
  #[test]
  fn exponential_moving_average_real() {
    assert_eq!(
      interpret("ExponentialMovingAverage[{1, 2, 3, 4, 5}, 0.5]").unwrap(),
      "{1, 1.5, 2.25, 3.125, 4.0625}"
    );
  }
  #[test]
  fn exponential_moving_average_rational() {
    assert_eq!(
      interpret("ExponentialMovingAverage[{1, 2, 3, 4, 5}, 1/3]").unwrap(),
      "{1, 4/3, 17/9, 70/27, 275/81}"
    );
  }
  #[test]
  fn letter_counts_basic() {
    assert_eq!(
      interpret("LetterCounts[\"hello world\"]").unwrap(),
      "<|l -> 3, o -> 2, d -> 1, r -> 1, w -> 1, e -> 1, h -> 1|>"
    );
  }

  #[test]
  fn letter_counts_ties_use_reverse_first_occurrence() {
    // Repeated letters with equal counts are ordered by reverse first
    // occurrence (matching CharacterCounts and wolframscript): in
    // "mississippi" s first appears after i, so s -> 4 precedes i -> 4.
    assert_eq!(
      interpret("LetterCounts[\"mississippi\"]").unwrap(),
      "<|s -> 4, i -> 4, p -> 2, m -> 1|>"
    );
    assert_eq!(
      interpret("LetterCounts[\"tooth\"]").unwrap(),
      "<|o -> 2, t -> 2, h -> 1|>"
    );
    assert_eq!(
      interpret("LetterCounts[\"xxyyzz\"]").unwrap(),
      "<|z -> 2, y -> 2, x -> 2|>"
    );
  }
  #[test]
  fn text_words_basic() {
    assert_eq!(
      interpret("TextWords[\"the cat sat on the mat\"]").unwrap(),
      "{the, cat, sat, on, the, mat}"
    );
  }
  #[test]
  fn text_words_with_punctuation() {
    assert_eq!(
      interpret("TextWords[\"Hello, World! This is a test.\"]").unwrap(),
      "{Hello, World, This, is, a, test}"
    );
  }
  #[test]
  fn text_words_keeps_internal_punctuation() {
    // Internal hyphens/apostrophes are part of the word.
    assert_eq!(interpret("TextWords[\"YT-1300\"]").unwrap(), "{YT-1300}");
    assert_eq!(
      interpret("TextWords[\"don't stop\"]").unwrap(),
      "{don't, stop}"
    );
  }
  #[test]
  fn text_words_count_limit() {
    // TextWords[s, n] returns the first n words.
    assert_eq!(
      interpret("TextWords[\"first second third fourth\", 2]").unwrap(),
      "{first, second}"
    );
  }
  #[test]
  fn text_words_count_exceeds_length() {
    assert_eq!(interpret("TextWords[\"a b c\", 5]").unwrap(), "{a, b, c}");
  }
  #[test]
  fn text_cases_word() {
    // TextCases[s, "Word"] mirrors TextWords.
    assert_eq!(
      interpret("TextCases[\"The cat sat on the mat.\", \"Word\"]").unwrap(),
      "{The, cat, sat, on, the, mat}"
    );
  }
  #[test]
  fn text_cases_sentence() {
    // TextCases[s, "Sentence"] mirrors TextSentences.
    assert_eq!(
      interpret("TextCases[\"Hello world. How are you? Fine.\", \"Sentence\"]")
        .unwrap(),
      "{Hello world., How are you?, Fine.}"
    );
  }
  #[test]
  fn text_cases_word_count_limit() {
    // TextCases[s, "Word", n] keeps only the first n words.
    assert_eq!(
      interpret("TextCases[\"one two three four\", \"Word\", 2]").unwrap(),
      "{one, two}"
    );
  }
  #[test]
  fn text_cases_unknown_type_unevaluated() {
    // "Character" is not a supported content type; stays unevaluated.
    assert_eq!(
      interpret("TextCases[\"a b c\", \"Character\"]").unwrap(),
      "TextCases[a b c, Character]"
    );
  }
  #[test]
  fn word_counts_basic() {
    assert_eq!(
      interpret("WordCounts[\"the cat sat on the mat\"]").unwrap(),
      "<|the -> 2, mat -> 1, on -> 1, sat -> 1, cat -> 1|>"
    );
  }
  #[test]
  fn word_counts_strips_punctuation() {
    // Trailing punctuation must not make "fish," and "fish" distinct words.
    assert_eq!(
      interpret("WordCounts[\"one fish, two fish, red fish\"]").unwrap(),
      "<|fish -> 3, red -> 1, two -> 1, one -> 1|>"
    );
  }
  #[test]
  fn word_counts_keeps_internal_punctuation() {
    // Internal hyphens/apostrophes are part of the word.
    assert_eq!(
      interpret("WordCounts[\"YT-1300 and don't stop\"]").unwrap(),
      "<|stop -> 1, don't -> 1, and -> 1, YT-1300 -> 1|>"
    );
  }
  #[test]
  fn word_counts_bigrams() {
    assert_eq!(
      interpret("WordCounts[\"the fox jumped over the hare.\", 2]").unwrap(),
      "<|{the, hare} -> 1, {over, the} -> 1, {jumped, over} -> 1, \
       {fox, jumped} -> 1, {the, fox} -> 1|>"
    );
  }
  #[test]
  fn word_counts_bigrams_with_repeats() {
    assert_eq!(
      interpret("WordCounts[\"a b a b a\", 2]").unwrap(),
      "<|{b, a} -> 2, {a, b} -> 2|>"
    );
  }
  #[test]
  fn word_counts_ngram_too_long() {
    assert_eq!(interpret("WordCounts[\"hi\", 5]").unwrap(), "<||>");
  }
  // Only the words go — the spaces and punctuation around them stay put,
  // so a deleted word leaves a gap behind, as in wolframscript.
  #[test]
  fn delete_stopwords_string_keeps_punctuation_and_spacing() {
    assert_eq!(
      interpret(
        "DeleteStopwords[\"A long time ago, in a galaxy far, far away\"]"
      )
      .unwrap(),
      " long time ago,   galaxy far, far away"
    );
  }
  #[test]
  fn delete_stopwords_string_is_case_insensitive() {
    assert_eq!(
      interpret("DeleteStopwords[\"THE Quick Brown Fox\"]").unwrap(),
      " Quick Brown Fox"
    );
  }
  #[test]
  fn delete_stopwords_list_of_words() {
    assert_eq!(
      interpret("DeleteStopwords[{\"a\", \"list\", \"of\", \"words\"}]")
        .unwrap(),
      "{list, words}"
    );
  }
  #[test]
  fn delete_stopwords_list_keeps_non_stopwords() {
    assert_eq!(
      interpret("DeleteStopwords[{\"cat\", \"dog\", \"is\"}]").unwrap(),
      "{cat, dog}"
    );
  }
  // An association is not a string or a list of strings, so it is rejected.
  #[test]
  fn delete_stopwords_association_is_an_error() {
    let r = woxi::interpret_with_stdout(
      "DeleteStopwords[WordCounts[\"the cat sat on the mat\"]]",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "DeleteStopwords[<|the -> 2, mat -> 1, on -> 1, sat -> 1, cat -> 1|>]"
    );
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "DeleteStopwords::strse: A string or list of strings is expected at position 1 in"
      )),
      "warnings={:?}",
      r.warnings
    );
  }
  #[test]
  fn delete_stopwords_no_stopwords_present() {
    assert_eq!(
      interpret("DeleteStopwords[\"cats dogs birds\"]").unwrap(),
      "cats dogs birds"
    );
  }
  // WordFrequency[text, word] gives the fraction of words equal to `word`.
  #[test]
  fn word_frequency_basic() {
    assert_eq!(
      interpret("WordFrequency[\"a b a c\", \"a\"]").unwrap(),
      "0.5"
    );
  }
  #[test]
  fn word_frequency_word_list() {
    assert_eq!(
      interpret("WordFrequency[\"a b a c\", {\"a\", \"c\"}]").unwrap(),
      "<|a -> 0.5, c -> 0.25|>"
    );
  }
  #[test]
  fn word_frequency_case_sensitive() {
    assert_eq!(
      interpret("WordFrequency[\"The cat\", \"the\"]").unwrap(),
      "0."
    );
  }
  #[test]
  fn word_frequency_ignore_case() {
    let v: f64 =
      interpret("WordFrequency[\"The cat the\", \"the\", IgnoreCase -> True]")
        .unwrap()
        .parse()
        .unwrap();
    assert!((v - 2.0 / 3.0).abs() < 1e-12, "got {v}");
  }
  #[test]
  fn word_frequency_absent_word() {
    assert_eq!(interpret("WordFrequency[\"a b c\", \"z\"]").unwrap(), "0.");
  }
  #[test]
  fn text_sentences_basic() {
    assert_eq!(
      interpret(
        "TextSentences[\"This is a sentence.  This is another sentence.\"]"
      )
      .unwrap(),
      "{This is a sentence., This is another sentence.}"
    );
  }
  #[test]
  fn text_sentences_mixed_terminators() {
    assert_eq!(
      interpret("TextSentences[\"Hello world! How are you? I am fine.\"]")
        .unwrap(),
      "{Hello world!, How are you?, I am fine.}"
    );
  }
  #[test]
  fn text_sentences_abbreviations() {
    assert_eq!(
      interpret(
        "TextSentences[\"Dr. Smith went to Washington. He arrived at 3 p.m. on Tuesday.\"]"
      )
      .unwrap(),
      "{Dr. Smith went to Washington., He arrived at 3 p.m. on Tuesday.}"
    );
  }
  #[test]
  fn text_sentences_abbreviation_before_capital() {
    // "p.m." does not end a sentence even before a capitalized word
    assert_eq!(
      interpret(
        "TextSentences[\"He arrived at 3 p.m. He left at 4 a.m. the next day.\"]"
      )
      .unwrap(),
      "{He arrived at 3 p.m. He left at 4 a.m. the next day.}"
    );
  }
  #[test]
  fn text_sentences_titles_and_initials() {
    assert_eq!(
      interpret("TextSentences[\"Mr. Jones met Mrs. Smith. They talked.\"]")
        .unwrap(),
      "{Mr. Jones met Mrs. Smith., They talked.}"
    );
    assert_eq!(
      interpret(
        "TextSentences[\"J. R. R. Tolkien wrote books. They are long.\"]"
      )
      .unwrap(),
      "{J. R. R. Tolkien wrote books., They are long.}"
    );
  }
  #[test]
  fn text_sentences_internal_periods() {
    assert_eq!(
      interpret("TextSentences[\"The U.S.A. is big. It has 50 states.\"]")
        .unwrap(),
      "{The U.S.A. is big., It has 50 states.}"
    );
  }
  #[test]
  fn text_sentences_ellipsis_and_punctuation_runs() {
    assert_eq!(
      interpret("TextSentences[\"What?! Really?? Yes... I think so.\"]")
        .unwrap(),
      "{What?!, Really??, Yes... I think so.}"
    );
  }
  #[test]
  fn text_sentences_decimal_not_boundary() {
    assert_eq!(
      interpret("TextSentences[\"I paid $5.50 for it. Then I left.\"]")
        .unwrap(),
      "{I paid $5.50 for it., Then I left.}"
    );
  }
  #[test]
  fn text_sentences_number_abbreviation() {
    assert_eq!(
      interpret("TextSentences[\"No. 5 is missing. Check again.\"]").unwrap(),
      "{No. 5 is missing., Check again.}"
    );
  }
  #[test]
  fn text_sentences_lowercase_after_period_splits() {
    assert_eq!(
      interpret("TextSentences[\"This is fine. okay then.\"]").unwrap(),
      "{This is fine., okay then.}"
    );
  }
  #[test]
  fn text_sentences_closing_quote() {
    assert_eq!(
      interpret("TextSentences[\"He said \\\"Stop!\\\" Then he ran.\"]")
        .unwrap(),
      "{He said \"Stop!\", Then he ran.}"
    );
  }
  #[test]
  fn text_sentences_first_n() {
    assert_eq!(
      interpret(
        "TextSentences[\"This is a sentence.  This is another sentence.\", 1]"
      )
      .unwrap(),
      "{This is a sentence.}"
    );
    // n larger than the number of sentences returns all of them
    assert_eq!(
      interpret("TextSentences[\"Hello world! How are you?\", 5]").unwrap(),
      "{Hello world!, How are you?}"
    );
  }
  #[test]
  fn text_sentences_no_terminator_and_empty() {
    assert_eq!(
      interpret("TextSentences[\"One sentence only\"]").unwrap(),
      "{One sentence only}"
    );
    assert_eq!(interpret("TextSentences[\"\"]").unwrap(), "{}");
  }
  #[test]
  fn text_sentences_invalid_args_stay_unevaluated() {
    // Non-positive n: TextSentences::arg2 message, unevaluated
    assert_eq!(
      interpret("TextSentences[\"A b c. D e f.\", 0]").unwrap(),
      "TextSentences[A b c. D e f., 0]"
    );
    // Non-string first argument: TextSentences::arg1 message, unevaluated
    assert_eq!(interpret("TextSentences[42]").unwrap(), "TextSentences[42]");
  }
  #[test]
  fn orthogonal_matrix_q_identity() {
    assert_eq!(
      interpret("OrthogonalMatrixQ[{{1, 0}, {0, 1}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn orthogonal_matrix_q_rotation() {
    assert_eq!(
      interpret("OrthogonalMatrixQ[{{0, -1}, {1, 0}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn orthogonal_matrix_q_non_orthogonal() {
    assert_eq!(
      interpret("OrthogonalMatrixQ[{{1, 1}, {0, 1}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn circle_through_basic() {
    assert_eq!(
      interpret("CircleThrough[{{0, 0}, {1, 0}, {0, 1}}]").unwrap(),
      "Circle[{1/2, 1/2}, 1/Sqrt[2]]"
    );
  }
  #[test]
  fn circle_through_unit() {
    assert_eq!(
      interpret("CircleThrough[{{1, 0}, {-1, 0}, {0, 1}}]").unwrap(),
      "Circle[{0, 0}, 1]"
    );
  }
  #[test]
  fn numerical_sort_basic() {
    assert_eq!(
      interpret("NumericalSort[{\"b3\", \"a1\", \"c2\", \"a10\"}]").unwrap(),
      "{a1, a10, b3, c2}"
    );
  }
  #[test]
  fn numerical_sort_numbers() {
    assert_eq!(
      interpret("NumericalSort[{\"file10\", \"file2\", \"file1\"}]").unwrap(),
      "{file1, file10, file2}"
    );
  }
  // Symbolic constants and exact forms sort by their numeric value, not by
  // their textual representation.
  #[test]
  fn numerical_sort_symbolic_values() {
    assert_eq!(
      interpret("NumericalSort[{Pi, E, 2, Sqrt[2]}]").unwrap(),
      "{Sqrt[2], 2, E, Pi}"
    );
    assert_eq!(
      interpret("NumericalSort[{Sqrt[10], 3, Pi}]").unwrap(),
      "{3, Pi, Sqrt[10]}"
    );
  }
  // Rationals and plain numbers sort numerically (including negatives/reals).
  #[test]
  fn numerical_sort_rationals_and_reals() {
    assert_eq!(
      interpret("NumericalSort[{1/3, 1/2, 1/4}]").unwrap(),
      "{1/4, 1/3, 1/2}"
    );
    assert_eq!(
      interpret("NumericalSort[{3.5, 1, 2, -1}]").unwrap(),
      "{-1, 1, 2, 3.5}"
    );
  }
  // Vectors compare component-wise by numeric value.
  #[test]
  fn numerical_sort_vectors() {
    assert_eq!(
      interpret("NumericalSort[{{2, 1}, {1, 3}, {1, 2}}]").unwrap(),
      "{{1, 2}, {1, 3}, {2, 1}}"
    );
  }
  #[test]
  fn from_coefficient_rules_basic() {
    assert_eq!(
      interpret("FromCoefficientRules[{{0} -> 1, {1} -> 3, {2} -> 5}, x]")
        .unwrap(),
      "1 + 3*x + 5*x^2"
    );
  }
  // Multivariate form: the variable spec is a list and each exponent vector
  // selects powers of the corresponding variable.
  #[test]
  fn from_coefficient_rules_multivariate() {
    assert_eq!(
      interpret("FromCoefficientRules[{{2, 0} -> 1, {0, 2} -> 1}, {x, y}]")
        .unwrap(),
      "x^2 + y^2"
    );
    assert_eq!(
      interpret("FromCoefficientRules[{{1, 1} -> 4}, {x, y}]").unwrap(),
      "4*x*y"
    );
    assert_eq!(
      interpret("FromCoefficientRules[{{2, 0, 1} -> 3}, {x, y, z}]").unwrap(),
      "3*x^2*z"
    );
    // A constant term (all-zero exponent vector) drops every variable factor.
    assert_eq!(
      interpret("FromCoefficientRules[{{0, 0} -> 7}, {x, y}]").unwrap(),
      "7"
    );
    // An empty rule list reconstructs to 0.
    assert_eq!(interpret("FromCoefficientRules[{}, {x, y}]").unwrap(), "0");
    // Round-trips with CoefficientRules.
    assert_eq!(
      interpret(
        "FromCoefficientRules[CoefficientRules[(x + y)^3, {x, y}], {x, y}]"
      )
      .unwrap(),
      "x^3 + 3*x^2*y + 3*x*y^2 + y^3"
    );
  }
  // PolynomialExtendedGCD skipped - requires polynomial GCD infrastructure
  #[test]
  fn count_distinct_basic() {
    assert_eq!(interpret("CountDistinct[{1, 2, 3, 2, 1, 4}]").unwrap(), "4");
  }
  #[test]
  fn count_distinct_strings() {
    assert_eq!(
      interpret("CountDistinct[{\"a\", \"b\", \"a\", \"c\"}]").unwrap(),
      "3"
    );
  }
  // CountDistinct of an association counts its distinct values.
  #[test]
  fn count_distinct_association() {
    assert_eq!(
      interpret("CountDistinct[<|\"a\" -> 1, \"b\" -> 2, \"c\" -> 2|>]")
        .unwrap(),
      "2"
    );
    assert_eq!(
      interpret("CountDistinct[<|1 -> x, 2 -> y, 3 -> x|>]").unwrap(),
      "2"
    );
    assert_eq!(interpret("CountDistinct[<||>]").unwrap(), "0");
  }

  // CountDistinct[list, test] counts what DeleteDuplicates keeps under that
  // sameness test. The grouping is not transitive: with `Abs[#1 - #2] < 2`
  // every consecutive pair of {1, 2, 3, 4, 5} is "the same", yet the answer
  // is 3, because each element is only compared with the ones already kept.
  #[test]
  fn count_distinct_with_sameness_test() {
    assert_eq!(
      interpret("CountDistinct[{1, 2, 4}, Abs[#1 - #2] < 2 &]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("CountDistinct[{1, 2, 3, 4, 5}, Abs[#1 - #2] < 2 &]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("CountDistinct[{1, 5, 2, 6}, Abs[#1 - #2] < 2 &]").unwrap(),
      "2"
    );
    // An association is counted by its values.
    assert_eq!(
      interpret(
        "CountDistinct[<|\"a\" -> 1, \"b\" -> 2, \"c\" -> 4|>, \
         Abs[#1 - #2] < 2 &]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(interpret("CountDistinct[{}, Equal]").unwrap(), "0");
  }

  // DeleteAdjacentDuplicates keeps the first element of each run, where a
  // test decides what continues a run — the same grouping Split makes.
  #[test]
  fn delete_adjacent_duplicates_with_test() {
    assert_eq!(
      interpret("DeleteAdjacentDuplicates[{1, 2, 4, 7}, Abs[#1 - #2] < 3 &]")
        .unwrap(),
      "{1, 7}"
    );
    assert_eq!(
      interpret(
        "DeleteAdjacentDuplicates[{1, 2, 4, 7, 8}, Abs[#1 - #2] < 2 &]"
      )
      .unwrap(),
      "{1, 4, 7}"
    );
    // Consecutive elements are compared, so a whole chain collapses.
    assert_eq!(
      interpret("DeleteAdjacentDuplicates[{1, 2, 3}, Abs[#1 - #2] < 2 &]")
        .unwrap(),
      "{1}"
    );
    assert_eq!(
      interpret(
        "DeleteAdjacentDuplicates[{\"a\", \"A\", \"b\", \"B\"}, \
         SameQ[ToLowerCase[#1], ToLowerCase[#2]] &]"
      )
      .unwrap(),
      "{a, b}"
    );
    assert_eq!(
      interpret("DeleteAdjacentDuplicates[{}, Equal]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("DeleteAdjacentDuplicates[{1}, Equal]").unwrap(),
      "{1}"
    );
  }

  // On an association the runs come from the values, and the first key of
  // each run is kept.
  #[test]
  fn delete_adjacent_duplicates_on_an_association() {
    assert_eq!(
      interpret(
        "DeleteAdjacentDuplicates[\
         Association[a -> 1, b -> 1, c -> 2, d -> 2, e -> 1]]"
      )
      .unwrap(),
      "<|a -> 1, c -> 2, e -> 1|>"
    );
    assert_eq!(
      interpret(
        "DeleteAdjacentDuplicates[Association[a -> 1, b -> 1, c -> 2], Equal]"
      )
      .unwrap(),
      "<|a -> 1, c -> 2|>"
    );
  }

  #[test]
  fn count_distinct_by() {
    // Count distinct values of f applied to each element.
    assert_eq!(interpret("CountDistinctBy[{1, -1, 2}, Abs]").unwrap(), "2");
    assert_eq!(
      interpret("CountDistinctBy[{1, 2, 3, 4, 5}, EvenQ]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret(
        "CountDistinctBy[{\"a\", \"bb\", \"cc\", \"d\"}, StringLength]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(interpret("CountDistinctBy[{}, Abs]").unwrap(), "0");
    assert_eq!(interpret("CountDistinctBy[{1, 2, 3}, #^2 &]").unwrap(), "3");
  }
  #[test]
  fn diagonalizable_matrix_q_true() {
    assert_eq!(
      interpret("DiagonalizableMatrixQ[{{1, 0}, {0, 2}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn diagonalizable_matrix_q_false() {
    assert_eq!(
      interpret("DiagonalizableMatrixQ[{{1, 1}, {0, 1}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn positive_semidefinite_matrix_q_true() {
    assert_eq!(
      interpret("PositiveSemidefiniteMatrixQ[{{1, 0}, {0, 1}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn positive_semidefinite_matrix_q_false() {
    assert_eq!(
      interpret("PositiveSemidefiniteMatrixQ[{{1, 2}, {2, 1}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn symmetric_polynomial_1() {
    assert_eq!(
      interpret("SymmetricPolynomial[1, {a, b, c}]").unwrap(),
      "a + b + c"
    );
  }
  #[test]
  fn symmetric_polynomial_2() {
    assert_eq!(
      interpret("SymmetricPolynomial[2, {a, b, c}]").unwrap(),
      "a*b + a*c + b*c"
    );
  }
  #[test]
  fn symmetric_polynomial_3() {
    assert_eq!(
      interpret("SymmetricPolynomial[3, {a, b, c}]").unwrap(),
      "a*b*c"
    );
  }
  // SymmetricReduction[f, vars, {s..}] writes the symmetric part of f in the
  // elementary symmetric variables s_k and returns {symmetric_part, remainder}.
  #[test]
  fn symmetric_reduction_three_arg() {
    assert_eq!(
      interpret("SymmetricReduction[x^2 + y^2, {x, y}, {s1, s2}]").unwrap(),
      "{s1^2 - 2*s2, 0}"
    );
    assert_eq!(
      interpret("SymmetricReduction[x^3 + y^3, {x, y}, {s1, s2}]").unwrap(),
      "{s1^3 - 3*s1*s2, 0}"
    );
    assert_eq!(
      interpret("SymmetricReduction[x^2 y + x y^2, {x, y}, {s1, s2}]").unwrap(),
      "{s1*s2, 0}"
    );
    assert_eq!(
      interpret("SymmetricReduction[x + y + z, {x, y, z}, {s1, s2, s3}]")
        .unwrap(),
      "{s1, 0}"
    );
  }
  // A non-symmetric input leaves a remainder; f == symmetric_part + remainder.
  #[test]
  fn symmetric_reduction_remainder() {
    assert_eq!(
      interpret("SymmetricReduction[x^2 + y, {x, y}, {s1, s2}]").unwrap(),
      "{s1^2 - 2*s2, y - y^2}"
    );
  }
  // A symbolic coefficient and custom symmetric-variable names are carried.
  #[test]
  fn symmetric_reduction_symbolic_coeff_and_names() {
    assert_eq!(
      interpret("SymmetricReduction[a x^2 + a y^2, {x, y}, {s1, s2}]").unwrap(),
      "{a*s1^2 - 2*a*s2, 0}"
    );
    assert_eq!(
      interpret("SymmetricReduction[x^3 + y^3, {x, y}, {u, v}]").unwrap(),
      "{u^3 - 3*u*v, 0}"
    );
  }
  // Two-argument form substitutes the elementary symmetric polynomials back.
  #[test]
  fn symmetric_reduction_two_arg() {
    assert_eq!(
      interpret("SymmetricReduction[x^2 + y^2, {x, y}]").unwrap(),
      "{-2*x*y + (x + y)^2, 0}"
    );
    assert_eq!(
      interpret("SymmetricReduction[x^2 y + x y^2, {x, y}]").unwrap(),
      "{x*y*(x + y), 0}"
    );
    assert_eq!(
      interpret("SymmetricReduction[x^2 + y^2 + z^2, {x, y, z}]").unwrap(),
      "{(x + y + z)^2 - 2*(x*y + x*z + y*z), 0}"
    );
  }
  #[test]
  fn adjugate_2x2() {
    assert_eq!(
      interpret("Adjugate[{{1, 2}, {3, 4}}]").unwrap(),
      "{{4, -2}, {-3, 1}}"
    );
  }
  #[test]
  fn adjugate_3x3() {
    assert_eq!(
      interpret("Adjugate[{{1, 2, 3}, {0, 4, 5}, {1, 0, 6}}]").unwrap(),
      "{{24, -12, -2}, {5, 3, -5}, {-4, 2, 4}}"
    );
  }
  #[test]
  fn coordinate_bounds_basic() {
    assert_eq!(
      interpret("CoordinateBounds[{{1, 5}, {3, 2}, {-1, 7}}]").unwrap(),
      "{{-1, 3}, {2, 7}}"
    );
  }
  #[test]
  fn coordinate_bounds_doc_example() {
    assert_eq!(
      interpret("CoordinateBounds[{{0, 1}, {1, 2}, {2, 1}, {3, 2}, {4, 0}}]")
        .unwrap(),
      "{{0, 4}, {0, 2}}"
    );
  }
  #[test]
  fn coordinate_bounds_scalar_pad() {
    assert_eq!(
      interpret(
        "CoordinateBounds[{{0, 1}, {1, 2}, {2, 1}, {3, 2}, {4, 0}}, 1]"
      )
      .unwrap(),
      "{{-1, 5}, {-1, 3}}"
    );
  }
  #[test]
  fn coordinate_bounds_scalar_pad_zero() {
    assert_eq!(
      interpret("CoordinateBounds[{{1, 5}, {3, 2}, {-1, 7}}, 0]").unwrap(),
      "{{-1, 3}, {2, 7}}"
    );
  }
  #[test]
  fn coordinate_bounds_scaled_rational() {
    assert_eq!(
      interpret("CoordinateBounds[{{1, 5}, {3, 2}, {-1, 7}}, Scaled[1/2]]")
        .unwrap(),
      "{{-3, 5}, {-1/2, 19/2}}"
    );
  }
  #[test]
  fn coordinate_bounds_list_pad() {
    assert_eq!(
      interpret(
        "CoordinateBounds[{{0, 1}, {1, 2}, {2, 1}, {3, 2}, {4, 0}}, {1, 2}]"
      )
      .unwrap(),
      "{{-1, 5}, {-2, 4}}"
    );
  }
  #[test]
  fn coordinate_bounds_pair_pad() {
    assert_eq!(
      interpret(
        "CoordinateBounds[{{0, 1}, {1, 2}, {2, 1}, {3, 2}, {4, 0}}, {{1, 2}, {3, 4}}]"
      )
      .unwrap(),
      "{{-1, 6}, {-3, 6}}"
    );
  }
  #[test]
  fn coordinate_bounds_pair_pad_simple() {
    assert_eq!(
      interpret(
        "CoordinateBounds[{{1, 5}, {3, 2}, {-1, 7}}, {{0, 1}, {2, 3}}]"
      )
      .unwrap(),
      "{{-1, 4}, {0, 10}}"
    );
  }
  #[test]
  fn coordinate_bounds_3d_basic() {
    assert_eq!(
      interpret("CoordinateBounds[{{1,2,3}, {4,5,6}, {0,3,9}}]").unwrap(),
      "{{0, 4}, {2, 5}, {3, 9}}"
    );
  }
  #[test]
  fn coordinate_bounds_3d_list_pad() {
    assert_eq!(
      interpret("CoordinateBounds[{{1,2,3}, {4,5,6}, {0,3,9}}, {1, 2, 3}]")
        .unwrap(),
      "{{-1, 5}, {0, 7}, {0, 12}}"
    );
  }
  #[test]
  fn coordinate_bounds_mixed_scaled_in_list() {
    assert_eq!(
      interpret(
        "CoordinateBounds[{{0, 1}, {1, 2}, {2, 1}, {3, 2}, {4, 0}}, {Scaled[1/4], 1}]"
      )
      .unwrap(),
      "{{-1, 5}, {-1, 3}}"
    );
  }
  // CoordinateBoundingBox is the corner form of CoordinateBounds:
  // {{xmin, ymin, ...}, {xmax, ymax, ...}}.
  #[test]
  fn coordinate_bounding_box_basic() {
    assert_eq!(
      interpret("CoordinateBoundingBox[{{1, 2}, {3, 4}, {0, 5}}]").unwrap(),
      "{{0, 2}, {3, 5}}"
    );
  }
  #[test]
  fn coordinate_bounding_box_scalar_pad() {
    assert_eq!(
      interpret("CoordinateBoundingBox[{{1, 2}, {3, 4}, {0, 5}}, 1]").unwrap(),
      "{{-1, 1}, {4, 6}}"
    );
  }
  #[test]
  fn coordinate_bounding_box_list_pad() {
    assert_eq!(
      interpret("CoordinateBoundingBox[{{1, 2}, {3, 4}, {0, 5}}, {1, 2}]")
        .unwrap(),
      "{{-1, 0}, {4, 7}}"
    );
  }
  #[test]
  fn coordinate_bounding_box_pair_pad() {
    assert_eq!(
      interpret(
        "CoordinateBoundingBox[{{1, 2}, {3, 4}, {0, 5}}, {{1, 2}, {3, 4}}]"
      )
      .unwrap(),
      "{{-1, -1}, {5, 9}}"
    );
  }
  #[test]
  fn coordinate_bounding_box_3d() {
    assert_eq!(
      interpret("CoordinateBoundingBox[{{1, 2, 3}, {4, 5, 6}, {0, 1, 9}}]")
        .unwrap(),
      "{{0, 1, 3}, {4, 5, 9}}"
    );
  }
  #[test]
  fn coordinate_bounding_box_single_point() {
    assert_eq!(
      interpret("CoordinateBoundingBox[{{2, 3}}]").unwrap(),
      "{{2, 3}, {2, 3}}"
    );
  }
  // Regression: `coords` need not be a flat list of points — e.g.
  // `Cases[graphics, Polygon[x_] :> x, Infinity]` (as a Wolfram
  // Demonstrations definition notebook builds a texture's vertex list from)
  // gives a list of polygons' vertex lists, one level deeper than a flat
  // point list. Both functions must flatten through that extra nesting
  // rather than misreading each polygon as a single "point" whose
  // coordinates are its vertices.
  #[test]
  fn coordinate_bounding_box_nested_point_lists() {
    assert_eq!(
      interpret(
        "CoordinateBoundingBox[{{{0, 0}, {1, 0}, {1, 1}}, {{2, 2}, {3, 2}, {3, 3}}}]"
      )
      .unwrap(),
      "{{0, 0}, {3, 3}}"
    );
  }
  #[test]
  fn coordinate_bounds_nested_point_lists() {
    assert_eq!(
      interpret(
        "CoordinateBounds[{{{0, 0}, {1, 0}, {1, 1}}, {{2, 2}, {3, 2}, {3, 3}}}]"
      )
      .unwrap(),
      "{{0, 3}, {0, 3}}"
    );
  }
  #[test]
  fn glaisher_symbolic() {
    assert_eq!(interpret("Glaisher").unwrap(), "Glaisher");
  }
  #[test]
  fn glaisher_numeric() {
    assert_eq!(interpret("N[Glaisher]").unwrap(), "1.2824271291006226");
  }
  #[test]
  fn nminvalue_basic() {
    assert_eq!(interpret("NMinValue[x^2 + 3*x + 2, x]").unwrap(), "-0.25");
  }
  #[test]
  fn nmaxvalue_basic() {
    assert_eq!(interpret("NMaxValue[-x^2 + 3*x + 2, x]").unwrap(), "4.25");
  }
  #[test]
  fn find_arg_min_basic() {
    assert_eq!(interpret("FindArgMin[x^2 + 3*x + 2, x]").unwrap(), "{-1.5}");
  }
  #[test]
  fn find_arg_max_basic() {
    assert_eq!(interpret("FindArgMax[-x^2 + 3*x + 2, x]").unwrap(), "{1.5}");
  }

  #[test]
  fn nmaxvalue_linear_on_unit_disk() {
    // Maximize x - 2y on x^2 + y^2 <= 1 → Sqrt[5]
    let result =
      interpret("NMaxValue[{x - 2*y, x^2 + y^2 <= 1}, {x, y}]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 5.0_f64.sqrt()).abs() < 1e-9, "got {val}");
  }

  #[test]
  fn nminvalue_linear_on_unit_disk() {
    let result =
      interpret("NMinValue[{x - 2*y, x^2 + y^2 <= 1}, {x, y}]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val + 5.0_f64.sqrt()).abs() < 1e-9, "got {val}");
  }

  #[test]
  fn nargmax_linear_on_unit_disk() {
    let result =
      interpret("NArgMax[{x - 2*y, x^2 + y^2 <= 1}, {x, y}]").unwrap();
    assert!(result.starts_with('{'), "got {result}");
    let inner = &result[1..result.len() - 1];
    let parts: Vec<f64> =
      inner.split(", ").map(|s| s.parse().unwrap()).collect();
    assert!((parts[0] - 1.0 / 5.0_f64.sqrt()).abs() < 1e-9);
    assert!((parts[1] + 2.0 / 5.0_f64.sqrt()).abs() < 1e-9);
  }

  #[test]
  fn nargmin_linear_on_unit_disk() {
    let result =
      interpret("NArgMin[{x - 2*y, x^2 + y^2 <= 1}, {x, y}]").unwrap();
    let inner = &result[1..result.len() - 1];
    let parts: Vec<f64> =
      inner.split(", ").map(|s| s.parse().unwrap()).collect();
    assert!((parts[0] + 1.0 / 5.0_f64.sqrt()).abs() < 1e-9);
    assert!((parts[1] - 2.0 / 5.0_f64.sqrt()).abs() < 1e-9);
  }

  #[test]
  fn findargmax_linear_on_unit_disk() {
    let result =
      interpret("FindArgMax[{x - 2*y, x^2 + y^2 <= 1}, {x, y}]").unwrap();
    let inner = &result[1..result.len() - 1];
    let parts: Vec<f64> =
      inner.split(", ").map(|s| s.parse().unwrap()).collect();
    assert!((parts[0] - 1.0 / 5.0_f64.sqrt()).abs() < 1e-9);
    assert!((parts[1] + 2.0 / 5.0_f64.sqrt()).abs() < 1e-9);
  }

  #[test]
  fn findargmin_linear_on_unit_disk() {
    // Audit case: FindArgMin[{-x + 2y, x^2+y^2<=1}, {x, y}] → (0.447, -0.894)
    let result =
      interpret("FindArgMin[{-x + 2*y, x^2 + y^2 <= 1}, {x, y}]").unwrap();
    let inner = &result[1..result.len() - 1];
    let parts: Vec<f64> =
      inner.split(", ").map(|s| s.parse().unwrap()).collect();
    assert!((parts[0] - 1.0 / 5.0_f64.sqrt()).abs() < 1e-9);
    assert!((parts[1] + 2.0 / 5.0_f64.sqrt()).abs() < 1e-9);
  }

  // Symbolic constrained Minimize/Maximize: linear objective on a quadratic
  // disk constraint has a closed-form solution from Lagrange multipliers.
  #[test]
  fn minimize_linear_on_unit_disk_symbolic() {
    assert_eq!(
      interpret("Minimize[{x - 2*y, x^2 + y^2 <= 1}, {x, y}]").unwrap(),
      "{-Sqrt[5], {x -> -(1/Sqrt[5]), y -> 2/Sqrt[5]}}"
    );
  }

  #[test]
  fn maximize_linear_on_unit_disk_symbolic() {
    assert_eq!(
      interpret("Maximize[{x - 2*y, x^2 + y^2 <= 1}, {x, y}]").unwrap(),
      "{Sqrt[5], {x -> 1/Sqrt[5], y -> -2/Sqrt[5]}}"
    );
  }

  // When a^2 + b^2 is a perfect square, Sqrt simplifies and the result is
  // rational rather than involving Sqrt.
  #[test]
  fn minimize_linear_on_unit_disk_rational() {
    assert_eq!(
      interpret("Minimize[{3*x + 4*y, x^2 + y^2 <= 1}, {x, y}]").unwrap(),
      "{-5, {x -> -3/5, y -> -4/5}}"
    );
  }

  #[test]
  fn maximize_linear_on_unit_disk_rational() {
    assert_eq!(
      interpret("Maximize[{3*x + 4*y, x^2 + y^2 <= 1}, {x, y}]").unwrap(),
      "{5, {x -> 3/5, y -> 4/5}}"
    );
  }

  // Larger radius: constraint x^2+y^2 <= 4 gives R = 2 and value 2*Sqrt[5].
  #[test]
  fn minimize_linear_on_radius_two_disk() {
    assert_eq!(
      interpret("Minimize[{x - 2*y, x^2 + y^2 <= 4}, {x, y}]").unwrap(),
      "{-2*Sqrt[5], {x -> -2/Sqrt[5], y -> 4/Sqrt[5]}}"
    );
  }

  #[test]
  fn string_replace_list_basic() {
    assert_eq!(
      interpret("StringReplaceList[\"abcabc\", \"a\" -> \"X\"]").unwrap(),
      "{Xbcabc, abcXbc}"
    );
  }
  #[test]
  fn string_replace_list_overlap() {
    assert_eq!(
      interpret("StringReplaceList[\"aaa\", \"aa\" -> \"X\"]").unwrap(),
      "{Xa, aX}"
    );
  }
  // A pattern rule contributes one result per span it can match, enumerated the
  // way `Overlaps -> All` reports them: every length at every start position,
  // longest first for a greedy pattern.
  #[test]
  fn string_replace_list_pattern_rule() {
    assert_eq!(
      interpret("StringReplaceList[\"abcd\", __ -> \"X\"]").unwrap(),
      "{X, Xd, Xcd, Xbcd, aX, aXd, aXcd, abX, abXd, abcX}"
    );
    assert_eq!(
      interpret("StringReplaceList[\"abc\", Shortest[__] -> \"X\"]").unwrap(),
      "{Xbc, Xc, X, aXc, aX, abX}"
    );
    // `___` also matches the empty string at every boundary, so it inserts the
    // replacement as well as replacing every substring.
    assert_eq!(
      interpret("StringReplaceList[\"ab\", ___ -> \"X\"]").unwrap(),
      "{X, Xb, Xab, aX, aXb, abX}"
    );
    assert_eq!(
      interpret(
        "StringReplaceList[\"abcabc\", \"a\" ~~ ___ ~~ \"c\" -> \"X\"]"
      )
      .unwrap(),
      "{X, Xabc, abcX}"
    );
    assert_eq!(
      interpret("StringReplaceList[\"a1b2\", DigitCharacter -> \"#\"]")
        .unwrap(),
      "{a#b2, a1b#}"
    );
    // Captures flow into the right-hand side of a delayed rule.
    assert_eq!(
      interpret("StringReplaceList[\"abcd\", x_ ~~ y_ :> x <> \"-\" <> y]")
        .unwrap(),
      "{a-bcd, ab-cd, abc-d}"
    );
  }
  // A list of rules is tried in written order within each start position.
  #[test]
  fn string_replace_list_rule_list() {
    assert_eq!(
      interpret(
        "StringReplaceList[\"abcabc\", {\"a\" -> \"1\", \"c\" -> \"2\"}]"
      )
      .unwrap(),
      "{1bcabc, ab2abc, abc1bc, abcab2}"
    );
    assert_eq!(
      interpret(
        "StringReplaceList[\"abc\", {\"ab\" -> \"X\", \"a\" -> \"Y\"}]"
      )
      .unwrap(),
      "{Xc, Ybc}"
    );
    assert_eq!(
      interpret(
        "StringReplaceList[\"abc\", {\"a\" -> \"Y\", \"ab\" -> \"X\"}]"
      )
      .unwrap(),
      "{Ybc, Xc}"
    );
    // An empty rule list leaves the subject alone.
    assert_eq!(interpret("StringReplaceList[\"ab\", {}]").unwrap(), "ab");
  }
  // The third argument caps the number of results; Infinity means unlimited.
  #[test]
  fn string_replace_list_count_limit() {
    assert_eq!(
      interpret("StringReplaceList[\"abcd\", __ -> \"X\", 3]").unwrap(),
      "{X, Xd, Xcd}"
    );
    assert_eq!(
      interpret("StringReplaceList[\"abc\", \"a\" -> \"X\", 0]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("StringReplaceList[\"abc\", \"a\" -> \"X\", Infinity]")
        .unwrap(),
      "{Xbc}"
    );
    // The limit applies per string when the subject is a list.
    assert_eq!(
      interpret("StringReplaceList[{\"abc\", \"ab\"}, __ -> \"X\", 2]")
        .unwrap(),
      "{{X, Xc}, {X, Xb}}"
    );
  }
  // IgnoreCase -> True makes the rule patterns match case-insensitively.
  #[test]
  fn string_replace_list_ignore_case() {
    assert_eq!(
      interpret(
        "StringReplaceList[\"AbAb\", \"a\" -> \"X\", IgnoreCase -> True]"
      )
      .unwrap(),
      "{XbAb, AbXb}"
    );
  }
  // A non-string replacement keeps the result as a StringExpression, with the
  // empty flanks dropped.
  #[test]
  fn string_replace_list_non_string_replacement() {
    assert_eq!(
      interpret("StringReplaceList[\"abc\", \"b\" -> 5]").unwrap(),
      "{StringExpression[a, 5, c]}"
    );
    assert_eq!(
      interpret("StringReplaceList[\"abc\", \"a\" -> 5]").unwrap(),
      "{StringExpression[5, bc]}"
    );
    assert_eq!(
      interpret("StringReplaceList[\"abc\", \"c\" -> 5]").unwrap(),
      "{StringExpression[ab, 5]}"
    );
    assert_eq!(
      interpret("StringReplaceList[\"abc\", \"b\" :> StringLength[\"b\"]]")
        .unwrap(),
      "{StringExpression[a, 1, c]}"
    );
  }
  // A second argument that is not a replacement rule is refused, naming the
  // last offending element; a bad count is refused with innf.
  #[test]
  fn string_replace_list_invalid_arguments() {
    let r =
      interpret_with_stdout("StringReplaceList[\"abc\", {1, 2}]").unwrap();
    assert_eq!(r.result, "StringReplaceList[abc, {1, 2}]");
    assert!(
      r.warnings.iter().any(|w| w
        == "StringReplaceList::srep: 2 is not a valid string replacement rule."),
      "expected srep message, got {:?}",
      r.warnings
    );
    let r = interpret_with_stdout(
      "StringReplaceList[\"abc\", {\"b\", \"z\", \"a\" -> \"X\"}]",
    )
    .unwrap();
    assert!(
      r.warnings.iter().any(|w| w
        == "StringReplaceList::srep: z is not a valid string replacement rule."),
      "expected srep naming the last offender, got {:?}",
      r.warnings
    );
    let r =
      interpret_with_stdout("StringReplaceList[\"abc\", \"a\" -> \"X\", -1]")
        .unwrap();
    assert_eq!(r.result, "StringReplaceList[abc, a -> X, -1]");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "StringReplaceList::innf: Non-negative integer or Infinity expected \
         at position 3"
      )),
      "expected innf message, got {:?}",
      r.warnings
    );
  }
  #[test]
  fn chessboard_distance_basic() {
    assert_eq!(
      interpret("ChessboardDistance[{1, 2}, {3, 5}]").unwrap(),
      "3"
    );
  }
  #[test]
  fn chessboard_distance_3d() {
    assert_eq!(
      interpret("ChessboardDistance[{1, 2, 3}, {4, 6, 5}]").unwrap(),
      "4"
    );
  }
  #[test]
  fn negative_definite_matrix_q_true() {
    assert_eq!(
      interpret("NegativeDefiniteMatrixQ[{{-2, 0}, {0, -3}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn negative_definite_matrix_q_false() {
    assert_eq!(
      interpret("NegativeDefiniteMatrixQ[{{-1, 0}, {0, 0}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn negative_semidefinite_matrix_q_true() {
    assert_eq!(
      interpret("NegativeSemidefiniteMatrixQ[{{-1, 0}, {0, 0}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn negative_semidefinite_matrix_q_false() {
    assert_eq!(
      interpret("NegativeSemidefiniteMatrixQ[{{1, 0}, {0, -1}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn sequence_count_basic() {
    assert_eq!(
      interpret("SequenceCount[{1, 2, 3, 1, 2, 3, 1}, {1, 2}]").unwrap(),
      "2"
    );
  }
  #[test]
  fn sequence_count_no_match() {
    assert_eq!(interpret("SequenceCount[{1, 2, 3}, {4, 5}]").unwrap(), "0");
  }
  #[test]
  fn sequence_count_default_non_overlapping() {
    assert_eq!(interpret("SequenceCount[{1, 1, 1}, {1, 1}]").unwrap(), "1");
    assert_eq!(
      interpret("SequenceCount[{1, 1, 1}, {1, 1}, Overlaps -> False]").unwrap(),
      "1"
    );
  }
  #[test]
  fn sequence_count_overlaps_true() {
    assert_eq!(
      interpret("SequenceCount[{1, 1, 1}, {1, 1}, Overlaps -> True]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("SequenceCount[{1, 2, 1, 2, 1}, {1, 2}, Overlaps -> True]")
        .unwrap(),
      "2"
    );
  }
  #[test]
  fn sequence_count_overlaps_all() {
    assert_eq!(
      interpret("SequenceCount[{1, 1, 1, 1}, {1, 1}, Overlaps -> All]")
        .unwrap(),
      "3"
    );
  }
  // With a variable-length sequence pattern the three settings differ: the
  // default collapses the whole greedy run into one match, Overlaps -> True
  // counts one match per start position and Overlaps -> All counts every length
  // the pattern can take at each start position.
  #[test]
  fn sequence_count_overlaps_variable_length_pattern() {
    assert_eq!(interpret("SequenceCount[{1, 2, 3, 4}, {__}]").unwrap(), "1");
    assert_eq!(
      interpret("SequenceCount[{1, 2, 3, 4}, {__}, Overlaps -> False]")
        .unwrap(),
      "1"
    );
    assert_eq!(
      interpret("SequenceCount[{1, 2, 3, 4}, {__}, Overlaps -> True]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("SequenceCount[{1, 2, 3, 4}, {__}, Overlaps -> All]").unwrap(),
      "10"
    );
    assert_eq!(
      interpret("SequenceCount[{1, 2, 3, 4}, {_, __}, Overlaps -> All]")
        .unwrap(),
      "6"
    );
  }
  // SequenceCount has no max-count argument (unlike SequenceCases): a bare
  // non-option third argument is rejected with nonopt and stays unevaluated,
  // matching wolframscript.
  #[test]
  fn sequence_count_nonoption_third_arg() {
    let r =
      interpret_with_stdout("SequenceCount[{1, 2, 1, 2, 1, 2}, {1, 2}, 2]")
        .unwrap();
    assert_eq!(r.result, "SequenceCount[{1, 2, 1, 2, 1, 2}, {1, 2}, 2]");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("SequenceCount::nonopt")),
      "expected nonopt message, got {:?}",
      r.warnings
    );
  }
  // Pattern element matching.
  #[test]
  fn sequence_count_blank_sequence_runs() {
    // {__Symbol} counts maximal runs of consecutive symbols.
    assert_eq!(
      interpret(
        "SequenceCount[{1, 2, a, b, 3, c, d, 4, 5, 6, e, f, g, 7}, {__Symbol}]"
      )
      .unwrap(),
      "3"
    );
    assert_eq!(
      interpret("SequenceCount[{a, b, 1, c}, {__Symbol}]").unwrap(),
      "2"
    );
  }
  #[test]
  fn sequence_count_single_blank_pattern() {
    // {_Symbol} matches one symbol at a time.
    assert_eq!(
      interpret("SequenceCount[{1, a, 2, b, 3}, {_Symbol}]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("SequenceCount[{a, b, c}, {_Symbol}]").unwrap(),
      "3"
    );
  }
  #[test]
  fn sequence_count_multi_blank_window() {
    // Two single-element patterns form a fixed window of length 2.
    assert_eq!(
      interpret("SequenceCount[{1, 2, 3}, {_Integer, _Integer}]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("SequenceCount[{1, a, 2, b}, {_, _}]").unwrap(),
      "2"
    );
  }
  #[test]
  fn sequence_count_mixed_literal_pattern() {
    assert_eq!(
      interpret("SequenceCount[{1, a, 1, b, 2}, {1, _}]").unwrap(),
      "2"
    );
  }
  #[test]
  fn sequence_position_basic() {
    assert_eq!(
      interpret("SequencePosition[{1, 2, 3, 1, 2}, {1, 2}]").unwrap(),
      "{{1, 2}, {4, 5}}"
    );
  }
  #[test]
  fn sequence_position_no_match() {
    assert_eq!(
      interpret("SequencePosition[{1, 2, 3}, {4, 5}]").unwrap(),
      "{}"
    );
  }
  #[test]
  fn sequence_position_overlapping() {
    assert_eq!(
      interpret("SequencePosition[{1, 1, 1}, {1, 1}]").unwrap(),
      "{{1, 2}, {2, 3}}"
    );
  }
  #[test]
  fn sequence_position_overlaps_false() {
    // The default is Overlaps -> True; Overlaps -> False skips past matches.
    assert_eq!(
      interpret("SequencePosition[{1, 1, 1}, {1, 1}, Overlaps -> False]")
        .unwrap(),
      "{{1, 2}}"
    );
    assert_eq!(
      interpret("SequencePosition[{1, 2, 1, 2, 1}, {1, 2}, Overlaps -> False]")
        .unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }
  #[test]
  fn sequence_position_overlaps_true_explicit() {
    assert_eq!(
      interpret("SequencePosition[{1, 1, 1}, {1, 1}, Overlaps -> True]")
        .unwrap(),
      "{{1, 2}, {2, 3}}"
    );
  }
  // `Overlaps -> All` reports every span the pattern can match at each start
  // position, longest first; the default reports only the longest one.
  #[test]
  fn sequence_position_overlaps_all() {
    assert_eq!(
      interpret("SequencePosition[{1, 2, 3, 4}, {__}]").unwrap(),
      "{{1, 4}, {2, 4}, {3, 4}, {4, 4}}"
    );
    assert_eq!(
      interpret("SequencePosition[{1, 2, 3, 4}, {__}, Overlaps -> All]")
        .unwrap(),
      "{{1, 4}, {1, 3}, {1, 2}, {1, 1}, {2, 4}, {2, 3}, {2, 2}, {3, 4}, \
       {3, 3}, {4, 4}}"
    );
    // The count limit truncates the reported spans.
    assert_eq!(
      interpret("SequencePosition[{1, 2, 3}, {__}, 2, Overlaps -> All]")
        .unwrap(),
      "{{1, 3}, {1, 2}}"
    );
    // A fixed-length pattern has one length per start, so All matches True.
    assert_eq!(
      interpret("SequencePosition[{1, 1, 1}, {1, 1}, Overlaps -> All]")
        .unwrap(),
      "{{1, 2}, {2, 3}}"
    );
  }
  #[test]
  fn sequence_position_symbolic() {
    assert_eq!(
      interpret("SequencePosition[{a, b, c, a, b, c}, {a, b}]").unwrap(),
      "{{1, 2}, {4, 5}}"
    );
  }
  // SequencePosition matches blank patterns, not just literals.
  #[test]
  fn sequence_position_blank_pattern() {
    assert_eq!(
      interpret("SequencePosition[{a, b, c}, {x_}]").unwrap(),
      "{{1, 1}, {2, 2}, {3, 3}}"
    );
    assert_eq!(
      interpret("SequencePosition[{1, 2, 3, 4, 5}, {_, _, _}]").unwrap(),
      "{{1, 3}, {2, 4}, {3, 5}}"
    );
  }
  // A Condition pattern is honored.
  #[test]
  fn sequence_position_condition() {
    assert_eq!(
      interpret("SequencePosition[Range[6], {x_, y_} /; y == x + 1]").unwrap(),
      "{{1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}}"
    );
  }
  // A sequence (BlankSequence) pattern reports each matching span.
  #[test]
  fn sequence_position_sequence_pattern() {
    assert_eq!(
      interpret("SequencePosition[{a, 1, 2, 3, b}, {__Integer}]").unwrap(),
      "{{2, 4}, {3, 4}, {4, 4}}"
    );
  }
  // A count limit keeps only the first n matches (overlapping by default).
  #[test]
  fn sequence_position_count_limit() {
    assert_eq!(
      interpret("SequencePosition[{1, 2, 3, 4}, {_, _}, 2]").unwrap(),
      "{{1, 2}, {2, 3}}"
    );
    assert_eq!(
      interpret("SequencePosition[{1, 1, 1, 1}, {1, 1}, 1]").unwrap(),
      "{{1, 2}}"
    );
  }
  #[test]
  fn sequence_cases_literal() {
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3, 4, 1, 2}, {1, 2}]").unwrap(),
      "{{1, 2}, {1, 2}}"
    );
  }
  #[test]
  fn sequence_split_single_element_separator() {
    assert_eq!(
      interpret("SequenceSplit[{1, 0, 2, 3, 0, 4}, {0}]").unwrap(),
      "{{1}, {2, 3}, {4}}"
    );
  }
  #[test]
  fn sequence_split_multi_element_separator() {
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 1, 2, 3, 1, 2}, {1, 2}]").unwrap(),
      "{{3}}"
    );
  }
  #[test]
  fn sequence_split_no_match_returns_whole_list() {
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3}, {5}]").unwrap(),
      "{{1, 2, 3}}"
    );
  }
  #[test]
  fn sequence_split_drops_leading_and_trailing_empty() {
    assert_eq!(interpret("SequenceSplit[{0, 1, 0}, {0}]").unwrap(), "{{1}}");
  }
  #[test]
  fn sequence_split_pattern_separator() {
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3, 4}, {x_ /; EvenQ[x]}]").unwrap(),
      "{{1}, {3}}"
    );
  }
  #[test]
  fn sequence_split_conditioned_pair_separator() {
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3, 4, 5, 6}, {a_, b_} /; a + b == 7]")
        .unwrap(),
      "{{1, 2}, {5, 6}}"
    );
  }
  #[test]
  fn sequence_split_empty_list() {
    // No separator match in an empty list yields a single empty segment.
    assert_eq!(interpret("SequenceSplit[{}, {0}]").unwrap(), "{{}}");
  }
  #[test]
  fn sequence_split_all_separators() {
    assert_eq!(interpret("SequenceSplit[{1, 1, 1}, {1}]").unwrap(), "{}");
  }
  #[test]
  fn sequence_split_strings() {
    assert_eq!(
      interpret("SequenceSplit[{\"a\", \"x\", \"b\", \"x\", \"c\"}, {\"x\"}]")
        .unwrap(),
      "{{a}, {b}, {c}}"
    );
  }
  // `patt -> rhs` / `patt :> rhs` keeps rhs where the separator was, with the
  // separator's pattern variables bound.
  #[test]
  fn sequence_split_rule_keeps_the_replacement() {
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3, 4, 5}, {3} -> {\"X\"}]").unwrap(),
      "{{1, 2}, {X}, {4, 5}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{x, x, a, b, y, a, c, z}, {a, e_} :> {e}]")
        .unwrap(),
      "{{x, x}, {b}, {y}, {c}, {z}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3, 4, 5, 6}, {x_?EvenQ} :> {x*10}]")
        .unwrap(),
      "{{1}, {20}, {3}, {40}, {5}, {60}}"
    );
    // The replacement is inserted verbatim — an empty list survives where an
    // empty *sublist* would be dropped, and Nothing vanishes.
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3}, {2} -> 99]").unwrap(),
      "{{1}, 99, {3}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3}, {2} -> {}]").unwrap(),
      "{{1}, {}, {3}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{a, b, c}, {b} -> Nothing]").unwrap(),
      "{{a}, {c}}"
    );
  }
  #[test]
  fn sequence_split_list_of_rules() {
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 1, 2, 3}, {{1, 2} -> {a}, {3} -> {b}}]")
        .unwrap(),
      "{{a}, {a}, {b}}"
    );
    // The earlier rule wins even when a later one would match more.
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 1, 2}, {{1, 2} -> {a}, {1} -> {b}}]")
        .unwrap(),
      "{{a}, {a}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 1, 2}, {{1} -> {b}, {1, 2} -> {a}}]")
        .unwrap(),
      "{{b}, {2}, {b}, {2}}"
    );
  }
  // The third argument caps the number of sublists; the last one holds the
  // unsplit remainder. An empty *leading* sublist is skipped without counting
  // toward the cap, while later empty ones count and are then dropped.
  #[test]
  fn sequence_split_max_sublists() {
    assert_eq!(
      interpret("SequenceSplit[{x, x, a, b, y, a, c, z}, {a, _}, 2]").unwrap(),
      "{{x, x}, {y, a, c, z}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3, 4, 5}, {_?EvenQ}, 2]").unwrap(),
      "{{1}, {3, 4, 5}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3, 4, 5}, {_?EvenQ} :> {q}, 2]").unwrap(),
      "{{1}, {q}, {3, 4, 5}}"
    );
    // n = 1 never splits, whatever the separator matches.
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3, 4, 5}, {_?EvenQ}, 1]").unwrap(),
      "{{1, 2, 3, 4, 5}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{1, 1, 1}, {1}, 1]").unwrap(),
      "{{1, 1, 1}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{1, 1, 1}, {1}, 2]").unwrap(),
      "{{1}}"
    );
    assert_eq!(interpret("SequenceSplit[{1, 1, 1}, {1}, 3]").unwrap(), "{}");
    assert_eq!(
      interpret("SequenceSplit[{0, 1, 1, 0}, {1}, 2]").unwrap(),
      "{{0}, {1, 0}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{0, 1, 1, 0}, {1}, 3]").unwrap(),
      "{{0}, {0}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{1, 0, 1, 0, 1}, {1}, 2]").unwrap(),
      "{{0}, {0, 1}}"
    );
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3, 4, 5}, {_}, 3]").unwrap(),
      "{{4, 5}}"
    );
    // Infinity is the same as leaving the cap out.
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3}, {2}, Infinity]").unwrap(),
      "{{1}, {3}}"
    );
  }
  #[test]
  fn sequence_split_rejects_a_non_positive_cap() {
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3}, {2}, 0]").unwrap(),
      "SequenceSplit[{1, 2, 3}, {2}, 0]"
    );
    assert_eq!(
      interpret("SequenceSplit[{1, 2, 3}, {2}, x]").unwrap(),
      "SequenceSplit[{1, 2, 3}, {2}, x]"
    );
  }
  #[test]
  fn sequence_cases_pattern() {
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3, 4, 1, 2}, {_, _}]").unwrap(),
      "{{1, 2}, {3, 4}, {1, 2}}"
    );
  }
  #[test]
  fn sequence_cases_blank_sequence() {
    assert_eq!(
      interpret("SequenceCases[{a, 1, 2, b, 3}, {__Integer}]").unwrap(),
      "{{1, 2}, {3}}"
    );
  }
  #[test]
  fn sequence_cases_blank_sequence_all() {
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3}, {__Integer}]").unwrap(),
      "{{1, 2, 3}}"
    );
  }
  #[test]
  fn sequence_cases_blank_sequence_none() {
    assert_eq!(
      interpret("SequenceCases[{a, b, c}, {__Integer}]").unwrap(),
      "{}"
    );
  }
  #[test]
  fn sequence_cases_repeated_pattern() {
    assert_eq!(
      interpret("SequenceCases[{a, 1, 2, 3, b, 4, 5}, {Repeated[_Integer]}]")
        .unwrap(),
      "{{1, 2, 3}, {4, 5}}"
    );
  }
  #[test]
  fn sequence_cases_condition() {
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3, 4, 5}, {x_, y_} /; x + y > 6]")
        .unwrap(),
      "{{3, 4}}"
    );
  }
  #[test]
  fn sequence_cases_condition_equality() {
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3, 4, 5}, {x_, y_} /; x + y == 5]")
        .unwrap(),
      "{{2, 3}}"
    );
  }
  #[test]
  fn sequence_cases_rule_delayed() {
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3, 1, 2}, {x_, y_} :> x + y]").unwrap(),
      "{3, 4}"
    );
  }

  #[test]
  fn sequence_cases_named_binding_with_repeated_null() {
    // Regression: previously returned `{}` because the `l : {...}` Pattern
    // wrapper wasn't unwrapped when computing match lengths.
    assert_eq!(
      interpret("SequenceCases[{1/2, 1/3, 1/16}, l : {_, 1 ...} :> Length[l]]")
        .unwrap(),
      "{1, 1, 1}"
    );
  }
  #[test]
  fn sequence_cases_three_element_condition() {
    assert_eq!(
      interpret("SequenceCases[Range[10], {x_, y_, z_} /; x + y == z]")
        .unwrap(),
      "{{1, 2, 3}}"
    );
  }
  // Overlaps -> True reports overlapping subsequence matches.
  #[test]
  fn sequence_cases_overlaps_condition() {
    assert_eq!(
      interpret(
        "SequenceCases[Range[6], {x_, y_} /; y == x + 1, Overlaps -> True]"
      )
      .unwrap(),
      "{{1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}}"
    );
  }
  #[test]
  fn sequence_cases_overlaps_fixed_length() {
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3, 4, 5}, {_, _, _}, Overlaps -> True]")
        .unwrap(),
      "{{1, 2, 3}, {2, 3, 4}, {3, 4, 5}}"
    );
  }
  #[test]
  fn sequence_cases_overlaps_literal() {
    assert_eq!(
      interpret("SequenceCases[{1, 2, 1, 2, 1}, {1, 2}, Overlaps -> True]")
        .unwrap(),
      "{{1, 2}, {1, 2}}"
    );
  }
  // `Overlaps -> All` reports every subsequence the pattern can match at each
  // start position, longest first; Overlaps -> True reports only the longest.
  #[test]
  fn sequence_cases_overlaps_all() {
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3, 4}, {__}]").unwrap(),
      "{{1, 2, 3, 4}}"
    );
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3, 4}, {__}, Overlaps -> True]").unwrap(),
      "{{1, 2, 3, 4}, {2, 3, 4}, {3, 4}, {4}}"
    );
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3}, {__}, Overlaps -> All]").unwrap(),
      "{{1, 2, 3}, {1, 2}, {1}, {2, 3}, {2}, {3}}"
    );
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3, 4}, {_, __}, Overlaps -> All]")
        .unwrap(),
      "{{1, 2, 3, 4}, {1, 2, 3}, {1, 2}, {2, 3, 4}, {2, 3}, {3, 4}}"
    );
    // A rule is applied to every reported subsequence.
    assert_eq!(
      interpret(
        "SequenceCases[{1, 2, 3}, {a__} :> Total[{a}], Overlaps -> All]"
      )
      .unwrap(),
      "{6, 3, 1, 5, 2, 3}"
    );
    // The count limit truncates the reported matches.
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3}, {__}, 3, Overlaps -> All]").unwrap(),
      "{{1, 2, 3}, {1, 2}, {1}}"
    );
  }
  // A count limit keeps only the first n matches.
  #[test]
  fn sequence_cases_count_limit() {
    assert_eq!(
      interpret("SequenceCases[{1, 2, 3, 4}, {a_, b_}, 2]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }
  // The count limit and Overlaps combine.
  #[test]
  fn sequence_cases_count_with_overlaps() {
    assert_eq!(
      interpret(
        "SequenceCases[{1, 2, 3, 4, 5, 6}, {_, _}, 2, Overlaps -> True]"
      )
      .unwrap(),
      "{{1, 2}, {2, 3}}"
    );
  }
  #[test]
  fn chebyshev_distance_basic() {
    assert_eq!(interpret("ChebyshevDistance[{1, 2}, {3, 5}]").unwrap(), "3");
  }
  #[test]
  fn hermitian_matrix_q_real_symmetric() {
    assert_eq!(
      interpret("HermitianMatrixQ[{{1, 0}, {0, 2}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn hermitian_matrix_q_false() {
    assert_eq!(
      interpret("HermitianMatrixQ[{{1, 2}, {3, 4}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn normal_matrix_q_diagonal() {
    assert_eq!(
      interpret("NormalMatrixQ[{{1, 0}, {0, 2}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn normal_matrix_q_false() {
    assert_eq!(
      interpret("NormalMatrixQ[{{1, 1}, {0, 1}}]").unwrap(),
      "False"
    );
  }
  // Matrix predicates return False (not unevaluated) for non-square or
  // non-matrix arguments, matching wolframscript.
  #[test]
  fn normal_matrix_q_non_matrix() {
    assert_eq!(interpret("NormalMatrixQ[5]").unwrap(), "False");
    assert_eq!(interpret("NormalMatrixQ[{1, 2, 3}]").unwrap(), "False");
    assert_eq!(
      interpret("NormalMatrixQ[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn hermitian_matrix_q_non_matrix() {
    assert_eq!(interpret("HermitianMatrixQ[5]").unwrap(), "False");
    assert_eq!(
      interpret("HermitianMatrixQ[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn antihermitian_matrix_q_non_matrix() {
    assert_eq!(interpret("AntihermitianMatrixQ[{1, 2}]").unwrap(), "False");
    assert_eq!(
      interpret("AntihermitianMatrixQ[{{0, 1}, {-1, 0}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn parallel_sum_basic() {
    assert_eq!(interpret("ParallelSum[i^2, {i, 1, 5}]").unwrap(), "55");
  }
  #[test]
  fn parallel_product_basic() {
    assert_eq!(interpret("ParallelProduct[i, {i, 1, 5}]").unwrap(), "120");
  }
  // Parallelize[expr] returns the same result as the sequential evaluation.
  #[test]
  fn parallelize_table() {
    assert_eq!(
      interpret("Parallelize[Table[i^2, {i, 5}]]").unwrap(),
      "{1, 4, 9, 16, 25}"
    );
  }
  #[test]
  fn parallelize_select() {
    assert_eq!(
      interpret("Parallelize[Select[Range[10], PrimeQ]]").unwrap(),
      "{2, 3, 5, 7}"
    );
  }
  #[test]
  fn wait_all_returns_value() {
    assert_eq!(interpret("WaitAll[{1 + 1, 2 * 3}]").unwrap(), "{2, 6}");
    assert_eq!(interpret("WaitAll[Do[x = i, {i, 1, 3}]]; x").unwrap(), "3");
  }
  #[test]
  fn parallelize_scalar() {
    assert_eq!(interpret("Parallelize[1 + 1]").unwrap(), "2");
  }
  #[test]
  fn mangoldt_lambda_prime() {
    assert_eq!(interpret("MangoldtLambda[7]").unwrap(), "Log[7]");
  }
  #[test]
  fn mangoldt_lambda_prime_power() {
    assert_eq!(interpret("MangoldtLambda[8]").unwrap(), "Log[2]");
  }
  #[test]
  fn mangoldt_lambda_composite() {
    assert_eq!(interpret("MangoldtLambda[6]").unwrap(), "0");
  }
  #[test]
  fn mangoldt_lambda_one() {
    assert_eq!(interpret("MangoldtLambda[1]").unwrap(), "0");
  }
  #[test]
  fn mangoldt_lambda_threads_over_list() {
    // MangoldtLambda is Listable, so it threads over a list argument.
    assert_eq!(
      interpret("MangoldtLambda[{2, 3, 4, 5, 6}]").unwrap(),
      "{Log[2], Log[3], Log[2], Log[5], 0}"
    );
  }
  #[test]
  fn liouville_lambda_basic() {
    assert_eq!(interpret("LiouvilleLambda[6]").unwrap(), "1");
  }
  #[test]
  fn liouville_lambda_prime() {
    assert_eq!(interpret("LiouvilleLambda[7]").unwrap(), "-1");
  }
  #[test]
  fn liouville_lambda_prime_power() {
    assert_eq!(interpret("LiouvilleLambda[8]").unwrap(), "-1");
  }
  // LiouvilleLambda is Listable.
  #[test]
  fn liouville_lambda_threads_over_list() {
    assert_eq!(
      interpret("LiouvilleLambda[{1, 2, 3, 4}]").unwrap(),
      "{1, -1, -1, 1}"
    );
  }
  #[test]
  fn bray_curtis_distance() {
    assert_eq!(
      interpret("BrayCurtisDistance[{1, 2, 3}, {4, 5, 6}]").unwrap(),
      "3/7"
    );
  }
  #[test]
  fn canberra_distance() {
    assert_eq!(
      interpret("CanberraDistance[{1, 2, 3}, {4, 5, 6}]").unwrap(),
      "143/105"
    );
  }
  #[test]
  fn cosine_distance_orthogonal() {
    assert_eq!(interpret("CosineDistance[{1, 0}, {0, 1}]").unwrap(), "1");
  }

  #[test]
  fn cosine_distance_zero_vector_real() {
    // When one vector is all-zero we bypass 0/0 and return 0. (matches wolframscript)
    assert_eq!(
      interpret("CosineDistance[{0.0, 0.0}, {x, y}]").unwrap(),
      "0."
    );
  }

  #[test]
  fn cosine_distance_zero_vector_integer() {
    // Integer-only zero vector returns exact 0 (matches wolframscript).
    assert_eq!(interpret("CosineDistance[{0, 0}, {1, 2}]").unwrap(), "0");
  }

  #[test]
  fn cosine_distance_symbolic_uses_conjugate() {
    // Regression: CosineDistance uses the Hermitian inner product, so the
    // second vector must be conjugated. Before this fix woxi returned
    // `1 - x/Sqrt[...]` instead of `1 - Conjugate[x]/Sqrt[...]`.
    assert_eq!(
      interpret("CosineDistance[{1, 0}, {x, y}]").unwrap(),
      "1 - Conjugate[x]/Sqrt[Abs[x]^2 + Abs[y]^2]"
    );
  }
  #[test]
  fn cosine_distance_scalar_complex() {
    // CosineDistance for numeric scalars uses (u/|u|)·(Conj(v)/|v|) so that
    // common integer factors cancel — matches wolframscript's canonical form
    // (regression for mathics distance/numeric.py:180).
    assert_eq!(
      interpret("CosineDistance[1 + 2 I, 5]").unwrap(),
      "1 - (1 + 2*I)/Sqrt[5]"
    );
  }
  #[test]
  fn cosine_distance_scalar_zero() {
    assert_eq!(interpret("CosineDistance[0, 5]").unwrap(), "0");
  }
  #[test]
  fn cosine_distance_scalar_symbolic_unevaluated() {
    // Pure-symbolic scalar pairs stay unevaluated, matching wolframscript.
    assert_eq!(
      interpret("CosineDistance[a, b]").unwrap(),
      "CosineDistance[a, b]"
    );
  }
  #[test]
  fn nearest_vector_euclidean() {
    assert_eq!(
      interpret("Nearest[{{0, 1}, {1, 2}, {2, 3}}, {1.1, 2}]").unwrap(),
      "{{1, 2}}"
    );
  }
  #[test]
  fn nearest_function_head_and_pattern() {
    assert_eq!(
      interpret("Head[Nearest[{{0, 1}, {1, 2}}]]").unwrap(),
      "NearestFunction"
    );
    assert_eq!(
      interpret("MatchQ[Nearest[{1, 5, 9}], _NearestFunction]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("g[f_NearestFunction, x_] := f[x]; g[Nearest[{1, 5, 9}], 6]")
        .unwrap(),
      "{5}"
    );
  }
  #[test]
  fn nearest_function_applied_to_symbolic_point_stays_applied() {
    // The target is the first part of the applied function, not the data.
    assert_eq!(
      interpret("Nearest[{{0, 1}, {1, 2}}][{a, b}][[1]]").unwrap(),
      "{a, b}"
    );
  }
  #[test]
  fn nearest_rule_returns_labels() {
    // Rule form: distances measured on the points list, result is drawn from
    // the corresponding labels (regression for mathics distance/clusters.py:405).
    assert_eq!(
      interpret("Nearest[{{0, 1}, {1, 2}, {2, 3}} -> {a, b, c}, {1.1, 2}]")
        .unwrap(),
      "{b}"
    );
  }

  // Nearest[points -> "Index", target] returns the 1-based positions
  // of the nearest points instead of the points themselves.
  #[test]
  fn nearest_index_view() {
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 10} -> \"Index\", 4]").unwrap(),
      "{3}"
    );
  }

  // Nearest[points -> "Distance", target] returns the distance(s) to
  // the nearest point(s).
  #[test]
  fn nearest_distance_view() {
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 10} -> \"Distance\", 4]").unwrap(),
      "{1.}"
    );
  }

  // Nearest[points -> "Element", target] is equivalent to the
  // points-only form (returns the points themselves).
  #[test]
  fn nearest_element_view() {
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 10} -> \"Element\", 4]").unwrap(),
      "{3}"
    );
  }

  // Index view honors the `n` argument and ties.
  #[test]
  fn nearest_index_with_count() {
    assert_eq!(
      interpret("Nearest[{1, 2, 3, 10} -> \"Index\", 4, 2]").unwrap(),
      "{3, 2}"
    );
  }

  // A list of property names returns each neighbor as a list of properties.
  #[test]
  fn nearest_multi_property() {
    assert_eq!(
      interpret("Nearest[{10, 20, 30} -> {\"Element\", \"Index\"}, 22]")
        .unwrap(),
      "{{20, 2}}"
    );
    // Order of the properties is preserved.
    assert_eq!(
      interpret("Nearest[{10, 20, 30} -> {\"Index\", \"Element\"}, 22]")
        .unwrap(),
      "{{2, 20}}"
    );
    // Distance is included as a Real.
    assert_eq!(
      interpret(
        "Nearest[{10, 20, 30} -> {\"Element\", \"Index\", \"Distance\"}, 22]"
      )
      .unwrap(),
      "{{20, 2, 2.}}"
    );
    // With a count, one property list per neighbor, ordered by distance.
    assert_eq!(
      interpret("Nearest[{10, 20, 30, 21} -> {\"Element\", \"Index\"}, 22, 2]")
        .unwrap(),
      "{{21, 4}, {20, 2}}"
    );
  }

  // Nearest[points -> Automatic, target] labels each point by its 1-based
  // position, so the result is the indices of the nearest points.
  #[test]
  fn nearest_automatic_returns_indices() {
    assert_eq!(
      interpret("Nearest[{1, 5, 10, 15} -> Automatic, 7]").unwrap(),
      "{2}"
    );
    assert_eq!(
      interpret("Nearest[{1, 5, 10, 15} -> Automatic, 7, 2]").unwrap(),
      "{2, 3}"
    );
    assert_eq!(
      interpret("Nearest[{1, 5, 10, 15} -> Automatic, 7, All]").unwrap(),
      "{2, 3, 1, 4}"
    );
  }
  // Strings are compared via EditDistance (Wolfram's default string metric).
  #[test]
  fn nearest_strings_edit_distance() {
    assert_eq!(
      interpret(r#"Nearest[{"aaaa", "abaa", "bbbb", "aaaba"}, "aaba", 3]"#)
        .unwrap(),
      "{aaaa, aaaba, abaa}"
    );
    assert_eq!(
      interpret(r#"Nearest[{"cat", "car", "dog"}, "cot"]"#).unwrap(),
      "{cat}"
    );
    assert_eq!(
      interpret(r#"Nearest[{"cat", "car", "dog", "cab"}, "cat", 2]"#).unwrap(),
      "{cat, car}"
    );
    // The labeled form draws the result from the labels.
    assert_eq!(
      interpret(r#"Nearest[{"cat", "car", "dog"} -> {1, 2, 3}, "cot"]"#)
        .unwrap(),
      "{1}"
    );
  }
  #[test]
  fn key_sort_by_basic() {
    assert_eq!(
      interpret(
        "KeySortBy[<|\"ba\" -> 2, \"a\" -> 1, \"ccc\" -> 3|>, StringLength]"
      )
      .unwrap(),
      "<|a -> 1, ba -> 2, ccc -> 3|>"
    );
  }
  // Regression: KeySortBy must apply pure functions (not just named symbols).
  #[test]
  fn key_sort_by_pure_function() {
    assert_eq!(
      interpret("KeySortBy[<|3 -> a, 1 -> b, 2 -> c|>, -# &]").unwrap(),
      "<|3 -> a, 2 -> c, 1 -> b|>"
    );
    assert_eq!(
      interpret("KeySortBy[<|1 -> a, 2 -> b, 3 -> c|>, Function[k, -k]]")
        .unwrap(),
      "<|3 -> c, 2 -> b, 1 -> a|>"
    );
  }
  // A named function that reorders the keys by magnitude.
  #[test]
  fn key_sort_by_abs() {
    assert_eq!(
      interpret("KeySortBy[<|-3 -> a, 1 -> b, -2 -> c|>, Abs]").unwrap(),
      "<|1 -> b, -2 -> c, -3 -> a|>"
    );
  }
  // A list of functions sorts the keys lexicographically by each criterion.
  #[test]
  fn key_sort_by_multiple_criteria() {
    assert_eq!(
      interpret("KeySortBy[<|1 -> a, 2 -> b, 3 -> c|>, {Mod[#, 2] &, # &}]")
        .unwrap(),
      "<|2 -> b, 1 -> a, 3 -> c|>"
    );
  }
  // Keys are compared numerically, not as strings (10 sorts after 2).
  #[test]
  fn key_sort_by_numeric_order() {
    assert_eq!(
      interpret("KeySortBy[<|10 -> a, 2 -> b, 1 -> c|>, # &]").unwrap(),
      "<|1 -> c, 2 -> b, 10 -> a|>"
    );
  }
  // Equal sort keys are broken by the canonical order of the key itself
  // (like SortBy), not by the association's original order.
  #[test]
  fn key_sort_by_tie_breaks_on_key() {
    assert_eq!(
      interpret("KeySortBy[<|3 -> a, 1 -> b, 2 -> c|>, Mod[#, 2] &]").unwrap(),
      "<|2 -> c, 1 -> b, 3 -> a|>"
    );
  }
  // Operator form: KeySortBy[f][assoc] == KeySortBy[assoc, f].
  #[test]
  fn key_sort_by_operator_form() {
    assert_eq!(
      interpret("KeySortBy[Abs][<|-3 -> a, 1 -> b, -2 -> c|>]").unwrap(),
      "<|1 -> b, -2 -> c, -3 -> a|>"
    );
    assert_eq!(
      interpret(
        "KeySortBy[StringLength][<|\"bb\" -> 1, \"a\" -> 2, \"ccc\" -> 3|>]"
      )
      .unwrap(),
      "<|a -> 2, bb -> 1, ccc -> 3|>"
    );
  }
  // The bare operator echoes, and it threads under Map.
  #[test]
  fn key_sort_by_operator_bare_and_mapped() {
    assert_eq!(interpret("KeySortBy[Abs]").unwrap(), "KeySortBy[Abs]");
    assert_eq!(
      interpret(
        "Map[KeySortBy[Abs], {<|2 -> a, -1 -> b|>, <|-3 -> x, 1 -> y|>}]"
      )
      .unwrap(),
      "{<|-1 -> b, 2 -> a|>, <|1 -> y, -3 -> x|>}"
    );
  }
  #[test]
  fn max_filter_basic() {
    assert_eq!(
      interpret("MaxFilter[{1, 5, 2, 8, 3}, 1]").unwrap(),
      "{5, 5, 8, 8, 8}"
    );
  }
  #[test]
  fn min_filter_basic() {
    assert_eq!(
      interpret("MinFilter[{1, 5, 2, 8, 3}, 1]").unwrap(),
      "{1, 1, 2, 2, 3}"
    );
  }
  #[test]
  fn median_filter_basic() {
    // MedianFilter[list, r] replaces each element with the median of
    // its range-r neighborhood; boundary windows are clipped.
    assert_eq!(
      interpret("MedianFilter[{1, 2, 3, 2, 1}, 1]").unwrap(),
      "{3/2, 2, 2, 2, 3/2}"
    );
  }
  #[test]
  fn median_filter_radius_two() {
    // Window of 5 (clipped at the boundaries).
    assert_eq!(
      interpret("MedianFilter[{1, 2, 3, 4, 5}, 2]").unwrap(),
      "{2, 5/2, 3, 7/2, 4}"
    );
  }
  #[test]
  fn median_filter_2d_uses_square_neighborhood() {
    // 2D MedianFilter uses a (2r+1)×(2r+1) window per cell, clipped at
    // the boundaries — not a per-row 1D window.
    assert_eq!(
      interpret("MedianFilter[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, 1]").unwrap(),
      "{{3, 7/2, 4}, {9/2, 5, 11/2}, {6, 13/2, 7}}"
    );
  }
  #[test]
  fn median_filter_2d_unsorted_input() {
    assert_eq!(
      interpret("MedianFilter[{{1, 5, 2}, {8, 3, 9}, {4, 7, 6}}, 1]").unwrap(),
      "{{4, 4, 4}, {9/2, 5, 11/2}, {11/2, 13/2, 13/2}}"
    );
  }
  // A non-array, non-image first argument leaves the call unevaluated and
  // emits MedianFilter::arg1. wolframscript writes this message to stdout, so
  // it is mirrored into the captured stdout stream (leading blank line, then
  // the message) for byte-for-byte parity, not just stderr.
  #[test]
  fn median_filter_arg1_message_to_stdout() {
    let out = interpret_with_stdout("MedianFilter[img, n]").unwrap();
    assert_eq!(out.result, "MedianFilter[img, n]");
    assert_eq!(
      out.stdout,
      "\nMedianFilter::arg1: The first argument img should be a rectangular array, image or video.\n"
    );
  }
  #[test]
  fn laplacian_filter_image() {
    // A constant image has no second derivative; a single bright pixel
    // gives a negative center and positive neighbors summing to ~0.
    assert_eq!(
      interpret("ImageData[LaplacianFilter[Image[Table[0.5, {5}, {5}]], 1]]")
        .unwrap(),
      interpret("Table[0., {5}, {5}]").unwrap()
    );
    assert_eq!(
      interpret(
        "d = ImageData[LaplacianFilter[Image[ReplacePart[Table[0., {5}, {5}], {3, 3} -> 1.]], 1]]; {d[[3, 3]] < 0, d[[3, 2]] > 0, d[[2, 3]] > 0, Chop[Total[Flatten[d]], 10^-6]}"
      )
      .unwrap(),
      "{True, True, True, 0}"
    );
  }
  #[test]
  fn laplacian_filter_non_image_unevaluated() {
    assert_eq!(
      interpret("LaplacianFilter[x, 1]").unwrap(),
      "LaplacianFilter[x, 1]"
    );
  }
  #[test]
  fn gradient_filter_basic_radius_1() {
    // 1-D GradientFilter[list, 1]: |central difference| with edge replication.
    // wolframscript: {0.5, 1., 1., 1., 1.5, 0., 1.5, 1., 1., 1., 0.5}
    assert_eq!(
      interpret("GradientFilter[{1, 2, 3, 4, 5, 1, 5, 4, 3, 2, 1}, 1]")
        .unwrap(),
      "{0.5, 1., 1., 1., 1.5, 0., 1.5, 1., 1., 1., 0.5}"
    );
  }
  #[test]
  fn gradient_filter_constant_list() {
    // Constant input → all zeros.
    assert_eq!(
      interpret("GradientFilter[{5, 5, 5, 5}, 1]").unwrap(),
      "{0., 0., 0., 0.}"
    );
  }
  #[test]
  fn gradient_filter_unevaluated_for_non_list() {
    // Non-list, non-image input stays symbolic.
    assert_eq!(
      interpret("GradientFilter[x, 1]").unwrap(),
      "GradientFilter[x, 1]"
    );
  }
  #[test]
  fn upsample_basic() {
    assert_eq!(
      interpret("Upsample[{a, b, c}, 2]").unwrap(),
      "{a, 0, b, 0, c, 0}"
    );
  }
  #[test]
  fn downsample_basic() {
    assert_eq!(
      interpret("Downsample[{a, b, c, d, e, f}, 2]").unwrap(),
      "{a, c, e}"
    );
  }
  #[test]
  fn euler_angles_identity() {
    assert_eq!(
      interpret("EulerAngles[{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]").unwrap(),
      "{0, 0, 0}"
    );
  }
  #[test]
  fn trimmed_mean_basic() {
    assert_eq!(
      interpret("TrimmedMean[{1, 2, 3, 100}, 0.25]").unwrap(),
      "5/2"
    );
  }
  #[test]
  fn trimmed_mean_larger() {
    assert_eq!(
      interpret("TrimmedMean[{1, 2, 3, 4, 5, 6, 7, 8, 9, 100}, 0.2]").unwrap(),
      "11/2"
    );
  }
  // An out-of-range trimming fraction (>= 0.5, negative, or a pair summing to
  // >= 1) emits arg2 and stays unevaluated instead of silently mis-trimming.
  #[test]
  fn trimmed_mean_invalid_fraction_emits_arg2() {
    for input in [
      "TrimmedMean[{1, 2, 3, 4}, 1/2]",
      "TrimmedMean[{1, 2, 3, 4}, -0.1]",
      "TrimmedMean[{1, 2, 3, 4}, {0.6, 0.5}]",
      "TrimmedMean[{1, 2, 3, 4}, {0.5, 0.5}]",
    ] {
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, input, "result mismatch for {input}");
      assert!(
        r.warnings.iter().any(|w| w.contains("TrimmedMean::arg2")),
        "expected arg2 for {input}, got {:?}",
        r.warnings
      );
    }
    // A valid fraction still computes.
    assert_eq!(interpret("TrimmedMean[{1, 2, 3, 4}, 1/4]").unwrap(), "5/2");
  }
  #[test]
  fn winsorized_mean_basic() {
    assert_eq!(
      interpret("WinsorizedMean[{1, 2, 3, 4, 5, 6, 7, 8, 9, 100}, 0.2]")
        .unwrap(),
      "11/2"
    );
  }
  // WinsorizedMean[list, {flow, fhigh}] winsorizes asymmetrically.
  #[test]
  fn winsorized_mean_two_fractions() {
    assert_eq!(
      interpret("WinsorizedMean[Range[10], {1/10, 1/10}]").unwrap(),
      "11/2"
    );
    assert_eq!(
      interpret("WinsorizedMean[Range[10], {2/10, 1/10}]").unwrap(),
      "57/10"
    );
    assert_eq!(
      interpret("WinsorizedMean[Range[20], {1/10, 1/10}]").unwrap(),
      "21/2"
    );
  }
  // An out-of-range winsorizing fraction emits arg2 and stays unevaluated
  // instead of silently mis-winsorizing.
  #[test]
  fn winsorized_mean_invalid_fraction_emits_arg2() {
    for input in [
      "WinsorizedMean[{1, 2, 3, 4}, 1/2]",
      "WinsorizedMean[{1, 2, 3, 4}, -0.1]",
      "WinsorizedMean[{1, 2, 3, 4}, {0.6, 0.5}]",
    ] {
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, input, "result mismatch for {input}");
      assert!(
        r.warnings
          .iter()
          .any(|w| w.contains("WinsorizedMean::arg2")),
        "expected arg2 for {input}, got {:?}",
        r.warnings
      );
    }
    assert_eq!(
      interpret("WinsorizedMean[{1, 2, 3, 4}, 0.25]").unwrap(),
      "5/2"
    );
  }
  #[test]
  fn trimmed_variance_basic() {
    assert_eq!(
      interpret("TrimmedVariance[{1, 2, 3, 4, 5, 6, 7, 8, 9, 100}, 0.2]")
        .unwrap(),
      "7/2"
    );
  }
  #[test]
  fn trimmed_variance_asymmetric() {
    // Asymmetric trim {f1, f2}: drop the lower fraction f1 (0.2 here
    // drops one element, -10) and keep the upper end intact.
    // Remaining {1, 1, 1, 1, 20} -> sample variance 361/5.
    assert_eq!(
      interpret("TrimmedVariance[{-10, 1, 1, 1, 1, 20}, {0.2, 0}]").unwrap(),
      "361/5"
    );
  }
  #[test]
  fn trimmed_variance_default() {
    // Default form (no fraction) trims 5% from each end. For a 10-element
    // list floor(0.05 * 10) = 0, so the variance equals the raw sample
    // variance.
    assert_eq!(
      interpret("TrimmedVariance[{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}]").unwrap(),
      "55/6"
    );
  }
  #[test]
  fn winsorized_variance_basic() {
    assert_eq!(
      interpret("WinsorizedVariance[{1, 2, 3, 4, 5, 6, 7, 8, 9, 100}, 0.2]")
        .unwrap(),
      "85/18"
    );
  }

  // An out-of-range fraction emits arg2 for the variance variants too.
  #[test]
  fn trimmed_winsorized_variance_invalid_fraction_emits_arg2() {
    let cases = [
      (
        "TrimmedVariance[{1, 2, 3, 4}, 0.7]",
        "TrimmedVariance::arg2",
      ),
      (
        "TrimmedVariance[{1, 2, 3, 4}, -0.1]",
        "TrimmedVariance::arg2",
      ),
      (
        "WinsorizedVariance[{1, 2, 3, 4}, 0.7]",
        "WinsorizedVariance::arg2",
      ),
      (
        "WinsorizedVariance[{1, 2, 3, 4}, -0.1]",
        "WinsorizedVariance::arg2",
      ),
    ];
    for (input, tag) in cases {
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, input, "result mismatch for {input}");
      assert!(
        r.warnings.iter().any(|w| w.contains(tag)),
        "expected {tag} for {input}, got {:?}",
        r.warnings
      );
    }
  }

  // The winsorized count is Floor[f*n], not a rounded value. With n=5 and
  // f=0.1, Floor[0.5] = 0, so nothing is winsorized and the result is the
  // plain mean/variance (regression: previously rounded 0.5 up to 1).
  #[test]
  fn winsorized_count_uses_floor() {
    assert_eq!(
      interpret("WinsorizedMean[{1, 2, 3, 4, 100}, 0.1]").unwrap(),
      "22"
    );
    // f=0.14 -> Floor[0.7] = 0 as well.
    assert_eq!(
      interpret("WinsorizedMean[{1, 2, 3, 4, 100}, 0.14]").unwrap(),
      "22"
    );
    // f=0.2 -> Floor[1.0] = 1: winsorize one value at each end.
    assert_eq!(
      interpret("WinsorizedMean[{1, 2, 3, 4, 100}, 0.2]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("WinsorizedVariance[{1, 2, 3, 4, 100}, 0.1]").unwrap(),
      "3805/2"
    );
  }

  // `All` as a level specification means every level, {0, Infinity}.
  // None of these heads understood it: most echoed the call back, but
  // Apply and MemberQ quietly answered as though only level 1 had been
  // asked for.
  #[test]
  fn all_is_a_level_specification_meaning_every_level() {
    let data = "{{1, 2}, {3, {4, 5}}}";
    for (call, expected) in [
      (
        format!("Map[f, {data}, All]"),
        "f[{f[{f[1], f[2]}], f[{f[3], f[{f[4], f[5]}]}]}]".to_string(),
      ),
      (
        format!("Apply[f, {data}, All]"),
        "f[f[1, 2], f[3, f[4, 5]]]".to_string(),
      ),
      (
        format!("Cases[{data}, _Integer, All]"),
        "{1, 2, 3, 4, 5}".to_string(),
      ),
      (format!("Count[{data}, _Integer, All]"), "5".to_string()),
      (
        format!("Position[{data}, _Integer, All]"),
        "{{1, 1}, {1, 2}, {2, 1}, {2, 2, 1}, {2, 2, 2}}".to_string(),
      ),
      (
        format!("Level[{data}, All]"),
        "{1, 2, {1, 2}, 3, 4, 5, {4, 5}, {3, {4, 5}}, {{1, 2}, {3, {4, 5}}}}"
          .to_string(),
      ),
      (format!("Total[{data}, All]"), "15".to_string()),
      (format!("FreeQ[{data}, 4, All]"), "False".to_string()),
      (format!("MemberQ[{data}, 4, All]"), "True".to_string()),
      (
        format!("DeleteCases[{data}, 4, All]"),
        "{{1, 2}, {3, {5}}}".to_string(),
      ),
    ] {
      assert_eq!(interpret(&call).unwrap(), expected, "for {call}");
      // Every one of them is exactly the {0, Infinity} answer.
      let spelled = call.replace("All]", "{0, Infinity}]");
      assert_eq!(interpret(&spelled).unwrap(), expected, "for {spelled}");
    }
    // Scan returns Null either way; it is the traversal that matters.
    assert_eq!(
      interpret(&format!("Scan[f, {data}, All]")).unwrap(),
      interpret(&format!("Scan[f, {data}, {{0, Infinity}}]")).unwrap()
    );
    // Flatten rejects All rather than reading it as a level, and MapAt
    // reads it as a position specification, so neither is rewritten.
    assert_eq!(
      interpret(&format!("MapAt[f, {data}, All]")).unwrap(),
      "{f[{1, 2}], f[{3, {4, 5}}]}"
    );
  }

  // A negative level names the parts of a given depth, counted from the
  // leaves and measured per part -- not from the root of the whole
  // expression. MapIndexed returned its argument untouched for a negative
  // level and did not understand Infinity at all.
  #[test]
  fn map_indexed_levels_count_depth_from_the_leaves() {
    let data = "{{1, 2}, {3, {4, 5}}}";
    let everything = "{f[{f[1, {1, 1}], f[2, {1, 2}]}, {1}], \
                      f[{f[3, {2, 1}], f[{f[4, {2, 2, 1}], \
                      f[5, {2, 2, 2}]}, {2, 2}]}, {2}]}";
    // -1 is {1, -1}: every part at level 1 or below.
    for spec in ["-1", "{1, -1}", "Infinity"] {
      assert_eq!(
        interpret(&format!("MapIndexed[f, {data}, {spec}]")).unwrap(),
        everything,
        "for level {spec}"
      );
    }
    // {-1} on its own is only the atoms.
    assert_eq!(
      interpret(&format!("MapIndexed[f, {data}, {{-1}}]")).unwrap(),
      "{{f[1, {1, 1}], f[2, {1, 2}]}, {f[3, {2, 1}], \
       {f[4, {2, 2, 1}], f[5, {2, 2, 2}]}}}"
    );
    // -2 is the parts whose own depth is at least 2, so {1, 2} and
    // {4, 5} are mapped and so is {3, {4, 5}} -- but not the atoms.
    assert_eq!(
      interpret(&format!("MapIndexed[f, {data}, -2]")).unwrap(),
      "{f[{1, 2}, {1}], f[{3, f[{4, 5}, {2, 2}]}, {2}]}"
    );
    // {-2, -1} is depth 2 down to depth 1, which excludes the depth-3
    // {3, {4, 5}} even though its sibling {1, 2} is included.
    assert_eq!(
      interpret(&format!("MapIndexed[f, {data}, {{-2, -1}}]")).unwrap(),
      "{f[{f[1, {1, 1}], f[2, {1, 2}]}, {1}], {f[3, {2, 1}], \
       f[{f[4, {2, 2, 1}], f[5, {2, 2, 2}]}, {2, 2}]}}"
    );
    // The positive specs are unchanged.
    assert_eq!(
      interpret(&format!("MapIndexed[f, {data}, 1]")).unwrap(),
      "{f[{1, 2}, {1}], f[{3, {4, 5}}, {2}]}"
    );
    assert_eq!(
      interpret(&format!("MapIndexed[f, {data}, {{2}}]")).unwrap(),
      "{{f[1, {1, 1}], f[2, {1, 2}]}, {f[3, {2, 1}], f[{4, 5}, {2, 2}]}}"
    );
  }

  // A ragged array is still rectangular down to the level where its parts
  // first disagree.
  #[test]
  fn dimensions_of_ragged_array_keeps_common_leading_levels() {
    assert_eq!(
      interpret("Dimensions[{{{1, 2}, {3}}, {{4, 5}, {6, 7}}}]").unwrap(),
      "{2, 2}"
    );
    assert_eq!(
      interpret("Dimensions[{{{{1, 2}}, {{3}}}, {{{4, 5}}, {{6, 7}}}}]")
        .unwrap(),
      "{2, 2, 1}"
    );
    assert_eq!(interpret("Dimensions[{{1, 2}, {3}}]").unwrap(), "{2}");
    assert_eq!(
      interpret("Dimensions[Array[{} &, {2, 3}]]").unwrap(),
      "{2, 3, 0}"
    );
  }

  // Dimensions accepts Infinity for its level count, which it used to
  // reject with a hard error along with everything else invalid.
  #[test]
  fn dimensions_level_count_accepts_infinity_and_reports_the_rest() {
    use woxi::interpret_with_stdout;
    assert_eq!(
      interpret("Dimensions[{{1, 2}, {3, 4}}, Infinity]").unwrap(),
      "{2, 2}"
    );
    assert_eq!(interpret("Dimensions[{{1, 2}, {3, 4}}, 1]").unwrap(), "{2}");
    assert_eq!(interpret("Dimensions[{{1, 2}, {3, 4}}, 0]").unwrap(), "{}");
    for spec in ["-1", "1.5", "x"] {
      let call = format!("Dimensions[{{1, 2, 3, 4, 5}}, {spec}]");
      let r = interpret_with_stdout(&call).unwrap();
      assert_eq!(r.result, call);
      let expected = format!(
        "Dimensions::innf: Non-negative integer or Infinity expected at \
         position 2 in {call}."
      );
      assert!(
        r.warnings.contains(&expected),
        "expected {:?}, got {:?}",
        expected,
        r.warnings
      );
    }
  }

  // IntegerReverse needs a base above 1. Note that wolframscript says
  // "at position 2 of", where its other messages say "in".
  #[test]
  fn integer_reverse_reports_a_base_below_two() {
    use woxi::interpret_with_stdout;
    for base in ["-1", "0", "1"] {
      let call = format!("IntegerReverse[123, {base}]");
      let r = interpret_with_stdout(&call).unwrap();
      assert_eq!(r.result, call);
      let expected = format!(
        "IntegerReverse::ibmr: Positive integer greater than 1 or mixed \
         radix specification expected at position 2 of {call}."
      );
      assert!(
        r.warnings.contains(&expected),
        "expected {:?}, got {:?}",
        expected,
        r.warnings
      );
    }
    assert_eq!(interpret("IntegerReverse[123, 2]").unwrap(), "111");
    assert_eq!(interpret("IntegerReverse[123]").unwrap(), "321");
  }

  // A single value is shared by every key rather than being an error.
  #[test]
  fn association_thread_shares_one_value_across_the_keys() {
    use woxi::interpret_with_stdout;
    assert_eq!(
      interpret("AssociationThread[{1, 2}, 3]").unwrap(),
      "<|1 -> 3, 2 -> 3|>"
    );
    assert_eq!(
      interpret("AssociationThread[{1, 2}, \"x\"]").unwrap(),
      "<|1 -> x, 2 -> x|>"
    );
    assert_eq!(interpret("AssociationThread[{}, 1]").unwrap(), "<||>");
    assert_eq!(
      interpret("AssociationThread[{1, 2}, {3, 4}]").unwrap(),
      "<|1 -> 3, 2 -> 4|>"
    );
    // Two lists of different lengths still cannot be threaded.
    let r = interpret_with_stdout("AssociationThread[{1, 2}, {3}]").unwrap();
    assert_eq!(r.result, "AssociationThread[{1, 2}, {3}]");
    assert!(
      r.warnings.contains(
        &"AssociationThread::idim: {1, 2} and {3} must have the same length."
          .to_string()
      ),
      "got {:?}",
      r.warnings
    );
  }

  // Merge and KeyUnion name the offending element rather than aborting.
  #[test]
  fn merge_and_key_union_report_a_non_association() {
    use woxi::interpret_with_stdout;
    let r = interpret_with_stdout("Merge[{<|\"a\" -> 1|>, 7}, Total]").unwrap();
    assert_eq!(r.result, "Merge[{<|a -> 1|>, 7}, Total]");
    assert!(
      r.warnings.contains(
        &"Merge::list1: The argument 7 is not a valid list of Associations \
          or rules or lists of rules."
          .to_string()
      ),
      "got {:?}",
      r.warnings
    );
    let r = interpret_with_stdout("KeyUnion[{<|\"a\" -> 1|>, 7}]").unwrap();
    assert_eq!(r.result, "KeyUnion[{<|a -> 1|>, 7}]");
    assert!(
      r.warnings.contains(
        &"KeyUnion::invas: The argument 7 is not a valid Association or rule."
          .to_string()
      ),
      "got {:?}",
      r.warnings
    );
    // The valid forms are untouched.
    assert_eq!(
      interpret("Merge[{<|\"a\" -> 1|>, <|\"a\" -> 2|>}, Total]").unwrap(),
      "<|a -> 3|>"
    );
  }

  // An n-gram length has to be a positive whole number. Zero used to give
  // an empty association and a fraction used to abort. This message names
  // no call.
  #[test]
  fn counts_report_a_bad_ngram_length() {
    use woxi::interpret_with_stdout;
    for head in ["LetterCounts", "CharacterCounts"] {
      for spec in ["0", "-1", "1.5", "x"] {
        let call = format!("{head}[\"abcde\", {spec}]");
        let r = interpret_with_stdout(&call).unwrap();
        assert_eq!(r.result, format!("{head}[abcde, {spec}]"));
        let expected =
          format!("{head}::arg2: Positive integer expected in position 2.");
        assert!(
          r.warnings.contains(&expected),
          "expected {:?} for {}, got {:?}",
          expected,
          call,
          r.warnings
        );
      }
      assert_eq!(
        interpret(&format!("{head}[\"abcde\", 2]")).unwrap(),
        "<|ab -> 1, bc -> 1, cd -> 1, de -> 1|>"
      );
    }
  }

  // A part specification that is not a position at all is a different
  // complaint from one that is merely out of range, and neither aborts.
  #[test]
  fn string_part_separates_bad_specs_from_missing_parts() {
    use woxi::interpret_with_stdout;
    for (spec, message) in [
      (
        "x",
        "StringPart::pkspec1: The expression x cannot be used as a part \
         specification.",
      ),
      (
        "1.5",
        "StringPart::pkspec1: The expression 1.5 cannot be used as a part \
         specification.",
      ),
      ("0", "StringPart::partw: Part 0 of abcde does not exist."),
      ("10", "StringPart::partw: Part 10 of abcde does not exist."),
      (
        "{1, 10}",
        "StringPart::partw: Part {1, 10} of abcde does not exist.",
      ),
      (
        "{1, x}",
        "StringPart::partw: Part {1, x} of abcde does not exist.",
      ),
      (
        "{{1, 2}}",
        "StringPart::partw: Part {{1, 2}} of abcde does not exist.",
      ),
    ] {
      let call = format!("StringPart[\"abcde\", {spec}]");
      let r = interpret_with_stdout(&call).unwrap();
      assert_eq!(r.result, format!("StringPart[abcde, {spec}]"));
      assert!(
        r.warnings.contains(&message.to_string()),
        "expected {:?} for {}, got {:?}",
        message,
        call,
        r.warnings
      );
    }
    // The positions that do exist still work, counting from either end.
    assert_eq!(interpret("StringPart[\"abcde\", 2]").unwrap(), "b");
    assert_eq!(interpret("StringPart[\"abcde\", -1]").unwrap(), "e");
    assert_eq!(
      interpret("StringPart[\"abcde\", {1, 2}]").unwrap(),
      "{a, b}"
    );
    assert_eq!(interpret("StringPart[\"abcde\", {}]").unwrap(), "{}");
  }

  // A rotation count has to be an integer, and is reported rather than
  // aborting the evaluation.
  #[test]
  fn string_rotate_reports_a_non_integer_count() {
    use woxi::interpret_with_stdout;
    for head in ["StringRotateLeft", "StringRotateRight"] {
      for spec in ["{0}", "1.5", "x"] {
        let call = format!("{head}[\"abcde\", {spec}]");
        let r = interpret_with_stdout(&call).unwrap();
        assert_eq!(r.result, format!("{head}[abcde, {spec}]"));
        let expected = format!(
          "{head}::int: Integer expected at position 2 in {head}[abcde, {spec}]."
        );
        assert!(
          r.warnings.contains(&expected),
          "expected {:?}, got {:?}",
          expected,
          r.warnings
        );
      }
    }
    assert_eq!(
      interpret("StringRotateLeft[\"abcde\", 2]").unwrap(),
      "cdeab"
    );
    assert_eq!(
      interpret("StringRotateLeft[\"abcde\", -1]").unwrap(),
      "eabcd"
    );
    assert_eq!(interpret("StringRotateLeft[\"abcde\"]").unwrap(), "bcdea");
    assert_eq!(
      interpret("StringRotateRight[\"abcde\", 2]").unwrap(),
      "deabc"
    );
  }

  // Both of StringRepeat's counts must be whole and not negative. A
  // negative one aborted at position 2 and was cast to a huge usize at
  // position 3, quietly ignoring the truncation.
  #[test]
  fn string_repeat_reports_a_negative_count() {
    use woxi::interpret_with_stdout;
    for (spec, position) in
      [("-1", 2), ("1.5", 2), ("x", 2), ("2, -1", 3), ("2, x", 3)]
    {
      let call = format!("StringRepeat[\"abcde\", {spec}]");
      let r = interpret_with_stdout(&call).unwrap();
      assert_eq!(r.result, format!("StringRepeat[abcde, {spec}]"));
      let expected = format!(
        "StringRepeat::intp: Positive integer expected at position {position} in \
         StringRepeat[abcde, {spec}]."
      );
      assert!(
        r.warnings.contains(&expected),
        "expected {:?}, got {:?}",
        expected,
        r.warnings
      );
    }
    // Zero is allowed at either position and gives the empty string.
    assert_eq!(interpret("StringRepeat[\"abcde\", 0]").unwrap(), "");
    assert_eq!(interpret("StringRepeat[\"abcde\", 2, 0]").unwrap(), "");
    assert_eq!(
      interpret("StringRepeat[\"abcde\", 2]").unwrap(),
      "abcdeabcde"
    );
    assert_eq!(
      interpret("StringRepeat[\"abcde\", 3, 7]").unwrap(),
      "abcdeab"
    );
  }

  // A permutation list has to be a rearrangement of 1..n. A zero, a
  // repeat or a value past the end used to index off the end of the
  // working vector and abort the whole evaluation.
  #[test]
  fn permutation_heads_report_a_list_that_is_no_permutation() {
    use woxi::interpret_with_stdout;
    for head in [
      "PermutationOrder",
      "PermutationList",
      "InversePermutation",
      "PermutationCycles",
      "PermutationSupport",
    ] {
      for spec in ["{0}", "{1, 1}", "{2}", "{-1}", "{1, 3}"] {
        let call = format!("{head}[{spec}]");
        let r = interpret_with_stdout(&call).unwrap();
        assert_eq!(r.result, call, "for {call}");
        let expected =
          format!("{head}::permlist: Invalid permutation list {spec}.");
        assert!(
          r.warnings.contains(&expected),
          "expected {:?} for {}, got {:?}",
          expected,
          call,
          r.warnings
        );
      }
    }
    // PermutationMatrix declines the same lists without reporting.
    for spec in ["{0}", "{1, 1}", "{2}", "{1, 3}"] {
      let call = format!("PermutationMatrix[{spec}]");
      let r = interpret_with_stdout(&call).unwrap();
      assert_eq!(r.result, call);
      assert!(r.warnings.is_empty(), "for {}, got {:?}", call, r.warnings);
    }
  }

  // The genuine permutations still work, and an empty list is the
  // identity everywhere.
  #[test]
  fn permutation_heads_accept_real_permutations() {
    assert_eq!(interpret("PermutationOrder[{2, 1}]").unwrap(), "2");
    assert_eq!(interpret("PermutationList[{2, 1}]").unwrap(), "{2, 1}");
    assert_eq!(interpret("InversePermutation[{2, 1}]").unwrap(), "{2, 1}");
    assert_eq!(
      interpret("PermutationCycles[{2, 1}]").unwrap(),
      "Cycles[{{1, 2}}]"
    );
    assert_eq!(interpret("PermutationSupport[{2, 1}]").unwrap(), "{1, 2}");
    assert_eq!(
      interpret("Normal[PermutationMatrix[{2, 1}]]").unwrap(),
      "{{0, 1}, {1, 0}}"
    );
    assert_eq!(interpret("PermutationOrder[{}]").unwrap(), "1");
    assert_eq!(interpret("PermutationSupport[{}]").unwrap(), "{}");
    assert_eq!(interpret("InversePermutation[{}]").unwrap(), "{}");
    // A three-cycle has order 3.
    assert_eq!(interpret("PermutationOrder[{2, 3, 1}]").unwrap(), "3");
  }

  // FindPermutation pairs repeated elements off one at a time, so a list
  // of equal elements is the identity rather than a permutation with
  // holes in it -- the holes used to abort.
  #[test]
  fn find_permutation_matches_duplicates_one_to_one() {
    assert_eq!(
      interpret("FindPermutation[{{0, 0}, {0, 0}}]").unwrap(),
      "Cycles[{}]"
    );
    assert_eq!(interpret("FindPermutation[{1, 1}]").unwrap(), "Cycles[{}]");
    assert_eq!(
      interpret("FindPermutation[{2, 1}]").unwrap(),
      "Cycles[{{1, 2}}]"
    );
    assert_eq!(
      interpret("FindPermutation[{1, 2, 3}, {3, 1, 2}]").unwrap(),
      "Cycles[{{1, 2, 3}}]"
    );
    assert_eq!(
      interpret("FindPermutation[{5, 3, 1}]").unwrap(),
      "Cycles[{{1, 3}}]"
    );
  }

  // A matrix with an empty row has no minors, where the default order
  // used to be computed as 0 - 1 and wrap round.
  #[test]
  fn minors_of_an_empty_row_is_empty() {
    assert_eq!(interpret("Minors[{{}}]").unwrap(), "{}");
    assert_eq!(
      interpret("Minors[{{1, 2}, {3, 4}}]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }

  // A range that repeated multiplication can never stay inside is
  // reported. PowerRange used to multiply until the arithmetic
  // overflowed and the whole evaluation aborted.
  #[test]
  fn power_range_reports_bounds_it_cannot_span() {
    use woxi::interpret_with_stdout;
    for call in ["PowerRange[-1, 5]", "PowerRange[5, -1]", "PowerRange[0, 5]"] {
      let r = interpret_with_stdout(call).unwrap();
      assert_eq!(r.result, call);
      let expected = format!(
        "PowerRange::range: Range specification in {call} does not have \
         appropriate bounds."
      );
      assert!(
        r.warnings.contains(&expected),
        "expected {:?}, got {:?}",
        expected,
        r.warnings
      );
    }
    // Same-signed bounds running the wrong way are simply empty.
    assert_eq!(interpret("PowerRange[-5, -1]").unwrap(), "{}");
    assert_eq!(interpret("PowerRange[5, 1]").unwrap(), "{}");
  }

  // A factor of 0 collapses and a factor of 1 never advances.
  #[test]
  fn power_range_reports_an_unusable_factor() {
    use woxi::interpret_with_stdout;
    for (factor, reported) in [("0", "0"), ("1", "1")] {
      let call = format!("PowerRange[1, 5, {factor}]");
      let r = interpret_with_stdout(&call).unwrap();
      assert_eq!(r.result, call);
      let expected =
        format!("PowerRange::factor: Factor cannot be {reported}.");
      assert!(
        r.warnings.contains(&expected),
        "expected {:?}, got {:?}",
        expected,
        r.warnings
      );
    }
  }

  // Terms are kept while their magnitude stays inside the bound, which
  // stops a negative factor one term earlier than a positive one would.
  #[test]
  fn power_range_bounds_by_magnitude() {
    assert_eq!(interpret("PowerRange[1, 10]").unwrap(), "{1, 10}");
    assert_eq!(interpret("PowerRange[1, 10, 2]").unwrap(), "{1, 2, 4, 8}");
    assert_eq!(interpret("PowerRange[1, 5, -2]").unwrap(), "{1, -2, 4}");
    assert_eq!(interpret("PowerRange[1/2, 5]").unwrap(), "{1/2, 5}");
    // A factor below one shrinks toward the bound instead of growing.
    assert_eq!(interpret("PowerRange[5, 1, 1/10]").unwrap(), "{5}");
    assert_eq!(
      interpret("PowerRange[100, 1, 1/10]").unwrap(),
      "{100, 10, 1}"
    );
    assert_eq!(interpret("PowerRange[1, 10, 1/2]").unwrap(), "{}");
  }

  // ArrayResample resamples every axis, not just the outermost: a 2x2
  // array taken to 3 is a 3x3 with interpolated columns too.
  #[test]
  fn array_resample_covers_every_axis() {
    assert_eq!(
      interpret("ArrayResample[{1, 2, 3, 4, 5}, 3]").unwrap(),
      "{1, 3, 5}"
    );
    assert_eq!(
      interpret("ArrayResample[{{1, 2}, {3, 4}}, 3]").unwrap(),
      "{{1, 3/2, 2}, {2, 5/2, 3}, {3, 7/2, 4}}"
    );
    // A list gives each axis its own count, and must match the rank.
    assert_eq!(
      interpret("ArrayResample[{{1, 2}, {3, 4}}, {3, 3}]").unwrap(),
      "{{1, 3/2, 2}, {2, 5/2, 3}, {3, 7/2, 4}}"
    );
    assert_eq!(
      interpret("ArrayResample[{1, 2, 3, 4, 5}, {2}]").unwrap(),
      "{1, 5}"
    );
  }

  // A count that is not a positive integer names no array. A negative one
  // used to be cast to a usize and abort on the allocation.
  #[test]
  fn array_resample_reports_an_invalid_count() {
    use woxi::interpret_with_stdout;
    for (call, spec) in [
      ("ArrayResample[{1, 2, 3, 4, 5}, -1]", "-1"),
      ("ArrayResample[{1, 2, 3, 4, 5}, 0]", "0"),
      ("ArrayResample[{1, 2, 3, 4, 5}, 1.5]", "1.5"),
      ("ArrayResample[{{1, 2}, {3, 4}}, {1, 0}]", "{1, 0}"),
    ] {
      let r = interpret_with_stdout(call).unwrap();
      assert_eq!(r.result, call);
      let expected = format!(
        "ArrayResample::nodim: Invalid dimension specification {spec}."
      );
      assert!(
        r.warnings.contains(&expected),
        "expected {:?} for {}, got {:?}",
        expected,
        call,
        r.warnings
      );
    }
  }

  // An image needs positive dimensions; a zero one reached the encoder
  // and aborted.
  #[test]
  fn image_constructors_report_unusable_dimensions() {
    use woxi::interpret_with_stdout;
    for (head, call, spec) in [
      ("ConstantImage", "ConstantImage[0.5, -1]", "-1"),
      ("ConstantImage", "ConstantImage[0.5, 0]", "0"),
      ("ConstantImage", "ConstantImage[0.5, {2, 0}]", "{2, 0}"),
      ("RandomImage", "RandomImage[1, -1]", "-1"),
      ("RandomImage", "RandomImage[1, {2, 0}]", "{2, 0}"),
    ] {
      let r = interpret_with_stdout(call).unwrap();
      assert_eq!(r.result, call);
      let expected = format!(
        "{head}::bddim: The specified dimensions {spec} should be a positive \
         integer or a list of positive integers for every spatial \
         dimension."
      );
      assert!(
        r.warnings.contains(&expected),
        "expected {:?} for {}, got {:?}",
        expected,
        call,
        r.warnings
      );
    }
    assert_eq!(
      interpret("ImageDimensions[ConstantImage[0.5, {2, 3}]]").unwrap(),
      "{2, 3}"
    );
  }

  // A date specification needs at least a year. An empty list has none,
  // and reading its first component used to abort.
  #[test]
  fn date_arithmetic_reports_an_empty_specification() {
    use woxi::interpret_with_stdout;
    for head in ["DatePlus", "DayPlus"] {
      let call = format!("{head}[{{}}, 1]");
      let r = interpret_with_stdout(&call).unwrap();
      assert_eq!(r.result, call);
      let expected = format!(
        "{head}::date: Expression {{}} cannot be interpreted as a date \
         specification."
      );
      assert!(
        r.warnings.contains(&expected),
        "expected {:?}, got {:?}",
        expected,
        r.warnings
      );
    }
    // A year on its own is still a date.
    assert_eq!(interpret("DatePlus[{2020}, 1]").unwrap(), "{2020, 1, 2}");
  }

  // MinFilter and MaxFilter are the windowed Min and Max of a 2D array,
  // not of its rows: they used to reduce each row to a single value.
  #[test]
  fn min_and_max_filter_slide_a_two_dimensional_window() {
    let square = "{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}";
    assert_eq!(
      interpret(&format!("MinFilter[{square}, 1]")).unwrap(),
      "{{1, 1, 2}, {1, 1, 2}, {4, 4, 5}}"
    );
    assert_eq!(
      interpret(&format!("MaxFilter[{square}, 1]")).unwrap(),
      "{{5, 6, 6}, {8, 9, 9}, {8, 9, 9}}"
    );
    assert_eq!(interpret("MinFilter[{}, 1]").unwrap(), "{}");
  }

  // A negative range filters the same neighborhood as its magnitude. It
  // used to overflow a usize and abort the whole evaluation.
  #[test]
  fn filter_range_ignores_its_sign() {
    let data = "{1, 2, 3, 4, 100}";
    for head in [
      "MeanFilter",
      "MedianFilter",
      "MinFilter",
      "MaxFilter",
      "StandardDeviationFilter",
    ] {
      for magnitude in ["1", "2"] {
        assert_eq!(
          interpret(&format!("{head}[{data}, -{magnitude}]")).unwrap(),
          interpret(&format!("{head}[{data}, {magnitude}]")).unwrap(),
          "{head} at range -{magnitude}"
        );
      }
    }
    assert_eq!(
      interpret("MinFilter[{1, 2, 3, 4, 100}, -1.5]").unwrap(),
      "{1, 1, 1, 2, 3}"
    );
    assert_eq!(
      interpret("CommonestFilter[{1, 1, 2, 2, 2, 3}, -1]").unwrap(),
      "{1, 1, 2, 2, 2, 3}"
    );
  }

  // MinFilter, MaxFilter and CommonestFilter round a fractional range up;
  // the averaging filters insist on a whole number and report otherwise.
  #[test]
  fn filter_range_rounds_up_only_for_the_order_statistics() {
    let data = "{1, 2, 3, 4, 100}";
    for (range, radius) in [("0.4", "1"), ("1.5", "2"), ("2.5", "3")] {
      for head in ["MinFilter", "MaxFilter"] {
        assert_eq!(
          interpret(&format!("{head}[{data}, {range}]")).unwrap(),
          interpret(&format!("{head}[{data}, {radius}]")).unwrap(),
          "{head} at range {range}"
        );
      }
    }
    assert_eq!(
      interpret("CommonestFilter[{1, 1, 2, 2, 2, 3}, 1.5]").unwrap(),
      "{1, 1, 2, 2, 2, 2}"
    );
  }

  // Every one of them reports a range that names no neighborhood at all.
  #[test]
  fn filter_reports_an_unusable_range() {
    use woxi::interpret_with_stdout;
    let data = "{1, 2, 3, 4, 100}";
    let mut cases: Vec<(&str, &str)> = vec![
      ("MeanFilter", "1.5"),
      ("MedianFilter", "1.5"),
      ("StandardDeviationFilter", "1.5"),
    ];
    for head in [
      "MeanFilter",
      "MedianFilter",
      "MinFilter",
      "MaxFilter",
      "StandardDeviationFilter",
      "CommonestFilter",
    ] {
      cases.push((head, "x"));
    }
    for (head, range) in cases {
      let call = format!("{head}[{data}, {range}]");
      let r = interpret_with_stdout(&call).unwrap();
      assert_eq!(r.result, call, "for {call}");
      let expected = format!(
        "{head}::bdrad: {range} is not a valid neighborhood range specification."
      );
      assert!(
        r.warnings.contains(&expected),
        "expected {:?} for {}, got {:?}",
        expected,
        call,
        r.warnings
      );
    }
  }

  // A window of one element has no sample standard deviation, and the
  // report names StandardDeviationFilter rather than StandardDeviation.
  #[test]
  fn standard_deviation_filter_reports_a_single_element_window() {
    use woxi::interpret_with_stdout;
    let expected = "StandardDeviationFilter::shlen: Cannot compute the \
                    standard deviation of one element."
      .to_string();
    for call in [
      "StandardDeviationFilter[{1, 2, 3, 4, 100}, 0]",
      "StandardDeviationFilter[{1}, 1]",
      "StandardDeviationFilter[{1, 2}, 0]",
    ] {
      let r = interpret_with_stdout(call).unwrap();
      assert_eq!(r.result, call);
      assert!(
        r.warnings.contains(&expected),
        "expected shlen for {}, got {:?}",
        call,
        r.warnings
      );
    }
  }

  // All four heads take the fraction as an optional argument defaulting
  // to 0.05, so a one-argument call trims nothing on a short list and one
  // value off each end of a hundred.
  #[test]
  fn trimmed_and_winsorized_default_to_a_twentieth() {
    for head in [
      "TrimmedMean",
      "WinsorizedMean",
      "TrimmedVariance",
      "WinsorizedVariance",
    ] {
      let short = format!("{head}[{{1, 2, 3, 4, 5, 6, 7, 8, 9, 1000}}]");
      let expected = if head.ends_with("Variance") {
        "594055/6"
      } else {
        "209/2"
      };
      assert_eq!(interpret(&short).unwrap(), expected, "for {head}");
    }
    // Floor[0.05 * 100] = 5, so the outlier and four more go from each end.
    assert_eq!(
      interpret("TrimmedMean[Append[Range[99], 10000]]").unwrap(),
      "101/2"
    );
    assert_eq!(
      interpret("WinsorizedMean[Append[Range[99], 10000]]").unwrap(),
      "101/2"
    );
  }

  // Trimming drops the extremes; winsorizing replaces them with the
  // nearest value that survives, so the two differ as soon as the counts
  // taken off the ends are not symmetric.
  #[test]
  fn winsorizing_replaces_where_trimming_drops() {
    let data = "{1, 2, 3, 4, 5, 6, 7, 8, 9, 1000}";
    // Floor[0.1 * 10] = 1 off the bottom, Floor[0.3 * 10] = 3 off the top.
    assert_eq!(
      interpret(&format!("TrimmedMean[{data}, {{0.1, 0.3}}]")).unwrap(),
      "9/2"
    );
    assert_eq!(
      interpret(&format!("WinsorizedMean[{data}, {{0.1, 0.3}}]")).unwrap(),
      "5"
    );
    assert_eq!(
      interpret(&format!("TrimmedVariance[{data}, {{0.1, 0.3}}]")).unwrap(),
      "7/2"
    );
    assert_eq!(
      interpret(&format!("WinsorizedVariance[{data}, {{0.1, 0.3}}]")).unwrap(),
      "40/9"
    );
    // The pair may leave one end untouched.
    assert_eq!(
      interpret(&format!("TrimmedMean[{data}, {{0, 0.2}}]")).unwrap(),
      "9/2"
    );
    assert_eq!(
      interpret(&format!("WinsorizedMean[{data}, {{0, 0.2}}]")).unwrap(),
      "26/5"
    );
  }

  // An association is reduced over its values and a matrix column by
  // column, for every one of the four heads.
  #[test]
  fn trimmed_and_winsorized_accept_associations_and_matrices() {
    let assoc = "<|\"x\" -> 1, \"y\" -> 2, \"z\" -> 1000|>";
    assert_eq!(
      interpret(&format!("TrimmedMean[{assoc}, 1/3]")).unwrap(),
      "2"
    );
    assert_eq!(
      interpret(&format!("WinsorizedMean[{assoc}, 1/3]")).unwrap(),
      "2"
    );
    assert_eq!(
      interpret(&format!("WinsorizedVariance[{assoc}, 1/3]")).unwrap(),
      "0"
    );
    assert_eq!(
      interpret(&format!("WinsorizedVariance[{assoc}]")).unwrap(),
      "997003/3"
    );
    let matrix = "{{1, 2}, {3, 4}, {5, 100}}";
    assert_eq!(
      interpret(&format!("TrimmedMean[{matrix}, 1/3]")).unwrap(),
      "{3, 4}"
    );
    assert_eq!(
      interpret(&format!("WinsorizedMean[{matrix}, 1/3]")).unwrap(),
      "{3, 4}"
    );
    assert_eq!(
      interpret(&format!("WinsorizedVariance[{matrix}, 1/3]")).unwrap(),
      "{0, 0}"
    );
  }

  // A variance needs two values, so trimming down to one reports rather
  // than falling through to Variance's own complaint about the length.
  #[test]
  fn trimmed_variance_reports_insufficient_data() {
    use woxi::interpret_with_stdout;
    let insufficient = "TrimmedVariance::insffnt: There is insufficient data \
                        to proceed with the computation."
      .to_string();
    for call in [
      "TrimmedVariance[{1, 2, 3}, 1/3]",
      "TrimmedVariance[{1, 2, 3, 4, 5}, 0.4]",
      "TrimmedVariance[{1}, 0]",
      "TrimmedVariance[{{1, 2}, {3, 4}, {5, 100}}, 1/3]",
    ] {
      let r = interpret_with_stdout(call).unwrap();
      assert!(
        r.warnings.contains(&insufficient),
        "expected insffnt for {}, got {:?}",
        call,
        r.warnings
      );
    }
    // Two values are enough.
    assert_eq!(
      interpret("TrimmedVariance[{1, 2, 3, 4}, 0.25]").unwrap(),
      "1/2"
    );
    // Winsorizing keeps the count, so it always has enough.
    assert_eq!(
      interpret("WinsorizedVariance[{1, 2, 3}, 1/3]").unwrap(),
      "0"
    );
  }

  // A fraction that is not a number at all is reported like an
  // out-of-range one, by every head.
  #[test]
  fn trimmed_and_winsorized_report_a_symbolic_fraction() {
    use woxi::interpret_with_stdout;
    for head in [
      "TrimmedMean",
      "WinsorizedMean",
      "TrimmedVariance",
      "WinsorizedVariance",
    ] {
      let r =
        interpret_with_stdout(&format!("{head}[{{1, 2, 3, 4}}, x]")).unwrap();
      assert_eq!(r.result, format!("{head}[{{1, 2, 3, 4}}, x]"));
      let expected = format!(
        "{head}::arg2: The second argument x is expected to be a non-negative \
         number less than 0.5 or a list of two non-negative numbers that \
         sum to less than 1."
      );
      assert!(
        r.warnings.contains(&expected),
        "expected {:?}, got {:?}",
        expected,
        r.warnings
      );
    }
  }

  // The count taken off each end is Floor[f n], and a fraction that is a
  // machine real just below an integer multiple still counts as that
  // multiple.
  #[test]
  fn trimmed_count_rounds_before_flooring() {
    assert_eq!(
      interpret("TrimmedMean[Range[10], {0, 0.3}]").unwrap(),
      interpret("TrimmedMean[Range[10], {0, 3/10}]").unwrap()
    );
    assert_eq!(interpret("TrimmedMean[Range[10], {0, 0.3}]").unwrap(), "4");
    assert_eq!(
      interpret("TrimmedMean[Range[3], {0, 0.3333333333333333}]").unwrap(),
      "3/2"
    );
    assert_eq!(interpret("TrimmedMean[Range[7], {0, 1/7}]").unwrap(), "7/2");
    // Floor[0.35 * 10] is 3, not 4.
    assert_eq!(interpret("TrimmedMean[Range[10], {0, 0.35}]").unwrap(), "4");
  }

  // EqualTo operator form
  #[test]
  fn equal_to_true() {
    assert_eq!(interpret("EqualTo[5][5]").unwrap(), "True");
  }
  #[test]
  fn equal_to_false() {
    assert_eq!(interpret("EqualTo[5][3]").unwrap(), "False");
  }
  #[test]
  fn equal_to_symbolic() {
    assert_eq!(interpret("EqualTo[5][x]").unwrap(), "x == 5");
  }

  // GreaterThan, LessThan, etc.
  #[test]
  fn greater_than_false() {
    assert_eq!(interpret("GreaterThan[5][3]").unwrap(), "False");
  }
  #[test]
  fn greater_than_true() {
    assert_eq!(interpret("GreaterThan[5][7]").unwrap(), "True");
  }
  #[test]
  fn less_than_true() {
    assert_eq!(interpret("LessThan[5][3]").unwrap(), "True");
  }
  #[test]
  fn less_than_false() {
    assert_eq!(interpret("LessThan[5][7]").unwrap(), "False");
  }
  #[test]
  fn greater_equal_than_true() {
    assert_eq!(interpret("GreaterEqualThan[3][3]").unwrap(), "True");
  }
  #[test]
  fn greater_equal_than_false() {
    assert_eq!(interpret("GreaterEqualThan[5][3]").unwrap(), "False");
  }
  #[test]
  fn less_equal_than_true() {
    assert_eq!(interpret("LessEqualThan[3][3]").unwrap(), "True");
  }
  #[test]
  fn less_equal_than_false() {
    assert_eq!(interpret("LessEqualThan[3][5]").unwrap(), "False");
  }
  #[test]
  fn unequal_to_true() {
    assert_eq!(interpret("UnequalTo[5][3]").unwrap(), "True");
  }
  #[test]
  fn unequal_to_false() {
    assert_eq!(interpret("UnequalTo[5][5]").unwrap(), "False");
  }

  // FileNameDrop — spelled for both operating systems on every host, since
  // the separator a path is written with is the one it comes back joined
  // with. A Windows path has to reach the interpreter with its backslashes
  // escaped: `"a\b"` is a backspace in a Wolfram Language string.
  fn file_name_drop(spec: &str, os: &str) -> String {
    let sep = if os == "Windows" { r"\\" } else { "/" };
    interpret(&format!(
      r#"FileNameDrop["a{sep}b{sep}c{sep}d.txt"{spec}, OperatingSystem -> "{os}"]"#
    ))
    .unwrap()
  }
  #[test]
  fn file_name_drop_default() {
    assert_eq!(file_name_drop("", "Unix"), "a/b/c");
    assert_eq!(file_name_drop("", "Windows"), r"a\b\c");
  }
  #[test]
  fn file_name_drop_positive() {
    assert_eq!(file_name_drop(", 1", "Unix"), "b/c/d.txt");
    assert_eq!(file_name_drop(", 1", "Windows"), r"b\c\d.txt");
  }
  #[test]
  fn file_name_drop_positive_2() {
    assert_eq!(file_name_drop(", 2", "Unix"), "c/d.txt");
    assert_eq!(file_name_drop(", 2", "Windows"), r"c\d.txt");
  }
  #[test]
  fn file_name_drop_negative() {
    assert_eq!(file_name_drop(", -1", "Unix"), "a/b/c");
    assert_eq!(file_name_drop(", -1", "Windows"), r"a\b\c");
  }
  #[test]
  fn file_name_drop_negative_2() {
    assert_eq!(file_name_drop(", -2", "Unix"), "a/b");
    assert_eq!(file_name_drop(", -2", "Windows"), r"a\b");
  }
  /// Windows reads either separator, so a path written with slashes still
  /// splits there — and comes back joined with backslashes.
  #[test]
  fn file_name_drop_windows_reads_slashes() {
    assert_eq!(
      interpret(r#"FileNameDrop["a/b/c", -1, OperatingSystem -> "Windows"]"#)
        .unwrap(),
      r"a\b"
    );
  }
  /// A backslash is an ordinary character in a Unix file name, so it never
  /// divides a path there.
  #[test]
  fn file_name_split_unix_keeps_backslashes() {
    assert_eq!(
      interpret(r#"FileNameSplit["a\\b", OperatingSystem -> "Unix"]"#).unwrap(),
      r"{a\b}"
    );
  }
  #[test]
  fn file_name_split_windows() {
    assert_eq!(
      interpret(r#"FileNameSplit["a\\b\\c", OperatingSystem -> "Windows"]"#)
        .unwrap(),
      "{a, b, c}"
    );
  }
  #[test]
  fn file_name_depth_windows() {
    assert_eq!(
      interpret(r#"FileNameDepth["a\\b\\c", OperatingSystem -> "Windows"]"#)
        .unwrap(),
      "3"
    );
  }
  #[test]
  fn file_name_take_windows() {
    assert_eq!(
      interpret(r#"FileNameTake["a\\b\\c", OperatingSystem -> "Windows"]"#)
        .unwrap(),
      "c"
    );
    assert_eq!(
      interpret(r#"FileNameTake["a\\b\\c", 2, OperatingSystem -> "Windows"]"#)
        .unwrap(),
      r"a\b"
    );
  }

  // FromDMS
  #[test]
  fn from_dms_three() {
    assert_eq!(interpret("FromDMS[{40, 26, 46}]").unwrap(), "72803/1800");
  }
  #[test]
  fn from_dms_two() {
    assert_eq!(interpret("FromDMS[{40, 26}]").unwrap(), "1213/30");
  }
  #[test]
  fn from_dms_one() {
    assert_eq!(interpret("FromDMS[46]").unwrap(), "46");
  }

  // NArgMin / NArgMax
  #[test]
  fn nargmin_basic() {
    assert_eq!(interpret("NArgMin[x^2 + 3x + 1, x]").unwrap(), "-1.5");
  }
  #[test]
  fn nargmax_basic() {
    assert_eq!(interpret("NArgMax[-x^2 + 3x + 1, x]").unwrap(), "1.5");
  }
  // Single-variable constrained `{objective, constraints}` form. Regression:
  // NArgMax/NArgMin used to pass the whole list to FindMinimum as the
  // objective, erroring out and echoing unevaluated.
  #[test]
  fn nargmax_bounded_boundary_maximum() {
    assert_eq!(interpret("NArgMax[{x^2, -2 <= x <= 1}, x]").unwrap(), "-2.");
  }
  #[test]
  fn nargmax_bounded_linear() {
    assert_eq!(interpret("NArgMax[{x, 0 <= x <= 5}, x]").unwrap(), "5.");
  }
  #[test]
  fn nargmin_bounded_linear() {
    assert_eq!(interpret("NArgMin[{x, 0 <= x <= 5}, x]").unwrap(), "0.");
  }
  #[test]
  fn nargmax_bounded_interior_rounded() {
    assert_eq!(
      interpret("Round[NArgMax[{-x^2 + 4 x, 0 <= x <= 5}, x]]").unwrap(),
      "2"
    );
  }
  #[test]
  fn nargmin_bounded_interior_rounded() {
    assert_eq!(
      interpret("Round[NArgMin[{(x - 3)^2, 0 <= x <= 10}, x]]").unwrap(),
      "3"
    );
  }

  // AddSides / SubtractSides / MultiplySides / DivideSides / ApplySides
  #[test]
  fn add_sides_basic() {
    assert_eq!(interpret("AddSides[x == 2, 3]").unwrap(), "3 + x == 5");
  }
  #[test]
  fn subtract_sides_basic() {
    assert_eq!(interpret("SubtractSides[x + 3 == 5, 3]").unwrap(), "x == 2");
  }
  #[test]
  fn multiply_sides_basic() {
    assert_eq!(interpret("MultiplySides[x == 2, 3]").unwrap(), "3*x == 6");
  }
  #[test]
  fn divide_sides_basic() {
    assert_eq!(interpret("DivideSides[2x == 6, 2]").unwrap(), "x == 3");
  }
  #[test]
  fn apply_sides_basic() {
    assert_eq!(interpret("ApplySides[f, x == y]").unwrap(), "f[x] == f[y]");
  }

  // When the second argument is itself an equation, the corresponding sides
  // are paired: SubtractSides[a == b, c == d] -> a - c == b - d.
  #[test]
  fn add_sides_equation_second_arg() {
    assert_eq!(
      interpret("AddSides[a == b, c == d]").unwrap(),
      "a + c == b + d"
    );
  }
  #[test]
  fn subtract_sides_equation_second_arg() {
    assert_eq!(
      interpret("SubtractSides[a == b, c == d]").unwrap(),
      "a - c == b - d"
    );
  }
  #[test]
  fn multiply_sides_equation_second_arg() {
    assert_eq!(
      interpret("MultiplySides[a == b, c == d]").unwrap(),
      "a*c == b*d"
    );
  }
  #[test]
  fn divide_sides_equation_second_arg() {
    // Dividing by c is reversible only when c != 0, so the result is guarded.
    assert_eq!(
      interpret("DivideSides[a == b, c == d]").unwrap(),
      "Piecewise[{{a/c == b/d, c != 0}}, a == b]"
    );
  }
  #[test]
  fn add_sides_inequality_with_equation() {
    assert_eq!(
      interpret("AddSides[a < b, c == d]").unwrap(),
      "a + c < b + d"
    );
  }
  #[test]
  fn subtract_sides_inequality_with_equation() {
    assert_eq!(
      interpret("SubtractSides[a <= b, c == d]").unwrap(),
      "a - c <= b - d"
    );
  }
  #[test]
  fn subtract_sides_equation_simplifies() {
    assert_eq!(
      interpret("SubtractSides[2*x == 6, x == 1]").unwrap(),
      "x == 5"
    );
  }

  // One-argument forms: subtract / divide by the right-hand side.
  #[test]
  fn subtract_sides_one_arg() {
    assert_eq!(interpret("SubtractSides[a == b]").unwrap(), "a - b == 0");
  }
  #[test]
  fn subtract_sides_one_arg_compound() {
    assert_eq!(
      interpret("SubtractSides[a + b == c]").unwrap(),
      "a + b - c == 0"
    );
  }
  #[test]
  fn subtract_sides_one_arg_inequality() {
    // Works for any relation: subtracting the rhs preserves the direction.
    assert_eq!(interpret("SubtractSides[a <= b]").unwrap(), "a - b <= 0");
  }
  #[test]
  fn divide_sides_one_arg_symbolic() {
    // Dividing by a possibly-zero rhs is guarded.
    assert_eq!(
      interpret("DivideSides[a == b]").unwrap(),
      "Piecewise[{{a/b == 1, b != 0}}, a == b]"
    );
  }
  #[test]
  fn divide_sides_one_arg_numeric() {
    // A nonzero numeric rhs needs no guard.
    assert_eq!(interpret("DivideSides[a*b == 3]").unwrap(), "(a*b)/3 == 1");
    assert_eq!(interpret("DivideSides[2*x == 6]").unwrap(), "x/3 == 1");
  }

  // Multiplying/dividing an equation by a symbolic scalar is guarded by c != 0.
  #[test]
  fn multiply_sides_symbolic_scalar_guarded() {
    assert_eq!(
      interpret("MultiplySides[a == b, c]").unwrap(),
      "Piecewise[{{a*c == b*c, c != 0}}, a == b]"
    );
  }
  #[test]
  fn divide_sides_symbolic_scalar_guarded() {
    assert_eq!(
      interpret("DivideSides[a == b, c]").unwrap(),
      "Piecewise[{{a/c == b/c, c != 0}}, a == b]"
    );
  }
  #[test]
  fn multiply_sides_compound_scalar_guarded() {
    assert_eq!(
      interpret("MultiplySides[a == b, x + 1]").unwrap(),
      "Piecewise[{{a*(1 + x) == b*(1 + x), 1 + x != 0}}, a == b]"
    );
  }
  #[test]
  fn multiply_sides_negative_numeric_no_guard() {
    // A nonzero numeric scalar needs no guard.
    assert_eq!(
      interpret("MultiplySides[x == 2, -3]").unwrap(),
      "-3*x == -6"
    );
  }
  #[test]
  fn divide_sides_negative_numeric_no_guard() {
    assert_eq!(
      interpret("DivideSides[a == b, -2]").unwrap(),
      "-1/2*a == -1/2*b"
    );
  }

  // DayCount
  #[test]
  fn day_count_basic() {
    assert_eq!(
      interpret("DayCount[{2020, 1, 1}, {2020, 12, 31}]").unwrap(),
      "365"
    );
  }
  #[test]
  fn day_count_same_month() {
    assert_eq!(
      interpret("DayCount[{2023, 1, 1}, {2023, 1, 31}]").unwrap(),
      "30"
    );
  }
  #[test]
  fn day_count_weekday() {
    // 3-arg form counts a specific weekday in (start, end].
    assert_eq!(
      interpret("DayCount[{2024, 1, 1}, {2024, 12, 31}, Sunday]").unwrap(),
      "52"
    );
    assert_eq!(
      interpret("DayCount[{2024, 1, 1}, {2024, 1, 15}, Saturday]").unwrap(),
      "2"
    );
    // The earlier endpoint is excluded: Jan 1 2024 is a Monday, not counted.
    assert_eq!(
      interpret("DayCount[{2024, 1, 1}, {2024, 1, 7}, Monday]").unwrap(),
      "0"
    );
    // Symmetric for reversed dates.
    assert_eq!(
      interpret("DayCount[{2024, 1, 8}, {2024, 1, 1}, Monday]").unwrap(),
      "1"
    );
  }

  // ArrayResample
  #[test]
  fn array_resample_downsample() {
    assert_eq!(
      interpret("ArrayResample[{1, 2, 3, 4, 5}, 3]").unwrap(),
      "{1, 3, 5}"
    );
  }
  #[test]
  fn array_resample_upsample() {
    assert_eq!(
      interpret("ArrayResample[{1, 2, 3}, 5]").unwrap(),
      "{1, 3/2, 2, 5/2, 3}"
    );
  }
  #[test]
  fn array_resample_exact() {
    assert_eq!(
      interpret("ArrayResample[{10, 20, 30}, 5]").unwrap(),
      "{10, 15, 20, 25, 30}"
    );
  }

  // IntersectingQ
  #[test]
  fn intersecting_q_true() {
    assert_eq!(
      interpret("IntersectingQ[{1, 2, 3}, {3, 4, 5}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn intersecting_q_false() {
    assert_eq!(
      interpret("IntersectingQ[{1, 2, 3}, {4, 5, 6}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn intersecting_q_empty() {
    assert_eq!(interpret("IntersectingQ[{}, {1}]").unwrap(), "False");
  }
  // IntersectingQ/DisjointQ accept a SameTest -> f option (applied as
  // f[a_elem, b_elem]).
  #[test]
  fn intersecting_disjoint_same_test() {
    assert_eq!(
      interpret("IntersectingQ[{1, 2}, {2, 3}, SameTest -> Equal]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("DisjointQ[{1, 2}, {3, 4}, SameTest -> Equal]").unwrap(),
      "True"
    );
    // Cross-type equality via the test.
    assert_eq!(
      interpret("IntersectingQ[{1.0}, {1}, SameTest -> Equal]").unwrap(),
      "True"
    );
    // The asymmetric Greater test confirms f[a, b] ordering.
    assert_eq!(
      interpret("IntersectingQ[{5}, {3}, SameTest -> Greater]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("IntersectingQ[{3}, {5}, SameTest -> Greater]").unwrap(),
      "False"
    );
  }

  // On associations DisjointQ/IntersectingQ compare the VALUES as sets; either
  // argument may be a list or an association.
  #[test]
  fn intersecting_disjoint_on_associations() {
    assert_eq!(
      interpret("DisjointQ[<|a -> 1, b -> 2|>, <|c -> 3, d -> 4|>]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("IntersectingQ[<|a -> 1, b -> 2|>, <|c -> 2|>]").unwrap(),
      "True"
    );
    // Mixed association/list, compared by value.
    assert_eq!(interpret("DisjointQ[<|a -> 1|>, {2, 3}]").unwrap(), "True");
  }

  // AlternatingFactorial
  #[test]
  fn alternating_factorial_0() {
    assert_eq!(interpret("AlternatingFactorial[0]").unwrap(), "0");
  }
  #[test]
  fn alternating_factorial_1() {
    assert_eq!(interpret("AlternatingFactorial[1]").unwrap(), "1");
  }
  #[test]
  fn alternating_factorial_3() {
    assert_eq!(interpret("AlternatingFactorial[3]").unwrap(), "5");
  }
  #[test]
  fn alternating_factorial_5() {
    assert_eq!(interpret("AlternatingFactorial[5]").unwrap(), "101");
  }
  #[test]
  fn alternating_factorial_10() {
    assert_eq!(interpret("AlternatingFactorial[10]").unwrap(), "3301819");
  }

  // AlphabeticOrder
  #[test]
  fn alphabetic_order_less() {
    assert_eq!(
      interpret("AlphabeticOrder[\"apple\", \"banana\"]").unwrap(),
      "1"
    );
  }
  #[test]
  fn alphabetic_order_greater() {
    assert_eq!(
      interpret("AlphabeticOrder[\"banana\", \"apple\"]").unwrap(),
      "-1"
    );
  }
  #[test]
  fn alphabetic_order_equal() {
    assert_eq!(
      interpret("AlphabeticOrder[\"apple\", \"apple\"]").unwrap(),
      "0"
    );
  }

  // BinaryDistance
  #[test]
  fn binary_distance_same() {
    assert_eq!(
      interpret("BinaryDistance[{1, 0, 1}, {1, 0, 1}]").unwrap(),
      "0"
    );
  }
  #[test]
  fn binary_distance_different() {
    assert_eq!(
      interpret("BinaryDistance[{1, 0, 1, 1}, {1, 1, 0, 1}]").unwrap(),
      "1"
    );
  }

  // SquaresR
  #[test]
  fn squares_r_2_5() {
    assert_eq!(interpret("SquaresR[2, 5]").unwrap(), "8");
  }
  #[test]
  fn squares_r_2_25() {
    assert_eq!(interpret("SquaresR[2, 25]").unwrap(), "12");
  }
  #[test]
  fn squares_r_2_0() {
    assert_eq!(interpret("SquaresR[2, 0]").unwrap(), "1");
  }
  #[test]
  fn squares_r_1_4() {
    assert_eq!(interpret("SquaresR[1, 4]").unwrap(), "2");
  }
  #[test]
  fn squares_r_1_3() {
    assert_eq!(interpret("SquaresR[1, 3]").unwrap(), "0");
  }
  #[test]
  fn squares_r_4_5() {
    assert_eq!(interpret("SquaresR[4, 5]").unwrap(), "48");
  }
  // The expected values follow from the prime factorization: for n = Π p^e,
  // r_2 = 4 Π (e + 1) over p ≡ 1 mod 4 (0 if some p ≡ 3 mod 4 has an odd e),
  // and r_4 and r_8 are products over the p^e of geometric sums in p and p^3.
  #[test]
  fn squares_r_large_n() {
    // 2^12 * 5^12
    assert_eq!(
      interpret("SquaresR[{2, 4, 8}, 10^12]").unwrap(),
      "{52, 7324218744, 18433179722999357768604832300696645424}"
    );
  }
  #[test]
  fn squares_r_large_prime_factors() {
    // 5 * 13 * 17 * 29 * 37 * 41 * 53 * 61
    assert_eq!(
      interpret("SquaresR[{2, 4, 8}, 157163452745]").unwrap(),
      "{1024, 1939015895040, 62655432199259074866103464551485440}"
    );
    // A product of two primes, past 2^53
    assert_eq!(
      interpret("SquaresR[{2, 4, 8}, 999999937 * 1000000009]").unwrap(),
      "{16, 7999999583999995040, \
       15999997408000112752000419935936067023166894909079462720}"
    );
  }
  #[test]
  fn squares_r_matches_a_scan_of_all_divisors() {
    // The same formulas over every d in 1..=n.
    let by_scan = |k: u32, n: i128| -> i128 {
      if n == 0 {
        return 1;
      }
      let divisors = (1..=n as u64)
        .filter(|d| (n as u64).is_multiple_of(*d))
        .map(i128::from);
      match k {
        2 => {
          4 * divisors
            .map(|d| match d % 4 {
              1 => 1,
              3 => -1,
              _ => 0,
            })
            .sum::<i128>()
        }
        4 => 8 * divisors.filter(|d| d % 4 != 0).sum::<i128>(),
        _ => {
          16 * divisors
            .map(|d| {
              if (n + d) % 2 == 0 {
                d.pow(3)
              } else {
                -d.pow(3)
              }
            })
            .sum::<i128>()
        }
      }
    };
    for k in [2, 4, 8] {
      let expected: Vec<String> =
        (0..=10000).map(|n| by_scan(k, n).to_string()).collect();
      assert_eq!(
        interpret(&format!("Table[SquaresR[{k}, n], {{n, 0, 10000}}]"))
          .unwrap(),
        format!("{{{}}}", expected.join(", "))
      );
    }
  }

  // SavitzkyGolayMatrix — least-squares smoothing kernels. Values carry
  // solver float noise, so they are rounded (WL and Woxi round to the same
  // rationals); clean rational kernels are compared directly.
  #[test]
  fn savitzky_golay_1d_kernel() {
    // Radius 2, degree 2: the classic {-3/35, 12/35, 17/35, 12/35, -3/35}.
    assert_eq!(
      interpret("Round[SavitzkyGolayMatrix[{2}, 2], 10^-6]").unwrap(),
      "{-42857/500000, 342857/1000000, 242857/500000, 342857/1000000, \
       -42857/500000}"
    );
    // Degree 0 is a plain moving average.
    assert_eq!(
      interpret("SavitzkyGolayMatrix[{2}, 0]").unwrap(),
      "{0.2, 0.2, 0.2, 0.2, 0.2}"
    );
    // Radius 1, degree 1 is the 3-point average.
    assert_eq!(
      interpret("SavitzkyGolayMatrix[{1}, 1]").unwrap(),
      "{0.3333333333333333, 0.3333333333333333, 0.3333333333333333}"
    );
  }

  #[test]
  fn savitzky_golay_2d_kernel() {
    // The isotropic 2D kernel is the outer product of the 1D kernel with
    // itself; the center entry is (17/35)^2.
    assert_eq!(
      interpret("Round[SavitzkyGolayMatrix[2, 2][[3, 3]], 10^-6]").unwrap(),
      "117959/500000"
    );
    // Anisotropic degree-0 kernel over a 3x3 window is uniform 1/9.
    assert_eq!(
      interpret("Round[SavitzkyGolayMatrix[{1, 1}, {0, 0}][[2, 2]], 10^-6]")
        .unwrap(),
      "111111/1000000"
    );
  }

  // HankelMatrix
  #[test]
  fn hankel_matrix_basic() {
    assert_eq!(
      interpret("HankelMatrix[{1, 2, 3}]").unwrap(),
      "{{1, 2, 3}, {2, 3, 0}, {3, 0, 0}}"
    );
  }
  #[test]
  fn hankel_matrix_two_args() {
    assert_eq!(
      interpret("HankelMatrix[{1, 2, 3}, {3, 4, 5}]").unwrap(),
      "{{1, 2, 3}, {2, 3, 4}, {3, 4, 5}}"
    );
  }
  #[test]
  fn hankel_matrix_integer_n() {
    // HankelMatrix[n] gives the n×n integer Hankel matrix whose first
    // row/column are 1..n and lower-right triangle zero.
    assert_eq!(
      interpret("HankelMatrix[4]").unwrap(),
      "{{1, 2, 3, 4}, {2, 3, 4, 0}, {3, 4, 0, 0}, {4, 0, 0, 0}}"
    );
  }
  #[test]
  fn hankel_matrix_integer_one() {
    assert_eq!(interpret("HankelMatrix[1]").unwrap(), "{{1}}");
  }
  #[test]
  fn hankel_matrix_integer_three() {
    assert_eq!(
      interpret("HankelMatrix[3]").unwrap(),
      "{{1, 2, 3}, {2, 3, 0}, {3, 0, 0}}"
    );
  }

  // HadamardMatrix
  #[test]
  fn hadamard_matrix_2() {
    assert_eq!(
      interpret("HadamardMatrix[2]").unwrap(),
      "{{1/Sqrt[2], 1/Sqrt[2]}, {1/Sqrt[2], -(1/Sqrt[2])}}"
    );
  }
  #[test]
  fn hadamard_matrix_4() {
    assert_eq!(
      interpret("HadamardMatrix[4]").unwrap(),
      "{{1/2, 1/2, 1/2, 1/2}, {1/2, 1/2, -1/2, -1/2}, {1/2, -1/2, -1/2, 1/2}, {1/2, -1/2, 1/2, -1/2}}"
    );
  }

  // PrimitiveRootList
  #[test]
  fn primitive_root_list_7() {
    assert_eq!(interpret("PrimitiveRootList[7]").unwrap(), "{3, 5}");
  }
  #[test]
  fn primitive_root_list_13() {
    assert_eq!(interpret("PrimitiveRootList[13]").unwrap(), "{2, 6, 7, 11}");
  }

  // DMSList (inverse of FromDMS)
  #[test]
  fn dms_list_basic() {
    assert_eq!(interpret("DMSList[72803/1800]").unwrap(), "{40, 26, 46}");
  }
  #[test]
  fn dms_list_from_triple_with_negative_minutes() {
    // wolframscript: DMSList[{11, -30, 5.}] = {10, 30, 4.999999999997584}.
    assert_eq!(
      interpret("DMSList[{11, -30, 5.}]").unwrap(),
      "{10, 30, 4.999999999997584}"
    );
  }
  // A machine number, an angle Quantity and a DMS string (with symbols or
  // d/m/s letters) all convert; FromDMS reads the strings too.
  #[test]
  fn dms_list_from_real_quantity_and_string() {
    assert_eq!(
      interpret(
        "{DMSList[14.853343960298783], DMSList[-14.853343960298783], \
         DMSList[0.5], DMSList[Quantity[14.5, \"AngularDegrees\"]], \
         DMSList[Quantity[Pi/6, \"Radians\"]], DMSList[\"14d51m12s\"], \
         FromDMS[\"14d51m12s\"]} // InputForm"
      )
      .unwrap(),
      "InputForm[{{14, 51, 12.038257075620038}, \
       {-14, -51, -12.038257075620038}, {0, 30, 0.}, {14, 30, 0.}, \
       {30, 0, 0}, {14, 51, 12}, 1114/75}]"
    );
  }
  #[test]
  fn dms_list_from_integer_triple() {
    // All-integer input → all-integer output, normalized via rationals.
    assert_eq!(interpret("DMSList[{10, 30, 5}]").unwrap(), "{10, 30, 5}");
  }
  #[test]
  fn dms_list_from_rational_triple() {
    assert_eq!(interpret("DMSList[{1, 2, 1/2}]").unwrap(), "{1, 2, 1/2}");
  }
  #[test]
  fn dms_list_from_negative_triple() {
    // wolframscript: DMSList[{-10, -30, -5.}] = {-10, -30, -4.999999999997584}.
    assert_eq!(
      interpret("DMSList[{-10, -30, -5.}]").unwrap(),
      "{-10, -30, -4.999999999997584}"
    );
  }

  // WordCount
  #[test]
  fn word_count_basic() {
    assert_eq!(
      interpret("WordCount[\"hello world foo bar\"]").unwrap(),
      "4"
    );
  }
  #[test]
  fn word_count_empty() {
    assert_eq!(interpret("WordCount[\"\"]").unwrap(), "0");
  }

  // CenterArray
  #[test]
  fn center_array_basic() {
    assert_eq!(
      interpret("CenterArray[{a, b, c}, 7]").unwrap(),
      "{0, 0, a, b, c, 0, 0}"
    );
  }
  #[test]
  fn center_array_smaller() {
    assert_eq!(interpret("CenterArray[{a, b, c}, 2]").unwrap(), "{b, c}");
  }

  // ScalingMatrix
  #[test]
  fn scaling_matrix_2d() {
    assert_eq!(
      interpret("ScalingMatrix[{2, 3}]").unwrap(),
      "{{2, 0}, {0, 3}}"
    );
  }
  #[test]
  fn scaling_matrix_3d() {
    assert_eq!(
      interpret("ScalingMatrix[{1, 2, 3}]").unwrap(),
      "{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}"
    );
  }
  // ScalingMatrix[s, v] scales by s along v and fixes the complement.
  #[test]
  fn scaling_matrix_directional() {
    // Along an axis it reduces to a single scaled diagonal entry.
    assert_eq!(
      interpret("ScalingMatrix[2, {1, 0}]").unwrap(),
      "{{2, 0}, {0, 1}}"
    );
    assert_eq!(
      interpret("ScalingMatrix[2, {0, 0, 1}]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 2}}"
    );
    // Along a diagonal direction the off-diagonal terms appear.
    assert_eq!(
      interpret("ScalingMatrix[3, {1, 1}]").unwrap(),
      "{{2, 1}, {1, 2}}"
    );
    // A non-unit direction keeps exact rationals.
    assert_eq!(
      interpret("ScalingMatrix[2, {3, 4}]").unwrap(),
      "{{34/25, 12/25}, {12/25, 41/25}}"
    );
    // A symbolic factor is preserved.
    assert_eq!(
      interpret("ScalingMatrix[s, {1, 0}]").unwrap(),
      "{{s, 0}, {0, 1}}"
    );
  }

  // ReverseSortBy
  #[test]
  fn reverse_sort_by_basic() {
    assert_eq!(
      interpret("ReverseSortBy[{3, 1, 2, 5, 4}, Identity]").unwrap(),
      "{5, 4, 3, 2, 1}"
    );
  }

  // ReverseSortBy[list, f] == Reverse[SortBy[list, f]], so equal keys are
  // reversed too (regression: ties used to keep their original order).
  #[test]
  fn reverse_sort_by_reverses_ties() {
    assert_eq!(
      interpret("ReverseSortBy[{1, 3, 2, 4}, EvenQ]").unwrap(),
      "{4, 2, 3, 1}"
    );
  }

  // A list of functions gives a lexicographic multi-criteria reverse sort.
  #[test]
  fn reverse_sort_by_multiple_criteria() {
    assert_eq!(
      interpret("ReverseSortBy[{1, 2, 3, 4}, {Mod[#, 2] &, # &}]").unwrap(),
      "{3, 1, 4, 2}"
    );
  }

  // ReverseSortBy[list, f, p] reverses the order p puts the keys in.
  #[test]
  fn reverse_sort_by_with_ordering_function() {
    assert_eq!(
      interpret("ReverseSortBy[{{1, 2}, {3, 1}, {2, 5}}, Last, Greater]")
        .unwrap(),
      "{{3, 1}, {1, 2}, {2, 5}}"
    );
    assert_eq!(
      interpret("ReverseSortBy[{1, 2, 3}, Identity, Greater]").unwrap(),
      "{1, 2, 3}"
    );
  }

  // CorrelationDistance
  #[test]
  fn correlation_distance_perfect() {
    assert_eq!(
      interpret("CorrelationDistance[{1, 2, 3}, {2, 4, 6}]").unwrap(),
      "0"
    );
  }

  // PowerModList
  #[test]
  fn power_mod_list_basic() {
    assert_eq!(
      // PowerModList[a, n, m] finds all x in {0,...,m-1} such that x^n ≡ a (mod m)
      interpret("PowerModList[2, 5, 7]").unwrap(),
      "{4}"
    );
  }
  #[test]
  fn power_mod_list_3() {
    assert_eq!(interpret("PowerModList[3, 4, 5]").unwrap(), "{1}");
  }

  // Antisymmetric
  #[test]
  fn antisymmetric_basic() {
    assert_eq!(
      interpret("Antisymmetric[{1, 2}]").unwrap(),
      "Antisymmetric[{1, 2}]"
    );
  }
  #[test]
  fn antisymmetric_three_indices() {
    assert_eq!(
      interpret("Antisymmetric[{1, 2, 3}]").unwrap(),
      "Antisymmetric[{1, 2, 3}]"
    );
  }
  #[test]
  fn antisymmetric_no_args() {
    assert_eq!(interpret("Antisymmetric[]").unwrap(), "Antisymmetric[]");
  }
  #[test]
  fn antisymmetric_single_arg() {
    assert_eq!(interpret("Antisymmetric[1]").unwrap(), "Antisymmetric[1]");
  }
  #[test]
  fn antisymmetric_two_args() {
    assert_eq!(
      interpret("Antisymmetric[{1, 2}, x]").unwrap(),
      "Antisymmetric[{1, 2}, x]"
    );
  }

  // AntisymmetricMatrixQ
  #[test]
  fn antisymmetric_matrix_q_true() {
    assert_eq!(
      interpret("AntisymmetricMatrixQ[{{0, 1, -2}, {-1, 0, 3}, {2, -3, 0}}]")
        .unwrap(),
      "True"
    );
  }
  #[test]
  fn antisymmetric_matrix_q_false() {
    assert_eq!(
      interpret("AntisymmetricMatrixQ[{{1, 2}, {3, 4}}]").unwrap(),
      "False"
    );
  }

  // ShearingMatrix
  #[test]
  fn shearing_matrix_2d() {
    assert_eq!(
      interpret("ShearingMatrix[2, {1, 0}, {0, 1}]").unwrap(),
      "{{1, Tan[2]}, {0, 1}}"
    );
  }

  #[test]
  fn shearing_matrix_normalizes_direction() {
    // The shear direction v is normalized: a scaled v gives the same matrix.
    // wolframscript: ShearingMatrix[t, {2, 0}, {0, 1}] -> {{1, Tan[t]}, {0, 1}}
    assert_eq!(
      interpret("ShearingMatrix[t, {2, 0}, {0, 1}]").unwrap(),
      "{{1, Tan[t]}, {0, 1}}"
    );
    // v is also projected onto the plane normal to n before normalizing:
    // {3, 4} projected off {0, 5} becomes {3, 0} -> {1, 0}.
    assert_eq!(
      interpret("ShearingMatrix[t, {3, 4}, {0, 5}]").unwrap(),
      "{{1, Tan[t]}, {0, 1}}"
    );
  }

  #[test]
  fn shearing_matrix_non_axis_aligned() {
    // Both v and n non-axis-aligned; entries appear over a common denominator.
    // wolframscript: ShearingMatrix[t, {1, 1}, {1, -1}]
    //   -> {{(2 + Tan[t])/2, -Tan[t]/2}, {Tan[t]/2, (2 - Tan[t])/2}}
    assert_eq!(
      interpret("ShearingMatrix[t, {1, 1}, {1, -1}]").unwrap(),
      "{{(2 + Tan[t])/2, -1/2*Tan[t]}, {Tan[t]/2, (2 - Tan[t])/2}}"
    );
  }

  #[test]
  fn shearing_matrix_3d_irrational() {
    // Normalization can leave an irrational (non-canceling) factor.
    // wolframscript: ShearingMatrix[t, {1, 2, 0}, {0, 0, 3}]
    //   -> {{1, 0, Tan[t]/Sqrt[5]}, {0, 1, (2 Tan[t])/Sqrt[5]}, {0, 0, 1}}
    assert_eq!(
      interpret("ShearingMatrix[t, {1, 2, 0}, {0, 0, 3}]").unwrap(),
      "{{1, 0, Tan[t]/Sqrt[5]}, {0, 1, (2*Tan[t])/Sqrt[5]}, {0, 0, 1}}"
    );
  }

  #[test]
  fn shearing_matrix_zero_projection() {
    // When v is parallel to n the projection vanishes; wolframscript emits
    // ShearingMatrix::proj and returns the expression unevaluated.
    assert_eq!(
      interpret("ShearingMatrix[t, {1, 0}, {1, 0}]").unwrap(),
      "ShearingMatrix[t, {1, 0}, {1, 0}]"
    );
  }

  // DiagonalMatrixQ
  #[test]
  fn diagonal_matrix_q_true() {
    assert_eq!(
      interpret("DiagonalMatrixQ[{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn diagonal_matrix_q_false() {
    assert_eq!(
      interpret("DiagonalMatrixQ[{{1, 2}, {0, 3}}]").unwrap(),
      "False"
    );
  }
  // DiagonalMatrixQ[m, k] — nonzeros allowed only on the k-th diagonal.
  #[test]
  fn diagonal_matrix_q_band_offset() {
    // Superdiagonal (k = 1).
    assert_eq!(
      interpret("DiagonalMatrixQ[{{0, 1, 0}, {0, 0, 1}, {0, 0, 0}}, 1]")
        .unwrap(),
      "True"
    );
    // A main-diagonal matrix is not 1-banded.
    assert_eq!(
      interpret("DiagonalMatrixQ[{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}, 1]")
        .unwrap(),
      "False"
    );
    // Subdiagonal (k = -1).
    assert_eq!(
      interpret("DiagonalMatrixQ[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, -1]")
        .unwrap(),
      "True"
    );
    // Symbolic nonzeros on the k-th diagonal are allowed.
    assert_eq!(
      interpret("DiagonalMatrixQ[{{0, a, 0}, {0, 0, b}, {0, 0, 0}}, 1]")
        .unwrap(),
      "True"
    );
    // A band beyond the matrix means every entry must be zero.
    assert_eq!(
      interpret("DiagonalMatrixQ[{{1, 2}, {3, 4}}, 5]").unwrap(),
      "False"
    );
  }
  // Regression: rectangular (non-square) matrices are accepted.
  #[test]
  fn diagonal_matrix_q_rectangular() {
    assert_eq!(
      interpret("DiagonalMatrixQ[{{1, 0, 0}, {0, 2, 0}}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("DiagonalMatrixQ[{{0, 1, 0}, {0, 0, 2}}, 1]").unwrap(),
      "True"
    );
  }

  // UpperTriangularMatrixQ
  #[test]
  fn upper_triangular_q_true() {
    assert_eq!(
      interpret("UpperTriangularMatrixQ[{{1, 2, 3}, {0, 4, 5}, {0, 0, 6}}]")
        .unwrap(),
      "True"
    );
  }
  #[test]
  fn upper_triangular_q_false() {
    assert_eq!(
      interpret("UpperTriangularMatrixQ[{{1, 2}, {3, 4}}]").unwrap(),
      "False"
    );
  }

  // LowerTriangularMatrixQ
  #[test]
  fn lower_triangular_q_true() {
    assert_eq!(
      interpret("LowerTriangularMatrixQ[{{1, 0, 0}, {2, 3, 0}, {4, 5, 6}}]")
        .unwrap(),
      "True"
    );
  }
  #[test]
  fn lower_triangular_q_false() {
    assert_eq!(
      interpret("LowerTriangularMatrixQ[{{1, 2}, {3, 4}}]").unwrap(),
      "False"
    );
  }

  // Non-matrix arguments (scalar, symbol, vector) answer False rather than
  // staying unevaluated, matching wolframscript.
  #[test]
  fn diagonal_matrix_q_non_matrix() {
    assert_eq!(interpret("DiagonalMatrixQ[5]").unwrap(), "False");
    assert_eq!(interpret("DiagonalMatrixQ[x]").unwrap(), "False");
    assert_eq!(interpret("DiagonalMatrixQ[{1, 2, 3}]").unwrap(), "False");
  }
  #[test]
  fn upper_triangular_q_non_matrix() {
    assert_eq!(interpret("UpperTriangularMatrixQ[5]").unwrap(), "False");
    assert_eq!(interpret("UpperTriangularMatrixQ[x]").unwrap(), "False");
    assert_eq!(
      interpret("UpperTriangularMatrixQ[{1, 2}]").unwrap(),
      "False"
    );
  }
  #[test]
  fn lower_triangular_q_non_matrix() {
    assert_eq!(interpret("LowerTriangularMatrixQ[5]").unwrap(), "False");
    assert_eq!(
      interpret("LowerTriangularMatrixQ[{1, 2}]").unwrap(),
      "False"
    );
  }

  // KroneckerSymbol
  #[test]
  fn kronecker_symbol_basic() {
    assert_eq!(interpret("KroneckerSymbol[2, 7]").unwrap(), "1");
  }
  #[test]
  fn kronecker_symbol_neg() {
    assert_eq!(interpret("KroneckerSymbol[3, 7]").unwrap(), "-1");
  }
  #[test]
  fn kronecker_symbol_zero() {
    assert_eq!(interpret("KroneckerSymbol[7, 7]").unwrap(), "0");
  }
  // KroneckerSymbol is Listable (threads over either argument).
  #[test]
  fn kronecker_symbol_threads() {
    assert_eq!(interpret("KroneckerSymbol[{1, 2}, 5]").unwrap(), "{1, -1}");
    assert_eq!(
      interpret("KroneckerSymbol[2, {3, 5, 7}]").unwrap(),
      "{-1, -1, 1}"
    );
  }
  // NextPrime is Listable.
  #[test]
  fn next_prime_threads() {
    assert_eq!(interpret("NextPrime[{10, 20}]").unwrap(), "{11, 23}");
    assert_eq!(interpret("NextPrime[{10, 20}, 2]").unwrap(), "{13, 29}");
    assert_eq!(interpret("NextPrime[10, {1, 2}]").unwrap(), "{11, 13}");
  }

  // NormalizedSquaredEuclideanDistance
  #[test]
  fn normalized_sqeuclidean_same() {
    assert_eq!(
      interpret("NormalizedSquaredEuclideanDistance[{1, 2, 3}, {1, 2, 3}]")
        .unwrap(),
      "0"
    );
  }

  // CrossMatrix is the n-dimensional "cross" structuring element: each numeric
  // entry of {r1, …, rn} is a radius, giving a (2ri+1) extent per dimension,
  // and a cell is 1 when at most one coordinate differs from the center.
  #[test]
  fn cross_matrix_basic() {
    // Radii {1, 0, 0}: a 3x1x1 column of ones.
    assert_eq!(
      interpret("CrossMatrix[{1, 0, 0}]").unwrap(),
      "{{{1}}, {{1}}, {{1}}}"
    );
  }
  #[test]
  fn cross_matrix_unit_y() {
    // Radii {0, 1, 0}: a 1x3x1 row of ones.
    assert_eq!(
      interpret("CrossMatrix[{0, 1, 0}]").unwrap(),
      "{{{1}, {1}, {1}}}"
    );
  }
  #[test]
  fn cross_matrix_general_numeric() {
    // A 2D cross radius {1, 1}.
    assert_eq!(
      interpret("CrossMatrix[{1, 1}]").unwrap(),
      "{{0, 1, 0}, {1, 1, 1}, {0, 1, 0}}"
    );
  }
  #[test]
  fn cross_matrix_symbolic_unevaluated() {
    // Symbolic arguments return unevaluated (matches Wolfram behavior)
    assert_eq!(
      interpret("CrossMatrix[{a, b, c}]").unwrap(),
      "CrossMatrix[{a, b, c}]"
    );
  }

  // FourierMatrix
  #[test]
  fn fourier_matrix_1() {
    assert_eq!(interpret("FourierMatrix[1]").unwrap(), "{{1}}");
  }
  #[test]
  fn fourier_matrix_2() {
    assert_eq!(
      interpret("FourierMatrix[2]").unwrap(),
      "{{1/Sqrt[2], 1/Sqrt[2]}, {1/Sqrt[2], -(1/Sqrt[2])}}"
    );
  }
  #[test]
  fn fourier_matrix_4_dimensions() {
    // For n = 4 a 4x4 matrix should be materialized.
    let result = interpret("Dimensions[FourierMatrix[4]]").unwrap();
    assert_eq!(result, "{4, 4}");
  }
  #[test]
  fn fourier_matrix_large_does_not_materialize() {
    // wolframscript: FourierMatrix[800] is too large to materialize and
    // is returned as a `FourierMatrix[StructuredArray\`StructuredData[...]]`
    // placeholder. Woxi must not time out by trying to enumerate 640k
    // symbolic entries; it leaves the call unevaluated instead.
    let result = interpret("Head[FourierMatrix[800]]").unwrap();
    assert_eq!(result, "FourierMatrix");
  }
  #[test]
  fn fourier_matrix_boundary_materializes() {
    // n = 100 is well below the materialization threshold and must
    // produce a concrete 100×100 list.
    assert_eq!(
      interpret("Dimensions[FourierMatrix[100]]").unwrap(),
      "{100, 100}"
    );
  }

  // Symmetrize: wolframscript returns SymmetrizedArray with the upper
  // triangle of (M + M^T)/2.
  #[test]
  fn symmetrize_symmetric() {
    assert_eq!(
      interpret("Symmetrize[{{1, 2}, {2, 3}}]").unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 2, {2, 2} -> 3}, Symmetric[{1, 2}]}]]"
    );
  }
  #[test]
  fn symmetrize_asymmetric() {
    assert_eq!(
      interpret("Symmetrize[{{1, 2}, {4, 3}}]").unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{{1, 1} -> 1, {1, 2} -> 3, {2, 2} -> 3}, Symmetric[{1, 2}]}]]"
    );
  }
  // Antisymmetric stores only the strictly-increasing positions, since a
  // repeated index forces the entry to zero, and drops the entries that come
  // out zero anyway.
  #[test]
  fn symmetrize_antisymmetric() {
    assert_eq!(
      interpret("Symmetrize[{{1, 2}, {3, 4}}, Antisymmetric[{1, 2}]]").unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, \
       {{{1, 2} -> -1/2}, Antisymmetric[{1, 2}]}]]"
    );
    assert_eq!(
      interpret("Symmetrize[{{a, b}, {c, d}}, Antisymmetric[{1, 2}]]").unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, \
       {{{1, 2} -> (b - c)/2}, Antisymmetric[{1, 2}]}]]"
    );
    // A symmetric input has no antisymmetric part left.
    assert_eq!(
      interpret("Symmetrize[{{1, 2}, {2, 1}}, Antisymmetric[{1, 2}]]").unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, \
       {{}, Antisymmetric[{1, 2}]}]]"
    );
  }
  // Hermitian conjugates the entry reached by an odd permutation, so the
  // diagonal keeps its real part.
  #[test]
  fn symmetrize_hermitian() {
    assert_eq!(
      interpret("Symmetrize[{{1, 2 + I}, {4 - I, 3}}, Hermitian[{1, 2}]]")
        .unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, \
       {{{1, 1} -> 1, {1, 2} -> 3 + I, {2, 2} -> 3}, Hermitian[{1, 2}]}]]"
    );
  }
  // ZeroSymmetric keeps nothing, and prints an empty symmetry tag.
  #[test]
  fn symmetrize_zero_symmetric() {
    assert_eq!(
      interpret("Symmetrize[{{a, b}, {c, d}}, ZeroSymmetric[{1, 2}]]").unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, {{}, {}}]]"
    );
  }
  // A symmetry over a single slot is the trivial group: every position is
  // canonical and the tag is empty. A rank-1 array defaults to that.
  #[test]
  fn symmetrize_trivial_symmetry() {
    assert_eq!(
      interpret("Symmetrize[{1, 2, 3}]").unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{3}, \
       {{{1} -> 1, {2} -> 2, {3} -> 3}, {}}]]"
    );
    assert_eq!(
      interpret("Symmetrize[{{a, b}, {c, d}}, Symmetric[{1}]]").unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{2, 2}, \
       {{{1, 1} -> a, {1, 2} -> b, {2, 1} -> c, {2, 2} -> d}, {}}]]"
    );
    // A scalar has no slots to permute.
    assert_eq!(interpret("Symmetrize[5]").unwrap(), "5");
  }
  // The default symmetry covers every slot, so a rank-3 array averages over
  // all six permutations — but each *distinct* term counts once, which is why
  // the repeated-index entries are divided by 3 rather than by 6.
  #[test]
  fn symmetrize_higher_rank() {
    assert_eq!(
      interpret("Symmetrize[Array[a, {2, 2, 2}]]").unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{2, 2, 2}, \
       {{{1, 1, 1} -> a[1, 1, 1], \
       {1, 1, 2} -> (a[1, 1, 2] + a[1, 2, 1] + a[2, 1, 1])/3, \
       {1, 2, 2} -> (a[1, 2, 2] + a[2, 1, 2] + a[2, 2, 1])/3, \
       {2, 2, 2} -> a[2, 2, 2]}, Symmetric[{1, 2, 3}]}]]"
    );
    // The signs of a rank-3 antisymmetrization.
    assert_eq!(
      interpret("Symmetrize[Array[a, {3, 3, 3}], Antisymmetric[{1, 2, 3}]]")
        .unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{3, 3, 3}, \
       {{{1, 2, 3} -> (a[1, 2, 3] - a[1, 3, 2] - a[2, 1, 3] + a[2, 3, 1] \
       + a[3, 1, 2] - a[3, 2, 1])/6}, Antisymmetric[{1, 2, 3}]}]]"
    );
    // The symmetrized slots need not be adjacent, and the untouched slot may
    // have a different length.
    assert_eq!(
      interpret("Symmetrize[Array[a, {2, 3, 2}], Symmetric[{1, 3}]]").unwrap(),
      "SymmetrizedArray[StructuredArray`StructuredData[{2, 3, 2}, \
       {{{1, 1, 1} -> a[1, 1, 1], \
       {1, 1, 2} -> (a[1, 1, 2] + a[2, 1, 1])/2, \
       {1, 2, 1} -> a[1, 2, 1], \
       {1, 2, 2} -> (a[1, 2, 2] + a[2, 2, 1])/2, \
       {1, 3, 1} -> a[1, 3, 1], \
       {1, 3, 2} -> (a[1, 3, 2] + a[2, 3, 1])/2, \
       {2, 1, 2} -> a[2, 1, 2], \
       {2, 2, 2} -> a[2, 2, 2], \
       {2, 3, 2} -> a[2, 3, 2]}, Symmetric[{1, 3}]}]]"
    );
  }
  // Normal expands the stored canonical entries over their orbits, negating or
  // conjugating where the permutation that reaches the position is odd, and
  // fills the rest with 0. Dimensions and ArrayRules read the same dense form.
  #[test]
  fn symmetrized_array_normal_dimensions_array_rules() {
    assert_eq!(
      interpret("Normal[Symmetrize[{{a, b}, {c, d}}]]").unwrap(),
      "{{a, (b + c)/2}, {(b + c)/2, d}}"
    );
    assert_eq!(
      interpret("Normal[Symmetrize[{{1, 2}, {3, 4}}, Antisymmetric[{1, 2}]]]")
        .unwrap(),
      "{{0, -1/2}, {1/2, 0}}"
    );
    assert_eq!(
      interpret(
        "Normal[Symmetrize[{{1, 2 + I}, {4 - I, 3}}, Hermitian[{1, 2}]]]"
      )
      .unwrap(),
      "{{1, 3 + I}, {3 - I, 3}}"
    );
    assert_eq!(
      interpret("Normal[Symmetrize[{{a, b}, {c, d}}, ZeroSymmetric[{1, 2}]]]")
        .unwrap(),
      "{{0, 0}, {0, 0}}"
    );
    assert_eq!(
      interpret("Dimensions[Symmetrize[Array[a, {2, 2, 2}]]]").unwrap(),
      "{2, 2, 2}"
    );
    assert_eq!(
      interpret(
        "ArrayRules[Symmetrize[{{1, 2}, {3, 4}}, Antisymmetric[{1, 2}]]]"
      )
      .unwrap(),
      "{{1, 2} -> -1/2, {2, 1} -> 1/2, {_, _} -> 0}"
    );
    assert_eq!(
      interpret(
        "ArrayRules[Symmetrize[{{a, b}, {c, d}}, ZeroSymmetric[{1, 2}]]]"
      )
      .unwrap(),
      "{{_, _} -> 0}"
    );
  }
  // A symmetry that cannot apply to the array is refused with the message
  // wolframscript emits, leaving the call unevaluated.
  #[test]
  fn symmetrize_invalid_symmetry() {
    let r = interpret_with_stdout(
      "Symmetrize[{{1, 2, 3}, {4, 5, 6}}, Symmetric[{1, 2}]]",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "Symmetrize[{{1, 2, 3}, {4, 5, 6}}, Symmetric[{1, 2}]]"
    );
    assert!(
      r.warnings.iter().any(|w| w
        == "Symmetrize::symmcomp: Symmetry specification Symmetric[{1, 2}] \
            is incompatible with expression {2, 3}."),
      "expected symmcomp message, got {:?}",
      r.warnings
    );
    let r = interpret_with_stdout(
      "Symmetrize[{{a, b}, {c, d}}, Symmetric[{1, 2, 3}]]",
    )
    .unwrap();
    assert!(
      r.warnings.iter().any(|w| w
        == "Symmetrize::symmrank: Symmetry specification moves index 3 \
            beyond tensor rank 2."),
      "expected symmrank message, got {:?}",
      r.warnings
    );
    let r = interpret_with_stdout("Symmetrize[{{a, b}, {c, d}}, foo]").unwrap();
    assert!(
      r.warnings
        .iter()
        .any(|w| w == "Symmetrize::symm: Invalid symmetry specification foo."),
      "expected symm message, got {:?}",
      r.warnings
    );
    // A repeated slot is not a permutation group.
    let r =
      interpret_with_stdout("Symmetrize[{{a, b}, {c, d}}, Symmetric[{1, 1}]]")
        .unwrap();
    assert!(
      r.warnings.iter().any(|w| w
        == "Symmetrize::symm: Invalid symmetry specification \
            Symmetric[{1, 1}]."),
      "expected symm message, got {:?}",
      r.warnings
    );
  }

  // DisjointQ
  #[test]
  fn disjoint_q_true() {
    assert_eq!(
      interpret("DisjointQ[{1, 2, 3}, {4, 5, 6}]").unwrap(),
      "True"
    );
  }
  #[test]
  fn disjoint_q_false() {
    assert_eq!(
      interpret("DisjointQ[{1, 2, 3}, {3, 4, 5}]").unwrap(),
      "False"
    );
  }

  // CoordinateBoundsArray
  #[test]
  fn coordinate_bounds_array_basic() {
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 1}, {0, 2}}]").unwrap(),
      "{{{0, 0}, {0, 1}, {0, 2}}, {{1, 0}, {1, 1}, {1, 2}}}"
    );
  }
  #[test]
  fn coordinate_bounds_array_with_step() {
    // CoordinateBoundsArray with step size 1
    assert_eq!(
      interpret("CoordinateBoundsArray[{{0, 3}}, 1]").unwrap(),
      "{{0}, {1}, {2}, {3}}"
    );
  }

  // FindPermutation
  #[test]
  fn find_permutation_basic() {
    assert_eq!(
      interpret("FindPermutation[{a, b, c}, {b, c, a}]").unwrap(),
      "Cycles[{{1, 3, 2}}]"
    );
  }
  #[test]
  fn find_permutation_identity() {
    assert_eq!(
      interpret("FindPermutation[{a, b, c}, {a, b, c}]").unwrap(),
      "Cycles[{}]"
    );
  }

  #[test]
  fn find_permutation_custom_head() {
    // FindPermutation accepts any matching head, not just List.
    assert_eq!(
      interpret("FindPermutation[head[a, c, d, e, b], head[c, a, b, d, e]]")
        .unwrap(),
      "Cycles[{{1, 2}, {3, 4, 5}}]"
    );
  }

  #[test]
  fn find_permutation_mixed_heads_unevaluated() {
    // Different heads should remain unevaluated.
    assert_eq!(
      interpret("FindPermutation[head[a, b], List[a, b]]").unwrap(),
      "FindPermutation[head[a, b], {a, b}]"
    );
  }

  // One-argument form: FindPermutation[list] = FindPermutation[Sort[list], list].
  #[test]
  fn find_permutation_single_argument() {
    assert_eq!(
      interpret("FindPermutation[{c, a, b}]").unwrap(),
      "Cycles[{{1, 2, 3}}]"
    );
    assert_eq!(
      interpret("FindPermutation[{b, c, a}]").unwrap(),
      "Cycles[{{1, 3, 2}}]"
    );
    // An already-sorted list gives the identity permutation.
    assert_eq!(
      interpret("FindPermutation[{1, 2, 3}]").unwrap(),
      "Cycles[{}]"
    );
  }

  // KeyMemberQ
  #[test]
  fn key_member_q_true() {
    assert_eq!(
      interpret("KeyMemberQ[<|\"a\" -> 1, \"b\" -> 2|>, \"a\"]").unwrap(),
      "True"
    );
  }
  #[test]
  fn key_member_q_false() {
    assert_eq!(
      interpret("KeyMemberQ[<|\"a\" -> 1, \"b\" -> 2|>, \"c\"]").unwrap(),
      "False"
    );
  }

  // PermutationOrder
  #[test]
  fn permutation_order_identity() {
    assert_eq!(interpret("PermutationOrder[{1, 2, 3}]").unwrap(), "1");
  }
  #[test]
  fn permutation_order_swap() {
    assert_eq!(interpret("PermutationOrder[{2, 1, 3}]").unwrap(), "2");
  }
  #[test]
  fn permutation_order_cycle3() {
    assert_eq!(interpret("PermutationOrder[{2, 3, 1}]").unwrap(), "3");
  }

  // PermutationPower
  #[test]
  fn permutation_power_identity() {
    assert_eq!(
      interpret("PermutationPower[{2, 3, 1}, 3]").unwrap(),
      "{1, 2, 3}"
    );
  }
  #[test]
  fn permutation_power_square() {
    assert_eq!(
      interpret("PermutationPower[{2, 3, 1}, 2]").unwrap(),
      "{3, 1, 2}"
    );
  }

  // PermutationProduct (multi-arg cycle composition)
  #[test]
  fn permutation_product_two_swaps() {
    // Apply Cycles[{{1,2}}] first then Cycles[{{2,3}}].
    assert_eq!(
      interpret("PermutationProduct[Cycles[{{1, 2}}], Cycles[{{2, 3}}]]")
        .unwrap(),
      "Cycles[{{1, 3, 2}}]"
    );
  }

  #[test]
  fn permutation_product_three_swaps() {
    assert_eq!(
      interpret(
        "PermutationProduct[Cycles[{{1, 2}}], Cycles[{{2, 3}}], \
         Cycles[{{3, 4}}]]"
      )
      .unwrap(),
      "Cycles[{{1, 4, 3, 2}}]"
    );
  }

  #[test]
  fn permutation_product_identity_via_self_inverse() {
    // Two copies of the same swap cancel to the identity.
    assert_eq!(
      interpret("PermutationProduct[Cycles[{{1, 2}}], Cycles[{{1, 2}}]]")
        .unwrap(),
      "Cycles[{}]"
    );
  }

  #[test]
  fn permutation_product_with_identity_cycle() {
    // Cycles[{}] is the identity.
    assert_eq!(
      interpret("PermutationProduct[Cycles[{}], Cycles[{{1, 2}}]]").unwrap(),
      "Cycles[{{1, 2}}]"
    );
  }

  #[test]
  fn permutation_product_empty_is_identity() {
    assert_eq!(interpret("PermutationProduct[]").unwrap(), "Cycles[{}]");
  }

  #[test]
  fn permutation_product_disjoint_then_merge() {
    // Cycles[{{1,2,3},{4,5}}] · Cycles[{{1,4}}].
    assert_eq!(
      interpret(
        "PermutationProduct[Cycles[{{1, 2, 3}, {4, 5}}], Cycles[{{1, 4}}]]"
      )
      .unwrap(),
      "Cycles[{{1, 2, 3, 4, 5}}]"
    );
  }

  // PermutationProduct with permutation-list (image-list) arguments composes
  // left to right and returns a permutation list: result[i] = p2[p1[i]].
  #[test]
  fn permutation_product_lists_basic() {
    assert_eq!(
      interpret("PermutationProduct[{2, 1, 3}, {1, 3, 2}]").unwrap(),
      "{3, 1, 2}"
    );
  }

  #[test]
  fn permutation_product_lists_three_cycle_cubed_is_identity() {
    assert_eq!(
      interpret("PermutationProduct[{2, 3, 1}, {2, 3, 1}, {2, 3, 1}]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn permutation_product_lists_length_four() {
    assert_eq!(
      interpret("PermutationProduct[{2, 3, 1, 4}, {1, 2, 4, 3}]").unwrap(),
      "{2, 4, 1, 3}"
    );
  }

  #[test]
  fn permutation_product_lists_single_arg() {
    assert_eq!(
      interpret("PermutationProduct[{2, 1, 3}]").unwrap(),
      "{2, 1, 3}"
    );
  }

  #[test]
  fn permutation_product_lists_different_lengths() {
    // The shorter permutation fixes points beyond its length.
    assert_eq!(
      interpret("PermutationProduct[{2, 1}, {2, 3, 1}]").unwrap(),
      "{3, 2, 1}"
    );
  }

  #[test]
  fn permutation_product_invalid_list_unevaluated() {
    // {2, 1, 4} is not a permutation of {1, 2, 3}.
    assert_eq!(
      interpret("PermutationProduct[{2, 1, 4}, {1, 3, 2}]").unwrap(),
      "{2, 1, 4} \u{F3DE} {1, 3, 2}"
    );
  }

  // PermutationLength
  #[test]
  fn permutation_length_identity() {
    assert_eq!(interpret("PermutationLength[{1, 2, 3}]").unwrap(), "0");
  }
  #[test]
  fn permutation_length_swap() {
    assert_eq!(interpret("PermutationLength[{2, 1, 3}]").unwrap(), "2");
  }

  // PermutationListQ
  #[test]
  fn permutation_list_q_true() {
    assert_eq!(interpret("PermutationListQ[{2, 3, 1}]").unwrap(), "True");
  }
  #[test]
  fn permutation_list_q_false() {
    assert_eq!(interpret("PermutationListQ[{1, 1, 2}]").unwrap(), "False");
  }

  // FoldWhileList
  #[test]
  fn fold_while_list_basic() {
    assert_eq!(
      interpret("FoldWhileList[Plus, 0, {1, 2, 3, 4, 5}, Function[# < 10]]")
        .unwrap(),
      "{0, 1, 3, 6, 10}"
    );
  }

  // PermutationCyclesQ
  #[test]
  fn permutation_cycles_q_true() {
    assert_eq!(
      interpret("PermutationCyclesQ[Cycles[{{1, 3}, {2, 4}}]]").unwrap(),
      "True"
    );
  }
  #[test]
  fn permutation_cycles_q_false() {
    assert_eq!(interpret("PermutationCyclesQ[{1, 2, 3}]").unwrap(), "False");
  }

  // PermutationSupport
  #[test]
  fn permutation_support_basic() {
    assert_eq!(
      interpret("PermutationSupport[{2, 1, 3}]").unwrap(),
      "{1, 2}"
    );
  }
  #[test]
  fn permutation_support_identity() {
    assert_eq!(interpret("PermutationSupport[{1, 2, 3}]").unwrap(), "{}");
  }

  // PermutationMax
  #[test]
  fn permutation_max_basic() {
    assert_eq!(interpret("PermutationMax[{2, 1, 3, 4}]").unwrap(), "2");
  }

  // PermutationMin
  #[test]
  fn permutation_min_basic() {
    assert_eq!(interpret("PermutationMin[{2, 1, 3, 4}]").unwrap(), "1");
  }

  // Splice
  #[test]
  fn splice_basic() {
    assert_eq!(interpret("{1, Splice[{2, 3}], 4}").unwrap(), "{1, 2, 3, 4}");
  }

  // SubsetMap
  #[test]
  fn subset_map_basic() {
    assert_eq!(
      interpret("SubsetMap[Reverse, {a, b, c, d, e}, {2, 4}]").unwrap(),
      "{a, d, c, b, e}"
    );
  }
  // Operator form SubsetMap[f, pos][list] (the two-argument form is held until
  // applied to a list).
  #[test]
  fn subset_map_operator_form() {
    assert_eq!(
      interpret("SubsetMap[Reverse, {2, 4}][{a, b, c, d, e}]").unwrap(),
      "{a, d, c, b, e}"
    );
    // Span positions work in the operator form too.
    assert_eq!(
      interpret("SubsetMap[Accumulate, 2 ;; 5][{x1, x2, x3, x4, x5, x6}]")
        .unwrap(),
      "{x1, x2, x2 + x3, x2 + x3 + x4, x2 + x3 + x4 + x5, x6}"
    );
    // The bare two-argument form stays symbolic until applied.
    assert_eq!(
      interpret("SubsetMap[Reverse, {2, 4}]").unwrap(),
      "SubsetMap[Reverse, {2, 4}]"
    );
  }
  // SubsetMap with a Span position specification.
  #[test]
  fn subset_map_span() {
    assert_eq!(
      interpret("SubsetMap[Accumulate, {x1, x2, x3, x4, x5, x6}, 2 ;; 5]")
        .unwrap(),
      "{x1, x2, x2 + x3, x2 + x3 + x4, x2 + x3 + x4 + x5, x6}"
    );
  }
  #[test]
  fn subset_map_span_numeric() {
    assert_eq!(
      interpret("SubsetMap[Reverse, {10, 20, 30, 40, 50}, 2 ;; 4]").unwrap(),
      "{10, 40, 30, 20, 50}"
    );
  }
  #[test]
  fn subset_map_span_negative_end() {
    assert_eq!(
      interpret("SubsetMap[Reverse, {a, b, c, d, e, f}, 2 ;; -1]").unwrap(),
      "{a, f, e, d, c, b}"
    );
  }
  #[test]
  fn subset_map_span_with_step() {
    assert_eq!(
      interpret("SubsetMap[Reverse, {a, b, c, d, e, f}, 1 ;; 6 ;; 2]").unwrap(),
      "{e, b, c, d, a, f}"
    );
  }
  #[test]
  fn subset_map_span_all_end() {
    assert_eq!(
      interpret("SubsetMap[Accumulate, {1, 2, 3, 4, 5}, 2 ;; All]").unwrap(),
      "{1, 2, 5, 9, 14}"
    );
  }
  // Position specs may be single-element lists `{i}` (Extract-style), so
  // `{{1}, {3}}` selects positions 1 and 3, like `{1, 3}`.
  #[test]
  fn subset_map_nested_position_specs() {
    assert_eq!(
      interpret("SubsetMap[Reverse, {a, b, c, d}, {{1}, {3}}]").unwrap(),
      "{c, b, a, d}"
    );
  }
  // When the function does not return a list of the same length as the
  // extracted sublist, SubsetMap emits `newls` and stays unevaluated.
  #[test]
  fn subset_map_newls_message() {
    assert_eq!(
      interpret("SubsetMap[f, {1, 2, 3}, {{1}, {3}}]").unwrap(),
      "SubsetMap[f, {1, 2, 3}, {{1}, {3}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "SubsetMap::newls: The function f does not give a list of the same length when applied to list {1, 3}."
      )),
      "expected newls message, got {msgs:?}"
    );
  }

  // Assert — returns unevaluated (Wolfram default behavior without AssertTools package)
  #[test]
  fn assert_unevaluated() {
    assert_eq!(
      interpret("Assert[1 + 1 == 2]").unwrap(),
      "Assert[1 + 1 == 2]"
    );
  }
  #[test]
  fn assert_false_unevaluated() {
    assert_eq!(
      interpret("Assert[1 + 1 == 3]").unwrap(),
      "Assert[1 + 1 == 3]"
    );
  }

  // StarGraph
  #[test]
  fn star_graph_basic() {
    assert_eq!(
      interpret("VertexList[StarGraph[4]]").unwrap(),
      "{1, 2, 3, 4}"
    );
    assert_eq!(
      interpret("EdgeList[StarGraph[4]]").unwrap(),
      "{1  2, 1  3, 1  4}"
    );
  }

  // CirculantGraph
  #[test]
  fn circulant_graph_basic() {
    assert_eq!(
      interpret("VertexList[CirculantGraph[4, {1}]]").unwrap(),
      "{1, 2, 3, 4}"
    );
  }
  // Edges wrap around modularly: CirculantGraph[6, {1}] is the 6-cycle (6
  // edges, including 1-6), not a 5-edge path.
  #[test]
  fn circulant_graph_wraparound() {
    assert_eq!(interpret("EdgeCount[CirculantGraph[6, {1}]]").unwrap(), "6");
    assert_eq!(
      interpret("EdgeCount[CirculantGraph[6, {1, 2}]]").unwrap(),
      "12"
    );
    assert_eq!(
      interpret("EdgeCount[CirculantGraph[5, {1, 2}]]").unwrap(),
      "10"
    );
  }
  // The jump may also be given as a bare integer.
  #[test]
  fn circulant_graph_integer_jump() {
    assert_eq!(interpret("EdgeCount[CirculantGraph[6, 2]]").unwrap(), "6");
  }

  // KaryTree
  #[test]
  fn kary_tree_binary() {
    assert_eq!(
      interpret("VertexList[KaryTree[7]]").unwrap(),
      "{1, 2, 3, 4, 5, 6, 7}"
    );
    let edges = interpret("EdgeList[KaryTree[7]]").unwrap();
    assert!(edges.contains("1  2"));
    assert!(edges.contains("1  3"));
  }

  // HypercubeGraph
  #[test]
  fn hypercube_graph_2() {
    assert_eq!(
      interpret("VertexList[HypercubeGraph[2]]").unwrap(),
      "{1, 2, 3, 4}"
    );
  }

  #[test]
  fn hypercube_graph_with_graph_options() {
    // Trailing options are forwarded to Graph instead of leaving the call
    // unevaluated (used by Manipulate-based Demonstrations).
    assert_eq!(
      interpret(
        "VertexList[HypercubeGraph[3, VertexSize -> 0.1, ImageSize -> {250, 300}]]"
      )
      .unwrap(),
      "{1, 2, 3, 4, 5, 6, 7, 8}"
    );
    assert_eq!(
      interpret(
        "EdgeCount[HypercubeGraph[4, VertexStyle -> Hue[0.3], EdgeStyle -> {{Hue[0.5], Thickness[0.01]}}]]"
      )
      .unwrap(),
      "32"
    );
  }

  // EdgeQ
  #[test]
  fn edge_q_true() {
    assert_eq!(interpret("EdgeQ[CompleteGraph[3], 1  2]").unwrap(), "True");
  }
  #[test]
  fn edge_q_false() {
    assert_eq!(interpret("EdgeQ[StarGraph[3], 2  3]").unwrap(), "False");
  }

  // Booleans domain
  #[test]
  fn booleans_element() {
    assert_eq!(interpret("Element[True, Booleans]").unwrap(), "True");
  }
  #[test]
  fn booleans_element_undecided() {
    assert_eq!(
      interpret(
        "{Element[False, Booleans], Element[Pi, Booleans], \
         Element[x | True | 3, Booleans], Element[x | True, Booleans], \
         Element[x && y, Booleans], Element[x == 1, Booleans], \
         Element[1 + x, Booleans]}"
      )
      .unwrap(),
      "{True, False, False, Element[x, Booleans], Element[x && y, Booleans], \
       Element[x == 1, Booleans], Element[1 + x, Booleans]}"
    );
  }

  // UndirectedGraphQ
  #[test]
  fn undirected_graph_q_true() {
    assert_eq!(
      interpret("UndirectedGraphQ[CompleteGraph[3]]").unwrap(),
      "True"
    );
  }

  // DeBruijnGraph
  #[test]
  fn debruijn_graph_vertex_count() {
    // DeBruijnGraph[2, 3] has 2^3 = 8 vertices
    assert_eq!(interpret("VertexCount[DeBruijnGraph[2, 3]]").unwrap(), "8");
  }
  #[test]
  fn debruijn_graph_edge_count() {
    // DeBruijnGraph[2, 3] has 2^3 * 2 = 16 edges (each vertex has m=2 outgoing edges)
    assert_eq!(interpret("EdgeCount[DeBruijnGraph[2, 3]]").unwrap(), "16");
  }
  #[test]
  fn debruijn_graph_is_directed() {
    assert_eq!(
      interpret("DirectedGraphQ[DeBruijnGraph[2, 2]]").unwrap(),
      "True"
    );
  }
  #[test]
  fn debruijn_graph_2_2_vertex_count() {
    // DeBruijnGraph[2, 2] has 4 vertices
    assert_eq!(interpret("VertexCount[DeBruijnGraph[2, 2]]").unwrap(), "4");
  }
  #[test]
  fn debruijn_graph_2_2_edge_count() {
    // DeBruijnGraph[2, 2] has 8 edges
    assert_eq!(interpret("EdgeCount[DeBruijnGraph[2, 2]]").unwrap(), "8");
  }

  // TuranGraph
  #[test]
  fn turan_graph_4_2() {
    // T(4,2) = complete bipartite K_{2,2} = 4 edges
    assert_eq!(interpret("EdgeCount[TuranGraph[4, 2]]").unwrap(), "4");
  }
  #[test]
  fn turan_graph_n_1() {
    // T(n,1) = no edges (all in same partition)
    assert_eq!(interpret("EdgeCount[TuranGraph[5, 1]]").unwrap(), "0");
  }
  #[test]
  fn turan_graph_n_n() {
    // T(n,n) = complete graph K_n
    assert_eq!(interpret("EdgeCount[TuranGraph[4, 4]]").unwrap(), "6");
  }
  #[test]
  fn turan_graph_vertex_count() {
    assert_eq!(interpret("VertexCount[TuranGraph[6, 3]]").unwrap(), "6");
  }
  #[test]
  fn turan_graph_5_2_edges() {
    // T(5,2): partitions of size 3 and 2 → 3*2 = 6 edges
    assert_eq!(interpret("EdgeCount[TuranGraph[5, 2]]").unwrap(), "6");
  }

  // GraphIntersection
  #[test]
  fn graph_intersection_basic() {
    // K3 ∩ path{1,2,3} = union vertices, intersect edges
    assert_eq!(
      interpret(
        "EdgeList[GraphIntersection[CompleteGraph[3], PathGraph[{1, 2, 3}]]]"
      )
      .unwrap(),
      "{1  2, 2  3}"
    );
    assert_eq!(
      interpret(
        "VertexList[GraphIntersection[CompleteGraph[3], PathGraph[{1, 2, 3}]]]"
      )
      .unwrap(),
      "{1, 2, 3}"
    );
  }
  #[test]
  fn graph_intersection_disjoint() {
    // No common edges
    assert_eq!(
      interpret("EdgeList[GraphIntersection[Graph[{1, 2}, {1  2}], Graph[{3, 4}, {3  4}]]]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("VertexList[GraphIntersection[Graph[{1, 2}, {1  2}], Graph[{3, 4}, {3  4}]]]").unwrap(),
      "{1, 2, 3, 4}"
    );
  }
  #[test]
  fn graph_intersection_same() {
    // Intersection with itself
    assert_eq!(
      interpret(
        "EdgeList[GraphIntersection[CompleteGraph[3], CompleteGraph[3]]]"
      )
      .unwrap(),
      "{1  2, 1  3, 2  3}"
    );
  }

  // A trailing option configures the result and must not be mistaken for a
  // missing graph operand.
  #[test]
  fn graph_intersection_with_trailing_layout_option() {
    assert_eq!(
      interpret(
        "EdgeList[GraphIntersection[CompleteGraph[3], PathGraph[{1, 2, 3}], \
         GraphLayout -> \"CircularEmbedding\"]]"
      )
      .unwrap(),
      "{1  2, 2  3}"
    );
  }

  // VertexAdd
  #[test]
  fn vertex_add_single() {
    assert_eq!(
      interpret("VertexList[VertexAdd[CompleteGraph[3], 4]]").unwrap(),
      "{1, 2, 3, 4}"
    );
    assert_eq!(
      interpret("EdgeList[VertexAdd[CompleteGraph[3], 4]]").unwrap(),
      "{1  2, 1  3, 2  3}"
    );
  }
  #[test]
  fn vertex_add_multiple() {
    assert_eq!(
      interpret("VertexList[VertexAdd[CompleteGraph[2], {3, 4}]]").unwrap(),
      "{1, 2, 3, 4}"
    );
    assert_eq!(
      interpret("EdgeList[VertexAdd[CompleteGraph[2], {3, 4}]]").unwrap(),
      "{1  2}"
    );
  }
  #[test]
  fn vertex_add_existing_ignored() {
    // Adding an existing vertex does nothing
    assert_eq!(
      interpret("VertexList[VertexAdd[CompleteGraph[3], 1]]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("EdgeList[VertexAdd[CompleteGraph[3], 1]]").unwrap(),
      "{1  2, 1  3, 2  3}"
    );
  }
  #[test]
  fn vertex_add_to_directed() {
    assert_eq!(
      interpret("VertexList[VertexAdd[Graph[{1 -> 2}], 3]]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("EdgeList[VertexAdd[Graph[{1 -> 2}], 3]]").unwrap(),
      "{1  2}"
    );
  }

  // IndexGraph
  #[test]
  fn index_graph_basic() {
    assert_eq!(
      interpret(r#"VertexList[IndexGraph[Graph[{"a", "b", "c"}, {"a"  "b", "b"  "c"}]]]"#).unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret(r#"EdgeList[IndexGraph[Graph[{"a", "b", "c"}, {"a"  "b", "b"  "c"}]]]"#).unwrap(),
      "{1  2, 2  3}"
    );
  }
  #[test]
  fn index_graph_with_start() {
    assert_eq!(
      interpret(r#"VertexList[IndexGraph[Graph[{"a", "b", "c"}, {"a"  "b", "b"  "c"}], 5]]"#).unwrap(),
      "{5, 6, 7}"
    );
    assert_eq!(
      interpret(r#"EdgeList[IndexGraph[Graph[{"a", "b", "c"}, {"a"  "b", "b"  "c"}], 5]]"#).unwrap(),
      "{5  6, 6  7}"
    );
  }
  #[test]
  fn index_graph_directed() {
    assert_eq!(
      interpret("VertexList[IndexGraph[Graph[{1 -> 2, 3 -> 1}]]]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("EdgeList[IndexGraph[Graph[{1 -> 2, 3 -> 1}]]]").unwrap(),
      "{1  2, 3  1}"
    );
  }
  #[test]
  fn index_graph_complete() {
    assert_eq!(
      interpret("VertexList[IndexGraph[CompleteGraph[3], 10]]").unwrap(),
      "{10, 11, 12}"
    );
    assert_eq!(
      interpret("EdgeList[IndexGraph[CompleteGraph[3], 10]]").unwrap(),
      "{10  11, 10  12, 11  12}"
    );
  }

  // DirectedGraphQ
  #[test]
  fn directed_graph_q_true() {
    assert_eq!(
      interpret("DirectedGraphQ[Graph[{1 -> 2, 2 -> 3}]]").unwrap(),
      "True"
    );
  }
  #[test]
  fn directed_graph_q_false_undirected() {
    assert_eq!(
      interpret("DirectedGraphQ[CompleteGraph[3]]").unwrap(),
      "False"
    );
  }
  #[test]
  fn directed_graph_q_non_graph() {
    assert_eq!(interpret("DirectedGraphQ[5]").unwrap(), "False");
  }
  #[test]
  fn directed_graph_q_adjacency_directed() {
    assert_eq!(
      interpret("DirectedGraphQ[AdjacencyGraph[{{0, 1}, {0, 0}}]]").unwrap(),
      "True"
    );
  }

  // TreeGraphQ
  #[test]
  fn tree_graph_q_star() {
    assert_eq!(interpret("TreeGraphQ[StarGraph[4]]").unwrap(), "True");
  }
  #[test]
  fn tree_graph_q_null_graph() {
    // Found by fuzzing: the edge count n - 1 underflowed for no vertices.
    assert_eq!(interpret("TreeGraphQ[{}]").unwrap(), "False");
    assert_eq!(interpret("TreeGraphQ[Graph[{}, {}]]").unwrap(), "False");
    assert_eq!(interpret("TreeGraphQ[Graph[{1}, {}]]").unwrap(), "True");
  }
  #[test]
  fn tree_graph_q_cycle() {
    assert_eq!(interpret("TreeGraphQ[CompleteGraph[3]]").unwrap(), "False");
  }

  // AcyclicGraphQ
  #[test]
  fn acyclic_graph_q_tree() {
    assert_eq!(interpret("AcyclicGraphQ[StarGraph[4]]").unwrap(), "True");
  }

  // ConnectedGraphComponents
  #[test]
  fn connected_graph_components_single() {
    assert_eq!(
      interpret("Length[ConnectedGraphComponents[CompleteGraph[3]]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("VertexList[ConnectedGraphComponents[CompleteGraph[3]][[1]]]")
        .unwrap(),
      "{1, 2, 3}"
    );
  }
  #[test]
  fn connected_graph_components_disconnected() {
    assert_eq!(
      interpret(
        "Length[ConnectedGraphComponents[Graph[{1, 2, 3, 4}, {1  2, 3  4}]]]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(
      interpret("VertexList[ConnectedGraphComponents[Graph[{1, 2, 3, 4}, {1  2, 3  4}]][[1]]]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("VertexList[ConnectedGraphComponents[Graph[{1, 2, 3, 4}, {1  2, 3  4}]][[2]]]").unwrap(),
      "{3, 4}"
    );
  }
  #[test]
  fn connected_graph_components_directed() {
    assert_eq!(
      interpret(
        "Length[ConnectedGraphComponents[Graph[{1, 2, 3}, {1  2, 2  1}]]]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(
      interpret("VertexList[ConnectedGraphComponents[Graph[{1, 2, 3}, {1  2, 2  1}]][[1]]]").unwrap(),
      "{1, 2}"
    );
  }

  // EulerianGraphQ
  #[test]
  fn eulerian_graph_q_cycle() {
    // A cycle (all vertices have degree 2) is Eulerian
    assert_eq!(
      interpret("EulerianGraphQ[Graph[{1  2, 2  3, 3  4, 4  1}]]").unwrap(),
      "True"
    );
  }
  #[test]
  fn eulerian_graph_q_complete_odd() {
    // CompleteGraph[3] = K3 is a triangle, all degrees 2, Eulerian
    assert_eq!(
      interpret("EulerianGraphQ[CompleteGraph[3]]").unwrap(),
      "True"
    );
  }
  #[test]
  fn eulerian_graph_q_path_false() {
    // A path graph has vertices of degree 1 at endpoints, not Eulerian
    assert_eq!(
      interpret("EulerianGraphQ[PathGraph[{1, 2, 3}]]").unwrap(),
      "False"
    );
  }
  #[test]
  fn eulerian_graph_q_star_false() {
    // Star graph: center has degree n-1, leaves have degree 1
    assert_eq!(interpret("EulerianGraphQ[StarGraph[4]]").unwrap(), "False");
  }
  #[test]
  fn eulerian_graph_q_non_graph() {
    assert_eq!(interpret("EulerianGraphQ[42]").unwrap(), "False");
  }
  #[test]
  fn eulerian_graph_q_directed() {
    // Directed cycle: each vertex has in-degree 1, out-degree 1
    assert_eq!(
      interpret("EulerianGraphQ[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]").unwrap(),
      "True"
    );
  }
  #[test]
  fn eulerian_graph_q_complete_even_false() {
    // CompleteGraph[4] = K4: all vertices have degree 3 (odd), not Eulerian
    assert_eq!(
      interpret("EulerianGraphQ[CompleteGraph[4]]").unwrap(),
      "False"
    );
  }

  // GraphDiameter
  #[test]
  fn graph_diameter_path() {
    assert_eq!(interpret("GraphDiameter[KaryTree[3]]").unwrap(), "2");
  }

  // GraphRadius
  #[test]
  fn graph_radius_star() {
    assert_eq!(interpret("GraphRadius[StarGraph[4]]").unwrap(), "1");
  }

  // GraphCenter
  #[test]
  fn graph_center_star() {
    assert_eq!(interpret("GraphCenter[StarGraph[4]]").unwrap(), "{1}");
  }

  // GraphPeriphery
  #[test]
  fn graph_periphery_star() {
    assert_eq!(
      interpret("GraphPeriphery[StarGraph[4]]").unwrap(),
      "{2, 3, 4}"
    );
  }

  // Directed graphs use directed distances. A directed path is not strongly
  // connected, so radius/diameter are Infinity and center/periphery empty;
  // eccentricity is the greatest distance to a *reachable* vertex.
  #[test]
  fn eccentricity_family_directed_chain() {
    let g = "Graph[{1 -> 2, 2 -> 3, 3 -> 4}]";
    assert_eq!(
      interpret(&format!("GraphDiameter[{g}]")).unwrap(),
      "Infinity"
    );
    assert_eq!(interpret(&format!("GraphRadius[{g}]")).unwrap(), "Infinity");
    assert_eq!(interpret(&format!("GraphCenter[{g}]")).unwrap(), "{}");
    assert_eq!(interpret(&format!("GraphPeriphery[{g}]")).unwrap(), "{}");
    // Source reaches everything; sink reaches nothing (eccentricity 0).
    assert_eq!(
      interpret(&format!("VertexEccentricity[{g}, 1]")).unwrap(),
      "3"
    );
    assert_eq!(
      interpret(&format!("VertexEccentricity[{g}, 4]")).unwrap(),
      "0"
    );
    assert_eq!(
      interpret(&format!("EccentricityCentrality[{g}]")).unwrap(),
      "{0.3333333333333333, 0.5, 1., 0.}"
    );
  }

  // A strongly connected digraph has finite radius/diameter from directed
  // distances.
  #[test]
  fn eccentricity_family_strongly_connected() {
    assert_eq!(
      interpret("GraphDiameter[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("GraphRadius[Graph[{1 -> 2, 2 -> 1, 2 -> 3, 3 -> 2}]]")
        .unwrap(),
      "1"
    );
    assert_eq!(
      interpret("GraphCenter[Graph[{1 -> 2, 2 -> 1, 2 -> 3, 3 -> 2}]]")
        .unwrap(),
      "{2}"
    );
  }

  // A disconnected undirected graph is likewise not strongly connected.
  #[test]
  fn eccentricity_family_disconnected() {
    assert_eq!(
      interpret("GraphDiameter[Graph[{1 <-> 2, 3 <-> 4}]]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("GraphCenter[Graph[{1 <-> 2, 3 <-> 4}]]").unwrap(),
      "{}"
    );
  }

  // DegreeCentrality
  #[test]
  fn degree_centrality_complete3() {
    assert_eq!(
      interpret("DegreeCentrality[CompleteGraph[3]]").unwrap(),
      "{2, 2, 2}"
    );
  }
  #[test]
  fn degree_centrality_star4() {
    assert_eq!(
      interpret("DegreeCentrality[StarGraph[4]]").unwrap(),
      "{3, 1, 1, 1}"
    );
  }

  // GraphComplement
  #[test]
  fn graph_complement_star3() {
    // StarGraph[3] = Graph[{1,2,3}, {1<->2, 1<->3}]
    // Complement should have only edge 2<->3
    assert_eq!(
      interpret("EdgeList[GraphComplement[StarGraph[3]]]").unwrap(),
      "{2  3}"
    );
  }

  // GraphPower[g, k] connects vertices within graph distance k.
  #[test]
  fn graph_power_cycle() {
    // The square of a 5-cycle is the complete graph K5 (10 edges).
    assert_eq!(
      interpret("EdgeCount[GraphPower[CycleGraph[5], 2]]").unwrap(),
      "10"
    );
  }
  #[test]
  fn graph_power_path_edge_count() {
    assert_eq!(
      interpret("EdgeCount[GraphPower[PathGraph[{1, 2, 3, 4}], 2]]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("EdgeCount[GraphPower[PathGraph[{1, 2, 3, 4}], 3]]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("VertexCount[GraphPower[CycleGraph[5], 2]]").unwrap(),
      "5"
    );
  }

  // GraphUnion combines the vertex sets (sorted) and edge sets (deduplicated).
  #[test]
  fn graph_union_paths() {
    assert_eq!(
      interpret(
        "VertexList[GraphUnion[PathGraph[{1, 2, 3}], PathGraph[{3, 4, 5}]]]"
      )
      .unwrap(),
      "{1, 2, 3, 4, 5}"
    );
    assert_eq!(
      interpret(
        "EdgeCount[GraphUnion[PathGraph[{1, 2, 3}], PathGraph[{3, 4, 5}]]]"
      )
      .unwrap(),
      "4"
    );
  }
  #[test]
  fn graph_union_dedup_and_sort() {
    // Shared edges are counted once.
    assert_eq!(
      interpret("EdgeCount[GraphUnion[CycleGraph[3], PathGraph[{1, 2, 3}]]]")
        .unwrap(),
      "3"
    );
    // Vertices come back in canonical (sorted) order.
    assert_eq!(
      interpret("VertexList[GraphUnion[Graph[{3, 1}, {}], Graph[{2, 5}, {}]]]")
        .unwrap(),
      "{1, 2, 3, 5}"
    );
    // Variadic: three paths chained share endpoints.
    assert_eq!(
      interpret(
        "EdgeCount[GraphUnion[PathGraph[{1, 2}], PathGraph[{2, 3}], PathGraph[{3, 4}]]]"
      )
      .unwrap(),
      "3"
    );
  }

  // A trailing option (as opposed to another graph operand) configures the
  // result's rendering and must not stop the vertex/edge sets from being
  // combined — a Demonstration composing two chosen graphs this way (e.g.
  // `GraphUnion[g, h, GraphLayout -> "CircularEmbedding"]`) previously came
  // back completely unevaluated because every argument was required to be
  // a Graph.
  #[test]
  fn graph_union_with_trailing_layout_option() {
    assert_eq!(
      interpret(
        "EdgeCount[GraphUnion[PathGraph[{1, 2, 3}], PathGraph[{3, 4, 5}], \
         GraphLayout -> \"CircularEmbedding\"]]"
      )
      .unwrap(),
      "4"
    );
    assert_eq!(
      interpret(
        "Head[GraphUnion[PathGraph[{1, 2}], PathGraph[{2, 3}], \
         GraphLayout -> \"CircularEmbedding\"]]"
      )
      .unwrap(),
      "Graph"
    );
  }

  // GraphDifference[g1, g2] removes g2's edges from g1, keeping g1's vertices.
  #[test]
  fn graph_difference() {
    assert_eq!(
      interpret(
        "EdgeCount[GraphDifference[CompleteGraph[3], PathGraph[{1, 2, 3}]]]"
      )
      .unwrap(),
      "1"
    );
    assert_eq!(
      interpret(
        "VertexCount[GraphDifference[CompleteGraph[4], CycleGraph[4]]]"
      )
      .unwrap(),
      "4"
    );
    assert_eq!(
      interpret("EdgeCount[GraphDifference[CompleteGraph[4], CycleGraph[4]]]")
        .unwrap(),
      "2"
    );
    // Removing edges absent from g1 changes nothing beyond the shared ones.
    assert_eq!(
      interpret("EdgeCount[GraphDifference[CycleGraph[4], CompleteGraph[4]]]")
        .unwrap(),
      "0"
    );
  }

  // Tree canonicalizes scalar children into leaf Tree[child, None] nodes.
  #[test]
  fn tree_canonicalizes_children() {
    assert_eq!(
      interpret("Tree[1, {2, 3}]").unwrap(),
      "Tree[1, {Tree[2, None], Tree[3, None]}]"
    );
    // A list child is wrapped as leaf data, not recursed into.
    assert_eq!(
      interpret("Tree[1, {2, {3, 4}}]").unwrap(),
      "Tree[1, {Tree[2, None], Tree[{3, 4}, None]}]"
    );
    // A leaf stays as Tree[data, None].
    assert_eq!(interpret("Tree[1, None]").unwrap(), "Tree[1, None]");
  }
  #[test]
  fn tree_data_and_children() {
    assert_eq!(interpret("TreeData[Tree[1, {2, 3}]]").unwrap(), "1");
    assert_eq!(
      interpret("TreeChildren[Tree[1, {2, 3}]]").unwrap(),
      "{Tree[2, None], Tree[3, None]}"
    );
    // Children of a leaf is None.
    assert_eq!(interpret("TreeChildren[Tree[x, None]]").unwrap(), "None");
  }
  // TreeQ tests whether an expression is a valid Tree object (not whether a
  // graph is tree-like): only Tree[...] expressions are True.
  #[test]
  fn tree_q() {
    // Valid Tree objects.
    assert_eq!(interpret("TreeQ[Tree[1, None]]").unwrap(), "True");
    assert_eq!(interpret("TreeQ[Tree[1, {}]]").unwrap(), "True");
    assert_eq!(interpret("TreeQ[Tree[1, {2, 3}]]").unwrap(), "True");
    assert_eq!(
      interpret("TreeQ[Tree[x, {Tree[y, None]}]]").unwrap(),
      "True"
    );
    // Everything that is not a Tree object is False.
    assert_eq!(interpret("TreeQ[5]").unwrap(), "False");
    assert_eq!(interpret("TreeQ[x]").unwrap(), "False");
    assert_eq!(interpret("TreeQ[{1, 2, 3}]").unwrap(), "False");
    assert_eq!(interpret("TreeQ[\"abc\"]").unwrap(), "False");
    assert_eq!(interpret("TreeQ[f[1, 2]]").unwrap(), "False");
    // A tree-like graph is still not a Tree object.
    assert_eq!(interpret("TreeQ[PathGraph[{1, 2, 3}]]").unwrap(), "False");
    // Tree with the wrong arity is not a valid Tree.
    assert_eq!(interpret("TreeQ[Tree[1]]").unwrap(), "False");
  }
  // TreeDepth: edges on the longest root-to-leaf path (leaf → 0).
  #[test]
  fn tree_depth() {
    assert_eq!(interpret("TreeDepth[Tree[1, {2, 3}]]").unwrap(), "1");
    assert_eq!(
      interpret("TreeDepth[Tree[1, {Tree[2, {4, 5}], 3}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("TreeDepth[Tree[1, {Tree[2, {Tree[4, {6}], 5}], 3}]]").unwrap(),
      "3"
    );
    assert_eq!(interpret("TreeDepth[Tree[1, None]]").unwrap(), "0");
    // Non-tree stays unevaluated.
    assert_eq!(interpret("TreeDepth[5]").unwrap(), "TreeDepth[5]");
  }
  // TreeLeafCount: number of leaf nodes (a bare leaf counts as 1).
  #[test]
  fn tree_leaf_count() {
    assert_eq!(interpret("TreeLeafCount[Tree[1, {2, 3}]]").unwrap(), "2");
    assert_eq!(
      interpret("TreeLeafCount[Tree[1, {Tree[2, {4, 5}], 3}]]").unwrap(),
      "3"
    );
    assert_eq!(interpret("TreeLeafCount[Tree[1, None]]").unwrap(), "1");
    assert_eq!(interpret("TreeLeafCount[5]").unwrap(), "TreeLeafCount[5]");
  }
  // TreeSize: total number of nodes (root + all descendants).
  #[test]
  fn tree_size() {
    assert_eq!(interpret("TreeSize[Tree[1, None]]").unwrap(), "1");
    assert_eq!(interpret("TreeSize[Tree[1, {2, 3}]]").unwrap(), "3");
    assert_eq!(
      interpret("TreeSize[Tree[1, {Tree[2, {4, 5}], 3}]]").unwrap(),
      "5"
    );
    assert_eq!(interpret("TreeSize[5]").unwrap(), "TreeSize[5]");
  }
  // TreeFold[f, tree]: leaf -> data, inner node -> f[data, {child results}].
  #[test]
  fn tree_fold() {
    // Reconstructs the nested structure when folded with List.
    assert_eq!(
      interpret("TreeFold[List, Tree[1, {Tree[2, {4, 5}], 3}]]").unwrap(),
      "{1, {{2, {4, 5}}, 3}}"
    );
    // A leaf folds to its own data.
    assert_eq!(interpret("TreeFold[f, Tree[x, None]]").unwrap(), "x");
    // Symbolic head: f[data, {children}].
    assert_eq!(
      interpret("TreeFold[f, Tree[1, {2, 3}]]").unwrap(),
      "f[1, {2, 3}]"
    );
    // Numeric accumulation bottom-up: 1 + Total[{2 + Total[{4, 5}], 3}] = 15.
    assert_eq!(
      interpret("TreeFold[#1 + Total[#2] &, Tree[1, {Tree[2, {4, 5}], 3}]]")
        .unwrap(),
      "15"
    );
    // Operator form TreeFold[f][tree].
    assert_eq!(
      interpret("TreeFold[f][Tree[1, {2, 3}]]").unwrap(),
      "f[1, {2, 3}]"
    );
    // Non-tree stays unevaluated.
    assert_eq!(interpret("TreeFold[f, 5]").unwrap(), "TreeFold[f, 5]");
  }
  // TreeCount[tree, patt]: count nodes whose data matches patt (root included).
  #[test]
  fn tree_count() {
    let t = "Tree[1, {Tree[2, {4, 5}], 3}]";
    // All five nodes hold integer data.
    assert_eq!(
      interpret(&format!("TreeCount[{t}, _Integer]")).unwrap(),
      "5"
    );
    // A literal matches exactly one node.
    assert_eq!(interpret(&format!("TreeCount[{t}, 3]")).unwrap(), "1");
    // Matching is against the data, not the subtree, so _Tree finds nothing.
    assert_eq!(interpret(&format!("TreeCount[{t}, _Tree]")).unwrap(), "0");
    // Alternatives pattern.
    assert_eq!(interpret(&format!("TreeCount[{t}, 4 | 5]")).unwrap(), "2");
    // Blank matches every node.
    assert_eq!(interpret(&format!("TreeCount[{t}, _]")).unwrap(), "5");
    // Non-tree stays unevaluated.
    assert_eq!(
      interpret("TreeCount[5, _Integer]").unwrap(),
      "TreeCount[5, _Integer]"
    );
  }
  // TreeCount[tree, patt, levelspec]: count matches restricted to levels.
  #[test]
  fn tree_count_leveled() {
    let t = "Tree[1, {Tree[2, {4, 5}], 3}]";
    // Only the two level-2 nodes.
    assert_eq!(
      interpret(&format!("TreeCount[{t}, _Integer, {{2}}]")).unwrap(),
      "2"
    );
    // Bare integer 1 means levels 1..1: the two level-1 nodes.
    assert_eq!(
      interpret(&format!("TreeCount[{t}, _Integer, 1]")).unwrap(),
      "2"
    );
    // Level {0} is the root alone.
    assert_eq!(
      interpret(&format!("TreeCount[{t}, _, {{0}}]")).unwrap(),
      "1"
    );
    // All levels reproduces the 2-arg count.
    assert_eq!(
      interpret(&format!("TreeCount[{t}, _Integer, {{0, Infinity}}]")).unwrap(),
      "5"
    );
    // Negative spec -1 = {1, -1}: every node except the root.
    assert_eq!(
      interpret(&format!("TreeCount[{t}, _Integer, -1]")).unwrap(),
      "4"
    );
  }
  // TreeMap[f, tree]: apply f to every node's data, preserving structure.
  #[test]
  fn tree_map() {
    // Leaf: f applied to its data, leaf marker preserved.
    assert_eq!(
      interpret("TreeMap[f, Tree[x, None]]").unwrap(),
      "Tree[f[x], None]"
    );
    // Inner node with two leaf children.
    assert_eq!(
      interpret("TreeMap[f, Tree[1, {2, 3}]]").unwrap(),
      "Tree[f[1], {Tree[f[2], None], Tree[f[3], None]}]"
    );
    // Numeric map over a deeper tree.
    assert_eq!(
      interpret("TreeMap[# + 10 &, Tree[1, {Tree[2, {4, 5}], 3}]]").unwrap(),
      "Tree[11, {Tree[12, {Tree[14, None], Tree[15, None]}], Tree[13, None]}]"
    );
    // Operator form TreeMap[f][tree].
    assert_eq!(
      interpret("TreeMap[f][Tree[1, {2, 3}]]").unwrap(),
      "Tree[f[1], {Tree[f[2], None], Tree[f[3], None]}]"
    );
    // Non-tree second argument stays unevaluated.
    assert_eq!(interpret("TreeMap[f, 5]").unwrap(), "TreeMap[f, 5]");
  }
  // TreeExtract[tree, pos]: extract subtree(s) at position(s).
  #[test]
  fn tree_extract() {
    let t = "Tree[1, {Tree[2, {4, 5}], 3}]";
    // Single position: child 1.
    assert_eq!(
      interpret(&format!("TreeExtract[{t}, {{1}}]")).unwrap(),
      "Tree[2, {Tree[4, None], Tree[5, None]}]"
    );
    // Nested single position: child 1 then its child 2.
    assert_eq!(
      interpret(&format!("TreeExtract[{t}, {{1, 2}}]")).unwrap(),
      "Tree[5, None]"
    );
    // Single-element list-of-positions yields a one-element list.
    assert_eq!(
      interpret(&format!("TreeExtract[{t}, {{{{1}}}}]")).unwrap(),
      "{Tree[2, {Tree[4, None], Tree[5, None]}]}"
    );
    // Multiple positions.
    assert_eq!(
      interpret(&format!("TreeExtract[{t}, {{{{1}}, {{2}}}}]")).unwrap(),
      "{Tree[2, {Tree[4, None], Tree[5, None]}], Tree[3, None]}"
    );
    // Empty list of positions.
    assert_eq!(interpret(&format!("TreeExtract[{t}, {{}}]")).unwrap(), "{}");
    // Out-of-range position stays unevaluated (full canonical form).
    assert_eq!(
      interpret(&format!("TreeExtract[{t}, {{3}}]")).unwrap(),
      "TreeExtract[Tree[1, {Tree[2, {Tree[4, None], \
       Tree[5, None]}], Tree[3, None]}], {3}]"
    );
    // Non-tree first argument stays unevaluated.
    assert_eq!(
      interpret("TreeExtract[5, {1}]").unwrap(),
      "TreeExtract[5, {1}]"
    );
  }
  // TreePosition[tree, patt]: positions of nodes whose data matches patt,
  // in post-order (descendants before parent); the root's position is {}.
  #[test]
  fn tree_position() {
    let t = "Tree[1, {Tree[2, {4, 5}], 3}]";
    // A literal occurs once, deep in the tree.
    assert_eq!(
      interpret(&format!("TreePosition[{t}, 4]")).unwrap(),
      "{{1, 1}}"
    );
    // Every node, listed children-before-parent; the root is {}.
    assert_eq!(
      interpret(&format!("TreePosition[{t}, _Integer]")).unwrap(),
      "{{1, 1}, {1, 2}, {1}, {2}, {}}"
    );
    // The root data itself.
    assert_eq!(interpret(&format!("TreePosition[{t}, 1]")).unwrap(), "{{}}");
    // PatternTest criterion, post-order.
    assert_eq!(
      interpret(&format!("TreePosition[{t}, _?EvenQ]")).unwrap(),
      "{{1, 1}, {1}}"
    );
    // No match yields an empty list.
    assert_eq!(interpret(&format!("TreePosition[{t}, 99]")).unwrap(), "{}");
    // Non-tree first argument stays unevaluated.
    assert_eq!(
      interpret("TreePosition[5, _Integer]").unwrap(),
      "TreePosition[5, _Integer]"
    );
  }
  // TreePosition[tree, patt, levelspec]: positions restricted to levels.
  #[test]
  fn tree_position_leveled() {
    let t = "Tree[1, {Tree[2, {4, 5}], 3}]";
    // Level-2 matches, post-order.
    assert_eq!(
      interpret(&format!("TreePosition[{t}, _Integer, {{2}}]")).unwrap(),
      "{{1, 1}, {1, 2}}"
    );
    // Level {0} is just the root position.
    assert_eq!(
      interpret(&format!("TreePosition[{t}, _, {{0}}]")).unwrap(),
      "{{}}"
    );
    // Bare integer 1 means level 1.
    assert_eq!(
      interpret(&format!("TreePosition[{t}, _Integer, 1]")).unwrap(),
      "{{1}, {2}}"
    );
    // Negative {-1} selects the leaves.
    assert_eq!(
      interpret(&format!("TreePosition[{t}, _, {{-1}}]")).unwrap(),
      "{{1, 1}, {1, 2}, {2}}"
    );
  }
  // TreeReplacePart[tree, pos -> value]: replace the subtree at pos.
  #[test]
  fn tree_replace_part() {
    let t = "Tree[1, {Tree[2, {4, 5}], 3}]";
    // Replace a child subtree with another tree.
    assert_eq!(
      interpret(&format!("TreeReplacePart[{t}, {{1}} -> Tree[9, None]]"))
        .unwrap(),
      "Tree[1, {Tree[9, None], Tree[3, None]}]"
    );
    // A scalar replacement becomes a leaf, dropping the old subtree's children.
    assert_eq!(
      interpret(&format!("TreeReplacePart[{t}, {{1}} -> 9]")).unwrap(),
      "Tree[1, {Tree[9, None], Tree[3, None]}]"
    );
    // Replace a deeper leaf.
    assert_eq!(
      interpret(&format!("TreeReplacePart[{t}, {{1, 2}} -> Tree[8, None]]"))
        .unwrap(),
      "Tree[1, {Tree[2, {Tree[4, None], Tree[8, None]}], Tree[3, None]}]"
    );
    // The replacement tree is canonicalized (scalar children become leaves).
    assert_eq!(
      interpret(&format!(
        "TreeReplacePart[{t}, {{2}} -> Tree[7, {{10, 11}}]]"
      ))
      .unwrap(),
      "Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], \
       Tree[7, {Tree[10, None], Tree[11, None]}]}]"
    );
    // The root position {} is a no-op.
    assert_eq!(
      interpret(&format!("TreeReplacePart[{t}, {{}} -> 99]")).unwrap(),
      "Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], Tree[3, None]}]"
    );
    // An out-of-range position leaves the tree unchanged.
    assert_eq!(
      interpret(&format!("TreeReplacePart[{t}, {{5}} -> Tree[9, None]]"))
        .unwrap(),
      "Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], Tree[3, None]}]"
    );
    // A list of rules is applied in order.
    assert_eq!(
      interpret(&format!(
        "TreeReplacePart[{t}, {{{{1}} -> Tree[9, None], {{2}} -> 7}}]"
      ))
      .unwrap(),
      "Tree[1, {Tree[9, None], Tree[7, None]}]"
    );
    // Operator form TreeReplacePart[rule][tree].
    assert_eq!(
      interpret(&format!("TreeReplacePart[{{1}} -> Tree[9, None]][{t}]"))
        .unwrap(),
      "Tree[1, {Tree[9, None], Tree[3, None]}]"
    );
    // Non-tree first argument stays unevaluated.
    assert_eq!(
      interpret("TreeReplacePart[5, {1} -> 2]").unwrap(),
      "TreeReplacePart[5, {1} -> 2]"
    );
  }
  // TreeInsert[tree, child, pos]: insert a child at the given sibling position.
  #[test]
  fn tree_insert() {
    let t = "Tree[1, {Tree[2, {4, 5}], 3}]";
    // Insert before the first child.
    assert_eq!(
      interpret(&format!("TreeInsert[{t}, Tree[9, None], {{1}}]")).unwrap(),
      "Tree[1, {Tree[9, None], Tree[2, {Tree[4, None], Tree[5, None]}], \
       Tree[3, None]}]"
    );
    // Insert in the middle.
    assert_eq!(
      interpret(&format!("TreeInsert[{t}, Tree[9, None], {{2}}]")).unwrap(),
      "Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], Tree[9, None], \
       Tree[3, None]}]"
    );
    // Append at length + 1.
    assert_eq!(
      interpret(&format!("TreeInsert[{t}, Tree[9, None], {{3}}]")).unwrap(),
      "Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], Tree[3, None], \
       Tree[9, None]}]"
    );
    // A negative index counts from the end: {-1} appends. A scalar child
    // becomes a leaf.
    assert_eq!(
      interpret(&format!("TreeInsert[{t}, 9, {{-1}}]")).unwrap(),
      "Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], Tree[3, None], \
       Tree[9, None]}]"
    );
    // A bare integer position is shorthand for a single-element path.
    assert_eq!(
      interpret(&format!("TreeInsert[{t}, Tree[9, None], 1]")).unwrap(),
      "Tree[1, {Tree[9, None], Tree[2, {Tree[4, None], Tree[5, None]}], \
       Tree[3, None]}]"
    );
    // A nested position inserts among a descendant's children.
    assert_eq!(
      interpret(&format!("TreeInsert[{t}, Tree[9, None], {{1, 1}}]")).unwrap(),
      "Tree[1, {Tree[2, {Tree[9, None], Tree[4, None], Tree[5, None]}], \
       Tree[3, None]}]"
    );
    // An out-of-range position leaves the expression unevaluated.
    assert_eq!(
      interpret(&format!("TreeInsert[{t}, Tree[9, None], {{5}}]")).unwrap(),
      "TreeInsert[Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], \
       Tree[3, None]}], Tree[9, None], {5}]"
    );
    // Inserting into a leaf is not possible, so the expression is unevaluated.
    assert_eq!(
      interpret(&format!("TreeInsert[{t}, Tree[9, None], {{2, 1}}]")).unwrap(),
      "TreeInsert[Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], \
       Tree[3, None]}], Tree[9, None], {2, 1}]"
    );
    // A non-tree first argument stays unevaluated.
    assert_eq!(
      interpret("TreeInsert[5, Tree[9, None], {1}]").unwrap(),
      "TreeInsert[5, Tree[9, None], {1}]"
    );
  }
  // TreeDelete[tree, pos]: remove the subtree at pos.
  #[test]
  fn tree_delete() {
    let t = "Tree[1, {Tree[2, {4, 5}], 3}]";
    // Delete the first child.
    assert_eq!(
      interpret(&format!("TreeDelete[{t}, {{1}}]")).unwrap(),
      "Tree[1, {Tree[3, None]}]"
    );
    // Delete the second child, addressed by a bare integer.
    assert_eq!(
      interpret(&format!("TreeDelete[{t}, 2]")).unwrap(),
      "Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}]}]"
    );
    // A negative index counts from the end.
    assert_eq!(
      interpret(&format!("TreeDelete[{t}, {{-1}}]")).unwrap(),
      "Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}]}]"
    );
    // A nested position deletes a descendant; the parent keeps a (possibly
    // empty) children list rather than becoming a leaf.
    assert_eq!(
      interpret(&format!("TreeDelete[{t}, {{1, 1}}]")).unwrap(),
      "Tree[1, {Tree[2, {Tree[5, None]}], Tree[3, None]}]"
    );
    // Deleting a node's only child yields Tree[data, {}] (not a leaf).
    assert_eq!(
      interpret(
        "TreeLeafQ[TreeChildren[\
       TreeDelete[Tree[1, {Tree[2, {5}], 3}], {1, 1}]][[1]]]"
      )
      .unwrap(),
      "False"
    );
    // The root position {} leaves the expression unevaluated.
    assert_eq!(
      interpret(&format!("TreeDelete[{t}, {{}}]")).unwrap(),
      "TreeDelete[Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], \
       Tree[3, None]}], {}]"
    );
    // An out-of-range position leaves the expression unevaluated.
    assert_eq!(
      interpret(&format!("TreeDelete[{t}, {{5}}]")).unwrap(),
      "TreeDelete[Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], \
       Tree[3, None]}], {5}]"
    );
    // A non-tree first argument stays unevaluated.
    assert_eq!(
      interpret("TreeDelete[5, {1}]").unwrap(),
      "TreeDelete[5, {1}]"
    );
  }
  // TreeLevel[tree, spec]: subtrees at the selected levels, in post-order.
  #[test]
  fn tree_level() {
    let t = "Tree[1, {Tree[2, {4, 5}], 3}]";
    // Exact single levels.
    assert_eq!(
      interpret(&format!("TreeData /@ TreeLevel[{t}, {{0}}]")).unwrap(),
      "{1}"
    );
    assert_eq!(
      interpret(&format!("TreeData /@ TreeLevel[{t}, {{1}}]")).unwrap(),
      "{2, 3}"
    );
    assert_eq!(
      interpret(&format!("TreeData /@ TreeLevel[{t}, {{2}}]")).unwrap(),
      "{4, 5}"
    );
    // A bare positive integer n means levels 1..n; deeper levels come first.
    assert_eq!(
      interpret(&format!("TreeData /@ TreeLevel[{t}, 2]")).unwrap(),
      "{4, 5, 2, 3}"
    );
    // Infinity covers all proper subtrees (the root is excluded).
    assert_eq!(
      interpret(&format!("TreeData /@ TreeLevel[{t}, Infinity]")).unwrap(),
      "{4, 5, 2, 3}"
    );
    // A range including the root.
    assert_eq!(
      interpret(&format!("TreeData /@ TreeLevel[{t}, {{0, 1}}]")).unwrap(),
      "{2, 3, 1}"
    );
    // Negative level {-1} selects the leaves.
    assert_eq!(
      interpret(&format!("TreeData /@ TreeLevel[{t}, {{-1}}]")).unwrap(),
      "{4, 5, 3}"
    );
    // Bare negative integer -2 means {1, -2}.
    assert_eq!(
      interpret(&format!("TreeData /@ TreeLevel[{t}, -2]")).unwrap(),
      "{2}"
    );
    // Range up to Infinity.
    assert_eq!(
      interpret(&format!("TreeData /@ TreeLevel[{t}, {{2, Infinity}}]"))
        .unwrap(),
      "{4, 5}"
    );
    // Returns full subtree objects, not just data.
    assert_eq!(
      interpret(&format!("TreeLevel[{t}, {{1}}]")).unwrap(),
      "{Tree[2, {Tree[4, None], Tree[5, None]}], Tree[3, None]}"
    );
    // A leaf has no proper subtrees at level 1.
    assert_eq!(interpret("TreeLevel[Tree[9, None], {1}]").unwrap(), "{}");
    // Non-tree first argument stays unevaluated.
    assert_eq!(interpret("TreeLevel[5, {1}]").unwrap(), "TreeLevel[5, {1}]");
  }
  // TreeSelect[tree, crit]: pick subtrees (post-order) where crit is True.
  #[test]
  fn tree_select() {
    let t = "Tree[1, {Tree[2, {4, 5}], 3}]";
    // Subtrees whose root data is even, in post-order.
    assert_eq!(
      interpret(&format!("TreeSelect[{t}, EvenQ @* TreeData]")).unwrap(),
      "{Tree[4, None], Tree[2, {Tree[4, None], Tree[5, None]}]}"
    );
    // Odd-data subtrees include the root.
    assert_eq!(
      interpret(&format!("TreeSelect[{t}, OddQ @* TreeData]")).unwrap(),
      "{Tree[5, None], Tree[3, None], \
       Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], Tree[3, None]}]}"
    );
    // Limit to the first n matches.
    assert_eq!(
      interpret(&format!("TreeSelect[{t}, OddQ @* TreeData, 2]")).unwrap(),
      "{Tree[5, None], Tree[3, None]}"
    );
    // n = 0 yields the empty list.
    assert_eq!(
      interpret(&format!("TreeSelect[{t}, OddQ @* TreeData, 0]")).unwrap(),
      "{}"
    );
    // Infinity behaves like no limit.
    assert_eq!(
      interpret(&format!("TreeSelect[{t}, EvenQ @* TreeData, Infinity]"))
        .unwrap(),
      "{Tree[4, None], Tree[2, {Tree[4, None], Tree[5, None]}]}"
    );
    // Four-argument form restricts to a level spec, then takes the first n.
    assert_eq!(
      interpret(&format!("TreeSelect[{t}, EvenQ @* TreeData, {{2}}, 1]"))
        .unwrap(),
      "{Tree[4, None]}"
    );
    // Operator form TreeSelect[crit][tree].
    assert_eq!(
      interpret(&format!("TreeSelect[EvenQ @* TreeData][{t}]")).unwrap(),
      "{Tree[4, None], Tree[2, {Tree[4, None], Tree[5, None]}]}"
    );
    // A non-integer count leaves the expression unevaluated.
    assert_eq!(
      interpret(&format!("TreeSelect[{t}, EvenQ @* TreeData, {{2}}]")).unwrap(),
      "TreeSelect[Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], \
       Tree[3, None]}], EvenQ @* TreeData, {2}]"
    );
    // Non-tree first argument stays unevaluated.
    assert_eq!(
      interpret("TreeSelect[5, EvenQ]").unwrap(),
      "TreeSelect[5, EvenQ]"
    );
  }
  // TreeLeafQ[x]: True iff x is a leaf Tree[data, None], else False.
  #[test]
  fn tree_leaf_q() {
    // A leaf.
    assert_eq!(interpret("TreeLeafQ[Tree[5, None]]").unwrap(), "True");
    assert_eq!(interpret("TreeLeafQ[Tree[x, None]]").unwrap(), "True");
    // Inner nodes are not leaves.
    assert_eq!(
      interpret("TreeLeafQ[Tree[1, {Tree[2, {4, 5}], 3}]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("TreeLeafQ[Tree[2, {4, 5}]]").unwrap(), "False");
    // An empty children list is still not a leaf (only None is).
    assert_eq!(interpret("TreeLeafQ[Tree[5, {}]]").unwrap(), "False");
    // A non-tree is simply False (no message, not unevaluated).
    assert_eq!(interpret("TreeLeafQ[5]").unwrap(), "False");
    // It composes as a TreeSelect criterion.
    assert_eq!(
      interpret("TreeSelect[Tree[1, {Tree[2, {4, 5}], 3}], TreeLeafQ]")
        .unwrap(),
      "{Tree[4, None], Tree[5, None], Tree[3, None]}"
    );
  }
  // RootTree[tree, n]: keep the tree down to level n.
  #[test]
  fn root_tree() {
    let t = "Tree[1, {Tree[2, {4, 5}], 3}]";
    // The bare form (and n = 0) gives the root with truncated children ({}).
    assert_eq!(interpret(&format!("RootTree[{t}]")).unwrap(), "Tree[1, {}]");
    assert_eq!(
      interpret(&format!("RootTree[{t}, 0]")).unwrap(),
      "Tree[1, {}]"
    );
    // Down to level 1: an inner child loses its children ({}), a leaf child
    // keeps None.
    assert_eq!(
      interpret(&format!("RootTree[{t}, 1]")).unwrap(),
      "Tree[1, {Tree[2, {}], Tree[3, None]}]"
    );
    // n at or beyond the depth reproduces the whole tree.
    assert_eq!(
      interpret(&format!("RootTree[{t}, 2]")).unwrap(),
      "Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], Tree[3, None]}]"
    );
    assert_eq!(
      interpret(&format!("RootTree[{t}, Infinity]")).unwrap(),
      "Tree[1, {Tree[2, {Tree[4, None], Tree[5, None]}], Tree[3, None]}]"
    );
    // A leaf's root is the leaf itself (None stays None).
    assert_eq!(
      interpret("RootTree[Tree[9, None]]").unwrap(),
      "Tree[9, None]"
    );
    // Children that were already leaves keep None at the cutoff.
    assert_eq!(
      interpret("RootTree[Tree[1, {2, 3}], 1]").unwrap(),
      "Tree[1, {Tree[2, None], Tree[3, None]}]"
    );
    // Non-tree first argument stays unevaluated.
    assert_eq!(interpret("RootTree[5]").unwrap(), "RootTree[5]");
  }

  // ExpressionTree[expr] builds the canonical Tree form: the head of each
  // compound subexpression is the node data, atoms are Tree[atom, None] leaves.
  #[test]
  fn expression_tree_default_heads() {
    assert_eq!(
      interpret("ExpressionTree[a + b]").unwrap(),
      "Tree[Plus, {Tree[a, None], Tree[b, None]}]"
    );
    assert_eq!(
      interpret("ExpressionTree[f[g[x], y]]").unwrap(),
      "Tree[f, {Tree[g, {Tree[x, None]}], Tree[y, None]}]"
    );
    assert_eq!(interpret("ExpressionTree[5]").unwrap(), "Tree[5, None]");
    assert_eq!(
      interpret("ExpressionTree[{1, 2, 3}]").unwrap(),
      "Tree[List, {Tree[1, None], Tree[2, None], Tree[3, None]}]"
    );
    assert_eq!(
      interpret("ExpressionTree[a*b + c]").unwrap(),
      "Tree[Plus, {Tree[Times, {Tree[a, None], Tree[b, None]}], Tree[c, None]}]"
    );
  }

  // TreeExpression reconstructs the expression a tree represents — the inverse
  // of ExpressionTree.
  #[test]
  fn tree_expression_reconstructs() {
    assert_eq!(
      interpret("TreeExpression[Tree[Plus, {Tree[a, None], Tree[b, None]}]]")
        .unwrap(),
      "a + b"
    );
    // A leaf gives its data.
    assert_eq!(interpret("TreeExpression[Tree[5, None]]").unwrap(), "5");
    // Round-trips through ExpressionTree.
    assert_eq!(
      interpret("TreeExpression[ExpressionTree[a + b c]]").unwrap(),
      "a + b*c"
    );
    assert_eq!(
      interpret("TreeExpression[ExpressionTree[f[x, g[y]]]]").unwrap(),
      "f[x, g[y]]"
    );
    assert_eq!(
      interpret("TreeExpression[ExpressionTree[{1, 2, 3}]]").unwrap(),
      "{1, 2, 3}"
    );
    // A non-tree argument stays unevaluated.
    assert_eq!(
      interpret("TreeExpression[notATree]").unwrap(),
      "TreeExpression[notATree]"
    );
  }

  // TreeRules gives the nested-rule representation: a leaf becomes its data,
  // an inner node becomes data -> {rules of children}.
  #[test]
  fn tree_rules_nested() {
    assert_eq!(
      interpret("TreeRules[Tree[1, {Tree[2, None]}]]").unwrap(),
      "1 -> {2}"
    );
    assert_eq!(
      interpret(
        "TreeRules[Tree[1, {Tree[2, None], Tree[3, {Tree[4, None]}]}]]"
      )
      .unwrap(),
      "1 -> {2, 3 -> {4}}"
    );
    // A root leaf is just its data.
    assert_eq!(interpret("TreeRules[Tree[5, None]]").unwrap(), "5");
    // Deeper nesting.
    assert_eq!(
      interpret(
        "TreeRules[Tree[1, {Tree[2, {Tree[3, None], Tree[4, None]}]}]]"
      )
      .unwrap(),
      "1 -> {2 -> {3, 4}}"
    );
    // Composes with ExpressionTree.
    assert_eq!(
      interpret("TreeRules[ExpressionTree[a + b c]]").unwrap(),
      "Plus -> {a, Times -> {b, c}}"
    );
    // A non-tree argument stays unevaluated.
    assert_eq!(
      interpret("TreeRules[notATree]").unwrap(),
      "TreeRules[notATree]"
    );
  }

  // The optional structure argument selects the node data.
  #[test]
  fn expression_tree_structures() {
    assert_eq!(
      interpret("ExpressionTree[a + b, \"Subexpressions\"]").unwrap(),
      "Tree[a + b, {Tree[a, None], Tree[b, None]}]"
    );
    assert_eq!(
      interpret("ExpressionTree[f[g[x], y], \"Atoms\"]").unwrap(),
      "Tree[Null, {Tree[Null, {Tree[x, None]}], Tree[y, None]}]"
    );
    // HeadTrees turns a compound head into its own subtree.
    assert_eq!(
      interpret("ExpressionTree[(a[b])[c], \"HeadTrees\"]").unwrap(),
      "Tree[Tree[a, {Tree[b, None]}], {Tree[c, None]}]"
    );
  }

  // An invalid structure spec emits ExpressionTree::struct and stays unevaluated.
  #[test]
  fn expression_tree_invalid_structure() {
    assert_eq!(
      interpret("ExpressionTree[a + b, \"Foo\"]").unwrap(),
      "ExpressionTree[a + b, Foo]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "ExpressionTree::struct: Foo is not a valid expression structure."
      )),
      "expected struct message, got {msgs:?}"
    );
  }

  // The result round-trips through the existing Tree accessors.
  #[test]
  fn expression_tree_roundtrip() {
    assert_eq!(
      interpret("TreeData[ExpressionTree[a + b]]").unwrap(),
      "Plus"
    );
    assert_eq!(
      interpret("TreeLeafCount[ExpressionTree[f[g[x], y]]]").unwrap(),
      "2"
    );
  }

  // VertexOutComponent
  #[test]
  fn vertex_out_component_star() {
    let result = interpret("VertexOutComponent[StarGraph[4], 1]").unwrap();
    assert_eq!(result, "{1, 2, 3, 4}");
  }

  // ClosenessCentrality
  #[test]
  fn closeness_centrality_complete3() {
    assert_eq!(
      interpret("ClosenessCentrality[CompleteGraph[3]]").unwrap(),
      "{1., 1., 1.}"
    );
  }

  // Directed closeness uses (#reachable) / (sum of directed distances). On a
  // directed path the sink reaches nothing (0); undirected behavior unchanged.
  #[test]
  fn closeness_centrality_directed() {
    assert_eq!(
      interpret("ClosenessCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]]")
        .unwrap(),
      "{0.5, 0.6666666666666666, 1., 0.}"
    );
    // Strongly connected cycle.
    assert_eq!(
      interpret("ClosenessCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]")
        .unwrap(),
      "{0.6666666666666666, 0.6666666666666666, 0.6666666666666666}"
    );
    // Disconnected: each vertex reaches only its neighbor.
    assert_eq!(
      interpret("ClosenessCentrality[Graph[{1 <-> 2, 3 <-> 4}]]").unwrap(),
      "{1., 1., 1., 1.}"
    );
  }

  // EccentricityCentrality: 1 / vertex eccentricity, in vertex-list order.
  #[test]
  fn eccentricity_centrality_path3() {
    // Eccentricities 2, 1, 2 → reciprocals 0.5, 1., 0.5.
    assert_eq!(
      interpret("EccentricityCentrality[PathGraph[{1, 2, 3}]]").unwrap(),
      "{0.5, 1., 0.5}"
    );
  }
  #[test]
  fn eccentricity_centrality_complete_and_cycle() {
    assert_eq!(
      interpret("EccentricityCentrality[CompleteGraph[4]]").unwrap(),
      "{1., 1., 1., 1.}"
    );
    assert_eq!(
      interpret("EccentricityCentrality[CycleGraph[4]]").unwrap(),
      "{0.5, 0.5, 0.5, 0.5}"
    );
  }
  #[test]
  fn eccentricity_centrality_star_and_path5() {
    // Star center has eccentricity 1, leaves 2.
    assert_eq!(
      interpret("EccentricityCentrality[StarGraph[4]]").unwrap(),
      "{1., 0.5, 0.5, 0.5}"
    );
    // Path of 5: eccentricities 4, 3, 2, 3, 4.
    assert_eq!(
      interpret("EccentricityCentrality[PathGraph[{1, 2, 3, 4, 5}]]").unwrap(),
      "{0.25, 0.3333333333333333, 0.5, 0.3333333333333333, 0.25}"
    );
  }

  // ButterflyGraph
  #[test]
  fn butterfly_graph_basic() {
    // ButterflyGraph[n] has (n+1)*2^n vertices; ButterflyGraph[2] has 3*4 = 12
    assert_eq!(interpret("VertexCount[ButterflyGraph[2]]").unwrap(), "12");
  }

  // HalfNormalDistribution
  #[test]
  fn half_normal_distribution_basic() {
    assert_eq!(
      interpret("HalfNormalDistribution[1]").unwrap(),
      "HalfNormalDistribution[1]"
    );
  }
  #[test]
  fn half_normal_distribution_symbolic() {
    assert_eq!(
      interpret("HalfNormalDistribution[t]").unwrap(),
      "HalfNormalDistribution[t]"
    );
  }
  #[test]
  fn half_normal_distribution_pdf() {
    assert_eq!(
      interpret("PDF[HalfNormalDistribution[t], x]").unwrap(),
      "Piecewise[{{(2*t)/(E^((t^2*x^2)/Pi)*Pi), x > 0}}, 0]"
    );
  }
  #[test]
  fn half_normal_distribution_cdf() {
    assert_eq!(
      interpret("CDF[HalfNormalDistribution[t], x]").unwrap(),
      "Piecewise[{{Erf[(t*x)/Sqrt[Pi]], x > 0}}, 0]"
    );
  }
  // Raw moment E[x^k] = Pi^((k-1)/2) Gamma[(k+1)/2] / t^k, always a clean Pi
  // power. Previously unevaluated for k >= 3.
  #[test]
  fn half_normal_distribution_moments() {
    assert_eq!(
      interpret("Moment[HalfNormalDistribution[t], 1]").unwrap(),
      "t^(-1)"
    );
    assert_eq!(
      interpret("Moment[HalfNormalDistribution[t], 2]").unwrap(),
      "Pi/(2*t^2)"
    );
    assert_eq!(
      interpret("Moment[HalfNormalDistribution[t], 3]").unwrap(),
      "Pi/t^3"
    );
    assert_eq!(
      interpret("Moment[HalfNormalDistribution[t], 4]").unwrap(),
      "(3*Pi^2)/(4*t^4)"
    );
    assert_eq!(
      interpret("Moment[HalfNormalDistribution[t], 5]").unwrap(),
      "(2*Pi^2)/t^5"
    );
    assert_eq!(
      interpret("Moment[HalfNormalDistribution[2], 2]").unwrap(),
      "Pi/8"
    );
  }

  // PrincipalComponents
  #[test]
  fn principal_components_2x2() {
    assert_eq!(
      interpret("PrincipalComponents[{{1, 2}, {3, 4}}]").unwrap(),
      "{{Sqrt[2], 0}, {-Sqrt[2], 0}}"
    );
  }
  #[test]
  fn principal_components_3x2() {
    assert_eq!(
      interpret("PrincipalComponents[{{1, 2}, {3, 4}, {5, 6}}]").unwrap(),
      "{{2*Sqrt[2], 0}, {0, 0}, {-2*Sqrt[2], 0}}"
    );
  }
  #[test]
  fn principal_components_single_row() {
    assert_eq!(
      interpret("PrincipalComponents[{{1, 2}}]").unwrap(),
      "{{0, 0}}"
    );
  }
  #[test]
  fn principal_components_numerical() {
    let result =
      interpret("PrincipalComponents[N[{{1, 2}, {3, 4}, {5, 6}}]]").unwrap();
    assert!(result.contains("2.828427124746"));
  }

  // UnderscriptBox
  #[test]
  fn underscript_box_basic() {
    assert_eq!(
      interpret("UnderscriptBox[x, y]").unwrap(),
      "UnderscriptBox[x, y]"
    );
  }
  #[test]
  fn underscript_box_no_args() {
    assert_eq!(interpret("UnderscriptBox[]").unwrap(), "UnderscriptBox[]");
  }
  #[test]
  fn underscript_box_single_arg() {
    assert_eq!(interpret("UnderscriptBox[x]").unwrap(), "UnderscriptBox[x]");
  }
  #[test]
  fn underscript_box_three_args() {
    assert_eq!(
      interpret("UnderscriptBox[x, y, z]").unwrap(),
      "UnderscriptBox[x, y, z]"
    );
  }

  // MathieuSPrime
  #[test]
  fn mathieu_s_prime_symbolic() {
    assert_eq!(
      interpret("MathieuSPrime[a, q, z]").unwrap(),
      "MathieuSPrime[a, q, z]"
    );
  }
  #[test]
  fn mathieu_s_prime_no_args() {
    assert_eq!(interpret("MathieuSPrime[]").unwrap(), "MathieuSPrime[]");
  }
  #[test]
  fn mathieu_s_prime_in_expr() {
    assert_eq!(
      interpret("2 * MathieuSPrime[a, q, z]").unwrap(),
      "2*MathieuSPrime[a, q, z]"
    );
  }

  // SmithDecomposition
  #[test]
  fn smith_decomposition_2x2() {
    // SmithDecomposition returns {U, S, V} where U.M.V = S
    // S is the Smith normal form
    let result = interpret("SmithDecomposition[{{1, 2}, {3, 4}}]").unwrap();
    // Verify the Smith normal form (diagonal part)
    assert!(result.contains("{{1, 0}, {0, 2}}"));
    // Verify U.M.V = S
    let verify = interpret(
      "Module[{d = SmithDecomposition[{{1, 2}, {3, 4}}]}, d[[1]].{{1, 2}, {3, 4}}.d[[3]] == d[[2]]]",
    )
    .unwrap();
    assert_eq!(verify, "True");
  }
  #[test]
  fn smith_decomposition_identity() {
    assert_eq!(
      interpret("SmithDecomposition[{{1, 0}, {0, 1}}]").unwrap(),
      "{{{1, 0}, {0, 1}}, {{1, 0}, {0, 1}}, {{1, 0}, {0, 1}}}"
    );
  }
  #[test]
  fn smith_decomposition_3x3_verify() {
    let verify = interpret(
      "Module[{m = {{2, 4, 4}, {-6, 6, 12}, {10, -4, -16}}, d = SmithDecomposition[{{2, 4, 4}, {-6, 6, 12}, {10, -4, -16}}]}, d[[1]].m.d[[3]] == d[[2]]]",
    )
    .unwrap();
    assert_eq!(verify, "True");
  }

  #[test]
  fn smith_decomposition_destructured_module_pattern() {
    // The pattern shown in the SmithDecomposition usage docs: bind the
    // result, then check that u . m . v == r.
    assert_eq!(
      interpret(
        "Module[{m, u, r, v}, m = {{1, 2}, {3, 4}}; \
         {u, r, v} = SmithDecomposition[m]; u . m . v == r]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn smith_decomposition_non_square() {
    // Single-row matrix: Smith form is {{gcd(2,4,4), 0, 0}} == {{2, 0, 0}}.
    let verify = interpret(
      "Module[{m = {{2, 4, 4}}, d = SmithDecomposition[{{2, 4, 4}}]}, \
       {d[[1]].m.d[[3]] == d[[2]], d[[2]][[1, 1]]}]",
    )
    .unwrap();
    assert_eq!(verify, "{True, 2}");
  }

  #[test]
  fn smith_decomposition_singular_3x3() {
    // {{5,0,0},{0,0,0},{0,0,7}} is rank 2 with elementary divisors gcd=1
    // and lcm=35; the trailing diagonal entry must be 0.
    let verify = interpret(
      "Module[{m = {{5, 0, 0}, {0, 0, 0}, {0, 0, 7}}, \
         d = SmithDecomposition[{{5, 0, 0}, {0, 0, 0}, {0, 0, 7}}]}, \
         {d[[1]].m.d[[3]] == d[[2]], d[[2]][[1, 1]], d[[2]][[2, 2]], d[[2]][[3, 3]]}]"
    )
    .unwrap();
    assert_eq!(verify, "{True, 1, 35, 0}");
  }

  #[test]
  fn smith_decomposition_non_rational_emits_latm() {
    // wolframscript: `SmithDecomposition::latm: Matrix contains an entry
    // that is not rational.` Woxi must surface the same message and leave
    // the call unevaluated.
    let result =
      interpret("SmithDecomposition[{{Sqrt[2], 1}, {0, 1}}]").unwrap();
    assert_eq!(result, "SmithDecomposition[{{Sqrt[2], 1}, {0, 1}}]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("SmithDecomposition::latm")),
      "expected SmithDecomposition::latm warning, got: {msgs:?}"
    );
  }

  // ChromaticPolynomial
  #[test]
  fn chromatic_polynomial_complete_4() {
    assert_eq!(
      interpret("ChromaticPolynomial[CompleteGraph[4], k]").unwrap(),
      "-6*k + 11*k^2 - 6*k^3 + k^4"
    );
  }
  #[test]
  fn chromatic_polynomial_path_3() {
    assert_eq!(
      interpret("ChromaticPolynomial[PathGraph[{1,2,3}], k]").unwrap(),
      "k - 2*k^2 + k^3"
    );
  }
  #[test]
  fn chromatic_polynomial_star_4() {
    assert_eq!(
      interpret("ChromaticPolynomial[StarGraph[4], k]").unwrap(),
      "-k + 3*k^2 - 3*k^3 + k^4"
    );
  }
  #[test]
  fn chromatic_polynomial_single_vertex() {
    assert_eq!(
      interpret("ChromaticPolynomial[CompleteGraph[1], k]").unwrap(),
      "k"
    );
  }
  #[test]
  fn chromatic_polynomial_cycle_3() {
    // C_3 (triangle): k(k-1)(k-2) = k^3 - 3k^2 + 2k.
    assert_eq!(
      interpret("ChromaticPolynomial[CycleGraph[3], k]").unwrap(),
      "2*k - 3*k^2 + k^3"
    );
  }
  #[test]
  fn chromatic_polynomial_cycle_4() {
    // C_4: (k-1)^4 + (k-1).
    assert_eq!(
      interpret("ChromaticPolynomial[CycleGraph[4], k]").unwrap(),
      "-3*k + 6*k^2 - 4*k^3 + k^4"
    );
  }
  #[test]
  fn chromatic_polynomial_cycle_5() {
    assert_eq!(
      interpret("ChromaticPolynomial[CycleGraph[5], k]").unwrap(),
      "4*k - 10*k^2 + 10*k^3 - 5*k^4 + k^5"
    );
  }

  // ChiDistribution
  #[test]
  fn chi_distribution_basic() {
    assert_eq!(
      interpret("ChiDistribution[3]").unwrap(),
      "ChiDistribution[3]"
    );
  }
  #[test]
  fn chi_distribution_symbolic() {
    assert_eq!(
      interpret("ChiDistribution[n]").unwrap(),
      "ChiDistribution[n]"
    );
  }
  #[test]
  fn chi_distribution_pdf() {
    assert_eq!(
      interpret("PDF[ChiDistribution[n], x]").unwrap(),
      "Piecewise[{{(2^(1 - n/2)*x^(-1 + n))/(E^(x^2/2)*Gamma[n/2]), x > 0}}, 0]"
    );
  }
  #[test]
  fn chi_distribution_cdf() {
    assert_eq!(
      interpret("CDF[ChiDistribution[n], x]").unwrap(),
      "Piecewise[{{GammaRegularized[n/2, 0, x^2/2], x > 0}}, 0]"
    );
  }
  // Generalized 3-argument GammaRegularized: stays symbolic except the
  // elementary a == 1 case. Regression: it previously emitted ::argrx.
  #[test]
  fn gamma_regularized_three_arg() {
    assert_eq!(
      interpret("GammaRegularized[1, 0, 1]").unwrap(),
      "1 - E^(-1)"
    );
    assert_eq!(
      interpret("GammaRegularized[2, 1, 3]").unwrap(),
      "GammaRegularized[2, 1, 3]"
    );
  }

  // InverseGammaRegularized[a, q] has a real solution only for q in [0, 1]
  // (the range of GammaRegularized). Regression: an inexact q outside that
  // range used to return a spurious 0. (q > 1) or Infinity (q < 0) instead of
  // staying unevaluated, and an inexact q == 1 returned the exact integer 0.
  #[test]
  fn inverse_gamma_regularized_q_above_one_unevaluated() {
    assert_eq!(
      interpret("InverseGammaRegularized[0.5, 2]").unwrap(),
      "InverseGammaRegularized[0.5, 2]"
    );
    assert_eq!(
      interpret("InverseGammaRegularized[3, 1.5]").unwrap(),
      "InverseGammaRegularized[3, 1.5]"
    );
  }

  #[test]
  fn inverse_gamma_regularized_q_below_zero_unevaluated() {
    assert_eq!(
      interpret("InverseGammaRegularized[2, -0.5]").unwrap(),
      "InverseGammaRegularized[2, -0.5]"
    );
  }

  #[test]
  fn inverse_gamma_regularized_a_one_out_of_range_unevaluated() {
    assert_eq!(
      interpret("InverseGammaRegularized[1, 2.0]").unwrap(),
      "InverseGammaRegularized[1, 2.]"
    );
  }

  #[test]
  fn inverse_gamma_regularized_inexact_one_boundary_is_real() {
    assert_eq!(
      interpret("InverseGammaRegularized[2.0, 1.0]").unwrap(),
      "0."
    );
  }

  #[test]
  fn inverse_gamma_regularized_exact_one_boundary_is_integer() {
    assert_eq!(interpret("InverseGammaRegularized[2, 1]").unwrap(), "0");
  }

  // ResetDirectory
  #[test]
  fn reset_directory_restores_previous() {
    let tmp = temp_dir();
    let result = interpret(
      &format!("old = Directory[]; SetDirectory[\"{tmp}\"]; ResetDirectory[]; Directory[] == old"
    ))
    .unwrap();
    assert_eq!(result, "True");
  }
  #[test]
  fn reset_directory_returns_restored_dir() {
    let tmp = temp_dir();
    let result = interpret(
      &format!("old = Directory[]; SetDirectory[\"{tmp}\"]; restored = ResetDirectory[]; restored == old"
    ))
    .unwrap();
    assert_eq!(result, "True");
  }

  // MatrixPropertyDistribution
  #[test]
  fn matrix_property_distribution_basic() {
    assert_eq!(
      interpret("MatrixPropertyDistribution[x, y]").unwrap(),
      "MatrixPropertyDistribution[x, y]"
    );
  }
  #[test]
  fn matrix_property_distribution_no_args() {
    assert_eq!(
      interpret("MatrixPropertyDistribution[]").unwrap(),
      "MatrixPropertyDistribution[]"
    );
  }
  #[test]
  fn matrix_property_distribution_single_arg() {
    assert_eq!(
      interpret("MatrixPropertyDistribution[x]").unwrap(),
      "MatrixPropertyDistribution[x]"
    );
  }

  #[test]
  fn rename_file_basic() {
    // Clean up stale files from prior failed runs
    let src = temp_file("woxi_test_rename_src.txt");
    let dst = temp_file("woxi_test_rename_dst.txt");
    let _ = interpret(&format!(r#"Quiet[DeleteFile["{src}"]]"#));
    let _ = interpret(&format!(r#"Quiet[DeleteFile["{dst}"]]"#));
    // Create a temp file, rename it, check old doesn't exist and new does, clean up
    let result = interpret(&format!(
      r#"Block[{{src = CreateFile["{src}"]}},
        Close[src];
        RenameFile["{src}", "{dst}"];
        result = {{FileExistsQ["{src}"], FileExistsQ["{dst}"]}};
        DeleteFile["{dst}"];
        result]"#
    ))
    .unwrap();
    assert_eq!(result, "{False, True}");
  }

  #[test]
  fn rename_file_returns_dest_path() {
    let src = temp_file("woxi_test_rename_ret.txt");
    let dst = temp_file("woxi_test_rename_ret2.txt");
    // Clean up stale files from prior failed runs
    let _ = interpret(&format!(r#"Quiet[DeleteFile["{src}"]]"#));
    let _ = interpret(&format!(r#"Quiet[DeleteFile["{dst}"]]"#));
    let result = interpret(&format!(
      r#"Block[{{src = CreateFile["{src}"]}},
        Close[src];
        result = RenameFile["{src}", "{dst}"];
        DeleteFile["{dst}"];
        result]"#
    ))
    .unwrap();
    assert!(result.contains("woxi_test_rename_ret2.txt"));
  }

  #[test]
  fn rename_file_not_found() {
    let result =
      interpret(r#"RenameFile["woxi_nonexistent_file.txt", "dest.txt"]"#)
        .unwrap();
    assert_eq!(result, "$Failed");
  }

  #[test]
  fn substitution_system_list_mode() {
    assert_eq!(
      interpret("SubstitutionSystem[{0 -> {0, 1}, 1 -> {1, 0}}, {0}, 3]")
        .unwrap(),
      "{{0}, {0, 1}, {0, 1, 1, 0}, {0, 1, 1, 0, 1, 0, 0, 1}}"
    );
  }

  #[test]
  fn substitution_system_2d_mixed_block_sizes() {
    // Blocks of different sizes tile when every grid row agrees on the
    // block height and every grid column on the block width.
    assert_eq!(
      interpret(
        "FlattenAt[SubstitutionSystem[{3 -> {{1, 0}, {3, 2}}, \
         2 -> {{1}, {3}}, 1 -> {{3, 2}}, 0 -> {{3}}}, \
         ConstantArray[3, {1, 1}], {2}], 1]"
      )
      .unwrap(),
      "{{3, 2, 3}, {1, 0, 1}, {3, 2, 3}}"
    );
  }

  // Blocks that do not tile leave the step's ArrayFlatten unevaluated (with
  // ArrayFlatten::match), and every later step wraps it again.
  #[test]
  fn substitution_system_2d_incompatible_blocks_leave_array_flatten() {
    assert_eq!(
      interpret(
        "SubstitutionSystem[{1 -> {{1, 1}}, 0 -> {{0}, {0}}}, {{1, 0}}, 2]"
      )
      .unwrap(),
      "{{{1, 0}}, ArrayFlatten[{{{{1, 1}}, {{0}, {0}}}}, 2], \
       ArrayFlatten[ArrayFlatten[{{{{1, 1}}, {{0}, {0}}}}, 2], 2]}"
    );
  }

  #[test]
  fn array_flatten_blocks_must_tile() {
    woxi::clear_state();
    let result =
      woxi::interpret_with_stdout("ArrayFlatten[{{{{1, 1}}, {{0}, {0}}}}]")
        .unwrap();
    assert_eq!(result.result, "ArrayFlatten[{{{{1, 1}}, {{0}, {0}}}}]");
    assert_eq!(result.warnings.len(), 1);
    assert!(result.warnings[0].starts_with("ArrayFlatten::match:"));
    assert!(
      result.warnings[0]
        .ends_with("Here the condition fails for k = 1 and i_k = j_k = 1.")
    );
    assert_eq!(
      interpret("Quiet[ArrayFlatten[x]]").unwrap(),
      "ArrayFlatten[x]"
    );
  }

  #[test]
  fn sparse_array_positions_paired_with_values() {
    assert_eq!(
      interpret("Normal[SparseArray[{{1, 1}, {2, 3}} -> {7, 9}]]").unwrap(),
      "{{7, 0, 0}, {0, 0, 9}}"
    );
  }

  // An array-valued band places a block at its start (tiled over the box
  // when the band names its end); a lower-rank block's extra axes advance
  // with all of its levels.
  #[test]
  fn sparse_array_array_valued_bands() {
    assert_eq!(
      interpret(
        "{Normal[SparseArray[{Band[{1, 2, 1, 1}] -> {{{{1, 2}, {3, 4}}}}}]], \
         Normal[SparseArray[Band[{1, 1}, {3, 3}] -> {{1, 2}, {3, 4}}]], \
         Normal[SparseArray[Band[{1, 1}, {4, 4}] -> {{{1}}, {{2, 3}}}, {4, 4}]], \
         Normal[SparseArray[{Band[{1, 1, 1, 1}] -> {{{5, 6}}}, Band[{2, 2, 1, 1}] -> {{{7, 8}}}}]], \
         Normal[SparseArray[{Band[{1, 1, 1}] -> {{1, 2}, {3, 4}}}]]}"
      )
      .unwrap(),
      "{{{{{0, 0}, {0, 0}}, {{1, 2}, {3, 4}}}}, {{1, 2, 1}, {3, 4, 3}, {1, 2, 1}}, \
       {{1, 0, 0, 0}, {0, 2, 3, 0}, {0, 0, 0, 1}, {0, 0, 0, 0}}, \
       {{{{5, 0}, {0, 6}}, {{0, 0}, {0, 0}}}, {{{0, 0}, {0, 0}}, {{7, 0}, {0, 8}}}}, \
       {{{1, 0, 0}, {0, 2, 0}}, {{0, 3, 0}, {0, 0, 4}}}}"
    );
    let r = interpret_with_stdout(
      "Normal[SparseArray[Band[{2, 2}] -> {{1, 2}, {3, 4}}, {2, 2}]]",
    )
    .unwrap();
    assert_eq!(r.result, "{{0, 0}, {0, 1}}");
    assert!(
      r.warnings
        .iter()
        .any(|w| w.starts_with("SparseArray::bndtr"))
    );
  }

  // A SparseArray's level-1 parts are its elements or (sparse) rows, as Part
  // gives them; a list of SparseArrays builds one array.
  #[test]
  fn sparse_array_level_one_parts() {
    assert_eq!(
      interpret(
        "s = SparseArray[{{1, 2, 0}, {0, 3, 4}}]; v = SparseArray[{0, 5, 0, 7}]; \
         Normal /@ {Plus @@ s, Apply[List, s], First[s], Last[v], \
         MapIndexed[f, s], Select[v, # > 1 &], Accumulate[v], Thread[f[v]], \
         Map[f, s, {2}], Apply[Plus, s, {1}], \
         SparseArray[{SparseArray[{1, 0}], SparseArray[{0, 2}]}]}"
      )
      .unwrap(),
      "{{1, 5, 4}, {{1, 2, 0}, {0, 3, 4}}, {1, 2, 0}, 7, \
       {f[{1, 2, 0}, {1}], f[{0, 3, 4}, {2}]}, {5, 7}, {0, 5, 5, 12}, {f[0], f[5], f[0], f[7]}, \
       {{f[1], f[2], f[0]}, {f[0], f[3], f[4]}}, {3, 7}, {{1, 0}, {0, 2}}}"
    );
    assert_eq!(
      interpret("Head /@ {First[s], MapIndexed[f, s][[1, 1]]}").unwrap(),
      "{SparseArray, SparseArray}"
    );
  }

  // Integer positions paired with a value list are vector positions; with a
  // single value they are one matrix position.
  #[test]
  fn sparse_array_integer_positions_paired_with_values() {
    assert_eq!(
      interpret(
        "{Normal[SparseArray[{3} -> {1}]], Normal[SparseArray[{3, 1} -> {5, 6}, 4]], Normal[SparseArray[{3, 1} -> 7]]}"
      )
      .unwrap(),
      "{{0, 0, 1}, {6, 0, 5, 0}, {{0}, {0}, {7}}}"
    );
  }

  // A `{_, _}` rule matches every position: it sets the background, and
  // the rules after it neither take effect nor size the array.
  #[test]
  fn sparse_array_blank_position_rule_sets_background() {
    assert_eq!(
      interpret("Normal[SparseArray[{{1, 1} -> 1, {_, _} -> 5, {2, 2} -> 3}]]")
        .unwrap(),
      "{{1}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{{2, 2} -> 3, {_, _} -> 5}]]").unwrap(),
      "{{5, 5}, {5, 3}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{{_, _} -> 5, {2, 2} -> 3}]]").unwrap(),
      "SparseArray[{{_, _} -> 5, {2, 2} -> 3}]"
    );
    // Other pattern rules leave the sizing to the explicit positions.
    assert_eq!(
      interpret(
        "Normal[SparseArray[{{1, 2} -> 1, {i_, j_} /; i > j -> 7, {3, 3} -> 3}]]"
      )
      .unwrap(),
      "{{0, 1, 0}, {7, 0, 0}, {7, 7, 3}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[Keys[#] -> Values[#]]] &[ArrayRules[{{1, 0}, {0, 2}}]]")
        .unwrap(),
      "{{1, 0}, {0, 2}}"
    );
  }

  #[test]
  fn substitution_system_list_mode_step0() {
    assert_eq!(
      interpret("SubstitutionSystem[{0 -> {0, 1}, 1 -> {1, 0}}, {0}, 0]")
        .unwrap(),
      "{{0}}"
    );
  }

  #[test]
  fn substitution_system_string_mode() {
    assert_eq!(
      interpret(r#"SubstitutionSystem[{"A" -> "AB", "B" -> "A"}, "A", 4]"#)
        .unwrap(),
      "{A, AB, ABA, ABAAB, ABAABABA}"
    );
  }

  #[test]
  fn substitution_system_string_multi_char_init() {
    assert_eq!(
      interpret(r#"SubstitutionSystem[{"A" -> "AB", "B" -> "A"}, "AB", 2]"#)
        .unwrap(),
      "{AB, ABA, ABAAB}"
    );
  }

  #[test]
  fn substitution_system_symbols() {
    assert_eq!(
      interpret("SubstitutionSystem[{a -> {a, b}, b -> {a}}, {a}, 3]").unwrap(),
      "{{a}, {a, b}, {a, b, a}, {a, b, a, a, b}}"
    );
  }

  // A rule replacing a cell with a matrix is a 2D substitution: every cell
  // expands into a block and the blocks tile, so an m x n grid whose cells
  // expand to p x q becomes (m*p) x (n*q). Verified against wolframscript.
  #[test]
  fn substitution_system_two_dimensional() {
    assert_eq!(
      interpret(
        "SubstitutionSystem[{1 -> {{1, 0}, {1, 1}}, 0 -> {{0, 0}, {0, 0}}}, \
         {{1}}, 2]"
      )
      .unwrap(),
      "{{{1}}, {{1, 0}, {1, 1}}, \
       {{1, 0, 0, 0}, {1, 1, 0, 0}, {1, 0, 1, 0}, {1, 1, 1, 1}}}"
    );
  }

  // Without a step count only one step runs, and just the new state comes
  // back rather than the whole history.
  #[test]
  fn substitution_system_one_step_forms() {
    assert_eq!(
      interpret("SubstitutionSystem[{1 -> {1, 0}, 0 -> {1}}, {1}]").unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret(r#"SubstitutionSystem[{"A" -> "AB"}, "A"]"#).unwrap(),
      "AB"
    );
    // The operator form does the same.
    assert_eq!(
      interpret("SubstitutionSystem[{1 -> {1, 0}, 0 -> {1}}][{1}]").unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret(r#"SubstitutionSystem[{"A" -> "AB"}]["A"]"#).unwrap(),
      "AB"
    );
    assert_eq!(
      interpret(
        "SubstitutionSystem[{1 -> {{1, 0}, {1, 1}}, \
         0 -> {{0, 0}, {0, 0}}}][{{1}}]"
      )
      .unwrap(),
      "{{1, 0}, {1, 1}}"
    );
  }

  // `{n}` asks for the state at step n alone, still wrapped in a list.
  #[test]
  fn substitution_system_single_step_spec() {
    assert_eq!(
      interpret("SubstitutionSystem[{1 -> {1, 0}}, {1}, {2}]").unwrap(),
      "{{1, 0, 0}}"
    );
    assert_eq!(
      interpret(r#"SubstitutionSystem[{"A" -> "AB", "B" -> "A"}, "A", {3}]"#)
        .unwrap(),
      "{ABAAB}"
    );
  }

  #[test]
  fn inverse_gamma_distribution_head() {
    assert_eq!(
      interpret("InverseGammaDistribution[2, 3]").unwrap(),
      "InverseGammaDistribution[2, 3]"
    );
  }

  #[test]
  fn inverse_gamma_distribution_pdf() {
    assert_eq!(
      interpret("PDF[InverseGammaDistribution[a, b], x]").unwrap(),
      "Piecewise[{{(b/x)^a/(E^(b/x)*x*Gamma[a]), x > 0}}, 0]"
    );
  }

  #[test]
  fn inverse_gamma_distribution_cdf() {
    assert_eq!(
      interpret("CDF[InverseGammaDistribution[a, b], x]").unwrap(),
      "Piecewise[{{GammaRegularized[a, b/x], x > 0}}, 0]"
    );
  }

  #[test]
  fn end_of_line_inert() {
    assert_eq!(interpret("EndOfLine[]").unwrap(), "EndOfLine[]");
    assert_eq!(interpret("EndOfLine[x]").unwrap(), "EndOfLine[x]");
  }

  #[test]
  fn row_lines_inert() {
    assert_eq!(interpret("RowLines[True]").unwrap(), "RowLines[True]");
  }

  #[test]
  fn delete_contents_inert() {
    assert_eq!(
      interpret("DeleteContents[True]").unwrap(),
      "DeleteContents[True]"
    );
  }

  #[test]
  fn column_spacings_inert() {
    assert_eq!(interpret("ColumnSpacings[1]").unwrap(), "ColumnSpacings[1]");
  }

  #[test]
  fn criterion_function_inert() {
    assert_eq!(
      interpret("CriterionFunction[x]").unwrap(),
      "CriterionFunction[x]"
    );
  }

  #[test]
  fn interval_markers_inert() {
    assert_eq!(
      interpret("IntervalMarkers[x]").unwrap(),
      "IntervalMarkers[x]"
    );
  }

  #[test]
  fn logistic_distribution_head() {
    assert_eq!(
      interpret("LogisticDistribution[m, s]").unwrap(),
      "LogisticDistribution[m, s]"
    );
  }

  #[test]
  fn logistic_distribution_default() {
    assert_eq!(
      interpret("LogisticDistribution[]").unwrap(),
      "LogisticDistribution[0, 1]"
    );
  }

  #[test]
  fn logistic_distribution_pdf() {
    assert_eq!(
      interpret("PDF[LogisticDistribution[m, s], x]").unwrap(),
      "E^((m - x)/s)/((1 + E^((m - x)/s))^2*s)"
    );
  }

  #[test]
  fn logistic_distribution_cdf() {
    assert_eq!(
      interpret("CDF[LogisticDistribution[m, s], x]").unwrap(),
      "(1 + E^((m - x)/s))^(-1)"
    );
  }

  #[test]
  fn inverse_chi_square_distribution_head() {
    assert_eq!(
      interpret("InverseChiSquareDistribution[5]").unwrap(),
      "InverseChiSquareDistribution[5]"
    );
  }

  #[test]
  fn inverse_chi_square_distribution_pdf() {
    assert_eq!(
      interpret("PDF[InverseChiSquareDistribution[n], x]").unwrap(),
      "Piecewise[{{(x^(-1))^(1 + n/2)/(2^(n/2)*E^(1/(2*x))*Gamma[n/2]), x > 0}}, 0]"
    );
  }

  #[test]
  fn inverse_chi_square_distribution_cdf() {
    assert_eq!(
      interpret("CDF[InverseChiSquareDistribution[n], x]").unwrap(),
      "Piecewise[{{GammaRegularized[n/2, 1/(2*x)], x > 0}}, 0]"
    );
  }

  #[test]
  fn frechet_distribution_head() {
    assert_eq!(
      interpret("FrechetDistribution[2, 3]").unwrap(),
      "FrechetDistribution[2, 3]"
    );
  }

  #[test]
  fn frechet_distribution_pdf() {
    let result = interpret("PDF[FrechetDistribution[a, b], x]").unwrap();
    assert!(result.starts_with("Piecewise["));
    assert!(result.contains("x > 0"));
  }

  #[test]
  fn frechet_distribution_cdf() {
    let result = interpret("CDF[FrechetDistribution[a, b], x]").unwrap();
    assert!(result.starts_with("Piecewise["));
    assert!(result.contains("x > 0"));
  }

  #[test]
  fn frechet_distribution_3arg_head() {
    assert_eq!(
      interpret("FrechetDistribution[2, 3, 5]").unwrap(),
      "FrechetDistribution[2, 3, 5]"
    );
  }

  #[test]
  fn frechet_distribution_3arg_mean() {
    assert_eq!(
      interpret("Mean[FrechetDistribution[a, b, c]]").unwrap(),
      "Piecewise[{{c + b*Gamma[1 - a^(-1)], 1 < a}}, Infinity]"
    );
  }

  #[test]
  fn frechet_distribution_3arg_variance() {
    assert_eq!(
      interpret("Variance[FrechetDistribution[a, b, c]]").unwrap(),
      "Piecewise[{{b^2*(Gamma[1 - 2/a] - Gamma[1 - a^(-1)]^2), a > 2}}, Infinity]"
    );
  }

  #[test]
  fn frechet_distribution_3arg_median() {
    assert_eq!(
      interpret("Median[FrechetDistribution[a, b, c]]").unwrap(),
      "c + b/Log[2]^a^(-1)"
    );
  }

  #[test]
  fn frechet_distribution_3arg_pdf() {
    let result = interpret("PDF[FrechetDistribution[a, b, c], x]").unwrap();
    assert!(result.starts_with("Piecewise["));
    assert!(result.contains("x > c"));
  }

  #[test]
  fn frechet_distribution_3arg_cdf() {
    let result = interpret("CDF[FrechetDistribution[a, b, c], x]").unwrap();
    assert!(result.starts_with("Piecewise["));
    assert!(result.contains("x > c"));
  }

  #[test]
  fn extreme_value_distribution_head() {
    assert_eq!(
      interpret("ExtremeValueDistribution[1, 2]").unwrap(),
      "ExtremeValueDistribution[1, 2]"
    );
  }

  #[test]
  fn extreme_value_distribution_pdf() {
    assert_eq!(
      interpret("PDF[ExtremeValueDistribution[a, b], x]").unwrap(),
      "E^(-E^((a - x)/b) + (a - x)/b)/b"
    );
  }

  #[test]
  fn extreme_value_distribution_cdf() {
    assert_eq!(
      interpret("CDF[ExtremeValueDistribution[a, b], x]").unwrap(),
      "E^(-E^((a - x)/b))"
    );
  }

  #[test]
  fn knight_tour_graph_vertex_count() {
    assert_eq!(
      interpret("Length[VertexList[KnightTourGraph[3, 3]]]").unwrap(),
      "9"
    );
  }

  #[test]
  fn knight_tour_graph_edge_count() {
    assert_eq!(
      interpret("Length[EdgeList[KnightTourGraph[3, 3]]]").unwrap(),
      "8"
    );
  }

  #[test]
  fn knight_tour_graph_5x5() {
    assert_eq!(
      interpret("Length[VertexList[KnightTourGraph[5, 5]]]").unwrap(),
      "25"
    );
  }

  #[test]
  fn knight_tour_graph_edges_2x3() {
    assert_eq!(
      interpret("EdgeList[KnightTourGraph[2, 3]]").unwrap(),
      "{1  6, 3  4}"
    );
  }

  #[test]
  fn file_extension_basic() {
    assert_eq!(interpret(r#"FileExtension["hello.txt"]"#).unwrap(), "txt");
  }

  #[test]
  fn file_extension_multi() {
    assert_eq!(interpret(r#"FileExtension["file.tar.gz"]"#).unwrap(), "gz");
  }

  #[test]
  fn file_extension_none() {
    assert_eq!(interpret(r#"FileExtension["noext"]"#).unwrap(), "");
  }

  #[test]
  fn file_base_name_basic() {
    assert_eq!(interpret(r#"FileBaseName["file.txt"]"#).unwrap(), "file");
  }

  #[test]
  fn file_base_name_with_path() {
    assert_eq!(
      interpret(r#"FileBaseName["/path/to/file.txt"]"#).unwrap(),
      "file"
    );
  }

  #[test]
  fn file_base_name_multi_extension() {
    assert_eq!(
      interpret(r#"FileBaseName["file.tar.gz"]"#).unwrap(),
      "file.tar"
    );
  }

  #[test]
  fn file_base_name_no_extension() {
    assert_eq!(interpret(r#"FileBaseName["noext"]"#).unwrap(), "noext");
  }

  #[test]
  fn file_base_name_hidden_file() {
    assert_eq!(interpret(r#"FileBaseName[".hidden"]"#).unwrap(), ".hidden");
  }

  #[test]
  fn file_base_name_empty() {
    assert_eq!(interpret(r#"FileBaseName[""]"#).unwrap(), "");
  }

  #[test]
  fn file_base_name_non_string() {
    assert_eq!(
      interpret(r#"FileBaseName[123]"#).unwrap(),
      "FileBaseName[123]"
    );
  }

  #[test]
  fn file_base_name_path_with_multi_ext() {
    assert_eq!(interpret(r#"FileBaseName["a/b/c.d.e"]"#).unwrap(), "c.d");
  }

  #[test]
  fn create_directory_basic() {
    let dir = temp_file("woxi_test_create_dir_basic");
    // Clean up if left over from previous test
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
      interpret(&format!(r#"CreateDirectory["{dir}"]"#)).unwrap(),
      dir
    );
    assert!(std::path::Path::new(&dir).is_dir());
    std::fs::remove_dir_all(&dir).unwrap();
  }

  #[test]
  fn create_directory_nested() {
    let dir = temp_file("woxi_test_create_dir_nested/sub1/sub2");
    let base = temp_file("woxi_test_create_dir_nested");
    let _ = std::fs::remove_dir_all(&base);
    assert_eq!(
      interpret(&format!(r#"CreateDirectory["{dir}"]"#)).unwrap(),
      dir
    );
    assert!(std::path::Path::new(&dir).is_dir());
    std::fs::remove_dir_all(&base).unwrap();
  }

  #[test]
  fn create_directory_already_exists() {
    let dir = temp_file("woxi_test_create_dir_exists");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let result = interpret(&format!(r#"CreateDirectory["{dir}"]"#)).unwrap();
    assert_eq!(result, "$Failed");
    std::fs::remove_dir_all(&dir).unwrap();
  }

  #[test]
  fn create_directory_no_args() {
    let result = interpret("CreateDirectory[]").unwrap();
    // Should return the path of a freshly created temp directory. The
    // separator is platform-specific (`\` on Windows), so check the file
    // name rather than a slash-prefixed substring.
    let path = std::path::Path::new(&result);
    assert!(
      path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("woxi_")),
      "Expected a woxi_* temp path, got: {result}"
    );
    assert!(path.is_dir(), "Expected an existing directory: {result}");
    let _ = std::fs::remove_dir_all(path);
  }

  /// Every call creates a *new* directory. Regression: the name was fixed
  /// per process, so a second call handed back the first one's directory —
  /// deleting one then made the other's disappear underneath it.
  #[test]
  fn create_directory_no_args_is_a_fresh_directory_each_time() {
    let first = interpret("CreateDirectory[]").unwrap();
    let second = interpret("CreateDirectory[]").unwrap();
    assert_ne!(first, second, "the same directory was handed out twice");
    for dir in [&first, &second] {
      assert!(std::path::Path::new(dir).is_dir(), "{dir} was not created");
      std::fs::remove_dir_all(dir).ok();
    }
    // Deleting one leaves the other alone.
    assert_eq!(
      interpret(
        "a = CreateDirectory[]; b = CreateDirectory[]; DeleteDirectory[a]; \
         out = {DirectoryQ[a], DirectoryQ[b]}; DeleteDirectory[b]; out"
      )
      .unwrap(),
      "{False, True}"
    );
  }

  #[test]
  fn create_directory_non_string() {
    assert_eq!(interpret("CreateDirectory[123]").unwrap(), "$Failed");
  }

  #[test]
  fn copy_file_basic() {
    let src = temp_file("woxi_test_copy_src.txt");
    let dst = temp_file("woxi_test_copy_dst.txt");
    let _ = std::fs::remove_file(&dst);
    std::fs::write(&src, "hello").unwrap();
    assert_eq!(
      interpret(&format!(r#"CopyFile["{src}", "{dst}"]"#)).unwrap(),
      dst
    );
    assert_eq!(std::fs::read_to_string(&dst).unwrap(), "hello");
    std::fs::remove_file(&src).unwrap();
    std::fs::remove_file(&dst).unwrap();
  }

  #[test]
  fn copy_file_source_not_found() {
    let src = temp_file("woxi_nonexistent_file");
    let dst = temp_file("woxi_out");
    let result = interpret(&format!(r#"CopyFile["{src}", "{dst}"]"#)).unwrap();
    assert_eq!(result, "$Failed");
  }

  #[test]
  fn copy_file_dest_exists() {
    let src = temp_file("woxi_test_copy_exists_src.txt");
    let dst = temp_file("woxi_test_copy_exists_dst.txt");
    std::fs::write(&src, "hello").unwrap();
    std::fs::write(&dst, "world").unwrap();
    let result = interpret(&format!(r#"CopyFile["{src}", "{dst}"]"#)).unwrap();
    assert_eq!(result, "$Failed");
    std::fs::remove_file(&src).unwrap();
    std::fs::remove_file(&dst).unwrap();
  }

  #[test]
  fn copy_file_non_string_args() {
    assert_eq!(interpret("CopyFile[x, y]").unwrap(), "CopyFile[x, y]");
  }

  #[test]
  fn betweenness_centrality_line() {
    assert_eq!(
      interpret("BetweennessCentrality[Graph[{1,2,3},{1  2,2  3}]]").unwrap(),
      "{0., 1., 0.}"
    );
  }

  #[test]
  fn betweenness_centrality_star() {
    assert_eq!(
      interpret("BetweennessCentrality[StarGraph[5]]").unwrap(),
      "{6., 0., 0., 0., 0.}"
    );
  }

  #[test]
  fn local_clustering_coefficient_triangle() {
    assert_eq!(
      interpret(
        "LocalClusteringCoefficient[Graph[{1,2,3},{1  2,2  3,1  3}]]"
      )
      .unwrap(),
      "{1, 1, 1}"
    );
  }

  #[test]
  fn local_clustering_coefficient_square() {
    assert_eq!(
      interpret(
        "LocalClusteringCoefficient[Graph[{1,2,3,4},{1  2,2  3,3  4,1  4}]]"
      )
      .unwrap(),
      "{0, 0, 0, 0}"
    );
  }

  #[test]
  fn batch_inert_symbols() {
    // Test a batch of inert symbolic heads
    assert_eq!(interpret("AnyOrder[x, y]").unwrap(), "AnyOrder[x, y]");
    assert_eq!(
      interpret("IntervalMarkersStyle[x]").unwrap(),
      "IntervalMarkersStyle[x]"
    );
    assert_eq!(interpret("HatchFilling[x]").unwrap(), "HatchFilling[x]");
    assert_eq!(
      interpret("IncludeConstantBasis[x]").unwrap(),
      "IncludeConstantBasis[x]"
    );
    assert_eq!(interpret("HeaderLines[x]").unwrap(), "HeaderLines[x]");
    assert_eq!(interpret("SelfLoopStyle[x]").unwrap(), "SelfLoopStyle[x]");
    assert_eq!(interpret("ScaleDivisions[x]").unwrap(), "ScaleDivisions[x]");
    assert_eq!(
      interpret("ColumnAlignments[x]").unwrap(),
      "ColumnAlignments[x]"
    );
    assert_eq!(
      interpret("ExtentElementFunction[x]").unwrap(),
      "ExtentElementFunction[x]"
    );
    assert_eq!(interpret("Subset[x, y]").unwrap(), "x \u{2282} y");
    assert_eq!(interpret("TargetUnits[x]").unwrap(), "TargetUnits[x]");
    assert_eq!(interpret("RowSpacings[x]").unwrap(), "RowSpacings[x]");
    assert_eq!(interpret("PassEventsUp[x]").unwrap(), "PassEventsUp[x]");
    assert_eq!(
      interpret("NormalsFunction[x]").unwrap(),
      "NormalsFunction[x]"
    );
    assert_eq!(interpret("StartOfLine[x]").unwrap(), "StartOfLine[x]");
    assert_eq!(interpret("LeftArrow[x, y]").unwrap(), "x \u{2190} y");
    assert_eq!(interpret("DotEqual[x, y]").unwrap(), "x \u{2250} y");
    assert_eq!(interpret("NumberMarks[x]").unwrap(), "NumberMarks[x]");
  }

  #[test]
  fn weakly_connected_components_directed() {
    assert_eq!(
      interpret("WeaklyConnectedComponents[Graph[{1,2,3,4,5},{1  2,3  4}]]")
        .unwrap(),
      "{{2, 1}, {4, 3}, {5}}"
    );
  }

  #[test]
  fn weakly_connected_components_undirected() {
    assert_eq!(
      interpret("WeaklyConnectedComponents[Graph[{1,2,3,4,5},{1  2,3  4}]]")
        .unwrap(),
      "{{2, 1}, {4, 3}, {5}}"
    );
  }

  #[test]
  fn weakly_connected_components_undirected_ascending_order() {
    // For an undirected graph the component vertices stay in ascending order
    // (they were being reversed). Matches wolframscript.
    assert_eq!(
      interpret("WeaklyConnectedComponents[CycleGraph[3]]").unwrap(),
      "{{1, 2, 3}}"
    );
    assert_eq!(
      interpret("WeaklyConnectedComponents[CompleteGraph[4]]").unwrap(),
      "{{1, 2, 3, 4}}"
    );
    // Directed graphs keep Wolfram's reversed component order.
    assert_eq!(
      interpret("WeaklyConnectedComponents[Graph[{1->2, 3->4}]]").unwrap(),
      "{{2, 1}, {4, 3}}"
    );
  }

  #[test]
  fn gompertz_makeham_distribution_head() {
    assert_eq!(
      interpret("GompertzMakehamDistribution[l, x0]").unwrap(),
      "GompertzMakehamDistribution[l, x0]"
    );
  }

  #[test]
  fn gompertz_makeham_distribution_pdf() {
    let result =
      interpret("PDF[GompertzMakehamDistribution[l, x0], x]").unwrap();
    assert!(result.starts_with("Piecewise["));
    assert!(result.contains("x >= 0"));
  }

  #[test]
  fn gompertz_makeham_distribution_cdf() {
    let result =
      interpret("CDF[GompertzMakehamDistribution[l, x0], x]").unwrap();
    assert!(result.starts_with("Piecewise["));
    assert!(result.contains("x >= 0"));
  }

  #[test]
  fn mixed_radix_inert() {
    assert_eq!(
      interpret("MixedRadix[{24, 60, 60}]").unwrap(),
      "MixedRadix[{24, 60, 60}]"
    );
  }

  #[test]
  fn xml_object_inert() {
    assert_eq!(
      interpret(r#"XMLObject["Document"][x]"#).unwrap(),
      "XMLObject[Document][x]"
    );
  }

  #[test]
  fn underoverscript_box_inert() {
    assert_eq!(
      interpret("UnderoverscriptBox[x, y, z]").unwrap(),
      "UnderoverscriptBox[x, y, z]"
    );
  }

  #[test]
  fn inverse_gaussian_distribution_head() {
    assert_eq!(
      interpret("InverseGaussianDistribution[m, l]").unwrap(),
      "InverseGaussianDistribution[m, l]"
    );
  }

  #[test]
  fn inverse_gaussian_distribution_pdf() {
    let result =
      interpret("PDF[InverseGaussianDistribution[m, l], x]").unwrap();
    assert!(result.starts_with("Piecewise["));
    assert!(result.contains("x > 0"));
  }

  #[test]
  fn inverse_gaussian_distribution_cdf() {
    let result =
      interpret("CDF[InverseGaussianDistribution[m, l], x]").unwrap();
    assert!(result.starts_with("Piecewise["));
    assert!(result.contains("x > 0"));
  }
}

mod option_symbols_batch {
  use super::*;

  #[test]
  fn template_slot() {
    assert_eq!(interpret("TemplateSlot[1]").unwrap(), "TemplateSlot[1]");
  }

  #[test]
  fn trace_depth() {
    assert_eq!(interpret("TraceDepth[0]").unwrap(), "TraceDepth[0]");
  }

  #[test]
  fn mean_around() {
    // Non-list arg stays unevaluated.
    assert_eq!(interpret("MeanAround[0]").unwrap(), "MeanAround[0]");
  }

  #[test]
  fn mean_around_list() {
    // MeanAround[{x1, ..., xn}] = Around[N[Mean], N[StdDev/Sqrt[n]]].
    // For {1, 2, 3, 4, 3, 2, 1}: mean = 16/7, stderr = Sqrt[26/147].
    assert_eq!(
      interpret("MeanAround[{1, 2, 3, 4, 3, 2, 1}]").unwrap(),
      "Around[2.2857142857142856, 0.42056004125370694]"
    );
  }

  #[test]
  fn mean_around_real_list() {
    // {1., 2., 3.}: mean = 2, stderr = 1/Sqrt[3] ≈ 0.5773502691896258.
    let result = interpret("MeanAround[{1., 2., 3.}]").unwrap();
    // Match Wolfram's output Around[2., 0.5773502691896258].
    assert!(
      result.starts_with("Around[2.,") && result.contains("0.577350269189"),
      "got {result}"
    );
  }

  #[test]
  fn sector_spacing() {
    assert_eq!(interpret("SectorSpacing[0]").unwrap(), "SectorSpacing[0]");
  }

  #[test]
  fn polar_axes_origin() {
    assert_eq!(
      interpret("PolarAxesOrigin[0]").unwrap(),
      "PolarAxesOrigin[0]"
    );
  }

  #[test]
  fn dihedral_group() {
    assert_eq!(interpret("DihedralGroup[3]").unwrap(), "DihedralGroup[3]");
    assert_eq!(interpret("DihedralGroup[10]").unwrap(), "DihedralGroup[10]");
  }

  #[test]
  fn alternating_group() {
    assert_eq!(
      interpret("AlternatingGroup[4]").unwrap(),
      "AlternatingGroup[4]"
    );
  }

  #[test]
  fn watts_strogatz_graph_distribution() {
    assert_eq!(
      interpret("WattsStrogatzGraphDistribution[10, 0.5]").unwrap(),
      "WattsStrogatzGraphDistribution[10, 0.5]"
    );
  }

  #[test]
  fn barabasi_albert_graph_distribution() {
    assert_eq!(
      interpret("BarabasiAlbertGraphDistribution[10, 2]").unwrap(),
      "BarabasiAlbertGraphDistribution[10, 2]"
    );
  }

  #[test]
  fn spatial_graph_distribution() {
    assert_eq!(
      interpret("SpatialGraphDistribution[10, 0.3]").unwrap(),
      "SpatialGraphDistribution[10, 0.3]"
    );
  }

  #[test]
  fn uniform_graph_distribution() {
    assert_eq!(
      interpret("UniformGraphDistribution[10, 20]").unwrap(),
      "UniformGraphDistribution[10, 20]"
    );
  }

  #[test]
  fn bounded_region_q_bounded() {
    assert_eq!(interpret("BoundedRegionQ[Disk[]]").unwrap(), "True");
    assert_eq!(interpret("BoundedRegionQ[Ball[]]").unwrap(), "True");
    assert_eq!(interpret("BoundedRegionQ[Rectangle[]]").unwrap(), "True");
    assert_eq!(interpret("BoundedRegionQ[Circle[]]").unwrap(), "True");
    assert_eq!(interpret("BoundedRegionQ[Sphere[]]").unwrap(), "True");
    assert_eq!(interpret("BoundedRegionQ[Point[{0, 0}]]").unwrap(), "True");
    assert_eq!(
      interpret("BoundedRegionQ[Polygon[{{0,0},{1,0},{0,1}}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("BoundedRegionQ[Line[{{0,0},{1,1}}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("BoundedRegionQ[Interval[{0, 1}]]").unwrap(),
      "True"
    );
    assert_eq!(interpret("BoundedRegionQ[Cuboid[]]").unwrap(), "True");
  }

  #[test]
  fn bounded_region_q_unbounded() {
    assert_eq!(
      interpret("BoundedRegionQ[HalfPlane[{0,0},{1,0},{0,1}]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("BoundedRegionQ[InfiniteLine[{0,0},{1,1}]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn tutte_polynomial_empty_graph() {
    assert_eq!(
      interpret("TuttePolynomial[Graph[{1, 2, 3}, {}]][x, y]").unwrap(),
      "1"
    );
  }

  #[test]
  fn tutte_polynomial_single_vertex() {
    assert_eq!(
      interpret("TuttePolynomial[Graph[{1}, {}]][x, y]").unwrap(),
      "1"
    );
  }

  #[test]
  fn tutte_polynomial_single_edge() {
    assert_eq!(
      interpret("TuttePolynomial[Graph[{1, 2}, {1  2}]][x, y]").unwrap(),
      "x"
    );
  }

  #[test]
  fn tutte_polynomial_path() {
    assert_eq!(
      interpret("TuttePolynomial[PathGraph[{1, 2, 3}]][x, y]").unwrap(),
      "x^2"
    );
  }

  #[test]
  fn tutte_polynomial_k3() {
    assert_eq!(
      interpret("TuttePolynomial[CompleteGraph[3]][x, y]").unwrap(),
      "x + x^2 + y"
    );
  }

  #[test]
  fn tutte_polynomial_k4() {
    assert_eq!(
      interpret("TuttePolynomial[CompleteGraph[4]][x, y]").unwrap(),
      "2*x + 3*x^2 + x^3 + 2*y + 4*x*y + 3*y^2 + y^3"
    );
  }
  #[test]
  fn tutte_polynomial_two_arg_form() {
    // wolframscript: TuttePolynomial[CycleGraph[5], {x, y}] = x + x^2 + x^3 + x^4 + y.
    assert_eq!(
      interpret("TuttePolynomial[CycleGraph[5], {x, y}]").unwrap(),
      "x + x^2 + x^3 + x^4 + y"
    );
  }
  #[test]
  fn tutte_polynomial_two_arg_form_triangle() {
    assert_eq!(
      interpret("TuttePolynomial[CycleGraph[3], {x, y}]").unwrap(),
      "x + x^2 + y"
    );
  }
  #[test]
  fn tutte_polynomial_two_arg_form_k4() {
    assert_eq!(
      interpret("TuttePolynomial[CompleteGraph[4], {x, y}]").unwrap(),
      "2*x + 3*x^2 + x^3 + 2*y + 4*x*y + 3*y^2 + y^3"
    );
  }

  #[test]
  fn function_continuous_polynomial() {
    assert_eq!(interpret("FunctionContinuous[x^2, x]").unwrap(), "True");
    assert_eq!(
      interpret("FunctionContinuous[x^2 + 3*x + 1, x]").unwrap(),
      "True"
    );
  }

  #[test]
  fn function_continuous_trig() {
    assert_eq!(interpret("FunctionContinuous[Sin[x], x]").unwrap(), "True");
    assert_eq!(interpret("FunctionContinuous[Cos[x], x]").unwrap(), "True");
    assert_eq!(interpret("FunctionContinuous[Tan[x], x]").unwrap(), "False");
  }

  #[test]
  fn function_continuous_exp() {
    assert_eq!(interpret("FunctionContinuous[Exp[x], x]").unwrap(), "True");
  }

  #[test]
  fn function_continuous_discontinuous() {
    assert_eq!(interpret("FunctionContinuous[1/x, x]").unwrap(), "False");
    assert_eq!(
      interpret("FunctionContinuous[Floor[x], x]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("FunctionContinuous[Sign[x], x]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("FunctionContinuous[Sqrt[x], x]").unwrap(),
      "False"
    );
    assert_eq!(interpret("FunctionContinuous[Log[x], x]").unwrap(), "False");
  }

  #[test]
  fn function_continuous_abs() {
    assert_eq!(interpret("FunctionContinuous[Abs[x], x]").unwrap(), "True");
  }

  #[test]
  fn function_continuous_constant() {
    assert_eq!(interpret("FunctionContinuous[5, x]").unwrap(), "True");
  }

  #[test]
  fn function_continuous_composite() {
    assert_eq!(
      interpret("FunctionContinuous[x^2 + Sin[x], x]").unwrap(),
      "True"
    );
  }

  #[test]
  fn function_continuous_restricted_domain() {
    assert_eq!(
      interpret("FunctionContinuous[{Log[x], x > 0}, x]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("FunctionContinuous[{Sqrt[x], x > 0}, x]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("FunctionContinuous[{1/x, x > 0}, x]").unwrap(),
      "True"
    );
  }

  #[test]
  fn function_continuous_multivariate() {
    assert_eq!(
      interpret("FunctionContinuous[x + y, {x, y}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn function_continuous_fractional_power() {
    assert_eq!(
      interpret("FunctionContinuous[x^(1/3), x]").unwrap(),
      "False"
    );
  }

  #[test]
  fn graph_property_distribution_edge_count_bernoulli() {
    assert_eq!(
      interpret(
        "GraphPropertyDistribution[EdgeCount[g], Distributed[g, BernoulliGraphDistribution[n, p]]]"
      )
      .unwrap(),
      "BinomialDistribution[((-1 + n)*n)/2, p]"
    );
  }

  #[test]
  fn graph_property_distribution_vertex_count_bernoulli() {
    assert_eq!(
      interpret(
        "GraphPropertyDistribution[VertexCount[g], Distributed[g, BernoulliGraphDistribution[n, p]]]"
      )
      .unwrap(),
      "DiscreteUniformDistribution[{n, n}]"
    );
  }

  #[test]
  fn graph_property_distribution_vertex_degree_bernoulli() {
    assert_eq!(
      interpret(
        "GraphPropertyDistribution[VertexDegree[g, 1], Distributed[g, BernoulliGraphDistribution[n, p]]]"
      )
      .unwrap(),
      "BinomialDistribution[-1 + n, p]"
    );
  }

  #[test]
  fn graph_property_distribution_edge_count_uniform() {
    assert_eq!(
      interpret(
        "GraphPropertyDistribution[EdgeCount[g], Distributed[g, UniformGraphDistribution[n, m]]]"
      )
      .unwrap(),
      "DiscreteUniformDistribution[{m, m}]"
    );
  }

  #[test]
  fn graph_property_distribution_vertex_count_uniform() {
    assert_eq!(
      interpret(
        "GraphPropertyDistribution[VertexCount[g], Distributed[g, UniformGraphDistribution[n, m]]]"
      )
      .unwrap(),
      "DiscreteUniformDistribution[{n, n}]"
    );
  }

  #[test]
  fn graph_property_distribution_vertex_degree_uniform() {
    assert_eq!(
      interpret(
        "GraphPropertyDistribution[VertexDegree[g, 1], Distributed[g, UniformGraphDistribution[n, m]]]"
      )
      .unwrap(),
      "HypergeometricDistribution[m, -1 + n, ((-1 + n)*n)/2]"
    );
  }

  #[test]
  fn graph_property_distribution_unevaluated() {
    // Unknown property stays unevaluated
    assert_eq!(
      interpret(
        "GraphPropertyDistribution[SomeProperty[g], Distributed[g, BernoulliGraphDistribution[n, p]]]"
      )
      .unwrap(),
      "GraphPropertyDistribution[SomeProperty[\\[FormalG]], Distributed[\\[FormalG], BernoulliGraphDistribution[n, p]]]"
    );
  }

  #[test]
  fn graph_property_distribution_concrete_values() {
    assert_eq!(
      interpret(
        "GraphPropertyDistribution[VertexCount[g], Distributed[g, BernoulliGraphDistribution[5, 0.3]]]"
      )
      .unwrap(),
      "DiscreteUniformDistribution[{5, 5}]"
    );
  }
}

mod nearest_function_with_options {
  use super::*;

  #[test]
  fn distance_function_option_in_operator_form() {
    assert_eq!(
      interpret(
        "nf = Nearest[{{1, 2}, {4, 5}, {7, 8}} -> Automatic, DistanceFunction -> (Abs[#1[[1]] - #2[[1]]] &)]; {nf[{6, 6}], nf[{1, 2}, 2]}"
      )
      .unwrap(),
      "{{3}, {1, 2}}"
    );
  }

  #[test]
  fn plain_operator_form_with_count() {
    assert_eq!(interpret("Nearest[{1, 5, 9, 12}][6, 2]").unwrap(), "{5, 9}");
  }
}

mod constant_array_sharing {
  use super::*;

  // The rows of a constant array share one copy-on-write list; changing one
  // element must still leave every other row and element as it was.
  #[test]
  fn shared_rows_copy_on_write() {
    clear_state();
    assert_eq!(
      interpret(
        "x = ConstantArray[{1, 0, 0}, {300, 300}]; x[[3, 4, 2]] = 7; \
         y = x; y[[1, 1]] = {9, 9, 9}; \
         {x[[3, 4]], x[[3, 5]], x[[4, 4]], x[[1, 1]], y[[1, 1]], Total[x, 3]}"
      )
      .unwrap(),
      "{{1, 7, 0}, {1, 0, 0}, {1, 0, 0}, {1, 0, 0}, {9, 9, 9}, 90007}"
    );
  }
}
