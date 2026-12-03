use super::*;

fn eval(code: &str) -> String {
  clear_state();
  interpret(code).unwrap()
}

mod transfer_function_model {
  use super::*;

  // A model is kept as `{nums, den}`: one shared denominator when every
  // element has it, a matrix of them otherwise; nothing is canceled.
  #[test]
  fn normal_form() {
    for (input, expected) in [
      (
        "TransferFunctionModel[(s + 1)/(s^2 + 2 s + 3), s]",
        "TransferFunctionModel[{{{1 + s}}, 3 + 2*s + s^2}, s]",
      ),
      (
        "TransferFunctionModel[{{(s + 1)/(s + 2), 1/s}}, s]",
        "TransferFunctionModel[{{{1 + s, 1}}, {{2 + s, s}}}, s]",
      ),
      (
        "TransferFunctionModel[{{1/(s + 1), 1/(s + 1)}}, s]",
        "TransferFunctionModel[{{{1, 1}}, 1 + s}, s]",
      ),
      (
        "TransferFunctionModel[(s^2 - 1)/(s^2 + 3 s + 2), s]",
        "TransferFunctionModel[{{{-1 + s^2}}, 2 + 3*s + s^2}, s]",
      ),
      (
        "TransferFunctionModel[1/s + 1/(s + 1), s]",
        "TransferFunctionModel[{{{1 + 2*s}}, s*(1 + s)}, s]",
      ),
      (
        "TransferFunctionModel[{{1}}, s]",
        "TransferFunctionModel[{{{1}}, 1}, s]",
      ),
      (
        "TransferFunctionModel[{{1/(s + 1)}}, s, SamplingPeriod -> 0.1]",
        "TransferFunctionModel[{{{1}}, 1 + s}, s, SamplingPeriod -> 0.1]",
      ),
    ] {
      assert_eq!(eval(input), expected, "{input}");
    }
  }

  // A delay stays a factor of the numerator, written exactly.
  #[test]
  fn time_delays() {
    assert_eq!(
      eval(
        "ToString[TransferFunctionModel[{{10/(E^(2.*s)*(1 + 7.*s))}}, s], \
         InputForm]"
      ),
      "TransferFunctionModel[{{{10./E^(2*s)}}, 1. + 7.*s}, s]"
    );
    assert_eq!(
      eval("TransferFunctionModel[{{10/(E^(2.*s)*(1 + 7.*s))}}, s][1.]"),
      "{{1.25*SystemsModelDelay[2]}}"
    );
  }

  #[test]
  fn evaluation_poles_and_zeros() {
    assert_eq!(
      eval("TransferFunctionModel[(s + 1)/(s^2 + 2 s + 3), s][2]"),
      "{{3/11}}"
    );
    assert_eq!(
      eval(
        "TransferFunctionPoles[TransferFunctionModel[(s + 1)/(s^2 + 2 s + 3), s]]"
      ),
      "{{{-1 - I*Sqrt[2], -1 + I*Sqrt[2]}}}"
    );
    assert_eq!(
      eval(
        "TransferFunctionZeros[TransferFunctionModel[(s + 1)/(s^2 + 2 s + 3), s]]"
      ),
      "{{{-1}}}"
    );
    assert_eq!(
      eval(
        "TransferFunctionPoles[TransferFunctionModel[{{1/(s + 1), 1/(s + 2)}}, s]]"
      ),
      "{{{-1}, {-2}}}"
    );
  }
}

mod output_response {
  use super::*;

  #[test]
  fn symbolic() {
    assert_eq!(
      eval("OutputResponse[TransferFunctionModel[1/(s + 1), s], 1, t]"),
      "{(-1 + E^t)/E^t}"
    );
    assert_eq!(
      eval(
        "OutputResponse[TransferFunctionModel[1/(s + 1), s], DiracDelta[t], t]"
      ),
      "{HeavisideTheta[t]/E^t}"
    );
    // A delay cannot be simulated exactly.
    clear_state();
    let r = interpret_with_stdout(
      "OutputResponse[TransferFunctionModel[Exp[-2 s]/(s + 1), s], 1, t]",
    )
    .unwrap();
    assert_eq!(
      r.result,
      "OutputResponse[TransferFunctionModel[{{{E^(-2*s)}}, 1 + s}, s], 1, t]"
    );
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("OutputResponse::delaysm")),
      "{:?}",
      r.warnings
    );
  }

  // Over a time span the response is simulated: `{InterpolatingFunction[…][t]}`.
  #[test]
  fn simulated() {
    for (input, expected) in [
      (
        "r = OutputResponse[TransferFunctionModel[1/(s + 1), s], 1, {t, 0, 10}]; \
         Round[Table[r[[1]] /. t -> x, {x, {0., 1., 2.5, 10.}}], 10.^-5]",
        "{0., 0.63212, 0.9179200000000001, 0.9999500000000001}",
      ),
      // The delay holds the response back.
      (
        "r = OutputResponse[TransferFunctionModel[{{10/(E^(2.*s)*(1 + 7.*s))}}, s], \
         1, {t, 0, 100}]; Round[Table[r[[1]] /. t -> x, {x, {1., 5., 30.}}], 10.^-3]",
        "{0., 3.486, 9.817}",
      ),
      (
        "r = OutputResponse[TransferFunctionModel[(0.165 + 0.85*s)/(0.165 + 0.85*s + \
         1.*s^2), s], 0.1 Sin[2 Pi 0.5 t], {t, 0, 20}]; \
         Round[Table[r[[1]] /. t -> x, {x, {1., 5., 13.3}}], 10.^-4]",
        "{0.0392, 0.025900000000000003, 0.010700000000000001}",
      ),
      (
        "Head[OutputResponse[TransferFunctionModel[1/(s + 1), s], 1, {t, 0, 10}][[1, 0]]]",
        "InterpolatingFunction",
      ),
    ] {
      assert_eq!(eval(input), expected, "{input}");
    }
  }
}

mod frequency_response_plots {
  use super::*;

  #[test]
  fn bode_nyquist_and_nichols() {
    assert_eq!(
      eval(
        "b = BodePlot[TransferFunctionModel[1/(s^2 + 2 s + 1), s]]; \
         {Head[b], Dimensions[b[[1]]]}"
      ),
      "{Grid, {2, 1}}"
    );
    assert_eq!(
      eval("Head[NyquistPlot[TransferFunctionModel[1/(s^2 + 2 s + 1), s]]]"),
      "Graphics"
    );
    assert_eq!(
      eval("Head[NicholsPlot[TransferFunctionModel[Exp[-s]/(s + 1), s]]]"),
      "Graphics"
    );
    // A list of models and an explicit frequency range.
    assert_eq!(
      eval(
        "Head[BodePlot[{TransferFunctionModel[1/(s + 1), s], \
         TransferFunctionModel[1/(s + 2), s]}, {0.1, 100}]]"
      ),
      "Grid"
    );
  }

  // `{magnitude spec, phase spec}` option values are split between the two
  // Bode panels; other values apply to both.
  #[test]
  fn bode_per_panel_options() {
    assert_eq!(
      eval(
        "b = BodePlot[TransferFunctionModel[1/(s^2 + s + 1), s], \
         FrameLabel -> {{\"w\", \"mag\"}, {\"w\", \"phase\"}}, \
         ImageSize -> 1.5 {{200, 100}, {300, 150}}, \
         PlotLabel -> {\"top\", \"bottom\"}, GridLines -> Automatic]; \
         Table[Options[b[[1, k, 1]], {FrameLabel, ImageSize, PlotLabel, \
         GridLines}], {k, 2}]"
      ),
      "{{FrameLabel -> {w, mag}, ImageSize -> {300., 150.}, \
       PlotLabel -> top, GridLines -> Automatic}, \
       {FrameLabel -> {w, phase}, ImageSize -> {450., 225.}, \
       PlotLabel -> bottom, GridLines -> Automatic}}"
    );
    // A flat `{bottom, left}` label pair is the same for both panels.
    assert_eq!(
      eval(
        "b = BodePlot[TransferFunctionModel[1/(s + 1), s], \
         FrameLabel -> {\"x\", \"y\"}]; \
         Table[Options[b[[1, k, 1]], FrameLabel], {k, 2}]"
      ),
      "{{FrameLabel -> {x, y}}, {FrameLabel -> {x, y}}}"
    );
  }

  // The mirror image of each system's Nyquist curve continues it, so both
  // halves share that system's style.
  #[test]
  fn nyquist_mirror_shares_style() {
    assert_eq!(
      eval(
        "n = NyquistPlot[TransferFunctionModel[1/(s^2 + s + 1), s], \
         PlotStyle -> {Thick, RGBColor[0, 0, 1/2]}]; \
         Union[Cases[n, RGBColor[__], Infinity]]"
      ),
      "{RGBColor[0, 0, 1/2]}"
    );
    assert_eq!(
      eval(
        "n = NyquistPlot[{TransferFunctionModel[1/(s + 1), s], \
         TransferFunctionModel[1/(s + 2), s]}, PlotStyle -> {Red, Blue}]; \
         Cases[n, RGBColor[__], Infinity]"
      ),
      "{RGBColor[1, 0, 0], RGBColor[1, 0, 0], RGBColor[0, 0, 1], \
       RGBColor[0, 0, 1]}"
    );
    // Without a PlotStyle each system takes its default color for both halves.
    assert_eq!(
      eval(
        "n = NyquistPlot[{TransferFunctionModel[1/(s + 1), s], \
         TransferFunctionModel[1/(s + 2), s]}]; \
         Length /@ Split[Cases[n, RGBColor[__], Infinity]]"
      ),
      "{2, 2}"
    );
  }
}

mod discrete_time {
  use super::*;

  // The bilinear transform (the default) and the rectangular rules, both
  // ways; the forms differ from wolframscript's in where `1.` appears.
  #[test]
  fn conversions() {
    assert_eq!(
      eval(
        "m = ToDiscreteTimeModel[TransferFunctionModel[1/(s^2 + 3 s + 2), s], \
         0.5, z]; {m[[1, 2, 1, 1]], m[[3]]}"
      ),
      "{1.5 - 7.*z + 7.5*z^2, SamplingPeriod -> 0.5}"
    );
    assert_eq!(
      eval(
        "ToDiscreteTimeModel[TransferFunctionModel[1/(s + 1), s], 0.1, z, \
         Method -> \"BackwardRectangularRule\"]"
      ),
      "TransferFunctionModel[{{{0.1*z}}, {{-1 + 1.1*z}}}, z, SamplingPeriod -> 0.1]"
    );
    assert_eq!(
      eval(
        "m = ToContinuousTimeModel[TransferFunctionModel[(1.*z)/(0.68 - 0.4*z + \
         z^2), z, SamplingPeriod -> 1.], s]; \
         {m[[1, 1, 1, 1]], Round[CoefficientList[m[[1, 2, 1, 1]], s], 10.^-10], \
         m[[3]]}"
      ),
      "{1. - 0.25*s^2, {1.28, 0.32, 0.52}, SamplingPeriod -> None}"
    );
  }

  // A sampled model's response over {n, nmin, nmax} (in time units, one
  // value per period) or to a list of samples.
  #[test]
  fn responses() {
    let tf = "tf = TransferFunctionModel[(1.*z)/(0.68 - 0.4*z + z^2), z, \
              SamplingPeriod -> 1.]; ";
    assert_eq!(
      eval(&format!(
        "{tf}Round[OutputResponse[tf, DiscreteDelta[n], {{n, 0, 4}}], 10.^-10]"
      )),
      "{{0., 1., 0.4, -0.52, -0.48000000000000004}}"
    );
    assert_eq!(
      eval(&format!("{tf}OutputResponse[tf, {{0, 1, 2, 3, 4}}]")),
      "{{0., 0., 1., 2.4, 3.28}}"
    );
    assert_eq!(
      eval(
        "Length[First[OutputResponse[TransferFunctionModel[(z + 0.5)/(z^2 - \
         0.5), z, SamplingPeriod -> 0.1], 1, {n, 0, 4}]]]"
      ),
      "41"
    );
    // A continuous impulse acts through the state.
    assert_eq!(
      eval(
        "Round[OutputResponse[TransferFunctionModel[1/(s + 1), s], DiracDelta[t], \
         {t, 0, 2}][[1]] /. t -> 1., 10.^-6]"
      ),
      "0.36787899999999996"
    );
    assert_eq!(
      eval(
        "Head[BodePlot[TransferFunctionModel[(1.*z)/(0.68 - 0.4*z + z^2), z, \
         SamplingPeriod -> 1.], {0.001, 2 Pi - 0.0001}]]"
      ),
      "Grid"
    );
  }
}

mod butterworth_filter_model {
  use super::*;

  #[test]
  fn lowpass_forms() {
    assert_eq!(
      interpret(
        "ToString[ButterworthFilterModel[{\"Lowpass\", 2, 1/2}, s], InputForm]"
      )
      .unwrap(),
      "TransferFunctionModel[{{{1}}, {{4*((1/2 - I/2)/Sqrt[2] + s)*((1/2 + I/2)/Sqrt[2] + s)}}}, s]"
    );
    assert_eq!(
      interpret("ToString[ButterworthFilterModel[{3, 1}, s], InputForm]")
        .unwrap(),
      "TransferFunctionModel[{{{1}}, {{(1 + s)*(1/2 - (I/2)*Sqrt[3] + s)*(1/2 + (I/2)*Sqrt[3] + s)}}}, s]"
    );
    // An order alone, or a machine cutoff, gives machine poles.
    assert_eq!(
      interpret("ToString[ButterworthFilterModel[3, s], InputForm]").unwrap(),
      "TransferFunctionModel[{{{1.}}, {{((0.5 - 0.8660254037844386*I) + s)*((0.5 + 0.8660254037844386*I) + s)*(1. + s)}}}, s]"
    );
    assert_eq!(
      interpret("ToString[ButterworthFilterModel[{2, 3.}, s], InputForm]")
        .unwrap(),
      "TransferFunctionModel[{{{9.}}, {{((2.1213203435596424 - 2.1213203435596424*I) + s)*((2.1213203435596424 + 2.1213203435596424*I) + s)}}}, s]"
    );
  }

  #[test]
  fn band_and_highpass() {
    assert_eq!(
      interpret(
        "ToString[{ButterworthFilterModel[{\"Bandpass\", 1, {1, 2}}, s], \
         ButterworthFilterModel[{\"Bandstop\", 1, {1, 2}}, s], \
         ButterworthFilterModel[{\"Highpass\", 1, 2}, s]}, InputForm]"
      )
      .unwrap(),
      "{TransferFunctionModel[{{{s}}, {{2 + s + s^2}}}, s], \
       TransferFunctionModel[{{{2 + s^2}}, {{2 + s + s^2}}}, s], \
       TransferFunctionModel[{{{s}}, {{2 + s}}}, s]}"
    );
  }

  #[test]
  fn filtering_through_the_discrete_model() {
    let out = interpret(
      "RecurrenceFilter[ToDiscreteTimeModel[ButterworthFilterModel[{\"Lowpass\", 2, 0.1}], 1], \
       {1., 2., 3., 0., 1.}] - {0.0023294587455862043, 0.013648084664160481, \
       0.04198370836105142, 0.0848299038411495, 0.1305574850083571}",
    )
    .unwrap();
    let max: f64 = out
      .trim_matches(|c| c == '{' || c == '}')
      .split(", ")
      .map(|x| x.replace("*^", "e").parse::<f64>().unwrap().abs())
      .fold(0.0, f64::max);
    assert!(max < 1e-15, "{out}");
  }
}

mod root_locus_plot {
  use super::*;

  // s^2 + 1.5 s + 0.5 + k: the roots meet at -0.75 and leave the real axis,
  // reaching -0.75 ± 0.968 I at k = 1.
  #[test]
  fn locus_ends() {
    assert_eq!(
      interpret(
        "g = RootLocusPlot[k/((s + 0.5) (s + 1)), {k, 0, 1}]; ends = Round[Last /@ Cases[g, Line[p_] :> p, Infinity], 0.001]; {Head[g], MemberQ[ends, {-0.75, 0.968}], MemberQ[ends, {-0.75, -0.968}]}"
      )
      .unwrap(),
      "{Graphics, True, True}"
    );
  }

  // The gain is held, so a Block variable in the expression and the
  // marker options is read when the plot is drawn.
  #[test]
  fn held_gain_and_parameter_markers() {
    assert_eq!(
      interpret(
        "fs = {(s - 0.3)/((s + 0.5) (s + 1) (s - 0.1))}; Head[Block[{gain = 0.5, tf = 1}, RootLocusPlot[k*fs[[tf]], {k, 0, 1}, PlotRange -> All, PoleZeroMarkers -> {Automatic, \"ParameterValues\" -> gain}]]]"
      )
      .unwrap(),
      "Graphics"
    );
  }
}
