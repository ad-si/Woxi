use super::*;

// ─── AudioAmplify ────────────────────────────────────────────────────────────

#[test]
fn audio_amplify_scales_samples() {
  assert_eq!(
    interpret("AudioAmplify[Audio[{0.1, -0.2, 0.3}], 2]").unwrap(),
    "Audio[{0.2, -0.4, 0.6}, SampleRate -> 44100]"
  );
}

#[test]
fn audio_amplify_keeps_sample_rate() {
  assert_eq!(
    interpret("AudioAmplify[Audio[{0.5}, SampleRate -> 8000], 0.5]").unwrap(),
    "Audio[{0.25}, SampleRate -> 8000]"
  );
}

#[test]
fn audio_amplify_multichannel() {
  assert_eq!(
    interpret("AudioAmplify[Audio[{{0.1, 0.2}, {0.3, 0.4}}], 2]").unwrap(),
    "Audio[{{0.2, 0.4}, {0.6, 0.8}}, SampleRate -> 44100]"
  );
}

#[test]
fn audio_amplify_non_audio_stays_unevaluated() {
  assert_eq!(
    interpret("AudioAmplify[5, 2]").unwrap(),
    "AudioAmplify[5, 2]"
  );
}

// ─── AudioTrim ───────────────────────────────────────────────────────────────

#[test]
fn audio_trim_removes_silence_at_both_ends() {
  assert_eq!(
    interpret("AudioTrim[Audio[{0., 0., 0.5, 0.7, 0., 0.}]]").unwrap(),
    "Audio[{0.5, 0.7}, SampleRate -> 44100]"
  );
}

#[test]
fn audio_trim_first_seconds() {
  // 0.5 s at 4 Hz = the first 2 samples.
  assert_eq!(
    interpret("AudioTrim[Audio[{0.1, 0.2, 0.3, 0.4}, SampleRate -> 4], 0.5]")
      .unwrap(),
    "Audio[{0.1, 0.2}, SampleRate -> 4]"
  );
}

#[test]
fn audio_trim_interval() {
  assert_eq!(
    interpret(
      "AudioTrim[Audio[{0.1, 0.2, 0.3, 0.4}, SampleRate -> 4], {0.25, 0.75}]"
    )
    .unwrap(),
    "Audio[{0.2, 0.3}, SampleRate -> 4]"
  );
}

#[test]
fn audio_trim_negative_times_count_from_end() {
  assert_eq!(
    interpret(
      "AudioTrim[Audio[{0.1, 0.2, 0.3, 0.4}, SampleRate -> 4], {-0.5, All}]"
    )
    .unwrap(),
    "AudioTrim[Audio[{0.1, 0.2, 0.3, 0.4}, SampleRate -> 4], {-0.5, All}]"
  );
  assert_eq!(
    interpret(
      "AudioTrim[Audio[{0.1, 0.2, 0.3, 0.4}, SampleRate -> 4], {-0.5, -0.25}]"
    )
    .unwrap(),
    "Audio[{0.3}, SampleRate -> 4]"
  );
}

#[test]
fn audio_trim_quantity_seconds() {
  assert_eq!(
    interpret(
      "AudioTrim[Audio[{0.1, 0.2, 0.3, 0.4}, SampleRate -> 4], \
       Quantity[500, \"Milliseconds\"]]"
    )
    .unwrap(),
    "Audio[{0.1, 0.2}, SampleRate -> 4]"
  );
}

// ─── AudioJoin ───────────────────────────────────────────────────────────────

#[test]
fn audio_join_concatenates() {
  assert_eq!(
    interpret("AudioJoin[Audio[{0.1, 0.2}], Audio[{0.3}]]").unwrap(),
    "Audio[{0.1, 0.2, 0.3}, SampleRate -> 44100]"
  );
}

#[test]
fn audio_join_list_form() {
  assert_eq!(
    interpret("AudioJoin[{Audio[{0.1}], Audio[{0.2}], Audio[{0.3}]}]").unwrap(),
    "Audio[{0.1, 0.2, 0.3}, SampleRate -> 44100]"
  );
}

#[test]
fn audio_join_conforms_channel_counts() {
  // Mono + stereo joins as stereo (the mono channel is duplicated).
  assert_eq!(
    interpret("AudioJoin[Audio[{0.1, 0.2}], Audio[{{0.3}, {0.4}}]]").unwrap(),
    "Audio[{{0.1, 0.2, 0.3}, {0.1, 0.2, 0.4}}, SampleRate -> 44100]"
  );
}

#[test]
fn audio_join_conforms_sample_rates() {
  // The 4000 Hz half is resampled to 8000 Hz (linear interpolation).
  assert_eq!(
    interpret(
      "AudioJoin[Audio[{0., 1.}, SampleRate -> 4000], \
       Audio[{0.5}, SampleRate -> 8000]]"
    )
    .unwrap(),
    "Audio[{0., 0.3333333333333333, 0.6666666666666666, 1., 0.5}, \
     SampleRate -> 8000]"
  );
}

// ─── AudioPitchShift ─────────────────────────────────────────────────────────

#[test]
fn audio_pitch_shift_preserves_duration_and_rate() {
  assert_eq!(
    interpret(
      "AudioMeasurements[AudioPitchShift[Audio[Table[Sin[2 Pi 440 n/8000.], \
       {n, 0, 799}], SampleRate -> 8000], 1.5], \"Duration\"]"
    )
    .unwrap(),
    "Quantity[0.1, Seconds]"
  );
}

#[test]
fn audio_pitch_shift_semitones_spec() {
  assert_eq!(
    interpret(
      "Head[AudioPitchShift[Audio[Table[Sin[2 Pi 440 n/8000.], \
       {n, 0, 799}], SampleRate -> 8000], Quantity[12, \"Semitones\"]]]"
    )
    .unwrap(),
    "Audio"
  );
}

#[test]
fn audio_pitch_shift_raises_fundamental() {
  // An octave up should roughly double the detected fundamental (440 Hz
  // sine at 8 kHz detects as 8000/18 ≈ 444 Hz; doubled ≈ 888 ≈ 8000/9).
  assert_eq!(
    interpret(
      "AudioMeasurements[AudioPitchShift[Audio[Table[Sin[2 Pi 440 n/8000.], \
       {n, 0, 1599}], SampleRate -> 8000], 2], \"FundamentalFrequency\"]"
    )
    .unwrap(),
    "Quantity[888.8888888888889, Hertz]"
  );
}

// ─── AudioMeasurements ───────────────────────────────────────────────────────

#[test]
fn audio_measurements_rms() {
  assert_eq!(
    interpret(
      "AudioMeasurements[Audio[{0., 0.5, -0.5, 1.}], \"RMSAmplitude\"]"
    )
    .unwrap(),
    "0.6123724356957945"
  );
}

#[test]
fn audio_measurements_duration_quantity() {
  assert_eq!(
    interpret(
      "AudioMeasurements[Audio[{0., 0.5, -0.5, 1.}, SampleRate -> 8000], \
       \"Duration\"]"
    )
    .unwrap(),
    "Quantity[0.0005, Seconds]"
  );
}

#[test]
fn audio_measurements_property_list() {
  assert_eq!(
    interpret(
      "AudioMeasurements[Audio[{0., 0.5, -0.5, 1.}], {\"Max\", \"Min\", \
       \"Mean\", \"MinMax\"}]"
    )
    .unwrap(),
    "{1., -0.5, 0.25, {-0.5, 1.}}"
  );
}

#[test]
fn audio_measurements_power_energy_total_variation() {
  assert_eq!(
    interpret(
      "AudioMeasurements[Audio[{0., 0.5, -0.5, 1.}], {\"Power\", \
       \"Energy\", \"TotalVariation\"}]"
    )
    .unwrap(),
    "{0.375, 1.5, 3.}"
  );
}

#[test]
fn audio_measurements_zero_crossings() {
  assert_eq!(
    interpret(
      "AudioMeasurements[Audio[{1., -1., 1., -1.}], \"ZeroCrossings\"]"
    )
    .unwrap(),
    "3"
  );
}

#[test]
fn audio_measurements_multichannel_gives_per_channel_list() {
  assert_eq!(
    interpret("AudioMeasurements[Audio[{{0., 1.}, {1., 1.}}], \"Mean\"]")
      .unwrap(),
    "{0.5, 1.}"
  );
}

#[test]
fn audio_measurements_fundamental_frequency_of_sine() {
  // A 440 Hz sine at 8 kHz: the autocorrelation peak is at lag 18,
  // i.e. 8000/18 Hz.
  assert_eq!(
    interpret(
      "AudioMeasurements[Audio[Table[Sin[2 Pi 440 n/8000.], {n, 0, 799}], \
       SampleRate -> 8000], \"FundamentalFrequency\"]"
    )
    .unwrap(),
    "Quantity[444.44444444444446, Hertz]"
  );
}

#[test]
fn audio_measurements_spectral_centroid_near_sine_frequency() {
  assert_eq!(
    interpret(
      "Round[QuantityMagnitude[AudioMeasurements[Audio[Table[\
       Sin[2 Pi 440 n/8000.], {n, 0, 799}], SampleRate -> 8000], \
       \"SpectralCentroid\"]]]"
    )
    .unwrap(),
    "439"
  );
}

#[test]
fn audio_measurements_unknown_property_stays_unevaluated() {
  assert_eq!(
    interpret("AudioMeasurements[Audio[{0.1}], \"NoSuchProperty\"]").unwrap(),
    "AudioMeasurements[Audio[{0.1}], NoSuchProperty]"
  );
}

// ─── AudioLocalMeasurements ──────────────────────────────────────────────────

#[test]
fn audio_local_measurements_time_series() {
  // 400 samples at 8 kHz with 25 ms windows / 12.5 ms offset gives
  // windows at samples 0, 100, 200 (centers 0.0125, 0.025, 0.0375 s).
  assert_eq!(
    interpret(
      "AudioLocalMeasurements[Audio[Table[0.5, 400], SampleRate -> 8000], \
       \"Max\"]"
    )
    .unwrap(),
    "TimeSeries[{{0.0125, 0.5}, {0.025, 0.5}, {0.0375, 0.5}}]"
  );
}

#[test]
fn audio_local_measurements_property_list() {
  assert_eq!(
    interpret(
      "AudioLocalMeasurements[Audio[Table[0.5, 300], SampleRate -> 8000], \
       {\"Max\", \"Min\"}]"
    )
    .unwrap(),
    "{TimeSeries[{{0.0125, 0.5}, {0.025, 0.5}}], \
     TimeSeries[{{0.0125, 0.5}, {0.025, 0.5}}]}"
  );
}

// ─── AudioIntervals ──────────────────────────────────────────────────────────

#[test]
fn audio_intervals_finds_silence() {
  assert_eq!(
    interpret(
      "AudioIntervals[Audio[Join[Table[0., 1000], Table[0.5, 3000], \
       Table[0., 2000]], SampleRate -> 8000]]"
    )
    .unwrap(),
    "{{0., 0.125}, {0.5, 0.75}}"
  );
}

#[test]
fn audio_intervals_criterion_function() {
  assert_eq!(
    interpret(
      "AudioIntervals[Audio[Join[Table[0., 1000], Table[0.5, 3000], \
       Table[0., 2000]], SampleRate -> 8000], #RMSAmplitude > 0.1 &]"
    )
    .unwrap(),
    "{{0.1125, 0.5125}}"
  );
}

#[test]
fn audio_intervals_no_silence_gives_empty_list() {
  assert_eq!(
    interpret("AudioIntervals[Audio[Table[0.5, 400], SampleRate -> 8000]]")
      .unwrap(),
    "{}"
  );
}

// ─── ShortTimeFourier ────────────────────────────────────────────────────────

#[test]
fn short_time_fourier_default_partition() {
  // n = 8 → window 2^⌈log₂√8⌉ = 4, offset ⌈4/3⌉ = 2 → 3 frames.
  assert_eq!(
    interpret(
      "s = ShortTimeFourier[{1., 2., 3., 4., 5., 6., 7., 8.}]; \
       {s[\"WindowSize\"], s[\"Offset\"], s[\"NumberOfFrames\"]}"
    )
    .unwrap(),
    "{4, 2, 3}"
  );
}

#[test]
fn short_time_fourier_data_frames() {
  // First frame {1,2,3,4}: DC bin is 10/√4 = 5.
  assert_eq!(
    interpret(
      "ShortTimeFourier[{1., 2., 3., 4., 5., 6., 7., 8.}][\"Data\"][[1, 1]]"
    )
    .unwrap(),
    "5."
  );
}

#[test]
fn short_time_fourier_sample_rate_from_audio() {
  assert_eq!(
    interpret(
      "ShortTimeFourier[Audio[Table[0.1, 64], SampleRate -> 8000]]\
       [\"SampleRate\"]"
    )
    .unwrap(),
    "8000"
  );
}

#[test]
fn short_time_fourier_explicit_partition() {
  assert_eq!(
    interpret(
      "s = ShortTimeFourier[Table[1., 32], 8, 4]; \
       {s[\"WindowSize\"], s[\"Offset\"], s[\"NumberOfFrames\"]}"
    )
    .unwrap(),
    "{8, 4, 7}"
  );
}

// ─── Spectral plots ──────────────────────────────────────────────────────────

#[test]
fn spectrogram_returns_graphics() {
  assert_eq!(
    interpret(
      "Spectrogram[Audio[Table[Sin[2 Pi 440 n/8000.], {n, 0, 1999}], \
       SampleRate -> 8000]]"
    )
    .unwrap(),
    "-Graphics-"
  );
}

#[test]
fn spectrogram_of_list_returns_graphics() {
  assert_eq!(
    interpret("Spectrogram[Table[Sin[n/5.], {n, 500}]]").unwrap(),
    "-Graphics-"
  );
}

#[test]
fn cepstrogram_returns_graphics() {
  assert_eq!(
    interpret(
      "Cepstrogram[Audio[Table[Sin[2 Pi 440 n/8000.], {n, 0, 1999}], \
       SampleRate -> 8000]]"
    )
    .unwrap(),
    "-Graphics-"
  );
}

#[test]
fn periodogram_returns_graphics() {
  assert_eq!(
    interpret("Periodogram[Table[Sin[2 Pi 100 n/1000.], {n, 0, 999}]]")
      .unwrap(),
    "-Graphics-"
  );
}

#[test]
fn periodogram_of_audio_returns_graphics() {
  assert_eq!(
    interpret(
      "Periodogram[Audio[Table[Sin[2 Pi 440 n/8000.], {n, 0, 1999}], \
       SampleRate -> 8000]]"
    )
    .unwrap(),
    "-Graphics-"
  );
}

// ─── WienerFilter ────────────────────────────────────────────────────────────

#[test]
fn wiener_filter_constant_signal_unchanged() {
  assert_eq!(
    interpret("WienerFilter[{1., 1., 1., 1.}, 1]").unwrap(),
    "{1., 1., 1., 1.}"
  );
}

#[test]
fn wiener_filter_zero_noise_nearly_returns_signal() {
  // (The variance is regularized by the square root of the machine epsilon.)
  assert_eq!(
    interpret("WienerFilter[{1., 2., 3., 4.}, 1, 0]").unwrap(),
    "{1.0000000223517402, 2., 3., 3.9999999776482595}"
  );
}

#[test]
fn wiener_filter_2d_constant_unchanged() {
  assert_eq!(
    interpret("WienerFilter[{{2., 2.}, {2., 2.}}, 1]").unwrap(),
    "{{2., 2.}, {2., 2.}}"
  );
}

#[test]
fn wiener_filter_smooths_spike() {
  assert_eq!(
    interpret("WienerFilter[{0., 0., 1., 0., 0.}, 2][[3]] < 1.").unwrap(),
    "True"
  );
}

#[test]
fn wiener_filter_on_audio_returns_audio() {
  assert_eq!(
    interpret(
      "Head[WienerFilter[Audio[{0., 0.5, 0., 0.5}, SampleRate -> 8000], 1]]"
    )
    .unwrap(),
    "Audio"
  );
}

// ─── TotalVariationFilter ────────────────────────────────────────────────────

#[test]
fn total_variation_filter_constant_signal_unchanged() {
  assert_eq!(
    interpret("TotalVariationFilter[{2., 2., 2.}]").unwrap(),
    "{2., 2., 2.}"
  );
}

#[test]
fn total_variation_filter_reduces_spike() {
  assert_eq!(
    interpret("TotalVariationFilter[{0., 0., 5., 0., 0.}, 0.5][[3]] < 5.")
      .unwrap(),
    "True"
  );
}

#[test]
fn total_variation_filter_2d() {
  assert_eq!(
    interpret("TotalVariationFilter[{{1., 1.}, {1., 1.}}]").unwrap(),
    "{{1., 1.}, {1., 1.}}"
  );
}

#[test]
fn total_variation_filter_on_audio_returns_audio() {
  assert_eq!(
    interpret("Head[TotalVariationFilter[Audio[{0., 0.5, 0., 0.5}], 0.2]]")
      .unwrap(),
    "Audio"
  );
}

#[test]
fn total_variation_filter_scales_with_the_data() {
  assert_eq!(
    interpret(
      "d = {0., 0., 1., 0., 0., 1., 1., 1., 0.5, 0.}; \
       Max[Abs[TotalVariationFilter[100 d]/100 - TotalVariationFilter[d]]] < 10^-12"
    )
    .unwrap(),
    "True"
  );
}

// A zero parameter (with options) leaves an image as it is, keeping its type.
#[test]
fn total_variation_filter_image_zero_parameter() {
  assert_eq!(
    interpret(
      "r = TotalVariationFilter[Image[{{10, 200, 30}, {40, 50, 60}}, \"Byte\"], \
       0., Method -> \"Gaussian\", MaxIterations -> 10]; \
       {ImageType[r], ImageData[r, \"Byte\"]}"
    )
    .unwrap(),
    "{Byte, {{10, 200, 30}, {40, 50, 60}}}"
  );
}

#[test]
fn total_variation_filter_image_smooths() {
  assert_eq!(
    interpret(
      "r = TotalVariationFilter[Image[{{0., 1., 0.}, {1., 0.5, 0.2}}], 0.2]; \
       {Head[r], ImageType[r], ImageData[r][[1, 2]] < 1.}"
    )
    .unwrap(),
    "{Image, Real32, True}"
  );
}

// ─── Shared filters on Audio ─────────────────────────────────────────────────

#[test]
fn mean_filter_on_audio() {
  assert_eq!(
    interpret("MeanFilter[Audio[{0., 1., 0., 1., 0.}], 1]").unwrap(),
    "Audio[{0.5, 0.3333333333333333, 0.6666666666666666, \
     0.3333333333333333, 0.5}, SampleRate -> 44100]"
  );
}

#[test]
fn mean_filter_on_lists_still_works() {
  assert_eq!(interpret("MeanFilter[{1, 5, 9}, 1]").unwrap(), "{3, 5, 7}");
}

#[test]
fn lowpass_filter_on_audio_returns_audio() {
  assert_eq!(
    interpret(
      "Head[LowpassFilter[Audio[Table[Sin[2 Pi 100 n/8000.] + \
       Sin[2 Pi 3000 n/8000.], {n, 0, 499}], SampleRate -> 8000], 2 Pi 500]]"
    )
    .unwrap(),
    "Audio"
  );
}

#[test]
fn lowpass_filter_on_audio_removes_high_frequency() {
  // After lowpassing at 500 Hz, the 3 kHz component is gone: the RMS of
  // the mixed signal (≈1) drops to that of a single sine (≈0.707).
  assert_eq!(
    interpret(
      "Round[QuantityMagnitude[AudioMeasurements[LowpassFilter[\
       Audio[Table[Sin[2 Pi 100 n/8000.] + Sin[2 Pi 3000 n/8000.], \
       {n, 0, 1999}], SampleRate -> 8000], 2 Pi 500], \
       \"FundamentalFrequency\"]]]"
    )
    .unwrap(),
    "100"
  );
}

// ─── Statistics on Audio objects ─────────────────────────────────────────────

#[test]
fn mean_of_audio() {
  assert_eq!(interpret("Mean[Audio[{0., 1.}]]").unwrap(), "0.5");
}

#[test]
fn median_of_audio() {
  assert_eq!(interpret("Median[Audio[{0.1, 0.9, 0.5}]]").unwrap(), "0.5");
}

#[test]
fn variance_of_multichannel_audio() {
  // Machine-real samples give a machine-real variance, whole number or not.
  assert_eq!(
    interpret("Variance[Audio[{{0., 1.}, {2., 4.}}]]").unwrap(),
    "{0.5, 2.}"
  );
}

#[test]
fn quantile_of_audio() {
  assert_eq!(
    interpret("Quantile[Audio[{0.1, 0.2, 0.3, 0.4}], 0.5]").unwrap(),
    "0.2"
  );
}

#[test]
fn mean_of_list_still_works() {
  assert_eq!(interpret("Mean[{1, 2, 3}]").unwrap(), "2");
}

// ─── Sound/Play input ────────────────────────────────────────────────────────

#[test]
fn audio_measurements_accepts_play_expression() {
  // Play synthesizes at 8000 Hz, so one second gives Quantity[1., s].
  assert_eq!(
    interpret(
      "AudioMeasurements[Play[Sin[2 Pi 440 t], {t, 0, 1}], \"Duration\"]"
    )
    .unwrap(),
    "Quantity[1., Seconds]"
  );
}

// A `SampleRate -> r` option on `Play` sets the rate the amplitude function
// is synthesized at — the rate the sound reports and the number of samples
// one second of it holds.
#[test]
fn play_honors_its_sample_rate_option() {
  let form =
    |code: &str| interpret(&format!("ToString[{code}, InputForm]")).unwrap();
  assert_eq!(
    form("AudioSampleRate[Play[Sin[t], {t, 0, 1}]]"),
    "Quantity[8000, \"Hertz\"]"
  );
  assert_eq!(
    form("AudioSampleRate[Play[Sin[t], {t, 0, 1}, SampleRate -> 2^13]]"),
    "Quantity[8192, \"Hertz\"]"
  );
  // The sound still lasts a second — it just holds `rate` samples of it.
  assert_eq!(
    form("AudioLength[Play[Sin[t], {t, 0, 1}, SampleRate -> 2^13]]"),
    "Quantity[8192, \"Samples\"]"
  );
  assert_eq!(
    form("AudioLength[Play[Sin[t], {t, 0, 1}]]"),
    "Quantity[8000, \"Samples\"]"
  );
}

// An unusable rate falls back to the 8000 Hz default rather than dropping
// the sound.
#[test]
fn play_falls_back_to_the_default_rate() {
  let form =
    |code: &str| interpret(&format!("ToString[{code}, InputForm]")).unwrap();
  assert_eq!(
    form("AudioSampleRate[Play[Sin[t], {t, 0, 1}, SampleRate -> 0]]"),
    "Quantity[8000, \"Hertz\"]"
  );
}

// Everything past the time iterator has to be an option; a bare value there
// is reported and leaves the call unevaluated.
#[test]
fn play_reports_a_non_option_after_the_iterator() {
  assert_eq!(
    interpret("Play[Sin[t], {t, 0, 1}, 5]").unwrap(),
    "Play[Sin[t], {t, 0, 1}, 5]"
  );
  assert_eq!(
    interpret("Head[Play[Sin[t], {t, 0, 1}, SampleRate -> 16000]]").unwrap(),
    "Sound"
  );
}

// ─── Capture / web search stubs ──────────────────────────────────────────────

#[test]
fn audio_capture_fails_without_device() {
  assert_eq!(interpret("AudioCapture[]").unwrap(), "$Failed");
}

#[test]
fn web_audio_search_fails_without_service() {
  assert_eq!(interpret("WebAudioSearch[\"rooster\"]").unwrap(), "$Failed");
}

// ─── WAV round trip ──────────────────────────────────────────────────────────

#[test]
fn wav_export_import_round_trip() {
  let path = temp_file("woxi_roundtrip.wav");
  // Export 4 samples at 8 kHz, re-import, and measure: 16-bit
  // quantization keeps values within 1/32768 of the originals.
  let code = format!(
    "Export[\"{path}\", Audio[{{0., 0.5, -0.5, 1.}}, \
     SampleRate -> 8000], \"WAV\"]; \
     a = Import[\"{path}\"]; \
     {{AudioMeasurements[a, \"Duration\"], \
     Round[AudioMeasurements[a, \"Max\"], 0.001], \
     Round[AudioMeasurements[a, \"Min\"], 0.001]}}"
  );
  assert_eq!(
    interpret(&code).unwrap(),
    "{Quantity[0.0005, Seconds], 1., -0.5}"
  );
  std::fs::remove_file(&path).ok();
}

#[test]
fn audio_from_wav_file_measurable() {
  let path = temp_file("woxi_file_backed.wav");
  let code = format!(
    "Export[\"{path}\", Audio[{{0.25, 0.25}}, SampleRate -> 4000], \
     \"WAV\"]; \
     AudioMeasurements[Audio[File[\"{path}\"]], \"Duration\"]"
  );
  assert_eq!(interpret(&code).unwrap(), "Quantity[0.0005, Seconds]");
  std::fs::remove_file(&path).ok();
}

// Duration[obj] / Duration[obj, unit] — all outputs verified against
// wolframscript.
mod duration {
  use super::*;

  #[test]
  fn time_series() {
    // tmax - tmin, exact.
    assert_eq!(
      interpret("Duration[TimeSeries[{{1, 5}, {3, 6}, {7, 9}}]]").unwrap(),
      "Quantity[6, Seconds]"
    );
  }

  #[test]
  fn audio() {
    // Sample count over sample rate, machine precision.
    assert_eq!(
      interpret("Duration[Audio[{0.1, 0.2, 0.3, 0.4}, SampleRate -> 2]]")
        .unwrap(),
      "Quantity[2., Seconds]"
    );
    assert_eq!(
      interpret("Duration[Audio[Table[0., 44100]]]").unwrap(),
      "Quantity[1., Seconds]"
    );
  }

  #[test]
  fn sound_notes_sum_sequentially() {
    assert_eq!(
      interpret("Duration[Sound[SoundNote[\"C\", 1.5]]]").unwrap(),
      "Quantity[1.5, Seconds]"
    );
    // The default note duration is 1; results are machine precision.
    assert_eq!(
      interpret("Duration[Sound[SoundNote[\"C\"]]]").unwrap(),
      "Quantity[1., Seconds]"
    );
    assert_eq!(
      interpret("Duration[Sound[{SoundNote[\"C\"], SoundNote[\"E\", 2]}]]")
        .unwrap(),
      "Quantity[3., Seconds]"
    );
    assert_eq!(
      interpret("Duration[Sound[{SoundNote[\"C\", 3], SoundNote[\"E\", 2]}]]")
        .unwrap(),
      "Quantity[5., Seconds]"
    );
  }

  #[test]
  fn sound_rescaled_to_a_duration() {
    // `Sound[primitives, dur]` rescales the primitives to fill `dur`
    // seconds, whatever their own lengths add up to.
    assert_eq!(
      interpret("Duration[Sound[{SoundNote[0, 1], SoundNote[4, 3]}, 2]]")
        .unwrap(),
      "Quantity[2., Seconds]"
    );
    assert_eq!(
      interpret(
        "Duration[Sound[{SoundNote[{0, 4, 7}, 4], SoundNote[{2, 7, 11}, 1/4]}, 2]]"
      )
      .unwrap(),
      "Quantity[2., Seconds]"
    );
    // A sampled segment is stretched the same way.
    assert_eq!(
      interpret(
        "Duration[Sound[SampledSoundList[Table[Sin[n/3.], {n, 800}], 800], 3]]"
      )
      .unwrap(),
      "Quantity[3., Seconds]"
    );
  }

  #[test]
  fn unit_conversion() {
    assert_eq!(
      interpret(
        "Duration[Audio[{0.1, 0.2, 0.3, 0.4}, SampleRate -> 2], \"Milliseconds\"]"
      )
      .unwrap(),
      "Quantity[2000., Milliseconds]"
    );
  }

  #[test]
  fn non_objects_emit_durinv() {
    clear_state();
    let r = interpret_with_stdout("Duration[x]").unwrap();
    assert_eq!(r.result, "Duration[x]");
    assert!(r.warnings[0].contains(
      "Duration::durinv: Expecting an audio, sound, video, time series or \
       date interval object instead of x."
    ));

    clear_state();
    let r = interpret_with_stdout("Duration[5]").unwrap();
    assert_eq!(r.result, "Duration[5]");
    assert!(r.warnings[0].contains("Duration::durinv"));
  }
}

// The audio accessors: what an audio object is made of. Values verified
// against wolframscript.
mod audio_accessors {
  use super::*;

  /// The result of `code`, written the way `InputForm` writes it.
  fn form(code: &str) -> String {
    interpret(&format!("ToString[{code}, InputForm]")).unwrap()
  }

  // The samples come back one list per channel, even when there is one.
  #[test]
  fn the_data_is_a_list_per_channel() {
    clear_state();
    assert_eq!(form("AudioData[Audio[{0., 0.5, 1.}]]"), "{{0., 0.5, 1.}}");
    assert_eq!(
      form("AudioData[Audio[{{0., 0.5}, {1., 0.}}]]"),
      "{{0., 0.5}, {1., 0.}}"
    );
    // Whole-number samples are still samples.
    assert_eq!(form("AudioData[Audio[{0, 1}]]"), "{{0., 1.}}");
  }

  #[test]
  fn the_shape_and_rate_are_read_off_the_object() {
    clear_state();
    for (code, expected) in [
      ("AudioChannels[Audio[{0., 0.5, 1.}]]", "1"),
      ("AudioChannels[Audio[{{0., 0.5}, {1., 0.}}]]", "2"),
      (
        "AudioLength[Audio[{0., 0.5, 1.}]]",
        "Quantity[3, \"Samples\"]",
      ),
      (
        "AudioLength[Audio[{{0., 0.5}, {1., 0.}}]]",
        "Quantity[2, \"Samples\"]",
      ),
      (
        "AudioSampleRate[Audio[{0., 0.5, 1.}]]",
        "Quantity[44100, \"Hertz\"]",
      ),
      (
        "AudioSampleRate[Audio[{0., 0.5}, SampleRate -> 8000]]",
        "Quantity[8000, \"Hertz\"]",
      ),
      ("AudioType[Audio[{0., 0.5}]]", "\"Real32\""),
      ("AudioType[Audio[{{0., 0.5}, {1., 0.}}]]", "\"Real32\""),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }

  // An integer type scales the samples onto its range and clips at the ends,
  // so a full-scale 1. lands one below the top.
  #[test]
  fn an_integer_type_scales_the_samples() {
    clear_state();
    for (code, expected) in [
      (
        "AudioData[Audio[{0., 0.5, 1., -1.}], \"SignedInteger16\"]",
        "{{0, 16384, 32767, -32768}}",
      ),
      (
        "AudioData[Audio[{0., 0.5, 1., -1.}], \"SignedInteger8\"]",
        "{{0, 64, 127, -128}}",
      ),
      // The real types and Automatic hand back the samples themselves.
      (
        "AudioData[Audio[{0., 0.5, 1., -1.}], \"Real32\"]",
        "{{0., 0.5, 1., -1.}}",
      ),
      (
        "AudioData[Audio[{0., 0.5, 1., -1.}], \"Real64\"]",
        "{{0., 0.5, 1., -1.}}",
      ),
      (
        "AudioData[Audio[{0., 0.5, 1., -1.}], Automatic]",
        "{{0., 0.5, 1., -1.}}",
      ),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }

  // AudioQ asks whether the expression IS an audio object, which a Sound is
  // not however readily it turns into samples.
  #[test]
  fn audio_q_wants_an_audio_object() {
    clear_state();
    assert_eq!(interpret("AudioQ[Audio[{0., 0.5}]]").unwrap(), "True");
    assert_eq!(
      interpret("AudioQ[Audio[{{0., 0.5}, {1., 0.}}]]").unwrap(),
      "True"
    );
    for code in ["AudioQ[5]", "AudioQ[{1, 2}]", "AudioQ[Sound[SoundNote[0]]]"] {
      assert_eq!(interpret(code).unwrap(), "False", "{code}");
    }
  }

  #[test]
  fn anything_that_is_not_audio_is_reported() {
    clear_state();
    for name in [
      "AudioData",
      "AudioChannels",
      "AudioLength",
      "AudioSampleRate",
      "AudioType",
    ] {
      let code = format!("{name}[5]");
      let result = interpret_with_stdout(&code).unwrap();
      assert_eq!(result.result, format!("{name}[5]"), "{code}");
      assert!(
        result
          .warnings
          .iter()
          .any(|w| w.contains(&format!("{name}::audio"))),
        "expected {name}::audio, got {:?}",
        result.warnings
      );
    }
    // A sample type it does not know is reported too.
    let result =
      interpret_with_stdout("AudioData[Audio[{0., 0.5}], \"Byte\"]").unwrap();
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.contains("AudioData::audiodtype")),
      "expected ::audiodtype, got {:?}",
      result.warnings
    );
  }
}

// AudioNormalize, AudioReverse and AudioPad. Values verified against
// wolframscript.
mod audio_normalize_reverse_pad {
  use super::*;

  /// The result of `code`, written the way `InputForm` writes it.
  fn form(code: &str) -> String {
    interpret(&format!("ToString[{code}, InputForm]")).unwrap()
  }

  // The scale is taken over every channel at once, so the balance between
  // them survives — the quieter channel does not reach full scale.
  #[test]
  fn normalizing_brings_the_loudest_sample_to_full_scale() {
    clear_state();
    for (code, expected) in [
      ("AudioData[AudioNormalize[Audio[{0., 0.5}]]]", "{{0., 1.}}"),
      (
        "AudioData[AudioNormalize[Audio[{0., 0.25, -0.5}]]]",
        "{{0., 0.5, -1.}}",
      ),
      // The peak may be negative, and may already be past full scale.
      (
        "AudioData[AudioNormalize[Audio[{0., -0.5}]]]",
        "{{0., -1.}}",
      ),
      ("AudioData[AudioNormalize[Audio[{0., 2.}]]]", "{{0., 1.}}"),
      (
        "AudioData[AudioNormalize[Audio[{{0., 0.5}, {0., 0.25}}]]]",
        "{{0., 1.}, {0., 0.5}}",
      ),
      // Silence is left alone rather than divided by nothing.
      ("AudioData[AudioNormalize[Audio[{0., 0.}]]]", "{{0., 0.}}"),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
    assert_eq!(
      form("AudioLength[AudioNormalize[Audio[{0., 0.5}]]]"),
      "Quantity[2, \"Samples\"]"
    );
    assert_eq!(
      interpret("Head[AudioNormalize[Audio[{0., 0.5}]]]").unwrap(),
      "Audio"
    );
  }

  #[test]
  fn reversing_plays_each_channel_backwards() {
    clear_state();
    for (code, expected) in [
      (
        "AudioData[AudioReverse[Audio[{0., 0.5, 1.}]]]",
        "{{1., 0.5, 0.}}",
      ),
      (
        "AudioData[AudioReverse[Audio[{{0., 0.5}, {1., 0.}}]]]",
        "{{0.5, 0.}, {0., 1.}}",
      ),
      ("AudioData[AudioReverse[Audio[{1.}]]]", "{{1.}}"),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
    // The rate rides along.
    assert_eq!(
      form(
        "AudioSampleRate[AudioReverse[Audio[{0., 0.5}, SampleRate -> 8000]]]"
      ),
      "Quantity[8000, \"Hertz\"]"
    );
  }

  // A bare amount counts SECONDS and goes on the end only; a pair puts one
  // amount on each side.
  #[test]
  fn padding_measures_in_seconds_unless_told_otherwise() {
    clear_state();
    for (code, expected) in [
      // One second at two samples a second is two samples, at the end.
      (
        "AudioData[AudioPad[Audio[{1.}, SampleRate -> 2], 1]]",
        "{{1., 0., 0.}}",
      ),
      (
        "AudioData[AudioPad[Audio[{1.}, SampleRate -> 2], {1, 2}]]",
        "{{0., 0., 1., 0., 0., 0., 0.}}",
      ),
      (
        "AudioData[AudioPad[Audio[{1.}, SampleRate -> 2], 0]]",
        "{{1.}}",
      ),
      (
        "AudioData[AudioPad[Audio[{1.}, SampleRate -> 2], {0, 1}]]",
        "{{1., 0., 0.}}",
      ),
      // A Quantity in Samples counts samples instead.
      (
        "AudioData[AudioPad[Audio[{1., 2.}], Quantity[2, \"Samples\"]]]",
        "{{1., 2., 0., 0.}}",
      ),
      (
        "AudioData[AudioPad[Audio[{{1., 2.}, {3., 4.}}, SampleRate -> 2], \
         Quantity[1, \"Samples\"]]]",
        "{{1., 2., 0.}, {3., 4., 0.}}",
      ),
      // A third argument says what to pad with.
      (
        "AudioData[AudioPad[Audio[{1.}, SampleRate -> 2], 1, 0.5]]",
        "{{1., 0.5, 0.5}}",
      ),
    ] {
      let code = code.replace("         ", "");
      assert_eq!(form(&code), expected, "{code}");
    }
    // A second at the default rate is a second's worth of samples.
    assert_eq!(
      form("AudioLength[AudioPad[Audio[{1.}], 1]]"),
      "Quantity[44101, \"Samples\"]"
    );
    assert_eq!(
      form("AudioSampleRate[AudioPad[Audio[{1.}, SampleRate -> 2], 1]]"),
      "Quantity[2, \"Hertz\"]"
    );
  }

  #[test]
  fn anything_that_is_not_audio_is_reported() {
    clear_state();
    for (code, name) in [
      ("AudioNormalize[5]", "AudioNormalize"),
      ("AudioReverse[5]", "AudioReverse"),
      ("AudioPad[5, 1]", "AudioPad"),
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert!(
        result
          .warnings
          .iter()
          .any(|w| w.contains(&format!("{name}::audio"))),
        "expected {name}::audio, got {:?}",
        result.warnings
      );
    }
  }

  /// Regression: `AudioType` answered `Real32` whatever type the audio was
  /// built with.
  #[test]
  fn audio_type_keeps_the_given_sample_type() {
    assert_eq!(
      interpret("AudioType[Audio[{0.1, -0.2, 0.3}, \"SignedInteger16\"]]")
        .unwrap(),
      "SignedInteger16"
    );
    assert_eq!(
      interpret("AudioType[Audio[{0.1, -0.2, 0.3}]]").unwrap(),
      "Real32"
    );
  }

  /// The InputForm is Wolfram's stored form, and reads back.
  #[test]
  fn input_form_is_the_stored_form() {
    assert_eq!(
      interpret("ToString[InputForm[Audio[{0.1, -0.2}, SampleRate -> 8000]]]")
        .unwrap(),
      "Audio[NumericArray[{{0.10000000149011612, -0.20000000298023224}}, \"Real32\"], \
       \"Real32\", Appearance -> Automatic, AudioOutputDevice -> Automatic, SampleRate -> 8000, \
       SoundVolume -> 1]"
    );
    assert_eq!(
      interpret(
        "a = Audio[{0.1, -0.2}, SampleRate -> 8000]; \
         AudioLength[ToExpression[ToString[InputForm[a]]]]"
      )
      .unwrap(),
      "Quantity[2, Samples]"
    );
  }

  /// Integer sample types hold integers: positive values span up to
  /// 2^(b-1) - 1, negative ones down to -2^(b-1).
  #[test]
  fn integer_samples() {
    assert_eq!(
      interpret("AudioData[Audio[NumericArray[{{3277, -6553}}, \"Integer16\"], \"SignedInteger16\"]]")
        .unwrap(),
      "{{0.1000091555528428, -0.199981689453125}}"
    );
    assert_eq!(
      interpret("AudioData[Audio[{0.1, -0.2}, \"SignedInteger16\"]]").unwrap(),
      "{{0., 0.}}"
    );
  }
}

mod periodogram_array {
  use super::*;

  #[test]
  fn plain_partitioned_and_windowed() {
    assert_eq!(
      interpret("PeriodogramArray[{1, 2, 3, 1}]").unwrap(),
      "{12.25, 1.25, 0.25, 1.25}"
    );
    assert_eq!(
      interpret("PeriodogramArray[{1, 2, 3, 1, 4}, 2]").unwrap(),
      "{6.25, 1.25}"
    );
    assert_eq!(
      interpret("PeriodogramArray[{1, 2, 3, 1}, 4, 4, {1, 2, 1, 1}]").unwrap(),
      "{11.571428571428571, 1.857142857142857, 0.14285714285714285, \
       1.857142857142857}"
    );
    assert_eq!(
      interpret(
        "Round[PeriodogramArray[{1, 2, 3, 1}, 4, 4, HannWindow], 0.001]"
      )
      .unwrap(),
      "{12.5, 6.5, 0.5, 6.5}"
    );
    assert_eq!(
      interpret("PeriodogramArray[{1, 2, 3, 1}, FourierParameters -> {1, -1}]")
        .unwrap(),
      "{49., 5., 1., 5.}"
    );
    // Exact input is numericized; a matrix gives the 2D periodogram.
    assert_eq!(
      interpret("PeriodogramArray[{(1 + Sqrt[5])/2, 1, 2, 1}][[1]]").unwrap(),
      "7.890576474687264"
    );
    assert_eq!(
      interpret("PeriodogramArray[{{1, 2}, {3, 4}}]").unwrap(),
      "{{25., 1.}, {4., 0.}}"
    );
  }
}
