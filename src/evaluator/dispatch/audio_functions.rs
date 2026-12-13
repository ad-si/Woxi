//! Dispatch for the audio-processing heads: editing (AudioAmplify,
//! AudioTrim, AudioJoin, AudioPitchShift), analysis (AudioMeasurements,
//! AudioLocalMeasurements, AudioIntervals), the short-time Fourier
//! transform (ShortTimeFourier), the spectral plots (Spectrogram,
//! Periodogram, Cepstrogram), the noise-removal filters (WienerFilter,
//! TotalVariationFilter), and the Audio paths of shared functions
//! (Mean/Median/Variance/Quantile, MeanFilter, LowpassFilter).

#[allow(unused_imports)]
use super::*;
use crate::functions::audio_ast as audio;

pub(super) fn dispatch_audio_functions(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  match name {
    "Duration" => Some(audio::duration_ast(args)),
    "AudioAmplify" => Some(audio::edit::audio_amplify_ast(args)),
    "AudioTrim" => Some(audio::edit::audio_trim_ast(args)),
    "AudioJoin" => Some(audio::edit::audio_join_ast(args)),
    "AudioPitchShift" => Some(audio::edit::audio_pitch_shift_ast(args)),
    "AudioMeasurements" => Some(audio::measure::audio_measurements_ast(args)),
    "AudioLocalMeasurements" => {
      Some(audio::measure::audio_local_measurements_ast(args))
    }
    "AudioIntervals" => Some(audio::measure::audio_intervals_ast(args)),
    "ShortTimeFourier" => Some(audio::spectral::short_time_fourier_ast(args)),
    "Spectrogram" => Some(audio::spectral::spectrogram_ast(args)),
    "AudioQ" => Some(audio::audio_q_ast(args)),
    "AudioNormalize" => Some(audio::edit::audio_normalize_ast(args)),
    "AudioReverse" => Some(audio::edit::audio_reverse_ast(args)),
    "AudioPad" => Some(audio::edit::audio_pad_ast(args)),
    "AudioData" => Some(audio::audio_data_ast(args)),
    "AudioChannels" => Some(audio::audio_channels_ast(args)),
    "AudioLength" => Some(audio::audio_length_ast(args)),
    "AudioSampleRate" => Some(audio::audio_sample_rate_ast(args)),
    "AudioType" => Some(audio::audio_type_ast(args)),
    "Cepstrogram" => Some(audio::spectral::cepstrogram_ast(args)),
    "Periodogram" => Some(audio::spectral::periodogram_ast(args)),
    "PeriodogramArray" if !args.is_empty() => {
      Some(audio::spectral::periodogram_array_ast(args))
    }
    // A call of anything but an image, audio or video, a symbol or an
    // empty list is no data.
    "WienerFilter"
      if matches!(args.first(), Some(Expr::FunctionCall { name, .. })
        if !matches!(name.as_str(), "Audio" | "Image" | "Image3D" | "Video"
          | "SparseArray" | "NumericArray"))
        || matches!(args.first(), Some(Expr::Identifier(_)))
        || matches!(args.first(), Some(Expr::List(items)) if items.is_empty()) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "WienerFilter::imginv: Expecting an image or a nonempty real numeric \
         array instead of ",
        &args[0],
        ".",
      ));
      Some(Ok(crate::helpers::unevaluated("WienerFilter", args)))
    }
    "WienerFilter" => Some(audio::filters::wiener_filter_ast(args)),
    "TotalVariationFilter" => {
      Some(audio::filters::total_variation_filter_ast(args))
    }
    // Shared heads: only claimed when the first argument is an audio
    // object; otherwise the regular list/image dispatch continues.
    "MeanFilter" => audio::filters::mean_filter_audio_ast(args),
    "LowpassFilter" => audio::filters::lowpass_filter_audio_ast(args),
    "Mean" | "Median" | "Variance" | "Quantile" => {
      audio::measure::audio_stat_ast(name, args)
    }
    // AudioCapture[] records from a microphone; this environment has no
    // audio input device, so it fails like wolframscript does headless.
    "AudioCapture" if args.is_empty() => Some(Ok(fail_expr())),
    // WebAudioSearch requires the paid web audio search service; without
    // service credentials it fails.
    // (Only a search string is searched for: anything else stays.)
    "WebAudioSearch" if matches!(args.first(), Some(Expr::String(_))) => {
      Some(Ok(fail_expr()))
    }
    _ => None,
  }
}
