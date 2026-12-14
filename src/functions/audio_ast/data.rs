//! Audio processing functions (the Wolfram *Audio Processing* guide page):
//! editing (AudioAmplify, AudioTrim, AudioJoin, AudioPitchShift), analysis
//! (AudioMeasurements, AudioLocalMeasurements, AudioIntervals), the
//! short-time Fourier transform (ShortTimeFourier and its
//! ShortTimeFourierData object), the spectral plots (Spectrogram,
//! Periodogram, Cepstrogram), and noise-removal filters (WienerFilter,
//! TotalVariationFilter, plus Audio support for LowpassFilter/MeanFilter).
//!
//! Audio objects are handled in their canonical symbolic form
//! `Audio[data, SampleRate -> r]` (see [`crate::functions::sound`]): sample
//! data is a flat list (mono) or a list of per-channel lists, file-backed
//! audio is decoded when the file is a WAV, and `Sound`/`Play` expressions
//! are synthesized through the `Play` sampler.

use super::*;
use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::sound;

/// In-memory view of an audio object: per-channel samples plus the sample
/// rate in Hz. Channels are non-empty and equally long.
#[derive(Clone, Debug)]
pub struct AudioData {
  pub channels: Vec<Vec<f64>>,
  pub rate: f64,
}

impl AudioData {
  /// Number of sample frames per channel.
  pub fn len(&self) -> usize {
    self.channels.first().map_or(0, std::vec::Vec::len)
  }

  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Duration in seconds.
  pub fn duration(&self) -> f64 {
    self.len() as f64 / self.rate
  }

  /// Average all channels into a single mono channel (used by the analysis
  /// functions, which measure the mixed-down signal).
  pub fn mixdown(&self) -> Vec<f64> {
    if self.channels.len() == 1 {
      return self.channels[0].clone();
    }
    let n = self.len();
    let k = self.channels.len() as f64;
    (0..n)
      .map(|i| self.channels.iter().map(|c| c[i]).sum::<f64>() / k)
      .collect()
  }
}

/// Extract per-channel samples from an `Audio` data argument: a flat list of
/// samples (mono) or a list of per-channel lists. Unlike the playback path in
/// [`crate::functions::sound`], values are NOT clipped to [-1, 1] — analysis
/// and editing operate on the stored values.
fn samples_from_list(data: &Expr) -> Option<Vec<Vec<f64>>> {
  let Expr::List(items) = data else {
    return None;
  };
  if items.is_empty() {
    return None;
  }
  let lists: Vec<Vec<Expr>> =
    if items.iter().all(|i| matches!(i, Expr::List(_))) {
      items
        .iter()
        .map(|i| match i {
          Expr::List(l) => l.to_vec(),
          _ => unreachable!(),
        })
        .collect()
    } else {
      vec![items.to_vec()]
    };
  let mut channels = Vec::with_capacity(lists.len());
  for list in &lists {
    let mut ch = Vec::with_capacity(list.len());
    for sample in list {
      ch.push(try_eval_to_f64(sample)?);
    }
    channels.push(ch);
  }
  let len = channels[0].len();
  if len == 0 || channels.iter().any(|c| c.len() != len) {
    return None;
  }
  Some(channels)
}

/// Parse an audio-like expression into sample data: `Audio[{…}, opts]`
/// (sample data), `Audio[File["x.wav"]]` / `Audio["x.wav"]` (decoded when
/// the file is a readable WAV), or a `Sound`/`Play` expression (synthesized
/// at 8000 Hz). Returns `None` for anything else.
pub fn parse_audio(expr: &Expr) -> Option<AudioData> {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Audio" && !args.is_empty() =>
    {
      // Integer samples — `Audio[{…}, "SignedInteger16"]` or Wolfram's
      // stored `Audio[NumericArray[{…}, "Integer16"], …]` — span their
      // type's range.
      let declared = match args.get(1) {
        Some(Expr::String(t)) => integer_sample_bits(t),
        _ => None,
      };
      // A WAV file path stands for the recording it holds.
      if let Expr::String(path) = &args[0]
        && path.to_lowercase().ends_with(".wav")
        && let Ok(bytes) = std::fs::read(crate::vfs::resolve(path))
        && let Some(audio) = decode_wav(&bytes)
      {
        return Some(audio);
      }
      if let Some(mut channels) = samples_from_list(&args[0]) {
        if let Some(bits) = declared {
          // The values are taken as integers, as in Wolfram.
          for c in &mut channels {
            for v in c.iter_mut() {
              *v = v.round();
            }
          }
          scale_integer_samples(&mut channels, bits);
        }
        return Some(AudioData {
          channels,
          rate: sound::audio_sample_rate(args),
        });
      }
      if let Expr::FunctionCall {
        name: na,
        args: na_args,
      } = &args[0]
        && na == "NumericArray"
        && let Some(mut channels) = na_args.first().and_then(samples_from_list)
      {
        let bits = match na_args.get(1) {
          Some(Expr::String(t)) => integer_sample_bits(t),
          _ => None,
        };
        if let Some(bits) = bits.or(declared) {
          scale_integer_samples(&mut channels, bits);
        }
        return Some(AudioData {
          channels,
          rate: sound::audio_sample_rate(args),
        });
      }
      let path = sound::audio_file_source(&args[0])?;
      let bytes = std::fs::read(crate::vfs::resolve(&path)).ok()?;
      decode_wav(&bytes)
    }
    Expr::FunctionCall { name, .. } if name == "Sound" || name == "Play" => {
      let (channels, rate) = sound::sound_to_channels(expr)?;
      Some(AudioData {
        channels,
        rate: rate as f64,
      })
    }
    _ => None,
  }
}

/// The width of an integer sample type (`"SignedInteger16"` or the
/// `NumericArray` type `"Integer16"`).
pub fn integer_sample_bits(t: &str) -> Option<u32> {
  match t {
    "SignedInteger8" | "Integer8" => Some(8),
    "SignedInteger16" | "Integer16" => Some(16),
    "SignedInteger32" | "Integer32" => Some(32),
    _ => None,
  }
}

/// Integer samples to `[-1, 1]`: positive values over `2^(bits-1) - 1`,
/// negative ones over `2^(bits-1)`, as Wolfram reads them.
fn scale_integer_samples(channels: &mut [Vec<f64>], bits: u32) {
  let neg = 2f64.powi(bits as i32 - 1);
  for c in channels.iter_mut() {
    for v in c.iter_mut() {
      *v /= if *v < 0.0 { neg } else { neg - 1.0 };
    }
  }
}

/// A sample in `[-1, 1]` as an integer of `bits` width (the inverse of
/// reading one).
pub fn integer_sample(v: f64, bits: u32) -> i64 {
  let neg = 2f64.powi(bits as i32 - 1);
  (v * if v < 0.0 { neg } else { neg - 1.0 }).round() as i64
}

/// True when the expression looks like an audio object (`Audio`, `Sound`,
/// or `Play` head) — used by shared functions (Mean, MeanFilter, …) to
/// decide whether to take the audio path.
pub fn is_audio_expr(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, .. }
    if name == "Audio" || name == "Sound" || name == "Play")
}

/// Build the canonical `Audio[data, SampleRate -> rate]` expression from
/// sample data: a flat list for mono, one list per channel otherwise.
pub fn make_audio(audio: &AudioData) -> Expr {
  let channel_list = |ch: &[f64]| -> Expr {
    Expr::List(ch.iter().map(|&s| Expr::Real(s)).collect::<Vec<_>>().into())
  };
  let data = if audio.channels.len() == 1 {
    channel_list(&audio.channels[0])
  } else {
    Expr::List(
      audio
        .channels
        .iter()
        .map(|c| channel_list(c))
        .collect::<Vec<_>>()
        .into(),
    )
  };
  let rate_expr = if audio.rate.fract() == 0.0 {
    Expr::Integer(audio.rate as i128)
  } else {
    Expr::Real(audio.rate)
  };
  call(
    "Audio",
    vec![data, rule_expr(id_expr("SampleRate"), rate_expr)],
  )
}

/// Convert a time specification to seconds: a plain number, or
/// `Quantity[x, "Seconds"|"Milliseconds"|"Minutes"|"Hours"]`.
pub fn time_to_seconds(expr: &Expr) -> Option<f64> {
  if let Expr::FunctionCall { name, args } = expr
    && name == "Quantity"
    && args.len() == 2
  {
    let mag = try_eval_to_f64(&args[0])?;
    let unit = match &args[1] {
      Expr::String(s) => s.as_str(),
      Expr::Identifier(s) => s.as_str(),
      _ => return None,
    };
    return match unit {
      "Seconds" => Some(mag),
      "Milliseconds" => Some(mag / 1000.0),
      "Minutes" => Some(mag * 60.0),
      "Hours" => Some(mag * 3600.0),
      _ => None,
    };
  }
  try_eval_to_f64(expr)
}

/// `Quantity[value, unit]` expression.
pub fn quantity(value: f64, unit: &str) -> Expr {
  call("Quantity", vec![Expr::Real(value), str_expr(unit)])
}

/// Linear-interpolation resampling of one channel to `new_len` samples,
/// mapping the first sample to the first and the last to the last.
pub fn resample_to_len(xs: &[f64], new_len: usize) -> Vec<f64> {
  if new_len == 0 || xs.is_empty() {
    return Vec::new();
  }
  if xs.len() == 1 {
    return vec![xs[0]; new_len];
  }
  if new_len == 1 {
    return vec![xs[0]];
  }
  let scale = (xs.len() - 1) as f64 / (new_len - 1) as f64;
  (0..new_len)
    .map(|i| {
      let pos = i as f64 * scale;
      let lo = pos.floor() as usize;
      let hi = (lo + 1).min(xs.len() - 1);
      let frac = pos - lo as f64;
      xs[lo] * (1.0 - frac) + xs[hi] * frac
    })
    .collect()
}

/// Import an audio file as an Audio object: WAV files are decoded into
/// sample data; other audio formats (no decoder available) become
/// file-backed `Audio[File["path"]]` objects, which visual hosts can still
/// play.
pub fn import_audio_file(path: &str) -> Result<Expr, InterpreterError> {
  let ext = std::path::Path::new(path)
    .extension()
    .map_or_default(|e| e.to_string_lossy().to_lowercase());
  if matches!(ext.as_str(), "wav" | "wave") {
    let bytes = std::fs::read(crate::vfs::resolve(path)).map_err(|e| {
      InterpreterError::EvaluationError(format!(
        "Import: cannot open \"{path}\": {e}"
      ))
    })?;
    if let Some(audio) = decode_wav(&bytes) {
      return Ok(make_audio(&audio));
    }
    return Err(InterpreterError::EvaluationError(format!(
      "Import: \"{path}\" is not a valid WAV file"
    )));
  }
  if !crate::vfs::exists(path) {
    return Err(InterpreterError::EvaluationError(format!(
      "Import: cannot open \"{path}\": file not found"
    )));
  }
  Ok(call1("Audio", call1("File", str_expr(path))))
}

// ---------------------------------------------------------------------------
// WAV decoding
// ---------------------------------------------------------------------------

/// Decode a RIFF/WAVE byte stream into per-channel samples in [-1, 1].
/// Supports PCM (8/16/24/32-bit integer) and IEEE-float (32/64-bit) data,
/// including WAVE_FORMAT_EXTENSIBLE headers.
fn decode_wav(bytes: &[u8]) -> Option<AudioData> {
  if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
    return None;
  }
  let mut format: Option<(u16, u16, u32, u16)> = None; // (tag, channels, rate, bits)
  let mut data: Option<&[u8]> = None;
  let mut pos = 12usize;
  while pos + 8 <= bytes.len() {
    let id = &bytes[pos..pos + 4];
    let size =
      u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
    let body_end = (pos + 8 + size).min(bytes.len());
    let body = &bytes[pos + 8..body_end];
    match id {
      b"fmt " if body.len() >= 16 => {
        let mut tag = u16::from_le_bytes(body[0..2].try_into().ok()?);
        let channels = u16::from_le_bytes(body[2..4].try_into().ok()?);
        let rate = u32::from_le_bytes(body[4..8].try_into().ok()?);
        let bits = u16::from_le_bytes(body[14..16].try_into().ok()?);
        // WAVE_FORMAT_EXTENSIBLE: the real format tag is the first two
        // bytes of the SubFormat GUID.
        if tag == 0xFFFE && body.len() >= 26 {
          tag = u16::from_le_bytes(body[24..26].try_into().ok()?);
        }
        format = Some((tag, channels, rate, bits));
      }
      b"data" => data = Some(body),
      _ => {}
    }
    // Chunks are word-aligned: odd sizes are padded with one byte.
    pos = pos + 8 + size + (size & 1);
  }

  let (tag, channels, rate, bits) = format?;
  let data = data?;
  if channels == 0 || rate == 0 {
    return None;
  }
  let ch = channels as usize;
  let bytes_per_sample = (bits as usize).div_ceil(8);
  if bytes_per_sample == 0 {
    return None;
  }
  let frames = data.len() / (bytes_per_sample * ch);
  if frames == 0 {
    return None;
  }

  let read_sample = |idx: usize| -> Option<f64> {
    let start = idx * bytes_per_sample;
    let s = &data[start..start + bytes_per_sample];
    match (tag, bits) {
      (1, 8) => Some((s[0] as f64 - 128.0) / 128.0),
      (1, 16) => Some(i16::from_le_bytes(s.try_into().ok()?) as f64 / 32768.0),
      (1, 24) => {
        let v = i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8;
        Some(v as f64 / 8_388_608.0)
      }
      (1, 32) => {
        Some(i32::from_le_bytes(s.try_into().ok()?) as f64 / 2_147_483_648.0)
      }
      (3, 32) => Some(f32::from_le_bytes(s.try_into().ok()?) as f64),
      (3, 64) => Some(f64::from_le_bytes(s.try_into().ok()?)),
      _ => None,
    }
  };

  let mut out = vec![Vec::with_capacity(frames); ch];
  for f in 0..frames {
    for (c, channel) in out.iter_mut().enumerate() {
      channel.push(read_sample(f * ch + c)?);
    }
  }
  Some(AudioData {
    channels: out,
    rate: rate as f64,
  })
}

/// Duration[obj] / Duration[obj, unit] — the duration of an Audio, Sound,
/// or TimeSeries object as a Quantity of Seconds (converted with
/// UnitConvert when a unit is given). Anything that is not a duration
/// object emits Duration::durinv, like wolframscript; Video/DateInterval
/// (valid objects Woxi cannot measure yet) stay silently unevaluated.
pub fn duration_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unev = || Ok(unevaluated("Duration", args));
  if args.is_empty() || args.len() > 2 {
    return unev();
  }
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let seconds =
    |value: Expr| call("Quantity", vec![value, str_expr("Seconds")]);
  let durinv = |e: &Expr| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Duration::durinv: Expecting an audio, sound, video, time series or date interval object instead of ",
      e,
      ".",
    ));
  };

  // A unit that is no unit name is reported first.
  if let Some(unit) = args.get(1)
    && !matches!(unit, Expr::String(_) | Expr::List(_))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Duration::unkunit: Unable to interpret unit specification ",
      unit,
      ".",
    ));
    return unev();
  }
  let Expr::FunctionCall { name, args: oargs } = &args[0] else {
    durinv(&args[0]);
    return unev();
  };
  let base: Option<Expr> = match name.as_str() {
    // TimeSeries[{{t1, v1}, ...}] — tmax - tmin, exactly. Other
    // constructor forms have date-inference semantics Woxi does not
    // model and stay unevaluated.
    "TimeSeries" => {
      let terms: Option<Vec<&Expr>> = match oargs.first() {
        Some(Expr::List(items))
          if oargs.len() == 1
            && !items.is_empty()
            && items
              .iter()
              .all(|p| matches!(p, Expr::List(c) if c.len() == 2)) =>
        {
          Some(
            items
              .iter()
              .map(|p| {
                let Expr::List(c) = p else { unreachable!() };
                &c[0]
              })
              .collect(),
          )
        }
        _ => None,
      };
      terms.and_then(|terms| {
        let keyed: Option<Vec<(f64, &Expr)>> = terms
          .iter()
          .map(|t| {
            crate::functions::math_ast::try_eval_to_f64(t).map(|f| (f, *t))
          })
          .collect();
        let keyed = keyed?;
        let (mut lo, mut hi) = (keyed[0], keyed[0]);
        for k in &keyed {
          if k.0 < lo.0 {
            lo = *k;
          }
          if k.0 > hi.0 {
            hi = *k;
          }
        }
        let span = ev(&plus(vec![hi.1.clone(), neg(lo.1.clone())])).ok()?;
        Some(seconds(span))
      })
    }
    // Audio — sample count / sample rate, as machine precision.
    "Audio" => parse_audio(&args[0]).and_then(|audio| {
      let len = audio.channels.first().map(std::vec::Vec::len)?;
      Some(seconds(Expr::Real(len as f64 / audio.rate)))
    }),
    // Sound — SoundNote durations play sequentially and sum (default
    // note duration 1), as machine precision. Interval-form notes have
    // absolute-placement semantics and stay unevaluated; Play-based
    // sounds measure their synthesized samples.
    "Sound" => {
      fn note_durations(e: &Expr, total: &mut f64) -> Option<()> {
        match e {
          Expr::List(items) => {
            for item in items {
              note_durations(item, total)?;
            }
            Some(())
          }
          Expr::FunctionCall { name, args } if name == "SoundNote" => {
            match args.get(1) {
              None => {
                *total += 1.0;
                Some(())
              }
              Some(d) => {
                let v = crate::functions::math_ast::try_eval_to_f64(d)?;
                *total += v;
                Some(())
              }
            }
          }
          _ => None,
        }
      }
      let mut total = 0.0f64;
      let all_notes =
        oargs.len() == 1 && note_durations(&oargs[0], &mut total).is_some();
      if all_notes {
        Some(seconds(Expr::Real(total)))
      } else {
        crate::functions::sound::sound_to_channels(&args[0]).map(
          |(channels, rate)| {
            let frames = crate::functions::sound::frame_count(&channels);
            seconds(Expr::Real(frames as f64 / rate as f64))
          },
        )
      }
    }
    // Valid duration objects Woxi cannot measure yet: no message.
    "Video" | "DateInterval" | "Play" => None,
    _ => {
      durinv(&args[0]);
      return unev();
    }
  };
  let Some(quantity) = base else {
    return unev();
  };
  if args.len() == 2 {
    return ev(&call("UnitConvert", vec![quantity, args[1].clone()]));
  }
  ev(&quantity)
}

// ---------------------------------------------------------------------------
// The audio accessors
// ---------------------------------------------------------------------------

/// The audio an accessor was handed, or the `::audio` complaint for anything
/// that is not one.
fn audio_argument(name: &str, args: &[Expr]) -> Option<AudioData> {
  let audio = args.first().and_then(parse_audio);
  if audio.is_none() {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::audio: Expecting an audio object instead of "),
      args
        .first()
        .unwrap_or(&Expr::Identifier("Null".to_string())),
      ".",
    ));
  }
  audio
}

/// `Quantity[magnitude, unit]` with a whole magnitude written as an integer.
fn audio_quantity(magnitude: f64, unit: &str) -> Expr {
  let value = if magnitude.fract() == 0.0 && magnitude.abs() < i128::MAX as f64
  {
    Expr::Integer(magnitude as i128)
  } else {
    Expr::Real(magnitude)
  };
  call("Quantity", vec![value, str_expr(unit)])
}

/// `AudioQ[expr]` — whether `expr` is an audio object. A `Sound` is not one,
/// however readily it turns into samples.
pub fn audio_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("AudioQ", args));
  }
  let is_audio = matches!(&args[0], Expr::FunctionCall { name, .. }
    if name == "Audio")
    && parse_audio(&args[0]).is_some();
  Ok(bool_expr(is_audio))
}

/// `AudioChannels[audio]` — how many channels it carries.
pub fn audio_channels_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("AudioChannels", args));
  }
  match audio_argument("AudioChannels", args) {
    Some(audio) => Ok(Expr::Integer(audio.channels.len() as i128)),
    None => Ok(unevaluated("AudioChannels", args)),
  }
}

/// `AudioLength[audio]` — how many samples each channel holds.
pub fn audio_length_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("AudioLength", args));
  }
  match audio_argument("AudioLength", args) {
    Some(audio) => {
      Ok(audio_quantity(audio.channels[0].len() as f64, "Samples"))
    }
    None => Ok(unevaluated("AudioLength", args)),
  }
}

/// `AudioSampleRate[audio]` — the rate its samples were taken at.
pub fn audio_sample_rate_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("AudioSampleRate", args));
  }
  match audio_argument("AudioSampleRate", args) {
    Some(audio) => Ok(audio_quantity(audio.rate, "Hertz")),
    None => Ok(unevaluated("AudioSampleRate", args)),
  }
}

/// `AudioType[audio]` — the type its samples are held as: the type given
/// as `Audio[data, type, …]`, else `Real32`.
pub fn audio_type_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("AudioType", args));
  }
  match audio_argument("AudioType", args) {
    // `Audio[data, "SignedInteger16", …]` keeps the sample type it was given.
    Some(_) => Ok(str_expr(match &args[0] {
      Expr::FunctionCall { args: a, .. } => match a.get(1) {
        Some(Expr::String(t))
          if matches!(
            t.as_str(),
            "SignedInteger8"
              | "SignedInteger16"
              | "SignedInteger32"
              | "Real32"
              | "Real64"
          ) =>
        {
          t.as_str()
        }
        _ => "Real32",
      },
      _ => "Real32",
    })),
    None => Ok(unevaluated("AudioType", args)),
  }
}

/// `AudioData[audio]` / `AudioData[audio, type]` — the samples, one list per
/// channel even when there is only one. An integer type scales the samples
/// onto its range and clips at the ends.
pub fn audio_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated("AudioData", args));
  if args.is_empty() || args.len() > 2 {
    return echo();
  }
  // The sample type asked for, as the number of bits an integer one holds.
  let bits = match args.get(1) {
    None => None,
    Some(Expr::Identifier(s)) if s == "Automatic" => None,
    Some(Expr::String(s)) => match s.as_str() {
      "Real32" | "Real64" => None,
      "SignedInteger8" => Some(8u32),
      "SignedInteger16" => Some(16),
      "SignedInteger32" => Some(32),
      other => {
        crate::emit_message(&format!(
          "AudioData::audiodtype: The specified data type {other} should be \
           \"SignedInteger8\", \"SignedInteger16\", \"SignedInteger32\", \
           \"Real32\", \"Real64\" or Automatic."
        ));
        return echo();
      }
    },
    Some(other) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "AudioData::audiodtype: The specified data type ",
        other,
        " should be \
         \"SignedInteger8\", \"SignedInteger16\", \"SignedInteger32\", \
         \"Real32\", \"Real64\" or Automatic.",
      ));
      return echo();
    }
  };
  let Some(audio) = audio_argument("AudioData", args) else {
    return echo();
  };
  let sample = |v: f64| match bits {
    None => Expr::Real(v),
    Some(n) => {
      let scale = 2f64.powi(n as i32 - 1);
      let raw = (v * scale).round();
      Expr::Integer(raw.clamp(-scale, scale - 1.0) as i128)
    }
  };
  Ok(Expr::List(
    audio
      .channels
      .iter()
      .map(|ch| Expr::List(ch.iter().map(|v| sample(*v)).collect()))
      .collect(),
  ))
}
