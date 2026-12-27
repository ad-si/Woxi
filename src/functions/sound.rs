//! Audio synthesis for `Play[f, {t, tmin, tmax}, opts…]` and playable
//! rendering of `Audio[…]` objects.
//!
//! `Play` builds a `Sound` object whose amplitude is the function `f` of the
//! time variable `t` (in seconds), sampled at its `SampleRate` (8000 Hz by
//! default). The CLI cannot emit audio, so it renders the object textually as
//! `-Sound-`. In visual hosts (the Woxi Playground and Woxi Studio) the
//! waveform is sampled, encoded as a WAV file, and embedded in an
//! `<audio controls>` element so the sound can actually be played. Inside a
//! layout (`Grid`, `Column`, `Row`) a sound is drawn as the sound box a
//! notebook shows for it — see [`sound_svg`].
//!
//! `Audio[File["path"]]` / `Audio["path.flac"]` / `Audio[{samples…}]` objects
//! are likewise turned into a playable [`crate::AudioOutput`] so visual hosts
//! render a graphical audio player (the CLI keeps the symbolic form).

use base64::Engine;

#[allow(unused_imports)]
use super::*;
use crate::AudioOutput;
use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::plot::evaluate_at_point;

/// Sample rate used for synthesized `Play` audio (Hz). Matches the default
/// `SampleRate` wolframscript uses for `Play` (8000 samples per second).
const SAMPLE_RATE: u32 = 8000;

/// Sampled audio: one amplitude list per channel (all of equal length; a
/// single list for mono, left then right for stereo).
pub type Channels = Vec<Vec<f64>>;

/// Collect every playable segment reachable inside a `Sound` expression into
/// concrete per-channel amplitude samples plus a sample rate, recursing
/// through nested lists (so `Sound[{Play[…], Play[…]}]` yields both segments
/// in order). Recognizes `Play[f, {t, tmin, tmax}, opts…]` (synthesized,
/// honoring `SampleRate -> r`; `Play[{f1, f2, …}, …]` gives one channel per
/// function) and `SampledSoundList[{samples…}, rate]` (produced by
/// `ListPlay`).
fn collect_segments(expr: &Expr, out: &mut Vec<(Channels, u32)>) {
  match expr {
    Expr::FunctionCall { name, .. } if name == "Play" => {
      if let Some(seg) = sample_play(expr) {
        out.push(seg);
      }
    }
    Expr::FunctionCall { name, args } if name == "SampledSoundList" => {
      if let Some((samples, rate)) = sample_sampled_sound_list(args) {
        out.push((vec![samples], rate));
      }
    }
    Expr::FunctionCall { name, args } if name == "SampledSoundFunction" => {
      if let Some((samples, rate)) = sample_sampled_sound_function(args) {
        out.push((vec![samples], rate));
      }
    }
    Expr::FunctionCall { args, .. } => {
      for a in args {
        collect_segments(a, out);
      }
    }
    Expr::List(items) => {
      for a in items {
        collect_segments(a, out);
      }
    }
    _ => {}
  }
}

/// One `SoundNote` voice: when it starts, how long it lasts and the
/// frequencies (Hz) it sounds together — several for a chord.
struct Note {
  start: f64,
  duration: f64,
  freqs: Vec<f64>,
  timbre: Timbre,
}

/// How a voice's loudness evolves after its attack.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Decay {
  /// Fades exponentially at this rate per note length (struck strings).
  Relative(f64),
  /// Fades exponentially at this rate per second, whatever the note length
  /// (plucked strings, bells).
  Absolute(f64),
  /// Holds its level until the note ends (bowed, blown or organ tones).
  Sustain,
}

/// The tone color of a `SoundNote` instrument: the relative strengths of
/// its harmonic partials, how fast it starts and fades, and how much
/// vibrato it carries.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Timbre {
  /// Amplitude of partial `k + 1` (the fundamental first).
  harmonics: &'static [f64],
  /// Attack time in seconds.
  attack: f64,
  decay: Decay,
  /// Vibrato depth as a fraction of the pitch (at 5.5 Hz).
  vibrato: f64,
}

const PIANO: Timbre = Timbre {
  harmonics: &[1.0, 0.3, 0.1],
  attack: 0.005,
  decay: Decay::Relative(2.5),
  vibrato: 0.0,
};
const MALLET: Timbre = Timbre {
  harmonics: &[1.0, 0.0, 0.0, 0.35, 0.0, 0.0, 0.0, 0.1],
  attack: 0.002,
  decay: Decay::Absolute(5.0),
  vibrato: 0.0,
};
const PLUCKED: Timbre = Timbre {
  harmonics: &[1.0, 0.6, 0.35, 0.2, 0.1, 0.05],
  attack: 0.002,
  decay: Decay::Absolute(3.0),
  vibrato: 0.0,
};
const ORGAN: Timbre = Timbre {
  harmonics: &[1.0, 0.6, 0.3, 0.4, 0.0, 0.2, 0.0, 0.15],
  attack: 0.01,
  decay: Decay::Sustain,
  vibrato: 0.0,
};
const BOWED: Timbre = Timbre {
  harmonics: &[1.0, 0.5, 0.33, 0.25, 0.2, 0.17, 0.14, 0.12],
  attack: 0.08,
  decay: Decay::Sustain,
  vibrato: 0.004,
};
const BRASS: Timbre = Timbre {
  harmonics: &[1.0, 0.85, 0.65, 0.5, 0.35, 0.22, 0.14, 0.08],
  attack: 0.04,
  decay: Decay::Sustain,
  vibrato: 0.002,
};
const CLARINET: Timbre = Timbre {
  harmonics: &[1.0, 0.0, 0.55, 0.0, 0.3, 0.0, 0.15],
  attack: 0.03,
  decay: Decay::Sustain,
  vibrato: 0.0,
};
const REED: Timbre = Timbre {
  harmonics: &[1.0, 0.9, 0.7, 0.5, 0.4, 0.25, 0.15],
  attack: 0.03,
  decay: Decay::Sustain,
  vibrato: 0.003,
};
const BREATH: Timbre = Timbre {
  harmonics: &[1.0, 0.12, 0.05],
  attack: 0.06,
  decay: Decay::Sustain,
  vibrato: 0.004,
};
const SYNTH: Timbre = Timbre {
  harmonics: &[1.0, 0.5, 0.33, 0.25, 0.2, 0.17],
  attack: 0.01,
  decay: Decay::Sustain,
  vibrato: 0.0,
};

/// The timbre of a `SoundNote` instrument name (`"Piano"`, `"Violin"`,
/// `"RockOrgan"`, `"GuitarNylon"`, …), classified by instrument family.
/// Unrecognized names and the default instrument sound like a piano.
fn instrument_timbre(instrument: Option<&Expr>) -> Timbre {
  let Some(Expr::String(name)) = instrument else {
    return PIANO;
  };
  let name = name.to_ascii_lowercase();
  let has = |keys: &[&str]| keys.iter().any(|k| name.contains(k));
  if has(&[
    "musicbox",
    "celesta",
    "glockenspiel",
    "vibraphone",
    "marimba",
    "xylophone",
    "bell",
    "kalimba",
    "steeldrum",
    "dulcimer",
    "timpani",
  ]) {
    MALLET
  } else if has(&["organ", "accordion", "harmonica", "bandoneon"]) {
    ORGAN
  } else if has(&["clarinet"]) {
    CLARINET
  } else if has(&[
    "oboe",
    "englishhorn",
    "bassoon",
    "sax",
    "bagpipe",
    "shanai",
    "shenai",
  ]) {
    REED
  } else if has(&[
    "flute",
    "piccolo",
    "recorder",
    "whistle",
    "ocarina",
    "shakuhachi",
    "bottle",
    "choir",
    "voice",
  ]) {
    BREATH
  } else if has(&["pizzicato"]) {
    PLUCKED
  } else if has(&["violin", "viola", "cello", "contrabass", "fiddle", "string"])
  {
    BOWED
  } else if has(&["trumpet", "trombone", "tuba", "horn", "brass"]) {
    BRASS
  } else if has(&[
    "guitar", "harp", "banjo", "sitar", "koto", "shamisen", "bass", "clavi",
    "lute", "mandolin",
  ]) {
    PLUCKED
  } else if has(&["synth", "lead", "pad"]) {
    SYNTH
  } else {
    PIANO
  }
}

/// Frequency (Hz) of a `SoundNote` pitch: a number of semitones above middle
/// C, or a note name such as `"C4"`, `"F#3"`, `"Bb"` (octave 4 when omitted).
/// `None` for a rest (`"Rest"` / `None`) or an unreadable pitch.
fn pitch_frequency(pitch: &Expr) -> Option<f64> {
  const MIDDLE_C_HZ: f64 = 261.625_565_300_598_6;
  let semitones = match pitch {
    Expr::String(name) => {
      let mut chars = name.chars();
      let base = match chars.next()?.to_ascii_uppercase() {
        'C' => 0,
        'D' => 2,
        'E' => 4,
        'F' => 5,
        'G' => 7,
        'A' => 9,
        'B' => 11,
        _ => return None,
      };
      let mut shift = 0;
      let mut octave = 4;
      let rest: String = chars.collect();
      let mut digits = String::new();
      for c in rest.chars() {
        match c {
          '#' | '♯' => shift += 1,
          'b' | '♭' => shift -= 1,
          c if c.is_ascii_digit() || c == '-' => digits.push(c),
          _ => return None,
        }
      }
      if !digits.is_empty() {
        octave = digits.parse().ok()?;
      }
      base + shift + (octave - 4) * 12
    }
    other => {
      return try_eval_to_f64(other).map(|p| MIDDLE_C_HZ * (p / 12.0).exp2());
    }
  };
  Some(MIDDLE_C_HZ * (semitones as f64 / 12.0).exp2())
}

/// Collect the `SoundNote[pitch, duration, …]` voices inside a `Sound`
/// expression. Notes (also those in nested lists) play one after another from
/// `cursor`; a note whose duration is an explicit `{start, end}` span is
/// placed at that time instead and so sounds together with the others.
fn collect_notes(expr: &Expr, cursor: &mut f64, out: &mut Vec<Note>) {
  match expr {
    Expr::FunctionCall { name, args } if name == "SoundNote" => {
      let (start, duration) = match args.get(1) {
        None => (*cursor, 1.0),
        Some(Expr::List(span)) if span.len() == 2 => {
          match (try_eval_to_f64(&span[0]), try_eval_to_f64(&span[1])) {
            (Some(a), Some(b)) => (a, b - a),
            _ => return,
          }
        }
        Some(d) => match try_eval_to_f64(d) {
          Some(d) => (*cursor, d),
          None => return,
        },
      };
      if duration.is_nan() || duration <= 0.0 {
        return;
      }
      let freqs: Vec<f64> = match args.first() {
        Some(Expr::List(pitches)) => {
          pitches.iter().filter_map(pitch_frequency).collect()
        }
        Some(p) => pitch_frequency(p).into_iter().collect(),
        None => vec![pitch_frequency(&Expr::Integer(0)).unwrap_or(261.6)],
      };
      if matches!(args.get(1), Some(Expr::List(_))) {
        *cursor = cursor.max(start + duration);
      } else {
        *cursor += duration;
      }
      out.push(Note {
        start,
        duration,
        freqs,
        timbre: instrument_timbre(args.get(2)),
      });
    }
    Expr::FunctionCall { args, .. } => {
      for a in args {
        collect_notes(a, cursor, out);
      }
    }
    Expr::List(items) => {
      for a in items {
        collect_notes(a, cursor, out);
      }
    }
    _ => {}
  }
}

/// Mix the voices into one sample buffer: per pitch, the harmonic partials
/// of the note's instrument timbre under its attack/decay envelope. Partials
/// above the Nyquist frequency are dropped so they do not alias.
fn synthesize_notes(notes: &[Note]) -> Option<(Vec<f64>, u32)> {
  const VIBRATO_HZ: f64 = 5.5;
  let end = notes
    .iter()
    .map(|n| n.start + n.duration)
    .fold(0.0_f64, f64::max);
  let rate = SAMPLE_RATE as f64;
  let nyquist = rate / 2.0;
  let total = (end * rate).round() as usize;
  if notes.is_empty() || total == 0 {
    return None;
  }
  let mut samples = vec![0.0; total];
  for note in notes {
    let timbre = &note.timbre;
    let first = (note.start.max(0.0) * rate).round() as usize;
    let count = (note.duration * rate).round() as usize;
    // Keep every timbre's peak level that of the piano's partials, so
    // switching instruments changes the tone color, not the loudness.
    let partial_sum: f64 = timbre.harmonics.iter().sum();
    let amp = 0.5 / (note.freqs.len().max(1) as f64).sqrt()
      * (PIANO.harmonics.iter().sum::<f64>() / partial_sum);
    for i in 0..count {
      let Some(slot) = samples.get_mut(first + i) else {
        break;
      };
      let t = i as f64 / rate;
      let fade = match timbre.decay {
        Decay::Relative(r) => (-r * t / note.duration).exp(),
        Decay::Absolute(r) => (-r * t).exp(),
        Decay::Sustain => 1.0,
      };
      let envelope = (t / timbre.attack).min(1.0)
        * fade
        * ((note.duration - t) / 0.01).clamp(0.0, 1.0);
      for f in &note.freqs {
        // The phase of a tone whose frequency swings by `vibrato` around f.
        let w = std::f64::consts::TAU * f * t
          + timbre.vibrato * f / VIBRATO_HZ
            * (1.0 - (std::f64::consts::TAU * VIBRATO_HZ * t).cos());
        let mut tone = 0.0;
        for (k, a) in timbre.harmonics.iter().enumerate() {
          let n = (k + 1) as f64;
          if *a != 0.0 && n * f < nyquist {
            tone += a * (n * w).sin();
          }
        }
        *slot += amp * envelope * tone;
      }
    }
  }
  for s in &mut samples {
    *s = s.clamp(-1.0, 1.0);
  }
  Some((samples, SAMPLE_RATE))
}

/// Extract amplitude samples and a sample rate from a
/// `SampledSoundList[{s1, s2, …}, rate]` primitive. The samples are the final
/// amplitudes (already normalized by `ListPlay`); they are only clipped to
/// [-1, 1] before quantizing. The rate defaults to 8000 Hz when absent or
/// non-positive. Returns `None` for an empty or non-numeric sample list.
fn sample_sampled_sound_list(args: &[Expr]) -> Option<(Vec<f64>, u32)> {
  let Expr::List(items) = args.first()? else {
    return None;
  };
  if items.is_empty() {
    return None;
  }
  let mut samples = Vec::with_capacity(items.len());
  for it in items {
    samples.push(try_eval_to_f64(it)?.clamp(-1.0, 1.0));
  }
  let rate = args
    .get(1)
    .and_then(try_eval_to_f64)
    .filter(|r| *r > 0.0)
    .map_or(SAMPLE_RATE, |r| r.round() as u32);
  Some((samples, rate))
}

/// `SampledSoundFunction[f, n, rate]` primitive: the samples are `f[1]`
/// through `f[n]`, clipped to [-1, 1], played at `rate` Hz. `None` when `n`
/// is not a positive integer or `f[i]` is not numeric.
fn sample_sampled_sound_function(args: &[Expr]) -> Option<(Vec<f64>, u32)> {
  let [func, count, rate] = args else {
    return None;
  };
  let count = try_eval_to_f64(count)?;
  if count < 1.0 || count.fract() != 0.0 {
    return None;
  }
  let rate = try_eval_to_f64(rate).filter(|r| *r > 0.0)?.round() as u32;
  let mut samples = Vec::with_capacity(count as usize);
  for i in 1..=count as i128 {
    let value =
      crate::evaluator::apply_function_to_arg(func, &Expr::Integer(i)).ok()?;
    samples.push(try_eval_to_f64(&value)?.clamp(-1.0, 1.0));
  }
  Some((samples, rate))
}

/// Sample a single `Play[f, {t, tmin, tmax}, opts…]` segment into amplitude
/// values in [-1, 1] (an amplitude peaking above 1 is scaled down to fit),
/// together with the rate it was sampled at.
/// `Play[{f1, f2, …}, …]` samples one channel per function (left first, as
/// in Wolfram, so `Play[{f, g}, …]` is a stereo sound).
/// A `SampleRate -> r` option overrides the 8000 Hz default. Returns `None`
/// when the iterator is malformed or the amplitude cannot be evaluated to a
/// number anywhere on the interval.
fn sample_play(play: &Expr) -> Option<(Channels, u32)> {
  let Expr::FunctionCall { name, args } = play else {
    return None;
  };
  if name != "Play" || args.len() < 2 {
    return None;
  }
  let Expr::List(iter) = &args[1] else {
    return None;
  };
  if iter.len() != 3 {
    return None;
  }
  let Expr::Identifier(var) = &iter[0] else {
    return None;
  };
  let tmin = try_eval_to_f64(&iter[1])?;
  let tmax = try_eval_to_f64(&iter[2])?;
  // Negated on purpose: a NaN bound is not a usable range either.
  #[allow(clippy::neg_cmp_op_on_partial_ord)]
  if !(tmax > tmin) {
    return None;
  }
  let rate = option_sample_rate(&args[2..], SAMPLE_RATE as f64).round() as u32;
  if rate == 0 {
    return None;
  }

  let count = ((tmax - tmin) * rate as f64).round() as usize;
  if count == 0 {
    return None;
  }
  let bodies = match &args[0] {
    Expr::List(items) if !items.is_empty() => items.iter().collect(),
    body => vec![body],
  };
  let mut channels = Vec::with_capacity(bodies.len());
  let mut any_finite = false;
  for body in bodies {
    let (samples, finite) = sample_channel(body, var, tmin, rate, count);
    any_finite |= finite;
    channels.push(samples);
  }
  // An explicit `PlayRange -> {amin, amax}` (or `All`) maps that amplitude
  // range linearly onto [-1, 1], clipping what lies outside it, so several
  // sounds sharing one range keep their relative loudness.
  if let Some((min, max)) = explicit_play_range(&args[2..], &channels) {
    let (min, max) = if min == max {
      (min - 1.0, max + 1.0)
    } else {
      (min, max)
    };
    for s in channels.iter_mut().flatten() {
      *s = (2.0 * (*s - min) / (max - min) - 1.0).clamp(-1.0, 1.0);
    }
    return any_finite.then_some((channels, rate));
  }
  // Otherwise an amplitude that leaves [-1, 1] anywhere scales the whole
  // sound down so its peak just fits, keeping its shape (a sum of sines of
  // total amplitude 3 sounds and draws as that sum, not as a clipped
  // square-ish wave). A sound already within range is played as is.
  let peak = channels
    .iter()
    .flatten()
    .map(|s| s.abs())
    .fold(0.0_f64, f64::max);
  let scale = if peak > 1.0 { 1.0 / peak } else { 1.0 };
  for s in channels.iter_mut().flatten() {
    *s = (*s * scale).clamp(-1.0, 1.0);
  }
  any_finite.then_some((channels, rate))
}

/// Sample one channel's amplitude `body` (a function of `var`) at `count`
/// points spaced `1/rate` apart after `tmin`, and whether any sample was a
/// finite number.
fn sample_channel(
  body: &Expr,
  var: &str,
  tmin: f64,
  rate: u32,
  count: usize,
) -> (Vec<f64>, bool) {
  let mut samples = Vec::with_capacity(count);
  let mut any_finite = false;
  for i in 0..count {
    // wolframscript samples at tmin + (i+1)/rate — the first sample is one
    // step past tmin and the last lands exactly on tmax (verified against
    // its WAV export byte stream).
    let t = tmin + (i + 1) as f64 / rate as f64;
    // Outside the defined range or where the amplitude is non-numeric, emit
    // silence rather than failing the whole segment.
    let amp = evaluate_at_point(body, var, t).unwrap_or(0.0);
    if amp.is_finite() {
      any_finite = true;
      samples.push(amp);
    } else {
      // An infinite amplitude plays at full level.
      samples.push(if amp.is_nan() { 0.0 } else { amp.signum() });
    }
  }
  (samples, any_finite)
}

/// Sample every `Play` segment inside a `Sound` (or bare `Play`) expression
/// into amplitude values clipped to [-1, 1], concatenated in order. Returns
/// the per-channel samples together with the sample rate in Hz, or `None`
/// when the expression contains no samplable `Play` segment. When the
/// segments have different channel counts, the narrower ones are spread
/// over all channels (a mono segment in a stereo sound plays on both sides).
pub fn sound_to_channels(sound_expr: &Expr) -> Option<(Channels, u32)> {
  let SoundParts {
    mut segments,
    notes,
    leading_silence,
  } = sound_parts(sound_expr);
  if let Some((samples, rate)) = synthesize_notes(&notes) {
    segments.push((vec![samples], rate));
  }
  if segments.is_empty() {
    return None;
  }
  // Play the whole sound at the first segment's sample rate, resampling any
  // segment recorded at another rate so it keeps its duration and pitch.
  let rate = segments[0].1;
  let width = segments.iter().map(|(s, _)| s.len()).max().unwrap_or(1);
  let mut channels =
    vec![
      vec![0.0; (leading_silence * f64::from(rate)).round() as usize];
      width
    ];
  for (seg, seg_rate) in &segments {
    let resampled: Channels = seg
      .iter()
      .map(|c| resample_linear(c, *seg_rate, rate))
      .collect();
    append_channels(&mut channels, &resampled);
  }
  (frame_count(&channels) > 0).then_some((channels, rate))
}

/// The primitives of a `Sound` expression, placed in time.
struct SoundParts {
  /// The sampled segments (`Play`, `SampledSoundList`), in playing order.
  segments: Vec<(Channels, u32)>,
  /// The `SoundNote` voices, which play after the sampled segments.
  notes: Vec<Note>,
  /// Silence before the sound starts (the `tmin` of a `{tmin, tmax}` span).
  leading_silence: f64,
}

/// Split a `Sound` (or bare primitive) expression into its sampled segments
/// and its note voices, with a `Sound[…, dur]` / `Sound[…, {tmin, tmax}]`
/// time span applied to both.
fn sound_parts(sound_expr: &Expr) -> SoundParts {
  // `Sound[primitives, dur]` / `Sound[primitives, {tmin, tmax}]` rescales
  // the time of its primitives so that together they fill that span.
  let (primitives, span) = match sound_expr {
    Expr::FunctionCall { name, args } if name == "Sound" && args.len() == 2 => {
      (&args[0], sound_time_span(&args[1]))
    }
    _ => (sound_expr, None),
  };
  let mut segments = Vec::new();
  collect_segments(primitives, &mut segments);
  let mut notes = Vec::new();
  let mut cursor = 0.0;
  collect_notes(primitives, &mut cursor, &mut notes);
  let mut leading_silence = 0.0;
  if let Some((tmin, tmax)) = span {
    // The natural length: sampled segments play one after another, then
    // the notes (see below).
    let segments_len: f64 = segments
      .iter()
      .map(|(s, r)| frame_count(s) as f64 / f64::from(*r))
      .sum();
    let notes_len = notes
      .iter()
      .map(|n| n.start + n.duration)
      .fold(0.0_f64, f64::max);
    let natural = segments_len + notes_len;
    if natural > 0.0 {
      let factor = (tmax - tmin) / natural;
      // Sampled data is played faster or slower; notes keep their pitch
      // and only have their onsets and lengths scaled.
      for (seg, _) in &mut segments {
        for channel in seg {
          *channel = stretch_samples(channel, factor);
        }
      }
      for note in &mut notes {
        note.start *= factor;
        note.duration *= factor;
      }
      leading_silence = tmin;
    }
  }
  SoundParts {
    segments,
    notes,
    leading_silence,
  }
}

/// The number of sample frames (time steps) in `channels`.
pub(crate) fn frame_count(channels: &[Vec<f64>]) -> usize {
  channels.first().map_or(0, Vec::len)
}

/// Append `tail` after `channels`, widening whichever has fewer channels by
/// repeating its channels in turn (a mono part plays on every side).
pub(crate) fn append_channels(channels: &mut Channels, tail: &[Vec<f64>]) {
  if tail.is_empty() {
    return;
  }
  if channels.is_empty() {
    channels.push(Vec::new());
  }
  let original = channels.len();
  for i in original..tail.len() {
    let copy = channels[i % original].clone();
    channels.push(copy);
  }
  for (i, channel) in channels.iter_mut().enumerate() {
    channel.extend_from_slice(&tail[i % tail.len()]);
  }
}

/// The `{tmin, tmax}` span of a `Sound` time specification: a positive
/// duration `dur` (meaning `{0, dur}`) or an explicit increasing
/// `{tmin, tmax}` pair with `tmin >= 0`. `None` for anything else.
fn sound_time_span(spec: &Expr) -> Option<(f64, f64)> {
  let (tmin, tmax) = match spec {
    Expr::List(items) if items.len() == 2 => {
      (try_eval_to_f64(&items[0])?, try_eval_to_f64(&items[1])?)
    }
    Expr::List(_) => return None,
    other => (0.0, try_eval_to_f64(other)?),
  };
  (tmin.is_finite() && tmax.is_finite() && tmin >= 0.0 && tmax > tmin)
    .then_some((tmin, tmax))
}

/// Stretch `samples` in time by `factor` (> 1 lengthens) by linear
/// interpolation, keeping the sample rate (so the pitch shifts with it).
fn stretch_samples(samples: &[f64], factor: f64) -> Vec<f64> {
  if samples.is_empty() || (factor - 1.0).abs() < 1e-12 {
    return samples.to_vec();
  }
  let len = ((samples.len() as f64) * factor).round().max(1.0) as usize;
  (0..len)
    .map(|i| {
      let pos = i as f64 / factor;
      let idx = pos.floor() as usize;
      let frac = pos - idx as f64;
      let a = samples[idx.min(samples.len() - 1)];
      let b = samples[(idx + 1).min(samples.len() - 1)];
      a + (b - a) * frac
    })
    .collect()
}

/// Resample `samples` recorded at `from` Hz to `to` Hz by linear
/// interpolation, keeping their duration.
pub(crate) fn resample_linear(samples: &[f64], from: u32, to: u32) -> Vec<f64> {
  if from == to || from == 0 || to == 0 || samples.is_empty() {
    return samples.to_vec();
  }
  let len =
    ((samples.len() as f64) * f64::from(to) / f64::from(from)).round() as usize;
  let step = f64::from(from) / f64::from(to);
  (0..len)
    .map(|i| {
      let pos = i as f64 * step;
      let idx = pos.floor() as usize;
      let frac = pos - idx as f64;
      let a = samples[idx.min(samples.len() - 1)];
      let b = samples[(idx + 1).min(samples.len() - 1)];
      a + (b - a) * frac
    })
    .collect()
}

/// Width of the sound box drawn for a `Sound` object (px), as a notebook
/// shows it.
const SOUND_BOX_WIDTH: f64 = 250.0;
/// Height of that box (px): the spectrogram, the waveform and the toolbar.
const SOUND_BOX_HEIGHT: f64 = 114.0;
/// Inset of the spectrogram and waveform panels from the box edge (px).
const SOUND_PANEL_INSET: f64 = 3.5;
/// Height of each of the two panels (px).
const SOUND_PANEL_HEIGHT: f64 = 41.5;
/// Gap between the spectrogram and the waveform panel (px).
const SOUND_PANEL_GAP: f64 = 3.5;
/// The blue a notebook draws the waveform, the spectrogram peaks and the
/// transport buttons of a sound box in.
const SOUND_BLUE: (u8, u8, u8) = (70, 138, 203);
/// The box and toolbar background.
const SOUND_BOX_BACKGROUND: &str = "rgb(244,244,244)";
/// The gray of the duration / sample-rate text and its separator.
const SOUND_TOOLBAR_TEXT: &str = "rgb(130,130,130)";
/// Frequency range of the spectrogram's logarithmic vertical axis (Hz).
const SPECTROGRAM_MIN_HZ: f64 = 20.0;
const SPECTROGRAM_MAX_HZ: f64 = 10_000.0;
/// Dynamic range of the spectrogram colors: a component this many dB below
/// the loudest one is drawn as the white background.
const SPECTROGRAM_DB_RANGE: f64 = 40.0;
/// Raster resolution of the spectrogram image (pixels).
const SPECTROGRAM_COLUMNS: usize = 242;
const SPECTROGRAM_ROWS: usize = 84;

/// Width of the panel drawn for a sound made only of `SoundNote`s (px).
const NOTE_BOX_WIDTH: f64 = 236.0;
/// Height of that panel (px).
const NOTE_BOX_HEIGHT: f64 = 106.0;
/// Color of the note bars in its piano roll.
const NOTE_BAR_COLOR: &str = "rgb(178,34,34)";
/// Color of its play and stop glyphs.
const NOTE_BUTTON_COLOR: &str = "#3b7fc4";

/// The panel a notebook shows for a `Sound` whose primitives are all
/// `SoundNote`s: a piano roll of the notes (time across, pitch upwards),
/// the sound's track strip below it, and a footer with the play and stop
/// buttons and the sound's length. `None` when the sound holds sampled
/// segments (`Play`, `SampledSoundList`, drawn as a waveform instead) or no
/// note at all.
fn note_sound_svg(expr: &Expr) -> Option<String> {
  let SoundParts {
    segments,
    notes,
    leading_silence,
  } = sound_parts(expr);
  if !segments.is_empty() || notes.is_empty() {
    return None;
  }
  const MIDDLE_C_HZ: f64 = 261.625_565_300_598_6;
  let end = notes
    .iter()
    .map(|n| n.start + n.duration)
    .fold(0.0_f64, f64::max);
  let total = leading_silence + end;
  // The pitches as semitones above middle C (rests sound none).
  let semitones = |n: &Note| -> Vec<f64> {
    n.freqs
      .iter()
      .map(|f| 12.0 * (f / MIDDLE_C_HZ).log2())
      .collect()
  };
  let (lo, hi) = notes
    .iter()
    .flat_map(semitones)
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), m| {
      (lo.min(m), hi.max(m))
    });

  let theme = crate::functions::graphics::theme();
  let (w, h) = (NOTE_BOX_WIDTH, NOTE_BOX_HEIGHT);
  let inner_w = w - 12.0;
  let (roll_y, roll_h) = (6.0, 36.0);
  let (strip_y, strip_h) = (roll_y + roll_h + 4.0, 30.0);
  let footer_mid = (strip_y + strip_h + h) / 2.0;
  let roll_fill = if theme.text_primary == "black" {
    "#fff"
  } else {
    "none"
  };

  let mut svg = String::with_capacity(4096);
  svg.push_str(&format!(
    "<svg width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" xmlns=\"http://www.w3.org/2000/svg\">\n"
  ));
  svg.push_str(&format!(
    "<rect x=\"0.5\" y=\"0.5\" width=\"{:.1}\" height=\"{:.1}\" rx=\"4\" fill=\"{}\" stroke=\"{}\"/>\n",
    w - 1.0,
    h - 1.0,
    theme.table_header_bg,
    theme.framed_border,
  ));
  // The piano roll.
  svg.push_str(&format!(
    "<rect x=\"6.5\" y=\"{:.1}\" width=\"{:.1}\" height=\"{roll_h:.1}\" fill=\"{roll_fill}\" stroke=\"{}\"/>\n",
    roll_y + 0.5,
    inner_w - 1.0,
    theme.framed_border,
  ));
  if lo.is_finite() && total > 0.0 {
    let (x_left, x_right) = (9.0, w - 9.0);
    let (y_top, y_bottom) = (roll_y + 5.0, roll_y + roll_h - 5.0);
    // At least an octave tall, so a few close notes do not fill the roll.
    let span = (hi - lo).max(12.0);
    let base = f64::midpoint(lo, hi) - span / 2.0;
    let px =
      |t: f64| x_left + (leading_silence + t) / total * (x_right - x_left);
    let py = |m: f64| y_bottom - (m - base) / span * (y_bottom - y_top);
    let bar_h = 2.0;
    for note in &notes {
      let x0 = px(note.start);
      let bar_w = (px(note.start + note.duration) - x0 - 0.5).max(1.0);
      for m in semitones(note) {
        svg.push_str(&format!(
          "<rect x=\"{x0:.2}\" y=\"{:.2}\" width=\"{bar_w:.2}\" height=\"{bar_h}\" fill=\"{NOTE_BAR_COLOR}\"/>\n",
          py(m) - bar_h / 2.0,
        ));
      }
    }
  }
  // The track strip.
  svg.push_str(&format!(
    "<rect x=\"6\" y=\"{strip_y:.1}\" width=\"{inner_w:.1}\" height=\"{strip_h:.1}\" fill=\"{}\"/>\n",
    theme.table_border_strong,
  ));
  // Play and stop buttons.
  let play_x = 14.0;
  svg.push_str(&format!(
    "<polygon points=\"{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}\" fill=\"{NOTE_BUTTON_COLOR}\"/>\n",
    play_x - 3.0,
    footer_mid - 6.0,
    play_x - 3.0,
    footer_mid + 6.0,
    play_x + 4.0,
    footer_mid,
  ));
  // In a live widget (Woxi Studio) pressing the play button plays the sound.
  svg.push_str(&crate::functions::graphics::button_hit_rect(
    &format!("EmitSound[{}]", crate::syntax::expr_to_source_form(expr)),
    play_x - 8.0,
    footer_mid - 9.0,
    16.0,
    18.0,
  ));
  svg.push_str(&format!(
    "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"8\" height=\"8\" fill=\"{NOTE_BUTTON_COLOR}\"/>\n",
    play_x + 10.0,
    footer_mid - 4.0,
  ));
  svg.push_str(&format!(
    "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"10\" fill=\"{}\">{} s</text>\n",
    w - 8.0,
    footer_mid + 3.5,
    theme.text_muted,
    format_seconds(total),
  ));
  svg.push_str("</svg>");
  Some(svg)
}

/// Render a `Sound` / `Play` object as the sound box a notebook shows for
/// it: a framed panel holding the spectrogram of the sound (time across,
/// frequency up on a logarithmic 20 Hz – 10 kHz axis), its waveform below,
/// and a toolbar with play and stop buttons and the duration and sample
/// rate. Layout functions (`Grid`, `Column`, `Row`) draw a sound cell with
/// this instead of printing the `Play[…]` source text, which is what a
/// notebook front end shows in that position.
///
/// The play button carries a [`crate::functions::graphics::BUTTON_HIT_ID_PREFIX`]
/// hit region whose action is `EmitSound[sound]`, so a live widget plays it.
///
/// Returns `None` for expressions that hold no samplable sound.
pub fn sound_svg(expr: &Expr) -> Option<String> {
  if let Some(svg) = note_sound_svg(expr) {
    return Some(svg);
  }
  let (channels, rate) = sound_to_channels(expr)?;
  let frames = frame_count(&channels);
  if frames == 0 || rate == 0 {
    return None;
  }
  let theme = crate::functions::graphics::theme();
  let (w, h) = (SOUND_BOX_WIDTH, SOUND_BOX_HEIGHT);
  let panel_x = SOUND_PANEL_INSET;
  let panel_w = w - 2.0 * SOUND_PANEL_INSET;
  let spectrogram_y = SOUND_PANEL_INSET;
  let waveform_y = spectrogram_y + SOUND_PANEL_HEIGHT + SOUND_PANEL_GAP;
  let toolbar_mid = waveform_y + SOUND_PANEL_HEIGHT + 12.0;
  let (r, g, b) = SOUND_BLUE;
  let blue = format!("rgb({r},{g},{b})");

  let mut svg = String::with_capacity(4096);
  svg.push_str(&format!(
    "<svg width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" xmlns=\"http://www.w3.org/2000/svg\">\n"
  ));
  svg.push_str(&format!(
    "<rect x=\"0.5\" y=\"0.5\" width=\"{:.1}\" height=\"{:.1}\" fill=\"{SOUND_BOX_BACKGROUND}\" stroke=\"{}\"/>\n",
    w - 1.0,
    h - 1.0,
    theme.framed_border,
  ));
  // The two white panels.
  for y in [spectrogram_y, waveform_y] {
    svg.push_str(&format!(
      "<rect x=\"{panel_x}\" y=\"{y}\" width=\"{panel_w}\" height=\"{SOUND_PANEL_HEIGHT}\" fill=\"white\" stroke=\"{}\"/>\n",
      theme.framed_border,
    ));
  }

  // Mono mixdown for the spectrogram and the waveform.
  let mono: Vec<f64> = (0..frames)
    .map(|i| channels.iter().map(|c| c[i]).sum::<f64>() / channels.len() as f64)
    .collect();

  // Spectrogram, as a raster stretched over the panel interior.
  let png = spectrogram_png_base64(&mono, rate);
  svg.push_str(&format!(
    "<image x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" preserveAspectRatio=\"none\" href=\"data:image/png;base64,{png}\"/>\n",
    panel_x + 0.5,
    spectrogram_y + 0.5,
    panel_w - 1.0,
    SOUND_PANEL_HEIGHT - 1.0,
  ));

  // Waveform: the min/max envelope of each column, filled.
  let wave_left = panel_x + 3.0;
  let wave_right = panel_x + panel_w - 3.0;
  let mid_y = waveform_y + SOUND_PANEL_HEIGHT / 2.0;
  let half_height = 0.8 * (SOUND_PANEL_HEIGHT / 2.0);
  let columns = ((wave_right - wave_left) * 2.0) as usize;
  let columns = columns.min(frames).max(1);
  let col_width = (wave_right - wave_left) / columns as f64;
  let mut upper = Vec::with_capacity(columns);
  let mut lower = Vec::with_capacity(columns);
  for c in 0..columns {
    let start = c * frames / columns;
    let end = ((c + 1) * frames / columns).max(start + 1).min(frames);
    let bucket = &mono[start..end];
    let lo = bucket.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = bucket.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (lo, hi) = if lo.is_finite() && hi.is_finite() {
      (lo.clamp(-1.0, 1.0), hi.clamp(-1.0, 1.0))
    } else {
      (0.0, 0.0)
    };
    let x = wave_left + (c as f64 + 0.5) * col_width;
    // A silent stretch still keeps a hairline so the waveform reads as
    // continuous rather than gapped.
    let top = (mid_y - hi * half_height).min(mid_y - 0.25);
    let bottom = (mid_y - lo * half_height).max(mid_y + 0.25);
    upper.push((x, top));
    lower.push((x, bottom));
  }
  let mut path = String::with_capacity(columns * 24);
  for (i, (x, y)) in upper.iter().chain(lower.iter().rev()).enumerate() {
    path.push(if i == 0 { 'M' } else { 'L' });
    path.push_str(&format!("{x:.2},{y:.2}"));
  }
  svg.push_str(&format!("<path d=\"{path}Z\" fill=\"{blue}\"/>\n"));

  // Toolbar: play (a right-pointing triangle) and stop (a square) buttons.
  svg.push_str(&format!(
    "<polygon points=\"{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}\" fill=\"{blue}\"/>\n",
    8.5,
    toolbar_mid - 6.25,
    8.5,
    toolbar_mid + 6.25,
    15.0,
    toolbar_mid,
  ));
  svg.push_str(&format!(
    "<rect x=\"24.5\" y=\"{:.1}\" width=\"8\" height=\"8\" fill=\"{blue}\"/>\n",
    toolbar_mid - 4.0,
  ));
  // In a live widget (Woxi Studio) pressing the play button plays the sound.
  svg.push_str(&crate::functions::graphics::button_hit_rect(
    &format!("EmitSound[{}]", crate::syntax::expr_to_source_form(expr)),
    3.5,
    toolbar_mid - 9.0,
    16.0,
    18.0,
  ));
  // Duration and sample rate, right-aligned and split by a separator.
  let font_size = 10.0;
  let baseline = toolbar_mid + 3.5;
  let rate_text = format!("{rate} Hz");
  let duration_text =
    format!("{} s", format_seconds(frames as f64 / f64::from(rate)));
  let text_right = w - 5.5;
  let separator_x = text_right
    - crate::functions::plot_padding::text_width(&rate_text, font_size)
    - 5.0;
  svg.push_str(&format!(
    "<text x=\"{text_right:.1}\" y=\"{baseline:.1}\" font-family=\"sans-serif\" font-size=\"{font_size}\" fill=\"{SOUND_TOOLBAR_TEXT}\" text-anchor=\"end\">{rate_text}</text>\n"
  ));
  svg.push_str(&format!(
    "<line x1=\"{separator_x:.1}\" y1=\"{:.1}\" x2=\"{separator_x:.1}\" y2=\"{:.1}\" stroke=\"{SOUND_TOOLBAR_TEXT}\" stroke-width=\"1\"/>\n",
    toolbar_mid - 6.5,
    toolbar_mid + 6.5,
  ));
  svg.push_str(&format!(
    "<text x=\"{:.1}\" y=\"{baseline:.1}\" font-family=\"sans-serif\" font-size=\"{font_size}\" fill=\"{SOUND_TOOLBAR_TEXT}\" text-anchor=\"end\">{duration_text}</text>\n",
    separator_x - 5.0,
  ));
  svg.push_str("</svg>");
  Some(svg)
}

/// A duration in seconds as a sound box's toolbar shows it: a whole
/// number without a decimal point, otherwise at most two decimals with
/// trailing zeros dropped.
fn format_seconds(seconds: f64) -> String {
  let rounded = (seconds * 100.0).round() / 100.0;
  if rounded.fract() == 0.0 {
    format!("{}", rounded as i64)
  } else {
    let s = format!("{rounded:.2}");
    s.trim_end_matches('0').to_string()
  }
}

/// The spectrogram image of a sound box: [`spectrogram_magnitudes`] colored
/// from white (silence, or more than [`SPECTROGRAM_DB_RANGE`] below the
/// loudest component) to the sound-box blue, as a base64 PNG.
fn spectrogram_png_base64(samples: &[f64], rate: u32) -> String {
  let levels = spectrogram_magnitudes(samples, rate);
  let (r, g, b) = SOUND_BLUE;
  let blend =
    |c: u8, t: f64| (255.0 - (255.0 - f64::from(c)) * t).round() as u8;
  let mut img =
    image::RgbImage::new(SPECTROGRAM_COLUMNS as u32, SPECTROGRAM_ROWS as u32);
  for (row, line) in levels.iter().enumerate() {
    for (col, &t) in line.iter().enumerate() {
      img.put_pixel(
        col as u32,
        row as u32,
        image::Rgb([blend(r, t), blend(g, t), blend(b, t)]),
      );
    }
  }
  let mut buf = Vec::new();
  image::DynamicImage::ImageRgb8(img)
    .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
    .expect("PNG encoding failed");
  base64::engine::general_purpose::STANDARD.encode(&buf)
}

/// The short-time spectrum of `samples` (at `rate` Hz) on the sound box's
/// grid: [`SPECTROGRAM_ROWS`] rows from the highest frequency at the top
/// down to [`SPECTROGRAM_MIN_HZ`] on a logarithmic axis, by
/// [`SPECTROGRAM_COLUMNS`] columns spread evenly over the duration. Each
/// entry is the level of the loudest frequency within that row's band in
/// [0, 1]: 1 for the loudest component of the whole sound, falling linearly
/// in dB to 0 at [`SPECTROGRAM_DB_RANGE`] below it. Frequencies above the
/// Nyquist frequency are 0.
pub(crate) fn spectrogram_magnitudes(
  samples: &[f64],
  rate: u32,
) -> Vec<Vec<f64>> {
  use crate::functions::math_ast::numerical::fft_pow2_in_place;
  let rate = f64::from(rate.max(1));
  // About 1/32 of a second per window: tones show as soft bands a few
  // rows high, as in a notebook's sound box.
  let window = ((rate / 32.0) as usize).next_power_of_two().clamp(64, 4096);
  let hann: Vec<f64> = (0..window)
    .map(|i| {
      0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / window as f64).cos()
    })
    .collect();
  // The FFT bin range each row covers.
  let ratio = SPECTROGRAM_MAX_HZ / SPECTROGRAM_MIN_HZ;
  let bin_of = |f: f64| f * window as f64 / rate;
  let nyquist_bin = window / 2;
  let row_bins: Vec<Option<(usize, usize)>> = (0..SPECTROGRAM_ROWS)
    .map(|row| {
      let from_bottom = (SPECTROGRAM_ROWS - 1 - row) as f64;
      let lo =
        SPECTROGRAM_MIN_HZ * ratio.powf(from_bottom / SPECTROGRAM_ROWS as f64);
      let hi = SPECTROGRAM_MIN_HZ
        * ratio.powf((from_bottom + 1.0) / SPECTROGRAM_ROWS as f64);
      let first = bin_of(lo).round() as usize;
      let last = (bin_of(hi).round() as usize).max(first);
      (first <= nyquist_bin).then(|| (first, last.min(nyquist_bin)))
    })
    .collect();

  let mut power = vec![vec![0.0_f64; SPECTROGRAM_COLUMNS]; SPECTROGRAM_ROWS];
  let mut frame = vec![(0.0, 0.0); window];
  for col in 0..SPECTROGRAM_COLUMNS {
    // Each window is centered on its column's moment in the sound.
    let center = ((col as f64 + 0.5) / SPECTROGRAM_COLUMNS as f64
      * samples.len() as f64) as isize;
    // Windows stay inside the sound where it is long enough, so its abrupt
    // start and end do not smear broadband noise over the edge columns.
    let start = if samples.len() >= window {
      (center - (window / 2) as isize)
        .clamp(0, (samples.len() - window) as isize)
    } else {
      center - (window / 2) as isize
    };
    for (i, slot) in frame.iter_mut().enumerate() {
      let idx = start + i as isize;
      let x = if idx >= 0 && (idx as usize) < samples.len() {
        samples[idx as usize]
      } else {
        0.0
      };
      *slot = (x * hann[i], 0.0);
    }
    fft_pow2_in_place(&mut frame, -1.0);
    for (row, bins) in row_bins.iter().enumerate() {
      if let Some((first, last)) = *bins {
        power[row][col] = frame[first..=last]
          .iter()
          .map(|(re, im)| re * re + im * im)
          .fold(0.0, f64::max);
      }
    }
  }

  let peak = power.iter().flatten().copied().fold(0.0, f64::max);
  if peak <= 0.0 {
    return power;
  }
  for line in &mut power {
    for p in line.iter_mut() {
      *p = if *p > 0.0 {
        (1.0 + 10.0 * (*p / peak).log10() / SPECTROGRAM_DB_RANGE).max(0.0)
      } else {
        0.0
      };
    }
  }
  power
}

/// Encode interleaved 16-bit PCM samples as a little-endian WAV byte stream.
fn encode_wav(samples: &[i16], channels: u16, sample_rate: u32) -> Vec<u8> {
  let num_samples = samples.len() as u32;
  let bits_per_sample: u16 = 16;
  let byte_rate = sample_rate * channels as u32 * (bits_per_sample / 8) as u32;
  let block_align = channels * (bits_per_sample / 8);
  let data_len = num_samples * (bits_per_sample / 8) as u32;
  let riff_len = 36 + data_len;

  let mut buf = Vec::with_capacity(44 + data_len as usize);
  buf.extend_from_slice(b"RIFF");
  buf.extend_from_slice(&riff_len.to_le_bytes());
  buf.extend_from_slice(b"WAVE");
  // fmt chunk
  buf.extend_from_slice(b"fmt ");
  buf.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
  buf.extend_from_slice(&1u16.to_le_bytes()); // audio format = PCM
  buf.extend_from_slice(&channels.to_le_bytes());
  buf.extend_from_slice(&sample_rate.to_le_bytes());
  buf.extend_from_slice(&byte_rate.to_le_bytes());
  buf.extend_from_slice(&block_align.to_le_bytes());
  buf.extend_from_slice(&bits_per_sample.to_le_bytes());
  // data chunk
  buf.extend_from_slice(b"data");
  buf.extend_from_slice(&data_len.to_le_bytes());
  for s in samples {
    buf.extend_from_slice(&s.to_le_bytes());
  }
  buf
}

/// Quantize a [-1, 1] amplitude to 16-bit PCM the way wolframscript does:
/// positive amplitudes scale by 32767, negative by 32768 (the asymmetric
/// int16 range), rounding half up. Verified byte-for-byte against
/// wolframscript's WAV export.
fn quantize_i16(v: f64) -> i16 {
  let scale = if v >= 0.0 { 32767.0 } else { 32768.0 };
  (v * scale + 0.5).floor() as i16
}

/// Quantize [-1, 1] amplitude samples to 16-bit PCM and encode them as a
/// mono WAV byte stream.
pub(crate) fn samples_to_mono_wav(samples: &[f64], rate: u32) -> Vec<u8> {
  let pcm: Vec<i16> = samples.iter().map(|s| quantize_i16(*s)).collect();
  encode_wav(&pcm, 1, rate)
}

/// Quantize per-channel [-1, 1] amplitude samples to 16-bit PCM and encode
/// them as an interleaved WAV byte stream with one channel per list.
pub(crate) fn channels_to_wav(channels: &[Vec<f64>], rate: u32) -> Vec<u8> {
  let frames = frame_count(channels);
  let mut pcm = Vec::with_capacity(frames * channels.len());
  for i in 0..frames {
    for channel in channels {
      pcm.push(quantize_i16(channel[i]));
    }
  }
  encode_wav(&pcm, channels.len().max(1) as u16, rate)
}

/// The alert tone `Beep[]` sounds: a short 880 Hz sine burst (with a brief
/// fade in and out so it does not click), as a base64-encoded WAV.
pub fn beep_wav_base64() -> String {
  const RATE: u32 = 8000;
  const SECONDS: f64 = 0.15;
  const FADE: f64 = 0.01;
  let n = (f64::from(RATE) * SECONDS) as usize;
  let samples: Vec<f64> = (0..n)
    .map(|i| {
      let t = i as f64 / f64::from(RATE);
      let envelope = (t / FADE).min((SECONDS - t) / FADE).clamp(0.0, 1.0);
      0.5 * envelope * (2.0 * std::f64::consts::PI * 880.0 * t).sin()
    })
    .collect();
  let wav = samples_to_mono_wav(&samples, RATE);
  base64::engine::general_purpose::STANDARD.encode(&wav)
}

/// Render a `Sound` expression (containing one or more `Play` segments) into a
/// base64-encoded WAV byte stream. Returns `None` when the sound contains no
/// samplable `Play` segment.
pub fn sound_to_wav_base64(sound_expr: &Expr) -> Option<String> {
  // Concatenate the segments in order (matching how Sound plays a list of
  // sounds sequentially).
  let (channels, rate) = sound_to_channels(sound_expr)?;
  let wav = channels_to_wav(&channels, rate);
  Some(base64::engine::general_purpose::STANDARD.encode(&wav))
}

/// Render a playable expression into WAV bytes for `Export[…, "WAV"]`:
/// `Sound`/`Play` synthesis is sampled and encoded (16-bit PCM, one channel
/// per `Play` function, at the sound's `SampleRate`, 8000 Hz by default,
/// matching wolframscript);
/// `Audio` objects whose bytes are
/// already WAV (built from sample data, or backed by a .wav file) pass
/// them through. Returns `None` for expressions that cannot be turned
/// into WAV without an audio transcoder (e.g. a flac-backed `Audio`).
pub fn expr_to_wav_bytes(expr: &Expr) -> Option<Vec<u8>> {
  if let Some((channels, rate)) = sound_to_channels(expr) {
    return Some(channels_to_wav(&channels, rate));
  }
  let direct = audio_to_output(expr)
    .filter(|a| a.mime == "audio/wav" && !a.base64.is_empty())
    .and_then(|a| {
      base64::engine::general_purpose::STANDARD
        .decode(a.base64)
        .ok()
    });
  if direct.is_some() {
    return direct;
  }
  // Sample data stored as a `NumericArray` or as integers.
  let audio = crate::functions::audio_ast::parse_audio(expr)?;
  audio.channels.first()?;
  Some(channels_to_wav(&audio.channels, audio.rate.round() as u32))
}

/// Default sample rate wolframscript assumes for `Audio[{samples…}]` built
/// from raw sample data (Hz).
pub(crate) const AUDIO_SAMPLE_RATE: f64 = 44100.0;

/// Find a positive `SampleRate -> r` option in an option list, falling back to
/// `default` when absent or non-positive. Both the `Expr::Rule` form and the
/// `Rule[SampleRate, r]` function-call form are recognized.
fn option_sample_rate(opts: &[Expr], default: f64) -> f64 {
  for opt in opts {
    let Some((key, value)) = rule_parts(opt) else {
      continue;
    };
    if !matches!(key, Expr::Identifier(n) if n == "SampleRate") {
      continue;
    }
    let val =
      crate::evaluator::evaluate_expr_to_expr(value).unwrap_or(value.clone());
    if let Some(r) = try_eval_to_f64(&val)
      && r > 0.0
    {
      return r;
    }
  }
  default
}

/// Split an option into its key and value, accepting both the `key -> value`
/// operator form and the `Rule[key, value]` function-call form.
fn rule_parts(opt: &Expr) -> Option<(&Expr, &Expr)> {
  match opt {
    Expr::Rule {
      pattern,
      replacement,
    } => Some((pattern.as_ref(), replacement.as_ref())),
    Expr::FunctionCall { name, args } if name == "Rule" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    _ => None,
  }
}

/// Extract the sample rate from an `Audio[data, opts…]` argument list
/// (`SampleRate -> r`), falling back to the 44100 Hz default.
pub(crate) fn audio_sample_rate(args: &[Expr]) -> f64 {
  option_sample_rate(args.get(1..).unwrap_or(&[]), AUDIO_SAMPLE_RATE)
}

/// Sample rate `wolframscript` uses for `ListPlay` sampled sounds (Hz).
const LIST_PLAY_SAMPLE_RATE: f64 = 8000.0;

/// Default sample rate of `Audio`Waveform` when no `SampleRate` is given (Hz).
const WAVEFORM_SAMPLE_RATE: f64 = 44100.0;

/// Upper bound on the samples `Audio`Waveform` will synthesize.
const WAVEFORM_MAX_SAMPLES: f64 = 4_000_000.0;

/// Evaluate `Audio`Waveform[shape, f, t, opts…]`: a periodic waveform of
/// frequency `f` (Hz) and duration `t` (s) as an `Audio[{samples…},
/// SampleRate -> r]` object. `shape` is `Audio`Sinusoid`, `Audio`Triangle`,
/// `Audio`Square` or `Audio`Sawtooth`; `Overtones -> n` builds the non-sine
/// shapes from the Fourier series truncated at `n` further harmonics (the
/// ideal shape when absent). Returns `None` for any other argument shape so
/// the call stays unevaluated.
pub fn audio_waveform(args: &[Expr]) -> Option<Expr> {
  if args.len() < 3 {
    return None;
  }
  let Expr::Identifier(shape) = &args[0] else {
    return None;
  };
  let shape = shape.strip_prefix("Audio`")?;
  if !matches!(shape, "Sinusoid" | "Triangle" | "Square" | "Sawtooth") {
    return None;
  }
  let freq = try_eval_to_f64(&args[1]).filter(|f| *f > 0.0)?;
  let duration = try_eval_to_f64(&args[2]).filter(|t| *t > 0.0)?;
  let rate = option_sample_rate(&args[3..], WAVEFORM_SAMPLE_RATE);
  let overtones = args[3..].iter().find_map(|opt| {
    let (key, value) = rule_parts(opt)?;
    matches!(key, Expr::Identifier(n) if n == "Overtones")
      .then(|| try_eval_to_f64(value))
      .flatten()
      .filter(|n| *n >= 0.0)
      .map(|n| n as usize)
  });
  let count = (duration * rate).round();
  if !(1.0..=WAVEFORM_MAX_SAMPLES).contains(&count) {
    return None;
  }

  let tau = std::f64::consts::TAU;
  let sample = |t: f64| -> f64 {
    let phase = (t * freq).fract();
    match (shape, overtones) {
      ("Sinusoid", _) => (tau * phase).sin(),
      ("Square", None) => {
        if phase < 0.5 {
          1.0
        } else {
          -1.0
        }
      }
      ("Triangle", None) => 1.0 - 4.0 * (phase - 0.5).abs(),
      ("Sawtooth", None) => 2.0 * phase - 1.0,
      (_, Some(n)) => {
        let pi = std::f64::consts::PI;
        (1..=n + 1)
          .map(|k| {
            let kf = k as f64;
            let w = (tau * kf * phase).sin();
            match shape {
              "Square" if k % 2 == 1 => 4.0 / (pi * kf) * w,
              "Triangle" if k % 2 == 1 => {
                let sign = if (k / 2) % 2 == 0 { 1.0 } else { -1.0 };
                8.0 / (pi * pi * kf * kf) * sign * w
              }
              "Sawtooth" => {
                let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
                2.0 / (pi * kf) * sign * w
              }
              _ => 0.0,
            }
          })
          .sum()
      }
      _ => 0.0,
    }
  };
  let samples: Vec<Expr> = (0..count as usize)
    .map(|i| Expr::Real(sample(i as f64 / rate)))
    .collect();
  Some(call(
    "Audio",
    vec![
      Expr::List(samples.into()),
      Expr::Rule {
        pattern: Box::new(Expr::Identifier("SampleRate".to_string())),
        replacement: Box::new(Expr::Real(rate)),
      },
    ],
  ))
}

/// The amplitude range `ListPlay` scales onto [-1, 1], from its `PlayRange`
/// option: `All` is the whole extent of the data, `{amin, amax}` an explicit
/// range, and `Automatic` (the default) the extent with outliers left out —
/// the same procedure a plot's automatic `PlotRange` uses — so that a single
/// spike does not flatten the rest of the signal into silence.
fn play_range(opts: &[Expr], data: &[f64]) -> Option<(f64, f64)> {
  let setting = opts.iter().find_map(|opt| {
    let (key, value) = rule_parts(opt)?;
    matches!(key, Expr::Identifier(n) if n == "PlayRange").then(|| {
      crate::evaluator::evaluate_expr_to_expr(value).unwrap_or(value.clone())
    })
  });
  match &setting {
    Some(Expr::List(bounds)) if bounds.len() == 2 => {
      Some((try_eval_to_f64(&bounds[0])?, try_eval_to_f64(&bounds[1])?))
    }
    Some(Expr::Identifier(all)) if all == "All" => {
      crate::functions::plot::list_value_extent(data.iter().copied(), true)
    }
    _ => crate::functions::plot::list_value_extent(data.iter().copied(), false),
  }
}

/// The amplitude range of a `Play` given explicitly by its `PlayRange`
/// option — `{amin, amax}`, or `All` for the whole extent of the sampled
/// channels — or `None` for the automatic default.
fn explicit_play_range(
  opts: &[Expr],
  channels: &[Vec<f64>],
) -> Option<(f64, f64)> {
  let explicit = opts.iter().any(|opt| {
    rule_parts(opt).is_some_and(|(key, value)| {
      matches!(key, Expr::Identifier(n) if n == "PlayRange")
        && !matches!(value, Expr::Identifier(a) if a == "Automatic")
    })
  });
  if !explicit {
    return None;
  }
  let data: Vec<f64> = channels.iter().flatten().copied().collect();
  play_range(opts, &data)
}

/// Build the `Sound[SampledSoundList[{samples…}, rate]]` object that
/// `ListPlay[data, opts…]` produces. `data` is a list of amplitude levels;
/// wolframscript normalizes them linearly so the bottom of the play range
/// (see [`play_range`]) maps to -1 and its top to +1 — capped at 0.99999 to
/// stay inside the asymmetric 16-bit positive range — clipping amplitudes
/// outside it, then samples at `SampleRate` (default 8000 Hz). An empty
/// play range `{c, c}` is widened to `{c - 1, c + 1}` with a
/// `ListPlay::silent` warning, so a constant (or single-element) signal
/// yields all-zero samples. Building
/// this object makes `ListPlay` render as `-Sound-`, report `Head -> Sound`,
/// and play the normalized waveform in the visual hosts. Returns `None` when
/// the first argument is not a non-empty numeric list (so `ListPlay` stays
/// unevaluated).
pub fn list_play(args: &[Expr]) -> Option<Expr> {
  let Expr::List(items) = args.first()? else {
    return None;
  };
  if items.is_empty() {
    return None;
  }
  let mut data = Vec::with_capacity(items.len());
  for it in items {
    data.push(try_eval_to_f64(it)?);
  }
  let normalized: Vec<Expr> = match play_range(&args[1..], &data) {
    Some((mut min, mut max)) => {
      // An empty range `{c, c}` — explicit, or the extent of a constant
      // signal — is widened to `{c - 1, c + 1}`, and wolframscript warns
      // that the sound is silent. A reversed range inverts the signal.
      if min == max {
        crate::emit_message("ListPlay::silent: Sound in channel 1 is silent.");
        min -= 1.0;
        max += 1.0;
      }
      data
        .iter()
        .map(|&x| {
          Expr::Real((2.0 * (x - min) / (max - min) - 1.0).clamp(-1.0, 0.99999))
        })
        .collect()
    }
    None => vec![Expr::Real(0.0); data.len()],
  };
  let rate =
    option_sample_rate(&args[1..], LIST_PLAY_SAMPLE_RATE).round() as i128;
  Some(call(
    "Sound",
    vec![call(
      "SampledSoundList",
      vec![Expr::List(normalized.into()), Expr::Integer(rate)],
    )],
  ))
}

/// File extensions recognized as audio sources for `Audio["path.ext"]`
/// (a bare string argument only counts as a file path when it looks like an
/// audio file; `Audio[File[…]]` always does).
const AUDIO_EXTENSIONS: &[&str] = &[
  "flac", "wav", "wave", "mp3", "ogg", "oga", "opus", "m4a", "mp4", "aac",
  "aif", "aiff",
];

/// MIME type for an audio file path, derived from its extension.
fn audio_mime_for_path(path: &str) -> &'static str {
  let ext = std::path::Path::new(path)
    .extension()
    .map_or_default(|e| e.to_string_lossy().to_lowercase());
  match ext.as_str() {
    "flac" => "audio/flac",
    "wav" | "wave" => "audio/wav",
    "mp3" => "audio/mpeg",
    "ogg" | "oga" | "opus" => "audio/ogg",
    "m4a" | "mp4" => "audio/mp4",
    "aac" => "audio/aac",
    "aif" | "aiff" => "audio/aiff",
    _ => "application/octet-stream",
  }
}

/// Extract the source path from a file-backed `Audio` first argument:
/// `File["path"]`, or a bare string with a recognized audio file extension.
pub(crate) fn audio_file_source(arg: &Expr) -> Option<String> {
  match arg {
    Expr::FunctionCall { name, args } if name == "File" && args.len() == 1 => {
      match &args[0] {
        Expr::String(s) => Some(s.clone()),
        _ => None,
      }
    }
    Expr::String(s) => {
      let ext = std::path::Path::new(s.as_str())
        .extension()
        .map_or_default(|e| e.to_string_lossy().to_lowercase());
      AUDIO_EXTENSIONS.contains(&ext.as_str()).then(|| s.clone())
    }
    _ => None,
  }
}

/// Extract per-channel amplitude samples from `Audio`'s data argument:
/// `{s1, s2, …}` (mono) or `{{ch1…}, {ch2…}, …}` (one list per channel).
/// All channels must be non-empty, equally long, and numeric; samples are
/// clipped to [-1, 1] like wolframscript does before quantizing.
fn audio_sample_channels(data: &Expr) -> Option<Vec<Vec<f64>>> {
  // The stored form keeps the samples in a `NumericArray[{{…}}, type]`.
  if let Expr::FunctionCall { name, args } = data
    && name == "NumericArray"
    && !args.is_empty()
  {
    return audio_sample_channels(&args[0]);
  }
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
      ch.push(try_eval_to_f64(sample)?.clamp(-1.0, 1.0));
    }
    channels.push(ch);
  }
  let len = channels[0].len();
  if len == 0 || channels.iter().any(|c| c.len() != len) {
    return None;
  }
  Some(channels)
}

/// Turn an `Audio[…]` expression into a playable [`AudioOutput`] for visual
/// hosts (the Woxi Playground and Woxi Studio), which render it as a
/// graphical audio player.
///
/// - `Audio[File["path"]]` / `Audio["path.flac"]`: the file bytes are read
///   and base64-encoded with a MIME type derived from the extension. When the
///   file cannot be read (missing, or no filesystem in the browser
///   playground), the base64 payload is left empty — the player chrome is
///   still rendered, it just cannot play.
/// - `Audio[{samples…}, opts]`: the samples are quantized to 16-bit PCM and
///   encoded as a WAV (honoring `SampleRate -> r`, default 44100 Hz).
///
/// Returns `None` when the expression is not an `Audio` object with a
/// file source or numeric sample data.
pub fn audio_to_output(expr: &Expr) -> Option<AudioOutput> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Audio" || args.is_empty() {
    return None;
  }

  if let Some(path) = audio_file_source(&args[0]) {
    let mime = audio_mime_for_path(&path).to_string();
    let base64 =
      std::fs::read(crate::vfs::resolve(&path)).map_or_default(|bytes| {
        base64::engine::general_purpose::STANDARD.encode(&bytes)
      });
    let label = std::path::Path::new(&path)
      .file_name()
      .map_or_else(|| path.clone(), |f| f.to_string_lossy().into_owned());
    return Some(AudioOutput {
      base64,
      mime,
      label: Some(label),
      embedded: false,
    });
  }

  let channels = audio_sample_channels(&args[0])?;
  let rate = audio_sample_rate(args).round() as u32;
  let frames = channels[0].len();
  let mut pcm = Vec::with_capacity(frames * channels.len());
  for i in 0..frames {
    for ch in &channels {
      pcm.push(quantize_i16(ch[i]));
    }
  }
  let wav = encode_wav(&pcm, channels.len() as u16, rate);
  Some(AudioOutput {
    base64: base64::engine::general_purpose::STANDARD.encode(&wav),
    mime: "audio/wav".to_string(),
    label: None,
    embedded: false,
  })
}
