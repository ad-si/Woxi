//! The automatic `ImagePadding` of a 2D plot or an axed `Graphics`: the
//! room the Wolfram Language front end leaves around the plotting area for
//! the frame, the axes and their labels.
//!
//! The front end measures every decoration as a box in Arial metrics (the
//! tick labels at 10 pt, `FrameLabel`/`AxesLabel` at 10 pt, `PlotLabel` at
//! 12 pt; a box is one line height, 2288/2048 em, tall) and pads each side
//! of the plotting area by however far the boxes reach past it:
//!
//! - frame tick labels sit 3 pt outside the frame (the y labels right
//!   aligned, the x labels hanging below), centered on their ticks;
//! - axis tick labels sit 3 pt beside their axis the same way, so they
//!   only need room where the axis runs close to the plot's edge;
//! - a `FrameLabel` sits 6 pt beyond the tick labels of its edge;
//! - the x `AxesLabel` starts 8 pt past the right end of the x axis,
//!   centered on it; the y `AxesLabel` sits 6 pt above the y axis, centered
//!   on it;
//! - every side keeps at least 0.5 pt once a frame or an axis is drawn,
//!   and the right and bottom sides one more point;
//! - a `PlotLabel` adds its own band above all of that.
//!
//! The plotting area is what the padding leaves of the image width, its
//! height follows from the aspect ratio, and the image height is the sum
//! rounded up to a whole point. Tick labels near the ends of an axis reach
//! further past the edge the narrower the plot is, so the padding is solved
//! as a fixed point.

/// Tick label font size, in points.
pub(crate) const TICK_FONT: f64 = 10.0;
/// `FrameLabel` / `AxesLabel` font size, in points.
pub(crate) const LABEL_FONT: f64 = 10.0;
/// `PlotLabel` font size, in points.
pub(crate) const TITLE_FONT: f64 = 12.0;
/// Gap between a tick label and its frame edge or axis.
pub(crate) const TICK_LABEL_GAP: f64 = 3.0;
/// Gap between a `FrameLabel` and the tick labels of its edge.
pub(crate) const FRAME_LABEL_GAP: f64 = 6.0;
/// Gap between the right end of the x axis and the x `AxesLabel`.
pub(crate) const AXES_LABEL_GAP_X: f64 = 8.0;
/// Gap between the top end of the y axis and the y `AxesLabel`.
pub(crate) const AXES_LABEL_GAP_Y: f64 = 6.0;
/// Gap between the right edge of the plotting area and `PlotLabels`.
pub(crate) const PLOT_LABELS_GAP: f64 = 23.3;
/// Room `PlotLabels` keep past their text.
const PLOT_LABELS_TAIL: f64 = 10.6;
/// The padding every side keeps once a frame or an axis is drawn.
const MIN_PADDING: f64 = 0.5;
/// The extra point the right and bottom sides keep.
const FAR_SIDE_EXTRA: f64 = 1.0;

/// Arial's line height (ascent + descent), in em.
const LINE_HEIGHT_EM: f64 = 2288.0 / 2048.0;
/// Arial's ascent, in em.
const ASCENT_EM: f64 = 1854.0 / 2048.0;
/// Pitch of the lines of a multi-line label, in line heights.
const LINE_PITCH: f64 = 1.25;

/// Height of one line of text at `size` points.
pub(crate) fn line_height(size: f64) -> f64 {
  size * LINE_HEIGHT_EM
}

/// Distance from the top of a line box to its baseline at `size` points.
pub(crate) fn ascent(size: f64) -> f64 {
  size * ASCENT_EM
}

/// Distance from the baseline to the bottom of a line box.
pub(crate) fn descent(size: f64) -> f64 {
  line_height(size) - ascent(size)
}

/// The room a label needs beyond its line for a script stacked over or
/// under a base (`Overscript[⟶, k]` or `Underoverscript[⟷, k₁, k₂]`,
/// marked `data-stack="over"` / `data-stack="under"` in its markup): how
/// far the script, at 70% and raised by
/// [`STACKED_OVERSCRIPT_RAISE_EM`](crate::functions::graphics::STACKED_OVERSCRIPT_RAISE_EM)
/// or dropped by
/// [`STACKED_UNDERSCRIPT_DROP_EM`](crate::functions::graphics::STACKED_UNDERSCRIPT_DROP_EM),
/// reaches past the line's own ascent or descent, whichever is more.
pub(crate) fn stacked_script_room(markup: &str, size: f64) -> f64 {
  let over = if markup.contains("data-stack=\"over\"") {
    let raise = crate::functions::graphics::STACKED_OVERSCRIPT_RAISE_EM;
    (raise + 0.7 * ASCENT_EM - ASCENT_EM).max(0.0)
  } else {
    0.0
  };
  let under = if markup.contains("data-stack=\"under\"") {
    let drop = crate::functions::graphics::STACKED_UNDERSCRIPT_DROP_EM;
    let descent_em = LINE_HEIGHT_EM - ASCENT_EM;
    (drop + 0.7 * descent_em - descent_em).max(0.0)
  } else {
    0.0
  };
  over.max(under) * size
}

/// Height of a block of `lines` lines at `size` points.
pub(crate) fn block_height(lines: usize, size: f64) -> f64 {
  if lines == 0 {
    0.0
  } else {
    line_height(size) * (1.0 + LINE_PITCH * (lines - 1) as f64)
  }
}

/// Pitch between the baselines of a multi-line label at `size` points.
pub(crate) fn line_pitch(size: f64) -> f64 {
  line_height(size) * LINE_PITCH
}

/// Arial advance widths of the printable ASCII characters, in 1/2048 em.
const ARIAL_ASCII: [u16; 95] = [
  569, 569, 727, 1139, 1139, 1821, 1366, 391, 682, 682, 797, 1196, 569, 682,
  569, 569, 1139, 1139, 1139, 1139, 1139, 1139, 1139, 1139, 1139, 1139, 569,
  569, 1196, 1196, 1196, 1139, 2079, 1366, 1366, 1479, 1479, 1366, 1251, 1593,
  1479, 569, 1024, 1366, 1139, 1706, 1479, 1593, 1366, 1593, 1479, 1366, 1251,
  1479, 1366, 1933, 1366, 1366, 1251, 569, 569, 569, 961, 1139, 682, 1139,
  1139, 1024, 1139, 1139, 569, 1139, 1139, 455, 455, 1024, 455, 1706, 1139,
  1139, 1139, 1139, 682, 1024, 569, 1139, 1024, 1479, 1024, 1024, 1024, 684,
  532, 684, 1196,
];

/// Width of a numeric tick label's minus sign, in em (a little wider than
/// Arial's U+2212).
const TICK_MINUS_EM: f64 = 0.63027;
/// The thin space Wolfram sets between digit blocks of a long integer part
/// (`10 000`), in em.
const DIGIT_BLOCK_GAP_EM: f64 = 285.0 / 2048.0;

/// Advance widths of the printable ASCII characters in Atkinson Hyperlegible
/// Next (weight 400), the face `Export` embeds for every SVG text, in
/// 1/1000 em.
const ATKINSON_ASCII: [u16; 95] = [
  280, 286, 301, 651, 592, 919, 731, 160, 299, 299, 485, 606, 210, 362, 210,
  387, 648, 407, 548, 576, 614, 588, 598, 510, 615, 595, 210, 210, 553, 628,
  553, 480, 778, 626, 613, 645, 669, 569, 552, 694, 694, 392, 512, 631, 541,
  824, 693, 714, 592, 724, 614, 592, 558, 690, 593, 856, 623, 575, 607, 317,
  387, 344, 552, 372, 243, 525, 566, 485, 564, 538, 314, 558, 550, 252, 245,
  492, 262, 845, 550, 548, 566, 574, 349, 471, 326, 540, 461, 684, 481, 449,
  460, 344, 237, 344, 555,
];

/// Arial advance widths of the Greek capitals U+0391–U+03A9, in 1/2048 em
/// (U+03A2 is unassigned).
const ARIAL_GREEK_UPPER: [u16; 25] = [
  1366, 1366, 1128, 1368, 1366, 1251, 1479, 1593, 569, 1366, 1368, 1706, 1479,
  1331, 1593, 1479, 1366, 1139, 1266, 1251, 1366, 1634, 1366, 1711, 1531,
];

/// Arial advance widths of the Greek small letters U+03B1–U+03C9, in
/// 1/2048 em.
const ARIAL_GREEK_LOWER: [u16; 25] = [
  1184, 1178, 1024, 1140, 913, 903, 1139, 1139, 455, 1024, 1024, 1180, 1024,
  917, 1139, 1413, 1165, 987, 1264, 809, 1120, 1328, 1075, 1460, 1599,
];

/// Advance widths of the printable ASCII characters in Times (Roman), the
/// face `FontFamily -> "Times"` names (and its metric-compatible stand-ins,
/// Times New Roman and Liberation Serif), in 1/1000 em.
const TIMES_ASCII: [u16; 95] = [
  250, 333, 408, 500, 500, 833, 778, 180, 333, 333, 500, 564, 250, 333, 250,
  278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 278, 278, 564, 564,
  564, 444, 921, 722, 667, 667, 722, 611, 556, 722, 722, 333, 389, 722, 611,
  889, 722, 722, 556, 722, 667, 556, 611, 722, 722, 944, 722, 722, 611, 333,
  278, 333, 469, 500, 333, 444, 500, 444, 500, 444, 333, 500, 500, 278, 278,
  500, 278, 778, 500, 500, 500, 500, 333, 389, 278, 500, 500, 722, 500, 500,
  444, 480, 200, 480, 541,
];

/// Width of `c` in Times, in em. Outside ASCII, the Arial advance scaled to
/// the tighter set of a serif face.
pub(crate) fn times_width_em(c: char) -> f64 {
  match c {
    ' '..='~' => TIMES_ASCII[c as usize - 0x20] as f64 / 1000.0,
    '\u{E000}'..='\u{F8FF}' => private_use_width_em(c, times_width_em)
      .unwrap_or_else(|| char_width_em(c) * 0.9),
    _ => char_width_em(c) * 0.9,
  }
}

/// Advance of a double-struck capital (`ℤ`, `ℝ`, …) in the fallback faces
/// that draw it.
const DOUBLE_STRUCK_CAPITAL_EM: f64 = 0.8;

/// Whether `c` takes no room in a line of text: the joiners and invisible
/// operators of Unicode (`\[NoBreak]` is U+2060, zero-width spaces,
/// `\[InvisibleTimes]`), and Wolfram's private-use characters that are drawn
/// as nothing (`\[InvisibleSpace]`, `\[InvisibleComma]`).
pub(crate) fn is_zero_width(c: char) -> bool {
  matches!(
    c,
    '\u{200B}'..='\u{200D}' | '\u{2060}'..='\u{2064}' | '\u{FEFF}'
  ) || crate::syntax::is_glyphless_private_use(c)
}

/// How many advances of the monospace estimate (0.6 em) a character takes
/// up. A character the embedded face lacks is drawn by a fallback face, at
/// that face's own advance, so one that runs wider than a character advance
/// (a double-struck letter, an arrow, a wide ideograph) counts as wider.
/// A zero-width character counts for nothing.
pub(crate) fn display_char_units(c: char) -> f64 {
  if c.is_ascii() || atkinson_has_glyph(c) {
    1.0
  } else if is_zero_width(c) {
    0.0
  } else {
    (char_width_em(c) / 0.6).max(1.0)
  }
}

/// The characters an SVG text draws in place of one of Wolfram's private-use
/// characters (`|` for `\[LeftBracketingBar]`, nothing for
/// `\[InvisibleSpace]`), or `None` when `c` has no such stand-in.
fn private_use_stand_in(c: char) -> Option<String> {
  let mut buf = [0u8; 4];
  let s: &str = c.encode_utf8(&mut buf);
  let drawn = crate::syntax::substitute_private_use_glyphs(s);
  (drawn != s).then(|| drawn.into_owned())
}

/// Width, in the face whose advances `width_em` gives, of what is drawn for
/// the private-use character `c`: the room a run is allotted has to match
/// its glyphs, or the text following it is set too far away.
fn private_use_width_em(c: char, width_em: fn(char) -> f64) -> Option<f64> {
  private_use_stand_in(c).map(|drawn| drawn.chars().map(width_em).sum())
}

pub(crate) fn char_width_em(c: char) -> f64 {
  match c {
    ' '..='~' => ARIAL_ASCII[c as usize - 0x20] as f64 / 2048.0,
    // Greek letters run far from the generic advance: `ω` is wider than
    // `w`, `ι` as narrow as `i`.
    '\u{0391}'..='\u{03A9}' => {
      ARIAL_GREEK_UPPER[c as usize - 0x0391] as f64 / 2048.0
    }
    '\u{03B1}'..='\u{03C9}' => {
      ARIAL_GREEK_LOWER[c as usize - 0x03B1] as f64 / 2048.0
    }
    '\u{03D1}' => 1120.0 / 2048.0,
    '\u{03D5}' => 1147.0 / 2048.0,
    '\u{03D6}' => 1599.0 / 2048.0,
    '\u{03F5}' => 905.0 / 2048.0,
    '\u{2212}' => 1196.0 / 2048.0,
    '\u{00D7}' => 1196.0 / 2048.0,
    '\u{00B7}' => 683.0 / 2048.0,
    // The horizontal ellipses (`…`, `⋯`) span a whole em in Arial and in
    // the fallback faces that draw them, so the blank after ` + ⋯ + `
    // keeps the next part of a label clear of the dots.
    '\u{2026}' | '\u{22EF}' => 1.0,
    // The double-struck letters (`ℂ`, `ℝ`, `ℤ`, and the mathematical
    // alphanumeric block) are not in the embedded face; the fallback faces
    // that carry them draw the capitals up to 0.8 em wide, far wider than
    // the generic advance.
    '\u{2102}' | '\u{210D}' | '\u{2115}' | '\u{2119}' | '\u{211A}'
    | '\u{211D}' | '\u{2124}' => DOUBLE_STRUCK_CAPITAL_EM,
    '\u{1D538}'..='\u{1D551}' => DOUBLE_STRUCK_CAPITAL_EM,
    c if is_zero_width(c) => 0.0,
    // The thin space between digit blocks (`10 000`).
    '\u{2009}' => DIGIT_BLOCK_GAP_EM,
    // Arrows are an em wide, the long ones (`⟶`, `⟹`, …) a third more.
    '\u{2190}'..='\u{21FF}' => 1.0,
    '\u{27F5}'..='\u{27FF}' => 1.34,
    // The circled and squared operators (`⊕`, `⊗`, `⊙`, `⊞`) are drawn a
    // round sign wider than a letter (0.8 em in the math faces that carry
    // them), so the blanks around ` ⊕ ` keep it clear of its neighbors.
    '\u{2295}'..='\u{22A1}' => 0.8,
    // The square and round signs (`■`, `□`, `○`, `●`), drawn by a fallback
    // face, are wider than a letter: a run of them outgrows the generic
    // advance.
    '\u{25A0}' | '\u{25A1}' | '\u{25CB}' | '\u{25CF}' => 1237.0 / 2048.0,
    // The angle signs (`∠`, `∡`, `∢`) are not in the embedded face either;
    // the fallback faces that carry them draw them about 0.9 em wide, so a
    // grid cell reading `∠ABC` must not be sized like four plain letters.
    '\u{2220}'..='\u{2222}' => 0.9,
    // East Asian wide characters (CJK ideographs, kana, Hangul syllables,
    // full-width forms) take up a whole em square.
    '\u{1100}'..='\u{115F}'
    | '\u{2E80}'..='\u{303E}'
    | '\u{3041}'..='\u{33FF}'
    | '\u{3400}'..='\u{4DBF}'
    | '\u{4E00}'..='\u{9FFF}'
    | '\u{A000}'..='\u{A4CF}'
    | '\u{AC00}'..='\u{D7A3}'
    | '\u{F900}'..='\u{FAFF}'
    | '\u{FE30}'..='\u{FE4F}'
    | '\u{FF00}'..='\u{FF60}'
    | '\u{FFE0}'..='\u{FFE6}' => 1.0,
    '\u{E000}'..='\u{F8FF}' => {
      private_use_width_em(c, char_width_em).unwrap_or(1139.0 / 2048.0)
    }
    _ => 1139.0 / 2048.0,
  }
}

/// Left side bearings of the printable ASCII characters in Atkinson
/// Hyperlegible Next (weight 400), in 1/1000 em: the blank the glyph leaves
/// before its ink.
const ATKINSON_ASCII_LSB: [i16; 95] = [
  0, 78, 40, 36, 38, 36, 59, 40, 55, 35, 70, 55, 40, 35, 40, 20, 60, 35, 29,
  44, 38, 59, 65, 15, 60, 57, 40, 40, 40, 66, 40, 30, 44, 10, 78, 44, 78, 78,
  78, 44, 78, 55, 15, 78, 78, 78, 78, 44, 78, 44, 78, 38, 10, 76, 12, 18, 10,
  0, 44, 78, 20, 60, 53, -2, 40, 31, 72, 36, 36, 36, 15, 36, 72, 25, -61, 72,
  68, 72, 72, 36, 72, 36, 72, 31, 20, 70, 10, 15, 10, 10, 40, 38, 78, 34, 41,
];

/// [`ATKINSON_ASCII`] for the bold face (weight 700), which a
/// `font-weight="bold"` label is drawn with.
const ATKINSON_BOLD_ASCII: [u16; 95] = [
  312, 303, 390, 765, 610, 969, 725, 210, 335, 335, 485, 595, 271, 373, 272,
  440, 659, 440, 579, 600, 624, 607, 626, 537, 624, 571, 272, 272, 569, 612,
  569, 547, 781, 678, 643, 658, 688, 597, 566, 718, 701, 424, 561, 663, 552,
  858, 717, 746, 629, 756, 650, 610, 607, 686, 644, 886, 685, 650, 618, 340,
  440, 344, 582, 400, 288, 552, 596, 510, 596, 563, 365, 593, 571, 300, 259,
  555, 318, 882, 571, 576, 596, 599, 376, 508, 376, 567, 530, 740, 539, 521,
  505, 381, 254, 381, 537,
];

/// [`ATKINSON_ASCII_LSB`] for the bold face.
const ATKINSON_BOLD_ASCII_LSB: [i16; 95] = [
  0, 60, 40, 30, 25, 30, 44, 40, 44, 27, 55, 43, 44, 27, 44, 20, 48, 43, 30,
  35, 26, 44, 54, 15, 42, 40, 44, 44, 40, 51, 40, 20, 33, 6, 60, 33, 60, 60,
  60, 33, 60, 46, 7, 60, 60, 60, 60, 33, 60, 33, 60, 25, 14, 59, 10, 16, 10, 0,
  34, 60, 20, 37, 53, -2, 44, 25, 57, 30, 30, 30, 11, 30, 57, 21, -68, 57, 53,
  57, 57, 30, 57, 30, 57, 19, 12, 55, 10, 15, 10, 10, 32, 27, 60, 34, 39,
];

/// The advance of `c` and the blank before its ink in the bold Atkinson
/// Hyperlegible Next face, in em. Characters without a measured bold advance
/// widen the regular one.
fn atkinson_bold_em(c: char) -> (f64, f64) {
  match c {
    ' '..='~' => {
      let i = c as usize - 0x20;
      (
        ATKINSON_BOLD_ASCII[i] as f64 / 1000.0,
        ATKINSON_BOLD_ASCII_LSB[i] as f64 / 1000.0,
      )
    }
    '\u{2212}' => (0.595, 0.043),
    '\u{00D7}' => (0.536, 0.043),
    _ => (atkinson_width_em(c) * BOLD_WIDTH_SCALE, atkinson_lsb_em(c)),
  }
}

fn atkinson_lsb_em(c: char) -> f64 {
  match c {
    ' '..='~' => ATKINSON_ASCII_LSB[c as usize - 0x20] as f64 / 1000.0,
    '\u{2212}' | '\u{00D7}' => 0.055,
    _ => 0.0,
  }
}

/// Whether the embedded Atkinson Hyperlegible Next face draws `c` itself
/// (the characters [`atkinson_width_em`] has a measured advance for); any
/// other character falls back to a system font. A private-use character is
/// judged by what is drawn in its place.
pub(crate) fn atkinson_has_glyph(c: char) -> bool {
  if let Some(drawn) = private_use_stand_in(c) {
    return drawn.chars().all(atkinson_has_glyph);
  }
  matches!(
    c,
    ' '..='~' | '\u{2212}' | '\u{00D7}' | '\u{2032}'..='\u{2034}' | '\u{00B7}'
  )
}

/// Width of `c` in the face the exported SVG actually draws with.
pub(crate) fn atkinson_width_em(c: char) -> f64 {
  match c {
    ' '..='~' => ATKINSON_ASCII[c as usize - 0x20] as f64 / 1000.0,
    '\u{2212}' => 0.606,
    '\u{00D7}' => 0.532,
    // The prime marks a derivative typesets (`f′`, `T″`) are narrow ticks,
    // far slimmer than the generic fallback advance.
    '\u{2032}' => 0.219,
    '\u{2033}' | '\u{2034}' => 0.417,
    // The middle dot of a unit product (`km·s`) is a narrow centered point.
    '\u{00B7}' => 0.240,
    // The few Greek letters the face carries; the others are drawn in a
    // fallback face and measured with Arial's advances.
    '\u{03BC}' => 0.550,
    '\u{03C0}' => 0.586,
    '\u{0394}' => 0.626,
    '\u{03A9}' => 0.674,
    '\u{E000}'..='\u{F8FF}' => private_use_width_em(c, atkinson_width_em)
      .unwrap_or_else(|| char_width_em(c)),
    _ => char_width_em(c),
  }
}

/// The visible text of SVG label markup: tags dropped, entities decoded
/// to one character each.
fn visible_chars(markup: &str) -> Vec<char> {
  sized_visible_chars(markup)
    .into_iter()
    .map(|(c, _)| c)
    .collect()
}

/// The visible text of SVG label markup (without the characters that take
/// no room, see [`is_zero_width`]), each character paired with the
/// fraction of the label's font size it is set at: a run inside a
/// `<tspan font-size="70%">` (a superscript or subscript) is drawn at 70%
/// of the size around it, so it advances the line by only that much.
fn sized_visible_chars(markup: &str) -> Vec<(char, f64)> {
  sized_visible_chars_at(markup, None)
}

/// The number of characters in a line of label markup set at `base`
/// points, each counted by the size it is drawn at relative to `base`: a
/// run that sets its own size (`<tspan font-size="25">`, a `Style[…, 25]`
/// part of a 17-point `Row`) counts `25 / 17` per character, a 70%
/// superscript `0.7`, and the rest of the line `1` each.
pub(crate) fn size_weighted_char_count(markup: &str, base: f64) -> f64 {
  sized_visible_chars_at(markup, Some(base))
    .into_iter()
    .map(|(_, scale)| scale)
    .sum()
}

/// [`sized_visible_chars`], with an absolute `font-size="N"` run scaled to
/// `N / base` when the label's `base` size is given (and left at the size
/// around it otherwise).
fn sized_visible_chars_at(markup: &str, base: Option<f64>) -> Vec<(char, f64)> {
  let mut out = Vec::new();
  // The scale of every open `<tspan>`, the innermost last.
  let mut scales: Vec<f64> = Vec::new();
  let mut chars = markup.chars().peekable();
  while let Some(c) = chars.next() {
    let scale = scales.last().copied().unwrap_or(1.0);
    match c {
      '<' => {
        let mut tag = String::new();
        for d in chars.by_ref() {
          if d == '>' {
            break;
          }
          tag.push(d);
        }
        if tag.starts_with("/tspan") {
          scales.pop();
        } else if tag.starts_with("tspan") && !tag.ends_with('/') {
          let size = tag
            .split_once("font-size=\"")
            .and_then(|(_, rest)| rest.split_once('"'))
            .map(|(value, _)| value.trim());
          let percent = size
            .and_then(|v| v.strip_suffix('%'))
            .and_then(|v| v.trim().parse::<f64>().ok());
          let absolute = base.filter(|b| *b > 0.0).and_then(|b| {
            size
              .and_then(|v| v.parse::<f64>().ok())
              .filter(|v| *v > 0.0)
              .map(|v| v / b)
          });
          scales.push(match (percent, absolute) {
            (Some(p), _) => scale * p / 100.0,
            (None, Some(a)) => a,
            (None, None) => scale,
          });
        }
      }
      '&' => {
        let mut entity = String::new();
        for d in chars.by_ref() {
          if d == ';' {
            break;
          }
          entity.push(d);
        }
        let decoded = match entity.as_str() {
          "amp" => '&',
          "lt" => '<',
          "gt" => '>',
          "quot" => '"',
          "apos" => '\'',
          "#215" | "times" => '\u{00D7}',
          "#8722" | "minus" => '\u{2212}',
          e => e
            .strip_prefix("#x")
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .or_else(|| e.strip_prefix('#').and_then(|d| d.parse().ok()))
            .and_then(char::from_u32)
            .unwrap_or('?'),
        };
        out.push((decoded, scale));
      }
      c if is_zero_width(c) => {}
      _ => out.push((c, scale)),
    }
  }
  out
}

/// Width of a line of plain text (or SVG label markup) set in Times at
/// `size` points: each glyph advances by its Times width, a script
/// (`<tspan font-size="70%">`) by that share of it. A multi-line text
/// measures its widest line.
pub(crate) fn times_text_width(markup: &str, size: f64) -> f64 {
  markup
    .split('\n')
    .map(|line| {
      let glyphs: f64 = sized_visible_chars(line)
        .into_iter()
        .map(|(c, scale)| times_width_em(c) * scale)
        .sum();
      (glyphs + tspan_shift_em(line)) * size * weight_scale(markup)
        + spacer_gaps_points(line)
    })
    .fold(0.0, f64::max)
}

/// Width of a line of plain text (or SVG label markup) at `size` points.
/// A multi-line text measures its widest line.
pub(crate) fn text_width(markup: &str, size: f64) -> f64 {
  markup
    .split('\n')
    .map(|line| {
      line_width_em(line) * size * weight_scale(markup)
        + spacer_gaps_points(line)
    })
    .fold(0.0, f64::max)
}

/// The width of a line of label markup in the face the exported SVG draws
/// it with, its text outside any sized part set at `base` points and each
/// sized part at its own size.
pub(crate) fn drawn_text_width(line: &str, base: f64) -> f64 {
  let glyphs: f64 = sized_visible_chars_at(line, Some(base))
    .into_iter()
    .map(|(c, scale)| atkinson_width_em(c) * scale)
    .sum();
  (glyphs + tspan_shift_em(line)) * base * weight_scale(line)
    + spacer_gaps_points(line)
}

/// The width, in points, of one line of label markup whose parts set their
/// own sizes (`Row[{Style["—", 17], " kernel"}]`): each run of text is
/// measured at the size its innermost `<tspan font-size>` gives it (an
/// absolute size times `scale`, a percentage of the enclosing size), and
/// text outside any sized part at `base`. A line with no sized part
/// measures as [`text_width`] does.
pub(crate) fn sized_text_width(line: &str, base: f64, scale: f64) -> f64 {
  if !line.contains("font-size=\"") {
    return text_width(line, base);
  }
  let mut sizes: Vec<f64> = vec![base];
  let mut em_points = 0.0;
  let mut rest = line;
  while !rest.is_empty() {
    let size = *sizes.last().unwrap_or(&base);
    match rest.find('<') {
      Some(0) => {
        let end = rest.find('>').map_or(rest.len(), |e| e + 1);
        let tag = &rest[..end];
        if tag.starts_with("</") {
          if sizes.len() > 1 {
            sizes.pop();
          }
        } else if !tag.ends_with("/>") {
          let own = tag.find("font-size=\"").and_then(|at| {
            let value = &tag[at + "font-size=\"".len()..];
            let value = &value[..value.find('"')?];
            match value.strip_suffix('%') {
              Some(pct) => pct.parse::<f64>().ok().map(|p| size * p / 100.0),
              None => value.parse::<f64>().ok().map(|v| v * scale),
            }
          });
          sizes.push(own.unwrap_or(size));
        }
        rest = &rest[end..];
      }
      Some(next) => {
        em_points += line_width_em(&rest[..next]) * size;
        rest = &rest[next..];
      }
      None => {
        em_points += line_width_em(rest) * size;
        rest = "";
      }
    }
  }
  em_points * weight_scale(line)
    + tspan_shift_em(line) * base
    + spacer_gaps_points(line)
}

/// The width, in ems of its font size, of what a line of label markup sets
/// in type: its visible characters and digit-group gaps, without the fixed
/// gaps [`spacer_gaps_points`] measures (and before any bold widening).
pub(crate) fn line_width_em(line: &str) -> f64 {
  let gaps = line.matches(SPACER_GAP_OPEN).count() as f64;
  visible_chars(line)
    .into_iter()
    .map(char_width_em)
    .sum::<f64>()
    + tspan_shift_em(line)
    // The no-break space that carries a fixed gap is set vanishingly small.
    - gaps * char_width_em('\u{00A0}')
}

/// The markup around the width of a fixed gap in a line of label text (a
/// `Spacer[n]` in a `Row`): a no-break space set at 1% of the label size,
/// so that its own width vanishes, and tracked out to the gap's width in
/// points. Unlike a `dx` shift, the tracking is part of the line's advance
/// in every renderer, so `text-anchor` centers the line with its gaps.
pub(crate) const SPACER_GAP_OPEN: &str =
  "<tspan font-size=\"1%\" letter-spacing=\"";
pub(crate) const SPACER_GAP_CLOSE: &str = "\">\u{00A0}</tspan>";

/// The total width, in points, of the fixed gaps ([`SPACER_GAP_OPEN`]) in
/// a line of markup. They keep their width whatever the size of the label.
pub(crate) fn spacer_gaps_points(line: &str) -> f64 {
  line
    .match_indices(SPACER_GAP_OPEN)
    .filter_map(|(i, _)| {
      let value = &line[i + SPACER_GAP_OPEN.len()..];
      value[..value.find('"')?].parse::<f64>().ok()
    })
    .sum()
}

/// The total horizontal shift, in ems, of the `<tspan dx="…em">` runs in a
/// line of markup — the thin gaps between the digit groups of a long number
/// (`1<tspan dx="0.18em">234</tspan>…`), which widen the line beyond its
/// visible characters, and the steps of a script stacked on its base. An
/// `em` resolves against the tspan's own size, so the shift of a script set
/// at `font-size="70%"` counts 70% of its value.
pub(crate) fn tspan_shift_em(line: &str) -> f64 {
  const OPEN: &str = "<tspan dx=\"";
  line
    .match_indices(OPEN)
    .filter_map(|(i, _)| {
      let tag = &line[i + OPEN.len()..];
      let tag = &tag[..tag.find('>')?];
      let shift = tag[..tag.find('"')?]
        .strip_suffix("em")?
        .parse::<f64>()
        .ok()?;
      let scale = tag
        .split_once("font-size=\"")
        .and_then(|(_, v)| {
          v[..v.find('"')?].strip_suffix('%')?.parse::<f64>().ok()
        })
        .map_or(1.0, |pct| pct / 100.0);
      Some(shift * scale)
    })
    .sum()
}

/// How much wider Arial Bold sets a run of text than Arial Regular, on
/// average over mixed-case labels (`"Displacement x"` widens from 6.84 em
/// to 7.34 em).
pub(crate) const BOLD_WIDTH_SCALE: f64 = 1.075;

/// The width factor the weight of label markup gives it: a bold label
/// (`Style[label, Bold]`, which typesets as `font-weight="bold"`) is wider
/// than the regular glyph widths [`char_width_em`] adds up.
fn weight_scale(markup: &str) -> f64 {
  if markup.contains("font-weight=\"bold\"") {
    BOLD_WIDTH_SCALE
  } else {
    1.0
  }
}

/// Break a line of plain label text (no tags; entities allowed) into lines
/// at most `width` points wide at `size` points, the way a fixed-width
/// `Pane` lays out its content. A word that fits on a line of its own moves
/// to the next line whole; a longer run (a number with many digits) is
/// broken between its characters. A line that already fits, or one carrying
/// markup tags, is returned unchanged.
pub(crate) fn wrap_label_line(
  line: &str,
  width: f64,
  size: f64,
) -> Vec<String> {
  if line.contains('<') || width <= 0.0 || text_width(line, size) <= width {
    return vec![line.to_string()];
  }
  wrap_visible_line(line, width, size)
    .iter()
    .map(|l| crate::functions::graphics::svg_escape(l))
    .collect()
}

/// The visible text of `line` broken into lines at most `width` points wide
/// at `size` points (see [`wrap_label_line`]), as plain text: no entities.
pub(crate) fn wrap_visible_line(
  line: &str,
  width: f64,
  size: f64,
) -> Vec<String> {
  let max_em = width / size;
  let chars = visible_chars(line);
  let mut lines: Vec<String> = Vec::new();
  let mut current = String::new();
  let mut current_em = 0.0;
  for word in chars.split_inclusive(|c| *c == ' ') {
    let word_em: f64 = word.iter().copied().map(char_width_em).sum();
    // Trailing blanks may hang past the edge, so a word is measured
    // without the blank that ends it.
    let ink_em: f64 = word
      .iter()
      .rev()
      .skip_while(|c| **c == ' ')
      .copied()
      .map(char_width_em)
      .sum();
    if current_em + ink_em > max_em && !current.is_empty() && ink_em <= max_em {
      lines.push(std::mem::take(&mut current));
      current_em = 0.0;
    }
    if current_em + ink_em <= max_em {
      current.extend(word.iter());
      current_em += word_em;
      continue;
    }
    for &c in word {
      let w = char_width_em(c);
      if current_em + w > max_em && !current.is_empty() && c != ' ' {
        lines.push(std::mem::take(&mut current));
        current_em = 0.0;
      }
      current.push(c);
      current_em += w;
    }
  }
  lines.push(current);
  lines.iter().map(|l| l.trim_end().to_string()).collect()
}

/// Finite LabelingSize uses the front end's Text-style (14 pt) measure.
/// Keep at least two characters before the three-dot truncation marker,
/// as TruncateStringToWidth does even for very small positive widths.
pub(crate) fn truncate_label(markup: &str, width: f64) -> String {
  if !width.is_finite() || text_width(markup, 14.0) <= width {
    return markup.to_string();
  }
  if width <= 0.0 {
    return String::new();
  }
  let chars = visible_chars(markup);
  let mut count = chars.len().min(2);
  while count < chars.len() {
    let candidate =
      format!("{}...", chars[..=count].iter().collect::<String>());
    if text_width(&candidate, 14.0) > width {
      break;
    }
    count += 1;
  }
  crate::functions::graphics::svg_escape(&format!(
    "{}...",
    chars[..count].iter().collect::<String>()
  ))
}

/// Width of a tick label at `size` points. A number is measured the way
/// the front end typesets it: a leading minus a little wider than a
/// hyphen, and an integer part of five or more digits split into blocks
/// of three by thin spaces.
pub(crate) fn tick_label_width(markup: &str, size: f64) -> f64 {
  // A typeset picture (a stacked fraction) is as wide as it was laid out,
  // at the tick font it was typeset in.
  if let Some((w, _)) =
    crate::functions::graphics::axes_label_picture_size(markup)
  {
    return w * size / TICK_FONT;
  }
  // A label carrying its own size (`Style[8, 14]`) is set at it.
  let size = markup_font_size(markup).unwrap_or(size);
  let chars = visible_chars(markup);
  let numeric = !chars.is_empty()
    && chars.iter().all(|c| {
      c.is_ascii_digit() || matches!(c, '-' | '.' | '\u{2212}' | '\u{2009}')
    })
    && chars.iter().any(char::is_ascii_digit);
  if !numeric {
    return text_width(markup, size);
  }
  let mut em = 0.0;
  let mut int_digits = 0usize;
  let mut in_int = true;
  for &c in &chars {
    match c {
      '-' | '\u{2212}' => em += TICK_MINUS_EM,
      '.' => {
        in_int = false;
        em += char_width_em('.');
      }
      // A digit-block separator the label already carries: the gaps are
      // counted from the integer digits below.
      '\u{2009}' => {}
      d => {
        if in_int {
          int_digits += 1;
        }
        em += char_width_em(d);
      }
    }
  }
  if int_digits >= 5 {
    em += ((int_digits - 1) / 3) as f64 * DIGIT_BLOCK_GAP_EM;
  }
  em * size
}

/// The horizontal ink of a one-line text in the face exported graphics draw
/// with (Atkinson Hyperlegible Next): from the ink of its first glyph to the
/// end of its advance, as `(lead, width)` at `size`, `lead` being the blank
/// before the first glyph's ink.
pub(crate) fn exported_text_extent(markup: &str, size: f64) -> (f64, f64) {
  let chars = sized_visible_chars(markup);
  let lead = chars
    .first()
    .map_or(0.0, |&(c, scale)| atkinson_lsb_em(c) * scale);
  let width = chars
    .iter()
    .map(|&(c, scale)| atkinson_width_em(c) * scale)
    .sum::<f64>();
  (lead * size, width * size)
}

/// `exported_text_extent` for the text of the `<text …>` start tag `tag`:
/// a label set in a monospace face (a `Row`/`Column` cell) advances every
/// glyph by the monospace advance, so it is measured by that rather than by
/// the wider proportional glyphs (a `%` would otherwise seem to overrun the
/// canvas and be pulled back onto its neighbor), and one in a serif face by
/// that face's narrower glyphs. A bold label is measured by the wider glyphs
/// of the bold face.
fn exported_tag_text_extent(tag: &str, markup: &str, size: f64) -> (f64, f64) {
  let family = tag
    .split_once("font-family=\"")
    .and_then(|(_, rest)| rest.split_once('"'))
    .map_or("", |(family, _)| family);
  let first = family.split(',').next().unwrap_or("").trim();
  if crate::functions::graphics::is_monospace_font_family(first) {
    let n = visible_chars(markup).len() as f64;
    return (0.0, n * crate::functions::graphics::MONO_ADVANCE * size);
  }
  // A serif face (`FontFamily -> "Times"`) is drawn in a serif font, whose
  // glyphs run narrower than the embedded sans face: measured in that sans
  // face, a long serif label would seem to overrun the canvas and be pulled
  // back past its column's edge.
  let serif_scale =
    crate::functions::graphics::proportional_family_scale(first);
  if serif_scale < 1.0 {
    return (0.0, text_width(markup, size) * serif_scale);
  }
  if tag_is_bold(tag) {
    let chars = sized_visible_chars(markup);
    let lead = chars
      .first()
      .map_or(0.0, |&(c, scale)| atkinson_bold_em(c).1 * scale);
    let width = chars
      .iter()
      .map(|&(c, scale)| atkinson_bold_em(c).0 * scale)
      .sum::<f64>();
    return (lead * size, width * size);
  }
  exported_text_extent(markup, size)
}

/// Whether the `<text …>` start tag `tag` sets its label in bold.
fn tag_is_bold(tag: &str) -> bool {
  tag.contains("font-weight=\"bold\"")
}

/// Marks a `<text>` that overhangs the canvas in Wolfram's own metrics and
/// is therefore cut off at its edge rather than kept in view.
pub(crate) const CUT_OFF_ATTR: &str = " data-cut-off=\"edge\"";

/// Shift every label of a flat plot SVG that would run past the left or
/// right edge of its `viewBox` back inside it.
///
/// The automatic padding is laid out in the Arial metrics the Wolfram front
/// end uses, so a plot's geometry matches wolframscript's; but the text is
/// drawn in Atkinson Hyperlegible, whose digits are wider (`0` is 0.648 em
/// against Arial's 0.556 em). A y tick label that exactly fills its room in
/// Arial would lose its first digit at the image edge. Only `<text>` outside
/// any transformed group is considered, and only its single `x`.
pub(crate) fn keep_text_in_view(svg: &str) -> std::borrow::Cow<'_, str> {
  use std::borrow::Cow;
  let Some(width) = svg_canvas_width(svg) else {
    return Cow::Borrowed(svg);
  };
  // Every unrotated top-level label: where its `x` value sits, the value,
  // its anchor, and how far it must move to stay inside.
  struct Label {
    at: usize,
    len: usize,
    x: f64,
    anchor: u8,
    shift: f64,
  }
  let mut labels: Vec<Label> = Vec::new();
  // One entry per open `<g>` / `<svg>`: whether it sets up coordinates of
  // its own.
  let mut groups: Vec<bool> = Vec::new();
  let mut svg_depth = 0usize;
  let mut pos = 0usize;
  while let Some(rel) = svg[pos..].find('<') {
    let start = pos + rel;
    let Some(tag_end) = svg[start..].find('>').map(|e| start + e + 1) else {
      break;
    };
    let tag = &svg[start..tag_end];
    pos = tag_end;
    let is_group = tag.starts_with("<g")
      && tag
        .as_bytes()
        .get(2)
        .is_none_or(|b| !b.is_ascii_alphanumeric());
    if is_group {
      if !tag.ends_with("/>") {
        groups.push(tag.contains("transform="));
      }
      continue;
    }
    // A nested `<svg>` (a cell of a list of graphics) has its own
    // coordinates, like a transformed group; the outermost one is the
    // canvas.
    let is_svg = tag.starts_with("<svg")
      && tag
        .as_bytes()
        .get(4)
        .is_none_or(|b| !b.is_ascii_alphanumeric());
    if is_svg {
      if !tag.ends_with("/>") {
        groups.push(svg_depth > 0);
        svg_depth += 1;
      }
      continue;
    }
    if tag.starts_with("</g") || tag.starts_with("</svg") {
      groups.pop();
      continue;
    }
    if !tag.starts_with("<text") || tag.ends_with("/>") {
      continue;
    }
    let Some(close) = svg[tag_end..].find("</text>").map(|c| tag_end + c)
    else {
      continue;
    };
    pos = close;
    let content = svg[tag_end..close].trim();
    if groups.iter().any(|&t| t)
      || tag.contains("transform=")
      || content.contains('<')
      || content.contains('\n')
    {
      continue;
    }
    let Some((x_at, len, x)) = attr_number(tag, "x") else {
      continue;
    };
    // A label whose own anchor lies off the canvas belongs to a primitive
    // placed outside the plot range (`Text[…, {-7, 0}]` under
    // `PlotRange -> {{-2, 2}, …}`): Wolfram leaves it there, out of view,
    // so it is not dragged back to the edge. Only labels the layout put
    // inside the canvas can overhang it through the wider exported face.
    if !(0.0..=width).contains(&x) {
      continue;
    }
    let size = attr_number(tag, "font-size").map_or(16.0, |(_, _, v)| v);
    let (lead, w) = exported_tag_text_extent(tag, content, size);
    if w <= 0.0 || w - lead > width {
      continue;
    }
    // The width the label has in the face the layout was made in, for a
    // label marked as overhanging in that face already.
    let cut_off = tag.contains(CUT_OFF_ATTR);
    let layout_scale = if tag_is_bold(tag) {
      BOLD_WIDTH_SCALE
    } else {
      1.0
    };
    let layout_w = (text_width(content, size) * layout_scale).min(w);
    let (anchor, left, layout_left) = if tag.contains("text-anchor=\"end\"") {
      (2, x - w, x - layout_w)
    } else if tag.contains("text-anchor=\"middle\"") {
      (1, x - w / 2.0, x - layout_w / 2.0)
    } else {
      (0, x, x)
    };
    // A label the layout itself lets run past the edge (a `Text` centered
    // on the border of an explicit `PlotRange`) is cut off there in Wolfram
    // too: it keeps that overhang and only gives back what the wider
    // exported glyphs add to it.
    let (over_left, over_right) = if cut_off {
      (
        (-layout_left).max(0.0),
        (layout_left + layout_w - width).max(0.0),
      )
    } else {
      (0.0, 0.0)
    };
    let ink_left = left + lead + over_left;
    let right = left + w - over_right;
    let shift = if ink_left < 0.0 {
      -ink_left
    } else if right > width {
      (width - right).max(-ink_left)
    } else {
      0.0
    };
    labels.push(Label {
      at: start + x_at,
      len,
      x,
      anchor,
      shift,
    });
  }
  if labels.iter().all(|l| l.shift == 0.0) {
    return Cow::Borrowed(svg);
  }
  // A column of right-aligned labels (the y tick labels) moves as one, so
  // it stays aligned.
  let column_shift = |l: &Label| {
    if l.anchor != 2 || l.shift < 0.0 {
      return l.shift;
    }
    labels
      .iter()
      .filter(|o| o.anchor == 2 && (o.x - l.x).abs() < 1e-6)
      .map(|o| o.shift)
      .fold(0.0, f64::max)
  };
  let mut out = String::with_capacity(svg.len());
  let mut copied = 0usize;
  for l in &labels {
    let shift = column_shift(l);
    if shift == 0.0 {
      continue;
    }
    out.push_str(&svg[copied..l.at]);
    out.push_str(&format!("{:.1}", l.x + shift));
    copied = l.at + l.len;
  }
  out.push_str(&svg[copied..]);
  Cow::Owned(out)
}

/// The width of the outermost `<svg>`'s `viewBox` (else its `width`).
fn svg_canvas_width(svg: &str) -> Option<f64> {
  let open = svg.find("<svg")?;
  let tag = &svg[open..open + svg[open..].find('>')?];
  if let Some(i) = tag.find("viewBox=\"") {
    let v = &tag[i + 9..];
    let v = &v[..v.find('"')?];
    return v
      .split([' ', ','])
      .filter(|t| !t.is_empty())
      .nth(2)?
      .parse()
      .ok();
  }
  attr_number(tag, "width").map(|(_, _, w)| w)
}

/// A numeric attribute of a tag: the byte offset and length of its value
/// within `tag`, and the value.
fn attr_number(tag: &str, name: &str) -> Option<(usize, usize, f64)> {
  let pat = format!(" {name}=\"");
  let at = tag.find(&pat)? + pat.len();
  let len = tag[at..].find('"')?;
  let value = tag[at..at + len].trim().parse().ok()?;
  Some((at, len, value))
}

/// A tick label: where its tick falls along the axis (0 at the low end,
/// 1 at the high end), and its size in points.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LabelBox {
  pub frac: f64,
  pub width: f64,
  pub height: f64,
  /// An axis label at the axes crossing, drawn only while the other axis
  /// stops short of it (see `plot_axes::crossing_label_blocked`).
  pub at_crossing: bool,
}

/// Everything around the plotting area that the padding has to hold.
#[derive(Clone, Debug, Default)]
pub(crate) struct Decorations {
  /// Whether a frame (any edge of it) is drawn.
  pub frame: bool,
  /// Which axes are drawn (unframed plots).
  pub axes: (bool, bool),
  /// Where the axes cross, as fractions of the plot width (the y axis)
  /// and height (the x axis, from the bottom).
  pub origin: (f64, f64),
  /// The tick labels of the frame's bottom/left/top/right edges.
  pub frame_ticks: [Vec<LabelBox>; 4],
  /// How far the tick marks of each frame edge reach out of the frame, as
  /// a fraction of the plot width; the labels sit beyond them.
  pub frame_tick_out: [f64; 4],
  /// The tick labels of the x and y axes.
  pub axis_ticks: (Vec<LabelBox>, Vec<LabelBox>),
  /// The heights of the bottom/left/top/right `FrameLabel`s.
  pub frame_labels: [Option<f64>; 4],
  /// The lengths of the bottom/left/top/right `FrameLabel`s along their
  /// edge (the left and right ones run up the edge, rotated). A label
  /// centered on an edge shorter than itself overhangs both its ends.
  pub frame_label_lengths: [f64; 4],
  /// Width and height of the x and y `AxesLabel`.
  pub axes_labels: (Option<(f64, f64)>, Option<(f64, f64)>),
  /// Height of the `PlotLabel` band.
  pub title: f64,
  /// Width of the widest of the `PlotLabels` beside the curve ends.
  pub curve_labels: Option<f64>,
  /// Room the labels placed before / after their curves take left and
  /// right of the plotting area.
  pub side_labels: (f64, f64),
  /// The widest tick label of each `MultiaxisArrangement` axis standing
  /// outside the frame, left and right, in order outward.
  pub extra_axes: [Vec<f64>; 2],
}

/// How far a `MultiaxisArrangement` axis outside the frame stands beyond
/// the widest tick label of the axis inside it, as in wolframscript's SVGs.
pub(crate) const MULTIAXIS_SPACING: f64 = 23.0;

/// The padding around the plotting area, in points.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Padding {
  pub left: f64,
  pub right: f64,
  pub bottom: f64,
  /// Above the plotting area, below the `PlotLabel` band.
  pub top: f64,
  /// The `PlotLabel` band above `top`.
  pub title: f64,
}

impl Padding {
  /// Everything above the plotting area.
  pub(crate) fn above(&self) -> f64 {
    self.top + self.title
  }
}

impl Decorations {
  /// Room the tick marks and labels of frame edge `edge` take outside it
  /// (with the labels' gap) on a plot `w` wide, 0 without either.
  pub(crate) fn frame_tick_room(&self, edge: usize, w: f64) -> f64 {
    let out = self.frame_tick_out[edge] * w;
    let ticks = &self.frame_ticks[edge];
    if ticks.is_empty() {
      return out;
    }
    let size = |b: &LabelBox| {
      if edge.is_multiple_of(2) {
        b.height
      } else {
        b.width
      }
    };
    out + TICK_LABEL_GAP + ticks.iter().map(size).fold(0.0, f64::max)
  }

  /// How far each extra axis of the left (`side` 0) or right (1) frame
  /// edge stands from that edge, in points, in order outward.
  pub(crate) fn extra_axis_offsets(&self, side: usize) -> Vec<f64> {
    let edge = if side == 0 { 1 } else { 3 };
    let mut inner = self.frame_ticks[edge]
      .iter()
      .map(|b| b.width)
      .fold(0.0, f64::max);
    let mut offset = 0.0;
    self.extra_axes[side]
      .iter()
      .map(|&width| {
        offset += inner + MULTIAXIS_SPACING;
        inner = width;
        offset
      })
      .collect()
  }

  /// The extents past the left/right/bottom/top edges of a `w` × `h`
  /// plotting area.
  fn extents(&self, w: f64, h: f64) -> [f64; 4] {
    let mut e = [0.0f64; 4];
    let mut reach = |side: usize, v: f64| e[side] = e[side].max(v);
    const L: usize = 0;
    const R: usize = 1;
    const B: usize = 2;
    const T: usize = 3;
    // Horizontal labels centered on ticks along a horizontal edge, and
    // vertically centered ones along a vertical edge, overhang the ends.
    let along_x = |reach: &mut dyn FnMut(usize, f64), b: &LabelBox| {
      reach(L, b.width / 2.0 - b.frac * w);
      reach(R, b.width / 2.0 - (1.0 - b.frac) * w);
    };
    let along_y = |reach: &mut dyn FnMut(usize, f64), b: &LabelBox| {
      reach(B, b.height / 2.0 - b.frac * h);
      reach(T, b.height / 2.0 - (1.0 - b.frac) * h);
    };
    if self.frame {
      // Edge order bottom, left, top, right; sides L R B T.
      let side_of = [B, L, T, R];
      for edge in 0..4 {
        let mut room = self.frame_tick_room(edge, w);
        for b in &self.frame_ticks[edge] {
          if edge % 2 == 0 {
            along_x(&mut reach, b);
          } else {
            along_y(&mut reach, b);
          }
        }
        if let Some(lh) = self.frame_labels[edge] {
          room += FRAME_LABEL_GAP + lh;
          let len = self.frame_label_lengths[edge];
          if edge % 2 == 0 {
            reach(L, (len - w) / 2.0);
            reach(R, (len - w) / 2.0);
          } else {
            reach(B, (len - h) / 2.0);
            reach(T, (len - h) / 2.0);
          }
        }
        reach(side_of[edge], room);
      }
      // Each axis outside the frame takes its own labels' room beyond it.
      for (side, reach_side) in [(0, L), (1, R)] {
        if let (Some(&offset), Some(&width)) = (
          self.extra_axis_offsets(side).last(),
          self.extra_axes[side].last(),
        ) {
          reach(reach_side, offset + TICK_LABEL_GAP + width);
        }
      }
    }
    if let Some(lw) = self.curve_labels {
      reach(R, PLOT_LABELS_GAP + lw + PLOT_LABELS_TAIL);
    }
    reach(L, self.side_labels.0);
    reach(R, self.side_labels.1);
    let (ox, oy) = (self.origin.0 * w, self.origin.1 * h);
    let blocked = crate::functions::plot_axes::crossing_label_blocked;
    if self.axes.0 {
      // The y axis runs `oy` below the crossing.
      for b in self
        .axis_ticks
        .0
        .iter()
        .filter(|b| !(b.at_crossing && self.axes.1 && blocked(oy)))
      {
        along_x(&mut reach, b);
        reach(B, TICK_LABEL_GAP + b.height - oy);
      }
    }
    // An axes label stands past the end of its axis, whether or not the
    // axis carries tick labels (inside a frame it does not).
    if let Some((lw, lh)) = self.axes_labels.0 {
      reach(R, AXES_LABEL_GAP_X + lw);
      reach(T, lh / 2.0 - (h - oy));
      reach(B, lh / 2.0 - oy);
    }
    if self.axes.1 {
      // The x axis runs `ox` left of the crossing.
      for b in self
        .axis_ticks
        .1
        .iter()
        .filter(|b| !(b.at_crossing && self.axes.0 && blocked(ox)))
      {
        along_y(&mut reach, b);
        reach(L, TICK_LABEL_GAP + b.width - ox);
      }
    }
    if let Some((lw, lh)) = self.axes_labels.1 {
      reach(T, AXES_LABEL_GAP_Y + lh);
      reach(L, lw / 2.0 - ox);
      reach(R, lw / 2.0 - (w - ox));
    }
    e
  }

  /// Solve the padding for an image `image_w` points wide whose plotting
  /// area is `height_of(w, pad)` tall when it is `w` wide inside the
  /// padding `pad`.
  pub(crate) fn solve(
    &self,
    image_w: f64,
    height_of: impl Fn(f64, &Padding) -> f64,
  ) -> Padding {
    let decorated = self.frame || self.axes.0 || self.axes.1;
    let (min, extra) = if decorated {
      (MIN_PADDING, FAR_SIDE_EXTRA)
    } else {
      (0.0, 0.0)
    };
    let mut pad = Padding {
      left: min,
      right: min + extra,
      bottom: min + extra,
      top: min,
      title: self.title,
    };
    for _ in 0..12 {
      let w = (image_w - pad.left - pad.right).max(1.0);
      let h = height_of(w, &pad).max(1.0);
      let e = self.extents(w, h);
      let next = Padding {
        left: e[0].max(min),
        right: e[1].max(min) + extra,
        bottom: e[2].max(min) + extra,
        top: e[3].max(min),
        title: self.title,
      };
      let converged = (next.left - pad.left).abs() < 1e-6
        && (next.right - pad.right).abs() < 1e-6
        && (next.bottom - pad.bottom).abs() < 1e-6
        && (next.top - pad.top).abs() < 1e-6;
      pad = next;
      if converged {
        break;
      }
    }
    pad
  }
}

/// Where [`crate::functions::plot::plot_labels_svg`] places the labels
/// around the plotting area.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LabelLayout {
  /// Room the tick labels of the bottom/left/top/right frame edges take
  /// outside the frame, in points; a `FrameLabel` sits 6 pt beyond it.
  pub tick_room: [f64; 4],
  /// Where the `PlotLabel` band starts, in render units from the top.
  pub title_top: f64,
}

impl Decorations {
  /// The [`LabelLayout`] tick rooms of these decorations.
  /// `w` is the plot width, in points.
  pub(crate) fn tick_rooms(&self, w: f64) -> [f64; 4] {
    if self.frame {
      [0, 1, 2, 3].map(|edge| self.frame_tick_room(edge, w))
    } else {
      [0.0; 4]
    }
  }
}

/// The height of a tick label's markup at `size`: a typeset picture (a
/// stacked fraction) is as tall as it was laid out at the tick font, text
/// takes a line per line.
pub(crate) fn tick_label_height(markup: &str, size: f64) -> f64 {
  match crate::functions::graphics::axes_label_picture_size(markup) {
    Some((_, h)) => h * size / TICK_FONT,
    // A label carrying its own size (`Style[8, 14]`) is set at it.
    None => block_height(
      label_lines(markup),
      markup_font_size(markup).unwrap_or(size),
    ),
  }
}

/// Lines in a label string (`"a\nb"` has two).
fn label_lines(text: &str) -> usize {
  text.split('\n').count()
}

/// The font size SVG label markup sets for all of its text
/// (`<tspan font-size="12">…</tspan>` from `Style[label, 12]`), if any:
/// the largest size of its `font-size` attributes.
pub(crate) fn markup_font_size(markup: &str) -> Option<f64> {
  markup
    .split("font-size=\"")
    .skip(1)
    .filter_map(|rest| rest.split('"').next()?.parse::<f64>().ok())
    .filter(|v| v.is_finite() && *v > 0.0)
    .reduce(f64::max)
}

/// Width of a label string (box markup allowed) at `size` points.
pub(crate) fn label_width(text: &str, size: f64) -> f64 {
  // Every line of a styled label is markup, not just the first one, which
  // alone carries the marker: read as plain text, the tags of the later
  // lines would be measured as if they were drawn.
  let marker = crate::functions::graphics::STYLED_LABEL_MARKER;
  let styled = text.starts_with(marker);
  text
    .split('\n')
    .enumerate()
    .map(|(i, line)| {
      let markup = if styled && i > 0 {
        crate::functions::graphics::box_string_to_svg_scaled(
          &format!("{marker}{line}"),
          1.0,
        )
      } else {
        crate::functions::graphics::box_string_to_svg_scaled(line, 1.0)
      };
      text_width(&markup, size)
    })
    .fold(0.0, f64::max)
}

/// The tick font of a plot, in points.
pub(crate) fn plot_tick_font(
  opts: &crate::functions::plot::PlotOptions,
) -> f64 {
  opts
    .tick_label_style
    .and_then(|s| s.font_size)
    .or(frame_font(opts))
    .or(axes_font(opts))
    // `LabelStyle` sizes every label, the tick labels of a frame and of
    // the origin axes included.
    .or(opts.label_style.and_then(|s| s.font_size))
    .unwrap_or(TICK_FONT)
}

/// The `FrameLabel` / `AxesLabel` font of a plot, in points.
pub(crate) fn plot_label_font(
  opts: &crate::functions::plot::PlotOptions,
) -> f64 {
  frame_font(opts)
    .or(axes_font(opts))
    .or(opts.label_style.and_then(|s| s.font_size))
    .unwrap_or(LABEL_FONT)
}

/// The font size `AxesStyle` gives the labels of a plot's axes, if any
/// (a framed plot draws no axes).
fn axes_font(opts: &crate::functions::plot::PlotOptions) -> Option<f64> {
  opts.axes_font_size.filter(|_| !opts.frame)
}

/// The font size `FrameStyle` gives a framed plot's labels, if any.
fn frame_font(opts: &crate::functions::plot::PlotOptions) -> Option<f64> {
  opts.frame_font_size.filter(|_| opts.frame)
}

/// The `PlotLabel` font of a plot, in points.
pub(crate) fn plot_title_font(
  opts: &crate::functions::plot::PlotOptions,
) -> f64 {
  opts
    .plot_label
    .as_ref()
    .and_then(|sl| sl.font_size)
    .or(opts.label_style.and_then(|s| s.font_size))
    .unwrap_or(TITLE_FONT)
}

/// The size of the tallest glyphs of a plot's `PlotLabel`, in points: a
/// part that sets its own size (`Row[{Style["a", 16], …}]`) stands taller
/// than the font the label as a whole is set in.
pub(crate) fn plot_title_glyph_font(
  opts: &crate::functions::plot::PlotOptions,
) -> f64 {
  let base = plot_title_font(opts);
  opts.plot_label.as_ref().map_or(base, |sl| {
    sl.line_font_sizes(base, 1.0)
      .into_iter()
      .fold(base, f64::max)
  })
}

/// The room a `Framed` title claims on top of its lines: the frame's 6pt
/// margin above and below and its stroke, so its box does not reach into
/// the plot. 0 for an unframed title.
pub(crate) fn title_frame_room(
  sl: &crate::functions::chart::StyledLabel,
) -> f64 {
  if sl.frame.is_some() {
    2.0 * 6.0 + 1.0
  } else {
    0.0
  }
}

/// Height of a plot's `PlotLabel` band, 0 without one.
pub(crate) fn plot_title_band(
  opts: &crate::functions::plot::PlotOptions,
) -> f64 {
  match &opts.plot_label {
    Some(sl) if !sl.text.is_empty() => {
      let lines = 1 + sl.extra_line_count().max(label_lines(&sl.text) - 1);
      let frame = title_frame_room(sl);
      let size = plot_title_glyph_font(opts);
      // A subscript (`Subscript[x, p]`) hangs below the line's
      // descenders; the band grows by it so that the script stays clear
      // of a tick label at the top of the plotting area.
      let subscript = size
        * crate::functions::graphics::subscript_overshoot_em(
          &sl.svg_scaled_stacked(1.0, 0.0, 0.0),
        );
      block_height(lines, size)
        + frame
        + stacked_script_room(&sl.text, size)
        + subscript
    }
    // An empty title (`PlotLabel -> ""`) draws nothing but still claims
    // its line above the plot, as Wolfram sets an empty label like any
    // other one-line label.
    Some(_) => block_height(1, plot_title_glyph_font(opts)),
    _ => 0.0,
  }
}

/// What a 2D plot draws around its plotting area, for [`Decorations::solve`].
///
/// `x_ticks`/`y_ticks` are the labeled ticks of the bottom/left edge (or
/// the axes), `x`/`y` the axis scales, `origin` where the axes cross and
/// `bottom_graphic_h`/`top_graphic_h` the heights of picture `FrameLabel`s
/// under and above the frame.
pub(crate) fn plot_decorations(
  opts: &crate::functions::plot::PlotOptions,
  x_ticks: &crate::functions::plot_axes::AxisTicks,
  y_ticks: &crate::functions::plot_axes::AxisTicks,
  (x, y): (
    crate::functions::plot_axes::AxisScale,
    crate::functions::plot_axes::AxisScale,
  ),
  origin: (f64, f64),
  (bottom_graphic_h, top_graphic_h): (f64, f64),
) -> Decorations {
  let tick_font = plot_tick_font(opts);
  let label_font = plot_label_font(opts);
  let show_ticks = opts.ticks_visible();
  let boxes = |ticks: &[(f64, String)],
               scale: crate::functions::plot_axes::AxisScale,
               skip: Option<f64>| {
    ticks
      .iter()
      .filter(|(_, l)| !l.is_empty())
      .map(|(v, l)| LabelBox {
        at_crossing: skip.is_some_and(|o| {
          (v - o).abs() <= (scale.max - scale.min).abs() * 1e-9
        }),
        frac: scale.frac(*v),
        width: l
          .split('\n')
          .map(|line| tick_label_width(line, tick_font))
          .fold(0.0, f64::max),
        height: tick_label_height(l, tick_font),
      })
      .filter(|b| b.frac.is_finite())
      .collect::<Vec<_>>()
  };
  let frame = opts.frame;
  let mut d = Decorations {
    frame,
    axes: if frame { (false, false) } else { opts.axes },
    origin: (
      x.frac(origin.0).clamp(0.0, 1.0),
      y.frac(origin.1).clamp(0.0, 1.0),
    ),
    title: plot_title_band(opts),
    ..Default::default()
  };
  if !d.origin.0.is_finite() {
    d.origin.0 = 0.0;
  }
  if !d.origin.1.is_finite() {
    d.origin.1 = 0.0;
  }
  let edges = opts.frame_edges;
  if frame {
    if show_ticks {
      use crate::functions::plot::FrameEdgeTicks;
      let present = [edges.bottom, edges.left, edges.top, edges.right];
      for (edge, spec) in opts.frame_tick_edges.iter().enumerate() {
        if !present[edge] {
          continue;
        }
        let horizontal = edge % 2 == 0;
        let (scale, axis_ticks) = if horizontal {
          (x, x_ticks)
        } else {
          (y, y_ticks)
        };
        d.frame_ticks[edge] = match spec {
          // The bottom and left edge label what the axis ticks hold (an
          // explicit `Ticks` list included); the far edges the automatic
          // ticks.
          FrameEdgeTicks::Labeled if edge < 2 => {
            boxes(&axis_ticks.majors, scale, None)
          }
          FrameEdgeTicks::Labeled => boxes(
            &crate::functions::plot_axes::AxisTicks::new(
              scale,
              horizontal && opts.date_axis,
              None,
            )
            .majors,
            scale,
            None,
          ),
          FrameEdgeTicks::Explicit(ticks) => {
            d.frame_tick_out[edge] = ticks
              .iter()
              .filter(|t| scale.contains(t.pos))
              .filter_map(|t| t.len.map(|(_, out)| out))
              .fold(0.0, f64::max);
            let listed: Vec<(f64, String)> = ticks
              .iter()
              .filter(|t| scale.contains(t.pos))
              .map(|t| (t.pos, t.label.clone()))
              .collect();
            boxes(&listed, scale, None)
          }
          FrameEdgeTicks::None | FrameEdgeTicks::Marks => Vec::new(),
        };
      }
    }
  } else if show_ticks {
    // A label at the crossing is dropped when the other axis runs past it
    // (decided in `extents`, which knows the plot size).
    let (sx, sy) = opts.axes;
    d.axis_ticks = (
      boxes(&x_ticks.majors, x, sy.then_some(origin.0)),
      boxes(&y_ticks.majors, y, sx.then_some(origin.1)),
    );
  }
  // A `Style[label, size]` label is set at its own size.
  let font_of = |t: &str| markup_font_size(t).unwrap_or(label_font);
  // A stacked-fraction label is a picture of its own size.
  let picture = crate::functions::graphics::axes_label_picture_size;
  let text_label = |t: &Option<String>| {
    t.as_ref().filter(|t| !t.is_empty()).map(|t| {
      picture(t).map_or_else(
        || {
          let size = font_of(t);
          block_height(label_lines(t), size) + stacked_script_room(t, size)
        },
        |(_, h)| h,
      )
    })
  };
  let label_length = |t: &Option<String>| {
    t.as_ref().filter(|t| !t.is_empty()).map_or(0.0, |t| {
      picture(t).map_or_else(|| label_width(t, font_of(t)), |(w, _)| w)
    })
  };
  d.frame_labels = [
    text_label(&opts.frame_label_bottom).map(|h| {
      if bottom_graphic_h > 0.0 {
        h + FRAME_LABEL_GAP + bottom_graphic_h
      } else {
        h
      }
    }),
    text_label(&opts.frame_label_left),
    text_label(&opts.frame_label_top),
    text_label(&opts.frame_label_right),
  ];
  d.frame_label_lengths = [
    label_length(&opts.frame_label_bottom),
    label_length(&opts.frame_label_left),
    label_length(&opts.frame_label_top),
    label_length(&opts.frame_label_right),
  ];
  // An upright side label (`RotateLabel -> False`) reaches its width away
  // from the edge and its height along it.
  if !opts.rotate_label {
    for edge in [1, 3] {
      if let Some(height) = d.frame_labels[edge] {
        d.frame_labels[edge] = Some(d.frame_label_lengths[edge]);
        d.frame_label_lengths[edge] = height;
      }
    }
  }
  // A `Rotate[label, θ]` label reaches as far as its turned box.
  crate::functions::plot::turn_frame_label_extents(
    &mut d.frame_labels,
    &mut d.frame_label_lengths,
    opts.frame_label_rotations,
  );
  if d.frame_labels[0].is_none() && bottom_graphic_h > 0.0 {
    d.frame_labels[0] = Some(bottom_graphic_h);
  }
  // A top label drawn as a picture needs its room above the frame too.
  if d.frame_labels[2].is_none() && top_graphic_h > 0.0 {
    d.frame_labels[2] = Some(top_graphic_h);
  }
  if !frame {
    d.frame_labels = [None; 4];
  }
  d.curve_labels = opts
    .plot_labels
    .iter()
    .flatten()
    .map(|l| label_width(l, label_font))
    .reduce(f64::max);
  d.side_labels =
    crate::functions::plot_curve_labels::side_room(&opts.curve_label_specs);
  if frame && show_ticks {
    for axis in &opts.extra_frame_axes {
      let width = axis
        .ticks
        .iter()
        .filter(|t| y.contains(t.pos) && !t.label.is_empty())
        .map(|t| tick_label_width(&t.label, tick_font))
        .fold(0.0, f64::max);
      d.extra_axes[usize::from(axis.edge == 3)].push(width);
    }
  }
  if let Some((lx, ly)) = &opts.axes_label
    && !frame
  {
    let measure = |t: &str| {
      // A stacked-fraction picture is typeset at `LABEL_FONT`.
      if let Some((w, h)) =
        crate::functions::graphics::axes_label_picture_size(t)
      {
        let k = label_font / LABEL_FONT;
        return Some((w * k, h * k));
      }
      // A `Style[label, size]` label is set (and so needs room) at its
      // own size, like a frame label.
      (!t.is_empty()).then(|| {
        let size = font_of(t);
        (label_width(t, size), block_height(label_lines(t), size))
      })
    };
    // A subscript on the y label's last line hangs below it, and the
    // label rises by that much above the axis (see `axes_label_svg_at`).
    let y_label = measure(ly).map(|(w, h)| {
      let sub =
        if crate::functions::graphics::axes_label_picture_size(ly).is_some() {
          0.0
        } else {
          crate::functions::plot::label_subscript_drop(ly, font_of(ly))
        };
      (w, h + sub)
    });
    d.axes_labels = (
      measure(lx).filter(|_| opts.axes.0),
      y_label.filter(|_| opts.axes.1),
    );
  }
  d
}

/// The image height, in whole points, for a plotting area `plot_h` tall
/// inside `pad`: Wolfram rounds the sum up.
pub(crate) fn image_height(plot_h: f64, pad: &Padding) -> f64 {
  let total = plot_h + pad.bottom + pad.above();
  // Tolerate sampling noise just above a whole number (a sampled ellipse
  // spans a hair more than its exact range).
  (total - 4e-3).ceil().max(1.0)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn tick_label_widths_follow_arial() {
    assert!((tick_label_width("100", 10.0) - 16.6846).abs() < 1e-3);
    assert!((tick_label_width("0.0010", 10.0) - 30.586).abs() < 1e-3);
    // A minus a little wider than Arial's U+2212.
    assert!((tick_label_width("-1.0", 10.0) - 20.204).abs() < 1e-3);
    // `10 000`: a thin space between the digit blocks.
    assert!((tick_label_width("10000", 10.0) - 29.199).abs() < 1e-3);
    // A label that already carries its digit-block separator measures the
    // same.
    assert!((tick_label_width("10\u{2009}000", 10.0) - 29.199).abs() < 1e-3);
    assert!((text_width("time", 10.0) - 18.892).abs() < 1e-3);
  }

  #[test]
  fn invisible_characters_take_no_room() {
    // `\[NoBreak]`, zero-width space, `\[InvisibleSpace]`,
    // `\[InvisibleComma]`.
    for c in ['\u{2060}', '\u{200B}', '\u{F360}', '\u{F765}'] {
      assert_eq!(char_width_em(c), 0.0, "{c:?}");
      assert_eq!(atkinson_width_em(c), 0.0, "{c:?}");
      assert_eq!(times_width_em(c), 0.0, "{c:?}");
      assert_eq!(display_char_units(c), 0.0, "{c:?}");
      let label = format!("a{c}b");
      assert_eq!(visible_chars(&label), ['a', 'b']);
      assert_eq!(size_weighted_char_count(&label, 10.0), 2.0);
    }
  }

  #[test]
  fn greek_letters_have_their_own_widths() {
    // Arial's widths, not the generic 1139/2048 em fallback.
    assert!((char_width_em('ω') - 1599.0 / 2048.0).abs() < 1e-9);
    assert!((char_width_em('ι') - 455.0 / 2048.0).abs() < 1e-9);
    assert!((char_width_em('Ω') - 1531.0 / 2048.0).abs() < 1e-9);
    assert!((char_width_em('π') - 1413.0 / 2048.0).abs() < 1e-9);
    // The unassigned code point between `Ρ` and `Σ` keeps the fallback.
    assert!((char_width_em('\u{03A2}') - 1139.0 / 2048.0).abs() < 1e-9);
    // The letters Atkinson Hyperlegible Next carries use its own widths;
    // the others fall back to Arial's.
    assert!((atkinson_width_em('π') - 0.586).abs() < 1e-9);
    assert!((atkinson_width_em('Δ') - 0.626).abs() < 1e-9);
    assert!((atkinson_width_em('ω') - 1599.0 / 2048.0).abs() < 1e-9);
  }

  #[test]
  fn exported_text_extent_scales_sized_tspans() {
    let base = exported_text_extent("km", 10.0).1;
    let scripted = exported_text_extent(
      "km<tspan baseline-shift=\"super\" font-size=\"70%\">-1</tspan>",
      10.0,
    )
    .1;
    let script = exported_text_extent("-1", 10.0).1;
    assert!((scripted - (base + 0.7 * script)).abs() < 1e-9);
    // Nested sizes compound; a plain `<tspan>` keeps its parent's size.
    let nested = exported_text_extent(
      "<tspan font-size=\"50%\">a<tspan>b<tspan font-size=\"50%\">c</tspan></tspan></tspan>",
      10.0,
    )
    .1;
    let a = exported_text_extent("a", 10.0).1;
    let b = exported_text_extent("b", 10.0).1;
    let c = exported_text_extent("c", 10.0).1;
    assert!((nested - (0.5 * a + 0.5 * b + 0.25 * c)).abs() < 1e-9);
    assert!((atkinson_width_em('\u{00B7}') - 0.240).abs() < 1e-9);
  }

  /// A private-use character takes the room of the glyph drawn in its
  /// place, in every face's advances.
  #[test]
  fn private_use_characters_measure_as_their_drawn_glyph() {
    for width_em in [char_width_em, atkinson_width_em, times_width_em] {
      for bar in ['\u{F603}', '\u{F604}'] {
        assert_eq!(width_em(bar), width_em('|'));
      }
      assert_eq!(width_em('\u{F522}'), width_em('\u{2192}')); // \[Rule]
      assert_eq!(width_em('\u{F7B5}'), width_em('\u{211D}')); // ℝ
      assert_eq!(width_em('\u{F360}'), 0.0); // \[InvisibleSpace]
      // Without a stand-in the generic advance is kept.
      assert_eq!(width_em('\u{E000}'), width_em('\u{00E9}'));
    }
    assert!(atkinson_has_glyph('\u{F603}'));
    assert!(!atkinson_has_glyph('\u{F522}'));
  }

  #[test]
  fn greek_letters_use_their_own_advances() {
    // `ω` sets wider than `w`, `ι` as narrow as `i`, and capitals that
    // share a Latin shape share its width.
    assert!(char_width_em('\u{03C9}') > char_width_em('w'));
    assert!((char_width_em('\u{03B9}') - char_width_em('i')).abs() < 1e-9);
    assert!((char_width_em('\u{0391}') - char_width_em('A')).abs() < 1e-9);
    assert!((char_width_em('\u{039F}') - char_width_em('O')).abs() < 1e-9);
    // Every Greek letter has an advance of its own.
    for c in ('\u{03B1}'..='\u{03C9}').chain('\u{0391}'..='\u{03A9}') {
      assert!(char_width_em(c) > 0.2, "{c}");
    }
    // The embedded face draws `π` itself, at its own advance; a letter it
    // lacks is measured with the fallback's.
    assert!((atkinson_width_em('\u{03C0}') - 0.586).abs() < 1e-9);
    assert!(
      (atkinson_width_em('\u{03C9}') - char_width_em('\u{03C9}')).abs() < 1e-9
    );
  }

  #[test]
  fn labels_running_off_the_canvas_are_pulled_back_in() {
    // `0.08` right-aligned 19.5 pt from the left edge: Arial's width, but
    // Atkinson's ink reaches 20.61 pt left of the anchor.
    let svg = "<svg viewBox=\"0 0 400 200\"><text x=\"19.5\" y=\"9\" \
               text-anchor=\"end\" font-size=\"10\">0.08</text></svg>";
    let out = keep_text_in_view(svg);
    assert!(out.contains("x=\"20.6\""), "{out}");
    // The column of y labels moves together, so it stays right-aligned.
    let svg = "<svg viewBox=\"0 0 400 200\"><text x=\"19.5\" y=\"9\" \
               text-anchor=\"end\" font-size=\"10\">0.08</text><text \
               x=\"19.5\" y=\"29\" text-anchor=\"end\" font-size=\"10\">\
               0.10</text></svg>";
    let out = keep_text_in_view(svg);
    assert_eq!(out.matches("x=\"20.6\"").count(), 2, "{out}");
    // Bold digits are wider still, so a bold label moves further.
    let svg = "<svg viewBox=\"0 0 400 200\"><text x=\"19.5\" y=\"9\" \
               text-anchor=\"end\" font-size=\"10\" font-weight=\"bold\">\
               0.08</text></svg>";
    let out = keep_text_in_view(svg);
    assert!(out.contains("x=\"21.7\""), "{out}");
    // A centered label overhanging the right edge moves left.
    let svg = "<svg viewBox=\"0 0 400 200\"><text x=\"398\" y=\"9\" \
               text-anchor=\"middle\" font-size=\"10\">100</text></svg>";
    let out = keep_text_in_view(svg);
    assert!(out.contains("x=\"391.5\""), "{out}");
    // One centered on the edge itself is cut off there in Wolfram as well:
    // it keeps Arial's overhang and only gives back the extra width.
    let svg = "<svg viewBox=\"0 0 400 200\"><text x=\"400\" y=\"9\" \
               text-anchor=\"middle\" font-size=\"10\" \
               data-cut-off=\"edge\">100</text><text x=\"0\" y=\"9\" \
               text-anchor=\"middle\" font-size=\"10\" \
               data-cut-off=\"edge\">100</text><text x=\"398\" y=\"9\" \
               text-anchor=\"middle\" font-size=\"10\">100</text></svg>";
    let out = keep_text_in_view(svg);
    assert!(out.contains("x=\"399.8\""), "{out}");
    // A label without that mark (a tick label) is still kept whole.
    assert!(out.contains("x=\"391.5\""), "{out}");
    // On the left the blank before the first glyph's ink covers the extra
    // width, so that label stays where it is.
    assert!(out.contains("x=\"0\""), "{out}");
    // A label anchored off the canvas (a `Text` placed outside an explicit
    // `PlotRange`) stays out of view instead of being pinned to the edge.
    let svg = "<svg viewBox=\"0 0 400 200\"><text x=\"-114\" y=\"9\" \
               text-anchor=\"middle\" font-size=\"20\">A</text><text \
               x=\"420\" y=\"9\" text-anchor=\"middle\" font-size=\"20\">\
               B</text></svg>";
    assert!(matches!(
      keep_text_in_view(svg),
      std::borrow::Cow::Borrowed(_)
    ));
    // Labels already inside, and labels in a transformed group, stay.
    let svg = "<svg viewBox=\"0 0 400 200\"><text x=\"30\" \
               text-anchor=\"end\" font-size=\"10\">0.08</text>\
               <g transform=\"translate(50,0)\"><text x=\"1\" \
               text-anchor=\"end\" font-size=\"10\">0.08</text></g></svg>";
    assert!(matches!(
      keep_text_in_view(svg),
      std::borrow::Cow::Borrowed(_)
    ));
    // Nor do labels of a nested `<svg>` (a cell of a list of graphics),
    // which lie in that cell's own, wider coordinates.
    let svg = "<svg viewBox=\"0 0 389 101\"><svg x=\"7.8\" width=\"180\" \
               viewBox=\"0 0 1800 1010\"><text x=\"1684.7\" \
               text-anchor=\"middle\" font-size=\"100\">6</text></svg></svg>";
    assert!(matches!(
      keep_text_in_view(svg),
      std::borrow::Cow::Borrowed(_)
    ));
  }

  fn frame_sin() -> Decorations {
    // Plot[Sin[x], {x, 0, 10}, Frame -> True]: ticks 0..10 by 2 on x,
    // -1..1 by 0.5 on y, ranges padded by 1/50 (x) and 1/20 (y) of the
    // padded span on each side.
    let lh = line_height(TICK_FONT);
    let x = (0..=5)
      .map(|i| LabelBox {
        frac: (1.0 + 48.0 * i as f64 / 5.0) / 50.0,
        width: tick_label_width(&(2 * i).to_string(), TICK_FONT),
        height: lh,
        at_crossing: false,
      })
      .collect();
    let y = ["-1.0", "-0.5", "0.0", "0.5", "1.0"]
      .iter()
      .enumerate()
      .map(|(i, l)| LabelBox {
        frac: (1.0 + 18.0 * i as f64 / 4.0) / 20.0,
        width: tick_label_width(l, TICK_FONT),
        height: lh,
        at_crossing: false,
      })
      .collect();
    Decorations {
      frame: true,
      frame_ticks: [x, y, Vec::new(), Vec::new()],
      ..Default::default()
    }
  }

  #[test]
  fn framed_plot_padding_matches_wolfram() {
    let ar = 1.0 / f64::midpoint(1.0, 5f64.sqrt());
    let pad = frame_sin().solve(360.0, |w, _| w * ar);
    // AbsoluteOptions[…, ImagePadding] in WL 15.
    assert!((pad.left - 23.204).abs() < 1e-3, "{pad:?}");
    assert!((pad.right - 1.5).abs() < 1e-9);
    assert!((pad.bottom - 15.172).abs() < 1e-3);
    assert!((pad.top - 0.5).abs() < 1e-9);
    let w = 360.0 - pad.left - pad.right;
    assert_eq!(image_height(w * ar, &pad), 223.0);
  }

  #[test]
  fn frame_label_longer_than_its_edge_overhangs_both_ends() {
    // A left `FrameLabel` 110 pt long on a frame 80 pt tall reaches 15 pt
    // past the frame's top and bottom; the right `FrameLabel` the same on
    // a frame half as wide as a long bottom label.
    let mut d = frame_sin();
    d.frame_labels[1] = Some(line_height(LABEL_FONT));
    d.frame_label_lengths[1] = 110.0;
    let e = d.extents(200.0, 80.0);
    assert!((e[3] - 15.0).abs() < 1e-9, "{e:?}");
    assert!(e[2] >= 15.0, "{e:?}");
    d.frame_labels[0] = Some(line_height(LABEL_FONT));
    d.frame_label_lengths[0] = 300.0;
    let e = d.extents(200.0, 80.0);
    assert!((e[0] - 50.0).abs() < 1e-9, "{e:?}");
    assert!((e[1] - 50.0).abs() < 1e-9, "{e:?}");
    // A label shorter than its edge adds nothing along it.
    let mut short = frame_sin();
    short.frame_labels[1] = Some(line_height(LABEL_FONT));
    short.frame_label_lengths[1] = 40.0;
    assert_eq!(
      short.extents(200.0, 80.0)[3],
      frame_sin().extents(200.0, 80.0)[3]
    );
  }

  #[test]
  fn markup_font_size_reads_the_largest_tspan_size() {
    assert_eq!(
      markup_font_size("<tspan font-size=\"12\">force</tspan>"),
      Some(12.0)
    );
    assert_eq!(markup_font_size("plain"), None);
  }

  #[test]
  fn small_frame_pads_for_overhanging_end_labels() {
    let ar = 1.0 / f64::midpoint(1.0, 5f64.sqrt());
    let pad = frame_sin().solve(180.0, |w, _| w * ar);
    assert!((pad.right - 3.496).abs() < 2e-3, "{pad:?}");
    assert!((pad.top - 0.849).abs() < 2e-3, "{pad:?}");
  }
}
