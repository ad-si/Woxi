//! Simple syntax highlighter for Wolfram Language.

use iced::advanced::text::highlighter::{self, Highlighter};
use iced::{Color, Font, Theme};
use std::ops::Range;

#[derive(Debug, Clone, PartialEq)]
pub struct WolframSettings {
  pub enabled: bool,
}

#[derive(Debug, Clone, Copy)]
pub enum WolframHighlight {
  Comment,
  String,
  Number,
  Function,
  Keyword,
  Operator,
  Pattern,
  Normal,
}

pub struct WolframHighlighter {
  enabled: bool,
  current_line: usize,
  /// The state each line starts in (`line_states[n]` for line `n`), so a
  /// comment or string spanning several lines stays highlighted as one.
  line_states: Vec<LineState>,
}

/// Where a line starts: inside `depth` nested `(* … *)` comments, or inside
/// a string literal that an earlier line opened.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LineState {
  pub comment_depth: usize,
  pub in_string: bool,
}

impl Highlighter for WolframHighlighter {
  type Settings = WolframSettings;
  type Highlight = WolframHighlight;
  type Iterator<'a> = std::vec::IntoIter<(Range<usize>, WolframHighlight)>;

  fn new(settings: &Self::Settings) -> Self {
    WolframHighlighter {
      enabled: settings.enabled,
      current_line: 0,
      line_states: vec![LineState::default()],
    }
  }

  fn update(&mut self, new_settings: &Self::Settings) {
    self.enabled = new_settings.enabled;
    self.change_line(0);
  }

  fn change_line(&mut self, line: usize) {
    // The lines from `line` on are highlighted again, from the state the
    // line before them left.
    self.current_line = self.current_line.min(line);
    self.line_states.truncate(self.current_line + 1);
  }

  fn highlight_line(&mut self, line: &str) -> Self::Iterator<'_> {
    let start = self
      .line_states
      .get(self.current_line)
      .copied()
      .unwrap_or_default();
    let (tokens, end) = tokenize_line_from(line, start);
    self.current_line += 1;
    self.line_states.truncate(self.current_line);
    self.line_states.push(end);
    if !self.enabled {
      return Vec::new().into_iter();
    }
    tokens.into_iter()
  }

  fn current_line(&self) -> usize {
    self.current_line
  }
}

pub fn format_highlight(
  highlight: &WolframHighlight,
  theme: &Theme,
) -> highlighter::Format<Font> {
  highlighter::Format {
    color: highlight_color(*highlight, !matches!(theme, Theme::Light)),
    font: None,
  }
}

/// The color code of the given kind is drawn in, `None` for the editor's
/// default text color.
pub fn highlight_color(
  highlight: WolframHighlight,
  is_dark: bool,
) -> Option<Color> {
  Some(match highlight {
    WolframHighlight::Normal => return None,
    // The comment gray reads well on both themes.
    WolframHighlight::Comment => Color::from_rgb(0.42, 0.45, 0.49),
    WolframHighlight::String => {
      if is_dark {
        Color::from_rgb(0.60, 0.76, 0.47)
      } else {
        Color::from_rgb(0.31, 0.63, 0.31)
      }
    }
    WolframHighlight::Number => {
      if is_dark {
        Color::from_rgb(0.82, 0.60, 0.40)
      } else {
        Color::from_rgb(0.60, 0.41, 0.00)
      }
    }
    WolframHighlight::Function => {
      if is_dark {
        Color::from_rgb(0.38, 0.69, 0.94)
      } else {
        Color::from_rgb(0.25, 0.47, 0.95)
      }
    }
    WolframHighlight::Keyword => {
      if is_dark {
        Color::from_rgb(0.78, 0.47, 0.87)
      } else {
        Color::from_rgb(0.65, 0.15, 0.64)
      }
    }
    WolframHighlight::Operator => {
      if is_dark {
        Color::from_rgb(0.34, 0.71, 0.76)
      } else {
        Color::from_rgb(0.00, 0.52, 0.74)
      }
    }
    WolframHighlight::Pattern => {
      if is_dark {
        Color::from_rgb(0.88, 0.42, 0.46)
      } else {
        Color::from_rgb(0.89, 0.34, 0.29)
      }
    }
  })
}

fn is_keyword(word: &str) -> bool {
  matches!(
    word,
    "True"
      | "False"
      | "None"
      | "Null"
      | "All"
      | "Infinity"
      | "Pi"
      | "E"
      | "I"
      | "Return"
      | "Break"
      | "Continue"
      | "Throw"
      | "Catch"
      | "Module"
      | "Block"
      | "With"
      | "If"
      | "Which"
      | "Switch"
      | "Do"
      | "For"
      | "While"
      | "Table"
      | "Function"
      | "Set"
      | "SetDelayed"
      | "Rule"
      | "RuleDelayed"
      | "Map"
      | "Apply"
      | "Select"
      | "CompoundExpression"
  )
}

/// The end of the comment starting at `i` that is `depth` levels deep, and
/// the depth left at the end of the line when it does not close there.
fn scan_comment(
  bytes: &[u8],
  mut i: usize,
  mut depth: usize,
) -> (usize, usize) {
  while i < bytes.len() && depth > 0 {
    if bytes[i] == b'(' && bytes.get(i + 1) == Some(&b'*') {
      depth += 1;
      i += 2;
    } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b')') {
      depth -= 1;
      i += 2;
    } else {
      i += 1;
    }
  }
  (i, depth)
}

/// The end of the string literal whose body starts at `i`, and whether it
/// is still open at the end of the line.
fn scan_string(bytes: &[u8], mut i: usize) -> (usize, bool) {
  while i < bytes.len() {
    if bytes[i] == b'\\' && i + 1 < bytes.len() {
      i += 2;
      continue;
    }
    if bytes[i] == b'"' {
      return (i + 1, false);
    }
    i += 1;
  }
  (i, true)
}

/// Highlight `line`, which starts in `state` (inside a comment or string an
/// earlier line opened), and return the state the next line starts in.
pub fn tokenize_line_from(
  line: &str,
  state: LineState,
) -> (Vec<(Range<usize>, WolframHighlight)>, LineState) {
  let mut tokens = Vec::new();
  let bytes = line.as_bytes();
  let mut i = 0;
  let mut end_state = LineState::default();

  if state.comment_depth > 0 {
    let (end, depth) = scan_comment(bytes, 0, state.comment_depth);
    if end > 0 {
      tokens.push((0..end, WolframHighlight::Comment));
    }
    i = end;
    end_state.comment_depth = depth;
  } else if state.in_string {
    let (end, open) = scan_string(bytes, 0);
    if end > 0 {
      tokens.push((0..end, WolframHighlight::String));
    }
    i = end;
    end_state.in_string = open;
  }

  while i < bytes.len() {
    // Skip non-ASCII
    if bytes[i] >= 128 {
      i += 1;
      while i < bytes.len() && bytes[i] & 0xC0 == 0x80 {
        i += 1;
      }
      continue;
    }

    let start = i;
    let c = bytes[i] as char;

    // Whitespace
    if c.is_ascii_whitespace() {
      i += 1;
      continue;
    }

    // Comment: (* ... *)
    // Comments nest, and may go on over the next lines.
    if c == '(' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
      let (end, depth) = scan_comment(bytes, i + 2, 1);
      i = end;
      end_state.comment_depth = depth;
      tokens.push((start..i, WolframHighlight::Comment));
      continue;
    }

    // String: "...", which may go on over the next lines.
    if c == '"' {
      let (end, open) = scan_string(bytes, i + 1);
      i = end;
      end_state.in_string = open;
      tokens.push((start..i, WolframHighlight::String));
      continue;
    }

    // Number
    if c.is_ascii_digit() {
      while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
        i += 1;
      }
      tokens.push((start..i, WolframHighlight::Number));
      continue;
    }

    // Identifier
    if c.is_ascii_alphabetic() || c == '$' {
      while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'$')
      {
        i += 1;
      }
      let word = &line[start..i];
      let next_is_bracket = i < bytes.len() && bytes[i] == b'[';

      let highlight = if is_keyword(word) {
        WolframHighlight::Keyword
      } else if next_is_bracket || bytes[start].is_ascii_uppercase() {
        WolframHighlight::Function
      } else {
        WolframHighlight::Normal
      };

      tokens.push((start..i, highlight));
      continue;
    }

    // Pattern: _, __, ___, _Head
    if c == '_' {
      while i < bytes.len() && bytes[i] == b'_' {
        i += 1;
      }
      while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'$')
      {
        i += 1;
      }
      tokens.push((start..i, WolframHighlight::Pattern));
      continue;
    }

    // Slot: #, ##, #1
    if c == '#' {
      i += 1;
      while i < bytes.len() && (bytes[i] == b'#' || bytes[i].is_ascii_digit()) {
        i += 1;
      }
      tokens.push((start..i, WolframHighlight::Pattern));
      continue;
    }

    // Operators
    if "+-*/^@~!<>=&|;:,.?%".contains(c) {
      i += 1;
      while i < bytes.len() && "=>&|:->".contains(bytes[i] as char) {
        i += 1;
      }
      tokens.push((start..i, WolframHighlight::Operator));
      continue;
    }

    // Everything else (brackets, etc.)
    i += 1;
  }

  (tokens, end_state)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn kinds(
    tokens: &[(Range<usize>, WolframHighlight)],
    line: &str,
  ) -> Vec<(String, &'static str)> {
    tokens
      .iter()
      .map(|(r, k)| {
        let kind = match k {
          WolframHighlight::Comment => "comment",
          WolframHighlight::String => "string",
          WolframHighlight::Number => "number",
          WolframHighlight::Function => "function",
          WolframHighlight::Keyword => "keyword",
          WolframHighlight::Operator => "operator",
          WolframHighlight::Pattern => "pattern",
          WolframHighlight::Normal => "normal",
        };
        (line[r.clone()].to_string(), kind)
      })
      .collect()
  }

  /// Highlight `lines` the way the editor does, one after the other.
  fn highlight_all(text: &str) -> Vec<Vec<(String, &'static str)>> {
    let mut h = WolframHighlighter::new(&WolframSettings { enabled: true });
    text
      .lines()
      .map(|line| {
        let tokens: Vec<_> = h.highlight_line(line).collect();
        kinds(&tokens, line)
      })
      .collect()
  }

  /// A `(* … *)` comment spanning several lines stays a comment on every
  /// line, instead of the lines after its first reading as code.
  #[test]
  fn multi_line_comment_stays_a_comment() {
    let lines = highlight_all("(*\nIf the flag is set,\nstep on. *)\nf[x]");
    assert_eq!(lines[0], [("(*".to_string(), "comment")]);
    assert_eq!(lines[1], [("If the flag is set,".to_string(), "comment")]);
    assert_eq!(lines[2], [("step on. *)".to_string(), "comment")]);
    assert_eq!(lines[3][0], ("f".to_string(), "function"));
  }

  /// Comments nest: the first `*)` closes only the inner comment.
  #[test]
  fn nested_comment_closes_at_the_matching_end() {
    let line = "(* a (* b *) c *) x";
    let (tokens, end) = tokenize_line_from(line, LineState::default());
    assert_eq!(
      kinds(&tokens, line),
      [
        ("(* a (* b *) c *)".to_string(), "comment"),
        ("x".to_string(), "normal")
      ]
    );
    assert_eq!(end, LineState::default());
    let lines = highlight_all("(* a (* b *)\nc *) y");
    assert_eq!(
      lines[1],
      [("c *)".to_string(), "comment"), ("y".to_string(), "normal")]
    );
  }

  /// A string literal spanning lines stays a string up to its closing quote.
  #[test]
  fn multi_line_string_stays_a_string() {
    let lines = highlight_all("s = \"one\ntwo (* no comment\nthree\"; If");
    assert_eq!(lines[1], [("two (* no comment".to_string(), "string")]);
    assert_eq!(
      lines[2],
      [
        ("three\"".to_string(), "string"),
        (";".to_string(), "operator"),
        ("If".to_string(), "keyword")
      ]
    );
  }

  /// Editing a line re-highlights the lines after it from the new state:
  /// closing a comment on an earlier line turns the later lines back into
  /// code.
  #[test]
  fn change_line_rehighlights_from_the_edited_state() {
    let mut h = WolframHighlighter::new(&WolframSettings { enabled: true });
    for line in ["(* open", "x"] {
      let _ = h.highlight_line(line).count();
    }
    h.change_line(0);
    let _ = h.highlight_line("(* closed *)").count();
    let tokens: Vec<_> = h.highlight_line("x").collect();
    assert_eq!(kinds(&tokens, "x"), [("x".to_string(), "normal")]);
  }
}
