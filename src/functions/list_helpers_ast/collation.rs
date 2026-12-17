//! The canonical order of strings (and symbol names).
//!
//! Wolfram ranks the digits, the letters and the characters it has names for
//! in an order of their own, listed in `collation.txt`: one line for each
//! group of characters that only tie-breaks tell apart (a letter with its
//! accented and capital forms). Punctuation and all characters that are not
//! listed come before them and only count when two strings otherwise agree.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::LazyLock;

/// The punctuation characters in their order; all others that are not in
/// `collation.txt` follow by code point.
const PUNCTUATION: &str = "!@#%^&*()_-+=~`{[}]|\\<>.,;\"?'/: ";

/// Where a character belongs.
#[derive(Clone, Copy)]
struct Place {
  /// Its group, for a listed character.
  group: Option<u32>,
  /// Its place in the order of all characters.
  rank: u32,
}

const UNLISTED: u32 = 0x1_0000;
const LISTED: u32 = 0x100_0000;

static LISTED_PLACES: LazyLock<HashMap<char, Place>> = LazyLock::new(|| {
  let mut places = HashMap::new();
  let mut rank = LISTED;
  for (group, line) in (0..).zip(include_str!("collation.txt").lines()) {
    for c in line.chars() {
      let place = Place {
        group: Some(group),
        rank,
      };
      places.insert(c, place);
      rank += 1;
    }
  }
  places
});

static ASCII_PLACES: LazyLock<[Place; 128]> =
  LazyLock::new(|| std::array::from_fn(|c| find_place(c as u8 as char)));

fn find_place(c: char) -> Place {
  if let Some(place) = LISTED_PLACES.get(&c) {
    return *place;
  }
  // The control characters come right before the space.
  let rank = if c <= ' ' {
    PUNCTUATION.len() as u32 + c as u32
  } else {
    PUNCTUATION
      .find(c)
      .map_or(UNLISTED + c as u32, |position| position as u32)
  };
  Place { group: None, rank }
}

fn place(c: char) -> Place {
  if c.is_ascii() {
    ASCII_PLACES[c as usize]
  } else {
    find_place(c)
  }
}

/// `Order[a, b]` of two strings: 1 if `a` comes first, -1 if `b` does.
pub fn wolfram_string_order(a: &str, b: &str) -> i64 {
  match wolfram_string_cmp(a, b) {
    Ordering::Less => 1,
    Ordering::Equal => 0,
    Ordering::Greater => -1,
  }
}

/// The canonical order of two strings.
pub fn wolfram_string_cmp(a: &str, b: &str) -> Ordering {
  // Ordering compares a string with itself often (a head against the same
  // head), so skip the walk.
  if a == b {
    return Ordering::Equal;
  }
  letters(a)
    .cmp(letters(b))
    .then_with(|| punctuation(a).cmp(punctuation(b)))
    .then_with(|| ranks(a).cmp(ranks(b)))
}

/// The canonical order of two symbols: by name, then by context.
pub fn wolfram_symbol_cmp(a: &str, b: &str) -> Ordering {
  let split = |s: &str| -> (usize, bool) {
    s.rfind('`').map_or((0, false), |i| (i + 1, true))
  };
  let ((start_a, qualified_a), (start_b, qualified_b)) = (split(a), split(b));
  if !qualified_a && !qualified_b {
    return wolfram_string_cmp(a, b);
  }
  // An unqualified symbol is in the current context.
  let context = |s: &str, start: usize| {
    if start == 0 {
      crate::current_context()
    } else {
      s[..start].to_string()
    }
  };
  wolfram_string_cmp(&a[start_a..], &b[start_b..]).then_with(|| {
    wolfram_string_cmp(&context(a, start_a), &context(b, start_b))
  })
}

/// The groups of the listed characters, the others left out.
fn letters(s: &str) -> impl Iterator<Item = u32> {
  s.chars().filter_map(|c| place(c).group)
}

/// The other characters at their positions between the listed ones.
fn punctuation(s: &str) -> impl Iterator<Item = u32> {
  s.chars().map(|c| match place(c) {
    Place { group: None, rank } => rank,
    _ => u32::MAX,
  })
}

fn ranks(s: &str) -> impl Iterator<Item = u32> {
  s.chars().map(|c| place(c).rank)
}
