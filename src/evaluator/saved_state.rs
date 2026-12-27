//! The files `DumpSave` writes and `Get` reads back: the definitions of some
//! symbols as Woxi keeps them in memory. Reading one parses nothing and
//! compares no rules, which is what makes loading a large package from such
//! a file fast.
//!
//! The layout follows Woxi's own data structures, so only the version that
//! wrote a file can read it — like Wolfram's `.mx` files, they are a cache
//! and not a format to exchange data in.
// Nothing is saved where there are no files.
#![cfg_attr(target_arch = "wasm32", allow(dead_code))]

use super::contexts;
use super::symbol_values::{
  SymbolValues, install_symbol_values, symbol_values,
};
use crate::StoredValue;
use crate::syntax::{
  BinaryOperator, ComparisonOp, Expr, ImageType, UnaryOperator,
};
use num_bigint::BigInt;
use std::collections::HashMap;
use std::hash::Hasher;
use std::rc::Rc;

/// What every file starts with, followed by the version that wrote it.
const MAGIC: &[u8] = b"(*This is a Woxi binary dump file. \
It can be loaded with Get.*)\n";

/// Raise whenever the encoding or one of the encoded types changes.
const FORMAT: u32 = 1;

/// The bytes written so far. Every name is written once, and referred to by
/// its number afterwards.
#[derive(Default)]
pub(crate) struct Writer {
  bytes: Vec<u8>,
  names: HashMap<String, usize>,
}

/// What is left to read. Reading anything gives `None` at the end of the
/// data or where it makes no sense.
pub(crate) struct Reader<'a> {
  bytes: &'a [u8],
  names: Vec<String>,
}

impl Writer {
  fn number(&mut self, mut n: u128) {
    while n >= 0x80 {
      self.bytes.push((n as u8) | 0x80);
      n >>= 7;
    }
    self.bytes.push(n as u8);
  }

  fn raw(&mut self, bytes: &[u8]) {
    self.number(bytes.len() as u128);
    self.bytes.extend_from_slice(bytes);
  }
}

impl<'a> Reader<'a> {
  fn byte(&mut self) -> Option<u8> {
    let (first, rest) = self.bytes.split_first()?;
    self.bytes = rest;
    Some(*first)
  }

  fn number(&mut self) -> Option<u128> {
    let mut n = 0;
    for shift in (0..128).step_by(7) {
      let byte = self.byte()?;
      n |= u128::from(byte & 0x7f) << shift;
      if byte < 0x80 {
        return Some(n);
      }
    }
    None
  }

  fn raw(&mut self) -> Option<&'a [u8]> {
    let length = usize::try_from(self.number()?).ok()?;
    let (bytes, rest) = self.bytes.split_at_checked(length)?;
    self.bytes = rest;
    Some(bytes)
  }
}

/// A value that can be written to a state file and read back.
pub(crate) trait Saved: Sized {
  fn write(&self, out: &mut Writer);
  fn read(from: &mut Reader) -> Option<Self>;
}

macro_rules! saved_unsigned {
  ($($type:ty),*) => {$(
    impl Saved for $type {
      fn write(&self, out: &mut Writer) {
        out.number(*self as u128);
      }
      fn read(from: &mut Reader) -> Option<Self> {
        from.number()?.try_into().ok()
      }
    }
  )*};
}
saved_unsigned!(u8, u32, u64, usize);

impl Saved for bool {
  fn write(&self, out: &mut Writer) {
    out.bytes.push(u8::from(*self));
  }
  fn read(from: &mut Reader) -> Option<Self> {
    match from.byte()? {
      0 => Some(false),
      1 => Some(true),
      _ => None,
    }
  }
}

impl Saved for i128 {
  fn write(&self, out: &mut Writer) {
    // Small numbers of either sign take few bytes.
    out.number(((self << 1) ^ (self >> 127)) as u128);
  }
  fn read(from: &mut Reader) -> Option<Self> {
    let n = from.number()?;
    Some((n >> 1) as Self ^ -((n & 1) as Self))
  }
}

impl Saved for f64 {
  fn write(&self, out: &mut Writer) {
    out.bytes.extend_from_slice(&self.to_bits().to_le_bytes());
  }
  fn read(from: &mut Reader) -> Option<Self> {
    let (bytes, rest) = from.bytes.split_first_chunk::<8>()?;
    from.bytes = rest;
    Some(Self::from_bits(u64::from_le_bytes(*bytes)))
  }
}

impl Saved for BigInt {
  fn write(&self, out: &mut Writer) {
    out.raw(&self.to_signed_bytes_le());
  }
  fn read(from: &mut Reader) -> Option<Self> {
    Some(Self::from_signed_bytes_le(from.raw()?))
  }
}

impl Saved for String {
  fn write(&self, out: &mut Writer) {
    if let Some(&number) = out.names.get(self) {
      out.number(number as u128 + 1);
      return;
    }
    out.number(0);
    out.raw(self.as_bytes());
    out.names.insert(self.clone(), out.names.len());
  }
  fn read(from: &mut Reader) -> Option<Self> {
    let number = usize::try_from(from.number()?).ok()?;
    if number > 0 {
      return from.names.get(number - 1).cloned();
    }
    let name = Self::from_utf8(from.raw()?.to_vec()).ok()?;
    from.names.push(name.clone());
    Some(name)
  }
}

impl<T: Saved> Saved for Option<T> {
  fn write(&self, out: &mut Writer) {
    self.is_some().write(out);
    if let Some(value) = self {
      value.write(out);
    }
  }
  fn read(from: &mut Reader) -> Option<Self> {
    Some(if bool::read(from)? {
      Some(T::read(from)?)
    } else {
      None
    })
  }
}

impl Saved for crate::evaluator::assignment::SubValueRules {
  fn write(&self, out: &mut Writer) {
    (**self).write(out);
  }
  fn read(from: &mut Reader) -> Option<Self> {
    Vec::read(from).map(Self::from)
  }
}

impl<T: Saved> Saved for Vec<T> {
  fn write(&self, out: &mut Writer) {
    self.len().write(out);
    for item in self {
      item.write(out);
    }
  }
  fn read(from: &mut Reader) -> Option<Self> {
    let length = usize::read(from)?;
    // Every item takes a byte at least.
    if length > from.bytes.len() {
      return None;
    }
    (0..length).map(|_| T::read(from)).collect()
  }
}

impl<T: Saved> Saved for HashMap<String, T> {
  fn write(&self, out: &mut Writer) {
    self.len().write(out);
    let mut entries: Vec<_> = self.iter().collect();
    entries.sort_by_key(|(key, _)| *key);
    for (key, value) in entries {
      key.write(out);
      value.write(out);
    }
  }
  fn read(from: &mut Reader) -> Option<Self> {
    Vec::<(String, T)>::read(from).map(|entries| entries.into_iter().collect())
  }
}

macro_rules! saved_pointer {
  ($($pointer:ident),*) => {$(
    impl<T: Saved> Saved for $pointer<T> {
      fn write(&self, out: &mut Writer) {
        T::write(self, out);
      }
      fn read(from: &mut Reader) -> Option<Self> {
        T::read(from).map(Self::new)
      }
    }
  )*};
}
saved_pointer!(Box, Rc);

impl Saved for Rc<[u64]> {
  fn write(&self, out: &mut Writer) {
    self.to_vec().write(out);
  }
  fn read(from: &mut Reader) -> Option<Self> {
    Vec::read(from).map(Self::from)
  }
}

macro_rules! saved_tuple {
  ($($name:ident),*) => {
    impl<$($name: Saved),*> Saved for ($($name,)*) {
      #[allow(non_snake_case)]
      fn write(&self, out: &mut Writer) {
        let ($($name,)*) = self;
        $($name.write(out);)*
      }
      fn read(from: &mut Reader) -> Option<Self> {
        Some(($($name::read(from)?,)*))
      }
    }
  };
}
saved_tuple!(A, B);
saved_tuple!(A, B, C);
saved_tuple!(A, B, C, D);
saved_tuple!(A, B, C, D, E, F);
saved_tuple!(A, B, C, D, E, F, G, H, I);

/// Implements [`Saved`] for a struct, field by field.
macro_rules! saved_struct {
  ($type:ty { $($field:ident),* $(,)? }) => {
    impl $crate::evaluator::saved_state::Saved for $type {
      fn write(&self, out: &mut $crate::evaluator::saved_state::Writer) {
        $($crate::evaluator::saved_state::Saved::write(&self.$field, out);)*
      }
      fn read(
        from: &mut $crate::evaluator::saved_state::Reader,
      ) -> Option<Self> {
        Some(Self {
          $($field: $crate::evaluator::saved_state::Saved::read(from)?,)*
        })
      }
    }
  };
}
pub(crate) use saved_struct;

/// Implements [`Saved`] for an enum without fields.
macro_rules! saved_choice {
  ($type:ident { $($number:literal $variant:ident),* $(,)? }) => {
    impl Saved for $type {
      fn write(&self, out: &mut Writer) {
        out.bytes.push(match self {
          $(Self::$variant => $number,)*
        });
      }
      fn read(from: &mut Reader) -> Option<Self> {
        match from.byte()? {
          $($number => Some(Self::$variant),)*
          _ => None,
        }
      }
    }
  };
}
saved_choice!(UnaryOperator { 0 Minus, 1 Not });
saved_choice!(BinaryOperator {
  0 Plus,
  1 Minus,
  2 Times,
  3 Divide,
  4 Power,
  5 And,
  6 Or,
  7 StringJoin,
  8 Alternatives,
});
saved_choice!(ComparisonOp {
  0 Equal,
  1 NotEqual,
  2 Less,
  3 LessEqual,
  4 Greater,
  5 GreaterEqual,
  6 SameQ,
  7 UnsameQ,
});
saved_choice!(ImageType { 0 Bit, 1 Byte, 2 Bit16, 3 Real32, 4 Real64 });

impl Saved for crate::ExprList {
  fn write(&self, out: &mut Writer) {
    self.len().write(out);
    for item in self {
      item.write(out);
    }
  }
  fn read(from: &mut Reader) -> Option<Self> {
    Vec::read(from).map(Self::from)
  }
}

/// The names `Expr::Image` uses for color spaces.
const COLOR_SPACES: [&str; 9] = [
  "Automatic",
  "Grayscale",
  "RGB",
  "HSB",
  "CMYK",
  "XYZ",
  "LAB",
  "LUV",
  "LCH",
];

/// Implements [`Saved`] for the variants of `Expr` that are just a list of
/// saved values. The others are spelled out.
macro_rules! saved_expr {
  (
    tuples { $($t_number:literal $t_variant:ident ( $($t_field:ident),* )),* $(,)? }
    structs { $($s_number:literal $s_variant:ident { $($s_field:ident),* }),* $(,)? }
  ) => {
    fn write_expr(expr: &Expr, out: &mut Writer) {
      match expr {
        $(Expr::$t_variant($($t_field),*) => {
          out.bytes.push($t_number);
          $($t_field.write(out);)*
        })*
        $(Expr::$s_variant { $($s_field),* } => {
          out.bytes.push($s_number);
          $($s_field.write(out);)*
        })*
        Expr::Image {
          width,
          height,
          channels,
          data,
          image_type,
          color_space,
          display_size,
        } => {
          out.bytes.push(IMAGE);
          (*width, *height).write(out);
          channels.write(out);
          Vec::write(data, out);
          image_type.write(out);
          color_space
            .and_then(|name| COLOR_SPACES.iter().position(|s| *s == name))
            .write(out);
          display_size.write(out);
        }
        // The data behind a plot only serves to merge it with others; the
        // picture and the expression it shows are kept.
        Expr::Graphics {
          svg,
          is_3d,
          source: _,
          head,
          structure,
        } => {
          out.bytes.push(GRAPHICS);
          out.raw(svg.as_bytes());
          is_3d.write(out);
          head.write(out);
          structure.write(out);
        }
      }
    }

    fn read_expr(from: &mut Reader) -> Option<Expr> {
      Some(match from.byte()? {
        $($t_number => {
          $(let $t_field = Saved::read(from)?;)*
          Expr::$t_variant($($t_field),*)
        })*
        $($s_number => {
          $(let $s_field = Saved::read(from)?;)*
          Expr::$s_variant { $($s_field),* }
        })*
        IMAGE => Expr::Image {
          width: Saved::read(from)?,
          height: Saved::read(from)?,
          channels: Saved::read(from)?,
          data: std::sync::Arc::new(Saved::read(from)?),
          image_type: Saved::read(from)?,
          color_space: match Option::<usize>::read(from)? {
            Some(i) => Some(*COLOR_SPACES.get(i)?),
            None => None,
          },
          display_size: Saved::read(from)?,
        },
        GRAPHICS => Expr::Graphics {
          svg: String::from_utf8(from.raw()?.to_vec()).ok()?,
          is_3d: Saved::read(from)?,
          source: None,
          head: Saved::read(from)?,
          structure: Saved::read(from)?,
        },
        _ => return None,
      })
    }
  };
}

const IMAGE: u8 = 100;
const GRAPHICS: u8 = 101;

saved_expr! {
  tuples {
    0 Integer(n),
    1 BigInteger(n),
    2 Real(x),
    3 BigFloat(digits, precision),
    4 String(text),
    5 Identifier(name),
    6 Slot(n),
    7 SlotSequence(n),
    8 List(items),
    9 CompoundExpr(items),
    10 Association(entries),
    11 Constant(name),
    12 Raw(text),
  }
  structs {
    20 FunctionCall { name, args },
    21 BinaryOp { op, left, right },
    22 UnaryOp { op, operand },
    23 Comparison { operands, operators },
    24 Rule { pattern, replacement },
    25 RuleDelayed { pattern, replacement },
    26 ReplaceAll { expr, rules },
    27 ReplaceRepeated { expr, rules },
    28 Map { func, list },
    29 Apply { func, list },
    30 MapApply { func, list },
    31 PrefixApply { func, arg },
    32 Postfix { expr, func },
    33 Part { expr, index },
    34 CurriedCall { func, args },
    35 Function { body },
    36 NamedFunction { params, body, bracketed },
    37 Pattern { name, head, blank_type },
    38 PatternOptional { name, head, default },
    39 PatternTest { name, head, blank_type, test },
  }
}

impl Saved for Expr {
  fn write(&self, out: &mut Writer) {
    stacker::maybe_grow(128 * 1024, 4 * 1024 * 1024, || write_expr(self, out));
  }
  fn read(from: &mut Reader) -> Option<Self> {
    stacker::maybe_grow(128 * 1024, 4 * 1024 * 1024, || read_expr(from))
  }
}

impl Saved for StoredValue {
  fn write(&self, out: &mut Writer) {
    match self {
      Self::ExprVal(value) => {
        out.bytes.push(0);
        value.write(out);
      }
      Self::Raw(text) => {
        out.bytes.push(1);
        text.write(out);
      }
      Self::Association(entries) => {
        out.bytes.push(2);
        entries.write(out);
      }
    }
  }
  fn read(from: &mut Reader) -> Option<Self> {
    Some(match from.byte()? {
      0 => Self::ExprVal(Saved::read(from)?),
      1 => Self::Raw(Saved::read(from)?),
      2 => Self::Association(Saved::read(from)?),
      _ => return None,
    })
  }
}

impl Saved for super::Attributes {
  fn write(&self, out: &mut Writer) {
    self.to_u32().write(out);
  }
  fn read(from: &mut Reader) -> Option<Self> {
    u32::read(from).map(Self::new)
  }
}

saved_struct!(super::definitions::WrittenRule { lhs, rhs, delayed });

/// Everything in a state file.
struct State {
  /// Every saved symbol, so that it exists again even without a definition.
  symbols: Vec<SymbolValues>,
  /// The forms `Format` rules of these symbols are for.
  print_forms: Vec<String>,
  /// The saved contexts to put on `$ContextPath`, the first one last.
  contexts: Vec<String>,
}
saved_struct!(State {
  symbols,
  print_forms,
  contexts
});

fn checksum(bytes: &[u8]) -> u64 {
  let mut hasher = rustc_hash::FxHasher::default();
  hasher.write(bytes);
  hasher.finish()
}

fn version() -> String {
  format!("{} {FORMAT}\n", env!("CARGO_PKG_VERSION"))
}

/// The contents of a state file with the definitions of `symbols`. Reading
/// it puts those of `contexts` back on `$ContextPath` that are on it now.
pub(crate) fn write_state(symbols: &[String], contexts: &[String]) -> Vec<u8> {
  let symbols: Vec<SymbolValues> =
    symbols.iter().map(|sym| symbol_values(sym)).collect();
  let print_forms = super::assignment::USER_PRINT_FORMS.with(|forms| {
    let used = |form: &String| symbols.iter().any(|s| s.has_format(form));
    forms.borrow().iter().filter(|f| used(f)).cloned().collect()
  });
  let path = crate::current_context_path();
  let mut contexts: Vec<String> = path
    .into_iter()
    .filter(|context| contexts.contains(context))
    .collect();
  contexts.reverse();
  let mut out = Writer::default();
  State {
    symbols,
    print_forms,
    contexts,
  }
  .write(&mut out);
  let mut file = MAGIC.to_vec();
  file.extend_from_slice(version().as_bytes());
  file.extend_from_slice(&checksum(&out.bytes).to_le_bytes());
  file.append(&mut out.bytes);
  file
}

/// Whether `file` is what `DumpSave` wrote, here or in Wolfram.
pub(crate) fn is_state_file(file: &[u8]) -> bool {
  file.starts_with(MAGIC)
    || file.starts_with(b"(*This is a Wolfram Language binary dump file.")
    || file.starts_with(b"(*This is a Mathematica binary dump file.")
}

/// Why a state file could not be loaded.
pub(crate) enum Unreadable {
  /// Written by Wolfram, or by another version of Woxi.
  OtherVersion,
  Corrupted,
}

/// Install the definitions in `file`, as [`write_state`] gave it.
pub(crate) fn load_state(file: &[u8]) -> Result<(), Unreadable> {
  let saved = file
    .strip_prefix(MAGIC)
    .and_then(|rest| rest.strip_prefix(version().as_bytes()))
    .ok_or(Unreadable::OtherVersion)?;
  let (sum, bytes) = saved
    .split_first_chunk::<8>()
    .ok_or(Unreadable::Corrupted)?;
  if u64::from_le_bytes(*sum) != checksum(bytes) {
    return Err(Unreadable::Corrupted);
  }
  let mut from = Reader {
    bytes,
    names: Vec::new(),
  };
  let state = State::read(&mut from).ok_or(Unreadable::Corrupted)?;
  for form in &state.print_forms {
    super::assignment::register_user_print_form(form);
  }
  for symbol in state.symbols {
    contexts::create_symbol(symbol.name());
    install_symbol_values(symbol);
  }
  for context in &state.contexts {
    crate::prepend_to_context_path(context);
    crate::register_package(context.clone());
  }
  Ok(())
}
