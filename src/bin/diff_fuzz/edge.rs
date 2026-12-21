//! Edge-case cases for the differential fuzzer, chosen with `--kind`.
//!
//! - `precision`: arithmetic and elementary functions of arbitrary-precision
//!   reals and complex numbers next to machine numbers, exact numbers and
//!   symbolic constants, under `N`, `SetPrecision`, `Precision`, `Accuracy`,
//!   comparisons, rounding and `Mod`. This is where the precision-tracking
//!   rules live (how an error propagates, which digits a result keeps).
//! - `lists`: list, string and association functions called with the
//!   arguments that sit at the edge of their domain: empty lists, specs past
//!   the end, negative steps, `UpTo`, level specifications, empty-string
//!   patterns and mixed atoms (`1/2`, `2 + I`, `-Infinity`, `1.`20`), whose
//!   messages and unevaluated forms must match too.
//!
//! The default `all` mix leaves these out, so earlier seeds replay
//! unchanged.

#![allow(clippy::explicit_auto_deref)]

use super::*;

fn lit(s: impl Into<String>) -> Expr {
  Expr::Lit(s.into())
}

fn call(head: &'static str, args: Vec<Expr>) -> Expr {
  Expr::Call(head, args)
}

fn int(n: i64) -> Expr {
  Expr::Int(n)
}

// ---------------------------------------------------------------------------
// --kind precision
// ---------------------------------------------------------------------------

const BIGFLOAT_MANTISSAS: &[&str] = &[
  "1.5",
  "2.",
  "0.3",
  "3.7",
  "-2.",
  "-0.75",
  "10.",
  "0.001",
  "7.25",
  "1.0000001",
  "123.456",
  "-0.5",
  "2.5",
  "1.",
];
const MACHINE_REALS: &[&str] = &["1.5", "2.", "-0.3", "3.25", "1.*^-20", "0.1"];
const EXACT_NUMBERS: &[&str] =
  &["2", "3", "-1", "1/2", "3/2", "-5", "7/3", "0"];
const CONSTANTS: &[&str] =
  &["Pi", "E", "Sqrt[2]", "GoldenRatio", "EulerGamma", "Log[2]"];
const UNARY_FUNCTIONS: &[&str] = &[
  "Exp", "Log", "Sin", "Cos", "Tan", "ArcTan", "Sinh", "Cosh", "Tanh", "Sqrt",
  "Abs", "Gamma", "Erf", "ArcSin", "ArcCos", "ArcTanh", "Log10", "Log2",
];

/// An arbitrary-precision real such as `-0.75`20`.
fn bigfloat(rng: &mut Rng) -> Expr {
  let precision = *rng.pick(&[10, 20, 30, 50]);
  lit(format!("{}`{precision}", rng.pick(BIGFLOAT_MANTISSAS)))
}

/// An arbitrary-precision complex number, its parts of equal or different
/// precision.
fn bigfloat_complex(rng: &mut Rng) -> Expr {
  let p = *rng.pick(&[20, 25, 30]);
  let q = if rng.chance(1, 2) { p } else { p + 5 };
  let re = rng.pick(&["1.5", "2.", "-0.3", "3.", "0.5"]);
  let im = rng.pick(&["1.", "-2.", "0.25", "4.", "3."]);
  lit(format!("({re}`{p} + {im}`{q} I)"))
}

fn precision_leaf(rng: &mut Rng) -> Expr {
  match rng.below(20) {
    0..=8 => bigfloat(rng),
    9 | 10 => bigfloat_complex(rng),
    11 | 12 => lit(*rng.pick(MACHINE_REALS)),
    13..=16 => lit(*rng.pick(EXACT_NUMBERS)),
    17 => lit(*rng.pick(&["I", "2 I"])),
    _ => lit(*rng.pick(CONSTANTS)),
  }
}

fn precision_arith(rng: &mut Rng, depth: u32) -> Expr {
  if depth == 0 || rng.chance(7, 20) {
    return precision_leaf(rng);
  }
  let sub = |rng: &mut Rng| precision_arith(rng, depth - 1);
  match rng.below(20) {
    0..=5 => Expr::Infix(" + ", vec![sub(rng), sub(rng)]),
    6..=10 => Expr::Infix(" ", vec![sub(rng), sub(rng)]),
    11 | 12 => {
      let base = sub(rng);
      let exponent = if rng.chance(1, 3) {
        precision_leaf(rng)
      } else {
        lit(*rng.pick(&["2", "3", "-1", "-2", "1/2", "3/2", "5/2"]))
      };
      Expr::Infix("^", vec![base, exponent])
    }
    13 | 14 => Expr::Infix(" / ", vec![sub(rng), sub(rng)]),
    _ => {
      let head = *rng.pick(UNARY_FUNCTIONS);
      Expr::Call(head, vec![sub(rng)])
    }
  }
}

pub(super) fn gen_precision(rng: &mut Rng) -> Expr {
  let depth = 1 + rng.below(2) as u32;
  let a = precision_arith(rng, depth);
  match rng.below(20) {
    0..=2 => Expr::Call(
      *rng.pick(&[
        "Round",
        "Floor",
        "Ceiling",
        "IntegerPart",
        "FractionalPart",
        "Sign",
        "Chop",
      ]),
      vec![a],
    ),
    3..=5 => {
      let b = precision_arith(rng, 1);
      Expr::Call(
        *rng.pick(&["Equal", "Less", "Greater", "LessEqual", "Unequal"]),
        vec![a, b],
      )
    }
    6 | 7 => call("N", vec![a, int(*rng.pick(&[5, 10, 30, 60]))]),
    8 => {
      let b = precision_arith(rng, 1);
      Expr::Call(*rng.pick(&["Max", "Min"]), vec![a, b])
    }
    // Wolfram keeps a precision in bits and rounds its logarithms in ways
    // no f64 formula reproduces (conformance_gaps.md), so the reported
    // precision is compared to nine decimals.
    9 | 10 => call(
      "Round",
      vec![Expr::Infix(
        " ",
        vec![
          lit("10^9"),
          Expr::Call(*rng.pick(&["Precision", "Accuracy"]), vec![a]),
        ],
      )],
    ),
    11 | 12 => Expr::Call(
      *rng.pick(&["Mod", "Quotient"]),
      vec![a, lit(*rng.pick(&["2", "0.5`20", "3/2"]))],
    ),
    13 | 14 => call("SetPrecision", vec![a, int(*rng.pick(&[10, 20, 40]))]),
    15 => call("SetAccuracy", vec![a, int(*rng.pick(&[10, 20, 40]))]),
    _ => a,
  }
}

// ---------------------------------------------------------------------------
// --kind lists
// ---------------------------------------------------------------------------

const ATOMS: &[&str] = &[
  "-3",
  "-1",
  "0",
  "1",
  "2",
  "3",
  "5",
  "7",
  "10",
  "x",
  "y",
  "a",
  "1/2",
  "-3/4",
  "2.5",
  "0.",
  "Pi",
  "\"ab\"",
  "I",
  "2 + I",
  "{}",
  "Infinity",
  "-Infinity",
  "Null",
  "True",
  "1.`20",
  "10^20",
];
const SMALL_INTS: &[i64] = &[-3, -2, -1, 0, 1, 2, 3, 4, 5, 7, 10];
const STRINGS: &[&str] = &[
  "abcabc",
  "",
  "Hello World",
  "a b  c",
  "aAbB12",
  "xyz",
  "a,b,,c",
  "\\n",
];
const STRING_PATTERNS: &[&str] = &[
  "\"a\"",
  "\"b\"",
  "Whitespace",
  "DigitCharacter",
  "LetterCharacter ..",
  "\"ab\" | \"c\"",
  "\"\"",
  "StartOfString ~~ \"a\"",
  "\",\"",
  "x_ /; x == \"a\"",
  "RegularExpression[\"[a-c]\"]",
];
const LEVELS: &[&str] = &[
  "1", "2", "-1", "{1}", "{2}", "{0}", "{-1}", "{1, 2}", "{0, -1}", "Infinity",
  "All",
];

fn atom(rng: &mut Rng) -> Expr {
  let a = *rng.pick(ATOMS);
  // Integers stay shrinkable; the other atoms print as written.
  match a.parse::<i64>() {
    Ok(n) => int(n),
    Err(_) => lit(a),
  }
}

fn small_int(rng: &mut Rng) -> Expr {
  int(*rng.pick(SMALL_INTS))
}

fn any_list(rng: &mut Rng) -> Expr {
  if rng.chance(3, 10) {
    let width = 1 + rng.below(3);
    let rows = 1 + rng.below(3);
    return Expr::List(
      (0..rows)
        .map(|_| Expr::List((0..width).map(|_| atom(rng)).collect()))
        .collect(),
    );
  }
  Expr::List((0..rng.below(7)).map(|_| atom(rng)).collect())
}

fn int_list(rng: &mut Rng) -> Expr {
  let len = *rng.pick(&[0, 1, 2, 3, 5, 6]);
  Expr::List((0..len).map(|_| small_int(rng)).collect())
}

/// A Take/Drop-style sequence specification.
fn seq_spec(rng: &mut Rng) -> Expr {
  match rng.below(7) {
    0 => small_int(rng),
    1 => Expr::List(vec![small_int(rng)]),
    2 => Expr::List(vec![small_int(rng), small_int(rng)]),
    3 => Expr::List(vec![small_int(rng), small_int(rng), small_int(rng)]),
    4 => lit("All"),
    5 => lit("None"),
    _ => call("UpTo", vec![int(*rng.pick(&[0, 1, 2, 5]))]),
  }
}

fn level(rng: &mut Rng) -> Expr {
  lit(*rng.pick(LEVELS))
}

fn string(rng: &mut Rng) -> Expr {
  Expr::Str((*rng.pick(STRINGS)).to_string())
}

fn string_pattern(rng: &mut Rng) -> Expr {
  lit(*rng.pick(STRING_PATTERNS))
}

fn pick_lit(rng: &mut Rng, xs: &[&'static str]) -> Expr {
  lit(*rng.pick(xs))
}

pub(super) fn gen_lists(rng: &mut Rng) -> Expr {
  let r = rng;
  match r.below(80) {
    0 => call("Take", vec![any_list(r), seq_spec(r)]),
    1 => call("Drop", vec![any_list(r), seq_spec(r)]),
    2 => call(
      "Partition",
      vec![any_list(r), int(r.range(1, 3)), int(r.range(1, 3))],
    ),
    3 => call(
      "Partition",
      vec![
        any_list(r),
        int(r.range(1, 3)),
        int(r.range(1, 2)),
        pick_lit(r, &["1", "-1", "{1, 1}", "{-1, 1}"]),
        pick_lit(r, &["x", "{}", "{a, b}"]),
      ],
    ),
    4 => {
      let with = if r.chance(1, 2) { atom(r) } else { any_list(r) };
      call("Riffle", vec![any_list(r), with])
    }
    5 => call("RotateLeft", vec![any_list(r), small_int(r)]),
    6 => call("Flatten", vec![any_list(r), level(r)]),
    7 => call("Accumulate", vec![int_list(r)]),
    8 => call("Differences", vec![int_list(r), int(r.range(0, 3))]),
    9 => call("Tally", vec![any_list(r)]),
    10 => call(
      *r.pick(&["Union", "Intersection", "Complement"]),
      vec![any_list(r), any_list(r)],
    ),
    11 => call("Split", vec![any_list(r)]),
    12 => call(
      "SplitBy",
      vec![int_list(r), pick_lit(r, &["EvenQ", "Sign", "# > 1 &"])],
    ),
    13 => call(
      "GatherBy",
      vec![int_list(r), pick_lit(r, &["EvenQ", "Abs", "Mod[#, 3] &"])],
    ),
    14 => call(
      "Ordering",
      vec![any_list(r), pick_lit(r, &["1", "-1", "2", "All", "{2}"])],
    ),
    15 => call("Sort", vec![any_list(r)]),
    16 => call(
      "SortBy",
      vec![any_list(r), pick_lit(r, &["Abs", "N", "ToString"])],
    ),
    17 => call(
      *r.pick(&["PadLeft", "PadRight"]),
      vec![any_list(r), pick_lit(r, &["5", "2", "0", "{2, 3}", "-3"])],
    ),
    18 => call(
      "PadRight",
      vec![
        any_list(r),
        pick_lit(r, &["5", "2", "{2, 3}"]),
        pick_lit(r, &["x", "{a, b}", "0"]),
      ],
    ),
    19 => call(
      "ArrayPad",
      vec![any_list(r), pick_lit(r, &["1", "2", "{1, 2}", "-1"])],
    ),
    20 => call(
      *r.pick(&["Subsequences", "Permutations", "Subsets"]),
      vec![any_list(r), pick_lit(r, &["{2}", "2", "{0, 1}"])],
    ),
    21 => call("Tuples", vec![any_list(r), int(r.range(0, 2))]),
    22 => call(
      "Range",
      vec![
        pick_lit(r, &["1", "0", "-2", "1/2", "2.5", "x"]),
        pick_lit(r, &["5", "3/2", "-1", "x + 3", "2."]),
        pick_lit(r, &["1", "1/2", "-1", "0.5", "2"]),
      ],
    ),
    23 => Expr::Index(
      Box::new(any_list(r)),
      vec![pick_lit(
        r,
        &["1", "-1", "2 ;; 3", ";; ;; 2", "-2 ;;", "{1, 1}", "0"],
      )],
    ),
    24 => Expr::Index(
      Box::new(any_list(r)),
      vec![call("Span", vec![small_int(r), small_int(r)])],
    ),
    25 => call(
      "Extract",
      vec![
        any_list(r),
        pick_lit(r, &["1", "{1}", "{{1}, {2}}", "{-1}"]),
      ],
    ),
    26 => call(
      *r.pick(&["Position", "Cases", "DeleteCases", "Count"]),
      vec![
        any_list(r),
        pick_lit(r, &["_Integer", "x", "_List", "_?Negative", "0", "_Real"]),
      ],
    ),
    27 => call(
      "Insert",
      vec![
        any_list(r),
        atom(r),
        pick_lit(r, &["1", "-1", "2", "{{1}, {2}}", "0"]),
      ],
    ),
    28 => call(
      "Delete",
      vec![any_list(r), pick_lit(r, &["1", "-1", "{{1}, {2}}", "0"])],
    ),
    29 => call(
      "ReplacePart",
      vec![
        any_list(r),
        call(
          "Rule",
          vec![pick_lit(r, &["1", "-1", "{1, 1}", "0"]), atom(r)],
        ),
      ],
    ),
    30 => call(
      "MapAt",
      vec![
        lit("f"),
        any_list(r),
        pick_lit(r, &["1", "-1", "{1, 1}", "{{1}, {2}}", "All"]),
      ],
    ),
    31 => call(
      *r.pick(&["Map", "Apply", "MapIndexed"]),
      vec![lit("f"), any_list(r), level(r)],
    ),
    32 => call("Level", vec![any_list(r), level(r)]),
    33 => call(
      *r.pick(&["Depth", "Dimensions", "ArrayDepth", "Transpose"]),
      vec![any_list(r)],
    ),
    34 => call("Total", vec![any_list(r), level(r)]),
    35 => call(*r.pick(&["Mean", "Median"]), vec![int_list(r)]),
    36 => call(
      "Commonest",
      vec![int_list(r), pick_lit(r, &["1", "2", "5"])],
    ),
    37 => call("Nearest", vec![int_list(r), small_int(r)]),
    38 => call(
      "FoldList",
      vec![pick_lit(r, &["Plus", "f", "Times", "Max"]), any_list(r)],
    ),
    39 => call(
      "NestList",
      vec![
        pick_lit(r, &["f", "2 # &", "Reverse"]),
        atom(r),
        int(r.range(0, 3)),
      ],
    ),
    40 => call(
      "Outer",
      vec![
        pick_lit(r, &["f", "Times", "List"]),
        any_list(r),
        any_list(r),
      ],
    ),
    41 => call("Inner", vec![lit("f"), int_list(r), int_list(r), lit("g")]),
    42 => call(
      "MapThread",
      vec![lit("f"), Expr::List(vec![int_list(r), int_list(r)])],
    ),
    43 => call("Join", vec![any_list(r), any_list(r), int(r.range(1, 2))]),
    44 => call(*r.pick(&["Append", "Prepend"]), vec![any_list(r), atom(r)]),
    45 => call(
      *r.pick(&["First", "Last", "Most", "Rest"]),
      vec![any_list(r)],
    ),
    46 => call(
      *r.pick(&["TakeLargest", "TakeSmallest"]),
      vec![
        int_list(r),
        pick_lit(r, &["1", "2", "5", "UpTo[3]", "Infinity"]),
      ],
    ),
    47 => call(
      *r.pick(&["TakeLargestBy", "TakeSmallestBy", "MaximalBy", "MinimalBy"]),
      vec![
        int_list(r),
        lit("Abs"),
        pick_lit(r, &["1", "2", "5", "UpTo[9]"]),
      ],
    ),
    48 => call(
      *r.pick(&["DeleteDuplicates", "Counts", "Reverse"]),
      vec![any_list(r)],
    ),
    49 => call(
      *r.pick(&["DeleteDuplicatesBy", "CountsBy", "GroupBy"]),
      vec![int_list(r), pick_lit(r, &["EvenQ", "Sign", "Abs"])],
    ),
    50 => call(
      "BinCounts",
      vec![int_list(r), pick_lit(r, &["2", "{0, 6, 2}", "{-3, 3, 1}"])],
    ),
    51 => call(
      "IntegerDigits",
      vec![
        pick_lit(r, &["0", "-25", "123456", "7", "2^70"]),
        pick_lit(r, &["2", "10", "16", "3"]),
        pick_lit(r, &["0", "1", "4", "10"]),
      ],
    ),
    52 => call(
      "FromDigits",
      vec![int_list(r), pick_lit(r, &["2", "10", "-2", "1/2", "x"])],
    ),
    53 => call(
      *r.pick(&["StringTake", "StringDrop"]),
      vec![string(r), seq_spec(r)],
    ),
    54 => call(
      *r.pick(&["StringPadLeft", "StringPadRight"]),
      vec![string(r), int(*r.pick(&[0, 3, 8]))],
    ),
    55 => call(
      *r.pick(&[
        "StringSplit",
        "StringCases",
        "StringCount",
        "StringPosition",
        "StringDelete",
        "StringTrim",
        "StringStartsQ",
        "StringContainsQ",
        "StringMatchQ",
      ]),
      vec![string(r), string_pattern(r)],
    ),
    56 => call(
      "StringSplit",
      vec![string(r), string_pattern(r), lit("All")],
    ),
    57 => call(
      "StringReplace",
      vec![
        string(r),
        call(
          "Rule",
          vec![
            string_pattern(r),
            pick_lit(r, &["\"X\"", "\"\"", "\"<>\"", "5"]),
          ],
        ),
      ],
    ),
    58 => call(
      "StringRiffle",
      vec![
        pick_lit(r, &["{\"a\", \"b\"}", "{}", "{{\"a\", \"b\"}, {\"c\"}}"]),
        pick_lit(r, &["\", \"", "{\"(\", \",\", \")\"}", "\"\""]),
      ],
    ),
    59 => call(
      "StringInsert",
      vec![
        string(r),
        Expr::Str("*".into()),
        pick_lit(r, &["1", "-1", "3", "{1, 3}", "0"]),
      ],
    ),
    60 => call(
      *r.pick(&[
        "StringReverse",
        "Characters",
        "ToUpperCase",
        "ToCharacterCode",
        "LetterNumber",
      ]),
      vec![string(r)],
    ),
    61 => call(
      "StringPartition",
      vec![string(r), pick_lit(r, &["2", "3", "UpTo[4]", "{2}"])],
    ),
    62 => call(
      "StringRepeat",
      vec![string(r), int(r.range(0, 3)), int(*r.pick(&[2, 5]))],
    ),
    63 => call(
      "StringExtract",
      vec![string(r), pick_lit(r, &["1", "-1", "2 ;; 3", "All"])],
    ),
    64 => call(*r.pick(&["Max", "Min"]), vec![any_list(r), atom(r)]),
    65 => call(
      "Clip",
      vec![any_list(r), pick_lit(r, &["{0, 2}", "{-1, 1}", "{0, 1}"])],
    ),
    66 => call(
      *r.pick(&["Rescale", "Normalize", "Ratios", "Chop"]),
      vec![int_list(r)],
    ),
    67 => call("ListConvolve", vec![int_list(r), int_list(r)]),
    68 => call(
      "MovingAverage",
      vec![int_list(r), pick_lit(r, &["1", "2", "3", "{1, 2}"])],
    ),
    69 => call(
      "Select",
      vec![
        any_list(r),
        pick_lit(r, &["EvenQ", "NumericQ", "# > 0 &", "AtomQ"]),
        int(r.range(0, 2)),
      ],
    ),
    70 => call(
      *r.pick(&["AllTrue", "AnyTrue"]),
      vec![
        any_list(r),
        pick_lit(r, &["NumericQ", "IntegerQ", "StringQ"]),
      ],
    ),
    71 => call(
      *r.pick(&["LengthWhile", "TakeWhile"]),
      vec![int_list(r), pick_lit(r, &["Positive", "EvenQ"])],
    ),
    72 => call(
      "SequenceCases",
      vec![
        int_list(r),
        pick_lit(r, &["{a_, b_} /; a < b", "{x_, x_}", "{_, 0}"]),
      ],
    ),
    73 => call(
      "ArrayReshape",
      vec![int_list(r), pick_lit(r, &["{2, 2}", "{3}", "{2, 3}"])],
    ),
    74 => call(
      "ConstantArray",
      vec![atom(r), pick_lit(r, &["3", "{2, 2}", "0", "{0}"])],
    ),
    75 => call(
      "Array",
      vec![
        lit("f"),
        pick_lit(r, &["3", "{2, 2}", "0"]),
        pick_lit(r, &["0", "1", "{0, 1}", "-1"]),
      ],
    ),
    76 => call(
      "Lookup",
      vec![
        lit("<|a -> 1, b -> 2|>"),
        pick_lit(r, &["a", "c", "{a, c}", "{{a}, b}"]),
        pick_lit(r, &["0", "Missing[]"]),
      ],
    ),
    77 => call("AssociationThread", vec![any_list(r), any_list(r)]),
    78 => call(
      "Merge",
      vec![
        lit("{<|a -> 1|>, <|a -> 2, b -> 3|>}"),
        pick_lit(r, &["Total", "First", "f"]),
      ],
    ),
    _ => call(
      "KeySort",
      vec![pick_lit(
        r,
        &[
          "<|b -> 1, a -> 2|>",
          "<|3 -> x, 1 -> y|>",
          "<|\"b\" -> 1, \"a\" -> 2|>",
        ],
      )],
    ),
  }
}
