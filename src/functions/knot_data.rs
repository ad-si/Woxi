//! `KnotData[knot]` and `KnotData[knot, property]`.
//!
//! Knots are named by their place in the Rolfsen table of prime knots,
//! `{n, k}` — the `k`-th knot with `n` crossings, `{0, 1}` being the unknot
//! — by the standard names of the few famous ones (`"Trefoil"`,
//! `"FigureEight"`, …), or as a general torus knot `{"TorusKnot", {p, q}}`,
//! which winds `p` times around a torus's tube and `q` times through its
//! hole.
//!
//! Properties that follow from the name alone (crossing number, the
//! Alexander–Briggs label, the standard name) are known for every table
//! knot. A space curve is known for the torus knots — the textbook
//! parametrization on a torus of major radius 2 and tube radius 1 (see e.g.
//! the "Torus knot" article on Wikipedia) — and for the trefoil, whose
//! classic `{Sin[t] + 2 Sin[2 t], Cos[t] - 2 Cos[2 t], -Sin[3 t]}` form is
//! the one Wolfram uses too. Wolfram's space curves for other knots are
//! interpolated from its own curated data, which is not bundled.
//! `"ImageData"` sweeps a tube mesh around the space curve; only its shape,
//! not its exact mesh coordinates, matches real Wolfram.
//!
//! Pretzel knots `{"PretzelKnot", {p1, p2, …}}` get a curve built here:
//! columns of `p_i` half twists side by side, joined by arcs at the top
//! and bottom. Every other table knot gets the closure of its braid as
//! its curve. `"KnotDiagram"` projects any of these curves onto the
//! plane, and the braid properties draw a braid word whose closure is the
//! knot — known for every table knot, torus knots and two-column pretzels.

#[allow(unused_imports)]
use super::*;

/// How many prime knots the Rolfsen table lists for each crossing number,
/// `{0, 1}` (the unknot) included.
const TABLE_COUNTS: &[(i128, i128)] = &[
  (0, 1),
  (3, 1),
  (4, 1),
  (5, 2),
  (6, 3),
  (7, 7),
  (8, 21),
  (9, 49),
  (10, 165),
];

/// The knots with a standard name, their table entry, and their lowercase
/// descriptive name.
const NAMED_KNOTS: &[(&str, (i128, i128), &str)] = &[
  ("Unknot", (0, 1), "unknot"),
  ("Trefoil", (3, 1), "trefoil"),
  ("FigureEight", (4, 1), "figure eight knot"),
  ("SolomonSeal", (5, 1), "Solomon seal knot"),
  ("Stevedore", (6, 1), "Stevedore knot"),
  ("PerkoPair", (10, 161), "Perko pair"),
];

/// The table knots that are torus knots, with their `(p, q)`.
const TABLE_TORUS_KNOTS: &[((i128, i128), (i128, i128))] = &[
  ((3, 1), (2, 3)),
  ((5, 1), (2, 5)),
  ((7, 1), (2, 7)),
  ((8, 19), (3, 4)),
  ((9, 1), (2, 9)),
  ((10, 124), (3, 5)),
];

/// A braid whose closure is the table knot, for every knot of the table
/// but 5_1 (a torus knot, braided by its formula): the braid
/// representatives of the Knot Atlas (katlas.org), mirrored into the
/// handedness `KnotData` uses — its words for 3_1, 4_1 and 5_2 are the
/// Knot Atlas ones with every generator inverted. Entries are Artin
/// generator indices: `i` for strand `i` crossing over strand `i + 1`, `-i`
/// for the inverse.
const TABLE_BRAID_WORDS: &[(i128, i128, &[i8])] = &[
  (3, 1, &[1, 1, 1]),
  (4, 1, &[1, -2, 1, -2]),
  (5, 2, &[1, 1, 1, 2, -1, 2]),
  (6, 1, &[1, 1, 2, -1, -3, 2, -3]),
  (6, 2, &[1, 1, 1, -2, 1, -2]),
  (6, 3, &[1, 1, -2, 1, -2, -2]),
  (7, 1, &[1, 1, 1, 1, 1, 1, 1]),
  (7, 2, &[1, 1, 1, 2, -1, 2, 3, -2, 3]),
  (7, 3, &[-1, -1, -1, -1, -1, -2, 1, -2]),
  (7, 4, &[-1, -1, -2, 1, -2, -2, -3, 2, -3]),
  (7, 5, &[1, 1, 1, 1, 2, -1, 2, 2]),
  (7, 6, &[1, 1, -2, 1, 3, -2, 3]),
  (7, 7, &[-1, 2, -1, 2, -3, 2, -3]),
  (8, 1, &[1, 1, 2, -1, 2, 3, -2, -4, 3, -4]),
  (8, 2, &[1, 1, 1, 1, 1, -2, 1, -2]),
  (8, 3, &[1, 1, 2, -1, -3, 2, -3, -4, 3, -4]),
  (8, 4, &[1, 1, 1, -2, 1, -2, -3, 2, -3]),
  (8, 5, &[-1, -1, -1, 2, -1, -1, -1, 2]),
  (8, 6, &[1, 1, 1, 1, 2, -1, -3, 2, -3]),
  (8, 7, &[-1, -1, -1, -1, 2, -1, 2, 2]),
  (8, 8, &[-1, -1, -1, -2, 1, 3, -2, 3, 3]),
  (8, 9, &[1, 1, 1, -2, 1, -2, -2, -2]),
  (8, 10, &[-1, -1, -1, 2, -1, -1, 2, 2]),
  (8, 11, &[1, 1, 2, -1, 2, 2, -3, 2, -3]),
  (8, 12, &[1, -2, 1, 3, -2, -4, 3, -4]),
  (8, 13, &[1, 1, -2, 1, -2, -2, -3, 2, -3]),
  (8, 14, &[1, 1, 1, 2, -1, 2, -3, 2, -3]),
  (8, 15, &[1, 1, -2, 1, 3, 2, 2, 2, 3]),
  (8, 16, &[1, 1, -2, 1, 1, -2, 1, -2]),
  (8, 17, &[1, 1, -2, 1, -2, 1, -2, -2]),
  (8, 18, &[1, -2, 1, -2, 1, -2, 1, -2]),
  (8, 19, &[-1, -1, -1, -2, -1, -1, -1, -2]),
  (8, 20, &[-1, -1, -1, 2, 1, 1, 1, 2]),
  (8, 21, &[1, 1, 1, 2, -1, -1, 2, 2]),
  (9, 1, &[1, 1, 1, 1, 1, 1, 1, 1, 1]),
  (9, 2, &[1, 1, 1, 2, -1, 2, 3, -2, 3, 4, -3, 4]),
  (9, 3, &[-1, -1, -1, -1, -1, -1, -1, -2, 1, -2]),
  (9, 4, &[1, 1, 1, 1, 1, 2, -1, 2, 3, -2, 3]),
  (9, 5, &[-1, -1, -2, 1, -2, -2, -3, 2, -3, -4, 3, -4]),
  (9, 6, &[1, 1, 1, 1, 1, 1, 2, -1, 2, 2]),
  (9, 7, &[1, 1, 1, 1, 2, -1, 2, 3, -2, 3, 3]),
  (9, 8, &[1, 1, -2, 1, -2, -3, 2, 4, -3, 4]),
  (9, 9, &[1, 1, 1, 1, 1, 2, -1, 2, 2, 2]),
  (9, 10, &[-1, -1, -2, 1, -2, -2, -2, -2, -3, 2, -3]),
  (9, 11, &[-1, -1, -1, -1, 2, -1, -3, 2, -3]),
  (9, 12, &[1, 1, -2, 1, 3, -2, 3, 4, -3, 4]),
  (9, 13, &[-1, -1, -1, -1, -2, 1, -2, -2, -3, 2, -3]),
  (9, 14, &[-1, -1, -2, 1, 3, -2, 3, -4, 3, -4]),
  (9, 15, &[-1, -1, -1, -2, 1, 3, -2, -4, 3, -4]),
  (9, 16, &[-1, -1, -1, -1, -2, -2, 1, -2, -2, -2]),
  (9, 17, &[-1, 2, -1, 2, 2, 2, -3, 2, -3]),
  (9, 18, &[1, 1, 1, 2, -1, 2, 2, 2, 3, -2, 3]),
  (9, 19, &[-1, 2, -1, 2, 2, 3, -2, -4, 3, -4]),
  (9, 20, &[1, 1, 1, -2, 1, 3, -2, 3, 3]),
  (9, 21, &[-1, -1, -2, 1, -2, 3, -2, -4, 3, -4]),
  (9, 22, &[1, -2, 1, -2, 3, -2, -2, -2, 3]),
  (9, 23, &[1, 1, 1, 2, -1, 2, 2, 3, -2, 3, 3]),
  (9, 24, &[1, 1, -2, 1, 3, -2, -2, -2, 3]),
  (9, 25, &[1, 1, -2, 1, 3, 2, 2, -4, 3, -4]),
  (9, 26, &[-1, -1, -1, 2, -1, 2, -3, 2, -3]),
  (9, 27, &[1, 1, -2, 1, -2, -2, 3, -2, 3]),
  (9, 28, &[1, 1, -2, 1, 3, -2, -2, 3, 3]),
  (9, 29, &[-1, 2, 2, -3, 2, -1, 2, -3, 2]),
  (9, 30, &[1, 1, -2, -2, 1, -2, 3, -2, 3]),
  (9, 31, &[1, 1, -2, 1, -2, 3, -2, 3, 3]),
  (9, 32, &[-1, -1, 2, -1, 2, -1, -3, 2, -3]),
  (9, 33, &[1, -2, 1, -2, -2, 1, 3, -2, 3]),
  (9, 34, &[1, -2, 1, -2, 3, -2, 1, -2, 3]),
  (9, 35, &[1, 1, 2, -1, 2, 2, 3, -2, -2, 4, -3, 2, 4, 3]),
  (9, 36, &[-1, -1, -1, 2, -1, -1, -3, 2, -3]),
  (9, 37, &[1, 1, -2, 1, 3, -2, -1, -4, 3, -2, 3, -4]),
  (9, 38, &[1, 1, 2, 2, -3, 2, -1, 2, 3, 3, 2]),
  (9, 39, &[-1, -1, -2, 1, 3, 2, -1, -4, -3, 2, -3, -4]),
  (9, 40, &[1, -2, 1, 3, -2, 1, 3, -2, 3]),
  (9, 41, &[1, 1, 2, -1, -3, -2, -2, 4, 3, -2, 3, 4]),
  (9, 42, &[-1, -1, -1, 2, 1, 1, -3, 2, -3]),
  (9, 43, &[-1, -1, -1, -2, -1, -1, 3, -2, 3]),
  (9, 44, &[1, 1, 1, 2, -1, -1, -3, 2, -3]),
  (9, 45, &[1, 1, 2, -1, 2, 1, 3, -2, 3]),
  (9, 46, &[1, -2, 1, -2, 3, 2, -1, 2, 3]),
  (9, 47, &[1, -2, 1, -2, -3, -2, 1, -2, -3]),
  (9, 48, &[-1, -1, -2, 1, -2, -1, 3, -2, 1, -2, 3]),
  (9, 49, &[-1, -1, -2, -1, -1, 3, -2, 1, -2, -3, -3]),
  (10, 1, &[1, 1, 2, -1, 2, 3, -2, 3, 4, -3, -5, 4, -5]),
  (10, 2, &[1, 1, 1, 1, 1, 1, 1, -2, 1, -2]),
  (10, 3, &[1, 1, 2, -1, 2, 3, -2, -4, 3, -4, -5, 4, -5]),
  (10, 4, &[1, 1, 1, -2, 1, -2, -3, 2, -3, -4, 3, -4]),
  (10, 5, &[-1, -1, -1, -1, -1, -1, 2, -1, 2, 2]),
  (10, 6, &[1, 1, 1, 1, 1, 1, 2, -1, -3, 2, -3]),
  (10, 7, &[1, 1, 2, -1, 2, 3, -2, 3, 3, -4, 3, -4]),
  (10, 8, &[1, 1, 1, 1, 1, -2, 1, -2, -3, 2, -3]),
  (10, 9, &[-1, -1, -1, -1, -1, 2, -1, 2, 2, 2]),
  (10, 10, &[1, 1, -2, 1, -2, -2, -3, 2, -3, -4, 3, -4]),
  (10, 11, &[1, 1, 1, 1, 2, -1, -3, 2, -3, -4, 3, -4]),
  (10, 12, &[-1, -1, -1, -1, -1, -2, 1, 3, -2, 3, 3]),
  (10, 13, &[1, 1, 2, -1, -3, 2, 4, -3, -5, 4, -5]),
  (10, 14, &[1, 1, 1, 1, 1, 2, -1, 2, -3, 2, -3]),
  (10, 15, &[-1, -1, -1, -1, 2, -1, 2, 3, -2, 3, 3]),
  (10, 16, &[-1, -1, -2, 1, -2, -2, 3, -2, 3, 4, -3, 4]),
  (10, 17, &[1, 1, 1, 1, -2, 1, -2, -2, -2, -2]),
  (10, 18, &[1, 1, 1, 2, -1, 2, -3, 2, -3, -4, 3, -4]),
  (10, 19, &[1, 1, 1, 1, -2, 1, -2, -2, -3, 2, -3]),
  (10, 20, &[1, 1, 1, 1, 2, -1, 2, 3, -2, -4, 3, -4]),
  (10, 21, &[1, 1, 2, -1, 2, 2, 2, 2, -3, 2, -3]),
  (10, 22, &[-1, -1, -1, -1, -2, 1, 3, -2, 3, 3, 3]),
  (10, 23, &[1, 1, -2, 1, -2, -2, -2, -2, -3, 2, -3]),
  (10, 24, &[1, 1, 2, -1, 2, 2, 2, 3, -2, -4, 3, -4]),
  (10, 25, &[1, 1, 1, 1, 2, -1, 2, 2, -3, 2, -3]),
  (10, 26, &[1, 1, 1, -2, 1, -2, -2, -2, -3, 2, -3]),
  (10, 27, &[1, 1, 1, 1, 2, -1, 2, -3, 2, -3, -3]),
  (10, 28, &[-1, -1, -2, 1, -2, -2, -3, 2, 4, -3, 4, 4]),
  (10, 29, &[1, 1, 1, -2, 1, 3, -2, -4, 3, -4]),
  (10, 30, &[1, 1, 2, -1, 2, 2, 3, -2, 3, -4, 3, -4]),
  (10, 31, &[1, 1, 1, 2, -1, -3, 2, -3, -3, -4, 3, -4]),
  (10, 32, &[-1, -1, -1, 2, -1, 2, 2, 3, -2, 3, 3]),
  (10, 33, &[1, 1, 2, -1, 2, -3, 2, -3, -3, -4, 3, -4]),
  (10, 34, &[-1, -1, -1, -2, 1, -2, -3, 2, 4, -3, 4, 4]),
  (10, 35, &[1, -2, 1, -2, -3, 2, 4, -3, -5, 4, -5]),
  (10, 36, &[1, 1, 1, 2, -1, 2, 3, -2, 3, -4, 3, -4]),
  (10, 37, &[1, 1, 1, 2, -1, -3, 2, -3, -4, 3, -4, -4]),
  (10, 38, &[1, 1, 1, 2, -1, 2, 2, 3, -2, -4, 3, -4]),
  (10, 39, &[1, 1, 1, 2, -1, 2, 2, 2, -3, 2, -3]),
  (10, 40, &[-1, -1, -1, -2, 1, -2, -2, 3, -2, 3, 3]),
  (10, 41, &[-1, 2, -1, 2, 2, -3, 2, 4, -3, 4]),
  (10, 42, &[1, 1, -2, 1, -2, 3, -2, -4, 3, -4]),
  (10, 43, &[1, 1, -2, 1, 3, -2, -4, 3, -4, -4]),
  (10, 44, &[1, 1, -2, 1, 3, -2, 3, -4, 3, -4]),
  (10, 45, &[1, -2, 1, -2, 3, -2, 3, -4, 3, -4]),
  (10, 46, &[-1, -1, -1, -1, -1, 2, -1, -1, -1, 2]),
  (10, 47, &[-1, -1, -1, -1, -1, 2, -1, -1, 2, 2]),
  (10, 48, &[1, 1, 1, 1, -2, -2, 1, -2, -2, -2]),
  (10, 49, &[1, 1, 1, 1, -2, 1, 3, 2, 2, 2, 3]),
  (10, 50, &[-1, -1, -2, 1, -2, -2, 3, -2, -2, -2, 3]),
  (10, 51, &[-1, -1, -2, 1, -2, -2, 3, -2, -2, 3, 3]),
  (10, 52, &[-1, -1, -1, 2, -1, -1, 2, 2, 3, -2, 3]),
  (10, 53, &[1, 1, 2, -1, 2, -3, 2, 4, 3, 3, 3, 4]),
  (10, 54, &[-1, -1, -1, 2, -1, -1, 2, 3, -2, 3, 3]),
  (10, 55, &[1, 1, 1, 2, -1, -3, 2, 4, 3, 3, 3, 4]),
  (10, 56, &[-1, -1, -1, -2, 1, -2, 3, -2, -2, -2, 3]),
  (10, 57, &[-1, -1, -1, -2, 1, -2, 3, -2, -2, 3, 3]),
  (10, 58, &[-1, 2, -1, -3, 2, 4, 3, 3, -5, 4, -5]),
  (10, 59, &[1, -2, 1, -2, 3, -2, -2, -4, 3, -4]),
  (10, 60, &[1, -2, 1, -2, -2, 3, -2, 3, 2, 4, -3, 4]),
  (10, 61, &[-1, -1, -1, 2, -1, -1, -1, 2, 3, -2, 3]),
  (10, 62, &[-1, -1, -1, -1, 2, -1, -1, -1, 2, 2]),
  (10, 63, &[1, 1, -2, 1, 3, 2, 2, 2, 3, 4, -3, 4]),
  (10, 64, &[-1, -1, -1, 2, -1, -1, -1, 2, 2, 2]),
  (10, 65, &[-1, -1, -2, 1, -2, 3, -2, -2, -2, 3, 3]),
  (10, 66, &[1, 1, 1, -2, 1, 3, 2, 2, 2, 3, 3]),
  (10, 67, &[1, 1, 1, 2, -1, 2, 3, -2, -2, -4, 3, 2, -4, 3]),
  (10, 68, &[-1, -1, 2, -1, 2, 2, 3, -2, -2, 4, -3, 2, 4, 3]),
  (10, 69, &[-1, -1, -2, 1, 3, -2, -1, -4, 3, -2, 3, -4]),
  (10, 70, &[1, -2, 1, 3, -2, -2, -2, -4, 3, -4]),
  (10, 71, &[1, 1, -2, 1, 3, -2, -2, -4, 3, -4]),
  (10, 72, &[-1, -1, -1, -1, -2, -2, 1, -2, 3, -2, 3]),
  (10, 73, &[1, 1, 2, -1, 2, 1, -3, 2, -3, 4, -3, 4]),
  (10, 74, &[1, 1, 2, -1, 2, 2, 3, -2, -2, -4, 3, 2, -4, 3]),
  (10, 75, &[-1, 2, -1, 2, -3, 2, 2, -4, 3, -2, -4, -3]),
  (10, 76, &[-1, -1, -1, -1, -2, 1, 3, -2, -2, -2, 3]),
  (10, 77, &[-1, -1, -1, -1, -2, 1, 3, -2, -2, 3, 3]),
  (10, 78, &[1, 1, 2, -1, 2, 1, -3, 2, 4, -3, 4, 4]),
  (10, 79, &[1, 1, 1, -2, -2, 1, 1, -2, -2, -2]),
  (10, 80, &[1, 1, 1, -2, 1, 1, 3, 2, 2, 2, 3]),
  (10, 81, &[-1, -1, 2, -1, -3, -2, -2, 4, 3, 3, 3, 4]),
  (10, 82, &[1, 1, 1, 1, -2, 1, -2, 1, -2, -2]),
  (10, 83, &[-1, -1, -2, 1, -2, 3, -2, -2, 3, -2, 3]),
  (10, 84, &[-1, -1, -1, -2, 1, 3, -2, -2, 3, -2, 3]),
  (10, 85, &[1, 1, 1, 1, -2, 1, 1, -2, 1, -2]),
  (10, 86, &[1, 1, -2, 1, -2, 1, -2, -2, -3, 2, -3]),
  (10, 87, &[-1, -1, -1, -2, 1, 3, -2, 3, -2, 3, 3]),
  (10, 88, &[1, -2, 1, 3, -2, 3, -2, -4, 3, -4]),
  (10, 89, &[1, -2, 1, -2, -3, 2, 1, 4, 3, -2, 3, 4]),
  (10, 90, &[1, 1, -2, 1, -2, -3, 2, 1, -3, -2, -2]),
  (10, 91, &[1, 1, 1, -2, 1, -2, -2, 1, -2, -2]),
  (10, 92, &[-1, -1, -1, -2, -2, 3, -2, 1, -2, 3, -2]),
  (10, 93, &[1, 1, -2, 1, 1, -2, 1, -2, -3, 2, -3]),
  (10, 94, &[-1, -1, -1, 2, -1, -1, 2, 2, -1, 2]),
  (10, 95, &[1, 1, -2, -2, 3, -2, 1, -2, -3, -3, -2]),
  (10, 96, &[1, -2, -1, 3, -2, -1, 3, -4, 3, -2, 3, -4]),
  (10, 97, &[-1, -1, -2, 1, -2, -1, 3, -2, 1, -2, -3, 4, -3, 4]),
  (10, 98, &[1, 1, 2, 2, -3, 2, -1, 2, 2, -3, 2]),
  (10, 99, &[1, 1, -2, 1, 1, -2, -2, 1, -2, -2]),
  (10, 100, &[1, 1, 1, -2, 1, 1, -2, 1, 1, -2]),
  (
    10,
    101,
    &[-1, -1, -1, -2, 1, -3, 2, -1, -3, -2, -2, -4, 3, -4],
  ),
  (10, 102, &[1, 1, -2, 1, 3, -2, 1, -2, -2, -3, -3]),
  (10, 103, &[1, 1, 2, -1, -3, 2, 2, -3, 2, 2, -3]),
  (10, 104, &[1, 1, 1, -2, -2, 1, -2, 1, -2, -2]),
  (10, 105, &[-1, -1, 2, -1, -3, -2, -2, 4, 3, -2, 3, 4]),
  (10, 106, &[-1, -1, -1, 2, -1, 2, -1, -1, 2, 2]),
  (10, 107, &[1, 1, -2, 1, -3, -2, -2, 4, -3, 2, -3, 4]),
  (10, 108, &[-1, -1, 2, -1, -1, -3, 2, -1, 2, 3, 3]),
  (10, 109, &[1, 1, -2, 1, -2, -2, 1, 1, -2, -2]),
  (10, 110, &[1, -2, 1, 3, 2, 2, 2, -4, -3, 2, -3, -4]),
  (10, 111, &[-1, -1, -2, -2, 3, -2, -2, 1, -2, 3, -2]),
  (10, 112, &[1, 1, 1, -2, 1, -2, 1, -2, 1, -2]),
  (10, 113, &[-1, -1, -1, -2, 3, -2, 1, -2, 3, -2, 3]),
  (10, 114, &[1, 1, 2, -1, -3, 2, -3, 2, -3, 2, -3]),
  (10, 115, &[-1, 2, -1, -3, -2, -2, 4, 3, -2, 3, 3, 4]),
  (10, 116, &[1, 1, -2, 1, 1, -2, 1, -2, 1, -2]),
  (10, 117, &[-1, -1, -2, -2, 3, -2, 1, -2, 3, -2, 3]),
  (10, 118, &[-1, -1, 2, -1, 2, -1, 2, 2, -1, 2]),
  (10, 119, &[1, 1, -2, 1, 3, -2, 1, -2, -3, -3, -2]),
  (10, 120, &[1, 1, 2, -1, -3, -2, 1, 4, 3, 2, 2, 3, 3, 4]),
  (10, 121, &[1, 1, 2, -3, 2, -1, 2, -3, 2, -3, 2]),
  (10, 122, &[-1, -1, -2, 3, -2, 1, 3, -2, 3, -2, 3]),
  (10, 123, &[1, -2, 1, -2, 1, -2, 1, -2, 1, -2]),
  (10, 124, &[-1, -1, -1, -1, -1, -2, -1, -1, -1, -2]),
  (10, 125, &[-1, -1, -1, -1, -1, 2, 1, 1, 1, 2]),
  (10, 126, &[1, 1, 1, 1, 1, 2, -1, -1, -1, 2]),
  (10, 127, &[1, 1, 1, 1, 1, 2, -1, -1, 2, 2]),
  (10, 128, &[-1, -1, -1, -2, -1, -1, -2, -2, -3, 2, -3]),
  (10, 129, &[-1, -1, -1, 2, 1, 1, -3, 2, 1, -3, 2]),
  (10, 130, &[-1, -1, -1, 2, 1, 1, 2, 2, 3, -2, 3]),
  (10, 131, &[1, 1, 1, 2, -1, -1, 2, 2, 3, -2, 3]),
  (10, 132, &[-1, -1, -1, 2, 1, 1, 2, 3, -2, 3, 3]),
  (10, 133, &[1, 1, 1, 2, -1, -1, 2, 3, -2, 3, 3]),
  (10, 134, &[-1, -1, -1, -2, -1, -1, -2, -3, 2, -3, -3]),
  (10, 135, &[-1, -1, -1, -2, 1, -2, 3, 2, 2, 2, 3]),
  (10, 136, &[-1, 2, -1, 2, 3, -2, -2, -4, 3, -4]),
  (10, 137, &[1, -2, 1, -2, 3, 2, 2, -4, 3, -4]),
  (10, 138, &[1, -2, 1, -2, -3, -2, -2, 4, -3, 4]),
  (10, 139, &[-1, -1, -1, -1, -2, -1, -1, -1, -2, -2]),
  (10, 140, &[-1, -1, -1, 2, 1, 1, 1, 2, 3, -2, 3]),
  (10, 141, &[-1, -1, -1, -1, 2, 1, 1, 1, 2, 2]),
  (10, 142, &[-1, -1, -1, -2, -1, -1, -1, -2, -3, 2, -3]),
  (10, 143, &[1, 1, 1, 1, 2, -1, -1, -1, 2, 2]),
  (10, 144, &[1, 1, 2, -1, 2, 1, -3, 2, 1, -3, -2]),
  (10, 145, &[1, 1, 2, -1, 2, 1, 3, 2, -1, 2, 3]),
  (10, 146, &[1, 1, -2, 1, -2, -1, 3, -2, 1, -2, 3]),
  (10, 147, &[-1, -1, -1, 2, -1, 2, 3, -2, 1, -2, 3]),
  (10, 148, &[1, 1, 1, 1, 2, -1, -1, 2, -1, 2]),
  (10, 149, &[1, 1, 1, 1, 2, -1, 2, -1, 2, 2]),
  (10, 150, &[-1, -1, -1, 2, -1, -1, -3, 2, 1, -3, -2]),
  (10, 151, &[-1, -1, -1, -2, 1, 1, -3, 2, -1, -3, 2]),
  (10, 152, &[1, 1, 1, 2, 2, 1, 1, 2, 2, 2]),
  (10, 153, &[1, 1, 1, 2, 1, 1, -3, -2, -2, -2, -3]),
  (10, 154, &[-1, -1, -2, 1, -2, -1, -3, -2, -2, -2, -3]),
  (10, 155, &[-1, -1, -1, -2, 1, 1, -2, 1, 1, -2]),
  (10, 156, &[1, 1, 1, -2, -1, -1, 3, 2, -1, 2, 3]),
  (10, 157, &[-1, -1, -1, -2, -2, 1, -2, 1, -2, -2]),
  (10, 158, &[1, 1, 1, 2, -1, -1, -3, -2, 1, -2, -3]),
  (10, 159, &[1, 1, 1, 2, -1, 2, -1, -1, 2, 2]),
  (10, 160, &[-1, -1, -1, -2, -1, -1, 3, -2, 1, -2, 3]),
  (10, 161, &[1, 1, 1, 2, -1, 2, 1, 1, 2, 2]),
  (10, 162, &[1, 1, 2, -1, -1, 2, 2, 1, -3, 2, -3]),
  (10, 163, &[-1, -1, 2, 1, 1, -3, -2, 1, -2, -2, -3]),
  (10, 164, &[-1, -1, 2, -1, 2, 2, 3, -2, 1, -2, 3]),
  (10, 165, &[-1, -1, -2, 1, 3, -2, 1, -2, -3, -3, -2]),
];

/// A knot `KnotData` knows.
#[derive(Clone)]
enum Knot {
  /// `{n, k}` in the Rolfsen table.
  Table(i128, i128),
  /// `{"TorusKnot", {p, q}}`.
  Torus(i128, i128),
  /// `{"PretzelKnot", {p1, p2, …}}`: twist columns of `p_i` half twists
  /// (negative for left-handed ones) set side by side and joined at the
  /// top and bottom.
  Pretzel(Vec<i128>),
}

fn as_i128(expr: &Expr) -> Option<i128> {
  match expr {
    Expr::Integer(n) => Some(*n),
    _ => None,
  }
}

/// Parse a `{"TorusKnot", {p, q}}` specification into its two coprime
/// winding numbers.
fn torus_knot_spec(expr: &Expr) -> Option<(i128, i128)> {
  let Expr::List(items) = expr else {
    return None;
  };
  if items.len() != 2 {
    return None;
  }
  let Expr::String(tag) = &items[0] else {
    return None;
  };
  if tag != "TorusKnot" {
    return None;
  }
  let Expr::List(pq) = &items[1] else {
    return None;
  };
  if pq.len() != 2 {
    return None;
  }
  let p = as_i128(&pq[0])?;
  let q = as_i128(&pq[1])?;
  if p < 1 || q < 1 || crate::functions::math_ast::gcd_i128(p, q) != 1 {
    return None;
  }
  Some((p, q))
}

/// Parse a `{"PretzelKnot", {p1, p2, …}}` specification. Only the twist
/// counts that close up into a single component (a knot, not a link) are
/// accepted: every column odd with an odd number of columns, or exactly
/// one even column.
fn pretzel_knot_spec(expr: &Expr) -> Option<Vec<i128>> {
  let Expr::List(items) = expr else {
    return None;
  };
  if items.len() != 2
    || !matches!(&items[0], Expr::String(t) if t == "PretzelKnot")
  {
    return None;
  }
  let Expr::List(twists) = &items[1] else {
    return None;
  };
  let twists: Vec<i128> = twists.iter().map(as_i128).collect::<Option<_>>()?;
  if twists.len() < 2 || twists.contains(&0) {
    return None;
  }
  let evens = twists.iter().filter(|p| *p % 2 == 0).count();
  let is_knot = (evens == 0 && twists.len() % 2 == 1) || evens == 1;
  is_knot.then_some(twists)
}

fn in_table(n: i128, k: i128) -> bool {
  TABLE_COUNTS
    .iter()
    .any(|&(cn, count)| cn == n && (1..=count).contains(&k))
}

/// Resolve a `KnotData` knot spec.
fn resolve(spec: &Expr) -> Option<Knot> {
  match spec {
    Expr::String(name) => NAMED_KNOTS
      .iter()
      .find(|(n, _, _)| n == name)
      .map(|&(_, (n, k), _)| Knot::Table(n, k)),
    Expr::List(items) if items.len() == 2 => {
      if let (Some(n), Some(k)) = (as_i128(&items[0]), as_i128(&items[1])) {
        return in_table(n, k).then_some(Knot::Table(n, k));
      }
      torus_knot_spec(spec)
        .map(|(p, q)| Knot::Torus(p, q))
        .or_else(|| pretzel_knot_spec(spec).map(Knot::Pretzel))
    }
    _ => None,
  }
}

/// A point in space.
type P3 = (f64, f64, f64);

impl Knot {
  /// `(p, q)` when the knot is a torus knot.
  fn torus(&self) -> Option<(i128, i128)> {
    match *self {
      Knot::Torus(p, q) => Some((p, q)),
      Knot::Table(n, k) => TABLE_TORUS_KNOTS
        .iter()
        .find(|(entry, _)| *entry == (n, k))
        .map(|&(_, pq)| pq),
      Knot::Pretzel(_) => None,
    }
  }

  /// The space curve, as a `{x, y, z}` formula in `#1`, written the way
  /// Wolfram's (held) pure function body reads.
  fn curve_formula(&self) -> Option<String> {
    if let Knot::Table(3, 1) = self {
      return Some(
        "{Sin[#1] + 2*Sin[2*#1], Cos[#1] - 2*Cos[2*#1], -Sin[3*#1]}"
          .to_string(),
      );
    }
    let (p, q) = self.torus()?;
    Some(format!(
      "{{(2 + Cos[{q}*#1])*Cos[{p}*#1], (2 + Cos[{q}*#1])*Sin[{p}*#1], \
       Sin[{q}*#1]}}"
    ))
  }

  /// The space curve, evaluated numerically at `t`.
  fn curve_point(&self, t: f64) -> Option<P3> {
    if let Knot::Table(3, 1) = self {
      return Some((
        t.sin() + 2.0 * (2.0 * t).sin(),
        t.cos() - 2.0 * (2.0 * t).cos(),
        -(3.0 * t).sin(),
      ));
    }
    let (p, q) = self.torus()?;
    Some(curve_point(p, q, t))
  }

  /// `n` points spread once around the closed space curve: at the
  /// parameters `2 Pi k/n` of a curve with a formula, evenly by arc
  /// length along a built pretzel.
  fn closed_curve(&self, n: usize) -> Option<Vec<P3>> {
    if let Knot::Pretzel(twists) = self {
      return Some(resample_closed(&pretzel_polyline(twists)?, n));
    }
    if self.curve_formula().is_none() {
      return Some(resample_closed(&braid_closure(&self.braid_word()?)?, n));
    }
    (0..n)
      .map(|i| {
        self.curve_point(2.0 * std::f64::consts::PI * i as f64 / n as f64)
      })
      .collect()
  }

  /// A braid whose closure is the knot, as Artin generator indices: `i`
  /// for strand `i` crossing over strand `i + 1`, `-i` for the inverse.
  fn braid_word(&self) -> Option<Vec<i128>> {
    if let Some((p, q)) = self.torus()
      && p >= 2
    {
      // The (p, q)-torus knot closes the braid (s_1 s_2 … s_(p-1))^q.
      return Some((0..q).flat_map(|_| 1..p).collect());
    }
    match self {
      Knot::Table(n, k) => TABLE_BRAID_WORDS
        .iter()
        .find(|&&(tn, tk, _)| (tn, tk) == (*n, *k))
        .map(|(_, _, word)| word.iter().map(|&g| g as i128).collect()),
      // Two twist columns close up like a two-strand twist of their
      // combined half twists: P(a, b) is the (2, a + b)-torus knot.
      Knot::Pretzel(twists) if twists.len() == 2 => {
        let total = twists[0] + twists[1];
        Some(vec![total.signum(); total.unsigned_abs() as usize])
      }
      _ => None,
    }
  }
}

/// The pretzel's columns of half twists, joined at the top and bottom
/// (neighbor to neighbor, and the two outer ends by one wide arc), traced
/// once around as a closed polyline. `None` when the pieces close up into
/// more than one loop.
fn pretzel_polyline(twists: &[i128]) -> Option<Vec<P3>> {
  use std::f64::consts::PI;
  const SPACING: f64 = 3.0; // between column centers
  const HALF_WIDTH: f64 = 0.6; // of a column
  const DEPTH: f64 = 0.4; // how far a twisting strand leaves the plane
  const TWIST_HEIGHT: f64 = 1.2; // per half twist
  const STEPS: usize = 24; // per half twist or arc
  let n = twists.len();
  let max_twists = twists.iter().map(|p| p.unsigned_abs()).max()? as f64;
  let height = TWIST_HEIGHT * max_twists;
  let center = |i: usize| SPACING * i as f64;

  let mut pieces: Vec<Vec<P3>> = Vec::new();
  for (i, &p) in twists.iter().enumerate() {
    let turns = p.unsigned_abs() as f64;
    let sign = p.signum() as f64;
    let steps = STEPS * p.unsigned_abs() as usize;
    for side in [-1.0, 1.0] {
      pieces.push(
        (0..=steps)
          .map(|k| {
            let s = k as f64 / steps as f64;
            let theta = PI * turns * s;
            (
              center(i) + side * HALF_WIDTH * theta.cos(),
              height * s,
              -side * sign * DEPTH * theta.sin(),
            )
          })
          .collect(),
      );
    }
  }
  // A half ellipse between two column ends, below the bottom or above
  // the top.
  let arc = |x0: f64, x1: f64, base: f64, depth: f64| -> Vec<P3> {
    (0..=STEPS)
      .map(|k| {
        let phi = PI * k as f64 / STEPS as f64;
        (
          f64::midpoint(x0, x1) - (x1 - x0) / 2.0 * phi.cos(),
          base + depth * phi.sin(),
          0.0,
        )
      })
      .collect()
  };
  for (base, dir) in [(0.0, -1.0), (height, 1.0)] {
    for i in 0..n - 1 {
      pieces.push(arc(
        center(i) + HALF_WIDTH,
        center(i + 1) - HALF_WIDTH,
        base,
        dir * 0.6,
      ));
    }
    pieces.push(arc(
      -HALF_WIDTH,
      center(n - 1) + HALF_WIDTH,
      base,
      dir * 2.5,
    ));
  }

  // Chain the pieces end to end.
  let same = |a: P3, b: P3| (a.0 - b.0).abs() + (a.1 - b.1).abs() < 1e-9;
  let mut used = vec![false; pieces.len()];
  used[0] = true;
  let mut path = pieces[0].clone();
  loop {
    let end = *path.last()?;
    let Some((idx, reversed)) =
      pieces.iter().enumerate().find_map(|(j, pc)| {
        if used[j] {
          None
        } else if same(pc[0], end) {
          Some((j, false))
        } else if same(*pc.last()?, end) {
          Some((j, true))
        } else {
          None
        }
      })
    else {
      break;
    };
    used[idx] = true;
    let mut next = pieces[idx].clone();
    if reversed {
      next.reverse();
    }
    path.extend(next.into_iter().skip(1));
  }
  if used.iter().any(|u| !u) || !same(path[0], *path.last()?) {
    return None;
  }
  path.pop();
  Some(path)
}

/// `n` points evenly spaced by arc length around a closed polyline.
fn resample_closed(path: &[P3], n: usize) -> Vec<P3> {
  let dist = |a: P3, b: P3| {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2) + (a.2 - b.2).powi(2)).sqrt()
  };
  let m = path.len();
  let mut cumulative = Vec::with_capacity(m + 1);
  cumulative.push(0.0);
  for i in 0..m {
    let last = cumulative[i];
    cumulative.push(last + dist(path[i], path[(i + 1) % m]));
  }
  let total = cumulative[m];
  let mut seg = 0;
  (0..n)
    .map(|k| {
      let target = total * k as f64 / n as f64;
      while cumulative[seg + 1] < target {
        seg += 1;
      }
      let (a, b) = (path[seg], path[(seg + 1) % m]);
      let len = cumulative[seg + 1] - cumulative[seg];
      let f = if len > 0.0 {
        (target - cumulative[seg]) / len
      } else {
        0.0
      };
      (
        a.0 + f * (b.0 - a.0),
        a.1 + f * (b.1 - a.1),
        a.2 + f * (b.2 - a.2),
      )
    })
    .collect()
}

fn eval_wl(src: &str) -> Result<Expr, InterpreterError> {
  let parsed = crate::functions::string_ast::parse_program_to_expr(src)?;
  crate::evaluator::evaluate_expr_to_expr(&parsed)
}

/// The knot's space curve as a pure function, `{x, y, z} &`.
fn space_curve(knot: &Knot) -> Option<Result<Expr, InterpreterError>> {
  Some(eval_wl(&format!("{} &", knot.curve_formula()?)))
}

/// `(p, q)`-torus knot space curve, evaluated numerically at `t`.
fn curve_point(p: i128, q: i128, t: f64) -> (f64, f64, f64) {
  let p = p as f64;
  let q = q as f64;
  let radial = 2.0 + (q * t).cos();
  (
    radial * (p * t).cos(),
    radial * (p * t).sin(),
    (q * t).sin(),
  )
}

/// The 3D mesh for `KnotData[…, "ImageData"]`: a tube swept around the
/// `(p, q)`-torus knot's space curve, as `{GraphicsComplex[points,
/// {Polygon[faces]}]}` — the shape `KnotData[…, "ImageData"]` returns in
/// real Wolfram (see its docs: `GraphicsComplex` mesh data for the 3D
/// knot picture). The mesh itself — vertex count, triangulation, tube
/// radius — is our own choice, not Wolfram's internal one, so (like
/// `SpaceCurve`) only the swept shape matches, not the exact coordinates.
fn image_data(knot: &Knot) -> Option<Expr> {
  let rings = knot_tube(knot)?;
  let n_around = rings[0].len();
  let points: Vec<Expr> = rings
    .iter()
    .flat_map(|ring| ring.iter().map(|&(p, _)| point3(p)))
    .collect();

  let n_along = rings.len();
  let mut faces: Vec<Expr> = Vec::with_capacity(n_along * n_around);
  for i in 0..n_along {
    let i_next = (i + 1) % n_along;
    for j in 0..n_around {
      let j_next = (j + 1) % n_around;
      let a = (i * n_around + j + 1) as i128;
      let b = (i * n_around + j_next + 1) as i128;
      let c = (i_next * n_around + j_next + 1) as i128;
      let d = (i_next * n_around + j + 1) as i128;
      faces.push(int_list(&[a, b, c, d]));
    }
  }

  let polygon = call1("Polygon", Expr::List(faces.into()));
  let complex = call(
    "GraphicsComplex",
    vec![Expr::List(points.into()), Expr::List(vec![polygon].into())],
  );
  Some(Expr::List(vec![complex].into()))
}

/// The rings of the tube mesh around the knot's closed space curve.
fn knot_tube(knot: &Knot) -> Option<Vec<Vec<(P3, P3)>>> {
  // Long pretzels and braid closures get more rings, so every half twist
  // and crossing stays round.
  let n_along = match knot {
    Knot::Pretzel(twists) => {
      16 * twists
        .iter()
        .map(|p| p.unsigned_abs() as usize + 2)
        .sum::<usize>()
    }
    _ if knot.curve_formula().is_none() => {
      (24 * knot.braid_word().map_or(0, |w| w.len())).max(96)
    }
    _ => 96,
  };
  let curve = knot.closed_curve(n_along)?;
  Some(tube_rings(&curve, true, 0.2))
}

/// A tube of the given radius around a path: one ring of
/// `(point, outward normal)` pairs per path point. A closed path's last
/// ring joins up with its first.
fn tube_rings(curve: &[P3], closed: bool, radius: f64) -> Vec<Vec<(P3, P3)>> {
  const N_AROUND: usize = 8;
  transported_frames(curve, closed)
    .into_iter()
    .zip(curve)
    .map(|(((ux, uy, uz), (vx, vy, vz)), &(cx, cy, cz))| {
      (0..N_AROUND)
        .map(|j| {
          let theta = 2.0 * std::f64::consts::PI * j as f64 / N_AROUND as f64;
          let (c, s) = (theta.cos(), theta.sin());
          let normal = (c * ux + s * vx, c * uy + s * vy, c * uz + s * vz);
          let point = (
            cx + radius * normal.0,
            cy + radius * normal.1,
            cz + radius * normal.2,
          );
          (point, normal)
        })
        .collect()
    })
    .collect()
}

/// The faces of a tube mesh, each its own quadrilateral
/// `Polygon[corners, VertexNormals -> normals]`, ring after ring along
/// the path.
fn tube_polygons(rings: &[Vec<(P3, P3)>], closed: bool) -> Vec<Expr> {
  let n_along = rings.len();
  let segments = if closed { n_along } else { n_along - 1 };
  let mut polygons = Vec::with_capacity(segments * 8);
  for i in 0..segments {
    let (ring, next) = (&rings[i], &rings[(i + 1) % n_along]);
    let n_around = ring.len();
    for j in 0..n_around {
      let j_next = (j + 1) % n_around;
      let corners = [ring[j], ring[j_next], next[j_next], next[j]];
      polygons.push(call(
        "Polygon",
        vec![
          Expr::List(corners.iter().map(|&(p, _)| point3(p)).collect()),
          rule(
            "VertexNormals",
            Expr::List(corners.iter().map(|&(_, n)| point3(n)).collect()),
          ),
        ],
      ));
    }
  }
  polygons
}

/// An orthonormal `(normal, binormal)` pair across the tangent at every
/// point of a closed curve, carried along by parallel transport so the
/// tube's rings do not spin from one to the next; the small twist left
/// over once around is spread evenly over the whole curve so the tube
/// closes up seamlessly.
fn transported_frames(curve: &[P3], closed: bool) -> Vec<(P3, P3)> {
  let n = curve.len();
  let sub = |a: P3, b: P3| (a.0 - b.0, a.1 - b.1, a.2 - b.2);
  let dot = |a: P3, b: P3| a.0 * b.0 + a.1 * b.1 + a.2 * b.2;
  let cross = |a: P3, b: P3| {
    (
      a.1 * b.2 - a.2 * b.1,
      a.2 * b.0 - a.0 * b.2,
      a.0 * b.1 - a.1 * b.0,
    )
  };
  let unit = |a: P3| normalize(a.0, a.1, a.2);
  // The normal `u` carried over onto the plane across tangent `t`.
  let project = |u: P3, t: P3| {
    let d = dot(u, t);
    unit((u.0 - d * t.0, u.1 - d * t.1, u.2 - d * t.2))
  };
  let tangents: Vec<P3> = (0..n)
    .map(|i| {
      if closed {
        unit(sub(curve[(i + 1) % n], curve[(i + n - 1) % n]))
      } else {
        unit(sub(curve[(i + 1).min(n - 1)], curve[i.saturating_sub(1)]))
      }
    })
    .collect();

  let t0 = tangents[0];
  let reference = if t0.0.abs() < 0.9 {
    (1.0, 0.0, 0.0)
  } else {
    (0.0, 1.0, 0.0)
  };
  let mut normals = vec![unit(cross(t0, reference))];
  for t in &tangents[1..] {
    let last = *normals.last().unwrap();
    normals.push(project(last, *t));
  }
  // How far the normal has turned about t0 after one lap.
  let back = project(*normals.last().unwrap(), t0);
  let u0 = normals[0];
  let twist = if closed {
    dot(cross(u0, back), t0).atan2(dot(u0, back))
  } else {
    0.0
  };

  (0..n)
    .map(|i| {
      let t = tangents[i];
      let u = normals[i];
      let v = cross(t, u);
      let angle = -twist * i as f64 / n as f64;
      let (c, s) = (angle.cos(), angle.sin());
      let u = (c * u.0 + s * v.0, c * u.1 + s * v.1, c * u.2 + s * v.2);
      (u, cross(t, u))
    })
    .collect()
}

fn normalize(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
  let len = (x * x + y * y + z * z).sqrt();
  (x / len, y / len, z / len)
}

/// `KnotData[knot]`: the knot as a shaded tube, the way wolframscript
/// draws it — a `GraphicsGroup` holding the list of the tube's faces, in
/// order along the knot, so code can recolor stretches of the knot.
fn knot_graphics(knot: &Knot) -> Option<Expr> {
  let faces = tube_polygons(&knot_tube(knot)?, true);
  Some(call(
    "Graphics3D",
    vec![
      Expr::List(
        vec![
          call1("EdgeForm", Expr::List(vec![].into())),
          tube_color(),
          call1(
            "GraphicsGroup",
            Expr::List(vec![Expr::List(faces.into())].into()),
          ),
        ]
        .into(),
      ),
      rule("Boxed", Expr::Identifier("False".into())),
      rule("ViewPoint", Expr::Identifier("Above".into())),
    ],
  ))
}

/// The knot's tube color in `"Image"` and `"BraidImage"`.
fn tube_color() -> Expr {
  call(
    "RGBColor",
    vec![Expr::Real(0.24), Expr::Real(0.6), Expr::Real(0.8)],
  )
}

/// `KnotData[knot, "Image"]`: the Graphics3D of the tube mesh, nested and
/// styled as wolframscript's picture holds it.
fn knot_image(knot: &Knot) -> Option<Expr> {
  let mesh = image_data(knot)?;
  let group: Vec<Expr> =
    vec![tube_color(), call1("AbsoluteThickness", Expr::Integer(2))]
      .into_iter()
      .chain(match &mesh {
        Expr::List(items) => items.to_vec(),
        other => vec![other.clone()],
      })
      .collect();
  Some(call(
    "Graphics3D",
    vec![
      Expr::List(
        vec![Expr::List(vec![Expr::List(group.into())].into())].into(),
      ),
      rule("Boxed", Expr::Identifier("False".into())),
      rule("ViewPoint", Expr::Identifier("Above".into())),
    ],
  ))
}

fn rule(name: &str, value: Expr) -> Expr {
  call("Rule", vec![Expr::Identifier(name.into()), value])
}

fn point2(x: f64, y: f64) -> Expr {
  Expr::List(vec![Expr::Real(x), Expr::Real(y)].into())
}

fn point3((x, y, z): P3) -> Expr {
  Expr::List(vec![Expr::Real(x), Expr::Real(y), Expr::Real(z)].into())
}

fn line2(points: &[(f64, f64)]) -> Expr {
  call1(
    "Line",
    Expr::List(points.iter().map(|&(x, y)| point2(x, y)).collect()),
  )
}

/// A 2D line drawing: thick black lines in a `Graphics`.
fn line_drawing(lines: Vec<Expr>) -> Expr {
  let mut items = vec![call1("AbsoluteThickness", Expr::Integer(2))];
  items.extend(lines);
  call1("Graphics", Expr::List(items.into()))
}

/// `KnotData[knot, "KnotDiagram"]`: the space curve projected onto the
/// xy plane, the lower strand of every crossing broken around the upper
/// one.
fn knot_diagram(knot: &Knot) -> Option<Expr> {
  const SAMPLES: usize = 720;
  let curve = knot.closed_curve(SAMPLES)?;
  let n = curve.len();

  // Arc length position of every sample, and the curve's extent.
  let mut arc = Vec::with_capacity(n + 1);
  arc.push(0.0);
  for i in 0..n {
    let (a, b) = (curve[i], curve[(i + 1) % n]);
    arc.push(arc[i] + ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt());
  }
  let total = arc[n];
  let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
  for p in &curve {
    lo = (lo.0.min(p.0), lo.1.min(p.1));
    hi = (hi.0.max(p.0), hi.1.max(p.1));
  }
  let gap = 0.035 * ((hi.0 - lo.0).powi(2) + (hi.1 - lo.1).powi(2)).sqrt();

  // Where along the curve each under-crossing strand passes.
  let mut unders: Vec<f64> = Vec::new();
  for i in 0..n {
    for j in i + 2..n {
      if i == 0 && j == n - 1 {
        continue;
      }
      let (a0, a1) = (curve[i], curve[(i + 1) % n]);
      let (b0, b1) = (curve[j], curve[(j + 1) % n]);
      let (dax, day) = (a1.0 - a0.0, a1.1 - a0.1);
      let (dbx, dby) = (b1.0 - b0.0, b1.1 - b0.1);
      let denom = dax * dby - day * dbx;
      if denom.abs() < 1e-12 {
        continue;
      }
      let (ox, oy) = (b0.0 - a0.0, b0.1 - a0.1);
      let s = (ox * dby - oy * dbx) / denom;
      let t = (ox * day - oy * dax) / denom;
      if !(0.0..1.0).contains(&s) || !(0.0..1.0).contains(&t) {
        continue;
      }
      let za = a0.2 + s * (a1.2 - a0.2);
      let zb = b0.2 + t * (b1.2 - b0.2);
      unders.push(if za < zb {
        arc[i] + s * (arc[i + 1] - arc[i])
      } else {
        arc[j] + t * (arc[j + 1] - arc[j])
      });
    }
  }
  let in_gap = |pos: f64| {
    unders.iter().any(|&u| {
      let d = (pos - u).abs();
      d.min(total - d) < gap
    })
  };

  // Runs of the samples outside every gap, the run through the start
  // joined to the one through the end.
  let mut runs: Vec<Vec<(f64, f64)>> = Vec::new();
  let mut current: Vec<(f64, f64)> = Vec::new();
  for i in 0..n {
    if in_gap(arc[i]) {
      if current.len() > 1 {
        runs.push(std::mem::take(&mut current));
      }
      current.clear();
    } else {
      current.push((curve[i].0, curve[i].1));
    }
  }
  if !in_gap(arc[0]) {
    current.push((curve[0].0, curve[0].1));
    if !runs.is_empty() && !in_gap(arc[n - 1]) {
      let first = runs.remove(0);
      current.extend(first.into_iter().skip(1));
    }
  }
  if current.len() > 1 {
    runs.push(current);
  }
  Some(line_drawing(runs.iter().map(|r| line2(r)).collect()))
}

/// The path of every strand through the braid, top to bottom: strand
/// positions `0 … m-1` across, one unit down per crossing; a crossing
/// strand eases sideways and bows out of the plane, toward the viewer
/// (negative y) when it is the upper one.
fn braid_strands(word: &[i128]) -> Vec<Vec<P3>> {
  const STEPS: usize = 16;
  const BOW: f64 = 0.3;
  let strands = word
    .iter()
    .map(|g| g.unsigned_abs() as usize)
    .max()
    .unwrap_or(0)
    + 1;
  // positions[k] = the strand at position k.
  let mut positions: Vec<usize> = (0..strands).collect();
  let mut paths: Vec<Vec<P3>> =
    (0..strands).map(|k| vec![(k as f64, 0.0, 0.0)]).collect();
  for (level, &g) in word.iter().enumerate() {
    let left = g.unsigned_abs() as usize - 1;
    for pos in 0..strands {
      let strand = positions[pos];
      let target = if pos == left {
        left + 1
      } else if pos == left + 1 {
        left
      } else {
        pos
      };
      // Positive generators carry the left strand over the right one.
      let over = (pos == left) == (g > 0);
      for k in 1..=STEPS {
        let s = k as f64 / STEPS as f64;
        let ease = (1.0 - (std::f64::consts::PI * s).cos()) / 2.0;
        let x = pos as f64 + (target as f64 - pos as f64) * ease;
        let bow = if target == pos {
          0.0
        } else {
          let lift = BOW * (std::f64::consts::PI * s).sin();
          if over { -lift } else { lift }
        };
        paths[strand].push((x, bow, -(level as f64 + s)));
      }
    }
    positions.swap(left, left + 1);
  }
  paths
}

/// The closure of a braid: its strands laid around a ring, the top of
/// the braid joined to its bottom, traced once around as a closed
/// polyline. The strand positions become concentric circles; each
/// crossing's upper strand passes above (positive z) the lower one. `None`
/// when the strands close up into more than one loop.
fn braid_closure(word: &[i128]) -> Option<Vec<P3>> {
  use std::f64::consts::PI;
  let paths = braid_strands(word);
  let strands = paths.len();
  let length = word.len() as f64;
  let center = (strands as f64 - 1.0) / 2.0;
  // Wide enough that the innermost circle stays clear of the middle and
  // every crossing gets room along the ring.
  let radius = (center + 1.5).max(1.5 * length / (2.0 * PI));
  let mut curve = Vec::new();
  let mut start = 0;
  for traced in 1..=strands {
    let path = &paths[start];
    for &(x, bow, z) in &path[..path.len() - 1] {
      let angle = 2.0 * PI * -z / length;
      let r = radius + x - center;
      curve.push((r * angle.cos(), r * angle.sin(), -bow));
    }
    start = path.last()?.0.round() as usize;
    if start == 0 {
      return (traced == strands).then_some(curve);
    }
  }
  None
}

/// `KnotData[knot, "BraidImage"]`: a tube along every strand of the
/// braid, from the top (z = 0) down two units per crossing, each strand's
/// faces (`Polygon[corners, VertexNormals -> normals]`) in a
/// `GraphicsGroup` of its own. The braid is tall next to its width, so it
/// still reads as a braid when bent around into its closure.
fn braid_image(word: &[i128]) -> Expr {
  const STRETCH: f64 = 2.0;
  let tubes = braid_strands(word).into_iter().map(|path| {
    let path: Vec<P3> = path
      .into_iter()
      .map(|(x, y, z)| (x, y, STRETCH * z))
      .collect();
    let faces = tube_polygons(&tube_rings(&path, false, 0.15), false);
    call1("GraphicsGroup", Expr::List(faces.into()))
  });
  let mut group =
    vec![call1("EdgeForm", Expr::List(vec![].into())), tube_color()];
  group.extend(tubes);
  call(
    "Graphics3D",
    vec![
      Expr::List(group.into()),
      rule("Boxed", Expr::Identifier("False".into())),
      rule("ViewPoint", Expr::Identifier("Front".into())),
    ],
  )
}

/// The braid drawn flat, one list of lines per strand: the strand broken
/// wherever it is the lower one of a crossing.
fn braid_diagram_lines(word: &[i128]) -> Vec<Vec<Vec<(f64, f64)>>> {
  const GAP: f64 = 0.15; // half the break, in curve parameter
  let deepest = 0.3 * (std::f64::consts::PI * GAP).cos();
  braid_strands(word)
    .into_iter()
    .map(|path| {
      // Cut the path wherever it dips behind (positive y) past
      // mid-crossing.
      let mut pieces: Vec<Vec<(f64, f64)>> = vec![Vec::new()];
      for (x, bow, z) in path {
        if bow > deepest {
          if pieces.last().is_some_and(|p| !p.is_empty()) {
            pieces.push(Vec::new());
          }
        } else {
          pieces.last_mut().unwrap().push((x, z));
        }
      }
      pieces.into_iter().filter(|p| p.len() > 1).collect()
    })
    .collect()
}

/// `KnotData[knot, "BraidDiagram"]`: the braid's lines in a `Graphics`.
fn braid_diagram(word: &[i128]) -> Expr {
  line_drawing(
    braid_diagram_lines(word)
      .iter()
      .flatten()
      .map(|piece| line2(piece))
      .collect(),
  )
}

/// `KnotData[knot, "BraidDiagramData"]`: the braid's lines as graphics
/// primitives, one entry per strand — a `Line` holding the strand's
/// pieces — so each strand can be styled on its own.
fn braid_diagram_data(word: &[i128]) -> Expr {
  Expr::List(
    braid_diagram_lines(word)
      .into_iter()
      .map(|pieces| {
        let parts: Vec<Expr> = pieces
          .iter()
          .map(|piece| piece.iter().map(|&(x, y)| point2(x, y)).collect())
          .map(Expr::List)
          .collect();
        call1("Line", Expr::List(parts.into()))
      })
      .collect(),
  )
}

/// Crossing number: the table's `n`, or for a `(p, q)`-torus knot
/// `min(p(q-1), q(p-1))`, a proven theorem for torus knots.
fn crossing_number(knot: &Knot) -> Option<Expr> {
  match *knot {
    Knot::Table(n, _) => Some(Expr::Integer(n)),
    Knot::Torus(p, q) => Some(Expr::Integer((p * (q - 1)).min(q * (p - 1)))),
    Knot::Pretzel(_) => None,
  }
}

/// The other properties of Wolfram's knots.
static UNSUPPORTED_PROPERTIES: &[&str] = &[
  "AlexanderPolynomial",
  "AlternateNames",
  "Alternating",
  "Amphichiral",
  "ArfInvariant",
  "BLMHoPolynomial",
  "BoundaryMeshRegion",
  "BracketPolynomial",
  "BraidImageData",
  "BraidIndex",
  "BraidWordNotation",
  "BridgeIndex",
  "Chiral",
  "Classes",
  "ColoringNumberSet",
  "Composite",
  "ConcordanceOrder",
  "ConwayNotation",
  "ConwayPolynomial",
  "ConwayString",
  "DegreeThreeVassiliev",
  "DegreeTwoVassiliev",
  "Determinant",
  "DowkerList",
  "DowkerNotation",
  "Genus",
  "HOMFLYPolynomial",
  "Hyperbolic",
  "HyperbolicVolume",
  "Information",
  "Invertible",
  "JonesPolynomial",
  "KauffmanPolynomial",
  "KnotDiagramData",
  "MeshRegion",
  "NakanishiIndex",
  "Nonalternating",
  "Nonhyperbolic",
  "Noninvertible",
  "Nonsatellite",
  "Nontorus",
  "OzsvathSzaboTau",
  "Polyhedron",
  "Prime",
  "Region",
  "Satellite",
  "SeifertMatrix",
  "Signature",
  "SmoothFourGenus",
  "StickNumber",
  "SuperbridgeIndex",
  "ThurstonBennequin",
  "TopologicalFourGenus",
  "Torus",
  "UnknottingNumber",
];

static PROPERTIES: &[&str] = &[
  "AlexanderBriggsList",
  "AlexanderBriggsNotation",
  "BraidDiagram",
  "BraidDiagramData",
  "BraidImage",
  "BraidWord",
  "CrossingNumber",
  "Image",
  "ImageData",
  "KnotDiagram",
  "Name",
  "SpaceCurve",
  "StandardName",
];

fn string_list(items: &[&str]) -> Expr {
  Expr::List(items.iter().map(|s| str_expr(s)).collect())
}

fn int_list(items: &[i128]) -> Expr {
  Expr::List(items.iter().map(|&i| Expr::Integer(i)).collect())
}

fn pair(a: i128, b: i128) -> Expr {
  Expr::List(vec![Expr::Integer(a), Expr::Integer(b)].into())
}

fn not_applicable() -> Expr {
  call1("Missing", str_expr("NotApplicable"))
}

pub fn knot_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("KnotData", args));

  // `KnotData[]` — the knots with a standard name.
  if args.is_empty() {
    let names: Vec<&str> = NAMED_KNOTS.iter().map(|(n, _, _)| *n).collect();
    return Ok(string_list(&names));
  }

  // `KnotData[All]` — every knot of the table.
  if let Some(Expr::Identifier(sym)) = args.first()
    && sym == "All"
    && args.len() == 1
  {
    return Ok(Expr::List(
      TABLE_COUNTS
        .iter()
        .flat_map(|&(n, count)| (1..=count).map(move |k| pair(n, k)))
        .collect(),
    ));
  }

  // `KnotData["Properties"]` — handled before `resolve` so this reserved
  // string isn't reported as an unknown entity.
  if let Some(Expr::String(kind)) = args.first()
    && args.len() == 1
    && kind == "Properties"
  {
    return Ok(string_list(PROPERTIES));
  }

  let spec = &args[0];
  let Some(knot) = resolve(spec) else {
    if matches!(spec, Expr::String(_) | Expr::List(_) | Expr::Integer(_)) {
      let shown =
        crate::syntax::format_expr(spec, crate::syntax::ExprForm::Output);
      crate::emit_message(&format!(
        "KnotData::notent: {shown} is not a known entity, class or tag for \
         KnotData. Use KnotData[] for a list of entities."
      ));
    }
    return unevaluated();
  };

  match args.len() {
    1 => knot_graphics(&knot).map_or_else(unevaluated, Ok),
    2 => {
      let Expr::String(property) = &args[1] else {
        return unevaluated();
      };
      let named = match knot {
        Knot::Table(n, k) => NAMED_KNOTS.iter().find(|(_, e, _)| *e == (n, k)),
        _ => None,
      };
      let found = |value: Option<Expr>| value.map_or_else(unevaluated, Ok);
      match (property.as_str(), &knot) {
        ("SpaceCurve", _) => space_curve(&knot).unwrap_or_else(unevaluated),
        ("ImageData", _) => found(image_data(&knot)),
        ("Image", _) => found(knot_image(&knot)),
        ("KnotDiagram", Knot::Table(0, _)) => {
          Ok(call("Missing", vec![str_expr("NotAvailable")]))
        }
        ("KnotDiagram", _) => found(knot_diagram(&knot)),
        ("BraidWord", _) => found(knot.braid_word().map(|w| int_list(&w))),
        // The closure of a single crossing is the unknot.
        ("BraidImage", Knot::Table(0, _)) => Ok(braid_image(&[1])),
        ("BraidImage", _) => found(knot.braid_word().map(|w| braid_image(&w))),
        ("BraidDiagram", _) => {
          found(knot.braid_word().map(|w| braid_diagram(&w)))
        }
        ("BraidDiagramData", _) => {
          found(knot.braid_word().map(|w| braid_diagram_data(&w)))
        }
        ("CrossingNumber", _) => found(crossing_number(&knot)),
        ("AlexanderBriggsList", &Knot::Table(n, k)) => Ok(pair(n, k)),
        ("AlexanderBriggsNotation", &Knot::Table(n, k)) => {
          Ok(call("Subscript", vec![Expr::Integer(n), Expr::Integer(k)]))
        }
        (
          "AlexanderBriggsList" | "AlexanderBriggsNotation",
          Knot::Torus(..),
        ) => Ok(not_applicable()),
        ("StandardName", &Knot::Table(n, k)) => Ok(match named {
          Some((name, _, _)) => str_expr(name),
          None => Expr::List(vec![str_expr("Knot"), pair(n, k)].into()),
        }),
        ("StandardName", &Knot::Torus(p, q)) => {
          Ok(Expr::List(vec![str_expr("TorusKnot"), pair(p, q)].into()))
        }
        ("StandardName", Knot::Pretzel(twists)) => Ok(Expr::List(
          vec![str_expr("PretzelKnot"), int_list(twists)].into(),
        )),
        ("Name", &Knot::Table(n, k)) => Ok(Expr::String(match named {
          Some((_, _, name)) => name.to_string(),
          None => format!("knot {n}-{k}"),
        })),
        ("Name", &Knot::Torus(p, q)) => {
          Ok(Expr::String(format!("({p},{q})-torus knot")))
        }
        (unknown, _)
          if !PROPERTIES.contains(&unknown)
            && !UNSUPPORTED_PROPERTIES.contains(&unknown) =>
        {
          crate::emit_message(&if matches!(spec, Expr::String(_)) {
            crate::syntax::format_message_slots(
              "KnotData::notent: {} is not a known entity, class or tag for \
               KnotData. Use KnotData[] for a list of entities.",
              &[spec],
            )
          } else {
            format!(
              "KnotData::notprop: {unknown} is not a known property for \
               KnotData. Use KnotData[\"Properties\"] for a list of \
               properties."
            )
          });
          unevaluated()
        }
        _ => unevaluated(),
      }
    }
    _ => unevaluated(),
  }
}
