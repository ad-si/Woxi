//! Minimal built-in named-graph knowledge base.
//!
//! Woxi has no connection to the Wolfram Knowledgebase's graph atlas (which
//! enumerates ~12500 graphs), but a self-contained, deterministic slice of it
//! is easy to bundle. This backs `GraphData[]` (every known name),
//! `GraphData[spec]` (the `Graph[...]` object), and
//! `GraphData[spec, "property"]`.
//!
//! Both of Wolfram's spellings are supported: the *named* entities
//! (`"PetersenGraph"`, `"CubicalGraph"`, …) and the *parametrized* specs
//! (`{"Complete", n}`, `{"Cycle", n}`, `{"Path", n}`, `{"Star", n}`,
//! `{"Wheel", n}`, `{"CompleteBipartite", {m, k}}`). Names Wolfram does not
//! have — Woxi used to invent `"CompleteGraphK4"`, `"CycleGraphC6"` and
//! friends — are *not* accepted: an unknown entity leaves the call
//! unevaluated after a `GraphData::notent` message, exactly as wolframscript
//! does. Vertex labelings and hence `"EdgeRules"` follow the
//! Knowledgebase's, so the two agree entry for entry over the covered slice.

use super::*;

/// A graph this module knows how to build. Named entities that *are* one of
/// the parametrized families (a tetrahedral graph is `K4`) are stored as that
/// family, so the two spellings can never produce different edges.
#[derive(Clone, PartialEq, Eq)]
enum GraphSpec {
  /// A one-off named graph, held as its 1-based edge list.
  Special(&'static str),
  Complete(usize),
  Cycle(usize),
  Path(usize),
  Star(usize),
  Wheel(usize),
  CompleteBipartite(usize, usize),
  /// A ladder of `n` rungs whose ends are joined with a half twist.
  MoebiusLadder(usize),
  /// The n-gonal prism: two n-cycles joined by rungs.
  Prism(usize),
  /// The n-gonal antiprism: two n-cycles joined by a zigzag band.
  Antiprism(usize),
  /// The skeleton of a solid PolyhedronData knows, by its graph name.
  Skeleton(&'static str),
  /// Two `n`-cliques joined by a bridge between their last vertices.
  Barbell(usize),
  /// `n` vertices on a cycle, each joined to the ones `jumps` steps away.
  Circulant(usize, Vec<usize>),
  /// An indexed member of a family Woxi has no rule for, held as a table
  /// keyed by its spec's `InputForm`.
  Tabulated(&'static str),
}

/// Indexed family members carried as tables: the spec's `InputForm`, the
/// readable name, the vertex count, the 1-based edge list and the
/// Knowledgebase embedding (as `InputForm`), `None` where Woxi does not carry
/// it (the graph then falls back to the generic layout).
type TabulatedGraph = (
  &'static str,
  &'static str,
  usize,
  &'static [(usize, usize)],
  Option<&'static str>,
);

static TABULATED_GRAPHS: &[TabulatedGraph] = &[
  (
    r#"{"Configuration", {{9, 3}, 1}}"#,
    "(9,3)\u{2010}configuration graph 1",
    9,
    &[
      (1, 5),
      (1, 8),
      (1, 9),
      (2, 5),
      (2, 6),
      (2, 7),
      (3, 4),
      (3, 5),
      (3, 6),
      (3, 8),
      (3, 9),
      (4, 7),
      (4, 8),
      (5, 9),
      (6, 7),
      (6, 8),
      (6, 9),
      (7, 9),
    ],
    Some(
      "{{0, 0}, {1/2, Sqrt[3]/2}, {1/2, (-2*Sqrt[3] + Sqrt[15])/2}, {1, 0}, \
     {(3 - Sqrt[5])/4, (3*Sqrt[3] - Sqrt[15])/4}, \
     {(3*(3 - Sqrt[5]))/4, (3*Sqrt[3] - Sqrt[15])/4}, \
     {(5 - Sqrt[5])/4, (-Sqrt[3] + Sqrt[15])/4}, {(-1 + Sqrt[5])/2, 0}, \
     {(-5 + 3*Sqrt[5])/4, (3*Sqrt[3] - Sqrt[15])/4}}",
    ),
  ),
  // The smallest barbell is numbered differently from the rest of the
  // family: its cliques are {1, 3, 5} and {2, 4, 6}, bridged by 1-6.
  (
    r#"{"Barbell", 3}"#,
    "3\u{2010}barbell graph",
    6,
    &[(1, 3), (1, 5), (1, 6), (2, 4), (2, 6), (3, 5), (4, 6)],
    Some(
      "{{-1/2, 0}, {2, -1/2*Sqrt[3]}, {-2, Sqrt[3]/2}, {2, Sqrt[3]/2}, \
     {-2, -1/2*Sqrt[3]}, {1/2, 0}}",
    ),
  ),
  // Heptahedral graphs are the polyhedral graphs on 7 vertices, numbered
  // as the Knowledgebase does.
  (
    r#"{"Heptahedral", 6}"#,
    "heptahedral graph 6",
    7,
    &[
      (1, 4),
      (1, 5),
      (1, 7),
      (2, 4),
      (2, 6),
      (2, 7),
      (3, 5),
      (3, 6),
      (3, 7),
      (4, 6),
      (4, 7),
      (5, 6),
      (5, 7),
      (6, 7),
    ],
    None,
  ),
  (
    r#"{"Heptahedral", 26}"#,
    "heptahedral graph 26",
    7,
    &[
      (1, 3),
      (1, 5),
      (1, 6),
      (1, 7),
      (2, 4),
      (2, 5),
      (2, 6),
      (2, 7),
      (3, 5),
      (3, 7),
      (4, 6),
      (4, 7),
      (5, 7),
    ],
    None,
  ),
];

/// The Knowledgebase embeddings (as `InputForm`) of named entities and of
/// the family members whose stored form differs from their family's rule
/// in `coordinates` (a different layout, or the same points written in
/// other radicals), keyed by the canonical spec's `InputForm` (a name for
/// a named entity).
static KB_COORDINATES: &[(&str, &str)] = &[
  (
    "BislitCube",
    "{{0, 1}, {0, 0}, {-1/2, 3/2}, {-1/2, 1/2}, {1, 1}, {1, 0}, {1/2, 3/2}, \
     {1/2, 1/2}}",
  ),
  (r#"{"Complete", 1}"#, "{{0, 0}}"),
  (
    r#"{"Complete", 4}"#,
    "{{-1/2*Sqrt[3], -1/2}, {Sqrt[3]/2, -1/2}, {0, 1}, {0, 0}}",
  ),
  (
    r#"{"Complete", 5}"#,
    "{{Sqrt[5/8 - Sqrt[5]/8], (-1 - Sqrt[5])/4}, \
     {Sqrt[5/8 + Sqrt[5]/8], (-1 + Sqrt[5])/4}, {0, 1}, \
     {-1/2*Sqrt[(5 + Sqrt[5])/2], (-1 + Sqrt[5])/4}, \
     {-Sqrt[5/8 - Sqrt[5]/8], (-1 - Sqrt[5])/4}}",
  ),
  (
    r#"{"Complete", 6}"#,
    "{{-1/2, -1/2*Sqrt[3]}, {1/2, -1/2*Sqrt[3]}, {1, 0}, {1/2, Sqrt[3]/2}, \
     {-1/2, Sqrt[3]/2}, {-1, 0}}",
  ),
  (
    r#"{"Complete", 10}"#,
    "{{(-1 + Sqrt[5])/4, -1/2*Sqrt[(5 + Sqrt[5])/2]}, \
     {(1 + Sqrt[5])/4, Root[5 - 20*#1^2 + 16*#1^4 & , 2, 0]}, {1, 0}, \
     {(1 + Sqrt[5])/4, Sqrt[5/8 - Sqrt[5]/8]}, \
     {(-1 + Sqrt[5])/4, Sqrt[5/8 + Sqrt[5]/8]}, \
     {(1 - Sqrt[5])/4, Sqrt[5/8 + Sqrt[5]/8]}, \
     {(-1 - Sqrt[5])/4, Sqrt[5/8 - Sqrt[5]/8]}, {-1, 0}, \
     {(-1 - Sqrt[5])/4, Root[5 - 20*#1^2 + 16*#1^4 & , 2, 0]}, \
     {(1 - Sqrt[5])/4, -1/2*Sqrt[(5 + Sqrt[5])/2]}}",
  ),
  (
    r#"{"Complete", 12}"#,
    "{{Sqrt[2 - Sqrt[3]]/2, -1/2*Sqrt[2 + Sqrt[3]]}, \
     {1/Sqrt[2], -(1/Sqrt[2])}, {Sqrt[2 + Sqrt[3]]/2, (Sqrt[2] - Sqrt[6])/4}, \
     {Sqrt[2 + Sqrt[3]]/2, Sqrt[2 - Sqrt[3]]/2}, {1/Sqrt[2], 1/Sqrt[2]}, \
     {Sqrt[2 - Sqrt[3]]/2, Sqrt[2 + Sqrt[3]]/2}, \
     {(Sqrt[2] - Sqrt[6])/4, Sqrt[2 + Sqrt[3]]/2}, \
     {-(1/Sqrt[2]), 1/Sqrt[2]}, {-1/2*Sqrt[2 + Sqrt[3]], Sqrt[2 - Sqrt[3]]/2}, \
     {-1/2*Sqrt[2 + Sqrt[3]], (Sqrt[2] - Sqrt[6])/4}, \
     {-(1/Sqrt[2]), -(1/Sqrt[2])}, \
     {(Sqrt[2] - Sqrt[6])/4, -1/2*Sqrt[2 + Sqrt[3]]}}",
  ),
  (
    r#"{"Barbell", 5}"#,
    "{{(-7 + Sqrt[5])/4, Sqrt[5/8 + Sqrt[5]/8]}, \
     {(-7 - Sqrt[5])/4, Sqrt[5/8 - Sqrt[5]/8]}, \
     {(-7 - Sqrt[5])/4, Root[5 - 20*#1^2 + 16*#1^4 & , 2, 0]}, \
     {(-7 + Sqrt[5])/4, -1/2*Sqrt[(5 + Sqrt[5])/2]}, {-1/2, 0}, \
     {(7 - Sqrt[5])/4, -1/2*Sqrt[(5 + Sqrt[5])/2]}, \
     {(7 + Sqrt[5])/4, Root[5 - 20*#1^2 + 16*#1^4 & , 2, 0]}, \
     {(7 + Sqrt[5])/4, Sqrt[5/8 - Sqrt[5]/8]}, \
     {(7 - Sqrt[5])/4, Sqrt[5/8 + Sqrt[5]/8]}, {1/2, 0}}",
  ),
  (
    r#"{"Barbell", 10}"#,
    "{{(-5 + Sqrt[5])/4, Sqrt[5/8 - Sqrt[5]/8]}, \
     {(-7 + Sqrt[5])/4, Sqrt[5/8 + Sqrt[5]/8]}, \
     {(-5 - Sqrt[5])/4, Sqrt[5/8 + Sqrt[5]/8]}, \
     {(-7 - Sqrt[5])/4, Sqrt[5/8 - Sqrt[5]/8]}, {-5/2, 0}, \
     {(-7 - Sqrt[5])/4, Root[5 - 20*#1^2 + 16*#1^4 & , 2, 0]}, \
     {(-5 - Sqrt[5])/4, -1/2*Sqrt[(5 + Sqrt[5])/2]}, \
     {(-7 + Sqrt[5])/4, -1/2*Sqrt[(5 + Sqrt[5])/2]}, \
     {(-5 + Sqrt[5])/4, Root[5 - 20*#1^2 + 16*#1^4 & , 2, 0]}, {-1/2, 0}, \
     {(5 - Sqrt[5])/4, Root[5 - 20*#1^2 + 16*#1^4 & , 2, 0]}, \
     {(7 - Sqrt[5])/4, -1/2*Sqrt[(5 + Sqrt[5])/2]}, \
     {(5 + Sqrt[5])/4, -1/2*Sqrt[(5 + Sqrt[5])/2]}, \
     {(7 + Sqrt[5])/4, Root[5 - 20*#1^2 + 16*#1^4 & , 2, 0]}, {5/2, 0}, \
     {(7 + Sqrt[5])/4, Sqrt[5/8 - Sqrt[5]/8]}, \
     {(5 + Sqrt[5])/4, Sqrt[5/8 + Sqrt[5]/8]}, \
     {(7 - Sqrt[5])/4, Sqrt[5/8 + Sqrt[5]/8]}, \
     {(5 - Sqrt[5])/4, Sqrt[5/8 - Sqrt[5]/8]}, {1/2, 0}}",
  ),
  (
    r#"{"Barbell", 12}"#,
    "{{(-3 + Sqrt[3])/2, 1/2}, {-1, Sqrt[3]/2}, {-3/2, 1}, {-2, Sqrt[3]/2}, \
     {(-3 - Sqrt[3])/2, 1/2}, {-5/2, 0}, {(-3 - Sqrt[3])/2, -1/2}, \
     {-2, -1/2*Sqrt[3]}, {-3/2, -1}, {-1, -1/2*Sqrt[3]}, \
     {(-3 + Sqrt[3])/2, -1/2}, {-1/2, 0}, {(3 - Sqrt[3])/2, -1/2}, \
     {1, -1/2*Sqrt[3]}, {3/2, -1}, {2, -1/2*Sqrt[3]}, \
     {(3 + Sqrt[3])/2, -1/2}, {5/2, 0}, {(3 + Sqrt[3])/2, 1/2}, \
     {2, Sqrt[3]/2}, {3/2, 1}, {1, Sqrt[3]/2}, {(3 - Sqrt[3])/2, 1/2}, \
     {1/2, 0}}",
  ),
  (
    r#"{"CompleteBipartite", {2, 3}}"#,
    "{{0, -1/2}, {0, 1/2}, {1, -1}, {1, 0}, {1, 1}}",
  ),
  (
    r#"{"CompleteBipartite", {2, 4}}"#,
    "{{0, -1/2}, {0, 1/2}, {1, -3/2}, {1, -1/2}, {1, 1/2}, {1, 3/2}}",
  ),
  (
    r#"{"CompleteBipartite", {2, 5}}"#,
    "{{0, -1/2}, {0, 1/2}, {1, -2}, {1, -1}, {1, 0}, {1, 1}, {1, 2}}",
  ),
  (
    r#"{"CompleteBipartite", {3, 4}}"#,
    "{{1., -1.}, {1., 0.}, {1., 1.}, {2., -1.5}, {2., -0.5}, {2., 0.5}, \
     {2., 1.5}}",
  ),
  (
    r#"{"CompleteBipartite", {4, 5}}"#,
    "{{0, -3/2}, {0, -1/2}, {0, 1/2}, {0, 3/2}, {1, -2}, {1, -1}, {1, 0}, \
     {1, 1}, {1, 2}}",
  ),
  (
    r#"{"Circulant", {6, {1, 2}}}"#,
    "{{Sqrt[3]/2, -1/2}, {0, 1}, {-1/2*Sqrt[3], -1/2}, {Sqrt[3]/8, 1/8}, \
     {0, -1/4}, {-1/8*Sqrt[3], 1/8}}",
  ),
  (
    r#"{"Circulant", {7, {1, 2}}}"#,
    "{{Cos[Pi/14], -Sin[Pi/14]}, {Cos[(3*Pi)/14], Sin[(3*Pi)/14]}, {0, 1}, \
     {-Cos[(3*Pi)/14], Sin[(3*Pi)/14]}, {-Cos[Pi/14], -Sin[Pi/14]}, \
     {-Sin[Pi/7], -Cos[Pi/7]}, {Sin[Pi/7], -Cos[Pi/7]}}",
  ),
  (
    r#"{"Circulant", {7, {1, 3}}}"#,
    "{{Cos[Pi/14], -Sin[Pi/14]}, {Cos[(3*Pi)/14], Sin[(3*Pi)/14]}, {0, 1}, \
     {-Cos[(3*Pi)/14], Sin[(3*Pi)/14]}, {-Cos[Pi/14], -Sin[Pi/14]}, \
     {-Sin[Pi/7], -Cos[Pi/7]}, {Sin[Pi/7], -Cos[Pi/7]}}",
  ),
  (
    r#"{"Circulant", {8, {1, 2, 4}}}"#,
    "{{1, 0}, {1/Sqrt[2], 1/Sqrt[2]}, {0, 1}, {-(1/Sqrt[2]), 1/Sqrt[2]}, \
     {-1, 0}, {-(1/Sqrt[2]), -(1/Sqrt[2])}, {0, -1}, \
     {1/Sqrt[2], -(1/Sqrt[2])}}",
  ),
  (
    r#"{"Circulant", {8, {1, 3}}}"#,
    "{{1, -3/2}, {1, -1/2}, {1, 1/2}, {1, 3/2}, {2, -3/2}, {2, -1/2}, \
     {2, 1/2}, {2, 3/2}}",
  ),
  (
    r#"{"Circulant", {9, {1, 2}}}"#,
    "{{Sin[Pi/9], -Cos[Pi/9]}, {-1/2*Sqrt[3], -1/2}, \
     {-Sin[(2*Pi)/9], Cos[(2*Pi)/9]}, {Sin[(2*Pi)/9], Cos[(2*Pi)/9]}, \
     {Sqrt[3]/2, -1/2}, {-Sin[Pi/9], -Cos[Pi/9]}, \
     {-Cos[Pi/18], Sin[Pi/18]}, {0, 1}, {Cos[Pi/18], Sin[Pi/18]}}",
  ),
  (
    r#"{"Circulant", {10, {1, 2}}}"#,
    "{{-Sqrt[5/8 - Sqrt[5]/8], (-1 - Sqrt[5])/4}, \
     {Sqrt[5/8 - Sqrt[5]/8], (-1 - Sqrt[5])/4}, \
     {Sqrt[5/8 + Sqrt[5]/8], (-1 + Sqrt[5])/4}, {0, 1}, \
     {-Sqrt[5/8 + Sqrt[5]/8], (-1 + Sqrt[5])/4}, {0, (-1 - Sqrt[5])/8}, \
     {(Sqrt[5/8 + Sqrt[5]/8]*(1 + Sqrt[5]))/8, \
      ((1 - Sqrt[5])*(1 + Sqrt[5]))/32}, \
     {(Sqrt[5/8 - Sqrt[5]/8]*(1 + Sqrt[5]))/8, (1 + Sqrt[5])^2/32}, \
     {-1/8*(Sqrt[5/8 - Sqrt[5]/8]*(1 + Sqrt[5])), (1 + Sqrt[5])^2/32}, \
     {-1/8*(Sqrt[5/8 + Sqrt[5]/8]*(1 + Sqrt[5])), \
      ((1 - Sqrt[5])*(1 + Sqrt[5]))/32}}",
  ),
];

include!("graph_data_skeletons.rs");

/// The solid whose skeleton a skeleton graph is (the first listed when
/// several solids share a skeleton).
fn skeleton_solid(graph: &str) -> Option<&'static str> {
  SKELETON_GRAPHS
    .iter()
    .find(|(g, ..)| *g == graph)
    .map(|&(_, solid, _)| solid)
}

/// The named entities that are not one of the parametrized families, with
/// Wolfram's vertex labeling and its `"Name"` text.
static SPECIAL_GRAPHS: &[(&str, &str, usize, &[(usize, usize)])] = &[
  (
    "PetersenGraph",
    "Petersen graph",
    10,
    &[
      (1, 3),
      (1, 4),
      (1, 6),
      (2, 4),
      (2, 5),
      (2, 7),
      (3, 5),
      (3, 8),
      (4, 9),
      (5, 10),
      (6, 7),
      (6, 10),
      (7, 8),
      (8, 9),
      (9, 10),
    ],
  ),
  (
    "BislitCube",
    "bislit cube",
    8,
    &[
      (1, 2),
      (1, 3),
      (1, 5),
      (2, 4),
      (2, 6),
      (2, 8),
      (3, 4),
      (3, 5),
      (3, 7),
      (4, 8),
      (5, 6),
      (5, 7),
      (6, 8),
      (7, 8),
    ],
  ),
  (
    "BullGraph",
    "bull graph",
    5,
    &[(1, 4), (1, 5), (2, 4), (3, 5), (4, 5)],
  ),
  (
    "DiamondGraph",
    "diamond graph",
    4,
    &[(1, 3), (1, 4), (2, 3), (2, 4), (3, 4)],
  ),
  (
    "HouseGraph",
    "house graph",
    5,
    &[(1, 3), (1, 4), (1, 5), (2, 4), (2, 5), (3, 5)],
  ),
  (
    "ButterflyGraph",
    "butterfly graph",
    5,
    &[(1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (4, 5)],
  ),
  (
    "CubicalGraph",
    "cubical graph",
    8,
    &[
      (1, 2),
      (1, 3),
      (1, 5),
      (2, 4),
      (2, 6),
      (3, 4),
      (3, 7),
      (4, 8),
      (5, 6),
      (5, 7),
      (6, 8),
      (7, 8),
    ],
  ),
  (
    "OctahedralGraph",
    "octahedral graph",
    6,
    &[
      (1, 2),
      (1, 3),
      (1, 4),
      (1, 5),
      (2, 3),
      (2, 4),
      (2, 6),
      (3, 5),
      (3, 6),
      (4, 5),
      (4, 6),
      (5, 6),
    ],
  ),
  (
    "IcosahedralGraph",
    "icosahedral graph",
    12,
    &[
      (1, 3),
      (1, 5),
      (1, 6),
      (1, 9),
      (1, 10),
      (2, 4),
      (2, 7),
      (2, 8),
      (2, 11),
      (2, 12),
      (3, 7),
      (3, 8),
      (3, 9),
      (3, 10),
      (4, 5),
      (4, 6),
      (4, 11),
      (4, 12),
      (5, 6),
      (5, 9),
      (5, 11),
      (6, 10),
      (6, 12),
      (7, 8),
      (7, 9),
      (7, 11),
      (8, 10),
      (8, 12),
      (9, 11),
      (10, 12),
    ],
  ),
  (
    "DodecahedralGraph",
    "dodecahedral graph",
    20,
    &[
      (1, 14),
      (1, 15),
      (1, 16),
      (2, 5),
      (2, 6),
      (2, 13),
      (3, 7),
      (3, 14),
      (3, 19),
      (4, 8),
      (4, 15),
      (4, 20),
      (5, 11),
      (5, 19),
      (6, 12),
      (6, 20),
      (7, 11),
      (7, 16),
      (8, 12),
      (8, 16),
      (9, 10),
      (9, 14),
      (9, 17),
      (10, 15),
      (10, 18),
      (11, 12),
      (13, 17),
      (13, 18),
      (17, 19),
      (18, 20),
    ],
  ),
];

/// Named entities that are an alias for a parametrized family member. The
/// name is what `"StandardName"` reports for that spec, so the mapping runs
/// both ways: `GraphData["TetrahedralGraph"]` is `GraphData[{"Complete", 4}]`,
/// and `GraphData[{"Complete", 4}, "StandardName"]` is `"TetrahedralGraph"`.
static ALIAS_GRAPHS: &[(&str, &str, GraphSpec)] = &[
  ("SingletonGraph", "singleton graph", GraphSpec::Complete(1)),
  ("TriangleGraph", "triangle graph", GraphSpec::Cycle(3)),
  ("SquareGraph", "square graph", GraphSpec::Cycle(4)),
  ("ClawGraph", "claw graph", GraphSpec::Star(4)),
  (
    "TetrahedralGraph",
    "tetrahedral graph",
    GraphSpec::Complete(4),
  ),
  ("PentatopeGraph", "pentatope graph", GraphSpec::Complete(5)),
  (
    "UtilityGraph",
    "utility graph",
    GraphSpec::CompleteBipartite(3, 3),
  ),
  ("WagnerGraph", "Wagner graph", GraphSpec::MoebiusLadder(4)),
];

/// The names `GraphData[]` enumerates. Wolfram's own list has ~12500 entries
/// including every small graph by its canonical code; Woxi lists the named
/// entities it actually carries. Every name here answers every property, and
/// no name Wolfram lacks appears.
fn all_names() -> Vec<&'static str> {
  let mut names: Vec<&'static str> = SPECIAL_GRAPHS
    .iter()
    .map(|&(name, ..)| name)
    .chain(ALIAS_GRAPHS.iter().map(|(name, ..)| *name))
    .chain(SKELETON_GRAPHS.iter().map(|&(name, ..)| name))
    .collect();
  names.sort_unstable();
  names.dedup();
  names
}

/// Wolfram collapses a parametrized spec onto whichever spelling it considers
/// canonical: `{"Complete", 2}` is a `{"Path", 2}`, `{"Star", 4}` is the claw
/// graph, `{"CompleteBipartite", {1, k}}` is a star. Applied before reading
/// `"Name"`/`"StandardName"`, which is where the choice shows.
fn canonical(spec: &GraphSpec) -> GraphSpec {
  match *spec {
    GraphSpec::Complete(1) | GraphSpec::Path(1) => GraphSpec::Complete(1),
    GraphSpec::Complete(2) => GraphSpec::Path(2),
    GraphSpec::Complete(3) => GraphSpec::Cycle(3),
    GraphSpec::Star(n) if n <= 3 => GraphSpec::Path(n),
    GraphSpec::Wheel(4) => GraphSpec::Complete(4),
    GraphSpec::CompleteBipartite(1, 1) => GraphSpec::Path(2),
    GraphSpec::CompleteBipartite(1, 2) => GraphSpec::Path(3),
    GraphSpec::CompleteBipartite(1, k) => GraphSpec::Star(k + 1),
    GraphSpec::CompleteBipartite(2, 2) => GraphSpec::Cycle(4),
    GraphSpec::MoebiusLadder(3) => GraphSpec::CompleteBipartite(3, 3),
    GraphSpec::Prism(4) => GraphSpec::Special("CubicalGraph"),
    GraphSpec::Antiprism(3) => GraphSpec::Special("OctahedralGraph"),
    GraphSpec::Circulant(n, ref jumps) if jumps.as_slice() == [1] => {
      GraphSpec::Cycle(n)
    }
    GraphSpec::Circulant(n, ref jumps) if jumps.len() == n / 2 => {
      canonical(&GraphSpec::Complete(n))
    }
    ref other => other.clone(),
  }
}

/// The parametrized spec a named entity stands for, if it is an alias.
fn alias_spec(name: &str) -> Option<GraphSpec> {
  ALIAS_GRAPHS
    .iter()
    .find(|(n, ..)| *n == name)
    .map(|(_, _, spec)| spec.clone())
}

/// The `TABULATED_GRAPHS` key a spec list matches, if any.
fn tabulated_key(arg: &Expr) -> Option<&'static str> {
  let form = crate::syntax::expr_to_input_form(arg);
  TABULATED_GRAPHS
    .iter()
    .find(|&&(key, ..)| key == form)
    .map(|&(key, ..)| key)
}

/// Resolve a `GraphData` first argument to a spec, or `None` if it is not an
/// entity Woxi knows.
fn resolve(arg: &Expr) -> Option<GraphSpec> {
  match arg {
    Expr::String(name) => {
      if let Some(spec) = alias_spec(name) {
        return Some(spec);
      }
      SPECIAL_GRAPHS
        .iter()
        .find(|&&(n, ..)| n == name)
        .map(|&(n, ..)| GraphSpec::Special(n))
        .or_else(|| {
          SKELETON_GRAPHS
            .iter()
            .find(|&&(n, ..)| n == name)
            .map(|&(n, ..)| GraphSpec::Skeleton(n))
        })
    }
    Expr::List(_) if tabulated_key(arg).is_some() => {
      tabulated_key(arg).map(GraphSpec::Tabulated)
    }
    Expr::List(items) => match items.as_ref() {
      [Expr::String(family), Expr::Integer(n)] if *n >= 1 => {
        let n = *n as usize;
        match family.as_str() {
          "Complete" => Some(GraphSpec::Complete(n)),
          "Cycle" if n >= 3 => Some(GraphSpec::Cycle(n)),
          "Path" => Some(GraphSpec::Path(n)),
          "Star" if n >= 2 => Some(GraphSpec::Star(n)),
          "Wheel" if n >= 4 => Some(GraphSpec::Wheel(n)),
          "MoebiusLadder" if n >= 3 => Some(GraphSpec::MoebiusLadder(n)),
          "Prism" if n >= 3 => Some(GraphSpec::Prism(n)),
          "Antiprism" if n >= 3 => Some(GraphSpec::Antiprism(n)),
          "Barbell" if n >= 4 => Some(GraphSpec::Barbell(n)),
          _ => None,
        }
      }
      [Expr::String(family), Expr::List(params)] if family == "Circulant" => {
        let [Expr::Integer(n), Expr::List(jumps)] = params.as_ref() else {
          return None;
        };
        let n = usize::try_from(*n).ok().filter(|&n| n >= 3)?;
        let mut steps = jumps
          .iter()
          .map(|j| match j {
            Expr::Integer(j) if *j >= 1 && (*j as usize) <= n / 2 => {
              Some(*j as usize)
            }
            _ => None,
          })
          .collect::<Option<Vec<usize>>>()?;
        steps.sort_unstable();
        steps.dedup();
        (!steps.is_empty()).then_some(GraphSpec::Circulant(n, steps))
      }
      [Expr::String(family), Expr::List(sizes)]
        if family == "CompleteBipartite" =>
      {
        match sizes.as_ref() {
          [Expr::Integer(m), Expr::Integer(k)] if *m >= 1 && *k >= 1 => {
            Some(GraphSpec::CompleteBipartite(*m as usize, *k as usize))
          }
          _ => None,
        }
      }
      _ => None,
    },
    _ => None,
  }
}

/// Vertex count and 1-based edge list, in Wolfram's vertex labeling and
/// (sorted) edge order.
fn vertices_and_edges(spec: &GraphSpec) -> (usize, Vec<(usize, usize)>) {
  // A family member Wolfram files under a named graph has that graph's
  // labeling (`{"Prism", 4}` is the cubical graph).
  if let canon @ GraphSpec::Special(_) = canonical(spec)
    && canon != *spec
  {
    return vertices_and_edges(&canon);
  }
  let sorted = |n: usize, mut edges: Vec<(usize, usize)>| {
    for e in &mut edges {
      if e.0 > e.1 {
        *e = (e.1, e.0);
      }
    }
    edges.sort_unstable();
    edges.dedup();
    (n, edges)
  };
  match *spec {
    // The 2n-cycle with each vertex joined to the opposite one.
    GraphSpec::MoebiusLadder(n) => {
      let m = 2 * n;
      let mut edges: Vec<(usize, usize)> =
        (1..=m).map(|i| (i, i % m + 1)).collect();
      edges.extend((1..=n).map(|i| (i, i + n)));
      sorted(m, edges)
    }
    GraphSpec::Prism(n) => {
      let mut edges = Vec::new();
      for i in 1..=n {
        edges.push((i, i % n + 1));
        edges.push((n + i, n + i % n + 1));
        edges.push((i, n + i));
      }
      sorted(2 * n, edges)
    }
    GraphSpec::Antiprism(n) => {
      let mut edges = Vec::new();
      for i in 1..=n {
        edges.push((i, i % n + 1));
        edges.push((n + i, n + i % n + 1));
        edges.push((i, n + i));
        edges.push((i % n + 1, n + i));
      }
      sorted(2 * n, edges)
    }
    GraphSpec::Skeleton(name) => {
      let solid = str_expr(skeleton_solid(name).unwrap_or(name));
      let query = |prop: &str| {
        crate::functions::polyhedron_data::polyhedron_data_ast(&[
          solid.clone(),
          str_expr(prop),
        ])
      };
      let n = match query("VertexCount") {
        Ok(Expr::Integer(n)) => n as usize,
        _ => 0,
      };
      let edges: Vec<(usize, usize)> = match &query("EdgeIndices") {
        Ok(Expr::List(items)) => items
          .iter()
          .filter_map(|e| match e {
            Expr::List(ab) => match ab.as_slice() {
              [Expr::Integer(a), Expr::Integer(b)] => {
                Some((*a as usize, *b as usize))
              }
              _ => None,
            },
            _ => None,
          })
          .collect(),
        _ => vec![],
      };
      sorted(n, edges)
    }
    GraphSpec::Special(name) => {
      let &(_, _, n, edges) =
        SPECIAL_GRAPHS.iter().find(|&&(s, ..)| s == name).unwrap();
      (n, edges.to_vec())
    }
    GraphSpec::Tabulated(key) => {
      let &(_, _, n, edges, _) =
        TABULATED_GRAPHS.iter().find(|&&(k, ..)| k == key).unwrap();
      (n, edges.to_vec())
    }
    // Clique 1..n, clique n+1..2n, and the bridge between their last
    // vertices.
    GraphSpec::Barbell(n) => {
      let mut edges = Vec::new();
      for offset in [0, n] {
        for i in 1..=n {
          for j in (i + 1)..=n {
            edges.push((offset + i, offset + j));
          }
        }
      }
      edges.push((n, 2 * n));
      sorted(2 * n, edges)
    }
    GraphSpec::Circulant(n, ref jumps) => {
      let mut edges = Vec::new();
      for i in 0..n {
        for &j in jumps {
          edges.push((i + 1, (i + j) % n + 1));
        }
      }
      sorted(n, edges)
    }
    GraphSpec::Complete(n) => {
      let mut edges = Vec::new();
      for i in 1..=n {
        for j in (i + 1)..=n {
          edges.push((i, j));
        }
      }
      (n, edges)
    }
    // Wolfram labels the cycle 1–2–…–n–1 and then sorts the edges, so the
    // wrap-around edge `1–n` lands second rather than last.
    GraphSpec::Cycle(n) => {
      let mut edges: Vec<(usize, usize)> = vec![(1, n)];
      edges.extend((1..n).map(|i| (i, i + 1)));
      edges.sort_unstable();
      (n, edges)
    }
    GraphSpec::Path(n) => (n, (1..n).map(|i| (i, i + 1)).collect()),
    // The hub is the *last* vertex, not the first.
    GraphSpec::Star(n) => (n, (1..n).map(|i| (i, n)).collect()),
    // Rim cycle over 1..n-1 with the hub at n.
    GraphSpec::Wheel(n) => {
      let rim = n - 1;
      let mut edges: Vec<(usize, usize)> = vec![(1, rim)];
      edges.extend((1..rim).map(|i| (i, i + 1)));
      edges.extend((1..=rim).map(|i| (i, n)));
      edges.sort_unstable();
      (n, edges)
    }
    GraphSpec::CompleteBipartite(m, k) => {
      let mut edges = Vec::new();
      for i in 1..=m {
        for j in (m + 1)..=(m + k) {
          edges.push((i, j));
        }
      }
      (m + k, edges)
    }
  }
}

/// `"StandardName"`: the named entity when the canonical form has one, and
/// the spec itself otherwise (`{"Cycle", 6}` has no name of its own).
fn standard_name(spec: &GraphSpec) -> Expr {
  let canon = canonical(spec);
  if let GraphSpec::Special(name) | GraphSpec::Skeleton(name) = canon {
    return str_expr(name);
  }
  if let Some((name, ..)) = ALIAS_GRAPHS.iter().find(|(_, _, s)| *s == canon) {
    return str_expr(name);
  }
  spec_expr(&canon)
}

/// A spec as the `{family, size}` list Wolfram spells it with.
fn spec_expr(spec: &GraphSpec) -> Expr {
  let pair = |family: &str, n: usize| {
    Expr::List(vec![str_expr(family), Expr::Integer(n as i128)].into())
  };
  match *spec {
    GraphSpec::Special(name) => str_expr(name),
    GraphSpec::Complete(n) => pair("Complete", n),
    GraphSpec::Cycle(n) => pair("Cycle", n),
    GraphSpec::Path(n) => pair("Path", n),
    GraphSpec::Star(n) => pair("Star", n),
    GraphSpec::Wheel(n) => pair("Wheel", n),
    GraphSpec::MoebiusLadder(n) => pair("MoebiusLadder", n),
    GraphSpec::Prism(n) => pair("Prism", n),
    GraphSpec::Antiprism(n) => pair("Antiprism", n),
    GraphSpec::Skeleton(name) => str_expr(name),
    GraphSpec::CompleteBipartite(m, k) => Expr::List(
      vec![
        str_expr("CompleteBipartite"),
        Expr::List(
          vec![Expr::Integer(m as i128), Expr::Integer(k as i128)].into(),
        ),
      ]
      .into(),
    ),
    GraphSpec::Barbell(n) => pair("Barbell", n),
    GraphSpec::Circulant(n, ref jumps) => Expr::List(
      vec![
        str_expr("Circulant"),
        Expr::List(
          vec![
            Expr::Integer(n as i128),
            Expr::List(
              jumps.iter().map(|&j| Expr::Integer(j as i128)).collect(),
            ),
          ]
          .into(),
        ),
      ]
      .into(),
    ),
    GraphSpec::Tabulated(key) => crate::syntax::string_to_expr(key)
      .expect("tabulated GraphData keys are valid input"),
  }
}

/// `"Name"`: the human-readable description. Wolfram writes the size prefix
/// with a `‐` (U+2010 HYPHEN), not an ASCII hyphen-minus.
/// `None` for the members Woxi carries no description for.
fn readable_name(spec: &GraphSpec) -> Option<String> {
  let canon = canonical(spec);
  if let GraphSpec::Special(name) = canon {
    let &(_, readable, ..) =
      SPECIAL_GRAPHS.iter().find(|&&(s, ..)| s == name).unwrap();
    return Some(readable.to_string());
  }
  if let Some((_, readable, _)) =
    ALIAS_GRAPHS.iter().find(|(_, _, s)| *s == canon)
  {
    return Some((*readable).to_string());
  }
  Some(match canon {
    GraphSpec::Complete(n) => format!("{n}\u{2010}complete graph"),
    GraphSpec::Cycle(n) => format!("{n}\u{2010}cycle graph"),
    GraphSpec::Path(n) => format!("{n}\u{2010}path graph"),
    GraphSpec::Star(n) => format!("{n}\u{2010}star graph"),
    GraphSpec::Wheel(n) => format!("{n}\u{2010}wheel graph"),
    GraphSpec::CompleteBipartite(m, k) => {
      format!("({m},{k})\u{2010}complete bipartite graph")
    }
    GraphSpec::MoebiusLadder(n) => {
      format!("{n}\u{2010}M\u{f6}bius ladder graph")
    }
    GraphSpec::Prism(n) => format!("{n}\u{2010}prism graph"),
    GraphSpec::Antiprism(n) => format!("{n}\u{2010}antiprism graph"),
    // "SmallTriakisOctahedralGraph" is the "small triakis octahedral graph".
    GraphSpec::Skeleton(name) => {
      let mut out = String::new();
      for (i, c) in name.chars().enumerate() {
        if c.is_uppercase() && i > 0 {
          out.push(' ');
        }
        out.extend(c.to_lowercase());
      }
      out
    }
    GraphSpec::Barbell(n) => format!("{n}\u{2010}barbell graph"),
    GraphSpec::Tabulated(key) => {
      let &(_, name, ..) =
        TABULATED_GRAPHS.iter().find(|&&(k, ..)| k == key).unwrap();
      name.to_string()
    }
    GraphSpec::Circulant(..) => return None,
    GraphSpec::Special(_) => unreachable!("handled above"),
  })
}

/// The `Graph[vertices, edges]` object for a spec, matching the
/// `Graph[List[...], List[UndirectedEdge[...] ...]]` shape every other
/// graph function (`VertexCount`, `EdgeRules`, `GraphPlot`, …) expects.
fn graph_expr(spec: &GraphSpec) -> Expr {
  let (n, edge_list) = vertices_and_edges(spec);
  let verts: Vec<Expr> = (1..=n as i128).map(Expr::Integer).collect();
  let edges: Vec<Expr> = edge_list
    .iter()
    .map(|&(a, b)| {
      call(
        "UndirectedEdge",
        vec![Expr::Integer(a as i128), Expr::Integer(b as i128)],
      )
    })
    .collect();
  let mut parts = vec![Expr::List(verts.into()), Expr::List(edges.into())];
  if let Some(coords) = coordinates(spec) {
    parts.push(Expr::Rule {
      pattern: Box::new(Expr::Identifier("VertexCoordinates".into())),
      replacement: Box::new(coords),
    });
  }
  call("Graph", parts)
}

/// The Knowledgebase embedding of a graph, for the specs whose layout Woxi
/// carries; `None` leaves the graph to the generic layout. The points are
/// exact, as wolframscript's are: a tabulated entry where the stored form
/// is not the family's rule, the rule otherwise.
fn coordinates(spec: &GraphSpec) -> Option<Expr> {
  let canon = canonical(spec);
  let key = match &canon {
    GraphSpec::Special(name) => (*name).to_string(),
    other => crate::syntax::expr_to_input_form(&spec_expr(other)),
  };
  let stored = KB_COORDINATES
    .iter()
    .find(|&&(k, _)| k == key)
    .map(|&(_, coords)| coords.to_string())
    .or_else(|| match &canon {
      GraphSpec::Tabulated(key) => TABULATED_GRAPHS
        .iter()
        .find(|&&(k, ..)| k == *key)
        .and_then(|&(.., coords)| coords.map(str::to_string)),
      _ => None,
    });
  let source = match (stored, canon) {
    (Some(coords), _) => coords,
    // A regular polygon, its middle vertex on top, counterclockwise.
    (None, GraphSpec::Complete(n)) if n >= 5 => format!(
      "Table[{{Cos[Pi/2 + (k - ({n} + 1)/2) 2 Pi/{n}], \
       Sin[Pi/2 + (k - ({n} + 1)/2) 2 Pi/{n}]}}, {{k, {n}}}]"
    ),
    // A regular polygon with a flat bottom edge, counterclockwise from its
    // lower-left corner.
    (None, GraphSpec::Circulant(n, _)) => format!(
      "Table[{{Cos[Pi (2 k - 1)/{n} - Pi/2], Sin[Pi (2 k - 1)/{n} - Pi/2]}}, \
       {{k, 0, {n} - 1}}]"
    ),
    // Each part is a column of unit-spaced points centered on the axis.
    (None, GraphSpec::CompleteBipartite(m, k)) => format!(
      "Join[Table[{{1, i - ({m} + 1)/2}}, {{i, {m}}}], \
       Table[{{2, i - ({k} + 1)/2}}, {{i, {k}}}]]"
    ),
    // Two unit-circle cliques around (∓3/2, 0) whose last vertices face
    // each other across a unit-length bridge.
    (None, GraphSpec::Barbell(n)) => format!(
      "Join[Table[{{-3/2 + Cos[2 Pi k/{n}], Sin[2 Pi k/{n}]}}, {{k, {n}}}], \
       Table[{{3/2 + Cos[Pi + 2 Pi k/{n}], Sin[Pi + 2 Pi k/{n}]}}, \
       {{k, {n}}}]]"
    ),
    _ => return None,
  };
  let parsed = crate::syntax::string_to_expr(&source)
    .expect("GraphData embeddings are valid input");
  crate::evaluator::evaluate_expr_to_expr(&parsed).ok()
}

/// The properties `GraphData[entity, property]` answers, sorted — the list
/// `GraphData["Properties"]` returns.
static PROPERTIES: &[&str] = &[
  "AdjacencyMatrix",
  "EdgeCount",
  "EdgeList",
  "EdgeRules",
  "Graph",
  "Name",
  "StandardName",
  "VertexCount",
  "VertexList",
];

fn graph_property(
  spec: &GraphSpec,
  prop: &str,
) -> Option<Result<Expr, InterpreterError>> {
  match prop {
    "VertexCount" | "EdgeCount" | "VertexList" | "EdgeList" | "EdgeRules"
    | "AdjacencyMatrix" => Some(crate::evaluator::evaluate_expr_to_expr(
      &call1(prop, graph_expr(spec)),
    )),
    "Graph" => Some(Ok(graph_expr(spec))),
    "Name" => Some(Ok(readable_name(spec).map_or_else(
      || call1("Missing", str_expr("NotAvailable")),
      Expr::String,
    ))),
    "StandardName" => Some(Ok(standard_name(spec))),
    "EdgeIndices" => {
      let (_, edges) = vertices_and_edges(spec);
      Some(Ok(Expr::List(
        edges
          .iter()
          .map(|&(a, b)| {
            Expr::List(
              vec![Expr::Integer(a as i128), Expr::Integer(b as i128)].into(),
            )
          })
          .collect::<Vec<_>>()
          .into(),
      )))
    }
    "Degrees" => Some(eval_on_graph(spec, "VertexDegree")),
    // Woxi's own layout and drawings of the graph (wolframscript's come
    // from its curated embeddings).
    "VertexCoordinates" => Some(match coordinates(spec) {
      Some(coords) => Ok(coords),
      None => eval_on_graph(spec, "GraphEmbedding"),
    }),
    "Image" => Some(eval_on_graph(spec, "GraphPlot")),
    // The drawing with every vertex tagged by its index, as a raster.
    "LabeledImage" => Some(crate::evaluator::evaluate_expr_to_expr(&call1(
      "Rasterize",
      call(
        "GraphPlot",
        vec![
          graph_expr(spec),
          Expr::Rule {
            pattern: Box::new(Expr::Identifier("VertexLabels".into())),
            replacement: Box::new(str_expr("Name")),
          },
        ],
      ),
    ))),
    "AutomorphismCount" => {
      let (n, edges) = vertices_and_edges(spec);
      Some(Ok(
        crate::functions::math_ast::numeric_utils::bigint_to_expr(
          automorphism_count(n, &edges),
        ),
      ))
    }
    "Image3D" => Some(eval_on_graph(spec, "GraphPlot3D")),
    "DegreeSequence" => {
      Some(eval_on_graph(spec, "VertexDegree").and_then(|d| {
        crate::evaluator::evaluate_expr_to_expr(&call("ReverseSort", vec![d]))
      }))
    }
    "Regular" => Some(eval_on_graph(spec, "VertexDegree").map(|d| {
      let regular = match &d {
        Expr::List(items) => {
          let degrees: Vec<String> = items
            .iter()
            .map(crate::syntax::expr_to_input_form)
            .collect();
          degrees.windows(2).all(|w| w[0] == w[1])
        }
        _ => false,
      };
      Expr::Identifier(if regular { "True" } else { "False" }.into())
    })),
    _ => class_predicate(prop).map(|q| eval_on_graph(spec, q)),
  }
}

/// The graph-theoretic test behind a Boolean property / class name.
fn class_predicate(class: &str) -> Option<&'static str> {
  Some(match class {
    "Connected" => "ConnectedGraphQ",
    "Planar" => "PlanarGraphQ",
    "Bipartite" => "BipartiteGraphQ",
    "Eulerian" => "EulerianGraphQ",
    "Tree" => "TreeGraphQ",
    _ => return None,
  })
}

fn eval_on_graph(
  spec: &GraphSpec,
  function: &str,
) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_expr_to_expr(&call1(function, graph_expr(spec)))
}

/// `GraphData[class]`: the known graphs in a class. "Polyhedral" is the
/// skeletons of convex solids; the structural classes are decided by
/// testing every known graph.
fn class_members(class: &str) -> Option<Vec<&'static str>> {
  let names = all_names();
  let test = |name: &str, prop: &str| {
    resolve(&str_expr(name))
      .and_then(|spec| graph_property(&spec, prop))
      .and_then(Result::ok)
      .is_some_and(|v| matches!(v, Expr::Identifier(ref t) if t == "True"))
  };
  Some(match class {
    "Polyhedral" => names
      .into_iter()
      .filter(|n| SKELETON_GRAPHS.iter().any(|&(g, _, p)| g == *n && p))
      .collect(),
    "Nonplanar" => names.into_iter().filter(|n| !test(n, "Planar")).collect(),
    "Regular" => names.into_iter().filter(|n| test(n, "Regular")).collect(),
    _ => {
      class_predicate(class)?;
      names.into_iter().filter(|n| test(n, class)).collect()
    }
  })
}

pub fn graph_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated_call = || Ok(unevaluated("GraphData", args));
  match args {
    [] => Ok(Expr::List(all_names().into_iter().map(str_expr).collect())),
    // `GraphData["Properties"]` is a property query, not an entity lookup.
    // Wolfram lists 764 properties; Woxi lists the ones it answers.
    [Expr::String(p)] if p == "Properties" => {
      Ok(Expr::List(PROPERTIES.iter().map(|p| str_expr(p)).collect()))
    }
    [Expr::String(class)] if resolve(&args[0]).is_none() => {
      if let Some(members) = class_members(class) {
        Ok(Expr::List(members.into_iter().map(str_expr).collect()))
      } else {
        crate::emit_message(&format!(
          "GraphData::notent: {class} is not a known entity, class or tag for GraphData. Use GraphData[] for a list of entities."
        ));
        unevaluated_call()
      }
    }
    // A class with a property maps the property over the members.
    [Expr::String(class), prop @ Expr::String(_)]
      if resolve(&args[0]).is_none() && class_members(class).is_some() =>
    {
      let members = class_members(class).unwrap();
      let values = members
        .into_iter()
        .map(|m| graph_data_ast(&[str_expr(m), prop.clone()]))
        .collect::<Result<Vec<_>, _>>()?;
      Ok(Expr::List(values.into()))
    }
    [entity] | [entity, _] => {
      let Some(spec) = resolve(entity) else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "GraphData::notent: ",
          entity,
          " is not a known entity, class or tag for GraphData. Use GraphData[] for a list of entities.",
        ));
        return unevaluated_call();
      };
      let Some(property) = args.get(1) else {
        return Ok(graph_expr(&spec));
      };
      // Wolfram only accepts a *string* property: a bare symbol
      // (`GraphData[name, Image]`) is a `notprop` error, not a shorthand.
      let answer = match property {
        Expr::String(prop) => graph_property(&spec, prop),
        _ => None,
      };
      if let Some(result) = answer {
        result
      } else {
        report_unknown_property(property);
        unevaluated_call()
      }
    }
    // A property with an annotation, of which there is only its value.
    [entity, property @ Expr::String(prop), annotation]
      if let Some(spec) = resolve(entity) =>
    {
      let Some(value) = graph_property(&spec, prop) else {
        report_unknown_property(property);
        return unevaluated_call();
      };
      if matches!(annotation, Expr::String(a) if a == "Value") {
        return value;
      }
      crate::emit_message(&format!(
        "GraphData::notsubprop: {} is not a known subproperty of GraphData. Use subproperty \"Properties\" for a list of subproperties.",
        crate::syntax::expr_to_input_form(annotation)
      ));
      unevaluated_call()
    }
    _ => unevaluated_call(),
  }
}

fn report_unknown_property(property: &Expr) {
  crate::emit_message(&format!(
    "GraphData::notprop: {} is not a known property or size specification for GraphData. Use GraphData[\"Properties\"] for a list of properties.",
    crate::syntax::expr_to_input_form(property)
  ));
}

/// The order of a simple graph's automorphism group, found by walking a
/// stabilizer chain: for each vertex in turn, the size of its orbit under
/// the automorphisms that fix every earlier vertex, multiplied together
/// (the orbit–stabilizer theorem). Each orbit member is confirmed by
/// searching for one automorphism that realizes it, so no group is ever
/// enumerated and highly symmetric graphs stay cheap.
pub fn automorphism_count(n: usize, edges: &[(usize, usize)]) -> BigInt {
  let mut adj = vec![vec![false; n]; n];
  for &(a, b) in edges {
    adj[a - 1][b - 1] = true;
    adj[b - 1][a - 1] = true;
  }
  let colors = refined_colors(&adj);
  let mut fixed: Vec<usize> = Vec::new();
  let mut order = BigInt::from(1);
  for v in 0..n {
    let orbit = (0..n)
      .filter(|&w| colors[w] == colors[v])
      .filter(|&w| {
        let mut map = vec![None; n];
        for &f in &fixed {
          map[f] = Some(f);
        }
        let mut used = vec![false; n];
        for &f in &fixed {
          used[f] = true;
        }
        // A fixed vertex is already its own image, and `v` must keep its
        // adjacencies to the fixed ones.
        if used[w] || fixed.iter().any(|&f| adj[v][f] != adj[w][f]) {
          return false;
        }
        map[v] = Some(w);
        used[w] = true;
        extend_automorphism(&adj, &colors, &mut map, &mut used)
      })
      .count();
    order *= orbit;
    fixed.push(v);
  }
  order
}

/// Color refinement (1-dimensional Weisfeiler–Leman): start from the
/// degrees and split classes by the multiset of neighbor colors until
/// stable. Automorphisms preserve the resulting colors, so they prune
/// the search without excluding any automorphism.
fn refined_colors(adj: &[Vec<bool>]) -> Vec<usize> {
  let n = adj.len();
  let mut colors: Vec<usize> = adj
    .iter()
    .map(|row| row.iter().filter(|&&e| e).count())
    .collect();
  loop {
    let signatures: Vec<(usize, Vec<usize>)> = (0..n)
      .map(|v| {
        let mut around: Vec<usize> =
          (0..n).filter(|&u| adj[v][u]).map(|u| colors[u]).collect();
        around.sort_unstable();
        (colors[v], around)
      })
      .collect();
    let mut distinct = signatures.clone();
    distinct.sort();
    distinct.dedup();
    let next: Vec<usize> = signatures
      .iter()
      .map(|s| distinct.binary_search(s).unwrap())
      .collect();
    let count = |c: &[usize]| {
      let mut c = c.to_vec();
      c.sort_unstable();
      c.dedup();
      c.len()
    };
    if count(&next) == count(&colors) {
      return next;
    }
    colors = next;
  }
}

/// Complete a partial vertex map to an automorphism by backtracking,
/// returning whether one exists.
fn extend_automorphism(
  adj: &[Vec<bool>],
  colors: &[usize],
  map: &mut Vec<Option<usize>>,
  used: &mut Vec<bool>,
) -> bool {
  let n = adj.len();
  let Some(u) = (0..n).find(|&u| map[u].is_none()) else {
    return true;
  };
  for w in 0..n {
    if used[w] || colors[w] != colors[u] {
      continue;
    }
    let consistent = (0..n).all(|x| match map[x] {
      Some(y) => adj[u][x] == adj[w][y],
      None => true,
    });
    if !consistent {
      continue;
    }
    map[u] = Some(w);
    used[w] = true;
    if extend_automorphism(adj, colors, map, used) {
      return true;
    }
    map[u] = None;
    used[w] = false;
  }
  false
}
