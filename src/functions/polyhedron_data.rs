//! PolyhedronData[name] and PolyhedronData[name, property] for the Platonic
//! solids. All metric properties refer to unit edge length and are stored as
//! exact Wolfram Language expressions so results stay symbolic.

#[allow(unused_imports)]
use super::*;

#[derive(Clone)]
struct PolyhedronInfo {
  name: &'static str,
  vertex_count: i128,
  edge_count: i128,
  face_count: i128,
  /// Exact metric properties (unit edge length) as WL source.
  volume: &'static str,
  surface_area: &'static str,
  circumradius: &'static str,
  inradius: &'static str,
  /// The midradius (the edge-tangent sphere's radius) for unit edge length,
  /// as WL source. `Missing["NotApplicable"]` for the solids whose edges are
  /// not all the same distance from the center.
  midradius: &'static str,
  /// Exact vertex coordinates for unit edge length, as WL source, in
  /// Wolfram's canonical orientation and vertex order (the z axis is the
  /// polar symmetry axis where there is one). Used both for the
  /// "VertexCoordinates" property and (numerically) for rendering.
  vertices_src: &'static str,
  /// Faces as 1-based indices into `vertices_src`, in Wolfram's order and
  /// winding, as WL source. Used both for the "FaceIndices" property and
  /// for rendering the solid.
  faces_src: &'static str,
  /// The classes this solid belongs to, as WL source, exactly as
  /// `PolyhedronData[name, "Classes"]` reports them.
  classes_src: &'static str,
}

static POLYHEDRA: &[PolyhedronInfo] = &[
  PolyhedronInfo {
    name: "Tetrahedron",
    vertex_count: 4,
    edge_count: 6,
    face_count: 4,
    volume: "1/(6*Sqrt[2])",
    surface_area: "Sqrt[3]",
    circumradius: "Sqrt[3/8]",
    inradius: "1/(2*Sqrt[6])",
    midradius: "1/(2*Sqrt[2])",
    // Apex on the +z axis, then the base triangle in the
    // z = -Inradius plane.
    vertices_src: r#"{{0, 0, Sqrt[2/3] - 1/(2*Sqrt[6])}, {-1/2*1/Sqrt[3], -1/2, -1/2*1/Sqrt[6]}, {-1/2*1/Sqrt[3], 1/2, -1/2*1/Sqrt[6]}, {1/Sqrt[3], 0, -1/2*1/Sqrt[6]}}"#,
    faces_src: r#"{{2, 3, 4}, {3, 2, 1}, {4, 1, 2}, {1, 4, 3}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Canonical\", \"Convex\", \"Deltahedron\", \
      \"Equilateral\", \"Isohedron\", \"Platonic\", \
      \"PlatonicDual\", \"Pyramid\", \"Rigid\", \"Rupert\", \
      \"SelfDual\", \"Simple\", \"Uniform\", \"UniformDual\", \
      \"Zalgaller\"}",
  },
  PolyhedronInfo {
    name: "Cube",
    vertex_count: 8,
    edge_count: 12,
    face_count: 6,
    volume: "1",
    surface_area: "6",
    circumradius: "Sqrt[3]/2",
    inradius: "1/2",
    midradius: "1/Sqrt[2]",
    vertices_src: r#"{{-1/2, -1/2, -1/2}, {-1/2, -1/2, 1/2}, {-1/2, 1/2, -1/2}, {-1/2, 1/2, 1/2}, {1/2, -1/2, -1/2}, {1/2, -1/2, 1/2}, {1/2, 1/2, -1/2}, {1/2, 1/2, 1/2}}"#,
    faces_src: r#"{{8, 4, 2, 6}, {8, 6, 5, 7}, {8, 7, 3, 4}, {4, 3, 1, 2}, {1, 3, 7, 5}, {2, 1, 5, 6}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Canonical\", \"Convex\", \"Equilateral\", \
      \"Isohedron\", \"Parallelohedron\", \"Platonic\", \
      \"PlatonicDual\", \"Plesiohedron\", \"Prism\", \
      \"Rhombohedron\", \"Rigid\", \"Rupert\", \"Simple\", \
      \"SpaceFilling\", \"Stereohedron\", \"Trapezohedron\", \
      \"Uniform\", \"UniformDual\", \"Zonohedron\"}",
  },
  PolyhedronInfo {
    name: "Octahedron",
    vertex_count: 6,
    edge_count: 12,
    face_count: 8,
    volume: "Sqrt[2]/3",
    surface_area: "2*Sqrt[3]",
    circumradius: "1/Sqrt[2]",
    inradius: "1/Sqrt[6]",
    midradius: "1/2",
    vertices_src: r#"{{-(1/Sqrt[2]), 0, 0}, {0, 1/Sqrt[2], 0}, {0, 0, -(1/Sqrt[2])}, {0, 0, 1/Sqrt[2]}, {0, -(1/Sqrt[2]), 0}, {1/Sqrt[2], 0, 0}}"#,
    faces_src: r#"{{4, 5, 6}, {4, 6, 2}, {4, 2, 1}, {4, 1, 5}, {5, 1, 3}, {5, 3, 6}, {3, 1, 2}, {6, 3, 2}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Antiprism\", \"Canonical\", \"Convex\", \
      \"Deltahedron\", \"Dipyramid\", \"Equilateral\", \
      \"Isohedron\", \"Platonic\", \"PlatonicDual\", \"Rigid\", \
      \"Rupert\", \"Simple\", \"Uniform\", \"UniformDual\"}",
  },
  PolyhedronInfo {
    name: "Dodecahedron",
    vertex_count: 20,
    edge_count: 30,
    face_count: 12,
    volume: "(15 + 7*Sqrt[5])/4",
    surface_area: "3*Sqrt[5*(5 + 2*Sqrt[5])]",
    circumradius: "(Sqrt[15] + Sqrt[3])/4",
    inradius: "Sqrt[250 + 110*Sqrt[5]]/20",
    midradius: "(3 + Sqrt[5])/4",
    // Two wide vertex rings around the equator (antipodal pairs first),
    // then the two rings of the top and bottom faces; z is the C5 axis.
    vertices_src: r#"{{-Sqrt[1 + 2/Sqrt[5]], 0, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[1 + 2/Sqrt[5]], 0, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (-3 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (3 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (-1 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (1 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0], (-1 - Sqrt[5])/4, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0], (1 + Sqrt[5])/4, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {-1/2*Sqrt[1 + 2/Sqrt[5]], -1/2, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {-1/2*Sqrt[1 + 2/Sqrt[5]], 1/2, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[1/4 + 1/(2*Sqrt[5])], -1/2, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Sqrt[1/4 + 1/(2*Sqrt[5])], 1/2, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Sqrt[(5 + Sqrt[5])/10], 0, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0], (-1 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0], (1 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 0, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0], (-1 - Sqrt[5])/4, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0], (1 + Sqrt[5])/4, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (-3 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (3 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}}"#,
    faces_src: r#"{{15, 10, 9, 14, 1}, {2, 6, 12, 11, 5}, {5, 11, 7, 3, 19}, {11, 12, 8, 16, 7}, {12, 6, 20, 4, 8}, {6, 2, 13, 18, 20}, {2, 5, 19, 17, 13}, {4, 20, 18, 10, 15}, {18, 13, 17, 9, 10}, {17, 19, 3, 14, 9}, {3, 7, 16, 1, 14}, {16, 8, 4, 15, 1}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Canonical\", \"Convex\", \"Equilateral\", \
      \"Goldberg\", \"Isohedron\", \"Platonic\", \"PlatonicDual\", \
      \"Rigid\", \"Rupert\", \"Simple\", \"Uniform\", \
      \"UniformDual\", \"Zalgaller\"}",
  },
  PolyhedronInfo {
    name: "Icosahedron",
    vertex_count: 12,
    edge_count: 30,
    face_count: 20,
    // wolframscript reports the volume through `GoldenRatio`, not the
    // expanded surd: `(5*GoldenRatio^2)/6`.
    volume: "(5*GoldenRatio^2)/6",
    surface_area: "5*Sqrt[3]",
    circumradius: "Sqrt[10 + 2*Sqrt[5]]/4",
    inradius: "(3*Sqrt[3] + Sqrt[15])/12",
    midradius: "GoldenRatio/2",
    // The two poles, then the two staggered vertex rings (antipodal
    // pairs adjacent); z is the C5 axis through the poles.
    vertices_src: r#"{{0, 0, -5/Sqrt[50 - 10*Sqrt[5]]}, {0, 0, 5/Sqrt[50 - 10*Sqrt[5]]}, {-Sqrt[2/(5 - Sqrt[5])], 0, -(1/Sqrt[10 - 2*Sqrt[5]])}, {Sqrt[2/(5 - Sqrt[5])], 0, 1/Sqrt[10 - 2*Sqrt[5]]}, {(1 + Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), -1/2, -(1/Sqrt[10 - 2*Sqrt[5]])}, {(1 + Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), 1/2, -(1/Sqrt[10 - 2*Sqrt[5]])}, {(-1 - Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), -1/2, 1/Sqrt[10 - 2*Sqrt[5]]}, {(-1 - Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), 1/2, 1/Sqrt[10 - 2*Sqrt[5]]}, {(1 - Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), -1/2*Sqrt[(5 + Sqrt[5])/(5 - Sqrt[5])], -(1/Sqrt[10 - 2*Sqrt[5]])}, {(1 - Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), Sqrt[(5 + Sqrt[5])/(5 - Sqrt[5])]/2, -(1/Sqrt[10 - 2*Sqrt[5]])}, {(-1 + Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), -1/2*Sqrt[(5 + Sqrt[5])/(5 - Sqrt[5])], 1/Sqrt[10 - 2*Sqrt[5]]}, {(-1 + Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), Sqrt[(5 + Sqrt[5])/(5 - Sqrt[5])]/2, 1/Sqrt[10 - 2*Sqrt[5]]}}"#,
    faces_src: r#"{{2, 12, 8}, {2, 8, 7}, {2, 7, 11}, {2, 11, 4}, {2, 4, 12}, {5, 9, 1}, {6, 5, 1}, {10, 6, 1}, {3, 10, 1}, {9, 3, 1}, {12, 10, 8}, {8, 3, 7}, {7, 9, 11}, {11, 5, 4}, {4, 6, 12}, {5, 11, 9}, {6, 4, 5}, {10, 12, 6}, {3, 8, 10}, {9, 7, 3}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Canonical\", \"Convex\", \"Deltahedron\", \
      \"Equilateral\", \"Isohedron\", \"Platonic\", \
      \"PlatonicDual\", \"Rigid\", \"Rupert\", \"Simple\", \
      \"Uniform\", \"UniformDual\"}",
  },
  PolyhedronInfo {
    name: "GreatStellatedDodecahedron",
    vertex_count: 20,
    edge_count: 30,
    face_count: 12,
    // Cross-checked against MathWorld's closed forms (Circumradius,
    // Surface area, Volume) for the unit-edge solid.
    volume: "(5*(3 + Sqrt[5]))/4",
    surface_area: "15*Sqrt[5 + 2*Sqrt[5]]",
    circumradius: "(Sqrt[3]*(Sqrt[5] - 1))/4",
    // The 12 pentagrammic faces self-intersect, so there is no face-tangent
    // insphere.
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "(3 - Sqrt[5])/4",
    // A Kepler-Poinsot star polyhedron: its 20 vertices coincide exactly
    // with a unit-edge Dodecahedron's own vertices (same points, matching
    // its stated circumradius), just grouped into 12 self-intersecting
    // pentagram faces instead of 12 convex pentagons. Each face connects 5
    // of those vertices by the {5/2} (skip-one) pattern, in the density-2
    // star order Polygon needs to draw a true pentagram rather than a plain
    // pentagon; 3 faces meet at each vertex, giving the {5/2, 3} Schläfli
    // symbol.
    vertices_src: r#"{{Root[1 - 10*#1^2 + 5*#1^4 & , 2, 0], 0, Root[1 - 20*#1^2 + 80*#1^4 & , 4, 0]}, {Root[1 - 10*#1^2 + 5*#1^4 & , 3, 0], 0, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], 0, Root[1 - 100*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 3, 0], 0, Root[1 - 100*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 100*#1^2 + 80*#1^4 & , 2, 0], (1 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 4, 0]}, {Root[1 - 100*#1^2 + 80*#1^4 & , 2, 0], (-1 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 4, 0]}, {Root[1 - 100*#1^2 + 80*#1^4 & , 3, 0], (1 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 100*#1^2 + 80*#1^4 & , 3, 0], (-1 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 40*#1^2 + 80*#1^4 & , 2, 0], -1/2, Root[1 - 100*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 40*#1^2 + 80*#1^4 & , 2, 0], 1/2, Root[1 - 100*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 40*#1^2 + 80*#1^4 & , 3, 0], -1/2, Root[1 - 100*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 40*#1^2 + 80*#1^4 & , 3, 0], 1/2, Root[1 - 100*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (1 - Sqrt[5])/4, Root[1 - 100*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (-1 + Sqrt[5])/4, Root[1 - 100*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0], (3 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0], (-3 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0], (3 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 4, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0], (-3 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 4, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 4, 0], (1 - Sqrt[5])/4, Root[1 - 100*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 4, 0], (-1 + Sqrt[5])/4, Root[1 - 100*#1^2 + 80*#1^4 & , 3, 0]}}"#,
    faces_src: r#"{{13, 4, 1, 7, 17}, {18, 8, 1, 4, 14}, {10, 7, 1, 8, 9}, {19, 3, 2, 5, 15}, {16, 6, 2, 3, 20}, {12, 5, 2, 6, 11}, {9, 20, 3, 19, 10}, {11, 14, 4, 13, 12}, {17, 15, 5, 12, 13}, {14, 11, 6, 16, 18}, {15, 17, 7, 10, 19}, {20, 9, 8, 18, 16}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Isohedron\", \"KeplerPoinsot\", \
      \"Regular\", \"Rigid\"}",
  },
  PolyhedronInfo {
    name: "SmallStellatedDodecahedron",
    vertex_count: 12,
    edge_count: 30,
    face_count: 12,
    // Unit edge length is the full pentagram chord (the same convention as
    // the great stellated dodecahedron). The solid is a dodecahedral core
    // with edge (Sqrt[5] - 2) carrying twelve pentagonal pyramids.
    volume: "(5*(-11 + 5*Sqrt[5]))/4",
    surface_area: "15*(9 - 4*Sqrt[5])*Sqrt[5 + 2*Sqrt[5]]",
    circumradius: "Sqrt[10 - 2*Sqrt[5]]/4",
    // The 12 pentagrammic faces self-intersect, so there is no face-tangent
    // insphere.
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "(Sqrt[5] - 1)/4",
    // A Kepler-Poinsot star polyhedron: its 12 vertices are an
    // icosahedron's, shrunk by 1/GoldenRatio so the {5/2} chords between
    // second neighbors have unit length. Each face is the pentagram
    // through the five neighbors of one vertex (skip-one star order);
    // 5 faces meet at each vertex, giving the {5/2, 5} Schläfli symbol.
    vertices_src: r#"{{0, 0, Root[5 - 20*#1^2 + 16*#1^4 & , 3, 0]}, {Sqrt[(5 + Sqrt[5])/10]/2, (1 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {-1/2*Sqrt[1 - 2/Sqrt[5]], 1/2, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[1 - 2/Sqrt[5]]/2, -1/2, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (-1 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {0, 0, Root[5 - 20*#1^2 + 16*#1^4 & , 2, 0]}, {Sqrt[(5 + Sqrt[5])/10]/2, (-1 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (1 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {-1/2*Sqrt[1 - 2/Sqrt[5]], -1/2, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], 0, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 3, 0], 0, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Sqrt[1 - 2/Sqrt[5]]/2, 1/2, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}}"#,
    faces_src: r#"{{2, 12, 1, 11, 3}, {10, 4, 1, 8, 2}, {3, 8, 1, 5, 9}, {9, 11, 1, 4, 7}, {7, 5, 1, 12, 10}, {7, 10, 2, 3, 9}, {4, 12, 2, 6, 7}, {9, 6, 2, 8, 11}, {7, 6, 3, 11, 5}, {12, 8, 3, 6, 10}, {9, 5, 4, 10, 6}, {8, 12, 4, 5, 11}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Isohedron\", \"KeplerPoinsot\", \
      \"Regular\", \"Rigid\"}",
  },
  PolyhedronInfo {
    name: "GreatIcosahedron",
    vertex_count: 12,
    edge_count: 30,
    face_count: 20,
    // The enclosed volume of the self-intersecting solid is not derived.
    volume: "Missing[\"NotAvailable\"]",
    // Twenty unit triangles.
    surface_area: "5*Sqrt[3]",
    circumradius: "Sqrt[(5 - Sqrt[5])/8]",
    // The face planes are at Sqrt[R^2 - 1/3] from the center.
    inradius: "(3 - Sqrt[5])/(4*Sqrt[3])",
    midradius: "(Sqrt[5] - 1)/4",
    // A Kepler-Poinsot polyhedron on the same 12 vertices as the small
    // stellated dodecahedron (an icosahedron shrunk by 1/GoldenRatio, so
    // second neighbors are a unit chord apart). Its 20 faces are the unit
    // triangles formed by mutual second neighbors, five meeting at each
    // vertex ({3, 5/2}).
    vertices_src: r#"{{0, 0, -1/2*Sqrt[(5 - Sqrt[5])/2]}, {0, 0, Sqrt[(5 - Sqrt[5])/2]/2}, {Sqrt[1/8 + 1/(8*Sqrt[5])], -(1 + Sqrt[5])^(-1), -1/2*Sqrt[(5 - Sqrt[5])/10]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (1 + Sqrt[5])^(-1), -1/2*Sqrt[(5 - Sqrt[5])/10]}, {-Sqrt[1/8 + 1/(8*Sqrt[5])], -(1 + Sqrt[5])^(-1), Sqrt[(5 - Sqrt[5])/10]/2}, {-Sqrt[1/8 + 1/(8*Sqrt[5])], (1 + Sqrt[5])^(-1), Sqrt[(5 - Sqrt[5])/10]/2}, {Sqrt[(5 - Sqrt[5])/10], 0, Sqrt[(5 - Sqrt[5])/10]/2}, {-Sqrt[(5 - Sqrt[5])/10], 0, -1/2*Sqrt[(5 - Sqrt[5])/10]}, {-1/2*Sqrt[1 - 2/Sqrt[5]], -1/2, -1/2*Sqrt[(5 - Sqrt[5])/10]}, {-1/2*Sqrt[1 - 2/Sqrt[5]], 1/2, -1/2*Sqrt[(5 - Sqrt[5])/10]}, {Sqrt[1 - 2/Sqrt[5]]/2, -1/2, Sqrt[(5 - Sqrt[5])/10]/2}, {Sqrt[1 - 2/Sqrt[5]]/2, 1/2, Sqrt[(5 - Sqrt[5])/10]/2}}"#,
    faces_src: r#"{{1, 7, 5}, {6, 7, 1}, {1, 5, 12}, {11, 6, 1}, {12, 11, 1}, {2, 8, 3}, {4, 8, 2}, {2, 3, 10}, {9, 4, 2}, {10, 9, 2}, {12, 3, 8}, {8, 4, 11}, {8, 11, 12}, {10, 5, 7}, {7, 6, 9}, {7, 9, 10}, {3, 5, 10}, {12, 5, 3}, {9, 6, 4}, {4, 6, 11}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Isohedron\", \"KeplerPoinsot\", \
      \"Regular\", \"Rigid\"}",
  },
  // Truncating a Platonic solid's corners gives an Archimedean solid with
  // two face types (a polygon per original face, plus one new polygon per
  // truncated vertex). None of the three below has a true insphere — the
  // two face types sit at different distances from the center — so
  // "Inradius" reports Missing["NotApplicable"], matching the icosahedral
  // Archimedean entries below.
  PolyhedronInfo {
    name: "TruncatedTetrahedron",
    vertex_count: 12,
    edge_count: 18,
    face_count: 8,
    // wolframscript leaves the radical in the denominator here.
    volume: "23/(6*Sqrt[2])",
    surface_area: "7*Sqrt[3]",
    circumradius: "Sqrt[22]/4",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "3/(2*Sqrt[2])",
    // A regular tetrahedron (cube corners with an even number of minus
    // signs) with each corner cut off a third of the way along every
    // incident edge — exactly the ratio that makes the new hexagonal
    // faces regular.
    vertices_src: r#"{{0, -1, -1/2*Sqrt[3/2]}, {0, 1, -1/2*Sqrt[3/2]}, {-(1/Sqrt[3]), -1, 1/(2*Sqrt[6])}, {-(1/Sqrt[3]), 1, 1/(2*Sqrt[6])}, {-1/2*1/Sqrt[3], -1/2, 5/(2*Sqrt[6])}, {-1/2*1/Sqrt[3], 1/2, 5/(2*Sqrt[6])}, {1/Sqrt[3], 0, 5/(2*Sqrt[6])}, {2/Sqrt[3], 0, 1/(2*Sqrt[6])}, {-1/2*Sqrt[3], -1/2, -1/2*Sqrt[3/2]}, {-1/2*Sqrt[3], 1/2, -1/2*Sqrt[3/2]}, {Sqrt[3]/2, -1/2, -1/2*Sqrt[3/2]}, {Sqrt[3]/2, 1/2, -1/2*Sqrt[3/2]}}"#,
    faces_src: r#"{{11, 12, 8}, {3, 9, 1}, {2, 10, 4}, {6, 5, 7}, {11, 8, 7, 5, 3, 1}, {2, 4, 6, 7, 8, 12}, {9, 3, 5, 6, 4, 10}, {2, 12, 11, 1, 9, 10}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Archimedean\", \"Canonical\", \"Convex\", \
      \"Equilateral\", \"Rigid\", \"Rupert\", \"Simple\", \
      \"Uniform\", \"Zalgaller\"}",
  },
  PolyhedronInfo {
    name: "TruncatedOctahedron",
    vertex_count: 24,
    edge_count: 36,
    face_count: 14,
    volume: "8*Sqrt[2]",
    surface_area: "6 + 12*Sqrt[3]",
    circumradius: "Sqrt[10]/2",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "3/2",
    // All permutations of {0, ±Sqrt[2]/2, ±Sqrt[2]} — the space-filling
    // truncation of the octahedron (Kelvin's tetrakaidecahedron).
    vertices_src: r#"{{-3/2, -1/2, 0}, {-3/2, 1/2, 0}, {-1, -1, -(1/Sqrt[2])}, {-1, -1, 1/Sqrt[2]}, {-1, 1, -(1/Sqrt[2])}, {-1, 1, 1/Sqrt[2]}, {-1/2, -3/2, 0}, {-1/2, -1/2, -Sqrt[2]}, {-1/2, -1/2, Sqrt[2]}, {-1/2, 1/2, -Sqrt[2]}, {-1/2, 1/2, Sqrt[2]}, {-1/2, 3/2, 0}, {1/2, -3/2, 0}, {1/2, -1/2, -Sqrt[2]}, {1/2, -1/2, Sqrt[2]}, {1/2, 1/2, -Sqrt[2]}, {1/2, 1/2, Sqrt[2]}, {1/2, 3/2, 0}, {1, -1, -(1/Sqrt[2])}, {1, -1, 1/Sqrt[2]}, {1, 1, -(1/Sqrt[2])}, {1, 1, 1/Sqrt[2]}, {3/2, -1/2, 0}, {3/2, 1/2, 0}}"#,
    faces_src: r#"{{17, 11, 9, 15}, {14, 8, 10, 16}, {22, 24, 21, 18}, {12, 5, 2, 6}, {13, 19, 23, 20}, {4, 1, 3, 7}, {19, 13, 7, 3, 8, 14}, {15, 9, 4, 7, 13, 20}, {16, 10, 5, 12, 18, 21}, {22, 18, 12, 6, 11, 17}, {20, 23, 24, 22, 17, 15}, {14, 16, 21, 24, 23, 19}, {9, 11, 6, 2, 1, 4}, {3, 1, 2, 5, 10, 8}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Archimedean\", \"Canonical\", \"Convex\", \
      \"Equilateral\", \"Rigid\", \"Rupert\", \"Simple\", \
      \"SpaceFilling\", \"Uniform\", \"Zalgaller\"}",
  },
  PolyhedronInfo {
    name: "TruncatedCube",
    vertex_count: 24,
    edge_count: 36,
    face_count: 14,
    volume: "(7*(3 + 2*Sqrt[2]))/3",
    surface_area: "2*(6 + 6*Sqrt[2] + Sqrt[3])",
    circumradius: "Sqrt[7 + 4*Sqrt[2]]/2",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "(2 + Sqrt[2])/2",
    // All permutations of {±1/2, ±(1 + Sqrt[2])/2, ±(1 + Sqrt[2])/2} —
    // a cube with each corner cut off at the ratio that makes the new
    // triangles equilateral and the faces regular octagons.
    vertices_src: r#"{{-1/2, 1/2 + 1/Sqrt[2], 1/2 + 1/Sqrt[2]}, {-1/2, 1/2 + 1/Sqrt[2], (2 - 2*Sqrt[2])^(-1)}, {-1/2, (2 - 2*Sqrt[2])^(-1), 1/2 + 1/Sqrt[2]}, {-1/2, (2 - 2*Sqrt[2])^(-1), (2 - 2*Sqrt[2])^(-1)}, {1/2, 1/2 + 1/Sqrt[2], 1/2 + 1/Sqrt[2]}, {1/2, 1/2 + 1/Sqrt[2], (2 - 2*Sqrt[2])^(-1)}, {1/2, (2 - 2*Sqrt[2])^(-1), 1/2 + 1/Sqrt[2]}, {1/2, (2 - 2*Sqrt[2])^(-1), (2 - 2*Sqrt[2])^(-1)}, {1/2 + 1/Sqrt[2], -1/2, 1/2 + 1/Sqrt[2]}, {1/2 + 1/Sqrt[2], -1/2, (2 - 2*Sqrt[2])^(-1)}, {1/2 + 1/Sqrt[2], 1/2, 1/2 + 1/Sqrt[2]}, {1/2 + 1/Sqrt[2], 1/2, (2 - 2*Sqrt[2])^(-1)}, {1/2 + 1/Sqrt[2], 1/2 + 1/Sqrt[2], -1/2}, {1/2 + 1/Sqrt[2], 1/2 + 1/Sqrt[2], 1/2}, {1/2 + 1/Sqrt[2], (2 - 2*Sqrt[2])^(-1), -1/2}, {1/2 + 1/Sqrt[2], (2 - 2*Sqrt[2])^(-1), 1/2}, {(2 - 2*Sqrt[2])^(-1), -1/2, 1/2 + 1/Sqrt[2]}, {(2 - 2*Sqrt[2])^(-1), -1/2, (2 - 2*Sqrt[2])^(-1)}, {(2 - 2*Sqrt[2])^(-1), 1/2, 1/2 + 1/Sqrt[2]}, {(2 - 2*Sqrt[2])^(-1), 1/2, (2 - 2*Sqrt[2])^(-1)}, {(2 - 2*Sqrt[2])^(-1), 1/2 + 1/Sqrt[2], -1/2}, {(2 - 2*Sqrt[2])^(-1), 1/2 + 1/Sqrt[2], 1/2}, {(2 - 2*Sqrt[2])^(-1), (2 - 2*Sqrt[2])^(-1), -1/2}, {(2 - 2*Sqrt[2])^(-1), (2 - 2*Sqrt[2])^(-1), 1/2}}"#,
    faces_src: r#"{{6, 12, 10, 8, 4, 18, 20, 2}, {1, 19, 17, 3, 7, 9, 11, 5}, {3, 24, 23, 4, 8, 15, 16, 7}, {5, 14, 13, 6, 2, 21, 22, 1}, {9, 16, 15, 10, 12, 13, 14, 11}, {19, 22, 21, 20, 18, 23, 24, 17}, {16, 9, 7}, {5, 11, 14}, {3, 17, 24}, {22, 19, 1}, {8, 10, 15}, {13, 12, 6}, {23, 18, 4}, {2, 20, 21}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Archimedean\", \"Canonical\", \"Convex\", \
      \"Equilateral\", \"Rigid\", \"Rupert\", \"Simple\", \
      \"Uniform\", \"Zalgaller\"}",
  },
  PolyhedronInfo {
    name: "SmallRhombicuboctahedron",
    vertex_count: 24,
    edge_count: 48,
    face_count: 26,
    // wolframscript splits off the integer part of the volume rather than
    // putting the whole sum over 3, and pulls the common 2 out of the
    // surface area rather than distributing it.
    volume: "4 + (10*Sqrt[2])/3",
    surface_area: "2*(9 + Sqrt[3])",
    circumradius: "Sqrt[5 + 2*Sqrt[2]]/2",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "Sqrt[4 + 2*Sqrt[2]]/2",
    // All permutations of {±1/2, ±1/2, ±(1 + Sqrt[2])/2} — the cuboctahedron
    // with its square faces pulled apart and re-joined through a new square
    // at every vertex and edge.
    vertices_src: r#"{{-1/2, -1/2, -1/2 - 1/Sqrt[2]}, {-1/2, -1/2, 1/2 + 1/Sqrt[2]}, {-1/2, 1/2, -1/2 - 1/Sqrt[2]}, {-1/2, 1/2, 1/2 + 1/Sqrt[2]}, {-1/2, -1/2 - 1/Sqrt[2], -1/2}, {-1/2, -1/2 - 1/Sqrt[2], 1/2}, {-1/2, 1/2 + 1/Sqrt[2], -1/2}, {-1/2, 1/2 + 1/Sqrt[2], 1/2}, {1/2, -1/2, -1/2 - 1/Sqrt[2]}, {1/2, -1/2, 1/2 + 1/Sqrt[2]}, {1/2, 1/2, -1/2 - 1/Sqrt[2]}, {1/2, 1/2, 1/2 + 1/Sqrt[2]}, {1/2, -1/2 - 1/Sqrt[2], -1/2}, {1/2, -1/2 - 1/Sqrt[2], 1/2}, {1/2, 1/2 + 1/Sqrt[2], -1/2}, {1/2, 1/2 + 1/Sqrt[2], 1/2}, {-1/2 - 1/Sqrt[2], -1/2, -1/2}, {-1/2 - 1/Sqrt[2], -1/2, 1/2}, {-1/2 - 1/Sqrt[2], 1/2, -1/2}, {-1/2 - 1/Sqrt[2], 1/2, 1/2}, {1/2 + 1/Sqrt[2], -1/2, -1/2}, {1/2 + 1/Sqrt[2], -1/2, 1/2}, {1/2 + 1/Sqrt[2], 1/2, -1/2}, {1/2 + 1/Sqrt[2], 1/2, 1/2}}"#,
    faces_src: r#"{{3, 11, 9, 1}, {2, 10, 12, 4}, {24, 22, 21, 23}, {19, 17, 18, 20}, {5, 13, 14, 6}, {8, 16, 15, 7}, {13, 21, 22, 14}, {16, 24, 23, 15}, {6, 18, 17, 5}, {7, 19, 20, 8}, {6, 14, 10, 2}, {4, 12, 16, 8}, {22, 24, 12, 10}, {2, 4, 20, 18}, {1, 9, 13, 5}, {7, 15, 11, 3}, {9, 11, 23, 21}, {17, 19, 3, 1}, {22, 10, 14}, {16, 12, 24}, {6, 2, 18}, {20, 4, 8}, {13, 9, 21}, {23, 11, 15}, {17, 1, 5}, {7, 3, 19}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Archimedean\", \"Canonical\", \"Convex\", \
      \"Equilateral\", \"Rigid\", \"Rupert\", \"Simple\", \
      \"Uniform\", \"Zalgaller\"}",
  },
  // The rhombic dodecahedron is the one Catalan solid here: its faces are
  // rhombi, not regular polygons, so it has no circumradius (its vertices
  // are not all the same distance from the center).
  PolyhedronInfo {
    name: "RhombicDodecahedron",
    vertex_count: 14,
    edge_count: 24,
    face_count: 12,
    volume: "16/(3*Sqrt[3])",
    surface_area: "8*Sqrt[2]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Sqrt[2/3]",
    midradius: "(2*Sqrt[2])/3",
    vertices_src: r#"{{-Sqrt[2/3], -Sqrt[2/3], 0}, {-Sqrt[2/3], 0, -(1/Sqrt[3])}, {-Sqrt[2/3], 0, 1/Sqrt[3]}, {-Sqrt[2/3], Sqrt[2/3], 0}, {0, -Sqrt[2/3], -(1/Sqrt[3])}, {0, -Sqrt[2/3], 1/Sqrt[3]}, {0, 0, -2/Sqrt[3]}, {0, 0, 2/Sqrt[3]}, {0, Sqrt[2/3], -(1/Sqrt[3])}, {0, Sqrt[2/3], 1/Sqrt[3]}, {Sqrt[2/3], -Sqrt[2/3], 0}, {Sqrt[2/3], 0, -(1/Sqrt[3])}, {Sqrt[2/3], 0, 1/Sqrt[3]}, {Sqrt[2/3], Sqrt[2/3], 0}}"#,
    faces_src: r#"{{2, 1, 3, 4}, {1, 2, 7, 5}, {6, 8, 3, 1}, {2, 4, 9, 7}, {8, 10, 4, 3}, {11, 6, 1, 5}, {9, 4, 10, 14}, {5, 7, 12, 11}, {11, 13, 8, 6}, {7, 9, 14, 12}, {13, 14, 10, 8}, {14, 13, 11, 12}}"#,
    classes_src: "\
      {\"Amphichiral\", \"ArchimedeanDual\", \"Canonical\", \
      \"Convex\", \"Equilateral\", \"Isohedron\", \
      \"Parallelohedron\", \"Plesiohedron\", \"Rigid\", \"Rupert\", \
      \"Simple\", \"SpaceFilling\", \"Stereohedron\", \
      \"UniformDual\", \"Zonohedron\"}",
  },
  PolyhedronInfo {
    name: "DeltoidalHexecontahedron",
    vertex_count: 62,
    edge_count: 120,
    face_count: 60,
    volume: "Sqrt[29530/9 + (13204*Sqrt[5])/9]",
    surface_area: "Sqrt[4370 + 1850*Sqrt[5]]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Root[121 - 5710*#1^2 + 820*#1^4 & , 4, 0]",
    midradius: "5/4 + 13/(4*Sqrt[5])",
    vertices_src: r#"{{0, 0, -11/Sqrt[85 - 31*Sqrt[5]]}, {0, 0, 11/Sqrt[85 - 31*Sqrt[5]]}, {0, -11/Sqrt[85 - 31*Sqrt[5]], 0}, {0, 11/Sqrt[85 - 31*Sqrt[5]], 0}, {0, -1/3*Sqrt[53/2 + 59/Sqrt[5]], -1/6*Sqrt[41 + 89/Sqrt[5]]}, {0, -1/3*Sqrt[53/2 + 59/Sqrt[5]], Sqrt[41 + 89/Sqrt[5]]/6}, {0, -Sqrt[1/2 + 1/Sqrt[5]], -1/2*Sqrt[13 + 29/Sqrt[5]]}, {0, -Sqrt[1/2 + 1/Sqrt[5]], Sqrt[13 + 29/Sqrt[5]]/2}, {0, Sqrt[1/2 + 1/Sqrt[5]], -1/2*Sqrt[13 + 29/Sqrt[5]]}, {0, Sqrt[1/2 + 1/Sqrt[5]], Sqrt[13 + 29/Sqrt[5]]/2}, {0, Sqrt[53/18 + 59/(9*Sqrt[5])], -1/6*Sqrt[41 + 89/Sqrt[5]]}, {0, Sqrt[53/18 + 59/(9*Sqrt[5])], Sqrt[41 + 89/Sqrt[5]]/6}, {-11/Sqrt[85 - 31*Sqrt[5]], 0, 0}, {-1/4*Sqrt[17 + 31/Sqrt[5]], -1/4*Sqrt[41 + 89/Sqrt[5]], Sqrt[5/2 + 1/Sqrt[5]]/2}, {-1/4*Sqrt[17 + 31/Sqrt[5]], -1/4*Sqrt[41 + 89/Sqrt[5]], -1/2*Sqrt[5/2 + 1/Sqrt[5]]}, {-1/4*Sqrt[17 + 31/Sqrt[5]], Sqrt[41 + 89/Sqrt[5]]/4, Sqrt[5/2 + 1/Sqrt[5]]/2}, {-1/4*Sqrt[17 + 31/Sqrt[5]], Sqrt[41 + 89/Sqrt[5]]/4, -1/2*Sqrt[5/2 + 1/Sqrt[5]]}, {Sqrt[17 + 31/Sqrt[5]]/4, -1/4*Sqrt[41 + 89/Sqrt[5]], Sqrt[5/2 + 1/Sqrt[5]]/2}, {Sqrt[17 + 31/Sqrt[5]]/4, -1/4*Sqrt[41 + 89/Sqrt[5]], -1/2*Sqrt[5/2 + 1/Sqrt[5]]}, {Sqrt[17 + 31/Sqrt[5]]/4, Sqrt[41 + 89/Sqrt[5]]/4, Sqrt[5/2 + 1/Sqrt[5]]/2}, {Sqrt[17 + 31/Sqrt[5]]/4, Sqrt[41 + 89/Sqrt[5]]/4, -1/2*Sqrt[5/2 + 1/Sqrt[5]]}, {11/Sqrt[85 - 31*Sqrt[5]], 0, 0}, {-1/2*Sqrt[13 + 29/Sqrt[5]], 0, -Sqrt[1/2 + 1/Sqrt[5]]}, {-1/2*Sqrt[13 + 29/Sqrt[5]], 0, Sqrt[1/2 + 1/Sqrt[5]]}, {-1/2*Sqrt[5 + 11/Sqrt[5]], -1/2*Sqrt[5 + 11/Sqrt[5]], -1/2*Sqrt[5 + 11/Sqrt[5]]}, {-1/2*Sqrt[5 + 11/Sqrt[5]], -1/2*Sqrt[5 + 11/Sqrt[5]], Sqrt[5 + 11/Sqrt[5]]/2}, {-1/2*Sqrt[5 + 11/Sqrt[5]], Sqrt[5 + 11/Sqrt[5]]/2, -1/2*Sqrt[5 + 11/Sqrt[5]]}, {-1/2*Sqrt[5 + 11/Sqrt[5]], Sqrt[5 + 11/Sqrt[5]]/2, Sqrt[5 + 11/Sqrt[5]]/2}, {-1/3*Sqrt[53/2 + 59/Sqrt[5]], -1/6*Sqrt[41 + 89/Sqrt[5]], 0}, {-1/3*Sqrt[53/2 + 59/Sqrt[5]], Sqrt[41 + 89/Sqrt[5]]/6, 0}, {-Sqrt[1/2 + 1/Sqrt[5]], -1/2*Sqrt[13 + 29/Sqrt[5]], 0}, {-Sqrt[1/2 + 1/Sqrt[5]], Sqrt[13 + 29/Sqrt[5]]/2, 0}, {-1/6*Sqrt[41 + 89/Sqrt[5]], 0, -1/3*Sqrt[53/2 + 59/Sqrt[5]]}, {-1/6*Sqrt[41 + 89/Sqrt[5]], 0, Sqrt[53/18 + 59/(9*Sqrt[5])]}, {-1/4*Sqrt[41 + 89/Sqrt[5]], Sqrt[5/2 + 1/Sqrt[5]]/2, -1/4*Sqrt[17 + 31/Sqrt[5]]}, {-1/4*Sqrt[41 + 89/Sqrt[5]], Sqrt[5/2 + 1/Sqrt[5]]/2, Sqrt[17 + 31/Sqrt[5]]/4}, {-1/4*Sqrt[41 + 89/Sqrt[5]], -1/2*Sqrt[5/2 + 1/Sqrt[5]], -1/4*Sqrt[17 + 31/Sqrt[5]]}, {-1/4*Sqrt[41 + 89/Sqrt[5]], -1/2*Sqrt[5/2 + 1/Sqrt[5]], Sqrt[17 + 31/Sqrt[5]]/4}, {Sqrt[5/2 + 1/Sqrt[5]]/2, -1/4*Sqrt[17 + 31/Sqrt[5]], -1/4*Sqrt[41 + 89/Sqrt[5]]}, {Sqrt[5/2 + 1/Sqrt[5]]/2, -1/4*Sqrt[17 + 31/Sqrt[5]], Sqrt[41 + 89/Sqrt[5]]/4}, {Sqrt[5/2 + 1/Sqrt[5]]/2, Sqrt[17 + 31/Sqrt[5]]/4, -1/4*Sqrt[41 + 89/Sqrt[5]]}, {Sqrt[5/2 + 1/Sqrt[5]]/2, Sqrt[17 + 31/Sqrt[5]]/4, Sqrt[41 + 89/Sqrt[5]]/4}, {-1/2*Sqrt[5/2 + 1/Sqrt[5]], -1/4*Sqrt[17 + 31/Sqrt[5]], -1/4*Sqrt[41 + 89/Sqrt[5]]}, {-1/2*Sqrt[5/2 + 1/Sqrt[5]], -1/4*Sqrt[17 + 31/Sqrt[5]], Sqrt[41 + 89/Sqrt[5]]/4}, {-1/2*Sqrt[5/2 + 1/Sqrt[5]], Sqrt[17 + 31/Sqrt[5]]/4, -1/4*Sqrt[41 + 89/Sqrt[5]]}, {-1/2*Sqrt[5/2 + 1/Sqrt[5]], Sqrt[17 + 31/Sqrt[5]]/4, Sqrt[41 + 89/Sqrt[5]]/4}, {Sqrt[41 + 89/Sqrt[5]]/6, 0, -1/3*Sqrt[53/2 + 59/Sqrt[5]]}, {Sqrt[41 + 89/Sqrt[5]]/6, 0, Sqrt[53/18 + 59/(9*Sqrt[5])]}, {Sqrt[41 + 89/Sqrt[5]]/4, Sqrt[5/2 + 1/Sqrt[5]]/2, -1/4*Sqrt[17 + 31/Sqrt[5]]}, {Sqrt[41 + 89/Sqrt[5]]/4, Sqrt[5/2 + 1/Sqrt[5]]/2, Sqrt[17 + 31/Sqrt[5]]/4}, {Sqrt[41 + 89/Sqrt[5]]/4, -1/2*Sqrt[5/2 + 1/Sqrt[5]], -1/4*Sqrt[17 + 31/Sqrt[5]]}, {Sqrt[41 + 89/Sqrt[5]]/4, -1/2*Sqrt[5/2 + 1/Sqrt[5]], Sqrt[17 + 31/Sqrt[5]]/4}, {Sqrt[1/2 + 1/Sqrt[5]], -1/2*Sqrt[13 + 29/Sqrt[5]], 0}, {Sqrt[1/2 + 1/Sqrt[5]], Sqrt[13 + 29/Sqrt[5]]/2, 0}, {Sqrt[53/18 + 59/(9*Sqrt[5])], -1/6*Sqrt[41 + 89/Sqrt[5]], 0}, {Sqrt[53/18 + 59/(9*Sqrt[5])], Sqrt[41 + 89/Sqrt[5]]/6, 0}, {Sqrt[5 + 11/Sqrt[5]]/2, -1/2*Sqrt[5 + 11/Sqrt[5]], -1/2*Sqrt[5 + 11/Sqrt[5]]}, {Sqrt[5 + 11/Sqrt[5]]/2, -1/2*Sqrt[5 + 11/Sqrt[5]], Sqrt[5 + 11/Sqrt[5]]/2}, {Sqrt[5 + 11/Sqrt[5]]/2, Sqrt[5 + 11/Sqrt[5]]/2, -1/2*Sqrt[5 + 11/Sqrt[5]]}, {Sqrt[5 + 11/Sqrt[5]]/2, Sqrt[5 + 11/Sqrt[5]]/2, Sqrt[5 + 11/Sqrt[5]]/2}, {Sqrt[13 + 29/Sqrt[5]]/2, 0, -Sqrt[1/2 + 1/Sqrt[5]]}, {Sqrt[13 + 29/Sqrt[5]]/2, 0, Sqrt[1/2 + 1/Sqrt[5]]}}"#,
    faces_src: r#"{{43, 33, 1, 7}, {8, 2, 34, 44}, {33, 45, 9, 1}, {2, 10, 46, 34}, {31, 15, 5, 3}, {3, 6, 14, 31}, {17, 32, 4, 11}, {12, 4, 32, 16}, {39, 5, 43, 7}, {40, 8, 44, 6}, {9, 45, 11, 41}, {12, 46, 10, 42}, {39, 7, 1, 47}, {48, 2, 8, 40}, {1, 9, 41, 47}, {48, 42, 10, 2}, {53, 3, 5, 19}, {18, 6, 3, 53}, {11, 4, 54, 21}, {20, 54, 4, 12}, {33, 37, 23, 35}, {24, 38, 34, 36}, {15, 25, 43, 5}, {6, 44, 26, 14}, {45, 27, 17, 11}, {12, 16, 28, 46}, {29, 37, 25, 15}, {14, 26, 38, 29}, {27, 35, 30, 17}, {16, 30, 36, 28}, {29, 13, 23, 37}, {38, 24, 13, 29}, {23, 13, 30, 35}, {36, 30, 13, 24}, {15, 31, 14, 29}, {25, 37, 33, 43}, {44, 34, 38, 26}, {33, 35, 27, 45}, {46, 28, 36, 34}, {17, 30, 16, 32}, {19, 5, 39, 57}, {58, 40, 6, 18}, {41, 11, 21, 59}, {60, 20, 12, 42}, {19, 57, 51, 55}, {55, 52, 58, 18}, {49, 59, 21, 56}, {56, 20, 60, 50}, {55, 51, 61, 22}, {22, 62, 52, 55}, {61, 49, 56, 22}, {22, 56, 50, 62}, {55, 18, 53, 19}, {57, 39, 47, 51}, {52, 48, 40, 58}, {47, 41, 59, 49}, {50, 60, 42, 48}, {54, 20, 56, 21}, {49, 61, 51, 47}, {50, 48, 52, 62}}"#,
    classes_src: "\
      {\"Amphichiral\", \"ArchimedeanDual\", \"Canonical\", \
      \"Convex\", \"Isohedron\", \"Rigid\", \"Simple\", \
      \"UniformDual\"}",
  },
  PolyhedronInfo {
    name: "Cuboctahedron",
    vertex_count: 12,
    edge_count: 24,
    face_count: 14,
    volume: "5*Sqrt[2]/3",
    surface_area: "2*(3 + Sqrt[3])",
    circumradius: "1",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "Sqrt[3]/2",
    // The midpoints of a cube's edges, scaled to unit edge length.
    vertices_src: r#"{{-1, 0, 0}, {-1/2, -1/2, -(1/Sqrt[2])}, {-1/2, -1/2, 1/Sqrt[2]}, {-1/2, 1/2, -(1/Sqrt[2])}, {-1/2, 1/2, 1/Sqrt[2]}, {0, -1, 0}, {0, 1, 0}, {1/2, -1/2, -(1/Sqrt[2])}, {1/2, -1/2, 1/Sqrt[2]}, {1/2, 1/2, -(1/Sqrt[2])}, {1/2, 1/2, 1/Sqrt[2]}, {1, 0, 0}}"#,
    faces_src: r#"{{4, 10, 8, 2}, {3, 9, 11, 5}, {9, 6, 8, 12}, {3, 1, 2, 6}, {5, 7, 4, 1}, {11, 12, 10, 7}, {12, 11, 9}, {3, 5, 1}, {6, 9, 3}, {5, 11, 7}, {8, 10, 12}, {1, 4, 2}, {2, 8, 6}, {7, 10, 4}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Archimedean\", \"Canonical\", \"Convex\", \
      \"Equilateral\", \"Quasiregular\", \"Rigid\", \"Rupert\", \
      \"Simple\", \"Uniform\"}",
  },
  PolyhedronInfo {
    name: "Icosidodecahedron",
    vertex_count: 30,
    edge_count: 60,
    face_count: 32,
    volume: "(45 + 17*Sqrt[5])/6",
    surface_area: "Sqrt[30*(10 + 3*Sqrt[5] + Sqrt[75 + 30*Sqrt[5]])]",
    circumradius: "(1 + Sqrt[5])/2",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "Sqrt[5 + 2*Sqrt[5]]/2",
    vertices_src: r#"{{0, (-1 - Sqrt[5])/2, 0}, {0, (1 + Sqrt[5])/2, 0}, {Sqrt[1/8 - 1/(8*Sqrt[5])], (-1 - Sqrt[5])/4, -Sqrt[1 + 2/Sqrt[5]]}, {Sqrt[1/8 - 1/(8*Sqrt[5])], (1 + Sqrt[5])/4, -Sqrt[1 + 2/Sqrt[5]]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (-3 - Sqrt[5])/4, Sqrt[(5 + Sqrt[5])/10]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (3 + Sqrt[5])/4, Sqrt[(5 + Sqrt[5])/10]}, {Sqrt[1/4 + 1/(2*Sqrt[5])], -1/2, Sqrt[1 + 2/Sqrt[5]]}, {Sqrt[1/4 + 1/(2*Sqrt[5])], 1/2, Sqrt[1 + 2/Sqrt[5]]}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (-1 - Sqrt[5])/4, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0]}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (1 + Sqrt[5])/4, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0]}, {-Sqrt[1 + 2/Sqrt[5]], 0, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0]}, {-1/2*Sqrt[1 + 2/Sqrt[5]], -1/2, -Sqrt[1 + 2/Sqrt[5]]}, {-1/2*Sqrt[1 + 2/Sqrt[5]], 1/2, -Sqrt[1 + 2/Sqrt[5]]}, {Sqrt[1 + 2/Sqrt[5]], 0, Sqrt[(5 + Sqrt[5])/10]}, {Sqrt[5/8 + Sqrt[5]/8], -1/8*(1 + Sqrt[5])^2, 0}, {Sqrt[5/8 + Sqrt[5]/8], (3 + Sqrt[5])/4, 0}, {Sqrt[(5 + Sqrt[5])/10], 0, -Sqrt[1 + 2/Sqrt[5]]}, {-1/2*Sqrt[(5 + Sqrt[5])/2], -1/8*(1 + Sqrt[5])^2, 0}, {-1/2*Sqrt[(5 + Sqrt[5])/2], (3 + Sqrt[5])/4, 0}, {-1/2*Sqrt[5 + 2*Sqrt[5]], -1/2, 0}, {-1/2*Sqrt[5 + 2*Sqrt[5]], 1/2, 0}, {Sqrt[5 + 2*Sqrt[5]]/2, -1/2, 0}, {Sqrt[5 + 2*Sqrt[5]]/2, 1/2, 0}, {Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 0, Sqrt[1 + 2/Sqrt[5]]}, {Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0], (-1 - Sqrt[5])/4, Sqrt[(5 + Sqrt[5])/10]}, {Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0], (1 + Sqrt[5])/4, Sqrt[(5 + Sqrt[5])/10]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (-3 - Sqrt[5])/4, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (3 + Sqrt[5])/4, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0], (-1 - Sqrt[5])/4, Sqrt[1 + 2/Sqrt[5]]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0], (1 + Sqrt[5])/4, Sqrt[1 + 2/Sqrt[5]]}}"#,
    faces_src: r#"{{30, 24, 29, 7, 8}, {26, 24, 30}, {25, 29, 24}, {5, 7, 29}, {14, 8, 7}, {6, 30, 8}, {16, 2, 6}, {19, 21, 26}, {20, 18, 25}, {1, 15, 5}, {22, 23, 14}, {2, 19, 26, 30, 6}, {21, 20, 25, 24, 26}, {18, 1, 5, 29, 25}, {15, 22, 14, 7, 5}, {23, 16, 6, 8, 14}, {12, 13, 4, 17, 3}, {3, 17, 9}, {17, 4, 10}, {4, 13, 28}, {13, 12, 11}, {12, 3, 27}, {27, 1, 18}, {9, 22, 15}, {10, 16, 23}, {28, 19, 2}, {11, 20, 21}, {27, 3, 9, 15, 1}, {9, 17, 10, 23, 22}, {10, 4, 28, 2, 16}, {28, 13, 11, 21, 19}, {11, 12, 27, 18, 20}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Archimedean\", \"Canonical\", \"Convex\", \
      \"Equilateral\", \"Quasiregular\", \"Rigid\", \"Rupert\", \
      \"Simple\", \"Uniform\"}",
  },
  PolyhedronInfo {
    name: "DisdyakisTriacontahedron",
    vertex_count: 62,
    edge_count: 180,
    face_count: 120,
    volume: "Sqrt[88590 + 39612*Sqrt[5]]/5",
    surface_area: "Sqrt[22626/5 + 9738/Sqrt[5]]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Sqrt[3477/964 + 7707/(964*Sqrt[5])]",
    midradius: "5/4 + 13/(4*Sqrt[5])",
    vertices_src: r#"{{0, 0, -1/2*Sqrt[15 + 33/Sqrt[5]]}, {0, 0, Sqrt[15 + 33/Sqrt[5]]/2}, {0, -1/2*Sqrt[15 + 33/Sqrt[5]], 0}, {0, Sqrt[15 + 33/Sqrt[5]]/2, 0}, {0, -Sqrt[5/6 + 1/(3*Sqrt[5])], -1/2*Sqrt[41/3 + 89/(3*Sqrt[5])]}, {0, Sqrt[5/6 + 1/(3*Sqrt[5])], -1/2*Sqrt[41/3 + 89/(3*Sqrt[5])]}, {0, -Sqrt[5/6 + 1/(3*Sqrt[5])], Sqrt[41/12 + 89/(12*Sqrt[5])]}, {0, Sqrt[5/6 + 1/(3*Sqrt[5])], Sqrt[41/12 + 89/(12*Sqrt[5])]}, {-1/2*Sqrt[15 + 33/Sqrt[5]], 0, 0}, {Sqrt[15 + 33/Sqrt[5]]/2, 0, 0}, {-11/Sqrt[255 - 93*Sqrt[5]], -11/Sqrt[255 - 93*Sqrt[5]], -11/Sqrt[255 - 93*Sqrt[5]]}, {11/Sqrt[255 - 93*Sqrt[5]], 11/Sqrt[255 - 93*Sqrt[5]], 11/Sqrt[255 - 93*Sqrt[5]]}, {-1/2*Sqrt[41/3 + 89/(3*Sqrt[5])], 0, -Sqrt[5/6 + 1/(3*Sqrt[5])]}, {-Sqrt[5/6 + 1/(3*Sqrt[5])], -1/2*Sqrt[41/3 + 89/(3*Sqrt[5])], 0}, {-1/2*Sqrt[3/2 + 3/Sqrt[5]], -1/4*Sqrt[15 + 33/Sqrt[5]], -1/4*Sqrt[39 + 87/Sqrt[5]]}, {-1/4*Sqrt[39 + 87/Sqrt[5]], -1/2*Sqrt[3/2 + 3/Sqrt[5]], -1/4*Sqrt[15 + 33/Sqrt[5]]}, {-1/4*Sqrt[15 + 33/Sqrt[5]], -1/4*Sqrt[39 + 87/Sqrt[5]], -1/2*Sqrt[3/2 + 3/Sqrt[5]]}, {-1/2*Sqrt[3/2 + 3/Sqrt[5]], Sqrt[15 + 33/Sqrt[5]]/4, -1/4*Sqrt[39 + 87/Sqrt[5]]}, {-1/4*Sqrt[39 + 87/Sqrt[5]], -1/2*Sqrt[3/2 + 3/Sqrt[5]], Sqrt[15 + 33/Sqrt[5]]/4}, {Sqrt[15 + 33/Sqrt[5]]/4, -1/4*Sqrt[39 + 87/Sqrt[5]], -1/2*Sqrt[3/2 + 3/Sqrt[5]]}, {-1/2*Sqrt[41/3 + 89/(3*Sqrt[5])], 0, Sqrt[5/6 + 1/(3*Sqrt[5])]}, {Sqrt[5/6 + 1/(3*Sqrt[5])], -1/2*Sqrt[41/3 + 89/(3*Sqrt[5])], 0}, {-1/10*Sqrt[123 + 267/Sqrt[5]], 0, -1/5*Sqrt[159/2 + 177/Sqrt[5]]}, {-1/5*Sqrt[159/2 + 177/Sqrt[5]], -1/10*Sqrt[123 + 267/Sqrt[5]], 0}, {0, -1/5*Sqrt[159/2 + 177/Sqrt[5]], -1/10*Sqrt[123 + 267/Sqrt[5]]}, {-1/4*Sqrt[39 + 87/Sqrt[5]], Sqrt[3/8 + 3/(4*Sqrt[5])], -1/4*Sqrt[15 + 33/Sqrt[5]]}, {-1/4*Sqrt[15 + 33/Sqrt[5]], -1/4*Sqrt[39 + 87/Sqrt[5]], Sqrt[3/8 + 3/(4*Sqrt[5])]}, {Sqrt[3/8 + 3/(4*Sqrt[5])], -1/4*Sqrt[15 + 33/Sqrt[5]], -1/4*Sqrt[39 + 87/Sqrt[5]]}, {-1/4*Sqrt[39 + 87/Sqrt[5]], Sqrt[3/8 + 3/(4*Sqrt[5])], Sqrt[15 + 33/Sqrt[5]]/4}, {Sqrt[15 + 33/Sqrt[5]]/4, -1/4*Sqrt[39 + 87/Sqrt[5]], Sqrt[3/8 + 3/(4*Sqrt[5])]}, {Sqrt[3/8 + 3/(4*Sqrt[5])], Sqrt[15 + 33/Sqrt[5]]/4, -1/4*Sqrt[39 + 87/Sqrt[5]]}, {-1/5*Sqrt[159/2 + 177/Sqrt[5]], Sqrt[123 + 267/Sqrt[5]]/10, 0}, {0, -1/5*Sqrt[159/2 + 177/Sqrt[5]], Sqrt[123 + 267/Sqrt[5]]/10}, {Sqrt[123 + 267/Sqrt[5]]/10, 0, -1/5*Sqrt[159/2 + 177/Sqrt[5]]}, {-11/Sqrt[255 - 93*Sqrt[5]], -11/Sqrt[255 - 93*Sqrt[5]], 11/Sqrt[255 - 93*Sqrt[5]]}, {-11/Sqrt[255 - 93*Sqrt[5]], 11/Sqrt[255 - 93*Sqrt[5]], -11/Sqrt[255 - 93*Sqrt[5]]}, {11/Sqrt[255 - 93*Sqrt[5]], -11/Sqrt[255 - 93*Sqrt[5]], -11/Sqrt[255 - 93*Sqrt[5]]}, {-11/Sqrt[255 - 93*Sqrt[5]], 11/Sqrt[255 - 93*Sqrt[5]], 11/Sqrt[255 - 93*Sqrt[5]]}, {11/Sqrt[255 - 93*Sqrt[5]], -11/Sqrt[255 - 93*Sqrt[5]], 11/Sqrt[255 - 93*Sqrt[5]]}, {11/Sqrt[255 - 93*Sqrt[5]], 11/Sqrt[255 - 93*Sqrt[5]], -11/Sqrt[255 - 93*Sqrt[5]]}, {-1/2*Sqrt[3/2 + 3/Sqrt[5]], -1/4*Sqrt[15 + 33/Sqrt[5]], Sqrt[39 + 87/Sqrt[5]]/4}, {-1/4*Sqrt[15 + 33/Sqrt[5]], Sqrt[39 + 87/Sqrt[5]]/4, -1/2*Sqrt[3/2 + 3/Sqrt[5]]}, {Sqrt[39 + 87/Sqrt[5]]/4, -1/2*Sqrt[3/2 + 3/Sqrt[5]], -1/4*Sqrt[15 + 33/Sqrt[5]]}, {-1/2*Sqrt[3/2 + 3/Sqrt[5]], Sqrt[15 + 33/Sqrt[5]]/4, Sqrt[39 + 87/Sqrt[5]]/4}, {Sqrt[15 + 33/Sqrt[5]]/4, Sqrt[39 + 87/Sqrt[5]]/4, -1/2*Sqrt[3/2 + 3/Sqrt[5]]}, {Sqrt[39 + 87/Sqrt[5]]/4, -1/2*Sqrt[3/2 + 3/Sqrt[5]], Sqrt[15 + 33/Sqrt[5]]/4}, {-1/4*Sqrt[15 + 33/Sqrt[5]], Sqrt[39 + 87/Sqrt[5]]/4, Sqrt[3/8 + 3/(4*Sqrt[5])]}, {Sqrt[3/8 + 3/(4*Sqrt[5])], -1/4*Sqrt[15 + 33/Sqrt[5]], Sqrt[39 + 87/Sqrt[5]]/4}, {Sqrt[39 + 87/Sqrt[5]]/4, Sqrt[3/8 + 3/(4*Sqrt[5])], -1/4*Sqrt[15 + 33/Sqrt[5]]}, {Sqrt[15 + 33/Sqrt[5]]/4, Sqrt[39 + 87/Sqrt[5]]/4, Sqrt[3/8 + 3/(4*Sqrt[5])]}, {Sqrt[3/8 + 3/(4*Sqrt[5])], Sqrt[15 + 33/Sqrt[5]]/4, Sqrt[39 + 87/Sqrt[5]]/4}, {Sqrt[39 + 87/Sqrt[5]]/4, Sqrt[3/8 + 3/(4*Sqrt[5])], Sqrt[15 + 33/Sqrt[5]]/4}, {-Sqrt[5/6 + 1/(3*Sqrt[5])], Sqrt[41/12 + 89/(12*Sqrt[5])], 0}, {Sqrt[41/12 + 89/(12*Sqrt[5])], 0, -Sqrt[5/6 + 1/(3*Sqrt[5])]}, {Sqrt[5/6 + 1/(3*Sqrt[5])], Sqrt[41/12 + 89/(12*Sqrt[5])], 0}, {Sqrt[41/12 + 89/(12*Sqrt[5])], 0, Sqrt[5/6 + 1/(3*Sqrt[5])]}, {-1/10*Sqrt[123 + 267/Sqrt[5]], 0, Sqrt[159/2 + 177/Sqrt[5]]/5}, {0, Sqrt[159/2 + 177/Sqrt[5]]/5, -1/10*Sqrt[123 + 267/Sqrt[5]]}, {Sqrt[159/2 + 177/Sqrt[5]]/5, -1/10*Sqrt[123 + 267/Sqrt[5]], 0}, {0, Sqrt[159/2 + 177/Sqrt[5]]/5, Sqrt[123 + 267/Sqrt[5]]/10}, {Sqrt[123 + 267/Sqrt[5]]/10, 0, Sqrt[159/2 + 177/Sqrt[5]]/5}, {Sqrt[159/2 + 177/Sqrt[5]]/5, Sqrt[123 + 267/Sqrt[5]]/10, 0}}"#,
    faces_src: r#"{{15, 23, 5}, {41, 7, 57}, {6, 23, 18}, {57, 8, 44}, {5, 23, 1}, {57, 7, 2}, {1, 23, 6}, {2, 8, 57}, {14, 25, 3}, {3, 33, 14}, {25, 15, 5}, {7, 41, 33}, {58, 53, 4}, {4, 53, 60}, {6, 18, 58}, {60, 44, 8}, {34, 5, 1}, {7, 61, 2}, {1, 6, 34}, {2, 61, 8}, {25, 22, 3}, {3, 22, 33}, {5, 28, 25}, {33, 48, 7}, {55, 58, 4}, {4, 60, 55}, {58, 31, 6}, {8, 51, 60}, {28, 5, 34}, {48, 61, 7}, {34, 6, 31}, {8, 61, 51}, {13, 16, 24}, {24, 19, 21}, {32, 26, 13}, {21, 29, 32}, {16, 11, 24}, {24, 35, 19}, {32, 36, 26}, {29, 38, 32}, {15, 11, 23}, {57, 35, 41}, {36, 18, 23}, {57, 44, 38}, {17, 25, 14}, {14, 33, 27}, {11, 15, 25}, {33, 41, 35}, {18, 36, 58}, {44, 60, 38}, {42, 53, 58}, {60, 53, 47}, {23, 11, 16}, {19, 35, 57}, {26, 36, 23}, {57, 38, 29}, {9, 13, 24}, {24, 21, 9}, {32, 13, 9}, {9, 21, 32}, {11, 25, 17}, {27, 33, 35}, {42, 58, 36}, {47, 38, 60}, {23, 16, 13}, {21, 19, 57}, {13, 26, 23}, {57, 29, 21}, {17, 14, 24}, {24, 14, 27}, {32, 53, 42}, {47, 53, 32}, {24, 11, 17}, {27, 35, 24}, {42, 36, 32}, {32, 38, 47}, {25, 37, 20}, {39, 33, 30}, {40, 58, 45}, {50, 60, 12}, {20, 37, 59}, {59, 39, 30}, {62, 40, 45}, {50, 12, 62}, {59, 54, 10}, {10, 56, 59}, {10, 54, 62}, {62, 56, 10}, {59, 22, 20}, {30, 22, 59}, {45, 55, 62}, {62, 55, 50}, {20, 22, 25}, {33, 22, 30}, {37, 25, 28}, {33, 39, 48}, {40, 31, 58}, {60, 51, 12}, {45, 58, 55}, {55, 60, 50}, {43, 37, 34}, {61, 39, 46}, {34, 40, 49}, {52, 12, 61}, {54, 43, 34}, {61, 46, 56}, {34, 49, 54}, {56, 52, 61}, {37, 28, 34}, {61, 48, 39}, {31, 40, 34}, {61, 12, 51}, {59, 37, 43}, {46, 39, 59}, {49, 40, 62}, {62, 12, 52}, {59, 43, 54}, {56, 46, 59}, {54, 49, 62}, {62, 52, 56}}"#,
    classes_src: "\
      {\"Amphichiral\", \"ArchimedeanDual\", \"Canonical\", \
      \"Convex\", \"Isohedron\", \"Rigid\", \"Rupert\", \"Simple\", \
      \"UniformDual\"}",
  },
  PolyhedronInfo {
    name: "GreatRhombicosidodecahedron",
    vertex_count: 120,
    edge_count: 180,
    face_count: 62,
    volume: "95 + 50*Sqrt[5]",
    surface_area: "30*(1 + Sqrt[2*(4 + Sqrt[5] + Sqrt[15 + 6*Sqrt[5]])])",
    circumradius: "Sqrt[31 + 12*Sqrt[5]]/2",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "Sqrt[30 + 12*Sqrt[5]]/2",
    vertices_src: r#"{{-1, (-3 - Sqrt[5])/4, (-7 - 3*Sqrt[5])/4}, {-1, (-3 - Sqrt[5])/4, (7 + 3*Sqrt[5])/4}, {-1, (3 + Sqrt[5])/4, (-7 - 3*Sqrt[5])/4}, {-1, (3 + Sqrt[5])/4, (7 + 3*Sqrt[5])/4}, {-1/2, -1/2, -3/2 - Sqrt[5]}, {-1/2, -1/2, 3/2 + Sqrt[5]}, {-1/2, 1/2, -3/2 - Sqrt[5]}, {-1/2, 1/2, 3/2 + Sqrt[5]}, {-1/2, -3/2 - Sqrt[5], -1/2}, {-1/2, -3/2 - Sqrt[5], 1/2}, {-1/2, -1 - Sqrt[5]/2, -2 - Sqrt[5]/2}, {-1/2, -1 - Sqrt[5]/2, (4 + Sqrt[5])/2}, {-1/2, 3/2 + Sqrt[5], -1/2}, {-1/2, 3/2 + Sqrt[5], 1/2}, {-1/2, (2 + Sqrt[5])/2, -2 - Sqrt[5]/2}, {-1/2, (2 + Sqrt[5])/2, (4 + Sqrt[5])/2}, {1/2, -1/2, -3/2 - Sqrt[5]}, {1/2, -1/2, 3/2 + Sqrt[5]}, {1/2, 1/2, -3/2 - Sqrt[5]}, {1/2, 1/2, 3/2 + Sqrt[5]}, {1/2, -3/2 - Sqrt[5], -1/2}, {1/2, -3/2 - Sqrt[5], 1/2}, {1/2, -1 - Sqrt[5]/2, -2 - Sqrt[5]/2}, {1/2, -1 - Sqrt[5]/2, (4 + Sqrt[5])/2}, {1/2, 3/2 + Sqrt[5], -1/2}, {1/2, 3/2 + Sqrt[5], 1/2}, {1/2, (2 + Sqrt[5])/2, -2 - Sqrt[5]/2}, {1/2, (2 + Sqrt[5])/2, (4 + Sqrt[5])/2}, {1, (-3 - Sqrt[5])/4, (-7 - 3*Sqrt[5])/4}, {1, (-3 - Sqrt[5])/4, (7 + 3*Sqrt[5])/4}, {1, (3 + Sqrt[5])/4, (-7 - 3*Sqrt[5])/4}, {1, (3 + Sqrt[5])/4, (7 + 3*Sqrt[5])/4}, {(-7 - 3*Sqrt[5])/4, -1, (-3 - Sqrt[5])/4}, {(-7 - 3*Sqrt[5])/4, -1, (3 + Sqrt[5])/4}, {(-7 - 3*Sqrt[5])/4, 1, (-3 - Sqrt[5])/4}, {(-7 - 3*Sqrt[5])/4, 1, (3 + Sqrt[5])/4}, {(-5 - 3*Sqrt[5])/4, (-5 - Sqrt[5])/4, (-1 - Sqrt[5])/2}, {(-5 - 3*Sqrt[5])/4, (-5 - Sqrt[5])/4, (1 + Sqrt[5])/2}, {(-5 - 3*Sqrt[5])/4, (5 + Sqrt[5])/4, (-1 - Sqrt[5])/2}, {(-5 - 3*Sqrt[5])/4, (5 + Sqrt[5])/4, (1 + Sqrt[5])/2}, {(-5 - Sqrt[5])/4, (-1 - Sqrt[5])/2, (-5 - 3*Sqrt[5])/4}, {(-5 - Sqrt[5])/4, (-1 - Sqrt[5])/2, (5 + 3*Sqrt[5])/4}, {(-5 - Sqrt[5])/4, (1 + Sqrt[5])/2, (-5 - 3*Sqrt[5])/4}, {(-5 - Sqrt[5])/4, (1 + Sqrt[5])/2, (5 + 3*Sqrt[5])/4}, {(-3 - Sqrt[5])/4, (-7 - 3*Sqrt[5])/4, -1}, {(-3 - Sqrt[5])/4, (-7 - 3*Sqrt[5])/4, 1}, {(-3 - Sqrt[5])/4, (-3*(1 + Sqrt[5]))/4, (-3 - Sqrt[5])/2}, {(-3 - Sqrt[5])/4, (-3*(1 + Sqrt[5]))/4, (3 + Sqrt[5])/2}, {(-3 - Sqrt[5])/4, (3*(1 + Sqrt[5]))/4, (-3 - Sqrt[5])/2}, {(-3 - Sqrt[5])/4, (3*(1 + Sqrt[5]))/4, (3 + Sqrt[5])/2}, {(-3 - Sqrt[5])/4, (7 + 3*Sqrt[5])/4, -1}, {(-3 - Sqrt[5])/4, (7 + 3*Sqrt[5])/4, 1}, {(-3 - Sqrt[5])/2, (-3 - Sqrt[5])/4, (-3*(1 + Sqrt[5]))/4}, {(-3 - Sqrt[5])/2, (-3 - Sqrt[5])/4, (3*(1 + Sqrt[5]))/4}, {(-3 - Sqrt[5])/2, (3 + Sqrt[5])/4, (-3*(1 + Sqrt[5]))/4}, {(-3 - Sqrt[5])/2, (3 + Sqrt[5])/4, (3*(1 + Sqrt[5]))/4}, {-3/2 - Sqrt[5], -1/2, -1/2}, {-3/2 - Sqrt[5], -1/2, 1/2}, {-3/2 - Sqrt[5], 1/2, -1/2}, {-3/2 - Sqrt[5], 1/2, 1/2}, {(-1 - Sqrt[5])/2, (-5 - 3*Sqrt[5])/4, (-5 - Sqrt[5])/4}, {(-1 - Sqrt[5])/2, (-5 - 3*Sqrt[5])/4, (5 + Sqrt[5])/4}, {(-1 - Sqrt[5])/2, (5 + 3*Sqrt[5])/4, (-5 - Sqrt[5])/4}, {(-1 - Sqrt[5])/2, (5 + 3*Sqrt[5])/4, (5 + Sqrt[5])/4}, {-2 - Sqrt[5]/2, -1/2, -1 - Sqrt[5]/2}, {-2 - Sqrt[5]/2, -1/2, (2 + Sqrt[5])/2}, {-2 - Sqrt[5]/2, 1/2, -1 - Sqrt[5]/2}, {-2 - Sqrt[5]/2, 1/2, (2 + Sqrt[5])/2}, {-1 - Sqrt[5]/2, -2 - Sqrt[5]/2, -1/2}, {-1 - Sqrt[5]/2, -2 - Sqrt[5]/2, 1/2}, {-1 - Sqrt[5]/2, (4 + Sqrt[5])/2, -1/2}, {-1 - Sqrt[5]/2, (4 + Sqrt[5])/2, 1/2}, {(-3*(1 + Sqrt[5]))/4, (-3 - Sqrt[5])/2, (-3 - Sqrt[5])/4}, {(-3*(1 + Sqrt[5]))/4, (-3 - Sqrt[5])/2, (3 + Sqrt[5])/4}, {(-3*(1 + Sqrt[5]))/4, (3 + Sqrt[5])/2, (-3 - Sqrt[5])/4}, {(-3*(1 + Sqrt[5]))/4, (3 + Sqrt[5])/2, (3 + Sqrt[5])/4}, {(1 + Sqrt[5])/2, (-5 - 3*Sqrt[5])/4, (-5 - Sqrt[5])/4}, {(1 + Sqrt[5])/2, (-5 - 3*Sqrt[5])/4, (5 + Sqrt[5])/4}, {(1 + Sqrt[5])/2, (5 + 3*Sqrt[5])/4, (-5 - Sqrt[5])/4}, {(1 + Sqrt[5])/2, (5 + 3*Sqrt[5])/4, (5 + Sqrt[5])/4}, {(3*(1 + Sqrt[5]))/4, (-3 - Sqrt[5])/2, (-3 - Sqrt[5])/4}, {(3*(1 + Sqrt[5]))/4, (-3 - Sqrt[5])/2, (3 + Sqrt[5])/4}, {(3*(1 + Sqrt[5]))/4, (3 + Sqrt[5])/2, (-3 - Sqrt[5])/4}, {(3*(1 + Sqrt[5]))/4, (3 + Sqrt[5])/2, (3 + Sqrt[5])/4}, {3/2 + Sqrt[5], -1/2, -1/2}, {3/2 + Sqrt[5], -1/2, 1/2}, {3/2 + Sqrt[5], 1/2, -1/2}, {3/2 + Sqrt[5], 1/2, 1/2}, {(2 + Sqrt[5])/2, -2 - Sqrt[5]/2, -1/2}, {(2 + Sqrt[5])/2, -2 - Sqrt[5]/2, 1/2}, {(2 + Sqrt[5])/2, (4 + Sqrt[5])/2, -1/2}, {(2 + Sqrt[5])/2, (4 + Sqrt[5])/2, 1/2}, {(3 + Sqrt[5])/4, (-7 - 3*Sqrt[5])/4, -1}, {(3 + Sqrt[5])/4, (-7 - 3*Sqrt[5])/4, 1}, {(3 + Sqrt[5])/4, (-3*(1 + Sqrt[5]))/4, (-3 - Sqrt[5])/2}, {(3 + Sqrt[5])/4, (-3*(1 + Sqrt[5]))/4, (3 + Sqrt[5])/2}, {(3 + Sqrt[5])/4, (3*(1 + Sqrt[5]))/4, (-3 - Sqrt[5])/2}, {(3 + Sqrt[5])/4, (3*(1 + Sqrt[5]))/4, (3 + Sqrt[5])/2}, {(3 + Sqrt[5])/4, (7 + 3*Sqrt[5])/4, -1}, {(3 + Sqrt[5])/4, (7 + 3*Sqrt[5])/4, 1}, {(3 + Sqrt[5])/2, (-3 - Sqrt[5])/4, (-3*(1 + Sqrt[5]))/4}, {(3 + Sqrt[5])/2, (-3 - Sqrt[5])/4, (3*(1 + Sqrt[5]))/4}, {(3 + Sqrt[5])/2, (3 + Sqrt[5])/4, (-3*(1 + Sqrt[5]))/4}, {(3 + Sqrt[5])/2, (3 + Sqrt[5])/4, (3*(1 + Sqrt[5]))/4}, {(4 + Sqrt[5])/2, -1/2, -1 - Sqrt[5]/2}, {(4 + Sqrt[5])/2, -1/2, (2 + Sqrt[5])/2}, {(4 + Sqrt[5])/2, 1/2, -1 - Sqrt[5]/2}, {(4 + Sqrt[5])/2, 1/2, (2 + Sqrt[5])/2}, {(5 + Sqrt[5])/4, (-1 - Sqrt[5])/2, (-5 - 3*Sqrt[5])/4}, {(5 + Sqrt[5])/4, (-1 - Sqrt[5])/2, (5 + 3*Sqrt[5])/4}, {(5 + Sqrt[5])/4, (1 + Sqrt[5])/2, (-5 - 3*Sqrt[5])/4}, {(5 + Sqrt[5])/4, (1 + Sqrt[5])/2, (5 + 3*Sqrt[5])/4}, {(5 + 3*Sqrt[5])/4, (-5 - Sqrt[5])/4, (-1 - Sqrt[5])/2}, {(5 + 3*Sqrt[5])/4, (-5 - Sqrt[5])/4, (1 + Sqrt[5])/2}, {(5 + 3*Sqrt[5])/4, (5 + Sqrt[5])/4, (-1 - Sqrt[5])/2}, {(5 + 3*Sqrt[5])/4, (5 + Sqrt[5])/4, (1 + Sqrt[5])/2}, {(7 + 3*Sqrt[5])/4, -1, (-3 - Sqrt[5])/4}, {(7 + 3*Sqrt[5])/4, -1, (3 + Sqrt[5])/4}, {(7 + 3*Sqrt[5])/4, 1, (-3 - Sqrt[5])/4}, {(7 + 3*Sqrt[5])/4, 1, (3 + Sqrt[5])/4}}"#,
    faces_src: r#"{{2, 6, 8, 4, 44, 56, 68, 66, 54, 42}, {109, 29, 17, 19, 31, 111, 103, 107, 105, 101}, {24, 30, 18, 6, 2, 12}, {7, 3, 15, 27, 31, 19}, {58, 57, 33, 37, 73, 69, 70, 74, 38, 34}, {84, 116, 120, 88, 87, 119, 115, 83, 91, 92}, {90, 89, 81, 113, 117, 85, 86, 118, 114, 82}, {36, 40, 76, 72, 71, 75, 39, 35, 59, 60}, {5, 17, 29, 23, 11, 1}, {4, 8, 20, 32, 28, 16}, {67, 55, 43, 3, 7, 5, 1, 41, 53, 65}, {18, 30, 110, 102, 106, 108, 104, 112, 32, 20}, {79, 83, 115, 103, 111, 97}, {38, 74, 62, 48, 42, 54}, {4, 16, 50, 44}, {23, 29, 109, 95}, {96, 110, 30, 24}, {43, 49, 15, 3}, {53, 41, 47, 61, 73, 37}, {98, 112, 104, 116, 84, 80}, {69, 45, 9, 10, 46, 70}, {26, 100, 92, 91, 99, 25}, {82, 114, 102, 110, 96, 78}, {55, 39, 75, 63, 49, 43}, {1, 11, 47, 41}, {28, 32, 112, 98}, {61, 47, 11, 23, 95, 77, 93, 21, 9, 45}, {50, 16, 28, 98, 80, 100, 26, 14, 52, 64}, {97, 111, 31, 27}, {42, 48, 12, 2}, {44, 50, 64, 76, 40, 56}, {77, 95, 109, 101, 113, 81}, {63, 51, 13, 25, 99, 79, 97, 27, 15, 49}, {46, 10, 22, 94, 78, 96, 24, 12, 48, 62}, {52, 14, 13, 51, 71, 72}, {22, 21, 93, 89, 90, 94}, {115, 119, 107, 103}, {34, 38, 54, 66}, {71, 51, 63, 75}, {94, 90, 82, 78}, {114, 118, 106, 102}, {35, 39, 55, 67}, {70, 46, 62, 74}, {99, 91, 83, 79}, {65, 53, 37, 33}, {104, 108, 120, 116}, {77, 81, 89, 93}, {76, 64, 52, 72}, {59, 35, 67, 65, 33, 57}, {106, 118, 86, 88, 120, 108}, {68, 56, 40, 36}, {101, 105, 117, 113}, {80, 84, 92, 100}, {73, 61, 45, 69}, {34, 66, 68, 36, 60, 58}, {105, 107, 119, 87, 85, 117}, {7, 19, 17, 5}, {6, 18, 20, 8}, {14, 26, 25, 13}, {9, 21, 22, 10}, {58, 60, 59, 57}, {85, 87, 88, 86}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Archimedean\", \"Canonical\", \"Convex\", \
      \"Equilateral\", \"Rigid\", \"Rupert\", \"Simple\", \
      \"Uniform\", \"Zalgaller\", \"Zonohedron\"}",
  },
  PolyhedronInfo {
    name: "PentakisDodecahedron",
    vertex_count: 32,
    edge_count: 90,
    face_count: 60,
    volume: "(5*(41 + 25*Sqrt[5]))/36",
    surface_area: "(5*Sqrt[(421 + 63*Sqrt[5])/2])/3",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Root[361 - 3816*#1^2 + 1744*#1^4 & , 4, 0]",
    midradius: "(11 + 3*Sqrt[5])/12",
    vertices_src: r#"{{Root[361 - 765*#1^2 + 405*#1^4 & , 2, 0], 0, Sqrt[29 + 62/Sqrt[5]]/6}, {Sqrt[1 + 2/Sqrt[5]], 0, Sqrt[1 + 2/Sqrt[5]]/2}, {0, 0, Sqrt[5 + 2*Sqrt[5]]/2}, {Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0], (-1 - Sqrt[5])/4, Sqrt[1 + 2/Sqrt[5]]/2}, {Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0], (1 + Sqrt[5])/4, Sqrt[1 + 2/Sqrt[5]]/2}, {0, 0, -1/2*Sqrt[5 + 2*Sqrt[5]]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (-3 - Sqrt[5])/4, Sqrt[1 + 2/Sqrt[5]]/2}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (3 + Sqrt[5])/4, Sqrt[1 + 2/Sqrt[5]]/2}, {-1/6*Sqrt[13 - 22/Sqrt[5]], (-1 - 2*Sqrt[5])/6, Sqrt[29 + 62/Sqrt[5]]/6}, {-1/6*Sqrt[13 - 22/Sqrt[5]], (1 + 2*Sqrt[5])/6, Sqrt[29 + 62/Sqrt[5]]/6}, {Sqrt[25/72 + 41/(72*Sqrt[5])], (9 - Sqrt[5])/12, Sqrt[29 + 62/Sqrt[5]]/6}, {Sqrt[25/72 + 41/(72*Sqrt[5])], (-9 + Sqrt[5])/12, Sqrt[29 + 62/Sqrt[5]]/6}, {Sqrt[(85 - Sqrt[5])/10]/3, 0, -1/6*Sqrt[29 + 62/Sqrt[5]]}, {Sqrt[13 - 22/Sqrt[5]]/6, (-1 - 2*Sqrt[5])/6, -1/6*Sqrt[29 + 62/Sqrt[5]]}, {Sqrt[13 - 22/Sqrt[5]]/6, (1 + 2*Sqrt[5])/6, -1/6*Sqrt[29 + 62/Sqrt[5]]}, {-1/6*Sqrt[25/2 + 41/(2*Sqrt[5])], (9 - Sqrt[5])/12, -1/6*Sqrt[29 + 62/Sqrt[5]]}, {-1/6*Sqrt[25/2 + 41/(2*Sqrt[5])], (-9 + Sqrt[5])/12, -1/6*Sqrt[29 + 62/Sqrt[5]]}, {Sqrt[29 + 62/Sqrt[5]]/6, (-1 - 2*Sqrt[5])/6, Sqrt[13 - 22/Sqrt[5]]/6}, {-1/6*Sqrt[(85 - Sqrt[5])/10], (-11 - 3*Sqrt[5])/12, Sqrt[13 - 22/Sqrt[5]]/6}, {Sqrt[29 + 62/Sqrt[5]]/6, (1 + 2*Sqrt[5])/6, Sqrt[13 - 22/Sqrt[5]]/6}, {-1/6*Sqrt[(85 - Sqrt[5])/10], (11 + 3*Sqrt[5])/12, Sqrt[13 - 22/Sqrt[5]]/6}, {-1/3*Sqrt[25/2 + 41/(2*Sqrt[5])], 0, Sqrt[13 - 22/Sqrt[5]]/6}, {Sqrt[25/18 + 41/(18*Sqrt[5])], 0, -1/6*Sqrt[13 - 22/Sqrt[5]]}, {Sqrt[(85 - Sqrt[5])/10]/6, (-11 - 3*Sqrt[5])/12, -1/6*Sqrt[13 - 22/Sqrt[5]]}, {Sqrt[(85 - Sqrt[5])/10]/6, (11 + 3*Sqrt[5])/12, -1/6*Sqrt[13 - 22/Sqrt[5]]}, {-1/6*Sqrt[29 + 62/Sqrt[5]], (-1 - 2*Sqrt[5])/6, -1/6*Sqrt[13 - 22/Sqrt[5]]}, {-1/6*Sqrt[29 + 62/Sqrt[5]], (1 + 2*Sqrt[5])/6, -1/6*Sqrt[13 - 22/Sqrt[5]]}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (-1 - Sqrt[5])/4, -1/2*Sqrt[1 + 2/Sqrt[5]]}, {-Sqrt[1 + 2/Sqrt[5]], 0, -1/2*Sqrt[1 + 2/Sqrt[5]]}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (1 + Sqrt[5])/4, -1/2*Sqrt[1 + 2/Sqrt[5]]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (-3 - Sqrt[5])/4, -1/2*Sqrt[1 + 2/Sqrt[5]]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (3 + Sqrt[5])/4, -1/2*Sqrt[1 + 2/Sqrt[5]]}}"#,
    faces_src: r#"{{7, 9, 19}, {21, 10, 8}, {31, 14, 24}, {25, 15, 32}, {6, 14, 17}, {24, 19, 31}, {6, 16, 15}, {21, 25, 32}, {9, 12, 3}, {7, 19, 24}, {3, 11, 10}, {8, 25, 21}, {13, 14, 6}, {6, 15, 13}, {7, 24, 18}, {8, 20, 25}, {4, 1, 22}, {22, 1, 5}, {9, 1, 4}, {1, 10, 5}, {26, 17, 31}, {32, 16, 27}, {3, 1, 9}, {3, 10, 1}, {28, 14, 13}, {13, 15, 30}, {18, 12, 7}, {8, 11, 20}, {16, 17, 29}, {11, 12, 2}, {19, 26, 31}, {27, 21, 32}, {29, 17, 26}, {27, 16, 29}, {28, 13, 23}, {23, 13, 30}, {23, 18, 28}, {30, 20, 23}, {2, 18, 23}, {23, 20, 2}, {19, 9, 4}, {5, 10, 21}, {24, 14, 28}, {30, 15, 25}, {26, 22, 29}, {22, 27, 29}, {4, 26, 19}, {5, 21, 27}, {18, 24, 28}, {25, 20, 30}, {2, 12, 18}, {20, 11, 2}, {3, 12, 11}, {4, 22, 26}, {5, 27, 22}, {6, 17, 16}, {17, 14, 31}, {15, 16, 32}, {7, 12, 9}, {10, 11, 8}}"#,
    classes_src: "\
      {\"Amphichiral\", \"ArchimedeanDual\", \"Canonical\", \
      \"Convex\", \"Isohedron\", \"Rigid\", \"Rupert\", \"Simple\", \
      \"UniformDual\"}",
  },
  PolyhedronInfo {
    name: "TruncatedDodecahedron",
    vertex_count: 60,
    edge_count: 90,
    face_count: 32,
    volume: "(5*(99 + 47*Sqrt[5]))/12",
    surface_area: "5*Sqrt[3*(61 + 24*Sqrt[5] + 4*Sqrt[15 + 6*Sqrt[5]])]",
    circumradius: "Sqrt[74 + 30*Sqrt[5]]/4",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "(5 + 3*Sqrt[5])/4",
    vertices_src: r#"{{0, (-1 - Sqrt[5])/2, Sqrt[25/8 + (11*Sqrt[5])/8]}, {0, (-1 - Sqrt[5])/2, Root[5 - 100*#1^2 + 16*#1^4 & , 1, 0]}, {0, (1 + Sqrt[5])/2, Sqrt[25/8 + (11*Sqrt[5])/8]}, {0, (1 + Sqrt[5])/2, Root[5 - 100*#1^2 + 16*#1^4 & , 1, 0]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (-5 - 3*Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (5 + 3*Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[1/4 + 1/(2*Sqrt[5])], -1 - Sqrt[5]/2, Sqrt[17/8 + 31/(8*Sqrt[5])]}, {Sqrt[1/4 + 1/(2*Sqrt[5])], (2 + Sqrt[5])/2, Sqrt[17/8 + 31/(8*Sqrt[5])]}, {-2*Sqrt[1 + 2/Sqrt[5]], 0, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {(-3*Sqrt[1 + 2/Sqrt[5]])/2, -1 - Sqrt[5]/2, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {(-3*Sqrt[1 + 2/Sqrt[5]])/2, (2 + Sqrt[5])/2, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {-Sqrt[1 + 2/Sqrt[5]], (-3 - Sqrt[5])/2, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {-Sqrt[1 + 2/Sqrt[5]], (3 + Sqrt[5])/2, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {-1/2*Sqrt[1 + 2/Sqrt[5]], -1 - Sqrt[5]/2, -Sqrt[17/8 + 31/(8*Sqrt[5])]}, {-1/2*Sqrt[1 + 2/Sqrt[5]], (2 + Sqrt[5])/2, -Sqrt[17/8 + 31/(8*Sqrt[5])]}, {Sqrt[1 + 2/Sqrt[5]], (-3 - Sqrt[5])/2, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[1 + 2/Sqrt[5]], (3 + Sqrt[5])/2, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {2*Sqrt[1 + 2/Sqrt[5]], 0, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Sqrt[13/8 + 29/(8*Sqrt[5])], (-3 - Sqrt[5])/4, -Sqrt[17/8 + 31/(8*Sqrt[5])]}, {Sqrt[13/8 + 29/(8*Sqrt[5])], (3 + Sqrt[5])/4, -Sqrt[17/8 + 31/(8*Sqrt[5])]}, {Sqrt[9/4 + 9/(2*Sqrt[5])], -1 - Sqrt[5]/2, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Sqrt[9/4 + 9/(2*Sqrt[5])], (2 + Sqrt[5])/2, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Sqrt[5/2 + 11/(2*Sqrt[5])], 0, Sqrt[17/8 + 31/(8*Sqrt[5])]}, {Sqrt[5/2 + 11/(2*Sqrt[5])], (-1 - Sqrt[5])/2, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[5/2 + 11/(2*Sqrt[5])], (1 + Sqrt[5])/2, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {-Sqrt[29/8 + 61/(8*Sqrt[5])], (-3 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {-Sqrt[29/8 + 61/(8*Sqrt[5])], (3 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[29/8 + 61/(8*Sqrt[5])], (-3 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Sqrt[29/8 + 61/(8*Sqrt[5])], (3 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Sqrt[17/4 + 19/(2*Sqrt[5])], -1/2, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[17/4 + 19/(2*Sqrt[5])], 1/2, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {-1/2*Sqrt[17 + 38/Sqrt[5]], -1/2, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {-1/2*Sqrt[17 + 38/Sqrt[5]], 1/2, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Sqrt[5/8 + Sqrt[5]/8], (-3 - Sqrt[5])/4, Sqrt[25/8 + (11*Sqrt[5])/8]}, {Sqrt[5/8 + Sqrt[5]/8], (-3 - Sqrt[5])/4, Root[5 - 100*#1^2 + 16*#1^4 & , 1, 0]}, {Sqrt[5/8 + Sqrt[5]/8], (3 + Sqrt[5])/4, Sqrt[25/8 + (11*Sqrt[5])/8]}, {Sqrt[5/8 + Sqrt[5]/8], (3 + Sqrt[5])/4, Root[5 - 100*#1^2 + 16*#1^4 & , 1, 0]}, {Sqrt[(5 + Sqrt[5])/10], (-3 - Sqrt[5])/2, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Sqrt[(5 + Sqrt[5])/10], (3 + Sqrt[5])/2, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {-1/2*Sqrt[(5 + Sqrt[5])/2], (-3 - Sqrt[5])/4, Sqrt[25/8 + (11*Sqrt[5])/8]}, {-1/2*Sqrt[(5 + Sqrt[5])/2], (-3 - Sqrt[5])/4, Root[5 - 100*#1^2 + 16*#1^4 & , 1, 0]}, {-1/2*Sqrt[(5 + Sqrt[5])/2], (3 + Sqrt[5])/4, Sqrt[25/8 + (11*Sqrt[5])/8]}, {-1/2*Sqrt[(5 + Sqrt[5])/2], (3 + Sqrt[5])/4, Root[5 - 100*#1^2 + 16*#1^4 & , 1, 0]}, {-1/2*Sqrt[5 + 2*Sqrt[5]], -1/2, Sqrt[25/8 + (11*Sqrt[5])/8]}, {-1/2*Sqrt[5 + 2*Sqrt[5]], -1/2, Root[5 - 100*#1^2 + 16*#1^4 & , 1, 0]}, {-1/2*Sqrt[5 + 2*Sqrt[5]], 1/2, Sqrt[25/8 + (11*Sqrt[5])/8]}, {-1/2*Sqrt[5 + 2*Sqrt[5]], 1/2, Root[5 - 100*#1^2 + 16*#1^4 & , 1, 0]}, {Sqrt[5 + 2*Sqrt[5]]/2, -1/2, Sqrt[25/8 + (11*Sqrt[5])/8]}, {Sqrt[5 + 2*Sqrt[5]]/2, -1/2, Root[5 - 100*#1^2 + 16*#1^4 & , 1, 0]}, {Sqrt[5 + 2*Sqrt[5]]/2, 1/2, Sqrt[25/8 + (11*Sqrt[5])/8]}, {Sqrt[5 + 2*Sqrt[5]]/2, 1/2, Root[5 - 100*#1^2 + 16*#1^4 & , 1, 0]}, {Root[1 - 25*#1^2 + 5*#1^4 & , 1, 0], 0, -Sqrt[17/8 + 31/(8*Sqrt[5])]}, {Root[1 - 25*#1^2 + 5*#1^4 & , 1, 0], (-1 - Sqrt[5])/2, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Root[1 - 25*#1^2 + 5*#1^4 & , 1, 0], (1 + Sqrt[5])/2, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], (-3 - Sqrt[5])/2, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], (3 + Sqrt[5])/2, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 260*#1^2 + 80*#1^4 & , 1, 0], (-3 - Sqrt[5])/4, Sqrt[17/8 + 31/(8*Sqrt[5])]}, {Root[1 - 260*#1^2 + 80*#1^4 & , 1, 0], (3 + Sqrt[5])/4, Sqrt[17/8 + 31/(8*Sqrt[5])]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (-5 - 3*Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (5 + 3*Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}}"#,
    faces_src: r#"{{3, 42, 46, 44, 40, 1, 34, 48, 50, 36}, {47, 43, 4, 37, 51, 49, 35, 2, 41, 45}, {2, 35, 19, 24, 21, 16, 5, 59, 55, 14}, {49, 51, 20, 25, 29, 31, 30, 28, 24, 19}, {37, 4, 15, 56, 60, 6, 17, 22, 25, 20}, {43, 47, 52, 9, 33, 27, 11, 13, 56, 15}, {45, 41, 14, 55, 12, 10, 26, 32, 9, 52}, {6, 60, 13, 11, 54, 58, 42, 3, 8, 39}, {27, 33, 32, 26, 53, 57, 44, 46, 58, 54}, {10, 12, 59, 5, 38, 7, 1, 40, 57, 53}, {16, 21, 28, 30, 18, 23, 48, 34, 7, 38}, {31, 29, 22, 17, 39, 8, 36, 50, 23, 18}, {9, 32, 33}, {18, 30, 31}, {47, 45, 52}, {50, 48, 23}, {10, 53, 26}, {27, 54, 11}, {21, 24, 28}, {29, 25, 22}, {40, 44, 57}, {58, 46, 42}, {35, 49, 19}, {20, 51, 37}, {12, 55, 59}, {60, 56, 13}, {41, 2, 14}, {15, 4, 43}, {34, 1, 7}, {8, 3, 36}, {38, 5, 16}, {17, 6, 39}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Archimedean\", \"Canonical\", \"Convex\", \
      \"Equilateral\", \"Rigid\", \"Rupert\", \"Simple\", \
      \"Uniform\", \"Zalgaller\"}",
  },
  PolyhedronInfo {
    name: "TruncatedIcosahedron",
    vertex_count: 60,
    edge_count: 90,
    face_count: 32,
    volume: "(125 + 43*Sqrt[5])/4",
    surface_area: "3*Sqrt[5*(65 + 2*Sqrt[5] + 4*Sqrt[75 + 30*Sqrt[5]])]",
    circumradius: "Sqrt[58 + 18*Sqrt[5]]/4",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "(3*GoldenRatio)/2",
    vertices_src: r#"{{-1/2*Sqrt[1 - 2/Sqrt[5]], -1 - Sqrt[5]/2, Sqrt[9/8 + 9/(8*Sqrt[5])]}, {-1/2*Sqrt[1 - 2/Sqrt[5]], (2 + Sqrt[5])/2, Sqrt[9/8 + 9/(8*Sqrt[5])]}, {Sqrt[1 - 2/Sqrt[5]]/2, -1 - Sqrt[5]/2, (-3*Sqrt[(5 + Sqrt[5])/10])/2}, {Sqrt[1 - 2/Sqrt[5]]/2, (2 + Sqrt[5])/2, (-3*Sqrt[(5 + Sqrt[5])/10])/2}, {-1/4*Sqrt[2 - 2/Sqrt[5]], (1 - Sqrt[5])^(-1), -Sqrt[25/8 + 41/(8*Sqrt[5])]}, {-1/4*Sqrt[2 - 2/Sqrt[5]], (-3*(1 + Sqrt[5]))/4, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {-1/4*Sqrt[2 - 2/Sqrt[5]], (1 + Sqrt[5])/4, -Sqrt[25/8 + 41/(8*Sqrt[5])]}, {-1/4*Sqrt[2 - 2/Sqrt[5]], (3*(1 + Sqrt[5]))/4, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[2 - 2/Sqrt[5]]/4, (1 - Sqrt[5])^(-1), Sqrt[25/8 + 41/(8*Sqrt[5])]}, {Sqrt[2 - 2/Sqrt[5]]/4, (-3*(1 + Sqrt[5]))/4, Sqrt[1/8 + 1/(8*Sqrt[5])]}, {Sqrt[2 - 2/Sqrt[5]]/4, (1 + Sqrt[5])/4, Sqrt[25/8 + 41/(8*Sqrt[5])]}, {Sqrt[2 - 2/Sqrt[5]]/4, (3*(1 + Sqrt[5]))/4, Sqrt[1/8 + 1/(8*Sqrt[5])]}, {Sqrt[1/4 + 1/(2*Sqrt[5])], -1/2, -Sqrt[25/8 + 41/(8*Sqrt[5])]}, {Sqrt[1/4 + 1/(2*Sqrt[5])], 1/2, -Sqrt[25/8 + 41/(8*Sqrt[5])]}, {Sqrt[5/4 + 1/(2*Sqrt[5])], -1 - Sqrt[5]/2, Sqrt[1/8 + 1/(8*Sqrt[5])]}, {Sqrt[5/4 + 1/(2*Sqrt[5])], (2 + Sqrt[5])/2, Sqrt[1/8 + 1/(8*Sqrt[5])]}, {(-3*Sqrt[1 + 2/Sqrt[5]])/2, -1/2, Sqrt[9/8 + 9/(8*Sqrt[5])]}, {(-3*Sqrt[1 + 2/Sqrt[5]])/2, 1/2, Sqrt[9/8 + 9/(8*Sqrt[5])]}, {-Sqrt[1 + 2/Sqrt[5]], -1, Sqrt[26 + 58/Sqrt[5]]/4}, {-Sqrt[1 + 2/Sqrt[5]], 1, Sqrt[26 + 58/Sqrt[5]]/4}, {-Sqrt[1 + 2/Sqrt[5]], -2/(-1 + Sqrt[5]), (-3*Sqrt[(5 + Sqrt[5])/10])/2}, {-Sqrt[1 + 2/Sqrt[5]], (1 + Sqrt[5])/2, (-3*Sqrt[(5 + Sqrt[5])/10])/2}, {-1/2*Sqrt[1 + 2/Sqrt[5]], -1/2, Sqrt[25/8 + 41/(8*Sqrt[5])]}, {-1/2*Sqrt[1 + 2/Sqrt[5]], 1/2, Sqrt[25/8 + 41/(8*Sqrt[5])]}, {Sqrt[1 + 2/Sqrt[5]], -1, Root[1 - 260*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[1 + 2/Sqrt[5]], 1, Root[1 - 260*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[1 + 2/Sqrt[5]], -2/(-1 + Sqrt[5]), Sqrt[9/8 + 9/(8*Sqrt[5])]}, {Sqrt[1 + 2/Sqrt[5]], (1 + Sqrt[5])/2, Sqrt[9/8 + 9/(8*Sqrt[5])]}, {-Sqrt[2 + 2/Sqrt[5]], 0, Root[1 - 260*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[2 + 2/Sqrt[5]], 0, Sqrt[26 + 58/Sqrt[5]]/4}, {-1/2*Sqrt[5 + 2/Sqrt[5]], -1 - Sqrt[5]/2, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {-1/2*Sqrt[5 + 2/Sqrt[5]], (2 + Sqrt[5])/2, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {-Sqrt[17/8 + 31/(8*Sqrt[5])], (1 - Sqrt[5])^(-1), (-3*Sqrt[(5 + Sqrt[5])/10])/2}, {-Sqrt[17/8 + 31/(8*Sqrt[5])], (1 + Sqrt[5])/4, (-3*Sqrt[(5 + Sqrt[5])/10])/2}, {Sqrt[9/4 + 9/(2*Sqrt[5])], -1/2, (-3*Sqrt[(5 + Sqrt[5])/10])/2}, {Sqrt[9/4 + 9/(2*Sqrt[5])], 1/2, (-3*Sqrt[(5 + Sqrt[5])/10])/2}, {Sqrt[5/2 + 11/(2*Sqrt[5])], -1, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[5/2 + 11/(2*Sqrt[5])], 1, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[13/4 + 11/(2*Sqrt[5])], -1/2, Sqrt[1/8 + 1/(8*Sqrt[5])]}, {Sqrt[13/4 + 11/(2*Sqrt[5])], 1/2, Sqrt[1/8 + 1/(8*Sqrt[5])]}, {-1/4*Sqrt[10 + 22/Sqrt[5]], (-5 - Sqrt[5])/4, Sqrt[9/8 + 9/(8*Sqrt[5])]}, {-1/4*Sqrt[10 + 22/Sqrt[5]], (5 + Sqrt[5])/4, Sqrt[9/8 + 9/(8*Sqrt[5])]}, {Sqrt[10 + 22/Sqrt[5]]/4, (-5 - Sqrt[5])/4, (-3*Sqrt[(5 + Sqrt[5])/10])/2}, {Sqrt[10 + 22/Sqrt[5]]/4, (5 + Sqrt[5])/4, (-3*Sqrt[(5 + Sqrt[5])/10])/2}, {-1/2*Sqrt[13 + 22/Sqrt[5]], -1/2, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {-1/2*Sqrt[13 + 22/Sqrt[5]], 1/2, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {-1/4*Sqrt[26 + 38/Sqrt[5]], (-5 - Sqrt[5])/4, Sqrt[1/8 + 1/(8*Sqrt[5])]}, {-1/4*Sqrt[26 + 38/Sqrt[5]], (5 + Sqrt[5])/4, Sqrt[1/8 + 1/(8*Sqrt[5])]}, {Sqrt[26 + 38/Sqrt[5]]/4, (-5 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[26 + 38/Sqrt[5]]/4, (5 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[34 + 62/Sqrt[5]]/4, (1 - Sqrt[5])^(-1), Sqrt[9/8 + 9/(8*Sqrt[5])]}, {Sqrt[34 + 62/Sqrt[5]]/4, (1 + Sqrt[5])/4, Sqrt[9/8 + 9/(8*Sqrt[5])]}, {Sqrt[(5 + Sqrt[5])/10], 0, Sqrt[25/8 + 41/(8*Sqrt[5])]}, {Root[1 - 25*#1^2 + 5*#1^4 & , 1, 0], -1, Sqrt[1/8 + 1/(8*Sqrt[5])]}, {Root[1 - 25*#1^2 + 5*#1^4 & , 1, 0], 1, Sqrt[1/8 + 1/(8*Sqrt[5])]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 0, -Sqrt[25/8 + 41/(8*Sqrt[5])]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], -2/(-1 + Sqrt[5]), Root[1 - 260*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], (1 + Sqrt[5])/2, Root[1 - 260*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 3, 0], -2/(-1 + Sqrt[5]), Sqrt[26 + 58/Sqrt[5]]/4}, {Root[1 - 5*#1^2 + 5*#1^4 & , 3, 0], (1 + Sqrt[5])/2, Sqrt[26 + 58/Sqrt[5]]/4}}"#,
    faces_src: r#"{{53, 11, 24, 23, 9}, {51, 39, 40, 52, 30}, {60, 28, 16, 12, 2}, {20, 42, 48, 55, 18}, {19, 17, 54, 47, 41}, {1, 10, 15, 27, 59}, {36, 26, 44, 50, 38}, {4, 58, 22, 32, 8}, {34, 29, 33, 45, 46}, {21, 57, 3, 6, 31}, {37, 49, 43, 25, 35}, {13, 5, 56, 7, 14}, {9, 59, 27, 51, 30, 53}, {53, 30, 52, 28, 60, 11}, {11, 60, 2, 42, 20, 24}, {24, 20, 18, 17, 19, 23}, {23, 19, 41, 1, 59, 9}, {13, 25, 43, 3, 57, 5}, {5, 57, 21, 33, 29, 56}, {56, 29, 34, 22, 58, 7}, {7, 58, 4, 44, 26, 14}, {14, 26, 36, 35, 25, 13}, {40, 38, 50, 16, 28, 52}, {16, 50, 44, 4, 8, 12}, {12, 8, 32, 48, 42, 2}, {48, 32, 22, 34, 46, 55}, {55, 46, 45, 54, 17, 18}, {54, 45, 33, 21, 31, 47}, {47, 31, 6, 10, 1, 41}, {10, 6, 3, 43, 49, 15}, {15, 49, 37, 39, 51, 27}, {39, 37, 35, 36, 38, 40}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Archimedean\", \"Canonical\", \"Convex\", \
      \"Equilateral\", \"Goldberg\", \"Rigid\", \"Rupert\", \
      \"Simple\", \"Uniform\", \"Zalgaller\"}",
  },
  PolyhedronInfo {
    name: "SmallRhombicosidodecahedron",
    vertex_count: 60,
    edge_count: 120,
    face_count: 62,
    volume: "20 + (29*Sqrt[5])/3",
    surface_area: "5*(6 + Sqrt[3]) + 3*5^(3/4)*Sqrt[2 + Sqrt[5]]",
    circumradius: "Sqrt[11 + 4*Sqrt[5]]/2",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "Sqrt[10 + 4*Sqrt[5]]/2",
    vertices_src: r#"{{-1/2, -1/2, -1 - Sqrt[5]/2}, {-1/2, -1/2, (2 + Sqrt[5])/2}, {-1/2, 1/2, -1 - Sqrt[5]/2}, {-1/2, 1/2, (2 + Sqrt[5])/2}, {-1/2, -1 - Sqrt[5]/2, -1/2}, {-1/2, -1 - Sqrt[5]/2, 1/2}, {-1/2, (2 + Sqrt[5])/2, -1/2}, {-1/2, (2 + Sqrt[5])/2, 1/2}, {0, (-3 + Sqrt[5])^(-1), (-5 - Sqrt[5])/4}, {0, (-3 + Sqrt[5])^(-1), (5 + Sqrt[5])/4}, {0, (3 + Sqrt[5])/4, (-5 - Sqrt[5])/4}, {0, (3 + Sqrt[5])/4, (5 + Sqrt[5])/4}, {1/2, -1/2, -1 - Sqrt[5]/2}, {1/2, -1/2, (2 + Sqrt[5])/2}, {1/2, 1/2, -1 - Sqrt[5]/2}, {1/2, 1/2, (2 + Sqrt[5])/2}, {1/2, -1 - Sqrt[5]/2, -1/2}, {1/2, -1 - Sqrt[5]/2, 1/2}, {1/2, (2 + Sqrt[5])/2, -1/2}, {1/2, (2 + Sqrt[5])/2, 1/2}, {(-5 - Sqrt[5])/4, 0, (-3 + Sqrt[5])^(-1)}, {(-5 - Sqrt[5])/4, 0, (3 + Sqrt[5])/4}, {(-1 - Sqrt[5])/4, (-1 - Sqrt[5])/2, (-3 + Sqrt[5])^(-1)}, {(-1 - Sqrt[5])/4, (-1 - Sqrt[5])/2, (3 + Sqrt[5])/4}, {(-1 - Sqrt[5])/4, (1 + Sqrt[5])/2, (-3 + Sqrt[5])^(-1)}, {(-1 - Sqrt[5])/4, (1 + Sqrt[5])/2, (3 + Sqrt[5])/4}, {(-1 - Sqrt[5])/2, (-3 + Sqrt[5])^(-1), (-1 - Sqrt[5])/4}, {(-1 - Sqrt[5])/2, (-3 + Sqrt[5])^(-1), (1 + Sqrt[5])/4}, {(-1 - Sqrt[5])/2, (3 + Sqrt[5])/4, (-1 - Sqrt[5])/4}, {(-1 - Sqrt[5])/2, (3 + Sqrt[5])/4, (1 + Sqrt[5])/4}, {-1 - Sqrt[5]/2, -1/2, -1/2}, {-1 - Sqrt[5]/2, -1/2, 1/2}, {-1 - Sqrt[5]/2, 1/2, -1/2}, {-1 - Sqrt[5]/2, 1/2, 1/2}, {(-3 + Sqrt[5])^(-1), (-5 - Sqrt[5])/4, 0}, {(-3 + Sqrt[5])^(-1), (-1 - Sqrt[5])/4, (-1 - Sqrt[5])/2}, {(-3 + Sqrt[5])^(-1), (-1 - Sqrt[5])/4, (1 + Sqrt[5])/2}, {(-3 + Sqrt[5])^(-1), (1 + Sqrt[5])/4, (-1 - Sqrt[5])/2}, {(-3 + Sqrt[5])^(-1), (1 + Sqrt[5])/4, (1 + Sqrt[5])/2}, {(-3 + Sqrt[5])^(-1), (5 + Sqrt[5])/4, 0}, {(1 + Sqrt[5])/4, (-1 - Sqrt[5])/2, (-3 + Sqrt[5])^(-1)}, {(1 + Sqrt[5])/4, (-1 - Sqrt[5])/2, (3 + Sqrt[5])/4}, {(1 + Sqrt[5])/4, (1 + Sqrt[5])/2, (-3 + Sqrt[5])^(-1)}, {(1 + Sqrt[5])/4, (1 + Sqrt[5])/2, (3 + Sqrt[5])/4}, {(1 + Sqrt[5])/2, (-3 + Sqrt[5])^(-1), (-1 - Sqrt[5])/4}, {(1 + Sqrt[5])/2, (-3 + Sqrt[5])^(-1), (1 + Sqrt[5])/4}, {(1 + Sqrt[5])/2, (3 + Sqrt[5])/4, (-1 - Sqrt[5])/4}, {(1 + Sqrt[5])/2, (3 + Sqrt[5])/4, (1 + Sqrt[5])/4}, {(2 + Sqrt[5])/2, -1/2, -1/2}, {(2 + Sqrt[5])/2, -1/2, 1/2}, {(2 + Sqrt[5])/2, 1/2, -1/2}, {(2 + Sqrt[5])/2, 1/2, 1/2}, {(3 + Sqrt[5])/4, (-5 - Sqrt[5])/4, 0}, {(3 + Sqrt[5])/4, (-1 - Sqrt[5])/4, (-1 - Sqrt[5])/2}, {(3 + Sqrt[5])/4, (-1 - Sqrt[5])/4, (1 + Sqrt[5])/2}, {(3 + Sqrt[5])/4, (1 + Sqrt[5])/4, (-1 - Sqrt[5])/2}, {(3 + Sqrt[5])/4, (1 + Sqrt[5])/4, (1 + Sqrt[5])/2}, {(3 + Sqrt[5])/4, (5 + Sqrt[5])/4, 0}, {(5 + Sqrt[5])/4, 0, (-3 + Sqrt[5])^(-1)}, {(5 + Sqrt[5])/4, 0, (3 + Sqrt[5])/4}}"#,
    faces_src: r#"{{36, 23, 27}, {37, 28, 24}, {40, 8, 7}, {35, 5, 6}, {38, 29, 25}, {39, 26, 30}, {10, 14, 2}, {9, 1, 13}, {12, 4, 16}, {11, 15, 3}, {54, 45, 41}, {55, 42, 46}, {58, 19, 20}, {53, 18, 17}, {56, 43, 47}, {57, 48, 44}, {34, 32, 22}, {33, 21, 31}, {59, 51, 49}, {60, 50, 52}, {27, 31, 21, 36}, {23, 36, 1, 9}, {10, 2, 37, 24}, {37, 22, 32, 28}, {8, 40, 30, 26}, {25, 29, 40, 7}, {35, 27, 23, 5}, {6, 24, 28, 35}, {3, 38, 25, 11}, {21, 33, 29, 38}, {39, 30, 34, 22}, {12, 26, 39, 4}, {55, 14, 10, 42}, {41, 9, 13, 54}, {57, 44, 12, 16}, {15, 11, 43, 56}, {45, 54, 59, 49}, {50, 60, 55, 46}, {48, 58, 20, 44}, {43, 19, 58, 47}, {53, 17, 41, 45}, {46, 42, 18, 53}, {59, 56, 47, 51}, {52, 48, 57, 60}, {31, 32, 34, 33}, {17, 18, 6, 5}, {1, 3, 15, 13}, {14, 16, 4, 2}, {7, 8, 20, 19}, {51, 52, 50, 49}, {3, 1, 36, 21, 38}, {22, 37, 2, 4, 39}, {29, 33, 34, 30, 40}, {27, 35, 28, 32, 31}, {42, 10, 24, 6, 18}, {41, 17, 5, 23, 9}, {20, 8, 26, 12, 44}, {11, 25, 7, 19, 43}, {56, 59, 54, 13, 15}, {57, 16, 14, 55, 60}, {58, 48, 52, 51, 47}, {49, 50, 46, 53, 45}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Archimedean\", \"Canonical\", \"Convex\", \
      \"Equilateral\", \"Rigid\", \"Simple\", \"Uniform\"}",
  },
  PolyhedronInfo {
    name: "RhombicTriacontahedron",
    vertex_count: 32,
    edge_count: 60,
    face_count: 30,
    volume: "4*Sqrt[5 + 2*Sqrt[5]]",
    surface_area: "12*Sqrt[5]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Sqrt[1 + 2/Sqrt[5]]",
    midradius: "1 + 1/Sqrt[5]",
    vertices_src: r#"{{0, 0, (-1 - Sqrt[5])/2}, {0, 0, (1 + Sqrt[5])/2}, {(5 - Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], (5 + 3*Sqrt[5])/10}, {(5 - Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], (5 + 3*Sqrt[5])/10}, {2/Sqrt[5], 0, (5 + 3*Sqrt[5])/10}, {(5 + 3*Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], (5 + Sqrt[5])/10}, {(5 + 3*Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], (-5 + Sqrt[5])/10}, {(5 + 3*Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], (5 + Sqrt[5])/10}, {(5 + 3*Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], (-5 + Sqrt[5])/10}, {-2/Sqrt[5], 0, (-5 - 3*Sqrt[5])/10}, {-(1/Sqrt[5]), -Sqrt[1 + 2/Sqrt[5]], (5 + Sqrt[5])/10}, {-(1/Sqrt[5]), -Sqrt[1 + 2/Sqrt[5]], (-5 + Sqrt[5])/10}, {-(1/Sqrt[5]), Sqrt[1 + 2/Sqrt[5]], (5 + Sqrt[5])/10}, {-(1/Sqrt[5]), Sqrt[1 + 2/Sqrt[5]], (-5 + Sqrt[5])/10}, {1/Sqrt[5], -Sqrt[1 + 2/Sqrt[5]], (5 - Sqrt[5])/10}, {1/Sqrt[5], -Sqrt[1 + 2/Sqrt[5]], (-5 - Sqrt[5])/10}, {1/Sqrt[5], Sqrt[1 + 2/Sqrt[5]], (5 - Sqrt[5])/10}, {1/Sqrt[5], Sqrt[1 + 2/Sqrt[5]], (-5 - Sqrt[5])/10}, {-1 - 1/Sqrt[5], 0, (5 + Sqrt[5])/10}, {-1 - 1/Sqrt[5], 0, (-5 + Sqrt[5])/10}, {(-5 - Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], (5 + 3*Sqrt[5])/10}, {(-5 - Sqrt[5])/10, Sqrt[2/(5 + Sqrt[5])], (5 + 3*Sqrt[5])/10}, {(5 + Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], (-5 - 3*Sqrt[5])/10}, {(5 + Sqrt[5])/10, Sqrt[2/(5 + Sqrt[5])], (-5 - 3*Sqrt[5])/10}, {1 + 1/Sqrt[5], 0, (5 - Sqrt[5])/10}, {1 + 1/Sqrt[5], 0, (-5 - Sqrt[5])/10}, {(-5 - 3*Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], (5 - Sqrt[5])/10}, {(-5 - 3*Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], (-5 - Sqrt[5])/10}, {(-5 - 3*Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], (5 - Sqrt[5])/10}, {(-5 - 3*Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], (-5 - Sqrt[5])/10}, {(-5 + Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], (-5 - 3*Sqrt[5])/10}, {(-5 + Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], (-5 - 3*Sqrt[5])/10}}"#,
    faces_src: r#"{{16, 15, 11, 12}, {14, 13, 17, 18}, {10, 28, 20, 30}, {8, 5, 6, 25}, {12, 28, 31, 16}, {32, 30, 14, 18}, {6, 3, 11, 15}, {8, 17, 13, 4}, {11, 21, 19, 27}, {13, 29, 19, 22}, {7, 16, 23, 26}, {24, 18, 9, 26}, {12, 11, 27, 28}, {30, 29, 13, 14}, {7, 6, 15, 16}, {18, 17, 8, 9}, {2, 22, 19, 21}, {23, 1, 24, 26}, {3, 2, 21, 11}, {4, 13, 22, 2}, {16, 31, 1, 23}, {1, 32, 18, 24}, {31, 28, 10, 1}, {10, 30, 32, 1}, {6, 5, 2, 3}, {8, 4, 2, 5}, {28, 27, 19, 20}, {20, 19, 29, 30}, {26, 25, 6, 7}, {9, 8, 25, 26}}"#,
    classes_src: "\
      {\"Amphichiral\", \"ArchimedeanDual\", \"Canonical\", \
      \"Convex\", \"Equilateral\", \"Isohedron\", \"Rigid\", \
      \"Rupert\", \"Simple\", \"UniformDual\", \"Zonohedron\"}",
  },
  PolyhedronInfo {
    name: "RhombicHexecontahedron",
    vertex_count: 62,
    edge_count: 120,
    face_count: 60,
    volume: "4*Sqrt[2*(5 + Sqrt[5])]",
    surface_area: "24*Sqrt[5]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Sqrt[(5 + Sqrt[5])/10]",
    midradius: "Missing[\"NotApplicable\"]",
    // A nonconvex stellation of the rhombic triacontahedron: take a unit
    // dodecahedron and move its 20 vertices, 12 face centers, and 30 edge
    // midpoints radially to circumradius*(GoldenRatio+1)/2, inradius*
    // (3-GoldenRatio)/2, and midradius (unchanged) respectively, then join
    // each face center to its face's vertices and edge midpoints. Every
    // face is then a planar golden rhombus (diagonal ratio GoldenRatio).
    // Scaled here to unit edge length and cross-checked (Volume,
    // SurfaceArea, and the three vertex radii) against dmccooey.com's
    // independent exact-form polyhedron data.
    vertices_src: r#"{{-1 - 3/Sqrt[5], 0, -(1/Sqrt[5])}, {-1 - 2/Sqrt[5], -Sqrt[1 + 2/Sqrt[5]], 1/Sqrt[5]}, {-1 - 2/Sqrt[5], Sqrt[1 + 2/Sqrt[5]], 1/Sqrt[5]}, {(-1 - Sqrt[5])/2, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], 0}, {(-1 - Sqrt[5])/2, Root[1 - 5*#1^2 + 5*#1^4 & , 3, 0], 0}, {-1 - 1/Sqrt[5], 0, -1 - 2/Sqrt[5]}, {-1 - 1/Sqrt[5], 0, -2/Sqrt[5]}, {(-5 - 3*Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 2/Sqrt[5]}, {(-5 - 3*Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 1 + 2/Sqrt[5]}, {(-5 - 3*Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], 2/Sqrt[5]}, {(-5 - 3*Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], 1 + 2/Sqrt[5]}, {-1, -Sqrt[1 + 2/Sqrt[5]], 0}, {-1, Sqrt[1 + 2/Sqrt[5]], 0}, {-2/Sqrt[5], 0, 1/Sqrt[5]}, {-2/Sqrt[5], 0, 1 + 1/Sqrt[5]}, {(-5 - Sqrt[5])/10, Root[1 - 25*#1^2 + 5*#1^4 & , 1, 0], -(1/Sqrt[5])}, {(-5 - Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], -1 - 1/Sqrt[5]}, {(-5 - Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], -(1/Sqrt[5])}, {(-5 - Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 3, 0], -1 - 1/Sqrt[5]}, {(-5 - Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 3, 0], -(1/Sqrt[5])}, {(-5 - Sqrt[5])/10, Sqrt[5/2 + 11/(2*Sqrt[5])], -(1/Sqrt[5])}, {-(1/Sqrt[5]), -Sqrt[1 + 2/Sqrt[5]], -1 - 2/Sqrt[5]}, {-(1/Sqrt[5]), -Sqrt[1 + 2/Sqrt[5]], -2/Sqrt[5]}, {-(1/Sqrt[5]), Sqrt[1 + 2/Sqrt[5]], -1 - 2/Sqrt[5]}, {-(1/Sqrt[5]), Sqrt[1 + 2/Sqrt[5]], -2/Sqrt[5]}, {(-5 + Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 1/Sqrt[5]}, {(-5 + Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 1 + 1/Sqrt[5]}, {(-5 + Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], 1/Sqrt[5]}, {(-5 + Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], 1 + 1/Sqrt[5]}, {0, -Sqrt[2 + 2/Sqrt[5]], 0}, {0, 0, -1}, {0, 0, 1}, {0, Sqrt[2 + 2/Sqrt[5]], 0}, {(5 - Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], -1 - 1/Sqrt[5]}, {(5 - Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], -(1/Sqrt[5])}, {(5 - Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], -1 - 1/Sqrt[5]}, {(5 - Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], -(1/Sqrt[5])}, {1/Sqrt[5], -Sqrt[1 + 2/Sqrt[5]], 2/Sqrt[5]}, {1/Sqrt[5], -Sqrt[1 + 2/Sqrt[5]], 1 + 2/Sqrt[5]}, {1/Sqrt[5], Sqrt[1 + 2/Sqrt[5]], 2/Sqrt[5]}, {1/Sqrt[5], Sqrt[1 + 2/Sqrt[5]], 1 + 2/Sqrt[5]}, {(5 + Sqrt[5])/10, Root[1 - 25*#1^2 + 5*#1^4 & , 1, 0], 1/Sqrt[5]}, {(5 + Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], 1/Sqrt[5]}, {(5 + Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], 1 + 1/Sqrt[5]}, {(5 + Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 3, 0], 1/Sqrt[5]}, {(5 + Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 3, 0], 1 + 1/Sqrt[5]}, {(5 + Sqrt[5])/10, Sqrt[5/2 + 11/(2*Sqrt[5])], 1/Sqrt[5]}, {2/Sqrt[5], 0, -1 - 1/Sqrt[5]}, {2/Sqrt[5], 0, -(1/Sqrt[5])}, {1, -Sqrt[1 + 2/Sqrt[5]], 0}, {1, Sqrt[1 + 2/Sqrt[5]], 0}, {(5 + 3*Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], -1 - 2/Sqrt[5]}, {(5 + 3*Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], -2/Sqrt[5]}, {(5 + 3*Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], -1 - 2/Sqrt[5]}, {(5 + 3*Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], -2/Sqrt[5]}, {1 + 1/Sqrt[5], 0, 2/Sqrt[5]}, {1 + 1/Sqrt[5], 0, 1 + 2/Sqrt[5]}, {(1 + Sqrt[5])/2, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], 0}, {(1 + Sqrt[5])/2, Root[1 - 5*#1^2 + 5*#1^4 & , 3, 0], 0}, {1 + 2/Sqrt[5], -Sqrt[1 + 2/Sqrt[5]], -(1/Sqrt[5])}, {1 + 2/Sqrt[5], Sqrt[1 + 2/Sqrt[5]], -(1/Sqrt[5])}, {1 + 3/Sqrt[5], 0, 1/Sqrt[5]}}"#,
    faces_src: r#"{{35, 34, 52, 53}, {27, 9, 8, 26}, {28, 10, 11, 29}, {55, 54, 36, 37}, {18, 23, 16, 12}, {13, 21, 25, 20}, {45, 51, 47, 40}, {38, 42, 50, 43}, {18, 4, 1, 7}, {53, 60, 50, 35}, {20, 7, 1, 5}, {51, 61, 55, 37}, {43, 58, 62, 56}, {8, 2, 12, 26}, {45, 56, 62, 59}, {13, 3, 10, 28}, {26, 30, 42, 38}, {10, 3, 5, 14}, {28, 40, 47, 33}, {4, 2, 8, 14}, {35, 30, 16, 23}, {55, 61, 59, 49}, {37, 25, 21, 33}, {58, 60, 53, 49}, {26, 38, 39, 27}, {7, 6, 17, 18}, {20, 19, 6, 7}, {29, 41, 40, 28}, {43, 56, 57, 44}, {23, 22, 34, 35}, {37, 36, 24, 25}, {46, 57, 56, 45}, {32, 44, 57, 46}, {5, 1, 4, 14}, {31, 17, 6, 19}, {59, 62, 58, 49}, {32, 46, 41, 29}, {12, 16, 30, 26}, {28, 33, 21, 13}, {27, 39, 44, 32}, {35, 50, 42, 30}, {19, 24, 36, 31}, {31, 34, 22, 17}, {33, 47, 51, 37}, {18, 12, 2, 4}, {36, 54, 48, 31}, {20, 5, 3, 13}, {48, 52, 34, 31}, {43, 50, 60, 58}, {29, 11, 15, 32}, {45, 59, 61, 51}, {15, 9, 27, 32}, {18, 17, 22, 23}, {15, 11, 10, 14}, {14, 8, 9, 15}, {25, 24, 19, 20}, {49, 48, 54, 55}, {44, 39, 38, 43}, {45, 40, 41, 46}, {53, 52, 48, 49}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Equilateral\", \"Isohedron\", \
      \"Zonohedron\"}",
  },
  PolyhedronInfo {
    name: "TriangularOrthobicupola",
    vertex_count: 12,
    edge_count: 24,
    face_count: 14,
    // Two triangular cupolas glued hexagon-to-hexagon without a twist
    // (Johnson solid J27): 8 equilateral triangles (area Sqrt[3]/4 each)
    // plus 6 unit squares.
    volume: "5*Sqrt[2]/3",
    // wolframscript keeps the common factor pulled out rather than
    // distributing it: `2*(3 + Sqrt[3])`, not `6 + 2*Sqrt[3]`.
    surface_area: "2*(3 + Sqrt[3])",
    // All 12 vertices lie on the unit sphere (a consequence of the cupola
    // being half of a cuboctahedron, whose own circumradius equals its
    // edge length), but the triangle and square faces sit at different
    // distances from the center, so there is no single inscribed sphere.
    circumradius: "1",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "Sqrt[3]/2",
    // Hexagonal ring at z = 0 (radius 1, the shared "equator" of the two
    // cupolas) plus the two triangular cupola caps at z = +-Sqrt[2/3]
    // (radius 1/Sqrt[3], unrotated relative to each other, which is what
    // makes this the "ortho" rather than "gyro" bicupola). z is the C3
    // symmetry axis. Verified against the edge (all 1), circumradius (all
    // vertices at distance 1 from the origin), Volume, and SurfaceArea
    // above by direct computation from these coordinates.
    vertices_src: r#"{{0, -1, 0}, {0, 1, 0}, {-1/2*1/Sqrt[3], -1/2, -Sqrt[2/3]}, {-1/2*1/Sqrt[3], -1/2, Sqrt[2/3]}, {-1/2*1/Sqrt[3], 1/2, -Sqrt[2/3]}, {-1/2*1/Sqrt[3], 1/2, Sqrt[2/3]}, {1/Sqrt[3], 0, -Sqrt[2/3]}, {1/Sqrt[3], 0, Sqrt[2/3]}, {-1/2*Sqrt[3], -1/2, 0}, {-1/2*Sqrt[3], 1/2, 0}, {Sqrt[3]/2, -1/2, 0}, {Sqrt[3]/2, 1/2, 0}}"#,
    faces_src: r#"{{6, 4, 8}, {4, 6, 10, 9}, {8, 4, 1, 11}, {6, 8, 12, 2}, {2, 10, 6}, {9, 1, 4}, {11, 12, 8}, {7, 3, 5}, {9, 10, 5, 3}, {11, 1, 3, 7}, {2, 12, 7, 5}, {5, 10, 2}, {3, 1, 9}, {7, 12, 11}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Convex\", \"Equilateral\", \"Johnson\", \
      \"Nonuniform\", \"Rigid\", \"Simple\"}",
  },
  PolyhedronInfo {
    name: "StellaOctangula",
    vertex_count: 14,
    edge_count: 36,
    face_count: 24,
    // The stellated octahedron as Wolfram catalogs it: the outer surface
    // of the compound of two unit-edge tetrahedra, i.e. an octahedron of
    // edge 1/2 with a tetrahedral cap on each face — 8 tips plus the 6
    // octahedron corners, 24 triangles. Data copied from wolframscript.
    volume: "Sqrt[2]",
    surface_area: "6*Sqrt[3]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "1/Sqrt[6]",
    midradius: "Missing[\"NotApplicable\"]",
    vertices_src: r#"{{0, 0, -Sqrt[3/2]}, {0, 0, Sqrt[3/2]}, {-2/Sqrt[3], 0, 1/Sqrt[6]}, {-(1/Sqrt[3]), -1, -(1/Sqrt[6])}, {-(1/Sqrt[3]), 0, -(1/Sqrt[6])}, {-(1/Sqrt[3]), 1, -(1/Sqrt[6])}, {-1/2*1/Sqrt[3], -1/2, 1/Sqrt[6]}, {-1/2*1/Sqrt[3], 1/2, 1/Sqrt[6]}, {1/(2*Sqrt[3]), -1/2, -(1/Sqrt[6])}, {1/(2*Sqrt[3]), 1/2, -(1/Sqrt[6])}, {1/Sqrt[3], -1, 1/Sqrt[6]}, {1/Sqrt[3], 0, 1/Sqrt[6]}, {1/Sqrt[3], 1, 1/Sqrt[6]}, {2/Sqrt[3], 0, -(1/Sqrt[6])}}"#,
    faces_src: r#"{{4, 5, 9}, {6, 10, 5}, {14, 9, 10}, {5, 10, 1}, {10, 9, 1}, {9, 5, 1}, {6, 5, 8}, {4, 7, 5}, {2, 8, 7}, {5, 7, 3}, {7, 8, 3}, {8, 5, 3}, {14, 12, 9}, {2, 7, 12}, {4, 9, 7}, {12, 7, 11}, {7, 9, 11}, {9, 12, 11}, {2, 12, 8}, {14, 10, 12}, {6, 8, 10}, {12, 10, 13}, {10, 8, 13}, {8, 12, 13}}"#,
    classes_src: "{\"Equilateral\", \"Stellation\", \"Simple\"}",
  },
  PolyhedronInfo {
    name: "BilinskiDodecahedron",
    vertex_count: 14,
    edge_count: 24,
    face_count: 12,
    // A zonohedron with four unit generators whose pairwise angles all have
    // cosine +-1/Sqrt[5], so its 12 faces are congruent golden rhombi
    // (area 2/Sqrt[5] each) and its volume is the sum of the generators'
    // triple-product magnitudes.
    volume: "(4/5)*Sqrt[5 + 2*Sqrt[5]]",
    surface_area: "24/Sqrt[5]",
    // The vertices lie at several distances from the center, and the faces
    // and edges likewise, so there is no circumsphere, insphere or
    // midsphere.
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "Missing[\"NotApplicable\"]",
    // Axes along the three twofold symmetry axes; with a = Sqrt[(5-Sqrt[5])/10]
    // and b = Sqrt[(5+Sqrt[5])/10]: (+-a, +-b, 0), (+-a, 0, +-a),
    // (0, +-b, +-b) and (0, 0, +-(a+b)), sorted lexicographically.
    vertices_src: r#"{{-Sqrt[1 + 2/Sqrt[5]], 0, 0}, {Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 0, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 0, Sqrt[(5 + Sqrt[5])/10]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], 0}, {Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], Sqrt[2/(5 + Sqrt[5])], 0}, {0, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0]}, {0, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], Sqrt[(5 + Sqrt[5])/10]}, {0, Sqrt[2/(5 + Sqrt[5])], Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0]}, {0, Sqrt[2/(5 + Sqrt[5])], Sqrt[(5 + Sqrt[5])/10]}, {Sqrt[2/(5 + Sqrt[5])], Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], 0}, {Sqrt[2/(5 + Sqrt[5])], Sqrt[2/(5 + Sqrt[5])], 0}, {Sqrt[(5 + Sqrt[5])/10], 0, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0]}, {Sqrt[(5 + Sqrt[5])/10], 0, Sqrt[(5 + Sqrt[5])/10]}, {Sqrt[1 + 2/Sqrt[5]], 0, 0}}"#,
    faces_src: r#"{{9, 13, 14, 11}, {9, 11, 8, 5}, {9, 5, 1, 3}, {8, 11, 14, 12}, {8, 2, 1, 5}, {7, 4, 6, 10}, {7, 10, 14, 13}, {7, 3, 1, 4}, {6, 12, 14, 10}, {6, 4, 1, 2}, {12, 6, 2, 8}, {3, 7, 13, 9}}"#,
    classes_src: "{\"Amphichiral\", \"Convex\", \"Equilateral\", \"Zonohedron\"}",
  },
  PolyhedronInfo {
    name: "AcuteGoldenRhombohedron",
    vertex_count: 8,
    edge_count: 12,
    face_count: 6,
    volume: "Sqrt[2*(5 + Sqrt[5])]/5",
    surface_area: "12/Sqrt[5]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Sqrt[5]*Sqrt[2*(5 + Sqrt[5])]/20",
    midradius: "Missing[\"NotApplicable\"]",
    vertices_src: r#"{{0, 0, Sqrt[3/4 + 3/(2*Sqrt[5])]}, {Sqrt[(2*(5 - Sqrt[5]))/15], 0, Sqrt[1/12 + 1/(6*Sqrt[5])]}, {-Sqrt[(5 - Sqrt[5])/30], Sqrt[(5 - Sqrt[5])/10], Sqrt[1/12 + 1/(6*Sqrt[5])]}, {Sqrt[(5 - Sqrt[5])/30], Sqrt[(5 - Sqrt[5])/10], -Sqrt[1/12 + 1/(6*Sqrt[5])]}, {-Sqrt[(5 - Sqrt[5])/30], -Sqrt[(5 - Sqrt[5])/10], Sqrt[1/12 + 1/(6*Sqrt[5])]}, {Sqrt[(5 - Sqrt[5])/30], -Sqrt[(5 - Sqrt[5])/10], -Sqrt[1/12 + 1/(6*Sqrt[5])]}, {-Sqrt[(2*(5 - Sqrt[5]))/15], 0, -Sqrt[1/12 + 1/(6*Sqrt[5])]}, {0, 0, -1/2*Sqrt[3 + 6/Sqrt[5]]}}"#,
    faces_src: r#"{{1, 3, 7, 5}, {6, 8, 4, 2}, {5, 6, 2, 1}, {3, 4, 8, 7}, {1, 2, 4, 3}, {7, 8, 6, 5}}"#,
    classes_src: "{\"Convex\", \"Equilateral\", \"Zonohedron\"}",
  },
  PolyhedronInfo {
    name: "ObtuseGoldenRhombohedron",
    vertex_count: 8,
    edge_count: 12,
    face_count: 6,
    volume: "Sqrt[2*(5 - Sqrt[5])]/5",
    surface_area: "12/Sqrt[5]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Sqrt[5]*Sqrt[2*(5 - Sqrt[5])]/20",
    midradius: "Missing[\"NotApplicable\"]",
    vertices_src: r#"{{Sqrt[(2*(5 + Sqrt[5]))/15], 0, Sqrt[(5 - 2*Sqrt[5])/15]/2}, {Sqrt[(5 + Sqrt[5])/30], Sqrt[(5 + Sqrt[5])/10], -1/2*Sqrt[(5 - 2*Sqrt[5])/15]}, {Sqrt[(5 + Sqrt[5])/30], -Sqrt[(5 + Sqrt[5])/10], -1/2*Sqrt[(5 - 2*Sqrt[5])/15]}, {0, 0, -1/2*Sqrt[3 - 6/Sqrt[5]]}, {0, 0, Sqrt[3 - 6/Sqrt[5]]/2}, {-Sqrt[(5 + Sqrt[5])/30], Sqrt[(5 + Sqrt[5])/10], Sqrt[(5 - 2*Sqrt[5])/15]/2}, {-Sqrt[(5 + Sqrt[5])/30], -Sqrt[(5 + Sqrt[5])/10], Sqrt[(5 - 2*Sqrt[5])/15]/2}, {-Sqrt[(2*(5 + Sqrt[5]))/15], 0, -1/2*Sqrt[(5 - 2*Sqrt[5])/15]}}"#,
    faces_src: r#"{{4, 3, 7, 8}, {6, 5, 1, 2}, {8, 6, 2, 4}, {3, 1, 5, 7}, {4, 2, 1, 3}, {7, 5, 6, 8}}"#,
    classes_src: "{\"Convex\", \"Equilateral\", \"Zonohedron\"}",
  },
  PolyhedronInfo {
    name: "RhombicIcosahedron",
    vertex_count: 22,
    edge_count: 40,
    face_count: 20,
    volume: "(1 + Sqrt[5])*Sqrt[(5 + Sqrt[5])/2]",
    surface_area: "8*Sqrt[5]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "Missing[\"NotApplicable\"]",
    vertices_src: r#"{{-1 - 1/Sqrt[5], 0, 1/(2*Sqrt[5])}, {(-5 - 3*Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], -1/2*1/Sqrt[5]}, {(-5 - 3*Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], -1/2*1/Sqrt[5]}, {-2/Sqrt[5], 0, -3/(2*Sqrt[5])}, {(-5 - Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], 3/(2*Sqrt[5])}, {(-5 - Sqrt[5])/10, Sqrt[2/(5 + Sqrt[5])], 3/(2*Sqrt[5])}, {-(1/Sqrt[5]), -Sqrt[1 + 2/Sqrt[5]], 1/(2*Sqrt[5])}, {-(1/Sqrt[5]), Sqrt[1 + 2/Sqrt[5]], 1/(2*Sqrt[5])}, {(-5 + Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], -3/(2*Sqrt[5])}, {(-5 + Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], -3/(2*Sqrt[5])}, {0, 0, -1/2*Sqrt[5]}, {0, 0, Sqrt[5]/2}, {(5 - Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 3/(2*Sqrt[5])}, {(5 - Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], 3/(2*Sqrt[5])}, {1/Sqrt[5], -Sqrt[1 + 2/Sqrt[5]], -1/2*1/Sqrt[5]}, {1/Sqrt[5], Sqrt[1 + 2/Sqrt[5]], -1/2*1/Sqrt[5]}, {(5 + Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 2, 0], -3/(2*Sqrt[5])}, {(5 + Sqrt[5])/10, Sqrt[2/(5 + Sqrt[5])], -3/(2*Sqrt[5])}, {2/Sqrt[5], 0, 3/(2*Sqrt[5])}, {(5 + 3*Sqrt[5])/10, Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 1/(2*Sqrt[5])}, {(5 + 3*Sqrt[5])/10, Sqrt[(5 + Sqrt[5])/10], 1/(2*Sqrt[5])}, {1 + 1/Sqrt[5], 0, -1/2*1/Sqrt[5]}}"#,
    faces_src: r#"{{20, 13, 7, 15}, {21, 16, 8, 14}, {7, 5, 1, 2}, {8, 3, 1, 6}, {21, 19, 20, 22}, {12, 6, 1, 5}, {13, 12, 5, 7}, {14, 8, 6, 12}, {20, 19, 12, 13}, {21, 14, 12, 19}, {7, 2, 9, 15}, {18, 16, 21, 22}, {1, 3, 4, 2}, {10, 3, 8, 16}, {20, 15, 17, 22}, {4, 3, 10, 11}, {2, 4, 11, 9}, {11, 10, 16, 18}, {9, 11, 17, 15}, {17, 11, 18, 22}}"#,
    classes_src: "{\"Convex\", \"Equilateral\", \"Zonohedron\"}",
  },
  PolyhedronInfo {
    name: "GyroelongatedSquareDipyramid",
    vertex_count: 10,
    edge_count: 24,
    face_count: 16,
    // Johnson solid J17: a square antiprism with a square pyramid glued
    // to each square face. 16 unit equilateral triangles.
    volume: "(2 + Sqrt[2])/(3*2^(1/4)) + Sqrt[2]/3",
    surface_area: "4*Sqrt[3]",
    // Apexes, ring vertices and the face centers are at pairwise different
    // distances from the center, so there are no common spheres.
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "Missing[\"NotApplicable\"]",
    // Apex, the upper square ring, the lower square ring (twisted by 45
    // degrees), the lower apex. z is the C4 symmetry axis.
    vertices_src: r#"{{-1/2, -1/2, -1/4*Sqrt[4 - Sec[Pi/8]^2]}, {-1/2, 1/2, -1/4*Sqrt[4 - Sec[Pi/8]^2]}, {0, 0, -(1/Sqrt[2]) - Sqrt[4 - Sec[Pi/8]^2]/4}, {0, 0, 1/Sqrt[2] + Sqrt[4 - Sec[Pi/8]^2]/4}, {0, -(1/Sqrt[2]), Sqrt[4 - Sec[Pi/8]^2]/4}, {0, 1/Sqrt[2], Sqrt[4 - Sec[Pi/8]^2]/4}, {1/2, -1/2, -1/4*Sqrt[4 - Sec[Pi/8]^2]}, {1/2, 1/2, -1/4*Sqrt[4 - Sec[Pi/8]^2]}, {-(1/Sqrt[2]), 0, Sqrt[4 - Sec[Pi/8]^2]/4}, {1/Sqrt[2], 0, Sqrt[4 - Sec[Pi/8]^2]/4}}"#,
    faces_src: r#"{{8, 6, 10}, {2, 9, 6}, {1, 5, 9}, {7, 10, 5}, {8, 2, 6}, {2, 1, 9}, {1, 7, 5}, {7, 8, 10}, {6, 9, 4}, {9, 5, 4}, {5, 10, 4}, {10, 6, 4}, {3, 2, 8}, {3, 1, 2}, {3, 7, 1}, {3, 8, 7}}"#,
    classes_src: "\
      {\"Amphichiral\", \"Convex\", \"Deltahedron\", \"Equilateral\", \
      \"Johnson\", \"Nonuniform\", \"Rigid\", \"Simple\", \"Zalgaller\"}",
  },
  // The two unit tetrahedra inscribed in a cube (the stella octangula's
  // vertices), each face wound outward.
  PolyhedronInfo {
    name: "TetrahedronTwoCompound",
    vertex_count: 8,
    edge_count: 12,
    face_count: 8,
    volume: "Missing[\"NotApplicable\"]",
    surface_area: "2*Sqrt[3]",
    circumradius: "Sqrt[3/8]",
    inradius: "1/(2*Sqrt[6])",
    midradius: "1/(2*Sqrt[2])",
    vertices_src: r#"{{-1/2*1/Sqrt[2], -1/2*1/Sqrt[2], -1/2*1/Sqrt[2]}, {-1/2*1/Sqrt[2], -1/2*1/Sqrt[2], 1/(2*Sqrt[2])}, {-1/2*1/Sqrt[2], 1/(2*Sqrt[2]), -1/2*1/Sqrt[2]}, {-1/2*1/Sqrt[2], 1/(2*Sqrt[2]), 1/(2*Sqrt[2])}, {1/(2*Sqrt[2]), -1/2*1/Sqrt[2], -1/2*1/Sqrt[2]}, {1/(2*Sqrt[2]), -1/2*1/Sqrt[2], 1/(2*Sqrt[2])}, {1/(2*Sqrt[2]), 1/(2*Sqrt[2]), -1/2*1/Sqrt[2]}, {1/(2*Sqrt[2]), 1/(2*Sqrt[2]), 1/(2*Sqrt[2])}}"#,
    faces_src: r#"{{3, 8, 5}, {2, 5, 8}, {2, 8, 3}, {2, 3, 5}, {4, 6, 7}, {1, 7, 6}, {1, 4, 7}, {1, 6, 4}}"#,
    classes_src: r#"{"Amphichiral", "Compound", "Equilateral"}"#,
  },
  // Five unit tetrahedra on the dodecahedron's vertices: one of the two
  // tetrahedra in each cube of the five-cube compound (whose vertices,
  // scaled by 1/Sqrt[2], these are), chosen so no two share a vertex.
  PolyhedronInfo {
    name: "TetrahedronFiveCompound",
    vertex_count: 20,
    edge_count: 30,
    face_count: 20,
    volume: "Missing[\"NotApplicable\"]",
    surface_area: "5*Sqrt[3]",
    circumradius: "Sqrt[3/8]",
    inradius: "1/(2*Sqrt[6])",
    midradius: "1/(2*Sqrt[2])",
    vertices_src: r#"{{Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0], -1/2*1/Sqrt[2], Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0], 1/(2*Sqrt[2]), Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0], -1/2*1/Sqrt[2], Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0], 1/(2*Sqrt[2]), Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0]}, {Root[1 - 10*#1^2 + 20*#1^4 & , 2, 0], 0, Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0]}, {Root[1 - 10*#1^2 + 20*#1^4 & , 3, 0], 0, Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 2, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 1, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 2, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 4, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 3, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 1, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 3, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 4, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 1, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 2, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 1, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 3, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 4, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 2, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 4, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 3, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0], -1/2*1/Sqrt[2], Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0], 1/(2*Sqrt[2]), Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0], -1/2*1/Sqrt[2], Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0], 1/(2*Sqrt[2]), Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0]}, {Root[1 - 10*#1^2 + 20*#1^4 & , 1, 0], 0, Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0]}, {Root[1 - 10*#1^2 + 20*#1^4 & , 4, 0], 0, Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0]}}"#,
    faces_src: r#"{{8, 11, 20}, {1, 20, 11}, {1, 8, 20}, {1, 11, 8}, {10, 13, 19}, {3, 19, 13}, {3, 10, 19}, {3, 13, 10}, {9, 18, 12}, {5, 12, 18}, {5, 18, 9}, {5, 9, 12}, {7, 16, 14}, {6, 14, 16}, {6, 16, 7}, {6, 7, 14}, {4, 15, 17}, {2, 17, 15}, {2, 4, 17}, {2, 15, 4}}"#,
    classes_src: r#"{"Chiral", "Compound", "Equilateral"}"#,
  },
  // Both unit tetrahedra in each cube of the five-cube compound: the
  // five-tetrahedra compound together with its mirror image.
  PolyhedronInfo {
    name: "TetrahedronTenCompound",
    vertex_count: 20,
    edge_count: 60,
    face_count: 40,
    volume: "Missing[\"NotApplicable\"]",
    surface_area: "10*Sqrt[3]",
    circumradius: "Sqrt[3/8]",
    inradius: "1/(2*Sqrt[6])",
    midradius: "1/(2*Sqrt[2])",
    vertices_src: r#"{{Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0], -1/2*1/Sqrt[2], Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0], 1/(2*Sqrt[2]), Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0], -1/2*1/Sqrt[2], Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0], 1/(2*Sqrt[2]), Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0]}, {Root[1 - 10*#1^2 + 20*#1^4 & , 2, 0], 0, Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0]}, {Root[1 - 10*#1^2 + 20*#1^4 & , 3, 0], 0, Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 2, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 1, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 2, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 4, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 3, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 1, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 3, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 4, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 1, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 2, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 1, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 3, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 4, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 2, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 4, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 3, 0], Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0], -1/2*1/Sqrt[2], Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0], 1/(2*Sqrt[2]), Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0], -1/2*1/Sqrt[2], Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0], 1/(2*Sqrt[2]), Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0]}, {Root[1 - 10*#1^2 + 20*#1^4 & , 1, 0], 0, Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0]}, {Root[1 - 10*#1^2 + 20*#1^4 & , 4, 0], 0, Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0]}}"#,
    faces_src: r#"{{8, 11, 20}, {1, 20, 11}, {1, 8, 20}, {1, 11, 8}, {9, 19, 14}, {4, 14, 19}, {4, 19, 9}, {4, 9, 14}, {7, 20, 12}, {2, 12, 20}, {2, 20, 7}, {2, 7, 12}, {10, 13, 19}, {3, 19, 13}, {3, 10, 19}, {3, 13, 10}, {9, 18, 12}, {5, 12, 18}, {5, 18, 9}, {5, 9, 12}, {8, 13, 15}, {6, 15, 13}, {6, 8, 15}, {6, 13, 8}, {10, 11, 17}, {5, 17, 11}, {5, 10, 17}, {5, 11, 10}, {7, 16, 14}, {6, 14, 16}, {6, 16, 7}, {6, 7, 14}, {3, 18, 16}, {1, 16, 18}, {1, 18, 3}, {1, 3, 16}, {4, 15, 17}, {2, 17, 15}, {2, 4, 17}, {2, 15, 4}}"#,
    classes_src: r#"{"Amphichiral", "Compound", "Equilateral"}"#,
  },
  // Five unit octahedra on the icosidodecahedron's vertices (in its vertex
  // order, scaled to radius 1/Sqrt[2]): each octahedron's vertices are the
  // face directions of one cube of the five-cube compound.
  PolyhedronInfo {
    name: "OctahedronFiveCompound",
    vertex_count: 30,
    edge_count: 60,
    face_count: 40,
    volume: "Missing[\"NotApplicable\"]",
    surface_area: "10*Sqrt[3]",
    circumradius: "1/Sqrt[2]",
    inradius: "1/Sqrt[6]",
    midradius: "1/2",
    vertices_src: r#"{{0, -(1/Sqrt[2]), 0}, {0, 1/Sqrt[2], 0}, {Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0], -1/2*1/Sqrt[2], Root[1 - 10*#1^2 + 20*#1^4 & , 1, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 3, 0], 1/(2*Sqrt[2]), Root[1 - 10*#1^2 + 20*#1^4 & , 1, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 3, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 1, 0], Root[1 - 10*#1^2 + 20*#1^4 & , 3, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 3, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 4, 0], Root[1 - 10*#1^2 + 20*#1^4 & , 3, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 4, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 2, 0], Root[1 - 10*#1^2 + 20*#1^4 & , 4, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 4, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 3, 0], Root[1 - 10*#1^2 + 20*#1^4 & , 4, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0], -1/2*1/Sqrt[2], Root[1 - 10*#1^2 + 20*#1^4 & , 2, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 4, 0], 1/(2*Sqrt[2]), Root[1 - 10*#1^2 + 20*#1^4 & , 2, 0]}, {Root[1 - 10*#1^2 + 20*#1^4 & , 1, 0], 0, Root[1 - 10*#1^2 + 20*#1^4 & , 2, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 1, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 2, 0], Root[1 - 10*#1^2 + 20*#1^4 & , 1, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 1, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 3, 0], Root[1 - 10*#1^2 + 20*#1^4 & , 1, 0]}, {Root[1 - 10*#1^2 + 20*#1^4 & , 4, 0], 0, Root[1 - 10*#1^2 + 20*#1^4 & , 3, 0]}, {Root[5 - 40*#1^2 + 64*#1^4 & , 3, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 1, 0], 0}, {Root[5 - 40*#1^2 + 64*#1^4 & , 3, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 4, 0], 0}, {Root[1 - 10*#1^2 + 20*#1^4 & , 3, 0], 0, Root[1 - 10*#1^2 + 20*#1^4 & , 1, 0]}, {Root[5 - 40*#1^2 + 64*#1^4 & , 2, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 1, 0], 0}, {Root[5 - 40*#1^2 + 64*#1^4 & , 2, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 4, 0], 0}, {Root[5 - 40*#1^2 + 64*#1^4 & , 1, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 2, 0], 0}, {Root[5 - 40*#1^2 + 64*#1^4 & , 1, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 3, 0], 0}, {Root[5 - 40*#1^2 + 64*#1^4 & , 4, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 2, 0], 0}, {Root[5 - 40*#1^2 + 64*#1^4 & , 4, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 3, 0], 0}, {Root[1 - 10*#1^2 + 20*#1^4 & , 2, 0], 0, Root[1 - 10*#1^2 + 20*#1^4 & , 4, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0], -1/2*1/Sqrt[2], Root[1 - 10*#1^2 + 20*#1^4 & , 3, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 1, 0], 1/(2*Sqrt[2]), Root[1 - 10*#1^2 + 20*#1^4 & , 3, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 2, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 1, 0], Root[1 - 10*#1^2 + 20*#1^4 & , 2, 0]}, {Root[1 - 40*#1^2 + 320*#1^4 & , 2, 0], Root[1 - 24*#1^2 + 64*#1^4 & , 4, 0], Root[1 - 10*#1^2 + 20*#1^4 & , 2, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0], -1/2*1/Sqrt[2], Root[1 - 10*#1^2 + 20*#1^4 & , 4, 0]}, {Root[1 - 80*#1^2 + 320*#1^4 & , 2, 0], 1/(2*Sqrt[2]), Root[1 - 10*#1^2 + 20*#1^4 & , 4, 0]}}"#,
    faces_src: r#"{{9, 18, 13}, {26, 7, 16}, {26, 16, 13}, {9, 7, 18}, {26, 18, 7}, {9, 13, 16}, {26, 13, 18}, {9, 16, 7}, {10, 12, 19}, {25, 15, 8}, {25, 12, 15}, {10, 19, 8}, {25, 8, 19}, {10, 15, 12}, {25, 19, 12}, {10, 8, 15}, {21, 4, 27}, {22, 6, 29}, {21, 6, 4}, {22, 29, 27}, {21, 29, 6}, {22, 27, 4}, {21, 27, 29}, {22, 4, 6}, {20, 28, 3}, {23, 30, 5}, {20, 3, 5}, {23, 28, 30}, {20, 5, 30}, {23, 3, 28}, {20, 30, 28}, {23, 5, 3}, {11, 17, 1}, {11, 2, 17}, {14, 24, 1}, {14, 2, 24}, {11, 1, 24}, {11, 24, 2}, {14, 1, 17}, {14, 17, 2}}"#,
    classes_src: r#"{"Amphichiral", "Compound", "Equilateral"}"#,
  },
  // The tetrahedron with a unit regular tetrahedron on each face, laid out
  // like `CumulatedCube`: the base solid's vertices and the apexes (at -5/3
  // times the opposite vertex) sorted together, and per base face, in the
  // base's face order, the apex fanned over each edge of the face's cycle.
  PolyhedronInfo {
    name: "CumulatedTetrahedron",
    vertex_count: 8,
    edge_count: 18,
    face_count: 12,
    volume: "5/(6*Sqrt[2])",
    surface_area: "3*Sqrt[3]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "5/(6*Sqrt[6])",
    midradius: "Missing[\"NotApplicable\"]",
    vertices_src: r#"{{-5/(3*Sqrt[3]), 0, 5/(6*Sqrt[6])}, {-1/2*1/Sqrt[3], -1/2, -1/2*1/Sqrt[6]}, {-1/2*1/Sqrt[3], 1/2, -1/2*1/Sqrt[6]}, {0, 0, -5/(2*Sqrt[6])}, {0, 0, Sqrt[2/3] - 1/(2*Sqrt[6])}, {5/(6*Sqrt[3]), -5/6, 5/(6*Sqrt[6])}, {5/(6*Sqrt[3]), 5/6, 5/(6*Sqrt[6])}, {1/Sqrt[3], 0, -1/2*1/Sqrt[6]}}"#,
    faces_src: r#"{{4, 2, 3}, {4, 3, 8}, {4, 8, 2}, {1, 3, 2}, {1, 2, 5}, {1, 5, 3}, {6, 8, 5}, {6, 5, 2}, {6, 2, 8}, {7, 5, 8}, {7, 8, 3}, {7, 3, 5}}"#,
    classes_src: r#"{"Concave", "Deltahedron", "Equilateral", "Simple"}"#,
  },
  // The dodecahedron with an equilateral pentagonal pyramid on each face,
  // laid out like `CumulatedTetrahedron`. Each apex lies over its face on
  // the dual icosahedron's vertex, scaled by (15 + Sqrt[5])/10.
  PolyhedronInfo {
    name: "CumulatedDodecahedron",
    vertex_count: 32,
    edge_count: 90,
    face_count: 60,
    volume: "(25 + 9*Sqrt[5])/4",
    surface_area: "15*Sqrt[3]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "(25 + 9*Sqrt[5])/(20*Sqrt[3])",
    midradius: "Missing[\"NotApplicable\"]",
    vertices_src: r#"{{Root[121 - 325*#1^2 + 125*#1^4 & , 1, 0], 0, -1/10*(15 + Sqrt[5])/Sqrt[10 - 2*Sqrt[5]]}, {-Sqrt[1 + 2/Sqrt[5]], 0, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {((-1 - Sqrt[5])*(15 + Sqrt[5]))/(20*Sqrt[10 - 2*Sqrt[5]]), (-15 - Sqrt[5])/20, (15 + Sqrt[5])/(10*Sqrt[10 - 2*Sqrt[5]])}, {((-1 - Sqrt[5])*(15 + Sqrt[5]))/(20*Sqrt[10 - 2*Sqrt[5]]), (15 + Sqrt[5])/20, (15 + Sqrt[5])/(10*Sqrt[10 - 2*Sqrt[5]])}, {Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0], (-1 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0], (1 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 0, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {-1/2*Sqrt[1 + 2/Sqrt[5]], -1/2, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {-1/2*Sqrt[1 + 2/Sqrt[5]], 1/2, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {((1 - Sqrt[5])*(15 + Sqrt[5]))/(20*Sqrt[10 - 2*Sqrt[5]]), (-5 - 4*Sqrt[5])/10, -1/10*(15 + Sqrt[5])/Sqrt[10 - 2*Sqrt[5]]}, {((1 - Sqrt[5])*(15 + Sqrt[5]))/(20*Sqrt[10 - 2*Sqrt[5]]), (5 + 4*Sqrt[5])/10, -1/10*(15 + Sqrt[5])/Sqrt[10 - 2*Sqrt[5]]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (-3 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (3 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0], (-1 - Sqrt[5])/4, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0], (1 + Sqrt[5])/4, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {0, 0, -1/2*(15 + Sqrt[5])/Sqrt[50 - 10*Sqrt[5]]}, {0, 0, (15 + Sqrt[5])/(2*Sqrt[50 - 10*Sqrt[5]])}, {Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0], (-1 - Sqrt[5])/4, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0], (1 + Sqrt[5])/4, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (-3 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (3 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {((-1 + Sqrt[5])*(15 + Sqrt[5]))/(20*Sqrt[10 - 2*Sqrt[5]]), (-5 - 4*Sqrt[5])/10, (15 + Sqrt[5])/(10*Sqrt[10 - 2*Sqrt[5]])}, {((-1 + Sqrt[5])*(15 + Sqrt[5]))/(20*Sqrt[10 - 2*Sqrt[5]]), (5 + 4*Sqrt[5])/10, (15 + Sqrt[5])/(10*Sqrt[10 - 2*Sqrt[5]])}, {Sqrt[1/4 + 1/(2*Sqrt[5])], -1/2, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Sqrt[1/4 + 1/(2*Sqrt[5])], 1/2, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Sqrt[(5 + Sqrt[5])/10], 0, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (-1 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (1 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {((1 + Sqrt[5])*(15 + Sqrt[5]))/(20*Sqrt[10 - 2*Sqrt[5]]), (-15 - Sqrt[5])/20, -1/10*(15 + Sqrt[5])/Sqrt[10 - 2*Sqrt[5]]}, {((1 + Sqrt[5])*(15 + Sqrt[5]))/(20*Sqrt[10 - 2*Sqrt[5]]), (15 + Sqrt[5])/20, -1/10*(15 + Sqrt[5])/Sqrt[10 - 2*Sqrt[5]]}, {Sqrt[1 + 2/Sqrt[5]], 0, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Root[121 - 325*#1^2 + 125*#1^4 & , 4, 0], 0, (15 + Sqrt[5])/(10*Sqrt[10 - 2*Sqrt[5]])}}"#,
    faces_src: r#"{{1, 6, 9}, {1, 9, 8}, {1, 8, 5}, {1, 5, 2}, {1, 2, 6}, {32, 31, 28}, {32, 28, 25}, {32, 25, 24}, {32, 24, 27}, {32, 27, 31}, {22, 27, 24}, {22, 24, 14}, {22, 14, 12}, {22, 12, 20}, {22, 20, 27}, {17, 24, 25}, {17, 25, 15}, {17, 15, 7}, {17, 7, 14}, {17, 14, 24}, {23, 25, 28}, {23, 28, 21}, {23, 21, 13}, {23, 13, 15}, {23, 15, 25}, {30, 28, 31}, {30, 31, 26}, {30, 26, 19}, {30, 19, 21}, {30, 21, 28}, {29, 31, 27}, {29, 27, 20}, {29, 20, 18}, {29, 18, 26}, {29, 26, 31}, {11, 13, 21}, {11, 21, 19}, {11, 19, 9}, {11, 9, 6}, {11, 6, 13}, {16, 19, 26}, {16, 26, 18}, {16, 18, 8}, {16, 8, 9}, {16, 9, 19}, {10, 18, 20}, {10, 20, 12}, {10, 12, 5}, {10, 5, 8}, {10, 8, 18}, {3, 12, 14}, {3, 14, 7}, {3, 7, 2}, {3, 2, 5}, {3, 5, 12}, {4, 7, 15}, {4, 15, 13}, {4, 13, 6}, {4, 6, 2}, {4, 2, 7}}"#,
    classes_src: r#"{"Concave", "Deltahedron", "Equilateral", "Simple"}"#,
  },
  // The cube and its dual octahedron with their edges bisecting each other:
  // the unit cube (in its own vertex and face order), then the octahedron
  // scaled to the cube's midradius (edge `Sqrt[2]`, vertices on the axes).
  PolyhedronInfo {
    name: "CubeOctahedronCompound",
    vertex_count: 14,
    edge_count: 24,
    face_count: 14,
    volume: "Missing[\"NotApplicable\"]",
    surface_area: "6 + 4*Sqrt[3]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "1/Sqrt[2]",
    vertices_src: r#"{{-1/2, -1/2, -1/2}, {-1/2, -1/2, 1/2}, {-1/2, 1/2, -1/2}, {-1/2, 1/2, 1/2}, {1/2, -1/2, -1/2}, {1/2, -1/2, 1/2}, {1/2, 1/2, -1/2}, {1/2, 1/2, 1/2}, {-1, 0, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}, {0, -1, 0}, {1, 0, 0}}"#,
    faces_src: r#"{{8, 4, 2, 6}, {8, 6, 5, 7}, {8, 7, 3, 4}, {4, 3, 1, 2}, {1, 3, 7, 5}, {2, 1, 5, 6}, {12, 13, 14}, {12, 14, 10}, {12, 10, 9}, {12, 9, 13}, {13, 9, 11}, {13, 11, 14}, {11, 9, 10}, {14, 11, 10}}"#,
    classes_src: r#"{"Amphichiral", "Compound"}"#,
  },
  // The unit dodecahedron and its dual icosahedron with their edges
  // bisecting each other: the dodecahedron (in its own vertex and face
  // order), then the icosahedron scaled by `GoldenRatio` (to the
  // dodecahedron's midradius), its vertices over the dodecahedron's faces.
  PolyhedronInfo {
    name: "DodecahedronIcosahedronCompound",
    vertex_count: 32,
    edge_count: 60,
    face_count: 32,
    volume: "Missing[\"NotApplicable\"]",
    surface_area: "(5*Sqrt[3]*(3 + Sqrt[5]))/2 + 3*Sqrt[5*(5 + 2*Sqrt[5])]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "(3 + Sqrt[5])/4",
    vertices_src: r#"{{-Sqrt[1 + 2/Sqrt[5]], 0, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[1 + 2/Sqrt[5]], 0, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (-3 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 1, 0], (3 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (-1 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (1 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0], (-1 - Sqrt[5])/4, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0], (1 + Sqrt[5])/4, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {-1/2*Sqrt[1 + 2/Sqrt[5]], -1/2, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {-1/2*Sqrt[1 + 2/Sqrt[5]], 1/2, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[1/4 + 1/(2*Sqrt[5])], -1/2, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Sqrt[1/4 + 1/(2*Sqrt[5])], 1/2, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Sqrt[(5 + Sqrt[5])/10], 0, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0], (-1 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0], (1 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Root[1 - 5*#1^2 + 5*#1^4 & , 1, 0], 0, Sqrt[5/8 + 11/(8*Sqrt[5])]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0], (-1 - Sqrt[5])/4, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Root[1 - 20*#1^2 + 80*#1^4 & , 3, 0], (1 + Sqrt[5])/4, Root[1 - 100*#1^2 + 80*#1^4 & , 1, 0]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (-3 - Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {Sqrt[1/8 + 1/(8*Sqrt[5])], (3 + Sqrt[5])/4, Root[1 - 20*#1^2 + 80*#1^4 & , 2, 0]}, {0, 0, -1/2*Sqrt[5 + 2*Sqrt[5]]}, {0, 0, Sqrt[5 + 2*Sqrt[5]]/2}, {-Sqrt[1 + 2/Sqrt[5]], 0, -1/2*Sqrt[1 + 2/Sqrt[5]]}, {Sqrt[1 + 2/Sqrt[5]], 0, Sqrt[1 + 2/Sqrt[5]]/2}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (-1 - Sqrt[5])/4, -1/2*Sqrt[1 + 2/Sqrt[5]]}, {Sqrt[5/8 + 11/(8*Sqrt[5])], (1 + Sqrt[5])/4, -1/2*Sqrt[1 + 2/Sqrt[5]]}, {-Sqrt[5/8 + 11/(8*Sqrt[5])], (-1 - Sqrt[5])/4, Sqrt[1 + 2/Sqrt[5]]/2}, {-Sqrt[5/8 + 11/(8*Sqrt[5])], (1 + Sqrt[5])/4, Sqrt[1 + 2/Sqrt[5]]/2}, {-(1/Sqrt[10 - 2*Sqrt[5]]), (-3 - Sqrt[5])/4, -1/2*Sqrt[1 + 2/Sqrt[5]]}, {-(1/Sqrt[10 - 2*Sqrt[5]]), (3 + Sqrt[5])/4, -1/2*Sqrt[1 + 2/Sqrt[5]]}, {1/Sqrt[10 - 2*Sqrt[5]], (-3 - Sqrt[5])/4, Sqrt[1 + 2/Sqrt[5]]/2}, {1/Sqrt[10 - 2*Sqrt[5]], (3 + Sqrt[5])/4, Sqrt[1 + 2/Sqrt[5]]/2}}"#,
    faces_src: r#"{{15, 10, 9, 14, 1}, {2, 6, 12, 11, 5}, {5, 11, 7, 3, 19}, {11, 12, 8, 16, 7}, {12, 6, 20, 4, 8}, {6, 2, 13, 18, 20}, {2, 5, 19, 17, 13}, {4, 20, 18, 10, 15}, {18, 13, 17, 9, 10}, {17, 19, 3, 14, 9}, {3, 7, 16, 1, 14}, {16, 8, 4, 15, 1}, {22, 32, 28}, {22, 28, 27}, {22, 27, 31}, {22, 31, 24}, {22, 24, 32}, {25, 29, 21}, {26, 25, 21}, {30, 26, 21}, {23, 30, 21}, {29, 23, 21}, {32, 30, 28}, {28, 23, 27}, {27, 29, 31}, {31, 25, 24}, {24, 26, 32}, {25, 31, 29}, {26, 24, 25}, {30, 32, 26}, {23, 28, 30}, {29, 27, 23}}"#,
    classes_src: r#"{"Amphichiral", "Compound"}"#,
  },
  // The rhombic dodecahedron (in its own orientation) stretched by a unit
  // edge along its 4-fold z axis: the zonohedron of its four edge directions
  // and the unit z vector. Eight rhombi and four hexagons, all edges unit.
  PolyhedronInfo {
    name: "ElongatedDodecahedron",
    vertex_count: 18,
    edge_count: 28,
    face_count: 12,
    volume: "8/3 + 16/(3*Sqrt[3])",
    surface_area: "8*Sqrt[2/3] + 8*Sqrt[2]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "Missing[\"NotApplicable\"]",
    vertices_src: r#"{{-Sqrt[2/3], -Sqrt[2/3], -1/2}, {-Sqrt[2/3], -Sqrt[2/3], 1/2}, {-Sqrt[2/3], 0, -1/2 - 1/Sqrt[3]}, {-Sqrt[2/3], 0, 1/2 + 1/Sqrt[3]}, {-Sqrt[2/3], Sqrt[2/3], -1/2}, {-Sqrt[2/3], Sqrt[2/3], 1/2}, {0, -Sqrt[2/3], -1/2 - 1/Sqrt[3]}, {0, -Sqrt[2/3], 1/2 + 1/Sqrt[3]}, {0, 0, -1/2 - 2/Sqrt[3]}, {0, 0, 1/2 + 2/Sqrt[3]}, {0, Sqrt[2/3], -1/2 - 1/Sqrt[3]}, {0, Sqrt[2/3], 1/2 + 1/Sqrt[3]}, {Sqrt[2/3], -Sqrt[2/3], -1/2}, {Sqrt[2/3], -Sqrt[2/3], 1/2}, {Sqrt[2/3], 0, -1/2 - 1/Sqrt[3]}, {Sqrt[2/3], 0, 1/2 + 1/Sqrt[3]}, {Sqrt[2/3], Sqrt[2/3], -1/2}, {Sqrt[2/3], Sqrt[2/3], 1/2}}"#,
    faces_src: r#"{{11, 5, 6, 12, 18, 17}, {2, 1, 7, 13, 14, 8}, {9, 11, 17, 15}, {4, 2, 8, 10}, {7, 9, 15, 13}, {6, 4, 10, 12}, {14, 16, 10, 8}, {11, 9, 3, 5}, {16, 18, 12, 10}, {9, 7, 1, 3}, {14, 13, 15, 17, 18, 16}, {3, 1, 2, 4, 6, 5}}"#,
    classes_src: r#"{"Convex", "Equilateral", "SpaceFilling", "Zonohedron"}"#,
  },
  // The zonohedron of the ten unit vectors along the 3-fold axes (the
  // dodecahedron's vertex directions), in the orientation whose coordinate
  // axes are 2-fold axes: 60 wide and 30 narrow rhombi, all edges unit.
  PolyhedronInfo {
    name: "RhombicEnneacontahedron",
    vertex_count: 92,
    edge_count: 180,
    face_count: 90,
    volume: "(140*Sqrt[3] + 80*Sqrt[15])/9",
    surface_area: "20 + 40*Sqrt[2]",
    circumradius: "Missing[\"NotApplicable\"]",
    inradius: "Missing[\"NotApplicable\"]",
    midradius: "Missing[\"NotApplicable\"]",
    vertices_src: r#"{{(-1/3*Sqrt[15] - 2/3*Sqrt[3]), (-1/6*Sqrt[15] + (1/6)*Sqrt[3]), 0}, {(-1/3*Sqrt[15] - 2/3*Sqrt[3]), 0, (-1/6*Sqrt[15] - 1/6*Sqrt[3])}, {(-1/3*Sqrt[15] - 2/3*Sqrt[3]), 0, ((1/6)*Sqrt[3] + (1/6)*Sqrt[15])}, {(-1/3*Sqrt[15] - 2/3*Sqrt[3]), (-1/6*Sqrt[3] + (1/6)*Sqrt[15]), 0}, {(-5/6*Sqrt[3] - 1/6*Sqrt[15]), -1/3*Sqrt[15], 0}, {(-5/6*Sqrt[3] - 1/6*Sqrt[15]), (-1/6*Sqrt[15] - 1/6*Sqrt[3]), (-1/6*Sqrt[15] - 1/6*Sqrt[3])}, {(-5/6*Sqrt[3] - 1/6*Sqrt[15]), (-1/6*Sqrt[15] - 1/6*Sqrt[3]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15])}, {(-5/6*Sqrt[3] - 1/6*Sqrt[15]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), (-1/6*Sqrt[15] - 1/6*Sqrt[3])}, {(-5/6*Sqrt[3] - 1/6*Sqrt[15]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15])}, {(-5/6*Sqrt[3] - 1/6*Sqrt[15]), (1/3)*Sqrt[15], 0}, {(-1/3*Sqrt[15] - 1/3*Sqrt[3]), -1/3*Sqrt[3], (-1/2*Sqrt[3] - 1/6*Sqrt[15])}, {(-1/3*Sqrt[15] - 1/3*Sqrt[3]), -1/3*Sqrt[3], ((1/6)*Sqrt[15] + (1/2)*Sqrt[3])}, {(-1/3*Sqrt[15] - 1/3*Sqrt[3]), (1/3)*Sqrt[3], (-1/2*Sqrt[3] - 1/6*Sqrt[15])}, {(-1/3*Sqrt[15] - 1/3*Sqrt[3]), (1/3)*Sqrt[3], ((1/6)*Sqrt[15] + (1/2)*Sqrt[3])}, {(-1/2*Sqrt[3] - 1/6*Sqrt[15]), (-1/3*Sqrt[15] - 1/3*Sqrt[3]), -1/3*Sqrt[3]}, {(-1/2*Sqrt[3] - 1/6*Sqrt[15]), (-1/3*Sqrt[15] - 1/3*Sqrt[3]), (1/3)*Sqrt[3]}, {(-1/2*Sqrt[3] - 1/6*Sqrt[15]), (-1/2*Sqrt[3] - 1/6*Sqrt[15]), (-1/2*Sqrt[3] - 1/6*Sqrt[15])}, {(-1/2*Sqrt[3] - 1/6*Sqrt[15]), (-1/2*Sqrt[3] - 1/6*Sqrt[15]), ((1/6)*Sqrt[15] + (1/2)*Sqrt[3])}, {(-1/2*Sqrt[3] - 1/6*Sqrt[15]), ((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), (-1/2*Sqrt[3] - 1/6*Sqrt[15])}, {(-1/2*Sqrt[3] - 1/6*Sqrt[15]), ((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), ((1/6)*Sqrt[15] + (1/2)*Sqrt[3])}, {(-1/2*Sqrt[3] - 1/6*Sqrt[15]), ((1/3)*Sqrt[3] + (1/3)*Sqrt[15]), -1/3*Sqrt[3]}, {(-1/2*Sqrt[3] - 1/6*Sqrt[15]), ((1/3)*Sqrt[3] + (1/3)*Sqrt[15]), (1/3)*Sqrt[3]}, {-1/3*Sqrt[15], 0, (-5/6*Sqrt[3] - 1/6*Sqrt[15])}, {-1/3*Sqrt[15], 0, ((1/6)*Sqrt[15] + (5/6)*Sqrt[3])}, {(-1/6*Sqrt[15] - 1/6*Sqrt[3]), (-1/3*Sqrt[15] - 2/3*Sqrt[3]), 0}, {(-1/6*Sqrt[15] - 1/6*Sqrt[3]), (-5/6*Sqrt[3] - 1/6*Sqrt[15]), (-1/6*Sqrt[15] - 1/6*Sqrt[3])}, {(-1/6*Sqrt[15] - 1/6*Sqrt[3]), (-5/6*Sqrt[3] - 1/6*Sqrt[15]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15])}, {(-1/6*Sqrt[15] - 1/6*Sqrt[3]), (-1/6*Sqrt[15] - 1/6*Sqrt[3]), (-5/6*Sqrt[3] - 1/6*Sqrt[15])}, {(-1/6*Sqrt[15] - 1/6*Sqrt[3]), (-1/6*Sqrt[15] - 1/6*Sqrt[3]), ((1/6)*Sqrt[15] + (5/6)*Sqrt[3])}, {(-1/6*Sqrt[15] - 1/6*Sqrt[3]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), (-5/6*Sqrt[3] - 1/6*Sqrt[15])}, {(-1/6*Sqrt[15] - 1/6*Sqrt[3]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), ((1/6)*Sqrt[15] + (5/6)*Sqrt[3])}, {(-1/6*Sqrt[15] - 1/6*Sqrt[3]), ((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), (-1/6*Sqrt[15] - 1/6*Sqrt[3])}, {(-1/6*Sqrt[15] - 1/6*Sqrt[3]), ((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15])}, {(-1/6*Sqrt[15] - 1/6*Sqrt[3]), ((2/3)*Sqrt[3] + (1/3)*Sqrt[15]), 0}, {-1/3*Sqrt[3], (-1/2*Sqrt[3] - 1/6*Sqrt[15]), (-1/3*Sqrt[15] - 1/3*Sqrt[3])}, {-1/3*Sqrt[3], (-1/2*Sqrt[3] - 1/6*Sqrt[15]), ((1/3)*Sqrt[3] + (1/3)*Sqrt[15])}, {-1/3*Sqrt[3], ((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), (-1/3*Sqrt[15] - 1/3*Sqrt[3])}, {-1/3*Sqrt[3], ((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), ((1/3)*Sqrt[3] + (1/3)*Sqrt[15])}, {(-1/6*Sqrt[15] + (1/6)*Sqrt[3]), 0, (-1/3*Sqrt[15] - 2/3*Sqrt[3])}, {(-1/6*Sqrt[15] + (1/6)*Sqrt[3]), 0, ((2/3)*Sqrt[3] + (1/3)*Sqrt[15])}, {0, (-1/3*Sqrt[15] - 2/3*Sqrt[3]), (-1/6*Sqrt[15] + (1/6)*Sqrt[3])}, {0, (-1/3*Sqrt[15] - 2/3*Sqrt[3]), (-1/6*Sqrt[3] + (1/6)*Sqrt[15])}, {0, (-5/6*Sqrt[3] - 1/6*Sqrt[15]), -1/3*Sqrt[15]}, {0, (-5/6*Sqrt[3] - 1/6*Sqrt[15]), (1/3)*Sqrt[15]}, {0, (-1/6*Sqrt[15] - 1/6*Sqrt[3]), (-1/3*Sqrt[15] - 2/3*Sqrt[3])}, {0, (-1/6*Sqrt[15] - 1/6*Sqrt[3]), ((2/3)*Sqrt[3] + (1/3)*Sqrt[15])}, {0, ((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), (-1/3*Sqrt[15] - 2/3*Sqrt[3])}, {0, ((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), ((2/3)*Sqrt[3] + (1/3)*Sqrt[15])}, {0, ((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), -1/3*Sqrt[15]}, {0, ((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), (1/3)*Sqrt[15]}, {0, ((2/3)*Sqrt[3] + (1/3)*Sqrt[15]), (-1/6*Sqrt[15] + (1/6)*Sqrt[3])}, {0, ((2/3)*Sqrt[3] + (1/3)*Sqrt[15]), (-1/6*Sqrt[3] + (1/6)*Sqrt[15])}, {(-1/6*Sqrt[3] + (1/6)*Sqrt[15]), 0, (-1/3*Sqrt[15] - 2/3*Sqrt[3])}, {(-1/6*Sqrt[3] + (1/6)*Sqrt[15]), 0, ((2/3)*Sqrt[3] + (1/3)*Sqrt[15])}, {(1/3)*Sqrt[3], (-1/2*Sqrt[3] - 1/6*Sqrt[15]), (-1/3*Sqrt[15] - 1/3*Sqrt[3])}, {(1/3)*Sqrt[3], (-1/2*Sqrt[3] - 1/6*Sqrt[15]), ((1/3)*Sqrt[3] + (1/3)*Sqrt[15])}, {(1/3)*Sqrt[3], ((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), (-1/3*Sqrt[15] - 1/3*Sqrt[3])}, {(1/3)*Sqrt[3], ((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), ((1/3)*Sqrt[3] + (1/3)*Sqrt[15])}, {((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), (-1/3*Sqrt[15] - 2/3*Sqrt[3]), 0}, {((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), (-5/6*Sqrt[3] - 1/6*Sqrt[15]), (-1/6*Sqrt[15] - 1/6*Sqrt[3])}, {((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), (-5/6*Sqrt[3] - 1/6*Sqrt[15]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15])}, {((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), (-1/6*Sqrt[15] - 1/6*Sqrt[3]), (-5/6*Sqrt[3] - 1/6*Sqrt[15])}, {((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), (-1/6*Sqrt[15] - 1/6*Sqrt[3]), ((1/6)*Sqrt[15] + (5/6)*Sqrt[3])}, {((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), (-5/6*Sqrt[3] - 1/6*Sqrt[15])}, {((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), ((1/6)*Sqrt[15] + (5/6)*Sqrt[3])}, {((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), ((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), (-1/6*Sqrt[15] - 1/6*Sqrt[3])}, {((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), ((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15])}, {((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), ((2/3)*Sqrt[3] + (1/3)*Sqrt[15]), 0}, {(1/3)*Sqrt[15], 0, (-5/6*Sqrt[3] - 1/6*Sqrt[15])}, {(1/3)*Sqrt[15], 0, ((1/6)*Sqrt[15] + (5/6)*Sqrt[3])}, {((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), (-1/3*Sqrt[15] - 1/3*Sqrt[3]), -1/3*Sqrt[3]}, {((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), (-1/3*Sqrt[15] - 1/3*Sqrt[3]), (1/3)*Sqrt[3]}, {((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), (-1/2*Sqrt[3] - 1/6*Sqrt[15]), (-1/2*Sqrt[3] - 1/6*Sqrt[15])}, {((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), (-1/2*Sqrt[3] - 1/6*Sqrt[15]), ((1/6)*Sqrt[15] + (1/2)*Sqrt[3])}, {((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), ((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), (-1/2*Sqrt[3] - 1/6*Sqrt[15])}, {((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), ((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), ((1/6)*Sqrt[15] + (1/2)*Sqrt[3])}, {((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), ((1/3)*Sqrt[3] + (1/3)*Sqrt[15]), -1/3*Sqrt[3]}, {((1/6)*Sqrt[15] + (1/2)*Sqrt[3]), ((1/3)*Sqrt[3] + (1/3)*Sqrt[15]), (1/3)*Sqrt[3]}, {((1/3)*Sqrt[3] + (1/3)*Sqrt[15]), -1/3*Sqrt[3], (-1/2*Sqrt[3] - 1/6*Sqrt[15])}, {((1/3)*Sqrt[3] + (1/3)*Sqrt[15]), -1/3*Sqrt[3], ((1/6)*Sqrt[15] + (1/2)*Sqrt[3])}, {((1/3)*Sqrt[3] + (1/3)*Sqrt[15]), (1/3)*Sqrt[3], (-1/2*Sqrt[3] - 1/6*Sqrt[15])}, {((1/3)*Sqrt[3] + (1/3)*Sqrt[15]), (1/3)*Sqrt[3], ((1/6)*Sqrt[15] + (1/2)*Sqrt[3])}, {((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), -1/3*Sqrt[15], 0}, {((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), (-1/6*Sqrt[15] - 1/6*Sqrt[3]), (-1/6*Sqrt[15] - 1/6*Sqrt[3])}, {((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), (-1/6*Sqrt[15] - 1/6*Sqrt[3]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15])}, {((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), (-1/6*Sqrt[15] - 1/6*Sqrt[3])}, {((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15]), ((1/6)*Sqrt[3] + (1/6)*Sqrt[15])}, {((1/6)*Sqrt[15] + (5/6)*Sqrt[3]), (1/3)*Sqrt[15], 0}, {((2/3)*Sqrt[3] + (1/3)*Sqrt[15]), (-1/6*Sqrt[15] + (1/6)*Sqrt[3]), 0}, {((2/3)*Sqrt[3] + (1/3)*Sqrt[15]), 0, (-1/6*Sqrt[15] - 1/6*Sqrt[3])}, {((2/3)*Sqrt[3] + (1/3)*Sqrt[15]), 0, ((1/6)*Sqrt[3] + (1/6)*Sqrt[15])}, {((2/3)*Sqrt[3] + (1/3)*Sqrt[15]), (-1/6*Sqrt[3] + (1/6)*Sqrt[15]), 0}}"#,
    faces_src: r#"{{59, 71, 83, 72}, {21, 10, 22, 34}, {79, 69, 81, 90}, {3, 12, 24, 14}, {47, 37, 49, 57}, {36, 44, 56, 46}, {74, 61, 59, 72}, {19, 21, 34, 32}, {71, 73, 84, 83}, {22, 10, 9, 20}, {73, 79, 90, 84}, {20, 9, 3, 14}, {81, 69, 64, 75}, {12, 18, 29, 24}, {75, 64, 47, 57}, {18, 36, 46, 29}, {56, 44, 61, 74}, {37, 19, 32, 49}, {38, 48, 58, 50}, {43, 35, 45, 55}, {70, 80, 91, 82}, {11, 2, 13, 23}, {85, 74, 72, 83}, {8, 10, 21, 19}, {59, 60, 73, 71}, {34, 22, 20, 33}, {91, 80, 74, 85}, {2, 8, 19, 13}, {65, 70, 82, 76}, {28, 17, 11, 23}, {60, 43, 55, 73}, {33, 20, 38, 50}, {48, 65, 76, 58}, {45, 35, 17, 28}, {77, 68, 78, 88}, {5, 15, 25, 16}, {86, 75, 77, 88}, {7, 5, 16, 18}, {68, 67, 76, 78}, {25, 15, 17, 26}, {62, 69, 79, 73}, {31, 20, 14, 24}, {90, 81, 75, 86}, {3, 7, 18, 12}, {45, 62, 73, 55}, {48, 38, 20, 31}, {67, 50, 58, 76}, {26, 17, 35, 43}, {68, 77, 75, 66}, {25, 27, 18, 16}, {87, 88, 78, 76}, {6, 17, 15, 5}, {63, 74, 80, 70}, {30, 23, 13, 19}, {91, 87, 76, 82}, {2, 11, 17, 6}, {66, 75, 57, 49}, {27, 44, 36, 18}, {46, 56, 74, 63}, {47, 30, 19, 37}, {89, 90, 92, 91}, {2, 1, 3, 4}, {83, 89, 91, 85}, {10, 8, 2, 4}, {90, 86, 88, 92}, {3, 1, 5, 7}, {66, 49, 51, 68}, {25, 42, 44, 27}, {42, 59, 61, 44}, {49, 32, 34, 51}, {90, 89, 83, 84}, {3, 9, 10, 4}, {88, 87, 91, 92}, {5, 1, 2, 6}, {59, 41, 43, 60}, {33, 50, 52, 34}, {50, 67, 68, 52}, {41, 25, 26, 43}, {40, 46, 54, 48}, {45, 39, 47, 53}, {69, 62, 45, 53}, {24, 40, 48, 31}, {46, 63, 70, 54}, {47, 39, 23, 30}, {47, 64, 69, 53}, {46, 40, 24, 29}, {70, 65, 48, 54}, {23, 39, 45, 28}, {51, 34, 52, 68}, {25, 41, 59, 42}}"#,
    classes_src: r#"{"Convex", "Equilateral", "Zonohedron"}"#,
  },
];

include!("polyhedron_data_generated.rs");

/// Alternative orientations a solid can be requested in, as
/// `PolyhedronData[{name, axis}, …]`: the base solid turned so that one of
/// its `axis` symmetry axes (`"C3"`, …) is the z axis. Each entry lists the
/// base solid, the axis label and the turned vertices, in the base solid's
/// vertex order, so its faces, edges and metric properties carry over.
static ORIENTATIONS: &[(&str, &str, &str)] = &[
  // A vertex on the +z axis (the dodecahedron's 3-fold axes pass through
  // opposite vertices), the rest in the base dodecahedron's order. The
  // coordinates are wolframscript's own nested-radical forms (one is a
  // `Root`), not the denested surds, so they print identically.
  (
    "Dodecahedron",
    "C3",
    r#"{{0, 0, Sqrt[9/8 + (3*Sqrt[5])/8]}, {0, 0, -1/2*Sqrt[(3*(3 + Sqrt[5]))/2]}, {Sqrt[1/8 - Sqrt[5]/24], (-3 - Sqrt[5])/4, Sqrt[1/8 + Sqrt[5]/24]}, {Sqrt[1/8 - Sqrt[5]/24], (3 + Sqrt[5])/4, Sqrt[1/8 + Sqrt[5]/24]}, {Sqrt[1/8 + Sqrt[5]/24], (-1 - Sqrt[5])/4, -1/2*Sqrt[(5*(3 + Sqrt[5]))/6]}, {Sqrt[1/8 + Sqrt[5]/24], (1 + Sqrt[5])/4, -1/2*Sqrt[(5*(3 + Sqrt[5]))/6]}, {Sqrt[5/8 + (5*Sqrt[5])/24], (-1 - Sqrt[5])/4, Sqrt[1/8 + Sqrt[5]/24]}, {Sqrt[5/8 + (5*Sqrt[5])/24], (1 + Sqrt[5])/4, Sqrt[1/8 + Sqrt[5]/24]}, {-Sqrt[3/4 + Sqrt[5]/3], -1/2, Sqrt[1/8 + Sqrt[5]/24]}, {-Sqrt[3/4 + Sqrt[5]/3], 1/2, Sqrt[1/8 + Sqrt[5]/24]}, {Sqrt[3/4 + Sqrt[5]/3], -1/2, -1/2*Sqrt[(3 + Sqrt[5])/6]}, {Sqrt[3/4 + Sqrt[5]/3], 1/2, -1/2*Sqrt[(3 + Sqrt[5])/6]}, {-Sqrt[(3 + Sqrt[5])/6], 0, -1/2*Sqrt[(5*(3 + Sqrt[5]))/6]}, {-1/2*Sqrt[(3 + Sqrt[5])/6], (-1 - Sqrt[5])/4, Sqrt[5/8 + (5*Sqrt[5])/24]}, {-1/2*Sqrt[(3 + Sqrt[5])/6], (1 + Sqrt[5])/4, Sqrt[5/8 + (5*Sqrt[5])/24]}, {Sqrt[(3 + Sqrt[5])/6], 0, Sqrt[5/8 + (5*Sqrt[5])/24]}, {-1/2*Sqrt[(5*(3 + Sqrt[5]))/6], (-1 - Sqrt[5])/4, -1/2*Sqrt[(3 + Sqrt[5])/6]}, {-1/2*Sqrt[(5*(3 + Sqrt[5]))/6], (1 + Sqrt[5])/4, -1/2*Sqrt[(3 + Sqrt[5])/6]}, {Root[1 - 36*#1^2 + 144*#1^4 & , 2, 0], (-3 - Sqrt[5])/4, -1/2*Sqrt[(3 + Sqrt[5])/6]}, {Root[1 - 36*#1^2 + 144*#1^4 & , 2, 0], (3 + Sqrt[5])/4, -1/2*Sqrt[(3 + Sqrt[5])/6]}}"#,
  ),
];

/// The solid `base` turned so that its `axis` symmetry axis is the z axis
/// (see `ORIENTATIONS`), sharing everything but the vertices with `base`.
fn find_oriented(base: &str, axis: &str) -> Option<&'static PolyhedronInfo> {
  static ORIENTED: std::sync::OnceLock<Vec<(&str, &str, PolyhedronInfo)>> =
    std::sync::OnceLock::new();
  ORIENTED
    .get_or_init(|| {
      ORIENTATIONS
        .iter()
        .filter_map(|&(name, label, vertices_src)| {
          let info = find_polyhedron(name)?;
          Some((
            name,
            label,
            PolyhedronInfo {
              vertices_src,
              ..info.clone()
            },
          ))
        })
        .collect()
    })
    .iter()
    .find(|(name, label, _)| {
      *label == axis && find_polyhedron(base).is_some_and(|b| b.name == *name)
    })
    .map(|(_, _, info)| info)
}

/// Every built-in solid: the hand-written table, then the generated one.
fn all_polyhedra() -> impl Iterator<Item = &'static PolyhedronInfo> {
  POLYHEDRA.iter().chain(GENERATED_POLYHEDRA.iter())
}

fn find_polyhedron(name: &str) -> Option<&'static PolyhedronInfo> {
  // "Hexahedron" is the standard alternative name for the cube.
  // "MathematicaSpikey" (the Mathematica/Wolfram|Alpha logo) is a rhombic
  // hexecontahedron: its 62 vertices are the 12+30+20 vertices of an
  // icosahedron, an icosidodecahedron and a dodecahedron, moved out to a
  // common radius per vertex class — exactly this solid's own construction.
  // "Spikey" is the short alias for the same solid.
  let name = match name {
    "Hexahedron" => "Cube",
    "MathematicaSpikey" | "Spikey" => "RhombicHexecontahedron",
    _ => name,
  };
  all_polyhedra().find(|p| p.name == name).or_else(|| {
    let (_, canonical) =
      GENERATED_ALIASES.iter().find(|(alias, _)| *alias == name)?;
    all_polyhedra().find(|p| p.name == *canonical)
  })
}

/// An entity as Wolfram names it: a string, or the specification list a
/// solid like `{"Pyramid", 4}` is stored under.
fn entity_expr(name: &str) -> Expr {
  if name.starts_with('{') {
    eval_wl(name).unwrap_or_else(|_| str_expr(name))
  } else {
    str_expr(name)
  }
}

/// Entity names in Wolfram's listing order: alphabetical, a specification
/// sorting by its words (`{"Dipyramid", 3}` among the D's)
/// and its number numerically (`{"Prism", 9}` before `{"Prism", 10}`).
fn sort_entity_names(names: &mut [&str]) {
  names.sort_by_key(|n| {
    let key = n.replace(['{', '}', '"'], "");
    match key.split_once(", ") {
      Some((words, num)) => {
        (words.to_string(), num.parse::<i64>().unwrap_or(i64::MAX))
      }
      None => (key, -1),
    }
  });
}

/// The exact unit-edge volume of a Platonic solid, as WL source.
pub fn unit_volume_src(name: &str) -> Option<&'static str> {
  // wolframscript prints the same icosahedral volume two ways: the entity
  // (`PolyhedronData["Icosahedron", "Volume"]`) through `GoldenRatio`, the
  // region (`Volume[Icosahedron[]]`) as a plain surd. It is the only solid
  // where the two forms disagree, so it is overridden here rather than by
  // carrying a second column across all twenty entries.
  if name == "Icosahedron" {
    return Some("(5*(3 + Sqrt[5]))/12");
  }
  find_polyhedron(name).map(|p| p.volume)
}

/// The exact unit-edge surface area of a Platonic solid, as WL source.
pub fn unit_surface_area_src(name: &str) -> Option<&'static str> {
  find_polyhedron(name).map(|p| p.surface_area)
}

/// Evaluate a polyhedron's exact vertex list to numeric `[x, y, z]` rows
/// (for rendering and for deriving the edge list).
fn numeric_vertices(
  info: &PolyhedronInfo,
) -> Result<Vec<[f64; 3]>, InterpreterError> {
  let evaluated = eval_wl(&format!("N[{}]", info.vertices_src))?;
  let Expr::List(rows) = &evaluated else {
    return Err(InterpreterError::EvaluationError(format!(
      "PolyhedronData: vertex data for {} did not evaluate to a list",
      info.name
    )));
  };
  let mut vertices = Vec::with_capacity(rows.len());
  for row in rows {
    let Expr::List(coords) = row else {
      return Err(InterpreterError::EvaluationError(format!(
        "PolyhedronData: vertex row for {} is not a coordinate triple",
        info.name
      )));
    };
    let mut point = [0.0; 3];
    for (slot, coord) in point.iter_mut().zip(coords.iter()) {
      *slot = match coord {
        Expr::Real(r) => *r,
        Expr::Integer(i) => *i as f64,
        _ => {
          return Err(InterpreterError::EvaluationError(format!(
            "PolyhedronData: vertex coordinate for {} is not numeric",
            info.name
          )));
        }
      };
    }
    vertices.push(point);
  }
  Ok(vertices)
}

/// The edges of a polyhedron as 1-based vertex index pairs, in canonical
/// (lexicographic) order: every vertex pair at minimal (= edge) distance.
fn edge_indices(info: &PolyhedronInfo) -> Result<Expr, InterpreterError> {
  // Every edge borders two faces, so walking each face's rim and keeping
  // the distinct unordered pairs gives them all. Reading them off the
  // faces (rather than off the shortest vertex distances) is what makes
  // this right for solids whose edges are not all the same length — the
  // Catalan solids have two edge lengths, and only the short ones would
  // show up otherwise.
  let faces = numeric_faces(info)?;
  let mut pairs: Vec<(usize, usize)> = Vec::new();
  for face in &faces {
    for (k, &a) in face.iter().enumerate() {
      let b = face[(k + 1) % face.len()];
      let pair = if a <= b { (a, b) } else { (b, a) };
      if !pairs.contains(&pair) {
        pairs.push(pair);
      }
    }
  }
  // Wolfram lists them sorted by the lower then the higher index.
  pairs.sort_unstable();
  Ok(Expr::List(
    pairs
      .into_iter()
      .map(|(a, b)| {
        Expr::List(
          vec![Expr::Integer(a as i128 + 1), Expr::Integer(b as i128 + 1)]
            .into(),
        )
      })
      .collect::<Vec<_>>()
      .into(),
  ))
}

/// `"Skeleton"` / `"SkeletonGraph"`: the vertex-edge graph of the solid,
/// with the vertices numbered like `"VertexCoordinates"`.
fn skeleton_graph(info: &PolyhedronInfo) -> Result<Expr, InterpreterError> {
  let edge_list = edge_indices(info)?;
  let Expr::List(edges) = &edge_list else {
    return Err(InterpreterError::EvaluationError(format!(
      "PolyhedronData: edge data for {} is not a list",
      info.name
    )));
  };
  let vertices = (1..=info.vertex_count)
    .map(Expr::Integer)
    .collect::<Vec<_>>();
  let edges = edges
    .iter()
    .map(|edge| match edge {
      Expr::List(ends) => call("UndirectedEdge", ends.to_vec()),
      other => other.clone(),
    })
    .collect::<Vec<_>>();
  crate::evaluator::evaluate_expr_to_expr(&call(
    "Graph",
    vec![Expr::List(vertices.into()), Expr::List(edges.into())],
  ))
}

/// `"SkeletonRules"`: the skeleton's edges as `i -> j` rules (lower vertex
/// index first, in `"EdgeIndices"` order), the form `GraphPlot` and
/// `GraphPlot3D` take.
fn skeleton_rules(info: &PolyhedronInfo) -> Result<Expr, InterpreterError> {
  let edge_list = edge_indices(info)?;
  let Expr::List(edges) = &edge_list else {
    return Err(InterpreterError::EvaluationError(format!(
      "PolyhedronData: edge data for {} is not a list",
      info.name
    )));
  };
  Ok(Expr::List(
    edges
      .iter()
      .map(|edge| match edge {
        Expr::List(ends) if ends.len() == 2 => Expr::Rule {
          pattern: Box::new(ends[0].clone()),
          replacement: Box::new(ends[1].clone()),
        },
        other => other.clone(),
      })
      .collect::<Vec<_>>()
      .into(),
  ))
}

/// `"NetGraph"`: the vertex-edge graph of the solid's planar net (see
/// `"NetCoordinates"` / `"NetFaceIndices"`), laid out at the net's 2D
/// vertex positions. Every side of every net face is an edge; sides two
/// faces share in the net (the fold lines) appear once.
fn net_graph(info: &PolyhedronInfo) -> Result<Expr, InterpreterError> {
  let coords = net_data(info, NetPart::Coordinates)?;
  let faces = net_data(info, NetPart::FaceIndices)?;
  let (Expr::List(points), Expr::List(rows)) = (&coords, &faces) else {
    return Err(InterpreterError::EvaluationError(format!(
      "PolyhedronData: net data for {} is not a list",
      info.name
    )));
  };
  let mut edges: Vec<(i128, i128)> = Vec::new();
  for row in rows {
    let Expr::List(face) = row else {
      continue;
    };
    let idx: Vec<i128> = face
      .iter()
      .filter_map(|v| match v {
        Expr::Integer(i) => Some(*i),
        _ => None,
      })
      .collect();
    for k in 0..idx.len() {
      let (a, b) = (idx[k], idx[(k + 1) % idx.len()]);
      edges.push((a.min(b), a.max(b)));
    }
  }
  edges.sort_unstable();
  edges.dedup();
  let vertices = (1..=points.len() as i128)
    .map(Expr::Integer)
    .collect::<Vec<_>>();
  let edges = edges
    .into_iter()
    .map(|(a, b)| {
      call("UndirectedEdge", vec![Expr::Integer(a), Expr::Integer(b)])
    })
    .collect::<Vec<_>>();
  crate::evaluator::evaluate_expr_to_expr(&call(
    "Graph",
    vec![
      Expr::List(vertices.into()),
      Expr::List(edges.into()),
      rule_expr(Expr::Identifier("VertexCoordinates".into()), coords.clone()),
    ],
  ))
}

/// `Sphere[{0, 0, 0}, r]` with the polyhedron's exact inradius: the sphere
/// inscribed in the (origin-centered) solid.
fn insphere(info: &PolyhedronInfo) -> Result<Expr, InterpreterError> {
  let center = Expr::List(
    vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(0)].into(),
  );
  let radius = eval_wl(info.inradius)?;
  Ok(call("Sphere", vec![center, radius]))
}

/// The faces of a polyhedron as 1-based vertex index lists, in Wolfram's
/// order and winding.
fn face_indices(info: &PolyhedronInfo) -> Result<Expr, InterpreterError> {
  eval_wl(info.faces_src)
}

/// `"FaceCountRules"`: `{n -> count, …}`, the number of faces with each
/// number of sides, one rule per distinct side count in ascending order.
fn face_count_rules(info: &PolyhedronInfo) -> Result<Expr, InterpreterError> {
  let faces = numeric_faces(info)?;
  let mut counts: Vec<(usize, i128)> = Vec::new();
  for face in &faces {
    let sides = face.len();
    match counts.iter_mut().find(|(n, _)| *n == sides) {
      Some((_, count)) => *count += 1,
      None => counts.push((sides, 1)),
    }
  }
  counts.sort_unstable_by_key(|(n, _)| *n);
  Ok(Expr::List(
    counts
      .into_iter()
      .map(|(n, count)| {
        rule_expr(Expr::Integer(n as i128), Expr::Integer(count))
      })
      .collect::<Vec<_>>()
      .into(),
  ))
}

/// `"Faces"`: the exact vertex coordinates with the faces as index lists,
/// as `GraphicsComplex[coords, Polygon[indices]]` — the form Wolfram
/// returns, so `data[[1]]` are the vertices and `data[[2, 1]]` the faces.
fn faces_complex(info: &PolyhedronInfo) -> Result<Expr, InterpreterError> {
  Ok(call(
    "GraphicsComplex",
    vec![
      eval_wl(info.vertices_src)?,
      call1("Polygon", face_indices(info)?),
    ],
  ))
}

/// `"Faces"`/`"Edges"` with the `"Polygon"`/`"Line"` form: one primitive
/// per index list with the indices replaced by their exact vertex
/// coordinates — the list `Normal` makes of the `GraphicsComplex` form.
fn explicit_primitives(
  info: &PolyhedronInfo,
  head: &str,
  index_lists: &Expr,
) -> Result<Expr, InterpreterError> {
  let vertices = eval_wl(info.vertices_src)?;
  let Expr::List(vertices) = &vertices else {
    return Err(InterpreterError::EvaluationError(
      "PolyhedronData: malformed vertex table".into(),
    ));
  };
  let Expr::List(lists) = index_lists else {
    return Err(InterpreterError::EvaluationError(
      "PolyhedronData: malformed index table".into(),
    ));
  };
  let vertex = |index: &Expr| -> Result<Expr, InterpreterError> {
    match index {
      Expr::Integer(i) if *i >= 1 && (*i as usize) <= vertices.len() => {
        Ok(vertices[*i as usize - 1].clone())
      }
      _ => Err(InterpreterError::EvaluationError(
        "PolyhedronData: vertex index out of range".into(),
      )),
    }
  };
  let primitives = lists
    .iter()
    .map(|list| match list {
      Expr::List(indices) => Ok(call1(
        head,
        Expr::List(
          indices
            .iter()
            .map(vertex)
            .collect::<Result<Vec<_>, _>>()?
            .into(),
        ),
      )),
      _ => Err(InterpreterError::EvaluationError(
        "PolyhedronData: malformed index table".into(),
      )),
    })
    .collect::<Result<Vec<_>, _>>()?;
  Ok(Expr::List(primitives.into()))
}

/// `"NetFaces"`: a planar net of the solid — its predefined net (see
/// `predefined_net`) when it has one, otherwise the faces unfolded into the
/// plane along a breadth-first spanning tree of the face adjacency graph,
/// as `GraphicsComplex[points, Polygon[faces]]` over 2D points (faces share
/// the points of the edges the unfolding keeps joined).
fn net_faces(info: &PolyhedronInfo) -> Result<Expr, InterpreterError> {
  if let Some((coords, faces)) = predefined_net(info.name) {
    return Ok(call(
      "GraphicsComplex",
      vec![eval_wl(coords)?, call1("Polygon", eval_wl(faces)?)],
    ));
  }
  let vertices = numeric_vertices(info)?;
  let faces = numeric_faces(info)?;
  let sub = |a: &[f64], b: &[f64]| -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
  };
  let dot =
    |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };

  // Place `face` given the 2D images `pa`, `pb` of its edge (a, b) and a
  // 2D point `away` on the side of the edge the face must not occupy.
  let place = |face: &[usize],
               a: usize,
               b: usize,
               pa: [f64; 2],
               pb: [f64; 2],
               away: [f64; 2]|
   -> Vec<[f64; 2]> {
    let e = sub(&vertices[b], &vertices[a]);
    let len = dot(&e, &e).sqrt();
    let u3: Vec<f64> = e.iter().map(|c| c / len).collect();
    let u2 = [(pb[0] - pa[0]) / len, (pb[1] - pa[1]) / len];
    let mut n2 = [-u2[1], u2[0]];
    if (away[0] - pa[0]) * n2[0] + (away[1] - pa[1]) * n2[1] > 0.0 {
      n2 = [-n2[0], -n2[1]];
    }
    // The in-plane unit direction perpendicular to the edge, pointing to
    // the face's centroid. Measuring each vertex along it with its sign
    // (rather than taking the distance from the edge line) keeps
    // non-convex faces such as pentagrams, whose vertices lie on both
    // sides of an edge, intact.
    let k = face.len() as f64;
    let to_center: Vec<f64> = (0..3)
      .map(|i| {
        face.iter().map(|&v| vertices[v][i]).sum::<f64>() / k - vertices[a][i]
      })
      .collect();
    let c_along = dot(&to_center, &u3);
    let p3: Vec<f64> = to_center
      .iter()
      .zip(&u3)
      .map(|(c, u)| c - c_along * u)
      .collect();
    let p_len = dot(&p3, &p3).sqrt().max(f64::MIN_POSITIVE);
    let p3: Vec<f64> = p3.iter().map(|c| c / p_len).collect();
    face
      .iter()
      .map(|&v| {
        let d = sub(&vertices[v], &vertices[a]);
        let along = dot(&d, &u3);
        let perp = dot(&d, &p3);
        [
          pa[0] + along * u2[0] + perp * n2[0],
          pa[1] + along * u2[1] + perp * n2[1],
        ]
      })
      .collect()
  };

  if faces.is_empty() {
    return Ok(call(
      "GraphicsComplex",
      vec![
        Expr::List(Vec::new().into()),
        call1("Polygon", Expr::List(Vec::new().into())),
      ],
    ));
  }
  let mut placed: Vec<Option<Vec<[f64; 2]>>> = vec![None; faces.len()];
  let first = &faces[0];
  let (a0, b0) = (first[0], first[1]);
  let e0 = sub(&vertices[b0], &vertices[a0]);
  let len0 = dot(&e0, &e0).sqrt();
  placed[0] = Some(place(first, a0, b0, [0.0, 0.0], [len0, 0.0], [0.0, -1.0]));
  let mut queue = std::collections::VecDeque::from([0usize]);
  while let Some(fi) = queue.pop_front() {
    let face = faces[fi].clone();
    let pos = placed[fi].clone().unwrap();
    let n = pos.len() as f64;
    let centroid = [
      pos.iter().map(|p| p[0]).sum::<f64>() / n,
      pos.iter().map(|p| p[1]).sum::<f64>() / n,
    ];
    for k in 0..face.len() {
      let (a, b) = (face[k], face[(k + 1) % face.len()]);
      for (gi, g) in faces.iter().enumerate() {
        if placed[gi].is_some() {
          continue;
        }
        let shares = (0..g.len()).any(|m| {
          let (c, d) = (g[m], g[(m + 1) % g.len()]);
          (c == a && d == b) || (c == b && d == a)
        });
        if shares {
          placed[gi] =
            Some(place(g, a, b, pos[k], pos[(k + 1) % face.len()], centroid));
          queue.push_back(gi);
        }
      }
    }
  }

  // Faces joined along a kept edge share its two points, so the net is a
  // `GraphicsComplex` over the de-duplicated 2D points.
  let mut points: Vec<[f64; 2]> = Vec::new();
  let mut polygons: Vec<Expr> = Vec::new();
  for pts in placed.into_iter().flatten() {
    let indices: Vec<Expr> = pts
      .iter()
      .map(|p| {
        let found = points.iter().position(|q| {
          (q[0] - p[0]).abs() < 1e-9 && (q[1] - p[1]).abs() < 1e-9
        });
        let idx = found.unwrap_or_else(|| {
          points.push(*p);
          points.len() - 1
        });
        Expr::Integer(idx as i128 + 1)
      })
      .collect();
    polygons.push(Expr::List(indices.into()));
  }
  let coords: Vec<Expr> = points
    .iter()
    .map(|p| Expr::List(vec![Expr::Real(p[0]), Expr::Real(p[1])].into()))
    .collect();
  Ok(call(
    "GraphicsComplex",
    vec![
      Expr::List(coords.into()),
      call1("Polygon", Expr::List(polygons.into())),
    ],
  ))
}

/// A predefined planar net for solids whose net is a fixed layout rather
/// than a search result: the 2D vertex coordinates and the faces as
/// 1-based indices into them.
fn predefined_net(name: &str) -> Option<(&'static str, &'static str)> {
  match name {
    // 16 triangles in a strip of two rows of 8, flanked by a row of 4
    // triangles above and one below.
    "GyroelongatedSquareDipyramid" => Some((
      "{{0, Sqrt[3]}, {1/2, Sqrt[3]/2}, {1/2, (3*Sqrt[3])/2}, {1, 0}, \
        {1, Sqrt[3]}, {3/2, Sqrt[3]/2}, {3/2, (3*Sqrt[3])/2}, {2, 0}, \
        {2, Sqrt[3]}, {5/2, Sqrt[3]/2}, {5/2, (3*Sqrt[3])/2}, {3, 0}, \
        {3, Sqrt[3]}, {7/2, Sqrt[3]/2}, {7/2, (3*Sqrt[3])/2}, {4, 0}, \
        {4, Sqrt[3]}, {9/2, Sqrt[3]/2}}",
      "{{1, 2, 5}, {2, 6, 5}, {5, 6, 9}, {6, 10, 9}, {9, 10, 13}, \
        {10, 14, 13}, {13, 14, 17}, {14, 18, 17}, {1, 5, 3}, {5, 9, 7}, \
        {9, 13, 11}, {13, 17, 15}, {2, 4, 6}, {6, 8, 10}, {10, 12, 14}, \
        {14, 16, 18}}",
    )),
    // Two rosettes of a pentagon ringed by five more, the second turned
    // half a turn and joined to the first along one edge of two petals
    // (unit edges; the center of the first face is the origin). Each face
    // runs counterclockwise.
    "Dodecahedron" => Some((
      "{{1/4 + 1/4*Sqrt[5], -1/20*Sqrt[5]*Sqrt[10 - 2*Sqrt[5]]}, {1/2, \
        (1/8 + 3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-1/2, (1/8 + \
        3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-1/4 - 1/4*Sqrt[5], \
        -1/20*Sqrt[5]*Sqrt[10 - 2*Sqrt[5]]}, {0, (-1/4 - \
        1/20*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-1/4 - 1/4*Sqrt[5], (1/4 + \
        1/5*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {1/4 + 1/4*Sqrt[5], (1/4 + \
        1/5*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {0, (1/2 + \
        1/5*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {3/4 + 1/4*Sqrt[5], (3/8 + \
        3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {5/4 + 1/4*Sqrt[5], \
        -1/20*Sqrt[5]*Sqrt[10 - 2*Sqrt[5]]}, {1 + 1/2*Sqrt[5], (1/8 + \
        3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {1/2 + 1/2*Sqrt[5], (-1/4 - \
        1/20*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-1/4 + 1/4*Sqrt[5], (-3/8 - \
        7/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {3/4 + 1/4*Sqrt[5], (-3/8 - \
        7/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {1/4 - 1/4*Sqrt[5], (-3/8 - \
        7/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-1/2 - 1/2*Sqrt[5], (-1/4 - \
        1/20*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-3/4 - 1/4*Sqrt[5], (-3/8 - \
        7/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-5/4 - 1/4*Sqrt[5], \
        -1/20*Sqrt[5]*Sqrt[10 - 2*Sqrt[5]]}, {-3/4 - 1/4*Sqrt[5], (3/8 + \
        3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-1 - 1/2*Sqrt[5], (1/8 + \
        3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-2 - 1/2*Sqrt[5], (1/8 + \
        3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-7/4 - 3/4*Sqrt[5], \
        -1/20*Sqrt[5]*Sqrt[10 - 2*Sqrt[5]]}, {-3/2 - 1/2*Sqrt[5], (-1/4 - \
        1/20*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-2 - 1/2*Sqrt[5], (-1/8 - \
        7/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-11/4 - 3/4*Sqrt[5], \
        -1/20*Sqrt[5]*Sqrt[10 - 2*Sqrt[5]]}, {-5/2 - Sqrt[5], (-1/8 - \
        7/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-9/4 - 3/4*Sqrt[5], (-3/8 - \
        7/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-3 - Sqrt[5], (-1/4 - \
        1/20*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-5/2 - Sqrt[5], (1/8 + \
        3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-7/2 - Sqrt[5], (1/8 + \
        3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-13/4 - 5/4*Sqrt[5], \
        -1/20*Sqrt[5]*Sqrt[10 - 2*Sqrt[5]]}, {-11/4 - 5/4*Sqrt[5], (3/8 + \
        3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-9/4 - 3/4*Sqrt[5], (3/8 + \
        3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-2 - Sqrt[5], (1/2 + \
        1/5*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-3 - Sqrt[5], (1/2 + \
        1/5*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-5/2 - 1/2*Sqrt[5], (1/2 + \
        1/5*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-7/4 - 1/4*Sqrt[5], (3/8 + \
        3/40*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}, {-3/2 - 1/2*Sqrt[5], (1/2 + \
        1/5*Sqrt[5])*Sqrt[10 - 2*Sqrt[5]]}}",
      "{{1, 2, 3, 4, 5}, {6, 3, 2, 7, 8}, {9, 2, 1, 10, 11}, {12, 1, 5, \
        13, 14}, {15, 5, 4, 16, 17}, {18, 4, 3, 19, 20}, {20, 21, 22, 23, \
        18}, {24, 22, 25, 26, 27}, {28, 25, 29, 30, 31}, {32, 29, 33, 34, \
        35}, {36, 33, 21, 37, 38}, {29, 25, 22, 21, 33}}",
    )),
    // A zigzag strip of twelve unit rhombi: every three in a row share an
    // obtuse corner, alternately at the top and at the bottom of the
    // strip. Each face runs counterclockwise from its lowest point.
    "RhombicDodecahedron" => Some((
      "{{Sqrt[6]/9, (11*Sqrt[3])/9}, {0, (2*Sqrt[3])/3}, {Sqrt[6]/3, \
        Sqrt[3]/3}, {(4*Sqrt[6])/9, (8*Sqrt[3])/9}, {(4*Sqrt[6])/9, \
        (14*Sqrt[3])/9}, {(5*Sqrt[6])/9, Sqrt[3]/3}, {(7*Sqrt[6])/9, \
        (11*Sqrt[3])/9}, {(8*Sqrt[6])/9, 0}, {(8*Sqrt[6])/9, \
        (2*Sqrt[3])/3}, {Sqrt[6], (11*Sqrt[3])/9}, {(11*Sqrt[6])/9, \
        Sqrt[3]/3}, {(4*Sqrt[6])/3, (8*Sqrt[3])/9}, {(4*Sqrt[6])/3, \
        (14*Sqrt[3])/9}, {(13*Sqrt[6])/9, Sqrt[3]/3}, {(5*Sqrt[6])/3, \
        (11*Sqrt[3])/9}, {(16*Sqrt[6])/9, 0}, {(16*Sqrt[6])/9, \
        (2*Sqrt[3])/3}, {(17*Sqrt[6])/9, (11*Sqrt[3])/9}, {(19*Sqrt[6])/9, \
        Sqrt[3]/3}, {(20*Sqrt[6])/9, (8*Sqrt[3])/9}, {(20*Sqrt[6])/9, \
        (14*Sqrt[3])/9}, {(7*Sqrt[6])/3, Sqrt[3]/3}, {(23*Sqrt[6])/9, \
        (11*Sqrt[3])/9}, {(8*Sqrt[6])/3, 0}, {(8*Sqrt[6])/3, \
        (2*Sqrt[3])/3}, {3*Sqrt[6], Sqrt[3]/3}}",
      "{{3, 4, 1, 2}, {4, 7, 5, 1}, {6, 9, 7, 4}, {8, 11, 9, 6}, {11, 12, \
        10, 9}, {12, 15, 13, 10}, {14, 17, 15, 12}, {16, 19, 17, 14}, {19, \
        20, 18, 17}, {20, 23, 21, 18}, {22, 25, 23, 20}, {24, 26, 25, 22}}",
    )),
    _ => None,
  }
}

enum NetPart {
  Coordinates,
  FaceIndices,
}

/// `"NetCoordinates"` / `"NetFaceIndices"`: the vertices and faces of the
/// solid's planar net.
fn net_data(
  info: &PolyhedronInfo,
  part: NetPart,
) -> Result<Expr, InterpreterError> {
  if let Some((coords, faces)) = predefined_net(info.name) {
    return eval_wl(match part {
      NetPart::Coordinates => coords,
      NetPart::FaceIndices => faces,
    });
  }
  let net = net_faces(info)?;
  let Expr::FunctionCall { args, .. } = &net else {
    return Err(InterpreterError::EvaluationError(
      "PolyhedronData: net is not a GraphicsComplex".into(),
    ));
  };
  match (part, args.as_slice()) {
    (NetPart::Coordinates, [coords, _]) => Ok(coords.clone()),
    (NetPart::FaceIndices, [_, Expr::FunctionCall { args: poly, .. }]) => {
      Ok(poly[0].clone())
    }
    _ => Err(InterpreterError::EvaluationError(
      "PolyhedronData: net is not a GraphicsComplex".into(),
    )),
  }
}

/// The face index lists as plain `usize` rows, for rendering.
fn numeric_faces(
  info: &PolyhedronInfo,
) -> Result<Vec<Vec<usize>>, InterpreterError> {
  let evaluated = face_indices(info)?;
  let Expr::List(rows) = &evaluated else {
    return Err(InterpreterError::EvaluationError(format!(
      "PolyhedronData: face data for {} did not evaluate to a list",
      info.name
    )));
  };
  let mut faces = Vec::with_capacity(rows.len());
  for row in rows {
    let Expr::List(items) = row else {
      return Err(InterpreterError::EvaluationError(format!(
        "PolyhedronData: face row for {} is not a list",
        info.name
      )));
    };
    let mut face = Vec::with_capacity(items.len());
    for item in items {
      let Expr::Integer(idx) = item else {
        return Err(InterpreterError::EvaluationError(format!(
          "PolyhedronData: face index for {} is not an integer",
          info.name
        )));
      };
      face.push(*idx as usize - 1);
    }
    faces.push(face);
  }
  Ok(faces)
}

/// Build the Graphics3D expression for a polyhedron and evaluate it into
/// the rendered graphics object.
fn polyhedron_graphics(
  info: &PolyhedronInfo,
) -> Result<Expr, InterpreterError> {
  // The exact vertex coordinates, as wolframscript's picture holds them.
  let faces = numeric_faces(info)?;
  let points = if let Expr::List(points) = &eval_wl(info.vertices_src)? {
    points.to_vec()
  } else {
    let vertices = numeric_vertices(info)?;
    vertices
      .iter()
      .map(|v| {
        Expr::List(v.iter().map(|&c| Expr::Real(c)).collect::<Vec<_>>().into())
      })
      .collect()
  };
  let polygons: Vec<Expr> = faces
    .iter()
    .map(|face| {
      Expr::List(
        face
          .iter()
          .map(|&idx| Expr::Integer(idx as i128 + 1))
          .collect::<Vec<_>>()
          .into(),
      )
    })
    .collect();
  // Like Wolfram, one `GraphicsComplex` over the shared vertex list.
  let graphics = call1(
    "Graphics3D",
    call(
      "GraphicsComplex",
      vec![
        Expr::List(points.into()),
        call1("Polygon", Expr::List(polygons.into())),
      ],
    ),
  );
  crate::evaluator::evaluate_expr_to_expr(&graphics)
}

/// Dual pairs among the named solids (each pair listed once; the relation
/// is symmetric). The tetrahedron is self-dual.
static DUAL_PAIRS: &[(&str, &str)] = &[
  ("Tetrahedron", "Tetrahedron"),
  ("Cube", "Octahedron"),
  ("Dodecahedron", "Icosahedron"),
  ("GreatDodecahedron", "SmallStellatedDodecahedron"),
  ("GreatIcosahedron", "GreatStellatedDodecahedron"),
  ("Cuboctahedron", "RhombicDodecahedron"),
  ("GreatRhombicosidodecahedron", "DisdyakisTriacontahedron"),
  ("GreatRhombicuboctahedron", "DisdyakisDodecahedron"),
  ("Icosidodecahedron", "RhombicTriacontahedron"),
  ("SmallRhombicosidodecahedron", "DeltoidalHexecontahedron"),
  ("SmallRhombicuboctahedron", "DeltoidalIcositetrahedron"),
  ("SnubCube", "PentagonalIcositetrahedron"),
  ("SnubDodecahedron", "PentagonalHexecontahedron"),
  ("TruncatedCube", "SmallTriakisOctahedron"),
  ("TruncatedDodecahedron", "TriakisIcosahedron"),
  ("TruncatedIcosahedron", "PentakisDodecahedron"),
  ("TruncatedOctahedron", "TetrakisHexahedron"),
  ("TruncatedTetrahedron", "TriakisTetrahedron"),
];

/// `"Dual"`: the entity of the dual solid, or `Missing["NotAvailable"]`
/// when the dual is not a solid Woxi knows. Pyramids are self-dual, and the
/// n-gonal prisms and dipyramids and the antiprisms and trapezohedra are
/// dual to each other.
fn dual(info: &PolyhedronInfo) -> Expr {
  let name = info.name;
  if let Some(other) = DUAL_PAIRS.iter().find_map(|&(a, b)| {
    if a == name {
      Some(b)
    } else if b == name {
      Some(a)
    } else {
      None
    }
  }) {
    return entity_expr(other);
  }
  if let Expr::List(spec) = &entity_expr(name)
    && let [Expr::String(kind), n @ Expr::Integer(_)] = spec.as_slice()
  {
    let dual_kind = match kind.as_str() {
      "Pyramid" => Some("Pyramid"),
      "Prism" => Some("Dipyramid"),
      "Dipyramid" => Some("Prism"),
      "Antiprism" => Some("Trapezohedron"),
      "Trapezohedron" => Some("Antiprism"),
      _ => None,
    };
    // Only a family member Woxi knows the solid of: a dual it cannot
    // describe further would break every follow-up query.
    if let Some(k) = dual_kind
      && let Expr::Integer(m) = n
      && let Some(found) = find_polyhedron(&format!("{{\"{k}\", {m}}}"))
    {
      return entity_expr(found.name);
    }
  }
  missing("NotAvailable")
}

fn missing(reason: &str) -> Expr {
  call1("Missing", str_expr(reason))
}

/// `"SkeletonImage"`: a planar drawing of the vertex-edge graph. Convex
/// solids are drawn as a Schlegel diagram (the vertices projected through
/// a point just outside the largest face onto that face's plane), so no
/// two edges cross; any other solid falls back to a view down the z axis.
fn skeleton_image(info: &PolyhedronInfo) -> Result<Expr, InterpreterError> {
  let vertices = numeric_vertices(info)?;
  let faces = numeric_faces(info)?;
  let dot =
    |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  let points: Vec<[f64; 2]> = schlegel_points(&vertices, &faces, dot)
    .unwrap_or_else(|| vertices.iter().map(|v| [v[0], v[1]]).collect());
  let coords: Vec<Expr> = points
    .iter()
    .map(|p| Expr::List(vec![Expr::Real(p[0]), Expr::Real(p[1])].into()))
    .collect();
  let edges = edge_indices(info)?;
  let all_points = Expr::List(
    (1..=vertices.len() as i128)
      .map(Expr::Integer)
      .collect::<Vec<_>>()
      .into(),
  );
  let graphics = call1(
    "Graphics",
    call(
      "GraphicsComplex",
      vec![
        Expr::List(coords.into()),
        Expr::List(
          vec![
            call1("Line", edges),
            call1("PointSize", Expr::Real(0.03)),
            call1("Point", all_points),
          ]
          .into(),
        ),
      ],
    ),
  );
  crate::evaluator::evaluate_expr_to_expr(&graphics)
}

/// The Schlegel projection of a convex solid onto the plane of its largest
/// face, as 2D coordinates in that plane; `None` when some vertex lies
/// beyond that plane (the solid is not convex there).
fn schlegel_points(
  vertices: &[[f64; 3]],
  faces: &[Vec<usize>],
  dot: impl Fn(&[f64; 3], &[f64; 3]) -> f64,
) -> Option<Vec<[f64; 2]>> {
  let face = faces.iter().max_by_key(|f| f.len())?;
  let n = face.len() as f64;
  let mut c = [0.0; 3];
  for &i in face {
    for k in 0..3 {
      c[k] += vertices[i][k] / n;
    }
  }
  let d = dot(&c, &c).sqrt();
  if d < 1e-9 {
    return None;
  }
  let normal = [c[0] / d, c[1] / d, c[2] / d];
  if vertices.iter().any(|v| dot(v, &normal) > d + 1e-9) {
    return None;
  }
  // Viewpoint just outside the face, on its axis.
  let t = 0.25 * d;
  let eye = [
    c[0] + t * normal[0],
    c[1] + t * normal[1],
    c[2] + t * normal[2],
  ];
  // An orthonormal basis (u, w) of the face plane.
  let p0 = vertices[face[0]];
  let mut u = [p0[0] - c[0], p0[1] - c[1], p0[2] - c[2]];
  let lu = dot(&u, &u).sqrt();
  if lu < 1e-9 {
    return None;
  }
  u = [u[0] / lu, u[1] / lu, u[2] / lu];
  let w = [
    normal[1] * u[2] - normal[2] * u[1],
    normal[2] * u[0] - normal[0] * u[2],
    normal[0] * u[1] - normal[1] * u[0],
  ];
  vertices
    .iter()
    .map(|v| {
      let dir = [v[0] - eye[0], v[1] - eye[1], v[2] - eye[2]];
      let denom = dot(&dir, &normal);
      if denom > -1e-12 {
        return None;
      }
      let s = -t / denom;
      let x = [
        eye[0] + s * dir[0] - c[0],
        eye[1] + s * dir[1] - c[1],
        eye[2] + s * dir[2] - c[2],
      ];
      Some([dot(&x, &u), dot(&x, &w)])
    })
    .collect()
}

/// `"NetImage"`: the unfolded net (see `"NetFaces"`) drawn as filled
/// polygons with their edges outlined.
fn net_image(info: &PolyhedronInfo) -> Result<Expr, InterpreterError> {
  let net = net_faces(info)?;
  let graphics = call1(
    "Graphics",
    Expr::List(
      vec![
        call1("EdgeForm", call1("GrayLevel", Expr::Integer(0))),
        call(
          "RGBColor",
          vec![Expr::Real(1.0), Expr::Real(0.8), Expr::Real(0.4)],
        ),
        net,
      ]
      .into(),
    ),
  );
  crate::evaluator::evaluate_expr_to_expr(&graphics)
}

/// Evaluate a stored exact WL value.
fn eval_wl(src: &str) -> Result<Expr, InterpreterError> {
  // The sources are constant tables (coordinates, class lists, metrics), and
  // a lookup can scan all of them — an unknown entity checked every
  // polyhedron's class list, re-parsing each one, which cost ~30 ms per
  // call. Each source is parsed and evaluated once.
  thread_local! {
    static CACHE: std::cell::RefCell<std::collections::HashMap<String, Expr>> =
      std::cell::RefCell::new(std::collections::HashMap::new());
  }
  if let Some(hit) = CACHE.with(|c| c.borrow().get(src).cloned()) {
    return Ok(hit);
  }
  let parsed = crate::functions::string_ast::parse_program_to_expr(src)?;
  let value = crate::evaluator::evaluate_expr_to_expr(&parsed)?;
  CACHE.with(|c| c.borrow_mut().insert(src.to_string(), value.clone()));
  Ok(value)
}

/// The properties `PolyhedronData["Properties"]` lists. A property without
/// data here stays unevaluated.
static PROPERTIES: &[&str] = &[
  "AlternateNames",
  "AlternateStandardNames",
  "Amphichiral",
  "Antiprism",
  "Archimedean",
  "ArchimedeanDual",
  "BoundaryMeshRegion",
  "Canonical",
  "Centroid",
  "Chiral",
  "Circumcenter",
  "Circumdiameter",
  "Circumradius",
  "Circumsphere",
  "Classes",
  "Compound",
  "CompoundInterior",
  "Concave",
  "Convex",
  "ConvexHull",
  "CoordinateBounds",
  "DefaultOrientation",
  "DehnInvariant",
  "Deltahedron",
  "DihedralAngles",
  "Dipyramid",
  "Dual",
  "EdgeCount",
  "EdgeIndices",
  "EdgeLengths",
  "Entity",
  "Equilateral",
  "FaceCount",
  "FaceIndices",
  "GeneralizedDiameter",
  "Goldberg",
  "Graphics3D",
  "GraphicsComplex",
  "Hull",
  "Image",
  "ImplicitRegion",
  "Incenter",
  "InertiaTensor",
  "Information",
  "Inradius",
  "Insphere",
  "Isohedron",
  "Johnson",
  "KeplerPoinsot",
  "Lines",
  "MeanCylindricalRadius",
  "MeanInteriorLineSegmentLength",
  "MeanSphericalRadius",
  "MeanSquareCylindricalRadius",
  "MeanSquareSphericalRadius",
  "MeshRegion",
  "Midcenter",
  "Midradius",
  "Midsphere",
  "MultipieceNetCoordinates",
  "MultipieceNetFaceIndices",
  "MultipieceNetImage",
  "Name",
  "Names",
  "Net",
  "NetCount",
  "NotationRules",
  "Orientations",
  "Parallelohedron",
  "Platonic",
  "PlatonicDual",
  "Plesiohedron",
  "Points",
  "Polygons",
  "Polyhedra",
  "Polyhedron",
  "Prism",
  "Pyramid",
  "Quasiregular",
  "Region",
  "RegionFunction",
  "Rhombohedron",
  "Rigid",
  "Rupert",
  "SchlaefliSymbol",
  "SelfDual",
  "Shaky",
  "Simple",
  "Skeleton",
  "SpaceFilling",
  "StableFaces",
  "StandardName",
  "StandardNames",
  "Stellation",
  "StellationCount",
  "Stereohedron",
  "SurfaceArea",
  "SymmetryGroup",
  "Toroidal",
  "Trapezohedron",
  "Uniform",
  "UniformDual",
  "Unistable",
  "UnstableFaces",
  "VertexCoordinates",
  "VertexCount",
  "VertexSubsetHulls",
  "Volume",
  "WythoffSymbol",
  "Zalgaller",
  "Zonohedron",
];

/// Properties that are answered but not listed.
static UNLISTED_PROPERTIES: &[&str] = &[
  "Edges",
  "FaceCountRules",
  "Faces",
  "NetCoordinates",
  "NetFaceIndices",
  "NetFaces",
  "NetGraph",
  "NetImage",
  "SkeletonGraph",
  "SkeletonImage",
  "SkeletonRules",
];

fn is_property(name: &str) -> bool {
  PROPERTIES.contains(&name) || UNLISTED_PROPERTIES.contains(&name)
}

/// Classes the built-in solids belong to, returned (sorted, without
/// duplicates) by `PolyhedronData["Classes"]`. Derived from the entities
/// rather than listed separately, so the two can never drift apart.
fn classes() -> Result<Expr, InterpreterError> {
  let mut names: Vec<String> = Vec::new();
  for info in all_polyhedra() {
    let evaluated = eval_wl(info.classes_src)?;
    let Expr::List(items) = &evaluated else {
      continue;
    };
    for item in items {
      if let Expr::String(class) = item
        && !names.contains(class)
      {
        names.push(class.clone());
      }
    }
  }
  names.sort_unstable();
  Ok(Expr::List(
    names
      .into_iter()
      .map(Expr::String)
      .collect::<Vec<_>>()
      .into(),
  ))
}

/// Entities belonging to `class`, in Wolfram's order; `None` when no built-in
/// solid is in that class.
fn class_members(class: &str) -> Result<Option<Expr>, InterpreterError> {
  let mut names: Vec<&str> = Vec::new();
  for info in all_polyhedra() {
    if let Expr::List(items) = &eval_wl(info.classes_src)?
      && items
        .iter()
        .any(|i| matches!(i, Expr::String(c) if c == class))
    {
      names.push(info.name);
    }
  }
  if names.is_empty() {
    return Ok(None);
  }
  // A class lists its members alphabetically — except the Platonic solids,
  // which WL lists by their face count: `{"Tetrahedron", "Cube",
  // "Octahedron", "Dodecahedron", "Icosahedron"}`.
  sort_entity_names(&mut names);
  if class == "Platonic" {
    let faces = |n: &str| match n {
      "Tetrahedron" => 4,
      "Cube" => 6,
      "Octahedron" => 8,
      "Dodecahedron" => 12,
      "Icosahedron" => 20,
      _ => usize::MAX,
    };
    names.sort_by_key(|n| faces(n));
  }
  Ok(Some(string_list(&names)))
}

/// The least and greatest number of faces a query asks for.
fn face_count_range(count: &Expr) -> Option<(i128, i128)> {
  match count {
    Expr::Integer(n) => Some((*n, *n)),
    Expr::FunctionCall { name, args } if name == "Span" && args.len() == 2 => {
      let from = match &args[0] {
        Expr::Integer(n) => *n,
        _ => return None,
      };
      match &args[1] {
        Expr::Integer(n) => Some((from, *n)),
        Expr::Identifier(all) if all == "All" => Some((from, i128::MAX)),
        _ => None,
      }
    }
    _ => None,
  }
}

/// The "Name" property: the CamelCase entity name as lowercase words
/// ("GreatRhombicuboctahedron" -> "great rhombicuboctahedron").
fn display_name(name: &str) -> String {
  let mut out = String::new();
  for (i, c) in name.chars().enumerate() {
    if c.is_uppercase() && i > 0 {
      out.push(' ');
    }
    out.extend(c.to_lowercase());
  }
  out
}

/// Build a `List` of string entries.
fn string_list(items: &[&str]) -> Expr {
  Expr::List(items.iter().map(|s| entity_expr(s)).collect())
}

pub fn polyhedron_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("PolyhedronData", args));

  // `PolyhedronData[]` and `PolyhedronData[All]` — the list of known
  // entities (by name).
  let is_all = match args {
    [] => true,
    [Expr::Identifier(sym)] => sym == "All",
    _ => false,
  };
  if is_all {
    let mut names: Vec<&str> = all_polyhedra().map(|p| p.name).collect();
    sort_entity_names(&mut names);
    return Ok(string_list(&names));
  }

  // `PolyhedronData[n]` / `PolyhedronData[i;;j]`, optionally after a class:
  // the (known) solids with that many faces.
  let counted = match args {
    [count] => face_count_range(count).map(|range| (None, range)),
    [Expr::Identifier(all), count] if all == "All" => {
      face_count_range(count).map(|range| (None, range))
    }
    [Expr::String(class), count] if find_polyhedron(class).is_none() => {
      face_count_range(count).map(|range| (Some(class), range))
    }
    _ => None,
  };
  if let Some((class, (from, to))) = counted {
    let members = match class {
      None => Some(polyhedron_data_ast(&[])?),
      Some(class) => class_members(class)?,
    };
    if let Some(Expr::List(ref members)) = members {
      let mut kept = Vec::new();
      for member in members {
        if let Expr::Integer(n) =
          polyhedron_data_ast(&[member.clone(), entity_expr("FaceCount")])?
          && n >= from
          && n <= to
        {
          kept.push(member.clone());
        }
      }
      return Ok(Expr::List(kept.into()));
    }
  }

  // `PolyhedronData["Properties"]` / `PolyhedronData["Classes"]` — the
  // available property and class names. Handled before `find_polyhedron`
  // so these reserved strings aren't reported as unknown entities.
  if let Some(Expr::String(kind)) = args.first()
    && args.len() == 1
  {
    match kind.as_str() {
      "Properties" => return Ok(string_list(PROPERTIES)),
      "Classes" => return classes(),
      _ => {}
    }
    if find_polyhedron(kind).is_none()
      && let Some(members) = class_members(kind)?
    {
      return Ok(members);
    }
  }

  // `PolyhedronData[class, property]` maps the property over the class's
  // members, in the order `PolyhedronData[class]` lists them.
  if let [Expr::String(class), prop @ Expr::String(property)] = args
    && is_property(property)
    && find_polyhedron(class).is_none()
    && let Some(list) = class_members(class)?
    && let Expr::List(members) = &list
  {
    let values = members
      .iter()
      .map(|m| polyhedron_data_ast(&[m.clone(), prop.clone()]))
      .collect::<Result<Vec<_>, _>>()?;
    return Ok(Expr::List(values.into()));
  }

  let info = match args.first() {
    Some(Expr::List(spec)) => match spec.as_slice() {
      // The degenerate members of a family are the Platonic solids:
      // `{"Pyramid", 3}` the tetrahedron, `{"Prism", 4}` the cube and
      // `{"Dipyramid", 4}` and `{"Antiprism", 3}` the octahedron. The
      // others are generated entries stored under their specification.
      [Expr::String(kind), Expr::Integer(n)] => match (kind.as_str(), *n) {
        ("Pyramid", 3) => find_polyhedron("Tetrahedron"),
        ("Prism", 4) => find_polyhedron("Cube"),
        ("Dipyramid", 4) | ("Antiprism", 3) => find_polyhedron("Octahedron"),
        ("Johnson", n) => find_polyhedron(&format!("J{n}")),
        _ => find_polyhedron(&format!("{{\"{kind}\", {n}}}")),
      },
      // `{name, axis}`: the solid turned to put that symmetry axis on z.
      [Expr::String(name), Expr::String(axis)] => find_oriented(name, axis),
      _ => return unevaluated(),
    },
    Some(Expr::String(name)) => find_polyhedron(name),
    _ => None,
  };
  let Some(info) = info else {
    crate::emit_message(&crate::syntax::format_message_slots(
      "PolyhedronData::notent: {} is not a known entity, class or tag for \
       PolyhedronData. Use PolyhedronData[] for a list of entities.",
      &[&args[0]],
    ));
    // Wolfram emits the message but leaves the call unevaluated.
    return unevaluated();
  };
  let known = |e: &Expr| matches!(e, Expr::String(p) if is_property(p));
  match &args[1..] {
    [Expr::String(all)] if all == "Properties" => {
      return Ok(string_list(PROPERTIES));
    }
    [property] if !known(property) => {
      crate::emit_message(&crate::syntax::format_message_slots(
        "PolyhedronData::notprop: {} is not a known property or size \
         specification for PolyhedronData. Use \
         PolyhedronData[\"Properties\"] for a list of properties.",
        &[property],
      ));
      return unevaluated();
    }
    [property, annotation, ..]
      if !known(property) || !matches!(annotation, Expr::String(_)) =>
    {
      crate::emit_message(
        "PolyhedronData::notdef: Arguments provided do not correspond to a \
         valid PolyhedronData syntax.",
      );
      return unevaluated();
    }
    _ => {}
  }
  if let [_, Expr::String(property), Expr::String(annotation)] = args
    && !matches!(
      (property.as_str(), annotation.as_str()),
      ("Dual", "Name")
        | ("Faces", "FaceIndices" | "GraphicsComplex" | "Polygon")
        | ("Edges", "EdgeIndices" | "GraphicsComplex" | "Line")
        | (_, "Description")
    )
  {
    crate::emit_message(
      "PolyhedronData::notdef: Arguments provided do not correspond to a \
       valid PolyhedronData syntax.",
    );
    return unevaluated();
  }
  match args.len() {
    1 => polyhedron_graphics(info),
    2 => {
      let Expr::String(property) = &args[1] else {
        return unevaluated();
      };
      match property.as_str() {
        "Classes" => eval_wl(info.classes_src),
        // A class asks whether the solid is in it.
        class if class_members(class)?.is_some() => {
          let classes = eval_wl(info.classes_src)?;
          Ok(bool_expr(matches!(&classes, Expr::List(items)
            if items.iter().any(|c| matches!(c, Expr::String(c) if c == class)))))
        }
        "Name" => Ok(Expr::String(
          GENERATED_NAMES
            .iter()
            .find(|(spec, _)| *spec == info.name)
            .map_or_else(|| display_name(info.name), |(_, n)| n.to_string()),
        )),
        "StandardName" => Ok(entity_expr(info.name)),
        "VertexCount" => Ok(Expr::Integer(info.vertex_count)),
        "EdgeCount" => Ok(Expr::Integer(info.edge_count)),
        "FaceCount" => Ok(Expr::Integer(info.face_count)),
        "Volume" => eval_wl(info.volume),
        "SurfaceArea" => eval_wl(info.surface_area),
        "Circumradius" => eval_wl(info.circumradius),
        "Inradius" => eval_wl(info.inradius),
        "Midradius" => eval_wl(info.midradius),
        "VertexCoordinates" => eval_wl(info.vertices_src),
        // "Edges" is the same list of vertex-index pairs.
        "EdgeIndices" | "Edges" => edge_indices(info),
        "FaceCountRules" => face_count_rules(info),
        "FaceIndices" => face_indices(info),
        "Faces" => faces_complex(info),
        "NetFaces" => net_faces(info),
        "NetCoordinates" => net_data(info, NetPart::Coordinates),
        "NetFaceIndices" => net_data(info, NetPart::FaceIndices),
        "Insphere" => insphere(info),
        "Skeleton" | "SkeletonGraph" => skeleton_graph(info),
        "SkeletonRules" => skeleton_rules(info),
        "Dual" => Ok(dual(info)),
        "Image" => polyhedron_graphics(info),
        "SkeletonImage" => skeleton_image(info),
        "NetImage" => net_image(info),
        "NetGraph" => net_graph(info),
        _ => unevaluated(),
      }
    }
    // `PolyhedronData[name, "Dual", "Name"]`: the dual's standard entity
    // name (a `Missing[…]` when there is none).
    3 => match (&args[1], &args[2]) {
      (Expr::String(p), Expr::String(a)) if p == "Dual" && a == "Name" => {
        Ok(dual(info))
      }
      // The faces and edges in a chosen form: index lists, the
      // `GraphicsComplex`, or explicit `Polygon`/`Line` primitives.
      (Expr::String(p), Expr::String(a)) if p == "Faces" => match a.as_str() {
        "FaceIndices" => face_indices(info),
        "GraphicsComplex" => faces_complex(info),
        "Polygon" => explicit_primitives(info, "Polygon", &face_indices(info)?),
        _ => unevaluated(),
      },
      (Expr::String(p), Expr::String(a)) if p == "Edges" => match a.as_str() {
        "EdgeIndices" => edge_indices(info),
        "GraphicsComplex" => Ok(call(
          "GraphicsComplex",
          vec![
            eval_wl(info.vertices_src)?,
            call1("Line", edge_indices(info)?),
          ],
        )),
        "Line" => explicit_primitives(info, "Line", &edge_indices(info)?),
        _ => unevaluated(),
      },
      _ => unevaluated(),
    },
    _ => unevaluated(),
  }
}
