//! `FiniteGroupData` — the 32 three-dimensional crystallographic point
//! groups, `{"CrystallographicPointGroup", n}`, numbered as in the
//! International Tables (1 = C1 … 27 = D6h … 32 = Oh).
//!
//! Each group is described by its abstract structure, from which the
//! multiplication table and the Cayley graph follow:
//!
//! - a cyclic group lists the powers of its generator `r`;
//! - a dihedral group lists the rotations `r^a`, then the coset `s r^a`;
//! - the tetrahedral and octahedral rotation groups are the even and all
//!   permutations of four points in lexicographic order;
//! - a centrosymmetric group repeats its rotation part multiplied by the
//!   inversion.
//!
//! Element 1 is always the identity, and entry `(i, j)` of the table is
//! the product "element i, then element j".

use super::*;

const FAMILY: &str = "CrystallographicPointGroup";

/// The abstract structure of the rotation part of a point group.
#[derive(Clone, Copy)]
enum Core {
  /// Cyclic group of the given order.
  Cyclic(usize),
  /// Dihedral group with the given number of rotations (order `2n`).
  Dihedral(usize),
  /// Even permutations of four points (order 12).
  Alternating4,
  /// All permutations of four points (order 24).
  Symmetric4,
}

struct PointGroup {
  /// Schoenflies symbol in plain text.
  schoenflies: &'static str,
  crystal_system: &'static str,
  crystal_form: &'static str,
  symmetry_types: &'static [&'static str],
  core: Core,
  /// Whether the group is the direct product of `core` with a group of
  /// order two.
  doubled: bool,
}

const fn pg(
  schoenflies: &'static str,
  crystal_system: &'static str,
  crystal_form: &'static str,
  symmetry_types: &'static [&'static str],
  core: Core,
  doubled: bool,
) -> PointGroup {
  PointGroup {
    schoenflies,
    crystal_system,
    crystal_form,
    symmetry_types,
    core,
    doubled,
  }
}

const ENANTIOMORPHIC_POLAR: &[&str] = &["Enantiomorphic", "Polar"];
const ENANTIOMORPHIC: &[&str] = &["Enantiomorphic"];
const CENTROSYMMETRIC: &[&str] = &["Centrosymmetric"];
const POLAR: &[&str] = &["Polar"];
const NO_TYPE: &[&str] = &[];

use Core::{Alternating4, Cyclic, Dihedral, Symmetric4};

#[rustfmt::skip]
const POINT_GROUPS: [PointGroup; 32] = [
  pg("C1", "Triclinic", "triclinic pedial", ENANTIOMORPHIC_POLAR, Cyclic(1), false),
  pg("Ci", "Triclinic", "triclinic pinacoidal", CENTROSYMMETRIC, Cyclic(1), true),
  pg("C2", "Monoclinic", "monoclinic sphenoidal", ENANTIOMORPHIC_POLAR, Cyclic(2), false),
  pg("Cs", "Monoclinic", "monoclinic domatic", POLAR, Cyclic(2), false),
  pg("C2h", "Monoclinic", "monoclinic prismatic", CENTROSYMMETRIC, Cyclic(2), true),
  pg("D2", "Orthorhombic", "orthorhombic sphenoidal", ENANTIOMORPHIC, Dihedral(2), false),
  pg("C2v", "Orthorhombic", "orthorhombic pyramidal", POLAR, Dihedral(2), false),
  pg("D2h", "Orthorhombic", "orthorhombic bipyramidal", CENTROSYMMETRIC, Dihedral(2), true),
  pg("C4", "Tetragonal", "tetragonal pyramidal", ENANTIOMORPHIC_POLAR, Cyclic(4), false),
  pg("S4", "Tetragonal", "tetragonal disphenoidal", NO_TYPE, Cyclic(4), false),
  pg("C4h", "Tetragonal", "tetragonal dipyramidal", CENTROSYMMETRIC, Cyclic(4), true),
  pg("D4", "Tetragonal", "tetragonal trapezoidal", ENANTIOMORPHIC, Dihedral(4), false),
  pg("C4v", "Tetragonal", "ditetragonal pyramidal", POLAR, Dihedral(4), false),
  pg("D2d", "Tetragonal", "tetragonal scalenoidal", NO_TYPE, Dihedral(4), false),
  pg("D4h", "Tetragonal", "ditetragonal dipyramidal", CENTROSYMMETRIC, Dihedral(4), true),
  pg("C3", "Trigonal", "trigonal pyramidal", ENANTIOMORPHIC_POLAR, Cyclic(3), false),
  pg("S6", "Trigonal", "rhombohedral", CENTROSYMMETRIC, Cyclic(3), true),
  pg("D3", "Trigonal", "trigonal trapezoidal", ENANTIOMORPHIC, Dihedral(3), false),
  pg("C3v", "Trigonal", "ditrigonal pyramidal", POLAR, Dihedral(3), false),
  pg("D3d", "Trigonal", "ditrigonal scalahedral", CENTROSYMMETRIC, Dihedral(3), true),
  pg("C6", "Hexagonal", "hexagonal pyramidal", ENANTIOMORPHIC_POLAR, Cyclic(6), false),
  pg("C3h", "Hexagonal", "trigonal dipyramidal", NO_TYPE, Cyclic(6), false),
  pg("C6h", "Hexagonal", "hexagonal dipyramidal", CENTROSYMMETRIC, Cyclic(6), true),
  pg("D6", "Hexagonal", "hexagonal trapezoidal", ENANTIOMORPHIC, Dihedral(6), false),
  pg("C6v", "Hexagonal", "dihexagonal pyramidal", POLAR, Dihedral(6), false),
  pg("D3h", "Hexagonal", "ditrigonal dipyramidal", NO_TYPE, Dihedral(6), false),
  pg("D6h", "Hexagonal", "dihexagonal dipyramidal", CENTROSYMMETRIC, Dihedral(6), true),
  pg("T", "Cubic", "tetartoidal", ENANTIOMORPHIC, Alternating4, false),
  pg("Th", "Cubic", "diploidal", CENTROSYMMETRIC, Alternating4, true),
  pg("O", "Cubic", "gyroidal", ENANTIOMORPHIC, Symmetric4, false),
  pg("Td", "Cubic", "tetrahedral", NO_TYPE, Symmetric4, false),
  pg("Oh", "Cubic", "hexoctahedral", CENTROSYMMETRIC, Symmetric4, true),
];

/// The permutations of four points, in lexicographic order, optionally
/// only the even ones.
fn permutations_of_four(even_only: bool) -> Vec<[u8; 4]> {
  let mut out = Vec::new();
  for a in 0..4u8 {
    for b in 0..4u8 {
      for c in 0..4u8 {
        for d in 0..4u8 {
          let p = [a, b, c, d];
          let distinct = (0..4).all(|i| (0..i).all(|j| p[i] != p[j]));
          let inversions = (0..4)
            .flat_map(|i| (0..i).map(move |j| (j, i)))
            .filter(|&(j, i)| p[j] > p[i])
            .count();
          if distinct && (!even_only || inversions % 2 == 0) {
            out.push(p);
          }
        }
      }
    }
  }
  out
}

/// Multiplication table (0-based) and generators (0-based element
/// indices) of the rotation part.
fn core_table(core: Core) -> (Vec<Vec<usize>>, Vec<usize>) {
  match core {
    Cyclic(n) => {
      let table = (0..n)
        .map(|a| (0..n).map(|b| (a + b) % n).collect())
        .collect();
      (table, if n > 1 { vec![1] } else { vec![] })
    }
    Dihedral(n) => {
      // Element `f n + a` is `s^f r^a`, and `r^a s = s r^(-a)`.
      let order = 2 * n;
      let table = (0..order)
        .map(|x| {
          let (f1, a1) = (x / n, x % n);
          (0..order)
            .map(|y| {
              let (f2, a2) = (y / n, y % n);
              let a = if f2 == 1 { (n - a1) % n } else { a1 };
              ((f1 + f2) % 2) * n + (a + a2) % n
            })
            .collect()
        })
        .collect();
      (table, vec![1, n])
    }
    Alternating4 | Symmetric4 => {
      let even_only = matches!(core, Alternating4);
      let elements = permutations_of_four(even_only);
      let position = |p: &[u8; 4]| {
        elements
          .iter()
          .position(|q| q == p)
          .expect("permutations are closed under composition")
      };
      let table = elements
        .iter()
        .map(|p| {
          elements
            .iter()
            .map(|q| position(&[0, 1, 2, 3].map(|x: usize| q[p[x] as usize])))
            .collect()
        })
        .collect();
      // A three-cycle and a double transposition generate the even
      // permutations; the adjacent transpositions generate all of them.
      let generators: &[[u8; 4]] = if even_only {
        &[[1, 2, 0, 3], [1, 0, 3, 2]]
      } else {
        &[[1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]]
      };
      (table, generators.iter().map(position).collect())
    }
  }
}

/// Multiplication table (0-based) and generators of the whole group.
fn group_table(group: &PointGroup) -> (Vec<Vec<usize>>, Vec<usize>) {
  let (core, mut generators) = core_table(group.core);
  if !group.doubled {
    return (core, generators);
  }
  let n = core.len();
  let table = (0..2 * n)
    .map(|x| {
      (0..2 * n)
        .map(|y| ((x / n + y / n) % 2) * n + core[x % n][y % n])
        .collect()
    })
    .collect();
  generators.push(n);
  (table, generators)
}

fn standard_name(n: usize) -> Expr {
  Expr::List(
    vec![Expr::String(FAMILY.to_string()), Expr::Integer(n as i128)].into(),
  )
}

fn integer_list(values: impl Iterator<Item = usize>) -> Expr {
  Expr::List(
    values
      .map(|v| Expr::Integer(v as i128))
      .collect::<Vec<_>>()
      .into(),
  )
}

/// The Cayley graph: one directed edge per element and generator, the
/// edges of each generator in a color of their own.
fn cayley_graph(group: &PointGroup) -> Result<Expr, InterpreterError> {
  let (table, generators) = group_table(group);
  let products: Vec<Vec<usize>> = generators
    .iter()
    .map(|&g| table.iter().map(|row| row[g] + 1).collect())
    .collect();
  build_cayley_graph(table.len(), &products, &[])
}

/// The `Hue` directives wolframscript styles the Cayley-graph edges of the
/// first eleven generators with, in generator order (read off the
/// `EdgeStyle` of `CayleyGraph[AbelianGroup[ConstantArray[2, 11]]]`).
const CAYLEY_GENERATOR_HUES: [(f64, f64, f64); 11] = [
  (0.599116, 0.480955, 0.709798),
  (0.202127, 0.82, 0.62),
  (0.041225144751899624, 0.8, 0.88),
  (0.72, 0.48, 0.701351),
  (0.0819199, 0.867387, 0.772079),
  (0.565259, 0.534864, 0.782349),
  (0.105818, 0.83871, 0.880722),
  (0.89, 0.49, 0.647624),
  (0.170899, 1., 0.586483),
  (0.0284697, 0.767759, 0.915),
  (0.621701, 0.528444, 0.85),
];

/// The style of the Cayley-graph edges of the `k`-th generator (0-based),
/// a one-element directive list as in wolframscript: `{Hue[h, s, b]}`.
/// Past the eleventh generator the colors repeat.
fn cayley_generator_color(k: usize) -> Expr {
  let (h, s, b) = CAYLEY_GENERATOR_HUES[k % CAYLEY_GENERATOR_HUES.len()];
  Expr::List(
    vec![Expr::FunctionCall {
      name: "Hue".to_string(),
      args: vec![Expr::Real(h), Expr::Real(s), Expr::Real(b)].into(),
    }]
    .into(),
  )
}

/// The Cayley graph of a group with `order` elements, numbered 1..order.
/// `products[k][i - 1]` is the number of element i multiplied by
/// generator k. Vertex i gets an edge to `products[k][i - 1]` for each
/// generator k, listed element by element, and every edge is colored by
/// its generator. `options` are appended to the `Graph`, an explicit
/// `EdgeStyle` among them replacing the generator colors.
pub fn build_cayley_graph(
  order: usize,
  products: &[Vec<usize>],
  options: &[Expr],
) -> Result<Expr, InterpreterError> {
  let mut edges = Vec::with_capacity(order * products.len());
  let mut styles = Vec::with_capacity(order * products.len());
  let colors: Vec<Expr> =
    (0..products.len()).map(cayley_generator_color).collect();
  for i in 0..order {
    for (k, row) in products.iter().enumerate() {
      let edge = Expr::FunctionCall {
        name: "DirectedEdge".to_string(),
        args: vec![Expr::Integer(i as i128 + 1), Expr::Integer(row[i] as i128)]
          .into(),
      };
      styles.push(Expr::Rule {
        pattern: Box::new(edge.clone()),
        replacement: Box::new(colors[k].clone()),
      });
      edges.push(edge);
    }
  }
  let mut args = vec![integer_list(1..=order), Expr::List(edges.into())];
  let has_edge_style = options.iter().any(|o| {
    matches!(o, Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "EdgeStyle"))
  });
  args.extend(options.iter().cloned());
  if !styles.is_empty() && !has_edge_style {
    args.push(Expr::Rule {
      pattern: Box::new(Expr::Identifier("EdgeStyle".to_string())),
      replacement: Box::new(Expr::List(styles.into())),
    });
  }
  crate::evaluator::evaluate_function_call_ast("Graph", &args)
}

fn property(
  n: usize,
  group: &PointGroup,
  prop: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let order = || group_table(group).0.len();
  Ok(Some(match prop {
    "StandardName" => standard_name(n),
    "Name" => Expr::String(format!(
      "crystallographic point group {}",
      group.schoenflies
    )),
    "Order" => Expr::Integer(order() as i128),
    "Elements" => integer_list(1..=order()),
    "CrystalSystem" => Expr::String(group.crystal_system.to_string()),
    "CrystalForm" => Expr::String(group.crystal_form.to_string()),
    "PointGroupType" => Expr::List(
      group
        .symmetry_types
        .iter()
        .map(|t| Expr::String(t.to_string()))
        .collect::<Vec<_>>()
        .into(),
    ),
    "MultiplicationTable" => Expr::List(
      group_table(group)
        .0
        .into_iter()
        .map(|row| integer_list(row.into_iter().map(|v| v + 1)))
        .collect::<Vec<_>>()
        .into(),
    ),
    "CayleyGraph" => cayley_graph(group)?,
    // Woxi carries no names for the symmetry operations.
    "ElementNames" => Expr::FunctionCall {
      name: "Missing".to_string(),
      args: vec![Expr::String("NotAvailable".to_string())].into(),
    },
    _ => return Ok(None),
  }))
}

/// The index of a `{"CrystallographicPointGroup", n}` specification.
fn point_group_index(spec: &Expr) -> Option<usize> {
  let Expr::List(items) = spec else {
    return None;
  };
  match &items[..] {
    [Expr::String(family), Expr::Integer(n)]
      if family == FAMILY && (1..=32).contains(n) =>
    {
      Some(*n as usize)
    }
    _ => None,
  }
}

/// Every property Wolfram's `FiniteGroupData` knows, as
/// `FiniteGroupData["Properties"]` lists them. Woxi computes only some
/// (see `property`); the others stay unevaluated.
const PROPERTIES: [&str; 82] = [
  "Abelian",
  "AlternateNames",
  "AlternateStandardNames",
  "Alternating",
  "AutomorphismGroup",
  "BravaisLattices",
  "CayleyGraph",
  "Center",
  "CenterElements",
  "CharacterTable",
  "Classes",
  "ClassNumber",
  "CommutatorSubgroup",
  "CommutatorSubgroupElements",
  "ConjugacyClasses",
  "ConjugacyClassNames",
  "ConjugacyClassSizes",
  "CrystalFamily",
  "CrystalForm",
  "CrystalSystem",
  "CycleGraph",
  "CycleIndex",
  "Cycles",
  "Cyclic",
  "DefiningRelations",
  "Dihedral",
  "ElementNames",
  "Elements",
  "Exponent",
  "Generators",
  "HermannMauguin",
  "Information",
  "InnerAutomorphismGroup",
  "InverseGenerators",
  "Inverses",
  "IsomorphicGroups",
  "LatticeSystems",
  "MatrixRepresentation",
  "MultiplicationTable",
  "Name",
  "Nonabelian",
  "Nonalternating",
  "Noncyclic",
  "Nondihedral",
  "Nonperfect",
  "Nonsimple",
  "Nonsolvable",
  "Nonsporadic",
  "Nonsymmetric",
  "Nontransitive",
  "NormalSubgroupElements",
  "NormalSubgroups",
  "Notation",
  "Orbifold",
  "Order",
  "OuterAutomorphismGroup",
  "ParameterRange",
  "Perfect",
  "PermutationGroupRepresentation",
  "PermutationRepresentation",
  "PointGroupType",
  "QuotientGroups",
  "RepresentationDimensions",
  "RepresentationNames",
  "Schoenflies",
  "SchurMultiplier",
  "ShortName",
  "Shubnikov",
  "Simple",
  "SmallGroupID",
  "Solvable",
  "SpaceRepresentation",
  "Sporadic",
  "StandardName",
  "SubgroupElements",
  "Subgroups",
  "SylowSubgroupCounts",
  "SylowSubgroupElements",
  "SylowSubgroups",
  "Symmetric",
  "Transitive",
  "Transitivity",
];

/// The families whose groups are named with a number or a list of numbers.
const GROUP_FAMILIES: &[&str] = &[
  "AbelianGroup",
  "AlternatingGroup",
  "ChevalleyGroupB",
  "ChevalleyGroupD",
  "ChevalleyGroupE",
  "ChevalleyGroupF",
  "ChevalleyGroupG",
  "Conway",
  "CrystallographicPointGroup",
  "CyclicGroup",
  "CyclicGroupUnits",
  "DicyclicGroup",
  "DihedralGroup",
  "DirectProduct",
  "Fischer",
  "Janko",
  "Mathieu",
  "PointGroup",
  "ProjectiveSpecialLinearGroup",
  "ProjectiveSymplecticGroup",
  "ReeGroupF",
  "ReeGroupG",
  "SemidihedralGroup",
  "SemidirectProduct",
  "SteinbergGroupA",
  "SteinbergGroupD",
  "SteinbergGroupE",
  "SuzukiGroup",
  "SymmetricGroup",
];

/// The groups with a name of their own.
const NAMED_GROUPS: &[&str] = &[
  "Trivial",
  "Inversion",
  "Reflection",
  "Vierergruppe",
  "Quaternion",
  "Pyritohedral",
  "Tetrahedral",
  "Octahedral",
  "Icosahedral",
  "Tits",
  "HigmanSims",
  "McLaughlin",
  "Held",
  "Rudvalis",
  "Suzuki",
  "ONan",
  "HaradaNorton",
  "Lyons",
  "Thompson",
  "BabyMonster",
  "Monster",
];

/// The classes of groups, and the queries that list names.
const GROUP_CLASSES: &[&str] = &[
  "Abelian",
  "Alternating",
  "Cyclic",
  "Dihedral",
  "Nonabelian",
  "Nonalternating",
  "Noncyclic",
  "Nondihedral",
  "Nonperfect",
  "Nonsimple",
  "Nonsolvable",
  "Nonsporadic",
  "Nonsymmetric",
  "Nontransitive",
  "Perfect",
  "Simple",
  "Solvable",
  "Sporadic",
  "Symmetric",
  "Transitive",
  "All",
  "Classes",
  "Properties",
];

/// Whether `spec` names no finite group and no class of them. (The numbers
/// of a family other than the point groups are not checked.)
fn is_unknown_group(spec: &Expr) -> bool {
  match spec {
    Expr::String(name) => {
      !NAMED_GROUPS.contains(&name.as_str())
        && !GROUP_CLASSES.contains(&name.as_str())
    }
    // The groups of a given order.
    Expr::Integer(n) => *n < 0,
    Expr::Identifier(name) => name != "All",
    Expr::List(items) => match &items[..] {
      [Expr::String(family), Expr::Integer(n)] if family == FAMILY => {
        !(1..=32).contains(n)
      }
      [Expr::String(family), _] => !GROUP_FAMILIES.contains(&family.as_str()),
      _ => true,
    },
    _ => true,
  }
}

fn report_unknown_property(property: &Expr) {
  crate::emit_message(&crate::syntax::format_message_slots(
    "FiniteGroupData::notprop: {} is not a known property for \
     FiniteGroupData. Use FiniteGroupData[\"Properties\"] for a list of \
     properties.",
    &[property],
  ));
}

pub fn finite_group_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("FiniteGroupData", args));
  if let [Expr::String(request)] = args
    && request == "Properties"
  {
    return Ok(Expr::List(
      PROPERTIES
        .iter()
        .map(|p| Expr::String(p.to_string()))
        .collect::<Vec<_>>()
        .into(),
    ));
  }
  // The orders of the infinite families.
  if let [Expr::List(spec), Expr::String(property)] = args
    && property == "Order"
    && let [
      Expr::String(family),
      n @ (Expr::Integer(1..) | Expr::Identifier(_)),
    ] = &spec[..]
    && let Some(order) = match family.as_str() {
      "CyclicGroup" => Some("n$"),
      "DihedralGroup" => Some("2 n$"),
      "SymmetricGroup" => Some("n$!"),
      "AlternatingGroup" => Some("Piecewise[{{1, n$ <= 1}}, n$!/2]"),
      _ => None,
    }
  {
    return Ok(super::primitive_rules::form(order, &[("n$", n)]));
  }
  let Some(n) = args.first().and_then(point_group_index) else {
    if let Some(spec) = args.first()
      && is_unknown_group(spec)
    {
      crate::emit_message(&crate::syntax::format_message_slots(
        "FiniteGroupData::notent: {} is not a known entity, class or tag for \
         FiniteGroupData. Use FiniteGroupData[] for a list of entities.",
        &[spec],
      ));
    } else if let Some(property) = args.get(1)
      && !matches!(property, Expr::List(_))
      && !matches!(property, Expr::String(p) if PROPERTIES.contains(&p.as_str()))
    {
      report_unknown_property(property);
    }
    return unevaluated();
  };
  let group = &POINT_GROUPS[n - 1];
  // A property Woxi does not compute stays unevaluated; a name that is no
  // property at all is reported.
  let unknown = |prop: &str| {
    if !PROPERTIES.contains(&prop) {
      report_unknown_property(&Expr::String(prop.to_string()));
    }
  };
  match &args[1..] {
    [] => Ok(standard_name(n)),
    [Expr::String(prop)] if prop == "Properties" => {
      finite_group_data_ast(&args[1..])
    }
    [property @ (Expr::Identifier(_) | Expr::Integer(_) | Expr::Real(_))] => {
      report_unknown_property(property);
      unevaluated()
    }
    [Expr::String(prop)] => {
      if let Some(value) = property(n, group, prop)? {
        Ok(value)
      } else {
        unknown(prop);
        unevaluated()
      }
    }
    // A list of properties gives the list of their values.
    [Expr::List(props)] => {
      let mut values = Vec::with_capacity(props.len());
      for prop in props {
        let Expr::String(prop) = prop else {
          return unevaluated();
        };
        if let Some(value) = property(n, group, prop)? {
          values.push(value);
        } else {
          unknown(prop);
          return unevaluated();
        }
      }
      Ok(Expr::List(values.into()))
    }
    _ => unevaluated(),
  }
}
