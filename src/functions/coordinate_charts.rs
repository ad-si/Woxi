//! The coordinate charts of `CoordinateTransformData`: the mapping of each
//! chart to Cartesian coordinates, and the list `CoordinateTransformData[]`
//! of every transformation between charts of the same dimension.

use crate::syntax::Expr;

/// A coordinate chart of a Euclidean space: its name, dimension, default
/// (formal) parameters and its mapping to Cartesian coordinates, as Wolfram
/// Language source over the coordinates `ctd$1`, `ctd$2`, … (`None` for a
/// chart with no mapping here).
struct Chart {
  name: &'static str,
  dim: usize,
  params: &'static [&'static str],
  to_cartesian: Option<&'static str>,
}

const fn chart(
  name: &'static str,
  dim: usize,
  params: &'static [&'static str],
  to_cartesian: Option<&'static str>,
) -> Chart {
  Chart {
    name,
    dim,
    params,
    to_cartesian,
  }
}

/// The charts, grouped in the order `CoordinateTransformData[]` lists the
/// transformations from them (each group's charts are also the order of the
/// targets of a transformation in that dimension).
const CHARTS: &[Chart] = &[
  chart(
    "Bipolar",
    2,
    &["\\[FormalA]"],
    Some(
      "{(\\[FormalA] Sinh[ctd$2])/(Cosh[ctd$2] - Cos[ctd$1]), \
       (\\[FormalA] Sin[ctd$1])/(Cosh[ctd$2] - Cos[ctd$1])}",
    ),
  ),
  chart(
    "BipolarCylindrical",
    3,
    &["\\[FormalA]"],
    Some(
      "{(\\[FormalA] Sinh[ctd$2])/(Cosh[ctd$2] - Cos[ctd$1]), \
       (\\[FormalA] Sin[ctd$1])/(Cosh[ctd$2] - Cos[ctd$1]), ctd$3}",
    ),
  ),
  chart(
    "Bispherical",
    3,
    &["\\[FormalA]"],
    Some(
      "{(\\[FormalA] Cos[ctd$3] Sin[ctd$1])/(Cosh[ctd$2] - Cos[ctd$1]), \
       (\\[FormalA] Sin[ctd$1] Sin[ctd$3])/(Cosh[ctd$2] - Cos[ctd$1]), \
       (\\[FormalA] Sinh[ctd$2])/(Cosh[ctd$2] - Cos[ctd$1])}",
    ),
  ),
  chart("Cartesian", 1, &[], Some("{ctd$1}")),
  chart("Cartesian", 2, &[], Some("{ctd$1, ctd$2}")),
  chart("Cartesian", 3, &[], Some("{ctd$1, ctd$2, ctd$3}")),
  chart(
    "CircularParabolic",
    3,
    &[],
    Some(
      "{ctd$1 ctd$2 Cos[ctd$3], ctd$1 ctd$2 Sin[ctd$3], \
       (ctd$1^2 - ctd$2^2)/2}",
    ),
  ),
  chart(
    "Confocal",
    2,
    &["\\[FormalAlpha]", "\\[FormalBeta]"],
    Some(
      "{Sqrt[((\\[FormalAlpha] + ctd$1) (\\[FormalAlpha] + ctd$2))/\
       (\\[FormalAlpha] - \\[FormalBeta])], \
       Sqrt[((\\[FormalBeta] + ctd$1) (\\[FormalBeta] + ctd$2))/\
       (\\[FormalBeta] - \\[FormalAlpha])]}",
    ),
  ),
  chart(
    "Confocal",
    3,
    &["\\[FormalAlpha]", "\\[FormalBeta]", "\\[FormalGamma]"],
    Some(
      "{Sqrt[((\\[FormalAlpha] + ctd$1) (\\[FormalAlpha] + ctd$2) \
       (\\[FormalAlpha] + ctd$3))/((\\[FormalAlpha] - \\[FormalBeta]) \
       (\\[FormalAlpha] - \\[FormalGamma]))], \
       Sqrt[((\\[FormalBeta] + ctd$1) (\\[FormalBeta] + ctd$2) \
       (\\[FormalBeta] + ctd$3))/((\\[FormalBeta] - \\[FormalAlpha]) \
       (\\[FormalBeta] - \\[FormalGamma]))], \
       Sqrt[((\\[FormalGamma] + ctd$1) (\\[FormalGamma] + ctd$2) \
       (\\[FormalGamma] + ctd$3))/((\\[FormalGamma] - \\[FormalAlpha]) \
       (\\[FormalGamma] - \\[FormalBeta]))]}",
    ),
  ),
  chart(
    "Confocal",
    4,
    &[
      "Subscript[\\[FormalAlpha], 1]",
      "Subscript[\\[FormalAlpha], 2]",
      "Subscript[\\[FormalAlpha], 3]",
      "Subscript[\\[FormalAlpha], 4]",
    ],
    None,
  ),
  chart(
    "ConfocalParaboloidal",
    3,
    &["\\[FormalAlpha]", "\\[FormalBeta]"],
    Some(
      "{Sqrt[((\\[FormalAlpha] - ctd$1) (\\[FormalAlpha] - ctd$2) \
       (\\[FormalAlpha] - ctd$3))/(\\[FormalBeta] - \\[FormalAlpha])], \
       Sqrt[((\\[FormalBeta] - ctd$1) (\\[FormalBeta] - ctd$2) \
       (\\[FormalBeta] - ctd$3))/(\\[FormalAlpha] - \\[FormalBeta])], \
       (\\[FormalAlpha] + \\[FormalBeta] - ctd$1 - ctd$2 - ctd$3)/2}",
    ),
  ),
  chart(
    "Conical",
    3,
    &["\\[FormalB]", "\\[FormalC]"],
    Some(
      "{(ctd$1 Sqrt[((\\[FormalC]^2 - ctd$2^2) (\\[FormalC]^2 - ctd$3^2))/\
       (\\[FormalC]^2 - \\[FormalB]^2)])/\\[FormalC], \
       (ctd$1 Sqrt[((ctd$2^2 - \\[FormalB]^2) (\\[FormalB]^2 - ctd$3^2))/\
       (\\[FormalC]^2 - \\[FormalB]^2)])/\\[FormalB], \
       (ctd$1 ctd$2 ctd$3)/(\\[FormalB] \\[FormalC])}",
    ),
  ),
  chart(
    "Cylindrical",
    3,
    &[],
    Some("{ctd$1 Cos[ctd$2], ctd$1 Sin[ctd$2], ctd$3}"),
  ),
  chart(
    "Elliptic",
    2,
    &["\\[FormalA]"],
    Some(
      "{\\[FormalA] Cos[ctd$2] Cosh[ctd$1], \
       \\[FormalA] Sin[ctd$2] Sinh[ctd$1]}",
    ),
  ),
  chart(
    "EllipticCylindrical",
    3,
    &["\\[FormalA]"],
    Some(
      "{\\[FormalA] Cos[ctd$2] Cosh[ctd$1], \
       \\[FormalA] Sin[ctd$2] Sinh[ctd$1], ctd$3}",
    ),
  ),
  chart(
    "Polar",
    2,
    &[],
    Some("{ctd$1 Cos[ctd$2], ctd$1 Sin[ctd$2]}"),
  ),
  chart(
    "Hyperspherical",
    3,
    &[],
    Some(
      "{ctd$1 Cos[ctd$2], ctd$1 Cos[ctd$3] Sin[ctd$2], \
       ctd$1 Sin[ctd$2] Sin[ctd$3]}",
    ),
  ),
  chart("Hyperspherical", 4, &[], None),
  chart(
    "OblateSpheroidal",
    3,
    &["\\[FormalA]"],
    Some(
      "{\\[FormalA] Cos[ctd$3] Cosh[ctd$1] Sin[ctd$2], \
       \\[FormalA] Cosh[ctd$1] Sin[ctd$2] Sin[ctd$3], \
       \\[FormalA] Cos[ctd$2] Sinh[ctd$1]}",
    ),
  ),
  chart(
    "ParabolicCylindrical",
    3,
    &[],
    Some("{(ctd$1^2 - ctd$2^2)/2, ctd$1 ctd$2, ctd$3}"),
  ),
  chart(
    "PlanarParabolic",
    2,
    &[],
    Some("{(ctd$1^2 - ctd$2^2)/2, ctd$1 ctd$2}"),
  ),
  chart(
    "ProlateSpheroidal",
    3,
    &["\\[FormalA]"],
    Some(
      "{\\[FormalA] Cos[ctd$3] Sin[ctd$2] Sinh[ctd$1], \
       \\[FormalA] Sin[ctd$2] Sin[ctd$3] Sinh[ctd$1], \
       \\[FormalA] Cos[ctd$2] Cosh[ctd$1]}",
    ),
  ),
  chart(
    "Spherical",
    3,
    &[],
    Some(
      "{ctd$1 Cos[ctd$3] Sin[ctd$2], ctd$1 Sin[ctd$2] Sin[ctd$3], \
       ctd$1 Cos[ctd$2]}",
    ),
  ),
  chart(
    "Toroidal",
    3,
    &["\\[FormalA]"],
    Some(
      "{(\\[FormalA] Cos[ctd$3] Sinh[ctd$1])/(Cosh[ctd$1] - Cos[ctd$2]), \
       (\\[FormalA] Sin[ctd$3] Sinh[ctd$1])/(Cosh[ctd$1] - Cos[ctd$2]), \
       (\\[FormalA] Sin[ctd$2])/(Cosh[ctd$1] - Cos[ctd$2])}",
    ),
  ),
];

/// The transformations between the charts of a sphere, listed after the
/// Euclidean ones.
const SPHERE_ENTRIES: &[(&str, &str, usize)] = &[
  ("Standard", "Standard", 1),
  ("Standard", "Stereographic", 1),
  ("Standard", "Standard", 2),
  ("Standard", "Stereographic", 2),
  ("Standard", "Standard", 3),
  ("Standard", "Stereographic", 3),
  ("Stereographic", "Standard", 1),
  ("Stereographic", "Stereographic", 1),
  ("Stereographic", "Standard", 2),
  ("Stereographic", "Stereographic", 2),
  ("Stereographic", "Standard", 3),
  ("Stereographic", "Stereographic", 3),
];

fn parse(source: &str) -> Option<Expr> {
  crate::parse_to_expr(source).ok()
}

/// A chart's specification: `"Name"` or `{"Name", {params…}}`, each of its
/// parameters among `taken` (the source's, for a target) renamed `p[1]`.
fn chart_spec(c: &Chart, taken: &[&str]) -> Option<Expr> {
  let name = Expr::String(c.name.to_string());
  if c.params.is_empty() {
    return Some(name);
  }
  let params = c
    .params
    .iter()
    .map(|p| {
      if taken.contains(p) {
        parse(&format!("{p}[1]"))
      } else {
        parse(p)
      }
    })
    .collect::<Option<Vec<_>>>()?;
  Some(Expr::List(vec![name, Expr::List(params.into())].into()))
}

/// `CoordinateTransformData[]`: every transformation between two charts of
/// one dimension, `{from -> to, "Euclidean", n}`, and those between the
/// charts of a sphere.
pub fn all_transformations() -> Option<Expr> {
  let mut entries = Vec::new();
  for source in CHARTS {
    for target in CHARTS.iter().filter(|t| t.dim == source.dim) {
      entries.push(Expr::List(
        vec![
          Expr::Rule {
            pattern: Box::new(chart_spec(source, &[])?),
            replacement: Box::new(chart_spec(target, source.params)?),
          },
          Expr::String("Euclidean".to_string()),
          Expr::Integer(source.dim as i128),
        ]
        .into(),
      ));
    }
  }
  let sphere = parse("{\"Sphere\", {\\[FormalCapitalR]}}")?;
  for (from, to, dim) in SPHERE_ENTRIES {
    entries.push(Expr::List(
      vec![
        Expr::Rule {
          pattern: Box::new(Expr::String(from.to_string())),
          replacement: Box::new(Expr::String(to.to_string())),
        },
        sphere.clone(),
        Expr::Integer(*dim as i128),
      ]
      .into(),
    ));
  }
  Some(Expr::List(entries.into()))
}

/// The chart named by `spec` (`"Name"` or `{"Name", {params…}}`) in
/// dimension `dim` (any, when `None`), with the parameters it was given.
fn find_chart(
  spec: &Expr,
  dim: Option<usize>,
) -> Option<(&'static Chart, Vec<Expr>)> {
  let (name, given) = match spec {
    Expr::String(s) => (s.as_str(), Vec::new()),
    Expr::List(items) if items.len() == 2 => match (&items[0], &items[1]) {
      (Expr::String(s), Expr::List(ps)) => (s.as_str(), ps.to_vec()),
      _ => return None,
    },
    _ => return None,
  };
  let chart = CHARTS.iter().find(|c| {
    c.name == name
      && dim.is_none_or(|d| d == c.dim)
      && (given.is_empty() || given.len() == c.params.len())
  })?;
  Some((chart, given))
}

/// The dimension of the chart `spec` names, when it names one in a single
/// dimension or `dim_hint` picks it.
pub fn chart_dimension(spec: &Expr, dim_hint: Option<usize>) -> Option<usize> {
  let (chart, _) = find_chart(spec, dim_hint)?;
  // A name of charts in several dimensions ("Cartesian", "Confocal") picks
  // none without a hint.
  let ambiguous = dim_hint.is_none()
    && CHARTS
      .iter()
      .any(|c| c.name == chart.name && c.dim != chart.dim);
  (!ambiguous).then_some(chart.dim)
}

/// `spec`'s mapping to Cartesian coordinates at `point`, its parameters
/// those it was given (or its formal defaults). `None` for a chart without
/// one here.
pub fn to_cartesian(spec: &Expr, point: &[Expr]) -> Option<Expr> {
  let (chart, given) = find_chart(spec, Some(point.len()))?;
  let mut mapping = parse(chart.to_cartesian?)?;
  for (i, coordinate) in point.iter().enumerate() {
    mapping = crate::syntax::substitute_variable(
      &mapping,
      &format!("ctd${}", i + 1),
      coordinate,
    );
  }
  if !given.is_empty() {
    for (formal, value) in chart.params.iter().zip(&given) {
      let formal = parse(formal)?;
      mapping = crate::functions::polynomial_ast::solve::substitute_expr(
        &mapping, &formal, value,
      );
    }
  }
  crate::evaluator::evaluate_expr_to_expr(&mapping).ok()
}

/// `e` with a one for every parameter of the chart.
fn without_symbols(e: &Expr) -> Expr {
  match e {
    Expr::Identifier(name) if name != "I" => Expr::Integer(1),
    _ => crate::syntax::map_children(e, &without_symbols),
  }
}

/// The properties of a chart, as `CoordinateChartData` names them.
const PROPERTIES: &[&str] = &[
  "AlternateCoordinateNames",
  "CoordinateRangeAssumptions",
  "Dimension",
  "InverseMetric",
  "Metric",
  "ParameterRangeAssumptions",
  "ScaleFactors",
  "StandardCoordinateNames",
  "StandardName",
  "VolumeFactor",
];

/// `CoordinateChartData[chart, property, point]`, the geometry of a chart
/// from its mapping to Cartesian coordinates.
pub fn chart_data(
  spec: &Expr,
  property: &str,
  point: Option<&Expr>,
) -> Option<Expr> {
  use crate::helpers::{call, call1, id_expr, pow2, rule_expr};
  let ev = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let strings = |names: &[&str]| {
    Expr::List(
      names
        .iter()
        .map(|n| Expr::String((*n).to_string()))
        .collect::<Vec<_>>()
        .into(),
    )
  };
  let point = match point {
    None => {
      return match property {
        "Dimension" => {
          Some(Expr::Integer(chart_dimension(spec, None)? as i128))
        }
        "StandardName" => {
          Some(Expr::String(find_chart(spec, None)?.0.name.to_string()))
        }
        "Properties" => {
          find_chart(spec, None)?;
          Some(strings(PROPERTIES))
        }
        "StandardCoordinateNames" => {
          Some(strings(match find_chart(spec, None)?.0.name {
            "Polar" => &["r", "\u{3b8}"],
            "Cylindrical" => &["r", "\u{3b8}", "z"],
            "Spherical" => &["r", "\u{3b8}", "\u{3c6}"],
            _ => return None,
          }))
        }
        _ => None,
      };
    }
    Some(Expr::List(point)) => point,
    Some(_) => return None,
  };
  // The ranges of the coordinates of the usual charts.
  let ranges = || {
    let pi = || id_expr("Pi");
    let positive =
      |x: &Expr| call("Greater", vec![x.clone(), Expr::Integer(0)]);
    let around = |x: &Expr| {
      call(
        "Inequality",
        vec![
          crate::helpers::times2(Expr::Integer(-1), pi()),
          id_expr("Less"),
          x.clone(),
          id_expr("LessEqual"),
          pi(),
        ],
      )
    };
    let down = |x: &Expr| call("Less", vec![Expr::Integer(0), x.clone(), pi()]);
    match (
      find_chart(spec, Some(point.len()))?.0.name,
      point.as_slice(),
    ) {
      ("Polar", [r, t]) => ev(&call("And", vec![positive(r), around(t)])),
      ("Cylindrical", [r, t, _]) => {
        ev(&call("And", vec![positive(r), around(t)]))
      }
      ("Spherical", [r, t, p]) => {
        ev(&call("And", vec![positive(r), down(t), around(p)]))
      }
      ("Cartesian", _) => Some(id_expr("True")),
      _ => None,
    }
  };
  if property == "CoordinateRangeAssumptions" {
    return ranges();
  }
  let n = point.len();
  // Differentiate at symbols, then go to the point.
  let symbols: Vec<Expr> =
    (0..n).map(|i| id_expr(&format!("Chart`x{i}"))).collect();
  let Expr::List(map) = &to_cartesian(spec, &symbols)? else {
    return None;
  };
  let mut squares = Vec::new();
  for x in &symbols {
    let terms = map
      .iter()
      .map(|m| {
        Some(pow2(
          ev(&call("D", vec![m.clone(), x.clone()]))?,
          Expr::Integer(2),
        ))
      })
      .collect::<Option<Vec<_>>>()?;
    squares.push(ev(&call1("Simplify", call("Plus", terms)))?);
  }
  let factors = || {
    squares
      .iter()
      .map(|s| {
        let factor = ev(&call1("PowerExpand$Inner", call1("Sqrt", s.clone())))?;
        // A scale is positive: `1/(Cosh[s] - Cos[t])`.
        let mut sample = factor.clone();
        for (i, x) in symbols.iter().enumerate() {
          let Expr::Identifier(x) = x else {
            return None;
          };
          let at = Expr::Real([0.7, 0.4, 0.9][i % 3]);
          sample = crate::syntax::substitute_variable(&sample, x, &at);
        }
        if ev(&call1("Negative", without_symbols(&sample)))
          .is_some_and(|n| matches!(&n, Expr::Identifier(b) if b == "True"))
        {
          let part = |head: &str| call1(head, factor.clone());
          ev(&crate::helpers::div2(
            part("Numerator"),
            call1(
              "Expand",
              crate::helpers::times2(Expr::Integer(-1), part("Denominator")),
            ),
          ))
        } else {
          Some(factor)
        }
      })
      .collect::<Option<Vec<_>>>()
  };
  let diagonal = |entries: Vec<Expr>| {
    Some(call1("DiagonalMatrix", Expr::List(entries.into())))
  };
  let value = match property {
    "Metric" => diagonal(squares),
    "InverseMetric" => diagonal(
      squares
        .into_iter()
        .map(|s| pow2(s, Expr::Integer(-1)))
        .collect(),
    ),
    "ScaleFactors" => Some(Expr::List(factors()?.into())),
    "VolumeFactor" => Some(call("Times", factors()?)),
    _ => None,
  }?;
  let rules = symbols
    .into_iter()
    .zip(point.iter())
    .map(|(s, x)| rule_expr(s, x.clone()))
    .collect::<Vec<_>>();
  ev(&call(
    "ReplaceAll",
    vec![ev(&value)?, Expr::List(rules.into())],
  ))
}
