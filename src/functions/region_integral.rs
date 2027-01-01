//! Integrals over geometric regions: `Integrate[f, {x, y} ∈ region]`, and
//! the measure and the centroid of regions given by formulas.
//!
//! A region is cut into patches, each the image of a box-like parameter
//! range, over which the integral is an iterated one.

use crate::functions::math_ast::try_eval_to_f64;
use crate::helpers::{
  call, call1, div2, id_expr, minus2, plus, plus2, pow2, rule_expr, times,
  times2,
};
use crate::syntax::{ComparisonOp, Expr};

/// A piece of a region: its points as functions of the parameters, the
/// range of each parameter in terms of the ones before it, and the measure
/// of the image of a unit of the parameters.
struct Patch {
  point: Vec<Expr>,
  ranges: Vec<(Expr, Expr, Expr)>,
  weight: Expr,
  /// What is known of the symbols in the region's description.
  known: Vec<Expr>,
}

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn ev(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn list(items: Vec<Expr>) -> Expr {
  Expr::List(items.into())
}

fn coordinates(e: &Expr) -> Option<Vec<Expr>> {
  match e {
    Expr::List(items)
      if !items.is_empty()
        && !items.iter().any(|i| matches!(i, Expr::List(_))) =>
    {
      Some(items.to_vec())
    }
    _ => None,
  }
}

/// The points of `{{…}, {…}, …}`.
fn points(e: &Expr) -> Option<Vec<Vec<Expr>>> {
  let Expr::List(items) = e else {
    return None;
  };
  let points: Vec<Vec<Expr>> =
    items.iter().map(coordinates).collect::<Option<_>>()?;
  let dim = points.first()?.len();
  points.iter().all(|p| p.len() == dim).then_some(points)
}

fn parameter(i: usize) -> Expr {
  Expr::Identifier(format!("Region`u{i}"))
}

fn difference(p: &[Expr], q: &[Expr]) -> Vec<Expr> {
  p.iter()
    .zip(q)
    .map(|(a, b)| minus2(b.clone(), a.clone()))
    .collect()
}

/// `origin + Σ parameter_i vectors_i`.
fn spanned(origin: &[Expr], vectors: &[Vec<Expr>]) -> Vec<Expr> {
  origin
    .iter()
    .enumerate()
    .map(|(axis, o)| {
      let mut terms = vec![o.clone()];
      for (i, v) in vectors.iter().enumerate() {
        terms.push(times2(parameter(i), v[axis].clone()));
      }
      plus(terms)
    })
    .collect()
}

/// The content of the box spanned by some vectors, signed when they fill
/// their space.
fn content(vectors: &[Vec<Expr>]) -> Option<Expr> {
  let matrix = list(vectors.iter().cloned().map(list).collect());
  if vectors.first()?.len() == vectors.len() {
    return ev(&call1("Det", matrix));
  }
  let gram = call("Dot", vec![matrix.clone(), call1("Transpose", matrix)]);
  ev(&call1("Sqrt", call1("Simplify", call1("Det", gram))))
}

/// The simplex with the given corners.
fn simplex(corners: &[Vec<Expr>]) -> Option<Patch> {
  let (origin, others) = corners.split_first()?;
  let vectors: Vec<Vec<Expr>> =
    others.iter().map(|c| difference(origin, c)).collect();
  let mut ranges = Vec::new();
  for i in 0..vectors.len() {
    let used = (0..i).map(parameter);
    let rest = std::iter::once(int(1))
      .chain(used.map(|u| times2(int(-1), u)))
      .collect();
    ranges.push((parameter(i), int(0), plus(rest)));
  }
  Some(Patch {
    point: spanned(origin, &vectors),
    ranges,
    weight: call1("Abs", content(&vectors)?),
    known: Vec::new(),
  })
}

/// The box or parallelepiped at `origin` spanned by `vectors`.
fn parallelepiped(origin: &[Expr], vectors: &[Vec<Expr>]) -> Option<Patch> {
  Some(Patch {
    point: spanned(origin, vectors),
    ranges: (0..vectors.len())
      .map(|i| (parameter(i), int(0), int(1)))
      .collect(),
    weight: call1("Abs", content(vectors)?),
    known: Vec::new(),
  })
}

fn aligned_box(lo: &[Expr], hi: &[Expr]) -> Patch {
  Patch {
    point: (0..lo.len()).map(parameter).collect(),
    ranges: lo
      .iter()
      .zip(hi)
      .enumerate()
      .map(|(i, (lo, hi))| (parameter(i), lo.clone(), hi.clone()))
      .collect(),
    weight: int(1),
    known: Vec::new(),
  }
}

/// A simple polygon in the plane as triangles from its first corner, those
/// turning the other way counted negatively.
fn polygon(corners: &[Vec<Expr>]) -> Option<Vec<Patch>> {
  let (origin, others) = corners.split_first()?;
  if origin.len() != 2 {
    return (corners.len() == 3)
      .then(|| simplex(corners))
      .flatten()
      .map(|p| vec![p]);
  }
  let mut patches = Vec::new();
  let mut area = 0.0;
  for pair in others.windows(2) {
    let mut patch =
      simplex(&[origin.clone(), pair[0].clone(), pair[1].clone()])?;
    let signed =
      content(&[difference(origin, &pair[0]), difference(origin, &pair[1])])?;
    area += try_eval_to_f64(&signed)?;
    patch.weight = signed;
    patches.push(patch);
  }
  if area < 0.0 {
    for patch in &mut patches {
      patch.weight = times2(int(-1), patch.weight.clone());
    }
  }
  Some(patches)
}

fn positive(e: &Expr) -> Option<Expr> {
  try_eval_to_f64(e)
    .is_none()
    .then(|| call("Greater", vec![e.clone(), int(0)]))
}

/// The points from radius `inner` to `outer` around `center`, in the plane
/// or in space; a sphere or circle when both agree. `radii` are the
/// semiaxes of an ellipsoid, whose outer radius is 1 then.
fn round(
  center: &[Expr],
  (inner, outer): (Expr, Expr),
  surface: bool,
  radii: Option<&[Expr]>,
  angles: Option<(Expr, Expr)>,
) -> Option<Patch> {
  let (around, down) = (parameter(0), parameter(1));
  let depth = parameter(center.len() - 1);
  let radius = if surface {
    outer.clone()
  } else {
    depth.clone()
  };
  let sin = |e: &Expr| call1("Sin", e.clone());
  let cos = |e: &Expr| call1("Cos", e.clone());
  let (low, high) =
    angles.unwrap_or_else(|| (int(0), times2(int(2), id_expr("Pi"))));
  let mut ranges = vec![(around.clone(), low, high)];
  let (direction, mut weight) = match center.len() {
    2 => (vec![cos(&around), sin(&around)], vec![radius.clone()]),
    3 => {
      ranges.push((down.clone(), int(0), id_expr("Pi")));
      (
        vec![
          times2(cos(&around), sin(&down)),
          times2(sin(&around), sin(&down)),
          cos(&down),
        ],
        vec![pow2(radius.clone(), int(2)), sin(&down)],
      )
    }
    _ => return None,
  };
  let mut known: Vec<Expr> =
    [&inner, &outer].into_iter().filter_map(positive).collect();
  if !surface {
    ranges.push((depth, inner, outer));
  }
  let point = center
    .iter()
    .zip(direction)
    .enumerate()
    .map(|(i, (c, d))| {
      let mut factors = vec![radius.clone(), d];
      if let Some(radii) = radii {
        factors.push(radii[i].clone());
      }
      plus2(c.clone(), times(factors))
    })
    .collect();
  if let Some(radii) = radii {
    // The surface of an ellipsoid has no elementary measure.
    if surface {
      return None;
    }
    weight.extend(radii.iter().cloned());
    known.extend(radii.iter().filter_map(positive));
  }
  Some(Patch {
    point,
    ranges,
    weight: times(weight),
    known,
  })
}

/// A cylinder or cone about an axis parallel to a coordinate axis.
fn about_axis(ends: &[Vec<Expr>], radius: &Expr, cone: bool) -> Option<Patch> {
  let [p, q] = ends else {
    return None;
  };
  let axis: Vec<Expr> =
    difference(p, q).iter().map(ev).collect::<Option<_>>()?;
  let along: Vec<usize> = (0..axis.len())
    .filter(|i| !matches!(axis[*i], Expr::Integer(0)))
    .collect();
  let ([k], 3) = (along.as_slice(), axis.len()) else {
    return None;
  };
  let (around, height, depth) = (parameter(0), parameter(1), parameter(2));
  let mut across =
    [call1("Cos", around.clone()), call1("Sin", around.clone())].into_iter();
  let point = (0..3)
    .map(|i| {
      let shift = if i == *k {
        times2(height.clone(), axis[i].clone())
      } else {
        times2(depth.clone(), across.next().unwrap_or_else(|| int(0)))
      };
      plus2(p[i].clone(), shift)
    })
    .collect();
  let widest = if cone {
    times2(radius.clone(), minus2(int(1), height.clone()))
  } else {
    radius.clone()
  };
  Some(Patch {
    point,
    ranges: vec![
      (around, int(0), times2(int(2), id_expr("Pi"))),
      (height, int(0), int(1)),
      (depth.clone(), int(0), widest),
    ],
    weight: times2(depth, call1("Abs", axis[*k].clone())),
    known: positive(radius).into_iter().collect(),
  })
}

/// `condition` as `Σ a_i (x_i - c_i)^2 op k` with positive `a_i`: the
/// center, the semiaxes and the comparison.
fn quadric(
  condition: &Expr,
  vars: &[String],
) -> Option<(Vec<Expr>, Vec<Expr>, ComparisonOp)> {
  let Expr::Comparison {
    operands,
    operators,
  } = condition
  else {
    return None;
  };
  let ([left, right], [op]) = (operands.as_slice(), operators.as_slice())
  else {
    return None;
  };
  let (low, high, op) = match op {
    ComparisonOp::Greater => (right, left, ComparisonOp::Less),
    ComparisonOp::GreaterEqual => (right, left, ComparisonOp::LessEqual),
    op => (left, right, *op),
  };
  if !matches!(
    op,
    ComparisonOp::Less | ComparisonOp::LessEqual | ComparisonOp::Equal
  ) {
    return None;
  }
  let p = ev(&call1("Expand", minus2(low.clone(), high.clone())))?;
  let at_zero = |e: &Expr| {
    let mut e = e.clone();
    for v in vars {
      e = crate::syntax::substitute_variable(&e, v, &int(0));
    }
    ev(&e)
  };
  let mut rest = vec![p.clone()];
  let (mut center, mut leads) = (Vec::new(), Vec::new());
  let mut level = vec![times2(int(-1), at_zero(&p)?)];
  for v in vars {
    let x = id_expr(v);
    let slope = ev(&call("D", vec![p.clone(), x.clone()]))?;
    let double = ev(&call("D", vec![slope.clone(), x.clone()]))?;
    if !try_eval_to_f64(&double).is_some_and(|a| a > 0.0) {
      return None;
    }
    let slope = at_zero(&slope)?;
    rest.push(times2(
      int(-1),
      plus2(
        div2(times2(double.clone(), pow2(x.clone(), int(2))), int(2)),
        times2(slope.clone(), x),
      ),
    ));
    level.push(div2(
      pow2(slope.clone(), int(2)),
      times2(int(2), double.clone()),
    ));
    center.push(ev(&div2(times2(int(-1), slope), double.clone()))?);
    leads.push(double);
  }
  // What is left over is the constant alone.
  rest.push(times2(int(-1), at_zero(&p)?));
  if !matches!(ev(&call1("Expand", plus(rest)))?, Expr::Integer(0)) {
    return None;
  }
  let level = plus(level);
  let radii = leads
    .into_iter()
    .map(|a| {
      ev(&call1(
        "PowerExpand$Inner",
        call1("Sqrt", div2(times2(int(2), level.clone()), a)),
      ))
    })
    .collect::<Option<Vec<_>>>()?;
  Some((center, radii, op))
}

/// An `ImplicitRegion`, its variables renamed to the parameters.
fn implicit(condition: &Expr, vars: &[Expr]) -> Option<Vec<Patch>> {
  let mut condition = condition.clone();
  let mut names = Vec::new();
  for (i, v) in vars.iter().enumerate() {
    let Expr::Identifier(name) = v else {
      return None;
    };
    condition =
      crate::syntax::substitute_variable(&condition, name, &parameter(i));
    names.push(format!("Region`u{i}"));
  }
  let condition = ev(&condition)?;
  if names.len() == 1 {
    let cells = crate::functions::polynomial_ast::univariate_real_cells(
      &condition, &names[0],
    )?;
    let infinity = || id_expr("Infinity");
    return Some(
      cells
        .intervals()
        .iter()
        .map(|i| {
          let lo = i
            .lower
            .as_ref()
            .map_or_else(|| times2(int(-1), infinity()), |(lo, _)| lo.clone());
          let hi = i.upper.as_ref().map_or_else(infinity, |(hi, _)| hi.clone());
          aligned_box(&[lo], &[hi])
        })
        .collect(),
    );
  }
  if let Some((center, radii, op)) = quadric(&condition, &names)
    && center.len() >= 2
  {
    return ellipsoid(&center, &radii, op == ComparisonOp::Equal)
      .map(|p| vec![p]);
  }
  let cells =
    crate::functions::polynomial_ast::iterated_ranges(&condition, &names)?;
  // Without a cell of full dimension the region is a curve or surface.
  if cells.is_empty() {
    return None;
  }
  Some(
    cells
      .into_iter()
      .map(|cell| Patch {
        point: (0..vars.len()).map(parameter).collect(),
        ranges: cell
          .into_iter()
          .enumerate()
          .map(|(i, (lo, hi))| (parameter(i), lo, hi))
          .collect(),
        weight: int(1),
        known: Vec::new(),
      })
      .collect(),
  )
}

fn ellipsoid(center: &[Expr], radii: &[Expr], surface: bool) -> Option<Patch> {
  let equal = radii
    .iter()
    .all(|r| crate::evaluator::pattern_matching::expr_equal(r, &radii[0]));
  if equal {
    round(center, (int(0), radii[0].clone()), surface, None, None)
  } else {
    round(center, (int(0), int(1)), surface, Some(radii), None)
  }
}

/// A `ParametricRegion` whose parameters have constant ranges.
fn parametric(
  map: &Expr,
  condition: Option<&Expr>,
  params: &Expr,
) -> Option<Patch> {
  let point = coordinates(map)?;
  let Expr::List(params) = params else {
    return None;
  };
  let mut ranges: Vec<(Expr, Expr, Expr)> = Vec::new();
  let mut conjuncts = Vec::new();
  if let Some(condition) = condition {
    match condition {
      Expr::FunctionCall { name, args } if name == "And" => {
        conjuncts.extend(args.iter().cloned());
      }
      one => conjuncts.push(one.clone()),
    }
  }
  for p in params {
    if let Expr::List(range) = p
      && let [name, lo, hi] = range.as_slice()
    {
      ranges.push((name.clone(), lo.clone(), hi.clone()));
      continue;
    }
    let Expr::Identifier(name) = p else {
      return None;
    };
    let is_p = |e: &Expr| matches!(e, Expr::Identifier(n) if n == name);
    let (lo, hi) = conjuncts.iter().find_map(|c| match c {
      Expr::Comparison { operands, .. } => match operands.as_slice() {
        [lo, mid, hi] if is_p(mid) => Some((lo.clone(), hi.clone())),
        _ => None,
      },
      Expr::FunctionCall { name, args } if name == "Inequality" => {
        match args.as_slice() {
          [lo, _, mid, _, hi] if is_p(mid) => Some((lo.clone(), hi.clone())),
          _ => None,
        }
      }
      _ => None,
    })?;
    ranges.push((p.clone(), lo, hi));
  }
  let jacobian: Vec<Vec<Expr>> = ranges
    .iter()
    .map(|(p, _, _)| {
      point
        .iter()
        .map(|x| ev(&call("D", vec![x.clone(), p.clone()])))
        .collect::<Option<Vec<_>>>()
    })
    .collect::<Option<_>>()?;
  Some(Patch {
    point,
    weight: call1("Abs", content(&jacobian)?),
    ranges,
    known: Vec::new(),
  })
}

fn patches(region: &Expr) -> Option<Vec<Patch>> {
  let Expr::FunctionCall { name, args } = region else {
    return None;
  };
  let origin = |n: usize| vec![int(0); n];
  let one = |p: Option<Patch>| p.map(|p| vec![p]);
  match (name.as_str(), args.as_slice()) {
    ("Point", [at]) => {
      let all = points(at).or_else(|| Some(vec![coordinates(at)?]))?;
      Some(
        all
          .into_iter()
          .map(|point| Patch {
            point,
            ranges: Vec::new(),
            weight: int(1),
            known: Vec::new(),
          })
          .collect(),
      )
    }
    ("Line", [corners]) => points(corners)?.windows(2).map(simplex).collect(),
    ("Triangle" | "Tetrahedron" | "Simplex", [Expr::List(_)]) => {
      one(simplex(&points(&args[0])?))
    }
    ("Triangle", []) | ("Simplex", [Expr::Integer(1..=6)]) => {
      let n = match args.first() {
        Some(Expr::Integer(n)) => usize::try_from(*n).ok()?,
        _ => 2,
      };
      let mut corners = vec![origin(n)];
      for i in 0..n {
        let mut corner = origin(n);
        corner[i] = int(1);
        corners.push(corner);
      }
      one(simplex(&corners))
    }
    ("Polygon", [corners]) => polygon(&points(corners)?),
    ("Rectangle" | "Cuboid", _) if args.len() <= 2 => {
      let lo = match args.first() {
        Some(p) => coordinates(p)?,
        None => origin(if name == "Cuboid" { 3 } else { 2 }),
      };
      let hi = match args.get(1) {
        Some(q) => coordinates(q)?,
        None => lo
          .iter()
          .map(|c| ev(&plus2(c.clone(), int(1))))
          .collect::<Option<_>>()?,
      };
      (lo.len() == hi.len()).then(|| vec![aligned_box(&lo, &hi)])
    }
    ("Parallelogram" | "Parallelepiped", [o, vectors]) => {
      one(parallelepiped(&coordinates(o)?, &points(vectors)?))
    }
    ("Interval", _) => args
      .iter()
      .map(|span| match span {
        Expr::List(ends) if ends.len() == 2 => {
          Some(aligned_box(&ends[..1], &ends[1..]))
        }
        _ => None,
      })
      .collect(),
    ("FullRegion", [Expr::Integer(n @ 1..=6)]) => {
      let n = usize::try_from(*n).ok()?;
      let infinity = id_expr("Infinity");
      Some(vec![aligned_box(
        &vec![times2(int(-1), infinity.clone()); n],
        &vec![infinity; n],
      )])
    }
    ("Disk" | "Circle" | "Ball" | "Sphere" | "Ellipsoid" | "Annulus", _) => {
      let flat = matches!(name.as_str(), "Disk" | "Circle" | "Annulus");
      let center = match args.first() {
        Some(c) => coordinates(c)?,
        None => origin(if flat { 2 } else { 3 }),
      };
      let surface = matches!(name.as_str(), "Circle" | "Sphere");
      let angles = match args.get(2) {
        None => None,
        Some(Expr::List(ends)) if flat && ends.len() == 2 => {
          Some((ends[0].clone(), ends[1].clone()))
        }
        Some(_) => return None,
      };
      match args.get(1) {
        Some(Expr::List(r)) if name == "Annulus" && r.len() == 2 => one(round(
          &center,
          (r[0].clone(), r[1].clone()),
          false,
          None,
          angles,
        )),
        _ if name == "Annulus" => None,
        Some(Expr::List(r)) if name != "Ball" && name != "Sphere" => (r.len()
          == center.len()
          && angles.is_none()
          && !r.iter().any(|r| matches!(r, Expr::List(_))))
        .then(|| ellipsoid(&center, r, surface))
        .flatten()
        .map(|p| vec![p]),
        Some(Expr::List(_)) => None,
        r => one(round(
          &center,
          (int(0), r.cloned().unwrap_or_else(|| int(1))),
          surface,
          None,
          angles,
        )),
      }
    }
    ("Cylinder" | "Cone", _) if args.len() <= 2 => {
      let ends = match args.first() {
        Some(e) => points(e)?,
        None => {
          vec![vec![int(0), int(0), int(-1)], vec![int(0), int(0), int(1)]]
        }
      };
      let radius = args.get(1).cloned().unwrap_or_else(|| int(1));
      one(about_axis(&ends, &radius, name == "Cone"))
    }
    ("ImplicitRegion", [condition, Expr::List(vars)]) => {
      implicit(condition, vars)
    }
    ("ParametricRegion", [map, params]) => match map {
      Expr::List(parts)
        if parts.len() == 2 && matches!(parts[0], Expr::List(_)) =>
      {
        one(parametric(&parts[0], Some(&parts[1]), params))
      }
      map => one(parametric(map, None, params)),
    },
    _ => None,
  }
}

/// `f` over one patch, `f` already in terms of its parameters.
fn over_patch(f: &Expr, patch: &Patch) -> Option<Expr> {
  let mut known = patch.known.clone();
  for (p, lo, hi) in &patch.ranges {
    known.push(call("Less", vec![lo.clone(), p.clone(), hi.clone()]));
  }
  let assumptions =
    || rule_expr(id_expr("Assumptions"), call("And", known.clone()));
  let mut value = ev(&call(
    "Simplify",
    vec![times2(f.clone(), patch.weight.clone()), assumptions()],
  ))?;
  for (p, lo, hi) in patch.ranges.iter().rev() {
    let integral = ev(&call(
      "Integrate",
      vec![
        value,
        list(vec![p.clone(), lo.clone(), hi.clone()]),
        assumptions(),
      ],
    ))?;
    value = match &integral {
      Expr::FunctionCall { name, args }
        if name == "ConditionalExpression" && args.len() == 2 =>
      {
        args[0].clone()
      }
      _ => integral,
    };
    if ["Integrate", "Indeterminate"]
      .iter()
      .any(|h| crate::functions::dsolve_tools::mentions_head(&value, h))
    {
      return None;
    }
    // The square roots of one range simplify before the next.
    value = ev(&call("Simplify", vec![value, assumptions()]))?;
  }
  Some(value)
}

/// `f` with its variables, or the one standing for a whole point, at the
/// points of a patch.
fn at_point(f: &Expr, vars: &Expr, point: &[Expr]) -> Option<Expr> {
  let rules = match vars {
    Expr::List(vars) => {
      if vars.len() != point.len() {
        return None;
      }
      vars
        .iter()
        .zip(point)
        .map(|(v, x)| rule_expr(v.clone(), x.clone()))
        .collect()
    }
    v if point.len() == 1 => vec![rule_expr(v.clone(), point[0].clone())],
    v => vec![rule_expr(v.clone(), list(point.to_vec()))],
  };
  crate::evaluator::pattern_matching::apply_replace_all_ast(f, &list(rules))
    .ok()
}

/// `Integrate[f, vars ∈ region]`.
pub(crate) fn integrate_over_region(
  f: &Expr,
  vars: &Expr,
  region: &Expr,
) -> Option<Expr> {
  let mut total = Vec::new();
  for patch in patches(region)? {
    total.push(over_patch(&at_point(f, vars, &patch.point)?, &patch)?);
  }
  ev(&call1("Factor", call1("Simplify", plus(total))))
}

fn is_formula(region: &Expr) -> bool {
  matches!(region, Expr::FunctionCall { name, .. }
    if name == "ImplicitRegion" || name == "ParametricRegion")
}

/// The measure of a region given by formulas; of dimension `dim`, if one is
/// asked for.
pub(crate) fn formula_measure(
  region: &Expr,
  dim: Option<usize>,
) -> Option<Expr> {
  if !is_formula(region) {
    return None;
  }
  let patches = patches(region)?;
  if dim.is_some_and(|d| patches.iter().any(|p| p.ranges.len() != d)) {
    return None;
  }
  let mut total = Vec::new();
  for patch in &patches {
    total.push(over_patch(&int(1), patch)?);
  }
  ev(&call1("Simplify", plus(total)))
}

/// The centroid of a region given by formulas.
pub(crate) fn formula_centroid(region: &Expr) -> Option<Expr> {
  let measure = formula_measure(region, None)?;
  let patches = patches(region)?;
  let dim = patches.first()?.point.len();
  let mut center = Vec::new();
  for axis in 0..dim {
    let mut total = Vec::new();
    for patch in &patches {
      total.push(over_patch(patch.point.get(axis)?, patch)?);
    }
    center.push(ev(&call1("Simplify", div2(plus(total), measure.clone())))?);
  }
  Some(list(center))
}

/// The least and greatest value of each coordinate over an
/// `ImplicitRegion`.
pub(crate) fn formula_bounds(region: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = region else {
    return None;
  };
  let ("ImplicitRegion", [condition, vars @ Expr::List(items)]) =
    (name.as_str(), args.as_slice())
  else {
    return None;
  };
  let extreme = |head: &str, v: &Expr| {
    ev(&call(
      head,
      vec![list(vec![v.clone(), condition.clone()]), vars.clone()],
    ))
    .filter(|e| !crate::functions::dsolve_tools::mentions_head(e, head))
  };
  items
    .iter()
    .map(|v| Some(list(vec![extreme("MinValue", v)?, extreme("MaxValue", v)?])))
    .collect::<Option<Vec<_>>>()
    .map(list)
}

/// `RegionMember[region, point]` as a formula in the point's coordinates.
pub(crate) fn membership_formula(region: &Expr, point: &Expr) -> Option<Expr> {
  let point = coordinates(point)?;
  let numeric = point.iter().all(|c| try_eval_to_f64(c).is_some());
  if numeric && !is_formula(region) {
    return None;
  }
  let implicit = ev(&call(
    "RegionConvert",
    vec![region.clone(), Expr::String("Implicit".into())],
  ))?;
  let Expr::FunctionCall { name, args } = &implicit else {
    return None;
  };
  let ("ImplicitRegion", [condition, Expr::List(vars)]) =
    (name.as_str(), args.as_slice())
  else {
    return None;
  };
  if vars.len() != point.len() {
    return None;
  }
  // A description with symbols of its own is subject to their conditions.
  let mut symbols = condition.clone();
  for v in vars {
    let Expr::Identifier(v) = v else {
      return None;
    };
    symbols = crate::syntax::substitute_variable(&symbols, v, &int(0));
  }
  if ev(&call1("Variables", call("List", vec![symbols]))).is_none_or(|v| {
    !matches!(&v, Expr::List(l) if l.iter().all(|s| {
      matches!(s, Expr::Identifier(b) if b == "True" || b == "False")
    }))
  }) {
    return None;
  }
  let condition = at_point(condition, &Expr::List(vars.clone()), &point)
    .and_then(|c| ev(&c))?;
  if matches!(&condition, Expr::Identifier(b) if b == "True" || b == "False") {
    return Some(condition);
  }
  let free: Vec<Expr> = point
    .into_iter()
    .filter(|c| try_eval_to_f64(c).is_none())
    .collect();
  let free = if free.len() == 1 {
    free[0].clone()
  } else {
    call("Alternatives", free)
  };
  ev(&call(
    "And",
    vec![call("Element", vec![free, id_expr("Reals")]), condition],
  ))
}
