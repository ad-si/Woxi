//! `RegionConvert[reg, "Implicit"]` — a region as an `ImplicitRegion` in
//! the formal variables `\[FormalX]`, `\[FormalY]`, `\[FormalZ]`.

use super::*;

/// The formal coordinate symbols of a region of dimension `n` (at most 3).
fn formal_vars(n: usize) -> Option<Vec<Expr>> {
  let names = ["\\[FormalX]", "\\[FormalY]", "\\[FormalZ]"];
  if n == 0 || n > names.len() {
    return None;
  }
  names[..n]
    .iter()
    .map(|s| crate::syntax::string_to_expr(s).ok())
    .collect()
}

fn coords(e: &Expr) -> Option<Vec<Expr>> {
  match e {
    Expr::List(items) if !items.is_empty() => Some(items.to_vec()),
    _ => None,
  }
}

fn eval(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn cmp(operands: Vec<Expr>, op: ComparisonOp) -> Expr {
  let operators = vec![op; operands.len() - 1];
  Expr::Comparison {
    operands,
    operators,
  }
}

fn and_all(parts: Vec<Expr>) -> Expr {
  if parts.len() == 1 {
    return parts.into_iter().next().unwrap();
  }
  Expr::FunctionCall {
    name: "And".to_string(),
    args: parts.into(),
  }
}

fn implicit(condition: &Expr, vars: Vec<Expr>) -> Option<Expr> {
  Some(Expr::FunctionCall {
    name: "ImplicitRegion".to_string(),
    args: vec![eval(condition)?, Expr::List(vars.into())].into(),
  })
}

/// `lo_i <= x_i <= hi_i` for every axis of the box spanned by `p` and `q`.
fn box_region(p: &[Expr], q: &[Expr]) -> Option<Expr> {
  if p.len() != q.len() {
    return None;
  }
  let vars = formal_vars(p.len())?;
  let mut parts = Vec::new();
  for ((a, b), v) in p.iter().zip(q).zip(&vars) {
    let lo = eval(&call("Min", vec![a.clone(), b.clone()]))?;
    let hi = eval(&call("Max", vec![a.clone(), b.clone()]))?;
    parts.push(cmp(vec![lo, v.clone(), hi], ComparisonOp::LessEqual));
  }
  implicit(&and_all(parts), vars)
}

/// `Σ (x_i - c_i)^2 / r_i^2 <= 1` with the denominators cleared:
/// `Σ (x_i - c_i)^2 <= r^2` for a round ball.
fn ball_region(center: &[Expr], radii: &[Expr]) -> Option<Expr> {
  let vars = formal_vars(center.len())?;
  let square = |v: &Expr, c: &Expr| {
    call(
      "Power",
      vec![
        call(
          "Plus",
          vec![v.clone(), call("Times", vec![Expr::Integer(-1), c.clone()])],
        ),
        Expr::Integer(2),
      ],
    )
  };
  let round = radii.windows(2).all(|w| {
    crate::syntax::expr_to_string(&w[0]) == crate::syntax::expr_to_string(&w[1])
  });
  let condition = if round {
    let lhs = call(
      "Plus",
      vars.iter().zip(center).map(|(v, c)| square(v, c)).collect(),
    );
    let r2 = call("Power", vec![radii[0].clone(), Expr::Integer(2)]);
    cmp(vec![lhs, r2], ComparisonOp::LessEqual)
  } else {
    // Each axis term carries the product of the other axes' squared radii.
    let r2: Vec<Expr> = radii
      .iter()
      .map(|r| call("Power", vec![r.clone(), Expr::Integer(2)]))
      .collect();
    let terms: Vec<Expr> = vars
      .iter()
      .zip(center)
      .enumerate()
      .map(|(i, (v, c))| {
        let mut factors: Vec<Expr> = r2
          .iter()
          .enumerate()
          .filter(|(j, _)| *j != i)
          .map(|(_, r)| r.clone())
          .collect();
        factors.push(square(v, c));
        call("Times", factors)
      })
      .collect();
    cmp(
      vec![call("Plus", terms), call("Times", r2)],
      ComparisonOp::LessEqual,
    )
  };
  implicit(&condition, vars)
}

/// The parallelepiped `o + Σ t_i v_i`, `0 <= t_i <= 1`: the coefficients
/// `t = Inverse[{v_1, …}ᵀ] . (x - o)`, each bounded by 0 and 1.
fn parallelepiped_region(origin: &[Expr], vectors: &[Expr]) -> Option<Expr> {
  let n = origin.len();
  if vectors.len() != n {
    return None;
  }
  let vars = formal_vars(n)?;
  let columns = eval(&call(
    "Transpose",
    vec![Expr::List(vectors.to_vec().into())],
  ))?;
  let inverse = eval(&call("Inverse", vec![columns]))?;
  if !matches!(inverse, Expr::List(_)) {
    return None;
  }
  let shifted: Vec<Expr> = vars
    .iter()
    .zip(origin)
    .map(|(v, o)| {
      call(
        "Plus",
        vec![v.clone(), call("Times", vec![Expr::Integer(-1), o.clone()])],
      )
    })
    .collect();
  let t = eval(&call(
    "Expand",
    vec![call("Dot", vec![inverse, Expr::List(shifted.into())])],
  ))?;
  let Expr::List(ref ts) = t else {
    return None;
  };
  let parts = ts
    .iter()
    .map(|ti| {
      cmp(
        vec![Expr::Integer(0), ti.clone(), Expr::Integer(1)],
        ComparisonOp::LessEqual,
      )
    })
    .collect();
  implicit(&and_all(parts), vars)
}

/// The half planes on the inner side of each edge of a convex polygon with
/// rational corners, each as a comparison with positive integer
/// coefficients: `2*y >= x`, `x + y <= 1`.
fn convex_polygon_region(corners: &[Expr]) -> Option<Expr> {
  let corners: Vec<Vec<Expr>> =
    corners.iter().map(coords).collect::<Option<_>>()?;
  if corners.len() < 3 || corners.iter().any(|c| c.len() != 2) {
    return None;
  }
  let exact: Vec<(i128, i128, i128)> = {
    // Corners as integers over one denominator each.
    let mut out = Vec::new();
    for c in &corners {
      let (xn, xd) =
        crate::functions::math_ast::expr_to_rational(&eval(&c[0])?)?;
      let (yn, yd) =
        crate::functions::math_ast::expr_to_rational(&eval(&c[1])?)?;
      out.push((
        xn.checked_mul(yd)?,
        yn.checked_mul(xd)?,
        xd.checked_mul(yd)?,
      ));
    }
    out
  };
  let n = exact.len();
  let vars = formal_vars(2)?;
  let mut parts = Vec::new();
  let mut orientation = 0;
  for i in 0..n {
    let ((x1, y1, d1), (x2, y2, d2)) = (exact[i], exact[(i + 1) % n]);
    // `a x + b y + c`, zero on the edge.
    let mut a = y1.checked_mul(d2)?.checked_sub(y2.checked_mul(d1)?)?;
    let mut b = x2.checked_mul(d1)?.checked_sub(x1.checked_mul(d2)?)?;
    let mut c = x1.checked_mul(y2)?.checked_sub(x2.checked_mul(y1)?)?;
    for (x, y, d) in &exact {
      let side = a
        .checked_mul(*x)?
        .checked_add(b.checked_mul(*y)?)?
        .checked_add(c.checked_mul(*d)?)?
        .signum();
      if side != 0 {
        if orientation != 0 && side != orientation {
          return None;
        }
        orientation = side;
      }
    }
    let g = [a, b, c]
      .into_iter()
      .fold(0i128, crate::functions::math_ast::gcd_i128);
    if g == 0 {
      return None;
    }
    let sign = if orientation < 0 { -g } else { g };
    (a, b, c) = (a / sign, b / sign, c / sign);
    parts.push(half_plane(&vars, a, b, c)?);
  }
  // A triangle's edges are counted from the one that ends at its first
  // corner.
  if n == 3 {
    parts.rotate_right(1);
  }
  implicit(&and_all(parts), vars)
}

/// `a x + b y + c >= 0`, every term on the side where it is positive.
fn half_plane(vars: &[Expr], a: i128, b: i128, c: i128) -> Option<Expr> {
  let term =
    |k: i128, v: &Expr| call("Times", vec![Expr::Integer(k.abs()), v.clone()]);
  let (mut left, mut right) = (Vec::new(), Vec::new());
  for (k, v) in [(a, &vars[0]), (b, &vars[1])] {
    match k.signum() {
      1 => left.push(term(k, v)),
      -1 => right.push(term(k, v)),
      _ => {}
    }
  }
  // Without a positive variable the sum of the others is bounded above.
  let (lhs, op, rhs) = if left.is_empty() {
    (right, ComparisonOp::LessEqual, vec![Expr::Integer(c)])
  } else {
    if c != 0 || right.is_empty() {
      right.push(Expr::Integer(-c));
    }
    (left, ComparisonOp::GreaterEqual, right)
  };
  Some(cmp(
    vec![eval(&call("Plus", lhs))?, eval(&call("Plus", rhs))?],
    op,
  ))
}

fn implicit_form(region: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = region else {
    return None;
  };
  let one = || Expr::Integer(1);
  match (name.as_str(), args.as_slice()) {
    ("ImplicitRegion", [_, _]) => Some(region.clone()),
    ("BooleanRegion", [function, Expr::List(regions)]) => {
      let vars = formal_vars(2)?;
      let mut predicates = Vec::new();
      for region in regions {
        let converted = implicit_form(region)?;
        let Expr::FunctionCall { args, .. } = &converted else {
          return None;
        };
        let Expr::List(old_vars) = &args[1] else {
          return None;
        };
        if old_vars.len() != vars.len() {
          return None;
        }
        let mut condition = args[0].clone();
        for (old, new) in old_vars.iter().zip(&vars) {
          let Expr::Identifier(old) = old else {
            return None;
          };
          condition =
            crate::functions::plot::substitute_var(&condition, old, new);
        }
        predicates.push(condition);
      }
      let condition = Expr::CurriedCall {
        func: Box::new(function.clone()),
        args: predicates,
      };
      implicit(&condition, vars)
    }

    ("Rectangle", []) => {
      box_region(&[Expr::Integer(0), Expr::Integer(0)], &[one(), one()])
    }
    ("Rectangle", [p]) => {
      let p = coords(p)?;
      let q: Vec<Expr> = p
        .iter()
        .map(|c| call("Plus", vec![c.clone(), one()]))
        .collect();
      box_region(&p, &q)
    }
    ("Rectangle" | "Cuboid", [p, q]) => box_region(&coords(p)?, &coords(q)?),
    ("Cuboid", []) => box_region(
      &[Expr::Integer(0), Expr::Integer(0), Expr::Integer(0)],
      &[one(), one(), one()],
    ),
    ("Cuboid", [p]) => {
      let p = coords(p)?;
      let q: Vec<Expr> = p
        .iter()
        .map(|c| call("Plus", vec![c.clone(), one()]))
        .collect();
      box_region(&p, &q)
    }
    ("Interval", [Expr::List(ends)]) if ends.len() == 2 => {
      box_region(&ends[..1], &ends[1..])
    }
    ("Circle" | "Sphere", _) if args.len() <= 2 => {
      let solid = if name == "Circle" { "Disk" } else { "Ball" };
      let solid = implicit_form(&call(solid, args.to_vec()))?;
      let Expr::FunctionCall { args: parts, .. } = &solid else {
        return None;
      };
      let [Expr::Comparison { operands, .. }, vars] = parts.as_slice() else {
        return None;
      };
      Some(call(
        "ImplicitRegion",
        vec![cmp(operands.clone(), ComparisonOp::Equal), vars.clone()],
      ))
    }
    ("Annulus", [c, Expr::List(radii)]) if radii.len() == 2 => {
      let solid =
        implicit_form(&call("Disk", vec![c.clone(), radii[1].clone()]))?;
      let Expr::FunctionCall { args: parts, .. } = &solid else {
        return None;
      };
      let [Expr::Comparison { operands, .. }, vars] = parts.as_slice() else {
        return None;
      };
      let inner =
        eval(&call("Power", vec![radii[0].clone(), Expr::Integer(2)]))?;
      Some(call(
        "ImplicitRegion",
        vec![
          cmp(
            std::iter::once(inner)
              .chain(operands.iter().cloned())
              .collect(),
            ComparisonOp::LessEqual,
          ),
          vars.clone(),
        ],
      ))
    }
    ("Ellipsoid", [_, Expr::List(_)]) => {
      implicit_form(&call("Ball", args.to_vec()))
    }
    ("Triangle" | "Polygon", [Expr::List(corners)]) => {
      convex_polygon_region(corners)
    }
    ("Triangle", []) => implicit_form(&eval(region)?),
    ("Point", [at]) => {
      let at = coords(at)?;
      let vars = formal_vars(at.len())?;
      let parts = vars
        .iter()
        .zip(at)
        .map(|(v, a)| cmp(vec![v.clone(), a], ComparisonOp::Equal))
        .collect();
      implicit(&and_all(parts), vars)
    }
    ("Disk", []) => {
      ball_region(&[Expr::Integer(0), Expr::Integer(0)], &[one(), one()])
    }
    ("Ball", []) => ball_region(
      &[Expr::Integer(0), Expr::Integer(0), Expr::Integer(0)],
      &[one(), one(), one()],
    ),
    ("Disk" | "Ball", [c]) => {
      let c = coords(c)?;
      let r = vec![one(); c.len()];
      ball_region(&c, &r)
    }
    ("Disk" | "Ball", [c, r]) => {
      let c = coords(c)?;
      let r = match r {
        Expr::List(rs) if rs.len() == c.len() => rs.to_vec(),
        Expr::List(_) => return None,
        r => vec![r.clone(); c.len()],
      };
      ball_region(&c, &r)
    }
    ("Parallelogram" | "Parallelepiped", [o, Expr::List(vs)]) => {
      parallelepiped_region(&coords(o)?, vs)
    }
    _ => None,
  }
}

/// RegionConvert[reg, "Implicit"]; anything else stays unevaluated.
pub fn region_convert_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let [region, Expr::String(form)] = args
    && form == "Implicit"
    && let Some(result) = implicit_form(region)
  {
    return Ok(result);
  }
  Ok(crate::helpers::unevaluated("RegionConvert", args))
}
