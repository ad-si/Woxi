//! AASTriangle / ASATriangle / SASTriangle — triangle constructors that
//! return an explicit `Triangle[{{0,0}, {c,0}, {cx,cy}}]`, sharing the
//! placement wolframscript uses: vertex A at the origin, side c along the
//! positive x axis.
//!
//! Angles must be numeric (exact or real); symbolic angles would need
//! wolframscript's trig canonicalization (`AASTriangle[a, Pi/3, 1]` gives
//! `Cos[a - Pi/6] Csc[a]` forms) and are left unevaluated. Symbolic side
//! lengths pass through fine.

#[allow(unused_imports)]
use super::*;

fn eval(e: &Expr) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_expr_to_expr(e)
}

/// The numeric value of an angle argument, when it has one.
fn angle_value(e: &Expr) -> Option<f64> {
  if matches!(e, Expr::List(_)) {
    return None;
  }
  let v = try_eval_to_f64(e)?;
  v.is_finite().then_some(v)
}

/// A numeric side must be positive; a non-numeric side passes through
/// (wolframscript computes `SASTriangle[x, Pi/2, 4]` symbolically).
fn side_ok(e: &Expr) -> bool {
  if matches!(e, Expr::List(_)) {
    return false;
  }
  match try_eval_to_f64(e) {
    Some(v) => v.is_finite() && v > 0.0,
    None => true,
  }
}

/// Split an angle into (numerator, denominator) display strings when it is
/// fraction-shaped — a Rational or a product with a Rational coefficient —
/// so the ::asm message can typeset it as a 2D fraction like wolframscript.
fn fraction_parts(e: &Expr) -> Option<(String, String)> {
  match e {
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      Some((expr_to_output(&args[0]), expr_to_output(&args[1])))
    }
    // A product with a Rational coefficient — Times may appear either as a
    // FunctionCall or as an infix BinaryOp node.
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      rational_times(&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => rational_times(left, right),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => Some((expr_to_output(left), expr_to_output(right))),
    _ => None,
  }
}

/// The (numerator, denominator) strings of `coeff * rest` when `coeff` is a
/// Rational p/q: "p rest" over "q" (the coefficient 1 is not written).
fn rational_times(coeff: &Expr, rest: &Expr) -> Option<(String, String)> {
  if let Expr::FunctionCall { name, args } = coeff
    && name == "Rational"
    && args.len() == 2
  {
    let rest = expr_to_output(rest);
    let num = match &args[0] {
      Expr::Integer(1) => rest,
      p => format!("{} {}", expr_to_output(p), rest),
    };
    return Some((num, expr_to_output(&args[1])));
  }
  None
}

/// Emit `Head::asm` with wolframscript's layout: fraction angles are
/// typeset over three lines,
/// ```text
///                                     3 Pi     Pi
/// AASTriangle::asm: The sum of angles ---- and -- should be less than Pi.
///                                      4       2
/// ```
/// while inline angles (reals, integers) keep the message on one line.
fn emit_asm(head: &str, a1: &Expr, a2: &Expr) {
  let mut top = String::new();
  let mut mid = String::new();
  let mut bot = String::new();
  let mut any_fraction = false;
  let push_text =
    |top: &mut String, bot: &mut String, mid: &mut String, s: &str| {
      mid.push_str(s);
      top.push_str(&" ".repeat(s.chars().count()));
      bot.push_str(&" ".repeat(s.chars().count()));
    };
  let mut push_angle =
    |top: &mut String, bot: &mut String, mid: &mut String, e: &Expr| {
      if let Some((num, den)) = fraction_parts(e) {
        any_fraction = true;
        let w = num.chars().count().max(den.chars().count());
        let center = |s: &str| {
          let pad = (w - s.chars().count()) / 2;
          let mut out = " ".repeat(pad);
          out.push_str(s);
          out.push_str(&" ".repeat(w - pad - s.chars().count()));
          out
        };
        top.push_str(&center(&num));
        mid.push_str(&"-".repeat(w));
        bot.push_str(&center(&den));
      } else {
        let s = expr_to_output(e);
        mid.push_str(&s);
        top.push_str(&" ".repeat(s.chars().count()));
        bot.push_str(&" ".repeat(s.chars().count()));
      }
    };
  push_text(
    &mut top,
    &mut bot,
    &mut mid,
    &format!("{head}::asm: The sum of angles "),
  );
  push_angle(&mut top, &mut bot, &mut mid, a1);
  push_text(&mut top, &mut bot, &mut mid, " and ");
  push_angle(&mut top, &mut bot, &mut mid, a2);
  push_text(&mut top, &mut bot, &mut mid, " should be less than Pi.");
  if any_fraction {
    crate::emit_message(&format!(
      "{}\n{}\n{}",
      top.trim_end(),
      mid,
      bot.trim_end()
    ));
  } else {
    crate::emit_message(&mid);
  }
}

/// A symbolic (non-numeric) angle expression that can still plausibly
/// denote a scalar angle: anything but a list (a string stands for itself,
/// as a symbol does).
fn symbolic_angle_ok(e: &Expr) -> bool {
  !matches!(e, Expr::List(_))
}

/// Vertices {{0,0}, {c,0}, {cx,cy}} as an evaluated Triangle expression.
fn triangle(c: &Expr, cx: &Expr, cy: &Expr) -> Result<Expr, InterpreterError> {
  let zero = || Expr::Integer(0);
  Ok(call1(
    "Triangle",
    Expr::List(
      vec![
        Expr::List(vec![zero(), zero()].into()),
        Expr::List(vec![eval(&c.clone())?, zero()].into()),
        Expr::List(vec![eval(&cx.clone())?, eval(&cy.clone())?].into()),
      ]
      .into(),
    ),
  ))
}

/// Shared AAS/ASA core: angles α (at the origin) and β with either the side
/// a opposite α (AAS) or the included side c (ASA).
fn two_angle_triangle(
  head: &str,
  alpha: &Expr,
  beta: &Expr,
  side: &Expr,
  side_is_included: bool,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated(head, args));
  // Numeric angles must lie strictly between 0 and Pi with a sum below Pi;
  // symbolic angles evaluate symbolically (wolframscript computes
  // `AASTriangle[a, Pi/3, 1]` via its trig canonicalization).
  let (va, vb) = (angle_value(alpha), angle_value(beta));
  let angle_ok = |e: &Expr, v: Option<f64>| match v {
    // An angle of Pi or more is only caught by the sum (asm): with a
    // symbolic partner wolframscript computes the closed form anyway.
    Some(v) => v > 0.0,
    None => symbolic_angle_ok(e),
  };
  // Each bad argument is reported in the order written: npa for an angle,
  // nps for the side.
  let mut bad = false;
  for arg in args {
    // AASTriangle's side, last, is reported as an angle too.
    let (tag, what, ok) = if std::ptr::eq(arg, side) && side_is_included {
      ("nps", "The triangle side", side_ok(side))
    } else if std::ptr::eq(arg, side) {
      ("npa", "The angle", side_ok(side))
    } else {
      let v = if std::ptr::eq(arg, alpha) { va } else { vb };
      ("npa", "The angle", angle_ok(arg, v))
    };
    if !ok {
      bad = true;
      let bound = if tag == "nps" { "" } else { " less than Pi" };
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{head}::{tag}: {what} "),
        arg,
        &format!(" should be a positive number{bound}."),
      ));
    }
  }
  if let (Some(va), Some(vb)) = (va, vb)
    && va + vb >= std::f64::consts::PI
  {
    emit_asm(head, alpha, beta);
    return unevaluated();
  }
  if bad {
    return unevaluated();
  }
  // γ = Pi - α - β; law of sines for the remaining sides, written with the
  // Csc/Cot forms wolframscript displays (`c*Csc[a]*Sin[a + b]`,
  // `c*Cot[a]*Sin[b]`). Numeric angles evaluate these to the same values
  // the plain Sin-quotient forms produce.
  let gamma = plus(vec![id_expr("Pi"), neg(alpha.clone()), neg(beta.clone())]);
  let (c, cx, cy) = if side_is_included {
    // ASA: the given side is c; apex = c Sin[β]/Sin[γ] * (Cos[α], Sin[α]).
    (
      side.clone(),
      times(vec![
        side.clone(),
        call1("Cos", alpha.clone()),
        call1("Csc", gamma.clone()),
        call1("Sin", beta.clone()),
      ]),
      times(vec![
        side.clone(),
        call1("Csc", gamma),
        call1("Sin", alpha.clone()),
        call1("Sin", beta.clone()),
      ]),
    )
  } else {
    // AAS: the given side is a (opposite α); c = a Sin[γ] Csc[α],
    // apex = (a Sin[β] Cot[α], a Sin[β]).
    (
      times(vec![
        side.clone(),
        call1("Csc", alpha.clone()),
        call1("Sin", gamma),
      ]),
      times(vec![
        side.clone(),
        call1("Cot", alpha.clone()),
        call1("Sin", beta.clone()),
      ]),
      times(vec![side.clone(), call1("Sin", beta.clone())]),
    )
  };
  triangle(&c, &cx, &cy)
}

/// AASTriangle[α, β, a] — angles α, β and the side a opposite α.
/// SSSTriangle[a, b, c]: A at the origin, B at `(c, 0)`, and C at
/// `((b² + c² − a²)/(2c), 2·Area/c)` with Heron's area. A side that is not
/// positive is reported (nps), and so is each side that is not less than
/// the sum of the other two (tri, checked from the last side back).
pub fn sss_triangle_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Ok(unevaluated("SSSTriangle", args));
  }
  let (a, b, c) = (&args[0], &args[1], &args[2]);
  let mut bad = false;
  for side in args {
    if !side_ok(side) {
      bad = true;
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "SSSTriangle::nps: The triangle side ",
        side,
        " should be a positive number.",
      ));
    }
  }
  let values: Vec<Option<f64>> = args
    .iter()
    .map(|e| {
      if matches!(e, Expr::List(_)) {
        None
      } else {
        try_eval_to_f64(e).filter(|v| v.is_finite())
      }
    })
    .collect();
  if let [Some(va), Some(vb), Some(vc)] = values[..] {
    for (side, v, p, vp, q, vq) in [
      (c, vc, a, va, b, vb),
      (b, vb, c, vc, a, va),
      (a, va, b, vb, c, vc),
    ] {
      if v >= vp + vq {
        bad = true;
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "SSSTriangle::tri: The triangle side ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(side),
          crate::syntax::MessagePiece::Text(
            " should be less than the sum of sides ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(p),
          crate::syntax::MessagePiece::Text(" and ".to_string()),
          crate::syntax::MessagePiece::Expr(q),
          crate::syntax::MessagePiece::Text(".".to_string()),
        ]));
      }
    }
  }
  if bad {
    return Ok(unevaluated("SSSTriangle", args));
  }
  let sq = |e: &Expr| pow(e.clone(), Expr::Integer(2));
  let inv_2c = pow(times(vec![Expr::Integer(2), c.clone()]), Expr::Integer(-1));
  let cx = times(vec![plus(vec![neg(sq(a)), sq(b), sq(c)]), inv_2c.clone()]);
  let heron = times(vec![
    plus(vec![a.clone(), b.clone(), neg(c.clone())]),
    plus(vec![a.clone(), neg(b.clone()), c.clone()]),
    plus(vec![neg(a.clone()), b.clone(), c.clone()]),
    plus(vec![a.clone(), b.clone(), c.clone()]),
  ]);
  let cy = times(vec![call1("Sqrt", heron), inv_2c]);
  triangle(c, &cx, &cy)
}

pub fn aas_triangle_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Ok(unevaluated("AASTriangle", args));
  }
  two_angle_triangle("AASTriangle", &args[0], &args[1], &args[2], false, args)
}

/// ASATriangle[α, c, β] — angles α, β with the included side c.
pub fn asa_triangle_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Ok(unevaluated("ASATriangle", args));
  }
  two_angle_triangle("ASATriangle", &args[0], &args[2], &args[1], true, args)
}

/// SASTriangle[a, γ, b] — sides a and b enclosing the angle γ. The third
/// side comes from the law of cosines; the apex is written with the
/// (b² - a b Cos[γ])/c and a b Sin[γ]/c forms wolframscript displays.
pub fn sas_triangle_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("SASTriangle", args));
  if args.len() != 3 {
    return unevaluated();
  }
  let (a, gamma, b) = (&args[0], &args[1], &args[2]);
  // A numeric included angle must lie in (0, Pi); symbolic angles compute
  // through the law-of-cosines closed form like wolframscript.
  let vg = angle_value(gamma);
  if vg.is_some_and(|v| v <= 0.0 || v >= std::f64::consts::PI)
    || (vg.is_none() && !symbolic_angle_ok(gamma))
    || !side_ok(a)
    || !side_ok(b)
  {
    return unevaluated();
  }
  let c = call(
    "Sqrt",
    vec![plus(vec![
      pow(a.clone(), Expr::Integer(2)),
      pow(b.clone(), Expr::Integer(2)),
      times(vec![
        Expr::Integer(-2),
        a.clone(),
        b.clone(),
        call1("Cos", gamma.clone()),
      ]),
    ])],
  );
  let c_eval = eval(&c)?;
  let inv_c = pow(c_eval.clone(), Expr::Integer(-1));
  let cx = times(vec![
    plus(vec![
      pow(b.clone(), Expr::Integer(2)),
      times(vec![
        Expr::Integer(-1),
        a.clone(),
        b.clone(),
        call1("Cos", gamma.clone()),
      ]),
    ]),
    inv_c.clone(),
  ]);
  let cy = times(vec![
    a.clone(),
    b.clone(),
    call1("Sin", gamma.clone()),
    inv_c,
  ]);
  triangle(&c_eval, &cx, &cy)
}

/// TriangleMeasurement[tri, "prop"] — scalar measurements of a triangle
/// given as Triangle[{p1, p2, p3}] or a bare three-point list. Supported
/// properties: "Area" (the one-argument default), "Perimeter",
/// "Semiperimeter", "Inradius", "Circumradius". Degenerate (collinear)
/// triangles emit ::invtri; unknown properties stay silently unevaluated.
///
/// Rational-coordinate triangles match wolframscript exactly. For
/// irrational side lengths the Inradius/Circumradius values are correct but
/// wolframscript's radical canonicalization (e.g. Sqrt[1105/2]/11 for
/// Sqrt[2210]/22) is not replicated.
pub fn triangle_measurement_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("TriangleMeasurement", args));
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }
  let prop = match args.get(1) {
    None => "Area".to_string(),
    Some(Expr::String(s)) => s.clone(),
    Some(_) => return unevaluated(),
  };
  if !matches!(
    prop.as_str(),
    "Area" | "Perimeter" | "Semiperimeter" | "Inradius" | "Circumradius"
  ) {
    return unevaluated();
  }

  // Extract the three 2D vertices from Triangle[{…}] or a bare list.
  let points = match &args[0] {
    Expr::FunctionCall { name, args: targs }
      if name == "Triangle" && targs.len() == 1 =>
    {
      &targs[0]
    }
    other => other,
  };
  let Expr::List(pts) = points else {
    return unevaluated();
  };
  if pts.len() != 3 {
    return unevaluated();
  }
  let mut coords: Vec<(Expr, Expr)> = Vec::with_capacity(3);
  for p in pts {
    match p {
      Expr::List(xy) if xy.len() == 2 => {
        coords.push((xy[0].clone(), xy[1].clone()));
      }
      _ => return unevaluated(),
    }
  }

  // Signed shoelace area ×2; zero means collinear (::invtri).
  let (ax, ay) = &coords[0];
  let (bx, by) = &coords[1];
  let (cx, cy) = &coords[2];
  let diff = |u: &Expr, v: &Expr| plus(vec![u.clone(), neg(v.clone())]);
  let twice_signed_area = plus(vec![
    times(vec![diff(bx, ax), diff(cy, ay)]),
    times(vec![Expr::Integer(-1), diff(cx, ax), diff(by, ay)]),
  ]);
  let signed = eval(&twice_signed_area.clone())?;
  if try_eval_to_f64(&signed) == Some(0.0) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "TriangleMeasurement::invtri: ",
      &args[0],
      " expected to specify a nondegenerate triangle in the plane.",
    ));
    return unevaluated();
  }
  let area = times(vec![
    call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
    call1("Abs", twice_signed_area),
  ]);

  let dist = |p: &(Expr, Expr), q: &(Expr, Expr)| {
    call1(
      "Sqrt",
      plus(vec![
        pow(diff(&p.0, &q.0), Expr::Integer(2)),
        pow(diff(&p.1, &q.1), Expr::Integer(2)),
      ]),
    )
  };
  let side_a = dist(&coords[1], &coords[2]);
  let side_b = dist(&coords[0], &coords[2]);
  let side_c = dist(&coords[0], &coords[1]);
  let half = |e: Expr| {
    times(vec![
      call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      e,
    ])
  };

  let result = match prop.as_str() {
    "Area" => area,
    "Perimeter" => plus(vec![side_a, side_b, side_c]),
    // Term-wise halves so rational parts fold (1/2 + 1/2 + Sqrt[2]/2 →
    // 1 + 1/Sqrt[2], matching wolframscript's display).
    "Semiperimeter" => plus(vec![half(side_a), half(side_b), half(side_c)]),
    // r = Area / s
    "Inradius" => times(vec![
      area,
      pow(
        plus(vec![half(side_a), half(side_b), half(side_c)]),
        Expr::Integer(-1),
      ),
    ]),
    // R = a b c / (4 Area)
    "Circumradius" => times(vec![
      side_a,
      side_b,
      side_c,
      pow(times(vec![Expr::Integer(4), area]), Expr::Integer(-1)),
    ]),
    _ => unreachable!(),
  };
  eval(&result)
}
