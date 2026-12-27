//! Integrals of functions that switch between formulas.
//!
//! `Abs`, `Sign`, `Max`, `Floor`, `Mod`, `Boole` and the like follow one
//! smooth formula between the points where their argument passes a switching
//! value. The range is cut there, and each piece integrated by itself: for a
//! definite integral the values are added, for an indefinite one of `Max`,
//! `Ramp`, `Clip`, … the pieces are joined to a continuous `Piecewise`.

use crate::functions::calculus_ast::{
  is_constant_wrt, is_infinity, is_negative_infinity,
};
use crate::functions::math_ast::{
  expr_contains_head, make_rational, try_eval_to_f64,
  try_eval_to_f64_with_infinity,
};
use crate::helpers::*;
use crate::syntax::{ComparisonOp, Expr, expr_children, substitute_variable};

const MAX_POINTS: usize = 200;

fn eval(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

/// Heads whose rule-based antiderivative would jump at a switching point:
/// integration by parts takes their derivative as if they had no kink.
const KINKED: &[&str] =
  &["Max", "Min", "Ramp", "Clip", "UnitTriangle", "UnitBox"];
const STEPPED: &[&str] = &[
  "Floor",
  "Ceiling",
  "Round",
  "IntegerPart",
  "FractionalPart",
  "Mod",
];

/// Whether a call of `var` in `e` has one of the `heads`.
fn mentions(e: &Expr, heads: &[&str], var: &str) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if heads.contains(&name.as_str()))
    && !is_constant_wrt(e, var)
    || expr_children(e)
      .into_iter()
      .any(|c| mentions(c, heads, var))
}

/// Whether `e` can only be integrated piece by piece.
pub fn needs_pieces(e: &Expr, var: &str) -> bool {
  mentions(e, KINKED, var) || mentions(e, STEPPED, var)
}

/// Whether `e` is a call that switches with `var`.
fn is_switch(e: &Expr, var: &str) -> bool {
  let Expr::FunctionCall { name, args } = e else {
    return false;
  };
  let known = match name.as_str() {
    "Abs" | "RealAbs" | "Sign" | "RealSign" | "Boole" | "Floor" | "Ceiling"
    | "Round" | "IntegerPart" | "FractionalPart" | "UnitStep"
    | "HeavisideTheta" | "Ramp" | "UnitTriangle" | "UnitBox" => args.len() == 1,
    "Clip" => clip_bounds(args).is_some(),
    "Mod" => args.len() == 2 && is_constant_wrt(&args[1], var),
    "Max" | "Min" => args.len() >= 2,
    "Piecewise" => matches!(args.first(), Some(Expr::List(_))),
    _ => false,
  };
  known && !is_constant_wrt(e, var)
}

/// The bounds of `Clip[x]` or `Clip[x, {a, b}]` with numeric `a < b`.
fn clip_bounds(args: &[Expr]) -> Option<[Expr; 2]> {
  match args {
    [_] => Some([Expr::Integer(-1), Expr::Integer(1)]),
    [_, Expr::List(bounds)] if bounds.len() == 2 => {
      let (a, b) = (try_eval_to_f64(&bounds[0])?, try_eval_to_f64(&bounds[1])?);
      (a < b).then(|| [bounds[0].clone(), bounds[1].clone()])
    }
    _ => None,
  }
}

fn innermost_switches(e: &Expr, var: &str, out: &mut Vec<Expr>) -> bool {
  let mut inside = false;
  for child in expr_children(e) {
    inside |= innermost_switches(child, var, out);
  }
  if is_switch(e, var) {
    // One switch within another is left alone.
    if !out.iter().any(|o| crate::evaluator::expr_equal(o, e)) {
      out.push(e.clone());
    }
    return true;
  }
  inside
}

/// `(function, values)`: the switch changes where `function` is one of the
/// `values`, or an integer (half an odd one) when there are none.
fn switching_functions(switch: &Expr, var: &str) -> Option<Vec<(Expr, f64)>> {
  let Expr::FunctionCall { name, args } = switch else {
    return None;
  };
  // The second part is the distance of the levels, 0 for a single one.
  Some(match name.as_str() {
    "Abs" | "RealAbs" | "Sign" | "RealSign" | "UnitStep" | "HeavisideTheta"
    | "Ramp" => {
      vec![(args[0].clone(), 0.0)]
    }
    "Clip" => clip_bounds(args)?
      .into_iter()
      .map(|bound| (minus2(args[0].clone(), bound), 0.0))
      .collect(),
    "UnitTriangle" => (-1..=1)
      .map(|k| (plus2(args[0].clone(), Expr::Integer(k)), 0.0))
      .collect(),
    "UnitBox" => [-1, 1]
      .into_iter()
      .map(|k| (plus2(args[0].clone(), make_rational(k, 2)), 0.0))
      .collect(),
    "Floor" | "Ceiling" | "IntegerPart" | "FractionalPart" => {
      vec![(args[0].clone(), 1.0)]
    }
    "Round" => vec![(
      plus2(
        args[0].clone(),
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      ),
      1.0,
    )],
    "Mod" => vec![(div2(args[0].clone(), args[1].clone()), 1.0)],
    "Max" | "Min" => {
      let mut all = Vec::new();
      for (i, a) in args.iter().enumerate() {
        for b in &args[..i] {
          all.push((minus2(a.clone(), b.clone()), 0.0));
        }
      }
      all
    }
    "Piecewise" => {
      let mut all = Vec::new();
      for (_, condition) in piecewise_parts(args)? {
        boundaries(condition, var, &mut all)?;
      }
      all.into_iter().map(|d| (d, 0.0)).collect()
    }
    "Boole" => {
      let mut all = Vec::new();
      boundaries(&args[0], var, &mut all)?;
      all.into_iter().map(|d| (d, 0.0)).collect()
    }
    _ => return None,
  })
}

/// The `(value, condition)` pairs of a `Piecewise`.
fn piecewise_parts(args: &[Expr]) -> Option<Vec<(&Expr, &Expr)>> {
  let Expr::List(pairs) = args.first()? else {
    return None;
  };
  pairs
    .iter()
    .map(|pair| match pair {
      Expr::List(p) if p.len() == 2 => Some((&p[0], &p[1])),
      _ => None,
    })
    .collect()
}

/// The differences of the two sides of every comparison in a condition.
fn boundaries(condition: &Expr, var: &str, out: &mut Vec<Expr>) -> Option<()> {
  if is_constant_wrt(condition, var) {
    return Some(());
  }
  match condition {
    Expr::Comparison { operands, .. } => {
      for pair in operands.windows(2) {
        out.push(minus2(pair[0].clone(), pair[1].clone()));
      }
      Some(())
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "And" | "Or" | "Not" | "Xor") =>
    {
      args.iter().try_for_each(|a| boundaries(a, var, out))
    }
    Expr::FunctionCall { name, args } if name == "Inequality" => {
      let sides: Vec<&Expr> = args.iter().step_by(2).collect();
      for pair in sides.windows(2) {
        out.push(minus2(pair[0].clone(), pair[1].clone()));
      }
      Some(())
    }
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => expr_children(condition)
      .into_iter()
      .try_for_each(|a| boundaries(a, var, out)),
    _ => None,
  }
}

/// The points of `[lo, hi]` where `g` is `level`.
fn solutions(
  g: &Expr,
  level: i128,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Vec<Expr>> {
  let equation = Expr::Comparison {
    operands: vec![g.clone(), Expr::Integer(level)],
    operators: vec![ComparisonOp::Equal],
  };
  let mut parts = vec![equation];
  let x = id_expr(var);
  if !is_negative_infinity(lo) {
    parts.push(Expr::Comparison {
      operands: vec![x.clone(), lo.clone()],
      operators: vec![ComparisonOp::GreaterEqual],
    });
  }
  if !is_infinity(hi) {
    parts.push(Expr::Comparison {
      operands: vec![x.clone(), hi.clone()],
      operators: vec![ComparisonOp::LessEqual],
    });
  }
  let solved = eval(&call(
    "Solve",
    vec![call("And", parts), x, id_expr("Reals")],
  ))?;
  let Expr::List(rules) = &solved else {
    return None;
  };
  rules
    .iter()
    .map(|r| match r {
      Expr::List(rule) => match rule.as_slice() {
        [Expr::Rule { replacement, .. }]
          if try_eval_to_f64(replacement).is_some() =>
        {
          Some(replacement.as_ref().clone())
        }
        _ => None,
      },
      _ => None,
    })
    .collect()
}

/// The formula a switch follows around the point `at`.
fn formula(switch: &Expr, var: &str, at: f64) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = switch else {
    return None;
  };
  let value = |e: &Expr| {
    try_eval_to_f64(&eval(&substitute_variable(e, var, &Expr::Real(at)))?)
  };
  let holds = |condition: &Expr| match eval(&substitute_variable(
    condition,
    var,
    &Expr::Real(at),
  ))? {
    Expr::Identifier(ref t) if t == "True" => Some(true),
    Expr::Identifier(ref t) if t == "False" => Some(false),
    _ => None,
  };
  let argument = &args[0];
  let whole = |v: f64| Expr::Integer(v as i128);
  Some(match name.as_str() {
    "Abs" | "RealAbs" => {
      if value(argument)? < 0.0 {
        neg(argument.clone())
      } else {
        argument.clone()
      }
    }
    "Sign" | "RealSign" => whole(value(argument)?.signum()),
    "UnitStep" | "HeavisideTheta" => whole(f64::from(value(argument)? > 0.0)),
    "Ramp" => {
      if value(argument)? > 0.0 {
        argument.clone()
      } else {
        Expr::Integer(0)
      }
    }
    "Clip" => {
      let [low, high] = clip_bounds(args)?;
      let v = value(argument)?;
      if v < try_eval_to_f64(&low)? {
        low
      } else if v > try_eval_to_f64(&high)? {
        high
      } else {
        argument.clone()
      }
    }
    "UnitTriangle" => match value(argument)? {
      v if v.abs() > 1.0 => Expr::Integer(0),
      v if v < 0.0 => plus2(Expr::Integer(1), argument.clone()),
      _ => minus2(Expr::Integer(1), argument.clone()),
    },
    "UnitBox" => whole(f64::from(value(argument)?.abs() < 0.5)),
    "Floor" => whole(value(argument)?.floor()),
    "Ceiling" => whole(value(argument)?.ceil()),
    "Round" => whole(value(argument)?.round()),
    "IntegerPart" => whole(value(argument)?.trunc()),
    "FractionalPart" => {
      minus2(argument.clone(), whole(value(argument)?.trunc()))
    }
    "Mod" => {
      let turns = (value(argument)? / value(&args[1])?).floor();
      minus2(argument.clone(), times2(whole(turns), args[1].clone()))
    }
    "Max" | "Min" => {
      let mut best = argument;
      for other in &args[1..] {
        let (a, b) = (value(best)?, value(other)?);
        if (name == "Max" && b > a) || (name == "Min" && b < a) {
          best = other;
        }
      }
      best.clone()
    }
    "Boole" => whole(f64::from(holds(argument)?)),
    "Piecewise" => {
      for (value, condition) in piecewise_parts(args)? {
        if holds(condition)? {
          return Some(value.clone());
        }
      }
      args.get(1).cloned().unwrap_or(Expr::Integer(0))
    }
    _ => return None,
  })
}

fn replaced(e: &Expr, from: &Expr, to: &Expr) -> Expr {
  crate::functions::polynomial_ast::solve::substitute_expr(e, from, to)
}

/// `Integrate[f, {var, lo, hi}]` over the pieces between the switching
/// points. `None` when `f` has no switch or a piece stays unsolved.
pub fn integrate_between_switches(
  f: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Expr> {
  let mut switches = Vec::new();
  innermost_switches(f, var, &mut switches);
  if switches.is_empty() {
    return None;
  }
  let (from, to) = (
    try_eval_to_f64_with_infinity(lo)?,
    try_eval_to_f64_with_infinity(hi)?,
  );
  if from.partial_cmp(&to) != Some(std::cmp::Ordering::Less) {
    return None;
  }
  silently(|| {
    let mut terms = Vec::new();
    for (start, end, on_piece) in
      pieces(f, var, (lo, from), (hi, to), &switches)?
    {
      let range = Expr::List(vec![id_expr(var), start, end].into());
      let value = eval(&call("Integrate", vec![on_piece, range]))?;
      if expr_contains_head(&value, "Integrate") {
        return None;
      }
      terms.push(value);
    }
    eval(&call1("Together", plus(terms)))
  })
}

fn silently<T>(f: impl FnOnce() -> T) -> T {
  let snapshot = crate::snapshot_warnings();
  crate::push_quiet();
  let result = f();
  crate::pop_quiet();
  crate::restore_warnings(snapshot);
  result
}

/// The continuous antiderivative of an integrand with `Max`, `Ramp`, `Clip`
/// and the like, as a `Piecewise` of one formula per piece. `None` with
/// `Floor` and other steps that switch without end.
pub fn primitive_between_switches(f: &Expr, var: &str) -> Option<Expr> {
  if mentions(f, STEPPED, var) {
    return None;
  }
  let mut switches = Vec::new();
  innermost_switches(f, var, &mut switches);
  let infinity = id_expr("Infinity");
  silently(|| {
    // Neighbors with the same formula are one piece.
    let mut parts: Vec<(Expr, Expr, Expr)> = Vec::new();
    for (start, end, on_piece) in pieces(
      f,
      var,
      (&neg(infinity.clone()), f64::NEG_INFINITY),
      (&infinity, f64::INFINITY),
      &switches,
    )? {
      match parts.last_mut() {
        Some(last) if crate::evaluator::expr_equal(&last.2, &on_piece) => {
          last.1 = end;
        }
        _ => parts.push((start, end, on_piece)),
      }
    }
    let x = id_expr(var);
    let at = |e: &Expr, point: &Expr| eval(&substitute_variable(e, var, point));
    let mut cases = Vec::new();
    let mut previous: Option<Expr> = None;
    let count = parts.len();
    for (i, (start, end, on_piece)) in parts.into_iter().enumerate() {
      let mut value = eval(&call("Integrate", vec![on_piece, x.clone()]))?;
      if expr_contains_head(&value, "Integrate") {
        return None;
      }
      if let Some(previous) = &previous {
        let step = minus2(at(previous, &start)?, at(&value, &start)?);
        value = eval(&plus2(value, step))?;
      }
      previous = Some(value.clone());
      if i + 1 == count {
        if cases.is_empty() {
          return Some(value);
        }
        return eval(&call("Piecewise", vec![Expr::List(cases.into()), value]));
      }
      let condition = if i == 0 {
        Expr::Comparison {
          operands: vec![x.clone(), end],
          operators: vec![ComparisonOp::LessEqual],
        }
      } else {
        Expr::Comparison {
          operands: vec![start, x.clone(), end],
          operators: vec![ComparisonOp::Less, ComparisonOp::LessEqual],
        }
      };
      cases.push(Expr::List(vec![value, condition].into()));
    }
    None
  })
}

/// `(start, end, formula)` of every piece of `f` between the switching points
/// of `switches`.
fn pieces(
  f: &Expr,
  var: &str,
  (lo, from): (&Expr, f64),
  (hi, to): (&Expr, f64),
  switches: &[Expr],
) -> Option<Vec<(Expr, Expr, Expr)>> {
  let mut points: Vec<(f64, Expr)> = Vec::new();
  for switch in switches {
    for (g, step) in switching_functions(switch, var)? {
      let levels: Vec<i128> = if step == 0.0 {
        vec![0]
      } else {
        if !from.is_finite() || !to.is_finite() {
          return None;
        }
        // The levels `g` takes, seen at sample points.
        let mut least = f64::INFINITY;
        let mut greatest = f64::NEG_INFINITY;
        for i in 0..=64 {
          let x = from + (to - from) * f64::from(i) / 64.0;
          let v = try_eval_to_f64(&eval(&substitute_variable(
            &g,
            var,
            &Expr::Real(x),
          ))?)?;
          least = least.min(v);
          greatest = greatest.max(v);
        }
        if greatest - least > MAX_POINTS as f64 {
          return None;
        }
        (least.floor() as i128 - 1..=greatest.ceil() as i128 + 1).collect()
      };
      for level in levels {
        for point in solutions(&g, level, var, lo, hi)? {
          let at = try_eval_to_f64(&point)?;
          if at > from && at < to {
            points.push((at, point));
          }
        }
      }
    }
  }
  if points.len() > MAX_POINTS {
    return None;
  }
  points.sort_by(|a, b| a.0.total_cmp(&b.0));
  points.dedup_by(|a, b| (a.0 - b.0).abs() <= 1e-12 * (1.0 + b.0.abs()));
  let mut ends = vec![(from, lo.clone())];
  ends.extend(points);
  ends.push((to, hi.clone()));
  let mut terms = Vec::new();
  for pair in ends.windows(2) {
    let ((a, start), (b, end)) = (&pair[0], &pair[1]);
    let middle = match (a.is_finite(), b.is_finite()) {
      (true, true) => a + (b - a) * 0.4637,
      (true, false) => a + 1.4637,
      (false, true) => b - 1.4637,
      (false, false) => 0.4637,
    };
    let mut on_piece = f.clone();
    for switch in switches {
      // An outer switch may hold inner ones that are replaced already.
      let formula = formula(switch, var, middle)?;
      on_piece = replaced(&on_piece, switch, &formula);
    }
    let on_piece = eval(&on_piece)?;
    let mut left = Vec::new();
    innermost_switches(&on_piece, var, &mut left);
    if !left.is_empty() {
      return None;
    }
    terms.push((start.clone(), end.clone(), on_piece));
  }
  Some(terms)
}
