//! Singular points inside the range of a definite integral.
//!
//! `Integrate[f, {x, a, b}]` is computed as `F(b) - F(a)` from an
//! antiderivative `F`. That is only right when `F` is continuous on `[a, b]`.
//! An antiderivative such as `-ArcCot[Sinh[x]]` (for `1/Cosh[x]`) jumps by
//! `Pi` at `x = 0`, and one such as `-1/x` (for `1/x^2`) has a pole there, in
//! which case the integral diverges.
//!
//! [`check_singular_points`] finds the real points of `[a, b]` where the
//! integrand or the antiderivative can be singular: the zeros of the bases
//! of negative powers, of the arguments of `Log`, of `Cos` for `Tan` and
//! `Sec`, and so on. At each one it compares the one-sided limits of `F`:
//! an infinite limit means the integral diverges, a finite jump is added to
//! `F(b) - F(a)` as a correction.

use crate::syntax::{BinaryOperator, Expr};

/// What the singular points of `[a, b]` mean for `F(b) - F(a)`.
pub enum SingularCheck {
  /// No point changes `F(b) - F(a)`.
  Continuous,
  /// The sum of the jumps of `F` to add to `F(b) - F(a)`.
  Jumps(Expr),
  /// The integral diverges at a point of the range.
  Divergent,
  /// A point was found but its effect could not be determined exactly.
  Unknown,
}

/// The largest number of candidate expressions or points examined; beyond
/// that the check gives up rather than slow down every definite integral.
const MAX_CANDIDATES: usize = 16;
const MAX_POINTS: usize = 64;
const SAMPLES: usize = 400;

fn call(name: &str, args: Vec<Expr>) -> Expr {
  Expr::FunctionCall {
    name: name.to_string(),
    args: args.into(),
  }
}

fn eval(e: &Expr) -> Option<Expr> {
  let snapshot = crate::snapshot_warnings();
  crate::push_quiet();
  let value = crate::evaluator::evaluate_expr_to_expr(e);
  crate::pop_quiet();
  crate::restore_warnings(snapshot);
  value.ok()
}

/// The complex value of `e` with `var` set to the real number `x`.
fn value_at(e: &Expr, var: &str, x: f64) -> Option<(f64, f64)> {
  let point = crate::syntax::substitute_variable(e, var, &Expr::Real(x));
  let value = eval(&call("N", vec![point]))?;
  complex_value(&value)
}

fn complex_value(value: &Expr) -> Option<(f64, f64)> {
  if let Some(v) = crate::functions::math_ast::try_eval_to_f64(value) {
    return v.is_finite().then_some((v, 0.0));
  }
  crate::functions::math_ast::try_extract_complex_float(value)
    .filter(|(re, im)| re.is_finite() && im.is_finite())
}

/// The real value of `e` with `var` set to `x`, if it is real.
fn real_at(e: &Expr, var: &str, x: f64) -> Option<f64> {
  let (re, im) = value_at(e, var, x)?;
  (im.abs() <= 1e-12 * (1.0 + re.abs())).then_some(re)
}

fn numeric_exponent(e: &Expr) -> Option<f64> {
  crate::functions::math_ast::try_eval_to_f64(e)
}

/// Collect the expressions whose real zeros are candidate singular points.
fn collect_candidates(e: &Expr, var: &str, out: &mut Vec<Expr>) {
  if crate::functions::calculus_ast::is_constant_wrt(e, var) {
    return;
  }
  let mut push = |g: Expr| {
    if !crate::functions::calculus_ast::is_constant_wrt(&g, var)
      && !out.iter().any(|o| {
        crate::syntax::expr_to_string(o) == crate::syntax::expr_to_string(&g)
      })
    {
      out.push(g);
    }
  };
  let plus =
    |u: &Expr, c: i128| call("Plus", vec![u.clone(), Expr::Integer(c)]);
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if numeric_exponent(right).is_some_and(|p| p < 0.0) => {
      push((**left).clone());
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      right,
      ..
    } => push((**right).clone()),
    Expr::FunctionCall { name, args } => match (name.as_str(), args.len()) {
      ("Power", 2) if numeric_exponent(&args[1]).is_some_and(|p| p < 0.0) => {
        push(args[0].clone());
      }
      ("Log" | "ArcCot", 1) => push(args[0].clone()),
      ("Tan" | "Sec", 1) => push(call("Cos", vec![args[0].clone()])),
      ("Cot" | "Csc", 1) => push(call("Sin", vec![args[0].clone()])),
      ("Coth" | "Csch", 1) => push(call("Sinh", vec![args[0].clone()])),
      ("ArcTanh", 1) => {
        push(plus(&args[0], -1));
        push(plus(&args[0], 1));
      }
      // ArcCoth also steps by I Pi across its cut at 0 (`ArcCoth[Sin[x]]`
      // for `Sec[x]`).
      ("ArcCoth", 1) => {
        push(args[0].clone());
        push(plus(&args[0], -1));
        push(plus(&args[0], 1));
      }
      _ => {}
    },
    _ => {}
  }
  for child in crate::syntax::expr_children(e) {
    collect_candidates(child, var, out);
  }
}

/// Maps the parameter `t ∈ [0, 1]` onto the range `[l, h]`, which may be
/// infinite at either end.
struct RangeMap {
  l: f64,
  h: f64,
}

impl RangeMap {
  fn at(&self, t: f64) -> f64 {
    match (self.l.is_finite(), self.h.is_finite()) {
      (true, true) => self.l + (self.h - self.l) * t,
      (true, false) => self.l + t / (1.0 - t),
      (false, true) => self.h - (1.0 - t) / t,
      (false, false) => (std::f64::consts::PI * (t - 0.5)).tan(),
    }
  }
}

/// The real zeros of `g` in `[l, h]`, found from sign changes and from local
/// minima of `|g|` (zeros of even multiplicity) on a sample grid.
fn real_zeros(g: &Expr, var: &str, map: &RangeMap) -> Option<Vec<f64>> {
  let ts: Vec<f64> = (0..=SAMPLES)
    .map(|i| i as f64 / SAMPLES as f64)
    .filter(|t| map.at(*t).is_finite())
    .collect();
  // Machine-float evaluation when the expression compiles, which keeps the
  // scan cheap inside a repeated (multi-dimensional) `NIntegrate`.
  let compiled = crate::functions::polynomial_ast::solve::compile_numeric(
    g,
    &[var.to_string()],
  );
  let real = |x: f64| -> Option<f64> {
    match &compiled {
      Some(node) => Some(node.eval(&[x])).filter(|v| v.is_finite()),
      None => real_at(g, var, x),
    }
  };
  let vals: Vec<Option<f64>> = ts.iter().map(|t| real(map.at(*t))).collect();
  // An expression that is nowhere numeric (another free symbol) has no
  // zeros that can be located.
  if vals.iter().all(Option::is_none) {
    return Some(Vec::new());
  }
  let gt = |t: f64| real(map.at(t));
  let tiny = |v: f64| v.abs() < 1e-9;
  let mut zeros = Vec::new();
  for i in 0..ts.len() {
    let Some(v) = vals[i] else { continue };
    if v == 0.0 {
      zeros.push(map.at(ts[i]));
      continue;
    }
    // A sign change on [t_i, t_{i+1}]: bisect.
    if let Some(Some(w)) = vals.get(i + 1)
      && *w != 0.0
      && v.signum() != w.signum()
    {
      let (mut a, mut b, mut va) = (ts[i], ts[i + 1], v);
      for _ in 0..80 {
        let m = f64::midpoint(a, b);
        let Some(vm) = gt(m) else { break };
        if vm == 0.0 {
          (a, b) = (m, m);
          break;
        }
        if vm.signum() == va.signum() {
          (a, va) = (m, vm);
        } else {
          b = m;
        }
      }
      let m = f64::midpoint(a, b);
      // A sign change through a pole (`Tan[x]`) is not a zero.
      if gt(m).is_some_and(tiny) {
        zeros.push(map.at(m));
      }
      continue;
    }
    // A local minimum of |g| that touches zero.
    if i > 0
      && let (Some(Some(u)), Some(Some(w))) = (vals.get(i - 1), vals.get(i + 1))
      && v.abs() < u.abs()
      && v.abs() <= w.abs()
      && u.signum() == v.signum()
      && w.signum() == v.signum()
    {
      let (mut a, mut b) = (ts[i - 1], ts[i + 1]);
      let phi = 0.5 * (5f64.sqrt() - 1.0);
      for _ in 0..120 {
        let c = b - phi * (b - a);
        let d = a + phi * (b - a);
        match (gt(c), gt(d)) {
          (Some(fc), Some(fd)) if fc.abs() < fd.abs() => b = d,
          (Some(_), Some(_)) => a = c,
          _ => break,
        }
      }
      let m = f64::midpoint(a, b);
      if gt(m).is_some_and(|v| v.abs() < 1e-12) {
        zeros.push(map.at(m));
      }
    }
    if zeros.len() > MAX_POINTS {
      return None;
    }
  }
  Some(zeros)
}

/// `p/q` with `q <= max_q` within `tol` of `x`, from its continued fraction.
fn small_rational(x: f64, max_q: i128, tol: f64) -> Option<(i128, i128)> {
  if !x.is_finite() || x.abs() > 1e12 {
    return None;
  }
  let (mut h0, mut h1, mut k0, mut k1) = (0i128, 1i128, 1i128, 0i128);
  let mut r = x;
  for _ in 0..40 {
    let a = r.floor();
    let ai = a as i128;
    let (h2, k2) = (ai * h1 + h0, ai * k1 + k0);
    if k2 > max_q {
      break;
    }
    (h0, h1, k0, k1) = (h1, h2, k1, k2);
    if (x - h1 as f64 / k1 as f64).abs() <= tol {
      return Some((h1, k1));
    }
    let frac = r - a;
    if frac.abs() < 1e-15 {
      break;
    }
    r = 1.0 / frac;
  }
  None
}

fn rational_expr(p: i128, q: i128) -> Expr {
  crate::functions::math_ast::make_rational_expr(
    &num_bigint::BigInt::from(p),
    &num_bigint::BigInt::from(q),
  )
}

/// An exact real number equal to the numeric zero `x` of `g`: a solution
/// from `Solve` for a polynomial, or a rational, a rational multiple of
/// `Pi`, or the square root of a rational.
fn exact_zero(g: &Expr, var: &str, x: f64) -> Option<Expr> {
  let close = |e: &Expr| {
    eval(&call("N", vec![e.clone()]))
      .and_then(|v| crate::functions::math_ast::try_eval_to_f64(&v))
      .is_some_and(|v| (v - x).abs() <= 1e-8 * (1.0 + x.abs()))
  };
  let vanishes = |c: &Expr| {
    let at = crate::syntax::substitute_variable(g, var, c);
    eval(&call("N", vec![at, Expr::Integer(30)]))
      .and_then(|v| complex_value(&v))
      .is_some_and(|(re, im)| re.abs() < 1e-20 && im.abs() < 1e-20)
  };
  let polynomial = matches!(
    eval(&call("PolynomialQ", vec![g.clone(), Expr::Identifier(var.into())])),
    Some(Expr::Identifier(ref t)) if t == "True"
  );
  if polynomial {
    let eq = Expr::Comparison {
      operands: vec![g.clone(), Expr::Integer(0)],
      operators: vec![crate::syntax::ComparisonOp::Equal],
    };
    let solved = eval(&call("Solve", vec![eq, Expr::Identifier(var.into())]));
    if let Some(Expr::List(sols)) = &solved {
      for sol in sols {
        if let Expr::List(rules) = sol
          && let Some(Expr::Rule { replacement, .. }) = rules.first()
          && close(replacement)
        {
          return Some((**replacement).clone());
        }
      }
    }
  }
  let mut candidates = Vec::new();
  if let Some((p, q)) = small_rational(x, 1000, 1e-10 * (1.0 + x.abs())) {
    candidates.push(rational_expr(p, q));
  }
  if let Some((p, q)) =
    small_rational(x / std::f64::consts::PI, 60, 1e-10 * (1.0 + x.abs()))
  {
    candidates.push(call(
      "Times",
      vec![rational_expr(p, q), Expr::Identifier("Pi".into())],
    ));
  }
  if let Some((p, q)) = small_rational(x * x, 1000, 1e-9 * (1.0 + x * x)) {
    let root = call("Sqrt", vec![rational_expr(p, q)]);
    let signed = if x < 0.0 {
      call("Times", vec![Expr::Integer(-1), root])
    } else {
      root
    };
    candidates.push(signed);
  }
  candidates
    .into_iter()
    .filter_map(|c| eval(&c))
    .find(|c| close(c) && vanishes(c))
}

fn is_exact(e: &Expr) -> bool {
  !matches!(e, Expr::Real(_) | Expr::BigFloat(..))
    && crate::syntax::expr_children(e).into_iter().all(is_exact)
}

/// The one-sided limit of `f` at `p` from below (`from_below`) or above.
fn one_sided_limit(
  f: &Expr,
  var: &str,
  p: &Expr,
  from_below: bool,
) -> Option<Expr> {
  let dir = if from_below { "FromBelow" } else { "FromAbove" };
  let limit = call(
    "Limit",
    vec![
      f.clone(),
      Expr::Rule {
        pattern: Box::new(Expr::Identifier(var.into())),
        replacement: Box::new(p.clone()),
      },
      Expr::Rule {
        pattern: Box::new(Expr::Identifier("Direction".into())),
        replacement: Box::new(Expr::String(dir.into())),
      },
    ],
  );
  let value = eval(&limit)?;
  (!matches!(&value, Expr::FunctionCall { name, .. } if name == "Limit"))
    .then_some(value)
}

/// `z` as an exact multiple `r Pi` or `r I Pi` with a small rational `r`,
/// within `tol`.
fn recognize_jump(z: (f64, f64), tol: f64) -> Option<Expr> {
  let pi = std::f64::consts::PI;
  let (re, im) = z;
  let part = |v: f64| -> Option<Expr> {
    if v.abs() < tol {
      return Some(Expr::Integer(0));
    }
    let (p, q) = small_rational(v / pi, 12, tol)?;
    Some(call(
      "Times",
      vec![rational_expr(p, q), Expr::Identifier("Pi".into())],
    ))
  };
  let (r, i) = (part(re)?, part(im)?);
  eval(&call(
    "Plus",
    vec![r, call("Times", vec![Expr::Identifier("I".into()), i])],
  ))
}

/// How `F` behaves at the point `p` (numerically `x`) of `[a, b]`.
enum PointKind {
  Continuous,
  Jump(Expr),
  Divergent,
  Unknown,
}

/// The change of `F` across `p` that `F(b) - F(a)` misses, oriented from
/// below to above: `F(p-) - F(p+)` for an interior point, `F(b-) - F(b)` at
/// the upper end `b` and `F(a) - F(a+)` at the lower end `a`.
fn examine_point(
  f: &Expr,
  antideriv: &Expr,
  var: &str,
  p: &Expr,
  x: f64,
  below: bool,
  above: bool,
) -> PointKind {
  let scale = 1.0 + x.abs();
  let at = |dx: f64| value_at(antideriv, var, x + dx * scale);
  let sub = |e: Expr| -> Option<(f64, f64)> {
    let point = crate::syntax::substitute_variable(antideriv, var, &e);
    eval(&call("N", vec![point])).and_then(|v| complex_value(&v))
  };
  let diff = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0, a.1 - b.1);
  let norm = |z: (f64, f64)| z.0.hypot(z.1);
  let limit_below = std::cell::OnceCell::new();
  let limit_above = std::cell::OnceCell::new();
  let limit = |from_below: bool| -> &Option<Expr> {
    let cell = if from_below {
      &limit_below
    } else {
      &limit_above
    };
    cell.get_or_init(|| one_sided_limit(antideriv, var, p, from_below))
  };
  // Each side's value approached at shrinking distances, with an estimate
  // of its distance from the limit. `None` when the values neither settle
  // geometrically nor converge to an exact finite one-sided limit (a pole
  // or a logarithmic singularity).
  let side = |sign: f64| -> Option<((f64, f64), f64)> {
    let v1 = at(sign * 1e-4)?;
    let v2 = at(sign * 1e-6)?;
    let v3 = at(sign * 1e-8)?;
    let (d1, d2) = (norm(diff(v1, v2)), norm(diff(v2, v3)));
    if norm(v3) >= 1e6 {
      return None;
    }
    if d2 <= 1e-12 * (1.0 + norm(v3)) {
      return Some((v3, d2));
    }
    let r = d2 / d1;
    if r < 0.5 {
      return Some((v3, d2 * r / (1.0 - r) + 1e-12));
    }
    // Slow convergence, as for `x^(1/7)` or `-1/Log[x]` at 0, cannot be
    // extrapolated from three samples. Take the exact one-sided limit
    // instead, provided the samples visibly converge to it: their steps
    // shrink and every sample is closer to it than the one before, with
    // the last step heading towards it.
    if r >= 0.98 {
      return None;
    }
    let l = limit(sign < 0.0).as_ref().filter(|l| is_exact(l))?;
    let lv =
      eval(&call("N", vec![l.clone()])).and_then(|e| complex_value(&e))?;
    let (e1, e2, e3) =
      (norm(diff(v1, lv)), norm(diff(v2, lv)), norm(diff(v3, lv)));
    let step = diff(v3, v2);
    let rest = diff(lv, v3);
    let towards = step.0 * rest.0 + step.1 * rest.1 > 0.0;
    (e1 > e2 && e2 > e3 && (towards || e3 <= 1e-12 * (1.0 + norm(lv))))
      .then_some((lv, 1e-12 * (1.0 + norm(lv))))
  };
  let lower = if below { side(-1.0) } else { None };
  let upper = if above { side(1.0) } else { None };
  let at_p = if below && above { None } else { sub(p.clone()) };
  let bounded = |s: &Option<((f64, f64), f64)>| s.is_some();
  // The numeric jump this point adds, and its uncertainty.
  let err = lower.map_or(0.0, |s| s.1) + upper.map_or(0.0, |s| s.1);
  let numeric_jump = match (below && above, below) {
    (true, _) if bounded(&lower) && bounded(&upper) => {
      Some(diff(lower.unwrap().0, upper.unwrap().0))
    }
    (false, true) if bounded(&lower) => at_p.map(|v| diff(lower.unwrap().0, v)),
    (false, false) if bounded(&upper) => {
      at_p.map(|v| diff(v, upper.unwrap().0))
    }
    _ => None,
  };
  if let Some(j) = numeric_jump
    && norm(j) < 1e-6 * scale + 10.0 * err
  {
    return PointKind::Continuous;
  }
  // An endpoint where `F` itself is not a number but tends to a finite
  // value from inside is handled by the substitution or limit at the bound.
  if !(below && above)
    && at_p.is_none()
    && bounded(if below { &lower } else { &upper })
  {
    return PointKind::Continuous;
  }
  // A principal value approaches both sides at the same distance.
  if below
    && above
    && numeric_jump.is_none()
    && crate::functions::integrate_poles::options().principal_value
  {
    return match crate::functions::integrate_poles::symmetric_jump(
      f,
      var,
      p,
      |dx| at(-dx).zip(at(dx)).map(|(l, u)| diff(l, u)),
    ) {
      Some(Expr::Integer(0)) => PointKind::Continuous,
      Some(jump) => PointKind::Jump(jump),
      None => PointKind::Divergent,
    };
  }
  let limit_below = if below { limit(true).clone() } else { None };
  let limit_above = if above { limit(false).clone() } else { None };
  let nonfinite = |l: &Option<Expr>| {
    l.as_ref()
      .is_some_and(crate::functions::calculus_ast::is_nonfinite_result)
  };
  // An infinite limit on a side inside the range: the integral diverges.
  if nonfinite(&limit_below) || nonfinite(&limit_above) {
    return PointKind::Divergent;
  }
  let Some(nj) = numeric_jump else {
    return PointKind::Unknown;
  };
  // An exact jump from the one-sided limits, when they agree with the
  // numeric values.
  let exact_side = |l: &Option<Expr>, s: &Option<((f64, f64), f64)>| {
    let l = l.as_ref()?;
    let (v, _) = (*s)?;
    let lv =
      eval(&call("N", vec![l.clone()])).and_then(|e| complex_value(&e))?;
    (is_exact(l) && norm(diff(lv, v)) < 1e-6 * (1.0 + norm(v)) + 10.0 * err)
      .then(|| l.clone())
  };
  let exact = match (below, above) {
    (true, true) => exact_side(&limit_below, &lower)
      .zip(exact_side(&limit_above, &upper))
      .map(|(l, u)| {
        call("Plus", vec![l, call("Times", vec![Expr::Integer(-1), u])])
      }),
    (true, false) => exact_side(&limit_below, &lower).map(|l| {
      let fp = crate::syntax::substitute_variable(antideriv, var, p);
      call("Plus", vec![l, call("Times", vec![Expr::Integer(-1), fp])])
    }),
    _ => exact_side(&limit_above, &upper).map(|u| {
      let fp = crate::syntax::substitute_variable(antideriv, var, p);
      call("Plus", vec![fp, call("Times", vec![Expr::Integer(-1), u])])
    }),
  }
  .and_then(|e| eval(&e))
  .filter(|e| {
    eval(&call("N", vec![e.clone()]))
      .and_then(|v| complex_value(&v))
      .is_some_and(|v| norm(diff(v, nj)) < 1e-6 * (1.0 + norm(nj)) + 10.0 * err)
  });
  match exact.or_else(|| recognize_jump(nj, 1e-7 + 10.0 * err)) {
    Some(j) => PointKind::Jump(j),
    None => PointKind::Unknown,
  }
}

/// Whether the antiderivative of an integrand with parameters has a tangent
/// with a pole inside of the range that the integrand has not: its jump
/// there depends on the parameters.
fn tangent_breaks(
  f: &Expr,
  antideriv: &Expr,
  var: &str,
  map: &RangeMap,
) -> bool {
  fn tangents(e: &Expr, var: &str, out: &mut Vec<Expr>) {
    if let Expr::FunctionCall { name, args } = e
      && args.len() == 1
      && crate::functions::polynomial_ast::contains_var(&args[0], var)
    {
      let u = args[0].clone();
      match name.as_str() {
        "Tan" | "Sec" => out.push(call("Cos", vec![u])),
        "Cot" | "Csc" => out.push(call("Sin", vec![u])),
        _ => {}
      }
    }
    for child in crate::syntax::expr_children(e) {
      tangents(child, var, out);
    }
  }
  let (mut ours, mut theirs) = (Vec::new(), Vec::new());
  tangents(antideriv, var, &mut ours);
  tangents(f, var, &mut theirs);
  let margin = 1e-9 * (1.0 + (map.h - map.l).abs().min(1e6));
  ours
    .iter()
    .filter(|g| !theirs.iter().any(|t| crate::evaluator::expr_equal(t, g)))
    .any(|g| {
      real_zeros(g, var, map).is_none_or(|zeros| {
        zeros
          .iter()
          .any(|x| *x > map.l + margin && *x < map.h - margin)
      })
    })
}

/// Check the singular points of `[lo, hi]` for the integrand `f` and its
/// antiderivative `antideriv`.
pub fn check_singular_points(
  f: &Expr,
  antideriv: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> SingularCheck {
  let bound = |e: &Expr| -> Option<f64> {
    if crate::functions::calculus_ast::is_infinity(e) {
      Some(f64::INFINITY)
    } else if crate::functions::calculus_ast::is_negative_infinity(e) {
      Some(f64::NEG_INFINITY)
    } else {
      crate::functions::math_ast::try_eval_to_f64(e)
    }
  };
  let (Some(l), Some(h)) = (bound(lo), bound(hi)) else {
    return SingularCheck::Continuous;
  };
  if l == h {
    return SingularCheck::Continuous;
  }
  let reversed = l > h;
  let (a, b, a_expr, b_expr) = if reversed {
    (h, l, hi, lo)
  } else {
    (l, h, lo, hi)
  };
  let mut candidates = Vec::new();
  collect_candidates(f, var, &mut candidates);
  collect_candidates(antideriv, var, &mut candidates);
  if candidates.is_empty() {
    return SingularCheck::Continuous;
  }
  if candidates.len() > MAX_CANDIDATES {
    return SingularCheck::Unknown;
  }
  let map = RangeMap { l: a, h: b };
  // An integrand or antiderivative with another free symbol (`a`) cannot be
  // examined numerically: keep `F(b) - F(a)`.
  let numeric = |e: &Expr| {
    [0.31, 0.57, 0.83]
      .iter()
      .any(|t| value_at(e, var, map.at(*t)).is_some())
  };
  if !numeric(f) || !numeric(antideriv) {
    return if tangent_breaks(f, antideriv, var, &map) {
      SingularCheck::Unknown
    } else {
      SingularCheck::Continuous
    };
  }
  let mut zeros: Vec<(f64, Expr)> = Vec::new();
  for g in &candidates {
    let Some(found) = real_zeros(g, var, &map) else {
      return SingularCheck::Unknown;
    };
    for x in found {
      if zeros
        .iter()
        .any(|(z, _)| (z - x).abs() <= 1e-7 * (1.0 + x.abs()))
      {
        continue;
      }
      let exact = if a.is_finite() && (x - a).abs() <= 1e-9 * (1.0 + a.abs()) {
        Some(a_expr.clone())
      } else if b.is_finite() && (x - b).abs() <= 1e-9 * (1.0 + b.abs()) {
        Some(b_expr.clone())
      } else {
        exact_zero(g, var, x)
      };
      let Some(exact) = exact else {
        return SingularCheck::Unknown;
      };
      zeros.push((x, exact));
      if zeros.len() > MAX_POINTS {
        return SingularCheck::Unknown;
      }
    }
  }
  let mut jumps = Vec::new();
  for (x, p) in &zeros {
    let at_a = a.is_finite() && (x - a).abs() <= 1e-9 * (1.0 + a.abs());
    let at_b = b.is_finite() && (x - b).abs() <= 1e-9 * (1.0 + b.abs());
    match examine_point(f, antideriv, var, p, *x, !at_a, !at_b) {
      PointKind::Continuous => {}
      PointKind::Jump(j) => jumps.push(j),
      PointKind::Divergent => return SingularCheck::Divergent,
      PointKind::Unknown => return SingularCheck::Unknown,
    }
  }
  if jumps.is_empty() {
    return SingularCheck::Continuous;
  }
  let mut total = call("Plus", jumps);
  if reversed {
    total = call("Times", vec![Expr::Integer(-1), total]);
  }
  match eval(&total) {
    Some(Expr::Integer(0)) => SingularCheck::Continuous,
    Some(t) => SingularCheck::Jumps(t),
    None => SingularCheck::Unknown,
  }
}

/// `f` as the message shows it: `(s - x)^(-2)` and `Abs[s - x]` for the
/// opposite differences.
fn even_powers_turned(f: &Expr) -> Expr {
  let turned = |base: &Expr| {
    let terms = crate::functions::polynomial_ast::collect_additive_terms(base);
    let first = terms.first().filter(|_| terms.len() == 2)?;
    (crate::functions::math_ast::try_eval_to_f64(first).is_none()
      && crate::syntax::expr_to_string(first).starts_with('-'))
    .then(|| {
      eval(&call(
        "Expand",
        vec![call("Times", vec![Expr::Integer(-1), base.clone()])],
      ))
    })
    .flatten()
  };
  let (base, exponent) = crate::functions::math_ast::extract_base_exponent(f);
  if let Expr::Integer(n) = exponent
    && n % 2 == 0
    && let Some(base) = turned(&base)
  {
    return crate::helpers::pow2(base, exponent);
  }
  if let Expr::FunctionCall { name, args } = f
    && name == "Abs"
    && args.len() == 1
    && let Some(argument) = turned(&args[0])
  {
    return call("Abs", vec![argument]);
  }
  crate::syntax::map_children(f, &even_powers_turned)
}

/// Emit `Integrate::idiv` for the integral of `f` over `{var, lo, hi}`.
pub fn emit_idiv(f: &Expr, lo: &Expr, hi: &Expr) {
  let range = Expr::List(vec![lo.clone(), hi.clone()].into());
  // Laid out in 2D, as wolframscript prints message arguments.
  crate::emit_message_with("Integrate::idiv", || {
    crate::functions::string_ast::format_message_template(
      "Integrate::idiv: ",
      "Integral of `1` does not converge on `2`.",
      &[even_powers_turned(f), range],
    )
  });
}

/// Whether the integral of `f`, which depends on nothing but `var`, diverges
/// at a pole of the first order or higher inside its range.
pub fn diverges_inside(f: &Expr, var: &str, lo: &Expr, hi: &Expr) -> bool {
  use crate::functions::math_ast::try_eval_to_f64_with_infinity;
  /// How far an infinite range is searched.
  const REACH: f64 = 40.0;
  let mut names = std::collections::BTreeSet::new();
  crate::functions::assumed_sign::parameters(f, &mut names);
  names.remove(var);
  if !names.is_empty() || crate::syntax::contains_inexact(f) {
    return false;
  }
  let (Some(l), Some(h)) = (
    try_eval_to_f64_with_infinity(lo),
    try_eval_to_f64_with_infinity(hi),
  ) else {
    return false;
  };
  let (l, h) = match (l.is_finite(), h.is_finite()) {
    (true, true) => (l, h),
    (true, false) => (l, l + REACH),
    (false, true) => (h - REACH, h),
    (false, false) => (-REACH, REACH),
  };
  let size = |x: f64| real_at(f, var, x).map(f64::abs);
  interior_poles(f, var, l, h).into_iter().any(|p| {
    // `|f|` grows tenfold each time the distance shrinks to a tenth.
    [-1.0, 1.0].iter().any(|side| {
      match (size(p + side * 1e-4), size(p + side * 1e-5)) {
        (Some(far), Some(near)) => far > 0.0 && near / far > 9.0,
        _ => false,
      }
    })
  })
}

/// The points strictly inside the finite range `(l, h)` where the integrand
/// `f` has a pole: zeros of a candidate expression near which `|f|` grows
/// without bound. `NIntegrate` splits its range there, so that an
/// integral through a pole is not silently summed to a finite value.
pub fn interior_poles(f: &Expr, var: &str, l: f64, h: f64) -> Vec<f64> {
  if !(l.is_finite() && h.is_finite() && l < h) {
    return Vec::new();
  }
  let mut candidates = Vec::new();
  collect_candidates(f, var, &mut candidates);
  if candidates.is_empty() || candidates.len() > MAX_CANDIDATES {
    return Vec::new();
  }
  let map = RangeMap { l, h };
  let compiled = crate::functions::polynomial_ast::solve::compile_numeric(
    f,
    &[var.to_string()],
  );
  let magnitude = |x: f64| -> Option<f64> {
    match &compiled {
      Some(node) => Some(node.eval(&[x]).abs()).filter(|v| !v.is_nan()),
      None => value_at(f, var, x).map(|(re, im)| re.hypot(im)),
    }
  };
  let mut poles: Vec<f64> = Vec::new();
  for g in &candidates {
    for x in real_zeros(g, var, &map).unwrap_or_default() {
      let scale = 1.0 + x.abs();
      let inside = x > l + 1e-12 * scale && x < h - 1e-12 * scale;
      let blows_up = [-1.0, 1.0]
        .iter()
        .any(|s| magnitude(x + s * 1e-9 * scale).is_none_or(|m| m > 1e6));
      if inside
        && blows_up
        && !poles.iter().any(|p| (p - x).abs() <= 1e-9 * scale)
      {
        poles.push(x);
      }
    }
  }
  poles.sort_by(f64::total_cmp);
  poles
}
