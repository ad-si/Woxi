//! Carlson symmetric elliptic integrals R_C, R_F, R_D, R_J, R_G, R_E, R_K.
//!
//! The numeric kernels use Carlson's duplication algorithm (as given in
//! Numerical Recipes). Each public AST function stays symbolic for exact
//! (integer/rational) arguments and evaluates numerically once an argument is
//! inexact (a machine real, e.g. after `N`), matching wolframscript.

#[allow(unused_imports)]
use super::*;
use crate::evaluator::evaluate_expr_to_expr as eval_expr;
use crate::evaluator::pattern_matching::expr_equal;

/// R_C(x, y) — degenerate Carlson integral.
fn carlson_rc(x: f64, y: f64) -> f64 {
  const ERRTOL: f64 = 0.0012;
  const C1: f64 = 0.3;
  const C2: f64 = 1.0 / 7.0;
  const C3: f64 = 0.375;
  const C4: f64 = 9.0 / 22.0;
  // The closed form R_C(0, y) = Pi/(2 Sqrt[y]) is exact to the last bit.
  if x == 0.0 && y > 0.0 {
    return std::f64::consts::PI / (2.0 * y.sqrt());
  }
  let (mut xt, mut yt, w) = if y > 0.0 {
    (x, y, 1.0)
  } else {
    (x - y, -y, x.sqrt() / (x - y).sqrt())
  };
  let mut s;
  let mut ave;
  loop {
    let alamb = 2.0 * xt.sqrt() * yt.sqrt() + yt;
    xt = 0.25 * (xt + alamb);
    yt = 0.25 * (yt + alamb);
    ave = (xt + yt + yt) / 3.0;
    s = (yt - ave) / ave;
    // A non-finite argument never converges: stop with the NaN it carries.
    if s.abs() <= ERRTOL || !s.is_finite() {
      break;
    }
  }
  w * (1.0 + s * s * (C1 + s * (C2 + s * (C3 + s * C4)))) / ave.sqrt()
}

/// R_F(x, y, z) — symmetric elliptic integral of the first kind.
pub(crate) fn carlson_rf(x: f64, y: f64, z: f64) -> f64 {
  const ERRTOL: f64 = 0.0025;
  const C1: f64 = 1.0 / 24.0;
  const C2: f64 = 0.1;
  const C3: f64 = 3.0 / 44.0;
  const C4: f64 = 1.0 / 14.0;
  let (mut xt, mut yt, mut zt) = (x, y, z);
  let (mut delx, mut dely, mut delz, mut ave);
  loop {
    let sqrtx = xt.sqrt();
    let sqrty = yt.sqrt();
    let sqrtz = zt.sqrt();
    let alamb = sqrtx * (sqrty + sqrtz) + sqrty * sqrtz;
    xt = 0.25 * (xt + alamb);
    yt = 0.25 * (yt + alamb);
    zt = 0.25 * (zt + alamb);
    ave = (xt + yt + zt) / 3.0;
    delx = (ave - xt) / ave;
    dely = (ave - yt) / ave;
    delz = (ave - zt) / ave;
    let err = delx.abs().max(dely.abs()).max(delz.abs());
    if err <= ERRTOL || !err.is_finite() || !ave.is_finite() {
      break;
    }
  }
  let e2 = delx * dely - delz * delz;
  let e3 = delx * dely * delz;
  (1.0 + (C1 * e2 - C2 - C3 * e3) * e2 + C4 * e3) / ave.sqrt()
}

// --- Complex helpers for the R_F duplication algorithm ------------------
// The codebase represents a machine complex number as an `(f64, f64)` pair
// `(re, im)`; these tiny helpers give it the few operations R_F needs.

type C = (f64, f64);

fn cadd(a: C, b: C) -> C {
  (a.0 + b.0, a.1 + b.1)
}
fn csub(a: C, b: C) -> C {
  (a.0 - b.0, a.1 - b.1)
}
fn cmul(a: C, b: C) -> C {
  (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn cscale(a: C, s: f64) -> C {
  (a.0 * s, a.1 * s)
}
fn cdiv(a: C, b: C) -> C {
  let d = b.0 * b.0 + b.1 * b.1;
  ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}
fn cabs(a: C) -> f64 {
  a.0.hypot(a.1)
}
/// Principal complex square root (branch cut on the negative real axis).
pub(crate) fn csqrt(a: C) -> C {
  if a.1 == 0.0 {
    return if a.0 >= 0.0 {
      (a.0.sqrt(), 0.0)
    } else {
      (0.0, (-a.0).sqrt())
    };
  }
  let r = cabs(a);
  // The larger part first; the other one would lose digits as a difference.
  let large = f64::midpoint(r, a.0.abs()).sqrt();
  let small = a.1.abs() / (2.0 * large);
  if a.0 >= 0.0 {
    (large, small.copysign(a.1))
  } else {
    (small, large.copysign(a.1))
  }
}

/// Complex R_F(x, y, z) via Carlson's duplication algorithm (same recurrence
/// as the real kernel, carried out in complex arithmetic with the principal
/// square-root branch). Handles arguments with nonzero imaginary part, which
/// the real kernel cannot.
pub(crate) fn carlson_rf_complex(x: C, y: C, z: C) -> C {
  // A tighter tolerance than the real kernel: the extra duplication steps drive
  // the del variables smaller so the fifth-order polynomial correction reaches
  // full double precision (the complex regime is less forgiving than the real).
  const ERRTOL: f64 = 1.0e-4;
  const C1: f64 = 1.0 / 24.0;
  const C2: f64 = 0.1;
  const C3: f64 = 3.0 / 44.0;
  const C4: f64 = 1.0 / 14.0;
  let (mut xt, mut yt, mut zt) = (x, y, z);
  let third = 1.0 / 3.0;
  let (mut delx, mut dely, mut delz, mut ave);
  // Each duplication step roughly quarters the del variables, so convergence to
  // ERRTOL takes only a handful of steps; the cap is a safety net.
  let mut iter = 0;
  loop {
    let sqrtx = csqrt(xt);
    let sqrty = csqrt(yt);
    let sqrtz = csqrt(zt);
    let alamb = cadd(cmul(sqrtx, cadd(sqrty, sqrtz)), cmul(sqrty, sqrtz));
    xt = cscale(cadd(xt, alamb), 0.25);
    yt = cscale(cadd(yt, alamb), 0.25);
    zt = cscale(cadd(zt, alamb), 0.25);
    ave = cscale(cadd(cadd(xt, yt), zt), third);
    delx = cdiv(csub(ave, xt), ave);
    dely = cdiv(csub(ave, yt), ave);
    delz = cdiv(csub(ave, zt), ave);
    iter += 1;
    if cabs(delx).max(cabs(dely)).max(cabs(delz)) <= ERRTOL || iter >= 100 {
      break;
    }
  }
  let e2 = csub(cmul(delx, dely), cmul(delz, delz));
  let e3 = cmul(cmul(delx, dely), delz);
  // 1 + (C1*e2 - C2 - C3*e3)*e2 + C4*e3
  let poly = cadd(
    cadd(
      (1.0, 0.0),
      cmul(csub(csub(cscale(e2, C1), (C2, 0.0)), cscale(e3, C3)), e2),
    ),
    cscale(e3, C4),
  );
  cdiv(poly, csqrt(ave))
}

/// Complex R_D(x, y, z) by Carlson's duplication, the recurrence of the real
/// kernel in complex arithmetic (principal square roots), iterated until the
/// del variables are small enough for the fifth-order series to reach double
/// precision.
pub(crate) fn carlson_rd_complex(x: C, y: C, z: C) -> C {
  const ERRTOL: f64 = 1.0e-4;
  const C1: f64 = 3.0 / 14.0;
  const C2: f64 = 1.0 / 6.0;
  const C3: f64 = 9.0 / 22.0;
  const C4: f64 = 3.0 / 26.0;
  const C5: f64 = 0.25 * C3;
  const C6: f64 = 1.5 * C4;
  let (mut xt, mut yt, mut zt) = (x, y, z);
  let mut sum = (0.0, 0.0);
  let mut fac = 1.0;
  let (mut delx, mut dely, mut delz, mut ave);
  let mut iter = 0;
  loop {
    let sqrtx = csqrt(xt);
    let sqrty = csqrt(yt);
    let sqrtz = csqrt(zt);
    let alamb = cadd(cmul(sqrtx, cadd(sqrty, sqrtz)), cmul(sqrty, sqrtz));
    sum = cadd(sum, cdiv((fac, 0.0), cmul(sqrtz, cadd(zt, alamb))));
    fac *= 0.25;
    xt = cscale(cadd(xt, alamb), 0.25);
    yt = cscale(cadd(yt, alamb), 0.25);
    zt = cscale(cadd(zt, alamb), 0.25);
    ave = cscale(cadd(cadd(xt, yt), cscale(zt, 3.0)), 0.2);
    delx = cdiv(csub(ave, xt), ave);
    dely = cdiv(csub(ave, yt), ave);
    delz = cdiv(csub(ave, zt), ave);
    iter += 1;
    if cabs(delx).max(cabs(dely)).max(cabs(delz)) <= ERRTOL || iter >= 100 {
      break;
    }
  }
  let ea = cmul(delx, dely);
  let eb = cmul(delz, delz);
  let ec = csub(ea, eb);
  let ed = csub(ea, cscale(eb, 6.0));
  let ee = cadd(ed, cscale(ec, 2.0));
  // 1 + ed (-C1 + C5 ed - C6 delz ee) + delz (C2 ee + delz (-C3 ec + delz C4 ea))
  let t1 = cmul(
    ed,
    csub(cadd((-C1, 0.0), cscale(ed, C5)), cscale(cmul(delz, ee), C6)),
  );
  let t2 = cmul(
    delz,
    cadd(
      cscale(ee, C2),
      cmul(delz, cadd(cscale(ec, -C3), cscale(cmul(delz, ea), C4))),
    ),
  );
  let series = cadd(cadd((1.0, 0.0), t1), t2);
  cadd(
    cscale(sum, 3.0),
    cdiv(cscale(series, fac), cmul(ave, csqrt(ave))),
  )
}

/// R_D(x, y, z) — symmetric elliptic integral of the second kind (R_J with the
/// last two arguments equal: R_D(x, y, z) = R_J(x, y, z, z)).
pub(crate) fn carlson_rd(x: f64, y: f64, z: f64) -> f64 {
  const ERRTOL: f64 = 0.0015;
  const C1: f64 = 3.0 / 14.0;
  const C2: f64 = 1.0 / 6.0;
  const C3: f64 = 9.0 / 22.0;
  const C4: f64 = 3.0 / 26.0;
  const C5: f64 = 0.25 * C3;
  const C6: f64 = 1.5 * C4;
  let (mut xt, mut yt, mut zt) = (x, y, z);
  let mut sum = 0.0;
  let mut fac = 1.0;
  let (mut delx, mut dely, mut delz, mut ave);
  loop {
    let sqrtx = xt.sqrt();
    let sqrty = yt.sqrt();
    let sqrtz = zt.sqrt();
    let alamb = sqrtx * (sqrty + sqrtz) + sqrty * sqrtz;
    sum += fac / (sqrtz * (zt + alamb));
    fac *= 0.25;
    xt = 0.25 * (xt + alamb);
    yt = 0.25 * (yt + alamb);
    zt = 0.25 * (zt + alamb);
    ave = 0.2 * (xt + yt + 3.0 * zt);
    delx = (ave - xt) / ave;
    dely = (ave - yt) / ave;
    delz = (ave - zt) / ave;
    let err = delx.abs().max(dely.abs()).max(delz.abs());
    if err <= ERRTOL || !err.is_finite() || !ave.is_finite() {
      break;
    }
  }
  let ea = delx * dely;
  let eb = delz * delz;
  let ec = ea - eb;
  let ed = ea - 6.0 * eb;
  let ee = ed + ec + ec;
  3.0 * sum
    + fac
      * (1.0
        + ed * (-C1 + C5 * ed - C6 * delz * ee)
        + delz * (C2 * ee + delz * (-C3 * ec + delz * C4 * ea)))
      / (ave * ave.sqrt())
}

/// Complex R_C(x, y) by Carlson's duplication (principal square roots); `y`
/// off the negative real axis.
fn carlson_rc_complex(x: C, y: C) -> C {
  let start = cscale(cadd(x, cscale(y, 2.0)), 1.0 / 3.0);
  let spread = cabs(csub(start, x)) * 130.0;
  let (mut xt, mut yt, mut ave) = (x, y, start);
  let mut quarter = 1.0;
  for _ in 0..100 {
    if quarter * spread <= cabs(ave) {
      break;
    }
    let lambda = cadd(cscale(cmul(csqrt(xt), csqrt(yt)), 2.0), yt);
    xt = cscale(cadd(xt, lambda), 0.25);
    yt = cscale(cadd(yt, lambda), 0.25);
    ave = cscale(cadd(ave, lambda), 0.25);
    quarter *= 0.25;
  }
  let d = cdiv(cscale(csub(y, start), quarter), ave);
  // 1 + 3/10 d² + 1/7 d³ + 3/8 d⁴ + 9/22 d⁵ + 159/208 d⁶ + 9/8 d⁷
  let mut series = (9.0 / 8.0, 0.0);
  for c in [
    159.0 / 208.0,
    9.0 / 22.0,
    3.0 / 8.0,
    1.0 / 7.0,
    0.3,
    0.0,
    1.0,
  ] {
    series = cadd(cmul(series, d), (c, 0.0));
  }
  cdiv(series, csqrt(ave))
}

/// Complex R_J(x, y, z, p) by Carlson's duplication (principal square
/// roots). For a negative real `p`, where the integrand has a pole on the
/// path, this passes the pole on one side; with non-negative `x`, `y`, `z`
/// the real part is Cauchy's principal value.
pub(crate) fn carlson_rj_complex(x: C, y: C, z: C, p: C) -> C {
  let start = cscale(cadd(cadd(cadd(x, y), z), cscale(p, 2.0)), 0.2);
  let spread = [x, y, z, p]
    .iter()
    .map(|v| cabs(csub(start, *v)))
    .fold(0.0, f64::max)
    * 520.0;
  let delta = cmul(cmul(csub(p, x), csub(p, y)), csub(p, z));
  let (mut xt, mut yt, mut zt, mut pt, mut ave) = (x, y, z, p, start);
  let mut quarter = 1.0;
  let mut sum = (0.0, 0.0);
  for _ in 0..100 {
    if quarter * spread <= cabs(ave) {
      break;
    }
    let (sx, sy, sz, sp) = (csqrt(xt), csqrt(yt), csqrt(zt), csqrt(pt));
    let lambda = cadd(cmul(sx, cadd(sy, sz)), cmul(sy, sz));
    let d = cmul(cmul(cadd(sp, sx), cadd(sp, sy)), cadd(sp, sz));
    let e = cdiv(cscale(delta, quarter * quarter * quarter), cmul(d, d));
    let rc = carlson_rc_complex((1.0, 0.0), cadd((1.0, 0.0), e));
    sum = cadd(sum, cscale(cdiv(rc, d), quarter));
    xt = cscale(cadd(xt, lambda), 0.25);
    yt = cscale(cadd(yt, lambda), 0.25);
    zt = cscale(cadd(zt, lambda), 0.25);
    pt = cscale(cadd(pt, lambda), 0.25);
    ave = cscale(cadd(ave, lambda), 0.25);
    quarter *= 0.25;
  }
  let deviation = |v: C| cdiv(cscale(csub(start, v), quarter), ave);
  let (dx, dy, dz) = (deviation(x), deviation(y), deviation(z));
  let dp = cscale(cadd(cadd(dx, dy), dz), -0.5);
  let dp2 = cmul(dp, dp);
  let dxyz = cmul(cmul(dx, dy), dz);
  let pairs = cadd(cmul(dx, cadd(dy, dz)), cmul(dy, dz));
  let e2 = csub(pairs, cscale(dp2, 3.0));
  let e2p = cmul(e2, dp);
  let p3 = cmul(dp2, dp);
  let e3 = cadd(cadd(dxyz, cscale(e2p, 2.0)), cscale(p3, 4.0));
  let e4 = cmul(cadd(cadd(cscale(dxyz, 2.0), e2p), cscale(p3, 3.0)), dp);
  let e5 = cmul(dxyz, dp2);
  let series = [
    cscale(e2, -3.0 / 14.0),
    cscale(e3, 1.0 / 6.0),
    cscale(cmul(e2, e2), 9.0 / 88.0),
    cscale(e4, -3.0 / 22.0),
    cscale(cmul(e2, e3), -9.0 / 52.0),
    cscale(e5, 3.0 / 26.0),
  ]
  .into_iter()
  .fold((1.0, 0.0), cadd);
  cadd(
    cdiv(cscale(series, quarter), cmul(ave, csqrt(ave))),
    cscale(sum, 6.0),
  )
}

/// Complex R_G by the formula of the real kernel, the argument of the
/// largest modulus in the place of `z`.
fn carlson_rg_complex(x: C, y: C, z: C) -> C {
  let mut v = [x, y, z];
  v.sort_by(|a, b| cabs(*a).total_cmp(&cabs(*b)));
  let [a, b, c] = v;
  let rf = cmul(c, carlson_rf_complex(a, b, c));
  let rd = cmul(cmul(csub(a, c), csub(b, c)), carlson_rd_complex(a, b, c));
  let root = cdiv(cmul(csqrt(a), csqrt(b)), csqrt(c));
  cscale(cadd(csub(rf, cscale(rd, 1.0 / 3.0)), root), 0.5)
}

/// R_G(x, y, z) — symmetric elliptic integral of the second kind, evaluated via
/// 2 R_G = z R_F(x, y, z) - (1/3)(x - z)(y - z) R_D(x, y, z) + sqrt(x y / z),
/// choosing the largest argument as z to avoid division by a vanishing value.
fn carlson_rg(x: f64, y: f64, z: f64) -> f64 {
  // Order so that c is the largest (used as the formula's z); R_D is symmetric
  // in its first two arguments.
  let mut v = [x, y, z];
  v.sort_by(|a, b| a.partial_cmp(b).unwrap());
  let (a, b, c) = (v[0], v[1], v[2]);
  if c == 0.0 {
    return 0.0;
  }
  f64::midpoint(
    c * carlson_rf(a, b, c)
      - (1.0 / 3.0) * (a - c) * (b - c) * carlson_rd(a, b, c),
    (a * b / c).sqrt(),
  )
}

// ---------------------------------------------------------------------------
// Exact symbolic special values.
//
// wolframscript reduces the Carlson integrals to closed forms for a handful of
// argument patterns (equal arguments, a vanishing argument, …). These fire only
// for exact input; inexact arguments go through the numeric kernels above.
// ---------------------------------------------------------------------------

fn is_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0))
}

/// An exact number for the concrete-only reductions: an integer or a `Rational`.
fn is_exact_num(e: &Expr) -> bool {
  matches!(e, Expr::Integer(_))
    || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
}

fn sqrt_of(x: &Expr) -> Expr {
  make_sqrt(x.clone())
}

fn pi() -> Expr {
  const_expr("Pi")
}

fn cinf() -> Expr {
  id_expr("ComplexInfinity")
}

/// `1 / Sqrt[x]`.
fn recip_sqrt(x: &Expr) -> Result<Expr, InterpreterError> {
  eval_expr(&div2(Expr::Integer(1), sqrt_of(x)))
}

/// `x^(-3/2)`.
fn recip_sqrt_cubed(x: &Expr) -> Result<Expr, InterpreterError> {
  let exp = div2(Expr::Integer(-3), Expr::Integer(2));
  eval_expr(&pow2(x.clone(), exp))
}

/// `Pi / (2 Sqrt[y])`.
fn pi_over_2sqrt(y: &Expr) -> Result<Expr, InterpreterError> {
  let den = times2(Expr::Integer(2), sqrt_of(y));
  eval_expr(&div2(pi(), den))
}

fn rc_exact(x: &Expr, y: &Expr) -> Option<Result<Expr, InterpreterError>> {
  // R_C(x, 0) diverges whatever x is, symbolic included.
  if matches!(y, Expr::Integer(0)) {
    return Some(Ok(cinf()));
  }
  // R_C(0, y) = Pi/(2 Sqrt[y]) for any numeric y; a negative y takes the
  // Cauchy principal value 0.
  if matches!(x, Expr::Integer(0))
    && !matches!(y, Expr::Integer(0))
    && matches!(
      crate::evaluator::evaluate_function_call_ast("NumericQ", std::slice::from_ref(y)),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  {
    if crate::functions::math_ast::try_eval_to_f64(y).is_some_and(|v| v < 0.0) {
      return Some(Ok(Expr::Integer(0)));
    }
    return Some(pi_over_2sqrt(y));
  }
  if !(is_exact_num(x) && is_exact_num(y)) {
    if expr_equal(x, y) && !crate::functions::predicate_ast::is_numeric_q(x) {
      // The cut is not decided for a symbol.
      let on_cut = call(
        "And",
        vec![
          call("LessEqual", vec![call1("Re", x.clone()), Expr::Integer(0)]),
          call("Equal", vec![call1("Im", x.clone()), Expr::Integer(0)]),
        ],
      );
      let case = Expr::List(vec![cinf(), on_cut].into());
      return Some(recip_sqrt(x).and_then(|value| {
        eval_expr(&call(
          "Piecewise",
          vec![Expr::List(vec![case].into()), value],
        ))
      }));
    }
    return None;
  }
  if expr_equal(x, y) {
    // R_C(x, x) = 1/Sqrt[x]; on the cut x <= 0 it diverges.
    return Some(if expr_to_f64(x).is_some_and(|v| v <= 0.0) {
      Ok(cinf())
    } else {
      recip_sqrt(x)
    });
  }
  if is_zero(y) {
    // R_C(x, 0) = ComplexInfinity for x != 0.
    return Some(Ok(cinf()));
  }
  if is_zero(x) {
    // R_C(0, y) = Pi/(2 Sqrt[y]).
    return Some(pi_over_2sqrt(y));
  }
  // Distinct nonzero arguments stay symbolic (matching wolframscript).
  None
}

fn rf_exact(
  a: &Expr,
  b: &Expr,
  c: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  // R_F(x, x, x) = 1/Sqrt[x] (also covers all-zero -> ComplexInfinity).
  if expr_equal(a, b) && expr_equal(b, c) {
    return Some(recip_sqrt(a));
  }
  let args = [a, b, c];
  let zeros = args.iter().filter(|e| is_zero(e)).count();
  // Two vanishing arguments make the integral diverge.
  if zeros >= 2 {
    return Some(Ok(cinf()));
  }
  if zeros == 1 {
    let others: Vec<&Expr> =
      args.iter().copied().filter(|e| !is_zero(e)).collect();
    // R_F(0, y, y) = Pi/(2 Sqrt[y]).
    if expr_equal(others[0], others[1]) {
      return Some(pi_over_2sqrt(others[0]));
    }
    // R_F(0, y, z) = Pi/2 R_K(y, z).
    return Some(crate::evaluator::evaluate_expr_to_expr(&div2(
      times2(
        const_expr("Pi"),
        call("CarlsonRK", vec![others[0].clone(), others[1].clone()]),
      ),
      Expr::Integer(2),
    )));
  }
  // Two equal nonzero arguments collapse to R_C[distinct, repeated].
  let (distinct, repeated) = repeated_number(a, b, c)?;
  Some(carlson_rc_ast(&[distinct.clone(), repeated.clone()]))
}

/// The number that stands twice among the three arguments, after the other.
fn repeated_number<'a>(
  a: &'a Expr,
  b: &'a Expr,
  c: &'a Expr,
) -> Option<(&'a Expr, &'a Expr)> {
  [(c, a, b), (b, a, c), (a, b, c)]
    .into_iter()
    .find(|(_, p, q)| is_exact_num(p) && expr_equal(p, q))
    .map(|(distinct, p, _)| (distinct, p))
}

/// `R_J(x, y, y, y) = R_D(x, y, y)` for different numbers `x` and `y`:
/// `-3/(2 (y - x)) (Sqrt[x]/y - R_C(x, y))`.
fn rd_of_repeated(x: &Expr, y: &Expr) -> Result<Expr, InterpreterError> {
  let factor = div2(
    Expr::Integer(-3),
    times2(Expr::Integer(2), minus2(y.clone(), x.clone())),
  );
  eval_expr(&times2(
    eval_expr(&factor)?,
    minus2(
      div2(sqrt_of(x), y.clone()),
      call("CarlsonRC", vec![x.clone(), y.clone()]),
    ),
  ))
}

fn rd_exact(
  x: &Expr,
  y: &Expr,
  z: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  // R_D(x, x, x) = x^(-3/2).
  if expr_equal(x, y) && expr_equal(y, z) {
    return Some(recip_sqrt_cubed(x));
  }
  // R_D is singular when its first two arguments both vanish.
  if is_zero(x) && is_zero(y) {
    return Some(Ok(cinf()));
  }
  if [x, y, z].iter().all(|e| is_exact_num(e) && !is_zero(e))
    && !expr_equal(x, y)
  {
    if expr_equal(y, z) {
      return Some(rd_of_repeated(x, y));
    }
    if expr_equal(x, z) {
      return Some(rd_of_repeated(y, x));
    }
  }
  // R_D(x, x, z) = 3/(z - x) (R_C(z, x) - 1/Sqrt[z]).
  if [x, z].iter().all(|e| is_exact_num(e) && !is_zero(e)) && expr_equal(x, y) {
    let factor = div2(Expr::Integer(3), minus2(z.clone(), x.clone()));
    return Some(eval_expr(&times2(
      eval_expr(&factor).ok()?,
      minus2(
        call("CarlsonRC", vec![z.clone(), x.clone()]),
        div2(Expr::Integer(1), sqrt_of(z)),
      ),
    )));
  }
  None
}

fn rg_exact(
  a: &Expr,
  b: &Expr,
  c: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  // R_G(x, x, x) = Sqrt[x] (also covers all-zero -> 0).
  if expr_equal(a, b) && expr_equal(b, c) {
    return Some(eval_expr(&sqrt_of(a)));
  }
  let args = [a, b, c];
  let zeros = args.iter().filter(|e| is_zero(e)).count();
  if zeros >= 2 {
    // R_G(0, 0, z) = Sqrt[z]/2.
    let nz = args.iter().copied().find(|e| !is_zero(e)).unwrap();
    return Some(eval_expr(&div2(sqrt_of(nz), Expr::Integer(2))));
  }
  if zeros == 1 {
    let others: Vec<&Expr> =
      args.iter().copied().filter(|e| !is_zero(e)).collect();
    // R_G(0, y, y) = Pi Sqrt[y]/4.
    if expr_equal(others[0], others[1]) {
      let num = times2(pi(), sqrt_of(others[0]));
      return Some(eval_expr(&div2(num, Expr::Integer(4))));
    }
    return None;
  }
  None
}

fn rj_exact(
  x: &Expr,
  y: &Expr,
  z: &Expr,
  p: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  // R_J(x, x, x, x) = x^(-3/2), only for concrete arguments (wolframscript
  // keeps the symbolic form otherwise).
  if [x, y, z, p].iter().all(|e| is_exact_num(e))
    && expr_equal(x, y)
    && expr_equal(y, z)
    && expr_equal(z, p)
  {
    return Some(recip_sqrt_cubed(x));
  }
  if is_zero(p) && [x, y, z].iter().all(|e| is_exact_num(e)) {
    return Some(Ok(cinf()));
  }
  if ![x, y, z, p].iter().all(|e| is_exact_num(e) && !is_zero(e)) {
    return None;
  }
  // R_J(x, y, y, p) = 3/(p - y) (R_C(x, y) - R_C(x, p)).
  if let Some((distinct, repeated)) = repeated_number(x, y, z) {
    if expr_equal(repeated, p) {
      return Some(rd_of_repeated(distinct, repeated));
    }
    let rc = |q: &Expr| call("CarlsonRC", vec![distinct.clone(), q.clone()]);
    let factor = div2(Expr::Integer(3), minus2(p.clone(), repeated.clone()));
    return Some(eval_expr(&times2(
      eval_expr(&factor).ok()?,
      minus2(rc(repeated), rc(p)),
    )));
  }
  // R_J(x, y, p, p) = R_D(x, y, p).
  let others: Vec<Expr> = [x, y, z]
    .into_iter()
    .filter(|e| !expr_equal(e, p))
    .cloned()
    .collect();
  if others.len() == 2 {
    let [a, b] = &others[..] else { return None };
    return Some(carlson_rd_ast(&[a.clone(), b.clone(), p.clone()]));
  }
  None
}

/// Generic AST wrapper: stay symbolic for exact input, evaluate `f` once any
/// argument is inexact and every argument reduces to a real.
fn carlson_ast(
  name: &str,
  args: &[Expr],
  arity: usize,
  f: impl Fn(&[f64]) -> f64,
  complex: impl Fn(&[C]) -> C,
) -> Result<Expr, InterpreterError> {
  // R_F and R_G are symmetric in all arguments, R_J in the first three and
  // R_D in the first two: those come in canonical order.
  let symbolic = || {
    let symmetric = match name {
      "CarlsonRF" | "CarlsonRG" | "CarlsonRJ" => 3,
      "CarlsonRD" => 2,
      _ => 0,
    };
    if args.len() != arity {
      return Ok(unevaluated(name, args));
    }
    let mut ordered = sorted_arguments(&args[..symmetric])?;
    ordered.extend_from_slice(&args[symmetric..]);
    Ok(unevaluated(name, &ordered))
  };
  if args.len() != arity {
    return symbolic();
  }
  if !args.iter().any(contains_inexact_real) {
    return symbolic();
  }
  let Some(vals) = args
    .iter()
    .map(try_extract_complex_float)
    .collect::<Option<Vec<C>>>()
  else {
    return symbolic();
  };
  // The last argument of R_C and R_J may be negative (principal value); any
  // other one makes the integral complex.
  let principal = matches!(name, "CarlsonRC" | "CarlsonRJ");
  let real = vals
    .iter()
    .enumerate()
    .all(|(i, v)| v.1 == 0.0 && (v.0 >= 0.0 || (principal && i + 1 == arity)));
  if real {
    let reals: Vec<f64> = vals.iter().map(|v| v.0).collect();
    let value = f(&reals);
    return Ok(if value.is_nan() {
      id_expr("Indeterminate")
    } else {
      Expr::Real(value)
    });
  }
  // A pole on the path of a complex integral is left alone.
  if principal && vals[arity - 1].1 == 0.0 && vals[arity - 1].0 <= 0.0 {
    return symbolic();
  }
  let (re, im) = complex(&vals);
  Ok(build_complex_float_expr_keep_real(re, im))
}

/// True when no argument is inexact, so exact reductions may apply.
fn all_exact(args: &[Expr]) -> bool {
  !args.iter().any(contains_inexact_real)
}

pub fn carlson_rc_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // R_C vanishes at infinity in either argument.
  if args.len() == 2 && args.iter().any(contains_infinity) {
    return Ok(Expr::Integer(0));
  }
  if args.len() == 2
    && all_exact(args)
    && let Some(r) = rc_exact(&args[0], &args[1])
  {
    return r;
  }
  carlson_ast(
    "CarlsonRC",
    args,
    2,
    |v| carlson_rc(v[0], v[1]),
    |v| carlson_rc_complex(v[0], v[1]),
  )
}

pub fn carlson_rf_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 3
    && all_exact(args)
    && let Some(r) = rf_exact(&args[0], &args[1], &args[2])
  {
    return r;
  }
  // Complex numeric path: once an argument is inexact and any argument has a
  // nonzero imaginary part, use the complex duplication kernel (the real
  // kernel and `expr_to_f64` cannot handle complex arguments).
  if args.len() == 3
    && args.iter().any(contains_inexact_real)
    && let (Some(x), Some(y), Some(z)) = (
      try_extract_complex_f64(&args[0]),
      try_extract_complex_f64(&args[1]),
      try_extract_complex_f64(&args[2]),
    )
    && (x.1 != 0.0 || y.1 != 0.0 || z.1 != 0.0)
  {
    let (rr, ri) = carlson_rf_complex(x, y, z);
    return Ok(build_complex_float_expr(rr, ri));
  }
  carlson_ast(
    "CarlsonRF",
    args,
    3,
    |v| carlson_rf(v[0], v[1], v[2]),
    |v| carlson_rf_complex(v[0], v[1], v[2]),
  )
}

pub fn carlson_rd_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 3
    && all_exact(args)
    && let Some(r) = rd_exact(&args[0], &args[1], &args[2])
  {
    return r;
  }
  carlson_ast(
    "CarlsonRD",
    args,
    3,
    |v| carlson_rd(v[0], v[1], v[2]),
    |v| carlson_rd_complex(v[0], v[1], v[2]),
  )
}

pub fn carlson_rj_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 4
    && all_exact(args)
    && let Some(r) = rj_exact(&args[0], &args[1], &args[2], &args[3])
  {
    return r;
  }
  carlson_ast(
    "CarlsonRJ",
    args,
    4,
    |v| {
      if v[3] == 0.0 {
        return f64::NAN;
      }
      let mut cc = astro_float::Consts::new().ok();
      let rm = astro_float::RoundingMode::ToEven;
      let [x, y, z, p] = [0, 1, 2, 3].map(|i| {
        crate::functions::math_ast::numerical::bigfloat_from_f64(v[i], 192)
      });
      cc.as_mut()
        .and_then(|cc| carlson_rj_bigfloat(&x, &y, &z, &p, 192, rm, cc))
        .and_then(|r| crate::functions::math_ast::bigfloat_to_f64_approx(&r))
        .unwrap_or(f64::NAN)
    },
    |v| carlson_rj_complex(v[0], v[1], v[2], v[3]),
  )
}

pub fn carlson_rg_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 3
    && all_exact(args)
    && let Some(r) = rg_exact(&args[0], &args[1], &args[2])
  {
    return r;
  }
  carlson_ast(
    "CarlsonRG",
    args,
    3,
    |v| carlson_rg(v[0], v[1], v[2]),
    |v| carlson_rg_complex(v[0], v[1], v[2]),
  )
}

/// The complete integrals `R_E(x, y) = 4/Pi R_G(0, x, y)` and
/// `R_K(x, y) = 2/Pi R_F(0, x, y)` of complex arguments by the
/// arithmetic-geometric mean: with `a` and `g` starting at `Sqrt[x]` and
/// `Sqrt[y]` and converging to `M`, `R_K = 1/M` and
/// `R_E = (x - Σ 2^(n-1) (a_n^2 - g_n^2))/M`.
fn carlson_complete((xr, xi): (f64, f64), (yr, yi): (f64, f64)) -> [Cx; 2] {
  let half = Cx(0.5, 0.0);
  let x = Cx(xr, xi);
  let (mut a, mut g) = (x.sqrt(), Cx(yr, yi).sqrt());
  let mut weight = half;
  let mut sum = Cx(0.0, 0.0);
  for _ in 0..60 {
    let gap = a.mul(a).sub(g.mul(g));
    sum = sum.add(weight.mul(gap));
    let mean = a.add(g).mul(half);
    let mut root = a.mul(g).sqrt();
    // The root on the side of the mean, for the principal value.
    if root.0 * mean.0 + root.1 * mean.1 < 0.0 {
      root = Cx(-root.0, -root.1);
    }
    let converged = a.sub(g).0.hypot(a.sub(g).1) <= 1e-9 * a.0.hypot(a.1);
    (a, g) = (mean, root);
    weight = weight.add(weight);
    if converged {
      break;
    }
  }
  [x.sub(sum).div(a), a.recip()]
}

/// `name[x, y]` for the two complete integrals: symmetric, so exact
/// arguments come in canonical order.
fn carlson_complete_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let is_e = name == "CarlsonRE";
  let [x, y] = args else {
    return Ok(unevaluated(name, args));
  };
  let infinite = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "Infinity" || s == "ComplexInfinity");
  let zero = |e: &Expr| is_zero(e) || matches!(e, Expr::Real(v) if *v == 0.0);
  if infinite(x) || infinite(y) {
    return Ok(if is_e {
      id_expr("Infinity")
    } else {
      Expr::Integer(0)
    });
  }
  if zero(x) || zero(y) {
    if !is_e {
      return Ok(cinf());
    }
    // R_E(0, y) = 2 Sqrt[y]/Pi.
    let other = if zero(x) { y } else { x };
    return eval_expr(&div2(times2(Expr::Integer(2), sqrt_of(other)), pi()));
  }
  if all_exact(args) {
    if expr_equal(x, y) {
      return if is_e {
        eval_expr(&sqrt_of(x))
      } else {
        recip_sqrt(x)
      };
    }
  } else if let (Some(x), Some(y)) =
    (try_extract_complex_f64(x), try_extract_complex_f64(y))
  {
    let [e, k] = carlson_complete(x, y);
    let value = if is_e { e } else { k };
    return Ok(if value.1 == 0.0 {
      Expr::Real(value.0)
    } else {
      build_complex_float_expr(value.0, value.1)
    });
  }
  Ok(unevaluated(name, &sorted_arguments(args)?))
}

/// The arguments of a symmetric integral in canonical order.
fn sorted_arguments(args: &[Expr]) -> Result<Vec<Expr>, InterpreterError> {
  let sorted = crate::evaluator::evaluate_function_call_ast(
    "Sort",
    &[Expr::List(args.to_vec().into())],
  )?;
  Ok(match &sorted {
    Expr::List(items) => items.to_vec(),
    _ => args.to_vec(),
  })
}

pub fn carlson_re_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  carlson_complete_ast("CarlsonRE", args)
}

pub fn carlson_rk_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  carlson_complete_ast("CarlsonRK", args)
}
