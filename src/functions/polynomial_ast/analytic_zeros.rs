//! Zeros of an entire function of one complex variable in a disk.
//!
//! `Reduce[f[z] == 0 && Abs[z] < r, z]` with a transcendental entire `f`
//! (built from polynomials, `Exp`, `Sin`, `Cos`, `Sinh`, `Cosh` and powers
//! of a constant base) has finitely many solutions. They are located by
//! the argument principle on a quadtree of squares covering the disk and
//! polished by Newton's method; the answer lists each distinct zero once,
//! exactly where a simple closed form is one, otherwise as the
//! transcendental root object `Root[{f, z0}]`.

use super::complex_numeric::{C, CNode, compile_complex_vars};
use crate::syntax::{BinaryOperator, ComparisonOp, Expr, UnaryOperator};
use std::f64::consts::PI;

fn call(name: &str, args: Vec<Expr>) -> Expr {
  Expr::FunctionCall {
    name: name.to_string(),
    args: args.into(),
  }
}

fn eval(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn mentions(e: &Expr, var: &str) -> bool {
  super::eliminate::contains_var(e, var)
}

/// Whether `e` is an entire function of `var` whose other parts are
/// numbers.
pub(crate) fn is_entire(e: &Expr, var: &str) -> bool {
  if !mentions(e, var) {
    return crate::functions::predicate_ast::is_numeric_q(e);
  }
  match e {
    Expr::Identifier(n) => n == var,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_entire(operand, var),
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times => {
        is_entire(left, var) && is_entire(right, var)
      }
      BinaryOperator::Divide => {
        !mentions(right, var) && is_entire(left, var) && is_entire(right, var)
      }
      BinaryOperator::Power => power_is_entire(left, right, var),
      _ => false,
    },
    Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
      ("Plus" | "Times", _) => args.iter().all(|a| is_entire(a, var)),
      ("Power", [base, exponent]) => power_is_entire(base, exponent, var),
      ("Exp" | "Sin" | "Cos" | "Sinh" | "Cosh", [a]) => is_entire(a, var),
      _ => false,
    },
    _ => false,
  }
}

/// `base^exponent` is entire for a non-negative integer power of an entire
/// base, and for a nonzero constant base raised to an entire exponent.
fn power_is_entire(base: &Expr, exponent: &Expr, var: &str) -> bool {
  if !mentions(base, var) {
    return is_entire(exponent, var)
      && crate::functions::math_ast::try_eval_to_f64(&call(
        "Abs",
        vec![base.clone()],
      ))
      .is_some_and(|m| m > 0.0);
  }
  matches!(exponent, Expr::Integer(n) if *n >= 0) && is_entire(base, var)
}

/// Whether `e` is a polynomial in `var` (those are left to the algebraic
/// solvers).
fn is_polynomial(e: &Expr, var: &str) -> bool {
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_polynomial(operand, var),
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
      left,
      right,
    } => is_polynomial(left, var) && is_polynomial(right, var),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      !mentions(e, var)
        || (matches!(right.as_ref(), Expr::Integer(n) if *n >= 0)
          && is_polynomial(left, var))
    }
    Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
      ("Plus" | "Times", _) => args.iter().all(|a| is_polynomial(a, var)),
      ("Power", [b, x]) => {
        !mentions(e, var)
          || (matches!(x, Expr::Integer(n) if *n >= 0) && is_polynomial(b, var))
      }
      _ => !mentions(e, var),
    },
    _ => true,
  }
}

/// Change of the argument of `f` along the segment from `a` to `b`, or
/// `None` when `f` (nearly) vanishes on it.
fn arg_change(
  f: &dyn Fn(C) -> C,
  (a, fa): (C, C),
  (b, fb): (C, C),
  depth: u32,
) -> Option<f64> {
  if !fa.is_finite() || !fb.is_finite() || fa.abs() == 0.0 || fb.abs() == 0.0 {
    return None;
  }
  let whole = fb.div(fa).arg();
  let m = C::new(f64::midpoint(a.re, b.re), f64::midpoint(a.im, b.im));
  let fm = f(m);
  if !fm.is_finite() || fm.abs() == 0.0 {
    return None;
  }
  let halves = fm.div(fa).arg() + fb.div(fm).arg();
  if whole.abs() < 0.5 && (halves - whole).abs() < 1e-9 {
    return Some(whole);
  }
  if depth == 0 {
    return None;
  }
  Some(
    arg_change(f, (a, fa), (m, fm), depth - 1)?
      + arg_change(f, (m, fm), (b, fb), depth - 1)?,
  )
}

/// Number of zeros (with multiplicity) of `f` in the square of half-width
/// `h` about `center`, by the argument principle.
fn winding(f: &dyn Fn(C) -> C, center: C, h: f64) -> Option<usize> {
  let corners = [
    C::new(center.re - h, center.im - h),
    C::new(center.re + h, center.im - h),
    C::new(center.re + h, center.im + h),
    C::new(center.re - h, center.im + h),
  ];
  const STEPS: usize = 8;
  let mut total = 0.0;
  for k in 0..4 {
    let (a, b) = (corners[k], corners[(k + 1) % 4]);
    let point =
      |t: f64| C::new(a.re + (b.re - a.re) * t, a.im + (b.im - a.im) * t);
    let mut prev = (a, f(a));
    for s in 1..=STEPS {
      let p = point(s as f64 / STEPS as f64);
      let next = (p, f(p));
      total += arg_change(f, prev, next, 40)?;
      prev = next;
    }
  }
  let turns = total / (2.0 * PI);
  let rounded = turns.round();
  ((turns - rounded).abs() < 0.1 && rounded >= 0.0).then_some(rounded as usize)
}

/// Newton's method for a zero of multiplicity `m` from `z`.
fn newton(
  f: &dyn Fn(C) -> C,
  df: &dyn Fn(C) -> C,
  mut z: C,
  m: usize,
) -> Option<C> {
  for _ in 0..100 {
    let (v, d) = (f(z), df(z));
    if v.abs() == 0.0 {
      return Some(z);
    }
    let step = v.div(d).mul(C::new(m as f64, 0.0));
    if !step.is_finite() {
      return None;
    }
    z = z.add(step.neg());
    if step.abs() <= 1e-15 * z.abs().max(1.0) {
      return Some(z);
    }
  }
  None
}

#[allow(clippy::too_many_arguments)]
fn search(
  f: &dyn Fn(C) -> C,
  df: &dyn Fn(C) -> C,
  center: C,
  h: f64,
  count: usize,
  depth: u32,
  small: f64,
  out: &mut Vec<(C, usize)>,
) -> Option<()> {
  if count == 0 {
    return Some(());
  }
  let inside =
    |z: C| (z.re - center.re).abs() <= h && (z.im - center.im).abs() <= h;
  // Near a multiple zero rounding noise hides the sign of `f`, so the
  // squares are not refined down to it: once small, a Newton step for that
  // multiplicity is tried and confirmed on a square of its own.
  let polished = (count == 1 || h < small)
    .then(|| newton(f, df, center, count))
    .flatten()
    .filter(|&z| inside(z));
  if let Some(z) = polished {
    let confirmed = count == 1
      || winding(f, z, h.min(1e-6 * z.abs().max(1.0))) == Some(count);
    if confirmed {
      out.push((z, count));
      return Some(());
    }
  }
  if depth >= 40 {
    out.push((center, count));
    return Some(());
  }
  let half = h / 2.0;
  let mut children = Vec::with_capacity(4);
  for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
    let c = C::new(center.re + dx * half, center.im + dy * half);
    match winding(f, c, half) {
      Some(n) => children.push((c, n)),
      None if h < small => {
        out.push((polished.unwrap_or(center), count));
        return Some(());
      }
      None => return None,
    }
  }
  for (c, n) in children {
    search(f, df, c, half, n, depth + 1, small, out)?;
  }
  Some(())
}

/// The distinct zeros of `f` (with multiplicities) in the disk `|z| < r`
/// (`|z| <= r` when `closed`), or `None` when they cannot be isolated.
fn zeros_in_disk(
  f: &dyn Fn(C) -> C,
  df: &dyn Fn(C) -> C,
  r: f64,
  closed: bool,
) -> Option<Vec<(C, usize)>> {
  // A square a little larger than the disk, its center slightly off the
  // origin so that no simple zero (0, ±1, ±I, …) falls on a grid line.
  let h = r * 1.05;
  let center = C::new(r * 1.234_567e-3, r * 0.987_654e-3);
  let mut found = Vec::new();
  let total = winding(f, center, h)?;
  if total > 500 {
    return None;
  }
  search(f, df, center, h, total, 0, h * 1e-3, &mut found)?;
  let mut distinct: Vec<(C, usize)> = Vec::new();
  for (z, m) in found {
    if let Some(same) = distinct
      .iter_mut()
      .find(|(w, _)| w.add(z.neg()).abs() <= 1e-9 * z.abs().max(1.0))
    {
      same.1 += m;
    } else {
      distinct.push((z, m));
    }
  }
  let tolerance = 1e-12 * r;
  distinct.retain(|(z, _)| {
    if closed {
      z.abs() <= r + tolerance
    } else {
      z.abs() < r - tolerance
    }
  });
  Some(distinct)
}

/// A simple exact number that `z` approximates and that is a zero of `f`
/// (a Gaussian rational with a small denominator, possibly times `Pi`).
fn exact_zero(f: &Expr, var: &str, z: C) -> Option<Expr> {
  let near = |x: f64| (x - x.round()).abs() <= 1e-9 * x.abs().max(1.0);
  for (unit, scale) in
    [(Expr::Integer(1), 1.0), (Expr::Constant("Pi".into()), PI)]
  {
    let (re, im) = (z.re / scale, z.im / scale);
    for q in 1..=12i128 {
      let (p_re, p_im) = (re * q as f64, im * q as f64);
      if !near(p_re) || !near(p_im) {
        continue;
      }
      let gaussian = call(
        "Complex",
        vec![
          call(
            "Rational",
            vec![Expr::Integer(p_re.round() as i128), Expr::Integer(q)],
          ),
          call(
            "Rational",
            vec![Expr::Integer(p_im.round() as i128), Expr::Integer(q)],
          ),
        ],
      );
      let candidate = eval(&call("Times", vec![gaussian, unit.clone()]))?;
      let value =
        eval(&crate::syntax::substitute_variable(f, var, &candidate))?;
      let zero = matches!(value, Expr::Integer(0))
        || matches!(
          eval(&call("Simplify", vec![value])),
          Some(Expr::Integer(0))
        );
      if zero {
        return Some(candidate);
      }
      break;
    }
  }
  None
}

/// `(f, r, closed)` from the conjuncts of `f == g && Abs[var] < r` (in
/// either order, with `<=`, `>` or `>=` as written).
fn disk_problem(expr: &Expr, var: &str) -> Option<(Expr, f64, bool)> {
  let mut parts = Vec::new();
  super::reduce::collect_and_constraints(expr, &mut parts);
  let [a, b] = parts.as_slice() else {
    return None;
  };
  let abs_var = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args }
      if name == "Abs" && matches!(args.as_slice(), [Expr::Identifier(v)] if v == var))
  };
  let bound = |c: &Expr| -> Option<(f64, bool)> {
    let Expr::Comparison {
      operands,
      operators,
    } = c
    else {
      return None;
    };
    let ([l, r], [op]) = (operands.as_slice(), operators.as_slice()) else {
      return None;
    };
    let (value, op) = if abs_var(l) {
      (r, *op)
    } else if abs_var(r) {
      // `r > Abs[z]` is an upper bound; `r < Abs[z]` a lower one, which
      // leaves infinitely many zeros.
      let flipped = match op {
        ComparisonOp::Greater => ComparisonOp::Less,
        ComparisonOp::GreaterEqual => ComparisonOp::LessEqual,
        _ => return None,
      };
      (l, flipped)
    } else {
      return None;
    };
    let closed = match op {
      ComparisonOp::Less => false,
      ComparisonOp::LessEqual => true,
      _ => return None,
    };
    let r = crate::functions::math_ast::try_eval_to_f64(value)?;
    (r > 0.0 && r.is_finite()).then_some((r, closed))
  };
  let equation = |c: &Expr| -> Option<Expr> {
    match c {
      Expr::Comparison {
        operands,
        operators,
      } if operators.as_slice() == [ComparisonOp::Equal] => {
        let [l, r] = operands.as_slice() else {
          return None;
        };
        eval(&call(
          "Plus",
          vec![l.clone(), call("Times", vec![Expr::Integer(-1), r.clone()])],
        ))
      }
      _ => None,
    }
  };
  let (f, (r, closed)) = match (equation(a), bound(b)) {
    (Some(f), Some(rb)) => (f, rb),
    _ => (equation(b)?, bound(a)?),
  };
  Some((f, r, closed))
}

/// `Reduce[f == g && Abs[z] < r, z]` for a transcendental entire `f - g`:
/// the disjunction of `z == zero` over its distinct zeros in the disk, or
/// `None` when the problem is not of that kind.
pub(crate) fn reduce_entire_in_disk(expr: &Expr, var: &str) -> Option<Expr> {
  let (f, r, closed) = disk_problem(expr, var)?;
  if !mentions(&f, var) || is_polynomial(&f, var) || !is_entire(&f, var) {
    return None;
  }
  let vars = [var.to_string()];
  let df = eval(&call("D", vec![f.clone(), Expr::Identifier(var.into())]))?;
  let (Some(fc), Some(dfc)) = (
    compile_complex_vars(&f, &vars),
    compile_complex_vars(&df, &vars),
  ) else {
    return None;
  };
  let fv = |z: C| CNode::eval_c(&fc, &[z]);
  let dfv = |z: C| CNode::eval_c(&dfc, &[z]);
  let mut zeros = zeros_in_disk(&fv, &dfv, r, closed)?;
  // A function real on the real line has real zeros and conjugate pairs:
  // rounding noise in the imaginary part of a real zero is dropped.
  let real_valued = [C::new(0.3, 0.7), C::new(-1.1, 0.4), C::new(0.6, -1.3)]
    .iter()
    .all(|&z| {
      let (a, b) = (fv(z), fv(C::new(z.re, -z.im)));
      (a.re - b.re).abs() <= 1e-10 * a.abs().max(1.0)
        && (a.im + b.im).abs() <= 1e-10 * a.abs().max(1.0)
    });
  let close = |a: f64, b: f64, z: C| (a - b).abs() <= 1e-9 * z.abs().max(1.0);
  if real_valued {
    for (z, _) in &mut zeros {
      if z.im.abs() <= 1e-10 * z.abs().max(1.0) {
        z.im = 0.0;
      }
    }
    // The zeros in the lower half-plane mirror those in the upper one.
    let upper: Vec<C> = zeros
      .iter()
      .map(|(z, _)| *z)
      .filter(|z| z.im > 0.0)
      .collect();
    for (z, _) in zeros.iter_mut().filter(|(z, _)| z.im < 0.0) {
      if let Some(w) = upper
        .iter()
        .find(|w| close(w.re, z.re, *z) && close(w.im, -z.im, *z))
      {
        *z = C::new(w.re, -w.im);
      }
    }
  }
  zeros.sort_by(|(a, _), (b, _)| {
    if close(a.re, b.re, *a) {
      a.im.total_cmp(&b.im)
    } else {
      a.re.total_cmp(&b.re)
    }
  });
  let x = Expr::Identifier(var.to_string());
  let function = Expr::Function {
    body: Box::new(crate::syntax::substitute_variable(&f, var, &Expr::Slot(1))),
  };
  let mut equalities = Vec::with_capacity(zeros.len());
  for (z, _) in zeros {
    let value = if let Some(exact) = exact_zero(&f, var, z) {
      exact
    } else {
      let approx = super::solve::complex_machine_value(z.re, z.im);
      let x0 = super::solve::transcendental_root_value(&function, &approx)
        .unwrap_or(approx);
      call("Root", vec![Expr::List(vec![function.clone(), x0].into())])
    };
    equalities.push(super::helpers::make_equality(&x, &value));
  }
  Some(super::helpers::build_or(equalities))
}
