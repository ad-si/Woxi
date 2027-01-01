//! `Reduce` of one transcendental equation `f == g` in a bounded region:
//! a disk `Abs[z] < r` of the complex plane, or an interval `a < x < b` of
//! the real line.
//!
//! When `f - g` is an entire function of the variable (built from
//! polynomials, `Exp`, `Sin`, `Cos`, `Sinh` and `Cosh`), it has finitely
//! many zeros in the region. They are isolated by the argument principle:
//! the winding number of `f - g` around a rectangle counts its zeros
//! inside (with multiplicity), so rectangles are halved until each holds a
//! single root, which Newton's method then refines. A root that is a small
//! rational, or a small rational multiple of `Pi`, is given exactly; any
//! other is the transcendental root object `Root[{f - g &, x0}]`.

use super::complex_numeric::{C, CNode, compile_complex_vars};
use super::reduce::{CompOp, collect_and_constraints, extract_comparison};
use crate::syntax::{BinaryOperator, ComparisonOp, Expr, UnaryOperator};

/// The region the equation is restricted to.
enum Region {
  /// `Abs[z] < r` (or `<=` when `closed`), over the complex numbers.
  Disk { r: f64, closed: bool },
  /// `lo < x < hi` with each end open or closed, over the reals.
  Interval {
    lo: f64,
    hi: f64,
    lo_closed: bool,
    hi_closed: bool,
  },
}

/// The equation's roots in its bounded region as a disjunction of
/// `var == root`, or `None` when the system is not one transcendental
/// equation for an entire function together with such a bound.
///
/// `found` is the answer the general methods gave (`False`, or a
/// disjunction of `var == value`): its values are kept for the roots they
/// name, and the roots they miss are added. `None` too when `found` names
/// a value that is no root located here.
pub(crate) fn reduce_analytic_in_region(
  args: &[Expr],
  found: &Expr,
) -> Option<Expr> {
  let (system, var, reals) = match args {
    [system, v] => (system, single_var(v)?, false),
    [system, v, Expr::Identifier(d)] if d == "Reals" || d == "Complexes" => {
      (system, single_var(v)?, d == "Reals")
    }
    _ => return None,
  };
  let mut conjuncts = Vec::new();
  collect_and_constraints(system, &mut conjuncts);
  let mut equation: Option<Expr> = None;
  let mut region: Option<Region> = None;
  for c in &conjuncts {
    if let Some((lhs, rhs, CompOp::Equal)) = extract_comparison(c) {
      if equation.is_some() {
        return None;
      }
      equation = Some(
        crate::evaluator::evaluate_expr_to_expr(&call(
          "Plus",
          vec![lhs, call("Times", vec![Expr::Integer(-1), rhs])],
        ))
        .ok()?,
      );
    } else {
      if region.is_some() {
        return None;
      }
      region = Some(parse_region(c, &var)?);
    }
  }
  let (f, region) = (equation?, region?);
  if !is_entire(&f, &var) || !has_transcendental(&f, &var) {
    return None;
  }
  let region = match region {
    Region::Disk { r, closed } if reals => Region::Interval {
      lo: -r,
      hi: r,
      lo_closed: closed,
      hi_closed: closed,
    },
    other => other,
  };
  let real_valued = !mentions_i(&f);
  if matches!(region, Region::Interval { .. }) && !real_valued {
    return None;
  }
  let vars = [var.clone()];
  let fc = compile_complex_vars(&f, &vars)?;
  let derivative = crate::evaluator::evaluate_expr_to_expr(&call(
    "D",
    vec![f.clone(), Expr::Identifier(var.clone())],
  ))
  .ok()?;
  let dc = compile_complex_vars(&derivative, &vars)?;
  let finder = Finder { f: &fc, df: &dc };

  let (rect, keep): (Rect, Box<dyn Fn(C) -> bool>) = match region {
    Region::Disk { r, closed } => {
      if !(r > 0.0 && r.is_finite()) {
        return None;
      }
      let pad = r * 0.013_7;
      (
        Rect {
          x0: -r - pad,
          x1: r + pad * 1.13,
          y0: -r - pad * 0.91,
          y1: r + pad * 1.07,
        },
        Box::new(move |z: C| {
          let m = z.abs();
          if closed {
            m <= r * (1.0 + 1e-12)
          } else {
            m < r
          }
        }),
      )
    }
    Region::Interval {
      lo,
      hi,
      lo_closed,
      hi_closed,
    } => {
      if !(lo < hi && lo.is_finite() && hi.is_finite()) {
        return None;
      }
      let w = hi - lo;
      let pad = w * 0.011_3;
      let h = (w * 0.05).min(0.25);
      (
        Rect {
          x0: lo - pad,
          x1: hi + pad * 1.17,
          y0: -h * 0.93,
          y1: h,
        },
        Box::new(move |z: C| {
          let tol = 1e-9 * (1.0 + z.re.abs());
          z.im.abs() <= tol
            && (if lo_closed { z.re >= lo } else { z.re > lo })
            && (if hi_closed { z.re <= hi } else { z.re < hi })
        }),
      )
    }
  };
  let total = finder.winding(&rect)?;
  if !(0..=64).contains(&total) {
    return None;
  }
  let mut isolated: Vec<(C, i64)> = Vec::new();
  finder.isolate(&rect, total, 0, &mut isolated)?;
  let mut roots: Vec<C> = Vec::with_capacity(isolated.len());
  for (z, m) in isolated {
    // A zero of multiplicity m is a simple zero of the (m-1)-th
    // derivative, where Newton's method pins it down to machine
    // precision.
    let z = if m > 1 {
      let higher = |k: i64| {
        crate::evaluator::evaluate_expr_to_expr(&call(
          "D",
          vec![
            f.clone(),
            Expr::List(
              vec![Expr::Identifier(var.clone()), Expr::Integer(k as i128)]
                .into(),
            ),
          ],
        ))
        .ok()
        .and_then(|d| compile_complex_vars(&d, &vars))
      };
      match (higher(m - 1), higher(m)) {
        (Some(g), Some(dg)) => {
          let polished = Finder { f: &g, df: &dg }.newton(z, 1.0);
          polished
            .filter(|p| C::new(p.re - z.re, p.im - z.im).abs() < 1e-3)
            .unwrap_or(z)
        }
        _ => z,
      }
    } else {
      z
    };
    roots.push(if real_valued && z.im.abs() <= 1e-7 * (1.0 + z.re.abs()) {
      // A real function's root on the real line is exactly real.
      if m > 1 {
        C::new(z.re, 0.0)
      } else {
        finder.newton_real(z.re)
      }
    } else {
      z
    });
  }
  let mut roots: Vec<C> = roots.into_iter().filter(|z| keep(*z)).collect();
  if real_valued {
    // A real function's complex roots come in conjugate pairs: the one
    // above the real line is made the exact mirror of the one below.
    let below: Vec<C> = roots.iter().copied().filter(|z| z.im < 0.0).collect();
    for z in roots.iter_mut().filter(|z| z.im > 0.0) {
      if let Some(w) = below.iter().find(|w| {
        C::new(w.re - z.re, w.im + z.im).abs() <= 1e-7 * (1.0 + z.abs())
      }) {
        *z = C::new(w.re, -w.im);
      }
    }
  }
  // By real part, then imaginary part; real parts that agree to rounding
  // count as equal.
  roots.sort_by(|a, b| {
    if (a.re - b.re).abs() <= 1e-9 * (1.0 + a.re.abs().max(b.re.abs())) {
      a.im.total_cmp(&b.im)
    } else {
      a.re.total_cmp(&b.re)
    }
  });
  roots.dedup_by(|a, b| {
    C::new(a.re - b.re, a.im - b.im).abs() <= 1e-9 * (1.0 + a.abs())
  });

  let x = Expr::Identifier(var.clone());
  let body = crate::syntax::substitute_variable(&f, &var, &Expr::Slot(1));
  let function = Expr::Function {
    body: Box::new(body),
  };
  // The values the general methods found, with their numeric values.
  let mut known: Vec<(C, Expr, bool)> = Vec::new();
  if !matches!(found, Expr::Identifier(f) if f == "False") {
    for term in super::reduce::collect_or_terms(found) {
      let (lhs, value, CompOp::Equal) = extract_comparison(&term)? else {
        return None;
      };
      if !matches!(&lhs, Expr::Identifier(n) if *n == var) {
        return None;
      }
      let (re, im) = crate::functions::math_ast::numeric_complex_value(&value)?;
      known.push((C::new(re, im), value, false));
    }
  }
  let mut parts = Vec::with_capacity(roots.len());
  for z in roots {
    let matching = known.iter_mut().find(|(w, _, _)| {
      C::new(w.re - z.re, w.im - z.im).abs() <= 1e-7 * (1.0 + z.abs())
    });
    let value = if let Some((_, value, used)) = matching {
      *used = true;
      Some(value.clone())
    } else {
      None
    };
    let value =
      value
        .or_else(|| exact_root(&f, &var, z))
        .unwrap_or_else(|| {
          let x0 = if z.im == 0.0 {
            Expr::Real(z.re)
          } else {
            call("Complex", vec![Expr::Real(z.re), Expr::Real(z.im)])
          };
          call("Root", vec![Expr::List(vec![function.clone(), x0].into())])
        });
    parts.push(Expr::Comparison {
      operands: vec![x.clone(), value],
      operators: vec![ComparisonOp::Equal],
    });
  }
  if known.iter().any(|(_, _, used)| !used) {
    return None;
  }
  let result = match parts.len() {
    0 => Expr::Identifier("False".to_string()),
    1 => parts.pop().unwrap(),
    _ => call("Or", parts),
  };
  crate::evaluator::evaluate_expr_to_expr(&result).ok()
}

fn call(name: &str, args: Vec<Expr>) -> Expr {
  Expr::FunctionCall {
    name: name.to_string(),
    args: args.into(),
  }
}

fn single_var(spec: &Expr) -> Option<String> {
  match spec {
    Expr::Identifier(v) => Some(v.clone()),
    Expr::List(items) => match items.as_slice() {
      [Expr::Identifier(v)] => Some(v.clone()),
      _ => None,
    },
    _ => None,
  }
}

fn number(e: &Expr) -> Option<f64> {
  if !crate::functions::predicate_ast::is_numeric_q(e) {
    return None;
  }
  crate::functions::math_ast::try_eval_to_f64(e)
}

/// The bound `Abs[z] < r` (any of `<`, `<=`, `>`, `>=` with `Abs[z]` on
/// either side) or the interval `a < x < b` (also `b > x > a`).
fn parse_region(c: &Expr, var: &str) -> Option<Region> {
  let is_var = |e: &Expr| matches!(e, Expr::Identifier(n) if n == var);
  let is_abs = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args }
      if name == "Abs" && args.len() == 1 && is_var(&args[0]))
  };
  if let Some((lhs, rhs, op)) = extract_comparison(c) {
    // Put `Abs[z]` on the left.
    let (side, op) = if is_abs(&lhs) {
      (rhs, op)
    } else if is_abs(&rhs) {
      let flipped = match op {
        CompOp::Less => CompOp::Greater,
        CompOp::LessEqual => CompOp::GreaterEqual,
        CompOp::Greater => CompOp::Less,
        CompOp::GreaterEqual => CompOp::LessEqual,
        _ => return None,
      };
      (lhs, flipped)
    } else {
      return None;
    };
    let r = number(&side)?;
    return match op {
      CompOp::Less => Some(Region::Disk { r, closed: false }),
      CompOp::LessEqual => Some(Region::Disk { r, closed: true }),
      _ => None,
    };
  }
  let Expr::Comparison {
    operands,
    operators,
  } = c
  else {
    return None;
  };
  let [a, x, b] = operands.as_slice() else {
    return None;
  };
  if !is_var(x) {
    return None;
  }
  let (a, b) = (number(a)?, number(b)?);
  let closed = |op: &ComparisonOp| {
    matches!(op, ComparisonOp::LessEqual | ComparisonOp::GreaterEqual)
  };
  match operators.as_slice() {
    [
      o1 @ (ComparisonOp::Less | ComparisonOp::LessEqual),
      o2 @ (ComparisonOp::Less | ComparisonOp::LessEqual),
    ] => Some(Region::Interval {
      lo: a,
      hi: b,
      lo_closed: closed(o1),
      hi_closed: closed(o2),
    }),
    [
      o1 @ (ComparisonOp::Greater | ComparisonOp::GreaterEqual),
      o2 @ (ComparisonOp::Greater | ComparisonOp::GreaterEqual),
    ] => Some(Region::Interval {
      lo: b,
      hi: a,
      lo_closed: closed(o2),
      hi_closed: closed(o1),
    }),
    _ => None,
  }
}

fn mentions(e: &Expr, var: &str) -> bool {
  !crate::functions::calculus_ast::is_constant_wrt(e, var)
}

fn mentions_i(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(n) | Expr::Constant(n) => n == "I",
    Expr::FunctionCall { name, args } => {
      name == "Complex" || args.iter().any(mentions_i)
    }
    Expr::BinaryOp { left, right, .. } => mentions_i(left) || mentions_i(right),
    Expr::UnaryOp { operand, .. } => mentions_i(operand),
    _ => false,
  }
}

/// Whether `e` is an entire function of `var`: numbers, sums and products,
/// non-negative integer powers, exponentials with a constant base, and
/// `Exp`, `Sin`, `Cos`, `Sinh`, `Cosh` of entire arguments.
fn is_entire(e: &Expr, var: &str) -> bool {
  if !mentions(e, var) {
    return crate::functions::predicate_ast::is_numeric_q(e);
  }
  let power = |base: &Expr, exponent: &Expr| {
    if mentions(exponent, var) {
      // b^g(z) = Exp[g(z) Log[b]] for a constant b ≠ 0.
      !mentions(base, var)
        && is_entire(exponent, var)
        && number(base).is_some_and(|b| b > 0.0)
    } else {
      matches!(exponent, Expr::Integer(n) if *n >= 0) && is_entire(base, var)
    }
  };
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
        is_entire(left, var)
          && !mentions(right, var)
          && number(right).is_some_and(|d| d != 0.0)
      }
      BinaryOperator::Power => power(left, right),
      _ => false,
    },
    Expr::FunctionCall { name, args } => match (name.as_str(), args.as_slice())
    {
      ("Plus" | "Times", _) => args.iter().all(|a| is_entire(a, var)),
      ("Power", [b, x]) => power(b, x),
      ("Exp" | "Sin" | "Cos" | "Sinh" | "Cosh", [a]) => is_entire(a, var),
      _ => false,
    },
    _ => false,
  }
}

/// Whether a transcendental function of `var` occurs in `e` (a polynomial
/// equation is reduced by the algebraic methods instead).
fn has_transcendental(e: &Expr, var: &str) -> bool {
  if !mentions(e, var) {
    return false;
  }
  match e {
    Expr::FunctionCall { name, args } => {
      matches!(name.as_str(), "Exp" | "Sin" | "Cos" | "Sinh" | "Cosh")
        || (name == "Power" && args.len() == 2 && mentions(&args[1], var))
        || args.iter().any(|a| has_transcendental(a, var))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      right,
      ..
    } if mentions(right, var) => true,
    Expr::BinaryOp { left, right, .. } => {
      has_transcendental(left, var) || has_transcendental(right, var)
    }
    Expr::UnaryOp { operand, .. } => has_transcendental(operand, var),
    _ => false,
  }
}

#[derive(Clone, Copy, Debug)]
struct Rect {
  x0: f64,
  x1: f64,
  y0: f64,
  y1: f64,
}

impl Rect {
  fn size(&self) -> f64 {
    (self.x1 - self.x0).max(self.y1 - self.y0)
  }
  fn center(&self) -> C {
    C::new(
      f64::midpoint(self.x0, self.x1),
      f64::midpoint(self.y0, self.y1),
    )
  }
  fn contains(&self, z: C) -> bool {
    z.re >= self.x0 && z.re <= self.x1 && z.im >= self.y0 && z.im <= self.y1
  }
  /// The two halves of the rectangle, split across its longer side at
  /// the fraction `t` of the way.
  fn halves(&self, t: f64) -> (Rect, Rect) {
    if self.x1 - self.x0 >= self.y1 - self.y0 {
      let m = self.x0 + (self.x1 - self.x0) * t;
      (Rect { x1: m, ..*self }, Rect { x0: m, ..*self })
    } else {
      let m = self.y0 + (self.y1 - self.y0) * t;
      (Rect { y1: m, ..*self }, Rect { y0: m, ..*self })
    }
  }
}

struct Finder<'a> {
  f: &'a CNode,
  df: &'a CNode,
}

/// The angle from `a` to `b` in (-π, π].
fn angle(a: C, b: C) -> f64 {
  b.div(a).arg()
}

impl Finder<'_> {
  fn f(&self, z: C) -> C {
    self.f.eval_c(&[z])
  }

  /// The change of `arg f` along the segment from `a` to `b`, sampled
  /// finely enough that no turn is missed, or `None` when `f` (nearly)
  /// vanishes on it.
  fn phase_change(&self, a: C, fa: C, b: C, fb: C, depth: u32) -> Option<f64> {
    let m = C::new(f64::midpoint(a.re, b.re), f64::midpoint(a.im, b.im));
    let fm = self.f(m);
    if !fm.is_finite() || fm.abs() == 0.0 {
      return None;
    }
    let (d1, d2) = (angle(fa, fm), angle(fm, fb));
    let whole = angle(fa, fb);
    let smooth = d1.abs() < 0.4
      && d2.abs() < 0.4
      && (d1 + d2 - whole).abs() < 1e-9
      && depth >= 3;
    if smooth {
      return Some(d1 + d2);
    }
    if depth > 40 {
      return None;
    }
    // Where |f| dips far below its size at the ends, a zero sits on (or
    // next to) the segment.
    let scale = fa.abs().max(fb.abs());
    if fm.abs() < 1e-13 * scale {
      return None;
    }
    Some(
      self.phase_change(a, fa, m, fm, depth + 1)?
        + self.phase_change(m, fm, b, fb, depth + 1)?,
    )
  }

  /// The number of zeros of `f` inside the rectangle, counted with
  /// multiplicity, or `None` when one lies on its boundary.
  fn winding(&self, r: &Rect) -> Option<i64> {
    let corners = [
      C::new(r.x0, r.y0),
      C::new(r.x1, r.y0),
      C::new(r.x1, r.y1),
      C::new(r.x0, r.y1),
    ];
    let values: Vec<C> = corners.iter().map(|&z| self.f(z)).collect();
    if values.iter().any(|v| !v.is_finite() || v.abs() == 0.0) {
      return None;
    }
    let mut total = 0.0;
    for i in 0..4 {
      let j = (i + 1) % 4;
      total +=
        self.phase_change(corners[i], values[i], corners[j], values[j], 0)?;
    }
    let turns = total / std::f64::consts::TAU;
    let n = turns.round();
    ((turns - n).abs() < 0.1).then_some(n as i64)
  }

  /// Newton's method from `z` for a zero of multiplicity `m`.
  fn newton(&self, mut z: C, m: f64) -> Option<C> {
    for _ in 0..100 {
      let fz = self.f(z);
      if fz.abs() == 0.0 {
        return Some(z);
      }
      let d = self.df.eval_c(&[z]);
      let step = fz.div(d).mul(C::new(m, 0.0));
      if !step.is_finite() {
        return None;
      }
      z = C::new(z.re - step.re, z.im - step.im);
      if step.abs() <= 1e-15 * (1.0 + z.abs()) {
        return Some(z);
      }
    }
    Some(z)
  }

  /// A real root refined on the real line.
  fn newton_real(&self, x: f64) -> C {
    let mut z = C::new(x, 0.0);
    for _ in 0..60 {
      let fz = self.f(z);
      let d = self.df.eval_c(&[z]);
      if fz.re == 0.0 || d.re == 0.0 {
        break;
      }
      let next = z.re - fz.re / d.re;
      if !next.is_finite() || (next - z.re).abs() > 1e-3 * (1.0 + x.abs()) {
        break;
      }
      let done = (next - z.re).abs() <= 1e-16 * (1.0 + next.abs());
      z = C::new(next, 0.0);
      if done {
        break;
      }
    }
    z
  }

  /// The `count` zeros inside `r`, each once, appended to `out`.
  fn isolate(
    &self,
    r: &Rect,
    count: i64,
    depth: u32,
    out: &mut Vec<(C, i64)>,
  ) -> Option<()> {
    if count == 0 {
      return Some(());
    }
    if count == 1
      && let Some(z) = self.newton(r.center(), 1.0)
      && r.contains(z)
      && self.f(z).abs() <= 1e-8 * (1.0 + self.df.eval_c(&[z]).abs())
    {
      out.push((z, 1));
      return Some(());
    }
    // A zero of multiplicity `count`: the modified Newton iteration finds
    // it, and a small box around it holds all `count` zeros.
    if count >= 2
      && let Some(z) = self.newton(r.center(), count as f64)
      && r.contains(z)
    {
      let h = (r.size() * 1e-3).max(1e-6 * (1.0 + z.abs()));
      let small = Rect {
        x0: z.re - h,
        x1: z.re + h * 1.09,
        y0: z.im - h * 0.97,
        y1: z.im + h * 1.03,
      };
      if self.winding(&small) == Some(count) {
        out.push((z, count));
        return Some(());
      }
    }
    if r.size() < 1e-7 || depth > 80 {
      // One zero of multiplicity `count` (or a cluster too tight to part).
      let z = self.newton(r.center(), count as f64)?;
      out.push((if r.contains(z) { z } else { r.center() }, count));
      return Some(());
    }
    // Split off-center, retrying elsewhere when a zero sits on the cut.
    for t in [0.5, 0.471, 0.537, 0.419, 0.583] {
      let (a, b) = r.halves(t);
      let (Some(na), Some(nb)) = (self.winding(&a), self.winding(&b)) else {
        continue;
      };
      if na + nb != count || na < 0 || nb < 0 {
        continue;
      }
      self.isolate(&a, na, depth + 1, out)?;
      self.isolate(&b, nb, depth + 1, out)?;
      return Some(());
    }
    None
  }
}

/// The root near `z` as an exact number, when one of its parts is a small
/// rational or rational multiple of `Pi` and `f` vanishes there exactly.
fn exact_root(f: &Expr, var: &str, z: C) -> Option<Expr> {
  let candidates = |v: f64| -> Vec<Expr> {
    if v.abs() <= 1e-12 {
      return vec![Expr::Integer(0)];
    }
    let mut found = Vec::new();
    for (unit, scale) in [(None, 1.0), (Some("Pi"), std::f64::consts::PI)] {
      for q in 1..=12_i128 {
        let p = (v / scale * q as f64).round();
        if p == 0.0 || (p / q as f64 * scale - v).abs() > 1e-9 * v.abs() {
          continue;
        }
        let ratio =
          call("Rational", vec![Expr::Integer(p as i128), Expr::Integer(q)]);
        found.push(match unit {
          None => ratio,
          Some(u) => {
            call("Times", vec![ratio, Expr::Identifier(u.to_string())])
          }
        });
        break;
      }
    }
    found
  };
  let res = candidates(z.re);
  let ims = if z.im == 0.0 {
    vec![Expr::Integer(0)]
  } else {
    candidates(z.im)
  };
  for re in &res {
    for im in &ims {
      let value = crate::evaluator::evaluate_expr_to_expr(&call(
        "Plus",
        vec![
          re.clone(),
          call("Times", vec![im.clone(), Expr::Identifier("I".to_string())]),
        ],
      ))
      .ok()?;
      let at = crate::evaluator::evaluate_expr_to_expr(&call(
        "Simplify",
        vec![crate::syntax::substitute_variable(f, var, &value)],
      ))
      .ok()?;
      if matches!(at, Expr::Integer(0)) {
        return Some(value);
      }
    }
  }
  None
}
