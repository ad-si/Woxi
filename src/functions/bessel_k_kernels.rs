//! Integrals over a half line or the whole line whose value is a Bessel
//! function of the second kind (DLMF 10.32):
//!
//! - `(t^2 - a^2)^p E^(-s t)` times a power of `t`, from `a`;
//! - `(t^2 + a^2)^p Cos[s t]`, from 0 or over the whole line;
//! - `t^p E^(-a t^q - b/t^q)`, from 0;
//!
//! and the Laplace transform of `1/Sqrt[t^2 + a^2]`, a Struve function.

use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::dsolve_tools::{ev, eval, is_zero};
use crate::functions::integrate_kernels::{Conditions, linear, terms_of};
use crate::functions::math_ast::{
  expr_to_rational, extract_base_exponent, make_rational, try_eval_to_f64,
};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::helpers::*;
use crate::syntax::Expr;

/// The highest power of `t` beside the root.
const MAX_POWER: i128 = 12;

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn product(factors: Vec<Expr>) -> Expr {
  ev("Times", factors)
}

/// `BesselK[order, z]`, elementary for a half-integer order.
fn bessel_k(order: Expr, z: Expr) -> Expr {
  let half_integer = matches!(expr_to_rational(&order), Some((_, 2)));
  let value = eval(&call("BesselK", vec![order, z]));
  if half_integer {
    ev("FunctionExpand", vec![value])
  } else {
    value
  }
}

/// `(scale (t^2 + square))^p` with a power that is no integer, and the rest
/// of the integrand.
struct Root {
  /// `scale^p`.
  scale: Expr,
  square: Expr,
  p: Expr,
  rest: Expr,
}

impl Root {
  fn of(f: &Expr, var: &str) -> Option<Self> {
    let mut found = None;
    let mut rest = Vec::new();
    for factor in collect_multiplicative_factors(f) {
      let (base, p) = extract_base_exponent(&factor);
      let quadratic = || {
        let list = ev("CoefficientList", vec![base.clone(), id_expr(var)]);
        let Expr::List(items) = &list else {
          return None;
        };
        match items.as_slice() {
          [c, b, a] if is_zero(b) && !is_zero(c) => {
            Some((a.clone(), eval(&div2(c.clone(), a.clone()))))
          }
          _ => None,
        }
      };
      if found.is_none()
        && matches!(expr_to_rational(&p), Some((_, d)) if d > 1)
        && !is_constant_wrt(&base, var)
        && !matches!(base, Expr::Identifier(_))
        && let Some((scale, square)) = quadratic()
      {
        found = Some((eval(&pow2(scale, p.clone())), square, p));
      } else {
        rest.push(factor);
      }
    }
    let (scale, square, p) = found?;
    Some(Self {
      scale,
      square,
      p,
      rest: eval(&times(rest)),
    })
  }
}

/// `∫_a^∞ t^n E^(-s t) (t^2 - a^2)^p dt`.
fn beyond_branch_point(n: i128, p: &Expr, a: &Expr, s: &Expr) -> Expr {
  if n >= 2 {
    // t^2 == (t^2 - a^2) + a^2.
    let raised = ev("Plus", vec![p.clone(), int(1)]);
    return ev(
      "Plus",
      vec![
        beyond_branch_point(n - 2, &raised, a, s),
        times2(pow2(a.clone(), int(2)), beyond_branch_point(n - 2, p, a, s)),
      ],
    );
  }
  let order = ev("Plus", vec![p.clone(), make_rational(1, 2)]);
  let mut factors = vec![
    call1("Gamma", ev("Plus", vec![p.clone(), int(1)])),
    pow2(call1("Sqrt", const_expr("Pi")), int(-1)),
    pow2(times2(int(2), a.clone()), order.clone()),
    pow2(s.clone(), eval(&neg(order.clone()))),
    bessel_k(
      ev("Plus", vec![order, int(n)]),
      times2(a.clone(), s.clone()),
    ),
  ];
  if n == 1 {
    factors.push(a.clone());
  }
  product(factors)
}

/// The positive root of `square` under the assumptions.
fn positive_root(square: &Expr, conditions: &Conditions) -> Option<Expr> {
  let root = ev("Simplify", vec![call1("Sqrt", square.clone())]);
  (conditions.known_sign(&root) == Some(1)).then_some(root)
}

/// The integral of `f` over `(lo, hi)` when it is one of these; what the
/// assumptions leave open is noted in `conditions`, or in `more` when it is
/// no inequality.
pub(crate) fn bessel_k_integral(
  f: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
  conditions: &mut Conditions,
  more: &mut Vec<Expr>,
) -> Option<Expr> {
  if !crate::functions::calculus_ast::is_infinity(hi) {
    return None;
  }
  let whole = crate::functions::calculus_ast::is_negative_infinity(lo);
  let Some(root) = Root::of(f, var) else {
    return if is_zero(lo) {
      two_exponentials(f, var, conditions)
    } else {
      None
    };
  };
  let p = try_eval_to_f64(&root.p)?;
  if whole || is_zero(lo) {
    // Cos[s t], constants beside it.
    let mut constant = vec![root.scale.clone()];
    let mut slope = None;
    let mut others = Vec::new();
    for factor in collect_multiplicative_factors(&root.rest) {
      match &factor {
        c if is_constant_wrt(c, var) => constant.push(factor),
        Expr::FunctionCall { name, args }
          if name == "Cos" && args.len() == 1 && slope.is_none() =>
        {
          let (s, offset) = linear(&args[0], var)?;
          is_zero(&offset).then_some(())?;
          slope = Some(s);
        }
        _ => others.push(factor),
      }
    }
    if let (Some(s), true) = (&slope, others.is_empty()) {
      if p >= 0.0 {
        return None;
      }
      let a = positive_root(&root.square, conditions)?;
      let s = match conditions.known_sign(s) {
        Some(1) => s.clone(),
        Some(-1) => eval(&neg(s.clone())),
        Some(_) => return None,
        None => {
          more.push(call("Element", vec![s.clone(), id_expr("Reals")]));
          ev("Abs", vec![s.clone()])
        }
      };
      let order = eval(&minus2(make_rational(-1, 2), root.p.clone()));
      constant.extend([
        int(if whole { 2 } else { 1 }),
        call1("Sqrt", const_expr("Pi")),
        pow2(div2(s.clone(), times2(int(2), a.clone())), order.clone()),
        pow2(call1("Gamma", eval(&neg(root.p.clone()))), int(-1)),
        bessel_k(order, times2(a, s)),
      ]);
      return Some(product(constant));
    }
    if whole || p != -0.5 {
      return None;
    }
    // E^(-s t)/Sqrt[t^2 + a^2].
    let terms = terms_of(&root.rest, var)?;
    let [term] = terms.as_slice() else {
      return None;
    };
    let ([((1, 1), rate)], true) = (&term.rates[..], is_zero(&term.power))
    else {
      return None;
    };
    let a = positive_root(&root.square, conditions)?;
    let s = eval(&neg(rate.clone()));
    conditions.require(&s)?;
    let z = eval(&times2(a, s));
    return Some(product(vec![
      root.scale,
      term.coefficient.clone(),
      div2(const_expr("Pi"), int(2)),
      minus2(
        call("StruveH", vec![int(0), z.clone()]),
        call("BesselY", vec![int(0), z]),
      ),
    ]));
  }
  // From the branch point on.
  let at_start = eval(&plus2(pow2(lo.clone(), int(2)), root.square.clone()));
  if p <= -1.0 || !is_zero(&at_start) || conditions.known_sign(lo) != Some(1) {
    return None;
  }
  let mut parts = Vec::new();
  for term in terms_of(&root.rest, var)? {
    let ([((1, 1), rate)], Expr::Integer(n)) = (&term.rates[..], &term.power)
    else {
      return None;
    };
    if !(0..=MAX_POWER).contains(n) {
      return None;
    }
    let s = eval(&neg(rate.clone()));
    conditions.require(&s)?;
    parts.push(product(vec![
      root.scale.clone(),
      term.coefficient.clone(),
      beyond_branch_point(*n, &root.p, lo, &s),
    ]));
  }
  Some(eval(&plus(parts)))
}

/// `∫_0^∞ c t^p E^(-a t^q - b t^-q) dt`.
fn two_exponentials(
  f: &Expr,
  var: &str,
  conditions: &mut Conditions,
) -> Option<Expr> {
  let mut constant = Vec::new();
  let mut power = Vec::new();
  // The terms c t^q of the exponent.
  let mut rates: Vec<((i128, i128), Expr)> = Vec::new();
  for factor in collect_multiplicative_factors(f) {
    if is_constant_wrt(&factor, var) {
      constant.push(factor);
      continue;
    }
    let (base, exponent) = extract_base_exponent(&factor);
    match &base {
      Expr::Identifier(t) if t == var && is_constant_wrt(&exponent, var) => {
        power.push(exponent);
      }
      Expr::Constant(e) | Expr::Identifier(e) if e == "E" => {
        for term in collect_additive_terms(&ev("Expand", vec![exponent])) {
          if is_constant_wrt(&term, var) {
            constant.push(pow2(base.clone(), term));
            continue;
          }
          let terms = terms_of(&term, var)?;
          let [t] = terms.as_slice() else {
            return None;
          };
          if !t.rates.is_empty() {
            return None;
          }
          rates.push((expr_to_rational(&t.power)?, t.coefficient.clone()));
        }
      }
      _ => return None,
    }
  }
  rates.sort_by_key(|((q, _), _)| -q);
  let [((q, d), up), ((r, e), down)] = rates.as_slice() else {
    return None;
  };
  if d != e || *q != -r || *q <= 0 {
    return None;
  }
  let (a, b) = (eval(&neg(up.clone())), eval(&neg(down.clone())));
  conditions.require(&a)?;
  conditions.require(&b)?;
  power.push(int(1));
  let order = eval(&times2(make_rational(*d, *q), plus(power)));
  constant.extend([
    make_rational(2 * d, *q),
    pow2(div2(b.clone(), a.clone()), div2(order.clone(), int(2))),
    bessel_k(order, times2(int(2), call1("Sqrt", eval(&times2(a, b))))),
  ]);
  Some(product(constant))
}
