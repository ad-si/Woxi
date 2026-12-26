//! What the closed forms of `DSolve` share: evaluation helpers, and the inert
//! integrals that stand for primitives without a closed form.

use crate::functions::calculus_ast::integrate_ast;
use crate::helpers::*;
use crate::syntax::{Expr, expr_children, map_children, substitute_variable};

/// `e` evaluated, or as it is if that fails.
pub fn eval(e: &Expr) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone())
}

/// `head[args]` evaluated.
pub fn ev(head: &str, args: Vec<Expr>) -> Expr {
  if let ("Factor", [e]) = (head, &args[..]) {
    return crate::functions::polynomial_ast::factored(e)
      .unwrap_or_else(|_| e.clone());
  }
  eval(&call(head, args))
}

pub fn simplify(e: Expr) -> Expr {
  ev("Simplify", vec![e])
}

pub fn together(e: Expr) -> Expr {
  ev("Together", vec![e])
}

/// The constant of integration `C[i]`.
pub fn constant(i: i128) -> Expr {
  call1("C", Expr::Integer(i))
}

pub fn exponential(e: Expr) -> Expr {
  pow2(const_expr("E"), e)
}

pub fn is_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0))
}

pub fn mentions_head(e: &Expr, head: &str) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if name == head)
    || expr_children(e).into_iter().any(|c| mentions_head(c, head))
}

/// The bound variable of an inert integral.
pub fn bound_variable(i: i128) -> Expr {
  call1("K", Expr::Integer(i))
}

/// `Inactive[Integrate][f, {K[i], from, to}]`, with `f` a function of `x`.
pub fn inert_integral(
  f: &Expr,
  x: &str,
  i: i128,
  from: &Expr,
  to: Expr,
) -> Expr {
  let k = bound_variable(i);
  Expr::CurriedCall {
    func: Box::new(call1("Inactive", id_expr("Integrate"))),
    args: vec![
      eval(&substitute_variable(f, x, &k)),
      Expr::List(vec![k, from.clone(), to].into()),
    ],
  }
}

/// The integrand and range of an inert integral over one variable.
pub fn as_inert_integral(e: &Expr) -> Option<(&Expr, &Expr, &Expr, &Expr)> {
  let Expr::CurriedCall { func, args } = e else {
    return None;
  };
  let Expr::FunctionCall { name, args: head } = func.as_ref() else {
    return None;
  };
  if name != "Inactive"
    || !matches!(&head[..], [Expr::Identifier(h)] if h == "Integrate")
  {
    return None;
  }
  match &args[..] {
    [f, Expr::List(range)] => match &range[..] {
      [k, from, to] => Some((f, k, from, to)),
      _ => None,
    },
    _ => None,
  }
}

/// Whether `e` holds an inert integral.
pub fn has_inert_integral(e: &Expr) -> bool {
  as_inert_integral(e).is_some()
    || expr_children(e).into_iter().any(has_inert_integral)
}

/// `e` with the inert integrals over empty ranges gone.
pub fn without_empty_integrals(e: &Expr) -> Expr {
  if let Some((_, _, from, to)) = as_inert_integral(e)
    && crate::evaluator::pattern_matching::expr_equal(from, to)
  {
    return Expr::Integer(0);
  }
  map_children(e, &without_empty_integrals)
}

/// An antiderivative of `f`: the closed one, or an inert integral from
/// `from` with the bound variable `K[i]`.
pub fn primitive(f: &Expr, x: &str, i: i128, from: &Expr) -> Expr {
  if !has_inert_integral(f)
    && let Some(closed) = closed_primitive(f, x)
  {
    return closed;
  }
  inert_integral(f, x, i, from, id_expr(x))
}

pub fn closed_primitive(f: &Expr, x: &str) -> Option<Expr> {
  let result = integrate_ast(&[f.clone(), id_expr(x)]).ok()?;
  (!mentions_head(&result, "Integrate")).then_some(result)
}

pub fn neg1_int() -> Expr {
  Expr::Integer(-1)
}

/// The coefficients of a polynomial in `u`, constant term first.
pub fn coefficients(h: &Expr, u: &str) -> Option<Vec<Expr>> {
  if !crate::functions::polynomial_ast::is_polynomial(h, u) {
    return None;
  }
  match ev("CoefficientList", vec![h.clone(), id_expr(u)]) {
    Expr::List(ref c) => Some(c.to_vec()),
    _ => None,
  }
}
