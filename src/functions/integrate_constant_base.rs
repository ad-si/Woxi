//! Antiderivatives with exponentials of a base other than `E`: `2^x Sin[x]`,
//! `1/(1 + 2^x)`, `a^(-x^2)`. Such an exponential is `E^(k u)` with a symbol
//! `k` for the logarithm of the base, which is put back at the end.

use crate::functions::calculus_ast::{integrate, is_constant_wrt};
use crate::functions::dsolve_tools::mentions_head;
use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::polynomial_ast::{
  collect_additive_terms, contains_var, is_polynomial,
};
use crate::functions::string_ast::map_expr_tree;
use crate::functions::symbolic_sums::as_power;
use crate::helpers::*;
use crate::syntax::{Expr, substitute_variable};

const RATE: &str = "Integrate$rate";
const EXPONENTIAL: &str = "Integrate$exponential";

fn ev(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

/// The bases of the exponentials of `var` in `e`; `None` when one is `E` or
/// itself depends on `var`.
fn bases(e: &Expr, var: &str, found: &mut Vec<Expr>) -> Option<()> {
  if is_constant_wrt(e, var) {
    return Some(());
  }
  if let Some((base, exponent)) = as_power(e)
    && !is_constant_wrt(&exponent, var)
  {
    if !is_constant_wrt(&base, var)
      || matches!(&base, Expr::Constant(c) | Expr::Identifier(c) if c == "E")
    {
      return None;
    }
    found.push(base);
    return bases(&exponent, var, found);
  }
  for child in crate::syntax::expr_children(e) {
    bases(child, var, found)?;
  }
  Some(())
}

/// `(b, m)` with `n == b^m` for the least `b`.
fn perfect_power(n: i128) -> (i128, u32) {
  for m in (2..=126).rev() {
    let root = (n as f64).powf(1.0 / f64::from(m)).round() as i128;
    if root > 1 && root.checked_pow(m) == Some(n) {
      return (root, m);
    }
  }
  (n, 1)
}

/// An exponent `k` with `base == root^k`.
fn exponent_over(base: &Expr, root: &Expr) -> Option<i128> {
  if crate::evaluator::pattern_matching::expr_equal(base, root) {
    return Some(1);
  }
  match (base, root) {
    (Expr::Integer(b), Expr::Integer(r)) if *b > 1 => {
      let (least, m) = perfect_power(*b);
      (least == *r).then_some(i128::from(m))
    }
    _ => None,
  }
}

/// Whether `e` is a sum of products of powers of `var` and exponentials with
/// a linear exponent, which the ordinary rules integrate.
fn is_elementary(e: &Expr, var: &str) -> bool {
  collect_additive_terms(e).iter().all(|t| {
    crate::functions::polynomial_ast::collect_multiplicative_factors(t)
      .iter()
      .all(|f| {
        is_polynomial(f, var)
          || as_power(f).is_some_and(|(base, exponent)| {
            is_constant_wrt(&base, var)
              && is_polynomial(&exponent, var)
              && crate::functions::polynomial_ast::max_power_int(&exponent, var)
                .is_some_and(|d| d <= 1)
          })
      })
  })
}

pub(crate) fn integrate_constant_base(expr: &Expr, var: &str) -> Option<Expr> {
  if is_elementary(expr, var) {
    return None;
  }
  let mut found = Vec::new();
  bases(expr, var, &mut found)?;
  let root = match found.first()? {
    Expr::Integer(n) if *n > 1 => Expr::Integer(perfect_power(*n).0),
    other => other.clone(),
  };
  if !found.iter().all(|b| exponent_over(b, &root).is_some()) {
    return None;
  }
  let rewritten = map_expr_tree(expr, &|e| {
    let (base, exponent) = as_power(e)?;
    if is_constant_wrt(&exponent, var) {
      return None;
    }
    let k = exponent_over(&base, &root)?;
    let exponent = ev(&times(vec![Expr::Integer(k), id_expr(RATE), exponent]))?;
    Some(pow2(const_expr("E"), ev(&call1("Expand", exponent))?))
  });
  let logarithm = ev(&call1("Log", root.clone()))?;
  if let Some(primitive) =
    in_the_exponential(&rewritten, var, &root, &logarithm)
  {
    return Some(primitive);
  }
  let primitive = integrate(&ev(&rewritten)?, var)?;
  if mentions_head(&primitive, "Integrate") {
    return None;
  }
  ev(&substitute_variable(&primitive, RATE, &logarithm))
}

/// `Integrate[R[b^x], x]` is `Integrate[R[w]/w, w]/Log[b]` at `w == b^x`.
fn in_the_exponential(
  expr: &Expr,
  var: &str,
  root: &Expr,
  logarithm: &Expr,
) -> Option<Expr> {
  try_eval_to_f64(root).filter(|b| *b > 0.0)?;
  let inner = map_expr_tree(expr, &|e| {
    let (_, exponent) = as_power(e)?;
    if !contains_var(&exponent, RATE) {
      return None;
    }
    // E^(j k x + c k) is w^j b^c.
    let mut factors = Vec::new();
    for term in collect_additive_terms(&exponent) {
      let over = ev(&div2(term, id_expr(RATE)))?;
      let rate = ev(&div2(over.clone(), id_expr(var)))?;
      factors.push(if matches!(rate, Expr::Integer(_)) {
        pow2(id_expr(EXPONENTIAL), rate)
      } else if is_constant_wrt(&over, var) {
        pow2(root.clone(), over)
      } else {
        return None;
      });
    }
    Some(times(factors))
  });
  if contains_var(&inner, var) || contains_var(&inner, RATE) {
    return None;
  }
  let integrand = ev(&call1(
    "Cancel",
    call1("Together", div2(inner, id_expr(EXPONENTIAL))),
  ))?;
  let primitive = integrate(&integrand, EXPONENTIAL)?;
  if mentions_head(&primitive, "Integrate") {
    return None;
  }
  // `Log[b^x]` is `x Log[b]`.
  let primitive = map_expr_tree(&primitive, &|e| match e {
    Expr::FunctionCall { name, args }
      if name == "Log"
        && matches!(&args[..], [Expr::Identifier(w)] if w == EXPONENTIAL) =>
    {
      Some(times2(id_expr(var), logarithm.clone()))
    }
    _ => None,
  });
  let back = pow2(root.clone(), id_expr(var));
  let value = ev(&div2(
    substitute_variable(&primitive, EXPONENTIAL, &back),
    logarithm.clone(),
  ))?;
  // `x - Log[1 + 2^x]/Log[2]`, but a quotient while other terms remain.
  if mentions_head(&primitive, "Log")
    && collect_additive_terms(&primitive)
      .iter()
      .all(|t| mentions_head(t, "Log"))
  {
    return ev(&call1("Expand", value));
  }
  Some(value)
}
