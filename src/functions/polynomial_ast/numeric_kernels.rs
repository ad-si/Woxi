//! Numbers such as `Sin[1]` and `Log[2]` in a polynomial: each is a variable
//! of its own.

use super::*;

/// The values of functions at numbers in `e`.
fn collect(e: &Expr, kernels: &mut Vec<Expr>) {
  match e {
    Expr::FunctionCall { name, .. } => match name.as_str() {
      "Plus" | "Times" | "Power" => {}
      "Rational" | "Complex" => return,
      _ => {
        if crate::functions::predicate_ast::is_numeric_q(e)
          && !crate::syntax::contains_inexact(e)
          && !kernels.iter().any(|k| crate::evaluator::expr_equal(k, e))
        {
          kernels.push(e.clone());
        }
        return;
      }
    },
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => {}
    _ => return,
  }
  for child in crate::syntax::expr_children(e) {
    collect(child, kernels);
  }
}

fn stand_in(i: usize) -> String {
  format!("zz$kernel{i:03}")
}

fn replace(e: &Expr, kernels: &[Expr]) -> Expr {
  if let Some(i) = kernels
    .iter()
    .position(|k| crate::evaluator::expr_equal(k, e))
  {
    return Expr::Identifier(stand_in(i));
  }
  crate::syntax::map_children(e, &|c| replace(c, kernels))
}

/// `f(e)` with symbols in place of the values of functions at numbers, for a
/// number `e` that is a sum.
pub(super) fn with_numeric_kernels_as_symbols(
  e: &Expr,
  f: impl FnOnce(&Expr) -> Result<Expr, InterpreterError>,
) -> Option<Result<Expr, InterpreterError>> {
  if collect_additive_terms(e).len() < 2
    || !crate::functions::predicate_ast::is_numeric_q(e)
  {
    return None;
  }
  let mut kernels = Vec::new();
  collect(e, &mut kernels);
  if kernels.is_empty() {
    return None;
  }
  kernels.sort_by(crate::functions::list_helpers_ast::sorting::canonical_cmp);
  Some(f(&replace(e, &kernels)).and_then(|result| {
    let restored = kernels.iter().enumerate().fold(result, |result, (i, k)| {
      crate::syntax::substitute_variable(&result, &stand_in(i), k)
    });
    crate::evaluator::evaluate_expr_to_expr(&restored)
  }))
}
