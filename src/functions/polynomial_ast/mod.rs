//! AST-native polynomial functions.
//!
//! Expand, Factor, Simplify, Coefficient, Exponent, PolynomialQ.

use super::*;
use crate::functions::math_ast::{
  gcd_i128, is_sqrt, lcm_i128, make_sqrt, rat_reduce, rat_reduce_bigint,
};

mod analytic_zeros;
mod apart;
mod cancel;
pub mod coefficient;
mod collect;
pub(crate) mod complex_numeric;
mod condition_sets;
pub(crate) mod cyclotomic;
mod decompose;
mod discriminant;
mod eliminate;
mod exact_optimize;
mod expand;
pub(crate) mod exponent;
mod factor;
mod function_expand;
pub mod gaussian_content;
pub(crate) mod gaussian_factor;
mod gf_factor;
mod helpers;
mod homotopy;
pub mod horner;
mod integer_program;
mod interpolating_polynomial;
pub mod inverse_ranges;
mod linear_programming;
pub(crate) mod machine_fractions;
mod mfactor;
mod minimal_polynomial;
mod nonlinear_program;
mod nsolve_periodic;
mod nsolve_trig;
mod numeric_kernels;
mod optimization_domain;
mod partial_collect;
mod poly_expand;
mod polynomial_cells;
mod polynomial_division;
mod polynomial_extended_gcd;
mod polynomial_gcd;
pub mod polynomial_mod;
mod polynomial_q;
pub(crate) mod radical_sign;
mod real_cells;
mod real_powers;
mod reciprocal_functions;
pub(crate) mod reduce;
mod reduce_analytic;
mod reduce_backend;
mod reduce_integer_box;
mod resultant;
mod root_sum;
mod rounding_conditions;
pub(crate) mod simplify;
pub(crate) mod solve_integer_parameters;
mod written_products;
pub(crate) use simplify::collect_variables;
pub mod solve;
mod solve_logarithmic;
pub(crate) mod solve_periodic;
pub(crate) use solve_periodic::is_transcendental_system;
pub(crate) mod sparse_roots;
pub(crate) use sparse_roots::sparse_real_root_value;
mod symmetric_reduction;
mod to_radicals;
pub mod together;
mod zassenhaus;

pub use apart::*;
pub use cancel::*;
pub use coefficient::*;
pub use collect::*;
pub use cyclotomic::*;
pub use decompose::*;
pub use discriminant::*;
pub use eliminate::*;
pub use expand::*;
pub use exponent::*;
pub use factor::*;
pub use function_expand::*;
pub use gf_factor::*;
pub use helpers::*;
pub use horner::*;
pub use interpolating_polynomial::*;
pub use linear_programming::*;
pub use minimal_polynomial::*;
pub(crate) use optimization_domain::variables_in_domain;
pub use polynomial_cells::iterated_ranges;
pub use polynomial_division::*;
pub use polynomial_extended_gcd::*;
pub use polynomial_gcd::*;
pub use polynomial_mod::*;
pub use polynomial_q::*;
pub use real_cells::*;
pub use reduce::*;
pub use reduce_backend::cylindrical_decomposition_ast;
pub(crate) use reduce_backend::try_linear_integer_resolve;
pub(crate) use reduce_backend::try_linear_rational_resolve;
pub use resultant::*;
pub use root_sum::*;
pub use simplify::*;
pub use solve::*;
pub use symmetric_reduction::*;
pub use to_radicals::*;
pub use together::*;

/// Whether `expr` mentions the symbol `name`.
pub(crate) fn expr_mentions_symbol(
  expr: &crate::syntax::Expr,
  name: &str,
) -> bool {
  coefficient::expr_contains_identifier(expr, name)
}

/// `f` applied to the expressions inside a rule, a conditional value or a
/// combination of statements, as `Factor`, `Together` and `Expand` do.
/// `None` for anything else.
pub(crate) fn through_statements(
  e: &Expr,
  f: &dyn Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Option<Result<Expr, InterpreterError>> {
  use crate::syntax::{BinaryOperator, UnaryOperator};
  match e {
    Expr::Comparison {
      operands,
      operators,
    } => Some(operands.iter().map(f).collect::<Result<Vec<_>, _>>().map(
      |operands| Expr::Comparison {
        operands,
        operators: operators.clone(),
      },
    )),
    Expr::Rule {
      pattern,
      replacement,
    } => Some(f(replacement).map(|r| Expr::Rule {
      pattern: pattern.clone(),
      replacement: Box::new(r),
    })),
    Expr::BinaryOp { op, left, right }
      if matches!(op, BinaryOperator::And | BinaryOperator::Or) =>
    {
      Some(f(left).and_then(|l| {
        Ok(Expr::BinaryOp {
          op: *op,
          left: Box::new(l),
          right: Box::new(f(right)?),
        })
      }))
    }
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => Some(f(operand).map(|o| Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand: Box::new(o),
    })),
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "And" | "Or" | "Not" | "Xor" | "Implies" | "ConditionalExpression"
      ) || name == "Piecewise"
        && matches!(args.first(), Some(Expr::List(pairs))
          if pairs.iter().all(|p| matches!(p, Expr::List(vc) if vc.len() == 2))) =>
    {
      let through = |e: &Expr| match e {
        Expr::List(items) => items
          .iter()
          .map(|i| match i {
            Expr::List(pair) => pair
              .iter()
              .map(f)
              .collect::<Result<Vec<_>, _>>()
              .map(|p| Expr::List(p.into())),
            one => f(one),
          })
          .collect::<Result<Vec<_>, _>>()
          .map(|i| Expr::List(i.into())),
        one => f(one),
      };
      Some(
        args
          .iter()
          .map(through)
          .collect::<Result<Vec<_>, _>>()
          .map(|args| crate::helpers::call(name, args)),
      )
    }
    _ => None,
  }
}
