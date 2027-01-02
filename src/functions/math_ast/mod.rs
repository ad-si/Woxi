//! AST-native math functions.
//!
//! These functions work directly with `Expr` AST nodes.

use crate::InterpreterError;
use crate::helpers::{
  binop, bool_expr, call, call0, call1, const_expr, div, div2, id_expr, minus2,
  neg, neg1, null_expr, plus, plus2, pow, pow2, rule_expr, str_expr, times,
  times2, unevaluated,
};
use crate::syntax::{
  BinaryOperator, ComparisonOp, Expr, UnaryOperator, expr_to_output,
  expr_to_string,
};
use num_bigint::{BigInt, Sign};

mod airy;
mod arithmetic;

pub(crate) mod bessel;
pub(crate) mod bessel_bigfloat;
pub(crate) mod bigfloat_fast;
pub(crate) mod canonical_polynomial;
mod carlson;
pub(crate) mod categorical;
mod clipped_distributions;
pub mod complex;
pub(crate) mod complex_bigfloat;
pub(crate) mod complex_sign;
pub(crate) mod complex_special;
mod coordinate_arrays;
pub use clipped_distributions::clipped_distribution;
pub(crate) mod derived_distributions;
pub(crate) mod digits;
mod discrete_asymptotic;
mod distribution_fit_test;
pub(crate) mod distribution_forms;
mod distribution_functions;
pub(crate) mod distribution_parameters;
pub(crate) mod distributions;
mod elementary;
mod elliptic;
mod elliptic_bigfloat;
mod exact_expectation;
pub(crate) mod extended_distributions;
mod find_distribution_parameters;
mod fourier_bigfloat;
mod fourier_errors;
pub(crate) mod gamma;
mod hypergeometric;
pub(crate) mod hypergeometric_bigfloat;
pub(crate) mod integrals;
mod jacobi;
pub(crate) mod lambert_bigfloat;
mod mathieu;
mod misc_special;
mod number_theory;
pub(crate) mod numeric_distributions;
pub mod numeric_utils;
pub(crate) mod numerical;
pub(crate) mod orthogonal_bigfloat;
mod orthogonal_polynomials;
mod polylog;
pub(crate) mod process_slices;
mod quasi_random;
mod random;
mod statistics;
pub mod symbolic_quantiles;
mod triangles;
pub(crate) mod trig_powers;
mod trigonometric;
mod weierstrass;
mod weierstrass_lattice;
pub(crate) mod zero_test;
mod zeta_functions;

pub use airy::*;
pub use arithmetic::*;
pub use bessel::*;
pub use bessel_bigfloat::*;
pub use carlson::*;
pub use complex::*;
pub use coordinate_arrays::*;
pub use digits::*;
pub use discrete_asymptotic::*;
pub use distribution_fit_test::*;
pub use distributions::*;
pub use elementary::*;
pub use elliptic::*;
pub(crate) use elliptic_bigfloat::*;
pub use find_distribution_parameters::*;
pub use gamma::*;
pub use hypergeometric::*;
pub use integrals::*;
pub use jacobi::*;
pub use mathieu::*;
pub use misc_special::*;
pub use number_theory::*;
pub use numeric_utils::*;
pub use numerical::*;
pub use orthogonal_polynomials::*;
pub use polylog::*;
pub use quasi_random::{QuasiKind, QuasiRng};
pub use random::*;
pub use statistics::*;
pub use triangles::*;
pub use trigonometric::*;
pub use weierstrass::*;
pub use zeta_functions::*;
