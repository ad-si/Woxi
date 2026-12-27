//! The canonical sign of a function's argument whose leading numeric
//! coefficient is complex: `Sin[4 - 3 I]` is `(-I) Sinh[3 + 4 I]`.

use super::*;
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};

/// What `F[I z]` and `F[-z]` are for a function `F`.
enum Symmetry {
  /// `F[I z] = factor G[z]`, with the parity that follows; `sums` tells
  /// whether the leading term of a sum decides as well.
  Dual {
    dual: &'static str,
    factor: Turn,
    sums: bool,
  },
  /// `F[-z] = -F[z]`, or `F[z]` for an even function, applied to a
  /// coefficient with a negative imaginary part.
  Parity { odd: bool },
}

#[derive(Clone, Copy)]
enum Turn {
  One,
  I,
  MinusI,
}

fn symmetry(name: &str) -> Option<Symmetry> {
  let dual = |dual, factor| Symmetry::Dual {
    dual,
    factor,
    sums: true,
  };
  Some(match name {
    "Sin" => dual("Sinh", Turn::I),
    "Cos" => dual("Cosh", Turn::One),
    "Tan" => dual("Tanh", Turn::I),
    "Cot" => dual("Coth", Turn::MinusI),
    "Sec" => dual("Sech", Turn::One),
    "Csc" => dual("Csch", Turn::MinusI),
    "Sinh" => dual("Sin", Turn::I),
    "Cosh" => dual("Cos", Turn::One),
    "Tanh" => dual("Tan", Turn::I),
    "Coth" => dual("Cot", Turn::MinusI),
    "Sech" => dual("Sec", Turn::One),
    "Csch" => dual("Csc", Turn::MinusI),
    "ArcSin" => dual("ArcSinh", Turn::I),
    "ArcTan" => dual("ArcTanh", Turn::I),
    "ArcCot" => dual("ArcCoth", Turn::MinusI),
    "ArcCsc" => dual("ArcCsch", Turn::MinusI),
    "ArcSinh" => dual("ArcSin", Turn::I),
    "ArcTanh" => dual("ArcTan", Turn::I),
    "ArcCoth" => dual("ArcCot", Turn::MinusI),
    "ArcCsch" => dual("ArcCsc", Turn::MinusI),
    "Erf" => Symmetry::Dual {
      dual: "Erfi",
      factor: Turn::I,
      sums: false,
    },
    "Erfi" => Symmetry::Dual {
      dual: "Erf",
      factor: Turn::I,
      sums: false,
    },
    "FresnelS" | "FresnelC" | "SinIntegral" | "SinhIntegral" => {
      Symmetry::Parity { odd: true }
    }
    "Sinc" => Symmetry::Parity { odd: false },
    _ => return None,
  })
}

/// The real and imaginary part of the numeric factor of `term`.
fn numeric_coefficient(term: &Expr) -> (f64, f64) {
  let mut product = (1.0, 0.0);
  for factor in collect_multiplicative_factors(term) {
    if let Some((re, im)) = try_extract_complex_f64(&factor) {
      product = (
        product.0 * re - product.1 * im,
        product.0 * im + product.1 * re,
      );
    }
  }
  product
}

/// `result`, the value of `name` at some argument: where it is still that
/// function (or its negative), the argument gets its canonical sign.
pub(crate) fn canonical_complex_argument(
  name: &str,
  result: Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let Some(symmetry) = symmetry(name) else {
    return result;
  };
  let value = result?;
  let argument_of = |e: &Expr| match e {
    Expr::FunctionCall { name: head, args }
      if head == name && args.len() == 1 =>
    {
      Some(args[0].clone())
    }
    _ => None,
  };
  let (arg, negated) = match argument_of(&value) {
    Some(arg) => (arg, false),
    None => match try_extract_negated(&value).as_ref().and_then(argument_of) {
      Some(arg) => (arg, true),
      None => return Ok(value),
    },
  };
  let whole = try_extract_complex_f64(&arg).is_some();
  if whole && contains_inexact_real(&arg) {
    return Ok(value);
  }
  let terms = collect_additive_terms(&arg);
  // (An exact number `4 - 3 I` is one term.)
  let (re, im) = if whole {
    numeric_coefficient(&arg)
  } else {
    match terms.first() {
      Some(first) => numeric_coefficient(first),
      None => return Ok(value),
    }
  };
  if im == 0.0 {
    return Ok(value);
  }
  let single = whole || terms.len() == 1;
  let turned = |by: Expr| {
    crate::evaluator::evaluate_expr_to_expr(&if single {
      times2(by, arg.clone())
    } else {
      plus(
        terms
          .iter()
          .map(|t| times2(by.clone(), t.clone()))
          .collect(),
      )
    })
  };
  let minus_i = || times2(Expr::Integer(-1), id_expr("I"));
  let (head, argument, factor) = match symmetry {
    Symmetry::Dual { sums: false, .. } | Symmetry::Parity { .. } if !single => {
      return Ok(value);
    }
    Symmetry::Parity { odd } => {
      if im > 0.0 {
        return Ok(value);
      }
      let sign = Expr::Integer(if odd { -1 } else { 1 });
      (name, turned(Expr::Integer(-1))?, sign)
    }
    Symmetry::Dual { factor, .. } if re < 0.0 && im < 0.0 => {
      let sign =
        Expr::Integer(if matches!(factor, Turn::One) { 1 } else { -1 });
      (name, turned(Expr::Integer(-1))?, sign)
    }
    Symmetry::Dual { dual, factor, .. } if re == 0.0 || re * im < 0.0 => (
      dual,
      turned(minus_i())?,
      match factor {
        Turn::One => Expr::Integer(1),
        Turn::I => id_expr("I"),
        Turn::MinusI => minus_i(),
      },
    ),
    Symmetry::Dual { .. } => return Ok(value),
  };
  let turned_value =
    crate::evaluator::evaluate_function_call_ast(head, &[argument])?;
  // Terms that merge in the turned argument, `I (-2 (1 - t) - 2 t) -
  // 2 (1 - t)`, may turn it straight back; then the argument stays as it is.
  if head != name
    && collect_multiplicative_factors(&turned_value)
      .iter()
      .any(|f| argument_of(f).is_some())
  {
    return Ok(value);
  }
  let sign = Expr::Integer(if negated { -1 } else { 1 });
  crate::evaluator::evaluate_expr_to_expr(&times(vec![
    sign,
    factor,
    turned_value,
  ]))
}
