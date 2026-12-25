//! `PadeApproximant`.

use crate::InterpreterError;
use crate::functions::calculus_ast::{
  is_constant_wrt, replace_subexpr_simple, series_ast,
};
use crate::functions::math_ast::expr_to_i128;
use crate::functions::series_structural::{is_no_expansion, is_zero, tidy};
use crate::helpers::*;
use crate::syntax::Expr;

/// `PadeApproximant[f, {x, x0, {m, n}}]`: the rational function `P/Q` in
/// lowest terms, with `Q(x0) = 1`, from the solution of
/// `Q f - P = O[x - x0]^(m + n + 1)` with `deg P <= m` and `deg Q <= n`.
/// `{x, x0, n}` stands for `{n, n}`.
///
/// There always is a solution, and all have the same quotient. It can have
/// lower degrees: `{3, 3}` gives the `{2, 2}` approximant of `Cos[x]`.
///
/// The series coefficients may be symbolic; a logarithm of `x - x0` belongs
/// to them, as in `Series`. The call stays unevaluated when `f` has no power
/// series.
pub fn pade_approximant_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(approximant(args)?.unwrap_or_else(|| unevaluated("PadeApproximant", args)))
}

fn approximant(args: &[Expr]) -> Result<Option<Expr>, InterpreterError> {
  let [f, Expr::List(spec)] = args else {
    return Ok(None);
  };
  let [Expr::Identifier(var), x0, degrees] = spec.as_slice() else {
    return Ok(None);
  };
  let degree = |e: &Expr| expr_to_i128(e).and_then(|n| usize::try_from(n).ok());
  let degrees = match degrees {
    Expr::List(pair) if pair.len() == 2 => {
      degree(&pair[0]).zip(degree(&pair[1]))
    }
    diagonal => degree(diagonal).map(|n| (n, n)),
  };
  let Some((m, n)) = degrees else {
    return Ok(None);
  };
  let order = Expr::Integer((m + n) as i128);
  let series = series_ast(&[
    f.clone(),
    Expr::List(vec![id_expr(var), x0.clone(), order].into()),
  ])?;
  let Some(c) = taylor_coefficients(&series, var, m + n) else {
    return Ok(None);
  };
  let shift = LogarithmShift::of(&c, var);
  let c = shift.as_ref().and_then(|s| s.apply(&c)).unwrap_or(c);
  let Some((p, q)) = numerator_and_denominator(&c, m, n) else {
    return Ok(None);
  };
  let base = if is_zero(x0) {
    id_expr(var)
  } else {
    minus2(id_expr(var), x0.clone())
  };
  let polynomial = |coefficients: &[Expr]| {
    plus(
      coefficients
        .iter()
        .enumerate()
        .filter(|(_, c)| !is_zero(c))
        .map(|(k, c)| {
          times2(c.clone(), pow(base.clone(), Expr::Integer(k as i128)))
        })
        .collect(),
    )
  };
  let mut quotient = div2(polynomial(&p), polynomial(&q));
  if let Some(shift) = shift {
    quotient = shift.undo(&quotient);
  }
  crate::evaluator::evaluate_expr_to_expr(&quotient).map(Some)
}

/// The coefficients of `h^0, …, h^order` in a computed series.
fn taylor_coefficients(
  series: &Expr,
  var: &str,
  order: usize,
) -> Option<Vec<Expr>> {
  if is_no_expansion(series) {
    return None;
  }
  let mut c = vec![Expr::Integer(0); order + 1];
  match series {
    Expr::FunctionCall { name, args } if name == "SeriesData" => {
      let [
        _,
        _,
        Expr::List(found),
        Expr::Integer(min),
        Expr::Integer(end),
        Expr::Integer(1),
      ] = args.as_slice()
      else {
        return None;
      };
      // (Poles are out of scope, and every coefficient has to be known.)
      if *min < 0 || *end <= order as i128 {
        return None;
      }
      for (slot, value) in c.iter_mut().skip(*min as usize).zip(found) {
        *slot = tidy(value)?;
      }
    }
    // `f` is free of the variable.
    constant if is_constant_wrt(constant, var) => c[0] = constant.clone(),
    _ => return None,
  }
  Some(c)
}

/// The logarithm of a logarithmic series with the constants beside it.
///
/// The coefficients of `BesselY[0, x]` hold `EulerGamma - Log[2] + Log[x]`.
/// Written in that sum they have one symbol instead of three, which keeps
/// the elimination short.
struct LogarithmShift {
  logarithm: Expr,
  /// The constants added to `logarithm`.
  constants: Expr,
}

impl LogarithmShift {
  const SUM: &'static str = "System`Private`logarithm";

  fn of(c: &[Expr], var: &str) -> Option<Self> {
    let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
    let (first, logarithm) = c
      .iter()
      .find_map(|e| Some((e, dependent_logarithm(e, var)?)))?;
    let numerator = eval(call1("Numerator", first.clone()))?;
    let coefficient = |k: i128| {
      eval(call(
        "Coefficient",
        vec![numerator.clone(), logarithm.clone(), Expr::Integer(k)],
      ))
    };
    let (constant, slope) = (coefficient(0)?, coefficient(1)?);
    if is_zero(&constant) || !matches!(&slope, Expr::Integer(n) if *n != 0) {
      return None;
    }
    let rest = minus2(numerator, times2(slope.clone(), logarithm.clone()));
    // (The numerator has to be linear in the logarithm.)
    if !is_zero(&tidy(&minus2(rest, constant.clone()))?) {
      return None;
    }
    let constants = eval(call1("Expand", div2(constant, slope)))?;
    Some(LogarithmShift {
      logarithm,
      constants,
    })
  }

  fn apply(&self, c: &[Expr]) -> Option<Vec<Expr>> {
    let shifted = minus2(id_expr(Self::SUM), self.constants.clone());
    c.iter()
      .map(|e| tidy(&replace_subexpr_simple(e, &self.logarithm, &shifted)))
      .collect()
  }

  fn undo(&self, e: &Expr) -> Expr {
    let sum = plus2(self.constants.clone(), self.logarithm.clone());
    crate::syntax::substitute_variable(e, Self::SUM, &sum)
  }
}

/// The first `Log[…]` in `e` that depends on the variable.
fn dependent_logarithm(e: &Expr, var: &str) -> Option<Expr> {
  match e {
    Expr::FunctionCall { name, .. }
      if name == "Log" && !is_constant_wrt(e, var) =>
    {
      Some(e.clone())
    }
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .find_map(|c| dependent_logarithm(c, var)),
  }
}

/// The coefficients of `P` and `Q`.
fn numerator_and_denominator(
  c: &[Expr],
  m: usize,
  n: usize,
) -> Option<(Vec<Expr>, Vec<Expr>)> {
  // `Σ_(j=0)^n c_(k-j) q_j = 0` for `k = m + 1, …, m + n`.
  let rows = (m + 1..=m + n)
    .map(|k| {
      (0..=n)
        .map(|j| k.checked_sub(j).map_or(Expr::Integer(0), |i| c[i].clone()))
        .collect()
    })
    .collect();
  let q = shortest_kernel_vector(rows, n + 1)?;
  // `x^s` is a factor of `P` as well.
  let s = q.iter().position(|e| !is_zero(e))?;
  let lead = q[s].clone();
  let q = q[s..]
    .iter()
    .map(|e| tidy(&div2(e.clone(), lead.clone())))
    .collect::<Option<Vec<_>>>()?;
  let p = (0..=m.checked_sub(s)?)
    .map(|k| {
      let terms: Vec<Expr> = (0..q.len().min(k + 1))
        .filter(|&j| !is_zero(&q[j]) && !is_zero(&c[k - j]))
        .map(|j| times2(q[j].clone(), c[k - j].clone()))
        .collect();
      if terms.is_empty() {
        Some(Expr::Integer(0))
      } else {
        tidy(&plus(terms))
      }
    })
    .collect::<Option<Vec<_>>>()?;
  Some((p, q))
}

/// The vector with the fewest entries that a matrix with fewer rows than
/// columns maps to zero.
///
/// Columns are eliminated from the left up to the first without a pivot. As
/// a denominator the vector has the lowest degree of all solutions, so it is
/// the reduced one times a power of the variable.
fn shortest_kernel_vector(
  mut rows: Vec<Vec<Expr>>,
  columns: usize,
) -> Option<Vec<Expr>> {
  for column in 0..columns {
    // Every column before this one has its pivot on the diagonal.
    let Some(found) =
      (column..rows.len()).find(|&r| !is_zero(&rows[r][column]))
    else {
      let mut vector = rows[..column]
        .iter()
        .map(|row| tidy(&neg(row[column].clone())))
        .collect::<Option<Vec<_>>>()?;
      vector.push(Expr::Integer(1));
      return Some(vector);
    };
    rows.swap(column, found);
    let pivot = rows[column][column].clone();
    for entry in &mut rows[column][column..] {
      if !is_zero(entry) {
        *entry = tidy(&div2(entry.clone(), pivot.clone()))?;
      }
    }
    let pivot_row = rows[column].clone();
    for (r, row) in rows.iter_mut().enumerate() {
      if r == column || is_zero(&row[column]) {
        continue;
      }
      let factor = row[column].clone();
      for (entry, above) in row.iter_mut().zip(&pivot_row).skip(column + 1) {
        if !is_zero(above) {
          let product = times2(factor.clone(), above.clone());
          *entry = tidy(&minus2(entry.clone(), product))?;
        }
      }
      row[column] = Expr::Integer(0);
    }
  }
  None
}
