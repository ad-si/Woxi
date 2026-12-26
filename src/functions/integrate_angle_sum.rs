//! Antiderivatives of `Sin`, `Cos`, `Sinh` and `Cosh` of a shifted linear
//! argument, which Wolfram writes with the angle-sum identities:
//! `Integrate[Sin[a x + b], x]` is
//! `-((Cos[b]*Cos[a*x])/a) + (Sin[b]*Sin[a*x])/a`.
//!
//! Not every argument is expanded (`Sin[2 x + 1]` and `Sin[x - y]` are not).
//! Only the regular cases are handled here, see [`is_expanded`]; the others
//! keep the argument as it is.

use std::cell::Cell;

use crate::functions::calculus_ast::{integrate_ast, is_constant_wrt};
use crate::functions::integrate_kernels::{as_power, evaluate, linear};
use crate::functions::math_ast::{expr_contains_head, term_is_negative};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::helpers::*;
use crate::syntax::{BinaryOperator, Expr, contains_inexact, expr_to_string};

thread_local! {
  /// Set while an integral over several variables is computed: Wolfram
  /// expands none of its steps.
  static KEEP_ARGUMENTS: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with shifted arguments kept as they are.
pub(crate) fn keeping_arguments<T>(f: impl FnOnce() -> T) -> T {
  struct Restore(bool);
  impl Drop for Restore {
    fn drop(&mut self) {
      KEEP_ARGUMENTS.with(|k| k.set(self.0));
    }
  }
  let _restore = Restore(KEEP_ARGUMENTS.with(|k| k.replace(true)));
  f()
}

/// `coefficient head[slope var + offset]`.
struct Wave {
  coefficient: Expr,
  head: String,
  argument: Expr,
  slope: Expr,
  offset: Expr,
}

fn is_rational(e: &Expr) -> bool {
  matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
    || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
}

fn is_pi(e: &Expr) -> bool {
  matches!(e, Expr::Constant(c) | Expr::Identifier(c) if c == "Pi")
}

/// The factors of the numerator of `e`.
fn numerator_factors(e: &Expr) -> Vec<Expr> {
  collect_multiplicative_factors(e)
    .into_iter()
    .flat_map(|f| match &f {
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        ..
      } => numerator_factors(left),
      _ => vec![f],
    })
    .collect()
}

/// Whether a slope is a multiple of a symbol, a constant such as `Pi` or an
/// unknown call, possibly to a positive integer power (`2 a`, `a^2`, `a b/c`;
/// not `Sqrt[a]`, `1/a` or `a + b`).
fn is_symbolic_slope(slope: &Expr) -> bool {
  let is_atom = |e: &Expr| match e {
    Expr::Identifier(_) | Expr::Constant(_) => true,
    Expr::FunctionCall { name, .. } => !matches!(
      name.as_str(),
      "Plus" | "Times" | "Power" | "Sqrt" | "Rational"
    ),
    _ => false,
  };
  let factors = numerator_factors(slope);
  let mut found = false;
  for factor in &factors {
    if is_rational(factor) {
      continue;
    }
    let whole = is_atom(factor)
      || as_power(factor).is_some_and(|(base, exponent)| {
        is_atom(base) && matches!(exponent, Expr::Integer(n) if n > 0)
      });
    if !whole {
      return false;
    }
    found = true;
  }
  found
}

/// Whether Wolfram expands `Sin[slope x + offset]` in the antiderivative.
fn is_expanded(slope: &Expr, offset: &Expr) -> bool {
  let terms = collect_additive_terms(offset);
  // A rational multiple of Pi turns into powers of -1.
  let numeric_pi = terms.iter().any(|t| {
    let factors = numerator_factors(t);
    factors.iter().any(is_pi)
      && factors.iter().all(|f| is_pi(f) || is_rational(f))
  });
  if numeric_pi || matches!(offset, Expr::Integer(0)) {
    return false;
  }
  if is_symbolic_slope(slope) {
    return true;
  }
  let Expr::Integer(slope) = slope else {
    return false;
  };
  let positive = !terms.iter().any(term_is_negative);
  match slope {
    // `1 - 2 x`, which is also how `-1 + 2 x` is written.
    ..0 => positive && matches!(offset, Expr::Integer(_)),
    0 => false,
    1 => positive,
    // `2 x + y`, but neither `2 x + 1` nor `2 x + 3 y`.
    _ => {
      positive
        && !terms.iter().all(is_rational)
        && terms.iter().all(|t| {
          matches!(t, Expr::Integer(_))
            || !numerator_factors(t).iter().any(is_rational)
              && !has_numeric_denominator(t)
        })
    }
  }
}

fn has_numeric_denominator(term: &Expr) -> bool {
  collect_multiplicative_factors(term).iter().any(|f| {
    matches!(f, Expr::BinaryOp { op: BinaryOperator::Divide, right, .. }
      if collect_multiplicative_factors(right).iter().any(is_rational))
  })
}

fn wave(term: &Expr, var: &str) -> Option<Wave> {
  let (quotient, divisor) = match term {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } if is_constant_wrt(right, var) => (&**left, Some((**right).clone())),
    _ => (term, None),
  };
  let (mut constant, dependent): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(quotient)
      .into_iter()
      .partition(|f| is_constant_wrt(f, var));
  let [Expr::FunctionCall { name, args }] = &dependent[..] else {
    return None;
  };
  if args.len() != 1
    || !matches!(name.as_str(), "Sin" | "Cos" | "Sinh" | "Cosh")
  {
    return None;
  }
  if let Some(divisor) = divisor {
    constant.push(pow2(divisor, Expr::Integer(-1)));
  }
  let argument = args[0].clone();
  let (slope, offset) = linear(&argument, var)?;
  if contains_inexact(&argument) || mentions_i(&argument) {
    return None;
  }
  is_expanded(&slope, &offset).then(|| Wave {
    coefficient: evaluate(&times(constant)),
    head: name.clone(),
    argument,
    slope,
    offset,
  })
}

fn mentions_i(e: &Expr) -> bool {
  crate::functions::assumed_sign::mentions_imaginary_unit(e)
}

impl Wave {
  fn is_hyperbolic(&self) -> bool {
    self.head.ends_with('h')
  }

  /// The integral of the function itself: its two terms and what divides
  /// them both.
  fn primitive(&self, var: &str) -> Option<([Expr; 2], Expr)> {
    let scaled = times2(self.slope.clone(), id_expr(var));
    let (even, odd) = if self.is_hyperbolic() {
      ("Cosh", "Sinh")
    } else {
      ("Cos", "Sin")
    };
    // `Cosh[1]` is written with exponentials.
    if self.is_hyperbolic()
      && collect_additive_terms(&self.offset)
        .iter()
        .any(|t| is_rational(t) || expr_contains_head(t, "Log"))
    {
      if !is_rational(&self.offset)
        || term_is_negative(&self.offset)
        || term_is_negative(&self.slope)
        || matches!(self.coefficient, Expr::Integer(-1))
      {
        return None;
      }
      let e = || const_expr("E");
      let square = pow2(e(), times2(Expr::Integer(2), self.offset.clone()));
      let (cosh_sign, sinh_sign) = if self.head == "Sinh" {
        (1, -1)
      } else {
        (-1, 1)
      };
      let term = |sign: i128, head: &str| {
        times2(
          plus2(Expr::Integer(sign), square.clone()),
          call1(head, scaled.clone()),
        )
      };
      return Some((
        [term(cosh_sign, "Cosh"), term(sinh_sign, "Sinh")],
        times(vec![
          Expr::Integer(2),
          self.slope.clone(),
          pow2(e(), self.offset.clone()),
        ]),
      ));
    }
    let product = |sign: i128, of_offset: &str, of_var: &str| {
      div2(
        times(vec![
          Expr::Integer(sign),
          call1(of_offset, self.offset.clone()),
          call1(of_var, scaled.clone()),
        ]),
        self.slope.clone(),
      )
    };
    let terms = match self.head.as_str() {
      "Sin" => [product(-1, even, even), product(1, odd, odd)],
      "Sinh" => [product(1, even, even), product(1, odd, odd)],
      _ => [product(1, even, odd), product(1, odd, even)],
    };
    Some((terms, Expr::Integer(1)))
  }

  /// The integral as terms of a sum.
  fn terms(&self, var: &str) -> Option<Vec<Expr>> {
    let (terms, divisor) = self.primitive(var)?;
    let has_sum = collect_multiplicative_factors(&self.coefficient)
      .iter()
      .any(|f| collect_additive_terms(f).len() > 1);
    Some(
      terms
        .into_iter()
        .map(|t| {
          let product = evaluate(&times2(
            self.coefficient.clone(),
            div2(t, divisor.clone()),
          ));
          if has_sum {
            evaluate(&call1("Expand", product))
          } else {
            product
          }
        })
        .collect(),
    )
  }

  /// The integral on its own: a coefficient other than -1 stays outside.
  fn integral(&self, var: &str) -> Option<Expr> {
    let distributed = matches!(self.coefficient, Expr::Integer(1 | -1))
      || collect_multiplicative_factors(&self.coefficient)
        .iter()
        .any(|f| collect_additive_terms(f).len() > 1);
    let (terms, divisor) = self.primitive(var)?;
    Some(if distributed && matches!(divisor, Expr::Integer(1)) {
      evaluate(&plus(self.terms(var)?))
    } else {
      evaluate(&div2(
        times2(self.coefficient.clone(), evaluate(&plus(terms.to_vec()))),
        divisor,
      ))
    })
  }
}

/// The antiderivative of `integrand` when it is, or is a sum containing, a
/// multiple of a circular or hyperbolic function whose shifted argument
/// Wolfram expands.
pub(crate) fn integrate_angle_sums(
  integrand: &Expr,
  var: &str,
) -> Option<Expr> {
  if KEEP_ARGUMENTS.with(Cell::get) {
    return None;
  }
  let terms = collect_additive_terms(integrand);
  if let [term] = &terms[..] {
    return wave(term, var)?.integral(var);
  }
  let mut waves = Vec::new();
  let mut rest = Vec::new();
  for term in &terms {
    match wave(term, var) {
      Some(w) => waves.push(w),
      None => rest.push(term.clone()),
    }
  }
  if waves.is_empty() {
    return None;
  }
  let mut parts = Vec::new();
  for w in &waves {
    parts.extend(w.terms(var)?);
  }
  if !rest.is_empty() {
    let rest = evaluate(&plus(rest));
    // `Sin[u] + Sin[u]^2` is integrated in `u`.
    let written = expr_to_string(&rest);
    if waves
      .iter()
      .any(|w| written.contains(&expr_to_string(&w.argument)))
    {
      return None;
    }
    let integral = integrate_ast(&[rest, id_expr(var)]).ok()?;
    if expr_contains_head(&integral, "Integrate") {
      return None;
    }
    parts.push(integral);
  }
  Some(evaluate(&plus(parts)))
}
