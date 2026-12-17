//! Limits of expressions with a power of zero, `0^e` with `e` depending on
//! the limit variable.
//!
//! Next to the limit point `0^e` is `0` where `Re[e] > 0`, `ComplexInfinity`
//! where `Re[e] < 0` and `Indeterminate` where `Re[e]` vanishes. On one side
//! of the point it therefore is a constant, which replaces it: what is left
//! is an ordinary one-sided limit. Two sides that disagree, as those of
//! `0^t` at 0, have no common limit.

use std::collections::BTreeSet;

use crate::functions::assumed_sign::{
  AssumedSigns, mentions_imaginary_unit, parameters,
};
use crate::functions::calculus_ast::{
  bounded_trig_extremum, conditional_limit_ast,
  contains_jump_discontinuous_head, extract_power, is_infinity,
  is_negative_infinity, limit_ast,
};
use crate::functions::integrate_kernels::{conditional, convergence_condition};
use crate::functions::limit_growth::written_condition;
use crate::functions::math_ast::numeric_utils::contains_inexact_real;
use crate::functions::math_ast::{make_rational, try_eval_to_f64};
use crate::functions::polynomial_ast::contains_var;
use crate::helpers::*;
use crate::syntax::{Expr, expr_children, expr_to_string, map_children};

/// A real part below this is taken for rounding noise.
const REAL_PART_EPS: f64 = 1e-12;

/// What `0^e` is next to the limit point, on one side of it.
enum ZeroPower {
  /// `Re[e] > 0`.
  Zero,
  /// `Re[e] < 0`.
  Infinite,
  /// `Re[e]` is zero, or of no fixed sign.
  Undefined,
  /// `e` tends to this expression in the parameters, of unknown sign.
  Open(Expr),
}

/// One way of approaching the limit point.
struct Approach<'a> {
  var: &'a str,
  point: &'a Expr,
  /// `1` from above, `-1` from below; `None` at `±Infinity`.
  side: Option<i128>,
}

fn evaluate(e: &Expr) -> Expr {
  crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(e))
    .unwrap_or_else(|_| e.clone())
}

fn is_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(r) if *r == 0.0)
}

fn is_symbol(e: &Expr, name: &str) -> bool {
  matches!(e, Expr::Identifier(n) | Expr::Constant(n) if n == name)
}

/// The base and exponent of `e` when it is `0^exponent` with an exponent
/// depending on `var`.
fn zero_power(e: &Expr, var: &str) -> Option<(Expr, Expr)> {
  extract_power(e)
    .filter(|(base, exponent)| is_zero(base) && contains_var(exponent, var))
}

/// The exponents of the outermost powers of zero in `e`.
fn zero_power_exponents(e: &Expr, var: &str, out: &mut Vec<Expr>) {
  if let Some((_, exponent)) = zero_power(e, var) {
    if !out
      .iter()
      .any(|o| expr_to_string(o) == expr_to_string(&exponent))
    {
      out.push(exponent);
    }
    return;
  }
  for c in expr_children(e) {
    zero_power_exponents(c, var, out);
  }
}

/// Whether a special value that is no finite number is left in `e`.
fn has_infinite_part(e: &Expr) -> bool {
  ["ComplexInfinity", "Infinity", "Indeterminate"]
    .iter()
    .any(|n| is_symbol(e, n))
    || matches!(e, Expr::FunctionCall { name, .. } if name == "DirectedInfinity")
    || expr_children(e).into_iter().any(has_infinite_part)
}

/// The sign of the real part of an infinite limit, or of a nonzero number.
fn real_part_sign(value: &Expr) -> Option<i8> {
  if is_infinity(value) {
    return Some(1);
  }
  if is_negative_infinity(value) {
    return Some(-1);
  }
  let number = match value {
    Expr::FunctionCall { name, args }
      if name == "DirectedInfinity" && args.len() == 1 =>
    {
      &args[0]
    }
    _ => value,
  };
  let real = try_eval_to_f64(number).or_else(|| {
    try_eval_to_f64(&evaluate(&call1("N", call1("Re", number.clone()))))
  })?;
  if real.abs() <= REAL_PART_EPS {
    return None;
  }
  Some(if real > 0.0 { 1 } else { -1 })
}

impl Approach<'_> {
  /// `f, var -> point, Direction -> …`, the arguments of `Limit`.
  fn limit_arguments(&self, f: &Expr) -> Vec<Expr> {
    let mut args = vec![f.clone(), self.rule()];
    if let Some(side) = self.side {
      let name = if side > 0 { "FromAbove" } else { "FromBelow" };
      args.push(rule_expr(id_expr("Direction"), str_expr(name)));
    }
    args
  }

  fn rule(&self) -> Expr {
    rule_expr(id_expr(self.var), self.point.clone())
  }

  /// The limit of `f`, when it resolves.
  fn limit(&self, f: &Expr) -> Option<Expr> {
    limit_ast(&self.limit_arguments(f))
      .ok()
      .filter(|l| !contains_var(l, self.var))
  }

  /// A value of the variable at distance `1/n` from the point.
  fn nearby(&self, n: i128) -> Expr {
    match self.side {
      Some(side) => plus2(self.point.clone(), make_rational(side, n)),
      None if is_negative_infinity(self.point) => Expr::Integer(-n),
      None => Expr::Integer(n),
    }
  }

  fn zero_power_with(&self, exponent: &Expr) -> Option<ZeroPower> {
    let facts = AssumedSigns::active();
    let of_sign = |s: i8| {
      if s > 0 {
        ZeroPower::Zero
      } else {
        ZeroPower::Infinite
      }
    };
    let all_real = |e: &Expr| {
      let mut names = BTreeSet::new();
      parameters(e, &mut names);
      names
        .iter()
        .all(|n| n == self.var || facts.is_real_symbol(n))
    };
    // Along the real line only the real part counts.
    let mut exponent = exponent.clone();
    if mentions_imaginary_unit(&exponent) {
      if !all_real(&exponent) {
        return None;
      }
      exponent = evaluate(&call1("ComplexExpand", call1("Re", exponent)));
      if is_zero(&exponent) {
        return Some(ZeroPower::Undefined);
      }
      if !contains_var(&exponent, self.var) {
        return facts.sign(&exponent).map(of_sign);
      }
    }
    let limit = self.limit(&exponent)?;
    if is_zero(&limit) {
      // The sign with which the exponent vanishes is that of the infinity
      // its reciprocal goes to.
      let reciprocal = evaluate(&pow2(exponent.clone(), Expr::Integer(-1)));
      if let Some(infinite) = self.limit(&reciprocal)
        && has_infinite_part(&infinite)
        && let Some(sign) = real_part_sign(&infinite)
      {
        return Some(of_sign(sign));
      }
      // `Floor[t]` is zero all the way down to 0.
      return (contains_jump_discontinuous_head(&exponent)
        && [1_000, 10_007, 1_000_003].into_iter().all(|n| {
          is_zero(&evaluate(&crate::syntax::substitute_variable(
            &exponent,
            self.var,
            &self.nearby(n),
          )))
        }))
      .then_some(ZeroPower::Undefined);
    }
    if is_symbol(&limit, "Indeterminate") {
      // An oscillation through zero.
      let extremum = |name: &str| {
        bounded_trig_extremum(&exponent, &self.rule(), name)
          .ok()
          .flatten()
          .and_then(|v| real_part_sign(&v))
      };
      let (low, high) = (extremum("MinLimit")?, extremum("MaxLimit")?);
      return Some(if low == high {
        of_sign(low)
      } else {
        ZeroPower::Undefined
      });
    }
    if is_symbol(&limit, "ComplexInfinity") {
      return None;
    }
    let mut names = BTreeSet::new();
    parameters(&limit, &mut names);
    if names.is_empty() {
      return real_part_sign(&limit).map(of_sign);
    }
    if has_infinite_part(&limit) {
      return None;
    }
    if all_real(&limit)
      && let Some(sign) = facts.sign(&limit)
    {
      return (sign != 0).then(|| of_sign(sign));
    }
    Some(ZeroPower::Open(limit))
  }

  /// The limit of `f` from this side, and the conditions it holds under:
  /// none without `conditions_allowed`.
  fn limit_through_zero_powers(
    &self,
    f: &Expr,
    conditions_allowed: bool,
  ) -> Option<(Expr, Vec<Expr>)> {
    let facts = AssumedSigns::active();
    let mut exponents = Vec::new();
    zero_power_exponents(f, self.var, &mut exponents);
    let mut conditions: Vec<Expr> = Vec::new();
    // What every power of zero becomes. One of unknown sign is kept as the
    // value `0^a` it has at the point, behind a symbol that the limit of
    // the rest treats like any other constant.
    let mut constants: Vec<Expr> = Vec::with_capacity(exponents.len());
    let mut kept: Vec<(String, Expr)> = Vec::new();
    for exponent in &exponents {
      constants.push(match self.zero_power_with(exponent)? {
        ZeroPower::Zero => Expr::Integer(0),
        ZeroPower::Infinite => id_expr("ComplexInfinity"),
        ZeroPower::Undefined => {
          return Some((id_expr("Indeterminate"), Vec::new()));
        }
        ZeroPower::Open(_) if !conditions_allowed => return None,
        ZeroPower::Open(value) => {
          let mut names = BTreeSet::new();
          parameters(&value, &mut names);
          if names.iter().all(|n| facts.is_real_symbol(n)) {
            conditions.push(written_condition(&value, 1));
            Expr::Integer(0)
          } else {
            conditions.push(convergence_condition(&value, 1));
            let name = format!("{}$zero{}", self.var, kept.len());
            kept.push((name.clone(), value));
            id_expr(&name)
          }
        }
      });
    }
    let inexact_point = contains_inexact_real(self.point);
    let rest =
      evaluate(&replace_zero_powers(f, self.var, &|base, exponent| {
        let i = exponents
          .iter()
          .position(|e| expr_to_string(e) == expr_to_string(exponent))?;
        Some(
          if is_zero(&constants[i])
            && (inexact_point || matches!(base, Expr::Real(_)))
          {
            Expr::Real(0.0)
          } else {
            constants[i].clone()
          },
        )
      }));
    let mut value = if has_infinite_part(&rest) {
      self.infinite_value(&rest)?
    } else if !contains_var(&rest, self.var) {
      rest
    } else if conditions_allowed && conditions.is_empty() {
      conditional_limit_ast(&self.limit_arguments(&rest))
        .ok()
        .filter(|l| !contains_var(l, self.var))?
    } else {
      self.limit(&rest)?
    };
    for (name, exponent) in &kept {
      value = crate::syntax::substitute_variable(
        &value,
        name,
        &pow2(Expr::Integer(0), exponent.clone()),
      );
    }
    if !kept.is_empty() {
      value = evaluate(&value);
    }
    Some((value, conditions))
  }

  /// The limit of an expression with an infinite constant in it, which is
  /// infinite or undefined all along the approach: `t ComplexInfinity` is
  /// `ComplexInfinity` for every `t` but 0. The parameters get values too,
  /// as any of them leads to the same.
  fn infinite_value(&self, e: &Expr) -> Option<Expr> {
    let near =
      crate::syntax::substitute_variable(e, self.var, &self.nearby(1_009));
    let mut names = BTreeSet::new();
    parameters(&near, &mut names);
    let mut at = near;
    for (i, n) in names.iter().enumerate() {
      let generic = make_rational(101 + 6 * i as i128, 97);
      at = crate::syntax::substitute_variable(&at, n, &generic);
    }
    let value = evaluate(&at);
    (["ComplexInfinity", "Indeterminate"]
      .iter()
      .any(|n| is_symbol(&value, n))
      || is_infinity(&value)
      || is_negative_infinity(&value))
    .then_some(value)
  }
}

/// `e` with its outermost powers of zero replaced.
fn replace_zero_powers(
  e: &Expr,
  var: &str,
  constant: &dyn Fn(&Expr, &Expr) -> Option<Expr>,
) -> Expr {
  if let Some((base, exponent)) = zero_power(e, var) {
    return constant(&base, &exponent).unwrap_or_else(|| e.clone());
  }
  map_children(e, &|c| replace_zero_powers(c, var, constant))
}

/// The limit of `f` as `var -> point` from the given sides (`1` above, `-1`
/// below; of no account at `±Infinity`) when `f` has a power of zero with
/// `var` in the exponent. `None` without one, or when its behavior next to
/// the point stays open.
pub fn limit_through_zero_powers(
  f: &Expr,
  var: &str,
  point: &Expr,
  sides: &[i128],
  conditions_allowed: bool,
) -> Option<Expr> {
  let mut exponents = Vec::new();
  zero_power_exponents(f, var, &mut exponents);
  if exponents.is_empty() {
    return None;
  }
  if is_infinity(point) || is_negative_infinity(point) {
    let approach = Approach {
      var,
      point,
      side: None,
    };
    let (value, conditions) =
      approach.limit_through_zero_powers(f, conditions_allowed)?;
    return Some(conditional(value, tidied(conditions)));
  }
  // A complex point is approached along the real direction.
  let (f, point) = if mentions_imaginary_unit(point) {
    let shifted = plus2(point.clone(), id_expr(var));
    (
      evaluate(&crate::syntax::substitute_variable(f, var, &shifted)),
      Expr::Integer(0),
    )
  } else {
    (f.clone(), point.clone())
  };
  let mut result: Option<(Expr, Vec<Expr>)> = None;
  for side in sides {
    let approach = Approach {
      var,
      point: &point,
      side: Some(*side),
    };
    let (value, conditions) =
      approach.limit_through_zero_powers(&f, conditions_allowed)?;
    match &mut result {
      None => result = Some((value, conditions)),
      Some((other, taken)) => {
        taken.extend(conditions);
        if expr_to_string(other) != expr_to_string(&value) {
          if !taken.is_empty() {
            return None;
          }
          return Some(id_expr("Indeterminate"));
        }
      }
    }
  }
  result.map(|(value, conditions)| conditional(value, tidied(conditions)))
}

/// The conditions without repetitions, in the order they were taken.
fn tidied(conditions: Vec<Expr>) -> Vec<Expr> {
  let mut seen = BTreeSet::new();
  conditions
    .into_iter()
    .filter(|c| seen.insert(expr_to_string(c)))
    .collect()
}
