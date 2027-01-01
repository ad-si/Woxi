#[allow(unused_imports)]
use super::*;

/// Thread a binary operation over lists (e.g., {1,2,3} + 2 -> {3,4,5})
pub fn thread_binary_op(
  left: &Expr,
  right: &Expr,
  op: BinaryOperator,
) -> Result<Expr, InterpreterError> {
  // A `Threaded[...]` operand triggers right-aligned broadcasting, which must
  // take precedence over ordinary list threading (otherwise the list operand
  // would be split apart before the broadcast could see its shape). Handle the
  // additive and multiplicative operators by routing to the Threaded-aware
  // Plus/Times in math_ast; Divide/Power fall through.
  // Machine-real arrays combine elementwise in one pass. A real divisor is a
  // single IEEE division (see `divide_two`).
  let machine_op = match op {
    BinaryOperator::Minus => Some((|a, b| a - b) as fn(f64, f64) -> f64),
    BinaryOperator::Divide if matches!(right, Expr::Real(y) if *y != 0.0) => {
      Some((|a, b| a / b) as fn(f64, f64) -> f64)
    }
    _ => None,
  };
  if let Some(machine_op) = machine_op
    && let Some(result) =
      crate::functions::math_ast::machine_tensor_binary(left, right, machine_op)
  {
    return Ok(result);
  }

  // Lists stay beside what may be a matrix itself.
  if matches!(
    op,
    BinaryOperator::Power
      | BinaryOperator::Plus
      | BinaryOperator::Minus
      | BinaryOperator::Times
      | BinaryOperator::Divide
  ) && [left, right]
    .into_iter()
    .any(crate::evaluator::listable::is_nonthreadable)
  {
    let (left, right) = (left.clone(), right.clone());
    let inverse = |e| pow2(e, Expr::Integer(-1));
    let (name, operands) = match op {
      BinaryOperator::Power => {
        return Ok(unevaluated("Power", &[left, right]));
      }
      BinaryOperator::Plus => ("Plus", [left, right]),
      BinaryOperator::Minus => {
        let negative = crate::evaluator::evaluate_expr_to_expr(&neg(right))?;
        ("Plus", [left, negative])
      }
      BinaryOperator::Times => ("Times", [left, right]),
      _ => {
        let below = crate::evaluator::evaluate_expr_to_expr(&inverse(right))?;
        ("Times", [left, below])
      }
    };
    return Ok(
      crate::evaluator::listable::thread_listable(name, &operands)?
        .unwrap_or_else(|| unevaluated(name, &operands)),
    );
  }

  let is_threaded = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args }
      if name == "Threaded" && args.len() == 1)
  };
  if is_threaded(left) || is_threaded(right) {
    use crate::functions::math_ast::ThreadedOp;
    let routed = match op {
      BinaryOperator::Plus => {
        Some(crate::functions::math_ast::try_threaded_op(
          &[left.clone(), right.clone()],
          ThreadedOp::Plus,
        ))
      }
      BinaryOperator::Minus => {
        // a - b = a + (-1)*b; the negation threads into Threaded via Times.
        let neg = crate::functions::math_ast::times_ast(&[
          Expr::Integer(-1),
          right.clone(),
        ])?;
        Some(crate::functions::math_ast::try_threaded_op(
          &[left.clone(), neg],
          ThreadedOp::Plus,
        ))
      }
      BinaryOperator::Times => {
        Some(crate::functions::math_ast::try_threaded_op(
          &[left.clone(), right.clone()],
          ThreadedOp::Times,
        ))
      }
      _ => None,
    };
    if let Some(Some(result)) = routed {
      return result;
    }
  }

  // Helper to apply the binary operation to two evaluated expressions
  fn apply_op(
    l: &Expr,
    r: &Expr,
    op: BinaryOperator,
  ) -> Result<Expr, InterpreterError> {
    // Recursively thread over nested lists
    let has_nested_list =
      matches!(l, Expr::List(_)) || matches!(r, Expr::List(_));
    if has_nested_list {
      return thread_binary_op(l, r, op);
    }
    // Check if BigInt arithmetic is needed
    if (needs_bigint(l) || needs_bigint(r))
      && let (Some(lb), Some(rb)) = (expr_to_bigint(l), expr_to_bigint(r))
    {
      let result = match op {
        BinaryOperator::Plus => lb + rb,
        BinaryOperator::Minus => lb - rb,
        BinaryOperator::Times => lb * rb,
        _ => {
          // For Divide/Power, fall through to f64 path
          let ln = expr_to_number(l);
          let rn = expr_to_number(r);
          if let (Some(a), Some(b)) = (ln, rn) {
            return Ok(num_to_expr(a / b));
          }
          return Ok(binop(op, l.clone(), r.clone()));
        }
      };
      return Ok(crate::functions::math_ast::bigint_to_expr(result));
    }
    // BigFloat precision-tracked arithmetic
    if (matches!(l, Expr::BigFloat(_, _)) || matches!(r, Expr::BigFloat(_, _)))
      && let Some(result) = bigfloat_binary_op(l, r, op)
    {
      return Ok(result);
    }
    let ln = expr_to_number(l);
    let rn = expr_to_number(r);
    let any_real = matches!(l, Expr::Real(_) | Expr::BigFloat(_, _))
      || matches!(r, Expr::Real(_) | Expr::BigFloat(_, _));
    match op {
      BinaryOperator::Plus => {
        if let (Some(a), Some(b)) = (ln, rn) {
          if any_real {
            Ok(Expr::Real(a + b))
          } else {
            Ok(num_to_expr(a + b))
          }
        } else {
          // Evaluate through the function-level Plus which handles Rationals
          crate::functions::math_ast::plus_ast(&[l.clone(), r.clone()])
        }
      }
      BinaryOperator::Minus => {
        if let (Some(a), Some(b)) = (ln, rn) {
          if any_real {
            Ok(Expr::Real(a - b))
          } else {
            Ok(num_to_expr(a - b))
          }
        } else {
          // Subtract: a - b = a + (-1)*b
          crate::functions::math_ast::plus_ast(&[
            l.clone(),
            crate::functions::math_ast::times_ast(&[
              Expr::Integer(-1),
              r.clone(),
            ])?,
          ])
        }
      }
      BinaryOperator::Times => {
        if let (Some(a), Some(b)) = (ln, rn) {
          if any_real {
            Ok(Expr::Real(a * b))
          } else {
            Ok(num_to_expr(a * b))
          }
        } else if matches!(l, Expr::Integer(0)) || matches!(r, Expr::Integer(0))
        {
          Ok(Expr::Integer(0))
        } else if matches!(l, Expr::Integer(1)) {
          Ok(r.clone())
        } else if matches!(r, Expr::Integer(1)) {
          Ok(l.clone())
        } else {
          // Evaluate through the function-level Times which handles Rationals
          crate::functions::math_ast::times_ast(&[l.clone(), r.clone()])
        }
      }
      BinaryOperator::Divide => {
        // Delegate to divide_two which properly handles Rationals,
        // BigIntegers, Reals, Complex, etc.
        crate::functions::math_ast::divide_two(l, r)
      }
      BinaryOperator::Power => {
        // Delegate to power_two so Integer^Integer uses exact BigInt
        // arithmetic (e.g. 10^40 stays an exact integer rather than
        // collapsing to a lossy Real via f64::powf).
        crate::functions::math_ast::power_two(l, r)
      }
      _ => Ok(binop(op, l.clone(), r.clone())),
    }
  }

  // A SparseArray combined with a dense list threads element-wise as its dense
  // form (`SparseArray[{1->5,2->3},3] + {1,1,1}` == `{6,4,1}`); otherwise the
  // opaque SparseArray would be broadcast whole against each list element.
  let is_sparse = crate::functions::list_helpers_ast::is_sparse_array_object;
  let densify = |e: &Expr| -> Expr {
    match e {
      Expr::FunctionCall { name, args: sa } if name == "SparseArray" => {
        crate::functions::list_helpers_ast::sparse_array_ast(sa)
          .unwrap_or_else(|_| e.clone())
      }
      other => other.clone(),
    }
  };
  if is_sparse(left) && matches!(right, Expr::List(_)) {
    return thread_binary_op(&densify(left), right, op);
  }
  if is_sparse(right) && matches!(left, Expr::List(_)) {
    return thread_binary_op(left, &densify(right), op);
  }

  match (left, right) {
    (Expr::List(left_items), Expr::List(right_items)) => {
      // Both lists - element-wise operation
      if left_items.len() != right_items.len() {
        // Emit Thread::tdlen warning and return the expression unevaluated,
        // matching wolframscript behavior.
        let unevaluated = binop(op, left.clone(), right.clone());
        crate::functions::list_helpers_ast::emit_thread_tdlen(&unevaluated);
        return Ok(unevaluated);
      }
      let results: Result<Vec<Expr>, _> = left_items
        .iter()
        .zip(right_items.iter())
        .map(|(l, r)| apply_op(l, r, op))
        .collect();
      Ok(Expr::List(results?.into()))
    }
    (Expr::List(items), scalar) => {
      // List op scalar - broadcast scalar
      let results: Result<Vec<Expr>, _> = items
        .iter()
        .map(|item| apply_op(item, scalar, op))
        .collect();
      Ok(Expr::List(results?.into()))
    }
    (scalar, Expr::List(items)) => {
      // Scalar op list - broadcast scalar
      let results: Result<Vec<Expr>, _> = items
        .iter()
        .map(|item| apply_op(scalar, item, op))
        .collect();
      Ok(Expr::List(results?.into()))
    }
    _ => apply_op(left, right, op),
  }
}

/// Extract (f64_value, precision_in_digits) from a numeric expression.
/// For BigFloat, precision comes from the stored value.
/// For Integer/BigInteger, precision is effectively infinite (use f64::INFINITY).
/// For Real, precision is machine precision (~16 digits).
fn bigfloat_value_prec(expr: &Expr) -> Option<(f64, f64)> {
  match expr {
    Expr::BigFloat(digits, prec) => {
      let v: f64 = digits.parse().unwrap_or(0.0);
      Some((v, *prec))
    }
    Expr::Real(f) => Some((*f, 16.0)),
    Expr::Integer(n) => Some((*n as f64, f64::INFINITY)),
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      n.to_f64().map(|v| (v, f64::INFINITY))
    }
    _ => None,
  }
}

/// Compute result precision for addition/subtraction using error propagation.
fn precision_for_add(lv: f64, lp: f64, rv: f64, rp: f64, result: f64) -> f64 {
  // log10 of the absolute errors |v|·10^-p, summed in logarithms: the
  // powers of ten underflow past 308 digits.
  let error_digits = |v: f64, p: f64| {
    if p.is_finite() && v != 0.0 {
      p - v.abs().log10()
    } else {
      f64::INFINITY
    }
  };
  let total =
    crate::combined_error_digits([error_digits(lv, lp), error_digits(rv, rp)]);
  if result.abs() < 1e-300 || total.is_none() {
    if lp.is_finite() && rp.is_finite() {
      lp.min(rp).max(1.0)
    } else if lp.is_finite() {
      lp.max(1.0)
    } else {
      rp.max(1.0)
    }
  } else {
    let p = result.abs().log10() + total.unwrap_or(f64::INFINITY);
    p.max(1.0)
  }
}

use crate::functions::math_ast::format_bigfloat_value;

/// Perform a binary operation on BigFloat operands with precision tracking.
/// Returns None if operands are not numeric, so the caller can fall through.
fn bigfloat_binary_op(l: &Expr, r: &Expr, op: BinaryOperator) -> Option<Expr> {
  let (lv, lp) = bigfloat_value_prec(l)?;
  let (rv, rp) = bigfloat_value_prec(r)?;

  // If either operand is machine-precision Real (not BigFloat), produce Real
  if matches!(l, Expr::Real(_)) || matches!(r, Expr::Real(_)) {
    let result = match op {
      BinaryOperator::Plus => lv + rv,
      BinaryOperator::Minus => lv - rv,
      BinaryOperator::Times => lv * rv,
      BinaryOperator::Divide if rv != 0.0 => lv / rv,
      BinaryOperator::Power => lv.powf(rv),
      _ => return None,
    };
    return Some(Expr::Real(result));
  }

  let result_value = match op {
    BinaryOperator::Plus => lv + rv,
    BinaryOperator::Minus => lv - rv,
    BinaryOperator::Times => lv * rv,
    BinaryOperator::Divide if rv != 0.0 => lv / rv,
    BinaryOperator::Power => lv.powf(rv),
    _ => return None,
  };

  let result_prec = match op {
    BinaryOperator::Plus | BinaryOperator::Minus => {
      precision_for_add(lv, lp, rv, rp, result_value)
    }
    _ => {
      // For Times/Divide/Power, use min precision
      let p = if lp.is_finite() && rp.is_finite() {
        lp.min(rp)
      } else if lp.is_finite() {
        lp
      } else {
        rp
      };
      p.max(1.0)
    }
  };

  let display_prec = (result_prec.round() as usize).max(1);
  let result_str = format_bigfloat_value(result_value, display_prec);
  Some(Expr::BigFloat(result_str, result_prec))
}

/// Extract raw string content from an Expr (without quotes for strings)
pub fn expr_to_raw_string(expr: &Expr) -> String {
  match expr {
    Expr::String(s) => s.clone(),
    _ => expr_to_string(expr),
  }
}

/// Parse a string to Expr (wrapper for syntax::string_to_expr)
pub fn string_to_expr(s: &str) -> Result<Expr, InterpreterError> {
  crate::syntax::string_to_expr(s)
}
